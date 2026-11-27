# okc: problem=muse_attention_decode
"""A4 (CUDA full layers) on top of A3 v3. Research prototype (plain Triton): fused QK-norm + RoPE + cache store + split-KV attention + split
combine + rmsnorm * sigmoid(gate). ONE launch when the split partials are small (decode: all sliding
layers and full layers with batch >= 16; any shape with a single split), else a second combine kernel.

Validated for correctness on CPU with the Triton interpreter (research/check_cpu.py); NOT yet timed.

Layout trick: one program handles a PAIR of kv heads (tp8: both of them), so every cached token is one
contiguous 128 B row of K and one of V (page_size 1 -> one random 128 B line each). The two heads are
packed into one 128-wide contraction with a block-diagonal query tile:

    rows r = j*RPT + kvl*8 + g  (RPT = M // L rows per block token; kvl = local kv head, g = q head in group)
    cols c = kvl'*64 + d

                     c:  0 ........ 63 | 64 ....... 127
    r = j*RPT + 0..7    [ q(kv0 heads) |      0       ]   S = Qbd[M,128] @ Krow[N,128]^T  (fp8 wgmma, K-major rows)
    r = j*RPT + 8..15   [      0       | q(kv1 heads) ]   O = P[M,N] @ Vrow[N,128] -> keep each row's diagonal 64 cols
    r = j*RPT + 16..    [ zero padding (decode: RPT = 64) ]

RoPE angles are computed once per (block token, column) on an [L, 128] tile and broadcast to rows, so
decode evaluates 128 sin/cos and verify 1024 (not one per tile element).

Decode: M=64 (16 live rows, 4 warps); verify (L=8): M=128 (all live, 8 warps).
"""

import math
from typing import TypedDict

import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634
P_OFFSET = 8.0  # exp2 offset (as FA3's Max_offset): P in (0, 256] keeps small probabilities normal in f16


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


@triton.jit
def _online_update(sc, v8, m_i, l_i, acc):
    m_new = tl.maximum(m_i, tl.max(sc, axis=1))
    m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.math.exp2(m_i - m_use)
    p = tl.math.exp2(sc - m_use[:, None] + 8.0)  # + P_OFFSET
    l_i = l_i * alpha + tl.sum(p, axis=1)
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v8.to(tl.float16))
    return m_new, l_i, acc


@triton.jit
def _finalize(o, l, v_scale, qkv_ptr, out_ptr, b, hp, j_r, kvl_r, g_r, live, qkv_stride, eps,
              HQ: tl.constexpr, HKV: tl.constexpr, L: tl.constexpr):
    """o [R, 64] unnormalized, l [R] -> out[b, j, head*64:(head+1)*64] = rmsnorm(o / l * v_scale) * sigmoid(gate)."""
    o = o / l[:, None] * v_scale
    rstd = tl.rsqrt(tl.sum(o * o, axis=1) / 64 + eps)
    d = tl.arange(0, 64)
    head = hp * 16 + kvl_r * 8 + g_r
    tok = (b * L + j_r).to(tl.int64)
    gt = tl.load(qkv_ptr + tok[:, None] * qkv_stride + (HQ + 2 * HKV) * 64 + head[:, None] * 64 + d[None, :],
                 mask=live[:, None], other=0.0).to(tl.float32)
    y = o * rstd[:, None] * tl.sigmoid(gt)
    tl.store(out_ptr + tok[:, None] * (HQ * 64) + head[:, None] * 64 + d[None, :], y.to(tl.bfloat16),
             mask=live[:, None])


@triton.jit
def _attn_split_kernel(
    qkv_ptr, seq_ptr, pt_ptr, loc_ptr, kc_ptr, vc_ptr, ksc_ptr, vsc_ptr, invf_ptr,
    ws_m_ptr, ws_l_ptr, ws_o_ptr, out_ptr, tick_ptr,
    pt_stride, qkv_stride, qk_scale, eps,
    S: tl.constexpr, HP: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
    L: tl.constexpr, M: tl.constexpr, WINDOW: tl.constexpr, ROPE: tl.constexpr,
    PAGE: tl.constexpr, BLOCK_N: tl.constexpr, NEWN: tl.constexpr, STAGES: tl.constexpr,
    FUSE: tl.constexpr, ROPE_POS: tl.constexpr = 1 << 21,
):
    b = tl.program_id(0)
    s = tl.program_id(1)
    hp = tl.program_id(2)
    D: tl.constexpr = 64
    ROWB: tl.constexpr = HKV * D  # cache row width in elements (= bytes, fp8)

    seq = tl.load(seq_ptr + b)
    k_scale = tl.load(ksc_ptr)
    v_scale = tl.load(vsc_ptr)
    qk2 = qk_scale * k_scale

    # ---- query prologue: block-diagonal [M, 128] tile, rmsnorm (+ RoPE), fp8 ------------------
    RPT: tl.constexpr = M // L      # rows per block token in the query tile
    KPT: tl.constexpr = NEWN // L   # rows per block token in the new-key tile (only the first is live)
    r = tl.arange(0, M)
    c = tl.arange(0, 128)
    dcol = c % 64
    j_r = r // RPT
    kvl_r = (r % RPT) // 8
    g_r = r % 8
    valid_r = (r % RPT) < 16
    head_r = hp * 16 + kvl_r * 8 + g_r
    diag = (c[None, :] // 64) == kvl_r[:, None]
    qmask = valid_r[:, None] & diag
    tok_r = (b * L + j_r).to(tl.int64) * qkv_stride
    q_off = tok_r[:, None] + (head_r * D)[:, None] + dcol[None, :]
    x = tl.load(qkv_ptr + q_off, mask=qmask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
    x = x * rstd[:, None]
    pos_r = seq + j_r
    partner = 1 - 2 * (dcol % 2)
    even = (dcol % 2 == 0)[None, :]
    if ROPE:
        # cos/sin rows of the position table (theta-only, built like SGLang's cos_sin cache). In-kernel
        # libdevice sin/cos of angles ~1e5 rad takes the slow (Payne-Hanek, local-memory) path: 60 us.
        prow = tl.minimum(pos_r, ROPE_POS - 1).to(tl.int64) * 64
        cs = tl.load(invf_ptr + prow[:, None] + (dcol // 2)[None, :], mask=qmask, other=1.0)
        sn = tl.load(invf_ptr + prow[:, None] + 32 + (dcol // 2)[None, :], mask=qmask, other=0.0)
        xp = tl.load(qkv_ptr + q_off + partner[None, :], mask=qmask, other=0.0).to(tl.float32) * rstd[:, None]
        x = tl.where(even, x * cs - xp * sn, xp * sn + x * cs)
    q8 = x.to(tl.float8e4nv)

    # ---- this split's range of cached ("past") keys ----------------------------------------------
    if WINDOW > 0:
        lo = tl.maximum(seq - WINDOW + 1, 0)
    else:
        lo = seq * 0
    n_past = seq - lo
    chunk = tl.cdiv(tl.cdiv(n_past, S), BLOCK_N) * BLOCK_N
    t_begin = lo + s * chunk
    t_end = tl.minimum(t_begin + chunk, seq)

    m_i = tl.full([M], float("-inf"), tl.float32)
    l_i = tl.zeros([M], tl.float32)
    acc = tl.zeros([M, 128], tl.float32)
    n = tl.arange(0, BLOCK_N)
    pt_row = pt_ptr + b.to(tl.int64) * pt_stride
    col_off = hp * 128 + c
    win_start = pos_r - WINDOW + 1  # per row; only used when WINDOW > 0
    for t0 in tl.range(t_begin, t_end, BLOCK_N, num_stages=STAGES):
        t = t0 + n
        tm = t < t_end
        if PAGE == 1:
            row = tl.load(pt_row + t, mask=tm, other=0).to(tl.int64)
        else:
            row = tl.load(pt_row + t // PAGE, mask=tm, other=0).to(tl.int64) * PAGE + (t % PAGE)
        off = row[:, None] * ROWB + col_off[None, :]
        k8 = tl.load(kc_ptr + off, mask=tm[:, None], other=0.0)
        v8 = tl.load(vc_ptr + off, mask=tm[:, None], other=0.0)
        sc = tl.dot(q8, tl.trans(k8)) * qk2
        vis = tm[None, :]
        if WINDOW > 0:
            vis = vis & (t[None, :] >= win_start[:, None])
        sc = tl.where(vis, sc, float("-inf"))
        m_i, l_i, acc = _online_update(sc, v8, m_i, l_i, acc)

    # ---- the block's own new tokens: norm/RoPE/quantize, store to the cache, attend causally ----
    if s == S - 1:
        rn = tl.arange(0, NEWN)
        jn = rn // KPT                      # block token of each new-key row
        nm = (rn % KPT) == 0                # one live row per token (others duplicate it, masked)
        kv_head_c = hp * 2 + c // 64
        tok_n = (b * L + jn).to(tl.int64) * qkv_stride
        k_off = tok_n[:, None] + (HQ * D + kv_head_c * D + dcol)[None, :]
        kx = tl.load(qkv_ptr + k_off, mask=nm[:, None], other=0.0).to(tl.float32)
        lo_half = (c < 64)[None, :]
        ss0 = tl.sum(tl.where(lo_half, kx * kx, 0.0), axis=1)
        ss1 = tl.sum(tl.where(lo_half, 0.0, kx * kx), axis=1)
        krs = tl.where(lo_half, tl.rsqrt(ss0 / D + eps)[:, None], tl.rsqrt(ss1 / D + eps)[:, None])
        kx = kx * krs
        if ROPE:
            krow = tl.minimum(seq + jn, ROPE_POS - 1).to(tl.int64) * 64
            csk = tl.load(invf_ptr + krow[:, None] + (dcol // 2)[None, :], mask=nm[:, None], other=1.0)
            snk = tl.load(invf_ptr + krow[:, None] + 32 + (dcol // 2)[None, :], mask=nm[:, None], other=0.0)
            kxp = tl.load(qkv_ptr + k_off + partner[None, :], mask=nm[:, None], other=0.0).to(tl.float32) * krs
            kx = tl.where(even, kx * csk - kxp * snk, kxp * snk + kx * csk)
        k8n = (kx / k_scale).to(tl.float8e4nv)
        v_off = tok_n[:, None] + ((HQ + HKV) * D + kv_head_c * D + dcol)[None, :]
        vx = tl.load(qkv_ptr + v_off, mask=nm[:, None], other=0.0).to(tl.float32)
        v8n = (vx / v_scale).to(tl.float8e4nv)
        loc = tl.load(loc_ptr + b * L + jn, mask=nm, other=0).to(tl.int64)
        dst = loc[:, None] * ROWB + col_off[None, :]
        tl.store(kc_ptr + dst, k8n, mask=nm[:, None])
        tl.store(vc_ptr + dst, v8n, mask=nm[:, None])
        sc = tl.dot(q8, tl.trans(k8n)) * qk2
        vis = nm[None, :] & (jn[None, :] <= j_r[:, None])
        sc = tl.where(vis, sc, float("-inf"))
        m_i, l_i, acc = _online_update(sc, v8n, m_i, l_i, acc)

    # ---- epilogue -----------------------------------------------------------------------------
    if S == 1:
        # no split: finalize straight from registers (fold each row's diagonal 64-col block)
        o = tl.sum(tl.reshape(tl.where(diag, acc, 0.0), (M, 2, 64)), axis=1)
        _finalize(o, l_i, v_scale, qkv_ptr, out_ptr, b, hp, j_r, kvl_r, g_r, valid_r, qkv_stride, eps, HQ, HKV, L)
    else:
        # partials: (m, l) per row and the row's own 64-column diagonal block of acc
        base = ((b * HP + hp) * S + s).to(tl.int64) * M
        tl.store(ws_m_ptr + base + r, m_i)
        tl.store(ws_l_ptr + base + r, l_i)
        tl.store(ws_o_ptr + (base + r)[:, None] * 64 + dcol[None, :], acc, mask=valid_r[:, None] & diag)
        if FUSE:
            # last-arriver combine (one launch per layer): release our partials, take a ticket; the CTA
            # that arrives last for this (batch, head pair) merges all S partials and writes the output.
            tl.debug_barrier()
            ticket = tl.atomic_add(tick_ptr + b * HP + hp, 1, sem="acq_rel", scope="gpu")
            if ticket == S - 1:
                RW: tl.constexpr = 16 * L
                rr = tl.arange(0, RW)
                jw = rr // 16
                kw = (rr // 8) % 2
                gw = rr % 8
                rw = jw * RPT + kw * 8 + gw
                d = tl.arange(0, 64)
                m_run = tl.full([RW], float("-inf"), tl.float32)
                l_run = tl.zeros([RW], tl.float32)
                o_run = tl.zeros([RW, 64], tl.float32)
                base0 = ((b * HP + hp) * S).to(tl.int64)
                for s2 in tl.range(0, S):
                    bs = (base0 + s2) * M
                    ms = tl.load(ws_m_ptr + bs + rw, cache_modifier=".cg")
                    ls = tl.load(ws_l_ptr + bs + rw, cache_modifier=".cg")
                    os_ = tl.load(ws_o_ptr + (bs + rw)[:, None] * 64 + d[None, :], cache_modifier=".cg")
                    m_new = tl.maximum(m_run, ms)
                    m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
                    a = tl.math.exp2(m_run - m_use)
                    w = tl.math.exp2(ms - m_use)
                    l_run = l_run * a + ls * w
                    o_run = o_run * a[:, None] + os_ * w[:, None]
                    m_run = m_new
                _finalize(o_run, l_run, v_scale, qkv_ptr, out_ptr, b, hp, jw, kw, gw, rr < RW, qkv_stride, eps,
                          HQ, HKV, L)
                tl.atomic_xchg(tick_ptr + b * HP + hp, 0)  # self-cleaning for the next call

@triton.jit
def _combine_kernel(
    ws_m_ptr, ws_l_ptr, ws_o_ptr, qkv_ptr, out_ptr, vsc_ptr, qkv_stride, eps,
    S: tl.constexpr, SP2: tl.constexpr, SB: tl.constexpr, HP: tl.constexpr, HQ: tl.constexpr,
    HKV: tl.constexpr, L: tl.constexpr, M: tl.constexpr,
):
    b = tl.program_id(0)
    hp = tl.program_id(1)
    rr = tl.program_id(2)
    RPT: tl.constexpr = M // L
    j = rr // 16
    kvl = (rr // 8) % 2
    g = rr % 8
    r = j * RPT + kvl * 8 + g           # workspace row
    head = hp * 16 + kvl * 8 + g
    base = ((b * HP + hp) * S).to(tl.int64)
    si = tl.arange(0, SP2)
    smk = si < S
    ms = tl.load(ws_m_ptr + (base + si) * M + r, mask=smk, other=float("-inf"))
    ls = tl.load(ws_l_ptr + (base + si) * M + r, mask=smk, other=0.0)
    mx = tl.max(ms, axis=0)
    w = tl.where(smk, tl.math.exp2(ms - mx), 0.0)
    l = tl.sum(w * ls, axis=0)
    d = tl.arange(0, 64)
    o = tl.zeros([64], tl.float32)
    for s0 in tl.static_range(0, S, SB):
        sc = s0 + tl.arange(0, SB)
        cm = sc < S
        mc = tl.load(ws_m_ptr + (base + sc) * M + r, mask=cm, other=float("-inf"))
        wc = tl.where(cm, tl.math.exp2(mc - mx), 0.0)
        oc = tl.load(ws_o_ptr + ((base + sc) * M + r)[:, None] * 64 + d[None, :], mask=cm[:, None], other=0.0)
        o += tl.sum(wc[:, None] * oc, axis=0)
    o = o / l * tl.load(vsc_ptr)
    rstd = tl.rsqrt(tl.sum(o * o, axis=0) / 64 + eps)
    tok = (b * L + j).to(tl.int64)
    gt = tl.load(qkv_ptr + tok * qkv_stride + (HQ + 2 * HKV) * 64 + head * 64 + d).to(tl.float32)
    y = o * rstd * tl.sigmoid(gt)
    tl.store(out_ptr + tok * (HQ * 64) + head * 64 + d, y.to(tl.bfloat16))



# =====================================================================================================
# Verify (q_len > 1) full-attention layers: warp-specialized Gluon split-KV kernel + Triton tail.
#   loader warps : page indices (2 tiles ahead) -> cp.async gathers of the 128 B K/V rows, split per kv head
#                  into 64 B-row rings (TMA bulk is not used: ~27 clk per request per SM, see gather_bench.cu)
#   consumer h   : one warpgroup per kv head, rows j*8+g (8 tokens x 8 q heads = one m64 tile, no padding):
#                  S = Qh @ Kh^T (fp8 wgmma) | V fp8->f16 | lean online softmax (FFMA, ragged-tile mask only)
#                  | O += P(f16 regs) @ Vh (f16 wgmma)  -> partial (m, l, O) per split
#   tail (Triton): the block's 8 new tokens (norm, fp8, cache store, causal) + merge of the S partials
#                  + rmsnorm(o) * sigmoid(gate)
# =====================================================================================================
from triton.experimental import gluon  # noqa: E402
from triton.experimental.gluon import language as gl  # noqa: E402
from triton.experimental.gluon.language.nvidia.ampere import async_copy  # noqa: E402
from triton.experimental.gluon.language.nvidia.hopper import (fence_async_shared, mbarrier, warpgroup_mma,  # noqa: E402
                                                               warpgroup_mma_wait)


@gluon.jit
def _g_idx(pt_row, t0, t_end, n, PAGE: gl.constexpr):
    t = t0 + n
    m = t < t_end
    if PAGE == 1:
        row = gl.load(pt_row + t, mask=m, other=0).to(gl.int64)
    else:
        row = gl.load(pt_row + t // PAGE, mask=m, other=0).to(gl.int64) * PAGE + (t % PAGE)
    return row


@gluon.jit
def _g_loader(pt_row, kc_ptr, vc_ptr, k0, k1, v0, v1, ready, empty, hp, t_begin, t_end, n_tiles,
              ROWB: gl.constexpr, PAGE: gl.constexpr, BLOCK_N: gl.constexpr, STAGES: gl.constexpr,
              LW: gl.constexpr):
    blk: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [LW, 1], [1, 0])
    n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, blk))
    c = gl.arange(0, 64, layout=gl.SliceLayout(0, blk))
    col0 = gl.expand_dims((hp * 128 + c).to(gl.int64), 0)
    col1 = col0 + 64
    idx0 = _g_idx(pt_row, t_begin, t_end, n, PAGE)
    idx1 = _g_idx(pt_row, t_begin + BLOCK_N, t_end, n, PAGE)
    for i in range(n_tiles):
        s = i % STAGES
        ph = (i // STAGES) & 1
        idx2 = _g_idx(pt_row, t_begin + (i + 2) * BLOCK_N, t_end, n, PAGE)
        tm = gl.expand_dims(t_begin + i * BLOCK_N + n < t_end, 1)
        base = gl.expand_dims(idx0 * ROWB, 1)
        mbarrier.wait(empty.index(s), ph ^ 1)
        async_copy.async_load(k0.index(s), kc_ptr + (base + col0), mask=tm)
        async_copy.async_load(k1.index(s), kc_ptr + (base + col1), mask=tm)
        async_copy.async_load(v0.index(s), vc_ptr + (base + col0), mask=tm)
        async_copy.async_load(v1.index(s), vc_ptr + (base + col1), mask=tm)
        async_copy.mbarrier_arrive(ready.index(s), increment_count=False)
        idx0 = idx1
        idx1 = idx2


@gluon.jit
def _g_consumer(q_smem, k_ring, v_ring, vh_ring, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, ws_base,
                t_begin, t_end, n_tiles, qk2, BLOCK_N: gl.constexpr, STAGES: gl.constexpr, LIVE: gl.constexpr,
                FENCE_REL: gl.constexpr = True):
    s_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BLOCK_N, 32])
    o_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
    p_l: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=o_l, k_width=2)
    v_l: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])
    m_i = gl.full([64], float("-inf"), gl.float32, layout=gl.SliceLayout(1, s_l))
    l_i = gl.zeros([64], gl.float32, layout=gl.SliceLayout(1, s_l))
    o = gl.zeros([64, 64], gl.float32, layout=o_l)
    s0 = gl.zeros([64, BLOCK_N], gl.float32, layout=s_l)
    ncol = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, s_l))
    for i in range(n_tiles):
        s = i % STAGES
        mbarrier.wait(ready.index(s), (i // STAGES) & 1)
        fence_async_shared()  # cp.async (generic proxy) writes -> wgmma (async proxy) reads
        sacc = warpgroup_mma(q_smem, k_ring.index(s).permute((1, 0)), s0, use_acc=False, is_async=True)
        vh = vh_ring.index(i % 2)
        vh.store(v_ring.index(s).load(v_l).to(gl.float16))
        sacc = warpgroup_mma_wait(num_outstanding=0, deps=(sacc, ))
        if FENCE_REL:
            fence_async_shared()
        mbarrier.arrive(empty.index(s), count=1)
        if t_begin + (i + 1) * BLOCK_N <= t_end:
            sc = sacc
        else:
            tpos = t_begin + i * BLOCK_N + ncol
            sc = gl.where(gl.expand_dims(tpos < t_end, 0), sacc, float("-inf"))
        m_new = gl.maximum(m_i, gl.max(sc, axis=1) * qk2)
        m_use = gl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = gl.exp2(m_i - m_use)
        p = gl.exp2(gl.fma(sc, gl.full_like(sc, qk2), gl.expand_dims(8.0 - m_use, 1)))
        l_i = l_i * alpha + gl.sum(p, axis=1)
        o = o * gl.expand_dims(gl.convert_layout(alpha, gl.SliceLayout(1, o_l)), 1)
        m_i = m_new
        if not FENCE_REL:
            fence_async_shared()  # V f16 smem store -> PV wgmma
        o = warpgroup_mma(gl.convert_layout(p.to(gl.float16), p_l), vh, o, is_async=True)
        o = warpgroup_mma_wait(num_outstanding=0, deps=(o, ))
    rs = gl.arange(0, 64, layout=gl.SliceLayout(1, s_l))
    gl.store(ws_m_ptr + ws_base + rs, m_i, mask=rs < LIVE)
    gl.store(ws_l_ptr + ws_base + rs, l_i, mask=rs < LIVE)
    ro = gl.arange(0, 64, layout=gl.SliceLayout(1, o_l))
    co = gl.arange(0, 64, layout=gl.SliceLayout(0, o_l))
    gl.store(ws_o_ptr + gl.expand_dims((ws_base + ro) * 64, 1) + gl.expand_dims(co, 0), o,
             mask=gl.expand_dims(ro < LIVE, 1))


@gluon.jit
def _g_consumer1(q_smem, k_ring, v_ring, vh_ring, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, ws_base,
                 t_begin, t_end, n_tiles, qk2, BLOCK_N: gl.constexpr, STAGES: gl.constexpr, LIVE: gl.constexpr,
                 FENCE_REL: gl.constexpr = True):
    _g_consumer(q_smem, k_ring, v_ring, vh_ring, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, ws_base,
                t_begin, t_end, n_tiles, qk2, BLOCK_N, STAGES, LIVE, FENCE_REL)



@gluon.jit
def _g_new_partial(qkv_ptr, loc_ptr, kc_ptr, vc_ptr, q8, kvh, b, k_scale, v_scale, qk2, eps, qkv_stride,
                   ws_m_ptr, ws_l_ptr, ws_o_ptr, slot,
                   R: gl.constexpr, HQ: gl.constexpr, HKV: gl.constexpr, L: gl.constexpr, ql: gl.constexpr):
    """The block's L new tokens for kv head kvh: rmsnorm, fp8, cache store, causal attention of the R query rows
    (row = j*8 + g) -> one extra partial (m, l, O) at workspace slot `slot` (same 2^8 P offset as the splits)."""
    r = gl.arange(0, R, layout=gl.SliceLayout(1, ql))
    d = gl.arange(0, 64, layout=gl.SliceLayout(0, ql))
    qf = q8.to(gl.float32)
    # all L new rows at once (one load each; a per-token loop would serialize L DRAM round trips)
    LP: gl.constexpr = 8 if L <= 8 else L
    jn = gl.arange(0, LP, layout=gl.SliceLayout(1, ql))
    nm = gl.expand_dims(jn < L, 1)
    tok = gl.expand_dims((b * L + jn).to(gl.int64) * qkv_stride, 1) + gl.expand_dims(d, 0)
    kx = gl.load(qkv_ptr + tok + HQ * 64 + kvh * 64, mask=nm, other=0.0).to(gl.float32)
    vx = gl.load(qkv_ptr + tok + (HQ + HKV) * 64 + kvh * 64, mask=nm, other=0.0).to(gl.float32)
    loc = gl.load(loc_ptr + b * L + jn, mask=jn < L, other=0).to(gl.int64)
    k8 = (kx * gl.expand_dims(gl.rsqrt(gl.sum(kx * kx, axis=1) / 64 + eps), 1) / k_scale).to(gl.float8e4nv)
    v8 = (vx / v_scale).to(gl.float8e4nv)
    dst = gl.expand_dims(loc * (HKV * 64) + kvh * 64, 1) + gl.expand_dims(d, 0)
    gl.store(kc_ptr + dst, k8, mask=nm)
    gl.store(vc_ptr + dst, v8, mask=nm)
    kf = k8.to(gl.float32)
    vf = v8.to(gl.float32)
    m = gl.full([R], float("-inf"), gl.float32, layout=gl.SliceLayout(1, ql))
    l = gl.zeros([R], gl.float32, layout=gl.SliceLayout(1, ql))
    o = gl.zeros([R, 64], gl.float32, layout=ql)
    for j in gl.static_range(L):
        sel = gl.expand_dims(jn == j, 1)
        kj = gl.sum(gl.where(sel, kf, 0.0), axis=0)
        vj = gl.sum(gl.where(sel, vf, 0.0), axis=0)
        sj = gl.sum(qf * gl.expand_dims(kj, 0), axis=1) * qk2
        sj = gl.where(r // 8 >= j, sj, float("-inf"))
        m_new = gl.maximum(m, sj)
        m_use = gl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = gl.exp2(m - m_use)
        pj = gl.exp2(sj - m_use + 8.0)
        l = l * alpha + pj
        o = o * gl.expand_dims(alpha, 1) + gl.expand_dims(pj, 1) * gl.expand_dims(vj, 0)
        m = m_new
    live = r < 8 * L
    gl.store(ws_m_ptr + slot + r, m, mask=live)
    gl.store(ws_l_ptr + slot + r, l, mask=live)
    gl.store(ws_o_ptr + gl.expand_dims((slot + r) * 64, 1) + gl.expand_dims(d, 0), o, mask=gl.expand_dims(live, 1))



@gluon.jit
def _g_consumer_par(q_smem, k_ring, v_ring, vh_ring, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, ws_base,
                    t_begin, t_end, n_tiles, qk2, PAR: gl.constexpr, BLOCK_N: gl.constexpr, STAGES: gl.constexpr,
                    LIVE: gl.constexpr):
    """One kv head, tiles PAR, PAR+2, ... (two warpgroups per head -> 4 consumer warpgroups per CTA)."""
    s_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BLOCK_N, 32])
    o_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
    p_l: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=o_l, k_width=2)
    v_l: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])
    m_i = gl.full([64], float("-inf"), gl.float32, layout=gl.SliceLayout(1, s_l))
    l_i = gl.zeros([64], gl.float32, layout=gl.SliceLayout(1, s_l))
    o = gl.zeros([64, 64], gl.float32, layout=o_l)
    s0 = gl.zeros([64, BLOCK_N], gl.float32, layout=s_l)
    ncol = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, s_l))
    it = 0
    for i in range(PAR, n_tiles, 2):
        s = i % STAGES
        mbarrier.wait(ready.index(s), (i // STAGES) & 1)
        fence_async_shared()
        sacc = warpgroup_mma(q_smem, k_ring.index(s).permute((1, 0)), s0, use_acc=False, is_async=True)
        vh = vh_ring.index(it % 2)
        vh.store(v_ring.index(s).load(v_l).to(gl.float16))
        sacc = warpgroup_mma_wait(num_outstanding=0, deps=(sacc, ))
        fence_async_shared()
        mbarrier.arrive(empty.index(s), count=1)
        if t_begin + (i + 1) * BLOCK_N <= t_end:
            sc = sacc
        else:
            tpos = t_begin + i * BLOCK_N + ncol
            sc = gl.where(gl.expand_dims(tpos < t_end, 0), sacc, float("-inf"))
        m_new = gl.maximum(m_i, gl.max(sc, axis=1) * qk2)
        m_use = gl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = gl.exp2(m_i - m_use)
        p = gl.exp2(gl.fma(sc, gl.full_like(sc, qk2), gl.expand_dims(8.0 - m_use, 1)))
        l_i = l_i * alpha + gl.sum(p, axis=1)
        o = o * gl.expand_dims(gl.convert_layout(alpha, gl.SliceLayout(1, o_l)), 1)
        m_i = m_new
        o = warpgroup_mma(gl.convert_layout(p.to(gl.float16), p_l), vh, o, is_async=True)
        o = warpgroup_mma_wait(num_outstanding=0, deps=(o, ))
        it += 1
    rs = gl.arange(0, 64, layout=gl.SliceLayout(1, s_l))
    gl.store(ws_m_ptr + ws_base + rs, m_i, mask=rs < LIVE)
    gl.store(ws_l_ptr + ws_base + rs, l_i, mask=rs < LIVE)
    ro = gl.arange(0, 64, layout=gl.SliceLayout(1, o_l))
    co = gl.arange(0, 64, layout=gl.SliceLayout(0, o_l))
    gl.store(ws_o_ptr + gl.expand_dims((ws_base + ro) * 64, 1) + gl.expand_dims(co, 0), o,
             mask=gl.expand_dims(ro < LIVE, 1))


@gluon.jit
def _g_consumer_par1(q_smem, k_ring, v_ring, vh_ring, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, ws_base,
                     t_begin, t_end, n_tiles, qk2, PAR: gl.constexpr, BLOCK_N: gl.constexpr, STAGES: gl.constexpr,
                     LIVE: gl.constexpr):
    _g_consumer_par(q_smem, k_ring, v_ring, vh_ring, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, ws_base,
                    t_begin, t_end, n_tiles, qk2, PAR, BLOCK_N, STAGES, LIVE)


@gluon.jit
def _g_consumer_par2(q_smem, k_ring, v_ring, vh_ring, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, ws_base,
                     t_begin, t_end, n_tiles, qk2, PAR: gl.constexpr, BLOCK_N: gl.constexpr, STAGES: gl.constexpr,
                     LIVE: gl.constexpr):
    _g_consumer_par(q_smem, k_ring, v_ring, vh_ring, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, ws_base,
                    t_begin, t_end, n_tiles, qk2, PAR, BLOCK_N, STAGES, LIVE)


@gluon.jit
def _g_consumer_par3(q_smem, k_ring, v_ring, vh_ring, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, ws_base,
                     t_begin, t_end, n_tiles, qk2, PAR: gl.constexpr, BLOCK_N: gl.constexpr, STAGES: gl.constexpr,
                     LIVE: gl.constexpr):
    _g_consumer_par(q_smem, k_ring, v_ring, vh_ring, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, ws_base,
                    t_begin, t_end, n_tiles, qk2, PAR, BLOCK_N, STAGES, LIVE)


@gluon.jit
def _g_new_partial_mma(qkv_ptr, loc_ptr, kc_ptr, vc_ptr, q_smem, kvh, b, k_scale, v_scale, qk2, eps, qkv_stride,
                       ws_m_ptr, ws_l_ptr, ws_o_ptr, slot,
                       HQ: gl.constexpr, HKV: gl.constexpr, L: gl.constexpr, ql: gl.constexpr):
    """Verify: the block's L (<= 16) new tokens of kv head kvh as one partial, with two small wgmmas
    (S = Q[64,64] @ Knew^T[64,16] fp8, O = P[64,16] @ Vnew[16,64] f16) instead of an L-step loop."""
    NP: gl.constexpr = 16
    jn = gl.arange(0, NP, layout=gl.SliceLayout(1, ql))
    d = gl.arange(0, 64, layout=gl.SliceLayout(0, ql))
    nm = gl.expand_dims(jn < L, 1)
    tok = gl.expand_dims((b * L + jn).to(gl.int64) * qkv_stride, 1) + gl.expand_dims(d, 0)
    kx = gl.load(qkv_ptr + tok + HQ * 64 + kvh * 64, mask=nm, other=0.0).to(gl.float32)
    vx = gl.load(qkv_ptr + tok + (HQ + HKV) * 64 + kvh * 64, mask=nm, other=0.0).to(gl.float32)
    loc = gl.load(loc_ptr + b * L + jn, mask=jn < L, other=0).to(gl.int64)
    k8 = (kx * gl.expand_dims(gl.rsqrt(gl.sum(kx * kx, axis=1) / 64 + eps), 1) / k_scale).to(gl.float8e4nv)
    v8 = (vx / v_scale).to(gl.float8e4nv)
    dst = gl.expand_dims(loc * (HKV * 64) + kvh * 64, 1) + gl.expand_dims(d, 0)
    gl.store(kc_ptr + dst, k8, mask=nm)
    gl.store(vc_ptr + dst, v8, mask=nm)
    kn_smem = gl.allocate_shared_memory(gl.float8e4nv, [NP, 64],
                                        gl.NVMMASharedLayout.get_default_for([NP, 64], gl.float8e4nv), k8)
    vn_smem = gl.allocate_shared_memory(gl.float16, [NP, 64],
                                        gl.NVMMASharedLayout.get_default_for([NP, 64], gl.float16), v8.to(gl.float16))
    fence_async_shared()
    s_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, NP, 32])
    o_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
    p_l: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=o_l, k_width=2)
    sacc = warpgroup_mma(q_smem, kn_smem.permute((1, 0)), gl.zeros([64, NP], gl.float32, layout=s_l), use_acc=False)
    rs = gl.arange(0, 64, layout=gl.SliceLayout(1, s_l))
    cs = gl.arange(0, NP, layout=gl.SliceLayout(0, s_l))
    vis = (gl.expand_dims(cs, 0) <= gl.expand_dims(rs // 8, 1)) & gl.expand_dims(cs < L, 0)
    sc = gl.where(vis, sacc * qk2, float("-inf"))
    m = gl.max(sc, axis=1)
    p = gl.exp2(sc - gl.expand_dims(m, 1) + 8.0)
    l = gl.sum(p, axis=1)
    o = warpgroup_mma(gl.convert_layout(p.to(gl.float16), p_l), vn_smem, gl.zeros([64, 64], gl.float32, layout=o_l),
                      use_acc=False)
    live = rs < 8 * L
    gl.store(ws_m_ptr + slot + rs, m, mask=live)
    gl.store(ws_l_ptr + slot + rs, l, mask=live)
    ro = gl.arange(0, 64, layout=gl.SliceLayout(1, o_l))
    co = gl.arange(0, 64, layout=gl.SliceLayout(0, o_l))
    gl.store(ws_o_ptr + gl.expand_dims((slot + ro) * 64, 1) + gl.expand_dims(co, 0), o,
             mask=gl.expand_dims(ro < 8 * L, 1))


@gluon.jit
def _g_verify_full_kernel(qkv_ptr, seq_ptr, pt_ptr, loc_ptr, kc_ptr, vc_ptr, ksc_ptr, vsc_ptr, ws_m_ptr, ws_l_ptr,
                          ws_o_ptr, pt_stride, qkv_stride, qk_scale, eps,
                          S: gl.constexpr, HP: gl.constexpr, HQ: gl.constexpr, HKV: gl.constexpr, L: gl.constexpr,
                          PAGE: gl.constexpr, BLOCK_N: gl.constexpr, STAGES: gl.constexpr, LW: gl.constexpr,
                          num_warps: gl.constexpr, FENCE_REL: gl.constexpr = True, QUAD: gl.constexpr = False,
                          REGC: gl.constexpr = 120, REGL: gl.constexpr = 24):
    b = gl.program_id(0)
    s = gl.program_id(1)
    hp = gl.program_id(2)
    ROWB: gl.constexpr = HKV * 64
    LIVE: gl.constexpr = 8 * L
    seq = gl.load(seq_ptr + b)
    qk2 = qk_scale * gl.load(ksc_ptr)
    chunk = gl.cdiv(gl.cdiv(seq, S), BLOCK_N) * BLOCK_N
    t_begin = s * chunk
    t_end = gl.minimum(t_begin + chunk, seq)
    n_tiles = gl.cdiv(gl.maximum(t_end - t_begin, 0), BLOCK_N)
    # per-kv-head query tiles [64, 64]: row j*8 + g <- q head hp*16 + kvl*8 + g of block token j
    ql: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    r = gl.arange(0, 64, layout=gl.SliceLayout(1, ql))
    d = gl.arange(0, 64, layout=gl.SliceLayout(0, ql))
    live = gl.expand_dims(r < LIVE, 1)
    off0 = gl.expand_dims((b * L + r // 8).to(gl.int64) * qkv_stride + (hp * 16 + r % 8) * 64, 1) + gl.expand_dims(d, 0)
    x0 = gl.load(qkv_ptr + off0, mask=live, other=0.0).to(gl.float32)
    x1 = gl.load(qkv_ptr + off0 + 512, mask=live, other=0.0).to(gl.float32)
    q_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([64, 64], gl.float8e4nv)
    q0 = (x0 * gl.expand_dims(gl.rsqrt(gl.sum(x0 * x0, axis=1) / 64 + eps), 1)).to(gl.float8e4nv)
    q1 = (x1 * gl.expand_dims(gl.rsqrt(gl.sum(x1 * x1, axis=1) / 64 + eps), 1)).to(gl.float8e4nv)
    q0_smem = gl.allocate_shared_memory(gl.float8e4nv, [64, 64], q_layout, q0)
    q1_smem = gl.allocate_shared_memory(gl.float8e4nv, [64, 64], q_layout, q1)
    NSL: gl.constexpr = 2 * S + 1 if QUAD else S + 1
    slots = ((b * HP + hp) * NSL).to(gl.int64) * 128  # split partials + 1 new-token partial
    fence_async_shared()
    if s == S - 1:
        k_scale = gl.load(ksc_ptr)
        v_scale = gl.load(vsc_ptr)
        _g_new_partial_mma(qkv_ptr, loc_ptr, kc_ptr, vc_ptr, q0_smem, hp * 2, b, k_scale, v_scale, qk2, eps,
                           qkv_stride, ws_m_ptr, ws_l_ptr, ws_o_ptr, slots + (NSL - 1) * 128, HQ, HKV, L, ql)
        _g_new_partial_mma(qkv_ptr, loc_ptr, kc_ptr, vc_ptr, q1_smem, hp * 2 + 1, b, k_scale, v_scale, qk2, eps,
                           qkv_stride, ws_m_ptr, ws_l_ptr, ws_o_ptr, slots + (NSL - 1) * 128 + 64, HQ, HKV, L, ql)
    kv_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BLOCK_N, 64], gl.float8e4nv)
    vh_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BLOCK_N, 64], gl.float16)
    k0 = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BLOCK_N, 64], kv_layout)
    k1 = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BLOCK_N, 64], kv_layout)
    v0 = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BLOCK_N, 64], kv_layout)
    v1 = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BLOCK_N, 64], kv_layout)
    vh0 = gl.allocate_shared_memory(gl.float16, [2, BLOCK_N, 64], vh_layout)
    vh1 = gl.allocate_shared_memory(gl.float16, [2, BLOCK_N, 64], vh_layout)
    ready = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    empty = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(STAGES):
        mbarrier.init(ready.index(i), count=LW * 32)
        mbarrier.init(empty.index(i), count=2)
    fence_async_shared()
    pt_row = pt_ptr + b.to(gl.int64) * pt_stride
    if QUAD:
        # 4 consumer warpgroups: (kv head, tile parity), each with its own V f16 buffers and partial slot
        vh2 = gl.allocate_shared_memory(gl.float16, [2, BLOCK_N, 64], vh_layout)
        vh3 = gl.allocate_shared_memory(gl.float16, [2, BLOCK_N, 64], vh_layout)
        w0 = slots + (2 * s) * 128
        w1 = slots + (2 * s + 1) * 128
        gl.warp_specialize([
            (_g_consumer_par, (q0_smem, k0, v0, vh0, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, w0, t_begin, t_end,
                               n_tiles, qk2, 0, BLOCK_N, STAGES, LIVE)),
            (_g_consumer_par1, (q0_smem, k0, v0, vh1, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, w1, t_begin, t_end,
                                n_tiles, qk2, 1, BLOCK_N, STAGES, LIVE)),
            (_g_consumer_par2, (q1_smem, k1, v1, vh2, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, w0 + 64, t_begin,
                                t_end, n_tiles, qk2, 0, BLOCK_N, STAGES, LIVE)),
            (_g_consumer_par3, (q1_smem, k1, v1, vh3, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, w1 + 64, t_begin,
                                t_end, n_tiles, qk2, 1, BLOCK_N, STAGES, LIVE)),
            (_g_loader, (pt_row, kc_ptr, vc_ptr, k0, k1, v0, v1, ready, empty, hp, t_begin, t_end, n_tiles, ROWB,
                         PAGE, BLOCK_N, STAGES, LW)),
        ], [4, 4, 4, LW], [REGC, REGC, REGC, REGL])
    else:
        wsb = slots + s * 128  # workspace rows: [.., kv head, j*8 + g]
        gl.warp_specialize([
            (_g_consumer, (q0_smem, k0, v0, vh0, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, wsb, t_begin, t_end,
                           n_tiles, qk2, BLOCK_N, STAGES, LIVE, FENCE_REL)),
            (_g_consumer1, (q1_smem, k1, v1, vh1, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, wsb + 64, t_begin, t_end,
                            n_tiles, qk2, BLOCK_N, STAGES, LIVE, FENCE_REL)),
            (_g_loader, (pt_row, kc_ptr, vc_ptr, k0, k1, v0, v1, ready, empty, hp, t_begin, t_end, n_tiles, ROWB, PAGE,
                         BLOCK_N, STAGES, LW)),
        ], [4, LW], [232, 80])



# -----------------------------------------------------------------------------------------------------
# Decode (q_len = 1) full-attention layers: same warp-specialized loader, SWAP-AB consumers (tokens on the
# wgmma M dimension, the 8 query rows of a kv head on N = 8), so no padded query rows:
#     S^T[N_tok, 8] = K_h[N_tok, 64] @ Q_h^T        (fp8 wgmma: A = K ring, B = Q^T, both K-major)
#     O^T[64, 8]   += V_h^T[64, N_tok] @ P^T[N_tok, 8] (f16 wgmma: A = V f16 smem (M-major), B = P^T smem)
# 16 exps per token instead of 128 with an m64 query tile.
# -----------------------------------------------------------------------------------------------------
@gluon.jit
def _g_consumer_t(qt_smem, k_ring, v_ring, vh_ring, p_smem, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, ws_base,
                  t_begin, t_end, n_tiles, qk2, BLOCK_N: gl.constexpr, STAGES: gl.constexpr, NQ: gl.constexpr):
    s_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, NQ, 32])
    o_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, NQ, 16])
    v_l: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])
    m_i = gl.full([NQ], float("-inf"), gl.float32, layout=gl.SliceLayout(0, s_l))
    l_i = gl.zeros([NQ], gl.float32, layout=gl.SliceLayout(0, s_l))
    o = gl.zeros([64, NQ], gl.float32, layout=o_l)
    s0 = gl.zeros([BLOCK_N, NQ], gl.float32, layout=s_l)
    nrow = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, s_l))
    for i in range(n_tiles):
        s = i % STAGES
        mbarrier.wait(ready.index(s), (i // STAGES) & 1)
        fence_async_shared()
        sacc = warpgroup_mma(k_ring.index(s), qt_smem.permute((1, 0)), s0, use_acc=False, is_async=True)
        vh = vh_ring.index(i % 2)
        vh.store(v_ring.index(s).load(v_l).to(gl.float16))
        sacc = warpgroup_mma_wait(num_outstanding=0, deps=(sacc, ))
        fence_async_shared()
        mbarrier.arrive(empty.index(s), count=1)
        if t_begin + (i + 1) * BLOCK_N <= t_end:
            sc = sacc
        else:
            tpos = t_begin + i * BLOCK_N + nrow
            sc = gl.where(gl.expand_dims(tpos < t_end, 1), sacc, float("-inf"))
        m_new = gl.maximum(m_i, gl.max(sc, axis=0) * qk2)
        m_use = gl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = gl.exp2(m_i - m_use)
        p = gl.exp2(gl.fma(sc, gl.full_like(sc, qk2), gl.expand_dims(8.0 - m_use, 0)))
        l_i = l_i * alpha + gl.sum(p, axis=0)
        p_smem.store(p.to(gl.float16))
        fence_async_shared()
        o = o * gl.expand_dims(gl.convert_layout(alpha, gl.SliceLayout(0, o_l)), 0)
        o = warpgroup_mma(vh.permute((1, 0)), p_smem, o, is_async=True)
        o = warpgroup_mma_wait(num_outstanding=0, deps=(o, ))
        m_i = m_new
    cq = gl.arange(0, NQ, layout=gl.SliceLayout(0, s_l))
    gl.store(ws_m_ptr + ws_base + cq, m_i)
    gl.store(ws_l_ptr + ws_base + cq, l_i)
    dd = gl.arange(0, 64, layout=gl.SliceLayout(1, o_l))
    qq = gl.arange(0, NQ, layout=gl.SliceLayout(0, o_l))
    gl.store(ws_o_ptr + gl.expand_dims(dd, 1) + gl.expand_dims((ws_base + qq) * 64, 0), o)


@gluon.jit
def _g_consumer_t1(qt_smem, k_ring, v_ring, vh_ring, p_smem, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, ws_base,
                   t_begin, t_end, n_tiles, qk2, BLOCK_N: gl.constexpr, STAGES: gl.constexpr, NQ: gl.constexpr):
    _g_consumer_t(qt_smem, k_ring, v_ring, vh_ring, p_smem, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, ws_base,
                  t_begin, t_end, n_tiles, qk2, BLOCK_N, STAGES, NQ)


@gluon.jit
def _g_decode_full_kernel(qkv_ptr, seq_ptr, pt_ptr, loc_ptr, kc_ptr, vc_ptr, ksc_ptr, vsc_ptr, ws_m_ptr, ws_l_ptr,
                          ws_o_ptr, pt_stride, qkv_stride, qk_scale, eps,
                          S: gl.constexpr, HP: gl.constexpr, HQ: gl.constexpr, HKV: gl.constexpr, L: gl.constexpr,
                          PAGE: gl.constexpr, BLOCK_N: gl.constexpr, STAGES: gl.constexpr, LW: gl.constexpr,
                          num_warps: gl.constexpr):
    b = gl.program_id(0)
    s = gl.program_id(1)
    hp = gl.program_id(2)
    ROWB: gl.constexpr = HKV * 64
    NQ: gl.constexpr = 8 * L
    seq = gl.load(seq_ptr + b)
    qk2 = qk_scale * gl.load(ksc_ptr)
    chunk = gl.cdiv(gl.cdiv(seq, S), BLOCK_N) * BLOCK_N
    t_begin = s * chunk
    t_end = gl.minimum(t_begin + chunk, seq)
    n_tiles = gl.cdiv(gl.maximum(t_end - t_begin, 0), BLOCK_N)
    # Q^T tiles [NQ, 64] per kv head: row j*8 + g <- q head hp*16 + kvl*8 + g of block token j
    ql: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    rq = gl.arange(0, NQ, layout=gl.SliceLayout(1, ql))
    d = gl.arange(0, 64, layout=gl.SliceLayout(0, ql))
    offq = gl.expand_dims((b * L + rq // 8).to(gl.int64) * qkv_stride + (hp * 16 + rq % 8) * 64, 1) + gl.expand_dims(d, 0)
    y0 = gl.load(qkv_ptr + offq).to(gl.float32)
    y1 = gl.load(qkv_ptr + offq + 512).to(gl.float32)
    qtl: gl.constexpr = gl.NVMMASharedLayout.get_default_for([NQ, 64], gl.float8e4nv)
    q0 = (y0 * gl.expand_dims(gl.rsqrt(gl.sum(y0 * y0, axis=1) / 64 + eps), 1)).to(gl.float8e4nv)
    q1 = (y1 * gl.expand_dims(gl.rsqrt(gl.sum(y1 * y1, axis=1) / 64 + eps), 1)).to(gl.float8e4nv)
    qt0 = gl.allocate_shared_memory(gl.float8e4nv, [NQ, 64], qtl, q0)
    qt1 = gl.allocate_shared_memory(gl.float8e4nv, [NQ, 64], qtl, q1)
    slots = ((b * HP + hp) * (S + 1)).to(gl.int64) * 128  # S split partials + 1 new-token partial
    if s == S - 1:
        k_scale = gl.load(ksc_ptr)
        v_scale = gl.load(vsc_ptr)
        _g_new_partial(qkv_ptr, loc_ptr, kc_ptr, vc_ptr, q0, hp * 2, b, k_scale, v_scale, qk2, eps, qkv_stride,
                       ws_m_ptr, ws_l_ptr, ws_o_ptr, slots + S * 128, NQ, HQ, HKV, L, ql)
        _g_new_partial(qkv_ptr, loc_ptr, kc_ptr, vc_ptr, q1, hp * 2 + 1, b, k_scale, v_scale, qk2, eps, qkv_stride,
                       ws_m_ptr, ws_l_ptr, ws_o_ptr, slots + S * 128 + 64, NQ, HQ, HKV, L, ql)
    kv_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BLOCK_N, 64], gl.float8e4nv)
    vh_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BLOCK_N, 64], gl.float16)
    pl: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BLOCK_N, NQ], gl.float16)
    k0 = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BLOCK_N, 64], kv_layout)
    k1 = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BLOCK_N, 64], kv_layout)
    v0 = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BLOCK_N, 64], kv_layout)
    v1 = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BLOCK_N, 64], kv_layout)
    vh0 = gl.allocate_shared_memory(gl.float16, [2, BLOCK_N, 64], vh_layout)
    vh1 = gl.allocate_shared_memory(gl.float16, [2, BLOCK_N, 64], vh_layout)
    p0 = gl.allocate_shared_memory(gl.float16, [BLOCK_N, NQ], pl)
    p1 = gl.allocate_shared_memory(gl.float16, [BLOCK_N, NQ], pl)
    ready = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    empty = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(STAGES):
        mbarrier.init(ready.index(i), count=LW * 32)
        mbarrier.init(empty.index(i), count=2)
    fence_async_shared()
    pt_row = pt_ptr + b.to(gl.int64) * pt_stride
    wsb = slots + s * 128  # workspace rows: [.., kv head, j*8 + g]
    gl.warp_specialize([
        (_g_consumer_t, (qt0, k0, v0, vh0, p0, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, wsb, t_begin, t_end,
                         n_tiles, qk2, BLOCK_N, STAGES, NQ)),
        (_g_consumer_t1, (qt1, k1, v1, vh1, p1, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, wsb + 64, t_begin, t_end,
                          n_tiles, qk2, BLOCK_N, STAGES, NQ)),
        (_g_loader, (pt_row, kc_ptr, vc_ptr, k0, k1, v0, v1, ready, empty, hp, t_begin, t_end, n_tiles, ROWB, PAGE,
                     BLOCK_N, STAGES, LW)),
    ], [4, LW], [232, 80])


@triton.jit
def _g_merge_kernel(ws_m_ptr, ws_l_ptr, ws_o_ptr, qkv_ptr, out_ptr, vsc_ptr, qkv_stride, eps,
                    NS: tl.constexpr, SP2: tl.constexpr, SB: tl.constexpr, HP: tl.constexpr, HQ: tl.constexpr,
                    HKV: tl.constexpr, L: tl.constexpr):
    """One output row (block token j, q head): merge of the NS partials (splits + new tokens) + norm-gate."""
    b = tl.program_id(0)
    hp = tl.program_id(1)
    rr = tl.program_id(2)
    j = rr // 16
    kvl = (rr // 8) % 2
    g = rr % 8
    head = hp * 16 + kvl * 8 + g
    r = kvl * 64 + j * 8 + g
    d = tl.arange(0, 64)
    tok = (b * L + j).to(tl.int64)
    gt = tl.load(qkv_ptr + tok * qkv_stride + (HQ + 2 * HKV) * 64 + head * 64 + d).to(tl.float32)
    base = ((b * HP + hp) * NS).to(tl.int64)
    si = tl.arange(0, SP2)
    smk = si < NS
    ms = tl.load(ws_m_ptr + (base + si) * 128 + r, mask=smk, other=float("-inf"))
    ls = tl.load(ws_l_ptr + (base + si) * 128 + r, mask=smk, other=0.0)
    mx = tl.max(ms, axis=0)
    l = tl.sum(tl.where(smk, tl.math.exp2(ms - mx), 0.0) * ls, axis=0)
    o = tl.zeros([64], tl.float32)
    for s0 in tl.static_range(0, NS, SB):
        sc = s0 + tl.arange(0, SB)
        cm = sc < NS
        wc = tl.where(cm, tl.math.exp2(tl.load(ws_m_ptr + (base + sc) * 128 + r, mask=cm, other=float("-inf")) - mx), 0.0)
        oc = tl.load(ws_o_ptr + ((base + sc) * 128 + r)[:, None] * 64 + d[None, :], mask=cm[:, None], other=0.0)
        o += tl.sum(wc[:, None] * oc, axis=0)
    o = o / l * tl.load(vsc_ptr)
    ro = tl.rsqrt(tl.sum(o * o, axis=0) / 64 + eps)
    tl.store(out_ptr + tok * (HQ * 64) + head * 64 + d, (o * ro * tl.sigmoid(gt)).to(tl.bfloat16))


VERIFY_FULL = {"block_n": 128, "stages": 3, "lw": 4, "ctas": 132, "fence_rel": 1}
VERIFY_QUAD = {"min_work": 16, "block_n": 64, "stages": 6, "regc": 120, "regl": 24}


DECODE_FULL = {"block_n": 128, "stages": 3, "lw": 2, "ctas": 132}


def _full_gluon(data, swap_ab):
    """Full-attention layers: Gluon split-KV over the cached tokens (+ the new tokens as one more partial, written by
    the last split's CTA) and a Triton merge + norm-gate kernel."""
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV = cfg["num_q_heads"], cfg["num_kv_heads"]
    HP = HKV // 2
    tune = DECODE_FULL if swap_ab else VERIFY_FULL
    qkv = data["qkv"]
    dev = qkv.device
    S = max(1, min(256, tune["ctas"] // (B * HP)))
    quad = (not swap_ab) and B * HP >= VERIFY_QUAD["min_work"]  # 4 consumer warpgroups for the batched verify
    if quad:
        tune = dict(tune, **VERIFY_QUAD)
    NSL = 2 * S + 1 if quad else S + 1  # split partials + the new-token partial
    ws_m = torch.empty(B * HP * NSL * 128, dtype=torch.float32, device=dev)
    ws_l = torch.empty_like(ws_m)
    ws_o = torch.empty(B * HP * NSL * 128 * 64, dtype=torch.float32, device=dev)
    out = torch.empty((B, L, HQ * 64), dtype=torch.bfloat16, device=dev)
    qk_scale = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
    qkv_stride = qkv.shape[-1]
    if swap_ab:
        _g_decode_full_kernel[(B, S, HP)](
            qkv, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],
            data["k_scale"], data["v_scale"], ws_m, ws_l, ws_o, data["page_table"].stride(0), qkv_stride, qk_scale,
            1e-5, S=S, HP=HP, HQ=HQ, HKV=HKV, L=L, PAGE=cfg["page_size"], BLOCK_N=tune["block_n"],
            STAGES=tune["stages"], LW=tune["lw"], num_warps=4)
    else:
        _g_verify_full_kernel[(B, S, HP)](
            qkv, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],
            data["k_scale"], data["v_scale"], ws_m, ws_l, ws_o, data["page_table"].stride(0), qkv_stride, qk_scale,
            1e-5, S=S, HP=HP, HQ=HQ, HKV=HKV, L=L, PAGE=cfg["page_size"], BLOCK_N=tune["block_n"],
            STAGES=tune["stages"], LW=tune["lw"], num_warps=4, FENCE_REL=bool(tune["fence_rel"]), QUAD=quad,
            REGC=tune.get("regc", 120), REGL=tune.get("regl", 24))
    sp2 = triton.next_power_of_2(NSL)
    _g_merge_kernel[(B, HP, 16 * L)](
        ws_m, ws_l, ws_o, qkv, out, data["v_scale"], qkv_stride, 1e-5,
        NS=NSL, SP2=sp2, SB=min(32, sp2), HP=HP, HQ=HQ, HKV=HKV, L=L, num_warps=1)
    return out


# -----------------------------------------------------------------------------------------------------
# V1F: bs1 verify full (batch 1, one kv-head pair, q_len 8, full layer) in ONE launch, replacing
# _g_verify_full_kernel + _g_merge_kernel there. S = 132 CTAs = 66 token splits x 2 kv heads, 1 CTA per SM
# (~190 KB smem, 384 threads), all resident at once (grid <= #SMs, checked on the host).
#
#   CTA s: kv head h = s // 66, split k = s % 66 (1280 tokens = 10 tiles of 128 at ctx 80K)
#   kernel entry -> loader warps: page rows of the split's first tiles (SPEC at page 1: from
#                   page_table.shape, checked against seq on device) -> cp.async ring of head h's
#                   64 B K / V half rows (6 stages x 16 KB)
#                -> V^T warps (2): each landed tile's fp8 V [128 tok, 64 d] -> V^T [64, 128] fp8 ring slot (4x4
#                   byte transposes of int32 words in registers; k in FA3 order, rows rho = (d % 4) * 16 + d / 4)
#                -> consumer warpgroups P = 0 / 1: own q tile (rmsnorm, fp8, in registers), tiles P, P + 2, ...:
#                   S = Q K^T (fp8 wgmma) | online softmax (P with the 2^8 offset) as e4m3 codes straight
#                   from the scores (R-IEXP16: f16x2 FMA + clamp + byte prmt, no MUFU per element; row sums
#                   of the quantized P from a ones-column wgmma) | O += P8 V (fp8 wgmma, B = the V^T slot);
#                   O's columns in rho order;
#                   [P = 0, last split: the 8 new tokens: norm, fp8, cache store, causal partial in slot 66,
#                   stored in rho order]; P = 0 (first tiles: usually done first) hands (m, l, O) to P = 1
#                   through a swizzled smem buffer; P = 1 merges both, stores the CTA's partial (slot k of
#                   head h, m / l as [row, slot]) and releases it: partition barrier + one release atomic
#                   on cnt[0] per CTA                                        (S arrivals per call)
#   CTA s < 128  -> wait cnt[0] == S (ld.acquire polls), merge row s (kv head s // 64) over its head's 67 slots (2.2 MB of
#                   fp32 partials in all, L2-resident; the 4 warps split the 64 columns, lanes split the
#                   slots) -> rmsnorm * sigmoid(gate) -> out (columns rho -> dims sigma(rho) on the gate load
#                   and the output store)
#   every CTA    -> cnt[32] += 1; the last one zeroes cnt[0] and cnt[32] (zero at every call start:
#                   nothing carried across calls; the buffer is zeroed once, eagerly)
#
# Local GH200 (judge-style graph replay): ~13.0 us cold L2 (11.2 us L2-warm) vs 17.6-18.1 us for the two-kernel base path.
# Steps (EXPERIMENTS.md, V1F): fused merge alone -0.4 us; loader at kernel entry -1 us; head split (half the
# partial bytes, the two warpgroups out of lockstep on alternating tiles) -1.4 us; acquire-load poll instead
# of volatile poll + fence.acq_rel -0.55 us; the later warpgroup merges and releases (no handoff back + join
# before the release) -0.45 us; FA3 FP8 PV (e4m3 P, V^T by a 2-warp partition, no f16 V copy) -0.4..-0.5 us;
# R-IEXP16 softmax (no MUFU per element) -0.5 us cold / -1.5 us L2-warm;
# flag / LL progressive
# merges lose (gpu-scope fences under load take microseconds).
# -----------------------------------------------------------------------------------------------------
@gluon.jit
def _v1f_ld_acquire_s(p):
    """Scalar ld.acquire.gpu (one per poll): observing the counter's final value synchronizes with every CTA's
    release RMW on it (one release sequence), with no reader-side fence (a fence.acq_rel.gpu here costs ~0.5 us)."""
    return gl.inline_asm_elementwise("ld.acquire.gpu.global.b32 $0, [$1];", "=r,l", [p], dtype=gl.int32,
                                     is_pure=False, pack=1)


@gluon.jit
def _v1f_arrive_rel(cnt_ptr, lead):
    """lead: per-thread [128] bool, true in one thread of the calling partition: atomicAdd(cnt, 1) with release
    semantics at gpu scope (cumulative over the partition's stores ordered before it by a partition barrier)."""
    return gl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, 0;\n"
        "  @p atom.release.gpu.global.add.u32 $0, [$1], 1; }",
        "=r,l,r", [cnt_ptr + gl.zeros_like(lead.to(gl.int32)), lead.to(gl.int32)], dtype=gl.int32,
        is_pure=False, pack=1)


@gluon.jit
def _v1f_exit_add(cnt_ptr, lead):
    """lead (per-thread [128] bool, true in one thread): old = atomicAdd(cnt + 32, 1) in that thread (relaxed);
    returns old there (S - 1 = the last CTA to leave), -1 elsewhere."""
    return gl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, -1;\n"
        "  @p atom.relaxed.gpu.global.add.u32 $0, [$1], 1; }",
        "=r,l,r", [cnt_ptr + 32 + gl.zeros_like(lead.to(gl.int32)), lead.to(gl.int32)], dtype=gl.int32,
        is_pure=False, pack=1)


@gluon.jit
def _v1f_exit_reset(cnt_ptr, old, S: gl.constexpr):
    """The last CTA to leave (old == S - 1) zeroes both counters for the next call."""
    last = (old == S - 1).to(gl.int32)
    return gl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, 0;\n"
        "  @p st.relaxed.gpu.global.u32 [$1], 0; @p st.relaxed.gpu.global.u32 [$1+128], 0; }",
        "=r,l,r", [cnt_ptr + gl.zeros_like(old), last], dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _v1f_hs_loader(pt_ptr, seq_ptr, kc_ptr, vc_ptr, kr, vr, ready, empty, k, h, seq_guess,
                   SH: gl.constexpr, ROWB: gl.constexpr, PAGE: gl.constexpr, BLOCK_N: gl.constexpr,
                   STAGES: gl.constexpr, LW: gl.constexpr, SPEC: gl.constexpr):
    """Head-split loader: split k of SH, kv head h only (64 B half rows of K and V)."""
    blk: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [LW, 1], [1, 0])
    n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, blk))
    c = gl.arange(0, 64, layout=gl.SliceLayout(0, blk))
    col = gl.expand_dims((h * 64 + c).to(gl.int64), 0)
    if SPEC:
        chunk_g = gl.cdiv(gl.cdiv(seq_guess, SH), BLOCK_N) * BLOCK_N
        tb_g = k * chunk_g
        te_g = gl.minimum(tb_g + chunk_g, seq_guess)
        idx0 = _g_idx(pt_ptr, tb_g, te_g, n, PAGE)
        idx1 = _g_idx(pt_ptr, tb_g + BLOCK_N, te_g, n, PAGE)
        seq = gl.load(seq_ptr)
        chunk = gl.cdiv(gl.cdiv(seq, SH), BLOCK_N) * BLOCK_N
        t_begin = k * chunk
        t_end = gl.minimum(t_begin + chunk, seq)
        if seq != seq_guess:
            idx0 = _g_idx(pt_ptr, t_begin, t_end, n, PAGE)
            idx1 = _g_idx(pt_ptr, t_begin + BLOCK_N, t_end, n, PAGE)
    else:
        seq = gl.load(seq_ptr)
        chunk = gl.cdiv(gl.cdiv(seq, SH), BLOCK_N) * BLOCK_N
        t_begin = k * chunk
        t_end = gl.minimum(t_begin + chunk, seq)
        idx0 = _g_idx(pt_ptr, t_begin, t_end, n, PAGE)
        idx1 = _g_idx(pt_ptr, t_begin + BLOCK_N, t_end, n, PAGE)
    n_tiles = gl.cdiv(gl.maximum(t_end - t_begin, 0), BLOCK_N)
    for i in range(n_tiles):
        st = i % STAGES
        ph = (i // STAGES) & 1
        idx2 = _g_idx(pt_ptr, t_begin + (i + 2) * BLOCK_N, t_end, n, PAGE)
        tm = gl.expand_dims(t_begin + i * BLOCK_N + n < t_end, 1)
        base = gl.expand_dims(idx0 * ROWB, 1)
        mbarrier.wait(empty.index(st), ph ^ 1)
        async_copy.async_load(kr.index(st), kc_ptr + (base + col), mask=tm)
        async_copy.async_load(vr.index(st), vc_ptr + (base + col), mask=tm)
        async_copy.mbarrier_arrive(ready.index(st), increment_count=False)
        idx0 = idx1
        idx1 = idx2


@gluon.jit
def _v1f_t4x4w(x):
    """Each thread's 4 int32 words = 4 tokens x 4 fp8 dims -> 4 words = 4 dims x those 4 tokens (4x4 byte transpose
    in registers: 8 prmt; the words stay packed, so no byte unpacking)."""
    return gl.inline_asm_elementwise(
        "{ .reg .b32 t0, t1, t2, t3;\n"
        "  prmt.b32 t0, $4, $5, 0x5140; prmt.b32 t1, $4, $5, 0x7362;\n"
        "  prmt.b32 t2, $6, $7, 0x5140; prmt.b32 t3, $6, $7, 0x7362;\n"
        "  prmt.b32 $0, t0, t2, 0x5410; prmt.b32 $1, t0, t2, 0x7632;\n"
        "  prmt.b32 $2, t1, t3, 0x5410; prmt.b32 $3, t1, t3, 0x7632; }",
        "=r,=r,=r,=r,r,r,r,r", [x], dtype=gl.int32, is_pure=True, pack=4)


@gluon.jit
def _v1f_vt_part(seq_ptr, vr, vt_ring, ready, empty, vh_ready, vh_empty, k,
                 SH: gl.constexpr, STAGES: gl.constexpr, NVH: gl.constexpr):
    """V^T partition (2 warps): every tile of the split, in order: fp8 V [128 tok, 64 d] (ring slot, viewed as int32
    words [128, 16]) -> V^T [64, 128] fp8 (slot j % NVH of the V^T ring), the B operand of the fp8 PV wgmma.
    k order (FA3): V^T word kw = 8b + 4j + L holds tokens 32b + 16j + 2L + {0, 1, 8, 9}, the column order in which
    the S accumulator registers hold P, so P feeds the PV wgmma as it stands. Rows rho = (d % 4) * 16 + d // 4
    (each stmatrix row group is 8 consecutive rows: no bank conflicts). Then releases the V ring slot (empty: the
    second of its two arrivals) and publishes the V^T slot (vh_ready)."""
    seq = gl.load(seq_ptr)
    chunk = gl.cdiv(gl.cdiv(seq, SH), 128) * 128
    t_begin = k * chunk
    t_end = gl.minimum(t_begin + chunk, seq)
    n_tiles = gl.cdiv(gl.maximum(t_end - t_begin, 0), 128)
    # each thread: tokens t + {0, 1, 8, 9} (registers e, gg: one 4x4 transpose) of word columns w, w + 8, ...
    cl: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[1, 0], [8, 0], [0, 8], [64, 0], [32, 0]], lane_bases=[[2, 0], [4, 0], [0, 1], [0, 2], [0, 4]],
        warp_bases=[[16, 0]], block_bases=[], shape=[128, 16])
    for j in range(n_tiles):
        st = j % STAGES
        sl = j % NVH
        mbarrier.wait(ready.index(st), (j // STAGES) & 1)
        mbarrier.wait(vh_empty.index(sl), ((j // NVH) & 1) ^ 1)
        vw = vr.index(st)._reinterpret(gl.int32, [128, 16], gl.NVMMASharedLayout(64, 32))
        vtx = _v1f_t4x4w(vw.load(cl))
        # (token = 32b + 16j + 8gg + 2L + e, w) -> (rho = (2gg + e) * 16 + w, kw = 8b + 4j + L)
        vty = gl.reshape(gl.permute(gl.reshape(vtx, [4, 2, 2, 4, 2, 16]), (2, 4, 5, 0, 1, 3)), [64, 32])
        vt_ring.index(sl)._reinterpret(gl.int32, [64, 32], gl.NVMMASharedLayout(128, 32)).store(vty)
        fence_async_shared()
        mbarrier.arrive(vh_ready.index(sl), count=1)
        mbarrier.arrive(empty.index(st), count=1)


@gluon.jit
def _v1f_h2(x):
    """fp32 -> f16x2 bits with both halves = f16(x) (round to nearest)."""
    return gl.inline_asm_elementwise("cvt.rn.f16x2.f32 $0, $1, $1;", "=r,f", [x], dtype=gl.int32, is_pure=True,
                                     pack=1)


@gluon.jit
def _v1f_iexp4(s, c8, bh):
    """R-IEXP16 (RADICAL C43, as A5's ie_code): e4m3 code of P = 2^(s cs + 8 - u) per score s: one f16x2 FMA puts
    1536 + round(8 (s cs + 8 - u) + 56 - 0.5) into [1024, 2048) (ulp 1: the code is the low byte), a max clamps at
    code 0 (1536 = 0x6600); no MUFU. c8 = f16x2(8 cs), bh = f16x2(8 (8 - u) + 56 + 1536 - 0.5) of the score's row.
    Pack 4 = the accumulator's (row g: c, c + 1), (row g + 8: c, c + 1) -> 4 code bytes in that order."""
    return gl.inline_asm_elementwise(
        "{ .reg .b32 h0, h1, z;\n"
        "  mov.b32 z, 0x66006600;\n"
        "  cvt.rn.f16x2.f32 h0, $2, $1; cvt.rn.f16x2.f32 h1, $4, $3;\n"
        "  fma.rn.f16x2 h0, h0, $5, $9; fma.rn.f16x2 h1, h1, $7, $11;\n"
        "  max.f16x2 h0, h0, z; max.f16x2 h1, h1, z;\n"
        "  prmt.b32 $0, h0, h1, 0x6420; }",
        "=r,f,f,f,f,r,r,r,r,r,r,r,r", [s, c8, bh], dtype=gl.int8, is_pure=True, pack=4)


@gluon.jit
def _v1f_iexp8(s, c8, bh):
    """_v1f_iexp4's codes for 8 accumulator elements e = b0 + 2 b1 + 4 b2 (b0: column + 1, b1: row + 8, b2: column
    + 8), packed as the fp8 A fragment wants them: word 0 = row g (c, c + 1, c + 8, c + 9), word 1 = row g + 8
    (A5's prmt 0x6420 pairs). The result's register bits b1 / b2 are swapped (row + 8 <-> column + 8): undone by a
    layout-only relabel at the caller."""
    return gl.inline_asm_elementwise(
        "{ .reg .b32 h0, h1, h2, h3, z;\n"
        "  mov.b32 z, 0x66006600;\n"
        "  cvt.rn.f16x2.f32 h0, $3, $2; cvt.rn.f16x2.f32 h1, $5, $4;\n"
        "  cvt.rn.f16x2.f32 h2, $7, $6; cvt.rn.f16x2.f32 h3, $9, $8;\n"
        "  fma.rn.f16x2 h0, h0, $10, $18; fma.rn.f16x2 h1, h1, $12, $20;\n"
        "  fma.rn.f16x2 h2, h2, $14, $22; fma.rn.f16x2 h3, h3, $16, $24;\n"
        "  max.f16x2 h0, h0, z; max.f16x2 h1, h1, z; max.f16x2 h2, h2, z; max.f16x2 h3, h3, z;\n"
        "  prmt.b32 $0, h0, h2, 0x6420; prmt.b32 $1, h1, h3, 0x6420; }",
        "=r,=r,f,f,f,f,f,f,f,f,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r", [s, c8, bh], dtype=gl.int8, is_pure=True, pack=8)


@gluon.jit
def _v1f_hs_cons(qkv_ptr, seq_ptr, loc_ptr, kc_ptr, vc_ptr, ksc_ptr, vsc_ptr, q_smem, kn_smem, vn_smem, kr, vr,
                 cnt_ptr, vt_ring, vh_ready, vh_empty, ones8, xo, xm, xl, xbar, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, k,
                 h, qkv_stride, qk_scale,
                 eps, P: gl.constexpr, SH: gl.constexpr, NSH: gl.constexpr, HQ: gl.constexpr, HKV: gl.constexpr,
                 L: gl.constexpr, BLOCK_N: gl.constexpr, STAGES: gl.constexpr, NVH: gl.constexpr):
    """Head-split consumer P (0 / 1): tiles P, P + 2, ... of split k, kv head h, FA3 FP8 PV over the V^T ring (O's
    columns in rho order, see _v1f_vt_part); P = 0 hands its partial to P = 1
    through smem (xo, xm, xl, xbar); P = 1 merges both, stores the CTA's partial (slot k of head h) and releases it
    (partition barrier + one release atomic on cnt)."""
    LIVE: gl.constexpr = 8 * L
    seq = gl.load(seq_ptr)
    k_scale = gl.load(ksc_ptr)
    qk2 = qk_scale * k_scale
    ql: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    r = gl.arange(0, 64, layout=gl.SliceLayout(1, ql))
    d = gl.arange(0, 64, layout=gl.SliceLayout(0, ql))
    offq = gl.expand_dims((r // 8).to(gl.int64) * qkv_stride + (h * 8 + r % 8) * 64, 1) + gl.expand_dims(d, 0)
    x = gl.load(qkv_ptr + offq, mask=gl.expand_dims(r < LIVE, 1), other=0.0).to(gl.float32)
    q_smem.store((x * gl.expand_dims(gl.rsqrt(gl.sum(x * x, axis=1) / 64 + eps), 1)).to(gl.float8e4nv))
    fence_async_shared()
    chunk = gl.cdiv(gl.cdiv(seq, SH), BLOCK_N) * BLOCK_N
    t_begin = k * chunk
    t_end = gl.minimum(t_begin + chunk, seq)
    n_tiles = gl.cdiv(gl.maximum(t_end - t_begin, 0), BLOCK_N)
    if P == 0:
        if k == SH - 1:
            v_scale = gl.load(vsc_ptr)
            NP: gl.constexpr = 16
            jn = gl.arange(0, NP, layout=gl.SliceLayout(1, ql))
            nm = gl.expand_dims(jn < L, 1)
            tok = gl.expand_dims(jn.to(gl.int64) * qkv_stride, 1) + gl.expand_dims(d, 0)
            kx = gl.load(qkv_ptr + tok + HQ * 64 + h * 64, mask=nm, other=0.0).to(gl.float32)
            vx = gl.load(qkv_ptr + tok + (HQ + HKV) * 64 + h * 64, mask=nm, other=0.0).to(gl.float32)
            loc = gl.load(loc_ptr + jn, mask=jn < L, other=0).to(gl.int64)
            k8 = (kx * gl.expand_dims(gl.rsqrt(gl.sum(kx * kx, axis=1) / 64 + eps), 1) / k_scale).to(gl.float8e4nv)
            v8 = (vx / v_scale).to(gl.float8e4nv)
            dst = gl.expand_dims(loc * (HKV * 64) + h * 64, 1) + gl.expand_dims(d, 0)
            gl.store(kc_ptr + dst, k8, mask=nm)
            gl.store(vc_ptr + dst, v8, mask=nm)
            kn_smem.store(k8)
            vn_smem.store(v8.to(gl.float16))
            fence_async_shared()
            sn_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1],
                                                           instr_shape=[16, NP, 32])
            on_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1],
                                                           instr_shape=[16, 64, 16])
            pn_l: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=on_l, k_width=2)
            sn = warpgroup_mma(q_smem, kn_smem.permute((1, 0)), gl.zeros([64, NP], gl.float32, layout=sn_l),
                               use_acc=False)
            rn = gl.arange(0, 64, layout=gl.SliceLayout(1, sn_l))
            cn = gl.arange(0, NP, layout=gl.SliceLayout(0, sn_l))
            vis = (gl.expand_dims(cn, 0) <= gl.expand_dims(rn // 8, 1)) & gl.expand_dims(cn < L, 0)
            scn = gl.where(vis, sn * qk2, float("-inf"))
            mn = gl.max(scn, axis=1)
            pn = gl.exp2(scn - gl.expand_dims(mn, 1) + 8.0)
            ln = gl.sum(pn, axis=1)
            on = warpgroup_mma(gl.convert_layout(pn.to(gl.float16), pn_l), vn_smem,
                               gl.zeros([64, 64], gl.float32, layout=on_l), use_acc=False)
            gl.store(ws_m_ptr + (h * 64 + rn) * NSH + SH, mn, mask=rn < LIVE)
            gl.store(ws_l_ptr + (h * 64 + rn) * NSH + SH, ln, mask=rn < LIVE)
            ron = gl.arange(0, 64, layout=gl.SliceLayout(1, on_l))
            con = gl.arange(0, 64, layout=gl.SliceLayout(0, on_l))
            # partials keep the PV's column order: dim c -> column rho(c) = (c % 4) * 16 + c // 4
            gl.store(ws_o_ptr + gl.expand_dims((SH * 128 + h * 64 + ron) * 64, 1)
                     + gl.expand_dims((con % 4) * 16 + con // 4, 0), on, mask=gl.expand_dims(ron < LIVE, 1))
    s_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BLOCK_N, 32])
    o_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 32])
    p_l: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=o_l, k_width=4)
    o8_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 8, 32])
    p8_l: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=o8_l, k_width=4)
    gl.static_assert(BLOCK_N == 128)
    m_i = gl.full([64], float("-inf"), gl.float32, layout=gl.SliceLayout(1, s_l))
    l_i = gl.zeros([64], gl.float32, layout=gl.SliceLayout(1, s_l))
    o = gl.zeros([64, 64], gl.float32, layout=o_l)
    s0 = gl.zeros([64, BLOCK_N], gl.float32, layout=s_l)
    ncol = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, s_l))
    qa = q_smem.load(gl.DotOperandLayout(operand_index=0, parent=s_l, k_width=4))   # Q in registers (RS wgmma)
    c8 = gl.expand_dims(_v1f_h2(gl.full([64], 8.0, gl.float32, layout=gl.SliceLayout(1, s_l)) * qk2), 1)
    z8 = gl.zeros([64, 8], gl.float32, layout=o8_l)
    for i in range(P, n_tiles, 2):
        st = i % STAGES
        mbarrier.wait(ready.index(st), (i // STAGES) & 1)
        fence_async_shared()
        sacc = warpgroup_mma(qa, kr.index(st).permute((1, 0)), s0, use_acc=False, is_async=True)
        sacc = warpgroup_mma_wait(num_outstanding=0, deps=(sacc, ))
        fence_async_shared()
        mbarrier.arrive(empty.index(st), count=1)
        if t_begin + (i + 1) * BLOCK_N <= t_end:
            sc = sacc
        else:
            tpos = t_begin + i * BLOCK_N + ncol
            sc = gl.where(gl.expand_dims(tpos < t_end, 0), sacc, float("-inf"))
        m_new = gl.maximum(m_i, gl.max(sc, axis=1) * qk2)
        m_use = gl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = gl.exp2(m_i - m_use)
        # R-IEXP16: P as e4m3 codes straight from the scores (f16x2 FMA + clamp + byte prmt, no MUFU), in the fp8 A
        # fragment's byte order; the relabel undoes _v1f_iexp8's row + 8 <-> column + 8 register swap
        bh = gl.expand_dims(_v1f_h2(8.0 * (8.0 - m_use) + 1591.5), 1)
        t8 = _v1f_iexp8(sc, c8, bh)
        t8 = gl.reshape(gl.permute(gl.reshape(t8, [4, 2, 8, 8, 2, 8]), (0, 4, 2, 3, 1, 5)), [64, BLOCK_N])
        p8 = t8.to(gl.float8e4nv, bitcast=True)
        o = o * gl.expand_dims(gl.convert_layout(alpha, gl.SliceLayout(1, o_l)), 1)
        m_i = m_new
        # P (in (0, 256]) with its columns relabeled to V^T's k order (digits gg <-> L): the codes' registers are
        # the fp8 A fragment as they stand (no shuffles)
        pp = gl.reshape(gl.permute(gl.reshape(p8, [64, 4, 2, 2, 4, 2]), (0, 1, 2, 4, 3, 5)), [64, 128])
        vt = vt_ring.index(i % NVH)
        mbarrier.wait(vh_ready.index(i % NVH), (i // NVH) & 1)
        o = warpgroup_mma(gl.convert_layout(pp, p_l), vt.permute((1, 0)), o, is_async=True)
        # exact row sums of the quantized P: P8 x ones [128, 8] (A5's ones column)
        lt = warpgroup_mma(gl.convert_layout(pp, p8_l), ones8.permute((1, 0)), z8, use_acc=False, is_async=True)
        o, lt = warpgroup_mma_wait(num_outstanding=0, deps=(o, lt))
        l_i = l_i * alpha + gl.convert_layout(gl.max(lt, axis=1), gl.SliceLayout(1, s_l))
        mbarrier.arrive(vh_empty.index(i % NVH), count=1)
    if P == 0:
        xm.store(m_i)
        xl.store(l_i)
        xo.store(o)
        mbarrier.arrive(xbar, count=1)
    else:
        mbarrier.wait(xbar, 0)
        m1 = xm.load(gl.SliceLayout(1, s_l))
        l1 = xl.load(gl.SliceLayout(1, s_l))
        o1 = xo.load(o_l)
        mm = gl.maximum(m_i, m1)
        mu = gl.where(mm == float("-inf"), 0.0, mm)
        a0 = gl.exp2(m_i - mu)
        a1 = gl.exp2(m1 - mu)
        l_i = l_i * a0 + l1 * a1
        o = o * gl.expand_dims(gl.convert_layout(a0, gl.SliceLayout(1, o_l)), 1) \
            + o1 * gl.expand_dims(gl.convert_layout(a1, gl.SliceLayout(1, o_l)), 1)
        rs = gl.arange(0, 64, layout=gl.SliceLayout(1, s_l))
        ro = gl.arange(0, 64, layout=gl.SliceLayout(1, o_l))
        co = gl.arange(0, 64, layout=gl.SliceLayout(0, o_l))
        gl.store(ws_o_ptr + gl.expand_dims((k * 128 + h * 64 + ro) * 64, 1) + gl.expand_dims(co, 0), o,
                 mask=gl.expand_dims(ro < LIVE, 1))
        gl.store(ws_m_ptr + (h * 64 + rs) * NSH + k, mm, mask=rs < LIVE)
        gl.store(ws_l_ptr + (h * 64 + rs) * NSH + k, l_i, mask=rs < LIVE)
        # publish: every thread's stores (and P = 0's, via xbar) before one release atomic
        gl.barrier()
        tl1: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
        _v1f_arrive_rel(cnt_ptr, gl.arange(0, 128, layout=tl1) == 0)


@gluon.jit
def _v1f_hs_cons1(qkv_ptr, seq_ptr, loc_ptr, kc_ptr, vc_ptr, ksc_ptr, vsc_ptr, q_smem, kn_smem, vn_smem, kr, vr,
                  cnt_ptr, vt_ring, vh_ready, vh_empty, ones8, xo, xm, xl, xbar, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, k,
                  h, qkv_stride, qk_scale,
                  eps, P: gl.constexpr, SH: gl.constexpr, NSH: gl.constexpr, HQ: gl.constexpr, HKV: gl.constexpr,
                  L: gl.constexpr, BLOCK_N: gl.constexpr, STAGES: gl.constexpr, NVH: gl.constexpr):
    _v1f_hs_cons(qkv_ptr, seq_ptr, loc_ptr, kc_ptr, vc_ptr, ksc_ptr, vsc_ptr, q_smem, kn_smem, vn_smem, kr, vr,
                 cnt_ptr, vt_ring, vh_ready, vh_empty, ones8, xo, xm, xl, xbar, ready, empty, ws_m_ptr, ws_l_ptr, ws_o_ptr, k,
                 h, qkv_stride, qk_scale,
                 eps, P, SH, NSH, HQ, HKV, L, BLOCK_N, STAGES, NVH)


@gluon.jit
def _v1f_merge_row_hs(ws_m_ptr, ws_l_ptr, ws_o_ptr, out_ptr, sg, v_scale, eps, r, dout,
                      NS: gl.constexpr, HQ: gl.constexpr, ol: gl.constexpr):
    """Row r over its kv head's NS slots: O at ((slot * 128 + r) * 64), m / l at (r * NS + slot); partial column
    rho goes to output dim dout = sigma(rho) (sg is already in rho order)."""
    NA: gl.constexpr = 64
    NB: gl.constexpr = 8
    gl.static_assert(NS <= NA + NB)
    sa = gl.arange(0, NA, layout=gl.SliceLayout(1, ol))
    sb = NA + gl.arange(0, NB, layout=gl.SliceLayout(1, ol))
    d = gl.arange(0, 64, layout=gl.SliceLayout(0, ol))
    ra = sa.to(gl.int64) * 128 + r
    rb = sb.to(gl.int64) * 128 + r
    mkb = sb < NS
    oa = gl.load(ws_o_ptr + gl.expand_dims(ra * 64, 1) + gl.expand_dims(d, 0), cache_modifier=".cg")
    ob = gl.load(ws_o_ptr + gl.expand_dims(rb * 64, 1) + gl.expand_dims(d, 0), mask=gl.expand_dims(mkb, 1),
                 other=0.0, cache_modifier=".cg")
    ma = gl.load(ws_m_ptr + r * NS + sa, cache_modifier=".cg")
    la = gl.load(ws_l_ptr + r * NS + sa, cache_modifier=".cg")
    mb = gl.load(ws_m_ptr + r * NS + sb, mask=mkb, other=float("-inf"), cache_modifier=".cg")
    lb = gl.load(ws_l_ptr + r * NS + sb, mask=mkb, other=0.0, cache_modifier=".cg")
    mx = gl.maximum(gl.max(ma, axis=0), gl.max(mb, axis=0))
    wa = gl.exp2(ma - mx)
    wb = gl.where(mkb, gl.exp2(mb - mx), 0.0)
    lt = gl.sum(wa * la, axis=0) + gl.sum(wb * lb, axis=0)
    o = gl.sum(oa * gl.expand_dims(wa, 1), axis=0) + gl.sum(ob * gl.expand_dims(wb, 1), axis=0)
    o = o * (v_scale / lt)
    ro = gl.rsqrt(gl.sum(o * o, axis=0) / 64 + eps)
    j = (r % 64) // 8
    head = (r // 64) * 8 + r % 8
    gl.store(out_ptr + j * (HQ * 64) + head * 64 + dout, (o * ro * sg).to(gl.bfloat16))


@gluon.jit
def _v1f_hs_kernel(qkv_ptr, seq_ptr, pt_ptr, loc_ptr, kc_ptr, vc_ptr, ksc_ptr, vsc_ptr, ws_m_ptr, ws_l_ptr,
                   ws_o_ptr, cnt_ptr, out_ptr, seq_guess, qkv_stride, qk_scale, eps,
                   S: gl.constexpr, HQ: gl.constexpr, HKV: gl.constexpr, L: gl.constexpr,
                   PAGE: gl.constexpr, BLOCK_N: gl.constexpr, STAGES: gl.constexpr, LW: gl.constexpr,
                   num_warps: gl.constexpr, SPEC: gl.constexpr = False, NVH: gl.constexpr = 4):
    """Head-split bs1 verify full: CTA s = split (s % SH) of kv head (s // SH), SH = S / 2 splits per head."""
    s = gl.program_id(1)
    SH: gl.constexpr = S // 2
    NSH: gl.constexpr = SH + 1
    h = s // SH
    k = s % SH
    ROWB: gl.constexpr = HKV * 64
    q_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([64, 64], gl.float8e4nv)
    q0_smem = gl.allocate_shared_memory(gl.float8e4nv, [64, 64], q_layout)
    q1_smem = gl.allocate_shared_memory(gl.float8e4nv, [64, 64], q_layout)
    kn_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([16, 64], gl.float8e4nv)
    vn_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([16, 64], gl.float16)
    kn = gl.allocate_shared_memory(gl.float8e4nv, [16, 64], kn_layout)
    vn = gl.allocate_shared_memory(gl.float16, [16, 64], vn_layout)
    kv_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BLOCK_N, 64], gl.float8e4nv)
    kr = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BLOCK_N, 64], kv_layout)
    vr = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BLOCK_N, 64], kv_layout)
    vt_ring = gl.allocate_shared_memory(gl.float8e4nv, [NVH, 64, BLOCK_N],
                                        gl.NVMMASharedLayout.get_default_for([64, BLOCK_N], gl.float8e4nv))
    vh_ready = gl.allocate_shared_memory(gl.int64, [NVH, 1], mbarrier.MBarrierLayout())
    vh_empty = gl.allocate_shared_memory(gl.int64, [NVH, 1], mbarrier.MBarrierLayout())
    # e4m3 ones [8, 128] (B of the row-sum wgmma; every byte 0x38, so its swizzle is irrelevant)
    ones8 = gl.allocate_shared_memory(gl.float8e4nv, [8, BLOCK_N],
                                      gl.NVMMASharedLayout.get_default_for([8, BLOCK_N], gl.float8e4nv))
    ones8.store(gl.full([8, BLOCK_N], 1.0, gl.float8e4nv, layout=gl.BlockedLayout([1, 8], [2, 16], [4, 1], [1, 0])))
    x_layout: gl.constexpr = gl.SwizzledSharedLayout(2, 1, 8, order=[1, 0])  # 8 B vectors, XOR by row: no conflicts
    x1_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    xo = gl.allocate_shared_memory(gl.float32, [64, 64], x_layout)
    xm = gl.allocate_shared_memory(gl.float32, [64], x1_layout)
    xl = gl.allocate_shared_memory(gl.float32, [64], x1_layout)
    ready = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    empty = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    xbar = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(STAGES):
        mbarrier.init(ready.index(i), count=LW * 32)
        mbarrier.init(empty.index(i), count=2)   # the consumer (K read) + the V^T partition (V read)
    for i in gl.static_range(NVH):
        mbarrier.init(vh_ready.index(i), count=1)
        mbarrier.init(vh_empty.index(i), count=1)
    mbarrier.init(xbar.index(0), count=1)
    fence_async_shared()
    gl.warp_specialize([
        (_v1f_hs_cons, (qkv_ptr, seq_ptr, loc_ptr, kc_ptr, vc_ptr, ksc_ptr, vsc_ptr, q0_smem, kn, vn, kr, vr, cnt_ptr,
                        vt_ring, vh_ready, vh_empty, ones8, xo, xm, xl, xbar.index(0), ready, empty, ws_m_ptr, ws_l_ptr,
                        ws_o_ptr, k, h, qkv_stride, qk_scale, eps, 0, SH, NSH, HQ, HKV, L, BLOCK_N, STAGES, NVH)),
        (_v1f_hs_cons1, (qkv_ptr, seq_ptr, loc_ptr, kc_ptr, vc_ptr, ksc_ptr, vsc_ptr, q1_smem, kn, vn, kr, vr, cnt_ptr,
                         vt_ring, vh_ready, vh_empty, ones8, xo, xm, xl, xbar.index(0), ready, empty, ws_m_ptr, ws_l_ptr,
                         ws_o_ptr, k, h, qkv_stride, qk_scale, eps, 1, SH, NSH, HQ, HKV, L, BLOCK_N, STAGES, NVH)),
        (_v1f_hs_loader, (pt_ptr, seq_ptr, kc_ptr, vc_ptr, kr, vr, ready, empty, k, h, seq_guess, SH, ROWB, PAGE,
                          BLOCK_N, STAGES, LW, SPEC)),
        (_v1f_vt_part, (seq_ptr, vr, vt_ring, ready, empty, vh_ready, vh_empty, k, SH, STAGES, NVH)),
    ], [4, LW, 2], [208, 40, 96])
    ol: gl.constexpr = gl.BlockedLayout([1, 4], [8, 4], [1, 4], [1, 0])
    tl1: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    lead = gl.arange(0, 128, layout=tl1) == 0
    # (this CTA's release atomic was issued by consumer P = 1 after it stored the merged partial)
    if s < 16 * L:
        v_scale = gl.load(vsc_ptr)
        dd = gl.arange(0, 64, layout=gl.SliceLayout(0, ol))
        dd = (dd % 16) * 4 + dd // 16   # partial column rho holds dim sigma(rho)
        j = (s % 64) // 8
        head = (s // 64) * 8 + s % 8
        gt = gl.load(qkv_ptr + j * qkv_stride + (HQ + 2 * HKV) * 64 + head * 64 + dd).to(gl.float32)
        sg = 1.0 / (1.0 + gl.exp(-gt))
        c = _v1f_ld_acquire_s(cnt_ptr)
        while c < S:
            c = _v1f_ld_acquire_s(cnt_ptr)
        old = _v1f_exit_add(cnt_ptr, lead)
        _v1f_merge_row_hs(ws_m_ptr, ws_l_ptr, ws_o_ptr, out_ptr, sg, v_scale, eps, s, dd, NSH, HQ, ol)
        _v1f_exit_reset(cnt_ptr, old, S)
    else:
        old = _v1f_exit_add(cnt_ptr, lead)
        _v1f_exit_reset(cnt_ptr, old, S)

_V1F_CNT = {}
_V1F_OK = {}
V1F = {"block_n": 128, "stages": 6, "lw": 4, "spec": 1}   # the fp8 PV path needs block_n 128


def _v1f_counter(dev):
    # zeroed once (first, eager call), then kept zero by the kernel's last leaving CTA: no memset node in the graph
    key = str(dev)
    if key not in _V1F_CNT:
        _V1F_CNT[key] = torch.zeros(64, dtype=torch.int32, device=dev)
    return _V1F_CNT[key]


def _v1f_ok(cfg, dev):
    """Grid S for the fused bs1 path (0 = use the base path): batch 1, one kv-head pair (16 / 2 heads), q_len 8,
    full layer, head_dim 64, and >= 128 SMs (one merging CTA per output row); S = min(132, #SMs) rounded down to
    even (two kv heads), 1 CTA per SM, so every CTA is resident at once."""
    if not (cfg["batch"] == 1 and cfg["num_kv_heads"] == 2 and cfg["num_q_heads"] == 16 and cfg["q_len"] == 8
            and cfg["window"] == 0 and cfg["head_dim"] == 64):
        return 0
    key = str(dev)
    if key not in _V1F_OK:
        nsm = torch.cuda.get_device_properties(dev).multi_processor_count
        S = min(132, nsm)
        S -= S % 2
        _V1F_OK[key] = S if S >= 128 else 0
    return _V1F_OK[key]


def _v1f_full_bs1(data, S):
    cfg = data["config"]
    L, HQ, HKV = cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"]
    dev = qkv.device
    NSH = S // 2 + 1  # slots per kv head: S / 2 splits + the new tokens
    ws_m = torch.empty(128 * NSH, dtype=torch.float32, device=dev)
    ws_l = torch.empty_like(ws_m)
    ws_o = torch.empty(NSH * 128 * 64, dtype=torch.float32, device=dev)
    out = torch.empty((1, L, HQ * 64), dtype=torch.bfloat16, device=dev)
    pt = data["page_table"]
    spec = cfg["page_size"] == 1 and V1F["spec"]
    _v1f_hs_kernel[(1, S, 1)](
        qkv, data["seq_lens"], pt, data["cache_loc"], data["k_cache"], data["v_cache"],
        data["k_scale"], data["v_scale"], ws_m, ws_l, ws_o, _v1f_counter(dev), out,
        pt.shape[1] - L if spec else 0, qkv.shape[-1], cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, 1e-5,
        S=S, HQ=HQ, HKV=HKV, L=L, PAGE=cfg["page_size"], BLOCK_N=V1F["block_n"], STAGES=V1F["stages"],
        LW=V1F["lw"], num_warps=4, SPEC=bool(spec))
    return out


_V1F_FAILED = set()


def _v1f_or_base(data):
    """bs1 verify full: the fused V1F kernel when eligible; the base two-kernel path otherwise, or for good if the
    fused kernel fails to build (one log line)."""
    cfg = data["config"]
    dev = data["qkv"].device
    S = _v1f_ok(cfg, dev)
    key = (str(dev), cfg["page_size"])
    if S and key not in _V1F_FAILED:
        try:
            return _v1f_full_bs1(data, S)
        except Exception as e:  # noqa: BLE001
            print(f"[v1f] fused bs1 verify-full kernel unavailable ({str(e).splitlines()[0][:160]!r}); base path")
            _V1F_FAILED.add(key)
    return _full_gluon(data, False)


_INV_FREQ = {}
_TICKETS = {}
TICKETS = 1 << 16


ROPE_POS = 1 << 21  # positions covered by the RoPE table (as SGLang's RotaryEmbedding cache)


def _inv_freq(theta, device):
    """[ROPE_POS, 64] fp32 = cos | sin of pos * inv_freq, built once per theta (config only, never data),
    with the reference's own expression, so the rotation matches it bit for bit."""
    key = (theta, str(device))
    if key not in _INV_FREQ:
        inv = 1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))
        ang = torch.arange(ROPE_POS, device=device).float()[:, None] * inv
        _INV_FREQ[key] = torch.cat([ang.cos(), ang.sin()], -1).contiguous()
    return _INV_FREQ[key]


def _tickets(device):
    # zeroed once (first, eager call), then kept zero by the last arriver: no memset node in the graph
    key = str(device)
    if key not in _TICKETS:
        _TICKETS[key] = torch.zeros(TICKETS, dtype=torch.int32, device=device)
    return _TICKETS[key]


# ------------------------------------------------------------------------------------------------------
# verify (q_len = 8) sliding, one program per (batch, split, KV HEAD): rows j*8 + g = one m64 tile with no
# block-diagonal padding (the 2-head block-diagonal M=128 tile needs 8 warps and twice the MMA/registers).
# ------------------------------------------------------------------------------------------------------
@triton.jit
def _slide_v_kernel(qkv_ptr, seq_ptr, pt_ptr, loc_ptr, kc_ptr, vc_ptr, ksc_ptr, vsc_ptr, cs_ptr,
                    ws_m_ptr, ws_l_ptr, ws_o_ptr, out_ptr,
                    pt_stride, qkv_stride, qk_scale, eps,
                    S: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, L: tl.constexpr,
                    SPAN: tl.constexpr, WINDOW: tl.constexpr, PAGE: tl.constexpr, ROPE_POS: tl.constexpr = 1 << 21):
    b = tl.program_id(0)
    s = tl.program_id(1)
    kvh = tl.program_id(2)
    D: tl.constexpr = 64
    ROWB: tl.constexpr = HKV * D
    seq = tl.load(seq_ptr + b)
    d = tl.arange(0, 64)
    partner = 1 - 2 * (d % 2)
    even = (d % 2 == 0)[None, :]
    # this split's K/V rows (64 B per row of this kv head)
    lo = tl.maximum(seq - WINDOW + 1, 0)
    t_begin = lo + s * SPAN
    t_end = tl.minimum(t_begin + SPAN, seq)
    n = tl.arange(0, SPAN)
    t = t_begin + n
    tm = t < t_end
    pt_row = pt_ptr + b.to(tl.int64) * pt_stride
    if PAGE == 1:
        row = tl.load(pt_row + t, mask=tm, other=0).to(tl.int64)
    else:
        row = tl.load(pt_row + t // PAGE, mask=tm, other=0).to(tl.int64) * PAGE + (t % PAGE)
    off = row[:, None] * ROWB + (kvh * 64 + d)[None, :]
    k8 = tl.load(kc_ptr + off, mask=tm[:, None], other=0.0)
    v8 = tl.load(vc_ptr + off, mask=tm[:, None], other=0.0)
    k_scale = tl.load(ksc_ptr)
    v_scale = tl.load(vsc_ptr)
    qk2 = qk_scale * k_scale
    # queries of this kv head: row r = j*8 + g -> q head kvh*8 + g of block token j
    r = tl.arange(0, 64)
    j_r = r // 8
    head_r = kvh * 8 + r % 8
    q_off = ((b * L + j_r).to(tl.int64) * qkv_stride + head_r * D)[:, None] + d[None, :]
    pos_r = seq + j_r
    prow = tl.minimum(pos_r, ROPE_POS - 1).to(tl.int64) * 64
    x = tl.load(qkv_ptr + q_off).to(tl.float32)
    xp = tl.load(qkv_ptr + q_off + partner[None, :]).to(tl.float32)
    cs = tl.load(cs_ptr + prow[:, None] + (d // 2)[None, :])
    sn = tl.load(cs_ptr + prow[:, None] + 32 + (d // 2)[None, :])
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
    x = x * rstd[:, None]
    xp = xp * rstd[:, None]
    q8 = tl.where(even, x * cs - xp * sn, xp * sn + x * cs).to(tl.float8e4nv)
    # the block's new keys for this kv head (rows 2t live; masked duplicates fill the 16-row tile)
    rn = tl.arange(0, 16)
    jn = rn // 2
    nm = (rn % 2) == 0
    tok_n = (b * L + jn).to(tl.int64) * qkv_stride
    k_off = tok_n[:, None] + (HQ * D + kvh * D + d)[None, :]
    kx = tl.load(qkv_ptr + k_off, mask=nm[:, None], other=0.0).to(tl.float32)
    kxp = tl.load(qkv_ptr + k_off + partner[None, :], mask=nm[:, None], other=0.0).to(tl.float32)
    krow = tl.minimum(seq + jn, ROPE_POS - 1).to(tl.int64) * 64
    csk = tl.load(cs_ptr + krow[:, None] + (d // 2)[None, :], mask=nm[:, None], other=1.0)
    snk = tl.load(cs_ptr + krow[:, None] + 32 + (d // 2)[None, :], mask=nm[:, None], other=0.0)
    vx = tl.load(qkv_ptr + tok_n[:, None] + ((HQ + HKV) * D + kvh * D + d)[None, :], mask=nm[:, None],
                 other=0.0).to(tl.float32)
    krs = tl.rsqrt(tl.sum(kx * kx, axis=1) / D + eps)
    kx = kx * krs[:, None]
    kxp = kxp * krs[:, None]
    k8n = (tl.where(even, kx * csk - kxp * snk, kxp * snk + kx * csk) / k_scale).to(tl.float8e4nv)
    v8n = (vx / v_scale).to(tl.float8e4nv)
    # attend the split
    m_i = tl.full([64], float("-inf"), tl.float32)
    l_i = tl.zeros([64], tl.float32)
    acc = tl.zeros([64, 64], tl.float32)
    sc = tl.dot(q8, tl.trans(k8)) * qk2
    sc = tl.where(tm[None, :] & (t[None, :] >= (pos_r - WINDOW + 1)[:, None]), sc, float("-inf"))
    m_i, l_i, acc = _online_update(sc, v8, m_i, l_i, acc)
    if s == S - 1:
        loc = tl.load(loc_ptr + b * L + jn, mask=nm, other=0).to(tl.int64)
        dst = loc[:, None] * ROWB + (kvh * 64 + d)[None, :]
        tl.store(kc_ptr + dst, k8n, mask=nm[:, None])
        tl.store(vc_ptr + dst, v8n, mask=nm[:, None])
        scn = tl.dot(q8, tl.trans(k8n)) * qk2
        scn = tl.where(nm[None, :] & (jn[None, :] <= j_r[:, None]), scn, float("-inf"))
        m_i, l_i, acc = _online_update(scn, v8n, m_i, l_i, acc)
    if S == 1:
        o = acc / l_i[:, None] * v_scale
        rstd_o = tl.rsqrt(tl.sum(o * o, axis=1) / 64 + eps)
        tok = (b * L + j_r).to(tl.int64)
        gt = tl.load(qkv_ptr + tok[:, None] * qkv_stride + (HQ + 2 * HKV) * 64 + head_r[:, None] * 64 + d[None, :])
        y = o * rstd_o[:, None] * tl.sigmoid(gt.to(tl.float32))
        tl.store(out_ptr + tok[:, None] * (HQ * 64) + head_r[:, None] * 64 + d[None, :], y.to(tl.bfloat16))
    else:
        base = ((b * HKV + kvh) * S + s).to(tl.int64) * 64
        tl.store(ws_m_ptr + base + r, m_i)
        tl.store(ws_l_ptr + base + r, l_i)
        tl.store(ws_o_ptr + (base + r)[:, None] * 64 + d[None, :], acc)


@triton.jit
def _combine_v_kernel(ws_m_ptr, ws_l_ptr, ws_o_ptr, qkv_ptr, out_ptr, vsc_ptr, qkv_stride, eps,
                      S: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, L: tl.constexpr, RB: tl.constexpr):
    """RB rows (j*8+g) of one (batch, kv head) per program."""
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    rb = tl.program_id(2)
    r = rb * RB + tl.arange(0, RB)
    d = tl.arange(0, 64)
    base = ((b * HKV + kvh) * S).to(tl.int64)
    si = tl.arange(0, S)
    ms = tl.load(ws_m_ptr + (base + si)[:, None] * 64 + r[None, :])  # [S, RB]
    ls = tl.load(ws_l_ptr + (base + si)[:, None] * 64 + r[None, :])
    mx = tl.max(ms, axis=0)
    w = tl.math.exp2(ms - mx[None, :])
    l = tl.sum(w * ls, axis=0)
    o = tl.zeros([RB, 64], tl.float32)
    for s2 in tl.static_range(S):
        w2 = tl.math.exp2(tl.load(ws_m_ptr + (base + s2) * 64 + r) - mx)
        o += tl.load(ws_o_ptr + ((base + s2) * 64 + r)[:, None] * 64 + d[None, :]) * w2[:, None]
    o = o / l[:, None] * tl.load(vsc_ptr)
    rstd = tl.rsqrt(tl.sum(o * o, axis=1) / 64 + eps)
    head = kvh * 8 + r % 8
    tok = (b * L + r // 8).to(tl.int64)
    gt = tl.load(qkv_ptr + tok[:, None] * qkv_stride + (HQ + 2 * HKV) * 64 + head[:, None] * 64 + d[None, :])
    y = o * rstd[:, None] * tl.sigmoid(gt.to(tl.float32))
    tl.store(out_ptr + tok[:, None] * (HQ * 64) + head[:, None] * 64 + d[None, :], y.to(tl.bfloat16))


VERIFY_SLIDING = {"splits": 0, "warps": 4, "rb": 0, "cwarps": 4}   # rb 0 = by shape (E79 sweep: 1 at b*hkv<=2, else 4;
                                                                   # verify sliding 10.50/15.84/25.34 -> 8.45/13.12/21.86 us)


def _verify_sliding(data):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV = cfg["num_q_heads"], cfg["num_kv_heads"]
    W = cfg["window"]
    assert W == 2048 and L == 8 and HQ == 8 * HKV
    qkv = data["qkv"]
    dev = qkv.device
    S = VERIFY_SLIDING["splits"] or (16 if B * HKV <= 8 else 8)
    SPAN = W // S
    n_ws = B * HKV * S * 64 if S > 1 else 1
    ws_m = torch.empty(n_ws, dtype=torch.float32, device=dev)
    ws_l = torch.empty_like(ws_m)
    ws_o = torch.empty(n_ws * 64, dtype=torch.float32, device=dev)
    out = torch.empty((B, L, HQ * 64), dtype=torch.bfloat16, device=dev)
    qk_scale = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
    qkv_stride = qkv.shape[-1]
    _slide_v_kernel[(B, S, HKV)](
        qkv, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],
        data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], dev), ws_m, ws_l, ws_o, out,
        data["page_table"].stride(0), qkv_stride, qk_scale, 1e-5,
        S=S, HQ=HQ, HKV=HKV, L=L, SPAN=SPAN, WINDOW=W, PAGE=cfg["page_size"], num_warps=VERIFY_SLIDING["warps"])
    if S > 1:
        rb = VERIFY_SLIDING["rb"] or (1 if B * HKV <= 2 else 4)
        _combine_v_kernel[(B, HKV, 64 // rb)](ws_m, ws_l, ws_o, qkv, out, data["v_scale"], qkv_stride, 1e-5,
                                             S=S, HQ=HQ, HKV=HKV, L=L, RB=rb, num_warps=VERIFY_SLIDING["cwarps"])
    return out


def _plan(batch, hp, q_len, window, num_sms=132):
    """(splits, fuse) from shapes/config only. fuse = combine inside the attention kernel (1 launch)."""
    work = batch * hp
    if window:
        s = max(1, min(16, (num_sms - 4) // work))   # ~128 programs; 2048 keys -> >=128 keys/split
    else:
        s = max(1, min(256, (2 * num_sms) // work))  # ~2 programs per SM on full layers
    # last arriver reads S partials of 16*L rows x 256 B: keep it <= 64 KB, else use the combine kernel
    fuse = s == 1 or s * q_len <= 16
    return s, fuse


def _a1_kernel_fn(data: Inputs) -> torch.Tensor:
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV, D = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    assert D == 64 and HQ == 8 * HKV and HKV % 2 == 0 and L in (1, 2, 4, 8)
    HP = HKV // 2
    P, W, theta = cfg["page_size"], cfg["window"], cfg["rope_theta"]
    if L == 8 and HQ == 8 * HKV:
        return _v1f_or_base(data) if W == 0 else _verify_sliding(data)
    if L == 1 and W == 0 and HQ == 8 * HKV:
        return _full_gluon(data, True)
    qkv = data["qkv"]
    dev = qkv.device
    M = 64 if 16 * L <= 64 else 128
    S, fuse = _plan(B, HP, L, W)
    assert B * HP <= TICKETS
    inv = _inv_freq(theta, dev) if theta else data["k_scale"]  # dummy pointer when no RoPE
    tick = _tickets(dev)
    n_ws = B * HP * S * M if S > 1 else 1
    ws_m = torch.empty(n_ws, dtype=torch.float32, device=dev)
    ws_l = torch.empty_like(ws_m)
    ws_o = torch.empty(n_ws * 64, dtype=torch.float32, device=dev)
    out = torch.empty((B, L, HQ * D), dtype=torch.bfloat16, device=dev)
    qkv_stride = qkv.shape[-1]
    qk_scale = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
    _attn_split_kernel[(B, S, HP)](
        qkv, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],
        data["k_scale"], data["v_scale"], inv, ws_m, ws_l, ws_o, out, tick,
        data["page_table"].stride(0), qkv_stride, qk_scale, 1e-5,
        S=S, HP=HP, HQ=HQ, HKV=HKV, L=L, M=M, WINDOW=W, ROPE=bool(theta), PAGE=P,
        BLOCK_N=64, NEWN=16, STAGES=4, FUSE=fuse, num_warps=4 if M == 64 else 8,
    )
    if S > 1 and not fuse:
        _combine_kernel[(B, HP, 16 * L)](
            ws_m, ws_l, ws_o, qkv, out, data["v_scale"], qkv_stride, 1e-5,
            S=S, SP2=triton.next_power_of_2(S), SB=min(32, triton.next_power_of_2(S)), HP=HP, HQ=HQ, HKV=HKV,
            L=L, M=M, num_warps=2,
        )
    return out


# ====================================================================================================
# A3: single-launch sliding-window kernels (Gluon clusters, DSMEM push combine)
from triton.experimental.gluon.language.nvidia.ampere import mma_v2  # noqa: E402
from triton.experimental.gluon.language.nvidia.hopper import async_store, cluster  # noqa: E402



@gluon.jit
def _a3_cta_rank(x):
    return gl.inline_asm_elementwise("mov.u32 $0, %cluster_ctarank; // $1", "=r,r", [x], dtype=gl.int32,
                                     is_pure=True, pack=1)


@gluon.jit
def _a3_prefetch(ptrs):
    # L2 prefetch of one line per element: warms the TLB (and L2) for that page, no register result needed
    return gl.inline_asm_elementwise("prefetch.global.L2 [$1]; mov.u32 $0, 0;", "=r,l", [ptrs], dtype=gl.int32,
                                     is_pure=False, pack=1)


@gluon.jit
def _a3_sincos(a):
    a64 = a.to(gl.float64)
    k = gl.floor(a64 * 0.15915494309189535 + 0.5)
    r = (a64 - k * 6.283185307179586).to(gl.float32)
    c = gl.inline_asm_elementwise("cos.approx.f32 $0, $1;", "=f,f", [r], dtype=gl.float32, is_pure=True, pack=1)
    s = gl.inline_asm_elementwise("sin.approx.f32 $0, $1;", "=f,f", [r], dtype=gl.float32, is_pure=True, pack=1)
    return c, s


@gluon.jit
def _a3_dec_kernel(qkv_ptr, seq_ptr, pt_ptr, loc_ptr, kc_ptr, vc_ptr, ksc_ptr, vsc_ptr, invf_ptr, out_ptr,
                pt_stride, qkv_stride, qk_scale, eps,
                S: gl.constexpr, HP: gl.constexpr, HQ: gl.constexpr, HKV: gl.constexpr,
                SPAN: gl.constexpr, WINDOW: gl.constexpr, PAGE: gl.constexpr,
                L_KV: gl.constexpr, L_Q: gl.constexpr, L_R: gl.constexpr, MMA: gl.constexpr,
                SMEM8: gl.constexpr, L_1D: gl.constexpr,
                SP0: gl.constexpr, SP1: gl.constexpr, DST3: gl.constexpr,
                CL: gl.constexpr, SPL0: gl.constexpr, SPL1: gl.constexpr,
                cache_bytes, PF: gl.constexpr):
    D: gl.constexpr = 64
    M: gl.constexpr = 16
    ROWB: gl.constexpr = HKV * D
    pid = gl.program_id(0)
    b = pid // HP
    hp = pid % HP
    if PF:
        # TLB warm-up, issued before the seq -> page -> row chain starts: this batch's page-table row (both ends)
        # and one 2 MB page of the K and V caches per CTA (the cluster grid covers every page of the cache)
        i2p = gl.arange(0, 2, layout=L_1D)
        rkp = gl.max(_a3_cta_rank(i2p), axis=0)
        _a3_prefetch(pt_ptr + b.to(gl.int64) * pt_stride + i2p * (pt_stride - 1))
        pg = ((pid * S + rkp).to(gl.int64) * (2 << 20) + i2p * (1 << 20)) % cache_bytes
        _a3_prefetch(kc_ptr + pg)
        _a3_prefetch(vc_ptr + pg)

    bar = mbarrier.allocate_mbarrier()
    dst_o = gl.allocate_shared_memory(gl.bfloat16, [S, M, D], DST3)      # bf16 partials: half the DSMEM bytes
    dst_l = gl.allocate_shared_memory(gl.float32, [S, M, CL], DST3)
    mbarrier.init(bar, count=1)
    mbarrier.fence_init_release_cluster()
    cluster.arrive(relaxed=True)

    # ---- entry loads (depend on b only) ----------------------------------------------------------------
    r = gl.arange(0, M, layout=gl.SliceLayout(1, L_Q))
    c = gl.arange(0, 128, layout=gl.SliceLayout(0, L_Q))
    dcol = c % 64
    kvl_r = r // 8
    diag = gl.expand_dims(c // 64, 0) == gl.expand_dims(kvl_r, 1)
    q_off = gl.expand_dims(b.to(gl.int64) * qkv_stride + (hp * 16 + r) * D, 1) + gl.expand_dims(dcol, 0)
    partner = gl.expand_dims(1 - 2 * (dcol % 2), 0)
    even = gl.expand_dims(dcol % 2 == 0, 0)
    x = gl.load(qkv_ptr + q_off, mask=diag, other=0.0).to(gl.float32)
    xp = gl.load(qkv_ptr + q_off + partner, mask=diag, other=0.0).to(gl.float32)
    invf = gl.expand_dims(gl.load(invf_ptr + dcol // 2), 0)
    # the new token's k, v row (both kv heads of the pair): [128] in the row layout L_R
    cr = gl.arange(0, 128, layout=gl.SliceLayout(0, L_R))
    kbase = b.to(gl.int64) * qkv_stride + HQ * D + hp * 128
    kx = gl.load(qkv_ptr + kbase + cr).to(gl.float32)
    kxp = gl.load(qkv_ptr + kbase + cr + 1 - 2 * (cr % 2)).to(gl.float32)
    vx = gl.load(qkv_ptr + kbase + HKV * D + cr).to(gl.float32)
    invr = gl.load(invf_ptr + (cr % 64) // 2)
    loc = gl.load(loc_ptr + b).to(gl.int64)
    OL: gl.constexpr = gl.SliceLayout(0, SP1)
    ro = gl.arange(0, M, layout=gl.SliceLayout(1, OL))
    do = gl.arange(0, D, layout=gl.SliceLayout(0, OL))
    head_o = hp * 16 + ro
    gate = gl.load(qkv_ptr + gl.expand_dims(b.to(gl.int64) * qkv_stride + (HQ + 2 * HKV) * D + head_o * D, 1)
                   + gl.expand_dims(do, 0))
    k_scale = gl.load(ksc_ptr)
    v_scale = gl.load(vsc_ptr)
    qk2 = qk_scale * k_scale

    # ---- seq -> page indices -> cp.async gathers -------------------------------------------------------
    rank = gl.max(_a3_cta_rank(gl.arange(0, 2, layout=L_1D)), axis=0)
    seq = gl.load(seq_ptr + b)
    lo = gl.maximum(seq - WINDOW + 1, 0)
    t_begin = lo + rank * SPAN
    t_end = gl.minimum(t_begin + SPAN, seq)
    k_smem = gl.allocate_shared_memory(gl.float8e4nv, [SPAN, 128], SMEM8)
    v_smem = gl.allocate_shared_memory(gl.float8e4nv, [SPAN, 128], SMEM8)
    nk = gl.arange(0, SPAN, layout=gl.SliceLayout(1, L_KV))
    ck = gl.expand_dims((hp * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, L_KV))).to(gl.int64), 0)
    t = t_begin + nk
    tm = t < t_end
    pt_row = pt_ptr + b.to(gl.int64) * pt_stride
    tc = gl.minimum(t, seq - 1)          # unmasked page-index loads (clamped): predicated loads with a zero
    if PAGE == 1:                        # default got serialized by ptxas (3 of 8 loads waited one by one)
        row = gl.load(pt_row + tc).to(gl.int64)
    else:
        row = gl.load(pt_row + tc // PAGE).to(gl.int64) * PAGE + (tc % PAGE)
    off = gl.expand_dims(row * ROWB, 1) + ck
    async_copy.async_load(k_smem, kc_ptr + off, mask=gl.expand_dims(tm, 1))
    async_copy.async_load(v_smem, vc_ptr + off, mask=gl.expand_dims(tm, 1))
    async_copy.commit_group()

    # ---- q: rmsnorm + RoPE -> fp8 dot operand ----------------------------------------------------------
    cs, sn = _a3_sincos(seq.to(gl.float32) * invf)
    rstd = gl.expand_dims(gl.rsqrt(gl.sum(x * x, axis=1) / D + eps), 1)
    q8 = (gl.where(even, x * cs - xp * sn, xp * sn + x * cs) * rstd).to(gl.float8e4nv)
    q_dot = gl.convert_layout(q8, gl.DotOperandLayout(0, MMA, 4))

    # ---- new token: rmsnorm (per 64-half) + RoPE + fp8, cache store ------------------------------------
    sq = kx * kx
    lo_h = cr < 64
    ss0 = gl.sum(gl.where(lo_h, sq, 0.0), axis=0)
    ss1 = gl.sum(gl.where(lo_h, 0.0, sq), axis=0)
    krs = gl.where(lo_h, gl.rsqrt(ss0 / D + eps), gl.rsqrt(ss1 / D + eps))
    csk, snk = _a3_sincos(seq.to(gl.float32) * invr)
    kr = gl.where(cr % 2 == 0, kx * csk - kxp * snk, kxp * snk + kx * csk) * krs
    k8n = (kr / k_scale).to(gl.float8e4nv)
    v8n = (vx / v_scale).to(gl.float8e4nv)
    gl.store(kc_ptr + loc * ROWB + hp * 128 + cr, k8n)
    gl.store(vc_ptr + loc * ROWB + hp * 128 + cr, v8n)

    # ---- wait for the rows; drop the new token into its slot (position seq) if it is in this span -------
    async_copy.wait_group(0)
    slot = seq - t_begin
    if (slot >= 0) & (slot < SPAN):
        gl.barrier()                                   # every thread's cp.async (zero-fill of the slot) done
        sidx = gl.expand_dims(cr * 0 + slot, 0)
        k_smem.scatter(gl.expand_dims(k8n, 0), sidx, 0)
        v_smem.scatter(gl.expand_dims(v8n, 0), sidx, 0)

    # ---- S = Q K^T, one softmax pass, O = P V ---------------------------------------------------------------
    kT = k_smem.permute((1, 0)).load(gl.DotOperandLayout(1, MMA, 4))
    s = mma_v2(q_dot, kT, gl.zeros([M, SPAN], gl.float32, layout=MMA)) * qk2
    tt = t_begin + gl.expand_dims(gl.arange(0, SPAN, layout=gl.SliceLayout(0, MMA)), 0)
    s = gl.where(tt <= seq, s, float("-inf"))          # window start is lo by construction (j = 0)
    m = gl.max(s, axis=1)                              # >= one visible key in every CTA except empty spans
    m_use = gl.where(m == float("-inf"), 0.0, m)
    p = gl.exp2(s - gl.expand_dims(m_use, 1))
    l = gl.sum(p, axis=1)
    v16 = v_smem.load(L_KV).to(gl.float16)
    acc = mma_v2(gl.convert_layout(p.to(gl.float16), gl.DotOperandLayout(0, MMA, 2)),
                 gl.convert_layout(v16, gl.DotOperandLayout(1, MMA, 2)),
                 gl.zeros([M, 128], gl.float32, layout=MMA))

    # ---- fold (fixed reference 2^0), keep each row's diagonal 64 columns, push to the row owners ---------
    sc = gl.exp2(m)                                    # -inf -> 0
    acc = acc * gl.expand_dims(sc, 1)
    l = l * sc
    lo_acc, hi_acc = gl.split(gl.permute(gl.reshape(acc, [M, 2, 64]), (0, 2, 1)))
    kvl_m = gl.convert_layout(gl.expand_dims(gl.arange(0, M, layout=gl.SliceLayout(1, MMA)) // 8, 1),
                              lo_acc.type.layout)
    o = gl.where(kvl_m == 0, lo_acc, hi_acc)
    o3 = (gl.expand_dims(gl.convert_layout(o, gl.SliceLayout(0, SP0)), 0) +
          gl.zeros([S, M, D], gl.float32, layout=SP0)).to(gl.bfloat16)
    l1 = gl.convert_layout(l, gl.SliceLayout(0, gl.SliceLayout(2, SPL0)))
    l3 = gl.expand_dims(gl.expand_dims(l1, 0), 2) + gl.zeros([S, M, CL], gl.float32, layout=SPL0)
    cluster.wait()
    mbarrier.expect(bar, S * (M // S) * (D * 2 + CL * 4))
    async_store(dst_o, o3, bar)
    async_store(dst_l, l3, bar)
    mbarrier.wait(bar, 0)
    o_tot = gl.sum(dst_o.load(SP1).to(gl.float32), axis=0)
    l_tot = gl.sum(gl.sum(dst_l.load(SPL1), axis=0), axis=1) * (1.0 / CL)
    l_tot = gl.convert_layout(l_tot, gl.SliceLayout(1, OL))

    y = o_tot / gl.expand_dims(l_tot, 1) * v_scale
    yr = gl.rsqrt(gl.sum(y * y, axis=1) / D + eps)
    y = y * gl.expand_dims(yr, 1) / (1.0 + gl.exp(-gate.to(gl.float32)))
    gl.store(out_ptr + gl.expand_dims(b.to(gl.int64) * (HQ * D) + head_o * D, 1) + gl.expand_dims(do, 0),
             y.to(gl.bfloat16))


_A3_CACHE = {}
A3_TUNE = {"NW": 0, "PF": 0, "MAXR": 0}


def _a3_layouts(S, NW):
    nb = S.bit_length() - 1
    rep = lambda rank: [[0] * rank for _ in range(nb)]
    M = 16
    CL = max(1, 32 * NW // M)
    return dict(
        L_KV=gl.BlockedLayout([1, 16], [4, 8], [NW, 1], [1, 0], cga_layout=rep(2)),
        L_Q=gl.BlockedLayout([1, 8], [4, 8], [NW, 1], [1, 0], cga_layout=rep(2)),
        L_R=gl.BlockedLayout([1, 1], [1, 32], [1, NW], [1, 0], cga_layout=rep(2)),
        MMA=gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[1, NW], instr_shape=[16, 8], cga_layout=rep(2)),
        SMEM8=gl.SwizzledSharedLayout(16, 1, 8, [1, 0], cga_layout=rep(2)),
        L_1D=gl.BlockedLayout([2], [32], [NW], [0], cga_layout=rep(1)),
        SP0=gl.BlockedLayout([1, 1, 4], [1, 2, 16], [1, NW, 1] if 2 * NW <= M else [1, M // 2, NW * 2 // M],
                             [2, 1, 0], cga_layout=[[1 << i, 0, 0] for i in range(nb)]),
        SP1=gl.BlockedLayout([1, 1, 4], [1, 2, 16], [1, 1, NW], [2, 1, 0],
                             cga_layout=[[0, 1 << i, 0] for i in range(nb)]),
        DST3=gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0], cga_layout=[[0, 1 << i, 0] for i in range(nb)]),
        CL=CL,
        SPL0=gl.BlockedLayout([1, 1, 1], [1, 32 // CL, CL], [1, NW, 1], [2, 1, 0],
                              cga_layout=[[1 << i, 0, 0] for i in range(nb)]),
        SPL1=gl.BlockedLayout([1, 1, 1], [1, 32 // CL, CL], [1, NW, 1], [2, 1, 0],
                              cga_layout=[[0, 1 << i, 0] for i in range(nb)]),
    )


def _a3_invf(theta, device):
    key = (theta, str(device))
    if key not in _A3_CACHE:
        _A3_CACHE[key] = (1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()
    return _A3_CACHE[key]


def _a3_sliding_decode(data):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV, W = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["window"]
    assert cfg["head_dim"] == 64 and HQ == 8 * HKV and HKV % 2 == 0 and W == 2048
    HP = HKV // 2
    S = 16
    NW = A3_TUNE["NW"] or 4
    qkv = data["qkv"]
    dev = qkv.device
    out = torch.empty((B, 1, HQ * 64), dtype=torch.bfloat16, device=dev)
    _a3_dec_kernel[(B * HP,)](
        qkv, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],
        data["k_scale"], data["v_scale"], _a3_invf(cfg["rope_theta"], dev), out,
        data["page_table"].stride(0), qkv.shape[-1], cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, 1e-5,
        S=S, HP=HP, HQ=HQ, HKV=HKV, SPAN=W // S, WINDOW=W, PAGE=cfg["page_size"],
        cache_bytes=data["k_cache"].numel(), PF=A3_TUNE["PF"], maxnreg=A3_TUNE["MAXR"] or (96 if B * HP > 16 else None),
        num_warps=NW, num_ctas=S, **_a3_layouts(S, NW))
    return out


# ======================================================================================================================
# A4: full-context layers in raw CUDA C++ compiled in-process with NVRTC (cuda.bindings): one persistent launch per
# layer (gather producer warpgroup + 2 consumer warpgroups, fp8 QK and fp8 PV wgmma / mma.sync, in-kernel combine).
# Source: muse_attention_decode/a4/{a4_rt.py, a4_full.py} (build_submission.py).
# ======================================================================================================================
import ctypes  # noqa: E402
import hashlib  # noqa: E402
import os  # noqa: E402
import site  # noqa: E402

try:  # any judge-environment difference (no cuda.bindings / NVRTC / headers) falls back to the Triton/Gluon path
    from cuda.bindings import driver as cu  # noqa: E402
    from cuda.bindings import nvrtc  # noqa: E402
    _A4_IMPORT_OK = True
except Exception as _e:  # noqa: BLE001
    print(f"[a4] cuda.bindings unavailable ({_e!r}); full layers use the Triton/Gluon path")
    _A4_IMPORT_OK = False




def _a4rt_inc_dir():
    for p in site.getsitepackages():
        d = os.path.join(p, "nvidia", "cu13", "include")
        if os.path.exists(os.path.join(d, "cuda_fp8.h")):
            return d
    import nvidia
    return os.path.join(os.path.dirname(nvidia.__file__), "cu13", "include")


def _a4rt_check(res, what):
    err = res[0] if isinstance(res, tuple) else res
    if int(err) != 0:
        raise RuntimeError(f"{what} failed: {err}")
    return res[1:] if isinstance(res, tuple) and len(res) > 1 else None


_a4rt_CACHE = {}
_a4rt_LAST_LOG = {}


class _a4rt_Kernel:
    def __init__(self, cubin, name, log):
        self.cubin = cubin
        self.log = log
        torch.empty(1, device="cuda")  # make torch's primary context current
        (self.mod,) = _a4rt_check(cu.cuModuleLoadData(cubin), "cuModuleLoadData")
        (self.fn,) = _a4rt_check(cu.cuModuleGetFunction(self.mod, name.encode()), "cuModuleGetFunction")
        self._smem_set = 0

    def set_smem(self, nbytes):
        if nbytes > self._smem_set:
            _a4rt_check(cu.cuFuncSetAttribute(self.fn, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                         nbytes), "cuFuncSetAttribute")
            self._smem_set = nbytes

    def launch(self, grid, block, smem, args):
        """args: list of torch tensors (passed as device pointers), python ints (int32 unless wrapped), floats (f32),
        or ctypes scalars."""
        self.set_smem(smem)
        holders = []
        for a in args:
            if isinstance(a, torch.Tensor):
                holders.append(ctypes.c_uint64(a.data_ptr()))
            elif isinstance(a, bool):
                holders.append(ctypes.c_int32(int(a)))
            elif isinstance(a, int):
                holders.append(ctypes.c_int32(a))
            elif isinstance(a, float):
                holders.append(ctypes.c_float(a))
            else:
                holders.append(a)
        ptrs = (ctypes.c_void_p * len(holders))(*[ctypes.addressof(h) for h in holders])
        stream = torch.cuda.current_stream().cuda_stream
        g = tuple(grid) + (1,) * (3 - len(grid))
        b = tuple(block) + (1,) * (3 - len(block))
        _a4rt_check(cu.cuLaunchKernel(self.fn, g[0], g[1], g[2], b[0], b[1], b[2], smem, stream, ctypes.addressof(ptrs), 0),
               "cuLaunchKernel")


def _a4rt_build(src, name, defines=None, verbose=False, extra_opts=()):
    defines = defines or {}
    key = hashlib.sha1((src + repr(sorted(defines.items())) + name + repr(extra_opts)).encode()).hexdigest()
    if key in _a4rt_CACHE:
        return _a4rt_CACHE[key]
    hdr = "".join(f"#define {k} {v}\n" for k, v in defines.items())
    full = (hdr + src).encode()
    (prog,) = _a4rt_check(nvrtc.nvrtcCreateProgram(full, b"a4.cu", 0, [], []), "nvrtcCreateProgram")
    opts = [b"--gpu-architecture=sm_90a", b"-default-device", b"-std=c++17", b"-I" + _a4rt_inc_dir().encode(),
            b"--ptxas-options=-v", b"-DNDEBUG", b"--use_fast_math"] + [o.encode() for o in extra_opts]
    res = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    (n,) = _a4rt_check(nvrtc.nvrtcGetProgramLogSize(prog), "log size")
    log = b" " * n
    nvrtc.nvrtcGetProgramLog(prog, log)
    log = log.decode(errors="replace").rstrip("\x00")
    _a4rt_LAST_LOG[name] = log
    if int(res[0]) != 0:
        raise RuntimeError("NVRTC compile failed:\n" + log)
    if verbose:
        print(log)
    (n,) = _a4rt_check(nvrtc.nvrtcGetCUBINSize(prog), "cubin size")
    cub = b" " * n
    _a4rt_check(nvrtc.nvrtcGetCUBIN(prog, cub), "get cubin")
    k = _a4rt_Kernel(cub, name, log)
    _a4rt_CACHE[key] = k
    return k


# ----------------------------------------------------------------------------------------------------------------
# PTX helper source (generated: the wgmma wrappers take 32/64 accumulator operands)
# ----------------------------------------------------------------------------------------------------------------
def _a4rt_wgmma_ss(name, shape, nreg):
    outs = ", ".join(f"%{i}" for i in range(nreg))
    cons = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
    return f"""
__device__ __forceinline__ void {name}(float* d, uint64_t da, uint64_t db, int scale_d) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 2}, 0;\\n"
    "wgmma.mma_async.sync.aligned.{shape}.f32.e4m3.e4m3 {{{outs}}}, %{nreg}, %{nreg + 1}, p, 1, 1;\\n}}\\n"
    : {cons} : "l"(da), "l"(db), "r"(scale_d));
}}
"""


def _a4rt_wgmma_rs(name, shape, nreg):
    outs = ", ".join(f"%{i}" for i in range(nreg))
    cons = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
    return f"""
__device__ __forceinline__ void {name}(float* d, const uint32_t* a, uint64_t db, int scale_d) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 5}, 0;\\n"
    "wgmma.mma_async.sync.aligned.{shape}.f32.e4m3.e4m3 {{{outs}}}, {{%{nreg}, %{nreg + 1}, %{nreg + 2}, %{nreg + 3}}}, %{nreg + 4}, p, 1, 1;\\n}}\\n"
    : {cons} : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}}
"""


def _a4rt_wgmma_ss_z(name, shape, nreg):
    """D = A B (no accumulate): write-only accumulator operands, so D's live range starts at the issue."""
    outs = ", ".join(f"%{i}" for i in range(nreg))
    cons = ", ".join(f'"=f"(d[{i}])' for i in range(nreg))
    return f"""
__device__ __forceinline__ void {name}(float* d, uint64_t da, uint64_t db) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 2}, 0;\\n"
    "wgmma.mma_async.sync.aligned.{shape}.f32.e4m3.e4m3 {{{outs}}}, %{nreg}, %{nreg + 1}, p, 1, 1;\\n}}\\n"
    : {cons} : "l"(da), "l"(db), "r"(0));
}}
"""


def _a4rt_wgmma_rs_z(name, shape, nreg):
    outs = ", ".join(f"%{i}" for i in range(nreg))
    cons = ", ".join(f'"=f"(d[{i}])' for i in range(nreg))
    return f"""
__device__ __forceinline__ void {name}(float* d, const uint32_t* a, uint64_t db) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 5}, 0;\\n"
    "wgmma.mma_async.sync.aligned.{shape}.f32.e4m3.e4m3 {{{outs}}}, {{%{nreg}, %{nreg + 1}, %{nreg + 2}, %{nreg + 3}}}, %{nreg + 4}, p, 1, 1;\\n}}\\n"
    : {cons} : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(0));
}}
"""


def _a4rt_fence_regs(name, nreg):
    body = "".join(f'  asm volatile("" : "+f"(d[{i}]) :: "memory");\n' for i in range(nreg))
    return f"__device__ __forceinline__ void {name}(float* d) {{\n{body}}}\n"


def _a4rt_fence_uregs(name, nreg):
    body = "".join(f'  asm volatile("" : "+r"(a[{i}]) :: "memory");\n' for i in range(nreg))
    return f"__device__ __forceinline__ void {name}(uint32_t* a) {{\n{body}}}\n"


_a4rt_HELPERS = r"""
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
typedef unsigned char uint8_t; typedef unsigned short uint16_t; typedef unsigned int uint32_t;
typedef unsigned long long uint64_t; typedef long long int64_t; typedef int int32_t;

#define DEVI __device__ __forceinline__
#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// wgmma smem descriptor: K-major, 128B swizzle, SBO = 1024 B (8 rows x 128 B), tile base 1024 B aligned
// MN-major SW128 (16-bit, transposed B): parameterized LBO / SBO (bytes)
DEVI uint64_t desc_sw128_mn(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32) | ((uint64_t)1 << 62);
}
DEVI uint64_t desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

// mbarrier
DEVI void mbar_init(uint32_t a, int cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(cnt)); }
DEVI void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory"); }
#ifndef WATCHDOG
#ifndef MBAR_HINT
#define MBAR_HINT 0x989680
#endif
DEVI void mbar_wait(uint32_t a, uint32_t parity) {
#if MBAR_HINT
  // suspend-time hint (as CUTLASS): a waiting warp sleeps until the phase completes instead of spinning, so it does
  // not steal issue slots from the warps sharing its SMSP
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\n"
               "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1, %2;\n"
               "@!p bra WAIT_%=;\n}\n" :: "r"(a), "r"(parity), "r"(MBAR_HINT) : "memory");
#else
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\n"
               "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n"
               "@!p bra WAIT_%=;\n}\n" :: "r"(a), "r"(parity) : "memory");
#endif
}
#else
DEVI uint64_t gtimer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI void mbar_wait(uint32_t a, uint32_t parity) {
  uint64_t t0 = gtimer();
  for (;;) {
    uint32_t ok;
    asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(a), "r"(parity) : "memory");
    if (ok) return;
    if (gtimer() - t0 > 500000000ull) {
      printf("WATCHDOG block %d thread %d bar@%u parity %u\n", blockIdx.x, threadIdx.x, a, parity);
      __trap();
    }
  }
}
#endif
DEVI void cp_async_arrive_noinc(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(a) : "memory"); }
DEVI void cp_async16(uint32_t dst, const void* src, int src_size) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_size) : "memory");
}
DEVI void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
DEVI void named_sync(int id, int cnt) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(cnt) : "memory"); }
template <int N> DEVI void reg_dealloc() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N)); }
template <int N> DEVI void reg_alloc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N)); }

DEVI void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEVI void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEVI void mma_e4m3_16832(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// two f32 -> e4m3x2 (lo = first arg in the low byte)
DEVI uint32_t pack_e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return (uint32_t)r;
}
DEVI uint32_t pack_e4m3x4(float b0, float b1, float b2, float b3) {
  return pack_e4m3x2(b0, b1) | (pack_e4m3x2(b2, b3) << 16);
}
DEVI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
DEVI uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r; }
DEVI void bulk_reduce_add_f32(void* gdst, uint32_t ssrc, uint32_t bytes) {
  asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;\n" :: "l"(gdst), "r"(ssrc), "r"(bytes) : "memory");
}
DEVI void bulk_commit() { asm volatile("cp.async.bulk.commit_group;\n" ::: "memory"); }
DEVI void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
DEVI void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
DEVI void red_add_v4(float* p, float a, float b, float c, float d) {
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
DEVI void red_add_v2(float* p, float a, float b) {
  asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};\n" :: "l"(p), "f"(a), "f"(b) : "memory");
}
DEVI void red_add_f32(float* p, float a) { asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" :: "l"(p), "f"(a) : "memory"); }
DEVI int atom_add_acqrel(int* p, int v) {
  int old; asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p), "r"(v) : "memory"); return old;
}
DEVI float4 ld_cg_f4(const float* p) {
  float4 v; asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
}
DEVI float ld_cg_f(const float* p) { float v; asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(p) : "memory"); return v; }
// e4m3 byte -> float (exact)
DEVI float e4m3_to_f(uint32_t b) {
  __nv_fp8_e4m3 x; x.__x = (__nv_fp8_storage_t)b; return (float)x;
}
"""

def _a4rt_wgmma_ss_h(name, shape, nreg):
    outs = ", ".join(f"%{i}" for i in range(nreg))
    cons = ", ".join(f'"+r"(d[{i}])' for i in range(nreg))
    return f"""
__device__ __forceinline__ void {name}(uint32_t* d, uint64_t da, uint64_t db, int scale_d) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 2}, 0;\\n"
    "wgmma.mma_async.sync.aligned.{shape}.f16.e4m3.e4m3 {{{outs}}}, %{nreg}, %{nreg + 1}, p, 1, 1;\\n}}\\n"
    : {cons} : "l"(da), "l"(db), "r"(scale_d));
}}
"""


_a4rt_HELPERS += _a4rt_wgmma_ss_h("wgmma_m64n128k32_ss_h", "m64n128k32", 32)
_a4rt_HELPERS += _a4rt_wgmma_ss("wgmma_m64n128k32_ss", "m64n128k32", 64)
_a4rt_HELPERS += _a4rt_wgmma_ss("wgmma_m64n64k32_ss", "m64n64k32", 32)
_a4rt_HELPERS += _a4rt_wgmma_rs("wgmma_m64n64k32_rs", "m64n64k32", 32)
_a4rt_HELPERS += _a4rt_wgmma_rs("wgmma_m64n72k32_rs", "m64n72k32", 36)
_a4rt_HELPERS += _a4rt_fence_regs("fence_regs36", 36)
_a4rt_HELPERS += _a4rt_fence_regs("fence_regs64", 64)
_a4rt_HELPERS += _a4rt_fence_regs("fence_regs32", 32)
_a4rt_HELPERS += _a4rt_fence_uregs("fence_uregs16", 16)
_a4rt_HELPERS += _a4rt_fence_uregs("fence_uregs8", 8)
_a4rt_HELPERS += _a4rt_wgmma_ss_z("wgmma_m64n64k32_ss_z", "m64n64k32", 32)
_a4rt_HELPERS += _a4rt_wgmma_rs_z("wgmma_m64n64k32_rs_z", "m64n64k32", 32)
def _a4rt_wgmma_rs_f16(name, shape, nreg):
    outs = ", ".join(f"%{i}" for i in range(nreg))
    cons = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
    return f"""
__device__ __forceinline__ void {name}(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db, int scale_d) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 5}, 0;\\n"
    "wgmma.mma_async.sync.aligned.{shape}.f32.f16.f16 {{{outs}}}, {{%{nreg}, %{nreg + 1}, %{nreg + 2}, %{nreg + 3}}}, %{nreg + 4}, p, 1, 1, 1;\\n}}\\n"
    : {cons} : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db), "r"(scale_d));
}}
"""
_a4rt_HELPERS += _a4rt_wgmma_rs_f16("wgmma_m64n64k16_rs_f16", "m64n64k16", 32)
_a4rt_HELPERS += _a4rt_fence_uregs("fence_uregs32", 32)




_a4_RREF = 24.0
_a4_TUNE = {'stages': 4, 'nvt': 2, 'lag': 2, 'skel': 0, 'ctas': 0, 'preg': 56, 'creg': 224, 'dbgp': 0, 'dbgc': 0, 'gw': 4, 'tbatch': 0, 'coldni': 0, 'tpf': 0, 'vplain': 0, 'newearly': 1, 'gpre': 1, 'vbulk': 0, 'wpad': -1, 'dbgx': 0, 'phases': 0, 'pingpong': 0, 'vtcons': 2, 'trldsm': 1, 'f16s': 0, 'onesum': 0, 'hint': 0, 'f16pv': 0, 'polyx': 0, 'leanp': 1, 'quad': 0, 'nosum': 1, 'iexp16': 1, 'pre': 0, 'pace': 0, 'pfirst': 0, 'smallnt': 1, 'sched1': 1, 'warm': 0, 'vtpos': 1, 'qkbias': 0, 'dinc': 1, 'hconst': 2, 'stages8': 3, 'l2pol': 2, 'finsync': 0, 'vtail': 2, 'earlypt': 1, 'vtr': 8, 'ntend': 0}

_a4_KERNEL = r"""
#define BN 128
#define HP (HKV / 2)
#define ROWB (HKV * 64)
#define R (8 * L)
#define QKV_STRIDE ((2 * HQ + 2 * HKV) * 64)
#define RAW_BYTES 32768
#if F16PV
#define VT_HEAD 16384   // V f16 [128 tok][64 d], SW128 128 B rows
#elif ONESUM
#define VT_HEAD 9216
#else
#define VT_HEAD 8192
#endif
#define VT_BYTES (2 * VT_HEAD)
#define OFF_RAW 0
#define OFF_VT (OFF_RAW + STAGES * RAW_BYTES)
#if L == 8
#define OFF_Q (OFF_VT + NVT * VT_BYTES)
#else
#define OFF_Q OFF_VT
#endif
#define Q_BYTES 17408
#if L == 8 && VBULK
#define STG_BYTES 33792   // per head: O [64][64] f32 (16 KB) + l [64] f32, 16896 B each
#else
#define STG_BYTES 0
#endif
#define OFF_STG (OFF_Q + Q_BYTES)
#define OFF_NEW (OFF_STG + STG_BYTES)
#define OFF_BAR (OFF_NEW + 2048)
#define OFF_FIN (OFF_BAR + 512)
#define OFF_SCHED (OFF_FIN + 256)
#define MAX_SEG 1024
#define OFF_SCHED2 (OFF_SCHED + 16 + 4 * (MAX_SEG + 1))   // SPLITK: [r - 1][lo, hi, seg0, t0] of ranges r = 1..K-1
#define SMEM_TOTAL (OFF_SCHED2 + 16 * (SPLITK - 1))
// R-QKBIAS ones tile: [128 tok][128 B] SW128 (like a K tile); logical bytes k = 0, 1 of every row = 1.0 (e4m3 0x38)
#define OFF_ONES ((SMEM_TOTAL + 1023) & ~1023)
// PRE: page rows of the next R_T tiles in a shared ring (cp.async 4 B per token, commit group per tile): every tile's
// rows are requested R_T tiles ahead, so a CTA's first R_T tiles cost ONE page-table round trip (not one per tile)
#ifndef PRE
#define PRE 0
#endif
#ifndef VTPOS
#define VTPOS 0   // VTCONS: the consumer V transpose AFTER the softmax exps, stage released after it (R-VTPOS, C56)
#endif
#ifndef NTEND
#define NTEND 0     // VTAIL: segment s's new-token unit runs at the END of the loop of the CTA owning s's first real tile;
#endif              // WPAD pad tiles then precede every segment (segment 0 included): that CTA carries the slack
#define WP0 (NTEND ? 1 : 0)
#if NTEND && (!VTAIL || !SCHED1)
#error NTEND needs VTAIL and SCHED1
#endif
#ifndef EARLYPT
#define EARLYPT 0   // verify SCHED1: L2-prefetch the first EARLYPT tiles' page-table rows as soon as lo is known
#endif
#ifndef VTAIL
#define VTAIL 0     // verify R-VTAIL: partials -> private slots (1) / accumulators (2), ONE grid barrier, distributed finish
#endif
#if VTAIL && (L != 8 || QUAD || VBULK || TBATCH || VPLAIN || ONESUM || SKEL || DBGC)
#error VTAIL: verify, per-piece partials only
#endif
#if VTAIL
#undef GPRE
#define GPRE 0      // the distributed finish loads its own gates
#endif
#ifndef SPLITK
#define SPLITK 1    // verify: each CTA works SPLITK ranges = virtual CTAs cta, cta + G, ... of a SPLITK*G split
#endif
#ifndef SPLITKI
#define SPLITKI 1   // SPLITK range r of CTA c: virtual CTA c + r*G (1, interleaved) or SPLITK*c + r (0, adjacent; probe)
#endif
#ifndef SPLITKU
#define SPLITKU 1   // SPLITK consumer: one inlined copy per range (1) or a rolled range loop (0: spills, probe)
#endif
#define VCTA(c, r) (SPLITKI ? (c) + (r) * (int)gridDim.x : SPLITK * (c) + (r))
#ifndef FINSYNC
#define FINSYNC 0   // finish: the row's TPR threads (one warp) sync with __syncwarp instead of the WG barrier
#endif
#ifndef L2POL
#define L2POL 0   // verify: KV gathers L2 evict_first (bit 0), accumulator red.adds / finish loads evict_last (bit 1)
#endif
#ifndef HCONST
#define HCONST 0  // verify consumer instantiated per kv head (h compile-time: smem addresses / descriptors stay uniform)
#endif
#ifndef DINC
#define DINC 0    // verify consumer: wgmma descriptors from per-piece bases + stage offsets, unsigned stage math
#endif
#ifndef QKBIAS
#define QKBIAS 0  // R-QKBIAS (user decision: c folded into Q before its e4m3 rounding); see softmax_qkb
#endif
#ifndef PACE
#define PACE 0
#endif
#define R_T 8
#define OFF_ROWS (OFF_SCHED + 4128)
#if SPLITK > 1 && (L != 8 || PRE || !VTCONS || GW != 4 || QUAD || !SCHED1 || VBULK || TBATCH || WARM || DBGP == 3 || HCONST == 1 || VTAIL)
#error SPLITK > 1: verify, VTCONS, GW 4, SCHED1, per-piece tickets only
#endif
#define FULLMASK 0xffffffffu
// QUAD (verify): 4 consumer warpgroups, (kv head h, token half) = (cw & 1, cw >> 1), each owning 64 of every tile's
// 128 tokens with its own online softmax; partials of both halves go to the same accumulator (fixed reference)
#ifndef QUAD
#define QUAD 0
#endif
#if QUAD && L != 8
#error QUAD is verify-only
#endif
#define NCW (QUAD ? 4 : 2)
#ifndef WARM
#define WARM 0
#endif
#if WARM
#define NDRY (!dry)
#else
#define NDRY true
#endif
// PADQ (verify, block lengths 2..7 run padded to L = 8): rows j >= a.lv are padding. PADQ = 0 (q_len == L) folds every
// row test / clamp away: the generated code is exactly the unpadded kernel's
#ifndef PADQ
#define PADQ 0
#endif
#if PADQ
#define LVQ (a.lv)
#define ROWQ(j) ((j) < a.lv)
#define JQ(j) min((j), a.lv - 1)
#else
#define LVQ L
#define ROWQ(j) true
#define JQ(j) (j)
#endif
#define NTHR (128 * (1 + NCW))
#define BAR_PAIR(h) (9 + (h))   // the two warpgroups of kv head h (QUAD)
#if COLDNI
#define COLD __device__ __noinline__
#else
#define COLD DEVI
#endif

struct Args {
  const __nv_bfloat16* qkv; const int* seq_lens; const int* pt; const long long* loc;
  uint8_t* kc; uint8_t* vc; const float* ksc; const float* vsc; __nv_bfloat16* out;
  float* acc_o; float* acc_l; int* cnt;
  int pt_stride; int nseg; float qk_scale; float eps; int* dbg; int ncopy; float* part_o; float* part_l;
  int lv;   // valid block tokens (<= L): rows j*8+g with j >= lv are padding (zero Q, never stored or accumulated)
};
// verify PLAIN combine: slot (c + seg) per (CTA, segment) piece, slot G + nseg + seg for the new-token unit
DEVI float* part_o_of(const Args& a, int sl, int h) { return a.part_o + ((size_t)sl * 2 + h) * R * 64; }
DEVI float* part_l_of(const Args& a, int sl, int h) { return a.part_l + ((size_t)sl * 2 + h) * R; }

// accumulator copy of this CTA (spreads same-address atomics over ncopy copies)
DEVI float* acc_o_of(const Args& a, int slot) { return a.acc_o + ((size_t)(blockIdx.x % a.ncopy) * a.nseg * 2 + slot) * R * 64; }
DEVI float* acc_l_of(const Args& a, int slot) { return a.acc_l + ((size_t)(blockIdx.x % a.ncopy) * a.nseg * 2 + slot) * R; }

#ifdef TIMELINE
__device__ int* tl_dbg;   // = a.dbg (set at entry) for stamps in helpers without the Args
DEVI uint64_t gtime() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define STAMP(a, h, k) do { if ((threadIdx.x & 127) == 0) ((unsigned long long*)(a).dbg)[(blockIdx.x * 3 + (h)) * 16 + (k)] = gtime(); } while (0)
#define TSTAMP(a, h, k) do { if ((threadIdx.x & 127) == 0 && (k) < 32) ((unsigned long long*)(a).dbg)[132 * 3 * 16 + (blockIdx.x * 3 + (h)) * 32 + (k)] = gtime(); } while (0)
#else
#define STAMP(a, h, k) do {} while (0)
#define TSTAMP(a, h, k) do {} while (0)
#endif
#ifdef WATCHDOG
#define PROG(a, v) do { if ((a).dbg) { asm volatile("st.volatile.global.u32 [%0], %1;" :: "l"((a).dbg + blockIdx.x * 12 + (threadIdx.x >> 5)), "r"((int)(v)) : "memory"); } } while (0)
#else
#define PROG(a, v) do {} while (0)
#endif

DEVI int ceil_div(int a, int b) { return (a + b - 1) / b; }

// segment tiles: max(1, ceil(seq / BN))
DEVI int seg_tiles(const int* seq_lens, int seg) { return max(1, ceil_div(seq_lens[seg / HP], BN)); }

DEVI uint32_t bar_addr(uint8_t* smem, int idx) { return smem_u32(smem + OFF_BAR + 8 * idx); }
#define B_KFULL(s) (s)
#define B_EMPTY(s) (STAGES + (s))
#define B_VFULL(v) (2 * STAGES + (v))
#define B_VTEMPTY(v) (2 * STAGES + NVT + (v))
#define B_VTRDY(v, h) (2 * STAGES + 2 * NVT + 2 * (v) + (h))

DEVI float warp_quad_max(float x) {
  x = fmaxf(x, __shfl_xor_sync(FULLMASK, x, 1));
  return fmaxf(x, __shfl_xor_sync(FULLMASK, x, 2));
}
DEVI float quad_sum(float x) {
  x += __shfl_xor_sync(FULLMASK, x, 1);
  return x + __shfl_xor_sync(FULLMASK, x, 2);
}

// page-table row of token tok (clamped to seq-1: unmasked dependent loads; the cp.async keeps the real mask)
DEVI int page_row(const int* pt_b, int tok, int seq) {
  int tc = min(tok, max(seq - 1, 0));
#if PAGE == 1
  return pt_b[tc];
#else
  return pt_b[tc / PAGE] * PAGE + (tc % PAGE);
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// tile iterator shared by all roles (deterministic from the schedule in smem)
// ----------------------------------------------------------------------------------------------------------------
struct TileIt {
  int seg, t, ntl, b, hp, seq;
  DEVI void load(const Args& a, const int* seg_start, int s, int t0) {
    seg = s; t = t0; ntl = seg_start[s + 1] - seg_start[s]; b = s / HP; hp = s % HP; seq = a.seq_lens[b];
  }
  DEVI void next(const Args& a, const int* seg_start) {
    if (++t == ntl) {
      if (seg + 1 < a.nseg) load(a, seg_start, seg + 1, 0);
      else { seg++; t = 0; }
    }
  }
};

// ----------------------------------------------------------------------------------------------------------------
// producer warpgroup
// ----------------------------------------------------------------------------------------------------------------
DEVI uint32_t lds32(uint32_t addr) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr)); return v; }
DEVI void sts32(uint32_t addr, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(addr), "r"(v) : "memory"); }

#if L == 8
// V raw [tok][128 B] -> V^T [64 d][128 pos] fp8 per head, pos = token-permuted (perm). NTW transposer warps; warp tw
// handles head h = tw % 2 (and, with 4 warps, dim half xh = tw / 2). Thread (t = lane & 3, xl = lane >> 2) builds
// items of 4 words = 4 tokens {tb, tb+1, tb+8, tb+9} x 4 dims; addresses = per-thread registers + constants
struct Tr {
  int P[4], S[4];
  uint32_t sel0, sel1;
  DEVI void init(int h, int lane) {
    const int t = lane & 3, xl = lane >> 2, rot = xl >> 1;
    const int C = (4 * h + (xl >> 2)) ^ (2 * t);
    const int lbase = 2 * t * 128 + 4 * (xl & 3);
#pragma unroll
    for (int K = 0; K < 4; K++) P[K] = lbase + ((C ^ K) << 4);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int dd = 4 * xl + ((k + rot) & 3);
      S[k] = h * VT_HEAD + dd * 128 + 4 * t + ((dd & 7) << 4);
    }
    // first-level byte selectors with the store rotation folded in (slot k holds dim 4x + ((k + rot) & 3))
    const int k0 = rot & 3, k1 = (rot + 1) & 3, k2 = (rot + 2) & 3, k3 = (rot + 3) & 3;
    sel0 = k0 | ((4 + k0) << 4) | (k1 << 8) | ((4 + k1) << 12);
    sel1 = k2 | ((4 + k2) << 4) | (k3 << 8) | ((4 + k3) << 12);
  }
  template <int NTW>
  DEVI void run(uint8_t* smem, int sj, int vj, int tw) const {
    const uint32_t vraw = smem_u32(smem + OFF_RAW + sj * RAW_BYTES + 16384);
    const uint32_t vtb = smem_u32(smem + OFF_VT + vj * VT_BYTES);
    uint32_t PP[4], SS[4];
#pragma unroll
    for (int K = 0; K < 4; K++) PP[K] = vraw + P[K];
    // dim half xh is per-warp with 4 transposer warps: select once (no dynamic register-array index)
    const uint32_t PX0 = (NTW == 4 && (tw >> 1)) ? PP[2] : PP[0], PX1 = (NTW == 4 && (tw >> 1)) ? PP[3] : PP[1];
#pragma unroll
    for (int k = 0; k < 4; k++) SS[k] = vtb + S[k];
    constexpr int NIT = 32 / NTW;
#pragma unroll
    for (int it = 0; it < NIT; it++) {
      // item bits: xh | kb (2) | half
      const int item = NTW == 2 ? it : (it << 1);
      const int xh = NTW == 2 ? (item & 1) : (tw >> 1);
      const int kb = (item >> 1) & 3, half = item >> 3;
      uint32_t r[4];
#pragma unroll
      for (int i = 0; i < 4; i++)
        r[i] = lds32((NTW == 4 ? ((i & 1) ? PX1 : PX0) : PP[2 * xh + (i & 1)]) + (32 * kb + 16 * half + 8 * (i >> 1) + (i & 1)) * 128);
      const uint32_t x0 = prmt(r[0], r[1], sel0), x1 = prmt(r[0], r[1], sel1);
      const uint32_t y0 = prmt(r[2], r[3], sel0), y1 = prmt(r[2], r[3], sel1);
      const uint32_t q[4] = {prmt(x0, y0, 0x5410), prmt(x0, y0, 0x7632), prmt(x1, y1, 0x5410), prmt(x1, y1, 0x7632)};
      const uint32_t kc16 = (2 * kb + half) << 4;
#pragma unroll
      for (int k = 0; k < 4; k++) sts32((SS[k] ^ kc16) + 4096 * xh, q[k]);
    }
  }
};

DEVI void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
// consumer-side V transpose (FA3): warp w of head h's warpgroup turns tokens 32w..32w+31 of the raw V rows into
// V^T [64 d][128 pos] (token-permuted): ldmatrix.trans (b16 = 2 dims) -> prmt 0x6420 / 0x7531 -> stmatrix
DEVI void transpose_v_wg(uint32_t vraw, uint32_t vt, int h, int w, int lane) {
  const int m = lane >> 3, rr = lane & 7;
  const int tok = 32 * w + 8 * m + rr;
  const uint32_t lrow = vraw + tok * 128;
#if LEANP
  // stmatrix row d = 16c + dr with dr = 2rr + (m & 1): (d & 7) and the 16 B chunk are per-thread constants
  const int dr = 2 * rr + (m & 1), chunk = 2 * w + (m >> 1);
  const uint32_t srow = vt + dr * 128 + ((chunk ^ (dr & 7)) << 4);
#pragma unroll
  for (int c = 0; c < 4; c++) {
    uint32_t r0, r1, r2, r3;
    ldsm_x4_t(lrow + (((4 * h + c) ^ rr) << 4), r0, r1, r2, r3);   // tok & 7 == rr
    stsm_x4(srow + c * 2048, prmt(r0, r1, 0x6420), prmt(r0, r1, 0x7531), prmt(r2, r3, 0x6420), prmt(r2, r3, 0x7531));
  }
#else
#pragma unroll
  for (int c = 0; c < 4; c++) {
    uint32_t r0, r1, r2, r3;
    ldsm_x4_t(lrow + (((4 * h + c) ^ (tok & 7)) << 4), r0, r1, r2, r3);
    const int d = 16 * c + 2 * rr + (m & 1);
    const int chunk = 2 * w + (m >> 1);
    stsm_x4(vt + d * 128 + ((chunk ^ (d & 7)) << 4), prmt(r0, r1, 0x6420), prmt(r0, r1, 0x7531), prmt(r2, r3, 0x6420),
            prmt(r2, r3, 0x7531));
  }
#endif
}

DEVI void tr_step(uint8_t* smem, const Tr& tr, int j, int w, int lane) {
  const int sj = j % STAGES, vj = j % NVT;
  mbar_wait(bar_addr(smem, B_KFULL(sj)), (j / STAGES) & 1);
#ifdef TIMELINE
  if (j == 0 && (threadIdx.x & 127) == 0) ((unsigned long long*)tl_dbg)[(blockIdx.x * 3) * 16 + 14] = gtime();
#endif
  mbar_wait(bar_addr(smem, B_VTEMPTY(vj)), ((j / NVT) & 1) ^ 1);
#if DBGP != 1 && F16PV
  {
    // V fp8 -> f16 (FA3's non-fp8 PV operand): 16 fp8 of one head-row chunk -> 32 B of its f16 row, SW128 both sides
    const uint8_t* vraw = smem + OFF_RAW + sj * RAW_BYTES + 16384;
    uint8_t* v16 = smem + OFF_VT + vj * VT_BYTES;
    const int tid = threadIdx.x & 127;
#pragma unroll 4
    for (int it2 = 0; it2 < 8; it2++) {
      const int idx = it2 * 128 + tid, tok = idx >> 3, c = idx & 7, hh = c >> 2, cq = c & 3;
      const uint4 x = *(const uint4*)(vraw + tok * 128 + ((c ^ (tok & 7)) << 4));
      uint32_t hv[8];
      const uint32_t xw[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
      for (int q = 0; q < 4; q++) {
        asm("{.reg .b16 lo, hi;\nmov.b32 {lo, hi}, %2;\ncvt.rn.f16x2.e4m3x2 %0, lo;\ncvt.rn.f16x2.e4m3x2 %1, hi;\n}\n"
            : "=r"(hv[2 * q]), "=r"(hv[2 * q + 1]) : "r"(xw[q]));
      }
      uint8_t* row = v16 + hh * VT_HEAD + tok * 128;
      *(uint4*)(row + (((2 * cq) ^ (tok & 7)) << 4)) = make_uint4(hv[0], hv[1], hv[2], hv[3]);
      *(uint4*)(row + (((2 * cq + 1) ^ (tok & 7)) << 4)) = make_uint4(hv[4], hv[5], hv[6], hv[7]);
    }
  }
#elif DBGP != 1
#if TRLDSM
  // ldmatrix.trans / prmt / stmatrix (FA3): warp w turns tokens 32w..32w+31 of both heads
  {
    const uint32_t vraw = smem_u32(smem + OFF_RAW + sj * RAW_BYTES + 16384);
    const uint32_t vtb = smem_u32(smem + OFF_VT + vj * VT_BYTES);
    transpose_v_wg(vraw, vtb, 0, w, lane);
    transpose_v_wg(vraw, vtb + VT_HEAD, 1, w, lane);
  }
#else
  tr.run<4>(smem, sj, vj, w);
#endif
#endif
  fence_async_smem();
  __syncwarp();
  if (lane == 0) {
    mbar_arrive(bar_addr(smem, B_VFULL(vj)));
    mbar_arrive(bar_addr(smem, B_EMPTY(sj)));
  }
}

// transposer-only warps (GW = 2 layout)
DEVI void transposer(const Args& a, uint8_t* smem, int n, int tw, int lane) {
  Tr tr; tr.init(tw & 1, lane);
  for (int j = 0; j < n; j++) {
    const int sj = j % STAGES, vj = j % NVT;
    mbar_wait(bar_addr(smem, B_KFULL(sj)), (j / STAGES) & 1);
    mbar_wait(bar_addr(smem, B_VTEMPTY(vj)), ((j / NVT) & 1) ^ 1);
#if DBGP != 1
    tr.run<2>(smem, sj, vj, tw);
#endif
    fence_async_smem();
    __syncwarp();
    if (lane == 0) {
      mbar_arrive(bar_addr(smem, B_VFULL(vj)));
      mbar_arrive(bar_addr(smem, B_EMPTY(sj)));
    }
  }
}
#endif

DEVI void cp_async4(uint32_t dst, const void* src, int src_size) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(src_size) : "memory");
}
DEVI void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
DEVI uint64_t pol_evict_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
DEVI uint64_t pol_evict_last() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p; }
DEVI void cp_async16_pol(uint32_t dst, const void* src, int src_size, uint64_t pol) {
  // (src-size + cache-policy together raise an illegal instruction on sm_90: masked rows (src_size 0) read their clamped
  // row instead -- the ragged score mask zeroes their P, the V bytes are finite cache data)
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
DEVI void red_add_v4_pol(float* p, float a, float b, float c, float d, uint64_t pol) {
  asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;\n" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d), "l"(pol) : "memory");
}
DEVI void red_add_f32_pol(float* p, float a, uint64_t pol) {
  asm volatile("red.relaxed.gpu.global.add.L2::cache_hint.f32 [%0], %1, %2;\n" :: "l"(p), "f"(a), "l"(pol) : "memory");
}
DEVI void st_v4_pol(float* p, float a, float b, float c, float d, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;\n" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d), "l"(pol) : "memory");
}
DEVI void st_f32_pol(float* p, float a, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;\n" :: "l"(p), "f"(a), "l"(pol) : "memory");
}
DEVI void red_release_add(int* p, int v) { asm volatile("red.release.gpu.global.add.u32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory"); }
DEVI int ld_acquire(const int* p) { int v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory"); return v; }
DEVI int atom_add_relaxed(int* p, int v) { int o; asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], %2;\n" : "=r"(o) : "l"(p), "r"(v) : "memory"); return o; }
DEVI void st_relaxed(int* p, int v) { asm volatile("st.relaxed.gpu.global.u32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory"); }
#if L2POL & 1
#define GATHER16(d, s_, z) cp_async16_pol((d), (s_), (z), gpol)
#else
#define GATHER16(d, s_, z) cp_async16((d), (s_), (z))
#endif
template <int N> DEVI void cp_async_wait_group() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

// gather warps (GW of them) cover the tile's BN tokens: TPW tokens per warp, RPL page rows per lane
#ifndef GW
#if L == 8
#define GW 2
#else
#define GW 4
#endif
#endif
#define TPW (BN / GW)
#define NTRW (GW == 4 ? 4 : 2)   // transposing warps (verify)
#define RPL (TPW / 32)
#define PRE_ON (PRE && RPL == 1 && PAGE == 1)   // the row ring covers one page row per lane and tile, page size 1

// range records: r = 0 in sched[0..3], r >= 1 at OFF_SCHED2 ([lo, hi, seg0, t0])
DEVI const int* srec(uint8_t* smem, int r) {
  return r == 0 ? (const int*)(smem + OFF_SCHED) : (const int*)(smem + OFF_SCHED2) + 4 * (r - 1);
}
DEVI int srec_n(uint8_t* smem, int r) { const int* rc = srec(smem, r); return rc[1] - rc[0]; }

DEVI void gather(const Args& a, uint8_t* smem, const int* seg_start, int seg0, int t0, int n, int w, int lane) {
#if SPLITK > 1
  // n = tiles of all ranges; start at the first non-empty range; at a range's end the iterator jumps to the next
  // non-empty one (FETCH runs a tile ahead, so the jump costs no exposed page-table load; ring stages continue)
  int kr = 0;
  while (srec_n(smem, kr) <= 0) kr++;
  int kend = srec_n(smem, kr), kbeg = 0;
  TileIt it; it.load(a, seg_start, srec(smem, kr)[2], srec(smem, kr)[3]);
#else
  TileIt it; it.load(a, seg_start, seg0, t0);
#endif
#if L2POL & 1
  const uint64_t gpol = pol_evict_first();   // the KV stream must not evict the accumulators / page tables
#endif
#if L == 8 && GW == 4
  Tr tr; tr.init(w & 1, lane);
#endif
  int rv[RPL];  // page-table row of this lane's tokens; sign bit = masked (tok >= seq), loaded one tile ahead
#define FETCH()                                                                         \
  {                                                                                     \
    const int* ptb = a.pt + (size_t)it.b * a.pt_stride;                                 \
    _Pragma("unroll") for (int q = 0; q < RPL; q++) {                                   \
      const int tok = it.t * BN + TPW * w + 32 * q + lane;                              \
      const int row = page_row(ptb, tok, it.seq);                                       \
      rv[q] = tok < it.seq ? row : (row | (int)0x80000000);                             \
    }                                                                                   \
  }
#if PRE_ON
  TileIt itp = it;   // the tile whose rows the next ROWFETCH requests
  const int* rows = (const int*)(smem + OFF_ROWS);
  const uint32_t rows_s = smem_u32(smem + OFF_ROWS);
#define ROWFETCH(slot, ok)                                                                                \
  {                                                                                                       \
    const int tok_ = itp.t * BN + TPW * w + lane;                                                         \
    const bool v_ = (ok) && tok_ < itp.seq;                                                               \
    cp_async4(rows_s + 4 * ((slot) * BN + TPW * w + lane), a.pt + (size_t)itp.b * a.pt_stride + (v_ ? tok_ : 0), v_ ? 4 : 0); \
    cp_async_commit();                                                                                    \
    if (ok) itp.next(a, seg_start);                                                                       \
  }
#pragma unroll 1
  for (int k = 0; k < R_T; k++) ROWFETCH(k, k < n);
#else
  FETCH();
#endif
  STAMP(a, 0, 6);
  int hp = it.hp;
  const int c = lane & 7;
#if LEANP
  const int rl = lane >> 3;
  const uint32_t dst_e = (TPW * w + rl) * 128 + ((c ^ rl) << 4), dst_o = (TPW * w + rl) * 128 + ((c ^ (rl + 4)) << 4);
  const long long vdelta = a.vc - a.kc;
#endif
  for (int i = 0; i < n; i++) {
    const int s = i % STAGES;
    int cur[RPL];
#if PRE_ON
    cp_async_wait_group<R_T - 1>();   // the group holding tile i's rows (committed R_T groups ago) has landed
    if (i < 4) TSTAMP(a, 0, 16 + i);
    __syncwarp();
    {
      const int rr = rows[(i % R_T) * BN + TPW * w + lane];
      cur[0] = (it.t * BN + TPW * w + lane < it.seq) ? rr : (rr | (int)0x80000000);
    }
    const int cur_hp = it.hp;
    it.next(a, seg_start);
#else
#pragma unroll
    for (int q = 0; q < RPL; q++) cur[q] = rv[q];
    if (i == 0) STAMP(a, 0, 7);
    const int cur_hp = hp;
#if SPLITK > 1
    if (i + 1 == kend && i + 1 < n) {
      STAMP(a, 0, 14);
      kbeg = i + 1;
      do kr++; while (srec_n(smem, kr) <= 0);
      kend += srec_n(smem, kr);
      it.load(a, seg_start, srec(smem, kr)[2], srec(smem, kr)[3]);
    } else
#endif
    it.next(a, seg_start);
    if (i + 1 < n) { FETCH(); hp = it.hp; }
#endif
#if PACE
    // paced issue: at most PACE tiles in flight (all-at-once issue lands every tile late and together, MINER-L P7)
    if (i >= PACE) mbar_wait(bar_addr(smem, B_KFULL((i - PACE) % STAGES)), ((i - PACE) / STAGES) & 1);
#endif
    PROG(a, 1000 + i * 10);
    if (i < 4) TSTAMP(a, 0, 20 + i);
    mbar_wait(bar_addr(smem, B_EMPTY(s)), ((i / STAGES) & 1) ^ 1);
    if (i < 4) TSTAMP(a, 0, 24 + i);
    PROG(a, 1001 + i * 10);
    const uint32_t kdst = smem_u32(smem + OFF_RAW + s * RAW_BYTES);
#if LEANP
    // tile-invariant addressing: row r = TPW*w + 32q + 4j + rl has (r & 7) = rl (j even) / rl + 4 (j odd), so the
    // swizzled destination is one of two per-thread constants + j*512; V sits at a fixed delta from K
    const uint8_t* kbase = a.kc + cur_hp * 128 + c * 16;
#pragma unroll
    for (int q = 0; q < RPL; q++) {
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int rr = __shfl_sync(FULLMASK, cur[q], 4 * j + (lane >> 3));
        const uint8_t* src = kbase + (size_t)(rr & 0x7fffffff) * ROWB;
        const uint32_t off = (j & 1 ? dst_o : dst_e) + q * 32 * 128 + j * 512;
        const int sz = rr >= 0 ? 16 : 0;
        GATHER16(kdst + off, src, sz);
        GATHER16(kdst + 16384 + off, src + vdelta, sz);
      }
    }
#else
#pragma unroll
    for (int q = 0; q < RPL; q++) {
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int tw = 4 * j + (lane >> 3);
        const int rr = __shfl_sync(FULLMASK, cur[q], tw);
        const int r = TPW * w + 32 * q + tw;
        const size_t src = (size_t)(rr & 0x7fffffff) * ROWB + cur_hp * 128 + c * 16;
        const uint32_t off = r * 128 + ((c ^ (r & 7)) << 4);
        const int sz = rr >= 0 ? 16 : 0;
        GATHER16(kdst + off, a.kc + src, sz);
        GATHER16(kdst + 16384 + off, a.vc + src, sz);
      }
    }
#endif
    cp_async_arrive_noinc(bar_addr(smem, B_KFULL(s)));
    if (i == 0) STAMP(a, 0, 13);
#if SPLITK > 1
    if (kbeg > 0 && i == kbeg) STAMP(a, 0, 12);
#endif
    if (i < 16) TSTAMP(a, 0, i);
#if PRE_ON
    __syncwarp();   // every lane has read slot i % R_T
    ROWFETCH(i % R_T, i + R_T < n);
#endif
#if L == 8 && GW == 4 && !VTCONS
    if (i >= LAG) tr_step(smem, tr, i - LAG, w, lane);
#endif
  }
#if PRE_ON
#undef ROWFETCH
#endif
#if L == 8 && GW == 4 && !VTCONS
  for (int j = max(n - LAG, 0); j < n; j++) tr_step(smem, tr, j, w, lane);
#endif
#undef FETCH
}

// ----------------------------------------------------------------------------------------------------------------
// new-token partial (one unit per (segment, kv head), done at kernel start while the gathers fill the ring):
// rmsnorm k -> fp8 (cache rows), v -> fp8, causal attention of the block's L queries to them, red.add of
// sum 2^(s*c - _a4_RREF) v and sum 2^(s*c - _a4_RREF) into the segment accumulator
// ----------------------------------------------------------------------------------------------------------------
DEVI void e4m3x4_to_f(uint32_t w, float* f) {
  uint32_t lo, hi;
  asm("{.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(lo), "=r"(hi) : "r"(w));
  float2 x = __half22float2(*(__half2*)&lo), y = __half22float2(*(__half2*)&hi);
  f[0] = x.x; f[1] = x.y; f[2] = y.x; f[3] = y.y;
}
DEVI void ld_bf16x8(const __nv_bfloat16* p, float* f) {
  uint4 u = *(const uint4*)p;
  const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
#pragma unroll
  for (int e = 0; e < 4; e++) { float2 x = __bfloat1622float2(p2[e]); f[2 * e] = x.x; f[2 * e + 1] = x.y; }
}

constexpr int TPR = 128 / R;     // threads per output row (finisher / new-token layouts)
constexpr int DPT = 64 / TPR;    // dims per thread

COLD void newtok_partial(const Args& a, uint8_t* smem, int seg, int h, int tid, float qk2, float ksc, float vsc) {
  const int b = seg / HP, hp = seg % HP, kvh = hp * 2 + h;
  const int slot = seg * 2 + h;
  const int r = tid / TPR, dq = (tid % TPR) * DPT;
  const int j = r / 8, g = r % 8;
  uint8_t* nk = smem + OFF_NEW + h * 1024;          // [L][64] fp8 k
  uint8_t* nv = nk + 512;                           // [L][64] fp8 v
  // all global loads first: this thread's query dims, and its 4 dims of new token jn's k and v
  float q[DPT];
  const bool rv = ROWQ(j);
  const __nv_bfloat16* qp = a.qkv + (size_t)(b * LVQ + JQ(j)) * QKV_STRIDE + (kvh * 8 + g) * 64 + dq;
#pragma unroll
  for (int k = 0; k < DPT; k += 8) {
    if (DPT >= 8) ld_bf16x8(qp + k, q + k);
  }
  if (DPT == 4) {
    uint2 u = *(const uint2*)qp;
    const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
    float2 x = __bfloat1622float2(p2[0]), y = __bfloat1622float2(p2[1]);
    q[0] = x.x; q[1] = x.y; q[2] = y.x; q[3] = y.y;
  }
  const int jn = tid / 16, d4 = (tid % 16) * 4;
  const bool act = jn < LVQ;   // shuffles stay convergent (L = 1: only half of warp 0 is active)
  const int jc = act ? jn : 0;
  const __nv_bfloat16* kp = a.qkv + (size_t)(b * LVQ + jc) * QKV_STRIDE + (HQ + kvh) * 64 + d4;
  uint2 ku = *(const uint2*)kp, vu = *(const uint2*)(kp + HKV * 64);
  const long long crow = a.loc[b * LVQ + jc];
  float kx[4], vx[4];
  {
    const __nv_bfloat162* k2 = (const __nv_bfloat162*)&ku;
    const __nv_bfloat162* v2 = (const __nv_bfloat162*)&vu;
    float2 x = __bfloat1622float2(k2[0]), y = __bfloat1622float2(k2[1]);
    kx[0] = x.x; kx[1] = x.y; kx[2] = y.x; kx[3] = y.y;
    x = __bfloat1622float2(v2[0]); y = __bfloat1622float2(v2[1]);
    vx[0] = x.x; vx[1] = x.y; vx[2] = y.x; vx[3] = y.y;
  }
  float ss = kx[0] * kx[0] + kx[1] * kx[1] + kx[2] * kx[2] + kx[3] * kx[3];
#pragma unroll
  for (int m = 1; m < 16; m <<= 1) ss += __shfl_xor_sync(FULLMASK, ss, m);
#if PADQ
  if (!act && jn < L) {
    // unused new-token slots (lv < L): zero, so masked weights never meet NaN garbage (0 * NaN = NaN)
    *(uint32_t*)(nk + jn * 64 + d4) = 0u;
    *(uint32_t*)(nv + jn * 64 + d4) = 0u;
  }
#endif
  if (act) {
    const float inv = rsqrtf(ss * (1.f / 64.f) + a.eps);
    const float ik = 1.f / ksc, iv = 1.f / vsc;
    const uint32_t k8 = pack_e4m3x4(kx[0] * inv * ik, kx[1] * inv * ik, kx[2] * inv * ik, kx[3] * inv * ik);
    const uint32_t v8 = pack_e4m3x4(vx[0] * iv, vx[1] * iv, vx[2] * iv, vx[3] * iv);
    *(uint32_t*)(nk + jn * 64 + d4) = k8;
    *(uint32_t*)(nv + jn * 64 + d4) = v8;
    *(uint32_t*)(a.kc + crow * ROWB + kvh * 64 + d4) = k8;
    *(uint32_t*)(a.vc + crow * ROWB + kvh * 64 + d4) = v8;
  }
  if (!rv) {
#pragma unroll
    for (int k = 0; k < DPT; k++) q[k] = 0.f;
  }
  // query: rmsnorm -> e4m3 -> float (as the main loop's fp8 Q)
  float qs = 0.f;
#pragma unroll
  for (int k = 0; k < DPT; k++) qs += q[k] * q[k];
#pragma unroll
  for (int m = 1; m < TPR; m <<= 1) qs += __shfl_xor_sync(FULLMASK, qs, m);
  const float qinv = rsqrtf(qs * (1.f / 64.f) + a.eps);
#pragma unroll
  for (int k = 0; k < DPT; k += 4) e4m3x4_to_f(pack_e4m3x4(q[k] * qinv, q[k + 1] * qinv, q[k + 2] * qinv, q[k + 3] * qinv), q + k);
  named_sync(1 + h, 128);
  float o[DPT], l = 0.f;
#pragma unroll
  for (int k = 0; k < DPT; k++) o[k] = 0.f;
#if SMALLNT
#pragma unroll 1
#else
#pragma unroll
#endif
  for (int jj = 0; jj < L; jj++) {
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < DPT; k += 4) {
      float kf[4];
      e4m3x4_to_f(*(const uint32_t*)(nk + jj * 64 + dq + k), kf);
      s += q[k] * kf[0] + q[k + 1] * kf[1] + q[k + 2] * kf[2] + q[k + 3] * kf[3];
    }
#pragma unroll
    for (int m = 1; m < TPR; m <<= 1) s += __shfl_xor_sync(FULLMASK, s, m);
    const float p = (jj <= j && ROWQ(jj)) ? ex2(s * qk2 - RREF_C) : 0.f;
    l += p;
#pragma unroll
    for (int k = 0; k < DPT; k += 4) {
      float vf[4];
      e4m3x4_to_f(*(const uint32_t*)(nv + jj * 64 + dq + k), vf);
      o[k] += p * vf[0]; o[k + 1] += p * vf[1]; o[k + 2] += p * vf[2]; o[k + 3] += p * vf[3];
    }
  }
#if VPLAIN || VTAIL == 1
  float* ao = part_o_of(a, gridDim.x + a.nseg + seg, h) + r * 64 + dq;
#if L2POL & 2
  const uint64_t spol = pol_evict_last();
#pragma unroll
  for (int k = 0; k < DPT; k += 4) st_v4_pol(ao + k, o[k], o[k + 1], o[k + 2], o[k + 3], spol);
  if ((tid % TPR) == 0) st_f32_pol(part_l_of(a, gridDim.x + a.nseg + seg, h) + r, l, spol);
#else
#pragma unroll
  for (int k = 0; k < DPT; k += 4) *(float4*)(ao + k) = make_float4(o[k], o[k + 1], o[k + 2], o[k + 3]);
  if ((tid % TPR) == 0) part_l_of(a, gridDim.x + a.nseg + seg, h)[r] = l;
#endif
#else
  if (rv) {   // padding rows never touch the accumulator (it must stay zero for the next call)
    float* ao = acc_o_of(a, slot) + r * 64 + dq;
#pragma unroll
#if L2POL & 2
    const uint64_t apol = pol_evict_last();
    for (int k = 0; k < DPT; k += 4) red_add_v4_pol(ao + k, o[k], o[k + 1], o[k + 2], o[k + 3], apol);
    if ((tid % TPR) == 0) red_add_f32_pol(acc_l_of(a, slot) + r, l, apol);
#else
    for (int k = 0; k < DPT; k += 4) red_add_v4(ao + k, o[k], o[k + 1], o[k + 2], o[k + 3]);
    if ((tid % TPR) == 0) red_add_f32(acc_l_of(a, slot) + r, l);
#endif
  }
#endif
}

// sigmoid(gate) of this thread's finisher dims; GatePre keeps it (f16x2) in registers for the segment the warpgroup
// is most likely to finish (its last piece), loaded at that piece's start -> off the tail
struct GatePre { uint32_t s[DPT / 2]; int seg; };
DEVI void gate_sigmoid(const Args& a, int seg, int h, int tid, float* sg) {
  const int b = seg / HP, kvh = (seg % HP) * 2 + h;
  const int r = tid / TPR, dq = (tid % TPR) * DPT;
  const __nv_bfloat16* gp = a.qkv + (size_t)(b * LVQ + JQ(r / 8)) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + r % 8) * 64 + dq;
  if (DPT >= 8) {
#pragma unroll
    for (int k = 0; k < DPT; k += 8) ld_bf16x8(gp + k, sg + k);
  } else {
    uint2 u = *(const uint2*)gp;
    const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
    float2 x = __bfloat1622float2(p2[0]), y = __bfloat1622float2(p2[1]);
    sg[0] = x.x; sg[1] = x.y; sg[2] = y.x; sg[3] = y.y;
  }
#pragma unroll
  for (int k = 0; k < DPT; k++) sg[k] = __fdividef(1.f, 1.f + ex2(-sg[k] * 1.4426950408889634f));
}
// raw gate loads (issued at the last piece's start, consumed at its drain: the DRAM latency hides under the piece)
struct GateRaw { uint4 u[DPT / 8 > 0 ? DPT / 8 : 1]; };
DEVI void gate_raw_issue(const Args& a, int seg, int h, int tid, GateRaw& gr) {
  const int b = seg / HP, kvh = (seg % HP) * 2 + h;
  const int r = tid / TPR, dq = (tid % TPR) * DPT;
  const __nv_bfloat16* gp = a.qkv + (size_t)(b * LVQ + JQ(r / 8)) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + r % 8) * 64 + dq;
#pragma unroll
  for (int k = 0; k < DPT / 8; k++) gr.u[k] = *(const uint4*)(gp + 8 * k);
}
DEVI void gate_raw_finalize(const GateRaw& gr, int seg, GatePre& gp) {
#pragma unroll
  for (int k = 0; k < DPT / 8; k++) {
    const __nv_bfloat162* p2 = (const __nv_bfloat162*)&gr.u[k];
#pragma unroll
    for (int e = 0; e < 4; e++) {
      float2 x = __bfloat1622float2(p2[e]);
      x.x = __fdividef(1.f, 1.f + ex2(-x.x * 1.4426950408889634f));
      x.y = __fdividef(1.f, 1.f + ex2(-x.y * 1.4426950408889634f));
      __half2 v = __floats2half2_rn(x.x, x.y);
      gp.s[4 * k + e] = *(uint32_t*)&v;
    }
  }
  gp.seg = seg;
}
DEVI void gate_pre_load(const Args& a, int seg, int h, int tid, GatePre& gp) {
  float sg[DPT];
  gate_sigmoid(a, seg, h, tid, sg);
#pragma unroll
  for (int k = 0; k < DPT / 2; k++) { __half2 v = __floats2half2_rn(sg[2 * k], sg[2 * k + 1]); gp.s[k] = *(uint32_t*)&v; }
  gp.seg = seg;
}

// finisher (warpgroup that completed a segment's ticket): out = rmsnorm(acc_o / acc_l * v_scale) * sigmoid(gate);
// one round of independent loads, then re-zero the accumulator and the ticket
COLD void finish(const Args& a, uint8_t* smem, int seg, int h, int tid, float vsc, const GatePre& gpre) {
  const int b = seg / HP, hp = seg % HP, kvh = hp * 2 + h;
  const int slot = seg * 2 + h;
  const int r = tid / TPR, dq = (tid % TPR) * DPT;
  const int j = r / 8, g = r % 8;
  const bool rv = ROWQ(j);
  const int tokq = b * LVQ + JQ(j), head = kvh * 8 + g;
  float o[DPT], gt[DPT];
  float* ao = a.acc_o + (size_t)slot * R * 64 + r * 64 + dq;
  float* al = a.acc_l + (size_t)slot * R + r;
#if VPLAIN
  // CTAs owning the segment's tiles: c(x) = ((x + 1) G - 1) / NT (empty CTA ranges skipped), + the new-token slot
  float l;
  {
    const int* sst = (const int*)(smem + OFF_SCHED) + 4;
    const int NT = sst[a.nseg], G = gridDim.x;
    const int c0 = (int)((unsigned)((sst[seg] + 1) * G - 1) / (unsigned)NT);
    const int c1 = (int)((unsigned)(sst[seg + 1] * G - 1) / (unsigned)NT);
    const float* p0 = part_o_of(a, G + a.nseg + seg, h) + r * 64 + dq;
#pragma unroll
    for (int k = 0; k < DPT; k += 4) { float4 v = __ldcg((const float4*)(p0 + k)); o[k] = v.x; o[k + 1] = v.y; o[k + 2] = v.z; o[k + 3] = v.w; }
    l = __ldcg(part_l_of(a, G + a.nseg + seg, h) + r);
#pragma unroll 2
    for (int cc = c0; cc <= c1; cc++) {
      if ((unsigned)(cc * NT) / (unsigned)G == (unsigned)((cc + 1) * NT) / (unsigned)G) continue;
      const float* pp = part_o_of(a, cc + seg, h) + r * 64 + dq;
#pragma unroll
      for (int k = 0; k < DPT; k += 4) { float4 v = __ldcg((const float4*)(pp + k)); o[k] += v.x; o[k + 1] += v.y; o[k + 2] += v.z; o[k + 3] += v.w; }
      l += __ldcg(part_l_of(a, cc + seg, h) + r);
    }
  }
#else
#pragma unroll
  for (int k = 0; k < DPT; k += 4) { float4 v = __ldcg((const float4*)(ao + k)); o[k] = v.x; o[k + 1] = v.y; o[k + 2] = v.z; o[k + 3] = v.w; }
  const float l = __ldcg(al);
#endif
  if (gpre.seg == seg) {
#pragma unroll
    for (int k = 0; k < DPT / 2; k++) { float2 v = __half22float2(*(const __half2*)&gpre.s[k]); gt[2 * k] = v.x; gt[2 * k + 1] = v.y; }
  } else {
    gate_sigmoid(a, seg, h, tid, gt);
  }
  STAMP(a, 1 + h, 6);
  // every lane's loads are done before any lane zeroes (l is shared by the row's TPR threads)
#if FINSYNC && !VPLAIN
  static_assert(32 % TPR == 0, "a row's threads must sit in one warp");
  __syncwarp();
#else
  named_sync(1 + h, 128);
#endif
  STAMP(a, 1 + h, 7);
#if !VPLAIN
#pragma unroll
  for (int k = 0; k < DPT; k += 4) *(float4*)(ao + k) = make_float4(0.f, 0.f, 0.f, 0.f);
  if ((tid % TPR) == 0) *al = 0.f;
#endif
  if (tid == 0) a.cnt[slot] = 0;
  const float sc = vsc * __fdividef(1.f, rv ? l : 1.f);
  float s2 = 0.f;
#pragma unroll
  for (int k = 0; k < DPT; k++) { o[k] *= sc; s2 += o[k] * o[k]; }
#pragma unroll
  for (int m = 1; m < TPR; m <<= 1) s2 += __shfl_xor_sync(FULLMASK, s2, m);
  const float oinv = rsqrtf(s2 * (1.f / 64.f) + a.eps);
  STAMP(a, 1 + h, 8);
  __nv_bfloat16* op = a.out + (size_t)tokq * (HQ * 64) + head * 64 + dq;
#pragma unroll
  for (int k = 0; k < DPT; k += 8) {
    uint4 u;
    __nv_bfloat162* p2 = (__nv_bfloat162*)&u;
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const float y0 = o[k + 2 * e] * oinv * gt[k + 2 * e];
      const float y1 = o[k + 2 * e + 1] * oinv * gt[k + 2 * e + 1];
      p2[e] = __floats2bfloat162_rn(y0, y1);
    }
    if (DPT >= 8 && rv) *(uint4*)(op + k) = u;
  }
  if (DPT == 4) {
    __nv_bfloat162 p0 = __floats2bfloat162_rn(o[0] * oinv * gt[0], o[1] * oinv * gt[1]);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(o[2] * oinv * gt[2], o[3] * oinv * gt[3]);
    uint2 u; *(__nv_bfloat162*)&u.x = p0; *(__nv_bfloat162*)&u.y = p1;
    if (rv) *(uint2*)op = u;
  }
  STAMP(a, 1 + h, 9);
}

#if VTAIL
// ---- R-VTAIL: after its last piece every CTA arrives at ONE grid barrier, then finishes its share of the
// (segment, head, row) space: rows [c*TOT/G, (c+1)*TOT/G), TOT = nseg * 2 * R. No tickets, no last-arrival finisher
// (the old tail: max(loop end) + ticket + one warpgroup finishing all 64 rows of a segment head).
//
//   consumer WGs:  pieces -> partial stores | fence | bar(7, 256) | arrive cnt[VTC] | spin until G | finish rows
//   partials (VTAIL 1): piece (CTA c, segment s) -> slot c + s (unique: CTA ranges are ordered), new-token unit of s
//   -> slot G + nseg + s. The CTAs holding segment s's pieces are the owners of its first and last real tile, and every
//   non-empty range in between (real tile t of segment s sits at virtual position t + WPAD*s; owner(v) =
//   ((v + 1) G - 1) / NTV inverts the schedule's vlo_c = c NTV / G). VTAIL 2: the pieces red.add into the segment
//   accumulator as before; the finisher reads it and zeroes it for the next call.
//   The last CTA through the barrier (exit counter cnt[VTX] reaches G) zeroes both counters: nothing is carried across
//   calls. Needs all G CTAs resident (G <= #SMs at 1 CTA / SM, checked on the host).
#define VTC 4000   // barrier counters in the ticket array (tickets use slots < 2 * nseg <= 2048)
#define VTX 4032
#ifndef VTR
#define VTR 8      // finisher threads per output row: 16 / 8 / 4 -> 4 / 8 / 16 dims each, 16 / 32 / 64 rows per pass
#endif
#define VD (64 / VTR)
struct VtGate { uint32_t u[VD / 2]; };   // raw bf16x2 gate words of a thread's VD dims
DEVI void vt_gate_raw(const Args& a, int q, int d0, VtGate& g) {
  const int sh = q / R, r = q % R, seg = sh >> 1, hh = sh & 1;
  const int b = seg / HP, kvh = (seg % HP) * 2 + hh;
  const __nv_bfloat16* gp = a.qkv + (size_t)(b * LVQ + JQ(r >> 3)) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + (r & 7)) * 64 + d0;
  if (VD == 4) {
    const uint2 v = *(const uint2*)gp;
    g.u[0] = v.x; g.u[1] = v.y;
  } else {
#pragma unroll
    for (int k = 0; k < VD / 8; k++) {
      const uint4 v = *(const uint4*)(gp + 8 * k);
      g.u[4 * k] = v.x; g.u[4 * k + 1] = v.y; g.u[4 * k + 2] = v.z; g.u[4 * k + 3] = v.w;
    }
  }
}
DEVI void vt_gate(const VtGate& g, float* gt) {
#pragma unroll
  for (int k = 0; k < VD / 2; k++) {
    const float2 x = __bfloat1622float2(*(const __nv_bfloat162*)&g.u[k]);
    gt[2 * k] = __fdividef(1.f, 1.f + ex2(-x.x * 1.4426950408889634f));
    gt[2 * k + 1] = __fdividef(1.f, 1.f + ex2(-x.y * 1.4426950408889634f));
  }
}
COLD void vtail_finish(const Args& a, uint8_t* smem, const int* seg_start, int h, int tid, float vsc) {
  const int ct = 128 * h + tid;                 // both consumer warpgroups: 256 threads
  const int G = gridDim.x, c = blockIdx.x;
  const int TOT = a.nseg * 2 * R;
  const int q0 = (int)(((long long)c * TOT) / G), q1 = (int)(((long long)(c + 1) * TOT) / G);
  constexpr int RPP = 256 / VTR;                // rows per pass
  const int rl = ct / VTR, d0 = (ct % VTR) * VD;
  // gates of the first two passes: issued before the barrier, converted after it
  VtGate g0, g1;
  vt_gate_raw(a, min(q0 + rl, TOT - 1), d0, g0);
  vt_gate_raw(a, min(q0 + RPP + rl, TOT - 1), d0, g1);
  named_sync(7, 256);                           // both warpgroups' partial stores precede (CTA scope) ...
  if (ct == 0) {
    red_release_add(a.cnt + VTC, 1);            // ... this gpu-scope release (cumulative; cooperative-groups pattern)
#ifdef WATCHDOG
    long long spin = 0;
    while (ld_acquire(a.cnt + VTC) < G) { if (++spin > (1ll << 26)) { printf("VTAIL barrier stuck: block %d\n", c); __trap(); } }
#else
    while (ld_acquire(a.cnt + VTC) < G) {}
#endif
    if (atom_add_relaxed(a.cnt + VTX, 1) == G - 1) { st_relaxed(a.cnt + VTC, 0); st_relaxed(a.cnt + VTX, 0); }
  }
  named_sync(7, 256);
  STAMP(a, 1 + h, 12);
#if VTAIL == 1
  const int NT = seg_start[a.nseg], NTV = NT + WPAD * max(a.nseg - 1 + WP0, 0);
#endif
#pragma unroll 1
  for (int qb = q0; qb < q1; qb += RPP) {
    const int q = qb + rl;
    const bool act = q < q1;
    const int qq = act ? q : q1 - 1;            // idle lanes duplicate a row: the row's shuffles stay convergent
    const int sh = qq / R, r = qq % R, seg = sh >> 1, hh = sh & 1;
    VtGate gg;
    if (qb == q0) gg = g0;
    else if (qb == q0 + RPP) gg = g1;
    else vt_gate_raw(a, qq, d0, gg);
    float o[VD], l = 0.f;
#pragma unroll
    for (int k = 0; k < VD; k++) o[k] = 0.f;
#if VTAIL == 1
    const int vf = seg_start[seg] + WPAD * (seg + WP0), vl = seg_start[seg + 1] - 1 + WPAD * (seg + WP0);
    const int ca = (int)((unsigned)((vf + 1) * G - 1) / (unsigned)NTV);
    const int cb = min((int)((unsigned)((vl + 1) * G - 1) / (unsigned)NTV), G - 1);
#pragma unroll 8
    for (int cc = ca; cc <= cb; cc++) {
      // CTAs strictly inside the segment hold a piece iff their virtual range is non-empty (NTV < G only)
      const bool ok = cc == ca || cc == cb || NTV >= G ||
                      (unsigned)(cc * NTV) / (unsigned)G != (unsigned)((cc + 1) * NTV) / (unsigned)G;
      const float* po = part_o_of(a, cc + seg, hh) + r * 64 + d0;
      float4 v[VD / 4];
#pragma unroll
      for (int k = 0; k < VD / 4; k++) v[k] = __ldcg((const float4*)(po + 4 * k));
      const float lv = __ldcg(part_l_of(a, cc + seg, hh) + r);
      if (ok) {
#pragma unroll
        for (int k = 0; k < VD / 4; k++) { o[4 * k] += v[k].x; o[4 * k + 1] += v[k].y; o[4 * k + 2] += v[k].z; o[4 * k + 3] += v[k].w; }
        l += lv;
      }
    }
    {
      const float* po = part_o_of(a, G + a.nseg + seg, hh) + r * 64 + d0;
#pragma unroll
      for (int k = 0; k < VD / 4; k++) {
        const float4 v = __ldcg((const float4*)(po + 4 * k));
        o[4 * k] += v.x; o[4 * k + 1] += v.y; o[4 * k + 2] += v.z; o[4 * k + 3] += v.w;
      }
      l += __ldcg(part_l_of(a, G + a.nseg + seg, hh) + r);
    }
#else
    {
      float* ao = a.acc_o + (size_t)sh * R * 64 + r * 64 + d0;   // ncopy == 1 (host)
      float* al = a.acc_l + (size_t)sh * R + r;
#pragma unroll
      for (int k = 0; k < VD / 4; k++) {
        const float4 v = __ldcg((const float4*)(ao + 4 * k));
        o[4 * k] = v.x; o[4 * k + 1] = v.y; o[4 * k + 2] = v.z; o[4 * k + 3] = v.w;
      }
      l = __ldcg(al);
      if (act) {                                // zero for the next call (each row has exactly one finisher group)
#pragma unroll
        for (int k = 0; k < VD / 4; k++) *(float4*)(ao + 4 * k) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (d0 == 0) *al = 0.f;
      }
    }
#endif
    float gt[VD];
    vt_gate(gg, gt);
    const int j = r >> 3, g = r & 7;
    const bool rv = ROWQ(j);
    const float sc = vsc * __fdividef(1.f, rv ? l : 1.f);
    float s2 = 0.f;
#pragma unroll
    for (int k = 0; k < VD; k++) { o[k] *= sc; s2 += o[k] * o[k]; }
#pragma unroll
    for (int m = 1; m < VTR; m <<= 1) s2 += __shfl_xor_sync(FULLMASK, s2, m);
    const float oinv = rsqrtf(s2 * (1.f / 64.f) + a.eps);
    if (act && rv) {
      const int b = seg / HP, kvh = (seg % HP) * 2 + hh;
      __nv_bfloat16* op = a.out + (size_t)(b * LVQ + JQ(j)) * (HQ * 64) + (kvh * 8 + g) * 64 + d0;
      uint32_t w[VD / 2];
#pragma unroll
      for (int k = 0; k < VD / 2; k++) {
        __nv_bfloat162 pk = __floats2bfloat162_rn(o[2 * k] * oinv * gt[2 * k], o[2 * k + 1] * oinv * gt[2 * k + 1]);
        w[k] = *(uint32_t*)&pk;
      }
      if (VD == 4) *(uint2*)op = make_uint2(w[0], w[1]);
      else {
#pragma unroll
        for (int k = 0; k < VD / 8; k++) *(uint4*)(op + 8 * k) = make_uint4(w[4 * k], w[4 * k + 1], w[4 * k + 2], w[4 * k + 3]);
      }
    }
  }
  STAMP(a, 1 + h, 4);
}
#endif

// ticket: count this piece's tiles; returns true (WG-uniform) if this warpgroup completed the segment
DEVI bool ticket(const Args& a, uint8_t* smem, int seg, int h, int tid, int npiece, int ntl) {
  __threadfence();
  named_sync(1 + h, 128);
  volatile int* flag = (volatile int*)(smem + OFF_BAR + 256 + 4 * h);
  if (tid == 0) {
    const int old = atom_add_acqrel(a.cnt + seg * 2 + h, npiece);
    *flag = (old + npiece == ntl);
  }
  named_sync(1 + h, 128);
  const bool last = *flag;
  if (last) __threadfence();
  return last;
}

// ----------------------------------------------------------------------------------------------------------------
// verify consumer (L = 8): one m64 tile per kv head, wgmma
// ----------------------------------------------------------------------------------------------------------------
#if L == 8
DEVI void load_q_verify(const Args& a, uint8_t* smem, const TileIt& it, int h, int tid, int qb) {
  // rows r = j*8 + g; thread: row tid/2, 32 dims
  const int r = tid >> 1, half = tid & 1;
  const int kvh = it.hp * 2 + h;
  const bool rv = ROWQ(r >> 3);
  const __nv_bfloat16* qp = a.qkv + (size_t)(it.b * LVQ + JQ(r >> 3)) * QKV_STRIDE + (kvh * 8 + (r & 7)) * 64 + 32 * half;
  float x[32];
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 32; k += 8) {
    uint4 u = rv ? *(const uint4*)(qp + k) : make_uint4(0u, 0u, 0u, 0u);   // padding rows: zero Q
    const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
#pragma unroll
    for (int e = 0; e < 4; e++) { float2 f = __bfloat1622float2(p2[e]); x[k + 2 * e] = f.x; x[k + 2 * e + 1] = f.y; }
  }
#pragma unroll
  for (int k = 0; k < 32; k++) ss += x[k] * x[k];
  ss += __shfl_xor_sync(FULLMASK, ss, 1);
#if QKBIAS && VTCONS == 2 && VTPOS && !IEXP16 && !F16S && !F16PV && !ONESUM && !SKEL && !POLYX && !DBGX && !QUAD && !PINGPONG
  const float inv = rsqrtf(ss / 64.f + a.eps) * (a.qk_scale * *a.ksc);   // R-QKBIAS: c folded in before e4m3 rounding
#else
  const float inv = rsqrtf(ss / 64.f + a.eps);
#endif
  uint8_t* q = smem + OFF_Q + qb * 8192;
#pragma unroll
  for (int c = 0; c < 2; c++) {
    uint4 u;
    u.x = pack_e4m3x4(x[16 * c + 0] * inv, x[16 * c + 1] * inv, x[16 * c + 2] * inv, x[16 * c + 3] * inv);
    u.y = pack_e4m3x4(x[16 * c + 4] * inv, x[16 * c + 5] * inv, x[16 * c + 6] * inv, x[16 * c + 7] * inv);
    u.z = pack_e4m3x4(x[16 * c + 8] * inv, x[16 * c + 9] * inv, x[16 * c + 10] * inv, x[16 * c + 11] * inv);
    u.w = pack_e4m3x4(x[16 * c + 12] * inv, x[16 * c + 13] * inv, x[16 * c + 14] * inv, x[16 * c + 15] * inv);
    const int chunk = 4 * h + 2 * half + c;
    *(uint4*)(q + r * 128 + ((chunk ^ (r & 7)) << 4)) = u;
  }
}

// S (64 regs) -> fp8 A fragments of PV (16 regs), FA3 register order (see perm)
DEVI void pack_p(const float* s, uint32_t* pa) {
#pragma unroll
  for (int kb = 0; kb < 4; kb++) {
    const float* x = s + 16 * kb;
    pa[4 * kb + 0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
    pa[4 * kb + 1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
    pa[4 * kb + 2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
    pa[4 * kb + 3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
  }
}

// ---- f16 scores (F16S): S accumulated in f16 by the QK wgmma (32 x f16x2: reg 2j = row g, cols 8j+2t..+1;
// reg 2j+1 = row g+8), softmax in packed f16x2 math (HMNMX2 / HFMA2 / ex2.f16x2 / HADD2), P -> e4m3x2 directly
DEVI uint32_t h2max(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEVI uint32_t h2fma(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DEVI uint32_t h2add(uint32_t a, uint32_t b) { uint32_t r; asm("add.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEVI uint32_t h2ex2(uint32_t a) { uint32_t r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(a)); return r; }
DEVI uint32_t f2h2(float x) { __half2 v = __float2half2_rn(x); return *(uint32_t*)&v; }
DEVI float h2maxf(uint32_t a) { __half2 v = *(__half2*)&a; return fmaxf(__low2float(v), __high2float(v)); }
DEVI float h2sumf(uint32_t a) { __half2 v = *(__half2*)&a; return __low2float(v) + __high2float(v); }
DEVI uint32_t e4m3x2_from_h2(uint32_t a) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(a)); return (uint32_t)r;
}
DEVI void softmax_tile_h(uint32_t* s, float c, float& m0, float& m1, float& l0, float& l1, float& al0, float& al1,
                         bool ragged, int kbase, int seq, int t) {
  if (ragged) {
#pragma unroll
    for (int jb = 0; jb < 16; jb++) {
      const int k0 = kbase + 8 * jb + 2 * t;
      const uint32_t keep = (k0 >= seq ? 0u : 0xffffu) | (k0 + 1 >= seq ? 0u : 0xffff0000u);
      const uint32_t ninf = 0xfc00fc00u & ~keep;
      s[2 * jb] = (s[2 * jb] & keep) | ninf;
      s[2 * jb + 1] = (s[2 * jb + 1] & keep) | ninf;
    }
  }
  uint32_t xa[4], xb[4];
#pragma unroll
  for (int q = 0; q < 4; q++) { xa[q] = s[8 * q]; xb[q] = s[8 * q + 1]; }
#pragma unroll
  for (int jb = 1; jb < 4; jb++) {
#pragma unroll
    for (int q = 0; q < 4; q++) { xa[q] = h2max(xa[q], s[8 * q + 2 * jb]); xb[q] = h2max(xb[q], s[8 * q + 2 * jb + 1]); }
  }
  float x0 = h2maxf(h2max(h2max(xa[0], xa[1]), h2max(xa[2], xa[3])));
  float x1 = h2maxf(h2max(h2max(xb[0], xb[1]), h2max(xb[2], xb[3])));
  x0 = warp_quad_max(x0) * c;
  x1 = warp_quad_max(x1) * c;
  const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
  const float u0 = (n0 == -INFINITY) ? 0.f : n0, u1 = (n1 == -INFINITY) ? 0.f : n1;
  al0 = ex2(m0 - u0); al1 = ex2(m1 - u1);
  m0 = n0; m1 = n1;
  const uint32_t c2 = f2h2(c), b0 = f2h2(8.f - u0), b1 = f2h2(8.f - u1);
  uint32_t ra[2] = {0u, 0u}, rb[2] = {0u, 0u};
#pragma unroll
  for (int jb = 0; jb < 16; jb++) {
    s[2 * jb] = h2ex2(h2fma(s[2 * jb], c2, b0));
    s[2 * jb + 1] = h2ex2(h2fma(s[2 * jb + 1], c2, b1));
    ra[jb & 1] = h2add(ra[jb & 1], s[2 * jb]);
    rb[jb & 1] = h2add(rb[jb & 1], s[2 * jb + 1]);
  }
  l0 = fmaf(l0, al0, h2sumf(ra[0]) + h2sumf(ra[1]));
  l1 = fmaf(l1, al1, h2sumf(rb[0]) + h2sumf(rb[1]));
}
DEVI void pack_p_h(const uint32_t* s, uint32_t* pa) {
#pragma unroll
  for (int kb = 0; kb < 4; kb++) {
    const uint32_t* x = s + 8 * kb;   // n8 blocks 4kb..4kb+3: regs (row g, row g+8) pairs
    pa[4 * kb + 0] = e4m3x2_from_h2(x[0]) | (e4m3x2_from_h2(x[2]) << 16);
    pa[4 * kb + 1] = e4m3x2_from_h2(x[1]) | (e4m3x2_from_h2(x[3]) << 16);
    pa[4 * kb + 2] = e4m3x2_from_h2(x[4]) | (e4m3x2_from_h2(x[6]) << 16);
    pa[4 * kb + 3] = e4m3x2_from_h2(x[5]) | (e4m3x2_from_h2(x[7]) << 16);
  }
}

// exp2 on the FMA pipe (FA4-style MUFU offload): x <= 8, clamped at -24 (e4m3 P flushes below 2^-9 anyway).
// round(x) via the 1.5*2^23 magic add, 2^f (|f| <= 0.5) by a degree-2 minimax polynomial (max rel err 1.7e-3), the
// exponent added with an IMAD: 3 FADD + 2 FFMA + 1 IMAD, no ALU / MUFU
DEVI float ex2_poly(float x) {
  x = fmaxf(x, -24.f);
  const float t = x + 12582912.f;
  const float f = x - (t - 12582912.f);
  const float p = fmaf(fmaf(0.23841005f, f, 0.70342261f), f, 1.00044302f);
  return __int_as_float(__float_as_int(t) * 8388608 + __float_as_int(p));
}

// online softmax on S (rows g / g+8 of this warp): S <- P = 2^(s*c - m + 8); returns via m/l/alpha
DEVI void softmax_tile(float* s, float c, float& m0, float& m1, float& l0, float& l1, float& al0, float& al1,
                       bool ragged, int kbase, int seq, int t) {
  if (ragged) {
#pragma unroll
    for (int jb = 0; jb < 16; jb++) {
      const int k0 = kbase + 8 * jb + 2 * t;
      if (k0 >= seq) { s[4 * jb] = -INFINITY; s[4 * jb + 2] = -INFINITY; }
      if (k0 + 1 >= seq) { s[4 * jb + 1] = -INFINITY; s[4 * jb + 3] = -INFINITY; }
    }
  }
  // 4 independent max / sum chains per row (the softmax is dependency-latency bound, not MUFU bound)
  float xa[4], xb[4];
#pragma unroll
  for (int q = 0; q < 4; q++) { xa[q] = fmaxf(s[16 * q], s[16 * q + 1]); xb[q] = fmaxf(s[16 * q + 2], s[16 * q + 3]); }
#pragma unroll
  for (int jb = 1; jb < 4; jb++) {
#pragma unroll
    for (int q = 0; q < 4; q++) {
      xa[q] = fmaxf(xa[q], fmaxf(s[16 * q + 4 * jb], s[16 * q + 4 * jb + 1]));
      xb[q] = fmaxf(xb[q], fmaxf(s[16 * q + 4 * jb + 2], s[16 * q + 4 * jb + 3]));
    }
  }
  float x0 = fmaxf(fmaxf(xa[0], xa[1]), fmaxf(xa[2], xa[3]));
  float x1 = fmaxf(fmaxf(xb[0], xb[1]), fmaxf(xb[2], xb[3]));
#if DBGX == 3 || DBGX == 5
  x0 = 4.f; x1 = 4.f;   // ablation: no max reduction (wrong results)
#else
  x0 = warp_quad_max(x0) * c;
  x1 = warp_quad_max(x1) * c;
#endif
  const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
  const float u0 = (n0 == -INFINITY) ? 0.f : n0, u1 = (n1 == -INFINITY) ? 0.f : n1;
  al0 = ex2(m0 - u0); al1 = ex2(m1 - u1);
  m0 = n0; m1 = n1;
  const float b0 = 8.f - u0, b1 = 8.f - u1;
  float ra[4] = {0.f, 0.f, 0.f, 0.f}, rb[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int jb = 0; jb < 16; jb++) {
#if DBGX == 1 || DBGX == 5
    s[4 * jb] = fmaf(s[4 * jb], c, b0) * 0.01f + 1.f;
    s[4 * jb + 1] = fmaf(s[4 * jb + 1], c, b0) * 0.01f + 1.f;
    s[4 * jb + 2] = fmaf(s[4 * jb + 2], c, b1) * 0.01f + 1.f;
    s[4 * jb + 3] = fmaf(s[4 * jb + 3], c, b1) * 0.01f + 1.f;
#elif DBGX == 2
    s[4 * jb] = ex2(ex2(fmaf(s[4 * jb], c, b0)) * 1e-30f + fmaf(s[4 * jb], c, b0));
    s[4 * jb + 1] = ex2(ex2(fmaf(s[4 * jb + 1], c, b0)) * 1e-30f + fmaf(s[4 * jb + 1], c, b0));
    s[4 * jb + 2] = ex2(ex2(fmaf(s[4 * jb + 2], c, b1)) * 1e-30f + fmaf(s[4 * jb + 2], c, b1));
    s[4 * jb + 3] = ex2(ex2(fmaf(s[4 * jb + 3], c, b1)) * 1e-30f + fmaf(s[4 * jb + 3], c, b1));
#elif POLYX
    // POLYX of every 8 elements on the FMA pipe, the rest on MUFU (balances the two pipes)
    s[4 * jb] = ((jb * 4 + 0) % 8 < POLYX) ? ex2_poly(fmaf(s[4 * jb], c, b0)) : ex2(fmaf(s[4 * jb], c, b0));
    s[4 * jb + 1] = ((jb * 4 + 1) % 8 < POLYX) ? ex2_poly(fmaf(s[4 * jb + 1], c, b0)) : ex2(fmaf(s[4 * jb + 1], c, b0));
    s[4 * jb + 2] = ((jb * 4 + 2) % 8 < POLYX) ? ex2_poly(fmaf(s[4 * jb + 2], c, b1)) : ex2(fmaf(s[4 * jb + 2], c, b1));
    s[4 * jb + 3] = ((jb * 4 + 3) % 8 < POLYX) ? ex2_poly(fmaf(s[4 * jb + 3], c, b1)) : ex2(fmaf(s[4 * jb + 3], c, b1));
#elif defined(NOFMA)
    // TIMING BOUND ONLY (wrong results, radical6 C59): the exp input straight from the QK accumulator
    s[4 * jb] = ex2(s[4 * jb]); s[4 * jb + 1] = ex2(s[4 * jb + 1]);
    s[4 * jb + 2] = ex2(s[4 * jb + 2]); s[4 * jb + 3] = ex2(s[4 * jb + 3]);
#else
    s[4 * jb] = ex2(fmaf(s[4 * jb], c, b0));
    s[4 * jb + 1] = ex2(fmaf(s[4 * jb + 1], c, b0));
    s[4 * jb + 2] = ex2(fmaf(s[4 * jb + 2], c, b1));
    s[4 * jb + 3] = ex2(fmaf(s[4 * jb + 3], c, b1));
#endif
#if !ONESUM && !NOSUM
    ra[jb & 3] += s[4 * jb] + s[4 * jb + 1];
    rb[jb & 3] += s[4 * jb + 2] + s[4 * jb + 3];
#endif
  }
#if !ONESUM && !NOSUM
  l0 = fmaf(l0, al0, (ra[0] + ra[1]) + (ra[2] + ra[3]));
  l1 = fmaf(l1, al1, (rb[0] + rb[1]) + (rb[2] + rb[3]));
#endif
}

#if L == 8
#define QKB_ON (QKBIAS && VTCONS == 2 && VTPOS && !IEXP16 && !F16S && !F16PV && !ONESUM && !SKEL && !POLYX && !DBGX && !QUAD && !PINGPONG)
#else
#define QKB_ON 0
#endif
#if QKB_ON
// ---- R-QKBIAS (radical review 6, C59): no FFMA in front of the 64 exps per warp-tile.
// (1) c = qk_scale * ksc is folded into the query before its e4m3 rounding (load_q_verify), so S = q' . k is already
//     in log2 units; (2) the per-row exp bias b (two e4m3 parts b_hi + b_lo, A-fragment bytes k = 0, 1 of rows g / g+8,
//     t == 0 lanes) is added by a THIRD QK k-step (RS wgmma against the constant ones tile): S' = c s + b comes straight
//     from the accumulator; (3) speculative exps P = 2^S', this WG's V transpose, THEN the row max and one warp vote:
//     a row max above 8.75 (P > 2^8.75 < 448) rescales P by 2^-d and moves the (lagged) bias. Exact bookkeeping per
//     row: P = 2^(c s - m + 8) with m = 8 - b_used + d (b_used = the e4m3 parts' exact sum), alpha = 2^(m_old - m_new).
//     The first tile of a piece (no reference yet) and any thread whose local max exceeds 120 (2^S' would leave the f32
//     range) take the exact path: row max first, S' shifted so the max is 8, then the exps.
__device__ __forceinline__ void wgmma_m64n128k32_rs(float* d, const uint32_t* a, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
#ifndef QKB_HEAD
#define QKB_HEAD 2.f   // a (re)set bias targets row max S' = 8 - QKB_HEAD: room for the running max to grow before the
#endif                 // 8.75 overflow vote fires again (P max 2^6 instead of 2^8: e4m3 still spans 2^-15 below it)
DEVI uint32_t qkb_code(float x) { return pack_e4m3x2(x, 0.f) & 0xffu; }
DEVI float qkb_val(uint32_t code) { float f[4]; e4m3x4_to_f(code, f); return f[0]; }
DEVI void qkb_parts(float b, uint32_t& code, float& used) {
  const uint32_t hi = qkb_code(b);
  const float fh = qkb_val(hi);
  const uint32_t lo = qkb_code(b - fh);
  used = fh + qkb_val(lo);
  code = hi | (lo << 8);
}
DEVI void softmax_qkb(float* s, float& m0, float& m1, float& l0, float& l1, float& al0, float& al1, uint32_t* bf,
                      float& bu0, float& bu1, bool ragged, int kbase, int seq, int t, uint32_t vraw, uint32_t vtd, int h,
                      int w, int lane, uint32_t empty_bar, bool rel, int* dbgc = nullptr) {
  if (ragged) {
#pragma unroll
    for (int jb = 0; jb < 16; jb++) {
      const int k0 = kbase + 8 * jb + 2 * t;
      if (k0 >= seq) { s[4 * jb] = -INFINITY; s[4 * jb + 2] = -INFINITY; }
      if (k0 + 1 >= seq) { s[4 * jb + 1] = -INFINITY; s[4 * jb + 3] = -INFINITY; }
    }
  }
  // row max over S' and the speculative exps 2^S' are independent (one basic block: ptxas interleaves them)
  float xa[4], xb[4];
#pragma unroll
  for (int q = 0; q < 4; q++) { xa[q] = fmaxf(s[16 * q], s[16 * q + 1]); xb[q] = fmaxf(s[16 * q + 2], s[16 * q + 3]); }
#pragma unroll
  for (int jb = 1; jb < 4; jb++) {
#pragma unroll
    for (int q = 0; q < 4; q++) {
      xa[q] = fmaxf(xa[q], fmaxf(s[16 * q + 4 * jb], s[16 * q + 4 * jb + 1]));
      xb[q] = fmaxf(xb[q], fmaxf(s[16 * q + 4 * jb + 2], s[16 * q + 4 * jb + 3]));
    }
  }
  float x0 = fmaxf(fmaxf(xa[0], xa[1]), fmaxf(xa[2], xa[3]));
  float x1 = fmaxf(fmaxf(xb[0], xb[1]), fmaxf(xb[2], xb[3]));
#pragma unroll
  for (int jb = 0; jb < 16; jb++) {
    s[4 * jb] = ex2(s[4 * jb]); s[4 * jb + 1] = ex2(s[4 * jb + 1]);
    s[4 * jb + 2] = ex2(s[4 * jb + 2]); s[4 * jb + 3] = ex2(s[4 * jb + 3]);
  }
  transpose_v_wg(vraw, vtd, h, w, lane);
  __syncwarp();
  if (lane == 0 && rel) mbar_arrive(empty_bar);
  x0 = warp_quad_max(x0); x1 = warp_quad_max(x1);
  // first tile of the piece (no reference yet: bias 0, S' = c s) or P > 2^8.75 somewhere in this warp: rescale P by
  // 2^-d so the row max lands at 8 - QKB_HEAD, move the bias (d may be negative on a first tile)
  const bool first = m0 == -INFINITY;   // warp-uniform: every row starts and is reset together
#if defined(QKBV) && QKBV == 1
  const bool moved = first;   // ablation (timing only): no overflow vote / fix-up after the first tile
#else
  const bool moved = first || __any_sync(FULLMASK, x0 > 8.75f || x1 > 8.75f);
#endif
  float d0 = 0.f, d1 = 0.f;
  if (moved) {
#ifdef QKBDBG
    if (lane == 0 && dbgc) atomicAdd(dbgc + (first ? 1 : 2), 1);
#endif
    d0 = x0 == -INFINITY ? 0.f : x0 - (8.f - QKB_HEAD);
    d1 = x1 == -INFINITY ? 0.f : x1 - (8.f - QKB_HEAD);
    if (!first) { d0 = fmaxf(d0, 0.f); d1 = fmaxf(d1, 0.f); }
    const float f0 = ex2(-d0), f1 = ex2(-d1);
#pragma unroll
    for (int jb = 0; jb < 16; jb++) {
      s[4 * jb] *= f0; s[4 * jb + 1] *= f0; s[4 * jb + 2] *= f1; s[4 * jb + 3] *= f1;
    }
  }
#ifdef QKBDBG
  if (lane == 0 && dbgc) atomicAdd(dbgc, 1);
#endif
  // reference of this tile and alpha (exact bias values)
  const float n0 = 8.f - bu0 + d0, n1 = 8.f - bu1 + d1;
  al0 = ex2(m0 - n0); al1 = ex2(m1 - n1);
  m0 = n0; m1 = n1;
  if (moved) {   // next tile's bias: b = 8 - m (e4m3 parts; the exact used sum is what the next reference sees)
    uint32_t c0, c1;
    qkb_parts(8.f - n0, c0, bu0);
    qkb_parts(8.f - n1, c1, bu1);
    bf[0] = t == 0 ? c0 : 0u;
    bf[1] = t == 0 ? c1 : 0u;
  }
#if !NOSUM
  float ra = 0.f, rb = 0.f;
#pragma unroll
  for (int jb = 0; jb < 16; jb++) { ra += s[4 * jb] + s[4 * jb + 1]; rb += s[4 * jb + 2] + s[4 * jb + 3]; }
  l0 = fmaf(l0, al0, ra);
  l1 = fmaf(l1, al1, rb);
#endif
}
#endif

#if IEXP16
// ---- R-IEXP16 (C43, focus review): MUFU-free linear e4m3-direct exponential. S (f32 QK accumulator) -> f16x2 pairs;
// code = max(round(8 (s c - u + 8) + 56 - 0.5), 0) from ONE f16x2 FMA (the magic 1536 puts the integer code in the
// low byte of the f16: [1024, 2048) has ulp 1) + a clamp at 1536 (code 0) + byte PRMTs into the RS A fragment.
// value(code) = 2^(e - 7) (1 + m / 8): a piecewise-linear 2^x, every P within one e4m3 step of FA3's RN value. No row
// sums (C42). Needs the user's OK on the P approximation (default off).
DEVI uint32_t f2h2p(float lo, float hi) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
DEVI void softmax_iexp(const float* s, uint32_t* hs, float c, float& m0, float& m1, float& al0, float& al1,
                       bool ragged, int kbase, int seq, int t) {
#pragma unroll
  for (int jb = 0; jb < 16; jb++) { hs[2 * jb] = f2h2p(s[4 * jb], s[4 * jb + 1]); hs[2 * jb + 1] = f2h2p(s[4 * jb + 2], s[4 * jb + 3]); }
  if (ragged) {
#pragma unroll
    for (int jb = 0; jb < 16; jb++) {
      const int k0 = kbase + 8 * jb + 2 * t;
      const uint32_t keep = (k0 >= seq ? 0u : 0xffffu) | (k0 + 1 >= seq ? 0u : 0xffff0000u);
      const uint32_t ninf = 0xfc00fc00u & ~keep;
      hs[2 * jb] = (hs[2 * jb] & keep) | ninf;
      hs[2 * jb + 1] = (hs[2 * jb + 1] & keep) | ninf;
    }
  }
  uint32_t xa[4], xb[4];
#pragma unroll
  for (int q = 0; q < 4; q++) { xa[q] = hs[2 * q]; xb[q] = hs[2 * q + 1]; }
#pragma unroll
  for (int jb = 4; jb < 16; jb += 4) {
#pragma unroll
    for (int q = 0; q < 4; q++) { xa[q] = h2max(xa[q], hs[2 * (jb + q)]); xb[q] = h2max(xb[q], hs[2 * (jb + q) + 1]); }
  }
  float x0 = h2maxf(h2max(h2max(xa[0], xa[1]), h2max(xa[2], xa[3])));
  float x1 = h2maxf(h2max(h2max(xb[0], xb[1]), h2max(xb[2], xb[3])));
  x0 = warp_quad_max(x0) * c;
  x1 = warp_quad_max(x1) * c;
  const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
  const float u0 = (n0 == -INFINITY) ? 0.f : n0, u1 = (n1 == -INFINITY) ? 0.f : n1;
  al0 = ex2(m0 - u0); al1 = ex2(m1 - u1);
  m0 = n0; m1 = n1;
  const uint32_t c8 = f2h2(8.f * c), lo = 0x66006600u;
  const uint32_t b0 = f2h2(8.f * (8.f - u0) + 56.f + 1536.f - 0.5f), b1 = f2h2(8.f * (8.f - u1) + 56.f + 1536.f - 0.5f);
#pragma unroll
  for (int jb = 0; jb < 16; jb++) {
#ifdef IEXPNF
    // TIMING BOUND ONLY (wrong results): the code straight from the converted accumulator (what R-QKBIAS could save)
    hs[2 * jb] = h2max(hs[2 * jb], lo);
    hs[2 * jb + 1] = h2max(hs[2 * jb + 1], lo);
#else
    hs[2 * jb] = h2max(h2fma(hs[2 * jb], c8, b0), lo);
    hs[2 * jb + 1] = h2max(h2fma(hs[2 * jb + 1], c8, b1), lo);
#endif
  }
}
DEVI void pack_p_iexp(const uint32_t* hs, uint32_t* pa) {
#pragma unroll
  for (int kb = 0; kb < 4; kb++) {
    const uint32_t* x = hs + 8 * kb;   // low bytes of (x[0], x[2]) = codes of s[16kb + {0, 1, 4, 5}], etc. (pack_p order)
    pa[4 * kb + 0] = prmt(x[0], x[2], 0x6420u);
    pa[4 * kb + 1] = prmt(x[1], x[3], 0x6420u);
    pa[4 * kb + 2] = prmt(x[4], x[6], 0x6420u);
    pa[4 * kb + 3] = prmt(x[5], x[7], 0x6420u);
  }
}
#endif

// end of a verify warpgroup: one fence for all its red.adds, then every ticket at once (one thread per piece /
// new-token unit), then the deferred finishes (a divergent finish inside the wgmma loop serializes it, C7520)
COLD void verify_tail(const Args& a, uint8_t* smem, const int* seg_start, int h, int tid, int seg0, int seg_last,
                      int lo, int hi, float vsc, const GatePre& gpre, bool first_range = true) {
  volatile uint32_t* fin = (volatile uint32_t*)(smem + OFF_FIN) + 32 * h;  // bit k: finish segment seg0 + k
  volatile uint32_t* finn = (volatile uint32_t*)(smem + OFF_BAR + 384) + 2 * h;  // bit k: new-token unit k
#if TBATCH || VBULK
  for (int k = tid; k < 32; k += 128) fin[k] = 0u;
#endif
#if !NEWEARLY
  if (tid < 2 && first_range) finn[tid] = 0u;
#endif
  const int nmine = seg_last - seg0 + 1;
  if (TPF) {
    // gate rows of every segment this warpgroup may finish -> L2 while the fence and tickets resolve
    const int nnew0 = (a.nseg - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
    for (int k = tid / R; k < nmine + max(nnew0, 0); k += 128 / R) {
      const int sg = k < nmine ? seg0 + k : blockIdx.x + (k - nmine) * gridDim.x;
      const int rr = tid % R, kvh = (sg % HP) * 2 + h;
      asm volatile("prefetch.global.L2 [%0];" :: "l"(a.qkv + (size_t)((sg / HP) * LVQ + JQ(rr / 8)) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + rr % 8) * 64));
    }
  }
#if VBULK
  if (tid == 0) {
    bulk_wait0();                                         // this warpgroup's bulk reduce-adds are complete ...
    asm volatile("fence.proxy.async.global;\n" ::: "memory");  // ... and ordered with the generic-proxy ticket
  }
#endif
  __threadfence();
  named_sync(1 + h, 128);
  const int kfirst = (TBATCH || VBULK) ? 0 : nmine;   // per-piece tickets were already taken in the loop
  const int nnew = (NEWEARLY || !first_range) ? 0 : (a.nseg - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int k = kfirst + tid; k < nmine + max(nnew, 0); k += 128) {
    int sg, cntv;
    if (k < nmine) {
      sg = seg0 + k;
      cntv = min(hi, seg_start[sg + 1]) - max(lo, seg_start[sg]);
    } else {
      sg = blockIdx.x + (k - nmine) * gridDim.x;
      cntv = 1;
    }
    const int tot = seg_start[sg + 1] - seg_start[sg] + 1;
    const int old = atom_add_acqrel(a.cnt + sg * 2 + h, cntv);
    if (old + cntv == tot) {
      if (k < nmine) atomicOr((uint32_t*)&fin[k >> 5], 1u << (k & 31));
      else atomicOr((uint32_t*)&finn[(k - nmine) >> 5], 1u << ((k - nmine) & 31));
    }
  }
  named_sync(1 + h, 128);
  __threadfence();
  STAMP(a, 1 + h, 12);
  for (int wi = 0; wi * 32 < nmine && wi < 32; wi++) {
    uint32_t bits = fin[wi];
    while (bits) {
      const int bpos = __ffs(bits) - 1;
      bits &= bits - 1;
      STAMP(a, 1 + h, 3);
      if (DBGC != 5) finish(a, smem, seg0 + 32 * wi + bpos, h, tid, vsc, gpre);
      STAMP(a, 1 + h, 4);
    }
  }
  for (int wi = 0; wi < 2 && first_range; wi++) {   // new-token units: ticketed once (first range)
    uint32_t bits = finn[wi];
    while (bits) {
      const int bpos = __ffs(bits) - 1;
      bits &= bits - 1;
      if (DBGC != 5) finish(a, smem, blockIdx.x + (32 * wi + bpos) * gridDim.x, h, tid, vsc, gpre);
    }
  }
}

template <int N> struct HCt { static constexpr int v = N; };
DEVI int hval(int x) { return x; }
template <int N> DEVI constexpr int hval(HCt<N>) { return N; }
template <int HC>
DEVI void consumer_verify(const Args& a, uint8_t* smem, const int* seg_start, int seg0, int t0, int n, int h_rt, int lo_tile,
                          int ibase = 0, bool first_range = true) {
  const int h = HC >= 0 ? HC : h_rt;
  const int tid = threadIdx.x - 128 * (1 + h), w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
#if L2POL & 2
  const uint64_t apol = pol_evict_last();    // the segment accumulators stay L2-resident until their finish
#endif
  const float ksc = *a.ksc, vsc = *a.vsc;
#if QKB_ON
  const float c = 1.f;   // c is folded into Q (load_q_verify)
#else
  const float c = a.qk_scale * ksc;
#endif
#if NEWEARLY && !VTAIL
  if (first_range) {
    // tickets of this CTA's new-token units now (their red.adds were issued at entry): taken early they are almost
    // never the segment's last arrival, so no warpgroup ends up with two finishes in a row
    volatile uint32_t* finn = (volatile uint32_t*)(smem + OFF_BAR + 384) + 2 * h;
    if (tid < 2) finn[tid] = 0u;
#if !SKEL && DBGC == 0
    __threadfence();
    named_sync(1 + h, 128);
    const int nnew = (a.nseg - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
    for (int k = tid; k < nnew; k += 128) {
      const int sg = blockIdx.x + k * gridDim.x;
      const int tot = seg_start[sg + 1] - seg_start[sg] + 1;
      if (atom_add_acqrel(a.cnt + sg * 2 + h, 1) + 1 == tot) atomicOr((uint32_t*)&finn[k >> 5], 1u << (k & 31));
    }
#endif
    named_sync(1 + h, 128);
  }
#endif
#if PHASES
  unsigned long long ph_t = clock64(), ph_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};   // PHASES == 2: 8 labels
  int ph_last = 0;
#define PH(k) PHD(k, 0.f)
#define PHD(k, dep) do { unsigned long long _t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(_t) : "f"(dep) : "memory"); ph_acc[ph_last] += _t - ph_t; ph_t = _t; ph_last = (k); } while (0)
#else
#define PH(k) do {} while (0)
#define PHD(k, dep) do {} while (0)
#endif
  GatePre gpre;
  gpre.seg = -1;
  if (n <= 0) {
#if VTAIL
    vtail_finish(a, smem, seg_start, h, tid, vsc);
#else
    if (first_range) verify_tail(a, smem, seg_start, h, tid, 0, -1, 0, 0, vsc, gpre);
#endif
    return;
  }
  TileIt it; it.load(a, seg_start, seg0, t0);
  int seg_last = seg0;
  if (!first_range) named_sync(1 + h, 128);   // the previous range's tail has read its finish bits
  for (int k = tid; k < 32; k += 128) ((volatile uint32_t*)(smem + OFF_FIN))[32 * h + k] = 0u;
#if QKB_ON
  // ones tile (both WGs write the same bytes): row r = tid, logical chunks 0 (bytes 0, 1 = 1.0) and 1 (zeros)
  {
    uint8_t* ones = smem + OFF_ONES + tid * 128;
    *(uint4*)(ones + ((0 ^ (tid & 7)) << 4)) = make_uint4(0x3838u, 0u, 0u, 0u);
    *(uint4*)(ones + ((1 ^ (tid & 7)) << 4)) = make_uint4(0u, 0u, 0u, 0u);
  }
  fence_async_smem();
#endif
  named_sync(1 + h, 128);
  // Q of the first two pieces (segment boundary inside the range) is loaded during the ring fill: a piece transition
  // then costs no dependent DRAM load (two 8 KB SW128 buffers, head h in bytes 64h..64h+63 of each row)
  load_q_verify(a, smem, it, h, tid, 0);
  if (n > it.ntl - it.t) {
    TileIt it2; it2.load(a, seg_start, it.seg + 1, 0);
    load_q_verify(a, smem, it2, h, tid, 1);
  }
#if DBGP == 3
  // ablation: consume the rings without any math
  for (int gi = 0; gi < n; gi++) {
    mbar_wait(bar_addr(smem, B_KFULL(gi % STAGES)), (gi / STAGES) & 1);
    __syncwarp();
    if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(gi % STAGES)));
    mbar_wait(bar_addr(smem, B_VFULL(gi % NVT)), (gi / NVT) & 1);
    __syncwarp();
    if (lane == 0) mbar_arrive(bar_addr(smem, B_VTEMPTY(gi % NVT)));
  }
  return;
#endif

#if PINGPONG
  if (h == 1) asm volatile("bar.arrive 5, 256;\n" ::: "memory");   // WG0 issues first
#define TURN_WAIT() asm volatile("bar.sync %0, 256;\n" :: "r"(5 + h) : "memory")
#define TURN_PASS() asm volatile("bar.arrive %0, 256;\n" :: "r"(6 - h) : "memory")
#else
#define TURN_WAIT() do {} while (0)
#define TURN_PASS() do {} while (0)
#endif
  int i = ibase, pk = 0;   // i = the CTA's tile counter: ring stage / phase / V^T slot continue across ranges
  const int iend = ibase + n;
  while (i < iend) {
    const int npiece = min(it.ntl - it.t, iend - i);
    const uint32_t qa = smem_u32(smem + OFF_Q + (pk & 1) * 8192) + 64 * h;
#ifdef WATCHDOG
    if (npiece <= 0) { printf("BAD PIECE block %d tid %d seg %d t %d ntl %d i %d n %d\n", blockIdx.x, threadIdx.x, it.seg, it.t, it.ntl, i, n); __trap(); }
#endif
    const int seg = it.seg, ntl = it.ntl, seq = it.seq;
    if (pk >= 2) load_q_verify(a, smem, it, h, tid, pk & 1);
    pk++;
#if GPRE
    GateRaw graw;
    const bool lastp = i + npiece == iend;
    if (lastp) gate_raw_issue(a, seg, h, tid, graw);
#endif
    if (tid < R) {
      const int kvh = it.hp * 2 + h;
      asm volatile("prefetch.global.L2 [%0];" :: "l"(a.qkv + (size_t)(it.b * LVQ + JQ(tid / 8)) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + tid % 8) * 64));
    }
    fence_async_smem();
    named_sync(1 + h, 128);
    if (i == 0) STAMP(a, 1 + h, 15);
#if F16S || F16PV == 1
    uint32_t s[32];
#define QK_MMA wgmma_m64n128k32_ss_h
#define FENCE_S(x) fence_uregs32(x)
#define SOFTMAX softmax_tile_h
#define PACKP pack_p_h
#define SDEP0 __uint_as_float(s[0] | s[31])
#else
    float s[64];
#define QK_MMA wgmma_m64n128k32_ss
#define FENCE_S(x) fence_regs64(x)
#define SOFTMAX softmax_tile
#define PACKP pack_p
#define SDEP0 (s[0] + s[63])
#endif
#if ONESUM
#define NO 36
#define PV_MMA wgmma_m64n72k32_rs
#define FENCE_O(x) fence_regs36(x)
#else
#define NO 32
#define PV_MMA wgmma_m64n64k32_rs
#define FENCE_O(x) fence_regs32(x)
#endif
#if F16PV
    uint32_t p16[32];
    float o[32];
#define OT_UNUSED
#else
    float o[NO], ot[NO];
#endif
    uint32_t pa[16];
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f, al0 = 1.f, al1 = 1.f, ap0 = 1.f, ap1 = 1.f;
#if QKB_ON
    uint32_t bf[4] = {0u, 0u, 0u, 0u};   // exp bias A fragment (bytes k = 0, 1 of rows g / g+8 on t == 0 lanes)
    float bu0 = 0.f, bu1 = 0.f;          // its exact values
    const uint32_t ones = smem_u32(smem + OFF_ONES);
#endif
#if F16PV == 2
    // ---- FA3 bf16-style path with fp8 QK: S f32 (QK accumulator), f32 softmax, P converted to f16x2 into its own
    // registers, PV RS m64n64k16 f16 against V f16 (MN-major), O accumulated exactly in fp32
#pragma unroll
    for (int k = 0; k < 32; k++) o[k] = 0.f;
#define CVT_P16()                                                                                                     \
    _Pragma("unroll") for (int e = 0; e < 32; e++) {                                                                 \
      __half2 v_ = __floats2half2_rn(s[2 * e], s[2 * e + 1]); p16[e] = *(uint32_t*)&v_;                              \
    }
    {
      const int s0 = i % STAGES;
      mbar_wait(bar_addr(smem, B_KFULL(s0)), (i / STAGES) & 1);
      const uint32_t ka = smem_u32(smem + OFF_RAW + s0 * RAW_BYTES) + 64 * h;
      wg_fence();
      wgmma_m64n128k32_ss(s, desc_sw128(qa), desc_sw128(ka), 0);
      wgmma_m64n128k32_ss(s, desc_sw128(qa + 32), desc_sw128(ka + 32), 1);
      wg_commit(); wg_wait<0>(); fence_regs64(s);
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(s0)));
      if (!SKEL) softmax_tile(s, c, m0, m1, l0, l1, al0, al1, (it.t + 1) * BN > seq, it.t * BN, seq, t);
      CVT_P16();
      it.next(a, seg_start);
    }
    for (int k = 1; k < npiece; k++) {
      const int gi = i + k;
      const int sk = gi % STAGES, vp = (gi - 1) % NVT;
      mbar_wait(bar_addr(smem, B_KFULL(sk)), (gi / STAGES) & 1);
      mbar_wait(bar_addr(smem, B_VFULL(vp)), ((gi - 1) / NVT) & 1);
      const uint32_t ka = smem_u32(smem + OFF_RAW + sk * RAW_BYTES) + 64 * h;
      wg_fence();
      wgmma_m64n128k32_ss(s, desc_sw128(qa), desc_sw128(ka), 0);
      wgmma_m64n128k32_ss(s, desc_sw128(qa + 32), desc_sw128(ka + 32), 1);
      wg_commit();
      const uint32_t va = smem_u32(smem + OFF_VT + vp * VT_BYTES + h * VT_HEAD);
#pragma unroll
      for (int kb = 0; kb < 8; kb++)
        wgmma_m64n64k16_rs_f16(o, p16[4 * kb], p16[4 * kb + 1], p16[4 * kb + 2], p16[4 * kb + 3],
                               desc_sw128_mn(va + kb * 2048, 0, 1024), 1);
      wg_commit();
      wg_wait<1>(); fence_regs64(s);
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(sk)));
      if (!SKEL) softmax_tile(s, c, m0, m1, l0, l1, al0, al1, (it.t + 1) * BN > seq, it.t * BN, seq, t);
      wg_wait<0>(); fence_regs32(o); fence_uregs32(p16);
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_addr(smem, B_VTEMPTY(vp)));
      if (!SKEL) {
#pragma unroll
        for (int e = 0; e < 32; e += 4) { o[e] *= al0; o[e + 1] *= al0; o[e + 2] *= al1; o[e + 3] *= al1; }
      }
      CVT_P16();
      it.next(a, seg_start);
    }
    {
      const int gl = i + npiece - 1;
      const int vp = gl % NVT;
      mbar_wait(bar_addr(smem, B_VFULL(vp)), (gl / NVT) & 1);
      const uint32_t va = smem_u32(smem + OFF_VT + vp * VT_BYTES + h * VT_HEAD);
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; kb++)
        wgmma_m64n64k16_rs_f16(o, p16[4 * kb], p16[4 * kb + 1], p16[4 * kb + 2], p16[4 * kb + 3],
                               desc_sw128_mn(va + kb * 2048, 0, 1024), 1);
      wg_commit(); wg_wait<0>(); fence_regs32(o); fence_uregs32(p16);
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_addr(smem, B_VTEMPTY(vp)));
    }
#undef CVT_P16
#elif F16PV
    // ---- FA3 standard path with fp8 QK: S f16 (QK wgmma f16 accumulator), softmax in f16x2, P f16 straight from the
    // S registers into the RS A operand (same layout), V f16 (MN-major), O accumulated exactly in fp32 (no promotion).
    // Two score buffers swap roles (loop unrolled by 2): the buffer holding P(i-1) is read in place by PV(i-1) while
    // QK(i) writes the other (a plain P = S copy lets ptxas coalesce them -> every wgmma serialized, C7511)
#pragma unroll
    for (int k = 0; k < 32; k++) o[k] = 0.f;
    uint32_t sB[32];
#define F16_STEP(SC, SP, GI)                                                                                          \
    {                                                                                                                 \
      const int gi_ = (GI);                                                                                           \
      const int sk_ = gi_ % STAGES, vp_ = (gi_ - 1) % NVT;                                                            \
      mbar_wait(bar_addr(smem, B_KFULL(sk_)), (gi_ / STAGES) & 1);                                                    \
      mbar_wait(bar_addr(smem, B_VFULL(vp_)), ((gi_ - 1) / NVT) & 1);                                                 \
      const uint32_t ka_ = smem_u32(smem + OFF_RAW + sk_ * RAW_BYTES) + 64 * h;                                       \
      wg_fence();                                                                                                     \
      wgmma_m64n128k32_ss_h(SC, desc_sw128(qa), desc_sw128(ka_), 0);                                                  \
      wgmma_m64n128k32_ss_h(SC, desc_sw128(qa + 32), desc_sw128(ka_ + 32), 1);                                        \
      wg_commit();                                                                                                    \
      const uint32_t va_ = smem_u32(smem + OFF_VT + vp_ * VT_BYTES + h * VT_HEAD);                                    \
      _Pragma("unroll") for (int kb = 0; kb < 8; kb++)                                                               \
        wgmma_m64n64k16_rs_f16(o, SP[4 * kb], SP[4 * kb + 1], SP[4 * kb + 2], SP[4 * kb + 3],                       \
                               desc_sw128_mn(va_ + kb * 2048, 0, 1024), 1);                                           \
      wg_commit();                                                                                                    \
      wg_wait<1>(); fence_uregs32(SC);                                                                                \
      __syncwarp();                                                                                                   \
      if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(sk_)));                                                       \
      if (!SKEL) softmax_tile_h(SC, c, m0, m1, l0, l1, al0, al1, (it.t + 1) * BN > seq, it.t * BN, seq, t);           \
      wg_wait<0>(); fence_regs32(o); fence_uregs32(SP);                                                               \
      __syncwarp();                                                                                                   \
      if (lane == 0) mbar_arrive(bar_addr(smem, B_VTEMPTY(vp_)));                                                     \
      if (!SKEL) {                                                                                                    \
        _Pragma("unroll") for (int e = 0; e < 32; e += 4) {                                                          \
          o[e] *= al0; o[e + 1] *= al0; o[e + 2] *= al1; o[e + 3] *= al1;                                             \
        }                                                                                                             \
      }                                                                                                               \
      it.next(a, seg_start);                                                                                          \
    }
#define F16_DRAIN(SP)                                                                                                 \
    {                                                                                                                 \
      const int gl_ = i + npiece - 1;                                                                                 \
      const int vp_ = gl_ % NVT;                                                                                      \
      mbar_wait(bar_addr(smem, B_VFULL(vp_)), (gl_ / NVT) & 1);                                                       \
      const uint32_t va_ = smem_u32(smem + OFF_VT + vp_ * VT_BYTES + h * VT_HEAD);                                    \
      wg_fence();                                                                                                     \
      _Pragma("unroll") for (int kb = 0; kb < 8; kb++)                                                               \
        wgmma_m64n64k16_rs_f16(o, SP[4 * kb], SP[4 * kb + 1], SP[4 * kb + 2], SP[4 * kb + 3],                       \
                               desc_sw128_mn(va_ + kb * 2048, 0, 1024), 1);                                           \
      wg_commit(); wg_wait<0>(); fence_regs32(o); fence_uregs32(SP);                                                  \
      __syncwarp();                                                                                                   \
      if (lane == 0) mbar_arrive(bar_addr(smem, B_VTEMPTY(vp_)));                                                     \
    }
    {
      const int s0 = i % STAGES;
      mbar_wait(bar_addr(smem, B_KFULL(s0)), (i / STAGES) & 1);
      if (i == 0) STAMP(a, 1 + h, 11);
      const uint32_t ka = smem_u32(smem + OFF_RAW + s0 * RAW_BYTES) + 64 * h;
      wg_fence();
      wgmma_m64n128k32_ss_h(s, desc_sw128(qa), desc_sw128(ka), 0);
      wgmma_m64n128k32_ss_h(s, desc_sw128(qa + 32), desc_sw128(ka + 32), 1);
      wg_commit(); wg_wait<0>(); fence_uregs32(s);
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(s0)));
      if (!SKEL) softmax_tile_h(s, c, m0, m1, l0, l1, al0, al1, (it.t + 1) * BN > seq, it.t * BN, seq, t);
      it.next(a, seg_start);
    }
    int kk = 1;
    for (; kk + 1 < npiece; kk += 2) {
      F16_STEP(sB, s, i + kk);
      F16_STEP(s, sB, i + kk + 1);
    }
    if (kk < npiece) {
      F16_STEP(sB, s, i + kk);
      F16_DRAIN(sB);
    } else {
      F16_DRAIN(s);
    }
#undef F16_STEP
#undef F16_DRAIN
#else
#pragma unroll
    for (int k = 0; k < NO; k++) o[k] = 0.f;
#if WARM
    // cold-code warm-up (C48): before the CTA's first tile lands, run the first-tile block and one loop iteration DRY
    // (no barrier waits / arrives / iterator steps; results discarded) so their instruction lines are fetched from DRAM
    // while the consumer would idle anyway
#pragma unroll 1
    for (int wph = (i == 0 ? 0 : 1); wph < 2; wph++) {
    const bool dry = wph == 0;
#endif
#if DINC
    // descriptors: Q fixed for the piece; K / V^T = the stage-0 / slot-0 descriptor + the stage offset in 16 B units
    // (smem < 256 KB: the 14-bit start-address field never carries into the LBO field)
    const uint64_t dq0 = desc_sw128(qa), dq1 = desc_sw128(qa + 32);
    const uint64_t dk0 = desc_sw128(smem_u32(smem + OFF_RAW) + 64 * h);
    const uint64_t dv0 = desc_sw128(smem_u32(smem + OFF_VT + h * VT_HEAD));
#endif
    // first tile of the piece
    {
#if DINC
      const int s0 = (int)((uint32_t)i % STAGES);
      if (NDRY) mbar_wait(bar_addr(smem, B_KFULL(s0)), ((uint32_t)i / STAGES) & 1);
#else
      const int s0 = i % STAGES;
      if (NDRY) mbar_wait(bar_addr(smem, B_KFULL(s0)), (i / STAGES) & 1);
#endif
      if (i == 0 && NDRY) STAMP(a, 1 + h, 11);
      if (SPLITK > 1 && i == ibase && !first_range) STAMP(a, 1 + h, 1);
      const uint32_t ka = smem_u32(smem + OFF_RAW + s0 * RAW_BYTES) + 64 * h;
      TURN_WAIT();
      wg_fence();
#if DINC
      {
        const uint64_t dk = dk0 + (uint64_t)(s0 * (RAW_BYTES >> 4));
        QK_MMA(s, dq0, dk, 0);
        QK_MMA(s, dq1, dk + 2, 1);
      }
#else
      QK_MMA(s, desc_sw128(qa), desc_sw128(ka), 0);
      QK_MMA(s, desc_sw128(qa + 32), desc_sw128(ka + 32), 1);
#endif
#if QKB_ON
      wgmma_m64n128k32_rs(s, bf, desc_sw128(ones), 1);
#endif
      wg_commit();
      TURN_PASS();
#if VTCONS && !VTPOS
      transpose_v_wg(ka - 64 * h + 16384, smem_u32(smem + OFF_VT + (i % NVT) * VT_BYTES + h * VT_HEAD), h, w, lane);
#if VTCONS == 1
      fence_async_smem();
      mbar_arrive(bar_addr(smem, B_VTRDY(i % NVT, h)));   // every thread (no divergent path near in-flight wgmma)
#endif
#endif
      wg_wait<0>(); FENCE_S(s);
#if !(VTCONS && VTPOS)
      __syncwarp();
      if (lane == 0 && NDRY) mbar_arrive(bar_addr(smem, B_EMPTY(s0)));
#endif
#if IEXP16
      {
        uint32_t hs[32];
        softmax_iexp(s, hs, c, m0, m1, al0, al1, (it.t + 1) * BN > seq, it.t * BN, seq, t);
        ap0 = al0; ap1 = al1;
        pack_p_iexp(hs, pa);
      }
#if VTCONS && VTPOS
      // R-VTPOS: this WG's V^T(i) after its exps (fills MUFU-phase issue slots, off the S chain); stage released after
      transpose_v_wg(ka - 64 * h + 16384, smem_u32(smem + OFF_VT + (i % NVT) * VT_BYTES + h * VT_HEAD), h, w, lane);
      __syncwarp();
      if (lane == 0 && NDRY) mbar_arrive(bar_addr(smem, B_EMPTY(s0)));
#endif
#else
#if QKB_ON && !defined(QKBX)
      softmax_qkb(s, m0, m1, l0, l1, al0, al1, bf, bu0, bu1, (it.t + 1) * BN > seq, it.t * BN, seq, t,
                  ka - 64 * h + 16384, smem_u32(smem + OFF_VT + (i % NVT) * VT_BYTES + h * VT_HEAD), h, w, lane,
                  bar_addr(smem, B_EMPTY(s0)), NDRY
#ifdef QKBDBG
                  , a.dbg
#endif
                  );
      ap0 = al0; ap1 = al1;
#else
#if SKEL
      ap0 = ap1 = 1.f;
#else
      SOFTMAX(s, c, m0, m1, l0, l1, al0, al1, (it.t + 1) * BN > seq, it.t * BN, seq, t);
      ap0 = al0; ap1 = al1;
#endif
#if VTCONS && VTPOS
      // R-VTPOS: this WG's V^T(i) after its exps (fills MUFU-phase issue slots, off the S chain); stage released after
      transpose_v_wg(ka - 64 * h + 16384, smem_u32(smem + OFF_VT + (i % NVT) * VT_BYTES + h * VT_HEAD), h, w, lane);
      __syncwarp();
      if (lane == 0 && NDRY) mbar_arrive(bar_addr(smem, B_EMPTY(s0)));
#endif
#endif
      PACKP(s, pa);
#endif
#if VTCONS == 2
      // consumer-side V^T (focus review CTRANS): every warp's part of V^T(i) visible to the whole WG's next PV
      fence_async_smem();
      named_sync(1 + h, 128);
#endif
      if (NDRY) it.next(a, seg_start);
    }
#if HCONST == 2 && !WARM
    // hot tile loop instantiated per kv head: h is a compile-time constant inside (uniform smem addresses /
    // descriptors, no R2UR); everything outside the loop stays one copy (cold-code size)
    const int qbuf_ = (pk - 1) & 1;   // this piece's Q buffer (pk was advanced after qa)
    auto tile_loop = [&](auto hcv) {
    const int h = hval(hcv);
    const uint32_t qa = smem_u32(smem + OFF_Q + qbuf_ * 8192) + 64 * h;
#if DINC
    const uint64_t dq0 = desc_sw128(qa), dq1 = desc_sw128(qa + 32);
    const uint64_t dk0 = desc_sw128(smem_u32(smem + OFF_RAW) + 64 * h);
    const uint64_t dv0 = desc_sw128(smem_u32(smem + OFF_VT + h * VT_HEAD));
#endif
#endif
    for (int k = 1; k < (NDRY ? npiece : 2); k++) {
      const int gi = i + k;
#if DINC
      const int sk = (int)((uint32_t)gi % STAGES), vp = (int)((uint32_t)(gi - 1) % NVT);
      PH(0);
      if (NDRY) mbar_wait(bar_addr(smem, B_KFULL(sk)), ((uint32_t)gi / STAGES) & 1);
#else
      const int sk = gi % STAGES, vp = (gi - 1) % NVT;
      PH(0);
      if (NDRY) mbar_wait(bar_addr(smem, B_KFULL(sk)), (gi / STAGES) & 1);
#endif
      if (gi < 16 && NDRY) TSTAMP(a, 1 + h, gi);
      PH(1);
      const uint32_t ka = smem_u32(smem + OFF_RAW + sk * RAW_BYTES) + 64 * h;
#if !VTCONS
      if (NDRY) mbar_wait(bar_addr(smem, B_VFULL(vp)), ((gi - 1) / NVT) & 1);
#elif VTCONS == 1
      mbar_wait(bar_addr(smem, B_VTRDY(vp, h)), ((gi - 1) / NVT) & 1);   // all 4 warps wrote V^T(gi-1)
#endif
      TURN_WAIT();
      wg_fence();
#if DINC
      const uint64_t dk = dk0 + (uint64_t)(sk * (RAW_BYTES >> 4));
      QK_MMA(s, dq0, dk, 0);
      QK_MMA(s, dq1, dk + 2, 1);
#else
      QK_MMA(s, desc_sw128(qa), desc_sw128(ka), 0);
      QK_MMA(s, desc_sw128(qa + 32), desc_sw128(ka + 32), 1);
#endif
#if QKB_ON
      wgmma_m64n128k32_rs(s, bf, desc_sw128(ones), 1);
#endif
      wg_commit();
      PH(2);
#if DINC
      const uint64_t dv = dv0 + (uint64_t)(vp * (VT_BYTES >> 4));
#pragma unroll
      for (int kb = 0; kb < 4; kb++) PV_MMA(ot, pa + 4 * kb, dv + 2 * kb, kb > 0);
#else
      const uint32_t va = smem_u32(smem + OFF_VT + vp * VT_BYTES + h * VT_HEAD);
#pragma unroll
      for (int kb = 0; kb < 4; kb++) PV_MMA(ot, pa + 4 * kb, desc_sw128(va + 32 * kb), kb > 0);
#endif
      wg_commit();
      TURN_PASS();
#if VTCONS && !VTPOS
      // V(gi) -> V^T(gi) under the QK(gi) / PV(gi-1) MMAs (slot gi % NVT: its last reader PV(gi-2) retired)
      transpose_v_wg(ka - 64 * h + 16384, smem_u32(smem + OFF_VT + (gi % NVT) * VT_BYTES + h * VT_HEAD), h, w, lane);
#if VTCONS == 1
      fence_async_smem();
      mbar_arrive(bar_addr(smem, B_VTRDY(gi % NVT, h)));
#endif
#endif
      wg_wait<1>(); FENCE_S(s);
      PHD(3, SDEP0);
#if !(VTCONS && VTPOS)
      __syncwarp();
      if (lane == 0 && NDRY) mbar_arrive(bar_addr(smem, B_EMPTY(sk)));
#endif
#if DBGX == 6
      wg_wait<0>(); FENCE_O(ot); fence_uregs16(pa);   // ablation: no softmax / PV overlap
#endif
#if QKB_ON && !defined(QKBX)
      softmax_qkb(s, m0, m1, l0, l1, al0, al1, bf, bu0, bu1, (it.t + 1) * BN > seq, it.t * BN, seq, t,
                  ka - 64 * h + 16384, smem_u32(smem + OFF_VT + (gi % NVT) * VT_BYTES + h * VT_HEAD), h, w, lane,
                  bar_addr(smem, B_EMPTY(sk)), NDRY
#ifdef QKBDBG
                  , a.dbg
#endif
                  );
#else
#if IEXP16
      uint32_t hs[32];
      softmax_iexp(s, hs, c, m0, m1, al0, al1, (it.t + 1) * BN > seq, it.t * BN, seq, t);
#elif !SKEL
      SOFTMAX(s, c, m0, m1, l0, l1, al0, al1, (it.t + 1) * BN > seq, it.t * BN, seq, t);
#endif
#if VTCONS && VTPOS
      // R-VTPOS: V(gi) -> V^T(gi) after the exps (PV(gi-1) still in flight on the other slot); stage released after
      transpose_v_wg(ka - 64 * h + 16384, smem_u32(smem + OFF_VT + (gi % NVT) * VT_BYTES + h * VT_HEAD), h, w, lane);
      __syncwarp();
      if (lane == 0 && NDRY) mbar_arrive(bar_addr(smem, B_EMPTY(sk)));
#endif
#endif
      PHD(4, l0 + l1 + SDEP0);
#if DBGX != 6
      wg_wait<0>(); FENCE_O(ot); fence_uregs16(pa);
#endif
      PHD(5, ot[0] + ot[31]);
#if !VTCONS
      __syncwarp();
      if (lane == 0 && NDRY) mbar_arrive(bar_addr(smem, B_VTEMPTY(vp)));
#endif
#pragma unroll
      for (int e = 0; e < NO; e += 4) {
        o[e] = fmaf(o[e], ap0, ot[e]); o[e + 1] = fmaf(o[e + 1], ap0, ot[e + 1]);
        o[e + 2] = fmaf(o[e + 2], ap1, ot[e + 2]); o[e + 3] = fmaf(o[e + 3], ap1, ot[e + 3]);
      }
#if !SKEL
      ap0 = al0; ap1 = al1;
#endif
#if IEXP16
      pack_p_iexp(hs, pa);
#else
      PACKP(s, pa);
#endif
#if PHASES == 2
      PH(7);
#endif
#if VTCONS == 2
      fence_async_smem();
      named_sync(1 + h, 128);
#endif
#if PHASES == 2
      PH(6);
#endif
      if (gi - 1 < 16 && NDRY) TSTAMP(a, 1 + h, 16 + gi - 1);   // tile gi-1 fully done (its PV promoted)
      if (NDRY) it.next(a, seg_start);
    }
#if HCONST == 2 && !WARM
    };
    if (h == 0) tile_loop(HCt<0>{}); else tile_loop(HCt<1>{});
#endif
#if WARM
    if (dry) {   // discard the warm-up pass
#pragma unroll
      for (int e = 0; e < NO; e++) o[e] = 0.f;
      m0 = m1 = -INFINITY; l0 = l1 = 0.f; al0 = al1 = ap0 = ap1 = 1.f;
#if QKB_ON
      bf[0] = bf[1] = 0u; bu0 = bu1 = 0.f;
#endif
    }
    }
#endif
    // drain: PV of the last tile
    {
      const int gl = i + npiece - 1;
      const int vp = gl % NVT;
#if !VTCONS
      mbar_wait(bar_addr(smem, B_VFULL(vp)), (gl / NVT) & 1);
#elif VTCONS == 1
      mbar_wait(bar_addr(smem, B_VTRDY(vp, h)), (gl / NVT) & 1);
#endif
      const uint32_t va = smem_u32(smem + OFF_VT + vp * VT_BYTES + h * VT_HEAD);
      TURN_WAIT();
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 4; kb++) PV_MMA(ot, pa + 4 * kb, desc_sw128(va + 32 * kb), kb > 0);
      wg_commit();
      TURN_PASS();
      wg_wait<0>(); FENCE_O(ot); fence_uregs16(pa);
#if !VTCONS
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_addr(smem, B_VTEMPTY(vp)));
#endif
#pragma unroll
      for (int e = 0; e < NO; e += 4) {
        o[e] = fmaf(o[e], ap0, ot[e]); o[e + 1] = fmaf(o[e + 1], ap0, ot[e + 1]);
        o[e + 2] = fmaf(o[e + 2], ap1, ot[e + 2]); o[e + 3] = fmaf(o[e + 3], ap1, ot[e + 3]);
      }
    }
#endif
#if GPRE
    if (lastp) gate_raw_finalize(graw, seg, gpre);
#endif
    i += npiece;
#if SKEL
    if (o[0] == 1234.5f && l0 == 77.f) a.acc_o[tid] = o[1];  // keep the math live
#else
#if DBGC == 1
    if (o[0] == 1234.5f && l0 == 77.f) a.acc_o[tid] = o[1] + m0 + m1 + l1;  // ablation: no combine
    continue;
#endif
    // publish the piece: O, l scaled to the fixed reference 2^(m - 8 - _a4_RREF)
#if ONESUM
    l0 = o[32]; l1 = o[34];   // column 64 of O = row sums of P (valid in the t == 0 lanes that flush l)
#elif NOSUM || IEXP16
    // no row sums (C42): out = rmsnorm(O / l) * gate cancels any positive per-row l up to eps; l = 1 <= the true row sum
    // (>= 2^8: the max element's P) keeps O / l at >= its normalized scale, so eps stays negligible
    l0 = 1.f; l1 = 1.f;
#else
    l0 = quad_sum(l0); l1 = quad_sum(l1);
#endif
    const float sc0 = ex2(m0 - 8.f - RREF_C), sc1 = ex2(m1 - 8.f - RREF_C);
    const int slot = seg * 2 + h;
#if VBULK
    {
      // stage the scaled partial in smem, hand it to the TMA engine (one async bulk reduce-add per array): the
      // consumer warps do not issue 2k atomics; tickets are taken at the end (verify_tail) after wait_group 0
      float* so = (float*)(smem + OFF_STG + h * 16896);
      if (tid == 0) bulk_wait_read0();          // the previous piece's bulk read of this buffer is done
      named_sync(1 + h, 128);
      const int r0 = 16 * w + g;
#pragma unroll
      for (int nb = 0; nb < 8; nb++) {
        *(float2*)(so + r0 * 64 + 8 * nb + 2 * t) = make_float2(o[4 * nb] * sc0, o[4 * nb + 1] * sc0);
        *(float2*)(so + (r0 + 8) * 64 + 8 * nb + 2 * t) = make_float2(o[4 * nb + 2] * sc1, o[4 * nb + 3] * sc1);
      }
      if (t == 0) { so[4096 + r0] = l0 * sc0; so[4096 + r0 + 8] = l1 * sc1; }
      fence_async_smem();
      named_sync(1 + h, 128);
      if (tid == 0) {
        bulk_reduce_add_f32(acc_o_of(a, slot), smem_u32(so), 16384);
        bulk_reduce_add_f32(acc_l_of(a, slot), smem_u32(so + 4096), 256);
        bulk_commit();
      }
      seg_last = seg;
      continue;
    }
#endif
#if VPLAIN || VTAIL == 1
    float* ao = part_o_of(a, blockIdx.x + seg, h);
#else
    float* ao = acc_o_of(a, slot);
#endif
    const int r0 = 16 * w + g;
    const bool odd = t & 1;
    // quad pairs (t, t^1) exchange so each thread holds 4 consecutive floats: even t -> row r0, odd t -> row r0 + 8
    float* dst = ao + (odd ? (r0 + 8) * 64 + 2 * (t - 1) : r0 * 64 + 2 * t);
#pragma unroll
    for (int nb = 0; nb < 8; nb++) {
      const float a0 = o[4 * nb] * sc0, a1 = o[4 * nb + 1] * sc0, c0 = o[4 * nb + 2] * sc1, c1 = o[4 * nb + 3] * sc1;
      const float x0 = __shfl_xor_sync(FULLMASK, odd ? a0 : c0, 1), x1 = __shfl_xor_sync(FULLMASK, odd ? a1 : c1, 1);
      if (DBGC == 6) { if (x0 == 1234.f) dst[0] = x1; continue; }
      if (DBGC == 7) { *(float4*)(dst + 8 * nb) = odd ? make_float4(x0, x1, c0, c1) : make_float4(a0, a1, x0, x1); continue; }
      if (DBGC == 8) { if (odd) { red_add_f32(dst + 8 * nb, x0); red_add_f32(dst + 8 * nb + 1, x1); red_add_f32(dst + 8 * nb + 2, c0); red_add_f32(dst + 8 * nb + 3, c1); }
                       else { red_add_f32(dst + 8 * nb, a0); red_add_f32(dst + 8 * nb + 1, a1); red_add_f32(dst + 8 * nb + 2, x0); red_add_f32(dst + 8 * nb + 3, x1); } continue; }
#if VTAIL == 1 && (L2POL & 2)
      if (odd) st_v4_pol(dst + 8 * nb, x0, x1, c0, c1, apol);
      else st_v4_pol(dst + 8 * nb, a0, a1, x0, x1, apol);
#elif VPLAIN || VTAIL == 1
      *(float4*)(dst + 8 * nb) = odd ? make_float4(x0, x1, c0, c1) : make_float4(a0, a1, x0, x1);
#elif L2POL & 2
      if (odd) { if (ROWQ(2 * w + 1)) red_add_v4_pol(dst + 8 * nb, x0, x1, c0, c1, apol); }
      else { if (ROWQ(2 * w)) red_add_v4_pol(dst + 8 * nb, a0, a1, x0, x1, apol); }
#else
      if (odd) { if (ROWQ(2 * w + 1)) red_add_v4(dst + 8 * nb, x0, x1, c0, c1); }   // padding rows: never accumulated
      else { if (ROWQ(2 * w)) red_add_v4(dst + 8 * nb, a0, a1, x0, x1); }
#endif
    }
    if (t == 0) {
#if VTAIL == 1 && (L2POL & 2)
      st_f32_pol(part_l_of(a, blockIdx.x + seg, h) + r0, l0 * sc0, apol);
      st_f32_pol(part_l_of(a, blockIdx.x + seg, h) + r0 + 8, l1 * sc1, apol);
#elif VPLAIN || VTAIL == 1
      part_l_of(a, blockIdx.x + seg, h)[r0] = l0 * sc0;
      part_l_of(a, blockIdx.x + seg, h)[r0 + 8] = l1 * sc1;
#elif L2POL & 2
      if (ROWQ(2 * w)) red_add_f32_pol(acc_l_of(a, slot) + r0, l0 * sc0, apol);
      if (ROWQ(2 * w + 1)) red_add_f32_pol(acc_l_of(a, slot) + r0 + 8, l1 * sc1, apol);
#else
      if (ROWQ(2 * w)) red_add_f32(acc_l_of(a, slot) + r0, l0 * sc0);
      if (ROWQ(2 * w + 1)) red_add_f32(acc_l_of(a, slot) + r0 + 8, l1 * sc1);
#endif
    }
    seg_last = seg;
#if TBATCH == 0 && !VBULK && !VTAIL
    if (ticket(a, smem, seg, h, tid, npiece, ntl + 1) && tid == 0) {
      volatile uint32_t* fin = (volatile uint32_t*)(smem + OFF_FIN) + 32 * h;
      fin[(seg - seg0) >> 5] |= 1u << ((seg - seg0) & 31);
    }
#endif
#endif
  }
#if PHASES
  PH(0);
  if (tid == 0 && a.dbg) {
#if PHASES == 2
    unsigned long long* d = (unsigned long long*)a.dbg + (blockIdx.x * 2 + h) * 10;
    for (int k = 0; k < 8; k++) d[k] = ph_acc[k];
    d[8] = n;
#else
    unsigned long long* d = (unsigned long long*)a.dbg + (blockIdx.x * 2 + h) * 8;
    for (int k = 0; k < 6; k++) d[k] = ph_acc[k];
    d[6] = n;
#endif
  }
#endif
#if !SKEL
  STAMP(a, 1 + h, (SPLITK > 1 && first_range) ? 14 : 2);
#if VTAIL
#if NTEND
  // new-token units of the segments whose first real tile lies in this range (exactly one owner per segment)
#pragma unroll 1
  for (int s = seg0 + (t0 > 0 ? 1 : 0); s <= seg_last; s++) newtok_partial(a, smem, s, h, tid, a.qk_scale * ksc, ksc, vsc);
  STAMP(a, 1 + h, 3);
#endif
  vtail_finish(a, smem, seg_start, h, tid, vsc);
#else
  verify_tail(a, smem, seg_start, h, tid, seg0, seg_last, lo_tile, lo_tile + n, vsc, gpre, first_range);
#endif
#endif
  STAMP(a, 1 + h, (SPLITK > 1 && first_range) ? 13 : 5);
}
#if QUAD
// ---- QUAD consumer: (head h, token half) warpgroup, 64 tokens of every tile, serial QK -> softmax -> PV per tile
// (4 warpgroups interleave on the tensor core; S 32 + P 8 + O_tile 32 + O 32 registers fit the 104-112 budget)
DEVI void softmax_tile32(float* s, float c, float& m0, float& m1, float& l0, float& l1, float& al0, float& al1,
                         bool ragged, int kbase, int seq, int t) {
  if (ragged) {
#pragma unroll
    for (int jb = 0; jb < 8; jb++) {
      const int k0 = kbase + 8 * jb + 2 * t;
      if (k0 >= seq) { s[4 * jb] = -INFINITY; s[4 * jb + 2] = -INFINITY; }
      if (k0 + 1 >= seq) { s[4 * jb + 1] = -INFINITY; s[4 * jb + 3] = -INFINITY; }
    }
  }
  float xa[4], xb[4];
#pragma unroll
  for (int q = 0; q < 4; q++) {
    xa[q] = fmaxf(fmaxf(s[4 * q], s[4 * q + 1]), fmaxf(s[4 * q + 16], s[4 * q + 17]));
    xb[q] = fmaxf(fmaxf(s[4 * q + 2], s[4 * q + 3]), fmaxf(s[4 * q + 18], s[4 * q + 19]));
  }
  float x0 = fmaxf(fmaxf(xa[0], xa[1]), fmaxf(xa[2], xa[3]));
  float x1 = fmaxf(fmaxf(xb[0], xb[1]), fmaxf(xb[2], xb[3]));
  x0 = warp_quad_max(x0) * c;
  x1 = warp_quad_max(x1) * c;
  const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
  const float u0 = (n0 == -INFINITY) ? 0.f : n0, u1 = (n1 == -INFINITY) ? 0.f : n1;
  al0 = ex2(m0 - u0); al1 = ex2(m1 - u1);
  m0 = n0; m1 = n1;
  const float b0 = 8.f - u0, b1 = 8.f - u1;
  float ra[2] = {0.f, 0.f}, rb[2] = {0.f, 0.f};
#pragma unroll
  for (int jb = 0; jb < 8; jb++) {
    s[4 * jb] = ex2(fmaf(s[4 * jb], c, b0));
    s[4 * jb + 1] = ex2(fmaf(s[4 * jb + 1], c, b0));
    s[4 * jb + 2] = ex2(fmaf(s[4 * jb + 2], c, b1));
    s[4 * jb + 3] = ex2(fmaf(s[4 * jb + 3], c, b1));
    ra[jb & 1] += s[4 * jb] + s[4 * jb + 1];
    rb[jb & 1] += s[4 * jb + 2] + s[4 * jb + 3];
  }
  l0 = fmaf(l0, al0, ra[0] + ra[1]);
  l1 = fmaf(l1, al1, rb[0] + rb[1]);
}
DEVI void pack_p32(const float* s, uint32_t* pa) {
#pragma unroll
  for (int kb = 0; kb < 2; kb++) {
    const float* x = s + 16 * kb;
    pa[4 * kb + 0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
    pa[4 * kb + 1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
    pa[4 * kb + 2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
    pa[4 * kb + 3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
  }
}
// Q rows 32*half .. 32*half+31 of head h (the pair fills the shared buffer): thread = row 32 half + tid/4, 16 dims
DEVI void load_q_quad(const Args& a, uint8_t* smem, const TileIt& it, int h, int half, int tid, int qb) {
  const int r = 32 * half + (tid >> 2), dc = tid & 3;
  const int kvh = it.hp * 2 + h;
  const bool rv = ROWQ(r >> 3);
  const __nv_bfloat16* qp = a.qkv + (size_t)(it.b * LVQ + JQ(r >> 3)) * QKV_STRIDE + (kvh * 8 + (r & 7)) * 64 + 16 * dc;
  float x[16];
#pragma unroll
  for (int k = 0; k < 16; k += 8) {
    uint4 u = rv ? *(const uint4*)(qp + k) : make_uint4(0u, 0u, 0u, 0u);   // padding rows: zero Q
    const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
#pragma unroll
    for (int e = 0; e < 4; e++) { float2 f = __bfloat1622float2(p2[e]); x[k + 2 * e] = f.x; x[k + 2 * e + 1] = f.y; }
  }
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 16; k++) ss += x[k] * x[k];
  ss = quad_sum(ss);
  const float inv = rsqrtf(ss / 64.f + a.eps);
  uint4 u;
  u.x = pack_e4m3x4(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv);
  u.y = pack_e4m3x4(x[4] * inv, x[5] * inv, x[6] * inv, x[7] * inv);
  u.z = pack_e4m3x4(x[8] * inv, x[9] * inv, x[10] * inv, x[11] * inv);
  u.w = pack_e4m3x4(x[12] * inv, x[13] * inv, x[14] * inv, x[15] * inv);
  const int chunk = 4 * h + dc;
  *(uint4*)(smem + OFF_Q + qb * 8192 + r * 128 + ((chunk ^ (r & 7)) << 4)) = u;
}
// piece ticket of the pair (both halves' red.adds fenced first); returns true if this pair completed the segment
DEVI bool ticket_pair(const Args& a, uint8_t* smem, int seg, int h, int half, int tid, int npiece, int ntl) {
  __threadfence();
  named_sync(BAR_PAIR(h), 256);
  volatile int* flag = (volatile int*)(smem + OFF_BAR + 256 + 4 * h);
  if (half == 0 && tid == 0) {
    const int old = atom_add_acqrel(a.cnt + seg * 2 + h, npiece);
    *flag = (old + npiece == ntl);
  }
  named_sync(BAR_PAIR(h), 256);
  const bool last = *flag;
  if (last && half == 0) __threadfence();
  return last;
}

DEVI void consumer_quad(const Args& a, uint8_t* smem, const int* seg_start, int seg0, int t0, int n, int h, int half,
                        int lo_tile) {
  const int tid = threadIdx.x & 127, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const float ksc = *a.ksc, vsc = *a.vsc;
  const float c = a.qk_scale * ksc;
  if (half == 0) {
    // tickets of this CTA's new-token units now (see consumer_verify)
    volatile uint32_t* finn = (volatile uint32_t*)(smem + OFF_BAR + 384) + 2 * h;
    if (tid < 2) finn[tid] = 0u;
    __threadfence();
    named_sync(1 + h, 128);
    const int nnew = (a.nseg - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
    for (int k = tid; k < nnew; k += 128) {
      const int sg = blockIdx.x + k * gridDim.x;
      const int tot = seg_start[sg + 1] - seg_start[sg] + 1;
      if (atom_add_acqrel(a.cnt + sg * 2 + h, 1) + 1 == tot) atomicOr((uint32_t*)&finn[k >> 5], 1u << (k & 31));
    }
    for (int k = tid; k < 32; k += 128) ((volatile uint32_t*)(smem + OFF_FIN))[32 * h + k] = 0u;
    named_sync(1 + h, 128);
  }
  GatePre gpre;
  gpre.seg = -1;
  if (n <= 0) {
    if (half == 0) verify_tail(a, smem, seg_start, h, tid, 0, -1, 0, 0, vsc, gpre);
    return;
  }
  TileIt it; it.load(a, seg_start, seg0, t0);
  int seg_last = seg0;
  load_q_quad(a, smem, it, h, half, tid, 0);
  if (n > it.ntl - it.t) {
    TileIt it2; it2.load(a, seg_start, it.seg + 1, 0);
    load_q_quad(a, smem, it2, h, half, tid, 1);
  }
  int i = 0, pk = 0;
  while (i < n) {
    const int npiece = min(it.ntl - it.t, n - i);
    const uint32_t qa = smem_u32(smem + OFF_Q + (pk & 1) * 8192) + 64 * h;
    const int seg = it.seg, ntl = it.ntl, seq = it.seq;
    // pieces >= 2 reuse a Q buffer: the previous piece's pair ticket already synchronized both halves past its reads
    if (pk >= 2) load_q_quad(a, smem, it, h, half, tid, pk & 1);
    pk++;
    if (half == 0 && tid < R) {
      const int kvh = it.hp * 2 + h;
      asm volatile("prefetch.global.L2 [%0];" :: "l"(a.qkv + (size_t)(it.b * LVQ + JQ(tid / 8)) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + tid % 8) * 64));
    }
    fence_async_smem();
    named_sync(BAR_PAIR(h), 256);   // both halves' Q rows written
    float o[32], s[32], ot[32];
    uint32_t pa[8];
#pragma unroll
    for (int e = 0; e < 32; e++) o[e] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    for (int k = 0; k < npiece; k++) {
      const int gi = i + k;
      const int sk = gi % STAGES, vp = gi % NVT;
      mbar_wait(bar_addr(smem, B_KFULL(sk)), (gi / STAGES) & 1);
      const uint32_t ka = smem_u32(smem + OFF_RAW + sk * RAW_BYTES) + 64 * h + 8192 * half;
      wg_fence();
      wgmma_m64n64k32_ss_z(s, desc_sw128(qa), desc_sw128(ka));
      wgmma_m64n64k32_ss(s, desc_sw128(qa + 32), desc_sw128(ka + 32), 1);
      wg_commit();
      wg_wait<0>(); fence_regs32(s);
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(sk)));
      float al0, al1;
#if SKEL
      al0 = al1 = 1.f;
#else
      softmax_tile32(s, c, m0, m1, l0, l1, al0, al1, (it.t + 1) * BN > seq, it.t * BN + 64 * half, seq, t);
#endif
      pack_p32(s, pa);
      mbar_wait(bar_addr(smem, B_VFULL(vp)), (gi / NVT) & 1);
      const uint32_t va = smem_u32(smem + OFF_VT + vp * VT_BYTES + h * VT_HEAD) + 64 * half;
      wg_fence();
      wgmma_m64n64k32_rs_z(ot, pa, desc_sw128(va));
      wgmma_m64n64k32_rs(ot, pa + 4, desc_sw128(va + 32), 1);
      wg_commit();
      wg_wait<0>(); fence_regs32(ot); fence_uregs8(pa);
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_addr(smem, B_VTEMPTY(vp)));
#pragma unroll
      for (int e = 0; e < 32; e += 4) {
        o[e] = fmaf(o[e], al0, ot[e]); o[e + 1] = fmaf(o[e + 1], al0, ot[e + 1]);
        o[e + 2] = fmaf(o[e + 2], al1, ot[e + 2]); o[e + 3] = fmaf(o[e + 3], al1, ot[e + 3]);
      }
      it.next(a, seg_start);
    }
    i += npiece;
#if SKEL
    if (o[0] == 1234.5f && l0 == 77.f) a.acc_o[tid] = o[1];  // keep the math live
#else
    // publish this half's piece partial: O, l scaled to the fixed reference 2^(m - 8 - _a4_RREF)
    l0 = quad_sum(l0); l1 = quad_sum(l1);
    const float sc0 = ex2(m0 - 8.f - RREF_C), sc1 = ex2(m1 - 8.f - RREF_C);
    const int slot = seg * 2 + h;
    float* ao = acc_o_of(a, slot);
    const int r0 = 16 * w + g;
    const bool odd = t & 1;
    float* dst = ao + (odd ? (r0 + 8) * 64 + 2 * (t - 1) : r0 * 64 + 2 * t);
#pragma unroll
    for (int nb = 0; nb < 8; nb++) {
      const float a0 = o[4 * nb] * sc0, a1 = o[4 * nb + 1] * sc0, c0 = o[4 * nb + 2] * sc1, c1 = o[4 * nb + 3] * sc1;
      const float x0 = __shfl_xor_sync(FULLMASK, odd ? a0 : c0, 1), x1 = __shfl_xor_sync(FULLMASK, odd ? a1 : c1, 1);
      if (odd) { if (ROWQ(2 * w + 1)) red_add_v4(dst + 8 * nb, x0, x1, c0, c1); }   // padding rows: never accumulated
      else { if (ROWQ(2 * w)) red_add_v4(dst + 8 * nb, a0, a1, x0, x1); }
    }
    if (t == 0) {
      if (ROWQ(2 * w)) red_add_f32(acc_l_of(a, slot) + r0, l0 * sc0);
      if (ROWQ(2 * w + 1)) red_add_f32(acc_l_of(a, slot) + r0 + 8, l1 * sc1);
    }
    seg_last = seg;
    if (ticket_pair(a, smem, seg, h, half, tid, npiece, ntl + 1) && half == 0 && tid == 0) {
      volatile uint32_t* fin = (volatile uint32_t*)(smem + OFF_FIN) + 32 * h;
      fin[(seg - seg0) >> 5] |= 1u << ((seg - seg0) & 31);
    }
#endif
  }
#if !SKEL
  if (half == 0) verify_tail(a, smem, seg_start, h, tid, seg0, seg_last, lo_tile, lo_tile + n, vsc, gpre);
#endif
}
#endif
#endif

// ----------------------------------------------------------------------------------------------------------------
// decode consumer (L = 1): per-warp mma.sync on 32 tokens of each tile
// ----------------------------------------------------------------------------------------------------------------
#if L == 1
DEVI void consumer_decode(const Args& a, uint8_t* smem, const int* seg_start, int seg0, int t0, int n, int h) {
  const int tid = threadIdx.x - 128 * (1 + h), w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const float ksc = *a.ksc, vsc = *a.vsc;
  const float c = a.qk_scale * ksc;
  GatePre nogate;
  nogate.seg = -1;
#if !SKEL
  for (int sg = blockIdx.x; sg < a.nseg; sg += gridDim.x)
    if (ticket(a, smem, sg, h, tid, 1, seg_start[sg + 1] - seg_start[sg] + 1)) finish(a, smem, sg, h, tid, vsc, nogate);
#endif
  if (n <= 0) return;
  TileIt it; it.load(a, seg_start, seg0, t0);
  int i = 0;
  while (i < n) {
    const int npiece = min(it.ntl - it.t, n - i);
#ifdef WATCHDOG
    if (npiece <= 0) { printf("BAD PIECE block %d tid %d seg %d t %d ntl %d i %d n %d\n", blockIdx.x, threadIdx.x, it.seg, it.t, it.ntl, i, n); __trap(); }
#endif
    const int seg = it.seg, ntl = it.ntl, seq = it.seq;
    const int kvh = it.hp * 2 + h;
    if (tid < R) asm volatile("prefetch.global.L2 [%0];" :: "l"(a.qkv + (size_t)it.b * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + tid) * 64));
    // q row g of kv head kvh: dims 4t.., 16+4t.., 32+4t.., 48+4t..
    uint32_t qa[4];
    {
      const __nv_bfloat16* qp = a.qkv + (size_t)it.b * QKV_STRIDE + (kvh * 8 + g) * 64 + 4 * t;
      float x[16];
      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        uint2 u = *(const uint2*)(qp + 16 * k);
        const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
        float2 f0 = __bfloat1622float2(p2[0]), f1 = __bfloat1622float2(p2[1]);
        x[4 * k] = f0.x; x[4 * k + 1] = f0.y; x[4 * k + 2] = f1.x; x[4 * k + 3] = f1.y;
      }
#pragma unroll
      for (int k = 0; k < 16; k++) ss += x[k] * x[k];
      ss = quad_sum(ss);
      const float inv = rsqrtf(ss / 64.f + a.eps);
#pragma unroll
      for (int k = 0; k < 4; k++) qa[k] = pack_e4m3x4(x[4 * k] * inv, x[4 * k + 1] * inv, x[4 * k + 2] * inv, x[4 * k + 3] * inv);
    }
    float m = -INFINITY, l = 0.f;
    float o[8][4];
#pragma unroll
    for (int nb = 0; nb < 8; nb++) { o[nb][0] = o[nb][1] = o[nb][2] = o[nb][3] = 0.f; }
    for (int k = 0; k < npiece; k++) {
      const int gi = i + k;
      const int sk = gi % STAGES;
      PROG(a, 100000 + gi * 10);
      mbar_wait(bar_addr(smem, B_KFULL(sk)), (gi / STAGES) & 1);
      PROG(a, 100001 + gi * 10);
      const uint32_t kbase = smem_u32(smem + OFF_RAW + sk * RAW_BYTES);
      float sc[4][4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
        const int tok = 32 * w + 8 * j + (lane & 7);
        const int chunk = 4 * h + (lane >> 3);
        uint32_t r0, r1, r2, r3;
        ldsm_x4(kbase + tok * 128 + ((chunk ^ (tok & 7)) << 4), r0, r1, r2, r3);
        mma_e4m3_16832(sc[j], qa[0], 0u, qa[1], 0u, r0, r1);
        mma_e4m3_16832(sc[j], qa[2], 0u, qa[3], 0u, r2, r3);
      }
      float p[8];
#if SKEL
#pragma unroll
      for (int j = 0; j < 4; j++) { p[2 * j] = sc[j][0]; p[2 * j + 1] = sc[j][1]; }
#else
      const int kb0 = it.t * BN + 32 * w + 2 * t;
      const bool ragged = (it.t + 1) * BN > seq;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        p[2 * j] = (ragged && kb0 + 8 * j >= seq) ? -INFINITY : sc[j][0];
        p[2 * j + 1] = (ragged && kb0 + 8 * j + 1 >= seq) ? -INFINITY : sc[j][1];
      }
      float mx = fmaxf(fmaxf(fmaxf(p[0], p[1]), fmaxf(p[2], p[3])), fmaxf(fmaxf(p[4], p[5]), fmaxf(p[6], p[7]))) * c;
      if (__any_sync(FULLMASK, mx > m)) {
        mx = warp_quad_max(mx);
        const float mn = fmaxf(m, mx);
        const float al = ex2(m - ((mn == -INFINITY) ? 0.f : mn));
        l *= al;
#pragma unroll
        for (int nb = 0; nb < 8; nb++) { o[nb][0] *= al; o[nb][1] *= al; }
        m = mn;
      }
      const float bb = 8.f - ((m == -INFINITY) ? 0.f : m);
#pragma unroll
#if NOSUM
      for (int e = 0; e < 8; e++) p[e] = ex2(fmaf(p[e], c, bb));
#else
      for (int e = 0; e < 8; e++) { p[e] = ex2(fmaf(p[e], c, bb)); l += p[e]; }
#endif
#endif
      const uint32_t pa0 = pack_e4m3x4(p[0], p[1], p[2], p[3]);
      const uint32_t pa2 = pack_e4m3x4(p[4], p[5], p[6], p[7]);
      // V fragments straight from the raw rows: ldmatrix.trans (b16 = 2 dims) + byte permutes (FA3 selectors)
      // give 4 tokens {2t, 2t+1, 8+2t, 9+2t} (= the P order) of dim 16dc+2g (0x6420) / 16dc+2g+1 (0x7531)
      const uint32_t vbase = kbase + 16384;
#pragma unroll
      for (int dc = 0; dc < 4; dc++) {
        const int tok = 32 * w + 8 * (lane >> 3) + (lane & 7);
        const int chunk = 4 * h + dc;
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vbase + tok * 128 + ((chunk ^ (tok & 7)) << 4), r0, r1, r2, r3);
        mma_e4m3_16832(o[2 * dc], pa0, 0u, pa2, 0u, prmt(r0, r1, 0x6420), prmt(r2, r3, 0x6420));
        mma_e4m3_16832(o[2 * dc + 1], pa0, 0u, pa2, 0u, prmt(r0, r1, 0x7531), prmt(r2, r3, 0x7531));
      }
      {   // C112 (A4): release the stage only after the PV HMMAs (they waited on every ldmatrix of it): arrive address + (dep & 0)
        uint32_t zlt, zgt;   // lanemask_lt & lanemask_gt = 0 in every lane, opaque to the compiler (no fold, no smem scratch)
        asm("mov.u32 %0, %%lanemask_lt;" : "=r"(zlt));
        asm("mov.u32 %0, %%lanemask_gt;" : "=r"(zgt));
        const uint32_t dep = (__float_as_uint(o[0][0]) ^ __float_as_uint(o[2][0]) ^ __float_as_uint(o[4][0]) ^
                              __float_as_uint(o[6][0])) & zlt & zgt;
        __syncwarp();
        if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(sk)) + dep);
      }
      it.next(a, seg_start);
    }
    i += npiece;
#if SKEL
    if (o[0][0] == 1234.5f && l == 77.f) a.acc_o[tid] = o[1][1];
#else
    // warp partial scaled to 2^(m - 8 - _a4_RREF) -> smem [4][8][64] (+ l [4][8]) -> WG sum -> red.add
#if NOSUM
    l = 1.f;   // C42: the output rmsnorm cancels l; 1 per warp row <= its true sum (>= 2^8) keeps eps negligible
#else
    l = quad_sum(l);
#endif
    const float sc = ex2(m - 8.f - RREF_C);
    float* sw = (float*)(smem + OFF_Q) + h * (4 * 8 * 64 + 32);
#pragma unroll
    for (int dc = 0; dc < 4; dc++)
      *(float4*)(sw + (w * 8 + g) * 64 + 16 * dc + 4 * t) =
          make_float4(o[2 * dc][0] * sc, o[2 * dc + 1][0] * sc, o[2 * dc][1] * sc, o[2 * dc + 1][1] * sc);
    if (t == 0) sw[4 * 8 * 64 + w * 8 + g] = l * sc;
    named_sync(1 + h, 128);
    const int slot = seg * 2 + h;
    {
      const int e = tid * 4;  // 512 floats, 4 per thread
      float4 v0 = *(float4*)(sw + e), v1 = *(float4*)(sw + 512 + e), v2 = *(float4*)(sw + 1024 + e), v3 = *(float4*)(sw + 1536 + e);
      float* dst = acc_o_of(a, slot) + e;
      red_add_v4(dst, v0.x + v1.x + v2.x + v3.x, v0.y + v1.y + v2.y + v3.y, v0.z + v1.z + v2.z + v3.z, v0.w + v1.w + v2.w + v3.w);
      if (tid < 8) {
        const float* sl = sw + 4 * 8 * 64;
        red_add_f32(acc_l_of(a, slot) + tid, sl[tid] + sl[8 + tid] + sl[16 + tid] + sl[24 + tid]);
      }
    }
    PROG(a, 200000 + seg);
    if (ticket(a, smem, seg, h, tid, npiece, ntl + 1)) { PROG(a, 300000 + seg); finish(a, smem, seg, h, tid, vsc, nogate); }
    PROG(a, 400000 + seg);
    named_sync(1 + h, 128);  // scratch reuse by the next piece
#endif
  }
}
#endif

extern "C" __global__ void __launch_bounds__(NTHR, 1) a4_full(Args a) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  // SW128 tiles need 1024 B-aligned shared addresses
  uint8_t* smem = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
  int* sched = (int*)(smem + OFF_SCHED);
  int* seg_start = sched + 4;
  const int tid = threadIdx.x;
#ifdef TIMELINE
  if (tid == 0) tl_dbg = a.dbg;
#endif
  STAMP(a, tid >> 7, 0);
  const int wg = tid >> 7;
#ifndef PFIRST
#define PFIRST 0
#endif
#if PFIRST
  if (__builtin_expect(wg == 0, 1)) {   // lay the producer's startup path out right after the entry (cold i-cache)
#else
  if (wg == 0) {
#endif
    // schedule (warp 0): prefix sum of segment tile counts -> this CTA's [lo, hi) and first (segment, tile)
    if (tid < 32) {
      int carry = 0;
      if (tid == 0) seg_start[0] = 0;
      for (int base = 0; base < a.nseg; base += 32) {
        const int sgi = base + tid;
        int v = sgi < a.nseg ? seg_tiles(a.seq_lens, sgi) : 0;
#pragma unroll
        for (int m = 1; m < 32; m <<= 1) { int u = __shfl_up_sync(FULLMASK, v, m); if (tid >= m) v += u; }
        if (sgi < a.nseg) seg_start[sgi + 1] = carry + v;
        carry += __shfl_sync(FULLMASK, v, 31);
      }
      STAMP(a, 0, 2);
      const int NT = carry, G = gridDim.x, cta = blockIdx.x;
      __syncwarp();
#if SCHED1
      // compact schedule (cold i-cache: every first-executed line is a DRAM fetch): ONE ballot loop finds the segments of
      // both virtual bounds, then closed forms; segment of the real start = segment of the virtual start
      const int NTV = NT + WPAD * max(a.nseg - 1 + WP0, 0), GV = SPLITK * G;   // SPLITK: range r = virtual CTA cta + r*G
      const int vc0 = SPLITK > 1 ? VCTA(cta, 0) : cta;
      const int vlo = (int)((unsigned)(vc0 * NTV) / (unsigned)GV), vhi = (int)((unsigned)((vc0 + 1) * NTV) / (unsigned)GV);
      int sl = 0, sh = 0;
      for (int base = 0; base < a.nseg; base += 32) {
        const int sgi = base + tid;
        const int e = sgi < a.nseg ? seg_start[sgi + 1] + WPAD * (sgi + WP0) : 0x7fffffff;   // virtual end of segment sgi
        sl += __popc(__ballot_sync(FULLMASK, e <= vlo));
        sh += __popc(__ballot_sync(FULLMASK, e <= vhi));
      }
      auto rof = [&](int v, int sg) -> int {
        if (sg >= a.nseg) return NT;
        const int vs = seg_start[sg] + WPAD * max(sg - 1 + WP0, 0);
        return seg_start[sg] + max(0, v - vs - ((sg > 0 || WP0) ? WPAD : 0));
      };
      const int lo = rof(vlo, sl);
      const int hi = vc0 + 1 == GV ? NT : rof(vhi, sh);
      const int seg0 = min(sl, a.nseg);
#if EARLYPT
      // the first EARLYPT tiles' page-table rows -> L2 now: the gather's FETCH (after the barriers, the iterator load
      // and the register hand-off) then hits L2 instead of DRAM (cold-start chain: seq_lens -> schedule -> rows -> KV)
      if (lo < hi && tid < 4 * EARLYPT) {
        const int b = seg0 / HP, seqb = a.seq_lens[b];
        const int tok = min((lo - seg_start[seg0] + (tid >> 2)) * BN + (tid & 3) * (32 * PAGE), max(seqb - 1, 0));
        asm volatile("prefetch.global.L2 [%0];" :: "l"(a.pt + (size_t)b * a.pt_stride + tok / PAGE));
      }
#endif
#if SPLITK > 1
#pragma unroll 1
      for (int r = 1; r < SPLITK; r++) {
        const int vc = VCTA(cta, r);
        const int vlo2 = (int)((unsigned)(vc * NTV) / (unsigned)GV), vhi2 = (int)((unsigned)((vc + 1) * NTV) / (unsigned)GV);
        int sl2 = 0, sh2 = 0;
        for (int base = 0; base < a.nseg; base += 32) {
          const int sgi = base + tid;
          const int e = sgi < a.nseg ? seg_start[sgi + 1] + WPAD * (sgi + WP0) : 0x7fffffff;
          sl2 += __popc(__ballot_sync(FULLMASK, e <= vlo2));
          sh2 += __popc(__ballot_sync(FULLMASK, e <= vhi2));
        }
        const int lo2 = rof(vlo2, sl2), hi2 = vc + 1 == GV ? NT : rof(vhi2, sh2), sg2 = min(sl2, a.nseg);
        if (tid == 0) {
          int* rc = (int*)(smem + OFF_SCHED2) + 4 * (r - 1);
          rc[0] = lo2; rc[1] = hi2; rc[2] = sg2; rc[3] = lo2 - seg_start[sg2];
        }
      }
#endif
      STAMP(a, 0, 3);
#else
      // equal shares of a virtual tile space with WPAD pad tiles before every segment but the first: a CTA whose range
      // straddles a segment boundary (an extra piece: Q, flush, ticket, pipeline restart) gets ~WPAD fewer real tiles
      auto real_of = [&](int v) -> int {
        if (WPAD == 0) return v;
        // segment s >= 1 occupies virtual [seg_start[s] + WPAD*(s-1), seg_start[s+1] + WPAD*s): pad, then real tiles;
        // s = number of segments whose virtual span ends at or before v (one ballot per 32 segments)
        int sg = 0;
        for (int base = 0; base < a.nseg; base += 32) {
          const int sgi = base + tid;
          sg += __popc(__ballot_sync(FULLMASK, sgi < a.nseg && seg_start[sgi + 1] + WPAD * sgi <= v));
        }
        if (sg >= a.nseg) return NT;
        const int vs = seg_start[sg] + WPAD * max(sg - 1, 0);
        return seg_start[sg] + max(0, v - vs - (sg > 0 ? WPAD : 0));
      };
      const int NTV = NT + WPAD * max(a.nseg - 1, 0);
      const int lo = real_of((int)((unsigned)(cta * NTV) / (unsigned)G));
      const int hi = cta + 1 == G ? NT : real_of((int)((unsigned)((cta + 1) * NTV) / (unsigned)G));
      STAMP(a, 0, 3);
      // first segment with seg_start[seg + 1] > lo
      int seg0 = 0;
      for (int base = 0; base < a.nseg; base += 32) {
        const int sgi = base + tid;
        const bool before = sgi < a.nseg && seg_start[sgi + 1] <= lo;
        seg0 += __popc(__ballot_sync(FULLMASK, before));
      }
#endif
      if (tid == 0) {
        sched[0] = lo; sched[1] = hi; sched[2] = seg0; sched[3] = lo - seg_start[min(seg0, a.nseg)];
        for (int s = 0; s < STAGES; s++) {
          mbar_init(bar_addr(smem, B_KFULL(s)), 32 * GW);
          mbar_init(bar_addr(smem, B_EMPTY(s)), (L == 8 && !VTCONS) ? NTRW + 4 * NCW : 4 * NCW);
        }
        for (int v = 0; v < NVT; v++) {
          mbar_init(bar_addr(smem, B_VFULL(v)), NTRW);
          mbar_init(bar_addr(smem, B_VTEMPTY(v)), 4 * NCW);
      mbar_init(bar_addr(smem, B_VTRDY(v, 0)), 128);
      mbar_init(bar_addr(smem, B_VTRDY(v, 1)), 128);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      }
      STAMP(a, 0, 4);
    }
    named_sync(3, 128);                                         // schedule + barriers visible to the producer WG
    STAMP(a, 0, 15);
    asm volatile("bar.arrive 4, %0;\n" :: "n"(NTHR) : "memory");   // ... and released to the consumers
    reg_dealloc<PREG>();
    STAMP(a, 0, 5);
    const int lo = sched[0], hi = sched[1], seg0 = sched[2], t0 = sched[3];
#if SPLITK > 1
    int n = 0;
    for (int r = 0; r < SPLITK; r++) n += max(srec_n(smem, r), 0);
#else
    const int n = hi - lo;
#endif
    PROG(a, 2);
#if L == 8 && ONESUM
    // V^T rows 64..71 of every slot and head: row 64 = fp8 1.0 (the PV MMA then yields row sums of P in column 64)
    for (int e = tid; e < NVT * 2 * 64; e += 128) {
      const int v = e / 128, hh = (e / 64) & 1, wd = e & 63;          // 64 words of 16 B per (slot, head): 8 rows
      uint4* p = (uint4*)(smem + OFF_VT + v * VT_BYTES + hh * VT_HEAD + 64 * 128) + wd;
      const uint32_t x = wd < 8 ? 0x38383838u : 0u;
      *p = make_uint4(x, x, x, x);
    }
    fence_async_smem();
#endif
    if (n > 0) {
      const int w = tid >> 5, lane = tid & 31;
#if L == 8
      if (w < GW) gather(a, smem, seg_start, seg0, t0, n, w, lane);
      else if (GW == 2) transposer(a, smem, n, w - GW, lane);
      STAMP(a, 0, 1);
#else
      if (w < GW) gather(a, smem, seg_start, seg0, t0, n, w, lane);
#endif
    }
    PROG(a, 999);
  } else {
#if QUAD
    const int cw = wg - 1, h = cw & 1, half = cw >> 1, ctid = tid - 128 * wg;
#else
    const int h = wg - 1, ctid = tid - 128 * wg;
    constexpr int half = 0;
#endif
#if !SKEL && DBGC != 4 && DBGC != 1
    // the block's new tokens of segments blockIdx.x, blockIdx.x + G, ...: needs no schedule, overlaps the gather start
    if (half == 0 && !NTEND) {
      const float ksc = *a.ksc, vsc = *a.vsc;
      for (int sg = blockIdx.x; sg < a.nseg; sg += gridDim.x) newtok_partial(a, smem, sg, h, ctid, a.qk_scale * ksc, ksc, vsc);
    }
#endif
    STAMP(a, 1 + h, 10);
    named_sync(4, NTHR);                                        // schedule ready
    reg_alloc<CREG>();
    const int lo = sched[0], hi = sched[1], seg0 = sched[2], t0 = sched[3];
    const int n = hi - lo;
    PROG(a, 3);
#if L == 8 && QUAD
    consumer_quad(a, smem, seg_start, seg0, t0, n, h, half, lo);
#elif L == 8 && HCONST == 1
    if (h == 0) consumer_verify<0>(a, smem, seg_start, seg0, t0, n, 0, lo);
    else consumer_verify<1>(a, smem, seg_start, seg0, t0, n, 1, lo);
#elif L == 8 && SPLITK > 1
    {
      // unrolled: one consumer copy per range (a rolled range loop around the inlined consumer costs the hot loop its
      // uniform datapath + 2 spills per tile, ptxas); range r's segment finishes run right after its pieces
      int ib = 0;
#if SPLITKU
#pragma unroll
#else
#pragma unroll 1
#endif
      for (int r = 0; r < SPLITK; r++) {
        const int* rc = srec(smem, r);
        const int rn = rc[1] - rc[0];
        consumer_verify<-1>(a, smem, seg_start, rc[2], rc[3], rn, h, rc[0], ib, r == 0);
        ib += max(rn, 0);
      }
    }
#elif L == 8
    consumer_verify<-1>(a, smem, seg_start, seg0, t0, n, h, lo);
#else
    consumer_decode(a, smem, seg_start, seg0, t0, n, h);
#endif
    PROG(a, 999);
  }
}
"""

_a4_SRC = _a4rt_HELPERS + _a4_KERNEL

_a4_WS = {}
_a4_NSM = {}


def _a4_num_sms(dev):
    key = str(dev)
    if key not in _a4_NSM:
        _a4_NSM[key] = torch.cuda.get_device_properties(dev).multi_processor_count
    return _a4_NSM[key]


def _a4_workspace(dev, nseg, R, ncopy=1):
    """Per-(segment, kv head) fp32 accumulators (ncopy copies) + tickets: zeroed once (eager), kept zero by each
    segment's finisher."""
    key = str(dev)
    need_o, need_s = ncopy * nseg * 2 * R * 64, ncopy * nseg * 2
    ws = _a4_WS.get(key)
    if ws is None or ws[0].numel() < need_o or ws[2].numel() < need_s:
        n_o = max(need_o, 64 * 2 * 64 * 64)
        n_s = max(need_s, 4096)
        ws = (torch.zeros(n_o, dtype=torch.float32, device=dev), torch.zeros(n_s * 64, dtype=torch.float32, device=dev),
              torch.zeros(n_s, dtype=torch.int32, device=dev))
        _a4_WS[key] = ws
    return ws


def _a4_smem_bytes(stages, nvt, L=8, vbulk=0, onesum=0, f16pv=0, pre=0, splitk=1):
    vt = (32768 if f16pv else (18432 if onesum else 16384)) if L == 8 else 0
    off_sched = stages * 32768 + nvt * vt + 17408 + (33792 if (L == 8 and vbulk) else 0) + 2048 + 512 + 256
    if pre:
        return off_sched + 4128 + 8 * 128 * 4 + 1024
    return off_sched + 16 + 4 * 1025 + 16 * (splitk - 1) + 1024  # +1024: runtime alignment slack


def _a4_get_kernel(L, HQ, HKV, PAGE, tune=None, padq=0):
    tune = dict(_a4_TUNE, **(tune or {}))
    defines = dict(L=L, HQ=HQ, HKV=HKV, PAGE=PAGE, STAGES=(tune.get("stages8", tune["stages"]) if L == 8 else tune["stages"]), NVT=tune["nvt"], LAG=tune["lag"],
                   SKEL=tune["skel"], DBGP=tune["dbgp"], DBGC=tune["dbgc"], TBATCH=tune["tbatch"], COLDNI=tune["coldni"], TPF=tune["tpf"], NEWEARLY=tune["newearly"], GPRE=tune["gpre"], VBULK=(tune["vbulk"] if L == 8 else 0), DBGX=tune["dbgx"], PHASES=tune["phases"], PINGPONG=tune["pingpong"], VTCONS=(tune["vtcons"] if L == 8 else 0), TRLDSM=tune["trldsm"], F16S=tune["f16s"], ONESUM=(tune["onesum"] if L == 8 else 0), F16PV=(tune["f16pv"] if L == 8 else 0), POLYX=tune["polyx"], LEANP=(tune["leanp"] if L == 8 else 0), QUAD=(tune["quad"] if L == 8 else 0), PADQ=(padq if L == 8 else 0), NOSUM=(tune["nosum"] if L == 8 else 0), PRE=tune["pre"], PACE=tune["pace"], PFIRST=tune["pfirst"], SMALLNT=(tune["smallnt"] if L == 8 else 0), SCHED1=(tune["sched1"] if L == 8 else 0), WARM=(tune["warm"] if L == 8 else 0), IEXP16=(tune["iexp16"] if L == 8 else 0), WPAD=(tune["wpad"] if tune["wpad"] >= 0 else (4 if L == 8 else 0)), VPLAIN=(tune["vplain"] if L == 8 else 0), PREG=tune["preg"], CREG=tune["creg"], RREF_C=f"{_a4_RREF}f", L2POL=(tune.get("l2pol", 0) if L == 8 else 0), FINSYNC=(tune.get("finsync", 0) if L == 8 else 0), SPLITK=(tune.get("splitk", 1) if L == 8 else 1), SPLITKI=tune.get("splitki", 1), SPLITKU=tune.get("splitku", 1), VTAIL=(tune.get("vtail", 0) if L == 8 else 0), EARLYPT=(tune.get("earlypt", 0) if L == 8 else 0), VTR=tune.get("vtr", 8), NTEND=(tune.get("ntend", 0) if L == 8 else 0), QKBIAS=(tune.get("qkbias", 0) if L == 8 else 0), VTPOS=(tune.get("vtpos", 0) if L == 8 else 0), DINC=(tune.get("dinc", 0) if L == 8 else 0), HCONST=(tune.get("hconst", 0) if L == 8 else 0))
    if tune.get("gw"):
        defines["GW"] = tune["gw"]
    if not tune.get("hint", 1) or L != 8:   # the decode kernel keeps a4_v3's plain try_wait loop
        defines["MBAR_HINT"] = 0
    if tune.get("tl"):
        defines["TIMELINE"] = 1
    if tune.get("wd") or os.environ.get("A4_WD", "0") not in ("", "0"):
        defines["WATCHDOG"] = 1
    return _a4rt_build(_a4_SRC, "a4_full", defines), tune


class _a4_Args:
    pass


def _a4_full_attn_a4(data, tune=None):
    import ctypes
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV = cfg["num_q_heads"], cfg["num_kv_heads"]
    assert cfg["window"] == 0 and cfg["head_dim"] == 64 and HQ == 8 * HKV and HKV % 2 == 0 and 1 <= L <= 8
    LV = L
    L = 1 if LV == 1 else 8   # 2..8 block tokens run the L = 8 kernel with padded query rows
    HP = HKV // 2
    NSEG = B * HP
    assert NSEG <= 1024
    R = 8 * L
    qkv = data["qkv"]
    dev = qkv.device
    if cfg.get("kv_scale", 1.0) != 1.0:
        tune = dict(tune or {}, qkbias=0)   # R-QKBIAS folds c (incl. the kv scale) into q: only at kv_scale == 1
    k, tune = _a4_get_kernel(L, HQ, HKV, cfg["page_size"], tune, padq=int(LV != L))
    G = tune["ctas"] or _a4_num_sms(dev)
    if L == 8 and tune.get("vtail"):
        assert G <= _a4_num_sms(dev), "VTAIL grid barrier: every CTA must be resident (1 CTA / SM)"
    # pieces per (segment, head) ~ G / NSEG; spread same-address atomics so each copy sees <= ~16 of them
    ncopy = 1
    acc_o, acc_l, cnt = _a4_workspace(dev, NSEG, R, ncopy)
    # per-piece partial slots (fully written before read: no zeroing): G + 2 * NSEG slots x 2 heads
    nslot = (G + 2 * NSEG) * 2 if L == 8 else 1
    part_o = torch.empty(nslot * R * 64, dtype=torch.float32, device=dev)
    part_l = torch.empty(nslot * R, dtype=torch.float32, device=dev)
    out = torch.empty((B, LV, HQ * 64), dtype=torch.bfloat16, device=dev)
    qk_scale = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E

    class A(ctypes.Structure):
        _fields_ = [("qkv", ctypes.c_uint64), ("seq", ctypes.c_uint64), ("pt", ctypes.c_uint64), ("loc", ctypes.c_uint64),
                    ("kc", ctypes.c_uint64), ("vc", ctypes.c_uint64), ("ksc", ctypes.c_uint64), ("vsc", ctypes.c_uint64),
                    ("out", ctypes.c_uint64), ("acc_o", ctypes.c_uint64), ("acc_l", ctypes.c_uint64),
                    ("cnt", ctypes.c_uint64), ("pt_stride", ctypes.c_int32), ("nseg", ctypes.c_int32),
                    ("qk_scale", ctypes.c_float), ("eps", ctypes.c_float), ("dbg", ctypes.c_uint64),
                    ("ncopy", ctypes.c_int32), ("part_o", ctypes.c_uint64), ("part_l", ctypes.c_uint64),
                    ("lv", ctypes.c_int32)]
    args = A(qkv.data_ptr(), data["seq_lens"].data_ptr(), data["page_table"].data_ptr(), data["cache_loc"].data_ptr(),
             data["k_cache"].data_ptr(), data["v_cache"].data_ptr(), data["k_scale"].data_ptr(),
             data["v_scale"].data_ptr(), out.data_ptr(), acc_o.data_ptr(), acc_l.data_ptr(), cnt.data_ptr(),
             data["page_table"].stride(0), NSEG, qk_scale, 1e-5, tune.get("dbg_ptr", 0), ncopy, part_o.data_ptr(),
             part_l.data_ptr(), LV)
    k.launch((G,), (640 if (L == 8 and tune["quad"]) else 384,), _a4_smem_bytes((tune.get("stages8", tune["stages"]) if L == 8 else tune["stages"]), tune["nvt"], L, tune["vbulk"], tune["onesum"], tune["f16pv"], tune["pre"], (tune.get("splitk", 1) if L == 8 else 1)) + (17408 if (L == 8 and tune.get("qkbias")) else 0), [args])
    return out

A4_VERIFY_MIN_WORK = 8   # verify full layers with batch * kv_pairs below this keep the a3_v3 path


_A4_READY = {}


def _a4_ready(cfg, padq=0):
    """Build (NVRTC) + load the A4 variants of this head/page configuration once (padq: the padded-row L = 8 variant
    for block lengths 2..7, built on first use); on any failure log one line and keep the Triton/Gluon path."""
    key = (cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"], padq)
    if key not in _A4_READY:
        ok = _A4_IMPORT_OK
        if ok:
            try:
                for L in ((8,) if padq else (1, 8)):
                    _a4_get_kernel(L, *key[:3], padq=padq)
            except Exception as e:  # noqa: BLE001
                print(f"[a4] NVRTC build/load failed ({str(e).splitlines()[0][:160]!r}); full layers use the Triton/Gluon path")
                ok = False
        _A4_READY[key] = ok
    return _A4_READY[key]


def _a4_eligible(cfg):
    if cfg["window"] != 0 or cfg["head_dim"] != 64:
        return False
    hq, hkv, L = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["q_len"]
    if hq != 8 * hkv or hkv % 2 or not 1 <= L <= 8:
        return False
    work = cfg["batch"] * (hkv // 2)
    # q_len 8 with a small batch keeps the A1 verify kernel; q_len 2..7 always run A4 (padded rows, PADQ variant;
    # q_len 1 and 8 run the unpadded kernels)
    if work > 1024 or (L == 8 and work < A4_VERIFY_MIN_WORK):
        return False
    return _a4_ready(cfg, int(1 < L < 8))


_NATIVE_L = (1, 2, 4, 8)   # block lengths every path handles natively


def _chunks(L):
    """L > 8: chunks of 8 plus the remainder (one chunk: full layers run it padded); L < 8 (sliding fallback only):
    4/2/1 pieces."""
    out, j = [], 0
    if L > 8:
        while j < L:
            c = min(8, L - j)
            out.append((j, c))
            j += c
        return out
    while j < L:
        c = 4 if L - j >= 4 else (2 if L - j >= 2 else 1)
        out.append((j, c))
        j += c
    return out


def _chunked_q(data):
    """The block runs as consecutive chunks of tokens. Chunk [j0, j0+c) sees the earlier chunks' tokens as cached
    tokens (the earlier calls already stored them, in stream order) at positions seq + j0 + ...: the same causal /
    window / RoPE semantics with no extra kernel. Shape-only slicing (CUDA-graph safe)."""
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    out = torch.empty((B, L, cfg["num_q_heads"] * cfg["head_dim"]), dtype=torch.bfloat16, device=data["qkv"].device)
    for j0, c in _chunks(L):
        sub = dict(data)
        # .contiguous(): a 1-token slice reshapes to a strided VIEW; the kernels index rows densely
        sub["qkv"] = data["qkv"].view(B, L, -1)[:, j0:j0 + c].reshape(B * c, -1).contiguous()
        sub["positions"] = data["positions"].view(B, L)[:, j0:j0 + c].reshape(-1).contiguous()
        sub["cache_loc"] = data["cache_loc"].view(B, L)[:, j0:j0 + c].reshape(-1).contiguous()
        sub["seq_lens"] = data["seq_lens"] + j0
        sub["cache_seqlens"] = (data["seq_lens"] + (j0 + c)).to(data["cache_seqlens"].dtype)
        sub["scheduler_metadata"] = None
        sub["config"] = dict(cfg, q_len=c)
        out[:, j0:j0 + c] = kernel_fn(sub).view(B, c, -1)
    return out



# ======================================================================================================================
# A5: sliding-window layers (decode L=1 / verify L=8) in raw CUDA C++ via NVRTC, one launch per layer: a cluster of CL
# CTAs per (sequence, kv-head group), native fp8 wgmma (decode swap-AB m64n8k32, verify m64n128k32 + RS m64n64k32),
# DSMEM record combine (st.async or cp.async.bulk), verify: pipelined 2-warpgroup tiles for large batches.
# verify bs1: query-half clusters (VH) + warp-split prologue; B>=22: 2 gather-producer warps + 2 consumer warpgroups.
# Source: muse_attention_decode/a5/{a5_v24.py, build_sub4.py}.
# ======================================================================================================================
_A5_KERNEL = r"""
#define HQ 16
#define HKV 2
#define ROWB 128
#define WIN 2048
#define SPAN (WIN / CL)
#define NW (NT / 32)
#define PROD (L == 8 && HG == 1 && (NT == 288 || NT == 320 || NT == 384))   // TSPL + NPW gather-producer warps
#define NPW (PROD ? (NT - 256) / 32 : 0)                                        // producer warps NWC .. NWC + NPW - 1
#define NWC (PROD ? 8 : NW)                     // warps that own token lists (page rows) and do the math
#define TPW (SPAN / (WSP ? 2 : NWC))
#define RPL ((TPW + 31) / 32)
#define CPR (8 * HG / 2)          // 16 B chunks of a cache row this CTA gathers (8 = both heads, 4 = one head)
#define RPI (32 / CPR)            // token rows per warp gather instruction
#ifndef VH
#define VH 0
#endif
#ifndef WSP
#define WSP 0
#endif
#if WSP && !VH
#error "WSP needs VH"
#endif
#if VH && (L != 8 || HG != 1 || (NT != 128 && NT != 256))
#error "VH: verify one-tile CTAs only (L=8, HG=1, NT=128 or 256)"
#endif
#define HLP (VH && WSP && NT == 256)   // warpgroup 1 = helper (new tokens, V^T transpose, new-token partial)
#define NSUB (VH ? 2 : 1)         // clusters per (sequence, kv-head group): VH splits the verify block in query halves
#define LQ (VH ? L / 2 : L)       // query positions per cluster
#define R (8 * LQ * HG)           // q rows of the cluster
#define ROWJ(r) (jh * LQ + ((r) / 8) % LQ)   // query position of cluster row r
#define ROWH(r) ((r) / (8 * LQ))             // kv head (within the group) of cluster row r
#define ROWS_OWN (R / CL)
#define NREC (CL + 1)
#define REC 144
#ifndef QFIRST
#define QFIRST 1
#endif
#ifndef ABL
#define ABL 0
#endif
#ifndef FM
#define FM (L == 8)
#endif
#ifndef PD
#define PD 2
#endif
#define FM8 (FM && !GCOMB && NREC <= 4 && ROWS_OWN >= 8)   // 8 lanes per row merge (TSPL CL=2: 32 rows per owner)
#ifndef FMS
#define FMS HLP
#endif
#ifndef SCB
#define SCB BULK
#endif
#ifndef HTR_DEF
#define HTR_DEF 0
#endif
#ifndef IEXP
#define IEXP (L == 8 && !VH)
#endif
#if FMS && !(HLP && ROWS_OWN == 2 && NW == 8)
#error "FMS: HLP (2 owned rows, 8 warps) only"
#endif
#define NRI8 ((ROWS_OWN + 4 * NW - 1) / (4 * NW))         // FM8 row iterations per warp
#define QKV_STRIDE ((2 * HQ + 2 * HKV) * 64)
#define FULL 0xffffffffu
#define NTILE (SPAN / 128)        // verify: 128-token wgmma tiles per CTA
#define TSPL (L == 8 && HG == 1 && (NT == 256 || PROD) && NTILE >= 2)
#if PROD && !TSPL
#error "PROD needs TSPL (>= 2 tiles per CTA)"
#endif
#define RB (HG == 2 ? 128 : 64)   // smem bytes per token row (K/V tiles, verify Q tile): HG = 1 keeps only its head (SW64)
#define TILEB (128 * RB)          // bytes of one 128-token tile
#define NH64 (SPAN / 64)          // decode: m64 token tiles per CTA
#ifndef SHQV
#define SHQV 0
#endif
// SHQV (verify one-tile clusters, non-PDL order): the Q tile is built once per cluster and broadcast by st.async
#define SHQV_ON (SHQV && L == 8 && HG == 1 && !VH && !TSPL && !GCOMB && !PDL && QFIRST && !WSP && CL >= 8 && CL <= 16)   // warp 0: <= 8 rows
#define QPC (64 / CL)              // SHQV: Q rows built per CTA (4 threads each)

// ---------------- shared memory (base 1024-aligned) ----------------
#define OFF_K 0
#define OFF_V (OFF_K + SPAN * RB)
#define OFF_Q (OFF_V + SPAN * RB)
#if L == 1
#define Q_BYTES 1024
#define OFF_P (OFF_Q + Q_BYTES)               // P^T tiles: [head][k-tile of 128 tok] [8 rows][128 B]
#define P_BYTES (2 * NTILE * 1024)
#define OFF_VT (OFF_P + P_BYTES)
#define VT_BYTES 0
#else
#define Q_BYTES (64 * RB)
#define OFF_P (OFF_Q + Q_BYTES)
#define P_BYTES 0
#define OFF_VT (OFF_P)                       // V^T: [tile][head][64 d][128 pos]
#define VT_BYTES (TSPL ? 4 * 8192 : (NTILE > 1 ? 2 : 1) * HG * 8192)
#endif
#define VT_HEAD 8192
#define OFF_RED (OFF_VT + VT_BYTES)          // decode: [NW][2 heads][8] max | sum
#define RED_BYTES (L == 1 ? NW * 2 * 8 * 4 : 0)
#define X_BYTES (TSPL ? 128 * 36 * 4 : 0)
#define OFF_X (OFF_RED + RED_BYTES)            // TSPL: warpgroup-1 partial (o[32], m0, m1, l0, l1) per thread
#define OFF_CS (OFF_X + X_BYTES)               // RoPE (cos, sin) table [L][32]
#define OFF_NEW (OFF_CS + L * 32 * 8)        // new tokens: k8 [L][128] | v8 [L][128]
#if L == 8
#define OFF_STG OFF_K                        // own records [R][REC] over the dead K/V tiles
#define OFF_RECV (OFF_NEW + 2 * L * 128)     // [NREC sender][ROWS_OWN][REC] (record CL = own new-token partial)
#else
#define OFF_STG (OFF_NEW + 2 * L * 128)      // own records [R][REC]
#define OFF_RECV (OFF_STG + R * REC)
#endif
#define OFF_BAR (OFF_RECV + NREC * ROWS_OWN * REC)
#define GSLOT_OFF (OFF_STG + ((R * REC + 127) & ~127))   // GFIN: remote slots [CL][R + ROWS_OWN][REC] over dead K/V
#define GGATE_OFF (GSLOT_OFF + CL * (R + ROWS_OWN) * REC)   // GFIN: gate rows [R][128 B]
#if GCOMB == 2
static_assert(GGATE_OFF + R * 128 <= OFF_V + SPAN * RB, "GFIN slots + gates must fit in the K/V tiles");
#endif
#define OFF_WS (OFF_BAR + 16)                  // fast merge: per-warp record weights [NW][32] f32
#define OFF_PIDX (OFF_WS + (FM ? NW * 128 : 0))     // PROD: page rows of the CTA's tokens [SPAN] (bit 31 = masked)
#define OFF_FULL (OFF_PIDX + (PROD ? SPAN * 4 : 0))  // PROD: per-tile landed mbarriers [NTILE]
#define OFF_MS (OFF_FULL + (PROD ? NTILE * 8 : 0))   // FMS: per-warp partial [8][66] f32 (o0, o1 per lane, L)
#define SMEM_BYTES (OFF_MS + (FMS ? 8 * 66 * 4 : 0))

struct Args {
  const __nv_bfloat16* qkv; const int* seq_lens; const int* pt; const long long* loc;
  uint8_t* kc; uint8_t* vc; const float* ksc; const float* vsc; const float* invf;
  __nv_bfloat16* out; int pt_stride; float qk_scale; float eps; unsigned long long* ts; int seq_guess;
  uint8_t* ws; int* cnt;
};

DEVI uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEVI uint32_t mapa(uint32_t a, uint32_t rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
DEVI void bulk_s2c(uint32_t rdst, uint32_t lsrc, uint32_t bytes, uint32_t rbar) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(rdst), "r"(lsrc), "r"(bytes), "r"(rbar) : "memory");
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_wait_cl(uint32_t a, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\n"
               "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
               "@!p bra W_%=;\n}\n" :: "r"(a), "r"(parity) : "memory");
}
DEVI void cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEVI void cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
DEVI uint32_t lds32(uint32_t addr) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr)); return v; }
DEVI void sts32(uint32_t addr, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(addr), "r"(v) : "memory"); }
DEVI void sts8(uint32_t addr, uint32_t v) { asm volatile("st.shared.u8 [%0], %1;\n" :: "r"(addr), "r"(v) : "memory"); }
#ifdef TIMELINE
DEVI uint64_t gtd(float dep) { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) : "f"(dep)); return t; }
#define STAMP(k, dep) do { if (tid == 0) a.ts[(size_t)blockIdx.x * 16 + (k)] = gtd(dep); } while (0)
#else
#define STAMP(k, dep) do {} while (0)
#endif

DEVI int swzc(int c, int row) { return HG == 2 ? (c ^ (row & 7)) : (c ^ ((row >> 1) & 3)); }
DEVI uint64_t desc_sw64(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
DEVI uint64_t desc_kv(uint32_t saddr) { return HG == 2 ? desc_sw128(saddr) : desc_sw64(saddr); }
// verify warpgroup barrier: compile-time id when there is one warpgroup (a runtime id reserves all 16 barriers,
// which caps residency at 4 CTAs/SM)
#if HG == 1
#define VSYNC(hl) asm volatile("bar.sync 1, 128;\n" ::: "memory")
#else
#define VSYNC(hl) named_sync(1 + (hl), 128)
#endif
// R-IEXP16 helpers (f16x2): cvt pair (lo, hi), fma, max, broadcast
DEVI uint32_t ie_f2h2p(float lo, float hi) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
DEVI uint32_t ie_h2fma(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DEVI uint32_t ie_h2max(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEVI uint32_t ie_f2h2(float x) { __half2 v = __float2half2_rn(x); return *(uint32_t*)&v; }
// code byte of each f16 lane = max(round(8 (s cs + b) + 56 - 0.5), 0) for b = 8 - u (FA3 offset 8): one f16x2 FMA puts
// 1536 + code into [1024, 2048) (ulp 1), the max clamps at code 0
DEVI uint32_t ie_code(uint32_t sh, uint32_t c8, uint32_t bh) { return ie_h2max(ie_h2fma(sh, c8, bh), 0x66006600u); }
DEVI float quad_sum(float x) { x += __shfl_xor_sync(FULL, x, 1); return x + __shfl_xor_sync(FULL, x, 2); }
DEVI float quad_max(float x) { x = fmaxf(x, __shfl_xor_sync(FULL, x, 1)); return fmaxf(x, __shfl_xor_sync(FULL, x, 2)); }
DEVI int page_row(const int* ptb, int tok) {
#if PAGE == 1
  return ptb[tok];
#else
  return ptb[tok / PAGE] * PAGE + (tok % PAGE);
#endif
}
// RoPE (cos, sin): fp32 angle exactly as the reference (pos.float() * inv_freq), Cody-Waite 2pi reduction, MUFU
DEVI float2 rope_cs(int pos, float f) {
  const float ang = __fmul_rn((float)pos, f);
  const float k = rintf(ang * 0.15915494309189535f);
  float r = fmaf(-k, 6.28125f, ang);
  r = fmaf(-k, 1.9353071795864769e-3f, r);
  float c, s;
  asm("cos.approx.f32 %0, %1;" : "=f"(c) : "f"(r));
  asm("sin.approx.f32 %0, %1;" : "=f"(s) : "f"(r));
  return make_float2(c, s);
}
DEVI void bf16x8_to_f(uint4 u, float* f) {
  const __nv_bfloat162* p = (const __nv_bfloat162*)&u;
#pragma unroll
  for (int e = 0; e < 4; e++) { const float2 x = __bfloat1622float2(p[e]); f[2 * e] = x.x; f[2 * e + 1] = x.y; }
}
DEVI void e4m3x4_to_f(uint32_t w, float* f) {
  uint32_t lo, hi;
  asm("{.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(lo), "=r"(hi) : "r"(w));
  const float2 x = __half22float2(*(__half2*)&lo), y = __half22float2(*(__half2*)&hi);
  f[0] = x.x; f[1] = x.y; f[2] = y.x; f[3] = y.y;
}
DEVI uint32_t h2u(float a, float b) { __half2 h = __floats2half2_rn(a, b); return *(uint32_t*)&h; }
// CTA-local token of list index i of warp w: decode contiguous slices; verify tile-major (tile t = 128 tokens, TPT per warp)
#if TSPL
#define TPT 32
#else
#define TPT (128 / (WSP ? 2 : NW))
#endif
DEVI int rmap(int w, int i) {
#if TSPL
  return 128 * (2 * (i / 32) + (w >> 2)) + 32 * (w & 3) + (i % 32);   // warpgroup w/4 owns tiles 2k + w/4
#elif L == 8
  return 128 * (i / TPT) + TPT * w + (i % TPT);
#else
  return w * TPW + i;
#endif
}
// slot of token tau (within a 32-token block) in the FA3 k order: k = 4t + i <-> token {2t, 2t+1, 8+2t, 9+2t}[i] (+16)
DEVI int slot_of(int tau) {
  const int u = tau & 15;
  return (tau & 16) | (4 * ((u & 7) >> 1)) | (2 * (u >> 3)) | (u & 1);
}

#if L == 8
// A4 transposer: V raw [128 tok][128 B] SW128 -> V^T [64 d][128 pos] SW128 per head, pos in the FA3 k order
struct Tr {
  int P[4], S[4];
  uint32_t sel0, sel1;
  DEVI void init(int h, int lane) {
    const int t = lane & 3, xl = lane >> 2, rot = xl >> 1;
    const int C = (4 * h + (xl >> 2)) ^ (2 * t);
    const int lbase = 2 * t * 128 + 4 * (xl & 3);
#pragma unroll
    for (int K = 0; K < 4; K++) P[K] = lbase + ((C ^ K) << 4);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int dd = 4 * xl + ((k + rot) & 3);
      S[k] = h * VT_HEAD + dd * 128 + 4 * t + ((dd & 7) << 4);
    }
    const int k0 = rot & 3, k1 = (rot + 1) & 3, k2 = (rot + 2) & 3, k3 = (rot + 3) & 3;
    sel0 = k0 | ((4 + k0) << 4) | (k1 << 8) | ((4 + k1) << 12);
    sel1 = k2 | ((4 + k2) << 4) | (k3 << 8) | ((4 + k3) << 12);
  }
  // HG = 1: the V raw tile has 64 B rows (SW64: chunk ^ ((row >> 1) & 3) = chunk ^ t for the rows this thread reads)
  DEVI void init64(int lane) {
    const int t = lane & 3, xl = lane >> 2, rot = xl >> 1;
    const int C = xl >> 2;
    const int lbase = 2 * t * 64 + 4 * (xl & 3);
    P[0] = lbase + ((C ^ t) << 4); P[1] = P[0];
    P[2] = lbase + (((C + 2) ^ t) << 4); P[3] = P[2];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int dd = 4 * xl + ((k + rot) & 3);
      S[k] = dd * 128 + 4 * t + ((dd & 7) << 4);
    }
    const int k0 = rot & 3, k1 = (rot + 1) & 3, k2 = (rot + 2) & 3, k3 = (rot + 3) & 3;
    sel0 = k0 | ((4 + k0) << 4) | (k1 << 8) | ((4 + k1) << 12);
    sel1 = k2 | ((4 + k2) << 4) | (k3 << 8) | ((4 + k3) << 12);
  }
  // HT: warpgroup hw transposes tokens [64 hw, 64 hw + 64): warp wi -> dim half wi & 1, k block 2 hw + (wi >> 1)
  DEVI void run_half(uint32_t vraw, uint32_t vtb, int wi, int hw) const {
    const int xh = wi & 1;
    const uint32_t PX0 = vraw + (xh ? P[2] : P[0]), PX1 = vraw + (xh ? P[3] : P[1]);
    uint32_t SS[4];
#pragma unroll
    for (int k = 0; k < 4; k++) SS[k] = vtb + S[k] + 4096 * xh;
    const int kb = 2 * hw + (wi >> 1);
#pragma unroll
    for (int half = 0; half < 2; half++) {
      uint32_t r[4];
#pragma unroll
      for (int i = 0; i < 4; i++) r[i] = lds32(((i & 1) ? PX1 : PX0) + (32 * kb + 16 * half + 8 * (i >> 1) + (i & 1)) * RB);
      const uint32_t x0 = prmt(r[0], r[1], sel0), x1 = prmt(r[0], r[1], sel1);
      const uint32_t y0 = prmt(r[2], r[3], sel0), y1 = prmt(r[2], r[3], sel1);
      const uint32_t q[4] = {prmt(x0, y0, 0x5410), prmt(x0, y0, 0x7632), prmt(x1, y1, 0x5410), prmt(x1, y1, 0x7632)};
      const uint32_t kc16 = (2 * kb + half) << 4;
#pragma unroll
      for (int k = 0; k < 4; k++) sts32(SS[k] ^ kc16, q[k]);
    }
  }
  // one head with the 4 warps of a warpgroup: warp wi -> dim half xh = wi & 1, k blocks {2(wi >> 1), 2(wi >> 1) + 1}
  DEVI void run_head(uint32_t vraw, uint32_t vtb, int wi) const {
    const int xh = wi & 1;
    const uint32_t PX0 = vraw + (xh ? P[2] : P[0]), PX1 = vraw + (xh ? P[3] : P[1]);
    uint32_t SS[4];
#pragma unroll
    for (int k = 0; k < 4; k++) SS[k] = vtb + S[k] + 4096 * xh;
#pragma unroll
    for (int it = 0; it < 4; it++) {
      const int kb = 2 * (wi >> 1) + (it & 1), half = it >> 1;
      uint32_t r[4];
#pragma unroll
      for (int i = 0; i < 4; i++) r[i] = lds32(((i & 1) ? PX1 : PX0) + (32 * kb + 16 * half + 8 * (i >> 1) + (i & 1)) * RB);
      const uint32_t x0 = prmt(r[0], r[1], sel0), x1 = prmt(r[0], r[1], sel1);
      const uint32_t y0 = prmt(r[2], r[3], sel0), y1 = prmt(r[2], r[3], sel1);
      const uint32_t q[4] = {prmt(x0, y0, 0x5410), prmt(x0, y0, 0x7632), prmt(x1, y1, 0x5410), prmt(x1, y1, 0x7632)};
      const uint32_t kc16 = (2 * kb + half) << 4;
#pragma unroll
      for (int k = 0; k < 4; k++) sts32(SS[k] ^ kc16, q[k]);
    }
  }
};
// S (64 regs, m64n128) -> fp8 A fragments of PV (16 regs), FA3 register order
DEVI void pack_p(const float* s, uint32_t* pa) {
#pragma unroll
  for (int kb = 0; kb < 4; kb++) {
    const float* x = s + 16 * kb;
    pa[4 * kb + 0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
    pa[4 * kb + 1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
    pa[4 * kb + 2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
    pa[4 * kb + 3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
  }
}
#endif

extern "C" __global__ void __launch_bounds__(NT) a5_slide(Args a) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int clid = blockIdx.x / CL;
#if GCOMB
  const int rank = blockIdx.x % CL;
#else
  const int rank = (int)cluster_rank();
#endif
  const int b = clid / ((2 / HG) * NSUB);
  const int hsel = (HG == 2) ? 0 : (clid % 2);
  const int jh = VH ? (clid / (2 / HG)) % NSUB : 0;
  const bool lastcta = rank == CL - 1;
  const int* ptb = a.pt + (size_t)b * a.pt_stride;
  // ---------------- hop 1 (and, speculatively, hop 2) ------------------------------------------------------------------
#if SPEC
  int rv[RPL];
  {
    // page indices of the window implied by the shapes (seq_guess); verified against seq below
    const int lo = max(a.seq_guess - (WIN - 1), 0), t0 = lo + rank * SPAN;
#pragma unroll
    for (int q = 0; q < RPL; q++) rv[q] = page_row(ptb, min(t0 + rmap(w, 32 * q + lane), max(a.seq_guess - 1, 0)));
  }
#endif
  const int seq = a.seq_lens[b];
  const float invf_l = a.invf[lane];
  const float ksc = *a.ksc, vsc = *a.vsc;
  STAMP(0, 0.f);
  // ---------------- loads that depend only on qkv (issued now; with PDL they move after the wait) ---------------------
#if !PDL
#define QKV_EARLY 1
#else
#define QKV_EARLY 0
#endif
  // q rows: decode: thread -> (q head row = tid >> 3 of the 16, 8 dims); verify: (head hl, row r = j*8+g, 32 dims)
#if L == 1
  constexpr int QPT = 8;
  const int qrow = tid >> 3, qd0 = (tid & 7) * 8;            // q head qrow (0..15) = kv head qrow / 8
  const int qh = qrow >> 3;
#else
  constexpr int QPT = 32;
  // WSP: threads 64..127 build the 32 valid rows (row 16 jl + g), 2 threads per row
  const int qwg = tid >> 7, qr = WSP ? 16 * (((tid - 64) >> 1) >> 3) + (((tid - 64) >> 1) & 7) : (tid & 127) >> 1, qd0 = (tid & 1) * 32;
  const int qh = hsel + qwg;                                  // kv head of this q row
#endif
  uint4 qraw[QPT / 8];
  auto load_q = [&]() {
#if L == 1
    qraw[0] = *(const uint4*)(a.qkv + (size_t)b * QKV_STRIDE + qrow * 64 + qd0);
#else
#pragma unroll
    for (int k = 0; k < 4; k++) {
#if VH
      // Q tile row qr = 16 jl + 8 pad + g: query jh*LQ + jl (pad rows stay zero)
      qraw[k] = ((qr >> 3) & 1) ? make_uint4(0u, 0u, 0u, 0u)
              : *(const uint4*)(a.qkv + (size_t)(b * L + jh * LQ + (qr >> 4)) * QKV_STRIDE + (qh * 8 + (qr & 7)) * 64 + qd0 + 8 * k);
#else
      qraw[k] = *(const uint4*)(a.qkv + (size_t)(b * L + (qr >> 3)) * QKV_STRIDE + (qh * 8 + (qr & 7)) * 64 + qd0 + 8 * k);
#endif
    }
#endif
  };
  // owner rows' gate: warp lr owns row lr (lr < ROWS_OWN, strided by NW), lane -> dims 2 lane, 2 lane + 1
  uint32_t graw[(ROWS_OWN + NW - 1) / NW];
#if FM8
  uint4 graw8[NRI8];   // FM8: row 4 w + lane / 8 (+ 4 NW i), dims 8 (lane & 7) .. + 7
#endif
  auto load_gate = [&]() {
#if FMS
    // FMS: warp 4 lr (part 0 of row lr) finishes row lr -> it holds the gate (2 dims per lane)
    if ((w & 3) == 0) {
      const int lr = w >> 2;
      const int r = rank * ROWS_OWN + lr;
      const int hh = ROWH(r), j = ROWJ(r), gg = r & 7;
      graw[0] = *(const uint32_t*)(a.qkv + ((size_t)b * L + j) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + ((hsel + hh) * 8 + gg) * 64 + 2 * lane);
    }
    return;
#endif
#if FM8
#pragma unroll
    for (int i = 0; i < NRI8; i++) {
      const int lr = 4 * w + (lane >> 3) + 4 * NW * i;
      graw8[i] = make_uint4(0u, 0u, 0u, 0u);
      if (lr < ROWS_OWN) {
        const int r = rank * ROWS_OWN + lr;
        const int hh = ROWH(r), j = ROWJ(r), gg = r & 7;
        graw8[i] = *(const uint4*)(a.qkv + ((size_t)b * L + j) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + ((hsel + hh) * 8 + gg) * 64 + 8 * (lane & 7));
      }
    }
    return;
#endif
#pragma unroll
    for (int i = 0; i < (ROWS_OWN + NW - 1) / NW; i++) {
      const int lr = w + i * NW;
      if (lr < ROWS_OWN) {
        const int r = rank * ROWS_OWN + lr;
        const int hh = ROWH(r), j = ROWJ(r), gg = r & 7;
        graw[i] = *(const uint32_t*)(a.qkv + ((size_t)b * L + j) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + ((hsel + hh) * 8 + gg) * 64 + 2 * lane);
      }
    }
  };
  // new tokens (last CTA): thread -> (token jn, head hh, 4 dims) for jn < L, 16 threads per (token, head)
  uint2 kraw = make_uint2(0u, 0u), vraw2 = make_uint2(0u, 0u);
  long long crow = 0;
  const int ntid = HLP ? tid - 128 : tid;   // HLP: the helper warpgroup handles the new tokens
  const int njn = ntid / (HG * 16), nhh = (ntid / 16) % HG, nq4 = ntid % 16;
  const bool nact = HLP ? (tid >= 128) : (tid < L * HG * 16);
  auto load_new = [&]() {
    if (nact) {
      const __nv_bfloat16* kp = a.qkv + (size_t)(b * L + njn) * QKV_STRIDE + (HQ + hsel + nhh) * 64 + 4 * nq4;
      kraw = *(const uint2*)kp;
      vraw2 = *(const uint2*)(kp + HKV * 64);
      crow = a.loc[b * L + njn];
    }
  };
  const bool qthr = WSP ? (tid >= 64 && tid < 128) : (L == 8) ? (NT <= 128 * HG || tid < 128 * HG) : (NT <= 128 || tid < 128);   // compile-time when all
#if SHQV_ON
  // SHQV: lanes < 4 QPC of warp 0 build row sq_row = rank*QPC + lane/4 (query sq_row >> 3, q head sq_row & 7), dims 16 sq_c..
  const int sq_row = rank * QPC + ((lane >> 2) & (QPC - 1)), sq_c = lane & 3;
  const bool sq_act = w == 0 && lane < 4 * QPC;
  float4 sq_f0 = make_float4(0.f, 0.f, 0.f, 0.f), sq_f1 = sq_f0;   // inv_freq of the pairs 8 sq_c .. 8 sq_c + 7
  qraw[0] = make_uint4(0u, 0u, 0u, 0u); qraw[1] = qraw[0];
  if (sq_act) {
    const __nv_bfloat16* qp = a.qkv + (size_t)(b * L + (sq_row >> 3)) * QKV_STRIDE + (hsel * 8 + (sq_row & 7)) * 64 + 16 * sq_c;
    qraw[0] = *(const uint4*)qp; qraw[1] = *(const uint4*)(qp + 8);
    sq_f0 = *(const float4*)(a.invf + 8 * sq_c); sq_f1 = *(const float4*)(a.invf + 8 * sq_c + 4);
  }
  load_gate(); load_new();
#else
  if (QKV_EARLY) { if (qthr) load_q(); load_gate(); load_new(); }
#endif
  // ---------------- hop 2: page indices (clamped, unmasked) ----------------------------------------------------------
  const int lo = max(seq - (WIN - 1), 0);
  const int t0 = lo + rank * SPAN;
#if SPEC
  if (__any_sync(FULL, seq != a.seq_guess)) {
#pragma unroll
    for (int q = 0; q < RPL; q++) rv[q] = page_row(ptb, min(t0 + rmap(w, 32 * q + lane), max(seq - 1, 0)));
  }
#else
  int rv[RPL];
#pragma unroll
  for (int q = 0; q < RPL; q++) rv[q] = page_row(ptb, min(t0 + rmap(w, 32 * q + lane), max(seq - 1, 0)));
#endif
#pragma unroll
  for (int q = 0; q < RPL; q++) {
    const int r = rmap(w, 32 * q + lane);
    if (!(t0 + r < seq && (32 * q + lane) < TPW)) rv[q] |= (int)0x80000000;
  }
  STAMP(1, (float)rv[0]);
#if PROD
  if (w < NWC) {
#pragma unroll
    for (int q = 0; q < RPL; q++)
      if (32 * q + lane < TPW) ((int*)(smem + OFF_PIDX))[rmap(w, 32 * q + lane)] = rv[q];
  }
#endif
  // gathers of list group q (32 rows per warp) into the K/V tiles; L == 8: one cp.async group per 128-token tile
#if PROD
  // producer warp: every tile in consumption order (tile t -> warpgroup t & 1), one cp.async mbarrier arrive per tile
  auto produce_all = [&]() {
    const uint32_t kb = smem_u32(smem + OFF_K), vb = smem_u32(smem + OFF_V);
    const int c = lane & 3;
    const int* pidx = (const int*)(smem + OFF_PIDX);
#pragma unroll 1
    for (int tt = w - NWC; tt < NTILE; tt += NPW) {   // producer p issues tiles p, p + NPW, ...
#pragma unroll 4
      for (int jj = 0; jj < 16; jj++) {
        const int r = 128 * tt + 8 * jj + (lane >> 2);
        const int rr = pidx[r];
        const size_t src = (size_t)(rr & 0x7fffffff) * ROWB + hsel * 64 + c * 16;
        const uint32_t off = r * RB + (swzc(c, r) << 4);
        const int sz = rr >= 0 ? 16 : 0;
        cp_async16(kb + off, a.kc + src, sz);
        cp_async16(vb + off, a.vc + src, sz);
      }
      cp_async_arrive_noinc(smem_u32(smem + OFF_FULL) + 8 * tt);
    }
  };
#endif
  auto issue_q = [&](const int q, const int rvq) {
    const uint32_t kb = smem_u32(smem + OFF_K), vb = smem_u32(smem + OFF_V);
    const int c = lane % CPR;
#pragma unroll
    for (int j = 0; j < 32 / RPI; j++) {
      const int tw = RPI * j + lane / CPR;
      const int rr = __shfl_sync(FULL, rvq, tw);
      if (32 * q + tw < TPW) {
        const int r = rmap(w, 32 * q + tw);
        const size_t src = (size_t)(rr & 0x7fffffff) * ROWB + hsel * 64 * (HG == 1) + c * 16;
        const uint32_t off = r * RB + (swzc(c, r) << 4);
        const int sz = rr >= 0 ? 16 : 0;
        cp_async16(kb + off, a.kc + src, sz);
        cp_async16(vb + off, a.vc + src, sz);
      }
#if L == 8
      if ((32 * q + RPI * (j + 1)) % TPT == 0) asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    }
  };
#if !PDL && QFIRST
  const uint32_t bar = smem_u32(smem + OFF_BAR);
#if !GCOMB
  if (tid == 0) {
    mbar_init(bar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(bar, CL * ROWS_OWN * REC);
#if SHQV_ON
    mbar_init(bar + 8, 1);   // qbar: the Q tile rows from the cluster (64 rows x RB bytes of tx)
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(bar + 8, 64 * RB);
#endif
  }
#endif
#if PROD
  if (tid == 0) {   // per-tile landed mbarriers (also without a cluster)
    for (int tt = 0; tt < NTILE; tt++) mbar_init(smem_u32(smem + OFF_FULL) + 8 * tt, 32);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
#endif
#if SHQV_ON
  // ---------------- SHQV: gathers right after the page rows; this CTA builds QPC Q rows and broadcasts them ---------
  __syncthreads();   // the mbarrier inits are visible CTA-wide (cluster-wide: fence + the split barrier)
  cl_arrive();
  const float cs = a.qk_scale * ksc;
  float qf[QPT];
  qf[0] = 0.f;
  if (w == 0) {
#if SHQV == 2
#pragma unroll
    for (int q = 0; q < RPL; q++) issue_q(q, rv[q]);
#endif
    uint32_t q8[4];
    {
      float x[16];
      bf16x8_to_f(qraw[0], x); bf16x8_to_f(qraw[1], x + 8);
      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < 16; k++) ss += x[k] * x[k];
      ss += __shfl_xor_sync(FULL, ss, 1); ss += __shfl_xor_sync(FULL, ss, 2);   // the row's 4 lanes
      const float inv = rsqrtf(ss * (1.f / 64.f) + a.eps);
      const int pos = seq + (sq_row >> 3);
      const float fq[8] = {sq_f0.x, sq_f0.y, sq_f0.z, sq_f0.w, sq_f1.x, sq_f1.y, sq_f1.z, sq_f1.w};
#pragma unroll
      for (int k = 0; k < 4; k++) {
        float y[4];
#pragma unroll
        for (int e2 = 0; e2 < 2; e2++) {
          const float2 c2 = rope_cs(pos, fq[2 * k + e2]);
          const float x0 = x[4 * k + 2 * e2] * inv, x1 = x[4 * k + 2 * e2 + 1] * inv;
          y[2 * e2] = x0 * c2.x - x1 * c2.y;
          y[2 * e2 + 1] = x0 * c2.y + x1 * c2.x;
        }
        q8[k] = pack_e4m3x4(y[0], y[1], y[2], y[3]);
      }
    }
    cl_wait();   // every CTA's qbar is initialized (warp 0 only; warps 1.. wait before the record push)
    if (sq_act) {
      const uint32_t laddr = smem_u32(smem + OFF_Q) + sq_row * RB + (swzc(sq_c, sq_row) << 4);
#pragma unroll 1
      for (int dst = 0; dst < CL; dst++)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%2, %3, %4, %5}, [%1];"
                     :: "r"(mapa(laddr, dst)), "r"(mapa(bar + 8, dst)), "r"(q8[0]), "r"(q8[1]), "r"(q8[2]), "r"(q8[3]) : "memory");
    }
#if SHQV != 2
#pragma unroll
    for (int q = 0; q < RPL; q++) issue_q(q, rv[q]);
#endif
  } else {
#pragma unroll
    for (int q = 0; q < RPL; q++) issue_q(q, rv[q]);
  }
  // RoPE table [L][32] (the new tokens' k)
  for (int i = tid; i < L * 32; i += NT) *(float2*)(smem + OFF_CS + 8 * i) = rope_cs(seq + i / 32, invf_l);
  __syncthreads();
  STAMP(2, 0.f);
#elif WSP
  // warp split: warps 0-1 issue every gather now; warps 2-3 build the RoPE table and the valid Q rows meanwhile
  if (w < 2) {
#pragma unroll
    for (int q = 0; q < RPL; q++) issue_q(q, rv[q]);
  } else if (w < 4) {   // exactly warps 2-3 (HLP: the helper warpgroup waits at the barrier below)
    for (int i = tid - 64; i < L * 32; i += 64) *(float2*)(smem + OFF_CS + 8 * i) = rope_cs(seq + i / 32, invf_l);
    named_sync(3, 64);
  }
  const float cs = a.qk_scale * ksc;
  float qf[QPT];   // fp8-rounded q (kept for the new-token partial)
  if (qthr) {
#pragma unroll
    for (int k = 0; k < QPT / 8; k++) bf16x8_to_f(qraw[k], qf + 8 * k);
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < QPT; k++) ss += qf[k] * qf[k];
#if L == 1
    ss += __shfl_xor_sync(FULL, ss, 1); ss += __shfl_xor_sync(FULL, ss, 2); ss += __shfl_xor_sync(FULL, ss, 4);
    const int jq = 0;
#else
    ss += __shfl_xor_sync(FULL, ss, 1);
    const int jq = VH ? jh * LQ + (qr >> 4) : (qr >> 3);
#endif
    const float inv = rsqrtf(ss * (1.f / 64.f) + a.eps);
    const float2* cst = (const float2*)(smem + OFF_CS) + jq * 32;
    uint32_t q8[QPT / 4];
#pragma unroll
    for (int k = 0; k < QPT / 4; k++) {
      float y[4];
#pragma unroll
      for (int e2 = 0; e2 < 2; e2++) {
        const float2 c2 = cst[(qd0 + 4 * k + 2 * e2) >> 1];
        const float x0 = qf[4 * k + 2 * e2] * inv, x1 = qf[4 * k + 2 * e2 + 1] * inv;
        y[2 * e2] = x0 * c2.x - x1 * c2.y;
        y[2 * e2 + 1] = x0 * c2.y + x1 * c2.x;
      }
      q8[k] = pack_e4m3x4(y[0], y[1], y[2], y[3]);
      e4m3x4_to_f(q8[k], qf + 4 * k);
    }
#if L == 1
    // Q^T tile row = q head within its kv head (qrow & 7), bytes 64 * kvh + dims
    {
      const int row = qrow & 7, chunk = 4 * qh + (qd0 >> 4);
      const uint32_t addr = smem_u32(smem + OFF_Q) + row * 128 + ((chunk ^ (row & 7)) << 4) + (qd0 & 15);
      asm volatile("st.shared.v2.u32 [%0], {%1, %2};" :: "r"(addr), "r"(q8[0]), "r"(q8[1]) : "memory");
    }
#else
    {
      const int row = qr;
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const int chunk = 4 * qh * (HG == 2 ? 1 : 0) + (qd0 >> 4) + k;
        const uint32_t addr = smem_u32(smem + OFF_Q) + row * RB + (swzc(chunk, row) << 4);
        asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(addr), "r"(q8[4 * k]), "r"(q8[4 * k + 1]), "r"(q8[4 * k + 2]), "r"(q8[4 * k + 3]) : "memory");
      }
    }
#endif
  }
  __syncthreads();   // mbarrier init + RoPE table + Q tile visible
#if !GCOMB
  cl_arrive();
#endif
  STAMP(2, 0.f);
#else
  // RoPE table [L][32] of this sequence's positions (seq + j)
  for (int i = tid; i < L * 32; i += NT) *(float2*)(smem + OFF_CS + 8 * i) = rope_cs(seq + i / 32, invf_l);
  const float cs = a.qk_scale * ksc;
  __syncthreads();   // mbarrier init + RoPE table visible
#if !GCOMB
  cl_arrive();
#endif
  // ---------------- q: rmsnorm + RoPE -> fp8 Q tile (decode: Q^T [8 rows][128 B]; verify: Q [64 rows][128 B]) ---------
  float qf[QPT];   // fp8-rounded q (kept for the new-token partial)
  if (qthr) {
#pragma unroll
    for (int k = 0; k < QPT / 8; k++) bf16x8_to_f(qraw[k], qf + 8 * k);
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < QPT; k++) ss += qf[k] * qf[k];
#if L == 1
    ss += __shfl_xor_sync(FULL, ss, 1); ss += __shfl_xor_sync(FULL, ss, 2); ss += __shfl_xor_sync(FULL, ss, 4);
    const int jq = 0;
#else
    ss += __shfl_xor_sync(FULL, ss, 1);
    const int jq = VH ? jh * LQ + (qr >> 4) : (qr >> 3);
#endif
    const float inv = rsqrtf(ss * (1.f / 64.f) + a.eps);
    const float2* cst = (const float2*)(smem + OFF_CS) + jq * 32;
    uint32_t q8[QPT / 4];
#pragma unroll
    for (int k = 0; k < QPT / 4; k++) {
      float y[4];
#pragma unroll
      for (int e2 = 0; e2 < 2; e2++) {
        const float2 c2 = cst[(qd0 + 4 * k + 2 * e2) >> 1];
        const float x0 = qf[4 * k + 2 * e2] * inv, x1 = qf[4 * k + 2 * e2 + 1] * inv;
        y[2 * e2] = x0 * c2.x - x1 * c2.y;
        y[2 * e2 + 1] = x0 * c2.y + x1 * c2.x;
      }
      q8[k] = pack_e4m3x4(y[0], y[1], y[2], y[3]);
      e4m3x4_to_f(q8[k], qf + 4 * k);
    }
#if L == 1
    // Q^T tile row = q head within its kv head (qrow & 7), bytes 64 * kvh + dims
    {
      const int row = qrow & 7, chunk = 4 * qh + (qd0 >> 4);
      const uint32_t addr = smem_u32(smem + OFF_Q) + row * 128 + ((chunk ^ (row & 7)) << 4) + (qd0 & 15);
      asm volatile("st.shared.v2.u32 [%0], {%1, %2};" :: "r"(addr), "r"(q8[0]), "r"(q8[1]) : "memory");
    }
#else
    {
      const int row = qr;
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const int chunk = 4 * qh * (HG == 2 ? 1 : 0) + (qd0 >> 4) + k;
        const uint32_t addr = smem_u32(smem + OFF_Q) + row * RB + (swzc(chunk, row) << 4);
        asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(addr), "r"(q8[4 * k]), "r"(q8[4 * k + 1]), "r"(q8[4 * k + 2]), "r"(q8[4 * k + 3]) : "memory");
      }
    }
#endif
  }
  // ---------------- hop 3: cp.async gathers into 128 B-row SW128 tiles (HG = 1 fills its head's half) --------------
  {
#if PROD
    if (w >= NWC) produce_all();
#else
#pragma unroll
    for (int q = 0; q < RPL; q++) {
      if (TSPL && q >= PD) break;   // PIPEVERIFY: the rest is issued inside the consume loop
      if (WSP && w >= 2) break;     // WSP: only warps 0-1 own token lists
      issue_q(q, rv[q]);
    }
#endif
#if L == 1
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
  }
  STAMP(2, 0.f);
#endif   // WSP
#else
  // ---------------- hop 3: cp.async gathers into 128 B-row SW128 tiles (HG = 1 fills its head's half) --------------
  {
#if PROD
    // PDL order: the producer starts after the barrier below (page rows and mbarrier inits visible)
#else
#pragma unroll
    for (int q = 0; q < RPL; q++) {
      if (TSPL && q >= PD) break;   // PIPEVERIFY: the rest is issued inside the consume loop
      if (WSP && w >= 2) break;     // WSP: only warps 0-1 own token lists
      issue_q(q, rv[q]);
    }
#endif
#if L == 1
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
  }
  STAMP(2, 0.f);
  const uint32_t bar = smem_u32(smem + OFF_BAR);
#if !GCOMB
  if (tid == 0) {
    mbar_init(bar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(bar, CL * ROWS_OWN * REC);
  }
#endif
#if PROD
  if (tid == 0) {   // per-tile landed mbarriers (also without a cluster)
    for (int tt = 0; tt < NTILE; tt++) mbar_init(smem_u32(smem + OFF_FULL) + 8 * tt, 32);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
#endif
  // RoPE table [L][32] of this sequence's positions (seq + j)
  for (int i = tid; i < L * 32; i += NT) *(float2*)(smem + OFF_CS + 8 * i) = rope_cs(seq + i / 32, invf_l);
#if PDL
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (qthr) load_q();
  load_gate(); load_new();
#endif
  const float cs = a.qk_scale * ksc;
  __syncthreads();   // mbarrier init + RoPE table visible
#if !GCOMB
  cl_arrive();
#endif
#if PROD
  if (w >= NWC) produce_all();
#endif
  // ---------------- q: rmsnorm + RoPE -> fp8 Q tile (decode: Q^T [8 rows][128 B]; verify: Q [64 rows][128 B]) ---------
  float qf[QPT];   // fp8-rounded q (kept for the new-token partial)
  if (qthr) {
#pragma unroll
    for (int k = 0; k < QPT / 8; k++) bf16x8_to_f(qraw[k], qf + 8 * k);
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < QPT; k++) ss += qf[k] * qf[k];
#if L == 1
    ss += __shfl_xor_sync(FULL, ss, 1); ss += __shfl_xor_sync(FULL, ss, 2); ss += __shfl_xor_sync(FULL, ss, 4);
    const int jq = 0;
#else
    ss += __shfl_xor_sync(FULL, ss, 1);
    const int jq = VH ? jh * LQ + (qr >> 4) : (qr >> 3);
#endif
    const float inv = rsqrtf(ss * (1.f / 64.f) + a.eps);
    const float2* cst = (const float2*)(smem + OFF_CS) + jq * 32;
    uint32_t q8[QPT / 4];
#pragma unroll
    for (int k = 0; k < QPT / 4; k++) {
      float y[4];
#pragma unroll
      for (int e2 = 0; e2 < 2; e2++) {
        const float2 c2 = cst[(qd0 + 4 * k + 2 * e2) >> 1];
        const float x0 = qf[4 * k + 2 * e2] * inv, x1 = qf[4 * k + 2 * e2 + 1] * inv;
        y[2 * e2] = x0 * c2.x - x1 * c2.y;
        y[2 * e2 + 1] = x0 * c2.y + x1 * c2.x;
      }
      q8[k] = pack_e4m3x4(y[0], y[1], y[2], y[3]);
      e4m3x4_to_f(q8[k], qf + 4 * k);
    }
#if L == 1
    // Q^T tile row = q head within its kv head (qrow & 7), bytes 64 * kvh + dims
    {
      const int row = qrow & 7, chunk = 4 * qh + (qd0 >> 4);
      const uint32_t addr = smem_u32(smem + OFF_Q) + row * 128 + ((chunk ^ (row & 7)) << 4) + (qd0 & 15);
      asm volatile("st.shared.v2.u32 [%0], {%1, %2};" :: "r"(addr), "r"(q8[0]), "r"(q8[1]) : "memory");
    }
#else
    {
      const int row = qr;
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const int chunk = 4 * qh * (HG == 2 ? 1 : 0) + (qd0 >> 4) + k;
        const uint32_t addr = smem_u32(smem + OFF_Q) + row * RB + (swzc(chunk, row) << 4);
        asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(addr), "r"(q8[4 * k]), "r"(q8[4 * k + 1]), "r"(q8[4 * k + 2]), "r"(q8[4 * k + 3]) : "memory");
      }
    }
#endif
  }
#endif
  // ---------------- new tokens (every CTA; the last one stores the cache rows): rmsnorm k + RoPE -> fp8 -> smem -------
  {
    if (nact) {
      float kx[4], vx[4];
      {
        const __nv_bfloat162* k2 = (const __nv_bfloat162*)&kraw;
        const __nv_bfloat162* v2 = (const __nv_bfloat162*)&vraw2;
        float2 x = __bfloat1622float2(k2[0]), y = __bfloat1622float2(k2[1]);
        kx[0] = x.x; kx[1] = x.y; kx[2] = y.x; kx[3] = y.y;
        x = __bfloat1622float2(v2[0]); y = __bfloat1622float2(v2[1]);
        vx[0] = x.x; vx[1] = x.y; vx[2] = y.x; vx[3] = y.y;
      }
      float ss = kx[0] * kx[0] + kx[1] * kx[1] + kx[2] * kx[2] + kx[3] * kx[3];
      ss += __shfl_xor_sync(FULL, ss, 1); ss += __shfl_xor_sync(FULL, ss, 2);
      ss += __shfl_xor_sync(FULL, ss, 4); ss += __shfl_xor_sync(FULL, ss, 8);
      const float inv = rsqrtf(ss * (1.f / 64.f) + a.eps);
      const float ik = 1.f / ksc, iv = 1.f / vsc;
      const float2* cst = (const float2*)(smem + OFF_CS) + njn * 32;
      float y[4];
#pragma unroll
      for (int e2 = 0; e2 < 2; e2++) {
        const float2 c2 = cst[2 * nq4 + e2];
        const float x0 = kx[2 * e2] * inv, x1 = kx[2 * e2 + 1] * inv;
        y[2 * e2] = (x0 * c2.x - x1 * c2.y) * ik;
        y[2 * e2 + 1] = (x0 * c2.y + x1 * c2.x) * ik;
      }
      const uint32_t k8 = pack_e4m3x4(y[0], y[1], y[2], y[3]);
      const uint32_t v8 = pack_e4m3x4(vx[0] * iv, vx[1] * iv, vx[2] * iv, vx[3] * iv);
      const int kvh = hsel + nhh;
      if (lastcta && jh == 0) {
        *(uint32_t*)(a.kc + crow * ROWB + kvh * 64 + 4 * nq4) = k8;
        *(uint32_t*)(a.vc + crow * ROWB + kvh * 64 + 4 * nq4) = v8;
      }
      *(uint32_t*)(smem + OFF_NEW + njn * 128 + kvh * 64 + 4 * nq4) = k8;
      *(uint32_t*)(smem + OFF_NEW + L * 128 + njn * 128 + kvh * 64 + 4 * nq4) = v8;
    }
  }
  fence_async_smem();   // Q tile (generic writes) -> wgmma (async proxy)
#if PROD
  if (w < NWC) named_sync(3, NWC * 32);   // consumers only: the producer warp may still be issuing gathers
#elif HLP
  if (w >= 4) named_sync(4, 128);          // helper: its new-token k8/v8 visible inside warpgroup 1 (Q tile: barrier above)
#else
  __syncthreads();
#endif
  STAMP(3, qf[0]);
#if IEXP && L == 8
  static_assert((OFF_CS & 1023) == 0 && L * 32 * 8 >= 2048, "IEXP ones tiles need a 1024-aligned 2 KB RoPE table");
#endif
#if IEXP && L == 8 && !HLP
  // ones tile(s) [8][128] e4m3 1.0 for the row-sum wgmma, over the dead RoPE table: TSPL one copy per consumer warpgroup
  // (each warpgroup orders its own copy with its named barrier), else one copy (ordered by the tile loop's barrier)
#if TSPL
  if (w < NWC && (tid & 127) < 64) *(uint4*)(smem + OFF_CS + 1024 * (w >> 2) + 16 * (tid & 127)) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
#else
  if (tid < 64) *(uint4*)(smem + OFF_CS + 16 * tid) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
#endif
  fence_async_smem();
#endif
#if SHQV_ON
  mbar_wait_cl(smem_u32(smem + OFF_BAR) + 8, 0);   // all 64 Q rows arrived (st.async from the cluster)
  fence_async_smem();                                // ... and visible to wgmma
#endif
#if !HLP
  // ---------------- new-token partial of this CTA's OWNED rows: TPRN threads per row (DPT dims each), local record CL
  {
    constexpr int TPR0 = NT / ROWS_OWN;
    constexpr int TPRN = TPR0 >= 32 ? 32 : (TPR0 >= 16 ? 16 : (TPR0 >= 8 ? 8 : (TPR0 >= 4 ? 4 : 2)));
    constexpr int DPT = 64 / TPRN;
#pragma unroll 1
    for (int it0 = 0; it0 < ROWS_OWN * TPRN; it0 += NT) {
      const int it = it0 + tid;
      const bool act = it < ROWS_OWN * TPRN;
      const int lr = act ? it / TPRN : 0, sub = it % TPRN, d0 = sub * DPT;
      const int r = rank * ROWS_OWN + lr;
      const int hh = ROWH(r), j = ROWJ(r), gg = r & 7;
      const int kvh = hsel + hh;
      const int qrow_s = (L == 1) ? gg : (VH ? 16 * ((r / 8) % LQ) + gg : j * 8 + gg);
      const int qrb = (L == 1) ? 128 : RB;
      float qv[DPT];
#pragma unroll
      for (int c4 = 0; c4 < DPT; c4 += 2) {
        const int d = d0 + c4;
        const int ch = (L == 1 ? 4 * kvh : 4 * kvh * (HG == 2 ? 1 : 0)) + (d >> 4);
        const uint32_t qw = *(const uint16_t*)(smem + OFF_Q + qrow_s * qrb + (((L == 1) ? (ch ^ (qrow_s & 7)) : swzc(ch, qrow_s)) << 4) + (d & 15));
        float f4[4];
        e4m3x4_to_f(qw, f4);
        qv[c4] = f4[0]; qv[c4 + 1] = f4[1];
      }
      float sk[L];
#pragma unroll
      for (int jn = 0; jn < L; jn++) {
        float acc = 0.f;
#pragma unroll
        for (int c4 = 0; c4 < DPT; c4 += 2) {
          float kf[4];
          e4m3x4_to_f(*(const uint16_t*)(smem + OFF_NEW + jn * 128 + kvh * 64 + d0 + c4), kf);
          acc += qv[c4] * kf[0] + qv[c4 + 1] * kf[1];
        }
        sk[jn] = acc;
      }
#pragma unroll
      for (int off = 1; off < TPRN; off <<= 1)
#pragma unroll
        for (int jn = 0; jn < L; jn++) sk[jn] += __shfl_xor_sync(FULL, sk[jn], off);
      float mx = -INFINITY;
#pragma unroll
      for (int jn = 0; jn < L; jn++) { sk[jn] = (jn <= j) ? sk[jn] * cs : -INFINITY; mx = fmaxf(mx, sk[jn]); }
      float lsum = 0.f, o[DPT];
#pragma unroll
      for (int e = 0; e < DPT; e++) o[e] = 0.f;
#pragma unroll
      for (int jn = 0; jn < L; jn++) {
        const float pp = ex2(sk[jn] - mx);
        lsum += pp;
#pragma unroll
        for (int c4 = 0; c4 < DPT; c4 += 2) {
          float vf[4];
          e4m3x4_to_f(*(const uint16_t*)(smem + OFF_NEW + L * 128 + jn * 128 + kvh * 64 + d0 + c4), vf);
          o[c4] = fmaf(pp, vf[0], o[c4]); o[c4 + 1] = fmaf(pp, vf[1], o[c4 + 1]);
        }
      }
      if (act) {
        const float il = 1.f / lsum;
        uint8_t* rec = smem + OFF_RECV + (CL * ROWS_OWN + lr) * REC;
#if GCOMB == 2
        // GFIN: also straight into this CTA's global slot (new-token area): drained long before the ticket
        uint8_t* grec = a.ws + (((size_t)clid * CL + rank) * (R + ROWS_OWN) + R + lr) * REC;
#endif
#pragma unroll
        for (int c4 = 0; c4 < DPT; c4 += 2) {
          const uint32_t hv = h2u(o[c4] * il, o[c4 + 1] * il);
          *(uint32_t*)(rec + 2 * (d0 + c4)) = hv;
#if GCOMB == 2
          *(uint32_t*)(grec + 2 * (d0 + c4)) = hv;
#endif
        }
        if (sub == 0) {
          *(float4*)(rec + 128) = make_float4(mx, lsum, 0.f, 0.f);
#if GCOMB == 2
          *(float4*)(grec + 128) = make_float4(mx, lsum, 0.f, 0.f);
#endif
        }
      }
    }
  }
#endif
  // ---------------- wait for this CTA's rows (verify: per tile, in the tile loop) ---------------------------------------
#if L == 1
  asm volatile("cp.async.wait_all;\n" ::: "memory");
  __syncthreads();
#endif
  STAMP(4, 0.f);
#if L == 1
  // ======================= decode: swap-AB wgmma, warpgroup h = kv head h ================================================
  {
    const int h = w >> 2, wi = w & 3;
    float st[NH64][4];
    wg_fence();
#pragma unroll
    for (int th = 0; th < NH64; th++) {
      const uint32_t ka = smem_u32(smem + OFF_K) + th * 8192 + 64 * h;
      const uint32_t qa = smem_u32(smem + OFF_Q) + 64 * h;
      wgmma_m64n8k32_ss(st[th], desc_sw128(ka), desc_sw128(qa), 0);
      wgmma_m64n8k32_ss(st[th], desc_sw128(ka + 32), desc_sw128(qa + 32), 1);
    }
    wg_commit();
    // V^T A-fragments (RS operand): warp wi covers dims 16 wi .. +15 of head h (row g <-> dim 16wi+2g, g+8 <-> +1)
    uint32_t va[SPAN / 32][4];
#pragma unroll
    for (int kb = 0; kb < SPAN / 32; kb++) {
      const int tok = 32 * kb + 8 * (lane >> 3) + (lane & 7);
      const int ci = 4 * h + wi;
      uint32_t r0, r1, r2, r3;
      ldsm_x4_t(smem_u32(smem + OFF_V) + tok * 128 + ((ci ^ (tok & 7)) << 4), r0, r1, r2, r3);
      va[kb][0] = prmt(r0, r1, 0x6420); va[kb][1] = prmt(r0, r1, 0x7531);
      va[kb][2] = prmt(r2, r3, 0x6420); va[kb][3] = prmt(r2, r3, 0x7531);
    }
    wg_wait<0>();
#pragma unroll
    for (int th = 0; th < NH64; th++) fence_regs4(st[th]);
    STAMP(8, st[0][0] + st[NH64 - 1][3]);
    // mask: token tok = 64 th + 16 wi + g (+8): position t0 + tok must be < seq
    if (t0 + SPAN > seq) {
#pragma unroll
      for (int th = 0; th < NH64; th++) {
        const int p = t0 + 64 * th + 16 * wi + g;
        if (p >= seq) { st[th][0] = -INFINITY; st[th][1] = -INFINITY; }
        if (p + 8 >= seq) { st[th][2] = -INFINITY; st[th][3] = -INFINITY; }
      }
    }
    float* rmax = (float*)(smem + OFF_RED);
    float* rsum = rmax + NW * 8;
    float mh[2];
#pragma unroll
    for (int e = 0; e < 2; e++) {
      float x = -INFINITY;
#pragma unroll
      for (int th = 0; th < NH64; th++) x = fmaxf(x, fmaxf(st[th][e], st[th][2 + e]));
      x = fmaxf(x, __shfl_xor_sync(FULL, x, 4)); x = fmaxf(x, __shfl_xor_sync(FULL, x, 8));
      x = fmaxf(x, __shfl_xor_sync(FULL, x, 16));
      mh[e] = x;
    }
    if (g == 0) { rmax[w * 8 + 2 * t] = mh[0]; rmax[w * 8 + 2 * t + 1] = mh[1]; }
    named_sync(1 + h, 128);
#pragma unroll
    for (int e = 0; e < 2; e++) {
      float x = rmax[(4 * h) * 8 + 2 * t + e];
#pragma unroll
      for (int ww = 1; ww < 4; ww++) x = fmaxf(x, rmax[(4 * h + ww) * 8 + 2 * t + e]);
      mh[e] = x * cs;      // log2 units
    }
    STAMP(9, mh[0] + mh[1]);
    float lh[2] = {0.f, 0.f};
#pragma unroll
    for (int th = 0; th < NH64; th++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int j = 2 * t + (e & 1);
        const float mu = mh[e & 1] == -INFINITY ? 0.f : mh[e & 1];
        const float p = ex2(fmaf(st[th][e], cs, 8.f - mu));
        lh[e & 1] += p;
        const int tok = 64 * th + 16 * wi + g + 8 * (e >> 1);
        const int kt = tok >> 7, tl = tok & 127;
        const int slot = (tl & ~31) | slot_of(tl & 31);
        const uint32_t pb = smem_u32(smem + OFF_P) + (h * NTILE + kt) * 1024;
        sts8(pb + j * 128 + ((((slot >> 4) ^ (j & 7)) << 4) | (slot & 15)), pack_e4m3x2(p, 0.f) & 0xffu);
      }
#pragma unroll
    for (int e = 0; e < 2; e++) {
      float x = lh[e];
      x += __shfl_xor_sync(FULL, x, 4); x += __shfl_xor_sync(FULL, x, 8); x += __shfl_xor_sync(FULL, x, 16);
      if (g == 0) rsum[w * 8 + 2 * t + e] = x;
    }
    fence_async_smem();   // P^T generic stores -> wgmma
    named_sync(1 + h, 128);
    float lsum[2];
#pragma unroll
    for (int e = 0; e < 2; e++) {
      float x = 0.f;
#pragma unroll
      for (int ww = 0; ww < 4; ww++) x += rsum[(4 * h + ww) * 8 + 2 * t + e];
      lsum[e] = x;
    }
    STAMP(10, lsum[0] + lsum[1]);
    float o[4] = {0.f, 0.f, 0.f, 0.f};
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < SPAN / 32; kb++) {
      const uint32_t pb = smem_u32(smem + OFF_P) + (h * NTILE + (kb >> 2)) * 1024 + 32 * (kb & 3);
      wgmma_m64n8k32_rs(o, va[kb], desc_sw128(pb), kb > 0);
    }
    wg_commit();
    wg_wait<0>();
    fence_regs4(o);
    STAMP(5, o[0]);
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const int j = 2 * t + e;
      const float il = lsum[e] > 0.f ? 1.f / lsum[e] : 0.f;
      uint8_t* rec = smem + OFF_STG + (8 * h + j) * REC;
      *(uint32_t*)(rec + 2 * (16 * wi + 2 * g)) = h2u(o[e] * il, o[2 + e] * il);
      if (wi == 0 && g == 0) *(float4*)(rec + 128) = make_float4(mh[e], lsum[e] * (1.f / 256.f), 0.f, 0.f);
    }
  }
#else
#if TSPL
  // ======================= verify, one head, 2 warpgroups x alternate tiles (each its own gathers), smem merge ======
  {
    const int wg = w >> 2, wi = w & 3;
    const uint32_t qa = smem_u32(smem + OFF_Q);
    const int j0 = 2 * wi, j1 = 2 * wi + 1;
    const int lim0 = seq + j0 - (WIN - 1), lim1 = seq + j1 - (WIN - 1);
    Tr tr;
    tr.init64(lane);
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    float o[32];
#pragma unroll
    for (int e = 0; e < 32; e++) o[e] = 0.f;
    constexpr int NK = NTILE / 2;
#pragma unroll 1
    for (int k = 0; k < ((PROD && w >= NWC) ? 0 : NK); k++) {   // the producer warp has no tiles to consume
      const int tile = 2 * k + wg;
#if PROD
      mbar_wait(smem_u32(smem + OFF_FULL) + 8 * tile, 0);   // the producer's cp.asyncs of this tile have landed
#else
      if (k + PD < NK) {   // PIPEVERIFY: own tile k + PD goes out before tile k is consumed
        int rq = rv[0];
#pragma unroll
        for (int i = 1; i < RPL; i++) if (i == k + PD) rq = rv[i];
        issue_q(k + PD, rq);
      }
      switch (min(NK - 1 - k, PD)) {   // groups committed so far: min(NK, k + PD + 1); tile k's is complete
        case 0: asm volatile("cp.async.wait_group 0;\n" ::: "memory"); break;
        case 1: asm volatile("cp.async.wait_group 1;\n" ::: "memory"); break;
        case 2: asm volatile("cp.async.wait_group 2;\n" ::: "memory"); break;
        default: asm volatile("cp.async.wait_group 3;\n" ::: "memory"); break;
      }
#endif
      fence_async_smem();
      named_sync(1 + wg, 128);
      float s[64];
      const uint32_t ka = smem_u32(smem + OFF_K) + tile * TILEB;
      wg_fence();
      wgmma_m64n128k32_ss(s, desc_kv(qa), desc_kv(ka), 0);
      wgmma_m64n128k32_ss(s, desc_kv(qa + 32), desc_kv(ka + 32), 1);
      wg_commit();
      const uint32_t vtb = smem_u32(smem + OFF_VT) + (wg * 2 + (k & 1)) * VT_HEAD;
      tr.run_head(smem_u32(smem + OFF_V) + tile * TILEB, vtb, wi);
      fence_async_smem();
      named_sync(1 + wg, 128);
      wg_wait<0>();
      fence_regs64(s);
      const int pos0 = t0 + 128 * tile;
      if (pos0 + 128 > seq || pos0 < seq + (L - 1) - (WIN - 1)) {
#pragma unroll
        for (int jb = 0; jb < 16; jb++)
#pragma unroll
          for (int e = 0; e < 2; e++) {
            const int p = pos0 + 8 * jb + 2 * t + e;
            if (p >= seq || p < lim0) s[4 * jb + e] = -INFINITY;
            if (p >= seq || p < lim1) s[4 * jb + 2 + e] = -INFINITY;
          }
      }
      float xa[4], xb[4];
#pragma unroll
      for (int q = 0; q < 4; q++) { xa[q] = fmaxf(s[16 * q], s[16 * q + 1]); xb[q] = fmaxf(s[16 * q + 2], s[16 * q + 3]); }
#pragma unroll
      for (int jb = 1; jb < 4; jb++)
#pragma unroll
        for (int q = 0; q < 4; q++) {
          xa[q] = fmaxf(xa[q], fmaxf(s[16 * q + 4 * jb], s[16 * q + 4 * jb + 1]));
          xb[q] = fmaxf(xb[q], fmaxf(s[16 * q + 4 * jb + 2], s[16 * q + 4 * jb + 3]));
        }
      const float x0 = quad_max(fmaxf(fmaxf(xa[0], xa[1]), fmaxf(xa[2], xa[3]))) * cs;
      const float x1 = quad_max(fmaxf(fmaxf(xb[0], xb[1]), fmaxf(xb[2], xb[3]))) * cs;
      const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
      const float u0 = n0 == -INFINITY ? 0.f : n0, u1 = n1 == -INFINITY ? 0.f : n1;
      const float al0 = ex2(m0 - u0), al1 = ex2(m1 - u1);
      m0 = n0; m1 = n1;
      const float b0 = 8.f - u0, b1 = 8.f - u1;
      uint32_t pa[16];
#if IEXP
      {
        const uint32_t c8 = ie_f2h2(8.f * cs);
        const uint32_t bh0 = ie_f2h2(8.f * b0 + 56.f + 1536.f - 0.5f), bh1 = ie_f2h2(8.f * b1 + 56.f + 1536.f - 0.5f);
        uint32_t hs[32];
#pragma unroll
        for (int jb = 0; jb < 16; jb++) {
          hs[2 * jb] = ie_code(ie_f2h2p(s[4 * jb], s[4 * jb + 1]), c8, bh0);
          hs[2 * jb + 1] = ie_code(ie_f2h2p(s[4 * jb + 2], s[4 * jb + 3]), c8, bh1);
        }
#pragma unroll
        for (int kb = 0; kb < 4; kb++) {
          const uint32_t* x = hs + 8 * kb;
          pa[4 * kb + 0] = prmt(x[0], x[2], 0x6420u); pa[4 * kb + 1] = prmt(x[1], x[3], 0x6420u);
          pa[4 * kb + 2] = prmt(x[4], x[6], 0x6420u); pa[4 * kb + 3] = prmt(x[5], x[7], 0x6420u);
        }
      }
#else
      float ra[4] = {0.f, 0.f, 0.f, 0.f}, rb[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int jb = 0; jb < 16; jb++) {
        s[4 * jb] = ex2(fmaf(s[4 * jb], cs, b0));
        s[4 * jb + 1] = ex2(fmaf(s[4 * jb + 1], cs, b0));
        s[4 * jb + 2] = ex2(fmaf(s[4 * jb + 2], cs, b1));
        s[4 * jb + 3] = ex2(fmaf(s[4 * jb + 3], cs, b1));
        ra[jb & 3] += s[4 * jb] + s[4 * jb + 1];
        rb[jb & 3] += s[4 * jb + 2] + s[4 * jb + 3];
      }
      l0 = fmaf(l0, al0, (ra[0] + ra[1]) + (ra[2] + ra[3]));
      l1 = fmaf(l1, al1, (rb[0] + rb[1]) + (rb[2] + rb[3]));
      pack_p(s, pa);
#endif
      float ot[32];
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 4; kb++) wgmma_m64n64k32_rs(ot, pa + 4 * kb, desc_sw128(vtb + 32 * kb), kb > 0);
#if IEXP
      float lt[4];
#pragma unroll
      for (int kb = 0; kb < 4; kb++) wgmma_m64n8k32_rs(lt, pa + 4 * kb, desc_sw128(smem_u32(smem + OFF_CS) + 1024 * wg), kb > 0);
#endif
      wg_commit();
      wg_wait<0>();
      fence_regs32(ot);
      fence_uregs16(pa);
#if IEXP
      fence_regs4(lt);
      l0 = fmaf(l0, al0, lt[0]); l1 = fmaf(l1, al1, lt[2]);   // exact row sums of the quantized P (ones column)
#endif
#pragma unroll
      for (int e = 0; e < 32; e += 4) {
        o[e] = fmaf(o[e], al0, ot[e]); o[e + 1] = fmaf(o[e + 1], al0, ot[e + 1]);
        o[e + 2] = fmaf(o[e + 2], al1, ot[e + 2]); o[e + 3] = fmaf(o[e + 3], al1, ot[e + 3]);
      }
    }
#if !IEXP
    l0 = quad_sum(l0); l1 = quad_sum(l1);
#endif
    STAMP(5, o[0]);
    __syncthreads();   // both warpgroups are done with K/V (records overwrite them) and with their tiles
    float* xp = (float*)(smem + OFF_X) + (tid & 127) * 36;
    if (wg == 1) {
#pragma unroll
      for (int e = 0; e < 32; e += 4) *(float4*)(xp + e) = make_float4(o[e], o[e + 1], o[e + 2], o[e + 3]);
      *(float4*)(xp + 32) = make_float4(m0, m1, l0, l1);
    }
    __syncthreads();
    if (wg == 0) {
      const float4 ml = *(const float4*)(xp + 32);
      const float M0 = fmaxf(m0, ml.x), M1 = fmaxf(m1, ml.y);
      const float V0 = M0 == -INFINITY ? 0.f : M0, V1 = M1 == -INFINITY ? 0.f : M1;
      const float a0 = ex2(m0 - V0), c0 = ex2(ml.x - V0), a1 = ex2(m1 - V1), c1 = ex2(ml.y - V1);
#pragma unroll
      for (int e = 0; e < 32; e += 4) {
        const float4 x = *(const float4*)(xp + e);
        o[e] = o[e] * a0 + x.x * c0; o[e + 1] = o[e + 1] * a0 + x.y * c0;
        o[e + 2] = o[e + 2] * a1 + x.z * c1; o[e + 3] = o[e + 3] * a1 + x.w * c1;
      }
      const float L0 = l0 * a0 + ml.z * c0, L1 = l1 * a1 + ml.w * c1;
      const float i0 = L0 > 0.f ? 1.f / L0 : 0.f, i1 = L1 > 0.f ? 1.f / L1 : 0.f;
      uint8_t* recA = smem + OFF_STG + (j0 * 8 + g) * REC;
      uint8_t* recB = smem + OFF_STG + (j1 * 8 + g) * REC;
#pragma unroll
      for (int nb = 0; nb < 8; nb++) {
        *(uint32_t*)(recA + 2 * (8 * nb + 2 * t)) = h2u(o[4 * nb] * i0, o[4 * nb + 1] * i0);
        *(uint32_t*)(recB + 2 * (8 * nb + 2 * t)) = h2u(o[4 * nb + 2] * i1, o[4 * nb + 3] * i1);
      }
      if (t == 0) {
        *(float4*)(recA + 128) = make_float4(M0, L0 * (1.f / 256.f), 0.f, 0.f);
        *(float4*)(recB + 128) = make_float4(M1, L1 * (1.f / 256.f), 0.f, 0.f);
      }
    }
  }
#elif HLP
  // ======================= verify query half, warpgroup 0 = QK/softmax/PV, warpgroup 1 = transpose + new-token partial
  {
    const int wi = w & 3;
    const uint32_t vtb = smem_u32(smem + OFF_VT);
    float o[32], m0 = -INFINITY, l0 = 0.f;
    if (w < 4) {
      const uint32_t qa = smem_u32(smem + OFF_Q);
      const int j0 = jh * LQ + wi;                       // valid rows 16 wi + g (rows 16 wi + 8 + g are padding)
      const int lim0 = seq + j0 - (WIN - 1);
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      fence_async_smem();
      VSYNC(0);                                          // warpgroup 0: the tile landed
      asm volatile("bar.arrive 5, 256;" ::: "memory");   // ... and the helper may transpose V
      float s[64];
      const uint32_t ka = smem_u32(smem + OFF_K);
      wg_fence();
      wgmma_m64n128k32_ss(s, desc_kv(qa), desc_kv(ka), 0);
      wgmma_m64n128k32_ss(s, desc_kv(qa + 32), desc_kv(ka + 32), 1);
      wg_commit();
#if IEXP && HTR_DEF
      {
        // IEXP makes the softmax cheap: warpgroup 0 transposes tokens 0..63 of V under its QK, the helper 64..127
        Tr tr0;
        tr0.init64(lane);
        tr0.run_half(smem_u32(smem + OFF_V), vtb, wi, 0);
        fence_async_smem();
      }
#endif
      wg_wait<0>();
      fence_regs64(s);
      const int pos0 = t0;
      if (pos0 + 128 > seq || pos0 < seq + (L - 1) - (WIN - 1)) {
#pragma unroll
        for (int jb = 0; jb < 16; jb++)
#pragma unroll
          for (int e = 0; e < 2; e++) {
            const int p = pos0 + 8 * jb + 2 * t + e;
            if (p >= seq || p < lim0) s[4 * jb + e] = -INFINITY;
          }
      }
      float xa[4];
#pragma unroll
      for (int q = 0; q < 4; q++) xa[q] = fmaxf(s[16 * q], s[16 * q + 1]);
#pragma unroll
      for (int jb = 1; jb < 4; jb++)
#pragma unroll
        for (int q = 0; q < 4; q++) xa[q] = fmaxf(xa[q], fmaxf(s[16 * q + 4 * jb], s[16 * q + 4 * jb + 1]));
      m0 = quad_max(fmaxf(fmaxf(xa[0], xa[1]), fmaxf(xa[2], xa[3]))) * cs;
      const float u0 = m0 == -INFINITY ? 0.f : m0;
      const float b0 = 8.f - u0;
      uint32_t pa[16];
#if IEXP
      {
        const uint32_t c8 = ie_f2h2(8.f * cs), bh0 = ie_f2h2(8.f * b0 + 56.f + 1536.f - 0.5f);
        uint32_t hs[16];
#pragma unroll
        for (int jb = 0; jb < 16; jb++) hs[jb] = ie_code(ie_f2h2p(s[4 * jb], s[4 * jb + 1]), c8, bh0);   // row g pairs
#pragma unroll
        for (int kb = 0; kb < 4; kb++) {
          pa[4 * kb + 0] = prmt(hs[4 * kb], hs[4 * kb + 1], 0x6420u); pa[4 * kb + 1] = 0u;
          pa[4 * kb + 2] = prmt(hs[4 * kb + 2], hs[4 * kb + 3], 0x6420u); pa[4 * kb + 3] = 0u;
        }
      }
#else
      float ra[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int jb = 0; jb < 16; jb++) {
        s[4 * jb] = ex2(fmaf(s[4 * jb], cs, b0));
        s[4 * jb + 1] = ex2(fmaf(s[4 * jb + 1], cs, b0));
        ra[jb & 3] += s[4 * jb] + s[4 * jb + 1];
      }
      l0 = (ra[0] + ra[1]) + (ra[2] + ra[3]);
#pragma unroll
      for (int kb = 0; kb < 4; kb++) {
        const float* x = s + 16 * kb;
        pa[4 * kb + 0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
        pa[4 * kb + 1] = 0u;
        pa[4 * kb + 2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
        pa[4 * kb + 3] = 0u;
      }
#endif
      asm volatile("bar.sync 6, 256;" ::: "memory");     // V^T (and, IEXP, the ones tile) from the helper
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 4; kb++) wgmma_m64n64k32_rs(o, pa + 4 * kb, desc_sw128(vtb + 32 * kb), kb > 0);
#if IEXP
      float lt[4];
#pragma unroll
      for (int kb = 0; kb < 4; kb++) wgmma_m64n8k32_rs(lt, pa + 4 * kb, desc_sw128(smem_u32(smem + OFF_CS)), kb > 0);
#endif
      wg_commit();
      wg_wait<0>();
      fence_regs32(o);
      fence_uregs16(pa);
#if IEXP
      fence_regs4(lt);
      l0 = lt[0];   // exact row sum of the quantized P (ones column), already summed over the quad
#endif
    } else {
      Tr tr;
      tr.init64(lane);
      asm volatile("bar.sync 5, 256;" ::: "memory");     // the tile landed (warpgroup 0 waited for the gathers)
#if IEXP
      // ones tile [8][128] e4m3 1.0 over the RoPE table, dead once warpgroup 0 passed its VSYNC (PDL order: its q
      // prologue runs late), i.e. after bar 5; B operand of the row-sum wgmma (uniform, swizzle-agnostic)
      *(uint2*)(smem + OFF_CS + 8 * (tid - 128)) = make_uint2(0x38383838u, 0x38383838u);
#endif
#if IEXP && HTR_DEF
      tr.run_half(smem_u32(smem + OFF_V), vtb, wi, 1);   // tokens 64..127 (warpgroup 0 does 0..63)
#else
      tr.run_head(smem_u32(smem + OFF_V), vtb, wi);
#endif
      fence_async_smem();
      asm volatile("bar.arrive 6, 256;" ::: "memory");
      // new-token partial of this CTA's owned rows (helper warpgroup), local record CL
  {
    constexpr int TPR0 = 128 / ROWS_OWN;
    constexpr int TPRN = TPR0 >= 32 ? 32 : (TPR0 >= 16 ? 16 : (TPR0 >= 8 ? 8 : (TPR0 >= 4 ? 4 : 2)));
    constexpr int DPT = 64 / TPRN;
#pragma unroll 1
    for (int it0 = 0; it0 < ROWS_OWN * TPRN; it0 += 128) {
      const int it = it0 + (tid - 128);
      const bool act = it < ROWS_OWN * TPRN;
      const int lr = act ? it / TPRN : 0, sub = it % TPRN, d0 = sub * DPT;
      const int r = rank * ROWS_OWN + lr;
      const int hh = ROWH(r), j = ROWJ(r), gg = r & 7;
      const int kvh = hsel + hh;
      const int qrow_s = (L == 1) ? gg : (VH ? 16 * ((r / 8) % LQ) + gg : j * 8 + gg);
      const int qrb = (L == 1) ? 128 : RB;
      float qv[DPT];
#pragma unroll
      for (int c4 = 0; c4 < DPT; c4 += 2) {
        const int d = d0 + c4;
        const int ch = (L == 1 ? 4 * kvh : 4 * kvh * (HG == 2 ? 1 : 0)) + (d >> 4);
        const uint32_t qw = *(const uint16_t*)(smem + OFF_Q + qrow_s * qrb + (((L == 1) ? (ch ^ (qrow_s & 7)) : swzc(ch, qrow_s)) << 4) + (d & 15));
        float f4[4];
        e4m3x4_to_f(qw, f4);
        qv[c4] = f4[0]; qv[c4 + 1] = f4[1];
      }
      float sk[L];
#pragma unroll
      for (int jn = 0; jn < L; jn++) {
        float acc = 0.f;
#pragma unroll
        for (int c4 = 0; c4 < DPT; c4 += 2) {
          float kf[4];
          e4m3x4_to_f(*(const uint16_t*)(smem + OFF_NEW + jn * 128 + kvh * 64 + d0 + c4), kf);
          acc += qv[c4] * kf[0] + qv[c4 + 1] * kf[1];
        }
        sk[jn] = acc;
      }
#pragma unroll
      for (int off = 1; off < TPRN; off <<= 1)
#pragma unroll
        for (int jn = 0; jn < L; jn++) sk[jn] += __shfl_xor_sync(FULL, sk[jn], off);
      float mx = -INFINITY;
#pragma unroll
      for (int jn = 0; jn < L; jn++) { sk[jn] = (jn <= j) ? sk[jn] * cs : -INFINITY; mx = fmaxf(mx, sk[jn]); }
      float lsum = 0.f, o[DPT];
#pragma unroll
      for (int e = 0; e < DPT; e++) o[e] = 0.f;
#pragma unroll
      for (int jn = 0; jn < L; jn++) {
        const float pp = ex2(sk[jn] - mx);
        lsum += pp;
#pragma unroll
        for (int c4 = 0; c4 < DPT; c4 += 2) {
          float vf[4];
          e4m3x4_to_f(*(const uint16_t*)(smem + OFF_NEW + L * 128 + jn * 128 + kvh * 64 + d0 + c4), vf);
          o[c4] = fmaf(pp, vf[0], o[c4]); o[c4 + 1] = fmaf(pp, vf[1], o[c4 + 1]);
        }
      }
      if (act) {
        const float il = 1.f / lsum;
        uint8_t* rec = smem + OFF_RECV + (CL * ROWS_OWN + lr) * REC;
#pragma unroll
        for (int c4 = 0; c4 < DPT; c4 += 2) *(uint32_t*)(rec + 2 * (d0 + c4)) = h2u(o[c4] * il, o[c4 + 1] * il);
        if (sub == 0) *(float4*)(rec + 128) = make_float4(mx, lsum, 0.f, 0.f);
      }
    }
  }
    }
    STAMP(5, o[0]);
    __syncthreads();   // both warpgroups done with K/V/V^T (the records overwrite them); record CL written
    if (w < 4) {
#if !IEXP
      l0 = quad_sum(l0);
#endif
      const float i0 = l0 > 0.f ? 1.f / l0 : 0.f;
      uint8_t* recA = smem + OFF_STG + (wi * 8 + g) * REC;   // cluster row r = jl * 8 + g
#pragma unroll
      for (int nb = 0; nb < 8; nb++) *(uint32_t*)(recA + 2 * (8 * nb + 2 * t)) = h2u(o[4 * nb] * i0, o[4 * nb + 1] * i0);
      if (t == 0) *(float4*)(recA + 128) = make_float4(m0, l0 * (1.f / 256.f), 0.f, 0.f);
    }
  }
#else
  // ======================= verify: warpgroup per kv head ================================================================
  {
    const int hl = w >> 2, wi = w & 3;
    const int kvh = hsel + hl;
    const uint32_t qa = smem_u32(smem + OFF_Q) + 64 * kvh * (HG == 2 ? 1 : 0);
    const int j0 = VH ? jh * LQ + wi : 2 * wi, j1 = VH ? j0 : 2 * wi + 1;   // VH: rows g+8 are padding
    const int lim0 = seq + j0 - (WIN - 1), lim1 = seq + j1 - (WIN - 1);
    Tr tr;
    if (HG == 2) tr.init(kvh, lane); else tr.init64(lane);
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    float o[32];
#pragma unroll
    for (int k = 0; k < 32; k++) o[k] = 0.f;
#pragma unroll 1
    for (int tile = 0; tile < NTILE; tile++) {
      switch (NTILE - 1 - tile) {   // this thread's groups 0..tile are complete
        case 0: asm volatile("cp.async.wait_group 0;\n" ::: "memory"); break;
        case 1: asm volatile("cp.async.wait_group 1;\n" ::: "memory"); break;
        case 2: asm volatile("cp.async.wait_group 2;\n" ::: "memory"); break;
        default: asm volatile("cp.async.wait_group 3;\n" ::: "memory"); break;
      }
      __syncthreads();
      float s[64];
      const uint32_t ka = smem_u32(smem + OFF_K) + tile * TILEB + 64 * kvh * (HG == 2 ? 1 : 0);
      wg_fence();
      wgmma_m64n128k32_ss(s, desc_kv(qa), desc_kv(ka), 0);
      wgmma_m64n128k32_ss(s, desc_kv(qa + 32), desc_kv(ka + 32), 1);
      wg_commit();
      // this head's V^T for the tile (the 4 warps of the warpgroup)
      const uint32_t vtb = smem_u32(smem + OFF_VT) + (tile & 1) * HG * VT_HEAD;
      tr.run_head(smem_u32(smem + OFF_V) + tile * TILEB, vtb, wi);
      fence_async_smem();
      VSYNC(hl);
      wg_wait<0>();
      fence_regs64(s);
      // mask: position p = t0 + 128 tile + 8 jb + 2t + e; row g (query j0), row g+8 (query j1)
      const int pos0 = t0 + 128 * tile;
      if (pos0 + 128 > seq || pos0 < seq + (L - 1) - (WIN - 1)) {
#pragma unroll
        for (int jb = 0; jb < 16; jb++)
#pragma unroll
          for (int e = 0; e < 2; e++) {
            const int p = pos0 + 8 * jb + 2 * t + e;
            if (p >= seq || p < lim0) s[4 * jb + e] = -INFINITY;
            if (p >= seq || p < lim1) s[4 * jb + 2 + e] = -INFINITY;
          }
      }
      float xa[4], xb[4];
#pragma unroll
      for (int q = 0; q < 4; q++) { xa[q] = fmaxf(s[16 * q], s[16 * q + 1]); xb[q] = fmaxf(s[16 * q + 2], s[16 * q + 3]); }
#pragma unroll
      for (int jb = 1; jb < 4; jb++)
#pragma unroll
        for (int q = 0; q < 4; q++) {
          xa[q] = fmaxf(xa[q], fmaxf(s[16 * q + 4 * jb], s[16 * q + 4 * jb + 1]));
          xb[q] = fmaxf(xb[q], fmaxf(s[16 * q + 4 * jb + 2], s[16 * q + 4 * jb + 3]));
        }
      const float x0 = quad_max(fmaxf(fmaxf(xa[0], xa[1]), fmaxf(xa[2], xa[3]))) * cs;
      const float x1 = quad_max(fmaxf(fmaxf(xb[0], xb[1]), fmaxf(xb[2], xb[3]))) * cs;
      const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
      const float u0 = n0 == -INFINITY ? 0.f : n0, u1 = n1 == -INFINITY ? 0.f : n1;
      const float al0 = ex2(m0 - u0), al1 = ex2(m1 - u1);
      m0 = n0; m1 = n1;
      const float b0 = 8.f - u0, b1 = 8.f - u1;
      float ra[4] = {0.f, 0.f, 0.f, 0.f}, rb[4] = {0.f, 0.f, 0.f, 0.f};
      uint32_t pa[16];
#if IEXP
      {
        const uint32_t c8 = ie_f2h2(8.f * cs);
        const uint32_t bh0 = ie_f2h2(8.f * b0 + 56.f + 1536.f - 0.5f), bh1 = ie_f2h2(8.f * b1 + 56.f + 1536.f - 0.5f);
        uint32_t hs[32];
#pragma unroll
        for (int jb = 0; jb < 16; jb++) {
          hs[2 * jb] = ie_code(ie_f2h2p(s[4 * jb], s[4 * jb + 1]), c8, bh0);
          hs[2 * jb + 1] = VH ? 0u : ie_code(ie_f2h2p(s[4 * jb + 2], s[4 * jb + 3]), c8, bh1);
        }
#pragma unroll
        for (int kb = 0; kb < 4; kb++) {
          const uint32_t* x = hs + 8 * kb;
          pa[4 * kb + 0] = prmt(x[0], x[2], 0x6420u); pa[4 * kb + 1] = VH ? 0u : prmt(x[1], x[3], 0x6420u);
          pa[4 * kb + 2] = prmt(x[4], x[6], 0x6420u); pa[4 * kb + 3] = VH ? 0u : prmt(x[5], x[7], 0x6420u);
        }
      }
#elif VH
#pragma unroll
      for (int jb = 0; jb < 16; jb++) {
        s[4 * jb] = ex2(fmaf(s[4 * jb], cs, b0));
        s[4 * jb + 1] = ex2(fmaf(s[4 * jb + 1], cs, b0));
        ra[jb & 3] += s[4 * jb] + s[4 * jb + 1];
      }
      l0 = fmaf(l0, al0, (ra[0] + ra[1]) + (ra[2] + ra[3]));
#pragma unroll
      for (int kb = 0; kb < 4; kb++) {
        const float* x = s + 16 * kb;
        pa[4 * kb + 0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
        pa[4 * kb + 1] = 0u;
        pa[4 * kb + 2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
        pa[4 * kb + 3] = 0u;
      }
#else
#pragma unroll
      for (int jb = 0; jb < 16; jb++) {
        s[4 * jb] = ex2(fmaf(s[4 * jb], cs, b0));
        s[4 * jb + 1] = ex2(fmaf(s[4 * jb + 1], cs, b0));
        s[4 * jb + 2] = ex2(fmaf(s[4 * jb + 2], cs, b1));
        s[4 * jb + 3] = ex2(fmaf(s[4 * jb + 3], cs, b1));
        ra[jb & 3] += s[4 * jb] + s[4 * jb + 1];
        rb[jb & 3] += s[4 * jb + 2] + s[4 * jb + 3];
      }
      l0 = fmaf(l0, al0, (ra[0] + ra[1]) + (ra[2] + ra[3]));
      l1 = fmaf(l1, al1, (rb[0] + rb[1]) + (rb[2] + rb[3]));
      pack_p(s, pa);
#endif
      float ot[32];
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 4; kb++) wgmma_m64n64k32_rs(ot, pa + 4 * kb, desc_sw128(vtb + VT_HEAD * kvh * (HG == 2 ? 1 : 0) + 32 * kb), kb > 0);
#if IEXP
      float lt[4];
#pragma unroll
      for (int kb = 0; kb < 4; kb++) wgmma_m64n8k32_rs(lt, pa + 4 * kb, desc_sw128(smem_u32(smem + OFF_CS)), kb > 0);
#endif
      wg_commit();
      wg_wait<0>();
      fence_regs32(ot);
      fence_uregs16(pa);
#if IEXP
      fence_regs4(lt);
      l0 = fmaf(l0, al0, lt[0]); l1 = fmaf(l1, al1, lt[2]);   // exact row sums of the quantized P (ones column)
#endif
#pragma unroll
      for (int e = 0; e < 32; e += 4) {
        o[e] = fmaf(o[e], al0, ot[e]); o[e + 1] = fmaf(o[e + 1], al0, ot[e + 1]);
        o[e + 2] = fmaf(o[e + 2], al1, ot[e + 2]); o[e + 3] = fmaf(o[e + 3], al1, ot[e + 3]);
      }
      // V^T double buffer: tile t + 2 rewrites buffer t & 1 only after this warpgroup's PV(t) wait above
    }
    STAMP(5, o[0]);
    __syncthreads();   // both warpgroups are done with the K/V tiles: the records overwrite them
    // records: rows g (j0), g + 8 (j1) of head hl: cluster row r = hl*64 + j*8 + g; ot layout (row, dim 8nb + 2t + e)
#if !IEXP
    l0 = quad_sum(l0); l1 = quad_sum(l1);
#endif
    const float i0 = l0 > 0.f ? 1.f / l0 : 0.f, i1 = l1 > 0.f ? 1.f / l1 : 0.f;
#if VH
    uint8_t* recA = smem + OFF_STG + (wi * 8 + g) * REC;   // cluster row r = jl * 8 + g
#pragma unroll
    for (int nb = 0; nb < 8; nb++) *(uint32_t*)(recA + 2 * (8 * nb + 2 * t)) = h2u(o[4 * nb] * i0, o[4 * nb + 1] * i0);
    if (t == 0) *(float4*)(recA + 128) = make_float4(m0, l0 * (1.f / 256.f), 0.f, 0.f);
#else
    uint8_t* recA = smem + OFF_STG + (hl * 64 + j0 * 8 + g) * REC;
    uint8_t* recB = smem + OFF_STG + (hl * 64 + j1 * 8 + g) * REC;
#pragma unroll
    for (int nb = 0; nb < 8; nb++) {
      *(uint32_t*)(recA + 2 * (8 * nb + 2 * t)) = h2u(o[4 * nb] * i0, o[4 * nb + 1] * i0);
      *(uint32_t*)(recB + 2 * (8 * nb + 2 * t)) = h2u(o[4 * nb + 2] * i1, o[4 * nb + 3] * i1);
    }
    if (t == 0) { *(float4*)(recA + 128) = make_float4(m0, l0 * (1.f / 256.f), 0.f, 0.f); *(float4*)(recB + 128) = make_float4(m1, l1 * (1.f / 256.f), 0.f, 0.f); }
#endif
  }
#endif   // TSPL
#endif   // L == 1
  // ---------------- push: one bulk DSMEM copy per owner (own records; + the new-token records from the last CTA) ------
  fence_async_smem();
  __syncthreads();
#if ABL == 1
  if (tid < 32) a.out[(size_t)b * L * HQ * 64 + rank * 32 + tid] = __float2bfloat16(*(const float*)(smem + OFF_STG + 4 * tid));
  return;
#endif
#if GCOMB == 2
  {
    // GFIN: own records [R] + own new-token records [ROWS_OWN] -> private global slots ws[group][rank][R + ROWS_OWN][REC]
    // (fully written before read: no zeroing); one acq_rel ticket per CTA on a monotonic per-group counter; the last CTA of
    // this launch's group merges every row, the others are done (no spin: nothing waits for a CTA that is not resident)
    uint8_t* gw = a.ws + ((size_t)clid * CL + rank) * (R + ROWS_OWN) * REC;
    // the group's gate rows [R][64] bf16 -> smem now (lands during the ticket round trip; only the finisher reads them)
    for (int i = tid; i < R * 8; i += NT) {
      const int r = i >> 3, c = i & 7;
      const int hh = ROWH(r), j = ROWJ(r), gg = r & 7;
      cp_async16(smem_u32(smem + GGATE_OFF) + 16 * i,
                 a.qkv + ((size_t)b * L + j) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + ((hsel + hh) * 8 + gg) * 64 + 8 * c, 16);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    for (int i = tid; i < R * 9; i += NT) *(uint4*)(gw + 16 * i) = *(const uint4*)(smem + OFF_STG + 16 * i);
    STAMP(13, 0.f);
    __syncthreads();   // every thread's slot stores happen before tid 0's release (cumulative)
    STAMP(14, 0.f);
    volatile int* sfin = (volatile int*)(smem + OFF_BAR);   // (no mbarrier under GCOMB)
    if (tid == 0) {
      int* cp = a.cnt + (31 - __clz(CL)) * 4096 + clid;     // per-CL partition: the counter moves in steps of CL only
      int old;
      asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(cp) : "memory");
      *sfin = (old % CL) == CL - 1;
    }
    __syncthreads();   // the finisher's loads below are ordered after tid 0's acquire
    if (!*sfin) return;
    // finisher: each remote rank's whole slot [R + ROWS_OWN][REC] -> smem (dead K/V tiles after the own records)
    const uint32_t gbar = smem_u32(smem + OFF_BAR) + 8;
    if (tid == 0) {
      mbar_init(gbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      asm volatile("fence.proxy.async.global;" ::: "memory");   // generic-proxy slot stores (acquired) -> bulk reads
      mbar_expect_tx(gbar, (CL - 1) * (R + ROWS_OWN) * REC);
      const uint8_t* gb = a.ws + (size_t)clid * CL * (R + ROWS_OWN) * REC;
#pragma unroll 1
      for (int k = 0; k < CL; k++) {
        if (k == rank) continue;
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(smem_u32(smem + GSLOT_OFF + k * (R + ROWS_OWN) * REC)), "l"(gb + (size_t)k * (R + ROWS_OWN) * REC),
                        "r"((R + ROWS_OWN) * REC), "r"(gbar) : "memory");
      }
    }
    __syncthreads();   // gbar initialized before anyone waits on it
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");   // own gate copies (made CTA-visible by the barrier below)
    mbar_wait_cl(gbar, 0);
    __syncthreads();
  }
  STAMP(6, 0.f);
#elif GCOMB
  {
    // records -> global slots ws[cluster][rank][R][REC] (16 B per thread-step), then the sequence's arrival counter:
    // monotonic, release/acquire; wait until all CL CTAs of this group arrived in THIS launch (target = next multiple)
    uint8_t* gw = a.ws + ((size_t)clid * CL + rank) * R * REC;
    for (int i = tid; i < R * 9; i += NT) *(uint4*)(gw + 16 * i) = *(const uint4*)(smem + OFF_STG + 16 * i);
    __syncthreads();
    if (tid == 0) {
      int* cp = a.cnt + (31 - __clz(CL)) * 4096 + clid;   // per-CL partition: the counter moves in steps of CL only
      __threadfence();
      int old;
      asm volatile("atom.add.release.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(cp) : "memory");
      const int target = (old / CL + 1) * CL;
      int cur;
      do { asm volatile("ld.acquire.gpu.s32 %0, [%1];" : "=r"(cur) : "l"(cp) : "memory"); } while (cur - target < 0);
    }
    __syncthreads();
  }
  STAMP(6, 0.f);
#else
#if SHQV_ON
  if (w != 0) cl_wait();   // warp 0 waited before its Q push (one wait per phase)
#else
  cl_wait();
#endif
  STAMP(6, 0.f);
#endif
#if GCOMB
#elif BULK
  // one bulk copy of this CTA's ROWS_OWN records per owner (rows of one owner are contiguous in the staging area)
  if (lane == 0) {
#pragma unroll 1
    for (int o = w; o < CL; o += NW)
      bulk_s2c(mapa(smem_u32(smem + OFF_RECV) + rank * ROWS_OWN * REC, o),
               smem_u32(smem + OFF_STG) + o * ROWS_OWN * REC, ROWS_OWN * REC, mapa(bar, o));
  }
#else
  {
    // st.async v4 per 16 B of the staged records: item i -> (record row r = i / 9, chunk c = i % 9)
    constexpr int NIT = R * 9;
    const uint32_t stg = smem_u32(smem + OFF_STG), recv = smem_u32(smem + OFF_RECV);
    for (int i = tid; i < NIT; i += NT) {
      const int nw = 0, ii = i;
      const int r = ii / 9, c = ii - 9 * (ii / 9);
      const int owner = r / ROWS_OWN, lr = r - owner * ROWS_OWN;
      const uint4 v = *(const uint4*)(smem + OFF_STG + (nw * R + r) * REC + 16 * c);
      const uint32_t dst = mapa(recv + ((nw ? CL : rank) * ROWS_OWN + lr) * REC + 16 * c, owner);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%2, %3, %4, %5}, [%1];"
                   :: "r"(dst), "r"(mapa(bar, owner)), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    }
  }
#endif
#if SCB && !GCOMB
  // split cluster barrier: arrive once everything sent to this CTA has landed; wait before exit (below)
  mbar_wait_cl(bar, 0);
  cl_arrive();
#endif
  // ---------------- owner: warp lr merges the NREC records of owned row lr (lanes = records, then 2 dims per lane) ---
#if GCOMB == 2
  {
    // GFIN finisher: every row r of the group, 8 lanes x 8 dims, 4 rows per warp per pass; records k < CL = row r of rank k's
    // slot (own rank: smem staging), record CL = the owner's new-token record (owner rank r / ROWS_OWN; own: smem)
    constexpr int NPI = (R + 4 * NW - 1) / (4 * NW);
    const uint8_t* gbase = a.ws + (size_t)clid * CL * (R + ROWS_OWN) * REC;
    const int c8 = lane & 7;
    float mk[NPI][NREC], lk[NPI][NREC];
    uint4 ov[NPI][NREC], gr[NPI];
#pragma unroll
    for (int i = 0; i < NPI; i++) {
      const int r0 = 4 * w + (lane >> 3) + 4 * NW * i;
      const int r = r0 < R ? r0 : 0;
#pragma unroll
      for (int k = 0; k < NREC; k++) {
        const int src = k < CL ? k : r / ROWS_OWN;
        const int slot = k < CL ? r : R + (r % ROWS_OWN);
        const uint8_t* p;
        if (src == rank) p = k < CL ? smem + OFF_STG + r * REC : smem + OFF_RECV + (CL * ROWS_OWN + (r % ROWS_OWN)) * REC;
        else p = smem + GSLOT_OFF + ((size_t)src * (R + ROWS_OWN) + slot) * REC;
        (void)gbase;
        const float2 ml = *(const float2*)(p + 128);
        const uint4 v = *(const uint4*)(p + 16 * c8);
        mk[i][k] = ml.x; lk[i][k] = ml.y; ov[i][k] = v;
      }
      gr[i] = *(const uint4*)(smem + GGATE_OFF + r * 128 + 16 * c8);
    }
    STAMP(12, 0.f);
#pragma unroll
    for (int i = 0; i < NPI; i++) {
      const int r = 4 * w + (lane >> 3) + 4 * NW * i;
      float M = mk[i][0];
#pragma unroll
      for (int k = 1; k < NREC; k++) M = fmaxf(M, mk[i][k]);
      const float Mu = M == -INFINITY ? 0.f : M;
      float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, Ls = 0.f;
#pragma unroll
      for (int k = 0; k < NREC; k++) {
        const float wkk = lk[i][k] * ex2(mk[i][k] - Mu);
        Ls += wkk;
        const uint32_t hw[4] = {ov[i][k].x, ov[i][k].y, ov[i][k].z, ov[i][k].w};
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const float2 f = __half22float2(*(const __half2*)&hw[e]);
          o[2 * e] = fmaf(wkk, f.x, o[2 * e]); o[2 * e + 1] = fmaf(wkk, f.y, o[2 * e + 1]);
        }
      }
      float S = 0.f;
#pragma unroll
      for (int e = 0; e < 8; e++) S = fmaf(o[e], o[e], S);
      S += __shfl_xor_sync(FULL, S, 1); S += __shfl_xor_sync(FULL, S, 2); S += __shfl_xor_sync(FULL, S, 4);
      const float sc = vsc / Ls;
      const float f = sc * rsqrtf(S * (sc * sc) * (1.f / 64.f) + a.eps);
      if (i == 0) STAMP(15, f);
      if (r < R) {
        const int hh = ROWH(r), j = ROWJ(r), gg = r & 7;
        const int head = (hsel + hh) * 8 + gg;
        const uint32_t gw4[4] = {gr[i].x, gr[i].y, gr[i].z, gr[i].w};
        uint32_t ob[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const float2 gf = __bfloat1622float2(*(const __nv_bfloat162*)&gw4[e]);
          const float s0 = __fdividef(1.f, 1.f + ex2(-gf.x * 1.4426950408889634f));
          const float s1 = __fdividef(1.f, 1.f + ex2(-gf.y * 1.4426950408889634f));
          const __nv_bfloat162 v = __floats2bfloat162_rn(o[2 * e] * f * s0, o[2 * e + 1] * f * s1);
          ob[e] = *(const uint32_t*)&v;
        }
        *(uint4*)(a.out + ((size_t)b * L + j) * (HQ * 64) + head * 64 + 8 * c8) = make_uint4(ob[0], ob[1], ob[2], ob[3]);
      }
    }
  }
#elif FM8
  {
    // 8 lanes per row (8 dims each), 4 rows per warp per pass; every lane reads every record of its row
    const float g8 = 1.4426950408889634f;
    float gt[NRI8][8];
#pragma unroll
    for (int i = 0; i < NRI8; i++) {
      const uint32_t gw[4] = {graw8[i].x, graw8[i].y, graw8[i].z, graw8[i].w};
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const float2 gf = __bfloat1622float2(*(const __nv_bfloat162*)&gw[e]);
        gt[i][2 * e] = __fdividef(1.f, 1.f + ex2(-gf.x * g8));
        gt[i][2 * e + 1] = __fdividef(1.f, 1.f + ex2(-gf.y * g8));
      }
    }
    if (4 * w < ROWS_OWN) mbar_wait_cl(bar, 0);
    STAMP(12, 0.f);
#pragma unroll
    for (int i = 0; i < NRI8; i++) {
      const int lr = 4 * w + (lane >> 3) + 4 * NW * i;
      const bool act = lr < ROWS_OWN;
      const int lrc = act ? lr : 0;
      const uint8_t* rb0 = smem + OFF_RECV + lrc * REC + 16 * (lane & 7);
      float mk[NREC], lk[NREC];
      uint4 ov[NREC];
#pragma unroll
      for (int k = 0; k < NREC; k++) {
        const float2 ml = *(const float2*)(smem + OFF_RECV + (k * ROWS_OWN + lrc) * REC + 128);
        mk[k] = ml.x; lk[k] = ml.y;
        ov[k] = *(const uint4*)(rb0 + k * ROWS_OWN * REC);
      }
      float M = mk[0];
#pragma unroll
      for (int k = 1; k < NREC; k++) M = fmaxf(M, mk[k]);
      const float Mu = M == -INFINITY ? 0.f : M;
      float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, Ls = 0.f;
#pragma unroll
      for (int k = 0; k < NREC; k++) {
        const float wkk = lk[k] * ex2(mk[k] - Mu);
        Ls += wkk;
        const uint32_t hw[4] = {ov[k].x, ov[k].y, ov[k].z, ov[k].w};
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const float2 f = __half22float2(*(const __half2*)&hw[e]);
          o[2 * e] = fmaf(wkk, f.x, o[2 * e]); o[2 * e + 1] = fmaf(wkk, f.y, o[2 * e + 1]);
        }
      }
      float S = 0.f;
#pragma unroll
      for (int e = 0; e < 8; e++) S = fmaf(o[e], o[e], S);
      S += __shfl_xor_sync(FULL, S, 1); S += __shfl_xor_sync(FULL, S, 2); S += __shfl_xor_sync(FULL, S, 4);
      const float sc = vsc / Ls;
      const float f = sc * rsqrtf(S * (sc * sc) * (1.f / 64.f) + a.eps);
      if (act) {
        const int r = rank * ROWS_OWN + lr;
        const int hh = ROWH(r), j = ROWJ(r), gg = r & 7;
        const int head = (hsel + hh) * 8 + gg;
        uint32_t ob[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const __nv_bfloat162 v = __floats2bfloat162_rn(o[2 * e] * f * gt[i][2 * e], o[2 * e + 1] * f * gt[i][2 * e + 1]);
          ob[e] = *(const uint32_t*)&v;
        }
        *(uint4*)(a.out + ((size_t)b * L + j) * (HQ * 64) + head * 64 + 8 * (lane & 7)) = make_uint4(ob[0], ob[1], ob[2], ob[3]);
      }
    }
  }
#elif FMS
  {
    // row lr = w / 4, part q = w % 4 merges records k = q, q + 4, ... (global max over all NREC m's)
    const int lr = w >> 2, q = w & 3;
    const int r = rank * ROWS_OWN + lr;
    const int hh = ROWH(r), j = ROWJ(r), gg = r & 7;
    const int head = (hsel + hh) * 8 + gg;
    float g0 = 0.f, g1 = 0.f;
    if (q == 0) {
      const float2 gfm = __bfloat1622float2(*(const __nv_bfloat162*)&graw[0]);   // loaded at entry (load_gate)
      g0 = __fdividef(1.f, 1.f + ex2(-gfm.x * 1.4426950408889634f));
      g1 = __fdividef(1.f, 1.f + ex2(-gfm.y * 1.4426950408889634f));
    }
    mbar_wait_cl(bar, 0);
    STAMP(12, 0.f);
    const uint8_t* recs = smem + OFF_RECV + lr * REC;
    float mk[NREC];
#pragma unroll
    for (int k = 0; k < NREC; k++) mk[k] = *(const float*)(recs + k * ROWS_OWN * REC + 128);
#pragma unroll
    for (int st = 1; st < NREC; st <<= 1)
#pragma unroll
      for (int k = 0; k + st < NREC; k += 2 * st) mk[k] = fmaxf(mk[k], mk[k + st]);
    const float Mu = mk[0] == -INFINITY ? 0.f : mk[0];
    float o0 = 0.f, o1 = 0.f, Ls = 0.f;
#pragma unroll
    for (int kk = 0; kk < (NREC + 3) / 4; kk++) {
      const int k = q + 4 * kk;
      if (k < NREC) {
        const float2 ml = *(const float2*)(recs + k * ROWS_OWN * REC + 128);
        const uint32_t hv = *(const uint32_t*)(recs + k * ROWS_OWN * REC + 4 * lane);
        const float wkk = ml.y * ex2(ml.x - Mu);
        const float2 f = __half22float2(*(const __half2*)&hv);
        o0 = fmaf(wkk, f.x, o0); o1 = fmaf(wkk, f.y, o1); Ls += wkk;
      }
    }
    float* ms = (float*)(smem + OFF_MS) + w * 66;
    if (q != 0) { *(float2*)(ms + 2 * lane) = make_float2(o0, o1); if (lane == 0) ms[64] = Ls; }
    named_sync(7 + lr, 128);
    if (q == 0) {
#pragma unroll
      for (int qq = 1; qq < 4; qq++) {
        const float* mq = (const float*)(smem + OFF_MS) + (w + qq) * 66;
        const float2 v = *(const float2*)(mq + 2 * lane);
        o0 += v.x; o1 += v.y; Ls += mq[64];
      }
      float S = o0 * o0 + o1 * o1;
#pragma unroll
      for (int off = 16; off; off >>= 1) S += __shfl_xor_sync(FULL, S, off);
      const float sc = vsc / Ls;
      const float f = sc * rsqrtf(S * (sc * sc) * (1.f / 64.f) + a.eps);
      *(__nv_bfloat162*)(a.out + ((size_t)b * L + j) * (HQ * 64) + head * 64 + 2 * lane) = __floats2bfloat162_rn(o0 * f * g0, o1 * f * g1);
    }
  }
#else
#pragma unroll
  for (int i = 0; i < (ROWS_OWN + NW - 1) / NW; i++) {
    const int lr = w + i * NW;
    if (lr < ROWS_OWN) {
      const int r = rank * ROWS_OWN + lr;
      const int hh = ROWH(r), j = ROWJ(r), gg = r & 7;
      const int head = (hsel + hh) * 8 + gg;
      const size_t tokq = (size_t)b * L + j;
#if FM && !GCOMB
      // independent of the records: gate sigmoid and output address before the wait
      const float2 gfm = __bfloat1622float2(*(const __nv_bfloat162*)&graw[i]);
      const float g0 = __fdividef(1.f, 1.f + ex2(-gfm.x * 1.4426950408889634f));
      const float g1 = __fdividef(1.f, 1.f + ex2(-gfm.y * 1.4426950408889634f));
      __nv_bfloat162* const optr = (__nv_bfloat162*)(a.out + tokq * (HQ * 64) + head * 64 + 2 * lane);
#endif
#if !GCOMB
      mbar_wait_cl(bar, 0);
#endif
      if (i == 0) STAMP(12, 0.f);
      const uint8_t* recs = smem + OFF_RECV + lr * REC;
#if ABL == 2
      *(uint32_t*)(a.out + tokq * (HQ * 64) + head * 64 + 2 * lane) = *(const uint32_t*)(recs + 4 * lane);
      continue;
#endif
#if GCOMB
      // records 0..CL-1 from the global slots (L2, cg), record CL (own new-token partial) from smem
      const uint8_t* grec = a.ws + ((size_t)clid * CL * R + r) * REC;     // record k at grec + k * R * REC
#define RECP(k) ((k) < CL ? grec + (size_t)(k) * R * REC : recs + (k) * ROWS_OWN * REC)
#define LD2(p, k) ((k) < CL ? __ldcg((const float2*)(p)) : *(const float2*)(p))
#define LDH(p, k) ((k) < CL ? __ldcg((const unsigned int*)(p)) : *(const unsigned int*)(p))
#else
#define RECP(k) (recs + (k) * ROWS_OWN * REC)
#define LD2(p, k) (*(const float2*)(p))
#define LDH(p, k) (*(const unsigned int*)(p))
#endif
#if FM && !GCOMB
      {
        // all loads first: every lane reads all NREC m's (broadcast) and its 2 dims of every record; lane k < NREC
        // also reads record k's (m, l) and computes its weight l_k 2^(m_k - M), shared through smem
        float mk[NREC];
        uint32_t hv[NREC];
#pragma unroll
        for (int k = 0; k < NREC; k++) {
          mk[k] = *(const float*)(recs + k * ROWS_OWN * REC + 128);
          hv[k] = *(const uint32_t*)(recs + k * ROWS_OWN * REC + 4 * lane);
        }
        float2 mlo = make_float2(-INFINITY, 0.f);
        if (lane < NREC) mlo = *(const float2*)(recs + lane * ROWS_OWN * REC + 128);
#pragma unroll
        for (int st = 1; st < NREC; st <<= 1)
#pragma unroll
          for (int k = 0; k + st < NREC; k += 2 * st) mk[k] = fmaxf(mk[k], mk[k + st]);
        const float Mu = mk[0] == -INFINITY ? 0.f : mk[0];
        float* wsc = (float*)(smem + OFF_WS) + w * 32;
        wsc[lane] = lane < NREC ? mlo.y * ex2(mlo.x - Mu) : 0.f;
        __syncwarp();
        float wk[(NREC + 3) & ~3];
#pragma unroll
        for (int q = 0; q < (NREC + 3) / 4; q++) {
          const float4 v = *(const float4*)(wsc + 4 * q);
          wk[4 * q] = v.x; wk[4 * q + 1] = v.y; wk[4 * q + 2] = v.z; wk[4 * q + 3] = v.w;
        }
        float oa[4] = {0.f, 0.f, 0.f, 0.f}, ob[4] = {0.f, 0.f, 0.f, 0.f}, la[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < NREC; k++) {
          const float2 f = __half22float2(*(const __half2*)&hv[k]);
          oa[k & 3] = fmaf(wk[k], f.x, oa[k & 3]);
          ob[k & 3] = fmaf(wk[k], f.y, ob[k & 3]);
          la[k & 3] += wk[k];
        }
        const float o0 = (oa[0] + oa[1]) + (oa[2] + oa[3]), o1 = (ob[0] + ob[1]) + (ob[2] + ob[3]);
        const float Ls = (la[0] + la[1]) + (la[2] + la[3]);
        // rmsnorm on the unnormalized sum: sum (sc o)^2 = sc^2 sum o^2
        float S = o0 * o0 + o1 * o1;
#pragma unroll
        for (int off = 16; off; off >>= 1) S += __shfl_xor_sync(FULL, S, off);
        const float sc = vsc / Ls;
        const float f = sc * rsqrtf(S * (sc * sc) * (1.f / 64.f) + a.eps);
        *optr = __floats2bfloat162_rn(o0 * f * g0, o1 * f * g1);
      }
      continue;
#endif
      // every lane reads all NREC (m, l) pairs (broadcast reads, no shuffle chains)
      float mk[NREC], lk[NREC];
#pragma unroll
      for (int k = 0; k < NREC; k++) { const float2 ml = LD2(RECP(k) + 128, k); mk[k] = ml.x; lk[k] = ml.y; }
      float M = mk[0];
#pragma unroll
      for (int k = 1; k < NREC; k++) M = fmaxf(M, mk[k]);
      const float Mu = M == -INFINITY ? 0.f : M;
      float Ls = 0.f, o0 = 0.f, o1 = 0.f;
#pragma unroll
      for (int k = 0; k < NREC; k++) {
        const float wkk = lk[k] * ex2(mk[k] - Mu);
        Ls += wkk;
        const unsigned int hv = LDH(RECP(k) + 4 * lane, k);
        const float2 f = __half22float2(*(const __half2*)&hv);
        o0 = fmaf(wkk, f.x, o0); o1 = fmaf(wkk, f.y, o1);
      }
      const float sc = vsc / Ls;
      o0 *= sc; o1 *= sc;
      float s2 = o0 * o0 + o1 * o1;
#pragma unroll
      for (int off = 16; off; off >>= 1) s2 += __shfl_xor_sync(FULL, s2, off);
      const float rs = rsqrtf(s2 * (1.f / 64.f) + a.eps);
      const float2 gf = __bfloat1622float2(*(const __nv_bfloat162*)&graw[i]);
      const float s0 = __fdividef(1.f, 1.f + ex2(-gf.x * 1.4426950408889634f));
      const float s1 = __fdividef(1.f, 1.f + ex2(-gf.y * 1.4426950408889634f));
      const __nv_bfloat162 ov = __floats2bfloat162_rn(o0 * rs * s0, o1 * rs * s1);
      *(__nv_bfloat162*)(a.out + tokq * (HQ * 64) + head * 64 + 2 * lane) = ov;
    }
  }
#endif   // FM8
  STAMP(7, 0.f);
#if SCB && !GCOMB
  cl_wait();   // every CTA of the cluster has its records: all outgoing bulk copies have finished reading
#endif
#if PDL
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
"""
_A5_SRC = (_a4rt_HELPERS + _a4rt_wgmma_ss("wgmma_m64n8k32_ss", "m64n8k32", 4) + _a4rt_wgmma_rs("wgmma_m64n8k32_rs", "m64n8k32", 4)
           + _a4rt_fence_regs("fence_regs4", 4) + _A5_KERNEL)
_A5_ROUTES = {(1, '1'): (16, 2, 256), (1, '2'): (16, 2, 256), (1, '3'): (16, 2, 256), (1, '4'): (16, 2, 256), (1, '5'): (16, 2, 256), (1, '6'): (16, 2, 256), (1, '7'): (16, 2, 256), (1, '8'): (16, 2, 256), (1, '9'): (16, 2, 256), (1, '10'): (16, 2, 256), (1, '11'): (16, 2, 256), (1, '12'): (16, 2, 256), (1, '13'): (16, 2, 256), (1, '14'): (16, 2, 256), (1, '15'): (16, 2, 256), (1, '16'): (16, 2, 256), (1, '17'): (16, 2, 256), (1, '18'): (16, 2, 256), (1, '19'): (16, 2, 256), (1, '20'): (16, 2, 256), (1, '21'): (16, 2, 256), (1, '22'): (16, 2, 256), (1, '23'): (16, 2, 256), (1, '24'): (16, 2, 256), (1, '25'): (16, 2, 256), (1, '26'): (16, 2, 256), (1, '27'): (16, 2, 256), (1, '28'): (16, 2, 256), (1, '29'): (16, 2, 256), (1, '30'): (16, 2, 256), (1, '31'): (16, 2, 256), (1, '32'): (16, 2, 256), (8, '1'): (16, 1, 256, 1, 2, 1, 1), (8, '2'): (16, 1, 256, 1, 2, 1, 1), (8, '3'): (16, 1, 128, 0, 2, 1, 1), (8, '4'): (16, 1, 128, 0, 2, 1, 1), (8, '5'): (16, 1, 128, 0, 2, 1, 1), (8, '6'): (16, 1, 128, 1), (8, '7'): (16, 1, 128, 1), (8, '8'): (16, 1, 128, 1), (8, '9'): (16, 1, 128, 1), (8, '10'): (16, 1, 128, 1), (8, '11'): (16, 1, 128, 1), (8, '12'): (16, 1, 128, 1), (8, '13'): (16, 1, 128, 1), (8, '14'): (16, 1, 128, 1), (8, '15'): (4, 1, 256, 0, 2, 0, 0, 2), (8, '16'): (4, 1, 256, 0, 2, 0, 0, 2), (8, '17'): (8, 1, 128, 0), (8, '18'): (8, 1, 128, 0), (8, '19'): (8, 1, 128, 0), (8, '20'): (8, 1, 128, 0), (8, '21'): (8, 1, 128, 0), (8, '22'): (2, 1, 320, 0), (8, '23'): (2, 1, 320, 0), (8, '24'): (2, 1, 320, 0), (8, '25'): (2, 1, 320, 0), (8, '26'): (2, 1, 320, 0), (8, '27'): (2, 1, 320, 0), (8, '28'): (2, 1, 320, 0), (8, '29'): (2, 1, 320, 0), (8, '30'): (2, 1, 320, 0), (8, '31'): (2, 1, 320, 0), (8, '32'): (2, 1, 320, 0), (8, '33'): (2, 1, 320, 0), (8, '34'): (16, 1, 128, 1), (8, '35'): (16, 1, 128, 1), (8, '36'): (16, 1, 128, 1), (8, '37'): (16, 1, 128, 1), (8, '38'): (16, 1, 128, 1), (8, '39'): (16, 1, 128, 1), (8, '40'): (16, 1, 128, 1), (8, '41'): (2, 1, 320, 0), (8, '42'): (2, 1, 320, 0), (8, '43'): (2, 1, 320, 0), (8, '44'): (2, 1, 320, 0), (8, '45'): (2, 1, 320, 0), (8, '46'): (2, 1, 320, 0), (8, '47'): (2, 1, 320, 0), (8, '48'): (2, 1, 320, 0), (8, '49'): (2, 1, 320, 0), (8, '50'): (2, 1, 320, 0), (8, '51'): (2, 1, 320, 0), (8, '52'): (2, 1, 320, 0), (8, '53'): (2, 1, 320, 0), (8, '54'): (2, 1, 320, 0), (8, '55'): (2, 1, 320, 0), (8, '56'): (2, 1, 320, 0), (8, '57'): (2, 1, 320, 0), (8, '58'): (2, 1, 320, 0), (8, '59'): (2, 1, 320, 0), (8, '60'): (2, 1, 320, 0), (8, '61'): (2, 1, 320, 0), (8, '62'): (2, 1, 320, 0), (8, '63'): (2, 1, 320, 0), (8, '64'): (2, 1, 320, 0)}
_A5_SPEC = True      # R11: bs1 + page 1 issues the page-table loads speculatively from page_table.shape (verified on device)
_A5_READY = {}
_A5_INVF = {}
_A5_NONPORT = set()


def _a5_smem_bytes(L, CL, HG, NT):
    span = 2048 // CL
    ntile = max(span // 128, 1)
    nw = NT // 32
    R = 8 * L * HG
    rb = 128 if HG == 2 else 64
    q = 1024 if L == 1 else 64 * rb
    p = 2 * ntile * 1024 if L == 1 else 0
    vt = (2 if ntile > 1 else 1) * HG * 8192 if L == 8 else 0
    red = nw * 2 * 8 * 4 if L == 1 else 0
    stg = R * 144 if L == 1 else 0
    tspl = L == 8 and HG == 1 and NT in (256, 288, 320, 384) and ntile >= 2
    prod = L == 8 and HG == 1 and NT in (288, 320, 384)
    if tspl:
        vt = 4 * 8192
    x = 128 * 36 * 4 if tspl else 0
    tot = 2 * span * rb + q + p + vt + red + x + L * 32 * 8 + 2 * L * 128 + stg + (CL + 1) * (R // CL) * 144 + 16 + (nw * 128 if L == 8 else 0)   # FM scratch (FM defaults to L == 8)
    if prod:
        tot += span * 4 + ntile * 8   # page-row table + per-tile mbarriers
    return tot + 1024 + (8 * 66 * 4 if (L == 8 and NT == 256) else 0)   # FMS scratch (HLP)


def _a5_get_kernel(L, CL, HG, NT, PAGE, pdl, spec, bulk=0, pd=2, vh=0, wsp=0, gcomb=0):
    d = dict(L=L, CL=CL, HG=HG, NT=NT, PAGE=PAGE, PDL=int(bool(pdl)), SPEC=int(bool(spec)), BULK=int(bulk), PD=int(pd))
    if vh:
        d["VH"] = 1
    if wsp:
        d["WSP"] = 1
    if gcomb:
        d["GCOMB"] = int(gcomb)   # 2 = GFIN: no cluster; private global slots + ticket, the group's last CTA merges
    return _a4rt_build(_A5_SRC, "a5_slide", d)


def _a5_invf(theta, dev):
    key = (theta, str(dev))
    if key not in _A5_INVF:
        _A5_INVF[key] = (1.0 / (theta ** (torch.arange(0, 64, 2, device=dev).float() / 64))).contiguous()
    return _A5_INVF[key]


def _a5_conf(cfg):
    if not (_A4_IMPORT_OK and cfg["window"] == 2048 and cfg["head_dim"] == 64 and cfg["num_q_heads"] == 16
            and cfg["num_kv_heads"] == 2 and cfg["q_len"] in (1, 8)):
        return None
    L, B = cfg["q_len"], cfg["batch"]
    conf = _A5_ROUTES.get((L, str(B)), _A5_ROUTES.get((L, "*")))
    if conf is None:
        return None
    key = (conf, L, cfg["page_size"])
    if key not in _A5_READY:
        ok = True
        try:
            for pdl in (False, True):
                for spec in (False, True):
                    _a5_get_kernel(L, *conf[:3], cfg["page_size"], pdl, spec, *conf[3:])
        except Exception as e:  # noqa: BLE001
            print(f"[a5] NVRTC build/load failed ({str(e).splitlines()[0][:160]!r}); sliding layers use the base path")
            ok = False
        _A5_READY[key] = ok
    return conf if _A5_READY[key] else None


class _a5_Args(ctypes.Structure):
    _fields_ = [("qkv", ctypes.c_uint64), ("seq", ctypes.c_uint64), ("pt", ctypes.c_uint64), ("loc", ctypes.c_uint64),
                ("kc", ctypes.c_uint64), ("vc", ctypes.c_uint64), ("ksc", ctypes.c_uint64), ("vsc", ctypes.c_uint64),
                ("invf", ctypes.c_uint64), ("out", ctypes.c_uint64), ("pt_stride", ctypes.c_int32),
                ("qk_scale", ctypes.c_float), ("eps", ctypes.c_float), ("ts", ctypes.c_uint64), ("seq_guess", ctypes.c_int32),
                ("ws", ctypes.c_uint64), ("cnt", ctypes.c_uint64)]


def _a5_launch(k, grid, block, smem, args, cluster, pdl):
    k.set_smem(smem)
    if cluster > 8 and id(k) not in _A5_NONPORT:
        _a4rt_check(cu.cuFuncSetAttribute(k.fn, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1),
                    "non-portable cluster")
        _A5_NONPORT.add(id(k))
    holder = args
    ptrs = (ctypes.c_void_p * 1)(ctypes.addressof(holder))
    cfg = cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid, 1, 1
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block, 1, 1
    cfg.sharedMemBytes = smem
    cfg.hStream = torch.cuda.current_stream().cuda_stream
    attrs = []
    if cluster > 1:
        at = cu.CUlaunchAttribute()
        at.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        at.value.clusterDim.x, at.value.clusterDim.y, at.value.clusterDim.z = cluster, 1, 1
        attrs.append(at)
    if pdl:
        at2 = cu.CUlaunchAttribute()
        at2.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        at2.value.programmaticStreamSerializationAllowed = 1
        attrs.append(at2)
    cfg.attrs = attrs
    cfg.numAttrs = len(attrs)
    _a4rt_check(cu.cuLaunchKernelEx(cfg, k.fn, ctypes.addressof(ptrs), 0), "cuLaunchKernelEx")


def _a5_sliding(data, conf, pdl=False):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    CL, HG, NT = conf[:3]
    pt = data["page_table"]
    spec = _A5_SPEC and B == 1 and cfg["page_size"] == 1
    k = _a5_get_kernel(L, CL, HG, NT, cfg["page_size"], pdl, spec, *conf[3:])
    qkv = data["qkv"]
    dev = qkv.device
    out = torch.empty((B, L, 16 * 64), dtype=torch.bfloat16, device=dev)
    args = _a5_Args(qkv.data_ptr(), data["seq_lens"].data_ptr(), pt.data_ptr(), data["cache_loc"].data_ptr(),
                    data["k_cache"].data_ptr(), data["v_cache"].data_ptr(), data["k_scale"].data_ptr(),
                    data["v_scale"].data_ptr(), _a5_invf(cfg["rope_theta"], dev).data_ptr(), out.data_ptr(),
                    pt.stride(0), cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, 1e-5, 0, pt.shape[1] - L, 0, 0)
    vh = conf[5] if len(conf) > 5 else 0
    gcomb = conf[7] if len(conf) > 7 else 0
    if gcomb:
        G = B * (2 // HG) * CL
        smem = _a5_smem_bytes(L, CL, HG, NT)
        if not _a5_gfin_ok(k, NT, smem, G, dev):   # GFIN is correct in any wave count; route it only where it is one wave
            return _a5_sliding(data, _A5_GFIN_FALLBACK, pdl)
        R = 8 * L * HG
        ws = torch.empty(G * (R + R // CL) * 144, dtype=torch.uint8, device=dev)   # fully written before read
        args.ws, args.cnt = ws.data_ptr(), _a5_gcnt(dev).data_ptr()
        _a5_launch(k, G, NT, smem, args, 1, pdl)
        return out
    _a5_launch(k, B * (2 // HG) * (2 if vh else 1) * CL, NT, _a5_smem_bytes(L, CL, HG, NT), args, CL, pdl)
    return out


_A5_GFIN_FALLBACK = (16, 1, 128, 1)
_A5_GCNT = {}
_A5_OCC = {}


def _a5_gcnt(dev):
    """GFIN tickets: monotonic per-group counters (each launch adds CL per group; never reset), zeroed once (eager)."""
    key = str(dev)
    if key not in _A5_GCNT:
        _A5_GCNT[key] = torch.zeros(5 * 4096, dtype=torch.int32, device=dev)
    return _A5_GCNT[key]


def _a5_gfin_ok(k, NT, smem, G, dev):
    key = (id(k), G)
    if key not in _A5_OCC:
        k.set_smem(smem)
        occ = int(_a4rt_check(cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(k.fn, NT, smem), "occupancy")[0])
        _A5_OCC[key] = occ * torch.cuda.get_device_properties(dev).multi_processor_count >= G
    return _A5_OCC[key]


# ---------------- plain PyTorch fallback for shapes no fast path supports (e.g. q_len 3 or 16) -------------------------
def _fb_rms(x, eps=1e-5):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _fb_rope(x, pos, theta):
    inv_freq = 1.0 / (theta ** (torch.arange(0, x.shape[-1], 2, device=x.device).float() / x.shape[-1]))
    ang = pos.float()[..., None] * inv_freq
    cos, sin = ang.cos().unsqueeze(-2), ang.sin().unsqueeze(-2)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1).flatten(-2)


def _torch_fallback(data):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    q_in, k_in, v_in, gate = data["qkv"].split([hq * d, hkv * d, hkv * d, hq * d], -1)
    pos = data["positions"].view(batch, length)
    q = _fb_rms(q_in.reshape(batch, length, hq, d)) * cfg["qk_scale_factor"]
    k = _fb_rms(k_in.reshape(batch, length, hkv, d))
    if cfg["rope_theta"]:
        q, k = _fb_rope(q, pos, cfg["rope_theta"]), _fb_rope(k, pos, cfg["rope_theta"])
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
    out = _fb_rms(out) * torch.sigmoid(gate.float()).view(batch, length, hq, d)
    return out.reshape(batch, length, hq * d).to(torch.bfloat16)


def _fast_ok(cfg):
    hq, hkv, L, W = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["q_len"], cfg["window"]
    if cfg["head_dim"] != 64 or hq != 8 * hkv or hkv % 2 or L not in (1, 2, 4, 8):
        return False
    if W not in (0, 2048) and L in (1, 8):
        return False
    return True



# ======================================================================================================================
# A4D: decode SLIDING layers (q_len 1, window 2048): A4's fork of A5's cluster kernel (a5_v13 L == 1 path; one cluster of
# 16 CTAs per sequence, swap-AB fp8 wgmma, DSMEM record combine, R11 speculative page rows at batch 1) plus: the Q^T
# tile computed ONCE per cluster (CTA r computes q head r and st.async's it to all 16 CTAs), so the K/V gathers issue
# right after the page rows; no softmax row sums anywhere (C42: records carry unnormalized o and m, the output rmsnorm
# cancels the denominator); records pre-scaled by 2^(m - 8) (bf16) and pushed per warpgroup; K gathered before V for
# B >= 2 (see _a4d_extra).
# Source: muse_attention_decode/a4/{a4s.py, build_a4d.py}. A5 keeps verify sliding (q_len 8).
# ======================================================================================================================
_A4D_KERNEL = r"""
#define HQ 16
#define HKV 2
#define ROWB 128
#define WIN 2048
#define SPAN (WIN / CL)
#define NW (NT / 32)
#define TPW (SPAN / NW)
#define RPL ((TPW + 31) / 32)
#define CPR (8 * HG / 2)          // 16 B chunks of a cache row this CTA gathers (8 = both heads, 4 = one head)
#define RPI (32 / CPR)            // token rows per warp gather instruction
#define R (8 * L * HG)            // q rows of the cluster
#define ROWS_OWN (R / CL)
#define NREC (CL + 1)
#define REC 144
#ifndef QFIRST
#define QFIRST 1
#endif
#ifndef ABL
#define ABL 0
#endif
#ifndef FM
#define FM (L == 8)
#endif
#ifndef PD
#define PD 2
#endif
#define QKV_STRIDE ((2 * HQ + 2 * HKV) * 64)
#define FULL 0xffffffffu
#define NTILE (SPAN / 128)        // verify: 128-token wgmma tiles per CTA
#define TSPL (L == 8 && HG == 1 && NT == 256 && NTILE >= 2)
#define RB (HG == 2 ? 128 : 64)   // smem bytes per token row (K/V tiles, verify Q tile): HG = 1 keeps only its head (SW64)
#define TILEB (128 * RB)          // bytes of one 128-token tile
#define NH64 (SPAN / 64)          // decode: m64 token tiles per CTA

// ---------------- shared memory (base 1024-aligned) ----------------
#define OFF_K 0
#define OFF_V (OFF_K + SPAN * RB)
#define OFF_Q (OFF_V + SPAN * RB)
#if L == 1
#if DMATH == 2
#define Q_BYTES 8192
#else
#define Q_BYTES 1024
#endif
#define OFF_P (OFF_Q + Q_BYTES)               // P^T tiles: [head][k-tile of 128 tok] [8 rows][128 B]
#define P_BYTES (2 * NTILE * 1024)
#define OFF_VT (OFF_P + P_BYTES)
#if DMATH == 2
#define VT_BYTES 16384
#else
#define VT_BYTES 0
#endif
#else
#define Q_BYTES (64 * RB)
#define OFF_P (OFF_Q + Q_BYTES)
#define P_BYTES 0
#define OFF_VT (OFF_P)                       // V^T: [tile][head][64 d][128 pos]
#define VT_BYTES (TSPL ? 4 * 8192 : (NTILE > 1 ? 2 : 1) * HG * 8192)
#endif
#define VT_HEAD 8192
#define OFF_RED (OFF_VT + VT_BYTES)          // decode: [NW][2 heads][8] max | sum
#define RED_BYTES (L == 1 ? NW * 2 * 8 * 4 : 0)
#define X_BYTES (TSPL ? 128 * 36 * 4 : 0)
#define OFF_X (OFF_RED + RED_BYTES)            // TSPL: warpgroup-1 partial (o[32], m0, m1, l0, l1) per thread
#define HX_BYTES ((L == 1 && DMATH == 3) ? 4352 : 0)
#define OFF_HX (OFF_X + X_BYTES)              // DMATH 3: P^T B-fragments [2 heads][4 warps][32 lanes][16 B] + row maxima
#define OFF_CS (OFF_HX + HX_BYTES)             // RoPE (cos, sin) table [L][32]
#define OFF_NEW (OFF_CS + L * 32 * 8)        // new tokens: k8 [L][128] | v8 [L][128]
#if L == 8
#define OFF_STG OFF_K                        // own records [R][REC] over the dead K/V tiles
#define OFF_RECV (OFF_NEW + 2 * L * 128)     // [NREC sender][ROWS_OWN][REC] (record CL = own new-token partial)
#else
#define OFF_STG (OFF_NEW + 2 * L * 128)      // own records [R][REC]
#define OFF_RECV (OFF_STG + R * REC)
#endif
#define OFF_BAR (OFF_RECV + NREC * ROWS_OWN * REC)
#define OFF_WS (OFF_BAR + 16)                  // fast merge: per-warp record weights [NW][32] f32
#define SMEM_BYTES (OFF_WS + (FM ? NW * 128 : 0))

struct Args {
  const __nv_bfloat16* qkv; const int* seq_lens; const int* pt; const long long* loc;
  uint8_t* kc; uint8_t* vc; const float* ksc; const float* vsc; const float* invf;
  __nv_bfloat16* out; int pt_stride; float qk_scale; float eps; unsigned long long* ts; int seq_guess;
  uint8_t* ws; int* cnt;
};

DEVI uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEVI uint32_t mapa(uint32_t a, uint32_t rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
DEVI void bulk_s2c(uint32_t rdst, uint32_t lsrc, uint32_t bytes, uint32_t rbar) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(rdst), "r"(lsrc), "r"(bytes), "r"(rbar) : "memory");
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_wait_cl(uint32_t a, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\n"
               "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
               "@!p bra W_%=;\n}\n" :: "r"(a), "r"(parity) : "memory");
}
DEVI void cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEVI void cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
DEVI uint32_t lds32(uint32_t addr) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr)); return v; }
DEVI void sts32(uint32_t addr, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(addr), "r"(v) : "memory"); }
DEVI void sts8(uint32_t addr, uint32_t v) { asm volatile("st.shared.u8 [%0], %1;\n" :: "r"(addr), "r"(v) : "memory"); }
#if defined(TIMELINE) && (TIMELINE == 3 || TIMELINE == 4 || TIMELINE == 5)
// minimal-intrusion clock stamps without data dependencies: 3 = entry + exit (globaltimer), 4 = entry, owner wait done
// and exit (clock64, per-CTA relative)
#if TIMELINE == 3
DEVI uint64_t gtd0() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define STAMP(k, dep) do { if (((k) == 0 || (k) == 7) && tid == 0) a.ts[(size_t)blockIdx.x * 16 + (k)] = gtd0(); } while (0)
#else
DEVI uint64_t gtd0() { uint64_t t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)); return t; }
#if TIMELINE == 5
// 5 = every stamp, clock64, no data dependencies (ordered only by the surrounding volatile asm / blocking waits);
// STAMPD = data-arrival stamps (11 seq, 13 q raw, 14 new-token raw, 15 page row), placed where the value is first used
#define STAMP(k, dep) do { if (tid == 0) a.ts[(size_t)blockIdx.x * 16 + (k)] = gtd0(); } while (0)
DEVI uint64_t gtdd(uint32_t dep) { uint64_t t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) : "r"(dep)); return t; }
#define STAMPD(k, dep) do { if (tid == 0) a.ts[(size_t)blockIdx.x * 16 + (k)] = gtdd((uint32_t)(dep)); } while (0)
#else
#define STAMP(k, dep) do { if (((k) == 0 || (k) == 7 || (k) == 12 || (k) == 6 || (k) == 4 || (k) == 2) && tid == 0) a.ts[(size_t)blockIdx.x * 16 + (k)] = gtd0(); } while (0)
#endif
#endif
#elif defined(TIMELINE) && TIMELINE == 2
// cycle stamps (SM clock): precise per-CTA phase durations, relative to the CTA's own entry stamp
DEVI uint64_t gtd(float dep) { uint64_t t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) : "f"(dep)); return t; }
#define STAMP(k, dep) do { if (tid == 0) a.ts[(size_t)blockIdx.x * 16 + (k)] = gtd(dep); } while (0)
#elif defined(TIMELINE)
DEVI uint64_t gtd(float dep) { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) : "f"(dep)); return t; }
#define STAMP(k, dep) do { if (tid == 0) a.ts[(size_t)blockIdx.x * 16 + (k)] = gtd(dep); } while (0)
#else
#define STAMP(k, dep) do {} while (0)
#endif
#ifndef STAMPD
#define STAMPD(k, dep) do {} while (0)
#endif

DEVI int swzc(int c, int row) { return HG == 2 ? (c ^ (row & 7)) : (c ^ ((row >> 1) & 3)); }
DEVI uint64_t desc_sw64(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
DEVI uint64_t desc_kv(uint32_t saddr) { return HG == 2 ? desc_sw128(saddr) : desc_sw64(saddr); }
// verify warpgroup barrier: compile-time id when there is one warpgroup (a runtime id reserves all 16 barriers,
// which caps residency at 4 CTAs/SM)
#if HG == 1
#define VSYNC(hl) asm volatile("bar.sync 1, 128;\n" ::: "memory")
#else
#define VSYNC(hl) named_sync(1 + (hl), 128)
#endif
DEVI float quad_sum(float x) { x += __shfl_xor_sync(FULL, x, 1); return x + __shfl_xor_sync(FULL, x, 2); }
DEVI float quad_max(float x) { x = fmaxf(x, __shfl_xor_sync(FULL, x, 1)); return fmaxf(x, __shfl_xor_sync(FULL, x, 2)); }
DEVI int page_row(const int* ptb, int tok) {
#if PAGE == 1
  return ptb[tok];
#else
  return ptb[tok / PAGE] * PAGE + (tok % PAGE);
#endif
}
// EARLYLD: the prologue loads as volatile asm, issued in source order before anything waits on one of them. Without
// it ptxas sinks some of them below the first long-latency use (the seq vote / the page-row-dependent cp.async issue),
// which puts a second DRAM round trip on the q / RoPE path.
#ifndef EARLYLD
#define EARLYLD 0
#endif
DEVI int ldv_s32(const int* p) { int v; asm volatile("ld.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DEVI float ldv_f32(const float* p) { float v; asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory"); return v; }
DEVI uint32_t ldv_u32(const void* p) { uint32_t v; asm volatile("ld.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DEVI long long ldv_s64(const long long* p) { long long v; asm volatile("ld.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
DEVI uint2 ldv_u2(const void* p) {
  uint2 v; asm volatile("ld.global.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory"); return v;
}
DEVI uint4 ldv_u4(const void* p) {
  uint4 v;
  asm volatile("ld.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
DEVI int page_row_v(const int* ptb, int tok) {
#if PAGE == 1
  return ldv_s32(ptb + tok);
#else
  return ldv_s32(ptb + tok / PAGE) * PAGE + (tok % PAGE);
#endif
}
// RoPE (cos, sin): fp32 angle exactly as the reference (pos.float() * inv_freq), Cody-Waite 2pi reduction, MUFU
DEVI float2 rope_cs(int pos, float f) {
  const float ang = __fmul_rn((float)pos, f);
  const float k = rintf(ang * 0.15915494309189535f);
  float r = fmaf(-k, 6.28125f, ang);
  r = fmaf(-k, 1.9353071795864769e-3f, r);
  float c, s;
  asm("cos.approx.f32 %0, %1;" : "=f"(c) : "f"(r));
  asm("sin.approx.f32 %0, %1;" : "=f"(s) : "f"(r));
  return make_float2(c, s);
}
DEVI void bf16x8_to_f(uint4 u, float* f) {
  const __nv_bfloat162* p = (const __nv_bfloat162*)&u;
#pragma unroll
  for (int e = 0; e < 4; e++) { const float2 x = __bfloat1622float2(p[e]); f[2 * e] = x.x; f[2 * e + 1] = x.y; }
}
DEVI void e4m3x4_to_f(uint32_t w, float* f) {
  uint32_t lo, hi;
  asm("{.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(lo), "=r"(hi) : "r"(w));
  const float2 x = __half22float2(*(__half2*)&lo), y = __half22float2(*(__half2*)&hi);
  f[0] = x.x; f[1] = x.y; f[2] = y.x; f[3] = y.y;
}
DEVI uint32_t h2u(float a, float b) { __half2 h = __floats2half2_rn(a, b); return *(uint32_t*)&h; }
// CTA-local token of list index i of warp w: decode contiguous slices; verify tile-major (tile t = 128 tokens, TPT per warp)
#if TSPL
#define TPT 32
#else
#define TPT (128 / NW)
#endif
DEVI int rmap(int w, int i) {
#if TSPL
  return 128 * (2 * (i / 32) + (w >> 2)) + 32 * (w & 3) + (i % 32);   // warpgroup w/4 owns tiles 2k + w/4
#elif L == 8
  return 128 * (i / TPT) + TPT * w + (i % TPT);
#else
  return w * TPW + i;
#endif
}
// slot of token tau (within a 32-token block) in the FA3 k order: k = 4t + i <-> token {2t, 2t+1, 8+2t, 9+2t}[i] (+16)
DEVI int slot_of(int tau) {
  const int u = tau & 15;
  return (tau & 16) | (4 * ((u & 7) >> 1)) | (2 * (u >> 3)) | (u & 1);
}

#if L == 8
// A4 transposer: V raw [128 tok][128 B] SW128 -> V^T [64 d][128 pos] SW128 per head, pos in the FA3 k order
struct Tr {
  int P[4], S[4];
  uint32_t sel0, sel1;
  DEVI void init(int h, int lane) {
    const int t = lane & 3, xl = lane >> 2, rot = xl >> 1;
    const int C = (4 * h + (xl >> 2)) ^ (2 * t);
    const int lbase = 2 * t * 128 + 4 * (xl & 3);
#pragma unroll
    for (int K = 0; K < 4; K++) P[K] = lbase + ((C ^ K) << 4);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int dd = 4 * xl + ((k + rot) & 3);
      S[k] = h * VT_HEAD + dd * 128 + 4 * t + ((dd & 7) << 4);
    }
    const int k0 = rot & 3, k1 = (rot + 1) & 3, k2 = (rot + 2) & 3, k3 = (rot + 3) & 3;
    sel0 = k0 | ((4 + k0) << 4) | (k1 << 8) | ((4 + k1) << 12);
    sel1 = k2 | ((4 + k2) << 4) | (k3 << 8) | ((4 + k3) << 12);
  }
  // HG = 1: the V raw tile has 64 B rows (SW64: chunk ^ ((row >> 1) & 3) = chunk ^ t for the rows this thread reads)
  DEVI void init64(int lane) {
    const int t = lane & 3, xl = lane >> 2, rot = xl >> 1;
    const int C = xl >> 2;
    const int lbase = 2 * t * 64 + 4 * (xl & 3);
    P[0] = lbase + ((C ^ t) << 4); P[1] = P[0];
    P[2] = lbase + (((C + 2) ^ t) << 4); P[3] = P[2];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int dd = 4 * xl + ((k + rot) & 3);
      S[k] = dd * 128 + 4 * t + ((dd & 7) << 4);
    }
    const int k0 = rot & 3, k1 = (rot + 1) & 3, k2 = (rot + 2) & 3, k3 = (rot + 3) & 3;
    sel0 = k0 | ((4 + k0) << 4) | (k1 << 8) | ((4 + k1) << 12);
    sel1 = k2 | ((4 + k2) << 4) | (k3 << 8) | ((4 + k3) << 12);
  }
  // one head with the 4 warps of a warpgroup: warp wi -> dim half xh = wi & 1, k blocks {2(wi >> 1), 2(wi >> 1) + 1}
  DEVI void run_head(uint32_t vraw, uint32_t vtb, int wi) const {
    const int xh = wi & 1;
    const uint32_t PX0 = vraw + (xh ? P[2] : P[0]), PX1 = vraw + (xh ? P[3] : P[1]);
    uint32_t SS[4];
#pragma unroll
    for (int k = 0; k < 4; k++) SS[k] = vtb + S[k] + 4096 * xh;
#pragma unroll
    for (int it = 0; it < 4; it++) {
      const int kb = 2 * (wi >> 1) + (it & 1), half = it >> 1;
      uint32_t r[4];
#pragma unroll
      for (int i = 0; i < 4; i++) r[i] = lds32(((i & 1) ? PX1 : PX0) + (32 * kb + 16 * half + 8 * (i >> 1) + (i & 1)) * RB);
      const uint32_t x0 = prmt(r[0], r[1], sel0), x1 = prmt(r[0], r[1], sel1);
      const uint32_t y0 = prmt(r[2], r[3], sel0), y1 = prmt(r[2], r[3], sel1);
      const uint32_t q[4] = {prmt(x0, y0, 0x5410), prmt(x0, y0, 0x7632), prmt(x1, y1, 0x5410), prmt(x1, y1, 0x7632)};
      const uint32_t kc16 = (2 * kb + half) << 4;
#pragma unroll
      for (int k = 0; k < 4; k++) sts32(SS[k] ^ kc16, q[k]);
    }
  }
};
// S (64 regs, m64n128) -> fp8 A fragments of PV (16 regs), FA3 register order
DEVI void pack_p(const float* s, uint32_t* pa) {
#pragma unroll
  for (int kb = 0; kb < 4; kb++) {
    const float* x = s + 16 * kb;
    pa[4 * kb + 0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
    pa[4 * kb + 1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
    pa[4 * kb + 2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
    pa[4 * kb + 3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
  }
}
#endif

#if L == 1 && DMATH == 2
DEVI void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
// (A4) warp w of head h's warpgroup turns tokens 32w..32w+31 of the raw V rows [tok][128 B] SW128 into
// V^T [64 d][128 pos] SW128, pos in the FA3 token order: ldmatrix.trans -> prmt 0x6420 / 0x7531 -> stmatrix
DEVI void transpose_v_wgn(uint32_t vraw, uint32_t vt, int h, int w, int lane) {
  const int m = lane >> 3, rr = lane & 7;
  const int tok = 32 * w + 8 * m + rr;
  const uint32_t lrow = vraw + tok * 128;
  const int dr = 2 * rr + (m & 1), chunk = 2 * w + (m >> 1);
  const uint32_t srow = vt + dr * 128 + ((chunk ^ (dr & 7)) << 4);
#pragma unroll
  for (int c = 0; c < 4; c++) {
    uint32_t r0, r1, r2, r3;
    ldsm_x4_t(lrow + (((4 * h + c) ^ rr) << 4), r0, r1, r2, r3);
    stsm_x4(srow + c * 2048, prmt(r0, r1, 0x6420), prmt(r0, r1, 0x7531), prmt(r2, r3, 0x6420), prmt(r2, r3, 0x7531));
  }
}
DEVI void pack_pn(const float* s, uint32_t* pa) {
#pragma unroll
  for (int kb = 0; kb < 4; kb++) {
    const float* x = s + 16 * kb;
    pa[4 * kb + 0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
    pa[4 * kb + 1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
    pa[4 * kb + 2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
    pa[4 * kb + 3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
  }
}
#endif
#if L == 1 && DMATH == 3
DEVI void hmma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// 4 fp8 bytes -> 2 x f16x2 (bytes 0,1 -> lo; bytes 2,3 -> hi), exact
DEVI void cvt4h(uint32_t w, uint32_t& lo, uint32_t& hi) {
  asm("{.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(lo), "=r"(hi) : "r"(w));
}
DEVI uint32_t movt(uint32_t x) { uint32_t r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(x)); return r; }
DEVI uint32_t f2h2lh(float lo, float hi) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
#endif
#ifndef MINB
#define MINB 0
#endif
// DNOSUM (decode, C42): no softmax row sums anywhere. Records carry UNNORMALIZED o = sum 2^(s - m) v (main records: the
// PV of P = 2^(s - m + 8) scaled by 1/256, |.| <= 128 * 448 < f16 max) and m; the owner merges sum_k 2^(m_k - M) o_k.
// The output rmsnorm cancels the global denominator; |o| >= the softmax average, so eps stays negligible.
#ifndef DNOSUM
#define DNOSUM 0
#endif
#ifndef XMATH
#define XMATH 0
#endif
// DMATH 2 (decode): non-swapped math, P stays in registers (FA3 RS PV); Q tile [64][128 B] with head h's q rows at
// rows 16h..16h+7 (warp h of warpgroup h), V^T per head by the warpgroup's own transpose. No P^T stores, one barrier.
#ifndef DMATH
#define DMATH 1
#endif
// DMERGE (decode, needs DNOSUM): 2 = gate before the wait, all record loads up front, tree max, every lane computes the
// NREC weights 2^(m_k - M) itself (no l), 4-way split accumulators; 3 = as 2 but lane k < NREC computes weight k and the
// weights are broadcast with shuffles
#ifndef DMERGE
#define DMERGE 0
#endif
// WSPLIT (decode): independent wgmma accumulators instead of accumulate chains (QK: the two k32 dim halves of a tile;
// PV: the four k32 token blocks), summed in registers afterwards -> shorter dependent wgmma chains
#ifndef WSPLIT
#define WSPLIT 0
#endif
// SHQ (decode, no PDL): the Q^T tile is computed ONCE per cluster -- CTA rank r computes q head r (8 threads) and
// st.async's its 64 B row into all 16 CTAs' Q tiles (mbarrier tx 1 KB). The gathers then issue right after the page
// rows, with no full q rmsnorm/RoPE pass in front of them (and no 16x redundant q work).
#ifndef SHQ
#define SHQ 0
#endif
#define SHQ_ON (SHQ && L == 1 && !PDL && !GCOMB && HG == 2 && CL == 16)
// DPRE (decode, with DNOSUM): records carry o * 2^m / 256 as bf16 (absolute reference, any m in range) + m; the owner
// just sums them and rescales by 2^-M once (no per-record exp). DPUSH (with SHQ): each warpgroup pushes its own 8 rows
// right after its PV (warpgroup barrier, no CTA-wide barrier before the push).
#ifndef DPRE
#define DPRE 0
#endif
#ifndef DPUSH
#define DPUSH 0
#endif
#define DPRE_ON (DPRE && DNOSUM && L == 1)
#define DPUSH_ON (DPUSH && (SHQ_ON || (L == 1 && DMATH == 1 && CL == 16 && HG == 2 && !GCOMB && !BULK && !TSPL)))   // non-SHQ: cl_wait first
// KFIRST: decode gathers issue every K row first (own cp.async group), then V. A CTA's 32 KB lands in two request
// waves (per-SM cap, C52); with K first, QK + softmax run while V is still landing.
#ifndef KFIRST
#define KFIRST 0
#endif
#define KFIRST_ON (KFIRST && L == 1 && DMATH == 1 && !TSPL)
// NEWLATE: the owned row's new-token partial is computed by the owner warp while it waits for the records (instead of
// before the K/V wait, where it sits on the critical path at bs1)
#ifndef NEWLATE
#define NEWLATE 0
#endif
#define NEWLATE_ON (NEWLATE && L == 1 && DNOSUM && DMATH == 1 && ROWS_OWN == 1 && !GCOMB && !TSPL)
// WMAX: per-WARP softmax maxima (no cross-warp max exchange before the exponentials). PV k-slice kb holds warp kb's 32
// tokens (P^T slot / V^T row maps permuted to match), the 4 slices go to 4 independent accumulators, combined with
// 2^(m_kb - M) after the P^T barrier (the per-warp maxima travel through smem with P^T).
#ifndef WMAX
#define WMAX 0
#endif
#define WMAX_ON (WMAX && L == 1 && DMATH == 1 && SPAN == 128 && HG == 2 && DNOSUM && !WSPLIT && !TSPL)
DEVI uint32_t bf2u(float a, float b) { __nv_bfloat162 h = __floats2bfloat162_rn(a, b); return *(uint32_t*)&h; }
#ifndef XNEW
#define XNEW 0
#endif
#ifndef BARC
#define BARC 0
#endif
// decode warpgroup barrier: BARC = compile-time ids (a runtime id reserves all 16 named barriers -> <= 4 CTAs/SM)
#if BARC
#define DSYNC(hh) do { if ((hh) == 0) asm volatile("bar.sync 1, 128;\n" ::: "memory"); else asm volatile("bar.sync 2, 128;\n" ::: "memory"); } while (0)
#else
#define DSYNC(hh) named_sync(1 + (hh), 128)
#endif
#if MINB
extern "C" __global__ void __launch_bounds__(NT, MINB) a4d_slide(Args a) {
#else
extern "C" __global__ void __launch_bounds__(NT) a4d_slide(Args a) {
#endif
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int clid = blockIdx.x / CL;
#if GCOMB
  const int rank = blockIdx.x % CL;
#else
  const int rank = (int)cluster_rank();
#endif
  const int b = clid / (2 / HG);
  const int hsel = (HG == 2) ? 0 : (clid % 2);
  const bool lastcta = rank == CL - 1;
  const int* ptb = a.pt + (size_t)b * a.pt_stride;
  // ---------------- hop 1 (and, speculatively, hop 2) ------------------------------------------------------------------
#if SPEC
  int rv[RPL];
  {
    // page indices of the window implied by the shapes (seq_guess); verified against seq below
    const int lo = max(a.seq_guess - (WIN - 1), 0), t0 = lo + rank * SPAN;
#pragma unroll
    for (int q = 0; q < RPL; q++) rv[q] = (EARLYLD ? page_row_v : page_row)(ptb, min(t0 + rmap(w, 32 * q + lane), max(a.seq_guess - 1, 0)));
  }
#endif
#if EARLYLD
  const int seq = ldv_s32(a.seq_lens + b);
  const float invf_l = ldv_f32(a.invf + lane);
  const float ksc = ldv_f32(a.ksc), vsc = ldv_f32(a.vsc);
#else
  const int seq = a.seq_lens[b];
  const float invf_l = a.invf[lane];
  const float ksc = *a.ksc, vsc = *a.vsc;
#endif
  STAMP(0, 0.f);
  // ---------------- loads that depend only on qkv (issued now; with PDL they move after the wait) ---------------------
#if !PDL
#define QKV_EARLY 1
#else
#define QKV_EARLY 0
#endif
  // q rows: decode: thread -> (q head row = tid >> 3 of the 16, 8 dims); verify: (head hl, row r = j*8+g, 32 dims)
#if L == 1
  constexpr int QPT = 8;
  const int qrow = tid >> 3, qd0 = (tid & 7) * 8;            // q head qrow (0..15) = kv head qrow / 8
  const int qh = qrow >> 3;
#else
  constexpr int QPT = 32;
  const int qwg = tid >> 7, qr = (tid & 127) >> 1, qd0 = (tid & 1) * 32;
  const int qh = hsel + qwg;                                  // kv head of this q row
#endif
  uint4 qraw[QPT / 8];
#if EARLYLD
  qraw[0] = make_uint4(0u, 0u, 0u, 0u);
#endif
  auto load_q = [&]() {
#if L == 1
    qraw[0] = EARLYLD ? ldv_u4(a.qkv + (size_t)b * QKV_STRIDE + qrow * 64 + qd0) : *(const uint4*)(a.qkv + (size_t)b * QKV_STRIDE + qrow * 64 + qd0);
#else
#pragma unroll
    for (int k = 0; k < 4; k++)
      qraw[k] = *(const uint4*)(a.qkv + (size_t)(b * L + (qr >> 3)) * QKV_STRIDE + (qh * 8 + (qr & 7)) * 64 + qd0 + 8 * k);
#endif
  };
  // owner rows' gate: warp lr owns row lr (lr < ROWS_OWN, strided by NW), lane -> dims 2 lane, 2 lane + 1
  uint32_t graw[(ROWS_OWN + NW - 1) / NW];
#if EARLYLD
  graw[0] = 0u;
#endif
  auto load_gate = [&]() {
#pragma unroll
    for (int i = 0; i < (ROWS_OWN + NW - 1) / NW; i++) {
      const int lr = w + i * NW;
      if (lr < ROWS_OWN) {
        const int r = rank * ROWS_OWN + lr;
        const int hh = r / (8 * L), j = (r / 8) % L, gg = r & 7;
        const __nv_bfloat16* gp = a.qkv + ((size_t)b * L + j) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + ((hsel + hh) * 8 + gg) * 64 + 2 * lane;
        graw[i] = EARLYLD ? ldv_u32(gp) : *(const uint32_t*)gp;
      }
    }
  };
  // new tokens (last CTA): thread -> (token jn, head hh, 4 dims) for jn < L, 16 threads per (token, head)
  uint2 kraw = make_uint2(0u, 0u), vraw2 = make_uint2(0u, 0u);
  long long crow = 0;
  const int njn = tid / (HG * 16), nhh = (tid / 16) % HG, nq4 = tid % 16;
  const bool nact = tid < L * HG * 16;
  auto load_new = [&]() {
    if (nact) {
      const __nv_bfloat16* kp = a.qkv + (size_t)(b * L + njn) * QKV_STRIDE + (HQ + hsel + nhh) * 64 + 4 * nq4;
#if EARLYLD
      kraw = ldv_u2(kp);
      vraw2 = ldv_u2(kp + HKV * 64);
      crow = ldv_s64(a.loc + b * L + njn);
#else
      kraw = *(const uint2*)kp;
      vraw2 = *(const uint2*)(kp + HKV * 64);
      crow = a.loc[b * L + njn];
#endif
    }
  };
  const bool qthr = (L == 8) ? (NT <= 128 * HG || tid < 128 * HG) : (NT <= 128 || tid < 128);   // compile-time when all
#if SHQ_ON
  if (tid < 8) qraw[0] = EARLYLD ? ldv_u4(a.qkv + (size_t)b * QKV_STRIDE + rank * 64 + 8 * tid) : *(const uint4*)(a.qkv + (size_t)b * QKV_STRIDE + rank * 64 + 8 * tid);
  load_gate(); load_new();
#else
  if (QKV_EARLY) { if (qthr) load_q(); load_gate(); load_new(); }
#endif
  // ---------------- hop 2: page indices (clamped, unmasked) ----------------------------------------------------------
  const int lo = max(seq - (WIN - 1), 0);
  const int t0 = lo + rank * SPAN;
  STAMPD(11, seq);
#if SPEC
#if EARLYLD && !PDL
  // the seq vote consumes every prologue load (it waits on that round trip anyway), so ptxas must issue them all
  // before it; a (never expected) pin match only takes the exact fallback path below
  const uint32_t pin = (uint32_t)seq ^ __float_as_uint(invf_l) ^ __float_as_uint(ksc) ^ __float_as_uint(vsc) ^ qraw[0].x ^
                       kraw.x ^ vraw2.x ^ (uint32_t)crow ^ graw[0];
  if (__any_sync(FULL, seq != a.seq_guess || pin == 0x5bd1e995u)) {
#else
  if (__any_sync(FULL, seq != a.seq_guess)) {
#endif
#pragma unroll
    for (int q = 0; q < RPL; q++) rv[q] = page_row(ptb, min(t0 + rmap(w, 32 * q + lane), max(seq - 1, 0)));
  }
#else
  int rv[RPL];
#pragma unroll
  for (int q = 0; q < RPL; q++) rv[q] = page_row(ptb, min(t0 + rmap(w, 32 * q + lane), max(seq - 1, 0)));
#endif
#pragma unroll
  for (int q = 0; q < RPL; q++) {
    const int r = rmap(w, 32 * q + lane);
    if (!(t0 + r < seq && (32 * q + lane) < TPW)) rv[q] |= (int)0x80000000;
  }
  STAMPD(15, rv[0]);
  STAMP(1, (float)rv[0]);
  // gathers of list group q (32 rows per warp) into the K/V tiles; L == 8: one cp.async group per 128-token tile
  auto issue_q = [&](const int q, const int rvq) {
    const uint32_t kb = smem_u32(smem + OFF_K), vb = smem_u32(smem + OFF_V);
    const int c = lane % CPR;
#pragma unroll
    for (int j = 0; j < 32 / RPI; j++) {
      const int tw = RPI * j + lane / CPR;
      const int rr = __shfl_sync(FULL, rvq, tw);
      if (32 * q + tw < TPW) {
        const int r = rmap(w, 32 * q + tw);
        const size_t src = (size_t)(rr & 0x7fffffff) * ROWB + hsel * 64 * (HG == 1) + c * 16;
        const uint32_t off = r * RB + (swzc(c, r) << 4);
        const int sz = rr >= 0 ? 16 : 0;
        cp_async16(kb + off, a.kc + src, sz);
        cp_async16(vb + off, a.vc + src, sz);
      }
#if L == 8
      if ((32 * q + RPI * (j + 1)) % TPT == 0) asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    }
  };
#if KFIRST_ON
  // which = 0: K rows only, 1: V rows only (decode, L == 1)
  auto issue_kv = [&](const int q, const int rvq, const int which) {
    const uint32_t tb = smem_u32(smem + (which == 0 ? OFF_K : OFF_V));
    const uint8_t* gb = which == 0 ? a.kc : a.vc;
    const int c = lane % CPR;
#pragma unroll
    for (int j = 0; j < 32 / RPI; j++) {
      const int tw = RPI * j + lane / CPR;
      const int rr = __shfl_sync(FULL, rvq, tw);
      if (32 * q + tw < TPW) {
        const int r = rmap(w, 32 * q + tw);
        const size_t src = (size_t)(rr & 0x7fffffff) * ROWB + c * 16;
        cp_async16(tb + r * RB + (swzc(c, r) << 4), gb + src, rr >= 0 ? 16 : 0);
      }
    }
  };
#define DEC_ISSUE() do { \
    _Pragma("unroll") for (int q = 0; q < RPL; q++) issue_kv(q, rv[q], 0); \
    asm volatile("cp.async.commit_group;\n" ::: "memory"); \
    if (!XV) { _Pragma("unroll") for (int q = 0; q < RPL; q++) issue_kv(q, rv[q], 1); } \
    asm volatile("cp.async.commit_group;\n" ::: "memory"); } while (0)
#ifndef XV
#define XV 0     // ablation (timing only, wrong output): no V gathers
#endif
#endif
#if SHQ_ON
  const uint32_t bar = smem_u32(smem + OFF_BAR), qbar = bar + 8;
  if (tid == 0) {
    mbar_init(bar, 1);
    mbar_init(qbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(bar, CL * ROWS_OWN * REC);
    mbar_expect_tx(qbar, 16 * 64);
  }
  cl_arrive();
  const float cs = a.qk_scale * ksc;
  // ---------------- hop 3 right away: cp.async gathers ------------------------------------------------------------------
#if KFIRST_ON
  DEC_ISSUE();
#else
  {
#pragma unroll
    for (int q = 0; q < RPL; q++) issue_q(q, rv[q]);
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  }
#endif
  STAMP(2, 0.f);
  // RoPE table of position seq (warp 0: the q-head threads and the new-token threads all live in warp 0)
  if (w == 0) {
    *(float2*)(smem + OFF_CS + 8 * lane) = rope_cs(seq, invf_l);
    __syncwarp();
  }
  float qf[QPT];
#pragma unroll
  for (int k = 0; k < QPT; k++) qf[k] = 0.f;
  uint32_t q8s0 = 0u, q8s1 = 0u;
  STAMPD(13, qraw[0].x);
  if (tid < 8) {
    // q head `rank` (kv head rank >> 3, row rank & 7), dims 8 tid .. 8 tid + 7: rmsnorm over 8 threads + RoPE -> fp8
    float xq[8];
    bf16x8_to_f(qraw[0], xq);
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) ss += xq[k] * xq[k];
    ss += __shfl_xor_sync(0xffu, ss, 1); ss += __shfl_xor_sync(0xffu, ss, 2); ss += __shfl_xor_sync(0xffu, ss, 4);
    const float inv = rsqrtf(ss * (1.f / 64.f) + a.eps);
    const float2* cst = (const float2*)(smem + OFF_CS);
    uint32_t q8[2];
#pragma unroll
    for (int k = 0; k < 2; k++) {
      float y[4];
#pragma unroll
      for (int e2 = 0; e2 < 2; e2++) {
        const float2 c2 = cst[(8 * tid + 4 * k + 2 * e2) >> 1];
        const float x0 = xq[4 * k + 2 * e2] * inv, x1 = xq[4 * k + 2 * e2 + 1] * inv;
        y[2 * e2] = x0 * c2.x - x1 * c2.y;
        y[2 * e2 + 1] = x0 * c2.y + x1 * c2.x;
      }
      q8[k] = pack_e4m3x4(y[0], y[1], y[2], y[3]);
    }
    q8s0 = q8[0]; q8s1 = q8[1];
  }
  cl_wait();   // every CTA's Q / record mbarriers are initialized (the only cluster barrier of the kernel)
  if (tid < 8) {
    const int row = rank & 7, qh = rank >> 3, qd0 = 8 * tid, chunk = 4 * qh + (qd0 >> 4);
    const uint32_t laddr = smem_u32(smem + OFF_Q) + row * 128 + ((chunk ^ (row & 7)) << 4) + (qd0 & 15);
#pragma unroll
    for (int dst = 0; dst < CL; dst++)
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%2, %3}, [%1];"
                   :: "r"(mapa(laddr, dst)), "r"(mapa(qbar, dst)), "r"(q8s0), "r"(q8s1) : "memory");
  }
#elif !PDL && QFIRST
  const uint32_t bar = smem_u32(smem + OFF_BAR);
#if !GCOMB
  if (tid == 0) {
    mbar_init(bar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(bar, CL * ROWS_OWN * REC);
  }
#endif
  // RoPE table [L][32] of this sequence's positions (seq + j)
  for (int i = tid; i < L * 32; i += NT) *(float2*)(smem + OFF_CS + 8 * i) = rope_cs(seq + i / 32, invf_l);
  const float cs = a.qk_scale * ksc;
  __syncthreads();   // mbarrier init + RoPE table visible
#if !GCOMB
  cl_arrive();
#endif
  // ---------------- q: rmsnorm + RoPE -> fp8 Q tile (decode: Q^T [8 rows][128 B]; verify: Q [64 rows][128 B]) ---------
  float qf[QPT];   // fp8-rounded q (kept for the new-token partial)
#ifndef XQ
#define XQ 0
#endif
#if XQ
  for (int k = 0; k < QPT; k++) qf[k] = 0.f;
  if (false) {
#else
  if (qthr) {
#endif
    STAMPD(13, qraw[0].x);
#pragma unroll
    for (int k = 0; k < QPT / 8; k++) bf16x8_to_f(qraw[k], qf + 8 * k);
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < QPT; k++) ss += qf[k] * qf[k];
#if L == 1
    ss += __shfl_xor_sync(FULL, ss, 1); ss += __shfl_xor_sync(FULL, ss, 2); ss += __shfl_xor_sync(FULL, ss, 4);
    const int jq = 0;
#else
    ss += __shfl_xor_sync(FULL, ss, 1);
    const int jq = qr >> 3;
#endif
    const float inv = rsqrtf(ss * (1.f / 64.f) + a.eps);
    const float2* cst = (const float2*)(smem + OFF_CS) + jq * 32;
    uint32_t q8[QPT / 4];
#pragma unroll
    for (int k = 0; k < QPT / 4; k++) {
      float y[4];
#pragma unroll
      for (int e2 = 0; e2 < 2; e2++) {
        const float2 c2 = cst[(qd0 + 4 * k + 2 * e2) >> 1];
        const float x0 = qf[4 * k + 2 * e2] * inv, x1 = qf[4 * k + 2 * e2 + 1] * inv;
        y[2 * e2] = x0 * c2.x - x1 * c2.y;
        y[2 * e2 + 1] = x0 * c2.y + x1 * c2.x;
      }
      q8[k] = pack_e4m3x4(y[0], y[1], y[2], y[3]);
      e4m3x4_to_f(q8[k], qf + 4 * k);
    }
#if L == 1
    // Q^T tile row = q head within its kv head (qrow & 7), bytes 64 * kvh + dims
    {
      const int row = (qrow & 7) + (DMATH == 2 ? 16 * qh : 0), chunk = 4 * qh + (qd0 >> 4);
      const uint32_t addr = smem_u32(smem + OFF_Q) + row * 128 + ((chunk ^ (row & 7)) << 4) + (qd0 & 15);
      asm volatile("st.shared.v2.u32 [%0], {%1, %2};" :: "r"(addr), "r"(q8[0]), "r"(q8[1]) : "memory");
    }
#else
    {
      const int row = qr;
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const int chunk = 4 * qh * (HG == 2 ? 1 : 0) + (qd0 >> 4) + k;
        const uint32_t addr = smem_u32(smem + OFF_Q) + row * RB + (swzc(chunk, row) << 4);
        asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(addr), "r"(q8[4 * k]), "r"(q8[4 * k + 1]), "r"(q8[4 * k + 2]), "r"(q8[4 * k + 3]) : "memory");
      }
    }
#endif
  }
  // ---------------- hop 3: cp.async gathers into 128 B-row SW128 tiles (HG = 1 fills its head's half) --------------
#if KFIRST_ON
  DEC_ISSUE();
#else
  {
#pragma unroll
    for (int q = 0; q < RPL; q++) {
      if (TSPL && q >= PD) break;   // PIPEVERIFY: the rest is issued inside the consume loop
      issue_q(q, rv[q]);
    }
#if L == 1
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
  }
#endif
  STAMP(2, 0.f);
#else
  // ---------------- hop 3: cp.async gathers into 128 B-row SW128 tiles (HG = 1 fills its head's half) --------------
#if KFIRST_ON
  DEC_ISSUE();
#else
  {
#pragma unroll
    for (int q = 0; q < RPL; q++) {
      if (TSPL && q >= PD) break;   // PIPEVERIFY: the rest is issued inside the consume loop
      issue_q(q, rv[q]);
    }
#if L == 1
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
  }
#endif
  STAMP(2, 0.f);
  const uint32_t bar = smem_u32(smem + OFF_BAR);
#if !GCOMB
  if (tid == 0) {
    mbar_init(bar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(bar, CL * ROWS_OWN * REC);
  }
#endif
  // RoPE table [L][32] of this sequence's positions (seq + j)
  for (int i = tid; i < L * 32; i += NT) *(float2*)(smem + OFF_CS + 8 * i) = rope_cs(seq + i / 32, invf_l);
#if PDL
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (qthr) load_q();
  load_gate(); load_new();
#endif
  const float cs = a.qk_scale * ksc;
  __syncthreads();   // mbarrier init + RoPE table visible
#if !GCOMB
  cl_arrive();
#endif
  // ---------------- q: rmsnorm + RoPE -> fp8 Q tile (decode: Q^T [8 rows][128 B]; verify: Q [64 rows][128 B]) ---------
  float qf[QPT];   // fp8-rounded q (kept for the new-token partial)
#ifndef XQ
#define XQ 0
#endif
#if XQ
  for (int k = 0; k < QPT; k++) qf[k] = 0.f;
  if (false) {
#else
  if (qthr) {
#endif
    STAMPD(13, qraw[0].x);
#pragma unroll
    for (int k = 0; k < QPT / 8; k++) bf16x8_to_f(qraw[k], qf + 8 * k);
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < QPT; k++) ss += qf[k] * qf[k];
#if L == 1
    ss += __shfl_xor_sync(FULL, ss, 1); ss += __shfl_xor_sync(FULL, ss, 2); ss += __shfl_xor_sync(FULL, ss, 4);
    const int jq = 0;
#else
    ss += __shfl_xor_sync(FULL, ss, 1);
    const int jq = qr >> 3;
#endif
    const float inv = rsqrtf(ss * (1.f / 64.f) + a.eps);
    const float2* cst = (const float2*)(smem + OFF_CS) + jq * 32;
    uint32_t q8[QPT / 4];
#pragma unroll
    for (int k = 0; k < QPT / 4; k++) {
      float y[4];
#pragma unroll
      for (int e2 = 0; e2 < 2; e2++) {
        const float2 c2 = cst[(qd0 + 4 * k + 2 * e2) >> 1];
        const float x0 = qf[4 * k + 2 * e2] * inv, x1 = qf[4 * k + 2 * e2 + 1] * inv;
        y[2 * e2] = x0 * c2.x - x1 * c2.y;
        y[2 * e2 + 1] = x0 * c2.y + x1 * c2.x;
      }
      q8[k] = pack_e4m3x4(y[0], y[1], y[2], y[3]);
      e4m3x4_to_f(q8[k], qf + 4 * k);
    }
#if L == 1
    // Q^T tile row = q head within its kv head (qrow & 7), bytes 64 * kvh + dims
    {
      const int row = (qrow & 7) + (DMATH == 2 ? 16 * qh : 0), chunk = 4 * qh + (qd0 >> 4);
      const uint32_t addr = smem_u32(smem + OFF_Q) + row * 128 + ((chunk ^ (row & 7)) << 4) + (qd0 & 15);
      asm volatile("st.shared.v2.u32 [%0], {%1, %2};" :: "r"(addr), "r"(q8[0]), "r"(q8[1]) : "memory");
    }
#else
    {
      const int row = qr;
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const int chunk = 4 * qh * (HG == 2 ? 1 : 0) + (qd0 >> 4) + k;
        const uint32_t addr = smem_u32(smem + OFF_Q) + row * RB + (swzc(chunk, row) << 4);
        asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(addr), "r"(q8[4 * k]), "r"(q8[4 * k + 1]), "r"(q8[4 * k + 2]), "r"(q8[4 * k + 3]) : "memory");
      }
    }
#endif
  }
#endif
  // ---------------- new tokens (every CTA; the last one stores the cache rows): rmsnorm k + RoPE -> fp8 -> smem -------
  {
    STAMPD(14, kraw.x ^ vraw2.x ^ (uint32_t)crow);
    if (nact) {
      float kx[4], vx[4];
      {
        const __nv_bfloat162* k2 = (const __nv_bfloat162*)&kraw;
        const __nv_bfloat162* v2 = (const __nv_bfloat162*)&vraw2;
        float2 x = __bfloat1622float2(k2[0]), y = __bfloat1622float2(k2[1]);
        kx[0] = x.x; kx[1] = x.y; kx[2] = y.x; kx[3] = y.y;
        x = __bfloat1622float2(v2[0]); y = __bfloat1622float2(v2[1]);
        vx[0] = x.x; vx[1] = x.y; vx[2] = y.x; vx[3] = y.y;
      }
      float ss = kx[0] * kx[0] + kx[1] * kx[1] + kx[2] * kx[2] + kx[3] * kx[3];
      ss += __shfl_xor_sync(FULL, ss, 1); ss += __shfl_xor_sync(FULL, ss, 2);
      ss += __shfl_xor_sync(FULL, ss, 4); ss += __shfl_xor_sync(FULL, ss, 8);
      const float inv = rsqrtf(ss * (1.f / 64.f) + a.eps);
      const float ik = 1.f / ksc, iv = 1.f / vsc;
      const float2* cst = (const float2*)(smem + OFF_CS) + njn * 32;
      float y[4];
#pragma unroll
      for (int e2 = 0; e2 < 2; e2++) {
        const float2 c2 = cst[2 * nq4 + e2];
        const float x0 = kx[2 * e2] * inv, x1 = kx[2 * e2 + 1] * inv;
        y[2 * e2] = (x0 * c2.x - x1 * c2.y) * ik;
        y[2 * e2 + 1] = (x0 * c2.y + x1 * c2.x) * ik;
      }
      const uint32_t k8 = pack_e4m3x4(y[0], y[1], y[2], y[3]);
      const uint32_t v8 = pack_e4m3x4(vx[0] * iv, vx[1] * iv, vx[2] * iv, vx[3] * iv);
      const int kvh = hsel + nhh;
      if (lastcta) {
        *(uint32_t*)(a.kc + crow * ROWB + kvh * 64 + 4 * nq4) = k8;
        *(uint32_t*)(a.vc + crow * ROWB + kvh * 64 + 4 * nq4) = v8;
      }
      *(uint32_t*)(smem + OFF_NEW + njn * 128 + kvh * 64 + 4 * nq4) = k8;
      *(uint32_t*)(smem + OFF_NEW + L * 128 + njn * 128 + kvh * 64 + 4 * nq4) = v8;
    }
  }
  fence_async_smem();   // Q tile (generic writes) -> wgmma (async proxy)
  __syncthreads();
#if SHQ_ON
  mbar_wait_cl(qbar, 0);   // all 16 q heads arrived (st.async from the cluster)
  fence_async_smem();
#endif
  STAMP(3, qf[0]);
#if NEWLATE_ON
  // (new-token partial: see the owner section)
#elif XNEW
  // ablation (timing only): no new-token partial
  for (int i = tid; i < ROWS_OWN * 9; i += NT) *(uint4*)(smem + OFF_RECV + CL * ROWS_OWN * REC + 16 * i) = make_uint4(0u, 0u, 0u, 0u);
#else
  // ---------------- new-token partial of this CTA's OWNED rows: TPRN threads per row (DPT dims each), local record CL
  {
    constexpr int TPR0 = NT / ROWS_OWN;
    constexpr int TPRN = TPR0 >= 32 ? 32 : (TPR0 >= 16 ? 16 : (TPR0 >= 8 ? 8 : (TPR0 >= 4 ? 4 : 2)));
    constexpr int DPT = 64 / TPRN;
#pragma unroll 1
    for (int it0 = 0; it0 < ROWS_OWN * TPRN; it0 += NT) {
      const int it = it0 + tid;
      const bool act = it < ROWS_OWN * TPRN;
      const int lr = act ? it / TPRN : 0, sub = it % TPRN, d0 = sub * DPT;
      const int r = rank * ROWS_OWN + lr;
      const int hh = r / (8 * L), j = (r / 8) % L, gg = r & 7;
      const int kvh = hsel + hh;
      const int qrow_s = (L == 1) ? (gg + (DMATH == 2 ? 16 * hh : 0)) : (j * 8 + gg);
      const int qrb = (L == 1) ? 128 : RB;
      float qv[DPT];
#pragma unroll
      for (int c4 = 0; c4 < DPT; c4 += 2) {
        const int d = d0 + c4;
        const int ch = (L == 1 ? 4 * kvh : 4 * kvh * (HG == 2 ? 1 : 0)) + (d >> 4);
        const uint32_t qw = *(const uint16_t*)(smem + OFF_Q + qrow_s * qrb + (((L == 1) ? (ch ^ (qrow_s & 7)) : swzc(ch, qrow_s)) << 4) + (d & 15));
        float f4[4];
        e4m3x4_to_f(qw, f4);
        qv[c4] = f4[0]; qv[c4 + 1] = f4[1];
      }
      float sk[L];
#pragma unroll
      for (int jn = 0; jn < L; jn++) {
        float acc = 0.f;
#pragma unroll
        for (int c4 = 0; c4 < DPT; c4 += 2) {
          float kf[4];
          e4m3x4_to_f(*(const uint16_t*)(smem + OFF_NEW + jn * 128 + kvh * 64 + d0 + c4), kf);
          acc += qv[c4] * kf[0] + qv[c4 + 1] * kf[1];
        }
        sk[jn] = acc;
      }
#pragma unroll
      for (int off = 1; off < TPRN; off <<= 1)
#pragma unroll
        for (int jn = 0; jn < L; jn++) sk[jn] += __shfl_xor_sync(FULL, sk[jn], off);
      float mx = -INFINITY;
#pragma unroll
      for (int jn = 0; jn < L; jn++) { sk[jn] = (jn <= j) ? sk[jn] * cs : -INFINITY; mx = fmaxf(mx, sk[jn]); }
      float lsum = 0.f, o[DPT];
#pragma unroll
      for (int e = 0; e < DPT; e++) o[e] = 0.f;
#pragma unroll
      for (int jn = 0; jn < L; jn++) {
        const float pp = ex2(sk[jn] - mx);
        lsum += pp;
#pragma unroll
        for (int c4 = 0; c4 < DPT; c4 += 2) {
          float vf[4];
          e4m3x4_to_f(*(const uint16_t*)(smem + OFF_NEW + L * 128 + jn * 128 + kvh * 64 + d0 + c4), vf);
          o[c4] = fmaf(pp, vf[0], o[c4]); o[c4 + 1] = fmaf(pp, vf[1], o[c4 + 1]);
        }
      }
      if (act) {
#if DNOSUM && L == 1
        const float il = DPRE_ON ? ex2(mx) : 1.f;
#else
        const float il = 1.f / lsum;
#endif
        uint8_t* rec = smem + OFF_RECV + (CL * ROWS_OWN + lr) * REC;
#pragma unroll
        for (int c4 = 0; c4 < DPT; c4 += 2)
          *(uint32_t*)(rec + 2 * (d0 + c4)) = DPRE_ON ? bf2u(o[c4] * il, o[c4 + 1] * il) : h2u(o[c4] * il, o[c4 + 1] * il);
        if (sub == 0) *(float4*)(rec + 128) = make_float4(mx, lsum, 0.f, 0.f);
      }
    }
  }
#endif
  // ---------------- wait for this CTA's rows (verify: per tile, in the tile loop) ---------------------------------------
#if L == 1
#if KFIRST_ON
  asm volatile("cp.async.wait_group 1;\n" ::: "memory");   // K rows (V may still be landing)
#else
  asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
  __syncthreads();
#endif
  STAMP(4, 0.f);
#if L == 1
#if XMATH
  // ablation (timing only): no decode math, zero records
  for (int i = tid; i < R * 9; i += NT) *(uint4*)(smem + OFF_STG + 16 * i) = make_uint4(0u, 0u, 0u, 0u);
#else
#if DMATH == 3
  // ======================= decode as a latency path (R-HMMA-LAT): per-warp f16 mma.sync m16n8k16, swap-AB =============
  // warp w: kv head h = w >> 2, tokens 32 wi .. 32 wi + 31 (wi = w & 3). K / V fp8 -> f16 exactly in registers.
  // QK: S^T[tok][q row] (M = 16 tokens, N = 8 q rows, K = 16 dims; the k order is permuted so that thread t's four k
  // values are dims 4t..4t+3 in both operands). Per-warp row max, P = 2^(s c - m_w + 8) in f16, P^T B-fragments by
  // movmatrix.trans. ONE warpgroup barrier exchanges the P^T fragments + m_w; warp wi then computes O^T dims
  // 16 wi..16 wi+15 over all 128 tokens (4 accumulators, one per source warp, combined with 2^(m_w - M)).
  {
    const int h = w >> 2, wi = w & 3;
    const uint32_t kbase = smem_u32(smem + OFF_K), vbase = smem_u32(smem + OFF_V), qbase = smem_u32(smem + OFF_Q);
    uint32_t bq[4][2];
#pragma unroll
    for (int ks = 0; ks < 4; ks++)
      cvt4h(lds32(qbase + g * 128 + (((4 * h + ks) ^ g) << 4) + 4 * t), bq[ks][0], bq[ks][1]);
    float sc[2][4];
#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
      uint32_t ak[4][4];
#pragma unroll
      for (int kp = 0; kp < 2; kp++) {
        const int j = lane >> 3, tok = 32 * wi + 16 * mt + 8 * (j & 1) + (lane & 7), chunk = 4 * h + 2 * kp + (j >> 1);
        uint32_t r0, r1, r2, r3;
        ldsm_x4(kbase + tok * 128 + ((chunk ^ (tok & 7)) << 4), r0, r1, r2, r3);
        cvt4h(r0, ak[2 * kp][0], ak[2 * kp][2]);
        cvt4h(r1, ak[2 * kp][1], ak[2 * kp][3]);
        cvt4h(r2, ak[2 * kp + 1][0], ak[2 * kp + 1][2]);
        cvt4h(r3, ak[2 * kp + 1][1], ak[2 * kp + 1][3]);
      }
      sc[mt][0] = sc[mt][1] = sc[mt][2] = sc[mt][3] = 0.f;
#pragma unroll
      for (int ks = 0; ks < 4; ks++) hmma16816(sc[mt], ak[ks], bq[ks][0], bq[ks][1]);
    }
    STAMP(8, sc[0][0] + sc[1][3]);
    if (t0 + SPAN > seq) {
#pragma unroll
      for (int mt = 0; mt < 2; mt++) {
        const int p = t0 + 32 * wi + 16 * mt + g;
        if (p >= seq) { sc[mt][0] = -INFINITY; sc[mt][1] = -INFINITY; }
        if (p + 8 >= seq) { sc[mt][2] = -INFINITY; sc[mt][3] = -INFINITY; }
      }
    }
    float mw[2];
#pragma unroll
    for (int e = 0; e < 2; e++) {
      float x = fmaxf(fmaxf(sc[0][e], sc[0][2 + e]), fmaxf(sc[1][e], sc[1][2 + e]));
      x = fmaxf(x, __shfl_xor_sync(FULL, x, 4)); x = fmaxf(x, __shfl_xor_sync(FULL, x, 8));
      x = fmaxf(x, __shfl_xor_sync(FULL, x, 16));
      mw[e] = x * cs;      // log2 units
    }
    uint32_t bp[2][2];
#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
      float pv[4];
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const float mu = mw[q & 1] == -INFINITY ? 0.f : mw[q & 1];
        pv[q] = ex2(fmaf(sc[mt][q], cs, 8.f - mu));
      }
      bp[mt][0] = movt(f2h2lh(pv[0], pv[1]));   // P^T[tok 2t, 2t+1][row g]
      bp[mt][1] = movt(f2h2lh(pv[2], pv[3]));   // P^T[tok 8+2t, 9+2t][row g]
    }
    STAMP(9, mw[0] + mw[1]);
    {
      uint8_t* hx = smem + OFF_HX;
      *(uint4*)(hx + ((h * 4 + wi) * 32 + lane) * 16) = make_uint4(bp[0][0], bp[0][1], bp[1][0], bp[1][1]);
      if (g == 0) { float* mx = (float*)(hx + 4096) + (h * 4 + wi) * 8; mx[2 * t] = mw[0]; mx[2 * t + 1] = mw[1]; }
    }
    DSYNC(h);
    float mws[4][2];
    float acc[4][4];
#pragma unroll
    for (int s4 = 0; s4 < 4; s4++) {
      const uint4 pb = *(const uint4*)(smem + OFF_HX + ((h * 4 + s4) * 32 + lane) * 16);
      const float* mx = (const float*)(smem + OFF_HX + 4096) + (h * 4 + s4) * 8;
      mws[s4][0] = mx[2 * t]; mws[s4][1] = mx[2 * t + 1];
      // V^T A-fragments: dims 16 wi..16 wi+15 of head h (row g <-> dim 2g, row g + 8 <-> 2g + 1), tokens of warp s4
      uint32_t av[2][4];
      {
        const int j = lane >> 3, tok = 32 * s4 + 8 * j + (lane & 7), chunk = 4 * h + wi;
        uint32_t r0, r1, r2, r3;   // matrices: tokens +0..7, +8..15, +16..23, +24..31 of warp s4 (one 16-B dim chunk)
        ldsm_x4_t(vbase + tok * 128 + ((chunk ^ (tok & 7)) << 4), r0, r1, r2, r3);
        cvt4h(prmt(r0, r1, 0x6420), av[0][0], av[0][2]);
        cvt4h(prmt(r0, r1, 0x7531), av[0][1], av[0][3]);
        cvt4h(prmt(r2, r3, 0x6420), av[1][0], av[1][2]);
        cvt4h(prmt(r2, r3, 0x7531), av[1][1], av[1][3]);
      }
      acc[s4][0] = acc[s4][1] = acc[s4][2] = acc[s4][3] = 0.f;
      hmma16816(acc[s4], av[0], pb.x, pb.y);
      hmma16816(acc[s4], av[1], pb.z, pb.w);
    }
    float mh[2], o[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int e = 0; e < 2; e++) mh[e] = fmaxf(fmaxf(mws[0][e], mws[1][e]), fmaxf(mws[2][e], mws[3][e]));
#pragma unroll
    for (int s4 = 0; s4 < 4; s4++) {
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const float Mu = mh[e] == -INFINITY ? 0.f : mh[e];
        const float c = ex2(mws[s4][e] - Mu);
        o[e] = fmaf(c, acc[s4][e], o[e]);
        o[2 + e] = fmaf(c, acc[s4][2 + e], o[2 + e]);
      }
    }
    STAMP(5, o[0]);
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const int j = 2 * t + e;
#if DPRE_ON
      const float il = mh[e] == -INFINITY ? 0.f : ex2(mh[e] - 8.f);
#else
      const float il = 1.f / 256.f;
#endif
      uint8_t* rec = smem + OFF_STG + (8 * h + j) * REC;
      *(uint32_t*)(rec + 2 * (16 * wi + 2 * g)) = DPRE_ON ? bf2u(o[e] * il, o[2 + e] * il) : h2u(o[e] * il, o[2 + e] * il);
      if (wi == 0 && g == 0) *(float4*)(rec + 128) = make_float4(mh[e], 0.f, 0.f, 0.f);
    }
#if DPUSH_ON
    DSYNC(h);
    {
      const uint32_t recv = smem_u32(smem + OFF_RECV), wtid = tid & 127;
      if (wtid < 72) {
        const int r = 8 * h + wtid / 9, c = wtid % 9;
        const uint4 v = *(const uint4*)(smem + OFF_STG + r * REC + 16 * c);
        const uint32_t dst = mapa(recv + rank * REC + 16 * c, r);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%2, %3, %4, %5}, [%1];"
                     :: "r"(dst), "r"(mapa(bar, r)), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
      }
    }
#endif
  }
#elif DMATH == 2
  // ======================= decode, non-swapped: S = Q K^T (m64n128k32), P in registers, O = P V (RS m64n64k32) =========
  {
    const int h = w >> 2, wi = w & 3;
    const bool real = (wi == h);   // q rows 16h..16h+7 of warpgroup h live in its warp h (rows g)
    float s[64];
    const uint32_t qa = smem_u32(smem + OFF_Q) + 64 * h, ka = smem_u32(smem + OFF_K) + 64 * h;
    wg_fence();
    wgmma_m64n128k32_ss(s, desc_sw128(qa), desc_sw128(ka), 0);
    wgmma_m64n128k32_ss(s, desc_sw128(qa + 32), desc_sw128(ka + 32), 1);
    wg_commit();
    const uint32_t vt = smem_u32(smem + OFF_VT) + h * 8192;
    transpose_v_wgn(smem_u32(smem + OFF_V), vt, h, wi, lane);   // under the QK MMAs
    fence_async_smem();
    wg_wait<0>();
    fence_regs64(s);
    STAMP(8, s[0] + s[63]);
    uint32_t pa[16];
    float mrow = -INFINITY, lrow = 0.f;
    if (real) {
      if (t0 + SPAN > seq) {
#pragma unroll
        for (int jb = 0; jb < 16; jb++) {
          const int p0 = t0 + 8 * jb + 2 * t;
          if (p0 >= seq) s[4 * jb] = -INFINITY;
          if (p0 + 1 >= seq) s[4 * jb + 1] = -INFINITY;
        }
      }
      float xa[4];
#pragma unroll
      for (int q = 0; q < 4; q++) xa[q] = fmaxf(s[4 * q], s[4 * q + 1]);
#pragma unroll
      for (int jb = 4; jb < 16; jb++) xa[jb & 3] = fmaxf(xa[jb & 3], fmaxf(s[4 * jb], s[4 * jb + 1]));
      float x = fmaxf(fmaxf(xa[0], xa[1]), fmaxf(xa[2], xa[3]));
      x = quad_max(x);
      mrow = x * cs;
      const float mu = mrow == -INFINITY ? 0.f : mrow, bb = 8.f - mu;
      float la[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int jb = 0; jb < 16; jb++) {
        s[4 * jb] = ex2(fmaf(s[4 * jb], cs, bb));
        s[4 * jb + 1] = ex2(fmaf(s[4 * jb + 1], cs, bb));
        s[4 * jb + 2] = 0.f; s[4 * jb + 3] = 0.f;   // rows g + 8: padding
#if !DNOSUM
        la[jb & 3] += s[4 * jb] + s[4 * jb + 1];
#endif
      }
#if !DNOSUM
      lrow = quad_sum((la[0] + la[1]) + (la[2] + la[3]));
#endif
      pack_pn(s, pa);
    } else {
#pragma unroll
      for (int k = 0; k < 16; k++) pa[k] = 0u;
    }
    STAMP(9, mrow);
    DSYNC(h);   // every warp's V^T columns visible to the warpgroup's PV
    float o[32];
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 4; kb++) wgmma_m64n64k32_rs(o, pa + 4 * kb, desc_sw128(vt + 32 * kb), kb > 0);
    wg_commit();
    wg_wait<0>();
    fence_regs32(o);
    fence_uregs16(pa);
    STAMP(5, o[0]);
    if (real) {
#if DNOSUM
      const float il = 1.f / 256.f;
#else
      const float il = lrow > 0.f ? 1.f / lrow : 0.f;
#endif
      uint8_t* rec = smem + OFF_STG + (8 * h + g) * REC;
#pragma unroll
      for (int nb = 0; nb < 8; nb++) *(uint32_t*)(rec + 2 * (8 * nb + 2 * t)) = h2u(o[4 * nb] * il, o[4 * nb + 1] * il);
#if DNOSUM
      if (t == 0) *(float4*)(rec + 128) = make_float4(mrow, 0.f, 0.f, 0.f);
#else
      if (t == 0) *(float4*)(rec + 128) = make_float4(mrow, lrow * (1.f / 256.f), 0.f, 0.f);
#endif
    }
  }
#else
  // ======================= decode: swap-AB wgmma, warpgroup h = kv head h ================================================
  {
    const int h = w >> 2, wi = w & 3;
    float st[NH64][4];
#if WSPLIT
    float st2[NH64][4];
#pragma unroll
    for (int th = 0; th < NH64; th++) st2[th][0] = st2[th][1] = st2[th][2] = st2[th][3] = 0.f;
#endif
    wg_fence();
#pragma unroll
    for (int th = 0; th < NH64; th++) {
      const uint32_t ka = smem_u32(smem + OFF_K) + th * 8192 + 64 * h;
      const uint32_t qa = smem_u32(smem + OFF_Q) + 64 * h;
#if WSPLIT
      wgmma_m64n8k32_ss(st[th], desc_sw128(ka), desc_sw128(qa), 0);
      wgmma_m64n8k32_ss(st2[th], desc_sw128(ka + 32), desc_sw128(qa + 32), 0);
#else
      wgmma_m64n8k32_ss(st[th], desc_sw128(ka), desc_sw128(qa), 0);
      wgmma_m64n8k32_ss(st[th], desc_sw128(ka + 32), desc_sw128(qa + 32), 1);
#endif
    }
    wg_commit();
    // V^T A-fragments (RS operand): warp wi covers dims 16 wi .. +15 of head h (row g <-> dim 16wi+2g, g+8 <-> +1)
    uint32_t va[SPAN / 32][4];
#define LOAD_VA() do { \
    _Pragma("unroll") for (int kb = 0; kb < SPAN / 32; kb++) { \
      const int tok = WMAX_ON ? 16 * kb + 8 * ((lane >> 3) & 1) + 64 * (lane >> 4) + (lane & 7) : 32 * kb + 8 * (lane >> 3) + (lane & 7); \
      const int ci = 4 * h + wi; \
      uint32_t r0, r1, r2, r3; \
      ldsm_x4_t(smem_u32(smem + OFF_V) + tok * 128 + ((ci ^ (tok & 7)) << 4), r0, r1, r2, r3); \
      va[kb][0] = prmt(r0, r1, 0x6420); va[kb][1] = prmt(r0, r1, 0x7531); \
      va[kb][2] = prmt(r2, r3, 0x6420); va[kb][3] = prmt(r2, r3, 0x7531); \
    } } while (0)
#if !KFIRST_ON
#pragma unroll
    for (int kb = 0; kb < SPAN / 32; kb++) {
      const int tok = WMAX_ON ? 16 * kb + 8 * ((lane >> 3) & 1) + 64 * (lane >> 4) + (lane & 7) : 32 * kb + 8 * (lane >> 3) + (lane & 7);
      const int ci = 4 * h + wi;
      uint32_t r0, r1, r2, r3;
      ldsm_x4_t(smem_u32(smem + OFF_V) + tok * 128 + ((ci ^ (tok & 7)) << 4), r0, r1, r2, r3);
      va[kb][0] = prmt(r0, r1, 0x6420); va[kb][1] = prmt(r0, r1, 0x7531);
      va[kb][2] = prmt(r2, r3, 0x6420); va[kb][3] = prmt(r2, r3, 0x7531);
    }
#endif
    wg_wait<0>();
#pragma unroll
    for (int th = 0; th < NH64; th++) fence_regs4(st[th]);
#if WSPLIT
#pragma unroll
    for (int th = 0; th < NH64; th++) {
      fence_regs4(st2[th]);
#pragma unroll
      for (int e = 0; e < 4; e++) st[th][e] += st2[th][e];
    }
#endif
    STAMP(8, st[0][0] + st[NH64 - 1][3]);
    // mask: token tok = 64 th + 16 wi + g (+8): position t0 + tok must be < seq
    if (t0 + SPAN > seq) {
#pragma unroll
      for (int th = 0; th < NH64; th++) {
        const int p = t0 + 64 * th + 16 * wi + g;
        if (p >= seq) { st[th][0] = -INFINITY; st[th][1] = -INFINITY; }
        if (p + 8 >= seq) { st[th][2] = -INFINITY; st[th][3] = -INFINITY; }
      }
    }
    float* rmax = (float*)(smem + OFF_RED);
    float* rsum = rmax + NW * 8;
    float mh[2];
#pragma unroll
    for (int e = 0; e < 2; e++) {
      float x = -INFINITY;
#pragma unroll
      for (int th = 0; th < NH64; th++) x = fmaxf(x, fmaxf(st[th][e], st[th][2 + e]));
      x = fmaxf(x, __shfl_xor_sync(FULL, x, 4)); x = fmaxf(x, __shfl_xor_sync(FULL, x, 8));
      x = fmaxf(x, __shfl_xor_sync(FULL, x, 16));
      mh[e] = x;
    }
    if (g == 0) { rmax[w * 8 + 2 * t] = mh[0]; rmax[w * 8 + 2 * t + 1] = mh[1]; }
#if WMAX_ON
    mh[0] *= cs; mh[1] *= cs;   // this warp's maxima (log2 units); the warpgroup maximum comes after the P^T barrier
#else
    DSYNC(h);
#pragma unroll
    for (int e = 0; e < 2; e++) {
      float x = rmax[(4 * h) * 8 + 2 * t + e];
#pragma unroll
      for (int ww = 1; ww < 4; ww++) x = fmaxf(x, rmax[(4 * h + ww) * 8 + 2 * t + e]);
      mh[e] = x * cs;      // log2 units
    }
#endif
    STAMP(9, mh[0] + mh[1]);
    float lh[2] = {0.f, 0.f};
#pragma unroll
    for (int th = 0; th < NH64; th++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int j = 2 * t + (e & 1);
        const float mu = mh[e & 1] == -INFINITY ? 0.f : mh[e & 1];
        const float p = ex2(fmaf(st[th][e], cs, 8.f - mu));
#if !DNOSUM
        lh[e & 1] += p;
#endif
#if WMAX_ON
        const int slot = 32 * wi + slot_of(16 * th + g + 8 * (e >> 1));   // k-slice wi = this warp's 32 tokens
        const uint32_t pb = smem_u32(smem + OFF_P) + h * NTILE * 1024;
#else
        const int tok = 64 * th + 16 * wi + g + 8 * (e >> 1);
        const int kt = tok >> 7, tl = tok & 127;
        const int slot = (tl & ~31) | slot_of(tl & 31);
        const uint32_t pb = smem_u32(smem + OFF_P) + (h * NTILE + kt) * 1024;
#endif
        sts8(pb + j * 128 + ((((slot >> 4) ^ (j & 7)) << 4) | (slot & 15)), pack_e4m3x2(p, 0.f) & 0xffu);
      }
#if !DNOSUM
#pragma unroll
    for (int e = 0; e < 2; e++) {
      float x = lh[e];
      x += __shfl_xor_sync(FULL, x, 4); x += __shfl_xor_sync(FULL, x, 8); x += __shfl_xor_sync(FULL, x, 16);
      if (g == 0) rsum[w * 8 + 2 * t + e] = x;
    }
#endif
#if KFIRST_ON
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");   // V rows
    fence_async_smem();   // P^T generic stores -> wgmma
    __syncthreads();      // every thread's V rows + this warpgroup's P^T
    LOAD_VA();
#else
    fence_async_smem();   // P^T generic stores -> wgmma
    DSYNC(h);
#endif
    float lsum[2];
#if DNOSUM
    lsum[0] = lsum[1] = 256.f;   // records: o / 256 (unnormalized), see DNOSUM
#else
#pragma unroll
    for (int e = 0; e < 2; e++) {
      float x = 0.f;
#pragma unroll
      for (int ww = 0; ww < 4; ww++) x += rsum[(4 * h + ww) * 8 + 2 * t + e];
      lsum[e] = x;
    }
#endif
    STAMP(10, lsum[0] + lsum[1]);
    float o[4] = {0.f, 0.f, 0.f, 0.f};
#if WMAX_ON
    {
      float o4[4][4];
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 4; kb++)
        wgmma_m64n8k32_rs_z(o4[kb], va[kb], desc_sw128(smem_u32(smem + OFF_P) + h * NTILE * 1024 + 32 * kb));
      wg_commit();
      // combine weights from the 4 warps' maxima (written before the P^T barrier), while the wgmmas run
      float c4[4][2];
#pragma unroll
      for (int e = 0; e < 2; e++) {
        float m4[4], M = -INFINITY;
#pragma unroll
        for (int kb = 0; kb < 4; kb++) { m4[kb] = rmax[(4 * h + kb) * 8 + 2 * t + e] * cs; M = fmaxf(M, m4[kb]); }
        const float Mu = M == -INFINITY ? 0.f : M;
#pragma unroll
        for (int kb = 0; kb < 4; kb++) c4[kb][e] = ex2(m4[kb] - Mu);
        mh[e] = M;
      }
      wg_wait<0>();
#pragma unroll
      for (int kb = 0; kb < 4; kb++) {
        fence_regs4(o4[kb]);
#pragma unroll
        for (int e = 0; e < 4; e++) o[e] = fmaf(c4[kb][e & 1], o4[kb][e], o[e]);
      }
    }
#elif WSPLIT
    float ok4[SPAN / 32][4];
#pragma unroll
    for (int kb = 0; kb < SPAN / 32; kb++) ok4[kb][0] = ok4[kb][1] = ok4[kb][2] = ok4[kb][3] = 0.f;
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < SPAN / 32; kb++) {
      const uint32_t pb = smem_u32(smem + OFF_P) + (h * NTILE + (kb >> 2)) * 1024 + 32 * (kb & 3);
      wgmma_m64n8k32_rs(ok4[kb], va[kb], desc_sw128(pb), 0);
    }
    wg_commit();
    wg_wait<0>();
#pragma unroll
    for (int kb = 0; kb < SPAN / 32; kb++) {
      fence_regs4(ok4[kb]);
#pragma unroll
      for (int e = 0; e < 4; e++) o[e] += ok4[kb][e];
    }
#else
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < SPAN / 32; kb++) {
      const uint32_t pb = smem_u32(smem + OFF_P) + (h * NTILE + (kb >> 2)) * 1024 + 32 * (kb & 3);
      wgmma_m64n8k32_rs(o, va[kb], desc_sw128(pb), kb > 0);
    }
    wg_commit();
    wg_wait<0>();
    fence_regs4(o);
#endif
    STAMP(5, o[0]);
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const int j = 2 * t + e;
#if DPRE_ON
      const float il = mh[e] == -INFINITY ? 0.f : ex2(mh[e] - 8.f);   // 2^m / 256
#elif DNOSUM
      const float il = 1.f / 256.f;
#else
      const float il = lsum[e] > 0.f ? 1.f / lsum[e] : 0.f;
#endif
      uint8_t* rec = smem + OFF_STG + (8 * h + j) * REC;
      *(uint32_t*)(rec + 2 * (16 * wi + 2 * g)) = DPRE_ON ? bf2u(o[e] * il, o[2 + e] * il) : h2u(o[e] * il, o[2 + e] * il);
      if (wi == 0 && g == 0) *(float4*)(rec + 128) = make_float4(mh[e], lsum[e] * (1.f / 256.f), 0.f, 0.f);
    }
#if DPUSH_ON
    // this warpgroup's 8 rows -> their owners right away (warpgroup barrier only)
#if !SHQ_ON
    cl_wait();   // every CTA's record mbarrier is initialized (arrived long ago)
#endif
    DSYNC(h);
    {
      const uint32_t recv = smem_u32(smem + OFF_RECV), wtid = tid & 127;
      if (wtid < 72) {
        const int r = 8 * h + wtid / 9, c = wtid % 9;
        const uint4 v = *(const uint4*)(smem + OFF_STG + r * REC + 16 * c);
        const uint32_t dst = mapa(recv + rank * REC + 16 * c, r);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%2, %3, %4, %5}, [%1];"
                     :: "r"(dst), "r"(mapa(bar, r)), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
      }
    }
#endif
  }
#endif
#endif

#else
#if TSPL
  // ======================= verify, one head, 2 warpgroups x alternate tiles (each its own gathers), smem merge ======
  {
    const int wg = w >> 2, wi = w & 3;
    const uint32_t qa = smem_u32(smem + OFF_Q);
    const int j0 = 2 * wi, j1 = 2 * wi + 1;
    const int lim0 = seq + j0 - (WIN - 1), lim1 = seq + j1 - (WIN - 1);
    Tr tr;
    tr.init64(lane);
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    float o[32];
#pragma unroll
    for (int e = 0; e < 32; e++) o[e] = 0.f;
    constexpr int NK = NTILE / 2;
#pragma unroll 1
    for (int k = 0; k < NK; k++) {
      const int tile = 2 * k + wg;
      if (k + PD < NK) {   // PIPEVERIFY: own tile k + PD goes out before tile k is consumed
        int rq = rv[0];
#pragma unroll
        for (int i = 1; i < RPL; i++) if (i == k + PD) rq = rv[i];
        issue_q(k + PD, rq);
      }
      switch (min(NK - 1 - k, PD)) {   // groups committed so far: min(NK, k + PD + 1); tile k's is complete
        case 0: asm volatile("cp.async.wait_group 0;\n" ::: "memory"); break;
        case 1: asm volatile("cp.async.wait_group 1;\n" ::: "memory"); break;
        case 2: asm volatile("cp.async.wait_group 2;\n" ::: "memory"); break;
        default: asm volatile("cp.async.wait_group 3;\n" ::: "memory"); break;
      }
      fence_async_smem();
      named_sync(1 + wg, 128);
      float s[64];
      const uint32_t ka = smem_u32(smem + OFF_K) + tile * TILEB;
      wg_fence();
      wgmma_m64n128k32_ss(s, desc_kv(qa), desc_kv(ka), 0);
      wgmma_m64n128k32_ss(s, desc_kv(qa + 32), desc_kv(ka + 32), 1);
      wg_commit();
      const uint32_t vtb = smem_u32(smem + OFF_VT) + (wg * 2 + (k & 1)) * VT_HEAD;
      tr.run_head(smem_u32(smem + OFF_V) + tile * TILEB, vtb, wi);
      fence_async_smem();
      named_sync(1 + wg, 128);
      wg_wait<0>();
      fence_regs64(s);
      const int pos0 = t0 + 128 * tile;
      if (pos0 + 128 > seq || pos0 < seq + (L - 1) - (WIN - 1)) {
#pragma unroll
        for (int jb = 0; jb < 16; jb++)
#pragma unroll
          for (int e = 0; e < 2; e++) {
            const int p = pos0 + 8 * jb + 2 * t + e;
            if (p >= seq || p < lim0) s[4 * jb + e] = -INFINITY;
            if (p >= seq || p < lim1) s[4 * jb + 2 + e] = -INFINITY;
          }
      }
      float xa[4], xb[4];
#pragma unroll
      for (int q = 0; q < 4; q++) { xa[q] = fmaxf(s[16 * q], s[16 * q + 1]); xb[q] = fmaxf(s[16 * q + 2], s[16 * q + 3]); }
#pragma unroll
      for (int jb = 1; jb < 4; jb++)
#pragma unroll
        for (int q = 0; q < 4; q++) {
          xa[q] = fmaxf(xa[q], fmaxf(s[16 * q + 4 * jb], s[16 * q + 4 * jb + 1]));
          xb[q] = fmaxf(xb[q], fmaxf(s[16 * q + 4 * jb + 2], s[16 * q + 4 * jb + 3]));
        }
      const float x0 = quad_max(fmaxf(fmaxf(xa[0], xa[1]), fmaxf(xa[2], xa[3]))) * cs;
      const float x1 = quad_max(fmaxf(fmaxf(xb[0], xb[1]), fmaxf(xb[2], xb[3]))) * cs;
      const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
      const float u0 = n0 == -INFINITY ? 0.f : n0, u1 = n1 == -INFINITY ? 0.f : n1;
      const float al0 = ex2(m0 - u0), al1 = ex2(m1 - u1);
      m0 = n0; m1 = n1;
      const float b0 = 8.f - u0, b1 = 8.f - u1;
      float ra[4] = {0.f, 0.f, 0.f, 0.f}, rb[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int jb = 0; jb < 16; jb++) {
        s[4 * jb] = ex2(fmaf(s[4 * jb], cs, b0));
        s[4 * jb + 1] = ex2(fmaf(s[4 * jb + 1], cs, b0));
        s[4 * jb + 2] = ex2(fmaf(s[4 * jb + 2], cs, b1));
        s[4 * jb + 3] = ex2(fmaf(s[4 * jb + 3], cs, b1));
        ra[jb & 3] += s[4 * jb] + s[4 * jb + 1];
        rb[jb & 3] += s[4 * jb + 2] + s[4 * jb + 3];
      }
      l0 = fmaf(l0, al0, (ra[0] + ra[1]) + (ra[2] + ra[3]));
      l1 = fmaf(l1, al1, (rb[0] + rb[1]) + (rb[2] + rb[3]));
      uint32_t pa[16];
      pack_p(s, pa);
      float ot[32];
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 4; kb++) wgmma_m64n64k32_rs(ot, pa + 4 * kb, desc_sw128(vtb + 32 * kb), kb > 0);
      wg_commit();
      wg_wait<0>();
      fence_regs32(ot);
      fence_uregs16(pa);
#pragma unroll
      for (int e = 0; e < 32; e += 4) {
        o[e] = fmaf(o[e], al0, ot[e]); o[e + 1] = fmaf(o[e + 1], al0, ot[e + 1]);
        o[e + 2] = fmaf(o[e + 2], al1, ot[e + 2]); o[e + 3] = fmaf(o[e + 3], al1, ot[e + 3]);
      }
    }
    l0 = quad_sum(l0); l1 = quad_sum(l1);
    STAMP(5, o[0]);
    __syncthreads();   // both warpgroups are done with K/V (records overwrite them) and with their tiles
    float* xp = (float*)(smem + OFF_X) + (tid & 127) * 36;
    if (wg == 1) {
#pragma unroll
      for (int e = 0; e < 32; e += 4) *(float4*)(xp + e) = make_float4(o[e], o[e + 1], o[e + 2], o[e + 3]);
      *(float4*)(xp + 32) = make_float4(m0, m1, l0, l1);
    }
    __syncthreads();
    if (wg == 0) {
      const float4 ml = *(const float4*)(xp + 32);
      const float M0 = fmaxf(m0, ml.x), M1 = fmaxf(m1, ml.y);
      const float V0 = M0 == -INFINITY ? 0.f : M0, V1 = M1 == -INFINITY ? 0.f : M1;
      const float a0 = ex2(m0 - V0), c0 = ex2(ml.x - V0), a1 = ex2(m1 - V1), c1 = ex2(ml.y - V1);
#pragma unroll
      for (int e = 0; e < 32; e += 4) {
        const float4 x = *(const float4*)(xp + e);
        o[e] = o[e] * a0 + x.x * c0; o[e + 1] = o[e + 1] * a0 + x.y * c0;
        o[e + 2] = o[e + 2] * a1 + x.z * c1; o[e + 3] = o[e + 3] * a1 + x.w * c1;
      }
      const float L0 = l0 * a0 + ml.z * c0, L1 = l1 * a1 + ml.w * c1;
      const float i0 = L0 > 0.f ? 1.f / L0 : 0.f, i1 = L1 > 0.f ? 1.f / L1 : 0.f;
      uint8_t* recA = smem + OFF_STG + (j0 * 8 + g) * REC;
      uint8_t* recB = smem + OFF_STG + (j1 * 8 + g) * REC;
#pragma unroll
      for (int nb = 0; nb < 8; nb++) {
        *(uint32_t*)(recA + 2 * (8 * nb + 2 * t)) = h2u(o[4 * nb] * i0, o[4 * nb + 1] * i0);
        *(uint32_t*)(recB + 2 * (8 * nb + 2 * t)) = h2u(o[4 * nb + 2] * i1, o[4 * nb + 3] * i1);
      }
      if (t == 0) {
        *(float4*)(recA + 128) = make_float4(M0, L0 * (1.f / 256.f), 0.f, 0.f);
        *(float4*)(recB + 128) = make_float4(M1, L1 * (1.f / 256.f), 0.f, 0.f);
      }
    }
  }
#else
  // ======================= verify: warpgroup per kv head ================================================================
  {
    const int hl = w >> 2, wi = w & 3;
    const int kvh = hsel + hl;
    const uint32_t qa = smem_u32(smem + OFF_Q) + 64 * kvh * (HG == 2 ? 1 : 0);
    const int j0 = 2 * wi, j1 = 2 * wi + 1;
    const int lim0 = seq + j0 - (WIN - 1), lim1 = seq + j1 - (WIN - 1);
    Tr tr;
    if (HG == 2) tr.init(kvh, lane); else tr.init64(lane);
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    float o[32];
#pragma unroll
    for (int k = 0; k < 32; k++) o[k] = 0.f;
#pragma unroll 1
    for (int tile = 0; tile < NTILE; tile++) {
      switch (NTILE - 1 - tile) {   // this thread's groups 0..tile are complete
        case 0: asm volatile("cp.async.wait_group 0;\n" ::: "memory"); break;
        case 1: asm volatile("cp.async.wait_group 1;\n" ::: "memory"); break;
        case 2: asm volatile("cp.async.wait_group 2;\n" ::: "memory"); break;
        default: asm volatile("cp.async.wait_group 3;\n" ::: "memory"); break;
      }
      __syncthreads();
      float s[64];
      const uint32_t ka = smem_u32(smem + OFF_K) + tile * TILEB + 64 * kvh * (HG == 2 ? 1 : 0);
      wg_fence();
      wgmma_m64n128k32_ss(s, desc_kv(qa), desc_kv(ka), 0);
      wgmma_m64n128k32_ss(s, desc_kv(qa + 32), desc_kv(ka + 32), 1);
      wg_commit();
      // this head's V^T for the tile (the 4 warps of the warpgroup)
      const uint32_t vtb = smem_u32(smem + OFF_VT) + (tile & 1) * HG * VT_HEAD;
      tr.run_head(smem_u32(smem + OFF_V) + tile * TILEB, vtb, wi);
      fence_async_smem();
      VSYNC(hl);
      wg_wait<0>();
      fence_regs64(s);
      // mask: position p = t0 + 128 tile + 8 jb + 2t + e; row g (query j0), row g+8 (query j1)
      const int pos0 = t0 + 128 * tile;
      if (pos0 + 128 > seq || pos0 < seq + (L - 1) - (WIN - 1)) {
#pragma unroll
        for (int jb = 0; jb < 16; jb++)
#pragma unroll
          for (int e = 0; e < 2; e++) {
            const int p = pos0 + 8 * jb + 2 * t + e;
            if (p >= seq || p < lim0) s[4 * jb + e] = -INFINITY;
            if (p >= seq || p < lim1) s[4 * jb + 2 + e] = -INFINITY;
          }
      }
      float xa[4], xb[4];
#pragma unroll
      for (int q = 0; q < 4; q++) { xa[q] = fmaxf(s[16 * q], s[16 * q + 1]); xb[q] = fmaxf(s[16 * q + 2], s[16 * q + 3]); }
#pragma unroll
      for (int jb = 1; jb < 4; jb++)
#pragma unroll
        for (int q = 0; q < 4; q++) {
          xa[q] = fmaxf(xa[q], fmaxf(s[16 * q + 4 * jb], s[16 * q + 4 * jb + 1]));
          xb[q] = fmaxf(xb[q], fmaxf(s[16 * q + 4 * jb + 2], s[16 * q + 4 * jb + 3]));
        }
      const float x0 = quad_max(fmaxf(fmaxf(xa[0], xa[1]), fmaxf(xa[2], xa[3]))) * cs;
      const float x1 = quad_max(fmaxf(fmaxf(xb[0], xb[1]), fmaxf(xb[2], xb[3]))) * cs;
      const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
      const float u0 = n0 == -INFINITY ? 0.f : n0, u1 = n1 == -INFINITY ? 0.f : n1;
      const float al0 = ex2(m0 - u0), al1 = ex2(m1 - u1);
      m0 = n0; m1 = n1;
      const float b0 = 8.f - u0, b1 = 8.f - u1;
      float ra[4] = {0.f, 0.f, 0.f, 0.f}, rb[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int jb = 0; jb < 16; jb++) {
        s[4 * jb] = ex2(fmaf(s[4 * jb], cs, b0));
        s[4 * jb + 1] = ex2(fmaf(s[4 * jb + 1], cs, b0));
        s[4 * jb + 2] = ex2(fmaf(s[4 * jb + 2], cs, b1));
        s[4 * jb + 3] = ex2(fmaf(s[4 * jb + 3], cs, b1));
        ra[jb & 3] += s[4 * jb] + s[4 * jb + 1];
        rb[jb & 3] += s[4 * jb + 2] + s[4 * jb + 3];
      }
      l0 = fmaf(l0, al0, (ra[0] + ra[1]) + (ra[2] + ra[3]));
      l1 = fmaf(l1, al1, (rb[0] + rb[1]) + (rb[2] + rb[3]));
      uint32_t pa[16];
      pack_p(s, pa);
      float ot[32];
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 4; kb++) wgmma_m64n64k32_rs(ot, pa + 4 * kb, desc_sw128(vtb + VT_HEAD * kvh * (HG == 2 ? 1 : 0) + 32 * kb), kb > 0);
      wg_commit();
      wg_wait<0>();
      fence_regs32(ot);
      fence_uregs16(pa);
#pragma unroll
      for (int e = 0; e < 32; e += 4) {
        o[e] = fmaf(o[e], al0, ot[e]); o[e + 1] = fmaf(o[e + 1], al0, ot[e + 1]);
        o[e + 2] = fmaf(o[e + 2], al1, ot[e + 2]); o[e + 3] = fmaf(o[e + 3], al1, ot[e + 3]);
      }
      // V^T double buffer: tile t + 2 rewrites buffer t & 1 only after this warpgroup's PV(t) wait above
    }
    STAMP(5, o[0]);
    __syncthreads();   // both warpgroups are done with the K/V tiles: the records overwrite them
    // records: rows g (j0), g + 8 (j1) of head hl: cluster row r = hl*64 + j*8 + g; ot layout (row, dim 8nb + 2t + e)
    l0 = quad_sum(l0); l1 = quad_sum(l1);
    const float i0 = l0 > 0.f ? 1.f / l0 : 0.f, i1 = l1 > 0.f ? 1.f / l1 : 0.f;
    uint8_t* recA = smem + OFF_STG + (hl * 64 + j0 * 8 + g) * REC;
    uint8_t* recB = smem + OFF_STG + (hl * 64 + j1 * 8 + g) * REC;
#pragma unroll
    for (int nb = 0; nb < 8; nb++) {
      *(uint32_t*)(recA + 2 * (8 * nb + 2 * t)) = h2u(o[4 * nb] * i0, o[4 * nb + 1] * i0);
      *(uint32_t*)(recB + 2 * (8 * nb + 2 * t)) = h2u(o[4 * nb + 2] * i1, o[4 * nb + 3] * i1);
    }
    if (t == 0) { *(float4*)(recA + 128) = make_float4(m0, l0 * (1.f / 256.f), 0.f, 0.f); *(float4*)(recB + 128) = make_float4(m1, l1 * (1.f / 256.f), 0.f, 0.f); }
  }
#endif   // TSPL
#endif   // L == 1
  // ---------------- push: one bulk DSMEM copy per owner (own records; + the new-token records from the last CTA) ------
  fence_async_smem();
  __syncthreads();
#if ABL == 1
  if (tid < 32) a.out[(size_t)b * L * HQ * 64 + rank * 32 + tid] = __float2bfloat16(*(const float*)(smem + OFF_STG + 4 * tid));
  return;
#endif
#if GCOMB
  {
    // records -> global slots ws[cluster][rank][R][REC] (16 B per thread-step), then the sequence's arrival counter:
    // monotonic, release/acquire; wait until all CL CTAs of this group arrived in THIS launch (target = next multiple)
    uint8_t* gw = a.ws + ((size_t)clid * CL + rank) * R * REC;
    for (int i = tid; i < R * 9; i += NT) *(uint4*)(gw + 16 * i) = *(const uint4*)(smem + OFF_STG + 16 * i);
    __syncthreads();
    if (tid == 0) {
      int* cp = a.cnt + (31 - __clz(CL)) * 4096 + clid;   // per-CL partition: the counter moves in steps of CL only
      __threadfence();
      int old;
      asm volatile("atom.add.release.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(cp) : "memory");
      const int target = (old / CL + 1) * CL;
      int cur;
      do { asm volatile("ld.acquire.gpu.s32 %0, [%1];" : "=r"(cur) : "l"(cp) : "memory"); } while (cur - target < 0);
    }
    __syncthreads();
  }
  STAMP(6, 0.f);
#else
#if !SHQ_ON && !DPUSH_ON
  cl_wait();
#endif
  STAMP(6, 0.f);
#endif
#if GCOMB
#elif BULK
  // one bulk copy of this CTA's ROWS_OWN records per owner (rows of one owner are contiguous in the staging area)
  if (lane == 0) {
#pragma unroll 1
    for (int o = w; o < CL; o += NW)
      bulk_s2c(mapa(smem_u32(smem + OFF_RECV) + rank * ROWS_OWN * REC, o),
               smem_u32(smem + OFF_STG) + o * ROWS_OWN * REC, ROWS_OWN * REC, mapa(bar, o));
  }
#elif DPUSH_ON
#else
  {
    // st.async v4 per 16 B of the staged records: item i -> (record row r = i / 9, chunk c = i % 9)
    constexpr int NIT = R * 9;
    const uint32_t stg = smem_u32(smem + OFF_STG), recv = smem_u32(smem + OFF_RECV);
    for (int i = tid; i < NIT; i += NT) {
      const int nw = 0, ii = i;
      const int r = ii / 9, c = ii - 9 * (ii / 9);
      const int owner = r / ROWS_OWN, lr = r - owner * ROWS_OWN;
      const uint4 v = *(const uint4*)(smem + OFF_STG + (nw * R + r) * REC + 16 * c);
      const uint32_t dst = mapa(recv + ((nw ? CL : rank) * ROWS_OWN + lr) * REC + 16 * c, owner);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%2, %3, %4, %5}, [%1];"
                   :: "r"(dst), "r"(mapa(bar, owner)), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    }
  }
#endif
  // ---------------- owner: warp lr merges the NREC records of owned row lr (lanes = records, then 2 dims per lane) ---
#pragma unroll
  for (int i = 0; i < (ROWS_OWN + NW - 1) / NW; i++) {
    const int lr = w + i * NW;
    if (lr < ROWS_OWN) {
      const int r = rank * ROWS_OWN + lr;
      const int hh = r / (8 * L), j = (r / 8) % L, gg = r & 7;
      const int head = (hsel + hh) * 8 + gg;
      const size_t tokq = (size_t)b * L + j;
#if (FM || (DMERGE && DNOSUM && L == 1) || DPRE_ON) && !GCOMB
      // independent of the records: gate sigmoid and output address before the wait
      const float2 gfm = __bfloat1622float2(*(const __nv_bfloat162*)&graw[i]);
      const float g0 = __fdividef(1.f, 1.f + ex2(-gfm.x * 1.4426950408889634f));
      const float g1 = __fdividef(1.f, 1.f + ex2(-gfm.y * 1.4426950408889634f));
      __nv_bfloat162* const optr = (__nv_bfloat162*)(a.out + tokq * (HQ * 64) + head * 64 + 2 * lane);
#endif
#if NEWLATE_ON
      {
        // new-token partial of owned row lr (L == 1, one token): lane -> dims 2 lane, 2 lane + 1; p = 1, record
        // (m = s, o = v 2^s with DPRE, else o = v)
        const int kvh = hsel + hh, d0 = 2 * lane, ch = 4 * kvh + (d0 >> 4);
        float qv[4], kf[4], vf[4];
        e4m3x4_to_f(*(const uint16_t*)(smem + OFF_Q + gg * 128 + ((ch ^ (gg & 7)) << 4) + (d0 & 15)), qv);
        e4m3x4_to_f(*(const uint16_t*)(smem + OFF_NEW + kvh * 64 + d0), kf);
        e4m3x4_to_f(*(const uint16_t*)(smem + OFF_NEW + 128 + kvh * 64 + d0), vf);
        float sk = qv[0] * kf[0] + qv[1] * kf[1];
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) sk += __shfl_xor_sync(FULL, sk, off);
        const float mx = sk * cs;
        const float il = DPRE_ON ? ex2(mx) : 1.f;
        uint8_t* rec = smem + OFF_RECV + (CL * ROWS_OWN + lr) * REC;
        *(uint32_t*)(rec + 2 * d0) = DPRE_ON ? bf2u(vf[0] * il, vf[1] * il) : h2u(vf[0] * il, vf[1] * il);
        if (lane == 0) *(float4*)(rec + 128) = make_float4(mx, 1.f, 0.f, 0.f);
        __syncwarp();
      }
#endif
#if !GCOMB
      mbar_wait_cl(bar, 0);
#endif
      if (i == 0) STAMP(12, 0.f);
      const uint8_t* recs = smem + OFF_RECV + lr * REC;
#if ABL == 2
      *(uint32_t*)(a.out + tokq * (HQ * 64) + head * 64 + 2 * lane) = *(const uint32_t*)(recs + 4 * lane);
      continue;
#endif
#if GCOMB
      // records 0..CL-1 from the global slots (L2, cg), record CL (own new-token partial) from smem
      const uint8_t* grec = a.ws + ((size_t)clid * CL * R + r) * REC;     // record k at grec + k * R * REC
#define RECP(k) ((k) < CL ? grec + (size_t)(k) * R * REC : recs + (k) * ROWS_OWN * REC)
#define LD2(p, k) ((k) < CL ? __ldcg((const float2*)(p)) : *(const float2*)(p))
#define LDH(p, k) ((k) < CL ? __ldcg((const unsigned int*)(p)) : *(const unsigned int*)(p))
#else
#define RECP(k) (recs + (k) * ROWS_OWN * REC)
#define LD2(p, k) (*(const float2*)(p))
#define LDH(p, k) (*(const unsigned int*)(p))
#endif
#if FM && !GCOMB
      {
        // all loads first: every lane reads all NREC m's (broadcast) and its 2 dims of every record; lane k < NREC
        // also reads record k's (m, l) and computes its weight l_k 2^(m_k - M), shared through smem
        float mk[NREC];
        uint32_t hv[NREC];
#pragma unroll
        for (int k = 0; k < NREC; k++) {
          mk[k] = *(const float*)(recs + k * ROWS_OWN * REC + 128);
          hv[k] = *(const uint32_t*)(recs + k * ROWS_OWN * REC + 4 * lane);
        }
        float2 mlo = make_float2(-INFINITY, 0.f);
        if (lane < NREC) mlo = *(const float2*)(recs + lane * ROWS_OWN * REC + 128);
#pragma unroll
        for (int st = 1; st < NREC; st <<= 1)
#pragma unroll
          for (int k = 0; k + st < NREC; k += 2 * st) mk[k] = fmaxf(mk[k], mk[k + st]);
        const float Mu = mk[0] == -INFINITY ? 0.f : mk[0];
        float* wsc = (float*)(smem + OFF_WS) + w * 32;
        wsc[lane] = lane < NREC ? mlo.y * ex2(mlo.x - Mu) : 0.f;
        __syncwarp();
        float wk[(NREC + 3) & ~3];
#pragma unroll
        for (int q = 0; q < (NREC + 3) / 4; q++) {
          const float4 v = *(const float4*)(wsc + 4 * q);
          wk[4 * q] = v.x; wk[4 * q + 1] = v.y; wk[4 * q + 2] = v.z; wk[4 * q + 3] = v.w;
        }
        float oa[4] = {0.f, 0.f, 0.f, 0.f}, ob[4] = {0.f, 0.f, 0.f, 0.f}, la[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < NREC; k++) {
          const float2 f = __half22float2(*(const __half2*)&hv[k]);
          oa[k & 3] = fmaf(wk[k], f.x, oa[k & 3]);
          ob[k & 3] = fmaf(wk[k], f.y, ob[k & 3]);
          la[k & 3] += wk[k];
        }
        const float o0 = (oa[0] + oa[1]) + (oa[2] + oa[3]), o1 = (ob[0] + ob[1]) + (ob[2] + ob[3]);
        const float Ls = (la[0] + la[1]) + (la[2] + la[3]);
        // rmsnorm on the unnormalized sum: sum (sc o)^2 = sc^2 sum o^2
        float S = o0 * o0 + o1 * o1;
#pragma unroll
        for (int off = 16; off; off >>= 1) S += __shfl_xor_sync(FULL, S, off);
        const float sc = vsc / Ls;
        const float f = sc * rsqrtf(S * (sc * sc) * (1.f / 64.f) + a.eps);
        *optr = __floats2bfloat162_rn(o0 * f * g0, o1 * f * g1);
      }
      continue;
#endif
#if DPRE_ON && !GCOMB
      {
        // records = bf16 o * 2^m / 256 (absolute reference): o = sum_k rec_k, then one rescale by 2^-M
        float mt[NREC];
        uint32_t hv[NREC];
#pragma unroll
        for (int k = 0; k < NREC; k++) {
          mt[k] = *(const float*)(recs + k * ROWS_OWN * REC + 128);
          hv[k] = *(const uint32_t*)(recs + k * ROWS_OWN * REC + 4 * lane);
        }
        float oa[4] = {0.f, 0.f, 0.f, 0.f}, ob[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < NREC; k++) {
          oa[k & 3] += __uint_as_float(hv[k] << 16);
          ob[k & 3] += __uint_as_float(hv[k] & 0xffff0000u);
        }
#pragma unroll
        for (int st = 1; st < NREC; st <<= 1)
#pragma unroll
          for (int k = 0; k + st < NREC; k += 2 * st) mt[k] = fmaxf(mt[k], mt[k + st]);
        const float Mu = mt[0] == -INFINITY ? 0.f : mt[0];
        const float rsc = ex2(8.f - Mu);   // records carry 2^(m - 8): back to the 2^(s - M) scale
        const float o0 = ((oa[0] + oa[1]) + (oa[2] + oa[3])) * rsc, o1 = ((ob[0] + ob[1]) + (ob[2] + ob[3])) * rsc;
        float S = o0 * o0 + o1 * o1;
#pragma unroll
        for (int off = 16; off; off >>= 1) S += __shfl_xor_sync(FULL, S, off);
        const float f = vsc * rsqrtf(S * (vsc * vsc) * (1.f / 64.f) + a.eps);
        *optr = __floats2bfloat162_rn(o0 * f * g0, o1 * f * g1);
      }
      continue;
#elif DMERGE && DNOSUM && L == 1 && !GCOMB
      {
        float mk[NREC];
        uint32_t hv[NREC];
#pragma unroll
        for (int k = 0; k < NREC; k++) {
          mk[k] = *(const float*)(recs + k * ROWS_OWN * REC + 128);
          hv[k] = *(const uint32_t*)(recs + k * ROWS_OWN * REC + 4 * lane);
        }
#if DMERGE == 3
        const float mown = lane < NREC ? *(const float*)(recs + lane * ROWS_OWN * REC + 128) : -INFINITY;
#endif
        float mt[NREC];
#pragma unroll
        for (int k = 0; k < NREC; k++) mt[k] = mk[k];
#pragma unroll
        for (int st = 1; st < NREC; st <<= 1)
#pragma unroll
          for (int k = 0; k + st < NREC; k += 2 * st) mt[k] = fmaxf(mt[k], mt[k + st]);
        const float Mu = mt[0] == -INFINITY ? 0.f : mt[0];
#if DMERGE == 3
        const float wown = ex2(mown - Mu);
#endif
        float oa[4] = {0.f, 0.f, 0.f, 0.f}, ob[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < NREC; k++) {
#if DMERGE == 3
          const float wkk = __shfl_sync(FULL, wown, k);
#else
          const float wkk = ex2(mk[k] - Mu);
#endif
          const float2 f = __half22float2(*(const __half2*)&hv[k]);
          oa[k & 3] = fmaf(wkk, f.x, oa[k & 3]);
          ob[k & 3] = fmaf(wkk, f.y, ob[k & 3]);
        }
        const float o0 = (oa[0] + oa[1]) + (oa[2] + oa[3]), o1 = (ob[0] + ob[1]) + (ob[2] + ob[3]);
        float S = o0 * o0 + o1 * o1;
#pragma unroll
        for (int off = 16; off; off >>= 1) S += __shfl_xor_sync(FULL, S, off);
        const float f = vsc * rsqrtf(S * (vsc * vsc) * (1.f / 64.f) + a.eps);
        *optr = __floats2bfloat162_rn(o0 * f * g0, o1 * f * g1);
      }
      continue;
#endif
      // every lane reads all NREC (m, l) pairs (broadcast reads, no shuffle chains)
      float mk[NREC], lk[NREC];
#pragma unroll
      for (int k = 0; k < NREC; k++) { const float2 ml = LD2(RECP(k) + 128, k); mk[k] = ml.x; lk[k] = ml.y; }
      float M = mk[0];
#pragma unroll
      for (int k = 1; k < NREC; k++) M = fmaxf(M, mk[k]);
      const float Mu = M == -INFINITY ? 0.f : M;
      float Ls = 0.f, o0 = 0.f, o1 = 0.f;
#pragma unroll
      for (int k = 0; k < NREC; k++) {
#if DNOSUM && L == 1
        const float wkk = ex2(mk[k] - Mu);
#else
        const float wkk = lk[k] * ex2(mk[k] - Mu);
#endif
        Ls += wkk;
        const unsigned int hv = LDH(RECP(k) + 4 * lane, k);
        const float2 f = __half22float2(*(const __half2*)&hv);
        o0 = fmaf(wkk, f.x, o0); o1 = fmaf(wkk, f.y, o1);
      }
#if DNOSUM && L == 1
      const float sc = vsc;
#else
      const float sc = vsc / Ls;
#endif
      o0 *= sc; o1 *= sc;
      float s2 = o0 * o0 + o1 * o1;
#pragma unroll
      for (int off = 16; off; off >>= 1) s2 += __shfl_xor_sync(FULL, s2, off);
      const float rs = rsqrtf(s2 * (1.f / 64.f) + a.eps);
      const float2 gf = __bfloat1622float2(*(const __nv_bfloat162*)&graw[i]);
      const float s0 = __fdividef(1.f, 1.f + ex2(-gf.x * 1.4426950408889634f));
      const float s1 = __fdividef(1.f, 1.f + ex2(-gf.y * 1.4426950408889634f));
      const __nv_bfloat162 ov = __floats2bfloat162_rn(o0 * rs * s0, o1 * rs * s1);
      *(__nv_bfloat162*)(a.out + tokq * (HQ * 64) + head * 64 + 2 * lane) = ov;
    }
  }
  STAMP(7, 0.f);
#if PDL
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
"""
_A4D_SRC = (_a4rt_HELPERS + _a4rt_wgmma_ss("wgmma_m64n8k32_ss", "m64n8k32", 4) + _a4rt_wgmma_rs("wgmma_m64n8k32_rs", "m64n8k32", 4)
            + _a4rt_fence_regs("fence_regs4", 4) + _A4D_KERNEL)
_A4D_READY = {}
_A4D_INVF = {}
_A4D_NONPORT = set()


def _a4d_extra(B):
    # SHQ: Q tile computed once per cluster (st.async to all 16 CTAs), gathers issued right after the page rows;
    # DNOSUM: no softmax row sums (the output rmsnorm cancels the denominator, C42);
    # DPRE: records carry o 2^(m - 8) in bf16, so the owner merge is a plain sum (gate + output address precomputed);
    # DPUSH: each warpgroup pushes its 8 rows to their owners right after its PV (no CTA barrier first);
    # KFIRST (B >= 2): every K row is gathered first, in its own cp.async group, so QK + softmax overlap the V landing
    # (at B = 1 the Q / new-token path gates the math and the split only adds a barrier).
    d = {"DNOSUM": 1, "SHQ": 1, "DPRE": 1, "DPUSH": 1}
    if B >= 2:
        d["KFIRST"] = 1
    return d


def _a4d_smem_bytes(fm=0):
    span, nw, R = 128, 8, 16
    tot = 2 * span * 128 + 1024 + 2 * 1024 + nw * 2 * 8 * 4 + 32 * 8 + 2 * 128 + R * 144 + 17 * 1 * 144 + 16 + (nw * 128 if fm else 0)
    return tot + 1024


def _a4d_get_kernel(B, PAGE, pdl, spec):
    d = dict(L=1, CL=16, HG=2, NT=256, PAGE=PAGE, PDL=int(bool(pdl)), SPEC=int(bool(spec)), BULK=0, GCOMB=0, QFIRST=1,
             ABL=0, PD=2)
    d.update(_a4d_extra(B))
    return _a4rt_build(_A4D_SRC, "a4d_slide", d)


def _a4d_invf(theta, dev):
    key = (theta, str(dev))
    if key not in _A4D_INVF:
        _A4D_INVF[key] = (1.0 / (theta ** (torch.arange(0, 64, 2, device=dev).float() / 64))).contiguous()
    return _A4D_INVF[key]


def _a4d_eligible(cfg):
    if not (_A4_IMPORT_OK and cfg["window"] == 2048 and cfg["head_dim"] == 64 and cfg["num_q_heads"] == 16
            and cfg["num_kv_heads"] == 2 and cfg["q_len"] == 1 and 1 <= cfg["batch"] <= 32):
        return False
    B = cfg["batch"]
    key = (tuple(sorted(_a4d_extra(B).items())), B == 1, cfg["page_size"])
    if key not in _A4D_READY:
        ok = True
        try:
            for pdl in (False, True):
                _a4d_get_kernel(B, cfg["page_size"], pdl, False)
                if B == 1 and cfg["page_size"] == 1:
                    _a4d_get_kernel(B, cfg["page_size"], pdl, True)
        except Exception as e:  # noqa: BLE001
            print(f"[a4d] NVRTC build/load failed ({str(e).splitlines()[0][:160]!r}); decode sliding uses the A5 path")
            ok = False
        _A4D_READY[key] = ok
    return _A4D_READY[key]


class _a4d_Args(ctypes.Structure):
    _fields_ = [("qkv", ctypes.c_uint64), ("seq", ctypes.c_uint64), ("pt", ctypes.c_uint64), ("loc", ctypes.c_uint64),
                ("kc", ctypes.c_uint64), ("vc", ctypes.c_uint64), ("ksc", ctypes.c_uint64), ("vsc", ctypes.c_uint64),
                ("invf", ctypes.c_uint64), ("out", ctypes.c_uint64), ("pt_stride", ctypes.c_int32),
                ("qk_scale", ctypes.c_float), ("eps", ctypes.c_float), ("ts", ctypes.c_uint64), ("seq_guess", ctypes.c_int32),
                ("ws", ctypes.c_uint64), ("cnt", ctypes.c_uint64)]


def _a4d_launch(k, grid, block, smem, args, cluster, pdl):
    k.set_smem(smem)
    if id(k) not in _A4D_NONPORT:
        _a4rt_check(cu.cuFuncSetAttribute(k.fn, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1),
                    "non-portable cluster")
        _A4D_NONPORT.add(id(k))
    ptrs = (ctypes.c_void_p * 1)(ctypes.addressof(args))
    lc = cu.CUlaunchConfig()
    lc.gridDimX, lc.gridDimY, lc.gridDimZ = grid, 1, 1
    lc.blockDimX, lc.blockDimY, lc.blockDimZ = block, 1, 1
    lc.sharedMemBytes = smem
    lc.hStream = torch.cuda.current_stream().cuda_stream
    attrs = []
    at = cu.CUlaunchAttribute()
    at.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    at.value.clusterDim.x, at.value.clusterDim.y, at.value.clusterDim.z = cluster, 1, 1
    attrs.append(at)
    if pdl:
        at2 = cu.CUlaunchAttribute()
        at2.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        at2.value.programmaticStreamSerializationAllowed = 1
        attrs.append(at2)
    lc.attrs = attrs
    lc.numAttrs = len(attrs)
    _a4rt_check(cu.cuLaunchKernelEx(lc, k.fn, ctypes.addressof(ptrs), 0), "cuLaunchKernelEx")


def _a4d_sliding(data, pdl=False):
    cfg = data["config"]
    B = cfg["batch"]
    pt = data["page_table"]
    spec = B == 1 and cfg["page_size"] == 1      # R11: page rows guessed from page_table.shape (verified on device)
    k = _a4d_get_kernel(B, cfg["page_size"], pdl, spec)
    qkv = data["qkv"]
    dev = qkv.device
    out = torch.empty((B, 1, 16 * 64), dtype=torch.bfloat16, device=dev)
    args = _a4d_Args(qkv.data_ptr(), data["seq_lens"].data_ptr(), pt.data_ptr(), data["cache_loc"].data_ptr(),
                     data["k_cache"].data_ptr(), data["v_cache"].data_ptr(), data["k_scale"].data_ptr(),
                     data["v_scale"].data_ptr(), _a4d_invf(cfg["rope_theta"], dev).data_ptr(), out.data_ptr(),
                     pt.stride(0), cfg["sm_scale"] * cfg["qk_scale_factor"] * _a4d_LOG2E, 1e-5, 0, pt.shape[1] - 1, 0, 0)
    _a4d_launch(k, B * 16, 256, _a4d_smem_bytes(), args, 16, pdl)
    return out


_a4d_LOG2E = 1.4426950408889634

_ATTN_PDL = False


def kernel_fn(data: Inputs, pdl=False) -> torch.Tensor:
    global _ATTN_PDL
    _ATTN_PDL = bool(pdl)
    cfg = data["config"]
    if cfg["q_len"] > 8:
        return _chunked_q(data)
    if _a4_eligible(cfg):
        return _a4_full_attn_a4(data)
    if cfg["q_len"] == 1 and _a4d_eligible(cfg):
        return _a4d_sliding(data, _ATTN_PDL)
    conf = _a5_conf(cfg)
    if conf is not None:
        return _a5_sliding(data, conf, _ATTN_PDL)
    if cfg["q_len"] not in _NATIVE_L:
        return _chunked_q(data)
    if not _fast_ok(cfg):
        return _torch_fallback(data)
    sliding = cfg["window"] == 2048 and cfg["head_dim"] == 64 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] \
        and cfg["num_kv_heads"] % 2 == 0
    if sliding and cfg["q_len"] == 1:
        return _a3_sliding_decode(data)
    return _a1_kernel_fn(data)


# ======================================================================================================================
# S1 d1f: decode-1 full (batch 1, q_len 1, window 0, 16/2 heads, page 1) on a copy of the A4 L = 1 kernel with
#   (1) R11: the page rows of this CTA's tiles are loaded at entry from seq_guess = page_table width - q_len (host-side
#       shape, no data), verified against seq_lens by the producer itself; a miss takes the scheduled gather (exact),
#   (2) barriers at entry, the schedule on a consumer warp (the producer never waits for it on the fast path),
#   (3) paced issue: tile i goes out once tile i - PACE has landed (2 tiles in flight per CTA, 3 smem stages),
#   (4) the new-token unit counted in CTA 0's last piece ticket (no early ticket on CTA 0's critical path),
#   (5) no post-ticket fence (the finisher's L2 loads follow the acq_rel ticket + a CTA barrier).
# Same math as the A4 decode kernel (fp8 e4m3 Q/K/V/P, RREF-scaled red.add combine, rmsnorm * sigmoid(gate)).
# ======================================================================================================================
_s1d_HELPERS = r"""
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
typedef unsigned char uint8_t; typedef unsigned short uint16_t; typedef unsigned int uint32_t;
typedef unsigned long long uint64_t; typedef long long int64_t; typedef int int32_t;

#define DEVI __device__ __forceinline__
#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// wgmma smem descriptor: K-major, 128B swizzle, SBO = 1024 B (8 rows x 128 B), tile base 1024 B aligned
DEVI uint64_t desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

// mbarrier
DEVI void mbar_init(uint32_t a, int cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(cnt)); }
DEVI void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory"); }
#ifndef WATCHDOG
DEVI void mbar_wait(uint32_t a, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\n"
               "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n"
               "@!p bra WAIT_%=;\n}\n" :: "r"(a), "r"(parity) : "memory");
}
#else
DEVI uint64_t gtimer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI void mbar_wait(uint32_t a, uint32_t parity) {
  uint64_t t0 = gtimer();
  for (;;) {
    uint32_t ok;
    asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(a), "r"(parity) : "memory");
    if (ok) return;
    if (gtimer() - t0 > 500000000ull) {
      printf("WATCHDOG block %d thread %d bar@%u parity %u\n", blockIdx.x, threadIdx.x, a, parity);
      __trap();
    }
  }
}
#endif
DEVI void cp_async_arrive_noinc(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(a) : "memory"); }
DEVI void cp_async16(uint32_t dst, const void* src, int src_size) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_size) : "memory");
}
DEVI void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
DEVI void named_sync(int id, int cnt) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(cnt) : "memory"); }
template <int N> DEVI void reg_dealloc() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N)); }
template <int N> DEVI void reg_alloc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N)); }

DEVI void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEVI void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEVI void mma_e4m3_16832(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// two f32 -> e4m3x2 (lo = first arg in the low byte)
DEVI uint32_t pack_e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return (uint32_t)r;
}
DEVI uint32_t pack_e4m3x4(float b0, float b1, float b2, float b3) {
  return pack_e4m3x2(b0, b1) | (pack_e4m3x2(b2, b3) << 16);
}
DEVI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
DEVI uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r; }
DEVI void bulk_reduce_add_f32(void* gdst, uint32_t ssrc, uint32_t bytes) {
  asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;\n" :: "l"(gdst), "r"(ssrc), "r"(bytes) : "memory");
}
DEVI void bulk_commit() { asm volatile("cp.async.bulk.commit_group;\n" ::: "memory"); }
DEVI void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
DEVI void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
DEVI void red_add_v4(float* p, float a, float b, float c, float d) {
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
DEVI void red_add_v2(float* p, float a, float b) {
  asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};\n" :: "l"(p), "f"(a), "f"(b) : "memory");
}
DEVI void red_add_f32(float* p, float a) { asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" :: "l"(p), "f"(a) : "memory"); }
DEVI int atom_add_acqrel(int* p, int v) {
  int old; asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p), "r"(v) : "memory"); return old;
}
DEVI float4 ld_cg_f4(const float* p) {
  float4 v; asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
}
DEVI float ld_cg_f(const float* p) { float v; asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(p) : "memory"); return v; }
// e4m3 byte -> float (exact)
DEVI float e4m3_to_f(uint32_t b) {
  __nv_fp8_e4m3 x; x.__x = (__nv_fp8_storage_t)b; return (float)x;
}

__device__ __forceinline__ void wgmma_m64n128k32_ss_h(uint32_t* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]) : "l"(da), "l"(db), "r"(scale_d));
}

__device__ __forceinline__ void wgmma_m64n128k32_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(da), "l"(db), "r"(scale_d));
}

__device__ __forceinline__ void wgmma_m64n64k32_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(da), "l"(db), "r"(scale_d));
}

__device__ __forceinline__ void wgmma_m64n64k32_rs(float* d, const uint32_t* a, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void fence_regs64(float* d) {
  asm volatile("" : "+f"(d[0]) :: "memory");
  asm volatile("" : "+f"(d[1]) :: "memory");
  asm volatile("" : "+f"(d[2]) :: "memory");
  asm volatile("" : "+f"(d[3]) :: "memory");
  asm volatile("" : "+f"(d[4]) :: "memory");
  asm volatile("" : "+f"(d[5]) :: "memory");
  asm volatile("" : "+f"(d[6]) :: "memory");
  asm volatile("" : "+f"(d[7]) :: "memory");
  asm volatile("" : "+f"(d[8]) :: "memory");
  asm volatile("" : "+f"(d[9]) :: "memory");
  asm volatile("" : "+f"(d[10]) :: "memory");
  asm volatile("" : "+f"(d[11]) :: "memory");
  asm volatile("" : "+f"(d[12]) :: "memory");
  asm volatile("" : "+f"(d[13]) :: "memory");
  asm volatile("" : "+f"(d[14]) :: "memory");
  asm volatile("" : "+f"(d[15]) :: "memory");
  asm volatile("" : "+f"(d[16]) :: "memory");
  asm volatile("" : "+f"(d[17]) :: "memory");
  asm volatile("" : "+f"(d[18]) :: "memory");
  asm volatile("" : "+f"(d[19]) :: "memory");
  asm volatile("" : "+f"(d[20]) :: "memory");
  asm volatile("" : "+f"(d[21]) :: "memory");
  asm volatile("" : "+f"(d[22]) :: "memory");
  asm volatile("" : "+f"(d[23]) :: "memory");
  asm volatile("" : "+f"(d[24]) :: "memory");
  asm volatile("" : "+f"(d[25]) :: "memory");
  asm volatile("" : "+f"(d[26]) :: "memory");
  asm volatile("" : "+f"(d[27]) :: "memory");
  asm volatile("" : "+f"(d[28]) :: "memory");
  asm volatile("" : "+f"(d[29]) :: "memory");
  asm volatile("" : "+f"(d[30]) :: "memory");
  asm volatile("" : "+f"(d[31]) :: "memory");
  asm volatile("" : "+f"(d[32]) :: "memory");
  asm volatile("" : "+f"(d[33]) :: "memory");
  asm volatile("" : "+f"(d[34]) :: "memory");
  asm volatile("" : "+f"(d[35]) :: "memory");
  asm volatile("" : "+f"(d[36]) :: "memory");
  asm volatile("" : "+f"(d[37]) :: "memory");
  asm volatile("" : "+f"(d[38]) :: "memory");
  asm volatile("" : "+f"(d[39]) :: "memory");
  asm volatile("" : "+f"(d[40]) :: "memory");
  asm volatile("" : "+f"(d[41]) :: "memory");
  asm volatile("" : "+f"(d[42]) :: "memory");
  asm volatile("" : "+f"(d[43]) :: "memory");
  asm volatile("" : "+f"(d[44]) :: "memory");
  asm volatile("" : "+f"(d[45]) :: "memory");
  asm volatile("" : "+f"(d[46]) :: "memory");
  asm volatile("" : "+f"(d[47]) :: "memory");
  asm volatile("" : "+f"(d[48]) :: "memory");
  asm volatile("" : "+f"(d[49]) :: "memory");
  asm volatile("" : "+f"(d[50]) :: "memory");
  asm volatile("" : "+f"(d[51]) :: "memory");
  asm volatile("" : "+f"(d[52]) :: "memory");
  asm volatile("" : "+f"(d[53]) :: "memory");
  asm volatile("" : "+f"(d[54]) :: "memory");
  asm volatile("" : "+f"(d[55]) :: "memory");
  asm volatile("" : "+f"(d[56]) :: "memory");
  asm volatile("" : "+f"(d[57]) :: "memory");
  asm volatile("" : "+f"(d[58]) :: "memory");
  asm volatile("" : "+f"(d[59]) :: "memory");
  asm volatile("" : "+f"(d[60]) :: "memory");
  asm volatile("" : "+f"(d[61]) :: "memory");
  asm volatile("" : "+f"(d[62]) :: "memory");
  asm volatile("" : "+f"(d[63]) :: "memory");
}
__device__ __forceinline__ void fence_regs32(float* d) {
  asm volatile("" : "+f"(d[0]) :: "memory");
  asm volatile("" : "+f"(d[1]) :: "memory");
  asm volatile("" : "+f"(d[2]) :: "memory");
  asm volatile("" : "+f"(d[3]) :: "memory");
  asm volatile("" : "+f"(d[4]) :: "memory");
  asm volatile("" : "+f"(d[5]) :: "memory");
  asm volatile("" : "+f"(d[6]) :: "memory");
  asm volatile("" : "+f"(d[7]) :: "memory");
  asm volatile("" : "+f"(d[8]) :: "memory");
  asm volatile("" : "+f"(d[9]) :: "memory");
  asm volatile("" : "+f"(d[10]) :: "memory");
  asm volatile("" : "+f"(d[11]) :: "memory");
  asm volatile("" : "+f"(d[12]) :: "memory");
  asm volatile("" : "+f"(d[13]) :: "memory");
  asm volatile("" : "+f"(d[14]) :: "memory");
  asm volatile("" : "+f"(d[15]) :: "memory");
  asm volatile("" : "+f"(d[16]) :: "memory");
  asm volatile("" : "+f"(d[17]) :: "memory");
  asm volatile("" : "+f"(d[18]) :: "memory");
  asm volatile("" : "+f"(d[19]) :: "memory");
  asm volatile("" : "+f"(d[20]) :: "memory");
  asm volatile("" : "+f"(d[21]) :: "memory");
  asm volatile("" : "+f"(d[22]) :: "memory");
  asm volatile("" : "+f"(d[23]) :: "memory");
  asm volatile("" : "+f"(d[24]) :: "memory");
  asm volatile("" : "+f"(d[25]) :: "memory");
  asm volatile("" : "+f"(d[26]) :: "memory");
  asm volatile("" : "+f"(d[27]) :: "memory");
  asm volatile("" : "+f"(d[28]) :: "memory");
  asm volatile("" : "+f"(d[29]) :: "memory");
  asm volatile("" : "+f"(d[30]) :: "memory");
  asm volatile("" : "+f"(d[31]) :: "memory");
}
__device__ __forceinline__ void fence_uregs16(uint32_t* a) {
  asm volatile("" : "+r"(a[0]) :: "memory");
  asm volatile("" : "+r"(a[1]) :: "memory");
  asm volatile("" : "+r"(a[2]) :: "memory");
  asm volatile("" : "+r"(a[3]) :: "memory");
  asm volatile("" : "+r"(a[4]) :: "memory");
  asm volatile("" : "+r"(a[5]) :: "memory");
  asm volatile("" : "+r"(a[6]) :: "memory");
  asm volatile("" : "+r"(a[7]) :: "memory");
  asm volatile("" : "+r"(a[8]) :: "memory");
  asm volatile("" : "+r"(a[9]) :: "memory");
  asm volatile("" : "+r"(a[10]) :: "memory");
  asm volatile("" : "+r"(a[11]) :: "memory");
  asm volatile("" : "+r"(a[12]) :: "memory");
  asm volatile("" : "+r"(a[13]) :: "memory");
  asm volatile("" : "+r"(a[14]) :: "memory");
  asm volatile("" : "+r"(a[15]) :: "memory");
}
__device__ __forceinline__ void fence_uregs32(uint32_t* a) {
  asm volatile("" : "+r"(a[0]) :: "memory");
  asm volatile("" : "+r"(a[1]) :: "memory");
  asm volatile("" : "+r"(a[2]) :: "memory");
  asm volatile("" : "+r"(a[3]) :: "memory");
  asm volatile("" : "+r"(a[4]) :: "memory");
  asm volatile("" : "+r"(a[5]) :: "memory");
  asm volatile("" : "+r"(a[6]) :: "memory");
  asm volatile("" : "+r"(a[7]) :: "memory");
  asm volatile("" : "+r"(a[8]) :: "memory");
  asm volatile("" : "+r"(a[9]) :: "memory");
  asm volatile("" : "+r"(a[10]) :: "memory");
  asm volatile("" : "+r"(a[11]) :: "memory");
  asm volatile("" : "+r"(a[12]) :: "memory");
  asm volatile("" : "+r"(a[13]) :: "memory");
  asm volatile("" : "+r"(a[14]) :: "memory");
  asm volatile("" : "+r"(a[15]) :: "memory");
  asm volatile("" : "+r"(a[16]) :: "memory");
  asm volatile("" : "+r"(a[17]) :: "memory");
  asm volatile("" : "+r"(a[18]) :: "memory");
  asm volatile("" : "+r"(a[19]) :: "memory");
  asm volatile("" : "+r"(a[20]) :: "memory");
  asm volatile("" : "+r"(a[21]) :: "memory");
  asm volatile("" : "+r"(a[22]) :: "memory");
  asm volatile("" : "+r"(a[23]) :: "memory");
  asm volatile("" : "+r"(a[24]) :: "memory");
  asm volatile("" : "+r"(a[25]) :: "memory");
  asm volatile("" : "+r"(a[26]) :: "memory");
  asm volatile("" : "+r"(a[27]) :: "memory");
  asm volatile("" : "+r"(a[28]) :: "memory");
  asm volatile("" : "+r"(a[29]) :: "memory");
  asm volatile("" : "+r"(a[30]) :: "memory");
  asm volatile("" : "+r"(a[31]) :: "memory");
}
"""
_s1d_KERNEL = r"""
#define BN 128
#define HP (HKV / 2)
#define ROWB (HKV * 64)
#define R (8 * L)
#define QKV_STRIDE ((2 * HQ + 2 * HKV) * 64)
#define RAW_BYTES 32768
#define VT_BYTES 16384
#define OFF_RAW 0
#define OFF_VT (OFF_RAW + STAGES * RAW_BYTES)
#if L == 8
#define OFF_Q (OFF_VT + NVT * VT_BYTES)
#else
#define OFF_Q OFF_VT
#endif
#define Q_BYTES 17408
#if L == 8 && VBULK
#define STG_BYTES 33792   // per head: O [64][64] f32 (16 KB) + l [64] f32, 16896 B each
#else
#define STG_BYTES 0
#endif
#define OFF_STG (OFF_Q + Q_BYTES)
#define OFF_NEW (OFF_STG + STG_BYTES)
#define OFF_BAR (OFF_NEW + 2048)
#define OFF_FIN (OFF_BAR + 512)
#define OFF_SCHED (OFF_FIN + 256)
#define MAX_SEG 1024
#define SMEM_TOTAL (OFF_SCHED + 16 + 4 * (MAX_SEG + 1))
#define FULLMASK 0xffffffffu
#ifndef BSORT
#define BSORT 0
#endif
#ifndef D1F
#define D1F 0                    // decode-1 full: R11 page rows at entry from seq_guess (verified), rows in registers
#endif
#ifndef KCOPY
#define KCOPY 0                  // >1: K accumulator copies (CTA c adds into copy c % K), the finisher sums them
#endif
#ifndef FENCEK
#define FENCEK 0                 // ticket fences: bit0 fence.acq_rel.gpu instead of __threadfence, bit1 drop the post-ticket fence
#endif
#ifndef NTFOLD
#define NTFOLD 0                 // nseg == 1: CTA 0 counts its new-token unit in its last piece's ticket (no early ticket)
#endif
#ifndef NTPAD
#define NTPAD 0                  // nseg == 1: CTA 0 (new token) gets ~NTPAD fewer tiles (virtual pad tiles at the front)
#endif
#ifndef ETK
#define ETK 0                    // nseg == 1: early ticket (T election atomic in flight with the reds; D = published units)
#endif
#ifndef TSPLIT
#define TSPLIT 0                 // D1F == 2, nseg == 1, exact guess, seq >= G: token-granular split (equal bytes per CTA)
#endif
#if TSPLIT && !NTFOLD
#error TSPLIT needs NTFOLD (the new-token unit is counted in CTA 0's piece ticket)
#endif
#ifndef PACE
#define PACE 0                   // D1F == 2 fast path: tile i is issued only after tile i - PACE has landed (0 = off)
#endif
#ifndef KVSPLIT
#define KVSPLIT 0                // L = 1: separate landing barrier for V (B_VLAND): consumers start QK when K has landed
#endif
#ifndef D1NT
#define D1NT 8                   // max tiles per CTA on the D1F fast path
#endif
#ifndef DYN
#define DYN 0
#endif
#ifndef DYNSKEL
#define DYNSKEL 0
#endif
#ifndef XARR
#define XARR 0
#endif
#ifndef DYNSTAT
#define DYNSTAT 0
#endif
#ifndef DYNP
#define DYNP 0
#endif
#ifndef FEARLY
#define FEARLY 1
#endif
#ifndef NOATOM
#define NOATOM 0
#endif
#ifndef DYNBASEG
#define DYNBASEG 0
#endif
#ifndef PPH
#define PPH 0
#endif
#ifndef FDEPTH
#define FDEPTH 1
#endif
#ifndef FLATE
#define FLATE 0
#endif
#ifndef FHEAD
#define FHEAD 75                 // DYN: % of the fair share assigned statically
#endif
#ifndef CHA
#define CHA 4                    // DYN: pool chunk tiles (phase A)
#endif
#ifndef TAIL1
#define TAIL1 2                  // DYN: single-tile pool grabs per CTA (phase B)
#endif
#if L == 1 && BSORT == 2
// S1 band sort v4 (C39: random 128 B rows 3.33 TB/s, band-ordered 3.52): no extra warpgroup. After the schedule the
// (still idle) consumer warps load this CTA's page-table keys of tiles [NATT, n) into REGISTERS in one wave, count them
// per warp and band (smem atomics), scan, and scatter the low 16 bits into sorted16 (band = row >> 16 gives the rest);
// the producer gathers the first NATT tiles in natural order meanwhile, then sweeps the sorted list.
#ifndef NATT
#define NATT 1
#endif
#ifndef SORTCAP
#define SORTCAP 19456            // keys staged in ring stages NATT..3 (<= (4 - NATT) * 32 KB) and sorted16 (2 B each)
#endif
#define NBMAX 64
#define OFF_SORT ((SMEM_TOTAL + 15) & ~15)
#define OFF_SCNT (OFF_SORT + 2 * SORTCAP)      // u32 [256 threads][33]: private u16 band counter pairs
#define OFF_SMETA (OFF_SCNT + 4 * 256 * 33)   // int: [0] np, [4+4p..] (seg, a, e, pbase), [16 + b] tot, [160 + 65p + b] bt
#define SMETA_INTS (160 + 2 * 65)
#define NTHR 384
#define B_SORTED (2 * STAGES + 4 * NVT)
#define B_KEYS (2 * STAGES + 4 * NVT + 1)
#ifndef KWAIT
#define KWAIT 0                  // 1: producer holds its KV gathers until the staged keys landed
#endif
#if STAGES < 4 || 4 * (SORTCAP + 8) > (4 - NATT) * RAW_BYTES
#error "BSORT 2: the staged keys must fit in ring stages NATT..3"
#endif
#elif L == 1 && BSORT
// S1 band sort (C39: random 128 B rows 3.33 TB/s, band-ordered 3.52): a 4th warpgroup counting-sorts the page rows of
// this CTA's tiles [NATT, n) by band = row >> 16 (all CTAs then sweep the pool in lockstep); the producer gathers the
// first NATT tiles in natural order meanwhile, then reads rows from the sorted list.
#ifndef NATT
#define NATT 8
#endif
#ifndef SPREF
#define SPREF 1                  // L2 bulk prefetch of the CTA's page-table range at entry
#endif
#ifndef SDELAY
#define SDELAY 0                 // sorter passes start after the first natural tile landed
#endif
#ifndef SREG
#define SREG 56
#endif
#ifndef SORTCAP
#define SORTCAP 20480            // sorted entries (u16 low bits of the row; the band gives the high bits)
#endif
#define NBMAX 64                 // bands (pool rows < 64 * 65536); more -> natural order (host passes nbands = 0)
#define SCNT_STRIDE 66           // u16 counters [128 threads][66] (odd word stride: conflict-free column scans)
#define OFF_SORT ((SMEM_TOTAL + 15) & ~15)
#define OFF_SCNT (OFF_SORT + 2 * SORTCAP)
#define OFF_SMETA (OFF_SCNT + 2 * 128 * SCNT_STRIDE)  // int: [0] np, [4+4p..] (seg, a, e, pbase), [16..] tot[64], [80 + 65p ..] bt[p][65]
#define SMETA_INTS (80 + 2 * 65)
#define NTHR 512
#define B_SORTED (2 * STAGES + 4 * NVT)
#else
#define NTHR 384
#endif
#if COLDNI
#define COLD __device__ __noinline__
#else
#define COLD DEVI
#endif

struct Args {
  const __nv_bfloat16* qkv; const int* seq_lens; const int* pt; const long long* loc;
  uint8_t* kc; uint8_t* vc; const float* ksc; const float* vsc; __nv_bfloat16* out;
  float* acc_o; float* acc_l; int* cnt;
  int pt_stride; int nseg; float qk_scale; float eps; int* dbg; int ncopy; float* part_o; float* part_l;
  int nbands; int seq_guess;
};
// verify PLAIN combine: slot (c + seg) per (CTA, segment) piece, slot G + nseg + seg for the new-token unit
DEVI float* part_o_of(const Args& a, int sl, int h) { return a.part_o + ((size_t)sl * 2 + h) * R * 64; }
DEVI float* part_l_of(const Args& a, int sl, int h) { return a.part_l + ((size_t)sl * 2 + h) * R; }

// accumulator copy of this CTA (spreads same-address atomics over ncopy copies)
#if KCOPY > 1
DEVI float* acc_o_of(const Args& a, int slot) { return a.acc_o + ((size_t)(blockIdx.x % KCOPY) * a.nseg * 2 + slot) * R * 64; }
DEVI float* acc_l_of(const Args& a, int slot) { return a.acc_l + ((size_t)(blockIdx.x % KCOPY) * a.nseg * 2 + slot) * R; }
#else
DEVI float* acc_o_of(const Args& a, int slot) { return a.acc_o + ((size_t)(blockIdx.x % a.ncopy) * a.nseg * 2 + slot) * R * 64; }
DEVI float* acc_l_of(const Args& a, int slot) { return a.acc_l + ((size_t)(blockIdx.x % a.ncopy) * a.nseg * 2 + slot) * R; }
#endif

#ifdef TIMELINE
DEVI uint64_t gtime() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define STAMP(a, h, k) do { if ((threadIdx.x & 127) == 0) ((unsigned long long*)(a).dbg)[(blockIdx.x * 3 + (h)) * 16 + (k)] = gtime(); } while (0)
#else
#define STAMP(a, h, k) do {} while (0)
#endif
#ifdef WATCHDOG
#define PROG(a, v) do { if ((a).dbg) { asm volatile("st.volatile.global.u32 [%0], %1;" :: "l"((a).dbg + blockIdx.x * 12 + (threadIdx.x >> 5)), "r"((int)(v)) : "memory"); } } while (0)
#else
#define PROG(a, v) do {} while (0)
#endif

DEVI int ceil_div(int a, int b) { return (a + b - 1) / b; }

// segment tiles: max(1, ceil(seq / BN))
DEVI int seg_tiles(const int* seq_lens, int seg) { return max(1, ceil_div(seq_lens[seg / HP], BN)); }

DEVI uint32_t bar_addr(uint8_t* smem, int idx) { return smem_u32(smem + OFF_BAR + 8 * idx); }
#define B_KFULL(s) (s)
#define B_EMPTY(s) (STAGES + (s))
#define B_VFULL(v) (2 * STAGES + (v))
#define B_VTEMPTY(v) (2 * STAGES + NVT + (v))
#define B_VTRDY(v, h) (2 * STAGES + 2 * NVT + 2 * (v) + (h))
#define B_VLAND(s) (2 * STAGES + 2 * NVT + (s))      // L = 1 KVSPLIT only (the VTRDY slots are unused at L = 1)

DEVI float warp_quad_max(float x) {
  x = fmaxf(x, __shfl_xor_sync(FULLMASK, x, 1));
  return fmaxf(x, __shfl_xor_sync(FULLMASK, x, 2));
}
DEVI float quad_sum(float x) {
  x += __shfl_xor_sync(FULLMASK, x, 1);
  return x + __shfl_xor_sync(FULLMASK, x, 2);
}

// page-table row of token tok (clamped to seq-1: unmasked dependent loads; the cp.async keeps the real mask)
DEVI int page_row(const int* pt_b, int tok, int seq) {
  int tc = min(tok, max(seq - 1, 0));
#if PAGE == 1
  return pt_b[tc];
#else
  return pt_b[tc / PAGE] * PAGE + (tc % PAGE);
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// tile iterator shared by all roles (deterministic from the schedule in smem)
// ----------------------------------------------------------------------------------------------------------------
struct TileIt {
  int seg, t, ntl, b, hp, seq;
  DEVI void load(const Args& a, const int* seg_start, int s, int t0) {
    seg = s; t = t0; ntl = seg_start[s + 1] - seg_start[s]; b = s / HP; hp = s % HP; seq = a.seq_lens[b];
  }
  DEVI void next(const Args& a, const int* seg_start) {
    if (++t == ntl) {
      if (seg + 1 < a.nseg) load(a, seg_start, seg + 1, 0);
      else { seg++; t = 0; }
    }
  }
};

// ----------------------------------------------------------------------------------------------------------------
// producer warpgroup
// ----------------------------------------------------------------------------------------------------------------
DEVI uint32_t lds32(uint32_t addr) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr)); return v; }
DEVI void sts32(uint32_t addr, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(addr), "r"(v) : "memory"); }

#if L == 8
// V raw [tok][128 B] -> V^T [64 d][128 pos] fp8 per head, pos = token-permuted (perm). NTW transposer warps; warp tw
// handles head h = tw % 2 (and, with 4 warps, dim half xh = tw / 2). Thread (t = lane & 3, xl = lane >> 2) builds
// items of 4 words = 4 tokens {tb, tb+1, tb+8, tb+9} x 4 dims; addresses = per-thread registers + constants
struct Tr {
  int P[4], S[4];
  uint32_t sel0, sel1;
  DEVI void init(int h, int lane) {
    const int t = lane & 3, xl = lane >> 2, rot = xl >> 1;
    const int C = (4 * h + (xl >> 2)) ^ (2 * t);
    const int lbase = 2 * t * 128 + 4 * (xl & 3);
#pragma unroll
    for (int K = 0; K < 4; K++) P[K] = lbase + ((C ^ K) << 4);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int dd = 4 * xl + ((k + rot) & 3);
      S[k] = h * 8192 + dd * 128 + 4 * t + ((dd & 7) << 4);
    }
    // first-level byte selectors with the store rotation folded in (slot k holds dim 4x + ((k + rot) & 3))
    const int k0 = rot & 3, k1 = (rot + 1) & 3, k2 = (rot + 2) & 3, k3 = (rot + 3) & 3;
    sel0 = k0 | ((4 + k0) << 4) | (k1 << 8) | ((4 + k1) << 12);
    sel1 = k2 | ((4 + k2) << 4) | (k3 << 8) | ((4 + k3) << 12);
  }
  template <int NTW>
  DEVI void run(uint8_t* smem, int sj, int vj, int tw) const {
    const uint32_t vraw = smem_u32(smem + OFF_RAW + sj * RAW_BYTES + 16384);
    const uint32_t vtb = smem_u32(smem + OFF_VT + vj * VT_BYTES);
    uint32_t PP[4], SS[4];
#pragma unroll
    for (int K = 0; K < 4; K++) PP[K] = vraw + P[K];
    // dim half xh is per-warp with 4 transposer warps: select once (no dynamic register-array index)
    const uint32_t PX0 = (NTW == 4 && (tw >> 1)) ? PP[2] : PP[0], PX1 = (NTW == 4 && (tw >> 1)) ? PP[3] : PP[1];
#pragma unroll
    for (int k = 0; k < 4; k++) SS[k] = vtb + S[k];
    constexpr int NIT = 32 / NTW;
#pragma unroll
    for (int it = 0; it < NIT; it++) {
      // item bits: xh | kb (2) | half
      const int item = NTW == 2 ? it : (it << 1);
      const int xh = NTW == 2 ? (item & 1) : (tw >> 1);
      const int kb = (item >> 1) & 3, half = item >> 3;
      uint32_t r[4];
#pragma unroll
      for (int i = 0; i < 4; i++)
        r[i] = lds32((NTW == 4 ? ((i & 1) ? PX1 : PX0) : PP[2 * xh + (i & 1)]) + (32 * kb + 16 * half + 8 * (i >> 1) + (i & 1)) * 128);
      const uint32_t x0 = prmt(r[0], r[1], sel0), x1 = prmt(r[0], r[1], sel1);
      const uint32_t y0 = prmt(r[2], r[3], sel0), y1 = prmt(r[2], r[3], sel1);
      const uint32_t q[4] = {prmt(x0, y0, 0x5410), prmt(x0, y0, 0x7632), prmt(x1, y1, 0x5410), prmt(x1, y1, 0x7632)};
      const uint32_t kc16 = (2 * kb + half) << 4;
#pragma unroll
      for (int k = 0; k < 4; k++) sts32((SS[k] ^ kc16) + 4096 * xh, q[k]);
    }
  }
};

DEVI void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
// consumer-side V transpose (FA3): warp w of head h's warpgroup turns tokens 32w..32w+31 of the raw V rows into
// V^T [64 d][128 pos] (token-permuted): ldmatrix.trans (b16 = 2 dims) -> prmt 0x6420 / 0x7531 -> stmatrix
DEVI void transpose_v_wg(uint32_t vraw, uint32_t vt, int h, int w, int lane) {
  const int m = lane >> 3, rr = lane & 7;
  const int tok = 32 * w + 8 * m + rr;
  const uint32_t lrow = vraw + tok * 128;
#pragma unroll
  for (int c = 0; c < 4; c++) {
    uint32_t r0, r1, r2, r3;
    ldsm_x4_t(lrow + (((4 * h + c) ^ (tok & 7)) << 4), r0, r1, r2, r3);
    const int d = 16 * c + 2 * rr + (m & 1);
    const int chunk = 2 * w + (m >> 1);
    stsm_x4(vt + d * 128 + ((chunk ^ (d & 7)) << 4), prmt(r0, r1, 0x6420), prmt(r0, r1, 0x7531), prmt(r2, r3, 0x6420),
            prmt(r2, r3, 0x7531));
  }
}

DEVI void tr_step(uint8_t* smem, const Tr& tr, int j, int w, int lane) {
  const int sj = j % STAGES, vj = j % NVT;
  mbar_wait(bar_addr(smem, B_KFULL(sj)), (j / STAGES) & 1);
  mbar_wait(bar_addr(smem, B_VTEMPTY(vj)), ((j / NVT) & 1) ^ 1);
#if DBGP != 1
#if TRLDSM
  // ldmatrix.trans / prmt / stmatrix (FA3): warp w turns tokens 32w..32w+31 of both heads
  {
    const uint32_t vraw = smem_u32(smem + OFF_RAW + sj * RAW_BYTES + 16384);
    const uint32_t vtb = smem_u32(smem + OFF_VT + vj * VT_BYTES);
    transpose_v_wg(vraw, vtb, 0, w, lane);
    transpose_v_wg(vraw, vtb + 8192, 1, w, lane);
  }
#else
  tr.run<4>(smem, sj, vj, w);
#endif
#endif
  fence_async_smem();
  __syncwarp();
  if (lane == 0) {
    mbar_arrive(bar_addr(smem, B_VFULL(vj)));
    mbar_arrive(bar_addr(smem, B_EMPTY(sj)));
  }
}

// transposer-only warps (GW = 2 layout)
DEVI void transposer(const Args& a, uint8_t* smem, int n, int tw, int lane) {
  Tr tr; tr.init(tw & 1, lane);
  for (int j = 0; j < n; j++) {
    const int sj = j % STAGES, vj = j % NVT;
    mbar_wait(bar_addr(smem, B_KFULL(sj)), (j / STAGES) & 1);
    mbar_wait(bar_addr(smem, B_VTEMPTY(vj)), ((j / NVT) & 1) ^ 1);
#if DBGP != 1
    tr.run<2>(smem, sj, vj, tw);
#endif
    fence_async_smem();
    __syncwarp();
    if (lane == 0) {
      mbar_arrive(bar_addr(smem, B_VFULL(vj)));
      mbar_arrive(bar_addr(smem, B_EMPTY(sj)));
    }
  }
}
#endif

// gather warps (GW of them) cover the tile's BN tokens: TPW tokens per warp, RPL page rows per lane
#ifndef GW
#if L == 8
#define GW 2
#else
#define GW 4
#endif
#endif
#define TPW (BN / GW)
#define NTRW (GW == 4 ? 4 : 2)   // transposing warps (verify)
#define RPL (TPW / 32)

DEVI void gather(const Args& a, uint8_t* smem, const int* seg_start, int seg0, int t0, int n, int w, int lane) {
#if PPH
  unsigned long long pph_wait = 0; const unsigned long long pph_t0 = clock64();
#endif
  TileIt it; it.load(a, seg_start, seg0, t0);
#if L == 8 && GW == 4
  Tr tr; tr.init(w & 1, lane);
#endif
  int rv[RPL];  // page-table row of this lane's tokens; sign bit = masked (tok >= seq), loaded one tile ahead
#define FETCH()                                                                         \
  {                                                                                     \
    const int* ptb = a.pt + (size_t)it.b * a.pt_stride;                                 \
    _Pragma("unroll") for (int q = 0; q < RPL; q++) {                                   \
      const int tok = it.t * BN + TPW * w + 32 * q + lane;                              \
      const int row = page_row(ptb, tok, it.seq);                                       \
      rv[q] = tok < it.seq ? row : (row | (int)0x80000000);                             \
    }                                                                                   \
  }
#if L == 1 && FDEPTH > 1
  // page rows FDEPTH tiles ahead (the one-tile-ahead fetch exposes a page-table round trip per tile under load)
  int rq[FDEPTH], hq[FDEPTH];
#pragma unroll
  for (int k = 0; k < FDEPTH; k++) {
    rq[k] = (int)0x80000000; hq[k] = 0;
    if (k < n) { FETCH(); rq[k] = rv[0]; hq[k] = it.hp; it.next(a, seg_start); }
  }
  const int c = lane & 7;
  for (int i = 0; i < n; i++) {
    const int s = i % STAGES;
#define cur rq
    const int cur_hp = hq[0];
#else
  FETCH();
  int hp = it.hp;
  const int c = lane & 7;
  for (int i = 0; i < n; i++) {
    const int s = i % STAGES;
    int cur[RPL];
#pragma unroll
    for (int q = 0; q < RPL; q++) cur[q] = rv[q];
    const int cur_hp = hp;
#if XARR == 2
    const int cur_seg = it.seg, cur_t = it.t, cur_ntl = it.ntl;
#endif
    it.next(a, seg_start);
#if !FLATE
    if (i + 1 < n) { FETCH(); hp = it.hp; }
#endif
#endif
    PROG(a, 1000 + i * 10);
#if PPH
    const unsigned long long ph0 = clock64();
#endif
    mbar_wait(bar_addr(smem, B_EMPTY(s)), ((i / STAGES) & 1) ^ 1);
#if PPH
    pph_wait += clock64() - ph0;
#endif
    PROG(a, 1001 + i * 10);
    const uint32_t kdst = smem_u32(smem + OFF_RAW + s * RAW_BYTES);
#pragma unroll
    for (int q = 0; q < RPL; q++) {
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int tw = 4 * j + (lane >> 3);
        const int rr = __shfl_sync(FULLMASK, cur[q], tw);
        const int r = TPW * w + 32 * q + tw;
        const size_t src = (size_t)(rr & 0x7fffffff) * ROWB + cur_hp * 128 + c * 16;
        const uint32_t off = r * 128 + ((c ^ (r & 7)) << 4);
        const int sz = rr >= 0 ? 16 : 0;
        cp_async16(kdst + off, a.kc + src, sz);
        cp_async16(kdst + 16384 + off, a.vc + src, sz);
      }
    }
    cp_async_arrive_noinc(bar_addr(smem, B_KFULL(s)));
#if L == 1 && KVSPLIT
    cp_async_arrive_noinc(bar_addr(smem, B_VLAND(s)));
#endif
#if FLATE && !(L == 1 && FDEPTH > 1)
    if (i + 1 < n) { FETCH(); hp = it.hp; }
#endif
#if L == 1 && FDEPTH > 1
#undef cur
#pragma unroll
    for (int k = 0; k + 1 < FDEPTH; k++) { rq[k] = rq[k + 1]; hq[k] = hq[k + 1]; }
    if (i + FDEPTH < n) { FETCH(); rq[FDEPTH - 1] = rv[0]; hq[FDEPTH - 1] = it.hp; it.next(a, seg_start); }
#endif
#if XARR == 1
    if (w == 0 && lane == 0) { *(volatile int*)(smem + OFF_FIN + 8 * s) = it.seg; mbar_arrive(bar_addr(smem, B_KFULL(s))); }
#elif XARR == 2
    if (w == 0 && lane == 0) {
      const bool ps_ = (i == 0) || (cur_t == 0), pe_ = (i == n - 1) || (cur_t == cur_ntl - 1);
      *(volatile int*)(smem + OFF_FIN + 8 * s) = cur_seg;
      *(volatile int*)(smem + OFF_FIN + 8 * s + 4) = cur_t | (ps_ ? (1 << 24) : 0) | (pe_ ? (1 << 25) : 0);
      mbar_arrive(bar_addr(smem, B_KFULL(s)));
    }
#endif
    if (i == 0) STAMP(a, 0, 14);
#if L == 8 && GW == 4 && !VTCONS
    if (i >= LAG) tr_step(smem, tr, i - LAG, w, lane);
#endif
  }
#if XARR == 2
  {
    const int s = n % STAGES;
    mbar_wait(bar_addr(smem, B_EMPTY(s)), ((n / STAGES) & 1) ^ 1);
    if (w == 0 && lane == 0) { *(volatile int*)(smem + OFF_FIN + 8 * s) = 0; *(volatile int*)(smem + OFF_FIN + 8 * s + 4) = (1 << 26); }
    __syncwarp();
    mbar_arrive(bar_addr(smem, B_KFULL(s)));
    if (w == 0 && lane == 0) mbar_arrive(bar_addr(smem, B_KFULL(s)));
  }
#endif
#if L == 1
  STAMP(a, 0, 1);
#endif
#if PPH
  if (w == 0 && lane == 0 && a.dbg) { ((unsigned long long*)a.dbg)[blockIdx.x * 4] = pph_wait; ((unsigned long long*)a.dbg)[blockIdx.x * 4 + 1] = clock64() - pph_t0; ((unsigned long long*)a.dbg)[blockIdx.x * 4 + 2] = n; }
#endif
#if L == 8 && GW == 4 && !VTCONS
  for (int j = max(n - LAG, 0); j < n; j++) tr_step(smem, tr, j, w, lane);
#endif
#undef FETCH
}


#if L == 1 && BSORT
DEVI void lds_u16(uint32_t addr, uint32_t& v) { uint16_t x; asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(x) : "r"(addr)); v = x; }
DEVI void sts_u16(uint32_t addr, uint32_t v) { asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(addr), "h"((uint16_t)v) : "memory"); }
// thread-private band counters: u16 pairs in u32 words; the low/high half is selected by the band parity (no carry:
// every count / offset stays < 65536). Smem atomics pipeline (no ld -> st round trip per key).
DEVI void cnt_inc(uint32_t mycnt, int band) {
  asm volatile("red.shared.add.u32 [%0], %1;\n" :: "r"(mycnt + 4 * (band >> 1)), "r"(1u << (16 * (band & 1))) : "memory");
}
DEVI uint32_t cnt_fetch_inc(uint32_t mycnt, int band) {
  uint32_t old;
  asm volatile("atom.shared.add.u32 %0, [%1], %2;\n" : "=r"(old) : "r"(mycnt + 4 * (band >> 1)), "r"(1u << (16 * (band & 1))) : "memory");
  return (old >> (16 * (band & 1))) & 0xffffu;
}

#if BSORT == 1
// sorter warpgroup (128 threads): L2 bulk prefetch of this CTA's page-table range at entry, then per sorted piece p
// (<= 2): thread-private band histograms over a lane-strided set of key quads (uint4 loads, 8-deep batches), column
// scans -> counting sort of the piece's rows by band into sorted16[pbase_p + ...] (order inside a band: arbitrary)
DEVI void bulk_prefetch_l2(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(p), "r"(bytes) : "memory");
}
DEVI void sorter(const Args& a, uint8_t* smem, const int* seg_start, int seg0, int t0, int n, int tid) {
  int* meta = (int*)(smem + OFF_SMETA);
  const uint32_t cnt0 = smem_u32(smem + OFF_SCNT);
  const uint32_t srt0 = smem_u32(smem + OFF_SORT);
  const int nb = a.nbands;
  const int w = tid >> 5, lane = tid & 31;
  int np = 0, cap = SORTCAP;
  int ps0 = 0, pa0 = 0, pe0 = 0, pb0 = 0, ps1 = 0, pa1 = 0, pe1 = 0, pb1 = 0;
  {
    int seg = seg0, t = t0, i = 0;
    while (i < n && seg < a.nseg) {
      const int ntl = seg_start[seg + 1] - seg_start[seg];
      const int npiece = min(ntl - t, n - i);
      const int seq = a.seq_lens[seg / HP];
      // L2 prefetch of the piece's page-table entries (natural tiles included: the producer's FETCH hits L2 too)
      if (tid == 0 && SPREF) {
        const int lo_t = t * BN, hi_t = min((t + npiece) * BN, seq);
        if (hi_t > lo_t) {
          const int* base = a.pt + (size_t)(seg / HP) * a.pt_stride + lo_t;
          const unsigned long long s0 = (unsigned long long)base & ~15ull;
          const unsigned long long s1 = ((unsigned long long)(base + (hi_t - lo_t)) + 15ull) & ~15ull;
          for (unsigned long long x = s0; x < s1; x += 65536ull)
            bulk_prefetch_l2((const void*)x, (uint32_t)min(65536ull, s1 - x));
        }
      }
      if (nb > 0 && nb <= NBMAX && np < 2) {
        const int tf = t + max(0, NATT - i);
        if (tf < t + npiece) {
          const int a0 = tf * BN, e0 = min(min((t + npiece) * BN, seq), a0 + cap);
          if (e0 > a0) {
            if (np == 0) { ps0 = seg; pa0 = a0; pe0 = e0; pb0 = SORTCAP - cap; }
            else { ps1 = seg; pa1 = a0; pe1 = e0; pb1 = SORTCAP - cap; }
            cap -= e0 - a0; np++;
          }
        }
      }
      i += npiece; seg++; t = 0;
    }
  }
#if SDELAY
  // start the passes once the first natural tile landed (its KV gathers then have the DRAM queues first)
  mbar_wait(bar_addr(smem, B_KFULL(0)), 0);
#endif
  for (int p = 0; p < np; p++) {
    const int pseg_ = p ? ps1 : ps0, pa_ = p ? pa1 : pa0, pe_ = p ? pe1 : pe0, pb_ = p ? pb1 : pb0;
    const int K = pe_ - pa_;
    const long long gb = (long long)(pseg_ / HP) * a.pt_stride;   // page-table int index of the segment's token 0
    const int4* pt4 = (const int4*)a.pt;                              // 16 B quads of the whole table (aligned)
    const long long q0 = (gb + pa_) >> 2, q1 = (gb + pe_ + 3) >> 2;   // quads covering keys [pa_, pe_)
    const uint32_t mycnt = cnt0 + tid * SCNT_STRIDE * 2;
    for (int k = 0; k < nb; k += 2) asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(mycnt + 2 * k), "r"(0u) : "memory");
    // pass 1: histogram
    for (long long qb = q0 + tid; qb < q1; qb += 8 * 128) {
      int4 v[8];
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const long long qq = qb + 128 * j;
        v[j] = qq < q1 ? __ldcg(pt4 + qq) : make_int4(-1, -1, -1, -1);
      }
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int base = (int)(4 * (qb + 128 * j) - gb);
        const int rr[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
        for (int e = 0; e < 4; e++)
          if (base + e >= pa_ && base + e < pe_) cnt_inc(mycnt, rr[e] >> 16);
      }
    }
    named_sync(5, 128);
    // pass 2: exclusive scan over threads per band (warp w: bands w, w+4, ...), band totals
    for (int b = w; b < nb; b += 4) {
      uint32_t v[4], sum = 0;
#pragma unroll
      for (int j = 0; j < 4; j++) { lds_u16(cnt0 + ((4 * lane + j) * SCNT_STRIDE + b) * 2, v[j]); sum += v[j]; }
      uint32_t inc = sum;
#pragma unroll
      for (int m = 1; m < 32; m <<= 1) { const uint32_t u = __shfl_up_sync(FULLMASK, inc, m); if (lane >= m) inc += u; }
      uint32_t ex = inc - sum;
#pragma unroll
      for (int j = 0; j < 4; j++) { sts_u16(cnt0 + ((4 * lane + j) * SCNT_STRIDE + b) * 2, ex); ex += v[j]; }
      if (lane == 31) meta[16 + b] = (int)inc;
    }
    named_sync(5, 128);
    if (w == 0) {
      const int b0 = 2 * lane;
      const int x0 = b0 < nb ? meta[16 + b0] : 0, x1 = b0 + 1 < nb ? meta[16 + b0 + 1] : 0;
      int inc = x0 + x1;
#pragma unroll
      for (int m = 1; m < 32; m <<= 1) { const int u = __shfl_up_sync(FULLMASK, inc, m); if (lane >= m) inc += u; }
      const int ex = inc - x0 - x1;
      int* bt = meta + 80 + 65 * p;
      if (b0 < nb) bt[b0] = ex;
      if (b0 + 1 < nb) bt[b0 + 1] = ex + x0;
      if (lane == 0) bt[nb] = K;
    }
    named_sync(5, 128);
    // pass 3: scatter (L2-resident re-read, same key -> thread assignment as pass 1)
    const int* bt = meta + 80 + 65 * p;
    const uint32_t sbase = srt0 + 2 * pb_;
    for (long long qb = q0 + tid; qb < q1; qb += 8 * 128) {
      int4 v[8];
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const long long qq = qb + 128 * j;
        v[j] = qq < q1 ? __ldcg(pt4 + qq) : make_int4(-1, -1, -1, -1);
      }
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int base = (int)(4 * (qb + 128 * j) - gb);
        const int rr[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
        for (int e = 0; e < 4; e++) {
          if (base + e >= pa_ && base + e < pe_) {
            const int band = rr[e] >> 16;
            const uint32_t c = cnt_fetch_inc(mycnt, band);
            sts_u16(sbase + 2 * (bt[band] + (int)c), (uint32_t)rr[e] & 0xffffu);
          }
        }
      }
    }
    named_sync(5, 128);
  }
  if (tid == 0) {
    meta[0] = np;
    meta[4] = ps0; meta[5] = pa0; meta[6] = pe0; meta[7] = pb0;
    meta[8] = ps1; meta[9] = pa1; meta[10] = pe1; meta[11] = pb1;
  }
  named_sync(5, 128);
  STAMP(a, 0, 2);
  mbar_arrive(bar_addr(smem, B_SORTED));   // all 128 threads (count 128): every thread's smem writes precede
}

#endif  // BSORT == 1
#endif
#if L == 1 && BSORT == 2
// band sort (both consumer warpgroups, ct = 0..255), run once after the schedule. The page rows of CTA tiles
// [NATT, n) (<= 2 pieces, <= SORTCAP keys) land in ring stages 1-3 by TMA bulk copies issued right after the schedule
// (ahead of the producer's first KV gathers in the DRAM queues); thread-PRIVATE band counters (u16 pairs, 33-word
// stride: conflict-free) -> pass 1 red, pass 2 column scans, pass 3 atom + scatter of the low 16 bits into sorted16.
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void csort(const Args& a, uint8_t* smem, const int* seg_start, int seg0, int t0, int n, int ct) {
  int* meta = (int*)(smem + OFF_SMETA);
  const uint32_t srt0 = smem_u32(smem + OFF_SORT);
  const uint32_t cnt0 = smem_u32(smem + OFF_SCNT);
  uint32_t* cntw = (uint32_t*)(smem + OFF_SCNT);
  const int* kst = (const int*)(smem + OFF_RAW + NATT * RAW_BYTES);     // staged keys (stages NATT..3)
  const uint32_t kst0 = smem_u32(smem + OFF_RAW + NATT * RAW_BYTES);
  const int nb = a.nbands;
  const int gw = ct >> 5, lane = ct & 31;
  int np = 0, cap = SORTCAP;
  int ps0 = 0, pa0 = 0, pe0 = 0, ps1 = 0, pa1 = 0, pe1 = 0;
  if (nb > 0 && nb <= NBMAX) {
    int seg = seg0, t = t0, i = 0;
    while (i < n && np < 2 && seg < a.nseg) {
      const int ntl = seg_start[seg + 1] - seg_start[seg];
      const int npiece = min(ntl - t, n - i);
      const int seq = a.seq_lens[seg / HP];
      const int tf = t + max(0, NATT - i);
      if (tf < t + npiece) {
        const int a0 = tf * BN, e0 = min(min((t + npiece) * BN, seq), a0 + cap);
        if (e0 > a0) {
          if (np == 0) { ps0 = seg; pa0 = a0; pe0 = e0; } else { ps1 = seg; pa1 = a0; pe1 = e0; }
          cap -= e0 - a0; np++;
        }
      }
      i += npiece; seg++; t = 0;
    }
  }
  const int K0 = np > 0 ? pe0 - pa0 : 0, K1 = np > 1 ? pe1 - pa1 : 0;
  // staged layout: piece p's 16 B-aligned span starts at kofs[p] (ints); its first key at kofs[p] + sk[p]
  const int* g0 = a.pt + (size_t)(ps0 / HP) * a.pt_stride + pa0;
  const int* g1 = a.pt + (size_t)(ps1 / HP) * a.pt_stride + pa1;
  const int sk0 = (int)(((unsigned long long)g0 & 15ull) >> 2), sk1 = (int)(((unsigned long long)g1 & 15ull) >> 2);
  const int n0 = (sk0 + K0 + 3) & ~3, n1 = (sk1 + K1 + 3) & ~3;   // ints copied (multiples of 4)
  const int kofs1 = n0;
  const uint32_t kbar = bar_addr(smem, B_KEYS);
  if (ct == 0) {
    const uint32_t bytes = 4u * (uint32_t)((np > 0 ? n0 : 0) + (np > 1 ? n1 : 0));
    mbar_expect_tx(kbar, bytes);                         // the single arrive of this phase (count 1)
    for (int p = 0; p < np; p++) {
      const int* gs = (p ? g1 : g0) - (p ? sk1 : sk0);
      const int nn = p ? n1 : n0;
      const uint32_t dst = kst0 + 4u * (uint32_t)(p ? kofs1 : 0);
      for (int o = 0; o < nn; o += 8192) bulk_g2s(dst + 4u * o, gs + o, 4u * (uint32_t)min(8192, nn - o), kbar);
    }
  }
  // private counters: zero (33 words per thread, the 33rd = padding)
#pragma unroll
  for (int k = 0; k < 33; k++) cntw[ct * 33 + k] = 0u;
  mbar_wait(kbar, 0);
#ifdef TIMELINE
  if (ct == 0) ((unsigned long long*)a.dbg)[(blockIdx.x * 3 + 1) * 16 + 6] = gtime();
#endif
  int* bt_all = meta + 160;
  for (int p = 0; p < np; p++) {
    const int K = p ? K1 : K0;
    const int* kp = kst + (p ? kofs1 + sk1 : sk0);
    if (p) {
#pragma unroll
      for (int k = 0; k < 33; k++) cntw[ct * 33 + k] = 0u;
    }
    // pass 1: private counts
    for (int idx = ct; idx < K; idx += 256) {
      const int bd = kp[idx] >> 16;
      asm volatile("red.shared.add.u32 [%0], %1;\n" :: "r"(cnt0 + 4 * (ct * 33 + (bd >> 1))), "r"(1u << (16 * (bd & 1))) : "memory");
    }
    named_sync(6, 256);
    // pass 2a: per band (warp gw: bands gw, gw+8, ...): exclusive scan over threads t = 32 r + lane, band totals
    for (int bd = gw; bd < nb; bd += 8) {
      const int wd = bd >> 1, sh = 16 * (bd & 1);
      uint32_t run = 0;
#pragma unroll
      for (int r = 0; r < 8; r++) {
        const int t = 32 * r + lane;
        const uint32_t wv = cntw[t * 33 + wd];
        const uint32_t c = (wv >> sh) & 0xffffu;
        uint32_t inc = c;
#pragma unroll
        for (int m = 1; m < 32; m <<= 1) { const uint32_t u = __shfl_up_sync(FULLMASK, inc, m); if (lane >= m) inc += u; }
        const uint32_t ex = run + inc - c;
        cntw[t * 33 + wd] = (wv & ~(0xffffu << sh)) | (ex << sh);
        run += __shfl_sync(FULLMASK, inc, 31);
      }
      if (lane == 0) meta[16 + bd] = (int)run;
    }
    named_sync(6, 256);
    // pass 2b: band starts (warp 0)
    int* bt = bt_all + 65 * p;
    if (gw == 0) {
      const int b0 = 2 * lane;
      const int x0 = b0 < nb ? meta[16 + b0] : 0, x1 = b0 + 1 < nb ? meta[16 + b0 + 1] : 0;
      int inc = x0 + x1;
#pragma unroll
      for (int m = 1; m < 32; m <<= 1) { const int u = __shfl_up_sync(FULLMASK, inc, m); if (lane >= m) inc += u; }
      const int ex = inc - x0 - x1;
      if (b0 < nb) bt[b0] = ex;
      if (b0 + 1 < nb) bt[b0 + 1] = ex + x0;
      if (lane == 0) bt[nb] = K;
    }
    named_sync(6, 256);
    // pass 3: scatter (private atom -> position; 8-key batches keep the atomics in flight)
    const uint32_t sbase = srt0 + 2 * (p ? K0 : 0);
    for (int i0 = ct; i0 < K; i0 += 256 * 8) {
      uint32_t pos[8];
      int kv[8];
#pragma unroll
      for (int jj = 0; jj < 8; jj++) {
        const int idx = i0 + 256 * jj;
        pos[jj] = 0xffffffffu; kv[jj] = 0;
        if (idx < K) {
          kv[jj] = kp[idx];
          const int bd = kv[jj] >> 16;
          uint32_t old;
          asm volatile("atom.shared.add.u32 %0, [%1], %2;\n" : "=r"(old) : "r"(cnt0 + 4 * (ct * 33 + (bd >> 1))), "r"(1u << (16 * (bd & 1))) : "memory");
          pos[jj] = ((old >> (16 * (bd & 1))) & 0xffffu) + (uint32_t)bt[bd];
        }
      }
#pragma unroll
      for (int jj = 0; jj < 8; jj++)
        if (pos[jj] != 0xffffffffu) sts_u16(sbase + 2 * pos[jj], (uint32_t)kv[jj] & 0xffffu);
    }
    named_sync(6, 256);
  }
  if (ct == 0) {
    meta[0] = np;
    meta[4] = ps0; meta[5] = pa0; meta[6] = pe0; meta[7] = 0;
    meta[8] = ps1; meta[9] = pa1; meta[10] = pe1; meta[11] = K0;
  }
  named_sync(6, 256);
  if (ct == 0) STAMP(a, 0, 2);
  mbar_arrive(bar_addr(smem, B_SORTED));   // count 256
}
#endif
#if L == 1 && BSORT
// producer with band-sorted rows for CTA tiles >= NATT (identical gathers / barriers otherwise)
#if BSORT == 2
#define BT_OFF 160
#else
#define BT_OFF 80
#endif
DEVI void gather_sorted(const Args& a, uint8_t* smem, const int* seg_start, int seg0, int t0, int n, int w, int lane) {
  TileIt it; it.load(a, seg_start, seg0, t0);
  const int* meta = (const int*)(smem + OFF_SMETA);
  const uint32_t srt0 = smem_u32(smem + OFF_SORT);
  int np = 0, ps0 = -1, pa0 = 0, pe0 = 0, pb0 = 0, ps1 = -1, pa1 = 0, pe1 = 0, pb1 = 0;
  int lastp = -1, kb = 0;
  int rv;
#define FETCH_NAT()                                                                       \
  {                                                                                       \
    const int tok = it.t * BN + 32 * w + lane;                                            \
    const int row = page_row(a.pt + (size_t)it.b * a.pt_stride, tok, it.seq);             \
    rv = tok < it.seq ? row : (row | (int)0x80000000);                                    \
  }
#define FETCH_SRT()                                                                       \
  {                                                                                       \
    const int tok = it.t * BN + 32 * w + lane;                                            \
    const int p = (it.seg == ps0) ? 0 : ((it.seg == ps1) ? 1 : -1);                       \
    const int pa_ = p == 0 ? pa0 : pa1, pe_ = p == 0 ? pe0 : pe1, pb_ = p == 0 ? pb0 : pb1; \
    if (tok >= it.seq) rv = (int)0x80000000;                                              \
    else if (p >= 0 && tok >= pa_ && tok < pe_) {                                         \
      if (p != lastp) { kb = 0; lastp = p; }                                              \
      const int q = tok - pa_;                                                            \
      const int* bt = meta + BT_OFF + 65 * p;                                             \
      while (bt[kb + 1] <= q) kb++;                                                       \
      uint32_t lo16; lds_u16(srt0 + 2 * (pb_ + q), lo16);                                 \
      rv = (kb << 16) | (int)lo16;                                                        \
    } else FETCH_NAT();                                                                   \
  }
#if BSORT == 2
  // rows of the NATT natural tiles: all page-table loads issued now (one DRAM round trip, next to the consumers' keys)
  int rn[4] = {(int)0x80000000, (int)0x80000000, (int)0x80000000, (int)0x80000000};
  int hn[4] = {0, 0, 0, 0};
  {
    TileIt itp = it;
#pragma unroll
    for (int t = 0; t < 4; t++) {
      if (t < NATT && t < n) {
        const int tok = itp.t * BN + 32 * w + lane;
        const int row = page_row(a.pt + (size_t)itp.b * a.pt_stride, tok, itp.seq);
        rn[t] = tok < itp.seq ? row : (row | (int)0x80000000);
        hn[t] = itp.hp;
        itp.next(a, seg_start);
      }
    }
  }
#if KWAIT
  mbar_wait(bar_addr(smem, B_KEYS), 0);
#endif
  rv = rn[0];
#else
  FETCH_NAT();
#endif
  int hp = it.hp;
  const int c = lane & 7;
  for (int i = 0; i < n; i++) {
    const int s = i % STAGES;
#if BSORT == 2
    const int cur = i < NATT ? (i == 0 ? rn[0] : i == 1 ? rn[1] : i == 2 ? rn[2] : rn[3]) : rv;
    const int cur_hp = i < NATT ? (i == 0 ? hn[0] : i == 1 ? hn[1] : i == 2 ? hn[2] : hn[3]) : hp;
#else
    const int cur = rv;
    const int cur_hp = hp;
#endif
    it.next(a, seg_start);
    if (i + 1 < n) {
      if (i + 1 == NATT) {
        mbar_wait(bar_addr(smem, B_SORTED), 0);
        np = meta[0];
        if (np > 0) { ps0 = meta[4]; pa0 = meta[5]; pe0 = meta[6]; pb0 = meta[7]; }
        if (np > 1) { ps1 = meta[8]; pa1 = meta[9]; pe1 = meta[10]; pb1 = meta[11]; }
      }
#if BSORT == 2
      if (i + 1 >= NATT) { FETCH_SRT(); }
#else
      if (i + 1 >= NATT) FETCH_SRT() else FETCH_NAT();
#endif
      hp = it.hp;
    }
    mbar_wait(bar_addr(smem, B_EMPTY(s)), ((i / STAGES) & 1) ^ 1);
    const uint32_t kdst = smem_u32(smem + OFF_RAW + s * RAW_BYTES);
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int tw = 4 * j + (lane >> 3);
      const int rr = __shfl_sync(FULLMASK, cur, tw);
      const int r = 32 * w + tw;
      const size_t src = (size_t)(rr & 0x7fffffff) * ROWB + cur_hp * 128 + c * 16;
      const uint32_t off = r * 128 + ((c ^ (r & 7)) << 4);
      const int sz = rr >= 0 ? 16 : 0;
      cp_async16(kdst + off, a.kc + src, sz);
      cp_async16(kdst + 16384 + off, a.vc + src, sz);
    }
    cp_async_arrive_noinc(bar_addr(smem, B_KFULL(s)));
    if (i == 0) STAMP(a, 0, 14);
  }
  if (n <= NATT) mbar_wait(bar_addr(smem, B_SORTED), 0);   // the sorter's arrive must land before the CTA exits
  STAMP(a, 0, 1);
#undef FETCH_NAT
#undef FETCH_SRT
}
#endif

// ----------------------------------------------------------------------------------------------------------------
// new-token partial (one unit per (segment, kv head), done at kernel start while the gathers fill the ring):
// rmsnorm k -> fp8 (cache rows), v -> fp8, causal attention of the block's L queries to them, red.add of
// sum 2^(s*c - _a4_RREF) v and sum 2^(s*c - _a4_RREF) into the segment accumulator
// ----------------------------------------------------------------------------------------------------------------
DEVI void e4m3x4_to_f(uint32_t w, float* f) {
  uint32_t lo, hi;
  asm("{.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(lo), "=r"(hi) : "r"(w));
  float2 x = __half22float2(*(__half2*)&lo), y = __half22float2(*(__half2*)&hi);
  f[0] = x.x; f[1] = x.y; f[2] = y.x; f[3] = y.y;
}
DEVI void ld_bf16x8(const __nv_bfloat16* p, float* f) {
  uint4 u = *(const uint4*)p;
  const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
#pragma unroll
  for (int e = 0; e < 4; e++) { float2 x = __bfloat1622float2(p2[e]); f[2 * e] = x.x; f[2 * e + 1] = x.y; }
}

constexpr int TPR = 128 / R;     // threads per output row (finisher / new-token layouts)
constexpr int DPT = 64 / TPR;    // dims per thread

COLD void newtok_partial(const Args& a, uint8_t* smem, int seg, int h, int tid, float qk2, float ksc, float vsc) {
  const int b = seg / HP, hp = seg % HP, kvh = hp * 2 + h;
  const int slot = seg * 2 + h;
  const int r = tid / TPR, dq = (tid % TPR) * DPT;
  const int j = r / 8, g = r % 8;
  uint8_t* nk = smem + OFF_NEW + h * 1024;          // [L][64] fp8 k
  uint8_t* nv = nk + 512;                           // [L][64] fp8 v
  // all global loads first: this thread's query dims, and its 4 dims of new token jn's k and v
  float q[DPT];
  const __nv_bfloat16* qp = a.qkv + (size_t)(b * L + j) * QKV_STRIDE + (kvh * 8 + g) * 64 + dq;
#pragma unroll
  for (int k = 0; k < DPT; k += 8) {
    if (DPT >= 8) ld_bf16x8(qp + k, q + k);
  }
  if (DPT == 4) {
    uint2 u = *(const uint2*)qp;
    const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
    float2 x = __bfloat1622float2(p2[0]), y = __bfloat1622float2(p2[1]);
    q[0] = x.x; q[1] = x.y; q[2] = y.x; q[3] = y.y;
  }
  const int jn = tid / 16, d4 = (tid % 16) * 4;
  const bool act = jn < L;   // shuffles stay convergent (L = 1: only half of warp 0 is active)
  const int jc = act ? jn : 0;
  const __nv_bfloat16* kp = a.qkv + (size_t)(b * L + jc) * QKV_STRIDE + (HQ + kvh) * 64 + d4;
  uint2 ku = *(const uint2*)kp, vu = *(const uint2*)(kp + HKV * 64);
  const long long crow = a.loc[b * L + jc];
  float kx[4], vx[4];
  {
    const __nv_bfloat162* k2 = (const __nv_bfloat162*)&ku;
    const __nv_bfloat162* v2 = (const __nv_bfloat162*)&vu;
    float2 x = __bfloat1622float2(k2[0]), y = __bfloat1622float2(k2[1]);
    kx[0] = x.x; kx[1] = x.y; kx[2] = y.x; kx[3] = y.y;
    x = __bfloat1622float2(v2[0]); y = __bfloat1622float2(v2[1]);
    vx[0] = x.x; vx[1] = x.y; vx[2] = y.x; vx[3] = y.y;
  }
  float ss = kx[0] * kx[0] + kx[1] * kx[1] + kx[2] * kx[2] + kx[3] * kx[3];
#pragma unroll
  for (int m = 1; m < 16; m <<= 1) ss += __shfl_xor_sync(FULLMASK, ss, m);
  if (act) {
    const float inv = rsqrtf(ss * (1.f / 64.f) + a.eps);
    const float ik = 1.f / ksc, iv = 1.f / vsc;
    const uint32_t k8 = pack_e4m3x4(kx[0] * inv * ik, kx[1] * inv * ik, kx[2] * inv * ik, kx[3] * inv * ik);
    const uint32_t v8 = pack_e4m3x4(vx[0] * iv, vx[1] * iv, vx[2] * iv, vx[3] * iv);
    *(uint32_t*)(nk + jn * 64 + d4) = k8;
    *(uint32_t*)(nv + jn * 64 + d4) = v8;
    *(uint32_t*)(a.kc + crow * ROWB + kvh * 64 + d4) = k8;
    *(uint32_t*)(a.vc + crow * ROWB + kvh * 64 + d4) = v8;
  }
  // query: rmsnorm -> e4m3 -> float (as the main loop's fp8 Q)
  float qs = 0.f;
#pragma unroll
  for (int k = 0; k < DPT; k++) qs += q[k] * q[k];
#pragma unroll
  for (int m = 1; m < TPR; m <<= 1) qs += __shfl_xor_sync(FULLMASK, qs, m);
  const float qinv = rsqrtf(qs * (1.f / 64.f) + a.eps);
#pragma unroll
  for (int k = 0; k < DPT; k += 4) e4m3x4_to_f(pack_e4m3x4(q[k] * qinv, q[k + 1] * qinv, q[k + 2] * qinv, q[k + 3] * qinv), q + k);
  named_sync(1 + h, 128);
  float o[DPT], l = 0.f;
#pragma unroll
  for (int k = 0; k < DPT; k++) o[k] = 0.f;
#pragma unroll
  for (int jj = 0; jj < L; jj++) {
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < DPT; k += 4) {
      float kf[4];
      e4m3x4_to_f(*(const uint32_t*)(nk + jj * 64 + dq + k), kf);
      s += q[k] * kf[0] + q[k + 1] * kf[1] + q[k + 2] * kf[2] + q[k + 3] * kf[3];
    }
#pragma unroll
    for (int m = 1; m < TPR; m <<= 1) s += __shfl_xor_sync(FULLMASK, s, m);
    const float p = (jj <= j) ? ex2(s * qk2 - RREF_C) : 0.f;
    l += p;
#pragma unroll
    for (int k = 0; k < DPT; k += 4) {
      float vf[4];
      e4m3x4_to_f(*(const uint32_t*)(nv + jj * 64 + dq + k), vf);
      o[k] += p * vf[0]; o[k + 1] += p * vf[1]; o[k + 2] += p * vf[2]; o[k + 3] += p * vf[3];
    }
  }
#if VPLAIN
  float* ao = part_o_of(a, gridDim.x + a.nseg + seg, h) + r * 64 + dq;
#pragma unroll
  for (int k = 0; k < DPT; k += 4) *(float4*)(ao + k) = make_float4(o[k], o[k + 1], o[k + 2], o[k + 3]);
  if ((tid % TPR) == 0) part_l_of(a, gridDim.x + a.nseg + seg, h)[r] = l;
#else
  float* ao = acc_o_of(a, slot) + r * 64 + dq;
#pragma unroll
  for (int k = 0; k < DPT; k += 4) red_add_v4(ao + k, o[k], o[k + 1], o[k + 2], o[k + 3]);
  if ((tid % TPR) == 0) red_add_f32(acc_l_of(a, slot) + r, l);
#endif
}

// sigmoid(gate) of this thread's finisher dims; GatePre keeps it (f16x2) in registers for the segment the warpgroup
// is most likely to finish (its last piece), loaded at that piece's start -> off the tail
struct GatePre { uint32_t s[DPT / 2]; int seg; };
DEVI void gate_sigmoid(const Args& a, int seg, int h, int tid, float* sg) {
  const int b = seg / HP, kvh = (seg % HP) * 2 + h;
  const int r = tid / TPR, dq = (tid % TPR) * DPT;
  const __nv_bfloat16* gp = a.qkv + (size_t)(b * L + r / 8) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + r % 8) * 64 + dq;
  if (DPT >= 8) {
#pragma unroll
    for (int k = 0; k < DPT; k += 8) ld_bf16x8(gp + k, sg + k);
  } else {
    uint2 u = *(const uint2*)gp;
    const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
    float2 x = __bfloat1622float2(p2[0]), y = __bfloat1622float2(p2[1]);
    sg[0] = x.x; sg[1] = x.y; sg[2] = y.x; sg[3] = y.y;
  }
#pragma unroll
  for (int k = 0; k < DPT; k++) sg[k] = __fdividef(1.f, 1.f + ex2(-sg[k] * 1.4426950408889634f));
}
// raw gate loads (issued at the last piece's start, consumed at its drain: the DRAM latency hides under the piece)
struct GateRaw { uint4 u[DPT / 8 > 0 ? DPT / 8 : 1]; };
DEVI void gate_raw_issue(const Args& a, int seg, int h, int tid, GateRaw& gr) {
  const int b = seg / HP, kvh = (seg % HP) * 2 + h;
  const int r = tid / TPR, dq = (tid % TPR) * DPT;
  const __nv_bfloat16* gp = a.qkv + (size_t)(b * L + r / 8) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + r % 8) * 64 + dq;
#pragma unroll
  for (int k = 0; k < DPT / 8; k++) gr.u[k] = *(const uint4*)(gp + 8 * k);
}
DEVI void gate_raw_finalize(const GateRaw& gr, int seg, GatePre& gp) {
#pragma unroll
  for (int k = 0; k < DPT / 8; k++) {
    const __nv_bfloat162* p2 = (const __nv_bfloat162*)&gr.u[k];
#pragma unroll
    for (int e = 0; e < 4; e++) {
      float2 x = __bfloat1622float2(p2[e]);
      x.x = __fdividef(1.f, 1.f + ex2(-x.x * 1.4426950408889634f));
      x.y = __fdividef(1.f, 1.f + ex2(-x.y * 1.4426950408889634f));
      __half2 v = __floats2half2_rn(x.x, x.y);
      gp.s[4 * k + e] = *(uint32_t*)&v;
    }
  }
  gp.seg = seg;
}
DEVI void gate_pre_load(const Args& a, int seg, int h, int tid, GatePre& gp) {
  float sg[DPT];
  gate_sigmoid(a, seg, h, tid, sg);
#pragma unroll
  for (int k = 0; k < DPT / 2; k++) { __half2 v = __floats2half2_rn(sg[2 * k], sg[2 * k + 1]); gp.s[k] = *(uint32_t*)&v; }
  gp.seg = seg;
}

// finisher (warpgroup that completed a segment's ticket): out = rmsnorm(acc_o / acc_l * v_scale) * sigmoid(gate);
// one round of independent loads, then re-zero the accumulator and the ticket
COLD void finish(const Args& a, uint8_t* smem, int seg, int h, int tid, float vsc, const GatePre& gpre) {
  const int b = seg / HP, hp = seg % HP, kvh = hp * 2 + h;
  const int slot = seg * 2 + h;
  const int r = tid / TPR, dq = (tid % TPR) * DPT;
  const int j = r / 8, g = r % 8;
  const int tokq = b * L + j, head = kvh * 8 + g;
  float o[DPT], gt[DPT];
  float* ao = a.acc_o + (size_t)slot * R * 64 + r * 64 + dq;
  float* al = a.acc_l + (size_t)slot * R + r;
#if VPLAIN
  // CTAs owning the segment's tiles: c(x) = ((x + 1) G - 1) / NT (empty CTA ranges skipped), + the new-token slot
  float l;
  {
    const int* sst = (const int*)(smem + OFF_SCHED) + 4;
    const int NT = sst[a.nseg], G = gridDim.x;
    const int c0 = (int)((unsigned)((sst[seg] + 1) * G - 1) / (unsigned)NT);
    const int c1 = (int)((unsigned)(sst[seg + 1] * G - 1) / (unsigned)NT);
    const float* p0 = part_o_of(a, G + a.nseg + seg, h) + r * 64 + dq;
#pragma unroll
    for (int k = 0; k < DPT; k += 4) { float4 v = __ldcg((const float4*)(p0 + k)); o[k] = v.x; o[k + 1] = v.y; o[k + 2] = v.z; o[k + 3] = v.w; }
    l = __ldcg(part_l_of(a, G + a.nseg + seg, h) + r);
#pragma unroll 2
    for (int cc = c0; cc <= c1; cc++) {
      if ((unsigned)(cc * NT) / (unsigned)G == (unsigned)((cc + 1) * NT) / (unsigned)G) continue;
      const float* pp = part_o_of(a, cc + seg, h) + r * 64 + dq;
#pragma unroll
      for (int k = 0; k < DPT; k += 4) { float4 v = __ldcg((const float4*)(pp + k)); o[k] += v.x; o[k + 1] += v.y; o[k + 2] += v.z; o[k + 3] += v.w; }
      l += __ldcg(part_l_of(a, cc + seg, h) + r);
    }
  }
#else
#if KCOPY > 1
  const size_t cso = (size_t)a.nseg * 2 * R * 64, csl = (size_t)a.nseg * 2 * R;
  float l = 0.f;
#pragma unroll
  for (int k = 0; k < DPT; k++) o[k] = 0.f;
#pragma unroll
  for (int cp = 0; cp < KCOPY; cp++) {
#pragma unroll
    for (int k = 0; k < DPT; k += 4) { float4 v = __ldcg((const float4*)(ao + cp * cso + k)); o[k] += v.x; o[k + 1] += v.y; o[k + 2] += v.z; o[k + 3] += v.w; }
    l += __ldcg(al + cp * csl);
  }
#else
#pragma unroll
  for (int k = 0; k < DPT; k += 4) { float4 v = __ldcg((const float4*)(ao + k)); o[k] = v.x; o[k + 1] = v.y; o[k + 2] = v.z; o[k + 3] = v.w; }
  const float l = __ldcg(al);
#endif
#endif
  if (gpre.seg == seg) {
#pragma unroll
    for (int k = 0; k < DPT / 2; k++) { float2 v = __half22float2(*(const __half2*)&gpre.s[k]); gt[2 * k] = v.x; gt[2 * k + 1] = v.y; }
  } else {
    gate_sigmoid(a, seg, h, tid, gt);
  }
  STAMP(a, 1 + h, 6);
  // every lane's loads are done before any lane zeroes (l is shared by the row's TPR threads)
  named_sync(1 + h, 128);
  STAMP(a, 1 + h, 7);
#if KCOPY > 1
#pragma unroll
  for (int cp = 0; cp < KCOPY; cp++) {
#pragma unroll
    for (int k = 0; k < DPT; k += 4) *(float4*)(ao + cp * cso + k) = make_float4(0.f, 0.f, 0.f, 0.f);
    if ((tid % TPR) == 0) al[cp * csl] = 0.f;
  }
#elif !VPLAIN
#pragma unroll
  for (int k = 0; k < DPT; k += 4) *(float4*)(ao + k) = make_float4(0.f, 0.f, 0.f, 0.f);
  if ((tid % TPR) == 0) *al = 0.f;
#endif
  if (tid == 0) a.cnt[slot] = 0;
#if ETK
  if (tid == 0 && a.nseg == 1) ((unsigned long long*)(a.cnt + 2048))[slot] = 0ull;
#endif
  const float sc = vsc * __fdividef(1.f, l);
  float s2 = 0.f;
#pragma unroll
  for (int k = 0; k < DPT; k++) { o[k] *= sc; s2 += o[k] * o[k]; }
#pragma unroll
  for (int m = 1; m < TPR; m <<= 1) s2 += __shfl_xor_sync(FULLMASK, s2, m);
  const float oinv = rsqrtf(s2 * (1.f / 64.f) + a.eps);
  STAMP(a, 1 + h, 8);
  __nv_bfloat16* op = a.out + (size_t)tokq * (HQ * 64) + head * 64 + dq;
#pragma unroll
  for (int k = 0; k < DPT; k += 8) {
    uint4 u;
    __nv_bfloat162* p2 = (__nv_bfloat162*)&u;
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const float y0 = o[k + 2 * e] * oinv * gt[k + 2 * e];
      const float y1 = o[k + 2 * e + 1] * oinv * gt[k + 2 * e + 1];
      p2[e] = __floats2bfloat162_rn(y0, y1);
    }
    if (DPT >= 8) *(uint4*)(op + k) = u;
  }
  if (DPT == 4) {
    __nv_bfloat162 p0 = __floats2bfloat162_rn(o[0] * oinv * gt[0], o[1] * oinv * gt[1]);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(o[2] * oinv * gt[2], o[3] * oinv * gt[3]);
    uint2 u; *(__nv_bfloat162*)&u.x = p0; *(__nv_bfloat162*)&u.y = p1;
    *(uint2*)op = u;
  }
}

// ticket: count this piece's tiles; returns true (WG-uniform) if this warpgroup completed the segment
DEVI bool ticket(const Args& a, uint8_t* smem, int seg, int h, int tid, int npiece, int ntl) {
#if FENCEK & 1
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#else
  __threadfence();
#endif
  STAMP(a, 1 + h, 13);
  named_sync(1 + h, 128);
  volatile int* flag = (volatile int*)(smem + OFF_BAR + 256 + 4 * h);
  if (tid == 0) {
#if FENCEK & 16
    int old;   // release: every thread's fence + the CTA barrier above; acquire: this atomic (+ the barrier below)
    asm volatile("atom.acquire.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(a.cnt + seg * 2 + h), "r"(npiece) : "memory");
#elif FENCEK & 4
    int old;
    asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(a.cnt + seg * 2 + h), "r"(npiece) : "memory");
#else
    const int old = atom_add_acqrel(a.cnt + seg * 2 + h, npiece);
#endif
    *flag = (old + npiece == ntl);
  }
  named_sync(1 + h, 128);
  const bool last = *flag;
  STAMP(a, 1 + h, 14);
#if !(FENCEK & 2)
#if FENCEK & 8
  if (last) asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#else
  if (last) __threadfence();
#endif
#endif
  return last;
}

// ----------------------------------------------------------------------------------------------------------------
// verify consumer (L = 8): one m64 tile per kv head, wgmma
// ----------------------------------------------------------------------------------------------------------------
#if L == 8
DEVI void load_q_verify(const Args& a, uint8_t* smem, const TileIt& it, int h, int tid, int qb) {
  // rows r = j*8 + g; thread: row tid/2, 32 dims
  const int r = tid >> 1, half = tid & 1;
  const int kvh = it.hp * 2 + h;
  const __nv_bfloat16* qp = a.qkv + (size_t)(it.b * L + (r >> 3)) * QKV_STRIDE + (kvh * 8 + (r & 7)) * 64 + 32 * half;
  float x[32];
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 32; k += 8) {
    uint4 u = *(const uint4*)(qp + k);
    const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
#pragma unroll
    for (int e = 0; e < 4; e++) { float2 f = __bfloat1622float2(p2[e]); x[k + 2 * e] = f.x; x[k + 2 * e + 1] = f.y; }
  }
#pragma unroll
  for (int k = 0; k < 32; k++) ss += x[k] * x[k];
  ss += __shfl_xor_sync(FULLMASK, ss, 1);
  const float inv = rsqrtf(ss / 64.f + a.eps);
  uint8_t* q = smem + OFF_Q + qb * 8192;
#pragma unroll
  for (int c = 0; c < 2; c++) {
    uint4 u;
    u.x = pack_e4m3x4(x[16 * c + 0] * inv, x[16 * c + 1] * inv, x[16 * c + 2] * inv, x[16 * c + 3] * inv);
    u.y = pack_e4m3x4(x[16 * c + 4] * inv, x[16 * c + 5] * inv, x[16 * c + 6] * inv, x[16 * c + 7] * inv);
    u.z = pack_e4m3x4(x[16 * c + 8] * inv, x[16 * c + 9] * inv, x[16 * c + 10] * inv, x[16 * c + 11] * inv);
    u.w = pack_e4m3x4(x[16 * c + 12] * inv, x[16 * c + 13] * inv, x[16 * c + 14] * inv, x[16 * c + 15] * inv);
    const int chunk = 4 * h + 2 * half + c;
    *(uint4*)(q + r * 128 + ((chunk ^ (r & 7)) << 4)) = u;
  }
}

// S (64 regs) -> fp8 A fragments of PV (16 regs), FA3 register order (see perm)
DEVI void pack_p(const float* s, uint32_t* pa) {
#pragma unroll
  for (int kb = 0; kb < 4; kb++) {
    const float* x = s + 16 * kb;
    pa[4 * kb + 0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
    pa[4 * kb + 1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
    pa[4 * kb + 2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
    pa[4 * kb + 3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
  }
}

// ---- f16 scores (F16S): S accumulated in f16 by the QK wgmma (32 x f16x2: reg 2j = row g, cols 8j+2t..+1;
// reg 2j+1 = row g+8), softmax in packed f16x2 math (HMNMX2 / HFMA2 / ex2.f16x2 / HADD2), P -> e4m3x2 directly
DEVI uint32_t h2max(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEVI uint32_t h2fma(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DEVI uint32_t h2add(uint32_t a, uint32_t b) { uint32_t r; asm("add.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEVI uint32_t h2ex2(uint32_t a) { uint32_t r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(a)); return r; }
DEVI uint32_t f2h2(float x) { __half2 v = __float2half2_rn(x); return *(uint32_t*)&v; }
DEVI float h2maxf(uint32_t a) { __half2 v = *(__half2*)&a; return fmaxf(__low2float(v), __high2float(v)); }
DEVI float h2sumf(uint32_t a) { __half2 v = *(__half2*)&a; return __low2float(v) + __high2float(v); }
DEVI uint32_t e4m3x2_from_h2(uint32_t a) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(a)); return (uint32_t)r;
}
DEVI void softmax_tile_h(uint32_t* s, float c, float& m0, float& m1, float& l0, float& l1, float& al0, float& al1,
                         bool ragged, int kbase, int seq, int t) {
  if (ragged) {
#pragma unroll
    for (int jb = 0; jb < 16; jb++) {
      const int k0 = kbase + 8 * jb + 2 * t;
      const uint32_t keep = (k0 >= seq ? 0u : 0xffffu) | (k0 + 1 >= seq ? 0u : 0xffff0000u);
      const uint32_t ninf = 0xfc00fc00u & ~keep;
      s[2 * jb] = (s[2 * jb] & keep) | ninf;
      s[2 * jb + 1] = (s[2 * jb + 1] & keep) | ninf;
    }
  }
  uint32_t xa[4], xb[4];
#pragma unroll
  for (int q = 0; q < 4; q++) { xa[q] = s[8 * q]; xb[q] = s[8 * q + 1]; }
#pragma unroll
  for (int jb = 1; jb < 4; jb++) {
#pragma unroll
    for (int q = 0; q < 4; q++) { xa[q] = h2max(xa[q], s[8 * q + 2 * jb]); xb[q] = h2max(xb[q], s[8 * q + 2 * jb + 1]); }
  }
  float x0 = h2maxf(h2max(h2max(xa[0], xa[1]), h2max(xa[2], xa[3])));
  float x1 = h2maxf(h2max(h2max(xb[0], xb[1]), h2max(xb[2], xb[3])));
  x0 = warp_quad_max(x0) * c;
  x1 = warp_quad_max(x1) * c;
  const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
  const float u0 = (n0 == -INFINITY) ? 0.f : n0, u1 = (n1 == -INFINITY) ? 0.f : n1;
  al0 = ex2(m0 - u0); al1 = ex2(m1 - u1);
  m0 = n0; m1 = n1;
  const uint32_t c2 = f2h2(c), b0 = f2h2(8.f - u0), b1 = f2h2(8.f - u1);
  uint32_t ra[2] = {0u, 0u}, rb[2] = {0u, 0u};
#pragma unroll
  for (int jb = 0; jb < 16; jb++) {
    s[2 * jb] = h2ex2(h2fma(s[2 * jb], c2, b0));
    s[2 * jb + 1] = h2ex2(h2fma(s[2 * jb + 1], c2, b1));
    ra[jb & 1] = h2add(ra[jb & 1], s[2 * jb]);
    rb[jb & 1] = h2add(rb[jb & 1], s[2 * jb + 1]);
  }
  l0 = fmaf(l0, al0, h2sumf(ra[0]) + h2sumf(ra[1]));
  l1 = fmaf(l1, al1, h2sumf(rb[0]) + h2sumf(rb[1]));
}
DEVI void pack_p_h(const uint32_t* s, uint32_t* pa) {
#pragma unroll
  for (int kb = 0; kb < 4; kb++) {
    const uint32_t* x = s + 8 * kb;   // n8 blocks 4kb..4kb+3: regs (row g, row g+8) pairs
    pa[4 * kb + 0] = e4m3x2_from_h2(x[0]) | (e4m3x2_from_h2(x[2]) << 16);
    pa[4 * kb + 1] = e4m3x2_from_h2(x[1]) | (e4m3x2_from_h2(x[3]) << 16);
    pa[4 * kb + 2] = e4m3x2_from_h2(x[4]) | (e4m3x2_from_h2(x[6]) << 16);
    pa[4 * kb + 3] = e4m3x2_from_h2(x[5]) | (e4m3x2_from_h2(x[7]) << 16);
  }
}

// online softmax on S (rows g / g+8 of this warp): S <- P = 2^(s*c - m + 8); returns via m/l/alpha
DEVI void softmax_tile(float* s, float c, float& m0, float& m1, float& l0, float& l1, float& al0, float& al1,
                       bool ragged, int kbase, int seq, int t) {
  if (ragged) {
#pragma unroll
    for (int jb = 0; jb < 16; jb++) {
      const int k0 = kbase + 8 * jb + 2 * t;
      if (k0 >= seq) { s[4 * jb] = -INFINITY; s[4 * jb + 2] = -INFINITY; }
      if (k0 + 1 >= seq) { s[4 * jb + 1] = -INFINITY; s[4 * jb + 3] = -INFINITY; }
    }
  }
  // 4 independent max / sum chains per row (the softmax is dependency-latency bound, not MUFU bound)
  float xa[4], xb[4];
#pragma unroll
  for (int q = 0; q < 4; q++) { xa[q] = fmaxf(s[16 * q], s[16 * q + 1]); xb[q] = fmaxf(s[16 * q + 2], s[16 * q + 3]); }
#pragma unroll
  for (int jb = 1; jb < 4; jb++) {
#pragma unroll
    for (int q = 0; q < 4; q++) {
      xa[q] = fmaxf(xa[q], fmaxf(s[16 * q + 4 * jb], s[16 * q + 4 * jb + 1]));
      xb[q] = fmaxf(xb[q], fmaxf(s[16 * q + 4 * jb + 2], s[16 * q + 4 * jb + 3]));
    }
  }
  float x0 = fmaxf(fmaxf(xa[0], xa[1]), fmaxf(xa[2], xa[3]));
  float x1 = fmaxf(fmaxf(xb[0], xb[1]), fmaxf(xb[2], xb[3]));
  x0 = warp_quad_max(x0) * c;
  x1 = warp_quad_max(x1) * c;
  const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
  const float u0 = (n0 == -INFINITY) ? 0.f : n0, u1 = (n1 == -INFINITY) ? 0.f : n1;
  al0 = ex2(m0 - u0); al1 = ex2(m1 - u1);
  m0 = n0; m1 = n1;
  const float b0 = 8.f - u0, b1 = 8.f - u1;
  float ra[4] = {0.f, 0.f, 0.f, 0.f}, rb[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int jb = 0; jb < 16; jb++) {
#if DBGX == 1
    s[4 * jb] = fmaf(s[4 * jb], c, b0) * 0.01f + 1.f;
    s[4 * jb + 1] = fmaf(s[4 * jb + 1], c, b0) * 0.01f + 1.f;
    s[4 * jb + 2] = fmaf(s[4 * jb + 2], c, b1) * 0.01f + 1.f;
    s[4 * jb + 3] = fmaf(s[4 * jb + 3], c, b1) * 0.01f + 1.f;
#elif DBGX == 2
    s[4 * jb] = ex2(ex2(fmaf(s[4 * jb], c, b0)) * 1e-30f + fmaf(s[4 * jb], c, b0));
    s[4 * jb + 1] = ex2(ex2(fmaf(s[4 * jb + 1], c, b0)) * 1e-30f + fmaf(s[4 * jb + 1], c, b0));
    s[4 * jb + 2] = ex2(ex2(fmaf(s[4 * jb + 2], c, b1)) * 1e-30f + fmaf(s[4 * jb + 2], c, b1));
    s[4 * jb + 3] = ex2(ex2(fmaf(s[4 * jb + 3], c, b1)) * 1e-30f + fmaf(s[4 * jb + 3], c, b1));
#else
    s[4 * jb] = ex2(fmaf(s[4 * jb], c, b0));
    s[4 * jb + 1] = ex2(fmaf(s[4 * jb + 1], c, b0));
    s[4 * jb + 2] = ex2(fmaf(s[4 * jb + 2], c, b1));
    s[4 * jb + 3] = ex2(fmaf(s[4 * jb + 3], c, b1));
#endif
    ra[jb & 3] += s[4 * jb] + s[4 * jb + 1];
    rb[jb & 3] += s[4 * jb + 2] + s[4 * jb + 3];
  }
  l0 = fmaf(l0, al0, (ra[0] + ra[1]) + (ra[2] + ra[3]));
  l1 = fmaf(l1, al1, (rb[0] + rb[1]) + (rb[2] + rb[3]));
}

// end of a verify warpgroup: one fence for all its red.adds, then every ticket at once (one thread per piece /
// new-token unit), then the deferred finishes (a divergent finish inside the wgmma loop serializes it, C7520)
COLD void verify_tail(const Args& a, uint8_t* smem, const int* seg_start, int h, int tid, int seg0, int seg_last,
                      int lo, int hi, float vsc, const GatePre& gpre) {
  volatile uint32_t* fin = (volatile uint32_t*)(smem + OFF_FIN) + 32 * h;  // bit k: finish segment seg0 + k
  volatile uint32_t* finn = (volatile uint32_t*)(smem + OFF_BAR + 384) + 2 * h;  // bit k: new-token unit k
#if TBATCH || VBULK
  for (int k = tid; k < 32; k += 128) fin[k] = 0u;
#endif
#if !NEWEARLY
  if (tid < 2) finn[tid] = 0u;
#endif
  const int nmine = seg_last - seg0 + 1;
  if (TPF) {
    // gate rows of every segment this warpgroup may finish -> L2 while the fence and tickets resolve
    const int nnew0 = (a.nseg - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
    for (int k = tid / R; k < nmine + max(nnew0, 0); k += 128 / R) {
      const int sg = k < nmine ? seg0 + k : blockIdx.x + (k - nmine) * gridDim.x;
      const int rr = tid % R, kvh = (sg % HP) * 2 + h;
      asm volatile("prefetch.global.L2 [%0];" :: "l"(a.qkv + (size_t)((sg / HP) * L + rr / 8) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + rr % 8) * 64));
    }
  }
#if VBULK
  if (tid == 0) {
    bulk_wait0();                                         // this warpgroup's bulk reduce-adds are complete ...
    asm volatile("fence.proxy.async.global;\n" ::: "memory");  // ... and ordered with the generic-proxy ticket
  }
#endif
  __threadfence();
  named_sync(1 + h, 128);
  const int kfirst = (TBATCH || VBULK) ? 0 : nmine;   // per-piece tickets were already taken in the loop
  const int nnew = NEWEARLY ? 0 : (a.nseg - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int k = kfirst + tid; k < nmine + max(nnew, 0); k += 128) {
    int sg, cntv;
    if (k < nmine) {
      sg = seg0 + k;
      cntv = min(hi, seg_start[sg + 1]) - max(lo, seg_start[sg]);
    } else {
      sg = blockIdx.x + (k - nmine) * gridDim.x;
      cntv = 1;
    }
    const int tot = seg_start[sg + 1] - seg_start[sg] + 1;
    const int old = atom_add_acqrel(a.cnt + sg * 2 + h, cntv);
    if (old + cntv == tot) {
      if (k < nmine) atomicOr((uint32_t*)&fin[k >> 5], 1u << (k & 31));
      else atomicOr((uint32_t*)&finn[(k - nmine) >> 5], 1u << ((k - nmine) & 31));
    }
  }
  named_sync(1 + h, 128);
  __threadfence();
  STAMP(a, 1 + h, 12);
  for (int wi = 0; wi * 32 < nmine && wi < 32; wi++) {
    uint32_t bits = fin[wi];
    while (bits) {
      const int bpos = __ffs(bits) - 1;
      bits &= bits - 1;
      STAMP(a, 1 + h, 3);
      if (DBGC != 5) finish(a, smem, seg0 + 32 * wi + bpos, h, tid, vsc, gpre);
      STAMP(a, 1 + h, 4);
    }
  }
  for (int wi = 0; wi < 2; wi++) {
    uint32_t bits = finn[wi];
    while (bits) {
      const int bpos = __ffs(bits) - 1;
      bits &= bits - 1;
      if (DBGC != 5) finish(a, smem, blockIdx.x + (32 * wi + bpos) * gridDim.x, h, tid, vsc, gpre);
    }
  }
}

DEVI void consumer_verify(const Args& a, uint8_t* smem, const int* seg_start, int seg0, int t0, int n, int h, int lo_tile) {
  const int tid = threadIdx.x - 128 * (1 + h), w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const float ksc = *a.ksc, vsc = *a.vsc;
  const float c = a.qk_scale * ksc;
#if NEWEARLY
  {
    // tickets of this CTA's new-token units now (their red.adds were issued at entry): taken early they are almost
    // never the segment's last arrival, so no warpgroup ends up with two finishes in a row
    volatile uint32_t* finn = (volatile uint32_t*)(smem + OFF_BAR + 384) + 2 * h;
    if (tid < 2) finn[tid] = 0u;
#if !SKEL && DBGC == 0
    __threadfence();
    named_sync(1 + h, 128);
    const int nnew = (a.nseg - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
    for (int k = tid; k < nnew; k += 128) {
      const int sg = blockIdx.x + k * gridDim.x;
      const int tot = seg_start[sg + 1] - seg_start[sg] + 1;
      if (atom_add_acqrel(a.cnt + sg * 2 + h, 1) + 1 == tot) atomicOr((uint32_t*)&finn[k >> 5], 1u << (k & 31));
    }
#endif
    named_sync(1 + h, 128);
  }
#endif
#if PHASES
  unsigned long long ph_t = clock64(), ph_acc[6] = {0, 0, 0, 0, 0, 0};
  int ph_last = 0;
#define PH(k) PHD(k, 0.f)
#define PHD(k, dep) do { unsigned long long _t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(_t) : "f"(dep) : "memory"); ph_acc[ph_last] += _t - ph_t; ph_t = _t; ph_last = (k); } while (0)
#else
#define PH(k) do {} while (0)
#define PHD(k, dep) do {} while (0)
#endif
  GatePre gpre;
  gpre.seg = -1;
  if (n <= 0) {
    verify_tail(a, smem, seg_start, h, tid, 0, -1, 0, 0, vsc, gpre);
    return;
  }
  TileIt it; it.load(a, seg_start, seg0, t0);
  int seg_last = seg0;
  for (int k = tid; k < 32; k += 128) ((volatile uint32_t*)(smem + OFF_FIN))[32 * h + k] = 0u;
  named_sync(1 + h, 128);
  // Q of the first two pieces (segment boundary inside the range) is loaded during the ring fill: a piece transition
  // then costs no dependent DRAM load (two 8 KB SW128 buffers, head h in bytes 64h..64h+63 of each row)
  load_q_verify(a, smem, it, h, tid, 0);
  if (n > it.ntl - it.t) {
    TileIt it2; it2.load(a, seg_start, it.seg + 1, 0);
    load_q_verify(a, smem, it2, h, tid, 1);
  }
#if DBGP == 3
  // ablation: consume the rings without any math
  for (int gi = 0; gi < n; gi++) {
    mbar_wait(bar_addr(smem, B_KFULL(gi % STAGES)), (gi / STAGES) & 1);
    __syncwarp();
    if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(gi % STAGES)));
    mbar_wait(bar_addr(smem, B_VFULL(gi % NVT)), (gi / NVT) & 1);
    __syncwarp();
    if (lane == 0) mbar_arrive(bar_addr(smem, B_VTEMPTY(gi % NVT)));
  }
  return;
#endif

#if PINGPONG
  if (h == 1) asm volatile("bar.arrive 5, 256;\n" ::: "memory");   // WG0 issues first
#define TURN_WAIT() asm volatile("bar.sync %0, 256;\n" :: "r"(5 + h) : "memory")
#define TURN_PASS() asm volatile("bar.arrive %0, 256;\n" :: "r"(6 - h) : "memory")
#else
#define TURN_WAIT() do {} while (0)
#define TURN_PASS() do {} while (0)
#endif
  int i = 0, pk = 0;
  while (i < n) {
    const int npiece = min(it.ntl - it.t, n - i);
    const uint32_t qa = smem_u32(smem + OFF_Q + (pk & 1) * 8192) + 64 * h;
#ifdef WATCHDOG
    if (npiece <= 0) { printf("BAD PIECE block %d tid %d seg %d t %d ntl %d i %d n %d\n", blockIdx.x, threadIdx.x, it.seg, it.t, it.ntl, i, n); __trap(); }
#endif
    const int seg = it.seg, ntl = it.ntl, seq = it.seq;
    if (pk >= 2) load_q_verify(a, smem, it, h, tid, pk & 1);
    pk++;
#if GPRE
    GateRaw graw;
    const bool lastp = i + npiece == n;
    if (lastp) gate_raw_issue(a, seg, h, tid, graw);
#endif
    if (tid < R) {
      const int kvh = it.hp * 2 + h;
      asm volatile("prefetch.global.L2 [%0];" :: "l"(a.qkv + (size_t)(it.b * L + tid / 8) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + tid % 8) * 64));
    }
    fence_async_smem();
    named_sync(1 + h, 128);
#if F16S
    uint32_t s[32];
#define QK_MMA wgmma_m64n128k32_ss_h
#define FENCE_S(x) fence_uregs32(x)
#define SOFTMAX softmax_tile_h
#define PACKP pack_p_h
#define SDEP0 __uint_as_float(s[0] | s[31])
#else
    float s[64];
#define QK_MMA wgmma_m64n128k32_ss
#define FENCE_S(x) fence_regs64(x)
#define SOFTMAX softmax_tile
#define PACKP pack_p
#define SDEP0 (s[0] + s[63])
#endif
    float o[32], ot[32];
    uint32_t pa[16];
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f, al0 = 1.f, al1 = 1.f, ap0 = 1.f, ap1 = 1.f;
#pragma unroll
    for (int k = 0; k < 32; k++) o[k] = 0.f;
    // first tile of the piece
    {
      const int s0 = i % STAGES;
      mbar_wait(bar_addr(smem, B_KFULL(s0)), (i / STAGES) & 1);
      if (i == 0) STAMP(a, 1 + h, 11);
      const uint32_t ka = smem_u32(smem + OFF_RAW + s0 * RAW_BYTES) + 64 * h;
      TURN_WAIT();
      wg_fence();
      QK_MMA(s, desc_sw128(qa), desc_sw128(ka), 0);
      QK_MMA(s, desc_sw128(qa + 32), desc_sw128(ka + 32), 1);
      wg_commit();
      TURN_PASS();
#if VTCONS
      transpose_v_wg(ka - 64 * h + 16384, smem_u32(smem + OFF_VT + (i % NVT) * VT_BYTES + h * 8192), h, w, lane);
      fence_async_smem();
      mbar_arrive(bar_addr(smem, B_VTRDY(i % NVT, h)));   // every thread (no divergent path near in-flight wgmma)
#endif
      wg_wait<0>(); FENCE_S(s);
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(s0)));
#if SKEL
      ap0 = ap1 = 1.f;
#else
      SOFTMAX(s, c, m0, m1, l0, l1, al0, al1, (it.t + 1) * BN > seq, it.t * BN, seq, t);
      ap0 = al0; ap1 = al1;
#endif
      PACKP(s, pa);
      it.next(a, seg_start);
    }
    for (int k = 1; k < npiece; k++) {
      const int gi = i + k;
      const int sk = gi % STAGES, vp = (gi - 1) % NVT;
      PH(0);
      mbar_wait(bar_addr(smem, B_KFULL(sk)), (gi / STAGES) & 1);
      PH(1);
      const uint32_t ka = smem_u32(smem + OFF_RAW + sk * RAW_BYTES) + 64 * h;
#if !VTCONS
      mbar_wait(bar_addr(smem, B_VFULL(vp)), ((gi - 1) / NVT) & 1);
#else
      mbar_wait(bar_addr(smem, B_VTRDY(vp, h)), ((gi - 1) / NVT) & 1);   // all 4 warps wrote V^T(gi-1)
#endif
      TURN_WAIT();
      wg_fence();
      QK_MMA(s, desc_sw128(qa), desc_sw128(ka), 0);
      QK_MMA(s, desc_sw128(qa + 32), desc_sw128(ka + 32), 1);
      wg_commit();
      PH(2);
      const uint32_t va = smem_u32(smem + OFF_VT + vp * VT_BYTES + h * 8192);
#pragma unroll
      for (int kb = 0; kb < 4; kb++) wgmma_m64n64k32_rs(ot, pa + 4 * kb, desc_sw128(va + 32 * kb), kb > 0);
      wg_commit();
      TURN_PASS();
#if VTCONS
      // V(gi) -> V^T(gi) under the QK(gi) / PV(gi-1) MMAs (slot gi % NVT: its last reader PV(gi-2) retired)
      transpose_v_wg(ka - 64 * h + 16384, smem_u32(smem + OFF_VT + (gi % NVT) * VT_BYTES + h * 8192), h, w, lane);
      fence_async_smem();
      mbar_arrive(bar_addr(smem, B_VTRDY(gi % NVT, h)));
#endif
      wg_wait<1>(); FENCE_S(s);
      PHD(3, SDEP0);
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(sk)));
#if !SKEL
      SOFTMAX(s, c, m0, m1, l0, l1, al0, al1, (it.t + 1) * BN > seq, it.t * BN, seq, t);
#endif
      PHD(4, l0 + l1 + SDEP0);
      wg_wait<0>(); fence_regs32(ot); fence_uregs16(pa);
      PHD(5, ot[0] + ot[31]);
#if !VTCONS
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_addr(smem, B_VTEMPTY(vp)));
#endif
#pragma unroll
      for (int e = 0; e < 32; e += 4) {
        o[e] = fmaf(o[e], ap0, ot[e]); o[e + 1] = fmaf(o[e + 1], ap0, ot[e + 1]);
        o[e + 2] = fmaf(o[e + 2], ap1, ot[e + 2]); o[e + 3] = fmaf(o[e + 3], ap1, ot[e + 3]);
      }
#if !SKEL
      ap0 = al0; ap1 = al1;
#endif
      PACKP(s, pa);
      it.next(a, seg_start);
    }
    // drain: PV of the last tile
    {
      const int gl = i + npiece - 1;
      const int vp = gl % NVT;
#if !VTCONS
      mbar_wait(bar_addr(smem, B_VFULL(vp)), (gl / NVT) & 1);
#else
      mbar_wait(bar_addr(smem, B_VTRDY(vp, h)), (gl / NVT) & 1);
#endif
      const uint32_t va = smem_u32(smem + OFF_VT + vp * VT_BYTES + h * 8192);
      TURN_WAIT();
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 4; kb++) wgmma_m64n64k32_rs(ot, pa + 4 * kb, desc_sw128(va + 32 * kb), kb > 0);
      wg_commit();
      TURN_PASS();
      wg_wait<0>(); fence_regs32(ot); fence_uregs16(pa);
#if !VTCONS
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_addr(smem, B_VTEMPTY(vp)));
#endif
#pragma unroll
      for (int e = 0; e < 32; e += 4) {
        o[e] = fmaf(o[e], ap0, ot[e]); o[e + 1] = fmaf(o[e + 1], ap0, ot[e + 1]);
        o[e + 2] = fmaf(o[e + 2], ap1, ot[e + 2]); o[e + 3] = fmaf(o[e + 3], ap1, ot[e + 3]);
      }
    }
#if GPRE
    if (lastp) gate_raw_finalize(graw, seg, gpre);
#endif
    i += npiece;
#if SKEL
    if (o[0] == 1234.5f && l0 == 77.f) a.acc_o[tid] = o[1];  // keep the math live
#else
#if DBGC == 1
    if (o[0] == 1234.5f && l0 == 77.f) a.acc_o[tid] = o[1] + m0 + m1 + l1;  // ablation: no combine
    continue;
#endif
    // publish the piece: O, l scaled to the fixed reference 2^(m - 8 - _a4_RREF)
    l0 = quad_sum(l0); l1 = quad_sum(l1);
    const float sc0 = ex2(m0 - 8.f - RREF_C), sc1 = ex2(m1 - 8.f - RREF_C);
    const int slot = seg * 2 + h;
#if VBULK
    {
      // stage the scaled partial in smem, hand it to the TMA engine (one async bulk reduce-add per array): the
      // consumer warps do not issue 2k atomics; tickets are taken at the end (verify_tail) after wait_group 0
      float* so = (float*)(smem + OFF_STG + h * 16896);
      if (tid == 0) bulk_wait_read0();          // the previous piece's bulk read of this buffer is done
      named_sync(1 + h, 128);
      const int r0 = 16 * w + g;
#pragma unroll
      for (int nb = 0; nb < 8; nb++) {
        *(float2*)(so + r0 * 64 + 8 * nb + 2 * t) = make_float2(o[4 * nb] * sc0, o[4 * nb + 1] * sc0);
        *(float2*)(so + (r0 + 8) * 64 + 8 * nb + 2 * t) = make_float2(o[4 * nb + 2] * sc1, o[4 * nb + 3] * sc1);
      }
      if (t == 0) { so[4096 + r0] = l0 * sc0; so[4096 + r0 + 8] = l1 * sc1; }
      fence_async_smem();
      named_sync(1 + h, 128);
      if (tid == 0) {
        bulk_reduce_add_f32(acc_o_of(a, slot), smem_u32(so), 16384);
        bulk_reduce_add_f32(acc_l_of(a, slot), smem_u32(so + 4096), 256);
        bulk_commit();
      }
      seg_last = seg;
      continue;
    }
#endif
#if VPLAIN
    float* ao = part_o_of(a, blockIdx.x + seg, h);
#else
    float* ao = acc_o_of(a, slot);
#endif
    const int r0 = 16 * w + g;
    const bool odd = t & 1;
    // quad pairs (t, t^1) exchange so each thread holds 4 consecutive floats: even t -> row r0, odd t -> row r0 + 8
    float* dst = ao + (odd ? (r0 + 8) * 64 + 2 * (t - 1) : r0 * 64 + 2 * t);
#pragma unroll
    for (int nb = 0; nb < 8; nb++) {
      const float a0 = o[4 * nb] * sc0, a1 = o[4 * nb + 1] * sc0, c0 = o[4 * nb + 2] * sc1, c1 = o[4 * nb + 3] * sc1;
      const float x0 = __shfl_xor_sync(FULLMASK, odd ? a0 : c0, 1), x1 = __shfl_xor_sync(FULLMASK, odd ? a1 : c1, 1);
      if (DBGC == 6) { if (x0 == 1234.f) dst[0] = x1; continue; }
      if (DBGC == 7) { *(float4*)(dst + 8 * nb) = odd ? make_float4(x0, x1, c0, c1) : make_float4(a0, a1, x0, x1); continue; }
      if (DBGC == 8) { if (odd) { red_add_f32(dst + 8 * nb, x0); red_add_f32(dst + 8 * nb + 1, x1); red_add_f32(dst + 8 * nb + 2, c0); red_add_f32(dst + 8 * nb + 3, c1); }
                       else { red_add_f32(dst + 8 * nb, a0); red_add_f32(dst + 8 * nb + 1, a1); red_add_f32(dst + 8 * nb + 2, x0); red_add_f32(dst + 8 * nb + 3, x1); } continue; }
#if VPLAIN
      *(float4*)(dst + 8 * nb) = odd ? make_float4(x0, x1, c0, c1) : make_float4(a0, a1, x0, x1);
#else
      if (odd) red_add_v4(dst + 8 * nb, x0, x1, c0, c1);
      else red_add_v4(dst + 8 * nb, a0, a1, x0, x1);
#endif
    }
    if (t == 0) {
#if VPLAIN
      part_l_of(a, blockIdx.x + seg, h)[r0] = l0 * sc0;
      part_l_of(a, blockIdx.x + seg, h)[r0 + 8] = l1 * sc1;
#else
      red_add_f32(acc_l_of(a, slot) + r0, l0 * sc0);
      red_add_f32(acc_l_of(a, slot) + r0 + 8, l1 * sc1);
#endif
    }
    seg_last = seg;
#if TBATCH == 0 && !VBULK
    if (ticket(a, smem, seg, h, tid, npiece, ntl + 1) && tid == 0) {
      volatile uint32_t* fin = (volatile uint32_t*)(smem + OFF_FIN) + 32 * h;
      fin[(seg - seg0) >> 5] |= 1u << ((seg - seg0) & 31);
    }
#endif
#endif
  }
#if PHASES
  PH(0);
  if (tid == 0 && a.dbg) {
    unsigned long long* d = (unsigned long long*)a.dbg + (blockIdx.x * 2 + h) * 8;
    for (int k = 0; k < 6; k++) d[k] = ph_acc[k];
    d[6] = n;
  }
#endif
#if !SKEL
  STAMP(a, 1 + h, 2);
  verify_tail(a, smem, seg_start, h, tid, seg0, seg_last, lo_tile, lo_tile + n, vsc, gpre);
#endif
  STAMP(a, 1 + h, 5);
}
#endif

// ----------------------------------------------------------------------------------------------------------------
// decode consumer (L = 1): per-warp mma.sync on 32 tokens of each tile
// ----------------------------------------------------------------------------------------------------------------
#if L == 1
DEVI void consumer_decode(const Args& a, uint8_t* smem, const int* seg_start, int seg0, int t0, int n, int h, int tlen = 0) {
  const int tid = threadIdx.x - 128 * (1 + h), w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const float ksc = *a.ksc, vsc = *a.vsc;
  const float c = a.qk_scale * ksc;
  GatePre nogate;
  nogate.seg = -1;
  const int fold = (NTFOLD && a.nseg == 1 && blockIdx.x == 0 && n > 0) ? 1 : 0;
#if !SKEL
#if ETK
  if (a.nseg == 1) {
    if (!fold && blockIdx.x == 0) {   // the new-token unit published on its own (CTA 0 has no tiles)
      asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
      named_sync(1 + h, 128);
      if (tid == 0) asm volatile("red.release.gpu.global.add.u64 [%0], %1;\n" :: "l"((unsigned long long*)(a.cnt + 2048) + h), "l"(1ull) : "memory");
    }
  } else
#endif
  if (!fold)
    for (int sg = blockIdx.x; sg < a.nseg; sg += gridDim.x)
      if (ticket(a, smem, sg, h, tid, 1, seg_start[sg + 1] - seg_start[sg] + 1)) finish(a, smem, sg, h, tid, vsc, nogate);
#endif
  STAMP(a, 1 + h, 15);
  if (n <= 0) { STAMP(a, 1 + h, 5); return; }
  TileIt it; it.load(a, seg_start, seg0, t0);
  if (tlen > 0) { it.t = 0; it.ntl = 1 << 24; it.seq = tlen; }   // token split: local tiles, mask at the range end
  int i = 0;
  while (i < n) {
    const int npiece = min(it.ntl - it.t, n - i);
#ifdef WATCHDOG
    if (npiece <= 0) { printf("BAD PIECE block %d tid %d seg %d t %d ntl %d i %d n %d\n", blockIdx.x, threadIdx.x, it.seg, it.t, it.ntl, i, n); __trap(); }
#endif
    const int seg = it.seg, ntl = it.ntl, seq = it.seq;
    const int kvh = it.hp * 2 + h;
    if (tid < R) asm volatile("prefetch.global.L2 [%0];" :: "l"(a.qkv + (size_t)it.b * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + tid) * 64));
    // q row g of kv head kvh: dims 4t.., 16+4t.., 32+4t.., 48+4t..
    uint32_t qa[4];
    {
      const __nv_bfloat16* qp = a.qkv + (size_t)it.b * QKV_STRIDE + (kvh * 8 + g) * 64 + 4 * t;
      float x[16];
      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        uint2 u = *(const uint2*)(qp + 16 * k);
        const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
        float2 f0 = __bfloat1622float2(p2[0]), f1 = __bfloat1622float2(p2[1]);
        x[4 * k] = f0.x; x[4 * k + 1] = f0.y; x[4 * k + 2] = f1.x; x[4 * k + 3] = f1.y;
      }
#pragma unroll
      for (int k = 0; k < 16; k++) ss += x[k] * x[k];
      ss = quad_sum(ss);
      const float inv = rsqrtf(ss / 64.f + a.eps);
#pragma unroll
      for (int k = 0; k < 4; k++) qa[k] = pack_e4m3x4(x[4 * k] * inv, x[4 * k + 1] * inv, x[4 * k + 2] * inv, x[4 * k + 3] * inv);
    }
    float m = -INFINITY, l = 0.f;
    float o[8][4];
#pragma unroll
    for (int nb = 0; nb < 8; nb++) { o[nb][0] = o[nb][1] = o[nb][2] = o[nb][3] = 0.f; }
    for (int k = 0; k < npiece; k++) {
      const int gi = i + k;
      const int sk = gi % STAGES;
      PROG(a, 100000 + gi * 10);
      mbar_wait(bar_addr(smem, B_KFULL(sk)), (gi / STAGES) & 1);
      if (gi == 0) STAMP(a, 1 + h, 11);
      if (gi == n - 1) STAMP(a, 1 + h, 9);
      if (gi == n - 2) STAMP(a, 1 + h, 7);
      PROG(a, 100001 + gi * 10);
      const uint32_t kbase = smem_u32(smem + OFF_RAW + sk * RAW_BYTES);
      float sc[4][4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
        const int tok = 32 * w + 8 * j + (lane & 7);
        const int chunk = 4 * h + (lane >> 3);
        uint32_t r0, r1, r2, r3;
        ldsm_x4(kbase + tok * 128 + ((chunk ^ (tok & 7)) << 4), r0, r1, r2, r3);
        mma_e4m3_16832(sc[j], qa[0], 0u, qa[1], 0u, r0, r1);
        mma_e4m3_16832(sc[j], qa[2], 0u, qa[3], 0u, r2, r3);
      }
      float p[8];
#if SKEL
#pragma unroll
      for (int j = 0; j < 4; j++) { p[2 * j] = sc[j][0]; p[2 * j + 1] = sc[j][1]; }
#else
      const int kb0 = it.t * BN + 32 * w + 2 * t;
      const bool ragged = (it.t + 1) * BN > seq;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        p[2 * j] = (ragged && kb0 + 8 * j >= seq) ? -INFINITY : sc[j][0];
        p[2 * j + 1] = (ragged && kb0 + 8 * j + 1 >= seq) ? -INFINITY : sc[j][1];
      }
      float mx = fmaxf(fmaxf(fmaxf(p[0], p[1]), fmaxf(p[2], p[3])), fmaxf(fmaxf(p[4], p[5]), fmaxf(p[6], p[7]))) * c;
      if (__any_sync(FULLMASK, mx > m)) {
        mx = warp_quad_max(mx);
        const float mn = fmaxf(m, mx);
        const float al = ex2(m - ((mn == -INFINITY) ? 0.f : mn));
        l *= al;
#pragma unroll
        for (int nb = 0; nb < 8; nb++) { o[nb][0] *= al; o[nb][1] *= al; }
        m = mn;
      }
      const float bb = 8.f - ((m == -INFINITY) ? 0.f : m);
#pragma unroll
      for (int e = 0; e < 8; e++) { p[e] = ex2(fmaf(p[e], c, bb)); l += p[e]; }
#endif
      const uint32_t pa0 = pack_e4m3x4(p[0], p[1], p[2], p[3]);
      const uint32_t pa2 = pack_e4m3x4(p[4], p[5], p[6], p[7]);
      // V fragments straight from the raw rows: ldmatrix.trans (b16 = 2 dims) + byte permutes (FA3 selectors)
      // give 4 tokens {2t, 2t+1, 8+2t, 9+2t} (= the P order) of dim 16dc+2g (0x6420) / 16dc+2g+1 (0x7531)
      const uint32_t vbase = kbase + 16384;
#if KVSPLIT
      mbar_wait(bar_addr(smem, B_VLAND(sk)), (gi / STAGES) & 1);
#endif
#pragma unroll
      for (int dc = 0; dc < 4; dc++) {
        const int tok = 32 * w + 8 * (lane >> 3) + (lane & 7);
        const int chunk = 4 * h + dc;
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vbase + tok * 128 + ((chunk ^ (tok & 7)) << 4), r0, r1, r2, r3);
        mma_e4m3_16832(o[2 * dc], pa0, 0u, pa2, 0u, prmt(r0, r1, 0x6420), prmt(r2, r3, 0x6420));
        mma_e4m3_16832(o[2 * dc + 1], pa0, 0u, pa2, 0u, prmt(r0, r1, 0x7531), prmt(r2, r3, 0x7531));
      }
      {   // C112 (A4): release the stage only after the PV HMMAs (they waited on every ldmatrix of it): arrive address + (dep & 0)
        uint32_t zlt, zgt;   // lanemask_lt & lanemask_gt = 0 in every lane, opaque to the compiler (no fold, no smem scratch)
        asm("mov.u32 %0, %%lanemask_lt;" : "=r"(zlt));
        asm("mov.u32 %0, %%lanemask_gt;" : "=r"(zgt));
        const uint32_t dep = (__float_as_uint(o[0][0]) ^ __float_as_uint(o[2][0]) ^ __float_as_uint(o[4][0]) ^
                              __float_as_uint(o[6][0])) & zlt & zgt;
        __syncwarp();
        if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(sk)) + dep);
      }
      it.next(a, seg_start);
    }
    i += npiece;
    if (i == n) STAMP(a, 1 + h, 2);
#if SKEL
    if (o[0][0] == 1234.5f && l == 77.f) a.acc_o[tid] = o[1][1];
#else
    // warp partial scaled to 2^(m - 8 - _a4_RREF) -> smem [4][8][64] (+ l [4][8]) -> WG sum -> red.add
    l = quad_sum(l);
    const float sc = ex2(m - 8.f - RREF_C);
    float* sw = (float*)(smem + OFF_Q) + h * (4 * 8 * 64 + 32);
#pragma unroll
    for (int dc = 0; dc < 4; dc++)
      *(float4*)(sw + (w * 8 + g) * 64 + 16 * dc + 4 * t) =
          make_float4(o[2 * dc][0] * sc, o[2 * dc + 1][0] * sc, o[2 * dc][1] * sc, o[2 * dc + 1][1] * sc);
    if (t == 0) sw[4 * 8 * 64 + w * 8 + g] = l * sc;
    named_sync(1 + h, 128);
    const int slot = seg * 2 + h;
#if ETK
    // nseg == 1 (one piece per CTA): T (high word, tiles) elects the last warpgroup and is in flight together with the
    // reds; D (low word, published units = tiles + the new token) is added after the fence. The last warpgroup waits
    // for D = ntl + 1 - its units, then reads the accumulator (its own reds were fenced too).
    unsigned long long* c64 = (unsigned long long*)(a.cnt + 2048) + slot;
    const bool etk = (a.nseg == 1);
    unsigned long long t_old = 0;
    if (etk && tid == 0)
      asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;\n" : "=l"(t_old) : "l"(c64), "l"((unsigned long long)npiece << 32) : "memory");
#endif
    {
      const int e = tid * 4;  // 512 floats, 4 per thread
      float4 v0 = *(float4*)(sw + e), v1 = *(float4*)(sw + 512 + e), v2 = *(float4*)(sw + 1024 + e), v3 = *(float4*)(sw + 1536 + e);
      float* dst = acc_o_of(a, slot) + e;
      red_add_v4(dst, v0.x + v1.x + v2.x + v3.x, v0.y + v1.y + v2.y + v3.y, v0.z + v1.z + v2.z + v3.z, v0.w + v1.w + v2.w + v3.w);
      if (tid < 8) {
        const float* sl = sw + 4 * 8 * 64;
        red_add_f32(acc_l_of(a, slot) + tid, sl[tid] + sl[8 + tid] + sl[16 + tid] + sl[24 + tid]);
      }
    }
    PROG(a, 200000 + seg);
    if (i == n) STAMP(a, 1 + h, 12);
#if ETK
    if (etk) {
      asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
      STAMP(a, 1 + h, 13);
      named_sync(1 + h, 128);
      volatile int* flag = (volatile int*)(smem + OFF_BAR + 256 + 4 * h);
      if (tid == 0) {
        const int units = npiece + fold;
        const bool lw = (int)(t_old >> 32) + npiece == ntl;
        if (!lw) {
#if ETK == 2
          asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;\n" :: "l"(c64), "l"((unsigned long long)units) : "memory");
#else
          asm volatile("red.release.gpu.global.add.u64 [%0], %1;\n" :: "l"(c64), "l"((unsigned long long)units) : "memory");
#endif
          STAMP(a, 1 + h, 1);
        } else {
          const unsigned need = (unsigned)(ntl + 1 - units);
          unsigned long long cur = t_old;
          int polls = 0;
          while ((unsigned)(cur & 0xffffffffull) < need) {
#if ETK == 2
            asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];\n" : "=l"(cur) : "l"(c64) : "memory");
#else
            asm volatile("ld.acquire.gpu.global.u64 %0, [%1];\n" : "=l"(cur) : "l"(c64) : "memory");
#endif
            polls++;
          }
          asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
          STAMP(a, 1 + h, 1);
#ifdef TIMELINE
          ((unsigned long long*)a.dbg)[(blockIdx.x * 3) * 16 + 2 + h * 10] = 1000000000000ull + polls;
#endif
        }
        *flag = lw;
      }
      named_sync(1 + h, 128);
      STAMP(a, 1 + h, 14);
      if (*flag) { STAMP(a, 1 + h, 3); finish(a, smem, seg, h, tid, vsc, nogate); STAMP(a, 1 + h, 4); }
    } else
#endif
    if (ticket(a, smem, seg, h, tid, (tlen > 0 ? 1 : npiece) + ((i == n) ? fold : 0), tlen > 0 ? (int)gridDim.x + 1 : ntl + 1)) { PROG(a, 300000 + seg); if (i == n) STAMP(a, 1 + h, 3); finish(a, smem, seg, h, tid, vsc, nogate); if (i == n) STAMP(a, 1 + h, 4); }
    PROG(a, 400000 + seg);
    named_sync(1 + h, 128);  // scratch reuse by the next piece
#endif
  }
  STAMP(a, 1 + h, 5);
}
#endif


#if L == 1 && (DYN || XARR == 2)
// =====================================================================================================================
// S1 DYN: decode full with a dynamic tail. Every CTA owns a static head of F = FHEAD% of its fair share (tiles
// [c F, (c+1) F) of the global segment-major tile space); the rest is a pool: CHA-tile chunks, then TAIL1 x G single
// tiles, handed out by a self-resetting global counter (cnt[4094]; cnt[4095] counts finished producers). The producer
// tells the consumers what each stage holds through a per-stage descriptor (seg, tile, piece start / end, exit),
// published with one extra release arrive on KFULL (count 129). Pieces end at chunk ends and segment ends.
// =====================================================================================================================
#define DESC_X(s) (*(volatile int*)(smem + OFF_FIN + 8 * (s)))
#define DESC_Y(s) (*(volatile int*)(smem + OFF_FIN + 8 * (s) + 4))
#define DF_PS (1 << 24)
#define DF_PE (1 << 25)
#define DF_EXIT (1 << 26)

DEVI int seg_of_tile(const int* seg_start, int nseg, int g) {
  int lo = 0, hi = nseg - 1;          // largest s with seg_start[s] <= g
  while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (seg_start[mid] <= g) lo = mid; else hi = mid - 1; }
  return lo;
}

DEVI void gather_dyn(const Args& a, uint8_t* smem, const int* seg_start, int w, int lane) {
  const int G = gridDim.x, cta = blockIdx.x;
#if PPH
  unsigned long long pph_wait = 0; const unsigned long long pph_t0 = clock64();
#endif
  const int NT = seg_start[a.nseg];
  const int F = (int)(((long long)NT * FHEAD) / (100LL * G));
  const int PBASE = G * F, P = NT - PBASE;
  const int LT = min(P, TAIL1 * G);
  const int PA = P - LT;
  const int NA = (PA + CHA - 1) / CHA;
  int* gnext = a.cnt + 4094;
  int* gdone = a.cnt + 4095;
  const bool leader = (w == 0 && lane == 0);
  volatile int* bc = (volatile int*)(smem + OFF_FIN + 128);   // [2 parities][2] chunk broadcast
  int pend1 = 0, pend2 = 0;
  bool grabbing = true;
  if (leader && !NOATOM) {
    asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], 1;" : "=r"(pend1) : "l"(gnext) : "memory");
    asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], 1;" : "=r"(pend2) : "l"(gnext) : "memory");
  }
  int cs = cta * F, ce = cs + F, par = 0;
  int cseg = (F > 0) ? seg_of_tile(seg_start, a.nseg, cs) : 0;
  int sb0 = seg_start[cseg], sb1 = seg_start[cseg + 1];
  bool newchunk = true;
  // next tile (global index) of this CTA's sequence, or -1; flags: piece start / chunk end
#if DYNSTAT
  cs = (int)(((long long)cta * NT) / G); ce = (int)(((long long)(cta + 1) * NT) / G);
  cseg = seg_of_tile(seg_start, a.nseg, min(cs, NT - 1));
  sb0 = seg_start[cseg]; sb1 = seg_start[cseg + 1];
  auto next_tile = [&](bool& ps, bool& cend) -> int {
    if (cs >= ce) return -1;
    const int g = cs++;
    while (g >= sb1) { cseg++; sb0 = sb1; sb1 = seg_start[cseg + 1]; }
    ps = newchunk || g == sb0;
    newchunk = false;
    cend = (cs == ce);
    return g;
  };
#else
  auto next_tile = [&](bool& ps, bool& cend) -> int {
    if (cs >= ce) {
      if (leader) {
        int s0 = -1, e0 = -1;
        if (grabbing) {
          const int k = pend1;
          pend1 = pend2;
          if (k < NA) { s0 = PBASE + k * CHA; e0 = min(s0 + CHA, PBASE + PA); }
          else if (k - NA < LT) { s0 = PBASE + PA + (k - NA); e0 = s0 + 1; }
          if (s0 >= 0) asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], 1;" : "=r"(pend2) : "l"(gnext) : "memory");
          else grabbing = false;
        }
        bc[2 * par] = s0; bc[2 * par + 1] = e0;
      }
      named_sync(3, 128);
      const int s0 = bc[2 * par], e0 = bc[2 * par + 1];
      par ^= 1;
      if (s0 < 0) return -1;
      cs = s0; ce = e0;
      cseg = seg_of_tile(seg_start, a.nseg, cs);
      sb0 = seg_start[cseg]; sb1 = seg_start[cseg + 1];
      newchunk = true;
    }
    const int g = cs++;
    while (g >= sb1) { cseg++; sb0 = sb1; sb1 = seg_start[cseg + 1]; }
    ps = newchunk || g == sb0;
    newchunk = false;
    cend = (cs == ce);
    return g;
  };
#endif
  // current / next tile state. The page-row load of tile i+1 must be issued BEFORE tile i's cp.asyncs and consumed only
  // after tile i+1's EMPTY wait (a load issued after the cp.asyncs queues behind them; copying a pending load register
  // before the wait stalls there): two row registers alternate (loop unrolled by 2), no copies.
  bool ps_n, ce_n;
  int g_n = next_tile(ps_n, ce_n);
  int rvA = 0, rvB = 0, seg_n = 0, t_n = 0, ntl_n = 1;
  int seqc_seg = -1, seqc = 0;   // seq_len of the last segment touched (one global load per segment, not per tile)
#define FETCH_DYN(RV)                                                                       \
  if (g_n >= 0) {                                                                           \
    seg_n = cseg; t_n = g_n - sb0; ntl_n = sb1 - sb0;                                       \
    const int b_ = seg_n / HP;                                                              \
    if (seg_n != seqc_seg) { seqc = a.seq_lens[b_]; seqc_seg = seg_n; }                     \
    const int tok = t_n * BN + 32 * w + lane;                                               \
    const int row = page_row(a.pt + (size_t)b_ * a.pt_stride, tok, seqc);                   \
    RV = tok < seqc ? row : (row | (int)0x80000000);                                        \
  }
#define ISSUE_DYN(CUR)                                                                      \
  {                                                                                         \
    const int s = i % STAGES;                                                               \
    const int seg = seg_n, t = t_n, ntl = ntl_n;                                            \
    const bool ps = ps_n, pe = ce_n || (t == ntl - 1);                                      \
    g_n = next_tile(ps_n, ce_n);                                                            \
    FETCH_DYN(NEXTRV);                                                                      \
    mbar_wait(bar_addr(smem, B_EMPTY(s)), ((i / STAGES) & 1) ^ 1);                          \
    const uint32_t kdst = smem_u32(smem + OFF_RAW + s * RAW_BYTES);                         \
    const int hp = seg % HP;                                                                \
    _Pragma("unroll") for (int j = 0; j < 8; j++) {                                         \
      const int tw = 4 * j + (lane >> 3);                                                   \
      const int rr = __shfl_sync(FULLMASK, CUR, tw);                                        \
      const int r = 32 * w + tw;                                                            \
      const size_t src = (size_t)(rr & 0x7fffffff) * ROWB + hp * 128 + c * 16;              \
      const uint32_t off = r * 128 + ((c ^ (r & 7)) << 4);                                  \
      const int sz = rr >= 0 ? 16 : 0;                                                      \
      cp_async16(kdst + off, a.kc + src, sz);                                               \
      cp_async16(kdst + 16384 + off, a.vc + src, sz);                                       \
    }                                                                                       \
    cp_async_arrive_noinc(bar_addr(smem, B_KFULL(s)));                                      \
    if (!DYNP && leader) {                                                                  \
      DESC_X(s) = seg;                                                                      \
      DESC_Y(s) = t | (ps ? DF_PS : 0) | (pe ? DF_PE : 0);                                  \
      mbar_arrive(bar_addr(smem, B_KFULL(s)));                                              \
    }                                                                                       \
    if (i == 0) STAMP(a, 0, 14);                                                            \
    i++;                                                                                    \
  }
  // the metadata of the tile whose rows are loading: (seg_n, t_n, ntl_n, ps_n, ce_n) belong to the CURRENT tile when an
  // ISSUE_DYN starts; it advances them to the next tile before the wait.
  int cur_seg_dummy = 0; (void)cur_seg_dummy;
  FETCH_DYN(rvA);
  const int c = lane & 7;
  int i = 0;
  // FETCH_DYN inside ISSUE_DYN overwrites seg_n/t_n: keep the current tile's metadata first (done in the macro)
  for (;;) {
    if (g_n < 0) break;
#define NEXTRV rvB
    ISSUE_DYN(rvA)
#undef NEXTRV
    if (g_n < 0) break;
#define NEXTRV rvA
    ISSUE_DYN(rvB)
#undef NEXTRV
  }
#undef ISSUE_DYN
#undef FETCH_DYN
  // exit descriptor
  if (!DYNP) {
    const int s = i % STAGES;
    mbar_wait(bar_addr(smem, B_EMPTY(s)), ((i / STAGES) & 1) ^ 1);
    if (leader) { DESC_X(s) = 0; DESC_Y(s) = DF_EXIT; }
    __syncwarp();
    mbar_arrive(bar_addr(smem, B_KFULL(s)));               // 128 plain arrives ...
    if (leader) mbar_arrive(bar_addr(smem, B_KFULL(s)));   // ... + the descriptor's
  }
  STAMP(a, 0, 1);
#if PPH
  if (leader && a.dbg) { ((unsigned long long*)a.dbg)[blockIdx.x * 4] = pph_wait; ((unsigned long long*)a.dbg)[blockIdx.x * 4 + 1] = clock64() - pph_t0; ((unsigned long long*)a.dbg)[blockIdx.x * 4 + 2] = i; }
#endif
  if (leader && !NOATOM) {
    // every grab this CTA issued has returned (pend2 read) -> count this producer done; the last one resets the pool
    int sink = pend2;
    asm volatile("" :: "r"(sink));
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(gdone) : "memory");
    if (old == G - 1) {
      asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" :: "l"(gnext) : "memory");
      asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" :: "l"(gdone) : "memory");
    }
  }
}

DEVI void consumer_decode_dyn(const Args& a, uint8_t* smem, const int* seg_start, int h) {
  const int tid = threadIdx.x - 128 * (1 + h), w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const float ksc = *a.ksc, vsc = *a.vsc;
  const float c = a.qk_scale * ksc;
  GatePre nogate;
  nogate.seg = -1;
  for (int sg = blockIdx.x; sg < a.nseg; sg += gridDim.x)
    if (ticket(a, smem, sg, h, tid, 1, seg_start[sg + 1] - seg_start[sg] + 1)) finish(a, smem, sg, h, tid, vsc, nogate);
  STAMP(a, 1 + h, 15);
  int gi = 0;
  for (;;) {   // pieces: the first tile's descriptor opens the piece (or says exit)
    {
      const int sk = gi % STAGES;
      mbar_wait(bar_addr(smem, B_KFULL(sk)), (gi / STAGES) & 1);
    }
    const int dx0 = DESC_X(gi % STAGES), dy0 = DESC_Y(gi % STAGES);
    if (dy0 & DF_EXIT) break;
    if (gi == 0) STAMP(a, 1 + h, 11);
    const int seg = dx0;
    const int b = seg / HP, kvh = (seg % HP) * 2 + h;
    const int seq = a.seq_lens[b];
    const int ntl = seg_start[seg + 1] - seg_start[seg];
    if (tid < R) asm volatile("prefetch.global.L2 [%0];" :: "l"(a.qkv + (size_t)b * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + tid) * 64));
    uint32_t qa[4];
    {
      const __nv_bfloat16* qp = a.qkv + (size_t)b * QKV_STRIDE + (kvh * 8 + g) * 64 + 4 * t;
      float x[16];
      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        uint2 u = *(const uint2*)(qp + 16 * k);
        const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
        float2 f0 = __bfloat1622float2(p2[0]), f1 = __bfloat1622float2(p2[1]);
        x[4 * k] = f0.x; x[4 * k + 1] = f0.y; x[4 * k + 2] = f1.x; x[4 * k + 3] = f1.y;
      }
#pragma unroll
      for (int k = 0; k < 16; k++) ss += x[k] * x[k];
      ss = quad_sum(ss);
      const float inv = rsqrtf(ss / 64.f + a.eps);
#pragma unroll
      for (int k = 0; k < 4; k++) qa[k] = pack_e4m3x4(x[4 * k] * inv, x[4 * k + 1] * inv, x[4 * k + 2] * inv, x[4 * k + 3] * inv);
    }
    float m = -INFINITY, l = 0.f;
    float o[8][4];
#pragma unroll
    for (int nb = 0; nb < 8; nb++) { o[nb][0] = o[nb][1] = o[nb][2] = o[nb][3] = 0.f; }
    int npiece = 0, dy = dy0;
    for (;;) {   // tiles of the piece (the first tile's barrier was waited above)
      const int sk = gi % STAGES;
      if (npiece > 0) {
        mbar_wait(bar_addr(smem, B_KFULL(sk)), (gi / STAGES) & 1);
        dy = DESC_Y(sk);
      }
      const int tt = dy & 0xffffff;
      const uint32_t kbase = smem_u32(smem + OFF_RAW + sk * RAW_BYTES);
#if DYNSKEL
      if (tt == -5) l += 1.f;
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(sk)));
      npiece++;
      gi++;
      if (dy & DF_PE) break;
      continue;
#endif
      float sc[4][4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
        const int tok = 32 * w + 8 * j + (lane & 7);
        const int chunk = 4 * h + (lane >> 3);
        uint32_t r0, r1, r2, r3;
        ldsm_x4(kbase + tok * 128 + ((chunk ^ (tok & 7)) << 4), r0, r1, r2, r3);
        mma_e4m3_16832(sc[j], qa[0], 0u, qa[1], 0u, r0, r1);
        mma_e4m3_16832(sc[j], qa[2], 0u, qa[3], 0u, r2, r3);
      }
      float p[8];
      const int kb0 = tt * BN + 32 * w + 2 * t;
      const bool ragged = (tt + 1) * BN > seq;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        p[2 * j] = (ragged && kb0 + 8 * j >= seq) ? -INFINITY : sc[j][0];
        p[2 * j + 1] = (ragged && kb0 + 8 * j + 1 >= seq) ? -INFINITY : sc[j][1];
      }
      float mx = fmaxf(fmaxf(fmaxf(p[0], p[1]), fmaxf(p[2], p[3])), fmaxf(fmaxf(p[4], p[5]), fmaxf(p[6], p[7]))) * c;
      if (__any_sync(FULLMASK, mx > m)) {
        mx = warp_quad_max(mx);
        const float mn = fmaxf(m, mx);
        const float al = ex2(m - ((mn == -INFINITY) ? 0.f : mn));
        l *= al;
#pragma unroll
        for (int nb = 0; nb < 8; nb++) { o[nb][0] *= al; o[nb][1] *= al; }
        m = mn;
      }
      const float bb = 8.f - ((m == -INFINITY) ? 0.f : m);
#pragma unroll
      for (int e = 0; e < 8; e++) { p[e] = ex2(fmaf(p[e], c, bb)); l += p[e]; }
      const uint32_t pa0 = pack_e4m3x4(p[0], p[1], p[2], p[3]);
      const uint32_t pa2 = pack_e4m3x4(p[4], p[5], p[6], p[7]);
      const uint32_t vbase = kbase + 16384;
#pragma unroll
      for (int dc = 0; dc < 4; dc++) {
        const int tok = 32 * w + 8 * (lane >> 3) + (lane & 7);
        const int chunk = 4 * h + dc;
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vbase + tok * 128 + ((chunk ^ (tok & 7)) << 4), r0, r1, r2, r3);
        mma_e4m3_16832(o[2 * dc], pa0, 0u, pa2, 0u, prmt(r0, r1, 0x6420), prmt(r2, r3, 0x6420));
        mma_e4m3_16832(o[2 * dc + 1], pa0, 0u, pa2, 0u, prmt(r0, r1, 0x7531), prmt(r2, r3, 0x7531));
      }
      {   // C112 (A4): release the stage only after the PV HMMAs (they waited on every ldmatrix of it): arrive address + (dep & 0)
        uint32_t zlt, zgt;   // lanemask_lt & lanemask_gt = 0 in every lane, opaque to the compiler (no fold, no smem scratch)
        asm("mov.u32 %0, %%lanemask_lt;" : "=r"(zlt));
        asm("mov.u32 %0, %%lanemask_gt;" : "=r"(zgt));
        const uint32_t dep = (__float_as_uint(o[0][0]) ^ __float_as_uint(o[2][0]) ^ __float_as_uint(o[4][0]) ^
                              __float_as_uint(o[6][0])) & zlt & zgt;
        __syncwarp();
        if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(sk)) + dep);
      }
      npiece++;
      gi++;
      if (dy & DF_PE) break;
    }
    // piece end: warp partial scaled to 2^(m - 8 - RREF) -> smem -> WG sum -> red.add, ticket, finish if last
    l = quad_sum(l);
    const float scl = ex2(m - 8.f - RREF_C);
    float* sw = (float*)(smem + OFF_Q) + h * (4 * 8 * 64 + 32);
#pragma unroll
    for (int dc = 0; dc < 4; dc++)
      *(float4*)(sw + (w * 8 + g) * 64 + 16 * dc + 4 * t) =
          make_float4(o[2 * dc][0] * scl, o[2 * dc + 1][0] * scl, o[2 * dc][1] * scl, o[2 * dc + 1][1] * scl);
    if (t == 0) sw[4 * 8 * 64 + w * 8 + g] = l * scl;
    named_sync(1 + h, 128);
    const int slot = seg * 2 + h;
    {
      const int e = tid * 4;
      float4 v0 = *(float4*)(sw + e), v1 = *(float4*)(sw + 512 + e), v2 = *(float4*)(sw + 1024 + e), v3 = *(float4*)(sw + 1536 + e);
      float* dst = acc_o_of(a, slot) + e;
      red_add_v4(dst, v0.x + v1.x + v2.x + v3.x, v0.y + v1.y + v2.y + v3.y, v0.z + v1.z + v2.z + v3.z, v0.w + v1.w + v2.w + v3.w);
      if (tid < 8) {
        const float* sl = sw + 4 * 8 * 64;
        red_add_f32(acc_l_of(a, slot) + tid, sl[tid] + sl[8 + tid] + sl[16 + tid] + sl[24 + tid]);
      }
    }
    if (ticket(a, smem, seg, h, tid, npiece, ntl + 1)) finish(a, smem, seg, h, tid, vsc, nogate);
    named_sync(1 + h, 128);  // scratch reuse by the next piece
  }
  STAMP(a, 1 + h, 2);
  STAMP(a, 1 + h, 5);
}
#endif


#if L == 1 && D1F == 2
// decode-1 full: barriers initialized at entry; the schedule runs on a CONSUMER warp (WG2 warp 0); the producer
// verifies the R11 guess against seq_lens itself (one load, in parallel with the guessed page rows) and on the fast path
// issues the gathers without waiting for any schedule
DEVI void d1f_schedule(const Args& a, int* sched, int* seg_start, int tid) {
      int carry = 0;
      if (tid == 0) seg_start[0] = 0;
      for (int base = 0; base < a.nseg; base += 32) {
        const int sgi = base + tid;
        int v = sgi < a.nseg ? seg_tiles(a.seq_lens, sgi) : 0;
#pragma unroll
        for (int m = 1; m < 32; m <<= 1) { int u = __shfl_up_sync(FULLMASK, v, m); if (tid >= m) v += u; }
        if (sgi < a.nseg) seg_start[sgi + 1] = carry + v;
        carry += __shfl_sync(FULLMASK, v, 31);
      }
      const int NT = carry, G = gridDim.x, cta = blockIdx.x;
      __syncwarp();
      // equal shares of a virtual tile space with WPAD pad tiles before every segment but the first: a CTA whose range
      // straddles a segment boundary (an extra piece: Q, flush, ticket, pipeline restart) gets ~WPAD fewer real tiles
      auto real_of = [&](int v) -> int {
        if (WPAD == 0) return v;
        // segment s >= 1 occupies virtual [seg_start[s] + WPAD*(s-1), seg_start[s+1] + WPAD*s): pad, then real tiles;
        // s = number of segments whose virtual span ends at or before v (one ballot per 32 segments)
        int sg = 0;
        for (int base = 0; base < a.nseg; base += 32) {
          const int sgi = base + tid;
          sg += __popc(__ballot_sync(FULLMASK, sgi < a.nseg && seg_start[sgi + 1] + WPAD * sgi <= v));
        }
        if (sg >= a.nseg) return NT;
        const int vs = seg_start[sg] + WPAD * max(sg - 1, 0);
        return seg_start[sg] + max(0, v - vs - (sg > 0 ? WPAD : 0));
      };
      const int padn = (L == 1 && NTPAD && a.nseg == 1) ? NTPAD : 0;
      const int NTV = NT + WPAD * max(a.nseg - 1, 0) + padn;
      const int lo = max(0, real_of((int)((unsigned)(cta * NTV) / (unsigned)G)) - padn);
      const int hi = cta + 1 == G ? NT : max(0, real_of((int)((unsigned)((cta + 1) * NTV) / (unsigned)G)) - padn);
      // first segment with seg_start[seg + 1] > lo
      int seg0 = 0;
      for (int base = 0; base < a.nseg; base += 32) {
        const int sgi = base + tid;
        const bool before = sgi < a.nseg && seg_start[sgi + 1] <= lo;
        seg0 += __popc(__ballot_sync(FULLMASK, before));
      }
      if (tid == 0) {
        sched[0] = lo; sched[1] = hi; sched[2] = seg0; sched[3] = lo - seg_start[min(seg0, a.nseg)];
        if (a.nseg == 1) seg_start[2] = a.seq_lens[0];   // raw length for the consumers' token-split check
      }
    }

extern "C" __global__ void __launch_bounds__(384, 1) a4_full(Args a) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
  int* sched = (int*)(smem + OFF_SCHED);
  int* seg_start = sched + 4;
  const int tid = threadIdx.x;
  STAMP(a, tid >> 7, 0);
  const int wg = tid >> 7;
  if (tid == 0) {
    for (int s = 0; s < STAGES; s++) {
      mbar_init(bar_addr(smem, B_KFULL(s)), 32 * GW);
      mbar_init(bar_addr(smem, B_EMPTY(s)), 8);
#if KVSPLIT
      mbar_init(bar_addr(smem, B_VLAND(s)), 32 * GW);
#endif
    }
    mbar_init(bar_addr(smem, B_VFULL(0)), 1);   // schedule ready (VFULL is unused at L = 1)
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (wg == 0) {
    const int sq_real = __ldcg(a.seq_lens);      // B = 1: the verification load goes out first
    int rg[D1NT];
    const int sqg = a.seq_guess;
    const int ntg = max(1, ceil_div(max(sqg, 1), BN));
    const int padg = (NTPAD && a.nseg == 1) ? NTPAD : 0;
    int lo_g = max(0, (int)((unsigned)(blockIdx.x * (ntg + padg)) / (unsigned)gridDim.x) - padg);
    int n_g = max(0, (int)((unsigned)((blockIdx.x + 1) * (ntg + padg)) / (unsigned)gridDim.x) - padg) - lo_g;
    int tok0 = lo_g * BN, tend = sqg;             // this CTA's token range [tok0, tend) (tile split: segment end)
#if TSPLIT
    if (a.nseg == 1 && sqg >= (int)gridDim.x) {
      tok0 = (int)((unsigned)(blockIdx.x * sqg) / gridDim.x);
      tend = (int)((unsigned)((blockIdx.x + 1) * sqg) / gridDim.x);
      n_g = ceil_div(tend - tok0, BN);
    }
#endif
    const int w = tid >> 5, lane = tid & 31;
#pragma unroll
    for (int k = 0; k < D1NT; k++) {
      const int tok = tok0 + k * BN + 32 * w + lane;
      rg[k] = (int)0x80000000;
      if (k < n_g && sqg > 0) {
        const int row = a.pt[min(tok, tend - 1)];
        rg[k] = tok < tend ? row : (row | (int)0x80000000);
      }
    }
    reg_dealloc<PREG>();
    const bool fast = (PAGE == 1) && (a.nseg == 1) && (sq_real == sqg) && (sqg > 0) && (n_g <= D1NT);
    if (fast) {
      const int c = lane & 7;
#pragma unroll
      for (int i = 0; i < D1NT; i++) {
        if (i < n_g) {
          const int s = i % STAGES;
          if (PACE && i >= PACE) mbar_wait(bar_addr(smem, B_KFULL((i - PACE) % STAGES)), ((i - PACE) / STAGES) & 1);
          mbar_wait(bar_addr(smem, B_EMPTY(s)), ((i / STAGES) & 1) ^ 1);
          const uint32_t kdst = smem_u32(smem + OFF_RAW + s * RAW_BYTES);
#if KVSPLIT
#pragma unroll
          for (int j = 0; j < 8; j++) {
            const int tw = 4 * j + (lane >> 3);
            const int rr = __shfl_sync(FULLMASK, rg[i], tw);
            const int r = 32 * w + tw;
            cp_async16(kdst + r * 128 + ((c ^ (r & 7)) << 4), a.kc + (size_t)(rr & 0x7fffffff) * ROWB + c * 16, rr >= 0 ? 16 : 0);
          }
          cp_async_arrive_noinc(bar_addr(smem, B_KFULL(s)));
#pragma unroll
          for (int j = 0; j < 8; j++) {
            const int tw = 4 * j + (lane >> 3);
            const int rr = __shfl_sync(FULLMASK, rg[i], tw);
            const int r = 32 * w + tw;
            cp_async16(kdst + 16384 + r * 128 + ((c ^ (r & 7)) << 4), a.vc + (size_t)(rr & 0x7fffffff) * ROWB + c * 16, rr >= 0 ? 16 : 0);
          }
          cp_async_arrive_noinc(bar_addr(smem, B_VLAND(s)));
#else
#pragma unroll
          for (int j = 0; j < 8; j++) {
            const int tw = 4 * j + (lane >> 3);
            const int rr = __shfl_sync(FULLMASK, rg[i], tw);
            const int r = 32 * w + tw;
            const size_t src = (size_t)(rr & 0x7fffffff) * ROWB + c * 16;
            const uint32_t off = r * 128 + ((c ^ (r & 7)) << 4);
            const int sz = rr >= 0 ? 16 : 0;
            cp_async16(kdst + off, a.kc + src, sz);
            cp_async16(kdst + 16384 + off, a.vc + src, sz);
          }
          cp_async_arrive_noinc(bar_addr(smem, B_KFULL(s)));
#endif
          if (i == 0) STAMP(a, 0, 14);
        }
      }
      STAMP(a, 0, 1);
    } else {
      mbar_wait(bar_addr(smem, B_VFULL(0)), 0);
      const int lo = sched[0], hi = sched[1], seg0 = sched[2], t0 = sched[3];
      const int n = hi - lo;
      if (n > 0 && w < GW) gather(a, smem, seg_start, seg0, t0, n, w, lane);
    }
  } else {
    const int h = wg - 1, ctid = tid - 128 * wg;
    if (wg == 2 && ctid < 32) {
      d1f_schedule(a, sched, seg_start, ctid);
      STAMP(a, 0, 13);
      __syncwarp();
      if (ctid == 0) mbar_arrive(bar_addr(smem, B_VFULL(0)));
    }
    {
      const float ksc = *a.ksc, vsc = *a.vsc;
      for (int sg = blockIdx.x; sg < a.nseg; sg += gridDim.x) newtok_partial(a, smem, sg, h, ctid, a.qk_scale * ksc, ksc, vsc);
    }
    STAMP(a, 1 + h, 10);
    named_sync(4, 256);                                         // schedule ready (consumers only)
    reg_alloc<CREG>();
    const int lo = sched[0], hi = sched[1], seg0 = sched[2], t0 = sched[3];
    const int n = hi - lo;
    (void)lo;
#if TSPLIT
    {
      // the producer's fast path with the token split <=> nseg == 1, exact guess, seq >= G, <= D1NT local tiles
      const int sq = a.nseg == 1 ? seg_start[2] : -1, sqg = a.seq_guess;
      const int tok0 = (int)((unsigned)(blockIdx.x * sqg) / gridDim.x);
      const int tend = (int)((unsigned)((blockIdx.x + 1) * sqg) / gridDim.x);
      if (PAGE == 1 && a.nseg == 1 && sq == sqg && sqg >= (int)gridDim.x && ceil_div(tend - tok0, BN) <= D1NT) {
        consumer_decode(a, smem, seg_start, 0, 0, ceil_div(tend - tok0, BN), h, tend - tok0);
        return;
      }
    }
#endif
    consumer_decode(a, smem, seg_start, seg0, t0, n, h);
  }
}
#else
extern "C" __global__ void __launch_bounds__(NTHR, 1) a4_full(Args a) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  // SW128 tiles need 1024 B-aligned shared addresses
  uint8_t* smem = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
  int* sched = (int*)(smem + OFF_SCHED);
  int* seg_start = sched + 4;
  const int tid = threadIdx.x;
  STAMP(a, tid >> 7, 0);
  const int wg = tid >> 7;
  if (wg == 0) {
#if L == 1 && D1F
    // R11 (approved): this CTA's tiles from seq_guess (page_table sized to seq + 1 on fixed-length decode), page rows of
    // its <= D1NT tiles loaded NOW, in parallel with warp 0's seq_lens read; verified after the schedule (exact)
    int rg[D1NT];
    const int sqg = a.seq_guess;
    const int ntg = max(1, ceil_div(sqg, BN));
    const int padg = (NTPAD && a.nseg == 1) ? NTPAD : 0;
    const int lo_g = max(0, (int)((unsigned)(blockIdx.x * (ntg + padg)) / (unsigned)gridDim.x) - padg);
    const int n_g = max(0, (int)((unsigned)((blockIdx.x + 1) * (ntg + padg)) / (unsigned)gridDim.x) - padg) - lo_g;
#pragma unroll
    for (int k = 0; k < D1NT; k++) {
      const int tok = (lo_g + k) * BN + (tid >> 5) * 32 + (tid & 31);
      rg[k] = (int)0x80000000;
      if (k < n_g && sqg > 0) {
        const int row = a.pt[min(tok, sqg - 1)];
        rg[k] = tok < sqg ? row : (row | (int)0x80000000);
      }
    }
#endif
    // schedule (warp 0): prefix sum of segment tile counts -> this CTA's [lo, hi) and first (segment, tile)
    if (tid < 32) {
      int carry = 0;
      if (tid == 0) seg_start[0] = 0;
      for (int base = 0; base < a.nseg; base += 32) {
        const int sgi = base + tid;
        int v = sgi < a.nseg ? seg_tiles(a.seq_lens, sgi) : 0;
#pragma unroll
        for (int m = 1; m < 32; m <<= 1) { int u = __shfl_up_sync(FULLMASK, v, m); if (tid >= m) v += u; }
        if (sgi < a.nseg) seg_start[sgi + 1] = carry + v;
        carry += __shfl_sync(FULLMASK, v, 31);
      }
      const int NT = carry, G = gridDim.x, cta = blockIdx.x;
      __syncwarp();
      // equal shares of a virtual tile space with WPAD pad tiles before every segment but the first: a CTA whose range
      // straddles a segment boundary (an extra piece: Q, flush, ticket, pipeline restart) gets ~WPAD fewer real tiles
      auto real_of = [&](int v) -> int {
        if (WPAD == 0) return v;
        // segment s >= 1 occupies virtual [seg_start[s] + WPAD*(s-1), seg_start[s+1] + WPAD*s): pad, then real tiles;
        // s = number of segments whose virtual span ends at or before v (one ballot per 32 segments)
        int sg = 0;
        for (int base = 0; base < a.nseg; base += 32) {
          const int sgi = base + tid;
          sg += __popc(__ballot_sync(FULLMASK, sgi < a.nseg && seg_start[sgi + 1] + WPAD * sgi <= v));
        }
        if (sg >= a.nseg) return NT;
        const int vs = seg_start[sg] + WPAD * max(sg - 1, 0);
        return seg_start[sg] + max(0, v - vs - (sg > 0 ? WPAD : 0));
      };
      const int padn = (L == 1 && NTPAD && a.nseg == 1) ? NTPAD : 0;
      const int NTV = NT + WPAD * max(a.nseg - 1, 0) + padn;
      const int lo = max(0, real_of((int)((unsigned)(cta * NTV) / (unsigned)G)) - padn);
      const int hi = cta + 1 == G ? NT : max(0, real_of((int)((unsigned)((cta + 1) * NTV) / (unsigned)G)) - padn);
      // first segment with seg_start[seg + 1] > lo
      int seg0 = 0;
      for (int base = 0; base < a.nseg; base += 32) {
        const int sgi = base + tid;
        const bool before = sgi < a.nseg && seg_start[sgi + 1] <= lo;
        seg0 += __popc(__ballot_sync(FULLMASK, before));
      }
      if (tid == 0) {
        sched[0] = lo; sched[1] = hi; sched[2] = seg0; sched[3] = lo - seg_start[min(seg0, a.nseg)];
        for (int s = 0; s < STAGES; s++) {
          mbar_init(bar_addr(smem, B_KFULL(s)), 32 * GW + ((L == 1 && ((DYN && !DYNP) || XARR)) ? 1 : 0));
          mbar_init(bar_addr(smem, B_EMPTY(s)), (L == 8 && !VTCONS) ? NTRW + 8 : 8);
        }
        for (int v = 0; v < NVT; v++) {
          mbar_init(bar_addr(smem, B_VFULL(v)), NTRW);
          mbar_init(bar_addr(smem, B_VTEMPTY(v)), 8);
      mbar_init(bar_addr(smem, B_VTRDY(v, 0)), 128);
      mbar_init(bar_addr(smem, B_VTRDY(v, 1)), 128);
        }
#if L == 1 && BSORT
        mbar_init(bar_addr(smem, B_SORTED), BSORT == 2 ? 256 : 128);
#if BSORT == 2
        mbar_init(bar_addr(smem, B_KEYS), 1);
#endif
#endif
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      }
    }
    named_sync(3, 128);                                         // schedule + barriers visible to the producer WG
    STAMP(a, 0, 13);
#ifdef TIMELINE
    if (tid == 0) { uint32_t sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); ((unsigned long long*)a.dbg)[(blockIdx.x * 3) * 16 + 15] = sm + 1; }
#endif
    asm volatile("bar.arrive 4, %0;\n" :: "n"(NTHR) : "memory");   // ... and released to the consumers
    reg_dealloc<PREG>();
    const int lo = sched[0], hi = sched[1], seg0 = sched[2], t0 = sched[3];
    const int n = hi - lo;
    PROG(a, 2);
    if (n > 0) {
      const int w = tid >> 5, lane = tid & 31;
#if L == 8
      if (w < GW) gather(a, smem, seg_start, seg0, t0, n, w, lane);
      else if (GW == 2) transposer(a, smem, n, w - GW, lane);
      STAMP(a, 0, 1);
#elif DYN
      (void)n;
#elif BSORT
      if (w < GW) gather_sorted(a, smem, seg_start, seg0, t0, n, w, lane);
#elif D1F
      // fast path only when the guess was exact (same length -> same split); otherwise the regular gather
      const bool ok = (a.nseg == 1) && (__ldcg(a.seq_lens) == sqg) && (n == n_g) && (n <= D1NT) && (seg0 == 0) && (t0 == lo_g);
      if (ok) {
        const int c = lane & 7;
#pragma unroll
        for (int i = 0; i < D1NT; i++) {
          if (i < n) {
            const int s = i % STAGES;
            mbar_wait(bar_addr(smem, B_EMPTY(s)), ((i / STAGES) & 1) ^ 1);
            const uint32_t kdst = smem_u32(smem + OFF_RAW + s * RAW_BYTES);
#pragma unroll
            for (int j = 0; j < 8; j++) {
              const int tw = 4 * j + (lane >> 3);
              const int rr = __shfl_sync(FULLMASK, rg[i], tw);
              const int r = 32 * w + tw;
              const size_t src = (size_t)(rr & 0x7fffffff) * ROWB + c * 16;
              const uint32_t off = r * 128 + ((c ^ (r & 7)) << 4);
              const int sz = rr >= 0 ? 16 : 0;
              cp_async16(kdst + off, a.kc + src, sz);
              cp_async16(kdst + 16384 + off, a.vc + src, sz);
            }
            cp_async_arrive_noinc(bar_addr(smem, B_KFULL(s)));
            if (i == 0) STAMP(a, 0, 14);
          }
        }
        STAMP(a, 0, 1);
      } else if (w < GW) {
        gather(a, smem, seg_start, seg0, t0, n, w, lane);
      }
#else
      if (w < GW) gather(a, smem, seg_start, seg0, t0, n, w, lane);
#endif
    }
#if L == 1 && DYN
#if DYNBASEG
    if (n > 0) gather(a, smem, seg_start, seg0, t0, n, tid >> 5, tid & 31);
#else
    gather_dyn(a, smem, seg_start, tid >> 5, tid & 31);   // runs even with an empty static head (pool grabs)
#endif
#endif
    PROG(a, 999);
#if L == 1 && BSORT == 1
  } else if (wg == 3) {
    named_sync(4, NTHR);                                        // schedule ready
#if SREG < 128
    reg_dealloc<SREG>();
#elif SREG > 128
    reg_alloc<SREG>();
#endif
    const int lo = sched[0], hi = sched[1], seg0 = sched[2], t0 = sched[3];
    sorter(a, smem, seg_start, seg0, t0, hi - lo, tid - 384);
#endif
  } else {
    const int h = wg - 1, ctid = tid - 128 * wg;
#if !SKEL && DBGC != 4 && DBGC != 1
    // the block's new tokens of segments blockIdx.x, blockIdx.x + G, ...: needs no schedule, overlaps the gather start
    {
      const float ksc = *a.ksc, vsc = *a.vsc;
      for (int sg = blockIdx.x; sg < a.nseg; sg += gridDim.x) newtok_partial(a, smem, sg, h, ctid, a.qk_scale * ksc, ksc, vsc);
    }
#endif
    STAMP(a, 1 + h, 10);
    named_sync(4, NTHR);                                        // schedule ready
    reg_alloc<CREG>();
    const int lo = sched[0], hi = sched[1], seg0 = sched[2], t0 = sched[3];
    const int n = hi - lo;
#if L == 1 && BSORT == 2
    csort(a, smem, seg_start, seg0, t0, n, tid - 128);
#endif
    PROG(a, 3);
#if L == 8
    consumer_verify(a, smem, seg_start, seg0, t0, n, h, lo);
#elif (DYN && !DYNP) || XARR == 2
    (void)lo; (void)seg0; (void)t0; (void)n;
    consumer_decode_dyn(a, smem, seg_start, h);
#else
    consumer_decode(a, smem, seg_start, seg0, t0, n, h);
#endif
    PROG(a, 999);
  }
}
#endif
"""
_s1d_SRC = _s1d_HELPERS + _s1d_KERNEL
_S1D_STAGES = 3
_S1D_DEFS = {'D1F': 2, 'PACE': 2, 'FENCEK': 2, 'NTFOLD': 1, 'KVSPLIT': 1}
_s1d_WS = {}
_S1D_READY = {}


def _s1d_kernel(HQ, HKV, PAGE):
    defines = dict(L=1, HQ=HQ, HKV=HKV, PAGE=PAGE, STAGES=_S1D_STAGES, NVT=2, LAG=2, SKEL=0, DBGP=0, DBGC=0, TBATCH=0,
                   COLDNI=0, TPF=0, NEWEARLY=1, GPRE=1, VBULK=0, DBGX=0, PHASES=0, PINGPONG=0, VTCONS=0, TRLDSM=1, F16S=0,
                   WPAD=0, VPLAIN=0, PREG=56, CREG=224, RREF_C=f"{_a4_RREF}f", GW=4)
    defines.update(_S1D_DEFS)
    return _a4rt_build(_s1d_SRC, "a4_full", defines)


def _s1d_eligible(cfg):
    if not (cfg["q_len"] == 1 and cfg["batch"] == 1 and cfg["window"] == 0 and cfg["head_dim"] == 64
            and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["page_size"] == 1):
        return False
    key = (cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"])
    if key not in _S1D_READY:
        ok = _A4_IMPORT_OK
        if ok:
            try:
                _s1d_kernel(*key)
            except Exception as e:  # noqa: BLE001
                print(f"[s1d] NVRTC build/load failed ({str(e).splitlines()[0][:160]!r}); decode-1 full keeps the A4 path")
                ok = False
        _S1D_READY[key] = ok
    return _S1D_READY[key]


def _s1d_decode1(data):
    import ctypes
    cfg = data["config"]
    HQ, HKV = cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"]
    dev = qkv.device
    k = _s1d_kernel(HQ, HKV, cfg["page_size"])
    G = _a4_num_sms(dev)
    key = str(dev)
    ws = _s1d_WS.get(key)
    if ws is None:   # per-(segment, head) fp32 accumulators + tickets: zeroed once, kept zero by each finisher
        ws = (torch.zeros(64 * 2 * 64 * 64, dtype=torch.float32, device=dev), torch.zeros(4096 * 64, dtype=torch.float32, device=dev),
              torch.zeros(4096, dtype=torch.int32, device=dev))
        _s1d_WS[key] = ws
    acc_o, acc_l, cnt = ws
    out = torch.empty((1, 1, HQ * 64), dtype=torch.bfloat16, device=dev)
    qk_scale = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E

    class A(ctypes.Structure):
        _fields_ = [("qkv", ctypes.c_uint64), ("seq", ctypes.c_uint64), ("pt", ctypes.c_uint64), ("loc", ctypes.c_uint64),
                    ("kc", ctypes.c_uint64), ("vc", ctypes.c_uint64), ("ksc", ctypes.c_uint64), ("vsc", ctypes.c_uint64),
                    ("out", ctypes.c_uint64), ("acc_o", ctypes.c_uint64), ("acc_l", ctypes.c_uint64),
                    ("cnt", ctypes.c_uint64), ("pt_stride", ctypes.c_int32), ("nseg", ctypes.c_int32),
                    ("qk_scale", ctypes.c_float), ("eps", ctypes.c_float), ("dbg", ctypes.c_uint64),
                    ("ncopy", ctypes.c_int32), ("part_o", ctypes.c_uint64), ("part_l", ctypes.c_uint64),
                    ("nbands", ctypes.c_int32), ("seq_guess", ctypes.c_int32)]
    args = A(qkv.data_ptr(), data["seq_lens"].data_ptr(), data["page_table"].data_ptr(), data["cache_loc"].data_ptr(),
             data["k_cache"].data_ptr(), data["v_cache"].data_ptr(), data["k_scale"].data_ptr(),
             data["v_scale"].data_ptr(), out.data_ptr(), acc_o.data_ptr(), acc_l.data_ptr(), cnt.data_ptr(),
             data["page_table"].stride(0), HKV // 2, qk_scale, 1e-5, 0, 1, 0, 0, 0,
             data["page_table"].shape[1] * cfg["page_size"] - 1)
    smem = _S1D_STAGES * 32768 + 17408 + 2048 + 512 + 256 + 16 + 4 * 1025 + 1024
    k.launch((G,), (384,), smem, [args])
    return out


_s1d_base_kernel_fn = kernel_fn


def kernel_fn(data: Inputs, pdl=False) -> torch.Tensor:
    if _s1d_eligible(data["config"]):
        return _s1d_decode1(data)
    return _s1d_base_kernel_fn(data, pdl)


# ======================================================================================================================
# S1 R-AUTOTUNE-FULL: config-only autotune of the full-layer decode / verify kernels for the scored geometries
# (batch 16 / 32, q_len 1 / 8, window 0, 16/2 heads, page 1). At the first eager kernel_fn call (never during graph
# capture) we build SYNTHETIC inputs from constants only (ctx 80000, agentic spread 0.075, random pool / page table /
# qkv from a fixed seed; nothing from the caller's data), time each candidate judge-style (L2 flush, graph replay,
# median of 9, interleaved, minus an empty-trivial graph) and keep a per-bucket choice: today's config unless a
# candidate is >= 1.5% faster. The choice is a kernel configuration only (like Triton autotune); any failure keeps
# today's config. Candidates: A4 STAGES 3/4/6 (decode) and 3/4/5 (verify); the S1 decode kernel (an A4 L = 1 copy) with
# page rows RDEPTH tiles ahead (statically named register ring), more stages, and no post-ticket fence.
# ======================================================================================================================
_s1at_HELPERS = r"""
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
typedef unsigned char uint8_t; typedef unsigned short uint16_t; typedef unsigned int uint32_t;
typedef unsigned long long uint64_t; typedef long long int64_t; typedef int int32_t;

#define DEVI __device__ __forceinline__
#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// wgmma smem descriptor: K-major, 128B swizzle, SBO = 1024 B (8 rows x 128 B), tile base 1024 B aligned
DEVI uint64_t desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

// mbarrier
DEVI void mbar_init(uint32_t a, int cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(cnt)); }
DEVI void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory"); }
#ifndef WATCHDOG
DEVI void mbar_wait(uint32_t a, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\n"
               "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n"
               "@!p bra WAIT_%=;\n}\n" :: "r"(a), "r"(parity) : "memory");
}
#else
DEVI uint64_t gtimer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI void mbar_wait(uint32_t a, uint32_t parity) {
  uint64_t t0 = gtimer();
  for (;;) {
    uint32_t ok;
    asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(a), "r"(parity) : "memory");
    if (ok) return;
    if (gtimer() - t0 > 500000000ull) {
      printf("WATCHDOG block %d thread %d bar@%u parity %u\n", blockIdx.x, threadIdx.x, a, parity);
      __trap();
    }
  }
}
#endif
DEVI void cp_async_arrive_noinc(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(a) : "memory"); }
DEVI void cp_async16(uint32_t dst, const void* src, int src_size) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_size) : "memory");
}
DEVI void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
DEVI void named_sync(int id, int cnt) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(cnt) : "memory"); }
template <int N> DEVI void reg_dealloc() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N)); }
template <int N> DEVI void reg_alloc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N)); }

DEVI void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEVI void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEVI void mma_e4m3_16832(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// two f32 -> e4m3x2 (lo = first arg in the low byte)
DEVI uint32_t pack_e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return (uint32_t)r;
}
DEVI uint32_t pack_e4m3x4(float b0, float b1, float b2, float b3) {
  return pack_e4m3x2(b0, b1) | (pack_e4m3x2(b2, b3) << 16);
}
DEVI float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
DEVI uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r; }
DEVI void bulk_reduce_add_f32(void* gdst, uint32_t ssrc, uint32_t bytes) {
  asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;\n" :: "l"(gdst), "r"(ssrc), "r"(bytes) : "memory");
}
DEVI void bulk_commit() { asm volatile("cp.async.bulk.commit_group;\n" ::: "memory"); }
DEVI void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
DEVI void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
DEVI void red_add_v4(float* p, float a, float b, float c, float d) {
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
DEVI void red_add_v2(float* p, float a, float b) {
  asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};\n" :: "l"(p), "f"(a), "f"(b) : "memory");
}
DEVI void red_add_f32(float* p, float a) { asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" :: "l"(p), "f"(a) : "memory"); }
DEVI int atom_add_acqrel(int* p, int v) {
  int old; asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p), "r"(v) : "memory"); return old;
}
DEVI float4 ld_cg_f4(const float* p) {
  float4 v; asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
}
DEVI float ld_cg_f(const float* p) { float v; asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(p) : "memory"); return v; }
// e4m3 byte -> float (exact)
DEVI float e4m3_to_f(uint32_t b) {
  __nv_fp8_e4m3 x; x.__x = (__nv_fp8_storage_t)b; return (float)x;
}

__device__ __forceinline__ void wgmma_m64n128k32_ss_h(uint32_t* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]) : "l"(da), "l"(db), "r"(scale_d));
}

__device__ __forceinline__ void wgmma_m64n128k32_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(da), "l"(db), "r"(scale_d));
}

__device__ __forceinline__ void wgmma_m64n64k32_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(da), "l"(db), "r"(scale_d));
}

__device__ __forceinline__ void wgmma_m64n64k32_rs(float* d, const uint32_t* a, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void fence_regs64(float* d) {
  asm volatile("" : "+f"(d[0]) :: "memory");
  asm volatile("" : "+f"(d[1]) :: "memory");
  asm volatile("" : "+f"(d[2]) :: "memory");
  asm volatile("" : "+f"(d[3]) :: "memory");
  asm volatile("" : "+f"(d[4]) :: "memory");
  asm volatile("" : "+f"(d[5]) :: "memory");
  asm volatile("" : "+f"(d[6]) :: "memory");
  asm volatile("" : "+f"(d[7]) :: "memory");
  asm volatile("" : "+f"(d[8]) :: "memory");
  asm volatile("" : "+f"(d[9]) :: "memory");
  asm volatile("" : "+f"(d[10]) :: "memory");
  asm volatile("" : "+f"(d[11]) :: "memory");
  asm volatile("" : "+f"(d[12]) :: "memory");
  asm volatile("" : "+f"(d[13]) :: "memory");
  asm volatile("" : "+f"(d[14]) :: "memory");
  asm volatile("" : "+f"(d[15]) :: "memory");
  asm volatile("" : "+f"(d[16]) :: "memory");
  asm volatile("" : "+f"(d[17]) :: "memory");
  asm volatile("" : "+f"(d[18]) :: "memory");
  asm volatile("" : "+f"(d[19]) :: "memory");
  asm volatile("" : "+f"(d[20]) :: "memory");
  asm volatile("" : "+f"(d[21]) :: "memory");
  asm volatile("" : "+f"(d[22]) :: "memory");
  asm volatile("" : "+f"(d[23]) :: "memory");
  asm volatile("" : "+f"(d[24]) :: "memory");
  asm volatile("" : "+f"(d[25]) :: "memory");
  asm volatile("" : "+f"(d[26]) :: "memory");
  asm volatile("" : "+f"(d[27]) :: "memory");
  asm volatile("" : "+f"(d[28]) :: "memory");
  asm volatile("" : "+f"(d[29]) :: "memory");
  asm volatile("" : "+f"(d[30]) :: "memory");
  asm volatile("" : "+f"(d[31]) :: "memory");
  asm volatile("" : "+f"(d[32]) :: "memory");
  asm volatile("" : "+f"(d[33]) :: "memory");
  asm volatile("" : "+f"(d[34]) :: "memory");
  asm volatile("" : "+f"(d[35]) :: "memory");
  asm volatile("" : "+f"(d[36]) :: "memory");
  asm volatile("" : "+f"(d[37]) :: "memory");
  asm volatile("" : "+f"(d[38]) :: "memory");
  asm volatile("" : "+f"(d[39]) :: "memory");
  asm volatile("" : "+f"(d[40]) :: "memory");
  asm volatile("" : "+f"(d[41]) :: "memory");
  asm volatile("" : "+f"(d[42]) :: "memory");
  asm volatile("" : "+f"(d[43]) :: "memory");
  asm volatile("" : "+f"(d[44]) :: "memory");
  asm volatile("" : "+f"(d[45]) :: "memory");
  asm volatile("" : "+f"(d[46]) :: "memory");
  asm volatile("" : "+f"(d[47]) :: "memory");
  asm volatile("" : "+f"(d[48]) :: "memory");
  asm volatile("" : "+f"(d[49]) :: "memory");
  asm volatile("" : "+f"(d[50]) :: "memory");
  asm volatile("" : "+f"(d[51]) :: "memory");
  asm volatile("" : "+f"(d[52]) :: "memory");
  asm volatile("" : "+f"(d[53]) :: "memory");
  asm volatile("" : "+f"(d[54]) :: "memory");
  asm volatile("" : "+f"(d[55]) :: "memory");
  asm volatile("" : "+f"(d[56]) :: "memory");
  asm volatile("" : "+f"(d[57]) :: "memory");
  asm volatile("" : "+f"(d[58]) :: "memory");
  asm volatile("" : "+f"(d[59]) :: "memory");
  asm volatile("" : "+f"(d[60]) :: "memory");
  asm volatile("" : "+f"(d[61]) :: "memory");
  asm volatile("" : "+f"(d[62]) :: "memory");
  asm volatile("" : "+f"(d[63]) :: "memory");
}
__device__ __forceinline__ void fence_regs32(float* d) {
  asm volatile("" : "+f"(d[0]) :: "memory");
  asm volatile("" : "+f"(d[1]) :: "memory");
  asm volatile("" : "+f"(d[2]) :: "memory");
  asm volatile("" : "+f"(d[3]) :: "memory");
  asm volatile("" : "+f"(d[4]) :: "memory");
  asm volatile("" : "+f"(d[5]) :: "memory");
  asm volatile("" : "+f"(d[6]) :: "memory");
  asm volatile("" : "+f"(d[7]) :: "memory");
  asm volatile("" : "+f"(d[8]) :: "memory");
  asm volatile("" : "+f"(d[9]) :: "memory");
  asm volatile("" : "+f"(d[10]) :: "memory");
  asm volatile("" : "+f"(d[11]) :: "memory");
  asm volatile("" : "+f"(d[12]) :: "memory");
  asm volatile("" : "+f"(d[13]) :: "memory");
  asm volatile("" : "+f"(d[14]) :: "memory");
  asm volatile("" : "+f"(d[15]) :: "memory");
  asm volatile("" : "+f"(d[16]) :: "memory");
  asm volatile("" : "+f"(d[17]) :: "memory");
  asm volatile("" : "+f"(d[18]) :: "memory");
  asm volatile("" : "+f"(d[19]) :: "memory");
  asm volatile("" : "+f"(d[20]) :: "memory");
  asm volatile("" : "+f"(d[21]) :: "memory");
  asm volatile("" : "+f"(d[22]) :: "memory");
  asm volatile("" : "+f"(d[23]) :: "memory");
  asm volatile("" : "+f"(d[24]) :: "memory");
  asm volatile("" : "+f"(d[25]) :: "memory");
  asm volatile("" : "+f"(d[26]) :: "memory");
  asm volatile("" : "+f"(d[27]) :: "memory");
  asm volatile("" : "+f"(d[28]) :: "memory");
  asm volatile("" : "+f"(d[29]) :: "memory");
  asm volatile("" : "+f"(d[30]) :: "memory");
  asm volatile("" : "+f"(d[31]) :: "memory");
}
__device__ __forceinline__ void fence_uregs16(uint32_t* a) {
  asm volatile("" : "+r"(a[0]) :: "memory");
  asm volatile("" : "+r"(a[1]) :: "memory");
  asm volatile("" : "+r"(a[2]) :: "memory");
  asm volatile("" : "+r"(a[3]) :: "memory");
  asm volatile("" : "+r"(a[4]) :: "memory");
  asm volatile("" : "+r"(a[5]) :: "memory");
  asm volatile("" : "+r"(a[6]) :: "memory");
  asm volatile("" : "+r"(a[7]) :: "memory");
  asm volatile("" : "+r"(a[8]) :: "memory");
  asm volatile("" : "+r"(a[9]) :: "memory");
  asm volatile("" : "+r"(a[10]) :: "memory");
  asm volatile("" : "+r"(a[11]) :: "memory");
  asm volatile("" : "+r"(a[12]) :: "memory");
  asm volatile("" : "+r"(a[13]) :: "memory");
  asm volatile("" : "+r"(a[14]) :: "memory");
  asm volatile("" : "+r"(a[15]) :: "memory");
}
__device__ __forceinline__ void fence_uregs32(uint32_t* a) {
  asm volatile("" : "+r"(a[0]) :: "memory");
  asm volatile("" : "+r"(a[1]) :: "memory");
  asm volatile("" : "+r"(a[2]) :: "memory");
  asm volatile("" : "+r"(a[3]) :: "memory");
  asm volatile("" : "+r"(a[4]) :: "memory");
  asm volatile("" : "+r"(a[5]) :: "memory");
  asm volatile("" : "+r"(a[6]) :: "memory");
  asm volatile("" : "+r"(a[7]) :: "memory");
  asm volatile("" : "+r"(a[8]) :: "memory");
  asm volatile("" : "+r"(a[9]) :: "memory");
  asm volatile("" : "+r"(a[10]) :: "memory");
  asm volatile("" : "+r"(a[11]) :: "memory");
  asm volatile("" : "+r"(a[12]) :: "memory");
  asm volatile("" : "+r"(a[13]) :: "memory");
  asm volatile("" : "+r"(a[14]) :: "memory");
  asm volatile("" : "+r"(a[15]) :: "memory");
  asm volatile("" : "+r"(a[16]) :: "memory");
  asm volatile("" : "+r"(a[17]) :: "memory");
  asm volatile("" : "+r"(a[18]) :: "memory");
  asm volatile("" : "+r"(a[19]) :: "memory");
  asm volatile("" : "+r"(a[20]) :: "memory");
  asm volatile("" : "+r"(a[21]) :: "memory");
  asm volatile("" : "+r"(a[22]) :: "memory");
  asm volatile("" : "+r"(a[23]) :: "memory");
  asm volatile("" : "+r"(a[24]) :: "memory");
  asm volatile("" : "+r"(a[25]) :: "memory");
  asm volatile("" : "+r"(a[26]) :: "memory");
  asm volatile("" : "+r"(a[27]) :: "memory");
  asm volatile("" : "+r"(a[28]) :: "memory");
  asm volatile("" : "+r"(a[29]) :: "memory");
  asm volatile("" : "+r"(a[30]) :: "memory");
  asm volatile("" : "+r"(a[31]) :: "memory");
}
"""
_s1at_KERNEL = r"""
#define BN 128
#define HP (HKV / 2)
#define ROWB (HKV * 64)
#define R (8 * L)
#define QKV_STRIDE ((2 * HQ + 2 * HKV) * 64)
#define RAW_BYTES 32768
#define VT_BYTES 16384
#define OFF_RAW 0
#define OFF_VT (OFF_RAW + STAGES * RAW_BYTES)
#if L == 8
#define OFF_Q (OFF_VT + NVT * VT_BYTES)
#else
#define OFF_Q OFF_VT
#endif
#define Q_BYTES 17408
#if L == 8 && VBULK
#define STG_BYTES 33792   // per head: O [64][64] f32 (16 KB) + l [64] f32, 16896 B each
#else
#define STG_BYTES 0
#endif
#define OFF_STG (OFF_Q + Q_BYTES)
#define OFF_NEW (OFF_STG + STG_BYTES)
#define OFF_BAR (OFF_NEW + 2048)
#define OFF_FIN (OFF_BAR + 512)
#define OFF_SCHED (OFF_FIN + 256)
#define MAX_SEG 1024
#define SMEM_TOTAL (OFF_SCHED + 16 + 4 * (MAX_SEG + 1))
#define FULLMASK 0xffffffffu
#ifndef BSORT
#define BSORT 0
#endif
#ifndef D1F
#define D1F 0                    // decode-1 full: R11 page rows at entry from seq_guess (verified), rows in registers
#endif
#ifndef KCOPY
#define KCOPY 0                  // >1: K accumulator copies (CTA c adds into copy c % K), the finisher sums them
#endif
#ifndef FENCEK
#define FENCEK 0                 // ticket fences: bit0 fence.acq_rel.gpu instead of __threadfence, bit1 drop the post-ticket fence
#endif
#ifndef NTFOLD
#define NTFOLD 0                 // nseg == 1: CTA 0 counts its new-token unit in its last piece's ticket (no early ticket)
#endif
#ifndef NTPAD
#define NTPAD 0                  // nseg == 1: CTA 0 (new token) gets ~NTPAD fewer tiles (virtual pad tiles at the front)
#endif
#ifndef ETK
#define ETK 0                    // nseg == 1: early ticket (T election atomic in flight with the reds; D = published units)
#endif
#ifndef TSPLIT
#define TSPLIT 0                 // D1F == 2, nseg == 1, exact guess, seq >= G: token-granular split (equal bytes per CTA)
#endif
#if TSPLIT && !NTFOLD
#error TSPLIT needs NTFOLD (the new-token unit is counted in CTA 0's piece ticket)
#endif
#ifndef PACE
#define PACE 0                   // D1F == 2 fast path: tile i is issued only after tile i - PACE has landed (0 = off)
#endif
#ifndef KVSPLIT
#define KVSPLIT 0                // L = 1: separate landing barrier for V (B_VLAND): consumers start QK when K has landed
#endif
#ifndef PWP
#define PWP 0                    // D1F == 2: per-warp landing barriers (K and V separately): consumer warp w waits only for
#endif                           // producer warp w's 32 rows (same rows); EMPTY stays shared
#if PWP && (D1F != 2 || STAGES > 3 || L != 1 || !KVSPLIT)
#error PWP needs D1F == 2, L == 1, STAGES <= 3
#endif
#ifndef RDEPTH
#define RDEPTH 0                 // L = 1 base path: page rows RDEPTH tiles ahead in a register ring (no queue moves)
#endif
#ifndef RDW
#define RDW 0                    // RDEPTH: force the wait on the next slot's row word at the end of each tile (base-like pacing)
#endif
#ifndef STEAL
#define STEAL 0                  // L = 1 base path: the last STT tiles of every CTA's static range form a pool of STC-tile
#endif                           // chunks; a CTA takes its own chunks unless stolen, then steals others' (global cursor)
#ifndef STT
#define STT 6
#endif
#ifndef STC
#define STC 2
#endif
#if STEAL && (PWP || D1F || DYN || BSORT || RDEPTH || L != 1)
#error STEAL is a base-path (L = 1) option
#endif
#ifndef GPIN
#define GPIN 0                   // L = 1: gather_pin = the base producer with its memory order pinned by volatile asm
#endif                           // (row LDG before the EMPTY wait, row wait after the tile's arrive), issue-time masking
#ifndef TLBP
#define TLBP 0                   // L = 1 base path: warm address translation at entry (a.nbands = KV pool size in 2 MB pages):
#endif                           // bit0 page table, bit1 K/V pools (one L2 prefetch per 2 MB page, spread over the CTAs)
#ifndef D1NT
#define D1NT 8                   // max tiles per CTA on the D1F fast path
#endif
#ifndef DYN
#define DYN 0
#endif
#ifndef DYNSKEL
#define DYNSKEL 0
#endif
#ifndef XARR
#define XARR 0
#endif
#ifndef DYNSTAT
#define DYNSTAT 0
#endif
#ifndef DYNP
#define DYNP 0
#endif
#ifndef FEARLY
#define FEARLY 1
#endif
#ifndef NOATOM
#define NOATOM 0
#endif
#ifndef DYNBASEG
#define DYNBASEG 0
#endif
#ifndef PPH
#define PPH 0
#endif
#ifndef FDEPTH
#define FDEPTH 1
#endif
#ifndef FLATE
#define FLATE 0
#endif
#ifndef FHEAD
#define FHEAD 75                 // DYN: % of the fair share assigned statically
#endif
#ifndef CHA
#define CHA 4                    // DYN: pool chunk tiles (phase A)
#endif
#ifndef TAIL1
#define TAIL1 2                  // DYN: single-tile pool grabs per CTA (phase B)
#endif
#if L == 1 && BSORT == 2
// S1 band sort v4 (C39: random 128 B rows 3.33 TB/s, band-ordered 3.52): no extra warpgroup. After the schedule the
// (still idle) consumer warps load this CTA's page-table keys of tiles [NATT, n) into REGISTERS in one wave, count them
// per warp and band (smem atomics), scan, and scatter the low 16 bits into sorted16 (band = row >> 16 gives the rest);
// the producer gathers the first NATT tiles in natural order meanwhile, then sweeps the sorted list.
#ifndef NATT
#define NATT 1
#endif
#ifndef SORTCAP
#define SORTCAP 19456            // keys staged in ring stages NATT..3 (<= (4 - NATT) * 32 KB) and sorted16 (2 B each)
#endif
#define NBMAX 64
#define OFF_SORT ((SMEM_TOTAL + 15) & ~15)
#define OFF_SCNT (OFF_SORT + 2 * SORTCAP)      // u32 [256 threads][33]: private u16 band counter pairs
#define OFF_SMETA (OFF_SCNT + 4 * 256 * 33)   // int: [0] np, [4+4p..] (seg, a, e, pbase), [16 + b] tot, [160 + 65p + b] bt
#define SMETA_INTS (160 + 2 * 65)
#define NTHR 384
#define B_SORTED (2 * STAGES + 4 * NVT)
#define B_KEYS (2 * STAGES + 4 * NVT + 1)
#ifndef KWAIT
#define KWAIT 0                  // 1: producer holds its KV gathers until the staged keys landed
#endif
#if STAGES < 4 || 4 * (SORTCAP + 8) > (4 - NATT) * RAW_BYTES
#error "BSORT 2: the staged keys must fit in ring stages NATT..3"
#endif
#elif L == 1 && BSORT
// S1 band sort (C39: random 128 B rows 3.33 TB/s, band-ordered 3.52): a 4th warpgroup counting-sorts the page rows of
// this CTA's tiles [NATT, n) by band = row >> 16 (all CTAs then sweep the pool in lockstep); the producer gathers the
// first NATT tiles in natural order meanwhile, then reads rows from the sorted list.
#ifndef NATT
#define NATT 8
#endif
#ifndef SPREF
#define SPREF 1                  // L2 bulk prefetch of the CTA's page-table range at entry
#endif
#ifndef SDELAY
#define SDELAY 0                 // sorter passes start after the first natural tile landed
#endif
#ifndef SREG
#define SREG 56
#endif
#ifndef SORTCAP
#define SORTCAP 20480            // sorted entries (u16 low bits of the row; the band gives the high bits)
#endif
#define NBMAX 64                 // bands (pool rows < 64 * 65536); more -> natural order (host passes nbands = 0)
#define SCNT_STRIDE 66           // u16 counters [128 threads][66] (odd word stride: conflict-free column scans)
#define OFF_SORT ((SMEM_TOTAL + 15) & ~15)
#define OFF_SCNT (OFF_SORT + 2 * SORTCAP)
#define OFF_SMETA (OFF_SCNT + 2 * 128 * SCNT_STRIDE)  // int: [0] np, [4+4p..] (seg, a, e, pbase), [16..] tot[64], [80 + 65p ..] bt[p][65]
#define SMETA_INTS (80 + 2 * 65)
#define NTHR 512
#define B_SORTED (2 * STAGES + 4 * NVT)
#else
#define NTHR 384
#endif
#if COLDNI
#define COLD __device__ __noinline__
#else
#define COLD DEVI
#endif

struct Args {
  const __nv_bfloat16* qkv; const int* seq_lens; const int* pt; const long long* loc;
  uint8_t* kc; uint8_t* vc; const float* ksc; const float* vsc; __nv_bfloat16* out;
  float* acc_o; float* acc_l; int* cnt;
  int pt_stride; int nseg; float qk_scale; float eps; int* dbg; int ncopy; float* part_o; float* part_l;
  int nbands; int seq_guess;
};
// verify PLAIN combine: slot (c + seg) per (CTA, segment) piece, slot G + nseg + seg for the new-token unit
DEVI float* part_o_of(const Args& a, int sl, int h) { return a.part_o + ((size_t)sl * 2 + h) * R * 64; }
DEVI float* part_l_of(const Args& a, int sl, int h) { return a.part_l + ((size_t)sl * 2 + h) * R; }

// accumulator copy of this CTA (spreads same-address atomics over ncopy copies)
#if KCOPY > 1
DEVI float* acc_o_of(const Args& a, int slot) { return a.acc_o + ((size_t)(blockIdx.x % KCOPY) * a.nseg * 2 + slot) * R * 64; }
DEVI float* acc_l_of(const Args& a, int slot) { return a.acc_l + ((size_t)(blockIdx.x % KCOPY) * a.nseg * 2 + slot) * R; }
#else
DEVI float* acc_o_of(const Args& a, int slot) { return a.acc_o + ((size_t)(blockIdx.x % a.ncopy) * a.nseg * 2 + slot) * R * 64; }
DEVI float* acc_l_of(const Args& a, int slot) { return a.acc_l + ((size_t)(blockIdx.x % a.ncopy) * a.nseg * 2 + slot) * R; }
#endif

#ifdef TIMELINE
DEVI uint64_t gtime() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define STAMP(a, h, k) do { if ((threadIdx.x & 127) == 0) ((unsigned long long*)(a).dbg)[(blockIdx.x * 3 + (h)) * 16 + (k)] = gtime(); } while (0)
#else
#define STAMP(a, h, k) do {} while (0)
#endif
#ifdef WATCHDOG
#define PROG(a, v) do { if ((a).dbg) { asm volatile("st.volatile.global.u32 [%0], %1;" :: "l"((a).dbg + blockIdx.x * 12 + (threadIdx.x >> 5)), "r"((int)(v)) : "memory"); } } while (0)
#else
#define PROG(a, v) do {} while (0)
#endif

DEVI int ceil_div(int a, int b) { return (a + b - 1) / b; }

// segment tiles: max(1, ceil(seq / BN))
DEVI int seg_tiles(const int* seq_lens, int seg) { return max(1, ceil_div(seq_lens[seg / HP], BN)); }

DEVI uint32_t bar_addr(uint8_t* smem, int idx) { return smem_u32(smem + OFF_BAR + 8 * idx); }
#define B_KFULL(s) (s)
#define B_EMPTY(s) (STAGES + (s))
#define B_VFULL(v) (2 * STAGES + (v))
#define B_VTEMPTY(v) (2 * STAGES + NVT + (v))
#define B_VTRDY(v, h) (2 * STAGES + 2 * NVT + 2 * (v) + (h))
#define B_VLAND(s) (2 * STAGES + 2 * NVT + (s))      // L = 1 KVSPLIT only (the VTRDY slots are unused at L = 1)
#define B_KL(s, w) (34 + 8 * (s) + (w))                // PWP: per-warp K / V landing (slots 34..57: OFF_BAR + 272..)
#define B_VL(s, w) (34 + 8 * (s) + 4 + (w))
#define B_DESC(k) (34 + (k))                           // STEAL: chunk descriptor ring (8), count 1
#define OFF_DESC (OFF_NEW + 128)                        // STEAL: [8][4] ints (seg, t0, n, -) in the unused new-token area
#define OFF_BCST (OFF_NEW + 256)                        // STEAL: producer-internal broadcast (x, n)

DEVI float warp_quad_max(float x) {
  x = fmaxf(x, __shfl_xor_sync(FULLMASK, x, 1));
  return fmaxf(x, __shfl_xor_sync(FULLMASK, x, 2));
}
DEVI float quad_sum(float x) {
  x += __shfl_xor_sync(FULLMASK, x, 1);
  return x + __shfl_xor_sync(FULLMASK, x, 2);
}

// page-table row of token tok (clamped to seq-1: unmasked dependent loads; the cp.async keeps the real mask)
DEVI int page_row(const int* pt_b, int tok, int seq) {
  int tc = min(tok, max(seq - 1, 0));
#if PAGE == 1
  return pt_b[tc];
#else
  return pt_b[tc / PAGE] * PAGE + (tc % PAGE);
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// tile iterator shared by all roles (deterministic from the schedule in smem)
// ----------------------------------------------------------------------------------------------------------------
struct TileIt {
  int seg, t, ntl, b, hp, seq;
  DEVI void load(const Args& a, const int* seg_start, int s, int t0) {
    seg = s; t = t0; ntl = seg_start[s + 1] - seg_start[s]; b = s / HP; hp = s % HP; seq = a.seq_lens[b];
  }
  DEVI void next(const Args& a, const int* seg_start) {
    if (++t == ntl) {
      if (seg + 1 < a.nseg) load(a, seg_start, seg + 1, 0);
      else { seg++; t = 0; }
    }
  }
};

// ----------------------------------------------------------------------------------------------------------------
// producer warpgroup
// ----------------------------------------------------------------------------------------------------------------
DEVI uint32_t lds32(uint32_t addr) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr)); return v; }
DEVI void sts32(uint32_t addr, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(addr), "r"(v) : "memory"); }

#if L == 8
// V raw [tok][128 B] -> V^T [64 d][128 pos] fp8 per head, pos = token-permuted (perm). NTW transposer warps; warp tw
// handles head h = tw % 2 (and, with 4 warps, dim half xh = tw / 2). Thread (t = lane & 3, xl = lane >> 2) builds
// items of 4 words = 4 tokens {tb, tb+1, tb+8, tb+9} x 4 dims; addresses = per-thread registers + constants
struct Tr {
  int P[4], S[4];
  uint32_t sel0, sel1;
  DEVI void init(int h, int lane) {
    const int t = lane & 3, xl = lane >> 2, rot = xl >> 1;
    const int C = (4 * h + (xl >> 2)) ^ (2 * t);
    const int lbase = 2 * t * 128 + 4 * (xl & 3);
#pragma unroll
    for (int K = 0; K < 4; K++) P[K] = lbase + ((C ^ K) << 4);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int dd = 4 * xl + ((k + rot) & 3);
      S[k] = h * 8192 + dd * 128 + 4 * t + ((dd & 7) << 4);
    }
    // first-level byte selectors with the store rotation folded in (slot k holds dim 4x + ((k + rot) & 3))
    const int k0 = rot & 3, k1 = (rot + 1) & 3, k2 = (rot + 2) & 3, k3 = (rot + 3) & 3;
    sel0 = k0 | ((4 + k0) << 4) | (k1 << 8) | ((4 + k1) << 12);
    sel1 = k2 | ((4 + k2) << 4) | (k3 << 8) | ((4 + k3) << 12);
  }
  template <int NTW>
  DEVI void run(uint8_t* smem, int sj, int vj, int tw) const {
    const uint32_t vraw = smem_u32(smem + OFF_RAW + sj * RAW_BYTES + 16384);
    const uint32_t vtb = smem_u32(smem + OFF_VT + vj * VT_BYTES);
    uint32_t PP[4], SS[4];
#pragma unroll
    for (int K = 0; K < 4; K++) PP[K] = vraw + P[K];
    // dim half xh is per-warp with 4 transposer warps: select once (no dynamic register-array index)
    const uint32_t PX0 = (NTW == 4 && (tw >> 1)) ? PP[2] : PP[0], PX1 = (NTW == 4 && (tw >> 1)) ? PP[3] : PP[1];
#pragma unroll
    for (int k = 0; k < 4; k++) SS[k] = vtb + S[k];
    constexpr int NIT = 32 / NTW;
#pragma unroll
    for (int it = 0; it < NIT; it++) {
      // item bits: xh | kb (2) | half
      const int item = NTW == 2 ? it : (it << 1);
      const int xh = NTW == 2 ? (item & 1) : (tw >> 1);
      const int kb = (item >> 1) & 3, half = item >> 3;
      uint32_t r[4];
#pragma unroll
      for (int i = 0; i < 4; i++)
        r[i] = lds32((NTW == 4 ? ((i & 1) ? PX1 : PX0) : PP[2 * xh + (i & 1)]) + (32 * kb + 16 * half + 8 * (i >> 1) + (i & 1)) * 128);
      const uint32_t x0 = prmt(r[0], r[1], sel0), x1 = prmt(r[0], r[1], sel1);
      const uint32_t y0 = prmt(r[2], r[3], sel0), y1 = prmt(r[2], r[3], sel1);
      const uint32_t q[4] = {prmt(x0, y0, 0x5410), prmt(x0, y0, 0x7632), prmt(x1, y1, 0x5410), prmt(x1, y1, 0x7632)};
      const uint32_t kc16 = (2 * kb + half) << 4;
#pragma unroll
      for (int k = 0; k < 4; k++) sts32((SS[k] ^ kc16) + 4096 * xh, q[k]);
    }
  }
};

DEVI void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
// consumer-side V transpose (FA3): warp w of head h's warpgroup turns tokens 32w..32w+31 of the raw V rows into
// V^T [64 d][128 pos] (token-permuted): ldmatrix.trans (b16 = 2 dims) -> prmt 0x6420 / 0x7531 -> stmatrix
DEVI void transpose_v_wg(uint32_t vraw, uint32_t vt, int h, int w, int lane) {
  const int m = lane >> 3, rr = lane & 7;
  const int tok = 32 * w + 8 * m + rr;
  const uint32_t lrow = vraw + tok * 128;
#pragma unroll
  for (int c = 0; c < 4; c++) {
    uint32_t r0, r1, r2, r3;
    ldsm_x4_t(lrow + (((4 * h + c) ^ (tok & 7)) << 4), r0, r1, r2, r3);
    const int d = 16 * c + 2 * rr + (m & 1);
    const int chunk = 2 * w + (m >> 1);
    stsm_x4(vt + d * 128 + ((chunk ^ (d & 7)) << 4), prmt(r0, r1, 0x6420), prmt(r0, r1, 0x7531), prmt(r2, r3, 0x6420),
            prmt(r2, r3, 0x7531));
  }
}

DEVI void tr_step(uint8_t* smem, const Tr& tr, int j, int w, int lane) {
  const int sj = j % STAGES, vj = j % NVT;
  mbar_wait(bar_addr(smem, B_KFULL(sj)), (j / STAGES) & 1);
  mbar_wait(bar_addr(smem, B_VTEMPTY(vj)), ((j / NVT) & 1) ^ 1);
#if DBGP != 1
#if TRLDSM
  // ldmatrix.trans / prmt / stmatrix (FA3): warp w turns tokens 32w..32w+31 of both heads
  {
    const uint32_t vraw = smem_u32(smem + OFF_RAW + sj * RAW_BYTES + 16384);
    const uint32_t vtb = smem_u32(smem + OFF_VT + vj * VT_BYTES);
    transpose_v_wg(vraw, vtb, 0, w, lane);
    transpose_v_wg(vraw, vtb + 8192, 1, w, lane);
  }
#else
  tr.run<4>(smem, sj, vj, w);
#endif
#endif
  fence_async_smem();
  __syncwarp();
  if (lane == 0) {
    mbar_arrive(bar_addr(smem, B_VFULL(vj)));
    mbar_arrive(bar_addr(smem, B_EMPTY(sj)));
  }
}

// transposer-only warps (GW = 2 layout)
DEVI void transposer(const Args& a, uint8_t* smem, int n, int tw, int lane) {
  Tr tr; tr.init(tw & 1, lane);
  for (int j = 0; j < n; j++) {
    const int sj = j % STAGES, vj = j % NVT;
    mbar_wait(bar_addr(smem, B_KFULL(sj)), (j / STAGES) & 1);
    mbar_wait(bar_addr(smem, B_VTEMPTY(vj)), ((j / NVT) & 1) ^ 1);
#if DBGP != 1
    tr.run<2>(smem, sj, vj, tw);
#endif
    fence_async_smem();
    __syncwarp();
    if (lane == 0) {
      mbar_arrive(bar_addr(smem, B_VFULL(vj)));
      mbar_arrive(bar_addr(smem, B_EMPTY(sj)));
    }
  }
}
#endif

// gather warps (GW of them) cover the tile's BN tokens: TPW tokens per warp, RPL page rows per lane
#ifndef GW
#if L == 8
#define GW 2
#else
#define GW 4
#endif
#endif
#define TPW (BN / GW)
#define NTRW (GW == 4 ? 4 : 2)   // transposing warps (verify)
#define RPL (TPW / 32)

DEVI void gather(const Args& a, uint8_t* smem, const int* seg_start, int seg0, int t0, int n, int w, int lane, int i0 = 0) {
#if PPH
  unsigned long long pph_wait = 0; const unsigned long long pph_t0 = clock64();
#endif
  TileIt it; it.load(a, seg_start, seg0, t0);
#if L == 8 && GW == 4
  Tr tr; tr.init(w & 1, lane);
#endif
  int rv[RPL];  // page-table row of this lane's tokens; sign bit = masked (tok >= seq), loaded one tile ahead
#define FETCH()                                                                         \
  {                                                                                     \
    const int* ptb = a.pt + (size_t)it.b * a.pt_stride;                                 \
    _Pragma("unroll") for (int q = 0; q < RPL; q++) {                                   \
      const int tok = it.t * BN + TPW * w + 32 * q + lane;                              \
      const int row = page_row(ptb, tok, it.seq);                                       \
      rv[q] = tok < it.seq ? row : (row | (int)0x80000000);                             \
    }                                                                                   \
  }
#if L == 1 && FDEPTH > 1
  // page rows FDEPTH tiles ahead (the one-tile-ahead fetch exposes a page-table round trip per tile under load)
  int rq[FDEPTH], hq[FDEPTH];
#pragma unroll
  for (int k = 0; k < FDEPTH; k++) {
    rq[k] = (int)0x80000000; hq[k] = 0;
    if (k < n) { FETCH(); rq[k] = rv[0]; hq[k] = it.hp; it.next(a, seg_start); }
  }
  const int c = lane & 7;
  for (int i = 0; i < n; i++) {
    const int s = i % STAGES;
#define cur rq
    const int cur_hp = hq[0];
#else
  FETCH();
  int hp = it.hp;
  const int c = lane & 7;
  for (int i = 0; i < n; i++) {
    const int s = (i0 + i) % STAGES;
    int cur[RPL];
#pragma unroll
    for (int q = 0; q < RPL; q++) cur[q] = rv[q];
    const int cur_hp = hp;
#if XARR == 2
    const int cur_seg = it.seg, cur_t = it.t, cur_ntl = it.ntl;
#endif
    it.next(a, seg_start);
#if !FLATE
    if (i + 1 < n) { FETCH(); hp = it.hp; }
#endif
#endif
    PROG(a, 1000 + i * 10);
#if PPH
    const unsigned long long ph0 = clock64();
#endif
    mbar_wait(bar_addr(smem, B_EMPTY(s)), (((i0 + i) / STAGES) & 1) ^ 1);
#if PPH
    pph_wait += clock64() - ph0;
#endif
    PROG(a, 1001 + i * 10);
    const uint32_t kdst = smem_u32(smem + OFF_RAW + s * RAW_BYTES);
#pragma unroll
    for (int q = 0; q < RPL; q++) {
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int tw = 4 * j + (lane >> 3);
        const int rr = __shfl_sync(FULLMASK, cur[q], tw);
        const int r = TPW * w + 32 * q + tw;
        const size_t src = (size_t)(rr & 0x7fffffff) * ROWB + cur_hp * 128 + c * 16;
        const uint32_t off = r * 128 + ((c ^ (r & 7)) << 4);
        const int sz = rr >= 0 ? 16 : 0;
        cp_async16(kdst + off, a.kc + src, sz);
        cp_async16(kdst + 16384 + off, a.vc + src, sz);
      }
    }
    cp_async_arrive_noinc(bar_addr(smem, B_KFULL(s)));
#if L == 1 && KVSPLIT
    cp_async_arrive_noinc(bar_addr(smem, B_VLAND(s)));
#endif
#if PWP
    cp_async_arrive_noinc(bar_addr(smem, B_KL(s, w)));
    cp_async_arrive_noinc(bar_addr(smem, B_VL(s, w)));
#endif
#if FLATE && !(L == 1 && FDEPTH > 1)
    if (i + 1 < n) { FETCH(); hp = it.hp; }
#endif
#if L == 1 && FDEPTH > 1
#undef cur
#pragma unroll
    for (int k = 0; k + 1 < FDEPTH; k++) { rq[k] = rq[k + 1]; hq[k] = hq[k + 1]; }
    if (i + FDEPTH < n) { FETCH(); rq[FDEPTH - 1] = rv[0]; hq[FDEPTH - 1] = it.hp; it.next(a, seg_start); }
#endif
#if XARR == 1
    if (w == 0 && lane == 0) { *(volatile int*)(smem + OFF_FIN + 8 * s) = it.seg; mbar_arrive(bar_addr(smem, B_KFULL(s))); }
#elif XARR == 2
    if (w == 0 && lane == 0) {
      const bool ps_ = (i == 0) || (cur_t == 0), pe_ = (i == n - 1) || (cur_t == cur_ntl - 1);
      *(volatile int*)(smem + OFF_FIN + 8 * s) = cur_seg;
      *(volatile int*)(smem + OFF_FIN + 8 * s + 4) = cur_t | (ps_ ? (1 << 24) : 0) | (pe_ ? (1 << 25) : 0);
      mbar_arrive(bar_addr(smem, B_KFULL(s)));
    }
#endif
    if (i == 0) STAMP(a, 0, 14);
#if L == 8 && GW == 4 && !VTCONS
    if (i >= LAG) tr_step(smem, tr, i - LAG, w, lane);
#endif
  }
#if XARR == 2
  {
    const int s = n % STAGES;
    mbar_wait(bar_addr(smem, B_EMPTY(s)), ((n / STAGES) & 1) ^ 1);
    if (w == 0 && lane == 0) { *(volatile int*)(smem + OFF_FIN + 8 * s) = 0; *(volatile int*)(smem + OFF_FIN + 8 * s + 4) = (1 << 26); }
    __syncwarp();
    mbar_arrive(bar_addr(smem, B_KFULL(s)));
    if (w == 0 && lane == 0) mbar_arrive(bar_addr(smem, B_KFULL(s)));
  }
#endif
#if L == 1
  STAMP(a, 0, 1);
#endif
#if PPH
  if (w == 0 && lane == 0 && a.dbg) { ((unsigned long long*)a.dbg)[blockIdx.x * 4] = pph_wait; ((unsigned long long*)a.dbg)[blockIdx.x * 4 + 1] = clock64() - pph_t0; ((unsigned long long*)a.dbg)[blockIdx.x * 4 + 2] = n; }
#endif
#if L == 8 && GW == 4 && !VTCONS
  for (int j = max(n - LAG, 0); j < n; j++) tr_step(smem, tr, j, w, lane);
#endif
#undef FETCH
}


#if L == 1 && GPIN
// The base producer's speed depends on WHERE its next-tile page-row wait lands: the base SASS waits after the tile's
// cp.async arrive; any code change that lets ptxas hoist the row-dependent mask / copy above the cp.async issue makes
// every tile wait one row round trip before issuing (+13-17%: FLATE, FDEPTH, DYN, STEAL all hit this). Here the row
// load and the copy are volatile asm (fixed order around the volatile try_wait / cp.async / arrive), and the mask and
// page arithmetic are computed at issue time from load-independent registers.
static_assert(RPL == 1, "GPIN needs one 32-row chunk per producer warp");
DEVI int ldg_pin(const int* p) { int v; asm volatile("ld.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DEVI void gather_pin(const Args& a, uint8_t* smem, const int* seg_start, int seg0, int t0, int n, int w, int lane, int i0,
                       int ext_lo = -1, int ext_hi = -1) {
  // STEAL == 2 head call (ext_lo >= 0): this CTA's tail is [ext_hi - STT, ext_hi) (clamped at ext_lo); thread 0 claims
  // its still-free tail chunks 3 tiles before the head ends, and the leading run of owned chunks is appended to this
  // loop (no prologue gap); the remaining owned chunks are left in OFF_BCST[3] (bitmask) for the caller
  int claim_old = 0;
  const int claim_i = n - 4;
  TileIt it; it.load(a, seg_start, seg0, t0);
  const int c = lane & 7;
  int rv, tbv, sqv, hpv;          // next tile: raw page word (pending load), token base, seq, kv-head pair
#define GP_FETCH()                                                                       \
  {                                                                                     \
    const int tok_ = it.t * BN + TPW * w + lane;                                        \
    const int tc_ = min(tok_, max(it.seq - 1, 0));                                      \
    rv = ldg_pin(a.pt + (size_t)it.b * a.pt_stride + (PAGE == 1 ? tc_ : tc_ / PAGE));   \
    tbv = it.t * BN + TPW * w; sqv = it.seq; hpv = it.hp;                               \
  }
  GP_FETCH();
  int cur, tbc = tbv, sqc = sqv, hpc = hpv;
  asm volatile("mov.b32 %0, %1;" : "=r"(cur) : "r"(rv));
  for (int i = 0; i < n; i++) {
    const int s = (i0 + i) % STAGES;
    it.next(a, seg_start);
    if (i + 1 < n) GP_FETCH();
    mbar_wait(bar_addr(smem, B_EMPTY(s)), (((i0 + i) / STAGES) & 1) ^ 1);
    const uint32_t kdst = smem_u32(smem + OFF_RAW + s * RAW_BYTES);
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int tw = 4 * j + (lane >> 3);
      const int raw = __shfl_sync(FULLMASK, cur, tw);
      const int tok = tbc + tw;
      int row = raw;
      if (PAGE != 1) { const int tc = min(tok, max(sqc - 1, 0)); row = raw * PAGE + tc % PAGE; }
      const int r = TPW * w + tw;
      const size_t src = (size_t)row * ROWB + hpc * 128 + c * 16;
      const uint32_t off = r * 128 + ((c ^ (r & 7)) << 4);
      const int sz = tok < sqc ? 16 : 0;
      cp_async16(kdst + off, a.kc + src, sz);
      cp_async16(kdst + 16384 + off, a.vc + src, sz);
    }
    cp_async_arrive_noinc(bar_addr(smem, B_KFULL(s)));
    if (i == 0 && i0 == 0) STAMP(a, 0, 14);
#if STEAL == 2
    if (ext_lo >= 0) {
      constexpr int NCH = STT / STC, FULLM = (1 << NCH) - 1;
      if (i == max(claim_i, 0) && threadIdx.x == 0)
        asm volatile("atom.global.or.b32 %0, [%1], %2;" : "=r"(claim_old) : "l"(a.cnt + 2048 + blockIdx.x), "r"(FULLM) : "memory");
      if (i == n - 2 || (n < 2 && i == n - 1)) {   // decide the appended run before the top of the last head iteration
        volatile int* bc = (volatile int*)(smem + OFF_BCST);
        if (threadIdx.x == 0) {
          int own = ~claim_old & FULLM, run = 0;
          while (run < NCH && ((own >> run) & 1)) run++;
          const int ce = max(ext_lo, ext_hi - STT + run * STC), cs = max(ext_lo, ext_hi - STT);
          bc[3] = own & ~((1 << run) - 1);
          bc[4] = ce - cs;
          // descriptor 0: the appended run continues the head's piece (cont = 1)
          volatile int* d = (volatile int*)(smem + OFF_DESC);
          // it = the head's LAST tile here; the run starts at the tile after it
          int ns = it.seg, nt = it.t + 1;
          if (nt >= it.ntl) { ns = it.seg + 1; nt = 0; }
          d[0] = ns; d[1] = nt; d[2] = ce - cs; d[3] = 1;
        }
        named_sync(3, 128);
        const int extn = bc[4];
        if (threadIdx.x == 0 && extn > 0) mbar_arrive(bar_addr(smem, B_DESC(0)));
        n += extn;
        ext_lo = -1;
      }
    }
#endif
    asm volatile("mov.b32 %0, %1;" : "=r"(cur) : "r"(rv));   // the next tile's row wait lands HERE
    tbc = tbv; sqc = sqv; hpc = hpv;
  }
#undef GP_FETCH
  STAMP(a, 0, 1);
}
#endif

#if L == 1 && RDEPTH > 0
// S1 decode-full producer with page rows RDEPTH tiles ahead. The base gather() loads tile i+1's rows at the top of
// iteration i and MOVes them into the issue register at the end of the iteration: the producer stalls there for the
// rest of the row round trip (~1 tile period under load). Here the ring has RDEPTH + 1 statically named slots (the
// loop is unrolled by RDEPTH + 1), the raw page word is consumed only by the shuffle RDEPTH tiles later, and the mask /
// page arithmetic is done at issue time from load-independent registers (token base, seq, kv-head pair).
static_assert(RPL == 1, "RDEPTH needs one 32-row chunk per producer warp");
DEVI void gather_rd(const Args& a, uint8_t* smem, const int* seg_start, int seg0, int t0, int n, int w, int lane) {
  constexpr int D = RDEPTH, U = RDEPTH + 1;
  TileIt itf; itf.load(a, seg_start, seg0, t0);   // fetch side: runs D tiles ahead of the issue side
  int rw[U], tb[U], sq[U], hpv[U];
  const int c = lane & 7;
#define RD_FETCH(slot)                                                                   \
  {                                                                                     \
    const int* ptb_ = a.pt + (size_t)itf.b * a.pt_stride;                               \
    const int tok_ = itf.t * BN + TPW * w + lane;                                       \
    const int tc_ = min(tok_, max(itf.seq - 1, 0));                                     \
    rw[slot] = ptb_[PAGE == 1 ? tc_ : tc_ / PAGE];                                      \
    tb[slot] = itf.t * BN + TPW * w; sq[slot] = itf.seq; hpv[slot] = itf.hp;           \
    itf.next(a, seg_start);                                                             \
  }
#pragma unroll
  for (int k = 0; k < D; k++)
    if (k < n) RD_FETCH(k);
  for (int base = 0; base < n; base += U) {
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int i = base + u;
      if (i < n) {
        if (i + D < n) RD_FETCH((u + D) % U);
        const int s = i % STAGES;
#if PACE
        if (i >= PACE) mbar_wait(bar_addr(smem, B_KFULL((i - PACE) % STAGES)), ((i - PACE) / STAGES) & 1);
#endif
        mbar_wait(bar_addr(smem, B_EMPTY(s)), ((i / STAGES) & 1) ^ 1);
        const uint32_t kdst = smem_u32(smem + OFF_RAW + s * RAW_BYTES);
        size_t srcj[8];
        int szj[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const int tw = 4 * j + (lane >> 3);
          const int raw = __shfl_sync(FULLMASK, rw[u], tw);
          const int tok = tb[u] + tw;
          int row = raw;
          if (PAGE != 1) { const int tc = min(tok, max(sq[u] - 1, 0)); row = raw * PAGE + tc % PAGE; }
          srcj[j] = (size_t)row * ROWB + hpv[u] * 128 + c * 16;
          szj[j] = tok < sq[u] ? 16 : 0;
        }
#if KVSPLIT
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const int r = TPW * w + 4 * j + (lane >> 3);
          cp_async16(kdst + r * 128 + ((c ^ (r & 7)) << 4), a.kc + srcj[j], szj[j]);
        }
        cp_async_arrive_noinc(bar_addr(smem, B_KFULL(s)));
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const int r = TPW * w + 4 * j + (lane >> 3);
          cp_async16(kdst + 16384 + r * 128 + ((c ^ (r & 7)) << 4), a.vc + srcj[j], szj[j]);
        }
        cp_async_arrive_noinc(bar_addr(smem, B_VLAND(s)));
#else
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const int r = TPW * w + 4 * j + (lane >> 3);
          const uint32_t off = r * 128 + ((c ^ (r & 7)) << 4);
          cp_async16(kdst + off, a.kc + srcj[j], szj[j]);
          cp_async16(kdst + 16384 + off, a.vc + srcj[j], szj[j]);
        }
        cp_async_arrive_noinc(bar_addr(smem, B_KFULL(s)));
#endif
        if (i == 0) STAMP(a, 0, 14);
#if RDW
        asm volatile("mov.b32 %0, %0;" : "+r"(rw[(u + 1) % U]));
#endif
      }
    }
  }
#undef RD_FETCH
  STAMP(a, 0, 1);
}
#endif

#if L == 1 && BSORT
DEVI void lds_u16(uint32_t addr, uint32_t& v) { uint16_t x; asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(x) : "r"(addr)); v = x; }
DEVI void sts_u16(uint32_t addr, uint32_t v) { asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(addr), "h"((uint16_t)v) : "memory"); }
// thread-private band counters: u16 pairs in u32 words; the low/high half is selected by the band parity (no carry:
// every count / offset stays < 65536). Smem atomics pipeline (no ld -> st round trip per key).
DEVI void cnt_inc(uint32_t mycnt, int band) {
  asm volatile("red.shared.add.u32 [%0], %1;\n" :: "r"(mycnt + 4 * (band >> 1)), "r"(1u << (16 * (band & 1))) : "memory");
}
DEVI uint32_t cnt_fetch_inc(uint32_t mycnt, int band) {
  uint32_t old;
  asm volatile("atom.shared.add.u32 %0, [%1], %2;\n" : "=r"(old) : "r"(mycnt + 4 * (band >> 1)), "r"(1u << (16 * (band & 1))) : "memory");
  return (old >> (16 * (band & 1))) & 0xffffu;
}

#if BSORT == 1
// sorter warpgroup (128 threads): L2 bulk prefetch of this CTA's page-table range at entry, then per sorted piece p
// (<= 2): thread-private band histograms over a lane-strided set of key quads (uint4 loads, 8-deep batches), column
// scans -> counting sort of the piece's rows by band into sorted16[pbase_p + ...] (order inside a band: arbitrary)
DEVI void bulk_prefetch_l2(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(p), "r"(bytes) : "memory");
}
DEVI void sorter(const Args& a, uint8_t* smem, const int* seg_start, int seg0, int t0, int n, int tid) {
  int* meta = (int*)(smem + OFF_SMETA);
  const uint32_t cnt0 = smem_u32(smem + OFF_SCNT);
  const uint32_t srt0 = smem_u32(smem + OFF_SORT);
  const int nb = a.nbands;
  const int w = tid >> 5, lane = tid & 31;
  int np = 0, cap = SORTCAP;
  int ps0 = 0, pa0 = 0, pe0 = 0, pb0 = 0, ps1 = 0, pa1 = 0, pe1 = 0, pb1 = 0;
  {
    int seg = seg0, t = t0, i = 0;
    while (i < n && seg < a.nseg) {
      const int ntl = seg_start[seg + 1] - seg_start[seg];
      const int npiece = min(ntl - t, n - i);
      const int seq = a.seq_lens[seg / HP];
      // L2 prefetch of the piece's page-table entries (natural tiles included: the producer's FETCH hits L2 too)
      if (tid == 0 && SPREF) {
        const int lo_t = t * BN, hi_t = min((t + npiece) * BN, seq);
        if (hi_t > lo_t) {
          const int* base = a.pt + (size_t)(seg / HP) * a.pt_stride + lo_t;
          const unsigned long long s0 = (unsigned long long)base & ~15ull;
          const unsigned long long s1 = ((unsigned long long)(base + (hi_t - lo_t)) + 15ull) & ~15ull;
          for (unsigned long long x = s0; x < s1; x += 65536ull)
            bulk_prefetch_l2((const void*)x, (uint32_t)min(65536ull, s1 - x));
        }
      }
      if (nb > 0 && nb <= NBMAX && np < 2) {
        const int tf = t + max(0, NATT - i);
        if (tf < t + npiece) {
          const int a0 = tf * BN, e0 = min(min((t + npiece) * BN, seq), a0 + cap);
          if (e0 > a0) {
            if (np == 0) { ps0 = seg; pa0 = a0; pe0 = e0; pb0 = SORTCAP - cap; }
            else { ps1 = seg; pa1 = a0; pe1 = e0; pb1 = SORTCAP - cap; }
            cap -= e0 - a0; np++;
          }
        }
      }
      i += npiece; seg++; t = 0;
    }
  }
#if SDELAY
  // start the passes once the first natural tile landed (its KV gathers then have the DRAM queues first)
  mbar_wait(bar_addr(smem, B_KFULL(0)), 0);
#endif
  for (int p = 0; p < np; p++) {
    const int pseg_ = p ? ps1 : ps0, pa_ = p ? pa1 : pa0, pe_ = p ? pe1 : pe0, pb_ = p ? pb1 : pb0;
    const int K = pe_ - pa_;
    const long long gb = (long long)(pseg_ / HP) * a.pt_stride;   // page-table int index of the segment's token 0
    const int4* pt4 = (const int4*)a.pt;                              // 16 B quads of the whole table (aligned)
    const long long q0 = (gb + pa_) >> 2, q1 = (gb + pe_ + 3) >> 2;   // quads covering keys [pa_, pe_)
    const uint32_t mycnt = cnt0 + tid * SCNT_STRIDE * 2;
    for (int k = 0; k < nb; k += 2) asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(mycnt + 2 * k), "r"(0u) : "memory");
    // pass 1: histogram
    for (long long qb = q0 + tid; qb < q1; qb += 8 * 128) {
      int4 v[8];
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const long long qq = qb + 128 * j;
        v[j] = qq < q1 ? __ldcg(pt4 + qq) : make_int4(-1, -1, -1, -1);
      }
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int base = (int)(4 * (qb + 128 * j) - gb);
        const int rr[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
        for (int e = 0; e < 4; e++)
          if (base + e >= pa_ && base + e < pe_) cnt_inc(mycnt, rr[e] >> 16);
      }
    }
    named_sync(5, 128);
    // pass 2: exclusive scan over threads per band (warp w: bands w, w+4, ...), band totals
    for (int b = w; b < nb; b += 4) {
      uint32_t v[4], sum = 0;
#pragma unroll
      for (int j = 0; j < 4; j++) { lds_u16(cnt0 + ((4 * lane + j) * SCNT_STRIDE + b) * 2, v[j]); sum += v[j]; }
      uint32_t inc = sum;
#pragma unroll
      for (int m = 1; m < 32; m <<= 1) { const uint32_t u = __shfl_up_sync(FULLMASK, inc, m); if (lane >= m) inc += u; }
      uint32_t ex = inc - sum;
#pragma unroll
      for (int j = 0; j < 4; j++) { sts_u16(cnt0 + ((4 * lane + j) * SCNT_STRIDE + b) * 2, ex); ex += v[j]; }
      if (lane == 31) meta[16 + b] = (int)inc;
    }
    named_sync(5, 128);
    if (w == 0) {
      const int b0 = 2 * lane;
      const int x0 = b0 < nb ? meta[16 + b0] : 0, x1 = b0 + 1 < nb ? meta[16 + b0 + 1] : 0;
      int inc = x0 + x1;
#pragma unroll
      for (int m = 1; m < 32; m <<= 1) { const int u = __shfl_up_sync(FULLMASK, inc, m); if (lane >= m) inc += u; }
      const int ex = inc - x0 - x1;
      int* bt = meta + 80 + 65 * p;
      if (b0 < nb) bt[b0] = ex;
      if (b0 + 1 < nb) bt[b0 + 1] = ex + x0;
      if (lane == 0) bt[nb] = K;
    }
    named_sync(5, 128);
    // pass 3: scatter (L2-resident re-read, same key -> thread assignment as pass 1)
    const int* bt = meta + 80 + 65 * p;
    const uint32_t sbase = srt0 + 2 * pb_;
    for (long long qb = q0 + tid; qb < q1; qb += 8 * 128) {
      int4 v[8];
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const long long qq = qb + 128 * j;
        v[j] = qq < q1 ? __ldcg(pt4 + qq) : make_int4(-1, -1, -1, -1);
      }
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int base = (int)(4 * (qb + 128 * j) - gb);
        const int rr[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
        for (int e = 0; e < 4; e++) {
          if (base + e >= pa_ && base + e < pe_) {
            const int band = rr[e] >> 16;
            const uint32_t c = cnt_fetch_inc(mycnt, band);
            sts_u16(sbase + 2 * (bt[band] + (int)c), (uint32_t)rr[e] & 0xffffu);
          }
        }
      }
    }
    named_sync(5, 128);
  }
  if (tid == 0) {
    meta[0] = np;
    meta[4] = ps0; meta[5] = pa0; meta[6] = pe0; meta[7] = pb0;
    meta[8] = ps1; meta[9] = pa1; meta[10] = pe1; meta[11] = pb1;
  }
  named_sync(5, 128);
  STAMP(a, 0, 2);
  mbar_arrive(bar_addr(smem, B_SORTED));   // all 128 threads (count 128): every thread's smem writes precede
}

#endif  // BSORT == 1
#endif
#if L == 1 && BSORT == 2
// band sort (both consumer warpgroups, ct = 0..255), run once after the schedule. The page rows of CTA tiles
// [NATT, n) (<= 2 pieces, <= SORTCAP keys) land in ring stages 1-3 by TMA bulk copies issued right after the schedule
// (ahead of the producer's first KV gathers in the DRAM queues); thread-PRIVATE band counters (u16 pairs, 33-word
// stride: conflict-free) -> pass 1 red, pass 2 column scans, pass 3 atom + scatter of the low 16 bits into sorted16.
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void csort(const Args& a, uint8_t* smem, const int* seg_start, int seg0, int t0, int n, int ct) {
  int* meta = (int*)(smem + OFF_SMETA);
  const uint32_t srt0 = smem_u32(smem + OFF_SORT);
  const uint32_t cnt0 = smem_u32(smem + OFF_SCNT);
  uint32_t* cntw = (uint32_t*)(smem + OFF_SCNT);
  const int* kst = (const int*)(smem + OFF_RAW + NATT * RAW_BYTES);     // staged keys (stages NATT..3)
  const uint32_t kst0 = smem_u32(smem + OFF_RAW + NATT * RAW_BYTES);
  const int nb = a.nbands;
  const int gw = ct >> 5, lane = ct & 31;
  int np = 0, cap = SORTCAP;
  int ps0 = 0, pa0 = 0, pe0 = 0, ps1 = 0, pa1 = 0, pe1 = 0;
  if (nb > 0 && nb <= NBMAX) {
    int seg = seg0, t = t0, i = 0;
    while (i < n && np < 2 && seg < a.nseg) {
      const int ntl = seg_start[seg + 1] - seg_start[seg];
      const int npiece = min(ntl - t, n - i);
      const int seq = a.seq_lens[seg / HP];
      const int tf = t + max(0, NATT - i);
      if (tf < t + npiece) {
        const int a0 = tf * BN, e0 = min(min((t + npiece) * BN, seq), a0 + cap);
        if (e0 > a0) {
          if (np == 0) { ps0 = seg; pa0 = a0; pe0 = e0; } else { ps1 = seg; pa1 = a0; pe1 = e0; }
          cap -= e0 - a0; np++;
        }
      }
      i += npiece; seg++; t = 0;
    }
  }
  const int K0 = np > 0 ? pe0 - pa0 : 0, K1 = np > 1 ? pe1 - pa1 : 0;
  // staged layout: piece p's 16 B-aligned span starts at kofs[p] (ints); its first key at kofs[p] + sk[p]
  const int* g0 = a.pt + (size_t)(ps0 / HP) * a.pt_stride + pa0;
  const int* g1 = a.pt + (size_t)(ps1 / HP) * a.pt_stride + pa1;
  const int sk0 = (int)(((unsigned long long)g0 & 15ull) >> 2), sk1 = (int)(((unsigned long long)g1 & 15ull) >> 2);
  const int n0 = (sk0 + K0 + 3) & ~3, n1 = (sk1 + K1 + 3) & ~3;   // ints copied (multiples of 4)
  const int kofs1 = n0;
  const uint32_t kbar = bar_addr(smem, B_KEYS);
  if (ct == 0) {
    const uint32_t bytes = 4u * (uint32_t)((np > 0 ? n0 : 0) + (np > 1 ? n1 : 0));
    mbar_expect_tx(kbar, bytes);                         // the single arrive of this phase (count 1)
    for (int p = 0; p < np; p++) {
      const int* gs = (p ? g1 : g0) - (p ? sk1 : sk0);
      const int nn = p ? n1 : n0;
      const uint32_t dst = kst0 + 4u * (uint32_t)(p ? kofs1 : 0);
      for (int o = 0; o < nn; o += 8192) bulk_g2s(dst + 4u * o, gs + o, 4u * (uint32_t)min(8192, nn - o), kbar);
    }
  }
  // private counters: zero (33 words per thread, the 33rd = padding)
#pragma unroll
  for (int k = 0; k < 33; k++) cntw[ct * 33 + k] = 0u;
  mbar_wait(kbar, 0);
#ifdef TIMELINE
  if (ct == 0) ((unsigned long long*)a.dbg)[(blockIdx.x * 3 + 1) * 16 + 6] = gtime();
#endif
  int* bt_all = meta + 160;
  for (int p = 0; p < np; p++) {
    const int K = p ? K1 : K0;
    const int* kp = kst + (p ? kofs1 + sk1 : sk0);
    if (p) {
#pragma unroll
      for (int k = 0; k < 33; k++) cntw[ct * 33 + k] = 0u;
    }
    // pass 1: private counts
    for (int idx = ct; idx < K; idx += 256) {
      const int bd = kp[idx] >> 16;
      asm volatile("red.shared.add.u32 [%0], %1;\n" :: "r"(cnt0 + 4 * (ct * 33 + (bd >> 1))), "r"(1u << (16 * (bd & 1))) : "memory");
    }
    named_sync(6, 256);
    // pass 2a: per band (warp gw: bands gw, gw+8, ...): exclusive scan over threads t = 32 r + lane, band totals
    for (int bd = gw; bd < nb; bd += 8) {
      const int wd = bd >> 1, sh = 16 * (bd & 1);
      uint32_t run = 0;
#pragma unroll
      for (int r = 0; r < 8; r++) {
        const int t = 32 * r + lane;
        const uint32_t wv = cntw[t * 33 + wd];
        const uint32_t c = (wv >> sh) & 0xffffu;
        uint32_t inc = c;
#pragma unroll
        for (int m = 1; m < 32; m <<= 1) { const uint32_t u = __shfl_up_sync(FULLMASK, inc, m); if (lane >= m) inc += u; }
        const uint32_t ex = run + inc - c;
        cntw[t * 33 + wd] = (wv & ~(0xffffu << sh)) | (ex << sh);
        run += __shfl_sync(FULLMASK, inc, 31);
      }
      if (lane == 0) meta[16 + bd] = (int)run;
    }
    named_sync(6, 256);
    // pass 2b: band starts (warp 0)
    int* bt = bt_all + 65 * p;
    if (gw == 0) {
      const int b0 = 2 * lane;
      const int x0 = b0 < nb ? meta[16 + b0] : 0, x1 = b0 + 1 < nb ? meta[16 + b0 + 1] : 0;
      int inc = x0 + x1;
#pragma unroll
      for (int m = 1; m < 32; m <<= 1) { const int u = __shfl_up_sync(FULLMASK, inc, m); if (lane >= m) inc += u; }
      const int ex = inc - x0 - x1;
      if (b0 < nb) bt[b0] = ex;
      if (b0 + 1 < nb) bt[b0 + 1] = ex + x0;
      if (lane == 0) bt[nb] = K;
    }
    named_sync(6, 256);
    // pass 3: scatter (private atom -> position; 8-key batches keep the atomics in flight)
    const uint32_t sbase = srt0 + 2 * (p ? K0 : 0);
    for (int i0 = ct; i0 < K; i0 += 256 * 8) {
      uint32_t pos[8];
      int kv[8];
#pragma unroll
      for (int jj = 0; jj < 8; jj++) {
        const int idx = i0 + 256 * jj;
        pos[jj] = 0xffffffffu; kv[jj] = 0;
        if (idx < K) {
          kv[jj] = kp[idx];
          const int bd = kv[jj] >> 16;
          uint32_t old;
          asm volatile("atom.shared.add.u32 %0, [%1], %2;\n" : "=r"(old) : "r"(cnt0 + 4 * (ct * 33 + (bd >> 1))), "r"(1u << (16 * (bd & 1))) : "memory");
          pos[jj] = ((old >> (16 * (bd & 1))) & 0xffffu) + (uint32_t)bt[bd];
        }
      }
#pragma unroll
      for (int jj = 0; jj < 8; jj++)
        if (pos[jj] != 0xffffffffu) sts_u16(sbase + 2 * pos[jj], (uint32_t)kv[jj] & 0xffffu);
    }
    named_sync(6, 256);
  }
  if (ct == 0) {
    meta[0] = np;
    meta[4] = ps0; meta[5] = pa0; meta[6] = pe0; meta[7] = 0;
    meta[8] = ps1; meta[9] = pa1; meta[10] = pe1; meta[11] = K0;
  }
  named_sync(6, 256);
  if (ct == 0) STAMP(a, 0, 2);
  mbar_arrive(bar_addr(smem, B_SORTED));   // count 256
}
#endif
#if L == 1 && BSORT
// producer with band-sorted rows for CTA tiles >= NATT (identical gathers / barriers otherwise)
#if BSORT == 2
#define BT_OFF 160
#else
#define BT_OFF 80
#endif
DEVI void gather_sorted(const Args& a, uint8_t* smem, const int* seg_start, int seg0, int t0, int n, int w, int lane) {
  TileIt it; it.load(a, seg_start, seg0, t0);
  const int* meta = (const int*)(smem + OFF_SMETA);
  const uint32_t srt0 = smem_u32(smem + OFF_SORT);
  int np = 0, ps0 = -1, pa0 = 0, pe0 = 0, pb0 = 0, ps1 = -1, pa1 = 0, pe1 = 0, pb1 = 0;
  int lastp = -1, kb = 0;
  int rv;
#define FETCH_NAT()                                                                       \
  {                                                                                       \
    const int tok = it.t * BN + 32 * w + lane;                                            \
    const int row = page_row(a.pt + (size_t)it.b * a.pt_stride, tok, it.seq);             \
    rv = tok < it.seq ? row : (row | (int)0x80000000);                                    \
  }
#define FETCH_SRT()                                                                       \
  {                                                                                       \
    const int tok = it.t * BN + 32 * w + lane;                                            \
    const int p = (it.seg == ps0) ? 0 : ((it.seg == ps1) ? 1 : -1);                       \
    const int pa_ = p == 0 ? pa0 : pa1, pe_ = p == 0 ? pe0 : pe1, pb_ = p == 0 ? pb0 : pb1; \
    if (tok >= it.seq) rv = (int)0x80000000;                                              \
    else if (p >= 0 && tok >= pa_ && tok < pe_) {                                         \
      if (p != lastp) { kb = 0; lastp = p; }                                              \
      const int q = tok - pa_;                                                            \
      const int* bt = meta + BT_OFF + 65 * p;                                             \
      while (bt[kb + 1] <= q) kb++;                                                       \
      uint32_t lo16; lds_u16(srt0 + 2 * (pb_ + q), lo16);                                 \
      rv = (kb << 16) | (int)lo16;                                                        \
    } else FETCH_NAT();                                                                   \
  }
#if BSORT == 2
  // rows of the NATT natural tiles: all page-table loads issued now (one DRAM round trip, next to the consumers' keys)
  int rn[4] = {(int)0x80000000, (int)0x80000000, (int)0x80000000, (int)0x80000000};
  int hn[4] = {0, 0, 0, 0};
  {
    TileIt itp = it;
#pragma unroll
    for (int t = 0; t < 4; t++) {
      if (t < NATT && t < n) {
        const int tok = itp.t * BN + 32 * w + lane;
        const int row = page_row(a.pt + (size_t)itp.b * a.pt_stride, tok, itp.seq);
        rn[t] = tok < itp.seq ? row : (row | (int)0x80000000);
        hn[t] = itp.hp;
        itp.next(a, seg_start);
      }
    }
  }
#if KWAIT
  mbar_wait(bar_addr(smem, B_KEYS), 0);
#endif
  rv = rn[0];
#else
  FETCH_NAT();
#endif
  int hp = it.hp;
  const int c = lane & 7;
  for (int i = 0; i < n; i++) {
    const int s = i % STAGES;
#if BSORT == 2
    const int cur = i < NATT ? (i == 0 ? rn[0] : i == 1 ? rn[1] : i == 2 ? rn[2] : rn[3]) : rv;
    const int cur_hp = i < NATT ? (i == 0 ? hn[0] : i == 1 ? hn[1] : i == 2 ? hn[2] : hn[3]) : hp;
#else
    const int cur = rv;
    const int cur_hp = hp;
#endif
    it.next(a, seg_start);
    if (i + 1 < n) {
      if (i + 1 == NATT) {
        mbar_wait(bar_addr(smem, B_SORTED), 0);
        np = meta[0];
        if (np > 0) { ps0 = meta[4]; pa0 = meta[5]; pe0 = meta[6]; pb0 = meta[7]; }
        if (np > 1) { ps1 = meta[8]; pa1 = meta[9]; pe1 = meta[10]; pb1 = meta[11]; }
      }
#if BSORT == 2
      if (i + 1 >= NATT) { FETCH_SRT(); }
#else
      if (i + 1 >= NATT) FETCH_SRT() else FETCH_NAT();
#endif
      hp = it.hp;
    }
    mbar_wait(bar_addr(smem, B_EMPTY(s)), ((i / STAGES) & 1) ^ 1);
    const uint32_t kdst = smem_u32(smem + OFF_RAW + s * RAW_BYTES);
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int tw = 4 * j + (lane >> 3);
      const int rr = __shfl_sync(FULLMASK, cur, tw);
      const int r = 32 * w + tw;
      const size_t src = (size_t)(rr & 0x7fffffff) * ROWB + cur_hp * 128 + c * 16;
      const uint32_t off = r * 128 + ((c ^ (r & 7)) << 4);
      const int sz = rr >= 0 ? 16 : 0;
      cp_async16(kdst + off, a.kc + src, sz);
      cp_async16(kdst + 16384 + off, a.vc + src, sz);
    }
    cp_async_arrive_noinc(bar_addr(smem, B_KFULL(s)));
    if (i == 0) STAMP(a, 0, 14);
  }
  if (n <= NATT) mbar_wait(bar_addr(smem, B_SORTED), 0);   // the sorter's arrive must land before the CTA exits
  STAMP(a, 0, 1);
#undef FETCH_NAT
#undef FETCH_SRT
}
#endif

// ----------------------------------------------------------------------------------------------------------------
// new-token partial (one unit per (segment, kv head), done at kernel start while the gathers fill the ring):
// rmsnorm k -> fp8 (cache rows), v -> fp8, causal attention of the block's L queries to them, red.add of
// sum 2^(s*c - _a4_RREF) v and sum 2^(s*c - _a4_RREF) into the segment accumulator
// ----------------------------------------------------------------------------------------------------------------
DEVI void e4m3x4_to_f(uint32_t w, float* f) {
  uint32_t lo, hi;
  asm("{.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(lo), "=r"(hi) : "r"(w));
  float2 x = __half22float2(*(__half2*)&lo), y = __half22float2(*(__half2*)&hi);
  f[0] = x.x; f[1] = x.y; f[2] = y.x; f[3] = y.y;
}
DEVI void ld_bf16x8(const __nv_bfloat16* p, float* f) {
  uint4 u = *(const uint4*)p;
  const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
#pragma unroll
  for (int e = 0; e < 4; e++) { float2 x = __bfloat1622float2(p2[e]); f[2 * e] = x.x; f[2 * e + 1] = x.y; }
}

constexpr int TPR = 128 / R;     // threads per output row (finisher / new-token layouts)
constexpr int DPT = 64 / TPR;    // dims per thread

COLD void newtok_partial(const Args& a, uint8_t* smem, int seg, int h, int tid, float qk2, float ksc, float vsc) {
  const int b = seg / HP, hp = seg % HP, kvh = hp * 2 + h;
  const int slot = seg * 2 + h;
  const int r = tid / TPR, dq = (tid % TPR) * DPT;
  const int j = r / 8, g = r % 8;
  uint8_t* nk = smem + OFF_NEW + h * 1024;          // [L][64] fp8 k
  uint8_t* nv = nk + 512;                           // [L][64] fp8 v
  // all global loads first: this thread's query dims, and its 4 dims of new token jn's k and v
  float q[DPT];
  const __nv_bfloat16* qp = a.qkv + (size_t)(b * L + j) * QKV_STRIDE + (kvh * 8 + g) * 64 + dq;
#pragma unroll
  for (int k = 0; k < DPT; k += 8) {
    if (DPT >= 8) ld_bf16x8(qp + k, q + k);
  }
  if (DPT == 4) {
    uint2 u = *(const uint2*)qp;
    const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
    float2 x = __bfloat1622float2(p2[0]), y = __bfloat1622float2(p2[1]);
    q[0] = x.x; q[1] = x.y; q[2] = y.x; q[3] = y.y;
  }
  const int jn = tid / 16, d4 = (tid % 16) * 4;
  const bool act = jn < L;   // shuffles stay convergent (L = 1: only half of warp 0 is active)
  const int jc = act ? jn : 0;
  const __nv_bfloat16* kp = a.qkv + (size_t)(b * L + jc) * QKV_STRIDE + (HQ + kvh) * 64 + d4;
  uint2 ku = *(const uint2*)kp, vu = *(const uint2*)(kp + HKV * 64);
  const long long crow = a.loc[b * L + jc];
  float kx[4], vx[4];
  {
    const __nv_bfloat162* k2 = (const __nv_bfloat162*)&ku;
    const __nv_bfloat162* v2 = (const __nv_bfloat162*)&vu;
    float2 x = __bfloat1622float2(k2[0]), y = __bfloat1622float2(k2[1]);
    kx[0] = x.x; kx[1] = x.y; kx[2] = y.x; kx[3] = y.y;
    x = __bfloat1622float2(v2[0]); y = __bfloat1622float2(v2[1]);
    vx[0] = x.x; vx[1] = x.y; vx[2] = y.x; vx[3] = y.y;
  }
  float ss = kx[0] * kx[0] + kx[1] * kx[1] + kx[2] * kx[2] + kx[3] * kx[3];
#pragma unroll
  for (int m = 1; m < 16; m <<= 1) ss += __shfl_xor_sync(FULLMASK, ss, m);
  if (act) {
    const float inv = rsqrtf(ss * (1.f / 64.f) + a.eps);
    const float ik = 1.f / ksc, iv = 1.f / vsc;
    const uint32_t k8 = pack_e4m3x4(kx[0] * inv * ik, kx[1] * inv * ik, kx[2] * inv * ik, kx[3] * inv * ik);
    const uint32_t v8 = pack_e4m3x4(vx[0] * iv, vx[1] * iv, vx[2] * iv, vx[3] * iv);
    *(uint32_t*)(nk + jn * 64 + d4) = k8;
    *(uint32_t*)(nv + jn * 64 + d4) = v8;
    *(uint32_t*)(a.kc + crow * ROWB + kvh * 64 + d4) = k8;
    *(uint32_t*)(a.vc + crow * ROWB + kvh * 64 + d4) = v8;
  }
  // query: rmsnorm -> e4m3 -> float (as the main loop's fp8 Q)
  float qs = 0.f;
#pragma unroll
  for (int k = 0; k < DPT; k++) qs += q[k] * q[k];
#pragma unroll
  for (int m = 1; m < TPR; m <<= 1) qs += __shfl_xor_sync(FULLMASK, qs, m);
  const float qinv = rsqrtf(qs * (1.f / 64.f) + a.eps);
#pragma unroll
  for (int k = 0; k < DPT; k += 4) e4m3x4_to_f(pack_e4m3x4(q[k] * qinv, q[k + 1] * qinv, q[k + 2] * qinv, q[k + 3] * qinv), q + k);
  named_sync(1 + h, 128);
  float o[DPT], l = 0.f;
#pragma unroll
  for (int k = 0; k < DPT; k++) o[k] = 0.f;
#pragma unroll
  for (int jj = 0; jj < L; jj++) {
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < DPT; k += 4) {
      float kf[4];
      e4m3x4_to_f(*(const uint32_t*)(nk + jj * 64 + dq + k), kf);
      s += q[k] * kf[0] + q[k + 1] * kf[1] + q[k + 2] * kf[2] + q[k + 3] * kf[3];
    }
#pragma unroll
    for (int m = 1; m < TPR; m <<= 1) s += __shfl_xor_sync(FULLMASK, s, m);
    const float p = (jj <= j) ? ex2(s * qk2 - RREF_C) : 0.f;
    l += p;
#pragma unroll
    for (int k = 0; k < DPT; k += 4) {
      float vf[4];
      e4m3x4_to_f(*(const uint32_t*)(nv + jj * 64 + dq + k), vf);
      o[k] += p * vf[0]; o[k + 1] += p * vf[1]; o[k + 2] += p * vf[2]; o[k + 3] += p * vf[3];
    }
  }
#if VPLAIN
  float* ao = part_o_of(a, gridDim.x + a.nseg + seg, h) + r * 64 + dq;
#pragma unroll
  for (int k = 0; k < DPT; k += 4) *(float4*)(ao + k) = make_float4(o[k], o[k + 1], o[k + 2], o[k + 3]);
  if ((tid % TPR) == 0) part_l_of(a, gridDim.x + a.nseg + seg, h)[r] = l;
#else
  float* ao = acc_o_of(a, slot) + r * 64 + dq;
#pragma unroll
  for (int k = 0; k < DPT; k += 4) red_add_v4(ao + k, o[k], o[k + 1], o[k + 2], o[k + 3]);
  if ((tid % TPR) == 0) red_add_f32(acc_l_of(a, slot) + r, l);
#endif
}

// sigmoid(gate) of this thread's finisher dims; GatePre keeps it (f16x2) in registers for the segment the warpgroup
// is most likely to finish (its last piece), loaded at that piece's start -> off the tail
struct GatePre { uint32_t s[DPT / 2]; int seg; };
DEVI void gate_sigmoid(const Args& a, int seg, int h, int tid, float* sg) {
  const int b = seg / HP, kvh = (seg % HP) * 2 + h;
  const int r = tid / TPR, dq = (tid % TPR) * DPT;
  const __nv_bfloat16* gp = a.qkv + (size_t)(b * L + r / 8) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + r % 8) * 64 + dq;
  if (DPT >= 8) {
#pragma unroll
    for (int k = 0; k < DPT; k += 8) ld_bf16x8(gp + k, sg + k);
  } else {
    uint2 u = *(const uint2*)gp;
    const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
    float2 x = __bfloat1622float2(p2[0]), y = __bfloat1622float2(p2[1]);
    sg[0] = x.x; sg[1] = x.y; sg[2] = y.x; sg[3] = y.y;
  }
#pragma unroll
  for (int k = 0; k < DPT; k++) sg[k] = __fdividef(1.f, 1.f + ex2(-sg[k] * 1.4426950408889634f));
}
// raw gate loads (issued at the last piece's start, consumed at its drain: the DRAM latency hides under the piece)
struct GateRaw { uint4 u[DPT / 8 > 0 ? DPT / 8 : 1]; };
DEVI void gate_raw_issue(const Args& a, int seg, int h, int tid, GateRaw& gr) {
  const int b = seg / HP, kvh = (seg % HP) * 2 + h;
  const int r = tid / TPR, dq = (tid % TPR) * DPT;
  const __nv_bfloat16* gp = a.qkv + (size_t)(b * L + r / 8) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + r % 8) * 64 + dq;
#pragma unroll
  for (int k = 0; k < DPT / 8; k++) gr.u[k] = *(const uint4*)(gp + 8 * k);
}
DEVI void gate_raw_finalize(const GateRaw& gr, int seg, GatePre& gp) {
#pragma unroll
  for (int k = 0; k < DPT / 8; k++) {
    const __nv_bfloat162* p2 = (const __nv_bfloat162*)&gr.u[k];
#pragma unroll
    for (int e = 0; e < 4; e++) {
      float2 x = __bfloat1622float2(p2[e]);
      x.x = __fdividef(1.f, 1.f + ex2(-x.x * 1.4426950408889634f));
      x.y = __fdividef(1.f, 1.f + ex2(-x.y * 1.4426950408889634f));
      __half2 v = __floats2half2_rn(x.x, x.y);
      gp.s[4 * k + e] = *(uint32_t*)&v;
    }
  }
  gp.seg = seg;
}
DEVI void gate_pre_load(const Args& a, int seg, int h, int tid, GatePre& gp) {
  float sg[DPT];
  gate_sigmoid(a, seg, h, tid, sg);
#pragma unroll
  for (int k = 0; k < DPT / 2; k++) { __half2 v = __floats2half2_rn(sg[2 * k], sg[2 * k + 1]); gp.s[k] = *(uint32_t*)&v; }
  gp.seg = seg;
}

// finisher (warpgroup that completed a segment's ticket): out = rmsnorm(acc_o / acc_l * v_scale) * sigmoid(gate);
// one round of independent loads, then re-zero the accumulator and the ticket
COLD void finish(const Args& a, uint8_t* smem, int seg, int h, int tid, float vsc, const GatePre& gpre) {
  const int b = seg / HP, hp = seg % HP, kvh = hp * 2 + h;
  const int slot = seg * 2 + h;
  const int r = tid / TPR, dq = (tid % TPR) * DPT;
  const int j = r / 8, g = r % 8;
  const int tokq = b * L + j, head = kvh * 8 + g;
  float o[DPT], gt[DPT];
  float* ao = a.acc_o + (size_t)slot * R * 64 + r * 64 + dq;
  float* al = a.acc_l + (size_t)slot * R + r;
#if VPLAIN
  // CTAs owning the segment's tiles: c(x) = ((x + 1) G - 1) / NT (empty CTA ranges skipped), + the new-token slot
  float l;
  {
    const int* sst = (const int*)(smem + OFF_SCHED) + 4;
    const int NT = sst[a.nseg], G = gridDim.x;
    const int c0 = (int)((unsigned)((sst[seg] + 1) * G - 1) / (unsigned)NT);
    const int c1 = (int)((unsigned)(sst[seg + 1] * G - 1) / (unsigned)NT);
    const float* p0 = part_o_of(a, G + a.nseg + seg, h) + r * 64 + dq;
#pragma unroll
    for (int k = 0; k < DPT; k += 4) { float4 v = __ldcg((const float4*)(p0 + k)); o[k] = v.x; o[k + 1] = v.y; o[k + 2] = v.z; o[k + 3] = v.w; }
    l = __ldcg(part_l_of(a, G + a.nseg + seg, h) + r);
#pragma unroll 2
    for (int cc = c0; cc <= c1; cc++) {
      if ((unsigned)(cc * NT) / (unsigned)G == (unsigned)((cc + 1) * NT) / (unsigned)G) continue;
      const float* pp = part_o_of(a, cc + seg, h) + r * 64 + dq;
#pragma unroll
      for (int k = 0; k < DPT; k += 4) { float4 v = __ldcg((const float4*)(pp + k)); o[k] += v.x; o[k + 1] += v.y; o[k + 2] += v.z; o[k + 3] += v.w; }
      l += __ldcg(part_l_of(a, cc + seg, h) + r);
    }
  }
#else
#if KCOPY > 1
  const size_t cso = (size_t)a.nseg * 2 * R * 64, csl = (size_t)a.nseg * 2 * R;
  float l = 0.f;
#pragma unroll
  for (int k = 0; k < DPT; k++) o[k] = 0.f;
#pragma unroll
  for (int cp = 0; cp < KCOPY; cp++) {
#pragma unroll
    for (int k = 0; k < DPT; k += 4) { float4 v = __ldcg((const float4*)(ao + cp * cso + k)); o[k] += v.x; o[k + 1] += v.y; o[k + 2] += v.z; o[k + 3] += v.w; }
    l += __ldcg(al + cp * csl);
  }
#else
#pragma unroll
  for (int k = 0; k < DPT; k += 4) { float4 v = __ldcg((const float4*)(ao + k)); o[k] = v.x; o[k + 1] = v.y; o[k + 2] = v.z; o[k + 3] = v.w; }
  const float l = __ldcg(al);
#endif
#endif
  if (gpre.seg == seg) {
#pragma unroll
    for (int k = 0; k < DPT / 2; k++) { float2 v = __half22float2(*(const __half2*)&gpre.s[k]); gt[2 * k] = v.x; gt[2 * k + 1] = v.y; }
  } else {
    gate_sigmoid(a, seg, h, tid, gt);
  }
  STAMP(a, 1 + h, 6);
  // every lane's loads are done before any lane zeroes (l is shared by the row's TPR threads)
  named_sync(1 + h, 128);
  STAMP(a, 1 + h, 7);
#if KCOPY > 1
#pragma unroll
  for (int cp = 0; cp < KCOPY; cp++) {
#pragma unroll
    for (int k = 0; k < DPT; k += 4) *(float4*)(ao + cp * cso + k) = make_float4(0.f, 0.f, 0.f, 0.f);
    if ((tid % TPR) == 0) al[cp * csl] = 0.f;
  }
#elif !VPLAIN
#pragma unroll
  for (int k = 0; k < DPT; k += 4) *(float4*)(ao + k) = make_float4(0.f, 0.f, 0.f, 0.f);
  if ((tid % TPR) == 0) *al = 0.f;
#endif
  if (tid == 0) a.cnt[slot] = 0;
#if ETK
  if (tid == 0 && a.nseg == 1) ((unsigned long long*)(a.cnt + 2048))[slot] = 0ull;
#endif
  const float sc = vsc * __fdividef(1.f, l);
  float s2 = 0.f;
#pragma unroll
  for (int k = 0; k < DPT; k++) { o[k] *= sc; s2 += o[k] * o[k]; }
#pragma unroll
  for (int m = 1; m < TPR; m <<= 1) s2 += __shfl_xor_sync(FULLMASK, s2, m);
  const float oinv = rsqrtf(s2 * (1.f / 64.f) + a.eps);
  STAMP(a, 1 + h, 8);
  __nv_bfloat16* op = a.out + (size_t)tokq * (HQ * 64) + head * 64 + dq;
#pragma unroll
  for (int k = 0; k < DPT; k += 8) {
    uint4 u;
    __nv_bfloat162* p2 = (__nv_bfloat162*)&u;
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const float y0 = o[k + 2 * e] * oinv * gt[k + 2 * e];
      const float y1 = o[k + 2 * e + 1] * oinv * gt[k + 2 * e + 1];
      p2[e] = __floats2bfloat162_rn(y0, y1);
    }
    if (DPT >= 8) *(uint4*)(op + k) = u;
  }
  if (DPT == 4) {
    __nv_bfloat162 p0 = __floats2bfloat162_rn(o[0] * oinv * gt[0], o[1] * oinv * gt[1]);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(o[2] * oinv * gt[2], o[3] * oinv * gt[3]);
    uint2 u; *(__nv_bfloat162*)&u.x = p0; *(__nv_bfloat162*)&u.y = p1;
    *(uint2*)op = u;
  }
}

// ticket: count this piece's tiles; returns true (WG-uniform) if this warpgroup completed the segment
DEVI bool ticket(const Args& a, uint8_t* smem, int seg, int h, int tid, int npiece, int ntl) {
#if FENCEK & 1
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#else
  __threadfence();
#endif
  STAMP(a, 1 + h, 13);
  named_sync(1 + h, 128);
  volatile int* flag = (volatile int*)(smem + OFF_BAR + 256 + 4 * h);
  if (tid == 0) {
#if FENCEK & 16
    int old;   // release: every thread's fence + the CTA barrier above; acquire: this atomic (+ the barrier below)
    asm volatile("atom.acquire.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(a.cnt + seg * 2 + h), "r"(npiece) : "memory");
#elif FENCEK & 4
    int old;
    asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(a.cnt + seg * 2 + h), "r"(npiece) : "memory");
#else
    const int old = atom_add_acqrel(a.cnt + seg * 2 + h, npiece);
#endif
    *flag = (old + npiece == ntl);
  }
  named_sync(1 + h, 128);
  const bool last = *flag;
  STAMP(a, 1 + h, 14);
#if !(FENCEK & 2)
#if FENCEK & 8
  if (last) asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#else
  if (last) __threadfence();
#endif
#endif
  return last;
}

// ----------------------------------------------------------------------------------------------------------------
// verify consumer (L = 8): one m64 tile per kv head, wgmma
// ----------------------------------------------------------------------------------------------------------------
#if L == 8
DEVI void load_q_verify(const Args& a, uint8_t* smem, const TileIt& it, int h, int tid, int qb) {
  // rows r = j*8 + g; thread: row tid/2, 32 dims
  const int r = tid >> 1, half = tid & 1;
  const int kvh = it.hp * 2 + h;
  const __nv_bfloat16* qp = a.qkv + (size_t)(it.b * L + (r >> 3)) * QKV_STRIDE + (kvh * 8 + (r & 7)) * 64 + 32 * half;
  float x[32];
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 32; k += 8) {
    uint4 u = *(const uint4*)(qp + k);
    const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
#pragma unroll
    for (int e = 0; e < 4; e++) { float2 f = __bfloat1622float2(p2[e]); x[k + 2 * e] = f.x; x[k + 2 * e + 1] = f.y; }
  }
#pragma unroll
  for (int k = 0; k < 32; k++) ss += x[k] * x[k];
  ss += __shfl_xor_sync(FULLMASK, ss, 1);
  const float inv = rsqrtf(ss / 64.f + a.eps);
  uint8_t* q = smem + OFF_Q + qb * 8192;
#pragma unroll
  for (int c = 0; c < 2; c++) {
    uint4 u;
    u.x = pack_e4m3x4(x[16 * c + 0] * inv, x[16 * c + 1] * inv, x[16 * c + 2] * inv, x[16 * c + 3] * inv);
    u.y = pack_e4m3x4(x[16 * c + 4] * inv, x[16 * c + 5] * inv, x[16 * c + 6] * inv, x[16 * c + 7] * inv);
    u.z = pack_e4m3x4(x[16 * c + 8] * inv, x[16 * c + 9] * inv, x[16 * c + 10] * inv, x[16 * c + 11] * inv);
    u.w = pack_e4m3x4(x[16 * c + 12] * inv, x[16 * c + 13] * inv, x[16 * c + 14] * inv, x[16 * c + 15] * inv);
    const int chunk = 4 * h + 2 * half + c;
    *(uint4*)(q + r * 128 + ((chunk ^ (r & 7)) << 4)) = u;
  }
}

// S (64 regs) -> fp8 A fragments of PV (16 regs), FA3 register order (see perm)
DEVI void pack_p(const float* s, uint32_t* pa) {
#pragma unroll
  for (int kb = 0; kb < 4; kb++) {
    const float* x = s + 16 * kb;
    pa[4 * kb + 0] = pack_e4m3x4(x[0], x[1], x[4], x[5]);
    pa[4 * kb + 1] = pack_e4m3x4(x[2], x[3], x[6], x[7]);
    pa[4 * kb + 2] = pack_e4m3x4(x[8], x[9], x[12], x[13]);
    pa[4 * kb + 3] = pack_e4m3x4(x[10], x[11], x[14], x[15]);
  }
}

// ---- f16 scores (F16S): S accumulated in f16 by the QK wgmma (32 x f16x2: reg 2j = row g, cols 8j+2t..+1;
// reg 2j+1 = row g+8), softmax in packed f16x2 math (HMNMX2 / HFMA2 / ex2.f16x2 / HADD2), P -> e4m3x2 directly
DEVI uint32_t h2max(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEVI uint32_t h2fma(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DEVI uint32_t h2add(uint32_t a, uint32_t b) { uint32_t r; asm("add.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEVI uint32_t h2ex2(uint32_t a) { uint32_t r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(a)); return r; }
DEVI uint32_t f2h2(float x) { __half2 v = __float2half2_rn(x); return *(uint32_t*)&v; }
DEVI float h2maxf(uint32_t a) { __half2 v = *(__half2*)&a; return fmaxf(__low2float(v), __high2float(v)); }
DEVI float h2sumf(uint32_t a) { __half2 v = *(__half2*)&a; return __low2float(v) + __high2float(v); }
DEVI uint32_t e4m3x2_from_h2(uint32_t a) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(a)); return (uint32_t)r;
}
DEVI void softmax_tile_h(uint32_t* s, float c, float& m0, float& m1, float& l0, float& l1, float& al0, float& al1,
                         bool ragged, int kbase, int seq, int t) {
  if (ragged) {
#pragma unroll
    for (int jb = 0; jb < 16; jb++) {
      const int k0 = kbase + 8 * jb + 2 * t;
      const uint32_t keep = (k0 >= seq ? 0u : 0xffffu) | (k0 + 1 >= seq ? 0u : 0xffff0000u);
      const uint32_t ninf = 0xfc00fc00u & ~keep;
      s[2 * jb] = (s[2 * jb] & keep) | ninf;
      s[2 * jb + 1] = (s[2 * jb + 1] & keep) | ninf;
    }
  }
  uint32_t xa[4], xb[4];
#pragma unroll
  for (int q = 0; q < 4; q++) { xa[q] = s[8 * q]; xb[q] = s[8 * q + 1]; }
#pragma unroll
  for (int jb = 1; jb < 4; jb++) {
#pragma unroll
    for (int q = 0; q < 4; q++) { xa[q] = h2max(xa[q], s[8 * q + 2 * jb]); xb[q] = h2max(xb[q], s[8 * q + 2 * jb + 1]); }
  }
  float x0 = h2maxf(h2max(h2max(xa[0], xa[1]), h2max(xa[2], xa[3])));
  float x1 = h2maxf(h2max(h2max(xb[0], xb[1]), h2max(xb[2], xb[3])));
  x0 = warp_quad_max(x0) * c;
  x1 = warp_quad_max(x1) * c;
  const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
  const float u0 = (n0 == -INFINITY) ? 0.f : n0, u1 = (n1 == -INFINITY) ? 0.f : n1;
  al0 = ex2(m0 - u0); al1 = ex2(m1 - u1);
  m0 = n0; m1 = n1;
  const uint32_t c2 = f2h2(c), b0 = f2h2(8.f - u0), b1 = f2h2(8.f - u1);
  uint32_t ra[2] = {0u, 0u}, rb[2] = {0u, 0u};
#pragma unroll
  for (int jb = 0; jb < 16; jb++) {
    s[2 * jb] = h2ex2(h2fma(s[2 * jb], c2, b0));
    s[2 * jb + 1] = h2ex2(h2fma(s[2 * jb + 1], c2, b1));
    ra[jb & 1] = h2add(ra[jb & 1], s[2 * jb]);
    rb[jb & 1] = h2add(rb[jb & 1], s[2 * jb + 1]);
  }
  l0 = fmaf(l0, al0, h2sumf(ra[0]) + h2sumf(ra[1]));
  l1 = fmaf(l1, al1, h2sumf(rb[0]) + h2sumf(rb[1]));
}
DEVI void pack_p_h(const uint32_t* s, uint32_t* pa) {
#pragma unroll
  for (int kb = 0; kb < 4; kb++) {
    const uint32_t* x = s + 8 * kb;   // n8 blocks 4kb..4kb+3: regs (row g, row g+8) pairs
    pa[4 * kb + 0] = e4m3x2_from_h2(x[0]) | (e4m3x2_from_h2(x[2]) << 16);
    pa[4 * kb + 1] = e4m3x2_from_h2(x[1]) | (e4m3x2_from_h2(x[3]) << 16);
    pa[4 * kb + 2] = e4m3x2_from_h2(x[4]) | (e4m3x2_from_h2(x[6]) << 16);
    pa[4 * kb + 3] = e4m3x2_from_h2(x[5]) | (e4m3x2_from_h2(x[7]) << 16);
  }
}

// online softmax on S (rows g / g+8 of this warp): S <- P = 2^(s*c - m + 8); returns via m/l/alpha
DEVI void softmax_tile(float* s, float c, float& m0, float& m1, float& l0, float& l1, float& al0, float& al1,
                       bool ragged, int kbase, int seq, int t) {
  if (ragged) {
#pragma unroll
    for (int jb = 0; jb < 16; jb++) {
      const int k0 = kbase + 8 * jb + 2 * t;
      if (k0 >= seq) { s[4 * jb] = -INFINITY; s[4 * jb + 2] = -INFINITY; }
      if (k0 + 1 >= seq) { s[4 * jb + 1] = -INFINITY; s[4 * jb + 3] = -INFINITY; }
    }
  }
  // 4 independent max / sum chains per row (the softmax is dependency-latency bound, not MUFU bound)
  float xa[4], xb[4];
#pragma unroll
  for (int q = 0; q < 4; q++) { xa[q] = fmaxf(s[16 * q], s[16 * q + 1]); xb[q] = fmaxf(s[16 * q + 2], s[16 * q + 3]); }
#pragma unroll
  for (int jb = 1; jb < 4; jb++) {
#pragma unroll
    for (int q = 0; q < 4; q++) {
      xa[q] = fmaxf(xa[q], fmaxf(s[16 * q + 4 * jb], s[16 * q + 4 * jb + 1]));
      xb[q] = fmaxf(xb[q], fmaxf(s[16 * q + 4 * jb + 2], s[16 * q + 4 * jb + 3]));
    }
  }
  float x0 = fmaxf(fmaxf(xa[0], xa[1]), fmaxf(xa[2], xa[3]));
  float x1 = fmaxf(fmaxf(xb[0], xb[1]), fmaxf(xb[2], xb[3]));
  x0 = warp_quad_max(x0) * c;
  x1 = warp_quad_max(x1) * c;
  const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
  const float u0 = (n0 == -INFINITY) ? 0.f : n0, u1 = (n1 == -INFINITY) ? 0.f : n1;
  al0 = ex2(m0 - u0); al1 = ex2(m1 - u1);
  m0 = n0; m1 = n1;
  const float b0 = 8.f - u0, b1 = 8.f - u1;
  float ra[4] = {0.f, 0.f, 0.f, 0.f}, rb[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int jb = 0; jb < 16; jb++) {
#if DBGX == 1
    s[4 * jb] = fmaf(s[4 * jb], c, b0) * 0.01f + 1.f;
    s[4 * jb + 1] = fmaf(s[4 * jb + 1], c, b0) * 0.01f + 1.f;
    s[4 * jb + 2] = fmaf(s[4 * jb + 2], c, b1) * 0.01f + 1.f;
    s[4 * jb + 3] = fmaf(s[4 * jb + 3], c, b1) * 0.01f + 1.f;
#elif DBGX == 2
    s[4 * jb] = ex2(ex2(fmaf(s[4 * jb], c, b0)) * 1e-30f + fmaf(s[4 * jb], c, b0));
    s[4 * jb + 1] = ex2(ex2(fmaf(s[4 * jb + 1], c, b0)) * 1e-30f + fmaf(s[4 * jb + 1], c, b0));
    s[4 * jb + 2] = ex2(ex2(fmaf(s[4 * jb + 2], c, b1)) * 1e-30f + fmaf(s[4 * jb + 2], c, b1));
    s[4 * jb + 3] = ex2(ex2(fmaf(s[4 * jb + 3], c, b1)) * 1e-30f + fmaf(s[4 * jb + 3], c, b1));
#else
    s[4 * jb] = ex2(fmaf(s[4 * jb], c, b0));
    s[4 * jb + 1] = ex2(fmaf(s[4 * jb + 1], c, b0));
    s[4 * jb + 2] = ex2(fmaf(s[4 * jb + 2], c, b1));
    s[4 * jb + 3] = ex2(fmaf(s[4 * jb + 3], c, b1));
#endif
    ra[jb & 3] += s[4 * jb] + s[4 * jb + 1];
    rb[jb & 3] += s[4 * jb + 2] + s[4 * jb + 3];
  }
  l0 = fmaf(l0, al0, (ra[0] + ra[1]) + (ra[2] + ra[3]));
  l1 = fmaf(l1, al1, (rb[0] + rb[1]) + (rb[2] + rb[3]));
}

// end of a verify warpgroup: one fence for all its red.adds, then every ticket at once (one thread per piece /
// new-token unit), then the deferred finishes (a divergent finish inside the wgmma loop serializes it, C7520)
COLD void verify_tail(const Args& a, uint8_t* smem, const int* seg_start, int h, int tid, int seg0, int seg_last,
                      int lo, int hi, float vsc, const GatePre& gpre) {
  volatile uint32_t* fin = (volatile uint32_t*)(smem + OFF_FIN) + 32 * h;  // bit k: finish segment seg0 + k
  volatile uint32_t* finn = (volatile uint32_t*)(smem + OFF_BAR + 384) + 2 * h;  // bit k: new-token unit k
#if TBATCH || VBULK
  for (int k = tid; k < 32; k += 128) fin[k] = 0u;
#endif
#if !NEWEARLY
  if (tid < 2) finn[tid] = 0u;
#endif
  const int nmine = seg_last - seg0 + 1;
  if (TPF) {
    // gate rows of every segment this warpgroup may finish -> L2 while the fence and tickets resolve
    const int nnew0 = (a.nseg - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
    for (int k = tid / R; k < nmine + max(nnew0, 0); k += 128 / R) {
      const int sg = k < nmine ? seg0 + k : blockIdx.x + (k - nmine) * gridDim.x;
      const int rr = tid % R, kvh = (sg % HP) * 2 + h;
      asm volatile("prefetch.global.L2 [%0];" :: "l"(a.qkv + (size_t)((sg / HP) * L + rr / 8) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + rr % 8) * 64));
    }
  }
#if VBULK
  if (tid == 0) {
    bulk_wait0();                                         // this warpgroup's bulk reduce-adds are complete ...
    asm volatile("fence.proxy.async.global;\n" ::: "memory");  // ... and ordered with the generic-proxy ticket
  }
#endif
  __threadfence();
  named_sync(1 + h, 128);
  const int kfirst = (TBATCH || VBULK) ? 0 : nmine;   // per-piece tickets were already taken in the loop
  const int nnew = NEWEARLY ? 0 : (a.nseg - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int k = kfirst + tid; k < nmine + max(nnew, 0); k += 128) {
    int sg, cntv;
    if (k < nmine) {
      sg = seg0 + k;
      cntv = min(hi, seg_start[sg + 1]) - max(lo, seg_start[sg]);
    } else {
      sg = blockIdx.x + (k - nmine) * gridDim.x;
      cntv = 1;
    }
    const int tot = seg_start[sg + 1] - seg_start[sg] + 1;
    const int old = atom_add_acqrel(a.cnt + sg * 2 + h, cntv);
    if (old + cntv == tot) {
      if (k < nmine) atomicOr((uint32_t*)&fin[k >> 5], 1u << (k & 31));
      else atomicOr((uint32_t*)&finn[(k - nmine) >> 5], 1u << ((k - nmine) & 31));
    }
  }
  named_sync(1 + h, 128);
  __threadfence();
  STAMP(a, 1 + h, 12);
  for (int wi = 0; wi * 32 < nmine && wi < 32; wi++) {
    uint32_t bits = fin[wi];
    while (bits) {
      const int bpos = __ffs(bits) - 1;
      bits &= bits - 1;
      STAMP(a, 1 + h, 3);
      if (DBGC != 5) finish(a, smem, seg0 + 32 * wi + bpos, h, tid, vsc, gpre);
      STAMP(a, 1 + h, 4);
    }
  }
  for (int wi = 0; wi < 2; wi++) {
    uint32_t bits = finn[wi];
    while (bits) {
      const int bpos = __ffs(bits) - 1;
      bits &= bits - 1;
      if (DBGC != 5) finish(a, smem, blockIdx.x + (32 * wi + bpos) * gridDim.x, h, tid, vsc, gpre);
    }
  }
}

DEVI void consumer_verify(const Args& a, uint8_t* smem, const int* seg_start, int seg0, int t0, int n, int h, int lo_tile) {
  const int tid = threadIdx.x - 128 * (1 + h), w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const float ksc = *a.ksc, vsc = *a.vsc;
  const float c = a.qk_scale * ksc;
#if NEWEARLY
  {
    // tickets of this CTA's new-token units now (their red.adds were issued at entry): taken early they are almost
    // never the segment's last arrival, so no warpgroup ends up with two finishes in a row
    volatile uint32_t* finn = (volatile uint32_t*)(smem + OFF_BAR + 384) + 2 * h;
    if (tid < 2) finn[tid] = 0u;
#if !SKEL && DBGC == 0
    __threadfence();
    named_sync(1 + h, 128);
    const int nnew = (a.nseg - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
    for (int k = tid; k < nnew; k += 128) {
      const int sg = blockIdx.x + k * gridDim.x;
      const int tot = seg_start[sg + 1] - seg_start[sg] + 1;
      if (atom_add_acqrel(a.cnt + sg * 2 + h, 1) + 1 == tot) atomicOr((uint32_t*)&finn[k >> 5], 1u << (k & 31));
    }
#endif
    named_sync(1 + h, 128);
  }
#endif
#if PHASES
  unsigned long long ph_t = clock64(), ph_acc[6] = {0, 0, 0, 0, 0, 0};
  int ph_last = 0;
#define PH(k) PHD(k, 0.f)
#define PHD(k, dep) do { unsigned long long _t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(_t) : "f"(dep) : "memory"); ph_acc[ph_last] += _t - ph_t; ph_t = _t; ph_last = (k); } while (0)
#else
#define PH(k) do {} while (0)
#define PHD(k, dep) do {} while (0)
#endif
  GatePre gpre;
  gpre.seg = -1;
  if (n <= 0) {
    verify_tail(a, smem, seg_start, h, tid, 0, -1, 0, 0, vsc, gpre);
    return;
  }
  TileIt it; it.load(a, seg_start, seg0, t0);
  int seg_last = seg0;
  for (int k = tid; k < 32; k += 128) ((volatile uint32_t*)(smem + OFF_FIN))[32 * h + k] = 0u;
  named_sync(1 + h, 128);
  // Q of the first two pieces (segment boundary inside the range) is loaded during the ring fill: a piece transition
  // then costs no dependent DRAM load (two 8 KB SW128 buffers, head h in bytes 64h..64h+63 of each row)
  load_q_verify(a, smem, it, h, tid, 0);
  if (n > it.ntl - it.t) {
    TileIt it2; it2.load(a, seg_start, it.seg + 1, 0);
    load_q_verify(a, smem, it2, h, tid, 1);
  }
#if DBGP == 3
  // ablation: consume the rings without any math
  for (int gi = 0; gi < n; gi++) {
    mbar_wait(bar_addr(smem, B_KFULL(gi % STAGES)), (gi / STAGES) & 1);
    __syncwarp();
    if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(gi % STAGES)));
    mbar_wait(bar_addr(smem, B_VFULL(gi % NVT)), (gi / NVT) & 1);
    __syncwarp();
    if (lane == 0) mbar_arrive(bar_addr(smem, B_VTEMPTY(gi % NVT)));
  }
  return;
#endif

#if PINGPONG
  if (h == 1) asm volatile("bar.arrive 5, 256;\n" ::: "memory");   // WG0 issues first
#define TURN_WAIT() asm volatile("bar.sync %0, 256;\n" :: "r"(5 + h) : "memory")
#define TURN_PASS() asm volatile("bar.arrive %0, 256;\n" :: "r"(6 - h) : "memory")
#else
#define TURN_WAIT() do {} while (0)
#define TURN_PASS() do {} while (0)
#endif
  int i = 0, pk = 0;
  while (i < n) {
    const int npiece = min(it.ntl - it.t, n - i);
    const uint32_t qa = smem_u32(smem + OFF_Q + (pk & 1) * 8192) + 64 * h;
#ifdef WATCHDOG
    if (npiece <= 0) { printf("BAD PIECE block %d tid %d seg %d t %d ntl %d i %d n %d\n", blockIdx.x, threadIdx.x, it.seg, it.t, it.ntl, i, n); __trap(); }
#endif
    const int seg = it.seg, ntl = it.ntl, seq = it.seq;
    if (pk >= 2) load_q_verify(a, smem, it, h, tid, pk & 1);
    pk++;
#if GPRE
    GateRaw graw;
    const bool lastp = i + npiece == n;
    if (lastp) gate_raw_issue(a, seg, h, tid, graw);
#endif
    if (tid < R) {
      const int kvh = it.hp * 2 + h;
      asm volatile("prefetch.global.L2 [%0];" :: "l"(a.qkv + (size_t)(it.b * L + tid / 8) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + tid % 8) * 64));
    }
    fence_async_smem();
    named_sync(1 + h, 128);
#if F16S
    uint32_t s[32];
#define QK_MMA wgmma_m64n128k32_ss_h
#define FENCE_S(x) fence_uregs32(x)
#define SOFTMAX softmax_tile_h
#define PACKP pack_p_h
#define SDEP0 __uint_as_float(s[0] | s[31])
#else
    float s[64];
#define QK_MMA wgmma_m64n128k32_ss
#define FENCE_S(x) fence_regs64(x)
#define SOFTMAX softmax_tile
#define PACKP pack_p
#define SDEP0 (s[0] + s[63])
#endif
    float o[32], ot[32];
    uint32_t pa[16];
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f, al0 = 1.f, al1 = 1.f, ap0 = 1.f, ap1 = 1.f;
#pragma unroll
    for (int k = 0; k < 32; k++) o[k] = 0.f;
    // first tile of the piece
    {
      const int s0 = i % STAGES;
      mbar_wait(bar_addr(smem, B_KFULL(s0)), (i / STAGES) & 1);
      if (i == 0) STAMP(a, 1 + h, 11);
      const uint32_t ka = smem_u32(smem + OFF_RAW + s0 * RAW_BYTES) + 64 * h;
      TURN_WAIT();
      wg_fence();
      QK_MMA(s, desc_sw128(qa), desc_sw128(ka), 0);
      QK_MMA(s, desc_sw128(qa + 32), desc_sw128(ka + 32), 1);
      wg_commit();
      TURN_PASS();
#if VTCONS
      transpose_v_wg(ka - 64 * h + 16384, smem_u32(smem + OFF_VT + (i % NVT) * VT_BYTES + h * 8192), h, w, lane);
      fence_async_smem();
      mbar_arrive(bar_addr(smem, B_VTRDY(i % NVT, h)));   // every thread (no divergent path near in-flight wgmma)
#endif
      wg_wait<0>(); FENCE_S(s);
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(s0)));
#if SKEL
      ap0 = ap1 = 1.f;
#else
      SOFTMAX(s, c, m0, m1, l0, l1, al0, al1, (it.t + 1) * BN > seq, it.t * BN, seq, t);
      ap0 = al0; ap1 = al1;
#endif
      PACKP(s, pa);
      it.next(a, seg_start);
    }
    for (int k = 1; k < npiece; k++) {
      const int gi = i + k;
      const int sk = gi % STAGES, vp = (gi - 1) % NVT;
      PH(0);
      mbar_wait(bar_addr(smem, B_KFULL(sk)), (gi / STAGES) & 1);
      PH(1);
      const uint32_t ka = smem_u32(smem + OFF_RAW + sk * RAW_BYTES) + 64 * h;
#if !VTCONS
      mbar_wait(bar_addr(smem, B_VFULL(vp)), ((gi - 1) / NVT) & 1);
#else
      mbar_wait(bar_addr(smem, B_VTRDY(vp, h)), ((gi - 1) / NVT) & 1);   // all 4 warps wrote V^T(gi-1)
#endif
      TURN_WAIT();
      wg_fence();
      QK_MMA(s, desc_sw128(qa), desc_sw128(ka), 0);
      QK_MMA(s, desc_sw128(qa + 32), desc_sw128(ka + 32), 1);
      wg_commit();
      PH(2);
      const uint32_t va = smem_u32(smem + OFF_VT + vp * VT_BYTES + h * 8192);
#pragma unroll
      for (int kb = 0; kb < 4; kb++) wgmma_m64n64k32_rs(ot, pa + 4 * kb, desc_sw128(va + 32 * kb), kb > 0);
      wg_commit();
      TURN_PASS();
#if VTCONS
      // V(gi) -> V^T(gi) under the QK(gi) / PV(gi-1) MMAs (slot gi % NVT: its last reader PV(gi-2) retired)
      transpose_v_wg(ka - 64 * h + 16384, smem_u32(smem + OFF_VT + (gi % NVT) * VT_BYTES + h * 8192), h, w, lane);
      fence_async_smem();
      mbar_arrive(bar_addr(smem, B_VTRDY(gi % NVT, h)));
#endif
      wg_wait<1>(); FENCE_S(s);
      PHD(3, SDEP0);
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(sk)));
#if !SKEL
      SOFTMAX(s, c, m0, m1, l0, l1, al0, al1, (it.t + 1) * BN > seq, it.t * BN, seq, t);
#endif
      PHD(4, l0 + l1 + SDEP0);
      wg_wait<0>(); fence_regs32(ot); fence_uregs16(pa);
      PHD(5, ot[0] + ot[31]);
#if !VTCONS
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_addr(smem, B_VTEMPTY(vp)));
#endif
#pragma unroll
      for (int e = 0; e < 32; e += 4) {
        o[e] = fmaf(o[e], ap0, ot[e]); o[e + 1] = fmaf(o[e + 1], ap0, ot[e + 1]);
        o[e + 2] = fmaf(o[e + 2], ap1, ot[e + 2]); o[e + 3] = fmaf(o[e + 3], ap1, ot[e + 3]);
      }
#if !SKEL
      ap0 = al0; ap1 = al1;
#endif
      PACKP(s, pa);
      it.next(a, seg_start);
    }
    // drain: PV of the last tile
    {
      const int gl = i + npiece - 1;
      const int vp = gl % NVT;
#if !VTCONS
      mbar_wait(bar_addr(smem, B_VFULL(vp)), (gl / NVT) & 1);
#else
      mbar_wait(bar_addr(smem, B_VTRDY(vp, h)), (gl / NVT) & 1);
#endif
      const uint32_t va = smem_u32(smem + OFF_VT + vp * VT_BYTES + h * 8192);
      TURN_WAIT();
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 4; kb++) wgmma_m64n64k32_rs(ot, pa + 4 * kb, desc_sw128(va + 32 * kb), kb > 0);
      wg_commit();
      TURN_PASS();
      wg_wait<0>(); fence_regs32(ot); fence_uregs16(pa);
#if !VTCONS
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_addr(smem, B_VTEMPTY(vp)));
#endif
#pragma unroll
      for (int e = 0; e < 32; e += 4) {
        o[e] = fmaf(o[e], ap0, ot[e]); o[e + 1] = fmaf(o[e + 1], ap0, ot[e + 1]);
        o[e + 2] = fmaf(o[e + 2], ap1, ot[e + 2]); o[e + 3] = fmaf(o[e + 3], ap1, ot[e + 3]);
      }
    }
#if GPRE
    if (lastp) gate_raw_finalize(graw, seg, gpre);
#endif
    i += npiece;
#if SKEL
    if (o[0] == 1234.5f && l0 == 77.f) a.acc_o[tid] = o[1];  // keep the math live
#else
#if DBGC == 1
    if (o[0] == 1234.5f && l0 == 77.f) a.acc_o[tid] = o[1] + m0 + m1 + l1;  // ablation: no combine
    continue;
#endif
    // publish the piece: O, l scaled to the fixed reference 2^(m - 8 - _a4_RREF)
    l0 = quad_sum(l0); l1 = quad_sum(l1);
    const float sc0 = ex2(m0 - 8.f - RREF_C), sc1 = ex2(m1 - 8.f - RREF_C);
    const int slot = seg * 2 + h;
#if VBULK
    {
      // stage the scaled partial in smem, hand it to the TMA engine (one async bulk reduce-add per array): the
      // consumer warps do not issue 2k atomics; tickets are taken at the end (verify_tail) after wait_group 0
      float* so = (float*)(smem + OFF_STG + h * 16896);
      if (tid == 0) bulk_wait_read0();          // the previous piece's bulk read of this buffer is done
      named_sync(1 + h, 128);
      const int r0 = 16 * w + g;
#pragma unroll
      for (int nb = 0; nb < 8; nb++) {
        *(float2*)(so + r0 * 64 + 8 * nb + 2 * t) = make_float2(o[4 * nb] * sc0, o[4 * nb + 1] * sc0);
        *(float2*)(so + (r0 + 8) * 64 + 8 * nb + 2 * t) = make_float2(o[4 * nb + 2] * sc1, o[4 * nb + 3] * sc1);
      }
      if (t == 0) { so[4096 + r0] = l0 * sc0; so[4096 + r0 + 8] = l1 * sc1; }
      fence_async_smem();
      named_sync(1 + h, 128);
      if (tid == 0) {
        bulk_reduce_add_f32(acc_o_of(a, slot), smem_u32(so), 16384);
        bulk_reduce_add_f32(acc_l_of(a, slot), smem_u32(so + 4096), 256);
        bulk_commit();
      }
      seg_last = seg;
      continue;
    }
#endif
#if VPLAIN
    float* ao = part_o_of(a, blockIdx.x + seg, h);
#else
    float* ao = acc_o_of(a, slot);
#endif
    const int r0 = 16 * w + g;
    const bool odd = t & 1;
    // quad pairs (t, t^1) exchange so each thread holds 4 consecutive floats: even t -> row r0, odd t -> row r0 + 8
    float* dst = ao + (odd ? (r0 + 8) * 64 + 2 * (t - 1) : r0 * 64 + 2 * t);
#pragma unroll
    for (int nb = 0; nb < 8; nb++) {
      const float a0 = o[4 * nb] * sc0, a1 = o[4 * nb + 1] * sc0, c0 = o[4 * nb + 2] * sc1, c1 = o[4 * nb + 3] * sc1;
      const float x0 = __shfl_xor_sync(FULLMASK, odd ? a0 : c0, 1), x1 = __shfl_xor_sync(FULLMASK, odd ? a1 : c1, 1);
      if (DBGC == 6) { if (x0 == 1234.f) dst[0] = x1; continue; }
      if (DBGC == 7) { *(float4*)(dst + 8 * nb) = odd ? make_float4(x0, x1, c0, c1) : make_float4(a0, a1, x0, x1); continue; }
      if (DBGC == 8) { if (odd) { red_add_f32(dst + 8 * nb, x0); red_add_f32(dst + 8 * nb + 1, x1); red_add_f32(dst + 8 * nb + 2, c0); red_add_f32(dst + 8 * nb + 3, c1); }
                       else { red_add_f32(dst + 8 * nb, a0); red_add_f32(dst + 8 * nb + 1, a1); red_add_f32(dst + 8 * nb + 2, x0); red_add_f32(dst + 8 * nb + 3, x1); } continue; }
#if VPLAIN
      *(float4*)(dst + 8 * nb) = odd ? make_float4(x0, x1, c0, c1) : make_float4(a0, a1, x0, x1);
#else
      if (odd) red_add_v4(dst + 8 * nb, x0, x1, c0, c1);
      else red_add_v4(dst + 8 * nb, a0, a1, x0, x1);
#endif
    }
    if (t == 0) {
#if VPLAIN
      part_l_of(a, blockIdx.x + seg, h)[r0] = l0 * sc0;
      part_l_of(a, blockIdx.x + seg, h)[r0 + 8] = l1 * sc1;
#else
      red_add_f32(acc_l_of(a, slot) + r0, l0 * sc0);
      red_add_f32(acc_l_of(a, slot) + r0 + 8, l1 * sc1);
#endif
    }
    seg_last = seg;
#if TBATCH == 0 && !VBULK
    if (ticket(a, smem, seg, h, tid, npiece, ntl + 1) && tid == 0) {
      volatile uint32_t* fin = (volatile uint32_t*)(smem + OFF_FIN) + 32 * h;
      fin[(seg - seg0) >> 5] |= 1u << ((seg - seg0) & 31);
    }
#endif
#endif
  }
#if PHASES
  PH(0);
  if (tid == 0 && a.dbg) {
    unsigned long long* d = (unsigned long long*)a.dbg + (blockIdx.x * 2 + h) * 8;
    for (int k = 0; k < 6; k++) d[k] = ph_acc[k];
    d[6] = n;
  }
#endif
#if !SKEL
  STAMP(a, 1 + h, 2);
  verify_tail(a, smem, seg_start, h, tid, seg0, seg_last, lo_tile, lo_tile + n, vsc, gpre);
#endif
  STAMP(a, 1 + h, 5);
}
#endif

// ----------------------------------------------------------------------------------------------------------------
// decode consumer (L = 1): per-warp mma.sync on 32 tokens of each tile
// ----------------------------------------------------------------------------------------------------------------
#if L == 1
DEVI int consumer_decode(const Args& a, uint8_t* smem, const int* seg_start, int seg0, int t0, int n, int h, int tlen = 0,
                          int i0 = 0, int first = 1, int ext = 0) {
  int used = 0;
  const int tid = threadIdx.x - 128 * (1 + h), w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const float ksc = *a.ksc, vsc = *a.vsc;
  const float c = a.qk_scale * ksc;
  GatePre nogate;
  nogate.seg = -1;
  const int fold = (NTFOLD && a.nseg == 1 && blockIdx.x == 0 && n > 0) ? 1 : 0;
#if !SKEL
#if ETK
  if (a.nseg == 1) {
    if (!fold && blockIdx.x == 0) {   // the new-token unit published on its own (CTA 0 has no tiles)
      asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
      named_sync(1 + h, 128);
      if (tid == 0) asm volatile("red.release.gpu.global.add.u64 [%0], %1;\n" :: "l"((unsigned long long*)(a.cnt + 2048) + h), "l"(1ull) : "memory");
    }
  } else
#endif
  if (!fold && first)
    for (int sg = blockIdx.x; sg < a.nseg; sg += gridDim.x)
      if (ticket(a, smem, sg, h, tid, 1, seg_start[sg + 1] - seg_start[sg] + 1)) finish(a, smem, sg, h, tid, vsc, nogate);
#endif
  if (first) STAMP(a, 1 + h, 15);
  if (n <= 0) { if (first) STAMP(a, 1 + h, 5); return used; }
  TileIt it; it.load(a, seg_start, seg0, t0);
  if (tlen > 0) { it.t = 0; it.ntl = 1 << 24; it.seq = tlen; }   // token split: local tiles, mask at the range end
  int i = 0;
  while (i < n) {
    int npiece = min(it.ntl - it.t, n - i);
#ifdef WATCHDOG
    if (npiece <= 0) { printf("BAD PIECE block %d tid %d seg %d t %d ntl %d i %d n %d\n", blockIdx.x, threadIdx.x, it.seg, it.t, it.ntl, i, n); __trap(); }
#endif
    const int seg = it.seg, ntl = it.ntl, seq = it.seq;
    const int kvh = it.hp * 2 + h;
    if (tid < R) asm volatile("prefetch.global.L2 [%0];" :: "l"(a.qkv + (size_t)it.b * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + tid) * 64));
    // q row g of kv head kvh: dims 4t.., 16+4t.., 32+4t.., 48+4t..
    uint32_t qa[4];
    {
      const __nv_bfloat16* qp = a.qkv + (size_t)it.b * QKV_STRIDE + (kvh * 8 + g) * 64 + 4 * t;
      float x[16];
      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        uint2 u = *(const uint2*)(qp + 16 * k);
        const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
        float2 f0 = __bfloat1622float2(p2[0]), f1 = __bfloat1622float2(p2[1]);
        x[4 * k] = f0.x; x[4 * k + 1] = f0.y; x[4 * k + 2] = f1.x; x[4 * k + 3] = f1.y;
      }
#pragma unroll
      for (int k = 0; k < 16; k++) ss += x[k] * x[k];
      ss = quad_sum(ss);
      const float inv = rsqrtf(ss / 64.f + a.eps);
#pragma unroll
      for (int k = 0; k < 4; k++) qa[k] = pack_e4m3x4(x[4 * k] * inv, x[4 * k + 1] * inv, x[4 * k + 2] * inv, x[4 * k + 3] * inv);
    }
    float m = -INFINITY, l = 0.f;
    float o[8][4];
#pragma unroll
    for (int nb = 0; nb < 8; nb++) { o[nb][0] = o[nb][1] = o[nb][2] = o[nb][3] = 0.f; }
    for (int k = 0; k < npiece; k++) {
      const int gi = i0 + i + k;
      const int sk = gi % STAGES;
      PROG(a, 100000 + gi * 10);
#if PWP
      mbar_wait(bar_addr(smem, B_KL(sk, w)), (gi / STAGES) & 1);
#else
      mbar_wait(bar_addr(smem, B_KFULL(sk)), (gi / STAGES) & 1);
#endif
      if (gi == 0) STAMP(a, 1 + h, 11);
      if (gi == n - 1) STAMP(a, 1 + h, 9);
      if (gi == n - 2) STAMP(a, 1 + h, 7);
      PROG(a, 100001 + gi * 10);
      const uint32_t kbase = smem_u32(smem + OFF_RAW + sk * RAW_BYTES);
      float sc[4][4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
        const int tok = 32 * w + 8 * j + (lane & 7);
        const int chunk = 4 * h + (lane >> 3);
        uint32_t r0, r1, r2, r3;
        ldsm_x4(kbase + tok * 128 + ((chunk ^ (tok & 7)) << 4), r0, r1, r2, r3);
        mma_e4m3_16832(sc[j], qa[0], 0u, qa[1], 0u, r0, r1);
        mma_e4m3_16832(sc[j], qa[2], 0u, qa[3], 0u, r2, r3);
      }
      float p[8];
#if SKEL
#pragma unroll
      for (int j = 0; j < 4; j++) { p[2 * j] = sc[j][0]; p[2 * j + 1] = sc[j][1]; }
#else
      const int kb0 = it.t * BN + 32 * w + 2 * t;
      const bool ragged = (it.t + 1) * BN > seq;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        p[2 * j] = (ragged && kb0 + 8 * j >= seq) ? -INFINITY : sc[j][0];
        p[2 * j + 1] = (ragged && kb0 + 8 * j + 1 >= seq) ? -INFINITY : sc[j][1];
      }
      float mx = fmaxf(fmaxf(fmaxf(p[0], p[1]), fmaxf(p[2], p[3])), fmaxf(fmaxf(p[4], p[5]), fmaxf(p[6], p[7]))) * c;
      if (__any_sync(FULLMASK, mx > m)) {
        mx = warp_quad_max(mx);
        const float mn = fmaxf(m, mx);
        const float al = ex2(m - ((mn == -INFINITY) ? 0.f : mn));
        l *= al;
#pragma unroll
        for (int nb = 0; nb < 8; nb++) { o[nb][0] *= al; o[nb][1] *= al; }
        m = mn;
      }
      const float bb = 8.f - ((m == -INFINITY) ? 0.f : m);
#pragma unroll
      for (int e = 0; e < 8; e++) { p[e] = ex2(fmaf(p[e], c, bb)); l += p[e]; }
#endif
      const uint32_t pa0 = pack_e4m3x4(p[0], p[1], p[2], p[3]);
      const uint32_t pa2 = pack_e4m3x4(p[4], p[5], p[6], p[7]);
      // V fragments straight from the raw rows: ldmatrix.trans (b16 = 2 dims) + byte permutes (FA3 selectors)
      // give 4 tokens {2t, 2t+1, 8+2t, 9+2t} (= the P order) of dim 16dc+2g (0x6420) / 16dc+2g+1 (0x7531)
      const uint32_t vbase = kbase + 16384;
#if PWP
      mbar_wait(bar_addr(smem, B_VL(sk, w)), (gi / STAGES) & 1);
#elif KVSPLIT
      mbar_wait(bar_addr(smem, B_VLAND(sk)), (gi / STAGES) & 1);
#endif
#pragma unroll
      for (int dc = 0; dc < 4; dc++) {
        const int tok = 32 * w + 8 * (lane >> 3) + (lane & 7);
        const int chunk = 4 * h + dc;
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vbase + tok * 128 + ((chunk ^ (tok & 7)) << 4), r0, r1, r2, r3);
        mma_e4m3_16832(o[2 * dc], pa0, 0u, pa2, 0u, prmt(r0, r1, 0x6420), prmt(r2, r3, 0x6420));
        mma_e4m3_16832(o[2 * dc + 1], pa0, 0u, pa2, 0u, prmt(r0, r1, 0x7531), prmt(r2, r3, 0x7531));
      }
      {   // C112 (A4): release the stage only after the PV HMMAs (they waited on every ldmatrix of it): arrive address + (dep & 0)
        uint32_t zlt, zgt;   // lanemask_lt & lanemask_gt = 0 in every lane, opaque to the compiler (no fold, no smem scratch)
        asm("mov.u32 %0, %%lanemask_lt;" : "=r"(zlt));
        asm("mov.u32 %0, %%lanemask_gt;" : "=r"(zgt));
        const uint32_t dep = (__float_as_uint(o[0][0]) ^ __float_as_uint(o[2][0]) ^ __float_as_uint(o[4][0]) ^
                              __float_as_uint(o[6][0])) & zlt & zgt;
        __syncwarp();
        if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(sk)) + dep);
      }
      it.next(a, seg_start);
#if STEAL
      // the static head ends here; if the producer continued with this CTA's own tail right after it (descriptor 0,
      // cont flag), keep the piece open instead of a piece end + Q reload
      if (ext && k == npiece - 1 && i + npiece == n) {
        ext = 0;
        mbar_wait(bar_addr(smem, B_DESC(0)), 0);
        const volatile int* d = (const volatile int*)(smem + OFF_DESC);
        if (d[3] && d[2] > 0 && d[0] == seg && d[1] == it.t && it.seg == seg) {
          n += d[2];
          npiece += min(d[2], ntl - it.t);
          used = 1;
        }
      }
#endif
    }
    i += npiece;
    if (i == n) STAMP(a, 1 + h, 2);
#if SKEL
    if (o[0][0] == 1234.5f && l == 77.f) a.acc_o[tid] = o[1][1];
#else
    // warp partial scaled to 2^(m - 8 - _a4_RREF) -> smem [4][8][64] (+ l [4][8]) -> WG sum -> red.add
    l = quad_sum(l);
    const float sc = ex2(m - 8.f - RREF_C);
    float* sw = (float*)(smem + OFF_Q) + h * (4 * 8 * 64 + 32);
#pragma unroll
    for (int dc = 0; dc < 4; dc++)
      *(float4*)(sw + (w * 8 + g) * 64 + 16 * dc + 4 * t) =
          make_float4(o[2 * dc][0] * sc, o[2 * dc + 1][0] * sc, o[2 * dc][1] * sc, o[2 * dc + 1][1] * sc);
    if (t == 0) sw[4 * 8 * 64 + w * 8 + g] = l * sc;
    named_sync(1 + h, 128);
    const int slot = seg * 2 + h;
#if ETK
    // nseg == 1 (one piece per CTA): T (high word, tiles) elects the last warpgroup and is in flight together with the
    // reds; D (low word, published units = tiles + the new token) is added after the fence. The last warpgroup waits
    // for D = ntl + 1 - its units, then reads the accumulator (its own reds were fenced too).
    unsigned long long* c64 = (unsigned long long*)(a.cnt + 2048) + slot;
    const bool etk = (a.nseg == 1);
    unsigned long long t_old = 0;
    if (etk && tid == 0)
      asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;\n" : "=l"(t_old) : "l"(c64), "l"((unsigned long long)npiece << 32) : "memory");
#endif
    {
      const int e = tid * 4;  // 512 floats, 4 per thread
      float4 v0 = *(float4*)(sw + e), v1 = *(float4*)(sw + 512 + e), v2 = *(float4*)(sw + 1024 + e), v3 = *(float4*)(sw + 1536 + e);
      float* dst = acc_o_of(a, slot) + e;
      red_add_v4(dst, v0.x + v1.x + v2.x + v3.x, v0.y + v1.y + v2.y + v3.y, v0.z + v1.z + v2.z + v3.z, v0.w + v1.w + v2.w + v3.w);
      if (tid < 8) {
        const float* sl = sw + 4 * 8 * 64;
        red_add_f32(acc_l_of(a, slot) + tid, sl[tid] + sl[8 + tid] + sl[16 + tid] + sl[24 + tid]);
      }
    }
    PROG(a, 200000 + seg);
    if (i == n) STAMP(a, 1 + h, 12);
#if ETK
    if (etk) {
      asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
      STAMP(a, 1 + h, 13);
      named_sync(1 + h, 128);
      volatile int* flag = (volatile int*)(smem + OFF_BAR + 256 + 4 * h);
      if (tid == 0) {
        const int units = npiece + fold;
        const bool lw = (int)(t_old >> 32) + npiece == ntl;
        if (!lw) {
#if ETK == 2
          asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;\n" :: "l"(c64), "l"((unsigned long long)units) : "memory");
#else
          asm volatile("red.release.gpu.global.add.u64 [%0], %1;\n" :: "l"(c64), "l"((unsigned long long)units) : "memory");
#endif
          STAMP(a, 1 + h, 1);
        } else {
          const unsigned need = (unsigned)(ntl + 1 - units);
          unsigned long long cur = t_old;
          int polls = 0;
          while ((unsigned)(cur & 0xffffffffull) < need) {
#if ETK == 2
            asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];\n" : "=l"(cur) : "l"(c64) : "memory");
#else
            asm volatile("ld.acquire.gpu.global.u64 %0, [%1];\n" : "=l"(cur) : "l"(c64) : "memory");
#endif
            polls++;
          }
          asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
          STAMP(a, 1 + h, 1);
#ifdef TIMELINE
          ((unsigned long long*)a.dbg)[(blockIdx.x * 3) * 16 + 2 + h * 10] = 1000000000000ull + polls;
#endif
        }
        *flag = lw;
      }
      named_sync(1 + h, 128);
      STAMP(a, 1 + h, 14);
      if (*flag) { STAMP(a, 1 + h, 3); finish(a, smem, seg, h, tid, vsc, nogate); STAMP(a, 1 + h, 4); }
    } else
#endif
    if (ticket(a, smem, seg, h, tid, (tlen > 0 ? 1 : npiece) + ((i == n) ? fold : 0), tlen > 0 ? (int)gridDim.x + 1 : ntl + 1)) { PROG(a, 300000 + seg); if (i == n) STAMP(a, 1 + h, 3); finish(a, smem, seg, h, tid, vsc, nogate); if (i == n) STAMP(a, 1 + h, 4); }
    PROG(a, 400000 + seg);
    named_sync(1 + h, 128);  // scratch reuse by the next piece
#endif
  }
  STAMP(a, 1 + h, 5);
  return used;
}
#endif


#if L == 1 && (DYN || XARR == 2)
// =====================================================================================================================
// S1 DYN: decode full with a dynamic tail. Every CTA owns a static head of F = FHEAD% of its fair share (tiles
// [c F, (c+1) F) of the global segment-major tile space); the rest is a pool: CHA-tile chunks, then TAIL1 x G single
// tiles, handed out by a self-resetting global counter (cnt[4094]; cnt[4095] counts finished producers). The producer
// tells the consumers what each stage holds through a per-stage descriptor (seg, tile, piece start / end, exit),
// published with one extra release arrive on KFULL (count 129). Pieces end at chunk ends and segment ends.
// =====================================================================================================================
#define DESC_X(s) (*(volatile int*)(smem + OFF_FIN + 8 * (s)))
#define DESC_Y(s) (*(volatile int*)(smem + OFF_FIN + 8 * (s) + 4))
#define DF_PS (1 << 24)
#define DF_PE (1 << 25)
#define DF_EXIT (1 << 26)

DEVI int seg_of_tile(const int* seg_start, int nseg, int g) {
  int lo = 0, hi = nseg - 1;          // largest s with seg_start[s] <= g
  while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (seg_start[mid] <= g) lo = mid; else hi = mid - 1; }
  return lo;
}

DEVI void gather_dyn(const Args& a, uint8_t* smem, const int* seg_start, int w, int lane) {
  const int G = gridDim.x, cta = blockIdx.x;
#if PPH
  unsigned long long pph_wait = 0; const unsigned long long pph_t0 = clock64();
#endif
  const int NT = seg_start[a.nseg];
  const int F = (int)(((long long)NT * FHEAD) / (100LL * G));
  const int PBASE = G * F, P = NT - PBASE;
  const int LT = min(P, TAIL1 * G);
  const int PA = P - LT;
  const int NA = (PA + CHA - 1) / CHA;
  int* gnext = a.cnt + 4094;
  int* gdone = a.cnt + 4095;
  const bool leader = (w == 0 && lane == 0);
  volatile int* bc = (volatile int*)(smem + OFF_FIN + 128);   // [2 parities][2] chunk broadcast
  int pend1 = 0, pend2 = 0;
  bool grabbing = true;
  if (leader && !NOATOM) {
    asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], 1;" : "=r"(pend1) : "l"(gnext) : "memory");
    asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], 1;" : "=r"(pend2) : "l"(gnext) : "memory");
  }
  int cs = cta * F, ce = cs + F, par = 0;
  int cseg = (F > 0) ? seg_of_tile(seg_start, a.nseg, cs) : 0;
  int sb0 = seg_start[cseg], sb1 = seg_start[cseg + 1];
  bool newchunk = true;
  // next tile (global index) of this CTA's sequence, or -1; flags: piece start / chunk end
#if DYNSTAT
  cs = (int)(((long long)cta * NT) / G); ce = (int)(((long long)(cta + 1) * NT) / G);
  cseg = seg_of_tile(seg_start, a.nseg, min(cs, NT - 1));
  sb0 = seg_start[cseg]; sb1 = seg_start[cseg + 1];
  auto next_tile = [&](bool& ps, bool& cend) -> int {
    if (cs >= ce) return -1;
    const int g = cs++;
    while (g >= sb1) { cseg++; sb0 = sb1; sb1 = seg_start[cseg + 1]; }
    ps = newchunk || g == sb0;
    newchunk = false;
    cend = (cs == ce);
    return g;
  };
#else
  auto next_tile = [&](bool& ps, bool& cend) -> int {
    if (cs >= ce) {
      if (leader) {
        int s0 = -1, e0 = -1;
        if (grabbing) {
          const int k = pend1;
          pend1 = pend2;
          if (k < NA) { s0 = PBASE + k * CHA; e0 = min(s0 + CHA, PBASE + PA); }
          else if (k - NA < LT) { s0 = PBASE + PA + (k - NA); e0 = s0 + 1; }
          if (s0 >= 0) asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], 1;" : "=r"(pend2) : "l"(gnext) : "memory");
          else grabbing = false;
        }
        bc[2 * par] = s0; bc[2 * par + 1] = e0;
      }
      named_sync(3, 128);
      const int s0 = bc[2 * par], e0 = bc[2 * par + 1];
      par ^= 1;
      if (s0 < 0) return -1;
      cs = s0; ce = e0;
      cseg = seg_of_tile(seg_start, a.nseg, cs);
      sb0 = seg_start[cseg]; sb1 = seg_start[cseg + 1];
      newchunk = true;
    }
    const int g = cs++;
    while (g >= sb1) { cseg++; sb0 = sb1; sb1 = seg_start[cseg + 1]; }
    ps = newchunk || g == sb0;
    newchunk = false;
    cend = (cs == ce);
    return g;
  };
#endif
  // current / next tile state. The page-row load of tile i+1 must be issued BEFORE tile i's cp.asyncs and consumed only
  // after tile i+1's EMPTY wait (a load issued after the cp.asyncs queues behind them; copying a pending load register
  // before the wait stalls there): two row registers alternate (loop unrolled by 2), no copies.
  bool ps_n, ce_n;
  int g_n = next_tile(ps_n, ce_n);
  int rvA = 0, rvB = 0, seg_n = 0, t_n = 0, ntl_n = 1;
  int seqc_seg = -1, seqc = 0;   // seq_len of the last segment touched (one global load per segment, not per tile)
#define FETCH_DYN(RV)                                                                       \
  if (g_n >= 0) {                                                                           \
    seg_n = cseg; t_n = g_n - sb0; ntl_n = sb1 - sb0;                                       \
    const int b_ = seg_n / HP;                                                              \
    if (seg_n != seqc_seg) { seqc = a.seq_lens[b_]; seqc_seg = seg_n; }                     \
    const int tok = t_n * BN + 32 * w + lane;                                               \
    const int row = page_row(a.pt + (size_t)b_ * a.pt_stride, tok, seqc);                   \
    RV = tok < seqc ? row : (row | (int)0x80000000);                                        \
  }
#define ISSUE_DYN(CUR)                                                                      \
  {                                                                                         \
    const int s = i % STAGES;                                                               \
    const int seg = seg_n, t = t_n, ntl = ntl_n;                                            \
    const bool ps = ps_n, pe = ce_n || (t == ntl - 1);                                      \
    g_n = next_tile(ps_n, ce_n);                                                            \
    FETCH_DYN(NEXTRV);                                                                      \
    mbar_wait(bar_addr(smem, B_EMPTY(s)), ((i / STAGES) & 1) ^ 1);                          \
    const uint32_t kdst = smem_u32(smem + OFF_RAW + s * RAW_BYTES);                         \
    const int hp = seg % HP;                                                                \
    _Pragma("unroll") for (int j = 0; j < 8; j++) {                                         \
      const int tw = 4 * j + (lane >> 3);                                                   \
      const int rr = __shfl_sync(FULLMASK, CUR, tw);                                        \
      const int r = 32 * w + tw;                                                            \
      const size_t src = (size_t)(rr & 0x7fffffff) * ROWB + hp * 128 + c * 16;              \
      const uint32_t off = r * 128 + ((c ^ (r & 7)) << 4);                                  \
      const int sz = rr >= 0 ? 16 : 0;                                                      \
      cp_async16(kdst + off, a.kc + src, sz);                                               \
      cp_async16(kdst + 16384 + off, a.vc + src, sz);                                       \
    }                                                                                       \
    cp_async_arrive_noinc(bar_addr(smem, B_KFULL(s)));                                      \
    if (!DYNP && leader) {                                                                  \
      DESC_X(s) = seg;                                                                      \
      DESC_Y(s) = t | (ps ? DF_PS : 0) | (pe ? DF_PE : 0);                                  \
      mbar_arrive(bar_addr(smem, B_KFULL(s)));                                              \
    }                                                                                       \
    if (i == 0) STAMP(a, 0, 14);                                                            \
    i++;                                                                                    \
  }
  // the metadata of the tile whose rows are loading: (seg_n, t_n, ntl_n, ps_n, ce_n) belong to the CURRENT tile when an
  // ISSUE_DYN starts; it advances them to the next tile before the wait.
  int cur_seg_dummy = 0; (void)cur_seg_dummy;
  FETCH_DYN(rvA);
  const int c = lane & 7;
  int i = 0;
  // FETCH_DYN inside ISSUE_DYN overwrites seg_n/t_n: keep the current tile's metadata first (done in the macro)
  for (;;) {
    if (g_n < 0) break;
#define NEXTRV rvB
    ISSUE_DYN(rvA)
#undef NEXTRV
    if (g_n < 0) break;
#define NEXTRV rvA
    ISSUE_DYN(rvB)
#undef NEXTRV
  }
#undef ISSUE_DYN
#undef FETCH_DYN
  // exit descriptor
  if (!DYNP) {
    const int s = i % STAGES;
    mbar_wait(bar_addr(smem, B_EMPTY(s)), ((i / STAGES) & 1) ^ 1);
    if (leader) { DESC_X(s) = 0; DESC_Y(s) = DF_EXIT; }
    __syncwarp();
    mbar_arrive(bar_addr(smem, B_KFULL(s)));               // 128 plain arrives ...
    if (leader) mbar_arrive(bar_addr(smem, B_KFULL(s)));   // ... + the descriptor's
  }
  STAMP(a, 0, 1);
#if PPH
  if (leader && a.dbg) { ((unsigned long long*)a.dbg)[blockIdx.x * 4] = pph_wait; ((unsigned long long*)a.dbg)[blockIdx.x * 4 + 1] = clock64() - pph_t0; ((unsigned long long*)a.dbg)[blockIdx.x * 4 + 2] = i; }
#endif
  if (leader && !NOATOM) {
    // every grab this CTA issued has returned (pend2 read) -> count this producer done; the last one resets the pool
    int sink = pend2;
    asm volatile("" :: "r"(sink));
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(gdone) : "memory");
    if (old == G - 1) {
      asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" :: "l"(gnext) : "memory");
      asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" :: "l"(gdone) : "memory");
    }
  }
}

DEVI void consumer_decode_dyn(const Args& a, uint8_t* smem, const int* seg_start, int h) {
  const int tid = threadIdx.x - 128 * (1 + h), w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const float ksc = *a.ksc, vsc = *a.vsc;
  const float c = a.qk_scale * ksc;
  GatePre nogate;
  nogate.seg = -1;
  for (int sg = blockIdx.x; sg < a.nseg; sg += gridDim.x)
    if (ticket(a, smem, sg, h, tid, 1, seg_start[sg + 1] - seg_start[sg] + 1)) finish(a, smem, sg, h, tid, vsc, nogate);
  STAMP(a, 1 + h, 15);
  int gi = 0;
  for (;;) {   // pieces: the first tile's descriptor opens the piece (or says exit)
    {
      const int sk = gi % STAGES;
      mbar_wait(bar_addr(smem, B_KFULL(sk)), (gi / STAGES) & 1);
    }
    const int dx0 = DESC_X(gi % STAGES), dy0 = DESC_Y(gi % STAGES);
    if (dy0 & DF_EXIT) break;
    if (gi == 0) STAMP(a, 1 + h, 11);
    const int seg = dx0;
    const int b = seg / HP, kvh = (seg % HP) * 2 + h;
    const int seq = a.seq_lens[b];
    const int ntl = seg_start[seg + 1] - seg_start[seg];
    if (tid < R) asm volatile("prefetch.global.L2 [%0];" :: "l"(a.qkv + (size_t)b * QKV_STRIDE + (HQ + 2 * HKV) * 64 + (kvh * 8 + tid) * 64));
    uint32_t qa[4];
    {
      const __nv_bfloat16* qp = a.qkv + (size_t)b * QKV_STRIDE + (kvh * 8 + g) * 64 + 4 * t;
      float x[16];
      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        uint2 u = *(const uint2*)(qp + 16 * k);
        const __nv_bfloat162* p2 = (const __nv_bfloat162*)&u;
        float2 f0 = __bfloat1622float2(p2[0]), f1 = __bfloat1622float2(p2[1]);
        x[4 * k] = f0.x; x[4 * k + 1] = f0.y; x[4 * k + 2] = f1.x; x[4 * k + 3] = f1.y;
      }
#pragma unroll
      for (int k = 0; k < 16; k++) ss += x[k] * x[k];
      ss = quad_sum(ss);
      const float inv = rsqrtf(ss / 64.f + a.eps);
#pragma unroll
      for (int k = 0; k < 4; k++) qa[k] = pack_e4m3x4(x[4 * k] * inv, x[4 * k + 1] * inv, x[4 * k + 2] * inv, x[4 * k + 3] * inv);
    }
    float m = -INFINITY, l = 0.f;
    float o[8][4];
#pragma unroll
    for (int nb = 0; nb < 8; nb++) { o[nb][0] = o[nb][1] = o[nb][2] = o[nb][3] = 0.f; }
    int npiece = 0, dy = dy0;
    for (;;) {   // tiles of the piece (the first tile's barrier was waited above)
      const int sk = gi % STAGES;
      if (npiece > 0) {
        mbar_wait(bar_addr(smem, B_KFULL(sk)), (gi / STAGES) & 1);
        dy = DESC_Y(sk);
      }
      const int tt = dy & 0xffffff;
      const uint32_t kbase = smem_u32(smem + OFF_RAW + sk * RAW_BYTES);
#if DYNSKEL
      if (tt == -5) l += 1.f;
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(sk)));
      npiece++;
      gi++;
      if (dy & DF_PE) break;
      continue;
#endif
      float sc[4][4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
        const int tok = 32 * w + 8 * j + (lane & 7);
        const int chunk = 4 * h + (lane >> 3);
        uint32_t r0, r1, r2, r3;
        ldsm_x4(kbase + tok * 128 + ((chunk ^ (tok & 7)) << 4), r0, r1, r2, r3);
        mma_e4m3_16832(sc[j], qa[0], 0u, qa[1], 0u, r0, r1);
        mma_e4m3_16832(sc[j], qa[2], 0u, qa[3], 0u, r2, r3);
      }
      float p[8];
      const int kb0 = tt * BN + 32 * w + 2 * t;
      const bool ragged = (tt + 1) * BN > seq;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        p[2 * j] = (ragged && kb0 + 8 * j >= seq) ? -INFINITY : sc[j][0];
        p[2 * j + 1] = (ragged && kb0 + 8 * j + 1 >= seq) ? -INFINITY : sc[j][1];
      }
      float mx = fmaxf(fmaxf(fmaxf(p[0], p[1]), fmaxf(p[2], p[3])), fmaxf(fmaxf(p[4], p[5]), fmaxf(p[6], p[7]))) * c;
      if (__any_sync(FULLMASK, mx > m)) {
        mx = warp_quad_max(mx);
        const float mn = fmaxf(m, mx);
        const float al = ex2(m - ((mn == -INFINITY) ? 0.f : mn));
        l *= al;
#pragma unroll
        for (int nb = 0; nb < 8; nb++) { o[nb][0] *= al; o[nb][1] *= al; }
        m = mn;
      }
      const float bb = 8.f - ((m == -INFINITY) ? 0.f : m);
#pragma unroll
      for (int e = 0; e < 8; e++) { p[e] = ex2(fmaf(p[e], c, bb)); l += p[e]; }
      const uint32_t pa0 = pack_e4m3x4(p[0], p[1], p[2], p[3]);
      const uint32_t pa2 = pack_e4m3x4(p[4], p[5], p[6], p[7]);
      const uint32_t vbase = kbase + 16384;
#pragma unroll
      for (int dc = 0; dc < 4; dc++) {
        const int tok = 32 * w + 8 * (lane >> 3) + (lane & 7);
        const int chunk = 4 * h + dc;
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vbase + tok * 128 + ((chunk ^ (tok & 7)) << 4), r0, r1, r2, r3);
        mma_e4m3_16832(o[2 * dc], pa0, 0u, pa2, 0u, prmt(r0, r1, 0x6420), prmt(r2, r3, 0x6420));
        mma_e4m3_16832(o[2 * dc + 1], pa0, 0u, pa2, 0u, prmt(r0, r1, 0x7531), prmt(r2, r3, 0x7531));
      }
      {   // C112 (A4): release the stage only after the PV HMMAs (they waited on every ldmatrix of it): arrive address + (dep & 0)
        uint32_t zlt, zgt;   // lanemask_lt & lanemask_gt = 0 in every lane, opaque to the compiler (no fold, no smem scratch)
        asm("mov.u32 %0, %%lanemask_lt;" : "=r"(zlt));
        asm("mov.u32 %0, %%lanemask_gt;" : "=r"(zgt));
        const uint32_t dep = (__float_as_uint(o[0][0]) ^ __float_as_uint(o[2][0]) ^ __float_as_uint(o[4][0]) ^
                              __float_as_uint(o[6][0])) & zlt & zgt;
        __syncwarp();
        if (lane == 0) mbar_arrive(bar_addr(smem, B_EMPTY(sk)) + dep);
      }
      npiece++;
      gi++;
      if (dy & DF_PE) break;
    }
    // piece end: warp partial scaled to 2^(m - 8 - RREF) -> smem -> WG sum -> red.add, ticket, finish if last
    l = quad_sum(l);
    const float scl = ex2(m - 8.f - RREF_C);
    float* sw = (float*)(smem + OFF_Q) + h * (4 * 8 * 64 + 32);
#pragma unroll
    for (int dc = 0; dc < 4; dc++)
      *(float4*)(sw + (w * 8 + g) * 64 + 16 * dc + 4 * t) =
          make_float4(o[2 * dc][0] * scl, o[2 * dc + 1][0] * scl, o[2 * dc][1] * scl, o[2 * dc + 1][1] * scl);
    if (t == 0) sw[4 * 8 * 64 + w * 8 + g] = l * scl;
    named_sync(1 + h, 128);
    const int slot = seg * 2 + h;
    {
      const int e = tid * 4;
      float4 v0 = *(float4*)(sw + e), v1 = *(float4*)(sw + 512 + e), v2 = *(float4*)(sw + 1024 + e), v3 = *(float4*)(sw + 1536 + e);
      float* dst = acc_o_of(a, slot) + e;
      red_add_v4(dst, v0.x + v1.x + v2.x + v3.x, v0.y + v1.y + v2.y + v3.y, v0.z + v1.z + v2.z + v3.z, v0.w + v1.w + v2.w + v3.w);
      if (tid < 8) {
        const float* sl = sw + 4 * 8 * 64;
        red_add_f32(acc_l_of(a, slot) + tid, sl[tid] + sl[8 + tid] + sl[16 + tid] + sl[24 + tid]);
      }
    }
    if (ticket(a, smem, seg, h, tid, npiece, ntl + 1)) finish(a, smem, seg, h, tid, vsc, nogate);
    named_sync(1 + h, 128);  // scratch reuse by the next piece
  }
  STAMP(a, 1 + h, 2);
  STAMP(a, 1 + h, 5);
}
#endif


#if L == 1 && D1F == 2
// decode-1 full: barriers initialized at entry; the schedule runs on a CONSUMER warp (WG2 warp 0); the producer
// verifies the R11 guess against seq_lens itself (one load, in parallel with the guessed page rows) and on the fast path
// issues the gathers without waiting for any schedule
DEVI void d1f_schedule(const Args& a, int* sched, int* seg_start, int tid) {
      int carry = 0;
      if (tid == 0) seg_start[0] = 0;
      for (int base = 0; base < a.nseg; base += 32) {
        const int sgi = base + tid;
        int v = sgi < a.nseg ? seg_tiles(a.seq_lens, sgi) : 0;
#pragma unroll
        for (int m = 1; m < 32; m <<= 1) { int u = __shfl_up_sync(FULLMASK, v, m); if (tid >= m) v += u; }
        if (sgi < a.nseg) seg_start[sgi + 1] = carry + v;
        carry += __shfl_sync(FULLMASK, v, 31);
      }
      const int NT = carry, G = gridDim.x, cta = blockIdx.x;
      __syncwarp();
      // equal shares of a virtual tile space with WPAD pad tiles before every segment but the first: a CTA whose range
      // straddles a segment boundary (an extra piece: Q, flush, ticket, pipeline restart) gets ~WPAD fewer real tiles
      auto real_of = [&](int v) -> int {
        if (WPAD == 0) return v;
        // segment s >= 1 occupies virtual [seg_start[s] + WPAD*(s-1), seg_start[s+1] + WPAD*s): pad, then real tiles;
        // s = number of segments whose virtual span ends at or before v (one ballot per 32 segments)
        int sg = 0;
        for (int base = 0; base < a.nseg; base += 32) {
          const int sgi = base + tid;
          sg += __popc(__ballot_sync(FULLMASK, sgi < a.nseg && seg_start[sgi + 1] + WPAD * sgi <= v));
        }
        if (sg >= a.nseg) return NT;
        const int vs = seg_start[sg] + WPAD * max(sg - 1, 0);
        return seg_start[sg] + max(0, v - vs - (sg > 0 ? WPAD : 0));
      };
      const int padn = (L == 1 && NTPAD && a.nseg == 1) ? NTPAD : 0;
      const int NTV = NT + WPAD * max(a.nseg - 1, 0) + padn;
      const int lo = max(0, real_of((int)((unsigned)(cta * NTV) / (unsigned)G)) - padn);
      const int hi = cta + 1 == G ? NT : max(0, real_of((int)((unsigned)((cta + 1) * NTV) / (unsigned)G)) - padn);
      // first segment with seg_start[seg + 1] > lo
      int seg0 = 0;
      for (int base = 0; base < a.nseg; base += 32) {
        const int sgi = base + tid;
        const bool before = sgi < a.nseg && seg_start[sgi + 1] <= lo;
        seg0 += __popc(__ballot_sync(FULLMASK, before));
      }
      if (tid == 0) {
        sched[0] = lo; sched[1] = hi; sched[2] = seg0; sched[3] = lo - seg_start[min(seg0, a.nseg)];
        if (a.nseg == 1) seg_start[2] = a.seq_lens[0];   // raw length for the consumers' token-split check
      }
    }

extern "C" __global__ void __launch_bounds__(384, 1) a4_full(Args a) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
  int* sched = (int*)(smem + OFF_SCHED);
  int* seg_start = sched + 4;
  const int tid = threadIdx.x;
  STAMP(a, tid >> 7, 0);
  const int wg = tid >> 7;
  if (tid == 0) {
    for (int s = 0; s < STAGES; s++) {
      mbar_init(bar_addr(smem, B_KFULL(s)), 32 * GW);
      mbar_init(bar_addr(smem, B_EMPTY(s)), 8);
#if KVSPLIT
      mbar_init(bar_addr(smem, B_VLAND(s)), 32 * GW);
#endif
#if PWP
      for (int w4 = 0; w4 < 4; w4++) { mbar_init(bar_addr(smem, B_KL(s, w4)), 32); mbar_init(bar_addr(smem, B_VL(s, w4)), 32); }
#endif
    }
    mbar_init(bar_addr(smem, B_VFULL(0)), 1);   // schedule ready (VFULL is unused at L = 1)
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (wg == 0) {
    const int sq_real = __ldcg(a.seq_lens);      // B = 1: the verification load goes out first
    int rg[D1NT];
    const int sqg = a.seq_guess;
    const int ntg = max(1, ceil_div(max(sqg, 1), BN));
    const int padg = (NTPAD && a.nseg == 1) ? NTPAD : 0;
    int lo_g = max(0, (int)((unsigned)(blockIdx.x * (ntg + padg)) / (unsigned)gridDim.x) - padg);
    int n_g = max(0, (int)((unsigned)((blockIdx.x + 1) * (ntg + padg)) / (unsigned)gridDim.x) - padg) - lo_g;
    int tok0 = lo_g * BN, tend = sqg;             // this CTA's token range [tok0, tend) (tile split: segment end)
#if TSPLIT
    if (a.nseg == 1 && sqg >= (int)gridDim.x) {
      tok0 = (int)((unsigned)(blockIdx.x * sqg) / gridDim.x);
      tend = (int)((unsigned)((blockIdx.x + 1) * sqg) / gridDim.x);
      n_g = ceil_div(tend - tok0, BN);
    }
#endif
    const int w = tid >> 5, lane = tid & 31;
#pragma unroll
    for (int k = 0; k < D1NT; k++) {
      const int tok = tok0 + k * BN + 32 * w + lane;
      rg[k] = (int)0x80000000;
      if (k < n_g && sqg > 0) {
        const int row = a.pt[min(tok, tend - 1)];
        rg[k] = tok < tend ? row : (row | (int)0x80000000);
      }
    }
    reg_dealloc<PREG>();
    const bool fast = (PAGE == 1) && (a.nseg == 1) && (sq_real == sqg) && (sqg > 0) && (n_g <= D1NT);
    if (fast) {
      const int c = lane & 7;
#pragma unroll
      for (int i = 0; i < D1NT; i++) {
        if (i < n_g) {
          const int s = i % STAGES;
#if PWP
          if (PACE && i >= PACE) mbar_wait(bar_addr(smem, B_VL((i - PACE) % STAGES, w)), ((i - PACE) / STAGES) & 1);
#else
          if (PACE && i >= PACE) mbar_wait(bar_addr(smem, B_KFULL((i - PACE) % STAGES)), ((i - PACE) / STAGES) & 1);
#endif
          mbar_wait(bar_addr(smem, B_EMPTY(s)), ((i / STAGES) & 1) ^ 1);
          const uint32_t kdst = smem_u32(smem + OFF_RAW + s * RAW_BYTES);
#if KVSPLIT
#pragma unroll
          for (int j = 0; j < 8; j++) {
            const int tw = 4 * j + (lane >> 3);
            const int rr = __shfl_sync(FULLMASK, rg[i], tw);
            const int r = 32 * w + tw;
            cp_async16(kdst + r * 128 + ((c ^ (r & 7)) << 4), a.kc + (size_t)(rr & 0x7fffffff) * ROWB + c * 16, rr >= 0 ? 16 : 0);
          }
#if PWP
          cp_async_arrive_noinc(bar_addr(smem, B_KL(s, w)));
#else
          cp_async_arrive_noinc(bar_addr(smem, B_KFULL(s)));
#endif
#pragma unroll
          for (int j = 0; j < 8; j++) {
            const int tw = 4 * j + (lane >> 3);
            const int rr = __shfl_sync(FULLMASK, rg[i], tw);
            const int r = 32 * w + tw;
            cp_async16(kdst + 16384 + r * 128 + ((c ^ (r & 7)) << 4), a.vc + (size_t)(rr & 0x7fffffff) * ROWB + c * 16, rr >= 0 ? 16 : 0);
          }
#if PWP
          cp_async_arrive_noinc(bar_addr(smem, B_VL(s, w)));
#else
          cp_async_arrive_noinc(bar_addr(smem, B_VLAND(s)));
#endif
#else
#pragma unroll
          for (int j = 0; j < 8; j++) {
            const int tw = 4 * j + (lane >> 3);
            const int rr = __shfl_sync(FULLMASK, rg[i], tw);
            const int r = 32 * w + tw;
            const size_t src = (size_t)(rr & 0x7fffffff) * ROWB + c * 16;
            const uint32_t off = r * 128 + ((c ^ (r & 7)) << 4);
            const int sz = rr >= 0 ? 16 : 0;
            cp_async16(kdst + off, a.kc + src, sz);
            cp_async16(kdst + 16384 + off, a.vc + src, sz);
          }
          cp_async_arrive_noinc(bar_addr(smem, B_KFULL(s)));
#endif
          if (i == 0) STAMP(a, 0, 14);
        }
      }
      STAMP(a, 0, 1);
    } else {
      mbar_wait(bar_addr(smem, B_VFULL(0)), 0);
      const int lo = sched[0], hi = sched[1], seg0 = sched[2], t0 = sched[3];
      const int n = hi - lo;
      if (n > 0 && w < GW) gather(a, smem, seg_start, seg0, t0, n, w, lane);
    }
  } else {
    const int h = wg - 1, ctid = tid - 128 * wg;
    if (wg == 2 && ctid < 32) {
      d1f_schedule(a, sched, seg_start, ctid);
      STAMP(a, 0, 13);
      __syncwarp();
      if (ctid == 0) mbar_arrive(bar_addr(smem, B_VFULL(0)));
    }
    {
      const float ksc = *a.ksc, vsc = *a.vsc;
      for (int sg = blockIdx.x; sg < a.nseg; sg += gridDim.x) newtok_partial(a, smem, sg, h, ctid, a.qk_scale * ksc, ksc, vsc);
    }
    STAMP(a, 1 + h, 10);
    named_sync(4, 256);                                         // schedule ready (consumers only)
    reg_alloc<CREG>();
    const int lo = sched[0], hi = sched[1], seg0 = sched[2], t0 = sched[3];
    const int n = hi - lo;
    (void)lo;
#if TSPLIT
    {
      // the producer's fast path with the token split <=> nseg == 1, exact guess, seq >= G, <= D1NT local tiles
      const int sq = a.nseg == 1 ? seg_start[2] : -1, sqg = a.seq_guess;
      const int tok0 = (int)((unsigned)(blockIdx.x * sqg) / gridDim.x);
      const int tend = (int)((unsigned)((blockIdx.x + 1) * sqg) / gridDim.x);
      if (PAGE == 1 && a.nseg == 1 && sq == sqg && sqg >= (int)gridDim.x && ceil_div(tend - tok0, BN) <= D1NT) {
        consumer_decode(a, smem, seg_start, 0, 0, ceil_div(tend - tok0, BN), h, tend - tok0);
        return;
      }
    }
#endif
    consumer_decode(a, smem, seg_start, seg0, t0, n, h);
  }
}
#else
extern "C" __global__ void __launch_bounds__(NTHR, 1) a4_full(Args a) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  // SW128 tiles need 1024 B-aligned shared addresses
  uint8_t* smem = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
  int* sched = (int*)(smem + OFF_SCHED);
  int* seg_start = sched + 4;
  const int tid = threadIdx.x;
  STAMP(a, tid >> 7, 0);
  const int wg = tid >> 7;
  if (wg == 0) {
#if L == 1 && TLBP
    if ((tid >> 5) == 1) {
      const int lane = tid & 31;
      if (TLBP & 1) {   // page table: B rows of pt_stride ints
        const size_t ptb = (size_t)(a.nseg / HP) * a.pt_stride * 4;
        const size_t npg = (ptb + (2u << 20) - 1) >> 21;
        for (size_t pg = blockIdx.x + (size_t)gridDim.x * lane; pg < npg; pg += (size_t)gridDim.x * 32)
          asm volatile("prefetch.global.L2 [%0];" :: "l"((const char*)a.pt + (pg << 21)));
      }
      if (TLBP & 2) {   // K and V pools: a.nbands 2 MB pages each
        for (int pg = blockIdx.x + gridDim.x * lane; pg < a.nbands; pg += gridDim.x * 32) {
          asm volatile("prefetch.global.L2 [%0];" :: "l"((const char*)a.kc + ((size_t)pg << 21)));
          asm volatile("prefetch.global.L2 [%0];" :: "l"((const char*)a.vc + ((size_t)pg << 21)));
        }
      }
    }
#endif
#if L == 1 && D1F
    // R11 (approved): this CTA's tiles from seq_guess (page_table sized to seq + 1 on fixed-length decode), page rows of
    // its <= D1NT tiles loaded NOW, in parallel with warp 0's seq_lens read; verified after the schedule (exact)
    int rg[D1NT];
    const int sqg = a.seq_guess;
    const int ntg = max(1, ceil_div(sqg, BN));
    const int padg = (NTPAD && a.nseg == 1) ? NTPAD : 0;
    const int lo_g = max(0, (int)((unsigned)(blockIdx.x * (ntg + padg)) / (unsigned)gridDim.x) - padg);
    const int n_g = max(0, (int)((unsigned)((blockIdx.x + 1) * (ntg + padg)) / (unsigned)gridDim.x) - padg) - lo_g;
#pragma unroll
    for (int k = 0; k < D1NT; k++) {
      const int tok = (lo_g + k) * BN + (tid >> 5) * 32 + (tid & 31);
      rg[k] = (int)0x80000000;
      if (k < n_g && sqg > 0) {
        const int row = a.pt[min(tok, sqg - 1)];
        rg[k] = tok < sqg ? row : (row | (int)0x80000000);
      }
    }
#endif
    // schedule (warp 0): prefix sum of segment tile counts -> this CTA's [lo, hi) and first (segment, tile)
    if (tid < 32) {
      int carry = 0;
      if (tid == 0) seg_start[0] = 0;
      for (int base = 0; base < a.nseg; base += 32) {
        const int sgi = base + tid;
        int v = sgi < a.nseg ? seg_tiles(a.seq_lens, sgi) : 0;
#pragma unroll
        for (int m = 1; m < 32; m <<= 1) { int u = __shfl_up_sync(FULLMASK, v, m); if (tid >= m) v += u; }
        if (sgi < a.nseg) seg_start[sgi + 1] = carry + v;
        carry += __shfl_sync(FULLMASK, v, 31);
      }
      const int NT = carry, G = gridDim.x, cta = blockIdx.x;
      __syncwarp();
      // equal shares of a virtual tile space with WPAD pad tiles before every segment but the first: a CTA whose range
      // straddles a segment boundary (an extra piece: Q, flush, ticket, pipeline restart) gets ~WPAD fewer real tiles
      auto real_of = [&](int v) -> int {
        if (WPAD == 0) return v;
        // segment s >= 1 occupies virtual [seg_start[s] + WPAD*(s-1), seg_start[s+1] + WPAD*s): pad, then real tiles;
        // s = number of segments whose virtual span ends at or before v (one ballot per 32 segments)
        int sg = 0;
        for (int base = 0; base < a.nseg; base += 32) {
          const int sgi = base + tid;
          sg += __popc(__ballot_sync(FULLMASK, sgi < a.nseg && seg_start[sgi + 1] + WPAD * sgi <= v));
        }
        if (sg >= a.nseg) return NT;
        const int vs = seg_start[sg] + WPAD * max(sg - 1, 0);
        return seg_start[sg] + max(0, v - vs - (sg > 0 ? WPAD : 0));
      };
      const int padn = (L == 1 && NTPAD && a.nseg == 1) ? NTPAD : 0;
      const int NTV = NT + WPAD * max(a.nseg - 1, 0) + padn;
      const int lo = max(0, real_of((int)((unsigned)(cta * NTV) / (unsigned)G)) - padn);
      const int hi = cta + 1 == G ? NT : max(0, real_of((int)((unsigned)((cta + 1) * NTV) / (unsigned)G)) - padn);
      // first segment with seg_start[seg + 1] > lo
      int seg0 = 0;
      for (int base = 0; base < a.nseg; base += 32) {
        const int sgi = base + tid;
        const bool before = sgi < a.nseg && seg_start[sgi + 1] <= lo;
        seg0 += __popc(__ballot_sync(FULLMASK, before));
      }
      if (tid == 0) {
        sched[0] = lo; sched[1] = hi; sched[2] = seg0; sched[3] = lo - seg_start[min(seg0, a.nseg)];
        for (int s = 0; s < STAGES; s++) {
          mbar_init(bar_addr(smem, B_KFULL(s)), 32 * GW + ((L == 1 && ((DYN && !DYNP) || XARR)) ? 1 : 0));
          mbar_init(bar_addr(smem, B_EMPTY(s)), (L == 8 && !VTCONS) ? NTRW + 8 : 8);
        }
        for (int v = 0; v < NVT; v++) {
          mbar_init(bar_addr(smem, B_VFULL(v)), NTRW);
          mbar_init(bar_addr(smem, B_VTEMPTY(v)), 8);
      mbar_init(bar_addr(smem, B_VTRDY(v, 0)), 128);
      mbar_init(bar_addr(smem, B_VTRDY(v, 1)), 128);
        }
#if L == 1 && STEAL
        for (int k = 0; k < 8; k++) mbar_init(bar_addr(smem, B_DESC(k)), 1);
#endif
#if L == 1 && BSORT
        mbar_init(bar_addr(smem, B_SORTED), BSORT == 2 ? 256 : 128);
#if BSORT == 2
        mbar_init(bar_addr(smem, B_KEYS), 1);
#endif
#endif
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      }
    }
    named_sync(3, 128);                                         // schedule + barriers visible to the producer WG
    STAMP(a, 0, 13);
#ifdef TIMELINE
    if (tid == 0) { uint32_t sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); ((unsigned long long*)a.dbg)[(blockIdx.x * 3) * 16 + 15] = sm + 1; }
#endif
    asm volatile("bar.arrive 4, %0;\n" :: "n"(NTHR) : "memory");   // ... and released to the consumers
    reg_dealloc<PREG>();
    const int lo = sched[0], hi = sched[1], seg0 = sched[2], t0 = sched[3];
    const int n = hi - lo;
    PROG(a, 2);
#if L == 1 && STEAL
    {
      // head = the static range minus its last STT tiles; then the owner claims all its still-free tail chunks at once
      // (bitmask), issues them as runs (the first run continues the head's piece when contiguous), then steals single
      // chunks of other CTAs (global cursor over (last chunk first, victim))
      const int w = tid >> 5, lane = tid & 31;
      const int G = gridDim.x, NTt = seg_start[a.nseg];
      constexpr int NCH = STT / STC;
      constexpr int FULLM = (1 << NCH) - 1;
      const int nh = max(0, n - STT);
      int i0 = nh, kd = 0, prev_end = lo + nh;
      volatile int* bc = (volatile int*)(smem + OFF_BCST);
      int* claim = a.cnt + 2048;
      int ownm = -1;                       // own chunks not yet issued (bitmask), -1 = not claimed yet
#if STEAL == 2 && GPIN
      if (nh > 0) {
        if (w < GW) gather_pin(a, smem, seg_start, seg0, t0, nh, w, lane, 0, lo, hi);
        const int extn = bc[4];
        ownm = bc[3];
        if (extn > 0) { i0 += extn; kd = 1; prev_end += extn; }
      }
#elif GPIN
      if (nh > 0 && w < GW) gather_pin(a, smem, seg_start, seg0, t0, nh, w, lane, 0);
#else
      if (nh > 0 && w < GW) gather(a, smem, seg_start, seg0, t0, nh, w, lane, 0);
#endif
      while (true) {
#if STEAL == 2
        if (tid < 32) {                    // warp 0: own runs, then targeted steals (victims with the most free chunks)
          int x = 0, nn = 0;
          if (tid == 0 && ownm < 0) ownm = ~atomicOr(claim + blockIdx.x, FULLM) & FULLM;
          ownm = __shfl_sync(FULLMASK, ownm, 0);
          if (ownm) {
            const int j0 = __ffs(ownm) - 1;
            int j1 = j0;
            while (j1 + 1 < NCH && ((ownm >> (j1 + 1)) & 1)) j1++;
            ownm &= ~(((1 << (j1 + 1)) - 1) & ~((1 << j0) - 1));
            const int cs = max(lo, hi - STT + j0 * STC), ce = max(lo, hi - STT + (j1 + 1) * STC);
            x = cs; nn = ce - cs;
          }
          for (int tries = 0; nn == 0 && ownm == 0 && tries < 64; tries++) {
            unsigned best = 0;
            for (int v = tid; v < G; v += 32) {
              if (v == (int)blockIdx.x) continue;
              const int m = __ldcg(claim + v);
              const int fr = __popc(~m & FULLM);
              if (fr) {
                const unsigned key = ((unsigned)fr << 16) | ((unsigned)((v * 37 + blockIdx.x * 11 + tries * 5) & 0xFF) << 8) | (unsigned)v;
                best = max(best, key);
              }
            }
            best = __reduce_max_sync(FULLMASK, best);
            if (best == 0) break;          // nothing left to steal
            const int v = best & 0xFF;
            int got = 0, cs = 0, ce = 0;
            if (tid == 0) {
              const int m = __ldcg(claim + v);
              const int fm = ~m & FULLM;
              if (fm) {
                const int j = 31 - __clz(fm);   // the victim's last free chunk
                const int lov = (int)((unsigned)(v * NTt) / (unsigned)G);
                const int hiv = v + 1 == G ? NTt : (int)((unsigned)((v + 1) * NTt) / (unsigned)G);
                cs = max(lov, hiv - STT + j * STC); ce = max(lov, hiv - STT + (j + 1) * STC);
                if (ce > cs && !((atomicOr(claim + v, 1 << j) >> j) & 1)) got = 1;
              }
            }
            got = __shfl_sync(FULLMASK, got, 0);
            if (got) { x = __shfl_sync(FULLMASK, cs, 0); nn = __shfl_sync(FULLMASK, ce, 0) - x; }
          }
          if (tid == 0) { bc[0] = x; bc[1] = nn; bc[2] = (nn == 0 && ownm > 0) ? 1 : 0; }
        }
#else
        if (tid == 0) {
          int x = 0, nn = 0;
          if (ownm < 0) ownm = ~atomicOr(claim + blockIdx.x, FULLM) & FULLM;
          if (ownm) {                      // next run of consecutive owned chunks
            const int j0 = __ffs(ownm) - 1;
            int j1 = j0;
            while (j1 + 1 < NCH && ((ownm >> (j1 + 1)) & 1)) j1++;
            ownm &= ~(((1 << (j1 + 1)) - 1) & ~((1 << j0) - 1));
            const int cs = max(lo, hi - STT + j0 * STC), ce = max(lo, hi - STT + (j1 + 1) * STC);
            x = cs; nn = ce - cs;
          }
          while (nn == 0 && ownm == 0) {
            const int k = atomicAdd(a.cnt + 4090, 1);
            if (k >= G * NCH) break;
            const int j = NCH - 1 - k / G, v = k % G;
            if (v == (int)blockIdx.x) continue;
            const int lov = (int)((unsigned)(v * NTt) / (unsigned)G);
            const int hiv = v + 1 == G ? NTt : (int)((unsigned)((v + 1) * NTt) / (unsigned)G);
            const int cs = max(lov, hiv - STT + j * STC), ce = max(lov, hiv - STT + (j + 1) * STC);
            if (ce > cs && !((atomicOr(claim + v, 1 << j) >> j) & 1)) { x = cs; nn = ce - cs; }
          }
          bc[0] = x; bc[1] = nn; bc[2] = (nn == 0 && ownm > 0) ? 1 : 0;
        }
#endif
        named_sync(3, 128);
        const int x = bc[0], nn = bc[1], again = bc[2];
        if (again) { named_sync(3, 128); continue; }   // empty own run (clamped chunks of a short range): next run
        int sg = 0;
        for (int base = 0; base < a.nseg; base += 32) {
          const int sgi = base + lane;
          sg += __popc(__ballot_sync(FULLMASK, sgi < a.nseg && seg_start[sgi + 1] <= x));
        }
        const int tt = x - seg_start[min(sg, a.nseg)];
        if (tid == 0) {
          volatile int* d = (volatile int*)(smem + OFF_DESC) + 4 * (kd & 7);
          d[0] = sg; d[1] = tt; d[2] = nn; d[3] = (kd == 0 && nh > 0 && nn > 0 && x == prev_end) ? 1 : 0;
          mbar_arrive(bar_addr(smem, B_DESC(kd & 7)));
        }
        kd++;
        named_sync(3, 128);   // every producer thread has read bc
        if (nn == 0) break;
#if GPIN
        if (w < GW) gather_pin(a, smem, seg_start, sg, tt, nn, w, lane, i0);
#else
        if (w < GW) gather(a, smem, seg_start, sg, tt, nn, w, lane, i0);
#endif
        i0 += nn;
        prev_end = x + nn;
      }
      if (tid == 0 && atomicAdd(a.cnt + 4091, 1) == G - 1) {   // last producer out: re-zero the pool state
        for (int q = 0; q < G; q++) claim[q] = 0;
        a.cnt[4090] = 0;
        a.cnt[4091] = 0;
      }
    }
    if (false) {
#else
    if (n > 0) {
#endif
      const int w = tid >> 5, lane = tid & 31;
#if L == 8
      if (w < GW) gather(a, smem, seg_start, seg0, t0, n, w, lane);
      else if (GW == 2) transposer(a, smem, n, w - GW, lane);
      STAMP(a, 0, 1);
#elif DYN
      (void)n;
#elif BSORT
      if (w < GW) gather_sorted(a, smem, seg_start, seg0, t0, n, w, lane);
#elif D1F
      // fast path only when the guess was exact (same length -> same split); otherwise the regular gather
      const bool ok = (a.nseg == 1) && (__ldcg(a.seq_lens) == sqg) && (n == n_g) && (n <= D1NT) && (seg0 == 0) && (t0 == lo_g);
      if (ok) {
        const int c = lane & 7;
#pragma unroll
        for (int i = 0; i < D1NT; i++) {
          if (i < n) {
            const int s = i % STAGES;
            mbar_wait(bar_addr(smem, B_EMPTY(s)), ((i / STAGES) & 1) ^ 1);
            const uint32_t kdst = smem_u32(smem + OFF_RAW + s * RAW_BYTES);
#pragma unroll
            for (int j = 0; j < 8; j++) {
              const int tw = 4 * j + (lane >> 3);
              const int rr = __shfl_sync(FULLMASK, rg[i], tw);
              const int r = 32 * w + tw;
              const size_t src = (size_t)(rr & 0x7fffffff) * ROWB + c * 16;
              const uint32_t off = r * 128 + ((c ^ (r & 7)) << 4);
              const int sz = rr >= 0 ? 16 : 0;
              cp_async16(kdst + off, a.kc + src, sz);
              cp_async16(kdst + 16384 + off, a.vc + src, sz);
            }
            cp_async_arrive_noinc(bar_addr(smem, B_KFULL(s)));
            if (i == 0) STAMP(a, 0, 14);
          }
        }
        STAMP(a, 0, 1);
      } else if (w < GW) {
        gather(a, smem, seg_start, seg0, t0, n, w, lane);
      }
#elif L == 1 && RDEPTH > 0
      if (w < GW) gather_rd(a, smem, seg_start, seg0, t0, n, w, lane);
#elif L == 1 && GPIN
      if (w < GW) gather_pin(a, smem, seg_start, seg0, t0, n, w, lane, 0);
#else
      if (w < GW) gather(a, smem, seg_start, seg0, t0, n, w, lane);
#endif
    }
#if L == 1 && DYN
#if DYNBASEG
    if (n > 0) gather(a, smem, seg_start, seg0, t0, n, tid >> 5, tid & 31);
#else
    gather_dyn(a, smem, seg_start, tid >> 5, tid & 31);   // runs even with an empty static head (pool grabs)
#endif
#endif
    PROG(a, 999);
#if L == 1 && BSORT == 1
  } else if (wg == 3) {
    named_sync(4, NTHR);                                        // schedule ready
#if SREG < 128
    reg_dealloc<SREG>();
#elif SREG > 128
    reg_alloc<SREG>();
#endif
    const int lo = sched[0], hi = sched[1], seg0 = sched[2], t0 = sched[3];
    sorter(a, smem, seg_start, seg0, t0, hi - lo, tid - 384);
#endif
  } else {
    const int h = wg - 1, ctid = tid - 128 * wg;
#if !SKEL && DBGC != 4 && DBGC != 1
    // the block's new tokens of segments blockIdx.x, blockIdx.x + G, ...: needs no schedule, overlaps the gather start
    {
      const float ksc = *a.ksc, vsc = *a.vsc;
      for (int sg = blockIdx.x; sg < a.nseg; sg += gridDim.x) newtok_partial(a, smem, sg, h, ctid, a.qk_scale * ksc, ksc, vsc);
    }
#endif
    STAMP(a, 1 + h, 10);
    named_sync(4, NTHR);                                        // schedule ready
    reg_alloc<CREG>();
    const int lo = sched[0], hi = sched[1], seg0 = sched[2], t0 = sched[3];
    const int n = hi - lo;
#if L == 1 && BSORT == 2
    csort(a, smem, seg_start, seg0, t0, n, tid - 128);
#endif
    PROG(a, 3);
#if L == 8
    consumer_verify(a, smem, seg_start, seg0, t0, n, h, lo);
#elif (DYN && !DYNP) || XARR == 2
    (void)lo; (void)seg0; (void)t0; (void)n;
    consumer_decode_dyn(a, smem, seg_start, h);
#else
#if L == 1 && STEAL
    {
      const int nh = max(0, n - STT);
      const int used = consumer_decode(a, smem, seg_start, seg0, t0, nh, h, 0, 0, 1, nh > 0 ? 1 : 0);
      int i0 = nh;
      if (used) i0 += ((const volatile int*)(smem + OFF_DESC))[2];
      for (int kd = used; ; kd++) {
        mbar_wait(bar_addr(smem, B_DESC(kd & 7)), (kd >> 3) & 1);
        const volatile int* d = (const volatile int*)(smem + OFF_DESC) + 4 * (kd & 7);
        const int sg = d[0], tt = d[1], nn = d[2];
        if (nn == 0) break;
        consumer_decode(a, smem, seg_start, sg, tt, nn, h, 0, i0, 0);
        i0 += nn;
      }
    }
#else
    consumer_decode(a, smem, seg_start, seg0, t0, n, h);
#endif
#endif
    PROG(a, 999);
  }
}
#endif
"""
_s1at_SRC = _s1at_HELPERS + _s1at_KERNEL
_S1AT_CHOICE = {}            # (batch, q_len, page) -> ("a4" | "dec", tune); absent = today's config
_S1AT_STATE = {"done": False}
_S1AT_MARGIN = 0.015
_S1AT_BUCKETS = ((16, 1), (32, 1), (16, 8), (32, 8))
_S1AT_CANDS = {
    1: (("a4s4", "a4", {}), ("a4s3", "a4", {"stages": 3}), ("a4s6", "a4", {"stages": 6}),
        ("d0", "dec", {"FENCEK": 2}), ("dR1", "dec", {"RDEPTH": 1, "FENCEK": 2}),
        ("dR2", "dec", {"RDEPTH": 2, "FENCEK": 2}), ("dR2s6", "dec", {"RDEPTH": 2, "stages": 6, "FENCEK": 2}),
        ("dR3s6", "dec", {"RDEPTH": 3, "stages": 6, "FENCEK": 2}),
        ("dR2p3s6", "dec", {"RDEPTH": 2, "PACE": 3, "stages": 6, "FENCEK": 2})),
    8: (("a4s4", "a4", {}), ("a4s3", "a4", {"stages": 3}), ("a4s5", "a4", {"stages": 5})),
}
_s1at_WS = {}


def _s1at_dec_kernel(HQ, HKV, PAGE, tune):
    t = dict(tune)
    stages = int(t.pop("stages", 4))
    defines = dict(L=1, HQ=HQ, HKV=HKV, PAGE=PAGE, STAGES=stages, NVT=2, LAG=2, SKEL=0, DBGP=0, DBGC=0, TBATCH=0, COLDNI=0,
                   TPF=0, NEWEARLY=1, GPRE=1, VBULK=0, DBGX=0, PHASES=0, PINGPONG=0, VTCONS=0, TRLDSM=1, F16S=0, WPAD=0,
                   VPLAIN=0, PREG=56, CREG=224, RREF_C=f"{_a4_RREF}f", GW=4)
    defines.update(t)
    return _a4rt_build(_s1at_SRC, "a4_full", defines), stages


def _s1at_dec(data, tune):
    """S1 decode kernel (q_len 1, batch >= 2, full layer)."""
    import ctypes
    cfg = data["config"]
    B, HQ, HKV = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"]
    dev = qkv.device
    k, stages = _s1at_dec_kernel(HQ, HKV, cfg["page_size"], tune)
    NSEG = B * (HKV // 2)
    key = str(dev)
    ws = _s1at_WS.get(key)
    need_o = NSEG * 2 * 8 * 64
    if ws is None or ws[0].numel() < need_o or ws[2].numel() < max(NSEG * 2, 4096):
        ws = (torch.zeros(max(need_o, 64 * 2 * 64 * 64), dtype=torch.float32, device=dev),
              torch.zeros(max(NSEG * 2, 4096) * 64, dtype=torch.float32, device=dev),
              torch.zeros(max(NSEG * 2, 4096), dtype=torch.int32, device=dev))
        _s1at_WS[key] = ws
    acc_o, acc_l, cnt = ws
    out = torch.empty((B, 1, HQ * 64), dtype=torch.bfloat16, device=dev)
    qk_scale = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E

    class A(ctypes.Structure):
        _fields_ = [("qkv", ctypes.c_uint64), ("seq", ctypes.c_uint64), ("pt", ctypes.c_uint64), ("loc", ctypes.c_uint64),
                    ("kc", ctypes.c_uint64), ("vc", ctypes.c_uint64), ("ksc", ctypes.c_uint64), ("vsc", ctypes.c_uint64),
                    ("out", ctypes.c_uint64), ("acc_o", ctypes.c_uint64), ("acc_l", ctypes.c_uint64),
                    ("cnt", ctypes.c_uint64), ("pt_stride", ctypes.c_int32), ("nseg", ctypes.c_int32),
                    ("qk_scale", ctypes.c_float), ("eps", ctypes.c_float), ("dbg", ctypes.c_uint64),
                    ("ncopy", ctypes.c_int32), ("part_o", ctypes.c_uint64), ("part_l", ctypes.c_uint64),
                    ("nbands", ctypes.c_int32), ("seq_guess", ctypes.c_int32)]
    args = A(qkv.data_ptr(), data["seq_lens"].data_ptr(), data["page_table"].data_ptr(), data["cache_loc"].data_ptr(),
             data["k_cache"].data_ptr(), data["v_cache"].data_ptr(), data["k_scale"].data_ptr(),
             data["v_scale"].data_ptr(), out.data_ptr(), acc_o.data_ptr(), acc_l.data_ptr(), cnt.data_ptr(),
             data["page_table"].stride(0), NSEG, qk_scale, 1e-5, 0, 1, 0, 0, 0,
             data["page_table"].shape[1] * cfg["page_size"] - 1)
    smem = stages * 32768 + 17408 + 2048 + 512 + 256 + 16 + 4 * 1025 + 1024
    k.launch((_a4_num_sms(dev),), (384,), smem, [args])
    return out


def _s1at_synth(B, L, dev, gen, pool_k, pool_v):
    """Synthetic scored geometry from constants only: ctx 80000, agentic spread, page 1, tp8 heads."""
    import math
    ctx, spread = 80000, 0.075
    longest = math.ceil(ctx * (1 + spread))
    max_pages = longest + L
    total = B * max_pages
    u = torch.rand((B,), generator=gen, device=dev)
    seq = (ctx * (1 + spread * (2 * u - 1))).long().clamp(1, longest)
    pages_per = seq + L
    perm = torch.randperm(total, generator=gen, device=dev).to(torch.int32)
    offs = torch.cumsum(pages_per, 0) - pages_per
    idx = torch.arange(max_pages, device=dev)[None, :]
    live = idx < pages_per[:, None]
    pt = torch.full((B, max_pages), -1, dtype=torch.int32, device=dev)
    pt[live] = perm[(offs[:, None] + idx)[live]]
    qkv = (torch.randn((B, L, (2 * 16 + 2 * 2) * 64), generator=gen, device=dev)).to(torch.bfloat16)
    pos = seq[:, None] + torch.arange(L, device=dev)[None, :]
    loc = torch.gather(pt.long(), 1, pos).reshape(-1)
    return {"qkv": qkv, "cache_loc": loc, "k_cache": pool_k[:total], "v_cache": pool_v[:total],
            "k_scale": torch.tensor(1.0, dtype=torch.float32, device=dev),
            "v_scale": torch.tensor(1.0, dtype=torch.float32, device=dev), "page_table": pt,
            "seq_lens": seq.to(torch.int32),
            "config": {"batch": B, "q_len": L, "num_q_heads": 16, "num_kv_heads": 2, "head_dim": 64, "page_size": 1,
                       "window": 0, "rope_theta": 0.0, "qk_scale_factor": 5.4730064863875, "sm_scale": 0.125,
                       "kv_scale": 1.0}}


def _s1at_graph(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def _s1at_run(dev):
    import math, time
    t_start = time.time()
    gen = torch.Generator(device=dev)
    gen.manual_seed(0x51A7)
    rows = 32 * (math.ceil(80000 * 1.075) + 8)
    pool_k = torch.randint(0, 0x70, (rows, 1, 2, 64), generator=gen, device=dev, dtype=torch.uint8).view(torch.float8_e4m3fn)
    pool_v = torch.randint(0, 0x70, (rows, 1, 2, 64), generator=gen, device=dev, dtype=torch.uint8).view(torch.float8_e4m3fn)
    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)   # 256 MB, read-only flush (no dirty L2 lines)
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    triv = torch.zeros(1, device=dev)
    g_empty = _s1at_graph(lambda: triv.add_(1.0))
    lines, reps = [], 9
    for B, L in _S1AT_BUCKETS:
        data = _s1at_synth(B, L, dev, gen, pool_k, pool_v)
        graphs = []
        for name, kind, tune in _S1AT_CANDS[L]:
            try:
                fn = (lambda t=tune: _a4_full_attn_a4(data, dict(t))) if kind == "a4" else (lambda t=tune: _s1at_dec(data, dict(t)))
                graphs.append((name, kind, tune, _s1at_graph(fn)))
            except Exception as e:  # noqa: BLE001
                lines.append(f"[s1at] b{B} L{L} {name}: FAILED {str(e).splitlines()[0][:80]!r}")
        res = {name: [] for name, _, _, _ in graphs}
        res["empty"] = []
        for _ in range(reps):
            for name, _, _, g in graphs + [("empty", None, None, g_empty)]:
                torch.sum(flush)
                ev[0].record()
                g.replay()
                ev[1].record()
                ev[1].synchronize()
                res[name].append(ev[0].elapsed_time(ev[1]) * 1e3)
        med = {n: sorted(v)[len(v) // 2] for n, v in res.items()}
        e = med.pop("empty")
        if "a4s4" in med:
            base = med["a4s4"]
            best = min(med, key=med.get)
            pick = best if (best != "a4s4" and med[best] < base * (1 - _S1AT_MARGIN)) else "a4s4"
            if pick != "a4s4":
                for name, kind, tune, _ in graphs:
                    if name == pick:
                        _S1AT_CHOICE[(B, L, 1)] = (kind, dict(tune))
            lines.append(f"[s1at] {'d' if L == 1 else 'v'}{B}f us (empty {e:.2f} subtracted): "
                         + " ".join(f"{n} {t - e:.2f}" for n, t in med.items())
                         + f" -> {pick} ({(med[pick] / base - 1) * 100:+.1f}%)")
        del graphs, data
    del pool_k, pool_v, flush, g_empty
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    lines.append(f"[s1at] autotune {time.time() - t_start:.1f} s, choice {_S1AT_CHOICE}")
    print("\n".join(lines), flush=True)


def _s1at_maybe_run(dev):
    if _S1AT_STATE["done"]:
        return
    try:
        if torch.cuda.is_current_stream_capturing():
            return
    except Exception:  # noqa: BLE001
        return
    _S1AT_STATE["done"] = True
    try:
        if _A4_IMPORT_OK and _a4_ready({"num_q_heads": 16, "num_kv_heads": 2, "page_size": 1}):
            _s1at_run(dev)
    except Exception as e:  # noqa: BLE001
        _S1AT_CHOICE.clear()
        print(f"[s1at] autotune failed ({str(e).splitlines()[0][:160]!r}); today's config kept", flush=True)


_s1at_base_kernel_fn = kernel_fn


def kernel_fn(data: Inputs, pdl=False) -> torch.Tensor:
    if not _S1AT_STATE["done"]:
        _s1at_maybe_run(data["qkv"].device)
    if _S1AT_CHOICE:
        cfg = data["config"]
        ch = _S1AT_CHOICE.get((cfg["batch"], cfg["q_len"], cfg["page_size"]))
        if (ch is not None and cfg["window"] == 0 and cfg["head_dim"] == 64 and cfg["num_q_heads"] == 16
                and cfg["num_kv_heads"] == 2 and _a4_eligible(cfg)):
            kind, tune = ch
            return _a4_full_attn_a4(data, dict(tune)) if kind == "a4" else _s1at_dec(data, dict(tune))
    return _s1at_base_kernel_fn(data, pdl)


# ======================================================================================================================
# S1 R-CLCAP (RADICAL C61 / C67): pick the sliding-verify route by the DEVICE's cluster capacity. At the first eager
# kernel_fn call (never during capture) cuOccupancyMaxActiveClusters is queried for the candidate cluster routes with
# their real block / smem / cluster sizes, and the table is printed (log_tail probe). Verify sliding with batch
# 13..21 runs the (CL 4, HG 1, NT 320, bulk) one-cluster-per-(sequence, kv head) route when the device fits >= 2 B such
# clusters at once (one wave), else today's route. The decision depends on device properties and shapes only.
# ======================================================================================================================
_S1CC = {"done": False, "cap": {}, "ready": {}}
_S1CC_CL4 = (4, 1, 320, 1)
_S1CC_VB = (13,16)   # v8: CL4 clusters where the device fits 2 B of them; else A5 routes (B 15-16: GFIN)


def _s1cc_clusters(k, block, smem, cluster):
    k.set_smem(smem)
    if cluster > 8:
        _a4rt_check(cu.cuFuncSetAttribute(k.fn, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1),
                    "non-portable cluster")
    c = cu.CUlaunchConfig()
    c.gridDimX, c.gridDimY, c.gridDimZ = cluster * 256, 1, 1
    c.blockDimX, c.blockDimY, c.blockDimZ = block, 1, 1
    c.sharedMemBytes = smem
    at = cu.CUlaunchAttribute()
    at.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    at.value.clusterDim.x, at.value.clusterDim.y, at.value.clusterDim.z = cluster, 1, 1
    c.attrs = [at]
    c.numAttrs = 1
    res = cu.cuOccupancyMaxActiveClusters(k.fn, c)
    if int(res[0]) != 0:
        raise RuntimeError(f"cuOccupancyMaxActiveClusters failed: {res[0]}")
    return int(res[1])


def _s1cc_probe(dev):
    import time
    t0 = time.time()
    props = torch.cuda.get_device_properties(dev)
    parts = []
    for name, L, conf in (("v-CL16x128b", 8, (16, 1, 128, 1)), ("v-CL8x128", 8, (8, 1, 128, 0)), ("v-CL4x320b", 8, _S1CC_CL4),
                          ("v-CL2x320b", 8, (2, 1, 320, 1))):
        try:
            CL, HG, NT = conf[:3]
            k = _a5_get_kernel(L, CL, HG, NT, 1, False, False, *conf[3:])
            n = _s1cc_clusters(k, NT, _a5_smem_bytes(L, CL, HG, NT), CL)
            _S1CC["cap"][conf] = n
            parts.append(f"{name} {n}")
        except Exception as e:  # noqa: BLE001
            parts.append(f"{name} ERR {str(e).splitlines()[0][:60]!r}")
    try:
        k = _a4d_get_kernel(32, 1, False, False)
        n = _s1cc_clusters(k, 256, _a4d_smem_bytes(), 16)
        _S1CC["cap"]["a4d"] = n
        parts.append(f"d-A4D-CL16x256 {n}")
    except Exception as e:  # noqa: BLE001
        parts.append(f"d-A4D ERR {str(e).splitlines()[0][:60]!r}")
    cap4 = _S1CC["cap"].get(_S1CC_CL4, 0)
    routed = [b for b in range(_S1CC_VB[0], _S1CC_VB[1] + 1) if cap4 >= 2 * b]
    print(f"[s1cc] {props.name} {props.multi_processor_count} SMs, max co-resident clusters: " + " | ".join(parts)
          + f" | needs: v16 32 (CL4/16) d32 32 (A4D) | verify sliding to CL4 for B {routed if routed else 'none'}"
          + f" ({time.time() - t0:.1f} s)", flush=True)


def _s1cc_maybe_probe(dev):
    try:
        if torch.cuda.is_current_stream_capturing():
            return
    except Exception:  # noqa: BLE001
        return
    _S1CC["done"] = True
    try:
        if _A4_IMPORT_OK:
            _s1cc_probe(dev)
    except Exception as e:  # noqa: BLE001
        _S1CC["cap"].clear()
        print(f"[s1cc] capacity probe failed ({str(e).splitlines()[0][:160]!r}); today's routes kept", flush=True)


def _s1cc_ready(page):
    if page not in _S1CC["ready"]:
        ok = True
        try:
            for pdl in (False, True):
                _a5_get_kernel(8, *_S1CC_CL4[:3], page, pdl, False, *_S1CC_CL4[3:])
        except Exception as e:  # noqa: BLE001
            print(f"[s1cc] CL4 build failed ({str(e).splitlines()[0][:160]!r}); today's route kept", flush=True)
            ok = False
        _S1CC["ready"][page] = ok
    return _S1CC["ready"][page]


_s1cc_base_kernel_fn = kernel_fn


def kernel_fn(data: Inputs, pdl=False) -> torch.Tensor:
    if not _S1CC["done"]:
        _s1cc_maybe_probe(data["qkv"].device)
    cfg = data["config"]
    B = cfg["batch"]
    if (cfg["q_len"] == 8 and cfg["window"] == 2048 and cfg["head_dim"] == 64 and cfg["num_q_heads"] == 16
            and cfg["num_kv_heads"] == 2 and _S1CC_VB[0] <= B <= _S1CC_VB[1]
            and _S1CC["cap"].get(_S1CC_CL4, 0) >= 2 * B and _s1cc_ready(cfg["page_size"])):
        return _a5_sliding(data, _S1CC_CL4, bool(pdl))
    return _s1cc_base_kernel_fn(data, pdl)
