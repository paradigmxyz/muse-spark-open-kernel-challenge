# okc: problem=muse_attention_decode

import math
from typing import TypedDict

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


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


@triton.jit
def _cos_approx(x):
    return tl.inline_asm_elementwise("cos.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _sin_approx(x):
    return tl.inline_asm_elementwise("sin.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _rope_cs(pos, T: tl.constexpr, D: tl.constexpr, R1: tl.constexpr, R2: tl.constexpr, R4: tl.constexpr,
             R8: tl.constexpr, R16: tl.constexpr):
    i2 = tl.arange(0, D // 2)
    f = tl.full([D // 2], 1.0, tl.float64)
    f = tl.where((i2 & 1) != 0, f * R1, f)
    f = tl.where((i2 & 2) != 0, f * R2, f)
    f = tl.where((i2 & 4) != 0, f * R4, f)
    f = tl.where((i2 & 8) != 0, f * R8, f)
    f = tl.where((i2 & 16) != 0, f * R16, f)
    ang = (pos.to(tl.float32)[:, None] * f.to(tl.float32)[None, :]).to(tl.float64)
    turns = libdevice.rint(ang * 0.15915494309189535)
    red = ((ang - turns * 6.283185307179586) - turns * 2.4492935982947064e-16).to(tl.float32)
    c = _cos_approx(red)
    sn = _sin_approx(red)
    return tl.reshape(tl.join(c, c), [T, D]), tl.reshape(tl.join(-sn, sn), [T, D])


@triton.jit
def _bounds(seq_ptr, b, s, WINDOW: tl.constexpr, SPLIT: tl.constexpr):
    seq = tl.load(seq_ptr + b)
    if WINDOW > 0:
        lo = tl.maximum(seq - WINDOW + 1, 0)
    else:
        lo = seq * 0
    start = lo + s * SPLIT
    end = tl.minimum(start + SPLIT, seq)
    nvalid = tl.maximum(tl.cdiv(seq - lo, SPLIT), 1)
    return seq, start, end, nvalid


@triton.jit
def _pt_rows(pt_row, pk, pv, PAGE: tl.constexpr):
    if PAGE == 1:
        return tl.load(pt_row + pk, mask=pv, other=0).to(tl.int64)
    else:
        return tl.load(pt_row + pk // PAGE, mask=pv, other=0).to(tl.int64) * PAGE + pk % PAGE


@triton.jit
def _scores(qh, k, QK8: tl.constexpr):
    if QK8:
        return tl.dot(qh, tl.trans(k))
    else:
        return tl.dot(qh, tl.trans(k.to(tl.float16)))


@triton.jit
def _online(sc, v, m_i, l_i, acc, scale):
    m_new = tl.maximum(m_i, tl.max(sc, 1))
    ms = tl.where(m_new == float("-inf"), 0.0, m_new) * scale
    p = tl.exp2(sc * scale - ms[:, None])
    alpha = tl.exp2(m_i * scale - ms)
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v.to(tl.float16))
    return m_new, l_i, acc


@triton.jit
def _gated(o, gt, D: tl.constexpr, EPS: tl.constexpr):
    orr = tl.rsqrt(tl.sum(o * o, axis=1) / D + EPS)
    return (o * orr[:, None] * tl.sigmoid(gt)).to(tl.bfloat16)


@triton.jit
def _finish(o_ptr, lse_ptr, cnt_ptr, acc, m_i, l_i, slot, s, nvalid, gt, out_ptrs, rv, v_scale,
            R: tl.constexpr, M: tl.constexpr, D: tl.constexpr, NUM_SPLITS: tl.constexpr, SCM: tl.constexpr,
            EPS: tl.constexpr, SEPARATE: tl.constexpr):
    r = tl.arange(0, M)
    d = tl.arange(0, D)
    if NUM_SPLITS == 1:
        tl.store(out_ptrs, _gated(acc / l_i[:, None] * v_scale, gt, D, EPS), mask=rv[:, None])
    else:
        l_safe = tl.where(l_i > 0, l_i, 1.0)
        prow = (slot * NUM_SPLITS + s) * R + r
        tl.store(lse_ptr + prow, tl.where(l_i > 0, m_i + tl.log2(l_safe), float("-inf")), mask=rv)
        tl.store(o_ptr + prow.to(tl.int64)[:, None] * D + d[None, :], acc / l_safe[:, None], mask=rv[:, None])
        if SEPARATE:
            return
        tl.debug_barrier()
        arrived = tl.atomic_add(cnt_ptr + slot, 1, sem="acq_rel", scope="gpu")
        if arrived == nvalid - 1:
            tl.store(cnt_ptr + slot, 0)
            sp = tl.arange(0, SCM)
            mm = tl.full([M], float("-inf"), tl.float32)
            ll = tl.zeros([M], tl.float32)
            oo = tl.zeros([M, D], tl.float32)
            for s0 in range(0, nvalid, SCM):
                ss = s0 + sp
                ok = (ss[:, None] < nvalid) & rv[None, :]
                pr = (slot * NUM_SPLITS + ss[:, None]) * R + r[None, :]
                ls = tl.load(lse_ptr + pr, mask=ok, other=float("-inf"), cache_modifier=".cg")
                po = tl.load(o_ptr + pr.to(tl.int64)[:, :, None] * D + d[None, None, :], mask=ok[:, :, None],
                             other=0.0, cache_modifier=".cg")
                m_new = tl.maximum(mm, tl.max(ls, 0))
                m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                w = tl.exp2(ls - m_safe[None, :])
                alpha = tl.exp2(mm - m_safe)
                ll = ll * alpha + tl.sum(w, 0)
                oo = oo * alpha[:, None] + tl.sum(po * w[:, :, None], 0)
                mm = m_new
            o = oo / tl.where(ll > 0, ll, 1.0)[:, None] * v_scale
            tl.store(out_ptrs, _gated(o, gt, D, EPS), mask=rv[:, None])


@triton.jit
def _attn_head(
    qkv_ptr, kc_ptr, vc_ptr, pt_ptr, seq_ptr, loc_ptr, ks_ptr, vs_ptr,
    o_ptr, lse_ptr, cnt_ptr, out_ptr,
    qkv_stride, pt_stride, qk_scale,
    HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, L: tl.constexpr, G: tl.constexpr,
    LT: tl.constexpr, LP: tl.constexpr, PAGE: tl.constexpr, WINDOW: tl.constexpr, ROPE: tl.constexpr,
    R1: tl.constexpr, R2: tl.constexpr, R4: tl.constexpr, R8: tl.constexpr, R16: tl.constexpr,
    SPLIT: tl.constexpr, BLOCK_N: tl.constexpr, NUM_SPLITS: tl.constexpr, SCM: tl.constexpr,
    EPS: tl.constexpr, SEPARATE: tl.constexpr, QK8: tl.constexpr,
):
    if SEPARATE:
        tl.extra.cuda.gdc_launch_dependents()
    s = tl.program_id(0)
    h = tl.program_id(1)
    b = tl.program_id(2)
    M: tl.constexpr = LT * G
    d = tl.arange(0, D)
    r = tl.arange(0, M)
    j = r // G
    rv = j < L
    tok = (b * L + j).to(tl.int64)
    hq_idx = h * G + r % G
    gt = tl.load(qkv_ptr + tok[:, None] * qkv_stride + (HQ + 2 * HKV) * D + hq_idx[:, None] * D + d[None, :],
                 mask=rv[:, None], other=0.0).to(tl.float32)
    jt = tl.arange(0, LT)
    gg = tl.arange(0, G)
    tv = jt < L
    qptr = (qkv_ptr + (b * L + jt).to(tl.int64)[:, None, None] * qkv_stride
            + (h * G + gg)[None, :, None] * D)
    q = tl.load(qptr + d[None, None, :], mask=tv[:, None, None], other=0.0).to(tl.float32)
    if ROPE:
        qsw = tl.load(qptr + (d ^ 1)[None, None, :], mask=tv[:, None, None], other=0.0).to(tl.float32)
    k_scale = tl.load(ks_ptr)
    v_scale = tl.load(vs_ptr)
    n = tl.arange(0, LP)
    nv = (n < L) & (s == 0)
    krow = qkv_ptr + (b * L + n).to(tl.int64)[:, None] * qkv_stride + HQ * D + h * D
    kn = tl.load(krow + d[None, :], mask=nv[:, None], other=0.0).to(tl.float32)
    if ROPE:
        knsw = tl.load(krow + (d ^ 1)[None, :], mask=nv[:, None], other=0.0).to(tl.float32)
    vn = tl.load(krow + HKV * D + d[None, :], mask=nv[:, None], other=0.0).to(tl.float32)
    rows = tl.load(loc_ptr + b * L + n, mask=nv, other=0)
    seq, start, end, nvalid = _bounds(seq_ptr, b, s, WINDOW, SPLIT)
    if (s > 0) & (start >= seq):
        return
    qr = tl.rsqrt(tl.sum(q * q, axis=2) / D + EPS)
    if ROPE:
        cq, sq = _rope_cs(seq + jt, LT, D, R1, R2, R4, R8, R16)
        q = q * cq[:, None, :] + qsw * sq[:, None, :]
    sscale = qk_scale * k_scale
    if QK8:
        qh = tl.reshape(q * qr[:, :, None], [M, D]).to(tl.float8e4nv)
        escale = sscale
    else:
        qh = tl.reshape(q * (qr * sscale)[:, :, None], [M, D]).to(tl.float16)
        escale = sscale * 0.0 + 1.0

    m_i = tl.full([M], float("-inf"), tl.float32)
    l_i = tl.zeros([M], tl.float32)
    acc = tl.zeros([M, D], tl.float32)

    if s == 0:
        kr = tl.rsqrt(tl.sum(kn * kn, axis=1) / D + EPS)
        if ROPE:
            ck, sk = _rope_cs(seq + n, LP, D, R1, R2, R4, R8, R16)
            kn = kn * ck + knsw * sk
        k8 = (kn * (kr / k_scale)[:, None]).to(tl.float8e4nv)
        v8 = (vn / v_scale).to(tl.float8e4nv)
        coff = rows[:, None] * (HKV * D) + h * D + d[None, :]
        tl.store(kc_ptr + coff, k8, mask=nv[:, None])
        tl.store(vc_ptr + coff, v8, mask=nv[:, None])
        sc = _scores(qh, k8, QK8)
        sc = tl.where((n[None, :] <= j[:, None]) & nv[None, :], sc, float("-inf"))
        m_i, l_i, acc = _online(sc, v8, m_i, l_i, acc, escale)

    kv_off = h * D + d
    pt_row = pt_ptr + b.to(tl.int64) * pt_stride
    if WINDOW > 0:
        wedge = seq + L - WINDOW
    else:
        wedge = seq * 0 - 1
    for kb in range(start, end, BLOCK_N):
        pk = kb + tl.arange(0, BLOCK_N)
        pv = pk < end
        coff = _pt_rows(pt_row, pk, pv, PAGE)[:, None] * (HKV * D) + kv_off[None, :]
        k = tl.load(kc_ptr + coff, mask=pv[:, None], other=0.0)
        sc = _scores(qh, k, QK8)
        if (kb + BLOCK_N > end) | (kb < wedge):
            mask = pv[None, :]
            if WINDOW > 0:
                mask = mask & (pk[None, :] > (seq + j - WINDOW)[:, None])
            sc = tl.where(mask, sc, float("-inf"))
        v = tl.load(vc_ptr + coff, mask=pv[:, None], other=0.0)
        m_i, l_i, acc = _online(sc, v, m_i, l_i, acc, escale)

    out_ptrs = out_ptr + tok[:, None] * (HQ * D) + hq_idx[:, None] * D + d[None, :]
    _finish(o_ptr, lse_ptr, cnt_ptr, acc, m_i * escale, l_i, b * HKV + h, s, nvalid, gt, out_ptrs, rv, v_scale,
            G * L, M, D, NUM_SPLITS, SCM, EPS, SEPARATE)


@triton.jit
def _attn_pair(
    qkv_ptr, kc_ptr, vc_ptr, pt_ptr, seq_ptr, loc_ptr, ks_ptr, vs_ptr,
    o_ptr, lse_ptr, cnt_ptr, out_ptr,
    qkv_stride, pt_stride, qk_scale,
    HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, G: tl.constexpr,
    PAGE: tl.constexpr, WINDOW: tl.constexpr, ROPE: tl.constexpr,
    R1: tl.constexpr, R2: tl.constexpr, R4: tl.constexpr, R8: tl.constexpr, R16: tl.constexpr,
    SPLIT: tl.constexpr, BLOCK_N: tl.constexpr, NUM_SPLITS: tl.constexpr, SCM: tl.constexpr,
    EPS: tl.constexpr, SEPARATE: tl.constexpr, QK8: tl.constexpr,
):
    if SEPARATE:
        tl.extra.cuda.gdc_launch_dependents()
    s = tl.program_id(0)
    hp = tl.program_id(1)
    b = tl.program_id(2)
    seq, start, end, nvalid = _bounds(seq_ptr, b, s, WINDOW, SPLIT)
    if (s > 0) & (start >= seq):
        return
    M: tl.constexpr = 2 * G
    C: tl.constexpr = 2 * D
    r = tl.arange(0, M)
    d = tl.arange(0, D)
    c = tl.arange(0, C)
    rh = r // G
    qh_idx = (2 * hp + rh) * G + r % G
    qbase = qkv_ptr + b.to(tl.int64) * qkv_stride
    gt = tl.load(qbase + (HQ + 2 * HKV) * D + qh_idx[:, None] * D + d[None, :]).to(tl.float32)
    qrow = qbase + qh_idx[:, None] * D
    q = tl.load(qrow + d[None, :]).to(tl.float32)
    qr = tl.rsqrt(tl.sum(q * q, axis=1) / D + EPS)
    if ROPE:
        qsw = tl.load(qrow + (d ^ 1)[None, :]).to(tl.float32)
        cq, sq = _rope_cs(seq + tl.arange(0, 1), 1, D, R1, R2, R4, R8, R16)
        q = q * cq + qsw * sq
    k_scale = tl.load(ks_ptr)
    v_scale = tl.load(vs_ptr)
    sscale = qk_scale * k_scale
    if QK8:
        q = (q * qr[:, None]).to(tl.float8e4nv)
        escale = sscale
    else:
        q = (q * (qr * sscale)[:, None]).to(tl.float16)
        escale = sscale * 0.0 + 1.0
    qa = tl.where((rh == 0)[:, None], q, tl.zeros_like(q))
    qb = tl.where((rh == 1)[:, None], q, tl.zeros_like(q))
    qh = tl.reshape(tl.permute(tl.join(qa, qb), (0, 2, 1)), [M, C])

    m_i = tl.full([M], float("-inf"), tl.float32)
    l_i = tl.zeros([M], tl.float32)
    acc = tl.zeros([M, C], tl.float32)

    if s == 0:
        n = tl.arange(0, 16)
        nv = n < 1
        krow = qbase + HQ * D + 2 * hp * D + n[:, None] * 0
        kn = tl.reshape(tl.load(krow + c[None, :], mask=nv[:, None], other=0.0).to(tl.float32), [16, 2, D])
        kr = tl.rsqrt(tl.sum(kn * kn, axis=2) / D + EPS)
        if ROPE:
            knsw = tl.reshape(tl.load(krow + (c ^ 1)[None, :], mask=nv[:, None], other=0.0).to(tl.float32),
                              [16, 2, D])
            kn = kn * cq[:, None, :] + knsw * sq[:, None, :]
        k8 = tl.reshape(kn * (kr / k_scale)[:, :, None], [16, C]).to(tl.float8e4nv)
        v8 = (tl.load(krow + HKV * D + c[None, :], mask=nv[:, None], other=0.0).to(tl.float32)
              / v_scale).to(tl.float8e4nv)
        coff = tl.load(loc_ptr + b) * (HKV * D) + 2 * hp * D + c[None, :] + n[:, None] * 0
        tl.store(kc_ptr + coff, k8, mask=nv[:, None])
        tl.store(vc_ptr + coff, v8, mask=nv[:, None])
        sc = tl.where(nv[None, :], _scores(qh, k8, QK8), float("-inf"))
        m_i, l_i, acc = _online(sc, v8, m_i, l_i, acc, escale)

    pt_row = pt_ptr + b.to(tl.int64) * pt_stride
    kv_off = 2 * hp * D + c
    for kb in range(start, end, BLOCK_N):
        pk = kb + tl.arange(0, BLOCK_N)
        pv = pk < end
        coff = _pt_rows(pt_row, pk, pv, PAGE)[:, None] * (HKV * D) + kv_off[None, :]
        k = tl.load(kc_ptr + coff, mask=pv[:, None], other=0.0)
        sc = _scores(qh, k, QK8)
        if kb + BLOCK_N > end:
            sc = tl.where(pv[None, :], sc, float("-inf"))
        v = tl.load(vc_ptr + coff, mask=pv[:, None], other=0.0)
        m_i, l_i, acc = _online(sc, v, m_i, l_i, acc, escale)

    diag = (c // D)[None, :] == rh[:, None]
    acc = tl.sum(tl.reshape(tl.where(diag, acc, 0.0), [M, 2, D]), axis=1)
    out_ptrs = out_ptr + b.to(tl.int64) * (HQ * D) + qh_idx[:, None] * D + d[None, :]
    _finish(o_ptr, lse_ptr, cnt_ptr, acc, m_i * escale, l_i, b * (HKV // 2) + hp, s, nvalid, gt, out_ptrs, r < M,
            v_scale, M, M, D, NUM_SPLITS, SCM, EPS, SEPARATE)


@triton.jit
def _merge_rows(o_ptr, lse_ptr, seq_ptr, qkv_ptr, vs_ptr, out_ptr, qkv_stride,
                HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, L: tl.constexpr, G: tl.constexpr,
                GROUPS: tl.constexpr, PAIR: tl.constexpr, WINDOW: tl.constexpr, SPLIT: tl.constexpr,
                NUM_SPLITS: tl.constexpr, SC: tl.constexpr, EPS: tl.constexpr, NEWSLICE: tl.constexpr = 0,
                WARM: tl.constexpr = 0):
    row = tl.program_id(0)
    slot = tl.program_id(1)
    R: tl.constexpr = 2 * G if PAIR else G * L
    b = slot // GROUPS
    grp = slot % GROUPS
    if PAIR:
        tok = b
        hq = (2 * grp + row // G) * G + row % G
    else:
        tok = b * L + row // G
        hq = grp * G + row % G
    d = tl.arange(0, D)
    gt = tl.load(qkv_ptr + tok.to(tl.int64) * qkv_stride + (HQ + 2 * HKV) * D + hq * D + d).to(tl.float32)
    seq = tl.load(seq_ptr + b)
    if WINDOW > 0:
        lo = tl.maximum(seq - WINDOW + 1, 0)
    else:
        lo = seq * 0
    nvalid = tl.cdiv(seq - lo, SPLIT) + 1 if NEWSLICE else tl.maximum(tl.cdiv(seq - lo, SPLIT), 1)
    v_scale = tl.load(vs_ptr)
    npass = tl.where(seq >= 0, 2, 3) if WARM else 1
    for it in range(0, npass):
        real = it == npass - 1
        if real:
            tl.extra.cuda.gdc_wait()
        lim = tl.where(real, nvalid, 0)
        sp = tl.arange(0, SC)
        base = slot * NUM_SPLITS * R + row
        m = tl.full([SC], float("-inf"), tl.float32)
        lsum = tl.zeros([SC], tl.float32)
        acc = tl.zeros([SC, D], tl.float32)
        for s0 in range(0, tl.maximum(lim, 1), SC):
            ss = s0 + sp
            ok = ss < lim
            pr = base + ss * R
            ls = tl.load(lse_ptr + pr, mask=ok, other=float("-inf"))
            po = tl.load(o_ptr + pr.to(tl.int64)[:, None] * D + d[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
            m_new = tl.maximum(m, ls)
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp2(m - m_safe)
            w = tl.exp2(ls - m_safe)
            lsum = lsum * alpha + w
            acc = acc * alpha[:, None] + po * w[:, None]
            m = m_new
        mx = tl.max(m, 0)
        sc = tl.exp2(m - tl.where(mx == float("-inf"), 0.0, mx))
        o = tl.sum(acc * sc[:, None], 0) / tl.maximum(tl.sum(lsum * sc, 0), 1e-30) * v_scale
        orr = tl.rsqrt(tl.sum(o * o, 0) / D + EPS)
        tl.store(out_ptr + tok.to(tl.int64) * (HQ * D) + hq * D + d, (o * orr * tl.sigmoid(gt)).to(tl.bfloat16),
                 mask=(d < D) & real)


@triton.jit
def _merge_rows_bal(o_ptr, lse_ptr, meta_ptr, qkv_ptr, vs_ptr, out_ptr, qkv_stride,
                    HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, L: tl.constexpr, G: tl.constexpr,
                    SC: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.program_id(1)
    R: tl.constexpr = G * L
    b = slot // HKV
    h = slot % HKV
    tok = b * L + row // G
    hq = h * G + row % G
    d = tl.arange(0, D)
    gt = tl.load(qkv_ptr + tok.to(tl.int64) * qkv_stride + (HQ + 2 * HKV) * D + hq * D + d).to(tl.float32)
    v_scale = tl.load(vs_ptr)
    tl.extra.cuda.gdc_wait()
    first = tl.load(meta_ptr + 2 * b)
    n = tl.load(meta_ptr + 2 * b + 1)
    sp = tl.arange(0, SC)
    m = tl.full([SC], float("-inf"), tl.float32)
    lsum = tl.zeros([SC], tl.float32)
    acc = tl.zeros([SC, D], tl.float32)
    for s0 in range(0, n, SC):
        ss = s0 + sp
        ok = ss < n
        pr = ((first + ss) * HKV + h) * R + row
        ls = tl.load(lse_ptr + pr, mask=ok, other=float("-inf"))
        ok = ok & (ls > float("-inf"))
        po = tl.load(o_ptr + pr.to(tl.int64)[:, None] * D + d[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
        m_new = tl.maximum(m, ls)
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m - m_safe)
        w = tl.exp2(ls - m_safe)
        lsum = lsum * alpha + w
        acc = acc * alpha[:, None] + po * w[:, None]
        m = m_new
    mx = tl.max(m, 0)
    sc = tl.exp2(m - tl.where(mx == float("-inf"), 0.0, mx))
    o = tl.sum(acc * sc[:, None], 0) / tl.sum(lsum * sc, 0) * v_scale
    orr = tl.rsqrt(tl.sum(o * o, 0) / D + EPS)
    tl.store(out_ptr + tok.to(tl.int64) * (HQ * D) + hq * D + d, (o * orr * tl.sigmoid(gt)).to(tl.bfloat16))


@triton.jit
def _merge_rows_bal2(o_ptr, lse_ptr, seq_ptr, qkv_ptr, vs_ptr, out_ptr, qkv_stride,
                     HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, L: tl.constexpr, G: tl.constexpr,
                     B: tl.constexpr, NCTA: tl.constexpr, SC: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.program_id(1)
    R: tl.constexpr = G * L
    b = slot // HKV
    h = slot % HKV
    tok = b * L + row // G
    hq = h * G + row % G
    d = tl.arange(0, D)
    gt = tl.load(qkv_ptr + tok.to(tl.int64) * qkv_stride + (HQ + 2 * HKV) * D + hq * D + d).to(tl.float32)
    v_scale = tl.load(vs_ptr)
    npass = tl.where(v_scale == v_scale, 2, 3)
    for it in range(0, npass):
      real = it == npass - 1
      if real:
          tl.extra.cuda.gdc_wait()
      if B == 1:
          first = 0
          n = tl.where(real, NCTA, 0)
      else:
          first = tl.load(seq_ptr + 2 * b, mask=real, other=0)
          n = tl.load(seq_ptr + 2 * b + 1, mask=real, other=0)
      sp = tl.arange(0, SC)
      m = tl.full([SC], float("-inf"), tl.float32)
      lsum = tl.zeros([SC], tl.float32)
      acc = tl.zeros([SC, D], tl.float32)
      for s0 in range(0, tl.maximum(n, 1), SC):
          ss = s0 + sp
          ok = ss < n
          pr = ((first + ss) * HKV + h) * R + row
          ls = tl.load(lse_ptr + pr, mask=ok, other=float("-inf"))
          po = tl.load(o_ptr + pr.to(tl.int64)[:, None] * D + d[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
          po = tl.where((ls > float("-inf"))[:, None], po, 0.0)
          m_new = tl.maximum(m, ls)
          m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
          alpha = tl.exp2(m - m_safe)
          w = tl.exp2(ls - m_safe)
          lsum = lsum * alpha + w
          acc = acc * alpha[:, None] + po * w[:, None]
          m = m_new
      mx = tl.max(m, 0)
      sc = tl.exp2(m - tl.where(mx == float("-inf"), 0.0, mx))
      o = tl.sum(acc * sc[:, None], 0) / tl.maximum(tl.sum(lsum * sc, 0), 1e-30) * v_scale
      orr = tl.rsqrt(tl.sum(o * o, 0) / D + EPS)
      tl.store(out_ptr + tok.to(tl.int64) * (HQ * D) + hq * D + d, (o * orr * tl.sigmoid(gt)).to(tl.bfloat16), mask=(d < D) & real)


_NUM_SMS = {}
_COUNTERS = {}
_DCNT, _DCNT_SPARE = {}, {}
_DCNT_INTS = 128 + 257 + 16 * 257


def _num_sms(device):
    if device not in _NUM_SMS:
        _NUM_SMS[device] = torch.cuda.get_device_properties(device).multi_processor_count
    return _NUM_SMS[device]


def _counters(n, device):
    buf = _COUNTERS.get(device)
    if buf is not None and buf.numel() >= n:
        return buf
    if torch.cuda.is_current_stream_capturing():
        return torch.zeros(n, dtype=torch.int32, device=device)
    buf = torch.zeros(max(n, 1 << 16), dtype=torch.int32, device=device)
    _COUNTERS[device] = buf
    return buf


def _dcnt(device):
    dk = str(device)
    key = (dk, torch.cuda.current_stream(device).cuda_stream)
    buf = _DCNT.get(key)
    if buf is not None:
        return buf
    sp = _DCNT_SPARE.get(dk)
    if not sp:
        if torch.cuda.is_current_stream_capturing():
            buf = _DCNT[key] = torch.zeros(_DCNT_INTS, dtype=torch.int32, device=device)
            return buf
        sp = _DCNT_SPARE[dk] = list(torch.zeros((64, _DCNT_INTS), dtype=torch.int32, device=device).unbind(0))
        torch.cuda.synchronize(device)
    buf = _DCNT[key] = sp.pop()
    return buf


def plan(programs_per_split, max_keys, device, waves, block_n, min_split):
    target = waves * _num_sms(device)
    num_splits = max(1, min(round(target / programs_per_split), triton.cdiv(max_keys, min_split)))
    split = triton.cdiv(triton.cdiv(max_keys, num_splits), block_n) * block_n
    return triton.cdiv(max_keys, split), split


_BASE = dict(waves=2.0, block_n=128, min_split=128, num_warps=4, num_stages=3, separate_above=32, qk8=0, pdl=1)
TUNE = {
    "pair_full": dict(_BASE),
    "pair_sliding": dict(_BASE, min_split=256),
    "pair_sliding_small": dict(_BASE, separate_above=2),
    "head_full": dict(_BASE, qk8=1, separate_above=2),
    "head_full_batched": dict(_BASE, qk8=1, separate_above=2, block_n=64, maxnreg=128, waves=4.0, num_stages=2),
    "head_sliding": dict(_BASE, qk8=1, separate_above=4),
}



_VERIFY_CPP = r"""#include <torch/extension.h>
void verify_full(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t split, int64_t num_splits, double qk_scale, int64_t hq,
torch::Tensor meta, int64_t pdl);
void set_prof(torch::Tensor buf);
void verify_merge(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor seq_lens, int64_t ctas, torch::Tensor qkv,
torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps);
bool merge_b1(torch::Tensor o_part, torch::Tensor lse_part, int64_t C, int64_t RW, torch::Tensor seq_lens, int64_t split,
torch::Tensor qkv, torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t ver);
void verify_full_dp(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta);
void verify_merge_dp(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor seq_lens, int64_t ctas, torch::Tensor qkv,
torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps);
void verify_full_dpz(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part, torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta);
void verify_merge_dpz(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor seq_lens, int64_t ctas, torch::Tensor qkv, torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps);
void verify_fullz(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part, torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta, int64_t pdl);
void verify_mergez(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor seq_lens, int64_t ctas, torch::Tensor qkv, torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps);
void verify_full_lr(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part, torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta, int64_t lr);
bool merge_b1_lr(torch::Tensor o_part, torch::Tensor lse_part, int64_t C, int64_t RW, torch::Tensor seq_lens, torch::Tensor qkv, torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t lr);
"""

_VERIFY_CUDA = r"""// (mk_Lptal)

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <mutex>                                // (mk_Lvc2s) vcb_cur's pool
#include <unordered_map>
#include <vector>

namespace {

constexpr int D = 64, HKV = 2, G = 8, L = 8, BN = 64, S = 4, PD = S - 1, NT = 128;
constexpr int ROWB = HKV * D;                    // 128-byte cache rows (both heads)
constexpr int KV_STAGE = BN * ROWB;              // 8 KB per tensor per stage
// One head's V^T in E4M3 for P.V: [72 rows][64 keys], 64-byte rows (64B swizzle): rows 0..63 = dims, row 64 = ones
// (the row sums), 65..71 = zeros. Keys within each 16 are in the order P's A fragments hold them (see trans_v).
constexpr int VT_BUF = 5120;                     // 72 x 64 = 4608 B, padded to a multiple of 1024
constexpr int OFF_K = 0, OFF_V = S * KV_STAGE, OFF_VT = 2 * S * KV_STAGE;
constexpr int SMEM = OFF_VT + HKV * 2 * VT_BUF + 1024;   // + room to align the tiles to 1024 bytes
constexpr float THR = 2.75f;                   // lazy rescale: keep a row's max until it grows by 2^THR
constexpr float PSH = 6.f;                   // P is stored as 2^PSH x its value: THR + PSH <= 8.75 keeps every code
                                                 // <= 126 (448), and the coherent tail ~2^-12 below the max stays normal
constexpr float MAGIC = 12582912.f;              // 1.5 x 2^23: a float there holds an integer in its low mantissa bits

__device__ unsigned long long g_prof[16];
#ifdef WG_PROF
#define PT(k) do { long long _t = clock64(); pacc[k] += _t - ptick; ptick = _t; } while (0)
#else
#define PT(k) do { } while (0)
#endif

// Batched verify: per request, the slices that have stored their partials [0, 64) and the merge CTAs done with them
// [64, 128); zero between calls (the last merge CTA of a request resets both).
// (mk_Ldpz) g_vcntz: a z-grid dp call's chunks, chunk z's rows at 128 z, as g_vcnt's.
// (mk_Lvc2s) both live in a block of VCB_INTS ints a (device, stream), taken by vcb_cur() at each launch and seen by
// each counting kernel as `vcb` (Params::vcb; the merges' first argument): [0, 128) g_vcnt's, [128, 4224) g_vcntz's.
// g_vcb0: the module's own block, for launches with none (one call in flight).
constexpr int VCB_INTS = 128 + 128 * 32;
__device__ int g_vcb0[VCB_INTS];
#define g_vcnt (vcb)
#define g_vcntz (vcb + 128)
struct Params {
  const __nv_bfloat16* qkv; int64_t qkv_stride;
  uint8_t* kc; uint8_t* vc;
  const int* pt; int64_t pt_stride;
  const int* seq_lens; const int64_t* cache_loc;
  const float* k_scale; const float* v_scale;
  __half* o_part; float* lse_part;            // partials: normalized rows in FP16, log2-sum-exp in FP32
  int page_shift, split, num_splits, hq, ptw;   // ptw: keys the page table can address
  uint32_t rowb;                               // 128: a cache row's bytes, as a runtime value (one IMAD.WIDE per address)
  int* meta;                                   // per request: first CTA, CTA count (for the merge)
  int* vcb = nullptr;                          // (mk_Lvc2s) this call's counter block (vcb_cur), else g_vcb0
  float qk_scale;
  int pdl;                                     // (mk_Lvwspdl) launched behind the table expansion: the producer waits for it
};
struct Params1 {                                 // (mkv1p1) verify1's parameters, first-used first: c[0x0][0x210..0x23f]
  const __nv_bfloat16* qkv; int64_t qkv_stride;    // share the memory descriptor's line (0x208)
  const int* pt; const int* seq_lens;
  int ptw; uint32_t rowb;
  int slenb, own;                                  // the deal, from the host (see mkp1)
  uint8_t* kc; uint8_t* vc;
  const float* k_scale; const float* v_scale;
  __half* o_part; float* lse_part;
  float qk_scale; int hq;
  int page_shift, split;
  const int64_t* cache_loc; int* meta;
  int64_t pt_stride; int num_splits, rdthr;      // (mk_Lv1rd) rdthr: re-deal below ceil(3 (ptw - L) / 4) cached keys
  int lr;                                        // (mk_Lql8k) LR instances: the block's real tokens (2-7); L elsewhere
};
// (mkv1p1) verify1's parameters from Params; the deal exactly as verify1_kernel computed it on the device.
static_assert(2 * BN == 128, "(mk_Lv1deal2) Pf = capk >> 7");
static Params1 mkp1(const Params& p, int nsl) {
  Params1 q;
  q.qkv = p.qkv; q.qkv_stride = p.qkv_stride; q.kc = p.kc; q.vc = p.vc; q.pt = p.pt; q.pt_stride = p.pt_stride;
  q.seq_lens = p.seq_lens; q.cache_loc = p.cache_loc; q.k_scale = p.k_scale; q.v_scale = p.v_scale;
  q.o_part = p.o_part; q.lse_part = p.lse_part; q.page_shift = p.page_shift; q.split = p.split;
  q.num_splits = p.num_splits; q.hq = p.hq; q.ptw = p.ptw; q.rowb = p.rowb; q.meta = p.meta; q.qk_scale = p.qk_scale;
  const int own = nsl >= 64 ? 1 : 0, ncs = own ? nsl - 1 : nsl;   // many slices: the new keys get a slice of their own
  const int slen = (p.ptw - L + ncs - 1) / ncs;    // from the table's capacity (see verify_full_kernel)
  q.slenb = (slen + 2 * BN - 1) / (2 * BN) * (2 * BN); q.own = own;   // (mk_robust1) whole pairs: odd block counts leave the pair path
  {                                                // (mk_Lv1deal2) the stock deal's last busy slice: a straggler?
    const int capk = p.ptw - L, r = capk % q.slenb, pairs = q.slenb / (2 * BN);
    if (ncs >= 2 && capk / (2 * BN) >= 3 && pairs >= 2 && (pairs == 2 || (r > 0 && (r + BN - 1) / BN > pairs)))
      q.own |= 2;   // its plain blocks > a slice's pairs; (mk_v1hp, b1merge) 2-pair slices always (3-pair ones run the pair
                    // path), 1-pair ones never (2 plain blocks a slice: no straggler)
  }
  // (mk_Lv1rd) re-deal below 3/4 of the capacity, and only where the request's own deal is shorter by 4+ pairs a slice
  // (seq < ncs (slenb - 512) bounds its slice at slenb - 384 after rounding): short tables keep their 1-2 pair slices
  q.rdthr = min((3 * (p.ptw - L) + 3) / 4, max(0, ncs * (q.slenb - 512)));
  q.lr = L;                                      // (mk_Lql8k)
  return q;
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// Row r of a 128-byte-row tile: 16-byte chunk c at c ^ (r & 7) (the 128B swizzle wgmma expects).
__device__ __forceinline__ int swz(int r, int byte) { return r * 128 + ((((byte >> 4) ^ (r & 7)) << 4) | (byte & 15)); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
  int n = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_async16n(uint32_t dst, const void* src, int n) {   // n of 16 bytes, zeros after
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_async16f(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
// Row r's 64-bit address: base + r * 128 in one IMAD.WIDE.U32.
// The same with the row size in a register: ptxas keeps mad.wide.u32 by a register as one IMAD.WIDE.U32 (by the constant
// 128 it splits it into a shift, a high multiply and a 64-bit add).
__device__ __forceinline__ const uint8_t* row_addr_r(const uint8_t* base, uint32_t r, uint32_t rowb) {
  uint64_t a;
  asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(a) : "r"(r), "r"(rowb), "l"(reinterpret_cast<uint64_t>(base)));
  return reinterpret_cast<const uint8_t*>(a);
}
__device__ __forceinline__ const uint8_t* row_addr(const uint8_t* base, uint32_t r) {
  uint64_t a;
  asm("mad.wide.u32 %0, %1, 128, %2;" : "=l"(a) : "r"(r), "l"(reinterpret_cast<uint64_t>(base)));
  return reinterpret_cast<const uint8_t*>(a);
}
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void cp_async_arrive(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n"
      "LAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra LAB_WAIT;\n}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void named_sync(int id) { asm volatile("bar.sync %0, 128;\n" :: "r"(id) : "memory"); }
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint32_t f32x2_to_e4m3x2(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ void e4m3x4_to_h2x2(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{ .reg .b16 a, b; mov.b32 {a, b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b; }\n"
      : "=r"(lo), "=r"(hi) : "r"(x));
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }

// wgmma shared-memory descriptor: 128-byte swizzle, 8-row groups 1024 bytes apart.
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  uint64_t d = (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;                  // leading byte offset (unused for these tile widths)
  d |= (uint64_t)(1024 >> 4) << 32;        // stride byte offset: 8 rows x 128 B
  d |= (uint64_t)1 << 62;                  // 128B swizzle
  return d;
}
// wgmma shared-memory descriptor: 64-byte swizzle (K-major E4M3 rows of 64 keys), 8-row groups 512 bytes apart.
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
  uint64_t d = (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;                  // leading byte offset (unused: a k-step's 32 bytes sit in one row)
  d |= (uint64_t)(512 >> 4) << 32;         // stride byte offset: 8 rows x 64 B
  d |= (uint64_t)2 << 62;                  // 64B swizzle
  return d;
}
// Byte b of 16-byte chunk c of row r of a 64-byte-row tile (64B swizzle: chunk c ^ ((r >> 1) & 3)).
__device__ __forceinline__ int swz64(int r, int c, int b) { return r * 64 + ((c ^ ((r >> 1) & 3)) << 4) + b; }
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ uint32_t prmt2(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r;
}
__device__ __forceinline__ uint32_t pk8(float a, float b, float c, float d) {   // bytes a, b, c, d (low to high)
  return f32x2_to_e4m3x2(a, b) | (f32x2_to_e4m3x2(c, d) << 16);
}
// P's E4M3 code for score s as a float whose low byte is the code (see softmax).
__device__ __forceinline__ float cde(float s, float a, float b) {
  float u;
  asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(u) : "f"(s), "f"(a), "f"(b));
  return fmaf(u, 128.f, MAGIC);
}
// The low bytes of four floats (codes at MAGIC), low to high.
__device__ __forceinline__ uint32_t code4(float a, float b, float c, float d) {
  return prmt2(prmt2(__float_as_uint(a), __float_as_uint(b), 0x0040), prmt2(__float_as_uint(c), __float_as_uint(d), 0x0040), 0x5410);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
// Pin wgmma register operands in program order (the compiler could otherwise move their uses across waits,
// which makes ptxas serialize every wgmma).
template <int N> __device__ __forceinline__ void reg_fence(float (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
__device__ __forceinline__ void reg_fence(uint32_t (&r)[2][4]) {
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(r[i][j]) :: "memory");
}
__device__ __forceinline__ void reg_fence(uint32_t (&r)[4][4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(r[i][j]) :: "memory");
}

#define D32(x) "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3]), "+f"(x[4]), "+f"(x[5]), "+f"(x[6]), "+f"(x[7]), \
  "+f"(x[8]), "+f"(x[9]), "+f"(x[10]), "+f"(x[11]), "+f"(x[12]), "+f"(x[13]), "+f"(x[14]), "+f"(x[15]), \
  "+f"(x[16]), "+f"(x[17]), "+f"(x[18]), "+f"(x[19]), "+f"(x[20]), "+f"(x[21]), "+f"(x[22]), "+f"(x[23]), \
  "+f"(x[24]), "+f"(x[25]), "+f"(x[26]), "+f"(x[27]), "+f"(x[28]), "+f"(x[29]), "+f"(x[30]), "+f"(x[31])

// d[32] (+)= A (64x32 E4M3, registers) * B (32x64, descriptor, K-major); accumulate iff acc != 0.
__device__ __forceinline__ void wgmma_qk(float* d, const uint32_t* a, uint64_t b, int acc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %36, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, %37, p, 1, 1;\n}\n"
      : D32(d)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(acc), "l"(b));
}
// d[32] += A (64x16 FP16, registers) * B (16x64, descriptor, MN-major: V rows of 64 dims).
__device__ __forceinline__ void wgmma_pv(float* d, const uint32_t* a, uint64_t b) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, %36, p, 1, 1, 1;\n}\n"
      : D32(d)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
#define D36(x) D32(x), "+f"(x[32]), "+f"(x[33]), "+f"(x[34]), "+f"(x[35])
// d[36] += A (64x16 FP16, registers) * B (16x72, descriptor, MN-major): V's 64 dims, then a ones column (row sums).
__device__ __forceinline__ void wgmma_pv72(float* d, const uint32_t* a, uint64_t b) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
      "{%36,%37,%38,%39}, %40, p, 1, 1, 1;\n}\n"
      : D36(d)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// d[36] += A (64x32 E4M3, registers) * B (32x72, descriptor, K-major: V^T's 64 dims, then the ones row).
__device__ __forceinline__ void wgmma_pv8(float* d, const uint32_t* a, uint64_t b) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
      "{%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
      : D36(d)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// d[4] += A (64x16 FP16, registers) * B (16x8, descriptor, K-major); B's column 0 is ones: A's row sums.
__device__ __forceinline__ void wgmma_rowsum(float* d, const uint32_t* a, uint64_t b) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}

// Masks for the two blocks that need them (fragments s[32]: n8 block j -> keys 8j + tig*2 + {0,1}, rows gid /
// gid + 8): mode 0, keys col < lim; mode 1, the block of new keys: key col valid iff col <= the row's token.
__device__ __forceinline__ void apply_mask(float* s, int mode, int lim, int tig, int tok0) {
  const int l0 = mode == 0 ? lim : tok0 + 1, l1 = mode == 0 ? lim : tok0 + 2;
#pragma unroll
  for (int j = 0; j < 8; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      int col = 8 * j + tig * 2 + (e & 1);
      if (col >= ((e >> 1) ? l1 : l0)) s[4 * j + e] = -INFINITY;
    }
}

// Softmax over one 64-key block of this warp's 16 rows, P packed as FP16 A fragments for 4 k16 steps. msc: the
// rows' running max in exponent units, raised only when a row's block max exceeds it by more than 2^THR (P then
// stays below 2^THR); o[32..35] are the row sums, rescaled with the output.
__device__ __forceinline__ void softmax(float* s, float (&o)[36], float (&msc)[2], uint32_t (&pa)[2][4], float escale) {
  float mx[2];
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    float t8[8];                           // a tree over the row's 16 values: a short dependency chain
#pragma unroll
    for (int j = 0; j < 8; ++j) t8[j] = fmaxf(s[4 * j + 2 * rh], s[4 * j + 2 * rh + 1]);
#pragma unroll
    for (int w = 4; w >= 1; w >>= 1)
#pragma unroll
      for (int j = 0; j < w; ++j) t8[j] = fmaxf(t8[j], t8[j + w]);
    mx[rh] = t8[0];
  }
  // A raise is needed only if some score of the row exceeds its max by 2^THR: check this lane's part first; the quad
  // max (shuffles) only when some lane of the warp found one (rare after the first blocks).
  if (__any_sync(0xffffffff, mx[0] * escale > msc[0] + THR || mx[1] * escale > msc[1] + THR)) {
    float t[2];
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffff, mx[rh], 1));
      mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffff, mx[rh], 2));
      t[rh] = mx[rh] * escale;
    }
    const bool n0 = t[0] > msc[0] + THR, n1 = t[1] > msc[1] + THR;
    float a0 = 1.f, a1 = 1.f;
    // The new max is rounded up to a multiple of 1/8 (so the codes' offset below is an exact integer).
    if (n0) { const float mn = ceilf(t[0] * 8.f) * 0.125f; a0 = ex2(msc[0] - mn); msc[0] = mn; }
    if (n1) { const float mn = ceilf(t[1] * 8.f) * 0.125f; a1 = ex2(msc[1] - mn); msc[1] = mn; }
#pragma unroll
    for (int j = 0; j < 9; ++j) { o[4 * j] *= a0; o[4 * j + 1] *= a0; o[4 * j + 2] *= a1; o[4 * j + 3] *= a1; }
  }
  // A fragment of k-step kk (keys 32 kk ..): register 2 hf + rh holds row gid + 8 rh, keys 32 kk + 16 hf + {2 tig, 2 tig + 1,
  // 8 + 2 tig, 9 + 2 tig} (V^T's rows hold the keys in that order): n8 blocks 4 kk + 2 hf and + 1.
  // No exponentials: P's E4M3 code is taken straight from the exponent y = s escale - msc + PSH, as round(8 y + 56)
  // (exponent field + 7 bias, then 3 mantissa bits linear in y's fraction: within one code of the rounded 2^y). As a
  // float at MAGIC the code is the low byte; negative codes (P < 2^-7, and masked keys) clamp to 0.
  // Both steps on the FMA pipe: u = sat((8 y + 56) / 128) (the clamp at 0), then u * 128 + MAGIC rounds to the code.
  const float A = escale * (8.f / 128.f);
  const float b0 = (8.f * (PSH - msc[0]) + 56.f) * (1.f / 128.f), b1 = (8.f * (PSH - msc[1]) + 56.f) * (1.f / 128.f);
#pragma unroll
  for (int kk = 0; kk < 2; ++kk)
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int ja = 4 * kk + 2 * hf, jb = ja + 1;
      pa[kk][2 * hf] = code4(cde(s[4 * ja], A, b0), cde(s[4 * ja + 1], A, b0), cde(s[4 * jb], A, b0), cde(s[4 * jb + 1], A, b0));
      pa[kk][2 * hf + 1] = code4(cde(s[4 * ja + 2], A, b1), cde(s[4 * ja + 3], A, b1), cde(s[4 * jb + 2], A, b1),
                                 cde(s[4 * jb + 3], A, b1));
    }
}

#define D16(x) "+r"(x[0]), "+r"(x[1]), "+r"(x[2]), "+r"(x[3]), "+r"(x[4]), "+r"(x[5]), "+r"(x[6]), "+r"(x[7]), \
  "+r"(x[8]), "+r"(x[9]), "+r"(x[10]), "+r"(x[11]), "+r"(x[12]), "+r"(x[13]), "+r"(x[14]), "+r"(x[15])
// d[16] (+)= A (64x32 E4M3, registers) * B (32x64, descriptor, K-major) with FP16 accumulators: register 2j + rh holds
// row gid + 8 rh, keys 8j + 2 tig, 8j + 2 tig + 1 (low, high half). Scores are RMS-normalized dot products (|S| <= 64),
// so FP16 keeps them to ~2^-11 relative, below the E4M3 code step.
__device__ __forceinline__ void wgmma_qk16(uint32_t* d, const uint32_t* a, uint64_t b, int acc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %20, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
      "{%16,%17,%18,%19}, %21, p, 1, 1;\n}\n"
      : D16(d)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(acc), "l"(b));
}
#define D16W(x) "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]), "=r"(x[4]), "=r"(x[5]), "=r"(x[6]), "=r"(x[7]), \
  "=r"(x[8]), "=r"(x[9]), "=r"(x[10]), "=r"(x[11]), "=r"(x[12]), "=r"(x[13]), "=r"(x[14]), "=r"(x[15])
// The first k-step, not accumulating: d is only written, so it is not carried from the block before (a carried
// accumulator gets register moves that make ptxas serialize the wgmmas).
__device__ __forceinline__ void wgmma_qk16w(uint32_t* d, const uint32_t* a, uint64_t b) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
      "{%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
      : D16W(d)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
__device__ __forceinline__ void reg_fence16(uint32_t (&r)[16]) {
#pragma unroll
  for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(r[i]) :: "memory");
}
__device__ __forceinline__ uint32_t hmax2u(uint32_t a, uint32_t b) {
  uint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r;
}
// P's E4M3 codes of two scores (FP16x2) as the low bytes of two FP16 halves 1024 + code: u = sat(S a + b) (the clamp at 0),
// then u * 128 + 1024 rounds to the integer code (FP16 spacing is 1 in [1024, 2048)).
__device__ __forceinline__ uint32_t cde2(uint32_t s2, uint32_t a2, uint32_t b2) {
  uint32_t u, v;
  asm("fma.rn.sat.f16x2 %0, %1, %2, %3;" : "=r"(u) : "r"(s2), "r"(a2), "r"(b2));
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(v) : "r"(u), "r"(0x58005800u), "r"(0x64006400u));   // 128, 1024
  return v;
}
__device__ __forceinline__ uint32_t h2u(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
// Masks on FP16 score registers (see apply_mask): a masked key's half becomes -inf (0xFC00).
__device__ __forceinline__ void apply_mask16(uint32_t* s, int mode, int lim, int tig, int tok0) {
  const int l0 = mode == 0 ? lim : tok0 + 1, l1 = mode == 0 ? lim : tok0 + 2;
#pragma unroll
  for (int j = 0; j < 8; ++j)
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int col = 8 * j + tig * 2, l = rh ? l1 : l0;
      uint32_t v = s[2 * j + rh];
      if (col >= l) v = (v & 0xFFFF0000u) | 0x0000FC00u;
      if (col + 1 >= l) v = (v & 0x0000FFFFu) | 0xFC000000u;
      s[2 * j + rh] = v;
    }
}
// softmax() on FP16 scores: the same lazy max (raised in FP32), codes in FP16x2, four codes per word with one byte permute.
__device__ __forceinline__ void softmax16(const uint32_t* s, float (&o)[36], float (&msc)[2], uint32_t (&pa)[2][4], float escale) {
  float mx[2];
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    uint32_t t4[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) t4[j] = hmax2u(s[2 * j + rh], s[2 * (j + 4) + rh]);
    t4[0] = hmax2u(t4[0], t4[2]); t4[1] = hmax2u(t4[1], t4[3]);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&t4[0]));
    const float2 g = __half22float2(*reinterpret_cast<const __half2*>(&t4[1]));
    mx[rh] = fmaxf(fmaxf(f.x, f.y), fmaxf(g.x, g.y));
  }
  if (__any_sync(0xffffffff, mx[0] * escale > msc[0] + THR || mx[1] * escale > msc[1] + THR)) {
    float t[2];
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffff, mx[rh], 1));
      mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffff, mx[rh], 2));
      t[rh] = mx[rh] * escale;
    }
    const bool n0 = t[0] > msc[0] + THR, n1 = t[1] > msc[1] + THR;
    float a0 = 1.f, a1 = 1.f;
    if (n0) { const float mn = ceilf(t[0] * 8.f) * 0.125f; a0 = ex2(msc[0] - mn); msc[0] = mn; }
    if (n1) { const float mn = ceilf(t[1] * 8.f) * 0.125f; a1 = ex2(msc[1] - mn); msc[1] = mn; }
#pragma unroll
    for (int j = 0; j < 9; ++j) { o[4 * j] *= a0; o[4 * j + 1] *= a0; o[4 * j + 2] *= a1; o[4 * j + 3] *= a1; }
  }
  // b = (8 (PSH - msc) + 56) / 128 is an integer over 128 (msc is a multiple of 1/8): exact in FP16.
  const float A = escale * (8.f / 128.f);
  const uint32_t a2 = h2u(A, A);
  const float b0 = (8.f * (PSH - msc[0]) + 56.f) * (1.f / 128.f), b1 = (8.f * (PSH - msc[1]) + 56.f) * (1.f / 128.f);
  const uint32_t b2[2] = {h2u(b0, b0), h2u(b1, b1)};
#pragma unroll
  for (int kk = 0; kk < 2; ++kk)
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int ja = 4 * kk + 2 * hf, jb = ja + 1;
#pragma unroll
      for (int rh = 0; rh < 2; ++rh)
        pa[kk][2 * hf + rh] = prmt2(cde2(s[2 * ja + rh], a2, b2[rh]), cde2(s[2 * jb + rh], a2, b2[rh]), 0x6420);
    }
}


constexpr float THRM = THR - 1.f / 64;             // the cached raise threshold, a little below THR (see raise_head)

// Max over a row's 16 scores of one block (registers 2 j + rh of its FP16 tile): an FP16 tree, one conversion.
__device__ __forceinline__ float rmax16(const uint32_t* s, int rh) {
  uint32_t m[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) m[j] = hmax2u(s[2 * j + rh], s[2 * (j + 4) + rh]);
  m[0] = hmax2u(m[0], m[2]); m[1] = hmax2u(m[1], m[3]);
  m[0] = hmax2u(m[0], m[1]);
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&m[0]));
  return fmaxf(f.x, f.y);
}
// One head's raise: the rows' maxima over the quad, a new max (a multiple of 1/8) where a row's max grew past msc + THR,
// the accumulators rescaled, and the cached threshold (score units) and code offsets (FP16x2) of the new max. A score at
// or below thr = (msc + THR - 1/64) / escale keeps every code <= 126, so a lane whose maxima stay at or below it needs no
// raise; a vote that fires on the margin only re-checks the exact condition here.
__device__ __forceinline__ void raise_head(float (&mx)[2], float (&o)[36], float (&msc)[2], float (&thr)[2], uint32_t (&bh)[2],
                                           float escale, float iesc) {
  float t[2];
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffff, mx[rh], 1));
    mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffff, mx[rh], 2));
    t[rh] = mx[rh] * escale;
  }
  float a[2] = {1.f, 1.f};
#pragma unroll
  for (int rh = 0; rh < 2; ++rh)
    if (t[rh] > msc[rh] + THR) {
      const float mn = ceilf(t[rh] * 8.f) * 0.125f;
      a[rh] = ex2(msc[rh] - mn);
      msc[rh] = mn;
      thr[rh] = (mn + THRM) * iesc;
      const float bb = (8.f * (PSH - mn) + 56.f) * (1.f / 128.f);   // an integer over 128: exact in FP16
      bh[rh] = h2u(bb, bb);
    }
#pragma unroll
  for (int j = 0; j < 9; ++j) { o[4 * j] *= a[0]; o[4 * j + 1] *= a[0]; o[4 * j + 2] *= a[1]; o[4 * j + 3] *= a[1]; }
}
// One block's P codes for one head (softmax16's code step with cached offsets).
__device__ __forceinline__ void codes16(const uint32_t* s, uint32_t (&pa)[2][4], uint32_t a2, const uint32_t (&bh)[2]) {
#pragma unroll
  for (int kk = 0; kk < 2; ++kk)
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int ja = 4 * kk + 2 * hf, jb = ja + 1;
#pragma unroll
      for (int rh = 0; rh < 2; ++rh)
        pa[kk][2 * hf + rh] = prmt2(cde2(s[2 * ja + rh], a2, bh[rh]), cde2(s[2 * jb + rh], a2, bh[rh]), 0x6420);
    }
}

template <int ONE, int P1, int W2 = 0>   // ONE 1: one request (its slices come from the table's capacity, see below); P1 1:
                             // pages of one row and a table stride of whole int4s (the host checks); W2 1: 33-64 requests
                             // (two a lane in the deal's scans: lane and lane + 32)
__global__ void __launch_bounds__(NT, 2) verify_full_kernel(Params p) {
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  int* const vcb = p.vcb;                       // (mk_Lvc2s v2) the call's counters (the g_vcnt macros; every launch sets it)
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);   // stays a shared-space pointer
  const uint32_t sb = smem_u32(smem);

  const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
  const int gid = lane >> 2, tig = lane & 3;
  constexpr int SEG_R = 14;
  // Batch > 1: the requests' units (cached 64-key blocks, then the block of new keys) concatenated, CTA c taking units
  // [c T / C, (c + 1) T / C): a segment per request met (lane = request in the scans).
  int s = 0, nsl = 1, b_first = 0, b_last = 0, u0 = 0, u1 = 0, myU = 0, myN = 0, mylenk = 0;
  int myU2 = 0, myN2 = 0, mylenk2 = 0;           // (W2) request lane + 32
  if (ONE) {                                     // one request: every CTA is one of its slices
    s = blockIdx.x; nsl = gridDim.x;
    if (blockIdx.x == 0 && tid == 0) { p.meta[0] = 0; p.meta[1] = gridDim.x; }
  } else {
    const int B = p.num_splits;                  // (the batch, in this mode)
    const int C = gridDim.x, c = blockIdx.x;
    mylenk = lane < B ? p.seq_lens[lane] : 0;
    myN = lane < B ? (mylenk + BN - 1) / BN + 1 : 0;
    // Positions: every request after the first starts with SEG_R phantom units (a second segment's restart costs about
    // that many blocks), so the CTA that crosses into it takes that much less real work.
    const int myR = lane > 0 && lane < B ? SEG_R : 0;
    int U = myN + myR;
    if constexpr (W2) {                          // requests 0-31 then 32-63: the second scan starts at the first's total
      mylenk2 = lane + 32 < B ? p.seq_lens[lane + 32] : 0;
      myN2 = lane + 32 < B ? (mylenk2 + BN - 1) / BN + 1 : 0;
      int U2 = myN2 + (lane + 32 < B ? SEG_R : 0);
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffff, U, off), v2 = __shfl_up_sync(0xffffffff, U2, off);
        if (lane >= off) { U += v; U2 += v2; }
      }
      U2 += __shfl_sync(0xffffffff, U, 31);
      const int T = __shfl_sync(0xffffffff, U2, 31);
      myU = U - myN;
      myU2 = U2 - myN2;
      u0 = (int)((long long)c * T / C);
      u1 = (int)((long long)(c + 1) * T / C);
      const unsigned met = __ballot_sync(0xffffffff, lane < B && myU < u1 && myU + myN > u0);
      const unsigned met2 = __ballot_sync(0xffffffff, lane + 32 < B && myU2 < u1 && myU2 + myN2 > u0);
      b_first = met ? __ffs(met) - 1 : met2 ? 31 + __ffs(met2) : 0;
      b_last = met2 ? 63 - __clz(met2) : met ? 31 - __clz(met) : -1;
    } else {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) { const int v = __shfl_up_sync(0xffffffff, U, off); if (lane >= off) U += v; }
    const int T = __shfl_sync(0xffffffff, U, 31);
    myU = U - myN;                               // the request's first real unit's position
    u0 = (int)((long long)c * T / C);
    u1 = (int)((long long)(c + 1) * T / C);
    const unsigned met = __ballot_sync(0xffffffff, lane < B && myU < u1 && myU + myN > u0);
    b_first = met ? __ffs(met) - 1 : 0;          // (none: a range of phantom units, or empty -- no segment)
    b_last = met ? 31 - __clz(met) : -1;
    }
  }
  for (int bseg = b_first; bseg <= b_last; ++bseg) {
  const int b = ONE ? 0 : bseg;
  int segU = 0, segN = 0;                        // (batch > 1) the request's first unit and its unit count
  if (!ONE) {
    if constexpr (W2) {
      segU = __shfl_sync(0xffffffff, b < 32 ? myU : myU2, b & 31);
      segN = __shfl_sync(0xffffffff, b < 32 ? myN : myN2, b & 31);
    } else {
      segU = __shfl_sync(0xffffffff, myU, b); segN = __shfl_sync(0xffffffff, myN, b);
    }
  }
  const int ua = ONE ? 0 : max(u0, segU) - segU, ub = ONE ? 0 : min(u1, segU + segN) - segU;   // units of this segment
  const bool has_new = ONE ? s == 0 : ub == segN;   // the request's last unit: its block of new keys
  const int slot = ONE ? blockIdx.x : blockIdx.x + b;   // this segment's partial slot (unique: the deal is monotonic)
  // The prologue's DRAM round trips overlap: raw query rows, seq_lens and the first page-table entries (bounded by the
  // slice and the table, not by the request's length) are all requested before anything waits on one of them.
  uint2 qraw[HKV][2][4];
#pragma unroll
  for (int h = 0; h < HKV; ++h)
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const __nv_bfloat16* row = p.qkv + (int64_t)(b * L + 2 * wi + rh) * p.qkv_stride + (h * G + gid) * D;
#pragma unroll
      for (int q4 = 0; q4 < 4; ++q4)
        qraw[h][rh][q4] = *reinterpret_cast<const uint2*>(row + (q4 >> 1) * 32 + (q4 & 1) * 16 + tig * 4);
    }
  const int seq_ld = ONE ? p.seq_lens[b] : W2 ? __shfl_sync(0xffffffff, b < 32 ? mylenk : mylenk2, b & 31)
                                             : __shfl_sync(0xffffffff, mylenk, b);
  const float k_scale = *p.k_scale, v_scale = *p.v_scale;   // here, not after the copies' asm (a memory clobber)
  // Slice 0: the block's new keys and values, thread = (token n, head hh, eighth e8) of 8 x 2 x 8, 8 dims each. Their
  // loads go out now; they are normalized, quantized and stored to the cache in the prologue, so that the loop's
  // new-key block only writes the four words below to its stage.
  const int ne8 = tid & 7, nhh = (tid >> 3) & 1, ntok = tid >> 4;
  uint4 nkk = make_uint4(0, 0, 0, 0), nvv = make_uint4(0, 0, 0, 0);
  int64_t ncrow = 0;
  if (has_new) {
    const __nv_bfloat16* krow = p.qkv + (int64_t)(b * L + ntok) * p.qkv_stride + (p.hq + nhh) * D + ne8 * 8;
    nkk = *reinterpret_cast<const uint4*>(krow);
    nvv = *reinterpret_cast<const uint4*>(krow + HKV * D);
    ncrow = p.cache_loc[b * L + ntok];
  }
  uint32_t nkq[2] = {0u, 0u}, nvq[2] = {0u, 0u};
  // With many slices, slice 0 holds only the block's new keys (it would otherwise end last) and slices 1.. split the
  // cached keys; with few, an idle slice would cost more than slice 0's extra block.
  const bool own = nsl >= 64;                    // many slices (batch 1-2): the new keys get a slice of their own
  const int ncs = own ? nsl - 1 : nsl, cs = own ? s - 1 : s;   // cached-key slices; this CTA's (-1: none)
  // One request: slices sized from the page table's capacity (the request's cached keys plus its L new ones fit in it), as
  // the decode kernels' host plan does: known before seq_lens is in, so the first page-table entries go out with it
  // instead of a round trip after it; a slice past the request's length ends up empty.
  const int slen = ONE ? (p.ptw - L + ncs - 1) / ncs : 0;
  const int slenb = (slen + BN - 1) / BN * BN;
  const int start = ONE ? (cs >= 0 ? cs * slenb : 0) : ua * BN;
  const int mylen = ONE ? (cs >= 0 ? slenb : 0) : (min(ub, segN - 1) - ua) * BN;   // keys the page-table prefetch may cover
  int nblk = 0, nb = 1, end = 0;                 // set once seq_lens is in (the lambdas below read them)

  for (int z = tid; z < HKV * 2 * 32; z += NT) {   // rows 64..71 of each V^T buffer: E4M3 ones (0x38), then zeros
    const int buf = z >> 5, w16 = z & 31;
    const uint32_t v = w16 < 4 ? 0x38383838u : 0u;
    *reinterpret_cast<uint4*>(smem + OFF_VT + buf * VT_BUF + 64 * 64 + w16 * 16) = make_uint4(v, v, v, v);
  }

  // Loads (every thread): chunk tid & 7 of rows 4 (tid >> 3) + i (i < 4) of a block, K and V: 8 cp.async per block; with
  // pages of one row a thread's 4 page-table entries are one 16-byte load.
  const int pc = tid & 7, prg = tid >> 3;
  const int* ptb = p.pt + (int64_t)b * p.pt_stride;
  const int pmask = (1 << p.page_shift) - 1;
  const bool vec = p.page_shift == 0 && (p.pt_stride & 3) == 0 && (reinterpret_cast<uintptr_t>(p.pt) & 15) == 0;   // (mk_Lptal) the base too
  const bool page1 = p.page_shift == 0;
  uint32_t doff[4];                                // this thread's chunk of its 4 rows in a stage (128B swizzle)
#pragma unroll
  for (int i = 0; i < 4; ++i) doff[i] = sb + OFF_K + swz(4 * prg + i, pc * 16);
  const uint8_t* kb = p.kc + pc * 16;
  const uint8_t* vb = p.vc + pc * 16;
  auto load_pt = [&](int j, int (&e)[4]) {
    const int key = start + j * BN + 4 * prg;
    if (j >= nblk || key >= end) { e[0] = e[1] = e[2] = e[3] = 0; return; }
    if (vec) {
      const int4 e4 = __ldg(reinterpret_cast<const int4*>(ptb + key));
      e[0] = e4.x; e[1] = e4.y; e[2] = e4.z; e[3] = e4.w;
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) e[i] = key + i < end ? __ldg(ptb + ((key + i) >> p.page_shift)) : 0;
    }
  };
  auto issue = [&](int j, const int (&e)[4]) {
    if (j < nb) {
      const int st = j % S;
      if (j == nblk) {
        // New keys and values (quantized in the prologue) into the stage.
        const int byte = nhh * D + ne8 * 8;
        *reinterpret_cast<uint2*>(smem + OFF_K + st * KV_STAGE + swz(ntok, byte)) = make_uint2(nkq[0], nkq[1]);
        *reinterpret_cast<uint2*>(smem + OFF_V + st * KV_STAGE + swz(ntok, byte)) = make_uint2(nvq[0], nvq[1]);
        for (int z = tid; z < (BN - L) * 8; z += NT)
          *reinterpret_cast<uint4*>(smem + OFF_V + st * KV_STAGE + (L * 8 + z) * 16) = make_uint4(0, 0, 0, 0);
        fence_async_smem();
      } else if (page1 && start + (j + 1) * BN <= end) {
        // Pages of one row (the entry is the row), a whole block: no bounds.
        const uint32_t so = st * KV_STAGE;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          cp_async16f(doff[i] + so, row_addr_r(kb, (uint32_t)e[i], p.rowb));
          cp_async16f(doff[i] + so + (OFF_V - OFF_K), row_addr_r(vb, (uint32_t)e[i], p.rowb));
        }
      } else {
        const uint32_t kdst = sb + OFF_K + st * KV_STAGE, vdst = sb + OFF_V + st * KV_STAGE;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int r = 4 * prg + i, key = start + j * BN + r;
          const bool ok = key < end;
          const int64_t row = ok ? ((int64_t)e[i] << p.page_shift) + (key & pmask) : 0;
          const uint32_t off = swz(r, pc * 16);
          cp_async16(kdst + off, p.kc + row * ROWB + pc * 16, ok);
          cp_async16(vdst + off, p.vc + row * ROWB + pc * 16, ok);
        }
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");   // one group per block (empty past the last)
  };

  // Page-table entries of blocks 0 .. PD (speculative: within the slice and the table), then the first PD blocks' copies
  // once seq_lens is in (bounds: key < end).
  auto load_pt0 = [&](int j, int (&e)[4]) {
    const int key = start + j * BN + 4 * prg;
    if (key >= start + mylen) { e[0] = e[1] = e[2] = e[3] = 0; return; }
    if (vec && key + 3 < p.ptw) {
      const int4 e4 = __ldg(reinterpret_cast<const int4*>(ptb + key));
      e[0] = e4.x; e[1] = e4.y; e[2] = e4.z; e[3] = e4.w;
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) e[i] = key + i < p.ptw ? __ldg(ptb + ((key + i) >> p.page_shift)) : 0;
    }
  };
  int ea[4], eb[4], ec[4];                       // page-table entries of blocks i + PD, i + PD + 1 (two iterations ahead)
  int e0[PD][4];
#pragma unroll
  for (int j = 0; j < PD; ++j) load_pt0(j, e0[j]);
  load_pt0(PD, ea);
  load_pt0(PD + 1, eb);
  const int seq = seq_ld;
  end = ONE ? (cs >= 0 ? min(start + slenb, seq) : 0) : min(start + mylen, seq);
  if (ONE && s > 0 && start >= seq) {           // a slice past the request: an empty partial (the merge reads every slice)
    if (tid < HKV * L * G) p.lse_part[(int64_t)blockIdx.x * HKV * (L * G) + tid] = -INFINITY;
    return;
  }
  nblk = end > start ? (end - start + BN - 1) / BN : 0;
  nb = nblk + (has_new ? 1 : 0);                 // the segment ends with the block of new keys if it holds it; nb >= 1

  if (has_new) {
    const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&nkk);
    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&nvv);
    float ss = 0.f;
#pragma unroll
    for (int e2 = 0; e2 < 4; ++e2) { const float2 f = __bfloat1622float2(k2[e2]); ss += f.x * f.x + f.y * f.y; }
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    ss += __shfl_xor_sync(0xffffffff, ss, 4);
    const float kr = rsqrtf(ss / D + 1e-5f) / k_scale, vi = 1.f / v_scale;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const float2 a0 = __bfloat1622float2(k2[2 * c]), a1 = __bfloat1622float2(k2[2 * c + 1]);
      const float2 b0 = __bfloat1622float2(v2[2 * c]), b1 = __bfloat1622float2(v2[2 * c + 1]);
      nkq[c] = f32x2_to_e4m3x2(a0.x * kr, a0.y * kr) | (f32x2_to_e4m3x2(a1.x * kr, a1.y * kr) << 16);
      nvq[c] = f32x2_to_e4m3x2(b0.x * vi, b0.y * vi) | (f32x2_to_e4m3x2(b1.x * vi, b1.y * vi) << 16);
    }
    const int byte = nhh * D + ne8 * 8;
    *reinterpret_cast<uint2*>(p.kc + ncrow * ROWB + byte) = make_uint2(nkq[0], nkq[1]);
    *reinterpret_cast<uint2*>(p.vc + ncrow * ROWB + byte) = make_uint2(nvq[0], nvq[1]);
  }
#pragma unroll
  for (int j = 0; j < PD; ++j) issue(j, e0[j]);
  // Queries of both KV heads as E4M3 A fragments: warp wi owns rows 16 wi + gid (+8): token 2 wi (+1), query head gid.
  const float escale = p.qk_scale * k_scale;
  uint32_t qa[HKV][2][4];
#pragma unroll
  for (int h = 0; h < HKV; ++h) {
    float x[2][16];
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
#pragma unroll
      for (int q4 = 0; q4 < 4; ++q4) {
        uint2 v = qraw[h][rh][q4];
        float2 f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.y));
        x[rh][4 * q4] = f0.x; x[rh][4 * q4 + 1] = f0.y; x[rh][4 * q4 + 2] = f1.x; x[rh][4 * q4 + 3] = f1.y;
      }
    }
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) ss += x[rh][i] * x[rh][i];
      ss += __shfl_xor_sync(0xffffffff, ss, 1);
      ss += __shfl_xor_sync(0xffffffff, ss, 2);
      float r = rsqrtf(ss / D + 1e-5f);
#pragma unroll
      for (int i = 0; i < 16; ++i) x[rh][i] *= r;
    }
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
#pragma unroll
      for (int up = 0; up < 2; ++up)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          const float* y = &x[rh][4 * (ks * 2 + up)];
          qa[h][ks][up * 2 + rh] = f32x2_to_e4m3x2(y[0], y[1]) | (f32x2_to_e4m3x2(y[2], y[3]) << 16);
        }
  }
  float o0[36], o1[36];                    // per head: P.V (32), then the row sums (columns 64.. of a 72-wide V)
#pragma unroll
  for (int i = 0; i < 36; ++i) { o0[i] = 0.f; o1[i] = 0.f; }
  float msc0[2] = {-INFINITY, -INFINITY}, msc1[2] = {-INFINITY, -INFINITY};
  uint32_t pa0[2][4], pa1[2][4];
  // The steady state's softmax: per head and row half the raise threshold in score units and the code offsets (FP16x2),
  // derived from msc at the fast loop's start and kept by raise_head.
  float thr0[2] = {-INFINITY, -INFINITY}, thr1[2] = {-INFINITY, -INFINITY};
  uint32_t bh0[2] = {0u, 0u}, bh1[2] = {0u, 0u};
  const float iesc = 1.f / (p.qk_scale * k_scale);
  const uint32_t a2c = h2u(p.qk_scale * k_scale * (8.f / 128.f), p.qk_scale * k_scale * (8.f / 128.f));
  const int tok0 = 2 * wi;

#ifdef WG_PROF
  unsigned long long pacc[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  long long ptick = clock64(), pstart = ptick;
#endif
  // V of block j -> E4M3 V^T (buffer j & 1 of each head). Warp wi transposes keys 16 wi .. + 15: ldmatrix.trans of the
  // 8x8 b16 tiles (key octets 2 wi, 2 wi + 1) x (16-byte dim chunk c) gives lane (gid, tig) bytes V[k][2 gid], V[k][2 gid + 1]
  // for keys k = 2 tig, 2 tig + 1 of each octet; byte permutes make the words (dim, keys 2 tig, 2 tig + 1, 8 + 2 tig, 9 + 2 tig),
  // which P's A fragments hold as keys 4 tig .. 4 tig + 3. Loads first (both heads), then permutes + stores per head.
  // The lane-dependent shared-memory offsets of the V loads and V^T stores, computed once and kept in registers (the
  // loop pins them with empty asm; ptxas otherwise rebuilds them from the thread index in every block, ~50 instructions).
  uint32_t lvo[4];                         // ldmatrix rows of stage 0 (see ld_v)
  {
    const int key = 16 * wi + 8 * ((lane >> 3) & 1) + (lane & 7);
#pragma unroll
    for (int cp = 0; cp < 4; ++cp) lvo[cp] = sb + OFF_V + swz(key, (2 * cp + (lane >> 4)) * 16);
  }
  // V^T word (d0 = 16 (2 cq + q) + 2 gid (+1), keys of warp wi, bytes 4 tig..): swz64's swizzle term is (wi ^ (gid & 3))
  // for every d0 (8 (2 cq + q) + gid = gid mod 4), so all 16 stores are one per-thread base plus constants.
  int stbo = OFF_VT + 128 * gid + ((wi ^ (gid & 3)) << 4) + 4 * tig;
  uint64_t kd0 = desc_sw128(sb + OFF_K), vtd0 = desc_sw64(sb + OFF_VT);
  auto ld_v = [&](int j, uint32_t (&x)[4][4]) {
    const uint32_t so = (uint32_t)((j % S) * KV_STAGE);
#pragma unroll
    for (int cp = 0; cp < 4; ++cp) ldsm_x4_t(x[cp], lvo[cp] + so);
  };
  auto st_v = [&](int j, int hv, const uint32_t (&x)[4][4]) {
    uint8_t* vt = smem + (stbo + (hv * 2 + (j & 1)) * VT_BUF);
#pragma unroll
    for (int cq = 0; cq < 2; ++cq)
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const uint32_t* r = x[2 * hv + cq];
        *reinterpret_cast<uint32_t*>(vt + 1024 * (2 * cq + q)) = prmt2(r[2 * q], r[2 * q + 1], 0x6420);
        *reinterpret_cast<uint32_t*>(vt + 1024 * (2 * cq + q) + 64) = prmt2(r[2 * q], r[2 * q + 1], 0x7531);
      }
  };
  // Block 0's V before the loop (published by the loop's first barrier).
  asm volatile("cp.async.wait_group %0;\n" :: "n"(PD - 1) : "memory");
  __syncthreads();
  {
    uint32_t x[4][4];
    ld_v(0, x);
    st_v(0, 0, x);
    st_v(0, 1, x);
  }
  fence_async_smem();
  // Q.K of block i + 1 runs while block i's softmax does: the scores of two blocks live in registers (FP16 tiles), so the
  // tensor cores' latency hides behind the softmax. No wgmma is in flight when another one is issued over registers it
  // may read: P.V of block i - 1 is retired before Q.K of block i + 1 goes out, Q.K of block i + 1 before P.V of block i.
  uint32_t sA0[16], sA1[16], sB0[16], sB1[16];
  auto qk = [&](uint32_t (&d0)[16], uint32_t (&d1)[16], int j) {
    const uint64_t kd = kd0 + (uint64_t)((j % S) * (KV_STAGE >> 4));   // the address field (addr >> 4) of stage j % S
    wg_fence();
    wgmma_qk16w(d0, qa[0][0], kd);
    wgmma_qk16(d0, qa[0][1], kd + (32 >> 4), 1);
    wgmma_qk16w(d1, qa[1][0], kd + (D >> 4));
    wgmma_qk16(d1, qa[1][1], kd + ((D + 32) >> 4), 1);
    wg_commit();
  };
  reg_fence(o0); reg_fence(o1);            // the accumulators' zeros before the first wgmma
  qk(sA0, sA1, 0);
  wg_wait<0>();
  reg_fence16(sA0); reg_fence16(sA1);
  auto step = [&](int i, uint32_t (&c0)[16], uint32_t (&c1)[16], uint32_t (&n0)[16], uint32_t (&n1)[16]) {
#pragma unroll
    for (int k = 0; k < 4; ++k) asm volatile("" : "+r"(doff[k]), "+r"(lvo[k]));
    asm volatile("" : "+l"(kb), "+l"(vb), "+r"(stbo), "+l"(kd0), "+l"(vtd0), "+l"(ptb));
    const int q = i & 1;
    asm volatile("cp.async.wait_group %0;\n" :: "n"(PD - 2) : "memory");   // block i + 1's copies (this thread's)
    fence_async_smem();                    // they and this thread's V^T words of block i, for the wgmmas after the barrier
    __syncthreads();                       // everyone's copies of block i + 1; the V^T of block i
    wg_wait<0>();                          // P.V of block i - 1 done
    reg_fence(o0); reg_fence(o1); reg_fence(pa0); reg_fence(pa1);
    qk(n0, n1, i + 1 < nb ? i + 1 : i);    // past the last block: block i's again (its stage still holds it), unused
    load_pt(i + PD + 2, ec);
    uint32_t vx[4][4];
    ld_v(i + 1, vx);                       // block i + 1's V (from its stage; harmless past the last block)
    const int lim = end - (start + i * BN);
    const int mode = i == nblk ? 1 : (lim < BN ? 0 : 2);
    if (mode != 2) { apply_mask16(c0, mode, lim, tig, tok0); apply_mask16(c1, mode, lim, tig, tok0); }
    const bool more = i + 1 < nb;
    softmax16(c0, o0, msc0, pa0, escale);
    issue(i + PD, ea);                     // stage (i + PD) % S held block i - 1: done with before this step's barrier
#pragma unroll
    for (int k = 0; k < 4; ++k) { ea[k] = eb[k]; eb[k] = ec[k]; }
    if (more) st_v(i + 1, 0, vx);
    softmax16(c1, o1, msc1, pa1, escale);
    if (more) st_v(i + 1, 1, vx);
    wg_wait<0>();                          // Q.K of block i + 1 done
    reg_fence16(n0); reg_fence16(n1);
    reg_fence(o0); reg_fence(o1); reg_fence(pa0); reg_fence(pa1);
    {
      const uint64_t vd0 = vtd0 + (uint64_t)(q * (VT_BUF >> 4)), vd1 = vtd0 + (uint64_t)((2 + q) * (VT_BUF >> 4));
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        wgmma_pv8(o0, pa0[kk], vd0 + ((kk * 32) >> 4));
        wgmma_pv8(o1, pa1[kk], vd1 + ((kk * 32) >> 4));
      }
      wg_commit();
    }
  };
  // Steady state: block i and the blocks its step copies (i + PD) and looks up (i + PD + 2) are whole cached blocks.
  const int nfullc = end > start ? (end - start) / BN : 0;
  auto stepf = [&](int i, uint32_t (&c0)[16], uint32_t (&c1)[16], uint32_t (&n0)[16], uint32_t (&n1)[16]) {
#pragma unroll
    for (int k = 0; k < 4; ++k) asm volatile("" : "+r"(doff[k]), "+r"(lvo[k]));
    asm volatile("" : "+l"(kb), "+l"(vb), "+r"(stbo), "+l"(kd0), "+l"(vtd0), "+l"(ptb));
    const int q = i & 1;
    asm volatile("cp.async.wait_group %0;\n" :: "n"(PD - 2) : "memory");   // block i + 1's copies (this thread's)
    fence_async_smem();                    // they and this thread's V^T words of block i, for the wgmmas after the barrier
    __syncthreads();                       // everyone's copies of block i + 1; the V^T of block i
    wg_wait<0>();                          // P.V of block i - 1 done
    reg_fence(o0); reg_fence(o1); reg_fence(pa0); reg_fence(pa1);
    qk(n0, n1, i + 1);
    load_pt(i + PD + 2, ec);               // (the general lookup: a plain unconditional load here ptxas sinks to the step's
                                           // end, where its DRAM latency delays the copies that need it: +5% at the H200)
    {
      const uint32_t so = ((i + PD) % S) * KV_STAGE;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        cp_async16f(doff[k] + so, row_addr_r(kb, (uint32_t)ea[k], p.rowb));
        cp_async16f(doff[k] + so + (OFF_V - OFF_K), row_addr_r(vb, (uint32_t)ea[k], p.rowb));
      }
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    uint32_t vx[4][4];
    ld_v(i + 1, vx);
    {                                      // both heads: FP16 max trees, one vote against the cached thresholds
      float mx0[2] = {rmax16(c0, 0), rmax16(c0, 1)}, mx1[2] = {rmax16(c1, 0), rmax16(c1, 1)};
      const bool r0 = mx0[0] > thr0[0] || mx0[1] > thr0[1], r1 = mx1[0] > thr1[0] || mx1[1] > thr1[1];
      if (__any_sync(0xffffffff, r0 || r1)) {
        if (__any_sync(0xffffffff, r0)) raise_head(mx0, o0, msc0, thr0, bh0, escale, iesc);
        if (__any_sync(0xffffffff, r1)) raise_head(mx1, o1, msc1, thr1, bh1, escale, iesc);
      }
    }
    codes16(c0, pa0, a2c, bh0);
#pragma unroll
    for (int k = 0; k < 4; ++k) { ea[k] = eb[k]; eb[k] = ec[k]; }
    st_v(i + 1, 0, vx);
    codes16(c1, pa1, a2c, bh1);
    st_v(i + 1, 1, vx);
    wg_wait<0>();                          // Q.K of block i + 1 done
    reg_fence16(n0); reg_fence16(n1);
    reg_fence(o0); reg_fence(o1); reg_fence(pa0); reg_fence(pa1);
    {
      const uint64_t vd0 = vtd0 + (uint64_t)(q * (VT_BUF >> 4)), vd1 = vtd0 + (uint64_t)((2 + q) * (VT_BUF >> 4));
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        wgmma_pv8(o0, pa0[kk], vd0 + ((kk * 32) >> 4));
        wgmma_pv8(o1, pa1[kk], vd1 + ((kk * 32) >> 4));
      }
      wg_commit();
    }
  };
  int i = 0;
  if (P1) {                                // (an even count: the score buffers alternate in pairs)
    const int nfast = max(0, nfullc - PD) & ~1;   // (the lookups ahead are bounds-checked: only the copies need whole blocks)
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      thr0[rh] = (msc0[rh] + THRM) * iesc; thr1[rh] = (msc1[rh] + THRM) * iesc;
      const float b0 = (8.f * (PSH - msc0[rh]) + 56.f) * (1.f / 128.f), b1 = (8.f * (PSH - msc1[rh]) + 56.f) * (1.f / 128.f);
      bh0[rh] = h2u(b0, b0); bh1[rh] = h2u(b1, b1);
    }
    while (i < nfast) {
      stepf(i, sA0, sA1, sB0, sB1);
      stepf(i + 1, sB0, sB1, sA0, sA1);
      i += 2;
    }
  }
  while (i < nb) {
    step(i, sA0, sA1, sB0, sB1);
    if (++i >= nb) break;
    step(i, sB0, sB1, sA0, sA1);
    ++i;
  }
  wg_wait<0>();
  reg_fence(o0); reg_fence(o1);
#ifdef WG_PROF
  if (tid == 0) {
    for (int k = 0; k < 10; ++k) atomicAdd(g_prof + k, pacc[k]);
    atomicAdd(g_prof + 12, (unsigned long long)(clock64() - pstart));
    atomicAdd(g_prof + 13, (unsigned long long)nb);
  }
#endif

  // Partials: rows 16 wi + gid (+8) of each head, normalized, and their log2-sum-exp.
  auto store = [&](int h, const float (&o)[36], const float (&msc)[2]) {
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      float lt = __shfl_sync(0xffffffff, o[32 + 2 * rh], lane & ~3);
      float inv = lt > 0.f ? 1.f / lt : 0.f;
      int r = 16 * wi + gid + 8 * rh;
      int64_t prow_i = ((int64_t)slot * HKV + h) * (L * G) + r;   // the segment's slot
      __half* dst = p.o_part + prow_i * D;
      // The quad transpose of verify1_kernel's epilogue: lane t stores dims 8 t .. and 8 (t + 4) .. as whole sectors.
      uint32_t hv[8];
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        const __half2 v = __floats2half2_rn(o[4 * jj + 2 * rh] * inv, o[4 * jj + 2 * rh + 1] * inv);
        hv[jj] = *reinterpret_cast<const uint32_t*>(&v);
      }
      const bool t1 = tig & 1, t2 = tig & 2;
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        uint32_t* e = hv + 4 * q;
        uint32_t x = t1 ? e[0] : e[1], y = __shfl_xor_sync(0xffffffff, x, 1);
        if (t1) e[0] = y; else e[1] = y;
        x = t1 ? e[2] : e[3]; y = __shfl_xor_sync(0xffffffff, x, 1);
        if (t1) e[2] = y; else e[3] = y;
        const uint32_t x0 = t2 ? e[0] : e[2], x1 = t2 ? e[1] : e[3];
        const uint32_t y0 = __shfl_xor_sync(0xffffffff, x0, 2), y1 = __shfl_xor_sync(0xffffffff, x1, 2);
        if (t2) { e[0] = y0; e[1] = y1; } else { e[2] = y0; e[3] = y1; }
        *reinterpret_cast<uint4*>(dst + 8 * (tig + 4 * q)) = make_uint4(e[0], e[1], e[2], e[3]);
      }
      if (tig == 0) p.lse_part[prow_i] = lt > 0.f ? msc[rh] - PSH + log2f(lt) : -INFINITY;
    }
  };
  store(0, o0, msc0);
  store(1, o1, msc1);
  if (!ONE) {                                     // the request's merge waits on this count, not on the grid
    __syncthreads();                             // (also: every warp is done with the shared memory before the next segment)
    if (tid == 0)                                // release: the CTA's partials (synced above), then the count
      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(g_vcnt + b) : "memory");
  }
  }                                              // segments
}

__device__ __forceinline__ void cp_async16h(uint32_t dst, const void* src, uint64_t pol) {   // (mkvwsl --evict)
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp_async16b(uint32_t dst, const void* src) {   // (mkvwsl --l2b)
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async16bp(uint64_t pol, uint32_t dst, const void* src) {   // (mk_Lvef)
  asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::128B [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp_async16fp(uint64_t pol, uint32_t dst, const void* src) {   // (mk_Lvef)
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp_async16p(uint64_t pol, uint32_t dst, const void* src, bool valid) {   // (mk_Lvef)
  int n = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" :: "r"(dst), "l"(src), "r"(n), "l"(pol) : "memory");
}
// ---- warp-specialized batched verify (verify_ws_kernel, mk_vws.py) ----
constexpr int WPE_N = 8;                    // the page-table entries' ring: slots of 16 row groups x 4 entries
constexpr int OFF_WSB = SMEM - 1024, OFF_WNK = OFF_WSB + 128, OFF_WPE = OFF_WNK + 2048, OFF_WQ = OFF_WPE + WPE_N * 256;
constexpr int SMEM_WS = SMEM + 128 + 2048 + WPE_N * 256 + L * HKV * 1024 + 128;   // (+ the query rows [token 8][KV head 2][1 KB], their barrier)
__device__ __forceinline__ void cp_async_zf(uint32_t dst, const void* src, int nbytes) {   // 16 bytes, those past nbytes zero
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(nbytes) : "memory");
}
// (mk_Lrob2 PT4) four page-table entries by 4-byte copies (a row start need not be 16-byte aligned), those past nbytes zero
__device__ __forceinline__ void cp_async_e4(uint32_t dst, const int* src, int nbytes) {
#pragma unroll
  for (int e = 0; e < 4; ++e)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst + 4 * e), "l"(src + e), "r"(nbytes > 4 * e ? 4 : 0) : "memory");
}
__device__ __forceinline__ void cp_async_e1(uint32_t dst, const int* src) {   // (mk_Lvpg) one page entry
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(src) : "memory");
}
// (mk_Ldpz) A z-grid dp verify call (ZG): its nr real requests in nz = ceil(nr / 8) near-equal chunks [nr z / nz,
// nr (z + 1) / nz) of <= 8 (64 virtual requests: the deal's lanes), each with its own partial slots and counter rows. The
// call's C CTAs go to the chunks in proportion to the deal's units (a virtual request's 64-key blocks + 1, SEG_R 14 before
// each but the chunk's first), at least one each. Lane z = chunk z (nz <= 32); every lane of the warp calls it. For chunk
// z (cta < 0), or the chunk holding CTA cta: z, its first CTA c0z, its CTA count cz, its first real request zlo, its
// virtual requests zb and its first partial slot zs (c0z + 64 z: a chunk's slots are cz + zb <= cz + 64).
__device__ __forceinline__ void zsts(uint32_t a, int v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
__device__ __forceinline__ int zlds(uint32_t a) { int v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory"); return v; }
template <int NKP> __device__ __forceinline__ void zsplit(const int* seq_lens, int nr, int C, int cta, int& z, int& c0z,
                                                          int& cz, int& zlo, int& zb, int& zs) {
  constexpr int PER = 64 / NKP;                  // (mk_Lvz) a chunk's real requests at most (64 virtual)
  const int lane = threadIdx.x & 31, nz = (nr + PER - 1) / PER;
  const int lo = nr * lane / nz, hi = lane < nz ? nr * (lane + 1) / nz : lo;
  int w = 0;
  if constexpr (PER <= 8) {                      // (dp) a lane sums its chunk's lengths
#pragma unroll
  for (int k = 0; k < 8; ++k) w += lo + k < hi ? (__ldg(seq_lens + lo + k) + BN - 1) / BN + 1 : 0;
  } else {                                       // (mk_Lvz) tp8: the call's units as a warp prefix, 8 x 32 requests a round;
    int run = 0, plo = 0, phi = 0;               // lane z: the prefix before its chunk's first request and through its last
    for (int r0 = 0; r0 < nr; r0 += 256) {
      int u[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) { const int r = r0 + 32 * j + lane; u[j] = r < nr ? (__ldg(seq_lens + r) + BN - 1) / BN + 1 : 0; }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int v = u[j];
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) { const int q = __shfl_up_sync(0xffffffff, v, off); if (lane >= off) v += q; }
        v += run;                                // the units through request r0 + 32 j + lane
        const int base = r0 + 32 * j;
        const int pa = __shfl_sync(0xffffffff, v, (lo - 1 - base) & 31), pb = __shfl_sync(0xffffffff, v, (hi - 1 - base) & 31);
        if (lo - 1 >= base && lo - 1 < base + 32) plo = pa;
        if (hi - 1 >= base && hi - 1 < base + 32) phi = pb;
        run = __shfl_sync(0xffffffff, v, 31);
      }
    }
    w = phi - plo;
  }
  w = hi > lo ? NKP * w + 14 * (NKP * (hi - lo) - 1) : 0;
  int wc = w;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) { const int v = __shfl_up_sync(0xffffffff, wc, off); if (lane >= off) wc += v; }
  const int W = __shfl_sync(0xffffffff, wc, 31);
  const int c0 = lane + (int)((long long)(C - nz) * (wc - w) / W);   // chunk lane's first CTA
  if (cta >= 0) z = 31 - __clz(__ballot_sync(0xffffffff, lane < nz && c0 <= cta));
  c0z = __shfl_sync(0xffffffff, c0, z);
  const int c1 = __shfl_sync(0xffffffff, c0, (z + 1) & 31);
  cz = (z + 1 < nz ? c1 : C) - c0z;
  zlo = nr * z / nz;
  zb = NKP * (nr * (z + 1) / nz - zlo);
  zs = c0z + 64 * z;
}
template <int ONE, int P1, int W2 = 0, int SRT = 0, int PT4 = 0, int PG = 0, int NKP = 1, int ZG = 0, int A64 = 0>   // (mk_Lva64) A64 1: caches past 4 GiB   // (mk_Ldpz) ZG 1: a z-grid dp call (zsplit)   // (mk_Ldpv) NKP 8: heads=dp as virtual requests   // (mk_Lvpg) PG 1: pages of 4..64 rows   // (mk_Lrob2) PT4 1: 4-byte entry copies (any stride)   // ONE 1: one request (its slices come from the table's capacity, see below); P1 1:
                             // pages of one row and a table stride of whole int4s (the host checks); W2 1: 33-64 requests
                             // (two a lane in the deal's scans: lane and lane + 32)
__global__ void __launch_bounds__(2 * NT, 2) verify_ws_kernel(Params p) {
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  int* const vcb = p.vcb;                       // (mk_Lvc2s v2) the call's counters (the g_vcnt macros; every launch sets it)
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);   // stays a shared-space pointer
  const uint32_t sb = smem_u32(smem);

  const int wg = threadIdx.x >> 7;                // 0: the consumer warpgroup (attention); 1: the producer (copies)
  const int tid = threadIdx.x & (NT - 1), lane = tid & 31, wi = tid >> 5;
  const uint32_t wsb = sb + OFF_WSB;              // mbarriers: full[S] (the producer's copies in), empty[S], new keys
  if (threadIdx.x == 0) {
#pragma unroll
    for (int s2 = 0; s2 < S; ++s2) { mbar_init(wsb + 8 * s2, NT); mbar_init(wsb + 8 * (S + s2), 4); }
    mbar_init(wsb + 16 * S, NT);
    mbar_init(sb + OFF_WQ + L * HKV * 1024, 1);   // the query rows' bulk copies (a phase a segment)
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  constexpr uint32_t OFF_Z = OFF_WQ + L * HKV * 1024 + 64;   // (mk_Ldpz) ZG: the CTA's chunk (c, C, zlo, B, zs, zz), past the
  if constexpr (ZG) {                            // query rows' barrier: worked out here, before the roles' register
    int zz, zc0, zC, zlo, zB, zs;                // budgets (the producer's 48 spill it), and read back by each role
    zsplit<NKP>(p.seq_lens, p.num_splits, gridDim.x, blockIdx.x, zz, zc0, zC, zlo, zB, zs);
    if ((threadIdx.x & 31) == 0) {               // every warp's lane 0 (the same values)
      zsts(sb + OFF_Z, blockIdx.x - zc0); zsts(sb + OFF_Z + 4, zC); zsts(sb + OFF_Z + 8, zlo);
      zsts(sb + OFF_Z + 12, zB); zsts(sb + OFF_Z + 16, zs); zsts(sb + OFF_Z + 20, zz);
    }
    __syncwarp();
  }
  // (mkwsb --cta) the CTA barrier is past each role's deal (before its segment loop): the deal does not wait for
  // thread 0's mbarrier inits
  // The roles split here, each with its own copy of the deal and the segment loop: code after a setmaxnreg must fit
  // the smaller budget if both roles run it (ptxas then ignores setmaxnreg: C7507).
  if (wg) {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 48;\n" ::: "memory");
  uint64_t kvpol_;                               // (mk_Lvef) the K / V stream: L2 evict-first
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(kvpol_));
  int gb = 0, nks = 0;                           // blocks / new-key blocks before this segment (stage parities)
  constexpr int SEG_R = 14;
  // Batch > 1: the requests' units (cached 64-key blocks, then the block of new keys) concatenated, CTA c taking units
  // [c T / C, (c + 1) T / C): a segment per request met (lane = request in the scans).
  int s = 0, nsl = 1, b_first = 0, b_last = 0, u0 = 0, u1 = 0, myU = 0, myN = 0, mylenk = 0;
  int myU2 = 0, myN2 = 0, mylenk2 = 0;           // (W2) request lane + 32
  int zc = blockIdx.x, zC = gridDim.x, zlo = 0, zB = 0, zs = 0, zz = 0;   // (mk_Ldpz) ZG: the CTA's chunk (OFF_Z)
  if constexpr (ZG) {
    zc = zlds(sb + OFF_Z); zC = zlds(sb + OFF_Z + 4); zlo = zlds(sb + OFF_Z + 8); zB = zlds(sb + OFF_Z + 12);
    zs = zlds(sb + OFF_Z + 16); zz = zlds(sb + OFF_Z + 20);
  }
  if (ONE) {                                     // one request: every CTA is one of its slices
    s = blockIdx.x; nsl = gridDim.x;
    if (blockIdx.x == 0 && tid == 0) { p.meta[0] = 0; p.meta[1] = gridDim.x; }
  } else {
    const int B = ZG ? zB : p.num_splits;        // (the batch, in this mode; (mk_Ldpz) ZG: the chunk's)
    const int C = zC, c = zc;
    mylenk = lane < B ? p.seq_lens[zlo + lane / NKP] : 0;   // (mk_Ldpv) lane = virtual request
    myN = lane < B ? (mylenk + BN - 1) / BN + 1 : 0;
    // Positions: every request after the first starts with SEG_R phantom units (a second segment's restart costs about
    // that many blocks), so the CTA that crosses into it takes that much less real work.
    const int myR = lane > 0 && lane < B ? SEG_R : 0;
    int U = myN + myR;
    if constexpr (W2) {                          // requests 0-31 then 32-63: the second scan starts at the first's total
      mylenk2 = lane + 32 < B ? p.seq_lens[zlo + (lane + 32) / NKP] : 0;
      myN2 = lane + 32 < B ? (mylenk2 + BN - 1) / BN + 1 : 0;
      int U2 = myN2 + (lane + 32 < B ? SEG_R : 0);
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffff, U, off), v2 = __shfl_up_sync(0xffffffff, U2, off);
        if (lane >= off) { U += v; U2 += v2; }
      }
      U2 += __shfl_sync(0xffffffff, U, 31);
      const int T = __shfl_sync(0xffffffff, U2, 31);
      myU = U - myN;
      myU2 = U2 - myN2;
      u0 = (int)((long long)c * T / C);
      u1 = (int)((long long)(c + 1) * T / C);
      const unsigned met = __ballot_sync(0xffffffff, lane < B && myU < u1 && myU + myN > u0);
      const unsigned met2 = __ballot_sync(0xffffffff, lane + 32 < B && myU2 < u1 && myU2 + myN2 > u0);
      b_first = met ? __ffs(met) - 1 : met2 ? 31 + __ffs(met2) : 0;
      b_last = met2 ? 63 - __clz(met2) : met ? 31 - __clz(met) : -1;
    } else {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) { const int v = __shfl_up_sync(0xffffffff, U, off); if (lane >= off) U += v; }
    const int T = __shfl_sync(0xffffffff, U, 31);
    myU = U - myN;                               // the request's first real unit's position
    u0 = (int)((double)(c * T) / (double)C);     // (mkwsd --div2) exact: integers < 2^53, a true quotient's fraction
    u1 = (int)((double)((c + 1) * T) / (double)C);   // is 0 or >= 1 / C, far above the division's rounding
    const unsigned met = __ballot_sync(0xffffffff, lane < B && myU < u1 && myU + myN > u0);
    b_first = met ? __ffs(met) - 1 : 0;          // (none: a range of phantom units, or empty -- no segment)
    b_last = met ? 31 - __clz(met) : -1;
    }
  }
  asm volatile("bar.sync 0, 256;\n" ::: "memory");   // (mkwsb --cta) thread 0's mbarrier inits, past the deal
  for (int bseg = b_first; bseg <= b_last; ++bseg) {
  const int b = ONE ? 0 : bseg;
  int segU = 0, segN = 0;                        // (batch > 1) the request's first unit and its unit count
  if (!ONE) {
    if constexpr (W2) {
      segU = __shfl_sync(0xffffffff, b < 32 ? myU : myU2, b & 31);
      segN = __shfl_sync(0xffffffff, b < 32 ? myN : myN2, b & 31);
    } else {
      segU = __shfl_sync(0xffffffff, myU, b); segN = __shfl_sync(0xffffffff, myN, b);
    }
  }
  const int ua = ONE ? 0 : max(u0, segU) - segU, ub = ONE ? 0 : min(u1, segU + segN) - segU;   // units of this segment
  const bool has_new = ONE ? s == 0 : ub == segN;   // the request's last unit: its block of new keys
  const int slot = ONE ? blockIdx.x : zs + zc + b;   // this segment's partial slot (unique: the deal is monotonic; (mk_Ldpz) zs)
  const int seq_ld = ONE ? p.seq_lens[b] : W2 ? __shfl_sync(0xffffffff, b < 32 ? mylenk : mylenk2, b & 31)
                                             : __shfl_sync(0xffffffff, mylenk, b);
  // With many slices, slice 0 holds only the block's new keys (it would otherwise end last) and slices 1.. split the
  // cached keys; with few, an idle slice would cost more than slice 0's extra block.
  const bool own = nsl >= 64;                    // many slices (batch 1-2): the new keys get a slice of their own
  const int ncs = own ? nsl - 1 : nsl, cs = own ? s - 1 : s;   // cached-key slices; this CTA's (-1: none)
  // One request: slices sized from the page table's capacity (the request's cached keys plus its L new ones fit in it), as
  // the decode kernels' host plan does: known before seq_lens is in, so the first page-table entries go out with it
  // instead of a round trip after it; a slice past the request's length ends up empty.
  const int slen = ONE ? (p.ptw - L + ncs - 1) / ncs : 0;
  const int slenb = (slen + BN - 1) / BN * BN;
  const int start = ONE ? (cs >= 0 ? cs * slenb : 0) : ua * BN;
  const int mylen = ONE ? (cs >= 0 ? slenb : 0) : (min(ub, segN - 1) - ua) * BN;   // keys the page-table prefetch may cover
  int nblk = 0, nb = 1, end = 0;
  end = min(start + mylen, seq_ld);
  nblk = end > start ? (end - start + BN - 1) / BN : 0;
  nb = nblk + (has_new ? 1 : 0);                 // the segment ends with the block of new keys if it holds it; nb >= 1
    {                                              // the producer: all four warps copy (4 rows x 8 chunks a thread)
      const int pc = tid & 7, prg = tid >> 3;
      const int* ptb = p.pt + (int64_t)((ZG ? zlds(sb + OFF_Z + 8) : 0) + b / NKP) * p.pt_stride;   // (mk_Ldpv) the real request's table row; (mk_Ldpz) zlo
      const uint8_t* kb = p.kc + 128 * (b % NKP) + pc * 16;   // (mk_Ldpv) the pair's 128 bytes of the row
      const uint8_t* vb = p.vc + 128 * (b % NKP) + pc * 16;
      // The page-table entries go 7 blocks ahead into a ring in shared memory: lane pc == 0 of each row group copies
      // its four with a cp.async, one commit group a block for every thread (a uniform count), so the loop's waits for
      // them are the cp.async.wait_group of a group long done, not a register's DRAM round trip.
      const int psh = PG ? p.page_shift : 0, pmsk = (1 << psh) - 1;   // (mk_Lvpg) PG: 2^psh rows a page, 4 <= 2^psh <= BN
      // (mkwsd --lde) block j's group at pte0 + j BN (PG: its page's entry at pte0 + j (BN >> psh)), one pinned pointer
      const int* pte0 = PG ? ptb + (start >> psh) + ((4 * prg) >> psh) : ptb + start + 4 * prg;
      asm volatile("" : "+l"(pte0));
      auto lde = [&](int j) {
        const int key = start + j * BN + 4 * prg;
        if (pc == 0 && j < nblk && key < end) {
          if constexpr (PG) cp_async_e1(sb + OFF_WPE + (j % WPE_N) * 256 + prg * 16, pte0 + j * (BN >> psh));   // (mk_Lvpg)
          else if constexpr (PT4) cp_async_e4(sb + OFF_WPE + (j % WPE_N) * 256 + prg * 16, pte0 + j * BN, min(16, 4 * (end - key)));
          else cp_async_zf(sb + OFF_WPE + (j % WPE_N) * 256 + prg * 16, pte0 + j * BN, min(16, 4 * (end - key)));
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
      };
#pragma unroll
      if (p.pdl) asm volatile("griddepcontrol.wait;\n" ::: "memory");   // (mk_Lvwspdl) the expanded table is complete past here
      for (int j = 0; j < 7; ++j) lde(j);
      int j = 0;
      {
        // Steady state (mkvwsl.py): block j whole and block j + 7's entries a whole in-range group, i.e.
        // (j + 8) BN <= end - start: no bounds, no zero fill, no second copy path in the loop.
        static_assert(S == 4 && WPE_N == 8, "the steady-state loop's stage / ring arithmetic");
        const int nhot = max(0, (end - start) / BN - 7);
        uint32_t dk[4];                            // this thread's rows' 16-byte chunk in stage 0's K tile
#pragma unroll
        for (int i = 0; i < 4; ++i) dk[i] = sb + OFF_K + swz(4 * prg + i, pc * 16);
        const int* pte = PG ? pte0 + 7 * (BN >> psh) : ptb + start + 7 * BN + 4 * prg;   // block j + 7's group (lane pc == 0 copies it)
        const uint32_t ewb = sb + OFF_WPE + prg * 16;
#pragma unroll 1
        while (j < nhot) {                       // (x_mma Lvwsu4) the 4 stages as four copies, the stage a constant: the
          switch ((gb + j) & (S - 1)) {          // switch enters the round at the block's stage, each copy checks the end
            case 0:
            {                                          // (x_mma Lvwsu4) block gb + j, its stage st == (gb + j) & 3
              const int st = 0;
              const int n = ((gb + j) & ~(S - 1)) + st;   // = gb + j, its low bits the stage
              asm volatile("cp.async.wait_group %0;\n" :: "n"(7 - 1) : "memory");   // block j's entries
              __syncwarp();
              const int4 ea = *reinterpret_cast<const int4*>(smem + OFF_WPE + (j & (WPE_N - 1)) * 256 + prg * 16);
              if (n >= 3) mbar_wait(wsb + 8 * (S + ((n - 3) & (S - 1))), ((n - 3) >> 2) & 1);   // lead of 3 blocks
              const uint32_t so = st * KV_STAGE;
              const int kq = start + j * BN + 4 * prg;   // (mk_Lvpg) the group's first key: its rows in the entry's page
              const int er[4] = {PG ? (ea.x << psh) | (kq & pmsk) : ea.x, PG ? (ea.x << psh) | ((kq + 1) & pmsk) : ea.y,
                                 PG ? (ea.x << psh) | ((kq + 2) & pmsk) : ea.z, PG ? (ea.x << psh) | ((kq + 3) & pmsk) : ea.w};
            #pragma unroll
              for (int i = 0; i < 4; ++i) {
            if constexpr (!A64) {
                const uint32_t off = (uint32_t)er[i] * (uint32_t)(ROWB * NKP) + (uint32_t)(pc * 16 + 128 * (b % NKP));   // (mk_Ldpv)   // < 4 GB: rows < 2^25
                cp_async16bp(kvpol_, dk[i] + so, p.kc + off);
                cp_async16bp(kvpol_, dk[i] + so + (OFF_V - OFF_K), p.vc + off);
            } else {   // (mk_Lva64) caches past 4 GiB: 64-bit row addresses
                cp_async16bp(kvpol_, dk[i] + so, row_addr_r(kb, (uint32_t)er[i], p.rowb));
                cp_async16bp(kvpol_, dk[i] + so + (OFF_V - OFF_K), row_addr_r(vb, (uint32_t)er[i], p.rowb));
            }
              }
              cp_async_arrive(wsb + 8 * st);           // full[st] once this thread's copies are in
              if (pc == 0) {
                if constexpr (PG) cp_async_e1(ewb + ((j + 7) & (WPE_N - 1)) * 256, pte);   // (mk_Lvpg)
                else if constexpr (PT4) cp_async_e4(ewb + ((j + 7) & (WPE_N - 1)) * 256, pte, 16);   // (mk_Lrob2 PT4)
                else cp_async16f(ewb + ((j + 7) & (WPE_N - 1)) * 256, pte);
              }
              pte += PG ? (BN >> psh) : BN;
              asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
            if (++j >= nhot) break;
            case 1:
            {                                          // (x_mma Lvwsu4) block gb + j, its stage st == (gb + j) & 3
              const int st = 1;
              const int n = ((gb + j) & ~(S - 1)) + st;   // = gb + j, its low bits the stage
              asm volatile("cp.async.wait_group %0;\n" :: "n"(7 - 1) : "memory");   // block j's entries
              __syncwarp();
              const int4 ea = *reinterpret_cast<const int4*>(smem + OFF_WPE + (j & (WPE_N - 1)) * 256 + prg * 16);
              if (n >= 3) mbar_wait(wsb + 8 * (S + ((n - 3) & (S - 1))), ((n - 3) >> 2) & 1);   // lead of 3 blocks
              const uint32_t so = st * KV_STAGE;
              const int kq = start + j * BN + 4 * prg;   // (mk_Lvpg) the group's first key: its rows in the entry's page
              const int er[4] = {PG ? (ea.x << psh) | (kq & pmsk) : ea.x, PG ? (ea.x << psh) | ((kq + 1) & pmsk) : ea.y,
                                 PG ? (ea.x << psh) | ((kq + 2) & pmsk) : ea.z, PG ? (ea.x << psh) | ((kq + 3) & pmsk) : ea.w};
            #pragma unroll
              for (int i = 0; i < 4; ++i) {
            if constexpr (!A64) {
                const uint32_t off = (uint32_t)er[i] * (uint32_t)(ROWB * NKP) + (uint32_t)(pc * 16 + 128 * (b % NKP));   // (mk_Ldpv)   // < 4 GB: rows < 2^25
                cp_async16bp(kvpol_, dk[i] + so, p.kc + off);
                cp_async16bp(kvpol_, dk[i] + so + (OFF_V - OFF_K), p.vc + off);
            } else {   // (mk_Lva64) caches past 4 GiB: 64-bit row addresses
                cp_async16bp(kvpol_, dk[i] + so, row_addr_r(kb, (uint32_t)er[i], p.rowb));
                cp_async16bp(kvpol_, dk[i] + so + (OFF_V - OFF_K), row_addr_r(vb, (uint32_t)er[i], p.rowb));
            }
              }
              cp_async_arrive(wsb + 8 * st);           // full[st] once this thread's copies are in
              if (pc == 0) {
                if constexpr (PG) cp_async_e1(ewb + ((j + 7) & (WPE_N - 1)) * 256, pte);   // (mk_Lvpg)
                else if constexpr (PT4) cp_async_e4(ewb + ((j + 7) & (WPE_N - 1)) * 256, pte, 16);   // (mk_Lrob2 PT4)
                else cp_async16f(ewb + ((j + 7) & (WPE_N - 1)) * 256, pte);
              }
              pte += PG ? (BN >> psh) : BN;
              asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
            if (++j >= nhot) break;
            case 2:
            {                                          // (x_mma Lvwsu4) block gb + j, its stage st == (gb + j) & 3
              const int st = 2;
              const int n = ((gb + j) & ~(S - 1)) + st;   // = gb + j, its low bits the stage
              asm volatile("cp.async.wait_group %0;\n" :: "n"(7 - 1) : "memory");   // block j's entries
              __syncwarp();
              const int4 ea = *reinterpret_cast<const int4*>(smem + OFF_WPE + (j & (WPE_N - 1)) * 256 + prg * 16);
              if (n >= 3) mbar_wait(wsb + 8 * (S + ((n - 3) & (S - 1))), ((n - 3) >> 2) & 1);   // lead of 3 blocks
              const uint32_t so = st * KV_STAGE;
              const int kq = start + j * BN + 4 * prg;   // (mk_Lvpg) the group's first key: its rows in the entry's page
              const int er[4] = {PG ? (ea.x << psh) | (kq & pmsk) : ea.x, PG ? (ea.x << psh) | ((kq + 1) & pmsk) : ea.y,
                                 PG ? (ea.x << psh) | ((kq + 2) & pmsk) : ea.z, PG ? (ea.x << psh) | ((kq + 3) & pmsk) : ea.w};
            #pragma unroll
              for (int i = 0; i < 4; ++i) {
            if constexpr (!A64) {
                const uint32_t off = (uint32_t)er[i] * (uint32_t)(ROWB * NKP) + (uint32_t)(pc * 16 + 128 * (b % NKP));   // (mk_Ldpv)   // < 4 GB: rows < 2^25
                cp_async16bp(kvpol_, dk[i] + so, p.kc + off);
                cp_async16bp(kvpol_, dk[i] + so + (OFF_V - OFF_K), p.vc + off);
            } else {   // (mk_Lva64) caches past 4 GiB: 64-bit row addresses
                cp_async16bp(kvpol_, dk[i] + so, row_addr_r(kb, (uint32_t)er[i], p.rowb));
                cp_async16bp(kvpol_, dk[i] + so + (OFF_V - OFF_K), row_addr_r(vb, (uint32_t)er[i], p.rowb));
            }
              }
              cp_async_arrive(wsb + 8 * st);           // full[st] once this thread's copies are in
              if (pc == 0) {
                if constexpr (PG) cp_async_e1(ewb + ((j + 7) & (WPE_N - 1)) * 256, pte);   // (mk_Lvpg)
                else if constexpr (PT4) cp_async_e4(ewb + ((j + 7) & (WPE_N - 1)) * 256, pte, 16);   // (mk_Lrob2 PT4)
                else cp_async16f(ewb + ((j + 7) & (WPE_N - 1)) * 256, pte);
              }
              pte += PG ? (BN >> psh) : BN;
              asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
            if (++j >= nhot) break;
            default:
            {                                          // (x_mma Lvwsu4) block gb + j, its stage st == (gb + j) & 3
              const int st = 3;
              const int n = ((gb + j) & ~(S - 1)) + st;   // = gb + j, its low bits the stage
              asm volatile("cp.async.wait_group %0;\n" :: "n"(7 - 1) : "memory");   // block j's entries
              __syncwarp();
              const int4 ea = *reinterpret_cast<const int4*>(smem + OFF_WPE + (j & (WPE_N - 1)) * 256 + prg * 16);
              if (n >= 3) mbar_wait(wsb + 8 * (S + ((n - 3) & (S - 1))), ((n - 3) >> 2) & 1);   // lead of 3 blocks
              const uint32_t so = st * KV_STAGE;
              const int kq = start + j * BN + 4 * prg;   // (mk_Lvpg) the group's first key: its rows in the entry's page
              const int er[4] = {PG ? (ea.x << psh) | (kq & pmsk) : ea.x, PG ? (ea.x << psh) | ((kq + 1) & pmsk) : ea.y,
                                 PG ? (ea.x << psh) | ((kq + 2) & pmsk) : ea.z, PG ? (ea.x << psh) | ((kq + 3) & pmsk) : ea.w};
            #pragma unroll
              for (int i = 0; i < 4; ++i) {
            if constexpr (!A64) {
                const uint32_t off = (uint32_t)er[i] * (uint32_t)(ROWB * NKP) + (uint32_t)(pc * 16 + 128 * (b % NKP));   // (mk_Ldpv)   // < 4 GB: rows < 2^25
                cp_async16bp(kvpol_, dk[i] + so, p.kc + off);
                cp_async16bp(kvpol_, dk[i] + so + (OFF_V - OFF_K), p.vc + off);
            } else {   // (mk_Lva64) caches past 4 GiB: 64-bit row addresses
                cp_async16bp(kvpol_, dk[i] + so, row_addr_r(kb, (uint32_t)er[i], p.rowb));
                cp_async16bp(kvpol_, dk[i] + so + (OFF_V - OFF_K), row_addr_r(vb, (uint32_t)er[i], p.rowb));
            }
              }
              cp_async_arrive(wsb + 8 * st);           // full[st] once this thread's copies are in
              if (pc == 0) {
                if constexpr (PG) cp_async_e1(ewb + ((j + 7) & (WPE_N - 1)) * 256, pte);   // (mk_Lvpg)
                else if constexpr (PT4) cp_async_e4(ewb + ((j + 7) & (WPE_N - 1)) * 256, pte, 16);   // (mk_Lrob2 PT4)
                else cp_async16f(ewb + ((j + 7) & (WPE_N - 1)) * 256, pte);
              }
              pte += PG ? (BN >> psh) : BN;
              asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
            ++j;
          }
        }
      }
#pragma unroll 1
      for (; j < nb; ++j) {
        const int n = gb + j, st = n % S;
        if (j < nblk) {
          asm volatile("cp.async.wait_group %0;\n" :: "n"(7 - 1) : "memory");   // block j's entries (and the copies 7 blocks back)
          __syncwarp();                            // (the row group's lane 0 copied them)
          const int4 ea = *reinterpret_cast<const int4*>(smem + OFF_WPE + (j % WPE_N) * 256 + prg * 16);
          if (n >= 3) mbar_wait(wsb + 8 * (S + (n - 3) % S), ((n - 3) / S) & 1);   // block n - 3 released: a lead of 3 blocks
          const bool whole = start + (j + 1) * BN <= end;
          const uint32_t kst = sb + OFF_K + st * KV_STAGE;
          const int kq = start + j * BN + 4 * prg;   // (mk_Lvpg) the group's first key: its rows in the entry's page
          const int er[4] = {PG ? (ea.x << psh) | (kq & pmsk) : ea.x, PG ? (ea.x << psh) | ((kq + 1) & pmsk) : ea.y,
                             PG ? (ea.x << psh) | ((kq + 2) & pmsk) : ea.z, PG ? (ea.x << psh) | ((kq + 3) & pmsk) : ea.w};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int r = 4 * prg + i;
            const uint32_t dst = kst + swz(r, pc * 16), row = (uint32_t)er[i];
            if (whole) {
              cp_async16fp(kvpol_, dst, row_addr_r(kb, row, p.rowb));
              cp_async16fp(kvpol_, dst + (OFF_V - OFF_K), row_addr_r(vb, row, p.rowb));
            } else {
              const bool ok = start + j * BN + r < end;
              cp_async16p(kvpol_, dst, p.kc + (int64_t)(ok ? row : 0u) * (ROWB * NKP) + 128 * (b % NKP) + pc * 16, ok);   // (mk_Ldpv)
              cp_async16p(kvpol_, dst + (OFF_V - OFF_K), p.vc + (int64_t)(ok ? row : 0u) * (ROWB * NKP) + 128 * (b % NKP) + pc * 16, ok);
            }
          }
          cp_async_arrive(wsb + 8 * st);           // full[st] once this thread's copies are in
        } else {                                   // the block of new keys: the consumer's staging, the rest of V zero
          if (n >= S) mbar_wait(wsb + 8 * (S + st), ((n / S) - 1) & 1);
          mbar_wait(wsb + 16 * S, nks & 1);
          const int t = tid >> 4, byte = ((tid >> 3) & 1) * D + (tid & 7) * 8;
          *reinterpret_cast<uint2*>(smem + OFF_K + st * KV_STAGE + swz(t, byte)) = *reinterpret_cast<const uint2*>(smem + OFF_WNK + 8 * tid);
          *reinterpret_cast<uint2*>(smem + OFF_V + st * KV_STAGE + swz(t, byte)) = *reinterpret_cast<const uint2*>(smem + OFF_WNK + 1024 + 8 * tid);
          for (int z = tid; z < (BN - L) * 8; z += NT)
            *reinterpret_cast<uint4*>(smem + OFF_V + st * KV_STAGE + (L * 8 + z) * 16) = make_uint4(0, 0, 0, 0);
          fence_async_smem();
          mbar_arrive(wsb + 8 * st);
        }
        lde(j + 7);
      }
    }
  gb += nb; nks += has_new ? 1 : 0;
  }                                              // segments
  asm volatile("cp.async.wait_all;\n" ::: "memory");   // (its copies' destinations outlive it anyway)
  } else {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 208;\n" ::: "memory");
  const int gid = lane >> 2, tig = lane & 3;
  int gb = 0, nks = 0;                           // blocks / new-key blocks before this segment (stage parities)
  constexpr int SEG_R = 14;
  // Batch > 1: the requests' units (cached 64-key blocks, then the block of new keys) concatenated, CTA c taking units
  // [c T / C, (c + 1) T / C): a segment per request met (lane = request in the scans).
  int s = 0, nsl = 1, b_first = 0, b_last = 0, u0 = 0, u1 = 0, myU = 0, myN = 0, mylenk = 0;
  int myU2 = 0, myN2 = 0, mylenk2 = 0;           // (W2) request lane + 32
  int zc = blockIdx.x, zC = gridDim.x, zlo = 0, zB = 0, zs = 0, zz = 0;   // (mk_Ldpz) ZG: the CTA's chunk (OFF_Z)
  if constexpr (ZG) {
    zc = zlds(sb + OFF_Z); zC = zlds(sb + OFF_Z + 4); zlo = zlds(sb + OFF_Z + 8); zB = zlds(sb + OFF_Z + 12);
    zs = zlds(sb + OFF_Z + 16); zz = zlds(sb + OFF_Z + 20);
  }
  if (ONE) {                                     // one request: every CTA is one of its slices
    s = blockIdx.x; nsl = gridDim.x;
    if (blockIdx.x == 0 && tid == 0) { p.meta[0] = 0; p.meta[1] = gridDim.x; }
  } else {
    const int B = ZG ? zB : p.num_splits;        // (the batch, in this mode; (mk_Ldpz) ZG: the chunk's)
    const int C = zC, c = zc;
    mylenk = lane < B ? p.seq_lens[zlo + lane / NKP] : 0;   // (mk_Ldpv) lane = virtual request
    myN = lane < B ? (mylenk + BN - 1) / BN + 1 : 0;
    // Positions: every request after the first starts with SEG_R phantom units (a second segment's restart costs about
    // that many blocks), so the CTA that crosses into it takes that much less real work.
    const int myR = lane > 0 && lane < B ? SEG_R : 0;
    int U = myN + myR;
    if constexpr (W2) {                          // requests 0-31 then 32-63: the second scan starts at the first's total
      mylenk2 = lane + 32 < B ? p.seq_lens[zlo + (lane + 32) / NKP] : 0;
      myN2 = lane + 32 < B ? (mylenk2 + BN - 1) / BN + 1 : 0;
      int U2 = myN2 + (lane + 32 < B ? SEG_R : 0);
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffff, U, off), v2 = __shfl_up_sync(0xffffffff, U2, off);
        if (lane >= off) { U += v; U2 += v2; }
      }
      U2 += __shfl_sync(0xffffffff, U, 31);
      const int T = __shfl_sync(0xffffffff, U2, 31);
      myU = U - myN;
      myU2 = U2 - myN2;
      u0 = (int)((long long)c * T / C);
      u1 = (int)((long long)(c + 1) * T / C);
      const unsigned met = __ballot_sync(0xffffffff, lane < B && myU < u1 && myU + myN > u0);
      const unsigned met2 = __ballot_sync(0xffffffff, lane + 32 < B && myU2 < u1 && myU2 + myN2 > u0);
      b_first = met ? __ffs(met) - 1 : met2 ? 31 + __ffs(met2) : 0;
      b_last = met2 ? 63 - __clz(met2) : met ? 31 - __clz(met) : -1;
    } else {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) { const int v = __shfl_up_sync(0xffffffff, U, off); if (lane >= off) U += v; }
    const int T = __shfl_sync(0xffffffff, U, 31);
    myU = U - myN;                               // the request's first real unit's position
    u0 = (int)((double)(c * T) / (double)C);     // (mkwsd --div2) exact: integers < 2^53, a true quotient's fraction
    u1 = (int)((double)((c + 1) * T) / (double)C);   // is 0 or >= 1 / C, far above the division's rounding
    const unsigned met = __ballot_sync(0xffffffff, lane < B && myU < u1 && myU + myN > u0);
    b_first = met ? __ffs(met) - 1 : 0;          // (none: a range of phantom units, or empty -- no segment)
    b_last = met ? 31 - __clz(met) : -1;
    }
  }
  asm volatile("bar.sync 0, 256;\n" ::: "memory");   // (mkwsb --cta) thread 0's mbarrier inits, past the deal
  for (int bseg = b_first; bseg <= b_last; ++bseg) {
  const int b = ONE ? 0 : bseg;
  int segU = 0, segN = 0;                        // (batch > 1) the request's first unit and its unit count
  if (!ONE) {
    if constexpr (W2) {
      segU = __shfl_sync(0xffffffff, b < 32 ? myU : myU2, b & 31);
      segN = __shfl_sync(0xffffffff, b < 32 ? myN : myN2, b & 31);
    } else {
      segU = __shfl_sync(0xffffffff, myU, b); segN = __shfl_sync(0xffffffff, myN, b);
    }
  }
  const int ua = ONE ? 0 : max(u0, segU) - segU, ub = ONE ? 0 : min(u1, segU + segN) - segU;   // units of this segment
  const bool has_new = ONE ? s == 0 : ub == segN;   // the request's last unit: its block of new keys
  const int slot = ONE ? blockIdx.x : zs + zc + b;   // this segment's partial slot (unique: the deal is monotonic; (mk_Ldpz) zs)
  const int seq_ld = ONE ? p.seq_lens[b] : W2 ? __shfl_sync(0xffffffff, b < 32 ? mylenk : mylenk2, b & 31)
                                             : __shfl_sync(0xffffffff, mylenk, b);
  // With many slices, slice 0 holds only the block's new keys (it would otherwise end last) and slices 1.. split the
  // cached keys; with few, an idle slice would cost more than slice 0's extra block.
  const bool own = nsl >= 64;                    // many slices (batch 1-2): the new keys get a slice of their own
  const int ncs = own ? nsl - 1 : nsl, cs = own ? s - 1 : s;   // cached-key slices; this CTA's (-1: none)
  // One request: slices sized from the page table's capacity (the request's cached keys plus its L new ones fit in it), as
  // the decode kernels' host plan does: known before seq_lens is in, so the first page-table entries go out with it
  // instead of a round trip after it; a slice past the request's length ends up empty.
  const int slen = ONE ? (p.ptw - L + ncs - 1) / ncs : 0;
  const int slenb = (slen + BN - 1) / BN * BN;
  const int start = ONE ? (cs >= 0 ? cs * slenb : 0) : ua * BN;
  const int mylen = ONE ? (cs >= 0 ? slenb : 0) : (min(ub, segN - 1) - ua) * BN;   // keys the page-table prefetch may cover
  int nblk = 0, nb = 1, end = 0;
  end = min(start + mylen, seq_ld);
  nblk = end > start ? (end - start + BN - 1) / BN : 0;
  nb = nblk + (has_new ? 1 : 0);                 // the segment ends with the block of new keys if it holds it; nb >= 1
  // The prologue's DRAM round trips overlap: raw query rows, seq_lens and the first page-table entries (bounded by the
  // slice and the table, not by the request's length) are all requested before anything waits on one of them.
  // The query rows by bulk copies: thread t < 16 copies token t >> 1, KV head t & 1 (1 KB) into OFF_WQ.
  const uint32_t wqb = sb + OFF_WQ + L * HKV * 1024;
  if (tid == 0)
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(wqb), "r"((uint32_t)(L * HKV * 1024)) : "memory");
  __syncwarp();
  if (tid < L * HKV)
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 1024, [%2];\n"
                 :: "r"(sb + OFF_WQ + tid * 1024), "l"(p.qkv + (int64_t)((zlo + b / NKP) * L + (tid >> 1)) * p.qkv_stride + (2 * (b % NKP) + (tid & 1)) * G * D),   // (mk_Ldpv) the pair's heads
                    "r"(wqb) : "memory");
  const float k_scale = *p.k_scale, v_scale = *p.v_scale;   // here, not after the copies' asm (a memory clobber)
  // Slice 0: the block's new keys and values, thread = (token n, head hh, eighth e8) of 8 x 2 x 8, 8 dims each. Their
  // loads go out now; they are normalized, quantized and stored to the cache in the prologue, so that the loop's
  // new-key block only writes the four words below to its stage.
  const int ne8 = tid & 7, nhh = (tid >> 3) & 1, ntok = tid >> 4;
  uint4 nkk = make_uint4(0, 0, 0, 0), nvv = make_uint4(0, 0, 0, 0);
  int64_t ncrow = 0;
  if (has_new) {
    const __nv_bfloat16* krow = p.qkv + (int64_t)((zlo + b / NKP) * L + ntok) * p.qkv_stride + (p.hq + 2 * (b % NKP) + nhh) * D + ne8 * 8;   // (mk_Ldpv)
    nkk = *reinterpret_cast<const uint4*>(krow);
    nvv = *reinterpret_cast<const uint4*>(krow + HKV * NKP * D);   // (mk_Ldpv) all KV heads' k columns
    ncrow = p.cache_loc[(zlo + b / NKP) * L + ntok];
  }
  uint32_t nkq[2] = {0u, 0u}, nvq[2] = {0u, 0u};
  for (int z = tid; z < HKV * 2 * 32; z += NT) {   // rows 64..71 of each V^T buffer: E4M3 ones (0x38), then zeros
    const int buf = z >> 5, w16 = z & 31;
    const uint32_t v = w16 < 4 ? 0x38383838u : 0u;
    *reinterpret_cast<uint4*>(smem + OFF_VT + buf * VT_BUF + 64 * 64 + w16 * 16) = make_uint4(v, v, v, v);
  }

  if (has_new) {
    const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&nkk);
    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&nvv);
    float ss = 0.f;
#pragma unroll
    for (int e2 = 0; e2 < 4; ++e2) { const float2 f = __bfloat1622float2(k2[e2]); ss += f.x * f.x + f.y * f.y; }
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    ss += __shfl_xor_sync(0xffffffff, ss, 4);
    const float kr = rsqrtf(ss / D + 1e-5f) / k_scale, vi = 1.f / v_scale;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const float2 a0 = __bfloat1622float2(k2[2 * c]), a1 = __bfloat1622float2(k2[2 * c + 1]);
      const float2 b0 = __bfloat1622float2(v2[2 * c]), b1 = __bfloat1622float2(v2[2 * c + 1]);
      nkq[c] = f32x2_to_e4m3x2(a0.x * kr, a0.y * kr) | (f32x2_to_e4m3x2(a1.x * kr, a1.y * kr) << 16);
      nvq[c] = f32x2_to_e4m3x2(b0.x * vi, b0.y * vi) | (f32x2_to_e4m3x2(b1.x * vi, b1.y * vi) << 16);
    }
    const int byte = nhh * D + ne8 * 8;
    *reinterpret_cast<uint2*>(p.kc + ncrow * (ROWB * NKP) + 128 * (b % NKP) + byte) = make_uint2(nkq[0], nkq[1]);   // (mk_Ldpv)
    *reinterpret_cast<uint2*>(p.vc + ncrow * (ROWB * NKP) + 128 * (b % NKP) + byte) = make_uint2(nvq[0], nvq[1]);
    *reinterpret_cast<uint2*>(smem + OFF_WNK + 8 * tid) = make_uint2(nkq[0], nkq[1]);   // the producer's copy
    *reinterpret_cast<uint2*>(smem + OFF_WNK + 1024 + 8 * tid) = make_uint2(nvq[0], nvq[1]);
    mbar_arrive(wsb + 16 * S);
  }
  // Queries of both KV heads as E4M3 A fragments: warp wi owns rows 16 wi + gid (+8): token 2 wi (+1), query head gid.
  const float escale = p.qk_scale * k_scale;
  uint32_t qa[HKV][2][4];
  mbar_wait(wqb, (uint32_t)(bseg - b_first) & 1u);   // this segment's query rows
#pragma unroll
  for (int h = 0; h < HKV; ++h) {
    float x[2][16];
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
#pragma unroll
      for (int q4 = 0; q4 < 4; ++q4) {
        uint2 v = *reinterpret_cast<const uint2*>(smem + OFF_WQ + ((2 * wi + rh) * HKV + h) * 1024 + gid * (D * 2) +
                                                  ((q4 >> 1) * 32 + (q4 & 1) * 16 + tig * 4) * 2);
        float2 f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.y));
        x[rh][4 * q4] = f0.x; x[rh][4 * q4 + 1] = f0.y; x[rh][4 * q4 + 2] = f1.x; x[rh][4 * q4 + 3] = f1.y;
      }
    }
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) ss += x[rh][i] * x[rh][i];
      ss += __shfl_xor_sync(0xffffffff, ss, 1);
      ss += __shfl_xor_sync(0xffffffff, ss, 2);
      float r = rsqrtf(ss / D + 1e-5f);
#pragma unroll
      for (int i = 0; i < 16; ++i) x[rh][i] *= r;
    }
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
#pragma unroll
      for (int up = 0; up < 2; ++up)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          const float* y = &x[rh][4 * (ks * 2 + up)];
          qa[h][ks][up * 2 + rh] = f32x2_to_e4m3x2(y[0], y[1]) | (f32x2_to_e4m3x2(y[2], y[3]) << 16);
        }
  }
  float o0[36], o1[36];                    // per head: P.V (32), then the row sums (columns 64.. of a 72-wide V)
#pragma unroll
  for (int i = 0; i < 36; ++i) { o0[i] = 0.f; o1[i] = 0.f; }
  float msc0[2] = {-INFINITY, -INFINITY}, msc1[2] = {-INFINITY, -INFINITY};
  uint32_t pa0[2][4], pa1[2][4];
  // The steady state's softmax: per head and row half the raise threshold in score units and the code offsets (FP16x2),
  // derived from msc at the fast loop's start and kept by raise_head.
  float thr0[2] = {-INFINITY, -INFINITY}, thr1[2] = {-INFINITY, -INFINITY};
  uint32_t bh0[2] = {0u, 0u}, bh1[2] = {0u, 0u};
  const float iesc = 1.f / (p.qk_scale * k_scale);
  const uint32_t a2c = h2u(p.qk_scale * k_scale * (8.f / 128.f), p.qk_scale * k_scale * (8.f / 128.f));
  const int tok0 = 2 * wi;

#ifdef WG_PROF
  unsigned long long pacc[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  long long ptick = clock64(), pstart = ptick;
#endif
  // V of block j -> E4M3 V^T (buffer j & 1 of each head). Warp wi transposes keys 16 wi .. + 15: ldmatrix.trans of the
  // 8x8 b16 tiles (key octets 2 wi, 2 wi + 1) x (16-byte dim chunk c) gives lane (gid, tig) bytes V[k][2 gid], V[k][2 gid + 1]
  // for keys k = 2 tig, 2 tig + 1 of each octet; byte permutes make the words (dim, keys 2 tig, 2 tig + 1, 8 + 2 tig, 9 + 2 tig),
  // which P's A fragments hold as keys 4 tig .. 4 tig + 3. Loads first (both heads), then permutes + stores per head.
  // The lane-dependent shared-memory offsets of the V loads and V^T stores, computed once and kept in registers (the
  // loop pins them with empty asm; ptxas otherwise rebuilds them from the thread index in every block, ~50 instructions).
  uint32_t lvo[4];                         // ldmatrix rows of stage 0 (see ld_v)
  {
    const int key = 16 * wi + 8 * ((lane >> 3) & 1) + (lane & 7);
#pragma unroll
    for (int cp = 0; cp < 4; ++cp) lvo[cp] = sb + OFF_V + swz(key, (2 * cp + (lane >> 4)) * 16);
  }
  // V^T word (d0 = 16 (2 cq + q) + 2 gid (+1), keys of warp wi, bytes 4 tig..): swz64's swizzle term is (wi ^ (gid & 3))
  // for every d0 (8 (2 cq + q) + gid = gid mod 4), so all 16 stores are one per-thread base plus constants.
  int stbo = OFF_VT + 128 * gid + ((wi ^ (gid & 3)) << 4) + 4 * tig;
  uint64_t kd0 = desc_sw128(sb + OFF_K), vtd0 = desc_sw64(sb + OFF_VT);
  auto ld_v = [&](int j, uint32_t (&x)[4][4]) {
    const uint32_t so = (uint32_t)(((gb + j) % S) * KV_STAGE);
#pragma unroll
    for (int cp = 0; cp < 4; ++cp) ldsm_x4_t(x[cp], lvo[cp] + so);
  };
  auto st_v = [&](int j, int hv, const uint32_t (&x)[4][4]) {
    uint8_t* vt = smem + (stbo + (hv * 2 + (j & 1)) * VT_BUF);
#pragma unroll
    for (int cq = 0; cq < 2; ++cq)
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const uint32_t* r = x[2 * hv + cq];
        *reinterpret_cast<uint32_t*>(vt + 1024 * (2 * cq + q)) = prmt2(r[2 * q], r[2 * q + 1], 0x6420);
        *reinterpret_cast<uint32_t*>(vt + 1024 * (2 * cq + q) + 64) = prmt2(r[2 * q], r[2 * q + 1], 0x7531);
      }
  };
  // Block 0's V before the loop (published by the loop's first barrier).
  // A segment of no blocks (its CTA's unit range empty, inside a request: more CTAs than units) has no copies to
  // wait for; its block-0 work below reads a stale stage, unused, and it stores an empty partial (lse -inf).
  if (nb > 0) mbar_wait(wsb + 8 * (gb % S), (gb / S) & 1);   // the producer's copies of block 0
  fence_async_smem();
  {
    uint32_t x[4][4];
    ld_v(0, x);
    st_v(0, 0, x);
    st_v(0, 1, x);
  }
  fence_async_smem();
  // Q.K of block i + 1 runs while block i's softmax does: the scores of two blocks live in registers (FP16 tiles), so the
  // tensor cores' latency hides behind the softmax. No wgmma is in flight when another one is issued over registers it
  // may read: P.V of block i - 1 is retired before Q.K of block i + 1 goes out, Q.K of block i + 1 before P.V of block i.
  uint32_t sA0[16], sA1[16], sB0[16], sB1[16];
  auto qk = [&](uint32_t (&d0)[16], uint32_t (&d1)[16], int j) {
    const uint64_t kd = kd0 + (uint64_t)(((gb + j) % S) * (KV_STAGE >> 4));   // the address field (addr >> 4) of block j's stage
    wg_fence();
    wgmma_qk16w(d0, qa[0][0], kd);
    wgmma_qk16(d0, qa[0][1], kd + (32 >> 4), 1);
    wgmma_qk16w(d1, qa[1][0], kd + (D >> 4));
    wgmma_qk16(d1, qa[1][1], kd + ((D + 32) >> 4), 1);
    wg_commit();
  };
  reg_fence(o0); reg_fence(o1);            // the accumulators' zeros before the first wgmma
  qk(sA0, sA1, 0);
  wg_wait<0>();
  reg_fence16(sA0); reg_fence16(sA1);
  __syncwarp();
  if (nb > 0 && lane == 0) mbar_arrive(wsb + 8 * (S + gb % S));   // block 0's stage: its Q.K done, its V read (one arrival a warp)
  auto step = [&](int i, uint32_t (&c0)[16], uint32_t (&c1)[16], uint32_t (&n0)[16], uint32_t (&n1)[16]) {
#pragma unroll
    for (int k = 0; k < 4; ++k) asm volatile("" : "+r"(lvo[k]));
    asm volatile("" : "+r"(stbo), "+l"(kd0), "+l"(vtd0));
    const int q = i & 1;
    if (i + 1 < nb) mbar_wait(wsb + 8 * ((gb + i + 1) % S), ((gb + i + 1) / S) & 1);   // block i + 1's copies
    fence_async_smem();                    // they and this thread's V^T words of block i, for the wgmmas after the barrier
    named_sync(1);                         // the consumer's V^T of block i
    wg_wait<0>();                          // P.V of block i - 1 done
    reg_fence(o0); reg_fence(o1); reg_fence(pa0); reg_fence(pa1);
    qk(n0, n1, i + 1 < nb ? i + 1 : i);    // past the last block: block i's again (its stage still holds it), unused
    uint32_t vx[4][4];
    ld_v(i + 1, vx);                       // block i + 1's V (from its stage; harmless past the last block)
    const int lim = end - (start + i * BN);
    const int mode = i == nblk ? 1 : (lim < BN ? 0 : 2);
    if (mode != 2) { apply_mask16(c0, mode, lim, tig, tok0); apply_mask16(c1, mode, lim, tig, tok0); }
    const bool more = i + 1 < nb;
    softmax16(c0, o0, msc0, pa0, escale);
    if (more) st_v(i + 1, 0, vx);
    softmax16(c1, o1, msc1, pa1, escale);
    if (more) st_v(i + 1, 1, vx);
    wg_wait<0>();                          // Q.K of block i + 1 done
    __syncwarp();
    if (i + 1 < nb && lane == 0) mbar_arrive(wsb + 8 * (S + (gb + i + 1) % S));   // block i + 1's stage: Q.K done, V read
    reg_fence16(n0); reg_fence16(n1);
    reg_fence(o0); reg_fence(o1); reg_fence(pa0); reg_fence(pa1);
    {
      const uint64_t vd0 = vtd0 + (uint64_t)(q * (VT_BUF >> 4)), vd1 = vtd0 + (uint64_t)((2 + q) * (VT_BUF >> 4));
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        wgmma_pv8(o0, pa0[kk], vd0 + ((kk * 32) >> 4));
        wgmma_pv8(o1, pa1[kk], vd1 + ((kk * 32) >> 4));
      }
      wg_commit();
    }
  };
  // Steady state: block i and the blocks its step copies (i + PD) and looks up (i + PD + 2) are whole cached blocks.
  const int nfullc = end > start ? (end - start) / BN : 0;
  auto stepf = [&](int i, uint32_t (&c0)[16], uint32_t (&c1)[16], uint32_t (&n0)[16], uint32_t (&n1)[16]) {
#pragma unroll
    for (int k = 0; k < 4; ++k) asm volatile("" : "+r"(lvo[k]));
    asm volatile("" : "+r"(stbo), "+l"(kd0), "+l"(vtd0));
    const int q = i & 1;
    if (i + 1 < nb) mbar_wait(wsb + 8 * ((gb + i + 1) % S), ((gb + i + 1) / S) & 1);   // block i + 1's copies
    fence_async_smem();                    // they and this thread's V^T words of block i, for the wgmmas after the barrier
    named_sync(1);                         // the consumer's V^T of block i
    wg_wait<0>();                          // P.V of block i - 1 done
    reg_fence(o0); reg_fence(o1); reg_fence(pa0); reg_fence(pa1);
    qk(n0, n1, i + 1);
    uint32_t vx[4][4];
    ld_v(i + 1, vx);
    {                                      // both heads: FP16 max trees, one vote against the cached thresholds
      float mx0[2] = {rmax16(c0, 0), rmax16(c0, 1)}, mx1[2] = {rmax16(c1, 0), rmax16(c1, 1)};
      const bool r0 = mx0[0] > thr0[0] || mx0[1] > thr0[1], r1 = mx1[0] > thr1[0] || mx1[1] > thr1[1];
      if (__any_sync(0xffffffff, r0 || r1)) {
        if (__any_sync(0xffffffff, r0)) raise_head(mx0, o0, msc0, thr0, bh0, escale, iesc);
        if (__any_sync(0xffffffff, r1)) raise_head(mx1, o1, msc1, thr1, bh1, escale, iesc);
      }
    }
    codes16(c0, pa0, a2c, bh0);
    st_v(i + 1, 0, vx);
    codes16(c1, pa1, a2c, bh1);
    st_v(i + 1, 1, vx);
    wg_wait<0>();                          // Q.K of block i + 1 done
    __syncwarp();
    if (i + 1 < nb && lane == 0) mbar_arrive(wsb + 8 * (S + (gb + i + 1) % S));   // block i + 1's stage: Q.K done, V read
    reg_fence16(n0); reg_fence16(n1);
    reg_fence(o0); reg_fence(o1); reg_fence(pa0); reg_fence(pa1);
    {
      const uint64_t vd0 = vtd0 + (uint64_t)(q * (VT_BUF >> 4)), vd1 = vtd0 + (uint64_t)((2 + q) * (VT_BUF >> 4));
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        wgmma_pv8(o0, pa0[kk], vd0 + ((kk * 32) >> 4));
        wgmma_pv8(o1, pa1[kk], vd1 + ((kk * 32) >> 4));
      }
      wg_commit();
    }
  };
  int i = 0;
  if (P1) {                                // (an even count: the score buffers alternate in pairs)
    const int nfast = max(0, min(nfullc, nb - 1)) & ~1;   // (mk_Lvfast) every whole cached block but an odd last one: no copies here
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      thr0[rh] = (msc0[rh] + THRM) * iesc; thr1[rh] = (msc1[rh] + THRM) * iesc;
      const float b0 = (8.f * (PSH - msc0[rh]) + 56.f) * (1.f / 128.f), b1 = (8.f * (PSH - msc1[rh]) + 56.f) * (1.f / 128.f);
      bh0[rh] = h2u(b0, b0); bh1[rh] = h2u(b1, b1);
    }
    while (i < nfast) {
      stepf(i, sA0, sA1, sB0, sB1);
      stepf(i + 1, sB0, sB1, sA0, sA1);
      i += 2;
    }
  }
  while (i < nb) {
    step(i, sA0, sA1, sB0, sB1);
    if (++i >= nb) break;
    step(i, sB0, sB1, sA0, sA1);
    ++i;
  }
  wg_wait<0>();
  reg_fence(o0); reg_fence(o1);
#ifdef WG_PROF
  if (tid == 0) {
    for (int k = 0; k < 10; ++k) atomicAdd(g_prof + k, pacc[k]);
    atomicAdd(g_prof + 12, (unsigned long long)(clock64() - pstart));
    atomicAdd(g_prof + 13, (unsigned long long)nb);
  }
#endif

  // Partials: rows 16 wi + gid (+8) of each head, normalized, and their log2-sum-exp.
  uint64_t evl;                                  // (mk_Levl) the partials stay in L2 until their merge reads them
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(evl));
  auto store = [&](int h, const float (&o)[36], const float (&msc)[2]) {
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      float lt = __shfl_sync(0xffffffff, o[32 + 2 * rh], lane & ~3);
      float inv = lt > 0.f ? 1.f / lt : 0.f;
      int r = 16 * wi + gid + 8 * rh;
      int64_t prow_i = ((int64_t)slot * HKV + h) * (L * G) + r;   // the segment's slot
      __half* dst = p.o_part + prow_i * D;
      // The quad transpose of verify1_kernel's epilogue: lane t stores dims 8 t .. and 8 (t + 4) .. as whole sectors.
      uint32_t hv[8];
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        const __half2 v = __floats2half2_rn(o[4 * jj + 2 * rh] * inv, o[4 * jj + 2 * rh + 1] * inv);
        hv[jj] = *reinterpret_cast<const uint32_t*>(&v);
      }
      const bool t1 = tig & 1, t2 = tig & 2;
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        uint32_t* e = hv + 4 * q;
        uint32_t x = t1 ? e[0] : e[1], y = __shfl_xor_sync(0xffffffff, x, 1);
        if (t1) e[0] = y; else e[1] = y;
        x = t1 ? e[2] : e[3]; y = __shfl_xor_sync(0xffffffff, x, 1);
        if (t1) e[2] = y; else e[3] = y;
        const uint32_t x0 = t2 ? e[0] : e[2], x1 = t2 ? e[1] : e[3];
        const uint32_t y0 = __shfl_xor_sync(0xffffffff, x0, 2), y1 = __shfl_xor_sync(0xffffffff, x1, 2);
        if (t2) { e[0] = y0; e[1] = y1; } else { e[2] = y0; e[3] = y1; }
        asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(dst + 8 * (tig + 4 * q)),
                     "r"(e[0]), "r"(e[1]), "r"(e[2]), "r"(e[3]), "l"(evl) : "memory");
      }
      if (tig == 0) {
        const float lv = lt > 0.f ? msc[rh] - PSH + log2f(lt) : -INFINITY;
        asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" :: "l"(p.lse_part + prow_i), "f"(lv), "l"(evl) : "memory");
      }
    }
  };
  store(0, o0, msc0);
  store(1, o1, msc1);
  if (!ONE) {                                     // the request's merge waits on this count, not on the grid
    named_sync(1);                               // (also: every consumer warp is done with the V^T before the next segment)
    if (tid == 0)                                // release: the CTA's partials (synced above), then the count
      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"((ZG ? g_vcntz + 128 * zz : g_vcnt) + b) : "memory");
  }
  gb += nb; nks += has_new ? 1 : 0;
  }                                              // segments
  }                                              // (roles)
}

// Batch-1 verify, two warpgroups per CTA: warpgroup h = KV head h (its queries, scores, softmax, V^T and P.V); both read the
// same K / V stages, which all 256 threads fill (warpgroup 0 the K rows, 1 the V rows: 4 cp.async per thread per block).
// One CTA per SM, so two warps per scheduler whose dependency stalls interleave (one warpgroup per CTA left the batch-1
// kernel at ~0.25 instructions per cycle per scheduler).
constexpr int NT2 = 2 * NT;
// Batch-1 verify's pair path (see verify1_kernel): a 6-stage K / V ring (three pairs) and four V^T buffers per head.
constexpr int S1 = 6, OFF_K1 = 0, OFF_V1 = S1 * KV_STAGE, OFF_VT1 = 2 * S1 * KV_STAGE;
constexpr int NPT1 = 1024;                       // page-table entries of a slice staged in shared memory (see verify1_kernel)
constexpr int OFF_PT1 = OFF_VT1 + HKV * 4 * VT_BUF;
constexpr int OFF_Q1 = OFF_PT1 + NPT1 * 4;                 // the query rows: [token 8][KV head 2][1 KB], then a barrier
constexpr int SMEM1 = OFF_Q1 + L * HKV * 1024 + 128 + 1024;
constexpr int NPT1M = 3072;   // (mk_Lob4 --npt)                      // (mk_Lob3n) MULTI's slices stage up to 2,048 entries: the query rows 4 KB up
constexpr int OFF_Q1M = OFF_PT1 + NPT1M * 4;
constexpr int SMEM1M = OFF_Q1M + L * HKV * 1024 + 128 + 1024;
// softmax16 over two blocks' scores at once (128 keys of the rows): one row max, one lazy check / raise, then both blocks'
// codes against the same max (a raise between them would leave the first block's codes on the old max).
__device__ __forceinline__ void softmax16x2(const uint32_t* sa, const uint32_t* sb2, float (&o)[36], float (&msc)[2], uint32_t (&pa)[2][4],
                                            uint32_t (&pb)[2][4], float escale) {
  float mx[2];
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    uint32_t t4[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) t4[j] = hmax2u(hmax2u(sa[2 * j + rh], sa[2 * (j + 4) + rh]), hmax2u(sb2[2 * j + rh], sb2[2 * (j + 4) + rh]));
    t4[0] = hmax2u(t4[0], t4[2]); t4[1] = hmax2u(t4[1], t4[3]);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&t4[0]));
    const float2 g = __half22float2(*reinterpret_cast<const __half2*>(&t4[1]));
    mx[rh] = fmaxf(fmaxf(f.x, f.y), fmaxf(g.x, g.y));
  }
  if (__any_sync(0xffffffff, mx[0] * escale > msc[0] + THR || mx[1] * escale > msc[1] + THR)) {
    float t[2];
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffff, mx[rh], 1));
      mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffff, mx[rh], 2));
      t[rh] = mx[rh] * escale;
    }
    const bool n0 = t[0] > msc[0] + THR, n1 = t[1] > msc[1] + THR;
    float a0 = 1.f, a1 = 1.f;
    if (n0) { const float mn = ceilf(t[0] * 8.f) * 0.125f; a0 = ex2(msc[0] - mn); msc[0] = mn; }
    if (n1) { const float mn = ceilf(t[1] * 8.f) * 0.125f; a1 = ex2(msc[1] - mn); msc[1] = mn; }
#pragma unroll
    for (int j = 0; j < 9; ++j) { o[4 * j] *= a0; o[4 * j + 1] *= a0; o[4 * j + 2] *= a1; o[4 * j + 3] *= a1; }
  }
  const float A = escale * (8.f / 128.f);
  const uint32_t a2 = h2u(A, A);
  const float b0 = (8.f * (PSH - msc[0]) + 56.f) * (1.f / 128.f), b1 = (8.f * (PSH - msc[1]) + 56.f) * (1.f / 128.f);
  const uint32_t b2[2] = {h2u(b0, b0), h2u(b1, b1)};
#pragma unroll
  for (int kk = 0; kk < 2; ++kk)
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int ja = 4 * kk + 2 * hf, jb = ja + 1;
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        pa[kk][2 * hf + rh] = prmt2(cde2(sa[2 * ja + rh], a2, b2[rh]), cde2(sa[2 * jb + rh], a2, b2[rh]), 0x6420);
        pb[kk][2 * hf + rh] = prmt2(cde2(sb2[2 * ja + rh], a2, b2[rh]), cde2(sb2[2 * jb + rh], a2, b2[rh]), 0x6420);
      }
    }
}

// softmax16x2 without a branch: the raise is the common path on real inputs (v1f: 70-100% of warp-steps), so every
// step takes both rows' quad maxima (one FP16x2 register, two shuffles), raises each row by selects and rescales the
// accumulators (by exactly 1 where a row's max stays), then the codes. Same results as softmax16x2.
__device__ __forceinline__ void softmax16x2f(const uint32_t* sa, const uint32_t* sb2, float (&o)[36], float (&msc)[2],
                                             uint32_t (&pa)[2][4], uint32_t (&pb)[2][4], float escale, uint32_t a2) {
  uint32_t h[2];
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    uint32_t m[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) m[j] = hmax2u(sa[2 * j + rh], sb2[2 * j + rh]);
#pragma unroll
    for (int j = 0; j < 4; ++j) m[j] = hmax2u(m[j], m[j + 4]);
    m[0] = hmax2u(m[0], m[2]); m[1] = hmax2u(m[1], m[3]);
    h[rh] = hmax2u(m[0], m[1]);              // row half rh: (its even keys' max, its odd keys' max)
  }
  uint32_t mm = hmax2u(prmt2(h[0], h[1], 0x5410), prmt2(h[0], h[1], 0x7632));   // (row half 0's max, row half 1's)
  mm = hmax2u(mm, __shfl_xor_sync(0xffffffff, mm, 1));
  mm = hmax2u(mm, __shfl_xor_sync(0xffffffff, mm, 2));
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&mm));
  const float t[2] = {f.x * escale, f.y * escale};
  float a[2];
  uint32_t b2[2];
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    const bool up = t[rh] > msc[rh] + THR;
    const float mn = up ? ceilf(t[rh] * 8.f) * 0.125f : msc[rh];
    const float e = ex2(msc[rh] - mn);
    a[rh] = up ? e : 1.f;
    msc[rh] = mn;
    const float bb = (8.f * (PSH - mn) + 56.f) * (1.f / 128.f);
    b2[rh] = h2u(bb, bb);
  }
#pragma unroll
  for (int j = 0; j < 9; ++j) { o[4 * j] *= a[0]; o[4 * j + 1] *= a[0]; o[4 * j + 2] *= a[1]; o[4 * j + 3] *= a[1]; }
#pragma unroll
  for (int kk = 0; kk < 2; ++kk)
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int ja = 4 * kk + 2 * hf, jb = ja + 1;
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        pa[kk][2 * hf + rh] = prmt2(cde2(sa[2 * ja + rh], a2, b2[rh]), cde2(sa[2 * jb + rh], a2, b2[rh]), 0x6420);
        pb[kk][2 * hf + rh] = prmt2(cde2(sb2[2 * ja + rh], a2, b2[rh]), cde2(sb2[2 * jb + rh], a2, b2[rh]), 0x6420);
      }
    }
}

// d0 | d1 (+)= A (64x32 E4M3, registers) * B (32x128, descriptor, K-major): two blocks' keys in adjacent stages, one
// 128-row tile; d0 holds keys 0..63 and d1 keys 64..127, each in wgmma_qk16's register order (register 2 j + rh of the
// m64n128 fragment is column group j: j < 8 the first block's, j >= 8 the second's).
__device__ __forceinline__ void wgmma_qk32w(uint32_t* d0, uint32_t* d1, const uint32_t* a, uint64_t b) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
      : D16W(d0), D16W(d1)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
__device__ __forceinline__ void wgmma_qk32(uint32_t* d0, uint32_t* d1, const uint32_t* a, uint64_t b) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
      : D16(d0), D16(d1)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}

// (mk_Lv1rd) verify1's re-deal of a request much shorter than the table's capacity (see mk_Lv1rd.py): mk_Lv1deal2's
// balanced deal over the cached keys, the slice's first PD + 2 blocks' entries, the thread's staged entries again (after
// its staging copies landed: by cp.async at page 1, st.shared paged). Out of line, its inputs from the parameter space: the
// scored path never calls it.
struct V1Rd { int start, mylen; int e[PD + 2][4]; };
template <int VP1>
__device__ __noinline__ V1Rd v1_redeal(const Params1* pp, int cs, int nd, int capk, const int* ptb, int ptw) {   // (mk_Lv1rd4) the length, row, width from the caller
  const int tid = threadIdx.x, prg = (tid >> 3) & 15;
  const int sh = VP1 == 1 ? 0 : pp->page_shift, mk = (1 << sh) - 1;
  // the deal mkp1 makes for a table the request's size: its cached keys over the nd + 1 slices in whole pairs (a slice past
  // the length exits with an empty partial). (mk_Lv1deal2's balanced form, at least 3 pairs a slice, starved short
  // requests: spread=mixed ctx 8K 10.1 -> 11.9 us.)
  const int ncs2 = nd + 1;
  // (mk_Lv1rd6 = b1merge's mk_redeal8 + 9 deal) 1-pair slices (2 plain blocks: no straggler) equal; longer: whole pairs
  // balanced over slices 0 .. na - 1, at least three a slice (2-pair slices run the plain path, 0.3-1.1 us slower than
  // 3-pair ones), the remainder (capk mod 128 keys) alone in slice nd (mk_Lv1rd2: folded into the last busy slice it
  // put a near-full slice on the plain path), the slices between idle. No integer division (this code runs cold).
  const int Pf = capk >> 7, na = max(1, min(nd, Pf / 3));   // (nd = ncs2 - 1; 2 BN = 128; Pf / 3: a multiply-shift)
  V1Rd r;
  if (nd < 1) { r.start = 0; r.mylen = capk; }   // one cached slice: all of it
  else if (capk <= 2 * BN * ncs2) { r.start = 2 * BN * cs; r.mylen = 2 * BN; }   // 1-pair slices (past seq: empty)
  else if (cs < na) {                            // one quotient for every slice: the bounds tile 0 .. Pf exactly
    const float q = (float)Pf / (float)na;
    const int a0 = (int)((float)cs * q), z = cs + 1 == na ? Pf : (int)((float)(cs + 1) * q);
    r.start = 2 * BN * a0; r.mylen = 2 * BN * (z - a0);
  } else if (cs == nd) { r.start = 2 * BN * Pf; r.mylen = capk - r.start; }   // the remainder (none: an empty partial)
  else { r.start = capk; r.mylen = 0; }         // an idle slice (an empty partial)
  const bool vec = VP1 || (sh == 0 && (pp->pt_stride & 3) == 0 && (reinterpret_cast<uintptr_t>(pp->pt) & 15) == 0);   // (mk_Lptal)
  // (mk_Lv1rd3) every block's loads first, then the selects: loaded inside each block's branch and stored to the struct
  // at once, each load went out only after the previous one's store had its data (five round trips in a row)
  if (VP1 == 3) {                                // paged: the blocks' page entries, then the rows (as load_pt0)
    int pe_[PD + 2];
#pragma unroll
    for (int j = 0; j < PD + 2; ++j) pe_[j] = __ldg(ptb + (min(r.start + j * BN + 4 * prg, ptw - 1) >> sh));
#pragma unroll
    for (int j = 0; j < PD + 2; ++j) {
      const int key = r.start + j * BN + 4 * prg;
      int* e = r.e[j];
      if (key >= r.start + r.mylen) { e[0] = e[1] = e[2] = e[3] = 0; continue; }
      const int b_ = ((key < ptw ? pe_[j] : 0) << sh) | (key & mk);
      e[0] = b_; e[1] = b_ + 1; e[2] = b_ + 2; e[3] = b_ + 3;
    }
  } else if (VP1) {                              // page 1: the blocks' int4s of the table (row 0's first when out)
    int4 x[PD + 2];
#pragma unroll
    for (int j = 0; j < PD + 2; ++j) {
      const int key = r.start + j * BN + 4 * prg;
      x[j] = __ldg(reinterpret_cast<const int4*>(ptb + (key < r.start + r.mylen && key + 3 < ptw ? key : 0)));
    }
    // (mk_Lv1rd6) no table-tail fallback: a slice's keys (multiples of 4 below start + mylen <= seq <= ptw - L) have
    // their whole int4 inside the table
#pragma unroll
    for (int j = 0; j < PD + 2; ++j) {
      const int key = r.start + j * BN + 4 * prg;
      int* e = r.e[j];
      if (key >= r.start + r.mylen) { e[0] = e[1] = e[2] = e[3] = 0; }
      else { e[0] = x[j].x; e[1] = x[j].y; e[2] = x[j].z; e[3] = x[j].w; }
    }
  } else {
#pragma unroll
  for (int j = 0; j < PD + 2; ++j) {             // as load_pt0
    const int key = r.start + j * BN + 4 * prg;
    int* e = r.e[j];
    if (key >= r.start + r.mylen) { e[0] = e[1] = e[2] = e[3] = 0; continue; }
    if (vec && key + 3 < ptw) {
      const int4 e4 = __ldg(reinterpret_cast<const int4*>(ptb + key));
      e[0] = e4.x; e[1] = e4.y; e[2] = e4.z; e[3] = e4.w;
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) e[i] = key + i < ptw ? __ldg(ptb + ((key + i) >> sh)) : 0;
    }
  }
  }
  if (VP1) {                                     // the staged entries again, this thread's chunks (its copies are in)
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    extern __shared__ uint8_t smem_raw[];
    uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
    const int ns2 = min(r.mylen, NPT1M);           // (mk_Lob1n) as many as the kernel stages
    if (VP1 == 3) {
#pragma unroll 1
      for (int c = tid; c < ns2 / 4; c += NT2) {   // paged: rows by st.shared  (mk_Lv1rd5: not unrolled)
        const int key = r.start + 4 * c;
        int4 v = make_int4(0, 0, 0, 0);
        if (key < ptw) { const int b_ = (__ldg(ptb + (key >> sh)) << sh) | (key & mk); v = make_int4(b_, b_ + 1, b_ + 2, b_ + 3); }
        *reinterpret_cast<int4*>(smem + OFF_PT1 + 16 * c) = v;
      }
    } else {                                     // page 1: copies in a group of their own, older than the pair loop's
#pragma unroll 1
      for (int c = tid; c < ns2 / 4; c += NT2) {   // (mk_Lv1rd5: not unrolled: one chunk a thread at most)
        const int key = r.start + 4 * c;
        const int n = key + 4 <= ptw ? 16 : (key < ptw ? 4 * (ptw - key) : 0);
        cp_async16n(smem_u32(smem) + OFF_PT1 + 16 * c, ptb + (n > 0 ? key : 0), n);
      }
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
  }
  return r;
}
template <int VP1, int MULTI = 0, int LR = 0>   // (mk_Lql8k) LR 1: a block of p.lr tokens (rows L..7 repeat its last); 1: pages of one row and a table stride of whole int4s (the host checks); (mk_Lv1multi) MULTI 1: 2-3 requests
__global__ void __maxnreg__(160) verify1_kernel(const __grid_constant__ Params1 p) {   // (Lv160) 160: 8 warps x 160 + b1m's 12 x 64 = 65,536, the merge still resident   // (mk_Lv1rd) __grid_constant__: the re-deal reads it in place   // <= 152 registers: the merge's CTAs stay resident beside it
  constexpr int NPTS = NPT1M, OFFQ1 = OFF_Q1M;   // (mk_Lob3n; mk_Lob1n: every instantiation)
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  // (mk_Lv1pdl, b1merge's mk_v1pdl) behind mk_ptx's expanded table (launched with PDL): the table is complete past this
  // wait; a no-op at page 1 (no prerequisite grid)
  if (VP1) asm volatile("griddepcontrol.wait;\n" ::: "memory");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);   // stays a shared-space pointer
  const uint32_t sb = smem_u32(smem);

  const int tid = threadIdx.x, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffff, tid >> 7, 0);   // this warpgroup's KV head (provably warp-uniform)
  const int wi = (tid >> 5) & 3;                          // warp within the warpgroup
  const int gid = lane >> 2, tig = lane & 3;
  int b = 0, s = blockIdx.x, seq_m = 0, nsl_m = 0;
  if constexpr (MULTI) {                         // (mk_Lv1multi) B = p.num_splits requests: CTAs dealt by their lengths
    const int B = p.num_splits, C = (int)gridDim.x;
    int ln[4], W = 0;                            // (mk_Lob4) up to 4 requests
#pragma unroll
    for (int r = 0; r < 4; ++r) { ln[r] = r < B ? p.seq_lens[r] : 0; W += r < B ? ln[r] / (2 * BN) + 1 : 0; }
    int cw = 0, c0 = 0;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      if (r < B) {
        const int c1 = r + 1 + (int)((long long)(C - B) * (cw + ln[r] / (2 * BN) + 1) / W);
        if ((int)blockIdx.x >= c0 && (int)blockIdx.x < c1) { b = r; s = (int)blockIdx.x - c0; nsl_m = c1 - c0; seq_m = ln[r]; }
        cw += ln[r] / (2 * BN) + 1; c0 = c1;
      }
    }
  }
  // (mkv1top) the request's length and the slice's first page-table entries first: their loads go out in the kernel's
  // first instructions (the deal comes from the host), before the meta, the query rows' copies and slice 0's keys
  const int seq_ld = MULTI ? seq_m : p.seq_lens[b];
  const int own1 = MULTI ? (nsl_m >= 2 ? 1 : 0) : (p.own & 1), cs = s - own1, slenb = p.slenb;     // (mkv1p1) the deal from the host (mkp1); (mk_Lv1multi) a request's new keys alone (slice 0 off the pair path otherwise)
  int start = cs >= 0 ? cs * slenb : 0;
  int mylen = cs >= 0 ? slenb : 0;
  if (MULTI || (p.own & 2)) {                    // (mk_Lv1deal2) the host's choice: whole pairs balanced, the remainder alone
    const int nd = (MULTI ? nsl_m : (int)gridDim.x) - own1 - 1, capk = MULTI ? seq_m : p.ptw - L, Pf = capk >> 7,
              na = min(nd, max(1, Pf / 3));   // (mk_Lv1multi: the request's slices and real length)
    const float q = (float)Pf / (float)na;
    if (cs < 0) { start = 0; mylen = 0; }
    else if (nd < 1) { start = 0; mylen = capk; }   // (mk_Lv1multi) one cached slice: all of it
    else if (cs < na) {
      const int a = (int)((float)cs * q), z = cs + 1 == na ? Pf : (int)((float)(cs + 1) * q);
      start = 2 * BN * a; mylen = 2 * BN * (z - a);
    } else if (cs == nd) { start = 2 * BN * Pf; mylen = max(capk - start, 0); }
    else { start = capk; mylen = 0; }            // an idle slice (an empty partial)
  }
  const int pc = tid & 7, prg = (tid >> 3) & 15;
  const int* ptb = p.pt + (MULTI ? (int64_t)b * p.pt_stride : 0);   // (mk_Lv1multi) the request's table row
  const bool vec = VP1 || (p.page_shift == 0 && (p.pt_stride & 3) == 0 && (reinterpret_cast<uintptr_t>(p.pt) & 15) == 0);   // (mk_Lptal)
  auto load_pt0 = [&](int j, int (&e)[4]) {
    const int key = start + j * BN + 4 * prg;
    if (key >= start + mylen) { e[0] = e[1] = e[2] = e[3] = 0; return; }
    if (VP1 == 3) {                              // (mk_v1pg) paged: the quad's rows from its page's entry
      const int pe_ = key < p.ptw ? __ldg(ptb + (key >> p.page_shift)) : 0;
      const int b_ = (pe_ << p.page_shift) | (key & ((1 << p.page_shift) - 1));
      e[0] = b_; e[1] = b_ + 1; e[2] = b_ + 2; e[3] = b_ + 3;
    } else if (vec && key + 3 < p.ptw) {
      const int4 e4 = __ldg(reinterpret_cast<const int4*>(ptb + key));
      e[0] = e4.x; e[1] = e4.y; e[2] = e4.z; e[3] = e4.w;
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) e[i] = key + i < p.ptw ? __ldg(ptb + ((key + i) >> p.page_shift)) : 0;
    }
  };
  int ea[4], eb[4], ec[4];
  int e0[PD][4];
  if (VP1 && cs >= 0 && (PD + 2) * BN <= mylen && start + (PD + 2) * BN + 3 < p.ptw) {   // (mkv1t2 --ent) five straight loads
    const int4* q4 = reinterpret_cast<const int4*>(ptb + start + 4 * prg);
    int4 x[PD + 2];
    if (VP1 == 3) {                              // (mk_v1pg) paged: one page entry a quad, all loads first
      int pe_[PD + 2];
#pragma unroll
      for (int j = 0; j < PD + 2; ++j) pe_[j] = __ldg(ptb + ((start + j * BN + 4 * prg) >> p.page_shift));
#pragma unroll
      for (int j = 0; j < PD + 2; ++j) {
        const int k_ = start + j * BN + 4 * prg, b_ = (pe_[j] << p.page_shift) | (k_ & ((1 << p.page_shift) - 1));
        x[j] = make_int4(b_, b_ + 1, b_ + 2, b_ + 3);
      }
    } else {
#pragma unroll
    for (int j = 0; j < PD + 2; ++j) x[j] = __ldg(q4 + j * (BN / 4));
    }
#pragma unroll
    for (int j = 0; j < PD; ++j) { e0[j][0] = x[j].x; e0[j][1] = x[j].y; e0[j][2] = x[j].z; e0[j][3] = x[j].w; }
    ea[0] = x[PD].x; ea[1] = x[PD].y; ea[2] = x[PD].z; ea[3] = x[PD].w;
    eb[0] = x[PD + 1].x; eb[1] = x[PD + 1].y; eb[2] = x[PD + 1].z; eb[3] = x[PD + 1].w;
  } else {
#pragma unroll
    for (int j = 0; j < PD; ++j) load_pt0(j, e0[j]);
    load_pt0(PD, ea);
    load_pt0(PD + 1, eb);
  }
  if (blockIdx.x == 0 && tid == 0) { p.meta[0] = 0; p.meta[1] = gridDim.x; }
  // Raw query rows of this head: rows 16 wi + gid (+8) = token 2 wi (+1), query head gid.
  // The query rows by bulk copies: thread t < 16 copies token t >> 1, KV head t & 1 (1 KB) into OFFQ1.
  const uint32_t qbar1 = sb + OFFQ1 + L * HKV * 1024;
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(qbar1) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(qbar1), "r"((uint32_t)(L * HKV * 1024)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncwarp();
  if (tid < L * HKV) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 1024, [%2];\n"
                 :: "r"(sb + OFFQ1 + tid * 1024), "l"(p.qkv + (int64_t)(LR ? b * p.lr + min(tid >> 1, p.lr - 1) : b * L + (tid >> 1)) * p.qkv_stride + (tid & 1) * G * D),   // (mk_Lql8k)
                    "r"(qbar1) : "memory");
  }
  const float k_scale = *p.k_scale, v_scale = *p.v_scale;
  // Slice 0: the new keys and values, warpgroup 0's threads = (token n, head hh, eighth e8) of 8 x 2 x 8, 8 dims each.
  const bool nkt = wg == 0;
  const int ne8 = tid & 7, nhh = (tid >> 3) & 1, ntok = (tid >> 4) & 7;
  uint4 nkk = make_uint4(0, 0, 0, 0), nvv = make_uint4(0, 0, 0, 0);
  int64_t ncrow = 0;
  if (s == 0 && nkt) {
    const __nv_bfloat16* krow = p.qkv + (int64_t)(LR ? b * p.lr + min(ntok, p.lr - 1) : b * L + ntok) * p.qkv_stride + (p.hq + nhh) * D + ne8 * 8;   // (mk_Lql8k)
    nkk = *reinterpret_cast<const uint4*>(krow);
    nvv = *reinterpret_cast<const uint4*>(krow + HKV * D);
    ncrow = p.cache_loc[LR ? b * p.lr + min(ntok, p.lr - 1) : b * L + ntok];   // (mk_Lql8k) the repeats: the last token's slot
  }
  uint32_t nkq[2] = {0u, 0u}, nvq[2] = {0u, 0u};
  int nblk = 0, nb = 1, end = 0;


  // Copies: thread = (tensor wg: K or V, chunk tid & 7, rows 4 ((tid >> 3) & 15) + i, i < 4).
  const int pmask = (1 << p.page_shift) - 1;
  const bool page1 = VP1 || p.page_shift == 0;
  uint32_t doff[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) doff[i] = sb + (wg ? OFF_V : OFF_K) + swz(4 * prg + i, pc * 16);
  const uint8_t* cb = (wg ? p.vc : p.kc) + pc * 16;
  auto load_pt = [&](int j, int (&e)[4]) {
    const int key = start + j * BN + 4 * prg;
    if (j >= nblk || key >= end) { e[0] = e[1] = e[2] = e[3] = 0; return; }
    if (VP1 == 3) {                              // (mk_v1pg) paged: the quad's rows from its page's entry
      const int pe_ = __ldg(ptb + (key >> p.page_shift));
      const int b_ = (pe_ << p.page_shift) | (key & ((1 << p.page_shift) - 1));
      e[0] = b_; e[1] = b_ + 1; e[2] = b_ + 2; e[3] = b_ + 3;
    } else if (vec) {
      const int4 e4 = __ldg(reinterpret_cast<const int4*>(ptb + key));
      e[0] = e4.x; e[1] = e4.y; e[2] = e4.z; e[3] = e4.w;
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) e[i] = key + i < end ? __ldg(ptb + ((key + i) >> p.page_shift)) : 0;
    }
  };
  auto issue = [&](int j, const int (&e)[4]) {
    if (j < nb) {
      const int st = j % S;
      if (j == nblk) {
        // New keys and values (quantized in the prologue) into the stage.
        if (nkt) {
          const int byte = nhh * D + ne8 * 8;
          *reinterpret_cast<uint2*>(smem + OFF_K + st * KV_STAGE + swz(ntok, byte)) = make_uint2(nkq[0], nkq[1]);
          *reinterpret_cast<uint2*>(smem + OFF_V + st * KV_STAGE + swz(ntok, byte)) = make_uint2(nvq[0], nvq[1]);
        }
        for (int z = tid; z < (BN - L) * 8; z += NT2)
          *reinterpret_cast<uint4*>(smem + OFF_V + st * KV_STAGE + (L * 8 + z) * 16) = make_uint4(0, 0, 0, 0);
        fence_async_smem();
      } else if (page1 && start + (j + 1) * BN <= end) {
        const uint32_t so = st * KV_STAGE;
#pragma unroll
        for (int i = 0; i < 4; ++i) cp_async16f(doff[i] + so, row_addr_r(cb, (uint32_t)e[i], p.rowb));
      } else {
        const uint32_t so = st * KV_STAGE;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int r = 4 * prg + i, key = start + j * BN + r;
          const bool ok = key < end;
          const int64_t row = ok ? (VP1 == 3 ? (int64_t)e[i] : ((int64_t)e[i] << p.page_shift) + (key & pmask)) : 0;   // (mk_v1pg)
          cp_async16(doff[i] + so, cb + row * ROWB, ok);
        }
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");   // one group per block (empty past the last)
  };
  if (VP1) {                                   // the slice's entries (up to NPT1) into shared memory for the pair loop's
    const int ns = min(mylen, NPTS);           // copies: one round trip, beside the ones above (an extra oldest cp.async
    if (VP1 == 3) {                              // (mk_Lv1pg, b1merge's mk_v1pg) paged: rows by st.shared (page entries loaded first)
      constexpr int NCH = (NPTS / 4 + NT2 - 1) / NT2;   // a thread's chunks (all threads stage, as the loose verify1 does)
      int pe_[NCH];
#pragma unroll
      for (int z = 0; z < NCH; ++z) {
        const int c = tid + NT2 * z, key = start + 4 * c;
        pe_[z] = (c < ns / 4 && key < p.ptw) ? __ldg(ptb + (key >> p.page_shift)) : 0;
      }
#pragma unroll
      for (int z = 0; z < NCH; ++z) {
        const int c = tid + NT2 * z, key = start + 4 * c;
        if (c < ns / 4) {
          const int b_ = (pe_[z] << p.page_shift) | (key & ((1 << p.page_shift) - 1));
          *reinterpret_cast<int4*>(smem + OFF_PT1 + 16 * c) = make_int4(b_, b_ + 1, b_ + 2, b_ + 3);
        }
      }
    } else
    for (int c = tid; c < ns / 4; c += NT2) {  // group: every later wait_group covers it)
      const int key = start + 4 * c;
      const int n = key + 4 <= p.ptw ? 16 : (key < p.ptw ? 4 * (p.ptw - key) : 0);
      cp_async16n(sb + OFF_PT1 + 16 * c, ptb + (n > 0 ? key : 0), n);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  }
  if (!MULTI && cs >= 0 && seq_ld < p.rdthr) {   // (mk_Lv1rd) a request much shorter than the capacity: re-dealt out of line
    const V1Rd rd_ = v1_redeal<VP1>(&p, cs, (int)gridDim.x - own1 - 1, seq_ld, ptb, p.ptw);
    start = rd_.start; mylen = rd_.mylen;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int j = 0; j < PD; ++j) e0[j][i] = rd_.e[j][i];
      ea[i] = rd_.e[PD][i]; eb[i] = rd_.e[PD + 1][i];
    }
  }
  const int seq = seq_ld;
  end = cs >= 0 ? min(start + mylen, seq) : 0;   // (mk_Lv1deal2) the slice's own length
  if (s > 0 && start >= seq) {                  // a slice past the request: an empty partial
    if (tid < HKV * L * G) p.lse_part[(int64_t)blockIdx.x * HKV * (L * G) + tid] = -INFINITY;
    if (VP1) asm volatile("cp.async.wait_all;\n" ::: "memory");   // (its staged entries land in its shared memory)
    __syncthreads();                           // (mk_qbsync4) qbar1's init (CTA-uniform exit)
    asm volatile("{\n .reg .pred q;\n W1: mbarrier.try_wait.parity.shared::cta.b64 q, [%0], 0;\n @!q bra W1;\n}\n" :: "r"(qbar1) : "memory");
    return;
  }
  nblk = end > start ? (end - start + BN - 1) / BN : 0;
  nb = nblk + (s == 0 ? 1 : 0);
  // Pair path: a slice of whole cached blocks, an even count >= 6 (batch 1's slices but the last; slice 0 holds new keys).
  const bool pr = VP1 && s > 0 && nblk >= 6 && (nblk & 1) == 0 && end - start == nblk * BN;
  for (int z = tid; z < HKV * (pr ? 4 : 2) * 32; z += NT2) {   // rows 64..71 of each V^T buffer: E4M3 ones (0x38), then zeros
    const int buf = z >> 5, w16 = z & 31;
    const uint32_t v = w16 < 4 ? 0x38383838u : 0u;
    *reinterpret_cast<uint4*>(smem + (pr ? OFF_VT1 : OFF_VT) + buf * VT_BUF + 64 * 64 + w16 * 16) = make_uint4(v, v, v, v);
  }

  if (s == 0 && nkt) {
    const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&nkk);
    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&nvv);
    float ss = 0.f;
#pragma unroll
    for (int e2 = 0; e2 < 4; ++e2) { const float2 f = __bfloat1622float2(k2[e2]); ss += f.x * f.x + f.y * f.y; }
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    ss += __shfl_xor_sync(0xffffffff, ss, 4);
    const float kr = rsqrtf(ss / D + 1e-5f) / k_scale, vi = 1.f / v_scale;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const float2 a0 = __bfloat1622float2(k2[2 * c]), a1 = __bfloat1622float2(k2[2 * c + 1]);
      const float2 b0 = __bfloat1622float2(v2[2 * c]), b1 = __bfloat1622float2(v2[2 * c + 1]);
      nkq[c] = f32x2_to_e4m3x2(a0.x * kr, a0.y * kr) | (f32x2_to_e4m3x2(a1.x * kr, a1.y * kr) << 16);
      nvq[c] = f32x2_to_e4m3x2(b0.x * vi, b0.y * vi) | (f32x2_to_e4m3x2(b1.x * vi, b1.y * vi) << 16);
    }
    const int byte = nhh * D + ne8 * 8;
    *reinterpret_cast<uint2*>(p.kc + ncrow * ROWB + byte) = make_uint2(nkq[0], nkq[1]);
    *reinterpret_cast<uint2*>(p.vc + ncrow * ROWB + byte) = make_uint2(nvq[0], nvq[1]);
  }
  uint32_t doff1[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) doff1[i] = doff[i] + (wg ? (uint32_t)(OFF_V1 - OFF_V) : 0u);
  auto iss1 = [&](int j, const int (&e)[4]) {
    const uint32_t so = (uint32_t)((j % S1) * KV_STAGE);
#pragma unroll
    for (int i = 0; i < 4; ++i) cp_async16f(doff1[i] + so, row_addr_r(cb, (uint32_t)e[i], p.rowb));
  };
  int eN0[4], eN1[4];                          // pair path: the entries of the next pair to copy
  if (!pr) {
#pragma unroll
    for (int j = 0; j < PD; ++j) issue(j, e0[j]);
  } else {
    iss1(0, e0[0]); iss1(1, e0[1]);
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  }
  // This head's queries as E4M3 A fragments: warp wi owns rows 16 wi + gid (+8).
  const float escale = p.qk_scale * k_scale;
  uint32_t qa[2][4];
  {
    float x[2][16];
    __syncthreads();                           // (mk_qbsync4) qbar1's init before any warp waits on it
    asm volatile("{\n .reg .pred q;\n W2: mbarrier.try_wait.parity.shared::cta.b64 q, [%0], 0;\n @!q bra W2;\n}\n" :: "r"(qbar1) : "memory");
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
#pragma unroll
      for (int q4 = 0; q4 < 4; ++q4) {
        uint2 v = *reinterpret_cast<const uint2*>(smem + OFFQ1 + ((2 * wi + rh) * HKV + wg) * 1024 + gid * (D * 2) +
                                                        ((q4 >> 1) * 32 + (q4 & 1) * 16 + tig * 4) * 2);
        float2 f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.y));
        x[rh][4 * q4] = f0.x; x[rh][4 * q4 + 1] = f0.y; x[rh][4 * q4 + 2] = f1.x; x[rh][4 * q4 + 3] = f1.y;
      }
    }
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) ss += x[rh][i] * x[rh][i];
      ss += __shfl_xor_sync(0xffffffff, ss, 1);
      ss += __shfl_xor_sync(0xffffffff, ss, 2);
      float r = rsqrtf(ss / D + 1e-5f);
#pragma unroll
      for (int i = 0; i < 16; ++i) x[rh][i] *= r;
    }
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
#pragma unroll
      for (int up = 0; up < 2; ++up)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          const float* y = &x[rh][4 * (ks * 2 + up)];
          qa[ks][up * 2 + rh] = f32x2_to_e4m3x2(y[0], y[1]) | (f32x2_to_e4m3x2(y[2], y[3]) << 16);
        }
  }
  if (pr) {                                      // (mk_v1b DELAY) pair 1's copies after the query math: pair 0's go first
    iss1(2, e0[2]); iss1(3, ea);
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  }
  float o[36];                             // P.V (32), then the row sums (columns 64.. of a 72-wide V)
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = 0.f;
  float msc[2] = {-INFINITY, -INFINITY};
  uint32_t pa[2][4];
  const int tok0 = 2 * wi;
  // This head's V tiles (ldmatrix rows of stage 0) and V^T words, as in verify_full_kernel (its x[2 h + cq], buffer 2 h + q).
  uint32_t lvo[2];
  {
    const int key = 16 * wi + 8 * ((lane >> 3) & 1) + (lane & 7);
#pragma unroll
    for (int cq = 0; cq < 2; ++cq) lvo[cq] = sb + OFF_V + swz(key, (2 * (2 * wg + cq) + (lane >> 4)) * 16);
  }
  int stbo = OFF_VT + wg * 2 * VT_BUF + 128 * gid + ((wi ^ (gid & 3)) << 4) + 4 * tig;
  uint64_t kd0 = desc_sw128(sb + OFF_K) + (uint64_t)((wg * D) >> 4), vtd0 = desc_sw64(sb + OFF_VT + wg * 2 * VT_BUF);
  auto ld_v = [&](int j, uint32_t (&x)[2][4]) {
    const uint32_t so = (uint32_t)((j % S) * KV_STAGE);
#pragma unroll
    for (int cq = 0; cq < 2; ++cq) ldsm_x4_t(x[cq], lvo[cq] + so);
  };
  auto st_v = [&](int j, const uint32_t (&x)[2][4]) {
    uint8_t* vt = smem + (stbo + (j & 1) * VT_BUF);
#pragma unroll
    for (int cq = 0; cq < 2; ++cq)
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const uint32_t* r = x[cq];
        *reinterpret_cast<uint32_t*>(vt + 1024 * (2 * cq + q)) = prmt2(r[2 * q], r[2 * q + 1], 0x6420);
        *reinterpret_cast<uint32_t*>(vt + 1024 * (2 * cq + q) + 64) = prmt2(r[2 * q], r[2 * q + 1], 0x7531);
      }
  };
  if (pr) {
    // Two blocks per step: pair q = blocks 2q, 2q + 1 in stages (2q) % S1, (2q + 1) % S1, V^T buffers 2 (q & 1) + {0, 1}.
    uint32_t lvo1[2];
#pragma unroll
    for (int cq = 0; cq < 2; ++cq) lvo1[cq] = lvo[cq] + (uint32_t)(OFF_V1 - OFF_V);
    const int stbo1 = stbo - OFF_VT - wg * 2 * VT_BUF + OFF_VT1 + wg * 4 * VT_BUF;
    const uint64_t vtd1 = desc_sw64(sb + OFF_VT1 + wg * 4 * VT_BUF);
    auto ld_v1 = [&](int j, uint32_t (&x)[2][4]) {
      const uint32_t so = (uint32_t)((j % S1) * KV_STAGE);
#pragma unroll
      for (int cq = 0; cq < 2; ++cq) ldsm_x4_t(x[cq], lvo1[cq] + so);
    };
    // Lanes gid >= 4 store their odd-byte row first: each store then covers all 32 banks (in the 64-byte swizzle rows
    // 2 gid and 2 gid + 8 share banks, so storing every lane's even row at once is a 2-way conflict).
    const uint32_t vsel = (gid & 4) ? 0x7531u : 0x6420u;
    const int voff = (gid & 4) ? 64 : 0;
    auto st_v1 = [&](int j, const uint32_t (&x)[2][4]) {
      uint8_t* vt = smem + (stbo1 + ((((j >> 1) & 1) << 1) + (j & 1)) * VT_BUF);
#pragma unroll
      for (int cq = 0; cq < 2; ++cq)
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const uint32_t* r = x[cq];
          *reinterpret_cast<uint32_t*>(vt + 1024 * (2 * cq + q) + voff) = prmt2(r[2 * q], r[2 * q + 1], vsel);
          *reinterpret_cast<uint32_t*>(vt + 1024 * (2 * cq + q) + (voff ^ 64)) = prmt2(r[2 * q], r[2 * q + 1], vsel ^ 0x1111u);
        }
    };
    uint32_t sA[16], sB[16];
    uint32_t pa2[2][4], pb[2][4];
    float o2[36], msc2[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int z = 0; z < 36; ++z) o2[z] = 0.f;
    reg_fence(o2);
    const int npairs = nblk >> 1;
    const uint32_t a2f = h2u(escale * (8.f / 128.f), escale * (8.f / 128.f));
    for (int q = 0; q < npairs; ++q) {
#pragma unroll
      for (int kq = 0; kq < 4; ++kq) asm volatile("" : "+r"(doff1[kq]));
      asm volatile("" : "+r"(lvo1[0]), "+r"(lvo1[1]), "+l"(cb), "+l"(kd0), "+l"(ptb));
      const int i = 2 * q;
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");   // pair q's copies (this thread's); pair q + 1's may fly
      __syncthreads();                         // everyone's copies of pair q; everyone past pair q - 1 (its stages refill now)
      {                                        // (P.V of pair q - 1 may still run: the Q.K queues behind it; P.V reads o2,
                                               // pa2 / pb and the other parity's V^T buffers, none of which this writes)
        const uint64_t ka = kd0 + (uint64_t)((i % S1) * (KV_STAGE >> 4));   // blocks i, i + 1: stages i % S1 and the next
        wg_fence();
        wgmma_qk32w(sA, sB, qa[0], ka);
        wgmma_qk32(sA, sB, qa[1], ka + (32 >> 4));
        wg_commit();
      }
      if (q + 2 < npairs) {                    // pair q + 2's entries from shared memory (staged; past NPT1, from the table)
        if (i + 5 < NPTS / BN) {
          const int4 x0 = *reinterpret_cast<const int4*>(smem + OFF_PT1 + ((i + 4) * BN + 4 * prg) * 4);
          const int4 x1 = *reinterpret_cast<const int4*>(smem + OFF_PT1 + ((i + 5) * BN + 4 * prg) * 4);
          eN0[0] = x0.x; eN0[1] = x0.y; eN0[2] = x0.z; eN0[3] = x0.w;
          eN1[0] = x1.x; eN1[1] = x1.y; eN1[2] = x1.z; eN1[3] = x1.w;
        } else {
          load_pt(i + 4, eN0); load_pt(i + 5, eN1);
        }
        iss1(i + 4, eN0); iss1(i + 5, eN1);
      }
      asm volatile("cp.async.commit_group;\n" ::: "memory");   // (empty past the last pairs: the wait above counts groups)
      wg_wait<0>();                            // P.V of pair q - 1 and Q.K of the pair done
      reg_fence16(sA); reg_fence16(sB);
      reg_fence(o2); reg_fence(pa2); reg_fence(pb);
      {                                        // the pair's V^T beside its softmax (one basic block: they interleave)
        uint32_t vx[2][4], vy[2][4];
        ld_v1(i, vx); ld_v1(i + 1, vy);
        softmax16x2f(sA, sB, o2, msc2, pa2, pb, escale, a2f);
        st_v1(i, vx); st_v1(i + 1, vy);
      }
      fence_async_smem();                      // this thread's V^T words, for the P.V wgmmas
      asm volatile("bar.sync %0, 128;\n" :: "r"(1 + wg) : "memory");   // the warpgroup's V^T of the pair
      reg_fence(o2); reg_fence(pa2); reg_fence(pb);
      {
        const uint64_t va = vtd1 + (uint64_t)(((((q & 1) << 1)) * VT_BUF) >> 4), vb2 = va + (uint64_t)(VT_BUF >> 4);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) wgmma_pv8(o2, pa2[kk], va + ((kk * 32) >> 4));
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) wgmma_pv8(o2, pb[kk], vb2 + ((kk * 32) >> 4));
        wg_commit();
      }
    }
    wg_wait<0>();
    reg_fence(o2);
    // Partials: rows 16 wi + gid (+8) of head wg, normalized, and their log2-sum-exp.
  #pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      float lt = __shfl_sync(0xffffffff, o2[32 + 2 * rh], lane & ~3);
      float inv = lt > 0.f ? 1.f / lt : 0.f;
      int r = 16 * wi + gid + 8 * rh;
      int64_t prow_i = ((int64_t)blockIdx.x * HKV + wg) * (L * G) + r;
      __half* dst = p.o_part + prow_i * D;
      // h[jj]: dims 8 jj + 2 tig, +1 of row r. Transpose each half of jj across the quad (lane t: E(t, j) -> E(j, t)), so
      // lane t holds dims 8 t .. 8 t + 7 (h[0..3]) and 8 (t + 4) .. (h[4..7]): two 16-byte stores of whole sectors.
      uint32_t h[8];
  #pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        const __half2 v = __floats2half2_rn(o2[4 * jj + 2 * rh] * inv, o2[4 * jj + 2 * rh + 1] * inv);
        h[jj] = *reinterpret_cast<const uint32_t*>(&v);
      }
      const bool t1 = tig & 1, t2 = tig & 2;
  #pragma unroll
      for (int q = 0; q < 2; ++q) {
        uint32_t* e = h + 4 * q;
        uint32_t x = t1 ? e[0] : e[1], y = __shfl_xor_sync(0xffffffff, x, 1);
        if (t1) e[0] = y; else e[1] = y;
        x = t1 ? e[2] : e[3]; y = __shfl_xor_sync(0xffffffff, x, 1);
        if (t1) e[2] = y; else e[3] = y;
        const uint32_t x0 = t2 ? e[0] : e[2], x1 = t2 ? e[1] : e[3];
        const uint32_t y0 = __shfl_xor_sync(0xffffffff, x0, 2), y1 = __shfl_xor_sync(0xffffffff, x1, 2);
        if (t2) { e[0] = y0; e[1] = y1; } else { e[2] = y0; e[3] = y1; }
        *reinterpret_cast<uint4*>(dst + 8 * (tig + 4 * q)) = make_uint4(e[0], e[1], e[2], e[3]);
      }
      if (tig == 0) p.lse_part[prow_i] = lt > 0.f ? msc2[rh] - PSH + log2f(lt) : -INFINITY;
    }
    return;
  } else {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(PD - 1) : "memory");
  __syncthreads();
  {
    uint32_t x[2][4];
    ld_v(0, x);
    st_v(0, x);
  }
  fence_async_smem();
  uint32_t sA[16], sB[16];
  auto qk = [&](uint32_t (&d)[16], int j) {
    const uint64_t kd = kd0 + (uint64_t)((j % S) * (KV_STAGE >> 4));
    wg_fence();
    wgmma_qk16w(d, qa[0], kd);
    wgmma_qk16(d, qa[1], kd + (32 >> 4), 1);
    wg_commit();
  };
  reg_fence(o);
  qk(sA, 0);
  wg_wait<0>();
  reg_fence16(sA);
  auto step = [&](int i, uint32_t (&c)[16], uint32_t (&n)[16]) {
#pragma unroll
    for (int k = 0; k < 4; ++k) asm volatile("" : "+r"(doff[k]));
    asm volatile("" : "+r"(lvo[0]), "+r"(lvo[1]), "+l"(cb), "+r"(stbo), "+l"(kd0), "+l"(vtd0), "+l"(ptb));
    const int q = i & 1;
    asm volatile("cp.async.wait_group %0;\n" :: "n"(PD - 2) : "memory");   // block i + 1's copies (this thread's)
    fence_async_smem();                    // they and this thread's V^T words of block i, for the wgmmas after the barrier
    __syncthreads();                       // everyone's copies of block i + 1; both heads' V^T of block i
    wg_wait<0>();                          // P.V of block i - 1 done
    reg_fence(o); reg_fence(pa);
    qk(n, i + 1 < nb ? i + 1 : i);         // past the last block: block i's again (its stage still holds it), unused
    load_pt(i + PD + 2, ec);
    uint32_t vx[2][4];
    ld_v(i + 1, vx);
    const int lim = end - (start + i * BN);
    const int mode = i == nblk ? 1 : (lim < BN ? 0 : 2);
    if (mode != 2) apply_mask16(c, mode, lim, tig, tok0);
    softmax16(c, o, msc, pa, escale);
    issue(i + PD, ea);                     // stage (i + PD) % S held block i - 1: done with before this step's barrier
#pragma unroll
    for (int k = 0; k < 4; ++k) { ea[k] = eb[k]; eb[k] = ec[k]; }
    st_v(i + 1, vx);                       // past the last block: into the idle buffer (harmless)
    wg_wait<0>();                          // Q.K of block i + 1 done
    reg_fence16(n);
    reg_fence(o); reg_fence(pa);
    {
      const uint64_t vd = vtd0 + (uint64_t)(q * (VT_BUF >> 4));
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) wgmma_pv8(o, pa[kk], vd + ((kk * 32) >> 4));
      wg_commit();
    }
  };
  // Steady state: block i and the blocks its step copies (i + PD) and looks up (i + PD + 2) are whole cached blocks.
  auto stepf = [&](int i, uint32_t (&c)[16], uint32_t (&n)[16]) {
#pragma unroll
    for (int k = 0; k < 4; ++k) asm volatile("" : "+r"(doff[k]));
    asm volatile("" : "+r"(lvo[0]), "+r"(lvo[1]), "+l"(cb), "+r"(stbo), "+l"(kd0), "+l"(vtd0), "+l"(ptb));
    const int q = i & 1;
    asm volatile("cp.async.wait_group %0;\n" :: "n"(PD - 2) : "memory");   // block i + 1's copies (this thread's)
    fence_async_smem();                    // they and this thread's V^T words of block i, for the wgmmas after the barrier
    __syncthreads();                       // everyone's copies of block i + 1; both heads' V^T of block i
    wg_wait<0>();                          // P.V of block i - 1 done
    reg_fence(o); reg_fence(pa);
    qk(n, i + 1);
    load_pt(i + PD + 2, ec);               // (the general lookup: ptxas sinks a plain unconditional load to the step's end)
    uint32_t vx[2][4];
    ld_v(i + 1, vx);
    softmax16(c, o, msc, pa, escale);
    {
      const uint32_t so = ((i + PD) % S) * KV_STAGE;
#pragma unroll
      for (int k = 0; k < 4; ++k) cp_async16f(doff[k] + so, row_addr_r(cb, (uint32_t)ea[k], p.rowb));
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) { ea[k] = eb[k]; eb[k] = ec[k]; }
    st_v(i + 1, vx);
    wg_wait<0>();                          // Q.K of block i + 1 done
    reg_fence16(n);
    reg_fence(o); reg_fence(pa);
    {
      const uint64_t vd = vtd0 + (uint64_t)(q * (VT_BUF >> 4));
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) wgmma_pv8(o, pa[kk], vd + ((kk * 32) >> 4));
      wg_commit();
    }
  };
  int i = 0;
  if (VP1) {                               // (an even count: the score buffers alternate in pairs)
    const int nfullc = end > start ? (end - start) / BN : 0;
    const int nfast = max(0, nfullc - (PD + 2)) & ~1;
    while (i < nfast) {
      stepf(i, sA, sB);
      stepf(i + 1, sB, sA);
      i += 2;
    }
  }
  while (i < nb) {
    step(i, sA, sB);
    if (++i >= nb) break;
    step(i, sB, sA);
    ++i;
  }
  }
  wg_wait<0>();
  reg_fence(o);
  // Partials: rows 16 wi + gid (+8) of head wg, normalized, and their log2-sum-exp.
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    float lt = __shfl_sync(0xffffffff, o[32 + 2 * rh], lane & ~3);
    float inv = lt > 0.f ? 1.f / lt : 0.f;
    int r = 16 * wi + gid + 8 * rh;
    int64_t prow_i = ((int64_t)blockIdx.x * HKV + wg) * (L * G) + r;
    __half* dst = p.o_part + prow_i * D;
    // h[jj]: dims 8 jj + 2 tig, +1 of row r. Transpose each half of jj across the quad (lane t: E(t, j) -> E(j, t)), so
    // lane t holds dims 8 t .. 8 t + 7 (h[0..3]) and 8 (t + 4) .. (h[4..7]): two 16-byte stores of whole sectors.
    uint32_t h[8];
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      const __half2 v = __floats2half2_rn(o[4 * jj + 2 * rh] * inv, o[4 * jj + 2 * rh + 1] * inv);
      h[jj] = *reinterpret_cast<const uint32_t*>(&v);
    }
    const bool t1 = tig & 1, t2 = tig & 2;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      uint32_t* e = h + 4 * q;
      uint32_t x = t1 ? e[0] : e[1], y = __shfl_xor_sync(0xffffffff, x, 1);
      if (t1) e[0] = y; else e[1] = y;
      x = t1 ? e[2] : e[3]; y = __shfl_xor_sync(0xffffffff, x, 1);
      if (t1) e[2] = y; else e[3] = y;
      const uint32_t x0 = t2 ? e[0] : e[2], x1 = t2 ? e[1] : e[3];
      const uint32_t y0 = __shfl_xor_sync(0xffffffff, x0, 2), y1 = __shfl_xor_sync(0xffffffff, x1, 2);
      if (t2) { e[0] = y0; e[1] = y1; } else { e[2] = y0; e[3] = y1; }
      *reinterpret_cast<uint4*>(dst + 8 * (tig + 4 * q)) = make_uint4(e[0], e[1], e[2], e[3]);
    }
    if (tig == 0) p.lse_part[prow_i] = lt > 0.f ? msc[rh] - PSH + log2f(lt) : -INFINITY;
  }
}

// (mk_Lvc2s) the counters' block for this call's stream (see the macros above): a stream's first launch takes one from a
// pool of 64 zeroed at the module's first launch outside a capture (one device sync orders that zero-fill before any
// stream's use); under a capture with no pool yet, or past 64 streams, the module's own g_vcb0 (one call in flight).
static int* vcb_cur() {
  static std::mutex mu;
  static std::unordered_map<uint64_t, int*> blk;
  static std::vector<int*> spare[16];
  static std::vector<at::Tensor> keep;
  static bool made[16] = {};
  int dev = 0;
  cudaGetDevice(&dev);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const uint64_t key = ((uint64_t)dev << 56) ^ (uint64_t)reinterpret_cast<uintptr_t>(st);
  std::lock_guard<std::mutex> lk(mu);
  auto it = blk.find(key);
  if (it != blk.end()) return it->second;
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  cudaStreamIsCapturing(st, &cs);
  if (dev < 16 && !made[dev] && cs == cudaStreamCaptureStatusNone) {
    keep.push_back(at::zeros({64 * VCB_INTS}, at::TensorOptions().dtype(at::kInt).device(at::kCUDA, dev)));
    cudaDeviceSynchronize();
    int* base = keep.back().data_ptr<int>();
    for (int i = 63; i >= 0; --i) spare[dev].push_back(base + (size_t)i * VCB_INTS);
    made[dev] = true;
  }
  int* b = nullptr;
  if (dev < 16 && !spare[dev].empty()) { b = spare[dev].back(); spare[dev].pop_back(); }
  else cudaGetSymbolAddress(reinterpret_cast<void**>(&b), g_vcb0);
  blk[key] = b;
  return b;
}

}  // namespace

void set_prof(torch::Tensor buf) {
  cudaMemcpyFromSymbol(buf.data_ptr(), g_prof, sizeof(unsigned long long) * 16, 0, cudaMemcpyDeviceToDevice);
  unsigned long long z[16] = {0};
  cudaMemcpyToSymbol(g_prof, z, sizeof(z));
}

// (mk_Lvwspdl) verify_ws with programmatic stream serialization (after the table expansion; it waits in its producer)
template <typename K>
static void ws_pdl_launch(K kern, dim3 grid, const Params& p) {
  cudaLaunchConfig_t lc = {};
  lc.gridDim = grid; lc.blockDim = dim3(2 * NT, 1, 1); lc.dynamicSmemBytes = SMEM_WS;
  lc.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute la[1];
  la[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  la[0].val.programmaticStreamSerializationAllowed = 1;
  lc.attrs = la; lc.numAttrs = 1;
  cudaLaunchKernelEx(&lc, kern, p);
}

void verify_full(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
                 torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
                 torch::Tensor lse_part, int64_t page, int64_t split, int64_t num_splits, double qk_scale, int64_t hq,
                 torch::Tensor meta, int64_t pdl) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(verify_full_kernel<0, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(verify_full_kernel<0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(verify_full_kernel<1, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(verify_full_kernel<0, 0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(verify_full_kernel<0, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(verify_ws_kernel<0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);
    cudaFuncSetAttribute(verify_ws_kernel<0, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);   // (mk_ws64)
    cudaFuncSetAttribute(verify_ws_kernel<0, 1, 1, 0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);   // (mk_ws64pt4)
    cudaFuncSetAttribute(verify_ws_kernel<0, 1, 0, 0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);
    cudaFuncSetAttribute(verify_ws_kernel<0, 1, 0, 0, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);   // (mk_Lvpg)
    cudaFuncSetAttribute(verify_ws_kernel<0, 1, 1, 0, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);   // (mk_Lvpg)
    cudaFuncSetAttribute(verify_ws_kernel<0, 1, 0, 0, 1, 0, 1, 0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);   // (mk_Lva64)
    cudaFuncSetAttribute(verify_ws_kernel<0, 1, 0, 0, 1, 1, 1, 0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);   // (mk_Lva64)
    cudaFuncSetAttribute(verify_ws_kernel<0, 1, 1, 0, 1, 0, 1, 0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);   // (mk_Lva64)
    cudaFuncSetAttribute(verify_ws_kernel<0, 1, 1, 0, 1, 1, 1, 0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);   // (mk_Lva64)
    cudaFuncSetAttribute(verify1_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM1M);   // (mk_Lob1n)
    cudaFuncSetAttribute(verify1_kernel<0>, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(verify1_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM1M);   // (mk_Lob1n)
    cudaFuncSetAttribute(verify1_kernel<1>, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(verify1_kernel<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM1M);   // (mk_v1pg)   // (mk_Lob1n)
    cudaFuncSetAttribute(verify1_kernel<3>, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(verify1_kernel<1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM1M);   // (mk_Lv1multi, mk_Lob3n)
    cudaFuncSetAttribute(verify1_kernel<3, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM1M);   // (mk_Lob2pg, mk_Lob3n)
    cudaFuncSetAttribute(verify1_kernel<1, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared);   // (mk_Lob3c)
    cudaFuncSetAttribute(verify1_kernel<3, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared);   // b1m beside it
    attr = true;
  }
  Params p;
  p.vcb = vcb_cur();   // (mk_Lvc2s) this stream's counter block
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = qkv.stride(0);
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = pt.data_ptr<int>();
  p.pt_stride = pt.stride(0);
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.o_part = reinterpret_cast<__half*>(o_part.data_ptr());
  TORCH_CHECK(o_part.scalar_type() == at::kHalf, "verify_full: FP16 partials");
  p.lse_part = lse_part.data_ptr<float>();
  p.page_shift = 31 - __builtin_clz((unsigned)page);
  p.ptw = (int)(pt.size(1) << p.page_shift);
  p.rowb = 128;
  p.split = (int)split; p.num_splits = (int)num_splits; p.qk_scale = (float)qk_scale; p.hq = (int)hq;
  TORCH_CHECK(seq_lens.size(0) <= 64, "verify_full (balanced): batch <= 64");
  p.num_splits = (int)seq_lens.size(0);
  p.meta = meta.data_ptr<int>();
  p.pdl = (int)pdl;                              // (mk_Lvwspdl)
  dim3 grid((unsigned)num_splits);                       // num_splits = the CTA count
  if (split == 1 && p.num_splits >= 2 && p.num_splits <= 4 && p.page_shift == 0 && (p.pt_stride & 3) == 0) {   // (mk_Lv1multi, mk_Lob4)
    if (pdl) {                                 // (mk_Lv1pdl) after the table expansion: launched early, waits for it
      cudaLaunchConfig_t lc = {};
      lc.gridDim = grid; lc.blockDim = dim3(NT2, 1, 1); lc.dynamicSmemBytes = SMEM1M;   // (mk_Lob3n)
      lc.stream = at::cuda::getCurrentCUDAStream();
      cudaLaunchAttribute la[1];
      la[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      la[0].val.programmaticStreamSerializationAllowed = 1;
      lc.attrs = la; lc.numAttrs = 1;
      cudaLaunchKernelEx(&lc, verify1_kernel<1, 1>, mkp1(p, (int)grid.x));
    } else
      verify1_kernel<1, 1><<<grid, NT2, SMEM1M, at::cuda::getCurrentCUDAStream()>>>(mkp1(p, (int)grid.x));
  } else if (split == 1 && p.num_splits >= 2 && p.num_splits <= 4 && p.page_shift >= 2 && p.page_shift <= 6)   // (mk_Lob2pg, mk_Lob3, mk_Lob4) pages
    verify1_kernel<3, 1><<<grid, NT2, SMEM1M, at::cuda::getCurrentCUDAStream()>>>(mkp1(p, (int)grid.x));   // of 4..64 rows
  else if (p.num_splits == 1)
    if (p.page_shift == 0 && (reinterpret_cast<uintptr_t>(p.pt) & 15) == 0) {   // (mk_Lrob2 V1ANY) one request: row 0 only
      if (pdl) {                                 // (mk_Lv1pdl) after the table expansion: launched early, waits for it
        cudaLaunchConfig_t lc = {};
        lc.gridDim = grid; lc.blockDim = dim3(NT2, 1, 1); lc.dynamicSmemBytes = SMEM1M;   // (mk_Lob1n)
        lc.stream = at::cuda::getCurrentCUDAStream();
        cudaLaunchAttribute la[1];
        la[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        la[0].val.programmaticStreamSerializationAllowed = 1;
        lc.attrs = la; lc.numAttrs = 1;
        cudaLaunchKernelEx(&lc, verify1_kernel<1>, mkp1(p, (int)grid.x));
      } else
        verify1_kernel<1><<<grid, NT2, SMEM1M, at::cuda::getCurrentCUDAStream()>>>(mkp1(p, (int)grid.x));
    } else if (p.page_shift >= 2)              // (mk_v1pg) paged, pages >= 4: the pair path on the table as it is
      verify1_kernel<3><<<grid, NT2, SMEM1M, at::cuda::getCurrentCUDAStream()>>>(mkp1(p, (int)grid.x));
    else
      verify1_kernel<0><<<grid, NT2, SMEM1M, at::cuda::getCurrentCUDAStream()>>>(mkp1(p, (int)grid.x));
  else if (p.num_splits > 32)
    if (p.page_shift == 0 && (p.pt_stride & 3) == 0 && (reinterpret_cast<uintptr_t>(p.pt) & 15) == 0 && kc.numel() <= ((int64_t)1 << 32))   // (mk_ws64) 33-64 requests on verify_ws too; (mk_Lptal)
      { if (pdl) ws_pdl_launch(verify_ws_kernel<0, 1, 1>, grid, p);   // (mk_Lvwspdl)
        else verify_ws_kernel<0, 1, 1><<<grid, 2 * NT, SMEM_WS, at::cuda::getCurrentCUDAStream()>>>(p); }
    else if (p.page_shift == 0 && kc.numel() <= ((int64_t)1 << 32))   // (mk_ws64pt4) any stride: 4-byte entry copies
      { if (pdl) ws_pdl_launch(verify_ws_kernel<0, 1, 1, 0, 1>, grid, p);   // (mk_Lvwspdl)
        else verify_ws_kernel<0, 1, 1, 0, 1><<<grid, 2 * NT, SMEM_WS, at::cuda::getCurrentCUDAStream()>>>(p); }
    else if (p.page_shift >= 2 && p.page_shift <= 6 && kc.numel() <= ((int64_t)1 << 32))   // (mk_Lvpg) pages of 4..64 rows
      verify_ws_kernel<0, 1, 1, 0, 1, 1><<<grid, 2 * NT, SMEM_WS, at::cuda::getCurrentCUDAStream()>>>(p);
    else if (p.page_shift == 0 && kc.numel() > ((int64_t)1 << 32) && kc.numel() < ((int64_t)1 << 38))   // (mk_Lva64) 33-64 requests past 4 GiB
      { if (pdl) ws_pdl_launch(verify_ws_kernel<0, 1, 1, 0, 1, 0, 1, 0, 1>, grid, p);
        else verify_ws_kernel<0, 1, 1, 0, 1, 0, 1, 0, 1><<<grid, 2 * NT, SMEM_WS, at::cuda::getCurrentCUDAStream()>>>(p); }
    else if (p.page_shift >= 2 && p.page_shift <= 6 && kc.numel() > ((int64_t)1 << 32) && kc.numel() < ((int64_t)1 << 38))   // (mk_Lva64)
      verify_ws_kernel<0, 1, 1, 0, 1, 1, 1, 0, 1><<<grid, 2 * NT, SMEM_WS, at::cuda::getCurrentCUDAStream()>>>(p);
    else if (p.page_shift == 0 && (p.pt_stride & 3) == 0 && (reinterpret_cast<uintptr_t>(p.pt) & 15) == 0)   // (mk_Lptal)
      verify_full_kernel<0, 1, 1><<<grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
    else
      verify_full_kernel<0, 0, 1><<<grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
  else
    if (p.page_shift == 0 && (p.pt_stride & 3) == 0 && (reinterpret_cast<uintptr_t>(p.pt) & 15) == 0 && kc.numel() <= ((int64_t)1 << 32))   // (mkvwsl --off32: 32-bit row offsets); (mk_Lptal)
      { if (pdl) ws_pdl_launch(verify_ws_kernel<0, 1>, grid, p);   // (mk_Lvwspdl)
        else verify_ws_kernel<0, 1><<<grid, 2 * NT, SMEM_WS, at::cuda::getCurrentCUDAStream()>>>(p); }
    else if (p.page_shift == 0 && kc.numel() <= ((int64_t)1 << 32))   // (mk_Lrob2 PT4) any stride: 4-byte entry copies
      { if (pdl) ws_pdl_launch(verify_ws_kernel<0, 1, 0, 0, 1>, grid, p);   // (mk_Lvwspdl)
        else verify_ws_kernel<0, 1, 0, 0, 1><<<grid, 2 * NT, SMEM_WS, at::cuda::getCurrentCUDAStream()>>>(p); }
    else if (p.page_shift >= 2 && p.page_shift <= 6 && kc.numel() <= ((int64_t)1 << 32))   // (mk_Lvpg) pages of 4..64 rows
      verify_ws_kernel<0, 1, 0, 0, 1, 1><<<grid, 2 * NT, SMEM_WS, at::cuda::getCurrentCUDAStream()>>>(p);
    else if (p.page_shift == 0 && kc.numel() > ((int64_t)1 << 32) && kc.numel() < ((int64_t)1 << 38))   // (mk_Lva64) 2-32 requests past 4 GiB
      { if (pdl) ws_pdl_launch(verify_ws_kernel<0, 1, 0, 0, 1, 0, 1, 0, 1>, grid, p);
        else verify_ws_kernel<0, 1, 0, 0, 1, 0, 1, 0, 1><<<grid, 2 * NT, SMEM_WS, at::cuda::getCurrentCUDAStream()>>>(p); }
    else if (p.page_shift >= 2 && p.page_shift <= 6 && kc.numel() > ((int64_t)1 << 32) && kc.numel() < ((int64_t)1 << 38))   // (mk_Lva64)
      verify_ws_kernel<0, 1, 0, 0, 1, 1, 1, 0, 1><<<grid, 2 * NT, SMEM_WS, at::cuda::getCurrentCUDAStream()>>>(p);
    else
      verify_full_kernel<0, 0><<<grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
}

namespace vm {
// Merge of the balanced verify-full partials (batch > 1): CTA (request b, head h, rows 16 g .. 16 g + 15), thread (row r,
// eighth e: dims 8 e .. 8 e + 7). The deal (which CTAs hold request b) is worked out again from the lengths before the
// programmatic-dependent-launch wait, so after it the request's partial rows and log2-sum-exps come in one round trip.
constexpr int D = 64, HKV = 2, G = 8, L = 8, R = G * L, RPC = 16, NT = RPC * 8, NSC = 10;
__device__ __forceinline__ float ex2f(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
template <int W2, int NKP = 1, int ZG = 0>   // (mk_Ldpz) ZG 1: chunk blockIdx.y of a z-grid dp call; W2 1: 33-64 requests (two a lane in the deal's scans); (mk_Ldpv) NKP: dp virtual requests
__global__ void __launch_bounds__(NT, 2) merge_kernel(int* vcb, const __half* __restrict__ o_part, const float* __restrict__ lse_part,
    const int* __restrict__ seq_lens, int B, int C, const __nv_bfloat16* __restrict__ qkv, int64_t qkv_stride,
    const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out, int hq, float eps, int npass) {
  int* vc_ = g_vcnt;                             // (mk_Ldpz) ZG: chunk blockIdx.y (zsplit; B, C: the call's requests, CTAs):
  if constexpr (ZG) {                            // its CTAs (request b < its virtual ones), rows, slots, counter rows
    int z = blockIdx.y, c0z, cz, zlo, zb, zs;
    zsplit<NKP>(seq_lens, B, C, -1, z, c0z, cz, zlo, zb, zs);
    if ((int)blockIdx.x >= zb * HKV * (R / RPC)) return;
    seq_lens += zlo; qkv += (int64_t)zlo * L * qkv_stride; out += (int64_t)zlo * L * hq * D;
    o_part += (int64_t)zs * HKV * R * D; lse_part += (int64_t)zs * HKV * R;
    B = zb; C = cz; vc_ = g_vcntz + 128 * z;
  }
  const int ngr = R / RPC;
  const int b = blockIdx.x / (HKV * ngr), h = (blockIdx.x / ngr) % HKV, g = blockIdx.x % ngr;
  const int tid = threadIdx.x, lane = tid & 31;
  const int r = g * RPC + (tid >> 3), e = tid & 7;
  __shared__ int s_first, s_n;
  if (tid < 32 && W2) {                         // 33-64 requests: requests lane and lane + 32
    const int units = lane < B ? (seq_lens[lane / NKP] + 63) / 64 + 1 : 0;
    const int units2 = lane + 32 < B ? (seq_lens[(lane + 32) / NKP] + 63) / 64 + 1 : 0;
    int U = units + (lane > 0 && lane < B ? 14 : 0), U2 = units2 + (lane + 32 < B ? 14 : 0);
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int v = __shfl_up_sync(0xffffffff, U, off), v2 = __shfl_up_sync(0xffffffff, U2, off);
      if (lane >= off) { U += v; U2 += v2; }
    }
    U2 += __shfl_sync(0xffffffff, U, 31);
    const int T = __shfl_sync(0xffffffff, U2, 31);
    U -= units;
    U2 -= units2;
    if (lane == b) {
      const int cf = (int)(((long long)(U + 1) * C - 1) / T), cl = (int)(((long long)(U + units) * C - 1) / T);
      s_first = cf + b; s_n = cl - cf + 1;
    }
    if (lane + 32 == b) {
      const int cf = (int)(((long long)(U2 + 1) * C - 1) / T), cl = (int)(((long long)(U2 + units2) * C - 1) / T);
      s_first = cf + b; s_n = cl - cf + 1;
    }
  }
  if (tid < 32 && !W2) {                                // the verify kernel's deal (see verify_full_kernel), lane = request
    const int units = lane < B ? (seq_lens[lane / NKP] + 63) / 64 + 1 : 0;
    int U = units + (lane > 0 && lane < B ? 14 : 0);   // the verify kernel's positions (phantom units, SEG_R)
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) { const int v = __shfl_up_sync(0xffffffff, U, off); if (lane >= off) U += v; }
    const int T = __shfl_sync(0xffffffff, U, 31);
    U -= units;
    // CTA holding unit u: the largest c with floor(c T / C) <= u, i.e. floor(((u + 1) C - 1) / T)
    const int cf = (int)(((long long)(U + 1) * C - 1) / T), cl = (int)(((long long)(U + units) * C - 1) / T);
    if (lane == b) { s_first = cf + b; s_n = cl - cf + 1; }   // slots cf + b .. cl + b
  }
  const int tok = (b / NKP) * L + r / G, qh = HKV * G * (b % NKP) + h * G + r % G;   // (mk_Ldpv) the real row and head
  const uint4 graw = *reinterpret_cast<const uint4*>(qkv + (int64_t)tok * qkv_stride + (hq + 2 * HKV * NKP) * D + qh * D + 8 * e);
  const float vs = *v_scale;
  __syncthreads();
  const int first = s_first, n = s_n;
  // The request's slices, not the whole verify grid: CTAs of requests that finish early merge while others still run.
  int done_cnt = 0;                              // the CTAs of this request past their spin, before this one
  for (int pass = 0; pass < npass; ++pass) {   // pass 0 over no partials: the code gets cached while the request runs
  const bool real = pass == npass - 1;
  if (real && tid == 0) {
    int c;
    while (true) {
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(c) : "l"(vc_ + b) : "memory");
      if (c >= n) break;
      __nanosleep(64);
    }
  }
  if (real) __syncthreads();
  // Count this CTA in now (its value is read at the end, so the round trip overlaps the loads): the last of the
  // request's CTAs to count in resets its counters for the next call; every CTA has passed its spin by then.
  if (real && tid == 0) done_cnt = atomicAdd(vc_ + 64 + b, 1);
  const int nn = real ? n : 0;
  float m = -INFINITY, l = 0.f, acc[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) acc[k] = 0.f;
  for (int s0 = 0; s0 == 0 || s0 < nn; s0 += NSC) {
    float ls[NSC];
    uint4 po[NSC];
#pragma unroll
    for (int j = 0; j < NSC; ++j) {              // every load of the round first
      const int sl = s0 + j;
      const int64_t pr = ((int64_t)(first + sl) * HKV + h) * R + r;
      ls[j] = sl < nn ? __ldcg(lse_part + pr) : -INFINITY;
      po[j] = sl < nn ? __ldcg(reinterpret_cast<const uint4*>(o_part + pr * D + 8 * e)) : make_uint4(0, 0, 0, 0);
    }
    float mx = m;
#pragma unroll
    for (int j = 0; j < NSC; ++j) mx = fmaxf(mx, ls[j]);
    const float ms = mx == -INFINITY ? 0.f : mx;
    const float al = ex2f(m - ms);
    l *= al;
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] *= al;
#pragma unroll
    for (int j = 0; j < NSC; ++j) {
      const bool ok = ls[j] > -INFINITY;          // an empty slice's rows are never written: never read them
      const float w = ok ? ex2f(ls[j] - ms) : 0.f;
      l += w;
      const __half2* p2 = reinterpret_cast<const __half2*>(&po[j]);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f = ok ? __half22float2(p2[k]) : make_float2(0.f, 0.f);
        acc[2 * k] += w * f.x; acc[2 * k + 1] += w * f.y;
      }
    }
    m = mx;
  }
  const float inv = l > 0.f ? vs / l : 0.f;
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) { acc[k] *= inv; ss += acc[k] * acc[k]; }
  ss += __shfl_xor_sync(0xffffffff, ss, 1);
  ss += __shfl_xor_sync(0xffffffff, ss, 2);
  ss += __shfl_xor_sync(0xffffffff, ss, 4);
  const float rr = rsqrtf(ss / D + eps);
  const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
  uint4 o4;
  uint32_t* ow = reinterpret_cast<uint32_t*>(&o4);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 gf = __bfloat1622float2(g2[k]);
    const __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * k] * rr / (1.f + __expf(-gf.x)), acc[2 * k + 1] * rr / (1.f + __expf(-gf.y)));
    ow[k] = *reinterpret_cast<const uint32_t*>(&v);
  }
  if (real) *reinterpret_cast<uint4*>(out + (int64_t)tok * (hq * D) + qh * D + 8 * e) = o4;
  }
  if (tid == 0 && done_cnt == HKV * ngr - 1) { vc_[b] = 0; vc_[64 + b] = 0; }   // next call
}
}  // namespace vm
namespace vm3 {
// (vm3: few requests) Merge of the balanced verify-full partials (batch > 1): CTA (request b, head h, rows 16 g .. 16 g + 15), thread (row r,
// eighth e: dims 8 e .. 8 e + 7). The deal (which CTAs hold request b) is worked out again from the lengths before the
// programmatic-dependent-launch wait, so after it the request's partial rows and log2-sum-exps come in one round trip.
constexpr int D = 64, HKV = 2, G = 8, L = 8, R = G * L, RPC = 4, NG = 4, MAXS = 6, NT = RPC * 32;
__device__ __forceinline__ float ex2f(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
// CTA (request b, head h, rows 16 g .. 16 g + 15): warp w = row 16 g + w, lane = (dims chunk e = lane & 7: 8 e .. 8 e + 7,
// slice group sg = lane >> 3): slices sg, sg + NG, ... (MAXS a round, every load of a round first); the warp's NG groups
// meet by shuffles (xor 8, 16), and its first 8 lanes normalize, RMS-normalize, gate and store the row.
template <int NKP = 1>   // (mk_Ldpv) NKP: dp virtual requests
__global__ void __launch_bounds__(NT, 512 / NT) merge_kernel(int* vcb, const __half* __restrict__ o_part, const float* __restrict__ lse_part,
    const int* __restrict__ seq_lens, int B, int C, const __nv_bfloat16* __restrict__ qkv, int64_t qkv_stride,
    const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out, int hq, float eps, int npass) {
  const int ngr = R / RPC;
  // request-minor numbering: CTAs that start together on a freed SM belong to different requests
  const int b = blockIdx.x % B, h = (blockIdx.x / B) / ngr, g = (blockIdx.x / B) % ngr;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int r = g * RPC + w, e = lane & 7, sg = lane >> 3;
  __shared__ int s_first, s_n;
  if (tid < 32) {                                // the verify kernel's deal (see verify_full_kernel), lane = request
    const int units = lane < B ? (seq_lens[lane / NKP] + 63) / 64 + 1 : 0;
    int U = units + (lane > 0 && lane < B ? 14 : 0);   // the verify kernel's positions (phantom units, SEG_R)
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) { const int v = __shfl_up_sync(0xffffffff, U, off); if (lane >= off) U += v; }
    const int T = __shfl_sync(0xffffffff, U, 31);
    U -= units;
    // CTA holding unit u: the largest c with floor(c T / C) <= u, i.e. floor(((u + 1) C - 1) / T)
    const int cf = (int)(((long long)(U + 1) * C - 1) / T), cl = (int)(((long long)(U + units) * C - 1) / T);
    if (lane == b) { s_first = cf + b; s_n = cl - cf + 1; }   // slots cf + b .. cl + b
  }
  const int tok = (b / NKP) * L + r / G, qh = HKV * G * (b % NKP) + h * G + r % G;   // (mk_Ldpv) the real row and head
  const uint4 graw = *reinterpret_cast<const uint4*>(qkv + (int64_t)tok * qkv_stride + (hq + 2 * HKV * NKP) * D + qh * D + 8 * e);
  const float vs = *v_scale;
  __syncthreads();
  const int first = s_first, n = s_n;
  // The request's slices, not the whole verify grid: CTAs of requests that finish early merge while others still run.
  int done_cnt = 0;                              // the CTAs of this request past their spin, before this one
  for (int pass = 0; pass < npass; ++pass) {   // pass 0 over no partials: the code gets cached while the request runs
  const bool real = pass == npass - 1;
  if (real && tid == 0) {
    int c;
    while (true) {
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(c) : "l"(g_vcnt + b) : "memory");
      if (c >= n) break;
      __nanosleep(64);
    }
  }
  if (real) __syncthreads();
  // Count this CTA in now (its value is read at the end, so the round trip overlaps the loads): the last of the
  // request's CTAs to count in resets its counters for the next call; every CTA has passed its spin by then.
  if (real && tid == 0) done_cnt = atomicAdd(g_vcnt + 64 + b, 1);
  const int nn = real ? n : 0;
  float m = -INFINITY, l = 0.f, acc[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) acc[k] = 0.f;
  for (int s0 = 0; s0 == 0 || s0 < nn; s0 += NG * MAXS) {
    float ls[MAXS];
    uint4 po[MAXS];
#pragma unroll
    for (int j = 0; j < MAXS; ++j) {             // every load of the round first
      const int sl = s0 + sg + NG * j;
      const int64_t pr = ((int64_t)(first + sl) * HKV + h) * R + r;
      ls[j] = sl < nn ? __ldcg(lse_part + pr) : -INFINITY;
      po[j] = sl < nn ? __ldcg(reinterpret_cast<const uint4*>(o_part + pr * D + 8 * e)) : make_uint4(0, 0, 0, 0);
    }
    
    float mx = m;
#pragma unroll
    for (int j = 0; j < MAXS; ++j) mx = fmaxf(mx, ls[j]);
    const float ms = mx == -INFINITY ? 0.f : mx;
    const float al = ex2f(m - ms);
    l *= al;
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] *= al;
#pragma unroll
    for (int j = 0; j < MAXS; ++j) {
      const bool ok = ls[j] > -INFINITY;          // an empty slice's rows are never written: never read them
      const float wj = ok ? ex2f(ls[j] - ms) : 0.f;
      l += wj;
      const __half2* p2 = reinterpret_cast<const __half2*>(&po[j]);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f = ok ? __half22float2(p2[k]) : make_float2(0.f, 0.f);
        acc[2 * k] += wj * f.x; acc[2 * k + 1] += wj * f.y;
      }
    }
    m = mx;
  }
  // The warp's NG slice groups: one max, each group rescaled to it, then plain sums.
  float mw = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 8));
  mw = fmaxf(mw, __shfl_xor_sync(0xffffffff, mw, 16));
  const float sc = m == -INFINITY ? 0.f : ex2f(m - (mw == -INFINITY ? 0.f : mw));
  l *= sc;
#pragma unroll
  for (int k = 0; k < 8; ++k) acc[k] *= sc;
#pragma unroll
  for (int off = 8; off <= 16; off <<= 1) {
    l += __shfl_xor_sync(0xffffffff, l, off);
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] += __shfl_xor_sync(0xffffffff, acc[k], off);
  }
  const float inv = l > 0.f ? vs / l : 0.f;
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) { acc[k] *= inv; ss += acc[k] * acc[k]; }
  ss += __shfl_xor_sync(0xffffffff, ss, 1);
  ss += __shfl_xor_sync(0xffffffff, ss, 2);
  ss += __shfl_xor_sync(0xffffffff, ss, 4);
  const float rr = rsqrtf(ss / D + eps);
  const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
  uint4 o4;
  uint32_t* ow = reinterpret_cast<uint32_t*>(&o4);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 gf = __bfloat1622float2(g2[k]);
    const __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * k] * rr / (1.f + __expf(-gf.x)), acc[2 * k + 1] * rr / (1.f + __expf(-gf.y)));
    ow[k] = *reinterpret_cast<const uint32_t*>(&v);
  }
  if (real && sg == 0) *reinterpret_cast<uint4*>(out + (int64_t)tok * (hq * D) + qh * D + 8 * e) = o4;
  }
  if (tid == 0 && done_cnt == HKV * ngr - 1) { g_vcnt[b] = 0; g_vcnt[64 + b] = 0; }   // next call
}
}  // namespace vm3

namespace vm3w {
// (mk_Lvm3w) few requests, many slices: CTA (request b, head h, row r), 4 warps; lane (dims chunk e = lane & 7: 8 e ..
// 8 e + 7 of an FP16 row, slice group sg = 4 w + (lane >> 3) of NG = 16): slices sg, sg + NG, ... (MAXS a round, every
// load of a round first); each warp's four groups meet by shuffles, the warps' sums in shared memory, and warp 0
// finishes the row as vm3's lanes do. The deal, the spin, the count-in and the reset are vm3's.
constexpr int D = 64, HKV = 2, G = 8, L = 8, R = G * L, NW = 4, NG = 4 * NW, MAXS = 6, NT = 32 * NW;
__device__ __forceinline__ float ex2f(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__global__ void __launch_bounds__(NT, 4) merge_kernel(int* vcb, const __half* __restrict__ o_part, const float* __restrict__ lse_part,
    const int* __restrict__ seq_lens, int B, int C, const __nv_bfloat16* __restrict__ qkv, int64_t qkv_stride,
    const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out, int hq, float eps, int npass) {
  // request-minor numbering (as vm3): CTAs that start together on a freed SM belong to different requests
  const int b = blockIdx.x % B, h = (blockIdx.x / B) / R, r = (blockIdx.x / B) % R;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int e = lane & 7, sg = 4 * w + (lane >> 3);
  __shared__ int s_first, s_n;
  __shared__ float s_w[NW][8][10];               // each warp's (max, sum, 8 dims) for dims chunk e
  if (tid < 32) {                                // the verify kernel's deal (as vm3), lane = request
    const int units = lane < B ? (seq_lens[lane] + 63) / 64 + 1 : 0;
    int U = units + (lane > 0 && lane < B ? 14 : 0);   // the verify kernel's positions (phantom units, SEG_R)
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) { const int v = __shfl_up_sync(0xffffffff, U, off); if (lane >= off) U += v; }
    const int T = __shfl_sync(0xffffffff, U, 31);
    U -= units;
    const int cf = (int)(((long long)(U + 1) * C - 1) / T), cl = (int)(((long long)(U + units) * C - 1) / T);
    if (lane == b) { s_first = cf + b; s_n = cl - cf + 1; }   // slots cf + b .. cl + b
  }
  const int tok = b * L + r / G, qh = h * G + r % G;
  const uint4 graw = *reinterpret_cast<const uint4*>(qkv + (int64_t)tok * qkv_stride + (hq + 2 * HKV) * D + qh * D + 8 * e);
  const float vs = *v_scale;
  __syncthreads();
  const int first = s_first, n = s_n;
  int done_cnt = 0;                              // the CTAs of this request past their spin, before this one
  for (int pass = 0; pass < npass; ++pass) {     // pass 0 over no partials: the code gets cached while the request runs
  const bool real = pass == npass - 1;
  if (real && tid == 0) {
    int c;
    while (true) {
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(c) : "l"(g_vcnt + b) : "memory");
      if (c >= n) break;
      __nanosleep(64);
    }
  }
  if (real) __syncthreads();
  if (real && tid == 0) done_cnt = atomicAdd(g_vcnt + 64 + b, 1);   // (the count-in, read at the end)
  const int nn = real ? n : 0;
  float m = -INFINITY, l = 0.f, acc[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) acc[k] = 0.f;
  for (int s0 = 0; s0 == 0 || s0 < nn; s0 += NG * MAXS) {
    float ls[MAXS];
    uint4 po[MAXS];
#pragma unroll
    for (int j = 0; j < MAXS; ++j) {             // every load of the round first
      const int sl = s0 + sg + NG * j;
      const int64_t pr = ((int64_t)(first + sl) * HKV + h) * R + r;
      ls[j] = sl < nn ? __ldcg(lse_part + pr) : -INFINITY;
      po[j] = sl < nn ? __ldcg(reinterpret_cast<const uint4*>(o_part + pr * D + 8 * e)) : make_uint4(0, 0, 0, 0);
    }
    float mx = m;
#pragma unroll
    for (int j = 0; j < MAXS; ++j) mx = fmaxf(mx, ls[j]);
    const float ms = mx == -INFINITY ? 0.f : mx;
    const float al = ex2f(m - ms);
    l *= al;
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] *= al;
#pragma unroll
    for (int j = 0; j < MAXS; ++j) {
      const bool ok = ls[j] > -INFINITY;          // an empty slice's rows are never written: never read them
      const float wj = ok ? ex2f(ls[j] - ms) : 0.f;
      l += wj;
      const __half2* p2 = reinterpret_cast<const __half2*>(&po[j]);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f = ok ? __half22float2(p2[k]) : make_float2(0.f, 0.f);
        acc[2 * k] += wj * f.x; acc[2 * k + 1] += wj * f.y;
      }
    }
    m = mx;
  }
  // the warp's four slice groups (as vm3)
  float mw = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 8));
  mw = fmaxf(mw, __shfl_xor_sync(0xffffffff, mw, 16));
  const float sc = m == -INFINITY ? 0.f : ex2f(m - (mw == -INFINITY ? 0.f : mw));
  l *= sc;
#pragma unroll
  for (int k = 0; k < 8; ++k) acc[k] *= sc;
#pragma unroll
  for (int off = 8; off <= 16; off <<= 1) {
    l += __shfl_xor_sync(0xffffffff, l, off);
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] += __shfl_xor_sync(0xffffffff, acc[k], off);
  }
  // the warps: each warp's lanes 0-7 publish (max, sum, dims) for their chunk e; warp 0 meets them
  if (lane < 8) {
    s_w[w][e][0] = mw; s_w[w][e][1] = l;
#pragma unroll
    for (int k = 0; k < 8; ++k) s_w[w][e][2 + k] = acc[k];
  }
  __syncthreads();
  if (w == 0) {
    float M = s_w[0][e][0];
#pragma unroll
    for (int q = 1; q < NW; ++q) M = fmaxf(M, s_w[q][e][0]);
    const float Ms = M == -INFINITY ? 0.f : M;
    float lt = 0.f, at[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) at[k] = 0.f;
#pragma unroll
    for (int q = 0; q < NW; ++q) {
      const float mq = s_w[q][e][0];
      const float f = mq == -INFINITY ? 0.f : ex2f(mq - Ms);
      lt += f * s_w[q][e][1];
#pragma unroll
      for (int k = 0; k < 8; ++k) at[k] += f * s_w[q][e][2 + k];
    }
    const float inv = lt > 0.f ? vs / lt : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) { at[k] *= inv; ss += at[k] * at[k]; }
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    ss += __shfl_xor_sync(0xffffffff, ss, 4);
    const float rr = rsqrtf(ss / D + eps);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
    uint4 o4;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&o4);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 gf = __bfloat1622float2(g2[k]);
      const __nv_bfloat162 v = __floats2bfloat162_rn(at[2 * k] * rr / (1.f + __expf(-gf.x)), at[2 * k + 1] * rr / (1.f + __expf(-gf.y)));
      ow[k] = *reinterpret_cast<const uint32_t*>(&v);
    }
    if (real && lane < 8) *reinterpret_cast<uint4*>(out + (int64_t)tok * (hq * D) + qh * D + 8 * e) = o4;
  }
  if (pass + 1 < npass) __syncthreads();         // (s_w reused by the real pass)
  }
  if (tid == 0 && done_cnt == HKV * R - 1) { g_vcnt[b] = 0; g_vcnt[64 + b] = 0; }   // next call (as vm3)
}
}  // namespace vm3w

void verify_merge(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor seq_lens, int64_t ctas, torch::Tensor qkv,
                  torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps) {
  const int B = (int)seq_lens.size(0);
  cudaLaunchConfig_t cfg = {};
  // Few requests (many slices each): vm3, four rows per CTA and the slices split over four lane groups; many: vm.
  const bool few = B <= 16;
  static int nsm0 = 0;
  if (!nsm0) cudaDeviceGetAttribute(&nsm0, cudaDevAttrMultiProcessorCount, 0);
  // (mk_Lvm3w) a CTA a row where vm3 would need 3+ rounds of loads: batches <= 4 on the two-wave deal (~ctas / B slices a
  // request; the one-wave deal's batches 2-4 have half as many, and there vm3 wins)
  const bool wide = B <= 4 && (int)ctas >= 2 * nsm0;
  cfg.gridDim = dim3((unsigned)(wide ? B * vm3w::HKV * vm3w::R : few ? B * vm3::HKV * (vm3::R / vm3::RPC) : B * vm::HKV * (vm::R / vm::RPC)), 1, 1);
  // A warm pass only while the merge has at most a CTA per SM (otherwise most SMs run several and the first warms the
  // code for the rest, and the extra pass only competes with the verify kernel's last CTAs).
  static int nsm = 0;
  if (!nsm) cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0);
  const int npass = (int)cfg.gridDim.x <= nsm ? 2 : 1;
  cfg.blockDim = dim3(wide ? vm3w::NT : few ? vm3::NT : vm::NT, 1, 1);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, wide ? vm3w::merge_kernel : few ? vm3::merge_kernel<1> : B > 32 ? vm::merge_kernel<1> : vm::merge_kernel<0>, vcb_cur(), reinterpret_cast<const __half*>(o_part.data_ptr()), lse_part.data_ptr<float>(),
                     seq_lens.data_ptr<int>(), B, (int)ctas, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
                     (int64_t)qkv.stride(0), v_scale.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                     (int)hq, (float)eps, npass);
}

namespace b1m {
// Batch <= 2 full-attention merge, PDL-launched at the main kernel's entry, built for the step's tail. CTA = (output row ri
// of a slice's RW rows, request b), NW warps, resident beside the main kernel's CTAs (64 registers: 12 x 2,048 per SMSP
// leave room for verify1_kernel's 152 x 256). Lane: dims 8 dg .. 8 dg + 7 (dg = lane & 7: one 16-byte chunk of an FP16
// partial row); partial group pg = 4 w + (lane >> 3) of NPG = 4 NW takes slices pg + NPG q (q < MAXP). After the wait
// every load goes out at once (many threads, so many loads in flight per SM: that is what makes this round short); the
// warp's maximum lse weights its slices by 2^(lse - Mw) <= 1, accumulated in FP16x2 (at most MAXP terms per thread), so
// the warp's four groups add plainly; the warps' sums meet in shared memory, where warp 0 rescales them to the row's
// maximum, adds, normalizes, RMS-normalizes, gates and stores. VER 1: verify rows (ri = 64 h + 8 token + head; an empty
// slice's lse is -inf and its rows are never written); VER 0: decode rows (ri = query head; slice 0 is the new key, the
// cached keys' slices follow, as many as seq_lens[b] needs; the others write nothing).
constexpr int D = 64;
__device__ __forceinline__ unsigned rx_f2o(float x) { const unsigned u = __float_as_uint(x); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
__device__ __forceinline__ float rx_o2f(unsigned o) { return __uint_as_float((o & 0x80000000u) ? (o & 0x7fffffffu) : ~o); }
__device__ __forceinline__ float ex2m(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float rcpm(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
template <int NW, int MAXP, int VER, int LR = 0>   // (mk_Lql8k) LR 1: rows t < lr only, at b lr + t
__global__ void __maxnreg__(64) merge_kernel(const __half* __restrict__ o_part, const float* __restrict__ lse_part,
    int C, int RW, const int* __restrict__ seq_lens, int split, const __nv_bfloat16* __restrict__ qkv, int64_t qkv_stride,
    const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out, int hq, float eps, int npass, int lr) {
  constexpr int NPG = 4 * NW;
  const int ri = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, dg = lane & 7;
  // (mk_Lob1m3) VER 3: batch 2 in one CTA a row, its warps split between the requests by their slice counts (VER 2's
  // deal: request 0 holds slots [0, c3)), at most MAXP slices a lane group; the warp's request b, its index lw among them
  int b = blockIdx.y, w0 = NW, c3 = 0;
  if (VER == 3) {
    const int L0 = seq_lens[0] / 128 + 1, L1 = seq_lens[1] / 128 + 1;
    c3 = 1 + (int)((long long)(C - 2) * L0 / (L0 + L1));
    w0 = min(NW - 1, max(1, (c3 + 4 * MAXP - 1) / (4 * MAXP)));
    b = w < w0 ? 0 : 1;
  }
  // (mk_Lob3) VER 4: batch 3 (B rides in split): request r's slots [c4b, c4b + c4n), its warps [c4w, c4w + c4k)
  int c4b = 0, c4n = 0, c4w = 0, c4k = NW;
  if (VER == 4) {
    const int B = split;
    int W = 0;
#pragma unroll
    for (int r2 = 0; r2 < 4; ++r2) W += r2 < B ? seq_lens[r2] / 128 + 1 : 0;   // (mk_Lob4) B <= 4
    int cw = 0, c0 = 0, ws = 0;
    b = 0; c4k = 0; c4w = w;                      // a warp past every request's warps: idle (no slices, no row)
#pragma unroll
    for (int r2 = 0; r2 < 4; ++r2) {
      if (r2 < B) {
        cw += seq_lens[r2] / 128 + 1;
        const int c1 = r2 + 1 + (int)((long long)(C - B) * cw / W);
        const int k2 = max(1, (c1 - c0 + 4 * MAXP - 1) / (4 * MAXP));
        if (w >= ws && w < ws + k2) { b = r2; c4b = c0; c4n = c1 - c0; c4w = ws; c4k = k2; }
        ws += k2; c0 = c1;
      }
    }
  }
  const int lw = (VER == 3 && b) ? w - w0 : (VER == 4 ? w - c4w : w);
  const int npg = VER == 3 ? 4 * (b ? NW - w0 : w0) : (VER == 4 ? 4 * max(c4k, 1) : NPG);   // the request's partial groups
  const int pg = 4 * lw + (lane >> 3);
  int tok, qh;
  int tq = 0;                                    // (mk_Lql8k) LR: the block's token; the gate's row as the repeats' (lr - 1)
  if (VER) { const int h = ri >> 6, r = ri & 63; tq = r >> 3; tok = LR ? b * lr + min(tq, lr - 1) : (VER >= 2 ? b * 8 : 0) + (r >> 3); qh = h * 8 + (r & 7); }   // (mk_Lv1multi) VER 2: request b's tokens
  else { tok = b; qh = ri; }
  if (LR && (VER == 1 || VER == 3) && tq >= lr) return;   // (mk_Llrx, b1merge's lrx3) a repeated token's row: never stored
  const uint4 graw = *reinterpret_cast<const uint4*>(qkv + (int64_t)tok * qkv_stride + (hq + 4) * D + qh * D + 8 * dg);
  float gsig[8];                                 // the gate's sigmoid (the step's inputs only), before the wait
  {
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 g = __bfloat1622float2(g2[k]);
      gsig[2 * k] = 1.f / (1.f + __expf(-g.x));
      gsig[2 * k + 1] = 1.f / (1.f + __expf(-g.y));
    }
  }
  const float vs = *v_scale;
  int n = C;
  if (!VER) { const int seq = seq_lens[b]; n = min(C, (seq + split - 1) / split + 1); }
  int cb = b * C;                                       // (mk_Lv1multi) VER 2: request b's slots, verify1's deal
  if (VER == 2) {
    const int B = (int)gridDim.y;
    int W = 0, cw = 0, c0 = 0, c1 = 0;
    for (int r2 = 0; r2 < B; ++r2) W += seq_lens[r2] / 128 + 1;
    for (int r2 = 0; r2 <= b; ++r2) { c0 = c1; cw += seq_lens[r2] / 128 + 1; c1 = r2 + 1 + (int)((long long)(C - B) * cw / W); }
    cb = c0; n = c1 - c0;
  }
  if (VER == 3) { cb = b ? c3 : 0; n = b ? C - c3 : c3; }   // (mk_Lob1m3)
  if (VER == 4) { cb = c4b; n = c4n; }               // (mk_Lob3) an idle warp: n 0
  const int64_t base = (int64_t)cb * RW + ri;          // slice s's partial row: base + s RW
  __shared__ float s_c[NW][8][9];
  __shared__ float s_m[NW];
  // Two passes through one copy of the code (a runtime count): the first, by warp 0 alone, over no partials while the
  // main kernel runs, so the real pass finds the code and constants cached (cold after SGLang's kernels: +0.6 us without);
  // warp 0's warm pass skips the barrier and the shared-memory stores, so it cannot meet the real pass.
  const float* lse_a[MAXP];
  const uint4* po_a[MAXP];
#pragma unroll
  for (int q = 0; q < MAXP; ++q) {                 // (the partials' addresses before the wait: n is known)
    const int64_t pr = base + (int64_t)min(pg + npg * q, max(n, 1) - 1) * RW;
    lse_a[q] = lse_part + pr;
    po_a[q] = reinterpret_cast<const uint4*>(o_part + pr * D) + dg;
  }
  for (int pass = 0; pass < npass; ++pass) {
    const bool real = pass == npass - 1;
    if (!real && w != 0) continue;
    if (real) asm volatile("griddepcontrol.wait;\n" ::: "memory");
    const int nn = real ? n : 0;
    const int lim = max(nn, 1) - 1;                      // a slice index past the count reads the last valid one
    uint4 po[MAXP];
    float ls[MAXP];
#pragma unroll
    for (int q = 0; q < MAXP; ++q) {                     // (the warm pass loads nothing: no traffic beside the main kernel)
      if (real) {
        ls[q] = __ldcg(lse_a[q]);
        po[q] = __ldcg(po_a[q]);
      } else {
        ls[q] = -INFINITY;
        po[q] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    // Every use waits for every load: ptxas otherwise hoists the first partials' combine above the later loads (each of
    // which then waits a round trip; neither __syncwarp nor __syncthreads stops it). dep, a runtime zero OR-ed with one
    // word of each load, enters every lse, and every use of a row chunk needs its weight.
    uint32_t dep = 0u;
#pragma unroll
    for (int q = 0; q < MAXP; ++q) dep |= po[q].w ^ __float_as_uint(ls[q]);
    dep &= (uint32_t)npass >> 8;
#pragma unroll
    for (int q = 0; q < MAXP; ++q) ls[q] = __uint_as_float(__float_as_uint(ls[q]) | dep);
    bool ok[MAXP];
    float mw = -INFINITY;
#pragma unroll
    for (int q = 0; q < MAXP; ++q) {
      ok[q] = pg + npg * q < nn && ls[q] > -INFINITY;    // an empty slice's rows are never written: never read them
      mw = fmaxf(mw, ok[q] ? ls[q] : -INFINITY);
    }
    mw = rx_o2f(__reduce_max_sync(0xffffffffu, rx_f2o(mw)));   // (the warp's maximum: one redux, not 5 shuffle rounds)
    const float mws = mw == -INFINITY ? 0.f : mw;
    float l = 0.f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};   // (mk_Lmrg32) the weighted sum in FP32
#pragma unroll
    for (int q = 0; q < MAXP; ++q) {
      const float wq = ok[q] ? ex2m(ls[q] - mws) : 0.f;
      l += wq;
      const uint32_t* pw = reinterpret_cast<const uint32_t*>(&po[q]);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t x = ok[q] ? pw[k] : 0u;
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&x));
        acc[2 * k] = fmaf(wq, f.x, acc[2 * k]); acc[2 * k + 1] = fmaf(wq, f.y, acc[2 * k + 1]);
      }
    }
    // The warp's four partial groups share mw: plain sums (lanes xor 8, 16).
#pragma unroll
    for (int off = 8; off <= 16; off <<= 1) {
      l += __shfl_xor_sync(0xffffffff, l, off);
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] += __shfl_xor_sync(0xffffffff, acc[k], off);
    }
    if (real) {
      asm volatile("bar.sync 1, %0;\n" :: "n"(NW * 32) : "memory");   // (mk_b1wr3) warp 0's warm-pass reads first
      if (lane < 8) {
        s_c[w][dg][0] = l;
#pragma unroll
        for (int k = 0; k < 8; ++k) s_c[w][dg][1 + k] = acc[k];
      }
      if (lane == 0) s_m[w] = mw;
      __syncthreads();
    }
    if (w == 0 || (VER == 3 && real && w == w0) || (VER == 4 && real && w == c4w && c4k > 0)) {   // (mk_Lob1m3, mk_Lob3)
      const int jf = VER == 3 && b ? w0 : (VER == 4 ? c4w : 0), jn = VER == 3 ? (b ? NW - w0 : w0) : (VER == 4 ? c4k : NW);
      // Warp 0: the row's maximum, then lane = (entry group eg = lane >> 3: warps eg, eg + 4, ..., dims chunk dg) rescales
      // and adds its warps' sums; the four groups by shuffles.
      const float M = rx_o2f(__reduce_max_sync(0xffffffffu, rx_f2o(lane < jn ? s_m[jf + lane] : -INFINITY)));   // (one redux)
      const float Ms = M == -INFINITY ? 0.f : M;
      const int eg = lane >> 3;
      float L = 0.f, a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int j = jf + eg; j < jf + jn; j += 4) {
        const float f = ex2m(s_m[j] - Ms);               // ex2(-inf) = 0: a warp without slices adds nothing
        L += f * s_c[j][dg][0];
#pragma unroll
        for (int k = 0; k < 8; ++k) a[k] += f * s_c[j][dg][1 + k];
      }
#pragma unroll
      for (int off = 8; off <= 16; off <<= 1) {
        L += __shfl_xor_sync(0xffffffff, L, off);
#pragma unroll
        for (int k = 0; k < 8; ++k) a[k] += __shfl_xor_sync(0xffffffff, a[k], off);
      }
      const float inv = L > 0.f ? vs * rcpm(L) : 0.f;
      float ss = 0.f;                              // the normalized row's RMS: inv^2 x the sum of squares
#pragma unroll
      for (int k = 0; k < 8; ++k) ss += a[k] * a[k];
      ss += __shfl_xor_sync(0xffffffff, ss, 1);
      ss += __shfl_xor_sync(0xffffffff, ss, 2);
      ss += __shfl_xor_sync(0xffffffff, ss, 4);
      const float osc = inv * rsqrtf(ss * inv * inv * (1.f / D) + eps);
      uint4 o4;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&o4);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const __nv_bfloat162 v = __floats2bfloat162_rn(a[2 * k] * osc * gsig[2 * k], a[2 * k + 1] * osc * gsig[2 * k + 1]);
        ow[k] = *reinterpret_cast<const uint32_t*>(&v);
      }
      if (lane < 8 && real && (!LR || tq < lr))   // (mk_Lql8k) LR: the block's real rows only, at b lr + t
        *reinterpret_cast<uint4*>(out + (int64_t)(LR ? b * lr + tq : tok) * (hq * D) + qh * D + 8 * dg) = o4;
    }
  }
}
template <int NW, int MAXP, int VER, int LR = 0>   // (mk_Lql8k) LR, lr
void launch(const at::Tensor& o_part, const at::Tensor& lse_part, int C, int RW, const at::Tensor& seq_lens, int split,
            const at::Tensor& qkv, const at::Tensor& v_scale, at::Tensor& out, int hq, float eps, int nb, int lr = L) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)RW, (unsigned)nb, 1);
  cfg.blockDim = dim3(NW * 32, 1, 1);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, merge_kernel<NW, MAXP, VER, LR>, reinterpret_cast<const __half*>(o_part.data_ptr()),
                     lse_part.data_ptr<float>(), C, RW, seq_lens.data_ptr<int>(), split,
                     reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), (int64_t)qkv.stride(0), v_scale.data_ptr<float>(),
                     reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), hq, eps, 2, lr);
}
}  // namespace b1m

// The batch <= 2 merge (b1m): ver 1 = verify1_kernel's partials (C CTAs x RW = 128 rows), ver 0 = s2's (C slices x 16
// rows, per request). 12 warps; the smallest instantiation that covers C; false (nothing launched) past the largest.
bool merge_b1(torch::Tensor o_part, torch::Tensor lse_part, int64_t C, int64_t RW, torch::Tensor seq_lens, int64_t split,
              torch::Tensor qkv, torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t ver) {
  const int c = (int)C, rw = (int)RW, sp = (int)split, h = (int)hq, nb = ver == 1 ? 1 : (int)seq_lens.size(0);   // (mk_Lv1multi) ver 2: 2-3 requests
  const float e = (float)eps;
  constexpr int NW = 12, P = 4 * NW;
#define B1M_GO(MX_, V_) b1m::launch<NW, MX_, V_>(o_part, lse_part, c, rw, seq_lens, sp, qkv, v_scale, out, h, e, nb)
  if (ver == 2) {                                // (mk_Lv1multi) 2-3 requests: up to C - B + 1 slices a request
    if (nb == 2 && c <= (NW - 1) * 4 * 3) {      // (mk_Lob1m3) batch 2: one CTA a row, the warps split by request
      b1m::launch<NW, 3, 3>(o_part, lse_part, c, rw, seq_lens, sp, qkv, v_scale, out, h, e, 1); return true;
    }
    if ((nb == 3 || nb == 4) && c + 15 * nb <= 16 * NW) {   // (mk_Lob3, mk_Lob4) batches 3-4: VER 4, MAXP 4 (the request count in split)
      b1m::launch<NW, 4, 4>(o_part, lse_part, c, rw, seq_lens, nb, qkv, v_scale, out, h, e, 1); return true;
    }
    if (c <= 3 * P) { B1M_GO(3, 2); return true; }
    if (c <= 5 * P) { B1M_GO(5, 2); return true; }
  } else if (ver) {
    if (c <= 2 * P) { B1M_GO(2, 1); return true; }
    if (c <= 3 * P) { B1M_GO(3, 1); return true; }
    if (c <= 5 * P) { B1M_GO(5, 1); return true; }
  } else {
    if (c <= 2 * P) { B1M_GO(2, 0); return true; }
    if (c <= 3 * P) { B1M_GO(3, 0); return true; }
    if (c <= 5 * P) { B1M_GO(5, 0); return true; }
  }
#undef B1M_GO
  return false;
}

// (mk_Ldpv) heads=dp full verify: each request as NKP = 8 virtual tp8 requests in verify_ws (pair p: KV heads 2p, 2p + 1,
// bytes 128 p of 1024-byte rows, q heads 16p ..); at most 8 requests a call (64 virtual: the deal's limit).
void verify_full_dp(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
                    torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
                    torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(verify_ws_kernel<0, 1, 0, 0, 0, 0, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);
    cudaFuncSetAttribute(verify_ws_kernel<0, 1, 1, 0, 0, 0, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);
    cudaFuncSetAttribute(verify_ws_kernel<0, 1, 0, 0, 1, 0, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);
    cudaFuncSetAttribute(verify_ws_kernel<0, 1, 1, 0, 1, 0, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);
    cudaFuncSetAttribute(verify_ws_kernel<0, 1, 0, 0, 1, 1, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);
    cudaFuncSetAttribute(verify_ws_kernel<0, 1, 1, 0, 1, 1, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);
    cudaFuncSetAttribute(verify_ws_kernel<0, 1, 0, 0, 1, 0, 8, 0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);   // (mk_Lva64 v3)
    cudaFuncSetAttribute(verify_ws_kernel<0, 1, 1, 0, 1, 0, 8, 0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);   // (mk_Lva64 v3)
    cudaFuncSetAttribute(verify_ws_kernel<0, 1, 0, 0, 1, 1, 8, 0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);   // (mk_Lva64 v3)
    cudaFuncSetAttribute(verify_ws_kernel<0, 1, 1, 0, 1, 1, 8, 0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);   // (mk_Lva64 v3)
    attr = true;
  }
  Params p;
  p.vcb = vcb_cur();   // (mk_Lvc2s) this stream's counter block
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = qkv.stride(0);
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = pt.data_ptr<int>();
  p.pt_stride = pt.stride(0);
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  TORCH_CHECK(o_part.scalar_type() == at::kHalf, "verify_full_dp: FP16 partials");
  p.o_part = reinterpret_cast<__half*>(o_part.data_ptr());
  p.lse_part = lse_part.data_ptr<float>();
  p.page_shift = 31 - __builtin_clz((unsigned)page);
  TORCH_CHECK(p.page_shift == 0 || (p.page_shift >= 2 && p.page_shift <= 6), "verify_full_dp: pages of 1 or 4..64 rows");
  TORCH_CHECK(kc.numel() < ((int64_t)1 << 38), "verify_full_dp: caches under 256 GiB");   // (mk_Lva64 v3)
  const bool a64 = kc.numel() > ((int64_t)1 << 32);   // (mk_Lva64 v3) past 4 GiB: 64-bit row addresses
  p.ptw = (int)(pt.size(1) << p.page_shift);
  p.rowb = 128 * 8;                              // a dp cache row: 16 KV heads x 64 bytes
  p.split = 0; p.qk_scale = (float)qk_scale; p.hq = (int)hq;
  p.num_splits = 8 * (int)seq_lens.size(0);      // the virtual requests
  TORCH_CHECK(p.num_splits >= 8 && p.num_splits <= 64, "verify_full_dp: 1-8 requests a call");
  p.meta = meta.data_ptr<int>();
  p.pdl = 0;
  dim3 grid((unsigned)num_splits);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const bool w2 = p.num_splits > 32;
  if (a64) {                                     // (mk_Lva64 v3)
    if (p.page_shift == 0) { if (w2) verify_ws_kernel<0, 1, 1, 0, 1, 0, 8, 0, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p); else verify_ws_kernel<0, 1, 0, 0, 1, 0, 8, 0, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p); }
    else { if (w2) verify_ws_kernel<0, 1, 1, 0, 1, 1, 8, 0, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p); else verify_ws_kernel<0, 1, 0, 0, 1, 1, 8, 0, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p); }
  } else
  if (p.page_shift == 0 && (p.pt_stride & 3) == 0 && (reinterpret_cast<uintptr_t>(p.pt) & 15) == 0) {   // (mk_Lptal)
    if (w2) verify_ws_kernel<0, 1, 1, 0, 0, 0, 8><<<grid, 2 * NT, SMEM_WS, st>>>(p);
    else verify_ws_kernel<0, 1, 0, 0, 0, 0, 8><<<grid, 2 * NT, SMEM_WS, st>>>(p);
  } else if (p.page_shift == 0) {                // any stride: 4-byte entry copies
    if (w2) verify_ws_kernel<0, 1, 1, 0, 1, 0, 8><<<grid, 2 * NT, SMEM_WS, st>>>(p);
    else verify_ws_kernel<0, 1, 0, 0, 1, 0, 8><<<grid, 2 * NT, SMEM_WS, st>>>(p);
  } else {                                       // pages of 4..64 rows, the table as it is
    if (w2) verify_ws_kernel<0, 1, 1, 0, 1, 1, 8><<<grid, 2 * NT, SMEM_WS, st>>>(p);
    else verify_ws_kernel<0, 1, 0, 0, 1, 1, 8><<<grid, 2 * NT, SMEM_WS, st>>>(p);
  }
}

void verify_merge_dp(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor seq_lens, int64_t ctas, torch::Tensor qkv,
                     torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps) {
  const int B = 8 * (int)seq_lens.size(0);       // (mk_Ldpv) the virtual requests
  cudaLaunchConfig_t cfg = {};
  const bool few = B <= 16;
  cfg.gridDim = dim3((unsigned)(few ? B * vm3::HKV * (vm3::R / vm3::RPC) : B * vm::HKV * (vm::R / vm::RPC)), 1, 1);
  static int nsm = 0;
  if (!nsm) cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0);
  const int npass = (int)cfg.gridDim.x <= nsm ? 2 : 1;
  cfg.blockDim = dim3(few ? vm3::NT : vm::NT, 1, 1);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, few ? vm3::merge_kernel<8> : B > 32 ? vm::merge_kernel<1, 8> : vm::merge_kernel<0, 8>,
                     vcb_cur(), reinterpret_cast<const __half*>(o_part.data_ptr()), lse_part.data_ptr<float>(),
                     seq_lens.data_ptr<int>(), B, (int)ctas, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
                     (int64_t)qkv.stride(0), v_scale.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                     (int)hq, (float)eps, npass);
}


// (mk_Ldpz) heads=dp verify full of 9-256 requests as one z-grid call: mk_Ldpv's serial chunks of <= 8 requests (64
// virtual) in one launch, the call's CTAs dealt to the chunks by their units (zsplit), then one merge launch (grid y:
// the chunks; a chunk's CTAs past its requests return).
void verify_full_dpz(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
                     torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
                     torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(verify_ws_kernel<0, 1, 1, 0, 0, 0, 8, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);
    cudaFuncSetAttribute(verify_ws_kernel<0, 1, 1, 0, 1, 0, 8, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);
    cudaFuncSetAttribute(verify_ws_kernel<0, 1, 1, 0, 1, 1, 8, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);
    cudaFuncSetAttribute(verify_ws_kernel<0, 1, 1, 0, 1, 0, 8, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);   // (mk_Lva64 v3)
    cudaFuncSetAttribute(verify_ws_kernel<0, 1, 1, 0, 1, 1, 8, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);   // (mk_Lva64 v3)
    attr = true;
  }
  Params p;
  p.vcb = vcb_cur();   // (mk_Lvc2s) this stream's counter block
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = qkv.stride(0);
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = pt.data_ptr<int>();
  p.pt_stride = pt.stride(0);
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  TORCH_CHECK(o_part.scalar_type() == at::kHalf, "verify_full_dpz: FP16 partials");
  p.o_part = reinterpret_cast<__half*>(o_part.data_ptr());
  p.lse_part = lse_part.data_ptr<float>();
  p.page_shift = 31 - __builtin_clz((unsigned)page);
  TORCH_CHECK(p.page_shift == 0 || (p.page_shift >= 2 && p.page_shift <= 6), "verify_full_dpz: pages of 1 or 4..64 rows");
  TORCH_CHECK(kc.numel() < ((int64_t)1 << 38), "verify_full_dpz: caches under 256 GiB");   // (mk_Lva64 v3)
  const bool a64 = kc.numel() > ((int64_t)1 << 32);
  p.ptw = (int)(pt.size(1) << p.page_shift);
  p.rowb = 128 * 8;                              // a dp cache row: 16 KV heads x 64 bytes
  p.split = 0; p.qk_scale = (float)qk_scale; p.hq = (int)hq;
  p.num_splits = (int)seq_lens.size(0);          // (mk_Ldpz) the call's real requests: each chunk works out its own
  TORCH_CHECK(p.num_splits >= 9 && p.num_splits <= 256, "verify_full_dpz: 9-256 requests a call");
  TORCH_CHECK(num_splits >= (p.num_splits + 7) / 8, "verify_full_dpz: a CTA a chunk at least");
  p.meta = meta.data_ptr<int>();
  p.pdl = 0;
  dim3 grid((unsigned)num_splits);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (a64 && p.page_shift == 0) verify_ws_kernel<0, 1, 1, 0, 1, 0, 8, 1, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p);   // (mk_Lva64 v3)
  else if (a64) verify_ws_kernel<0, 1, 1, 0, 1, 1, 8, 1, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p);
  else if (p.page_shift == 0 && (p.pt_stride & 3) == 0 && (reinterpret_cast<uintptr_t>(p.pt) & 15) == 0) verify_ws_kernel<0, 1, 1, 0, 0, 0, 8, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p);   // (mk_Lptal)
  else if (p.page_shift == 0) verify_ws_kernel<0, 1, 1, 0, 1, 0, 8, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p);   // any stride
  else verify_ws_kernel<0, 1, 1, 0, 1, 1, 8, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p);   // pages of 4..64 rows
}
void verify_merge_dpz(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor seq_lens, int64_t ctas, torch::Tensor qkv,
                      torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps) {
  const int nr = (int)seq_lens.size(0), nz = (nr + 7) / 8, maxv = 8 * ((nr + nz - 1) / nz);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(maxv * vm::HKV * (vm::R / vm::RPC)), (unsigned)nz, 1);
  cfg.blockDim = dim3(vm::NT, 1, 1);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, vm::merge_kernel<1, 8, 1>, vcb_cur(), reinterpret_cast<const __half*>(o_part.data_ptr()), lse_part.data_ptr<float>(),
                     seq_lens.data_ptr<int>(), nr, (int)ctas, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
                     (int64_t)qkv.stride(0), v_scale.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                     (int)hq, (float)eps, 1);
}

// (mk_Lvz) tp8 full verify of 65-2048 requests as one z-grid call (mk_Ldpz's, at NKP 1): verify_ws's near-equal chunks of
// <= 64 requests in one launch, the call's CTAs dealt to the chunks by their units (zsplit), then one merge launch.
void verify_fullz(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
                  torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
                  torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta,
                  int64_t pdl) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(verify_ws_kernel<0, 1, 1, 0, 0, 0, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);
    cudaFuncSetAttribute(verify_ws_kernel<0, 1, 1, 0, 1, 0, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);
    cudaFuncSetAttribute(verify_ws_kernel<0, 1, 1, 0, 1, 1, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);
    cudaFuncSetAttribute(verify_ws_kernel<0, 1, 1, 0, 1, 0, 1, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);   // (mk_Lva64 v4)
    cudaFuncSetAttribute(verify_ws_kernel<0, 1, 1, 0, 1, 1, 1, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);   // (mk_Lva64 v4)
    attr = true;
  }
  Params p;
  p.vcb = vcb_cur();   // (mk_Lvc2s) this stream's counter block
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = qkv.stride(0);
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = pt.data_ptr<int>();
  p.pt_stride = pt.stride(0);
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  TORCH_CHECK(o_part.scalar_type() == at::kHalf, "verify_fullz: FP16 partials");
  p.o_part = reinterpret_cast<__half*>(o_part.data_ptr());
  p.lse_part = lse_part.data_ptr<float>();
  p.page_shift = 31 - __builtin_clz((unsigned)page);
  TORCH_CHECK(p.page_shift == 0 || (p.page_shift >= 2 && p.page_shift <= 6), "verify_fullz: pages of 1 or 4..64 rows");
  TORCH_CHECK(kc.numel() < ((int64_t)1 << 38), "verify_fullz: caches under 256 GiB");   // (mk_Lva64 v4)
  const bool a64 = kc.numel() > ((int64_t)1 << 32);
  p.ptw = (int)(pt.size(1) << p.page_shift);
  p.rowb = 128;
  p.split = 0; p.qk_scale = (float)qk_scale; p.hq = (int)hq;
  p.num_splits = (int)seq_lens.size(0);          // the call's requests: each chunk works out its own
  TORCH_CHECK(p.num_splits >= 65 && p.num_splits <= 2048, "verify_fullz: 65-2048 requests a call");
  TORCH_CHECK(num_splits >= (p.num_splits + 63) / 64, "verify_fullz: a CTA a chunk at least");
  p.meta = meta.data_ptr<int>();
  p.pdl = (int)pdl;
  dim3 grid((unsigned)num_splits);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (a64 && p.page_shift == 0)                 // (mk_Lva64 v4) past 4 GiB
    { if (pdl) ws_pdl_launch(verify_ws_kernel<0, 1, 1, 0, 1, 0, 1, 1, 1>, grid, p);
      else verify_ws_kernel<0, 1, 1, 0, 1, 0, 1, 1, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p); }
  else if (a64)
    verify_ws_kernel<0, 1, 1, 0, 1, 1, 1, 1, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p);
  else if (p.page_shift == 0 && (p.pt_stride & 3) == 0 && (reinterpret_cast<uintptr_t>(p.pt) & 15) == 0)   // (mk_Lptal)
    { if (pdl) ws_pdl_launch(verify_ws_kernel<0, 1, 1, 0, 0, 0, 1, 1>, grid, p);
      else verify_ws_kernel<0, 1, 1, 0, 0, 0, 1, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p); }
  else if (p.page_shift == 0)                    // any stride: 4-byte entry copies
    { if (pdl) ws_pdl_launch(verify_ws_kernel<0, 1, 1, 0, 1, 0, 1, 1>, grid, p);
      else verify_ws_kernel<0, 1, 1, 0, 1, 0, 1, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p); }
  else                                           // pages of 4..64 rows
    verify_ws_kernel<0, 1, 1, 0, 1, 1, 1, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p);
}
void verify_mergez(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor seq_lens, int64_t ctas, torch::Tensor qkv,
                   torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps) {
  const int nr = (int)seq_lens.size(0), nz = (nr + 63) / 64, maxv = (nr + nz - 1) / nz;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(maxv * vm::HKV * (vm::R / vm::RPC)), (unsigned)nz, 1);
  cfg.blockDim = dim3(vm::NT, 1, 1);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, vm::merge_kernel<1, 1, 1>, vcb_cur(), reinterpret_cast<const __half*>(o_part.data_ptr()), lse_part.data_ptr<float>(),
                     seq_lens.data_ptr<int>(), nr, (int)ctas, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
                     (int64_t)qkv.stride(0), v_scale.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                     (int)hq, (float)eps, 1);
}

// (mk_Lql8k) tp8 full verify of 2-4 requests with a block of lr = 2-7 tokens on verify1's MULTI kernels (LR 1: the rows
// b lr + min(t, lr - 1), the last token repeated in place) and merge_b1's VER 3 / 4 merges (rows t < lr stored at b lr + t).
void verify_full_lr(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
                    torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
                    torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta,
                    int64_t lr) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(verify1_kernel<1, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM1M);
    cudaFuncSetAttribute(verify1_kernel<0, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM1M);   // (v2)
    cudaFuncSetAttribute(verify1_kernel<3, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM1M);
    attr = true;
  }
  Params p;
  p.vcb = vcb_cur();   // (mk_Lvc2s) this stream's counter block
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = qkv.stride(0);
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = pt.data_ptr<int>();
  p.pt_stride = pt.stride(0);
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  TORCH_CHECK(o_part.scalar_type() == at::kHalf, "verify_full_lr: FP16 partials");
  p.o_part = reinterpret_cast<__half*>(o_part.data_ptr());
  p.lse_part = lse_part.data_ptr<float>();
  p.page_shift = 31 - __builtin_clz((unsigned)page);
  p.ptw = (int)(pt.size(1) << p.page_shift);
  p.rowb = 128;
  p.split = 1; p.qk_scale = (float)qk_scale; p.hq = (int)hq;
  p.num_splits = (int)seq_lens.size(0);
  TORCH_CHECK(p.num_splits >= 2 && p.num_splits <= 4, "verify_full_lr: 2-4 requests");
  TORCH_CHECK(lr >= 2 && lr <= 7, "verify_full_lr: blocks of 2-7 tokens");
  p.meta = meta.data_ptr<int>();
  p.pdl = 0;
  dim3 grid((unsigned)num_splits);
  Params1 q = mkp1(p, (int)grid.x);
  q.lr = (int)lr;
  if (p.page_shift == 0 && (p.pt_stride & 3) == 0 && (reinterpret_cast<uintptr_t>(p.pt) & 15) == 0)   // (mk_Lptal)
    verify1_kernel<1, 1, 1><<<grid, NT2, SMEM1M, at::cuda::getCurrentCUDAStream()>>>(q);
  else if (p.page_shift == 0)                    // (v2) page-1 tables of any stride: 4-byte entry loads
    verify1_kernel<0, 1, 1><<<grid, NT2, SMEM1M, at::cuda::getCurrentCUDAStream()>>>(q);
  else if (p.page_shift >= 2 && p.page_shift <= 6)
    verify1_kernel<3, 1, 1><<<grid, NT2, SMEM1M, at::cuda::getCurrentCUDAStream()>>>(q);
  else
    TORCH_CHECK(false, "verify_full_lr: pages of 1 or 4..64 rows");
}
bool merge_b1_lr(torch::Tensor o_part, torch::Tensor lse_part, int64_t C, int64_t RW, torch::Tensor seq_lens, torch::Tensor qkv,
                 torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t lr) {
  const int c = (int)C, rw = (int)RW, h = (int)hq, nb = (int)seq_lens.size(0);
  const float e = (float)eps;
  constexpr int NW = 12;
  if (nb == 2 && c <= (NW - 1) * 4 * 3) {         // merge_b1's ver 2 choices (VER 3 / 4), LR
    b1m::launch<NW, 3, 3, 1>(o_part, lse_part, c, rw, seq_lens, 0, qkv, v_scale, out, h, e, 1, (int)lr); return true;
  }
  if ((nb == 3 || nb == 4) && c + 15 * nb <= 16 * NW) {
    b1m::launch<NW, 4, 4, 1>(o_part, lse_part, c, rw, seq_lens, nb, qkv, v_scale, out, h, e, 1, (int)lr); return true;
  }
  return false;
}
"""

_VERIFY_EXT = []


def _Lvc2s_post(s):
    tag = "  p.vcb = vcb_cur();   // (mk_Lvc2s) this stream's counter block"
    out, i = [], 0
    while True:
        j = s.find("Params p;", i)
        if j < 0:
            break
        k = j + len("Params p;")
        ind = s[s.rfind("\n", 0, j) + 1:j]
        out.append(s[i:k])
        if not s.startswith("\n" + ind + tag.strip(), k) and ind.strip() == "":
            out.append("\n" + ind + tag.strip())
        i = k
    s = "".join(out) + s[i:]
    out, i = [], 0
    arg = "reinterpret_cast<const __half*>(o_part.data_ptr())"
    while True:
        j = s.find("cudaLaunchKernelEx(&cfg,", i)
        if j < 0:
            break
        k = s.find(arg, j)
        e = s.find(";", j)
        head = s[j:k] if 0 <= k < e else ""
        if head and ("vm::merge_kernel" in head or "vm3::merge_kernel" in head or "vm3w::merge_kernel" in head) and "vcb_cur()" not in head:
            out.append(s[i:k] + "vcb_cur(), ")
            i = k
        else:
            out.append(s[i:j + 1])
            i = j + 1
    return "".join(out) + s[i:]


def _verify_ext():
    if not _VERIFY_EXT:
        import hashlib
        import tempfile
        from torch.utils.cpp_extension import load_inline
        tag = hashlib.sha1((_VERIFY_CPP + _VERIFY_CUDA).encode()).hexdigest()[:12]
        kw = dict(name=f"okc_verify_full_{tag}", cpp_sources=_VERIFY_CPP, cuda_sources=_VERIFY_CUDA,
                  functions=["verify_full", "verify_merge", "merge_b1", "verify_full_dp", "verify_merge_dp", "verify_full_dpz", "verify_merge_dpz", "verify_fullz", "verify_mergez", "verify_full_lr", "merge_b1_lr"], verbose=False,
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"])
        ext = None
        for extra in ({}, {"build_directory": None}):
            try:
                if "build_directory" in extra:
                    extra = {"build_directory": tempfile.mkdtemp(prefix="okc_verify_")}
                ext = load_inline(**kw, **extra)
                break
            except Exception as e:
                print(f"okc: CUDA verify kernel build failed ({type(e).__name__}: {str(e)[:300]})", flush=True)
        _VERIFY_EXT.append(ext)
    return _VERIFY_EXT[0]


TUNE_VERIFY = dict(waves=2.0, waves_b1=1.0, min_split=256)


def _verify_fullz(data, cfg, qkv2, page_table, k_cache, v_cache, out, qk_scale):
    batch, hq, hkv, d, length = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["q_len"]
    device = qkv2.device
    ctas = int(TUNE_VERIFY["waves"] * _num_sms(device))
    rows = (hq // hkv) * length
    slots = ctas + 64 * -(-batch // 64)
    o_part = torch.empty((slots * hkv * rows, d), dtype=torch.float16, device=device)
    lse_part = torch.empty((slots * hkv * rows,), dtype=torch.float32, device=device)
    meta = torch.empty((2,), dtype=torch.int32, device=device)
    _VERIFY_EXT[0].verify_fullz(qkv2, k_cache, v_cache, page_table, data["seq_lens"], data["cache_loc"], data["k_scale"],
                                data["v_scale"], o_part, lse_part, cfg["page_size"], ctas, qk_scale, hq, meta,
                                int(cfg.get("ptx", 0)))
    _VERIFY_EXT[0].verify_mergez(o_part, lse_part, data["seq_lens"], ctas, qkv2, data["v_scale"], out, hq, RMS_EPS)
    return out


def _verify_full(data, cfg, qkv2, page_table, k_cache, v_cache, out, max_keys, qk_scale):
    batch, hq, hkv, d, length = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["q_len"]
    if (cfg["page_size"] == 1 and (page_table.stride(0) % 4 or page_table.data_ptr() % 16) and page_table.stride(1) == 1
            and ((batch == 2 and max_keys >= 30000) or (batch == 3 and 25000 <= max_keys <= 55000))):
        w = page_table.shape[1]
        pt4 = torch.empty((batch, (w + 3) // 4 * 4), dtype=page_table.dtype, device=page_table.device)
        pt4[:, :w].copy_(page_table)
        page_table = pt4[:, :w]
    group = hq // hkv
    device = qkv2.device
    t = TUNE_VERIFY
    bk = batch * max_keys
    one = (batch == 2 and bk <= 220000) or (batch == 3 and bk <= 140000) or (batch == 4 and bk <= 100000)
    ctas = int((t["waves_b1"] if batch == 1 or one else t["waves"]) * _num_sms(device))
    rows = group * length
    slots = ctas + (batch if batch > 1 else 0)
    o_part = torch.empty((slots * hkv * rows, d), dtype=torch.float16, device=device)
    lse_part = torch.empty((slots * hkv * rows,), dtype=torch.float32, device=device)
    meta = torch.empty((2 * batch,), dtype=torch.int32, device=device)
    multi = (batch == 2 or (batch == 3 and max_keys <= 130000) or (batch == 4 and max_keys <= 95000)) and ((cfg["page_size"] == 1 and page_table.stride(0) % 4 == 0 and page_table.data_ptr() % 16 == 0)
                                                                   
                                                                    or 4 <= cfg["page_size"] <= 64)
    if multi:
        ctas = int(t["waves_b1"] * _num_sms(device))
    _VERIFY_EXT[0].verify_full(qkv2, k_cache, v_cache, page_table, data["seq_lens"], data["cache_loc"],
                               data["k_scale"], data["v_scale"], o_part, lse_part, cfg["page_size"], 1 if multi else 0,
                               ctas, qk_scale, hq, meta, int(cfg.get("ptx", 0)))
    if multi and _VERIFY_EXT[0].merge_b1(o_part, lse_part, ctas, hkv * rows, data["seq_lens"], 0, qkv2, data["v_scale"],
                                         out, hq, RMS_EPS, 2):
        return out
    if batch == 1 and _VERIFY_EXT[0].merge_b1(o_part, lse_part, ctas, hkv * rows, data["seq_lens"], 0, qkv2, data["v_scale"],
                                              out, hq, RMS_EPS, 1):
        return out
    if batch == 1:
        merge_sc = triton.next_power_of_2(ctas)
        _merge_rows_bal2[(rows, hkv)](
            o_part, lse_part, meta, qkv2, data["v_scale"], out, qkv2.stride(0),
            HQ=hq, HKV=hkv, D=d, L=length, G=group, B=1, NCTA=ctas, SC=merge_sc, EPS=RMS_EPS,
            num_warps=8 if merge_sc >= 256 else 4, launch_pdl=True)
        return out
    if batch >= 2:
        _VERIFY_EXT[0].verify_merge(o_part, lse_part, data["seq_lens"], ctas, qkv2, data["v_scale"], out, hq, RMS_EPS)
        return out
    merge_sc = min(128, triton.next_power_of_2(-(-ctas // batch) + 2))
    _merge_rows_bal[(rows, batch * hkv)](
        o_part, lse_part, meta, qkv2, data["v_scale"], out, qkv2.stride(0),
        HQ=hq, HKV=hkv, D=d, L=length, G=group, SC=merge_sc, EPS=RMS_EPS, num_warps=4 if merge_sc >= 64 else 2,
        launch_pdl=True)
    return out



_DECODE_CPP = r"""#include <torch/extension.h>
void decode_full(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t split, int64_t num_splits, int64_t window,
double qk_scale, int64_t hq, std::vector<double> inv_freq, int64_t rope, int64_t small, int64_t nsu, int64_t dslots, torch::Tensor cnt);
void decode_merge(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor seq_lens, int64_t split, int64_t num_splits,
torch::Tensor qkv, torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t nsu, int64_t dslots, torch::Tensor cnt);
void decode_fullz(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t split, int64_t num_splits, double qk_scale, int64_t hq,
std::vector<double> inv_freq, int64_t rope, int64_t nsu, int64_t dslots, int64_t nz, int64_t zrows, torch::Tensor cnt);
void decode_mergez(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor seq_lens, int64_t split, int64_t num_splits,
torch::Tensor qkv, torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t nsu, int64_t dslots,
int64_t nz, int64_t zrows, torch::Tensor cnt);
void decode_full_dp(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part, torch::Tensor lse_part, int64_t page, int64_t split, int64_t num_splits, double qk_scale, int64_t hq, int64_t nsu, int64_t dslots, int64_t vb, torch::Tensor cnt);
void decode_fullz_dp(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part, torch::Tensor lse_part, int64_t page, int64_t split, int64_t num_splits, double qk_scale, int64_t hq, int64_t nsu, int64_t dslots, int64_t nz, int64_t zrows, torch::Tensor cnt);
void decode_merge_dp(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor seq_lens, int64_t split, int64_t num_splits, torch::Tensor qkv, torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t nsu, int64_t dslots, int64_t vb, torch::Tensor cnt);
void decode_mergez_dp(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor seq_lens, int64_t split, int64_t num_splits, torch::Tensor qkv, torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t nsu, int64_t dslots, int64_t nz, int64_t zrows, torch::Tensor cnt);
bool merge_b1(torch::Tensor o_part, torch::Tensor lse_part, int64_t C, int64_t RW, torch::Tensor seq_lens, int64_t split,
torch::Tensor qkv, torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t ver);
"""

_DECODE_CUDA = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
constexpr int DCNT_INTS = 128 + 257 + 16 * 257;
__device__ __forceinline__ int sdeal_lb(int l0, int l1, int B, int split, int num_splits) {
const int T = __reduce_add_sync(0xffffffff, l0 + l1), mx = __reduce_max_sync(0xffffffff, max(l0, l1));
const int C = B * num_splits;
if (B > 64 || C <= B || T <= 0) return 0;
const int busy = min(split, mx);
if ((long long)(4 * busy) * (C - B) <= 5LL * T) return 0;
const unsigned q = ((unsigned)T + (unsigned)(C - B) - 1u) / (unsigned)(C - B);
const int Lb = (int)((q + 127u) & ~127u);
return (Lb <= split && busy > Lb + (Lb >> 2)) ? Lb : 0;
}
__device__ __forceinline__ void sdeal_runs(int l0, int l1, int B, int Lb, int lane, int& n0, int& c0, int& n1, int& c1) {
n0 = lane < B ? max(1, (l0 + Lb - 1) / Lb) : 0;
n1 = lane + 32 < B ? max(1, (l1 + Lb - 1) / Lb) : 0;
int i0 = n0, i1 = n1;
#pragma unroll
for (int off = 1; off < 32; off <<= 1) {
const int v0 = __shfl_up_sync(0xffffffff, i0, off), v1 = __shfl_up_sync(0xffffffff, i1, off);
if (lane >= off) { i0 += v0; i1 += v1; }
}
const int t0 = __shfl_sync(0xffffffff, i0, 31);
c0 = i0 - n0; c1 = t0 + i1 - n1;
}
__device__ __forceinline__ int sdeal_n4(int l0, int l1, int l2, int l3, int B, int Lb, int lane) {
const int n = (lane < B ? max(1, (l0 + Lb - 1) / Lb) : 0) + (lane + 32 < B ? max(1, (l1 + Lb - 1) / Lb) : 0)
+ (lane + 64 < B ? max(1, (l2 + Lb - 1) / Lb) : 0) + (lane + 96 < B ? max(1, (l3 + Lb - 1) / Lb) : 0);
return __reduce_add_sync(0xffffffff, n);
}
__device__ __forceinline__ int sdeal_lb4(int l0, int l1, int l2, int l3, int B, int split, int nsu, int S, int lane) {
const int T = __reduce_add_sync(0xffffffff, (l0 + l1) + (l2 + l3));
const int mx = __reduce_max_sync(0xffffffff, max(max(l0, l1), max(l2, l3)));
const int C1 = B * nsu;
if (B > 128 || C1 <= B || S <= B || T <= 0) return 0;
const int busy = min(split, mx);
if ((long long)(4 * busy) * (C1 - B) <= 5LL * T) return 0;
const unsigned q = ((unsigned)T + (unsigned)(S - B) - 1u) / (unsigned)(S - B);
int Lb = (int)((q + 127u) & ~127u);
if (!(Lb <= split && busy > Lb + (Lb >> 2))) return 0;
const int n0 = sdeal_n4(l0, l1, l2, l3, B, Lb, lane);
const int e = n0 - T / Lb;
if (n0 < S && S - e > 0) {
int lr = (int)((((unsigned)T + (unsigned)(S - e) - 1u) / (unsigned)(S - e) + 127u) & ~127u);
if (lr < Lb) {
int nr = sdeal_n4(l0, l1, l2, l3, B, lr, lane);
if (nr > S) {
lr = ((lr + Lb) / 2 + 127) & ~127;
nr = lr < Lb ? sdeal_n4(l0, l1, l2, l3, B, lr, lane) : S + 1;
}
if (nr <= S) Lb = lr;
}
}
return Lb;
}
__device__ __forceinline__ void sdeal_runs4(const int (&l)[4], int B, int Lb, int lane, int (&n)[4], int (&c)[4]) {
int i[4];
#pragma unroll
for (int k = 0; k < 4; ++k) { n[k] = lane + 32 * k < B ? max(1, (l[k] + Lb - 1) / Lb) : 0; i[k] = n[k]; }
#pragma unroll
for (int off = 1; off < 32; off <<= 1) {
#pragma unroll
for (int k = 0; k < 4; ++k) {
const int v = __shfl_up_sync(0xffffffff, i[k], off);
if (lane >= off) i[k] += v;
}
}
int base = 0;
#pragma unroll
for (int k = 0; k < 4; ++k) { c[k] = base + i[k] - n[k]; base += __shfl_sync(0xffffffff, i[k], 31); }
}
namespace s4 {
namespace {
constexpr int D = 64, HKV = 2, G = 8, ROWB = HKV * D;
constexpr int NW = 8, NT = NW * 32;
constexpr int MB = 16;
constexpr int STAGES = 2;
constexpr int KV_MB = MB * ROWB;
constexpr int WARP_SMEM = 2 * STAGES * KV_MB;
constexpr int NEW_SMEM = 2 * KV_MB;
constexpr int RS = D + 4;
constexpr int RED_W = 16 * RS + 32;
static_assert(RED_W * 4 <= WARP_SMEM, "a warp's partial lives in its own K/V ring");
constexpr int RED_SMEM = 0;
constexpr int SMEM = NW * WARP_SMEM > RED_SMEM ? NW * WARP_SMEM : RED_SMEM;
constexpr float THR = 15.0f;
struct Params {
const __nv_bfloat16* qkv; int64_t qkv_stride;
uint8_t* kc; uint8_t* vc;
const int* pt; int64_t pt_stride;
const int* seq_lens; const int64_t* cache_loc;
const float* k_scale; const float* v_scale;
float* o_part; float* lse_part;
int page_shift, split, num_splits, window, rope, hq, ptw;
int sort_sh, nbuck;
int pre0;
float qk_scale;
float inv_freq[32];
int nsu, dslots;
int64_t zrows;
int* cnt;
};
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int swz(int r, int byte) { return r * ROWB + ((((byte >> 4) ^ (r & 7)) << 4) | (byte & 15)); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
int n = valid ? 16 : 0;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_async16p(uint64_t pol, uint32_t dst, const void* src, bool valid) {
int n = valid ? 16 : 0;
asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" :: "r"(dst), "l"(src), "r"(n), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp_async16zp(uint64_t pol, uint32_t dst, const void* src, int e) {
asm volatile("{\n .reg .pred q;\n setp.lt.s32 q, %2, 0;\n cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, q, %3;\n}\n"
:: "r"(dst), "l"(src), "r"(e), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp_async16z(uint32_t dst, const void* src, int e) {
asm volatile("{\n .reg .pred q;\n setp.lt.s32 q, %2, 0;\n cp.async.cg.shared.global [%0], [%1], 16, q;\n}\n"
:: "r"(dst), "l"(src), "r"(e) : "memory");
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src, bool valid) {
int n = valid ? 4 : 0;
asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ uint32_t movm_t(uint32_t x) {
uint32_t r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(x)); return r;
}
__device__ __forceinline__ uint32_t prmt(uint32_t x, uint32_t sel) {
uint32_t r; asm("prmt.b32 %0, %1, 0, %2;\n" : "=r"(r) : "r"(x), "r"(sel)); return r;
}
__device__ __forceinline__ void e4m3x4_to_h2x2(uint32_t x, uint32_t& lo, uint32_t& hi) {
asm("{ .reg .b16 a, b; mov.b32 {a, b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b; }\n"
: "=r"(lo), "=r"(hi) : "r"(x));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint32_t f32x2_to_e4m3x2(float lo, float hi) {
uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ void rope_cs(int pos, float inv, float& c, float& s) {
const float ang = (float)pos * inv;
const float tq = fmaf(ang, 0.636619772f, 12582912.f);
const float qf = tq - 12582912.f;
float x = fmaf(qf, -1.57079601e+00f, ang);
x = fmaf(qf, -3.13916473e-07f, x);
x = fmaf(qf, -5.39030253e-15f, x);
const int qi = __float_as_int(tq) & 3;
const float x2 = x * x;
const float sp = x * fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, -2.5052108e-8f, 2.7557319e-6f), -1.9841270e-4f), 8.3333333e-3f), -1.6666667e-1f), 1.f);
const float cp = fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, 2.0876757e-9f, -2.7557319e-7f), 2.4801587e-5f), -1.3888889e-3f), 4.1666667e-2f), -0.5f), 1.f);
const float s0 = (qi & 1) ? cp : sp, c0 = (qi & 1) ? sp : cp;
s = (qi & 2) ? -s0 : s0;
c = ((qi + 1) & 2) ? -c0 : c0;
}
struct State {
float o[HKV][4][4];
float m[HKV][2];
float l[HKV][2];
};
__device__ __forceinline__ void block(uint32_t kst, uint32_t vst, const uint32_t (&qb)[HKV][2][2][2], int lane,
int nvalid, float escale, State& st) {
const int gid = lane >> 2, tig = lane & 3;
const int mi = lane >> 3, rr = lane & 7, lrow = rr + 8 * (mi & 1);
float s[HKV][4];
#pragma unroll
for (int h = 0; h < HKV; ++h) {
s[h][0] = s[h][1] = s[h][2] = s[h][3] = 0.f;
#pragma unroll
for (int ks = 0; ks < 2; ++ks) {
uint32_t a[4];
ldsm_x4(a, kst + swz(lrow, h * D + ks * 32 + 16 * (mi >> 1)));
uint32_t al[4], ah[4];
#pragma unroll
for (int q = 0; q < 4; ++q) e4m3x4_to_h2x2(a[q], al[q], ah[q]);
mma_f16(s[h], al, qb[h][ks][0][0], qb[h][ks][0][1]);
mma_f16(s[h], ah, qb[h][ks][1][0], qb[h][ks][1][1]);
}
}
const bool v0 = gid < nvalid, v1 = gid + 8 < nvalid;
float p[HKV][4], tm = -INFINITY;
#pragma unroll
for (int h = 0; h < HKV; ++h)
#pragma unroll
for (int e = 0; e < 4; ++e) {
float t = fmaf(s[h][e], escale, -st.m[h][e & 1]);
if (nvalid < MB) t = ((e < 2) ? v0 : v1) ? t : -INFINITY;
tm = fmaxf(tm, t);
p[h][e] = ex2(t);
}
if (__any_sync(0xffffffff, tm > THR)) {
float bm[HKV][2];
#pragma unroll
for (int h = 0; h < HKV; ++h)
#pragma unroll
for (int c = 0; c < 2; ++c) {
float x0 = s[h][c] * escale, x1 = s[h][c + 2] * escale;
if (nvalid < MB) { x0 = v0 ? x0 : -INFINITY; x1 = v1 ? x1 : -INFINITY; }
bm[h][c] = fmaxf(x0, x1);
}
#pragma unroll
for (int off = 4; off < 32; off <<= 1)
#pragma unroll
for (int h = 0; h < HKV; ++h)
#pragma unroll
for (int c = 0; c < 2; ++c) bm[h][c] = fmaxf(bm[h][c], __shfl_xor_sync(0xffffffff, bm[h][c], off));
#pragma unroll
for (int h = 0; h < HKV; ++h)
#pragma unroll
for (int c = 0; c < 2; ++c) {
const bool up = bm[h][c] > st.m[h][c] + THR;
const float mn = up ? bm[h][c] : st.m[h][c];
const float alpha = up ? ex2(st.m[h][c] - mn) : 1.f;
st.m[h][c] = mn;
st.l[h][c] *= alpha;
#pragma unroll
for (int mt = 0; mt < 4; ++mt) { st.o[h][mt][c] *= alpha; st.o[h][mt][c + 2] *= alpha; }
float t0 = fmaf(s[h][c], escale, -mn), t1 = fmaf(s[h][c + 2], escale, -mn);
if (nvalid < MB) { t0 = v0 ? t0 : -INFINITY; t1 = v1 ? t1 : -INFINITY; }
p[h][c] = ex2(t0);
p[h][c + 2] = ex2(t1);
}
}
#pragma unroll
for (int h = 0; h < HKV; ++h) {
const float p0 = p[h][0], p1 = p[h][1], p2 = p[h][2], p3 = p[h][3];
st.l[h][0] += p0 + p2;
st.l[h][1] += p1 + p3;
const uint32_t b0 = movm_t(pack_h2(p0, p1)), b1 = movm_t(pack_h2(p2, p3));
#pragma unroll
for (int mp = 0; mp < 2; ++mp) {
uint32_t r[4];
ldsm_x4_t(r, vst + swz(lrow, h * D + (2 * mp + (mi >> 1)) * 16));
#pragma unroll
for (int j = 0; j < 2; ++j) {
uint32_t a[4];
e4m3x4_to_h2x2(prmt(r[2 * j], 0x3120), a[0], a[1]);
e4m3x4_to_h2x2(prmt(r[2 * j + 1], 0x3120), a[2], a[3]);
mma_f16(st.o[h][2 * mp + j], a, b0, b1);
}
}
}
}
__device__ __forceinline__ const uint8_t* row_at(const uint8_t* base, uint32_t r, uint32_t rowb) {
uint64_t a;
asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(a) : "r"(r), "r"(rowb), "l"(reinterpret_cast<uint64_t>(base)));
return reinterpret_cast<const uint8_t*>(a);
}
template <int P1, int SORT, int NE, int KL = 2, int ZG = 0, int NKP = 1>
__global__ void __launch_bounds__(NT, 2) decode_kernel(Params p) {
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
uint64_t kvpol_;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(kvpol_));
extern __shared__ __align__(128) uint8_t smem[];
const int zb_ = ZG ? (int)blockIdx.z * 128 : 0;
int* const gc_ = ZG ? p.cnt + 385 + blockIdx.z * 257 : p.cnt + 128;
int run = blockIdx.y * gridDim.x + blockIdx.x;
int* ls = nullptr;
if constexpr (KL == 4) {
__shared__ int s_loop[4];
ls = s_loop;
if (threadIdx.x == 0) ls[0] = run;
}
next_run:
int s = blockIdx.x, b = blockIdx.y;
const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
const int gid = lane >> 2, tig = lane & 3;
int seq = p.seq_lens[(zb_ + b) / NKP];
const int dl0 = lane < (int)gridDim.y ? p.seq_lens[(zb_ + lane) / NKP] : 0, dl1 = lane + 32 < (int)gridDim.y ? p.seq_lens[(zb_ + lane + 32) / NKP] : 0;
int dl2 = 0, dl3 = 0;
if constexpr (KL == 4) {
dl2 = lane + 64 < (int)gridDim.y ? p.seq_lens[(zb_ + lane + 64) / NKP] : 0;
dl3 = lane + 96 < (int)gridDim.y ? p.seq_lens[(zb_ + lane + 96) / NKP] : 0;
}
int start = s * p.split;
int end = min(start + p.split, seq);
const int wsplit = p.split / NW;
int wsp = wsplit;
int wstart = start + w * wsp;
int wend = min(wstart + wsp, end);
int nmb = wend > wstart ? (wend - wstart + MB - 1) / MB : 0;
int nlast = (max(seq, 1) - 1) / p.split;
const uint32_t wsm = smem_u32(smem) + w * WARP_SMEM;
const uint32_t kst = wsm, vst = wsm + STAGES * KV_MB;
const int* ptb = p.pt + (int64_t)((zb_ + b) / NKP) * p.pt_stride;
const int pc = lane & 7, pk = lane >> 3;
const int pmask = (1 << p.page_shift) - 1;
int plim = min(p.ptw, wstart + wsp);
const uint8_t* kb0 = p.kc + pc * 16;
const uint8_t* vb0 = p.vc + pc * 16;
const uint32_t rowb = ROWB;
int* stg = reinterpret_cast<int*>(p.pre0 ? smem + NW * WARP_SMEM + NW * wsplit * 4 + w * (wsplit + p.nbuck) * 4
: smem + w * WARP_SMEM);
int* srt = reinterpret_cast<int*>(smem + NW * WARP_SMEM) + w * wsplit;
int nval = 0, u0 = 0;
auto stage_entries = [&]() {
for (int i = lane; i < wsp; i += 32) {
const int key = wstart + i;
cp_async4(smem_u32(stg + i), ptb + min(key, plim - 1), key < plim);
}
cp_commit();
};
int er[NE > 0 ? NE : 1], tr[NE > 0 ? NE : 1];
auto stage_regs = [&]() {
#pragma unroll
for (int k = 0; k < (NE > 0 ? NE : 1); ++k) {
const int key = wstart + 32 * k + lane;
er[k] = key < plim ? __ldg(ptb + key) * NKP + (zb_ + b) % NKP : -1;
}
};
if (KL == 2 || run == (int)(blockIdx.y * gridDim.x + blockIdx.x)) {
if (SORT && NE == 0) stage_entries();
else if (SORT) stage_regs();
}
auto load_raw = [&](int j, int (&e)[4]) {
#pragma unroll
for (int i = 0; i < 4; ++i) {
int key = wstart + j * MB + pk + 4 * i;
if (SORT) { const int idx = j * MB + pk + 4 * i; e[i] = idx < nval ? srt[idx - u0] : -1; }
else if (P1) e[i] = key < plim ? __ldg(ptb + key) * NKP + (zb_ + b) % NKP : -1;
else e[i] = key < plim ? __ldg(ptb + (key >> p.page_shift)) : -1;
}
};
auto issue = [&](int j, const int (&e)[4]) {
const int st = j % STAGES;
#pragma unroll
for (int i = 0; i < 4; ++i) {
int key = wstart + j * MB + pk + 4 * i, kr = pk + 4 * i;
const bool ok = SORT ? e[i] >= 0 : (e[i] >= 0 && key < wend);
uint32_t off = st * KV_MB + swz(kr, pc * 16);
if (P1 && SORT) {
const uint32_t r = (uint32_t)max(e[i], 0);
cp_async16zp(kvpol_, kst + off, row_at(kb0, r, rowb), e[i]);
cp_async16zp(kvpol_, vst + off, row_at(vb0, r, rowb), e[i]);
} else if (P1) {
const uint32_t r = ok ? (uint32_t)e[i] : 0u;
cp_async16p(kvpol_, kst + off, row_at(kb0, r, rowb), ok);
cp_async16p(kvpol_, vst + off, row_at(vb0, r, rowb), ok);
} else {
int64_t row = ok ? (((int64_t)e[i] << p.page_shift) + (key & pmask)) * NKP + (zb_ + b) % NKP : 0;
cp_async16p(kvpol_, kst + off, p.kc + row * ROWB + pc * 16, ok);
cp_async16p(kvpol_, vst + off, p.vc + row * ROWB + pc * 16, ok);
}
}
};
int e0[STAGES - 1][4];
int ea[4] = {-1, -1, -1, -1}, eb[4] = {-1, -1, -1, -1};
if (!SORT && (KL == 2 || run == (int)(blockIdx.y * gridDim.x + blockIdx.x))) {
#pragma unroll
for (int j = 0; j < STAGES - 1; ++j) load_raw(j, e0[j]);
load_raw(STAGES - 1, ea);
load_raw(STAGES, eb);
}
if constexpr (KL == 4) {
if (gridDim.y <= 128) {
const int B = gridDim.y;
const int Lb = sdeal_lb4(dl0, dl1, dl2, dl3, B, p.split, p.nsu, p.dslots, lane);
if (tid == 0) ls[1] = Lb;
if (Lb) {
const int ll[4] = {dl0, dl1, dl2, dl3};
int nn[4], cc[4];
sdeal_runs4(ll, B, Lb, lane, nn, cc);
{ const int nall = __shfl_sync(0xffffffff, cc[3] + nn[3], 31); if (tid == 0) ls[2] = nall; }
const int c = run;
unsigned mk[4];
#pragma unroll
for (int k = 0; k < 4; ++k) mk[k] = __ballot_sync(0xffffffff, nn[k] > 0 && c >= cc[k] && c < cc[k] + nn[k]);
const int kk = mk[0] ? 0 : mk[1] ? 1 : mk[2] ? 2 : mk[3] ? 3 : -1;
if (kk >= 0) {
const unsigned m = kk == 0 ? mk[0] : kk == 1 ? mk[1] : kk == 2 ? mk[2] : mk[3];
const int srcl = __ffs(m) - 1;
const int ck = kk == 0 ? cc[0] : kk == 1 ? cc[1] : kk == 2 ? cc[2] : cc[3];
const int nk = kk == 0 ? nn[0] : kk == 1 ? nn[1] : kk == 2 ? nn[2] : nn[3];
const int lk = kk == 0 ? dl0 : kk == 1 ? dl1 : kk == 2 ? dl2 : dl3;
const int cb = __shfl_sync(0xffffffff, ck, srcl), nb = __shfl_sync(0xffffffff, nk, srcl);
seq = __shfl_sync(0xffffffff, lk, srcl);
b = srcl + 32 * kk;
s = c - cb;
start = s * Lb;
end = min(start + Lb, seq);
nlast = nb - 1;
} else {
s = 1; start = 1; seq = 0; end = 0; nlast = -1;
}
wsp = Lb / NW;
wstart = start + w * wsp;
wend = min(wstart + wsp, end);
nmb = wend > wstart ? (wend - wstart + MB - 1) / MB : 0;
ptb = p.pt + (int64_t)((zb_ + b) / NKP) * p.pt_stride;
plim = min(p.ptw, wstart + wsp);
if (SORT && NE == 0) {
cp_wait<0>();
__syncwarp();
stage_entries();
} else if (SORT) {
stage_regs();
} else {
#pragma unroll
for (int j = 0; j < STAGES - 1; ++j) load_raw(j, e0[j]);
load_raw(STAGES - 1, ea);
load_raw(STAGES, eb);
}
}
}
} else {
if (gridDim.y <= 64) {
const int B = gridDim.y;
const int l0 = dl0, l1 = dl1;
const int Lb = sdeal_lb(l0, l1, B, p.split, p.num_splits);
if (Lb) {
int n0, c0, n1, c1;
sdeal_runs(l0, l1, B, Lb, lane, n0, c0, n1, c1);
const int c = blockIdx.y * p.num_splits + blockIdx.x;
const unsigned m0 = __ballot_sync(0xffffffff, n0 > 0 && c >= c0 && c < c0 + n0);
const unsigned m1 = __ballot_sync(0xffffffff, n1 > 0 && c >= c1 && c < c1 + n1);
if (m0 | m1) {
const bool hi = m0 == 0u;
const int srcl = __ffs(hi ? m1 : m0) - 1;
const int cb = __shfl_sync(0xffffffff, hi ? c1 : c0, srcl), nb = __shfl_sync(0xffffffff, hi ? n1 : n0, srcl);
seq = __shfl_sync(0xffffffff, hi ? l1 : l0, srcl);
b = hi ? srcl + 32 : srcl;
s = c - cb;
start = s * Lb;
end = min(start + Lb, seq);
nlast = nb - 1;
} else {
s = 1; start = 1; seq = 0; end = 0; nlast = -1;
}
wsp = Lb / NW;
wstart = start + w * wsp;
wend = min(wstart + wsp, end);
nmb = wend > wstart ? (wend - wstart + MB - 1) / MB : 0;
ptb = p.pt + (int64_t)((zb_ + b) / NKP) * p.pt_stride;
plim = min(p.ptw, wstart + wsp);
if (SORT && NE == 0) {
cp_wait<0>();
__syncwarp();
stage_entries();
} else if (SORT) {
stage_regs();
} else {
#pragma unroll
for (int j = 0; j < STAGES - 1; ++j) load_raw(j, e0[j]);
load_raw(STAGES - 1, ea);
load_raw(STAGES, eb);
}
}
}
}
if (s > 0 && start >= seq) {
if (SORT && NE == 0) cp_wait<0>();
return;
}
if (SORT && NE > 0) {
nval = max(0, wend - wstart);
int* cnt = reinterpret_cast<int*>(smem + NW * WARP_SMEM + NW * wsplit * 4) + w * p.nbuck;
for (int k = lane; k < p.nbuck; k += 32) cnt[k] = 0;
#pragma unroll
for (int k = 0; k < NE; ++k) if (32 * k + lane >= nval) er[k] = -1;
__syncwarp();
if (p.pre0) {
u0 = min(MB, nval);
#pragma unroll
for (int i = 0; i < 4; ++i) e0[0][i] = __shfl_sync(0xffffffff, er[0], pk + 4 * i);
if (nmb > 0) issue(0, e0[0]);
cp_commit();
if (lane < MB) er[0] = -1;
}
int ns;
{
const int x0 = __shfl_sync(0xffffffff, er[0], (lane + u0) & 31);
const int x1 = __shfl_sync(0xffffffff, er[NE > 1 ? 1 : 0], (lane + u0) & 31);
const int i = u0 + lane;
const int ei = lane + u0 < 32 ? x0 : x1;
const int ba = i < nval ? ei >> p.sort_sh : -1 - lane, bb = __shfl_down_sync(0xffffffff, ba, 1);
ns = __popc(__ballot_sync(0xffffffff, lane < 31 && ba == bb)) >= 16 ? u0 : nval;
}
int pq0 = -1, pq1 = -1;
if (ns == nval) {
#pragma unroll
for (int k = 0; k < NE; ++k)
if (er[k] >= 0) {
const int bk = er[k] >> p.sort_sh;
tr[k] = atomicAdd(cnt + bk, 1);
if ((NE >= 42 || !p.pre0) && bk < 2) { if (bk == 0) pq0 = er[k]; else pq1 = er[k]; }
}
}
if (pq0 >= 0) {
{ const uint8_t* r = row_at(p.kc, (uint32_t)pq0, rowb); asm volatile("prefetch.global.L2 [%0];" :: "l"(r) : "memory"); }
{ const uint8_t* r = row_at(p.vc, (uint32_t)pq0, rowb); asm volatile("prefetch.global.L2 [%0];" :: "l"(r) : "memory"); }
}
if (pq1 >= 0) {
{ const uint8_t* r = row_at(p.kc, (uint32_t)pq1, rowb); asm volatile("prefetch.global.L2 [%0];" :: "l"(r) : "memory"); }
{ const uint8_t* r = row_at(p.vc, (uint32_t)pq1, rowb); asm volatile("prefetch.global.L2 [%0];" :: "l"(r) : "memory"); }
}
__syncwarp();
{
const int per = (p.nbuck + 31) >> 5, k0 = lane * per, k1 = min(k0 + per, p.nbuck);
int run = 0;
for (int k = k0; k < k1; ++k) run += cnt[k];
int incl = run;
#pragma unroll
for (int off = 1; off < 32; off <<= 1) {
const int v = __shfl_up_sync(0xffffffff, incl, off);
if (lane >= off) incl += v;
}
int base = incl - run;
for (int k = k0; k < k1; ++k) { const int c = cnt[k]; cnt[k] = base; base += c; }
}
__syncwarp();
if (ns == nval) {
#pragma unroll
for (int k = 0; k < NE; ++k)
if (er[k] >= 0) srt[cnt[er[k] >> p.sort_sh] + tr[k]] = er[k];
} else {
#pragma unroll
for (int k = 0; k < NE; ++k) {
const int i = 32 * k + lane;
if (i >= u0 && i < nval) srt[i - u0] = er[k];
}
}
__syncwarp();
if (!p.pre0) {
#pragma unroll
for (int j = 0; j < STAGES - 1; ++j) load_raw(j, e0[j]);
}
load_raw(STAGES - 1, ea);
load_raw(STAGES, eb);
} else if (SORT) {
nval = max(0, wend - wstart);
int* cnt = stg + wsplit;
for (int k = lane; k < p.nbuck; k += 32) cnt[k] = 0;
cp_wait<0>();
__syncwarp();
if constexpr (NKP > 1) {
for (int i = lane; i < nval; i += 32) stg[i] = stg[i] * NKP + (zb_ + b) % NKP;
__syncwarp();
}
if (p.pre0) {
u0 = min(MB, nval);
#pragma unroll
for (int i = 0; i < 4; ++i) { const int idx = pk + 4 * i; e0[0][i] = idx < u0 ? stg[idx] : -1; }
if (nmb > 0) issue(0, e0[0]);
cp_commit();
}
int ns;
{
const int i = u0 + lane;
const int ba = i < nval ? stg[i] >> p.sort_sh : -1 - lane, bb = __shfl_down_sync(0xffffffff, ba, 1);
ns = __popc(__ballot_sync(0xffffffff, lane < 31 && ba == bb)) >= 16 ? u0 : nval;
}
int pq0 = -1;
for (int i = u0 + lane; i < ns; i += 32) {
const int e = stg[i];
const int bk = e >> p.sort_sh;
atomicAdd(cnt + bk, 1);
if (!p.pre0 && bk < 1) { pq0 = e; }
}
if (pq0 >= 0) {
{ const uint8_t* r = row_at(p.kc, (uint32_t)pq0, rowb); asm volatile("prefetch.global.L2 [%0];" :: "l"(r) : "memory"); }
{ const uint8_t* r = row_at(p.vc, (uint32_t)pq0, rowb); asm volatile("prefetch.global.L2 [%0];" :: "l"(r) : "memory"); }
}
__syncwarp();
{
const int per = (p.nbuck + 31) >> 5, k0 = lane * per, k1 = min(k0 + per, p.nbuck);
int run = 0;
for (int k = k0; k < k1; ++k) run += cnt[k];
int incl = run;
#pragma unroll
for (int off = 1; off < 32; off <<= 1) {
const int v = __shfl_up_sync(0xffffffff, incl, off);
if (lane >= off) incl += v;
}
int base = incl - run;
for (int k = k0; k < k1; ++k) { const int c = cnt[k]; cnt[k] = base; base += c; }
}
__syncwarp();
for (int i = u0 + lane; i < ns; i += 32) {
const int e = stg[i];
srt[atomicAdd(cnt + (e >> p.sort_sh), 1)] = e;
}
if (ns < nval) {
for (int i = u0 + lane; i < nval; i += 32) srt[i - u0] = stg[i];
}
__syncwarp();
if (!p.pre0) {
#pragma unroll
for (int j = 0; j < STAGES - 1; ++j) load_raw(j, e0[j]);
}
load_raw(STAGES - 1, ea);
load_raw(STAGES, eb);
}
#pragma unroll
for (int j = 0; j < STAGES - 1; ++j) {
if (j < nmb && !(SORT && p.pre0)) issue(j, e0[j]);
cp_commit();
}
const float k_scale = *p.k_scale;
const float escale = p.qk_scale * k_scale;
uint32_t qb[HKV][2][2][2];
{
float x[HKV][16];
#pragma unroll
for (int h = 0; h < HKV; ++h) {
const __nv_bfloat16* row = p.qkv + (int64_t)((zb_ + b) / NKP) * p.qkv_stride + (((zb_ + b) % NKP) * HKV * G + h * G + gid) * D;
#pragma unroll
for (int k = 0; k < 4; ++k) {
uint2 v = *reinterpret_cast<const uint2*>(row + 16 * k + tig * 4);
float2 f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.x));
float2 f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.y));
x[h][4 * k] = f0.x; x[h][4 * k + 1] = f0.y; x[h][4 * k + 2] = f1.x; x[h][4 * k + 3] = f1.y;
}
}
#pragma unroll
for (int h = 0; h < HKV; ++h) {
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 16; ++i) ss += x[h][i] * x[h][i];
ss += __shfl_xor_sync(0xffffffff, ss, 1);
ss += __shfl_xor_sync(0xffffffff, ss, 2);
const float r = rsqrtf(ss / D + 1e-5f);
#pragma unroll
for (int i = 0; i < 16; ++i) x[h][i] *= r;
}
if (false) {
#pragma unroll
for (int k = 0; k < 4; ++k)
#pragma unroll
for (int pr = 0; pr < 2; ++pr) {
float c, sn;
rope_cs(seq, p.inv_freq[k * 8 + tig * 2 + pr], c, sn);
#pragma unroll
for (int h = 0; h < HKV; ++h) {
float e0 = x[h][4 * k + 2 * pr], e1 = x[h][4 * k + 2 * pr + 1];
x[h][4 * k + 2 * pr] = e0 * c - e1 * sn;
x[h][4 * k + 2 * pr + 1] = e0 * sn + e1 * c;
}
}
}
#pragma unroll
for (int h = 0; h < HKV; ++h)
#pragma unroll
for (int k = 0; k < 4; ++k) {
const float* y = &x[h][4 * k];
qb[h][k >> 1][0][k & 1] = pack_h2(y[0], y[1]);
qb[h][k >> 1][1][k & 1] = pack_h2(y[2], y[3]);
}
}
State st;
#pragma unroll
for (int h = 0; h < HKV; ++h) {
st.m[h][0] = st.m[h][1] = -INFINITY;
st.l[h][0] = st.l[h][1] = 0.f;
#pragma unroll
for (int mt = 0; mt < 4; ++mt) st.o[h][mt][0] = st.o[h][mt][1] = st.o[h][mt][2] = st.o[h][mt][3] = 0.f;
}
auto step = [&](int j, int (&e)[4]) {
cp_wait<STAGES - 2>();
__syncwarp();
const int nxt = j + STAGES - 1;
if (nxt < nmb) issue(nxt, e);
cp_commit();
if (nxt + 2 < nmb) load_raw(nxt + 2, e);
const int stg = j % STAGES;
block(kst + stg * KV_MB, vst + stg * KV_MB, qb, lane, min(MB, wend - (wstart + j * MB)), escale, st);
};
for (int j = 0; j < nmb; j += 2) {
step(j, ea);
if (j + 1 < nmb) step(j + 1, eb);
}
cp_wait<0>();
if (s == nlast && w == NW - 1) {
__syncwarp();
uint8_t* nk = smem + w * WARP_SMEM;
uint8_t* nv = nk + STAGES * KV_MB;
const __nv_bfloat16* krow = p.qkv + (int64_t)((zb_ + b) / NKP) * p.qkv_stride + (p.hq + ((zb_ + b) % NKP) * HKV) * D;
float kx[4], vx[4];
{
uint2 kv2 = *reinterpret_cast<const uint2*>(krow + 4 * lane);
uint2 vv2 = *reinterpret_cast<const uint2*>(krow + HKV * NKP * D + 4 * lane);
float2 a0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&kv2.x));
float2 a1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&kv2.y));
float2 b0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&vv2.x));
float2 b1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&vv2.y));
kx[0] = a0.x; kx[1] = a0.y; kx[2] = a1.x; kx[3] = a1.y;
vx[0] = b0.x; vx[1] = b0.y; vx[2] = b1.x; vx[3] = b1.y;
}
float ss = kx[0] * kx[0] + kx[1] * kx[1] + kx[2] * kx[2] + kx[3] * kx[3];
#pragma unroll
for (int off = 1; off < 16; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
const float kr = rsqrtf(ss / D + 1e-5f) / k_scale;
if (false) {
const int d0 = (4 * lane) & (D - 1);
#pragma unroll
for (int pr = 0; pr < 2; ++pr) {
float c, sn;
rope_cs(seq, p.inv_freq[d0 / 2 + pr], c, sn);
float e0 = kx[2 * pr], e1 = kx[2 * pr + 1];
kx[2 * pr] = e0 * c - e1 * sn;
kx[2 * pr + 1] = e0 * sn + e1 * c;
}
}
const uint32_t k8 = f32x2_to_e4m3x2(kx[0] * kr, kx[1] * kr) | (f32x2_to_e4m3x2(kx[2] * kr, kx[3] * kr) << 16);
const float vi = 1.f / *p.v_scale;
const uint32_t v8 = f32x2_to_e4m3x2(vx[0] * vi, vx[1] * vi) | (f32x2_to_e4m3x2(vx[2] * vi, vx[3] * vi) << 16);
const int64_t crow = p.cache_loc[(zb_ + b) / NKP] * NKP + (zb_ + b) % NKP;
*reinterpret_cast<uint32_t*>(p.kc + crow * ROWB + 4 * lane) = k8;
*reinterpret_cast<uint32_t*>(p.vc + crow * ROWB + 4 * lane) = v8;
for (int z = lane; z < MB * 8; z += 32) {
const int zr = z >> 3, zc = z & 7;
*reinterpret_cast<uint4*>(nk + swz(zr, zc * 16)) = make_uint4(0, 0, 0, 0);
*reinterpret_cast<uint4*>(nv + swz(zr, zc * 16)) = make_uint4(0, 0, 0, 0);
}
__syncwarp();
*reinterpret_cast<uint32_t*>(nk + swz(0, 4 * lane)) = k8;
*reinterpret_cast<uint32_t*>(nv + swz(0, 4 * lane)) = v8;
__syncwarp();
block(smem_u32(nk), smem_u32(nv), qb, lane, 1, escale, st);
__syncwarp();
}
__syncwarp();
float* red_w = reinterpret_cast<float*>(smem + w * WARP_SMEM);
#pragma unroll
for (int h = 0; h < HKV; ++h)
#pragma unroll
for (int c = 0; c < 2; ++c) {
float lt = st.l[h][c];
lt += __shfl_xor_sync(0xffffffff, lt, 4);
lt += __shfl_xor_sync(0xffffffff, lt, 8);
lt += __shfl_xor_sync(0xffffffff, lt, 16);
const int row = h * G + 2 * tig + c;
if (gid == 0) { red_w[16 * RS + row] = st.m[h][c]; red_w[16 * RS + 16 + row] = lt; }
#pragma unroll
for (int mt = 0; mt < 4; ++mt)
*reinterpret_cast<float2*>(red_w + row * RS + 16 * mt + 2 * gid) = make_float2(st.o[h][mt][c], st.o[h][mt][c + 2]);
}
__syncthreads();
for (int q = tid; q < 16 * (D / 4); q += NT) {
const int row = q / (D / 4), c4 = (q % (D / 4)) * 4;
float mmax = -INFINITY;
#pragma unroll
for (int ww = 0; ww < NW; ++ww) mmax = fmaxf(mmax, reinterpret_cast<const float*>(smem + ww * WARP_SMEM)[16 * RS + row]);
const float msafe = mmax == -INFINITY ? 0.f : mmax;
float lsum = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int ww = 0; ww < NW; ++ww) {
const float* rw = reinterpret_cast<const float*>(smem + ww * WARP_SMEM);
const float sc = ex2(rw[16 * RS + row] - msafe);
lsum += rw[16 * RS + 16 + row] * sc;
const float4 v = *reinterpret_cast<const float4*>(rw + row * RS + c4);
acc[0] += v.x * sc; acc[1] += v.y * sc; acc[2] += v.z * sc; acc[3] += v.w * sc;
}
const float inv = lsum > 0.f ? 1.f / lsum : 0.f;
const int64_t prow = KL == 4 ? (int64_t)ls[0] * 16 + row + (ZG ? (int64_t)blockIdx.z * p.zrows : (int64_t)0) : ((int64_t)blockIdx.y * p.num_splits + blockIdx.x) * 16 + row;
{
uint64_t evl;
asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(evl));
asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(p.o_part + prow * D + c4),
"f"(acc[0] * inv), "f"(acc[1] * inv), "f"(acc[2] * inv), "f"(acc[3] * inv), "l"(evl) : "memory");
if (c4 == 0) {
const float lv = lsum > 0.f ? mmax + log2f(lsum) : -INFINITY;
asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" :: "l"(p.lse_part + prow), "f"(lv), "l"(evl) : "memory");
}
}
}
if (KL == 4 ? gridDim.y <= 128 : gridDim.y <= 64) {
__syncthreads();
if (tid == 0)
asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"((KL == 4 ? gc_ : p.cnt) + b) : "memory");
}
if constexpr (KL == 4) {
if (ls[1]) {
if (tid == 0) {
const int k = atomicAdd(gc_ + 256, 1);
if (k == ls[2] - 1) gc_[256] = 0;
ls[0] = (int)(gridDim.x * gridDim.y) + k;
}
__syncthreads();
run = ls[0];
if (run < ls[2]) goto next_run;
}
}
}
}
template <int NKP> static void run_t(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t split, int64_t num_splits, int64_t window,
double qk_scale, int64_t hq, std::vector<double> inv_freq, int64_t rope, int64_t nsu, int64_t dslots, int64_t vb_, int* cnt_) {
constexpr int SORT_MAX = 112 * 1024;
static bool attr = false;
if (!attr) {
cudaFuncSetAttribute(decode_kernel<0, 0, 0, 2, 0, NKP>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(decode_kernel<1, 0, 0, 2, 0, NKP>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(decode_kernel<1, 1, 0, 2, 0, NKP>, cudaFuncAttributeMaxDynamicSharedMemorySize, SORT_MAX);
cudaFuncSetAttribute(decode_kernel<1, 1, 21, 2, 0, NKP>, cudaFuncAttributeMaxDynamicSharedMemorySize, SORT_MAX);
cudaFuncSetAttribute(decode_kernel<1, 1, 24, 2, 0, NKP>, cudaFuncAttributeMaxDynamicSharedMemorySize, SORT_MAX);
cudaFuncSetAttribute(decode_kernel<1, 1, 32, 2, 0, NKP>, cudaFuncAttributeMaxDynamicSharedMemorySize, SORT_MAX);
cudaFuncSetAttribute(decode_kernel<1, 1, 42, 2, 0, NKP>, cudaFuncAttributeMaxDynamicSharedMemorySize, SORT_MAX);
cudaFuncSetAttribute(decode_kernel<0, 0, 0, 4, 0, NKP>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(decode_kernel<1, 0, 0, 4, 0, NKP>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(decode_kernel<1, 1, 0, 4, 0, NKP>, cudaFuncAttributeMaxDynamicSharedMemorySize, SORT_MAX);
cudaFuncSetAttribute(decode_kernel<0, 0, 0, 4, 1, NKP>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(decode_kernel<1, 0, 0, 4, 1, NKP>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(decode_kernel<1, 1, 0, 4, 1, NKP>, cudaFuncAttributeMaxDynamicSharedMemorySize, SORT_MAX);
attr = true;
}
Params p;
p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.qkv_stride = qkv.stride(0);
p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
p.pt = pt.data_ptr<int>();
p.pt_stride = pt.stride(0);
p.seq_lens = seq_lens.data_ptr<int>();
p.cache_loc = cache_loc.data_ptr<int64_t>();
p.k_scale = k_scale.data_ptr<float>();
p.v_scale = v_scale.data_ptr<float>();
TORCH_CHECK(o_part.scalar_type() == at::kFloat, "decode_full (batch > 2): FP32 partials");
p.o_part = o_part.data_ptr<float>();
p.lse_part = lse_part.data_ptr<float>();
for (int i = 0; i < 32; ++i) p.inv_freq[i] = i < (int)inv_freq.size() ? (float)inv_freq[i] : 0.f;
p.page_shift = 31 - __builtin_clz((unsigned)page);
p.ptw = (int)(pt.size(1) << p.page_shift);
TORCH_CHECK(window == 0, "decode_full: full layers only");
p.split = (int)split; p.num_splits = (int)num_splits; p.window = (int)window;
p.rope = (int)rope; p.hq = (int)hq; p.qk_scale = (float)qk_scale;
p.nsu = (int)nsu; p.dslots = (int)dslots;
p.zrows = 0;
p.cnt = cnt_;
dim3 grid((unsigned)num_splits, (unsigned)vb_);
const int64_t rows = kc.numel() / ROWB;
p.sort_sh = 16;
p.nbuck = (int)((rows + (1 << 16) - 1) >> 16);
const int wsplit = p.split / NW;
const int smem_sort0 = SMEM + NW * wsplit * 4;
const int smem_pre = smem_sort0 + NW * (wsplit + p.nbuck) * 4;
const int per_sm0 = 233472 / (smem_sort0 + 1024), per_smp = 233472 / (smem_pre + 1024);
p.pre0 = smem_pre <= SORT_MAX && per_smp >= (per_sm0 < 2 ? per_sm0 : 2) ? 1 : 0;
const int smem_sort = p.pre0 ? smem_pre : smem_sort0;
const bool sort = p.page_shift == 0 && wsplit + p.nbuck <= WARP_SMEM / 4 && smem_sort <= SORT_MAX && p.ptw >= 1
&& vb_ >= 7;
const int nk = (wsplit + 31) / 32;
const int ne = nk < 16 ? 0 : nk <= 21 ? 21 : nk <= 24 ? 24 : nk <= 32 ? 32 : nk <= 42 ? 42 : 0;
const int smem_treg = SMEM + NW * wsplit * 4 + NW * p.nbuck * 4;
const bool treg = sort && (ne == 21 || ne == 24 || ne == 32 || ne == 42) && smem_treg <= SORT_MAX;
if (vb_ > 64 && vb_ <= 128) {
if (sort) decode_kernel<1, 1, 0, 4, 0, NKP><<<grid, NT, smem_sort, at::cuda::getCurrentCUDAStream()>>>(p);
else if (p.page_shift == 0) decode_kernel<1, 0, 0, 4, 0, NKP><<<grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
else decode_kernel<0, 0, 0, 4, 0, NKP><<<grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
return;
}
if (treg) {
p.pre0 = 1;
if (ne == 21) decode_kernel<1, 1, 21, 2, 0, NKP><<<grid, NT, smem_treg, at::cuda::getCurrentCUDAStream()>>>(p);
else if (ne == 24) decode_kernel<1, 1, 24, 2, 0, NKP><<<grid, NT, smem_treg, at::cuda::getCurrentCUDAStream()>>>(p);
else if (ne == 32) decode_kernel<1, 1, 32, 2, 0, NKP><<<grid, NT, smem_treg, at::cuda::getCurrentCUDAStream()>>>(p);
else if (ne == 42) decode_kernel<1, 1, 42, 2, 0, NKP><<<grid, NT, smem_treg, at::cuda::getCurrentCUDAStream()>>>(p);
} else if (sort) decode_kernel<1, 1, 0, 2, 0, NKP><<<grid, NT, smem_sort, at::cuda::getCurrentCUDAStream()>>>(p);
else if (p.page_shift == 0) decode_kernel<1, 0, 0, 2, 0, NKP><<<grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
else decode_kernel<0, 0, 0, 2, 0, NKP><<<grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
}
template <int NKP> static void runz_t(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t split, int64_t num_splits, int64_t window,
double qk_scale, int64_t hq, std::vector<double> inv_freq, int64_t rope, int64_t nsu, int64_t dslots, int64_t nz, int64_t zrows, int64_t vb_, int* cnt_) {
constexpr int SORT_MAX = 112 * 1024;
static bool attr = false;
if (!attr) {
cudaFuncSetAttribute(decode_kernel<0, 0, 0, 2, 0, NKP>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(decode_kernel<1, 0, 0, 2, 0, NKP>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(decode_kernel<1, 1, 0, 2, 0, NKP>, cudaFuncAttributeMaxDynamicSharedMemorySize, SORT_MAX);
cudaFuncSetAttribute(decode_kernel<1, 1, 21, 2, 0, NKP>, cudaFuncAttributeMaxDynamicSharedMemorySize, SORT_MAX);
cudaFuncSetAttribute(decode_kernel<1, 1, 24, 2, 0, NKP>, cudaFuncAttributeMaxDynamicSharedMemorySize, SORT_MAX);
cudaFuncSetAttribute(decode_kernel<1, 1, 32, 2, 0, NKP>, cudaFuncAttributeMaxDynamicSharedMemorySize, SORT_MAX);
cudaFuncSetAttribute(decode_kernel<1, 1, 42, 2, 0, NKP>, cudaFuncAttributeMaxDynamicSharedMemorySize, SORT_MAX);
cudaFuncSetAttribute(decode_kernel<0, 0, 0, 4, 0, NKP>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(decode_kernel<1, 0, 0, 4, 0, NKP>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(decode_kernel<1, 1, 0, 4, 0, NKP>, cudaFuncAttributeMaxDynamicSharedMemorySize, SORT_MAX);
cudaFuncSetAttribute(decode_kernel<0, 0, 0, 4, 1, NKP>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(decode_kernel<1, 0, 0, 4, 1, NKP>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(decode_kernel<1, 1, 0, 4, 1, NKP>, cudaFuncAttributeMaxDynamicSharedMemorySize, SORT_MAX);
attr = true;
}
Params p;
p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.qkv_stride = qkv.stride(0);
p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
p.pt = pt.data_ptr<int>();
p.pt_stride = pt.stride(0);
p.seq_lens = seq_lens.data_ptr<int>();
p.cache_loc = cache_loc.data_ptr<int64_t>();
p.k_scale = k_scale.data_ptr<float>();
p.v_scale = v_scale.data_ptr<float>();
TORCH_CHECK(o_part.scalar_type() == at::kFloat, "decode_full (batch > 2): FP32 partials");
p.o_part = o_part.data_ptr<float>();
p.lse_part = lse_part.data_ptr<float>();
for (int i = 0; i < 32; ++i) p.inv_freq[i] = i < (int)inv_freq.size() ? (float)inv_freq[i] : 0.f;
p.page_shift = 31 - __builtin_clz((unsigned)page);
p.ptw = (int)(pt.size(1) << p.page_shift);
TORCH_CHECK(window == 0, "decode_full: full layers only");
p.split = (int)split; p.num_splits = (int)num_splits; p.window = (int)window;
p.rope = (int)rope; p.hq = (int)hq; p.qk_scale = (float)qk_scale;
p.nsu = (int)nsu; p.dslots = (int)dslots;
p.zrows = zrows;
p.cnt = cnt_;
TORCH_CHECK(nz >= 1 && nz <= 16 && vb_ >= 128 * nz, "decode_fullz: 1..16 chunks of 128");
dim3 grid((unsigned)num_splits, 128u, (unsigned)nz);
const int64_t rows = kc.numel() / ROWB;
p.sort_sh = 16;
p.nbuck = (int)((rows + (1 << 16) - 1) >> 16);
const int wsplit = p.split / NW;
const int smem_sort0 = SMEM + NW * wsplit * 4;
const int smem_pre = smem_sort0 + NW * (wsplit + p.nbuck) * 4;
const int per_sm0 = 233472 / (smem_sort0 + 1024), per_smp = 233472 / (smem_pre + 1024);
p.pre0 = smem_pre <= SORT_MAX && per_smp >= (per_sm0 < 2 ? per_sm0 : 2) ? 1 : 0;
const int smem_sort = p.pre0 ? smem_pre : smem_sort0;
const bool sort = p.page_shift == 0 && wsplit + p.nbuck <= WARP_SMEM / 4 && smem_sort <= SORT_MAX && p.ptw >= 1
;
const int nk = (wsplit + 31) / 32;
const int ne = nk < 16 ? 0 : nk <= 21 ? 21 : nk <= 24 ? 24 : nk <= 32 ? 32 : nk <= 42 ? 42 : 0;
const int smem_treg = SMEM + NW * wsplit * 4 + NW * p.nbuck * 4;
const bool treg = sort && (ne == 21 || ne == 24 || ne == 32 || ne == 42) && smem_treg <= SORT_MAX;
{
if (sort) decode_kernel<1, 1, 0, 4, 1, NKP><<<grid, NT, smem_sort, at::cuda::getCurrentCUDAStream()>>>(p);
else if (p.page_shift == 0) decode_kernel<1, 0, 0, 4, 1, NKP><<<grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
else decode_kernel<0, 0, 0, 4, 1, NKP><<<grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
return;
}
}
void run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t split, int64_t num_splits, int64_t window,
double qk_scale, int64_t hq, std::vector<double> inv_freq, int64_t rope, int64_t nsu, int64_t dslots, torch::Tensor cnt) {
run_t<1>(qkv, kc, vc, pt, seq_lens, cache_loc, k_scale, v_scale, o_part, lse_part, page, split, num_splits, window, qk_scale, hq, inv_freq, rope, nsu, dslots, seq_lens.size(0), cnt.data_ptr<int>());
}
void runz(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t split, int64_t num_splits, int64_t window,
double qk_scale, int64_t hq, std::vector<double> inv_freq, int64_t rope, int64_t nsu, int64_t dslots, int64_t nz, int64_t zrows, torch::Tensor cnt) {
runz_t<1>(qkv, kc, vc, pt, seq_lens, cache_loc, k_scale, v_scale, o_part, lse_part, page, split, num_splits, window, qk_scale, hq, inv_freq, rope, nsu, dslots, nz, zrows, seq_lens.size(0), cnt.data_ptr<int>());
}
}
namespace s2 {
namespace {
constexpr int D = 64, HKV = 2, G = 8, ROWB = HKV * D;
constexpr int NW = 8, NT = NW * 32;
constexpr int MB = 16;
constexpr int STAGES = 2;
constexpr int KV_MB = MB * ROWB;
constexpr int WARP_SMEM = 2 * STAGES * KV_MB;
constexpr int NEW_SMEM = 2 * KV_MB;
constexpr int RS = D + 4;
constexpr int RED_W = 16 * RS + 32;
static_assert(RED_W * 4 <= WARP_SMEM, "a warp's partial lives in its own K/V ring");
constexpr int RED_SMEM = 0;
constexpr int SMEM = (NW * WARP_SMEM + NEW_SMEM) > RED_SMEM ? (NW * WARP_SMEM + NEW_SMEM) : RED_SMEM;
constexpr float THR = 8.f;
struct Params {
const __nv_bfloat16* qkv; int64_t qkv_stride;
uint8_t* kc; uint8_t* vc;
const int* pt; int64_t pt_stride;
const int* seq_lens; const int64_t* cache_loc;
const float* k_scale; const float* v_scale;
float* o_part; float* lse_part;
int page_shift, split, num_splits, window, rope, hq, ptw;
float qk_scale;
float inv_freq[32];
};
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int swz(int r, int byte) { return r * ROWB + ((((byte >> 4) ^ (r & 7)) << 4) | (byte & 15)); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
int n = valid ? 16 : 0;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ uint32_t movm_t(uint32_t x) {
uint32_t r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(x)); return r;
}
__device__ __forceinline__ uint32_t prmt(uint32_t x, uint32_t sel) {
uint32_t r; asm("prmt.b32 %0, %1, 0, %2;\n" : "=r"(r) : "r"(x), "r"(sel)); return r;
}
__device__ __forceinline__ void e4m3x4_to_h2x2(uint32_t x, uint32_t& lo, uint32_t& hi) {
asm("{ .reg .b16 a, b; mov.b32 {a, b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b; }\n"
: "=r"(lo), "=r"(hi) : "r"(x));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint32_t f32x2_to_e4m3x2(float lo, float hi) {
uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ void rope_cs(int pos, float inv, float& c, float& s) {
const float ang = (float)pos * inv;
const float tq = fmaf(ang, 0.636619772f, 12582912.f);
const float qf = tq - 12582912.f;
float x = fmaf(qf, -1.57079601e+00f, ang);
x = fmaf(qf, -3.13916473e-07f, x);
x = fmaf(qf, -5.39030253e-15f, x);
const int qi = __float_as_int(tq) & 3;
const float x2 = x * x;
const float sp = x * fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, -2.5052108e-8f, 2.7557319e-6f), -1.9841270e-4f), 8.3333333e-3f), -1.6666667e-1f), 1.f);
const float cp = fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, 2.0876757e-9f, -2.7557319e-7f), 2.4801587e-5f), -1.3888889e-3f), 4.1666667e-2f), -0.5f), 1.f);
const float s0 = (qi & 1) ? cp : sp, c0 = (qi & 1) ? sp : cp;
s = (qi & 2) ? -s0 : s0;
c = ((qi + 1) & 2) ? -c0 : c0;
}
struct State {
float o[HKV][4][4];
float m[HKV][2];
float l[HKV][2];
};
__device__ __forceinline__ void block(uint32_t kst, uint32_t vst, const uint32_t (&qb)[HKV][2][2][2], int lane,
int nvalid, float escale, State& st) {
const int gid = lane >> 2, tig = lane & 3;
const int mi = lane >> 3, rr = lane & 7, lrow = rr + 8 * (mi & 1);
float s[HKV][4];
#pragma unroll
for (int h = 0; h < HKV; ++h) {
s[h][0] = s[h][1] = s[h][2] = s[h][3] = 0.f;
#pragma unroll
for (int ks = 0; ks < 2; ++ks) {
uint32_t a[4];
ldsm_x4(a, kst + swz(lrow, h * D + ks * 32 + 16 * (mi >> 1)));
uint32_t al[4], ah[4];
#pragma unroll
for (int q = 0; q < 4; ++q) e4m3x4_to_h2x2(a[q], al[q], ah[q]);
mma_f16(s[h], al, qb[h][ks][0][0], qb[h][ks][0][1]);
mma_f16(s[h], ah, qb[h][ks][1][0], qb[h][ks][1][1]);
}
}
const bool v0 = gid < nvalid, v1 = gid + 8 < nvalid;
bool over = false;
#pragma unroll
for (int h = 0; h < HKV; ++h)
#pragma unroll
for (int e = 0; e < 4; ++e) {
const bool ok = (e < 2) ? v0 : v1;
s[h][e] = ok ? s[h][e] * escale : -INFINITY;
over |= s[h][e] > st.m[h][e & 1] + THR;
}
if (__any_sync(0xffffffff, over)) {
#pragma unroll
for (int h = 0; h < HKV; ++h)
#pragma unroll
for (int c = 0; c < 2; ++c) {
float bm = fmaxf(s[h][c], s[h][c + 2]);
bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 4));
bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 8));
bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 16));
if (bm > st.m[h][c] + THR) {
const float alpha = ex2(st.m[h][c] - bm);
st.m[h][c] = bm;
st.l[h][c] *= alpha;
#pragma unroll
for (int mt = 0; mt < 4; ++mt) { st.o[h][mt][c] *= alpha; st.o[h][mt][c + 2] *= alpha; }
}
}
}
#pragma unroll
for (int h = 0; h < HKV; ++h) {
const float m0 = st.m[h][0] == -INFINITY ? 0.f : st.m[h][0];
const float m1 = st.m[h][1] == -INFINITY ? 0.f : st.m[h][1];
const float p0 = ex2(s[h][0] - m0), p1 = ex2(s[h][1] - m1), p2 = ex2(s[h][2] - m0), p3 = ex2(s[h][3] - m1);
st.l[h][0] += p0 + p2;
st.l[h][1] += p1 + p3;
const uint32_t b0 = movm_t(pack_h2(p0, p1)), b1 = movm_t(pack_h2(p2, p3));
#pragma unroll
for (int mp = 0; mp < 2; ++mp) {
uint32_t r[4];
ldsm_x4_t(r, vst + swz(lrow, h * D + (2 * mp + (mi >> 1)) * 16));
#pragma unroll
for (int j = 0; j < 2; ++j) {
uint32_t a[4];
e4m3x4_to_h2x2(prmt(r[2 * j], 0x3120), a[0], a[1]);
e4m3x4_to_h2x2(prmt(r[2 * j + 1], 0x3120), a[2], a[3]);
mma_f16(st.o[h][2 * mp + j], a, b0, b1);
}
}
}
}
__device__ __forceinline__ const uint8_t* row_at(const uint8_t* base, uint32_t r, uint32_t rowb) {
uint64_t a;
asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(a) : "r"(r), "r"(rowb), "l"(reinterpret_cast<uint64_t>(base)));
return reinterpret_cast<const uint8_t*>(a);
}
template <int P1>
__global__ void __launch_bounds__(NT, 2) decode_kernel(Params p) {
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
extern __shared__ __align__(128) uint8_t smem[];
const int s = blockIdx.x, b = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
const int gid = lane >> 2, tig = lane & 3;
const int seq = p.seq_lens[b];
int start = s > 0 ? (s - 1) * p.split : 0;
int end = s > 0 ? min(start + p.split, seq) : 0;
int wsplit = p.split / NW;
int wstart = start + w * wsplit;
int wend = min(wstart + wsplit, end);
int nmb = wend > wstart ? (wend - wstart + MB - 1) / MB : 0;
const uint32_t wsm = smem_u32(smem) + w * WARP_SMEM;
const uint32_t kst = wsm, vst = wsm + STAGES * KV_MB;
const int* ptb = p.pt + (int64_t)b * p.pt_stride;
const int pc = lane & 7, pk = lane >> 3;
const int pmask = (1 << p.page_shift) - 1;
int plim = min(p.ptw, wstart + wsplit);
const uint8_t* kb0 = p.kc + pc * 16;
const uint8_t* vb0 = p.vc + pc * 16;
const uint32_t rowb = ROWB;
auto load_raw = [&](int j, int (&e)[4]) {
#pragma unroll
for (int i = 0; i < 4; ++i) {
int key = wstart + j * MB + pk + 4 * i;
if (P1) e[i] = key < plim ? __ldg(ptb + key) : -1;
else e[i] = key < plim ? __ldg(ptb + (key >> p.page_shift)) : -1;
}
};
auto issue = [&](int j, const int (&e)[4]) {
const int st = j % STAGES;
#pragma unroll
for (int i = 0; i < 4; ++i) {
int key = wstart + j * MB + pk + 4 * i, kr = pk + 4 * i;
const bool ok = e[i] >= 0 && key < wend;
uint32_t off = st * KV_MB + swz(kr, pc * 16);
if (P1) {
const uint32_t r = ok ? (uint32_t)e[i] : 0u;
cp_async16(kst + off, row_at(kb0, r, rowb), ok);
cp_async16(vst + off, row_at(vb0, r, rowb), ok);
} else {
int64_t row = ok ? ((int64_t)e[i] << p.page_shift) + (key & pmask) : 0;
cp_async16(kst + off, p.kc + row * ROWB + pc * 16, ok);
cp_async16(vst + off, p.vc + row * ROWB + pc * 16, ok);
}
}
};
int e0[STAGES - 1][4];
int ea[4] = {-1, -1, -1, -1}, eb[4] = {-1, -1, -1, -1};
#pragma unroll
for (int j = 0; j < STAGES - 1; ++j) load_raw(j, e0[j]);
load_raw(STAGES - 1, ea);
load_raw(STAGES, eb);
int sqw = seq;
asm volatile("" : "+r"(sqw));
if (s > 0 && 4 * sqw < 3 * ((int)gridDim.x - 1) * p.split) {
const int nsl = (int)gridDim.x - 1;
const int sp2 = max(128, ((seq + nsl - 1) / nsl + 127) / 128 * 128);
start = (s - 1) * sp2; end = min(start + sp2, seq);
wsplit = sp2 / NW; wstart = start + w * wsplit; wend = min(wstart + wsplit, end);
nmb = wend > wstart ? (wend - wstart + MB - 1) / MB : 0;
plim = min(p.ptw, wstart + wsplit);
for (int j = 0; j < STAGES - 1; ++j) load_raw(j, e0[j]);
load_raw(STAGES - 1, ea);
load_raw(STAGES, eb);
}
if (s > 0 && start >= seq) return;
#pragma unroll
for (int j = 0; j < STAGES - 1; ++j) {
if (j < nmb) issue(j, e0[j]);
cp_commit();
}
const float k_scale = *p.k_scale;
const float escale = p.qk_scale * k_scale;
uint32_t qb[HKV][2][2][2];
{
float x[HKV][16];
#pragma unroll
for (int h = 0; h < HKV; ++h) {
const __nv_bfloat16* row = p.qkv + (int64_t)b * p.qkv_stride + (h * G + gid) * D;
#pragma unroll
for (int k = 0; k < 4; ++k) {
uint2 v = *reinterpret_cast<const uint2*>(row + 16 * k + tig * 4);
float2 f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.x));
float2 f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.y));
x[h][4 * k] = f0.x; x[h][4 * k + 1] = f0.y; x[h][4 * k + 2] = f1.x; x[h][4 * k + 3] = f1.y;
}
}
#pragma unroll
for (int h = 0; h < HKV; ++h) {
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 16; ++i) ss += x[h][i] * x[h][i];
ss += __shfl_xor_sync(0xffffffff, ss, 1);
ss += __shfl_xor_sync(0xffffffff, ss, 2);
const float r = rsqrtf(ss / D + 1e-5f);
#pragma unroll
for (int i = 0; i < 16; ++i) x[h][i] *= r;
}
if (false) {
#pragma unroll
for (int k = 0; k < 4; ++k)
#pragma unroll
for (int pr = 0; pr < 2; ++pr) {
float c, sn;
rope_cs(seq, p.inv_freq[k * 8 + tig * 2 + pr], c, sn);
#pragma unroll
for (int h = 0; h < HKV; ++h) {
float e0 = x[h][4 * k + 2 * pr], e1 = x[h][4 * k + 2 * pr + 1];
x[h][4 * k + 2 * pr] = e0 * c - e1 * sn;
x[h][4 * k + 2 * pr + 1] = e0 * sn + e1 * c;
}
}
}
#pragma unroll
for (int h = 0; h < HKV; ++h)
#pragma unroll
for (int k = 0; k < 4; ++k) {
const float* y = &x[h][4 * k];
qb[h][k >> 1][0][k & 1] = pack_h2(y[0], y[1]);
qb[h][k >> 1][1][k & 1] = pack_h2(y[2], y[3]);
}
}
State st;
#pragma unroll
for (int h = 0; h < HKV; ++h) {
st.m[h][0] = st.m[h][1] = -INFINITY;
st.l[h][0] = st.l[h][1] = 0.f;
#pragma unroll
for (int mt = 0; mt < 4; ++mt) st.o[h][mt][0] = st.o[h][mt][1] = st.o[h][mt][2] = st.o[h][mt][3] = 0.f;
}
if (s == 0 && w == 0) {
uint8_t* nk = smem + NW * WARP_SMEM;
uint8_t* nv = nk + KV_MB;
const __nv_bfloat16* krow = p.qkv + (int64_t)b * p.qkv_stride + p.hq * D;
float kx[4], vx[4];
{
uint2 kv2 = *reinterpret_cast<const uint2*>(krow + 4 * lane);
uint2 vv2 = *reinterpret_cast<const uint2*>(krow + HKV * D + 4 * lane);
float2 a0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&kv2.x));
float2 a1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&kv2.y));
float2 b0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&vv2.x));
float2 b1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&vv2.y));
kx[0] = a0.x; kx[1] = a0.y; kx[2] = a1.x; kx[3] = a1.y;
vx[0] = b0.x; vx[1] = b0.y; vx[2] = b1.x; vx[3] = b1.y;
}
float ss = kx[0] * kx[0] + kx[1] * kx[1] + kx[2] * kx[2] + kx[3] * kx[3];
#pragma unroll
for (int off = 1; off < 16; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
const float kr = rsqrtf(ss / D + 1e-5f) / k_scale;
if (false) {
const int d0 = (4 * lane) & (D - 1);
#pragma unroll
for (int pr = 0; pr < 2; ++pr) {
float c, sn;
rope_cs(seq, p.inv_freq[d0 / 2 + pr], c, sn);
float e0 = kx[2 * pr], e1 = kx[2 * pr + 1];
kx[2 * pr] = e0 * c - e1 * sn;
kx[2 * pr + 1] = e0 * sn + e1 * c;
}
}
const uint32_t k8 = f32x2_to_e4m3x2(kx[0] * kr, kx[1] * kr) | (f32x2_to_e4m3x2(kx[2] * kr, kx[3] * kr) << 16);
const float vi = 1.f / *p.v_scale;
const uint32_t v8 = f32x2_to_e4m3x2(vx[0] * vi, vx[1] * vi) | (f32x2_to_e4m3x2(vx[2] * vi, vx[3] * vi) << 16);
const int64_t crow = p.cache_loc[b];
*reinterpret_cast<uint32_t*>(p.kc + crow * ROWB + 4 * lane) = k8;
*reinterpret_cast<uint32_t*>(p.vc + crow * ROWB + 4 * lane) = v8;
for (int z = lane; z < MB * 8; z += 32) {
const int zr = z >> 3, zc = z & 7;
*reinterpret_cast<uint4*>(nk + swz(zr, zc * 16)) = make_uint4(0, 0, 0, 0);
*reinterpret_cast<uint4*>(nv + swz(zr, zc * 16)) = make_uint4(0, 0, 0, 0);
}
__syncwarp();
*reinterpret_cast<uint32_t*>(nk + swz(0, 4 * lane)) = k8;
*reinterpret_cast<uint32_t*>(nv + swz(0, 4 * lane)) = v8;
__syncwarp();
block(smem_u32(nk), smem_u32(nv), qb, lane, 1, escale, st);
}
auto step = [&](int j, int (&e)[4]) {
cp_wait<STAGES - 2>();
__syncwarp();
const int nxt = j + STAGES - 1;
if (nxt < nmb) issue(nxt, e);
cp_commit();
if (nxt + 2 < nmb) load_raw(nxt + 2, e);
const int stg = j % STAGES;
block(kst + stg * KV_MB, vst + stg * KV_MB, qb, lane, min(MB, wend - (wstart + j * MB)), escale, st);
};
for (int j = 0; j < nmb; j += 2) {
step(j, ea);
if (j + 1 < nmb) step(j + 1, eb);
}
cp_wait<0>();
__syncwarp();
float* red_w = reinterpret_cast<float*>(smem + w * WARP_SMEM);
#pragma unroll
for (int h = 0; h < HKV; ++h)
#pragma unroll
for (int c = 0; c < 2; ++c) {
float lt = st.l[h][c];
lt += __shfl_xor_sync(0xffffffff, lt, 4);
lt += __shfl_xor_sync(0xffffffff, lt, 8);
lt += __shfl_xor_sync(0xffffffff, lt, 16);
const int row = h * G + 2 * tig + c;
if (gid == 0) { red_w[16 * RS + row] = st.m[h][c]; red_w[16 * RS + 16 + row] = lt; }
#pragma unroll
for (int mt = 0; mt < 4; ++mt)
*reinterpret_cast<float2*>(red_w + row * RS + 16 * mt + 2 * gid) = make_float2(st.o[h][mt][c], st.o[h][mt][c + 2]);
}
__syncthreads();
for (int q = tid; q < 16 * (D / 4); q += NT) {
const int row = q / (D / 4), c4 = (q % (D / 4)) * 4;
float mmax = -INFINITY;
#pragma unroll
for (int ww = 0; ww < NW; ++ww) mmax = fmaxf(mmax, reinterpret_cast<const float*>(smem + ww * WARP_SMEM)[16 * RS + row]);
const float msafe = mmax == -INFINITY ? 0.f : mmax;
float lsum = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int ww = 0; ww < NW; ++ww) {
const float* rw = reinterpret_cast<const float*>(smem + ww * WARP_SMEM);
const float sc = ex2(rw[16 * RS + row] - msafe);
lsum += rw[16 * RS + 16 + row] * sc;
const float4 v = *reinterpret_cast<const float4*>(rw + row * RS + c4);
acc[0] += v.x * sc; acc[1] += v.y * sc; acc[2] += v.z * sc; acc[3] += v.w * sc;
}
const float inv = lsum > 0.f ? 1.f / lsum : 0.f;
const int64_t prow = ((int64_t)b * p.num_splits + s) * 16 + row;
{
uint64_t evl;
asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(evl));
asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(p.o_part + prow * D + c4),
"f"(acc[0] * inv), "f"(acc[1] * inv), "f"(acc[2] * inv), "f"(acc[3] * inv), "l"(evl) : "memory");
if (c4 == 0) {
const float lv = lsum > 0.f ? mmax + log2f(lsum) : -INFINITY;
asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" :: "l"(p.lse_part + prow), "f"(lv), "l"(evl) : "memory");
}
}
}
}
}
void run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t split, int64_t num_splits, int64_t window,
double qk_scale, int64_t hq, std::vector<double> inv_freq, int64_t rope) {
static bool attr = false;
if (!attr) {
cudaFuncSetAttribute(decode_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(decode_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
attr = true;
}
Params p;
p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.qkv_stride = qkv.stride(0);
p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
p.pt = pt.data_ptr<int>();
p.pt_stride = pt.stride(0);
p.seq_lens = seq_lens.data_ptr<int>();
p.cache_loc = cache_loc.data_ptr<int64_t>();
p.k_scale = k_scale.data_ptr<float>();
p.v_scale = v_scale.data_ptr<float>();
TORCH_CHECK(o_part.scalar_type() == at::kFloat, "decode_full (batch <= 2): FP32 partials");
p.o_part = o_part.data_ptr<float>();
p.lse_part = lse_part.data_ptr<float>();
for (int i = 0; i < 32; ++i) p.inv_freq[i] = i < (int)inv_freq.size() ? (float)inv_freq[i] : 0.f;
p.page_shift = 31 - __builtin_clz((unsigned)page);
p.ptw = (int)(pt.size(1) << p.page_shift);
TORCH_CHECK(window == 0, "decode_full: full layers only");
p.split = (int)split; p.num_splits = (int)num_splits + 1; p.window = (int)window;
p.rope = (int)rope; p.hq = (int)hq; p.qk_scale = (float)qk_scale;
dim3 grid((unsigned)num_splits + 1, (unsigned)seq_lens.size(0));
if (p.page_shift == 0) decode_kernel<1><<<grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
else decode_kernel<0><<<grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
}
}
namespace s2x {
namespace {
constexpr int D = 64, HKV = 2, G = 8, ROWB = HKV * D;
constexpr int NW = 8, NT = NW * 32;
constexpr int MB = 16;
constexpr int STAGES = 3;
constexpr int KV_MB = MB * ROWB;
constexpr int WARP_SMEM = 2 * STAGES * KV_MB;
constexpr int NEW_SMEM = 2 * KV_MB;
constexpr int RS = D + 4;
constexpr int RED_W = 16 * RS + 32;
static_assert(RED_W * 4 <= WARP_SMEM, "a warp's partial lives in its own K/V ring");
constexpr int RED_SMEM = 0;
constexpr int SMEM0 = (NW * WARP_SMEM + NEW_SMEM) > RED_SMEM ? (NW * WARP_SMEM + NEW_SMEM) : RED_SMEM;
constexpr int OFF_Q = SMEM0, SMEM = SMEM0 + 2 * HKV * G * D + 16 + 32;
constexpr int OFF_KS = OFF_Q + 2 * HKV * G * D + 16;
constexpr float THR = 15.0f;
struct Params {
const __nv_bfloat16* qkv; int64_t qkv_stride;
uint8_t* kc; uint8_t* vc;
const int* pt; int64_t pt_stride;
const int* seq_lens; const float* k_scale;
int split, ptw;
uint32_t rowb;
float qk_scale;
int page_shift, num_splits;
float* o_part; float* lse_part;
int window, rope;
const int64_t* cache_loc; const float* v_scale;
int hq;
float inv_freq[32];
};
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int swz(int r, int byte) { return r * ROWB + ((((byte >> 4) ^ (r & 7)) << 4) | (byte & 15)); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
int n = valid ? 16 : 0;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ uint32_t movm_t(uint32_t x) {
uint32_t r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(x)); return r;
}
__device__ __forceinline__ uint32_t prmt(uint32_t x, uint32_t sel) {
uint32_t r; asm("prmt.b32 %0, %1, 0, %2;\n" : "=r"(r) : "r"(x), "r"(sel)); return r;
}
__device__ __forceinline__ void e4m3x4_to_h2x2(uint32_t x, uint32_t& lo, uint32_t& hi) {
asm("{ .reg .b16 a, b; mov.b32 {a, b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b; }\n"
: "=r"(lo), "=r"(hi) : "r"(x));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint32_t f32x2_to_e4m3x2(float lo, float hi) {
uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ void rope_cs(int pos, float inv, float& c, float& s) {
const float ang = (float)pos * inv;
const float tq = fmaf(ang, 0.636619772f, 12582912.f);
const float qf = tq - 12582912.f;
float x = fmaf(qf, -1.57079601e+00f, ang);
x = fmaf(qf, -3.13916473e-07f, x);
x = fmaf(qf, -5.39030253e-15f, x);
const int qi = __float_as_int(tq) & 3;
const float x2 = x * x;
const float sp = x * fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, -2.5052108e-8f, 2.7557319e-6f), -1.9841270e-4f), 8.3333333e-3f), -1.6666667e-1f), 1.f);
const float cp = fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, 2.0876757e-9f, -2.7557319e-7f), 2.4801587e-5f), -1.3888889e-3f), 4.1666667e-2f), -0.5f), 1.f);
const float s0 = (qi & 1) ? cp : sp, c0 = (qi & 1) ? sp : cp;
s = (qi & 2) ? -s0 : s0;
c = ((qi + 1) & 2) ? -c0 : c0;
}
struct State {
float o[HKV][4][4];
float m[HKV][2];
float l[HKV][2];
};
__device__ __forceinline__ void block(uint32_t kst, uint32_t vst, const uint32_t (&qb)[HKV][2][2][2], int lane,
int nvalid, float escale, State& st) {
const int gid = lane >> 2, tig = lane & 3;
const int mi = lane >> 3, rr = lane & 7, lrow = rr + 8 * (mi & 1);
float s[HKV][4];
#pragma unroll
for (int h = 0; h < HKV; ++h) {
s[h][0] = s[h][1] = s[h][2] = s[h][3] = 0.f;
#pragma unroll
for (int ks = 0; ks < 2; ++ks) {
uint32_t a[4];
ldsm_x4(a, kst + swz(lrow, h * D + ks * 32 + 16 * (mi >> 1)));
uint32_t al[4], ah[4];
#pragma unroll
for (int q = 0; q < 4; ++q) e4m3x4_to_h2x2(a[q], al[q], ah[q]);
mma_f16(s[h], al, qb[h][ks][0][0], qb[h][ks][0][1]);
mma_f16(s[h], ah, qb[h][ks][1][0], qb[h][ks][1][1]);
}
}
const bool v0 = gid < nvalid, v1 = gid + 8 < nvalid;
float p[HKV][4], tm = -INFINITY;
#pragma unroll
for (int h = 0; h < HKV; ++h)
#pragma unroll
for (int e = 0; e < 4; ++e) {
float t = fmaf(s[h][e], escale, -st.m[h][e & 1]);
if (nvalid < MB) t = ((e < 2) ? v0 : v1) ? t : -INFINITY;
tm = fmaxf(tm, t);
p[h][e] = ex2(t);
}
if (__any_sync(0xffffffff, tm > THR)) {
float bm[HKV][2];
#pragma unroll
for (int h = 0; h < HKV; ++h)
#pragma unroll
for (int c = 0; c < 2; ++c) {
float x0 = s[h][c] * escale, x1 = s[h][c + 2] * escale;
if (nvalid < MB) { x0 = v0 ? x0 : -INFINITY; x1 = v1 ? x1 : -INFINITY; }
bm[h][c] = fmaxf(x0, x1);
}
#pragma unroll
for (int off = 4; off < 32; off <<= 1)
#pragma unroll
for (int h = 0; h < HKV; ++h)
#pragma unroll
for (int c = 0; c < 2; ++c) bm[h][c] = fmaxf(bm[h][c], __shfl_xor_sync(0xffffffff, bm[h][c], off));
#pragma unroll
for (int h = 0; h < HKV; ++h)
#pragma unroll
for (int c = 0; c < 2; ++c) {
const bool up = bm[h][c] > st.m[h][c] + THR;
const float mn = up ? bm[h][c] : st.m[h][c];
const float alpha = up ? ex2(st.m[h][c] - mn) : 1.f;
st.m[h][c] = mn;
st.l[h][c] *= alpha;
#pragma unroll
for (int mt = 0; mt < 4; ++mt) { st.o[h][mt][c] *= alpha; st.o[h][mt][c + 2] *= alpha; }
float t0 = fmaf(s[h][c], escale, -mn), t1 = fmaf(s[h][c + 2], escale, -mn);
if (nvalid < MB) { t0 = v0 ? t0 : -INFINITY; t1 = v1 ? t1 : -INFINITY; }
p[h][c] = ex2(t0);
p[h][c + 2] = ex2(t1);
}
}
#pragma unroll
for (int h = 0; h < HKV; ++h) {
const float p0 = p[h][0], p1 = p[h][1], p2 = p[h][2], p3 = p[h][3];
st.l[h][0] += p0 + p2;
st.l[h][1] += p1 + p3;
const uint32_t b0 = movm_t(pack_h2(p0, p1)), b1 = movm_t(pack_h2(p2, p3));
#pragma unroll
for (int mp = 0; mp < 2; ++mp) {
uint32_t r[4];
ldsm_x4_t(r, vst + swz(lrow, h * D + (2 * mp + (mi >> 1)) * 16));
#pragma unroll
for (int j = 0; j < 2; ++j) {
uint32_t a[4];
e4m3x4_to_h2x2(prmt(r[2 * j], 0x3120), a[0], a[1]);
e4m3x4_to_h2x2(prmt(r[2 * j + 1], 0x3120), a[2], a[3]);
mma_f16(st.o[h][2 * mp + j], a, b0, b1);
}
}
}
}
__device__ __forceinline__ const uint8_t* row_at_s(const uint8_t* base, uint32_t r) {
uint64_t a;
asm("{\n .reg .u64 t;\n cvt.u64.u32 t, %1;\n shl.b64 t, t, 7;\n add.u64 %0, t, %2;\n}\n" : "=l"(a) : "r"(r), "l"(reinterpret_cast<uint64_t>(base)));
return reinterpret_cast<const uint8_t*>(a);
}
__device__ __forceinline__ const uint8_t* row_at(const uint8_t* base, uint32_t r, uint32_t rowb) {
uint64_t a;
asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(a) : "r"(r), "r"(rowb), "l"(reinterpret_cast<uint64_t>(base)));
return reinterpret_cast<const uint8_t*>(a);
}
template <int P1, int LONG = 0>
__global__ void __launch_bounds__(NT, 2) decode_kernel(Params p) {
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
extern __shared__ __align__(128) uint8_t smem[];
const int s = blockIdx.x, b = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
const int gid = lane >> 2, tig = lane & 3;
const uint32_t qbar = smem_u32(smem) + OFF_Q + 2 * HKV * G * D;
if (tid == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(qbar) : "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(qbar), "r"((uint32_t)(2 * HKV * G * D)) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
:: "r"(smem_u32(smem) + OFF_Q), "l"(p.qkv + (int64_t)b * p.qkv_stride), "r"((uint32_t)(2 * HKV * G * D)), "r"(qbar) : "memory");
}
const int seq = p.seq_lens[b];
int start = s > 0 ? (s - 1) * p.split : 0;
int end = s > 0 ? min(start + p.split, seq) : 0;
int wsplit = p.split / NW;
int wstart = start + w * wsplit;
int wend = min(wstart + wsplit, end);
int nmb = wend > wstart ? (wend - wstart + MB - 1) / MB : 0;
const uint32_t wsm = smem_u32(smem) + w * WARP_SMEM;
const uint32_t kst = wsm, vst = wsm + STAGES * KV_MB;
const int* ptb = p.pt + (int64_t)b * p.pt_stride;
const int pc = lane & 7, pk = lane >> 3;
const int pmask = (1 << p.page_shift) - 1;
int plim = min(p.ptw, wstart + wsplit);
const uint8_t* kb0 = p.kc + pc * 16;
const uint8_t* vb0 = p.vc + pc * 16;
const uint32_t rowb = p.rowb;
int rp[2] = {-1, -1}, pg0 = 0;
auto preload = [&]() {
if (P1 == 3) {
pg0 = wstart >> p.page_shift;
const int qmax = plim > 0 ? (plim - 1) >> p.page_shift : -1;
#pragma unroll
for (int k2 = 0; k2 < 2; ++k2) {
const int q = pg0 + 32 * k2 + lane;
rp[k2] = q <= qmax ? __ldg(ptb + q) : -1;
}
}
};
auto load_raw = [&](int j, int (&e)[4]) {
if (P1 >= 2) {
const int kb = wstart + j * MB;
int pe;
if (P1 == 3) {
pe = -1;
if (kb < plim) {
const int idx = (kb >> p.page_shift) - pg0;
pe = idx < 64 ? __shfl_sync(0xffffffff, idx < 32 ? rp[0] : rp[1], idx & 31) : __ldg(ptb + (kb >> p.page_shift));
}
} else
pe = kb < plim ? __ldg(ptb + (kb >> p.page_shift)) : -1;
const int base = (pe << p.page_shift) | (kb & ((1 << p.page_shift) - 1));
#pragma unroll
for (int i = 0; i < 4; ++i) e[i] = (pe >= 0 && kb + pk + 4 * i < plim) ? base + pk + 4 * i : -1;
} else if (P1) {
const int key = wstart + j * MB + (lane & 15);
const int v = key < plim ? __ldg(ptb + key) : -1;
#pragma unroll
for (int i = 0; i < 4; ++i) e[i] = __shfl_sync(0xffffffff, v, pk + 4 * i);
} else {
#pragma unroll
for (int i = 0; i < 4; ++i) {
int key = wstart + j * MB + pk + 4 * i;
e[i] = key < plim ? __ldg(ptb + (key >> p.page_shift)) : -1;
}
}
};
auto issue = [&](int j, const int (&e)[4]) {
const int st = j % STAGES;
#pragma unroll
for (int i = 0; i < 4; ++i) {
int key = wstart + j * MB + pk + 4 * i, kr = pk + 4 * i;
const bool ok = e[i] >= 0 && key < wend;
uint32_t off = st * KV_MB + swz(kr, pc * 16);
if (P1) {
const uint32_t r = ok ? (uint32_t)e[i] : 0u;
cp_async16(kst + off, row_at_s(kb0, r), ok);
cp_async16(vst + off, row_at_s(vb0, r), ok);
} else {
int64_t row = ok ? ((int64_t)e[i] << p.page_shift) + (key & pmask) : 0;
cp_async16(kst + off, p.kc + row * ROWB + pc * 16, ok);
cp_async16(vst + off, p.vc + row * ROWB + pc * 16, ok);
}
}
};
const uint32_t sq0 = kst + swz(pk, pc * 16), sq1 = kst + swz(pk + 4, pc * 16);
auto issue_full = [&](int j, const int (&e)[4]) {
const uint32_t so = (j % STAGES) * KV_MB;
#pragma unroll
for (int i = 0; i < 4; ++i) {
const uint32_t d = ((i & 1) ? sq1 : sq0) + so + (i >> 1) * 8 * ROWB;
const uint32_t r = (uint32_t)e[i];
cp_async16(d, row_at_s(kb0, r), true);
cp_async16(d + STAGES * KV_MB, row_at_s(vb0, r), true);
}
};
int e0[STAGES - 1][4];
int ea[4] = {-1, -1, -1, -1}, eb[4] = {-1, -1, -1, -1};
int ec[4], ed[4];
int rr[LONG ? 4 : 3];
if (P1 == 1) {
#pragma unroll
for (int k = 0; k < (LONG ? 4 : 3); ++k) {
const int key = wstart + 32 * k + lane;
rr[k] = key < plim ? __ldg(ptb + key) : -1;
}
#pragma unroll
for (int i = 0; i < 4; ++i) {
e0[0][i] = __shfl_sync(0xffffffff, rr[0], pk + 4 * i);
ea[i] = __shfl_sync(0xffffffff, rr[0], 16 + pk + 4 * i);
eb[i] = __shfl_sync(0xffffffff, rr[1], pk + 4 * i);
ec[i] = __shfl_sync(0xffffffff, rr[1], 16 + pk + 4 * i);
ed[i] = __shfl_sync(0xffffffff, rr[2], pk + 4 * i);
}
} else {
preload();
#pragma unroll
load_raw(0, e0[0]);
load_raw(1, ea);
load_raw(2, eb);
load_raw(3, ec);
load_raw(4, ed);
}
if (lane == 0) asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_u32(smem) + OFF_KS + 4 * w), "l"(p.k_scale) : "memory");
int sqw = seq;
asm volatile("" : "+r"(sqw));
if (s > 0 && 4 * sqw < 3 * ((int)gridDim.x - 1) * p.split) {
const int nsl = (int)gridDim.x - 1;
const int sp2 = max(128, ((seq + nsl - 1) / nsl + 127) / 128 * 128);
start = (s - 1) * sp2; end = min(start + sp2, seq);
wsplit = sp2 / NW; wstart = start + w * wsplit; wend = min(wstart + wsplit, end);
nmb = wend > wstart ? (wend - wstart + MB - 1) / MB : 0;
plim = min(p.ptw, wstart + wsplit);
if (P1 == 1) {
#pragma unroll
for (int k = 0; k < (LONG ? 4 : 3); ++k) {
const int key = wstart + 32 * k + lane;
rr[k] = key < plim ? __ldg(ptb + key) : -1;
}
#pragma unroll
for (int i = 0; i < 4; ++i) {
e0[0][i] = __shfl_sync(0xffffffff, rr[0], pk + 4 * i);
ea[i] = __shfl_sync(0xffffffff, rr[0], 16 + pk + 4 * i);
eb[i] = __shfl_sync(0xffffffff, rr[1], pk + 4 * i);
ec[i] = __shfl_sync(0xffffffff, rr[1], 16 + pk + 4 * i);
ed[i] = __shfl_sync(0xffffffff, rr[2], pk + 4 * i);
}
} else {
preload();
#pragma unroll
load_raw(0, e0[0]);
load_raw(1, ea);
load_raw(2, eb);
load_raw(3, ec);
load_raw(4, ed);
}
}
if (s > 0 && start >= seq) {
__syncthreads();
asm volatile("{\n .reg .pred q;\n W0: mbarrier.try_wait.parity.shared::cta.b64 q, [%0], 0;\n @!q bra W0;\n}\n" :: "r"(qbar) : "memory");
cp_wait<0>();
return;
}
if (0 < nmb) { if (P1 && wstart + 1 * MB <= wend) issue_full(0, e0[0]); else issue(0, e0[0]); }
cp_commit();
float k_scale = 0.f, escale = 0.f;
auto get_scale = [&]() { k_scale = *reinterpret_cast<const float*>(smem + OFF_KS + 4 * w); escale = p.qk_scale * k_scale; };
__syncthreads();
uint32_t qb[HKV][2][2][2];
{
float x[HKV][16];
#pragma unroll
for (int h = 0; h < HKV; ++h) {
if (h == 0) asm volatile("{\n .reg .pred q;\n W1: mbarrier.try_wait.parity.shared::cta.b64 q, [%0], 0;\n @!q bra W1;\n}\n" :: "r"(qbar) : "memory");
const uint8_t* rowq = smem + OFF_Q + ((h * G + gid) * D) * 2;
#pragma unroll
for (int k = 0; k < 4; ++k) {
uint2 v = *reinterpret_cast<const uint2*>(rowq + (16 * k + tig * 4) * 2);
float2 f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.x));
float2 f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.y));
x[h][4 * k] = f0.x; x[h][4 * k + 1] = f0.y; x[h][4 * k + 2] = f1.x; x[h][4 * k + 3] = f1.y;
}
}
#pragma unroll
for (int h = 0; h < HKV; ++h) {
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 16; ++i) ss += x[h][i] * x[h][i];
ss += __shfl_xor_sync(0xffffffff, ss, 1);
ss += __shfl_xor_sync(0xffffffff, ss, 2);
const float r = rsqrtf(ss / D + 1e-5f);
#pragma unroll
for (int i = 0; i < 16; ++i) x[h][i] *= r;
}
if (false) {
#pragma unroll
for (int k = 0; k < 4; ++k)
#pragma unroll
for (int pr = 0; pr < 2; ++pr) {
float c, sn;
rope_cs(seq, p.inv_freq[k * 8 + tig * 2 + pr], c, sn);
#pragma unroll
for (int h = 0; h < HKV; ++h) {
float e0 = x[h][4 * k + 2 * pr], e1 = x[h][4 * k + 2 * pr + 1];
x[h][4 * k + 2 * pr] = e0 * c - e1 * sn;
x[h][4 * k + 2 * pr + 1] = e0 * sn + e1 * c;
}
}
}
#pragma unroll
for (int h = 0; h < HKV; ++h)
#pragma unroll
for (int k = 0; k < 4; ++k) {
const float* y = &x[h][4 * k];
qb[h][k >> 1][0][k & 1] = pack_h2(y[0], y[1]);
qb[h][k >> 1][1][k & 1] = pack_h2(y[2], y[3]);
}
}
if (1 < nmb) { if (P1 && wstart + 2 * MB <= wend) issue_full(1, ea); else issue(1, ea); }
cp_commit();
State st;
#pragma unroll
for (int h = 0; h < HKV; ++h) {
st.m[h][0] = st.m[h][1] = -INFINITY;
st.l[h][0] = st.l[h][1] = 0.f;
#pragma unroll
for (int mt = 0; mt < 4; ++mt) st.o[h][mt][0] = st.o[h][mt][1] = st.o[h][mt][2] = st.o[h][mt][3] = 0.f;
}
if (s == 0 && w == 0) {
cp_wait<0>();
__syncwarp();
get_scale();
uint8_t* nk = smem + NW * WARP_SMEM;
uint8_t* nv = nk + KV_MB;
const __nv_bfloat16* krow = p.qkv + (int64_t)b * p.qkv_stride + p.hq * D;
float kx[4], vx[4];
{
uint2 kv2 = *reinterpret_cast<const uint2*>(krow + 4 * lane);
uint2 vv2 = *reinterpret_cast<const uint2*>(krow + HKV * D + 4 * lane);
float2 a0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&kv2.x));
float2 a1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&kv2.y));
float2 b0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&vv2.x));
float2 b1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&vv2.y));
kx[0] = a0.x; kx[1] = a0.y; kx[2] = a1.x; kx[3] = a1.y;
vx[0] = b0.x; vx[1] = b0.y; vx[2] = b1.x; vx[3] = b1.y;
}
float ss = kx[0] * kx[0] + kx[1] * kx[1] + kx[2] * kx[2] + kx[3] * kx[3];
#pragma unroll
for (int off = 1; off < 16; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
const float kr = rsqrtf(ss / D + 1e-5f) / k_scale;
if (false) {
const int d0 = (4 * lane) & (D - 1);
#pragma unroll
for (int pr = 0; pr < 2; ++pr) {
float c, sn;
rope_cs(seq, p.inv_freq[d0 / 2 + pr], c, sn);
float e0 = kx[2 * pr], e1 = kx[2 * pr + 1];
kx[2 * pr] = e0 * c - e1 * sn;
kx[2 * pr + 1] = e0 * sn + e1 * c;
}
}
const uint32_t k8 = f32x2_to_e4m3x2(kx[0] * kr, kx[1] * kr) | (f32x2_to_e4m3x2(kx[2] * kr, kx[3] * kr) << 16);
const float vi = 1.f / *p.v_scale;
const uint32_t v8 = f32x2_to_e4m3x2(vx[0] * vi, vx[1] * vi) | (f32x2_to_e4m3x2(vx[2] * vi, vx[3] * vi) << 16);
const int64_t crow = p.cache_loc[b];
*reinterpret_cast<uint32_t*>(p.kc + crow * ROWB + 4 * lane) = k8;
*reinterpret_cast<uint32_t*>(p.vc + crow * ROWB + 4 * lane) = v8;
for (int z = lane; z < MB * 8; z += 32) {
const int zr = z >> 3, zc = z & 7;
*reinterpret_cast<uint4*>(nk + swz(zr, zc * 16)) = make_uint4(0, 0, 0, 0);
*reinterpret_cast<uint4*>(nv + swz(zr, zc * 16)) = make_uint4(0, 0, 0, 0);
}
__syncwarp();
*reinterpret_cast<uint32_t*>(nk + swz(0, 4 * lane)) = k8;
*reinterpret_cast<uint32_t*>(nv + swz(0, 4 * lane)) = v8;
__syncwarp();
block(smem_u32(nk), smem_u32(nv), qb, lane, 1, escale, st);
}
auto stepx = [&](int j, const int (&e)[4]) {
cp_wait<1>();
__syncwarp();
if (j == 0) get_scale();
if (j + 2 < nmb) { if (P1 && wstart + (j + 3) * MB <= wend) issue_full(j + 2, e); else issue(j + 2, e); }
cp_commit();
const int stg = j % STAGES;
block(kst + stg * KV_MB, vst + stg * KV_MB, qb, lane, min(MB, wend - (wstart + j * MB)), escale, st);
};
if (0 < nmb) stepx(0, eb);
if (1 < nmb) stepx(1, ec);
if (2 < nmb) stepx(2, ed);
if (!LONG) {
for (int j = 3; j < nmb; ++j) {
int e[4] = {-1, -1, -1, -1};
if (j + 2 < nmb) load_raw(j + 2, e);
stepx(j, e);
}
} else {
int vA = __shfl_sync(0xffffffff, rr[2], 16 + (lane & 15));
int vB = __shfl_sync(0xffffffff, rr[LONG ? 3 : 2], lane & 15);
int vC = __shfl_sync(0xffffffff, rr[LONG ? 3 : 2], 16 + (lane & 15));
for (int j = 3; j < nmb; ++j) {
int e[4];
#pragma unroll
for (int i = 0; i < 4; ++i) e[i] = __shfl_sync(0xffffffff, vA, pk + 4 * i);
vA = vB; vB = vC;
const int key = wstart + (j + 5) * MB + (lane & 15);
vC = key < plim ? __ldg(ptb + key) : -1;
stepx(j, e);
}
}
cp_wait<0>();
__syncwarp();
float* red_w = reinterpret_cast<float*>(smem + w * WARP_SMEM);
#pragma unroll
for (int h = 0; h < HKV; ++h)
#pragma unroll
for (int c = 0; c < 2; ++c) {
float lt = st.l[h][c];
lt += __shfl_xor_sync(0xffffffff, lt, 4);
lt += __shfl_xor_sync(0xffffffff, lt, 8);
lt += __shfl_xor_sync(0xffffffff, lt, 16);
const int row = h * G + 2 * tig + c;
if (gid == 0) { red_w[16 * RS + row] = st.m[h][c]; red_w[16 * RS + 16 + row] = lt; }
#pragma unroll
for (int mt = 0; mt < 4; ++mt)
*reinterpret_cast<float2*>(red_w + row * RS + 16 * mt + 2 * gid) = make_float2(st.o[h][mt][c], st.o[h][mt][c + 2]);
}
__syncthreads();
for (int q = tid; q < 16 * (D / 4); q += NT) {
const int row = q / (D / 4), c4 = (q % (D / 4)) * 4;
float mmax = -INFINITY;
#pragma unroll
for (int ww = 0; ww < NW; ++ww) mmax = fmaxf(mmax, reinterpret_cast<const float*>(smem + ww * WARP_SMEM)[16 * RS + row]);
const float msafe = mmax == -INFINITY ? 0.f : mmax;
float lsum = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int ww = 0; ww < NW; ++ww) {
const float* rw = reinterpret_cast<const float*>(smem + ww * WARP_SMEM);
const float sc = ex2(rw[16 * RS + row] - msafe);
lsum += rw[16 * RS + 16 + row] * sc;
const float4 v = *reinterpret_cast<const float4*>(rw + row * RS + c4);
acc[0] += v.x * sc; acc[1] += v.y * sc; acc[2] += v.z * sc; acc[3] += v.w * sc;
}
const float inv = lsum > 0.f ? 1.f / lsum : 0.f;
const int64_t prow = ((int64_t)b * p.num_splits + s) * 16 + row;
{
uint64_t evl;
asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(evl));
asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(p.o_part + prow * D + c4),
"f"(acc[0] * inv), "f"(acc[1] * inv), "f"(acc[2] * inv), "f"(acc[3] * inv), "l"(evl) : "memory");
if (c4 == 0) {
const float lv = lsum > 0.f ? mmax + log2f(lsum) : -INFINITY;
asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" :: "l"(p.lse_part + prow), "f"(lv), "l"(evl) : "memory");
}
}
}
}
}
void run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t split, int64_t num_splits, int64_t window,
double qk_scale, int64_t hq, std::vector<double> inv_freq, int64_t rope) {
static bool attr = false;
if (!attr) {
cudaFuncSetAttribute(decode_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(decode_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(decode_kernel<1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(decode_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(decode_kernel<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
attr = true;
}
Params p;
p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.qkv_stride = qkv.stride(0);
p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
p.pt = pt.data_ptr<int>();
p.pt_stride = pt.stride(0);
p.seq_lens = seq_lens.data_ptr<int>();
p.cache_loc = cache_loc.data_ptr<int64_t>();
p.k_scale = k_scale.data_ptr<float>();
p.v_scale = v_scale.data_ptr<float>();
TORCH_CHECK(o_part.scalar_type() == at::kFloat, "decode_full (batch <= 2): FP32 partials");
p.o_part = o_part.data_ptr<float>();
p.lse_part = lse_part.data_ptr<float>();
for (int i = 0; i < 32; ++i) p.inv_freq[i] = i < (int)inv_freq.size() ? (float)inv_freq[i] : 0.f;
p.page_shift = 31 - __builtin_clz((unsigned)page);
p.ptw = (int)(pt.size(1) << p.page_shift);
TORCH_CHECK(window == 0, "decode_full: full layers only");
p.split = (int)split; p.num_splits = (int)num_splits + 1; p.window = (int)window;
p.rope = (int)rope; p.hq = (int)hq; p.qk_scale = (float)qk_scale;
p.rowb = ROWB;
dim3 grid((unsigned)num_splits + 1, (unsigned)seq_lens.size(0));
if (p.page_shift == 0 && split > 112 * NW) decode_kernel<1, 1><<<grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
else if (p.page_shift == 0) decode_kernel<1><<<grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
else if (p.page_shift >= 4 && (split & 127) == 0 && split > 112 * NW)
decode_kernel<3><<<grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
else if (p.page_shift >= 4 && (split & 127) == 0)
decode_kernel<2><<<grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
else decode_kernel<0><<<grid, NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
}
}
void decode_fullz(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t split, int64_t num_splits, double qk_scale, int64_t hq,
std::vector<double> inv_freq, int64_t rope, int64_t nsu, int64_t dslots, int64_t nz, int64_t zrows, torch::Tensor cnt) {
s4::runz(qkv, kc, vc, pt, seq_lens, cache_loc, k_scale, v_scale, o_part, lse_part, page, split, num_splits, 0, qk_scale,
hq, inv_freq, rope, nsu, dslots, nz, zrows, cnt);
}
void decode_full(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t split, int64_t num_splits, int64_t window,
double qk_scale, int64_t hq, std::vector<double> inv_freq, int64_t rope, int64_t small, int64_t nsu, int64_t dslots, torch::Tensor cnt) {
if (small && (split <= 112 * s2::NW || page == 1 || (page >= 16 && (split & 127) == 0))) s2x::run(qkv, kc, vc, pt, seq_lens, cache_loc, k_scale, v_scale, o_part, lse_part, page, split, num_splits, window, qk_scale, hq, inv_freq, rope);
else if (small) s2::run(qkv, kc, vc, pt, seq_lens, cache_loc, k_scale, v_scale, o_part, lse_part, page, split, num_splits, window, qk_scale, hq, inv_freq, rope);
else s4::run(qkv, kc, vc, pt, seq_lens, cache_loc, k_scale, v_scale, o_part, lse_part, page, split, num_splits, window, qk_scale, hq, inv_freq, rope, nsu, dslots, cnt);
}
namespace dm {
constexpr int D = 64, HKV = 2, R = 16, RW = 2, NT = RW * 32, NPG = 4, MAXP = 8, CPR = R / RW;
__device__ __forceinline__ float ex2f(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float rcpf(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
#ifndef MT
#define MT(k, bq, dep)
#endif
template <int KL = 2, int ZG = 0, int NKP = 1>
__global__ void __launch_bounds__(NT) merge_kernel(const float* __restrict__ o_part, const float* __restrict__ lse_part,
const int* __restrict__ seq_lens, int split, int num_splits, const __nv_bfloat16* __restrict__ qkv, int64_t qkv_stride,
const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out, int hq, float eps, int nsu, int dslots, int64_t zrows, int* cnt) {
const int bg_ = blockIdx.x / CPR;
const int b = ZG ? (bg_ & 127) : bg_, zb_ = bg_ - b, tid = threadIdx.x, lane = tid & 31;
int* const gc_ = ZG ? cnt + 385 + (bg_ >> 7) * 257 : cnt + 128;
if constexpr (ZG) { o_part += (int64_t)(bg_ >> 7) * zrows * D; lse_part += (int64_t)(bg_ >> 7) * zrows; }
const int r = (blockIdx.x % CPR) * RW + (tid >> 5), e = lane & 7, pg = lane >> 3;
MT(0, b, 0);
const int seq = seq_lens[(zb_ + b) / NKP];
int nvalid = max((seq + split - 1) / split, 1);
int64_t slot0 = (int64_t)b * num_splits;
{
const int B = ZG ? 128 : (int)(gridDim.x / CPR);
const int l0 = lane < B ? seq_lens[(zb_ + lane) / NKP] : 0, l1 = lane + 32 < B ? seq_lens[(zb_ + lane + 32) / NKP] : 0;
if constexpr (KL == 4) {
slot0 = (int64_t)b * nsu;
const int l2 = lane + 64 < B ? seq_lens[(zb_ + lane + 64) / NKP] : 0, l3 = lane + 96 < B ? seq_lens[(zb_ + lane + 96) / NKP] : 0;
const int Lb = sdeal_lb4(l0, l1, l2, l3, B, split, nsu, dslots, lane);
if (Lb) {
const int ll[4] = {l0, l1, l2, l3};
int nn[4], cc[4];
sdeal_runs4(ll, B, Lb, lane, nn, cc);
const int srcl = b & 31, kk = b >> 5;
const int nk = kk == 0 ? nn[0] : kk == 1 ? nn[1] : kk == 2 ? nn[2] : nn[3];
const int ck = kk == 0 ? cc[0] : kk == 1 ? cc[1] : kk == 2 ? cc[2] : cc[3];
const int nb = __shfl_sync(0xffffffff, nk, srcl), cb = __shfl_sync(0xffffffff, ck, srcl);
nvalid = nb; slot0 = cb;
}
} else {
const int Lb = sdeal_lb(l0, l1, B, split, num_splits);
if (Lb) {
int n0, c0, n1, c1;
sdeal_runs(l0, l1, B, Lb, lane, n0, c0, n1, c1);
const int srcl = b & 31;
const int nb = __shfl_sync(0xffffffff, b < 32 ? n0 : n1, srcl), cb = __shfl_sync(0xffffffff, b < 32 ? c0 : c1, srcl);
nvalid = nb; slot0 = cb;
}
}
}
const uint4 graw = *reinterpret_cast<const uint4*>(qkv + (int64_t)((zb_ + b) / NKP) * qkv_stride + (hq + 2 * HKV * NKP) * D + (((zb_ + b) % NKP) * R + r) * D + 8 * e);
float sg[8];
{
const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
#pragma unroll
for (int k = 0; k < 4; ++k) {
const float2 gf = __bfloat1622float2(g2[k]);
sg[2 * k] = 1.f / (1.f + __expf(-gf.x));
sg[2 * k + 1] = 1.f / (1.f + __expf(-gf.y));
}
}
const float vs = *v_scale;
if (tid == 0) {
int c;
while (true) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(c) : "l"((KL == 4 ? gc_ : cnt) + b) : "memory");
if (c >= nvalid) break;
__nanosleep(64);
}
}
__syncthreads();
MT(1, b, 0);
int done_cnt = 0;
if constexpr (KL == 4) { if (tid == 0) done_cnt = atomicAdd(gc_ + 128 + b, 1); } else
if (tid == 0) done_cnt = atomicAdd(cnt + 64 + b, 1);
float l = 0.f, M = -INFINITY;
float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
for (int s0 = 0; s0 < nvalid; s0 += NPG * MAXP) {
float ls[MAXP];
float4 po[MAXP][2];
#pragma unroll
for (int j = 0; j < MAXP; ++j) {
const int sl = s0 + pg + NPG * j;
const int64_t pr = (slot0 + sl) * R + r;
ls[j] = sl < nvalid ? __ldcg(lse_part + pr) : -INFINITY;
if (sl < nvalid) {
po[j][0] = __ldcg(reinterpret_cast<const float4*>(o_part + pr * D + 8 * e));
po[j][1] = __ldcg(reinterpret_cast<const float4*>(o_part + pr * D + 8 * e + 4));
} else {
po[j][0] = po[j][1] = make_float4(0.f, 0.f, 0.f, 0.f);
}
}
uint32_t dep = 0u;
#pragma unroll
for (int j = 0; j < MAXP; ++j) dep |= __float_as_uint(po[j][1].w) ^ __float_as_uint(ls[j]);
dep &= (uint32_t)split >> 30;
float mx = M;
#pragma unroll
for (int j = 0; j < MAXP; ++j) { ls[j] = __uint_as_float(__float_as_uint(ls[j]) | dep); mx = fmaxf(mx, ls[j]); }
MT(4, b, ls[0]);
mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 8));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 16));
if (mx > M && M > -INFINITY) {
const float a = ex2f(M - mx);
l *= a;
#pragma unroll
for (int k = 0; k < 8; ++k) acc[k] *= a;
}
M = fmaxf(M, mx);
const float Ms = M == -INFINITY ? 0.f : M;
#pragma unroll
for (int j = 0; j < MAXP; ++j) {
const bool ok = ls[j] > -INFINITY;
const float wq = ok ? ex2f(ls[j] - Ms) : 0.f;
l += wq;
const float* pf = reinterpret_cast<const float*>(&po[j][0]);
#pragma unroll
for (int k = 0; k < 8; ++k) acc[k] += wq * (ok ? pf[k] : 0.f);
}
}
#pragma unroll
for (int off = 8; off <= 16; off <<= 1) {
l += __shfl_xor_sync(0xffffffff, l, off);
#pragma unroll
for (int k = 0; k < 8; ++k) acc[k] += __shfl_xor_sync(0xffffffff, acc[k], off);
}
MT(2, b, l);
const float inv = l > 0.f ? vs * rcpf(l) : 0.f;
float ss = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) ss += acc[k] * acc[k];
ss += __shfl_xor_sync(0xffffffff, ss, 1);
ss += __shfl_xor_sync(0xffffffff, ss, 2);
ss += __shfl_xor_sync(0xffffffff, ss, 4);
const float sc = inv * rsqrtf(ss * inv * inv * (1.f / D) + eps);
uint4 o4;
uint32_t* ow = reinterpret_cast<uint32_t*>(&o4);
#pragma unroll
for (int k = 0; k < 4; ++k) {
const __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * k] * sc * sg[2 * k], acc[2 * k + 1] * sc * sg[2 * k + 1]);
ow[k] = *reinterpret_cast<const uint32_t*>(&v);
}
if (pg == 0) *reinterpret_cast<uint4*>(out + (int64_t)((zb_ + b) / NKP) * (hq * D) + (((zb_ + b) % NKP) * R + r) * D + 8 * e) = o4;
MT(3, b, 0);
if constexpr (KL == 4) { if (tid == 0 && done_cnt == CPR - 1) { gc_[b] = 0; gc_[128 + b] = 0; } } else
if (tid == 0 && done_cnt == CPR - 1) { cnt[b] = 0; cnt[64 + b] = 0; }
}
}
namespace dmw {
constexpr int D = 64, HKV = 2, R = 16, NW = 4, NT = NW * 32, NPG = 4 * NW, MAXP = 8, CPR = R;
__device__ __forceinline__ float ex2f(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float rcpf(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
#ifndef MT
#define MT(k, bq, dep)
#endif
__global__ void __launch_bounds__(NT) merge_kernel(const float* __restrict__ o_part, const float* __restrict__ lse_part,
const int* __restrict__ seq_lens, int split, int num_splits, const __nv_bfloat16* __restrict__ qkv, int64_t qkv_stride,
const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out, int hq, float eps, int* cnt) {
const int b = blockIdx.x / CPR, tid = threadIdx.x, lane = tid & 31;
const int w = tid >> 5, r = blockIdx.x % CPR, e = lane & 7, pg = 4 * w + (lane >> 3);
MT(0, b, 0);
const int seq = seq_lens[b];
int nvalid = max((seq + split - 1) / split, 1);
int64_t slot0 = (int64_t)b * num_splits;
{
const int B = gridDim.x / CPR;
const int l0 = lane < B ? seq_lens[lane] : 0, l1 = lane + 32 < B ? seq_lens[lane + 32] : 0;
const int Lb = sdeal_lb(l0, l1, B, split, num_splits);
if (Lb) {
int n0, c0, n1, c1;
sdeal_runs(l0, l1, B, Lb, lane, n0, c0, n1, c1);
const int srcl = b & 31;
const int nb = __shfl_sync(0xffffffff, b < 32 ? n0 : n1, srcl), cb = __shfl_sync(0xffffffff, b < 32 ? c0 : c1, srcl);
nvalid = nb; slot0 = cb;
}
}
const uint4 graw = *reinterpret_cast<const uint4*>(qkv + (int64_t)b * qkv_stride + (hq + 2 * HKV) * D + r * D + 8 * e);
float sg[8];
{
const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
#pragma unroll
for (int k = 0; k < 4; ++k) {
const float2 gf = __bfloat1622float2(g2[k]);
sg[2 * k] = 1.f / (1.f + __expf(-gf.x));
sg[2 * k + 1] = 1.f / (1.f + __expf(-gf.y));
}
}
const float vs = *v_scale;
if (tid == 0) {
int c;
while (true) {
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(c) : "l"(cnt + b) : "memory");
if (c >= nvalid) break;
__nanosleep(64);
}
}
__syncthreads();
MT(1, b, 0);
int done_cnt = 0;
if (tid == 0) done_cnt = atomicAdd(cnt + 64 + b, 1);
float l = 0.f, M = -INFINITY;
float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
for (int s0 = 0; s0 < nvalid; s0 += NPG * MAXP) {
float ls[MAXP];
float4 po[MAXP][2];
#pragma unroll
for (int j = 0; j < MAXP; ++j) {
const int sl = s0 + pg + NPG * j;
const int64_t pr = (slot0 + sl) * R + r;
ls[j] = sl < nvalid ? __ldcg(lse_part + pr) : -INFINITY;
if (sl < nvalid) {
po[j][0] = __ldcg(reinterpret_cast<const float4*>(o_part + pr * D + 8 * e));
po[j][1] = __ldcg(reinterpret_cast<const float4*>(o_part + pr * D + 8 * e + 4));
} else {
po[j][0] = po[j][1] = make_float4(0.f, 0.f, 0.f, 0.f);
}
}
uint32_t dep = 0u;
#pragma unroll
for (int j = 0; j < MAXP; ++j) dep |= __float_as_uint(po[j][1].w) ^ __float_as_uint(ls[j]);
dep &= (uint32_t)split >> 30;
float mx = M;
#pragma unroll
for (int j = 0; j < MAXP; ++j) { ls[j] = __uint_as_float(__float_as_uint(ls[j]) | dep); mx = fmaxf(mx, ls[j]); }
MT(4, b, ls[0]);
mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 8));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 16));
if (mx > M && M > -INFINITY) {
const float a = ex2f(M - mx);
l *= a;
#pragma unroll
for (int k = 0; k < 8; ++k) acc[k] *= a;
}
M = fmaxf(M, mx);
const float Ms = M == -INFINITY ? 0.f : M;
#pragma unroll
for (int j = 0; j < MAXP; ++j) {
const bool ok = ls[j] > -INFINITY;
const float wq = ok ? ex2f(ls[j] - Ms) : 0.f;
l += wq;
const float* pf = reinterpret_cast<const float*>(&po[j][0]);
#pragma unroll
for (int k = 0; k < 8; ++k) acc[k] += wq * (ok ? pf[k] : 0.f);
}
}
#pragma unroll
for (int off = 8; off <= 16; off <<= 1) {
l += __shfl_xor_sync(0xffffffff, l, off);
#pragma unroll
for (int k = 0; k < 8; ++k) acc[k] += __shfl_xor_sync(0xffffffff, acc[k], off);
}
__shared__ float s_w[NW][8][10];
if (lane < 8) {
s_w[w][e][0] = M; s_w[w][e][1] = l;
#pragma unroll
for (int k = 0; k < 8; ++k) s_w[w][e][2 + k] = acc[k];
}
__syncthreads();
if (w != 0) {
return;
}
{
float Mr = s_w[0][e][0];
#pragma unroll
for (int q = 1; q < NW; ++q) Mr = fmaxf(Mr, s_w[q][e][0]);
const float Mrs = Mr == -INFINITY ? 0.f : Mr;
l = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) acc[k] = 0.f;
#pragma unroll
for (int q = 0; q < NW; ++q) {
const float mq = s_w[q][e][0];
const float f = mq == -INFINITY ? 0.f : ex2f(mq - Mrs);
l += f * s_w[q][e][1];
#pragma unroll
for (int k = 0; k < 8; ++k) acc[k] += f * s_w[q][e][2 + k];
}
}
MT(2, b, l);
const float inv = l > 0.f ? vs * rcpf(l) : 0.f;
float ss = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) ss += acc[k] * acc[k];
ss += __shfl_xor_sync(0xffffffff, ss, 1);
ss += __shfl_xor_sync(0xffffffff, ss, 2);
ss += __shfl_xor_sync(0xffffffff, ss, 4);
const float sc = inv * rsqrtf(ss * inv * inv * (1.f / D) + eps);
uint4 o4;
uint32_t* ow = reinterpret_cast<uint32_t*>(&o4);
#pragma unroll
for (int k = 0; k < 4; ++k) {
const __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * k] * sc * sg[2 * k], acc[2 * k + 1] * sc * sg[2 * k + 1]);
ow[k] = *reinterpret_cast<const uint32_t*>(&v);
}
if (pg == 0) *reinterpret_cast<uint4*>(out + (int64_t)b * (hq * D) + r * D + 8 * e) = o4;
MT(3, b, 0);
if (tid == 0 && done_cnt == CPR - 1) { cnt[b] = 0; cnt[64 + b] = 0; }
}
}
void decode_merge(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor seq_lens, int64_t split, int64_t num_splits,
torch::Tensor qkv, torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t nsu, int64_t dslots,
torch::Tensor cnt) {
const int B = (int)seq_lens.size(0);
TORCH_CHECK(B <= 128, "decode_merge: batch <= 128");
cudaLaunchConfig_t cfg = {};
const bool wide = B <= 6;
cfg.gridDim = dim3((unsigned)(B * (wide ? dmw::CPR : dm::CPR)), 1, 1);
cfg.blockDim = dim3(wide ? dmw::NT : dm::NT, 1, 1);
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = at; cfg.numAttrs = 1;
if (wide) cudaLaunchKernelEx(&cfg, dmw::merge_kernel, o_part.data_ptr<float>(), lse_part.data_ptr<float>(), seq_lens.data_ptr<int>(),
(int)split, (int)num_splits, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), (int64_t)qkv.stride(0),
v_scale.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)hq, (float)eps, cnt.data_ptr<int>());
else if (B > 64) cudaLaunchKernelEx(&cfg, dm::merge_kernel<4>, o_part.data_ptr<float>(), lse_part.data_ptr<float>(), seq_lens.data_ptr<int>(),
(int)split, (int)num_splits, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), (int64_t)qkv.stride(0),
v_scale.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)hq, (float)eps, (int)nsu, (int)dslots, (int64_t)0, cnt.data_ptr<int>());
else cudaLaunchKernelEx(&cfg, dm::merge_kernel<2>, o_part.data_ptr<float>(), lse_part.data_ptr<float>(), seq_lens.data_ptr<int>(),
(int)split, (int)num_splits, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), (int64_t)qkv.stride(0),
v_scale.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)hq, (float)eps, (int)nsu, (int)dslots, (int64_t)0, cnt.data_ptr<int>());
}
void decode_mergez(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor seq_lens, int64_t split, int64_t num_splits,
torch::Tensor qkv, torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t nsu, int64_t dslots,
int64_t nz, int64_t zrows, torch::Tensor cnt) {
TORCH_CHECK(nz >= 1 && nz <= 16 && seq_lens.size(0) >= 128 * nz, "decode_mergez: 1..16 chunks of 128");
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3((unsigned)(128 * nz * dm::CPR), 1, 1);
cfg.blockDim = dim3(dm::NT, 1, 1);
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = at; cfg.numAttrs = 1;
cudaLaunchKernelEx(&cfg, dm::merge_kernel<4, 1>, o_part.data_ptr<float>(), lse_part.data_ptr<float>(), seq_lens.data_ptr<int>(),
(int)split, (int)num_splits, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), (int64_t)qkv.stride(0),
v_scale.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)hq, (float)eps, (int)nsu, (int)dslots, (int64_t)zrows,
cnt.data_ptr<int>());
}
void decode_full_dp(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t split, int64_t num_splits, double qk_scale, int64_t hq,
int64_t nsu, int64_t dslots, int64_t vb, torch::Tensor cnt) {
TORCH_CHECK(vb == 8 * seq_lens.size(0) && vb >= 8 && vb <= 128, "decode_full_dp: 8 virtual requests a request, <= 128");
s4::run_t<8>(qkv, kc, vc, pt, seq_lens, cache_loc, k_scale, v_scale, o_part, lse_part, page, split, num_splits, 0, qk_scale,
hq, std::vector<double>(), 0, nsu, dslots, vb, cnt.data_ptr<int>());
}
void decode_fullz_dp(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t split, int64_t num_splits, double qk_scale, int64_t hq,
int64_t nsu, int64_t dslots, int64_t nz, int64_t zrows, torch::Tensor cnt) {
TORCH_CHECK(nz >= 1 && nz <= 16 && 8 * seq_lens.size(0) >= 128 * nz, "decode_fullz_dp: 1..16 chunks of 128 virtual");
s4::runz_t<8>(qkv, kc, vc, pt, seq_lens, cache_loc, k_scale, v_scale, o_part, lse_part, page, split, num_splits, 0, qk_scale,
hq, std::vector<double>(), 0, nsu, dslots, nz, zrows, 128 * nz, cnt.data_ptr<int>());
}
template <typename Kern> static void dp_merge_launch(Kern k, int grid, torch::Tensor o_part, torch::Tensor lse_part,
torch::Tensor seq_lens, int64_t split, int64_t num_splits, torch::Tensor qkv, torch::Tensor v_scale, torch::Tensor out,
int64_t hq, double eps, int64_t nsu, int64_t dslots, int64_t zrows, int* cnt) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3((unsigned)grid, 1, 1);
cfg.blockDim = dim3(dm::NT, 1, 1);
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = at; cfg.numAttrs = 1;
cudaLaunchKernelEx(&cfg, k, o_part.data_ptr<float>(), lse_part.data_ptr<float>(), seq_lens.data_ptr<int>(),
(int)split, (int)num_splits, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), (int64_t)qkv.stride(0),
v_scale.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)hq, (float)eps, (int)nsu,
(int)dslots, (int64_t)zrows, cnt);
}
void decode_merge_dp(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor seq_lens, int64_t split, int64_t num_splits,
torch::Tensor qkv, torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t nsu,
int64_t dslots, int64_t vb, torch::Tensor cnt) {
TORCH_CHECK(vb == 8 * seq_lens.size(0) && vb >= 8 && vb <= 128, "decode_merge_dp: 8 virtual requests a request, <= 128");
if (vb > 64) dp_merge_launch(dm::merge_kernel<4, 0, 8>, (int)vb * dm::CPR, o_part, lse_part, seq_lens, split, num_splits, qkv, v_scale, out, hq, eps, nsu, dslots, 0, cnt.data_ptr<int>());
else dp_merge_launch(dm::merge_kernel<2, 0, 8>, (int)vb * dm::CPR, o_part, lse_part, seq_lens, split, num_splits, qkv, v_scale, out, hq, eps, nsu, dslots, 0, cnt.data_ptr<int>());
}
void decode_mergez_dp(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor seq_lens, int64_t split, int64_t num_splits,
torch::Tensor qkv, torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t nsu,
int64_t dslots, int64_t nz, int64_t zrows, torch::Tensor cnt) {
TORCH_CHECK(nz >= 1 && nz <= 16 && 8 * seq_lens.size(0) >= 128 * nz, "decode_mergez_dp: 1..16 chunks of 128 virtual");
dp_merge_launch(dm::merge_kernel<4, 1, 8>, (int)(128 * nz) * dm::CPR, o_part, lse_part, seq_lens, split, num_splits, qkv, v_scale, out, hq, eps, nsu, dslots, zrows, cnt.data_ptr<int>());
}
namespace b1m {
constexpr int D = 64;
__device__ __forceinline__ unsigned rx_f2o(float x) { const unsigned u = __float_as_uint(x); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
__device__ __forceinline__ float rx_o2f(unsigned o) { return __uint_as_float((o & 0x80000000u) ? (o & 0x7fffffffu) : ~o); }
__device__ __forceinline__ float ex2m(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float rcpm(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
template <int NW, int MAXP, int VER>
__global__ void __maxnreg__(64) merge_kernel(const float* __restrict__ o_part, const float* __restrict__ lse_part,
int C, int RW, const int* __restrict__ seq_lens, int split, const __nv_bfloat16* __restrict__ qkv, int64_t qkv_stride,
const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out, int hq, float eps, int npass) {
constexpr bool WO = VER == 0;
constexpr int NWR = WO ? NW - 1 : NW;
constexpr int NPG = 4 * NWR;
const int ri = blockIdx.x, b = blockIdx.y;
const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, dg = lane & 7, pg = 4 * w + (lane >> 3);
int tok, qh;
if (VER) { const int h = ri >> 6, r = ri & 63; tok = r >> 3; qh = h * 8 + (r & 7); }
else { tok = b; qh = ri; }
__shared__ float4 s_g[8][2];
if (tid < 8) {
const __nv_bfloat16* grow = qkv + (int64_t)tok * qkv_stride + (hq + 4) * D + qh * D;
const uint2 g0 = *reinterpret_cast<const uint2*>(grow + 4 * dg), g1 = *reinterpret_cast<const uint2*>(grow + 32 + 4 * dg);
const uint4 graw = make_uint4(g0.x, g0.y, g1.x, g1.y);
float gsig[8];
const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
#pragma unroll
for (int k = 0; k < 4; ++k) {
const float2 g = __bfloat1622float2(g2[k]);
gsig[2 * k] = 1.f / (1.f + __expf(-g.x));
gsig[2 * k + 1] = 1.f / (1.f + __expf(-g.y));
}
s_g[tid][0] = make_float4(gsig[0], gsig[1], gsig[2], gsig[3]);
s_g[tid][1] = make_float4(gsig[4], gsig[5], gsig[6], gsig[7]);
}
const float vs = *v_scale;
int n = C;
if (!VER) {
const int seq = seq_lens[b];
const int sp = 4 * seq < 3 * (C - 1) * split ? max(128, ((seq + C - 2) / (C - 1) + 127) / 128 * 128) : split;
n = min(C, (seq + sp - 1) / sp + 1);
}
const int64_t base = (int64_t)b * C * RW + ri;
__shared__ float s_c[NW][8][9];
__shared__ float s_m[NW];
const float* lse_a[MAXP];
const float4* po_a[MAXP];
#pragma unroll
for (int q = 0; q < MAXP; ++q) {
const int64_t pr = base + (int64_t)min(pg + NPG * q, max(n, 1) - 1) * RW;
lse_a[q] = lse_part + pr;
po_a[q] = reinterpret_cast<const float4*>(o_part + pr * D) + dg;
}
for (int pass = 0; pass < npass; ++pass) {
const bool real = pass == npass - 1;
if (WO ? (real == (w == NWR)) : (!real && w != 0)) continue;
if (real) asm volatile("griddepcontrol.wait;\n" ::: "memory");
const int nn = real ? n : 0;
const int lim = max(nn, 1) - 1;
float4 po[MAXP][2];
float ls[MAXP];
#pragma unroll
for (int q = 0; q < MAXP; ++q) {
if (real && pg + NPG * q < nn) {
ls[q] = __ldcg(lse_a[q]);
po[q][0] = __ldcg(po_a[q]);
po[q][1] = __ldcg(po_a[q] + 8);
} else {
ls[q] = -INFINITY;
po[q][0] = po[q][1] = make_float4(0.f, 0.f, 0.f, 0.f);
}
}
uint32_t dep = 0u;
#pragma unroll
for (int q = 0; q < MAXP; ++q) dep |= __float_as_uint(po[q][1].w) ^ __float_as_uint(ls[q]);
dep &= (uint32_t)npass >> 8;
#pragma unroll
for (int q = 0; q < MAXP; ++q) ls[q] = __uint_as_float(__float_as_uint(ls[q]) | dep);
bool ok[MAXP];
float mw = -INFINITY;
#pragma unroll
for (int q = 0; q < MAXP; ++q) {
ok[q] = pg + NPG * q < nn && ls[q] > -INFINITY;
mw = fmaxf(mw, ok[q] ? ls[q] : -INFINITY);
}
mw = rx_o2f(__reduce_max_sync(0xffffffffu, rx_f2o(mw)));
const float mws = mw == -INFINITY ? 0.f : mw;
float l = 0.f;
float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int q = 0; q < MAXP; ++q) {
const float wq = ok[q] ? ex2m(ls[q] - mws) : 0.f;
l += wq;
const float* pf = reinterpret_cast<const float*>(&po[q][0]);
#pragma unroll
for (int k = 0; k < 8; ++k) acc[k] += wq * (ok[q] ? pf[k] : 0.f);
}
#pragma unroll
for (int off = 8; off <= 16; off <<= 1) {
l += __shfl_xor_sync(0xffffffff, l, off);
#pragma unroll
for (int k = 0; k < 8; ++k) acc[k] += __shfl_xor_sync(0xffffffff, acc[k], off);
}
if (real) {
if (lane < 8) {
s_c[w][dg][0] = l;
#pragma unroll
for (int k = 0; k < 8; ++k) s_c[w][dg][1 + k] = acc[k];
}
if (lane == 0) s_m[w] = mw;
if (WO) asm volatile("bar.sync 1, %0;\n" :: "n"(NWR * 32) : "memory");
else __syncthreads();
}
if (w == 0 || (WO && !real)) {
const float M = rx_o2f(__reduce_max_sync(0xffffffffu, rx_f2o((real && lane < NWR) ? s_m[lane] : -INFINITY)));
const float Ms = M == -INFINITY ? 0.f : M;
const int eg = lane >> 3;
float L = 0.f, a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int j = eg; j < NWR; j += 4) {
const float f = real ? ex2m(s_m[j] - Ms) : 0.f;
L += f * (real ? s_c[j][dg][0] : 0.f);
#pragma unroll
for (int k = 0; k < 8; ++k) a[k] += f * (real ? s_c[j][dg][1 + k] : 0.f);
}
#pragma unroll
for (int off = 8; off <= 16; off <<= 1) {
L += __shfl_xor_sync(0xffffffff, L, off);
#pragma unroll
for (int k = 0; k < 8; ++k) a[k] += __shfl_xor_sync(0xffffffff, a[k], off);
}
const float inv = L > 0.f ? vs * rcpm(L) : 0.f;
float ss = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) ss += a[k] * a[k];
ss += __shfl_xor_sync(0xffffffff, ss, 1);
ss += __shfl_xor_sync(0xffffffff, ss, 2);
ss += __shfl_xor_sync(0xffffffff, ss, 4);
const float osc = inv * rsqrtf(ss * inv * inv * (1.f / D) + eps);
const float4 gq0 = (lane < 8 && (!WO || real)) ? s_g[dg][0] : make_float4(0.f, 0.f, 0.f, 0.f);
const float4 gq1 = (lane < 8 && (!WO || real)) ? s_g[dg][1] : make_float4(0.f, 0.f, 0.f, 0.f);
const float gsig[8] = {gq0.x, gq0.y, gq0.z, gq0.w, gq1.x, gq1.y, gq1.z, gq1.w};
uint4 o4;
uint32_t* ow = reinterpret_cast<uint32_t*>(&o4);
#pragma unroll
for (int k = 0; k < 4; ++k) {
const __nv_bfloat162 v = __floats2bfloat162_rn(a[2 * k] * osc * gsig[2 * k], a[2 * k + 1] * osc * gsig[2 * k + 1]);
ow[k] = *reinterpret_cast<const uint32_t*>(&v);
}
if (lane < 8 && real) {
__nv_bfloat16* orow = out + (int64_t)tok * (hq * D) + qh * D;
*reinterpret_cast<uint2*>(orow + 4 * dg) = make_uint2(o4.x, o4.y);
*reinterpret_cast<uint2*>(orow + 32 + 4 * dg) = make_uint2(o4.z, o4.w);
}
}
}
}
template <int NW, int MAXP, int VER>
void launch(const at::Tensor& o_part, const at::Tensor& lse_part, int C, int RW, const at::Tensor& seq_lens, int split,
const at::Tensor& qkv, const at::Tensor& v_scale, at::Tensor& out, int hq, float eps, int nb) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3((unsigned)RW, (unsigned)nb, 1);
cfg.blockDim = dim3(NW * 32, 1, 1);
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = at; cfg.numAttrs = 1;
cudaLaunchKernelEx(&cfg, merge_kernel<NW, MAXP, VER>, o_part.data_ptr<float>(),
lse_part.data_ptr<float>(), C, RW, seq_lens.data_ptr<int>(), split,
reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), (int64_t)qkv.stride(0), v_scale.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), hq, eps, 2);
}
}
bool merge_b1(torch::Tensor o_part, torch::Tensor lse_part, int64_t C, int64_t RW, torch::Tensor seq_lens, int64_t split,
torch::Tensor qkv, torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t ver) {
const int c = (int)C, rw = (int)RW, sp = (int)split, h = (int)hq, nb = ver ? 1 : (int)seq_lens.size(0);
const float e = (float)eps;
constexpr int NW = 12, P = 4 * NW;
#define B1M_GO(MX_, V_) b1m::launch<NW, MX_, V_>(o_part, lse_part, c, rw, seq_lens, sp, qkv, v_scale, out, h, e, nb)
if (ver) {
if (c <= 2 * P) { B1M_GO(2, 1); return true; }
if (c <= 3 * P) { B1M_GO(3, 1); return true; }
if (c <= 5 * P) { B1M_GO(5, 1); return true; }
} else {
#define B1M_GO13(MX_) b1m::launch<NW + 1, MX_, 0>(o_part, lse_part, c, rw, seq_lens, sp, qkv, v_scale, out, h, e, nb)
if (c <= 2 * P) { B1M_GO13(2); return true; }
if (c <= 3 * P) { B1M_GO13(3); return true; }
if (c <= 5 * P) { B1M_GO13(5); return true; }
#undef B1M_GO13
}
#undef B1M_GO
return false;
}
"""

_DECODE_EXT = []


def _decode_ext():
    if not _DECODE_EXT:
        import hashlib
        import tempfile
        from torch.utils.cpp_extension import load_inline
        tag = hashlib.sha1((_DECODE_CPP + _DECODE_CUDA).encode()).hexdigest()[:12]
        kw = dict(name=f"okc_decode_full_{tag}", cpp_sources=_DECODE_CPP, cuda_sources=_DECODE_CUDA,
                  functions=["decode_full", "decode_merge", "merge_b1", "decode_fullz", "decode_mergez", "decode_full_dp", "decode_merge_dp", "decode_fullz_dp", "decode_mergez_dp"], verbose=False,
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"])
        ext = None
        for extra in ({}, {"build_directory": None}):
            try:
                if "build_directory" in extra:
                    extra = {"build_directory": tempfile.mkdtemp(prefix="okc_decode_")}
                ext = load_inline(**kw, **extra)
                break
            except Exception as e:
                print(f"okc: CUDA decode kernel build failed ({type(e).__name__}: {str(e)[:300]})", flush=True)
        _DECODE_EXT.append(ext)
    return _DECODE_EXT[0]


TUNE_DECODE = dict(waves=1.0, waves_batched=2.0, min_split=256, unit=64, unit_batched=128)


def _decode_full(data, cfg, qkv2, page_table, out, max_keys, qk_scale, nz=1):
    batch, hq, hkv, d = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    if nz > 1:
        batch = 128
    group = hq // hkv
    device = qkv2.device
    t = TUNE_DECODE
    small = batch <= 2 or (batch <= 4 and (batch * max_keys <= 260000
                                           or (cfg["page_size"] == 1 and batch * max_keys <= 400000)))
    waves = (2.0 if batch > 1 and batch * max_keys > 100000 else t["waves"]) if small else t["waves_batched"]
    num_splits, split = plan(batch, max_keys, device, waves, t["unit"] if small else t["unit_batched"], t["min_split"])
    if small and batch >= 2 and waves == 2.0:
        cap = max(1, int(waves * _num_sms(device)) // batch - 1)
        if num_splits > cap:
            split = triton.cdiv(triton.cdiv(max_keys, cap), t["unit"]) * t["unit"]
            num_splits = triton.cdiv(max_keys, split)
    if small and cfg["page_size"] >= 16 and split % 128:
        split += 64
        num_splits = triton.cdiv(max_keys, split)
    if not small:
        cap = max(1, int(waves * _num_sms(device)) // batch)
        if num_splits > cap:
            split = triton.cdiv(triton.cdiv(max_keys, cap), t["unit_batched"]) * t["unit_batched"]
            num_splits = triton.cdiv(max_keys, split)
    if not small and waves > 3.0 and cfg["page_size"] == 1:
        wsplit = split // 4
        nbuck = -(-data["k_cache"].numel() // (128 << 14))
        if wsplit + nbuck <= 2048 and 32768 + 16 * wsplit <= 72 * 1024 and 32768 + 16 * wsplit > 56320:
            num_splits, split = plan(batch, max_keys, device, 3.0, t["unit"], t["min_split"])
    nsu, dslots = num_splits, 0
    if not small and 64 < batch <= 128:
        dslots = 2 * batch * num_splits
    nalloc = max(num_splits, dslots // batch)
    rows = 2 * group
    ns = int(small)
    o_part = torch.empty((nz * batch * (nalloc + ns) * rows, d), dtype=torch.float32, device=device)
    lse_part = torch.empty((nz * batch * (nalloc + ns) * rows,), dtype=torch.float32, device=device)
    cnt = _dcnt(device)
    if nz > 1:
        zrows = batch * (nalloc + ns) * rows
        _DECODE_EXT[0].decode_fullz(qkv2, data["k_cache"], data["v_cache"], page_table, data["seq_lens"], data["cache_loc"],
                                    data["k_scale"], data["v_scale"], o_part, lse_part, cfg["page_size"], split, num_splits,
                                    qk_scale, hq, [0.0] * (d // 2), 0, nsu, dslots, nz, zrows, cnt)
        _DECODE_EXT[0].decode_mergez(o_part, lse_part, data["seq_lens"], split, num_splits, qkv2, data["v_scale"], out, hq,
                                     RMS_EPS, nsu, dslots, nz, zrows, cnt)
        return out
    _DECODE_EXT[0].decode_full(qkv2, data["k_cache"], data["v_cache"], page_table, data["seq_lens"], data["cache_loc"],
                               data["k_scale"], data["v_scale"], o_part, lse_part, cfg["page_size"], split, num_splits,
                               0, qk_scale, hq, [0.0] * (d // 2), 0, int(small), nsu, dslots, cnt)
    if not small and batch <= 128:
        _DECODE_EXT[0].decode_merge(o_part, lse_part, data["seq_lens"], split, num_splits, qkv2, data["v_scale"], out, hq,
                                    RMS_EPS, nsu, dslots, cnt)
        return out
    if ns and _DECODE_EXT[0].merge_b1(o_part, lse_part, num_splits + ns, rows, data["seq_lens"], split, qkv2, data["v_scale"],
                                      out, hq, RMS_EPS, 0):
        return out
    merge_sc = min(128, triton.next_power_of_2(num_splits + ns))
    _merge_rows[(rows, batch)](
        o_part, lse_part, data["seq_lens"], qkv2, data["v_scale"], out, qkv2.stride(0),
        HQ=hq, HKV=hkv, D=d, L=1, G=group, GROUPS=1, PAIR=True, WINDOW=0, SPLIT=split,
        NUM_SPLITS=num_splits + ns, SC=merge_sc, EPS=RMS_EPS, num_warps=4 if merge_sc >= 64 else 2, launch_pdl=True,
        NEWSLICE=ns, WARM=int(batch <= 2))
    return out


_SLIDE_CPP = r"""#include <torch/extension.h>
void slide_decode(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale,
torch::Tensor out, int64_t page, int64_t window, double qk_scale, int64_t hq, int64_t cfg);
void slide_verify(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out, int64_t page,
int64_t window, double qk_scale, int64_t hq);
std::vector<int64_t> slide_verify_wg_clusters();
int64_t slide_sv8s6_b4();
std::vector<int64_t> slide_decode_clusters();
void slide_verify_wg(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out,
int64_t window, double qk_scale, int64_t hq, int64_t csize, int64_t page_shift);
"""
_SLIDE_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace {

constexpr int D = 64, HKV = 2, G = 8;
__device__ const float c_inv_freq[32] = {__INVF__};
constexpr int MB = 16;
constexpr int PART = 64 + 4;
constexpr float THR = 15.0f;                              // (mk_c1soft) lazy max: P <= 2^THR
__device__ unsigned long long g_ts[64][16];
__device__ unsigned long long g_se[4096][3];
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }

struct Params {
  const __nv_bfloat16* qkv; int64_t qkv_stride;
  uint8_t* kc; uint8_t* vc;
  const int* pt; int64_t pt_stride;
  const int* seq_lens; const int64_t* cache_loc;
  const float* k_scale; const float* v_scale; const float* inv_freq;
  __nv_bfloat16* out;
  int page_shift, window, hq;
  float qk_scale;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
  int n = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ uint32_t movm_t(uint32_t x) {
  uint32_t r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(x)); return r;
}
__device__ __forceinline__ uint32_t prmt(uint32_t x, uint32_t sel) {
  uint32_t r; asm("prmt.b32 %0, %1, 0, %2;\n" : "=r"(r) : "r"(x), "r"(sel)); return r;
}
// Two E4M3 bytes each in the low and high halves of x -> two FP16x2.
__device__ __forceinline__ void e4m3x4_to_h2x2(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{ .reg .b16 a, b; mov.b32 {a, b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b; }\n"
      : "=r"(lo), "=r"(hi) : "r"(x));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint32_t f32x2_to_e4m3x2(float lo, float hi) {   // low 16 bits
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float2 e4m3x2_to_f2(uint32_t x) {          // low 16 bits
  uint32_t h; asm("{ .reg .b16 a, b; mov.b32 {a, b}, %1; cvt.rn.f16x2.e4m3x2 %0, a; }\n" : "=r"(h) : "r"(x));
  return __half22float2(*reinterpret_cast<__half2*>(&h));
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
// cos and sin of the reference's FP32 angle pos * inv_freq, reduced mod 2*pi in three FMA steps (2*pi = c1 + c2 + c3,
// c1 exact in 8 bits: k * c1 is exact for |k| < 2^15; error < 3e-7 rad for positions below 600K).
__device__ __forceinline__ void rope_cs(int pos, float inv, float& c, float& s) {
  const float ang = (float)pos * inv;
  const float k = rintf(ang * 0.15915494309189535f);
  float r = fmaf(-k, 6.28125f, ang);
  r = fmaf(-k, 0x1.fb5444p-10f, r);
  r = fmaf(-k, 0x1.68cp-37f, r);
  __sincosf(r, &s, &c);
}
__device__ __forceinline__ uint32_t mapa(uint32_t addr, int rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank)); return r;
}
__device__ __forceinline__ void st_async2(uint32_t raddr, float a, float b, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
               :: "r"(raddr), "f"(a), "f"(b), "r"(rbar) : "memory");
}
__device__ __forceinline__ void st_async4(uint32_t raddr, float a, float b, float c, float d, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(raddr), "f"(a), "f"(b), "f"(c), "f"(d), "r"(rbar) : "memory");
}
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
// cp.async.wait_group n for n known after unrolling (more than 7 pending groups: wait for all but 7).
__device__ __forceinline__ void cp_wait_n(int n) {
  switch (n) {
    case 0: cp_wait<0>(); break; case 1: cp_wait<1>(); break; case 2: cp_wait<2>(); break; case 3: cp_wait<3>(); break;
    case 4: cp_wait<4>(); break; case 5: cp_wait<5>(); break; case 6: cp_wait<6>(); break; default: cp_wait<7>(); break;
  }
}

// x[16] = dims 16k + 4tig + e (k, e < 4) of one row of 64: RMS-normalized, rotated (RoPE pairs are adjacent dims).
__device__ __forceinline__ void norm_rope(float (&x)[16], const float (&cs)[8], const float (&sn)[8]) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffff, ss, 1);
  ss += __shfl_xor_sync(0xffffffff, ss, 2);
  const float r = rsqrtf(ss / D + 1e-5f);
#pragma unroll
  for (int k = 0; k < 4; ++k)
#pragma unroll
    for (int pr = 0; pr < 2; ++pr) {
      const float e0 = x[4 * k + 2 * pr] * r, e1 = x[4 * k + 2 * pr + 1] * r;
      x[4 * k + 2 * pr] = e0 * cs[2 * k + pr] - e1 * sn[2 * k + pr];
      x[4 * k + 2 * pr + 1] = e0 * sn[2 * k + pr] + e1 * cs[2 * k + pr];
    }
}
// Raw bf16 of dims 16k + 4tig .. +3 (k < 4) of a row of 64; converted after the copies are issued.
__device__ __forceinline__ void load_raw16(uint2 (&r)[4], const __nv_bfloat16* row, int tig) {
#pragma unroll
  for (int k = 0; k < 4; ++k) r[k] = *reinterpret_cast<const uint2*>(row + 16 * k + tig * 4);
}
__device__ __forceinline__ void cvt_raw16(float (&x)[16], const uint2 (&r)[4]) {
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r[k].x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r[k].y));
    x[4 * k] = f0.x; x[4 * k + 1] = f0.y; x[4 * k + 2] = f1.x; x[4 * k + 3] = f1.y;
  }
}
// x[16] = dims 16k + 4tig + e of one row of 64: RMS-normalized (over the quad), then rotated; lane l of the warp holds
// cos / sin of frequency l at the position (pair 8k + 2tig + pr is fetched by shuffle).
__device__ __forceinline__ void norm_rope_t(float (&x)[16], float cl, float sl, int tig) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffff, ss, 1);
  ss += __shfl_xor_sync(0xffffffff, ss, 2);
  const float r = rsqrtf(ss / D + 1e-5f);
#pragma unroll
  for (int k = 0; k < 4; ++k)
#pragma unroll
    for (int pr = 0; pr < 2; ++pr) {
      const float c = __shfl_sync(0xffffffff, cl, 8 * k + 2 * tig + pr);
      const float s = __shfl_sync(0xffffffff, sl, 8 * k + 2 * tig + pr);
      const float e0 = x[4 * k + 2 * pr] * r, e1 = x[4 * k + 2 * pr + 1] * r;
      x[4 * k + 2 * pr] = e0 * c - e1 * s;
      x[4 * k + 2 * pr + 1] = e0 * s + e1 * c;
    }
}
__device__ __forceinline__ void load_row16(float (&x)[16], const __nv_bfloat16* row, int tig) {
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint2 v = *reinterpret_cast<const uint2*>(row + 16 * k + tig * 4);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    x[4 * k] = f0.x; x[4 * k + 1] = f0.y; x[4 * k + 2] = f1.x; x[4 * k + 3] = f1.y;
  }
}

namespace c0 {
constexpr int C = 16;                                // CTAs per cluster
constexpr int HPC = 1;                            // KV heads per CTA
constexpr int NW = 8, NT = (NW + 1) * 32;          // key warps, then the aux warp
constexpr int CHUNK = 128;                        // keys per CTA
constexpr int PD = 2;                              // blocks of copies in flight per warp
constexpr int FINAL = 0;                        // end with a cluster barrier
constexpr int ABL = 0;                            // timing ablation: 1 = no attention math, 2 = no copies
constexpr float OWR_LIM = 80.0f;                // (mk_owr0) partials within 2^+-OWR_LIM go against the reference 0
constexpr int MINB = 1;                          // CTAs per SM the registers must allow
constexpr bool LONES = true;                 // row sums by an MMA against a ones tile
constexpr int WKEYS = CHUNK / NW, NBW = WKEYS / MB;     // keys and blocks per warp
static_assert(WKEYS % MB == 0 && NBW >= 1, "a warp's keys must be whole 16-key blocks");
constexpr int NBUF = PD < NBW ? PD : NBW;               // block buffers per warp
constexpr int RB = HPC * D;                             // bytes per key row in shared memory
constexpr int BLK = MB * RB;                            // per tensor per block
constexpr int NCH = RB / 16;                            // 16-byte chunks per row = lanes per row in the copies
constexpr int RPI = 32 / NCH;                           // rows per copy instruction
constexpr int CPL = MB / RPI;                           // rows per lane per block
constexpr int WARP_SMEM = 2 * NBUF * BLK;
constexpr int NR = HPC * G;                             // partial rows (query heads) per CTA
constexpr int NOWN = C < NR ? C : NR;                   // owner CTAs: ranks 0 .. NOWN - 1
constexpr int RPC = NR / NOWN;                          // output rows per owner
constexpr int RED_ROWS = NR * PART * 4;                 // a warp's partial rows
constexpr int WARP_AREA = WARP_SMEM > RED_ROWS ? WARP_SMEM : RED_ROWS;   // a key warp's K/V ring, then its partial
constexpr int OFF_RECV = NW * WARP_AREA + RED_ROWS;     // after the aux warp's partial: [C][RPC][PART] floats pushed
constexpr int OFF_BAR = OFF_RECV + C * RPC * PART * 4;
constexpr int SMEM = OFF_BAR + 16;
constexpr uint32_t RECV_BYTES = C * RPC * (D + 2) * 4;  // what the pushes write
static_assert(RPC * 32 <= NT, "an owner needs a warp per output row");

#define TS(k) do { if (0 && tid == 0 && blockIdx.z == 0 && blockIdx.y == 0) g_ts[rank][k] = gtime(); } while (0)
// Chunk c of row r moves so that eight rows of one chunk hit distinct banks: c ^ (r & 7) for 128-byte rows,
// c ^ ((r >> 1) & 3) for 64-byte rows.
__device__ __forceinline__ int swz(int r, int byte) {
  const int c = byte >> 4;
  const int cs = HPC == 2 ? (c ^ (r & 7)) : (c ^ ((r >> 1) & 3));
  return r * RB + (cs << 4) + (byte & 15);
}
// (mk_owr0 v2) a pairwise sum of N (a power of two) values: one level a call, every index a constant
template <int N> __device__ __forceinline__ float owr_tsum(const float (&t)[N]) {
  if constexpr (N == 1) {
    return t[0];
  } else {
    float u[N / 2];
#pragma unroll
    for (int i = 0; i < N / 2; ++i) u[i] = t[2 * i] + t[2 * i + 1];
    return owr_tsum<N / 2>(u);
  }
}
struct State {
  float o[HPC][4][4];   // O^T fragments: head, 16-dim tile, (dim 2gid | 2gid+1) x (query head 2tig | 2tig+1)
  float m[HPC][2];      // running max (exponent units) of query heads 2tig, 2tig+1; equal across the column's lanes
  float l[HPC][2];      // this lane's part of the column sums
};

// One 16-key block; keys >= nvalid are masked. kst / vst: the block's K and V tiles ([16][RB]).
// qf: FP16 B fragments of the queries per head and 16-dim k-step, dims permuted as the K fragments come out of
// ldmatrix (k-step s: k 2tig + e <-> dim 16s + 4tig + e, k 2tig + 8 + e <-> dim 16s + 4tig + 2 + e).
// FIRST: the state is empty (max -inf, sums 0): no lazy-max vote, nothing to rescale. LONES: row sums by an MMA
// against a ones tile (full column sums in every lane) instead of lane-partial sums.
// (mk_c0wait) an MMA into a fresh accumulator: C = 0 (RZ), the same +0.0 the zeroed registers held
__device__ __forceinline__ void mma_f16z(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(0.f));
}
template <bool FIRST, bool LONES>
__device__ __forceinline__ void block(const uint32_t (&la)[HPC][2][2], const uint32_t (&qf)[HPC][4][2], int lane, int nvalid,
                                      float escale, State& st) {   // (mk_c0wait) la: [hh][0 V | 1 K][mp | kk] ldmatrix addresses
  const int gid = lane >> 2, tig = lane & 3;
  uint32_t rv[HPC][2][4], rk[HPC][2][4];
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
    for (int mp = 0; mp < 2; ++mp) ldsm_x4_t(rv[hh][mp], la[hh][0][mp]);
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) ldsm_x4(rk[hh][kk], la[hh][1][kk]);
  float s[HPC][4];      // S^T: (key gid | gid+8) x (query head 2tig | 2tig+1)
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh) {
    float sp[4][4];     // one accumulator per k-step: four independent MMAs
#pragma unroll
    for (int kk = 0; kk < 2; ++kk)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        uint32_t a[4];
        e4m3x4_to_h2x2(rk[hh][kk][2 * c], a[0], a[2]);
        e4m3x4_to_h2x2(rk[hh][kk][2 * c + 1], a[1], a[3]);
        float* acc = sp[2 * kk + c];
        acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
        mma_f16(acc, a, qf[hh][2 * kk + c][0], qf[hh][2 * kk + c][1]);
      }
#pragma unroll
    for (int e = 0; e < 4; ++e) s[hh][e] = (sp[0][e] + sp[1][e]) + (sp[2][e] + sp[3][e]);
  }
  const bool v0 = gid < nvalid, v1 = gid + 8 < nvalid;
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
    for (int e = 0; e < 4; ++e) s[hh][e] = ((e < 2) ? v0 : v1) ? s[hh][e] * escale : -INFINITY;
  float pp[HPC][4];                                // (mk_c1soft) P: against the running max, before the vote resolves
  if (FIRST) {
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        float bm = fmaxf(s[hh][c], s[hh][c + 2]);
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 4));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 8));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 16));
        st.m[hh][c] = bm;                               // (finite: the first block has a key)
      }
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
      for (int e = 0; e < 4; ++e) pp[hh][e] = ex2(s[hh][e] - st.m[hh][e & 1]);
  } else {
    float tm = -INFINITY;
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float t = s[hh][e] - st.m[hh][e & 1];     // (masked keys -inf)
        tm = fmaxf(tm, t);
        pp[hh][e] = ex2(t);
      }
    if (__any_sync(0xffffffff, tm > THR)) {
      // Raise the columns whose block max exceeds their max by more than 2^THR: the columns' maxima reduced together,
      // the updates without branches (alpha 1 for a column that stays).
      float bm[HPC][2];
#pragma unroll
      for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
        for (int c = 0; c < 2; ++c) bm[hh][c] = fmaxf(s[hh][c], s[hh][c + 2]);
#pragma unroll
      for (int off = 4; off < 32; off <<= 1)
#pragma unroll
        for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
          for (int c = 0; c < 2; ++c) bm[hh][c] = fmaxf(bm[hh][c], __shfl_xor_sync(0xffffffff, bm[hh][c], off));
#pragma unroll
      for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const bool up = bm[hh][c] > st.m[hh][c] + THR;
          const float mn = up ? bm[hh][c] : st.m[hh][c];
          const float alpha = up ? ex2(st.m[hh][c] - mn) : 1.f;
          st.m[hh][c] = mn;
          st.l[hh][c] *= alpha;
#pragma unroll
          for (int mt = 0; mt < 4; ++mt) { st.o[hh][mt][c] *= alpha; st.o[hh][mt][c + 2] *= alpha; }
          pp[hh][c] = ex2(s[hh][c] - mn);
          pp[hh][c + 2] = ex2(s[hh][c + 2] - mn);
        }
    }
  }
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh) {
    const float p0 = pp[hh][0], p1 = pp[hh][1], p2 = pp[hh][2], p3 = pp[hh][3];
    if (!LONES) {
      if (FIRST) { st.l[hh][0] = p0 + p2; st.l[hh][1] = p1 + p3; }
      else { st.l[hh][0] += p0 + p2; st.l[hh][1] += p1 + p3; }
    }
    const uint32_t b0 = movm_t(pack_h2(p0, p1)), b1 = movm_t(pack_h2(p2, p3));
#pragma unroll
    for (int mp = 0; mp < 2; ++mp)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        uint32_t a[4];
        e4m3x4_to_h2x2(prmt(rv[hh][mp][2 * j], 0x3120), a[0], a[1]);
        e4m3x4_to_h2x2(prmt(rv[hh][mp][2 * j + 1], 0x3120), a[2], a[3]);
        if (FIRST) mma_f16z(st.o[hh][2 * mp + j], a, b0, b1);   // (mk_c0wait) a fresh o
        else mma_f16(st.o[hh][2 * mp + j], a, b0, b1);
      }
    if (LONES) {                                               // C = ones x P^T: every row holds the column sums
      const uint32_t one[4] = {0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u};
      float lc[4] = {0.f, 0.f, 0.f, 0.f};
      mma_f16(lc, one, b0, b1);
      if (FIRST) { st.l[hh][0] = lc[0]; st.l[hh][1] = lc[1]; }   // (mk_c0wait) lc >= +0: 0 + lc = lc
      else { st.l[hh][0] += lc[0]; st.l[hh][1] += lc[1]; }
    }
  }
}

// (mk_c0ign) a row's K and V copies under one predicate: zero-filled (source ignored) when its entry e < 0
__device__ __forceinline__ void cp_async16x2_ign(uint32_t d0, uint64_t s0, uint32_t d1, uint64_t s1, int e) {
  asm volatile("{\n .reg .pred ig;\n setp.lt.s32 ig, %4, 0;\n cp.async.cg.shared.global [%0], [%1], 16, ig;\n"
               " cp.async.cg.shared.global [%2], [%3], 16, ig;\n}\n" :: "r"(d0), "l"(s0), "r"(d1), "l"(s1), "r"(e) : "memory");
}
template <int P1>   // 1: pages of one row (the page-table entry is the row)
__global__ void __cluster_dims__(C, 1, 1) __launch_bounds__(NT, MINB) slide_kernel(Params p) {
  extern __shared__ __align__(128) uint8_t smem_dyn[];
  uint32_t sbx_ = smem_u32(smem_dyn);                          // (mk_cepi2 SB) the shared window's base, read once and kept: ptxas
  asm volatile("" : "+r"(sbx_));                               // otherwise re-reads SR_CgaCtaId (~0.1 us) for later shared accesses
  uint8_t* const smem = reinterpret_cast<uint8_t*>(__cvta_shared_to_generic(sbx_));
  const int rank = blockIdx.x, h0 = blockIdx.y * HPC, b = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int gid = lane >> 2, tig = lane & 3;
  const uint32_t bar = smem_u32(smem + OFF_BAR);
  TS(0);
  if (0 && tid == 0) {
    const int ci = (b * gridDim.y + blockIdx.y) * C + rank;
    g_se[ci][0] = gtime();
    unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); g_se[ci][2] = sm;
  }

  // Loads that do not depend on the request's length first: the length, the queries, the new token, the gate.
  const int seq = p.seq_lens[b];
  const __nv_bfloat16* qrow = p.qkv + (int64_t)b * p.qkv_stride;
  // Raw loads only (converted after the copies are issued, so nothing waits on them before the page-table loads).
  uint2 xr[HPC][4];
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh) load_raw16(xr[hh], qrow + ((h0 + hh) * G + gid) * D, tig);
  uint2 kr[HPC][4], vr[HPC][4];
  const bool aux0 = w == NW && rank == 0;
  if (aux0) {
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      load_raw16(kr[hh], qrow + (p.hq + h0 + hh) * D, tig);
      load_raw16(vr[hh], qrow + (p.hq + HKV + h0 + hh) * D, tig);
    }
  }
  const float fl = __ldg(p.inv_freq + lane);                   // (mk_b1x INVP) the table's address from the parameter line
  const bool fin = rank < NOWN && tid < RPC * 32;              // threads of an owner that write output
  const int frow = tid >> 5, fd = 2 * lane;                    // owner row slot, dims fd, fd + 1
  const int fq_head = h0 * G + rank * RPC + frow;              // the output row's query head
  uint32_t graw = 0;
  if (fin) graw = *reinterpret_cast<const uint32_t*>(qrow + (p.hq + 2 * HKV) * D + fq_head * D + fd);

  const int lo = p.window > 0 ? max(seq - p.window + 1, 0) : 0;
  const int start = lo + rank * CHUNK;
  const int end = min(start + CHUNK, seq);
  const int wstart = start + w * WKEYS;
  const int wend = w < NW ? min(wstart + WKEYS, end) : wstart;
  const int nmb = wend > wstart ? (wend - wstart + MB - 1) / MB : 0;
  const uint32_t kst = smem_u32(smem) + w * WARP_AREA, vst = kst + NBUF * BLK;
  const int crow = lane / NCH, cch = lane % NCH;               // copies: row crow + RPI i, 16-byte chunk cch
  const int pmask = (1 << p.page_shift) - 1;
  int e[NBW][CPL];
  if (w < NW) {
    const int* ptb = p.pt + (int64_t)b * p.pt_stride;
#pragma unroll
    for (int j = 0; j < NBW; ++j)
#pragma unroll
      for (int i = 0; i < CPL; ++i) {
        const int key = wstart + j * MB + crow + RPI * i;
        e[j][i] = key < wend ? __ldg(ptb + (P1 ? key : (key >> p.page_shift))) : -1;
      }
  }
  __syncwarp();                                                // all page-table loads issued here (ptxas would sink them)
  auto issue = [&](int j) {
    if (j < NBW && j < nmb) {
#pragma unroll
      for (int i = 0; i < CPL; ++i) {
        const int r = crow + RPI * i, key = wstart + j * MB + r;
        const uint32_t dk = kst + swz(r, cch * 16) + (j % NBUF) * BLK, dv = dk + NBUF * BLK;   // (mk_c0ign)
        const uint64_t kb = reinterpret_cast<uint64_t>(p.kc + h0 * D + cch * 16);
        const uint64_t vb = reinterpret_cast<uint64_t>(p.vc + h0 * D + cch * 16);
        uint64_t ka, va;
        if (P1) {                                              // row = entry
          const uint32_t rr = e[j][i] < 0 ? 0u : (uint32_t)e[j][i];
          ka = kb + (uint64_t)rr * (uint64_t)(HKV * D);
          va = vb + (uint64_t)rr * (uint64_t)(HKV * D);
        } else {
          const int64_t row = e[j][i] < 0 ? 0 : ((int64_t)e[j][i] << p.page_shift) + (key & pmask);
          ka = kb + (uint64_t)(row * (HKV * D));
          va = vb + (uint64_t)(row * (HKV * D));
        }
        if (ABL != 2) cp_async16x2_ign(dk, ka, dv, va, e[j][i]);
      }
    }
    cp_commit();                                               // one group per block (empty past the last)
  };
  if (w < NW) {
#pragma unroll
    for (int j = 0; j < NBUF; ++j) issue(j);
  }
  // The receive barrier once the first copies are out (its init fence no longer delays warp 0's seq_lens load).
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(bar) : "memory");
    if (rank < NOWN) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(RECV_BYTES) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncwarp();
  cluster_arrive_relaxed();                                    // with the init fence: the barrier exists before anyone pushes to it
  TS(1);
  // RoPE table (lane l: frequency l at the token's position), then the queries as FP16 B fragments.
  float cl, sl;
  rope_cs(seq, fl, cl, sl);
  const float2 gate = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw));
  uint32_t qf[HPC][4][2];
  float x[HPC][16];
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh) {
    cvt_raw16(x[hh], xr[hh]);
    norm_rope_t(x[hh], cl, sl, tig);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      qf[hh][k][0] = pack_h2(x[hh][4 * k], x[hh][4 * k + 1]);
      qf[hh][k][1] = pack_h2(x[hh][4 * k + 2], x[hh][4 * k + 3]);
    }
  }
  const float k_scale = *p.k_scale, v_scale = *p.v_scale;
  const float escale = p.qk_scale * k_scale;
  TS(2);

  // Partials: key warp w's in its own (by then idle) K/V area, the aux warp's after them; slot ww at ww * WARP_AREA.
  auto red_slot = [&](int ww) { return reinterpret_cast<float*>(smem + ww * WARP_AREA); };
  if (w < NW) {
    State st;
    static_assert(NBW == 1 && NBUF == 1 && HPC == 1, "(mk_c0wait) one block a warp, one head");
    // (mk_c0wait) the block's ldmatrix addresses ([hh][0 V | 1 K][mp | kk]), key count and escale before the wait
    uint32_t la[HPC][2][2];
    {
      const int mi = lane >> 3, lrow = (lane & 7) + 8 * (mi & 1);
#pragma unroll
      for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
        for (int m2 = 0; m2 < 2; ++m2) {
          la[hh][0][m2] = vst + swz(lrow, hh * D + (2 * m2 + (mi >> 1)) * 16);
          la[hh][1][m2] = kst + swz(lrow, hh * D + (2 * m2 + (mi >> 1)) * 16);
        }
    }
    int nv = min(MB, wend - wstart);
    float esc = escale;
    {
      asm volatile("cp.async.wait_group 0;\n" : "+r"(la[0][0][0]), "+r"(la[0][0][1]), "+r"(la[0][1][0]), "+r"(la[0][1][1]),
                   "+r"(nv), "+f"(esc) :: "memory");   // (mk_c0wait) this warp's copies; the operands carried through
    }
    __syncwarp();
    TS(3);
    if (ABL != 1 && 0 < nmb) {
      block<true, LONES>(la, qf, lane, nv, esc, st);
      cp_commit();
      TS(4);
      // The warp's partial: rows = head hh's query heads 2tig + c, dims 16 mt + 2gid (+1).
  #pragma unroll
      for (int hh = 0; hh < HPC; ++hh)
  #pragma unroll
        for (int c = 0; c < 2; ++c) {
          float lt = st.l[hh][c];
          if (!LONES) {
            lt += __shfl_xor_sync(0xffffffff, lt, 4);
            lt += __shfl_xor_sync(0xffffffff, lt, 8);
            lt += __shfl_xor_sync(0xffffffff, lt, 16);
          }
          float* rp = red_slot(w) + (hh * G + 2 * tig + c) * PART;
  #pragma unroll
          for (int mt = 0; mt < 4; ++mt) *reinterpret_cast<float2*>(rp + 16 * mt + 2 * gid) = make_float2(st.o[hh][mt][c], st.o[hh][mt][c + 2]);
          if (gid == 0) { rp[D] = st.m[hh][c]; rp[D + 1] = lt; }
        }
    } else {                                                   // (mk_c0wait c) no key: the empty partial, from constants
      cp_commit();
      // The warp's partial: rows = head hh's query heads 2tig + c, dims 16 mt + 2gid (+1).
  #pragma unroll
      for (int hh = 0; hh < HPC; ++hh)
  #pragma unroll
        for (int c = 0; c < 2; ++c) {
          float lt = 0.f;
          if (!LONES) {
            lt += __shfl_xor_sync(0xffffffff, lt, 4);
            lt += __shfl_xor_sync(0xffffffff, lt, 8);
            lt += __shfl_xor_sync(0xffffffff, lt, 16);
          }
          float* rp = red_slot(w) + (hh * G + 2 * tig + c) * PART;
  #pragma unroll
          for (int mt = 0; mt < 4; ++mt) *reinterpret_cast<float2*>(rp + 16 * mt + 2 * gid) = make_float2(0.f, 0.f);
          if (gid == 0) { rp[D] = -INFINITY; rp[D + 1] = lt; }
        }
    }
  } else if (aux0) {
    // Aux warp of rank 0: store the new keys and values and attend them (one key: p = 1 at its own max).
    const float ki = 1.f / k_scale, vi = 1.f / v_scale;
    const int64_t crw = p.cache_loc[b];
    float kx[HPC][16], vx[HPC][16];
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      cvt_raw16(kx[hh], kr[hh]);
      cvt_raw16(vx[hh], vr[hh]);
      norm_rope_t(kx[hh], cl, sl, tig);
      float* rp = red_slot(NW) + (hh * G + gid) * PART;
      float dot = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t k8 = f32x2_to_e4m3x2(kx[hh][4 * k] * ki, kx[hh][4 * k + 1] * ki) | (f32x2_to_e4m3x2(kx[hh][4 * k + 2] * ki, kx[hh][4 * k + 3] * ki) << 16);
        const uint32_t v8 = f32x2_to_e4m3x2(vx[hh][4 * k] * vi, vx[hh][4 * k + 1] * vi) | (f32x2_to_e4m3x2(vx[hh][4 * k + 2] * vi, vx[hh][4 * k + 3] * vi) << 16);
        if (gid == 0) {
          *reinterpret_cast<uint32_t*>(p.kc + crw * (HKV * D) + (h0 + hh) * D + 16 * k + 4 * tig) = k8;
          *reinterpret_cast<uint32_t*>(p.vc + crw * (HKV * D) + (h0 + hh) * D + 16 * k + 4 * tig) = v8;
        }
        const float2 ka = e4m3x2_to_f2(k8), kb = e4m3x2_to_f2(k8 >> 16);
        const float2 va = e4m3x2_to_f2(v8), vb = e4m3x2_to_f2(v8 >> 16);
        const float2 qa = __half22float2(*reinterpret_cast<const __half2*>(&qf[hh][k][0]));   // the queries as the key warps use them
        const float2 qb = __half22float2(*reinterpret_cast<const __half2*>(&qf[hh][k][1]));
        dot += qa.x * ka.x + qa.y * ka.y + qb.x * kb.x + qb.y * kb.y;
        *reinterpret_cast<float4*>(rp + 16 * k + 4 * tig) = make_float4(va.x, va.y, vb.x, vb.y);
      }
      dot += __shfl_xor_sync(0xffffffff, dot, 1);
      dot += __shfl_xor_sync(0xffffffff, dot, 2);
      if (tig == 0) { rp[D] = dot * escale; rp[D + 1] = 1.f; }
    }
  }
  __syncthreads();
  TS(5);
  // The CTA's partial of row q, dims 2 (idx & 31) (+1), pushed to the row's owner.
  cluster_wait();
  {
    const bool has_aux = rank == 0;
    for (int idx = tid; idx < NR * 16; idx += NT) {           // (row q, dims 4c .. 4c + 3)
      const int q = idx >> 4, c4 = (idx & 15) * 4;
      float mw[NW + 1], lw[NW + 1];
      float4 vw[NW + 1];
#pragma unroll
      for (int ww = 0; ww <= NW; ++ww) {                       // all loads first: one shared-memory round trip
        const float* rp = red_slot(ww) + q * PART;
        const bool ok = ww < NW || has_aux;
        mw[ww] = ok ? rp[D] : -INFINITY;
        lw[ww] = ok ? rp[D + 1] : 0.f;
        vw[ww] = ok ? *reinterpret_cast<const float4*>(rp + c4) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
      float mmax = -INFINITY;
#pragma unroll
      for (int ww = 0; ww <= NW; ++ww) mmax = fmaxf(mmax, mw[ww]);
      const float msafe = mmax == -INFINITY ? 0.f : mmax;
      const bool o0 = (mmax == -INFINITY && OWR_LIM >= 0.f) || fabsf(mmax) <= OWR_LIM;   // (mk_owr0) in range (or empty): against 0
      const float mref = o0 ? 0.f : msafe;
      float lsum = 0.f;
      float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int ww = 0; ww <= NW; ++ww) {
        const float sc = ex2(mw[ww] - mref);
        lsum += lw[ww] * sc;
        a.x += vw[ww].x * sc; a.y += vw[ww].y * sc; a.z += vw[ww].z * sc; a.w += vw[ww].w * sc;
      }
      const int own = q / RPC;
      const uint32_t dst = smem_u32(smem + OFF_RECV) + ((rank * RPC + q % RPC) * PART) * 4;
      const uint32_t rdst = mapa(dst, own), rbar = mapa(bar, own);
      st_async4(rdst + c4 * 4, a.x, a.y, a.z, a.w, rbar);
      if (c4 == 0) st_async2(rdst + D * 4, o0 ? 0.f : mmax, lsum, rbar);   // (mk_owr0) m = 0: scaled against 0
    }
  }
  TS(6);
  if (rank < NOWN) {
    // Owner: wait for the cluster's partials of its rows, merge, normalize, gate, store.
    asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra W;\n}\n"
                 :: "r"(bar) : "memory");
    TS(7);
    if (fin) {
      const float* rv = reinterpret_cast<const float*>(smem + OFF_RECV);
      // (mk_owr0 v3) the common path first, as a block that returns: ptxas keeps it the fall-through, and the exact
      // merge after it is never fetched on the way
      float lr[C], xr[C], yr[C];
      unsigned mb = 0u;                                        // (mk_owr0) the OR of the pushed maxima's bits
#pragma unroll
      for (int c = 0; c < C; ++c) {
        const float* rp = rv + (c * RPC + frow) * PART;
        const float2 ml = *reinterpret_cast<const float2*>(rp + D);
        const float2 v = *reinterpret_cast<const float2*>(rp + fd);
        lr[c] = ml.y; xr[c] = v.x; yr[c] = v.y;
        mb |= __float_as_uint(ml.x);
      }
      if (mb == 0u) {
        // every rank scaled against 0: weights 1, the sums as trees
        float lsum = owr_tsum<C>(lr), a0 = owr_tsum<C>(xr), a1 = owr_tsum<C>(yr);
        const float inv = lsum > 0.f ? v_scale / lsum : 0.f;
        a0 *= inv; a1 *= inv;
        float ss = a0 * a0 + a1 * a1;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
        const float rr = rsqrtf(ss / D + 1e-5f);
        const __nv_bfloat162 o2 = __floats2bfloat162_rn(a0 * rr / (1.f + __expf(-gate.x)), a1 * rr / (1.f + __expf(-gate.y)));
        *reinterpret_cast<__nv_bfloat162*>(p.out + (int64_t)b * p.hq * D + fq_head * D + fd) = o2;
        return;
      }
      // the exact merge over the pushed maxima
      float mr[C];
#pragma unroll
      for (int c = 0; c < C; ++c) mr[c] = rv[(c * RPC + frow) * PART + D];
      float mmax = -INFINITY;
#pragma unroll
      for (int c = 0; c < C; ++c) mmax = fmaxf(mmax, mr[c]);
      const float msafe = mmax == -INFINITY ? 0.f : mmax;
      float lsum = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
      for (int c = 0; c < C; ++c) {
        const float sc = ex2(mr[c] - msafe);
        lsum += lr[c] * sc;
        a0 += xr[c] * sc; a1 += yr[c] * sc;
      }
      const float inv = lsum > 0.f ? v_scale / lsum : 0.f;
      a0 *= inv; a1 *= inv;
      float ss = a0 * a0 + a1 * a1;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
      const float rr = rsqrtf(ss / D + 1e-5f);
      const __nv_bfloat162 o2 = __floats2bfloat162_rn(a0 * rr / (1.f + __expf(-gate.x)), a1 * rr / (1.f + __expf(-gate.y)));
      *reinterpret_cast<__nv_bfloat162*>(p.out + (int64_t)b * p.hq * D + fq_head * D + fd) = o2;
    }
  }
  TS(8);
  if (FINAL) {
    cluster_arrive();                                          // nobody leaves while pushes may be in flight
    cluster_wait();
  }
  TS(9);
  if (0 && tid == 0) g_se[(b * gridDim.y + blockIdx.y) * C + rank][1] = gtime();
}


void launch(const Params& p, int batch, cudaStream_t stream) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(slide_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(slide_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    if (C > 8) {
      cudaFuncSetAttribute(slide_kernel<0>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
      cudaFuncSetAttribute(slide_kernel<1>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    }
    attr = true;
  }
  dim3 grid((unsigned)C, (unsigned)(HKV / HPC), (unsigned)batch);
  if (p.page_shift == 0) slide_kernel<1><<<grid, NT, SMEM, stream>>>(p);
  else slide_kernel<0><<<grid, NT, SMEM, stream>>>(p);
}
constexpr int window_keys() { return C * CHUNK; }

}  // namespace c0
namespace c0h {   // (mk_c0h) c0 on smaller clusters: decode batches past c0's one wave
constexpr int C = 8;                                // CTAs per cluster
constexpr int HPC = 1;                            // KV heads per CTA
constexpr int NW = 8, NT = (NW + 1) * 32;          // key warps, then the aux warp
constexpr int CHUNK = 256;                        // keys per CTA
constexpr int PD = 2;                              // blocks of copies in flight per warp
constexpr int FINAL = 0;                        // end with a cluster barrier
constexpr int ABL = 0;                            // timing ablation: 1 = no attention math, 2 = no copies
constexpr int MINB = 1;                          // CTAs per SM the registers must allow
constexpr bool LONES = true;                 // row sums by an MMA against a ones tile
constexpr int WKEYS = CHUNK / NW, NBW = WKEYS / MB;     // keys and blocks per warp
static_assert(WKEYS % MB == 0 && NBW >= 1, "a warp's keys must be whole 16-key blocks");
constexpr int NBUF = PD < NBW ? PD : NBW;               // block buffers per warp
constexpr int RB = HPC * D;                             // bytes per key row in shared memory
constexpr int BLK = MB * RB;                            // per tensor per block
constexpr int NCH = RB / 16;                            // 16-byte chunks per row = lanes per row in the copies
constexpr int RPI = 32 / NCH;                           // rows per copy instruction
constexpr int CPL = MB / RPI;                           // rows per lane per block
constexpr int WARP_SMEM = 2 * NBUF * BLK;
constexpr int NR = HPC * G;                             // partial rows (query heads) per CTA
constexpr int own_count() { int n = C < NR ? C : NR; while (NR % n) --n; return n; }
constexpr int NOWN = own_count();                      // owner CTAs: ranks 0 .. NOWN - 1 (mk_c0h: NOWN divides NR)
constexpr int RPC = NR / NOWN;                          // output rows per owner
constexpr int RED_ROWS = NR * PART * 4;                 // a warp's partial rows
constexpr int WARP_AREA = WARP_SMEM > RED_ROWS ? WARP_SMEM : RED_ROWS;   // a key warp's K/V ring, then its partial
constexpr int OFF_RECV = NW * WARP_AREA + RED_ROWS;     // after the aux warp's partial: [C][RPC][PART] floats pushed
constexpr int OFF_BAR = OFF_RECV + C * RPC * PART * 4;
constexpr int SMEM = OFF_BAR + 16;
constexpr uint32_t RECV_BYTES = C * RPC * (D + 2) * 4;  // what the pushes write
static_assert(RPC * 32 <= NT, "an owner needs a warp per output row");
static_assert(NOWN * RPC == NR, "every row has an owner");

#define TS(k) do { if (0 && tid == 0 && blockIdx.z == 0 && blockIdx.y == 0) g_ts[rank][k] = gtime(); } while (0)
// Chunk c of row r moves so that eight rows of one chunk hit distinct banks: c ^ (r & 7) for 128-byte rows,
// c ^ ((r >> 1) & 3) for 64-byte rows.
__device__ __forceinline__ int swz(int r, int byte) {
  const int c = byte >> 4;
  const int cs = HPC == 2 ? (c ^ (r & 7)) : (c ^ ((r >> 1) & 3));
  return r * RB + (cs << 4) + (byte & 15);
}
struct State {
  float o[HPC][4][4];   // O^T fragments: head, 16-dim tile, (dim 2gid | 2gid+1) x (query head 2tig | 2tig+1)
  float m[HPC][2];      // running max (exponent units) of query heads 2tig, 2tig+1; equal across the column's lanes
  float l[HPC][2];      // this lane's part of the column sums
};

// One 16-key block; keys >= nvalid are masked. kst / vst: the block's K and V tiles ([16][RB]).
// qf: FP16 B fragments of the queries per head and 16-dim k-step, dims permuted as the K fragments come out of
// ldmatrix (k-step s: k 2tig + e <-> dim 16s + 4tig + e, k 2tig + 8 + e <-> dim 16s + 4tig + 2 + e).
// FIRST: the state is empty (max -inf, sums 0): no lazy-max vote, nothing to rescale. LONES: row sums by an MMA
// against a ones tile (full column sums in every lane) instead of lane-partial sums.
template <bool FIRST, bool LONES>
__device__ __forceinline__ void block(uint32_t kst, uint32_t vst, const uint32_t (&qf)[HPC][4][2], int lane, int nvalid,
                                      float escale, State& st) {
  const int gid = lane >> 2, tig = lane & 3;
  const int mi = lane >> 3, rr = lane & 7, lrow = rr + 8 * (mi & 1);
  uint32_t rv[HPC][2][4], rk[HPC][2][4];
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
    for (int mp = 0; mp < 2; ++mp) ldsm_x4_t(rv[hh][mp], vst + swz(lrow, hh * D + (2 * mp + (mi >> 1)) * 16));
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) ldsm_x4(rk[hh][kk], kst + swz(lrow, hh * D + (2 * kk + (mi >> 1)) * 16));
  float s[HPC][4];      // S^T: (key gid | gid+8) x (query head 2tig | 2tig+1)
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh) {
    float sp[4][4];     // one accumulator per k-step: four independent MMAs
#pragma unroll
    for (int kk = 0; kk < 2; ++kk)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        uint32_t a[4];
        e4m3x4_to_h2x2(rk[hh][kk][2 * c], a[0], a[2]);
        e4m3x4_to_h2x2(rk[hh][kk][2 * c + 1], a[1], a[3]);
        float* acc = sp[2 * kk + c];
        acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
        mma_f16(acc, a, qf[hh][2 * kk + c][0], qf[hh][2 * kk + c][1]);
      }
#pragma unroll
    for (int e = 0; e < 4; ++e) s[hh][e] = (sp[0][e] + sp[1][e]) + (sp[2][e] + sp[3][e]);
  }
  const bool v0 = gid < nvalid, v1 = gid + 8 < nvalid;
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
    for (int e = 0; e < 4; ++e) s[hh][e] = ((e < 2) ? v0 : v1) ? s[hh][e] * escale : -INFINITY;
  float pp[HPC][4];                                // (mk_c1soft) P: against the running max, before the vote resolves
  if (FIRST) {
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        float bm = fmaxf(s[hh][c], s[hh][c + 2]);
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 4));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 8));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 16));
        st.m[hh][c] = bm;                               // (finite: the first block has a key)
      }
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
      for (int e = 0; e < 4; ++e) pp[hh][e] = ex2(s[hh][e] - st.m[hh][e & 1]);
  } else {
    float tm = -INFINITY;
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float t = s[hh][e] - st.m[hh][e & 1];     // (masked keys -inf)
        tm = fmaxf(tm, t);
        pp[hh][e] = ex2(t);
      }
    if (__any_sync(0xffffffff, tm > THR)) {
      // Raise the columns whose block max exceeds their max by more than 2^THR: the columns' maxima reduced together,
      // the updates without branches (alpha 1 for a column that stays).
      float bm[HPC][2];
#pragma unroll
      for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
        for (int c = 0; c < 2; ++c) bm[hh][c] = fmaxf(s[hh][c], s[hh][c + 2]);
#pragma unroll
      for (int off = 4; off < 32; off <<= 1)
#pragma unroll
        for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
          for (int c = 0; c < 2; ++c) bm[hh][c] = fmaxf(bm[hh][c], __shfl_xor_sync(0xffffffff, bm[hh][c], off));
#pragma unroll
      for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const bool up = bm[hh][c] > st.m[hh][c] + THR;
          const float mn = up ? bm[hh][c] : st.m[hh][c];
          const float alpha = up ? ex2(st.m[hh][c] - mn) : 1.f;
          st.m[hh][c] = mn;
          st.l[hh][c] *= alpha;
#pragma unroll
          for (int mt = 0; mt < 4; ++mt) { st.o[hh][mt][c] *= alpha; st.o[hh][mt][c + 2] *= alpha; }
          pp[hh][c] = ex2(s[hh][c] - mn);
          pp[hh][c + 2] = ex2(s[hh][c + 2] - mn);
        }
    }
  }
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh) {
    const float p0 = pp[hh][0], p1 = pp[hh][1], p2 = pp[hh][2], p3 = pp[hh][3];
    if (!LONES) {
      st.l[hh][0] += p0 + p2;
      st.l[hh][1] += p1 + p3;
    }
    const uint32_t b0 = movm_t(pack_h2(p0, p1)), b1 = movm_t(pack_h2(p2, p3));
#pragma unroll
    for (int mp = 0; mp < 2; ++mp)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        uint32_t a[4];
        e4m3x4_to_h2x2(prmt(rv[hh][mp][2 * j], 0x3120), a[0], a[1]);
        e4m3x4_to_h2x2(prmt(rv[hh][mp][2 * j + 1], 0x3120), a[2], a[3]);
        mma_f16(st.o[hh][2 * mp + j], a, b0, b1);
      }
    if (LONES) {                                               // C = ones x P^T: every row holds the column sums
      const uint32_t one[4] = {0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u};
      float lc[4] = {0.f, 0.f, 0.f, 0.f};
      mma_f16(lc, one, b0, b1);
      st.l[hh][0] += lc[0];
      st.l[hh][1] += lc[1];
    }
  }
}

template <int P1>   // 1: pages of one row (the page-table entry is the row)
__global__ void __cluster_dims__(C, 1, 1) __launch_bounds__(NT, MINB) slide_kernel(Params p) {
  extern __shared__ __align__(128) uint8_t smem_dyn[];
  uint32_t sbx_ = smem_u32(smem_dyn);                          // (mk_cepi2 SB) the shared window's base, read once and kept: ptxas
  asm volatile("" : "+r"(sbx_));                               // otherwise re-reads SR_CgaCtaId (~0.1 us) for later shared accesses
  uint8_t* const smem = reinterpret_cast<uint8_t*>(__cvta_shared_to_generic(sbx_));
  const int rank = blockIdx.x, h0 = blockIdx.y * HPC, b = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int gid = lane >> 2, tig = lane & 3;
  const uint32_t bar = smem_u32(smem + OFF_BAR);
  TS(0);
  if (0 && tid == 0) {
    const int ci = (b * gridDim.y + blockIdx.y) * C + rank;
    g_se[ci][0] = gtime();
    unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); g_se[ci][2] = sm;
  }

  // Loads that do not depend on the request's length first: the length, the queries, the new token, the gate.
  const int seq = p.seq_lens[b];
  const __nv_bfloat16* qrow = p.qkv + (int64_t)b * p.qkv_stride;
  // Raw loads only (converted after the copies are issued, so nothing waits on them before the page-table loads).
  uint2 xr[HPC][4];
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh) load_raw16(xr[hh], qrow + ((h0 + hh) * G + gid) * D, tig);
  uint2 kr[HPC][4], vr[HPC][4];
  const bool aux0 = w == NW && rank == 0;
  if (aux0) {
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      load_raw16(kr[hh], qrow + (p.hq + h0 + hh) * D, tig);
      load_raw16(vr[hh], qrow + (p.hq + HKV + h0 + hh) * D, tig);
    }
  }
  const float fl = __ldg(p.inv_freq + lane);                   // (mk_b1x INVP) the table's address from the parameter line
  const bool fin = rank < NOWN && tid < RPC * 32;              // threads of an owner that write output
  const int frow = tid >> 5, fd = 2 * lane;                    // owner row slot, dims fd, fd + 1
  const int fq_head = h0 * G + rank * RPC + frow;              // the output row's query head
  uint32_t graw = 0;
  if (fin) graw = *reinterpret_cast<const uint32_t*>(qrow + (p.hq + 2 * HKV) * D + fq_head * D + fd);

  const int lo = p.window > 0 ? max(seq - p.window + 1, 0) : 0;
  const int start = lo + rank * CHUNK;
  const int end = min(start + CHUNK, seq);
  const int wstart = start + w * WKEYS;
  const int wend = w < NW ? min(wstart + WKEYS, end) : wstart;
  const int nmb = wend > wstart ? (wend - wstart + MB - 1) / MB : 0;
  const uint32_t kst = smem_u32(smem) + w * WARP_AREA, vst = kst + NBUF * BLK;
  const int crow = lane / NCH, cch = lane % NCH;               // copies: row crow + RPI i, 16-byte chunk cch
  const int pmask = (1 << p.page_shift) - 1;
  int e[NBW][CPL];
  if (w < NW) {
    const int* ptb = p.pt + (int64_t)b * p.pt_stride;
#pragma unroll
    for (int j = 0; j < NBW; ++j)
#pragma unroll
      for (int i = 0; i < CPL; ++i) {
        const int key = wstart + j * MB + crow + RPI * i;
        e[j][i] = key < wend ? __ldg(ptb + (P1 ? key : (key >> p.page_shift))) : -1;
      }
  }
  __syncwarp();                                                // all page-table loads issued here (ptxas would sink them)
  auto issue = [&](int j) {
    if (j < NBW && j < nmb) {
#pragma unroll
      for (int i = 0; i < CPL; ++i) {
        const int r = crow + RPI * i, key = wstart + j * MB + r;
        const uint32_t off = (j % NBUF) * BLK + swz(r, cch * 16);
        if (P1) {                                              // row = entry: base + row * 128 in one IMAD.WIDE.U32
          const uint32_t rr = e[j][i] < 0 ? 0u : (uint32_t)e[j][i];
          uint64_t ka, va;
          asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(ka) : "r"(rr), "r"((uint32_t)(HKV * D)), "l"(reinterpret_cast<uint64_t>(p.kc + h0 * D + cch * 16)));
          asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(va) : "r"(rr), "r"((uint32_t)(HKV * D)), "l"(reinterpret_cast<uint64_t>(p.vc + h0 * D + cch * 16)));
          if (ABL != 2) {
            cp_async16(kst + off, reinterpret_cast<const void*>(ka), e[j][i] >= 0);
            cp_async16(vst + off, reinterpret_cast<const void*>(va), e[j][i] >= 0);
          }
        } else {
          const int64_t row = e[j][i] < 0 ? 0 : ((int64_t)e[j][i] << p.page_shift) + (key & pmask);
          const int64_t src = row * (HKV * D) + h0 * D + cch * 16;
          if (ABL != 2) {
            cp_async16(kst + off, p.kc + src, e[j][i] >= 0);
            cp_async16(vst + off, p.vc + src, e[j][i] >= 0);
          }
        }
      }
    }
    cp_commit();                                               // one group per block (empty past the last)
  };
  if (w < NW) {
#pragma unroll
    for (int j = 0; j < NBUF; ++j) issue(j);
  }
  // The receive barrier once the first copies are out (its init fence no longer delays warp 0's seq_lens load).
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(bar) : "memory");
    if (rank < NOWN) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(RECV_BYTES) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncwarp();
  cluster_arrive_relaxed();                                    // with the init fence: the barrier exists before anyone pushes to it
  TS(1);
  // RoPE table (lane l: frequency l at the token's position), then the queries as FP16 B fragments.
  float cl, sl;
  rope_cs(seq, fl, cl, sl);
  const float2 gate = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw));
  uint32_t qf[HPC][4][2];
  float x[HPC][16];
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh) {
    cvt_raw16(x[hh], xr[hh]);
    norm_rope_t(x[hh], cl, sl, tig);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      qf[hh][k][0] = pack_h2(x[hh][4 * k], x[hh][4 * k + 1]);
      qf[hh][k][1] = pack_h2(x[hh][4 * k + 2], x[hh][4 * k + 3]);
    }
  }
  const float k_scale = *p.k_scale, v_scale = *p.v_scale;
  const float escale = p.qk_scale * k_scale;
  TS(2);

  // Partials: key warp w's in its own (by then idle) K/V area, the aux warp's after them; slot ww at ww * WARP_AREA.
  auto red_slot = [&](int ww) { return reinterpret_cast<float*>(smem + ww * WARP_AREA); };
  if (w < NW) {
    State st;
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      st.m[hh][0] = st.m[hh][1] = -INFINITY;
      st.l[hh][0] = st.l[hh][1] = 0.f;
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) st.o[hh][mt][0] = st.o[hh][mt][1] = st.o[hh][mt][2] = st.o[hh][mt][3] = 0.f;
    }
#pragma unroll
    for (int j = 0; j < NBW; ++j) {
      cp_wait_n(NBUF - 1);                                     // block j's group (NBUF - 1 newer ones may fly)
      __syncwarp();
      if (j == 0) TS(3);
      if (ABL != 1 && j < nmb) {
        if (j == 0) block<true, LONES>(kst + (j % NBUF) * BLK, vst + (j % NBUF) * BLK, qf, lane, min(MB, wend - (wstart + j * MB)), escale, st);
        else block<false, LONES>(kst + (j % NBUF) * BLK, vst + (j % NBUF) * BLK, qf, lane, min(MB, wend - (wstart + j * MB)), escale, st);
      }
      if (j + NBUF < NBW) {
        __syncwarp();                                          // the buffer is read: refill it
        issue(j + NBUF);
      } else {
        cp_commit();
      }
    }
    TS(4);
    // The warp's partial: rows = head hh's query heads 2tig + c, dims 16 mt + 2gid (+1).
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        float lt = st.l[hh][c];
        if (!LONES) {
          lt += __shfl_xor_sync(0xffffffff, lt, 4);
          lt += __shfl_xor_sync(0xffffffff, lt, 8);
          lt += __shfl_xor_sync(0xffffffff, lt, 16);
        }
        float* rp = red_slot(w) + (hh * G + 2 * tig + c) * PART;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) *reinterpret_cast<float2*>(rp + 16 * mt + 2 * gid) = make_float2(st.o[hh][mt][c], st.o[hh][mt][c + 2]);
        if (gid == 0) { rp[D] = st.m[hh][c]; rp[D + 1] = lt; }
      }
  } else if (aux0) {
    // Aux warp of rank 0: store the new keys and values and attend them (one key: p = 1 at its own max).
    const float ki = 1.f / k_scale, vi = 1.f / v_scale;
    const int64_t crw = p.cache_loc[b];
    float kx[HPC][16], vx[HPC][16];
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      cvt_raw16(kx[hh], kr[hh]);
      cvt_raw16(vx[hh], vr[hh]);
      norm_rope_t(kx[hh], cl, sl, tig);
      float* rp = red_slot(NW) + (hh * G + gid) * PART;
      float dot = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t k8 = f32x2_to_e4m3x2(kx[hh][4 * k] * ki, kx[hh][4 * k + 1] * ki) | (f32x2_to_e4m3x2(kx[hh][4 * k + 2] * ki, kx[hh][4 * k + 3] * ki) << 16);
        const uint32_t v8 = f32x2_to_e4m3x2(vx[hh][4 * k] * vi, vx[hh][4 * k + 1] * vi) | (f32x2_to_e4m3x2(vx[hh][4 * k + 2] * vi, vx[hh][4 * k + 3] * vi) << 16);
        if (gid == 0) {
          *reinterpret_cast<uint32_t*>(p.kc + crw * (HKV * D) + (h0 + hh) * D + 16 * k + 4 * tig) = k8;
          *reinterpret_cast<uint32_t*>(p.vc + crw * (HKV * D) + (h0 + hh) * D + 16 * k + 4 * tig) = v8;
        }
        const float2 ka = e4m3x2_to_f2(k8), kb = e4m3x2_to_f2(k8 >> 16);
        const float2 va = e4m3x2_to_f2(v8), vb = e4m3x2_to_f2(v8 >> 16);
        const float2 qa = __half22float2(*reinterpret_cast<const __half2*>(&qf[hh][k][0]));   // the queries as the key warps use them
        const float2 qb = __half22float2(*reinterpret_cast<const __half2*>(&qf[hh][k][1]));
        dot += qa.x * ka.x + qa.y * ka.y + qb.x * kb.x + qb.y * kb.y;
        *reinterpret_cast<float4*>(rp + 16 * k + 4 * tig) = make_float4(va.x, va.y, vb.x, vb.y);
      }
      dot += __shfl_xor_sync(0xffffffff, dot, 1);
      dot += __shfl_xor_sync(0xffffffff, dot, 2);
      if (tig == 0) { rp[D] = dot * escale; rp[D + 1] = 1.f; }
    }
  }
  __syncthreads();
  TS(5);
  // The CTA's partial of row q, dims 2 (idx & 31) (+1), pushed to the row's owner.
  cluster_wait();
  {
    const bool has_aux = rank == 0;
    for (int idx = tid; idx < NR * 16; idx += NT) {           // (row q, dims 4c .. 4c + 3)
      const int q = idx >> 4, c4 = (idx & 15) * 4;
      float mw[NW + 1], lw[NW + 1];
      float4 vw[NW + 1];
#pragma unroll
      for (int ww = 0; ww <= NW; ++ww) {                       // all loads first: one shared-memory round trip
        const float* rp = red_slot(ww) + q * PART;
        const bool ok = ww < NW || has_aux;
        mw[ww] = ok ? rp[D] : -INFINITY;
        lw[ww] = ok ? rp[D + 1] : 0.f;
        vw[ww] = ok ? *reinterpret_cast<const float4*>(rp + c4) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
      float mmax = -INFINITY;
#pragma unroll
      for (int ww = 0; ww <= NW; ++ww) mmax = fmaxf(mmax, mw[ww]);
      const float msafe = mmax == -INFINITY ? 0.f : mmax;
      float lsum = 0.f;
      float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int ww = 0; ww <= NW; ++ww) {
        const float sc = ex2(mw[ww] - msafe);
        lsum += lw[ww] * sc;
        a.x += vw[ww].x * sc; a.y += vw[ww].y * sc; a.z += vw[ww].z * sc; a.w += vw[ww].w * sc;
      }
      const int own = q / RPC;
      const uint32_t dst = smem_u32(smem + OFF_RECV) + ((rank * RPC + q % RPC) * PART) * 4;
      const uint32_t rdst = mapa(dst, own), rbar = mapa(bar, own);
      st_async4(rdst + c4 * 4, a.x, a.y, a.z, a.w, rbar);
      if (c4 == 0) st_async2(rdst + D * 4, mmax, lsum, rbar);
    }
  }
  TS(6);
  if (rank < NOWN) {
    // Owner: wait for the cluster's partials of its rows, merge, normalize, gate, store.
    asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra W;\n}\n"
                 :: "r"(bar) : "memory");
    TS(7);
    if (fin) {
      const float* rv = reinterpret_cast<const float*>(smem + OFF_RECV);
      float mr[C];
#pragma unroll
      for (int c = 0; c < C; ++c) mr[c] = rv[(c * RPC + frow) * PART + D];
      float mmax = -INFINITY;
#pragma unroll
      for (int c = 0; c < C; ++c) mmax = fmaxf(mmax, mr[c]);
      const float msafe = mmax == -INFINITY ? 0.f : mmax;
      float lsum = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
      for (int c = 0; c < C; ++c) {
        const float* rp = rv + (c * RPC + frow) * PART;
        const float sc = ex2(mr[c] - msafe);
        lsum += rp[D + 1] * sc;
        const float2 v = *reinterpret_cast<const float2*>(rp + fd);
        a0 += v.x * sc; a1 += v.y * sc;
      }
      const float inv = lsum > 0.f ? v_scale / lsum : 0.f;
      a0 *= inv; a1 *= inv;
      float ss = a0 * a0 + a1 * a1;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
      const float rr = rsqrtf(ss / D + 1e-5f);
      const __nv_bfloat162 o2 = __floats2bfloat162_rn(a0 * rr / (1.f + __expf(-gate.x)), a1 * rr / (1.f + __expf(-gate.y)));
      *reinterpret_cast<__nv_bfloat162*>(p.out + (int64_t)b * p.hq * D + fq_head * D + fd) = o2;
    }
  }
  TS(8);
  if (FINAL) {
    cluster_arrive();                                          // nobody leaves while pushes may be in flight
    cluster_wait();
  }
  TS(9);
  if (0 && tid == 0) g_se[(b * gridDim.y + blockIdx.y) * C + rank][1] = gtime();
}


void launch(const Params& p, int batch, cudaStream_t stream) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(slide_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(slide_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    if (C > 8) {
      cudaFuncSetAttribute(slide_kernel<0>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
      cudaFuncSetAttribute(slide_kernel<1>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    }
    attr = true;
  }
  dim3 grid((unsigned)C, (unsigned)(HKV / HPC), (unsigned)batch);
  if (p.page_shift == 0) slide_kernel<1><<<grid, NT, SMEM, stream>>>(p);
  else slide_kernel<0><<<grid, NT, SMEM, stream>>>(p);
}
constexpr int window_keys() { return C * CHUNK; }

}  // namespace c0h
namespace c1 {
constexpr int C = 8;                                // CTAs per cluster
constexpr int HPC = 2;                            // KV heads per CTA
constexpr int NW = 4, NT = (NW + 1) * 32;          // key warps, then the aux warp
constexpr int CHUNK = 256;                        // keys per CTA
constexpr int PD = 2;                              // blocks of copies in flight per warp
constexpr int FINAL = 0;                        // end with a cluster barrier
constexpr int ABL = 0;                            // timing ablation: 1 = no attention math, 2 = no copies
constexpr int MINB = 3;                          // CTAs per SM the registers must allow
constexpr int WKEYS = CHUNK / NW, NBW = WKEYS / MB;     // keys and blocks per warp
static_assert(WKEYS % MB == 0 && NBW >= 1, "a warp's keys must be whole 16-key blocks");
constexpr int NBUF = PD < NBW ? PD : NBW;               // block buffers per warp
constexpr int RB = HPC * D;                             // bytes per key row in shared memory
constexpr int BLK = MB * RB;                            // per tensor per block
constexpr int NCH = RB / 16;                            // 16-byte chunks per row = lanes per row in the copies
constexpr int RPI = 32 / NCH;                           // rows per copy instruction
constexpr int CPL = MB / RPI;                           // rows per lane per block
constexpr int WARP_SMEM = 2 * NBUF * BLK;
constexpr int NR = HPC * G;                             // partial rows (query heads) per CTA
constexpr int NOWN = C < NR ? C : NR;                   // owner CTAs: ranks 0 .. NOWN - 1
constexpr int RPC = NR / NOWN;                          // output rows per owner
constexpr int RED_ROWS = NR * PART * 4;                 // a warp's partial rows
constexpr int WARP_AREA = WARP_SMEM > RED_ROWS ? WARP_SMEM : RED_ROWS;   // a key warp's K/V ring, then its partial
constexpr int OFF_RECV = NW * WARP_AREA + RED_ROWS;     // after the aux warp's partial: [C][RPC][PART] floats pushed
constexpr int OFF_BAR = OFF_RECV + C * RPC * PART * 4;
constexpr int SMEM = OFF_BAR + 16;
constexpr uint32_t RECV_BYTES = C * RPC * (D + 2) * 4;  // what the pushes write
static_assert(RPC * 32 <= NT, "an owner needs a warp per output row");

#define TS(k) do { if (0 && tid == 0 && blockIdx.z == 0 && blockIdx.y == 0) g_ts[rank][k] = gtime(); } while (0)
// Chunk c of row r moves so that eight rows of one chunk hit distinct banks: c ^ (r & 7) for 128-byte rows,
// c ^ ((r >> 1) & 3) for 64-byte rows.
__device__ __forceinline__ int swz(int r, int byte) {
  const int c = byte >> 4;
  const int cs = HPC == 2 ? (c ^ (r & 7)) : (c ^ ((r >> 1) & 3));
  return r * RB + (cs << 4) + (byte & 15);
}
struct State {
  float o[HPC][4][4];   // O^T fragments: head, 16-dim tile, (dim 2gid | 2gid+1) x (query head 2tig | 2tig+1)
  float m[HPC][2];      // running max (exponent units) of query heads 2tig, 2tig+1; equal across the column's lanes
  float l[HPC][2];      // this lane's part of the column sums
};

// One 16-key block; keys >= nvalid are masked. kst / vst: the block's K and V tiles ([16][RB]).
// qf: FP16 B fragments of the queries per head and 16-dim k-step, dims permuted as the K fragments come out of
// ldmatrix (k-step s: k 2tig + e <-> dim 16s + 4tig + e, k 2tig + 8 + e <-> dim 16s + 4tig + 2 + e).
// FIRST: the warp's first block (max -inf, sums 0): no lazy-max vote, its max is the block max. LONES: the row sums by an
// MMA against a ones tile.
template <bool FIRST>
__device__ __forceinline__ void block(uint32_t kst, uint32_t vst, const uint32_t (&qf)[HPC][4][2], int lane, int nvalid,
                                      float escale, State& st) {
  constexpr bool LONES = false;
  const int gid = lane >> 2, tig = lane & 3;
  const int mi = lane >> 3, rr = lane & 7, lrow = rr + 8 * (mi & 1);
  uint32_t rk[HPC][2][4], rv[HPC][2][4];            // the block's fragments, all loads first
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) ldsm_x4(rk[hh][kk], kst + swz(lrow, hh * D + (2 * kk + (mi >> 1)) * 16));
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
    for (int mp = 0; mp < 2; ++mp) ldsm_x4_t(rv[hh][mp], vst + swz(lrow, hh * D + (2 * mp + (mi >> 1)) * 16));
  float s[HPC][4];      // S^T: (key gid | gid+8) x (query head 2tig | 2tig+1)
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh) {
    float sp[4][4];     // one accumulator per k-step: four independent MMAs
#pragma unroll
    for (int kk = 0; kk < 2; ++kk)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        uint32_t a[4];
        e4m3x4_to_h2x2(rk[hh][kk][2 * c], a[0], a[2]);
        e4m3x4_to_h2x2(rk[hh][kk][2 * c + 1], a[1], a[3]);
        float* acc = sp[2 * kk + c];
        acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
        mma_f16(acc, a, qf[hh][2 * kk + c][0], qf[hh][2 * kk + c][1]);
      }
#pragma unroll
    for (int e = 0; e < 4; ++e) s[hh][e] = (sp[0][e] + sp[1][e]) + (sp[2][e] + sp[3][e]);
  }
  const bool v0 = gid < nvalid, v1 = gid + 8 < nvalid;
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
    for (int e = 0; e < 4; ++e) s[hh][e] = ((e < 2) ? v0 : v1) ? s[hh][e] * escale : -INFINITY;
  float pp[HPC][4];                                // (mk_c1soft) P: against the running max, before the vote resolves
  if (FIRST) {
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        float bm = fmaxf(s[hh][c], s[hh][c + 2]);
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 4));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 8));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 16));
        st.m[hh][c] = bm;                               // (finite: the first block has a key)
      }
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
      for (int e = 0; e < 4; ++e) pp[hh][e] = ex2(s[hh][e] - st.m[hh][e & 1]);
  } else {
    float tm = -INFINITY;
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float t = s[hh][e] - st.m[hh][e & 1];     // (masked keys -inf)
        tm = fmaxf(tm, t);
        pp[hh][e] = ex2(t);
      }
    if (__any_sync(0xffffffff, tm > THR)) {
      // Raise the columns whose block max exceeds their max by more than 2^THR: the columns' maxima reduced together,
      // the updates without branches (alpha 1 for a column that stays).
      float bm[HPC][2];
#pragma unroll
      for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
        for (int c = 0; c < 2; ++c) bm[hh][c] = fmaxf(s[hh][c], s[hh][c + 2]);
#pragma unroll
      for (int off = 4; off < 32; off <<= 1)
#pragma unroll
        for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
          for (int c = 0; c < 2; ++c) bm[hh][c] = fmaxf(bm[hh][c], __shfl_xor_sync(0xffffffff, bm[hh][c], off));
#pragma unroll
      for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const bool up = bm[hh][c] > st.m[hh][c] + THR;
          const float mn = up ? bm[hh][c] : st.m[hh][c];
          const float alpha = up ? ex2(st.m[hh][c] - mn) : 1.f;
          st.m[hh][c] = mn;
          st.l[hh][c] *= alpha;
#pragma unroll
          for (int mt = 0; mt < 4; ++mt) { st.o[hh][mt][c] *= alpha; st.o[hh][mt][c + 2] *= alpha; }
          pp[hh][c] = ex2(s[hh][c] - mn);
          pp[hh][c + 2] = ex2(s[hh][c + 2] - mn);
        }
    }
  }
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh) {
    const float p0 = pp[hh][0], p1 = pp[hh][1], p2 = pp[hh][2], p3 = pp[hh][3];
    if (!LONES) {
      st.l[hh][0] += p0 + p2;
      st.l[hh][1] += p1 + p3;
    }
    const uint32_t b0 = movm_t(pack_h2(p0, p1)), b1 = movm_t(pack_h2(p2, p3));
#pragma unroll
    for (int mp = 0; mp < 2; ++mp)
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        uint32_t a[4];
        e4m3x4_to_h2x2(prmt(rv[hh][mp][2 * jj], 0x3120), a[0], a[1]);
        e4m3x4_to_h2x2(prmt(rv[hh][mp][2 * jj + 1], 0x3120), a[2], a[3]);
        mma_f16(st.o[hh][2 * mp + jj], a, b0, b1);
      }
    if (LONES) {                                     // ones x P^T: every row holds the column sums
      const uint32_t one[4] = {0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u};
      float lc[4] = {0.f, 0.f, 0.f, 0.f};
      mma_f16(lc, one, b0, b1);
      st.l[hh][0] += lc[0];
      st.l[hh][1] += lc[1];
    }
  }
}

template <int P1>   // 1: pages of one row (the page-table entry is the row)
__global__ void __cluster_dims__(C, 1, 1) __launch_bounds__(NT, MINB) slide_kernel(Params p) {
  extern __shared__ __align__(128) uint8_t smem_dyn[];
  uint32_t sbx_ = smem_u32(smem_dyn);                          // (mk_cepi2 SB) the shared window's base, read once and kept: ptxas
  asm volatile("" : "+r"(sbx_));                               // otherwise re-reads SR_CgaCtaId (~0.1 us) for later shared accesses
  uint8_t* const smem = reinterpret_cast<uint8_t*>(__cvta_shared_to_generic(sbx_));
  const int rank = blockIdx.x, h0 = blockIdx.y * HPC, b = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int gid = lane >> 2, tig = lane & 3;
  const uint32_t bar = smem_u32(smem + OFF_BAR);
  TS(0);
  if (0 && tid == 0) {
    const int ci = (b * gridDim.y + blockIdx.y) * C + rank;
    g_se[ci][0] = gtime();
    unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); g_se[ci][2] = sm;
  }

  // Loads that do not depend on the request's length first: the length, the queries, the new token, the gate.
  const int seq = p.seq_lens[b];
  const __nv_bfloat16* qrow = p.qkv + (int64_t)b * p.qkv_stride;
  // Raw loads only (converted after the copies are issued, so nothing waits on them before the page-table loads).
  uint2 xr[HPC][4];
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh) load_raw16(xr[hh], qrow + ((h0 + hh) * G + gid) * D, tig);
  uint2 kr[HPC][4], vr[HPC][4];
  const bool aux0 = w == NW && rank == 0;
  if (aux0) {
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      load_raw16(kr[hh], qrow + (p.hq + h0 + hh) * D, tig);
      load_raw16(vr[hh], qrow + (p.hq + HKV + h0 + hh) * D, tig);
    }
  }
  const float fl = __ldg(p.inv_freq + lane);                   // (mk_b1x INVP) the table's address from the parameter line
  const bool fin = rank < NOWN && tid < RPC * 32;              // threads of an owner that write output
  const int frow = tid >> 5, fd = 2 * lane;                    // owner row slot, dims fd, fd + 1
  const int fq_head = h0 * G + rank * RPC + frow;              // the output row's query head
  uint32_t graw = 0;
  if (fin) graw = *reinterpret_cast<const uint32_t*>(qrow + (p.hq + 2 * HKV) * D + fq_head * D + fd);

  const int lo = p.window > 0 ? max(seq - p.window + 1, 0) : 0;
  const int start = lo + rank * CHUNK;
  const int end = min(start + CHUNK, seq);
  const int wstart = start + w * WKEYS;
  const int wend = w < NW ? min(wstart + WKEYS, end) : wstart;
  const int nmb = wend > wstart ? (wend - wstart + MB - 1) / MB : 0;
  const uint32_t kst = smem_u32(smem) + w * WARP_AREA, vst = kst + NBUF * BLK;
  const int crow = lane / NCH, cch = lane % NCH;               // copies: row crow + RPI i, 16-byte chunk cch
  const int pmask = (1 << p.page_shift) - 1;
  int e[NBW][CPL];
  if (w < NW) {
    const int* ptb = p.pt + (int64_t)b * p.pt_stride;
#pragma unroll
    for (int j = 0; j < NBW; ++j)
#pragma unroll
      for (int i = 0; i < CPL; ++i) {
        const int key = wstart + j * MB + crow + RPI * i;
        e[j][i] = key < wend ? __ldg(ptb + (P1 ? key : (key >> p.page_shift))) : -1;
      }
  }
  __syncwarp();                                                // all page-table loads issued here (ptxas would sink them)
  auto issue = [&](int j) {
    if (j < NBW && j < nmb) {
#pragma unroll
      for (int i = 0; i < CPL; ++i) {
        const int r = crow + RPI * i, key = wstart + j * MB + r;
        const uint32_t off = (j % NBUF) * BLK + swz(r, cch * 16);
        if (P1) {                                              // row = entry: base + row * 128 in one IMAD.WIDE.U32
          const uint32_t rr = e[j][i] < 0 ? 0u : (uint32_t)e[j][i];
          uint64_t ka, va;
          asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(ka) : "r"(rr), "r"((uint32_t)(HKV * D)), "l"(reinterpret_cast<uint64_t>(p.kc + h0 * D + cch * 16)));
          asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(va) : "r"(rr), "r"((uint32_t)(HKV * D)), "l"(reinterpret_cast<uint64_t>(p.vc + h0 * D + cch * 16)));
          if (ABL != 2) {
            cp_async16(kst + off, reinterpret_cast<const void*>(ka), e[j][i] >= 0);
            cp_async16(vst + off, reinterpret_cast<const void*>(va), e[j][i] >= 0);
          }
        } else {
          const int64_t row = e[j][i] < 0 ? 0 : ((int64_t)e[j][i] << p.page_shift) + (key & pmask);
          const int64_t src = row * (HKV * D) + h0 * D + cch * 16;
          if (ABL != 2) {
            cp_async16(kst + off, p.kc + src, e[j][i] >= 0);
            cp_async16(vst + off, p.vc + src, e[j][i] >= 0);
          }
        }
      }
    }
    cp_commit();                                               // one group per block (empty past the last)
  };
  auto issue_s = [&](int j) {                                  // issue(j) with block j's entries in e[NBUF]
    if (j < NBW && j < nmb) {
#pragma unroll
      for (int i = 0; i < CPL; ++i) {
        const int r = crow + RPI * i, key = wstart + j * MB + r;
        const uint32_t off = (j % NBUF) * BLK + swz(r, cch * 16);
        if (P1) {                                              // row = entry: base + row * 128 in one IMAD.WIDE.U32
          const uint32_t rr = e[NBUF][i] < 0 ? 0u : (uint32_t)e[NBUF][i];
          uint64_t ka, va;
          asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(ka) : "r"(rr), "r"((uint32_t)(HKV * D)), "l"(reinterpret_cast<uint64_t>(p.kc + h0 * D + cch * 16)));
          asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(va) : "r"(rr), "r"((uint32_t)(HKV * D)), "l"(reinterpret_cast<uint64_t>(p.vc + h0 * D + cch * 16)));
          if (ABL != 2) {
            cp_async16(kst + off, reinterpret_cast<const void*>(ka), e[NBUF][i] >= 0);
            cp_async16(vst + off, reinterpret_cast<const void*>(va), e[NBUF][i] >= 0);
          }
        } else {
          const int64_t row = e[NBUF][i] < 0 ? 0 : ((int64_t)e[NBUF][i] << p.page_shift) + (key & pmask);
          const int64_t src = row * (HKV * D) + h0 * D + cch * 16;
          if (ABL != 2) {
            cp_async16(kst + off, p.kc + src, e[NBUF][i] >= 0);
            cp_async16(vst + off, p.vc + src, e[NBUF][i] >= 0);
          }
        }
      }
    }
    cp_commit();                                               // one group per block (empty past the last)
  };
  if (w < NW) {
#pragma unroll
    for (int j = 0; j < NBUF; ++j) issue(j);
  }
  // The receive barrier once the first copies are out (its init fence no longer delays warp 0's seq_lens load); the
  // pushes come after cluster_wait, so it exists before any of them.
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(bar) : "memory");
    if (rank < NOWN) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(RECV_BYTES) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncwarp();
  cluster_arrive_relaxed();                                    // with the init fence: the barrier exists before anyone pushes to it
  TS(1);
  // RoPE table (lane l: frequency l at the token's position), then the queries as FP16 B fragments.
  float cl, sl;
  rope_cs(seq, fl, cl, sl);
  const float2 gate = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw));
  uint32_t qf[HPC][4][2];
  float x[HPC][16];
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh) {
    cvt_raw16(x[hh], xr[hh]);
    norm_rope_t(x[hh], cl, sl, tig);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      qf[hh][k][0] = pack_h2(x[hh][4 * k], x[hh][4 * k + 1]);
      qf[hh][k][1] = pack_h2(x[hh][4 * k + 2], x[hh][4 * k + 3]);
    }
  }
  const float k_scale = *p.k_scale, v_scale = *p.v_scale;
  const float escale = p.qk_scale * k_scale;
  TS(2);

  // Partials: key warp w's in its own (by then idle) K/V area, the aux warp's after them; slot ww at ww * WARP_AREA.
  auto red_slot = [&](int ww) { return reinterpret_cast<float*>(smem + ww * WARP_AREA); };
  if (w < NW) {
    State st;
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      st.m[hh][0] = st.m[hh][1] = -INFINITY;
      st.l[hh][0] = st.l[hh][1] = 0.f;
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) st.o[hh][mt][0] = st.o[hh][mt][1] = st.o[hh][mt][2] = st.o[hh][mt][3] = 0.f;
    }
    // Block 0 peeled (its first-block shortcut), then one copy of the steady block in a rolled loop: a smaller kernel
    // (cold code is fetched per call); the page-table entries of the refills shift down one block per step.
    cp_wait_n(NBUF - 1);
    __syncwarp();
    TS(3);
    if (ABL != 1 && 0 < nmb) block<true>(kst, vst, qf, lane, min(MB, wend - wstart), escale, st);
    if (NBUF < NBW) { __syncwarp(); issue(NBUF); } else cp_commit();
#pragma unroll 1
    for (int j = 1; j < NBW; ++j) {
#pragma unroll
      for (int q = 0; q + 1 < NBW; ++q)
#pragma unroll
        for (int i = 0; i < CPL; ++i) e[q][i] = e[q + 1][i];   // e[NBUF] now holds block j + NBUF - 1 ... + 1's entries
      cp_wait_n(NBUF - 1);
      __syncwarp();
      if (ABL != 1 && j < nmb)
        block<false>(kst + (j % NBUF) * BLK, vst + (j % NBUF) * BLK, qf, lane, min(MB, wend - (wstart + j * MB)), escale, st);
      if (j + NBUF < NBW) { __syncwarp(); issue_s(j + NBUF); } else cp_commit();
    }
    TS(4);
    // The warp's partial: rows = head hh's query heads 2tig + c, dims 16 mt + 2gid (+1).
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        float lt = st.l[hh][c];
        lt += __shfl_xor_sync(0xffffffff, lt, 4);
        lt += __shfl_xor_sync(0xffffffff, lt, 8);
        lt += __shfl_xor_sync(0xffffffff, lt, 16);
        float* rp = red_slot(w) + (hh * G + 2 * tig + c) * PART;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) *reinterpret_cast<float2*>(rp + 16 * mt + 2 * gid) = make_float2(st.o[hh][mt][c], st.o[hh][mt][c + 2]);
        if (gid == 0) { rp[D] = st.m[hh][c]; rp[D + 1] = lt; }
      }
  } else if (aux0) {
    // Aux warp of rank 0: store the new keys and values and attend them (one key: p = 1 at its own max).
    const float ki = 1.f / k_scale, vi = 1.f / v_scale;
    const int64_t crw = p.cache_loc[b];
    float kx[HPC][16], vx[HPC][16];
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      cvt_raw16(kx[hh], kr[hh]);
      cvt_raw16(vx[hh], vr[hh]);
      norm_rope_t(kx[hh], cl, sl, tig);
      float* rp = red_slot(NW) + (hh * G + gid) * PART;
      float dot = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t k8 = f32x2_to_e4m3x2(kx[hh][4 * k] * ki, kx[hh][4 * k + 1] * ki) | (f32x2_to_e4m3x2(kx[hh][4 * k + 2] * ki, kx[hh][4 * k + 3] * ki) << 16);
        const uint32_t v8 = f32x2_to_e4m3x2(vx[hh][4 * k] * vi, vx[hh][4 * k + 1] * vi) | (f32x2_to_e4m3x2(vx[hh][4 * k + 2] * vi, vx[hh][4 * k + 3] * vi) << 16);
        if (gid == 0) {
          *reinterpret_cast<uint32_t*>(p.kc + crw * (HKV * D) + (h0 + hh) * D + 16 * k + 4 * tig) = k8;
          *reinterpret_cast<uint32_t*>(p.vc + crw * (HKV * D) + (h0 + hh) * D + 16 * k + 4 * tig) = v8;
        }
        const float2 ka = e4m3x2_to_f2(k8), kb = e4m3x2_to_f2(k8 >> 16);
        const float2 va = e4m3x2_to_f2(v8), vb = e4m3x2_to_f2(v8 >> 16);
        const float2 qa = __half22float2(*reinterpret_cast<const __half2*>(&qf[hh][k][0]));   // the queries as the key warps use them
        const float2 qb = __half22float2(*reinterpret_cast<const __half2*>(&qf[hh][k][1]));
        dot += qa.x * ka.x + qa.y * ka.y + qb.x * kb.x + qb.y * kb.y;
        *reinterpret_cast<float4*>(rp + 16 * k + 4 * tig) = make_float4(va.x, va.y, vb.x, vb.y);
      }
      dot += __shfl_xor_sync(0xffffffff, dot, 1);
      dot += __shfl_xor_sync(0xffffffff, dot, 2);
      if (tig == 0) { rp[D] = dot * escale; rp[D + 1] = 1.f; }
    }
  }
  __syncthreads();
  TS(5);
  // The CTA's partial of row q, dims 2 (idx & 31) (+1), pushed to the row's owner.
  cluster_wait();
  {
    const bool has_aux = rank == 0;
    for (int idx = tid; idx < NR * 16; idx += NT) {           // (row q, dims 4c .. 4c + 3)
      const int q = idx >> 4, c4 = (idx & 15) * 4;
      float mw[NW + 1], lw[NW + 1];
      float4 vw[NW + 1];
#pragma unroll
      for (int ww = 0; ww <= NW; ++ww) {                       // all loads first: one shared-memory round trip
        const float* rp = red_slot(ww) + q * PART;
        const bool ok = ww < NW || has_aux;
        mw[ww] = ok ? rp[D] : -INFINITY;
        lw[ww] = ok ? rp[D + 1] : 0.f;
        vw[ww] = ok ? *reinterpret_cast<const float4*>(rp + c4) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
      float mmax = -INFINITY;
#pragma unroll
      for (int ww = 0; ww <= NW; ++ww) mmax = fmaxf(mmax, mw[ww]);
      const float msafe = mmax == -INFINITY ? 0.f : mmax;
      float lsum = 0.f;
      float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int ww = 0; ww <= NW; ++ww) {
        const float sc = ex2(mw[ww] - msafe);
        lsum += lw[ww] * sc;
        a.x += vw[ww].x * sc; a.y += vw[ww].y * sc; a.z += vw[ww].z * sc; a.w += vw[ww].w * sc;
      }
      const int own = q / RPC;
      const uint32_t dst = smem_u32(smem + OFF_RECV) + ((rank * RPC + q % RPC) * PART) * 4;
      const uint32_t rdst = mapa(dst, own), rbar = mapa(bar, own);
      st_async4(rdst + c4 * 4, a.x, a.y, a.z, a.w, rbar);
      if (c4 == 0) st_async2(rdst + D * 4, mmax, lsum, rbar);
    }
  }
  TS(6);
  if (rank < NOWN) {
    // Owner: wait for the cluster's partials of its rows, merge, normalize, gate, store.
    asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra W;\n}\n"
                 :: "r"(bar) : "memory");
    TS(7);
    if (fin) {
      const float* rv = reinterpret_cast<const float*>(smem + OFF_RECV);
      float mr[C];
#pragma unroll
      for (int c = 0; c < C; ++c) mr[c] = rv[(c * RPC + frow) * PART + D];
      float mmax = -INFINITY;
#pragma unroll
      for (int c = 0; c < C; ++c) mmax = fmaxf(mmax, mr[c]);
      const float msafe = mmax == -INFINITY ? 0.f : mmax;
      float lsum = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
      for (int c = 0; c < C; ++c) {
        const float* rp = rv + (c * RPC + frow) * PART;
        const float sc = ex2(mr[c] - msafe);
        lsum += rp[D + 1] * sc;
        const float2 v = *reinterpret_cast<const float2*>(rp + fd);
        a0 += v.x * sc; a1 += v.y * sc;
      }
      const float inv = lsum > 0.f ? v_scale / lsum : 0.f;
      a0 *= inv; a1 *= inv;
      float ss = a0 * a0 + a1 * a1;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
      const float rr = rsqrtf(ss / D + 1e-5f);
      const __nv_bfloat162 o2 = __floats2bfloat162_rn(a0 * rr / (1.f + __expf(-gate.x)), a1 * rr / (1.f + __expf(-gate.y)));
      *reinterpret_cast<__nv_bfloat162*>(p.out + (int64_t)b * p.hq * D + fq_head * D + fd) = o2;
    }
  }
  TS(8);
  if (FINAL) {
    cluster_arrive();                                          // nobody leaves while pushes may be in flight
    cluster_wait();
  }
  TS(9);
  if (0 && tid == 0) g_se[(b * gridDim.y + blockIdx.y) * C + rank][1] = gtime();
}


void launch(const Params& p, int batch, cudaStream_t stream) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(slide_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(slide_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    if (C > 8) {
      cudaFuncSetAttribute(slide_kernel<0>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
      cudaFuncSetAttribute(slide_kernel<1>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    }
    attr = true;
  }
  dim3 grid((unsigned)C, (unsigned)(HKV / HPC), (unsigned)batch);
  if (p.page_shift == 0) slide_kernel<1><<<grid, NT, SMEM, stream>>>(p);
  else slide_kernel<0><<<grid, NT, SMEM, stream>>>(p);
}
constexpr int window_keys() { return C * CHUNK; }

}  // namespace c1
namespace c1q {   // (mk_c1q) c1 on 4-CTA clusters: decode batches past every kernel's one wave
constexpr int C = 4;                                // CTAs per cluster
constexpr int HPC = 2;                            // KV heads per CTA
constexpr int NW = 4, NT = (NW + 1) * 32;          // key warps, then the aux warp
constexpr int CHUNK = 512;                        // keys per CTA
constexpr int PD = 4;                              // blocks of copies in flight per warp
constexpr int FINAL = 0;                        // end with a cluster barrier
constexpr int ABL = 0;                            // timing ablation: 1 = no attention math, 2 = no copies
constexpr int MINB = 3;                          // CTAs per SM the registers must allow
constexpr int WKEYS = CHUNK / NW, NBW = WKEYS / MB;     // keys and blocks per warp
static_assert(WKEYS % MB == 0 && NBW >= 1, "a warp's keys must be whole 16-key blocks");
constexpr int NBUF = PD < NBW ? PD : NBW;               // block buffers per warp
constexpr int RB = HPC * D;                             // bytes per key row in shared memory
constexpr int BLK = MB * RB;                            // per tensor per block
constexpr int NCH = RB / 16;                            // 16-byte chunks per row = lanes per row in the copies
constexpr int RPI = 32 / NCH;                           // rows per copy instruction
constexpr int CPL = MB / RPI;                           // rows per lane per block
constexpr int WARP_SMEM = 2 * NBUF * BLK;
constexpr int NR = HPC * G;                             // partial rows (query heads) per CTA
constexpr int own_count() { int n = C < NR ? C : NR; while (NR % n) --n; return n; }
constexpr int NOWN = own_count();                      // owner CTAs: ranks 0 .. NOWN - 1 (mk_c1q: NOWN divides NR)
constexpr int RPC = NR / NOWN;                          // output rows per owner
constexpr int RED_ROWS = NR * PART * 4;                 // a warp's partial rows
constexpr int WARP_AREA = WARP_SMEM > RED_ROWS ? WARP_SMEM : RED_ROWS;   // a key warp's K/V ring, then its partial
constexpr int OFF_RECV = NW * WARP_AREA + RED_ROWS;     // after the aux warp's partial: [C][RPC][PART] floats pushed
constexpr int OFF_BAR = OFF_RECV + C * RPC * PART * 4;
constexpr int SMEM = OFF_BAR + 16;
constexpr uint32_t RECV_BYTES = C * RPC * (D + 2) * 4;  // what the pushes write
static_assert(RPC * 32 <= NT, "an owner needs a warp per output row");
static_assert(NOWN * RPC == NR, "every row has an owner");

#define TS(k) do { if (0 && tid == 0 && blockIdx.z == 0 && blockIdx.y == 0) g_ts[rank][k] = gtime(); } while (0)
// Chunk c of row r moves so that eight rows of one chunk hit distinct banks: c ^ (r & 7) for 128-byte rows,
// c ^ ((r >> 1) & 3) for 64-byte rows.
__device__ __forceinline__ int swz(int r, int byte) {
  const int c = byte >> 4;
  const int cs = HPC == 2 ? (c ^ (r & 7)) : (c ^ ((r >> 1) & 3));
  return r * RB + (cs << 4) + (byte & 15);
}
struct State {
  float o[HPC][4][4];   // O^T fragments: head, 16-dim tile, (dim 2gid | 2gid+1) x (query head 2tig | 2tig+1)
  float m[HPC][2];      // running max (exponent units) of query heads 2tig, 2tig+1; equal across the column's lanes
  float l[HPC][2];      // this lane's part of the column sums
};

// One 16-key block; keys >= nvalid are masked. kst / vst: the block's K and V tiles ([16][RB]).
// qf: FP16 B fragments of the queries per head and 16-dim k-step, dims permuted as the K fragments come out of
// ldmatrix (k-step s: k 2tig + e <-> dim 16s + 4tig + e, k 2tig + 8 + e <-> dim 16s + 4tig + 2 + e).
// FIRST: the warp's first block (max -inf, sums 0): no lazy-max vote, its max is the block max. LONES: the row sums by an
// MMA against a ones tile.
template <bool FIRST>
__device__ __forceinline__ void block(uint32_t kst, uint32_t vst, const uint32_t (&qf)[HPC][4][2], int lane, int nvalid,
                                      float escale, State& st) {
  constexpr bool LONES = false;
  const int gid = lane >> 2, tig = lane & 3;
  const int mi = lane >> 3, rr = lane & 7, lrow = rr + 8 * (mi & 1);
  uint32_t rk[HPC][2][4], rv[HPC][2][4];            // the block's fragments, all loads first
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) ldsm_x4(rk[hh][kk], kst + swz(lrow, hh * D + (2 * kk + (mi >> 1)) * 16));
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
    for (int mp = 0; mp < 2; ++mp) ldsm_x4_t(rv[hh][mp], vst + swz(lrow, hh * D + (2 * mp + (mi >> 1)) * 16));
  float s[HPC][4];      // S^T: (key gid | gid+8) x (query head 2tig | 2tig+1)
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh) {
    float sp[4][4];     // one accumulator per k-step: four independent MMAs
#pragma unroll
    for (int kk = 0; kk < 2; ++kk)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        uint32_t a[4];
        e4m3x4_to_h2x2(rk[hh][kk][2 * c], a[0], a[2]);
        e4m3x4_to_h2x2(rk[hh][kk][2 * c + 1], a[1], a[3]);
        float* acc = sp[2 * kk + c];
        acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
        mma_f16(acc, a, qf[hh][2 * kk + c][0], qf[hh][2 * kk + c][1]);
      }
#pragma unroll
    for (int e = 0; e < 4; ++e) s[hh][e] = (sp[0][e] + sp[1][e]) + (sp[2][e] + sp[3][e]);
  }
  const bool v0 = gid < nvalid, v1 = gid + 8 < nvalid;
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
    for (int e = 0; e < 4; ++e) s[hh][e] = ((e < 2) ? v0 : v1) ? s[hh][e] * escale : -INFINITY;
  float pp[HPC][4];                                // (mk_c1soft) P: against the running max, before the vote resolves
  if (FIRST) {
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        float bm = fmaxf(s[hh][c], s[hh][c + 2]);
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 4));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 8));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 16));
        st.m[hh][c] = bm;                               // (finite: the first block has a key)
      }
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
      for (int e = 0; e < 4; ++e) pp[hh][e] = ex2(s[hh][e] - st.m[hh][e & 1]);
  } else {
    float tm = -INFINITY;
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float t = s[hh][e] - st.m[hh][e & 1];     // (masked keys -inf)
        tm = fmaxf(tm, t);
        pp[hh][e] = ex2(t);
      }
    if (__any_sync(0xffffffff, tm > THR)) {
      // Raise the columns whose block max exceeds their max by more than 2^THR: the columns' maxima reduced together,
      // the updates without branches (alpha 1 for a column that stays).
      float bm[HPC][2];
#pragma unroll
      for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
        for (int c = 0; c < 2; ++c) bm[hh][c] = fmaxf(s[hh][c], s[hh][c + 2]);
#pragma unroll
      for (int off = 4; off < 32; off <<= 1)
#pragma unroll
        for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
          for (int c = 0; c < 2; ++c) bm[hh][c] = fmaxf(bm[hh][c], __shfl_xor_sync(0xffffffff, bm[hh][c], off));
#pragma unroll
      for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const bool up = bm[hh][c] > st.m[hh][c] + THR;
          const float mn = up ? bm[hh][c] : st.m[hh][c];
          const float alpha = up ? ex2(st.m[hh][c] - mn) : 1.f;
          st.m[hh][c] = mn;
          st.l[hh][c] *= alpha;
#pragma unroll
          for (int mt = 0; mt < 4; ++mt) { st.o[hh][mt][c] *= alpha; st.o[hh][mt][c + 2] *= alpha; }
          pp[hh][c] = ex2(s[hh][c] - mn);
          pp[hh][c + 2] = ex2(s[hh][c + 2] - mn);
        }
    }
  }
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh) {
    const float p0 = pp[hh][0], p1 = pp[hh][1], p2 = pp[hh][2], p3 = pp[hh][3];
    if (!LONES) {
      st.l[hh][0] += p0 + p2;
      st.l[hh][1] += p1 + p3;
    }
    const uint32_t b0 = movm_t(pack_h2(p0, p1)), b1 = movm_t(pack_h2(p2, p3));
#pragma unroll
    for (int mp = 0; mp < 2; ++mp)
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        uint32_t a[4];
        e4m3x4_to_h2x2(prmt(rv[hh][mp][2 * jj], 0x3120), a[0], a[1]);
        e4m3x4_to_h2x2(prmt(rv[hh][mp][2 * jj + 1], 0x3120), a[2], a[3]);
        mma_f16(st.o[hh][2 * mp + jj], a, b0, b1);
      }
    if (LONES) {                                     // ones x P^T: every row holds the column sums
      const uint32_t one[4] = {0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u};
      float lc[4] = {0.f, 0.f, 0.f, 0.f};
      mma_f16(lc, one, b0, b1);
      st.l[hh][0] += lc[0];
      st.l[hh][1] += lc[1];
    }
  }
}

template <int P1>   // 1: pages of one row (the page-table entry is the row)
__global__ void __cluster_dims__(C, 1, 1) __launch_bounds__(NT, MINB) slide_kernel(Params p) {
  extern __shared__ __align__(128) uint8_t smem_dyn[];
  uint32_t sbx_ = smem_u32(smem_dyn);                          // (mk_cepi2 SB) the shared window's base, read once and kept: ptxas
  asm volatile("" : "+r"(sbx_));                               // otherwise re-reads SR_CgaCtaId (~0.1 us) for later shared accesses
  uint8_t* const smem = reinterpret_cast<uint8_t*>(__cvta_shared_to_generic(sbx_));
  const int rank = blockIdx.x, h0 = blockIdx.y * HPC, b = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int gid = lane >> 2, tig = lane & 3;
  const uint32_t bar = smem_u32(smem + OFF_BAR);
  TS(0);
  if (0 && tid == 0) {
    const int ci = (b * gridDim.y + blockIdx.y) * C + rank;
    g_se[ci][0] = gtime();
    unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); g_se[ci][2] = sm;
  }

  // Loads that do not depend on the request's length first: the length, the queries, the new token, the gate.
  const int seq = p.seq_lens[b];
  const __nv_bfloat16* qrow = p.qkv + (int64_t)b * p.qkv_stride;
  // Raw loads only (converted after the copies are issued, so nothing waits on them before the page-table loads).
  uint2 xr[HPC][4];
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh) load_raw16(xr[hh], qrow + ((h0 + hh) * G + gid) * D, tig);
  uint2 kr[HPC][4], vr[HPC][4];
  const bool aux0 = w == NW && rank == 0;
  if (aux0) {
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      load_raw16(kr[hh], qrow + (p.hq + h0 + hh) * D, tig);
      load_raw16(vr[hh], qrow + (p.hq + HKV + h0 + hh) * D, tig);
    }
  }
  const float fl = __ldg(p.inv_freq + lane);                   // (mk_b1x INVP) the table's address from the parameter line
  const bool fin = rank < NOWN && tid < RPC * 32;              // threads of an owner that write output
  const int frow = tid >> 5, fd = 2 * lane;                    // owner row slot, dims fd, fd + 1
  const int fq_head = h0 * G + rank * RPC + frow;              // the output row's query head
  uint32_t graw = 0;
  if (fin) graw = *reinterpret_cast<const uint32_t*>(qrow + (p.hq + 2 * HKV) * D + fq_head * D + fd);

  const int lo = p.window > 0 ? max(seq - p.window + 1, 0) : 0;
  const int start = lo + rank * CHUNK;
  const int end = min(start + CHUNK, seq);
  const int wstart = start + w * WKEYS;
  const int wend = w < NW ? min(wstart + WKEYS, end) : wstart;
  const int nmb = wend > wstart ? (wend - wstart + MB - 1) / MB : 0;
  const uint32_t kst = smem_u32(smem) + w * WARP_AREA, vst = kst + NBUF * BLK;
  const int crow = lane / NCH, cch = lane % NCH;               // copies: row crow + RPI i, 16-byte chunk cch
  const int pmask = (1 << p.page_shift) - 1;
  int e[NBW][CPL];
  if (w < NW) {
    const int* ptb = p.pt + (int64_t)b * p.pt_stride;
#pragma unroll
    for (int j = 0; j < NBW; ++j)
#pragma unroll
      for (int i = 0; i < CPL; ++i) {
        const int key = wstart + j * MB + crow + RPI * i;
        e[j][i] = key < wend ? __ldg(ptb + (P1 ? key : (key >> p.page_shift))) : -1;
      }
  }
  __syncwarp();                                                // all page-table loads issued here (ptxas would sink them)
  auto issue = [&](int j) {
    if (j < NBW && j < nmb) {
#pragma unroll
      for (int i = 0; i < CPL; ++i) {
        const int r = crow + RPI * i, key = wstart + j * MB + r;
        const uint32_t off = (j % NBUF) * BLK + swz(r, cch * 16);
        if (P1) {                                              // row = entry: base + row * 128 in one IMAD.WIDE.U32
          const uint32_t rr = e[j][i] < 0 ? 0u : (uint32_t)e[j][i];
          uint64_t ka, va;
          asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(ka) : "r"(rr), "r"((uint32_t)(HKV * D)), "l"(reinterpret_cast<uint64_t>(p.kc + h0 * D + cch * 16)));
          asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(va) : "r"(rr), "r"((uint32_t)(HKV * D)), "l"(reinterpret_cast<uint64_t>(p.vc + h0 * D + cch * 16)));
          if (ABL != 2) {
            cp_async16(kst + off, reinterpret_cast<const void*>(ka), e[j][i] >= 0);
            cp_async16(vst + off, reinterpret_cast<const void*>(va), e[j][i] >= 0);
          }
        } else {
          const int64_t row = e[j][i] < 0 ? 0 : ((int64_t)e[j][i] << p.page_shift) + (key & pmask);
          const int64_t src = row * (HKV * D) + h0 * D + cch * 16;
          if (ABL != 2) {
            cp_async16(kst + off, p.kc + src, e[j][i] >= 0);
            cp_async16(vst + off, p.vc + src, e[j][i] >= 0);
          }
        }
      }
    }
    cp_commit();                                               // one group per block (empty past the last)
  };
  auto issue_s = [&](int j) {                                  // issue(j) with block j's entries in e[NBUF]
    if (j < NBW && j < nmb) {
#pragma unroll
      for (int i = 0; i < CPL; ++i) {
        const int r = crow + RPI * i, key = wstart + j * MB + r;
        const uint32_t off = (j % NBUF) * BLK + swz(r, cch * 16);
        if (P1) {                                              // row = entry: base + row * 128 in one IMAD.WIDE.U32
          const uint32_t rr = e[NBUF][i] < 0 ? 0u : (uint32_t)e[NBUF][i];
          uint64_t ka, va;
          asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(ka) : "r"(rr), "r"((uint32_t)(HKV * D)), "l"(reinterpret_cast<uint64_t>(p.kc + h0 * D + cch * 16)));
          asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(va) : "r"(rr), "r"((uint32_t)(HKV * D)), "l"(reinterpret_cast<uint64_t>(p.vc + h0 * D + cch * 16)));
          if (ABL != 2) {
            cp_async16(kst + off, reinterpret_cast<const void*>(ka), e[NBUF][i] >= 0);
            cp_async16(vst + off, reinterpret_cast<const void*>(va), e[NBUF][i] >= 0);
          }
        } else {
          const int64_t row = e[NBUF][i] < 0 ? 0 : ((int64_t)e[NBUF][i] << p.page_shift) + (key & pmask);
          const int64_t src = row * (HKV * D) + h0 * D + cch * 16;
          if (ABL != 2) {
            cp_async16(kst + off, p.kc + src, e[NBUF][i] >= 0);
            cp_async16(vst + off, p.vc + src, e[NBUF][i] >= 0);
          }
        }
      }
    }
    cp_commit();                                               // one group per block (empty past the last)
  };
  if (w < NW) {
#pragma unroll
    for (int j = 0; j < NBUF; ++j) issue(j);
  }
  // The receive barrier once the first copies are out (its init fence no longer delays warp 0's seq_lens load); the
  // pushes come after cluster_wait, so it exists before any of them.
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(bar) : "memory");
    if (rank < NOWN) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(RECV_BYTES) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncwarp();
  cluster_arrive_relaxed();                                    // with the init fence: the barrier exists before anyone pushes to it
  TS(1);
  // RoPE table (lane l: frequency l at the token's position), then the queries as FP16 B fragments.
  float cl, sl;
  rope_cs(seq, fl, cl, sl);
  const float2 gate = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw));
  uint32_t qf[HPC][4][2];
  float x[HPC][16];
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh) {
    cvt_raw16(x[hh], xr[hh]);
    norm_rope_t(x[hh], cl, sl, tig);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      qf[hh][k][0] = pack_h2(x[hh][4 * k], x[hh][4 * k + 1]);
      qf[hh][k][1] = pack_h2(x[hh][4 * k + 2], x[hh][4 * k + 3]);
    }
  }
  const float k_scale = *p.k_scale, v_scale = *p.v_scale;
  const float escale = p.qk_scale * k_scale;
  TS(2);

  // Partials: key warp w's in its own (by then idle) K/V area, the aux warp's after them; slot ww at ww * WARP_AREA.
  auto red_slot = [&](int ww) { return reinterpret_cast<float*>(smem + ww * WARP_AREA); };
  if (w < NW) {
    State st;
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      st.m[hh][0] = st.m[hh][1] = -INFINITY;
      st.l[hh][0] = st.l[hh][1] = 0.f;
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) st.o[hh][mt][0] = st.o[hh][mt][1] = st.o[hh][mt][2] = st.o[hh][mt][3] = 0.f;
    }
    // Block 0 peeled (its first-block shortcut), then one copy of the steady block in a rolled loop: a smaller kernel
    // (cold code is fetched per call); the page-table entries of the refills shift down one block per step.
    cp_wait_n(NBUF - 1);
    __syncwarp();
    TS(3);
    if (ABL != 1 && 0 < nmb) block<true>(kst, vst, qf, lane, min(MB, wend - wstart), escale, st);
    if (NBUF < NBW) { __syncwarp(); issue(NBUF); } else cp_commit();
#pragma unroll 1
    for (int j = 1; j < NBW; ++j) {
#pragma unroll
      for (int q = 0; q + 1 < NBW; ++q)
#pragma unroll
        for (int i = 0; i < CPL; ++i) e[q][i] = e[q + 1][i];   // e[NBUF] now holds block j + NBUF - 1 ... + 1's entries
      cp_wait_n(NBUF - 1);
      __syncwarp();
      if (ABL != 1 && j < nmb)
        block<false>(kst + (j % NBUF) * BLK, vst + (j % NBUF) * BLK, qf, lane, min(MB, wend - (wstart + j * MB)), escale, st);
      if (j + NBUF < NBW) { __syncwarp(); issue_s(j + NBUF); } else cp_commit();
    }
    TS(4);
    // The warp's partial: rows = head hh's query heads 2tig + c, dims 16 mt + 2gid (+1).
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        float lt = st.l[hh][c];
        lt += __shfl_xor_sync(0xffffffff, lt, 4);
        lt += __shfl_xor_sync(0xffffffff, lt, 8);
        lt += __shfl_xor_sync(0xffffffff, lt, 16);
        float* rp = red_slot(w) + (hh * G + 2 * tig + c) * PART;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) *reinterpret_cast<float2*>(rp + 16 * mt + 2 * gid) = make_float2(st.o[hh][mt][c], st.o[hh][mt][c + 2]);
        if (gid == 0) { rp[D] = st.m[hh][c]; rp[D + 1] = lt; }
      }
  } else if (aux0) {
    // Aux warp of rank 0: store the new keys and values and attend them (one key: p = 1 at its own max).
    const float ki = 1.f / k_scale, vi = 1.f / v_scale;
    const int64_t crw = p.cache_loc[b];
    float kx[HPC][16], vx[HPC][16];
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      cvt_raw16(kx[hh], kr[hh]);
      cvt_raw16(vx[hh], vr[hh]);
      norm_rope_t(kx[hh], cl, sl, tig);
      float* rp = red_slot(NW) + (hh * G + gid) * PART;
      float dot = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t k8 = f32x2_to_e4m3x2(kx[hh][4 * k] * ki, kx[hh][4 * k + 1] * ki) | (f32x2_to_e4m3x2(kx[hh][4 * k + 2] * ki, kx[hh][4 * k + 3] * ki) << 16);
        const uint32_t v8 = f32x2_to_e4m3x2(vx[hh][4 * k] * vi, vx[hh][4 * k + 1] * vi) | (f32x2_to_e4m3x2(vx[hh][4 * k + 2] * vi, vx[hh][4 * k + 3] * vi) << 16);
        if (gid == 0) {
          *reinterpret_cast<uint32_t*>(p.kc + crw * (HKV * D) + (h0 + hh) * D + 16 * k + 4 * tig) = k8;
          *reinterpret_cast<uint32_t*>(p.vc + crw * (HKV * D) + (h0 + hh) * D + 16 * k + 4 * tig) = v8;
        }
        const float2 ka = e4m3x2_to_f2(k8), kb = e4m3x2_to_f2(k8 >> 16);
        const float2 va = e4m3x2_to_f2(v8), vb = e4m3x2_to_f2(v8 >> 16);
        const float2 qa = __half22float2(*reinterpret_cast<const __half2*>(&qf[hh][k][0]));   // the queries as the key warps use them
        const float2 qb = __half22float2(*reinterpret_cast<const __half2*>(&qf[hh][k][1]));
        dot += qa.x * ka.x + qa.y * ka.y + qb.x * kb.x + qb.y * kb.y;
        *reinterpret_cast<float4*>(rp + 16 * k + 4 * tig) = make_float4(va.x, va.y, vb.x, vb.y);
      }
      dot += __shfl_xor_sync(0xffffffff, dot, 1);
      dot += __shfl_xor_sync(0xffffffff, dot, 2);
      if (tig == 0) { rp[D] = dot * escale; rp[D + 1] = 1.f; }
    }
  }
  __syncthreads();
  TS(5);
  // The CTA's partial of row q, dims 2 (idx & 31) (+1), pushed to the row's owner.
  cluster_wait();
  {
    const bool has_aux = rank == 0;
    for (int idx = tid; idx < NR * 16; idx += NT) {           // (row q, dims 4c .. 4c + 3)
      const int q = idx >> 4, c4 = (idx & 15) * 4;
      float mw[NW + 1], lw[NW + 1];
      float4 vw[NW + 1];
#pragma unroll
      for (int ww = 0; ww <= NW; ++ww) {                       // all loads first: one shared-memory round trip
        const float* rp = red_slot(ww) + q * PART;
        const bool ok = ww < NW || has_aux;
        mw[ww] = ok ? rp[D] : -INFINITY;
        lw[ww] = ok ? rp[D + 1] : 0.f;
        vw[ww] = ok ? *reinterpret_cast<const float4*>(rp + c4) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
      float mmax = -INFINITY;
#pragma unroll
      for (int ww = 0; ww <= NW; ++ww) mmax = fmaxf(mmax, mw[ww]);
      const float msafe = mmax == -INFINITY ? 0.f : mmax;
      float lsum = 0.f;
      float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int ww = 0; ww <= NW; ++ww) {
        const float sc = ex2(mw[ww] - msafe);
        lsum += lw[ww] * sc;
        a.x += vw[ww].x * sc; a.y += vw[ww].y * sc; a.z += vw[ww].z * sc; a.w += vw[ww].w * sc;
      }
      const int own = q / RPC;
      const uint32_t dst = smem_u32(smem + OFF_RECV) + ((rank * RPC + q % RPC) * PART) * 4;
      const uint32_t rdst = mapa(dst, own), rbar = mapa(bar, own);
      st_async4(rdst + c4 * 4, a.x, a.y, a.z, a.w, rbar);
      if (c4 == 0) st_async2(rdst + D * 4, mmax, lsum, rbar);
    }
  }
  TS(6);
  if (rank < NOWN) {
    // Owner: wait for the cluster's partials of its rows, merge, normalize, gate, store.
    asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra W;\n}\n"
                 :: "r"(bar) : "memory");
    TS(7);
    if (fin) {
      const float* rv = reinterpret_cast<const float*>(smem + OFF_RECV);
      float mr[C];
#pragma unroll
      for (int c = 0; c < C; ++c) mr[c] = rv[(c * RPC + frow) * PART + D];
      float mmax = -INFINITY;
#pragma unroll
      for (int c = 0; c < C; ++c) mmax = fmaxf(mmax, mr[c]);
      const float msafe = mmax == -INFINITY ? 0.f : mmax;
      float lsum = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
      for (int c = 0; c < C; ++c) {
        const float* rp = rv + (c * RPC + frow) * PART;
        const float sc = ex2(mr[c] - msafe);
        lsum += rp[D + 1] * sc;
        const float2 v = *reinterpret_cast<const float2*>(rp + fd);
        a0 += v.x * sc; a1 += v.y * sc;
      }
      const float inv = lsum > 0.f ? v_scale / lsum : 0.f;
      a0 *= inv; a1 *= inv;
      float ss = a0 * a0 + a1 * a1;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
      const float rr = rsqrtf(ss / D + 1e-5f);
      const __nv_bfloat162 o2 = __floats2bfloat162_rn(a0 * rr / (1.f + __expf(-gate.x)), a1 * rr / (1.f + __expf(-gate.y)));
      *reinterpret_cast<__nv_bfloat162*>(p.out + (int64_t)b * p.hq * D + fq_head * D + fd) = o2;
    }
  }
  TS(8);
  if (FINAL) {
    cluster_arrive();                                          // nobody leaves while pushes may be in flight
    cluster_wait();
  }
  TS(9);
  if (0 && tid == 0) g_se[(b * gridDim.y + blockIdx.y) * C + rank][1] = gtime();
}


void launch(const Params& p, int batch, cudaStream_t stream) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(slide_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(slide_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    if (C > 8) {
      cudaFuncSetAttribute(slide_kernel<0>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
      cudaFuncSetAttribute(slide_kernel<1>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    }
    attr = true;
  }
  dim3 grid((unsigned)C, (unsigned)(HKV / HPC), (unsigned)batch);
  if (p.page_shift == 0) slide_kernel<1><<<grid, NT, SMEM, stream>>>(p);
  else slide_kernel<0><<<grid, NT, SMEM, stream>>>(p);
}
constexpr int window_keys() { return C * CHUNK; }

}  // namespace c1q
namespace c1r {   // (mk_c1q) c1 on 5-CTA clusters: decode batches past c1q's two CTAs an SM
constexpr int C = 5;                                // CTAs per cluster
constexpr int HPC = 2;                            // KV heads per CTA
constexpr int NW = 4, NT = (NW + 1) * 32;          // key warps, then the aux warp
constexpr int CHUNK = 448;                        // keys per CTA
constexpr int PD = 2;                              // blocks of copies in flight per warp
constexpr int FINAL = 0;                        // end with a cluster barrier
constexpr int ABL = 0;                            // timing ablation: 1 = no attention math, 2 = no copies
constexpr int MINB = 3;                          // CTAs per SM the registers must allow
constexpr int WKEYS = CHUNK / NW, NBW = WKEYS / MB;     // keys and blocks per warp
static_assert(WKEYS % MB == 0 && NBW >= 1, "a warp's keys must be whole 16-key blocks");
constexpr int NBUF = PD < NBW ? PD : NBW;               // block buffers per warp
constexpr int RB = HPC * D;                             // bytes per key row in shared memory
constexpr int BLK = MB * RB;                            // per tensor per block
constexpr int NCH = RB / 16;                            // 16-byte chunks per row = lanes per row in the copies
constexpr int RPI = 32 / NCH;                           // rows per copy instruction
constexpr int CPL = MB / RPI;                           // rows per lane per block
constexpr int WARP_SMEM = 2 * NBUF * BLK;
constexpr int NR = HPC * G;                             // partial rows (query heads) per CTA
constexpr int own_count() { int n = C < NR ? C : NR; while (NR % n) --n; return n; }
constexpr int NOWN = own_count();                      // owner CTAs: ranks 0 .. NOWN - 1 (mk_c1q: NOWN divides NR)
constexpr int RPC = NR / NOWN;                          // output rows per owner
constexpr int RED_ROWS = NR * PART * 4;                 // a warp's partial rows
constexpr int WARP_AREA = WARP_SMEM > RED_ROWS ? WARP_SMEM : RED_ROWS;   // a key warp's K/V ring, then its partial
constexpr int OFF_RECV = NW * WARP_AREA + RED_ROWS;     // after the aux warp's partial: [C][RPC][PART] floats pushed
constexpr int OFF_BAR = OFF_RECV + C * RPC * PART * 4;
constexpr int SMEM = OFF_BAR + 16;
constexpr uint32_t RECV_BYTES = C * RPC * (D + 2) * 4;  // what the pushes write
static_assert(RPC * 32 <= NT, "an owner needs a warp per output row");
static_assert(NOWN * RPC == NR, "every row has an owner");

#define TS(k) do { if (0 && tid == 0 && blockIdx.z == 0 && blockIdx.y == 0) g_ts[rank][k] = gtime(); } while (0)
// Chunk c of row r moves so that eight rows of one chunk hit distinct banks: c ^ (r & 7) for 128-byte rows,
// c ^ ((r >> 1) & 3) for 64-byte rows.
__device__ __forceinline__ int swz(int r, int byte) {
  const int c = byte >> 4;
  const int cs = HPC == 2 ? (c ^ (r & 7)) : (c ^ ((r >> 1) & 3));
  return r * RB + (cs << 4) + (byte & 15);
}
struct State {
  float o[HPC][4][4];   // O^T fragments: head, 16-dim tile, (dim 2gid | 2gid+1) x (query head 2tig | 2tig+1)
  float m[HPC][2];      // running max (exponent units) of query heads 2tig, 2tig+1; equal across the column's lanes
  float l[HPC][2];      // this lane's part of the column sums
};

// One 16-key block; keys >= nvalid are masked. kst / vst: the block's K and V tiles ([16][RB]).
// qf: FP16 B fragments of the queries per head and 16-dim k-step, dims permuted as the K fragments come out of
// ldmatrix (k-step s: k 2tig + e <-> dim 16s + 4tig + e, k 2tig + 8 + e <-> dim 16s + 4tig + 2 + e).
// FIRST: the warp's first block (max -inf, sums 0): no lazy-max vote, its max is the block max. LONES: the row sums by an
// MMA against a ones tile.
template <bool FIRST>
__device__ __forceinline__ void block(uint32_t kst, uint32_t vst, const uint32_t (&qf)[HPC][4][2], int lane, int nvalid,
                                      float escale, State& st) {
  constexpr bool LONES = false;
  const int gid = lane >> 2, tig = lane & 3;
  const int mi = lane >> 3, rr = lane & 7, lrow = rr + 8 * (mi & 1);
  uint32_t rk[HPC][2][4], rv[HPC][2][4];            // the block's fragments, all loads first
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) ldsm_x4(rk[hh][kk], kst + swz(lrow, hh * D + (2 * kk + (mi >> 1)) * 16));
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
    for (int mp = 0; mp < 2; ++mp) ldsm_x4_t(rv[hh][mp], vst + swz(lrow, hh * D + (2 * mp + (mi >> 1)) * 16));
  float s[HPC][4];      // S^T: (key gid | gid+8) x (query head 2tig | 2tig+1)
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh) {
    float sp[4][4];     // one accumulator per k-step: four independent MMAs
#pragma unroll
    for (int kk = 0; kk < 2; ++kk)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        uint32_t a[4];
        e4m3x4_to_h2x2(rk[hh][kk][2 * c], a[0], a[2]);
        e4m3x4_to_h2x2(rk[hh][kk][2 * c + 1], a[1], a[3]);
        float* acc = sp[2 * kk + c];
        acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
        mma_f16(acc, a, qf[hh][2 * kk + c][0], qf[hh][2 * kk + c][1]);
      }
#pragma unroll
    for (int e = 0; e < 4; ++e) s[hh][e] = (sp[0][e] + sp[1][e]) + (sp[2][e] + sp[3][e]);
  }
  const bool v0 = gid < nvalid, v1 = gid + 8 < nvalid;
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
    for (int e = 0; e < 4; ++e) s[hh][e] = ((e < 2) ? v0 : v1) ? s[hh][e] * escale : -INFINITY;
  float pp[HPC][4];                                // (mk_c1soft) P: against the running max, before the vote resolves
  if (FIRST) {
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        float bm = fmaxf(s[hh][c], s[hh][c + 2]);
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 4));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 8));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 16));
        st.m[hh][c] = bm;                               // (finite: the first block has a key)
      }
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
      for (int e = 0; e < 4; ++e) pp[hh][e] = ex2(s[hh][e] - st.m[hh][e & 1]);
  } else {
    float tm = -INFINITY;
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float t = s[hh][e] - st.m[hh][e & 1];     // (masked keys -inf)
        tm = fmaxf(tm, t);
        pp[hh][e] = ex2(t);
      }
    if (__any_sync(0xffffffff, tm > THR)) {
      // Raise the columns whose block max exceeds their max by more than 2^THR: the columns' maxima reduced together,
      // the updates without branches (alpha 1 for a column that stays).
      float bm[HPC][2];
#pragma unroll
      for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
        for (int c = 0; c < 2; ++c) bm[hh][c] = fmaxf(s[hh][c], s[hh][c + 2]);
#pragma unroll
      for (int off = 4; off < 32; off <<= 1)
#pragma unroll
        for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
          for (int c = 0; c < 2; ++c) bm[hh][c] = fmaxf(bm[hh][c], __shfl_xor_sync(0xffffffff, bm[hh][c], off));
#pragma unroll
      for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const bool up = bm[hh][c] > st.m[hh][c] + THR;
          const float mn = up ? bm[hh][c] : st.m[hh][c];
          const float alpha = up ? ex2(st.m[hh][c] - mn) : 1.f;
          st.m[hh][c] = mn;
          st.l[hh][c] *= alpha;
#pragma unroll
          for (int mt = 0; mt < 4; ++mt) { st.o[hh][mt][c] *= alpha; st.o[hh][mt][c + 2] *= alpha; }
          pp[hh][c] = ex2(s[hh][c] - mn);
          pp[hh][c + 2] = ex2(s[hh][c + 2] - mn);
        }
    }
  }
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh) {
    const float p0 = pp[hh][0], p1 = pp[hh][1], p2 = pp[hh][2], p3 = pp[hh][3];
    if (!LONES) {
      st.l[hh][0] += p0 + p2;
      st.l[hh][1] += p1 + p3;
    }
    const uint32_t b0 = movm_t(pack_h2(p0, p1)), b1 = movm_t(pack_h2(p2, p3));
#pragma unroll
    for (int mp = 0; mp < 2; ++mp)
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        uint32_t a[4];
        e4m3x4_to_h2x2(prmt(rv[hh][mp][2 * jj], 0x3120), a[0], a[1]);
        e4m3x4_to_h2x2(prmt(rv[hh][mp][2 * jj + 1], 0x3120), a[2], a[3]);
        mma_f16(st.o[hh][2 * mp + jj], a, b0, b1);
      }
    if (LONES) {                                     // ones x P^T: every row holds the column sums
      const uint32_t one[4] = {0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u};
      float lc[4] = {0.f, 0.f, 0.f, 0.f};
      mma_f16(lc, one, b0, b1);
      st.l[hh][0] += lc[0];
      st.l[hh][1] += lc[1];
    }
  }
}

template <int P1>   // 1: pages of one row (the page-table entry is the row)
__global__ void __cluster_dims__(C, 1, 1) __launch_bounds__(NT, MINB) slide_kernel(Params p) {
  extern __shared__ __align__(128) uint8_t smem_dyn[];
  uint32_t sbx_ = smem_u32(smem_dyn);                          // (mk_cepi2 SB) the shared window's base, read once and kept: ptxas
  asm volatile("" : "+r"(sbx_));                               // otherwise re-reads SR_CgaCtaId (~0.1 us) for later shared accesses
  uint8_t* const smem = reinterpret_cast<uint8_t*>(__cvta_shared_to_generic(sbx_));
  const int rank = blockIdx.x, h0 = blockIdx.y * HPC, b = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int gid = lane >> 2, tig = lane & 3;
  const uint32_t bar = smem_u32(smem + OFF_BAR);
  TS(0);
  if (0 && tid == 0) {
    const int ci = (b * gridDim.y + blockIdx.y) * C + rank;
    g_se[ci][0] = gtime();
    unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); g_se[ci][2] = sm;
  }

  // Loads that do not depend on the request's length first: the length, the queries, the new token, the gate.
  const int seq = p.seq_lens[b];
  const __nv_bfloat16* qrow = p.qkv + (int64_t)b * p.qkv_stride;
  // Raw loads only (converted after the copies are issued, so nothing waits on them before the page-table loads).
  uint2 xr[HPC][4];
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh) load_raw16(xr[hh], qrow + ((h0 + hh) * G + gid) * D, tig);
  uint2 kr[HPC][4], vr[HPC][4];
  const bool aux0 = w == NW && rank == 0;
  if (aux0) {
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      load_raw16(kr[hh], qrow + (p.hq + h0 + hh) * D, tig);
      load_raw16(vr[hh], qrow + (p.hq + HKV + h0 + hh) * D, tig);
    }
  }
  const float fl = __ldg(p.inv_freq + lane);                   // (mk_b1x INVP) the table's address from the parameter line
  const bool fin = rank < NOWN && tid < RPC * 32;              // threads of an owner that write output
  const int frow = tid >> 5, fd = 2 * lane;                    // owner row slot, dims fd, fd + 1
  const int fq_head = h0 * G + rank * RPC + frow;              // the output row's query head
  uint32_t graw = 0;
  if (fin) graw = *reinterpret_cast<const uint32_t*>(qrow + (p.hq + 2 * HKV) * D + fq_head * D + fd);

  const int lo = p.window > 0 ? max(seq - p.window + 1, 0) : 0;
  const int start = lo + rank * CHUNK;
  const int end = min(start + CHUNK, seq);
  const int wstart = start + w * WKEYS;
  const int wend = w < NW ? min(wstart + WKEYS, end) : wstart;
  const int nmb = wend > wstart ? (wend - wstart + MB - 1) / MB : 0;
  const uint32_t kst = smem_u32(smem) + w * WARP_AREA, vst = kst + NBUF * BLK;
  const int crow = lane / NCH, cch = lane % NCH;               // copies: row crow + RPI i, 16-byte chunk cch
  const int pmask = (1 << p.page_shift) - 1;
  int e[NBW][CPL];
  if (w < NW) {
    const int* ptb = p.pt + (int64_t)b * p.pt_stride;
#pragma unroll
    for (int j = 0; j < NBW; ++j)
#pragma unroll
      for (int i = 0; i < CPL; ++i) {
        const int key = wstart + j * MB + crow + RPI * i;
        e[j][i] = key < wend ? __ldg(ptb + (P1 ? key : (key >> p.page_shift))) : -1;
      }
  }
  __syncwarp();                                                // all page-table loads issued here (ptxas would sink them)
  auto issue = [&](int j) {
    if (j < NBW && j < nmb) {
#pragma unroll
      for (int i = 0; i < CPL; ++i) {
        const int r = crow + RPI * i, key = wstart + j * MB + r;
        const uint32_t off = (j % NBUF) * BLK + swz(r, cch * 16);
        if (P1) {                                              // row = entry: base + row * 128 in one IMAD.WIDE.U32
          const uint32_t rr = e[j][i] < 0 ? 0u : (uint32_t)e[j][i];
          uint64_t ka, va;
          asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(ka) : "r"(rr), "r"((uint32_t)(HKV * D)), "l"(reinterpret_cast<uint64_t>(p.kc + h0 * D + cch * 16)));
          asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(va) : "r"(rr), "r"((uint32_t)(HKV * D)), "l"(reinterpret_cast<uint64_t>(p.vc + h0 * D + cch * 16)));
          if (ABL != 2) {
            cp_async16(kst + off, reinterpret_cast<const void*>(ka), e[j][i] >= 0);
            cp_async16(vst + off, reinterpret_cast<const void*>(va), e[j][i] >= 0);
          }
        } else {
          const int64_t row = e[j][i] < 0 ? 0 : ((int64_t)e[j][i] << p.page_shift) + (key & pmask);
          const int64_t src = row * (HKV * D) + h0 * D + cch * 16;
          if (ABL != 2) {
            cp_async16(kst + off, p.kc + src, e[j][i] >= 0);
            cp_async16(vst + off, p.vc + src, e[j][i] >= 0);
          }
        }
      }
    }
    cp_commit();                                               // one group per block (empty past the last)
  };
  auto issue_s = [&](int j) {                                  // issue(j) with block j's entries in e[NBUF]
    if (j < NBW && j < nmb) {
#pragma unroll
      for (int i = 0; i < CPL; ++i) {
        const int r = crow + RPI * i, key = wstart + j * MB + r;
        const uint32_t off = (j % NBUF) * BLK + swz(r, cch * 16);
        if (P1) {                                              // row = entry: base + row * 128 in one IMAD.WIDE.U32
          const uint32_t rr = e[NBUF][i] < 0 ? 0u : (uint32_t)e[NBUF][i];
          uint64_t ka, va;
          asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(ka) : "r"(rr), "r"((uint32_t)(HKV * D)), "l"(reinterpret_cast<uint64_t>(p.kc + h0 * D + cch * 16)));
          asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(va) : "r"(rr), "r"((uint32_t)(HKV * D)), "l"(reinterpret_cast<uint64_t>(p.vc + h0 * D + cch * 16)));
          if (ABL != 2) {
            cp_async16(kst + off, reinterpret_cast<const void*>(ka), e[NBUF][i] >= 0);
            cp_async16(vst + off, reinterpret_cast<const void*>(va), e[NBUF][i] >= 0);
          }
        } else {
          const int64_t row = e[NBUF][i] < 0 ? 0 : ((int64_t)e[NBUF][i] << p.page_shift) + (key & pmask);
          const int64_t src = row * (HKV * D) + h0 * D + cch * 16;
          if (ABL != 2) {
            cp_async16(kst + off, p.kc + src, e[NBUF][i] >= 0);
            cp_async16(vst + off, p.vc + src, e[NBUF][i] >= 0);
          }
        }
      }
    }
    cp_commit();                                               // one group per block (empty past the last)
  };
  if (w < NW) {
#pragma unroll
    for (int j = 0; j < NBUF; ++j) issue(j);
  }
  // The receive barrier once the first copies are out (its init fence no longer delays warp 0's seq_lens load); the
  // pushes come after cluster_wait, so it exists before any of them.
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(bar) : "memory");
    if (rank < NOWN) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(RECV_BYTES) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncwarp();
  cluster_arrive_relaxed();                                    // with the init fence: the barrier exists before anyone pushes to it
  TS(1);
  // RoPE table (lane l: frequency l at the token's position), then the queries as FP16 B fragments.
  float cl, sl;
  rope_cs(seq, fl, cl, sl);
  const float2 gate = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw));
  uint32_t qf[HPC][4][2];
  float x[HPC][16];
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh) {
    cvt_raw16(x[hh], xr[hh]);
    norm_rope_t(x[hh], cl, sl, tig);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      qf[hh][k][0] = pack_h2(x[hh][4 * k], x[hh][4 * k + 1]);
      qf[hh][k][1] = pack_h2(x[hh][4 * k + 2], x[hh][4 * k + 3]);
    }
  }
  const float k_scale = *p.k_scale, v_scale = *p.v_scale;
  const float escale = p.qk_scale * k_scale;
  TS(2);

  // Partials: key warp w's in its own (by then idle) K/V area, the aux warp's after them; slot ww at ww * WARP_AREA.
  auto red_slot = [&](int ww) { return reinterpret_cast<float*>(smem + ww * WARP_AREA); };
  if (w < NW) {
    State st;
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      st.m[hh][0] = st.m[hh][1] = -INFINITY;
      st.l[hh][0] = st.l[hh][1] = 0.f;
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) st.o[hh][mt][0] = st.o[hh][mt][1] = st.o[hh][mt][2] = st.o[hh][mt][3] = 0.f;
    }
    // Block 0 peeled (its first-block shortcut), then one copy of the steady block in a rolled loop: a smaller kernel
    // (cold code is fetched per call); the page-table entries of the refills shift down one block per step.
    cp_wait_n(NBUF - 1);
    __syncwarp();
    TS(3);
    if (ABL != 1 && 0 < nmb) block<true>(kst, vst, qf, lane, min(MB, wend - wstart), escale, st);
    if (NBUF < NBW) { __syncwarp(); issue(NBUF); } else cp_commit();
#pragma unroll 1
    for (int j = 1; j < NBW; ++j) {
#pragma unroll
      for (int q = 0; q + 1 < NBW; ++q)
#pragma unroll
        for (int i = 0; i < CPL; ++i) e[q][i] = e[q + 1][i];   // e[NBUF] now holds block j + NBUF - 1 ... + 1's entries
      cp_wait_n(NBUF - 1);
      __syncwarp();
      if (ABL != 1 && j < nmb)
        block<false>(kst + (j % NBUF) * BLK, vst + (j % NBUF) * BLK, qf, lane, min(MB, wend - (wstart + j * MB)), escale, st);
      if (j + NBUF < NBW) { __syncwarp(); issue_s(j + NBUF); } else cp_commit();
    }
    TS(4);
    // The warp's partial: rows = head hh's query heads 2tig + c, dims 16 mt + 2gid (+1).
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        float lt = st.l[hh][c];
        lt += __shfl_xor_sync(0xffffffff, lt, 4);
        lt += __shfl_xor_sync(0xffffffff, lt, 8);
        lt += __shfl_xor_sync(0xffffffff, lt, 16);
        float* rp = red_slot(w) + (hh * G + 2 * tig + c) * PART;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) *reinterpret_cast<float2*>(rp + 16 * mt + 2 * gid) = make_float2(st.o[hh][mt][c], st.o[hh][mt][c + 2]);
        if (gid == 0) { rp[D] = st.m[hh][c]; rp[D + 1] = lt; }
      }
  } else if (aux0) {
    // Aux warp of rank 0: store the new keys and values and attend them (one key: p = 1 at its own max).
    const float ki = 1.f / k_scale, vi = 1.f / v_scale;
    const int64_t crw = p.cache_loc[b];
    float kx[HPC][16], vx[HPC][16];
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      cvt_raw16(kx[hh], kr[hh]);
      cvt_raw16(vx[hh], vr[hh]);
      norm_rope_t(kx[hh], cl, sl, tig);
      float* rp = red_slot(NW) + (hh * G + gid) * PART;
      float dot = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t k8 = f32x2_to_e4m3x2(kx[hh][4 * k] * ki, kx[hh][4 * k + 1] * ki) | (f32x2_to_e4m3x2(kx[hh][4 * k + 2] * ki, kx[hh][4 * k + 3] * ki) << 16);
        const uint32_t v8 = f32x2_to_e4m3x2(vx[hh][4 * k] * vi, vx[hh][4 * k + 1] * vi) | (f32x2_to_e4m3x2(vx[hh][4 * k + 2] * vi, vx[hh][4 * k + 3] * vi) << 16);
        if (gid == 0) {
          *reinterpret_cast<uint32_t*>(p.kc + crw * (HKV * D) + (h0 + hh) * D + 16 * k + 4 * tig) = k8;
          *reinterpret_cast<uint32_t*>(p.vc + crw * (HKV * D) + (h0 + hh) * D + 16 * k + 4 * tig) = v8;
        }
        const float2 ka = e4m3x2_to_f2(k8), kb = e4m3x2_to_f2(k8 >> 16);
        const float2 va = e4m3x2_to_f2(v8), vb = e4m3x2_to_f2(v8 >> 16);
        const float2 qa = __half22float2(*reinterpret_cast<const __half2*>(&qf[hh][k][0]));   // the queries as the key warps use them
        const float2 qb = __half22float2(*reinterpret_cast<const __half2*>(&qf[hh][k][1]));
        dot += qa.x * ka.x + qa.y * ka.y + qb.x * kb.x + qb.y * kb.y;
        *reinterpret_cast<float4*>(rp + 16 * k + 4 * tig) = make_float4(va.x, va.y, vb.x, vb.y);
      }
      dot += __shfl_xor_sync(0xffffffff, dot, 1);
      dot += __shfl_xor_sync(0xffffffff, dot, 2);
      if (tig == 0) { rp[D] = dot * escale; rp[D + 1] = 1.f; }
    }
  }
  __syncthreads();
  TS(5);
  // The CTA's partial of row q, dims 2 (idx & 31) (+1), pushed to the row's owner.
  cluster_wait();
  {
    const bool has_aux = rank == 0;
    for (int idx = tid; idx < NR * 16; idx += NT) {           // (row q, dims 4c .. 4c + 3)
      const int q = idx >> 4, c4 = (idx & 15) * 4;
      float mw[NW + 1], lw[NW + 1];
      float4 vw[NW + 1];
#pragma unroll
      for (int ww = 0; ww <= NW; ++ww) {                       // all loads first: one shared-memory round trip
        const float* rp = red_slot(ww) + q * PART;
        const bool ok = ww < NW || has_aux;
        mw[ww] = ok ? rp[D] : -INFINITY;
        lw[ww] = ok ? rp[D + 1] : 0.f;
        vw[ww] = ok ? *reinterpret_cast<const float4*>(rp + c4) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
      float mmax = -INFINITY;
#pragma unroll
      for (int ww = 0; ww <= NW; ++ww) mmax = fmaxf(mmax, mw[ww]);
      const float msafe = mmax == -INFINITY ? 0.f : mmax;
      float lsum = 0.f;
      float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int ww = 0; ww <= NW; ++ww) {
        const float sc = ex2(mw[ww] - msafe);
        lsum += lw[ww] * sc;
        a.x += vw[ww].x * sc; a.y += vw[ww].y * sc; a.z += vw[ww].z * sc; a.w += vw[ww].w * sc;
      }
      const int own = q / RPC;
      const uint32_t dst = smem_u32(smem + OFF_RECV) + ((rank * RPC + q % RPC) * PART) * 4;
      const uint32_t rdst = mapa(dst, own), rbar = mapa(bar, own);
      st_async4(rdst + c4 * 4, a.x, a.y, a.z, a.w, rbar);
      if (c4 == 0) st_async2(rdst + D * 4, mmax, lsum, rbar);
    }
  }
  TS(6);
  if (rank < NOWN) {
    // Owner: wait for the cluster's partials of its rows, merge, normalize, gate, store.
    asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra W;\n}\n"
                 :: "r"(bar) : "memory");
    TS(7);
    if (fin) {
      const float* rv = reinterpret_cast<const float*>(smem + OFF_RECV);
      float mr[C];
#pragma unroll
      for (int c = 0; c < C; ++c) mr[c] = rv[(c * RPC + frow) * PART + D];
      float mmax = -INFINITY;
#pragma unroll
      for (int c = 0; c < C; ++c) mmax = fmaxf(mmax, mr[c]);
      const float msafe = mmax == -INFINITY ? 0.f : mmax;
      float lsum = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
      for (int c = 0; c < C; ++c) {
        const float* rp = rv + (c * RPC + frow) * PART;
        const float sc = ex2(mr[c] - msafe);
        lsum += rp[D + 1] * sc;
        const float2 v = *reinterpret_cast<const float2*>(rp + fd);
        a0 += v.x * sc; a1 += v.y * sc;
      }
      const float inv = lsum > 0.f ? v_scale / lsum : 0.f;
      a0 *= inv; a1 *= inv;
      float ss = a0 * a0 + a1 * a1;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
      const float rr = rsqrtf(ss / D + 1e-5f);
      const __nv_bfloat162 o2 = __floats2bfloat162_rn(a0 * rr / (1.f + __expf(-gate.x)), a1 * rr / (1.f + __expf(-gate.y)));
      *reinterpret_cast<__nv_bfloat162*>(p.out + (int64_t)b * p.hq * D + fq_head * D + fd) = o2;
    }
  }
  TS(8);
  if (FINAL) {
    cluster_arrive();                                          // nobody leaves while pushes may be in flight
    cluster_wait();
  }
  TS(9);
  if (0 && tid == 0) g_se[(b * gridDim.y + blockIdx.y) * C + rank][1] = gtime();
}


void launch(const Params& p, int batch, cudaStream_t stream) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(slide_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(slide_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    if (C > 8) {
      cudaFuncSetAttribute(slide_kernel<0>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
      cudaFuncSetAttribute(slide_kernel<1>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    }
    attr = true;
  }
  dim3 grid((unsigned)C, (unsigned)(HKV / HPC), (unsigned)batch);
  if (p.page_shift == 0) slide_kernel<1><<<grid, NT, SMEM, stream>>>(p);
  else slide_kernel<0><<<grid, NT, SMEM, stream>>>(p);
}
constexpr int window_keys() { return C * CHUNK; }

}  // namespace c1r

namespace c1v {
constexpr int C = 6;                                // CTAs per cluster
constexpr int HPC = 2;                            // KV heads per CTA
constexpr int NW = 8, NT = (NW + 1) * 32;          // key warps, then the aux warp
constexpr int CHUNK = 384;                        // keys per CTA
constexpr int PD = 2;                              // blocks of copies in flight per warp
constexpr int FINAL = 0;                        // end with a cluster barrier
constexpr int ABL = 0;                            // timing ablation: 1 = no attention math, 2 = no copies
constexpr int MINB = 1;                          // CTAs per SM the registers must allow
constexpr int WKEYS = CHUNK / NW, NBW = WKEYS / MB;     // keys and blocks per warp
static_assert(WKEYS % MB == 0 && NBW >= 1, "a warp's keys must be whole 16-key blocks");
constexpr int NBUF = PD < NBW ? PD : NBW;               // block buffers per warp
constexpr int RB = HPC * D;                             // bytes per key row in shared memory
constexpr int BLK = MB * RB;                            // per tensor per block
constexpr int NCH = RB / 16;                            // 16-byte chunks per row = lanes per row in the copies
constexpr int RPI = 32 / NCH;                           // rows per copy instruction
constexpr int CPL = MB / RPI;                           // rows per lane per block
constexpr int WARP_SMEM = 2 * NBUF * BLK;
constexpr int NR = HPC * G;                             // partial rows (query heads) per CTA
constexpr int NOWN = C < NR ? C : NR;                   // owner CTAs: ranks 0 .. NOWN - 1
constexpr int RPC = (NR + NOWN - 1) / NOWN;             // output rows per owner (the last owners may have fewer)
constexpr int NOWN2 = (NR + RPC - 1) / RPC;
constexpr int RED_ROWS = NR * PART * 4;                 // a warp's partial rows
constexpr int WARP_AREA = WARP_SMEM > RED_ROWS ? WARP_SMEM : RED_ROWS;   // a key warp's K/V ring, then its partial
constexpr int OFF_RECV = NW * WARP_AREA + RED_ROWS;     // after the aux warp's partial: [C][RPC][PART] floats pushed
constexpr int OFF_BAR = OFF_RECV + C * RPC * PART * 4;
constexpr int SMEM = OFF_BAR + 16;
__device__ __forceinline__ uint32_t recv_bytes(int rank) { const int n = NR - rank * RPC; return (uint32_t)(C * (n < RPC ? (n > 0 ? n : 0) : RPC) * (D + 2) * 4); }
static_assert(RPC * 32 <= NT, "an owner needs a warp per output row");

#define TS(k) do { if (0 && tid == 0 && blockIdx.z == 0 && blockIdx.y == 0) g_ts[rank][k] = gtime(); } while (0)
// Chunk c of row r moves so that eight rows of one chunk hit distinct banks: c ^ (r & 7) for 128-byte rows,
// c ^ ((r >> 1) & 3) for 64-byte rows.
__device__ __forceinline__ int swz(int r, int byte) {
  const int c = byte >> 4;
  const int cs = HPC == 2 ? (c ^ (r & 7)) : (c ^ ((r >> 1) & 3));
  return r * RB + (cs << 4) + (byte & 15);
}
struct State {
  float o[HPC][4][4];   // O^T fragments: head, 16-dim tile, (dim 2gid | 2gid+1) x (query head 2tig | 2tig+1)
  float m[HPC][2];      // running max (exponent units) of query heads 2tig, 2tig+1; equal across the column's lanes
  float l[HPC][2];      // this lane's part of the column sums
};

// One 16-key block; keys >= nvalid are masked. kst / vst: the block's K and V tiles ([16][RB]).
// qf: FP16 B fragments of the queries per head and 16-dim k-step, dims permuted as the K fragments come out of
// ldmatrix (k-step s: k 2tig + e <-> dim 16s + 4tig + e, k 2tig + 8 + e <-> dim 16s + 4tig + 2 + e).
// FIRST: the warp's first block (max -inf, sums 0): no lazy-max vote, its max is the block max. LONES: the row sums by an
// MMA against a ones tile.
template <bool FIRST, class MID>   // (mk_d16 ERF) mid(): the block's refill
__device__ __forceinline__ void block(uint32_t kst, uint32_t vst, const uint32_t (&qf)[HPC][4][2], int lane, int nvalid,
                                      float escale, State& st, MID&& mid) {
  constexpr bool LONES = false;
  const int gid = lane >> 2, tig = lane & 3;
  const int mi = lane >> 3, rr = lane & 7, lrow = rr + 8 * (mi & 1);
  uint32_t rk[HPC][2][4], rv[HPC][2][4];            // the block's fragments, all loads first
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) ldsm_x4(rk[hh][kk], kst + swz(lrow, hh * D + (2 * kk + (mi >> 1)) * 16));
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
    for (int mp = 0; mp < 2; ++mp) ldsm_x4_t(rv[hh][mp], vst + swz(lrow, hh * D + (2 * mp + (mi >> 1)) * 16));
  mid();                                           // (mk_d16 ERF) the buffer is read: its refill before the math
  float s[HPC][4];      // S^T: (key gid | gid+8) x (query head 2tig | 2tig+1)
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh) {
    float sp[4][4];     // one accumulator per k-step: four independent MMAs
#pragma unroll
    for (int kk = 0; kk < 2; ++kk)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        uint32_t a[4];
        e4m3x4_to_h2x2(rk[hh][kk][2 * c], a[0], a[2]);
        e4m3x4_to_h2x2(rk[hh][kk][2 * c + 1], a[1], a[3]);
        float* acc = sp[2 * kk + c];
        acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
        mma_f16(acc, a, qf[hh][2 * kk + c][0], qf[hh][2 * kk + c][1]);
      }
#pragma unroll
    for (int e = 0; e < 4; ++e) s[hh][e] = (sp[0][e] + sp[1][e]) + (sp[2][e] + sp[3][e]);
  }
  const bool v0 = gid < nvalid, v1 = gid + 8 < nvalid;
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
    for (int e = 0; e < 4; ++e) s[hh][e] = ((e < 2) ? v0 : v1) ? s[hh][e] * escale : -INFINITY;
  float pp[HPC][4];                                // (mk_c1soft) P: against the running max, before the vote resolves
  if (FIRST) {
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        float bm = fmaxf(s[hh][c], s[hh][c + 2]);
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 4));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 8));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 16));
        st.m[hh][c] = bm;                               // (finite: the first block has a key)
      }
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
      for (int e = 0; e < 4; ++e) pp[hh][e] = ex2(s[hh][e] - st.m[hh][e & 1]);
  } else {
    float tm = -INFINITY;
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float t = s[hh][e] - st.m[hh][e & 1];     // (masked keys -inf)
        tm = fmaxf(tm, t);
        pp[hh][e] = ex2(t);
      }
    if (__any_sync(0xffffffff, tm > THR)) {
      // Raise the columns whose block max exceeds their max by more than 2^THR: the columns' maxima reduced together,
      // the updates without branches (alpha 1 for a column that stays).
      float bm[HPC][2];
#pragma unroll
      for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
        for (int c = 0; c < 2; ++c) bm[hh][c] = fmaxf(s[hh][c], s[hh][c + 2]);
#pragma unroll
      for (int off = 4; off < 32; off <<= 1)
#pragma unroll
        for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
          for (int c = 0; c < 2; ++c) bm[hh][c] = fmaxf(bm[hh][c], __shfl_xor_sync(0xffffffff, bm[hh][c], off));
#pragma unroll
      for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const bool up = bm[hh][c] > st.m[hh][c] + THR;
          const float mn = up ? bm[hh][c] : st.m[hh][c];
          const float alpha = up ? ex2(st.m[hh][c] - mn) : 1.f;
          st.m[hh][c] = mn;
          st.l[hh][c] *= alpha;
#pragma unroll
          for (int mt = 0; mt < 4; ++mt) { st.o[hh][mt][c] *= alpha; st.o[hh][mt][c + 2] *= alpha; }
          pp[hh][c] = ex2(s[hh][c] - mn);
          pp[hh][c + 2] = ex2(s[hh][c + 2] - mn);
        }
    }
  }
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh) {
    const float p0 = pp[hh][0], p1 = pp[hh][1], p2 = pp[hh][2], p3 = pp[hh][3];
    if (!LONES) {
      st.l[hh][0] += p0 + p2;
      st.l[hh][1] += p1 + p3;
    }
    const uint32_t b0 = movm_t(pack_h2(p0, p1)), b1 = movm_t(pack_h2(p2, p3));
#pragma unroll
    for (int mp = 0; mp < 2; ++mp)
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        uint32_t a[4];
        e4m3x4_to_h2x2(prmt(rv[hh][mp][2 * jj], 0x3120), a[0], a[1]);
        e4m3x4_to_h2x2(prmt(rv[hh][mp][2 * jj + 1], 0x3120), a[2], a[3]);
        mma_f16(st.o[hh][2 * mp + jj], a, b0, b1);
      }
    if (LONES) {                                     // ones x P^T: every row holds the column sums
      const uint32_t one[4] = {0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u};
      float lc[4] = {0.f, 0.f, 0.f, 0.f};
      mma_f16(lc, one, b0, b1);
      st.l[hh][0] += lc[0];
      st.l[hh][1] += lc[1];
    }
  }
}

template <int P1>   // 1: pages of one row (the page-table entry is the row)
__global__ void __cluster_dims__(C, 1, 1) __launch_bounds__(NT, MINB) slide_kernel(Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  const int rank = blockIdx.x, h0 = blockIdx.y * HPC, b = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int gid = lane >> 2, tig = lane & 3;
  const uint32_t bar = smem_u32(smem + OFF_BAR);
  TS(0);
  if (0 && tid == 0) {
    const int ci = (b * gridDim.y + blockIdx.y) * C + rank;
    g_se[ci][0] = gtime();
    unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); g_se[ci][2] = sm;
  }

  // Loads that do not depend on the request's length first: the length, the queries, the new token, the gate.
  const int seq = p.seq_lens[b];
  const __nv_bfloat16* qrow = p.qkv + (int64_t)b * p.qkv_stride;
  // Raw loads only (converted after the copies are issued, so nothing waits on them before the page-table loads).
  uint2 xr[HPC][4];
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh) load_raw16(xr[hh], qrow + ((h0 + hh) * G + gid) * D, tig);
  uint2 kr[HPC][4], vr[HPC][4];
  const bool aux0 = w == NW && rank == C - 1;              // (mk_d16 AUX5) the new token on the last rank (the
                                                           //  window's leftover keys: its warps are idle)
  if (aux0) {
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      load_raw16(kr[hh], qrow + (p.hq + h0 + hh) * D, tig);
      load_raw16(vr[hh], qrow + (p.hq + HKV + h0 + hh) * D, tig);
    }
  }
  const float fl = __ldg(p.inv_freq + lane);                   // (mk_b1x INVP) the table's address from the parameter line
  const bool fin = rank < NOWN2 && tid < RPC * 32 && rank * RPC + (tid >> 5) < NR;
  const int frow = tid >> 5, fd = 2 * lane;                    // owner row slot, dims fd, fd + 1
  const int fq_head = h0 * G + rank * RPC + frow;              // the output row's query head
  uint32_t graw = 0;
  if (fin) graw = *reinterpret_cast<const uint32_t*>(qrow + (p.hq + 2 * HKV) * D + fq_head * D + fd);

  const int lo = p.window > 0 ? max(seq - p.window + 1, 0) : 0;
  const int start = lo + rank * CHUNK;
  const int end = min(start + CHUNK, seq);
  const int wstart = start + w * WKEYS;
  const int wend = w < NW ? min(wstart + WKEYS, end) : wstart;
  const int nmb = wend > wstart ? (wend - wstart + MB - 1) / MB : 0;
  const uint32_t kst = smem_u32(smem) + w * WARP_AREA, vst = kst + NBUF * BLK;
  const int crow = lane / NCH, cch = lane % NCH;               // copies: row crow + RPI i, 16-byte chunk cch
  const int pmask = (1 << p.page_shift) - 1;
  int e[NBW][CPL];
  if (w < NW) {
    const int* ptb = p.pt + (int64_t)b * p.pt_stride;
#pragma unroll
    for (int j = 0; j < NBW; ++j)
#pragma unroll
      for (int i = 0; i < CPL; ++i) {
        const int key = wstart + j * MB + crow + RPI * i;
        e[j][i] = key < wend ? __ldg(ptb + (P1 ? key : (key >> p.page_shift))) : -1;
      }
  }
  __syncwarp();                                                // all page-table loads issued here (ptxas would sink them)
  auto issue = [&](int j) {
    if (j < NBW && j < nmb) {
#pragma unroll
      for (int i = 0; i < CPL; ++i) {
        const int r = crow + RPI * i, key = wstart + j * MB + r;
        const uint32_t off = (j % NBUF) * BLK + swz(r, cch * 16);
        if (P1) {                                              // row = entry: base + row * 128 in one IMAD.WIDE.U32
          const uint32_t rr = e[j][i] < 0 ? 0u : (uint32_t)e[j][i];
          uint64_t ka, va;
          asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(ka) : "r"(rr), "r"((uint32_t)(HKV * D)), "l"(reinterpret_cast<uint64_t>(p.kc + h0 * D + cch * 16)));
          asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(va) : "r"(rr), "r"((uint32_t)(HKV * D)), "l"(reinterpret_cast<uint64_t>(p.vc + h0 * D + cch * 16)));
          if (ABL != 2) {
            cp_async16(kst + off, reinterpret_cast<const void*>(ka), e[j][i] >= 0);
            cp_async16(vst + off, reinterpret_cast<const void*>(va), e[j][i] >= 0);
          }
        } else {
          const int64_t row = e[j][i] < 0 ? 0 : ((int64_t)e[j][i] << p.page_shift) + (key & pmask);
          const int64_t src = row * (HKV * D) + h0 * D + cch * 16;
          if (ABL != 2) {
            cp_async16(kst + off, p.kc + src, e[j][i] >= 0);
            cp_async16(vst + off, p.vc + src, e[j][i] >= 0);
          }
        }
      }
    }
    cp_commit();                                               // one group per block (empty past the last)
  };
  auto issue_s = [&](int j) {                                  // issue(j) with block j's entries in e[NBUF]
    if (j < NBW && j < nmb) {
#pragma unroll
      for (int i = 0; i < CPL; ++i) {
        const int r = crow + RPI * i, key = wstart + j * MB + r;
        const uint32_t off = (j % NBUF) * BLK + swz(r, cch * 16);
        if (P1) {                                              // row = entry: base + row * 128 in one IMAD.WIDE.U32
          const uint32_t rr = e[NBUF][i] < 0 ? 0u : (uint32_t)e[NBUF][i];
          uint64_t ka, va;
          asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(ka) : "r"(rr), "r"((uint32_t)(HKV * D)), "l"(reinterpret_cast<uint64_t>(p.kc + h0 * D + cch * 16)));
          asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(va) : "r"(rr), "r"((uint32_t)(HKV * D)), "l"(reinterpret_cast<uint64_t>(p.vc + h0 * D + cch * 16)));
          if (ABL != 2) {
            cp_async16(kst + off, reinterpret_cast<const void*>(ka), e[NBUF][i] >= 0);
            cp_async16(vst + off, reinterpret_cast<const void*>(va), e[NBUF][i] >= 0);
          }
        } else {
          const int64_t row = e[NBUF][i] < 0 ? 0 : ((int64_t)e[NBUF][i] << p.page_shift) + (key & pmask);
          const int64_t src = row * (HKV * D) + h0 * D + cch * 16;
          if (ABL != 2) {
            cp_async16(kst + off, p.kc + src, e[NBUF][i] >= 0);
            cp_async16(vst + off, p.vc + src, e[NBUF][i] >= 0);
          }
        }
      }
    }
    cp_commit();                                               // one group per block (empty past the last)
  };
  if (w < NW) {
#pragma unroll
    for (int j = 0; j < NBUF; ++j) issue(j);
  }
  // The receive barrier once the first copies are out (its init fence no longer delays warp 0's seq_lens load); the
  // pushes come after cluster_wait, so it exists before any of them.
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(bar) : "memory");
    if (rank < NOWN2) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(recv_bytes(rank)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncwarp();
  cluster_arrive_relaxed();                                    // with the init fence: the barrier exists before anyone pushes to it
  TS(1);
  // RoPE table (lane l: frequency l at the token's position), then the queries as FP16 B fragments.
  float cl, sl;
  rope_cs(seq, fl, cl, sl);
  const float2 gate = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw));
  uint32_t qf[HPC][4][2];
  float x[HPC][16];
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh) {
    cvt_raw16(x[hh], xr[hh]);
    norm_rope_t(x[hh], cl, sl, tig);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      qf[hh][k][0] = pack_h2(x[hh][4 * k], x[hh][4 * k + 1]);
      qf[hh][k][1] = pack_h2(x[hh][4 * k + 2], x[hh][4 * k + 3]);
    }
  }
  const float k_scale = *p.k_scale, v_scale = *p.v_scale;
  const float escale = p.qk_scale * k_scale;
  TS(2);

  // Partials: key warp w's in its own (by then idle) K/V area, the aux warp's after them; slot ww at ww * WARP_AREA.
  auto red_slot = [&](int ww) { return reinterpret_cast<float*>(smem + ww * WARP_AREA); };
  if (w < NW) {
    State st;
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      st.m[hh][0] = st.m[hh][1] = -INFINITY;
      st.l[hh][0] = st.l[hh][1] = 0.f;
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) st.o[hh][mt][0] = st.o[hh][mt][1] = st.o[hh][mt][2] = st.o[hh][mt][3] = 0.f;
    }
    // Block 0 peeled (its first-block shortcut), then one copy of the steady block in a rolled loop: a smaller kernel
    // (cold code is fetched per call); the page-table entries of the refills shift down one block per step.
    cp_wait_n(NBUF - 1);
    __syncwarp();
    TS(3);
    {
      auto mid0 = [&]() { if (NBUF < NBW) { __syncwarp(); issue(NBUF); } else cp_commit(); };   // (mk_d16 ERF)
      if (ABL != 1 && 0 < nmb) block<true>(kst, vst, qf, lane, min(MB, wend - wstart), escale, st, mid0);
      else mid0();
    }
#pragma unroll 1
    for (int j = 1; j < NBW; ++j) {
#pragma unroll
      for (int q = 0; q + 1 < NBW; ++q)
#pragma unroll
        for (int i = 0; i < CPL; ++i) e[q][i] = e[q + 1][i];   // e[NBUF] now holds block j + NBUF - 1 ... + 1's entries
      cp_wait_n(NBUF - 1);
      __syncwarp();
      auto midj = [&]() { if (j + NBUF < NBW) { __syncwarp(); issue_s(j + NBUF); } else cp_commit(); };   // (mk_d16 ERF)
      if (ABL != 1 && j < nmb)
        block<false>(kst + (j % NBUF) * BLK, vst + (j % NBUF) * BLK, qf, lane, min(MB, wend - (wstart + j * MB)), escale, st, midj);
      else midj();
    }
    TS(4);
    // The warp's partial: rows = head hh's query heads 2tig + c, dims 16 mt + 2gid (+1).
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        float lt = st.l[hh][c];
        lt += __shfl_xor_sync(0xffffffff, lt, 4);
        lt += __shfl_xor_sync(0xffffffff, lt, 8);
        lt += __shfl_xor_sync(0xffffffff, lt, 16);
        float* rp = red_slot(w) + (hh * G + 2 * tig + c) * PART;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) *reinterpret_cast<float2*>(rp + 16 * mt + 2 * gid) = make_float2(st.o[hh][mt][c], st.o[hh][mt][c + 2]);
        if (gid == 0) { rp[D] = st.m[hh][c]; rp[D + 1] = lt; }
      }
  } else if (aux0) {
    // Aux warp of rank 0: store the new keys and values and attend them (one key: p = 1 at its own max).
    const float ki = 1.f / k_scale, vi = 1.f / v_scale;
    const int64_t crw = p.cache_loc[b];
    float kx[HPC][16], vx[HPC][16];
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      cvt_raw16(kx[hh], kr[hh]);
      cvt_raw16(vx[hh], vr[hh]);
      norm_rope_t(kx[hh], cl, sl, tig);
      float* rp = red_slot(NW) + (hh * G + gid) * PART;
      float dot = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t k8 = f32x2_to_e4m3x2(kx[hh][4 * k] * ki, kx[hh][4 * k + 1] * ki) | (f32x2_to_e4m3x2(kx[hh][4 * k + 2] * ki, kx[hh][4 * k + 3] * ki) << 16);
        const uint32_t v8 = f32x2_to_e4m3x2(vx[hh][4 * k] * vi, vx[hh][4 * k + 1] * vi) | (f32x2_to_e4m3x2(vx[hh][4 * k + 2] * vi, vx[hh][4 * k + 3] * vi) << 16);
        if (gid == 0) {
          *reinterpret_cast<uint32_t*>(p.kc + crw * (HKV * D) + (h0 + hh) * D + 16 * k + 4 * tig) = k8;
          *reinterpret_cast<uint32_t*>(p.vc + crw * (HKV * D) + (h0 + hh) * D + 16 * k + 4 * tig) = v8;
        }
        const float2 ka = e4m3x2_to_f2(k8), kb = e4m3x2_to_f2(k8 >> 16);
        const float2 va = e4m3x2_to_f2(v8), vb = e4m3x2_to_f2(v8 >> 16);
        const float2 qa = __half22float2(*reinterpret_cast<const __half2*>(&qf[hh][k][0]));   // the queries as the key warps use them
        const float2 qb = __half22float2(*reinterpret_cast<const __half2*>(&qf[hh][k][1]));
        dot += qa.x * ka.x + qa.y * ka.y + qb.x * kb.x + qb.y * kb.y;
        *reinterpret_cast<float4*>(rp + 16 * k + 4 * tig) = make_float4(va.x, va.y, vb.x, vb.y);
      }
      dot += __shfl_xor_sync(0xffffffff, dot, 1);
      dot += __shfl_xor_sync(0xffffffff, dot, 2);
      if (tig == 0) { rp[D] = dot * escale; rp[D + 1] = 1.f; }
    }
  }
  __syncthreads();
  TS(5);
  // The CTA's partial of row q, dims 2 (idx & 31) (+1), pushed to the row's owner.
  cluster_wait();
  {
    const bool has_aux = rank == C - 1;                       // (mk_d16 AUX5)
    for (int idx = tid; idx < NR * 16; idx += NT) {           // (row q, dims 4c .. 4c + 3)
      const int q = idx >> 4, c4 = (idx & 15) * 4;
      float mw[NW + 1], lw[NW + 1];
      float4 vw[NW + 1];
#pragma unroll
      for (int ww = 0; ww <= NW; ++ww) {                       // all loads first: one shared-memory round trip
        const float* rp = red_slot(ww) + q * PART;
        const bool ok = ww < NW || has_aux;
        mw[ww] = ok ? rp[D] : -INFINITY;
        lw[ww] = ok ? rp[D + 1] : 0.f;
        vw[ww] = ok ? *reinterpret_cast<const float4*>(rp + c4) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
      float mmax = -INFINITY;
#pragma unroll
      for (int ww = 0; ww <= NW; ++ww) mmax = fmaxf(mmax, mw[ww]);
      const float msafe = mmax == -INFINITY ? 0.f : mmax;
      float lsum = 0.f;
      float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int ww = 0; ww <= NW; ++ww) {
        const float sc = ex2(mw[ww] - msafe);
        lsum += lw[ww] * sc;
        a.x += vw[ww].x * sc; a.y += vw[ww].y * sc; a.z += vw[ww].z * sc; a.w += vw[ww].w * sc;
      }
      const int own = q / RPC;
      const uint32_t dst = smem_u32(smem + OFF_RECV) + ((rank * RPC + q % RPC) * PART) * 4;
      const uint32_t rdst = mapa(dst, own), rbar = mapa(bar, own);
      st_async4(rdst + c4 * 4, a.x, a.y, a.z, a.w, rbar);
      if (c4 == 0) st_async2(rdst + D * 4, mmax, lsum, rbar);
    }
  }
  TS(6);
  if (rank < NOWN2) {
    // Owner: wait for the cluster's partials of its rows, merge, normalize, gate, store.
    asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra W;\n}\n"
                 :: "r"(bar) : "memory");
    TS(7);
    if (fin) {
      const float* rv = reinterpret_cast<const float*>(smem + OFF_RECV);
      float mr[C];
#pragma unroll
      for (int c = 0; c < C; ++c) mr[c] = rv[(c * RPC + frow) * PART + D];
      float mmax = -INFINITY;
#pragma unroll
      for (int c = 0; c < C; ++c) mmax = fmaxf(mmax, mr[c]);
      const float msafe = mmax == -INFINITY ? 0.f : mmax;
      float lsum = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
      for (int c = 0; c < C; ++c) {
        const float* rp = rv + (c * RPC + frow) * PART;
        const float sc = ex2(mr[c] - msafe);
        lsum += rp[D + 1] * sc;
        const float2 v = *reinterpret_cast<const float2*>(rp + fd);
        a0 += v.x * sc; a1 += v.y * sc;
      }
      const float inv = lsum > 0.f ? v_scale / lsum : 0.f;
      a0 *= inv; a1 *= inv;
      float ss = a0 * a0 + a1 * a1;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
      const float rr = rsqrtf(ss / D + 1e-5f);
      const __nv_bfloat162 o2 = __floats2bfloat162_rn(a0 * rr / (1.f + __expf(-gate.x)), a1 * rr / (1.f + __expf(-gate.y)));
      *reinterpret_cast<__nv_bfloat162*>(p.out + (int64_t)b * p.hq * D + fq_head * D + fd) = o2;
    }
  }
  TS(8);
  if (FINAL) {
    cluster_arrive();                                          // nobody leaves while pushes may be in flight
    cluster_wait();
  }
  TS(9);
  if (0 && tid == 0) g_se[(b * gridDim.y + blockIdx.y) * C + rank][1] = gtime();
}


void launch(const Params& p, int batch, cudaStream_t stream) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(slide_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(slide_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    if (C > 8) {
      cudaFuncSetAttribute(slide_kernel<0>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
      cudaFuncSetAttribute(slide_kernel<1>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    }
    attr = true;
  }
  dim3 grid((unsigned)C, (unsigned)(HKV / HPC), (unsigned)batch);
  if (p.page_shift == 0) slide_kernel<1><<<grid, NT, SMEM, stream>>>(p);
  else slide_kernel<0><<<grid, NT, SMEM, stream>>>(p);
}
constexpr int window_keys() { return C * CHUNK; }

}  // namespace c1v

namespace c1s {
constexpr int C = 7;                                // CTAs per cluster
constexpr int HPC = 2;                            // KV heads per CTA
constexpr int NW = 4, NT = (NW + 1) * 32;          // key warps, then the aux warp
constexpr int CHUNK = 320;                        // keys per CTA
constexpr int PD = 2;                              // blocks of copies in flight per warp
constexpr int FINAL = 0;                        // end with a cluster barrier
constexpr int ABL = 0;                            // timing ablation: 1 = no attention math, 2 = no copies
constexpr int MINB = 3;                          // CTAs per SM the registers must allow
constexpr int WKEYS = CHUNK / NW, NBW = WKEYS / MB;     // keys and blocks per warp
static_assert(WKEYS % MB == 0 && NBW >= 1, "a warp's keys must be whole 16-key blocks");
constexpr int NBUF = PD < NBW ? PD : NBW;               // block buffers per warp
constexpr int RB = HPC * D;                             // bytes per key row in shared memory
constexpr int BLK = MB * RB;                            // per tensor per block
constexpr int NCH = RB / 16;                            // 16-byte chunks per row = lanes per row in the copies
constexpr int RPI = 32 / NCH;                           // rows per copy instruction
constexpr int CPL = MB / RPI;                           // rows per lane per block
constexpr int WARP_SMEM = 2 * NBUF * BLK;
constexpr int NR = HPC * G;                             // partial rows (query heads) per CTA
constexpr int NOWN = C < NR ? C : NR;                   // owner CTAs: ranks 0 .. NOWN - 1
constexpr int RPC = (NR + NOWN - 1) / NOWN;             // output rows per owner (the last owners may have fewer)
constexpr int NOWN2 = (NR + RPC - 1) / RPC;             // owners that hold rows
constexpr int RED_ROWS = NR * PART * 4;                 // a warp's partial rows
constexpr int WARP_AREA = WARP_SMEM > RED_ROWS ? WARP_SMEM : RED_ROWS;   // a key warp's K/V ring, then its partial
constexpr int OFF_RECV = NW * WARP_AREA + RED_ROWS;     // after the aux warp's partial: [C][RPC][PART] floats pushed
constexpr int OFF_BAR = OFF_RECV + C * RPC * PART * 4;
constexpr int SMEM = OFF_BAR + 16;
__device__ __forceinline__ uint32_t recv_bytes(int rank) {  // what the pushes write to owner rank
  const int n = NR - rank * RPC;
  return (uint32_t)(C * (n < RPC ? (n > 0 ? n : 0) : RPC) * (D + 2) * 4);
}
static_assert(RPC * 32 <= NT, "an owner needs a warp per output row");

#define TS(k) do { if (0 && tid == 0 && blockIdx.z == 0 && blockIdx.y == 0) g_ts[rank][k] = gtime(); } while (0)
// Chunk c of row r moves so that eight rows of one chunk hit distinct banks: c ^ (r & 7) for 128-byte rows,
// c ^ ((r >> 1) & 3) for 64-byte rows.
__device__ __forceinline__ int swz(int r, int byte) {
  const int c = byte >> 4;
  const int cs = HPC == 2 ? (c ^ (r & 7)) : (c ^ ((r >> 1) & 3));
  return r * RB + (cs << 4) + (byte & 15);
}
struct State {
  float o[HPC][4][4];   // O^T fragments: head, 16-dim tile, (dim 2gid | 2gid+1) x (query head 2tig | 2tig+1)
  float m[HPC][2];      // running max (exponent units) of query heads 2tig, 2tig+1; equal across the column's lanes
  float l[HPC][2];      // this lane's part of the column sums
};

// One 16-key block; keys >= nvalid are masked. kst / vst: the block's K and V tiles ([16][RB]).
// qf: FP16 B fragments of the queries per head and 16-dim k-step, dims permuted as the K fragments come out of
// ldmatrix (k-step s: k 2tig + e <-> dim 16s + 4tig + e, k 2tig + 8 + e <-> dim 16s + 4tig + 2 + e).
// FIRST: the warp's first block (max -inf, sums 0): no lazy-max vote, its max is the block max. LONES: the row sums by an
// MMA against a ones tile.
template <bool FIRST, class MID>   // (mk_d16 ERF) mid(): the block's refill
__device__ __forceinline__ void block(uint32_t kst, uint32_t vst, const uint32_t (&qf)[HPC][4][2], int lane, int nvalid,
                                      float escale, State& st, MID&& mid) {
  constexpr bool LONES = false;
  const int gid = lane >> 2, tig = lane & 3;
  const int mi = lane >> 3, rr = lane & 7, lrow = rr + 8 * (mi & 1);
  uint32_t rk[HPC][2][4], rv[HPC][2][4];            // the block's fragments, all loads first
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) ldsm_x4(rk[hh][kk], kst + swz(lrow, hh * D + (2 * kk + (mi >> 1)) * 16));
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
    for (int mp = 0; mp < 2; ++mp) ldsm_x4_t(rv[hh][mp], vst + swz(lrow, hh * D + (2 * mp + (mi >> 1)) * 16));
  mid();                                           // (mk_d16 ERF) the buffer is read: its refill before the math
  float s[HPC][4];      // S^T: (key gid | gid+8) x (query head 2tig | 2tig+1)
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh) {
    float sp[4][4];     // one accumulator per k-step: four independent MMAs
#pragma unroll
    for (int kk = 0; kk < 2; ++kk)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        uint32_t a[4];
        e4m3x4_to_h2x2(rk[hh][kk][2 * c], a[0], a[2]);
        e4m3x4_to_h2x2(rk[hh][kk][2 * c + 1], a[1], a[3]);
        float* acc = sp[2 * kk + c];
        acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
        mma_f16(acc, a, qf[hh][2 * kk + c][0], qf[hh][2 * kk + c][1]);
      }
#pragma unroll
    for (int e = 0; e < 4; ++e) s[hh][e] = (sp[0][e] + sp[1][e]) + (sp[2][e] + sp[3][e]);
  }
  const bool v0 = gid < nvalid, v1 = gid + 8 < nvalid;
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
    for (int e = 0; e < 4; ++e) s[hh][e] = ((e < 2) ? v0 : v1) ? s[hh][e] * escale : -INFINITY;
  float pp[HPC][4];                                // (mk_c1soft) P: against the running max, before the vote resolves
  if (FIRST) {
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        float bm = fmaxf(s[hh][c], s[hh][c + 2]);
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 4));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 8));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 16));
        st.m[hh][c] = bm;                               // (finite: the first block has a key)
      }
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
      for (int e = 0; e < 4; ++e) pp[hh][e] = ex2(s[hh][e] - st.m[hh][e & 1]);
  } else {
    float tm = -INFINITY;
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float t = s[hh][e] - st.m[hh][e & 1];     // (masked keys -inf)
        tm = fmaxf(tm, t);
        pp[hh][e] = ex2(t);
      }
    if (__any_sync(0xffffffff, tm > THR)) {
      // Raise the columns whose block max exceeds their max by more than 2^THR: the columns' maxima reduced together,
      // the updates without branches (alpha 1 for a column that stays).
      float bm[HPC][2];
#pragma unroll
      for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
        for (int c = 0; c < 2; ++c) bm[hh][c] = fmaxf(s[hh][c], s[hh][c + 2]);
#pragma unroll
      for (int off = 4; off < 32; off <<= 1)
#pragma unroll
        for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
          for (int c = 0; c < 2; ++c) bm[hh][c] = fmaxf(bm[hh][c], __shfl_xor_sync(0xffffffff, bm[hh][c], off));
#pragma unroll
      for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const bool up = bm[hh][c] > st.m[hh][c] + THR;
          const float mn = up ? bm[hh][c] : st.m[hh][c];
          const float alpha = up ? ex2(st.m[hh][c] - mn) : 1.f;
          st.m[hh][c] = mn;
          st.l[hh][c] *= alpha;
#pragma unroll
          for (int mt = 0; mt < 4; ++mt) { st.o[hh][mt][c] *= alpha; st.o[hh][mt][c + 2] *= alpha; }
          pp[hh][c] = ex2(s[hh][c] - mn);
          pp[hh][c + 2] = ex2(s[hh][c + 2] - mn);
        }
    }
  }
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh) {
    const float p0 = pp[hh][0], p1 = pp[hh][1], p2 = pp[hh][2], p3 = pp[hh][3];
    if (!LONES) {
      st.l[hh][0] += p0 + p2;
      st.l[hh][1] += p1 + p3;
    }
    const uint32_t b0 = movm_t(pack_h2(p0, p1)), b1 = movm_t(pack_h2(p2, p3));
#pragma unroll
    for (int mp = 0; mp < 2; ++mp)
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        uint32_t a[4];
        e4m3x4_to_h2x2(prmt(rv[hh][mp][2 * jj], 0x3120), a[0], a[1]);
        e4m3x4_to_h2x2(prmt(rv[hh][mp][2 * jj + 1], 0x3120), a[2], a[3]);
        mma_f16(st.o[hh][2 * mp + jj], a, b0, b1);
      }
    if (LONES) {                                     // ones x P^T: every row holds the column sums
      const uint32_t one[4] = {0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u};
      float lc[4] = {0.f, 0.f, 0.f, 0.f};
      mma_f16(lc, one, b0, b1);
      st.l[hh][0] += lc[0];
      st.l[hh][1] += lc[1];
    }
  }
}

template <int P1>   // 1: pages of one row (the page-table entry is the row)
__global__ void __cluster_dims__(C, 1, 1) __launch_bounds__(NT, MINB) slide_kernel(Params p) {
  extern __shared__ __align__(128) uint8_t smem_dyn[];
  uint32_t sbx_ = smem_u32(smem_dyn);                          // (mk_cepi2 SB) the shared window's base, read once and kept: ptxas
  asm volatile("" : "+r"(sbx_));                               // otherwise re-reads SR_CgaCtaId (~0.1 us) for later shared accesses
  uint8_t* const smem = reinterpret_cast<uint8_t*>(__cvta_shared_to_generic(sbx_));
  const int rank = blockIdx.x, h0 = blockIdx.y * HPC, b = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int gid = lane >> 2, tig = lane & 3;
  const uint32_t bar = smem_u32(smem + OFF_BAR);
  TS(0);
  if (0 && tid == 0) {
    const int ci = (b * gridDim.y + blockIdx.y) * C + rank;
    g_se[ci][0] = gtime();
    unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); g_se[ci][2] = sm;
  }

  // Loads that do not depend on the request's length first: the length, the queries, the new token, the gate.
  const int seq = p.seq_lens[b];
  const __nv_bfloat16* qrow = p.qkv + (int64_t)b * p.qkv_stride;
  // Raw loads only (converted after the copies are issued, so nothing waits on them before the page-table loads).
  uint2 xr[HPC][4];
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh) load_raw16(xr[hh], qrow + ((h0 + hh) * G + gid) * D, tig);
  uint2 kr[HPC][4], vr[HPC][4];
  const bool aux0 = w == NW && rank == C - 1;              // (mk_d16 AUX5) the new token on the last rank (the
                                                           //  window's leftover keys: its warps are idle)
  if (aux0) {
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      load_raw16(kr[hh], qrow + (p.hq + h0 + hh) * D, tig);
      load_raw16(vr[hh], qrow + (p.hq + HKV + h0 + hh) * D, tig);
    }
  }
  const float fl = __ldg(p.inv_freq + lane);                   // (mk_b1x INVP) the table's address from the parameter line
  const bool fin = rank < NOWN2 && tid < RPC * 32 && rank * RPC + (tid >> 5) < NR;   // threads of an owner that write output
  const int frow = tid >> 5, fd = 2 * lane;                    // owner row slot, dims fd, fd + 1
  const int fq_head = h0 * G + rank * RPC + frow;              // the output row's query head
  uint32_t graw = 0;
  if (fin) graw = *reinterpret_cast<const uint32_t*>(qrow + (p.hq + 2 * HKV) * D + fq_head * D + fd);

  const int lo = p.window > 0 ? max(seq - p.window + 1, 0) : 0;
  const int start = lo + rank * CHUNK;
  const int end = min(start + CHUNK, seq);
  const int wstart = start + w * WKEYS;
  const int wend = w < NW ? min(wstart + WKEYS, end) : wstart;
  const int nmb = wend > wstart ? (wend - wstart + MB - 1) / MB : 0;
  const uint32_t kst = smem_u32(smem) + w * WARP_AREA, vst = kst + NBUF * BLK;
  const int crow = lane / NCH, cch = lane % NCH;               // copies: row crow + RPI i, 16-byte chunk cch
  const int pmask = (1 << p.page_shift) - 1;
  int e[NBW][CPL];
  if (w < NW) {
    const int* ptb = p.pt + (int64_t)b * p.pt_stride;
    if (P1) {                                                  // (mk_ptsh) one coalesced load a lane per 32 keys, then shuffles
      static_assert(RPI * CPL == MB && MB == 16, "a block's rows are 16 consecutive keys");
      constexpr int NL = (WKEYS + 31) / 32;
      int rr[NL];
#pragma unroll
      for (int k = 0; k < NL; ++k) {
        const int key = wstart + 32 * k + lane;
        rr[k] = key < wend ? __ldg(ptb + key) : -1;
      }
#pragma unroll
      for (int j = 0; j < NBW; ++j)
#pragma unroll
        for (int i = 0; i < CPL; ++i) e[j][i] = __shfl_sync(0xffffffff, rr[j >> 1], 16 * (j & 1) + RPI * i + crow);
    } else {
#pragma unroll
      for (int j = 0; j < NBW; ++j)
#pragma unroll
        for (int i = 0; i < CPL; ++i) {
          const int key = wstart + j * MB + crow + RPI * i;
          e[j][i] = key < wend ? __ldg(ptb + (key >> p.page_shift)) : -1;
        }
    }
  }
  __syncwarp();                                                // all page-table loads issued here (ptxas would sink them)
  auto issue = [&](int j) {
    if (j < NBW && j < nmb) {
#pragma unroll
      for (int i = 0; i < CPL; ++i) {
        const int r = crow + RPI * i, key = wstart + j * MB + r;
        const uint32_t off = (j % NBUF) * BLK + swz(r, cch * 16);
        if (P1) {                                              // row = entry: base + row * 128 in one IMAD.WIDE.U32
          const uint32_t rr = e[j][i] < 0 ? 0u : (uint32_t)e[j][i];
          uint64_t ka, va;
          asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(ka) : "r"(rr), "r"((uint32_t)(HKV * D)), "l"(reinterpret_cast<uint64_t>(p.kc + h0 * D + cch * 16)));
          asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(va) : "r"(rr), "r"((uint32_t)(HKV * D)), "l"(reinterpret_cast<uint64_t>(p.vc + h0 * D + cch * 16)));
          if (ABL != 2) {
            cp_async16(kst + off, reinterpret_cast<const void*>(ka), e[j][i] >= 0);
            cp_async16(vst + off, reinterpret_cast<const void*>(va), e[j][i] >= 0);
          }
        } else {
          const int64_t row = e[j][i] < 0 ? 0 : ((int64_t)e[j][i] << p.page_shift) + (key & pmask);
          const int64_t src = row * (HKV * D) + h0 * D + cch * 16;
          if (ABL != 2) {
            cp_async16(kst + off, p.kc + src, e[j][i] >= 0);
            cp_async16(vst + off, p.vc + src, e[j][i] >= 0);
          }
        }
      }
    }
    cp_commit();                                               // one group per block (empty past the last)
  };
  auto issue_s = [&](int j) {                                  // issue(j) with block j's entries in e[NBUF]
    if (j < NBW && j < nmb) {
#pragma unroll
      for (int i = 0; i < CPL; ++i) {
        const int r = crow + RPI * i, key = wstart + j * MB + r;
        const uint32_t off = (j % NBUF) * BLK + swz(r, cch * 16);
        if (P1) {                                              // row = entry: base + row * 128 in one IMAD.WIDE.U32
          const uint32_t rr = e[NBUF][i] < 0 ? 0u : (uint32_t)e[NBUF][i];
          uint64_t ka, va;
          asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(ka) : "r"(rr), "r"((uint32_t)(HKV * D)), "l"(reinterpret_cast<uint64_t>(p.kc + h0 * D + cch * 16)));
          asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(va) : "r"(rr), "r"((uint32_t)(HKV * D)), "l"(reinterpret_cast<uint64_t>(p.vc + h0 * D + cch * 16)));
          if (ABL != 2) {
            cp_async16(kst + off, reinterpret_cast<const void*>(ka), e[NBUF][i] >= 0);
            cp_async16(vst + off, reinterpret_cast<const void*>(va), e[NBUF][i] >= 0);
          }
        } else {
          const int64_t row = e[NBUF][i] < 0 ? 0 : ((int64_t)e[NBUF][i] << p.page_shift) + (key & pmask);
          const int64_t src = row * (HKV * D) + h0 * D + cch * 16;
          if (ABL != 2) {
            cp_async16(kst + off, p.kc + src, e[NBUF][i] >= 0);
            cp_async16(vst + off, p.vc + src, e[NBUF][i] >= 0);
          }
        }
      }
    }
    cp_commit();                                               // one group per block (empty past the last)
  };
  if (w < NW) {
#pragma unroll
    for (int j = 0; j < NBUF; ++j) issue(j);
  }
  // The receive barrier once the first copies are out (its init fence no longer delays warp 0's seq_lens load); the
  // pushes come after cluster_wait, so it exists before any of them.
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(bar) : "memory");
    if (rank < NOWN2) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(recv_bytes(rank)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncwarp();
  cluster_arrive_relaxed();                                    // with the init fence: the barrier exists before anyone pushes to it
  TS(1);
  // RoPE table (lane l: frequency l at the token's position), then the queries as FP16 B fragments.
  float cl, sl;
  rope_cs(seq, fl, cl, sl);
  const float2 gate = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw));
  uint32_t qf[HPC][4][2];
  float x[HPC][16];
#pragma unroll
  for (int hh = 0; hh < HPC; ++hh) {
    cvt_raw16(x[hh], xr[hh]);
    norm_rope_t(x[hh], cl, sl, tig);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      qf[hh][k][0] = pack_h2(x[hh][4 * k], x[hh][4 * k + 1]);
      qf[hh][k][1] = pack_h2(x[hh][4 * k + 2], x[hh][4 * k + 3]);
    }
  }
  const float k_scale = *p.k_scale, v_scale = *p.v_scale;
  const float escale = p.qk_scale * k_scale;
  TS(2);

  // Partials: key warp w's in its own (by then idle) K/V area, the aux warp's after them; slot ww at ww * WARP_AREA.
  auto red_slot = [&](int ww) { return reinterpret_cast<float*>(smem + ww * WARP_AREA); };
  if (w < NW) {
    State st;
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      st.m[hh][0] = st.m[hh][1] = -INFINITY;
      st.l[hh][0] = st.l[hh][1] = 0.f;
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) st.o[hh][mt][0] = st.o[hh][mt][1] = st.o[hh][mt][2] = st.o[hh][mt][3] = 0.f;
    }
    // Block 0 peeled (its first-block shortcut), then one copy of the steady block in a rolled loop: a smaller kernel
    // (cold code is fetched per call); the page-table entries of the refills shift down one block per step.
    cp_wait_n(NBUF - 1);
    __syncwarp();
    TS(3);
    {
      auto mid0 = [&]() { if (NBUF < NBW) { __syncwarp(); issue(NBUF); } else cp_commit(); };   // (mk_d16 ERF)
      if (ABL != 1 && 0 < nmb) block<true>(kst, vst, qf, lane, min(MB, wend - wstart), escale, st, mid0);
      else mid0();
    }
#pragma unroll 1
    for (int j = 1; j < NBW; ++j) {
#pragma unroll
      for (int q = 0; q + 1 < NBW; ++q)
#pragma unroll
        for (int i = 0; i < CPL; ++i) e[q][i] = e[q + 1][i];   // e[NBUF] now holds block j + NBUF - 1 ... + 1's entries
      cp_wait_n(NBUF - 1);
      __syncwarp();
      auto midj = [&]() { if (j + NBUF < NBW) { __syncwarp(); issue_s(j + NBUF); } else cp_commit(); };   // (mk_d16 ERF)
      if (ABL != 1 && j < nmb)
        block<false>(kst + (j % NBUF) * BLK, vst + (j % NBUF) * BLK, qf, lane, min(MB, wend - (wstart + j * MB)), escale, st, midj);
      else midj();
    }
    TS(4);
    // The warp's partial: rows = head hh's query heads 2tig + c, dims 16 mt + 2gid (+1).
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        float lt = st.l[hh][c];
        lt += __shfl_xor_sync(0xffffffff, lt, 4);
        lt += __shfl_xor_sync(0xffffffff, lt, 8);
        lt += __shfl_xor_sync(0xffffffff, lt, 16);
        float* rp = red_slot(w) + (hh * G + 2 * tig + c) * PART;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) *reinterpret_cast<float2*>(rp + 16 * mt + 2 * gid) = make_float2(st.o[hh][mt][c], st.o[hh][mt][c + 2]);
        if (gid == 0) { rp[D] = st.m[hh][c]; rp[D + 1] = lt; }
      }
  } else if (aux0) {
    // Aux warp of rank 0: store the new keys and values and attend them (one key: p = 1 at its own max).
    const float ki = 1.f / k_scale, vi = 1.f / v_scale;
    const int64_t crw = p.cache_loc[b];
    float kx[HPC][16], vx[HPC][16];
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      cvt_raw16(kx[hh], kr[hh]);
      cvt_raw16(vx[hh], vr[hh]);
      norm_rope_t(kx[hh], cl, sl, tig);
      float* rp = red_slot(NW) + (hh * G + gid) * PART;
      float dot = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t k8 = f32x2_to_e4m3x2(kx[hh][4 * k] * ki, kx[hh][4 * k + 1] * ki) | (f32x2_to_e4m3x2(kx[hh][4 * k + 2] * ki, kx[hh][4 * k + 3] * ki) << 16);
        const uint32_t v8 = f32x2_to_e4m3x2(vx[hh][4 * k] * vi, vx[hh][4 * k + 1] * vi) | (f32x2_to_e4m3x2(vx[hh][4 * k + 2] * vi, vx[hh][4 * k + 3] * vi) << 16);
        if (gid == 0) {
          *reinterpret_cast<uint32_t*>(p.kc + crw * (HKV * D) + (h0 + hh) * D + 16 * k + 4 * tig) = k8;
          *reinterpret_cast<uint32_t*>(p.vc + crw * (HKV * D) + (h0 + hh) * D + 16 * k + 4 * tig) = v8;
        }
        const float2 ka = e4m3x2_to_f2(k8), kb = e4m3x2_to_f2(k8 >> 16);
        const float2 va = e4m3x2_to_f2(v8), vb = e4m3x2_to_f2(v8 >> 16);
        const float2 qa = __half22float2(*reinterpret_cast<const __half2*>(&qf[hh][k][0]));   // the queries as the key warps use them
        const float2 qb = __half22float2(*reinterpret_cast<const __half2*>(&qf[hh][k][1]));
        dot += qa.x * ka.x + qa.y * ka.y + qb.x * kb.x + qb.y * kb.y;
        *reinterpret_cast<float4*>(rp + 16 * k + 4 * tig) = make_float4(va.x, va.y, vb.x, vb.y);
      }
      dot += __shfl_xor_sync(0xffffffff, dot, 1);
      dot += __shfl_xor_sync(0xffffffff, dot, 2);
      if (tig == 0) { rp[D] = dot * escale; rp[D + 1] = 1.f; }
    }
  }
  __syncthreads();
  TS(5);
  // The CTA's partial of row q, dims 2 (idx & 31) (+1), pushed to the row's owner.
  cluster_wait();
  {
    const bool has_aux = rank == C - 1;                       // (mk_d16 AUX5)
    for (int idx = tid; idx < NR * 16; idx += NT) {           // (row q, dims 4c .. 4c + 3)
      const int q = idx >> 4, c4 = (idx & 15) * 4;
      float mw[NW + 1], lw[NW + 1];
      float4 vw[NW + 1];
#pragma unroll
      for (int ww = 0; ww <= NW; ++ww) {                       // all loads first: one shared-memory round trip
        const float* rp = red_slot(ww) + q * PART;
        const bool ok = ww < NW || has_aux;
        mw[ww] = ok ? rp[D] : -INFINITY;
        lw[ww] = ok ? rp[D + 1] : 0.f;
        vw[ww] = ok ? *reinterpret_cast<const float4*>(rp + c4) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
      float mmax = -INFINITY;
#pragma unroll
      for (int ww = 0; ww <= NW; ++ww) mmax = fmaxf(mmax, mw[ww]);
      const float msafe = mmax == -INFINITY ? 0.f : mmax;
      float lsum = 0.f;
      float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int ww = 0; ww <= NW; ++ww) {
        const float sc = ex2(mw[ww] - msafe);
        lsum += lw[ww] * sc;
        a.x += vw[ww].x * sc; a.y += vw[ww].y * sc; a.z += vw[ww].z * sc; a.w += vw[ww].w * sc;
      }
      const int own = q / RPC;
      const uint32_t dst = smem_u32(smem + OFF_RECV) + ((rank * RPC + q % RPC) * PART) * 4;
      const uint32_t rdst = mapa(dst, own), rbar = mapa(bar, own);
      st_async4(rdst + c4 * 4, a.x, a.y, a.z, a.w, rbar);
      if (c4 == 0) st_async2(rdst + D * 4, mmax, lsum, rbar);
    }
  }
  TS(6);
  if (rank < NOWN2) {
    // Owner: wait for the cluster's partials of its rows, merge, normalize, gate, store.
    asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra W;\n}\n"
                 :: "r"(bar) : "memory");
    TS(7);
    if (fin) {
      const float* rv = reinterpret_cast<const float*>(smem + OFF_RECV);
      float mr[C];
#pragma unroll
      for (int c = 0; c < C; ++c) mr[c] = rv[(c * RPC + frow) * PART + D];
      float mmax = -INFINITY;
#pragma unroll
      for (int c = 0; c < C; ++c) mmax = fmaxf(mmax, mr[c]);
      const float msafe = mmax == -INFINITY ? 0.f : mmax;
      float lsum = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
      for (int c = 0; c < C; ++c) {
        const float* rp = rv + (c * RPC + frow) * PART;
        const float sc = ex2(mr[c] - msafe);
        lsum += rp[D + 1] * sc;
        const float2 v = *reinterpret_cast<const float2*>(rp + fd);
        a0 += v.x * sc; a1 += v.y * sc;
      }
      const float inv = lsum > 0.f ? v_scale / lsum : 0.f;
      a0 *= inv; a1 *= inv;
      float ss = a0 * a0 + a1 * a1;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
      const float rr = rsqrtf(ss / D + 1e-5f);
      const __nv_bfloat162 o2 = __floats2bfloat162_rn(a0 * rr / (1.f + __expf(-gate.x)), a1 * rr / (1.f + __expf(-gate.y)));
      *reinterpret_cast<__nv_bfloat162*>(p.out + (int64_t)b * p.hq * D + fq_head * D + fd) = o2;
    }
  }
  TS(8);
  if (FINAL) {
    cluster_arrive();                                          // nobody leaves while pushes may be in flight
    cluster_wait();
  }
  TS(9);
  if (0 && tid == 0) g_se[(b * gridDim.y + blockIdx.y) * C + rank][1] = gtime();
}


void launch(const Params& p, int batch, cudaStream_t stream) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(slide_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(slide_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    if (C > 8) {
      cudaFuncSetAttribute(slide_kernel<0>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
      cudaFuncSetAttribute(slide_kernel<1>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    }
    attr = true;
  }
  dim3 grid((unsigned)C, (unsigned)(HKV / HPC), (unsigned)batch);
  if (p.page_shift == 0) slide_kernel<1><<<grid, NT, SMEM, stream>>>(p);
  else slide_kernel<0><<<grid, NT, SMEM, stream>>>(p);
}
constexpr int window_keys() { return C * CHUNK; }

}  // namespace c1s

}  // namespace

void get_ts(torch::Tensor buf) { cudaMemcpyFromSymbol(buf.data_ptr(), g_ts, sizeof(g_ts), 0, cudaMemcpyDeviceToDevice); }

void slide_decode(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
                  torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale,
                  torch::Tensor out, int64_t page, int64_t window, double qk_scale, int64_t hq, int64_t cfg) {
  Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = qkv.stride(0);
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = pt.data_ptr<int>();
  p.pt_stride = pt.stride(0);
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  {                                             // (mk_b1x INVP) the RoPE table's address, once
    static const float* invf = nullptr;
    if (!invf) { void* a = nullptr; cudaGetSymbolAddress(&a, c_inv_freq); invf = reinterpret_cast<const float*>(a); }
    p.inv_freq = invf;
  }
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.page_shift = 31 - __builtin_clz((unsigned)page);
  p.window = (int)window; p.hq = (int)hq; p.qk_scale = (float)qk_scale;
  const int batch = (int)seq_lens.size(0);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (cfg == 0) c0::launch(p, batch, stream);
  else if (cfg == 2) c1s::launch(p, batch, stream);
  else if (cfg == 5) c1v::launch(p, batch, stream);
  else if (cfg == 6) c0h::launch(p, batch, stream);   // (mk_c0h)
  else if (cfg == 7) c1q::launch(p, batch, stream);   // (mk_c1q)
  else if (cfg == 8) c1r::launch(p, batch, stream);   // (mk_c1q)
  else c1::launch(p, batch, stream);
}

namespace sv {

__device__ const float c_inv_freq[32] = {__INVF__};
constexpr int D = 64, HKV = 2, G = 8, L = 8;
constexpr int C = 16;                                // CTAs per cluster
constexpr int KG = 4;                              // key groups (RGS warps each)
constexpr int NHALF = 4;                        // clusters per KV head, each with 8 / NHALF tokens
constexpr int RGS = 4 / NHALF;                          // row groups (2 tokens x 8 heads) per CTA
constexpr int NWK = RGS * KG, NT = (NWK + 1) * 32;      // key warps, then the aux warp
constexpr int CRW = 16 / RGS, CPW = CRW * 8 / 32;       // block rows copied per warp; copies per lane per block
constexpr int CHUNK = 128;                        // cached keys per CTA
constexpr int NBUF = 2;                          // ring of K/V blocks per key group
constexpr int MB = 16;                                  // keys per block
constexpr int GKEYS = CHUNK / KG, NBK = GKEYS / MB;     // keys and blocks per key group
static_assert(GKEYS % MB == 0 && NBK >= 1, "a key group's keys must be whole 16-key blocks");
static_assert(NBUF >= 2, "the ring refills the previous block's buffer");
constexpr int RB = D;                                   // bytes per key row in shared memory (one head)
constexpr int BLK = MB * RB;                            // 1 KB per tensor per block
constexpr int GRP_SMEM = 2 * NBUF * BLK;
constexpr int NR = 2 * RGS * G;                         // partial rows per CTA: token-major (row = 8 t + head)
constexpr int RPC = NR / C;                             // output rows per owner (every rank owns some)
static_assert(NR % C == 0, "C must divide 64");
static_assert(RPC * 32 <= NT, "an owner needs a thread per (row, dim pair)");
constexpr int PART = D + 4;                             // a row's partial: o[64], m, l (16-byte rows)
constexpr int OFF_NEW = KG * GRP_SMEM;                  // the new keys' K and V tile (rows 8 .. 15 zero)
constexpr int HROW = 160;                               // a partial row: o / l in FP16 (128 B), m, l (floats), pad
constexpr int OFF_RED = OFF_NEW + 2 * BLK;              // [KG + 1][NR] rows of HROW bytes
constexpr int OFF_QA = OFF_RED + (KG + 1) * NR * HROW;  // rank 0: key group 0's query fragments for the aux warp
constexpr int OFF_RECV = OFF_QA + RGS * 16 * 32 * 4;   // [C][RPC] rows pushed by the cluster
constexpr int RROW = 144;                               // a pushed row: o / l in FP16 (128 B), then m, l (floats)
constexpr int OFF_Q = OFF_RECV + C * RPC * RROW;       // the CTA's query rows: [2 RGS tokens][8 heads][64] BF16
constexpr int QTOK = G * D * 2;                         // 1 KB per token
constexpr int OFF_BAR = OFF_Q + 2 * RGS * QTOK;
constexpr int SMEM = OFF_BAR + 16;                   // receive barrier, then the queries' barrier
constexpr uint32_t RECV_BYTES = C * RPC * (2 * D + 8);  // what the pushes write
constexpr float THR = 8.f;                              // lazy max: raise a row's max when it grows by 2^8
constexpr bool SVLONES = true;                   // block2's row sums by MMAs against a ones tile

__device__ unsigned long long g_ts[64][16];
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
#define TS(k) do { if (0 && tid == 0 && blockIdx.z == 0 && blockIdx.y == 0) g_ts[rank][k] = gtime(); } while (0)

struct Params {
  const __nv_bfloat16* qkv; int64_t qkv_stride;
  uint8_t* kc; uint8_t* vc;
  const int* pt; int64_t pt_stride;
  const int* seq_lens; const int64_t* cache_loc;
  const float* k_scale; const float* v_scale; const float* inv_freq;   // (mk_b1x INVP)
  __nv_bfloat16* out;
  int page_shift, window, hq;
  float qk_scale;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// 64-byte rows: chunk c of row r at c ^ ((r >> 1) & 3), so eight rows of one chunk hit distinct banks.
__device__ __forceinline__ int swz(int r, int byte) { return r * RB + ((((byte >> 4) ^ ((r >> 1) & 3)) << 4) | (byte & 15)); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
  int n = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ uint32_t prmt(uint32_t x, uint32_t sel) {
  uint32_t r; asm("prmt.b32 %0, %1, 0, %2;\n" : "=r"(r) : "r"(x), "r"(sel)); return r;
}
// Two E4M3 bytes each in the low and high halves of x -> two FP16x2.
__device__ __forceinline__ void e4m3x4_to_h2x2(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{ .reg .b16 a, b; mov.b32 {a, b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b; }\n"
      : "=r"(lo), "=r"(hi) : "r"(x));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint32_t f32x2_to_e4m3x2(float lo, float hi) {   // low 16 bits
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
// cos and sin of the reference's FP32 angle pos * inv_freq, reduced mod 2*pi in three FMA steps (2*pi = c1 + c2 + c3,
// c1 exact in 8 bits: k * c1 is exact for |k| < 2^15; error < 3e-7 rad for positions below 600K).
__device__ __forceinline__ void rope_cs(int pos, float inv, float& c, float& s) {
  const float ang = (float)pos * inv;
  const float k = rintf(ang * 0.15915494309189535f);
  float r = fmaf(-k, 6.28125f, ang);
  r = fmaf(-k, 0x1.fb5444p-10f, r);
  r = fmaf(-k, 0x1.68cp-37f, r);
  __sincosf(r, &s, &c);
}
__device__ __forceinline__ uint32_t mapa(uint32_t addr, int rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank)); return r;
}
__device__ __forceinline__ void st_async2(uint32_t raddr, float a, float b, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
               :: "r"(raddr), "f"(a), "f"(b), "r"(rbar) : "memory");
}
__device__ __forceinline__ void st_async2u(uint32_t raddr, uint32_t a, uint32_t b, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];\n"
               :: "r"(raddr), "r"(a), "r"(b), "r"(rbar) : "memory");
}
__device__ __forceinline__ void st_async4(uint32_t raddr, float a, float b, float c, float d, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(raddr), "f"(a), "f"(b), "f"(c), "f"(d), "r"(rbar) : "memory");
}
__device__ __forceinline__ void st_async4u(uint32_t raddr, uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(raddr), "r"(a), "r"(b), "r"(c), "r"(d), "r"(rbar) : "memory");
}
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
// A row's partial (dims 16u + 4tig .. +3 of rows gid / gid + 8 as in State), normalized, FP16, at rp (HROW layout).
__device__ __forceinline__ void put_row(uint8_t* rp, const float (&o)[4][2][4], int hr, float m, float l, int tig) {
  const float inv = l > 0.f ? 1.f / l : 0.f;
#pragma unroll
  for (int u = 0; u < 4; ++u)
    *reinterpret_cast<uint2*>(rp + (16 * u + 4 * tig) * 2) =
        make_uint2(pack_h2(o[u][0][2 * hr] * inv, o[u][1][2 * hr] * inv), pack_h2(o[u][0][2 * hr + 1] * inv, o[u][1][2 * hr + 1] * inv));
  if (tig == 0) *reinterpret_cast<float2*>(rp + 2 * 64) = make_float2(m, l);
}
__device__ __forceinline__ float2 h2f(uint32_t x) { return __half22float2(*reinterpret_cast<__half2*>(&x)); }
__device__ __forceinline__ void cp_wait_n(int n) {
  switch (n) {
    case 0: cp_wait<0>(); break; case 1: cp_wait<1>(); break; case 2: cp_wait<2>(); break; case 3: cp_wait<3>(); break;
    case 4: cp_wait<4>(); break; case 5: cp_wait<5>(); break; case 6: cp_wait<6>(); break; default: cp_wait<7>(); break;
  }
}
__device__ __forceinline__ void load_row16(float (&x)[16], const __nv_bfloat16* row, int tig) {
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint2 v = *reinterpret_cast<const uint2*>(row + 16 * k + tig * 4);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    x[4 * k] = f0.x; x[4 * k + 1] = f0.y; x[4 * k + 2] = f1.x; x[4 * k + 3] = f1.y;
  }
}
// x[16] = dims 16k + 4tig + e of one row of 64: RMS-normalized (over the quad), then rotated; lane l of the warp holds
// cos / sin of frequency l at the row's position (pair 8k + 2tig + pr is fetched by shuffle).
__device__ __forceinline__ void norm_rope_t(float (&x)[16], float cl, float sl, int tig) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffff, ss, 1);
  ss += __shfl_xor_sync(0xffffffff, ss, 2);
  const float r = rsqrtf(ss / D + 1e-5f);
#pragma unroll
  for (int k = 0; k < 4; ++k)
#pragma unroll
    for (int pr = 0; pr < 2; ++pr) {
      const float c = __shfl_sync(0xffffffff, cl, 8 * k + 2 * tig + pr);
      const float s = __shfl_sync(0xffffffff, sl, 8 * k + 2 * tig + pr);
      const float e0 = x[4 * k + 2 * pr] * r, e1 = x[4 * k + 2 * pr + 1] * r;
      x[4 * k + 2 * pr] = e0 * c - e1 * s;
      x[4 * k + 2 * pr + 1] = e0 * s + e1 * c;
    }
}
// x[16] = dims 16k + 4tig + e of one row of 64: RMS-normalized (over the quad), then rotated at position pos.
__device__ __forceinline__ void norm_rope(float (&x)[16], int pos, const float (&fq)[8]) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffff, ss, 1);
  ss += __shfl_xor_sync(0xffffffff, ss, 2);
  const float r = rsqrtf(ss / D + 1e-5f);
#pragma unroll
  for (int k = 0; k < 4; ++k)
#pragma unroll
    for (int pr = 0; pr < 2; ++pr) {
      float c, s;
      rope_cs(pos, fq[2 * k + pr], c, s);
      const float e0 = x[4 * k + 2 * pr] * r, e1 = x[4 * k + 2 * pr + 1] * r;
      x[4 * k + 2 * pr] = e0 * c - e1 * s;
      x[4 * k + 2 * pr + 1] = e0 * s + e1 * c;
    }
}

struct State {
  float o[4][2][4];   // O fragments: 16-dim chunk u, dims 16u + {2gid | 2gid+1} n-tile, (row gid | gid+8) x (n 2tig, 2tig+1)
  float m[2];         // running max (exponent units) of rows gid, gid + 8; equal across the quad
  float l[2];         // this lane's part of the row sums
};

// One 16-key block for this warp's 16 rows (token t0 = rows gid, t0 + 1 = rows gid + 8). Keys k >= nvalid are
// masked, and for row half hr key k is masked when k < lim[hr] (window edge) or, with causal, when k > t0 + hr.
// qa: FP16 A fragments of the queries per 16-dim k-step, dims permuted as the K fragments come out of ldmatrix.
__device__ __forceinline__ void block(uint32_t kst, uint32_t vst, const uint32_t (&qa)[4][4], int lane, int nvalid,
                                      int lim0, int lim1, bool causal, int t0, float escale, State& st) {
  const int gid = lane >> 2, tig = lane & 3;
  const int mi = lane >> 3, rr = lane & 7, lrow = rr + 8 * (mi & 1);
  float s[2][4];        // S n-tile nt (keys 8nt + 2tig, +1): rows gid (0, 1), gid + 8 (2, 3)
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    uint32_t r[4];      // (keys 0-7 | 8-15) x (chunk 2kk | 2kk+1): lane = key gid (+8), dims 4tig .. 4tig+3 of the chunk
    ldsm_x4(r, kst + swz(lrow, (2 * kk + (mi >> 1)) * 16));
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        uint32_t b0, b1;
        e4m3x4_to_h2x2(r[2 * c + nt], b0, b1);
        mma_f16(s[nt], qa[2 * kk + c], b0, b1);
      }
  }
  bool over = false;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int k = 8 * nt + 2 * tig + (e & 1), hr = e >> 1;
      const bool ok = k < nvalid && k >= (hr ? lim1 : lim0) && !(causal && k > t0 + hr);
      s[nt][e] = ok ? s[nt][e] * escale : -INFINITY;
      over |= s[nt][e] > st.m[hr] + THR;
    }
  if (__any_sync(0xffffffff, over)) {
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      float bm = fmaxf(fmaxf(s[0][2 * hr], s[0][2 * hr + 1]), fmaxf(s[1][2 * hr], s[1][2 * hr + 1]));
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 1));
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 2));
      if (bm > st.m[hr] + THR) {
        const float alpha = ex2(st.m[hr] - bm);          // 0 while the max was -inf
        st.m[hr] = bm;
        st.l[hr] *= alpha;
#pragma unroll
        for (int u = 0; u < 4; ++u)
#pragma unroll
          for (int pa = 0; pa < 2; ++pa) { st.o[u][pa][2 * hr] *= alpha; st.o[u][pa][2 * hr + 1] *= alpha; }
      }
    }
  }
  const float m0 = st.m[0] == -INFINITY ? 0.f : st.m[0];
  const float m1 = st.m[1] == -INFINITY ? 0.f : st.m[1];
  float p[2][4];
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    p[nt][0] = ex2(s[nt][0] - m0); p[nt][1] = ex2(s[nt][1] - m0);
    p[nt][2] = ex2(s[nt][2] - m1); p[nt][3] = ex2(s[nt][3] - m1);
  }
  st.l[0] += p[0][0] + p[0][1] + p[1][0] + p[1][1];
  st.l[1] += p[0][2] + p[0][3] + p[1][2] + p[1][3];
  uint32_t pa[4];       // P as the A fragment of the 16-key k-step
  pa[0] = pack_h2(p[0][0], p[0][1]); pa[1] = pack_h2(p[0][2], p[0][3]);
  pa[2] = pack_h2(p[1][0], p[1][1]); pa[3] = pack_h2(p[1][2], p[1][3]);
#pragma unroll
  for (int mp = 0; mp < 2; ++mp) {
    uint32_t r[4];      // transposed (keys 0-7 | 8-15) x (chunk 2mp | 2mp+1): bytes V[2tig][2gid], V[2tig][2gid+1], V[2tig+1][2gid], V[2tig+1][2gid+1]
    ldsm_x4_t(r, vst + swz(lrow, (2 * mp + (mi >> 1)) * 16));
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      uint32_t lo0, hi0, lo1, hi1;
      e4m3x4_to_h2x2(prmt(r[2 * c], 0x3120), lo0, hi0);       // keys 2tig, 2tig+1 of dims 2gid (lo), 2gid+1 (hi)
      e4m3x4_to_h2x2(prmt(r[2 * c + 1], 0x3120), lo1, hi1);   // keys 8 + 2tig, 9 + 2tig
      mma_f16(st.o[2 * mp + c][0], pa, lo0, lo1);
      mma_f16(st.o[2 * mp + c][1], pa, hi0, hi1);
    }
  }
}

// block() over a key group's two 16-key blocks at once (tiles kst and kst + BLK, V at vst and vst + BLK): the four S
// n-tiles' mma chains run side by side, one vote and one max raise per 32 keys, the P.V k-steps back to back.
// FIRST: the state is empty (max -inf, sums 0): no vote, nothing to rescale. LONES: row sums by MMAs against a ones tile.
template <bool FIRST, bool LONES>
__device__ __forceinline__ void block2(uint32_t kst, uint32_t vst, const uint32_t (&qa)[4][4], int lane, int nvalid,
                                       int lim0, int lim1, float escale, State& st) {
  const int gid = lane >> 2, tig = lane & 3;
  const int mi = lane >> 3, rr = lane & 7, lrow = rr + 8 * (mi & 1);
  uint32_t rv[2][2][4];
#pragma unroll
  for (int sb = 0; sb < 2; ++sb)
#pragma unroll
    for (int mp = 0; mp < 2; ++mp) ldsm_x4_t(rv[sb][mp], vst + sb * BLK + swz(lrow, (2 * mp + (mi >> 1)) * 16));
  uint32_t r[2][2][4];
#pragma unroll
  for (int sb = 0; sb < 2; ++sb)
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) ldsm_x4(r[sb][kk], kst + sb * BLK + swz(lrow, (2 * kk + (mi >> 1)) * 16));
  float s[4][4], s2[4][4];  // S n-tile nt (keys 8nt + 2tig, +1): rows gid (0, 1), gid + 8 (2, 3); s: k-steps 0, 1, s2: 2, 3
#pragma unroll
  for (int nt = 0; nt < 4; ++nt)
#pragma unroll
    for (int e = 0; e < 4; ++e) s[nt][e] = s2[nt][e] = 0.f;
#pragma unroll
  for (int kk = 0; kk < 2; ++kk)
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
      for (int sb = 0; sb < 2; ++sb)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          uint32_t b0, b1;
          e4m3x4_to_h2x2(r[sb][kk][2 * c + nt], b0, b1);
          mma_f16(kk == 0 ? s[2 * sb + nt] : s2[2 * sb + nt], qa[2 * kk + c], b0, b1);
        }
#pragma unroll
  for (int nt = 0; nt < 4; ++nt)
#pragma unroll
    for (int e = 0; e < 4; ++e) s[nt][e] += s2[nt][e];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int k = 8 * nt + 2 * tig + (e & 1), hr = e >> 1;
      const bool ok = k < nvalid && k >= (hr ? lim1 : lim0);
      s[nt][e] = ok ? s[nt][e] * escale : -INFINITY;
    }
  if (FIRST) {
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      float bm = fmaxf(fmaxf(fmaxf(s[0][2 * hr], s[0][2 * hr + 1]), fmaxf(s[1][2 * hr], s[1][2 * hr + 1])),
                       fmaxf(fmaxf(s[2][2 * hr], s[2][2 * hr + 1]), fmaxf(s[3][2 * hr], s[3][2 * hr + 1])));
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 1));
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 2));
      st.m[hr] = bm;
    }
  } else {
    bool over = false;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) over |= s[nt][e] > st.m[e >> 1] + THR;
    if (__any_sync(0xffffffff, over)) {
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        float bm = fmaxf(fmaxf(fmaxf(s[0][2 * hr], s[0][2 * hr + 1]), fmaxf(s[1][2 * hr], s[1][2 * hr + 1])),
                         fmaxf(fmaxf(s[2][2 * hr], s[2][2 * hr + 1]), fmaxf(s[3][2 * hr], s[3][2 * hr + 1])));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 1));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 2));
        if (bm > st.m[hr] + THR) {
          const float alpha = ex2(st.m[hr] - bm);          // 0 while the max was -inf
          st.m[hr] = bm;
          st.l[hr] *= alpha;
#pragma unroll
          for (int u = 0; u < 4; ++u)
#pragma unroll
            for (int pa = 0; pa < 2; ++pa) { st.o[u][pa][2 * hr] *= alpha; st.o[u][pa][2 * hr + 1] *= alpha; }
        }
      }
    }
  }
  const float m0 = st.m[0] == -INFINITY ? 0.f : st.m[0];
  const float m1 = st.m[1] == -INFINITY ? 0.f : st.m[1];
  float p[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    p[nt][0] = ex2(s[nt][0] - m0); p[nt][1] = ex2(s[nt][1] - m0);
    p[nt][2] = ex2(s[nt][2] - m1); p[nt][3] = ex2(s[nt][3] - m1);
  }
  if (!LONES) {
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      st.l[0] += p[nt][0] + p[nt][1];
      st.l[1] += p[nt][2] + p[nt][3];
    }
  }
  uint32_t pa[2][4];    // P as the A fragments of the two 16-key k-steps
#pragma unroll
  for (int sb = 0; sb < 2; ++sb) {
    pa[sb][0] = pack_h2(p[2 * sb][0], p[2 * sb][1]); pa[sb][1] = pack_h2(p[2 * sb][2], p[2 * sb][3]);
    pa[sb][2] = pack_h2(p[2 * sb + 1][0], p[2 * sb + 1][1]); pa[sb][3] = pack_h2(p[2 * sb + 1][2], p[2 * sb + 1][3]);
  }
#pragma unroll
  for (int sb = 0; sb < 2; ++sb)
#pragma unroll
    for (int mp = 0; mp < 2; ++mp)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        uint32_t lo0, hi0, lo1, hi1;
        e4m3x4_to_h2x2(prmt(rv[sb][mp][2 * c], 0x3120), lo0, hi0);
        e4m3x4_to_h2x2(prmt(rv[sb][mp][2 * c + 1], 0x3120), lo1, hi1);
        mma_f16(st.o[2 * mp + c][0], pa[sb], lo0, lo1);
        mma_f16(st.o[2 * mp + c][1], pa[sb], hi0, hi1);
      }
  if (LONES) {                                                 // C = P x ones: every column holds the row sums
    float lc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int sb = 0; sb < 2; ++sb) mma_f16(lc, pa[sb], 0x3C003C00u, 0x3C003C00u);
    st.l[0] += lc[0];
    st.l[1] += lc[2];
  }
}

template <int P1>   // 1: pages of one row (the page-table entry is the row)
__global__ void __cluster_dims__(C, 1, 1) __launch_bounds__(NT) verify_kernel(Params p) {
  extern __shared__ __align__(128) uint8_t smem_dyn[];
  uint32_t sbx_ = smem_u32(smem_dyn);                          // (mk_cepi2 SB) the shared window's base, read once and kept: ptxas
  asm volatile("" : "+r"(sbx_));                               // otherwise re-reads SR_CgaCtaId (~0.1 us) for later shared accesses
  uint8_t* const smem = reinterpret_cast<uint8_t*>(__cvta_shared_to_generic(sbx_));
  const int rank = blockIdx.x, h = blockIdx.y / NHALF, half = blockIdx.y % NHALF, b = blockIdx.z;
  const int t0 = half * 2 * RGS;                               // this cluster's first token
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int gid = lane >> 2, tig = lane & 3;
  const int rg = w % RGS, kg = w / RGS;                        // key warps: row group (tokens t0 + 2rg, +1), key group
  const uint32_t bar = smem_u32(smem + OFF_BAR);
  TS(0);
  const uint32_t qbar = bar + 8;
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(bar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(RECV_BYTES) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(qbar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(qbar), "r"((uint32_t)(2 * RGS * QTOK)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncwarp();
  if (tid < 2 * RGS) {                           // token t0 + tid's 8 query heads of this KV head: one 1 KB bulk copy
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 :: "r"(smem_u32(smem + OFF_Q) + tid * QTOK),
                    "l"(p.qkv + ((int64_t)blockIdx.z * L + half * 2 * RGS + tid) * p.qkv_stride + blockIdx.y / NHALF * G * D),
                    "r"((uint32_t)QTOK), "r"(qbar) : "memory");
  }
  cluster_arrive_relaxed();                                    // with the init fence: the barrier exists before anyone pushes to it

  const int seq = p.seq_lens[b];
  const __nv_bfloat16* qbase = p.qkv + (int64_t)b * L * p.qkv_stride;
  const bool aux = w == NWK, aux0 = aux && rank < RGS;       // rank r < RGS: the new-key block of row group r
  // Raw loads first, all unconditional (no branch for the compiler to park their uses in, so the page-table loads
  // below are not held up behind them): rows A / B = this warp's query rows (tokens 2rg, 2rg + 1, head h G + gid),
  // or for the aux warp the new key / value of token gid; this lane's RoPE frequency; the gate of its output row.
  const __nv_bfloat16* ra = aux ? qbase + (int64_t)gid * p.qkv_stride + (p.hq + h) * D
                                : qbase + (int64_t)(t0 + 2 * rg) * p.qkv_stride + (h * G + gid) * D;
  const __nv_bfloat16* rb = aux ? qbase + (int64_t)gid * p.qkv_stride + (p.hq + HKV + h) * D
                                : qbase + (int64_t)(t0 + 2 * rg + 1) * p.qkv_stride + (h * G + gid) * D;
  uint2 xa[4], xb[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    xa[k] = aux ? *reinterpret_cast<const uint2*>(ra + 16 * k + tig * 4) : make_uint2(0, 0);
    xb[k] = aux ? *reinterpret_cast<const uint2*>(rb + 16 * k + tig * 4) : make_uint2(0, 0);
  }
  const float fl = __ldg(p.inv_freq + lane);                   // (mk_b1x INVP)
  float ks_aux = 1.f, vs_aux = 1.f;
  if (aux && rank < RGS) { ks_aux = *p.k_scale; vs_aux = *p.v_scale; }   // the aux's scales, at entry
  // Owner rows: rank r owns partial rows RPC r .. (token t = row >> 3, head row & 7).
  const bool fin = tid < RPC * 32;
  const int frow = rank * RPC + (tid >> 5), fd = 2 * lane, ft = t0 + (frow >> 3), fqh = h * G + (frow & 7);
  uint32_t graw = 0;
  if (fin) graw = *reinterpret_cast<const uint32_t*>(qbase + (int64_t)ft * p.qkv_stride + (p.hq + 2 * HKV) * D + fqh * D + fd);
  const int lo = p.window > 0 ? max(seq - p.window + 1, 0) : 0;
  const int start = lo + rank * CHUNK;
  const int end = min(start + CHUNK, seq);
  const int gstart = start + kg * GKEYS;
  const int gend = aux ? gstart : min(gstart + GKEYS, end);
  const int nmb = gend > gstart ? (gend - gstart + MB - 1) / MB : 0;
  const uint32_t kst = smem_u32(smem) + kg * GRP_SMEM, vst = kst + NBUF * BLK;
  // Copies: warp rg of a group copies rows CRW rg .. of each block; slot s = lane + 32 i: tensor s / (4 CRW) (K, V),
  // row CRW rg + (s % (4 CRW)) / 4, 16-byte chunk s % 4.
  int crow[CPW];
  bool cv[CPW];
#pragma unroll
  for (int i = 0; i < CPW; ++i) {
    const int sl = lane + 32 * i;
    cv[i] = sl >= 4 * CRW;
    crow[i] = CRW * rg + ((sl % (4 * CRW)) >> 2);
  }
  const int cch = lane & 3;
  const int pmask = (1 << p.page_shift) - 1;
  int e[NBK][CPW];
  {
    const int* ptb = p.pt + (int64_t)b * p.pt_stride;
#pragma unroll
    for (int j = 0; j < NBK; ++j)
#pragma unroll
      for (int i = 0; i < CPW; ++i) {
        const int key = gstart + j * MB + crow[i];
        e[j][i] = key < gend ? __ldg(ptb + (P1 ? key : (key >> p.page_shift))) : -1;
      }
  }
  __syncwarp();                                                // all page-table loads issued here (ptxas would sink them)
  float x0[16], x1[16];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xa[k].x));
    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xa[k].y));
    const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb[k].x));
    const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb[k].y));
    x0[4 * k] = a0.x; x0[4 * k + 1] = a0.y; x0[4 * k + 2] = a1.x; x0[4 * k + 3] = a1.y;
    x1[4 * k] = b0.x; x1[4 * k + 1] = b0.y; x1[4 * k + 2] = b1.x; x1[4 * k + 3] = b1.y;
  }
  const float2 gate = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw));
  auto issue = [&](int j) {
    if (j < NBK) {                               // past the range too (zero-fill): block2 reads both buffers' V
#pragma unroll
      for (int i = 0; i < CPW; ++i) {
        const int key = gstart + j * MB + crow[i];
        const uint32_t off = (j % NBUF) * BLK + swz(crow[i], cch * 16);
        if (P1) {                                                // row = entry: base + row * 128 in one IMAD.WIDE.U32
          const uint32_t rr = e[j][i] < 0 ? 0u : (uint32_t)e[j][i];
          uint64_t a;
          asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(a) : "r"(rr), "r"((uint32_t)(HKV * D)), "l"(reinterpret_cast<uint64_t>((cv[i] ? p.vc : p.kc) + h * D + cch * 16)));
          cp_async16((cv[i] ? vst : kst) + off, reinterpret_cast<const void*>(a), e[j][i] >= 0);
        } else {
          const int64_t row = e[j][i] < 0 ? 0 : ((int64_t)e[j][i] << p.page_shift) + (key & pmask);
          const int64_t src = row * (HKV * D) + h * D + cch * 16;
          cp_async16((cv[i] ? vst : kst) + off, (cv[i] ? p.vc : p.kc) + src, e[j][i] >= 0);
        }
      }
    }
    cp_commit();
  };
  // Every block of the group goes out now (NBK <= NBUF: no ring refill), so their DRAM round trips overlap.
  static_assert(NBK <= NBUF, "every block's copies in flight at once");
  if (!aux) {
#pragma unroll
    for (int j = 0; j < NBK; ++j) issue(j);
  }
  TS(1);
  // The queries (normalized, rotated, FP16 A fragments: rows gid (x0), gid + 8 (x1)) while the first copies fly.
  uint32_t qa[4][4];
  if (!aux) {
    asm volatile("{\n .reg .pred q;\n W: mbarrier.try_wait.parity.shared::cta.b64 q, [%0], 0;\n @!q bra W;\n}\n" :: "r"(qbar) : "memory");
    const uint8_t* qa_row = smem + OFF_Q + (2 * rg) * QTOK + gid * D * 2;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint2 va = *reinterpret_cast<const uint2*>(qa_row + (16 * k + tig * 4) * 2);
      const uint2 vb = *reinterpret_cast<const uint2*>(qa_row + QTOK + (16 * k + tig * 4) * 2);
      const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&va.x));
      const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&va.y));
      const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.x));
      const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.y));
      x0[4 * k] = a0.x; x0[4 * k + 1] = a0.y; x0[4 * k + 2] = a1.x; x0[4 * k + 3] = a1.y;
      x1[4 * k] = b0.x; x1[4 * k + 1] = b0.y; x1[4 * k + 2] = b1.x; x1[4 * k + 3] = b1.y;
    }
    float c0, s0, c1, s1;
    rope_cs(seq + t0 + 2 * rg, fl, c0, s0);
    rope_cs(seq + t0 + 2 * rg + 1, fl, c1, s1);
    norm_rope_t(x0, c0, s0, tig);
    norm_rope_t(x1, c1, s1, tig);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      qa[k][0] = pack_h2(x0[4 * k], x0[4 * k + 1]);
      qa[k][1] = pack_h2(x1[4 * k], x1[4 * k + 1]);
      qa[k][2] = pack_h2(x0[4 * k + 2], x0[4 * k + 3]);
      qa[k][3] = pack_h2(x1[4 * k + 2], x1[4 * k + 3]);
    }
    if (rank < RGS && kg == 0 && rg == rank) {                 // for the aux warp's new-key block (it does not wait for it)
      uint32_t* qs = reinterpret_cast<uint32_t*>(smem + OFF_QA) + rg * 16 * 32 + lane;
#pragma unroll
      for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int e = 0; e < 4; ++e) qs[(4 * k + e) * 32] = qa[k][e];
      named_arrive(1 + KG, 64);
    }
  }
  TS(2);
  if (!aux) cluster_wait();                                    // done here, while the copies fly
  const float k_scale = *p.k_scale, v_scale = *p.v_scale;
  const float escale = p.qk_scale * k_scale;
  uint8_t* redh = smem + OFF_RED;                              // [KG + 1][NR] rows of HROW bytes
  if (!aux) {
    State st;
    st.m[0] = st.m[1] = -INFINITY;
    st.l[0] = st.l[1] = 0.f;
#pragma unroll
    for (int u = 0; u < 4; ++u)
#pragma unroll
      for (int pa = 0; pa < 2; ++pa) st.o[u][pa][0] = st.o[u][pa][1] = st.o[u][pa][2] = st.o[u][pa][3] = 0.f;
    // Window edge: key position q is visible to token t iff q >= seq + t - (window - 1).
    const int wedge = p.window > 0 ? seq - p.window + 1 : -0x40000000;
    // The group's two blocks together (both buffers of the ring, every copy in flight from the start).
    static_assert(NBK == 2 && NBUF == 2, "block2 takes the group's whole ring");
    cp_wait_n(0);                                              // this warp's copies of both blocks
    named_sync(1 + kg, RGS * 32);                              // the group's copies
    TS(3);
    if (nmb > 0)
      block2<true, SVLONES>(kst, vst, qa, lane, min(2 * MB, gend - gstart), wedge + t0 + 2 * rg - gstart, wedge + t0 + 2 * rg + 1 - gstart,
             escale, st);
    TS(4);
    // Rows 8 t + gid for t = 2rg (half 0: rows gid) and 2rg + 1 (half 1: gid + 8); the lane holds dims 16u + 4tig .. +3.
    // Key groups >= 1 leave their partials for key group 0, which merges them in registers and pushes the CTA's rows.
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      if (!SVLONES) {
        st.l[hr] += __shfl_xor_sync(0xffffffff, st.l[hr], 1);
        st.l[hr] += __shfl_xor_sync(0xffffffff, st.l[hr], 2);
      }
    }
#pragma unroll
    for (int hr = 0; hr < 2; ++hr)                            // every key warp leaves its rows, normalized, FP16
      put_row(redh + (kg * NR + 8 * (2 * rg + hr) + gid) * HROW, st.o, hr, st.m[hr], st.l[hr], tig);
  } else if (aux0) {
    // New keys and values of token gid (lanes: dims 16k + 4tig + e): K normalized and rotated at seq + gid,
    // both quantized, stored to the cache and to the new-key tile (rows 0 .. 7; rows 8 .. 15 zero).
    float fq[8];
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
      for (int pr = 0; pr < 2; ++pr) fq[2 * k + pr] = __ldg(p.inv_freq + 8 * k + 2 * tig + pr);   // (mk_b1x INVP)
    norm_rope(x0, seq + gid, fq);
    const float ki = 1.f / ks_aux, vi = 1.f / vs_aux;
    const int64_t crw = p.cache_loc[b * L + gid];
    uint8_t* nk = smem + OFF_NEW;
    uint8_t* nv = nk + BLK;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t k8 = f32x2_to_e4m3x2(x0[4 * k] * ki, x0[4 * k + 1] * ki) | (f32x2_to_e4m3x2(x0[4 * k + 2] * ki, x0[4 * k + 3] * ki) << 16);
      const uint32_t v8 = f32x2_to_e4m3x2(x1[4 * k] * vi, x1[4 * k + 1] * vi) | (f32x2_to_e4m3x2(x1[4 * k + 2] * vi, x1[4 * k + 3] * vi) << 16);
      if (half == 0 && rank == 0) {                            // one CTA per head stores the new entries
        *reinterpret_cast<uint32_t*>(p.kc + crw * (HKV * D) + h * D + 16 * k + 4 * tig) = k8;
        *reinterpret_cast<uint32_t*>(p.vc + crw * (HKV * D) + h * D + 16 * k + 4 * tig) = v8;
      }
      *reinterpret_cast<uint32_t*>(nk + swz(gid, 16 * k + 4 * tig)) = k8;
      *reinterpret_cast<uint32_t*>(nv + swz(gid, 16 * k + 4 * tig)) = v8;
      *reinterpret_cast<uint32_t*>(nk + swz(gid + 8, 16 * k + 4 * tig)) = 0u;
      *reinterpret_cast<uint32_t*>(nv + swz(gid + 8, 16 * k + 4 * tig)) = 0u;
    }
    __syncwarp();                                              // the tile, for this warp's own ldmatrix
    named_sync(1 + KG, 64);                                    // key group 0's query fragments of row group rank are in
    // The new-key block for both row groups (rows 8 (2 rg + hr) + gid), into the fifth key-group slot.
    const uint32_t nks = smem_u32(smem + OFF_NEW);
#pragma unroll
    {
      const int g2 = rank;
      uint32_t qn[4][4];
      const uint32_t* qs = reinterpret_cast<const uint32_t*>(smem + OFF_QA) + g2 * 16 * 32 + lane;
#pragma unroll
      for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int e = 0; e < 4; ++e) qn[k][e] = qs[(4 * k + e) * 32];
      State sa;
      sa.m[0] = sa.m[1] = -INFINITY;
      sa.l[0] = sa.l[1] = 0.f;
#pragma unroll
      for (int u = 0; u < 4; ++u)
#pragma unroll
        for (int pa = 0; pa < 2; ++pa) sa.o[u][pa][0] = sa.o[u][pa][1] = sa.o[u][pa][2] = sa.o[u][pa][3] = 0.f;
      block(nks, nks + BLK, qn, lane, L, -0x40000000, -0x40000000, true, t0 + 2 * g2, p.qk_scale * ks_aux, sa);
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        sa.l[hr] += __shfl_xor_sync(0xffffffff, sa.l[hr], 1);
        sa.l[hr] += __shfl_xor_sync(0xffffffff, sa.l[hr], 2);
      }
#pragma unroll
      for (int hr = 0; hr < 2; ++hr)
        put_row(redh + (KG * NR + 8 * (2 * g2 + hr) + gid) * HROW, sa.o, hr, sa.m[hr], sa.l[hr], tig);
    }
  }
  if (aux) cluster_wait();                                     // the key warps waited after their prologue
  __syncthreads();                                             // every partial is in
  TS(5);
  // Threads 0 .. 8 NR - 1: merge the key groups' normalized rows of (row q, dims 8j .. 8j + 7), push it in FP16.
  if (tid < NR * 8) {
    const int q = tid >> 3, j = tid & 7;
    float mg[KG + 1], lg[KG + 1];
    uint4 og[KG + 1];
#pragma unroll
    for (int g = 0; g <= KG; ++g) {                            // slot KG: rank 0's new-key block (the aux warp)
      const uint8_t* rp = redh + (g * NR + q) * HROW;
      const bool ok = g < KG || (rank < RGS && (q >> 4) == rank);   // slot KG: ranks < RGS, their row group
      const float2 ml = ok ? *reinterpret_cast<const float2*>(rp + 2 * D) : make_float2(-INFINITY, 0.f);
      mg[g] = ml.x; lg[g] = ml.y;
      og[g] = ok ? *reinterpret_cast<const uint4*>(rp + 16 * j) : make_uint4(0u, 0u, 0u, 0u);
    }
    float mmax = -INFINITY;
#pragma unroll
    for (int g = 0; g <= KG; ++g) mmax = fmaxf(mmax, mg[g]);
    const float msafe = mmax == -INFINITY ? 0.f : mmax;
    float lsum = 0.f, o8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) o8[i] = 0.f;
#pragma unroll
    for (int g = 0; g <= KG; ++g) {
      const float wg = lg[g] * ex2(mg[g] - msafe);             // the partial's weight (its rows are normalized)
      lsum += wg;
      const float2 f0 = h2f(og[g].x), f1 = h2f(og[g].y), f2 = h2f(og[g].z), f3 = h2f(og[g].w);
      o8[0] += f0.x * wg; o8[1] += f0.y * wg; o8[2] += f1.x * wg; o8[3] += f1.y * wg;
      o8[4] += f2.x * wg; o8[5] += f2.y * wg; o8[6] += f3.x * wg; o8[7] += f3.y * wg;
    }
    const int own = q / RPC;
    const uint32_t dst = smem_u32(smem + OFF_RECV) + (rank * RPC + q % RPC) * RROW;
    const uint32_t rdst = mapa(dst, own), rbar = mapa(bar, own);
    const float inv = lsum > 0.f ? 1.f / lsum : 0.f;          // normalized rows fit FP16
    st_async4u(rdst + 16 * j, pack_h2(o8[0] * inv, o8[1] * inv), pack_h2(o8[2] * inv, o8[3] * inv),
               pack_h2(o8[4] * inv, o8[5] * inv), pack_h2(o8[6] * inv, o8[7] * inv), rbar);
    if (j == 0) st_async2(rdst + 2 * D, mmax, lsum, rbar);
  }
  TS(6);
  // Owner: wait for the cluster's partials of its rows, merge, normalize, gate, store.
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra W;\n}\n"
               :: "r"(bar) : "memory");
  TS(7);
  if (fin) {
    const uint8_t* rv = smem + OFF_RECV;
    const int fr = tid >> 5;
    float mr[C], lr[C];
    float2 vr[C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const uint8_t* rp = rv + (c * RPC + fr) * RROW;
      const float2 ml = *reinterpret_cast<const float2*>(rp + 2 * D);
      mr[c] = ml.x; lr[c] = ml.y;
      vr[c] = __half22float2(*reinterpret_cast<const __half2*>(rp + 2 * fd));
    }
    float mmax = -INFINITY;
#pragma unroll
    for (int c = 0; c < C; ++c) mmax = fmaxf(mmax, mr[c]);
    const float msafe = mmax == -INFINITY ? 0.f : mmax;
    float lsum = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const float wgt = lr[c] * ex2(mr[c] - msafe);
      lsum += wgt;
      a0 += vr[c].x * wgt; a1 += vr[c].y * wgt;
    }
    const float inv = lsum > 0.f ? v_scale / lsum : 0.f;
    a0 *= inv; a1 *= inv;
    float ss = a0 * a0 + a1 * a1;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    const float rr = rsqrtf(ss / D + 1e-5f);
    const __nv_bfloat162 o2 = __floats2bfloat162_rn(a0 * rr / (1.f + __expf(-gate.x)), a1 * rr / (1.f + __expf(-gate.y)));
    *reinterpret_cast<__nv_bfloat162*>(p.out + ((int64_t)b * L + ft) * p.hq * D + fqh * D + fd) = o2;
  }
  TS(8);
}

}  // namespace sv

namespace sv8 {

__device__ const float c_inv_freq[32] = {__INVF__};
constexpr int D = 64, HKV = 2, G = 8, L = 8;
constexpr int C = 8;                                 // CTAs per cluster
constexpr int KG = 8;                              // key groups (RGS warps each)
constexpr int NHALF = 4;                        // clusters per KV head, each with 8 / NHALF tokens
constexpr int RGS = 4 / NHALF;                          // row groups (2 tokens x 8 heads) per CTA
constexpr int NWK = RGS * KG, NT = (NWK + 2) * 32;      // key warps, the aux warp, (mk_Lprep) the prep warp
constexpr int CRW = 16 / RGS, CPW = CRW * 8 / 32;       // block rows copied per warp; copies per lane per block
constexpr int CHUNK = 256;                        // cached keys per CTA
constexpr int NBUF = 2;                          // ring of K/V blocks per key group
constexpr int MB = 16;                                  // keys per block
constexpr int GKEYS = CHUNK / KG, NBK = GKEYS / MB;     // keys and blocks per key group
static_assert(GKEYS % MB == 0 && NBK >= 1, "a key group's keys must be whole 16-key blocks");
static_assert(NBUF >= 2, "the ring refills the previous block's buffer");
constexpr int RB = D;                                   // bytes per key row in shared memory (one head)
constexpr int BLK = MB * RB;                            // 1 KB per tensor per block
constexpr int GRP_SMEM = 2 * NBUF * BLK;
constexpr int NR = 2 * RGS * G;                         // partial rows per CTA: token-major (row = 8 t + head)
constexpr int RPC = NR / C;                             // output rows per owner (every rank owns some)
static_assert(NR % C == 0, "C must divide 64");
static_assert(RPC * 32 <= NT, "an owner needs a thread per (row, dim pair)");
constexpr int PART = D + 4;                             // a row's partial: o[64], m, l (16-byte rows)
constexpr int OFF_NEW = KG * GRP_SMEM;                  // the new keys' K and V tile (rows 8 .. 15 zero)
constexpr int HROW = 160;                               // a partial row: o / l in FP16 (128 B), m, l (floats), pad
constexpr int OFF_RED = OFF_NEW + 2 * BLK;              // [KG + 1][NR] rows of HROW bytes
constexpr int OFF_QA = OFF_RED + (KG + 1) * NR * HROW;  // rank 0: key group 0's query fragments for the aux warp
constexpr int OFF_RECV = OFF_QA + RGS * 16 * 32 * 4;   // [C][RPC] rows pushed by the cluster
constexpr int RROW = 144;                               // a pushed row: o / l in FP16 (128 B), then m, l (floats)
constexpr int OFF_Q = OFF_RECV + C * RPC * RROW;       // the CTA's query rows: [2 RGS tokens][8 heads][64] BF16
constexpr int QTOK = G * D * 2;                         // 1 KB per token
constexpr int OFF_BAR = OFF_Q + 2 * RGS * QTOK;
constexpr int SMEM = OFF_BAR + 24;                   // receive barrier, the queries' barrier, (mk_b1x S8D) the new-key tile's
constexpr uint32_t RECV_BYTES = C * RPC * (2 * D + 8);  // what the pushes write
constexpr float THR = 8.f;                              // lazy max: raise a row's max when it grows by 2^8
constexpr bool SVLONES = true;                   // block2's row sums by MMAs against a ones tile

__device__ unsigned long long g_ts[64][16];
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
#define TS(k) do { if (0 && tid == 0 && blockIdx.z == 0 && blockIdx.y == 0) g_ts[rank][k] = gtime(); } while (0)

struct Params {
  const __nv_bfloat16* qkv; int64_t qkv_stride;
  uint8_t* kc; uint8_t* vc;
  const int* pt; int64_t pt_stride;
  const int* seq_lens; const int64_t* cache_loc;
  const float* k_scale; const float* v_scale; const float* inv_freq;   // (mk_b1x INVP)
  __nv_bfloat16* out;
  int page_shift, window, hq;
  float qk_scale;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// 64-byte rows: chunk c of row r at c ^ ((r >> 1) & 3), so eight rows of one chunk hit distinct banks.
__device__ __forceinline__ int swz(int r, int byte) { return r * RB + ((((byte >> 4) ^ ((r >> 1) & 3)) << 4) | (byte & 15)); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
  int n = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ uint32_t prmt(uint32_t x, uint32_t sel) {
  uint32_t r; asm("prmt.b32 %0, %1, 0, %2;\n" : "=r"(r) : "r"(x), "r"(sel)); return r;
}
// Two E4M3 bytes each in the low and high halves of x -> two FP16x2.
__device__ __forceinline__ void e4m3x4_to_h2x2(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{ .reg .b16 a, b; mov.b32 {a, b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b; }\n"
      : "=r"(lo), "=r"(hi) : "r"(x));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint32_t f32x2_to_e4m3x2(float lo, float hi) {   // low 16 bits
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
// cos and sin of the reference's FP32 angle pos * inv_freq, reduced mod 2*pi in three FMA steps (2*pi = c1 + c2 + c3,
// c1 exact in 8 bits: k * c1 is exact for |k| < 2^15; error < 3e-7 rad for positions below 600K).
__device__ __forceinline__ void rope_cs(int pos, float inv, float& c, float& s) {
  const float ang = (float)pos * inv;
  const float k = rintf(ang * 0.15915494309189535f);
  float r = fmaf(-k, 6.28125f, ang);
  r = fmaf(-k, 0x1.fb5444p-10f, r);
  r = fmaf(-k, 0x1.68cp-37f, r);
  __sincosf(r, &s, &c);
}
__device__ __forceinline__ uint32_t mapa(uint32_t addr, int rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank)); return r;
}
__device__ __forceinline__ void st_async2(uint32_t raddr, float a, float b, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
               :: "r"(raddr), "f"(a), "f"(b), "r"(rbar) : "memory");
}
__device__ __forceinline__ void st_async2u(uint32_t raddr, uint32_t a, uint32_t b, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];\n"
               :: "r"(raddr), "r"(a), "r"(b), "r"(rbar) : "memory");
}
__device__ __forceinline__ void st_async4(uint32_t raddr, float a, float b, float c, float d, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(raddr), "f"(a), "f"(b), "f"(c), "f"(d), "r"(rbar) : "memory");
}
__device__ __forceinline__ void st_async4u(uint32_t raddr, uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(raddr), "r"(a), "r"(b), "r"(c), "r"(d), "r"(rbar) : "memory");
}
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
// A row's partial (dims 16u + 4tig .. +3 of rows gid / gid + 8 as in State), normalized, FP16, at rp (HROW layout).
__device__ __forceinline__ void put_row(uint8_t* rp, const float (&o)[4][2][4], int hr, float m, float l, int tig) {
  const float inv = l > 0.f ? 1.f / l : 0.f;
#pragma unroll
  for (int u = 0; u < 4; ++u)
    *reinterpret_cast<uint2*>(rp + (16 * u + 4 * tig) * 2) =
        make_uint2(pack_h2(o[u][0][2 * hr] * inv, o[u][1][2 * hr] * inv), pack_h2(o[u][0][2 * hr + 1] * inv, o[u][1][2 * hr + 1] * inv));
  if (tig == 0) *reinterpret_cast<float2*>(rp + 2 * 64) = make_float2(m, l);
}
__device__ __forceinline__ float2 h2f(uint32_t x) { return __half22float2(*reinterpret_cast<__half2*>(&x)); }
__device__ __forceinline__ void cp_wait_n(int n) {
  switch (n) {
    case 0: cp_wait<0>(); break; case 1: cp_wait<1>(); break; case 2: cp_wait<2>(); break; case 3: cp_wait<3>(); break;
    case 4: cp_wait<4>(); break; case 5: cp_wait<5>(); break; case 6: cp_wait<6>(); break; default: cp_wait<7>(); break;
  }
}
__device__ __forceinline__ void load_row16(float (&x)[16], const __nv_bfloat16* row, int tig) {
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint2 v = *reinterpret_cast<const uint2*>(row + 16 * k + tig * 4);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    x[4 * k] = f0.x; x[4 * k + 1] = f0.y; x[4 * k + 2] = f1.x; x[4 * k + 3] = f1.y;
  }
}
// x[16] = dims 16k + 4tig + e of one row of 64: RMS-normalized (over the quad), then rotated; lane l of the warp holds
// cos / sin of frequency l at the row's position (pair 8k + 2tig + pr is fetched by shuffle).
__device__ __forceinline__ void norm_rope_t(float (&x)[16], float cl, float sl, int tig) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffff, ss, 1);
  ss += __shfl_xor_sync(0xffffffff, ss, 2);
  const float r = rsqrtf(ss / D + 1e-5f);
#pragma unroll
  for (int k = 0; k < 4; ++k)
#pragma unroll
    for (int pr = 0; pr < 2; ++pr) {
      const float c = __shfl_sync(0xffffffff, cl, 8 * k + 2 * tig + pr);
      const float s = __shfl_sync(0xffffffff, sl, 8 * k + 2 * tig + pr);
      const float e0 = x[4 * k + 2 * pr] * r, e1 = x[4 * k + 2 * pr + 1] * r;
      x[4 * k + 2 * pr] = e0 * c - e1 * s;
      x[4 * k + 2 * pr + 1] = e0 * s + e1 * c;
    }
}
// x[16] = dims 16k + 4tig + e of one row of 64: RMS-normalized (over the quad), then rotated at position pos.
__device__ __forceinline__ void norm_rope(float (&x)[16], int pos, const float (&fq)[8]) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffff, ss, 1);
  ss += __shfl_xor_sync(0xffffffff, ss, 2);
  const float r = rsqrtf(ss / D + 1e-5f);
#pragma unroll
  for (int k = 0; k < 4; ++k)
#pragma unroll
    for (int pr = 0; pr < 2; ++pr) {
      float c, s;
      rope_cs(pos, fq[2 * k + pr], c, s);
      const float e0 = x[4 * k + 2 * pr] * r, e1 = x[4 * k + 2 * pr + 1] * r;
      x[4 * k + 2 * pr] = e0 * c - e1 * s;
      x[4 * k + 2 * pr + 1] = e0 * s + e1 * c;
    }
}

struct State {
  float o[4][2][4];   // O fragments: 16-dim chunk u, dims 16u + {2gid | 2gid+1} n-tile, (row gid | gid+8) x (n 2tig, 2tig+1)
  float m[2];         // running max (exponent units) of rows gid, gid + 8; equal across the quad
  float l[2];         // this lane's part of the row sums
};

// One 16-key block for this warp's 16 rows (token t0 = rows gid, t0 + 1 = rows gid + 8). Keys k >= nvalid are
// masked, and for row half hr key k is masked when k < lim[hr] (window edge) or, with causal, when k > t0 + hr.
// qa: FP16 A fragments of the queries per 16-dim k-step, dims permuted as the K fragments come out of ldmatrix.
__device__ __forceinline__ void block(uint32_t kst, uint32_t vst, const uint32_t (&qa)[4][4], int lane, int nvalid,
                                      int lim0, int lim1, bool causal, int t0, float escale, State& st) {
  const int gid = lane >> 2, tig = lane & 3;
  const int mi = lane >> 3, rr = lane & 7, lrow = rr + 8 * (mi & 1);
  float s[2][4];        // S n-tile nt (keys 8nt + 2tig, +1): rows gid (0, 1), gid + 8 (2, 3)
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    uint32_t r[4];      // (keys 0-7 | 8-15) x (chunk 2kk | 2kk+1): lane = key gid (+8), dims 4tig .. 4tig+3 of the chunk
    ldsm_x4(r, kst + swz(lrow, (2 * kk + (mi >> 1)) * 16));
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        uint32_t b0, b1;
        e4m3x4_to_h2x2(r[2 * c + nt], b0, b1);
        mma_f16(s[nt], qa[2 * kk + c], b0, b1);
      }
  }
  bool over = false;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int k = 8 * nt + 2 * tig + (e & 1), hr = e >> 1;
      const bool ok = k < nvalid && k >= (hr ? lim1 : lim0) && !(causal && k > t0 + hr);
      s[nt][e] = ok ? s[nt][e] * escale : -INFINITY;
      over |= s[nt][e] > st.m[hr] + THR;
    }
  if (__any_sync(0xffffffff, over)) {
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      float bm = fmaxf(fmaxf(s[0][2 * hr], s[0][2 * hr + 1]), fmaxf(s[1][2 * hr], s[1][2 * hr + 1]));
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 1));
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 2));
      if (bm > st.m[hr] + THR) {
        const float alpha = ex2(st.m[hr] - bm);          // 0 while the max was -inf
        st.m[hr] = bm;
        st.l[hr] *= alpha;
#pragma unroll
        for (int u = 0; u < 4; ++u)
#pragma unroll
          for (int pa = 0; pa < 2; ++pa) { st.o[u][pa][2 * hr] *= alpha; st.o[u][pa][2 * hr + 1] *= alpha; }
      }
    }
  }
  const float m0 = st.m[0] == -INFINITY ? 0.f : st.m[0];
  const float m1 = st.m[1] == -INFINITY ? 0.f : st.m[1];
  float p[2][4];
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    p[nt][0] = ex2(s[nt][0] - m0); p[nt][1] = ex2(s[nt][1] - m0);
    p[nt][2] = ex2(s[nt][2] - m1); p[nt][3] = ex2(s[nt][3] - m1);
  }
  st.l[0] += p[0][0] + p[0][1] + p[1][0] + p[1][1];
  st.l[1] += p[0][2] + p[0][3] + p[1][2] + p[1][3];
  uint32_t pa[4];       // P as the A fragment of the 16-key k-step
  pa[0] = pack_h2(p[0][0], p[0][1]); pa[1] = pack_h2(p[0][2], p[0][3]);
  pa[2] = pack_h2(p[1][0], p[1][1]); pa[3] = pack_h2(p[1][2], p[1][3]);
#pragma unroll
  for (int mp = 0; mp < 2; ++mp) {
    uint32_t r[4];      // transposed (keys 0-7 | 8-15) x (chunk 2mp | 2mp+1): bytes V[2tig][2gid], V[2tig][2gid+1], V[2tig+1][2gid], V[2tig+1][2gid+1]
    ldsm_x4_t(r, vst + swz(lrow, (2 * mp + (mi >> 1)) * 16));
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      uint32_t lo0, hi0, lo1, hi1;
      e4m3x4_to_h2x2(prmt(r[2 * c], 0x3120), lo0, hi0);       // keys 2tig, 2tig+1 of dims 2gid (lo), 2gid+1 (hi)
      e4m3x4_to_h2x2(prmt(r[2 * c + 1], 0x3120), lo1, hi1);   // keys 8 + 2tig, 9 + 2tig
      mma_f16(st.o[2 * mp + c][0], pa, lo0, lo1);
      mma_f16(st.o[2 * mp + c][1], pa, hi0, hi1);
    }
  }
}

// block() over a key group's two 16-key blocks at once (tiles kst and kst + BLK, V at vst and vst + BLK): the four S
// n-tiles' mma chains run side by side, one vote and one max raise per 32 keys, the P.V k-steps back to back.
// FIRST: the state is empty (max -inf, sums 0): no vote, nothing to rescale. LONES: row sums by MMAs against a ones tile.
template <bool FIRST, bool LONES>
__device__ __forceinline__ void block2(uint32_t kst, uint32_t vst, const uint32_t (&qa)[4][4], int lane, int nvalid,
                                       int lim0, int lim1, float escale, State& st) {
  const int gid = lane >> 2, tig = lane & 3;
  const int mi = lane >> 3, rr = lane & 7, lrow = rr + 8 * (mi & 1);
  uint32_t rv[2][2][4];
#pragma unroll
  for (int sb = 0; sb < 2; ++sb)
#pragma unroll
    for (int mp = 0; mp < 2; ++mp) ldsm_x4_t(rv[sb][mp], vst + sb * BLK + swz(lrow, (2 * mp + (mi >> 1)) * 16));
  uint32_t r[2][2][4];
#pragma unroll
  for (int sb = 0; sb < 2; ++sb)
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) ldsm_x4(r[sb][kk], kst + sb * BLK + swz(lrow, (2 * kk + (mi >> 1)) * 16));
  float s[4][4], s2[4][4];  // S n-tile nt (keys 8nt + 2tig, +1): rows gid (0, 1), gid + 8 (2, 3); s: k-steps 0, 1, s2: 2, 3
#pragma unroll
  for (int nt = 0; nt < 4; ++nt)
#pragma unroll
    for (int e = 0; e < 4; ++e) s[nt][e] = s2[nt][e] = 0.f;
#pragma unroll
  for (int kk = 0; kk < 2; ++kk)
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
      for (int sb = 0; sb < 2; ++sb)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          uint32_t b0, b1;
          e4m3x4_to_h2x2(r[sb][kk][2 * c + nt], b0, b1);
          mma_f16(kk == 0 ? s[2 * sb + nt] : s2[2 * sb + nt], qa[2 * kk + c], b0, b1);
        }
#pragma unroll
  for (int nt = 0; nt < 4; ++nt)
#pragma unroll
    for (int e = 0; e < 4; ++e) s[nt][e] += s2[nt][e];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int k = 8 * nt + 2 * tig + (e & 1), hr = e >> 1;
      const bool ok = k < nvalid && k >= (hr ? lim1 : lim0);
      s[nt][e] = ok ? s[nt][e] * escale : -INFINITY;
    }
  if (FIRST) {
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      float bm = fmaxf(fmaxf(fmaxf(s[0][2 * hr], s[0][2 * hr + 1]), fmaxf(s[1][2 * hr], s[1][2 * hr + 1])),
                       fmaxf(fmaxf(s[2][2 * hr], s[2][2 * hr + 1]), fmaxf(s[3][2 * hr], s[3][2 * hr + 1])));
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 1));
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 2));
      st.m[hr] = bm;
    }
  } else {
    bool over = false;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) over |= s[nt][e] > st.m[e >> 1] + THR;
    if (__any_sync(0xffffffff, over)) {
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        float bm = fmaxf(fmaxf(fmaxf(s[0][2 * hr], s[0][2 * hr + 1]), fmaxf(s[1][2 * hr], s[1][2 * hr + 1])),
                         fmaxf(fmaxf(s[2][2 * hr], s[2][2 * hr + 1]), fmaxf(s[3][2 * hr], s[3][2 * hr + 1])));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 1));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 2));
        if (bm > st.m[hr] + THR) {
          const float alpha = ex2(st.m[hr] - bm);          // 0 while the max was -inf
          st.m[hr] = bm;
          st.l[hr] *= alpha;
#pragma unroll
          for (int u = 0; u < 4; ++u)
#pragma unroll
            for (int pa = 0; pa < 2; ++pa) { st.o[u][pa][2 * hr] *= alpha; st.o[u][pa][2 * hr + 1] *= alpha; }
        }
      }
    }
  }
  const float m0 = st.m[0] == -INFINITY ? 0.f : st.m[0];
  const float m1 = st.m[1] == -INFINITY ? 0.f : st.m[1];
  float p[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    p[nt][0] = ex2(s[nt][0] - m0); p[nt][1] = ex2(s[nt][1] - m0);
    p[nt][2] = ex2(s[nt][2] - m1); p[nt][3] = ex2(s[nt][3] - m1);
  }
  if (!LONES) {
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      st.l[0] += p[nt][0] + p[nt][1];
      st.l[1] += p[nt][2] + p[nt][3];
    }
  }
  uint32_t pa[2][4];    // P as the A fragments of the two 16-key k-steps
#pragma unroll
  for (int sb = 0; sb < 2; ++sb) {
    pa[sb][0] = pack_h2(p[2 * sb][0], p[2 * sb][1]); pa[sb][1] = pack_h2(p[2 * sb][2], p[2 * sb][3]);
    pa[sb][2] = pack_h2(p[2 * sb + 1][0], p[2 * sb + 1][1]); pa[sb][3] = pack_h2(p[2 * sb + 1][2], p[2 * sb + 1][3]);
  }
#pragma unroll
  for (int sb = 0; sb < 2; ++sb)
#pragma unroll
    for (int mp = 0; mp < 2; ++mp)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        uint32_t lo0, hi0, lo1, hi1;
        e4m3x4_to_h2x2(prmt(rv[sb][mp][2 * c], 0x3120), lo0, hi0);
        e4m3x4_to_h2x2(prmt(rv[sb][mp][2 * c + 1], 0x3120), lo1, hi1);
        mma_f16(st.o[2 * mp + c][0], pa[sb], lo0, lo1);
        mma_f16(st.o[2 * mp + c][1], pa[sb], hi0, hi1);
      }
  if (LONES) {                                                 // C = P x ones: every column holds the row sums
    float lc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int sb = 0; sb < 2; ++sb) mma_f16(lc, pa[sb], 0x3C003C00u, 0x3C003C00u);
    st.l[0] += lc[0];
    st.l[1] += lc[2];
  }
}

template <int P1, int PF = 0>   // 1: pages of one row (the page-table entry is the row); PF (mk_ptpf2): prefetch the page-table row
__global__ void __cluster_dims__(C, 1, 1) __launch_bounds__(NT) verify_kernel(Params p) {
  extern __shared__ __align__(128) uint8_t smem_dyn[];
  uint32_t sbx_ = smem_u32(smem_dyn);                          // (mk_cepi2 SB) the shared window's base, read once and kept: ptxas
  asm volatile("" : "+r"(sbx_));                               // otherwise re-reads SR_CgaCtaId (~0.1 us) for later shared accesses
  uint8_t* const smem = reinterpret_cast<uint8_t*>(__cvta_shared_to_generic(sbx_));
  const int rank = blockIdx.x, h = blockIdx.y / NHALF, half = blockIdx.y % NHALF, b = blockIdx.z;
  int seq0;                                                    // (mk_Lprep SEQ0) seq_lens first: its DRAM trip under the setup
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(seq0) : "l"(p.seq_lens + b));
  const int t0 = half * 2 * RGS;                               // this cluster's first token
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int gid = lane >> 2, tig = lane & 3;
  const int rg = w % RGS, kg = w / RGS;                        // key warps: row group (tokens t0 + 2rg, +1), key group
  const uint32_t bar = smem_u32(smem + OFF_BAR);
  TS(0);
  const uint32_t qbar = bar + 8;
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(bar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(RECV_BYTES) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(qbar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(qbar), "r"((uint32_t)(2 * RGS * QTOK)) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(bar + 16) : "memory");   // (mk_b1x S8D) rank 0's tile: 8 pushed rows
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar + 16), "r"((uint32_t)(L * 2 * D)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncwarp();
  if (w == 0) named_arrive(3 + KG, 64);           // (mk_Lprep) the barriers exist: the prep warp may wait on qbar
  if (tid < 2 * RGS) {                           // token t0 + tid's 8 query heads of this KV head: one 1 KB bulk copy
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 :: "r"(smem_u32(smem + OFF_Q) + tid * QTOK),
                    "l"(p.qkv + ((int64_t)blockIdx.z * L + half * 2 * RGS + tid) * p.qkv_stride + blockIdx.y / NHALF * G * D),
                    "r"((uint32_t)QTOK), "r"(qbar) : "memory");
  }
  cluster_arrive_relaxed();                                    // with the init fence: the barrier exists before anyone pushes to it

  const int seq = seq0;
  const __nv_bfloat16* qbase = p.qkv + (int64_t)b * L * p.qkv_stride;
  const bool aux = w == NWK, aux0 = aux && rank < RGS;       // rank r < RGS: the new-key block of row group r
  // Raw loads first, all unconditional (no branch for the compiler to park their uses in, so the page-table loads
  // below are not held up behind them): rows A / B = this warp's query rows (tokens 2rg, 2rg + 1, head h G + gid),
  // or for the aux warp the new key / value of token gid; this lane's RoPE frequency; the gate of its output row.
  // (mk_b1x S8D) the aux warp's new token (token rank): K / V dims 2 lane, 2 lane + 1
  const __nv_bfloat16* rk = qbase + (int64_t)rank * p.qkv_stride + (p.hq + h) * D + 2 * lane;
  const uint32_t kw = aux ? *reinterpret_cast<const uint32_t*>(rk) : 0u;
  const uint32_t vw = aux ? *reinterpret_cast<const uint32_t*>(rk + HKV * D) : 0u;
  const float fl = __ldg(p.inv_freq + lane);                   // (mk_b1x INVP)
  float ks_aux = 1.f, vs_aux = 1.f;
  if (aux) { ks_aux = *p.k_scale; vs_aux = *p.v_scale; }   // the aux's scales, at entry (mk_b1x S8D: every rank's)
  if (w == NWK + 1) {                            // (mk_Lprep) the prep warp: the CTA's FP16 query fragments, once
    if (PF && lane == 0) {                    // (mk_ptpf2) this CTA's share of the request's page-table row: one bulk L2 prefetch
      const uint32_t bytes = (uint32_t)p.pt_stride * 4u;   // the host takes PF only for whole rows of <= PF_MAX bytes
      const uint64_t r0 = reinterpret_cast<uint64_t>(p.pt + (int64_t)b * p.pt_stride);
      const uint64_t a0 = (r0 + 15) & ~(uint64_t)15;          // 16-byte chunks inside the row only (an unaligned head / tail
      const uint64_t a1 = (r0 + bytes) & ~(uint64_t)15;       // stays out: no byte past the tensor)
      const uint32_t len = a1 > a0 ? (uint32_t)(a1 - a0) : 0u;
      constexpr uint32_t NSH = C * HKV * NHALF;                      // CTAs sharing the row
      const uint32_t per = (len + NSH * 16u - 1u) / (NSH * 16u) * 16u, off = (blockIdx.y * C + rank) * per;
      if (off < len)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(a0 + off), "r"(min(per, len - off)) : "memory");
    }
    named_sync(3 + KG, 64);                      // thread 0's mbarrier inits are done
    asm volatile("{\n .reg .pred q;\n W: mbarrier.try_wait.parity.shared::cta.b64 q, [%0], 0;\n @!q bra W;\n}\n" :: "r"(qbar) : "memory");
#pragma unroll
    for (int g2 = 0; g2 < RGS; ++g2) {
      float y0[16], y1[16];
      const uint8_t* qa_row = smem + OFF_Q + (2 * g2) * QTOK + gid * D * 2;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint2 va = *reinterpret_cast<const uint2*>(qa_row + (16 * k + tig * 4) * 2);
        const uint2 vb = *reinterpret_cast<const uint2*>(qa_row + QTOK + (16 * k + tig * 4) * 2);
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&va.x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&va.y));
        const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.x));
        const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.y));
        y0[4 * k] = a0.x; y0[4 * k + 1] = a0.y; y0[4 * k + 2] = a1.x; y0[4 * k + 3] = a1.y;
        y1[4 * k] = b0.x; y1[4 * k + 1] = b0.y; y1[4 * k + 2] = b1.x; y1[4 * k + 3] = b1.y;
      }
      float c0, s0, c1, s1;
      rope_cs(seq + t0 + 2 * g2, fl, c0, s0);
      rope_cs(seq + t0 + 2 * g2 + 1, fl, c1, s1);
      norm_rope_t(y0, c0, s0, tig);
      norm_rope_t(y1, c1, s1, tig);
      uint32_t* qs = reinterpret_cast<uint32_t*>(smem + OFF_QA) + g2 * 16 * 32 + lane;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        qs[(4 * k) * 32] = pack_h2(y0[4 * k], y0[4 * k + 1]);
        qs[(4 * k + 1) * 32] = pack_h2(y1[4 * k], y1[4 * k + 1]);
        qs[(4 * k + 2) * 32] = pack_h2(y0[4 * k + 2], y0[4 * k + 3]);
        qs[(4 * k + 3) * 32] = pack_h2(y1[4 * k + 2], y1[4 * k + 3]);
      }
    }
    named_arrive(2 + KG, (NWK + 1) * 32);        // the key warps' fragments
    if (rank < RGS) named_arrive(1 + KG, 64);    // rank 0's aux warp (the new-key block)
    cluster_wait();
  }                                              // then on to the kernel's one __syncthreads()
  // Owner rows: rank r owns partial rows RPC r .. (token t = row >> 3, head row & 7).
  const bool fin = tid < RPC * 32;
  const int frow = rank * RPC + (tid >> 5), fd = 2 * lane, ft = t0 + (frow >> 3), fqh = h * G + (frow & 7);
  uint32_t graw = 0;
  if (fin) graw = *reinterpret_cast<const uint32_t*>(qbase + (int64_t)ft * p.qkv_stride + (p.hq + 2 * HKV) * D + fqh * D + fd);
  const int lo = p.window > 0 ? max(seq - p.window + 1, 0) : 0;
  const int start = lo + rank * CHUNK;
  const int end = min(start + CHUNK, seq);
  const int gstart = start + kg * GKEYS;
  const int gend = aux ? gstart : min(gstart + GKEYS, end);
  const int nmb = gend > gstart ? (gend - gstart + MB - 1) / MB : 0;
  const uint32_t kst = smem_u32(smem) + kg * GRP_SMEM, vst = kst + NBUF * BLK;
  // Copies: warp rg of a group copies rows CRW rg .. of each block; slot s = lane + 32 i: tensor s / (4 CRW) (K, V),
  // row CRW rg + (s % (4 CRW)) / 4, 16-byte chunk s % 4.
  int crow[CPW];
  bool cv[CPW];
#pragma unroll
  for (int i = 0; i < CPW; ++i) {
    const int sl = lane + 32 * i;
    cv[i] = sl >= 4 * CRW;
    crow[i] = CRW * rg + ((sl % (4 * CRW)) >> 2);
  }
  const int cch = lane & 3;
  const int pmask = (1 << p.page_shift) - 1;
  constexpr int KH = CPW / 2;                                  // (mk_sv8dd) copies a lane a tensor: V's rows are K's
  static_assert(16 * CPW == 4 * CRW, "slots lane + 32 i and lane + 32 (i + KH) hold the same row");
  int e[NBK][KH];                                              // (mk_sv8dd) one entry a key
  {
    const int* ptb = p.pt + (int64_t)b * p.pt_stride;
#pragma unroll
    for (int j = 0; j < NBK; ++j)
#pragma unroll
      for (int i = 0; i < KH; ++i) {
        const int key = gstart + j * MB + crow[i];
        e[j][i] = key < gend ? __ldg(ptb + (P1 ? key : (key >> p.page_shift))) : -1;
      }
  }
  __syncwarp();                                                // all page-table loads issued here (ptxas would sink them)
  float x0[16], x1[16];                                        // (mk_b1x S8D) the key warps' query rows (filled below)
  const float2 gate = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw));
  auto issue = [&](int j) {
    if (j < NBK) {                               // past the range too (zero-fill): block2 reads both buffers' V
#pragma unroll
      for (int i = 0; i < KH; ++i) {             // (mk_sv8dd) row crow[i]: its K copy, then its V copy (one entry)
        const int key = gstart + j * MB + crow[i];
        const uint32_t dk = kst + swz(crow[i], cch * 16) + (j % NBUF) * BLK, dv = dk + NBUF * BLK;
        const uint64_t kb = reinterpret_cast<uint64_t>(p.kc + h * D + cch * 16);
        const uint64_t vb = reinterpret_cast<uint64_t>(p.vc + h * D + cch * 16);
        uint64_t ka, va;
        if (P1) {                                                // row = entry
          const uint32_t rr = e[j][i] < 0 ? 0u : (uint32_t)e[j][i];
          ka = kb + (uint64_t)rr * (uint64_t)(HKV * D);
          va = vb + (uint64_t)rr * (uint64_t)(HKV * D);
        } else {
          const int64_t row = e[j][i] < 0 ? 0 : ((int64_t)e[j][i] << p.page_shift) + (key & pmask);
          ka = kb + (uint64_t)(row * (HKV * D));
          va = vb + (uint64_t)(row * (HKV * D));
        }
        cp_async16(dk, reinterpret_cast<const void*>(ka), e[j][i] >= 0);
        cp_async16(dv, reinterpret_cast<const void*>(va), e[j][i] >= 0);
      }
    }
    cp_commit();
  };
  // Every block of the group goes out now (NBK <= NBUF: no ring refill), so their DRAM round trips overlap.
  static_assert(NBK <= NBUF, "every block's copies in flight at once");
  if (w < NWK) {                                 // (mk_Lprep) key warps only (not the aux or prep warp)
#pragma unroll
    for (int j = 0; j < NBK; ++j) issue(j);
  }
  TS(1);
  // The queries (normalized, rotated, FP16 A fragments: rows gid (x0), gid + 8 (x1)) while the first copies fly.
  uint32_t qa[4][4];
  if (w < NWK) {                                 // (mk_Lprep) the prep warp's fragments of this row group
    named_sync(2 + KG, (NWK + 1) * 32);
    const uint32_t* qs = reinterpret_cast<const uint32_t*>(smem + OFF_QA) + rg * 16 * 32 + lane;
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
      for (int e = 0; e < 4; ++e) qa[k][e] = qs[(4 * k + e) * 32];
  }
  TS(2);
  if (w < NWK) cluster_wait();                                 // done here, while the copies fly (the prep warp: in its branch)
  const float k_scale = *p.k_scale, v_scale = *p.v_scale;
  const float escale = p.qk_scale * k_scale;
  uint8_t* redh = smem + OFF_RED;                              // [KG + 1][NR] rows of HROW bytes
  if (w < NWK) {                                 // (mk_Lprep) key warps
    State st;
    st.m[0] = st.m[1] = -INFINITY;
    st.l[0] = st.l[1] = 0.f;
#pragma unroll
    for (int u = 0; u < 4; ++u)
#pragma unroll
      for (int pa = 0; pa < 2; ++pa) st.o[u][pa][0] = st.o[u][pa][1] = st.o[u][pa][2] = st.o[u][pa][3] = 0.f;
    // Window edge: key position q is visible to token t iff q >= seq + t - (window - 1).
    const int wedge = p.window > 0 ? seq - p.window + 1 : -0x40000000;
    // The group's two blocks together (both buffers of the ring, every copy in flight from the start).
    static_assert(NBK == 2 && NBUF == 2, "block2 takes the group's whole ring");
    cp_wait_n(0);                                              // this warp's copies of both blocks
    named_sync(1 + kg, RGS * 32);                              // the group's copies
    TS(3);
    if (nmb > 0)
      block2<true, SVLONES>(kst, vst, qa, lane, min(2 * MB, gend - gstart), wedge + t0 + 2 * rg - gstart, wedge + t0 + 2 * rg + 1 - gstart,
             escale, st);
    TS(4);
    // Rows 8 t + gid for t = 2rg (half 0: rows gid) and 2rg + 1 (half 1: gid + 8); the lane holds dims 16u + 4tig .. +3.
    // Key groups >= 1 leave their partials for key group 0, which merges them in registers and pushes the CTA's rows.
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      if (!SVLONES) {
        st.l[hr] += __shfl_xor_sync(0xffffffff, st.l[hr], 1);
        st.l[hr] += __shfl_xor_sync(0xffffffff, st.l[hr], 2);
      }
    }
#pragma unroll
    for (int hr = 0; hr < 2; ++hr)                            // every key warp leaves its rows, normalized, FP16
      put_row(redh + (kg * NR + 8 * (2 * rg + hr) + gid) * HROW, st.o, hr, st.m[hr], st.l[hr], tig);
  } else if (aux) {
    // (mk_b1x S8D) Every rank's aux warp takes one new token (token = rank: C = L), two dims a lane: K normalized and
    // rotated at seq + rank (pair 2 lane, 2 lane + 1 at frequency lane), K and V quantized, stored to the cache
    // (half-0 clusters) and pushed into rank 0's new-key tile with complete-tx on its tile barrier.
    const int tk = rank;
    const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw));
    const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw));
    float ss = kf.x * kf.x + kf.y * kf.y;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    const float rn = rsqrtf(ss / D + 1e-5f);
    float cs, sn;
    rope_cs(seq + tk, fl, cs, sn);
    const float e0 = kf.x * rn, e1 = kf.y * rn;
    const float ki = 1.f / ks_aux, vi = 1.f / vs_aux;
    const uint32_t k8 = f32x2_to_e4m3x2((e0 * cs - e1 * sn) * ki, (e0 * sn + e1 * cs) * ki);
    const uint32_t v8 = f32x2_to_e4m3x2(vf.x * vi, vf.y * vi);
    const uint32_t kq = k8 | (__shfl_xor_sync(0xffffffff, k8, 1) << 16);   // even lanes: dims 2 lane .. 2 lane + 3
    const uint32_t vq = v8 | (__shfl_xor_sync(0xffffffff, v8, 1) << 16);
    cluster_wait();                                            // rank 0's tile barrier exists
    if ((lane & 1) == 0) {
      if (half == 0) {                                         // one cluster per head stores the new entries
        const int64_t crw = p.cache_loc[b * L + tk];
        *reinterpret_cast<uint32_t*>(p.kc + crw * (HKV * D) + h * D + 2 * lane) = kq;
        *reinterpret_cast<uint32_t*>(p.vc + crw * (HKV * D) + h * D + 2 * lane) = vq;
      }
      const uint32_t rbar = mapa(bar + 16, 0);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
                   :: "r"(mapa(sbx_ + OFF_NEW + swz(tk, 2 * lane), 0)), "r"(kq), "r"(rbar) : "memory");
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
                   :: "r"(mapa(sbx_ + OFF_NEW + BLK + swz(tk, 2 * lane), 0)), "r"(vq), "r"(rbar) : "memory");
    }
    if (rank < RGS) {                                          // rank 0: the new-key block over the pushed tile
      uint8_t* nk = smem + OFF_NEW;
      uint8_t* nv = nk + BLK;
#pragma unroll
      for (int k = 0; k < 4; ++k) {                            // rows 8 .. 15: zero (the block's padding keys)
        *reinterpret_cast<uint32_t*>(nk + swz(gid + 8, 16 * k + 4 * tig)) = 0u;
        *reinterpret_cast<uint32_t*>(nv + swz(gid + 8, 16 * k + 4 * tig)) = 0u;
      }
      asm volatile("{\n .reg .pred q;\n W: mbarrier.try_wait.parity.shared::cta.b64 q, [%0], 0;\n @!q bra W;\n}\n" :: "r"(bar + 16) : "memory");
      __syncwarp();                                            // the zero rows, for this warp's own ldmatrix
      named_sync(1 + KG, 64);                                  // key group 0's query fragments of row group rank are in
    // The new-key block for both row groups (rows 8 (2 rg + hr) + gid), into the fifth key-group slot.
    const uint32_t nks = smem_u32(smem + OFF_NEW);
#pragma unroll
    {
      const int g2 = rank;
      uint32_t qn[4][4];
      const uint32_t* qs = reinterpret_cast<const uint32_t*>(smem + OFF_QA) + g2 * 16 * 32 + lane;
#pragma unroll
      for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int e = 0; e < 4; ++e) qn[k][e] = qs[(4 * k + e) * 32];
      State sa;
      sa.m[0] = sa.m[1] = -INFINITY;
      sa.l[0] = sa.l[1] = 0.f;
#pragma unroll
      for (int u = 0; u < 4; ++u)
#pragma unroll
        for (int pa = 0; pa < 2; ++pa) sa.o[u][pa][0] = sa.o[u][pa][1] = sa.o[u][pa][2] = sa.o[u][pa][3] = 0.f;
      block(nks, nks + BLK, qn, lane, L, -0x40000000, -0x40000000, true, t0 + 2 * g2, p.qk_scale * ks_aux, sa);
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        sa.l[hr] += __shfl_xor_sync(0xffffffff, sa.l[hr], 1);
        sa.l[hr] += __shfl_xor_sync(0xffffffff, sa.l[hr], 2);
      }
#pragma unroll
      for (int hr = 0; hr < 2; ++hr)
        put_row(redh + (KG * NR + 8 * (2 * g2 + hr) + gid) * HROW, sa.o, hr, sa.m[hr], sa.l[hr], tig);
    }
      }
  }
  // (mk_b1x S8D) the aux warps waited in their branch, before their pushes
  __syncthreads();                                             // every partial is in
  TS(5);
  // Threads 0 .. 16 NR - 1: merge the key groups' normalized rows of (row q, dims 4j .. 4j + 3), push it in FP16.
  static_assert(NR * 16 <= NT, "(mk_Lsv8m16) 16 threads a row in the CTA merge");
  if (tid < NR * 16) {                                         // (mk_Lsv8m16) 16 threads a row, 4 dims each (the main's M16)
    const int q = tid >> 4, j = tid & 15;
    float mg[KG + 1], lg[KG + 1];
    uint2 og[KG + 1];
#pragma unroll
    for (int g = 0; g <= KG; ++g) {                            // slot KG: rank 0's new-key block (the aux warp)
      const uint8_t* rp = redh + (g * NR + q) * HROW;
      const bool ok = g < KG || (rank < RGS && (q >> 4) == rank);   // slot KG: ranks < RGS, their row group
      const float2 ml = ok ? *reinterpret_cast<const float2*>(rp + 2 * D) : make_float2(-INFINITY, 0.f);
      mg[g] = ml.x; lg[g] = ml.y;
      og[g] = ok ? *reinterpret_cast<const uint2*>(rp + 8 * j) : make_uint2(0u, 0u);
    }
    float mmax = -INFINITY;
#pragma unroll
    for (int g = 0; g <= KG; ++g) mmax = fmaxf(mmax, mg[g]);
    const float msafe = mmax == -INFINITY ? 0.f : mmax;
    float wgt[KG + 1], lsum = 0.f;                             // (mk_b1y S8MRG) the slot weights first, normalized
#pragma unroll
    for (int g = 0; g <= KG; ++g) { wgt[g] = lg[g] * ex2(mg[g] - msafe); lsum += wgt[g]; }
    const float il = lsum > 0.f ? 1.f / lsum : 0.f;
    float a4[4] = {0.f, 0.f, 0.f, 0.f};                        // (mk_Lmrg32) the normalized rows' weighted sum in FP32
#pragma unroll
    for (int g = 0; g <= KG; ++g) {
      const float wg = wgt[g] * il;
      const uint32_t ow2[2] = {og[g].x, og[g].y};
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&ow2[k]));
        a4[2 * k] = fmaf(wg, f.x, a4[2 * k]); a4[2 * k + 1] = fmaf(wg, f.y, a4[2 * k + 1]);
      }
    }
    const __half2 a20 = __floats2half2_rn(a4[0], a4[1]), a21 = __floats2half2_rn(a4[2], a4[3]);   // (mk_Lmrg32) FP16 for the push
    const int own = q / RPC;
    const uint32_t dst = smem_u32(smem + OFF_RECV) + (rank * RPC + q % RPC) * RROW;
    const uint32_t rdst = mapa(dst, own), rbar = mapa(bar, own);
    st_async2(rdst + 8 * j, __uint_as_float(*reinterpret_cast<const uint32_t*>(&a20)),   // (mk_Lsv8m16) the two half2 as one
              __uint_as_float(*reinterpret_cast<const uint32_t*>(&a21)), rbar);         // 8-byte push (bits unchanged)
    if (j == 0) st_async2(rdst + 2 * D, mmax, lsum, rbar);
  }
  TS(6);
  // Owner: wait for the cluster's partials of its rows, merge, normalize, gate, store.
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra W;\n}\n"
               :: "r"(bar) : "memory");
  TS(7);
  if (fin) {
    const uint8_t* rv = smem + OFF_RECV;
    const int fr = tid >> 5;
    float mr[C], lr[C];
    float2 vr[C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const uint8_t* rp = rv + (c * RPC + fr) * RROW;
      const float2 ml = *reinterpret_cast<const float2*>(rp + 2 * D);
      mr[c] = ml.x; lr[c] = ml.y;
      vr[c] = __half22float2(*reinterpret_cast<const __half2*>(rp + 2 * fd));
    }
    float mmax = -INFINITY;
#pragma unroll
    for (int c = 0; c < C; ++c) mmax = fmaxf(mmax, mr[c]);
    const float msafe = mmax == -INFINITY ? 0.f : mmax;
    float lsum = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const float wgt = lr[c] * ex2(mr[c] - msafe);
      lsum += wgt;
      a0 += vr[c].x * wgt; a1 += vr[c].y * wgt;
    }
    const float inv = lsum > 0.f ? v_scale / lsum : 0.f;
    a0 *= inv; a1 *= inv;
    float ss = a0 * a0 + a1 * a1;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    const float rr = rsqrtf(ss / D + 1e-5f);
    const __nv_bfloat162 o2 = __floats2bfloat162_rn(a0 * rr / (1.f + __expf(-gate.x)), a1 * rr / (1.f + __expf(-gate.y)));
    *reinterpret_cast<__nv_bfloat162*>(p.out + ((int64_t)b * L + ft) * p.hq * D + fqh * D + fd) = o2;
  }
  TS(8);
}

}  // namespace sv8

namespace sv8s6 {   // (mk_sv8s6) sv8 on 6-CTA clusters for batch 2
// (attention-loose mk_Lsv8s6m) the main line's cand367 sv8s6, unchanged: FP32 rows, E4M3 queries, FP32 RoPE

__device__ const float c_inv_freq[32] = {__INVF__};
constexpr int D = 64, HKV = 2, G = 8, L = 8;
constexpr int C = 6;                                 // CTAs per cluster (mk_sv8s6: 6)
constexpr int KG = 11;                             // key groups (RGS warps each) (mk_sv8s6: 11)
constexpr int NHALF = 4;                        // clusters per KV head, each with 8 / NHALF tokens
constexpr int RGS = 4 / NHALF;                          // row groups (2 tokens x 8 heads) per CTA
constexpr int NWK = RGS * KG, NT = (NWK + 2) * 32;      // key warps, the aux warp, (mk_sv8fix PREP) the prep warp
constexpr int CRW = 16 / RGS, CPW = CRW * 8 / 32;       // block rows copied per warp; copies per lane per block
constexpr int CHUNK = 352;                        // cached keys per CTA (mk_sv8s6: 11 x 32, 6 x 352 >= 2047)
constexpr int NBUF = 2;                          // ring of K/V blocks per key group
constexpr int MB = 16;                                  // keys per block
constexpr int GKEYS = CHUNK / KG, NBK = GKEYS / MB;     // keys and blocks per key group
static_assert(GKEYS % MB == 0 && NBK >= 1, "a key group's keys must be whole 16-key blocks");
static_assert(NBUF >= 2, "the ring refills the previous block's buffer");
constexpr int RB = D;                                   // bytes per key row in shared memory (one head)
constexpr int BLK = MB * RB;                            // 1 KB per tensor per block
constexpr int GRP_SMEM = 2 * NBUF * BLK;
constexpr int NR = 2 * RGS * G;                         // partial rows per CTA: token-major (row = 8 t + head)
constexpr int NOWN = 4;                                 // (mk_sv8s6) owner ranks 0 .. NOWN - 1; the rest only push
constexpr int RPC = NR / NOWN;                          // output rows per owner
static_assert(NR % NOWN == 0, "NOWN must divide the rows");
static_assert(RPC * 32 <= NT, "an owner needs a thread per (row, dim pair)");
static_assert(NR * 16 <= NT, "(mk_sv8fix M16) 16 threads a row in the CTA merge");
constexpr int PART = D + 4;                             // a row's partial: o[64], m, l (16-byte rows)
constexpr int OFF_NEW = KG * GRP_SMEM;                  // the new keys' K and V tile (rows 8 .. 15 zero)
constexpr int HROW = 272;                               // (mk_rules) a partial row: o / l in FP32 (256 B), m, l (floats), pad
constexpr int OFF_RED = OFF_NEW + 2 * BLK;              // [KG + 1][NR] rows of HROW bytes
// (mk_hrow) partial rows in pairs of 592 B, the odd row 320 B after the even one: put_row's quarter-warps (rows
// gid, gid + 1) on 32 distinct banks (at 272 B apart: 2-way conflicts). Row r at r * 296 + 24 * (r & 1).
constexpr int HPAIR = 592;
static_assert(NR % 2 == 0 && HROW == 272 && 320 + 4 * D + 8 <= HPAIR, "(mk_hrow) row pairs");
__device__ __forceinline__ int hoff(int r) { return r * (HPAIR / 2) + (320 - HPAIR / 2) * (r & 1); }
constexpr int OFF_QA = OFF_RED + (KG + 1) * (NR / 2) * HPAIR;  // rank 0: key group 0's query fragments for the aux warp
constexpr int OFF_RECV = OFF_QA + RGS * 16 * 32 * 4;   // [C][RPC] rows pushed by the cluster
constexpr int RROW = 272;                               // (mk_rules) a pushed row: o / l in FP32 (256 B), then m, l (floats), pad
constexpr int OFF_Q = OFF_RECV + C * RPC * RROW;       // the CTA's query rows: [2 RGS tokens][8 heads][64] BF16
constexpr int QTOK = G * D * 2;                         // 1 KB per token
constexpr int OFF_BAR = OFF_Q + 2 * RGS * QTOK;
constexpr int SMEM_USED = OFF_BAR + 24;
constexpr int SMEM = SMEM_USED > 118 * 1024 ? SMEM_USED : 118 * 1024;   // (mk_sv8s6) past half an SM: one CTA an SM                   // receive barrier, the queries' barrier, (mk_b1x S8D) the new-key tile's
constexpr uint32_t RECV_BYTES = C * RPC * (4 * D + 8);  // what the pushes write (mk_rules: FP32 rows)
constexpr float THR = 8.f;                              // lazy max: raise a row's max when it grows by 2^8
constexpr bool SVLONES = true;                   // block2's row sums by MMAs against a ones tile

__device__ unsigned long long g_ts[64][16];
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
#define TS(k) do { if (0 && tid == 0 && blockIdx.z == 0 && blockIdx.y == 0) g_ts[rank][k] = gtime(); } while (0)

struct Params {
  const __nv_bfloat16* qkv; int64_t qkv_stride;
  uint8_t* kc; uint8_t* vc;
  const int* pt; int64_t pt_stride;
  const int* seq_lens; const int64_t* cache_loc;
  const float* k_scale; const float* v_scale; const float* inv_freq;   // (mk_b1x INVP)
  __nv_bfloat16* out;
  int page_shift, window, hq;
  float qk_scale;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// 64-byte rows: chunk c of row r at c ^ ((r >> 1) & 3), so eight rows of one chunk hit distinct banks.
__device__ __forceinline__ int swz(int r, int byte) { return r * RB + ((((byte >> 4) ^ ((r >> 1) & 3)) << 4) | (byte & 15)); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
  int n = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ uint32_t prmt(uint32_t x, uint32_t sel) {
  uint32_t r; asm("prmt.b32 %0, %1, 0, %2;\n" : "=r"(r) : "r"(x), "r"(sel)); return r;
}
// Two E4M3 bytes each in the low and high halves of x -> two FP16x2.
__device__ __forceinline__ void e4m3x4_to_h2x2(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{ .reg .b16 a, b; mov.b32 {a, b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b; }\n"
      : "=r"(lo), "=r"(hi) : "r"(x));
}
__device__ __forceinline__ uint32_t pack_q8(float lo, float hi) {   // (mk_qe4) E4M3-rounded queries, exact in FP16x2
  uint16_t q8;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q8) : "f"(hi), "f"(lo));
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(q8));
  return r;
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint32_t f32x2_to_e4m3x2(float lo, float hi) {   // low 16 bits
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
// cos and sin of the reference's FP32 angle pos * inv_freq, reduced mod 2*pi in three FMA steps (2*pi = c1 + c2 + c3,
// c1 exact in 8 bits: k * c1 is exact for |k| < 2^15; error < 3e-7 rad for positions below 600K).
__device__ __forceinline__ void rope_cs(int pos, float inv, float& c, float& s) {
  // (mk_rope, rules) sin / cos of the FP32 angle to FP32 accuracy, as SGLang's FP32 table holds them (not MUFU's
  // __sincosf): quadrant reduction in FP64 (|x| <= pi/4), Taylor polynomials to x^11 / x^12 in FP32, quadrant by selects
  const float ang = (float)pos * inv;
  const float tq = fmaf(ang, 0.636619772f, 12582912.f);   // (mk_rope32) round(ang * 2 / pi) in the low bits (0 <= ang < 2^22)
  const float qf = tq - 12582912.f;
  float x = fmaf(qf, -1.57079601e+00f, ang);               // FP32 Cody-Waite by pi / 2 (CUDA sinf's constants)
  x = fmaf(qf, -3.13916473e-07f, x);
  x = fmaf(qf, -5.39030253e-15f, x);
  const int qi = __float_as_int(tq) & 3;
  const float x2 = x * x;
  const float sp = x * fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, -2.5052108e-8f, 2.7557319e-6f), -1.9841270e-4f), 8.3333333e-3f), -1.6666667e-1f), 1.f);
  const float cp = fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, 2.0876757e-9f, -2.7557319e-7f), 2.4801587e-5f), -1.3888889e-3f), 4.1666667e-2f), -0.5f), 1.f);
  const float s0 = (qi & 1) ? cp : sp, c0 = (qi & 1) ? sp : cp;
  s = (qi & 2) ? -s0 : s0;
  c = ((qi + 1) & 2) ? -c0 : c0;
}
__device__ __forceinline__ uint32_t mapa(uint32_t addr, int rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank)); return r;
}
__device__ __forceinline__ void st_async2(uint32_t raddr, float a, float b, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
               :: "r"(raddr), "f"(a), "f"(b), "r"(rbar) : "memory");
}
__device__ __forceinline__ void st_async2u(uint32_t raddr, uint32_t a, uint32_t b, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];\n"
               :: "r"(raddr), "r"(a), "r"(b), "r"(rbar) : "memory");
}
__device__ __forceinline__ void st_async4(uint32_t raddr, float a, float b, float c, float d, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(raddr), "f"(a), "f"(b), "f"(c), "f"(d), "r"(rbar) : "memory");
}
__device__ __forceinline__ void st_async4u(uint32_t raddr, uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(raddr), "r"(a), "r"(b), "r"(c), "r"(d), "r"(rbar) : "memory");
}
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
// A row's partial (dims 16u + 4tig .. +3 of rows gid / gid + 8 as in State), normalized, FP16, at rp (HROW layout).
__device__ __forceinline__ void put_row(uint8_t* rp, const float (&o)[4][2][4], int hr, float m, float l, int tig) {
  // (mk_rules) FP32 rows (HROW layout: 64 floats, m, l); (mk_sv8un) unnormalized: o as accumulated, l beside it
#pragma unroll
  for (int u = 0; u < 4; ++u)
    *reinterpret_cast<float4*>(rp + (16 * u + 4 * tig) * 4) = make_float4(o[u][0][2 * hr], o[u][1][2 * hr], o[u][0][2 * hr + 1], o[u][1][2 * hr + 1]);
  if (tig == 0) *reinterpret_cast<float2*>(rp + 4 * 64) = make_float2(m, l);
}
__device__ __forceinline__ float2 h2f(uint32_t x) { return __half22float2(*reinterpret_cast<__half2*>(&x)); }
__device__ __forceinline__ void cp_wait_n(int n) {
  switch (n) {
    case 0: cp_wait<0>(); break; case 1: cp_wait<1>(); break; case 2: cp_wait<2>(); break; case 3: cp_wait<3>(); break;
    case 4: cp_wait<4>(); break; case 5: cp_wait<5>(); break; case 6: cp_wait<6>(); break; default: cp_wait<7>(); break;
  }
}
__device__ __forceinline__ void load_row16(float (&x)[16], const __nv_bfloat16* row, int tig) {
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint2 v = *reinterpret_cast<const uint2*>(row + 16 * k + tig * 4);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    x[4 * k] = f0.x; x[4 * k + 1] = f0.y; x[4 * k + 2] = f1.x; x[4 * k + 3] = f1.y;
  }
}
// x[16] = dims 16k + 4tig + e of one row of 64: RMS-normalized (over the quad), then rotated; lane l of the warp holds
// cos / sin of frequency l at the row's position (pair 8k + 2tig + pr is fetched by shuffle).
__device__ __forceinline__ void norm_rope_t(float (&x)[16], float cl, float sl, int tig) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffff, ss, 1);
  ss += __shfl_xor_sync(0xffffffff, ss, 2);
  const float r = rsqrtf(ss / D + 1e-5f);
#pragma unroll
  for (int k = 0; k < 4; ++k)
#pragma unroll
    for (int pr = 0; pr < 2; ++pr) {
      const float c = __shfl_sync(0xffffffff, cl, 8 * k + 2 * tig + pr);
      const float s = __shfl_sync(0xffffffff, sl, 8 * k + 2 * tig + pr);
      const float e0 = x[4 * k + 2 * pr] * r, e1 = x[4 * k + 2 * pr + 1] * r;
      x[4 * k + 2 * pr] = e0 * c - e1 * s;
      x[4 * k + 2 * pr + 1] = e0 * s + e1 * c;
    }
}
// x[16] = dims 16k + 4tig + e of one row of 64: RMS-normalized (over the quad), then rotated at position pos.
__device__ __forceinline__ void norm_rope(float (&x)[16], int pos, const float (&fq)[8]) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffff, ss, 1);
  ss += __shfl_xor_sync(0xffffffff, ss, 2);
  const float r = rsqrtf(ss / D + 1e-5f);
#pragma unroll
  for (int k = 0; k < 4; ++k)
#pragma unroll
    for (int pr = 0; pr < 2; ++pr) {
      float c, s;
      rope_cs(pos, fq[2 * k + pr], c, s);
      const float e0 = x[4 * k + 2 * pr] * r, e1 = x[4 * k + 2 * pr + 1] * r;
      x[4 * k + 2 * pr] = e0 * c - e1 * s;
      x[4 * k + 2 * pr + 1] = e0 * s + e1 * c;
    }
}

struct State {
  float o[4][2][4];   // O fragments: 16-dim chunk u, dims 16u + {2gid | 2gid+1} n-tile, (row gid | gid+8) x (n 2tig, 2tig+1)
  float m[2];         // running max (exponent units) of rows gid, gid + 8; equal across the quad
  float l[2];         // this lane's part of the row sums
};

// One 16-key block for this warp's 16 rows (token t0 = rows gid, t0 + 1 = rows gid + 8). Keys k >= nvalid are
// masked, and for row half hr key k is masked when k < lim[hr] (window edge) or, with causal, when k > t0 + hr.
// qa: FP16 A fragments of the queries per 16-dim k-step, dims permuted as the K fragments come out of ldmatrix.
__device__ __forceinline__ void block(uint32_t kst, uint32_t vst, const uint32_t (&qa)[4][4], int lane, int nvalid,
                                      int lim0, int lim1, bool causal, int t0, float escale, State& st) {
  const int gid = lane >> 2, tig = lane & 3;
  const int mi = lane >> 3, rr = lane & 7, lrow = rr + 8 * (mi & 1);
  float s[2][4];        // S n-tile nt (keys 8nt + 2tig, +1): rows gid (0, 1), gid + 8 (2, 3)
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    uint32_t r[4];      // (keys 0-7 | 8-15) x (chunk 2kk | 2kk+1): lane = key gid (+8), dims 4tig .. 4tig+3 of the chunk
    ldsm_x4(r, kst + swz(lrow, (2 * kk + (mi >> 1)) * 16));
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        uint32_t b0, b1;
        e4m3x4_to_h2x2(r[2 * c + nt], b0, b1);
        mma_f16(s[nt], qa[2 * kk + c], b0, b1);
      }
  }
  bool over = false;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int k = 8 * nt + 2 * tig + (e & 1), hr = e >> 1;
      const bool ok = k < nvalid && k >= (hr ? lim1 : lim0) && !(causal && k > t0 + hr);
      s[nt][e] = ok ? s[nt][e] * escale : -INFINITY;
      over |= s[nt][e] > st.m[hr] + THR;
    }
  if (__any_sync(0xffffffff, over)) {
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      float bm = fmaxf(fmaxf(s[0][2 * hr], s[0][2 * hr + 1]), fmaxf(s[1][2 * hr], s[1][2 * hr + 1]));
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 1));
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 2));
      if (bm > st.m[hr] + THR) {
        const float alpha = ex2(st.m[hr] - bm);          // 0 while the max was -inf
        st.m[hr] = bm;
        st.l[hr] *= alpha;
#pragma unroll
        for (int u = 0; u < 4; ++u)
#pragma unroll
          for (int pa = 0; pa < 2; ++pa) { st.o[u][pa][2 * hr] *= alpha; st.o[u][pa][2 * hr + 1] *= alpha; }
      }
    }
  }
  const float m0 = st.m[0] == -INFINITY ? 0.f : st.m[0];
  const float m1 = st.m[1] == -INFINITY ? 0.f : st.m[1];
  float p[2][4];
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    p[nt][0] = ex2(s[nt][0] - m0); p[nt][1] = ex2(s[nt][1] - m0);
    p[nt][2] = ex2(s[nt][2] - m1); p[nt][3] = ex2(s[nt][3] - m1);
  }
  st.l[0] += p[0][0] + p[0][1] + p[1][0] + p[1][1];
  st.l[1] += p[0][2] + p[0][3] + p[1][2] + p[1][3];
  uint32_t pa[4];       // P as the A fragment of the 16-key k-step
  pa[0] = pack_h2(p[0][0], p[0][1]); pa[1] = pack_h2(p[0][2], p[0][3]);
  pa[2] = pack_h2(p[1][0], p[1][1]); pa[3] = pack_h2(p[1][2], p[1][3]);
#pragma unroll
  for (int mp = 0; mp < 2; ++mp) {
    uint32_t r[4];      // transposed (keys 0-7 | 8-15) x (chunk 2mp | 2mp+1): bytes V[2tig][2gid], V[2tig][2gid+1], V[2tig+1][2gid], V[2tig+1][2gid+1]
    ldsm_x4_t(r, vst + swz(lrow, (2 * mp + (mi >> 1)) * 16));
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      uint32_t lo0, hi0, lo1, hi1;
      e4m3x4_to_h2x2(prmt(r[2 * c], 0x3120), lo0, hi0);       // keys 2tig, 2tig+1 of dims 2gid (lo), 2gid+1 (hi)
      e4m3x4_to_h2x2(prmt(r[2 * c + 1], 0x3120), lo1, hi1);   // keys 8 + 2tig, 9 + 2tig
      mma_f16(st.o[2 * mp + c][0], pa, lo0, lo1);
      mma_f16(st.o[2 * mp + c][1], pa, hi0, hi1);
    }
  }
}

// block() over a key group's two 16-key blocks at once (tiles kst and kst + BLK, V at vst and vst + BLK): the four S
// n-tiles' mma chains run side by side, one vote and one max raise per 32 keys, the P.V k-steps back to back.
// FIRST: the state is empty (max -inf, sums 0): no vote, nothing to rescale. LONES: row sums by MMAs against a ones tile.
template <bool FIRST, bool LONES>
__device__ __forceinline__ void block2(uint32_t kst, uint32_t vst, const uint32_t (&qa)[4][4], int lane, int nvalid,
                                       int lim0, int lim1, float escale, State& st) {
  const int gid = lane >> 2, tig = lane & 3;
  const int mi = lane >> 3, rr = lane & 7, lrow = rr + 8 * (mi & 1);
  uint32_t rv[2][2][4];
#pragma unroll
  for (int sb = 0; sb < 2; ++sb)
#pragma unroll
    for (int mp = 0; mp < 2; ++mp) ldsm_x4_t(rv[sb][mp], vst + sb * BLK + swz(lrow, (2 * mp + (mi >> 1)) * 16));
  uint32_t r[2][2][4];
#pragma unroll
  for (int sb = 0; sb < 2; ++sb)
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) ldsm_x4(r[sb][kk], kst + sb * BLK + swz(lrow, (2 * kk + (mi >> 1)) * 16));
  float s[4][4], s2[4][4];  // S n-tile nt (keys 8nt + 2tig, +1): rows gid (0, 1), gid + 8 (2, 3); s: k-steps 0, 1, s2: 2, 3
#pragma unroll
  for (int nt = 0; nt < 4; ++nt)
#pragma unroll
    for (int e = 0; e < 4; ++e) s[nt][e] = s2[nt][e] = 0.f;
#pragma unroll
  for (int kk = 0; kk < 2; ++kk)
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
      for (int sb = 0; sb < 2; ++sb)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          uint32_t b0, b1;
          e4m3x4_to_h2x2(r[sb][kk][2 * c + nt], b0, b1);
          mma_f16(kk == 0 ? s[2 * sb + nt] : s2[2 * sb + nt], qa[2 * kk + c], b0, b1);
        }
#pragma unroll
  for (int nt = 0; nt < 4; ++nt)
#pragma unroll
    for (int e = 0; e < 4; ++e) s[nt][e] += s2[nt][e];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int k = 8 * nt + 2 * tig + (e & 1), hr = e >> 1;
      const bool ok = k < nvalid && k >= (hr ? lim1 : lim0);
      s[nt][e] = ok ? s[nt][e] * escale : -INFINITY;
    }
  if (FIRST) {
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      float bm = fmaxf(fmaxf(fmaxf(s[0][2 * hr], s[0][2 * hr + 1]), fmaxf(s[1][2 * hr], s[1][2 * hr + 1])),
                       fmaxf(fmaxf(s[2][2 * hr], s[2][2 * hr + 1]), fmaxf(s[3][2 * hr], s[3][2 * hr + 1])));
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 1));
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 2));
      st.m[hr] = bm;
    }
  } else {
    bool over = false;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) over |= s[nt][e] > st.m[e >> 1] + THR;
    if (__any_sync(0xffffffff, over)) {
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        float bm = fmaxf(fmaxf(fmaxf(s[0][2 * hr], s[0][2 * hr + 1]), fmaxf(s[1][2 * hr], s[1][2 * hr + 1])),
                         fmaxf(fmaxf(s[2][2 * hr], s[2][2 * hr + 1]), fmaxf(s[3][2 * hr], s[3][2 * hr + 1])));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 1));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, 2));
        if (bm > st.m[hr] + THR) {
          const float alpha = ex2(st.m[hr] - bm);          // 0 while the max was -inf
          st.m[hr] = bm;
          st.l[hr] *= alpha;
#pragma unroll
          for (int u = 0; u < 4; ++u)
#pragma unroll
            for (int pa = 0; pa < 2; ++pa) { st.o[u][pa][2 * hr] *= alpha; st.o[u][pa][2 * hr + 1] *= alpha; }
        }
      }
    }
  }
  const float m0 = st.m[0] == -INFINITY ? 0.f : st.m[0];
  const float m1 = st.m[1] == -INFINITY ? 0.f : st.m[1];
  float p[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    p[nt][0] = ex2(s[nt][0] - m0); p[nt][1] = ex2(s[nt][1] - m0);
    p[nt][2] = ex2(s[nt][2] - m1); p[nt][3] = ex2(s[nt][3] - m1);
  }
  if (!LONES) {
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      st.l[0] += p[nt][0] + p[nt][1];
      st.l[1] += p[nt][2] + p[nt][3];
    }
  }
  uint32_t pa[2][4];    // P as the A fragments of the two 16-key k-steps
#pragma unroll
  for (int sb = 0; sb < 2; ++sb) {
    pa[sb][0] = pack_h2(p[2 * sb][0], p[2 * sb][1]); pa[sb][1] = pack_h2(p[2 * sb][2], p[2 * sb][3]);
    pa[sb][2] = pack_h2(p[2 * sb + 1][0], p[2 * sb + 1][1]); pa[sb][3] = pack_h2(p[2 * sb + 1][2], p[2 * sb + 1][3]);
  }
#pragma unroll
  for (int sb = 0; sb < 2; ++sb)
#pragma unroll
    for (int mp = 0; mp < 2; ++mp)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        uint32_t lo0, hi0, lo1, hi1;
        e4m3x4_to_h2x2(prmt(rv[sb][mp][2 * c], 0x3120), lo0, hi0);
        e4m3x4_to_h2x2(prmt(rv[sb][mp][2 * c + 1], 0x3120), lo1, hi1);
        mma_f16(st.o[2 * mp + c][0], pa[sb], lo0, lo1);
        mma_f16(st.o[2 * mp + c][1], pa[sb], hi0, hi1);
      }
  if (LONES) {                                                 // C = P x ones: every column holds the row sums
    float lc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int sb = 0; sb < 2; ++sb) mma_f16(lc, pa[sb], 0x3C003C00u, 0x3C003C00u);
    st.l[0] += lc[0];
    st.l[1] += lc[2];
  }
}

template <int P1, int PF = 0>   // 1: pages of one row (the page-table entry is the row); PF (mk_ptpf2): prefetch the page-table rows
__global__ void __cluster_dims__(C, 1, 1) __launch_bounds__(NT) verify_kernel(Params p) {
  extern __shared__ __align__(128) uint8_t smem_dyn[];
  uint32_t sbx_ = smem_u32(smem_dyn);                          // (mk_cepi2 SB) the shared window's base, read once and kept: ptxas
  asm volatile("" : "+r"(sbx_));                               // otherwise re-reads SR_CgaCtaId (~0.1 us) for later shared accesses
  uint8_t* const smem = reinterpret_cast<uint8_t*>(__cvta_shared_to_generic(sbx_));
  const int rank = blockIdx.x, h = blockIdx.y / NHALF, half = blockIdx.y % NHALF, b = blockIdx.z;
  int seq0;                                                    // (mk_sv8fix SEQ0) seq_lens first: its DRAM trip under the setup
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(seq0) : "l"(p.seq_lens + b));
  const int t0 = half * 2 * RGS;                               // this cluster's first token
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int gid = lane >> 2, tig = lane & 3;
  const int rg = w % RGS, kg = w / RGS;                        // key warps: row group (tokens t0 + 2rg, +1), key group
  const uint32_t bar = smem_u32(smem + OFF_BAR);
  TS(0);
  const uint32_t qbar = bar + 8;
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(bar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(RECV_BYTES) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(qbar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(qbar), "r"((uint32_t)(2 * RGS * QTOK)) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(bar + 16) : "memory");   // (mk_b1x S8D) rank 0's tile: 8 pushed rows
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar + 16), "r"((uint32_t)(L * 2 * D)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncwarp();
  if (w == 0) named_arrive(3 + KG, 64);           // (mk_sv8prepfix) the barriers exist: the prep warp may wait on qbar
  if (tid < 2 * RGS) {                           // token t0 + tid's 8 query heads of this KV head: one 1 KB bulk copy
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 :: "r"(smem_u32(smem + OFF_Q) + tid * QTOK),
                    "l"(p.qkv + ((int64_t)blockIdx.z * L + half * 2 * RGS + tid) * p.qkv_stride + blockIdx.y / NHALF * G * D),
                    "r"((uint32_t)QTOK), "r"(qbar) : "memory");
  }
  cluster_arrive_relaxed();                                    // with the init fence: the barrier exists before anyone pushes to it

  const int seq = seq0;
  const __nv_bfloat16* qbase = p.qkv + (int64_t)b * L * p.qkv_stride;
  const bool aux = w == NWK, aux0 = aux && rank < RGS;       // rank r < RGS: the new-key block of row group r
  // Raw loads first, all unconditional (no branch for the compiler to park their uses in, so the page-table loads
  // below are not held up behind them): rows A / B = this warp's query rows (tokens 2rg, 2rg + 1, head h G + gid),
  // or for the aux warp the new key / value of token gid; this lane's RoPE frequency; the gate of its output row.
  // (mk_b1x S8D) the aux warp's new token (token rank): K / V dims 2 lane, 2 lane + 1
  const __nv_bfloat16* rk = qbase + (int64_t)rank * p.qkv_stride + (p.hq + h) * D + 2 * lane;
  const uint32_t kw = aux ? *reinterpret_cast<const uint32_t*>(rk) : 0u;
  const uint32_t vw = aux ? *reinterpret_cast<const uint32_t*>(rk + HKV * D) : 0u;
  const bool tk2 = rank + C < L;                               // (mk_sv8s6) this rank's aux warp also takes token rank + C
  const uint32_t kw2 = aux && tk2 ? *reinterpret_cast<const uint32_t*>(rk + C * p.qkv_stride) : 0u;
  const uint32_t vw2 = aux && tk2 ? *reinterpret_cast<const uint32_t*>(rk + C * p.qkv_stride + HKV * D) : 0u;
  const float fl = __ldg(p.inv_freq + lane);                   // (mk_b1x INVP)
  float ks_aux = 1.f, vs_aux = 1.f;
  if (aux) { ks_aux = *p.k_scale; vs_aux = *p.v_scale; }   // the aux's scales, at entry (mk_b1x S8D: every rank's)
  if (w == NWK + 1) {                            // (mk_sv8fix PREP) the prep warp: the CTA's query fragments, once
    if (PF && lane == 0) {                    // (mk_ptpf2) this CTA's share of the request's page-table row: one bulk L2 prefetch
      const uint32_t bytes = (uint32_t)p.pt_stride * 4u;   // the host takes PF only for whole rows of <= PF_MAX bytes
      const uint64_t r0 = reinterpret_cast<uint64_t>(p.pt + (int64_t)b * p.pt_stride);
      const uint64_t a0 = (r0 + 15) & ~(uint64_t)15;          // 16-byte chunks inside the row only (an unaligned head / tail
      const uint64_t a1 = (r0 + bytes) & ~(uint64_t)15;       // stays out: no byte past the tensor)
      const uint32_t len = a1 > a0 ? (uint32_t)(a1 - a0) : 0u;
      constexpr uint32_t NSH = C * HKV * NHALF;                      // CTAs sharing the row
      const uint32_t per = (len + NSH * 16u - 1u) / (NSH * 16u) * 16u, off = (blockIdx.y * C + rank) * per;
      if (off < len)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(a0 + off), "r"(min(per, len - off)) : "memory");
    }
    named_sync(3 + KG, 64);                      // (mk_sv8prepfix) thread 0's mbarrier inits are done
    asm volatile("{\n .reg .pred q;\n W: mbarrier.try_wait.parity.shared::cta.b64 q, [%0], 0;\n @!q bra W;\n}\n" :: "r"(qbar) : "memory");
#pragma unroll
    for (int g2 = 0; g2 < RGS; ++g2) {
      float y0[16], y1[16];
      const uint8_t* qa_row = smem + OFF_Q + (2 * g2) * QTOK + gid * D * 2;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint2 va = *reinterpret_cast<const uint2*>(qa_row + (16 * k + tig * 4) * 2);
        const uint2 vb = *reinterpret_cast<const uint2*>(qa_row + QTOK + (16 * k + tig * 4) * 2);
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&va.x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&va.y));
        const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.x));
        const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.y));
        y0[4 * k] = a0.x; y0[4 * k + 1] = a0.y; y0[4 * k + 2] = a1.x; y0[4 * k + 3] = a1.y;
        y1[4 * k] = b0.x; y1[4 * k + 1] = b0.y; y1[4 * k + 2] = b1.x; y1[4 * k + 3] = b1.y;
      }
      float c0, s0, c1, s1;
      rope_cs(seq + t0 + 2 * g2, fl, c0, s0);
      rope_cs(seq + t0 + 2 * g2 + 1, fl, c1, s1);
      norm_rope_t(y0, c0, s0, tig);
      norm_rope_t(y1, c1, s1, tig);
      uint32_t* qs = reinterpret_cast<uint32_t*>(smem + OFF_QA) + g2 * 16 * 32 + lane;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        qs[(4 * k) * 32] = pack_q8(y0[4 * k], y0[4 * k + 1]);
        qs[(4 * k + 1) * 32] = pack_q8(y1[4 * k], y1[4 * k + 1]);
        qs[(4 * k + 2) * 32] = pack_q8(y0[4 * k + 2], y0[4 * k + 3]);
        qs[(4 * k + 3) * 32] = pack_q8(y1[4 * k + 2], y1[4 * k + 3]);
      }
    }
    named_arrive(2 + KG, (NWK + 1) * 32);        // the key warps' fragments
    if (rank < RGS) named_arrive(1 + KG, 64);    // rank 0's aux warp (the new-key block)
    cluster_wait();
  }                                              // (mk_sv8prepfix) on to the kernel's one __syncthreads()
  // Owner rows: rank r owns partial rows RPC r .. (token t = row >> 3, head row & 7).
  const bool fin = rank < NOWN && tid < RPC * 32;              // (mk_sv8s6) owner ranks only
  const int frow = rank * RPC + (tid >> 5), fd = 2 * lane, ft = t0 + (frow >> 3), fqh = h * G + (frow & 7);
  uint32_t graw = 0;
  if (fin) graw = *reinterpret_cast<const uint32_t*>(qbase + (int64_t)ft * p.qkv_stride + (p.hq + 2 * HKV) * D + fqh * D + fd);
  const int lo = p.window > 0 ? max(seq - p.window + 1, 0) : 0;
  const int start = lo + rank * CHUNK;
  const int end = min(start + CHUNK, seq);
  const int gstart = start + kg * GKEYS;
  const int gend = aux ? gstart : min(gstart + GKEYS, end);
  const int nmb = gend > gstart ? (gend - gstart + MB - 1) / MB : 0;
  const uint32_t kst = smem_u32(smem) + kg * GRP_SMEM, vst = kst + NBUF * BLK;
  // Copies: warp rg of a group copies rows CRW rg .. of each block; slot s = lane + 32 i: tensor s / (4 CRW) (K, V),
  // row CRW rg + (s % (4 CRW)) / 4, 16-byte chunk s % 4.
  int crow[CPW];
  bool cv[CPW];
#pragma unroll
  for (int i = 0; i < CPW; ++i) {
    const int sl = lane + 32 * i;
    cv[i] = sl >= 4 * CRW;
    crow[i] = CRW * rg + ((sl % (4 * CRW)) >> 2);
  }
  const int cch = lane & 3;
  const int pmask = (1 << p.page_shift) - 1;
  int e[NBK][CPW];
  {
    const int* ptb = p.pt + (int64_t)b * p.pt_stride;
#pragma unroll
    for (int j = 0; j < NBK; ++j)
#pragma unroll
      for (int i = 0; i < CPW; ++i) {
        const int key = gstart + j * MB + crow[i];
        e[j][i] = key < gend ? __ldg(ptb + (P1 ? key : (key >> p.page_shift))) : -1;
      }
  }
  __syncwarp();                                                // all page-table loads issued here (ptxas would sink them)
  float x0[16], x1[16];                                        // (mk_b1x S8D) the key warps' query rows (filled below)
  const float2 gate = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw));
  auto issue = [&](int j) {
    if (j < NBK) {                               // past the range too (zero-fill): block2 reads both buffers' V
#pragma unroll
      for (int i = 0; i < CPW; ++i) {
        const int key = gstart + j * MB + crow[i];
        const uint32_t off = (j % NBUF) * BLK + swz(crow[i], cch * 16);
        if (P1) {                                                // row = entry: base + row * 128 in one IMAD.WIDE.U32
          const uint32_t rr = e[j][i] < 0 ? 0u : (uint32_t)e[j][i];
          uint64_t a;
          asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(a) : "r"(rr), "r"((uint32_t)(HKV * D)), "l"(reinterpret_cast<uint64_t>((cv[i] ? p.vc : p.kc) + h * D + cch * 16)));
          cp_async16((cv[i] ? vst : kst) + off, reinterpret_cast<const void*>(a), e[j][i] >= 0);
        } else {
          const int64_t row = e[j][i] < 0 ? 0 : ((int64_t)e[j][i] << p.page_shift) + (key & pmask);
          const int64_t src = row * (HKV * D) + h * D + cch * 16;
          cp_async16((cv[i] ? vst : kst) + off, (cv[i] ? p.vc : p.kc) + src, e[j][i] >= 0);
        }
      }
    }
    cp_commit();
  };
  // Every block of the group goes out now (NBK <= NBUF: no ring refill), so their DRAM round trips overlap.
  static_assert(NBK <= NBUF, "every block's copies in flight at once");
  if (w < NWK) {                                 // (mk_sv8prepfix) key warps only (not the aux or prep warp)
#pragma unroll
    for (int j = 0; j < NBK; ++j) issue(j);
  }
  TS(1);
  // The queries (normalized, rotated, FP16 A fragments: rows gid (x0), gid + 8 (x1)) while the first copies fly.
  uint32_t qa[4][4];
  if (w < NWK) {                                 // (mk_sv8fix PREP) the prep warp's fragments of this row group
    named_sync(2 + KG, (NWK + 1) * 32);
    const uint32_t* qs = reinterpret_cast<const uint32_t*>(smem + OFF_QA) + rg * 16 * 32 + lane;
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
      for (int e = 0; e < 4; ++e) qa[k][e] = qs[(4 * k + e) * 32];
  }
  TS(2);
  if (w < NWK) cluster_wait();                                 // done here, while the copies fly (the prep warp: in its branch)
  const float k_scale = *p.k_scale, v_scale = *p.v_scale;
  const float escale = p.qk_scale * k_scale;
  uint8_t* redh = smem + OFF_RED;                              // [KG + 1][NR] rows of HROW bytes
  if (w < NWK) {                                 // (mk_sv8prepfix) key warps
    State st;
    st.m[0] = st.m[1] = -INFINITY;
    st.l[0] = st.l[1] = 0.f;
#pragma unroll
    for (int u = 0; u < 4; ++u)
#pragma unroll
      for (int pa = 0; pa < 2; ++pa) st.o[u][pa][0] = st.o[u][pa][1] = st.o[u][pa][2] = st.o[u][pa][3] = 0.f;
    // Window edge: key position q is visible to token t iff q >= seq + t - (window - 1).
    const int wedge = p.window > 0 ? seq - p.window + 1 : -0x40000000;
    // The group's two blocks together (both buffers of the ring, every copy in flight from the start).
    static_assert(NBK == 2 && NBUF == 2, "block2 takes the group's whole ring");
    cp_wait_n(0);                                              // this warp's copies of both blocks
    named_sync(1 + kg, RGS * 32);                              // the group's copies
    TS(3);
    if (nmb > 0)
      block2<true, SVLONES>(kst, vst, qa, lane, min(2 * MB, gend - gstart), wedge + t0 + 2 * rg - gstart, wedge + t0 + 2 * rg + 1 - gstart,
             escale, st);
    TS(4);
    // Rows 8 t + gid for t = 2rg (half 0: rows gid) and 2rg + 1 (half 1: gid + 8); the lane holds dims 16u + 4tig .. +3.
    // Key groups >= 1 leave their partials for key group 0, which merges them in registers and pushes the CTA's rows.
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      if (!SVLONES) {
        st.l[hr] += __shfl_xor_sync(0xffffffff, st.l[hr], 1);
        st.l[hr] += __shfl_xor_sync(0xffffffff, st.l[hr], 2);
      }
    }
#pragma unroll
    for (int hr = 0; hr < 2; ++hr)                            // every key warp leaves its rows, normalized, FP16
      put_row(redh + hoff(kg * NR + 8 * (2 * rg + hr) + gid), st.o, hr, st.m[hr], st.l[hr], tig);
  } else if (aux) {
    // (mk_b1x S8D) Every rank's aux warp takes one new token (token = rank: C = L), two dims a lane: K normalized and
    // rotated at seq + rank (pair 2 lane, 2 lane + 1 at frequency lane), K and V quantized, stored to the cache
    // (half-0 clusters) and pushed into rank 0's new-key tile with complete-tx on its tile barrier.
    uint32_t kqs[2] = {0u, 0u}, vqs[2] = {0u, 0u};               // (mk_sv8s6) tokens rank and rank + C
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      if (u == 1 && !tk2) break;
      const int tk = rank + C * u;
      const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(u ? &kw2 : &kw));
      const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(u ? &vw2 : &vw));
      float ss = kf.x * kf.x + kf.y * kf.y;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
      const float rn = rsqrtf(ss / D + 1e-5f);
      float cs, sn;
      rope_cs(seq + tk, fl, cs, sn);
      const float e0 = kf.x * rn, e1 = kf.y * rn;
      const float ki = 1.f / ks_aux, vi = 1.f / vs_aux;
      const uint32_t k8 = f32x2_to_e4m3x2((e0 * cs - e1 * sn) * ki, (e0 * sn + e1 * cs) * ki);
      const uint32_t v8 = f32x2_to_e4m3x2(vf.x * vi, vf.y * vi);
      kqs[u] = k8 | (__shfl_xor_sync(0xffffffff, k8, 1) << 16);   // even lanes: dims 2 lane .. 2 lane + 3
      vqs[u] = v8 | (__shfl_xor_sync(0xffffffff, v8, 1) << 16);
    }
    cluster_wait();                                            // rank 0's tile barrier exists
    if ((lane & 1) == 0) {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        if (u == 1 && !tk2) break;
        const int tk = rank + C * u;
        const uint32_t kq = kqs[u], vq = vqs[u];
        if (half == 0) {                                       // one cluster per head stores the new entries
          const int64_t crw = p.cache_loc[b * L + tk];
          *reinterpret_cast<uint32_t*>(p.kc + crw * (HKV * D) + h * D + 2 * lane) = kq;
          *reinterpret_cast<uint32_t*>(p.vc + crw * (HKV * D) + h * D + 2 * lane) = vq;
        }
        const uint32_t rbar = mapa(bar + 16, 0);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
                     :: "r"(mapa(sbx_ + OFF_NEW + swz(tk, 2 * lane), 0)), "r"(kq), "r"(rbar) : "memory");
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
                     :: "r"(mapa(sbx_ + OFF_NEW + BLK + swz(tk, 2 * lane), 0)), "r"(vq), "r"(rbar) : "memory");
      }
    }
    if (rank < RGS) {                                          // rank 0: the new-key block over the pushed tile
      uint8_t* nk = smem + OFF_NEW;
      uint8_t* nv = nk + BLK;
#pragma unroll
      for (int k = 0; k < 4; ++k) {                            // rows 8 .. 15: zero (the block's padding keys)
        *reinterpret_cast<uint32_t*>(nk + swz(gid + 8, 16 * k + 4 * tig)) = 0u;
        *reinterpret_cast<uint32_t*>(nv + swz(gid + 8, 16 * k + 4 * tig)) = 0u;
      }
      asm volatile("{\n .reg .pred q;\n W: mbarrier.try_wait.parity.shared::cta.b64 q, [%0], 0;\n @!q bra W;\n}\n" :: "r"(bar + 16) : "memory");
      __syncwarp();                                            // the zero rows, for this warp's own ldmatrix
      named_sync(1 + KG, 64);                                  // key group 0's query fragments of row group rank are in
    // The new-key block for both row groups (rows 8 (2 rg + hr) + gid), into the fifth key-group slot.
    const uint32_t nks = smem_u32(smem + OFF_NEW);
#pragma unroll
    {
      const int g2 = rank;
      uint32_t qn[4][4];
      const uint32_t* qs = reinterpret_cast<const uint32_t*>(smem + OFF_QA) + g2 * 16 * 32 + lane;
#pragma unroll
      for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int e = 0; e < 4; ++e) qn[k][e] = qs[(4 * k + e) * 32];
      State sa;
      sa.m[0] = sa.m[1] = -INFINITY;
      sa.l[0] = sa.l[1] = 0.f;
#pragma unroll
      for (int u = 0; u < 4; ++u)
#pragma unroll
        for (int pa = 0; pa < 2; ++pa) sa.o[u][pa][0] = sa.o[u][pa][1] = sa.o[u][pa][2] = sa.o[u][pa][3] = 0.f;
      block(nks, nks + BLK, qn, lane, L, -0x40000000, -0x40000000, true, t0 + 2 * g2, p.qk_scale * ks_aux, sa);
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        sa.l[hr] += __shfl_xor_sync(0xffffffff, sa.l[hr], 1);
        sa.l[hr] += __shfl_xor_sync(0xffffffff, sa.l[hr], 2);
      }
#pragma unroll
      for (int hr = 0; hr < 2; ++hr)
        put_row(redh + hoff(KG * NR + 8 * (2 * g2 + hr) + gid), sa.o, hr, sa.m[hr], sa.l[hr], tig);
    }
      }
  }
  // (mk_b1x S8D) the aux warps waited in their branch, before their pushes
  __syncthreads();                                             // every partial is in
  TS(5);
  // Threads 0 .. 8 NR - 1: merge the key groups' normalized rows of (row q, dims 8j .. 8j + 7), push it in FP16.
  if (tid < NR * 16) {                                         // (mk_sv8fix M16) 16 threads a row, 4 dims each
    const int q = tid >> 4, j = tid & 15;
    float mg[KG + 1], lg[KG + 1];
    float4 og[KG + 1];                                         // FP32 rows: dims 4j .. 4j + 3
#pragma unroll
    for (int g = 0; g <= KG; ++g) {                            // slot KG: rank 0's new-key block (the aux warp)
      const uint8_t* rp = redh + hoff(g * NR + q);   // (mk_hrow)
      const bool ok = g < KG || (rank < RGS && (q >> 4) == rank);   // slot KG: ranks < RGS, their row group
      const float2 ml = ok ? *reinterpret_cast<const float2*>(rp + 4 * D) : make_float2(-INFINITY, 0.f);
      mg[g] = ml.x; lg[g] = ml.y;
      og[g] = ok ? *reinterpret_cast<const float4*>(rp + 16 * j) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float mmax = -INFINITY;
#pragma unroll
    for (int g = 0; g <= KG; ++g) mmax = fmaxf(mmax, mg[g]);
    const float msafe = mmax == -INFINITY ? 0.f : mmax;
    float lsum = 0.f, o4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int g = 0; g <= KG; ++g) {
      const float wg = ex2(mg[g] - msafe);                     // (mk_sv8un) the partial's weight (its rows are unnormalized)
      lsum += lg[g] * wg;
      o4[0] += og[g].x * wg; o4[1] += og[g].y * wg; o4[2] += og[g].z * wg; o4[3] += og[g].w * wg;
    }
    const int own = q / RPC;
    const uint32_t dst = smem_u32(smem + OFF_RECV) + (rank * RPC + q % RPC) * RROW;
    const uint32_t rdst = mapa(dst, own), rbar = mapa(bar, own);
    st_async4(rdst + 16 * j, o4[0], o4[1], o4[2], o4[3], rbar);   // (mk_sv8un) unnormalized FP32 rows pushed, l beside them
    if (j == 0) st_async2(rdst + 4 * D, mmax, lsum, rbar);
  }
  TS(6);
  // Owner: wait for the cluster's partials of its rows, merge, normalize, gate, store.
  if (rank < NOWN)                                             // (mk_sv8s6) the other ranks only push
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra W;\n}\n"
               :: "r"(bar) : "memory");
  TS(7);
  if (fin) {
    const uint8_t* rv = smem + OFF_RECV;
    const int fr = tid >> 5;
    float mr[C], lr[C];
    float2 vr[C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const uint8_t* rp = rv + (c * RPC + fr) * RROW;
      const float2 ml = *reinterpret_cast<const float2*>(rp + 4 * D);   // (mk_rules) FP32 rows
      mr[c] = ml.x; lr[c] = ml.y;
      vr[c] = *reinterpret_cast<const float2*>(rp + 4 * fd);
    }
    float mmax = -INFINITY;
#pragma unroll
    for (int c = 0; c < C; ++c) mmax = fmaxf(mmax, mr[c]);
    const float msafe = mmax == -INFINITY ? 0.f : mmax;
    float lsum = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const float wgt = ex2(mr[c] - msafe);                    // (mk_sv8un) unnormalized rows
      lsum += lr[c] * wgt;
      a0 += vr[c].x * wgt; a1 += vr[c].y * wgt;
    }
    const float inv = lsum > 0.f ? v_scale / lsum : 0.f;
    a0 *= inv; a1 *= inv;
    float ss = a0 * a0 + a1 * a1;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    const float rr = rsqrtf(ss / D + 1e-5f);
    const __nv_bfloat162 o2 = __floats2bfloat162_rn(a0 * rr / (1.f + __expf(-gate.x)), a1 * rr / (1.f + __expf(-gate.y)));
    *reinterpret_cast<__nv_bfloat162*>(p.out + ((int64_t)b * L + ft) * p.hq * D + fqh * D + fd) = o2;
  }
  TS(8);
}

}  // namespace sv8s6


static bool sv8s6_carve4() {                  // (mk_bv4s6) batch 4: sv8s6 at SMEM_USED, two CTAs an SM (the max shared carveout)
  static bool done = false;
  if (!done) {
    void* fs[4] = {(void*)sv8s6::verify_kernel<0>, (void*)sv8s6::verify_kernel<1>, (void*)sv8s6::verify_kernel<0, 1>, (void*)sv8s6::verify_kernel<1, 1>};
    for (void* f : fs) {
      cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, sv8s6::SMEM);
      cudaFuncSetAttribute(f, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared);
    }
    done = true;
  }
  return true;
}
static bool sv8s6_fits4() {                   // (mk_bv4s6) batch 4's 32 clusters of 6 all at once at SMEM_USED, else svk
  static int fits = -1;
  if (fits < 0) {
    sv8s6_carve4();
    int r = 1 << 30;
    for (int pg = 0; pg < 2; ++pg) {
      void* f = pg ? (void*)sv8s6::verify_kernel<1> : (void*)sv8s6::verify_kernel<0>;
      cudaLaunchConfig_t cfg = {};
      cfg.gridDim = dim3((unsigned)sv8s6::C, (unsigned)(sv8s6::HKV * sv8s6::NHALF), 4u);
      cfg.blockDim = dim3((unsigned)sv8s6::NT, 1, 1);
      cfg.dynamicSmemBytes = sv8s6::SMEM_USED;
      int n = 0;
      if (cudaOccupancyMaxActiveClusters(&n, f, &cfg) != cudaSuccess) { cudaGetLastError(); n = 0; }
      r = n < r ? n : r;
    }
    fits = r >= (int)(sv8s6::HKV * sv8s6::NHALF * 4) ? 1 : 0;
  }
  return fits == 1;
}
int64_t slide_sv8s6_b4() { return sv8s6_fits4() ? 1 : 0; }

static bool sv8s6_fits() {                    // (mk_sv8s6gate) batch 2's clusters of 6 all at once (one CTA an SM), else sv8
  static int fits = -1;
  if (fits < 0) {
    int r = 1 << 30;
    for (int pg = 0; pg < 2; ++pg) {
      void* f = pg ? (void*)sv8s6::verify_kernel<1> : (void*)sv8s6::verify_kernel<0>;
      cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, sv8s6::SMEM);
      cudaLaunchConfig_t cfg = {};
      cfg.gridDim = dim3((unsigned)sv8s6::C, (unsigned)(sv8s6::HKV * sv8s6::NHALF), 2u);
      cfg.blockDim = dim3((unsigned)sv8s6::NT, 1, 1);
      cfg.dynamicSmemBytes = sv8s6::SMEM;
      int n = 0;
      if (cudaOccupancyMaxActiveClusters(&n, f, &cfg) != cudaSuccess) { cudaGetLastError(); n = 0; }
      r = n < r ? n : r;
    }
    fits = r >= (int)(sv8s6::HKV * sv8s6::NHALF * 2) ? 1 : 0;
  }
  return fits == 1;
}

void slide_verify(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
                  torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out, int64_t page,
                  int64_t window, double qk_scale, int64_t hq) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(sv::verify_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, sv::SMEM);
    cudaFuncSetAttribute(sv::verify_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, sv::SMEM);
    if (sv::C > 8) {
      cudaFuncSetAttribute(sv::verify_kernel<0>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
      cudaFuncSetAttribute(sv::verify_kernel<1>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    }
    attr = true;
  }
  sv::Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = qkv.stride(0);
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = pt.data_ptr<int>();
  p.pt_stride = pt.stride(0);
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  {                                             // (mk_b1x INVP) the RoPE table's address, once
    static const float* invf = nullptr;
    if (!invf) { void* a = nullptr; cudaGetSymbolAddress(&a, sv::c_inv_freq); invf = reinterpret_cast<const float*>(a); }
    p.inv_freq = invf;
  }
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.page_shift = 31 - __builtin_clz((unsigned)page);
  p.window = (int)window; p.hq = (int)hq; p.qk_scale = (float)qk_scale;
  if (seq_lens.size(0) == 2 && sv8s6_fits()) {  // (mk_sv8s6) batch 2: sv8s6 (6-CTA clusters, 16 of them at one CTA an SM; mk_sv8s6gate: if they fit)
    static bool attr6 = false;
    if (!attr6) {
      cudaFuncSetAttribute(sv8s6::verify_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, sv8s6::SMEM);
      cudaFuncSetAttribute(sv8s6::verify_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, sv8s6::SMEM);
      cudaFuncSetAttribute(sv8s6::verify_kernel<0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, sv8s6::SMEM);   // (mk_ptpf2)
      cudaFuncSetAttribute(sv8s6::verify_kernel<1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, sv8s6::SMEM);
      attr6 = true;
    }
    static_assert(sizeof(sv8s6::Params) == sizeof(sv::Params), "same parameter layout");
    sv8s6::Params p6;
    memcpy(&p6, &p, sizeof(p6));
    {
      static const float* invf6 = nullptr;
      if (!invf6) { void* a = nullptr; cudaGetSymbolAddress(&a, sv8s6::c_inv_freq); invf6 = reinterpret_cast<const float*>(a); }
      p6.inv_freq = invf6;
    }
    dim3 grid6((unsigned)sv8s6::C, (unsigned)(sv8s6::HKV * sv8s6::NHALF), 2u);
    if (pt.stride(1) == 1 && pt.stride(0) == pt.size(1) && (int64_t)seq_lens.size(0) * pt.size(1) * 4 <= 1310720) {   // (mk_ptpf2) whole small rows: prefetch them
      if (p6.page_shift == 0) sv8s6::verify_kernel<1, 1><<<grid6, sv8s6::NT, sv8s6::SMEM, at::cuda::getCurrentCUDAStream()>>>(p6);
      else sv8s6::verify_kernel<0, 1><<<grid6, sv8s6::NT, sv8s6::SMEM, at::cuda::getCurrentCUDAStream()>>>(p6);
    } else if (p6.page_shift == 0) sv8s6::verify_kernel<1><<<grid6, sv8s6::NT, sv8s6::SMEM, at::cuda::getCurrentCUDAStream()>>>(p6);
    else sv8s6::verify_kernel<0><<<grid6, sv8s6::NT, sv8s6::SMEM, at::cuda::getCurrentCUDAStream()>>>(p6);
    return;
  }
  if (seq_lens.size(0) == 4 && sv8s6_fits4()) {  // (mk_bv4s6) batch 4: sv8s6 unpadded, two CTAs an SM, 32 clusters of 6 in one wave
    sv8s6_carve4();
    sv8s6::Params p6;
    memcpy(&p6, &p, sizeof(p6));
    {
      static const float* invf6 = nullptr;
      if (!invf6) { void* a = nullptr; cudaGetSymbolAddress(&a, sv8s6::c_inv_freq); invf6 = reinterpret_cast<const float*>(a); }
      p6.inv_freq = invf6;
    }
    dim3 grid6((unsigned)sv8s6::C, (unsigned)(sv8s6::HKV * sv8s6::NHALF), 4u);
    if (pt.stride(1) == 1 && pt.stride(0) == pt.size(1) && (int64_t)seq_lens.size(0) * pt.size(1) * 4 <= 1310720ll) {   // (mk_ptpf2) whole small rows: prefetch them (mk_bv4s6: the batch-4 cap)
      if (p6.page_shift == 0) sv8s6::verify_kernel<1, 1><<<grid6, sv8s6::NT, sv8s6::SMEM_USED, at::cuda::getCurrentCUDAStream()>>>(p6);
      else sv8s6::verify_kernel<0, 1><<<grid6, sv8s6::NT, sv8s6::SMEM_USED, at::cuda::getCurrentCUDAStream()>>>(p6);
    } else if (p6.page_shift == 0) sv8s6::verify_kernel<1><<<grid6, sv8s6::NT, sv8s6::SMEM_USED, at::cuda::getCurrentCUDAStream()>>>(p6);
    else sv8s6::verify_kernel<0><<<grid6, sv8s6::NT, sv8s6::SMEM_USED, at::cuda::getCurrentCUDAStream()>>>(p6);
    return;
  }
  if (seq_lens.size(0) <= 3) {                  // batch 1: sv8 (8-CTA clusters, every CTA on an SM of its own); (mk_Lrob2 SV8) 2-3 too
    static bool attr8 = false;
    if (!attr8) {
      cudaFuncSetAttribute(sv8::verify_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, sv8::SMEM);
      cudaFuncSetAttribute(sv8::verify_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, sv8::SMEM);
      cudaFuncSetAttribute(sv8::verify_kernel<0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, sv8::SMEM);   // (mk_ptpf2)
      cudaFuncSetAttribute(sv8::verify_kernel<1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, sv8::SMEM);
      attr8 = true;
    }
    static_assert(sizeof(sv8::Params) == sizeof(sv::Params), "same parameter layout");
    sv8::Params p8;
    memcpy(&p8, &p, sizeof(p8));
    {                                           // (mk_b1x INVP) sv8's own copy of the table
      static const float* invf8 = nullptr;
      if (!invf8) { void* a = nullptr; cudaGetSymbolAddress(&a, sv8::c_inv_freq); invf8 = reinterpret_cast<const float*>(a); }
      p8.inv_freq = invf8;
    }
    dim3 grid8((unsigned)sv8::C, (unsigned)(sv8::HKV * sv8::NHALF), (unsigned)seq_lens.size(0));   // (mk_Lrob2 SV8) a cluster set a request
    if (seq_lens.size(0) <= 3 && pt.stride(1) == 1 && pt.stride(0) == pt.size(1) && (int64_t)seq_lens.size(0) * pt.size(1) * 4 <= 1310720) {   // (mk_ptpf2) batches <= 3, whole small rows: prefetch them
      if (p8.page_shift == 0) sv8::verify_kernel<1, 1><<<grid8, sv8::NT, sv8::SMEM, at::cuda::getCurrentCUDAStream()>>>(p8);
      else sv8::verify_kernel<0, 1><<<grid8, sv8::NT, sv8::SMEM, at::cuda::getCurrentCUDAStream()>>>(p8);
    } else if (p8.page_shift == 0) sv8::verify_kernel<1><<<grid8, sv8::NT, sv8::SMEM, at::cuda::getCurrentCUDAStream()>>>(p8);
    else sv8::verify_kernel<0><<<grid8, sv8::NT, sv8::SMEM, at::cuda::getCurrentCUDAStream()>>>(p8);
    return;
  }
  dim3 grid((unsigned)sv::C, (unsigned)(sv::HKV * sv::NHALF), (unsigned)seq_lens.size(0));
  if (p.page_shift == 0) sv::verify_kernel<1><<<grid, sv::NT, sv::SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
  else sv::verify_kernel<0><<<grid, sv::NT, sv::SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
}

// ---- batched sliding-window verify: one cluster per request (see slide_verify_wg) ----
namespace sw {
namespace {

constexpr int D = 64, HKV = 2, G = 8, L = 8, BN = 64, S = 4, PD = S - 1, NT = 128;
constexpr int ROWB = HKV * D;                    // 128-byte cache rows (both heads)
constexpr int KV_STAGE = BN * ROWB;              // 8 KB per tensor per stage
constexpr int VT_BUF = 5120;                     // one head's V^T: 72 x 64 E4M3 (64B swizzle), padded to 1024
constexpr int NR = HKV * G * L;                  // 128 output rows per request
constexpr int RROW = 144;                        // (mk_Lsvkp16) a pushed row: 64 dims in FP16 (128 B), then m, l (8 B), 8 B pad
constexpr int OFF_K = 0, OFF_V = S * KV_STAGE, OFF_VT = 2 * S * KV_STAGE;
constexpr int OFF_RECV = OFF_VT + HKV * 2 * VT_BUF;
// The request's queries (8 tokens x 16 heads x 64, BF16) land by bulk copies in stage S - 1 (tokens 0-3 in its K tile,
// 4-7 in its V tile): the first copies fill stages 0 .. S - 2, and block S - 1's are issued inside the loop's first step,
// after its barrier, which every warp reaches only once it has read its queries. 8 instructions per CTA instead of 16
// loads per thread.
constexpr int QROW = HKV * G * D * 2;
static_assert(4 * QROW <= KV_STAGE && PD == S - 1, "four tokens' queries per tile of the last stage");
__device__ __forceinline__ int q_off(int t) { return (t < 4 ? OFF_K : OFF_V) + (S - 1) * KV_STAGE + (t & 3) * QROW; }
constexpr float THR = 2.75f;
constexpr float PSH = 6.f;
constexpr float MAGIC = 12582912.f;
__device__ const float c_inv_freq[32] = {__INVF__};
#ifdef SVK_TS
__device__ unsigned long long g_ts[1024][16];
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
#define TS(k) do { if (threadIdx.x == 0) g_ts[blockIdx.x][k] = gtime(); } while (0)
#else
#define TS(k) do { } while (0)
#endif

template <int C> struct CC {
  static constexpr int RPC = (NR + C - 1) / C;   // rows each CTA owns (the last owner may have fewer)
  static constexpr int OFF_BAR = OFF_RECV + C * RPC * RROW;   // one receive barrier per source CTA
  static constexpr int OFF_QBAR = OFF_BAR + 8 * C;            // the queries' bulk-copy barrier
  static constexpr int OFF_WSB = OFF_QBAR + 8;                // (svws) full[S], then empty[S] mbarriers
  static constexpr int SMEM = OFF_WSB + 16 * S + 32 + 8 * S + 1024;   // (mk_Lsvkpvt2) + V^T full[2], empty[2], V full[S]
  static constexpr int TPR = RPC <= 16 ? 8 : 4;                // owner merge: threads per row
  static constexpr int DPT = D / TPR;
  static_assert(RPC <= 32, "the owner's merge covers 32 rows (4 threads per row)");
};

struct Params {
  const __nv_bfloat16* qkv; int64_t qkv_stride;
  uint8_t* kc; uint8_t* vc;
  const int* pt; int64_t pt_stride;
  const int* seq_lens; const int64_t* cache_loc;
  const float* k_scale; const float* v_scale;
  __nv_bfloat16* out;
  int window, hq;
  uint32_t rowb;
  float qk_scale;
  int page_shift;                                // (mk_Lsvkpg) log2 of the page size (svk_kernel<C, 1>)
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int swz(int r, int byte) { return r * 128 + ((((byte >> 4) ^ (r & 7)) << 4) | (byte & 15)); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
  int n = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ const uint8_t* row_addr_r(const uint8_t* base, uint32_t r, uint32_t rowb) {
  uint64_t a;
  asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(a) : "r"(r), "r"(rowb), "l"(reinterpret_cast<uint64_t>(base)));
  return reinterpret_cast<const uint8_t*>(a);
}
__device__ __forceinline__ const uint8_t* row_addr_128(const uint8_t* base, uint32_t r) {   // (mk_svx RB) 128-byte rows
  uint64_t a;
  asm("mad.wide.u32 %0, %1, 128, %2;" : "=l"(a) : "r"(r), "l"(reinterpret_cast<uint64_t>(base)));
  return reinterpret_cast<const uint8_t*>(a);
}
__device__ __forceinline__ void cp_async16_if(uint32_t dst, const void* src, bool valid, bool doit) {   // (mk_svx RBP)
  int n = valid ? 16 : 0;
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n"
               :: "r"(dst), "l"(src), "r"(n), "r"((int)doit) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ uint32_t f32x2_to_e4m3x2(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  uint64_t d = (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
  uint64_t d = (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(512 >> 4) << 32;
  d |= (uint64_t)2 << 62;
  return d;
}
__device__ __forceinline__ int swz64(int r, int c, int b) { return r * 64 + ((c ^ ((r >> 1) & 3)) << 4) + b; }
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ uint32_t prmt2(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r;
}
__device__ __forceinline__ float cde(float s, float a, float b) {
  float u;
  asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(u) : "f"(s), "f"(a), "f"(b));
  return fmaf(u, 128.f, MAGIC);
}
__device__ __forceinline__ uint32_t code4(float a, float b, float c, float d) {
  return prmt2(prmt2(__float_as_uint(a), __float_as_uint(b), 0x0040), prmt2(__float_as_uint(c), __float_as_uint(d), 0x0040), 0x5410);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {   // (svws)
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {   // (svws)
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_sync1() { asm volatile("bar.sync 1, 128;\n" ::: "memory"); }   // (svws) the consumer warpgroup
template <int N> __device__ __forceinline__ void reg_fence(float (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
__device__ __forceinline__ void reg_fence(uint32_t (&r)[2][4]) {
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(r[i][j]) :: "memory");
}
__device__ __forceinline__ uint32_t mapa(uint32_t addr, int rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank)); return r;
}
__device__ __forceinline__ void st_async4u(uint32_t raddr, uint4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(raddr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(rbar) : "memory");
}
__device__ __forceinline__ void st_async2(uint32_t raddr, float a, float b, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
               :: "r"(raddr), "f"(a), "f"(b), "r"(rbar) : "memory");
}
__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
// cos and sin of the reference's FP32 angle pos * inv, reduced mod 2 pi (float Cody-Waite: 2 pi = c1 + c2 + c3).
__device__ __forceinline__ void rope_cs(int pos, float inv, float& c, float& s) {
  const float ang = (float)pos * inv;
  const float k = rintf(ang * 0.15915494309189535f);
  float r = fmaf(-k, 6.28125f, ang);
  r = fmaf(-k, 0x1.fb5444p-10f, r);
  r = fmaf(-k, 0x1.68cp-37f, r);
  __sincosf(r, &s, &c);
}

#define D32(x) "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3]), "+f"(x[4]), "+f"(x[5]), "+f"(x[6]), "+f"(x[7]), \
  "+f"(x[8]), "+f"(x[9]), "+f"(x[10]), "+f"(x[11]), "+f"(x[12]), "+f"(x[13]), "+f"(x[14]), "+f"(x[15]), \
  "+f"(x[16]), "+f"(x[17]), "+f"(x[18]), "+f"(x[19]), "+f"(x[20]), "+f"(x[21]), "+f"(x[22]), "+f"(x[23]), \
  "+f"(x[24]), "+f"(x[25]), "+f"(x[26]), "+f"(x[27]), "+f"(x[28]), "+f"(x[29]), "+f"(x[30]), "+f"(x[31])
#define D36(x) D32(x), "+f"(x[32]), "+f"(x[33]), "+f"(x[34]), "+f"(x[35])
__device__ __forceinline__ void wgmma_qk(float* d, const uint32_t* a, uint64_t b, int acc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %36, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, %37, p, 1, 1;\n}\n"
      : D32(d)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(acc), "l"(b));
}
__device__ __forceinline__ void wgmma_pv8(float* d, const uint32_t* a, uint64_t b) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
      "{%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
      : D36(d)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// Key column col of a block is kept for the row half r iff lo_r <= col < hi_r (fragments: n8 block j -> keys 8 j + 2 tig + {0, 1}).
__device__ __forceinline__ void apply_mask2(float* s, int lo0, int lo1, int hi0, int hi1, int tig) {
#pragma unroll
  for (int j = 0; j < 8; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int col = 8 * j + tig * 2 + (e & 1);
      const int lo = (e >> 1) ? lo1 : lo0, hi = (e >> 1) ? hi1 : hi0;
      if (col < lo || col >= hi) s[4 * j + e] = -INFINITY;
    }
}
// As the verify-full kernel's softmax: lazy max (raised when a row's block max exceeds it by 2^THR), P as E4M3 codes.
__device__ __forceinline__ void softmax(float* s, float (&o)[36], float (&msc)[2], uint32_t (&pa)[2][4], float escale) {
  float mx[2];
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    float t8[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) t8[j] = fmaxf(s[4 * j + 2 * rh], s[4 * j + 2 * rh + 1]);
#pragma unroll
    for (int w = 4; w >= 1; w >>= 1)
#pragma unroll
      for (int j = 0; j < w; ++j) t8[j] = fmaxf(t8[j], t8[j + w]);
    mx[rh] = t8[0];
  }
  if (__any_sync(0xffffffff, mx[0] * escale > msc[0] + THR || mx[1] * escale > msc[1] + THR)) {
    float t[2];
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffff, mx[rh], 1));
      mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffff, mx[rh], 2));
      t[rh] = mx[rh] * escale;
    }
    const bool n0 = t[0] > msc[0] + THR, n1 = t[1] > msc[1] + THR;
    float a0 = 1.f, a1 = 1.f;
    if (n0) { const float mn = ceilf(t[0] * 8.f) * 0.125f; a0 = ex2(msc[0] - mn); msc[0] = mn; }
    if (n1) { const float mn = ceilf(t[1] * 8.f) * 0.125f; a1 = ex2(msc[1] - mn); msc[1] = mn; }
#pragma unroll
    for (int j = 0; j < 9; ++j) { o[4 * j] *= a0; o[4 * j + 1] *= a0; o[4 * j + 2] *= a1; o[4 * j + 3] *= a1; }
  }
  const float A = escale * (8.f / 128.f);
  const float b0 = (8.f * (PSH - msc[0]) + 56.f) * (1.f / 128.f), b1 = (8.f * (PSH - msc[1]) + 56.f) * (1.f / 128.f);
#pragma unroll
  for (int kk = 0; kk < 2; ++kk)
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int ja = 4 * kk + 2 * hf, jb = ja + 1;
      pa[kk][2 * hf] = code4(cde(s[4 * ja], A, b0), cde(s[4 * ja + 1], A, b0), cde(s[4 * jb], A, b0), cde(s[4 * jb + 1], A, b0));
      pa[kk][2 * hf + 1] = code4(cde(s[4 * ja + 2], A, b1), cde(s[4 * ja + 3], A, b1), cde(s[4 * jb + 2], A, b1),
                                 cde(s[4 * jb + 3], A, b1));
    }
}

#define D16(x) "+r"(x[0]), "+r"(x[1]), "+r"(x[2]), "+r"(x[3]), "+r"(x[4]), "+r"(x[5]), "+r"(x[6]), "+r"(x[7]), \
  "+r"(x[8]), "+r"(x[9]), "+r"(x[10]), "+r"(x[11]), "+r"(x[12]), "+r"(x[13]), "+r"(x[14]), "+r"(x[15])
// d[16] (+)= A (64x32 E4M3, registers) * B (32x64, descriptor, K-major) with FP16 accumulators: register 2j + rh holds
// row gid + 8 rh, keys 8j + 2 tig, 8j + 2 tig + 1 (low, high half). Scores are RMS-normalized dot products (|S| <= 64),
// so FP16 keeps them to ~2^-11 relative, below the E4M3 code step.
__device__ __forceinline__ void wgmma_qk16(uint32_t* d, const uint32_t* a, uint64_t b, int acc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %20, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
      "{%16,%17,%18,%19}, %21, p, 1, 1;\n}\n"
      : D16(d)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(acc), "l"(b));
}
__device__ __forceinline__ void reg_fence16(uint32_t (&r)[16]) {
#pragma unroll
  for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(r[i]) :: "memory");
}
__device__ __forceinline__ uint32_t hmax2u(uint32_t a, uint32_t b) {
  uint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r;
}
// P's E4M3 codes of two scores (FP16x2) as the low bytes of two FP16 halves 1024 + code: u = sat(S a + b) (the clamp at 0),
// then u * 128 + 1024 rounds to the integer code (FP16 spacing is 1 in [1024, 2048)).
__device__ __forceinline__ uint32_t cde2(uint32_t s2, uint32_t a2, uint32_t b2) {
  uint32_t u, v;
  asm("fma.rn.sat.f16x2 %0, %1, %2, %3;" : "=r"(u) : "r"(s2), "r"(a2), "r"(b2));
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(v) : "r"(u), "r"(0x58005800u), "r"(0x64006400u));   // 128, 1024
  return v;
}
__device__ __forceinline__ uint32_t h2u(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
// Masks on FP16 score registers (see apply_mask): a masked key's half becomes -inf (0xFC00).
__device__ __forceinline__ void apply_mask16(uint32_t* s, int mode, int lim, int tig, int tok0) {
  const int l0 = mode == 0 ? lim : tok0 + 1, l1 = mode == 0 ? lim : tok0 + 2;
#pragma unroll
  for (int j = 0; j < 8; ++j)
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int col = 8 * j + tig * 2, l = rh ? l1 : l0;
      uint32_t v = s[2 * j + rh];
      if (col >= l) v = (v & 0xFFFF0000u) | 0x0000FC00u;
      if (col + 1 >= l) v = (v & 0x0000FFFFu) | 0xFC000000u;
      s[2 * j + rh] = v;
    }
}
// softmax() on FP16 scores: the same lazy max (raised in FP32), codes in FP16x2, four codes per word with one byte permute.
__device__ __forceinline__ void softmax16(const uint32_t* s, float (&o)[36], float (&msc)[2], uint32_t (&pa)[2][4], float escale) {
  float mx[2];
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    uint32_t t4[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) t4[j] = hmax2u(s[2 * j + rh], s[2 * (j + 4) + rh]);
    t4[0] = hmax2u(t4[0], t4[2]); t4[1] = hmax2u(t4[1], t4[3]);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&t4[0]));
    const float2 g = __half22float2(*reinterpret_cast<const __half2*>(&t4[1]));
    mx[rh] = fmaxf(fmaxf(f.x, f.y), fmaxf(g.x, g.y));
  }
  if (__any_sync(0xffffffff, mx[0] * escale > msc[0] + THR || mx[1] * escale > msc[1] + THR)) {
    float t[2];
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffff, mx[rh], 1));
      mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffff, mx[rh], 2));
      t[rh] = mx[rh] * escale;
    }
    const bool n0 = t[0] > msc[0] + THR, n1 = t[1] > msc[1] + THR;
    float a0 = 1.f, a1 = 1.f;
    if (n0) { const float mn = ceilf(t[0] * 8.f) * 0.125f; a0 = ex2(msc[0] - mn); msc[0] = mn; }
    if (n1) { const float mn = ceilf(t[1] * 8.f) * 0.125f; a1 = ex2(msc[1] - mn); msc[1] = mn; }
#pragma unroll
    for (int j = 0; j < 9; ++j) { o[4 * j] *= a0; o[4 * j + 1] *= a0; o[4 * j + 2] *= a1; o[4 * j + 3] *= a1; }
  }
  // b = (8 (PSH - msc) + 56) / 128 is an integer over 128 (msc is a multiple of 1/8): exact in FP16.
  const float A = escale * (8.f / 128.f);
  const uint32_t a2 = h2u(A, A);
  const float b0 = (8.f * (PSH - msc[0]) + 56.f) * (1.f / 128.f), b1 = (8.f * (PSH - msc[1]) + 56.f) * (1.f / 128.f);
  const uint32_t b2[2] = {h2u(b0, b0), h2u(b1, b1)};
#pragma unroll
  for (int kk = 0; kk < 2; ++kk)
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int ja = 4 * kk + 2 * hf, jb = ja + 1;
#pragma unroll
      for (int rh = 0; rh < 2; ++rh)
        pa[kk][2 * hf + rh] = prmt2(cde2(s[2 * ja + rh], a2, b2[rh]), cde2(s[2 * jb + rh], a2, b2[rh]), 0x6420);
    }
}

// softmax16 for both KV heads at once, the two heads' chains interleaved (one warp per scheduler: the loop is latency-bound),
// with one vote for both heads' lazy max (a head none of whose rows grows by 2^THR rescales by exactly 1).
__device__ __forceinline__ void softmax16x2(const uint32_t* sa, const uint32_t* sb, float (&oa)[36], float (&ob)[36],
                                            float (&ma)[2], float (&mb)[2], uint32_t (&pa)[2][4], uint32_t (&pb)[2][4],
                                            float escale) {
  float mx[2][2];
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    uint32_t ta[4], tb[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      ta[j] = hmax2u(sa[2 * j + rh], sa[2 * (j + 4) + rh]);
      tb[j] = hmax2u(sb[2 * j + rh], sb[2 * (j + 4) + rh]);
    }
    ta[0] = hmax2u(hmax2u(ta[0], ta[2]), hmax2u(ta[1], ta[3]));
    tb[0] = hmax2u(hmax2u(tb[0], tb[2]), hmax2u(tb[1], tb[3]));
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&ta[0]));
    const float2 g = __half22float2(*reinterpret_cast<const __half2*>(&tb[0]));
    mx[0][rh] = fmaxf(f.x, f.y);
    mx[1][rh] = fmaxf(g.x, g.y);
  }
  if (__any_sync(0xffffffff, mx[0][0] * escale > ma[0] + THR || mx[0][1] * escale > ma[1] + THR ||
                             mx[1][0] * escale > mb[0] + THR || mx[1][1] * escale > mb[1] + THR)) {
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) mx[h][rh] = fmaxf(mx[h][rh], __shfl_xor_sync(0xffffffff, mx[h][rh], 1));
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) mx[h][rh] = fmaxf(mx[h][rh], __shfl_xor_sync(0xffffffff, mx[h][rh], 2));
    float a[2][2];
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const float t0 = mx[0][rh] * escale, t1 = mx[1][rh] * escale;
      a[0][rh] = 1.f; a[1][rh] = 1.f;
      if (t0 > ma[rh] + THR) { const float mn = ceilf(t0 * 8.f) * 0.125f; a[0][rh] = ex2(ma[rh] - mn); ma[rh] = mn; }
      if (t1 > mb[rh] + THR) { const float mn = ceilf(t1 * 8.f) * 0.125f; a[1][rh] = ex2(mb[rh] - mn); mb[rh] = mn; }
    }
#pragma unroll
    for (int j = 0; j < 9; ++j) {
      oa[4 * j] *= a[0][0]; oa[4 * j + 1] *= a[0][0]; oa[4 * j + 2] *= a[0][1]; oa[4 * j + 3] *= a[0][1];
      ob[4 * j] *= a[1][0]; ob[4 * j + 1] *= a[1][0]; ob[4 * j + 2] *= a[1][1]; ob[4 * j + 3] *= a[1][1];
    }
  }
  const float A = escale * (8.f / 128.f);
  const uint32_t a2 = h2u(A, A);
  const uint32_t ba[2] = {h2u((8.f * (PSH - ma[0]) + 56.f) * (1.f / 128.f), (8.f * (PSH - ma[0]) + 56.f) * (1.f / 128.f)),
                          h2u((8.f * (PSH - ma[1]) + 56.f) * (1.f / 128.f), (8.f * (PSH - ma[1]) + 56.f) * (1.f / 128.f))};
  const uint32_t bb[2] = {h2u((8.f * (PSH - mb[0]) + 56.f) * (1.f / 128.f), (8.f * (PSH - mb[0]) + 56.f) * (1.f / 128.f)),
                          h2u((8.f * (PSH - mb[1]) + 56.f) * (1.f / 128.f), (8.f * (PSH - mb[1]) + 56.f) * (1.f / 128.f))};
#pragma unroll
  for (int kk = 0; kk < 2; ++kk)
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int ja = 4 * kk + 2 * hf, jb = ja + 1;
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        pa[kk][2 * hf + rh] = prmt2(cde2(sa[2 * ja + rh], a2, ba[rh]), cde2(sa[2 * jb + rh], a2, ba[rh]), 0x6420);
        pb[kk][2 * hf + rh] = prmt2(cde2(sb[2 * ja + rh], a2, bb[rh]), cde2(sb[2 * jb + rh], a2, bb[rh]), 0x6420);
      }
    }
}

// softmax16x2 without a branch (the raise is the common path here, as in verify1's softmax16x2f): each head's two row
// halves' FP16 maxima packed into one FP16x2, two shuffles per head, the raise by selects (a row whose max stays rescales
// by exactly 1). Same results as softmax16x2.
__device__ __forceinline__ void softmax16x2bf(const uint32_t* sa, const uint32_t* sb, float (&oa)[36], float (&ob)[36],
                                              float (&ma)[2], float (&mb)[2], uint32_t (&pa)[2][4], uint32_t (&pb)[2][4],
                                              float escale) {
  uint32_t ha[2], hb[2];
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    uint32_t ta[4], tb[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      ta[j] = hmax2u(sa[2 * j + rh], sa[2 * (j + 4) + rh]);
      tb[j] = hmax2u(sb[2 * j + rh], sb[2 * (j + 4) + rh]);
    }
    ha[rh] = hmax2u(hmax2u(ta[0], ta[2]), hmax2u(ta[1], ta[3]));
    hb[rh] = hmax2u(hmax2u(tb[0], tb[2]), hmax2u(tb[1], tb[3]));
  }
  uint32_t mma = hmax2u(prmt2(ha[0], ha[1], 0x5410), prmt2(ha[0], ha[1], 0x7632));   // (row half 0's max, row half 1's)
  uint32_t mmb = hmax2u(prmt2(hb[0], hb[1], 0x5410), prmt2(hb[0], hb[1], 0x7632));
  mma = hmax2u(mma, __shfl_xor_sync(0xffffffff, mma, 1));
  mmb = hmax2u(mmb, __shfl_xor_sync(0xffffffff, mmb, 1));
  mma = hmax2u(mma, __shfl_xor_sync(0xffffffff, mma, 2));
  mmb = hmax2u(mmb, __shfl_xor_sync(0xffffffff, mmb, 2));
  const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&mma));
  const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&mmb));
  const float t[2][2] = {{fa.x * escale, fa.y * escale}, {fb.x * escale, fb.y * escale}};
  float sc[2][2];
  uint32_t ba[2], bb[2];
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    {
      const bool up = t[0][rh] > ma[rh] + THR;
      const float mn = up ? ceilf(t[0][rh] * 8.f) * 0.125f : ma[rh];
      const float e = ex2(ma[rh] - mn);
      sc[0][rh] = up ? e : 1.f;
      ma[rh] = mn;
      const float bv = (8.f * (PSH - mn) + 56.f) * (1.f / 128.f);
      ba[rh] = h2u(bv, bv);
    }
    {
      const bool up = t[1][rh] > mb[rh] + THR;
      const float mn = up ? ceilf(t[1][rh] * 8.f) * 0.125f : mb[rh];
      const float e = ex2(mb[rh] - mn);
      sc[1][rh] = up ? e : 1.f;
      mb[rh] = mn;
      const float bv = (8.f * (PSH - mn) + 56.f) * (1.f / 128.f);
      bb[rh] = h2u(bv, bv);
    }
  }
#pragma unroll
  for (int j = 0; j < 9; ++j) {
    oa[4 * j] *= sc[0][0]; oa[4 * j + 1] *= sc[0][0]; oa[4 * j + 2] *= sc[0][1]; oa[4 * j + 3] *= sc[0][1];
    ob[4 * j] *= sc[1][0]; ob[4 * j + 1] *= sc[1][0]; ob[4 * j + 2] *= sc[1][1]; ob[4 * j + 3] *= sc[1][1];
  }
  const float A = escale * (8.f / 128.f);
  const uint32_t a2 = h2u(A, A);
#pragma unroll
  for (int kk = 0; kk < 2; ++kk)
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int ja = 4 * kk + 2 * hf, jb = ja + 1;
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        pa[kk][2 * hf + rh] = prmt2(cde2(sa[2 * ja + rh], a2, ba[rh]), cde2(sa[2 * jb + rh], a2, ba[rh]), 0x6420);
        pb[kk][2 * hf + rh] = prmt2(cde2(sb[2 * ja + rh], a2, bb[rh]), cde2(sb[2 * jb + rh], a2, bb[rh]), 0x6420);
      }
    }
}


// apply_mask2 on FP16 score registers: a masked key's half becomes -inf (0xFC00).
__device__ __forceinline__ void apply_mask2_16(uint32_t* s, int lo0, int lo1, int hi0, int hi1, int tig) {
#pragma unroll
  for (int j = 0; j < 8; ++j)
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int col = 8 * j + tig * 2, lo = rh ? lo1 : lo0, hi = rh ? hi1 : hi0;
      uint32_t x = s[2 * j + rh];
      if (col < lo || col >= hi) x = (x & 0xFFFF0000u) | 0x0000FC00u;
      if (col + 1 < lo || col + 1 >= hi) x = (x & 0x0000FFFFu) | 0xFC000000u;
      s[2 * j + rh] = x;
    }
}

// (mk_svx MASK2) the mask of a block as FP16x2 words (+inf visible, -inf masked; low half col, high half col + 1), for
// min.f16x2 on both heads' scores: row half rh sees keys lo_rh <= col < hi_rh.
__device__ __forceinline__ void mask_words16(uint32_t* m, int lo0, int lo1, int hi0, int hi1, int tig) {
#pragma unroll
  for (int j = 0; j < 8; ++j)
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int col = 8 * j + tig * 2, lo = rh ? lo1 : lo0, hi = rh ? hi1 : hi0;
      const uint32_t a = (col >= lo && col < hi) ? 0x7C00u : 0xFC00u;
      const uint32_t b = (col + 1 >= lo && col + 1 < hi) ? 0x7C000000u : 0xFC000000u;
      m[2 * j + rh] = a | b;
    }
}
__device__ __forceinline__ uint32_t hmin2u(uint32_t a, uint32_t b) {
  uint32_t r; asm("min.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r;
}

template <int C, int PG = 0>                    // (mk_Lsvkpg) PG 1: pages of 2^p.page_shift rows
__global__ void __launch_bounds__(2 * NT, 2) svk_kernel(Params p) {   // (svws) warpgroup 0 consumes, 1 produces
  constexpr int RPC = CC<C>::RPC;
  constexpr bool PVT = C >= 7;                   // (mk_Lsvkpvt2) the producer builds V^T (at most 5 blocks a CTA)
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = smem_u32(smem);
  const int wg = threadIdx.x >> 7;                // (svws) 0: the consumer warpgroup (attention); 1: the producer (copies)
  const int tid = threadIdx.x & (NT - 1), lane = tid & 31, wi = tid >> 5;
  const int gid = lane >> 2, tig = lane & 3;
  const int rank = blockIdx.x % C, b = blockIdx.x / C;     // 1-D clusters of C consecutive CTAs: rank = cluster rank
  int brk = C - 1 - rank;                                  // the block rank: blocks are dealt from the cluster's last CTA
  if constexpr (C == 11) brk = rank == 0 ? 1 : (rank == 9 ? 10 : brk);   // (mk_svx RMAP) block 32 off the always-shared rank 0
  const int own0 = rank * RPC, nown = min(RPC, NR - own0);
  const uint32_t bar = sb + CC<C>::OFF_BAR;
  TS(0);
  const uint32_t qbar = sb + CC<C>::OFF_QBAR;
  const uint32_t wsb = sb + CC<C>::OFF_WSB;
  if (threadIdx.x == 0) {                        // the queries' barrier now; the receive barriers after the first copies
    mbar_init(qbar, 1);
#pragma unroll
    for (int s2 = 0; s2 < S; ++s2) { mbar_init(wsb + 8 * s2, NT); mbar_init(wsb + 8 * (S + s2), PVT ? 256 : 128); }   // (svws) full, empty ((mk_Lsvkpvt2) PVT: consumer + producer)
    if constexpr (PVT) {
#pragma unroll
      for (int b2 = 0; b2 < 2; ++b2) { mbar_init(wsb + 8 * (2 * S + b2), 128); mbar_init(wsb + 8 * (2 * S + 2 + b2), 128); }   // V^T full, empty
#pragma unroll
      for (int s2 = 0; s2 < S; ++s2) mbar_init(wsb + 8 * (2 * S + 4 + s2), NT);   // V full (full[] = the keys')
    }
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(qbar), "r"((uint32_t)(L * QROW)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();                               // (the other warps issue copies on qbar)
  // (svws) The roles split here, each with its own code to the end (code after a setmaxnreg must fit the smaller budget
  // if both roles ran it).
  if (wg) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 64;\n" ::: "memory");
    cluster_arrive_relaxed();                    // (the producer inits nothing the cluster waits for)
    if constexpr (PVT) mbar_arrive(wsb + 8 * (S + (S - 1)));   // (mk_Lsvkpvt2) the producer's half of stage S - 1's first release (the queries')
    {                                              // (svws) the producer: entries and copies, svk's order
      const int seq = p.seq_lens[b];
      const int lo0 = max(seq - p.window + 1, 0);
      const int ntot = (seq + L - lo0 + BN - 1) / BN;
      const int nbr = ntot > brk ? (ntot - 1 - brk) / C + 1 : 0;
      const int nb = max(nbr, 1);
      const int pc = tid & 7, prg = tid >> 3;
      const int* ptb = p.pt + (int64_t)b * p.pt_stride;
      uint32_t doff[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) doff[i] = sb + OFF_K + swz(4 * prg + i, pc * 16);
      const uint8_t* kb0 = p.kc + pc * 16;
      const uint8_t* vb0 = p.vc + pc * 16;
      const int kmax = max(seq - 1, 0);
      const int psh = PG ? p.page_shift : 0, pmk = (1 << psh) - 1;   // (mk_Lsvkpg)
      auto load_pt = [&](int j, int (&e)[4]) {
        const int kb = seq + L - BN * (brk + C * j + 1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int kp = kb + 4 * prg + i;
          const int kc = min(max(kp, lo0), kmax);
          const int v = PG ? (__ldg(ptb + (kc >> psh)) << psh) | (kc & pmk) : __ldg(ptb + kc);   // (mk_Lsvkpg) the flat row
          e[i] = j >= nb ? -1 : (kp >= seq ? -2 : (kp >= lo0 ? v : -1));
        }
      };
      auto issue = [&](int j, const int (&e)[4]) {  // block j into stage j % S, once its last user released it
        const int st = j % S;
        const int need = st == S - 1 ? j / S : j / S - 1;   // (stage S - 1's first phase: the queries)
        if (need >= 0) mbar_wait(wsb + 8 * (S + st), need & 1);
        const uint32_t so = st * KV_STAGE;
        if constexpr (PVT) {                       // (mk_Lsvkpvt2) the keys, their barrier, then the values and theirs
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const bool ok = e[i] >= 0, doit = e[i] != -2;   // (mk_svx RBP) rows past seq: no copy (rank 0 writes them)
            cp_async16_if(doff[i] + so, ok ? row_addr_128(kb0, (uint32_t)e[i]) : kb0, ok, doit);
          }
          asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(wsb + 8 * st) : "memory");
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const bool ok = e[i] >= 0, doit = e[i] != -2;
            cp_async16_if(doff[i] + so + (OFF_V - OFF_K), ok ? row_addr_128(vb0, (uint32_t)e[i]) : vb0, ok, doit);
          }
          asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(wsb + 8 * (2 * S + 4 + st)) : "memory");   // (also covers the keys)
        } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const bool ok = e[i] >= 0, doit = e[i] != -2;   // (mk_svx RBP) rows past seq: no copy (rank 0 writes them)
          cp_async16_if(doff[i] + so, ok ? row_addr_128(kb0, (uint32_t)e[i]) : kb0, ok, doit);
          cp_async16_if(doff[i] + so + (OFF_V - OFF_K), ok ? row_addr_128(vb0, (uint32_t)e[i]) : vb0, ok, doit);
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(wsb + 8 * st) : "memory");
        }
      };
      // (Lsvt13, b1slide's PVT_F4) V^T rows d0 = 2 gid + 16 k and d0 + 1: lanes gid >= 4 store the odd row first, so each STS
      // covers 32 banks; swz64(d, wi, 4 tig) = 64 d + 16 (wi ^ (gid & 3)) + 4 tig for these rows: the lane offsets once
      const uint32_t vsel0 = gid >= 4 ? 0x7531u : 0x6420u;   // (Lsvt15) the other row's selector is vsel0 ^ 0x1111, its offset vtl0 ^ 64
      const int vtl0 = 128 * gid + ((wi ^ (gid & 3)) << 4) + 4 * tig + 64 * (gid >> 2);
      auto build_vt = [&](int j) {                  // (mk_Lsvkpvt2) block j's V^T, both heads (L13o's consumer ld_v / st_v)
        mbar_wait(wsb + 8 * (2 * S + 4 + (j % S)), (j / S) & 1);   // block j's values (and keys), every producer thread's
        if (j >= 2) mbar_wait(wsb + 8 * (2 * S + 2 + (j & 1)), ((j - 2) >> 1) & 1);   // P.V(j - 2) done: V^T[j & 1] free
        uint32_t x[4][4];
        {
          const uint32_t vsrc = sb + OFF_V + (j % S) * KV_STAGE;
          const int key = 16 * wi + 8 * ((lane >> 3) & 1) + (lane & 7);
#pragma unroll
          for (int cp = 0; cp < 4; ++cp) ldsm_x4_t(x[cp], vsrc + swz(key, (2 * cp + (lane >> 4)) * 16));
        }
#pragma unroll
        for (int hv = 0; hv < 2; ++hv) {
          uint8_t* vt = smem + OFF_VT + (hv * 2 + (j & 1)) * VT_BUF;
#pragma unroll
          for (int cq = 0; cq < 2; ++cq)
#pragma unroll
            for (int qq = 0; qq < 2; ++qq) {
              const uint32_t* r = x[2 * hv + cq];
              *reinterpret_cast<uint32_t*>(vt + vtl0 + 1024 * (2 * cq + qq)) = prmt2(r[2 * qq], r[2 * qq + 1], vsel0);   // (Lsvt13 F4) row 16 k + 2 gid + dh
              *reinterpret_cast<uint32_t*>(vt + (vtl0 ^ 64) + 1024 * (2 * cq + qq)) = prmt2(r[2 * qq], r[2 * qq + 1], vsel0 ^ 0x1111u);   // and the other
            }
        }
        fence_async_smem();                         // this thread's V^T words, for the consumer's P.V wgmmas
        mbar_arrive(wsb + 8 * (2 * S + (j & 1)));   // V^T(j) built
        mbar_arrive(wsb + 8 * (S + (j % S)));       // block j's V read: the producer's half of the stage's release
      };
      int e0[4], e1[4], e2[4], e3[4], e4[4];
      load_pt(0, e0); load_pt(1, e1); load_pt(2, e2); load_pt(3, e3); load_pt(4, e4);
      issue(0, e0);
      if (1 < nb) issue(1, e1);
      if constexpr (PVT) {                         // (mk_Lsvkpvt2)
        mbar_wait(wsb + 8 * (2 * S + 4), 0);       // (mk_svx DEFER) block 0 landed (its V barrier): the later blocks' copies now
        asm volatile("bar.sync 2, 256;\n" ::: "memory");   // the consumer's rows of block 0's stage (rank 0's new keys) written
        build_vt(0);
        if (2 < nb) issue(2, e2);
        if (3 < nb) issue(3, e3);
        if (4 < nb) issue(4, e4);
        for (int j = 1; j < nb; ++j) {             // V^T(j), then block j + S's copies into block j's stage (none at C >= 7, 2,048 keys)
          build_vt(j);
          if (j + S < nb) {
            int e[4];
            load_pt(j + S, e);
            issue(j + S, e);
          }
        }
      } else {
      mbar_wait(wsb, 0);                           // (mk_svx DEFER) block 0 landed: the later blocks' copies now
      if (2 < nb) issue(2, e2);
      if (3 < nb) issue(3, e3);
      if (4 < nb) issue(4, e4);
      for (int j = 5; j < nb; ++j) {
        int e[4];
        load_pt(j, e);
        issue(j, e);
      }
      }
    }
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    cluster_wait();
  } else {                                       // (svws) the consumer: the rest of the kernel
  asm volatile("setmaxnreg.inc.sync.aligned.u32 192;\n" ::: "memory");
  if (lane < 2) {                                // token 2 wi + lane's queries: one bulk copy (two per warp)
    const int t = 2 * wi + lane;
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 :: "r"(sb + q_off(t)), "l"(p.qkv + (int64_t)(b * L + t) * p.qkv_stride), "r"((uint32_t)QROW), "r"(qbar)
                 : "memory");
  }

  // seq_lens and the scales first (the page-table loads wait on them), then the raw loads (queries; the owner's gate values;
  // rank 0: the new keys and values).
  const int seq = p.seq_lens[b];
  const float k_scale = *p.k_scale, v_scale = *p.v_scale;
  // Owner duty: rows own0 + fr (fr < nown; row R = h 64 + 16 w + 8 rh + g: token 2 w + rh, query head h G + g), DPT dims
  // per thread (TPR threads per row).
  constexpr int TPR = CC<C>::TPR, DPT = CC<C>::DPT;
  const int fr = tid / TPR, fdim = (tid % TPR) * DPT;
  const bool fown = fr < nown;
  const int frow = own0 + (fown ? fr : 0);
  const int fh = frow >> 6, fr64 = frow & 63, ftok = 2 * (fr64 >> 4) + ((fr64 >> 3) & 1), fqh = fh * G + (fr64 & 7);
  uint4 graw[DPT / 8];
#pragma unroll
  for (int k = 0; k < DPT / 8; ++k) graw[k] = make_uint4(0, 0, 0, 0);
  if (fown) {
    const __nv_bfloat16* g = p.qkv + (int64_t)(b * L + ftok) * p.qkv_stride + (p.hq + 2 * HKV) * D + fqh * D + fdim;
#pragma unroll
    for (int k = 0; k < DPT / 8; ++k) graw[k] = *reinterpret_cast<const uint4*>(g + 8 * k);
  }
  // this lane's RoPE frequency: f = lane >> 2 (= 2 q4 + pr) of tig lane & 3 (see the RoPE gather below)
  const float qfl = c_inv_freq[16 * ((lane >> 3) >> 1) + 8 * ((lane >> 3) & 1) + 2 * (lane & 3) + ((lane >> 2) & 1)];
  const int ne8 = tid & 7, nhh = (tid >> 3) & 1, ntok = tid >> 4;
  uint4 nkk = make_uint4(0, 0, 0, 0), nvv = make_uint4(0, 0, 0, 0);
  int64_t ncrow = 0;
  if (brk == 0) {
    const __nv_bfloat16* krow = p.qkv + (int64_t)(b * L + ntok) * p.qkv_stride + (p.hq + nhh) * D + ne8 * 8;
    nkk = *reinterpret_cast<const uint4*>(krow);
    nvv = *reinterpret_cast<const uint4*>(krow + HKV * D);
    ncrow = p.cache_loc[b * L + ntok];
#pragma unroll
    for (int q = 0; q < 4; ++q)                  // (mk_Lnkf2) the new keys' RoPE frequencies, copied now (not sunk to their use)
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(sb + OFF_RECV + 16 * tid + 4 * q), "l"(c_inv_freq + 4 * ne8 + q) : "memory");
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  }

  // The blocks: end-aligned (see above); this CTA's are t = rank + C j, j < nbr (at least one: a fully masked one when the
  // window has fewer than C blocks, which keeps the loop's shape and pushes an empty partial).
  TS(1);
  const int lo0 = max(seq - p.window + 1, 0);    // the oldest key any token's window holds (token 0's)
  const int ntot = (seq + L - lo0 + BN - 1) / BN;
  const int nbr = ntot > brk ? (ntot - 1 - brk) / C + 1 : 0;
  const int nb = max(nbr, 1);
  // (svws) the page-table entries and the copies: the producer's

  for (int z = tid; z < HKV * 2 * 32; z += NT) {   // rows 64..71 of each V^T buffer: E4M3 ones (0x38), then zeros
    const int buf = z >> 5, w16 = z & 31;
    const uint32_t v = w16 < 4 ? 0x38383838u : 0u;
    *reinterpret_cast<uint4*>(smem + OFF_VT + buf * VT_BUF + 64 * 64 + w16 * 16) = make_uint4(v, v, v, v);
  }
  // Rank 0: the new keys (normalized, rotated, quantized) and values to the cache and to rows 56.. of block 0's stage.
  if (brk == 0) {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");   // (mk_Lnkf2) this thread's frequencies
    const float4 nkf = *reinterpret_cast<const float4*>(smem + OFF_RECV + 16 * tid);
    const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&nkk);
    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&nvv);
    float ss = 0.f;
#pragma unroll
    for (int e2 = 0; e2 < 4; ++e2) { const float2 f = __bfloat1622float2(k2[e2]); ss += f.x * f.x + f.y * f.y; }
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    ss += __shfl_xor_sync(0xffffffff, ss, 4);
    const float kr = rsqrtf(ss / D + 1e-5f) / k_scale, vi = 1.f / v_scale;
    uint32_t nkq[2], nvq[2];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      float2 a0 = __bfloat1622float2(k2[2 * c]), a1 = __bfloat1622float2(k2[2 * c + 1]);
      const float2 b0 = __bfloat1622float2(v2[2 * c]), b1 = __bfloat1622float2(v2[2 * c + 1]);
      float cc, sn;
      rope_cs(seq + ntok, c ? nkf.z : nkf.x, cc, sn);   // (mk_Lnkf2)
      a0 = make_float2(a0.x * cc - a0.y * sn, a0.x * sn + a0.y * cc);
      rope_cs(seq + ntok, c ? nkf.w : nkf.y, cc, sn);
      a1 = make_float2(a1.x * cc - a1.y * sn, a1.x * sn + a1.y * cc);
      nkq[c] = f32x2_to_e4m3x2(a0.x * kr, a0.y * kr) | (f32x2_to_e4m3x2(a1.x * kr, a1.y * kr) << 16);
      nvq[c] = f32x2_to_e4m3x2(b0.x * vi, b0.y * vi) | (f32x2_to_e4m3x2(b1.x * vi, b1.y * vi) << 16);
    }
    const int byte = nhh * D + ne8 * 8;
    *reinterpret_cast<uint2*>(p.kc + ncrow * ROWB + byte) = make_uint2(nkq[0], nkq[1]);
    *reinterpret_cast<uint2*>(p.vc + ncrow * ROWB + byte) = make_uint2(nvq[0], nvq[1]);
    *reinterpret_cast<uint2*>(smem + OFF_K + swz(BN - L + ntok, byte)) = make_uint2(nkq[0], nkq[1]);
    *reinterpret_cast<uint2*>(smem + OFF_V + swz(BN - L + ntok, byte)) = make_uint2(nvq[0], nvq[1]);
    fence_async_smem();
  }
  if constexpr (PVT) asm volatile("bar.arrive 2, 256;\n" ::: "memory");   // (mk_Lsvkpvt2) block 0's stage rows written: the producer may read V(0)
  // Queries of both KV heads as E4M3 A fragments (normalized, x qk_scale_factor via escale, rotated at each token's position).
  const float escale = p.qk_scale * k_scale;
  // RoPE cos / sin of this thread's 16 (token, frequency) pairs: a warp needs 64 (2 tokens x 8 frequencies x 4 tig), lane l
  // computes frequency l >> 2 of tig l & 3 for both tokens, every thread gathers its own by shuffles.
  float rc[2][8], rs[2][8];
  {
    float cl[2], sl[2];
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) rope_cs(seq + 2 * wi + rh, qfl, cl[rh], sl[rh]);
#pragma unroll
    for (int rh = 0; rh < 2; ++rh)
#pragma unroll
      for (int f = 0; f < 8; ++f) {
        rc[rh][f] = __shfl_sync(0xffffffff, cl[rh], 4 * f + tig);
        rs[rh][f] = __shfl_sync(0xffffffff, sl[rh], 4 * f + tig);
      }
  }
  asm volatile("{\n .reg .pred q;\n W: mbarrier.try_wait.parity.shared::cta.b64 q, [%0], 0;\n @!q bra W;\n}\n" :: "r"(qbar) : "memory");
  uint2 qraw[HKV][2][4];
#pragma unroll
  for (int h = 0; h < HKV; ++h)
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const uint8_t* row = smem + q_off(2 * wi + rh) + ((h * G + gid) * D) * 2;
#pragma unroll
      for (int q4 = 0; q4 < 4; ++q4)
        qraw[h][rh][q4] = *reinterpret_cast<const uint2*>(row + ((q4 >> 1) * 32 + (q4 & 1) * 16 + tig * 4) * 2);
    }
  mbar_arrive(wsb + 8 * (S + (S - 1)));   // (svws) the queries are read: stage S - 1's first empty phase
  uint32_t qa[HKV][2][4];
#pragma unroll
  for (int h = 0; h < HKV; ++h) {
    float x[2][16];
#pragma unroll
    for (int rh = 0; rh < 2; ++rh)
#pragma unroll
      for (int q4 = 0; q4 < 4; ++q4) {
        uint2 v = qraw[h][rh][q4];
        float2 f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.y));
        x[rh][4 * q4] = f0.x; x[rh][4 * q4 + 1] = f0.y; x[rh][4 * q4 + 2] = f1.x; x[rh][4 * q4 + 3] = f1.y;
      }
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) ss += x[rh][i] * x[rh][i];
      ss += __shfl_xor_sync(0xffffffff, ss, 1);
      ss += __shfl_xor_sync(0xffffffff, ss, 2);
      const float r = rsqrtf(ss / D + 1e-5f);
#pragma unroll
      for (int q4 = 0; q4 < 4; ++q4)
#pragma unroll
        for (int pr = 0; pr < 2; ++pr) {
          const float c = rc[rh][2 * q4 + pr], sn = rs[rh][2 * q4 + pr];
          const float e0v = x[rh][4 * q4 + 2 * pr] * r, e1v = x[rh][4 * q4 + 2 * pr + 1] * r;
          x[rh][4 * q4 + 2 * pr] = e0v * c - e1v * sn;
          x[rh][4 * q4 + 2 * pr + 1] = e0v * sn + e1v * c;
        }
    }
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
#pragma unroll
      for (int up = 0; up < 2; ++up)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          const float* y = &x[rh][4 * (ks * 2 + up)];
          qa[h][ks][up * 2 + rh] = f32x2_to_e4m3x2(y[0], y[1]) | (f32x2_to_e4m3x2(y[2], y[3]) << 16);
        }
  }
  TS(3);
  TS(2);
  // The receive barriers (barrier c: source CTA c's rows of this owner), while block 0 flies: mbarrier.init takes a uniform
  // address, so the C inits run one after another; then the cluster arrive (with the init fence, every barrier exists
  // before any CTA pushes: the pushes come after cluster_wait).
  if constexpr ((C > 8)) {                       // (mk_svkb) one receive barrier: every source's rows of this owner
    if (lane == 0 && wi == 0) {
      mbar_init(bar, 1);
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                   :: "r"(bar), "r"((uint32_t)((C - 1) * nown * RROW)) : "memory");   // (mk_Lself) its own rows are not copied
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
  } else
  {                                              // barrier c by lane c / 4 of warp c % 4: at most three inits per warp
    const int c = 4 * lane + wi;
    if (c < C) {
      mbar_init(bar + 8 * c, 1);
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                   :: "r"(bar + 8 * c), "r"((uint32_t)(c == rank ? 0 : nown * RROW)) : "memory");   // (mk_Lself) its own: 0 bytes
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
  }
  __syncwarp();
  cluster_arrive_relaxed();
  float o0[36], o1[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) { o0[i] = 0.f; o1[i] = 0.f; }
  float msc0[2] = {-INFINITY, -INFINITY}, msc1[2] = {-INFINITY, -INFINITY};
  uint32_t pa0[2][4], pa1[2][4];
  const int tok0 = 2 * wi;
  auto ld_v = [&](int j, uint32_t (&x)[4][4]) {
    const uint32_t vsrc = sb + OFF_V + (j % S) * KV_STAGE;
    const int key = 16 * wi + 8 * ((lane >> 3) & 1) + (lane & 7);
#pragma unroll
    for (int cp = 0; cp < 4; ++cp) ldsm_x4_t(x[cp], vsrc + swz(key, (2 * cp + (lane >> 4)) * 16));
  };
  auto st_v = [&](int j, int hv, const uint32_t (&x)[4][4]) {
    uint8_t* vt = smem + OFF_VT + (hv * 2 + (j & 1)) * VT_BUF;
#pragma unroll
    for (int cq = 0; cq < 2; ++cq)
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const uint32_t* r = x[2 * hv + cq];
        const int d0 = 16 * (2 * cq + q) + 2 * gid;
        *reinterpret_cast<uint32_t*>(vt + swz64(d0, wi, 4 * tig)) = prmt2(r[2 * q], r[2 * q + 1], 0x6420);
        *reinterpret_cast<uint32_t*>(vt + swz64(d0 + 1, wi, 4 * tig)) = prmt2(r[2 * q], r[2 * q + 1], 0x7531);
      }
  };
  mbar_wait(wsb, 0);                             // (svws) the producer's copies of block 0
  named_sync1();
  TS(4);
  if constexpr (!PVT) {                          // (mk_Lsvkpvt2) PVT: V^T(0) is the producer's
    uint32_t x[4][4];
    ld_v(0, x);
    st_v(0, 0, x);
    st_v(0, 1, x);
  }
  fence_async_smem();
  const int wst0 = seq + tok0 - p.window + 1;    // this thread's tokens' window starts: wst0, wst0 + 1 (>= 0 clamps below)
  int i = 0;
  do {
    const int st = i % S, q = i & 1;
    if constexpr (PVT) { if (i > 0) mbar_wait(wsb + 8 * st, (i / S) & 1); }   // (mk_Lsvkpvt2) block i's keys (block 0's: waited before the loop)
    else if (i + 1 < nb) mbar_wait(wsb + 8 * ((i + 1) % S), ((i + 1) / S) & 1);   // (svws) block i + 1's copies
    fence_async_smem();                    // block i's copies and this thread's V^T words of block i (last step's), for the wgmmas
    if constexpr (!PVT) named_sync1();     // (Lsvt14 NOSYNC) PVT: V^T is the producer's (its own barrier); K needs each thread's wait + fence
    uint32_t s0[16], s1[16];                // FP16 scores (see wgmma_qk16)
    {
      const uint64_t kd = desc_sw128(sb + OFF_K + st * KV_STAGE);
      wg_fence();
      wgmma_qk16(s0, qa[0][0], kd, 0);
      wgmma_qk16(s0, qa[0][1], kd + (32 >> 4), 1);
      wgmma_qk16(s1, qa[1][0], kd + (D >> 4), 0);
      wgmma_qk16(s1, qa[1][1], kd + ((D + 32) >> 4), 1);
      wg_commit();
    }
    uint32_t vx[4][4];
    if constexpr (!PVT) ld_v(i + 1, vx);
    wg_wait<0>();
    if constexpr (PVT) { if (i > 0) mbar_arrive(wsb + 8 * (2 * S + 2 + ((i - 1) & 1))); }   // (mk_Lsvkpvt2) P.V(i - 1) done: its V^T buffer free
    mbar_arrive(wsb + 8 * (S + (st)));   // (svws) block i's stage: its Q.K done, its V read last step ((mk_Lsvkpvt2) PVT: by the producer)
    reg_fence(o0); reg_fence(o1); reg_fence(pa0); reg_fence(pa1); reg_fence16(s0); reg_fence16(s1);
    // Masks: the newest block (causal over the new keys), the window's oldest keys per token, keys before position 0.
    const int kb = seq + L - BN * (brk + C * i + 1);
    if (i >= nbr || kb + BN > seq || kb < max(wst0 + 7 - tok0, 0)) {
      const int lo_0 = max(wst0, 0) - kb, lo_1 = max(wst0 + 1, 0) - kb;
      const int hi_0 = i >= nbr ? 0 : seq + tok0 + 1 - kb, hi_1 = i >= nbr ? 0 : seq + tok0 + 2 - kb;
      uint32_t mk[16];                     // (mk_svx MASK2) one mask for both heads
      mask_words16(mk, lo_0, lo_1, hi_0, hi_1, tig);
#pragma unroll
      for (int k = 0; k < 16; ++k) { s0[k] = hmin2u(s0[k], mk[k]); s1[k] = hmin2u(s1[k], mk[k]); }
    }
    const bool more = i + 1 < nb;
    softmax16x2bf(s0, s1, o0, o1, msc0, msc1, pa0, pa1, escale);
    if constexpr (PVT) mbar_wait(wsb + 8 * (2 * S + q), (i >> 1) & 1);   // (mk_Lsvkpvt2) V^T(i), built by the producer
    else { st_v(i + 1, 0, vx); st_v(i + 1, 1, vx); }  // (past the last block: a stale tile into a buffer nobody reads; one basic block)
    reg_fence(o0); reg_fence(o1); reg_fence(pa0); reg_fence(pa1);
    {
      const uint64_t vd0 = desc_sw64(sb + OFF_VT + (0 * 2 + q) * VT_BUF), vd1 = desc_sw64(sb + OFF_VT + (1 * 2 + q) * VT_BUF);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        wgmma_pv8(o0, pa0[kk], vd0 + ((kk * 32) >> 4));
        wgmma_pv8(o1, pa1[kk], vd1 + ((kk * 32) >> 4));
      }
      wg_commit();
    }
  } while (++i < nb);
  wg_wait<0>();
  reg_fence(o0); reg_fence(o1);
  TS(5);

  // The CTA's partial rows, normalized, in FP16 into its idle K ring ([128 rows][RROW]), then (m, l) per row; pushed in
  // 16-byte pieces to the rows' owners.
  named_sync1();                                 // every warp is past its last read of the ring
  uint8_t* stg = smem + OFF_K;
  auto stage = [&](int h, const float (&o)[36], const float (&msc)[2]) {
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const float lt = __shfl_sync(0xffffffff, o[32 + 2 * rh], lane & ~3);
      const float inv = lt > 0.f ? 1.f / lt : 0.f;
      const int R = h * 64 + 16 * wi + 8 * rh + gid;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj)
        *reinterpret_cast<uint32_t*>(stg + R * RROW + (8 * jj + tig * 2) * 2) = pack_h2(o[4 * jj + 2 * rh] * inv, o[4 * jj + 2 * rh + 1] * inv);   // (mk_Lsvkp16) FP16 dims
      if (tig == 0) *reinterpret_cast<float2*>(stg + R * RROW + 2 * D) = make_float2(lt > 0.f ? msc[rh] : -INFINITY, lt);   // (mk_Lsvkp16)
    }
  };
  stage(0, o0, msc0);
  stage(1, o1, msc1);
  TS(6);
  fence_async_smem();                            // the staged rows, visible to the bulk copies
  cluster_wait();                                // every CTA's receive barrier exists
  named_sync1();
  TS(7);
  const int po = 4 * lane + wi;                  // owner po's bulk copy by lane po / 4 of warp po % 4: at most three per warp
  if (po < C && po != rank) {                    // this CTA's rows of owner po, one bulk copy into its slot ((mk_Lself) not its own)
    const int o = po, n = min(RPC, NR - o * RPC);
    const uint32_t rdst = mapa(sb + OFF_RECV + rank * RPC * RROW, o), rbar = mapa(bar + ((C > 8) ? 0 : 8 * rank), o);   // (mk_svkb) the owner's one barrier
    asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 :: "r"(rdst), "r"(sb + OFF_K + o * RPC * RROW), "r"((uint32_t)(n * RROW)), "r"(rbar) : "memory");
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
  }
  TS(8);
  float sg[DPT];                                 // sigmoid of the owner's gate values, while the partials arrive
  {
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(graw);
#pragma unroll
    for (int k = 0; k < DPT / 2; ++k) {
      const float2 g = __bfloat1622float2(g2[k]);
      sg[2 * k] = 1.f / (1.f + __expf(-g.x)); sg[2 * k + 1] = 1.f / (1.f + __expf(-g.y));
    }
  }
  // Owner: wait for every source's rows, merge (all loads first), normalize, gate, store.
  {
    const uint8_t* rv = smem + OFF_RECV;
    if constexpr ((C > 8)) {
      asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra W;\n}\n"
                   :: "r"(bar) : "memory");      // (mk_svkb) every source's rows
    } else {
#pragma unroll 1
    for (int c = 0; c < C; ++c)
      asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra W;\n}\n"
                   :: "r"(bar + 8 * c) : "memory");
    }
    const int frc = fown ? fr : 0;
    float2 ml[C];
    uint4 ov[C][DPT / 8];                        // (mk_Lsvkp16) DPT FP16 dims a source
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const uint8_t* rp = c == rank ? stg + (own0 + frc) * RROW : rv + (c * RPC + frc) * RROW;   // (mk_Lself) its own from staging
      ml[c] = *reinterpret_cast<const float2*>(rp + 2 * D);   // (mk_Lsvkp16)
#pragma unroll
      for (int q = 0; q < DPT / 8; ++q) ov[c][q] = *reinterpret_cast<const uint4*>(rp + fdim * 2 + 16 * q);   // (mk_Lsvkp16)
    }
    float mmax = -INFINITY;
#pragma unroll
    for (int c = 0; c < C; ++c) mmax = fmaxf(mmax, ml[c].x);
    const float msafe = mmax == -INFINITY ? 0.f : mmax;
    float acc[DPT], l_run = 0.f;                 // (mk_Lsvkp16) the merge in FP32
#pragma unroll
    for (int k = 0; k < DPT; ++k) acc[k] = 0.f;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const float wg = ml[c].y * ex2(ml[c].x - msafe);
      l_run += wg;
#pragma unroll
      for (int q = 0; q < DPT / 8; ++q) {
        const __half2* hh = reinterpret_cast<const __half2*>(&ov[c][q]);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 v = __half22float2(hh[k]);
          acc[8 * q + 2 * k] += v.x * wg;
          acc[8 * q + 2 * k + 1] += v.y * wg;
        }
      }
    }
    TS(9);
    const float inv = l_run > 0.f ? v_scale / l_run : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < DPT; ++k) { acc[k] *= inv; ss += acc[k] * acc[k]; }
#pragma unroll
    for (int off = 1; off < TPR; off <<= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    const float rr = rsqrtf(ss / D + 1e-5f);
    uint32_t ow[DPT / 2];
#pragma unroll
    for (int k = 0; k < DPT / 2; ++k) {
      const __nv_bfloat162 o2 = __floats2bfloat162_rn(acc[2 * k] * rr * sg[2 * k], acc[2 * k + 1] * rr * sg[2 * k + 1]);
      ow[k] = *reinterpret_cast<const uint32_t*>(&o2);
    }
    if (fown) {
      __nv_bfloat16* dst = p.out + ((int64_t)b * L + ftok) * p.hq * D + fqh * D + fdim;
#pragma unroll
      for (int q = 0; q < DPT / 8; ++q)
        *reinterpret_cast<uint4*>(dst + 8 * q) = make_uint4(ow[4 * q], ow[4 * q + 1], ow[4 * q + 2], ow[4 * q + 3]);
    }
  }
  if (po < C && po != rank) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  TS(10);
  }                                              // (svws) roles
}

template <int C, int PG = 0>
void launch(const Params& p, int batch, cudaStream_t stream) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(svk_kernel<C, PG>, cudaFuncAttributeMaxDynamicSharedMemorySize, CC<C>::SMEM);
    if (C > 8) cudaFuncSetAttribute(svk_kernel<C, PG>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(batch * C), 1, 1);
  cfg.blockDim = dim3(2 * NT, 1, 1);
  cfg.dynamicSmemBytes = CC<C>::SMEM;
  cfg.stream = stream;
  cudaLaunchAttribute a[1];
  a[0].id = cudaLaunchAttributeClusterDimension;
  a[0].val.clusterDim.x = C; a[0].val.clusterDim.y = 1; a[0].val.clusterDim.z = 1;
  cfg.attrs = a; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, svk_kernel<C, PG>, p);
}

template <int C>
int max_clusters() {
  cudaFuncSetAttribute(svk_kernel<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, CC<C>::SMEM);
  if (C > 8) cudaFuncSetAttribute(svk_kernel<C>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(C * 64), 1, 1);
  cfg.blockDim = dim3(2 * NT, 1, 1);
  cfg.dynamicSmemBytes = CC<C>::SMEM;
  cudaLaunchAttribute a[1];
  a[0].id = cudaLaunchAttributeClusterDimension;
  a[0].val.clusterDim.x = C; a[0].val.clusterDim.y = 1; a[0].val.clusterDim.z = 1;
  cfg.attrs = a; cfg.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, (void*)svk_kernel<C>, &cfg) != cudaSuccess) { cudaGetLastError(); return 0; }
  return n;
}

}  // namespace

}  // namespace sw
// Co-resident clusters of each size this kernel can run (0: none or unknown).
template <typename NSP> static int dec_cap_one(void* f, int c, int nt, int smem) {   // (mk_decgate) -1: the query failed
  cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (c > 8) cudaFuncSetAttribute(f, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);   // (c0's 16: the query needs it too)
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)c, 1u, 64u);
  cfg.blockDim = dim3((unsigned)nt, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, f, &cfg) != cudaSuccess) { cudaGetLastError(); return -1; }
  return n;
}
struct DecTag {};
static int dec_cap_min(int a, int b) { return a < 0 || b < 0 ? -1 : (a < b ? a : b); }   // (a failed query: unknown)
#define DEC_CAP(NS) dec_cap_min(dec_cap_one<DecTag>((void*)NS::slide_kernel<0>, NS::C, NS::NT, NS::SMEM), \
                                dec_cap_one<DecTag>((void*)NS::slide_kernel<1>, NS::C, NS::NT, NS::SMEM))
std::vector<int64_t> slide_decode_clusters() {   // (mk_decgate) clusters of each decode kernel resident at once: c0, c1, c1s, c1v
  return {DEC_CAP(c0), DEC_CAP(c1), DEC_CAP(c1s), DEC_CAP(c1v), DEC_CAP(c0h), DEC_CAP(c1q), DEC_CAP(c1r)};   // (mk_c0h) c0h, (mk_c1q) c1q, c1r last
}
#undef DEC_CAP

std::vector<int64_t> slide_verify_wg_clusters() {
  return {sw::max_clusters<7>(), sw::max_clusters<8>(), sw::max_clusters<11>(), sw::max_clusters<4>(), sw::max_clusters<5>(),
          sw::max_clusters<6>()};
}

void slide_verify_wg(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
                     torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out,
                     int64_t window, double qk_scale, int64_t hq, int64_t csize, int64_t page_shift) {
  sw::Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = qkv.stride(0);
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = pt.data_ptr<int>();
  p.pt_stride = pt.stride(0);
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.window = (int)window; p.qk_scale = (float)qk_scale; p.hq = (int)hq;
  p.rowb = 128;
  p.page_shift = (int)page_shift;               // (mk_Lsvkpg)
  const int batch = (int)seq_lens.size(0);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (csize == 11) { if (page_shift) sw::launch<11, 1>(p, batch, stream); else sw::launch<11>(p, batch, stream); }
  else if (csize == 8) { if (page_shift) sw::launch<8, 1>(p, batch, stream); else sw::launch<8>(p, batch, stream); }
  else if (csize == 6) { if (page_shift) sw::launch<6, 1>(p, batch, stream); else sw::launch<6>(p, batch, stream); }
  else if (csize == 5) { if (page_shift) sw::launch<5, 1>(p, batch, stream); else sw::launch<5>(p, batch, stream); }
  else if (csize == 4) { if (page_shift) sw::launch<4, 1>(p, batch, stream); else sw::launch<4>(p, batch, stream); }
  else { if (page_shift) sw::launch<7, 1>(p, batch, stream); else sw::launch<7>(p, batch, stream); }
}
"""
_SLIDE_EXT = {}


def _slide_ext(theta):
    if theta not in _SLIDE_EXT:
        import hashlib
        import tempfile
        from torch.utils.cpp_extension import load_inline
        dev = "cpu" if torch.cuda.is_current_stream_capturing() else "cuda"
        inv = (1.0 / (theta ** (torch.arange(0, 64, 2, device=dev).float() / 64))).tolist()
        cuda = _SLIDE_CUDA.replace("__INVF__", ", ".join(float(x).hex() + "f" for x in inv))
        tag = hashlib.sha1((_SLIDE_CPP + cuda).encode()).hexdigest()[:12]
        kw = dict(name=f"okc_slide_{tag}", cpp_sources=_SLIDE_CPP, cuda_sources=cuda,
                  functions=["slide_decode", "slide_verify", "slide_verify_wg", "slide_verify_wg_clusters", "slide_decode_clusters", "slide_sv8s6_b4"], verbose=False,
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"])
        ext = None
        for extra in ({}, {"build_directory": None}):
            try:
                if "build_directory" in extra:
                    extra = {"build_directory": tempfile.mkdtemp(prefix="okc_slide_")}
                ext = load_inline(**kw, **extra)
                break
            except Exception as e:
                print(f"okc: CUDA sliding-window kernel build failed ({type(e).__name__}: {str(e)[:300]})", flush=True)
        _SLIDE_EXT[theta] = ext
    return _SLIDE_EXT[theta]


TUNE_SVK = dict(min_batch=4)
_SVK_CL = []


def _svk_csize(ext, batch):
    if not _SVK_CL:
        _SVK_CL.append(list(ext.slide_verify_wg_clusters()))
    m7, m8, m11, m4, m5, m6 = _SVK_CL[0]
    if 17 <= batch <= 32 and _num_sms(torch.cuda.current_device()) == 132:
        c, m = (6, m6) if batch == 17 else (5, m5) if batch <= 22 else (7, m7)
        if batch <= m:
            return c
    for c, m in ((11, m11), (8, m8), (7, m7)) + (((6, m6), (5, m5), (4, m4)) if batch > 32 else ()):
        if batch <= m:
            return c
    return 0



def _svk_head(ext, batch):
    for n in range(batch - 1, 3, -1):
        if _svk_csize(ext, n) and (batch - n <= 3 or _svk_csize(ext, batch - n)):
            return n
    return 0


_DEC_CL = []


def _dec_fit(ext, batch, mode):
    if not _DEC_CL:
        f = getattr(ext, "slide_decode_clusters", None)
        _DEC_CL.append(list(f()) if f is not None else None)
    caps = _DEC_CL[0]
    if caps is None:
        return mode
    cap = {0: caps[0], 1: caps[1], 2: caps[2], 5: caps[3], 6: caps[4] if len(caps) > 4 else -1,
           7: caps[5] if len(caps) > 5 else -1, 8: caps[6] if len(caps) > 6 else -1}
    need = {0: 2 * batch, 1: batch, 2: batch, 5: batch, 6: 2 * batch, 7: batch, 8: batch}
    if cap[mode] < 0 or need[mode] <= cap[mode]:
        return mode
    for m in (1, 2, 5, 7, 8):
        if 0 <= need[m] <= cap[m]:
            return m
    return mode


def _slide129_mode(ext, batch):
    if not _DEC_CL:
        f = getattr(ext, "slide_decode_clusters", None)
        _DEC_CL.append(list(f()) if f is not None else None)
    caps = _DEC_CL[0]
    cq, cr = (caps[5], caps[6]) if caps is not None and len(caps) > 6 else (0, 0)
    if cq <= 0 or cr <= 0:
        return 7
    return 8 if -(-batch // cr) == -(-batch // cq) and batch % cq > cq // 10 else 7


def _bv4s6_ok(pt, page):
    return (page == 1 and pt.shape[1] * page >= 1600 and pt.stride(1) == 1 and pt.stride(0) == pt.shape[1]
            and pt.shape[0] * pt.shape[1] * 4 <= 1310720)


def _slide(data, cfg, qkv2, page_table, out, qk_scale):
    batch, length = cfg["batch"], cfg["q_len"]
    ext = _SLIDE_EXT[cfg["rope_theta"]]
    if length == 8 and batch > 3 and not _svk_csize(ext, batch):
        if batch >= 49:
            m4, m5 = _SVK_CL[0][3], _SVK_CL[0][4]
            cw = 7 if batch <= 64 else 5 if m4 <= 0 or m5 <= 0 or -(-batch // m5) == -(-batch // m4) else 4
            ext.slide_verify_wg(qkv2, data["k_cache"], data["v_cache"], page_table, data["seq_lens"], data["cache_loc"],
                                data["k_scale"], data["v_scale"], out, cfg["window"], qk_scale, cfg["num_q_heads"], cw,
                                cfg["page_size"].bit_length() - 1)
            return out
        n = _svk_head(ext, batch)
        for lo, hi in ((0, n), (n, batch)):
            sd = dict(data)
            sd["seq_lens"], sd["cache_loc"] = data["seq_lens"][lo:hi], data["cache_loc"][lo * length:hi * length]
            _slide(sd, {**cfg, "batch": hi - lo}, qkv2[lo * length:hi * length], page_table[lo:hi], out[lo:hi], qk_scale)
        return out
    if length == 8 and batch > 3 and not (batch == 4 and _bv4s6_ok(page_table, cfg["page_size"]) and ext.slide_sv8s6_b4()):
        ext.slide_verify_wg(qkv2, data["k_cache"], data["v_cache"], page_table, data["seq_lens"], data["cache_loc"],
                            data["k_scale"], data["v_scale"], out, cfg["window"], qk_scale, cfg["num_q_heads"],
                            _svk_csize(ext, batch), cfg["page_size"].bit_length() - 1)
        return out
    args = (qkv2, data["k_cache"], data["v_cache"], page_table, data["seq_lens"], data["cache_loc"], data["k_scale"],
            data["v_scale"], out, cfg["page_size"], cfg["window"], qk_scale, cfg["num_q_heads"])
    if length == 1:
        c1v = 8 <= batch <= 17 if cfg["page_size"] == 1 else 16 <= batch <= 17
        mode = 0 if batch <= 7 else 6 if 8 <= batch <= (11 if cfg["page_size"] == 1 else 15) else 5 if c1v else 7 if 48 <= batch <= 62 else 8 if batch >= 63 else 2 if batch == 32 or 46 <= batch <= 54 else 1
        ext.slide_decode(*args, _dec_fit(ext, batch, mode) if batch <= 128 else _slide129_mode(ext, batch))
    else:
        ext.slide_verify(*args)
    return out


@triton.jit
def _expand_pt_kernel(pt_ptr, pt_stride, seq_ptr, out_ptr, out_stride, cap, extra, SHIFT: tl.constexpr,
                      WIN: tl.constexpr, BLOCK: tl.constexpr):
    tl.extra.cuda.gdc_launch_dependents()
    b = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if WIN > 0:
        seq = tl.load(seq_ptr + b)
        k = tl.maximum(seq - WIN + 1 - 16, 0) + i
        m = (k < seq + extra + 16) & (k < cap)
    else:
        k = i
        m = k < cap
    e = tl.load(pt_ptr + b * pt_stride + (k >> SHIFT), mask=m, other=0)
    tl.store(out_ptr + b * out_stride + k, (e << SHIFT) | (k & ((1 << SHIFT) - 1)), mask=m)


def _expand_page_table(page_table, page, seq_lens, window, length):
    batch, width = page_table.shape
    cap = width * page
    out = torch.empty((batch, (cap + 3) // 4 * 4), dtype=torch.int32, device=page_table.device)
    n = window + length + 32 if window else cap
    _expand_pt_kernel[(triton.cdiv(n, 1024), batch)](
        page_table, page_table.stride(0), seq_lens, out, out.stride(0), cap, length,
        SHIFT=page.bit_length() - 1, WIN=window if window else 0, BLOCK=1024, num_warps=4)
    return out[:, :cap]


def _dec129_sizes(B, window):
    q, r = divmod(B, 128)
    if not window:
        sizes = [128] * q + ([r] if r else [])
    else:
        h = (128 + r + 1) // 2
        sizes = [128] * (q - 1) + [h, 128 + r - h] if 0 < r and h <= 92 else [128] * q + ([r] if r else [])
    return sizes


def _dec129_chunks(data):
    cfg = data["config"]
    B = cfg["batch"]
    out = data["_out"] if "_out" in data else torch.empty((B, 1, cfg["num_q_heads"] * cfg["head_dim"]), dtype=torch.bfloat16,
                                                          device=data["qkv"].device)
    b0 = 0
    sizes = _dec129_sizes(B, cfg["window"])
    nz = 0
    while nz < len(sizes) and nz < 16 and sizes[nz] == 128:
        nz += 1
    if not cfg["window"] and nz >= 2:
        sizes = [128 * nz] + sizes[nz:]
    for nb in sizes:
        b1 = b0 + nb
        sub = dict(data)
        sub["config"] = dict(cfg, batch=nb)
        if nb > 128:
            sub["_z"] = nb // 128
        for k in ("qkv", "page_table", "seq_lens", "cache_seqlens", "cache_loc", "positions"):
            if isinstance(data.get(k), torch.Tensor):
                sub[k] = data[k][b0:b1]
        sub["_out"] = out[b0:b1]
        kernel_fn(sub)
        b0 = b1
    return out


def _dec129_slide(B, device):
    w = B / (2 * _num_sms(device))
    return 0 < w - int(w) < 0.8


def _verify_full_dp(data, cfg, qkv2, page_table, out, qk_scale):
    batch, length = cfg["batch"], cfg["q_len"]
    device = qkv2.device
    ctas = int(TUNE_VERIFY["waves"] * _num_sms(device))
    rows = 8 * length
    ext = _VERIFY_EXT[0]
    n = -(-batch // 8)
    if n >= 2 and hasattr(ext, "verify_full_dpz"):
        ng = -(-batch // 256)
        meta = torch.empty((2,), dtype=torch.int32, device=device)
        for g in range(ng):
            lo, hi = batch * g // ng, batch * (g + 1) // ng
            slots = ctas + 64 * (-(-(hi - lo) // 8))
            o_part = torch.empty((slots * 2 * rows, cfg["head_dim"]), dtype=torch.float16, device=device)
            lse_part = torch.empty((slots * 2 * rows,), dtype=torch.float32, device=device)
            sl, q2 = data["seq_lens"][lo:hi], qkv2[lo * length:hi * length]
            ext.verify_full_dpz(q2, data["k_cache"], data["v_cache"], page_table[lo:hi], sl,
                                data["cache_loc"][lo * length:hi * length], data["k_scale"], data["v_scale"], o_part,
                                lse_part, cfg["page_size"], ctas, qk_scale, cfg["num_q_heads"], meta)
            ext.verify_merge_dpz(o_part, lse_part, sl, ctas, q2, data["v_scale"], out[lo:hi], cfg["num_q_heads"], RMS_EPS)
        return out
    for c in range(n):
        lo, hi = batch * c // n, batch * (c + 1) // n
        bv = 8 * (hi - lo)
        slots = ctas + bv
        o_part = torch.empty((slots * 2 * rows, cfg["head_dim"]), dtype=torch.float16, device=device)
        lse_part = torch.empty((slots * 2 * rows,), dtype=torch.float32, device=device)
        meta = torch.empty((2 * bv,), dtype=torch.int32, device=device)
        sl, q2 = data["seq_lens"][lo:hi], qkv2[lo * length:hi * length]
        ext.verify_full_dp(q2, data["k_cache"], data["v_cache"], page_table[lo:hi], sl, data["cache_loc"][lo * length:hi * length],
                           data["k_scale"], data["v_scale"], o_part, lse_part, cfg["page_size"], ctas, qk_scale,
                           cfg["num_q_heads"], meta)
        ext.verify_merge_dp(o_part, lse_part, sl, ctas, q2, data["v_scale"], out[lo:hi], cfg["num_q_heads"], RMS_EPS)
    return out


def _dp_dec_ok(data):
    cfg = data["config"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    return (cfg["q_len"] == 1 and not cfg["window"] and hkv == 16 and hq == 8 * hkv and d == 64 and page & (page - 1) == 0
            and data["k_cache"].dtype == torch.float8_e4m3fn and data["qkv"].dtype == torch.bfloat16
            and data["seq_lens"].dtype == torch.int32 and data["cache_loc"].dtype == torch.int64
            and data["page_table"].dtype == torch.int32 and _decode_ext() is not None
            and hasattr(_DECODE_EXT[0], "decode_full_dp"))


def _decode_dp(data):
    cfg = data["config"]
    B, hq, hkv, d, page = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    nkp = hkv // 2
    per = 128 // nkp
    qkv2 = data["qkv"].reshape(B, -1)
    if qkv2.stride(1) != 1 or qkv2.stride(0) % 8:
        qkv2 = qkv2.contiguous()
    pt = data["page_table"]
    if pt.stride(1) != 1:
        pt = pt.contiguous()
    device = qkv2.device
    out = data["_out"] if "_out" in data else torch.empty((B, 1, hq * d), dtype=torch.bfloat16, device=device)
    max_keys = pt.shape[1] * page
    qk_scale = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    t = TUNE_DECODE
    ext = _DECODE_EXT[0]
    cnt = _dcnt(device)
    sizes, q = [], B // per
    while q > 0:
        n = min(q, 16)
        sizes.append((n * per, n))
        q -= n
    if B % per:
        sizes.append((B % per, 0))
    b0 = 0
    for nb, nz in sizes:
        b1 = b0 + nb
        vb = 128 if nz else nb * nkp
        num_splits, split = plan(vb, max_keys, device, t["waves_batched"], t["unit_batched"], t["min_split"])
        cap = max(1, int(t["waves_batched"] * _num_sms(device)) // vb)
        if num_splits > cap:
            split = triton.cdiv(triton.cdiv(max_keys, cap), t["unit_batched"]) * t["unit_batched"]
            num_splits = triton.cdiv(max_keys, split)
        nsu, dslots = num_splits, (2 * vb * num_splits if vb > 64 else 0)
        nalloc = max(num_splits, dslots // vb)
        rows = 2 * (hq // hkv)
        zc = max(nz, 1)
        o_part = torch.empty((zc * vb * nalloc * rows, d), dtype=torch.float32, device=device)
        lse_part = torch.empty((zc * vb * nalloc * rows,), dtype=torch.float32, device=device)
        sub = (qkv2[b0:b1], pt[b0:b1], data["seq_lens"][b0:b1], data["cache_loc"][b0:b1])
        if nz >= 2:
            zrows = vb * nalloc * rows
            ext.decode_fullz_dp(sub[0], data["k_cache"], data["v_cache"], sub[1], sub[2], sub[3], data["k_scale"],
                                data["v_scale"], o_part, lse_part, page, split, num_splits, qk_scale, hq, nsu, dslots, nz, zrows, cnt)
            ext.decode_mergez_dp(o_part, lse_part, sub[2], split, num_splits, sub[0], data["v_scale"], out[b0:b1], hq,
                                 RMS_EPS, nsu, dslots, nz, zrows, cnt)
        else:
            vbr = nb * nkp
            ext.decode_full_dp(sub[0], data["k_cache"], data["v_cache"], sub[1], sub[2], sub[3], data["k_scale"],
                               data["v_scale"], o_part, lse_part, page, split, num_splits, qk_scale, hq, nsu, dslots, vbr, cnt)
            ext.decode_merge_dp(o_part, lse_part, sub[2], split, num_splits, sub[0], data["v_scale"], out[b0:b1], hq, RMS_EPS,
                                nsu, dslots, vbr, cnt)
        b0 = b1
    return out


_QL8_IDX = {}


@triton.jit
def _pad8_kernel(qkv, qkv8, cl, cl8, W, L, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // 8
    t = pid % 8
    src = b * L + tl.minimum(t, L - 1)
    offs = tl.arange(0, BLOCK)
    for w0 in range(0, W, BLOCK):
        m = w0 + offs < W
        tl.store(qkv8 + pid * W + w0 + offs, tl.load(qkv + src * W + w0 + offs, mask=m), mask=m)
    tl.store(cl8 + pid, tl.load(cl + src))


def _ql8_ok(data):
    cfg = data["config"]
    batch, L, hq, hkv, d, page = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    dp = hkv == 16 and hq == 128 and (page == 1 or 4 <= page <= 64)
    if not (2 <= L <= 7) or cfg["window"] or not ((hkv == 2 and hq == 16) or dp) or d != 64 or page & (page - 1):
        return False
    max_keys = data["page_table"].shape[1] * page
    lr7 = (page == 1 or 4 <= page <= 64) and (batch <= 256 if dp else 5 <= batch <= 2048)
    if dp:
        floor = ((9000 if L == 2 else 4500) if batch == 1 else (6000 if L == 2 else 3000)) if lr7 else 20000
    else:
        floor = (60000 if L == 2 else 24000) if lr7 else 80000
    return ((dp or batch >= 2) and batch * max_keys >= floor
            and data["qkv"].dtype == torch.bfloat16 and data["k_cache"].dtype == torch.float8_e4m3fn
            and data["seq_lens"].dtype == torch.int32 and data["cache_loc"].dtype == torch.int64
            and data["page_table"].dtype == torch.int32 and _verify_ext() is not None)


def _verify_lr(data):
    cfg = data["config"]
    B, L, hq, hkv, d, page = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    ext = _VERIFY_EXT[0]
    pt = data["page_table"]
    if hkv != 2 or hq != 16 or not (2 <= B <= 4) or pt.stride(1) != 1 or not hasattr(ext, "verify_full_lr"):
        return None
    max_keys = pt.shape[1] * page
    if not ((B == 2 or (B == 3 and max_keys <= 130000) or (B == 4 and max_keys <= 95000))
            and (page == 1 or 4 <= page <= 64)):
        return None
    if (page == 1 and (pt.stride(0) % 4 or pt.data_ptr() % 16) and B * max_keys >= 60000
            and (B * max_keys <= 200000 or 0)):
        w = pt.shape[1]
        pt4 = torch.empty((B, (w + 3) // 4 * 4), dtype=pt.dtype, device=pt.device)
        pt4[:, :w].copy_(pt)
        pt = pt4[:, :w]
    if page == 1 and pt.stride(0) % 4 and B * max_keys > 200000:
        return None
    device = data["qkv"].device
    ctas = int(TUNE_VERIFY["waves_b1"] * _num_sms(device))
    if not ((B == 2 and ctas <= 132) or (B in (3, 4) and ctas + 15 * B <= 192)):
        return None
    qkv2 = data["qkv"].reshape(B * L, -1)
    if qkv2.stride(1) != 1 or qkv2.stride(0) % 8:
        qkv2 = qkv2.contiguous()
    group = hq // hkv
    rows = group * 8
    slots = ctas + B
    o_part = torch.empty((slots * hkv * rows, d), dtype=torch.float16, device=device)
    lse_part = torch.empty((slots * hkv * rows,), dtype=torch.float32, device=device)
    meta = torch.empty((2 * B,), dtype=torch.int32, device=device)
    out = data["_out"] if "_out" in data else torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
    qk_scale = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    ext.verify_full_lr(qkv2, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"], data["k_scale"],
                       data["v_scale"], o_part, lse_part, page, ctas, qk_scale, hq, meta, L)
    if not ext.merge_b1_lr(o_part, lse_part, ctas, hkv * rows, data["seq_lens"], qkv2, data["v_scale"], out, hq, RMS_EPS, L):
        raise RuntimeError("merge_b1_lr: a shape _verify_lr's rule let through")
    return out


def _verify_pad8(data):
    cfg = data["config"]
    B, L, page = cfg["batch"], cfg["q_len"], cfg["page_size"]
    dev = data["qkv"].device
    qkv = data["qkv"].reshape(B * L, -1)
    if qkv.stride(1) != 1 or qkv.stride(0) != qkv.shape[1]:
        qkv = qkv.contiguous()
    cl = data["cache_loc"].contiguous()
    W = qkv.shape[1]
    qkv8 = torch.empty((B, 8, W), dtype=qkv.dtype, device=dev)
    cl8 = torch.empty((B * 8,), dtype=cl.dtype, device=dev)
    _pad8_kernel[(B * 8,)](qkv, qkv8, cl, cl8, W, L, BLOCK=1024, num_warps=4)
    d8 = {k: v for k, v in data.items() if k != "_out"}
    d8["config"] = {**cfg, "q_len": 8}
    d8["qkv"], d8["cache_loc"] = qkv8, cl8
    out8 = kernel_fn(d8)
    out = data["_out"] if "_out" in data else torch.empty((B, L, out8.shape[-1]), dtype=out8.dtype, device=dev)
    out.copy_(out8.reshape(B, 8, -1)[:, :L])
    return out



@triton.jit
def _q8prep_kernel(qkv_ptr, loc_ptr, qkvc_ptr, locc_ptr, L, W, B, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    c = pid // B
    b = pid % B
    c0 = tl.minimum(8 * c, L - 8)
    src = (b * L + c0).to(tl.int64) * W
    dst = pid.to(tl.int64) * 8 * W
    for off in range(0, 8 * W, BLOCK):
        i = off + tl.arange(0, BLOCK)
        m = i < 8 * W
        tl.store(qkvc_ptr + dst + i, tl.load(qkv_ptr + src + i, mask=m), mask=m)
    j = tl.arange(0, 8)
    tl.store(locc_ptr + pid * 8 + j, tl.load(loc_ptr + b * L + c0 + j))


@triton.jit
def _q8prep2_kernel(qkv_ptr, loc_ptr, qkvc_ptr, locc_ptr, L, W, B, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    j = pid % 8
    blk = pid // 8
    c = blk // B
    b = blk % B
    c0 = tl.minimum(8 * c, L - 8)
    src = (b * L + c0 + j).to(tl.int64) * W
    dst = pid.to(tl.int64) * W
    for off in range(0, W, BLOCK):
        i = off + tl.arange(0, BLOCK)
        m = i < W
        tl.store(qkvc_ptr + dst + i, tl.load(qkv_ptr + src + i, mask=m), mask=m)
    tl.store(locc_ptr + pid, tl.load(loc_ptr + b * L + c0 + j))


@triton.jit
def _q8gather_kernel(outc_ptr, out_ptr, L, B, N, R: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // L
    t = pid % L
    c = tl.minimum(t // 8, N - 1)
    c0 = tl.minimum(8 * c, L - 8)
    src = ((c * B + b) * 8 + t - c0).to(tl.int64) * R
    dst = pid.to(tl.int64) * R
    for off in range(0, R, BLOCK):
        i = off + tl.arange(0, BLOCK)
        tl.store(out_ptr + dst + i, tl.load(outc_ptr + src + i))


def _q8chunks(data):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, d = cfg["num_q_heads"], cfg["head_dim"]
    R = hq * d
    qkv = data["qkv"].reshape(B, L, -1)
    if not qkv.is_contiguous():
        qkv = qkv.contiguous()
    W = qkv.shape[2]
    dev = qkv.device
    out = data["_out"] if "_out" in data else torch.empty((B, L, R), dtype=torch.bfloat16, device=dev)
    loc = data["cache_loc"].reshape(B, L)
    n = -(-L // 8)
    if B > 1:
        qkvc = torch.empty((n, B, 8, W), dtype=qkv.dtype, device=dev)
        locc = torch.empty((n, B * 8), dtype=loc.dtype, device=dev)
        _q8prep2_kernel[(n * B * 8,)](qkv, loc.contiguous(), qkvc, locc, L, W, B, BLOCK=2048, num_warps=4)
        outc = torch.empty((n, B, 8, R), dtype=torch.bfloat16, device=dev)
    for c in range(n):
        c0 = min(8 * c, L - 8)
        sub = dict(data)
        sub["config"] = dict(cfg, q_len=8)
        sub["seq_lens"] = data["seq_lens"] + c0
        if B > 1:
            sub["qkv"], sub["cache_loc"], sub["_out"] = qkvc[c], locc[c], outc[c]
        else:
            sub["qkv"], sub["cache_loc"], sub["_out"] = qkv[:, c0:c0 + 8], loc[:, c0:c0 + 8].reshape(-1), out[:, c0:c0 + 8]
        kernel_fn(sub)
    if B > 1:
        _q8gather_kernel[(B * L,)](outc, out, L, B, n, R=R, BLOCK=min(R, 2048), num_warps=4)
    return out

def _q27_rep(s, old, new, n=1):
    if s.count(old) != n:
        raise RuntimeError(f"(q27) anchor found {s.count(old)} times, not {n}: {old[:90]!r}")
    return s.replace(old, new)


def _q27_ns(src, name, new):
    a = src.index(f"namespace {name} {{")
    end = f"}}  // namespace {name}\n"
    e = src.index(end, a) + len(end)
    t = src[a:e]
    if f"{name}::" in t:
        raise RuntimeError(f"(q27) namespace {name} names itself")
    return f"namespace {new} {{" + t[len(f"namespace {name} {{"):-len(end)] + f"}}  // namespace {new}\n"


def _q27_sv(t, six):
    R = _q27_rep
    t = R(t, "  float qk_scale;\n};", "  float qk_scale;\n  int nreal;                                     // (q27) the block's real tokens (2-7)\n};")
    t = R(t, "  const int rank = blockIdx.x, h = blockIdx.y / NHALF, half = blockIdx.y % NHALF, b = blockIdx.z;\n",
          "  static_assert(HKV == 2, \"(q27) head 1's clusters follow head 0's\");\n"
          "  const int nhl = (p.nreal + 2 * RGS - 1) / (2 * RGS);         // (q27) the launched clusters a KV head: those with a real token\n"
          "  const int hq1 = (int)blockIdx.y >= nhl ? 1 : 0;              // (q27) no division by the run-time nhl\n"
          "  const int rank = blockIdx.x, h = hq1, half = (int)blockIdx.y - hq1 * nhl, b = blockIdx.z;\n")
    t = R(t, '"l"(p.qkv + ((int64_t)blockIdx.z * L + half * 2 * RGS + tid) * p.qkv_stride + blockIdx.y / NHALF * G * D),',
          '"l"(p.qkv + ((int64_t)b * p.nreal + min(half * 2 * RGS + tid, p.nreal - 1)) * p.qkv_stride + h * G * D),   // (q27)')
    t = R(t, "  const __nv_bfloat16* qbase = p.qkv + (int64_t)b * L * p.qkv_stride;\n",
          "  const __nv_bfloat16* qbase = p.qkv + (int64_t)b * p.nreal * p.qkv_stride;   // (q27) the request's real rows\n")
    t = R(t, "  const __nv_bfloat16* rk = qbase + (int64_t)rank * p.qkv_stride + (p.hq + h) * D + 2 * lane;\n",
          "  const __nv_bfloat16* rk = qbase + (int64_t)min(rank, p.nreal - 1) * p.qkv_stride + (p.hq + h) * D + 2 * lane;   // (q27)\n")
    if six:
        t = R(t, "rk + C * p.qkv_stride", "rk + (int64_t)(min(rank + C, p.nreal - 1) - min(rank, p.nreal - 1)) * p.qkv_stride", 2)
    t = R(t, "      constexpr uint32_t NSH = C * HKV * NHALF;", "      const uint32_t NSH = C * HKV * nhl;   // (q27) the launched CTAs")
    t = R(t, "graw = *reinterpret_cast<const uint32_t*>(qbase + (int64_t)ft * p.qkv_stride",
          "graw = *reinterpret_cast<const uint32_t*>(qbase + (int64_t)min(ft, p.nreal - 1) * p.qkv_stride")
    t = R(t, "if (half == 0) {", "if (half == 0 && tk < p.nreal) {   // (q27) the real tokens' entries only")
    t = R(t, "const int64_t crw = p.cache_loc[b * L + tk];", "const int64_t crw = p.cache_loc[b * p.nreal + tk];")
    t = R(t, "    *reinterpret_cast<__nv_bfloat162*>(p.out + ((int64_t)b * L + ft) * p.hq * D + fqh * D + fd) = o2;\n",
          "    if (ft < p.nreal)                                          // (q27) the real rows, at b nreal + t\n"
          "      *reinterpret_cast<__nv_bfloat162*>(p.out + ((int64_t)b * p.nreal + ft) * p.hq * D + fqh * D + fd) = o2;\n")
    if "b * L" in t:
        raise RuntimeError("(q27) sv8: a row by b * L left")
    return t


_Q27_S8_CPP = r"""#include <torch/extension.h>
void slide_verify_lr(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out, int64_t page,
int64_t window, double qk_scale, int64_t hq, int64_t nreal, int64_t mode);
std::vector<int64_t> slide_lr8_caps(int64_t nreal);
"""


_Q27_S8_ENT = r"""
// (q27) Sliding verify blocks of nreal = 2-7 tokens on sv8q / sv8s6q (batches 1-4): ceil(nreal / 2) clusters a KV head.
// mode 0: sv8q; 1: sv8s6q, one CTA an SM (batch 2's form); 2: sv8s6q at SMEM_USED, two CTAs an SM (batch 4's form).
static void q27_attr6(bool carve) {
  static bool done[2] = {false, false};
  if (done[carve]) return;
  void* fs[4] = {(void*)sv8s6q::verify_kernel<0>, (void*)sv8s6q::verify_kernel<1>, (void*)sv8s6q::verify_kernel<0, 1>, (void*)sv8s6q::verify_kernel<1, 1>};
  for (void* f : fs) {
    cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, sv8s6q::SMEM);
    if (carve) cudaFuncSetAttribute(f, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared);
  }
  done[carve] = true;
}
static void q27_attr8() {
  static bool done = false;
  if (done) return;
  void* fs[4] = {(void*)sv8q::verify_kernel<0>, (void*)sv8q::verify_kernel<1>, (void*)sv8q::verify_kernel<0, 1>, (void*)sv8q::verify_kernel<1, 1>};
  for (void* f : fs) cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, sv8q::SMEM);
  done = true;
}
// Clusters resident at once at nreal's grid (C x 2 ceil(nreal / 2) x 1): sv8q, sv8s6q at SMEM, sv8s6q at SMEM_USED (carved).
std::vector<int64_t> slide_lr8_caps(int64_t nreal) {
  const int nh = ((int)nreal + 1) / 2;
  q27_attr8(); q27_attr6(false);
  int r[3] = {1 << 30, 1 << 30, 1 << 30};
  for (int k = 0; k < 3; ++k) {
    if (k == 2) q27_attr6(true);
    for (int pg = 0; pg < 2; ++pg) {
      void* f = k == 0 ? (pg ? (void*)sv8q::verify_kernel<1> : (void*)sv8q::verify_kernel<0>)
                       : (pg ? (void*)sv8s6q::verify_kernel<1> : (void*)sv8s6q::verify_kernel<0>);
      cudaLaunchConfig_t cfg = {};
      cfg.gridDim = dim3((unsigned)(k ? sv8s6q::C : sv8q::C), (unsigned)(2 * nh), 1u);
      cfg.blockDim = dim3((unsigned)(k ? sv8s6q::NT : sv8q::NT), 1, 1);
      cfg.dynamicSmemBytes = k == 0 ? sv8q::SMEM : k == 1 ? sv8s6q::SMEM : sv8s6q::SMEM_USED;
      int n = 0;
      if (cudaOccupancyMaxActiveClusters(&n, f, &cfg) != cudaSuccess) { cudaGetLastError(); n = 0; }
      r[k] = n < r[k] ? n : r[k];
    }
  }
  return {r[0], r[1], r[2]};
}
void slide_verify_lr(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
                     torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out, int64_t page,
                     int64_t window, double qk_scale, int64_t hq, int64_t nreal, int64_t mode) {
  TORCH_CHECK(nreal >= 2 && nreal <= 7, "slide_verify_lr: blocks of 2-7 tokens");
  sv8q::Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = qkv.stride(0);
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = pt.data_ptr<int>();
  p.pt_stride = pt.stride(0);
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.page_shift = 31 - __builtin_clz((unsigned)page);
  p.window = (int)window; p.hq = (int)hq; p.qk_scale = (float)qk_scale;
  p.nreal = (int)nreal;
  const int nb = (int)seq_lens.size(0), nh = ((int)nreal + 1) / 2;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const bool whole = pt.stride(1) == 1 && pt.stride(0) == pt.size(1);   // (mk_ptpf2) whole small rows: prefetch them
  if (mode == 0) {
    q27_attr8();
    static const float* invf = nullptr;
    if (!invf) { void* a = nullptr; cudaGetSymbolAddress(&a, sv8q::c_inv_freq); invf = reinterpret_cast<const float*>(a); }
    p.inv_freq = invf;
    dim3 grid((unsigned)sv8q::C, (unsigned)(sv8q::HKV * nh), (unsigned)nb);
    if (whole && (int64_t)nb * pt.size(1) * 4 <= 1310720) {
      if (p.page_shift == 0) sv8q::verify_kernel<1, 1><<<grid, sv8q::NT, sv8q::SMEM, st>>>(p);
      else sv8q::verify_kernel<0, 1><<<grid, sv8q::NT, sv8q::SMEM, st>>>(p);
    } else if (p.page_shift == 0) sv8q::verify_kernel<1><<<grid, sv8q::NT, sv8q::SMEM, st>>>(p);
    else sv8q::verify_kernel<0><<<grid, sv8q::NT, sv8q::SMEM, st>>>(p);
    return;
  }
  static_assert(sizeof(sv8s6q::Params) == sizeof(sv8q::Params), "same parameter layout");
  sv8s6q::Params p6;
  memcpy(&p6, &p, sizeof(p6));
  {
    static const float* invf6 = nullptr;
    if (!invf6) { void* a = nullptr; cudaGetSymbolAddress(&a, sv8s6q::c_inv_freq); invf6 = reinterpret_cast<const float*>(a); }
    p6.inv_freq = invf6;
  }
  q27_attr6(mode == 2);
  const int sm = mode == 2 ? sv8s6q::SMEM_USED : sv8s6q::SMEM;
  dim3 grid6((unsigned)sv8s6q::C, (unsigned)(sv8s6q::HKV * nh), (unsigned)nb);
  if (whole && (int64_t)nb * pt.size(1) * 4 <= (mode == 2 ? 2097152ll : 1310720ll)) {
    if (p6.page_shift == 0) sv8s6q::verify_kernel<1, 1><<<grid6, sv8s6q::NT, sm, st>>>(p6);
    else sv8s6q::verify_kernel<0, 1><<<grid6, sv8s6q::NT, sm, st>>>(p6);
  } else if (p6.page_shift == 0) sv8s6q::verify_kernel<1><<<grid6, sv8s6q::NT, sm, st>>>(p6);
  else sv8s6q::verify_kernel<0><<<grid6, sv8s6q::NT, sm, st>>>(p6);
}
"""


def _q27_src_s8():
    s = _SLIDE_CUDA
    top = s[:s.index("namespace {\n")]
    return (top + _q27_sv(_q27_ns(s, "sv8", "sv8q"), False) + "\n" + _q27_sv(_q27_ns(s, "sv8s6", "sv8s6q"), True)
            + _Q27_S8_ENT)


_Q27_EXT = {}


def _q27_ext(kind, theta):
    key = (kind, theta)
    if key not in _Q27_EXT:
        ext = None
        try:
            import hashlib
            import tempfile
            from torch.utils.cpp_extension import load_inline
            dev = "cpu" if torch.cuda.is_current_stream_capturing() else "cuda"
            inv = (1.0 / (theta ** (torch.arange(0, 64, 2, device=dev).float() / 64))).tolist()
            cuda = _q27_src_s8().replace("__INVF__", ", ".join(float(x).hex() + "f" for x in inv))
            fns = ["slide_verify_lr", "slide_lr8_caps"] if kind == "s8" else ["slide_verify_wg_lr", "slide_verify_wg_lr_clusters"]
            tag = hashlib.sha1((_Q27_S8_CPP + cuda).encode()).hexdigest()[:12]
            kw = dict(name=f"okc_q27{kind}_{tag}", cpp_sources=_Q27_S8_CPP, cuda_sources=cuda, functions=fns, verbose=False,
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"])
            for extra in ({}, {"build_directory": None}):
                try:
                    if "build_directory" in extra:
                        extra = {"build_directory": tempfile.mkdtemp(prefix="okc_q27_")}
                    ext = load_inline(**kw, **extra)
                    break
                except Exception as e:
                    print(f"okc: (q27) CUDA {kind} build failed ({type(e).__name__}: {str(e)[:300]})", flush=True)
        except Exception as e:
            print(f"okc: (q27) {kind} source not derived ({type(e).__name__}: {str(e)[:300]})", flush=True)
        _Q27_EXT[key] = ext
    return _Q27_EXT[key]


_Q27_CAPS = {}


def _q27_slide48(data):
    cfg = data["config"]
    B, L, hq, hkv, d, page, window = (cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"],
                                      cfg["page_size"], cfg["window"])
    theta = cfg["rope_theta"]
    qkv, pt = data["qkv"], data["page_table"]
    if not (window and theta and window - 1 <= 2048 and hkv == 2 and hq == 16 and d == 64 and page & (page - 1) == 0
            and 1 <= B <= 4 and qkv.dtype == torch.bfloat16 and data["k_cache"].dtype == torch.float8_e4m3fn
            and data["seq_lens"].dtype == torch.int32 and data["cache_loc"].dtype == torch.int64
            and pt.dtype == torch.int32 and data["k_scale"].dtype == torch.float32 and data["v_scale"].dtype == torch.float32
            and data["k_cache"].is_contiguous() and data["v_cache"].is_contiguous()):
        return None
    qkv2 = qkv.reshape(B * L, -1)
    if qkv2.stride(1) != 1 or qkv2.stride(0) % 8:
        return None
    if pt.stride(1) != 1:
        pt = pt.contiguous()
    four = B == 4 and (_bv4s6_ok(pt, page) or (page == 1 and pt.shape[1] >= 1600 and pt.stride(0) == pt.shape[1]
                                                and pt.shape[0] * pt.shape[1] * 4 <= 2097152))
    if not (B <= 3 or four):
        return None
    ext = _q27_ext("s8", theta)
    if ext is None:
        return None
    if ("s8", L) not in _Q27_CAPS:
        _Q27_CAPS[("s8", L)] = list(ext.slide_lr8_caps(L))
    c8, c6, c6c = _Q27_CAPS[("s8", L)]
    nc = B * 2 * ((L + 1) // 2)
    mode = 2 if four and c6c >= nc else 1 if B == 2 and c6 >= nc else 0 if B <= 3 else -1
    if mode < 0:
        return None
    qk_scale = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    out = data["_out"] if "_out" in data else torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=qkv.device)
    ext.slide_verify_lr(qkv2, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"], data["k_scale"],
                        data["v_scale"], out, page, window, qk_scale, hq, L, mode)
    return out


def _q916_head_full(data):
    cfg = data["config"]
    B = cfg["batch"]
    if cfg["num_kv_heads"] != 2 or cfg["num_q_heads"] != 16:
        return False
    T = B * data["page_table"].shape[1] * cfg["page_size"]
    return (T <= 45000 if B == 1 else T <= 140000 if B == 2 else T <= 190000 if B <= 7 else B <= 32 and T <= 44000)


def _Ldp_sw(t):
    R = _q27_rep
    t = R(t, "const int rank = blockIdx.x % C, b = blockIdx.x / C;",
          "const int rank = blockIdx.x % C, b = blockIdx.x / C, rb = b >> 3, pr = b & 7;   // (mk_Ldpsvk) request rb's KV-head pair pr")
    t = R(t, "p.seq_lens[b]", "p.seq_lens[rb]", 2)
    t = R(t, "p.pt + (int64_t)b * p.pt_stride", "p.pt + (int64_t)rb * p.pt_stride")
    t = R(t, "const uint8_t* kb0 = p.kc + pc * 16;", "const uint8_t* kb0 = p.kc + pr * 128 + pc * 16;   // (mk_Ldpsvk) the pair's slice")
    t = R(t, "const uint8_t* vb0 = p.vc + pc * 16;", "const uint8_t* vb0 = p.vc + pr * 128 + pc * 16;")
    t = R(t, 'asm("mad.wide.u32 %0, %1, 128, %2;"', 'asm("mad.wide.u32 %0, %1, 1024, %2;"')
    t = R(t, '"l"(p.qkv + (int64_t)(b * L + t) * p.qkv_stride)', '"l"(p.qkv + (int64_t)(rb * L + t) * p.qkv_stride + pr * 16 * D)')
    t = R(t, "p.qkv + (int64_t)(b * L + ftok) * p.qkv_stride + (p.hq + 2 * HKV) * D + fqh * D + fdim",
          "p.qkv + (int64_t)(rb * L + ftok) * p.qkv_stride + (p.hq + 32) * D + (pr * 16 + fqh) * D + fdim")
    t = R(t, "p.qkv + (int64_t)(b * L + ntok) * p.qkv_stride + (p.hq + nhh) * D + ne8 * 8",
          "p.qkv + (int64_t)(rb * L + ntok) * p.qkv_stride + (p.hq + 2 * pr + nhh) * D + ne8 * 8")
    t = R(t, "nvv = *reinterpret_cast<const uint4*>(krow + HKV * D);", "nvv = *reinterpret_cast<const uint4*>(krow + 16 * D);")
    t = R(t, "ncrow = p.cache_loc[b * L + ntok];", "ncrow = p.cache_loc[rb * L + ntok];")
    t = R(t, "ncrow * ROWB + byte", "ncrow * 1024 + pr * 128 + byte", 2)
    t = R(t, "p.out + ((int64_t)b * L + ftok) * p.hq * D + fqh * D + fdim",
          "p.out + ((int64_t)rb * L + ftok) * p.hq * D + (pr * 16 + fqh) * D + fdim")
    if ("b * L" in t.replace("rb * L", "") or "seq_lens[b]" in t or "ROWB + " in t or ", 128, %2" in t
            or "b * p.pt_stride" in t.replace("rb * p.pt_stride", "")):
        raise RuntimeError("(mk_Ldpsvk) svk: a real-request or row-stride site left")
    return t


_LDP_CPP = r"""#include <torch/extension.h>
std::vector<int64_t> slide_verify_wg_dp_clusters();
void slide_verify_wg_dp(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out,
int64_t window, double qk_scale, int64_t hq, int64_t csize, int64_t page_shift);
"""

_LDP_ENT = r"""
// (mk_Ldpsvk) heads=dp sliding verify blocks of 8 tokens on swd::svk_kernel: virtual request 8 b + p = request b's KV-head pair p.
std::vector<int64_t> slide_verify_wg_dp_clusters() {   // swd's clusters of each size resident at once (sw's order)
  return {swd::max_clusters<7>(), swd::max_clusters<8>(), swd::max_clusters<11>(), swd::max_clusters<4>(), swd::max_clusters<5>(),
          swd::max_clusters<6>()};
}

void slide_verify_wg_dp(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
                        torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out,
                        int64_t window, double qk_scale, int64_t hq, int64_t csize, int64_t page_shift) {
  TORCH_CHECK(hq == 128 && kc.size(-1) * kc.size(-2) == 1024 && vc.size(-1) * vc.size(-2) == 1024, "slide_verify_wg_dp: heads=dp, 1024-byte rows");
  swd::Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = qkv.stride(0);
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = pt.data_ptr<int>();
  p.pt_stride = pt.stride(0);
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.window = (int)window; p.qk_scale = (float)qk_scale; p.hq = (int)hq;
  p.rowb = 1024;
  p.page_shift = (int)page_shift;
  const int vbatch = 8 * (int)seq_lens.size(0);   // 8 KV-head pairs a request
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (csize == 11) { if (page_shift) swd::launch<11, 1>(p, vbatch, stream); else swd::launch<11>(p, vbatch, stream); }
  else if (csize == 8) { if (page_shift) swd::launch<8, 1>(p, vbatch, stream); else swd::launch<8>(p, vbatch, stream); }
  else if (csize == 6) { if (page_shift) swd::launch<6, 1>(p, vbatch, stream); else swd::launch<6>(p, vbatch, stream); }
  else if (csize == 5) { if (page_shift) swd::launch<5, 1>(p, vbatch, stream); else swd::launch<5>(p, vbatch, stream); }
  else if (csize == 4) { if (page_shift) swd::launch<4, 1>(p, vbatch, stream); else swd::launch<4>(p, vbatch, stream); }
  else { if (page_shift) swd::launch<7, 1>(p, vbatch, stream); else swd::launch<7>(p, vbatch, stream); }
}
"""


def _Ldp_src():
    s = _SLIDE_CUDA
    top = s[:s.index("namespace {\n")]
    return _Lsvk2_src(top + _Ldp_sw(_q27_ns(s, "sw", "swd")) + _LDP_ENT)


_LDP_EXT = {}


def _Ldp_ext(theta):
    if theta not in _LDP_EXT:
        ext = None
        try:
            import hashlib
            import tempfile
            from torch.utils.cpp_extension import load_inline
            dev = "cpu" if torch.cuda.is_current_stream_capturing() else "cuda"
            inv = (1.0 / (theta ** (torch.arange(0, 64, 2, device=dev).float() / 64))).tolist()
            cuda = _Ldp_src().replace("__INVF__", ", ".join(float(x).hex() + "f" for x in inv))
            tag = hashlib.sha1((_LDP_CPP + cuda).encode()).hexdigest()[:12]
            kw = dict(name=f"okc_Ldpsk_{tag}", cpp_sources=_LDP_CPP, cuda_sources=cuda,
                      functions=["slide_verify_wg_dp", "slide_verify_wg_dp_clusters"], verbose=False,
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"])
            for extra in ({}, {"build_directory": None}):
                try:
                    if "build_directory" in extra:
                        extra = {"build_directory": tempfile.mkdtemp(prefix="okc_Ldpsk_")}
                    ext = load_inline(**kw, **extra)
                    break
                except Exception as e:
                    print(f"okc: (Ldpsvk) CUDA build failed ({type(e).__name__}: {str(e)[:300]})", flush=True)
        except Exception as e:
            print(f"okc: (Ldpsvk) source not derived ({type(e).__name__}: {str(e)[:300]})", flush=True)
        _LDP_EXT[theta] = ext
    return _LDP_EXT[theta]


def _Lsvk2_src(t):
    R = _q27_rep
    t = R(t, "  static constexpr int TPR = RPC <= 16 ? 8 : 4;                // owner merge: threads per row\n",
          "  static constexpr int TPR = RPC <= 16 ? 8 : RPC <= 32 ? 4 : 2;   // owner merge: threads per row ((mk_Lsvk2) C 2: 2)\n")
    t = R(t, '  static_assert(RPC <= 32, "the owner\'s merge covers 32 rows (4 threads per row)");\n',
          '  static_assert(RPC <= 64, "(mk_Lsvk2) the owner\'s merge covers 64 rows (2 threads per row)");\n')
    ns = next(n for n in ("swcd", "swc", "swqd", "swq", "swd") if f"{n}::max_clusters<6>()}};" in t)
    t = R(t, f"{ns}::max_clusters<6>()}};", f"{ns}::max_clusters<6>(), {ns}::max_clusters<2>()}};   // (mk_Lsvk2) C 2")
    c4 = f"  else if (csize == 4) {{ if (page_shift) {ns}::launch<4, 1>(p, vbatch, stream); else {ns}::launch<4>(p, vbatch, stream); }}\n"
    return R(t, c4, c4 + f"  else if (csize == 2) {{ if (page_shift) {ns}::launch<2, 1>(p, vbatch, stream); else {ns}::launch<2>(p, vbatch, stream); }}   // (mk_Lsvk2)\n")



_LSVKHS_SOFTJ = r"""
// (mk_Lsvkhs) softmax16x2bf with the two operands sharing their rows (blocks 2P and 2P + 1 of one head): the rows' FP16
// maxima over both blocks, one lazy raise and one rescale of the one O, both blocks' P codes on the same bias.
__device__ __forceinline__ void softmax16j(const uint32_t* sa, const uint32_t* sb, float (&oa)[36], float (&ma)[2],
                                           uint32_t (&pa)[2][4], uint32_t (&pb)[2][4], float escale) {
  uint32_t ha[2];
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    uint32_t ta[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) ta[j] = hmax2u(hmax2u(sa[2 * j + rh], sa[2 * (j + 4) + rh]), hmax2u(sb[2 * j + rh], sb[2 * (j + 4) + rh]));
    ha[rh] = hmax2u(hmax2u(ta[0], ta[2]), hmax2u(ta[1], ta[3]));
  }
  uint32_t mma = hmax2u(prmt2(ha[0], ha[1], 0x5410), prmt2(ha[0], ha[1], 0x7632));   // (row half 0's max, row half 1's)
  mma = hmax2u(mma, __shfl_xor_sync(0xffffffff, mma, 1));
  mma = hmax2u(mma, __shfl_xor_sync(0xffffffff, mma, 2));
  const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&mma));
  const float t[2] = {fa.x * escale, fa.y * escale};
  float sc[2];
  uint32_t ba[2];
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    const bool up = t[rh] > ma[rh] + THR;
    const float mn = up ? ceilf(t[rh] * 8.f) * 0.125f : ma[rh];
    const float e = ex2(ma[rh] - mn);
    sc[rh] = up ? e : 1.f;
    ma[rh] = mn;
    const float bv = (8.f * (PSH - mn) + 56.f) * (1.f / 128.f);
    ba[rh] = h2u(bv, bv);
  }
#pragma unroll
  for (int j = 0; j < 9; ++j) { oa[4 * j] *= sc[0]; oa[4 * j + 1] *= sc[0]; oa[4 * j + 2] *= sc[1]; oa[4 * j + 3] *= sc[1]; }
  const float A = escale * (8.f / 128.f);
  const uint32_t a2 = h2u(A, A);
#pragma unroll
  for (int kk = 0; kk < 2; ++kk)
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int ja = 4 * kk + 2 * hf, jb = ja + 1;
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        pa[kk][2 * hf + rh] = prmt2(cde2(sa[2 * ja + rh], a2, ba[rh]), cde2(sa[2 * jb + rh], a2, ba[rh]), 0x6420);
        pb[kk][2 * hf + rh] = prmt2(cde2(sb[2 * ja + rh], a2, ba[rh]), cde2(sb[2 * jb + rh], a2, ba[rh]), 0x6420);
      }
    }
}
"""

_LSVKHS_LOOP = r"""    uint32_t s0[16], s1[16];                // FP16 scores (see wgmma_qk16)
    if constexpr (CC<C>::HS) {             // (mk_Lsvkhs) blocks 2P (a) and 2P + 1 (b) of head hh: one O, one joint max
      {
        const uint64_t kd = desc_sw128(sb + OFF_K + st * KV_STAGE);
        wg_fence();
        wgmma_qk16(s0, qa[0][0], kd, 0);
        wgmma_qk16(s0, qa[0][1], kd + (32 >> 4), 1);
        wgmma_qk16(s1, qa[0][0], kd + (D >> 4), 0);
        wgmma_qk16(s1, qa[0][1], kd + ((D + 32) >> 4), 1);
        wg_commit();
      }
      uint32_t vx[4][4];
      if constexpr (!PVT) ld_v(i + 1, vx);
      wg_wait<0>();
      if constexpr (PVT) { if (i > 0) mbar_arrive(wsb + 8 * (2 * S + 2 + ((i - 1) & 1))); }   // (mk_Lsvkpvt2) P.V(i - 1) done: its V^T buffer free
      mbar_arrive(wsb + 8 * (S + (st)));   // (svws) the pair's stage: its Q.K done
      reg_fence(o0); reg_fence(pa0); reg_fence(pa1); reg_fence16(s0); reg_fence16(s1);
      const int P = grp + (C / 2) * i;     // the pair: blocks 2P (a) and 2P + 1 (b)
      const int kba = seq + L - BN * (2 * P + 1), kbb = kba - BN;
      const int wlo = max(wst0 + 7 - tok0, 0);
      if (i >= nbr || kba + BN > seq || kba < wlo) {
        const int hi_0 = i >= nbr ? 0 : seq + tok0 + 1 - kba, hi_1 = i >= nbr ? 0 : seq + tok0 + 2 - kba;
        uint32_t mk[16];
        mask_words16(mk, max(wst0, 0) - kba, max(wst0 + 1, 0) - kba, hi_0, hi_1, tig);
#pragma unroll
        for (int k = 0; k < 16; ++k) s0[k] = hmin2u(s0[k], mk[k]);
      }
      if (i >= nbr || 2 * P + 1 >= ntot || kbb + BN > seq || kbb < wlo) {
        const bool off = i >= nbr || 2 * P + 1 >= ntot;   // (a pair's second block past the window: all masked)
        const int hi_0 = off ? 0 : seq + tok0 + 1 - kbb, hi_1 = off ? 0 : seq + tok0 + 2 - kbb;
        uint32_t mk[16];
        mask_words16(mk, max(wst0, 0) - kbb, max(wst0 + 1, 0) - kbb, hi_0, hi_1, tig);
#pragma unroll
        for (int k = 0; k < 16; ++k) s1[k] = hmin2u(s1[k], mk[k]);
      }
      softmax16j(s0, s1, o0, msc0, pa0, pa1, escale);
      if constexpr (PVT) mbar_wait(wsb + 8 * (2 * S + q), (i >> 1) & 1);   // (mk_Lsvkpvt2) V^T(i), built by the producer
      else { st_v(i + 1, 0, vx); st_v(i + 1, 1, vx); }
      reg_fence(o0); reg_fence(pa0); reg_fence(pa1);
      {
        const uint64_t vd0 = desc_sw64(sb + OFF_VT + (0 * 2 + q) * VT_BUF), vd1 = desc_sw64(sb + OFF_VT + (1 * 2 + q) * VT_BUF);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          wgmma_pv8(o0, pa0[kk], vd0 + ((kk * 32) >> 4));
          wgmma_pv8(o0, pa1[kk], vd1 + ((kk * 32) >> 4));
        }
        wg_commit();
      }
    } else {
"""


def _Lsvkhs_sw(t):
    R = _q27_rep
    t = R(t, "template <int C> struct CC {\n  static constexpr int RPC = (NR + C - 1) / C;   // rows each CTA owns (the last owner may have fewer)\n"
             "  static constexpr int OFF_BAR = OFF_RECV + C * RPC * RROW;   // one receive barrier per source CTA\n",
          "template <int C> struct CC {\n"
          "  static constexpr bool HS = C >= 4 && C % 2 == 0;   // (mk_Lsvkhs) one KV head a CTA, C / 2 CTAs a head\n"
          "  static constexpr bool HC = HS && (C == 4 || C == 8 || C == 10 || C == 12);   // (mk_Lsvkhc) per-head clusters: a cluster is a head's C / 2 CTAs\n"
          "  static constexpr int CL = HC ? C / 2 : C;     // (mk_Lsvkhc) a cluster's CTAs\n"
          "  static constexpr int NSRC = HS ? C / 2 : C;                  // the sources of an owner's rows\n"
          "  static constexpr int NROW = HS ? NR / HKV : NR;              // partial rows a CTA\n"
          "  static constexpr int RPC = (NROW + NSRC - 1) / NSRC;         // rows each CTA owns (the last owner may have fewer)\n"
          "  static constexpr int OFF_BAR = OFF_RECV + NSRC * RPC * RROW;   // one receive barrier per source CTA\n")
    t = R(t, "  const int own0 = rank * RPC, nown = min(RPC, NR - own0);\n",
          "  const int hh = CC<C>::HS ? (CC<C>::HC ? rank / (C / 2) : (rank & 1)) : 0,   // (mk_Lsvkhs) its head, its rank in the head\n"
          "            grp = CC<C>::HS ? (CC<C>::HC ? rank % (C / 2) : (rank >> 1)) : rank;   // (mk_Lsvkhc HC: the cluster rank)\n"
          "  const int own0 = grp * RPC, nown = min(RPC, CC<C>::NROW - own0);\n")
    t = R(t, "const int nbr = ntot > brk ? (ntot - 1 - brk) / C + 1 : 0;",
          "const int nbr = CC<C>::HS ? ((ntot + 1) / 2 > grp ? ((ntot + 1) / 2 - 1 - grp) / (C / 2) + 1 : 0)   // (mk_Lsvkhs) pairs\n"
          "                                : (ntot > brk ? (ntot - 1 - brk) / C + 1 : 0);", 2)
    t = R(t, "      const uint8_t* kb0 = p.kc + pc * 16;\n      const uint8_t* vb0 = p.vc + pc * 16;\n",
          "      const uint8_t* kb0 = p.kc + (CC<C>::HS ? hh * D + (pc & 3) * 16 : pc * 16);   // (mk_Lsvkhs) chunks 0-3: block 2P, 4-7: 2P + 1\n"
          "      const uint8_t* vb0 = p.vc + (CC<C>::HS ? hh * D + (pc & 3) * 16 : pc * 16);\n")
    t = R(t, "        const int kb = seq + L - BN * (brk + C * j + 1);\n",
          "        const int blk = CC<C>::HS ? 2 * (grp + (C / 2) * j) + (pc >> 2) : brk + C * j;   // (mk_Lsvkhs) this chunk's block of the pair\n"
          "        const int kb = seq + L - BN * (blk + 1);\n")
    t = R(t, "          e[i] = j >= nb ? -1 : (kp >= seq ? -2 : (kp >= lo0 ? v : -1));\n",
          "          e[i] = (j >= nb || (CC<C>::HS && blk >= ntot)) ? -1 : (kp >= seq ? -2 : (kp >= lo0 ? v : -1));\n")
    t = R(t, "  const int fh = frow >> 6,", "  const int fh = CC<C>::HS ? hh : (frow >> 6),")
    t = R(t, "  if (brk == 0) {", "  if (CC<C>::HS ? grp == 0 : brk == 0) {", 2)
    t = R(t, "    const int byte = nhh * D + ne8 * 8;\n"
             "    *reinterpret_cast<uint2*>(p.kc + ncrow * ROWB + byte) = make_uint2(nkq[0], nkq[1]);\n"
             "    *reinterpret_cast<uint2*>(p.vc + ncrow * ROWB + byte) = make_uint2(nvq[0], nvq[1]);\n"
             "    *reinterpret_cast<uint2*>(smem + OFF_K + swz(BN - L + ntok, byte)) = make_uint2(nkq[0], nkq[1]);\n"
             "    *reinterpret_cast<uint2*>(smem + OFF_V + swz(BN - L + ntok, byte)) = make_uint2(nvq[0], nvq[1]);\n",
          "    const int byte = nhh * D + ne8 * 8, sbyte = CC<C>::HS ? ne8 * 8 : byte;   // (mk_Lsvkhs) block 0 is pair 0's first block\n"
          "    if (!CC<C>::HS || nhh == hh) {           // (mk_Lsvkhs) each head's grp 0 writes its own head's half of the new rows\n"
          "      *reinterpret_cast<uint2*>(p.kc + ncrow * ROWB + byte) = make_uint2(nkq[0], nkq[1]);\n"
          "      *reinterpret_cast<uint2*>(p.vc + ncrow * ROWB + byte) = make_uint2(nvq[0], nvq[1]);\n"
          "      *reinterpret_cast<uint2*>(smem + OFF_K + swz(BN - L + ntok, sbyte)) = make_uint2(nkq[0], nkq[1]);\n"
          "      *reinterpret_cast<uint2*>(smem + OFF_V + swz(BN - L + ntok, sbyte)) = make_uint2(nvq[0], nvq[1]);\n"
          "    }\n")
    t = R(t, "  uint2 qraw[HKV][2][4];\n#pragma unroll\n  for (int h = 0; h < HKV; ++h)\n",
          "  uint2 qraw[HKV][2][4];\n#pragma unroll\n  for (int h = 0; h < (CC<C>::HS ? 1 : HKV); ++h)   // (mk_Lsvkhs) its head's queries only\n")
    t = R(t, "((h * G + gid) * D) * 2", "(((CC<C>::HS ? hh : h) * G + gid) * D) * 2")
    t = R(t, "  uint32_t qa[HKV][2][4];\n#pragma unroll\n  for (int h = 0; h < HKV; ++h) {\n",
          "  uint32_t qa[HKV][2][4];\n#pragma unroll\n  for (int h = 0; h < (CC<C>::HS ? 1 : HKV); ++h) {   // (mk_Lsvkhs) qa[0] only\n")
    t = R(t, ":: \"r\"(bar), \"r\"((uint32_t)((C - 1) * nown * RROW)) : \"memory\");",
          ":: \"r\"(bar), \"r\"((uint32_t)((CC<C>::NSRC - 1) * nown * RROW)) : \"memory\");")
    t = R(t, "    const int c = 4 * lane + wi;\n    if (c < C) {", "    const int c = 4 * lane + wi;\n    if (c < CC<C>::NSRC) {   // (mk_Lsvkhs) one barrier a source of its head")
    t = R(t, "c == rank ? 0 : nown * RROW", "c == grp ? 0 : nown * RROW")
    a = t.index("    uint32_t s0[16], s1[16];                // FP16 scores (see wgmma_qk16)\n")
    e = t.index("  } while (++i < nb);\n", a)
    body = t[a:e]
    keep = body[len("    uint32_t s0[16], s1[16];                // FP16 scores (see wgmma_qk16)\n"):]
    keep = "\n".join(("  " + l) if l else l for l in keep.split("\n"))
    t = t[:a] + _LSVKHS_LOOP + keep.rstrip(" ") + "    }\n" + t[e:]
    t = R(t, "  } while (++i < nb);\n  wg_wait<0>();\n  reg_fence(o0); reg_fence(o1);\n",
          "  } while (++i < nb);\n  wg_wait<0>();\n  reg_fence(o0); if constexpr (!CC<C>::HS) reg_fence(o1);   // (mk_Lsvkhs) o1 unused\n")
    t = R(t, "  stage(0, o0, msc0);\n  stage(1, o1, msc1);\n",
          "  stage(0, o0, msc0);\n  if constexpr (!CC<C>::HS) stage(1, o1, msc1);   // (mk_Lsvkhs) one head: 64 rows\n")
    t = R(t, "  if (po < C && po != rank) {", "  if (po < CC<C>::NSRC && po != grp) {   // (mk_Lsvkhs) the owners of its head")
    t = R(t, "    const int o = po, n = min(RPC, NR - o * RPC);",
          "    const int o = CC<C>::HS && !CC<C>::HC ? 2 * po + hh : po, n = min(RPC, CC<C>::NROW - po * RPC);   // (mk_Lsvkhs, mk_Lsvkhc) owner po's cluster rank")
    t = R(t, "OFF_RECV + rank * RPC * RROW", "OFF_RECV + grp * RPC * RROW")
    t = R(t, "\"r\"(sb + OFF_K + o * RPC * RROW)", "\"r\"(sb + OFF_K + po * RPC * RROW)")
    t = R(t, "8 * rank), o);", "8 * grp), o);")
    t = R(t, "  if (po < C && po != rank) asm volatile", "  if (po < CC<C>::NSRC && po != grp) asm volatile")
    m0 = t.index("    float2 ml[C];")
    m1 = t.index("    TS(9);", m0)
    blk = t[m0:m1]
    blk2 = (blk.replace("ml[C]", "ml[CC<C>::NSRC]").replace("ov[C][", "ov[CC<C>::NSRC][").replace("c < C;", "c < CC<C>::NSRC;")
            .replace("c == rank ? stg", "c == grp ? stg"))
    if blk2.count("CC<C>::NSRC") != 5 or "c == grp ? stg" not in blk2:
        raise RuntimeError(f"(mk_Lsvkhs) merge block: {blk2.count('CC<C>::NSRC')} NSRC sites")
    t = t[:m0] + blk2 + t[m1:]
    w0 = t.index("    for (int c = 0; c < C; ++c)\n      asm volatile(\"{\\n .reg .pred p;\\n W: mbarrier.try_wait")
    t = t[:w0] + "    for (int c = 0; c < CC<C>::NSRC; ++c)   // (mk_Lsvkhs) its head's sources\n" + t[w0 + len("    for (int c = 0; c < C; ++c)\n"):]
    kdef = "template <int C, int PG = 0>                    // (mk_Lsvkpg) PG 1: pages of 2^p.page_shift rows\n__global__ void __launch_bounds__(2 * NT, 2) svk_kernel(Params p) {"
    t = R(t, kdef, _LSVKHS_SOFTJ + "\n" + kdef)
    if "c < C;" in t[t.index("svk_kernel(Params p)"):t.index("void launch(")]:
        raise RuntimeError("(mk_Lsvkhs) a source loop over C left in svk")
    t = R(t, "a[0].val.clusterDim.x = C; a[0].val.clusterDim.y = 1;", "a[0].val.clusterDim.x = CC<C>::CL; a[0].val.clusterDim.y = 1;", 2)
    t = R(t, "if (C > 8) cudaFuncSetAttribute(svk_kernel", "if (CC<C>::CL > 8) cudaFuncSetAttribute(svk_kernel", 2)
    return t


_LSVKHS_CPP = r"""#include <torch/extension.h>
std::vector<int64_t> slide_verify_wg_hs_clusters();
void slide_verify_wg_hs(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out,
int64_t window, double qk_scale, int64_t hq, int64_t csize, int64_t page_shift);
"""

_LSVKHS_ENT = r"""
// (mk_Lsvkhs) tp8 sliding verify blocks of 8 tokens on swh::svk_kernel's head-split sizes (4 / 8 / 10 / 12).
// (mk_Lsvkhc) capacities in requests at once (a per-head size's clusters / 2)
std::vector<int64_t> slide_verify_wg_hs_clusters() {
  return {(swh::max_clusters<4>() / (swh::CC<4>::HC ? 2 : 1)), (swh::max_clusters<8>() / (swh::CC<8>::HC ? 2 : 1)), (swh::max_clusters<10>() / (swh::CC<10>::HC ? 2 : 1)), (swh::max_clusters<12>() / (swh::CC<12>::HC ? 2 : 1))};
}

void slide_verify_wg_hs(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
                        torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out,
                        int64_t window, double qk_scale, int64_t hq, int64_t csize, int64_t page_shift) {
  TORCH_CHECK(hq == 16 && kc.size(-1) * kc.size(-2) == 128 && vc.size(-1) * vc.size(-2) == 128, "slide_verify_wg_hs: tp8");
  swh::Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = qkv.stride(0);
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = pt.data_ptr<int>();
  p.pt_stride = pt.stride(0);
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.window = (int)window; p.qk_scale = (float)qk_scale; p.hq = (int)hq;
  p.rowb = 128;
  p.page_shift = (int)page_shift;
  const int batch = (int)seq_lens.size(0);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (csize == 4) { if (page_shift) swh::launch<4, 1>(p, batch, stream); else swh::launch<4>(p, batch, stream); }
  else if (csize == 8) { if (page_shift) swh::launch<8, 1>(p, batch, stream); else swh::launch<8>(p, batch, stream); }
  else if (csize == 10) { if (page_shift) swh::launch<10, 1>(p, batch, stream); else swh::launch<10>(p, batch, stream); }
  else if (csize == 12) { if (page_shift) swh::launch<12, 1>(p, batch, stream); else swh::launch<12>(p, batch, stream); }
  else TORCH_CHECK(false, "slide_verify_wg_hs: a size swh does not build");
}
"""


def _Lsvkhs_src():
    s = _SLIDE_CUDA
    top = s[:s.index("namespace {\n")]
    return top + _Lsvkhs_sw(_q27_ns(s, "sw", "swh")) + _LSVKHS_ENT


_LSVKHS_EXT = {}
_LSVKHS_CL = []


def _Lsvkhs_ext(theta):
    if theta not in _LSVKHS_EXT:
        ext = None
        try:
            import hashlib
            import tempfile
            from torch.utils.cpp_extension import load_inline
            dev = "cpu" if torch.cuda.is_current_stream_capturing() else "cuda"
            inv = (1.0 / (theta ** (torch.arange(0, 64, 2, device=dev).float() / 64))).tolist()
            cuda = _Lsvkhs_src().replace("__INVF__", ", ".join(float(x).hex() + "f" for x in inv))
            tag = hashlib.sha1((_LSVKHS_CPP + cuda).encode()).hexdigest()[:12]
            kw = dict(name=f"okc_Lsvkhs_{tag}", cpp_sources=_LSVKHS_CPP, cuda_sources=cuda,
                      functions=["slide_verify_wg_hs", "slide_verify_wg_hs_clusters"], verbose=False,
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"])
            for extra in ({}, {"build_directory": None}):
                try:
                    if "build_directory" in extra:
                        extra = {"build_directory": tempfile.mkdtemp(prefix="okc_Lsvkhs_")}
                    ext = load_inline(**kw, **extra)
                    break
                except Exception as e:
                    print(f"okc: (Lsvkhs) CUDA build failed ({type(e).__name__}: {str(e)[:300]})", flush=True)
        except Exception as e:
            print(f"okc: (Lsvkhs) source not derived ({type(e).__name__}: {str(e)[:300]})", flush=True)
        _LSVKHS_EXT[theta] = ext
    return _LSVKHS_EXT[theta]


_LSVKHS_TAB = [(4, 19, 12), (20, 23, 10), (24, 27, 8), (63, 66, 4)]
_LSVKHS_SIZES = (4, 8, 10, 12)
_LSVKHS_LO, _LSVKHS_HI = 4, 66


def _Lsvkhs(data):
    cfg = data["config"]
    B, L, hq, hkv, d, P, W = (cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"],
                              cfg["page_size"], cfg["window"])
    theta = cfg["rope_theta"]
    if not (L == 8 and W and theta and W - 1 <= 2048 and hq == 16 and hkv == 2 and d == 64 and P >= 1 and P & (P - 1) == 0
            and _LSVKHS_LO <= B <= _LSVKHS_HI):
        return None
    cs = next((c for lo, hi, c in _LSVKHS_TAB if lo <= B <= hi), 0)
    if not cs:
        return None
    qkv, kc, vc, pt = data["qkv"], data["k_cache"], data["v_cache"], data["page_table"]
    if not (kc.is_contiguous() and vc.is_contiguous() and kc.dtype == torch.float8_e4m3fn and vc.dtype == torch.float8_e4m3fn
            and kc.shape == vc.shape and kc.shape[-2] * kc.shape[-1] == 128 and qkv.dtype == torch.bfloat16
            and pt.dtype == torch.int32 and data["seq_lens"].dtype == torch.int32 and data["cache_loc"].dtype == torch.int64
            and data["k_scale"].dtype == torch.float32 and data["v_scale"].dtype == torch.float32):
        return None
    qkv2 = qkv.reshape(B * L, -1)
    if qkv2.stride(1) != 1 or qkv2.stride(0) % 8 or qkv2.data_ptr() % 16:
        return None
    ext = _Lsvkhs_ext(theta)
    if ext is None:
        return None
    if not _LSVKHS_CL:
        _LSVKHS_CL.append(list(ext.slide_verify_wg_hs_clusters()))
    cap = dict(zip(_LSVKHS_SIZES, _LSVKHS_CL[0]))[cs]
    if B > cap:
        return None
    if pt.stride(1) != 1:
        pt = pt.contiguous()
    out = data["_out"] if "_out" in data else torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=qkv.device)
    qk_scale = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    ext.slide_verify_wg_hs(qkv2, kc, vc, pt, data["seq_lens"], data["cache_loc"], data["k_scale"], data["v_scale"], out, W,
                           qk_scale, hq, cs, P.bit_length() - 1)
    return out


_LSVK2_B8 = 48


def _Lsvk2b_src(t):
    R = _q27_rep
    t = R(t, "  TORCH_CHECK(L >= 9 && L <= 256 && B >= 1 && qkv.size(0) == B * L",
          "  TORCH_CHECK(L >= 8 && L <= 256 && B >= 1 && qkv.size(0) == B * L")
    st = ("  swc::sq16_store_kernel<<<dim3(B, (unsigned)((L - 8 + 7) / 8)), swc::NT, 0, stream>>>(p, vlens.data_ptr<int>());   // (mk_Lq64)\n"
          "  p.seq_lens = vlens.data_ptr<int>();            // the virtual requests' lengths\n")
    return R(t, st, "  if (L > 8) {                                   // (mk_Lsvk2b) L 8: one chunk a request, the real lengths\n"
                    + "".join("  " + l + "\n" for l in st.splitlines()) + "  }\n")


def _Lsvk2_cs(vb, c, m2, m4):
    if 0 < m4 < vb and m2 > 0 and not (m2 < vb <= m2 + m2 // 5):
        return 2
    return c


_LDP_CL = []


def _Ldp_csize0(ext, vb):
    if not _LDP_CL:
        _LDP_CL.append(list(ext.slide_verify_wg_dp_clusters()))
    m7, m8, m11, m4, m5, m6 = _LDP_CL[0][:6]
    if 17 <= vb <= 32 and _num_sms(torch.cuda.current_device()) == 132:
        c, m = (6, m6) if vb == 17 else (5, m5) if vb <= 22 else (7, m7)
        if vb <= m:
            return c
    for c, m in ((11, m11), (8, m8), (7, m7)) + (((6, m6), (5, m5), (4, m4)) if vb > 32 else ()):
        if vb <= m:
            return c
    if vb <= 64 or m4 <= 0 or m5 <= 0:
        return 7
    return 5 if -(-vb // m5) == -(-vb // m4) else 4


def _Ldp_csize(ext, vb):
    c = _Ldp_csize0(ext, vb)
    m = _LDP_CL[0]
    return _Lsvk2_cs(vb, c, m[6], m[3])


_LDPHS_CPP = r"""#include <torch/extension.h>
std::vector<int64_t> slide_verify_wg_dphs_clusters();
void slide_verify_wg_dphs(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out,
int64_t window, double qk_scale, int64_t hq, int64_t csize, int64_t page_shift);
"""

_LDPHS_ENT = r"""
// (mk_Ldphs) mk_Ldpsvk's call on swhd, the head-split copy: sizes 4 / 8 / 10 / 12.
// (mk_Lsvkhc) capacities in requests at once (a per-head size's clusters / 2)
std::vector<int64_t> slide_verify_wg_dphs_clusters() {
  return {(swhd::max_clusters<4>() / (swhd::CC<4>::HC ? 2 : 1)), (swhd::max_clusters<8>() / (swhd::CC<8>::HC ? 2 : 1)), (swhd::max_clusters<10>() / (swhd::CC<10>::HC ? 2 : 1)), (swhd::max_clusters<12>() / (swhd::CC<12>::HC ? 2 : 1))};
}

void slide_verify_wg_dphs(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
                        torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out,
                        int64_t window, double qk_scale, int64_t hq, int64_t csize, int64_t page_shift) {
  TORCH_CHECK(hq == 128 && kc.size(-1) * kc.size(-2) == 1024 && vc.size(-1) * vc.size(-2) == 1024, "slide_verify_wg_dphs: heads=dp, 1024-byte rows");
  swhd::Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = qkv.stride(0);
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = pt.data_ptr<int>();
  p.pt_stride = pt.stride(0);
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.window = (int)window; p.qk_scale = (float)qk_scale; p.hq = (int)hq;
  p.rowb = 1024;
  p.page_shift = (int)page_shift;
  const int vbatch = 8 * (int)seq_lens.size(0);   // 8 KV-head pairs a request
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (csize == 4) { if (page_shift) swhd::launch<4, 1>(p, vbatch, stream); else swhd::launch<4>(p, vbatch, stream); }
  else if (csize == 8) { if (page_shift) swhd::launch<8, 1>(p, vbatch, stream); else swhd::launch<8>(p, vbatch, stream); }
  else if (csize == 10) { if (page_shift) swhd::launch<10, 1>(p, vbatch, stream); else swhd::launch<10>(p, vbatch, stream); }
  else if (csize == 12) { if (page_shift) swhd::launch<12, 1>(p, vbatch, stream); else swhd::launch<12>(p, vbatch, stream); }
  else TORCH_CHECK(false, "slide_verify_wg_dphs: a size swhd does not build");
}
"""

_LDPHS_TAB = [(4, 19, 12), (20, 23, 10), (24, 27, 8), (64, 64, 4)]
_LDPHS_SIZES = (4, 8, 10, 12)


def _Ldphs_src():
    s = _SLIDE_CUDA
    top = s[:s.index("namespace {\n")]
    R = _q27_rep
    t = _Ldp_sw(_q27_ns(s, "sw", "swd"))
    t = R(t, "const uint8_t* kb0 = p.kc + pr * 128 + pc * 16;   // (mk_Ldpsvk) the pair's slice", "const uint8_t* kb0 = p.kc + pc * 16;")
    t = R(t, "const uint8_t* vb0 = p.vc + pr * 128 + pc * 16;", "const uint8_t* vb0 = p.vc + pc * 16;")
    t = R(t, "ncrow * 1024 + pr * 128 + byte", "ncrow * ROWB + byte", 2)
    t = _Lsvkhs_sw(t)
    t = R(t, "const uint8_t* kb0 = p.kc + (CC<C>::HS ? hh * D + (pc & 3) * 16 : pc * 16);",
          "const uint8_t* kb0 = p.kc + pr * 128 + (CC<C>::HS ? hh * D + (pc & 3) * 16 : pc * 16);   // (mk_Ldphs) the pair's slice")
    t = R(t, "const uint8_t* vb0 = p.vc + (CC<C>::HS ? hh * D + (pc & 3) * 16 : pc * 16);",
          "const uint8_t* vb0 = p.vc + pr * 128 + (CC<C>::HS ? hh * D + (pc & 3) * 16 : pc * 16);")
    t = R(t, "ncrow * ROWB + byte", "ncrow * 1024 + pr * 128 + byte", 2)
    if "ROWB + " in t or t.count("namespace swd") != 2:
        raise RuntimeError("(mk_Ldphs) a 128-byte row site or swd's namespace lines")
    return top + t.replace("namespace swd", "namespace swhd") + _LDPHS_ENT


_LDPHS_EXT = {}
_LDPHS_CL = []


def _Ldphs_ext(theta):
    if theta not in _LDPHS_EXT:
        ext = None
        try:
            import hashlib
            import tempfile
            from torch.utils.cpp_extension import load_inline
            dev = "cpu" if torch.cuda.is_current_stream_capturing() else "cuda"
            inv = (1.0 / (theta ** (torch.arange(0, 64, 2, device=dev).float() / 64))).tolist()
            cuda = _Ldphs_src().replace("__INVF__", ", ".join(float(x).hex() + "f" for x in inv))
            tag = hashlib.sha1((_LDPHS_CPP + cuda).encode()).hexdigest()[:12]
            kw = dict(name=f"okc_Ldphs_{tag}", cpp_sources=_LDPHS_CPP, cuda_sources=cuda,
                      functions=["slide_verify_wg_dphs", "slide_verify_wg_dphs_clusters"], verbose=False,
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"])
            for extra in ({}, {"build_directory": None}):
                try:
                    if "build_directory" in extra:
                        extra = {"build_directory": tempfile.mkdtemp(prefix="okc_Ldphs_")}
                    ext = load_inline(**kw, **extra)
                    break
                except Exception as e:
                    print(f"okc: (Ldphs) CUDA build failed ({type(e).__name__}: {str(e)[:300]})", flush=True)
        except Exception as e:
            print(f"okc: (Ldphs) source not derived ({type(e).__name__}: {str(e)[:300]})", flush=True)
        _LDPHS_EXT[theta] = ext
    return _LDPHS_EXT[theta]


def _Ldp_slide(data):
    cfg = data["config"]
    B, L, hq, hkv, d, P, W = (cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"],
                              cfg["page_size"], cfg["window"])
    theta = cfg["rope_theta"]
    if not (L == 8 and W and theta and W - 1 <= 2048 and hq == 128 and hkv == 16 and d == 64 and P >= 1 and P & (P - 1) == 0
            and 1 <= B <= 8191):
        return None
    qkv, kc, vc, pt = data["qkv"], data["k_cache"], data["v_cache"], data["page_table"]
    if not (kc.is_contiguous() and vc.is_contiguous() and kc.dtype == torch.float8_e4m3fn and vc.dtype == torch.float8_e4m3fn
            and kc.shape == vc.shape and kc.shape[-2] * kc.shape[-1] == 1024 and qkv.dtype == torch.bfloat16
            and pt.dtype == torch.int32 and data["seq_lens"].dtype == torch.int32 and data["cache_loc"].dtype == torch.int64
            and data["k_scale"].dtype == torch.float32 and data["v_scale"].dtype == torch.float32):
        return None
    qkv2 = qkv.reshape(B * L, -1)
    if qkv2.stride(1) != 1 or qkv2.stride(0) % 8 or qkv2.data_ptr() % 16:
        return None
    ext = _Ldp_ext(theta)
    if ext is None:
        return None
    if pt.stride(1) != 1:
        pt = pt.contiguous()
    out = data["_out"] if "_out" in data else torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=qkv.device)
    qk_scale = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    hs = next((c for lo, hi, c in _LDPHS_TAB if lo <= 8 * B <= hi), 0)
    exh = _Ldphs_ext(theta) if hs else None
    if exh is not None:
        if not _LDPHS_CL:
            _LDPHS_CL.append(list(exh.slide_verify_wg_dphs_clusters()))
        if 8 * B <= dict(zip(_LDPHS_SIZES, _LDPHS_CL[0]))[hs]:
            exh.slide_verify_wg_dphs(qkv2, kc, vc, pt, data["seq_lens"], data["cache_loc"], data["k_scale"], data["v_scale"],
                                     out, W, qk_scale, hq, hs, P.bit_length() - 1)
            return out
    ext.slide_verify_wg_dp(qkv2, kc, vc, pt, data["seq_lens"], data["cache_loc"], data["k_scale"], data["v_scale"], out, W,
                           qk_scale, hq, _Ldp_csize(ext, 8 * B), P.bit_length() - 1)
    return out


def _Llr_sw(t):
    R = _q27_rep
    r = "rb" if "rb = b >> 3" in t else "b"
    t = R(t, "  int page_shift;                                // (mk_Lsvkpg) log2 of the page size (svk_kernel<C, 1>)\n};",
          "  int page_shift;                                // (mk_Lsvkpg) log2 of the page size (svk_kernel<C, 1>)\n"
          "  int nreal;                                     // (mk_Lsvklr) the block's real tokens (2-7)\n};")
    t = R(t, f'"l"(p.qkv + (int64_t)({r} * L + t) * p.qkv_stride', f'"l"(p.qkv + (int64_t)({r} * p.nreal + min(t, p.nreal - 1)) * p.qkv_stride')
    t = R(t, f"p.qkv + (int64_t)({r} * L + ftok) * p.qkv_stride", f"p.qkv + (int64_t)({r} * p.nreal + min(ftok, p.nreal - 1)) * p.qkv_stride")
    t = R(t, f"p.qkv + (int64_t)({r} * L + ntok) * p.qkv_stride", f"p.qkv + (int64_t)({r} * p.nreal + min(ntok, p.nreal - 1)) * p.qkv_stride")
    t = R(t, f"ncrow = p.cache_loc[{r} * L + ntok];", f"ncrow = p.cache_loc[{r} * p.nreal + min(ntok, p.nreal - 1)];")
    w = "ncrow * 1024 + pr * 128 + byte" if r == "rb" else "ncrow * ROWB + byte"
    k = f"    *reinterpret_cast<uint2*>(p.kc + {w}) = make_uint2(nkq[0], nkq[1]);\n"
    v = f"    *reinterpret_cast<uint2*>(p.vc + {w}) = make_uint2(nvq[0], nvq[1]);\n"
    t = R(t, k + v, "    if (ntok < p.nreal) {                        // (mk_Lsvklr) the real tokens' rows only\n  " + k + "  " + v + "    }\n")
    t = R(t, f"    if (fown) {{\n      __nv_bfloat16* dst = p.out + ((int64_t){r} * L + ftok)",
          f"    if (fown && ftok < p.nreal) {{                // (mk_Lsvklr) the real rows, at b nreal + t\n"
          f"      __nv_bfloat16* dst = p.out + ((int64_t){r} * p.nreal + ftok)")
    if f"{r} * L" in t or "cache_loc[b * L" in t:
        raise RuntimeError("(mk_Lsvklr) svk: a row by b * L left")
    return t


_LLR_CPP = r"""#include <torch/extension.h>
std::vector<int64_t> slide_verify_wg_lr_clusters();
void slide_verify_wg_lr(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out,
int64_t window, double qk_scale, int64_t hq, int64_t csize, int64_t page_shift, int64_t nreal);
"""

_LLR_ENT = r"""
// (mk_Lsvklr) sliding verify blocks of nreal = 2-7 tokens on NS::svk_kernel, svk's real-length copy (__WHO__).
std::vector<int64_t> slide_verify_wg_lr_clusters() {   // the copy's clusters of each size resident at once (sw's order)
  return {NS::max_clusters<7>(), NS::max_clusters<8>(), NS::max_clusters<11>(), NS::max_clusters<4>(), NS::max_clusters<5>(),
          NS::max_clusters<6>()};
}

void slide_verify_wg_lr(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
                        torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out,
                        int64_t window, double qk_scale, int64_t hq, int64_t csize, int64_t page_shift, int64_t nreal) {
  TORCH_CHECK(nreal >= 2 && nreal <= 7, "slide_verify_wg_lr: blocks of 2-7 tokens");
  TORCH_CHECK(hq == __HQ__ && kc.size(-1) * kc.size(-2) == __ROWB__ && vc.size(-1) * vc.size(-2) == __ROWB__, "slide_verify_wg_lr: __HEADS__");
  NS::Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = qkv.stride(0);
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = pt.data_ptr<int>();
  p.pt_stride = pt.stride(0);
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.window = (int)window; p.qk_scale = (float)qk_scale; p.hq = (int)hq;
  p.rowb = __ROWB__;
  p.page_shift = (int)page_shift;
  p.nreal = (int)nreal;
  const int vbatch = __VB__ * (int)seq_lens.size(0);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (csize == 11) { if (page_shift) NS::launch<11, 1>(p, vbatch, stream); else NS::launch<11>(p, vbatch, stream); }
  else if (csize == 8) { if (page_shift) NS::launch<8, 1>(p, vbatch, stream); else NS::launch<8>(p, vbatch, stream); }
  else if (csize == 6) { if (page_shift) NS::launch<6, 1>(p, vbatch, stream); else NS::launch<6>(p, vbatch, stream); }
  else if (csize == 5) { if (page_shift) NS::launch<5, 1>(p, vbatch, stream); else NS::launch<5>(p, vbatch, stream); }
  else if (csize == 4) { if (page_shift) NS::launch<4, 1>(p, vbatch, stream); else NS::launch<4>(p, vbatch, stream); }
  else { if (page_shift) NS::launch<7, 1>(p, vbatch, stream); else NS::launch<7>(p, vbatch, stream); }
}
"""


def _Llr_src(dp):
    s = _SLIDE_CUDA
    top = s[:s.index("namespace {\n")]
    ns = "swqd" if dp else "swq"
    t = _q27_ns(s, "sw", ns)
    if dp:
        t = _Ldp_sw(t)
    ent = (_LLR_ENT.replace("NS::", ns + "::").replace("__WHO__", "heads=dp: virtual request 8 b + p = request b's KV-head pair p" if dp else "tp8")
           .replace("__HEADS__", "heads=dp, 1024-byte rows" if dp else "tp8, 128-byte rows").replace("__HQ__", "128" if dp else "16").replace("__ROWB__", "1024" if dp else "128").replace("__VB__", "8" if dp else "1"))
    return _Lsvk2_src(top + _Llr_sw(t) + ent)


_LLR_EXT = {}


def _Llr_ext(dp, theta):
    key = (dp, theta)
    if key not in _LLR_EXT:
        ext = None
        try:
            import hashlib
            import tempfile
            from torch.utils.cpp_extension import load_inline
            dev = "cpu" if torch.cuda.is_current_stream_capturing() else "cuda"
            inv = (1.0 / (theta ** (torch.arange(0, 64, 2, device=dev).float() / 64))).tolist()
            cuda = _Llr_src(dp).replace("__INVF__", ", ".join(float(x).hex() + "f" for x in inv))
            tag = hashlib.sha1((_LLR_CPP + cuda).encode()).hexdigest()[:12]
            kw = dict(name=f"okc_Llrsk{'dp' if dp else ''}_{tag}", cpp_sources=_LLR_CPP, cuda_sources=cuda,
                      functions=["slide_verify_wg_lr", "slide_verify_wg_lr_clusters"], verbose=False,
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"])
            for extra in ({}, {"build_directory": None}):
                try:
                    if "build_directory" in extra:
                        extra = {"build_directory": tempfile.mkdtemp(prefix="okc_Llrsk_")}
                    ext = load_inline(**kw, **extra)
                    break
                except Exception as e:
                    print(f"okc: (Lsvklr) CUDA build failed ({type(e).__name__}: {str(e)[:300]})", flush=True)
        except Exception as e:
            print(f"okc: (Lsvklr) source not derived ({type(e).__name__}: {str(e)[:300]})", flush=True)
        _LLR_EXT[key] = ext
    return _LLR_EXT[key]


_LLR_CL = {}


def _Llr_csize0(ext, dp, vb):
    if dp not in _LLR_CL:
        _LLR_CL[dp] = list(ext.slide_verify_wg_lr_clusters())
    m7, m8, m11, m4, m5, m6 = _LLR_CL[dp][:6]
    if 17 <= vb <= 32 and _num_sms(torch.cuda.current_device()) == 132:
        c, m = (6, m6) if vb == 17 else (5, m5) if vb <= 22 else (7, m7)
        if vb <= m:
            return c
    for c, m in ((11, m11), (8, m8), (7, m7)) + (((6, m6), (5, m5), (4, m4)) if vb > 32 else ()):
        if vb <= m:
            return c
    if vb <= 64 or m4 <= 0 or m5 <= 0:
        return 7
    return 5 if -(-vb // m5) == -(-vb // m4) else 4


def _Llr_csize(ext, dp, vb):
    c = _Llr_csize0(ext, dp, vb)
    m = _LLR_CL[dp]
    return _Lsvk2_cs(vb, c, m[6], m[3])


_LLRHS_CPP = r"""#include <torch/extension.h>
std::vector<int64_t> slide_verify_wg_lrhs_clusters();
void slide_verify_wg_lrhs(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out,
int64_t window, double qk_scale, int64_t hq, int64_t csize, int64_t page_shift, int64_t nreal);
"""

_LLRHS_ENT = r"""
// (mk_Llrhs) mk_Lsvklr's call on NS, its head-split copy (__WHO__): sizes 8 / 10 / 12.
std::vector<int64_t> slide_verify_wg_lrhs_clusters() {   // (in requests at once: a per-head size's clusters / 2)
  return {(NS::max_clusters<8>() / (NS::CC<8>::HC ? 2 : 1)), (NS::max_clusters<10>() / (NS::CC<10>::HC ? 2 : 1)), (NS::max_clusters<12>() / (NS::CC<12>::HC ? 2 : 1))};
}

void slide_verify_wg_lrhs(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
                        torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out,
                        int64_t window, double qk_scale, int64_t hq, int64_t csize, int64_t page_shift, int64_t nreal) {
  TORCH_CHECK(nreal >= 2 && nreal <= 7, "slide_verify_wg_lrhs: blocks of 2-7 tokens");
  TORCH_CHECK(hq == __HQ__ && kc.size(-1) * kc.size(-2) == __ROWB__ && vc.size(-1) * vc.size(-2) == __ROWB__, "slide_verify_wg_lrhs: __HEADS__");
  NS::Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = qkv.stride(0);
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = pt.data_ptr<int>();
  p.pt_stride = pt.stride(0);
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.window = (int)window; p.qk_scale = (float)qk_scale; p.hq = (int)hq;
  p.rowb = __ROWB__;
  p.page_shift = (int)page_shift;
  p.nreal = (int)nreal;
  const int vbatch = __VB__ * (int)seq_lens.size(0);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (csize == 8) { if (page_shift) NS::launch<8, 1>(p, vbatch, stream); else NS::launch<8>(p, vbatch, stream); }
  else if (csize == 10) { if (page_shift) NS::launch<10, 1>(p, vbatch, stream); else NS::launch<10>(p, vbatch, stream); }
  else if (csize == 12) { if (page_shift) NS::launch<12, 1>(p, vbatch, stream); else NS::launch<12>(p, vbatch, stream); }
  else TORCH_CHECK(false, "slide_verify_wg_lrhs: a size the copy does not build");
}
"""

_LLRHS_TAB = [(4, 19, 12), (20, 23, 10), (24, 27, 8)]
_LLRHS_SIZES = (8, 10, 12)


def _Llrhs_src(dp):
    s = _SLIDE_CUDA
    top = s[:s.index("namespace {\n")]
    R = _q27_rep
    ns, nsh = ("swqd", "swhqd") if dp else ("swq", "swhq")
    t = _q27_ns(s, "sw", ns)
    if dp:
        t = _Ldp_sw(t)
    t = _Llr_sw(t)
    w = "ncrow * 1024 + pr * 128 + byte" if dp else "ncrow * ROWB + byte"
    k = f"    *reinterpret_cast<uint2*>(p.kc + {w}) = make_uint2(nkq[0], nkq[1]);\n"
    v = f"    *reinterpret_cast<uint2*>(p.vc + {w}) = make_uint2(nvq[0], nvq[1]);\n"
    t = R(t, "    if (ntok < p.nreal) {                        // (mk_Lsvklr) the real tokens' rows only\n  " + k + "  " + v + "    }\n", k + v)
    if dp:
        t = R(t, "const uint8_t* kb0 = p.kc + pr * 128 + pc * 16;   // (mk_Ldpsvk) the pair's slice", "const uint8_t* kb0 = p.kc + pc * 16;")
        t = R(t, "const uint8_t* vb0 = p.vc + pr * 128 + pc * 16;", "const uint8_t* vb0 = p.vc + pc * 16;")
        t = R(t, "ncrow * 1024 + pr * 128 + byte", "ncrow * ROWB + byte", 2)
    t = _Lsvkhs_sw(t)
    if dp:
        t = R(t, "const uint8_t* kb0 = p.kc + (CC<C>::HS ? hh * D + (pc & 3) * 16 : pc * 16);",
              "const uint8_t* kb0 = p.kc + pr * 128 + (CC<C>::HS ? hh * D + (pc & 3) * 16 : pc * 16);   // (mk_Ldphs) the pair's slice")
        t = R(t, "const uint8_t* vb0 = p.vc + (CC<C>::HS ? hh * D + (pc & 3) * 16 : pc * 16);",
              "const uint8_t* vb0 = p.vc + pr * 128 + (CC<C>::HS ? hh * D + (pc & 3) * 16 : pc * 16);")
        t = R(t, "ncrow * ROWB + byte", "ncrow * 1024 + pr * 128 + byte", 2)
    k2, v2 = "  " + k, "  " + v
    t = R(t, k2 + v2, "      if (ntok < p.nreal) {                      // (mk_Lsvklr) the real tokens' rows only\n  " + k2 + "  " + v2 + "      }\n")
    if (dp and "ROWB + " in t) or t.count("namespace " + ns) != 2:
        raise RuntimeError("(mk_Llrhs) a 128-byte row site or the copy's namespace lines")
    ent = (_LLRHS_ENT.replace("NS::", nsh + "::").replace("NS,", nsh + ",")
           .replace("__WHO__", "heads=dp: virtual request 8 b + p = request b's KV-head pair p" if dp else "tp8")
           .replace("__HEADS__", "heads=dp, 1024-byte rows" if dp else "tp8, 128-byte rows").replace("__HQ__", "128" if dp else "16")
           .replace("__ROWB__", "1024" if dp else "128").replace("__VB__", "8" if dp else "1"))
    return top + t.replace("namespace " + ns, "namespace " + nsh) + ent


_LLRHS_EXT = {}
_LLRHS_CL = {}


def _Llrhs_ext(dp, theta):
    key = (dp, theta)
    if key not in _LLRHS_EXT:
        ext = None
        try:
            import hashlib
            import tempfile
            from torch.utils.cpp_extension import load_inline
            dev = "cpu" if torch.cuda.is_current_stream_capturing() else "cuda"
            inv = (1.0 / (theta ** (torch.arange(0, 64, 2, device=dev).float() / 64))).tolist()
            cuda = _Llrhs_src(dp).replace("__INVF__", ", ".join(float(x).hex() + "f" for x in inv))
            tag = hashlib.sha1((_LLRHS_CPP + cuda).encode()).hexdigest()[:12]
            kw = dict(name=f"okc_Llrhs{'d' if dp else ''}_{tag}", cpp_sources=_LLRHS_CPP, cuda_sources=cuda,
                      functions=["slide_verify_wg_lrhs", "slide_verify_wg_lrhs_clusters"], verbose=False,
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"])
            for extra in ({}, {"build_directory": None}):
                try:
                    if "build_directory" in extra:
                        extra = {"build_directory": tempfile.mkdtemp(prefix="okc_Llrhs_")}
                    ext = load_inline(**kw, **extra)
                    break
                except Exception as e:
                    print(f"okc: (Llrhs) CUDA build failed ({type(e).__name__}: {str(e)[:300]})", flush=True)
        except Exception as e:
            print(f"okc: (Llrhs) source not derived ({type(e).__name__}: {str(e)[:300]})", flush=True)
        _LLRHS_EXT[key] = ext
    return _LLRHS_EXT[key]


def _Llr_slide(data):
    cfg = data["config"]
    B, L, hq, hkv, d, P, W = (cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"],
                              cfg["page_size"], cfg["window"])
    theta = cfg["rope_theta"]
    dp = hq == 128 and hkv == 16
    if not (2 <= L <= 7 and W and theta and W - 1 <= 2048 and d == 64 and P >= 1 and P & (P - 1) == 0
            and ((hq == 16 and hkv == 2 and 4 <= B <= 65535) or (dp and 1 <= B <= 8191))):
        return None
    qkv, kc, vc, pt = data["qkv"], data["k_cache"], data["v_cache"], data["page_table"]
    if not (kc.is_contiguous() and vc.is_contiguous() and kc.dtype == torch.float8_e4m3fn and vc.dtype == torch.float8_e4m3fn
            and kc.shape == vc.shape and kc.shape[-2] * kc.shape[-1] == (1024 if dp else 128) and qkv.dtype == torch.bfloat16
            and pt.dtype == torch.int32 and data["seq_lens"].dtype == torch.int32 and data["cache_loc"].dtype == torch.int64
            and data["k_scale"].dtype == torch.float32 and data["v_scale"].dtype == torch.float32):
        return None
    qkv2 = qkv.reshape(B * L, -1)
    if qkv2.stride(1) != 1 or qkv2.stride(0) % 8 or qkv2.data_ptr() % 16:
        return None
    ext = _Llr_ext(dp, theta)
    if ext is None:
        return None
    if pt.stride(1) != 1:
        pt = pt.contiguous()
    out = data["_out"] if "_out" in data else torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=qkv.device)
    qk_scale = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    vb = 8 * B if dp else B
    hs = next((c for lo, hi, c in _LLRHS_TAB if lo <= vb <= hi), 0)
    exh = _Llrhs_ext(dp, theta) if hs else None
    if exh is not None:
        if dp not in _LLRHS_CL:
            _LLRHS_CL[dp] = list(exh.slide_verify_wg_lrhs_clusters())
        if vb <= dict(zip(_LLRHS_SIZES, _LLRHS_CL[dp]))[hs]:
            exh.slide_verify_wg_lrhs(qkv2, kc, vc, pt, data["seq_lens"], data["cache_loc"], data["k_scale"], data["v_scale"],
                                     out, W, qk_scale, hq, hs, P.bit_length() - 1, L)
            return out
    ext.slide_verify_wg_lr(qkv2, kc, vc, pt, data["seq_lens"], data["cache_loc"], data["k_scale"], data["v_scale"], out, W,
                           qk_scale, hq, _Llr_csize(ext, dp, 8 * B if dp else B), P.bit_length() - 1, L)
    return out


def _Lv1lr1_src():
    s = _VERIFY_CUDA
    R = _q27_rep
    top = s[:s.index("namespace {\n")]
    a = s.index("namespace {\n")
    e = s.index("}  // namespace\n", a) + len("}  // namespace\n")
    K = s[a:e]
    K = R(K, "static Params1 mkp1(const Params& p, int nsl) {",
          "static Params1 mkp1(const Params& p, int nsl, int lr = L) {   // (mk_Lv1lr1) lr: the block's real tokens")
    K = R(K, "  const int slen = (p.ptw - L + ncs - 1) / ncs;    // from the table's capacity",
          "  const int slen = (p.ptw - lr + ncs - 1) / ncs;   // from the table's capacity (mk_Lv1lr1: minus lr)")
    K = R(K, "    const int capk = p.ptw - L, r = capk % q.slenb, pairs = q.slenb / (2 * BN);",
          "    const int capk = p.ptw - lr, r = capk % q.slenb, pairs = q.slenb / (2 * BN);   // (mk_Lv1lr1)")
    K = R(K, "  q.rdthr = min((3 * (p.ptw - L) + 3) / 4, max(0, ncs * (q.slenb - 512)));",
          "  q.rdthr = min((3 * (p.ptw - lr) + 3) / 4, max(0, ncs * (q.slenb - 512)));   // (mk_Lv1lr1)")
    K = R(K, "  q.lr = L;                                      // (mk_Lql8k)", "  q.lr = lr;                                     // (mk_Lql8k; mk_Lv1lr1)")
    K = R(K, "capk = MULTI ? seq_m : p.ptw - L, Pf = capk >> 7,", "capk = MULTI ? seq_m : p.ptw - (LR ? p.lr : L), Pf = capk >> 7,")
    if K.count("p.ptw - L") != K.count("ONE ? (p.ptw - L + ncs - 1) / ncs : 0"):
        raise RuntimeError("(mk_Lv1lr1) verify1: a capacity-minus-L site left")
    m0 = s.index("namespace b1m {")
    m1 = s.index("}  // namespace b1m\n", m0) + len("}  // namespace b1m\n")
    return top + "namespace v1lr1 {\n" + K + "\n" + s[m0:m1] + "}  // namespace v1lr1\n" + _LV1LR1_ENT


_LV1LR1_CPP = r"""#include <torch/extension.h>
void verify1_lr1(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta,
int64_t lr);
bool merge_b1_lr1(torch::Tensor o_part, torch::Tensor lse_part, int64_t C, int64_t RW, torch::Tensor seq_lens, torch::Tensor qkv,
torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t lr);
"""

_LV1LR1_ENT = r"""
// (mk_Lv1lr1) one request's full-layer verify block of lr = 2-7 tokens on verify1's one-request path (LR 1), dealt from the
// table's capacity minus lr (mkp1(.., lr)), then b1m's VER 1 merge with LR 1 (rows t < lr stored at t).
void verify1_lr1(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
                 torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
                 torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta,
                 int64_t lr) {
  using namespace v1lr1;
  static bool attr = false;
  if (!attr) {
    void* fs[3] = {(void*)verify1_kernel<1, 0, 1>, (void*)verify1_kernel<0, 0, 1>, (void*)verify1_kernel<3, 0, 1>};
    for (void* f : fs) {
      cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM1M);
      cudaFuncSetAttribute(f, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared);
    }
    attr = true;
  }
  Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = qkv.stride(0);
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = pt.data_ptr<int>();
  p.pt_stride = pt.stride(0);
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  TORCH_CHECK(o_part.scalar_type() == at::kHalf, "verify1_lr1: FP16 partials");
  p.o_part = reinterpret_cast<__half*>(o_part.data_ptr());
  p.lse_part = lse_part.data_ptr<float>();
  p.page_shift = 31 - __builtin_clz((unsigned)page);
  p.ptw = (int)(pt.size(1) << p.page_shift);
  p.rowb = 128;
  p.split = 0; p.qk_scale = (float)qk_scale; p.hq = (int)hq;
  p.num_splits = (int)seq_lens.size(0);
  TORCH_CHECK(p.num_splits == 1, "verify1_lr1: one request");
  TORCH_CHECK(lr >= 2 && lr <= 7, "verify1_lr1: blocks of 2-7 tokens");
  TORCH_CHECK(p.ptw >= lr, "verify1_lr1: a table narrower than the block");
  p.meta = meta.data_ptr<int>();
  p.pdl = 0;
  dim3 grid((unsigned)num_splits);
  const Params1 q = mkp1(p, (int)grid.x, (int)lr);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (p.page_shift == 0 && (reinterpret_cast<uintptr_t>(p.pt) & 15) == 0) verify1_kernel<1, 0, 1><<<grid, NT2, SMEM1M, st>>>(q);
  else if (p.page_shift == 0) verify1_kernel<0, 0, 1><<<grid, NT2, SMEM1M, st>>>(q);
  else if (p.page_shift >= 2 && p.page_shift <= 6) verify1_kernel<3, 0, 1><<<grid, NT2, SMEM1M, st>>>(q);
  else TORCH_CHECK(false, "verify1_lr1: pages of 1 or 4..64 rows");
}
bool merge_b1_lr1(torch::Tensor o_part, torch::Tensor lse_part, int64_t C, int64_t RW, torch::Tensor seq_lens, torch::Tensor qkv,
                  torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t lr) {
  using namespace v1lr1;
  const int c = (int)C, rw = (int)RW, h = (int)hq;
  const float e = (float)eps;
  constexpr int NW = 12, P = 4 * NW;              // merge_b1's VER 1 choices, LR 1
  if (c <= 2 * P) { b1m::launch<NW, 2, 1, 1>(o_part, lse_part, c, rw, seq_lens, 0, qkv, v_scale, out, h, e, 1, (int)lr); return true; }
  if (c <= 3 * P) { b1m::launch<NW, 3, 1, 1>(o_part, lse_part, c, rw, seq_lens, 0, qkv, v_scale, out, h, e, 1, (int)lr); return true; }
  if (c <= 5 * P) { b1m::launch<NW, 5, 1, 1>(o_part, lse_part, c, rw, seq_lens, 0, qkv, v_scale, out, h, e, 1, (int)lr); return true; }
  return false;
}
"""

_LV1LR1_EXT = []
LV1LR1_MINK = (20000, 12000)


def _Lv1lr1_ext():
    if not _LV1LR1_EXT:
        ext = None
        try:
            import hashlib
            import tempfile
            from torch.utils.cpp_extension import load_inline
            cuda = _Lv1lr1_src()
            tag = hashlib.sha1((_LV1LR1_CPP + cuda).encode()).hexdigest()[:12]
            kw = dict(name=f"okc_Lv1lr1_{tag}", cpp_sources=_LV1LR1_CPP, cuda_sources=cuda, functions=["verify1_lr1", "merge_b1_lr1"],
                      verbose=False, extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"])
            for extra in ({}, {"build_directory": None}):
                try:
                    if "build_directory" in extra:
                        extra = {"build_directory": tempfile.mkdtemp(prefix="okc_Lv1lr1_")}
                    ext = load_inline(**kw, **extra)
                    break
                except Exception as e:
                    print(f"okc: (Lv1lr1) CUDA build failed ({type(e).__name__}: {str(e)[:300]})", flush=True)
        except Exception as e:
            print(f"okc: (Lv1lr1) source not derived ({type(e).__name__}: {str(e)[:300]})", flush=True)
        _LV1LR1_EXT.append(ext)
    return _LV1LR1_EXT[0]


def _Lv1lr1(data):
    cfg = data["config"]
    B, L, hq, hkv, d, page = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    qkv, pt, kc, vc = data["qkv"], data["page_table"], data["k_cache"], data["v_cache"]
    if not (B == 1 and 2 <= L <= 7 and not cfg["window"] and hkv == 2 and hq == 16 and d == 64 and (page == 1 or 4 <= page <= 64)
            and page & (page - 1) == 0 and pt.stride(1) == 1 and pt.dtype == torch.int32 and qkv.dtype == torch.bfloat16
            and kc.dtype == torch.float8_e4m3fn and vc.dtype == torch.float8_e4m3fn and kc.is_contiguous() and vc.is_contiguous()
            and data["seq_lens"].dtype == torch.int32 and data["cache_loc"].dtype == torch.int64
            and data["k_scale"].dtype == torch.float32 and data["v_scale"].dtype == torch.float32
            and pt.shape[1] * page >= max(LV1LR1_MINK[0] if L == 2 else LV1LR1_MINK[1], L)):
        return None
    qkv2 = qkv.reshape(L, -1)
    if qkv2.stride(1) != 1 or qkv2.stride(0) % 8 or qkv2.data_ptr() % 16:
        return None
    ext = _Lv1lr1_ext()
    if ext is None:
        return None
    dev = qkv.device
    ctas = int(TUNE_VERIFY["waves_b1"] * _num_sms(dev))
    rows = (hq // hkv) * 8
    o_part = torch.empty((ctas * hkv * rows, d), dtype=torch.float16, device=dev)
    lse_part = torch.empty((ctas * hkv * rows,), dtype=torch.float32, device=dev)
    meta = torch.empty((2,), dtype=torch.int32, device=dev)
    out = data["_out"] if "_out" in data else torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=dev)
    qk_scale = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    ext.verify1_lr1(qkv2, kc, vc, pt, data["seq_lens"], data["cache_loc"], data["k_scale"], data["v_scale"], o_part, lse_part,
                    page, ctas, qk_scale, hq, meta, L)
    if not ext.merge_b1_lr1(o_part, lse_part, ctas, hkv * rows, data["seq_lens"], qkv2, data["v_scale"], out, hq, RMS_EPS, L):
        raise RuntimeError("(mk_Lv1lr1) merge_b1_lr1: no merge for this many slices")
    return out


_LDPD_CPP = r"""#include <torch/extension.h>
void slide_decode_dp(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale,
torch::Tensor out, int64_t page, int64_t window, double qk_scale, int64_t hq, int64_t cfg);
std::vector<int64_t> slide_decode_clusters_dp();
"""


def _Ldpd_src():
    s = _SLIDE_CUDA
    t = s[:s.index("namespace sv {")]
    t = _q27_rep(t, "constexpr int D = 64, HKV = 2, G = 8;", "constexpr int D = 64, HKV = 16, G = 8;   // (mk_Ldpsdec) heads=dp: 16 KV heads, 1024-byte rows")
    t = _q27_rep(t, "void slide_decode(torch::Tensor qkv", "void slide_decode_dp(torch::Tensor qkv")
    a = s.index("// Co-resident clusters of each size this kernel can run")
    e = s.index("#undef DEC_CAP\n", a) + len("#undef DEC_CAP\n")
    return t + _q27_rep(s[a:e], "std::vector<int64_t> slide_decode_clusters() {", "std::vector<int64_t> slide_decode_clusters_dp() {")


_LDPD_EXT = {}
_LDPD_CAPS = {}


def _Ldpd_ext(theta):
    if theta not in _LDPD_EXT:
        ext = None
        try:
            import hashlib
            import tempfile
            from torch.utils.cpp_extension import load_inline
            dev = "cpu" if torch.cuda.is_current_stream_capturing() else "cuda"
            inv = (1.0 / (theta ** (torch.arange(0, 64, 2, device=dev).float() / 64))).tolist()
            cuda = _Ldpd_src().replace("__INVF__", ", ".join(float(x).hex() + "f" for x in inv))
            tag = hashlib.sha1((_LDPD_CPP + cuda).encode()).hexdigest()[:12]
            kw = dict(name=f"okc_Ldpsdec_{tag}", cpp_sources=_LDPD_CPP, cuda_sources=cuda, functions=["slide_decode_dp", "slide_decode_clusters_dp"],
                      verbose=False, extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"])
            for extra in ({}, {"build_directory": None}):
                try:
                    if "build_directory" in extra:
                        extra = {"build_directory": tempfile.mkdtemp(prefix="okc_Ldpsdec_")}
                    ext = load_inline(**kw, **extra)
                    break
                except Exception as e:
                    print(f"okc: (Ldpsdec) CUDA build failed ({type(e).__name__}: {str(e)[:300]})", flush=True)
        except Exception as e:
            print(f"okc: (Ldpsdec) source not derived ({type(e).__name__}: {str(e)[:300]})", flush=True)
        _LDPD_EXT[theta] = ext
    return _LDPD_EXT[theta]


def _Ldp_sdecode(data):
    cfg = data["config"]
    B, L, hq, hkv, d, P, W = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"], cfg["window"]
    theta = cfg["rope_theta"]
    if not (L == 1 and W and theta and W - 1 <= 2048 and hq == 128 and hkv == 16 and d == 64 and P >= 1 and P & (P - 1) == 0
            and 1 <= B <= 8191):
        return None
    qkv, kc, vc, pt = data["qkv"], data["k_cache"], data["v_cache"], data["page_table"]
    if not (kc.is_contiguous() and vc.is_contiguous() and kc.dtype == torch.float8_e4m3fn and vc.dtype == torch.float8_e4m3fn
            and kc.shape == vc.shape and kc.shape[-2] * kc.shape[-1] == 1024 and qkv.dtype == torch.bfloat16 and pt.dtype == torch.int32
            and data["seq_lens"].dtype == torch.int32 and data["cache_loc"].dtype == torch.int64
            and data["k_scale"].dtype == torch.float32 and data["v_scale"].dtype == torch.float32):
        return None
    dext = _Ldpd_ext(theta)
    if dext is None:
        return None
    if theta not in _LDPD_CAPS:
        _LDPD_CAPS[theta] = list(dext.slide_decode_clusters_dp())
    vb = 8 * B
    c1v = 8 <= vb <= 17 if P == 1 else 16 <= vb <= 17
    mode = (0 if vb <= 7 else 6 if 8 <= vb <= (11 if P == 1 else 15) else 5 if c1v else 7 if 48 <= vb <= 62 else 8 if vb >= 63
            else 2 if vb == 32 or 46 <= vb <= 54 else 1)
    keep = list(_DEC_CL)
    _DEC_CL[:] = [_LDPD_CAPS[theta]]
    try:
        mode = _dec_fit(dext, vb, mode) if vb <= 128 else _slide129_mode(dext, vb)
    finally:
        _DEC_CL[:] = keep
    qkv2 = qkv.reshape(B * L, -1)
    if qkv2.stride(1) != 1 or qkv2.stride(0) % 8:
        qkv2 = qkv2.contiguous()
    if pt.stride(1) != 1:
        pt = pt.contiguous()
    out = data["_out"] if "_out" in data else torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=qkv.device)
    qk_scale = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    dext.slide_decode_dp(qkv2, kc, vc, pt, data["seq_lens"], data["cache_loc"], data["k_scale"], data["v_scale"], out, P, W,
                         qk_scale, hq, mode)
    return out


def _Lq8vq_ent(s):
    R = _q27_rep
    for f in ("verify_full_q16", "verify_full_q16z"):
        s = R(s, f'  TORCH_CHECK(L >= 9 && L <= 256 && qkv.size(0) == nreal * L, "{f}: the block\'s own rows (in place)");',
              f'  TORCH_CHECK(L >= 8 && L <= 256 && qkv.size(0) == nreal * L, "{f}: the block\'s own rows (in place)");   // (mk_Lq8vq) L 8 too')
    return s


def _Lq16_src():
    s = _VERIFY_CUDA
    R = _q27_rep
    top = s[:s.index("namespace {\n")]
    a = s.index("namespace {\n")
    e = s.index("}  // namespace\n", a) + len("}  // namespace\n")
    K = s[a:e]
    K = R(K, "  int pdl;                                     // (mk_Lvwspdl) launched behind the table expansion: the producer waits for it\n};",
          "  int pdl;                                     // (mk_Lvwspdl) launched behind the table expansion: the producer waits for it\n"
          "  int ptn;                                     // (mk_Lq16) the real requests: virtual request v reads table row v % ptn\n"
          "  int lr16;                                    // (mk_Lq16ip) the block's tokens L (9-16)\n};\n"
          "// (mk_Lq16ip) virtual request q's token t: row q % B of the block, from token (q >= B) (L - 8)\n"
          "#define Q16R(q, t) ((int64_t)((q) % p.ptn) * p.lr16 + min(8 * ((q) / p.ptn), p.lr16 - 8) + (t))   // (mk_Lq64) chunk q / B")
    K = R(K, '"l"(p.qkv + (int64_t)((zlo + b / NKP) * L + (tid >> 1)) * p.qkv_stride + (2 * (b % NKP) + (tid & 1)) * G * D),',
          '"l"(p.qkv + Q16R(zlo + b / NKP, tid >> 1) * p.qkv_stride + (2 * (b % NKP) + (tid & 1)) * G * D),   // (mk_Lq16ip) in place')
    K = R(K, "const __nv_bfloat16* krow = p.qkv + (int64_t)((zlo + b / NKP) * L + ntok) * p.qkv_stride",
          "const __nv_bfloat16* krow = p.qkv + Q16R(zlo + b / NKP, ntok) * p.qkv_stride")
    K = R(K, "ncrow = p.cache_loc[(zlo + b / NKP) * L + ntok];", "ncrow = p.cache_loc[Q16R(zlo + b / NKP, ntok)];")
    K = R(K, "const int* ptb = p.pt + (int64_t)((ZG ? zlds(sb + OFF_Z + 8) : 0) + b / NKP) * p.pt_stride;",
          "const int* ptb = p.pt + (int64_t)(((ZG ? zlds(sb + OFF_Z + 8) : 0) + b / NKP) % p.ptn) * p.pt_stride;   // (mk_Lq16) row v % B")
    m0 = s.index("namespace vm {")
    M = R(s[m0:s.index("\nnamespace b1m {", m0)], "void verify_merge(torch::Tensor o_part", "void verify_merge_impl(torch::Tensor o_part")
    M = "// (mk_Lq16ip) virtual request q's token t, as Q16R\n#define Q16M(q, t) ((int64_t)((q) % q16b) * q16l + min(8 * ((q) / q16b), q16l - 8) + (t))   // (mk_Lq64) chunk q / B\n" + M
    M = R(M, "    const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out, int hq, float eps, int npass) {",
          "    const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out, int hq, float eps, int npass, int q16b, int q16l) {", 3)
    M = R(M, "  const int tok = (b / NKP) * L + r / G, qh = HKV * G * (b % NKP) + h * G + r % G;   // (mk_Ldpv) the real row and head",
          "  const int tq16 = r / G;                       // (mk_Lq16ip) the chunk's token; chunk 1 skips the rows chunk 0 holds\n"
          "  const bool q16ok = min(8 * ((b / NKP) / q16b), q16l - 8) + tq16 >= 8 * ((b / NKP) / q16b);   // (mk_Lq64) rows no earlier chunk holds\n"
          "  const int tok = (int)Q16M(b / NKP, tq16), qh = HKV * G * (b % NKP) + h * G + r % G;   // (mk_Ldpv) the real row and head", 2)
    M = R(M, "  const int tok = b * L + r / G, qh = h * G + r % G;",
          "  const int tq16 = r / G;                       // (mk_Lq16ip)\n  const bool q16ok = min(8 * (b / q16b), q16l - 8) + tq16 >= 8 * (b / q16b);   // (mk_Lq64)\n"
          "  const int tok = (int)Q16M(b, tq16), qh = h * G + r % G;")
    M = R(M, "if (real) *reinterpret_cast<uint4*>(out + (int64_t)tok * (hq * D)", "if (real && q16ok) *reinterpret_cast<uint4*>(out + (int64_t)tok * (hq * D)")
    M = R(M, "if (real && sg == 0) *reinterpret_cast<uint4*>(out + (int64_t)tok * (hq * D)", "if (real && q16ok && sg == 0) *reinterpret_cast<uint4*>(out + (int64_t)tok * (hq * D)")
    M = R(M, "if (real && lane < 8) *reinterpret_cast<uint4*>(out + (int64_t)tok * (hq * D)", "if (real && q16ok && lane < 8) *reinterpret_cast<uint4*>(out + (int64_t)tok * (hq * D)")
    M = R(M, "                  torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps) {",
          "                  torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t q16b, int64_t q16l) {")
    M = R(M, "(int)hq, (float)eps, npass);", "(int)hq, (float)eps, npass, (int)q16b, (int)q16l);")
    v3 = M.index("namespace vm3 {")
    MV = R(M[:v3], "  int* vc_ = g_vcnt;", "  int zq0 = 0;                                  // (mk_Lq16z) ZG: the chunk's first virtual request\n  int* vc_ = g_vcnt;")
    MV = R(MV, "    seq_lens += zlo; qkv += (int64_t)zlo * L * qkv_stride; out += (int64_t)zlo * L * hq * D;",
           "    seq_lens += zlo; zq0 = zlo;                  // (mk_Lq16z) in place: rows by the global virtual request (Q16M)")
    MV = R(MV, "  const bool q16ok = min(8 * ((b / NKP) / q16b), q16l - 8) + tq16 >= 8 * ((b / NKP) / q16b);",
           "  const bool q16ok = min(8 * ((zq0 + b / NKP) / q16b), q16l - 8) + tq16 >= 8 * ((zq0 + b / NKP) / q16b);   // (mk_Lq16z)")
    MV = R(MV, "  const int tok = (int)Q16M(b / NKP, tq16),", "  const int tok = (int)Q16M(zq0 + b / NKP, tq16),   /* (mk_Lq16z) */")
    M = MV + M[v3:]
    return _Lvc2s_post(_Lq8vq_ent(top + "namespace vq16 {\n" + K + _LQ16_STORE + M + "}  // namespace vq16\n" + _LQ16_ENT))


_LQ16_STORE = r"""
// (mk_Lq16) tokens 0 .. L-9 of request b's block (the second chunk's cached keys), stored with verify_ws's own new-key
// arithmetic (its prologue's, copied: thread = (token n, head hh, eighth e8) of 8 x 2 x 8, 8 dims each), and the 2B
// virtual lengths seq_lens[b] + c (L - 8). No early return: the row sums' full-warp shuffles need every lane.
__global__ void __launch_bounds__(NT) q16_store_kernel(const __nv_bfloat16* __restrict__ qkv, int64_t qkv_stride,
    const int64_t* __restrict__ cache_loc, uint8_t* kc, uint8_t* vc, const float* __restrict__ k_scale_p,
    const float* __restrict__ v_scale_p, const int* __restrict__ seq_lens, int* __restrict__ vlens, int hq, int L, int B) {
  const int b = blockIdx.x, tid = threadIdx.x;
  if (blockIdx.y == 0 && tid < (L + 7) / 8) vlens[tid * B + b] = seq_lens[b] + min(8 * tid, L - 8);   // (mk_Lq64) n chunks
  const int ne8 = tid & 7, nhh = (tid >> 3) & 1, ntok = 8 * blockIdx.y + (tid >> 4);   // (mk_Lq64) token group y
  const bool real = ntok < L - 8;
  const float k_scale = *k_scale_p, v_scale = *v_scale_p;
  uint4 nkk = make_uint4(0, 0, 0, 0), nvv = make_uint4(0, 0, 0, 0);
  int64_t ncrow = 0;
  if (real) {
    const __nv_bfloat16* krow = qkv + (int64_t)(b * L + ntok) * qkv_stride + (hq + nhh) * D + ne8 * 8;
    nkk = *reinterpret_cast<const uint4*>(krow);
    nvv = *reinterpret_cast<const uint4*>(krow + HKV * D);
    ncrow = cache_loc[b * L + ntok];
  }
  const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&nkk);
  const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&nvv);
  float ss = 0.f;
#pragma unroll
  for (int e2 = 0; e2 < 4; ++e2) { const float2 f = __bfloat1622float2(k2[e2]); ss += f.x * f.x + f.y * f.y; }
  ss += __shfl_xor_sync(0xffffffff, ss, 1);
  ss += __shfl_xor_sync(0xffffffff, ss, 2);
  ss += __shfl_xor_sync(0xffffffff, ss, 4);
  const float kr = rsqrtf(ss / D + 1e-5f) / k_scale, vi = 1.f / v_scale;
  uint32_t nkq[2], nvq[2];
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const float2 a0 = __bfloat1622float2(k2[2 * c]), a1 = __bfloat1622float2(k2[2 * c + 1]);
    const float2 b0 = __bfloat1622float2(v2[2 * c]), b1 = __bfloat1622float2(v2[2 * c + 1]);
    nkq[c] = f32x2_to_e4m3x2(a0.x * kr, a0.y * kr) | (f32x2_to_e4m3x2(a1.x * kr, a1.y * kr) << 16);
    nvq[c] = f32x2_to_e4m3x2(b0.x * vi, b0.y * vi) | (f32x2_to_e4m3x2(b1.x * vi, b1.y * vi) << 16);
  }
  if (real) {
    const int byte = nhh * D + ne8 * 8;
    *reinterpret_cast<uint2*>(kc + ncrow * ROWB + byte) = make_uint2(nkq[0], nkq[1]);
    *reinterpret_cast<uint2*>(vc + ncrow * ROWB + byte) = make_uint2(nvq[0], nvq[1]);
  }
}
"""

_LQ16_CPP = r"""#include <torch/extension.h>
void q16_store(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale,
torch::Tensor v_scale, torch::Tensor seq_lens, torch::Tensor vlens, int64_t hq, int64_t L);
void verify_full_q16(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor vlens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta,
int64_t nreal, int64_t L, torch::Tensor out, double eps);
void verify_merge_q16(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor seq_lens, int64_t ctas, torch::Tensor qkv,
torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t q16b, int64_t q16l);
void verify_full_q16z(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor vlens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta,
int64_t nreal, int64_t L, torch::Tensor out, double eps);
void verify_merge_q16z(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor vlens, int64_t ctas, torch::Tensor qkv,
torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t q16b, int64_t q16l);
"""

_LQ16_ENT = r"""
// (mk_Lq16 v2) this module's verify_merge: its merges poll this module's counters, which its verify_ws counts.
void verify_merge_q16(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor seq_lens, int64_t ctas, torch::Tensor qkv,
                      torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t q16b, int64_t q16l) {
  vq16::verify_merge_impl(o_part, lse_part, seq_lens, ctas, qkv, v_scale, out, hq, eps, q16b, q16l);   // (mk_Lq16ip) in place
}
// (mk_Lq16) the store of tokens 0 .. L-9 and the 2B virtual lengths; then one verify_ws call over the 2B packed virtual
// requests, virtual request v on table row v % B (verify_full's batched instances, PDL off).
void q16_store(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale,
               torch::Tensor v_scale, torch::Tensor seq_lens, torch::Tensor vlens, int64_t hq, int64_t L) {
  using namespace vq16;
  const int B = (int)seq_lens.size(0);
  TORCH_CHECK(L >= 9 && L <= 256 && qkv.size(0) == B * L && vlens.size(0) == (L + 7) / 8 * B, "q16_store: blocks of 9-256 tokens");
  q16_store_kernel<<<dim3(B, (unsigned)((L - 8 + 7) / 8)), NT, 0, at::cuda::getCurrentCUDAStream()>>>(   // (mk_Lq64)
      reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), qkv.stride(0), cache_loc.data_ptr<int64_t>(),
      reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()), k_scale.data_ptr<float>(),
      v_scale.data_ptr<float>(), seq_lens.data_ptr<int>(), vlens.data_ptr<int>(), (int)hq, (int)L, B);
}
void verify_full_q16(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor vlens,
                     torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
                     torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta,
                     int64_t nreal, int64_t L) {
  using namespace vq16;
  static bool attr = false;
  if (!attr) {
    void* fs[10] = {(void*)verify_ws_kernel<0, 1>, (void*)verify_ws_kernel<0, 1, 0, 0, 1>, (void*)verify_ws_kernel<0, 1, 0, 0, 1, 1>,
                   (void*)verify_ws_kernel<0, 1, 1>, (void*)verify_ws_kernel<0, 1, 1, 0, 1>, (void*)verify_ws_kernel<0, 1, 1, 0, 1, 1>,
                   (void*)verify_ws_kernel<0, 1, 0, 0, 1, 0, 1, 0, 1>, (void*)verify_ws_kernel<0, 1, 0, 0, 1, 1, 1, 0, 1>,   // (mk_Lq16a64)
                   (void*)verify_ws_kernel<0, 1, 1, 0, 1, 0, 1, 0, 1>, (void*)verify_ws_kernel<0, 1, 1, 0, 1, 1, 1, 0, 1>};
    for (void* f : fs) cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);
    attr = true;
  }
  Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = qkv.stride(0);
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = pt.data_ptr<int>();
  p.pt_stride = pt.stride(0);
  p.seq_lens = vlens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  TORCH_CHECK(o_part.scalar_type() == at::kHalf, "verify_full_q16: FP16 partials");
  p.o_part = reinterpret_cast<__half*>(o_part.data_ptr());
  p.lse_part = lse_part.data_ptr<float>();
  p.page_shift = 31 - __builtin_clz((unsigned)page);
  p.ptw = (int)(pt.size(1) << p.page_shift);
  p.rowb = 128;
  p.split = 0; p.qk_scale = (float)qk_scale; p.hq = (int)hq;
  p.num_splits = (int)vlens.size(0);
  p.meta = meta.data_ptr<int>();
  p.pdl = 0;
  p.ptn = (int)nreal;
  p.lr16 = (int)L;                             // (mk_Lq16ip) rows in place: b L + c (L - 8) + t
  TORCH_CHECK(L >= 9 && L <= 256 && qkv.size(0) == nreal * L, "verify_full_q16: the block's own rows (in place)");
  TORCH_CHECK(p.num_splits >= 2 && p.num_splits <= 64 && p.num_splits == (L + 7) / 8 * nreal && pt.size(0) == nreal,   // (mk_Lq64; mk_Lq16b1: one request's 3-8)
              "verify_full_q16: 2B virtual requests of B = 2-32");
  TORCH_CHECK(kc.numel() < ((int64_t)1 << 38), "verify_full_q16: caches under 256 GiB");
  const bool a64 = kc.numel() > ((int64_t)1 << 32);   // (mk_Lq16a64) past 4 GiB: 64-bit row offsets
  dim3 grid((unsigned)num_splits);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const bool pt4 = p.page_shift == 0 && (p.pt_stride & 3) == 0 && (reinterpret_cast<uintptr_t>(p.pt) & 15) == 0;
  if (a64) {                                     // (mk_Lq16a64) verify_full's A64 instances
    if (p.page_shift == 0) {
      if (p.num_splits > 32) verify_ws_kernel<0, 1, 1, 0, 1, 0, 1, 0, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p);
      else verify_ws_kernel<0, 1, 0, 0, 1, 0, 1, 0, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p);
    } else if (p.page_shift >= 2 && p.page_shift <= 6) {
      if (p.num_splits > 32) verify_ws_kernel<0, 1, 1, 0, 1, 1, 1, 0, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p);
      else verify_ws_kernel<0, 1, 0, 0, 1, 1, 1, 0, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p);
    } else TORCH_CHECK(false, "verify_full_q16: pages of 1 or 4..64 rows");
  } else if (p.num_splits > 32) {
    if (pt4) verify_ws_kernel<0, 1, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p);
    else if (p.page_shift == 0) verify_ws_kernel<0, 1, 1, 0, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p);
    else if (p.page_shift >= 2 && p.page_shift <= 6) verify_ws_kernel<0, 1, 1, 0, 1, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p);
    else TORCH_CHECK(false, "verify_full_q16: pages of 1 or 4..64 rows");
  } else {
    if (pt4) verify_ws_kernel<0, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p);
    else if (p.page_shift == 0) verify_ws_kernel<0, 1, 0, 0, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p);
    else if (p.page_shift >= 2 && p.page_shift <= 6) verify_ws_kernel<0, 1, 0, 0, 1, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p);
    else TORCH_CHECK(false, "verify_full_q16: pages of 1 or 4..64 rows");
  }
}
// (mk_Lq16z) 65-2048 virtual requests as one z-grid call (verify_fullz's form at NKP 1): verify_ws's near-equal chunks of
// <= 64 virtual requests in one launch, the call's CTAs dealt to the chunks by their units (zsplit), each chunk's rows in
// place by the global virtual request (Q16R); then one merge launch (grid y = the chunk; Q16M of the global request).
void verify_full_q16z(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor vlens,
                      torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
                      torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta,
                      int64_t nreal, int64_t L) {
  using namespace vq16;
  static bool attr = false;
  if (!attr) {
    void* fs[5] = {(void*)verify_ws_kernel<0, 1, 1, 0, 0, 0, 1, 1>, (void*)verify_ws_kernel<0, 1, 1, 0, 1, 0, 1, 1>,
                   (void*)verify_ws_kernel<0, 1, 1, 0, 1, 1, 1, 1>, (void*)verify_ws_kernel<0, 1, 1, 0, 1, 0, 1, 1, 1>,
                   (void*)verify_ws_kernel<0, 1, 1, 0, 1, 1, 1, 1, 1>};
    for (void* f : fs) cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);
    attr = true;
  }
  Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = qkv.stride(0);
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = pt.data_ptr<int>();
  p.pt_stride = pt.stride(0);
  p.seq_lens = vlens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  TORCH_CHECK(o_part.scalar_type() == at::kHalf, "verify_full_q16z: FP16 partials");
  p.o_part = reinterpret_cast<__half*>(o_part.data_ptr());
  p.lse_part = lse_part.data_ptr<float>();
  p.page_shift = 31 - __builtin_clz((unsigned)page);
  TORCH_CHECK(p.page_shift == 0 || (p.page_shift >= 2 && p.page_shift <= 6), "verify_full_q16z: pages of 1 or 4..64 rows");
  p.ptw = (int)(pt.size(1) << p.page_shift);
  p.rowb = 128;
  p.split = 0; p.qk_scale = (float)qk_scale; p.hq = (int)hq;
  p.num_splits = (int)vlens.size(0);            // the call's virtual requests: each chunk works out its own
  p.meta = meta.data_ptr<int>();
  p.pdl = 0;
  p.ptn = (int)nreal;
  p.lr16 = (int)L;
  TORCH_CHECK(L >= 9 && L <= 256 && qkv.size(0) == nreal * L, "verify_full_q16z: the block's own rows (in place)");
  TORCH_CHECK(p.num_splits >= 65 && p.num_splits <= 2048 && p.num_splits == (L + 7) / 8 * nreal && pt.size(0) == nreal,
              "verify_full_q16z: 65-2048 virtual requests");
  TORCH_CHECK(num_splits >= (p.num_splits + 63) / 64, "verify_full_q16z: a CTA a chunk at least");
  TORCH_CHECK(kc.numel() < ((int64_t)1 << 38), "verify_full_q16z: caches under 256 GiB");
  const bool a64 = kc.numel() > ((int64_t)1 << 32);   // (mk_Lq16a64's rule) past 4 GiB: 64-bit row offsets
  dim3 grid((unsigned)num_splits);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (a64 && p.page_shift == 0) verify_ws_kernel<0, 1, 1, 0, 1, 0, 1, 1, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p);
  else if (a64) verify_ws_kernel<0, 1, 1, 0, 1, 1, 1, 1, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p);
  else if (p.page_shift == 0 && (p.pt_stride & 3) == 0 && (reinterpret_cast<uintptr_t>(p.pt) & 15) == 0)
    verify_ws_kernel<0, 1, 1, 0, 0, 0, 1, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p);
  else if (p.page_shift == 0) verify_ws_kernel<0, 1, 1, 0, 1, 0, 1, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p);   // any stride
  else verify_ws_kernel<0, 1, 1, 0, 1, 1, 1, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p);   // pages of 4..64 rows
}
void verify_merge_q16z(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor vlens, int64_t ctas, torch::Tensor qkv,
                       torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t q16b, int64_t q16l) {
  using namespace vq16;
  const int nr = (int)vlens.size(0), nz = (nr + 63) / 64, maxv = (nr + nz - 1) / nz;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(maxv * vm::HKV * (vm::R / vm::RPC)), (unsigned)nz, 1);
  cfg.blockDim = dim3(vm::NT, 1, 1);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, vm::merge_kernel<1, 1, 1>, reinterpret_cast<const __half*>(o_part.data_ptr()), lse_part.data_ptr<float>(),
                     vlens.data_ptr<int>(), nr, (int)ctas, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
                     (int64_t)qkv.stride(0), v_scale.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                     (int)hq, (float)eps, 1, (int)q16b, (int)q16l);
}
"""

_LQ16_EXT = []


def _Lq16_ext():
    if not _LQ16_EXT:
        ext = None
        try:
            import hashlib
            import tempfile
            from torch.utils.cpp_extension import load_inline
            cuda = _Lq16vm_edit(_Lq16_src())
            tag = hashlib.sha1((_LQ16_CPP + cuda).encode()).hexdigest()[:12]
            kw = dict(name=f"okc_Lq16_{tag}", cpp_sources=_LQ16_CPP, cuda_sources=cuda, functions=["q16_store", "verify_full_q16", "verify_merge_q16", "verify_full_q16z", "verify_merge_q16z"],
                      verbose=False, extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"])
            for extra in ({}, {"build_directory": None}):
                try:
                    if "build_directory" in extra:
                        extra = {"build_directory": tempfile.mkdtemp(prefix="okc_Lq16_")}
                    ext = load_inline(**kw, **extra)
                    break
                except Exception as e:
                    print(f"okc: (Lq16) CUDA build failed ({type(e).__name__}: {str(e)[:300]})", flush=True)
        except Exception as e:
            print(f"okc: (Lq16) source not derived ({type(e).__name__}: {str(e)[:300]})", flush=True)
        _LQ16_EXT.append(ext)
    return _LQ16_EXT[0]


def _Lgroup(data, fn, per):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    ng = -(-B // per)
    qkv = data["qkv"].reshape(B, L, -1)
    out = data["_out"] if "_out" in data else torch.empty((B, L, cfg["num_q_heads"] * cfg["head_dim"]), dtype=torch.bfloat16,
                                                           device=qkv.device)
    for g in range(ng):
        lo, hi = B * g // ng, B * (g + 1) // ng
        sd = {k: v for k, v in data.items() if k not in ("_out", "scheduler_metadata", "cu_seqlens_q")}
        sd.update(config={**cfg, "batch": hi - lo}, qkv=qkv[lo:hi], seq_lens=data["seq_lens"][lo:hi],
                  cache_loc=data["cache_loc"][lo * L:hi * L], page_table=data["page_table"][lo:hi], _out=out[lo:hi])
        if "positions" in data:
            sd["positions"] = data["positions"][lo * L:hi * L]
        if "cache_seqlens" in data:
            sd["cache_seqlens"] = data["cache_seqlens"][lo:hi]
        r = fn(sd)
        if r is None:
            if g:
                raise RuntimeError("(mk_Lq16grp) a later group declined")
            return None
        if r.data_ptr() != out[lo:hi].data_ptr():
            out[lo:hi].copy_(r.reshape(hi - lo, L, -1))
    return out


_LQ8VQ_B = 192


def _Lq16_full(data):
    cfg = data["config"]
    B, L, hq, hkv, d, page = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    kc, vc, pt = data["k_cache"], data["v_cache"], data["page_table"]
    if -(-L // 8) * B > 2048 and (9 <= L <= 256 or L == 8 and B >= _LQ8VQ_B) and not cfg["window"] and hkv == 2 and hq == 16 and B >= 2:
        return _Lgroup(data, _Lq16_full, 2048 // -(-L // 8))
    if not ((9 <= L <= 256 or L == 8 and B >= _LQ8VQ_B) and not cfg["window"] and hkv == 2 and hq == 16 and d == 64 and (2 <= B or L >= 17 or (pt.shape[1] * page >= 45000 and not (page == 1 and 78000 <= pt.shape[1] < 115000)))
            and -(-L // 8) * B <= 2048
            and (page == 1 or 4 <= page <= 64) and page & (page - 1) == 0 and pt.dtype == torch.int32
            and kc.dtype == torch.float8_e4m3fn and vc.dtype == torch.float8_e4m3fn and kc.is_contiguous() and vc.is_contiguous()
            and kc.numel() < (1 << 38) and data["qkv"].dtype == torch.bfloat16 and data["seq_lens"].dtype == torch.int32
            and data["cache_loc"].dtype == torch.int64 and data["k_scale"].dtype == torch.float32
            and data["v_scale"].dtype == torch.float32):
        return None
    if L <= 16 and B * pt.shape[1] * page < (40000 if B <= 3 else 20000 if B <= 7 else 0):
        return None
    vext = _verify_ext()
    ext = _Lq16_ext() if vext is not None else None
    if ext is None:
        return None
    if pt.stride(1) != 1:
        pt = pt.contiguous()
    qkv = data["qkv"].reshape(B, L, -1)
    if not qkv.is_contiguous():
        qkv = qkv.contiguous()
    W = qkv.shape[2]
    dev = qkv.device
    R = hq * d
    loc = data["cache_loc"].reshape(-1).contiguous()
    nb = -(-L // 8) * B
    q2 = qkv.view(B * L, W)
    vlens = torch.empty((nb,), dtype=torch.int32, device=dev)
    if L == 8:
        vlens = data["seq_lens"]
    else:
        ext.q16_store(q2, loc, kc, vc, data["k_scale"], data["v_scale"], data["seq_lens"], vlens, hq, L)
    t = TUNE_VERIFY
    bk1 = nb * pt.shape[1] * page
    one = (nb == 2 and bk1 <= 220000) or (nb == 3 and bk1 <= 140000) or (nb == 4 and bk1 <= 100000)
    ctas = int((t["waves_b1"] if one else t["waves"]) * _num_sms(dev))
    rows = (hq // hkv) * 8
    slots = ctas + (64 * -(-nb // 64) if nb > 64 else nb)
    o_part = torch.empty((slots * hkv * rows, d), dtype=torch.float16, device=dev)
    lse_part = torch.empty((slots * hkv * rows,), dtype=torch.float32, device=dev)
    meta = torch.empty((2 * nb,), dtype=torch.int32, device=dev)
    qk_scale = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    out = data["_out"] if "_out" in data else torch.empty((B, L, R), dtype=torch.bfloat16, device=dev)
    inside = 4 * nb >= 3 * ctas
    tgt = out
    if inside and not out.is_contiguous():
        out = torch.empty((B, L, R), dtype=torch.bfloat16, device=dev)
    o_arg = out if inside else _Lq16vm_empty(dev)
    if nb > 64:
        ext.verify_full_q16z(q2, kc, vc, pt, vlens, loc, data["k_scale"], data["v_scale"], o_part, lse_part, page, ctas,
                             qk_scale, hq, meta, B, L, o_arg, RMS_EPS)
        if not inside:
            ext.verify_merge_q16z(o_part, lse_part, vlens, ctas, q2, data["v_scale"], out, hq, RMS_EPS, B, L)
    else:
        ext.verify_full_q16(q2, kc, vc, pt, vlens, loc, data["k_scale"], data["v_scale"], o_part, lse_part, page, ctas,
                            qk_scale, hq, meta, B, L, o_arg, RMS_EPS)
        if not inside:
            ext.verify_merge_q16(o_part, lse_part, vlens, ctas, q2, data["v_scale"], out, hq, RMS_EPS, B, L)
    if tgt is not out:
        tgt.copy_(out)
    return tgt


def _Llr7_src():
    R = _q27_rep
    s = _Lq16_src()
    s = s[:s.index("}  // namespace vq16\n") + len("}  // namespace vq16\n")].replace("vq16", "vlr7")
    s = R(s, "#define Q16R(q, t) ((int64_t)((q) % p.ptn) * p.lr16 + min(8 * ((q) / p.ptn), p.lr16 - 8) + (t))   // (mk_Lq64) chunk q / B",
          "#define Q16R(q, t) ((int64_t)((q) % p.ptn) * p.lr16 + min((int)(t), p.lr16 - 1))   // (mk_Lwslr) request q's token min(t, L - 1)")
    s = R(s, "#define Q16M(q, t) ((int64_t)((q) % q16b) * q16l + min(8 * ((q) / q16b), q16l - 8) + (t))   // (mk_Lq64) chunk q / B",
          "#define Q16M(q, t) ((int64_t)((q) % q16b) * q16l + min((int)(t), q16l - 1))   // (mk_Lwslr) request q's token min(t, L - 1)")
    for old in ("  const bool q16ok = min(8 * ((zq0 + b / NKP) / q16b), q16l - 8) + tq16 >= 8 * ((zq0 + b / NKP) / q16b);",
                "  const bool q16ok = min(8 * ((b / NKP) / q16b), q16l - 8) + tq16 >= 8 * ((b / NKP) / q16b);",
                "  const bool q16ok = min(8 * (b / q16b), q16l - 8) + tq16 >= 8 * (b / q16b);"):
        s = R(s, old, "  const bool q16ok = tq16 < q16l;               // (mk_Lwslr) the block's rows t < L only;")
    e = _LQ16_ENT.replace("vq16", "vlr7").replace("verify_full_q16", "verify_full_lr7").replace("verify_merge_q16", "verify_merge_lr7")
    e = R(e, "  TORCH_CHECK(L >= 9 && L <= 256 && qkv.size(0) == nreal * L,", "  TORCH_CHECK(L >= 2 && L <= 7 && qkv.size(0) == nreal * L,", 2)
    assert e.count("  TORCH_CHECK(p.num_splits >= 2 && p.num_splits <= 64 && p.num_splits == (L + 7) / 8 * nreal") == 1
    v = _VERIFY_CUDA
    d = v[v.index("void verify_full_dp(torch::Tensor qkv"):v.index("// (mk_Lvz) tp8 full verify of 65-2048 requests as one z-grid call")]
    for f in ("verify_full_dp", "verify_merge_dp", "verify_full_dpz", "verify_merge_dpz"):
        d = R(d, f"void {f}(", f"void {f}_lr7(")
    d = R(d, "torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta) {\n",
          "torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta, int64_t L) {\n"
          "  using namespace vlr7;\n", 2)
    d = R(d, "  p.pdl = 0;\n", "  p.pdl = 0;\n  p.ptn = (int)seq_lens.size(0);                // (mk_Lwslr) rows in place: b L + min(t, L - 1)\n"
          "  p.lr16 = (int)L;\n  TORCH_CHECK(L >= 2 && L <= 7 && qkv.size(0) == p.ptn * L, \"(mk_Lwslr) dp: the block's own rows\");\n", 2)
    d = R(d, "torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps) {\n",
          "torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t L) {\n  using namespace vlr7;\n", 2)
    d = R(d, "(int)hq, (float)eps, npass);", "(int)hq, (float)eps, npass, (int)seq_lens.size(0), (int)L);   // (mk_Lwslr)")
    d = R(d, "(int)hq, (float)eps, 1);", "(int)hq, (float)eps, 1, (int)seq_lens.size(0), (int)L);   // (mk_Lwslr)")
    return _Lvc2s_post(s + e + "\n" + d)


_LLR7_CPP = r"""#include <torch/extension.h>
void verify_full_lr7(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor vlens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta,
int64_t nreal, int64_t L);
void verify_merge_lr7(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor seq_lens, int64_t ctas, torch::Tensor qkv,
torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t q16b, int64_t q16l);
void verify_full_lr7z(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor vlens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta,
int64_t nreal, int64_t L);
void verify_merge_lr7z(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor vlens, int64_t ctas, torch::Tensor qkv,
torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t q16b, int64_t q16l);
void verify_full_dp_lr7(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta,
int64_t L);
void verify_merge_dp_lr7(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor seq_lens, int64_t ctas, torch::Tensor qkv,
torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t L);
void verify_full_dpz_lr7(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta,
int64_t L);
void verify_merge_dpz_lr7(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor seq_lens, int64_t ctas, torch::Tensor qkv,
torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t L);
"""

_LLR7_EXT = []


def _Llr7_ext():
    if not _LLR7_EXT:
        ext = None
        try:
            import hashlib
            import tempfile
            from torch.utils.cpp_extension import load_inline
            cuda = _Llr7_src()
            tag = hashlib.sha1((_LLR7_CPP + cuda).encode()).hexdigest()[:12]
            kw = dict(name=f"okc_Llr7_{tag}", cpp_sources=_LLR7_CPP, cuda_sources=cuda, functions=["verify_full_lr7", "verify_merge_lr7", "verify_full_lr7z", "verify_merge_lr7z", "verify_full_dp_lr7", "verify_merge_dp_lr7", "verify_full_dpz_lr7", "verify_merge_dpz_lr7"],
                      verbose=False, extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"])
            for extra in ({}, {"build_directory": None}):
                try:
                    if "build_directory" in extra:
                        extra = {"build_directory": tempfile.mkdtemp(prefix="okc_Llr7_")}
                    ext = load_inline(**kw, **extra)
                    break
                except Exception as e:
                    print(f"okc: (Llr7) CUDA build failed ({type(e).__name__}: {str(e)[:300]})", flush=True)
        except Exception as e:
            print(f"okc: (Llr7) source not derived ({type(e).__name__}: {str(e)[:300]})", flush=True)
        _LLR7_EXT.append(ext)
    return _LLR7_EXT[0]


def _Llr7(data):
    cfg = data["config"]
    B, L, hq, hkv, d, page = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    kc, vc, pt = data["k_cache"], data["v_cache"], data["page_table"]
    dp = hkv == 16 and hq == 128
    if not (2 <= L <= 7 and not cfg["window"] and d == 64 and ((hkv == 2 and hq == 16 and 2 <= B < 512) or (dp and 1 <= B <= 256))
            and (page == 1 or 4 <= page <= 64) and page & (page - 1) == 0 and pt.dtype == torch.int32
            and kc.dtype == torch.float8_e4m3fn and vc.dtype == torch.float8_e4m3fn and kc.is_contiguous() and vc.is_contiguous()
            and kc.numel() < (1 << 38) and data["qkv"].dtype == torch.bfloat16 and data["seq_lens"].dtype == torch.int32
            and data["cache_loc"].dtype == torch.int64 and data["k_scale"].dtype == torch.float32
            and data["v_scale"].dtype == torch.float32):
        return None
    vext = _verify_ext()
    ext = _Llr7_ext() if vext is not None else None
    if ext is None:
        return None
    if pt.stride(1) != 1:
        pt = pt.contiguous()
    qkv = data["qkv"].reshape(B, L, -1)
    if not qkv.is_contiguous():
        qkv = qkv.contiguous()
    dev = qkv.device
    q2 = qkv.view(B * L, qkv.shape[2])
    loc = data["cache_loc"].reshape(-1).contiguous()
    sl = data["seq_lens"]
    ks, vs = data["k_scale"], data["v_scale"]
    out = data["_out"] if "_out" in data else torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=dev)
    qk_scale = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    t = TUNE_VERIFY
    rows = 8 * 8
    if dp:
        ctas = int(t["waves"] * _num_sms(dev))
        nv = 64 * -(-B // 8) if B > 8 else 8 * B
        o_part = torch.empty(((ctas + nv) * 2 * rows, d), dtype=torch.float16, device=dev)
        lse_part = torch.empty(((ctas + nv) * 2 * rows,), dtype=torch.float32, device=dev)
        meta = torch.empty((2 if B > 8 else 2 * nv,), dtype=torch.int32, device=dev)
        if B > 8:
            ext.verify_full_dpz_lr7(q2, kc, vc, pt, sl, loc, ks, vs, o_part, lse_part, page, ctas, qk_scale, hq, meta, L)
            ext.verify_merge_dpz_lr7(o_part, lse_part, sl, ctas, q2, vs, out, hq, RMS_EPS, L)
        else:
            ext.verify_full_dp_lr7(q2, kc, vc, pt, sl, loc, ks, vs, o_part, lse_part, page, ctas, qk_scale, hq, meta, L)
            ext.verify_merge_dp_lr7(o_part, lse_part, sl, ctas, q2, vs, out, hq, RMS_EPS, L)
        return out
    bk = B * pt.shape[1] * page
    one_w = (B == 2 and bk <= 220000) or (B == 3 and bk <= 140000) or (B == 4 and bk <= 100000)
    ctas = int((t["waves_b1"] if one_w else t["waves"]) * _num_sms(dev))
    slots = ctas + (64 * -(-B // 64) if B > 64 else B)
    o_part = torch.empty((slots * 2 * rows, d), dtype=torch.float16, device=dev)
    lse_part = torch.empty((slots * 2 * rows,), dtype=torch.float32, device=dev)
    meta = torch.empty((2 * B,), dtype=torch.int32, device=dev)
    if B > 64:
        ext.verify_full_lr7z(q2, kc, vc, pt, sl, loc, ks, vs, o_part, lse_part, page, ctas, qk_scale, hq, meta, B, L)
        ext.verify_merge_lr7z(o_part, lse_part, sl, ctas, q2, vs, out, hq, RMS_EPS, B, L)
        return out
    ext.verify_full_lr7(q2, kc, vc, pt, sl, loc, ks, vs, o_part, lse_part, page, ctas, qk_scale, hq, meta, B, L)
    ext.verify_merge_lr7(o_part, lse_part, sl, ctas, q2, vs, out, hq, RMS_EPS, B, L)
    return out


def _Lq16d_src():
    R = _q27_rep
    s = _Lq16_src()
    s = s[:s.index("}  // namespace vq16\n")].replace("vq16", "vq16d")
    st = _LQ16_STORE
    st = R(st, "q16_store_kernel(", "q16d_store_kernel(")
    st = R(st, "  const int b = blockIdx.x, tid = threadIdx.x;\n",
           "  const int b = blockIdx.x, tid = threadIdx.x, pr = blockIdx.z;   // (mk_Lq16d) KV-head pair pr\n")
    st = R(st, "  if (blockIdx.y == 0 && tid < (L + 7) / 8)", "  if (blockIdx.y == 0 && pr == 0 && tid < (L + 7) / 8)")
    st = R(st, "(hq + nhh) * D + ne8 * 8;", "(hq + 2 * pr + nhh) * D + ne8 * 8;   // (mk_Lq16d) the pair's key heads")
    st = R(st, "nvv = *reinterpret_cast<const uint4*>(krow + HKV * D);",
           "nvv = *reinterpret_cast<const uint4*>(krow + 16 * D);   // (mk_Lq16d) values past dp's 16 key heads")
    st = R(st, "    const int byte = nhh * D + ne8 * 8;\n", "    const int byte = (2 * pr + nhh) * D + ne8 * 8;   // (mk_Lq16d) 16 heads x 64 bytes a row\n")
    st = R(st, "ncrow * ROWB + byte", "ncrow * 1024 + byte", 2)
    s = s + st + "}  // namespace vq16d\n"
    v = _VERIFY_CUDA
    d = v[v.index("void verify_full_dp(torch::Tensor qkv"):v.index("// (mk_Lvz) tp8 full verify of 65-2048 requests as one z-grid call")]
    for f in ("verify_full_dp", "verify_merge_dp", "verify_full_dpz", "verify_merge_dpz"):
        d = R(d, f"void {f}(", f"void {f}_q16(")
    d = R(d, "torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta) {\n",
          "torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta, int64_t nreal,\n"
          "    int64_t L) {\n  using namespace vq16d;\n", 2)
    d = R(d, "  p.pdl = 0;\n", "  p.pdl = 0;\n  p.ptn = (int)nreal;                            // (mk_Lq16d) chunk-request q: request q % B from token min(8 (q / B), L - 8)\n"
          "  p.lr16 = (int)L;\n  TORCH_CHECK(L >= 9 && L <= 256 && qkv.size(0) == nreal * L && seq_lens.size(0) == (L + 7) / 8 * nreal,\n"
          "              \"(mk_Lq16d) dp: n B chunk-requests over the block's own rows\");\n", 2)
    d = R(d, "torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps) {\n",
          "torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t nreal, int64_t L) {\n  using namespace vq16d;\n", 2)
    d = R(d, "(int)hq, (float)eps, npass);", "(int)hq, (float)eps, npass, (int)nreal, (int)L);   // (mk_Lq16d)")
    d = R(d, "(int)hq, (float)eps, 1);", "(int)hq, (float)eps, 1, (int)nreal, (int)L);   // (mk_Lq16d)")
    return _Lvc2s_post(s + _LQ16D_STORE_ENT + "\n" + d)


_LQ16D_STORE_ENT = r"""
// (mk_Lq16d) tokens 0 .. L-9 of every request's block, all 16 KV heads (grid z: the pair), and the n B chunk lengths.
void q16d_store(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale,
                torch::Tensor v_scale, torch::Tensor seq_lens, torch::Tensor vlens, int64_t hq, int64_t L) {
  using namespace vq16d;
  const int B = (int)seq_lens.size(0);
  TORCH_CHECK(L >= 9 && L <= 256 && qkv.size(0) == B * L && vlens.size(0) == (L + 7) / 8 * B, "q16d_store: blocks of 9-256 tokens");
  q16d_store_kernel<<<dim3(B, (unsigned)((L - 8 + 7) / 8), 8), NT, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), qkv.stride(0), cache_loc.data_ptr<int64_t>(),
      reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()), k_scale.data_ptr<float>(),
      v_scale.data_ptr<float>(), seq_lens.data_ptr<int>(), vlens.data_ptr<int>(), (int)hq, (int)L, B);
}
"""

_LQ16D_CPP = r"""#include <torch/extension.h>
void q16d_store(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale,
torch::Tensor v_scale, torch::Tensor seq_lens, torch::Tensor vlens, int64_t hq, int64_t L);
void verify_full_dp_q16(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta,
int64_t nreal, int64_t L, torch::Tensor out, double eps);
void verify_merge_dp_q16(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor seq_lens, int64_t ctas, torch::Tensor qkv,
torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t nreal, int64_t L);
void verify_full_dpz_q16(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta,
int64_t nreal, int64_t L, torch::Tensor out, double eps);
void verify_merge_dpz_q16(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor seq_lens, int64_t ctas, torch::Tensor qkv,
torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t nreal, int64_t L);
"""

_LQ16VM_EPI = r"""  if (!ONE) {                                     // (mk_Lq16vm) the CTA that completes the VR's units merges its slices
    named_sync(1);                               // (also: every consumer warp is done with the V^T before the next segment)
    int* const hcnt = (ZG ? g_vcntz + 128 * zz : g_vcnt) + b;
    constexpr uint32_t OFF_HM = OFF_WQ + L * HKV * 1024 + 96;   // a word past the z-grid chunk's (OFF_Z)
    if (p.out == nullptr) {                      // the separate merge: release the partials, then count the segment
      if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(hcnt) : "memory");
    } else {
    if (tid == 0) {                              // acq_rel: this CTA's partials out (synced above), the others' in
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(hcnt), "r"(ub - ua) : "memory");
      zsts(sb + OFF_HM, old + (ub - ua) == segN ? 1 : 0);
    }
    named_sync(1);
    if (zlds(sb + OFF_HM)) {
      const int hh = tid >> 6, r = tid & 63;     // slot hh (the pair's KV head hh), row r: token r / G, query head r % G
      const int cf = (int)(((long long)(segU + 1) * dC - 1) / dT), cl = (int)(((long long)(segU + segN) * dC - 1) / dT);
      float acc[64];
#pragma unroll
      for (int k = 0; k < 64; ++k) acc[k] = 0.f;
      float mx = -INFINITY, lw = 0.f;
      for (int cp = cf; cp <= cl; ++cp) {        // the VR's slices: its CTAs cf..cl, slot zs + c + b
        const int64_t pr = ((int64_t)(zs + cp + b) * HKV + hh) * (L * G) + r;
        const float ls = __ldcg(p.lse_part + pr);
        if (!(ls > -INFINITY)) continue;         // an empty slice: its rows were never written
        const float mn = fmaxf(mx, ls), al = exp2f(mx - mn), w = exp2f(ls - mn);
        lw = lw * al + w;
        const uint4* src = reinterpret_cast<const uint4*>(p.o_part + pr * D);
#pragma unroll
        for (int k8 = 0; k8 < 8; ++k8) {
          const uint4 u = __ldcg(src + k8);
          const __half2* h2 = reinterpret_cast<const __half2*>(&u);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h2[j]);
            acc[8 * k8 + 2 * j] = acc[8 * k8 + 2 * j] * al + w * f.x;
            acc[8 * k8 + 2 * j + 1] = acc[8 * k8 + 2 * j + 1] * al + w * f.y;
          }
        }
        mx = mn;
      }
      const float inv = lw > 0.f ? v_scale / lw : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < 64; ++k) { acc[k] *= inv; ss += acc[k] * acc[k]; }
      const float rr = rsqrtf(ss / D + p.eps);
      const int q = zlo + b / NKP, tq = r / G, ck = q / p.ptn;   // the chunk-request, the row's token in it, its chunk
      if (min(8 * ck, p.lr16 - 8) + tq >= 8 * ck) {   // rows no earlier chunk holds
        const int64_t tok = Q16R(q, tq);
        const int qh = HKV * G * (b % NKP) + hh * G + r % G;
        const uint4* gp = reinterpret_cast<const uint4*>(p.qkv + tok * p.qkv_stride + (p.hq + 2 * HKV * NKP) * D + qh * D);
        uint4* op = reinterpret_cast<uint4*>(p.out + tok * (int64_t)(p.hq * D) + qh * D);
#pragma unroll
        for (int k8 = 0; k8 < 8; ++k8) {
          const uint4 gu = __ldg(gp + k8);
          const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gu);
          uint4 o4;
          uint32_t* ow = reinterpret_cast<uint32_t*>(&o4);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float2 gf = __bfloat1622float2(g2[j]);
            const __nv_bfloat162 v = __floats2bfloat162_rn(acc[8 * k8 + 2 * j] * rr / (1.f + __expf(-gf.x)),
                                                           acc[8 * k8 + 2 * j + 1] * rr / (1.f + __expf(-gf.y)));
            ow[j] = *reinterpret_cast<const uint32_t*>(&v);
          }
          op[k8] = o4;
        }
      }
      if (tid == 0) *hcnt = 0;                   // the next call's count (no CTA of this call touches it again)
    }
    }
  }
"""
_LQ16VM_HOSTS = ("verify_full_q16", "verify_full_q16z", "verify_full_dp_q16", "verify_full_dpz_q16")


def _Lq16vm_edit(src):
    R = _q27_rep
    src = R(src, "  int lr16;                                    // (mk_Lq16ip) the block's tokens L (9-16)\n};",
            "  int lr16;                                    // (mk_Lq16ip) the block's tokens L (9-16)\n"
            "  __nv_bfloat16* out;                          // (mk_Lq16vm) the in-kernel merge's output rows (null: none)\n"
            "  float eps;                                   // and its RMS norm's epsilon\n};")
    k0 = src.index("verify_ws_kernel(Params p) {")
    k1 = src.index("\ntemplate <int VP1", k0)
    W = src[k0:k1]
    W = R(W, "  int s = 0, nsl = 1, b_first = 0, b_last = 0, u0 = 0, u1 = 0, myU = 0, myN = 0, mylenk = 0;\n",
          "  int s = 0, nsl = 1, b_first = 0, b_last = 0, u0 = 0, u1 = 0, myU = 0, myN = 0, mylenk = 0;\n"
          "  int dT = 1, dC = 1;                            // (mk_Lq16vm) the deal's total and CTAs (the merge's slots)\n", 2)
    W = R(W, "      const int T = __shfl_sync(0xffffffff, U2, 31);\n", "      const int T = __shfl_sync(0xffffffff, U2, 31); dT = T; dC = C;\n", 2)
    W = R(W, "    const int T = __shfl_sync(0xffffffff, U, 31);\n", "    const int T = __shfl_sync(0xffffffff, U, 31); dT = T; dC = C;\n", 2)
    W = R(W, """  if (!ONE) {                                     // the request's merge waits on this count, not on the grid
    named_sync(1);                               // (also: every consumer warp is done with the V^T before the next segment)
    if (tid == 0)                                // release: the CTA's partials (synced above), then the count
      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"((ZG ? g_vcntz + 128 * zz : g_vcnt) + b) : "memory");
  }
""", _LQ16VM_EPI)
    src = src[:k0] + W + src[k1:]
    n = 0
    for f in _LQ16VM_HOSTS:
        i = src.find(f"void {f}(")
        if i < 0:
            continue
        j = src.index("int64_t L) {", i)
        src = src[:j] + "int64_t L, torch::Tensor out, double eps) {" + src[j + len("int64_t L) {"):]
        j = src.index("  p.lr16 = (int)L;", i) + len("  p.lr16 = (int)L;")
        src = (src[:j] + "\n  p.out = out.numel() ? reinterpret_cast<__nv_bfloat16*>(out.data_ptr()) : nullptr; p.eps = (float)eps;   // (mk_Lq16vm)" + src[j:])
        n += 1
    if n != 2:
        raise RuntimeError(f"(mk_Lq16vm) {n} verify_full hosts, not 2")
    return src


def _Lq16vm_cpp(cpp):
    n = 0
    for f in _LQ16VM_HOSTS:
        i = cpp.find(f"void {f}(")
        if i < 0:
            continue
        j = cpp.index("int64_t L);", i)
        cpp = cpp[:j] + "int64_t L, torch::Tensor out, double eps);" + cpp[j + len("int64_t L);"):]
        n += 1
    if n != 2:
        raise RuntimeError(f"(mk_Lq16vm) {n} declarations, not 2")
    return cpp


_LQ16VM_EMPTY = []


def _Lq16vm_empty(dev):
    if not _LQ16VM_EMPTY:
        _LQ16VM_EMPTY.append(torch.empty((0,), dtype=torch.bfloat16, device=dev))
    return _LQ16VM_EMPTY[0]




_LQ16D_EXT = []


def _Lq16d_ext():
    if not _LQ16D_EXT:
        ext = None
        try:
            import hashlib
            import tempfile
            from torch.utils.cpp_extension import load_inline
            cuda = _Lq16vm_edit(_Lq16d_src())
            tag = hashlib.sha1((_LQ16D_CPP + cuda).encode()).hexdigest()[:12]
            kw = dict(name=f"okc_Lq16d_{tag}", cpp_sources=_LQ16D_CPP, cuda_sources=cuda, functions=["q16d_store", "verify_full_dp_q16", "verify_merge_dp_q16", "verify_full_dpz_q16", "verify_merge_dpz_q16"],
                      verbose=False, extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"])
            for extra in ({}, {"build_directory": None}):
                try:
                    if "build_directory" in extra:
                        extra = {"build_directory": tempfile.mkdtemp(prefix="okc_Lq16d_")}
                    ext = load_inline(**kw, **extra)
                    break
                except Exception as e:
                    print(f"okc: (Lq16d) CUDA build failed ({type(e).__name__}: {str(e)[:300]})", flush=True)
        except Exception as e:
            print(f"okc: (Lq16d) source not derived ({type(e).__name__}: {str(e)[:300]})", flush=True)
        _LQ16D_EXT.append(ext)
    return _LQ16D_EXT[0]


def _Lq16d_full(data):
    cfg = data["config"]
    B, L, hq, hkv, d, page = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    kc, vc, pt = data["k_cache"], data["v_cache"], data["page_table"]
    nb = -(-L // 8) * B
    if nb > 256 and 9 <= L <= 256 and not cfg["window"] and hkv == 16 and hq == 128 and B >= 2:
        return _Lgroup(data, _Lq16d_full, 256 // -(-L // 8))
    if not (9 <= L <= 256 and not cfg["window"] and hkv == 16 and hq == 128 and d == 64 and nb <= 256
            and (page == 1 or 4 <= page <= 64) and page & (page - 1) == 0 and pt.dtype == torch.int32
            and kc.dtype == torch.float8_e4m3fn and vc.dtype == torch.float8_e4m3fn and kc.is_contiguous() and vc.is_contiguous()
            and kc.numel() < (1 << 38) and data["qkv"].dtype == torch.bfloat16 and data["seq_lens"].dtype == torch.int32
            and data["cache_loc"].dtype == torch.int64 and data["k_scale"].dtype == torch.float32
            and data["v_scale"].dtype == torch.float32):
        return None
    vext = _verify_ext()
    ext = _Lq16d_ext() if vext is not None else None
    if ext is None:
        return None
    if pt.stride(1) != 1:
        pt = pt.contiguous()
    qkv = data["qkv"].reshape(B, L, -1)
    if not qkv.is_contiguous():
        qkv = qkv.contiguous()
    dev = qkv.device
    q2 = qkv.view(B * L, qkv.shape[2])
    loc = data["cache_loc"].reshape(-1).contiguous()
    ks, vs = data["k_scale"], data["v_scale"]
    vlens = torch.empty((nb,), dtype=torch.int32, device=dev)
    ext.q16d_store(q2, loc, kc, vc, ks, vs, data["seq_lens"], vlens, hq, L)
    out = data["_out"] if "_out" in data else torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=dev)
    qk_scale = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    ctas = int(TUNE_VERIFY["waves"] * _num_sms(dev))
    rows = 8 * 8
    nv = 64 * -(-nb // 8) if nb > 8 else 8 * nb
    o_part = torch.empty(((ctas + nv) * 2 * rows, d), dtype=torch.float16, device=dev)
    lse_part = torch.empty(((ctas + nv) * 2 * rows,), dtype=torch.float32, device=dev)
    meta = torch.empty((2 if nb > 8 else 2 * nv,), dtype=torch.int32, device=dev)
    inside = 4 * 8 * nb >= 3 * ctas
    tgt = out
    if inside and not out.is_contiguous():
        out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=dev)
    o_arg = out if inside else _Lq16vm_empty(dev)
    if nb > 8:
        ext.verify_full_dpz_q16(q2, kc, vc, pt, vlens, loc, ks, vs, o_part, lse_part, page, ctas, qk_scale, hq, meta, B, L, o_arg, RMS_EPS)
        if not inside:
            ext.verify_merge_dpz_q16(o_part, lse_part, vlens, ctas, q2, vs, out, hq, RMS_EPS, B, L)
    else:
        ext.verify_full_dp_q16(q2, kc, vc, pt, vlens, loc, ks, vs, o_part, lse_part, page, ctas, qk_scale, hq, meta, B, L, o_arg, RMS_EPS)
        if not inside:
            ext.verify_merge_dp_q16(o_part, lse_part, vlens, ctas, q2, vs, out, hq, RMS_EPS, B, L)
    if tgt is not out:
        tgt.copy_(out)
    return tgt


def _Lq16h_src():
    R = _q27_rep
    s = _Lq16_src()
    s = s[:s.index("}  // namespace vq16\n")].replace("vq16", "vq16h")
    k0 = s.index("verify_ws_kernel(Params p) {")
    head, K = s[:k0], s[k0:]
    m0 = K.index("namespace vm {")
    K, M = K[:m0], K[m0:]
    head = R(head, "#define Q16R(q, t) ((int64_t)((q) % p.ptn) * p.lr16 + min(8 * ((q) / p.ptn), p.lr16 - 8) + (t))   // (mk_Lq64) chunk q / B",
             "#define HSB(q) max(0, min(16 * ((q) / p.ptn), p.lr16 - 16))   // (mk_Lq16h) unit q's first token (16-token units, chunk-major)\n"
             "#define HSLU (min(16, p.lr16))                              // a unit's distinct tokens\n"
             "#define QHR(q, u) ((int64_t)((q) % p.ptn) * p.lr16 + HSB(q) + (u))   // unit q's token at offset u: its row")
    K = R(K, "      const uint8_t* kb = p.kc + 128 * (b % NKP) + pc * 16;   // (mk_Ldpv) the pair's 128 bytes of the row\n"
             "      const uint8_t* vb = p.vc + 128 * (b % NKP) + pc * 16;\n",
          "      const uint8_t* kb = p.kc + pc * 16;   // (mk_Lq16h) the 128-byte row: only head b % 2's chunks are copied\n"
          "      const uint8_t* vb = p.vc + pc * 16;\n"
          "      const bool hmine = (pc >> 2) == (b % NKP);   // (mk_Lq16h) this thread's chunk is head b % 2's\n")
    K = R(K, "              for (int i = 0; i < 4; ++i) {\n            if constexpr (!A64) {",
          "              for (int i = 0; i < 4; ++i) if (hmine) {   // (mk_Lq16h) head b % 2's chunks only\n            if constexpr (!A64) {", 4)
    K = R(K, "                const uint32_t off = (uint32_t)er[i] * (uint32_t)(ROWB * NKP) + (uint32_t)(pc * 16 + 128 * (b % NKP));   // (mk_Ldpv)",
          "                const uint32_t off = (uint32_t)er[i] * (uint32_t)ROWB + (uint32_t)(pc * 16);   // (mk_Lq16h)", 4)
    K = R(K, "          for (int i = 0; i < 4; ++i) {\n            const int r = 4 * prg + i;",
          "          for (int i = 0; i < 4; ++i) if (hmine) {   // (mk_Lq16h)\n            const int r = 4 * prg + i;")
    K = R(K, "p.kc + (int64_t)(ok ? row : 0u) * (ROWB * NKP) + 128 * (b % NKP) + pc * 16, ok);", "p.kc + (int64_t)(ok ? row : 0u) * ROWB + pc * 16, ok);   // (mk_Lq16h)")
    K = R(K, "p.vc + (int64_t)(ok ? row : 0u) * (ROWB * NKP) + 128 * (b % NKP) + pc * 16, ok);", "p.vc + (int64_t)(ok ? row : 0u) * ROWB + pc * 16, ok);")
    K = R(K, "          const int t = tid >> 4, byte = ((tid >> 3) & 1) * D + (tid & 7) * 8;",
          "          const int t = tid >> 3, byte = (b % NKP) * D + (tid & 7) * 8;   // (mk_Lq16h) the unit's 16 slots of head b % 2")
    K = R(K, "          for (int z = tid; z < (BN - L) * 8; z += NT)\n            *reinterpret_cast<uint4*>(smem + OFF_V + st * KV_STAGE + (L * 8 + z) * 16) = make_uint4(0, 0, 0, 0);",
          "          for (int z = tid; z < (BN - 2 * L) * 8; z += NT)   // (mk_Lq16h) rows 16 ..\n"
          "            *reinterpret_cast<uint4*>(smem + OFF_V + st * KV_STAGE + (2 * L * 8 + z) * 16) = make_uint4(0, 0, 0, 0);")
    K = R(K, '"r"(sb + OFF_WQ + tid * 1024), "l"(p.qkv + Q16R(zlo + b / NKP, tid >> 1) * p.qkv_stride + (2 * (b % NKP) + (tid & 1)) * G * D),',
          '"r"(sb + OFF_WQ + ((tid & 7) * HKV + (tid >> 3)) * 1024), "l"(p.qkv + QHR(zlo + b / NKP, (tid >> 3) ? HSLU - 8 + (tid & 7) : (tid & 7)) * p.qkv_stride + (b % NKP) * G * D),   // (mk_Lq16h) half tid >> 3, head b % 2')
    K = R(K, "  const int ne8 = tid & 7, nhh = (tid >> 3) & 1, ntok = tid >> 4;",
          "  const int ne8 = tid & 7, nhh = b % NKP, ntok = tid >> 3;   // (mk_Lq16h) the unit's slot ntok (0..15) of head b % 2")
    K = R(K, "const __nv_bfloat16* krow = p.qkv + Q16R(zlo + b / NKP, ntok) * p.qkv_stride + (p.hq + 2 * (b % NKP) + nhh) * D + ne8 * 8;",
          "const __nv_bfloat16* krow = p.qkv + QHR(zlo + b / NKP, min(ntok, HSLU - 1)) * p.qkv_stride + (p.hq + nhh) * D + ne8 * 8;   // (mk_Lq16h)")
    K = R(K, "    nvv = *reinterpret_cast<const uint4*>(krow + HKV * NKP * D);", "    nvv = *reinterpret_cast<const uint4*>(krow + HKV * D);   // (mk_Lq16h) tp8's 2 key heads")
    K = R(K, "    ncrow = p.cache_loc[Q16R(zlo + b / NKP, ntok)];", "    ncrow = p.cache_loc[QHR(zlo + b / NKP, min(ntok, HSLU - 1))];   // (mk_Lq16h)")
    K = R(K, "*reinterpret_cast<uint2*>(p.kc + ncrow * (ROWB * NKP) + 128 * (b % NKP) + byte)", "*reinterpret_cast<uint2*>(p.kc + ncrow * ROWB + byte)   /* (mk_Lq16h) */")
    K = R(K, "*reinterpret_cast<uint2*>(p.vc + ncrow * (ROWB * NKP) + 128 * (b % NKP) + byte)", "*reinterpret_cast<uint2*>(p.vc + ncrow * ROWB + byte)")
    K = R(K, "    wgmma_qk16w(d0, qa[0][0], kd);\n    wgmma_qk16(d0, qa[0][1], kd + (32 >> 4), 1);\n"
             "    wgmma_qk16w(d1, qa[1][0], kd + (D >> 4));\n    wgmma_qk16(d1, qa[1][1], kd + ((D + 32) >> 4), 1);",
          "    const uint64_t kh = kd + (uint64_t)((b % NKP) * (D >> 4));   // (mk_Lq16h) head b % 2's K for both halves\n"
          "    wgmma_qk16w(d0, qa[0][0], kh);\n    wgmma_qk16(d0, qa[0][1], kh + (32 >> 4), 1);\n"
          "    wgmma_qk16w(d1, qa[1][0], kh);\n    wgmma_qk16(d1, qa[1][1], kh + (32 >> 4), 1);")
    K = R(K, "    st_v(0, 0, x);\n    st_v(0, 1, x);", "    st_v(0, b % NKP, x);                   // (mk_Lq16h) head b % 2's V^T only")
    K = R(K, "    if (more) st_v(i + 1, 0, vx);", "    if (more) st_v(i + 1, b % NKP, vx);    // (mk_Lq16h)")
    K = R(K, "    if (more) st_v(i + 1, 1, vx);\n", "")
    K = R(K, "    st_v(i + 1, 0, vx);\n", "    st_v(i + 1, b % NKP, vx);              // (mk_Lq16h)\n")
    K = R(K, "    st_v(i + 1, 1, vx);\n", "")
    K = R(K, "      const uint64_t vd0 = vtd0 + (uint64_t)(q * (VT_BUF >> 4)), vd1 = vtd0 + (uint64_t)((2 + q) * (VT_BUF >> 4));",
          "      const uint64_t vd0 = vtd0 + (uint64_t)((2 * (b % NKP) + q) * (VT_BUF >> 4)), vd1 = vd0;   // (mk_Lq16h) one V^T", 2)
    K = R(K, "apply_mask16(c1, mode, lim, tig, tok0); }", "apply_mask16(c1, mode, lim, tig, tok0 + HSLU - 8); }   // (mk_Lq16h) half A's offset")
    if "Q16R(" in K:
        raise RuntimeError("(mk_Lq16h) a chunk-row site left in verify_ws")
    K = R(K, "    for (int cp = 0; cp < 4; ++cp) lvo[cp] = sb + OFF_V + swz(key, (2 * cp + (lane >> 4)) * 16);",
          "    for (int cp = 0; cp < 2; ++cp) lvo[cp] = sb + OFF_V + swz(key, (2 * (2 * (b % NKP) + cp) + (lane >> 4)) * 16);   // (mk_Lq16h2) head b % 2's")
    K = R(K, "    for (int cp = 0; cp < 4; ++cp) ldsm_x4_t(x[cp], lvo[cp] + so);", "    for (int cp = 0; cp < 2; ++cp) ldsm_x4_t(x[cp], lvo[cp] + so);   // (mk_Lq16h2)")
    K = R(K, "        const uint32_t* r = x[2 * hv + cq];", "        const uint32_t* r = x[cq];                // (mk_Lq16h2) x: head hv's two chunk pairs")
    K = R(K, '    for (int k = 0; k < 4; ++k) asm volatile("" : "+r"(lvo[k]));', '    for (int k = 0; k < 2; ++k) asm volatile("" : "+r"(lvo[k]));   // (mk_Lq16h2)', 2)
    K = R(K, "    const int B = ZG ? zB : p.num_splits;        // (the batch, in this mode; (mk_Ldpz) ZG: the chunk's)\n"
             "    const int C = zC, c = zc;\n"
             "    mylenk = lane < B ? p.seq_lens[zlo + lane / NKP] : 0;   // (mk_Ldpv) lane = virtual request\n",
          "    const int B = (ZG ? zB : p.num_splits) / NKP;   // (mk_Lq16h3) the paired deal: lane = unit; CTA pair (2 c', 2 c' + 1)\n"
          "    const int C = zC / NKP, c = zc / NKP;            // takes the same units, head zc % 2 each (an odd last CTA: none)\n"
          "    mylenk = lane < B ? p.seq_lens[zlo + lane] : 0;\n", 2)
    K = R(K, "  const int b = ONE ? 0 : bseg;\n", "  const int b = ONE ? 0 : NKP * bseg + zc % NKP;   // (mk_Lq16h3) the VR: unit bseg's head zc % 2\n", 2)
    K = R(K, "      segU = __shfl_sync(0xffffffff, b < 32 ? myU : myU2, b & 31);\n      segN = __shfl_sync(0xffffffff, b < 32 ? myN : myN2, b & 31);\n",
          "      segU = __shfl_sync(0xffffffff, bseg < 32 ? myU : myU2, bseg & 31);   // (mk_Lq16h3) lane = unit\n"
          "      segN = __shfl_sync(0xffffffff, bseg < 32 ? myN : myN2, bseg & 31);\n", 2)
    K = R(K, "      segU = __shfl_sync(0xffffffff, myU, b); segN = __shfl_sync(0xffffffff, myN, b);\n",
          "      segU = __shfl_sync(0xffffffff, myU, bseg); segN = __shfl_sync(0xffffffff, myN, bseg);   // (mk_Lq16h3)\n", 2)
    K = R(K, "  const int slot = ONE ? blockIdx.x : zs + zc + b;",
          "  const int slot = ONE ? blockIdx.x : zs + NKP * (zc / NKP + bseg) + zc % NKP;   // (mk_Lq16h3) pair slots;", 2)
    K = R(K, "W2 ? __shfl_sync(0xffffffff, b < 32 ? mylenk : mylenk2, b & 31)\n                                             : __shfl_sync(0xffffffff, mylenk, b);",
          "W2 ? __shfl_sync(0xffffffff, bseg < 32 ? mylenk : mylenk2, bseg & 31)\n"
          "                                             : __shfl_sync(0xffffffff, mylenk, bseg);   // (mk_Lq16h3)", 2)
    M = "// (mk_Lq16h) the merges' unit map (q16b = B, q16l = L)\n" \
        "#define HSBM(q) max(0, min(16 * ((q) / q16b), q16l - 16))\n#define HSLUM (min(16, q16l))\n" \
        "#define QHM(q, u) ((int64_t)((q) % q16b) * q16l + HSBM(q) + (u))\n" + M
    M = R(M, "  const bool q16ok = min(8 * ((zq0 + b / NKP) / q16b), q16l - 8) + tq16 >= 8 * ((zq0 + b / NKP) / q16b);",
          "  const int hu = zq0 + b / NKP, hpos = h ? HSLUM - 8 + tq16 : tq16;   // (mk_Lq16h) the unit, the row's offset in it\n"
          "  const bool q16ok = (h == 0 || hpos >= 8) && HSBM(hu) + hpos >= 16 * (hu / q16b);   // rows another half / unit owns: skip;")
    M = R(M, "  const int tok = (int)Q16M(zq0 + b / NKP, tq16),   /* (mk_Lq16z) */ qh = HKV * G * (b % NKP) + h * G + r % G;",
          "  const int tok = (int)QHM(hu, hpos), qh = G * (b % NKP) + r % G;   // (mk_Lq16h) head b % 2's query heads")
    M = R(M, "  const bool q16ok = min(8 * ((b / NKP) / q16b), q16l - 8) + tq16 >= 8 * ((b / NKP) / q16b);",
          "  const int hu = b / NKP, hpos = h ? HSLUM - 8 + tq16 : tq16;   // (mk_Lq16h)\n"
          "  const bool q16ok = (h == 0 || hpos >= 8) && HSBM(hu) + hpos >= 16 * (hu / q16b);")
    M = R(M, "  const int tok = (int)Q16M(b / NKP, tq16), qh = HKV * G * (b % NKP) + h * G + r % G;",
          "  const int tok = (int)QHM(hu, hpos), qh = G * (b % NKP) + r % G;   // (mk_Lq16h)")
    M = R(M, "(int64_t)tok * qkv_stride + (hq + 2 * HKV * NKP) * D + qh * D + 8 * e);", "(int64_t)tok * qkv_stride + (hq + 2 * HKV) * D + qh * D + 8 * e);   // (mk_Lq16h) tp8's gate", 2)
    w0 = M.index("namespace vm3w {")
    MH, MT = M[:w0], M[w0:]
    MH = R(MH, "  if (tid < 32 && W2) {", "  if (false) {   // (mk_Lq16h3) unit lanes (<= 32): the one-scan deal below")
    MH = R(MH, "  if (tid < 32 && !W2) {", "  if (tid < 32) {   // (mk_Lq16h3)")
    MH = R(MH, "    const int units = lane < B ? (seq_lens[lane / NKP] + 63) / 64 + 1 : 0;\n    int U = units + (lane > 0 && lane < B ? 14 : 0);",
           "    const int units = lane < B / NKP ? (seq_lens[lane] + 63) / 64 + 1 : 0;   // (mk_Lq16h3) lane = unit\n"
           "    int U = units + (lane > 0 && lane < B / NKP ? 14 : 0);", 2)
    MH = R(MH, "    const int cf = (int)(((long long)(U + 1) * C - 1) / T), cl = (int)(((long long)(U + units) * C - 1) / T);\n"
               "    if (lane == b) { s_first = cf + b; s_n = cl - cf + 1; }",
           "    const int cf = (int)(((long long)(U + 1) * (C / NKP) - 1) / T), cl = (int)(((long long)(U + units) * (C / NKP) - 1) / T);\n"
           "    if (lane == b / NKP) { s_first = cf + b / NKP; s_n = cl - cf + 1; }   // (mk_Lq16h3) CTA pairs", 2)
    MH = R(MH, "      const int64_t pr = ((int64_t)(first + sl) * HKV + h) * R + r;",
           "      const int64_t pr = ((int64_t)(NKP * (first + sl) + b % NKP) * HKV + h) * R + r;   // (mk_Lq16h3) pair slots", 2)
    M = MH + MT
    st = _LQ16_STORE
    st = R(st, "q16_store_kernel(", "qh_store_kernel(")
    st = R(st, "  if (blockIdx.y == 0 && tid < (L + 7) / 8) vlens[tid * B + b] = seq_lens[b] + min(8 * tid, L - 8);",
           "  if (blockIdx.y == 0 && tid < (L + 15) / 16) vlens[tid * B + b] = seq_lens[b] + max(0, min(16 * tid, L - 16));   // (mk_Lq16h) units")
    st = R(st, "  const bool real = ntok < L - 8;", "  const bool real = ntok < L - 16;           // (mk_Lq16h) every later unit's cached keys")
    head, K, M = _Lq16hm_edit(head, K, M)
    return _Lvc2s_post(head + K + M + st + "}  // namespace vq16h\n" + _LQ16H_ENT)


def _Lq16hm_edit(head, K, M):
    R = _q27_rep
    head = R(head, "  int lr16;                                    // (mk_Lq16ip) the block's tokens L (9-16)\n};",
             "  int lr16;                                    // (mk_Lq16ip) the block's tokens L (9-16)\n"
             "  __nv_bfloat16* out;                          // (mk_Lq16hm) the in-kernel merge's output rows\n"
             "  float eps;                                   // and its RMS norm's epsilon\n};")
    k1 = K.index("\ntemplate <int VP1")
    W, T = K[:k1], K[k1:]
    W = R(W, "  int s = 0, nsl = 1, b_first = 0, b_last = 0, u0 = 0, u1 = 0, myU = 0, myN = 0, mylenk = 0;\n",
          "  int s = 0, nsl = 1, b_first = 0, b_last = 0, u0 = 0, u1 = 0, myU = 0, myN = 0, mylenk = 0;\n"
          "  int dT = 1, dC = 1;                            // (mk_Lq16hm) the deal's total and its CTA pairs (the merge's slots)\n", 2)
    W = R(W, "      const int T = __shfl_sync(0xffffffff, U2, 31);\n", "      const int T = __shfl_sync(0xffffffff, U2, 31); dT = T; dC = C;\n", 2)
    W = R(W, "    const int T = __shfl_sync(0xffffffff, U, 31);\n", "    const int T = __shfl_sync(0xffffffff, U, 31); dT = T; dC = C;\n", 2)
    W = R(W, """  if (!ONE) {                                     // the request's merge waits on this count, not on the grid
    named_sync(1);                               // (also: every consumer warp is done with the V^T before the next segment)
    if (tid == 0)                                // release: the CTA's partials (synced above), then the count
      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"((ZG ? g_vcntz + 128 * zz : g_vcnt) + b) : "memory");
  }
""", _LQ16HM_EPI)
    return head, W + T, M


_LQ16HM_EPI = r"""  if (!ONE) {                                     // (mk_Lq16hm) the CTA that completes the VR's units merges its slices
    named_sync(1);                               // (also: every consumer warp is done with the V^T before the next segment)
    int* const hcnt = (ZG ? g_vcntz + 128 * zz : g_vcnt) + b;
    constexpr uint32_t OFF_HM = OFF_WQ + L * HKV * 1024 + 96;   // a word past the z-grid chunk's (OFF_Z)
    if (p.out == nullptr) {                      // (v2) the separate merge: release the partials, then count the segment
      if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(hcnt) : "memory");
    } else {
    if (tid == 0) {                              // acq_rel: this CTA's partials out (synced above), the others' in
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(hcnt), "r"(ub - ua) : "memory");
      zsts(sb + OFF_HM, old + (ub - ua) == segN ? 1 : 0);
    }
    named_sync(1);
    if (zlds(sb + OFF_HM)) {
      const int hh = tid >> 6, r = tid & 63, mem = b % NKP;   // slot hh's row r: token r / G of the half, query head r % G
      const int cf = (int)(((long long)(segU + 1) * dC - 1) / dT), cl = (int)(((long long)(segU + segN) * dC - 1) / dT);
      float acc[64];
#pragma unroll
      for (int k = 0; k < 64; ++k) acc[k] = 0.f;
      float mx = -INFINITY, lw = 0.f;
      for (int cp = cf; cp <= cl; ++cp) {        // the VR's slices: CTA pairs cf..cl, slot 2 (c' + unit) + head
        const int64_t pr = ((int64_t)(zs + NKP * (cp + bseg) + mem) * HKV + hh) * (L * G) + r;
        const float ls = __ldcg(p.lse_part + pr);
        if (!(ls > -INFINITY)) continue;         // an empty slice: its rows were never written
        const float mn = fmaxf(mx, ls), al = exp2f(mx - mn), w = exp2f(ls - mn);
        lw = lw * al + w;
        const uint4* src = reinterpret_cast<const uint4*>(p.o_part + pr * D);
#pragma unroll
        for (int k8 = 0; k8 < 8; ++k8) {
          const uint4 u = __ldcg(src + k8);
          const __half2* h2 = reinterpret_cast<const __half2*>(&u);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h2[j]);
            acc[8 * k8 + 2 * j] = acc[8 * k8 + 2 * j] * al + w * f.x;
            acc[8 * k8 + 2 * j + 1] = acc[8 * k8 + 2 * j + 1] * al + w * f.y;
          }
        }
        mx = mn;
      }
      const float inv = lw > 0.f ? v_scale / lw : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < 64; ++k) { acc[k] *= inv; ss += acc[k] * acc[k]; }
      const float rr = rsqrtf(ss / D + p.eps);
      const int unit = zlo + b / NKP, tq = r / G, hpos = hh ? HSLU - 8 + tq : tq;
      if ((hh == 0 || hpos >= 8) && HSB(unit) + hpos >= 16 * (unit / p.ptn)) {   // rows another half / unit holds: skip
        const int64_t tok = QHR(unit, hpos);
        const int qh = G * mem + r % G;
        const uint4* gp = reinterpret_cast<const uint4*>(p.qkv + tok * p.qkv_stride + (p.hq + 2 * HKV) * D + qh * D);
        uint4* op = reinterpret_cast<uint4*>(p.out + tok * (int64_t)(p.hq * D) + qh * D);
#pragma unroll
        for (int k8 = 0; k8 < 8; ++k8) {
          const uint4 gu = __ldg(gp + k8);
          const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gu);
          uint4 o4;
          uint32_t* ow = reinterpret_cast<uint32_t*>(&o4);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float2 gf = __bfloat1622float2(g2[j]);
            const __nv_bfloat162 v = __floats2bfloat162_rn(acc[8 * k8 + 2 * j] * rr / (1.f + __expf(-gf.x)),
                                                           acc[8 * k8 + 2 * j + 1] * rr / (1.f + __expf(-gf.y)));
            ow[j] = *reinterpret_cast<const uint32_t*>(&v);
          }
          op[k8] = o4;
        }
      }
      if (tid == 0) *hcnt = 0;                   // the next call's count (no CTA of this call touches it again)
    }
    }
  }
"""


_LQ16H_CPP = r"""#include <torch/extension.h>
void qh_store(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale,
torch::Tensor v_scale, torch::Tensor seq_lens, torch::Tensor vlens, int64_t hq, int64_t L);
void verify_full_q16h(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor vlens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta,
int64_t nreal, int64_t L, torch::Tensor out, double eps);
void verify_merge_q16h(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor vlens, int64_t ctas, torch::Tensor qkv,
torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t q16b, int64_t q16l);
void verify_full_q16hz(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor vlens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta,
int64_t nreal, int64_t L, torch::Tensor out, double eps);
void verify_merge_q16hz(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor vlens, int64_t ctas, torch::Tensor qkv,
torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t q16b, int64_t q16l);
"""

_LQ16H_ENT = r"""
// (mk_Lq16h) tokens 0 .. L-17 (every later unit's cached keys) and the ceil(L / 16) B unit lengths.
void qh_store(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale,
              torch::Tensor v_scale, torch::Tensor seq_lens, torch::Tensor vlens, int64_t hq, int64_t L) {
  using namespace vq16h;
  const int B = (int)seq_lens.size(0);
  TORCH_CHECK(L >= 17 && L <= 256 && qkv.size(0) == B * L && vlens.size(0) == (L + 15) / 16 * B, "qh_store: blocks of 17-256 tokens");
  qh_store_kernel<<<dim3(B, (unsigned)((L - 16 + 7) / 8)), NT, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), qkv.stride(0), cache_loc.data_ptr<int64_t>(),
      reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()), k_scale.data_ptr<float>(),
      v_scale.data_ptr<float>(), seq_lens.data_ptr<int>(), vlens.data_ptr<int>(), (int)hq, (int)L, B);
}
// (mk_Lq16h) one verify_ws call over the 2 U B virtual requests (unit, head): verify_full's batched instances at NKP 2.
void verify_full_q16h(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor vlens,
                      torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
                      torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta,
                      int64_t nreal, int64_t L, torch::Tensor out, double eps) {
  using namespace vq16h;
  static bool attr = false;
  if (!attr) {
    void* fs[10] = {(void*)verify_ws_kernel<0, 1, 0, 0, 0, 0, 2>, (void*)verify_ws_kernel<0, 1, 0, 0, 1, 0, 2>, (void*)verify_ws_kernel<0, 1, 0, 0, 1, 1, 2>,
                    (void*)verify_ws_kernel<0, 1, 1, 0, 0, 0, 2>, (void*)verify_ws_kernel<0, 1, 1, 0, 1, 0, 2>, (void*)verify_ws_kernel<0, 1, 1, 0, 1, 1, 2>,
                    (void*)verify_ws_kernel<0, 1, 0, 0, 1, 0, 2, 0, 1>, (void*)verify_ws_kernel<0, 1, 0, 0, 1, 1, 2, 0, 1>,
                    (void*)verify_ws_kernel<0, 1, 1, 0, 1, 0, 2, 0, 1>, (void*)verify_ws_kernel<0, 1, 1, 0, 1, 1, 2, 0, 1>};
    for (void* f : fs) cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);
    attr = true;
  }
  Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = qkv.stride(0);
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = pt.data_ptr<int>();
  p.pt_stride = pt.stride(0);
  p.seq_lens = vlens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  TORCH_CHECK(o_part.scalar_type() == at::kHalf, "verify_full_q16h: FP16 partials");
  p.o_part = reinterpret_cast<__half*>(o_part.data_ptr());
  p.lse_part = lse_part.data_ptr<float>();
  p.page_shift = 31 - __builtin_clz((unsigned)page);
  TORCH_CHECK(p.page_shift == 0 || (p.page_shift >= 2 && p.page_shift <= 6), "verify_full_q16h: pages of 1 or 4..64 rows");
  p.ptw = (int)(pt.size(1) << p.page_shift);
  p.rowb = 128;
  p.split = 0; p.qk_scale = (float)qk_scale; p.hq = (int)hq;
  p.num_splits = 2 * (int)vlens.size(0);        // (unit, head) virtual requests
  p.meta = meta.data_ptr<int>();
  p.pdl = 0;
  p.ptn = (int)nreal;
  p.lr16 = (int)L;
  p.out = out.numel() ? reinterpret_cast<__nv_bfloat16*>(out.data_ptr()) : nullptr; p.eps = (float)eps;   // (mk_Lq16hm) the merge inside
  TORCH_CHECK(!out.numel() || (out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.numel() == nreal * L * hq * 64), "(mk_Lq16hm) out");
  TORCH_CHECK(L >= 9 && L <= 256 && qkv.size(0) == nreal * L && vlens.size(0) == (L + 15) / 16 * nreal && pt.size(0) == nreal,
              "verify_full_q16h: the block's own rows, ceil(L / 16) units a request");
  TORCH_CHECK(p.num_splits >= 2 && p.num_splits <= 64, "verify_full_q16h: 1-32 units a call");
  TORCH_CHECK(kc.numel() < ((int64_t)1 << 38), "verify_full_q16h: caches under 256 GiB");
  const bool a64 = kc.numel() > ((int64_t)1 << 32);
  dim3 grid((unsigned)num_splits);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const bool pt4 = p.page_shift == 0 && (p.pt_stride & 3) == 0 && (reinterpret_cast<uintptr_t>(p.pt) & 15) == 0;
  const bool w2 = p.num_splits > 32;
  if (a64) {
    if (p.page_shift == 0) { if (w2) verify_ws_kernel<0, 1, 1, 0, 1, 0, 2, 0, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p); else verify_ws_kernel<0, 1, 0, 0, 1, 0, 2, 0, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p); }
    else { if (w2) verify_ws_kernel<0, 1, 1, 0, 1, 1, 2, 0, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p); else verify_ws_kernel<0, 1, 0, 0, 1, 1, 2, 0, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p); }
  } else if (pt4) {
    if (w2) verify_ws_kernel<0, 1, 1, 0, 0, 0, 2><<<grid, 2 * NT, SMEM_WS, st>>>(p); else verify_ws_kernel<0, 1, 0, 0, 0, 0, 2><<<grid, 2 * NT, SMEM_WS, st>>>(p);
  } else if (p.page_shift == 0) {
    if (w2) verify_ws_kernel<0, 1, 1, 0, 1, 0, 2><<<grid, 2 * NT, SMEM_WS, st>>>(p); else verify_ws_kernel<0, 1, 0, 0, 1, 0, 2><<<grid, 2 * NT, SMEM_WS, st>>>(p);
  } else {
    if (w2) verify_ws_kernel<0, 1, 1, 0, 1, 1, 2><<<grid, 2 * NT, SMEM_WS, st>>>(p); else verify_ws_kernel<0, 1, 0, 0, 1, 1, 2><<<grid, 2 * NT, SMEM_WS, st>>>(p);
  }
}
// (mk_Lq16h) the merges of the (unit, head) virtual requests, their halves as the merge's heads (vm3 / vm at NKP 2).
void verify_merge_q16h(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor vlens, int64_t ctas, torch::Tensor qkv,
                       torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t q16b, int64_t q16l) {
  using namespace vq16h;
  const int B = 2 * (int)vlens.size(0);          // the virtual requests
  cudaLaunchConfig_t cfg = {};
  const bool few = B <= 16;
  cfg.gridDim = dim3((unsigned)(few ? B * vm3::HKV * (vm3::R / vm3::RPC) : B * vm::HKV * (vm::R / vm::RPC)), 1, 1);
  static int nsm = 0;
  if (!nsm) cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0);
  const int npass = (int)cfg.gridDim.x <= nsm ? 2 : 1;
  cfg.blockDim = dim3(few ? vm3::NT : vm::NT, 1, 1);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, few ? vm3::merge_kernel<2> : B > 32 ? vm::merge_kernel<1, 2> : vm::merge_kernel<0, 2>,
                     reinterpret_cast<const __half*>(o_part.data_ptr()), lse_part.data_ptr<float>(),
                     vlens.data_ptr<int>(), B, (int)ctas, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
                     (int64_t)qkv.stride(0), v_scale.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                     (int)hq, (float)eps, npass, (int)q16b, (int)q16l);
}
// (mk_Lq16h2) 33-1024 units (66-2048 virtual requests) as one z-grid call: verify_ws's chunks of <= 32 units (64 virtual
// requests) in one launch, the CTAs dealt to the chunks by their blocks (zsplit at NKP 2: p.num_splits = the units), each
// chunk's rows by the global unit (QHR); then one merge launch (grid y = the chunk).
void verify_full_q16hz(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor vlens,
                       torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
                       torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta,
                       int64_t nreal, int64_t L, torch::Tensor out, double eps) {
  using namespace vq16h;
  static bool attr = false;
  if (!attr) {
    void* fs[5] = {(void*)verify_ws_kernel<0, 1, 1, 0, 0, 0, 2, 1>, (void*)verify_ws_kernel<0, 1, 1, 0, 1, 0, 2, 1>,
                   (void*)verify_ws_kernel<0, 1, 1, 0, 1, 1, 2, 1>, (void*)verify_ws_kernel<0, 1, 1, 0, 1, 0, 2, 1, 1>,
                   (void*)verify_ws_kernel<0, 1, 1, 0, 1, 1, 2, 1, 1>};
    for (void* f : fs) cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_WS);
    attr = true;
  }
  Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = qkv.stride(0);
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = pt.data_ptr<int>();
  p.pt_stride = pt.stride(0);
  p.seq_lens = vlens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  TORCH_CHECK(o_part.scalar_type() == at::kHalf, "verify_full_q16hz: FP16 partials");
  p.o_part = reinterpret_cast<__half*>(o_part.data_ptr());
  p.lse_part = lse_part.data_ptr<float>();
  p.page_shift = 31 - __builtin_clz((unsigned)page);
  TORCH_CHECK(p.page_shift == 0 || (p.page_shift >= 2 && p.page_shift <= 6), "verify_full_q16hz: pages of 1 or 4..64 rows");
  p.ptw = (int)(pt.size(1) << p.page_shift);
  p.rowb = 128;
  p.split = 0; p.qk_scale = (float)qk_scale; p.hq = (int)hq;
  p.num_splits = (int)vlens.size(0);            // the call's units: each chunk works out its own (zsplit<2>)
  p.meta = meta.data_ptr<int>();
  p.pdl = 0;
  p.ptn = (int)nreal;
  p.lr16 = (int)L;
  p.out = out.numel() ? reinterpret_cast<__nv_bfloat16*>(out.data_ptr()) : nullptr; p.eps = (float)eps;   // (mk_Lq16hm) the merge inside
  TORCH_CHECK(!out.numel() || (out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.numel() == nreal * L * hq * 64), "(mk_Lq16hm) out");
  TORCH_CHECK(L >= 9 && L <= 256 && qkv.size(0) == nreal * L && pt.size(0) == nreal, "verify_full_q16hz: the block's own rows");
  TORCH_CHECK(p.num_splits >= 33 && p.num_splits <= 1024 && p.num_splits == (L + 15) / 16 * nreal, "verify_full_q16hz: 33-1024 units");
  TORCH_CHECK(num_splits >= (p.num_splits + 31) / 32, "verify_full_q16hz: a CTA a chunk at least");
  TORCH_CHECK(kc.numel() < ((int64_t)1 << 38), "verify_full_q16hz: caches under 256 GiB");
  const bool a64 = kc.numel() > ((int64_t)1 << 32);
  dim3 grid((unsigned)num_splits);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (a64 && p.page_shift == 0) verify_ws_kernel<0, 1, 1, 0, 1, 0, 2, 1, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p);
  else if (a64) verify_ws_kernel<0, 1, 1, 0, 1, 1, 2, 1, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p);
  else if (p.page_shift == 0 && (p.pt_stride & 3) == 0 && (reinterpret_cast<uintptr_t>(p.pt) & 15) == 0)
    verify_ws_kernel<0, 1, 1, 0, 0, 0, 2, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p);
  else if (p.page_shift == 0) verify_ws_kernel<0, 1, 1, 0, 1, 0, 2, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p);
  else verify_ws_kernel<0, 1, 1, 0, 1, 1, 2, 1><<<grid, 2 * NT, SMEM_WS, st>>>(p);
}
void verify_merge_q16hz(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor vlens, int64_t ctas, torch::Tensor qkv,
                        torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t q16b, int64_t q16l) {
  using namespace vq16h;
  const int nr = (int)vlens.size(0), nz = (nr + 31) / 32, maxv = 2 * ((nr + nz - 1) / nz);   // (units; virtual requests a chunk)
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(maxv * vm::HKV * (vm::R / vm::RPC)), (unsigned)nz, 1);
  cfg.blockDim = dim3(vm::NT, 1, 1);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, vm::merge_kernel<1, 2, 1>, reinterpret_cast<const __half*>(o_part.data_ptr()), lse_part.data_ptr<float>(),
                     vlens.data_ptr<int>(), nr, (int)ctas, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
                     (int64_t)qkv.stride(0), v_scale.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                     (int)hq, (float)eps, 1, (int)q16b, (int)q16l);
}
"""

_LQ16H_EXT = []
_EMPTY_BF16 = []


def _Lq16h_ext():
    if not _LQ16H_EXT:
        ext = None
        try:
            import hashlib
            import tempfile
            from torch.utils.cpp_extension import load_inline
            cuda = _Lq16h_src()
            tag = hashlib.sha1((_LQ16H_CPP + cuda).encode()).hexdigest()[:12]
            kw = dict(name=f"okc_Lq16h_{tag}", cpp_sources=_LQ16H_CPP, cuda_sources=cuda, functions=["qh_store", "verify_full_q16h", "verify_merge_q16h", "verify_full_q16hz", "verify_merge_q16hz"],
                      verbose=False, extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"])
            for extra in ({}, {"build_directory": None}):
                try:
                    if "build_directory" in extra:
                        extra = {"build_directory": tempfile.mkdtemp(prefix="okc_Lq16h_")}
                    ext = load_inline(**kw, **extra)
                    break
                except Exception as e:
                    print(f"okc: (Lq16h) CUDA build failed ({type(e).__name__}: {str(e)[:300]})", flush=True)
        except Exception as e:
            print(f"okc: (Lq16h) source not derived ({type(e).__name__}: {str(e)[:300]})", flush=True)
        _LQ16H_EXT.append(ext)
    return _LQ16H_EXT[0]


def _Lq16h_full(data):
    cfg = data["config"]
    B, L, hq, hkv, d, page = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    kc, vc, pt = data["k_cache"], data["v_cache"], data["page_table"]
    nu = -(-L // 16) * B
    if 1 <= (L & 15) <= 8 and 17 <= L <= 56:
        return None
    if nu > 1024 and 9 <= L <= 256 and not cfg["window"] and hkv == 2 and hq == 16 and B >= 2:
        return _Lgroup(data, _Lq16h_full, 1024 // -(-L // 16))
    if not (9 <= L <= 256 and not cfg["window"] and hkv == 2 and hq == 16 and d == 64 and 1 <= nu <= 1024
            and (page == 1 or 4 <= page <= 64) and page & (page - 1) == 0 and pt.dtype == torch.int32
            and kc.dtype == torch.float8_e4m3fn and vc.dtype == torch.float8_e4m3fn and kc.is_contiguous() and vc.is_contiguous()
            and kc.numel() < (1 << 38) and data["qkv"].dtype == torch.bfloat16 and data["seq_lens"].dtype == torch.int32
            and data["cache_loc"].dtype == torch.int64 and data["k_scale"].dtype == torch.float32
            and data["v_scale"].dtype == torch.float32):
        return None
    vext = _verify_ext()
    ext = _Lq16h_ext() if vext is not None else None
    if not _EMPTY_BF16:
        _EMPTY_BF16.append(torch.empty((0,), dtype=torch.bfloat16, device=data["qkv"].device))
    if ext is None:
        return None
    if pt.stride(1) != 1:
        pt = pt.contiguous()
    qkv = data["qkv"].reshape(B, L, -1)
    if not qkv.is_contiguous():
        qkv = qkv.contiguous()
    dev = qkv.device
    q2 = qkv.view(B * L, qkv.shape[2])
    loc = data["cache_loc"].reshape(-1).contiguous()
    ks, vs = data["k_scale"], data["v_scale"]
    if L > 16:
        vlens = torch.empty((nu,), dtype=torch.int32, device=dev)
        ext.qh_store(q2, loc, kc, vc, ks, vs, data["seq_lens"], vlens, hq, L)
    else:
        vlens = data["seq_lens"]
    nv = 2 * nu
    t = TUNE_VERIFY
    bk = nv * pt.shape[1] * page
    one_w = (nv == 2 and bk <= 220000) or (nv == 3 and bk <= 140000) or (nv == 4 and bk <= 100000)
    ctas = int((t["waves_b1"] if one_w else t["waves"]) * _num_sms(dev))
    ctas -= ctas & 1
    rows = (hq // hkv) * 8
    zg = nu > 32
    slots = ctas + (64 * -(-nu // 32) if zg else nv)
    o_part = torch.empty((slots * hkv * rows, d), dtype=torch.float16, device=dev)
    lse_part = torch.empty((slots * hkv * rows,), dtype=torch.float32, device=dev)
    meta = torch.empty((2 * nv,), dtype=torch.int32, device=dev)
    qk_scale = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    out = data["_out"] if "_out" in data else torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=dev)
    if 4 * nv < 3 * ctas:
        if zg:
            ext.verify_full_q16hz(q2, kc, vc, pt, vlens, loc, ks, vs, o_part, lse_part, page, ctas, qk_scale, hq, meta, B, L, _EMPTY_BF16[0], RMS_EPS)
            ext.verify_merge_q16hz(o_part, lse_part, vlens, ctas, q2, vs, out, hq, RMS_EPS, B, L)
        else:
            ext.verify_full_q16h(q2, kc, vc, pt, vlens, loc, ks, vs, o_part, lse_part, page, ctas, qk_scale, hq, meta, B, L, _EMPTY_BF16[0], RMS_EPS)
            ext.verify_merge_q16h(o_part, lse_part, vlens, ctas, q2, vs, out, hq, RMS_EPS, B, L)
        return out
    tgt = out
    if not out.is_contiguous():
        out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=dev)
    if zg:
        ext.verify_full_q16hz(q2, kc, vc, pt, vlens, loc, ks, vs, o_part, lse_part, page, ctas, qk_scale, hq, meta, B, L, out, RMS_EPS)
    else:
        ext.verify_full_q16h(q2, kc, vc, pt, vlens, loc, ks, vs, o_part, lse_part, page, ctas, qk_scale, hq, meta, B, L, out, RMS_EPS)
    if tgt is not out:
        tgt.copy_(out)
    return tgt


def _Lq16hd_src():
    R = _q27_rep
    s = _Lq16h_src()
    s = s[:s.index("}  // namespace vq16h\n")].replace("vq16h", "vq16hd")
    k0 = s.index("verify_ws_kernel(Params p) {")
    k1 = s.index("\ntemplate <int VP1", k0)
    m0 = s.index("namespace vm {", k1)
    w0 = s.index("namespace vm3w {", m0)
    head, K, KT, MH, MT = s[:k0], s[k0:k1], s[k1:m0], s[m0:w0], s[w0:]
    K = R(K, "      const uint8_t* kb = p.kc + pc * 16;   // (mk_Lq16h) the 128-byte row: only head b % 2's chunks are copied\n"
             "      const uint8_t* vb = p.vc + pc * 16;\n",
          "      const int dpp = (zlo + b / NKP) & 7;           // (mk_Lq16hd) the pair-lane's KV-head pair\n"
          "      const uint8_t* kb = p.kc + 128 * dpp + pc * 16;   // its 128-byte window of the 1 KB row (head b % 2's half copied)\n"
          "      const uint8_t* vb = p.vc + 128 * dpp + pc * 16;\n")
    K = R(K, "(uint32_t)er[i] * (uint32_t)ROWB + (uint32_t)(pc * 16)", "(uint32_t)er[i] * (uint32_t)(ROWB * 8) + (uint32_t)(128 * dpp + pc * 16)", 4)
    K = R(K, "(int64_t)(ok ? row : 0u) * ROWB + pc * 16", "(int64_t)(ok ? row : 0u) * (ROWB * 8) + 128 * dpp + pc * 16", 2)
    K = R(K, "const int* ptb = p.pt + (int64_t)(((ZG ? zlds(sb + OFF_Z + 8) : 0) + b / NKP) % p.ptn) * p.pt_stride;",
          "const int* ptb = p.pt + (int64_t)((((ZG ? zlds(sb + OFF_Z + 8) : 0) + b / NKP) >> 3) % p.ptn) * p.pt_stride;   // (mk_Lq16hd) the unit's request;")
    K = R(K, "QHR(zlo + b / NKP,", "QHR((zlo + b / NKP) >> 3,", 3)
    K = R(K, "  const int ne8 = tid & 7, nhh = b % NKP, ntok = tid >> 3;",
          "  const int ne8 = tid & 7, nhh = 2 * ((zlo + b / NKP) & 7) + b % NKP, ntok = tid >> 3;   // (mk_Lq16hd) KV head kh")
    K = R(K, "    nvv = *reinterpret_cast<const uint4*>(krow + HKV * D);", "    nvv = *reinterpret_cast<const uint4*>(krow + 16 * D);   // (mk_Lq16hd) dp's 16 key heads")
    K = R(K, "p.kc + ncrow * ROWB + byte)", "p.kc + ncrow * (ROWB * 8) + byte)")
    K = R(K, "p.vc + ncrow * ROWB + byte)", "p.vc + ncrow * (ROWB * 8) + byte)")
    K = R(K, "* p.qkv_stride + (b % NKP) * G * D),", "* p.qkv_stride + (2 * ((zlo + b / NKP) & 7) + b % NKP) * G * D),   /* (mk_Lq16hd) kh */")
    if "(mk_Lq16hm)" in K:
        K = R(K, "      const int unit = zlo + b / NKP, tq = r / G, hpos =", "      const int unit = (zlo + b / NKP) >> 3, tq = r / G, hpos =")
        K = R(K, "        const int qh = G * mem + r % G;", "        const int qh = G * (2 * ((zlo + b / NKP) & 7) + mem) + r % G;   // (mk_Lq16hd) kh's query heads")
        K = R(K, "(p.hq + 2 * HKV) * D + qh * D);", "(p.hq + 32) * D + qh * D);   /* (mk_Lq16hd) dp's gate */")
    MH = R(MH, "  const int hu = zq0 + b / NKP, hpos =", "  const int pl = zq0 + b / NKP, hu = pl >> 3, hpos =")
    MH = R(MH, "  const int hu = b / NKP, hpos =", "  const int pl = b / NKP, hu = pl >> 3, hpos =")
    MH = R(MH, "qh = G * (b % NKP) + r % G;", "qh = G * (2 * (pl & 7) + b % NKP) + r % G;   /* (mk_Lq16hd) kh's query heads */", 2)
    MH = R(MH, "(hq + 2 * HKV) * D + qh * D + 8 * e);", "(hq + 32) * D + qh * D + 8 * e);   /* (mk_Lq16hd) dp's gate */", 2)
    st = _LQ16_STORE
    st = R(st, "q16_store_kernel(", "hd_store_kernel(")
    st = R(st, "  const int b = blockIdx.x, tid = threadIdx.x;\n", "  const int b = blockIdx.x, tid = threadIdx.x, pr = blockIdx.z;   // (mk_Lq16hd) KV-head pair pr\n")
    st = R(st, "  if (blockIdx.y == 0 && tid < (L + 7) / 8) vlens[tid * B + b] = seq_lens[b] + min(8 * tid, L - 8);",
           "  if (blockIdx.y == 0 && tid < (L + 15) / 16) vlens[(tid * B + b) * 8 + pr] = seq_lens[b] + max(0, min(16 * tid, L - 16));   // (mk_Lq16hd)")
    st = R(st, "  const bool real = ntok < L - 8;", "  const bool real = ntok < L - 16;           // (mk_Lq16hd) every later unit's cached keys")
    st = R(st, "(hq + nhh) * D + ne8 * 8;", "(hq + 2 * pr + nhh) * D + ne8 * 8;   // (mk_Lq16hd) the pair's key heads")
    st = R(st, "nvv = *reinterpret_cast<const uint4*>(krow + HKV * D);", "nvv = *reinterpret_cast<const uint4*>(krow + 16 * D);")
    st = R(st, "    const int byte = nhh * D + ne8 * 8;\n", "    const int byte = (2 * pr + nhh) * D + ne8 * 8;   // (mk_Lq16hd) 16 heads x 64 bytes a row\n")
    st = R(st, "ncrow * ROWB + byte", "ncrow * 1024 + byte", 2)
    return _Lvc2s_post(head + K + KT + MH + MT + st + "}  // namespace vq16hd\n" + _Lq16hd_ent())


def _Lq16hd_ent():
    R = _q27_rep
    e = _LQ16H_ENT
    e = e[e.index("// (mk_Lq16h) one verify_ws call over"):]
    for f in ("verify_full_q16hz", "verify_merge_q16hz", "verify_full_q16h", "verify_merge_q16h"):
        e = R(e, f"void {f}(", f"void {f.replace('q16h', 'q16hd')}(")
    e = R(e, "  using namespace vq16h;", "  using namespace vq16hd;", 4)
    e = R(e, "  p.rowb = 128;", "  p.rowb = 1024;                                // (mk_Lq16hd) a dp row: 16 KV heads x 64 bytes", 2)
    e = R(e, "vlens.size(0) == (L + 15) / 16 * nreal && pt.size(0) == nreal,", "vlens.size(0) == 8 * ((L + 15) / 16) * nreal && pt.size(0) == nreal,")
    e = R(e, "p.num_splits == (L + 15) / 16 * nreal, \"verify_full_q16hz: 33-1024 units\");",
          "p.num_splits == 8 * ((L + 15) / 16) * nreal, \"verify_full_q16hdz: 33-1024 pair-lanes\");")
    return _LQ16HD_STORE_ENT + e


_LQ16HD_STORE_ENT = r"""
// (mk_Lq16hd) tokens 0 .. L-17 of every request's block, all 16 KV heads (grid z: the pair), and the 8 U B pair-lane lengths.
void hd_store(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale,
              torch::Tensor v_scale, torch::Tensor seq_lens, torch::Tensor vlens, int64_t hq, int64_t L) {
  using namespace vq16hd;
  const int B = (int)seq_lens.size(0);
  TORCH_CHECK(L >= 9 && L <= 256 && qkv.size(0) == B * L && vlens.size(0) == 8 * ((L + 15) / 16) * B, "hd_store: blocks of 9-256 tokens");
  hd_store_kernel<<<dim3(B, (unsigned)max(1, (int)(L - 16 + 7) / 8), 8), NT, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), qkv.stride(0), cache_loc.data_ptr<int64_t>(),
      reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()), k_scale.data_ptr<float>(),
      v_scale.data_ptr<float>(), seq_lens.data_ptr<int>(), vlens.data_ptr<int>(), (int)hq, (int)L, B);
}
"""

_LQ16HD_CPP = r"""#include <torch/extension.h>
void hd_store(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale,
torch::Tensor v_scale, torch::Tensor seq_lens, torch::Tensor vlens, int64_t hq, int64_t L);
void verify_full_q16hd(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor vlens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta,
int64_t nreal, int64_t L, torch::Tensor out, double eps);
void verify_merge_q16hd(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor vlens, int64_t ctas, torch::Tensor qkv,
torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t q16b, int64_t q16l);
void verify_full_q16hdz(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor vlens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor o_part,
torch::Tensor lse_part, int64_t page, int64_t num_splits, double qk_scale, int64_t hq, torch::Tensor meta,
int64_t nreal, int64_t L, torch::Tensor out, double eps);
void verify_merge_q16hdz(torch::Tensor o_part, torch::Tensor lse_part, torch::Tensor vlens, int64_t ctas, torch::Tensor qkv,
torch::Tensor v_scale, torch::Tensor out, int64_t hq, double eps, int64_t q16b, int64_t q16l);
"""

_LQ16HD_EXT = []


def _Lq16hd_ext():
    if not _LQ16HD_EXT:
        ext = None
        try:
            import hashlib
            import tempfile
            from torch.utils.cpp_extension import load_inline
            cuda = _Lq16hd_src()
            tag = hashlib.sha1((_LQ16HD_CPP + cuda).encode()).hexdigest()[:12]
            kw = dict(name=f"okc_Lq16hd_{tag}", cpp_sources=_LQ16HD_CPP, cuda_sources=cuda, functions=["hd_store", "verify_full_q16hd", "verify_merge_q16hd", "verify_full_q16hdz", "verify_merge_q16hdz"],
                      verbose=False, extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"])
            for extra in ({}, {"build_directory": None}):
                try:
                    if "build_directory" in extra:
                        extra = {"build_directory": tempfile.mkdtemp(prefix="okc_Lq16hd_")}
                    ext = load_inline(**kw, **extra)
                    break
                except Exception as e:
                    print(f"okc: (Lq16hd) CUDA build failed ({type(e).__name__}: {str(e)[:300]})", flush=True)
        except Exception as e:
            print(f"okc: (Lq16hd) source not derived ({type(e).__name__}: {str(e)[:300]})", flush=True)
        _LQ16HD_EXT.append(ext)
    return _LQ16HD_EXT[0]


def _Lq16hd_full(data):
    cfg = data["config"]
    B, L, hq, hkv, d, page = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    kc, vc, pt = data["k_cache"], data["v_cache"], data["page_table"]
    if 1 <= (L & 15) <= 8 and 17 <= L <= 56:
        return None
    npl = 8 * -(-L // 16) * B
    if npl > 1024 and 9 <= L <= 256 and not cfg["window"] and hkv == 16 and hq == 128 and B >= 2:
        return _Lgroup(data, _Lq16hd_full, 128 // -(-L // 16))
    if not (9 <= L <= 256 and not cfg["window"] and hkv == 16 and hq == 128 and d == 64 and 1 <= npl <= 1024
            and (page == 1 or 4 <= page <= 64) and page & (page - 1) == 0 and pt.dtype == torch.int32
            and kc.dtype == torch.float8_e4m3fn and vc.dtype == torch.float8_e4m3fn and kc.is_contiguous() and vc.is_contiguous()
            and kc.numel() < (1 << 38) and data["qkv"].dtype == torch.bfloat16 and data["seq_lens"].dtype == torch.int32
            and data["cache_loc"].dtype == torch.int64 and data["k_scale"].dtype == torch.float32
            and data["v_scale"].dtype == torch.float32):
        return None
    vext = _verify_ext()
    ext = _Lq16hd_ext() if vext is not None else None
    if ext is None:
        return None
    if pt.stride(1) != 1:
        pt = pt.contiguous()
    qkv = data["qkv"].reshape(B, L, -1)
    if not qkv.is_contiguous():
        qkv = qkv.contiguous()
    dev = qkv.device
    q2 = qkv.view(B * L, qkv.shape[2])
    loc = data["cache_loc"].reshape(-1).contiguous()
    ks, vs = data["k_scale"], data["v_scale"]
    vlens = torch.empty((npl,), dtype=torch.int32, device=dev)
    ext.hd_store(q2, loc, kc, vc, ks, vs, data["seq_lens"], vlens, hq, L)
    nv = 2 * npl
    ctas = int(TUNE_VERIFY["waves"] * _num_sms(dev))
    ctas -= ctas & 1
    zg = npl > 32
    slots = ctas + (64 * -(-npl // 32) if zg else nv)
    rows = (hq // hkv) * 8
    o_part = torch.empty((slots * 2 * rows, d), dtype=torch.float16, device=dev)
    lse_part = torch.empty((slots * 2 * rows,), dtype=torch.float32, device=dev)
    meta = torch.empty((2 * nv,), dtype=torch.int32, device=dev)
    qk_scale = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    out = data["_out"] if "_out" in data else torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=dev)
    if not _EMPTY_BF16:
        _EMPTY_BF16.append(torch.empty((0,), dtype=torch.bfloat16, device=dev))
    if 4 * nv < 3 * ctas:
        if zg:
            ext.verify_full_q16hdz(q2, kc, vc, pt, vlens, loc, ks, vs, o_part, lse_part, page, ctas, qk_scale, hq, meta, B, L, _EMPTY_BF16[0], RMS_EPS)
            ext.verify_merge_q16hdz(o_part, lse_part, vlens, ctas, q2, vs, out, hq, RMS_EPS, B, L)
        else:
            ext.verify_full_q16hd(q2, kc, vc, pt, vlens, loc, ks, vs, o_part, lse_part, page, ctas, qk_scale, hq, meta, B, L, _EMPTY_BF16[0], RMS_EPS)
            ext.verify_merge_q16hd(o_part, lse_part, vlens, ctas, q2, vs, out, hq, RMS_EPS, B, L)
        return out
    tgt = out
    if not out.is_contiguous():
        out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=dev)
    if zg:
        ext.verify_full_q16hdz(q2, kc, vc, pt, vlens, loc, ks, vs, o_part, lse_part, page, ctas, qk_scale, hq, meta, B, L, out, RMS_EPS)
    else:
        ext.verify_full_q16hd(q2, kc, vc, pt, vlens, loc, ks, vs, o_part, lse_part, page, ctas, qk_scale, hq, meta, B, L, out, RMS_EPS)
    if tgt is not out:
        tgt.copy_(out)
    return tgt


def _Lsq16_sw(t):
    R = _q27_rep
    t = R(t, "  int page_shift;                                // (mk_Lsvkpg) log2 of the page size (svk_kernel<C, 1>)\n};",
          "  int page_shift;                                // (mk_Lsvkpg) log2 of the page size (svk_kernel<C, 1>)\n"
          "  int ptn, lr16;                                 // (mk_Lsq16) the real requests B and the block's tokens L (9-16)\n};\n"
          "// (mk_Lsq16, mk_Lsqadj2) virtual request q = b n + c (request-major): request q / n, from token min(8 (q % n), L - 8)\n"
          "#define SQN ((p.lr16 + 7) >> 3)\n"
          "#define SQROW(q, t) ((int64_t)((q) / SQN) * p.lr16 + min(8 * ((q) % SQN), p.lr16 - 8) + (t))")
    t = R(t, "const int* ptb = p.pt + (int64_t)b * p.pt_stride;", "const int* ptb = p.pt + (int64_t)(b / SQN) * p.pt_stride;   // (mk_Lsq16, mk_Lsqadj2) request q / n")
    t = R(t, '"l"(p.qkv + (int64_t)(b * L + t) * p.qkv_stride)', '"l"(p.qkv + SQROW(b, t) * p.qkv_stride)')
    t = R(t, "p.qkv + (int64_t)(b * L + ftok) * p.qkv_stride", "p.qkv + SQROW(b, ftok) * p.qkv_stride")
    t = R(t, "p.qkv + (int64_t)(b * L + ntok) * p.qkv_stride", "p.qkv + SQROW(b, ntok) * p.qkv_stride")
    t = R(t, "ncrow = p.cache_loc[b * L + ntok];", "ncrow = p.cache_loc[SQROW(b, ntok)];")
    t = R(t, "    if (fown) {\n      __nv_bfloat16* dst = p.out + ((int64_t)b * L + ftok) * p.hq * D",
          "    if (fown && min(8 * (b % SQN), p.lr16 - 8) + ftok >= 8 * (b % SQN)) {   // (mk_Lsq16, mk_Lq64, mk_Lsqadj2) rows no earlier chunk holds\n"
          "      __nv_bfloat16* dst = p.out + SQROW(b, ftok) * p.hq * D")
    if "b * L" in t:
        raise RuntimeError("(mk_Lsq16) svk: a row by b * L left")
    end = "}  // namespace\n\n}  // namespace swc\n"
    st = R(_LSQ16_STORE, "vlens[tid * B + b] = seq + min(8 * tid, Lr - 8);",
           "vlens[b * ((Lr + 7) / 8) + tid] = seq + min(8 * tid, Lr - 8);   // (mk_Lsqadj2) request-major")
    t = R(t, end, st + end)
    return t


_LSQ16_STORE = r"""
// (mk_Lsq16) tokens 0 .. L-9 of request b's block (chunk 1's cached keys) to the cache with svk's own new-key arithmetic
// (thread = (token n, head hh, eighth e8), 8 dims; the row sum's shuffles, rsqrtf, rope_cs at seq + n on c_inv_freq's
// pairs 4 e8 .. 4 e8 + 3, E4M3 packing), and the 2B virtual lengths seq_lens[b] + c (L - 8). p.seq_lens: the real ones.
// No early return: the shuffles need every lane.
__global__ void __launch_bounds__(NT) sq16_store_kernel(Params p, int* vlens) {
  const int b = blockIdx.x, tid = threadIdx.x;
  const int B = p.ptn, Lr = p.lr16;
  const int seq = p.seq_lens[b];
  if (blockIdx.y == 0 && tid < (Lr + 7) / 8) vlens[tid * B + b] = seq + min(8 * tid, Lr - 8);   // (mk_Lq64) n chunks
  const int ne8 = tid & 7, nhh = (tid >> 3) & 1, ntok = 8 * blockIdx.y + (tid >> 4);   // (mk_Lq64) token group y
  const bool real = ntok < Lr - 8;
  const float k_scale = *p.k_scale, v_scale = *p.v_scale;
  uint4 nkk = make_uint4(0, 0, 0, 0), nvv = make_uint4(0, 0, 0, 0);
  int64_t ncrow = 0;
  if (real) {
    const __nv_bfloat16* krow = p.qkv + (int64_t)(b * Lr + ntok) * p.qkv_stride + (p.hq + nhh) * D + ne8 * 8;
    nkk = *reinterpret_cast<const uint4*>(krow);
    nvv = *reinterpret_cast<const uint4*>(krow + HKV * D);
    ncrow = p.cache_loc[b * Lr + ntok];
  }
  const float4 nkf = make_float4(c_inv_freq[4 * ne8], c_inv_freq[4 * ne8 + 1], c_inv_freq[4 * ne8 + 2], c_inv_freq[4 * ne8 + 3]);
  const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&nkk);
  const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&nvv);
  float ss = 0.f;
#pragma unroll
  for (int e2 = 0; e2 < 4; ++e2) { const float2 f = __bfloat1622float2(k2[e2]); ss += f.x * f.x + f.y * f.y; }
  ss += __shfl_xor_sync(0xffffffff, ss, 1);
  ss += __shfl_xor_sync(0xffffffff, ss, 2);
  ss += __shfl_xor_sync(0xffffffff, ss, 4);
  const float kr = rsqrtf(ss / D + 1e-5f) / k_scale, vi = 1.f / v_scale;
  uint32_t nkq[2], nvq[2];
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    float2 a0 = __bfloat1622float2(k2[2 * c]), a1 = __bfloat1622float2(k2[2 * c + 1]);
    const float2 b0 = __bfloat1622float2(v2[2 * c]), b1 = __bfloat1622float2(v2[2 * c + 1]);
    float cc, sn;
    rope_cs(seq + ntok, c ? nkf.z : nkf.x, cc, sn);
    a0 = make_float2(a0.x * cc - a0.y * sn, a0.x * sn + a0.y * cc);
    rope_cs(seq + ntok, c ? nkf.w : nkf.y, cc, sn);
    a1 = make_float2(a1.x * cc - a1.y * sn, a1.x * sn + a1.y * cc);
    nkq[c] = f32x2_to_e4m3x2(a0.x * kr, a0.y * kr) | (f32x2_to_e4m3x2(a1.x * kr, a1.y * kr) << 16);
    nvq[c] = f32x2_to_e4m3x2(b0.x * vi, b0.y * vi) | (f32x2_to_e4m3x2(b1.x * vi, b1.y * vi) << 16);
  }
  if (real) {
    const int byte = nhh * D + ne8 * 8;
    *reinterpret_cast<uint2*>(p.kc + ncrow * ROWB + byte) = make_uint2(nkq[0], nkq[1]);
    *reinterpret_cast<uint2*>(p.vc + ncrow * ROWB + byte) = make_uint2(nvq[0], nvq[1]);
  }
}
"""

_LSQ16_CPP = r"""#include <torch/extension.h>
std::vector<int64_t> slide_verify_wg_sq16_clusters();
void slide_verify_wg_sq16(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out,
int64_t window, double qk_scale, int64_t hq, int64_t csize, int64_t page_shift, int64_t L,
torch::Tensor vlens);
"""

_LSQ16_ENT = r"""
// (mk_Lsq16) tp8 sliding verify blocks of L = 9-16 tokens: the store of tokens 0 .. L-9 and the 2B lengths, then one
// swc::svk_kernel launch over the 2B in-place virtual requests
std::vector<int64_t> slide_verify_wg_sq16_clusters() {
  return {swc::max_clusters<7>(), swc::max_clusters<8>(), swc::max_clusters<11>(), swc::max_clusters<4>(), swc::max_clusters<5>(),
          swc::max_clusters<6>()};
}

void slide_verify_wg_sq16(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
                          torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out,
                          int64_t window, double qk_scale, int64_t hq, int64_t csize, int64_t page_shift, int64_t L,
                          torch::Tensor vlens) {
  const int B = (int)seq_lens.size(0);
  TORCH_CHECK(L >= 9 && L <= 256 && B >= 1 && qkv.size(0) == B * L && vlens.size(0) == (L + 7) / 8 * B && pt.size(0) == B,   // (mk_Lq64; mk_Lq16b1)
              "slide_verify_wg_sq16: blocks of 9-16 tokens, 2+ requests");
  TORCH_CHECK(hq == 16 && kc.size(-1) * kc.size(-2) == 128 && vc.size(-1) * vc.size(-2) == 128, "slide_verify_wg_sq16: tp8");
  swc::Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = qkv.stride(0);
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = pt.data_ptr<int>();
  p.pt_stride = pt.stride(0);
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.window = (int)window; p.qk_scale = (float)qk_scale; p.hq = (int)hq;
  p.rowb = 128;
  p.page_shift = (int)page_shift;
  p.ptn = B; p.lr16 = (int)L;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  swc::sq16_store_kernel<<<dim3(B, (unsigned)((L - 8 + 7) / 8)), swc::NT, 0, stream>>>(p, vlens.data_ptr<int>());   // (mk_Lq64)
  p.seq_lens = vlens.data_ptr<int>();            // the virtual requests' lengths
  const int vbatch = (int)((L + 7) / 8) * B;     // (mk_Lq64) n chunks a request
  if (csize == 11) { if (page_shift) swc::launch<11, 1>(p, vbatch, stream); else swc::launch<11>(p, vbatch, stream); }
  else if (csize == 8) { if (page_shift) swc::launch<8, 1>(p, vbatch, stream); else swc::launch<8>(p, vbatch, stream); }
  else if (csize == 6) { if (page_shift) swc::launch<6, 1>(p, vbatch, stream); else swc::launch<6>(p, vbatch, stream); }
  else if (csize == 5) { if (page_shift) swc::launch<5, 1>(p, vbatch, stream); else swc::launch<5>(p, vbatch, stream); }
  else if (csize == 4) { if (page_shift) swc::launch<4, 1>(p, vbatch, stream); else swc::launch<4>(p, vbatch, stream); }
  else { if (page_shift) swc::launch<7, 1>(p, vbatch, stream); else swc::launch<7>(p, vbatch, stream); }
}
"""


def _Lsq16_src():
    s = _SLIDE_CUDA
    top = s[:s.index("namespace {\n")]
    return _Lsvk2b_src(_Lsvk2_src(top + _Lsq16_sw(_q27_ns(s, "sw", "swc")) + _LSQ16_ENT))


_LSQ16_EXT = {}
_LSQ16_CL = []


def _Lsq16_ext(theta):
    if theta not in _LSQ16_EXT:
        ext = None
        try:
            import hashlib
            import tempfile
            from torch.utils.cpp_extension import load_inline
            dev = "cpu" if torch.cuda.is_current_stream_capturing() else "cuda"
            inv = (1.0 / (theta ** (torch.arange(0, 64, 2, device=dev).float() / 64))).tolist()
            cuda = _Lsq16_src().replace("__INVF__", ", ".join(float(x).hex() + "f" for x in inv))
            tag = hashlib.sha1((_LSQ16_CPP + cuda).encode()).hexdigest()[:12]
            kw = dict(name=f"okc_Lsq16_{tag}", cpp_sources=_LSQ16_CPP, cuda_sources=cuda,
                      functions=["slide_verify_wg_sq16", "slide_verify_wg_sq16_clusters"], verbose=False,
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"])
            for extra in ({}, {"build_directory": None}):
                try:
                    if "build_directory" in extra:
                        extra = {"build_directory": tempfile.mkdtemp(prefix="okc_Lsq16_")}
                    ext = load_inline(**kw, **extra)
                    break
                except Exception as e:
                    print(f"okc: (Lsq16) CUDA build failed ({type(e).__name__}: {str(e)[:300]})", flush=True)
        except Exception as e:
            print(f"okc: (Lsq16) source not derived ({type(e).__name__}: {str(e)[:300]})", flush=True)
        _LSQ16_EXT[theta] = ext
    return _LSQ16_EXT[theta]


_LSQHS_CPP = r"""#include <torch/extension.h>
std::vector<int64_t> slide_verify_wg_sqhs_clusters();
void slide_verify_wg_sqhs(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out,
int64_t window, double qk_scale, int64_t hq, int64_t csize, int64_t page_shift, int64_t L,
torch::Tensor vlens);
"""

_LSQHS_ENT = r"""
// (mk_Lsqhs) mk_Lsq16's one call on swhc, the head-split copy: sizes 8 / 10 / 12.
// (mk_Lsvkhc) capacities in requests at once (a per-head size's clusters / 2)
std::vector<int64_t> slide_verify_wg_sqhs_clusters() {
  return {(swhc::max_clusters<8>() / (swhc::CC<8>::HC ? 2 : 1)), (swhc::max_clusters<10>() / (swhc::CC<10>::HC ? 2 : 1)), (swhc::max_clusters<12>() / (swhc::CC<12>::HC ? 2 : 1))};
}

void slide_verify_wg_sqhs(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
                          torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out,
                          int64_t window, double qk_scale, int64_t hq, int64_t csize, int64_t page_shift, int64_t L,
                          torch::Tensor vlens) {
  const int B = (int)seq_lens.size(0);
  TORCH_CHECK(L >= 9 && L <= 256 && B >= 1 && qkv.size(0) == B * L && vlens.size(0) == (L + 7) / 8 * B && pt.size(0) == B,   // (mk_Lq64; mk_Lq16b1)
              "slide_verify_wg_sqhs: blocks of 9-16 tokens, 2+ requests");
  TORCH_CHECK(hq == 16 && kc.size(-1) * kc.size(-2) == 128 && vc.size(-1) * vc.size(-2) == 128, "slide_verify_wg_sqhs: tp8");
  swhc::Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = qkv.stride(0);
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = pt.data_ptr<int>();
  p.pt_stride = pt.stride(0);
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.window = (int)window; p.qk_scale = (float)qk_scale; p.hq = (int)hq;
  p.rowb = 128;
  p.page_shift = (int)page_shift;
  p.ptn = B; p.lr16 = (int)L;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  swhc::sq16_store_kernel<<<dim3(B, (unsigned)((L - 8 + 7) / 8)), swhc::NT, 0, stream>>>(p, vlens.data_ptr<int>());   // (mk_Lq64)
  p.seq_lens = vlens.data_ptr<int>();            // the virtual requests' lengths
  const int vbatch = (int)((L + 7) / 8) * B;     // (mk_Lq64) n chunks a request
  if (csize == 8) { if (page_shift) swhc::launch<8, 1>(p, vbatch, stream); else swhc::launch<8>(p, vbatch, stream); }
  else if (csize == 10) { if (page_shift) swhc::launch<10, 1>(p, vbatch, stream); else swhc::launch<10>(p, vbatch, stream); }
  else if (csize == 12) { if (page_shift) swhc::launch<12, 1>(p, vbatch, stream); else swhc::launch<12>(p, vbatch, stream); }
  else TORCH_CHECK(false, "slide_verify_wg_sqhs: a size swhc does not build");
}
"""

_LSQHS_TAB = [(4, 19, 12), (20, 23, 10), (24, 27, 8)]
_LSQHS_SIZES = (8, 10, 12)


def _Lsqhs_src():
    s = _SLIDE_CUDA
    top = s[:s.index("namespace {\n")]
    t = _Lsq16_sw(_q27_ns(s, "sw", "swc"))
    if t.count("namespace swc") != 2:
        raise RuntimeError("(mk_Lsqhs) swc's namespace lines")
    return top + _Lsvkhs_sw(t.replace("namespace swc", "namespace swhc")) + _LSQHS_ENT


_LSQHS_EXT = {}
_LSQHS_CL = []


def _Lsqhs_ext(theta):
    if theta not in _LSQHS_EXT:
        ext = None
        try:
            import hashlib
            import tempfile
            from torch.utils.cpp_extension import load_inline
            dev = "cpu" if torch.cuda.is_current_stream_capturing() else "cuda"
            inv = (1.0 / (theta ** (torch.arange(0, 64, 2, device=dev).float() / 64))).tolist()
            cuda = _Lsqhs_src().replace("__INVF__", ", ".join(float(x).hex() + "f" for x in inv))
            tag = hashlib.sha1((_LSQHS_CPP + cuda).encode()).hexdigest()[:12]
            kw = dict(name=f"okc_Lsqhs_{tag}", cpp_sources=_LSQHS_CPP, cuda_sources=cuda,
                      functions=["slide_verify_wg_sqhs", "slide_verify_wg_sqhs_clusters"], verbose=False,
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"])
            for extra in ({}, {"build_directory": None}):
                try:
                    if "build_directory" in extra:
                        extra = {"build_directory": tempfile.mkdtemp(prefix="okc_Lsqhs_")}
                    ext = load_inline(**kw, **extra)
                    break
                except Exception as e:
                    print(f"okc: (Lsqhs) CUDA build failed ({type(e).__name__}: {str(e)[:300]})", flush=True)
        except Exception as e:
            print(f"okc: (Lsqhs) source not derived ({type(e).__name__}: {str(e)[:300]})", flush=True)
        _LSQHS_EXT[theta] = ext
    return _LSQHS_EXT[theta]


def _Lsq16(data):
    cfg = data["config"]
    B, L, hq, hkv, d, P, W = (cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"],
                              cfg["page_size"], cfg["window"])
    theta = cfg["rope_theta"]
    if not ((9 <= L <= 256 or L == 8 and B >= _LSVK2_B8) and W and theta and W - 1 <= 2048 and hq == 16 and hkv == 2 and d == 64 and P >= 1 and P & (P - 1) == 0
            and (2 <= B or L >= 17) and -(-L // 8) * B <= 65535):
        return None
    qkv, kc, vc, pt = data["qkv"], data["k_cache"], data["v_cache"], data["page_table"]
    if not (kc.is_contiguous() and vc.is_contiguous() and kc.dtype == torch.float8_e4m3fn and vc.dtype == torch.float8_e4m3fn
            and kc.shape == vc.shape and kc.shape[-2] * kc.shape[-1] == 128 and qkv.dtype == torch.bfloat16
            and pt.dtype == torch.int32 and data["seq_lens"].dtype == torch.int32 and data["cache_loc"].dtype == torch.int64
            and data["k_scale"].dtype == torch.float32 and data["v_scale"].dtype == torch.float32):
        return None
    qkv2 = qkv.reshape(B * L, -1)
    if qkv2.stride(1) != 1 or qkv2.stride(0) % 8 or qkv2.data_ptr() % 16:
        return None
    ext = _Lsq16_ext(theta)
    if ext is None:
        return None
    if pt.stride(1) != 1:
        pt = pt.contiguous()
    if not _LSQ16_CL:
        _LSQ16_CL.append(list(ext.slide_verify_wg_sq16_clusters()))
    m7, m8, m11, m4, m5, m6, m2 = _LSQ16_CL[0]
    vb = -(-L // 8) * B
    hs = next((c for lo, hi, c in _LSQHS_TAB if lo <= vb <= hi), 0) if L >= 9 else 0
    exh = _Lsqhs_ext(theta) if hs else None
    if exh is not None:
        if not _LSQHS_CL:
            _LSQHS_CL.append(list(exh.slide_verify_wg_sqhs_clusters()))
        if vb <= dict(zip(_LSQHS_SIZES, _LSQHS_CL[0]))[hs]:
            out = data["_out"] if "_out" in data else torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=qkv.device)
            vlens = torch.empty((vb,), dtype=torch.int32, device=qkv.device)
            qk_scale = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
            exh.slide_verify_wg_sqhs(qkv2, kc, vc, pt, data["seq_lens"], data["cache_loc"], data["k_scale"], data["v_scale"],
                                     out, W, qk_scale, hq, hs, P.bit_length() - 1, L, vlens)
            return out
    cs = 0
    if 17 <= vb <= 32 and _num_sms(torch.cuda.current_device()) == 132:
        c, m = (6, m6) if vb == 17 else (5, m5) if vb <= 22 else (7, m7)
        cs = c if vb <= m else 0
    if not cs:
        for c, m in ((11, m11), (8, m8), (7, m7)) + (((6, m6), (5, m5), (4, m4)) if vb > 32 else ()):
            if vb <= m:
                cs = c
                break
    if not cs:
        cs = 7 if vb <= 64 or m4 <= 0 or m5 <= 0 else 5 if -(-vb // m5) == -(-vb // m4) else 4
    cs = _Lsvk2_cs(vb, cs, m2, m4)
    out = data["_out"] if "_out" in data else torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=qkv.device)
    vlens = torch.empty((vb,), dtype=torch.int32, device=qkv.device)
    qk_scale = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    ext.slide_verify_wg_sq16(qkv2, kc, vc, pt, data["seq_lens"], data["cache_loc"], data["k_scale"], data["v_scale"], out, W,
                             qk_scale, hq, cs, P.bit_length() - 1, L, vlens)
    return out


def _Lsq16d_sw(t):
    R = _q27_rep
    t = R(t, "  int page_shift;                                // (mk_Lsvkpg) log2 of the page size (svk_kernel<C, 1>)\n};",
          "  int page_shift;                                // (mk_Lsvkpg) log2 of the page size (svk_kernel<C, 1>)\n"
          "  int ptn, lr16;                                 // (mk_Lsq16d) the real requests B and the block's tokens L (9-64)\n};\n"
          "// (mk_Lsq16d, mk_Lsqadj) chunk-request q = b n + c (request-major): request q / n, from token min(8 (q % n), L - 8)\n"
          "#define SQN ((p.lr16 + 7) >> 3)\n"
          "#define SQROW(q, t) ((int64_t)((q) / SQN) * p.lr16 + min(8 * ((q) % SQN), p.lr16 - 8) + (t))")
    t = R(t, "p.pt + (int64_t)rb * p.pt_stride", "p.pt + (int64_t)(rb / SQN) * p.pt_stride   /* (mk_Lsqadj) */")
    t = R(t, '"l"(p.qkv + (int64_t)(rb * L + t) * p.qkv_stride + pr * 16 * D)', '"l"(p.qkv + SQROW(rb, t) * p.qkv_stride + pr * 16 * D)')
    t = R(t, "p.qkv + (int64_t)(rb * L + ftok) * p.qkv_stride", "p.qkv + SQROW(rb, ftok) * p.qkv_stride")
    t = R(t, "p.qkv + (int64_t)(rb * L + ntok) * p.qkv_stride", "p.qkv + SQROW(rb, ntok) * p.qkv_stride")
    t = R(t, "ncrow = p.cache_loc[rb * L + ntok];", "ncrow = p.cache_loc[SQROW(rb, ntok)];")
    t = R(t, "    if (fown) {\n      __nv_bfloat16* dst = p.out + ((int64_t)rb * L + ftok) * p.hq * D",
          "    if (fown && min(8 * (rb % SQN), p.lr16 - 8) + ftok >= 8 * (rb % SQN)) {   // (mk_Lsq16d, mk_Lsqadj) rows no earlier chunk holds\n"
          "      __nv_bfloat16* dst = p.out + SQROW(rb, ftok) * p.hq * D")
    if "rb * L" in t:
        raise RuntimeError("(mk_Lsq16d) svk: a row by rb * L left")
    st = _LSQ16_STORE
    st = R(st, "sq16_store_kernel(Params p, int* vlens)", "sq16d_store_kernel(Params p, int* vlens)")
    st = R(st, "  const int b = blockIdx.x, tid = threadIdx.x;\n",
           "  const int b = blockIdx.x, tid = threadIdx.x, pr = blockIdx.z;   // (mk_Lsq16d) KV-head pair pr\n")
    st = R(st, "  if (blockIdx.y == 0 && tid < (Lr + 7) / 8)", "  if (blockIdx.y == 0 && pr == 0 && tid < (Lr + 7) / 8)")
    st = R(st, "vlens[tid * B + b] = seq + min(8 * tid, Lr - 8);", "vlens[b * ((Lr + 7) / 8) + tid] = seq + min(8 * tid, Lr - 8);   // (mk_Lsqadj) request-major")
    st = R(st, "(p.hq + nhh) * D + ne8 * 8;", "(p.hq + 2 * pr + nhh) * D + ne8 * 8;   // (mk_Lsq16d) the pair's key heads")
    st = R(st, "nvv = *reinterpret_cast<const uint4*>(krow + HKV * D);",
           "nvv = *reinterpret_cast<const uint4*>(krow + 16 * D);   // (mk_Lsq16d) values past dp's 16 key heads")
    st = R(st, "    const int byte = nhh * D + ne8 * 8;\n", "    const int byte = (2 * pr + nhh) * D + ne8 * 8;   // (mk_Lsq16d) 16 heads x 64 bytes a row\n")
    st = R(st, "ncrow * ROWB + byte", "ncrow * 1024 + byte", 2)
    end = "}  // namespace\n\n}  // namespace swcd\n"
    return R(t, end, st + end)


def _Lsq16d_src():
    R = _q27_rep
    s = _SLIDE_CUDA
    top = s[:s.index("namespace {\n")]
    e = _LSQ16_ENT.replace("swc::", "swcd::").replace("slide_verify_wg_sq16", "slide_verify_wg_sq16d")
    assert e.count('  TORCH_CHECK(L >= 9 && L <= 256 && B >= 1 && qkv.size(0) == B * L') == 1
    e = R(e, '  TORCH_CHECK(hq == 16 && kc.size(-1) * kc.size(-2) == 128 && vc.size(-1) * vc.size(-2) == 128, "slide_verify_wg_sq16d: tp8");',
          '  TORCH_CHECK(hq == 128 && kc.size(-1) * kc.size(-2) == 1024 && vc.size(-1) * vc.size(-2) == 1024, "slide_verify_wg_sq16d: heads=dp");')
    e = R(e, "  p.rowb = 128;\n", "  p.rowb = 1024;                                // (mk_Lsq16d) dp rows: 16 KV heads x 64 bytes\n")
    e = R(e, "swcd::sq16_store_kernel<<<dim3(B, (unsigned)((L - 8 + 7) / 8)), swcd::NT, 0, stream>>>",
          "swcd::sq16d_store_kernel<<<dim3(B, (unsigned)((L - 8 + 7) / 8), 8), swcd::NT, 0, stream>>>")
    e = R(e, "  const int vbatch = (int)((L + 7) / 8) * B;", "  const int vbatch = 8 * (int)((L + 7) / 8) * B;   // (mk_Lsq16d) 8 KV-head pairs a chunk-request;")
    return _Lsvk2_src(top + _Lsq16d_sw(_Ldp_sw(_q27_ns(s, "sw", "swcd"))) + e)


_LSQ16D_CPP = r"""#include <torch/extension.h>
std::vector<int64_t> slide_verify_wg_sq16d_clusters();
void slide_verify_wg_sq16d(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq_lens,
torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor out,
int64_t window, double qk_scale, int64_t hq, int64_t csize, int64_t page_shift, int64_t L,
torch::Tensor vlens);
"""
_LSQ16D_EXT = {}
_LSQ16D_CL = []


def _Lsq16d_ext(theta):
    if theta not in _LSQ16D_EXT:
        ext = None
        try:
            import hashlib
            import tempfile
            from torch.utils.cpp_extension import load_inline
            dev = "cpu" if torch.cuda.is_current_stream_capturing() else "cuda"
            inv = (1.0 / (theta ** (torch.arange(0, 64, 2, device=dev).float() / 64))).tolist()
            cuda = _Lsq16d_src().replace("__INVF__", ", ".join(float(x).hex() + "f" for x in inv))
            tag = hashlib.sha1((_LSQ16D_CPP + cuda).encode()).hexdigest()[:12]
            kw = dict(name=f"okc_Lsq16d_{tag}", cpp_sources=_LSQ16D_CPP, cuda_sources=cuda,
                      functions=["slide_verify_wg_sq16d", "slide_verify_wg_sq16d_clusters"], verbose=False,
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"])
            for extra in ({}, {"build_directory": None}):
                try:
                    if "build_directory" in extra:
                        extra = {"build_directory": tempfile.mkdtemp(prefix="okc_Lsq16d_")}
                    ext = load_inline(**kw, **extra)
                    break
                except Exception as e:
                    print(f"okc: (Lsq16d) CUDA build failed ({type(e).__name__}: {str(e)[:300]})", flush=True)
        except Exception as e:
            print(f"okc: (Lsq16d) source not derived ({type(e).__name__}: {str(e)[:300]})", flush=True)
        _LSQ16D_EXT[theta] = ext
    return _LSQ16D_EXT[theta]


def _Lsq16d(data):
    cfg = data["config"]
    B, L, hq, hkv, d, P, W = (cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"],
                              cfg["page_size"], cfg["window"])
    theta = cfg["rope_theta"]
    if not (9 <= L <= 256 and W and theta and W - 1 <= 2048 and hq == 128 and hkv == 16 and d == 64 and P >= 1 and P & (P - 1) == 0
            and 1 <= B and 8 * -(-L // 8) * B <= 65535):
        return None
    qkv, kc, vc, pt = data["qkv"], data["k_cache"], data["v_cache"], data["page_table"]
    if not (kc.is_contiguous() and vc.is_contiguous() and kc.dtype == torch.float8_e4m3fn and vc.dtype == torch.float8_e4m3fn
            and kc.shape == vc.shape and kc.shape[-2] * kc.shape[-1] == 1024 and qkv.dtype == torch.bfloat16
            and pt.dtype == torch.int32 and data["seq_lens"].dtype == torch.int32 and data["cache_loc"].dtype == torch.int64
            and data["k_scale"].dtype == torch.float32 and data["v_scale"].dtype == torch.float32):
        return None
    qkv2 = qkv.reshape(B * L, -1)
    if qkv2.stride(1) != 1 or qkv2.stride(0) % 8 or qkv2.data_ptr() % 16:
        return None
    ext = _Lsq16d_ext(theta)
    if ext is None:
        return None
    if pt.stride(1) != 1:
        pt = pt.contiguous()
    if not _LSQ16D_CL:
        _LSQ16D_CL.append(list(ext.slide_verify_wg_sq16d_clusters()))
    m7, m8, m11, m4, m5, m6, m2 = _LSQ16D_CL[0]
    vb = 8 * -(-L // 8) * B
    cs = 0
    if 17 <= vb <= 32 and _num_sms(torch.cuda.current_device()) == 132:
        c, m = (6, m6) if vb == 17 else (5, m5) if vb <= 22 else (7, m7)
        cs = c if vb <= m else 0
    if not cs:
        for c, m in ((11, m11), (8, m8), (7, m7)) + (((6, m6), (5, m5), (4, m4)) if vb > 32 else ()):
            if vb <= m:
                cs = c
                break
    if not cs:
        cs = 7 if vb <= 64 or m4 <= 0 or m5 <= 0 else 5 if -(-vb // m5) == -(-vb // m4) else 4
    cs = _Lsvk2_cs(vb, cs, m2, m4)
    out = data["_out"] if "_out" in data else torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=qkv.device)
    vlens = torch.empty((vb // 8,), dtype=torch.int32, device=qkv.device)
    qk_scale = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    ext.slide_verify_wg_sq16d(qkv2, kc, vc, pt, data["seq_lens"], data["cache_loc"], data["k_scale"], data["v_scale"], out, W,
                              qk_scale, hq, cs, P.bit_length() - 1, L, vlens)
    return out

LLR_KEYS = [(qg, b, kind) for qg in (2, 4, 7) for b in (2, 3, 4) for kind in ("even", "odd", "pg")]
LLR_LB_SET = {k: {("even", 2): 25000, ("even", 4): 14000, ("even", 7): 16000, ("odd", 2): 80000, ("odd", 4): 30000,
                  ("odd", 7): 40000, ("pg", 2): 25000, ("pg", 4): 20000, ("pg", 7): 20000}[(k[2], k[0])] for k in LLR_KEYS}
LLR_LB = LLR_LB_SET


def _Llr_lb(data):
    cfg = data["config"]
    B, L, page = cfg["batch"], cfg["q_len"], cfg["page_size"]
    if cfg["num_kv_heads"] != 2 or cfg["num_q_heads"] != 16 or cfg["head_dim"] != 64 or cfg["window"] or not (2 <= B <= 4):
        return False
    pt = data["page_table"]
    T = B * pt.shape[1] * page
    if T >= 80000:
        return False
    kind = "pg" if page > 1 else ("odd" if pt.stride(0) % 4 or pt.data_ptr() % 16 else "even")
    return (T >= LLR_LB[(2 if L == 2 else 4 if L <= 4 else 7, B, kind)]
            and data["qkv"].dtype == torch.bfloat16 and data["k_cache"].dtype == torch.float8_e4m3fn
            and data["seq_lens"].dtype == torch.int32 and data["cache_loc"].dtype == torch.int64 and pt.dtype == torch.int32
            and _verify_ext() is not None)


def kernel_fn(data: Inputs) -> torch.Tensor:
    if data["qkv"].data_ptr() % 16:
        data = dict(data, qkv=data["qkv"].clone(memory_format=torch.contiguous_format))
    if not (data["seq_lens"].is_contiguous() and data["cache_loc"].is_contiguous()):
        data = dict(data, seq_lens=data["seq_lens"].contiguous(), cache_loc=data["cache_loc"].contiguous())
    cfg = data["config"]
    if cfg["num_kv_heads"] == 16 and cfg["window"] and cfg["q_len"] == 1 and (_rdd := _Ldp_sdecode(data)) is not None:
        return _rdd
    if 2 <= cfg["q_len"] <= 7 and cfg["window"] and (_r27 := _q27_slide48(data)) is not None:
        return _r27
    if cfg["num_kv_heads"] == 16 and cfg["window"] and cfg["q_len"] == 8 and (_rdp := _Ldp_slide(data)) is not None:
        return _rdp
    if 2 <= cfg["q_len"] <= 7 and cfg["window"] and (_rlr := _Llr_slide(data)) is not None:
        return _rlr
    if cfg["q_len"] == 8 and cfg["window"] and _LSVKHS_LO <= cfg["batch"] <= _LSVKHS_HI and (_rhs := _Lsvkhs(data)) is not None:
        return _rhs
    if cfg["q_len"] == 8 and cfg["window"] and cfg["batch"] >= _LSVK2_B8 and (_rs8 := _Lsq16(data)) is not None:
        return _rs8
    if 9 <= cfg["q_len"] <= 256 and cfg["window"] and (_rs16 := _Lsq16(data)) is not None:
        return _rs16
    if 9 <= cfg["q_len"] <= 256 and cfg["window"] and (_rs16d := _Lsq16d(data)) is not None:
        return _rs16d
    if 9 <= cfg["q_len"] <= 256 and not cfg["window"] and (_r16h := _Lq16h_full(data)) is not None:
        return _r16h
    if (9 <= cfg["q_len"] <= 256 or cfg["q_len"] == 8 and cfg["batch"] >= _LQ8VQ_B) and not cfg["window"] and (_r16 := _Lq16_full(data)) is not None:
        return _r16
    if 9 <= cfg["q_len"] <= 256 and not cfg["window"] and (_r16hd := _Lq16hd_full(data)) is not None:
        return _r16hd
    if 9 <= cfg["q_len"] <= 256 and not cfg["window"] and (_r16d := _Lq16d_full(data)) is not None:
        return _r16d
    if cfg["q_len"] > 16 or (cfg["q_len"] > 8 and not cfg["window"] and not _q916_head_full(data)):
        return _q8chunks(data)
    if cfg["batch"] == 1 and 2 <= cfg["q_len"] <= 7 and not cfg["window"] and (_r1 := _Lv1lr1(data)) is not None:
        return _r1
    if 2 <= cfg["q_len"] <= 7 and _Llr_lb(data) and (_rl := _verify_lr(data)) is not None:
        return _rl
    if 2 <= cfg["q_len"] <= 7 and _ql8_ok(data):
        out = _verify_lr(data)
        if out is None:
            out = _Llr7(data)
        return out if out is not None else _verify_pad8(data)
    if cfg["num_kv_heads"] > 2 and _dp_dec_ok(data):
        return _decode_dp(data)
    if cfg["q_len"] == 1 and cfg["batch"] > 128 and "_z" not in data and not cfg["window"]:
        return _dec129_chunks(data)
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    window = cfg["window"]
    group = hq // hkv
    qkv = data["qkv"]
    device = qkv.device
    qkv2 = qkv.reshape(batch * length, -1)
    if qkv2.stride(1) != 1:
        qkv2 = qkv2.contiguous()
    page_table = data["page_table"]
    if page_table.stride(1) != 1:
        page_table = page_table.contiguous()
    if (length == 8 and not window and hq == 128 and hkv == 16 and d == 64 and page & (page - 1) == 0 and page <= 64 and page != 2
            and qkv2.stride(0) % 8 == 0 and qkv2.dtype == torch.bfloat16 and data["k_cache"].dtype == torch.float8_e4m3fn
            and data["k_cache"].numel() < (1 << 38) and page_table.dtype == torch.int32 and data["seq_lens"].dtype == torch.int32
            and data["cache_loc"].dtype == torch.int64 and data["k_scale"].dtype == torch.float32 and _verify_ext() is not None):
        out = data["_out"] if "_out" in data else torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=device)
        return _verify_full_dp(data, cfg, qkv2, page_table, out, cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E)
    if (page > 1 and page & (page - 1) == 0 and length == 8 and hkv == 2 and group == 8 and d == 64
            and page_table.dtype == torch.int32 and data["seq_lens"].dtype == torch.int32 and (not window or batch > 64)
            and not (batch == 1 and not window and page >= 4)
            and not (not window and 4 <= page <= 64 and data["k_cache"].dtype == torch.float8_e4m3fn and data["k_cache"].numel() < (1 << 38)
                     and (4 <= batch <= 64 or (2 <= batch <= 3 and batch * page_table.shape[1] * page >= 17000)))):
        page_table = _expand_page_table(page_table, page, data["seq_lens"], window, length)
        page = 1
        cfg = dict(cfg, page_size=1, ptx=1)
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    assert k_cache.is_contiguous() and v_cache.is_contiguous(), "the FP8 caches are written in place"
    max_keys = page_table.shape[1] * page
    if window:
        max_keys = min(window - 1, max_keys)
    theta = cfg["rope_theta"]
    rope = bool(theta)
    radix = {f"R{k}": (theta ** (-k / (d // 2)) if rope else 1.0) for k in (1, 2, 4, 8, 16)}
    qk_scale = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    out = data["_out"] if "_out" in data else torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=device)

    if (length == 8 and (batch == 1 or (4 <= batch and (batch > 24 or batch * max_keys >= ((15000 if batch <= 8 else 8000) if 4 <= page <= 64 else 12000 if batch <= 7 else 10000 if batch <= 15 else 3000)))
                         or (2 <= batch <= 3 and batch * max_keys >= 17000)) and hkv == 2 and group == 8 and d == 64 and not window and page & (page - 1) == 0
            and qkv2.stride(0) % 8 == 0 and k_cache.dtype == torch.float8_e4m3fn and qkv2.dtype == torch.bfloat16
            and _verify_ext() is not None):
        if page == 1 and page_table.shape[1] % 4 and batch > 32 and k_cache.numel() > (1 << 32):
            page_table = torch.nn.functional.pad(page_table, (0, 4 - page_table.shape[1] % 4))
        if (64 < batch <= 2048 and (page == 1 or 4 <= page <= 64) and k_cache.numel() < (1 << 38)
                and hasattr(_VERIFY_EXT[0], "verify_fullz")):
            return _verify_fullz(data, cfg, qkv2, page_table, k_cache, v_cache, out, qk_scale)
        if batch > 64:
            n = -(-batch // 64)
            for c in range(n):
                lo, hi = batch * c // n, batch * (c + 1) // n
                sd = dict(data)
                sd["seq_lens"], sd["cache_loc"] = data["seq_lens"][lo:hi], data["cache_loc"][lo * length:hi * length]
                _verify_full(sd, {**cfg, "batch": hi - lo}, qkv2[lo * length:hi * length], page_table[lo:hi], k_cache, v_cache,
                             out[lo:hi], max_keys, qk_scale)
            return out
        return _verify_full(data, cfg, qkv2, page_table, k_cache, v_cache, out, max_keys, qk_scale)
    if (length == 1 and hkv == 2 and group == 8 and d == 64 and not window and page & (page - 1) == 0
            and qkv2.stride(0) % 8 == 0 and k_cache.dtype == torch.float8_e4m3fn and qkv2.dtype == torch.bfloat16
            and data["seq_lens"].dtype == torch.int32 and data["cache_loc"].dtype == torch.int64
            and page_table.dtype == torch.int32 and _decode_ext() is not None):
        return _decode_full(data, cfg, qkv2, page_table, out, max_keys, qk_scale, data.get("_z", 1))

    if (window and rope and window - 1 <= 2048 and ((length == 1 and batch <= 65535) or (length == 8 and batch <= 4)
                                                    or (length == 8 and TUNE_SVK["min_batch"] <= batch <= 65535
                                                        and _slide_ext(theta) is not None
                                                        and (batch >= 49 or _svk_csize(_SLIDE_EXT[theta], batch) or _svk_head(_SLIDE_EXT[theta], batch))))
            and hkv == 2 and group == 8 and d == 64 and page & (page - 1) == 0 and qkv2.stride(0) % 8 == 0
            and k_cache.dtype == torch.float8_e4m3fn and qkv2.dtype == torch.bfloat16
            and data["seq_lens"].dtype == torch.int32 and data["cache_loc"].dtype == torch.int64
            and page_table.dtype == torch.int32 and data["k_scale"].dtype == torch.float32
            and data["v_scale"].dtype == torch.float32 and _slide_ext(theta) is not None):
        return _slide(data, cfg, qkv2, page_table, out, qk_scale)
    pair = length == 1 and hkv % 2 == 0 and group == 8
    kind = ("pair" if pair else "head") + ("_sliding" if window else "_full")
    if kind == "pair_sliding" and batch <= 4:
        kind = "pair_sliding_small"
    if kind == "head_full" and batch >= 8:
        kind = "head_full_batched"
    t = TUNE[kind]
    groups = hkv // 2 if pair else hkv
    num_splits, split = plan(batch * groups, max_keys, device, t["waves"], t["block_n"], t["min_split"])
    rows = group * (2 if pair else length)
    lt = triton.next_power_of_2(max(length, triton.cdiv(16, group)))
    m_rows = 2 * group if pair else lt * group
    separate = num_splits > t["separate_above"]
    merge_sc = min(128, triton.next_power_of_2(num_splits))
    if num_splits > 1:
        o_part = torch.empty((batch * groups * num_splits * rows, d), dtype=torch.float32, device=device)
        lse_part = torch.empty((batch * groups * num_splits * rows,), dtype=torch.float32, device=device)
        cnt = _counters(batch * groups, device)
    else:
        o_part = lse_part = cnt = out
    args = (qkv2, k_cache, v_cache, page_table, data["seq_lens"], data["cache_loc"],
            data["k_scale"], data["v_scale"], o_part, lse_part, cnt, out,
            qkv2.stride(0), page_table.stride(0), qk_scale)
    common = dict(HQ=hq, HKV=hkv, D=d, G=group, PAGE=page, WINDOW=window, ROPE=rope, **radix, SPLIT=split,
                  BLOCK_N=t["block_n"], NUM_SPLITS=num_splits, SCM=max(1, 128 // m_rows), EPS=RMS_EPS,
                  SEPARATE=separate, QK8=t["qk8"], num_warps=t["num_warps"], num_stages=t["num_stages"])
    if pair:
        _attn_pair[(num_splits, groups, batch)](*args, **common)
    else:
        extra = {"maxnreg": t["maxnreg"]} if t.get("maxnreg") else {}
        _attn_head[(num_splits, hkv, batch)](*args, L=length, LT=lt, LP=max(16, lt), **common, **extra)
    if separate:
        _merge_rows[(rows, batch * groups)](
            o_part, lse_part, data["seq_lens"], qkv2, data["v_scale"], out, qkv2.stride(0),
            HQ=hq, HKV=hkv, D=d, L=length, G=group, GROUPS=groups, PAIR=pair, WINDOW=window, SPLIT=split,
            NUM_SPLITS=num_splits, SC=merge_sc, EPS=RMS_EPS, num_warps=4 if merge_sc >= 64 else 2,
            launch_pdl=bool(t["pdl"]))
    return out
