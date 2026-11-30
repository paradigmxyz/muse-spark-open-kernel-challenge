"""Fused gated-attention decode/verify for Muse Spark (kernel-track port).

Drop-in fast path for ``MuseSpark1xAttention.gated_attention`` covering the whole
block between the fused QKV projection and the output projection: per-head QK
RMSNorm (+ RoPE on sliding-window layers), FP8 KV store, paged attention over
the FP8 E4M3 cache (2,048-token sliding window or full context), and the
weightless output RMSNorm + sigmoid gate.

The Triton kernels are the OKC ``muse_attention_decode`` champion (1.3698x on
the kernel judge at the pinned commit), which computes exactly this block; the
baseline there is sglang's own FA3 path at the same commit this tree is pinned
to. This module adds the serving dispatch: an envelope guard that mirrors
``FlashAttentionBackend.forward_decode``'s tensor choices, plus a one-time
eager A/B self-check per (layer, mode, layer-kind) key that compares the fast
path against the stock path on live tensors and permanently falls back on any
mismatch. During CUDA-graph capture only keys already verified eager run fast;
everything else replays the stock path.

Set SGLANG_MUSE_FAST_ATTN=0 to disable the fast path entirely.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

FP8 = torch.float8_e4m3fn
LOG2E = 1.4426950408889634
RMS_EPS = 1e-5

_ENABLED = os.environ.get("SGLANG_MUSE_FAST_ATTN", "1") != "0"
_GLUE_BROKEN = False
_VERIFIED: set = set()
_REJECTED: set = set()
_ONES: dict = {}
_REL_TOL = 1.5e-2
_ABS_TOL = 5e-2


def _ones(device: torch.device):
    key = (device.index, device.type)
    pair = _ONES.get(key)
    if pair is None:
        one = torch.ones((), dtype=torch.float32, device=device)
        pair = (one, one.clone())
        _ONES[key] = pair
    return pair


# ---------------------------------------------------------------------------
# Triton kernels (ported verbatim from the muse_attention_decode champion;
# constexpr schedules and numerics unchanged)
# ---------------------------------------------------------------------------

_TRITON = None
_TRITON_FAILED = False


def _triton():
    global _TRITON, _TRITON_FAILED
    if _TRITON is None and not _TRITON_FAILED:
        try:
            import triton
            import triton.language as tl

            _TRITON = (triton, tl)
        except Exception:
            _TRITON_FAILED = True
            return None
    return _TRITON


def _load_kernels():
    """Define the Triton kernels once; returns None when Triton is unusable."""
    loaded = _load_kernels.__dict__.get("kernels")
    if loaded is not None:
        return loaded if loaded is not False else None
    tt = _triton()
    if tt is None:
        _load_kernels.kernels = False
        return None
    triton, tl = tt

    @triton.jit
    def _preprocess(QKV, POS, CACHE_LOC, Q_OUT, K_CACHE, V_CACHE, K_SCALE, V_SCALE, s_qkv,
                    HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, BH: tl.constexpr,
                    QK_SCALE: tl.constexpr, ROPE: tl.constexpr, LOG2_THETA: tl.constexpr,
                    EPS: tl.constexpr):
        n = tl.program_id(0)
        pos = tl.load(POS + n).to(tl.float32)
        row = tl.load(CACHE_LOC + n).to(tl.int64)
        ks = tl.load(K_SCALE)
        vs = tl.load(V_SCALE)
        offs_p = tl.arange(0, D // 2)
        if ROPE:
            inv_freq = tl.exp2(offs_p.to(tl.float32) * (-LOG2_THETA / (D // 2)))
            ang = pos * inv_freq
            cos = tl.cos(ang)
            sin = tl.sin(ang)
        for h0 in tl.static_range(0, HQ, BH):
            offs_h = h0 + tl.arange(0, BH)
            base = QKV + n * s_qkv + offs_h[:, None] * D
            qe = tl.load(base + 2 * offs_p[None, :]).to(tl.float32)
            qo = tl.load(base + 2 * offs_p[None, :] + 1).to(tl.float32)
            ms = (tl.sum(qe * qe, 1) + tl.sum(qo * qo, 1)) / D
            rs = tl.rsqrt(ms + EPS) * QK_SCALE
            qe = qe * rs[:, None]
            qo = qo * rs[:, None]
            if ROPE:
                te = qe * cos[None, :] - qo * sin[None, :]
                qo = qe * sin[None, :] + qo * cos[None, :]
                qe = te
            obase = Q_OUT + (n * HQ + offs_h[:, None]) * D
            tl.store(obase + 2 * offs_p[None, :], qe.to(Q_OUT.dtype.element_ty))
            tl.store(obase + 2 * offs_p[None, :] + 1, qo.to(Q_OUT.dtype.element_ty))
        offs_h = tl.arange(0, BH)
        hmask = offs_h < HKV
        kbase = QKV + n * s_qkv + HQ * D + offs_h[:, None] * D
        ke = tl.load(kbase + 2 * offs_p[None, :], mask=hmask[:, None], other=0.0).to(tl.float32)
        ko = tl.load(kbase + 2 * offs_p[None, :] + 1, mask=hmask[:, None], other=0.0).to(tl.float32)
        ms = (tl.sum(ke * ke, 1) + tl.sum(ko * ko, 1)) / D
        rs = tl.rsqrt(ms + EPS)
        ke = ke * rs[:, None]
        ko = ko * rs[:, None]
        if ROPE:
            te = ke * cos[None, :] - ko * sin[None, :]
            ko = ke * sin[None, :] + ko * cos[None, :]
            ke = te
        cbase = K_CACHE + (row * HKV + offs_h[:, None]) * D
        tl.store(cbase + 2 * offs_p[None, :], (ke / ks).to(K_CACHE.dtype.element_ty),
                 mask=hmask[:, None])
        tl.store(cbase + 2 * offs_p[None, :] + 1, (ko / ks).to(K_CACHE.dtype.element_ty),
                 mask=hmask[:, None])
        vbase = QKV + n * s_qkv + (HQ + HKV) * D + offs_h[:, None] * D
        ve = tl.load(vbase + 2 * offs_p[None, :], mask=hmask[:, None], other=0.0).to(tl.float32)
        vo = tl.load(vbase + 2 * offs_p[None, :] + 1, mask=hmask[:, None], other=0.0).to(tl.float32)
        cbase = V_CACHE + (row * HKV + offs_h[:, None]) * D
        tl.store(cbase + 2 * offs_p[None, :], (ve / vs).to(V_CACHE.dtype.element_ty),
                 mask=hmask[:, None])
        tl.store(cbase + 2 * offs_p[None, :] + 1, (vo / vs).to(V_CACHE.dtype.element_ty),
                 mask=hmask[:, None])

    @triton.jit
    def _attn(Q_OUT, K_CACHE, V_CACHE, PAGE_TABLE, SEQ_LENS, TOTAL_LENS, K_SCALE,
              ACC, MI, LI, pt_stride,
              S: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr,
              L: tl.constexpr, M: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
              WINDOW: tl.constexpr, SM_SCALE: tl.constexpr, BN: tl.constexpr,
              PV_FP8: tl.constexpr, LOG2E: tl.constexpr):
        pid = tl.program_id(0)
        b = pid // (HKV * S)
        rem = pid % (HKV * S)
        gkv = rem // S
        s = rem % S
        seq = tl.load(SEQ_LENS + b)
        total = tl.load(TOTAL_LENS + b)
        if WINDOW > 0:
            gstart = tl.maximum(total - (WINDOW + L - 1), 0)
        else:
            gstart = 0
        span = total - gstart
        chunk = (span + S - 1) // S
        lo = gstart + s * chunk
        hi = tl.minimum(lo + chunk, total)
        offs_m = tl.arange(0, M)
        mask_m = offs_m < L * G
        j = offs_m // G
        g = offs_m % G
        head = gkv * G + g
        offs_d = tl.arange(0, D)
        q_ptrs = Q_OUT + ((b * L + j) * HQ + head)[:, None] * D + offs_d[None, :]
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
        ks = tl.load(K_SCALE)
        scale = SM_SCALE * ks
        end_j = seq + j
        if WINDOW > 0:
            start_j = tl.maximum(end_j - WINDOW + 1, 0)
        else:
            start_j = tl.zeros([M], tl.int32)
        m_i = tl.full([M], -1e30, tl.float32)
        l_i = tl.zeros([M], tl.float32)
        acc = tl.zeros([M, D], tl.float32)
        for t0 in range(lo, hi, BN):
            t = t0 + tl.arange(0, BN)
            tmask = t < hi
            pt = tl.load(PAGE_TABLE + b * pt_stride + t // PAGE, mask=tmask, other=0)
            rows = (pt * PAGE + t % PAGE).to(tl.int64)
            k = tl.load(K_CACHE + (rows * HKV + gkv)[:, None] * D + offs_d[None, :],
                        mask=tmask[:, None], other=0.0)
            sc = tl.dot(q, tl.trans(k)) * scale
            if WINDOW > 0:
                valid = tmask[None, :] & (t[None, :] >= start_j[:, None]) & (t[None, :] <= end_j[:, None])
            else:
                valid = tmask[None, :] & (t[None, :] <= end_j[:, None])
            sc = tl.where(valid, sc, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(sc, 1))
            p = tl.math.exp2((sc - m_new[:, None]) * LOG2E)
            alpha = tl.math.exp2((m_i - m_new) * LOG2E)
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(V_CACHE + (rows * HKV + gkv)[:, None] * D + offs_d[None, :],
                        mask=tmask[:, None], other=0.0)
            if PV_FP8:
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            else:
                acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v.to(tl.bfloat16))
            m_i = m_new
        abase = ACC + (((b * L + j) * HQ + head) * S + s)[:, None] * D + offs_d[None, :]
        tl.store(abase, acc, mask=mask_m[:, None])
        tl.store(MI + ((b * L + j) * HQ + head) * S + s, m_i, mask=mask_m)
        tl.store(LI + ((b * L + j) * HQ + head) * S + s, l_i, mask=mask_m)

    @triton.jit
    def _attn_fused(QKV, POS, CACHE_LOC, K_CACHE, V_CACHE, PAGE_TABLE, SEQ_LENS, TOTAL_LENS,
                    K_SCALE, V_SCALE, ACC, MI, LI, OUT, s_qkv, pt_stride,
                    S: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr,
                    L: tl.constexpr, M: tl.constexpr, JP: tl.constexpr, D: tl.constexpr,
                    PAGE: tl.constexpr, WINDOW: tl.constexpr, SM_SCALE: tl.constexpr,
                    QK_SCALE: tl.constexpr, ROPE: tl.constexpr, LOG2_THETA: tl.constexpr,
                    BN: tl.constexpr, PV_FP8: tl.constexpr, S1: tl.constexpr,
                    EPS: tl.constexpr, LOG2E: tl.constexpr):
        pid = tl.program_id(0)
        b = pid // (HKV * S)
        rem = pid % (HKV * S)
        gkv = rem // S
        s = rem % S
        seq = tl.load(SEQ_LENS + b)
        total = tl.load(TOTAL_LENS + b)
        if WINDOW > 0:
            gstart = tl.maximum(total - (WINDOW + L - 1), 0)
        else:
            gstart = 0
        span = total - gstart
        chunk = (span + S - 1) // S
        lo = gstart + s * chunk
        hi = tl.minimum(lo + chunk, total)
        offs_m = tl.arange(0, M)
        mask_m = offs_m < L * G
        j = offs_m // G
        g = offs_m % G
        head = gkv * G + g
        offs_d = tl.arange(0, D)
        offs_p = tl.arange(0, D // 2)

        ks = tl.load(K_SCALE)
        vs = tl.load(V_SCALE)
        scale = SM_SCALE * ks

        tok = b * L + j
        qbase = QKV + tok[:, None] * s_qkv + head[:, None] * D
        qe = tl.load(qbase + 2 * offs_p[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
        qo = tl.load(qbase + 2 * offs_p[None, :] + 1, mask=mask_m[:, None], other=0.0).to(tl.float32)
        qms = (tl.sum(qe * qe, 1) + tl.sum(qo * qo, 1)) / D
        qrs = tl.rsqrt(qms + EPS) * QK_SCALE
        qe = qe * qrs[:, None]
        qo = qo * qrs[:, None]
        if ROPE:
            inv_freq = tl.exp2(offs_p.to(tl.float32) * (-LOG2_THETA / (D // 2)))
            posq = tl.load(POS + tok, mask=mask_m, other=0).to(tl.float32)
            ang = posq[:, None] * inv_freq[None, :]
            cos = tl.cos(ang)
            sin = tl.sin(ang)
            te = qe * cos - qo * sin
            qo = qe * sin + qo * cos
            qe = te
        q = tl.interleave(qe.to(K_CACHE.dtype.element_ty), qo.to(K_CACHE.dtype.element_ty))

        end_j = seq + j
        if WINDOW > 0:
            start_j = tl.maximum(end_j - WINDOW + 1, 0)
        else:
            start_j = tl.zeros([M], tl.int32)
        m_i = tl.full([M], -1e30, tl.float32)
        l_i = tl.zeros([M], tl.float32)
        acc = tl.zeros([M, D], tl.float32)

        nlo = tl.maximum(lo, seq)
        past_hi = tl.minimum(hi, seq)
        cnt = hi - nlo
        offs_j = tl.arange(0, JP)
        jm = (offs_j < cnt) & (offs_j < L)
        jn = (nlo - seq) + offs_j
        tokn = b * L + jn
        if ROPE:
            posn = tl.load(POS + tokn, mask=jm, other=0).to(tl.float32)
            angn = posn[:, None] * inv_freq[None, :]
            cosn = tl.cos(angn)
            sinn = tl.sin(angn)
        kbase = QKV + tokn[:, None] * s_qkv + HQ * D + gkv * D
        ke = tl.load(kbase + 2 * offs_p[None, :], mask=jm[:, None], other=0.0).to(tl.float32)
        ko = tl.load(kbase + 2 * offs_p[None, :] + 1, mask=jm[:, None], other=0.0).to(tl.float32)
        kms = (tl.sum(ke * ke, 1) + tl.sum(ko * ko, 1)) / D
        krs = tl.rsqrt(kms + EPS)
        ke = ke * krs[:, None]
        ko = ko * krs[:, None]
        if ROPE:
            tke = ke * cosn - ko * sinn
            ko = ke * sinn + ko * cosn
            ke = tke
        ke8 = (ke / ks).to(K_CACHE.dtype.element_ty)
        ko8 = (ko / ks).to(K_CACHE.dtype.element_ty)
        vbase = QKV + tokn[:, None] * s_qkv + (HQ + HKV) * D + gkv * D
        ve8 = (tl.load(vbase + 2 * offs_p[None, :], mask=jm[:, None], other=0.0).to(tl.float32) / vs).to(
            V_CACHE.dtype.element_ty)
        vo8 = (tl.load(vbase + 2 * offs_p[None, :] + 1, mask=jm[:, None], other=0.0).to(tl.float32) / vs).to(
            V_CACHE.dtype.element_ty)
        rows_n = tl.load(CACHE_LOC + tokn, mask=jm, other=0).to(tl.int64)
        cb = (rows_n * HKV + gkv)[:, None] * D
        tl.store(K_CACHE + cb + 2 * offs_p[None, :], ke8, mask=jm[:, None])
        tl.store(K_CACHE + cb + 2 * offs_p[None, :] + 1, ko8, mask=jm[:, None])
        tl.store(V_CACHE + cb + 2 * offs_p[None, :], ve8, mask=jm[:, None])
        tl.store(V_CACHE + cb + 2 * offs_p[None, :] + 1, vo8, mask=jm[:, None])
        kn = tl.interleave(ke8, ko8)
        t_new = seq + jn
        sc_n = tl.dot(q, tl.trans(kn)) * scale
        validn = jm[None, :] & (t_new[None, :] >= start_j[:, None]) & (t_new[None, :] <= end_j[:, None])
        sc_n = tl.where(validn, sc_n, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc_n, 1))
        p_n = tl.math.exp2((sc_n - m_new[:, None]) * LOG2E)
        alpha = tl.math.exp2((m_i - m_new) * LOG2E)
        l_i = l_i * alpha + tl.sum(p_n, 1)
        vn = tl.interleave(ve8, vo8)
        if PV_FP8:
            acc = acc * alpha[:, None] + tl.dot(p_n.to(vn.dtype), vn)
        else:
            acc = acc * alpha[:, None] + tl.dot(p_n.to(tl.bfloat16), vn.to(tl.bfloat16))
        m_i = m_new

        for t0 in range(lo, past_hi, BN):
            t = t0 + tl.arange(0, BN)
            tmask = t < past_hi
            pt = tl.load(PAGE_TABLE + b * pt_stride + t // PAGE, mask=tmask, other=0)
            rows = (pt * PAGE + t % PAGE).to(tl.int64)
            k = tl.load(K_CACHE + (rows * HKV + gkv)[:, None] * D + offs_d[None, :],
                        mask=tmask[:, None], other=0.0)
            sc = tl.dot(q, tl.trans(k)) * scale
            if WINDOW > 0:
                valid = tmask[None, :] & (t[None, :] >= start_j[:, None]) & (t[None, :] <= end_j[:, None])
            else:
                valid = tmask[None, :] & (t[None, :] <= end_j[:, None])
            sc = tl.where(valid, sc, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(sc, 1))
            p = tl.math.exp2((sc - m_new[:, None]) * LOG2E)
            alpha = tl.math.exp2((m_i - m_new) * LOG2E)
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(V_CACHE + (rows * HKV + gkv)[:, None] * D + offs_d[None, :],
                        mask=tmask[:, None], other=0.0)
            if PV_FP8:
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            else:
                acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v.to(tl.bfloat16))
            m_i = m_new

        if S1:
            a = acc / l_i[:, None]
            ams = tl.sum(a * a, 1) / D
            a = a * tl.rsqrt(ams + EPS)[:, None]
            gbase = QKV + tok[:, None] * s_qkv + (HQ + 2 * HKV) * D + head[:, None] * D
            gt = tl.load(gbase + offs_d[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
            o = a * tl.sigmoid(gt)
            tl.store(OUT + ((b * L + j) * HQ + head)[:, None] * D + offs_d[None, :],
                     o.to(tl.bfloat16), mask=mask_m[:, None])
        else:
            abase = ACC + (((b * L + j) * HQ + head) * S + s)[:, None] * D + offs_d[None, :]
            tl.store(abase, acc, mask=mask_m[:, None])
            tl.store(MI + ((b * L + j) * HQ + head) * S + s, m_i, mask=mask_m)
            tl.store(LI + ((b * L + j) * HQ + head) * S + s, l_i, mask=mask_m)

    @triton.jit
    def _attn_dual(Q_OUT, K_CACHE, V_CACHE, PAGE_TABLE, SEQ_LENS, TOTAL_LENS, K_SCALE,
                   ACC, MI, LI, pt_stride,
                   S: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
                   PAGE: tl.constexpr, WINDOW: tl.constexpr, SM_SCALE: tl.constexpr,
                   BN: tl.constexpr, LOG2E: tl.constexpr):
        pid = tl.program_id(0)
        b = pid // S
        s = pid % S
        seq = tl.load(SEQ_LENS + b)
        total = tl.load(TOTAL_LENS + b)
        if WINDOW > 0:
            gstart = tl.maximum(total - WINDOW, 0)
        else:
            gstart = 0
        span = total - gstart
        chunk = (span + S - 1) // S
        lo = gstart + s * chunk
        hi = tl.minimum(lo + chunk, total)
        offs_r = tl.arange(0, 16)
        sel = offs_r // 8
        cblk = tl.arange(0, HKV)
        offs_d = tl.arange(0, D)
        offs_w = tl.arange(0, HKV * D)

        ks = tl.load(K_SCALE)
        scale = SM_SCALE * ks

        qmask = cblk[None, :, None] == sel[:, None, None]
        qbase = Q_OUT + ((b * HQ + offs_r) * D)[:, None, None] + offs_d[None, None, :]
        q3 = tl.load(qbase, mask=qmask, other=0.0)
        q = tl.reshape(q3, (16, HKV * D))

        end = seq
        if WINDOW > 0:
            start = tl.maximum(end - WINDOW + 1, 0)
        else:
            start = 0
        m_i = tl.full([16], -1e30, tl.float32)
        l_i = tl.zeros([16], tl.float32)
        acc0 = tl.zeros([16, D], tl.float32)
        acc1 = tl.zeros([16, D], tl.float32)
        for t0 in range(lo, hi, BN):
            t = t0 + tl.arange(0, BN)
            tmask = t < hi
            pt = tl.load(PAGE_TABLE + b * pt_stride + t // PAGE, mask=tmask, other=0)
            rows = (pt * PAGE + t % PAGE).to(tl.int64)
            kbase = K_CACHE + (rows * HKV)[:, None] * D + offs_w[None, :]
            k = tl.load(kbase, mask=tmask[:, None], other=0.0)
            sc = tl.dot(q, tl.trans(k)) * scale
            valid = tmask[None, :] & (t[None, :] >= start) & (t[None, :] <= end)
            sc = tl.where(valid, sc, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(sc, 1))
            p = tl.math.exp2((sc - m_new[:, None]) * LOG2E)
            alpha = tl.math.exp2((m_i - m_new) * LOG2E)
            l_i = l_i * alpha + tl.sum(p, 1)
            vbase = V_CACHE + (rows * HKV)[:, None] * D + offs_d[None, :]
            v0 = tl.load(vbase, mask=tmask[:, None], other=0.0)
            v1 = tl.load(vbase + D, mask=tmask[:, None], other=0.0)
            p8 = p.to(v0.dtype)
            acc0 = acc0 * alpha[:, None] + tl.dot(p8, v0)
            acc1 = acc1 * alpha[:, None] + tl.dot(p8, v1)
            m_i = m_new
        acc = tl.where((sel == 0)[:, None], acc0, acc1)
        abase = ACC + ((b * HQ + offs_r) * S + s)[:, None] * D + offs_d[None, :]
        tl.store(abase, acc)
        tl.store(MI + (b * HQ + offs_r) * S + s, m_i)
        tl.store(LI + (b * HQ + offs_r) * S + s, l_i)

    @triton.jit
    def _reduce(ACC, MI, LI, QKV, OUT, s_qkv,
                S: tl.constexpr, SP: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
                D: tl.constexpr, EPS: tl.constexpr, LOG2E: tl.constexpr):
        pid = tl.program_id(0)
        tok = pid // HQ
        head = pid % HQ
        offs_s = tl.arange(0, SP)
        smask = offs_s < S
        mi = tl.load(MI + pid * S + offs_s, mask=smask, other=-1e30)
        li = tl.load(LI + pid * S + offs_s, mask=smask, other=0.0)
        m_star = tl.max(mi, 0)
        w = tl.math.exp2((mi - m_star) * LOG2E)
        l_star = tl.sum(w * li, 0)
        offs_d = tl.arange(0, D)
        a = tl.load(ACC + pid * S * D + offs_s[:, None] * D + offs_d[None, :],
                    mask=smask[:, None], other=0.0)
        a = tl.sum(a * w[:, None], 0) / l_star
        ms = tl.sum(a * a, 0) / D
        a = a * tl.rsqrt(ms + EPS)
        g = tl.load(QKV + tok * s_qkv + (HQ + 2 * HKV) * D + head * D + offs_d).to(tl.float32)
        o = a * tl.sigmoid(g)
        tl.store(OUT + (tok * HQ + head) * D + offs_d, o.to(tl.bfloat16))

    _load_kernels.kernels = (_preprocess, _attn, _attn_fused, _attn_dual, _reduce)
    return _load_kernels.kernels


# ---------------------------------------------------------------------------
# Host-side fast path
# ---------------------------------------------------------------------------


def _gather_envelope(attn_module, positions, qkv, forward_batch):
    """Resolve every fast-path input from the same stock objects the FA3
    backend uses, or return None when this step/layer is out of envelope."""
    from sglang.srt.layers.attention import get_attn_backend

    backend = get_attn_backend()
    if type(backend).__name__ != "FlashAttentionBackend":
        return None
    md = getattr(backend, "forward_metadata", None)
    if md is None:
        return None
    layer = attn_module.attn
    mode = forward_batch.forward_mode
    is_decode = mode.is_decode()
    if not (is_decode or mode.is_target_verify()):
        return None
    if not (attn_module.use_qk_norm and attn_module.use_o_gate and attn_module.use_o_norm):
        return None
    if getattr(layer, "is_cross_attention", False):
        return None
    if layer.tp_q_head_num != 16 or layer.tp_k_head_num != 2:
        return None
    if layer.head_dim != 64 or layer.v_head_dim != 64:
        return None
    if layer.k_scale is not None or layer.v_scale is not None:
        return None
    if getattr(backend, "kv_cache_is_mxfp8", False):
        return None
    if getattr(forward_batch, "dcp_kv_mask", None) is not None:
        return None
    if forward_batch.spec_info is not None and getattr(backend, "topk", 1) > 1:
        return None
    local_builder = getattr(backend, "local_attn_builder", None)
    if local_builder is not None and local_builder.applies(layer, md):
        return None
    if getattr(backend, "is_prefill_aware_swa", False) and md.pa_swa_page_table is not None:
        return None
    if qkv.dtype != torch.bfloat16 or qkv.dim() != 2:
        return None
    if positions is None or positions.shape[0] < qkv.shape[0]:
        return None

    tokens = qkv.shape[0]
    batch = forward_batch.batch_size
    length = int(md.max_seq_len_q)
    if length not in (1, 8) or tokens != batch * length or tokens < 1:
        return None
    if (
        md.cu_seqlens_q is None
        or md.cache_seqlens_int32 is None
        or md.page_table is None
    ):
        return None

    sw = layer.sliding_window_size
    is_swa = sw is not None and sw > -1
    use_swa_pool = is_swa and getattr(backend, "use_sliding_window_kv_pool", False)
    window = (sw + 1) if is_swa else 0

    if use_swa_pool:
        cache_loc = md.swa_out_cache_loc
        if cache_loc is None:
            return None
        if md.swa_page_table is not None:
            page_table = md.swa_page_table
        else:
            page_table = backend.token_to_kv_pool.translate_loc_from_full_to_swa(
                md.page_table
            ).to(torch.int32)
    else:
        cache_loc = forward_batch.out_cache_loc
        page_table = md.page_table
    if cache_loc is None or cache_loc.shape[0] < tokens:
        return None

    key_cache, value_cache = backend.get_paged_mha_kv_cache(layer)
    if key_cache.dtype != FP8 or value_cache.dtype != FP8:
        return None
    if key_cache.dim() != 4 or key_cache.shape[2] != 2 or key_cache.shape[3] != 64:
        return None
    if not (key_cache.is_contiguous() and value_cache.is_contiguous()):
        return None
    page = key_cache.shape[1]
    if page not in (1, 64):
        return None

    rope = attn_module.rotary_emb is not None
    rope_theta = float(attn_module.rotary_emb.base) if rope else None
    if rope and not (rope_theta > 0):
        return None

    seq_lens = md.cache_seqlens_int32 - length
    return {
        "k_cache": key_cache,
        "v_cache": value_cache,
        "page_table": page_table,
        "cache_loc": cache_loc[:tokens],
        "seq_lens": seq_lens,
        "cache_seqlens": md.cache_seqlens_int32,
        "window": window,
        "rope_theta": rope_theta,
        "batch": batch,
        "length": length,
        "page": page,
        "layer": layer,
    }


def _run_fast(env, qkv, positions) -> torch.Tensor:
    kernels = _load_kernels()
    if kernels is None:
        raise RuntimeError("triton unavailable")
    _preprocess, _attn, _attn_fused, _attn_dual, _reduce = kernels
    triton, _tl = _triton()

    batch = env["batch"]
    length = env["length"]
    tokens = batch * length
    hq, hkv, d = 16, 2, 64
    page = env["page"]
    group = hq // hkv
    window = env["window"]
    rope_theta = env["rope_theta"]
    rope = rope_theta is not None
    device = qkv.device
    qkv2 = qkv.view(tokens, -1)
    k_cache = env["k_cache"]
    v_cache = env["v_cache"]
    page_table = env["page_table"]
    cache_loc = env["cache_loc"]
    seq_lens = env["seq_lens"]
    cache_seqlens = env["cache_seqlens"]
    k_ones, v_ones = _ones(device)
    sm_scale = float(env["layer"].scaling) / float(env["qk_scale"])
    qk_scale = env["qk_scale"]

    if window:
        splits = max(1, min(4, 256 // (batch * hkv)))
    else:
        splits = max(1, min(128, (256 if batch * hkv <= 8 else 512) // (batch * hkv)))
    m = max(16, triton.next_power_of_2(length * group))

    fused = (not window) and length > 1 and batch * hkv >= 32
    if not fused:
        q_out = torch.empty((tokens, hq, d), dtype=FP8, device=device)
    out = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=device)

    if fused:
        fsplits = max(1, min(128, 1024 // (batch * hkv)))
        facc = torch.empty((tokens, hq, fsplits, d), dtype=torch.float32, device=device)
        fmi = torch.empty((tokens, hq, fsplits), dtype=torch.float32, device=device)
        fli = torch.empty((tokens, hq, fsplits), dtype=torch.float32, device=device)
        _attn_fused[(batch * hkv * fsplits,)](
            qkv2, positions, cache_loc,
            k_cache, v_cache, page_table, seq_lens, cache_seqlens,
            k_ones, v_ones, facc, fmi, fli, out,
            qkv2.stride(0), page_table.stride(0),
            S=fsplits, HQ=hq, HKV=hkv, G=group, L=length, M=m, JP=32, D=d, PAGE=page,
            WINDOW=window, SM_SCALE=sm_scale, QK_SCALE=qk_scale,
            ROPE=rope, LOG2_THETA=math.log2(rope_theta) if rope else 0.0,
            BN=64 if m >= 64 else 128, PV_FP8=m < 64, S1=False, EPS=RMS_EPS, LOG2E=LOG2E,
            num_warps=4, num_stages=6 if m >= 64 else 4,
        )
        _reduce[(tokens * hq,)](
            facc, fmi, fli, qkv2, out, qkv2.stride(0),
            S=fsplits, SP=triton.next_power_of_2(fsplits), HQ=hq, HKV=hkv, D=d,
            EPS=RMS_EPS, LOG2E=LOG2E, num_warps=4,
        )
    else:
        dual = length == 1 and hq == 16 and hkv == 2
        if dual:
            if window:
                ss = min(8, max(1, 512 // batch))
            elif batch == 1:
                ss = 256
            else:
                ss = min(128, max(1, 512 // batch))
        else:
            ss = splits
        acc = torch.empty((tokens, hq, ss, d), dtype=torch.float32, device=device)
        mi = torch.empty((tokens, hq, ss), dtype=torch.float32, device=device)
        li = torch.empty((tokens, hq, ss), dtype=torch.float32, device=device)
        _preprocess[(tokens,)](
            qkv2, positions, cache_loc, q_out, k_cache, v_cache,
            k_ones, v_ones, qkv2.stride(0),
            HQ=hq, HKV=hkv, D=d, BH=16,
            QK_SCALE=qk_scale, ROPE=rope,
            LOG2_THETA=math.log2(rope_theta) if rope else 0.0,
            EPS=RMS_EPS, num_warps=4,
        )
        if dual:
            _attn_dual[(batch * ss,)](
                q_out, k_cache, v_cache, page_table, seq_lens, cache_seqlens,
                k_ones, acc, mi, li, page_table.stride(0),
                S=ss, HQ=hq, HKV=hkv, D=d, PAGE=page,
                WINDOW=window, SM_SCALE=sm_scale, BN=64,
                LOG2E=LOG2E, num_warps=4, num_stages=4,
            )
        else:
            _attn[(batch * hkv * splits,)](
                q_out, k_cache, v_cache, page_table, seq_lens, cache_seqlens,
                k_ones, acc, mi, li, page_table.stride(0),
                S=splits, HQ=hq, HKV=hkv, G=group, L=length, M=m, D=d, PAGE=page,
                WINDOW=window, SM_SCALE=sm_scale, BN=64 if (m >= 64 and window) else 128,
                PV_FP8=m < 64, LOG2E=LOG2E,
                num_warps=4, num_stages=6 if m >= 64 else 4,
            )
        _reduce[(tokens * hq,)](
            acc, mi, li, qkv2, out, qkv2.stride(0),
            S=ss, SP=triton.next_power_of_2(ss), HQ=hq, HKV=hkv, D=d,
            EPS=RMS_EPS, LOG2E=LOG2E, num_warps=8 if ss >= 64 else 4,
        )
    return out


class _ABPending:
    """Handle for a fast-path output computed on shadow KV caches, waiting for
    the stock output to compare against.Opaque to callers; see resolve_ab."""

    __slots__ = ("key", "shadow", "fast_out")

    def __init__(self, key, shadow, fast_out):
        self.key = key
        self.shadow = shadow
        self.fast_out = fast_out


def is_ab_marker(obj) -> bool:
    return isinstance(obj, _ABPending)


def try_fast_gated_attention(attn_module, positions, qkv, forward_batch):
    """Return the fused gated-attention output, an A/B pending marker, or None.

    Envelope mirroring FlashAttentionBackend.forward_decode's tensor choices;
    one-time eager A/B self-check per key; CUDA-graph capture replays only
    keys verified eager.
    """
    global _GLUE_BROKEN
    if not _ENABLED or _GLUE_BROKEN:
        return None
    try:
        env = _gather_envelope(attn_module, positions, qkv, forward_batch)
        if env is None:
            return None
        env["qk_scale"] = float(attn_module.scale_query_by)
        key = (
            int(env["layer"].layer_id),
            int(env["length"]),
            bool(env["window"]),
        )
        if key in _REJECTED:
            return None
        if torch.cuda.is_current_stream_capturing():
            return _run_fast(env, qkv, positions) if key in _VERIFIED else None
        if key in _VERIFIED:
            return _run_fast(env, qkv, positions)

        # One-time eager A/B: run the fast path against shadow KV caches so a
        # glue mistake can never poison the live cache; the caller then runs
        # the stock path and hands it to resolve_ab for the comparison.
        shadow = dict(env)
        shadow["k_cache"] = env["k_cache"].clone()
        shadow["v_cache"] = env["v_cache"].clone()
        return _ABPending(key, shadow, _run_fast(shadow, qkv, positions))
    except Exception as e:
        _GLUE_BROKEN = True
        logger.warning(
            "Muse Spark fast attention disabled after glue error: %s", e,
            exc_info=True,
        )
        return None


def resolve_ab(marker: _ABPending, stock_out: torch.Tensor) -> torch.Tensor:
    """Compare the shadow fast-path output with the stock output; commit the
    key on agreement (returning the fast result) or reject it (returning the
    stock result)."""
    key = marker.key
    try:
        fast = marker.fast_out.float()
        stock = stock_out.float()
        if torch.isfinite(fast).all():
            rel = (fast - stock).norm() / stock.norm().clamp_min(1e-6)
            maxabs = (fast - stock).abs().max()
            if rel.item() <= _REL_TOL and maxabs.item() <= _ABS_TOL:
                _VERIFIED.add(key)
                logger.info(
                    "Muse Spark fast attention verified for key %s "
                    "(rel=%.3e maxabs=%.3e); fast path enabled.",
                    key,
                    rel.item(),
                    maxabs.item(),
                )
                return marker.fast_out
            logger.warning(
                "Muse Spark fast attention REJECTED for key %s "
                "(rel=%.3e maxabs=%.3e > tol); falling back to stock FA3.",
                key,
                rel.item(),
                maxabs.item(),
            )
    except Exception as e:
        logger.warning("Muse Spark fast attention A/B check error: %s", e)
    _REJECTED.add(key)
    return stock_out
