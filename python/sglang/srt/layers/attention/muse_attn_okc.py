"""Fused Muse Spark attention for SGLang's FlashAttention-3 backend (Open Kernel Challenge, lane dec).

What it replaces
----------------
``FlashAttentionBackend.forward_decode`` / ``forward_extend`` call
``token_to_kv_pool.set_kv_buffer(...)`` and then FA3 for MHA attention over the FP8 KV cache. For the
shapes this module was tuned on, it does both in one Triton kernel: it quantizes the step's new K/V to
E4M3, stores them at the layer's write locations (the full pool or the hybrid-SWA sub-pool), attends the
cached prefix and the block's own new keys (from registers), and returns the plain attention output. The
model's own qk-norm/RoPE (upstream of the backend) and output norm+gate (downstream) are untouched.

Contract, because the caller is the backend and not the kernel-problem harness
------------------------------------------------------------------------------
- q, k are the *normalized and roped* query/key (the model's fused qk-norm output), v is raw; all bf16.
  q/k/v are strided views of the fused QKV(+gate) projection output, so the element distance between two
  tokens is the projection's row width (``stride``, 2304 at TP8) -- passed in, not assumed.
- q is cast to E4M3 here, exactly like ``prepare_paged_mha_query`` does for FA3, and the softmax scale
  carries ``layer.scaling`` (head_dim**-0.5 * qk_scale_factor). The kernel's softmax exponent is in log2.
- The KV cache is E4M3, page size 1, slot-major NHD, unit scales (``layer.k_scale is None``).
- One block of L query tokens per request (L=8 for DFLASH target verify, L=1 for decode), 16 query heads
  and 2 KV heads per rank (TP8, head_dim 64), request-major token order.
- ``seq = cache_seqlens - L``: SGLang's cache_seqlens includes the block's new tokens; the kernel needs
  the block's start (clamped at 0 for CUDA-graph padding rows, whose cache_seqlens is the fill value).
- Sliding layers use the window band of FA3's ``window_size=(2047, 0)``: block row j attends cached keys
  from ``seq + j - 2047`` and the block's keys up to its own position.

Kernel provenance
-----------------
Adapted from ``muse_attention_decode/submission.py`` (board 2.0047x): the verify kernel ``_attn_decode``
with its LEAN tile loop, spin merge and self-resetting counters, minus the in-kernel RMSNorm/RoPE and the
output norm+gate (both live outside this backend), plus the ``seq = cache_seqlens - L`` delta.

Everything else -- prefill, page sizes other than 1, other head counts, ragged verify, topk>1, local
attention, return-LSE, DP attention, a non-FP8 cache, or a backend that is not FA3 -- falls back to stock.
"""

from __future__ import annotations

import contextlib
import ctypes
import glob
import math
import os
import time
import types

import torch
import triton
import triton.language as tl

# The kernel is tuned for this exact geometry (TP8: 128/8 q heads, 16/8 KV heads, head dim 64).
_HEAD_DIM = 64
_NUM_Q_HEADS = 16
_NUM_KV_HEADS = 2
_WINDOW = 2048  # config.sliding_window; FA3 is passed sliding_window-1 = 2047
_TUNED_L = (1, 8)

_ALLOWED = None  # None: decide per call from the environment
_DEFAULT_ON = True  # the default of SGLANG_MUSE_OKC when unset (serving/tools/okc_flip.py edits it)
_ATTN_ON = True  # the default of SGLANG_MUSE_OKC_ATTN when unset

try:  # the one-line load-time summary the drafting statistics print again; absent when loaded standalone
    from sglang.srt.layers.muse_spark_okc import note as _okc_note
    from sglang.srt.layers.muse_spark_okc import summary as _okc_summary
except Exception:  # noqa: BLE001

    def _okc_note(name, line):
        return None

    def _okc_summary():
        return ""


def _enabled() -> bool:
    global _ALLOWED
    if _ALLOWED is not None:
        return _ALLOWED
    ok = _switch("SGLANG_MUSE_OKC", _DEFAULT_ON) and _switch("SGLANG_MUSE_OKC_ATTN", _ATTN_ON)
    _ALLOWED = ok
    return ok


def _switch(name: str, default: bool) -> bool:
    """An on/off environment switch: unset gives `default`; 0 / false / off / no / empty (any case) is off."""
    raw = os.environ.get(name)
    return default if raw is None else raw.strip().lower() not in ("0", "", "false", "off", "no")


def disable(reason: str = "") -> None:
    """Turn the fused-attention dispatch off for this process (used by the backend on failure)."""
    global _ALLOWED
    _ALLOWED = False
    if reason:
        print(f"[muse_attn_okc] disabled: {reason}", flush=True)
        _okc_note("attention", f"DISABLED {reason}")


# --------------------------------------------------------------------------------------------------
# Triton helpers (from muse_attention_decode/submission.py, trimmed to the serving path)
# --------------------------------------------------------------------------------------------------


@triton.jit
def _prefetch_l2(ptr):
    """prefetch.global.L2 of ptr's line (a relaxed atomic +0 would be compiled away)."""
    tl.inline_asm_elementwise(
        "prefetch.global.L2 [$1];\n\tmov.u32 $0, 0;",
        "=r,l",
        [ptr],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _touch_counters(cnt_ptr, slot, sid, S: tl.constexpr, GS: tl.constexpr, SPIN: tl.constexpr = False):
    """Pull this slot's arrival counters into L2 at kernel start, so the arrival atomics at the end
    hit L2 instead of a cold DRAM line."""
    if S > 1:
        if SPIN:
            _prefetch_l2(cnt_ptr + slot)
            _prefetch_l2(cnt_ptr + tl.num_programs(1) + slot)
        else:
            NG: tl.constexpr = S // GS
            _prefetch_l2(cnt_ptr + slot * NG + sid // GS)
            if NG > 1:
                _prefetch_l2(cnt_ptr + tl.num_programs(1) * NG + slot)


@triton.jit
def _park(wml_ptr, wo_ptr, e, m_i, l_i, acc, rows, d, row_ok, M: tl.constexpr):
    """Store a partial result (row max m, row sum l, acc) as workspace entry e (fp32 workspace)."""
    tl.store(wml_ptr + e * (2 * M) + rows, m_i, mask=row_ok)
    tl.store(wml_ptr + e * (2 * M) + M + rows, l_i, mask=row_ok)
    tl.store(
        wo_ptr + e * (M * 64) + rows[:, None] * 64 + d[None, :],
        acc.to(wo_ptr.dtype.element_ty),
        mask=row_ok[:, None],
    )


@triton.jit
def _merge(wml_ptr, wo_ptr, first, rows, d, row_ok, M: tl.constexpr, COUNT: tl.constexpr):
    """Merge workspace entries first .. first + COUNT - 1 (unrolled, so the loads go out together)."""
    mg = tl.full([M], -1.0e30, tl.float32)
    lg = tl.zeros([M], tl.float32)
    og = tl.zeros([M, 64], tl.float32)
    for t in tl.static_range(COUNT):
        e = first + t
        mt = tl.load(wml_ptr + e * (2 * M) + rows, mask=row_ok, other=-1.0e30, cache_modifier=".cg")
        lt = tl.load(wml_ptr + e * (2 * M) + M + rows, mask=row_ok, other=0.0, cache_modifier=".cg")
        ot = tl.load(
            wo_ptr + e * (M * 64) + rows[:, None] * 64 + d[None, :],
            mask=row_ok[:, None],
            other=0.0,
            cache_modifier=".cg",
        ).to(tl.float32)
        mn = tl.maximum(mg, mt)
        a1 = tl.exp2(mg - mn)
        a2 = tl.exp2(mt - mn)
        lg = lg * a1 + lt * a2
        og = og * a1[:, None] + ot * a2[:, None]
        mg = mn
    return mg, lg, og


@triton.jit
def _emit(acc, l_i, o_ptrs, row_ok):
    """The merged attention output: acc / l -> bf16 (RAW; the model's norm+gate run after the backend)."""
    o = acc / tl.maximum(l_i, 1e-30)[:, None]
    tl.store(o_ptrs, o.to(tl.bfloat16), mask=row_ok[:, None])


@triton.jit
def _finish(acc, m_i, l_i, o_ptrs, row_ok, wo_ptr, wml_ptr, cnt_ptr, slot, sid,
            M: tl.constexpr, S: tl.constexpr, GS: tl.constexpr):
    """Write the output. With S > 1 slices, park this slice's partial in the workspace; the last
    CTA of its group of GS slices to arrive merges the group, and with several groups the last
    group to finish merges those. Every arrival counter resets itself."""
    rows = tl.arange(0, M)
    d = tl.arange(0, 64)
    if S == 1:
        _emit(acc, l_i, o_ptrs, row_ok)
    else:
        NG: tl.constexpr = S // GS
        g = sid // GS
        _park(wml_ptr, wo_ptr, slot.to(tl.int64) * S + sid, m_i, l_i, acc, rows, d, row_ok, M)
        tl.debug_barrier()
        old = tl.atomic_add(cnt_ptr + slot * NG + g, 1, sem="acq_rel", scope="gpu")
        if old == GS - 1:
            tl.debug_barrier()
            mg, lg, og = _merge(wml_ptr, wo_ptr, slot.to(tl.int64) * S + g * GS, rows, d, row_ok, M, GS)
            tl.store(cnt_ptr + slot * NG + g, 0)
            if NG == 1:
                _emit(og, lg, o_ptrs, row_ok)
            else:
                units = tl.num_programs(1)
                top = units.to(tl.int64) * S + slot * NG
                _park(wml_ptr, wo_ptr, top + g, mg, lg, og, rows, d, row_ok, M)
                tl.debug_barrier()
                old2 = tl.atomic_add(cnt_ptr + units * NG + slot, 1, sem="acq_rel", scope="gpu")
                if old2 == NG - 1:
                    tl.debug_barrier()
                    mg, lg, og = _merge(wml_ptr, wo_ptr, top, rows, d, row_ok, M, NG)
                    tl.store(cnt_ptr + units * NG + slot, 0)
                    _emit(og, lg, o_ptrs, row_ok)


@triton.jit
def _spin_merge(wml_ptr, wo_ptr, first, r, d, r_ok, M: tl.constexpr, S: tl.constexpr):
    """Rows r of workspace entries first .. first + S - 1 in one pass: the max over the slices,
    then one weighted sum. Returns (l, acc)."""
    e = first + tl.arange(0, S)
    m = tl.load(wml_ptr + e[:, None] * (2 * M) + r[None, :], mask=r_ok[None, :], other=-1.0e30,
                cache_modifier=".cg")
    l = tl.load(wml_ptr + e[:, None] * (2 * M) + M + r[None, :], mask=r_ok[None, :], other=0.0,
                cache_modifier=".cg")
    o = tl.load(wo_ptr + e[:, None, None] * (M * 64) + r[None, :, None] * 64 + d[None, None, :],
                mask=r_ok[None, :, None], other=0.0, cache_modifier=".cg").to(tl.float32)
    w = tl.exp2(m - tl.max(m, 0)[None, :])
    return tl.sum(w * l, 0), tl.sum(o * w[:, :, None], 0)


@triton.jit
def _spin_finish(acc, m_i, l_i, o_ptrs, r, r_ok, row_ok, wo_ptr, wml_ptr, cnt_ptr, slot, sid,
                 M: tl.constexpr, S: tl.constexpr, R: tl.constexpr):
    """Write the output when the whole grid is resident: every slice parks its partial and counts
    itself in, then the first M // R slices wait for all S partials and each merges its own R rows.
    The last merger to leave resets both counters."""
    rows = tl.arange(0, M)
    d = tl.arange(0, 64)
    if S == 1:
        _emit(acc, l_i, o_ptrs, r_ok)
    else:
        NM: tl.constexpr = M // R
        _park(wml_ptr, wo_ptr, slot.to(tl.int64) * S + sid, m_i, l_i, acc, rows, d, row_ok, M)
        tl.debug_barrier()
        units = tl.num_programs(1)
        c = tl.atomic_add(cnt_ptr + slot, 1, sem="acq_rel", scope="gpu") + 1
        if sid < NM:
            while c < S:
                c = tl.atomic_add(cnt_ptr + slot, 0, sem="acquire", scope="gpu")
            lg, og = _spin_merge(wml_ptr, wo_ptr, slot.to(tl.int64) * S, r, d, r_ok, M, S)
            _emit(og, lg, o_ptrs, r_ok)
            gone = tl.atomic_add(cnt_ptr + units + slot, 1, sem="relaxed", scope="gpu")
            if gone == NM - 1:
                tl.store(cnt_ptr + slot, 0)
                tl.store(cnt_ptr + units + slot, 0)


@triton.jit
def _attend(q, k, v, ok, m_i, l_i, acc, qk_scale, MASK: tl.constexpr = True, FMA: tl.constexpr = True):
    """One tile of FP8 keys: scores (masked by ok), online-softmax update, PV in fp16.
    FMA: the row max is taken on the raw scores and scaled after, so each exponent is one FFMA."""
    s = tl.dot(q, tl.trans(k))
    if FMA:
        if MASK:
            s = tl.where(ok, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1) * qk_scale)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s * qk_scale - m_new[:, None])
    else:
        s = tl.where(ok, s * qk_scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v.to(tl.float16))
    return m_new, l_i, acc


@triton.jit
def _row_tile(n0, hi, pt_row, kc_ptr, vc_ptr, col0, cols, HKV: tl.constexpr, PAGE: tl.constexpr,
              BN: tl.constexpr, MASK: tl.constexpr):
    """Gather the K and V rows of keys n0 .. n0 + BN - 1 (columns col0 + cols of each token's
    HKV * 64): masked to keys < hi, or unmasked for a whole tile. Returns (keys, ok, k, v)."""
    kp = n0 + tl.arange(0, BN)
    kv_ok = kp < hi
    if MASK:
        page = tl.load(pt_row + kp // PAGE, mask=kv_ok, other=0)
    else:
        page = tl.load(pt_row + kp // PAGE)
    off = (page.to(tl.int64) * PAGE + kp % PAGE) * (HKV * 64) + col0
    if MASK:
        k = tl.load(kc_ptr + off[:, None] + cols[None, :], mask=kv_ok[:, None], other=0.0)
        v = tl.load(vc_ptr + off[:, None] + cols[None, :], mask=kv_ok[:, None], other=0.0)
    else:
        k = tl.load(kc_ptr + off[:, None] + cols[None, :])
        v = tl.load(vc_ptr + off[:, None] + cols[None, :])
    return kp, kv_ok, k, v


@triton.jit
def _new_head(q, k_new, v_new, ksc, vsc, kc_ptr, vc_ptr, loc, kvh, d, jn, n_ok, j_row, m_i, l_i, acc,
              qk_scale, HKV: tl.constexpr, STORE: tl.constexpr):
    """The block's own keys and values (already normalized and roped by the model): quantized as the
    cache stores them, written to the cache, then attended from registers (causal inside the block)."""
    D: tl.constexpr = 64
    kn = (k_new.to(tl.float32) / ksc).to(tl.float8e4nv)
    vn = (v_new.to(tl.float32) / vsc).to(tl.float8e4nv)
    if STORE:
        c_off = (loc * HKV + kvh)[:, None] * D + d[None, :]
        tl.store(kc_ptr + c_off, kn, mask=n_ok[:, None])
        tl.store(vc_ptr + c_off, vn, mask=n_ok[:, None])
    causal = n_ok[None, :] & (jn[None, :] <= j_row[:, None])
    return _attend(q, kn, vn, causal, m_i, l_i, acc, qk_scale, True, True)


# --------------------------------------------------------------------------------------------------
# The verify kernel (one block of L query tokens per request)
# --------------------------------------------------------------------------------------------------


@triton.jit
def _attn_verify(q_ptr, k_ptr, v_ptr, kc_ptr, vc_ptr, pt_ptr, seq_ptr, loc_ptr, ksc_ptr, vsc_ptr,
                 out_ptr, wo_ptr, wml_ptr, cnt_ptr,
                 q_stride, k_stride, v_stride, pt_stride, qk_scale_log2,
                 L: tl.constexpr, G: tl.constexpr, M: tl.constexpr, NB: tl.constexpr,
                 HKV: tl.constexpr, PAGE: tl.constexpr, WINDOW: tl.constexpr,
                 S: tl.constexpr, GS: tl.constexpr, BN: tl.constexpr, ONE: tl.constexpr,
                 SPIN: tl.constexpr = False, R: tl.constexpr = 64, STORE: tl.constexpr = True):
    """One CTA per (request, KV head, slice): the head's G query heads x L block tokens as rows.
    q and k are the model's normalized+roped output (strided views of the fused qkv projection, with
    `stride` elements between two tokens), v is raw. The block's new K/V are quantized, stored at `loc`
    and attended from registers; the cached prefix streams from the FP8 paged cache."""
    D: tl.constexpr = 64
    sid = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // HKV
    kvh = bh % HKV
    last = sid == S - 1
    rows = tl.arange(0, M)
    j_row = rows // G
    head = kvh * G + rows % G
    row_ok = rows < L * G
    d = tl.arange(0, D)
    jn = tl.arange(0, NB)
    n_ok = jn < L
    tok = (b * L + j_row).to(tl.int64)
    # SGLang's cache_seqlens counts the block's new tokens; the block starts at seq.
    seq = tl.maximum(tl.load(seq_ptr + b) - L, 0)
    _touch_counters(cnt_ptr, bh, sid, S, GS, SPIN)
    q = tl.load(q_ptr + tok[:, None] * q_stride + (head * D)[:, None] + d[None, :],
                mask=row_ok[:, None], other=0.0)
    if SPIN:
        r = sid * R + tl.arange(0, R)  # the rows this slice merges
    else:
        r = rows
    r_ok = r < L * G
    tok_r = (b * L + r // G).to(tl.int64)
    # The block's new keys and values (only the last slice uses them; others skip the load).
    k_off = (b * L + jn).to(tl.int64)[:, None] * k_stride + kvh * D + d[None, :]
    v_off = (b * L + jn).to(tl.int64)[:, None] * v_stride + kvh * D + d[None, :]
    k_new = tl.load(k_ptr + k_off, mask=n_ok[:, None] & last, other=0.0)
    v_new = tl.load(v_ptr + v_off, mask=n_ok[:, None] & last, other=0.0)
    loc = tl.load(loc_ptr + b * L + jn, mask=n_ok & last, other=0)
    ksc = tl.load(ksc_ptr)
    vsc = tl.load(vsc_ptr)

    # This CTA's slice of the cached keys any block token can see: [lo, seq).
    if WINDOW > 0:
        lo = tl.maximum(seq - WINDOW + 1, 0)
    else:
        lo = seq * 0
    chunk = tl.cdiv(tl.cdiv(seq - lo, S), BN) * BN
    my_lo = lo + sid * chunk
    my_hi = tl.minimum(my_lo + chunk, seq)
    lo_row = seq + j_row - WINDOW + 1  # sliding: first position each block token sees
    pt_row = pt_ptr + b.to(tl.int64) * pt_stride
    if ONE:
        kp1 = my_lo + tl.arange(0, BN)
        kv_ok1 = kp1 < my_hi
        page = tl.load(pt_row + kp1 // PAGE, mask=kv_ok1, other=0)
        off = ((page.to(tl.int64) * PAGE + kp1 % PAGE) * HKV + kvh) * D
        k1 = tl.load(kc_ptr + off[:, None] + d[None, :], mask=kv_ok1[:, None], other=0.0)
        v1 = tl.load(vc_ptr + off[:, None] + d[None, :], mask=kv_ok1[:, None], other=0.0)

    # As FA3: the normalized query in E4M3, the whole softmax scale (head_dim**-0.5 * qk_scale_factor)
    # folded in, in log2.
    q = q.to(tl.float8e4nv)
    qk_scale = ksc * qk_scale_log2

    m_i = tl.full([M], -1.0e30, tl.float32)
    l_i = tl.zeros([M], tl.float32)
    acc = tl.zeros([M, D], tl.float32)
    if ONE:
        if last:
            # The block's own keys first: their stores overlap the tile's gathers.
            m_i, l_i, acc = _new_head(q, k_new, v_new, ksc, vsc, kc_ptr, vc_ptr, loc, kvh, d, jn, n_ok,
                                      j_row, m_i, l_i, acc, qk_scale, HKV, STORE)
        if WINDOW > 0 and L > 1:
            ok = kv_ok1[None, :] & (kp1[None, :] >= lo_row[:, None])
        else:
            ok = kv_ok1[None, :]
        m_i, l_i, acc = _attend(q, k1, v1, ok, m_i, l_i, acc, qk_scale, True, True)
    else:
        # LEAN: masks only where a tile needs them (the window's first tile and the slice's partial
        # last tile); whole tiles in between run unmasked.
        start = my_lo
        if WINDOW > 0 and L > 1:
            if my_lo < lo + L - 1:
                kp, kv_ok, k, v = _row_tile(my_lo, my_hi, pt_row, kc_ptr, vc_ptr, kvh * D, d, HKV, PAGE,
                                            BN, True)
                ok = kv_ok[None, :] & (kp[None, :] >= lo_row[:, None])
                m_i, l_i, acc = _attend(q, k, v, ok, m_i, l_i, acc, qk_scale, True, True)
                start = my_lo + BN
        full_hi = start + tl.maximum(my_hi - start, 0) // BN * BN
        for n0 in range(start, full_hi, BN):
            kp, kv_ok, k, v = _row_tile(n0, full_hi, pt_row, kc_ptr, vc_ptr, kvh * D, d, HKV, PAGE, BN,
                                        False)
            m_i, l_i, acc = _attend(q, k, v, kv_ok[None, :], m_i, l_i, acc, qk_scale, False, True)
        if full_hi < my_hi:
            kp, kv_ok, k, v = _row_tile(full_hi, my_hi, pt_row, kc_ptr, vc_ptr, kvh * D, d, HKV, PAGE,
                                        BN, True)
            m_i, l_i, acc = _attend(q, k, v, kv_ok[None, :], m_i, l_i, acc, qk_scale, True, True)
        if last:
            m_i, l_i, acc = _new_head(q, k_new, v_new, ksc, vsc, kc_ptr, vc_ptr, loc, kvh, d, jn, n_ok,
                                      j_row, m_i, l_i, acc, qk_scale, HKV, STORE)

    o_ptrs = out_ptr + tok_r[:, None] * (G * HKV * D) + ((kvh * G + r % G) * D)[:, None] + d[None, :]
    if SPIN:
        _spin_finish(acc, m_i, l_i, o_ptrs, r, r_ok, row_ok, wo_ptr, wml_ptr, cnt_ptr, bh, sid, M, S, R)
    else:
        _finish(acc, m_i, l_i, o_ptrs, row_ok, wo_ptr, wml_ptr, cnt_ptr, bh, sid, M, S, GS)


# --------------------------------------------------------------------------------------------------
# Host side: launch plan, workspace, dispatch
# --------------------------------------------------------------------------------------------------

_NUM_SMS = {}
_WS = {}


def _num_sms(device: torch.device) -> int:
    key = str(device)
    n = _NUM_SMS.get(key)
    if n is None:
        n = torch.cuda.get_device_properties(device).multi_processor_count
        _NUM_SMS[key] = n
    return n


def _plan(units: int, rows: int, span: int, window: int, sms: int):
    """(splits, keys per tile) from shapes only -- the kernel problem's planner, with the SM count
    passed in (H200: 132, which is what it was tuned on; other GPUs keep the residency rule safe)."""
    if window:
        want = max(1, min(2 * sms // units, triton.cdiv(span, 64), 32))
        splits = 1 << (want.bit_length() - 1)
        return splits, max(64, min(128, triton.next_power_of_2(triton.cdiv(span, splits))))
    want = max(1, min(2 * sms // units, triton.cdiv(span, 256), 128))
    return 1 << (want.bit_length() - 1), 128


def _workspace(device: torch.device, units: int, splits: int, group: int, rows: int):
    """Partials (one per slice, then one per group of slices) and self-resetting arrival counters,
    kept across calls (the counters are zeroed once)."""
    key = (str(device), units, splits, group, rows)
    ws = _WS.get(key)
    if ws is None:
        entries = units * (splits + splits // group)
        ws = _WS[key] = (
            torch.empty(entries * rows * 64, dtype=torch.float32, device=device),
            torch.empty(entries * 2 * rows, dtype=torch.float32, device=device),
            torch.zeros(units * (splits // group + 1), dtype=torch.int32, device=device),
        )
    return ws


def _config(batch: int, length: int, window: int, span: int, sms: int):
    """Every constexpr of one launch, from shapes only (so capture-time and precompile agree)."""
    hq, hkv, d = _NUM_Q_HEADS, _NUM_KV_HEADS, _HEAD_DIM
    g = hq // hkv
    rows = max(16, triton.next_power_of_2(length * g))
    units = batch * hkv
    splits, bn = _plan(units, rows, span, window, sms)
    stages = 5
    if window and triton.cdiv(span, splits * bn) <= 2:
        stages = 3
    bufs = max(1, (stages - 1) // 2)
    smem_kb = 29 + 17 * bufs * bn // 128
    per_sm = 1 if smem_kb > 108 else 2
    spin = splits > 1 and splits * units <= per_sm * sms
    gs = splits if spin else min(splits, 8 if rows <= 64 else 4)
    r = max(1, rows // splits) if spin else rows
    one = bool(window) and splits * bn >= window - 1
    return dict(
        L=length, G=g, M=rows, NB=max(16, triton.next_power_of_2(length)), HKV=hkv, PAGE=1,
        WINDOW=window, S=splits, GS=gs, BN=bn, ONE=one, SPIN=spin, R=r,
        num_warps=4, num_stages=stages, units=units, rows=rows, splits=splits, gs=gs,
    )


def _launch(q, k, v, kc, vc, page_table, cache_seqlens, loc, ksc, vsc, out, qk_scale_log2, cfg,
            store: bool = True):
    """One launch of the verify kernel (ksc/vsc are the model's KV scales; unit here)."""
    device = q.device
    wo, wml, cnt = _workspace(device, cfg["units"], cfg["splits"], cfg["gs"], cfg["rows"])
    _attn_verify[(cfg["splits"], cfg["units"])](
        q, k, v, kc, vc, page_table, cache_seqlens, loc, ksc, vsc, out, wo, wml, cnt,
        q.stride(0), k.stride(0), v.stride(0), page_table.stride(0), qk_scale_log2,
        L=cfg["L"], G=cfg["G"], M=cfg["M"], NB=cfg["NB"], HKV=cfg["HKV"], PAGE=cfg["PAGE"],
        WINDOW=cfg["WINDOW"], S=cfg["S"], GS=cfg["GS"], BN=cfg["BN"], ONE=cfg["ONE"],
        SPIN=cfg["SPIN"], R=cfg["R"], STORE=store,
        num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
    )
    return out


_UNIT_SCALES = {}
_READY = None  # the launch variants the warm-up compiled (None: no warm-up ran in this process, e.g. a tool driving the kernel)


def _variant(cfg, store: bool):
    """What Triton specializes a launch on: a variant outside the warm-up's set would compile at first use."""
    return tuple(cfg[k] for k in ("L", "G", "M", "NB", "HKV", "PAGE", "WINDOW", "S", "GS", "BN", "ONE", "SPIN", "R", "num_warps", "num_stages")) + (bool(store),)


def _unit_scale(device: torch.device) -> torch.Tensor:
    t = _UNIT_SCALES.get(str(device))
    if t is None:
        t = _UNIT_SCALES[str(device)] = torch.ones(1, dtype=torch.float32, device=device)
    return t


def maybe_muse_attention(backend, q, k, v, layer, forward_batch, save_kv_cache):
    """Run the fused attention for a tuned decode/verify shape; None means "use stock FA3".

    Called from FlashAttentionBackend.forward_decode / forward_extend *before* their own
    set_kv_buffer + FA3 call: the kernel here performs the KV store itself.
    """
    if not _enabled():
        return None
    md = backend.forward_metadata
    if md is None or q is None or k is None or v is None:
        return None
    mode = forward_batch.forward_mode
    if mode.is_target_verify():
        length = int(md.max_seq_len_q or 0)
    elif mode.is_decode():
        length = 1
    else:
        return None
    if length not in _TUNED_L:
        return None
    if getattr(forward_batch, "_attn_output", None) is not None:
        return None
    if getattr(forward_batch, "mha_return_lse", False):
        return None
    spec_info = getattr(forward_batch, "spec_info", None)
    if spec_info is not None and getattr(spec_info, "ragged_verify_layout", None) is not None:
        return None
    # Defaults keep this safe on the backend's __new__ stubs (attributes are set in __init__).
    if getattr(backend, "is_draft_runner", False) or getattr(backend, "fa_impl_ver", 3) != 3:  # the draft runs FA4 on its own cache
        return None
    if (
        getattr(backend, "use_mla", False)
        or getattr(backend, "page_size", 1) != 1
        or getattr(backend, "kv_cache_dtype_str", "") != "fp8_e4m3"
    ):
        return None
    if (
        getattr(backend, "topk", 0) > 1
        or getattr(backend, "has_softcap", False)
        or getattr(backend, "local_attn_builder", None) is not None
    ):
        return None
    if getattr(backend, "fa_skip_kv_cache", False) or getattr(backend, "attn_cp_size", 1) > 1:
        return None
    if layer.is_cross_attention or layer.logit_cap:
        return None
    if layer.tp_q_head_num != _NUM_Q_HEADS or layer.tp_k_head_num != _NUM_KV_HEADS:
        return None
    if layer.qk_head_dim != _HEAD_DIM or layer.v_head_dim != _HEAD_DIM:
        return None
    if layer.k_scale is not None or layer.v_scale is not None:
        return None
    if getattr(q, "ndim", 0) != 2 or q.shape[1] != _NUM_Q_HEADS * _HEAD_DIM:
        return None
    # RadixAttention.forward hands k and v over as (tokens, kv heads, head dim) views of the projection row; the kernel
    # reads them as (tokens, kv heads * head dim) with the same row stride, which is the same memory when the heads are adjacent.
    if k.ndim == 3 and v.ndim == 3:
        if k.shape[1:] != (_NUM_KV_HEADS, _HEAD_DIM) or v.shape[1:] != (_NUM_KV_HEADS, _HEAD_DIM):
            return None
        if k.stride(1) != _HEAD_DIM or k.stride(2) != 1 or v.stride(1) != _HEAD_DIM or v.stride(2) != 1:
            return None
        k = k.as_strided((k.shape[0], _NUM_KV_HEADS * _HEAD_DIM), (k.stride(0), 1))
        v = v.as_strided((v.shape[0], _NUM_KV_HEADS * _HEAD_DIM), (v.stride(0), 1))
    if k.ndim != 2 or v.ndim != 2:
        return None
    if k.shape[1] != _NUM_KV_HEADS * _HEAD_DIM or v.shape[1] != _NUM_KV_HEADS * _HEAD_DIM:
        return None
    if q.stride(1) != 1 or k.stride(1) != 1 or v.stride(1) != 1:
        return None

    is_swa_layer = layer.sliding_window_size is not None and layer.sliding_window_size > -1
    if is_swa_layer and layer.sliding_window_size != _WINDOW - 1:
        return None
    window = _WINDOW if is_swa_layer else 0
    if is_swa_layer and getattr(backend, "use_sliding_window_kv_pool", False):
        page_table = md.swa_page_table
        loc = md.swa_out_cache_loc
    else:
        page_table = md.page_table
        loc = forward_batch.out_cache_loc
    if page_table is None or loc is None or md.cache_seqlens_int32 is None:
        return None

    num_tokens = int(q.shape[0])
    batch = num_tokens // length
    if batch <= 0 or batch * length != num_tokens:
        return None

    try:
        kc, vc = backend.token_to_kv_pool.get_kv_buffer(layer.layer_id)
    except Exception:
        return None
    if kc.dtype != torch.float8_e4m3fn or vc.dtype != torch.float8_e4m3fn:
        return None
    if kc.dim() != 3 or kc.shape[1] != _NUM_KV_HEADS or kc.shape[2] != _HEAD_DIM:
        return None

    span = min(page_table.shape[1], window) if window else page_table.shape[1]
    cfg = _config(batch, length, window, span, _num_sms(q.device))
    if _READY is not None and _variant(cfg, save_kv_cache) not in _READY:
        return None  # never a JIT compile on a serving step or inside a capture: stock FA3 runs this shape
    out = torch.empty((num_tokens, _NUM_Q_HEADS * _HEAD_DIM), dtype=torch.bfloat16, device=q.device)
    scales = _unit_scale(q.device)
    try:
        return _launch(q, k, v, kc, vc, page_table, md.cache_seqlens_int32, loc, scales, scales, out,
                       math.log2(math.e) * float(layer.scaling), cfg, store=bool(save_kv_cache))
    except Exception as exc:  # noqa: BLE001 - nothing was enqueued: stock FA3 (and its KV store) runs instead
        disable(f"launch failed: {type(exc).__name__}: {str(exc)[:200]}")
        return None


def _precompile_triton(backend, max_bs: int) -> None:
    """Compile every captured launch config before CUDA-graph capture (a first-use JIT compile inside
    capture would be dishonest at best). Called from FlashAttentionBackend.init_cuda_graph_state."""
    if not _enabled():
        return
    if getattr(backend, "is_draft_runner", False) or getattr(backend, "fa_impl_ver", 3) != 3:  # the draft runs FA4 on its own cache
        return
    if (
        getattr(backend, "use_mla", False)
        or getattr(backend, "kv_cache_dtype_str", "") != "fp8_e4m3"
        or getattr(backend, "page_size", 1) != 1
    ):
        return
    # With spec on, the target's graphed decode width is the verify block, not 1.
    n = int(getattr(backend, "speculative_num_draft_tokens", 0) or 0)
    lengths = {n} if n > 0 else {1}
    lengths &= set(_TUNED_L)
    if not lengths:
        return
    device = backend.device
    t0 = time.time()
    # The real launch computes its plan from the page-table width; use the same bound so the
    # precompiled constexpr set is exactly what capture will ask for.
    max_pages = int(getattr(backend, "max_num_pages", 131072) or 131072)
    global _READY
    ready = set()
    try:
        sms = _num_sms(device)
        ones = _unit_scale(device)
        for length in sorted(lengths):
            for window in (0, _WINDOW):
                for bs in range(1, max_bs + 1):
                    tokens = bs * length
                    q = torch.zeros((tokens, _NUM_Q_HEADS * _HEAD_DIM), dtype=torch.bfloat16,
                                    device=device)
                    k = torch.zeros((tokens, _NUM_KV_HEADS * _HEAD_DIM), dtype=torch.bfloat16,
                                    device=device)
                    v = torch.zeros_like(k)
                    kc = torch.zeros((2, _NUM_KV_HEADS, _HEAD_DIM), dtype=torch.float8_e4m3fn,
                                     device=device)
                    vc = torch.zeros_like(kc)
                    # width 16 keeps the dummy's pt_stride on Triton's 16-divisor specialization,
                    # exactly as the real 131072-wide page table is.
                    pt = torch.zeros((bs, 16), dtype=torch.int32, device=device)
                    seqlens = torch.zeros(bs, dtype=torch.int32, device=device)
                    loc = torch.zeros(tokens, dtype=torch.int64, device=device)
                    out = torch.zeros((tokens, _NUM_Q_HEADS * _HEAD_DIM), dtype=torch.bfloat16,
                                      device=device)
                    cfg = _config(bs, length, window, min(max_pages, window) if window else max_pages, sms)
                    _launch(q, k, v, kc, vc, pt, seqlens, loc, ones, ones, out, 0.0, cfg,
                            store=True)
                    ready.add(_variant(cfg, True))
        torch.cuda.synchronize(device)
        _READY = ready if _READY is None else (_READY | ready)
        _okc_note("attention", f"precompiled L{sorted(lengths)} x window x bs 1..{max_bs} in {time.time() - t0:.1f}s")
    except Exception as exc:  # a broken kernel must not take the server down before its first check
        disable(f"precompile failed: {type(exc).__name__}: {exc}")
        return


def precompile(backend, max_bs: int) -> None:
    """The fused attention's warm-up, once per backend from FlashAttentionBackend.init_cuda_graph_state and outside any
    capture: compile the Triton launch configs."""
    _precompile_triton(backend, max_bs)
    # The package switch decides, not the attention path: with SGLANG_MUSE_OKC_ATTN=0 or after a failed Triton precompile (disable()) the
    # experts are still on, and their load-time facts (layers ok, first and all layers, kernel_err) belong in the log all the same.
    if _switch("SGLANG_MUSE_OKC", _DEFAULT_ON) and not getattr(backend, "is_draft_runner", False):
        _print_summary()


def _print_summary() -> None:
    """The load-time summary (experts gate and seconds, attention warm-up), once, from GPU 0's process, when the
    warm-up is done: it then exists before any request whatever the drafting mode, and a log tail that starts later still has it."""
    try:
        text = _okc_summary()
        if text and torch.cuda.current_device() == 0:
            print("MUSE-SUMMARY " + text, flush=True)
    except Exception:  # noqa: BLE001 - a summary must never break the load
        pass
