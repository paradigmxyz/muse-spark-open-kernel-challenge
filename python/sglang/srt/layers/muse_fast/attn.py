"""Muse Spark verify attention (q_len 8, DFlash target verify) from the kernel round (attn a39 picks).

Drop-in for the FA3 call in FlashAttentionBackend when the shape is the one these kernels were built and
judged for: FP8 E4M3 query (as stock FA3 receives it), FP8 KV cache with page size 1, head_dim 64, 2 KV heads
of 64 dims per rank (128 B cache rows), causal, no softcap, every request with the same q_len (8), batch <= 64.
  * full layers:    split-KV kernel, the G query heads x L block tokens of one KV head share each K/V tile
                    (FP8 q x FP8 K on tensor cores, FP16 P x V, packed FP16 exp2), then an LSE combine.
  * sliding layers: the same split-KV scheme over the 2,048-key window.
Every key a query should see is attended (whole context / whole window); softmax over all of them.
Self-check: on the first non-capturing call of each (kind, batch, q_len) bucket (SGLang's pre-capture warmup or
an eager step) the stock FA3 output is computed too and the bucket is enabled only if the relative L2 error is
below TOL; during graph capture an unchecked bucket uses stock. Any exception disables the module (stock FA3).
"""
import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

TOL = 1e-2
ENABLED = True
LOG2E = 1.4426950408889634
_STATE = {}       # bucket -> True / False
_ONES = {}


@triton.jit
def _ex2h(x):
    return tl.inline_asm_elementwise("ex2.approx.f16x2 $0, $1;", "=r,r", [x], dtype=tl.float16, is_pure=True, pack=2)


@triton.jit
def _ver_kernel(q_ptr, kc_ptr, vc_ptr, pt_ptr, cs_ptr, ks_ptr, vs_ptr, wo_ptr, wl_ptr, stride_pt, stride_kc, qk_scale,
                L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, BM: tl.constexpr,
                SPLITS: tl.constexpr, FP8QK: tl.constexpr, EXH: tl.constexpr, BLOCK_N: tl.constexpr):
    """Full-attention verify block: one program per (request, KV head, split)."""
    pid = tl.program_id(0)
    sp = tl.program_id(1)
    b = pid // HKV
    kvh = pid % HKV
    total = tl.load(cs_ptr + b)
    seq = total - L
    per = tl.cdiv(tl.cdiv(total, SPLITS), BLOCK_N) * BLOCK_N
    lo = sp * per
    hi = tl.minimum(lo + per, total)
    r = tl.arange(0, BM)
    j = r // G
    hd = kvh * G + (r % G)
    rvalid = r < G * L
    d = tl.arange(0, 64)
    qrow = (b * L + j) * HQ + hd
    q = tl.load(q_ptr + qrow[:, None] * 64 + d[None, :], mask=rvalid[:, None], other=0.0)
    if not FP8QK:
        q = q.to(tl.float32)
    ks = tl.load(ks_ptr)
    vs = tl.load(vs_ptr)
    pj = seq + j
    sc = qk_scale * ks
    m_i = tl.full([BM], float("-inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, 64], tl.float32)
    full_end = tl.minimum(hi, seq)
    nfull = tl.maximum(full_end - lo, 0) // BLOCK_N
    main_end = lo + nfull * BLOCK_N
    for n in range(lo, main_end, BLOCK_N):
        kpos = n + tl.arange(0, BLOCK_N)
        page = tl.load(pt_ptr + b * stride_pt + kpos)
        addr = page.to(tl.int64)[:, None] * stride_kc + kvh * 64 + d[None, :]
        k = tl.load(kc_ptr + addr)
        if FP8QK:
            s = tl.dot(q, tl.trans(k))
        else:
            s = tl.dot(q, tl.trans(k.to(tl.float32)))
        m_new = tl.maximum(m_i, tl.max(s, 1) * sc)
        alpha = tl.exp2(m_i - m_new)
        acc = acc * alpha[:, None]
        l_i = l_i * alpha
        m_i = m_new
        if EXH:
            p = _ex2h((s * sc - m_i[:, None]).to(tl.float16))
        else:
            p = tl.exp2(s * sc - m_i[:, None])
        v = tl.load(vc_ptr + addr)
        l_i = l_i + tl.sum(p.to(tl.float32), 1)
        if FP8QK:
            acc = acc + tl.dot(p.to(tl.float16), v.to(tl.float16))
        else:
            acc = acc + tl.dot(p.to(tl.float16).to(tl.float32), v.to(tl.float16).to(tl.float32))
    for n in range(main_end, hi, BLOCK_N):
        kpos = n + tl.arange(0, BLOCK_N)
        kv_ok = kpos < hi
        page = tl.load(pt_ptr + b * stride_pt + kpos, mask=kv_ok, other=0)
        addr = page.to(tl.int64)[:, None] * stride_kc + kvh * 64 + d[None, :]
        k = tl.load(kc_ptr + addr, mask=kv_ok[:, None], other=0.0)
        if FP8QK:
            s = tl.dot(q, tl.trans(k)) * sc
        else:
            s = tl.dot(q, tl.trans(k.to(tl.float32))) * sc
        ok = kv_ok[None, :] & (kpos[None, :] <= pj[:, None])
        s = tl.where(ok, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(vc_ptr + addr, mask=kv_ok[:, None], other=0.0)
        if FP8QK:
            pv = tl.dot(p.to(tl.float16), v.to(tl.float16))
        else:
            pv = tl.dot(p.to(tl.float16).to(tl.float32), v.to(tl.float16).to(tl.float32))
        acc = acc * alpha[:, None] + pv
        m_i = m_new
    has = l_i > 0
    o = tl.where(has[:, None], acc / tl.where(has, l_i, 1.0)[:, None], 0.0) * vs
    lse = tl.where(has, m_i + tl.log2(tl.where(has, l_i, 1.0)), float("-inf"))
    widx = qrow * SPLITS + sp
    tl.store(wo_ptr + widx[:, None] * 64 + d[None, :], o.to(wo_ptr.dtype.element_ty), mask=rvalid[:, None])
    tl.store(wl_ptr + widx, lse, mask=rvalid)


@triton.jit
def _sl_kernel(q_ptr, kc_ptr, vc_ptr, pt_ptr, cs_ptr, ks_ptr, vs_ptr, wo_ptr, wl_ptr, stride_pt, stride_kc, qk_scale,
               L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, BM: tl.constexpr,
               WINDOW: tl.constexpr, SPLITS: tl.constexpr, FP8QK: tl.constexpr, BLOCK_N: tl.constexpr):
    """Sliding-window verify block: keys [max(0, seq - WINDOW + 1), seq + L), split over SPLITS programs."""
    pid = tl.program_id(0)
    sp = tl.program_id(1)
    b = pid // HKV
    kvh = pid % HKV
    total = tl.load(cs_ptr + b)
    seq = total - L
    kstart = tl.maximum(seq - WINDOW + 1, 0)
    nk = total - kstart
    per = tl.cdiv(tl.cdiv(nk, SPLITS), BLOCK_N) * BLOCK_N
    lo = kstart + sp * per
    hi = tl.minimum(lo + per, total)
    r = tl.arange(0, BM)
    j = r // G
    hd = kvh * G + (r % G)
    rvalid = r < G * L
    d = tl.arange(0, 64)
    qrow = (b * L + j) * HQ + hd
    q = tl.load(q_ptr + qrow[:, None] * 64 + d[None, :], mask=rvalid[:, None], other=0.0)
    if not FP8QK:
        q = q.to(tl.float32)
    ks = tl.load(ks_ptr)
    vs = tl.load(vs_ptr)
    pj = seq + j
    m_i = tl.full([BM], float("-inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, 64], tl.float32)
    sc = qk_scale * ks
    for n in range(lo, hi, BLOCK_N):
        kpos = n + tl.arange(0, BLOCK_N)
        kv_ok = kpos < hi
        page = tl.load(pt_ptr + b * stride_pt + kpos, mask=kv_ok, other=0)
        addr = page.to(tl.int64)[:, None] * stride_kc + kvh * 64 + d[None, :]
        k = tl.load(kc_ptr + addr, mask=kv_ok[:, None], other=0.0)
        if FP8QK:
            s = tl.dot(q, tl.trans(k)) * sc
        else:
            s = tl.dot(q, tl.trans(k.to(tl.float32))) * sc
        ok = kv_ok[None, :] & (kpos[None, :] <= pj[:, None]) & (kpos[None, :] > pj[:, None] - WINDOW)
        s = tl.where(ok, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(vc_ptr + addr, mask=kv_ok[:, None], other=0.0)
        if FP8QK:
            pv = tl.dot(p.to(tl.bfloat16), v.to(tl.bfloat16))
        else:
            pv = tl.dot(p.to(tl.bfloat16).to(tl.float32), v.to(tl.bfloat16).to(tl.float32))
        acc = acc * alpha[:, None] + pv
        m_i = m_new
    has = l_i > 0
    o = tl.where(has[:, None], acc / tl.where(has, l_i, 1.0)[:, None], 0.0) * vs
    lse = tl.where(has, m_i + tl.log2(tl.where(has, l_i, 1.0)), float("-inf"))
    widx = qrow * SPLITS + sp
    tl.store(wo_ptr + widx[:, None] * 64 + d[None, :], o.to(wo_ptr.dtype.element_ty), mask=rvalid[:, None])
    tl.store(wl_ptr + widx, lse, mask=rvalid)


@triton.jit
def _combine_kernel(wo_ptr, wl_ptr, out_ptr, SPLITS: tl.constexpr, BS: tl.constexpr):
    row = tl.program_id(0)          # token * HQ + head
    sidx = tl.arange(0, BS)
    smask = sidx < SPLITS
    d = tl.arange(0, 64)
    lse = tl.load(wl_ptr + row * SPLITS + sidx, mask=smask, other=float("-inf"))
    mx = tl.max(lse, 0)
    mx = tl.where(mx == float("-inf"), 0.0, mx)
    w = tl.where(smask & (lse > float("-inf")), tl.exp2(lse - mx), 0.0)
    o = tl.load(wo_ptr + (row * SPLITS + sidx)[:, None] * 64 + d[None, :], mask=smask[:, None], other=0.0)
    den = tl.sum(w, 0)
    a = tl.sum(o.to(tl.float32) * w[:, None], 0) / tl.where(den > 0, den, 1.0)
    tl.store(out_ptr + row * 64 + d, a.to(out_ptr.dtype.element_ty))


def _pow2(want, cap, top):
    s = 1
    while s * 2 <= min(want, cap, top):
        s *= 2
    return s


def _first(t):
    """Element [0, ..., 0] as a 1-element view (stock passes the layer's scalar scale expanded to (batch, hkv))."""
    while t.dim() > 1:
        t = t[0]
    return t.reshape(-1)[:1] if t.dim() == 0 else t[:1]


def _ones(device):
    t = _ONES.get(device)
    if t is None:
        t = _ONES[device] = torch.ones(1, dtype=torch.float32, device=device)
    return t


def _run(q, k_cache, v_cache, page_table, cache_seqlens, L, scale, window, k_descale, v_descale, out,
         fp8qk=True, exh=True, num_sms=132):
    tokens, hq, d = q.shape
    batch = page_table.shape[0]
    hkv = k_cache.shape[-2]
    g = hq // hkv
    bm = max(16, triton.next_power_of_2(g * L))
    max_keys = page_table.shape[1]
    ks = _first(k_descale) if k_descale is not None else _ones(q.device)
    vs = _first(v_descale) if v_descale is not None else _ones(q.device)
    kc = k_cache.view(-1, hkv * 64)
    vc = v_cache.view(-1, hkv * 64)
    if window > 0:
        splits = _pow2(max(1, (4 * num_sms) // (batch * hkv)), max(1, (window + L) // 128), 128)
    else:
        splits = _pow2(max(1, int((16 * num_sms) // (batch * hkv) * 0.5)), max(1, max_keys // 256), 512)
    wo = torch.empty((tokens * hq * splits, 64), device=q.device,
                     dtype=torch.float16 if window <= 0 else torch.float32)
    wl = torch.empty((tokens * hq * splits,), device=q.device, dtype=torch.float32)
    args = (q, kc, vc, page_table, cache_seqlens, ks, vs, wo, wl, page_table.stride(0), kc.stride(0), scale * LOG2E)
    if window > 0:
        _sl_kernel[(batch * hkv, splits)](*args, L=L, HQ=hq, HKV=hkv, G=g, BM=bm, WINDOW=window, SPLITS=splits,
                                          FP8QK=fp8qk, BLOCK_N=64, num_warps=4, num_stages=3)
    else:
        _ver_kernel[(batch * hkv, splits)](*args, L=L, HQ=hq, HKV=hkv, G=g, BM=bm, SPLITS=splits, FP8QK=fp8qk,
                                           EXH=exh, BLOCK_N=64, num_warps=4, num_stages=3)
    if out is None:
        out = torch.empty((tokens, hq, 64), device=q.device, dtype=torch.bfloat16)
    _combine_kernel[(tokens * hq,)](wo, wl, out, SPLITS=splits, BS=max(2, triton.next_power_of_2(splits)),
                                    num_warps=1 if splits <= 32 else 4)
    return out


def applicable(q, k_cache, page_table, max_seqlen_q, causal, softcap, window_size, cu_seqlens_q):
    if not ENABLED or not q.is_cuda or q.dim() != 3 or q.shape[-1] != 64:
        return 0
    if q.dtype != torch.float8_e4m3fn or k_cache.dtype != torch.float8_e4m3fn:
        return 0
    if k_cache.dim() != 4 or k_cache.shape[1] != 1 or k_cache.shape[-2] * 64 != 128 or not k_cache.is_contiguous():
        return 0
    if not causal or (softcap or 0.0) != 0.0 or page_table is None or page_table.dtype != torch.int32:
        return 0
    if not isinstance(max_seqlen_q, int) or max_seqlen_q != 8:
        return 0
    batch = page_table.shape[0]
    if batch < 1 or batch > 64 or q.shape[0] != batch * max_seqlen_q or q.shape[1] % k_cache.shape[-2]:
        return 0
    left = window_size[0] if window_size is not None else -1
    right = window_size[1] if window_size is not None else -1
    if right not in (0, -1):
        return 0
    return left + 1 if left >= 0 else -1


def attention(q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q, max_seqlen_q, softmax_scale, causal,
              window_size, softcap, k_descale, v_descale, out, stock):
    """Return the attention output [tokens, hq, 64] (bf16), or stock() when this shape is not ours."""
    global ENABLED
    try:
        win = applicable(q, k_cache, page_table, max_seqlen_q, causal, softcap, window_size, cu_seqlens_q)
        if win == 0:
            return stock()
        key = ("sl" if win > 0 else "full", win, page_table.shape[0], max_seqlen_q)
        state = _STATE.get(key)
        capturing = torch.cuda.is_current_stream_capturing()
        if state is None:
            if capturing:
                return stock()
            ref = stock()
            ref = ref[0] if isinstance(ref, tuple) else ref
            refc = ref.float().clone()
            mine = _run(q.contiguous(), k_cache, v_cache, page_table, cache_seqlens, max_seqlen_q, softmax_scale,
                        win, k_descale, v_descale, None)
            err = ((mine.float() - refc).norm() / refc.norm().clamp(min=1e-20)).item()
            ok = bool(torch.isfinite(mine).all().item()) and err < TOL
            _STATE[key] = ok
            logger.info("muse_fast attn %s err %.2e -> %s", key, err, "on" if ok else "stock")
            return ref
        if not state:
            return stock()
        return _run(q.contiguous(), k_cache, v_cache, page_table, cache_seqlens, max_seqlen_q, softmax_scale, win,
                    k_descale, v_descale, out)
    except Exception as ex:  # noqa: BLE001
        ENABLED = False
        logger.warning("muse_fast attn disabled: %s", str(ex)[:300])
        return stock()
