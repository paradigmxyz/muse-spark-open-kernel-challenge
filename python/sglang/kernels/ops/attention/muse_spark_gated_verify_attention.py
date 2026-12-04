"""Muse Spark gated GQA attention for speculative-decoding verify blocks (Triton, SM90).

For a TARGET_VERIFY forward pass (every request carries the same q_len draft tokens), this
replaces the chain between the QKV and output projections of ``MuseSpark1xAttention``::

    FusedQKNorm (+ interleaved RoPE) -> set_kv_buffer (FP8) -> q.to(fp8) -> FA3 -> rms_norm_gate

with three kernels:

``_pre``      one program per new token: q RMSNorm (+RoPE) -> FP8 query rows; k RMSNorm (+RoPE)
              and v -> FP8 cache rows at ``cache_loc``.
``_split``    split-KV flash attention over the paged FP8 cache. One program per
              (split, request, KV head) attends all G query heads x q_len block tokens of that
              KV head as one tile (block-diagonal GQA), FP8 QK^T on tensor cores, FP32 online
              softmax, FP16 PV. The last program of each (request, KV head) attends the block's
              own new keys causally.
``_combine``  merges the splits and applies the output RMSNorm x sigmoid(gate) -> BF16.

Same math as the stock chain (the query is rounded to FP8 as FA3's FP8 path does); the
softmax keeps a running maximum, so any score range is handled. Window semantics match FA3's
``window_size=(window - 1, 0)``.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from triton.language.extra.cuda import gdc_wait

_LOG2E = 1.4426950408889634
# Upper bound on the FP32 partial buffer per call (batch x slots x KV heads x tile rows x D).
_PARTIAL_BYTES = 32 << 20


def supported(
    device: torch.device,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_len: int,
    kv_dtype: torch.dtype,
) -> bool:
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (9, 0):
        return False
    group = num_q_heads // num_kv_heads
    return (
        kv_dtype == torch.float8_e4m3fn
        and head_dim == 64
        and num_q_heads % num_kv_heads == 0
        and 2 <= q_len <= 16
        and group * q_len <= 128
    )


_INV_FREQ: Dict[Tuple[float, int, int], torch.Tensor] = {}
_ONES: Dict[int, torch.Tensor] = {}


def _inv_freq(theta: float, d: int, device: torch.device) -> torch.Tensor:
    key = (theta, d, device.index)
    t = _INV_FREQ.get(key)
    if t is None:
        # as SGLang's RotaryEmbedding builds it
        t = 1.0 / (theta ** (torch.arange(0, d, 2, device=device).float() / d))
        _INV_FREQ[key] = t
    return t


def _ones(device: torch.device) -> torch.Tensor:
    t = _ONES.get(device.index)
    if t is None:
        t = _ONES[device.index] = torch.ones((), dtype=torch.float32, device=device)
    return t


@triton.jit
def _rope_rows(x, xs, pos_f, invf, d):
    # interleaved (GPT-J) RoPE on [R, D] rows; xs is x with pairs swapped (index d ^ 1)
    ang = pos_f[:, None] * invf[None, :]
    sign = tl.where((d % 2) == 0, -1.0, 1.0)
    return x * libdevice.cos(ang) + sign[None, :] * xs * libdevice.sin(ang)


@triton.jit
def _pre(
    qkv_ptr,
    kc_ptr,
    vc_ptr,
    ks_ptr,
    vs_ptr,
    pos_ptr,
    loc_ptr,
    invf_ptr,
    q8_ptr,
    qkv_stride,
    eps,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    ROPE: tl.constexpr,
    D: tl.constexpr,
):
    t = tl.program_id(0)
    h = tl.arange(0, HQ)
    hk = tl.arange(0, HKV)
    d = tl.arange(0, D)
    base = qkv_ptr + t.to(tl.int64) * qkv_stride
    loc = tl.load(loc_ptr + t).to(tl.int64)
    x = tl.load(base + h[:, None] * D + d[None, :]).to(tl.float32)
    kx = tl.load(base + (HQ + hk)[:, None] * D + d[None, :]).to(tl.float32)
    vx = tl.load(base + (HQ + HKV + hk)[:, None] * D + d[None, :]).to(tl.float32)
    rs = tl.rsqrt(tl.sum(x * x, 1) / D + eps)
    krs = tl.rsqrt(tl.sum(kx * kx, 1) / D + eps)
    if ROPE:
        pos = tl.load(pos_ptr + t).to(tl.float32)
        invf = tl.load(invf_ptr + d // 2)
        xs = tl.load(base + h[:, None] * D + (d ^ 1)[None, :]).to(tl.float32)
        kxs = tl.load(base + (HQ + hk)[:, None] * D + (d ^ 1)[None, :]).to(tl.float32)
        x = _rope_rows(x, xs, tl.zeros([HQ], tl.float32) + pos, invf, d)
        kx = _rope_rows(kx, kxs, tl.zeros([HKV], tl.float32) + pos, invf, d)
    tl.store(
        q8_ptr + t.to(tl.int64) * (HQ * D) + h[:, None] * D + d[None, :],
        (x * rs[:, None]).to(tl.float8e4nv),
    )
    dst = loc * (HKV * D) + hk[:, None] * D + d[None, :]
    tl.store(kc_ptr + dst, (kx * krs[:, None] / tl.load(ks_ptr)).to(tl.float8e4nv))
    tl.store(vc_ptr + dst, (vx / tl.load(vs_ptr)).to(tl.float8e4nv))


@triton.jit
def _rows(pt_row, kp, end, PAGE: tl.constexpr, I32: tl.constexpr):
    """Flat cache rows of logical positions kp (masked past end); int32 when the cache allows."""
    if PAGE == 1:
        row = tl.load(pt_row + kp, mask=kp < end, other=0)
    else:
        row = tl.load(pt_row + kp // PAGE, mask=kp < end, other=0) * PAGE + kp % PAGE
    if not I32:
        row = row.to(tl.int64)
    return row


@triton.jit
def _split(
    q8_ptr,
    kc_ptr,
    vc_ptr,
    ks_ptr,
    vs_ptr,
    pt_ptr,
    cseq_ptr,
    loc_ptr,
    po_ptr,
    pm_ptr,
    pl_ptr,
    scale,
    pt_stride,
    NSPLIT: tl.constexpr,
    NFOLD: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    L: tl.constexpr,
    G: tl.constexpr,
    MPAD: tl.constexpr,
    NPAD: tl.constexpr,
    PAGE: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
    I32: tl.constexpr,
):
    # grid (HKV, NSLOT, B): NSPLIT programs split the cached keys; the block's own new keys go to
    # one more program, or (NFOLD) to the last split's program. The KV heads of one split are
    # adjacent in launch order, so the halves of a cache row (HKV x 64 bytes) are requested together.
    NSLOT: tl.constexpr = NSPLIT if NFOLD else NSPLIT + 1
    gdc_wait()  # PDL: the query rows and the new cache rows come from _pre
    g = tl.program_id(0)
    s_id = tl.program_id(1)
    b = tl.program_id(2)
    seq = tl.load(cseq_ptr + b) - L  # cached tokens before the block
    scale = scale * tl.load(ks_ptr)  # keys are e4m3 * k_scale
    ROW: tl.constexpr = HKV * D

    r = tl.arange(0, MPAD)  # tile row = block token j, query head i of this KV head
    j = r // G
    i = r % G
    rvalid = r < G * L
    d = tl.arange(0, D)
    tok = b * L + j
    q = tl.load(
        q8_ptr
        + tok.to(tl.int64)[:, None] * (HQ * D)
        + ((g * G + i) * D)[:, None]
        + d[None, :],
        mask=rvalid[:, None],
        other=0.0,
    )
    qpos = seq + j
    m_i = tl.full([MPAD], -1e30, tl.float32)
    l_i = tl.zeros([MPAD], tl.float32)
    acc = tl.zeros([MPAD, D], tl.float32)

    if s_id < NSPLIT:
        if WINDOW > 0:
            lo = tl.maximum(seq - (WINDOW - 1), 0)
        else:
            lo = seq * 0
        chunk = tl.cdiv(tl.cdiv(seq - lo, NSPLIT), BLOCK_N) * BLOCK_N
        start = lo + s_id * chunk
        end = tl.minimum(seq, start + chunk)
        pt_row = pt_ptr + b.to(tl.int64) * pt_stride
        offs = tl.arange(0, BLOCK_N)
        # one branch-free loop body (a branch inside it stops Triton's software pipelining)
        for kb in range(start, end, BLOCK_N):
            kp = kb + offs
            off = _rows(pt_row, kp, end, PAGE, I32)[:, None] * ROW + g * D + d[None, :]
            k = tl.load(kc_ptr + off, mask=(kp < end)[:, None], other=0.0)
            v = tl.load(vc_ptr + off, mask=(kp < end)[:, None], other=0.0)
            sc = tl.dot(q, tl.trans(k)) * scale
            msk = (kp < end)[None, :]
            if WINDOW > 0:
                msk = msk & (kp[None, :] > (qpos - WINDOW)[:, None])
            sc = tl.where(msk, sc, -1e30)
            # online softmax: FP32 running max and sum, exact for any score range
            m_new = tl.maximum(m_i, tl.max(sc, 1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(sc - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = tl.dot(p.to(tl.float16), v.to(tl.float16), acc * alpha[:, None])
            m_i = m_new
    if s_id == NSLOT - 1:
        # the block's own new tokens (written by _pre), causal inside the block
        jn = tl.arange(0, NPAD)
        nv = jn < L
        loc = tl.load(loc_ptr + b * L + jn, mask=nv, other=0).to(tl.int64)
        off = loc[:, None] * ROW + g * D + d[None, :]
        k = tl.load(kc_ptr + off, mask=nv[:, None], other=0.0)
        v = tl.load(vc_ptr + off, mask=nv[:, None], other=0.0)
        sc = tl.dot(q.to(tl.float16), tl.trans(k.to(tl.float16))) * scale
        sc = tl.where(nv[None, :] & (jn[None, :] <= j[:, None]), sc, -1e30)
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = tl.dot(p.to(tl.float16), v.to(tl.float16), acc * alpha[:, None])
        m_i = m_new

    pidx = ((b * NSLOT + s_id) * HKV + g) * MPAD + r
    tl.store(pm_ptr + pidx, m_i)
    tl.store(pl_ptr + pidx, l_i)
    tl.store(
        po_ptr + pidx.to(tl.int64)[:, None] * D + d[None, :], acc * tl.load(vs_ptr)
    )


@triton.jit
def _combine(
    po_ptr,
    pm_ptr,
    pl_ptr,
    qkv_ptr,
    out_ptr,
    qkv_stride,
    eps,
    NS: tl.constexpr,
    NSP: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    L: tl.constexpr,
    G: tl.constexpr,
    MPAD: tl.constexpr,
    D: tl.constexpr,
    NT: tl.constexpr,
):
    """One program per (request, query head): merge the splits of all L block tokens, then
    rmsnorm(o) * sigmoid(gate)."""
    gdc_wait()  # PDL: the partials come from _split
    b = tl.program_id(0)
    h = tl.program_id(1)
    g = h // G
    i = h % G
    j = tl.arange(0, NT)
    jv = j < L
    d = tl.arange(0, D)
    sp = tl.arange(0, NSP)
    msk = (sp < NS + 1)[:, None] & jv[None, :]
    pidx = ((b * (NS + 1) + sp)[:, None] * HKV + g) * MPAD + (j * G + i)[None, :]
    t = b * L + j
    col = h * D + d
    gate = tl.load(
        qkv_ptr
        + t.to(tl.int64)[:, None] * qkv_stride
        + (HQ + 2 * HKV) * D
        + col[None, :],
        mask=jv[:, None],
        other=0.0,
    ).to(tl.float32)
    ms = tl.load(pm_ptr + pidx, mask=msk, other=-1e30)
    ls = tl.load(pl_ptr + pidx, mask=msk, other=0.0)
    os_ = tl.load(
        po_ptr + pidx.to(tl.int64)[:, :, None] * D + d[None, None, :],
        mask=msk[:, :, None],
        other=0.0,
    )
    m = tl.max(ms, 0)
    w = tl.exp2(ms - m[None, :])
    o = tl.sum(os_ * w[:, :, None], 0) / tl.sum(ls * w, 0)[:, None]
    rs = tl.rsqrt(tl.sum(o * o, 1) / D + eps)
    y = o * rs[:, None] * tl.sigmoid(gate)
    tl.store(
        out_ptr + t.to(tl.int64)[:, None] * (HQ * D) + col[None, :],
        y.to(tl.bfloat16),
        mask=jv[:, None],
    )


@triton.jit
def _combine_rows(
    po_ptr,
    pm_ptr,
    pl_ptr,
    qkv_ptr,
    out_ptr,
    qkv_stride,
    eps,
    NS: tl.constexpr,
    NSP: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    L: tl.constexpr,
    G: tl.constexpr,
    MPAD: tl.constexpr,
    D: tl.constexpr,
):
    """One program per (token, query head), for many splits: same math as _combine."""
    gdc_wait()  # PDL: the partials come from _split
    t = tl.program_id(0)
    h = tl.program_id(1)
    b = t // L
    j = t % L
    g = h // G
    i = h % G
    sp = tl.arange(0, NSP)
    d = tl.arange(0, D)
    sv = sp < NS + 1
    pidx = ((b * (NS + 1) + sp) * HKV + g) * MPAD + j * G + i
    col = h * D + d
    gate = tl.load(qkv_ptr + t.to(tl.int64) * qkv_stride + (HQ + 2 * HKV) * D + col).to(
        tl.float32
    )
    ms = tl.load(pm_ptr + pidx, mask=sv, other=-1e30)
    ls = tl.load(pl_ptr + pidx, mask=sv, other=0.0)
    os_ = tl.load(
        po_ptr + pidx.to(tl.int64)[:, None] * D + d[None, :],
        mask=sv[:, None],
        other=0.0,
    )
    m = tl.max(ms, 0)
    w = tl.exp2(ms - m)
    o = tl.sum(os_ * w[:, None], 0) / tl.sum(ls * w, 0)
    rs = tl.rsqrt(tl.sum(o * o, 0) / D + eps)
    tl.store(
        out_ptr + t.to(tl.int64) * (HQ * D) + col,
        (o * rs * tl.sigmoid(gate)).to(tl.bfloat16),
    )


def _plan(
    batch: int, num_kv_heads: int, mpad: int, head_dim: int, span: int, window: int
) -> Tuple[int, int, int, int]:
    """(splits, BLOCK_N, warps, stages) from shapes only (CUDA-graph safe)."""
    # measured on H200 at 80K-token contexts (work/attn/sweep_full.py)
    block_n, warps, stages = 64, 4, 5
    if window:
        # a 2K window: a few short splits per (request, KV head), fewer as the batch fills the GPU
        ns = 16 if batch <= 4 else (8 if batch < 24 else 6)
    else:
        ns = 128 if batch == 1 else 32
    cap = max(1, _PARTIAL_BYTES // (batch * num_kv_heads * mpad * head_dim * 4) - 1)
    return max(1, min(ns, max(1, span // block_n), cap)), block_n, warps, stages


def gated_verify_attention(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cache_loc: torch.Tensor,
    cache_seqlens: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    q_len: int,
    window: int,
    rope_theta: float,
    softmax_scale: float,
    eps: float,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Attention for a verify block, from the fused QKV-and-gate projection to the gated output.

    qkv bf16 [B * q_len, (2 Hq + 2 Hkv) * 64]: q, k, v, output-gate logits; positions [B * q_len];
    cache_loc [B * q_len] flat cache rows for the new tokens; cache_seqlens int32 [B] (cached tokens
    + q_len); k_cache / v_cache FP8 [pages, page_size, Hkv, 64], contiguous, written in place;
    page_table int32 [B, max_pages] (row stride honoured); window 0 = full context, else the
    number of tokens a query sees (itself included); rope_theta 0 = no RoPE; softmax_scale
    includes the query factor. Returns bf16 [B * q_len, Hq * 64].
    """
    head_dim = k_cache.shape[-1]
    tokens = qkv.shape[0]
    batch = tokens // q_len
    page = k_cache.shape[1]
    group = num_q_heads // num_kv_heads
    dev = qkv.device
    ks = k_scale if k_scale is not None else _ones(dev)
    vs = v_scale if v_scale is not None else _ones(dev)
    rope = bool(rope_theta)
    invf = _inv_freq(rope_theta, head_dim, dev) if rope else ks

    q8 = torch.empty(
        (tokens, num_q_heads * head_dim), dtype=torch.float8_e4m3fn, device=dev
    )
    _pre[(tokens,)](
        qkv,
        k_cache,
        v_cache,
        ks,
        vs,
        positions,
        cache_loc,
        invf,
        q8,
        qkv.stride(0),
        eps,
        HQ=num_q_heads,
        HKV=num_kv_heads,
        ROPE=rope,
        D=head_dim,
        num_warps=2,
    )

    mpad = max(16, triton.next_power_of_2(group * q_len))
    span = (
        min(window, page_table.shape[1] * page)
        if window
        else page_table.shape[1] * page
    )
    ns, block_n, warps, stages = _plan(
        batch, num_kv_heads, mpad, head_dim, span, window
    )
    # sliding: the new tokens ride in the last split (one program and partial slot fewer)
    nfold = bool(window)
    nslot = ns if nfold else ns + 1
    po = torch.empty(
        (batch, nslot, num_kv_heads, mpad, head_dim), dtype=torch.float32, device=dev
    )
    pm = torch.empty(
        (batch, nslot, num_kv_heads, mpad), dtype=torch.float32, device=dev
    )
    pl = torch.empty_like(pm)
    _split[(num_kv_heads, nslot, batch)](
        q8,
        k_cache,
        v_cache,
        ks,
        vs,
        page_table,
        cache_seqlens,
        cache_loc,
        po,
        pm,
        pl,
        softmax_scale * _LOG2E,
        page_table.stride(0),
        NSPLIT=ns,
        NFOLD=nfold,
        HQ=num_q_heads,
        HKV=num_kv_heads,
        L=q_len,
        G=group,
        MPAD=mpad,
        NPAD=max(16, triton.next_power_of_2(q_len)),
        PAGE=page,
        WINDOW=window,
        BLOCK_N=block_n,
        D=head_dim,
        I32=k_cache.numel() < 2**31,
        num_warps=warps,
        num_stages=stages,
        launch_pdl=True,
    )

    out = torch.empty(
        (tokens, num_q_heads * head_dim), dtype=torch.bfloat16, device=dev
    )
    nsp = triton.next_power_of_2(nslot)
    if nsp <= 16:
        _combine[(batch, num_q_heads)](
            po,
            pm,
            pl,
            qkv,
            out,
            qkv.stride(0),
            eps,
            NS=nslot - 1,
            NSP=nsp,
            HQ=num_q_heads,
            HKV=num_kv_heads,
            L=q_len,
            G=group,
            MPAD=mpad,
            D=head_dim,
            NT=max(1, triton.next_power_of_2(q_len)),
            num_warps=2,
            launch_pdl=True,
        )
    else:
        _combine_rows[(tokens, num_q_heads)](
            po,
            pm,
            pl,
            qkv,
            out,
            qkv.stride(0),
            eps,
            NS=nslot - 1,
            NSP=nsp,
            HQ=num_q_heads,
            HKV=num_kv_heads,
            L=q_len,
            G=group,
            MPAD=mpad,
            D=head_dim,
            num_warps=4,
            launch_pdl=True,
        )
    return out
