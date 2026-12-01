"""Fused gated attention for MuseSpark1x decode and speculative-verify steps.

Replaces, per attention layer and step, the chain between the QKV and output
projections when the KV cache is FP8:

    q, k = FusedQKNorm(qkv, positions, cos_sin_cache)   # per-head RMSNorm, RoPE
    set_kv_buffer(k, v)                                  # E4M3 store at cache_loc
    o = flash_attn_with_kvcache(q.to(fp8), ...)          # paged, causal, window
    o = rms_norm_gate(o, gate)                           # RMSNorm x sigmoid(gate)

with two Triton kernels. The split kernel runs one program per (KV split, KV
head, request): it normalizes the step's queries, attends its slice of the
cached keys through the page table and writes a partial output with its
log-sum-exp. The last split that holds cached keys also normalizes the step's
new keys, stores them and the values to the cache, and attends them causally
from registers, so no program reads a cache row another one writes. The merge
kernel runs one program per (token, query head): it merges the splits, then
applies the output RMSNorm and the gate.

Rounding follows the unfused path: the normed q and k are rounded to BF16
before and after RoPE, and the query is rounded to E4M3 as FA3 receives it.
The dots run in FP16, exact for E4M3 operands, with FP32 accumulation.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.fused_op import BaseFusedOp
from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.kernels.spec import CapabilityRequirement, KernelBackend

FP8_E4M3_MAX = 448.0
LOG2E = 1.4426950408889634
BLOCK_N = 64
# Device-side copies: jitted functions may only read constexpr globals.
_E4M3_MAX = tl.constexpr(FP8_E4M3_MAX)
_BLOCK_N = tl.constexpr(BLOCK_N)


@triton.jit
def _normed_rows(
    x_ptrs, mask, pos, cos_sin_ptr, dcol, D: tl.constexpr, EPS, ROPE: tl.constexpr
):
    """RMSNorm (and interleaved RoPE) of the D-wide rows at x_ptrs, BF16-rounded."""
    x = tl.load(x_ptrs[:, None] + dcol[None, :], mask=mask, other=0.0)
    x = x.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / D + EPS)
    y = (x * rstd[:, None]).to(tl.bfloat16).to(tl.float32)
    if ROPE:
        xp = tl.load(x_ptrs[:, None] + (dcol ^ 1)[None, :], mask=mask, other=0.0)
        yp = (xp.to(tl.float32) * rstd[:, None]).to(tl.bfloat16).to(tl.float32)
        cs = cos_sin_ptr + pos.to(tl.int64)[:, None] * D + (dcol // 2)[None, :]
        cos = tl.load(cs, mask=mask, other=1.0)
        sin = tl.load(cs + D // 2, mask=mask, other=0.0)
        even = (dcol % 2 == 0)[None, :]
        y = tl.where(even, y * cos - yp * sin, yp * sin + y * cos)
    return y.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _to_e4m3(x):
    return tl.minimum(tl.maximum(x, -_E4M3_MAX), _E4M3_MAX).to(tl.float8e4nv)


@triton.jit
def _softmax_step(m_i, l_i, acc, s, visible, v):
    """One online-softmax step over scores s (log2 units) and FP16 values v."""
    s = tl.where(visible, s, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(s, axis=1))
    alpha = tl.math.exp2(m_i - m_new)
    p = tl.math.exp2(s - m_new[:, None])
    l_i = l_i * alpha + tl.sum(p, axis=1)
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
    return m_new, l_i, acc


@triton.jit
def _split_range(cache_seqlens_ptr, b, num_splits, L: tl.constexpr, WINDOW: tl.constexpr):
    """(first cached key, keys per split, splits holding cached keys) of request b."""
    cached = tl.maximum(tl.load(cache_seqlens_ptr + b) - L, 0)
    lo = cached * 0
    if WINDOW > 0:
        lo = tl.maximum(cached - (WINDOW - 1), 0)
    chunk = tl.cdiv(tl.cdiv(cached - lo, num_splits), _BLOCK_N) * _BLOCK_N
    chunk = tl.maximum(chunk, _BLOCK_N)
    active = tl.maximum(tl.cdiv(cached - lo, chunk), 1)
    return cached, lo, chunk, active


@triton.jit
def _gated_decode_split_kernel(
    qkv_ptr,
    positions_ptr,
    cos_sin_ptr,
    cache_seqlens_ptr,
    page_table_ptr,
    cache_loc_ptr,
    k_cache_ptr,  # [rows, HKV * D] E4M3 viewed as uint8
    v_cache_ptr,
    k_scale_ptr,
    v_scale_ptr,
    part_o_ptr,  # [B * HKV * num_splits * L * G, D] fp32
    part_lse_ptr,  # [B * HKV * num_splits * L * G] fp32, log2 units
    stride_qkv,
    stride_page_table,
    num_splits,
    score_scale,  # softmax scale * log2(e)
    eps,
    L: tl.constexpr,
    G: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    WINDOW: tl.constexpr,
    ROPE: tl.constexpr,
    SCALED: tl.constexpr,
    M_PAD: tl.constexpr,
    L_PAD: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    split = tl.program_id(0)
    h = tl.program_id(1)
    b = tl.program_id(2)
    M: tl.constexpr = L * G
    ROW: tl.constexpr = HKV * D

    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    cached, lo, chunk, active = _split_range(
        cache_seqlens_ptr, b, num_splits, L, WINDOW
    )
    if split >= active:
        return

    # Row r is block token r // G of query head h * G + r % G.
    offs_r = tl.arange(0, M_PAD)
    dcol = tl.arange(0, D)
    tok = offs_r // G
    row_ok = offs_r < M
    q_mask = row_ok[:, None]
    t = (b * L + tok).to(tl.int64)
    pos = tl.load(positions_ptr + t, mask=row_ok, other=0)
    q_ptrs = qkv_ptr + t * stride_qkv + (h * G + offs_r % G) * D
    q = _normed_rows(q_ptrs, q_mask, pos, cos_sin_ptr, dcol, D, eps, ROPE)
    q = _to_e4m3(q).to(tl.float16)

    if SCALED:
        score_scale = score_scale * tl.load(k_scale_ptr)
    start = lo + split * chunk
    end = tl.minimum(start + chunk, cached)
    first_visible = cached + tok - (WINDOW - 1)

    m_i = tl.full([M_PAD], -1.0e30, tl.float32)
    l_i = tl.zeros([M_PAD], tl.float32)
    acc = tl.zeros([M_PAD, D], tl.float32)
    offs_n = tl.arange(0, _BLOCK_N)
    pt_row = page_table_ptr + b.to(tl.int64) * stride_page_table
    for n0 in range(start, end, _BLOCK_N):
        key_pos = n0 + offs_n
        valid = key_pos < end
        if PAGE == 1:
            row = tl.load(pt_row + key_pos, mask=valid, other=0).to(tl.int64)
        else:
            page = tl.load(pt_row + key_pos // PAGE, mask=valid, other=0)
            row = page.to(tl.int64) * PAGE + key_pos % PAGE
        off = row * ROW + h * D
        k = tl.load(
            k_cache_ptr + off[:, None] + dcol[None, :], mask=valid[:, None], other=0
        )
        v = tl.load(
            v_cache_ptr + off[:, None] + dcol[None, :], mask=valid[:, None], other=0
        )
        k = k.to(tl.float8e4nv, bitcast=True).to(tl.float16)
        v = v.to(tl.float8e4nv, bitcast=True).to(tl.float16)
        s = tl.dot(q, tl.trans(k)) * score_scale
        visible = valid[None, :]
        if WINDOW > 0:
            visible = visible & (key_pos[None, :] >= first_visible[:, None])
        m_i, l_i, acc = _softmax_step(m_i, l_i, acc, s, visible, v)

    if split == active - 1:
        offs_i = tl.arange(0, L_PAD)
        i_ok = offs_i < L
        ti = (b * L + offs_i).to(tl.int64)
        pos_i = tl.load(positions_ptr + ti, mask=i_ok, other=0)
        k_ptrs = qkv_ptr + ti * stride_qkv + (HQ + h) * D
        kn = _normed_rows(k_ptrs, i_ok[:, None], pos_i, cos_sin_ptr, dcol, D, eps, ROPE)
        v_ptrs = qkv_ptr + ti * stride_qkv + (HQ + HKV + h) * D
        vn = tl.load(v_ptrs[:, None] + dcol[None, :], mask=i_ok[:, None], other=0.0)
        vn = vn.to(tl.float32)
        if SCALED:
            kn = kn / tl.load(k_scale_ptr)
            vn = vn / tl.load(v_scale_ptr)
        kn8 = _to_e4m3(kn)
        vn8 = _to_e4m3(vn)
        loc = tl.load(cache_loc_ptr + ti, mask=i_ok, other=0).to(tl.int64)
        # Slot zero is reserved for CUDA-graph padding.
        store_mask = (i_ok & (loc != 0))[:, None]
        c_off = loc * ROW + h * D
        tl.store(
            k_cache_ptr + c_off[:, None] + dcol[None, :],
            kn8.to(tl.uint8, bitcast=True),
            mask=store_mask,
        )
        tl.store(
            v_cache_ptr + c_off[:, None] + dcol[None, :],
            vn8.to(tl.uint8, bitcast=True),
            mask=store_mask,
        )
        s = tl.dot(q, tl.trans(kn8.to(tl.float16))) * score_scale
        visible = (offs_i[None, :] <= tok[:, None]) & i_ok[None, :]
        if WINDOW > 0:
            visible = visible & (offs_i[None, :] >= tok[:, None] - (WINDOW - 1))
        m_i, l_i, acc = _softmax_step(m_i, l_i, acc, s, visible, vn8.to(tl.float16))

    has_keys = l_i > 0
    l_safe = tl.where(has_keys, l_i, 1.0)
    o = acc / l_safe[:, None]
    lse = tl.where(has_keys, m_i + tl.math.log2(l_safe), float("-inf"))
    pidx = ((b * HKV + h) * num_splits + split).to(tl.int64) * M + offs_r
    tl.store(part_o_ptr + pidx[:, None] * D + dcol[None, :], o, mask=q_mask)
    tl.store(part_lse_ptr + pidx, lse, mask=row_ok)


@triton.jit
def _gated_decode_merge_kernel(
    part_o_ptr,
    part_lse_ptr,
    qkv_ptr,
    cache_seqlens_ptr,
    v_scale_ptr,
    out_ptr,
    stride_qkv,
    num_splits,
    eps,
    L: tl.constexpr,
    G: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    WINDOW: tl.constexpr,
    SCALED: tl.constexpr,
    S_BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    t = tl.program_id(0)
    hq = tl.program_id(1)
    b = t // L
    M: tl.constexpr = L * G

    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    cached, lo, chunk, active = _split_range(
        cache_seqlens_ptr, b, num_splits, L, WINDOW
    )
    base = ((b * HKV + hq // G) * num_splits).to(tl.int64) * M + (t % L) * G + hq % G
    offs_s = tl.arange(0, S_BLOCK)
    dcol = tl.arange(0, D)

    m = -1.0e30
    den = 0.0
    acc = tl.zeros([D], tl.float32)
    for s0 in range(0, active, S_BLOCK):
        ss = s0 + offs_s
        ok = ss < active
        idx = base + ss.to(tl.int64) * M
        lse = tl.load(part_lse_ptr + idx, mask=ok, other=float("-inf"))
        o = tl.load(
            part_o_ptr + idx[:, None] * D + dcol[None, :], mask=ok[:, None], other=0.0
        )
        m_new = tl.maximum(m, tl.max(lse, axis=0))
        r = tl.math.exp2(m - m_new)
        w = tl.math.exp2(lse - m_new)
        den = den * r + tl.sum(w, axis=0)
        acc = acc * r + tl.sum(w[:, None] * o, axis=0)
        m = m_new

    o = acc / den
    if SCALED:
        o = o * tl.load(v_scale_ptr)
    # Stock FA3 returns BF16 before the output RMSNorm.
    o = o.to(tl.bfloat16).to(tl.float32)
    o = o * tl.rsqrt(tl.sum(o * o, axis=0) / D + eps)
    gate_ptrs = qkv_ptr + t.to(tl.int64) * stride_qkv + (HQ + 2 * HKV + hq) * D
    g = tl.load(gate_ptrs + dcol).to(tl.float32)
    o = o * tl.sigmoid(g)
    tl.store(out_ptr + t.to(tl.int64) * (HQ * D) + hq * D + dcol, o.to(tl.bfloat16))


def _num_splits(*, batch: int, num_kv_heads: int, span: int, num_sms: int) -> int:
    # Measured nowhere yet: about four programs per SM, at least two key blocks each.
    splits = triton.cdiv(4 * num_sms, batch * num_kv_heads)
    return max(1, min(splits, triton.cdiv(span, 2 * BLOCK_N), 1024))


class GatedDecodeAttention(BaseFusedOp):
    """QK norm, RoPE, FP8 KV store, attention and output norm x gate for one layer.

    ``qkv`` is the fused projection output ``[tokens, (2 * Hq + 2 * Hkv) * D]``
    (q, k, v, then the gate's logits) for ``tokens = batch * q_len``, each
    request's ``q_len`` new tokens consecutive. ``k_cache`` and ``v_cache`` are
    one layer's E4M3 pools viewed as ``[rows, Hkv * D]``. ``page_table`` maps a
    request's logical pages to pool pages and ``cache_seqlens`` counts each
    request's keys including the new tokens, as FA3 takes them. Returns the
    gated output ``[tokens, Hq * D]`` in BF16.
    """

    op = "muse_spark.gated_decode_attention"
    priority = (KernelBackend.TRITON,)
    capabilities = {
        KernelBackend.TRITON: {CapabilityRequirement.cuda(min_sm=(9, 0))},
    }

    def __init__(
        self,
        *,
        head_dim: int,
        num_q_heads: int,
        num_kv_heads: int,
        window: int,
        softmax_scale: float,
        eps: float,
    ):
        super().__init__()
        self._head_dim = head_dim
        self._num_q_heads = num_q_heads
        self._num_kv_heads = num_kv_heads
        self._window = window
        self._softmax_scale = softmax_scale
        self._eps = eps

    def forward_native(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: Optional[torch.Tensor],
        *,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cache_loc: torch.Tensor,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        q_len: int,
        page_size: int,
        k_scale: Optional[torch.Tensor] = None,
        v_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hq, hkv, d = self._num_q_heads, self._num_kv_heads, self._head_dim
        tokens = qkv.shape[0]
        q, k, v, gate = qkv.split([hq * d, hkv * d, hkv * d, hq * d], dim=-1)
        q = self._norm_rope(q.reshape(tokens, hq, d), positions, cos_sin_cache)
        k = self._norm_rope(k.reshape(tokens, hkv, d), positions, cos_sin_cache)
        k = k.float() / k_scale if k_scale is not None else k.float()
        v = v.float() / v_scale if v_scale is not None else v.float()
        live = cache_loc != 0
        rows = cache_loc[live]
        k_cache[rows] = _clamp_e4m3(k.reshape(tokens, -1)[live]).to(k_cache.dtype)
        v_cache[rows] = _clamp_e4m3(v.reshape(tokens, -1)[live]).to(v_cache.dtype)

        q8 = _clamp_e4m3(q.float()).to(torch.float8_e4m3fn).float()
        out = torch.empty(tokens, hq, d, dtype=torch.float32, device=qkv.device)
        for b in range(tokens // q_len):
            n = int(cache_seqlens[b])
            key_pos = torch.arange(n, device=qkv.device)
            pages = page_table[b, key_pos // page_size].long()
            key_rows = pages * page_size + key_pos % page_size
            keys = k_cache[key_rows].float().view(n, hkv, d)
            values = v_cache[key_rows].float().view(n, hkv, d)
            if k_scale is not None:
                keys, values = keys * k_scale, values * v_scale
            qb = q8[b * q_len : (b + 1) * q_len].view(q_len, hkv, hq // hkv, d)
            scores = torch.einsum("ihgd,nhd->hgin", qb, keys) * self._softmax_scale
            query_pos = n - q_len + torch.arange(q_len, device=qkv.device)
            visible = key_pos[None, :] <= query_pos[:, None]
            if self._window > 0:
                visible &= key_pos[None, :] > query_pos[:, None] - self._window
            scores = scores.masked_fill(~visible, float("-inf")).softmax(dim=-1)
            ob = torch.einsum("hgin,nhd->ihgd", scores, values)
            out[b * q_len : (b + 1) * q_len] = ob.reshape(q_len, hq, d)

        o = out.to(torch.bfloat16).float()
        o = o * torch.rsqrt(o.pow(2).mean(dim=-1, keepdim=True) + self._eps)
        o = o * torch.sigmoid(gate.float().view(tokens, hq, d))
        return o.reshape(tokens, hq * d).to(torch.bfloat16)

    def _norm_rope(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: Optional[torch.Tensor],
    ) -> torch.Tensor:
        x = x.float()
        x = (x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self._eps)).to(
            torch.bfloat16
        )
        if cos_sin_cache is None:
            return x
        cos, sin = cos_sin_cache[positions].float().chunk(2, dim=-1)
        cos, sin = cos[:, None, :], sin[:, None, :]
        x = x.float()
        even, odd = x[..., 0::2], x[..., 1::2]
        rotated = torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1)
        return rotated.flatten(-2).to(torch.bfloat16)

    def forward_triton(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: Optional[torch.Tensor],
        *,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cache_loc: torch.Tensor,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        q_len: int,
        page_size: int,
        k_scale: Optional[torch.Tensor] = None,
        v_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hq, hkv, d = self._num_q_heads, self._num_kv_heads, self._head_dim
        group = hq // hkv
        tokens = qkv.shape[0]
        batch = tokens // q_len
        rows = q_len * group
        span = self._window - 1 if self._window else page_table.shape[1] * page_size
        splits = _num_splits(
            batch=batch,
            num_kv_heads=hkv,
            span=span,
            num_sms=_num_sms(qkv.device),
        )
        scaled = k_scale is not None
        part_o = torch.empty(
            batch * hkv * splits * rows, d, dtype=torch.float32, device=qkv.device
        )
        part_lse = torch.empty(
            batch * hkv * splits * rows, dtype=torch.float32, device=qkv.device
        )
        use_pdl = is_arch_support_pdl()
        pdl = {"USE_PDL": True, "launch_pdl": True} if use_pdl else {"USE_PDL": False}
        _gated_decode_split_kernel[(splits, hkv, batch)](
            qkv,
            positions,
            cos_sin_cache if cos_sin_cache is not None else part_lse,
            cache_seqlens,
            page_table,
            cache_loc,
            k_cache.view(torch.uint8),
            v_cache.view(torch.uint8),
            k_scale if scaled else part_lse,
            v_scale if scaled else part_lse,
            part_o,
            part_lse,
            qkv.stride(0),
            page_table.stride(0),
            splits,
            self._softmax_scale * LOG2E,
            self._eps,
            L=q_len,
            G=group,
            HQ=hq,
            HKV=hkv,
            D=d,
            PAGE=page_size,
            WINDOW=self._window,
            ROPE=cos_sin_cache is not None,
            SCALED=scaled,
            M_PAD=max(16, triton.next_power_of_2(rows)),
            L_PAD=max(16, triton.next_power_of_2(q_len)),
            num_warps=4,
            num_stages=2,
            **pdl,
        )
        out = torch.empty(tokens, hq * d, dtype=torch.bfloat16, device=qkv.device)
        _gated_decode_merge_kernel[(tokens, hq)](
            part_o,
            part_lse,
            qkv,
            cache_seqlens,
            v_scale if scaled else part_lse,
            out,
            qkv.stride(0),
            splits,
            self._eps,
            L=q_len,
            G=group,
            HQ=hq,
            HKV=hkv,
            D=d,
            WINDOW=self._window,
            SCALED=scaled,
            S_BLOCK=max(4, min(64, triton.next_power_of_2(splits))),
            num_warps=2,
            **pdl,
        )
        return out


def _clamp_e4m3(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)


_NUM_SMS: dict = {}


def _num_sms(device: torch.device) -> int:
    if device not in _NUM_SMS:
        _NUM_SMS[device] = torch.cuda.get_device_properties(device).multi_processor_count
    return _NUM_SMS[device]
