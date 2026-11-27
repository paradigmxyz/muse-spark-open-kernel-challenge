"""Muse Spark decode and speculative-verify attention over an FP8 paged KV cache, in one launch.

For a decode step (one query token per request) or a verify block (``q_len`` draft tokens per
request, causal inside the block), this replaces the four kernels SGLang runs per layer on
FA3 with an FP8 E4M3 cache:

    FusedQKNorm (+ K/V store) -> flash_attn_with_kvcache -> FusedRMSNormGate

Grid ``(batch, kv_head, split)``. Every program

1. normalizes its query rows from the fused QKV projection output (per-head RMS norm,
   interleaved RoPE from the model's cos/sin cache on sliding layers, E4M3), with the same
   arithmetic and roundings as ``FusedQKNorm``;
2. attends its share of the request's past keys (split-KV flash decoding, E4M3 Q.K);
3. if it is the request's last split, also builds the block's own keys and values the same
   way, writes them to their cache rows (rows padded to slot 0 are skipped, as the stock
   store does) and attends them causally from registers;
4. adds its partial result to a per-(request, kv head) accumulator. Q and K are RMS-normed,
   so every logit is bounded (|q.k| * scale * log2(e) < 2^7 for any head), and partials
   rescaled to the fixed reference ``exp2(0)`` can be summed directly without overflow or
   underflow. The last program to arrive (an atomic ticket) divides, rounds the attention
   output to BF16 as FA3 does, applies ``rmsnorm(o) * sigmoid(gate)`` and re-zeroes the
   accumulator and ticket for the next launch.

Splits come from shapes only and the per-split key range from the device-side lengths, so
one CUDA graph serves any lengths. The workspace (accumulators and tickets, ~1 MB at 32
verify requests) is allocated once per device and only grows.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import triton
import triton.language as tl

FP8_E4M3_MAX = tl.constexpr(448.0)


@triton.jit
def _norm_rope_fp8(
    x,  # [R, D] fp32: raw rows of the projection output
    pos,  # [R] int64 positions (read only with HAS_ROPE)
    COS_SIN,  # [max_pos, D] fp32, cos then sin halves
    row_ok,
    eps,
    D: tl.constexpr,
    HAS_ROPE: tl.constexpr,
):
    """FusedQKNorm's arithmetic for an FP8 cache: RMS norm, BF16, RoPE, BF16, clamp."""
    R: tl.constexpr = x.shape[0]
    var = tl.sum(x * x, axis=1) / D
    x = x * tl.rsqrt(var + eps)[:, None]
    if HAS_ROPE:
        x = x.to(tl.bfloat16).to(tl.float32)
        xe, xo = tl.split(tl.reshape(x, (R, D // 2, 2)))
        f = tl.arange(0, D // 2)
        cs = COS_SIN + pos[:, None] * D + f[None, :]
        cos = tl.load(cs, mask=row_ok[:, None], other=1.0)
        sin = tl.load(cs + D // 2, mask=row_ok[:, None], other=0.0)
        x = tl.reshape(tl.join(xe * cos - xo * sin, xe * sin + xo * cos), (R, D))
    x = x.to(tl.bfloat16).to(tl.float32)
    return tl.minimum(tl.maximum(x, -FP8_E4M3_MAX), FP8_E4M3_MAX)


@triton.jit(do_not_specialize=["num_splits"])
def _muse_spark_decode_attention_kernel(
    QKV,  # [B * L, (HQ + 2 * HKV) * D + HQ * D] bf16: q | k | v | gate, row stride stride_qkv
    POS,  # [B * L] int64
    COS_SIN,  # [max_pos, D] fp32 (read only with HAS_ROPE)
    K_CACHE,  # [slots, HKV * D] fp8
    V_CACHE,  # [slots, HKV * D] fp8
    CACHE_LOC,  # [B * L] int64 cache row of each new token
    PAGE_TABLE,  # [B, >= max len] int32 cache row of each position (page size 1)
    CACHE_SEQLENS,  # [B] int32 cached tokens per request, the block's own included
    OUT,  # [B * L, HQ * D] bf16
    ACC,  # [B * HKV, ROWS, D] fp32, zero between launches
    ROW_SUM,  # [B * HKV, ROWS] fp32, zero between launches
    TICKET,  # [B * HKV] int32, zero between launches
    stride_qkv,
    stride_pt,
    num_splits,
    qk_scale,  # softmax scale * log2(e)
    eps,
    L: tl.constexpr,
    HKV: tl.constexpr,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    ROWS: tl.constexpr,  # next_pow2(L * GROUP), >= 16
    NEW: tl.constexpr,  # next_pow2(L), >= 16
    WINDOW: tl.constexpr,  # keys a query sees, itself included; 0 = all
    BLOCK_N: tl.constexpr,
    HAS_ROPE: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    s = tl.program_id(2)
    HQ: tl.constexpr = HKV * GROUP
    d = tl.arange(0, D)

    # Past keys t < past; query j of the block sits at position past + j.
    past = tl.load(CACHE_SEQLENS + b) - L
    if WINDOW > 0:
        start = tl.maximum(past - WINDOW + 1, 0)
        all_visible_from = past + L - WINDOW  # keys every query of the block sees
    else:
        start = 0
        all_visible_from = 0
    chunk = tl.cdiv(tl.cdiv(past - start, num_splits), BLOCK_N) * BLOCK_N
    lo = start + s * chunk
    hi = tl.minimum(lo + chunk, past)

    # First tile's cache rows and K/V, issued before the query prologue so they overlap it;
    # page-table rows run two tiles ahead and K/V one tile ahead in the loop.
    offs_n = tl.arange(0, BLOCK_N)
    t = lo + offs_n
    row = tl.load(PAGE_TABLE + b * stride_pt + t, mask=t < hi, other=0)
    kv_off = (row.to(tl.int64) * HKV + h) * D
    k_tile = tl.load(K_CACHE + kv_off[:, None] + d[None, :], mask=(t < hi)[:, None], other=0.0)
    v_tile = tl.load(V_CACHE + kv_off[:, None] + d[None, :], mask=(t < hi)[:, None], other=0.0)
    t = t + BLOCK_N
    row_next = tl.load(PAGE_TABLE + b * stride_pt + t, mask=t < hi, other=0)

    # This program's query rows r = (token j, head h * GROUP + g).
    r = tl.arange(0, ROWS)
    j = r // GROUP
    head = h * GROUP + r % GROUP
    row_ok = j < L
    tok = b * L + j
    src = QKV + tok[:, None] * stride_qkv + head[:, None] * D + d[None, :]
    gate = tl.load(src + (HQ + 2 * HKV) * D, mask=row_ok[:, None], other=0.0)
    pos = tl.load(POS + tok, mask=row_ok, other=0).to(tl.int64)
    x = tl.load(src, mask=row_ok[:, None], other=0.0).to(tl.float32)
    q = _norm_rope_fp8(x, pos, COS_SIN, row_ok, eps, D, HAS_ROPE).to(tl.float8e4nv)

    m_i = tl.full((ROWS,), -1.0e30, tl.float32)
    l_i = tl.zeros((ROWS,), tl.float32)
    acc = tl.zeros((ROWS, D), tl.float32)
    for t0 in range(lo, hi, BLOCK_N):
        t = t0 + offs_n
        kv_off = (row_next.to(tl.int64) * HKV + h) * D
        nxt = (t + BLOCK_N < hi)[:, None]
        k_next = tl.load(K_CACHE + kv_off[:, None] + d[None, :], mask=nxt, other=0.0)
        v_next = tl.load(V_CACHE + kv_off[:, None] + d[None, :], mask=nxt, other=0.0)
        t2 = t + 2 * BLOCK_N
        row_next = tl.load(PAGE_TABLE + b * stride_pt + t2, mask=t2 < hi, other=0)

        sc = tl.dot(q, tl.trans(k_tile)) * qk_scale
        if (t0 >= all_visible_from) & (t0 + BLOCK_N <= hi):
            m_new = tl.maximum(m_i, tl.max(sc, 1))
            p = tl.exp2(sc - m_new[:, None])
        else:
            vis = (t < hi)[None, :]
            if WINDOW > 0:
                vis = vis & (t[None, :] > (past + j)[:, None] - WINDOW)
            sc = tl.where(vis, sc, -1.0e30)
            m_new = tl.maximum(m_i, tl.max(sc, 1))
            p = tl.where(vis, tl.exp2(sc - m_new[:, None]), 0.0)
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_tile.to(tl.bfloat16))
        m_i = m_new
        k_tile = k_next
        v_tile = v_next

    # The block's own keys and values: normalized, stored, attended causally.
    if s == num_splits - 1:
        n = tl.arange(0, NEW)
        n_ok = n < L
        new_src = QKV + (b * L + n)[:, None] * stride_qkv + d[None, :]
        kx = tl.load(new_src + (HQ + h) * D, mask=n_ok[:, None], other=0.0).to(tl.float32)
        n_pos = tl.load(POS + b * L + n, mask=n_ok, other=0).to(tl.int64)
        k_new = _norm_rope_fp8(kx, n_pos, COS_SIN, n_ok, eps, D, HAS_ROPE).to(tl.float8e4nv)
        vx = tl.load(new_src + (HQ + HKV + h) * D, mask=n_ok[:, None], other=0.0).to(tl.float32)
        v_new = tl.minimum(tl.maximum(vx, -FP8_E4M3_MAX), FP8_E4M3_MAX).to(tl.float8e4nv)
        loc = tl.load(CACHE_LOC + b * L + n, mask=n_ok, other=0).to(tl.int64)
        dst = (loc * HKV + h) * D
        store_ok = (n_ok & (loc != 0))[:, None]  # slot 0 is the CUDA-graph padding row
        tl.store(K_CACHE + dst[:, None] + d[None, :], k_new, mask=store_ok)
        tl.store(V_CACHE + dst[:, None] + d[None, :], v_new, mask=store_ok)

        sc = tl.dot(q, tl.trans(k_new)) * qk_scale
        vis = n_ok[None, :] & (n[None, :] <= j[:, None])
        sc = tl.where(vis, sc, -1.0e30)
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        p = tl.where(vis, tl.exp2(sc - m_new[:, None]), 0.0)
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_new.to(tl.bfloat16))
        m_i = m_new

    # Merge at the fixed reference exp2(0) (see the module docstring).
    pair = b * HKV + h
    f = tl.exp2(m_i)
    acc_ptr = ACC + (pair * ROWS + r[:, None]) * D + d[None, :]
    sum_ptr = ROW_SUM + pair * ROWS + r
    acc_ok = row_ok[:, None] & (d[None, :] < D)
    tl.atomic_add(acc_ptr, acc * f[:, None], mask=acc_ok, sem="relaxed", scope="gpu")
    tl.atomic_add(sum_ptr, l_i * f, mask=row_ok, sem="relaxed", scope="gpu")
    # The CTA barrier then one thread's acq_rel ticket orders every thread's adds before it.
    tl.debug_barrier()
    ticket = tl.atomic_add(TICKET + pair, 1, sem="acq_rel", scope="gpu")
    if ticket == num_splits - 1:
        o = tl.load(acc_ptr, cache_modifier=".cg")
        l_sum = tl.load(sum_ptr, cache_modifier=".cg")
        o = o / tl.where(row_ok, l_sum, 1.0)[:, None]
        o = o.to(tl.bfloat16).to(tl.float32)  # FA3 returns BF16
        o = o / tl.sqrt(tl.sum(o * o, axis=1) / D + eps)[:, None]
        o = o * tl.sigmoid(gate.to(tl.float32))
        out = OUT + tok[:, None] * (HQ * D) + head[:, None] * D + d[None, :]
        tl.store(out, o.to(tl.bfloat16), mask=row_ok[:, None])
        # Re-zero for the next launch once every thread has read the sums.
        tl.debug_barrier()
        tl.store(acc_ptr, tl.zeros((ROWS, D), tl.float32), cache_modifier=".cg")
        tl.store(sum_ptr, tl.zeros((ROWS,), tl.float32), cache_modifier=".cg")
        tl.atomic_xchg(TICKET + pair, 0, sem="relaxed", scope="gpu")


# Per device: every workspace ever handed out, newest last. Older ones stay alive because
# captured CUDA graphs keep their addresses.
_WORKSPACES: Dict[torch.device, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}


def _workspace(device: torch.device, pairs: int, rows: int, head_dim: int):
    held = _WORKSPACES.setdefault(device, [])
    if held:
        acc, row_sum, ticket = held[-1]
        if row_sum.numel() >= pairs * rows and ticket.numel() >= pairs:
            return held[-1]
        pairs, rows = max(pairs, ticket.numel()), max(rows, row_sum.numel() // ticket.numel())
    n = max(pairs, 64)
    held.append(
        (
            torch.zeros(n * rows * head_dim, dtype=torch.float32, device=device),
            torch.zeros(n * rows, dtype=torch.float32, device=device),
            torch.zeros(n, dtype=torch.int32, device=device),
        )
    )
    return held[-1]


def _num_sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def launch_config(
    batch: int, num_kv_heads: int, window: int, device: torch.device
) -> Tuple[int, int]:
    """(splits, BLOCK_N): about two programs per SM over the (request, kv head) pairs.

    A sliding layer's past span is fixed (window - 1 keys), so its split is one or a few
    tiles; a full layer's span is only known on the device, where each split takes an
    equal share of the request's length.
    """
    pairs = batch * num_kv_heads
    splits = max(1, 2 * _num_sms(device) // pairs)
    if window:
        # Each split loops over its share of tiles, so the split count is capped only by the
        # tile count; 64-key tiles measured fastest from 4 to 32 requests (H100).
        span = window - 1
        block_n = min(64, max(32, triton.next_power_of_2(triton.cdiv(span, splits))))
        return min(splits, triton.cdiv(span, block_n)), block_n
    return splits, 128


def split_kv_pays_off(
    batch: int, num_kv_heads: int, window: int, device, q_len: int = 1
) -> bool:
    """Whether this kernel beats FA3 with the fused FP8 K/V store (measured on H100, 2 kv
    heads, 4K-80K context). Sliding layers: up to 64 (request, kv head) pairs, the largest
    measured (verify 1-32 requests 1.26-2.4x, decode 8-32 requests 1.3-2.1x). Full layers: a
    single request (decode 1.43x); from two requests FA3's large tiles win over the split-KV
    schedule."""
    pairs = batch * num_kv_heads
    if window:
        return pairs <= 64
    return pairs <= 2


def merge_is_bounded(head_dim: int, softmax_scale: float) -> bool:
    """Whether the fixed-reference split merge is safe in fp32 for this head.

    Unit-RMS q and k give |q.k| <= head_dim, times at most (1 + 2^-4)^2 for their E4M3
    rounding. Partials are scaled by exp2(logit * log2(e)); with up to 2^17 keys and
    |v| <= 448 the fp32 sums stay finite while that exponent is at most 100.
    """
    return head_dim * 1.13 * softmax_scale * 1.4426950408889634 <= 100.0


def muse_spark_decode_attention(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: Optional[torch.Tensor],
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_loc: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    *,
    q_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    window: int,
    softmax_scale: float,
    eps: float,
    num_splits: Optional[int] = None,
    block_n: Optional[int] = None,
    num_warps: int = 4,
    num_stages: int = 2,
) -> torch.Tensor:
    """Gated, QK-normed attention of a decode step or verify block; returns BF16
    ``[batch * q_len, num_q_heads * head_dim]`` and writes the block's K/V to the cache.

    qkv: ``[batch * q_len, >= (2 * num_q_heads + 2 * num_kv_heads) * head_dim]`` BF16, q | k |
    v | gate, unit stride. positions, cache_loc: ``[>= batch * q_len]``. k_cache, v_cache:
    ``[slots, num_kv_heads * head_dim]`` E4M3 (page size 1, unit scales). page_table: int32
    ``[batch, *]`` cache row of each position. cache_seqlens: int32 ``[batch]``, the block
    included (FA3's convention). window: keys a query sees, itself included (0 = all).
    """
    tokens = qkv.shape[0]
    batch = tokens // q_len
    group = num_q_heads // num_kv_heads
    assert batch * q_len == tokens and group * num_kv_heads == num_q_heads
    assert qkv.dtype == torch.bfloat16 and qkv.stride(-1) == 1
    assert k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn
    assert k_cache.is_contiguous() and v_cache.is_contiguous()
    assert k_cache.shape[1] == num_kv_heads * head_dim
    assert page_table.dtype == torch.int32 and page_table.stride(-1) == 1
    assert merge_is_bounded(head_dim, softmax_scale)
    device = qkv.device
    if num_splits is None or block_n is None:
        num_splits, block_n = launch_config(batch, num_kv_heads, window, device)
    rows = max(16, triton.next_power_of_2(q_len * group))
    pairs = batch * num_kv_heads
    acc, row_sum, ticket = _workspace(device, pairs, rows, head_dim)
    out = torch.empty(
        (tokens, num_q_heads * head_dim), dtype=torch.bfloat16, device=device
    )
    has_rope = cos_sin_cache is not None
    _muse_spark_decode_attention_kernel[(batch, num_kv_heads, num_splits)](
        qkv,
        positions,
        cos_sin_cache if has_rope else qkv,
        k_cache,
        v_cache,
        cache_loc,
        page_table,
        cache_seqlens,
        out,
        acc,
        row_sum,
        ticket,
        qkv.stride(0),
        page_table.stride(0),
        num_splits,
        softmax_scale * 1.4426950408889634,
        eps,
        L=q_len,
        HKV=num_kv_heads,
        GROUP=group,
        D=head_dim,
        ROWS=rows,
        NEW=max(16, triton.next_power_of_2(q_len)),
        WINDOW=window,
        BLOCK_N=block_n,
        HAS_ROPE=has_rope,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out
