"""Prefill helpers for FA3 with an FP8 KV cache at page size 1.

store_kv_cast_q runs the K cast, V cast, cache store and Q cast as one kernel. It
rounds as the separate casts do and skips the reserved slot 0 as the cache store
does, so the cache bytes and the FP8 query are unchanged.

gather_kv copies a full-attention layer's K/V rows of each request into a
contiguous buffer, so FA3 can use its non-paged path on the same bytes.

Both return None for any unexpected layout, which keeps the existing path.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _to_e4m3(x):
    return x.to(tl.float8e4nv).to(tl.uint8, bitcast=True)


# num_tokens changes with every batch; specializing on it would recompile mid-run.
@triton.jit(do_not_specialize=["num_tokens"])
def _store_kv_cast_q_kernel(
    q,
    k,
    v,
    k_cache,
    v_cache,
    cache_loc,
    q_out,
    num_tokens,
    q_stride,
    k_stride,
    v_stride,
    Q_WIDTH: tl.constexpr,
    KV_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = token < num_tokens
    token64 = token.to(tl.int64)
    q_col = tl.arange(0, Q_WIDTH)
    q_val = tl.load(
        q + token64[:, None] * q_stride + q_col[None, :], mask=live[:, None], other=0.0
    )
    tl.store(
        q_out + token64[:, None] * Q_WIDTH + q_col[None, :],
        _to_e4m3(q_val.to(tl.float32)),
        mask=live[:, None],
    )
    kv_col = tl.arange(0, KV_WIDTH)
    loc = tl.load(cache_loc + token, mask=live, other=0).to(tl.int64)
    write = (live & (loc != 0))[:, None]
    k_val = tl.load(
        k + token64[:, None] * k_stride + kv_col[None, :], mask=live[:, None], other=0.0
    )
    v_val = tl.load(
        v + token64[:, None] * v_stride + kv_col[None, :], mask=live[:, None], other=0.0
    )
    tl.store(
        k_cache + loc[:, None] * KV_WIDTH + kv_col[None, :],
        _to_e4m3(k_val.to(tl.float32)),
        mask=write,
    )
    tl.store(
        v_cache + loc[:, None] * KV_WIDTH + kv_col[None, :],
        _to_e4m3(v_val.to(tl.float32)),
        mask=write,
    )


def _row_stride(x, width):
    """The row stride of a [T, width] row-major BF16 view, or None."""
    if x.dtype != torch.bfloat16 or x.stride(-1) != 1:
        return None
    if x.dim() == 3:
        if x.shape[1] * x.shape[2] != width or x.stride(1) != x.shape[2]:
            return None
    elif x.dim() != 2 or x.shape[1] != width:
        return None
    return x.stride(0)


def _is_pow2(n):
    return n > 0 and n & (n - 1) == 0


def store_kv_cast_q(q, k, v, k_cache, v_cache, cache_loc, head_dim):
    """FP8 q [T, Hq, D] with k and v stored at cache_loc; None if the layout differs."""
    num_tokens = q.shape[0]
    if num_tokens == 0 or k.shape[0] != num_tokens or v.shape[0] != num_tokens:
        return None
    if cache_loc.shape[0] < num_tokens:
        return None
    if k_cache.dtype != torch.float8_e4m3fn or v_cache.dtype != k_cache.dtype:
        return None
    if not (k_cache.is_contiguous() and v_cache.is_contiguous()):
        return None
    if k_cache.shape != v_cache.shape:
        return None
    kv_width = k_cache[0].numel()
    q_width = q.shape[-1] * (q.shape[-2] if q.dim() == 3 else 1)
    # tl.arange needs power-of-two row widths; wider rows would spill registers.
    if not (_is_pow2(q_width) and _is_pow2(kv_width)):
        return None
    if q_width > 16384 or kv_width > 4096 or q_width % head_dim:
        return None
    if (
        cache_loc.dtype not in (torch.int64, torch.int32)
        or not cache_loc.is_contiguous()
    ):
        return None
    q_stride = _row_stride(q, q_width)
    k_stride = _row_stride(k, kv_width)
    v_stride = _row_stride(v, kv_width)
    if q_stride is None or k_stride is None or v_stride is None:
        return None
    q_out = torch.empty(
        (num_tokens, q_width // head_dim, head_dim),
        dtype=torch.float8_e4m3fn,
        device=q.device,
    )
    # Eight tokens per program at the widths it was tuned for; fewer for wider rows.
    block = max(1, min(8, 8192 // q_width, 8192 // kv_width))
    _store_kv_cast_q_kernel[(triton.cdiv(num_tokens, block),)](
        q,
        k,
        v,
        k_cache.view(torch.uint8),
        v_cache.view(torch.uint8),
        cache_loc,
        q_out.view(torch.uint8),
        num_tokens,
        q_stride,
        k_stride,
        v_stride,
        Q_WIDTH=q_width,
        KV_WIDTH=kv_width,
        BLOCK=block,
        num_warps=4,
    )
    return q_out


@triton.jit(do_not_specialize=["page_stride"])
def _gather_kv_kernel(
    k_cache,
    v_cache,
    page_table,
    seq_lens,
    k_out,
    v_out,
    page_stride,
    capacity,
    ROW_WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    request = tl.program_id(1)
    token = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = token < tl.load(seq_lens + request)
    page = tl.load(
        page_table + request.to(tl.int64) * page_stride + token, mask=live, other=0
    ).to(tl.int64)
    word = tl.arange(0, ROW_WORDS)
    source = page[:, None] * ROW_WORDS + word[None, :]
    k_val = tl.load(k_cache + source, mask=live[:, None], other=0)
    v_val = tl.load(v_cache + source, mask=live[:, None], other=0)
    dest = (request.to(tl.int64) * capacity + token)[:, None] * ROW_WORDS + word[
        None, :
    ]
    keep = (token < capacity)[:, None]
    tl.store(k_out + dest, k_val, mask=keep)
    tl.store(v_out + dest, v_val, mask=keep)


def gather_kv(k_cache, v_cache, page_table, seq_lens):
    """Contiguous (k, v) [B, capacity, H, D] of each request's first seq_lens rows."""
    if k_cache.dim() != 4 or k_cache.shape[1] != 1 or v_cache.shape != k_cache.shape:
        return None
    if k_cache.dtype != torch.float8_e4m3fn or v_cache.dtype != k_cache.dtype:
        return None
    if not (k_cache.is_contiguous() and v_cache.is_contiguous()):
        return None
    if (
        page_table is None
        or page_table.dim() != 2
        or page_table.dtype != torch.int32
        or page_table.stride(1) != 1
    ):
        return None
    if seq_lens.dtype != torch.int32 or not seq_lens.is_contiguous():
        return None
    row_bytes = k_cache.shape[2] * k_cache.shape[3]
    if row_bytes % 4:
        return None
    requests = page_table.shape[0]
    capacity = triton.cdiv(page_table.shape[1], 128) * 128
    shape = (requests, capacity, k_cache.shape[2], k_cache.shape[3])
    k_out = torch.empty(shape, dtype=k_cache.dtype, device=k_cache.device)
    v_out = torch.empty(shape, dtype=k_cache.dtype, device=k_cache.device)
    block = 64
    _gather_kv_kernel[(triton.cdiv(capacity, block), requests)](
        k_cache.view(torch.int32),
        v_cache.view(torch.int32),
        page_table,
        seq_lens,
        k_out.view(torch.int32),
        v_out.view(torch.int32),
        page_table.stride(0),
        capacity,
        ROW_WORDS=row_bytes // 4,
        BLOCK=block,
        num_warps=4,
    )
    return k_out, v_out
