from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _gather_paged_kv_kernel(
    k_in,
    v_in,
    k_stride,
    v_stride,
    page_table,
    pt_stride,
    starts,
    cu_rows,
    lens,
    k_out,
    v_out,
    ROW: tl.constexpr,
    ROW_P2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(1)
    beg = tl.load(cu_rows + b)
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_buf = rows < tl.load(cu_rows + b + 1) - beg
    in_req = rows < tl.load(lens + b)
    pt = page_table + b.to(tl.int64) * pt_stride + tl.load(starts + b)
    slot = tl.load(pt + rows, mask=in_req, other=0).to(tl.int64)[:, None]
    col = tl.arange(0, ROW_P2)[None, :]
    m = in_req[:, None] & (col < ROW)
    dst = (beg + rows).to(tl.int64)[:, None] * ROW + col
    out_m = in_buf[:, None] & (col < ROW)
    k = tl.load(k_in + slot * k_stride + col, mask=m, other=0)
    v = tl.load(v_in + slot * v_stride + col, mask=m, other=0)
    tl.store(k_out + dst, k, mask=out_m)
    tl.store(v_out + dst, v, mask=out_m)


def gather_paged_kv(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    starts: torch.Tensor,
    cu_rows: torch.Tensor,
    lens: torch.Tensor,
    rows: int,
    max_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy request b's slots page_table[b, starts[b]:starts[b] + lens[b]] of page-size-1
    K / V caches [slots, 1, heads, dim] (contiguous heads, rows of 8-byte multiples) to rows
    cu_rows[b]: of contiguous [rows, heads, dim] buffers; the rest of each request's rows
    up to cu_rows[b + 1] is zero. Bytes are copied unchanged, as int64 words."""
    k_out = k_cache.new_empty((rows, *k_cache.shape[-2:]))
    v_out = v_cache.new_empty((rows, *v_cache.shape[-2:]))
    k_in, v_in = k_cache.view(torch.int64), v_cache.view(torch.int64)
    row = k_out[0].numel() * k_out.element_size() // 8
    grid = (triton.cdiv(max_rows, 64), starts.shape[0])
    _gather_paged_kv_kernel[grid](
        k_in,
        v_in,
        k_in.stride(0),
        v_in.stride(0),
        page_table,
        page_table.stride(0),
        starts,
        cu_rows,
        lens,
        k_out.view(torch.int64),
        v_out.view(torch.int64),
        ROW=row,
        ROW_P2=triton.next_power_of_2(row),
        BLOCK=64,
    )
    return k_out, v_out
