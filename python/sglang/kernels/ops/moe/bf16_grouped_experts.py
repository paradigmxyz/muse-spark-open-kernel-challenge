"""BF16 routed experts of large batches as two DeepGEMM m-grouped GEMMs (SM90) over this rank's live routes only,
laid out expert by expert in DeepGEMM's psum layout; a route's result does not depend on its row.
"""

import torch
import triton
import triton.language as tl

# DeepGEMM's SM90 m-grouped block M: every expert's rows start at a multiple of it.
ROW_ALIGN = tl.constexpr(128)
_EXPECTED_ROWS = 640
_ROUTES_PER_PROGRAM = 16
_ROUTE_BLOCK = 512


def gemm_rows(group_end: torch.Tensor, rows: int) -> int:
    """Use fixed bounded rows during graph capture, live rows otherwise. Rows past
    the last expert group are never read."""
    if torch.cuda.is_current_stream_capturing():
        return rows
    used = int(group_end[-1].item())
    return min(rows, triton.cdiv(max(used, 1), ROW_ALIGN.value) * ROW_ALIGN.value)


@triton.jit
def _block_counts_kernel(
    ids_ptr, counts_ptr, n_routes, E: tl.constexpr, BLOCK: tl.constexpr
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ids = tl.load(ids_ptr + offs, mask=offs < n_routes, other=-1)
    hits = ids[:, None] == tl.arange(0, E)[None, :]
    tl.store(
        counts_ptr + tl.program_id(0) * E + tl.arange(0, E),
        tl.sum(hits.to(tl.int32), axis=0),
    )


@triton.jit
def _block_offsets_kernel(
    counts_ptr,
    offsets_ptr,
    group_end_ptr,
    n_blocks,
    E: tl.constexpr,
    CHUNK: tl.constexpr,
):
    experts = tl.arange(0, E)
    total = tl.zeros([E], dtype=tl.int32)
    for b0 in range(0, n_blocks, CHUNK):
        blocks = b0 + tl.arange(0, CHUNK)
        c = tl.load(
            counts_ptr + blocks[:, None] * E + experts[None, :],
            mask=blocks[:, None] < n_blocks,
            other=0,
        )
        total += tl.sum(c, axis=0)
    padded = (total + ROW_ALIGN - 1) // ROW_ALIGN * ROW_ALIGN
    row = tl.cumsum(padded, axis=0) - padded
    pos = tl.cumsum(total, axis=0) - total
    tl.store(group_end_ptr + experts, row + total)
    for b0 in range(0, n_blocks, CHUNK):
        blocks = b0 + tl.arange(0, CHUNK)
        mask = blocks[:, None] < n_blocks
        c = tl.load(
            counts_ptr + blocks[:, None] * E + experts[None, :], mask=mask, other=0
        )
        before = tl.cumsum(c, axis=0) - c
        dst = offsets_ptr + (blocks[:, None] * E + experts[None, :]) * 2
        tl.store(dst, row[None, :] + before, mask=mask)
        tl.store(dst + 1, pos[None, :] + before, mask=mask)
        row += tl.sum(c, axis=0)
        pos += tl.sum(c, axis=0)


@triton.jit
def _route_rows_kernel(
    ids_ptr,
    offsets_ptr,
    route_ptr,
    row_ptr,
    n_routes,
    E: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ids = tl.load(ids_ptr + offs, mask=offs < n_routes, other=-1)
    hits = (ids[:, None] == tl.arange(0, E)[None, :]).to(tl.int32)
    rank = tl.sum(
        (tl.cumsum(hits, axis=0) - hits) * hits, axis=1
    )
    live = ids >= 0
    base = offsets_ptr + (tl.program_id(0) * E + tl.where(live, ids, 0)) * 2
    pos = tl.load(base + 1, mask=live, other=0) + rank
    tl.store(row_ptr + pos, tl.load(base, mask=live, other=0) + rank, mask=live)
    tl.store(route_ptr + pos, offs, mask=live)


def route_rows(local_ids: torch.Tensor, num_experts: int):
    """Live (route, row, group_end), sorted by expert then route; row=-1 past live routes."""
    ids = local_ids.view(-1)
    n = ids.numel()
    n_blocks = triton.cdiv(n, _ROUTE_BLOCK)
    counts = ids.new_empty((n_blocks, num_experts))
    offsets = ids.new_empty((n_blocks, num_experts, 2))
    group_end = ids.new_empty((num_experts,))
    route = ids.new_empty((n,))
    row = ids.new_full((n,), -1)
    _block_counts_kernel[(n_blocks,)](ids, counts, n, E=num_experts, BLOCK=_ROUTE_BLOCK)
    _block_offsets_kernel[(1,)](
        counts, offsets, group_end, n_blocks, E=num_experts, CHUNK=64
    )
    _route_rows_kernel[(n_blocks,)](
        ids, offsets, route, row, n, E=num_experts, BLOCK=_ROUTE_BLOCK
    )
    return route, row, group_end


@triton.jit
def _copy_rows_kernel(
    src_ptr,
    dst_ptr,
    route_ptr,
    row_ptr,
    n_routes,
    src_div,
    gate_up_ptr,
    H: tl.constexpr,
    MODE: tl.constexpr,
    ROUTES: tl.constexpr,
):
    offs = tl.arange(0, H)
    for i in range(ROUTES):
        p = tl.program_id(0) * ROUTES + i
        row = tl.load(row_ptr + p, mask=p < n_routes, other=-1).to(tl.int64)
        if row >= 0:
            if MODE == 0:
                route = tl.load(route_ptr + p).to(tl.int64)
                tl.store(
                    dst_ptr + row * H + offs,
                    tl.load(src_ptr + route // src_div * H + offs),
                )
            elif MODE == 1:
                route = tl.load(route_ptr + p).to(tl.int64)
                tl.store(dst_ptr + route * H + offs, tl.load(src_ptr + row * H + offs))
            else:
                gate = tl.load(gate_up_ptr + row * 2 * H + offs).to(tl.float32)
                up = tl.load(gate_up_ptr + row * 2 * H + H + offs).to(tl.float32)
                act = gate / (1.0 + tl.exp(-gate)) * up
                tl.store(dst_ptr + row * H + offs, act.to(dst_ptr.dtype.element_ty))


def _copy_rows(src, dst, route, row, mode: int, src_div: int = 1, gate_up=None):
    n = route.numel()
    _copy_rows_kernel[(triton.cdiv(n, _ROUTES_PER_PROGRAM),)](
        src,
        dst,
        route,
        row,
        n,
        src_div,
        gate_up if gate_up is not None else src,
        H=dst.shape[-1],
        MODE=mode,
        ROUTES=_ROUTES_PER_PROGRAM,
        num_warps=4,
    )


def grouped_experts(hidden_states, local_ids, w13, w2):
    """Per-route expert outputs [tokens, top_k, hidden] (dead routes unwritten); ``w13`` = [gate; up], K-major."""
    import deep_gemm

    tokens, top_k = local_ids.shape
    num_experts, two_inter, hidden = w13.shape
    assert two_inter == 2 * hidden == 2 * w2.shape[2], (
        "the buffer reuse below needs I == H"
    )
    route, row, group_end = route_rows(local_ids, num_experts)
    rows = tokens * top_k + num_experts * ROW_ALIGN.value
    # Two buffers: x rows -> act -> per-route output, and gate_up -> down output.
    # x_rows keeps the bound: it also holds the [tokens, top_k] per-route output.
    x_rows = hidden_states.new_empty((rows, hidden))
    rows = gemm_rows(group_end, rows)
    gate_up = hidden_states.new_empty((rows, two_inter))
    down = gate_up.view(-1)[: rows * hidden].view(rows, hidden)
    # Rows past an expert's last route are never read, so DeepGEMM need not zero them.
    gemm = dict(
        use_psum_layout=True,
        ensure_zero_padding=False,
        expected_m_for_psum_layout=_EXPECTED_ROWS,
    )
    _copy_rows(hidden_states, x_rows, route, row, mode=0, src_div=top_k)
    deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
        x_rows[:rows], w13, gate_up, group_end, **gemm
    )
    _copy_rows(x_rows, x_rows, route, row, mode=2, gate_up=gate_up)
    deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
        x_rows[:rows], w2, down, group_end, **gemm
    )
    out = x_rows.view(-1)[: tokens * top_k * hidden].view(tokens, top_k, hidden)
    _copy_rows(down, out, route, row, mode=1)
    return out
