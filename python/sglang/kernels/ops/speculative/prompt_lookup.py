import torch
import triton
import triton.language as tl


@triton.jit
def _prompt_lookup_scan_kernel(
    token_table_ptr, req_pool_indices_ptr, last_positions_ptr, best_keys_ptr, token_table_row_stride,
    MAX_NGRAM: tl.constexpr, CHUNK: tl.constexpr):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    last_position = tl.load(last_positions_ptr + row).to(tl.int64)
    chunk_start = chunk.to(tl.int64) * CHUNK
    if chunk_start >= last_position:
        return
    req_idx = tl.load(req_pool_indices_ptr + row).to(tl.int64)
    history_ptr = token_table_ptr + req_idx * token_table_row_stride

    ends = chunk_start + tl.arange(0, CHUNK)
    alive = ends < last_position
    match_lens = tl.zeros((CHUNK,), dtype=tl.int64)
    for back in tl.static_range(MAX_NGRAM):
        alive = alive & (ends >= back)
        suffix_token = tl.load(history_ptr + last_position - back, mask=last_position >= back, other=-2)
        tokens = tl.load(history_ptr + ends - back, mask=alive, other=-1)
        alive = alive & (tokens == suffix_token)
        match_lens += alive.to(tl.int64)

    keys = tl.where(match_lens > 0, (match_lens << 32) | ends, 0)
    tl.atomic_max(best_keys_ptr + row, tl.max(keys, axis=0))


@triton.jit
def _prompt_lookup_gather_kernel(
    token_table_ptr, req_pool_indices_ptr, last_positions_ptr, best_keys_ptr, proposals_ptr, match_lens_ptr,
    token_table_row_stride, proposals_row_stride, num_proposals, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    key = tl.load(best_keys_ptr + row)
    tl.store(best_keys_ptr + row, 0)
    match_len = (key >> 32).to(tl.int32)
    end = key - (match_len.to(tl.int64) << 32)
    last_position = tl.load(last_positions_ptr + row).to(tl.int64)
    req_idx = tl.load(req_pool_indices_ptr + row).to(tl.int64)
    history_ptr = token_table_ptr + req_idx * token_table_row_stride

    period = tl.maximum(last_position - end, 1)
    offsets = tl.arange(0, BLOCK)
    in_row = offsets < num_proposals
    sources = end + 1 + (offsets.to(tl.int64) % period)
    tokens = tl.load(history_ptr + sources, mask=in_row & (match_len > 0), other=0)
    tl.store(proposals_ptr + row * proposals_row_stride + offsets, tokens.to(tl.int64), mask=in_row)
    tl.store(match_lens_ptr + row, match_len)


def prompt_lookup_propose(
    *, token_table: torch.Tensor, req_pool_indices: torch.Tensor, last_positions: torch.Tensor, best_keys: torch.Tensor,
    proposals_out: torch.Tensor, match_lens_out: torch.Tensor, max_ngram: int, max_position: int, chunk: int = 1024,
) -> None:
    bs = int(req_pool_indices.shape[0])
    if bs == 0:
        return
    if token_table.dtype != torch.int32 or token_table.stride(1) != 1:
        raise ValueError("token_table")
    if int(token_table.shape[1]) >= 1 << 32:
        raise ValueError("token_table width")
    num_proposals = int(proposals_out.shape[1])
    _prompt_lookup_scan_kernel[(bs, triton.cdiv(max(int(max_position), 1), chunk))](
        token_table, req_pool_indices, last_positions, best_keys, token_table.stride(0), MAX_NGRAM=int(max_ngram),
        CHUNK=int(chunk), num_warps=4)
    _prompt_lookup_gather_kernel[(bs,)](
        token_table, req_pool_indices, last_positions, best_keys, proposals_out, match_lens_out, token_table.stride(0),
        proposals_out.stride(0), num_proposals, BLOCK=triton.next_power_of_2(num_proposals), num_warps=1)


@triton.jit
def _prompt_lookup_append_kernel(
    token_table_ptr, req_pool_indices_ptr, start_positions_ptr, tokens_ptr, num_tokens_ptr, token_table_row_stride,
    tokens_row_stride, token_table_width, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    req_idx = tl.load(req_pool_indices_ptr + row).to(tl.int64)
    start = tl.load(start_positions_ptr + row).to(tl.int64)
    count = tl.load(num_tokens_ptr + row)
    offsets = tl.arange(0, BLOCK)
    positions = start + offsets
    keep = (offsets < count) & (positions < token_table_width)
    tokens = tl.load(tokens_ptr + row * tokens_row_stride + offsets, mask=keep)
    tl.store(token_table_ptr + req_idx * token_table_row_stride + positions, tokens.to(tl.int32), mask=keep)


def prompt_lookup_append(
    *, token_table: torch.Tensor, req_pool_indices: torch.Tensor, start_positions: torch.Tensor, tokens: torch.Tensor,
    num_tokens: torch.Tensor) -> None:
    bs = int(req_pool_indices.shape[0])
    if bs == 0:
        return
    if tokens.ndim != 2 or tokens.stride(1) != 1:
        raise ValueError("tokens")
    _prompt_lookup_append_kernel[(bs,)](
        token_table, req_pool_indices, start_positions, tokens, num_tokens, token_table.stride(0), tokens.stride(0),
        int(token_table.shape[1]), BLOCK=triton.next_power_of_2(int(tokens.shape[1])), num_warps=1)


EXT_ROWS_MAX_BS = 128


@triton.jit(do_not_specialize=["bs", "nb", "ps", "ns", "cs"])
def _ext_rows_kernel(draft, mask, conf, use, props, nxt, match, ext, prefix, pool, r2t, cand, rows, toks, bs, nb, ps,
                     bar, mm, ctx, sc, ns, cs, rs, ml, B: tl.constexpr, BP: tl.constexpr, R: tl.constexpr):
    i, j = tl.arange(0, R), tl.arange(0, BP)
    v = i < bs
    u, pf = tl.load(use + i, mask=v, other=0) != 0, tl.load(prefix + i, mask=v, other=0)
    mt = tl.load(match + i, mask=v, other=0)
    el = v & (mt >= mm) & (pf + 2 * B <= ctx)
    ag, al, kp = tl.zeros((R,), tl.int64), v & u, tl.zeros((R,), tl.int64)
    for s in tl.static_range(B - 1):
        al &= tl.load(props + i * ps + s, mask=al) == tl.load(nxt + i * ns + s, mask=al)
        ag += al
        kp += tl.load(conf + i * cs + s, mask=v) >= bar
    key = (tl.where(u, tl.where(ag == B - 1, 2 * B, ag), B) * sc + mt) * (bs + 1) + bs - i
    key = tl.where(el, key, i - bs)
    rk = tl.sum(((key[None, :] > key[:, None]) & v[None, :]).to(tl.int32), 1)
    pk = v & (rk < nb)
    cl = pk & el
    cut = (ml > 0) & ((bs + nb) * B <= ml)
    at, v2 = i[:, None] * B + j[None, :], v[:, None] & (j[None, :] < B)
    un = (j[None, :] > tl.where(u | el, B - 1, tl.maximum(kp, 1))[:, None]) & cut
    dr = tl.where(un, -1, tl.load(draft + at, mask=v2))
    tk = tl.load(ext + at, mask=v2 & cl[:, None], other=-1)
    tl.store(cand + at + i[:, None] * B, dr, mask=v2)
    tl.store(cand + at + i[:, None] * B + B, tk, mask=v2)
    tl.store(mask + at, un, mask=v2 & cut)
    tl.store(mask + (bs + rk)[:, None] * B + j[None, :], ~cl[:, None] | (j[None, :] < 0), mask=pk[:, None] & v2 & cut)
    po, n = tl.load(pool + i, mask=v), bs + nb
    m = n + n % 2
    for h in tl.static_range(2):
        row, live, val = (i, v, dr) if h == 0 else (bs + rk, pk, tk)
        a, l2, pos = row[:, None] * B + j[None, :], live[:, None] & v2, pf[:, None] + h * B + j[None, :]
        tl.store(rows + row, i.to(tl.int64), mask=live)
        tl.store(rows + m + row, pf * 0 + h, mask=live)
        tl.store(rows + 2 * m + row, pf + h * B, mask=live)
        tl.store(rows + 3 * m + row, po, mask=live)
        tl.store(toks + a, pos, mask=l2)
        tl.store(toks + n * B + a, tl.load(r2t + po[:, None] * rs + pos, mask=l2).to(tl.int64), mask=l2)
        tl.store(toks + 2 * n * B + a, tl.maximum(val, 0), mask=l2)
