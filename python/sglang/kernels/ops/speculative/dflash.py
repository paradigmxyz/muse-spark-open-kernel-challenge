from typing import Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _dflash_accept_bonus_contig_kernel(
    candidates_ptr,
    target_top1_ptr,
    accept_lens_out_ptr,
    commit_lens_out_ptr,
    bonus_ids_out_ptr,
    out_tokens_ptr,
    prefix_lens_ptr,
    new_seq_lens_out_ptr,
    candidates_row_stride,
    target_row_stride,
    accept_stride,
    commit_stride,
    bonus_stride,
    out_tokens_row_stride,
    prefix_lens_stride,
    new_seq_lens_stride,
    block_size,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    row_mask = cols < block_size
    draft_mask = cols < (block_size - 1)

    candidate_row_ptr = candidates_ptr + row * candidates_row_stride
    target_row_ptr = target_top1_ptr + row * target_row_stride
    candidate_tail = tl.load(candidate_row_ptr + cols + 1, mask=draft_mask, other=0)

    accept_len = tl.full((), 0, tl.int32)
    prefix_live = tl.full((), 1, tl.int32)
    for col in range(BLOCK_SIZE - 1):
        in_range = col < (block_size - 1)
        candidate_id = tl.load(candidate_row_ptr + (col + 1), mask=in_range, other=0)
        target_id = tl.load(target_row_ptr + col, mask=in_range, other=0)
        match_i32 = (candidate_id == target_id).to(tl.int32)
        keep = in_range & (prefix_live != 0) & (match_i32 != 0)
        accept_len += keep.to(tl.int32)
        prefix_live = tl.where(in_range, prefix_live & match_i32, prefix_live)

    commit_len = accept_len + 1
    bonus_id = tl.load(target_row_ptr + accept_len.to(tl.int64))
    new_seq_len = tl.load(prefix_lens_ptr + row * prefix_lens_stride) + commit_len

    tl.store(accept_lens_out_ptr + row * accept_stride, accept_len)
    tl.store(commit_lens_out_ptr + row * commit_stride, commit_len)
    tl.store(bonus_ids_out_ptr + row * bonus_stride, bonus_id)
    tl.store(new_seq_lens_out_ptr + row * new_seq_lens_stride, new_seq_len)

    out_val = tl.where(draft_mask, candidate_tail, 0)
    out_val = tl.where(cols == accept_len, bonus_id, out_val)
    tl.store(
        out_tokens_ptr + row * out_tokens_row_stride + cols, out_val, mask=row_mask
    )


def _pick_num_warps(block_size: int) -> int:
    if block_size <= 16:
        return 1
    if block_size <= 32:
        return 2
    if block_size <= 64:
        return 4
    return 8


def _is_row_major_contiguous_2d(x: torch.Tensor) -> bool:
    return x.ndim == 2 and x.is_contiguous()


def _compute_dflash_accept_bonus_triton_unchecked(
    candidates: torch.Tensor,
    target_top1: torch.Tensor,
    accept_lens_out: torch.Tensor,
    commit_lens_out: torch.Tensor,
    bonus_ids_out: torch.Tensor,
    out_tokens_out: torch.Tensor,
    prefix_lens: torch.Tensor,
    new_seq_lens_out: torch.Tensor,
) -> None:
    batch_size, block_size = candidates.shape
    if batch_size == 0:
        return

    if not _is_row_major_contiguous_2d(candidates):
        raise ValueError("DFLASH Triton accept_bonus requires contiguous candidates.")
    if not _is_row_major_contiguous_2d(target_top1):
        raise ValueError("DFLASH Triton accept_bonus requires contiguous target_top1.")
    if not _is_row_major_contiguous_2d(out_tokens_out):
        raise ValueError(
            "DFLASH Triton accept_bonus requires contiguous out_tokens_out."
        )
    if not accept_lens_out.is_contiguous():
        raise ValueError(
            "DFLASH Triton accept_bonus requires contiguous accept_lens_out."
        )
    if not commit_lens_out.is_contiguous():
        raise ValueError(
            "DFLASH Triton accept_bonus requires contiguous commit_lens_out."
        )
    if not bonus_ids_out.is_contiguous():
        raise ValueError(
            "DFLASH Triton accept_bonus requires contiguous bonus_ids_out."
        )
    if prefix_lens.ndim != 1:
        raise ValueError("DFLASH Triton accept_bonus requires 1D prefix_lens.")
    if not new_seq_lens_out.is_contiguous():
        raise ValueError(
            "DFLASH Triton accept_bonus requires contiguous new_seq_lens_out."
        )

    block = triton.next_power_of_2(block_size)
    num_warps = _pick_num_warps(block)
    _dflash_accept_bonus_contig_kernel[(batch_size,)](
        candidates,
        target_top1,
        accept_lens_out,
        commit_lens_out,
        bonus_ids_out,
        out_tokens_out,
        prefix_lens,
        new_seq_lens_out,
        candidates.stride(0),
        target_top1.stride(0),
        accept_lens_out.stride(0),
        commit_lens_out.stride(0),
        bonus_ids_out.stride(0),
        out_tokens_out.stride(0),
        prefix_lens.stride(0),
        new_seq_lens_out.stride(0),
        block_size,
        BLOCK_SIZE=block,
        num_warps=num_warps,
    )


@triton.jit
def _prepare_dflash_draft_block_contig_kernel(
    bonus_tokens_ptr,
    prefix_lens_ptr,
    req_pool_indices_ptr,
    req_to_token_ptr,
    block_ids_out_ptr,
    positions_out_ptr,
    cache_loc_out_ptr,
    bonus_tokens_stride,
    prefix_lens_stride,
    req_pool_indices_stride,
    req_to_token_row_stride,
    block_ids_row_stride,
    positions_row_stride,
    cache_loc_row_stride,
    req_to_token_width,
    block_size,
    mask_token_id,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    row_mask = cols < block_size

    prefix_len = tl.load(prefix_lens_ptr + row * prefix_lens_stride)
    req_idx = tl.load(req_pool_indices_ptr + row * req_pool_indices_stride)
    bonus_token = tl.load(bonus_tokens_ptr + row * bonus_tokens_stride)

    logical_pos = prefix_len.to(tl.int64) + cols
    valid = row_mask & (logical_pos < req_to_token_width)
    req_row_ptr = req_to_token_ptr + req_idx * req_to_token_row_stride
    slot_ids = tl.load(req_row_ptr + logical_pos, mask=valid, other=0)

    block_ids = tl.full((BLOCK_SIZE,), mask_token_id, tl.int64)
    block_ids = tl.where(cols == 0, bonus_token.to(tl.int64), block_ids)
    tl.store(
        block_ids_out_ptr + row * block_ids_row_stride + cols, block_ids, mask=row_mask
    )
    tl.store(
        positions_out_ptr + row * positions_row_stride + cols,
        logical_pos,
        mask=row_mask,
    )
    tl.store(
        cache_loc_out_ptr + row * cache_loc_row_stride + cols,
        slot_ids.to(tl.int64),
        mask=row_mask,
    )


def _prepare_dflash_draft_block_unchecked(
    bonus_tokens: torch.Tensor,
    prefix_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    block_ids_out: torch.Tensor,
    positions_out: torch.Tensor,
    cache_loc_out: torch.Tensor,
    mask_token_id: int,
) -> None:
    batch_size = int(bonus_tokens.numel())
    if batch_size == 0:
        return

    if req_to_token.ndim != 2 or req_to_token.stride(1) != 1:
        raise ValueError("DFLASH Triton prepare_block requires row-major req_to_token.")
    if not _is_row_major_contiguous_2d(block_ids_out):
        raise ValueError(
            "DFLASH Triton prepare_block requires contiguous block_ids_out."
        )
    if not _is_row_major_contiguous_2d(positions_out):
        raise ValueError(
            "DFLASH Triton prepare_block requires contiguous positions_out."
        )
    if not _is_row_major_contiguous_2d(cache_loc_out):
        raise ValueError(
            "DFLASH Triton prepare_block requires contiguous cache_loc_out."
        )

    block_size = int(block_ids_out.shape[1])
    block = triton.next_power_of_2(block_size)
    num_warps = _pick_num_warps(block)
    _prepare_dflash_draft_block_contig_kernel[(batch_size,)](
        bonus_tokens,
        prefix_lens,
        req_pool_indices,
        req_to_token,
        block_ids_out,
        positions_out,
        cache_loc_out,
        bonus_tokens.stride(0),
        prefix_lens.stride(0),
        req_pool_indices.stride(0),
        req_to_token.stride(0),
        block_ids_out.stride(0),
        positions_out.stride(0),
        cache_loc_out.stride(0),
        int(req_to_token.shape[1]),
        block_size,
        int(mask_token_id),
        BLOCK_SIZE=block,
        num_warps=num_warps,
    )


@triton.jit
def _selector_walk_kernel(
    scores_ptr,
    candidate_ptr,
    uniforms_ptr,
    temperatures_ptr,
    greedy_ptr,
    tokens_ptr,
    q_ptr,
    slots: tl.constexpr,
    top_k: tl.constexpr,
):
    """One program per request: a slot's K scores stay in registers and the walk is a
    loop, so the slot-to-slot dependency costs nothing instead of one kernel each."""
    row = tl.program_id(0)
    offsets = tl.arange(0, top_k)
    temperature = tl.load(temperatures_ptr + row)
    greedy = tl.load(greedy_ptr + row) != 0
    previous = 0
    for slot in range(slots):
        base = (row * slots + slot) * top_k
        scores = tl.load(scores_ptr + (base + previous) * top_k + offsets).to(
            tl.float32
        )
        if greedy:
            # Same pick as torch.argmax: the first NaN if any, else the first max.
            is_nan = scores != scores
            best = tl.max(tl.where(is_nan, -float("inf"), scores), axis=0)
            has_nan = tl.max(is_nan.to(tl.int32), axis=0) > 0
            hit = tl.where(has_nan, is_nan, scores == best)
            index = tl.min(tl.where(hit, offsets, top_k), axis=0)
            probabilities = tl.where(offsets == index, 1.0, 0.0)
        else:
            scaled = scores / temperature
            exponentials = tl.exp(scaled - tl.max(scaled, axis=0))
            probabilities = exponentials / tl.sum(exponentials, axis=0)
            uniform = tl.load(uniforms_ptr + row * slots + slot)
            index = tl.sum(
                tl.where(uniform >= tl.cumsum(probabilities, axis=0), 1, 0), axis=0
            )
            index = tl.minimum(index, top_k - 1)
        tl.store(q_ptr + base + offsets, probabilities)
        tl.store(tokens_ptr + row * slots + slot, tl.load(candidate_ptr + base + index))
        previous = index


def selector_walk_triton(
    *,
    candidate_ids,
    scores,
    uniforms,
    temperatures,
    greedy_mask,
):
    batch, slots, top_k = candidate_ids.shape
    tokens = torch.empty((batch, slots), dtype=torch.int64, device=scores.device)
    q_rows = torch.empty(
        (batch, slots, top_k), dtype=torch.float32, device=scores.device
    )
    _selector_walk_kernel[(batch,)](
        scores.contiguous(),
        candidate_ids.contiguous(),
        uniforms.contiguous(),
        temperatures.contiguous(),
        greedy_mask.contiguous(),
        tokens,
        q_rows,
        slots=slots,
        top_k=top_k,
        num_warps=1,
    )
    return tokens, q_rows


@triton.jit
def _fused_correct_drafts_and_bonus_kernel(
    candidates_ptr,
    target_predict_ptr,
    num_correct_drafts_ptr,
    bonus_tokens_ptr,
    block_size,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    in_row = offs < block_size - 1
    drafts = tl.load(candidates_ptr + b * block_size + 1 + offs, mask=in_row, other=-1)
    targets = tl.load(target_predict_ptr + b * block_size + offs, mask=in_row, other=-2)
    eq = (drafts == targets) & in_row
    # Leading-match count = index of the first mismatch lane; lanes past the
    # row and all-match rows both resolve to block_size - 1 via the min.
    num_correct = tl.min(tl.where(eq, BLOCK, offs), 0)
    bonus_token = tl.load(target_predict_ptr + b * block_size + num_correct)
    tl.store(num_correct_drafts_ptr + b, num_correct.to(tl.int32))
    tl.store(bonus_tokens_ptr + b, bonus_token.to(tl.int64))


def compute_dflash_correct_drafts_and_bonus(
    *,
    candidates: torch.Tensor,
    target_predict: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute DFlash accept lengths and bonus tokens (greedy verify rule).

    Args:
        candidates: Token ids proposed by the DFlash draft, including the current token.
            Shape: [bs, block_size]. candidates[:, 0] is the current token.
        target_predict: Token ids predicted by the target model for each position in the block.
            Shape: [bs, block_size]. target_predict[:, t] corresponds to argmax at position t.

    Returns:
        correct_len: int32 tensor [bs], number of accepted *draft* tokens (excluding current token and bonus token).
        bonus: int64 tensor [bs], the target-predicted token at index correct_len (the "bonus" token to append).

    Notes:
        Matches the reference implementation rule:
          accept while candidates[:, 1:] == target_predict[:, :-1] consecutively.
    """
    if candidates.ndim != 2:
        raise ValueError(f"candidates must be 2D, got shape={tuple(candidates.shape)}")
    if target_predict.shape != candidates.shape:
        raise ValueError(
            "target_predict must have the same shape as candidates. "
            f"candidates.shape={tuple(candidates.shape)}, target_predict.shape={tuple(target_predict.shape)}"
        )

    bs, block_size = candidates.shape
    if bs <= 0:
        raise ValueError(f"batch size must be positive, got {bs}.")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}.")

    if candidates.is_cuda:
        num_correct_drafts = torch.empty(
            bs, dtype=torch.int32, device=candidates.device
        )
        bonus_tokens = torch.empty(bs, dtype=torch.int64, device=candidates.device)
        _fused_correct_drafts_and_bonus_kernel[(bs,)](
            candidates.contiguous(),
            target_predict.contiguous(),
            num_correct_drafts,
            bonus_tokens,
            block_size,
            BLOCK=triton.next_power_of_2(max(block_size - 1, 1)),
        )
        return num_correct_drafts, bonus_tokens

    matches = candidates[:, 1:] == target_predict[:, :-1]
    correct_len = matches.to(torch.int32).cumprod(dim=1).sum(dim=1)
    bonus = target_predict[torch.arange(bs, device=target_predict.device), correct_len]
    return correct_len.to(torch.int32), bonus.to(torch.int64)


@triton.jit
def _pack_top_k_kernel(vals_ptr, ids_ptr, packed_ptr, id_offset, vals_row_stride, ids_row_stride, TOP_K: tl.constexpr, BLOCK_K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < TOP_K
    vals = tl.load(vals_ptr + row * vals_row_stride + offs, mask=mask).to(tl.float32)
    ids = tl.load(ids_ptr + row * ids_row_stride + offs, mask=mask).to(tl.int64)
    out = packed_ptr + (row * TOP_K + offs) * 2
    tl.store(out, vals, mask=mask)
    tl.store(out + 1, (ids + id_offset).to(tl.float32), mask=mask)


def pack_top_k_candidates(*, vals, ids, id_offset):
    rows, k = vals.shape
    out = vals.new_empty((rows, 2 * k), dtype=torch.float32)
    _pack_top_k_kernel[(rows,)](vals, ids, out, id_offset, vals.stride(0), ids.stride(0), TOP_K=k, BLOCK_K=triton.next_power_of_2(k))
    return out


@triton.jit(do_not_specialize=["num_rows"])
def _merge_top_k_kernel(gathered_ptr, vals_ptr, ids_ptr, num_rows, K: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    n = tl.arange(0, BLOCK)
    x = tl.load(gathered_ptr + (((n // K) * num_rows + row) * K + n % K) * 2, mask=n < N, other=-1.0)
    x = x.to(tl.int32, bitcast=True)
    s = tl.where(n < N, tl.where(x < 0, x ^ 0x7FFFFFFF, x), -(2**31)).to(tl.int64)
    key = tl.sort((s << 32) | (BLOCK - 1 - n), descending=True)
    s = (key >> 32).to(tl.int32)
    m = BLOCK - 1 - (key & 0xFFFFFFFF)
    ids = tl.load(gathered_ptr + (((m // K) * num_rows + row) * K + m % K) * 2 + 1, mask=n < K)
    tl.store(vals_ptr + row * K + n, tl.where(s < 0, s ^ 0x7FFFFFFF, s).to(tl.float32, bitcast=True), mask=n < K)
    tl.store(ids_ptr + row * K + n, ids.to(tl.int64), mask=n < K)


def merge_top_k(gathered, num_rows, k):
    vals = gathered.new_empty((num_rows, k), dtype=torch.float32)
    ids = gathered.new_empty((num_rows, k), dtype=torch.int64)
    if num_rows:
        n = gathered.numel() // (2 * num_rows)
        _merge_top_k_kernel[(num_rows,)](gathered, vals, ids, num_rows, K=k, N=n, BLOCK=triton.next_power_of_2(n))
    return ids, vals


@triton.jit
def _tree_build_kernel(scores_ptr, cand_ptr, tok_ptr, anc_ptr, S: tl.constexpr, K: tl.constexpr, KC: tl.constexpr, F: tl.constexpr, NB: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    ok, of, on = tl.arange(0, K), tl.arange(0, F), tl.arange(0, NB)
    fp = tl.full([F], -1.0, tl.float32)
    fc = tl.zeros([F], tl.int32)
    fn = tl.zeros([F], tl.int32)
    anc = (on == 0).to(tl.int32)
    tok = tl.zeros([NB], tl.int64)
    pp, c = 1.0, tl.full((), -K, tl.int32)
    for n in tl.static_range(S):
        has = c + K < S * K
        x = tl.load(scores_ptr + (row * S * K + c + K) * K + ok, mask=has, other=0.0)
        x = tl.exp(x - tl.max(x, 0))
        x = x / tl.sum(x, 0)
        for t in tl.static_range(KC):
            i = tl.argmax(x, 0)
            at = (of == KC * n + t) & has
            fp = tl.where(at, pp * tl.max(x, 0), fp)
            fc = tl.where(at, c - c % K + K + i, fc)
            fn = tl.where(at, n, fn)
            x = tl.where(ok == i, -1.0, x)
        pp = tl.max(fp, 0)
        j = tl.argmax(fp, 0)
        c = tl.sum(tl.where(of == j, fc, 0), 0)
        p = tl.sum(tl.where(of == j, fn, 0), 0)
        fp = tl.where(of == j, -1.0, fp)
        tok = tl.where(on == n + 1, tl.load(cand_ptr + row * S * K + c), tok)
        anc = tl.where(on == n + 1, tl.sum(tl.where(on == p, anc, 0), 0) | 2 << n, anc)
    tl.store(tok_ptr + row * S + on - 1, tok, mask=(on > 0) & (on <= S))
    tl.store(anc_ptr + row * (S + 1) + on, anc, mask=on <= S)


def dflash_tree_build(scores, candidate_ids, tokens_out, anc_out):
    bs, s, k = candidate_ids.shape
    _tree_build_kernel[(bs,)](scores.contiguous(), candidate_ids.contiguous(), tokens_out, anc_out, S=s, K=k, KC=4, F=triton.next_power_of_2(4 * s),
                              NB=triton.next_power_of_2(s + 1), num_warps=1)


@triton.jit
def _tree_finalize_kernel(block_ptr, tok_ptr, anc_ptr, prefix_ptr, pos_ptr, table_ptr, B: tl.constexpr, NB: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    on = tl.arange(0, NB)
    nodes = (on > 0) & (on < B)
    same = tl.load(tok_ptr + row * (B - 1) + on - 1, mask=nodes, other=0) == tl.load(block_ptr + row * B + on, mask=nodes, other=0)
    anc = tl.where(tl.min(same.to(tl.int32), 0) > 0, tl.load(anc_ptr + row * B + on, mask=on < B, other=0), (2 << on) - 1)
    tl.store(table_ptr + row * B + on, anc, mask=on < B)
    tl.store(pos_ptr + row * B + on, tl.load(prefix_ptr + row) - 1 + tl.extra.cuda.libdevice.popc(anc), mask=on < B)


def dflash_tree_finalize(block, tokens, anc, prefix_lens, positions_out, table_out):
    bs, b = block.shape
    _tree_finalize_kernel[(bs,)](block, tokens, anc, prefix_lens, positions_out, table_out, B=b, NB=triton.next_power_of_2(b), num_warps=1)


@triton.jit
def _tree_accept_kernel(block_ptr, tgt_ptr, prefix_ptr, rows_ptr, rtt_ptr, table_ptr, acc_ptr, commit_ptr, bonus_ptr, out_ptr, seq_ptr, src_ptr, rtt_stride,
                        B: tl.constexpr, NB: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    on = tl.arange(0, NB)
    nm = on < B
    blk = tl.load(block_ptr + row * B + on, mask=nm, other=0)
    tgt = tl.load(tgt_ptr + row * B + on, mask=nm, other=0)
    anc = tl.load(table_ptr + row * B + on, mask=nm, other=0)
    dest = tl.where(on == 0, 0, -1)
    out = tl.zeros([NB], tl.int64)
    cur, d = tl.full((), 0, tl.int32), tl.full((), 0, tl.int32)
    for i in tl.static_range(1, B):
        t = tl.sum(tl.where(on == cur, tgt, 0), 0)
        nxt = tl.min(tl.where(nm & (on > cur) & (blk == t) & (anc == (tl.sum(tl.where(on == cur, anc, 0), 0) | 1 << on)), on, NB), 0)
        go = nxt < NB
        out = tl.where(go & (on == i - 1), t, out)
        dest = tl.where(go & (on == nxt), i, dest)
        d = tl.where(go, i, d)
        cur = tl.where(go, nxt, cur)
    bonus = tl.sum(tl.where(on == cur, tgt, 0), 0)
    pre = tl.load(prefix_ptr + row)
    tl.store(acc_ptr + row, d)
    tl.store(commit_ptr + row, d + 1)
    tl.store(bonus_ptr + row, bonus)
    tl.store(out_ptr + row * B + on, tl.where(on == d, bonus, out), mask=nm)
    tl.store(seq_ptr + row, pre + d + 1)
    dest = tl.where(dest < 0, d + tl.cumsum((dest < 0).to(tl.int32), 0), dest)
    tl.store(src_ptr + row * B + dest, row * B + on, mask=nm)
    base = rtt_ptr + tl.load(rows_ptr + row).to(tl.int64) * rtt_stride + pre
    mv = nm & (dest != on)
    slots = tl.load(base + on, mask=mv)
    tl.debug_barrier()
    tl.store(base + dest, slots, mask=mv)
    tl.store(table_ptr + row * B + on, (2 << on) - 1, mask=nm)


def dflash_tree_accept(block, target, prefix_lens, req_pool_indices, req_to_token, table, outs, src):
    bs, b = block.shape
    _tree_accept_kernel[(bs,)](block, target, prefix_lens, req_pool_indices, req_to_token, table, *outs, src, req_to_token.stride(0), B=b,
                               NB=triton.next_power_of_2(b), num_warps=1)
    return outs
