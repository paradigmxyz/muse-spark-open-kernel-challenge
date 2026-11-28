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
    relay_slots_ptr, relay_seq_lens_ptr, relay_bonus_ptr,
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
    RELAY: tl.constexpr,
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
    if RELAY:
        slot = tl.load(relay_slots_ptr + row)
        tl.store(relay_seq_lens_ptr + slot, new_seq_len.to(tl.int64))
        tl.store(relay_bonus_ptr + slot, bonus_id.to(tl.int64))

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
    relay=None,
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
    slots, relay_seq_lens, relay_bonus = relay or (prefix_lens,) * 3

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
        slots,
        relay_seq_lens,
        relay_bonus,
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
        RELAY=relay is not None,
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
def _second_choice(scores, index, offsets):
    first = tl.max(scores, axis=0)
    rest = tl.where(offsets == index, -float("inf"), scores)
    second = tl.argmax(rest, axis=0)
    gap2 = tl.exp(tl.max(rest, axis=0) - first)
    gap3 = tl.exp(tl.max(tl.where(offsets == second, -float("inf"), rest), axis=0) - first)
    return second, gap2, 1.0 + gap2 + gap3
@triton.jit
def _selector_second_branch_kernel(scores_ptr, candidate_ptr, q_ptr, branch_ptr, slots: tl.constexpr, top_k: tl.constexpr):
    row = tl.program_id(0)
    offsets = tl.arange(0, top_k)
    depth = tl.arange(0, slots + 1)
    seconds = tl.zeros([slots + 1], dtype=tl.int32)
    reach = tl.zeros([slots + 1], dtype=tl.float32)
    chain = tl.zeros([slots + 1], dtype=tl.float32)
    keep = 1.0
    previous = 0
    for slot in range(slots):
        base = (row * slots + slot) * top_k
        index = tl.argmax(tl.load(q_ptr + base + offsets), axis=0)
        scores = tl.load(scores_ptr + (base + previous) * top_k + offsets).to(tl.float32)
        second, gap2, denom = _second_choice(scores, index, offsets)
        seconds = tl.where(depth == slot, second, seconds)
        reach = tl.where(depth == slot, keep * gap2 / denom, reach)
        keep = keep / denom
        chain = tl.where(depth > slot, chain + keep, chain)
        previous = index
    best = tl.sum(tl.where(depth == slots, chain, 0.0), axis=0)
    fork = slots
    last = slots
    tokens = tl.zeros([slots + 1], dtype=tl.int64)
    for slot in range(slots - 1):
        longest = slots - max(slot + 1, (slot + slots - 1) // 2 + 1)
        index = tl.sum(tl.where(depth == slot, seconds, 0), axis=0)
        alive = tl.sum(tl.where(depth == slot, reach, 0.0), axis=0)
        branch = tl.where(depth <= slots - 1, alive, 0.0)
        branch_toks = tl.where(depth == 0, tl.load(candidate_ptr + (row * slots + slot) * top_k + index), 0)
        for step in range(1, longest):
            base = (row * slots + slot + step) * top_k
            scores = tl.load(scores_ptr + (base + index) * top_k + offsets).to(tl.float32)
            index = tl.argmax(scores, axis=0)
            alive = alive / _second_choice(scores, index, offsets)[2]
            branch = tl.where(depth <= slots - 1 - step, branch + alive, branch)
            branch_toks = tl.where(depth == step, tl.load(candidate_ptr + base + index), branch_toks)
        allowed = (depth > slot) & (depth >= slots - longest) & (depth < slots)
        value = tl.where(allowed, chain + branch, -float("inf"))
        top = tl.max(value, axis=0)
        better = top > best
        best = tl.where(better, top, best)
        fork = tl.where(better, slot, fork)
        last = tl.where(better, tl.argmax(value, axis=0), last)
        tokens = tl.where(better, branch_toks.to(tl.int64), tokens)
    out = branch_ptr + row * (slots + 1)
    tl.store(out + depth, tl.where(depth == 0, fork, tl.where(depth == 1, last, 0)).to(tl.int64))
    tl.store(out + 2 + depth, tokens, mask=depth < slots - 1)
def selector_second_branch(*, candidate_ids, scores, q_rows):
    batch, slots, top_k = candidate_ids.shape
    branch = torch.empty((batch, slots + 1), dtype=torch.int64, device=scores.device)
    _selector_second_branch_kernel[(batch,)](scores.contiguous(), candidate_ids.contiguous(), q_rows.contiguous(), branch, slots=slots, top_k=top_k, num_warps=1
        )
    return branch
@triton.jit
def _lattice_row_pick(row_ptr, rank, top_k: tl.constexpr):
    offsets = tl.arange(0, top_k)
    scores = tl.load(row_ptr + offsets).to(tl.float32)
    top = tl.max(scores, axis=0)
    lse = top + tl.log(tl.sum(tl.exp(scores - top), axis=0))
    ahead = (scores[None, :] > scores[:, None]) | ((scores[None, :] == scores[:, None]) & (offsets[None, :] < offsets[:, None]))
    hit = tl.sum(ahead.to(tl.int32), axis=1) == rank
    return tl.max(tl.where(hit, offsets, 0), axis=0), tl.max(tl.where(hit, scores, -float("inf")), axis=0) - lse
@triton.jit
def _selector_best_first_tree_kernel(scores_ptr, candidate_ptr, tree_ptr, slots: tl.constexpr, top_k: tl.constexpr, ROWS: tl.constexpr,
    FRONTIER: tl.constexpr, KEY_BITS: tl.constexpr):
    row = tl.program_id(0)
    lattice = scores_ptr + row * slots * top_k * top_k
    f = tl.arange(0, FRONTIER)
    r = tl.arange(0, ROWS)
    first, first_lp = _lattice_row_pick(lattice, 0, top_k)
    zero = tl.zeros([FRONTIER], dtype=tl.int32)
    one = tl.full((), 1, dtype=tl.int64)
    q_lp = tl.where(f == 0, first_lp, -float("inf"))
    q_slot, q_pred, q_rank, q_parent = zero, zero, zero, zero
    q_c = tl.where(f == 0, first, 0)
    q_key = tl.where(f == 0, one << (KEY_BITS * (slots - 1)), 0)
    t_parent = tl.full([ROWS], -1, dtype=tl.int32)
    t_tok = tl.zeros([ROWS], dtype=tl.int64)
    t_key = tl.zeros([ROWS], dtype=tl.int64)
    t_lp = tl.zeros([ROWS], dtype=tl.float32)
    for n in tl.static_range(1, ROWS):
        best = tl.max(q_lp, axis=0)
        key = tl.min(tl.where(q_lp == best, q_key, one << 62), axis=0)
        w = (q_lp == best) & (q_key == key)
        e = tl.minimum(tl.max(tl.where(w, q_slot, 0), axis=0), slots - 1)
        pred = tl.max(tl.where(w, q_pred, 0), axis=0)
        rank = tl.max(tl.where(w, q_rank, 0), axis=0)
        parent = tl.max(tl.where(w, q_parent, 0), axis=0)
        c = tl.max(tl.where(w, q_c, 0), axis=0)
        t_parent = tl.where(r == n, parent, t_parent)
        t_tok = tl.where(r == n, tl.load(candidate_ptr + (row * slots + e) * top_k + c).to(tl.int64), t_tok)
        t_key = tl.where(r == n, key, t_key)
        t_lp = tl.where(r == n, best, t_lp)
        q_lp = tl.where(w, -float("inf"), q_lp)
        shift = KEY_BITS * (slots - 1 - e)
        sibling, sibling_lp = _lattice_row_pick(lattice + (e * top_k + pred) * top_k, tl.minimum(rank + 1, top_k - 1), top_k)
        parent_lp = tl.sum(tl.where(r == parent, t_lp, 0.0), axis=0)
        s = f == 2 * n - 1
        q_lp = tl.where(s, tl.where(rank + 1 < top_k, parent_lp + sibling_lp, -float("inf")), q_lp)
        q_slot, q_pred, q_rank = tl.where(s, e, q_slot), tl.where(s, pred, q_pred), tl.where(s, rank + 1, q_rank)
        q_parent, q_c, q_key = tl.where(s, parent, q_parent), tl.where(s, sibling, q_c), tl.where(s, key + (one << shift), q_key)
        child, child_lp = _lattice_row_pick(lattice + (tl.minimum(e + 1, slots - 1) * top_k + c) * top_k, 0, top_k)
        s = f == 2 * n
        q_lp = tl.where(s, tl.where(e + 1 < slots, best + child_lp, -float("inf")), q_lp)
        q_slot, q_pred, q_rank = tl.where(s, e + 1, q_slot), tl.where(s, c, q_pred), tl.where(s, 0, q_rank)
        q_parent, q_c = tl.where(s, n, q_parent), tl.where(s, child, q_c)
        q_key = tl.where(s, key | (one << tl.maximum(shift - KEY_BITS, 0)), q_key)
    order = tl.sum((t_key[None, :] < t_key[:, None]).to(tl.int32), axis=1)
    at = order[None, :] == r[:, None]
    parent_row = tl.max(tl.where(at, t_parent[None, :], 0), axis=1)
    parent_place = tl.sum(tl.where(r[None, :] == parent_row[:, None], order[None, :], 0), axis=1)
    out = tree_ptr + row * 2 * ROWS
    tl.store(out + r, tl.max(tl.where(at, t_tok[None, :], 0), axis=1))
    tl.store(out + ROWS + r, tl.where(r == 0, -1, parent_place).to(tl.int64))


def selector_best_first_tree(*, candidate_ids, scores):
    batch, slots, top_k = candidate_ids.shape
    rows = slots + 1
    tree = torch.empty((batch, 2, rows), dtype=torch.int64, device=scores.device)
    _selector_best_first_tree_kernel[(batch,)](
        scores.contiguous(), candidate_ids.contiguous(), tree, slots=slots, top_k=top_k, ROWS=rows, FRONTIER=2 * rows,
        KEY_BITS=top_k.bit_length(), num_warps=1,
    )
    return tree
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
