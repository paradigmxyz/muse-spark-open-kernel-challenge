from typing import Tuple

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize_on_alignment=["target_top1_ptr"])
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


@triton.jit(do_not_specialize_on_alignment=["bonus_tokens_ptr", "req_pool_indices_ptr"])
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
def _ngram_child_score(score, prob, cands, token, m, ks):
    hit = tl.max(tl.where(cands == token, ks, -1), 0)
    q = tl.sum(tl.where(ks == hit, prob, 0.0), 0)
    return hit, score * (1.0 - (1.0 - q) / m)


@triton.jit
def _dflash_tree_build_kernel(
    tokens_ptr,  # [bs, N] anchor + greedy block -> node tokens
    cand_ptr,  # [bs, N - 1, K] candidate ids per slot
    scores_ptr,  # [bs, N - 1, K, K] per previous candidate (slot 0: row 0)
    ngram_ptr,  # [bs, N - 1] n-gram continuation of the anchor (USE_NGRAM)
    match_lens_ptr,  # [bs] its match length; 0: no continuation
    positions_ptr,  # [bs, N] -> prefix + node depth
    mask_ptr,  # [bs * N] uint8: bit j of node i set iff j is i or its ancestor
    N: tl.constexpr,
    K: tl.constexpr,
    USE_NGRAM: tl.constexpr,
):
    """Select N-1 best-first nodes under the anchor: lattice path probabilities or
    products of 1-(1-q)/m for n-grams; shared nodes take the larger score. Off-lattice
    nodes continue only the n-gram. Scores never exceed parents, preserving ancestor closure."""
    row = tl.program_id(0).to(tl.int64)
    nodes = tl.arange(0, N)
    ks = tl.arange(0, K)
    flat = nodes[:, None] * K + ks[None, :]
    block = tl.load(tokens_ptr + row * N + nodes)
    x = tl.load(scores_ptr + row * (N - 1) * K * K + ks)
    x = tl.exp(x - tl.max(x, 0))
    prob = x / tl.sum(x, 0)
    front = tl.where(nodes[:, None] == 0, prob[None, :], -1.0)
    tok, depth, lineage = block, nodes * 0, (nodes == 0).to(tl.int32)
    if USE_NGRAM:
        m = tl.load(match_lens_ptr + row).to(tl.float32)
        ngram = tl.load(ngram_ptr + row * (N - 1) + nodes, mask=nodes < N - 1, other=0)
    else:
        m = tl.zeros((), tl.float32)
        ngram = nodes * 0
    ng_parent = tl.where(m > 0, 0, -1)
    ng_tok = tl.sum(tl.where(nodes == 0, ngram, 0), 0)
    cands = tl.load(cand_ptr + row * (N - 1) * K + ks)
    ng_hit, ng_score = _ngram_child_score(
        1.0, prob, cands, ng_tok, tl.maximum(m, 1.0), ks
    )
    for i in tl.static_range(1, N):
        merged = (ng_parent >= 0) & (ng_hit >= 0)
        ng_flat = tl.where(merged, ng_parent * K + ng_hit, -1)
        score = tl.where(flat == ng_flat, tl.maximum(front, ng_score), front)
        p = tl.max(tl.max(score, 1), 0)
        best = tl.min(tl.min(tl.where(score == p, flat, N * K), 1), 0)
        # A lattice node, unless the off-lattice n-gram node scores higher.
        on_lattice = (ng_parent < 0) | (ng_hit >= 0) | (ng_score <= p)
        on_ngram = (best == ng_flat) | (on_lattice == 0)
        r = tl.where(on_lattice, best // K, ng_parent)
        c = best % K
        d = tl.sum(tl.where(nodes == r, depth, 0), 0) + 1
        a = tl.sum(tl.where(nodes == r, lineage, 0), 0) | (1 << i)
        t = tl.load(cand_ptr + (row * (N - 1) + d - 1) * K + c)
        live = d < N - 1
        lattice = live & on_lattice
        x = tl.load(scores_ptr + ((row * (N - 1) + d) * K + c) * K + ks, lattice, 0)
        x = tl.exp(x - tl.max(x, 0))
        prob = x / tl.sum(x, 0)
        path = tl.max(tl.max(tl.where(flat == best, front, -1.0), 1), 0)
        front = tl.where((flat == best) & on_lattice, -1.0, front)
        front = tl.where((nodes[:, None] == i) & lattice, path * prob, front)
        tok = tl.where(nodes == i, tl.where(on_lattice, t, ng_tok), tok)
        depth = tl.where(nodes == i, d, depth)
        lineage = tl.where(nodes == i, a, lineage)
        if on_ngram:
            ng_tok = tl.sum(tl.where(nodes == d, ngram, 0), 0)
            cands = tl.load(cand_ptr + (row * (N - 1) + d) * K + ks, lattice, -1)
            ng_hit, ng_score = _ngram_child_score(ng_score, prob, cands, ng_tok, m, ks)
            ng_parent = tl.where(live, i, -1)
    pos = tl.load(positions_ptr + row * N)
    tl.store(tokens_ptr + row * N + nodes, tok)
    tl.store(positions_ptr + row * N + nodes, pos + depth)
    tl.store(mask_ptr + row * N + nodes, lineage.to(tl.uint8))


@triton.jit
def _dflash_tree_accept_kernel(
    tokens_ptr,
    target_top1_ptr,
    mask_ptr,
    loc_ptr,
    req_pool_indices_ptr,
    req_to_token_ptr,
    req_to_token_stride,
    prefix_lens_ptr,
    accept_lens_ptr,
    commit_lens_ptr,
    bonus_ids_ptr,
    out_tokens_ptr,
    new_seq_lens_ptr,
    order_ptr,
    N: tl.constexpr,
):
    """A node is correct iff its token is the target's argmax after its parent and
    the parent is correct. Commits the deepest correct node's path plus the bonus and
    moves the path's KV slots to its positions in req_to_token."""
    row = tl.program_id(0).to(tl.int64)
    nodes = tl.arange(0, N)
    tok = tl.load(tokens_ptr + row * N + nodes)
    lineage = tl.load(mask_ptr + row * N + nodes).to(tl.int32)
    bits = (lineage[:, None] >> nodes[None, :]) & 1
    parent = tl.max(
        tl.where((bits != 0) & (nodes[None, :] < nodes[:, None]), nodes, 0), 1
    )
    ok = (tok == tl.load(target_top1_ptr + row * N + parent)) | (nodes == 0)
    correct = (lineage & ~tl.sum(ok.to(tl.int32) << nodes, 0)) == 0
    depth = tl.sum(bits, 1) - 1
    accept = tl.max(tl.where(correct, depth, 0), 0)
    deepest = tl.sum(tl.where(correct & (depth == accept), nodes, 0), 0)
    path = tl.sum(tl.where(nodes == deepest, lineage, 0), 0)
    before = tl.sum(tl.where(nodes[None, :] < nodes[:, None], path >> nodes & 1, 0), 1)
    rank = tl.where((path >> nodes) & 1 != 0, before, accept + 1 + nodes - before)
    bonus = tl.load(target_top1_ptr + row * N + deepest)
    out = tl.sum(tl.where(rank[None, :] == nodes[:, None] + 1, tok[None, :], 0), 1)
    tl.store(out_tokens_ptr + row * N + nodes, tl.where(nodes == accept, bonus, out))
    tl.store(order_ptr + row * N + rank, row * N + nodes)
    prefix = tl.load(prefix_lens_ptr + row)
    req = tl.load(req_pool_indices_ptr + row).to(tl.int64)
    loc = tl.load(loc_ptr + row * N + nodes).to(req_to_token_ptr.dtype.element_ty)
    dst = req * req_to_token_stride + prefix + rank
    tl.store(req_to_token_ptr + dst, loc, prefix + rank < req_to_token_stride)
    tl.store(accept_lens_ptr + row, accept)
    tl.store(commit_lens_ptr + row, accept + 1)
    tl.store(bonus_ids_ptr + row, bonus)
    tl.store(new_seq_lens_ptr + row, prefix + accept + 1)
    tl.debug_barrier()  # every thread has read the mask: make it causal again
    tl.store(mask_ptr + row * N + nodes, ((2 << nodes) - 1).to(tl.uint8))


def build_dflash_tree(tokens, candidates, scores, positions, mask, ngram=None):
    """Rewrite draft tokens/positions as ancestor-masked trees; n-gram continuations
    and match lengths supply an additional verified branch."""
    bs, n = tokens.shape
    # Without ``ngram`` the kernel does not read its continuation arguments.
    cont, match_lens = ngram if ngram is not None else (tokens, tokens)
    args = (tokens, candidates, scores, cont, match_lens, positions, mask)
    _dflash_tree_build_kernel[(bs,)](*args, n, scores.shape[-1], ngram is not None)


def dflash_tree_accept(
    tokens, top1, mask, loc, req_pool_indices, req_to_token, prefix_lens, outs
):
    """Greedy tree accept into ``outs`` (accept / commit lengths, bonus ids, committed
    tokens, new seq lens); returns the node rows in committed order."""
    bs, n = tokens.shape
    order = torch.empty_like(tokens).view(-1)
    pool = (req_pool_indices, req_to_token, req_to_token.stride(0), prefix_lens)
    _dflash_tree_accept_kernel[(bs,)](tokens, top1, mask, loc, *pool, *outs, order, n)
    return order
