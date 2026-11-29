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


# Request-local lookup changes proposals only: a copy is emitted only if it equals the
# target's own greedy pick in that verify pass. A ring is rewritten before its request's
# first decode step and read only up to the anchor. Armed gate: long match, low prefix
# confidence. Fork gate: match + shared picks, low confidence at the fork; its cutoff is
# FORK_MAX, or FORK_AGREE / FORK_SPLIT when a second equal-length copy agrees past the
# fork or not.
W = 131072
N_MIN = 12
CONF_MAX = 0.7
CONF_SLOTS = 3
FORK_MIN = 5
FORK_MAX = 0.95
FORK_AGREE = 0.999
FORK_SPLIT = 0.5


@triton.jit
def _lookup_tile(
    history,
    rows,
    anchors,
    best,
    stride,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
    bound=None,
):
    b = tl.program_id(0)
    row = tl.load(rows + b)
    if row == 0:
        return
    end = tl.load(anchors + b * stride).to(tl.int32)
    lo = tl.maximum(0, end + 1 - WIDTH)
    start = lo + 2 + tl.program_id(1) * TILE
    if start >= end:
        return
    if bound is not None:
        limit = tl.load(bound + row)
        if limit < 0:
            return
    ring = history + row * WIDTH
    i = start + tl.arange(0, TILE)
    last = tl.load(ring + (end & (WIDTH - 1)))
    ids = tl.load(ring + (i & (WIDTH - 1)), i < end, other=-1)
    hit = (i < end) & (ids == last)
    if tl.max(hit.to(tl.int32), 0) == 0:
        return
    depth = tl.arange(0, 16)
    suffix = tl.load(ring + ((end - depth) & (WIDTH - 1)), end - depth >= lo, other=-1)
    p = i[:, None] - depth[None, :]
    valid = hit[:, None] & (p >= lo)
    ids = tl.load(ring + (p & (WIDTH - 1)), valid, other=-1)
    length = tl.min(tl.where(valid & (ids == suffix), 16, depth), 1)
    key = tl.where(length >= 3, length * WIDTH + (i - lo), -1)
    if bound is not None:
        key = tl.where(key < limit, key, -1)
    key = tl.max(key, 0)
    if key >= 0:
        tl.atomic_max(best + row, key, sem="relaxed")


@triton.jit
def _walk_confidence(
    scores,
    b,
    STRIDES: tl.constexpr,
    K: tl.constexpr,
    STEPS: tl.constexpr,
    fork_slot,
    SLOTS: tl.constexpr,
):
    cols = tl.arange(0, K)
    previous = 0
    confidence = 1.0
    fork_scores = tl.full((K,), 0, tl.float32)
    for slot in tl.static_range(SLOTS):
        base = b * STRIDES[0] + slot * STRIDES[1] + previous * STRIDES[2]
        x = tl.load(scores + base + cols * STRIDES[3]).to(tl.float32)
        peak = tl.max(x, 0)
        is_nan = x != x
        hit = tl.where(tl.max(is_nan.to(tl.int32), 0) != 0, is_nan, x == peak)
        previous = tl.min(tl.where(hit, cols, K), 0)
        if slot < STEPS:
            confidence *= tl.div_rn(1.0, tl.sum(tl.exp(x - peak), 0))
        fork_scores = tl.where(slot == fork_slot, x, fork_scores)
    return confidence, fork_scores


@triton.jit
def _chain(ring, end, i, j, WIDTH: tl.constexpr):
    pos = i + 1 + j % (end - i)
    return tl.load(ring + (pos & (WIDTH - 1)))


@triton.jit
def _apply_lookup(
    history,
    rows,
    anchors,
    best,
    out,
    greedy,
    stride,
    WIDTH: tl.constexpr,
    SLOTS: tl.constexpr,
    MIN_MATCH: tl.constexpr,
    BS,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    scores,
    STRIDES: tl.constexpr,
    K: tl.constexpr,
    STEPS: tl.constexpr,
    CONF_LIMIT: tl.constexpr,
    FORK_MATCH: tl.constexpr,
    LIMITS: tl.constexpr,
    second=None,
    CONSENSUS: tl.constexpr = False,
):
    b = tl.program_id(0)
    row = tl.load(rows + b)
    if row == 0:
        return
    key = tl.load(best + row)
    if CONSENSUS:
        key2 = tl.load(second + row)
    # Every warp loads the keys: none may clear them before all have read.
    tl.debug_barrier()
    tl.store(best + row, -1)
    if second is not None:
        tl.store(second + row, -1)
    if key < 0:
        return
    lanes = tl.arange(0, ROWS)
    active = tl.load(rows + lanes, lanes < BS, other=0) != 0
    tag = tl.load(greedy + lanes, active, other=1)
    if tl.max((tag != 1).to(tl.int32), 0) != 0:
        return
    end = tl.load(anchors + b * stride).to(tl.int32)
    lo = tl.maximum(0, end + 1 - WIDTH)
    ring = history + row * WIDTH
    j = tl.arange(0, COLS)
    ids = _chain(ring, end, lo + (key & (WIDTH - 1)), j, WIDTH)
    if tl.min(tl.where(j < SLOTS, ids, 0), 0) < 0:
        return
    proposal = out + b * SLOTS + j
    walk = tl.load(proposal, j < SLOTS, other=0)
    a = tl.min(tl.where((j < SLOTS) & (ids != walk), j, SLOTS), 0)
    m = key // WIDTH
    armed = m >= MIN_MATCH
    cutoff = tl.full((), LIMITS[0], tl.float64)
    if CONSENSUS:
        ids2 = _chain(ring, end, lo + (tl.maximum(key2, 0) & (WIDTH - 1)), j, WIDTH)
        g = tl.min(tl.where((j < SLOTS) & (ids2 != ids), j, SLOTS), 0)
        has2 = (key2 // WIDTH == m) & (tl.min(tl.where(j < SLOTS, ids2, 0), 0) >= 0)
        agree = tl.full((), LIMITS[1], tl.float64)
        split = tl.full((), LIMITS[2], tl.float64)
        cutoff = tl.where(has2, tl.where(g > a, agree, split), cutoff)
    fork = (cutoff > 0) & (m + a >= FORK_MATCH)
    if (a == SLOTS) | ~(armed | fork):
        return
    if CONF_LIMIT < 1.0 or CONSENSUS or LIMITS[0] > 0:
        conf, fork_scores = _walk_confidence(scores, b, STRIDES, K, STEPS, a, SLOTS)
        armed = armed & ((CONF_LIMIT >= 1.0) | (conf < CONF_LIMIT))
        if fork & ~armed:
            z = fork_scores.to(tl.float64)
            fork = 1.0 / tl.sum(tl.exp(z - tl.max(z, 0)), 0) < cutoff
        if ~(armed | fork):
            return
    tl.store(proposal, ids, j < SLOTS)


def substitute_lookup(
    history,
    rows,
    anchors,
    best,
    out,
    greedy,
    scores,
    n_min=N_MIN,
    conf_max=CONF_MAX,
    conf_slots=CONF_SLOTS,
    fork_min=FORK_MIN,
    fork_max=FORK_MAX,
    fork_agree=FORK_AGREE,
    fork_split=FORK_SPLIT,
):
    bs, slots = out.shape
    width = history.shape[1]
    search = _lookup_tile[(bs, triton.cdiv(width, 128))]
    stride = anchors.stride(0)
    search(history, rows, anchors, best, stride, width, 128)
    second = best[1] if best.ndim == 2 else None
    consensus = fork_agree != fork_max or fork_split != fork_max
    if consensus:
        if second is None:
            second = torch.full_like(best, -1)
        search(history, rows, anchors, second, stride, width, 128, best)
    _apply_lookup[(bs,)](
        history,
        rows,
        anchors,
        best,
        out,
        greedy,
        stride,
        width,
        slots,
        n_min,
        bs,
        max(128, triton.next_power_of_2(bs)),
        triton.next_power_of_2(slots),
        scores,
        scores.stride(),
        scores.shape[-1],
        min(slots, conf_slots),
        conf_max,
        fork_min,
        (fork_max, fork_agree, fork_split),
        second,
        consensus,
    )


@triton.jit
def store_lookup(
    history,
    rows,
    ends,
    tokens,
    counts,
    W: tl.constexpr,
    stride: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    count = tl.load(counts + b)
    keep = (j < count) & (j >= count - W)
    pos = tl.load(ends + b) + 1 + j
    value = tl.load(tokens + b * stride + j, keep, other=0)
    tl.store(history + tl.load(rows + b) * W + (pos & (W - 1)), value, keep)
