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


@triton.jit
def _rank_factor(s, cal_ptr, cls, top_k: tl.constexpr, prior: tl.constexpr):
    rank = tl.sum((s[None, :] > s[:, None]).to(tl.int32), axis=1)
    hit = tl.load(cal_ptr + cls * top_k + rank).to(tl.float32)
    mass = tl.load(cal_ptr + (2 + cls) * top_k + rank).to(tl.float32)
    return (hit + prior) / (mass + prior)
@triton.jit
def _selector_tree_kernel(scores_ptr, candidate_ptr, cal_ptr, tokens_ptr, parent_ptr, depth_ptr, cand_ptr, slots: tl.constexpr, top_k: tl.constexpr, rows_pow2: tl.constexpr, prior: tl.constexpr):
    row = tl.program_id(0)
    offsets = tl.arange(0, top_k)
    owners = tl.arange(0, rows_pow2)
    flat = owners[:, None] * top_k + offsets[None, :]
    first = tl.load(scores_ptr + row * slots * top_k * top_k + offsets).to(tl.float32)
    factor = _rank_factor(first, cal_ptr, 0, top_k, prior)
    first = tl.exp(first - tl.max(first, axis=0))
    frontier = tl.where(owners[:, None] == 0, (first * factor / tl.sum(first, axis=0))[None, :], -1.0)
    owner_depth = tl.where(owners == 0, 0, -1)
    for k in tl.static_range(slots):
        best = tl.max(tl.max(frontier, axis=1), axis=0)
        pick = tl.min(tl.min(tl.where(frontier == best, flat, rows_pow2 * top_k), axis=1), axis=0)
        owner = pick // top_k
        cand = pick - owner * top_k
        slot = tl.sum(tl.where(owners == owner, owner_depth, 0), axis=0)
        tl.store(tokens_ptr + row * slots + k, tl.load(candidate_ptr + (row * slots + slot) * top_k + cand))
        tl.store(parent_ptr + row * slots + k, owner)
        tl.store(depth_ptr + row * slots + k, slot + 1)
        tl.store(cand_ptr + row * slots + k, cand)
        frontier = tl.where(flat == pick, -1.0, frontier)
        owner_depth = tl.where(owners == k + 1, slot + 1, owner_depth)
        nxt = tl.load(scores_ptr + ((row * slots + tl.minimum(slot + 1, slots - 1)) * top_k + cand) * top_k + offsets).to(tl.float32)
        factor = _rank_factor(nxt, cal_ptr, 1, top_k, prior)
        nxt = tl.exp(nxt - tl.max(nxt, axis=0))
        nxt = best * nxt * factor / tl.sum(nxt, axis=0)
        frontier = tl.where((owners[:, None] == k + 1) & (slot + 1 < slots), nxt[None, :], frontier)
TREE_CAL_SCALE = 1 << 16
_TREE_CAL_PRIOR = 64.0 * TREE_CAL_SCALE
def selector_tree_triton(*, candidate_ids, scores, cal, tokens, parent, depth, cand):
    batch, slots, top_k = candidate_ids.shape
    _selector_tree_kernel[(batch,)](scores.contiguous(), candidate_ids.contiguous(), cal, tokens, parent, depth, cand, slots=slots, top_k=top_k, rows_pow2=triton.next_power_of_2(slots + 1), prior=_TREE_CAL_PRIOR, num_warps=1)
@triton.jit
def _tree_calibrate_kernel(scores_ptr, candidate_ptr, cand_ptr, perm_ptr, path_ptr, target_ptr, skip_ptr, cal_ptr, slots: tl.constexpr, top_k: tl.constexpr, block: tl.constexpr, block_pow2: tl.constexpr, scale: tl.constexpr):
    row = tl.program_id(0)
    if tl.load(skip_ptr + row) != 0:
        return
    j = tl.arange(0, block_pow2)
    plen = tl.sum((tl.load(path_ptr + row * block + j, mask=j < block, other=-1) >= 0).to(tl.int32), axis=0) - 1
    offsets = tl.arange(0, top_k)
    for d in tl.static_range(slots):
        if d <= plen:
            if d == 0:
                s = tl.load(scores_ptr + row * slots * top_k * top_k + offsets).to(tl.float32)
            else:
                node = tl.load(perm_ptr + row * block + d).to(tl.int32) - 1
                pc = tl.load(cand_ptr + row * slots + node)
                s = tl.load(scores_ptr + ((row * slots + d) * top_k + pc) * top_k + offsets).to(tl.float32)
            rank = tl.sum((s[None, :] > s[:, None]).to(tl.int32), axis=1)
            p = tl.exp(s - tl.max(s, axis=0))
            p = p / tl.sum(p, axis=0)
            cls = 0 if d == 0 else 1
            tl.atomic_add(cal_ptr + (2 + cls) * top_k + rank, (p * scale + 0.5).to(tl.int64))
            hit = tl.load(candidate_ptr + (row * slots + d) * top_k + offsets) == tl.load(target_ptr + row * block + d)
            tl.atomic_add(cal_ptr + cls * top_k + rank, tl.full((top_k,), scale, tl.int64), mask=hit)
def tree_calibrate(*, scores, candidate_ids, cand, perm, path, target, skip, cal):
    batch, slots, top_k = candidate_ids.shape
    block = perm.shape[1]
    _tree_calibrate_kernel[(batch,)](scores, candidate_ids, cand, perm, path, target, skip, cal, slots=slots, top_k=top_k, block=block, block_pow2=triton.next_power_of_2(block), scale=TREE_CAL_SCALE, num_warps=1)
def chain_info(rows, block, device):
    j = torch.arange(block, dtype=torch.int32, device=device)
    return (((1 << (j + 1)) - 1) | (j << 8)).repeat(rows)
@triton.jit
def _tree_block_kernel(anchor_ptr, nodes_ptr, parent_ptr, depth_ptr, chain_ptr, copying_ptr, prefix_ptr, loc_ptr, table_ptr, table_size, tokens_ptr, info_ptr, pos_ptr, nodes: tl.constexpr, block_pow2: tl.constexpr, has_table: tl.constexpr):
    row = tl.program_id(0)
    block = nodes + 1
    slots = tl.arange(0, block_pow2)
    inside = slots < block
    is_node = inside & (slots > 0)
    copying = tl.load(copying_ptr + row) != 0
    node_tok = tl.load(nodes_ptr + row * nodes + slots - 1, mask=is_node, other=0)
    chain_tok = tl.load(chain_ptr + row * nodes + slots - 1, mask=is_node, other=0)
    tok = tl.where(slots == 0, tl.load(anchor_ptr + row), tl.where(copying, chain_tok, node_tok))
    masks = tl.where(slots == 0, 1, 0)
    depths = tl.zeros([block_pow2], dtype=tl.int32)
    for k in tl.static_range(nodes):
        parent = tl.where(copying, k, tl.load(parent_ptr + row * nodes + k))
        depth = tl.where(copying, k + 1, tl.load(depth_ptr + row * nodes + k))
        mask = tl.sum(tl.where(slots == parent, masks, 0), axis=0) | (1 << (k + 1))
        masks = tl.where(slots == k + 1, mask, masks)
        depths = tl.where(slots == k + 1, depth, depths)
    tl.store(tokens_ptr + row * block + slots, tok, mask=inside)
    tl.store(info_ptr + row * block + slots, masks | (depths << 8), mask=inside)
    tl.store(pos_ptr + row * block + slots, tl.load(prefix_ptr + row).to(tl.int64) + depths, mask=inside)
    if has_table:
        loc = tl.load(loc_ptr + row * block + slots, mask=inside, other=0).to(tl.int64)
        loc = tl.minimum(tl.maximum(loc, 0), table_size - 1)
        val = tl.where((tok >= 0) & (tok <= 0x7FFFFFFF), tok, -1).to(tl.int32)
        tl.store(table_ptr + loc, val, mask=inside)
def tree_block(*, anchor, nodes, parent, depth, chain, copying, prefix_lens, locs, table, info_out):
    bs, n = nodes.shape
    tokens = torch.empty((bs, n + 1), dtype=torch.int64, device=nodes.device)
    pos = torch.empty((bs * (n + 1),), dtype=torch.int64, device=nodes.device)
    _tree_block_kernel[(bs,)](anchor, nodes, parent, depth, chain, copying, prefix_lens, locs, tokens if table is None else table, 0 if table is None else table.shape[0], tokens, info_out, pos, nodes=n, block_pow2=triton.next_power_of_2(n + 1), has_table=table is not None, num_warps=1)
    return tokens, pos
@triton.jit
def _tree_accept_kernel(tokens_ptr, info_ptr, target_ptr, loc_ptr, r2t_ptr, r2t_stride, rpi_ptr, prefix_ptr, cand_ptr, tgt_ptr, loc_out_ptr, perm_ptr, block: tl.constexpr, block_pow2: tl.constexpr):
    row = tl.program_id(0)
    slots = tl.arange(0, block_pow2)
    inside = slots < block
    tok = tl.load(tokens_ptr + row * block + slots, mask=inside, other=-1)
    info = tl.load(info_ptr + row * block + slots, mask=inside, other=0)
    tgt = tl.load(target_ptr + row * block + slots, mask=inside, other=-2)
    depth = info >> 8
    cur = 0
    cur_depth = 0
    walking = 1
    order = tl.where(slots == 0, 0, -1)
    for step in tl.static_range(block - 1):
        want = tl.sum(tl.where(slots == cur, tgt, 0), axis=0)
        child = inside & (slots > 0) & (depth == cur_depth + 1) & (((info >> cur) & 1) != 0)
        hit = child & (tok == want) & (walking != 0)
        found = tl.max(hit.to(tl.int32), axis=0)
        s = tl.min(tl.where(hit, slots, block_pow2), axis=0)
        order = tl.where(hit & (slots == s), step + 1, order)
        cur = tl.where(found != 0, s, cur)
        cur_depth = tl.where(found != 0, cur_depth + 1, cur_depth)
        walking = walking & found
    on_path = order >= 0
    rest = (inside & ~on_path).to(tl.int32)
    plen = tl.sum(on_path.to(tl.int32), axis=0)
    pos = tl.where(on_path, order, plen + tl.cumsum(rest, axis=0) - rest)
    out = row * block + pos
    tl.store(cand_ptr + out, tl.where(on_path, tok, -1), mask=inside)
    tl.store(tgt_ptr + out, tgt, mask=inside)
    tl.store(loc_out_ptr + out, tl.load(loc_ptr + row * block + slots, mask=inside, other=0), mask=inside)
    tl.store(perm_ptr + out, slots.to(tl.int64), mask=inside)
    base = tl.load(rpi_ptr + row).to(tl.int64) * r2t_stride + tl.load(prefix_ptr + row).to(tl.int64)
    ids = tl.load(r2t_ptr + base + slots, mask=inside, other=0)
    tl.debug_barrier()
    tl.store(r2t_ptr + base + pos, ids, mask=inside)
def tree_accept(*, tokens, info, target, locs, req_to_token, req_pool_indices, prefix_lens):
    bs, block = tokens.shape
    cand = torch.empty_like(tokens)
    tgt = torch.empty((bs, block), dtype=target.dtype, device=tokens.device)
    loc_out = torch.empty((bs, block), dtype=locs.dtype, device=tokens.device)
    perm = torch.empty((bs, block), dtype=torch.int64, device=tokens.device)
    _tree_accept_kernel[(bs,)](tokens, info, target.contiguous(), locs.contiguous(), req_to_token, req_to_token.stride(0), req_pool_indices, prefix_lens, cand, tgt, loc_out, perm, block=block, block_pow2=triton.next_power_of_2(block), num_warps=1)
    return cand, tgt, loc_out, perm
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
