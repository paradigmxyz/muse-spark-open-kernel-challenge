"""Prompt-lookup drafting kernels for DFLASH (launched by srt/speculative/dflash_prompt_lookup.py).

Only positions below seq_len are read from a ``hist`` row, so a reused row never shows a previous request's tokens.
"""

import triton
import triton.language as tl

FAR_AGREE_MIN_MATCH = tl.constexpr(2)


@triton.jit
def prompt_lookup_scan_kernel(
    hist_ptr, hist_row_stride, rows_ptr, seq_lens_ptr, anchor_ptr, best_ptr, draft_ptr, draft_row_stride,
    NUM_DRAFT: tl.constexpr, MAX_MATCH: tl.constexpr, BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    split = tl.program_id(1)
    num_splits = tl.num_programs(1)
    row_ptr = hist_ptr + tl.load(rows_ptr + req).to(tl.int64) * hist_row_stride
    q = tl.load(seq_lens_ptr + req).to(tl.int32)
    anchor = tl.load(anchor_ptr + req).to(tl.int32)
    draft = draft_ptr + req.to(tl.int64) * draft_row_stride
    first = tl.load(draft + 1)
    if NUM_DRAFT >= 2:
        second = tl.load(draft + 2)
    offs = tl.arange(0, BLOCK)
    best = tl.full((), -1, tl.int64)
    confirmed = tl.full((), -1, tl.int64)
    for blk in range(split, tl.cdiv(q, BLOCK), num_splits):
        j = blk * BLOCK + offs
        alive = (j < q) & (tl.load(row_ptr + j, mask=j < q, other=0) == anchor)
        n = alive.to(tl.int32)
        for i in tl.static_range(1, MAX_MATCH):
            if tl.max(alive.to(tl.int32), axis=0) > 0:
                ok = alive & (j >= i)
                prev = tl.load(row_ptr + (j - i), mask=ok, other=0)
                key = tl.load(row_ptr + (q - i), mask=q >= i, other=0)
                alive = ok & (prev == key)
                n += alive.to(tl.int32)
        next1 = tl.load(row_ptr + j + 1, mask=(n > 0) & (j + 1 < q), other=anchor)
        agree = (next1 == first).to(tl.int32)
        if NUM_DRAFT >= 2:
            next2 = tl.load(row_ptr + j + 2, mask=(n > 0) & (j + 2 < q), other=anchor)
            agree += ((agree == 1) & (next2 == second)).to(tl.int32)
        rank = 4 * n + agree
        cand = tl.where(n > 0, (rank.to(tl.int64) << 32) | j.to(tl.int64), -1)
        best = tl.maximum(best, tl.max(cand, axis=0))
        confirmed = tl.maximum(confirmed, tl.max(tl.where(agree == 2, cand, -1), axis=0))
    if best >= 0:
        tl.atomic_max(best_ptr + 2 * req, best, sem="relaxed")
    if confirmed >= 0:
        tl.atomic_max(best_ptr + 2 * req + 1, confirmed, sem="relaxed")


@triton.jit
def prompt_lookup_select_kernel(
    hist_ptr, hist_row_stride, rows_ptr, seq_lens_ptr, anchor_ptr, best_ptr, counts_ptr, tree_words_ptr,
    draft_ptr, draft_row_stride, min_match, far_min_match, far_distance,
    NUM_DRAFT: tl.constexpr, BLOCK_D: tl.constexpr, CHAIN_WORD: tl.constexpr,
):
    req = tl.program_id(0)
    row_ptr = hist_ptr + tl.load(rows_ptr + req).to(tl.int64) * hist_row_stride
    q = tl.load(seq_lens_ptr + req).to(tl.int32)
    anchor = tl.load(anchor_ptr + req).to(tl.int32)
    best = tl.load(best_ptr + 2 * req)
    confirmed = tl.load(best_ptr + 2 * req + 1)
    tl.store(best_ptr + 2 * req, -1)
    tl.store(best_ptr + 2 * req + 1, -1)
    n = (best >> 34).to(tl.int32)
    agree = ((best >> 32) & 3) != 0
    far = (far_distance > 0) & (q - best.to(tl.int32) > far_distance)
    primary = (best >= 0) & ((agree & (n >= tl.where(far, FAR_AGREE_MIN_MATCH, min_match))) | (far & (n >= far_min_match)))
    backup = ~primary & (confirmed >= 0)
    pick = tl.where(backup, confirmed, best)
    found = pick >= 0
    j = tl.where(found, pick.to(tl.int32), 0)
    far = (far_distance > 0) & (q - j > far_distance)
    use = primary | (backup & ((pick >> 34) >= tl.where(far, 1, NUM_DRAFT)))
    period = tl.maximum(q - j, 1)
    cols = tl.arange(0, BLOCK_D)
    src = j + 1 + cols % period
    look = tl.load(row_ptr + src, mask=found & (cols < NUM_DRAFT) & (src < q), other=0)
    look = tl.where(src == q, anchor, look)
    draft_row_ptr = draft_ptr + req.to(tl.int64) * draft_row_stride
    if tree_words_ptr is not None:
        half = (NUM_DRAFT + 1) // 2
        model = tl.load(draft_row_ptr + 1 + cols, mask=cols < half, other=0)
        linear = found & (tl.sum(((cols < half) & (look == model)).to(tl.int32), 0) == half)
        tl.store(tree_words_ptr + req, CHAIN_WORD, mask=linear)
        tl.atomic_add(counts_ptr + 4, 1, mask=linear, sem="relaxed")
    tl.store(draft_row_ptr + 1 + cols, look.to(tl.int64), mask=use & (cols < NUM_DRAFT))
    outcome = tl.where(~found, 0, tl.where(primary, 2, tl.where(use, 3, 1)))
    tl.atomic_add(counts_ptr + outcome, 1, sem="relaxed")


@triton.jit
def prompt_lookup_commit_kernel(
    hist_ptr, hist_row_stride, hist_width, rows_ptr, prefix_lens_ptr, candidates_ptr, candidates_row_stride,
    out_tokens_ptr, out_tokens_row_stride, commit_lens_ptr, BLOCK_N: tl.constexpr,
):
    req = tl.program_id(0)
    row_ptr = hist_ptr + tl.load(rows_ptr + req).to(tl.int64) * hist_row_stride
    prefix = tl.load(prefix_lens_ptr + req).to(tl.int32)
    commit = tl.load(commit_lens_ptr + req).to(tl.int32)
    anchor = tl.load(candidates_ptr + req.to(tl.int64) * candidates_row_stride)
    tl.store(row_ptr + prefix, anchor.to(tl.int32), mask=prefix < hist_width)
    cols = tl.arange(0, BLOCK_N)
    toks = tl.load(out_tokens_ptr + req.to(tl.int64) * out_tokens_row_stride + cols, mask=cols < commit, other=0)
    pos = prefix + 1 + cols
    tl.store(row_ptr + pos, toks.to(tl.int32), mask=(cols < commit) & (pos < hist_width))
