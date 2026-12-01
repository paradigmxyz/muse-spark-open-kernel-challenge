"""Request-local prompt lookup for extending a DFlash verify block.

A per-request token table (one row per ``req_to_token`` row) holds every token
id of a request whose position is known: its prompt, the committed output and
the pending bonus token. Given a drafted block ``[anchor, d1 .. d(B-1)]`` whose
anchor sits at position ``P``, :func:`lookup_scan` and :func:`lookup_continuation` search the
request's own row for the most recent earlier occurrence of the last
``min_match`` tokens of the *virtual* sequence ``row[: P + 1] + [d1 .. d(B-1)]``
(so the match always covers the whole drafted block) and returns the ``B``
tokens that followed it. Nothing is shared across requests.

The table only ever proposes tokens; a wrong or stale entry costs acceptance,
never correctness, because the target model verifies every proposal.
"""

from __future__ import annotations

from typing import Tuple

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only environments (unit tests of the reference path).
    triton = None
    tl = None


def build_lookup_query(
    table: torch.Tensor,
    rows: torch.Tensor,
    anchor_pos: torch.Tensor,
    block_tokens: torch.Tensor,
    min_match: int,
) -> torch.Tensor:
    """``query[b, i]`` = the virtual token at position ``P + B - 1 - i``.

    Positions ``> P`` come from the drafted block, positions ``<= P - 1`` from
    the table; a position below 0 maps to -1, which matches nothing.
    """
    bs, block = block_tokens.shape
    device = block_tokens.device
    i = torch.arange(min_match, device=device)
    # Offset of each query token from the anchor; >= 0 lies inside the block.
    off = (block - 1) - i
    in_block = off >= 0
    from_block = block_tokens.gather(
        1, off.clamp(min=0).unsqueeze(0).expand(bs, -1)
    ).to(torch.int32)
    pos = anchor_pos.to(torch.int64).unsqueeze(1) + off.unsqueeze(0)
    from_table = table[rows.to(torch.int64).unsqueeze(1), pos.clamp(min=0)]
    from_table = torch.where(pos >= 0, from_table, torch.full_like(from_table, -1))
    return torch.where(in_block.unsqueeze(0), from_block, from_table).contiguous()


def gather_continuation(
    table: torch.Tensor,
    rows: torch.Tensor,
    anchor_pos: torch.Tensor,
    block_tokens: torch.Tensor,
    best_end: torch.Tensor,
    length: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The ``length`` (default ``B``) virtual tokens after ``best_end`` (-1 = no
    match) and a hit mask.

    The match ends at ``best_end`` and stands for the last drafted token at
    ``P + B - 1``, ``delta`` positions later. Past ``P + B - 1`` the
    continuation is periodic with that period: the token predicted at
    ``P + B - 1 + k`` is the virtual token at ``best_end + 1 + (k - 1) % delta``,
    which is always known (a span repeating at distance ``delta`` keeps
    repeating)."""
    bs, block = block_tokens.shape
    length = length or block
    device = block_tokens.device
    hit = best_end >= 0
    k = torch.arange(1, length + 1, device=device)
    best = best_end.to(torch.int64).unsqueeze(1)
    anchor = anchor_pos.to(torch.int64).unsqueeze(1)
    delta = (anchor + block - 1 - best).clamp(min=1)
    pos = best + 1 + torch.remainder(k.unsqueeze(0) - 1, delta)
    from_table = table[rows.to(torch.int64).unsqueeze(1), pos.clamp(min=0)].to(
        torch.int64
    )
    from_block = block_tokens.gather(1, (pos - anchor).clamp(0, block - 1))
    ext = torch.where(pos <= anchor, from_table, from_block)
    return ext, hit


def dflash_lookup_extend_reference(
    table: torch.Tensor,
    rows: torch.Tensor,
    anchor_pos: torch.Tensor,
    block_tokens: torch.Tensor,
    min_match: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Plain-PyTorch reference (also the CPU path). Returns ``(ext, hit)``.

    ``ext[b]`` holds the ``B`` tokens after the most recent end position ``e``
    (``min_match - 1 <= e <= P - 1``) with
    ``row[e - i] == virtual[P + B - 1 - i]`` for every ``i < min_match``.
    """
    block = block_tokens.shape[1]
    if min_match < block:
        raise ValueError(f"min_match={min_match} must cover the block ({block}).")
    best = _reference_best(table, rows, anchor_pos, block_tokens, min_match)
    return gather_continuation(table, rows, anchor_pos, block_tokens, best)


def write_token_rows(
    table: torch.Tensor,
    rows: torch.Tensor,
    start_pos: torch.Tensor,
    tokens: torch.Tensor,
) -> None:
    """``table[rows[b], start_pos[b] + j] = tokens[b, j]`` (columns clamped to
    the row; a clamped write only ever lands past every position read)."""
    width = tokens.shape[1]
    pos = start_pos.to(torch.int64).unsqueeze(1) + torch.arange(
        width, device=tokens.device
    ).unsqueeze(0)
    pos = pos.clamp(max=table.shape[1] - 1)
    table[rows.to(torch.int64).unsqueeze(1).expand(-1, width), pos] = tokens.to(
        table.dtype
    )


# -- Fused per-step kernels -------------------------------------------------
#
# A decode step runs `lookup_scan` (one launch) before the verify and
# `lookup_commit` (one launch) after the accept; an extended step adds
# `lookup_continuation` (one launch). `best` is a persistent [cap] int64 buffer
# holding -1 between steps: scan raises it, commit reads and resets it.

if triton is not None:

    @triton.jit
    def _dflash_lookup_scan_fused_kernel(
        table_ptr,
        table_stride,
        rows_ptr,
        anchor_ptr,
        block_ptr,
        block_stride,
        best_ptr,
        BLOCK: tl.constexpr,
        MIN_MATCH: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        b = tl.program_id(0)
        tile = tl.program_id(1)
        p = tl.load(anchor_ptr + b).to(tl.int64)
        start = tile.to(tl.int64) * BLOCK_E
        if start <= p - 1:
            row = tl.load(rows_ptr + b).to(tl.int64)
            base = table_ptr + row * table_stride
            e = start + tl.arange(0, BLOCK_E)
            ok = (e <= p - 1) & (e >= MIN_MATCH - 1)
            for i in tl.static_range(MIN_MATCH):
                # The virtual token at position p + BLOCK - 1 - i.
                if i < BLOCK:
                    q = tl.load(block_ptr + b * block_stride + (BLOCK - 1 - i)).to(
                        tl.int32
                    )
                else:
                    qpos = p + (BLOCK - 1 - i)
                    q = tl.load(base + tl.maximum(qpos, 0))
                    q = tl.where(qpos >= 0, q, -1)
                t = tl.load(base + e - i, mask=ok, other=-1)
                ok = ok & (t == q)
            best = tl.max(tl.where(ok, e, -1), axis=0)
            if best >= 0:
                tl.atomic_max(best_ptr + b, best)

    @triton.jit
    def _dflash_lookup_continuation_kernel(
        table_ptr,
        table_stride,
        rows_ptr,
        anchor_ptr,
        block_ptr,
        block_stride,
        best_ptr,
        ext_ptr,
        hit_ptr,
        BLOCK: tl.constexpr,
        EXT: tl.constexpr,
        EXT_P2: tl.constexpr,
    ):
        b = tl.program_id(0)
        best = tl.load(best_ptr + b)
        p = tl.load(anchor_ptr + b).to(tl.int64)
        row = tl.load(rows_ptr + b).to(tl.int64)
        k = tl.arange(0, EXT_P2)
        kmask = k < EXT
        # Periodic past the drafted block; see gather_continuation.
        delta = tl.maximum(p + BLOCK - 1 - best, 1)
        pos = best + 1 + (k % delta)
        from_table = tl.load(
            table_ptr + row * table_stride + tl.maximum(tl.minimum(pos, p), 0),
            mask=kmask,
            other=-1,
        ).to(tl.int64)
        off = tl.minimum(tl.maximum(pos - p, 0), BLOCK - 1)
        from_block = tl.load(block_ptr + b * block_stride + off, mask=kmask, other=-1)
        ext = tl.where(pos <= p, from_table, from_block)
        hit = best >= 0
        ext = tl.where(hit, ext, -1)
        tl.store(ext_ptr + b * EXT + k, ext, mask=kmask)
        tl.store(hit_ptr + b, hit)

    @triton.jit
    def _dflash_lookup_commit_kernel(
        table_ptr,
        table_stride,
        table_width,
        rows_ptr,
        prefix_ptr,
        out_ptr,
        out_stride,
        commit_ptr,
        best_ptr,
        ext_rows_ptr,
        hint_ptr,
        width,
        BLOCK: tl.constexpr,
        MAX_ROWS: tl.constexpr,
        WIDTH_P2: tl.constexpr,
    ):
        b = tl.program_id(0)
        best = tl.load(best_ptr + b)
        commit = tl.load(commit_ptr + b)
        ext_rows = tl.load(ext_rows_ptr + b)
        # 0: no extension next step; otherwise its rows: one more than this
        # step's when every row was accepted in full, else one.
        trigger = (best >= 0) & (commit >= BLOCK)
        grown = tl.minimum(ext_rows + 1, MAX_ROWS)
        full = (ext_rows > 0) & (commit >= BLOCK * (1 + ext_rows))
        hint = tl.where(trigger, tl.where(full, grown, 1), 0)
        tl.store(hint_ptr + b, hint.to(tl.int32))
        tl.store(best_ptr + b, -1)
        row = tl.load(rows_ptr + b).to(tl.int64)
        prefix = tl.load(prefix_ptr + b).to(tl.int64)
        j = tl.arange(0, WIDTH_P2)
        pos = tl.minimum(prefix + 1 + j, table_width - 1)
        tok = tl.load(out_ptr + b * out_stride + j, mask=j < width, other=0)
        tl.store(
            table_ptr + row * table_stride + pos, tok.to(tl.int32), mask=j < width
        )


def lookup_scan(
    table: torch.Tensor,
    rows: torch.Tensor,
    anchor_pos: torch.Tensor,
    block_tokens: torch.Tensor,
    best: torch.Tensor,
    min_match: int,
    max_anchor_pos: int,
    block_e: int = 1024,
) -> None:
    """Raise ``best[b]`` (which must hold -1) to the end of the most recent
    match; see :func:`dflash_lookup_extend_reference` for the definition."""
    bs, block = block_tokens.shape
    if bs == 0:
        return
    if triton is None or not block_tokens.is_cuda:
        best[:bs] = _reference_best(table, rows, anchor_pos, block_tokens, min_match)
        return
    grid = (bs, max(1, triton.cdiv(int(max_anchor_pos), block_e)))
    _dflash_lookup_scan_fused_kernel[grid](
        table,
        table.stride(0),
        rows,
        anchor_pos,
        block_tokens,
        block_tokens.stride(0),
        best,
        BLOCK=block,
        MIN_MATCH=int(min_match),
        BLOCK_E=block_e,
    )


def _reference_best(table, rows, anchor_pos, block_tokens, min_match):
    query = build_lookup_query(table, rows, anchor_pos, block_tokens, min_match)
    out = torch.full((block_tokens.shape[0],), -1, dtype=torch.int64)
    for b in range(block_tokens.shape[0]):
        p = int(anchor_pos[b])
        row = table[int(rows[b])]
        for e in range(p - 1, min_match - 2, -1):
            if bool((row[e - min_match + 1 : e + 1].flip(0) == query[b]).all()):
                out[b] = e
                break
    return out.to(block_tokens.device)


def lookup_continuation(
    table: torch.Tensor,
    rows: torch.Tensor,
    anchor_pos: torch.Tensor,
    block_tokens: torch.Tensor,
    best: torch.Tensor,
    length: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(ext [bs, length] (-1 on a miss), hit [bs])`` from this step's scan;
    ``length`` defaults to the block."""
    bs, block = block_tokens.shape
    length = length or block
    if triton is None or not block_tokens.is_cuda:
        ext, hit = gather_continuation(
            table, rows, anchor_pos, block_tokens, best[:bs], length
        )
        return torch.where(hit[:, None], ext, -1), hit
    ext = torch.empty((bs, length), dtype=torch.int64, device=block_tokens.device)
    hit = torch.empty((bs,), dtype=torch.bool, device=block_tokens.device)
    _dflash_lookup_continuation_kernel[(bs,)](
        table,
        table.stride(0),
        rows,
        anchor_pos,
        block_tokens,
        block_tokens.stride(0),
        best,
        ext,
        hit,
        BLOCK=block,
        EXT=length,
        EXT_P2=triton.next_power_of_2(length),
    )
    return ext, hit


def extension_hint_reference(best, commit_lens, ext_rows, block, max_rows):
    trigger = (best >= 0) & (commit_lens >= block)
    full = (ext_rows > 0) & (commit_lens >= block * (1 + ext_rows))
    grown = (ext_rows + 1).clamp(max=max_rows)
    return torch.where(
        trigger, torch.where(full, grown, torch.ones_like(grown)), torch.zeros_like(grown)
    ).to(torch.int32)


def lookup_commit(
    table: torch.Tensor,
    rows: torch.Tensor,
    prefix_lens: torch.Tensor,
    out_tokens: torch.Tensor,
    commit_lens: torch.Tensor,
    best: torch.Tensor,
    block: int,
    ext_rows: torch.Tensor,
    max_rows: int = 1,
) -> torch.Tensor:
    """Write the committed tokens after each anchor, reset ``best`` to -1 and
    return the int32 hint for each request's next step: 0 unless this step's
    lookup hit and its drafted block was accepted in full; then one more
    extension row than this step's (``ext_rows``) when every row was accepted
    in full (at most ``max_rows``), else one."""
    bs, width = out_tokens.shape
    if triton is None or not out_tokens.is_cuda:
        hint = extension_hint_reference(
            best[:bs], commit_lens, ext_rows[:bs], block, max_rows
        )
        best[:bs] = -1
        write_token_rows(table, rows, prefix_lens + 1, out_tokens)
        return hint
    hint = torch.empty((bs,), dtype=torch.int32, device=out_tokens.device)
    if bs == 0:
        return hint
    _dflash_lookup_commit_kernel[(bs,)](
        table,
        table.stride(0),
        table.shape[1],
        rows,
        prefix_lens,
        out_tokens,
        out_tokens.stride(0),
        commit_lens,
        best,
        ext_rows,
        hint,
        width,
        BLOCK=block,
        MAX_ROWS=int(max_rows),
        WIDTH_P2=triton.next_power_of_2(width),
    )
    return hint
