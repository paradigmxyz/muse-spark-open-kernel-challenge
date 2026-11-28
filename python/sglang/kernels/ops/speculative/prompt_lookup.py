import torch
import triton
import triton.language as tl

_LOOKUP_MAX_AGREEMENT = 32
PROMPT_LOOKUP_SCAN_BLOCK = 1024
_WRITE_BLOCK = 1024


@triton.jit(do_not_specialize=["src_stride"])
def _write_rows_kernel(
    table_ptr,
    table_stride,
    table_width,
    rows_ptr,
    src_ptr,
    src_starts_ptr,
    src_stride,
    counts_ptr,
    dst_starts_ptr,
    dst_shift,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    dst = tl.load(dst_starts_ptr + b) + dst_shift + cols
    in_row = (cols < tl.load(counts_ptr + b)) & (dst < table_width)
    src_start = tl.load(src_starts_ptr + b) * src_stride
    src = tl.load(src_ptr + src_start + cols, mask=in_row)
    row = tl.load(rows_ptr + b).to(tl.int64)
    tl.store(table_ptr + row * table_stride + dst, src, mask=in_row)


def prompt_lookup_write_rows(
    table: torch.Tensor,
    rows: torch.Tensor,
    src: torch.Tensor,
    *,
    src_starts: torch.Tensor,
    src_stride: int,
    counts: torch.Tensor,
    dst_starts: torch.Tensor,
    dst_shift: int,
    max_count: int,
) -> None:
    """Copy counts[b] <= max_count ids from src to table row rows[b], clipped at the row end."""
    _write_rows_kernel[(rows.numel(), triton.cdiv(max_count, _WRITE_BLOCK))](
        table,
        table.stride(0),
        table.shape[1],
        rows,
        src,
        src_starts,
        src_stride,
        counts,
        dst_starts,
        dst_shift,
        BLOCK=_WRITE_BLOCK,
    )


@triton.jit
def _scan_kernel(
    table_ptr,
    table_stride,
    rows_ptr,
    seq_lens_ptr,
    draft_tokens_ptr,
    draft_stride,
    scratch_ptr,
    scratch_stride,
    MAX_AGREEMENT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    blk = tl.program_id(1)
    out_ptr = scratch_ptr + b * scratch_stride + blk
    h = tl.load(seq_lens_ptr + b).to(tl.int64) + 1
    if blk * BLOCK >= h:
        tl.store(out_ptr, tl.zeros((), tl.int64))
        return
    row_ptr = table_ptr + tl.load(rows_ptr + b).to(tl.int64) * table_stride
    bonus = tl.load(draft_tokens_ptr + b * draft_stride)
    ends = blk * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    live = (ends >= 1) & (ends < h)
    agreement = tl.zeros((BLOCK,), tl.int64)
    for i in tl.static_range(MAX_AGREEMENT):
        if i == 0:
            want = bonus
        else:
            want = tl.load(row_ptr + h - 1 - i, mask=h - 1 - i >= 0, other=-1)
        live = live & (ends - 1 - i >= 0)
        tok = tl.load(row_ptr + ends - 1 - i, mask=live, other=0)
        live = live & (tok == want)
        agreement += live.to(tl.int64)
    score = tl.where(agreement > 0, (agreement << 32) | ends, 0)
    tl.store(out_ptr, tl.max(score, axis=0))


@triton.jit
def _match_kernel(
    table_ptr,
    table_stride,
    rows_ptr,
    seq_lens_ptr,
    draft_tokens_ptr,
    draft_stride,
    scratch_ptr,
    scratch_stride,
    n_blocks,
    runs_ptr,
    MIN_AGREEMENT: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    SLOTS_PO2: tl.constexpr,
    BLOCKS_PO2: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.load(seq_lens_ptr + b).to(tl.int64) + 1
    row_ptr = table_ptr + tl.load(rows_ptr + b).to(tl.int64) * table_stride
    draft_row = draft_tokens_ptr + b * draft_stride
    bonus = tl.load(draft_row)
    tl.store(row_ptr + h - 1, bonus)
    blocks = tl.arange(0, BLOCKS_PO2)
    score = tl.max(
        tl.load(
            scratch_ptr + b * scratch_stride + blocks, mask=blocks < n_blocks, other=0
        ),
        axis=0,
    )
    end = score & 0xFFFFFFFF
    if MIN_AGREEMENT > 0:
        agrees = (score >> 32) >= MIN_AGREEMENT
        run = tl.where(agrees, tl.maximum(0, h - end - NUM_SLOTS), 0)
    else:
        slots = tl.arange(0, SLOTS_PO2)
        pos = end + slots
        look = tl.load(row_ptr + pos, mask=pos < h - 1, other=-1)
        look = tl.where(pos == h - 1, bonus, look)
        draft = tl.load(draft_row + 1 + slots, mask=slots < NUM_SLOTS, other=-1)
        differs = (slots < NUM_SLOTS) & (look != draft)
        agrees = (score > 0) & (tl.max(differs.to(tl.int32), axis=0) == 0)
        run = tl.where(agrees, h - end - NUM_SLOTS, 0)
    tl.store(runs_ptr + b, run.to(tl.int32))


def prompt_lookup_scan(
    table: torch.Tensor,
    rows: torch.Tensor,
    seq_lens: torch.Tensor,
    draft_tokens: torch.Tensor,
    scratch: torch.Tensor,
) -> None:
    """Fill scratch for prompt_lookup_match; draft_tokens[:, 1:] may change between the two."""
    _scan_kernel[(draft_tokens.shape[0], scratch.shape[1])](
        table,
        table.stride(0),
        rows,
        seq_lens,
        draft_tokens,
        draft_tokens.stride(0),
        scratch,
        scratch.stride(0),
        MAX_AGREEMENT=_LOOKUP_MAX_AGREEMENT,
        BLOCK=PROMPT_LOOKUP_SCAN_BLOCK,
    )


def prompt_lookup_match(
    table: torch.Tensor,
    rows: torch.Tensor,
    seq_lens: torch.Tensor,
    draft_tokens: torch.Tensor,
    scratch: torch.Tensor,
    *,
    min_agreement: int = 0,
) -> torch.Tensor:
    """(bs,) int32 history tokens past the first block of the scan's match; stores the bonus."""
    bs, block_size = draft_tokens.shape
    n_blocks = scratch.shape[1]
    runs = torch.empty((bs,), dtype=torch.int32, device=draft_tokens.device)
    _match_kernel[(bs,)](
        table,
        table.stride(0),
        rows,
        seq_lens,
        draft_tokens,
        draft_tokens.stride(0),
        scratch,
        scratch.stride(0),
        n_blocks,
        runs,
        MIN_AGREEMENT=min_agreement,
        NUM_SLOTS=block_size - 1,
        SLOTS_PO2=triton.next_power_of_2(block_size - 1),
        BLOCKS_PO2=triton.next_power_of_2(n_blocks),
    )
    return runs


@triton.jit
def _copy_units_kernel(
    table_ptr,
    table_stride,
    rows_ptr,
    seq_lens_ptr,
    runs_ptr,
    req_to_token_ptr,
    req_to_token_stride,
    req_to_token_width,
    parents_ptr,
    units_ptr,
    tokens_ptr,
    positions_ptr,
    cache_loc_ptr,
    valid_ptr,
    vocab_size,
    UNIT: tl.constexpr,
):
    e = tl.program_id(0)
    parent = tl.load(parents_ptr + e)
    unit = tl.load(units_ptr + e)
    row = tl.load(rows_ptr + parent).to(tl.int64)
    prefix = tl.load(seq_lens_ptr + parent).to(tl.int64)
    run = tl.load(runs_ptr + parent)
    cols = tl.arange(0, UNIT)
    idx = (unit - 1) * UNIT + cols
    have = idx < run
    tok = tl.load(
        table_ptr + row * table_stride + prefix + 1 - run + idx, mask=have, other=0
    )
    valid = have & (tok >= 0) & (tok < vocab_size)
    pos = prefix + unit * UNIT + cols
    slot = tl.load(
        req_to_token_ptr + row * req_to_token_stride + pos,
        mask=pos < req_to_token_width,
        other=0,
    )
    out = e * UNIT + cols
    tl.store(tokens_ptr + out, tl.where(valid, tok, 0))
    tl.store(positions_ptr + out, pos)
    tl.store(cache_loc_ptr + out, slot.to(tl.int64))
    tl.store(valid_ptr + out, valid)


def prompt_lookup_copy_units(
    *,
    table: torch.Tensor,
    rows: torch.Tensor,
    seq_lens: torch.Tensor,
    runs: torch.Tensor,
    req_to_token: torch.Tensor,
    parents: torch.Tensor,
    units: torch.Tensor,
    vocab_size: int,
    unit_size: int,
):
    """Row e: unit units[e] of request parents[e]; int64 tokens, positions, slots; bool valid."""
    shape = (parents.numel(), unit_size)
    tokens = torch.empty(shape, dtype=torch.int64, device=table.device)
    positions = torch.empty_like(tokens)
    cache_loc = torch.empty_like(tokens)
    valid = torch.empty(shape, dtype=torch.bool, device=table.device)
    _copy_units_kernel[(shape[0],)](
        table,
        table.stride(0),
        rows,
        seq_lens,
        runs,
        req_to_token,
        req_to_token.stride(0),
        req_to_token.shape[1],
        parents,
        units,
        tokens,
        positions,
        cache_loc,
        valid,
        vocab_size,
        UNIT=unit_size,
    )
    return tokens, positions, cache_loc, valid
