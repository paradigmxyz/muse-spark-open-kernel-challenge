"""Request-local prompt lookup drafts alongside DFLASH.

When the tail of a request's history matches an earlier position for at least
``min_match`` tokens, the tokens that followed that position replace the DFLASH
draft. Target verification is unchanged and still checks every drafted token,
so this only changes how many tokens each verify step can commit.

The scan runs on the GPU and needs no host sync.
"""

from array import array

import torch
import triton
import triton.language as tl

_SCAN_BLOCK = 1024
_MAX_MATCH = 32


@triton.jit
def _scan_kernel(
    history,
    valid,
    slots,
    prefix_lens,
    anchors,
    scores,
    WIDTH: tl.constexpr,
    CHUNKS: tl.constexpr,
    BLOCK: tl.constexpr,
    MAX_MATCH: tl.constexpr,
    ANCHOR_STRIDE: tl.constexpr,
):
    """Best (match length, position) in one history block of one request."""
    row, chunk = tl.program_id(0), tl.program_id(1)
    slot = tl.load(slots + row).to(tl.int64)
    end = tl.load(prefix_lens + row).to(tl.int32)
    anchor = tl.load(anchors + row * ANCHOR_STRIDE)
    initialized = tl.load(valid + slot) >= end
    pos = chunk * BLOCK + tl.arange(0, BLOCK)
    eligible = (pos < end) & (end < WIDTH) & initialized
    value = tl.load(history + slot * WIDTH + pos, eligible, -1)
    matched = eligible & (value == anchor)
    live = matched
    length = tl.where(matched, 1, 0)
    for back in range(1, MAX_MATCH):
        allowed = live & (pos >= back) & (end >= back)
        old = tl.load(history + slot * WIDTH + pos - back, allowed, -1)
        suffix = tl.load(
            history + slot * WIDTH + end - back,
            (end >= back) & (end < WIDTH) & initialized,
            -2,
        )
        live = allowed & (old == suffix)
        length += live.to(tl.int32)
    # Ties go to the newest position.
    score = tl.where(matched, (length.to(tl.int64) << 32) | (pos + 1).to(tl.int64), 0)
    tl.store(scores + row * CHUNKS + chunk, tl.max(score, 0))


@triton.jit
def _choose_kernel(
    history,
    slots,
    prefix_lens,
    anchors,
    scores,
    draft_tokens,
    WIDTH: tl.constexpr,
    CHUNKS: tl.constexpr,
    REDUCE: tl.constexpr,
    DRAFT_STRIDE: tl.constexpr,
    MIN_MATCH: tl.constexpr,
    ANCHOR_STRIDE: tl.constexpr,
    DRAFT_LEN: tl.constexpr,
    DRAFT_BLOCK: tl.constexpr,
):
    """Overwrite the draft of each request whose best match is long enough."""
    row = tl.program_id(0)
    chunks = tl.arange(0, REDUCE)
    score = tl.max(tl.load(scores + row * CHUNKS + chunks, chunks < CHUNKS, 0), 0)
    length = (score >> 32).to(tl.int32)
    pos = ((score & 4294967295) - 1).to(tl.int32)
    end = tl.load(prefix_lens + row).to(tl.int32)
    slot = tl.load(slots + row).to(tl.int64)
    take = (length >= MIN_MATCH) & (end < WIDTH)
    period = tl.maximum(end - pos, 1)
    offsets = tl.arange(0, DRAFT_BLOCK)
    writes = take & (offsets < DRAFT_LEN - 1)
    source = pos + 1 + offsets % period
    draft = tl.load(history + slot * WIDTH + source, writes & (source < end), 0)
    draft = tl.where(source == end, tl.load(anchors + row * ANCHOR_STRIDE), draft)
    # Out-of-vocabulary history (multimodal pad ids) keeps the drafter's token.
    tl.store(
        draft_tokens + row * DRAFT_STRIDE + offsets + 1, draft, writes & (draft >= 0)
    )


@triton.jit
def _commit_kernel(
    history,
    valid,
    slots,
    prefix_lens,
    candidates,
    accept_lens,
    bonus,
    WIDTH: tl.constexpr,
    CANDIDATE_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Append the tokens a verify step committed to each request's history."""
    row = tl.program_id(0)
    slot = tl.load(slots + row).to(tl.int64)
    end = tl.load(prefix_lens + row).to(tl.int32)
    accepted = tl.load(accept_lens + row).to(tl.int32)
    offsets = tl.arange(0, BLOCK)
    active = (offsets <= accepted + 1) & (end + offsets < WIDTH)
    token = tl.load(
        candidates + row * CANDIDATE_STRIDE + offsets, offsets <= accepted, 0
    )
    token = tl.where(offsets == accepted + 1, tl.load(bonus + row), token)
    tl.store(history + slot * WIDTH + end + offsets, token, active)
    # A history with a gap stays invalid until the next prefill resets it.
    previous = tl.load(valid + slot)
    tl.store(
        valid + slot,
        tl.where(previous >= end, tl.minimum(end + accepted + 2, WIDTH), previous),
    )


class PromptLookup:
    """Per-slot token history and its GPU lookup kernels."""

    def __init__(
        self,
        rows: int,
        width: int,
        device: torch.device,
        min_match: int,
        vocab_size: int,
    ):
        self.width = int(width)
        self.min_match = int(min_match)
        self.vocab_size = int(vocab_size)
        self.history = torch.empty((rows, width), device=device, dtype=torch.int32)
        self.valid = torch.zeros(rows, device=device, dtype=torch.int32)

    def prefill(self, batch) -> None:
        """Load the prompt of each request in a finished prefill batch."""
        for req, prefix, extend in zip(
            batch.reqs, batch.prefix_lens, batch.extend_lens
        ):
            length = int(prefix) + int(extend)
            slot = int(req.kv.req_pool_idx)
            ids = req.full_untruncated_fill_ids[:length]
            if length == 0 or length > self.width or len(ids) != length:
                # fill_ on a view: assigning a Python scalar to a CUDA tensor syncs the stream.
                self.valid[slot].fill_(0)
                continue
            if isinstance(ids, array) and ids.itemsize == 8:
                # A buffer view: torch.tensor would walk the array element by element.
                ids = torch.frombuffer(ids, dtype=torch.int64)
            else:
                ids = torch.tensor(ids, dtype=torch.int64)
            # Multimodal pad ids are hashes outside the vocabulary: store -1, which
            # never matches a token and is never proposed.
            ids = ids.masked_fill((ids < 0) | (ids >= self.vocab_size), -1)
            pinned = torch.empty(length, dtype=torch.int32, pin_memory=True)
            pinned.copy_(ids)
            self.history[slot, :length].copy_(pinned, non_blocking=True)
            self.valid[slot].fill_(length)

    def propose(self, slots, prefix_lens, anchors, draft_tokens) -> None:
        """Replace ``draft_tokens[row, 1:]`` where the lookup match is long enough."""
        rows = draft_tokens.shape[0]
        chunks = triton.cdiv(self.width, _SCAN_BLOCK)
        scores = torch.empty(
            (rows, chunks), device=draft_tokens.device, dtype=torch.int64
        )
        anchor_stride = anchors.stride(0)
        _scan_kernel[(rows, chunks)](
            self.history,
            self.valid,
            slots,
            prefix_lens,
            anchors,
            scores,
            self.width,
            chunks,
            _SCAN_BLOCK,
            _MAX_MATCH,
            anchor_stride,
            num_warps=4,
        )
        _choose_kernel[(rows,)](
            self.history,
            slots,
            prefix_lens,
            anchors,
            scores,
            draft_tokens,
            self.width,
            chunks,
            triton.next_power_of_2(chunks),
            draft_tokens.stride(0),
            self.min_match,
            anchor_stride,
            draft_tokens.shape[1],
            triton.next_power_of_2(draft_tokens.shape[1]),
        )

    def commit(self, slots, prefix_lens, candidates, accept_lens, bonus) -> None:
        _commit_kernel[(candidates.shape[0],)](
            self.history,
            self.valid,
            slots,
            prefix_lens,
            candidates,
            accept_lens,
            bonus,
            self.width,
            candidates.stride(0),
            # The anchor, every accepted draft token and the bonus token.
            triton.next_power_of_2(candidates.shape[1] + 1),
        )
