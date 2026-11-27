"""Prompt-lookup drafting alongside DFlash, for greedy batches.

Each step, every request's DFlash draft chain may be swapped for a prompt-lookup chain: the
tokens that followed the longest earlier occurrence of the request's latest tokens in its own
conversation. Verify is greedy-exact, so the committed tokens are the target's argmax either
way; only the number of correct drafts per step changes.

Which chain a request uses is decided on the GPU from per-request running estimates of each
source's correct drafts. Both are measured every step: the chosen chain's count exactly, the
other's from the target's argmax up to the first rejected position. A count that reaches
that cut-off is only a lower bound, so it may raise an estimate but never lower it; the
choice adapts without a host sync.

All state is on the GPU. `history[slot, p]` is the token at position p of the request in
req-pool slot `slot`; positions below the current block's start are committed tokens.
"""

import torch
import triton
import triton.language as tl

# Longest suffix compared when looking a request's latest tokens up in its history.
MAX_MATCH = 6
# Candidate positions per search program.
SEARCH_CHUNK = 1024
# A prompt-lookup chain must be expected to beat DFlash's by this many drafts. Chosen from a
# simulation on source code; the loss on text with no repeats stayed under 1% on average.
SWITCH_MARGIN = 0.0
# Below this match length, a request's own lookup record is ignored: short matches (as right
# after an edit) are judged by the shared prior for their length.
LONG_MATCH = 3
# Arbitrary EMA weights for the per-request and per-match-length estimates.
REQ_DECAY = 0.8
MATCH_DECAY = 0.9
# Correct drafts assumed for a new request's DFlash chains (DFlash drafts 7 per step).
INITIAL_DFLASH_ESTIMATE = 3.0

_PACK_SHIFT = 40


@triton.jit
def _search_kernel(
    history_ptr,
    history_stride,
    slots_ptr,
    starts_ptr,
    last_ptr,
    last_stride,
    best_ptr,
    CHUNK: tl.constexpr,
    MAX_N: tl.constexpr,
    PACK_SHIFT: tl.constexpr,
):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    # The block's first token sits at position `cur`; it is not in history yet.
    cur = tl.load(starts_ptr + row).to(tl.int64)
    lo = chunk.to(tl.int64) * CHUNK
    if lo >= cur:
        return
    slot = tl.load(slots_ptr + row).to(tl.int64)
    base = history_ptr + slot * history_stride
    last = tl.load(last_ptr + row * last_stride)
    # j: a candidate earlier position whose token matches `last`; m: the match length
    # going backwards from (j, cur).
    j = lo + tl.arange(0, CHUNK)
    alive = j < cur
    m = tl.zeros([CHUNK], dtype=tl.int64)
    for k in tl.static_range(MAX_N):
        if k == 0:
            q = last
        else:
            q = tl.load(base + cur - k, mask=cur - k >= 0, other=-1)
        ok = alive & (j - k >= 0) & (cur - k >= 0)
        h = tl.load(base + j - k, mask=ok, other=-2)
        alive = ok & (h == q)
        m += alive.to(tl.int64)
    # Longest match first, latest position on ties.
    packed = tl.where(m > 0, (m << PACK_SHIFT) + j, 0)
    tl.atomic_max(best_ptr + row, tl.max(packed, axis=0))


@triton.jit
def _finalize_kernel(
    history_ptr,
    history_stride,
    slots_ptr,
    starts_ptr,
    draft_ptr,
    draft_stride,
    best_ptr,
    lookup_ptr,
    dflash_ptr,
    match_len_ptr,
    use_lookup_ptr,
    match_score_ptr,
    lookup_score_ptr,
    dflash_score_ptr,
    min_match,
    margin,
    BLOCK: tl.constexpr,
    PACK_SHIFT: tl.constexpr,
    LONG: tl.constexpr,
):
    row = tl.program_id(0)
    cur = tl.load(starts_ptr + row).to(tl.int64)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    base = history_ptr + slot * history_stride
    best = tl.load(best_ptr + row)
    m = best >> PACK_SHIFT
    j = best & ((1 << PACK_SHIFT) - 1)
    has = m > 0
    period = tl.where(has, cur - j, 1)
    k = tl.arange(0, BLOCK)
    draft_mask = (k >= 1) & (k < BLOCK)
    last = tl.load(draft_ptr + row * draft_stride)
    # Continue after the match; a match running into the present repeats its period.
    idx = j + 1 + ((k - 1) % period)
    lookup = tl.load(base + idx, mask=draft_mask & has & (idx < cur), other=0)
    lookup = tl.where(has & (idx == cur), last, lookup)
    dflash = tl.load(draft_ptr + row * draft_stride + k, mask=draft_mask, other=0)

    m_bucket = tl.minimum(m, 15).to(tl.int32)
    # A request's own lookup estimate for long matches once it has one (-1 before), else the
    # prior by match length.
    lookup_score = tl.load(lookup_score_ptr + slot)
    lookup_est = tl.where((lookup_score >= 0) & (m_bucket >= LONG), lookup_score,
                          tl.load(match_score_ptr + m_bucket))
    dflash_score = tl.load(dflash_score_ptr + slot)
    use = has & (m >= min_match) & (lookup_est > dflash_score + margin)

    chosen = tl.where(use, lookup, dflash)
    tl.store(draft_ptr + row * draft_stride + k, chosen, mask=draft_mask)
    tl.store(lookup_ptr + row * BLOCK + k, lookup, mask=draft_mask)
    tl.store(dflash_ptr + row * BLOCK + k, dflash, mask=draft_mask)
    tl.store(match_len_ptr + row, tl.where(has, m_bucket, 0))
    tl.store(use_lookup_ptr + row, use.to(tl.int32))


@triton.jit
def _ema_update(old, x, cap, decay):
    """EMA step for a measured count x of correct drafts. x == cap means the measurement
    stopped at the first rejected position of the chosen chain: a lower bound, so it only
    raises the estimate."""
    exact = decay * old + (1.0 - decay) * x
    return tl.where(x < cap, exact, tl.maximum(old, exact))


@triton.jit
def _observe_kernel(
    target_predict_ptr,
    target_stride,
    num_correct_ptr,
    lookup_ptr,
    dflash_ptr,
    slots_ptr,
    match_len_ptr,
    use_lookup_ptr,
    lookup_correct_ptr,
    lookup_score_ptr,
    dflash_score_ptr,
    req_decay,
    BLOCK: tl.constexpr,
    LONG: tl.constexpr,
):
    row = tl.program_id(0)
    k = tl.arange(0, BLOCK)
    draft_mask = (k >= 1) & (k < BLOCK)
    num_correct = tl.load(num_correct_ptr + row).to(tl.int32)
    # Draft k (1-based) is checked against the target's prediction after position k - 1.
    target = tl.load(target_predict_ptr + row * target_stride + k - 1, mask=draft_mask, other=-1)
    # Target predictions past the first rejected draft follow a wrong prefix; cap there.
    known = k <= num_correct + 1
    lookup = tl.load(lookup_ptr + row * BLOCK + k, mask=draft_mask, other=-3)
    dflash = tl.load(dflash_ptr + row * BLOCK + k, mask=draft_mask, other=-3)
    lookup_prefix = tl.cumprod((~draft_mask | (known & (lookup == target))).to(tl.int32), axis=0)
    dflash_prefix = tl.cumprod((~draft_mask | (known & (dflash == target))).to(tl.int32), axis=0)
    lookup_correct = tl.sum(tl.where(draft_mask, lookup_prefix, 0), axis=0).to(tl.float32)
    dflash_correct = tl.sum(tl.where(draft_mask, dflash_prefix, 0), axis=0).to(tl.float32)
    tl.store(lookup_correct_ptr + row, lookup_correct)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    used_lookup = tl.load(use_lookup_ptr + row) != 0
    long_match = tl.load(match_len_ptr + row) >= LONG
    # The chosen chain's count is exact (below the cap); the other's may hit the cap.
    cap = (num_correct + 1).to(tl.float32)
    old_d = tl.load(dflash_score_ptr + slot)
    tl.store(dflash_score_ptr + slot, _ema_update(old_d, dflash_correct, tl.where(used_lookup, cap, cap + 1.0), req_decay))
    old_l = tl.load(lookup_score_ptr + slot)
    new_l = _ema_update(tl.where(old_l >= 0, old_l, lookup_correct), lookup_correct,
                        tl.where(used_lookup, cap + 1.0, cap), req_decay)
    tl.store(lookup_score_ptr + slot, tl.where(long_match, new_l, old_l))


@triton.jit
def _record_block_kernel(history_ptr, history_stride, slots_ptr, starts_ptr, draft_ptr, draft_stride,
                         BLOCK: tl.constexpr):
    row = tl.program_id(0)
    k = tl.arange(0, BLOCK)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    cur = tl.load(starts_ptr + row).to(tl.int64)
    tl.store(history_ptr + slot * history_stride + cur + k, tl.load(draft_ptr + row * draft_stride + k))


class DFlashPromptLookup:
    """Per-request token history and adaptive DFlash / prompt-lookup chain choice."""

    def __init__(self, *, num_slots: int, max_context_len: int, block_size: int, device):
        self._block_size = block_size
        self._device = device
        self._history = torch.zeros(
            (num_slots, max_context_len + 2 * block_size), dtype=torch.int32, device=device
        )
        self._num_chunks = triton.cdiv(self._history.shape[1], SEARCH_CHUNK)
        self._dflash_score = torch.full(
            (num_slots,), INITIAL_DFLASH_ESTIMATE, dtype=torch.float32, device=device
        )
        # Per-request lookup estimate; -1 until the request has had a match.
        self._lookup_score = torch.full((num_slots,), -1.0, dtype=torch.float32, device=device)
        # Prior for requests without one: expected correct lookup drafts by match length.
        self._match_score = torch.zeros((16,), dtype=torch.float32, device=device)
        self._buffers_bs = 0
        self._last_bs = None

    def record_prompts(self, *, slots: list, tokens: list) -> None:
        """Copy each prefilled request's tokens so far into its history row (one async copy)."""
        rows = [(slot, toks) for slot, toks in zip(slots, tokens) if len(toks) > 0]
        if not rows:
            return
        flat = torch.cat([torch.frombuffer(toks, dtype=torch.int64) for _, toks in rows]).to(torch.int32)
        lens = torch.tensor([len(toks) for _, toks in rows], dtype=torch.int64)
        row_slots = torch.tensor([slot for slot, _ in rows], dtype=torch.int64)
        dev = self._device
        flat_d = flat.pin_memory().to(dev, non_blocking=True)
        lens_d = lens.pin_memory().to(dev, non_blocking=True)
        slots_d = row_slots.pin_memory().to(dev, non_blocking=True)
        row_idx = torch.repeat_interleave(slots_d, lens_d, output_size=flat.numel())
        starts = torch.cumsum(lens_d, 0) - lens_d
        col_idx = torch.arange(flat.numel(), device=dev) - torch.repeat_interleave(starts, lens_d, output_size=flat.numel())
        self._history.index_put_((row_idx, col_idx), flat_d)
        self._dflash_score.index_fill_(0, slots_d, INITIAL_DFLASH_ESTIMATE)
        self._lookup_score.index_fill_(0, slots_d, -1.0)

    def record_block(self, *, draft_tokens: torch.Tensor, slots: torch.Tensor, starts: torch.Tensor) -> None:
        """Write each row's final [bs, block] chain at its block start. Accepted drafts equal
        committed tokens, so this keeps every position below the next block's start correct."""
        _record_block_kernel[(draft_tokens.shape[0],)](
            self._history, self._history.stride(0), slots, starts, draft_tokens, draft_tokens.stride(0),
            BLOCK=self._block_size,
        )

    def _ensure_buffers(self, bs: int) -> None:
        if bs <= self._buffers_bs:
            return
        cap = max(bs, 2 * self._buffers_bs, 32)
        dev = self._device
        self._best = torch.zeros((cap,), dtype=torch.int64, device=dev)
        self._lookup = torch.zeros((cap, self._block_size), dtype=torch.int64, device=dev)
        self._dflash = torch.zeros((cap, self._block_size), dtype=torch.int64, device=dev)
        self._match_len = torch.zeros((cap,), dtype=torch.int32, device=dev)
        self._use_lookup = torch.zeros((cap,), dtype=torch.int32, device=dev)
        self._lookup_correct = torch.zeros((cap,), dtype=torch.float32, device=dev)
        self._buffers_bs = cap

    def propose(self, *, draft_tokens: torch.Tensor, slots: torch.Tensor, starts: torch.Tensor) -> None:
        """Rewrite rows of `draft_tokens` [bs, block] in place where prompt lookup is expected
        to beat DFlash; `starts` [bs] is each block's first position."""
        bs = draft_tokens.shape[0]
        self._ensure_buffers(bs)
        best = self._best[:bs]
        best.zero_()
        _search_kernel[(bs, self._num_chunks)](
            self._history, self._history.stride(0), slots, starts, draft_tokens, draft_tokens.stride(0), best,
            CHUNK=SEARCH_CHUNK, MAX_N=MAX_MATCH, PACK_SHIFT=_PACK_SHIFT,
        )
        _finalize_kernel[(bs,)](
            self._history, self._history.stride(0), slots, starts, draft_tokens, draft_tokens.stride(0), best,
            self._lookup, self._dflash, self._match_len, self._use_lookup, self._match_score, self._lookup_score,
            self._dflash_score, 2, SWITCH_MARGIN, BLOCK=self._block_size, PACK_SHIFT=_PACK_SHIFT, LONG=LONG_MATCH,
        )
        self._last_bs = bs

    def observe(self, *, target_predict: torch.Tensor, num_correct_drafts: torch.Tensor, slots: torch.Tensor) -> None:
        """Update the estimates from this step's verify; call after propose()."""
        bs = self._last_bs
        if bs is None:
            return
        self._last_bs = None
        target_predict = target_predict.view(bs, self._block_size)
        _observe_kernel[(bs,)](
            target_predict, target_predict.stride(0), num_correct_drafts, self._lookup, self._dflash, slots,
            self._match_len, self._use_lookup, self._lookup_correct, self._lookup_score, self._dflash_score,
            REQ_DECAY, BLOCK=self._block_size, LONG=LONG_MATCH,
        )
        # Deterministic per-bucket mean (no atomics), so every TP rank makes the same choice.
        m = self._match_len[:bs].long()
        onehot = (m[:, None] == torch.arange(16, device=m.device)[None, :]) & (m[:, None] > 0)
        weights = onehot.to(torch.float32)
        counts = weights.sum(0)
        sums = (weights * self._lookup_correct[:bs, None]).sum(0)
        updated = MATCH_DECAY * self._match_score + (1.0 - MATCH_DECAY) * sums / counts.clamp(min=1.0)
        self._match_score.copy_(torch.where(counts > 0, updated, self._match_score))
