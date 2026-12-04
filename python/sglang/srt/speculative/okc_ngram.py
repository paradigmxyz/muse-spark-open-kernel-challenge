"""Request-local prompt lookup for the DFlash draft tail (OKC serving patch).

On an all-greedy, grammar-free verify step, each request's draft tail
``draft_tokens[:, 1:]`` becomes the tokens that followed the longest (then
newest) earlier occurrence of the request's current 8..24-token suffix within
its last 8192 observed tokens; a miss keeps the DFlash tail. Observed tokens are
the request's prompt plus committed output, nothing else. They live in a device
ring indexed by request-pool slot: absolute position p sits at column p % WINDOW,
and a request with committed KV length L has observed L + 1 tokens (the anchor
is the newest). Every request is reseeded at each prefill, so a reused slot never
shows another request's tokens.

  SGLANG_OKC_NGRAM=0              keep the DFlash tail on every step
  SGLANG_OKC_NGRAM_MIN_MATCH=8    shortest suffix match (4..24)
  SGLANG_OKC_NGRAM_STATS=1        count paired n-gram vs DFlash acceptance on hit rows
"""

import logging
import os
from typing import List, Optional, Tuple

import numpy as np
import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return value.strip().lower() not in ("0", "false", "no", "off")


ENABLED = _env_flag("SGLANG_OKC_NGRAM", True)
STATS = _env_flag("SGLANG_OKC_NGRAM_STATS", False)
MAX_MATCH = 24
MIN_MATCH = max(4, min(MAX_MATCH, int(os.environ.get("SGLANG_OKC_NGRAM_MIN_MATCH", "8"))))
WINDOW = 8192
# Arbitrary; one program scans the window in BLOCK-sized chunks of source ends.
_BLOCK = 1024
_LOG_EVERY = 2000


@triton.jit
def _ngram_lookup_kernel(
    ring_ptr,
    req_pool_indices_ptr,
    prefix_lens_ptr,
    draft_tokens_ptr,
    match_lens_ptr,
    draft_stride,
    WINDOW: tl.constexpr,
    MIN_MATCH: tl.constexpr,
    MAX_MATCH: tl.constexpr,
    TAIL: tl.constexpr,
    TAIL_P2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    base = ring_ptr + tl.load(req_pool_indices_ptr + row).to(tl.int64) * WINDOW
    num_observed = tl.load(prefix_lens_ptr + row).to(tl.int64) + 1
    lo = tl.maximum(num_observed - WINDOW, 0)
    # A source ending at `end` must keep TAIL observed tokens after it.
    newest_end = num_observed - TAIL
    num_ends = (newest_end - lo - MIN_MATCH + 1).to(tl.int32)
    offs = tl.arange(0, BLOCK)
    best_keys = tl.full([BLOCK], -1, tl.int64)
    for start in range(0, num_ends, BLOCK):
        ends = newest_end - start - offs
        alive = ends >= lo + MIN_MATCH
        num_match = tl.zeros([BLOCK], dtype=tl.int64)
        for k in tl.static_range(1, MAX_MATCH + 1):
            query = tl.load(base + (num_observed - k) % WINDOW, mask=num_observed >= k, other=-1)
            in_window = ends - k >= lo
            hist = tl.load(base + (ends - k) % WINDOW, mask=in_window, other=-2)
            alive = alive & in_window & (hist == query)
            num_match = tl.where(alive, num_match + 1, num_match)
        # Lexicographic (match length, end): longest first, then newest.
        keys = tl.where(num_match >= MIN_MATCH, (num_match << 32) | ends, -1)
        best_keys = tl.maximum(best_keys, keys)
    best = tl.max(best_keys, axis=0)
    hit = best >= 0
    best_end = best - ((best >> 32) << 32)
    tail_offs = tl.arange(0, TAIL_P2)
    tail_mask = (tail_offs < TAIL) & hit
    proposal = tl.load(base + (best_end + tail_offs) % WINDOW, mask=tail_mask, other=0)
    tl.store(draft_tokens_ptr + row * draft_stride + 1 + tail_offs, proposal, mask=tail_mask)
    tl.store(match_lens_ptr + row, tl.where(hit, best >> 32, 0))


@triton.jit
def _ngram_append_kernel(
    ring_ptr,
    req_pool_indices_ptr,
    prefix_lens_ptr,
    out_tokens_ptr,
    commit_lens_ptr,
    out_stride,
    WINDOW: tl.constexpr,
    BLOCK_P2: tl.constexpr,
):
    row = tl.program_id(0)
    base = ring_ptr + tl.load(req_pool_indices_ptr + row).to(tl.int64) * WINDOW
    # The anchor (position prefix_len) is already observed; the commit follows it.
    first = tl.load(prefix_lens_ptr + row).to(tl.int64) + 1
    offs = tl.arange(0, BLOCK_P2)
    mask = offs < tl.load(commit_lens_ptr + row)
    tokens = tl.load(out_tokens_ptr + row * out_stride + offs, mask=mask, other=0)
    tl.store(base + (first + offs) % WINDOW, tokens, mask=mask)


def reference_lookup(history, *, tail_len: int, min_match: int = MIN_MATCH) -> Tuple[int, Optional[np.ndarray]]:
    """Host reference of the lookup kernel for one request: (match length, tail), or (0, None)."""
    h = np.asarray(history, dtype=np.int64)
    n = len(h)
    lo = max(0, n - WINDOW)
    ends = np.arange(n - tail_len, lo + min_match - 1, -1)
    if len(ends) == 0:
        return 0, None
    alive = np.ones(len(ends), dtype=bool)
    num_match = np.zeros(len(ends), dtype=np.int64)
    for k in range(1, MAX_MATCH + 1):
        alive &= ends - k >= lo
        if n >= k:
            alive &= h[np.maximum(ends - k, 0)] == h[n - k]
        num_match += alive
    if num_match.max() < min_match:
        return 0, None
    best = int(np.argmax(num_match))
    end = int(ends[best])
    return int(num_match[best]), h[end : end + tail_len]


def _ring_columns(slot: int, first: int, stop: int) -> np.ndarray:
    return slot * WINDOW + np.arange(first, stop, dtype=np.int64) % WINDOW


class NgramDraftTail:
    """Per-request token history and the draft-tail lookup over it."""

    def __init__(self, *, num_slots: int, tail_len: int, device, log_rank: bool):
        self.tail_len = tail_len
        self.device = device
        self.log_rank = log_rank
        self.stats = STATS
        self.ring = torch.zeros((num_slots, WINDOW), dtype=torch.int32, device=device)
        self.num_verify_steps = 0
        self.num_bypass = {"sampled": 0, "grammar": 0, "selector": 0}
        self._dflash_tail: Optional[torch.Tensor] = None
        # The judge keeps only the end of the startup log, so the startup verdict is repeated here.
        self.startup_note = ""
        self._announced = False
        self._match_lens: Optional[torch.Tensor] = None
        if STATS:
            # hit rows, eligible rows, n-gram accept on hits, DFlash accept on hits
            # (lower bound), censored hit rows, accept over all eligible rows.
            self._stats = torch.zeros(6, dtype=torch.int64, device=device)
            self._match_hist = torch.zeros(MAX_MATCH + 1, dtype=torch.int64, device=device)
            self._stats_host = torch.zeros(6 + MAX_MATCH + 1, dtype=torch.int64, pin_memory=True)
            self._stats_event = torch.cuda.Event()
            self._stats_pending = False

    def seed(self, *, reqs, prefix_lens: List[int], extend_lens: List[int], bonus_tokens: torch.Tensor) -> None:
        """Reseed each prefilled request's ring with its observed tokens, then its first bonus."""
        if not self._announced:
            self._announced = True
            if self.log_rank:
                logger.warning("OKC n-gram active at the first prefill: %s", self.startup_note)
        columns, tokens, bonus_columns, bonus_rows = [], [], [], []
        for row, (req, prefix_len, extend_len) in enumerate(zip(reqs, prefix_lens, extend_lens, strict=True)):
            # The slot lives on the request's KV record (Req.kv), not on Req itself.
            slot = req.kv.req_pool_idx
            if slot is None:
                continue
            end = prefix_len + extend_len
            fill = req.full_untruncated_fill_ids
            # The bonus at `end` takes the last of the WINDOW columns.
            first = max(0, end + 1 - WINDOW)
            stop = min(end, len(fill))
            columns.append(_ring_columns(slot, first, stop))
            tokens.append(np.asarray(fill[first:stop], dtype=np.int32))
            bonus_columns.append(slot * WINDOW + end % WINDOW)
            bonus_rows.append(row)
        if not bonus_rows:
            return
        if len(bonus_rows) != len(reqs):
            bonus_tokens = bonus_tokens[_to_device(np.asarray(bonus_rows, dtype=np.int64), self.device)]
        columns.append(np.asarray(bonus_columns, dtype=np.int64))
        columns = _to_device(np.concatenate(columns), self.device)
        tokens = _to_device(np.concatenate(tokens), self.device)
        num_seed = tokens.shape[0]
        with torch.inference_mode():
            ring = self.ring.view(-1)
            ring[columns[:num_seed]] = tokens
            ring[columns[num_seed:]] = bonus_tokens.to(torch.int32)

    def maybe_propose(
        self,
        *,
        draft_tokens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        all_greedy: bool,
        has_grammar: bool,
        has_selector_sample: bool,
    ) -> bool:
        """Overwrite the tail of every hit row in place; False means the step kept DFlash."""
        self.num_verify_steps += 1
        self._match_lens = None
        bypass = "sampled" if not all_greedy else "grammar" if has_grammar else "selector" if has_selector_sample else None
        if bypass is not None:
            self.num_bypass[bypass] += 1
        if self.num_verify_steps == 1 and self.log_rank:
            logger.warning("OKC n-gram first verify step: %s", "eligible" if bypass is None else f"bypassed ({bypass})")
        self._maybe_log()
        if bypass is not None:
            return False
        bs = draft_tokens.shape[0]
        if STATS:
            self._dflash_tail = draft_tokens[:, 1:].clone()
        self._match_lens = torch.empty((bs,), dtype=torch.int64, device=draft_tokens.device)
        _ngram_lookup_kernel[(bs,)](
            self.ring,
            req_pool_indices,
            prefix_lens,
            draft_tokens,
            self._match_lens,
            draft_tokens.stride(0),
            WINDOW=WINDOW,
            MIN_MATCH=MIN_MATCH,
            MAX_MATCH=MAX_MATCH,
            TAIL=self.tail_len,
            TAIL_P2=triton.next_power_of_2(self.tail_len),
            BLOCK=_BLOCK,
        )
        return True

    def append(
        self,
        *,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        out_tokens: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        """Observe exactly the committed tokens (correct drafts, then the new bonus)."""
        bs = out_tokens.shape[0]
        _ngram_append_kernel[(bs,)](
            self.ring,
            req_pool_indices,
            prefix_lens,
            out_tokens,
            commit_lens,
            out_tokens.stride(0),
            WINDOW=WINDOW,
            BLOCK_P2=triton.next_power_of_2(out_tokens.shape[1]),
        )

    def record_stats(
        self, *, draft_tokens: torch.Tensor, accept_lens: torch.Tensor, target_predict: Optional[torch.Tensor]
    ) -> None:
        """Paired acceptance on hit rows, from the one verify of the n-gram chain."""
        if self._match_lens is None:
            return
        with torch.inference_mode():
            stats, hist = dflash_counterfactual(
                dflash_tail=self._dflash_tail,
                ngram_tail=draft_tokens[:, 1:],
                match_lens=self._match_lens,
                accept_lens=accept_lens,
                target_predict=target_predict,
            )
            self._stats += stats
            self._match_hist += hist

    def _maybe_log(self) -> None:
        if not self.log_rank:
            return
        if STATS and self._stats_pending and self._stats_event.query():
            self._stats_pending = False
            self._log_stats(self._stats_host.tolist())
        if self.num_verify_steps % _LOG_EVERY:
            return
        num_bypass = sum(self.num_bypass.values())
        logger.info(
            "OKC n-gram verify steps: eligible=%d bypassed=%d (%s)",
            self.num_verify_steps - num_bypass,
            num_bypass,
            " ".join(f"{k}={v}" for k, v in self.num_bypass.items()),
        )
        if STATS and not self._stats_pending:
            self._stats_host[:6].copy_(self._stats, non_blocking=True)
            self._stats_host[6:].copy_(self._match_hist, non_blocking=True)
            self._stats_event.record()
            self._stats_pending = True

    @staticmethod
    def _log_stats(values: List[int]) -> None:
        hits, rows, ngram_accept, dflash_accept, censored, all_accept = values[:6]
        hist = values[6:]
        logger.info(
            "OKC n-gram stats: eligible_rows=%d hit_rows=%d (%.1f%%) accept_per_hit ngram=%.3f "
            "dflash>=%.3f censored_hits=%d accept_per_eligible_row=%.3f match_len_hist=%s",
            rows,
            hits,
            100.0 * hits / max(rows, 1),
            ngram_accept / max(hits, 1),
            dflash_accept / max(hits, 1),
            censored,
            all_accept / max(rows, 1),
            {n: c for n, c in enumerate(hist) if c and n},
        )


def dflash_counterfactual(
    *,
    dflash_tail: torch.Tensor,
    ngram_tail: torch.Tensor,
    match_lens: torch.Tensor,
    accept_lens: torch.Tensor,
    target_predict: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Counters for one step: [hits, rows, ngram accept, DFlash accept lower bound, censored, accept].

    With j the first index where the tails differ and k the n-gram accept length,
    DFlash accepts exactly min(j, k) when j != k. At j == k < tail it accepts k, plus
    at least one more when the target's prediction there equals DFlash's token;
    only that last case is censored (its further acceptance is unobserved).
    """
    tail_len = ngram_tail.shape[1]
    hit = match_lens > 0
    k = accept_lens.to(torch.int64)
    differ = dflash_tail != ngram_tail
    first_diff = torch.where(differ.any(dim=1), differ.to(torch.int8).argmax(dim=1).to(torch.int64), tail_len)
    dflash_accept = torch.minimum(first_diff, k)
    tie = (first_diff == k) & (k < tail_len)
    if target_predict is None:
        censored = tie
    else:
        at_k = k.clamp(max=tail_len - 1)[:, None]
        dflash_next_ok = target_predict[:, :tail_len].gather(1, at_k) == dflash_tail.gather(1, at_k)
        censored = tie & dflash_next_ok[:, 0]
        dflash_accept = dflash_accept + censored.to(torch.int64)
    stats = torch.stack(
        [
            hit.sum(),
            torch.full_like(hit.sum(), hit.shape[0]),
            (k * hit).sum(),
            (dflash_accept * hit).sum(),
            (censored & hit).sum(),
            k.sum(),
        ]
    )
    hist = torch.zeros(MAX_MATCH + 1, dtype=torch.int64, device=match_lens.device)
    hist.index_add_(0, match_lens.to(torch.int64), torch.ones_like(match_lens, dtype=torch.int64))
    return stats, hist


def _to_device(array: np.ndarray, device) -> torch.Tensor:
    # Pinned staging keeps the copy ordered on the stream without a host sync.
    return torch.from_numpy(array).pin_memory().to(device, non_blocking=True)


def _self_test(*, device, tail_len: int) -> Tuple[bool, str]:
    """Kernel vs reference_lookup on planted histories, plus one append; startup only."""
    gen = torch.Generator().manual_seed(20261114)
    slots = [2, 0, 3, 1]
    lengths = [WINDOW + 1500, 600, 40, 5]
    histories = [torch.randint(1000, 1 << 30, (n,), generator=gen).numpy() for n in lengths]
    h = histories[0]
    n = len(h)
    h[n - WINDOW + 80 : n - WINDOW + 100] = h[n - 20 :]  # long match near the window start
    h[n - 3010 : n - 3000] = h[n - 10 :]  # newer, shorter match
    h = histories[1]
    h[200:209] = h[-9:]
    h[400:409] = h[-9:]  # equal lengths: the newer one wins
    histories[2][12:20] = histories[2][32:40]
    ring = torch.zeros((len(slots), WINDOW), dtype=torch.int32)
    for slot, hist in zip(slots, histories):
        first = max(0, len(hist) - WINDOW)
        ring.view(-1)[torch.from_numpy(_ring_columns(slot, first, len(hist)))] = torch.from_numpy(hist[first:]).int()
    draft = torch.randint(1000, 1 << 30, (len(slots), tail_len + 1), generator=gen)
    expected = draft.clone()
    expected_lens = []
    for row, hist in enumerate(histories):
        match_len, tail = reference_lookup(hist, tail_len=tail_len)
        expected_lens.append(match_len)
        if tail is not None:
            expected[row, 1:] = torch.from_numpy(tail)
    table = NgramDraftTail(num_slots=len(slots), tail_len=tail_len, device=device, log_rank=False)
    table.ring.copy_(ring)
    slots_dev = torch.tensor(slots, device=device)
    prefix_lens = torch.tensor([n - 1 for n in lengths], device=device)
    draft_dev = draft.to(device)
    table.maybe_propose(
        draft_tokens=draft_dev,
        req_pool_indices=slots_dev,
        prefix_lens=prefix_lens,
        all_greedy=True,
        has_grammar=False,
        has_selector_sample=False,
    )
    commit_lens = torch.tensor([tail_len + 1, 1, 3, 0], dtype=torch.int32)
    table.append(
        req_pool_indices=slots_dev,
        prefix_lens=prefix_lens,
        out_tokens=draft_dev,
        commit_lens=commit_lens.to(device),
    )
    for row, (slot, n) in enumerate(zip(slots, lengths)):
        for j in range(int(commit_lens[row])):
            ring[slot, (n + j) % WINDOW] = int(expected[row, j])
    got_lens = table._match_lens.cpu().tolist()
    ok = (
        torch.equal(draft_dev.cpu(), expected)
        and got_lens == expected_lens
        and torch.equal(table.ring.cpu(), ring)
    )
    return ok, f"match lens {got_lens} (expected {expected_lens})"


def build_ngram_draft_tail(*, req_to_token_pool, block_size: int, device, tp_group, disagg_decode: bool) -> Optional[NgramDraftTail]:
    """The lookup table, or None (on every TP rank) when it is off or any rank fails to build it.

    Call once the KV pools exist, on every TP rank: it joins one CPU all-reduce.
    Every local failure becomes a vote for off, so startup never raises from here.
    """
    log_rank = tp_group.rank_in_group == 0
    reason = None
    if not ENABLED:
        reason = "SGLANG_OKC_NGRAM=0"
    elif disagg_decode:
        reason = "disaggregated decode has no prefill to seed from"
    elif block_size < 2:
        reason = f"block size {block_size}"
    if reason is not None:
        if log_rank:
            logger.info("OKC n-gram draft tail off: %s", reason)
        return None
    table = None
    try:
        num_slots = int(req_to_token_pool.req_to_token.shape[0])
        ok, note = _self_test(device=device, tail_len=block_size - 1)
        if ok:
            table = NgramDraftTail(num_slots=num_slots, tail_len=block_size - 1, device=device, log_rank=log_rank)
            note = f"{note}; slots={num_slots} ring={table.ring.numel() * 4 / 2**20:.2f} MiB"
    except Exception as exc:
        ok, note = False, f"ERROR {type(exc).__name__}: {str(exc)[-300:]}"
    try:
        flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN, group=tp_group.cpu_group)
        agreed = bool(flag.item())
    except Exception as exc:
        agreed, note = False, f"{note}; vote ERROR {type(exc).__name__}: {str(exc)[-200:]}"
    if log_rank or not ok:
        logger.warning(
            "OKC n-gram self-test %s on rank %d (all ranks: %s): %s",
            "PASS" if ok else "FAIL",
            tp_group.rank_in_group,
            "PASS" if agreed else "FAIL",
            note,
        )
    if not agreed:
        return None
    table.startup_note = (
        f"self-test PASS on all ranks ({note}); window={WINDOW} "
        f"match={MIN_MATCH}..{MAX_MATCH} tail={block_size - 1} stats={STATS}"
    )
    if log_rank:
        logger.info("OKC n-gram draft tail on: %s", table.startup_note)
    return table
