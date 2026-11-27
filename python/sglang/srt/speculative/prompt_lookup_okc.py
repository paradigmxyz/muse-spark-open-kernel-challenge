"""Prompt-lookup candidate drafting for DFlash (Open Kernel Challenge, lane dec).

Why this is exact
-----------------
DFlash's verifier is target-only: the greedy rule accepts only the leading run where a candidate token
equals the target's own argmax (`compute_dflash_correct_drafts_and_bonus`), and the sampling rule runs
`tree_speculative_sampling_target_only` with `draft_probs = 0`, i.e. the proposal is a point mass and the
accepted/bonus tokens follow the target distribution regardless of the tokens proposed. So substituting
different candidate tokens changes only the number of correct drafts, never the emitted sequence:
  - greedy: every committed token is the target argmax, so the stream is bit-identical to stock;
  - sampling: the output distribution is the target's; the realised draw differs as stock's own does.
This module only chooses which candidates the unchanged verifier sees, and it takes them from the
request's own tokens: the rules' "other drafting may only use the requests themselves: prompt lookup and
n-grams from the conversation". DFlash itself is untouched and still runs every step. Substitution is
applied to all-greedy batches only, so the stream stays the target's greedy stream; sampled batches keep
stock drafting.

The host history trails the device
----------------------------------
Under the overlap scheduler batch N+1 is launched before batch N's result is processed into
`req.output_ids`. At proposal time the host history is therefore missing exactly the tokens iteration N
committed (`lag`: 1..block_size of them, or two iterations' worth if the host trails further) and its
last token is not the block's first token (the previous bonus token, which only the device knows). Requiring "the history ends with the bonus token" fails on
nearly every row in that state, so the gate compensates for the lag instead, with no sync and no device
history:

  * the host searches its (stale) history and returns the continuation of the earlier occurrence, long
    enough to cover the lag: `MAX_LAG + block_size - 1` tokens;
  * the block's bonus token sits at 0-based index `prefix_len` (= `batch.seq_lens`), so the committed
    length including it is `prefix_len + 1` and `lag = prefix_len + 1 - history_len`;
  * the proposal is the continuation shifted by `lag`. It is anchored when the continuation's token at
    the bonus token's index (`tokens[lag - 1]`) equals the real bonus token; for `lag == 0` the history's
    last token must equal it. A wrong alignment only costs acceptance, never correctness.

Modes (`SGLANG_MUSE_OKC_DRAFT`, or `SGLANG_MUSE_OKC=0` to force everything off)
  off         nothing runs.
  log         the default until the day-1 numbers are in: propose exactly as `substitute` would, but do
              not touch the draft block; after the verify, compare the proposals against the target's
              argmax with the accept kernel's own rule and print the match rate, the lag histogram and
              the correct-drafts histograms. Zero behavioural change; it measures how often an anchored
              match exists, how well the target agrees with a copied span, and what the host-side
              bookkeeping costs, on the real traffic.
  substitute  the proposals replace `draft_tokens[:, 1:]` where the gates allow it and the backwards match
              is at least SUBSTITUTE_MIN_MATCH tokens; DFlash's own token is kept at positions the lookup has
              no token for. Stock DFlash already commits ~4.3 tokens per step on this workload, so a short
              match is weak evidence; the log's per-match-length table says where the lookup beats it.

Skipping the DFlash forward when the lookup is decisive is deliberately not implemented; the door is a
new mode string here and one branch in the worker.

Gates (both modes)
  * a 4-token n-gram hit in the request's own committed history, with a backwards match of >= 3 tokens;
  * the device-side bonus-token check above, so a history that is stale in any other way becomes "no
    proposal" instead of a wrong one;
  * no grammar batch, no selector / LiLiCorr sampling, and all-greedy batches only.
"""

from __future__ import annotations

import os
import time
from typing import Dict, List, Optional, Tuple

import torch

clock = time.perf_counter

_NGRAM = 4  # n-gram key length (indexed and queried)
_PROPOSE = 7  # draft_tokens[:, 1:] width (block_size - 1)
MAX_LAG = 16  # two iterations of commits (8 each): how far the host history may trail the device
_LAG_BINS = 18  # lag histogram: 0..16, then "negative or beyond"
_LOOKBACK = 8192  # tokens of committed history kept per request
_MIN_MATCH = 3  # context tokens that must agree before a proposal is made
_MATCH_CAP = 64  # backwards-match bound (cost, and beyond this the length is not interesting)
_PRINT_FIRST = 32  # statistics: the first print, in DFlash iterations (a check is only some 120 to 200 of them)
_PRINT_EVERY = 64  # ... and the iterations between the prints after it (cumulative lines, rank 0 only)
_DEFAULT_ON = True  # the default of SGLANG_MUSE_OKC when unset (serving/tools/okc_flip.py edits it)
DEFAULT_MODE = "off"  # the mode when SGLANG_MUSE_OKC_DRAFT is unset: off, log or substitute
SUBSTITUTE_MIN_MATCH = 12  # substitute mode: rows with a shorter backwards match keep DFlash's own block
_MATCH_EDGES = (6, 12, 24)  # the log's match-length buckets: 3-5, 6-11, 12-23, 24+


def enabled() -> bool:
    """The package kill switch, read the same way as in ``muse_spark_okc``."""
    raw = os.environ.get("SGLANG_MUSE_OKC")
    return _DEFAULT_ON if raw is None else raw.strip().lower() not in ("0", "", "false", "off", "no")


def mode() -> str:
    """The drafting mode: "off", "log" or "substitute" (DEFAULT_MODE unless SGLANG_MUSE_OKC_DRAFT says otherwise)."""
    if not enabled():
        return "off"
    raw = os.environ.get("SGLANG_MUSE_OKC_DRAFT")
    if raw is None:
        return DEFAULT_MODE
    v = raw.strip().lower()
    if v in ("0", "", "false", "off", "no"):
        return "off"
    if v in ("log", "counterfactual", "measure"):
        return "log"
    if v in ("substitute", "sub", "on", "1", "true"):
        return "substitute"
    return DEFAULT_MODE


class _ReqState:
    """One request's committed token history and the n-gram index over its recent window."""

    __slots__ = ("tokens", "grams", "dropped", "indexed", "seen_output_ct", "started")

    def __init__(self) -> None:
        self.tokens: List[int] = []
        self.grams: Dict[Tuple[int, int, int, int], int] = {}
        self.dropped = 0  # absolute index of tokens[0]
        self.indexed = 0  # local end index the index has been built up to
        self.seen_output_ct = 0  # output tokens already folded into `tokens`
        self.started = False

    @property
    def history_len(self) -> int:
        """Absolute number of committed tokens the host has seen (prompt + processed outputs)."""
        return self.dropped + len(self.tokens)

    def sync(self, origin_input_ids, output_ids) -> None:
        """Extend the history with whatever the request committed since the last call."""
        if self.started and len(output_ids) < self.seen_output_ct:
            self.__init__()  # the outputs shrank (a retract / restart): the index describes another history
        if not self.started:
            n = len(origin_input_ids)
            first = max(0, n - _LOOKBACK)
            self.tokens = [int(x) for x in origin_input_ids[first:]]
            self.dropped = first
            self.started = True
        m = len(output_ids)
        if m > self.seen_output_ct:
            self.tokens.extend(int(x) for x in output_ids[self.seen_output_ct : m])
            self.seen_output_ct = m
        if len(self.tokens) > 2 * _LOOKBACK:
            cut = len(self.tokens) - _LOOKBACK
            del self.tokens[:cut]
            self.dropped += cut
            self._rebuild()
        self._index()

    def _rebuild(self) -> None:
        self.grams.clear()
        t = self.tokens
        lo = self.dropped
        n = len(t)
        for i in range(3, n - _NGRAM):
            self.grams[(t[i - 3], t[i - 2], t[i - 1], t[i])] = lo + i
        self.indexed = max(0, n - _NGRAM)

    def _index(self) -> None:
        """Index the n-grams that end at least one token before the query window starts, so a query can
        never match its own suffix."""
        t = self.tokens
        lo = self.dropped
        n = len(t)
        i = max(3, self.indexed)
        while i < n - _NGRAM:
            self.grams[(t[i - 3], t[i - 2], t[i - 1], t[i])] = lo + i
            i += 1
        if n - _NGRAM > self.indexed:
            self.indexed = n - _NGRAM

    def propose(self, *, width: int) -> Optional[Tuple[int, List[int]]]:
        """(match length, up to `width` continuation tokens) from the most recent earlier occurrence
        of the last _NGRAM tokens, or None."""
        t = self.tokens
        n = len(t)
        if n < _NGRAM + 2:
            return None
        p_abs = self.grams.get((t[n - 4], t[n - 3], t[n - 2], t[n - 1]))
        if p_abs is None:
            return None
        p = p_abs - self.dropped
        if p < 0 or p >= n - _NGRAM:
            return None
        k = 0
        lim = min(n - 1, p + 1, _MATCH_CAP)
        while k < lim and t[p - k] == t[n - 1 - k]:
            k += 1
        if k < _MIN_MATCH:
            return None
        cand = t[p + 1 : p + 1 + width]
        if not cand:
            return None
        return k, cand


class HostProposals:
    """Per-batch proposal rows. `tokens` are the continuation of the earlier occurrence (starting right
    after the host history's last token), padded with -1 to ``width + MAX_LAG``; `last_tokens` is the
    history's last token (or -1), `history_lens` its absolute length (or -1), `num_candidates` the
    number of real candidate tokens, `match_lens` the backwards match length."""

    __slots__ = ("tokens", "last_tokens", "history_lens", "num_candidates", "match_lens")

    def __init__(self, *, tokens: List[List[int]], last_tokens: List[int], history_lens: List[int],
                 num_candidates: List[int], match_lens: List[int]):
        self.tokens = tokens
        self.last_tokens = last_tokens
        self.history_lens = history_lens
        self.num_candidates = num_candidates
        self.match_lens = match_lens

    def device_tensors(self, *, device) -> torch.Tensor:
        """One packed [bs, width + MAX_LAG + 4] int64 tensor: tokens, last token, history length, number
        of candidates, match length. On CUDA the copy goes from pinned memory without blocking: a
        pageable host-to-device copy synchronizes the stream, which would make the host wait for the
        previous (still running) iteration on every step."""
        rows = [
            list(self.tokens[i])
            + [self.last_tokens[i], self.history_lens[i], self.num_candidates[i], self.match_lens[i]]
            for i in range(len(self.tokens))
        ]
        host = torch.tensor(rows, dtype=torch.int64)
        dev = torch.device(device)
        if dev.type == "cuda":
            return host.pin_memory().to(dev, non_blocking=True)
        return host.to(dev)


class PromptLookup:
    """Per-request n-gram index kept across iterations, keyed by request id."""

    def __init__(self) -> None:
        self._state: Dict[int, _ReqState] = {}

    def propose(self, *, reqs, width: int = _PROPOSE) -> Optional[HostProposals]:
        if not reqs:
            return None
        total = width + MAX_LAG
        out = HostProposals(tokens=[], last_tokens=[], history_lens=[], num_candidates=[], match_lens=[])
        alive = set()
        for req in reqs:
            alive.add(req.rid)
            st = self._state.get(req.rid)
            if st is None:
                st = self._state[req.rid] = _ReqState()
            prop, history_len, last = None, -1, -1
            try:
                st.sync(req.origin_input_ids, req.output_ids)
                history_len = st.history_len
                prop = st.propose(width=total)
                last = st.tokens[-1] if prop is not None else -1
            except Exception:  # noqa: BLE001 - never let drafting break the step
                prop, history_len, last = None, -1, -1
            cand = prop[1] if prop is not None else []
            out.tokens.append(cand + [-1] * (total - len(cand)))
            out.last_tokens.append(last)
            out.history_lens.append(history_len)
            out.num_candidates.append(len(cand))
            out.match_lens.append(prop[0] if prop is not None else 0)
        self._retain(alive)
        return out

    def _retain(self, alive) -> None:
        if len(self._state) > len(alive):
            for rid in [r for r in self._state if r not in alive]:
                del self._state[rid]


def align_proposals(*, packed: torch.Tensor, prefix_lens: torch.Tensor, bonus_tokens: torch.Tensor,
                    width: int):
    """Shift the host's continuation by the device-known lag and anchor-check it, all on device.

    ``packed``        [bs, width + MAX_LAG + 4] from :meth:`HostProposals.device_tensors`
    ``prefix_lens``   [bs] committed lengths: the block's bonus token sits at index ``prefix_len``
    ``bonus_tokens``  [bs] the block's first tokens (``block_ids[:, 0]``)

    Returns ``(tokens [bs, width] with -1 = none, gates [bs] bool, has_proposals [bs] bool, lags [bs],
    match_lens [bs])``.  Gathers and comparisons only: no host synchronization.
    """
    total = width + MAX_LAG
    cand = packed[:, :total]
    last_tokens, history_lens, num_candidates = packed[:, total], packed[:, total + 1], packed[:, total + 2]
    match_lens = packed[:, total + 3].contiguous()
    lags = prefix_lens.reshape(-1).to(torch.int64) + 1 - history_lens
    in_range = (lags >= 0) & (lags <= MAX_LAG) & (history_lens >= 0)
    lag = lags.clamp(0, MAX_LAG)
    cols = torch.arange(width, device=packed.device, dtype=torch.int64)
    tokens = torch.gather(cand, 1, lag[:, None] + cols[None, :])
    at_bonus = torch.gather(cand, 1, (lag - 1).clamp_min(0)[:, None]).squeeze(1)
    anchored = torch.where(lag == 0, last_tokens == bonus_tokens, at_bonus == bonus_tokens)
    has_proposals = num_candidates > 0
    gates = in_range & anchored & has_proposals & (tokens[:, 0] >= 0)
    return tokens, gates, has_proposals, lags, match_lens


class LookupStats:
    """Counterfactual statistics of the proposals against the target argmax (log mode) and the realised
    correct-drafts counts of substituted rows (substitute mode). Everything accumulates on device without
    a host read; only :meth:`report` reads the counters back."""

    def __init__(self, *, device, every: int = _PRINT_EVERY, first: int = 0, verbose: bool = True, extra=None) -> None:
        self.every = max(1, int(every))
        self.next_at = max(1, int(first) if first else min(_PRINT_FIRST, self.every))  # iteration of the next print
        self.reported_at = 0  # iteration count at the last print
        self.verbose = verbose
        self.extra = extra  # optional callable returning a summary line, re-printed so it survives a log tail
        self.iter_ct = 0  # python counters: printing decides when to sync, never a tensor read
        self.row_ct = 0
        self.host_s = 0.0  # set by the worker: seconds spent in the host-side proposal bookkeeping
        self.skipped_ct = 0  # set by the worker: iterations skipped because a request was sampled
        z = lambda n: torch.zeros(n, dtype=torch.int64, device=device)  # noqa: E731
        self.matched_ct = torch.zeros((), dtype=torch.int64, device=device)
        self.proposed_ct = torch.zeros((), dtype=torch.int64, device=device)
        self.all_hist = z(8)  # DFlash's own correct-drafts count, every row
        self.stock_hist = z(8)  # ... on the rows the lookup anchored
        self.lookup_hist = z(8)  # counterfactual leading run of the lookup's own tokens, anchored rows
        self.merged_hist = z(8)  # ... of the lookup tokens with DFlash's token kept where it has none
        self.lag_hist = z(_LAG_BINS)  # host history lag, every row
        self.sub_hist = z(8)  # substitute mode: realised correct drafts, substituted rows
        self.plain_hist = z(8)  # ... and the others
        self.edges = torch.tensor(_MATCH_EDGES, dtype=torch.int64, device=device)
        nb = len(_MATCH_EDGES) + 1
        self.bucket_n, self.bucket_stock, self.bucket_lookup, self.bucket_merged = z(nb), z(nb), z(nb), z(nb)

    def note(self, *, lookup_tokens: torch.Tensor, merged_tokens: torch.Tensor, gates: torch.Tensor,
             has_proposals: torch.Tensor, lags: torch.Tensor, match_lens: torch.Tensor,
             target_predict: torch.Tensor, num_correct_drafts: torch.Tensor) -> None:
        """lookup_tokens / merged_tokens [bs, 7] (-1 = none in lookup_tokens), gates / has_proposals [bs]
        bool, lags / match_lens [bs], target_predict [bs, block] argmax, num_correct_drafts [bs] (DFlash's
        own)."""
        width = lookup_tokens.shape[1]
        target = target_predict[:, :width]
        gate_ct = gates.to(torch.int64)
        self.iter_ct += 1
        self.row_ct += int(lookup_tokens.shape[0])
        self.matched_ct += gate_ct.sum()
        self.proposed_ct += has_proposals.to(torch.int64).sum()
        # The accept kernel's own leading-run rule, accumulated with scatter_add_: a boolean-mask index
        # or a bincount would read the selection size back to the host every step.
        lookup_correct = ((lookup_tokens == target) & (lookup_tokens >= 0)).to(torch.int32).cumprod(1)
        merged_correct = (merged_tokens == target).to(torch.int32).cumprod(1)
        stock = num_correct_drafts.to(torch.int64).clamp(0, 7)
        lookup_n = lookup_correct.sum(1).to(torch.int64).clamp_(0, 7)
        merged_n = merged_correct.sum(1).to(torch.int64).clamp_(0, 7)
        self.all_hist.scatter_add_(0, stock, torch.ones_like(stock))
        self.stock_hist.scatter_add_(0, stock, gate_ct)
        self.lookup_hist.scatter_add_(0, lookup_n, gate_ct)
        self.merged_hist.scatter_add_(0, merged_n, gate_ct)
        bucket = torch.bucketize(match_lens, self.edges, right=True)
        self.bucket_n.scatter_add_(0, bucket, gate_ct)
        self.bucket_stock.scatter_add_(0, bucket, stock * gate_ct)
        self.bucket_lookup.scatter_add_(0, bucket, lookup_n * gate_ct)
        self.bucket_merged.scatter_add_(0, bucket, merged_n * gate_ct)
        lag_bin = torch.where((lags >= 0) & (lags <= _LAG_BINS - 2), lags, torch.full_like(lags, _LAG_BINS - 1))
        self.lag_hist.scatter_add_(0, lag_bin, torch.ones_like(lag_bin))
        if self.iter_ct >= self.next_at:
            self.next_at = self.iter_ct + self.every
            self.report()

    def note_substituted(self, *, gates: torch.Tensor, num_correct_drafts: torch.Tensor) -> None:
        """Substitute mode: the realised correct drafts of the rows whose draft block was rewritten."""
        gate_ct = gates.to(torch.int64)
        correct = num_correct_drafts.to(torch.int64).clamp(0, 7)
        self.iter_ct += 1
        self.row_ct += int(gates.shape[0])
        self.matched_ct += gate_ct.sum()
        self.sub_hist.scatter_add_(0, correct, gate_ct)
        self.plain_hist.scatter_add_(0, correct, 1 - gate_ct)
        if self.iter_ct >= self.next_at:
            self.next_at = self.iter_ct + self.every
            self.report()

    @staticmethod
    def _mean(hist) -> float:
        n = sum(hist)
        return sum(i * c for i, c in enumerate(hist)) / n if n else 0.0

    def report(self) -> None:
        """Cumulative since start, so any surviving line of a truncated log tail is informative."""
        self.reported_at = self.iter_ct
        if not self.verbose or self.row_ct == 0:
            return
        matched = int(self.matched_ct.item())
        proposed = int(self.proposed_ct.item())
        rows = self.row_ct
        host_us = 1e6 * self.host_s / max(self.iter_ct, 1)
        sub, plain = self.sub_hist.tolist(), self.plain_hist.tolist()
        if sum(sub) + sum(plain) > 0:
            print(
                f"MUSE-DRAFT substitute iters={self.iter_ct} rows={rows} substituted={matched} "
                f"({100.0 * matched / rows:.1f}%) correct_drafts(substituted) mean={self._mean(sub):.2f} "
                f"hist={sub} correct_drafts(other) mean={self._mean(plain):.2f} hist={plain} "
                f"host_us/iter={host_us:.0f} skipped_sampled={self.skipped_ct} (cumulative)",
                flush=True,
            )
            self._print_extra()
            return
        stock_all, stock, lookup, merged = (
            self._mean(h.tolist()) for h in (self.all_hist, self.stock_hist, self.lookup_hist, self.merged_hist)
        )
        # Throughput follows the tokens committed per iteration (correct drafts + 1). Substituting on the
        # anchored rows moves their correct-drafts count from DFlash's to the counterfactual one.
        share = matched / rows
        gain_merged = share * (merged - stock) / (stock_all + 1.0) if matched else 0.0
        gain_lookup = share * (lookup - stock) / (stock_all + 1.0) if matched else 0.0
        bn, bs_, bl, bm = (t.tolist() for t in (self.bucket_n, self.bucket_stock, self.bucket_lookup,
                                                self.bucket_merged))
        names = ["3-%d" % (_MATCH_EDGES[0] - 1)] + ["%d-%d" % (a, b - 1) for a, b in
                                                    zip(_MATCH_EDGES, _MATCH_EDGES[1:])] + ["%d+" % _MATCH_EDGES[-1]]
        table = "; ".join("%s n=%d stock=%.2f lookup=%.2f merged=%.2f" % (
            nm, n, (s_ / n if n else 0.0), (l_ / n if n else 0.0), (m_ / n if n else 0.0))
            for nm, n, s_, l_, m_ in zip(names, bn, bs_, bl, bm))
        total_commit = sum(i * c for i, c in enumerate(self.all_hist.tolist())) + rows  # tokens/iteration x rows
        gains = "/".join("%+.1f" % (100.0 * sum(bm[b:]) / total_commit - 100.0 * sum(bs_[b:]) / total_commit)
                         for b in range(len(bn)))
        print(
            f"MUSE-DRAFT iters={self.iter_ct} rows={rows} proposed={proposed} "
            f"({100.0 * proposed / rows:.1f}%) matched={matched} ({100.0 * share:.1f}%) "
            f"lag={self.lag_hist.tolist()} correct_drafts: stock_all mean={stock_all:.2f} "
            f"stock_matched mean={stock:.2f} hist={self.stock_hist.tolist()} lookup mean={lookup:.2f} "
            f"hist={self.lookup_hist.tolist()} merged mean={merged:.2f} hist={self.merged_hist.tolist()} "
            f"est_gain merged={100.0 * gain_merged:+.1f}% lookup_only={100.0 * gain_lookup:+.1f}% "
            f"host_us/iter={host_us:.0f} skipped_sampled={self.skipped_ct} (cumulative)",
            flush=True,
        )
        print(f"MUSE-DRAFT by backwards match [{table}] est_gain% if substituting from match >= "
              f"{'/'.join(str(e) for e in (3,) + _MATCH_EDGES)}: {gains}", flush=True)
        self._print_extra()

    def flush(self) -> None:
        """Print the iterations since the last print, once: the end-of-burst report (the scheduler calls it when it goes idle)."""
        if self.iter_ct > self.reported_at:
            self.report()

    def _print_extra(self) -> None:
        """After every report: the load-time summary again (a truncated log tail keeps the newest lines)."""
        if self.extra is None:
            return
        try:
            line = self.extra()
        except Exception:  # noqa: BLE001
            return
        if line:
            print("MUSE-SUMMARY " + line, flush=True)


def idle_flush(worker) -> None:
    """The scheduler is fully idle, so the burst of requests is over: print the statistics of the iterations since the last print
    (once; later calls find nothing new). `worker` is the DFlash worker, or None when there is none."""
    try:
        stats = worker._okc_stats
        if stats is not None:
            stats.flush()
    except Exception:  # noqa: BLE001 - housekeeping must never break the scheduler
        pass
