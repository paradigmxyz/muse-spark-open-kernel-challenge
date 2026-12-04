"""Prompt-lookup drafts inside DFlash's verify block (Agora0x, lever D).

Per request and verify step, DFlash's 7 drafts can be swapped for the tokens that
followed the longest recent match of the request's own last tokens, read from its
prompt and its output so far. DFlash itself runs as stock, the verify block stays
8 tokens and no CUDA graph changes: only the proposed ids differ.

Lookup tokens go only into steps whose verify is exact greedy (``exact_reason``).
There a draft is kept only when it equals the target's argmax at its position, so a
draft never chooses an emitted token; every other step keeps DFlash's drafts.

The history is a GPU ring of token ids per request slot, loaded from the request's
tokens at prefill and appended with the committed tokens after every verify. Per step
it is static-shape torch ops on the current stream: no host sync and no RNG draw.

The switches are module constants, set per patch: the judge's launch flags never change.
"""

from __future__ import annotations

import logging
import time
from array import array
from types import SimpleNamespace
from typing import Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)

OKC_LOOKUP = True  # lever D: lookup drafts on exact greedy verify steps
OKC_LOOKUP_STATS = True  # per-source acceptance counters for rank 0's periodic okc lines
WINDOW = 16384  # ring tokens per request slot; matches read the newest WINDOW - block_size
NGRAM = 8  # the longest suffix compared
# First guesses, to be tuned from the counters' table: a suffix match this long replaces
# DFlash's drafts when both propose the same next token,
MIN_MATCH = 3
# and a match this long replaces them when they propose different ones.
MIN_MATCH_ALONE = 8
LOG_EVERY = 500  # decode steps between rank 0's counter lines
MAX_RING_BYTES = 256 << 20  # arbitrary cap; 33 request slots need 2 MiB
SEED = 20261103


def exact_reason(sampling_info, *, has_grammar: bool, selector_sampled: bool) -> Optional[str]:
    """None when this step's verify is exact greedy, else why it is not.

    Exact greedy: the accept rule keeps a draft only when it equals the target's argmax,
    and every block position gets the same logit adjustments, so drafts can only change
    how many tokens one verify commits. Penalties are computed from the committed tokens
    and broadcast over the block (apply_dflash_verify_logits_adjustments), so with them
    the drafts would change outputs; selector-sampled drafts are verified against the
    selector's own q, which a swapped token does not have.
    """
    if selector_sampled:
        return "selector-sampled"
    if has_grammar:
        return "grammar"
    if sampling_info is None:
        return "no sampling info"  # unknown is not exact: fail closed
    if not sampling_info.is_all_greedy:
        return "sampled"
    if sampling_info.has_custom_logit_processor:
        return "logit processor"
    penalizer = sampling_info.penalizer_orchestrator
    if penalizer is not None and penalizer.is_required:
        return "penalties"
    return None


class PromptLookup:
    """The per-slot token history on the GPU and the lookup proposal of one DFlash worker."""

    def __init__(
        self,
        *,
        num_slots: int,
        block_size: int,
        device,
        window: int = WINDOW,
        ngram: int = NGRAM,
        min_match: int = MIN_MATCH,
        min_match_alone: int = MIN_MATCH_ALONE,
        stats: bool = OKC_LOOKUP_STATS,
    ):
        if block_size < 2 or not 1 <= ngram <= 8 or window < block_size + ngram + 2:
            raise ValueError(f"lookup geometry: block {block_size}, ngram {ngram}, window {window}")
        self.block_size = int(block_size)
        self.num_drafts = self.block_size - 1
        self.window = int(window)
        # A commit writes all block_size tokens and keeps commit_len of them; the unkept
        # tail lands on columns of positions older than the newest window - block_size.
        self.span = self.window - self.block_size
        self.ngram = int(ngram)
        self.min_match = int(min_match)
        self.min_match_alone = int(min_match_alone)
        self.stats = bool(stats)
        self.device = torch.device(device)
        dev = self.device
        self.ring = torch.full((num_slots, self.window), -1, dtype=torch.int32, device=dev)
        self.lens = torch.zeros((num_slots,), dtype=torch.int64, device=dev)
        self._back = -1 - torch.arange(self.span, dtype=torch.int64, device=dev)
        self._draft_ar = torch.arange(self.num_drafts, dtype=torch.int64, device=dev)
        # [span - ngram, num_drafts]: where draft t sits in the newest-first history for a
        # match ending w + 1 tokens back, which continues with period w + 1.
        ends = torch.arange(self.span - self.ngram, dtype=torch.int64, device=dev)[:, None]
        self._cont_idx = ends - torch.remainder(self._draft_ar[None, :], ends + 1)
        self._block_ar = torch.arange(self.block_size, dtype=torch.int64, device=dev)
        # A window's code has bit k set when its token k matches the suffix's; _lead[code] is
        # the leading run of set bits, its match length (ngram <= 8 keeps the code in a byte).
        self._bit = torch.tensor([1 << k for k in range(self.ngram)], dtype=torch.uint8, device=dev)
        self._lead = torch.tensor([_lead_run(c, self.ngram) for c in range(1 << self.ngram)],
                                  dtype=torch.int32, device=dev)
        # Rows [same first token as DFlash, match length]; columns are TABLE_COLUMNS.
        self._table = torch.zeros((2, self.ngram + 1, 6), dtype=torch.int64, device=dev)
        self._pending = None
        self._snapshot = None
        self.log = False
        self.broken = False
        self.step_ct = 0
        self.exact_ct = 0
        self.skip_ct = {}

    # ===== Per step =====

    def match(self, slots: torch.Tensor):
        """Each row's best suffix match: its continuation [bs, num_drafts] and length [bs].

        The longest match of up to ngram tokens wins, then the most recent one. A match
        ending i tokens back continues with period i, so one close to the newest token
        still yields num_drafts tokens. No match gives length 0.
        """
        lens = self.lens.index_select(0, slots)
        cols = torch.remainder(lens[:, None] + self._back, self.window)
        # [bs, span] newest first. load resets the whole row to -1 and commits only write at
        # or past the history's end, so positions before the first token read -1: no match.
        rev = torch.take(self.ring, cols + slots[:, None] * self.window)
        windows = rev[:, 1:].unfold(1, self.ngram, 1)  # window w ends w + 1 tokens back
        # Not a cumprod over the ngram dim: on CUDA that scan cost ~83 us per row (H200, lab D1).
        code = ((windows == rev[:, None, : self.ngram]) * self._bit).sum(2, dtype=torch.int64)
        hits = self._lead.take(code)  # [bs, span - ngram] int32 match lengths
        best = hits.argmax(1)  # the first maximum: the longest match, then the most recent
        match = hits.gather(1, best[:, None]).squeeze(1)
        cont = rev.gather(1, self._cont_idx.index_select(0, best))
        return cont, match

    def choose(self, *, cont, match, drafts):
        """Rows that take the lookup continuation, and whether it starts like DFlash's drafts."""
        agree = cont[:, 0] == drafts[:, 0]
        use = (match >= self.min_match) & (agree | (match >= self.min_match_alone))
        # A never-loaded row (all -1) matches itself fully; never send a -1 to the verify.
        use &= (cont >= 0).all(1)
        return use, agree

    def propose(self, *, draft_tokens, slots, sampling_info, has_grammar, selector_sampled) -> None:
        """Swap draft_tokens[:, 1:] in place for lookup continuations on the rows that take them."""
        if self.broken:
            return
        self._pending = None  # a step that never reached commit must not feed the next one's counters
        self.step_ct += 1
        reason = exact_reason(sampling_info, has_grammar=has_grammar, selector_sampled=selector_sampled)
        if reason is not None:
            self.skip_ct[reason] = self.skip_ct.get(reason, 0) + 1
            return
        try:
            with torch.inference_mode():
                slots = slots.to(torch.int64)
                drafts = draft_tokens[:, 1:]
                cont, match = self.match(slots)
                use, agree = self.choose(cont=cont, match=match, drafts=drafts)
                if self.stats:
                    self._pending = (cont, match, agree, use, drafts.clone())
                drafts.copy_(torch.where(use[:, None], cont, drafts))
            self.exact_ct += 1
        except Exception:
            self._fail("propose")

    def commit(self, *, slots, out_tokens, commit_lens) -> None:
        """Append each row's committed tokens (its correct drafts and the bonus) to its ring."""
        if self.broken:
            return
        try:
            with torch.inference_mode():
                slots = slots.to(torch.int64)
                lens = self.lens.index_select(0, slots)
                cols = torch.remainder(lens[:, None] + self._block_ar, self.window)
                flat = (cols + slots[:, None] * self.window).reshape(-1)
                self.ring.view(-1).index_put_((flat,), out_tokens.to(torch.int32).reshape(-1))
                self.lens.index_copy_(0, slots, lens + commit_lens)
                # Count only the proposal of this very batch (sizes are host metadata: no sync).
                if self._pending is not None and self._pending[0].shape[0] == out_tokens.shape[0]:
                    self._count(out_tokens=out_tokens, commit_lens=commit_lens)
        except Exception:
            self._fail("commit")
            return
        finally:
            self._pending = None
        if self.log:
            try:
                self._report()
            except Exception:
                self.log = False
                logger.exception("okc: lookup counters failed, no more counter lines")

    def load(self, *, reqs, slots, next_tokens) -> None:
        """Reset each prefilled request's ring to its tokens so far and its first sampled token."""
        if self.broken:
            return
        self._pending = None  # a decode proposal never spans a prefill
        try:
            with torch.inference_mode():
                self._load(reqs=reqs, slots=slots.to(torch.int64), next_tokens=next_tokens)
        except Exception:
            self._fail("load")

    def _load(self, *, reqs, slots, next_tokens) -> None:
        # A chunked request is reloaded by its next chunk, so a mid-prefill token is harmless.
        rows = np.full((len(reqs), self.window), -1, dtype=np.int32)
        ends = np.zeros((len(reqs),), dtype=np.int64)  # without extend_end: the sampled token only
        for r, req in enumerate(reqs):
            end = req.extend_end
            if end is None:
                continue
            start = max(0, end - self.span + 1)
            toks = np.asarray(req.full_untruncated_fill_ids[start:end], dtype=np.int64)
            rows[r, np.arange(start, start + toks.size) % self.window] = toks
            ends[r] = start + toks.size
        rows_dev = _to_device(torch.from_numpy(rows), self.device)
        ends_dev = _to_device(torch.from_numpy(ends), self.device)
        self.ring.index_copy_(0, slots, rows_dev)
        cols = torch.remainder(ends_dev, self.window) + slots * self.window
        self.ring.view(-1).index_put_((cols,), next_tokens.reshape(-1).to(torch.int32))
        self.lens.index_copy_(0, slots, ends_dev + 1)

    def _fail(self, where: str) -> None:
        self.broken = True
        self._pending = None
        logger.exception("okc: lookup %s failed, DFlash drafts only for the rest of the run", where)

    # ===== Counters =====

    def _count(self, *, out_tokens, commit_lens) -> None:
        # The committed tokens are the target's greedy ones, so a chain's correct drafts
        # are its leading matches with them (a lower bound for the chain not verified).
        cont, match, agree, use, dflash = self._pending
        commit_lens = commit_lens.to(torch.int64)
        known = self._draft_ar < commit_lens[:, None]
        chains = torch.stack((dflash, cont.to(torch.int64)), 1)  # [bs, 2, num_drafts]
        hit = (chains == out_tokens[:, None, : self.num_drafts]) & known[:, None]
        num_correct = hit.cumprod(2, dtype=torch.uint8).sum(2, dtype=torch.int64)
        use = use.to(torch.int64)
        values = torch.stack(
            (torch.ones_like(use), use, num_correct[:, 0], num_correct[:, 1], commit_lens * use, commit_lens),
            1,
        )
        bucket = agree.to(torch.int64) * (self.ngram + 1) + match
        self._table.view(-1, 6).index_add_(0, bucket, values)

    def _report(self) -> None:
        if self._snapshot is not None and (self._snapshot[0] is None or self._snapshot[0].query()):
            self._log_counters(*self._snapshot[1:])
            self._snapshot = None
        if self._snapshot is not None or self.step_ct == 0 or self.step_ct % LOG_EVERY:
            return
        counters = (self.step_ct, self.exact_ct, dict(self.skip_ct))
        if self._table.is_cuda:
            host = self._table.to("cpu", non_blocking=True)
            event = torch.cuda.Event()
            event.record()
            self._snapshot = (event, host) + counters
        else:
            self._snapshot = (None, self._table.clone()) + counters

    def _log_counters(self, table, step_ct, exact_ct, skip_ct) -> None:
        t = np.asarray(table.tolist(), dtype=np.int64)  # [2, ngram + 1, 6]
        rows, used, _, _, used_tokens, tokens = (int(x) for x in t.sum((0, 1)))
        skips = ", ".join(f"{k} {v}" for k, v in sorted(skip_ct.items())) or "none"
        line = f"okc: lookup step {step_ct}: exact {exact_ct} (skips: {skips})"
        if self.stats and rows:
            rest = rows - used
            line += (
                f", rows {rows}, lookup {used} ({100.0 * used / rows:.1f}%), accept_length "
                f"{tokens / rows:.2f}: lookup rows {used_tokens / max(used, 1):.2f}, "
                f"dflash rows {(tokens - used_tokens) / max(rest, 1):.2f}"
            )
        logger.info(line)
        if not (self.stats and rows):
            return
        # Per bucket: rows/lookup rows, then DFlash's and the lookup's correct drafts per row.
        for agree, label in ((1, "same first token"), (0, "other first token")):
            cells = [
                f"m{m} {r[0]}/{r[1]} d{r[2] / r[0]:.2f} l{r[3] / r[0]:.2f}"
                for m, r in enumerate(t[agree].tolist())
                if m and r[0]
            ]
            if cells:
                logger.info("okc: lookup table, %s: %s", label, ", ".join(cells))


TABLE_COLUMNS = ("rows", "lookup rows", "dflash correct", "lookup correct", "lookup tokens", "tokens")


def _lead_run(code: int, ngram: int) -> int:
    """How many of code's bits, from bit 0 up, are set before the first clear one."""
    run = 0
    while run < ngram and code >> run & 1:
        run += 1
    return run


def _to_device(host: torch.Tensor, device: torch.device) -> torch.Tensor:
    if device.type != "cuda":
        return host.to(device)
    return host.pin_memory().to(device, non_blocking=True)


# ===== Startup =====


def create(*, num_slots: int, block_size: int, device) -> Optional[PromptLookup]:
    """The lookup part, or None when it is off. Every TP rank calls it: one MIN all-reduce.

    Never raises: any failure on any rank leaves every rank on DFlash's drafts.
    """
    if not OKC_LOOKUP:
        if _rank() == 0:
            logger.info("okc: lookup off (switched off)")
        return None
    t0 = time.time()
    lookup, ok, note = None, False, ""
    try:
        ring_bytes = int(num_slots) * WINDOW * 4
        if ring_bytes > MAX_RING_BYTES:
            note = f"ring of {num_slots} slots x {WINDOW} tokens over the cap"
        else:
            with torch.inference_mode():
                note = _selftest(block_size=block_size, device=device)
            lookup = PromptLookup(num_slots=num_slots, block_size=block_size, device=device)
            ok = True
    except Exception as e:
        logger.exception("okc: rank %d: lookup self-test failed", _rank())
        note = f"self-test failed: {type(e).__name__}: {e}"[:200]
    try:
        on = _agree(ok)
    except Exception:
        logger.exception("okc: rank %d: lookup agreement failed", _rank())
        on = False
    if not on:
        if _rank() == 0:
            logger.info("okc: lookup off (%s)", note if not ok else "another rank's self-test failed")
        return None
    lookup.log = _rank() == 0
    if lookup.log:
        logger.info(
            "okc: lookup on (self-test ok: %s; window %d, ngram %d, min match %d/%d, stats %s, %.1f s)",
            note, WINDOW, NGRAM, MIN_MATCH, MIN_MATCH_ALONE, "on" if OKC_LOOKUP_STATS else "off",
            time.time() - t0,
        )
    return lookup


def _tp_group():
    from sglang.srt.distributed import get_tp_group

    return get_tp_group()


def _rank() -> int:
    try:
        return _tp_group().rank_in_group
    except Exception:
        return -1


def _agree(ok: bool) -> bool:
    group = _tp_group()
    if group.world_size == 1:
        return ok
    flag = torch.tensor([int(ok)], dtype=torch.int32)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group)
    return bool(flag.item())


def _selftest(*, block_size: int, device) -> str:
    """Check every per-step path on this device; raises on any mismatch."""
    gen = torch.Generator().manual_seed(SEED)  # never the global generators: stock's sampling stream
    small = PromptLookup(num_slots=34, block_size=block_size, device=device, window=64)
    for batch in (33, 5, 1):
        _check_reference(small, gen=gen, batch=batch)
    big = PromptLookup(num_slots=34, block_size=block_size, device=device)
    twin = PromptLookup(num_slots=34, block_size=block_size, device="cpu")
    for batch in (32, 8, 3, 1):
        _check_twin(big, twin, gen=gen, batch=batch)
    _check_planted(big, gen=gen)
    return "Python reference at batch 33/5/1, CPU twin at batch 32/8/3/1, planted copy found"


_GREEDY = SimpleNamespace(is_all_greedy=True, has_custom_logit_processor=False, penalizer_orchestrator=None)


def _histories(gen, *, count: int, longest: int) -> list:
    """Token histories of mixed kinds: random, small vocabularies, periodic, planted copies."""
    out = []
    for i in range(count):
        kind = i % 6
        n = int(torch.randint(0, longest + 1, (1,), generator=gen))
        if kind == 0:
            h = torch.randint(0, 50000, (n,), generator=gen).tolist()
        elif kind == 1:
            h = torch.randint(0, 3, (n,), generator=gen).tolist()
        elif kind == 2:
            p = int(torch.randint(1, 10, (1,), generator=gen))
            base = torch.randint(0, 100, (p,), generator=gen).tolist()
            h = [base[j % p] for j in range(n)]
        elif kind == 3:
            h = torch.randint(0, 50, (n,), generator=gen).tolist()
            if n > 20:
                a = int(torch.randint(0, n - 12, (1,), generator=gen))
                h[-10:] = h[a : a + 10]
        elif kind == 4:
            h = torch.randint(0, 50000, (min(n, 3),), generator=gen).tolist()
        else:
            h = torch.randint(0, 7, (longest + n,), generator=gen).tolist()
        out.append(h)
    return out


def _fill(lookup, *, gen, slots: list, histories: list) -> list:
    """Load the histories, then run a few commits; returns each slot's full history."""
    reqs = [SimpleNamespace(extend_end=len(h), full_untruncated_fill_ids=array("q", h)) for h in histories]
    first = torch.randint(0, 50000, (len(slots),), generator=gen)
    slot_t = torch.tensor(slots, dtype=torch.int64)
    lookup.load(reqs=reqs, slots=slot_t.to(lookup.device), next_tokens=first.to(lookup.device))
    full = [h + [int(t)] for h, t in zip(histories, first)]
    for _ in range(3):
        out = torch.randint(0, 50, (len(slots), lookup.block_size), generator=gen)
        lens = torch.randint(1, lookup.block_size + 1, (len(slots),), generator=gen).to(torch.int32)
        lookup.commit(slots=slot_t.to(lookup.device), out_tokens=out.to(lookup.device), commit_lens=lens.to(lookup.device))
        for r in range(len(slots)):
            full[r] += out[r, : int(lens[r])].tolist()
    if lookup.broken:
        raise RuntimeError("a load or commit failed")
    return full


def _check_reference(lookup, *, gen, batch: int) -> None:
    slots = (torch.randperm(lookup.ring.shape[0] - 1, generator=gen)[:batch] + 1).tolist()
    full = _fill(lookup, gen=gen, slots=slots, histories=_histories(gen, count=batch, longest=2 * lookup.window))
    slot_t = torch.tensor(slots, dtype=torch.int64, device=lookup.device)
    cont, match = lookup.match(slot_t)
    got_lens = lookup.lens.index_select(0, slot_t).tolist()
    for r, h in enumerate(full):
        want_cont, want_match = reference_match(h, span=lookup.span, ngram=lookup.ngram, num_drafts=lookup.num_drafts)
        if got_lens[r] != len(h) or cont[r].tolist() != want_cont or int(match[r]) != want_match:
            raise AssertionError(f"lookup row {r} (batch {batch}) differs from the Python reference")
    drafts = torch.randint(0, 50, (batch, lookup.num_drafts), generator=gen).to(lookup.device)
    drafts[::2, 0] = cont[::2, 0].to(drafts.dtype)
    block = torch.cat((torch.zeros((batch, 1), dtype=drafts.dtype, device=lookup.device), drafts), 1)
    before = block.clone()
    lookup.propose(draft_tokens=block, slots=slot_t, sampling_info=_GREEDY, has_grammar=False, selector_sampled=False)
    for r in range(batch):
        take = reference_take(cont[r].tolist(), int(match[r]), drafts[r].tolist(), lookup.min_match, lookup.min_match_alone)
        want = [0] + (cont[r].tolist() if take else drafts[r].tolist())
        if block[r].tolist() != want:
            raise AssertionError(f"lookup choice of row {r} (batch {batch}) differs from the reference rule")
    lookup.commit(slots=slot_t, out_tokens=block, commit_lens=torch.ones((batch,), dtype=torch.int32, device=lookup.device))
    lookup.propose(draft_tokens=before, slots=slot_t, sampling_info=None, has_grammar=True, selector_sampled=False)
    if lookup.broken or not torch.equal(before[:, 1:], drafts):
        raise AssertionError("a non-exact step changed the drafts")
    # Slot 0 is never loaded here: its all -1 row must not put a -1 into the verify.
    fresh = torch.randint(0, 50, (1, lookup.block_size), generator=gen).to(lookup.device)
    fresh_before = fresh.clone()
    lookup.propose(draft_tokens=fresh, slots=torch.zeros((1,), dtype=torch.int64, device=lookup.device),
                   sampling_info=_GREEDY, has_grammar=False, selector_sampled=False)
    if lookup.broken or not torch.equal(fresh, fresh_before):
        raise AssertionError("a never-loaded slot changed the drafts")


def _check_twin(lookup, twin, *, gen, batch: int) -> None:
    slots = (torch.randperm(lookup.ring.shape[0] - 1, generator=gen)[:batch] + 1).tolist()
    hist = _histories(gen, count=batch, longest=lookup.window + 1000)
    state = gen.get_state()
    _fill(lookup, gen=gen, slots=slots, histories=hist)
    gen.set_state(state)
    _fill(twin, gen=gen, slots=slots, histories=hist)
    slot_t = torch.tensor(slots, dtype=torch.int64)
    cont, match = lookup.match(slot_t.to(lookup.device))
    cont_cpu, match_cpu = twin.match(slot_t)
    if not (torch.equal(cont.cpu(), cont_cpu) and torch.equal(match.cpu(), match_cpu)):
        raise AssertionError(f"lookup on {lookup.device} differs from the CPU twin at batch {batch}")


def _check_planted(lookup, *, gen) -> None:
    """A 12-token copy of an old span is found with a full match and its true continuation."""
    n = lookup.window + 500
    h = torch.randint(0, 50000, (n,), generator=gen).tolist()
    a = n - 3000
    h[-12:] = h[a : a + 12]
    slot = torch.tensor([7], dtype=torch.int64, device=lookup.device)
    req = SimpleNamespace(extend_end=n - 1, full_untruncated_fill_ids=array("q", h))
    lookup.load(reqs=[req], slots=slot, next_tokens=torch.tensor([h[-1]], device=lookup.device))
    cont, match = lookup.match(slot)
    want = h[a + 12 : a + 12 + lookup.num_drafts]
    if int(match[0]) != lookup.ngram or cont[0].tolist() != want:
        raise AssertionError("the planted copy was not found")


def reference_match(history: list, *, span: int, ngram: int, num_drafts: int):
    """Plain-Python twin of PromptLookup.match for one history (oldest first)."""
    rev = history[::-1][:span]
    best_i, best_m = 1, 0
    for i in range(1, span - ngram + 1):
        m = 0
        while m < ngram and i + m < len(rev) and rev[i + m] == rev[m]:
            m += 1
        if m > best_m:
            best_i, best_m = i, m
    cont = []
    for t in range(num_drafts):
        j = best_i - 1 - t % best_i
        cont.append(rev[j] if j < len(rev) else -1)
    return cont, best_m


def reference_take(cont: list, match: int, drafts: list, min_match: int, min_match_alone: int) -> bool:
    """Plain-Python twin of PromptLookup.choose for one row."""
    return match >= min_match and (cont[0] == drafts[0] or match >= min_match_alone) and min(cont) >= 0
