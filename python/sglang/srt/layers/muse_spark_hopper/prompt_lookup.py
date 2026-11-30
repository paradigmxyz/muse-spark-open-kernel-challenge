"""Prompt-lookup drafts in DFLASH's verify block (Config.ngram): where a request's history repeats the tokens ending at
its bonus token, the tokens that followed them there replace DFlash's drafts.

DFlashWorkerV2 creates the lookup after its graphs (create), fills the history at prefills (extend) and, in each verify
step, lets it replace the drafts before the target reads them (propose) and record the committed tokens (commit). The
history is an int32 GPU table indexed like req_to_token (row 0, the CUDA-graph padding row, is never touched); rows and
positions are bounds-checked. The kernels run eagerly on the forward stream: no host sync, no graph change.

Exact: only batches whose accept is stock's plain argmax (_can_skip_verify_logits: greedy, no logprobs or logit
processing) get lookup drafts; that accept commits a draft only where it is the target's argmax given the committed
prefix, so the committed tokens are the target's greedy chain whoever proposed them, and the drafter's KV (from their
target features) is as if DFlash had proposed them. Ranks agree: the rows hold ids every rank holds (the committed
tokens are rank 0's argmax, broadcast), the kernels are deterministic, the gate reads shared host state and the setup
is agreed, so a failing step turns the lookup off on every rank at once (rank 0's failing telemetry stops only itself).
"""

from __future__ import annotations

import functools
import logging
import time
from typing import Any, Optional

import numpy as np
import torch
import triton
import triton.language as tl

from . import hooks, jit

logger = logging.getLogger(__name__)

MIN_MATCH = 6  # the shortest suffix match whose continuation replaces DFlash's drafts
NMAX = 16  # the longest suffix the scan compares
CHUNK = 1024  # history positions a scan program
MAX_BYTES = 256 << 20  # a larger history keeps the lookup off
LOG_EVERY = 2048  # verify batches between telemetry lines (TP rank 0)
# Stock's tensors and strides: never specialized on, so each kernel has one variant, compiled at setup
_STOCK = ("rows_ptr", "lens_ptr", "draft_ptr", "draft_stride", "out_ptr", "out_stride", "commit_ptr", "ncol")
_jit = functools.partial(triton.jit, do_not_specialize=_STOCK, do_not_specialize_on_alignment=_STOCK)


@_jit
def _scan_kernel(hist_ptr, rows_ptr, lens_ptr, draft_ptr, draft_stride, best_ptr, ROWS: tl.constexpr,
                 WIDTH: tl.constexpr, NMAX: tl.constexpr, CHUNK: tl.constexpr):
    """Grid (bs, chunks). For each end j < L in chunk c: m = the length (at most NMAX) of the common suffix of
    hist[row, :j + 1] and hist[row, :L] + [bonus]; best[r] = max(best[r], m << 32 | j): the longest, then the latest."""
    r, c = tl.program_id(0), tl.program_id(1)
    row, L = tl.load(rows_ptr + r), tl.load(lens_ptr + r)  # (L: the bonus token's position)
    if (row < 1) | (row >= ROWS) | (L < 1) | (L >= WIDTH) | (c * CHUNK >= L):
        return
    base = hist_ptr + row * WIDTH
    j = c * CHUNK + tl.arange(0, CHUNK)
    alive = j < L
    m = tl.zeros([CHUNK], dtype=tl.int32)
    for t in tl.static_range(NMAX):
        if t == 0:
            key = tl.load(draft_ptr + r * draft_stride).to(tl.int32)  # the bonus: the block's first token
        else:
            key = tl.load(base + L - t, mask=L >= t, other=-1)
        alive &= (j >= t) & (L >= t)
        alive &= tl.load(base + j - t, mask=alive, other=-2) == key
        m += alive.to(tl.int32)
    packed = (m.to(tl.int64) << 32) | j.to(tl.int64)
    tl.atomic_max(best_ptr + r, tl.max(tl.where(m > 0, packed, 0), axis=0))


@_jit
def _pick_kernel(hist_ptr, rows_ptr, lens_ptr, draft_ptr, draft_stride, best_ptr, used_ptr, ROWS: tl.constexpr,
                 WIDTH: tl.constexpr, VOCAB: tl.constexpr, MIN: tl.constexpr, K: tl.constexpr, KP: tl.constexpr):
    """Grid (bs,). From a match of MIN+ tokens ending at e: draft[r, 1:K + 1] = the K tokens after e (periodic past the
    bonus: a copy continues into itself), used[r] = 1, unless one is not a token id: used[r] = 0. Zeroes best."""
    r = tl.program_id(0)
    row, L, best = tl.load(rows_ptr + r), tl.load(lens_ptr + r), tl.load(best_ptr + r)
    tl.store(best_ptr + r, 0)
    e = best & 0xFFFFFFFF
    t = tl.arange(0, KP)
    src = e + 1 + t % tl.maximum(L - e, 1)
    use = (row >= 1) & (row < ROWS) & (L >= 1) & (L < WIDTH) & ((best >> 32) >= MIN) & (e < L)
    tok = tl.load(hist_ptr + row * WIDTH + src, mask=use & (t < K) & (src < L), other=0).to(tl.int64)
    tok = tl.where(src == L, tl.load(draft_ptr + r * draft_stride), tok)
    use &= tl.sum(((t < K) & ((tok < 0) | (tok >= VOCAB))).to(tl.int32), axis=0) == 0
    tl.store(used_ptr + r, use.to(tl.int32))
    tl.store(draft_ptr + r * draft_stride + 1 + t, tok, mask=use & (t < K))


@_jit
def _commit_kernel(hist_ptr, rows_ptr, lens_ptr, draft_ptr, draft_stride, out_ptr, out_stride, commit_ptr, ncol,
                   used_ptr, stats_ptr, ROWS: tl.constexpr, WIDTH: tl.constexpr, NP: tl.constexpr):
    """Grid (bs,). hist[row, L] = the bonus and hist[row, L + 1:L + 1 + n] = out[r, :n] (the n committed tokens, the
    last the next bonus) within the width; stats[2 s] += 1 and stats[2 s + 1] += n for the row's draft source s
    (used[r]: 0 DFlash's, 1 the lookup's, 2 a batch the lookup did not take)."""
    r = tl.program_id(0)
    row, L, n = tl.load(rows_ptr + r), tl.load(lens_ptr + r), tl.load(commit_ptr + r).to(tl.int64)
    if (row < 1) | (row >= ROWS) | (L < 0) | (L >= WIDTH) | (n < 1) | (n > ncol):
        return
    base = hist_ptr + row * WIDTH
    tl.store(base + L, tl.load(draft_ptr + r * draft_stride).to(tl.int32))
    t = tl.arange(0, NP)
    tok = tl.load(out_ptr + r * out_stride + t, mask=t < n, other=0)
    tl.store(base + L + 1 + t, tok.to(tl.int32), mask=(t < n) & (L + 1 + t < WIDTH))
    s = tl.load(used_ptr + r)
    tl.atomic_add(stats_ptr + 2 * s, 1)
    tl.atomic_add(stats_ptr + 2 * s + 1, n)


def _ids(req: Any) -> np.ndarray:
    """The request's ids so far (prompt, then output) as a new array: no view of the scheduler's arrays outlives the
    call (an array with an exported buffer cannot grow)."""
    return np.concatenate((np.asarray(req.origin_input_ids, np.int64), np.asarray(req.output_ids, np.int64)))


class PromptLookup:
    """The history and a step's scratch for one DFlashWorkerV2."""

    def __init__(self, worker: Any, pool: torch.Tensor) -> None:
        self.worker, self.on, self.rank0 = worker, True, worker._target_tp_rank == 0
        self.rows, self.width = pool.shape
        self.block = int(worker.block_size)
        self.vocab = int(worker.model_runner.model_config.vocab_size)
        zeros = functools.partial(torch.zeros, device=pool.device)
        self.hist = zeros(pool.shape, dtype=torch.int32)
        self.best = zeros(self.rows, dtype=torch.int64)  # a batch row's (length, position) key
        self.used = zeros(self.rows, dtype=torch.int32)  # a batch row's draft source (_commit_kernel's s)
        self.stats = zeros(6, dtype=torch.int64)  # rows and committed tokens by draft source
        self.host = torch.zeros(6, dtype=torch.int64, pin_memory=pool.is_cuda)
        self.event = torch.cuda.Event() if pool.is_cuda else None
        self.batches = self.closed = 0  # verify batches, those the lookup did not take
        self.pending, self.next_log = None, LOG_EVERY  # (batches, closed) of the counters' copy in flight

    def warm(self) -> None:
        """Launches each kernel once on the padding row, which they leave alone: compiled now, with a step's types and
        constants. Then clears the scratch and counters."""
        rows = torch.zeros(1, dtype=torch.int64, device=self.hist.device)
        draft = torch.zeros((1, self.block), dtype=torch.int64, device=self.hist.device)
        self._scan_pick(rows, rows + 1, draft)
        self._commit(rows, rows + 1, draft, draft, torch.ones(1, dtype=torch.int32, device=self.hist.device))
        if self.hist.is_cuda:
            torch.cuda.synchronize()
        for t in (self.best, self.used, self.stats):
            t.zero_()

    def _scan_pick(self, rows: torch.Tensor, lens: torch.Tensor, draft: torch.Tensor) -> None:
        bs, s = draft.shape[0], draft.stride(0)
        _scan_kernel[(bs, triton.cdiv(self.width, CHUNK))](
            self.hist, rows, lens, draft, s, self.best, ROWS=self.rows, WIDTH=self.width, NMAX=NMAX, CHUNK=CHUNK)
        _pick_kernel[(bs,)](
            self.hist, rows, lens, draft, s, self.best, self.used, ROWS=self.rows, WIDTH=self.width, VOCAB=self.vocab,
            MIN=MIN_MATCH, K=self.block - 1, KP=triton.next_power_of_2(self.block - 1))

    def _commit(self, rows, lens, draft, out, commit_lens) -> None:
        _commit_kernel[(draft.shape[0],)](
            self.hist, rows, lens, draft, draft.stride(0), out, out.stride(0), commit_lens, out.shape[1], self.used,
            self.stats, ROWS=self.rows, WIDTH=self.width, NP=triton.next_power_of_2(self.block))

    def _fits(self, bs: int, *tensors: torch.Tensor) -> bool:
        """The kernels' inputs as they index them: bs rows each (fewer than the history's, which bound a batch), on the
        history's device, contiguous; int64, but the fifth (the commit lengths) int32."""
        return 0 < bs < self.rows and all(
            t.shape[0] == bs and t.device == self.hist.device and t.is_contiguous()
            and t.dtype == (torch.int32 if i == 4 else torch.int64) for i, t in enumerate(tensors))

    def extend(self, batch: Any) -> None:
        """A prefill, after the drafter's KV: each request's ids so far into its row, one copy a request from pageable
        memory (staged before the call returns, so no pinned allocation can fail on one rank alone)."""
        if not self.on:
            return
        try:
            for req in batch.reqs:
                row, ids = req.kv.req_pool_idx, _ids(req)
                n = min(ids.size, self.width)
                if row is None or not 0 < row < self.rows or not n:
                    continue
                host = torch.from_numpy(ids[:n].astype(np.int32))
                self.hist[row, :n].copy_(host, non_blocking=self.hist.is_cuda)
        except Exception as e:  # noqa: BLE001 - nothing in a step may raise
            self._fail(e)

    def propose(self, batch: Any, lens: torch.Tensor, draft: torch.Tensor) -> None:
        """A verify step, before the target reads the block (draft [bs, block]: the bonus, then DFlash's drafts): in a
        plain-argmax batch, rows whose history repeats their last MIN_MATCH+ tokens get what followed as drafts."""
        if not self.on:
            return
        try:
            bs, rows = draft.shape[0], batch.req_pool_indices
            self.batches += 1
            if (self._fits(bs, rows[:bs], lens[:bs], draft) and draft.shape[1] == self.block
                    and self.worker._can_skip_verify_logits(batch, batch.sampling_info)):
                self._scan_pick(rows, lens, draft)
            else:
                self.closed += 1
                self.used[:bs].fill_(2)
        except Exception as e:  # noqa: BLE001
            self._fail(e)

    def commit(self, batch: Any, lens: torch.Tensor, draft: torch.Tensor, out: torch.Tensor,
               commit_lens: torch.Tensor) -> None:
        """Every verify step after the accept (out [bs, w]: each row's committed tokens, commit_lens of them): the
        bonus and the committed tokens into the rows, so they stay current while the gate is closed; the counters."""
        if not self.on:
            return
        try:
            bs, rows = draft.shape[0], batch.req_pool_indices
            if self._fits(bs, rows[:bs], lens[:bs], draft, out, commit_lens):
                self._commit(rows, lens, draft, out, commit_lens)
        except Exception as e:  # noqa: BLE001
            self._fail(e)
            return
        if self.rank0:
            try:
                self._telemetry()
            except Exception as e:  # noqa: BLE001 - TP rank 0 alone: it must not turn the lookup off there only
                self.rank0 = False
                logger.warning("DFLASH prompt lookup telemetry off: %s: %s", type(e).__name__, str(e)[:300])

    def _telemetry(self) -> None:
        """Every LOG_EVERY verify batches: the counters copied to pinned memory without waiting, logged at a later step
        once the copy landed (an event query)."""
        if self.pending is not None and (self.event is None or self.event.query()):
            (batches, closed), self.pending = self.pending, None
            v = self.host.tolist()
            logger.info("DFLASH prompt lookup: %d verify batches, %d not taken; rows (tokens committed a row) by draft "
                        "source: lookup %d (%.3f), DFlash %d (%.3f), not taken %d (%.3f)", batches, closed,
                        *(x for s in (1, 0, 2) for x in (v[2 * s], v[2 * s + 1] / max(v[2 * s], 1))))
        if self.pending is None and self.batches >= self.next_log:
            self.next_log += LOG_EVERY
            self.host.copy_(self.stats, non_blocking=self.event is not None)
            if self.event is not None:
                self.event.record()
            self.pending = (self.batches, self.closed)

    def _fail(self, e: BaseException) -> None:
        self.on = False
        logger.warning("DFLASH prompt lookup off: %s: %s", type(e).__name__, str(e)[:300])


def create(worker: Any) -> Optional[PromptLookup]:
    """DFlashWorkerV2.init_cuda_graphs, last, on every TP rank: the lookup, or None, decided from what every rank shares
    (the configuration, the request pool's shape) and the setup's result, which the ranks agree on."""
    cfg = hooks.get_config()
    if not (hooks.STATE.active and cfg.enabled and cfg.ngram):
        return None
    lookup, why, t0 = None, "", time.time()
    try:
        from sglang.srt.runtime_context import get_parallel

        pool = worker.model_runner.req_to_token_pool.req_to_token
        if get_parallel().attn_dp_enabled:
            why = "DP attention"
        elif pool.numel() * 4 > MAX_BYTES:
            why = f"a {pool.shape[0]} x {pool.shape[1]} history"
    except Exception as e:  # noqa: BLE001 - alike on every rank
        why = f"{type(e).__name__}: {e}"
    if not why:
        try:
            lookup = PromptLookup(worker, pool)
            lookup.warm()
        except Exception as e:  # noqa: BLE001 - agreed below
            lookup = None
            logger.warning("DFLASH prompt lookup setup failed: %s: %s", type(e).__name__, str(e)[:300])
        if not jit.agree(lookup is not None):
            lookup, why = None, "the setup failed on a rank"
    if worker._target_tp_rank == 0:
        if lookup is None:
            logger.info("DFLASH prompt lookup off (%s)", why)
        else:
            logger.info("DFLASH prompt lookup on: history %d x %d int32 (%.1f MB), matches of %d-%d tokens, greedy "
                        "verify batches; kernels ready in %.1f s", lookup.rows, lookup.width,
                        lookup.hist.numel() / 2**18, MIN_MATCH, NMAX, time.time() - t0)
    return lookup
