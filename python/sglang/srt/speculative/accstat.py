"""ACCSTAT: logging-only DFlash acceptance statistics.

Nothing here feeds back into serving. It reads values a verify step has already
produced and never writes a tensor that the model, the drafter, the verifier or
the scheduler reads, so the tokens drafted, verified and returned are stock's.

Host side, on every DFlash verify step: the per-request accepted-draft counts
that the scheduler has already copied to the host (``result.accept_lens``) are
tallied into histograms keyed by the step's batch size. Pure Python, no device
access.

Device side, only for sampled (non-greedy) rows of a selector drafter (DFlash2)
whose sampler is folded into the draft cuda graph: the selector writes its
proposal distribution over the top-K candidates into the static buffer
``q_out``, which the worker already reads after the replay. The probability of
each proposed token is binned on the GPU by a few small kernels issued after
the step's own work, outside any captured graph. The bins are copied to pinned
host memory asynchronously, at most every ``CONF_COPY_EVERY`` steps, and the
host reads a copy only once its event reports done (``Event.query``, which
never waits). All-greedy batches add no device work at all: greedy rows get a
one-hot ``q_out`` from inside the graph, so they carry no confidence.

Output: cumulative summary lines that start with ``ACCSTAT``, logged from TP
rank 0 every ``PRINT_EVERY`` verify steps, once the server has been idle for
``IDLE_FLUSH_S`` seconds, and at interpreter exit. Every line stands alone.
"""

from __future__ import annotations

import atexit
import logging
import time
from typing import Any, Callable, List, Optional, Sequence

import torch

logger = logging.getLogger(__name__)

VERSION = 1
PRINT_EVERY = 200  # host verify steps between periodic summaries
CONF_COPY_EVERY = 200  # device steps between async copies of the confidence bins
IDLE_FLUSH_S = 1.0  # print once the scheduler has been fully idle this long
NUM_DEC = 10  # confidence deciles: floor(10 * p), with p == 1.0 in the top one
BUCKET_UPPER = (1, 4, 16, 32)  # batch-size buckets 1, 2-4, 5-16, 17-32, then 33+
BUCKET_LABELS = ("1", "2-4", "5-16", "17-32", "33+")
NUM_BUCKETS = len(BUCKET_LABELS)
_ALWAYS_SHOWN = len(BUCKET_UPPER)  # 33+ is shown only if it was ever seen


def bucket_index(bs: int) -> int:
    for i, upper in enumerate(BUCKET_UPPER):
        if bs <= upper:
            return i
    return len(BUCKET_UPPER)


def _rate(num: int, den: int) -> str:
    return f"{num / den:.3f}" if den > 0 else "-"


class AccStat:
    """Cumulative acceptance tallies for one process (the TP rank 0 scheduler)."""

    def __init__(self, emit: Optional[Callable[[str], None]] = None) -> None:
        self._emit = emit or logger.info
        nb = NUM_BUCKETS
        # Host tallies. hist[b][k]: live request-rows in bucket b that accepted
        # k draft tokens (k = 0 .. width-1; committed tokens are k + 1).
        self.width = 0
        self.hist: List[List[int]] = [[] for _ in range(nb)]
        self.steps = [0] * nb  # verify steps, bucketed by rows in the step
        self.rows = [0] * nb  # live request-rows tallied
        self.skipped = [0] * nb  # rows of requests already finished or retracted
        self.acc_sum = [0] * nb  # sum of accepted drafts over live rows
        self.greedy = [0] * nb  # live rows with greedy sampling (top_k <= 1)
        self.out_of_range = 0  # accept counts outside 0..width-1 (clamped)
        self.host_steps = 0
        self._dirty = False
        self._idle_since: Optional[float] = None
        self.disabled_reason: Optional[str] = None

        # Drafter description, filled from the worker on its first decode step.
        self.drafter: Optional[str] = None
        self.sampler = "none"
        self.selector_top_k: Optional[int] = None
        self._conf_possible = False
        self.conf_unavailable = "na:unknown"

        # Device-side confidence bins: [bucket, position, decile] x (t, r, a).
        self.gpu_steps = 0
        self.conf_steps = 0  # device steps that added confidence bins
        self.conf_error: Optional[str] = None
        self._G = 0
        self._dev_hist: Optional[torch.Tensor] = None
        self._pos: Optional[torch.Tensor] = None
        self._stream: Any = None
        self._host_bufs: List[torch.Tensor] = []
        self._events: List[Any] = []
        self._buf_step = [-1, -1]
        self._buf_conf_steps = [0, 0]
        self._next_buf = 0
        self._dev_dirty = False
        self.conf_host: Optional[List[List[int]]] = None
        self.conf_host_step = -1
        self.conf_host_conf_steps = 0

    # ------------------------------------------------------------------ host
    def _grow(self, width: int) -> None:
        for h in self.hist:
            h.extend([0] * (width - len(h)))
        self.width = width

    def record_verify(
        self, reqs: Sequence[Any], num_accepted: Sequence[int], width: int
    ) -> None:
        """One verify step. ``num_accepted[i]`` is row i's accepted draft count."""
        n_rows = len(num_accepted)
        if n_rows == 0:
            return
        width = int(width)
        if width > self.width:
            self._grow(width)
        top = width - 1
        b = bucket_index(n_rows)
        h = self.hist[b]
        live = acc = greedy = skipped = 0
        for req, n in zip(reqs, num_accepted):
            if req.is_retracted or req.finished():
                skipped += 1
                continue
            if n < 0 or n > top:
                self.out_of_range += 1
                n = 0 if n < 0 else top
            h[n] += 1
            acc += n
            live += 1
            sp = req.sampling_params
            if sp is None or sp.top_k <= 1:
                greedy += 1
        self.steps[b] += 1
        self.rows[b] += live
        self.skipped[b] += skipped
        self.acc_sum[b] += acc
        self.greedy[b] += greedy
        self.host_steps += 1
        self._dirty = True
        self._idle_since = None
        if self.host_steps % PRINT_EVERY == 0:
            self.flush("periodic")

    def on_idle(self, now: Optional[float] = None) -> None:
        now = time.monotonic() if now is None else now
        if self._idle_since is None:
            self._idle_since = now
            # The GPU is idle; start the final copy so it is done by flush time.
            if self._dev_dirty:
                self._start_copy()
            return
        if self._dirty and now - self._idle_since >= IDLE_FLUSH_S:
            self.flush("idle")

    def on_exit(self) -> None:
        if self._dirty:
            self.flush("exit")

    # ---------------------------------------------------------------- device
    def note_worker(self, worker: Any) -> None:
        draft_model = getattr(worker, "draft_model", None)
        sampler = getattr(worker, "_draft_sampler", None)
        selector = getattr(worker, "selector", None)
        self.drafter = type(draft_model).__name__ if draft_model is not None else "?"
        self.sampler = type(sampler).__name__.strip("_") if sampler is not None else "none"
        self.selector_top_k = getattr(selector, "top_k", None)
        has_buffers = all(
            hasattr(sampler, name) for name in ("q_out", "candidate_out", "greedy_mask", "out")
        )
        self._conf_possible = selector is not None and has_buffers
        if self._conf_possible:
            self.conf_unavailable = "na:no-sampled-rows"
        elif selector is not None:
            self.conf_unavailable = "na:selector-not-in-graph"
        else:
            self.conf_unavailable = "na:plain-head"

    def record_dflash_step(
        self,
        worker: Any,
        *,
        bs: int,
        accept_len: torch.Tensor,
        draft_graph_ran: bool,
        sampling_info: Any,
    ) -> None:
        if self.drafter is None:
            self.note_worker(worker)
        self.gpu_steps += 1
        if (
            self._conf_possible
            and self.conf_error is None
            and draft_graph_ran
            and sampling_info is not None
            and not sampling_info.is_all_greedy
            and not (accept_len.is_cuda and torch.cuda.is_current_stream_capturing())
        ):
            sampler = worker._draft_sampler
            g = int(worker.block_size) - 1
            try:
                self._record_conf(
                    q=sampler.q_out[:bs],
                    cand=sampler.candidate_out[:bs],
                    tokens=sampler.out[: bs * g].view(bs, g),
                    accept_len=accept_len,
                    greedy_mask=sampler.greedy_mask[:bs],
                    bucket=bucket_index(bs),
                )
            except Exception as e:  # never let logging break serving
                self._fail_conf(e)
        # Aligned with PRINT_EVERY so a periodic line can carry this step's copy.
        if self._dev_dirty and self.gpu_steps % CONF_COPY_EVERY == 0:
            self._start_copy()

    def _alloc(self, g: int, device: torch.device) -> None:
        with torch.inference_mode(False):
            self._dev_hist = torch.zeros(
                (NUM_BUCKETS * g * NUM_DEC, 3), dtype=torch.int64, device=device
            )
            self._pos = torch.arange(g, dtype=torch.int64, device=device).view(1, g)
            pin = device.type == "cuda"
            self._host_bufs = [
                torch.zeros((NUM_BUCKETS * g * NUM_DEC, 3), dtype=torch.int64, pin_memory=pin)
                for _ in range(2)
            ]
        self._events = [
            torch.get_device_module(device).Event() if pin else None for _ in range(2)
        ]
        self._G = g

    def _record_conf(
        self,
        *,
        q: torch.Tensor,  # [bs, G, K] proposal distribution per position
        cand: torch.Tensor,  # [bs, G, K] candidate token ids
        tokens: torch.Tensor,  # [bs, G] proposed draft tokens
        accept_len: torch.Tensor,  # [bs] accepted draft count
        greedy_mask: torch.Tensor,  # [bs] True for greedy rows (one-hot q)
        bucket: int,
    ) -> None:
        bs, g = tokens.shape
        if self._dev_hist is None:
            self._alloc(g, tokens.device)
        elif g != self._G:
            raise RuntimeError(f"draft width changed from {self._G} to {g}")
        if tokens.device.type == "cuda":
            self._stream = torch.cuda.current_stream(tokens.device)
        # p = q of the proposed token; tokens are drawn from cand, ids are distinct.
        p = (q * cand.eq(tokens.unsqueeze(-1))).sum(dim=-1)
        dec = (p * NUM_DEC).to(torch.int64).clamp_(0, NUM_DEC - 1)
        a = accept_len.to(torch.int64).view(bs, 1)
        pos = self._pos
        # Draft position j (0-based) was reached iff j <= accept_len, accepted iff j < accept_len.
        w = greedy_mask.logical_not().to(torch.int64).view(bs, 1)
        vals = torch.stack(
            (w.expand(bs, g), pos.le(a).to(torch.int64) * w, pos.lt(a).to(torch.int64) * w),
            dim=-1,
        )
        idx = (pos + bucket * g) * NUM_DEC + dec  # always in range: dec and pos are bounded
        self._dev_hist.index_add_(0, idx.reshape(-1), vals.reshape(-1, 3))
        self.conf_steps += 1
        self._dev_dirty = True

    def _start_copy(self) -> None:
        if self._dev_hist is None or self.conf_error is not None:
            return
        try:
            slot = self._next_buf
            self._next_buf ^= 1
            buf, event = self._host_bufs[slot], self._events[slot]
            if event is None:  # CPU tensors (tests): plain copy
                buf.copy_(self._dev_hist)
            else:
                # On the stream that did the updates, so the copy is ordered after them.
                with torch.cuda.stream(self._stream):
                    buf.copy_(self._dev_hist, non_blocking=True)
                    event.record()
            self._buf_step[slot] = self.gpu_steps
            self._buf_conf_steps[slot] = self.conf_steps
            self._dev_dirty = False
        except Exception as e:
            self._fail_conf(e)

    def _poll_conf(self) -> None:
        """Adopt the newest finished copy. Never waits on the device."""
        best = -1
        for slot in range(len(self._host_bufs)):
            if self._buf_step[slot] <= self.conf_host_step:
                continue
            event = self._events[slot]
            if event is not None and not event.query():
                continue
            if best < 0 or self._buf_step[slot] > self._buf_step[best]:
                best = slot
        if best >= 0:
            self.conf_host = self._host_bufs[best].tolist()
            self.conf_host_step = self._buf_step[best]
            self.conf_host_conf_steps = self._buf_conf_steps[best]

    def _fail_conf(self, e: Exception) -> None:
        if self.conf_error is None:
            self.conf_error = type(e).__name__
            logger.warning("ACCSTAT confidence bins off after %r; accept stats continue.", e)

    # ---------------------------------------------------------------- output
    def format_lines(self, why: str) -> List[str]:
        head = f"ACCSTAT v{VERSION}"
        width = self.width
        if self.conf_error is not None:
            conf = f"off:{self.conf_error}"
        elif self.conf_steps > 0:
            conf = "on"
        else:
            conf = self.conf_unavailable
        drafter = f"{self.drafter or '?'}/{self.sampler}"
        if self.selector_top_k is not None:
            drafter += f"/k{self.selector_top_k}"
        parts = [
            f"{head} acc why={why} step={self.host_steps} bins=acc0..{max(width - 1, 0)}"
            f" drafter={drafter} conf={conf} oor={self.out_of_range}"
        ]
        for b in range(NUM_BUCKETS):
            if b >= _ALWAYS_SHOWN and self.steps[b] == 0:
                continue
            n = self.rows[b]
            mean = f"{self.acc_sum[b] / n:.3f}" if n else "-"
            hist = ",".join(map(str, self.hist[b])) if self.hist[b] else "-"
            parts.append(
                f"bs={BUCKET_LABELS[b]} st={self.steps[b]} n={n} sk={self.skipped[b]}"
                f" g={self.greedy[b]} mean={mean} h={hist}"
            )
        # The acc line goes last: it is the one that matters most in a truncated log tail.
        return self._format_conf_lines(why, head) + [" | ".join(parts)]

    def _format_conf_lines(self, why: str, head: str) -> List[str]:
        data, g = self.conf_host, self._G
        if data is None or g == 0:
            return []
        lines = []
        for b in range(NUM_BUCKETS):
            base = b * g * NUM_DEC
            cells = data[base : base + g * NUM_DEC]
            if not any(c[0] for c in cells):
                continue
            grid = [[cells[j * NUM_DEC + d] for d in range(NUM_DEC)] for j in range(g)]
            by_dec = [
                _rate(sum(grid[j][d][2] for j in range(g)), sum(grid[j][d][1] for j in range(g)))
                for d in range(NUM_DEC)
            ]
            by_pos = [
                _rate(sum(c[2] for c in grid[j]), sum(c[1] for c in grid[j])) for j in range(g)
            ]
            t, r, a = (
                ";".join(",".join(str(c[k]) for c in grid[j]) for j in range(g)) for k in range(3)
            )
            lines.append(
                f"{head} conf why={why} step={self.host_steps} snap={self.conf_host_step}"
                f" csteps={self.conf_host_conf_steps} src=selector_q bs={BUCKET_LABELS[b]}"
                f" n={sum(c[0] for c in grid[0])} dec=0..{NUM_DEC - 1} pos=1..{g}"
                f" rate_dec={','.join(by_dec)} rate_pos={','.join(by_pos)}"
                f" t={t} r={r} a={a}"
            )
        return lines

    def flush(self, why: str) -> None:
        try:
            self._poll_conf()
        except Exception as e:  # e.g. at exit, after the device is gone
            self._fail_conf(e)
        for line in self.format_lines(why):
            self._emit(line)
        self._dirty = False


# -------------------------------------------------------------- entry points
_STATE: Optional[AccStat] = None
_OFF = False  # not TP rank 0, or a host-side error turned the tallies off


def _get() -> Optional[AccStat]:
    global _STATE, _OFF
    if _STATE is not None or _OFF:
        return _STATE
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if parallel is None:
        return None  # context not published yet; decide on a later call
    if int(parallel.tp_rank) != 0:
        _OFF = True
        return None
    _STATE = AccStat()
    atexit.register(_safe, "on_exit")
    return _STATE


def _safe(method: str, *args: Any, **kwargs: Any) -> None:
    global _STATE, _OFF
    try:
        state = _get()
        if state is not None:
            getattr(state, method)(*args, **kwargs)
    except Exception as e:  # never let logging break serving
        _OFF, _STATE = True, None
        logger.warning("ACCSTAT disabled after %r in %s.", e, method)


def accstat_record_verify(reqs: Sequence[Any], num_accepted: Sequence[int], width: int) -> None:
    """Scheduler, per DFlash verify step, with accept counts already on the host."""
    if not _OFF:
        _safe("record_verify", reqs, num_accepted, width)


def accstat_dflash_decode_step(worker: Any, **kwargs: Any) -> None:
    """DFlash worker, at the end of a decode step, after all of the step's work."""
    if not _OFF:
        _safe("record_dflash_step", worker, **kwargs)


def accstat_on_idle() -> None:
    """Scheduler, on each fully idle loop iteration."""
    if not _OFF:
        _safe("on_idle")
