"""Speculative-decoding acceptance and batch-mode timing log (SGLANG_LOG_SPEC_ACCEPT_STATS, off). Host counters only, no GPU sync.

Logs one "[paldee-stats]" line per bucket every LOG_INTERVAL_S seconds, cumulative since process start:
  - per-position acceptance: S_j = P(at least j drafted tokens accepted), from the per-request correct-draft
    counts the scheduler already holds on the host, and E = 1 + sum S_j (tokens per verify step);
  - the share of verify steps that took the greedy sharded-argmax path (low means sampled or penalised traffic);
  - time share by batch mode. The time between two consecutive result synchronizations is attributed to the
    batch that just completed (the GPU period when the pipeline is full). Gaps above IDLE_CUTOFF_S are idle
    and excluded. This is an estimate, not a profile.
The bucket is the decode batch size rounded up to a power of two (1, 2, 4, 8, ...).
"""

import logging
import time

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

ENABLED = envs.SGLANG_LOG_SPEC_ACCEPT_STATS.get()

LOG_INTERVAL_S = 30.0
IDLE_CUTOFF_S = 2.0
_MAX_DRAFTS = 15


def _bucket(bs):
    return 1 << max(0, int(bs) - 1).bit_length()


class _Buckets:
    def __init__(self):
        self.hist = [0] * (_MAX_DRAFTS + 1)  # steps with exactly k correct drafts
        self.decode_s = 0.0
        self.decode_n = 0
        self.prefill_s = 0.0
        self.prefill_n = 0
        self.prefill_tokens = 0
        self.prefill_reqs = 0


_STATE = {"last": None, "log": time.monotonic(), "bs": 1, "buckets": {}, "fast": 0, "full": 0}


def _get(edge):
    return _STATE["buckets"].setdefault(edge, _Buckets())


def on_batch_done(mode, num_reqs, num_tokens=0, log=False):
    """Call right after a batch's results are on the host; mode is "prefill" or "decode"."""
    now = time.monotonic()
    last = _STATE["last"]
    _STATE["last"] = now
    if mode == "decode":
        _STATE["bs"] = num_reqs
    edge = _bucket(_STATE["bs"])
    if last is not None and now - last <= IDLE_CUTOFF_S:
        b = _get(edge)
        if mode == "decode":
            b.decode_s += now - last
            b.decode_n += 1
        else:
            b.prefill_s += now - last
            b.prefill_n += 1
            b.prefill_tokens += num_tokens
            b.prefill_reqs += num_reqs
    if log and now - _STATE["log"] >= LOG_INTERVAL_S:
        _STATE["log"] = now
        _emit()


def on_verify_path(fast):
    """fast: the verify step took the greedy sharded-argmax path (no full-vocab logits)."""
    _STATE["fast" if fast else "full"] += 1


def on_decode(num_reqs, correct_drafts):
    """correct_drafts: per-request number of accepted drafted tokens (the bonus token excluded)."""
    hist = _get(_bucket(num_reqs)).hist
    for k in correct_drafts:
        hist[min(k, _MAX_DRAFTS)] += 1


def _emit():
    total_steps = _STATE["fast"] + _STATE["full"]
    if total_steps:
        logger.info(
            "[paldee-stats] verify steps on the greedy fast path: %.3f of %d",
            _STATE["fast"] / total_steps,
            total_steps,
        )
    for edge in sorted(_STATE["buckets"]):
        b = _STATE["buckets"][edge]
        n = sum(b.hist)
        if n == 0 and b.prefill_n == 0:
            continue
        surv = []
        tail = n
        for j in range(1, _MAX_DRAFTS + 1):
            tail -= b.hist[j - 1]
            surv.append(tail / n if n else 0.0)
        while surv and surv[-1] == 0.0:
            surv.pop()
        total = b.decode_s + b.prefill_s
        share = b.prefill_s / total if total > 0 else 0.0
        logger.info(
            "[paldee-stats] bs<=%d steps=%d E=%.2f S_j=%s | prefill_share=%.3f decode_ms=%.1f (n=%d) "
            "prefill_ms=%.1f (n=%d, reqs/batch=%.2f, tok/batch=%.0f)",
            edge,
            n,
            1.0 + sum(surv),
            [round(s, 3) for s in surv],
            share,
            1e3 * b.decode_s / max(b.decode_n, 1),
            b.decode_n,
            1e3 * b.prefill_s / max(b.prefill_n, 1),
            b.prefill_n,
            b.prefill_reqs / max(b.prefill_n, 1),
            b.prefill_tokens / max(b.prefill_n, 1),
        )
