"""Step and prefill statistics for the DFlash worker (Open Kernel Challenge patch, read-only).

What a serving check cannot show by itself: how GPU time splits between the verify steps and the prefill of new turns,
how long a prefill chunk takes per thousand tokens, how the batch size varies, whether the GPU ever waits for the host,
and what the expert stage of a large (eager) prefill costs per layer.  This module measures those with CUDA events and
prints them; it changes nothing the model computes.

* One `StepStats` per worker, on the target's TP rank 0 only (the other ranks record nothing and run no extra code).
* `begin(batch)` / `end()` bracket `forward_batch_generation`; `mark()` sits between the draft forward and the target
  verify.  Each bracket records two or three timing events on the current stream; nothing ever waits for the device:
  a step is read only once its last event reports done (`Event.query()`), one or more steps later, and the idle flush
  reads whatever has finished when the scheduler goes idle.  Events are pooled and reused.
* Nothing is recorded while a CUDA graph is being captured, so a capture never contains these events.
* Prefill forwards above `_SAMPLE_MIN_T` tokens run eagerly (the breakable prefill graphs cover up to 2,048 tokens), and
  for those the attention, the expert stage (pooler, router and the routed experts) and the reduction (the all-reduce and
  the unpooler) of two layers, one sliding and one full, are bracketed as well.  Smaller prefills replay a graph, so only
  their whole forward is timed.
* Lines: `MUSE-STEP ...` (cumulative; at verify iteration 32, then every 64, and once more when the scheduler goes idle),
  and the summary component `steps` in `MUSE-SUMMARY`.
* The first exception turns the statistics off for the run (`MUSE-STEP disabled after ...`); the step goes on.

Switch: `_STEPS_ON` (serving/tools/okc_flip.py `step-stats-off`), or SGLANG_MUSE_OKC_STEPS=0; the package switch
SGLANG_MUSE_OKC turns it off with everything else.
"""

from __future__ import annotations

import collections
import time

from sglang.srt.layers.muse_spark_okc import _switch, enabled as _pkg_enabled, note

_STEPS_ON = False  # the default of SGLANG_MUSE_OKC_STEPS when unset
_PRINT_FIRST = 32  # verify iterations before the first MUSE-STEP line (the drafting reports use the same cadence)
_PRINT_EVERY = 64
_SAMPLE_MIN_T = 2049  # prefill forwards above the breakable graphs' largest bucket (2,048) run eagerly
_MAX_PENDING = 256  # steps whose events have not finished yet; beyond this the oldest are dropped (counted)
_BS_BINS = ((1, 1), (2, 3), (4, 7), (8, 15), (16, 16), (17, 31), (32, 32))
_T_BINS = (("le2k", 0, 2048), ("2k-8k", 2049, 8191), ("ge8k", 8192, 1 << 40))


def steps_enabled() -> bool:
    return _pkg_enabled() and _switch("SGLANG_MUSE_OKC_STEPS", _STEPS_ON)


def _now() -> float:
    return time.perf_counter()


def _t_bin(tokens: int) -> str:
    for name, lo, hi in _T_BINS:
        if lo <= tokens <= hi:
            return name
    return _T_BINS[-1][0]


class _Mode:
    __slots__ = ("n", "gpu", "draft", "host", "gap", "tok")

    def __init__(self) -> None:
        self.n, self.gpu, self.draft, self.host, self.gap, self.tok = 0, 0.0, 0.0, 0.0, 0.0, 0

    def text(self, name: str) -> str:
        if not self.n:
            return "%s n=0" % name
        n = float(self.n)
        part = "%s n=%d gpu_ms=%.2f" % (name, self.n, self.gpu / n)
        if self.draft:
            part += " draft_ms=%.2f" % (self.draft / n)
        part += " host_ms=%.2f gap_ms=%.2f tok=%d" % (self.host / n, self.gap / n, round(self.tok / n))
        return part


class StepStats:
    """Per-worker statistics (target TP rank 0).  Every public method swallows its own failures."""

    def __init__(self, torch_mod, *, every: int = _PRINT_EVERY, first: int = _PRINT_FIRST) -> None:
        self.torch = torch_mod
        self.every = max(1, int(every))
        self.next_at = max(1, int(first))
        self.dead = False
        self.sampling = False  # True only inside an eager prefill forward; read by the layer wrappers
        self.sample = None  # the current forward's [(layer label, part, start event, end event)]
        self.layers = ""  # which layers the wrappers bracket, for the line
        self._free = []
        self._pending = collections.deque()
        self._cur = None
        self._last_end = None  # end event of the last harvested step (for the gap before the next one)
        self._last_begin_host = None
        self.modes = {"verify": _Mode(), "extend": _Mode()}
        self.ext_bins = {name: [0, 0.0, 0] for name, _, _ in _T_BINS}  # n, gpu ms, tokens
        self.parts = {}  # (t bin, layer label, part) -> [n, ms]
        self.parts_tok = {}  # t bin -> [sampled prefills, their tokens]
        self.bs_hist = [0] * len(_BS_BINS)
        self.verify_begun = 0
        self.harvested = 0
        self.reported_at = 0
        self.dropped = 0
        self.span_ms = 0.0  # device time from the first harvested start to the last harvested end
        self.wall_n, self.wall_s = 0, 0.0  # host time between consecutive begin() calls

    # ---- events ------------------------------------------------------------------------------------------
    def _event(self):
        if self._free:
            return self._free.pop()
        return self.torch.cuda.Event(enable_timing=True)

    def _record(self):
        ev = self._event()
        ev.record()
        return ev

    def _capturing(self) -> bool:
        return bool(self.torch.cuda.is_current_stream_capturing())

    def _disable(self, exc: Exception) -> None:
        self.dead = True
        self.sampling = False
        self.sample = None
        self._cur = None
        print("MUSE-STEP disabled after %s: %s" % (type(exc).__name__, str(exc)[:200]), flush=True)

    # ---- the bracket ---------------------------------------------------------------------------------------
    def begin(self, batch) -> None:
        self._cur = None
        self.sampling = False
        self.sample = None
        if self.dead:
            return
        try:
            mode_ = batch.forward_mode
            if mode_.is_idle() or self._capturing():
                return
            extend = bool(mode_.is_extend() or getattr(batch, "is_extend_in_batch", False))
            if extend:
                lens = getattr(batch, "extend_lens", None)
                tokens = int(sum(lens)) if lens else int(getattr(batch, "extend_num_tokens", 0) or 0)
                bs = len(batch.reqs)
            else:
                bs = len(batch.seq_lens)
                tokens = bs * int(getattr(batch.spec_info, "draft_token_num", 0) or 0)
            now = _now()
            if self._last_begin_host is not None:
                self.wall_n += 1
                self.wall_s += now - self._last_begin_host
            self._last_begin_host = now
            if extend and tokens >= _SAMPLE_MIN_T:
                self.sample = []
                self.sampling = True
            self._cur = {"mode": "extend" if extend else "verify", "bs": bs, "tok": tokens, "h0": now,
                         "start": self._record(), "mid": None}
            if not extend:
                self.verify_begun += 1
        except Exception as exc:  # noqa: BLE001 - statistics must never break the step
            self._disable(exc)

    def mark(self) -> None:
        cur = self._cur
        if cur is None or self.dead or cur["mid"] is not None:
            return
        try:
            cur["mid"] = self._record()
        except Exception as exc:  # noqa: BLE001
            self._disable(exc)

    def end(self) -> None:
        cur, self._cur = self._cur, None
        self.sampling = False
        if cur is None or self.dead:
            self.sample = None
            return
        try:
            cur["end"] = self._record()
            cur["host"] = _now() - cur["h0"]
            cur["sample"], self.sample = self.sample, None
            self._pending.append(cur)
            while len(self._pending) > _MAX_PENDING:
                self._release(self._pending.popleft())
                self.dropped += 1
            self.poll()
            if self.verify_begun >= self.next_at:
                while self.next_at <= self.verify_begun:
                    self.next_at += self.every
                self.report()
        except Exception as exc:  # noqa: BLE001
            self._disable(exc)

    # ---- the layer wrappers ----------------------------------------------------------------------------
    def bracket(self, label: str, part: str, fn):
        """Wrap a bound method: time it when an eager prefill is being sampled, call it plainly otherwise."""
        stats = self

        def wrapped(*args, **kwargs):
            if not stats.sampling or stats.sample is None:
                return fn(*args, **kwargs)
            try:
                if stats._capturing():
                    return fn(*args, **kwargs)
                ev0 = stats._record()
            except Exception as exc:  # noqa: BLE001
                stats._disable(exc)
                return fn(*args, **kwargs)
            out = fn(*args, **kwargs)
            try:
                if stats.sample is not None:
                    stats.sample.append((label, part, ev0, stats._record()))
            except Exception as exc:  # noqa: BLE001
                stats._disable(exc)
            return out

        wrapped.__wrapped__ = fn
        return wrapped

    def install(self, model) -> str:
        """Bracket one sliding and one full MoE decoder layer of the target model; returns what was wrapped."""
        picked = {}
        for module in model.modules():
            if type(module).__name__ != "MuseSpark1xDecoderLayer" or not getattr(module, "is_moe_layer", False):
                continue
            attn = getattr(getattr(module, "self_attn", None), "attn", None)
            kind = "full" if getattr(attn, "sliding_window_size", -1) == -1 else "sliding"
            if kind in picked:
                continue
            mlp = module.mlp
            if not all(callable(getattr(mlp, n, None)) for n in ("_forward_experts", "_reduce_and_unpool")):
                continue
            label = "L%d" % int(getattr(module, "layer_idx", -1))
            module.self_attn.forward = self.bracket(label, "attn", module.self_attn.forward)
            mlp._forward_experts = self.bracket(label, "moe", mlp._forward_experts)
            mlp._reduce_and_unpool = self.bracket(label, "reduce", mlp._reduce_and_unpool)
            picked[kind] = label
            if len(picked) == 2:
                break
        self.layers = " ".join("%s=%s" % (k, picked[k]) for k in ("sliding", "full") if k in picked) or "none"
        return self.layers

    # ---- reading finished steps ------------------------------------------------------------------------
    def _release(self, rec) -> None:
        for key in ("start", "mid", "end"):
            ev = rec.get(key)
            if ev is not None and ev is not self._last_end:
                self._free.append(ev)
        for _, _, a, b in rec.get("sample") or ():
            self._free.extend((a, b))

    def poll(self) -> None:
        while self._pending and self._pending[0]["end"].query():
            rec = self._pending.popleft()
            m = self.modes[rec["mode"]]
            gpu = rec["start"].elapsed_time(rec["end"])
            m.n += 1
            m.gpu += gpu
            m.host += rec["host"] * 1e3
            m.tok += rec["tok"]
            if rec["mid"] is not None:
                m.draft += rec["start"].elapsed_time(rec["mid"])
            gap = max(0.0, self._last_end.elapsed_time(rec["start"])) if self._last_end is not None else 0.0
            m.gap += gap
            self.span_ms += gap + gpu  # device time from the first read step's start to the last one's end
            if rec["mode"] == "verify":
                for i, (lo, hi) in enumerate(_BS_BINS):
                    if lo <= rec["bs"] <= hi:
                        self.bs_hist[i] += 1
                        break
            else:
                b = self.ext_bins[_t_bin(rec["tok"])]
                b[0] += 1
                b[1] += gpu
                b[2] += rec["tok"]
            tb = _t_bin(rec["tok"])
            if rec.get("sample"):
                acc_t = self.parts_tok.setdefault(tb, [0, 0])
                acc_t[0] += 1
                acc_t[1] += rec["tok"]
            for label, part, a, b2 in rec.get("sample") or ():
                acc = self.parts.setdefault((tb, label, part), [0, 0.0])
                acc[0] += 1
                acc[1] += a.elapsed_time(b2)
            old_end = self._last_end
            self._last_end = rec["end"]
            rec["end"] = None  # kept as _last_end; the rest returns to the pool
            self._release(rec)
            if old_end is not None:
                self._free.append(old_end)
            self.harvested += 1

    # ---- text --------------------------------------------------------------------------------------------
    def text(self) -> str:
        busy = sum(m.gpu for m in self.modes.values())
        wall = self.wall_s / self.wall_n * 1e3 if self.wall_n else 0.0
        head = "iters=%d read=%d pending=%d dropped=%d" % (self.verify_begun, self.harvested, len(self._pending), self.dropped)
        modes = " | ".join(self.modes[k].text(k) for k in ("verify", "extend"))
        util = "host_iter_ms=%.2f gpu_busy=%.0f%% of %.1fs" % (
            wall, (100.0 * busy / self.span_ms) if self.span_ms > 0 else 0.0, self.span_ms / 1e3)
        bs = " ".join("%s:%d" % ("%d" % lo if lo == hi else "%d-%d" % (lo, hi), c)
                      for (lo, hi), c in zip(_BS_BINS, self.bs_hist) if c)
        ext = " ".join("%s n=%d ms=%.1f ms_per_ktok=%.2f" % (name, b[0], b[1] / b[0], 1e3 * b[1] / max(1, b[2]))
                       for name, b in self.ext_bins.items() if b[0])
        return "%s | %s | %s | bs [%s] | prefill [%s]" % (head, modes, util, bs or "-", ext or "-")

    def parts_text(self) -> str:
        if not self.parts:
            return "none yet (%s)" % self.layers
        rows = []
        for tb in [name for name, _, _ in _T_BINS]:
            labels = sorted({k[1] for k in self.parts if k[0] == tb})
            for label in labels:
                cells = []
                for part in ("attn", "moe", "reduce"):
                    acc = self.parts.get((tb, label, part))
                    if acc:
                        cells.append("%s %.2f" % (part, acc[1] / acc[0]))
                n = max(acc[0] for k, acc in self.parts.items() if k[0] == tb and k[1] == label)
                nt = self.parts_tok.get(tb, [0, 0])
                rows.append("%s %s x%d T=%d: %s" % (tb, label, n, round(nt[1] / nt[0]) if nt[0] else 0, " ".join(cells)))
        return "; ".join(rows) + " (ms per layer call; %s)" % self.layers

    def summary_text(self) -> str:
        v, e = self.modes["verify"], self.modes["extend"]
        busy = v.gpu + e.gpu
        return "verify %d x %.2f ms, extend %d x %.1f ms, prefill share %.0f%%, host_iter %.2f ms, gpu_busy %.0f%%" % (
            v.n, v.gpu / v.n if v.n else 0.0, e.n, e.gpu / e.n if e.n else 0.0,
            100.0 * e.gpu / busy if busy else 0.0, self.wall_s / self.wall_n * 1e3 if self.wall_n else 0.0,
            100.0 * busy / self.span_ms if self.span_ms > 0 else 0.0)

    def report(self) -> None:
        self.reported_at = self.harvested
        print("MUSE-STEP %s" % self.text(), flush=True)
        print("MUSE-STEP prefill parts %s" % self.parts_text(), flush=True)

    def flush(self) -> None:
        """The scheduler went idle: read every finished step and print once if anything new came in."""
        if self.dead:
            return
        try:
            self.poll()
            if self.harvested > self.reported_at:
                self.report()
        except Exception as exc:  # noqa: BLE001
            self._disable(exc)


def create(torch_mod, *, tp_rank: int, model=None):
    """The worker's statistics object, or None (another rank, switched off, no CUDA, or a failure)."""
    if tp_rank != 0 or not steps_enabled():
        return None
    try:
        if not torch_mod.cuda.is_available():
            return None
        stats = StepStats(torch_mod)
        layers = stats.install(model) if model is not None else "none"
        note("steps", lambda: stats.summary_text() if not stats.dead else "disabled")
        print("MUSE-STEP on: events per step on rank 0, prefill parts on %s" % layers, flush=True)
        return stats
    except Exception as exc:  # noqa: BLE001
        print("MUSE-STEP disabled after %s: %s" % (type(exc).__name__, str(exc)[:200]), flush=True)
        return None


def idle_flush(worker) -> None:
    """The scheduler is idle (the burst is over): print the statistics once. `worker` may be None."""
    try:
        stats = getattr(worker, "_okc_steps", None)
        if stats is not None:
            stats.flush()
    except Exception:  # noqa: BLE001 - housekeeping must never break the scheduler
        pass
