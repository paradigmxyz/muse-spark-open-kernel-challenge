from __future__ import annotations
import logging
import time
from typing import Optional
import torch
from sglang.srt.environ import envs
from sglang.kernels.ops.moe import muse_spark_moe_p1 as p1
from sglang.srt.layers.muse_spark import muse_spark_xray
logger = logging.getLogger(__name__)
_PIN_MAX_SLOWDOWN, _GRAPH_TOKENS, _GUARD_BYTES, _CANARY = 1.25, 256, 64 * 1024, 0xA5
_RECHECK_AT, _GUARDS, _CALLS = frozenset((1, 1_000, 100_000)), [], [0]
class GuardedBuffers:  # canary-banded allocations; checked after graph capture by recheck_guards
    def __init__(self, device):
        self.device = device
        self.raws: list[torch.Tensor] = []
    def alloc(self, shape: tuple[int, ...], dtype: torch.dtype, zero: bool = False) -> torch.Tensor:
        nbytes = torch.Size(shape).numel() * dtype.itemsize
        raw = torch.full((2 * _GUARD_BYTES + nbytes,), _CANARY, dtype=torch.uint8, device=self.device)
        self.raws.append(raw)
        buf = raw[_GUARD_BYTES : _GUARD_BYTES + nbytes].view(dtype).view(shape)
        return buf.zero_() if zero else buf
    def intact(self) -> bool:
        return all(bool((r[:_GUARD_BYTES] == _CANARY).all()) and bool((r[-_GUARD_BYTES:] == _CANARY).all()) for r in self.raws)
def relative_error(got: torch.Tensor, ref: torch.Tensor) -> float:
    ref = ref.float()
    return float((got.float() - ref).norm() / ref.norm().clamp_min(1e-30))
def pinned_moe_plans() -> dict[str, str]:
    parts = ((p.partition("=")) for p in (envs.SGLANG_MUSE_SPARK_PINNED_MOE_PLANS.get() or "").split(";"))
    return {k.strip(): v.strip() for k, sep, v in parts if sep}
def tune_budget_s() -> float:
    return envs.SGLANG_MUSE_SPARK_MOE_TUNE_BUDGET_S.get()
def register_guards(guards: GuardedBuffers) -> None:
    _GUARDS.append(guards)
def recheck_guards(num_tokens: int) -> None:  # eager prefill calls 1 / 1k / 100k: canaries intact after capture?
    if num_tokens <= _GRAPH_TOKENS or torch.cuda.is_current_stream_capturing():
        return
    _CALLS[0] += 1
    if _CALLS[0] not in _RECHECK_AT:
        return
    if not all(g.intact() for g in _GUARDS):
        logger.error("Muse MoE canary overwritten after capture (prefill call %d)", _CALLS[0])
        return
    logger.info("Muse MoE canaries intact after capture (prefill call %d, %d buffer sets)", _CALLS[0], len(_GUARDS))
MIN_TOKENS = 257
MIN_REQUESTS = 1
_TUNE_TOKENS = (768, 3072, 4096, 6144, 8192, 16384)
_SELF_TEST_CASES = ((3072, "hot"), (1024, "none"), (520, "uniform"))
_TUNE_REPS = 3
_SELF_TEST_TOL = 3e-2
def is_supported(*, hidden_size: int, intermediate_size: int) -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    if not envs.SGLANG_ENABLE_MUSE_SPARK_PREFILL_DEQ_MOE.get():
        return False
    return hidden_size % 64 == 0 and intermediate_size % 64 == 0
class PrefillDequantExperts:
    def __init__(self, device):
        self.min_tokens = MIN_TOKENS
        self.two_stream_min: Optional[int] = None
        self.guards = GuardedBuffers(device)
        self.nbytes = 0
    def applies(self, num_tokens: int, num_requests: Optional[int]) -> bool:
        return (
            not ESC[0]  # the voted P1 escape tripped: Marlin from here on
            and num_requests is not None
            and num_requests >= MIN_REQUESTS
            and self.two_stream_min is not None
            and num_tokens >= max(self.min_tokens, self.two_stream_min)
        )
    def expert_outputs(
        self,
        layer,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        compact: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return p1.expert_outputs(layer, x, topk_ids, out=out, compact=compact)
_PREPARED: dict = {}
P1_GRAPH_SAFE = False  # T3 A0 reads it (set by the all-rank vote in _tune)
ESC = [False]  # set on every rank by the voted escape (T3's trip('p1')); never by one rank alone


_EH = {}  # per device: [pinned int32 copy of P1's sticky trip flag, its D2H event (None = none in flight), sticky host bit]
def _hbuf() -> torch.Tensor:
    return torch.zeros(1, dtype=torch.int32, pin_memory=True)
def _event():
    e = torch.cuda.Event()
    e.record()
    return e
def vote_escape() -> None:  # EVERY rank, once per eager prefill forward (T3's hook), outside any try; NO host sync:
    if ESC[0]:  # already escaped on every rank (only this vote sets it)
        return
    from sglang.srt.layers.communication.muse_spark_collectives import tp_vote
    hit = 0.0  # votes the host copy an earlier forward's non-blocking D2H left (lag >= 1 forward; device flag routes depth 1)
    for d, f in p1._SAFE.items():  # empty = P1 never ran on this rank: still votes 0
        h = _EH.get(d)
        if h is None:
            h = _EH[d] = [_hbuf(), None, False]
        if h[1] is not None and h[1].query():  # landed: fold it in (query never waits)
            h[1], h[2] = None, h[2] or bool(h[0][0])
        if h[1] is None:
            h[0].copy_(f[1:], non_blocking=True)
            h[1] = _event()
        hit = max(hit, float(h[2] or p1._TRIP[d][3]))
    if tp_vote([hit])[0] > 0:
        ESC[0] = True
        from sglang.srt.managers import muse_hold_pack
        muse_hold_pack.trip("p1", RuntimeError("p1 sticky trip"))
        muse_spark_xray.record("p1-esc", "tripped: eager prefill MoE -> Marlin, P1-baked prefill graphs refused (voted)")
def esc_blocks(rows: int) -> bool:  # T3's replay predicate: no prefill graph with P1 baked (rows > 512) after the escape
    return ESC[0] and rows > 512
def prepare(layer: torch.nn.Module, group=None) -> Optional[PrefillDequantExperts]:
    key = (layer.hidden_size, layer.intermediate_size_per_partition, layer.num_local_experts, layer.top_k)
    if key not in _PREPARED:
        _PREPARED[key] = _tune(layer, PrefillDequantExperts(layer.w13_weight.device), group)
    return _PREPARED[key]
def _time_ms(fn) -> float:
    try:
        fn()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        best = float("inf")
        for _ in range(_TUNE_REPS):
            start.record()
            fn()
            end.record()
            end.synchronize()
            best = min(best, start.elapsed_time(end))
        return best
    except Exception:
        logger.warning("Muse MoE prefill P1 tune: a timing failed on this rank", exc_info=True)
        return float("inf")
def _tune_ids(layer, num_tokens: int, kind: str, gen: torch.Generator, device) -> torch.Tensor:
    start, local, total = layer.local_expert_offset, layer.num_local_experts, layer.global_num_experts
    if kind == "hot":
        hot = [start + j for j in range(4)] + [(start + local + j) % total for j in range(layer.top_k - 4)]
        return torch.tensor(hot, dtype=torch.int32, device=device).repeat(num_tokens, 1)
    weights = torch.ones(num_tokens, total, device=device)
    if kind == "none":
        weights[:, start : start + local] = 0.0
    return torch.multinomial(weights, layer.top_k, generator=gen).to(torch.int32)
def _self_test_error(layer, experts, x, scores, ids, guards: GuardedBuffers, mode: int = 2) -> float:
    ref, local = layer._marlin_expert_outputs(x, scores, ids)
    live = local >= 0
    out = guards.alloc((x.shape[0] * layer.top_k, layer.hidden_size), torch.bfloat16)
    got, got_local = experts.expert_outputs(layer, x, ids, out=out)
    for _ in range(2):
        c, slot_rows = experts.expert_outputs(layer, x, ids, compact=True)
        if not (torch.equal(got_local, local) and torch.equal(slot_rows >= 0, live)
                and torch.equal(c[slot_rows[live].long()], got[live])):
            return float("inf")
    return relative_error(got[live], ref[live]) if bool(live.any()) else 0.0
def _p1_available(layer) -> bool:
    try:
        if not p1.is_supported(layer):
            return False
        p1._jit_module()
        return True
    except Exception:
        logger.warning("Muse MoE prefill P1 unavailable on this rank", exc_info=True)
        return False
def _parse_pin(text: str) -> Optional[tuple[Optional[int], Optional[int]]]:
    sizes = text.split("/")
    try:
        on, two = (None if v.strip() == "-" else int(v) for v in sizes) if len(sizes) == 2 else (0, 0)
    except ValueError:
        on, two = 0, 0
    valid = (on in _TUNE_TOKENS and (two is None or (two in _TUNE_TOKENS and two >= on))) or (
        on is not None and two == on and MIN_TOKENS <= on < _TUNE_TOKENS[0]
    )
    if not valid:
        logger.warning("Muse MoE prefill pin %r doesn't fit this build's sizes; P1 off", text)
        return None
    return on, two
def _measure(layer, experts, pin) -> tuple[list[list[float]], list[str]]:
    device = layer.w13_weight.device
    times = [[float("inf")] * 3 for _ in _TUNE_TOKENS]
    failures: list[str] = []
    if not _p1_available(layer):
        return times, ["P1 unavailable"]
    started = time.monotonic()
    try:
        gen = torch.Generator(device=device).manual_seed(0)
        tune_guards = GuardedBuffers(device)
        cases = [(m, "uniform", row) for m, row in zip(_TUNE_TOKENS, times)]
        cases += [(m, kind, None) for m, kind in _SELF_TEST_CASES]
        for num_tokens, kind, row in cases:
            if time.monotonic() - started > tune_budget_s():
                failures.append("budget hit")
                break
            x = torch.randn(num_tokens, layer.hidden_size, generator=gen, device=device).to(torch.bfloat16)
            scores = torch.rand(num_tokens, layer.top_k, generator=gen, device=device)
            ids = _tune_ids(layer, num_tokens, kind, gen, device)
            err = _self_test_error(layer, experts, x, scores, ids, tune_guards)
            if not err <= _SELF_TEST_TOL:
                failures.append(f"M={num_tokens} {kind} relerr {err:.2e} vs stock")
                break
            if row is None or pin is None or pin[1] is None or num_tokens < pin[1]:
                continue
            stock = _time_ms(lambda: layer._marlin_expert_outputs(x, scores, ids))
            ours = _time_ms(lambda: experts.expert_outputs(layer, x, ids, compact=True))
            row[:] = [min(stock, _time_ms(lambda: layer._marlin_expert_outputs(x, scores, ids))), float("inf"), ours]
        if not (experts.guards.intact() and tune_guards.intact()):
            failures.append("canary band overwritten")
    except Exception as e:
        logger.warning("Muse MoE prefill P1 self-test / tune raised on this rank", exc_info=True)
        failures.append(f"exception {type(e).__name__}")
    if failures:
        for row in times:
            row[2] = float("inf")
        logger.warning("Muse MoE prefill P1 self-test FAIL (this rank votes stock): %s", "; ".join(failures[:8]))
    else:
        logger.info("Muse MoE prefill P1 self-test PASS (M up to %d, hot and no-local routing; canaries intact; within "
                    "%.0e of stock)", max(_TUNE_TOKENS), _SELF_TEST_TOL)
    logger.info("Muse MoE prefill P1 tune %.1f s (budget %.0f s)", time.monotonic() - started, tune_budget_s())
    return times, failures
def _graph_check(layer, experts, group, run) -> bool:  # P1 graph replay == eager at M 768 / 1024; all ranks vote
    ok, dev = True, layer.w13_weight.device
    try:
        for m in (768, 1024, 1536, 2048) if run else ():
            x, ids = torch.randn(m, layer.hidden_size, device=dev).bfloat16(), _tune_ids(layer, m, "", None, dev)
            y, r = experts.expert_outputs(layer, x, ids, compact=True)
            ref, g = y[r.clamp_min(0).long()].clone(), torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                gy, gr = experts.expert_outputs(layer, x, ids, compact=True)
            for _ in range(2):
                g.replay()
                ok &= torch.equal(gr >= 0, r >= 0) and torch.equal(gy[gr.clamp_min(0).long()][r >= 0], ref[r >= 0])
    except Exception:  # noqa: BLE001
        ok = False
    t = torch.tensor([float(ok)])
    if group is not None:
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MIN, group=group)
    muse_spark_xray.record("p1-graph", "ok" if t.item() else "FAIL")
    return bool(t.item())
def _tune(layer, experts: PrefillDequantExperts, group) -> Optional[PrefillDequantExperts]:
    pin_text = pinned_moe_plans().get("prefill")
    pin = None if pin_text is None else _parse_pin(pin_text)
    times, failures = _measure(layer, experts, pin)
    table = torch.tensor(times, dtype=torch.float64)
    if group is not None:
        torch.distributed.all_reduce(table, op=torch.distributed.ReduceOp.MAX, group=group)
    torch.cuda.empty_cache()
    rows = table.tolist()
    muse_spark_xray.record("prefill-ms", ",".join("%.2f/%.2f/%.2f" % (r[1], r[2], r[0]) for r in rows))
    two = None if pin is None else pin[1]
    start = None
    if two is not None and not failures:
        for m, r in reversed(list(zip(_TUNE_TOKENS, rows))):
            if m < two or not r[2] <= _PIN_MAX_SLOWDOWN * r[0]:
                break
            start = m
        if start == _TUNE_TOKENS[0] and two < start:
            start = two
    on = start is not None
    global P1_GRAPH_SAFE
    P1_GRAPH_SAFE = _graph_check(layer, experts, group, on and max(MIN_TOKENS, start) <= 2048)
    if not on:
        reason = (failures or ["no pin"] if pin is None or two is None else failures or ["slower than stock"])[0]
        logger.info("Muse MoE prefill P1 off (stock Marlin): %s", reason)
        logger.info("Muse MoE prefill-deq pin string: prefill=-/-")
        muse_spark_xray.record("prefill-deq", ("pinned " if pin is not None else "") + "OFF: " + reason[:70])
        return None
    experts.min_tokens = experts.two_stream_min = max(MIN_TOKENS, start)
    register_guards(experts.guards)
    plan_string = f"{experts.min_tokens}/{experts.two_stream_min}"
    logger.info("Muse MoE prefill P1 active for M >= %d; pin string: prefill=%s", experts.min_tokens, plan_string)
    muse_spark_xray.record("prefill-plans", plan_string)
    stock, _, ours = rows[-1]
    status = f"pinned on M>={experts.min_tokens} 2s M>={experts.two_stream_min} s{_TUNE_TOKENS[-1] // 1024}k {ours:.2f}/{stock:.2f} ms"
    muse_spark_xray.record("prefill-deq", status[:80])
    return experts

