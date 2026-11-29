# NVLSRS (D7): SP's AR + row slice as one multicast RS. Residual: CustomAllReduceV2's constructor is a rendezvous (stock comm init).
from __future__ import annotations
import logging
from typing import Callable, Optional
import torch
logger = logging.getLogger(__name__)
REPS = 9
ON_MAX, OFF_MIN = 1.00, 1.10
TEST_BOUND_NS, SERVE_BOUND_NS = 2_000_000_000, 20_000_000_000
MIN_FREE_BYTES = 2 << 30
_live = False
_state = "OFF"
_comm = None
_ws: Optional[torch.Tensor] = None
_err: Optional[torch.Tensor] = None
_bound = TEST_BOUND_NS
_kernel: Optional[Callable] = None
_ag: frozenset = frozenset()
_ag_state = "OFF"
_floor = {"rs": 0, "ag": 0}  # rows below which stock runs (voted at boot)
_ag_kernel: Optional[Callable] = None
_agg = [0]  # K1: the voted AG copy grid (0 = the fused stock-grid kernel)
_aggs, _ags, _cs = [], {}, []  # E1a (T2): wide grids that passed; key -> split grid (0 = off); comm stream
def rows_per_rank(m: int, w: int) -> int:
    return -(-m // w)
def _default_kernel():
    try:
        from sglang.kernels.ops.communication.muse_spark_nvlsrs_op import reduce_scatter_rows
        return lambda comm, out, rows, k, err, bound: reduce_scatter_rows(comm.obj, out, rows, k, err, bound,
                                                                          int(bound == SERVE_BOUND_NS))
    except Exception:  # noqa: BLE001
        return None
def _default_ag():
    try:
        from sglang.kernels.ops.communication.muse_spark_nvlsrs_op import all_gather_rows
        return lambda comm, out, inp, err, bound, split=0, grid=None: all_gather_rows(
            comm.obj, out, inp, err, bound, int(bound == SERVE_BOUND_NS), _agg[0] if grid is None else grid, split)
    except Exception:  # noqa: BLE001
        return None
def _device(group):
    return torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
def _voted_fail(flag: bool, vote, group) -> bool:
    return vote([float(flag)], group=group)[0] > 0
def setup(group, *, max_bytes: int, vote, factory=None, kernel=None) -> bool:
    global _comm, _ws, _kernel, _state, _err, _bound
    _comm = _ws = None
    _bound = TEST_BOUND_NS
    bad = False
    try:
        _kernel = kernel if kernel is not None else _default_kernel()
        bad = _kernel is None
        _err = torch.zeros(1, dtype=torch.int32, device=_device(group))
        probe = torch.empty(max_bytes, dtype=torch.uint8, device=_device(group))
        del probe
        if kernel is None:
            from sglang.kernels.ops.communication.muse_spark_nvlsrs_op import get_nvlsrs_module
            get_nvlsrs_module(torch.bfloat16, group.world_size)
    except Exception:  # noqa: BLE001
        bad = True
    if _voted_fail(bad, vote, group):
        _state = "OFF (no kernel / no memory)"
        return False
    comm, bad = None, False
    try:
        if factory is None:
            from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import CustomAllReduceV2
            factory = lambda: CustomAllReduceV2(group.cpu_group, _device(group), max_pull_size=max_bytes,  # noqa: E731
                                                max_push_size=0)
        comm = factory()
        bad = comm.disabled or not comm.has_multicast or comm.max_pull_size < max_bytes
    except Exception:  # noqa: BLE001
        bad = True
    if _voted_fail(bad, vote, group):
        _state = "OFF (communicator)"
        return False
    off = 2 * comm.world_size * comm.max_push_size
    _comm, _ws = comm, comm._symm_tensor[off : off + comm.max_pull_size]
    return True
def fits(m: int, k: int) -> bool:
    return m >= _floor["rs"] and _ws is not None and k % 8 == 0 and rows_per_rank(m, _comm.world_size) * _comm.world_size * k * 2 <= _ws.numel()
def buffer(m: int, k: int) -> torch.Tensor:
    w = _comm.world_size
    p = rows_per_rank(m, w) * w
    view = _ws[: p * k * 2].view(torch.bfloat16).view(p, k)
    if p > m:
        view[m:].zero_()
    return view
_rsg = [0]  # K2: the voted RS grid (0 = the stock one)
def _set_grid(g) -> None:
    try:
        _comm.obj.set_pull_multicast_blocks(g)
    except Exception:  # noqa: BLE001 - same binary on every rank: a raise is rank-symmetric
        pass
def reduce_scatter(m: int, k: int, out: torch.Tensor) -> torch.Tensor:
    if _rsg[0]:
        _set_grid(_rsg[0])
    _kernel(_comm, out, rows_per_rank(m, _comm.world_size), k, _err, _bound)
    if _rsg[0]:
        _set_grid(getattr(getattr(_comm, "config", None), "num_mc_blocks", None))
    return out
def rows(full: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    m, k = full.shape
    buf = buffer(m, k)
    if full.data_ptr() != buf.data_ptr():  # C2a: the finalize already wrote into the buffer
        buf[:m].copy_(full)
    if out is None:
        out = full.new_empty((rows_per_rank(m, _comm.world_size), k))
    return reduce_scatter(m, k, out)
def _err_set() -> bool:
    try:
        return bool(int(_err[0]))
    except Exception:  # noqa: BLE001
        return True
def _parity_worse(ours, stock, ref32) -> bool:
    if ours.numel() == 0:
        return False
    e_o, e_s = (ours.float() - ref32).abs(), (stock.float() - ref32).abs()
    ulp = float(ref32.abs().max()) * 2.0 ** -7
    return not (float(e_o.mean()) <= 1.05 * float(e_s.mean()) + 1e-12 and float(e_o.max()) <= max(1.5 * float(e_s.max()), ulp))
def compare(got: torch.Tensor, ref: torch.Tensor) -> int:
    if got.shape != ref.shape:
        return 2
    g, f = got.float(), ref.float()
    if not bool(torch.isfinite(g).all()):
        return 2
    if torch.equal(g, f):
        return 0
    scale = float(f.abs().max()) if f.numel() else 0.0
    return 2 if float((g - f).abs().max()) > scale / 100 else 1
def _issue(fn) -> tuple:
    try:
        return fn(), False
    except Exception:  # noqa: BLE001
        try:
            fn()
        except Exception:  # noqa: BLE001
            pass
        return None, True
def _ours(fn) -> tuple:
    try:
        return fn(), False
    except Exception:  # noqa: BLE001
        return None, True
def _event_ms(fn) -> float:
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    ev[0].record()
    fn()
    ev[1].record()
    ev[1].synchronize()
    return ev[0].elapsed_time(ev[1])
def _race(fns, one) -> list:
    # REPS + 1 interleaved rounds (the first warms): per-fn medians + the fail flag; a raising stock call is re-issued once
    ts, failed = [[] for _ in fns], False
    for _ in range(REPS + 1):
        for t, (f, stock) in zip(ts, fns):
            try:
                t.append(one(f))
            except Exception:  # noqa: BLE001
                failed = True
                t.append(9e9)
                if stock:
                    _ours(f)
    return [sorted(t[1:])[REPS // 2] for t in ts] + [float(failed or _err_set())]
def _pick_floor(kind, sizes, pairs, vote, group, one) -> bool:
    """pairs[i] = (ours, stock) callables at sizes[i] or None (alloc failed, voted: no launch anywhere); MAX-voted ratios ->
    the same floor on all ranks. Returns True if a race raised / timed out: a launch may have been skipped on one rank, so
    the caller retires the plane exactly like the existing desync path (T6 F4)."""
    local = []
    for p in pairs:
        local += _race([(p[0], False), (p[1], True)], one) if p else [9e9, 1.0, 1.0]
    t = vote(local, group=group)
    r = [t[i] / t[i + 1] if t[i + 2] == 0 else 9.0 for i in range(0, len(t), 3)]
    _floor[kind] = next((m for m, x in zip(sizes, r) if x <= ON_MAX), 8192)
    return any(p is not None and t[3 * i + 2] != 0 for i, p in enumerate(pairs))
def _self_test(*, group, vote, stock_ar, ar32, stock_rows, alloc, cases, timed, one=_event_ms) -> bool:
    global _live, _state, _bound
    _live = False
    if _comm is None:
        return False
    w, rank, levels, report = _comm.world_size, group.rank_in_group, [], []
    try:
        low = torch.cuda.mem_get_info()[0] < MIN_FREE_BYTES if torch.cuda.is_available() else False
    except Exception:  # noqa: BLE001
        low = True
    if _voted_fail(low, vote, group):
        _state = "OFF (memory headroom)"
        _bound = SERVE_BOUND_NS
        _record_xray()
        return False
    for m, k in cases:
        nr, bad, why = rows_per_rank(m, w), False, ""
        src = x32 = red_in = out = out2 = red = None
        try:
            src = torch.empty(m, k, dtype=torch.bfloat16, device=_ws.device)
            g = torch.Generator(device=_ws.device).manual_seed(4000 + m + 7919 * rank)
            src.copy_(torch.randn(m, k, generator=g, device=_ws.device))
            x32, red_in = src.float(), src.clone()
            out, out2 = src.new_empty((nr, k)), src.new_empty((nr, k))
            del g
            torch.empty_like(src)
        except Exception:  # noqa: BLE001
            bad = True
        if _voted_fail(bad, vote, group):
            levels.append(2.0)
            report.append(f"{m}x{k} alloc")
            continue
        red, f1 = _issue(lambda: stock_ar(red_in))
        _, f2 = _issue(lambda: ar32(x32))
        _, f3 = _ours(lambda: rows(src, out))
        _, f4 = _ours(lambda: rows(src, out2))
        level = 2 if (f1 or f2 or f3 or f4) else 0
        why = "raised" if level else ""
        try:
            if level == 0:
                st = min(rank * nr, m)
                n = min(m, st + nr) - st
                level = compare(out[:n], red[st : st + n])
                if not torch.equal(out, out2) or bool(out[n:].any()) or _parity_worse(out[:n], red[st : st + n],
                                                                                        x32[st : st + n]):
                    level, why = 2, "parity"
        except Exception as e:  # noqa: BLE001
            level, why = 2, type(e).__name__
        if _err_set():
            level, why = 2, "barrier timeout"
        levels.append(float(level))
        if level:
            report.append(f"{m}x{k}:{level}{' ' + why if why else ''}")
        src = x32 = red_in = red = out = out2 = None
    v = vote(levels, group=group)
    ok = max(v) < 2
    ratio = [9.0]
    if ok:
        _tune_rs(timed, alloc, vote, group, one)
        local = []
        for m, k in timed:
            bad = False
            a = b = o = None
            try:
                a, b = alloc(m, k, True), alloc(m, k, False)
                a.copy_(torch.randn(m, k, device=_ws.device))
                b.copy_(a)
                o = a.new_empty((rows_per_rank(m, w), k))
                torch.empty_like(a), torch.empty_like(a)
            except Exception:  # noqa: BLE001
                bad = True
            if _voted_fail(bad, vote, group):
                local += [9e9, 1.0, 1.0, 1.0]
                continue
            fns = [(lambda: rows(a, o), False), (lambda: stock_rows(a), True), (lambda: stock_rows(b), True)]
            local += _race(fns, one)
            a = b = o = None
        t = vote(local, group=group)
        ratio = [t[i] / min(t[i + 1], t[i + 2]) if t[i + 3] == 0 else 9.0 for i in range(0, len(t), 4)]
    _live = ok and max(ratio) <= ON_MAX
    if _live:
        pairs = []
        for m in (768, 4096):
            try:
                cs = [(alloc(m, k, True), alloc(m, k, False), k) for _, k in timed]
                for a, b, _ in cs:
                    a.copy_(torch.randn(a.shape, device=_ws.device))
                    b.copy_(a)
                cs = [(a, b, a.new_empty((rows_per_rank(m, w), k))) for a, b, k in cs]
                bad = False
            except Exception:  # noqa: BLE001
                bad = True
            pairs.append(None if _voted_fail(bad, vote, group) else (lambda cs=cs: [rows(a, o) for a, _, o in cs],
                                                                     lambda cs=cs: [stock_rows(b) for _, b, _ in cs]))
        if _pick_floor("rs", (768, 4096), pairs, vote, group, one):
            _live = False  # desync risk: retire B (and with it NVLSAG)
            report.append("floor race fail: retired")
        cs = pairs = None
    _bound = SERVE_BOUND_NS
    why = "" if _live or not ok else " slow" if max(ratio) > OFF_MIN else " flat"
    _state = (f"{'ON' if _live else 'OFF'}{why} {'bitwise' if ok and max(v) == 0 else 'tol' if ok else 'FAIL'} "
              f"x{'/'.join(f'{r:.2f}' for r in ratio)} fl{_floor['rs']} g{_rsg[0]}")
    if rank == 0:
        (logger.info if _live else logger.warning)("Muse nvlsrs (SP): %s %s |end", _state, ", ".join(report) or "clean")
    _record_xray()
    return _live
def ag_fits(t: torch.Tensor) -> bool:
    """D8 NVLSAG. Rank-symmetric: shapes / dtypes are equal on every rank, alignment is fixed locally in gather()."""
    n = t.numel() * t.element_size()
    return _live and _ws is not None and t.dim() == 2 and t.shape[0] * _comm.world_size >= _floor["ag"] and n > 0 and n % 16 == 0 and n <= _ws.numel()
def gather(t: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Every rank's [rows, ...] block in rank order: bitwise NCCL all_gather_into_tensor (16-byte copies)."""
    t = t.contiguous()
    if t.data_ptr() % 16:
        t = t.clone()
    if out is None:
        out = t.new_empty((t.shape[0] * _comm.world_size, *t.shape[1:]))
    _ag_kernel(_comm, out, t, _err, _bound)
    return out
def gather_many(ts) -> tuple:
    """K6: 4-byte companions of equal rows (top-k scores + ids) ride ONE gather as int32 columns; bitwise the separate gathers."""
    four = [i for i, t in enumerate(ts) if i and t.dim() == 2 and t.element_size() == 4 and t.shape[0] == ts[0].shape[0]]
    if len(four) < 2 or not _agg[0]:  # only on the wide path, where one gather = 4 launches + 2 barrier rounds
        return tuple(gather(t) for t in ts)
    pk = gather(torch.cat([ts[i].contiguous().view(torch.int32) for i in four], 1))
    res, c = {}, 0
    for i in four:
        res[i] = pk[:, c : c + ts[i].shape[1]].contiguous().view(ts[i].dtype)
        c += ts[i].shape[1]
    return tuple(res[i] if i in res else gather(t) for i, t in enumerate(ts))
def _ag_self_test(*, group, vote, stock_g, stock_m, rows, one=_event_ms) -> frozenset:
    """After B voted ON. Same staged votes as B. Per case: prep -> vote; stock gathers + ours twice; torch.equal + err ->
    levels vote (MAX). Level 3 = a raise / barrier timeout (a rank may have skipped a launch: the plane's semaphore counts
    can no longer be trusted) -> B goes OFF too. Then timed at the largest rows: ours vs stock for the AG256 kind "g"
    and the grouped pooled + topk kind "m", interleaved, median of REPS; a kind is ON at ratio <= ON_MAX."""
    global _ag, _ag_state, _ag_kernel, _bound, _live, _state
    _ag = frozenset()
    if not _live:
        _ag_state = "OFF (B off)"
        _record_xray()
        return _ag
    w, rank, levels, bad = _comm.world_size, group.rank_in_group, [], False
    _agg[0] = 0
    try:
        sms = torch.cuda.get_device_properties(_ws.device).multi_processor_count if torch.cuda.is_available() else 64
    except Exception:  # noqa: BLE001
        sms = 0
    sms = -int(vote([-float(sms)], group=group)[0])  # the smallest SM count of the group: one grid list on every rank
    grids = [0] + sorted({g for g in (64, sms) if g > 16})
    try:  # the kernel, and B's memory-headroom rule for this test's ~1.3 GB transient
        _ag_kernel = _ag_kernel or _default_ag()
        bad = _ag_kernel is None or (torch.cuda.is_available() and torch.cuda.mem_get_info()[0] < MIN_FREE_BYTES)
    except Exception:  # noqa: BLE001
        bad = True
    if _voted_fail(bad, vote, group):
        _ag_state = "OFF (no kernel / memory)"
        _record_xray()
        return _ag
    _bound = TEST_BOUND_NS

    def prep(r, seed):
        g = torch.Generator(device=_ws.device).manual_seed(seed)
        x = [torch.randn(r, 8192, generator=g, device=_ws.device).to(torch.bfloat16),
             torch.randn(r, 4096, generator=g, device=_ws.device).to(torch.bfloat16),
             torch.rand(r, 8, generator=g, device=_ws.device), torch.randint(0, 256, (r, 8), generator=g, device=_ws.device,
                                                                             dtype=torch.int32)]
        return x, [t.new_empty((r * w, *t.shape[1:])) for t in x], [t.new_empty((r * w, *t.shape[1:])) for t in x]
    for r in rows:
        x = o1 = o2 = None
        try:
            x, o1, o2 = prep(r, 5000 + r + 7919 * rank)
        except Exception:  # noqa: BLE001
            bad = True
        if _voted_fail(bad, vote, group):
            levels += [2.0] * len(grids)  # one entry per grid: the voted strides stay aligned
            bad = False
            continue
        ref_g, f1 = _issue(lambda: stock_g(x[0]))
        ref_m, f2 = _issue(lambda: stock_m(tuple(x[1:])))
        for g in grids:  # K1: every grid on the same bitwise / level rules; a mismatch drops that grid only
            _agg[0] = g
            a, f3 = _ours(lambda: [gather(x[0], o1[0]), *gather_many(tuple(x[1:]))])
            b, f4 = _ours(lambda: [gather(x[0], o2[0]), *gather_many(tuple(x[1:]))])
            level = 3 if (f3 or f4) else 2 if (f1 or f2) else 0
            try:
                if level == 0 and not (torch.equal(a[0], ref_g) and all(torch.equal(c, d) for c, d in zip(a[1:], ref_m))
                                       and all(torch.equal(c, d) for c, d in zip(a, b))):
                    level = 2
            except Exception:  # noqa: BLE001
                level = max(level, 2)
            if _err_set():
                level = 3
            levels.append(float(level))
            a = b = None
        _agg[0] = 0
        x = o1 = o2 = ref_g = ref_m = None
    lv, n = vote(levels, group=group), len(grids)
    v = 3 if 3 in lv else max(lv[0::n], default=2.0)
    grids = [g for i, g in enumerate(grids) if not max(lv[i::n], default=2.0)]
    ratio = [9.0, 9.0]
    if v == 0:
        x = o1 = None
        try:
            x, o1, _ = prep(rows[-1], 6000 + rank)
        except Exception:  # noqa: BLE001
            bad = True
        if not _voted_fail(bad, vote, group):
            def at(g, f):
                return lambda: (_agg.__setitem__(0, g), f())
            fns = [(lambda: stock_g(x[0]), True), (lambda: stock_m(tuple(x[1:])), True)]
            for g in grids:
                fns += [(at(g, lambda: gather(x[0], o1[0])), False), (at(g, lambda: gather_many(tuple(x[1:]))), False)]
            t = vote(_race(fns, one), group=group)
            _agg[0] = 0
            if t[-1] == 0:
                i = min(range(len(grids)), key=lambda j: t[2 + 2 * j] + t[3 + 2 * j])  # voted medians: the same pick everywhere
                _agg[0], ratio = grids[i], [t[2 + 2 * i] / t[0], t[3 + 2 * i] / t[1]]
            else:
                v = 3
        x = o1 = None
    if v == 0 and min(ratio) <= ON_MAX:
        pairs = []
        for r in rows[:2]:
            try:
                xs, os_, _ = prep(r, 8000 + r + rank)
                bad = False
            except Exception:  # noqa: BLE001
                bad = True
            pairs.append(None if _voted_fail(bad, vote, group) else (
                lambda xs=xs, os_=os_: [gather(xs[0], os_[0]), *gather_many(tuple(xs[1:]))],
                lambda xs=xs: (stock_g(xs[0]), stock_m(tuple(xs[1:])))))
        if _pick_floor("ag", [r * w for r in rows[:2]], pairs, vote, group, one):
            v = 3  # -> the existing desync path below retires the whole plane, B included
        xs = os_ = pairs = None
    _bound = SERVE_BOUND_NS
    if v >= 3:  # a skipped launch may have unpaired the barrier counters: retire the whole plane, B included
        _live, _state = False, _state + " | OFF: ag desync risk"
    _ag = frozenset(k for k, q in zip("gm", ratio) if v == 0 and q <= ON_MAX)
    _agg[0] = _agg[0] if _ag else 0
    _aggs[:] = [g for g in grids if g] if 'g' in _ag else []
    _ag_state = f"{'ON ' + ''.join(sorted(_ag)) if _ag else 'OFF'} {'bitwise' if v == 0 else 'FAIL' + str(int(v))} " + \
        f"x{ratio[0]:.2f}/{ratio[1]:.2f} fl{_floor['ag']} g{_agg[0]}/{'.'.join(map(str, grids))}"
    if rank == 0:
        (logger.info if _ag else logger.warning)("Muse nvlsag (SP): %s |end", _ag_state)
    _record_xray()
    return _ag
def gather_mm(t: torch.Tensor, n: int, w: torch.Tensor, grid: int) -> torch.Tensor:
    """E1a (T2): stage A (own + low-half peers), stage B (high half) on a comm stream; mm(half A) runs during B."""
    if not _cs:
        _cs.append(torch.cuda.Stream())
    t, cur, cs = t.contiguous(), torch.cuda.current_stream(), _cs[0]
    if t.data_ptr() % 16:
        t = t.clone()
    out, h = t.new_empty((t.shape[0] * _comm.world_size, *t.shape[1:])), t.shape[0] * (_comm.world_size // 2)
    cs.wait_stream(cur)
    with torch.cuda.stream(cs):
        t.record_stream(cs)
        out.record_stream(cs)
        _ag_kernel(_comm, out, t, _err, _bound, 1, grid)
        ea = torch.cuda.Event()
        ea.record()
        _ag_kernel(_comm, out, t, _err, _bound, 2, grid)
        eb = torch.cuda.Event()
        eb.record()
    y = t.new_empty((n, w.shape[0]))  # main stream only: the two halves land in place (no concat copy)
    cur.wait_event(ea)
    try:
        torch.mm(out[: min(h, n)], w.t(), out=y[: min(h, n)])
    finally:
        cur.wait_event(eb)  # carries the closing barrier
    if n > h:
        torch.mm(out[h:n], w.t(), out=y[h:])
    return y
def gather_qkv(t: torch.Tensor, n: int, mm, w, *, vote, group) -> Optional[torch.Tensor]:
    """E1a entry (eager SP). None = the caller runs today's path. A key's first call = the tune, same call on every rank."""
    if not (w is not None and _aggs and _live and "g" in _ag and t.dim() == 2 and t.shape[-1] == 8192 and t.dtype == torch.bfloat16 and ag_fits(t)):
        return None
    from sglang.srt.runtime_context import get_schedule
    if torch.cuda.is_current_stream_capturing() or t.shape[0] != rows_per_rank(get_schedule().chunked_prefill_size, _comm.world_size):
        return None
    key = (t.shape[0], *w.shape)
    if key not in _ags:
        return _split_tune(t, n, mm, w, key, vote=vote, group=group)
    return gather_mm(t, n, w, _ags[key]) if _ags[key] else None
def _split_tune(t, n, mm, w, key, *, vote, group) -> Optional[torch.Tensor]:  # v3: test bound (trap 0); serve bound restored
    global _bound
    _bound = TEST_BOUND_NS  # a desync in the first split runs = err -> level 3 -> retire, never a __trap
    return _guarded(_split_body, t=t, n=n, mm=mm, w=w, key=key, vote=vote, group=group)
def _split_body(t, n, mm, w, key, *, vote, group) -> Optional[torch.Tensor]:
    global _live, _state, _ag
    _ags[key], gs, ref, lv = 0, list(_aggs), None, []
    try:
        bad = torch.cuda.mem_get_info()[0] < MIN_FREE_BYTES
    except Exception:  # noqa: BLE001
        bad = True
    if _voted_fail(bad, vote, group):
        return None
    ref, f0 = _issue(lambda: mm(gather(t)[:n]))  # today's path at K1's grid
    for g in gs:
        level = 3 if f0 else 0
        for _ in range(3):
            y, f = _ours(lambda: gather_mm(t, n, w, g))
            level = 3 if f else level if level or (y is not None and torch.equal(y, ref)) else 2
        lv.append(float(3 if _err_set() else level))
    lv = vote(lv, group=group)
    ok = [g for g, x in zip(gs, lv) if x == 0]
    if 3 not in lv and ok:
        fns = [(lambda: mm(gather(t)[:n]), True)] + [((lambda g=g: gather_mm(t, n, w, g)), False) for g in ok]
        r = vote(_race(fns, _event_ms), group=group)
        if r[-1]:
            lv = [3.0]
        else:
            i = min(range(len(ok) + 1), key=lambda j: r[j])  # a tie keeps today
            _ags[key] = ok[i - 1] if i else 0
            _state += f" | e1a {key[0]}x{key[1]}: {'g' + str(_ags[key]) if i else 'off'} x{r[i] / r[0]:.3f}"
    if 3 in lv:  # a launch may be unpaired: retire the plane (stock from here, every rank)
        _live, _ag, _state = False, frozenset(), _state + " | OFF: e1a desync risk"
    _record_xray()
    return None if 3 in lv else ref  # retired: every rank re-runs it on the stock path
def _guarded(fn, **kw):
    global _bound, _live, _ag
    try:
        return fn(**kw)
    except BaseException:  # retire the plane, never serve on the test bound (trap = 0)
        _live, _ag, _agg[0] = False, frozenset(), 0
        raise
    finally:
        _bound = SERVE_BOUND_NS
def self_test(**kw) -> bool:
    return _guarded(_self_test, **kw)
def ag_self_test(**kw) -> frozenset:
    return _guarded(_ag_self_test, **kw)
def _tune_rs(timed, alloc, vote, group, one) -> None:
    """K2: grids {stock, 32, 64} on the timed top-row shapes: bitwise vs the stock grid, ABBA medians, MAX-voted (one pick
    everywhere); a grid wins only at <= 0.97 x the stock time; any raise / mismatch / barrier timeout keeps the stock grid."""
    cands, w = [0, 32, 64], _comm.world_size
    ts, bad, ref = {g: [] for g in cands}, dict.fromkeys(cands, 0.0), None
    try:
        cs = []
        for m, k in timed:
            a = alloc(m, k, True)
            a.copy_(torch.randn(m, k, device=_ws.device))
            cs.append((a, a.new_empty((rows_per_rank(m, w), k))))
        for i in range(REPS + 2):
            for g in (cands if i % 2 == 0 else cands[::-1]):  # i = 0: stock first = the bitwise reference
                _rsg[0] = g
                if i == 0:
                    for a, o in cs:
                        rows(a, o)
                    out = [o.clone() for _, o in cs]
                    ref = ref or out
                    bad[g] = float(not all(torch.equal(x, y) for x, y in zip(out, ref)))
                elif i > 1:
                    ts[g].append(sum(one(lambda a=a, o=o: rows(a, o)) for a, o in cs))
        if _err_set():
            bad = dict.fromkeys(cands, 1.0)
    except Exception:  # noqa: BLE001
        bad = dict.fromkeys(cands, 1.0)
    cs = ref = None
    _set_grid(getattr(getattr(_comm, "config", None), "num_mc_blocks", None))  # a raise mid-tune left no grid behind
    v = vote([sorted(ts[g])[len(ts[g]) // 2] if ts[g] else 9e9 for g in cands] + [bad[g] for g in cands], group=group)
    best = 0
    for i, g in enumerate(cands):
        if not v[3 + i] and not v[3] and v[i] <= 0.97 * v[cands.index(best)]:
            best = g
    _rsg[0] = best
def _record_xray() -> None:
    try:
        from sglang.srt.layers.muse_spark.muse_spark_xray import record
        record("nvlsrs", _state)
        record("nvlsag", _ag_state)
    except Exception:  # noqa: BLE001 - diagnostics only
        pass
