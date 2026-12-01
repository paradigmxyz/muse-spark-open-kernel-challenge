"""In-server expert placement fitter for EP sequence-parallel prefill (numpy only, deterministic).

Determinism. Route counts are integers. Loads, Gram entries, sums of squares and sums of maxima are integers below
2**53 held in float64, so they are exact whatever the BLAS summation order or thread count, and ties are broken by
index. So every rank computes the same rows from the same counts, and a layer gets the same row from fit_layer as
from fit_all. A time budget that binds makes the result depend on the machine's speed: keep max_iters as the bound
that decides (192 is far above the 40 to 60 swaps the recorded layers take) and the time budget as a safety cap, or
fit on one rank and broadcast the rows.
"""
from __future__ import annotations

import time

import numpy as np

__all__ = ["fit_layer", "fit_all", "objective", "rank_loads", "moved_slots", "busiest_over_mean", "validate_row",
           "DEFAULTS"]

DEFAULTS = {
    "min_gain": 5e-4,
    "min_improvement": 5e-3,
    "move_cost": 1.5e-4,
    "candidates": 64,
    "hot_ranks": 2,
    "wide_candidates": 64,
    "reuse": 2,
}
_EXACT = float(2 ** 53)


def validate_row(row, num_experts, ep_size):
    """phys_to_logical row as int64 array; raises ValueError unless it is a permutation of 0..E-1."""
    arr = np.asarray(row, dtype=np.int64).reshape(-1)
    if ep_size < 1 or num_experts % ep_size:
        raise ValueError(f"{num_experts} experts do not split over {ep_size} ranks")
    if arr.shape[0] != num_experts:
        raise ValueError(f"placement row has {arr.shape[0]} entries, want {num_experts}")
    if arr.min() < 0 or arr.max() >= num_experts or np.unique(arr).shape[0] != num_experts:
        raise ValueError("placement row is not a permutation of 0..E-1")
    return arr


def rank_loads(samples, row, ep_size):
    """[S, ep] routes a rank for samples [S, E] under phys_to_logical row."""
    c = np.asarray(samples, dtype=np.float64)
    if c.ndim == 1:
        c = c[None]
    row = np.asarray(row, dtype=np.int64)
    return c[:, row].reshape(c.shape[0], ep_size, c.shape[1] // ep_size).sum(2)


def objective(samples, row, ep_size):
    """Mean over samples of the busiest rank's routes."""
    loads = rank_loads(samples, row, ep_size)
    return float(loads.max(1).mean()) if loads.shape[0] else 0.0


def moved_slots(row, ref):
    """Slots whose logical expert differs between two rows (each such slot is one expert copied in)."""
    return int((np.asarray(row) != np.asarray(ref)).sum())


def busiest_over_mean(per_layer_samples, rows, ep_size):
    """Pooled over layers and samples: the busiest rank's routes over the mean rank's routes (1.0 is even)."""
    tot_max, tot_mean = 0.0, 0.0
    for samples, row in zip(per_layer_samples, rows):
        loads = rank_loads(samples, row, ep_size)
        tot_max += float(loads.max(1).sum())
        tot_mean += float(loads.sum()) / ep_size
    return tot_max / tot_mean if tot_mean else 1.0


class _Batch:
    """Search state of n layers in slot space (row p is the expert in slot p; its rank p // per is fixed)."""

    def __init__(self, Cf, rows, ep):
        n, S, E = Cf.shape
        self.n, self.S, self.E, self.ep, self.per = n, S, E, ep, E // ep
        X = np.ascontiguousarray(Cf.transpose(0, 2, 1)[np.arange(n)[:, None], rows])
        self.row = rows.copy()
        L = X.reshape(n, ep, self.per, S).sum(2)
        G = X @ X.transpose(0, 2, 1)
        self.Gm2 = (-2.0 * G).astype(np.float32)
        self.g = np.diagonal(G, axis1=1, axis2=2).copy()
        self.H = X @ L.transpose(0, 2, 1)
        self.X64 = X
        self.X = X.astype(np.float32)
        self.L = L.astype(np.float32)
        self.tot = L.max(1).sum(1)
        self.rank = np.arange(E) // self.per
        self._ws = {}

    def buf(self, name, shape, dtype=np.float32):
        """A reused work array (fresh large arrays cost page faults on every step)."""
        size = int(np.prod(shape))
        arr = self._ws.get(name)
        if arr is None or arr.size < size or arr.dtype != dtype:
            arr = np.empty(max(size, arr.size if arr is not None else 0), dtype=dtype)
            self._ws[name] = arr
        return arr[:size].reshape(shape)

    def apply(self, lay, pa, pb, new_tot):
        """Swap the contents of slots pa and pb in layers lay (arrays [m])."""
        i, j = pa // self.per, pb // self.per
        d = self.X[lay, pb] - self.X[lay, pa]
        self.L[lay, i] += d
        self.L[lay, j] -= d
        Xl = self.X64 if len(lay) == self.n else self.X64[lay]
        dH = np.matmul(Xl, d.astype(np.float64)[:, :, None])[:, :, 0]
        self.H[lay, :, i] += dH
        self.H[lay, :, j] -= dH
        ll = lay[:, None]
        ab = np.stack([pa, pb], axis=1)
        ba = ab[:, ::-1]
        for arr in (self.X, self.X64, self.H, self.g, self.row, self.Gm2):
            arr[ll, ab] = arr[ll, ba]
        self.Gm2[ll, :, ab] = self.Gm2[ll, :, ba]
        self.tot[lay] = new_tot


def _top3(L):
    m, ep, S = L.shape
    order = np.argsort(-L, axis=1, kind="stable")
    if ep >= 3:
        return order[:, :3]
    return np.concatenate([order, np.full((m, 3 - ep, S), -1, dtype=order.dtype)], axis=1)


def _proposals(B, act, hot, k):
    m, nh = hot.shape
    per, E, ep = B.per, B.E, B.ep
    rows = np.arange(m)[:, None]
    sa = (hot[:, :, None] * per + np.arange(per)).reshape(m, nh * per)
    full = len(act) == B.n
    H = B.H if full else B.H[act]
    own = np.diagonal(H.reshape(m, ep, per, ep), axis1=1, axis2=3)
    own = own.transpose(0, 2, 1).reshape(m, E) - (B.g if full else B.g[act])
    Z64 = B.buf("Z64", (m, E, ep), np.float64)
    np.subtract(H, own[:, :, None], out=Z64)
    Z = B.buf("Z32", (m, E, ep))
    Z[...] = Z64
    Zb = Z.transpose(0, 2, 1)[rows, hot]
    Zb[B.rank[None, None, :] == hot[:, :, None]] = np.inf
    D = B.buf("D", (m * nh * per, E))
    np.take(B.Gm2.reshape(B.n * E, E), (act[:, None] * E + sa).ravel(), axis=0, out=D, mode="clip")
    D = D.reshape(m, nh, per, ep, per)
    D += Zb.reshape(m, nh, 1, ep, per)
    bi = D.argmin(4)
    v = D.reshape(-1, per)[np.arange(bi.size), bi.ravel()].reshape(m, nh, per, ep)
    v += Z.reshape(m, ep, per, ep)[rows, hot]
    v = v.reshape(m, -1)
    bi = bi.reshape(m, -1)
    pool = v.shape[1]
    k = min(int(k), pool)
    if k < pool:
        idx = np.argpartition(v, k - 1, axis=1)[:, :k]
    else:
        idx = np.tile(np.arange(pool), (m, 1))
    idx.sort(axis=1)
    val = v[rows, idx]
    order = np.argsort(val, axis=1, kind="stable")
    idx = idx[rows, order]
    val = val[rows, order]
    pa = sa[rows, idx // ep]
    pb = (idx % ep) * per + bi[rows, idx]
    return pa, pb, (idx // ep) // per, val < 0


def _others_max(L, top, hot):
    m, ep, S = L.shape
    vals = L[np.arange(m)[:, None, None], np.maximum(top, 0), np.arange(S)[None, None, :]]
    vals = np.where(top >= 0, vals, np.float32(-np.inf))
    ii = hot[:, :, None, None]
    jj = np.arange(ep)[None, None, :, None]
    t0, t1 = top[:, None, None, 0, :], top[:, None, None, 1, :]
    return np.where((t0 != ii) & (t0 != jj), vals[:, None, None, 0, :],
                    np.where((t1 != ii) & (t1 != jj), vals[:, None, None, 1, :], vals[:, None, None, 2, :]))


def _price(B, act, pa, pb, hi, M):
    m, k = pa.shape
    S, E, ep = B.S, B.E, B.ep
    lay = act[:, None]
    j = pb // B.per
    d, t, li = B.buf("pd", (m * k, S)), B.buf("pt", (m * k, S)), B.buf("pli", (m * k, S))
    Xf = B.X.reshape(B.n * E, S)
    np.take(Xf, (lay * E + pb).ravel(), axis=0, out=d, mode="clip")
    np.take(Xf, (lay * E + pa).ravel(), axis=0, out=t, mode="clip")
    d -= t
    Lf = B.L.reshape(B.n * ep, S)
    np.take(Lf, (lay * ep + pa // B.per).ravel(), axis=0, out=li, mode="clip")
    li += d
    np.take(Lf, (lay * ep + j).ravel(), axis=0, out=t, mode="clip")
    t -= d
    np.maximum(li, t, out=li)
    nh = M.shape[1]
    np.take(M.reshape(-1, S), ((np.arange(m)[:, None] * nh + hi) * ep + j).ravel(), axis=0, out=t, mode="clip")
    np.maximum(li, t, out=li)
    return li.reshape(m, k, S).sum(2, dtype=np.float64)


def _choose(B, act, init, pa, pb, hi, valid, M, thr, lam):
    new_tot = _price(B, act, pa, pb, hi, M)
    rows = np.arange(len(act))[:, None]
    cur = B.row[act]
    ini = init[act]
    a, b = cur[rows, pa], cur[rows, pb]
    ia, ib = ini[rows, pa], ini[rows, pb]
    dmoved = ((ia != b).astype(np.int64) + (ib != a)) - ((ia != a).astype(np.int64) + (ib != b))
    score = (B.tot[act][:, None] - new_tot) - lam[act][:, None] * dmoved
    score[~valid] = -np.inf
    k = np.argmax(score, axis=1)
    r = np.arange(len(act))
    ok = score[r, k] > thr[act]
    return ok, pa[r, k], pb[r, k], new_tot[r, k]


def _fit_core(Cf, rows0, ep, max_iters, t_end, opts):
    B = _Batch(Cf, rows0, ep)
    n = B.n
    tot0 = B.tot.copy()
    base = Cf.sum((1, 2)) / ep
    thr = opts["min_gain"] * base
    lam = opts["move_cost"] * base
    active = tot0 > 0
    swaps = np.zeros(n, dtype=np.int64)
    wide = np.zeros(n, dtype=np.int64)
    stop = np.array(["max_iters"] * n, dtype=object)
    stop[~active] = "no routes"
    nh = max(1, min(int(opts["hot_ranks"]), ep))
    K = int(opts["candidates"])
    reuse = max(1, int(opts["reuse"]))
    every = np.arange(ep)
    c_pa = np.zeros((n, K), dtype=np.int64)
    c_pb = np.zeros((n, K), dtype=np.int64)
    c_hi = np.zeros((n, K), dtype=np.int64)
    c_ok = np.zeros((n, K), dtype=bool)
    c_hot = np.zeros((n, nh), dtype=np.int64)
    age = np.full(n, reuse, dtype=np.int64)

    def refresh(lay, top):
        freq = (top[:, 0, :, None] == every).sum(1)
        hot = np.argsort(-freq, axis=1, kind="stable")[:, :nh]
        pa, pb, hi, valid = _proposals(B, lay, hot, K)
        k = pa.shape[1]
        c_pa[lay, :k], c_pb[lay, :k], c_hi[lay, :k], c_ok[lay, :k] = pa, pb, hi, valid
        c_ok[lay, k:] = False
        c_hot[lay] = hot
        age[lay] = 0

    for _ in range(int(max_iters)):
        act = np.flatnonzero(active)
        if len(act) == 0:
            break
        if time.perf_counter() > t_end:
            stop[act] = "time"
            break
        Lact = B.L[act]
        top = _top3(Lact)
        due = (age[act] >= reuse) | ~c_ok[act].any(1)
        if due.any():
            refresh(act[due], top[due])
        hot = c_hot[act]
        ok, pa1, pb1, t1 = _choose(B, act, rows0, c_pa[act], c_pb[act], c_hi[act], c_ok[act],
                                   _others_max(Lact, top, hot), thr, lam)
        stale = np.flatnonzero(~ok & (age[act] > 0))
        if len(stale):
            sub = act[stale]
            refresh(sub, top[stale])
            ok2, pa2, pb2, t2 = _choose(B, sub, rows0, c_pa[sub], c_pb[sub], c_hi[sub], c_ok[sub],
                                        _others_max(Lact[stale], top[stale], c_hot[sub]), thr, lam)
            ok[stale], pa1[stale], pb1[stale], t1[stale] = ok2, pa2, pb2, t2
        if opts["wide_candidates"] and not ok.all():
            miss = np.flatnonzero(~ok)
            sub = act[miss]
            allr = np.tile(every, (len(sub), 1))
            pa, pb, hi, valid = _proposals(B, sub, allr, opts["wide_candidates"])
            M = _others_max(Lact[miss], top[miss], allr)
            ok2, pa2, pb2, t2 = _choose(B, sub, rows0, pa, pb, hi, valid, M, thr, lam)
            wide[sub] += 1
            ok[miss], pa1[miss], pb1[miss], t1[miss] = ok2, pa2, pb2, t2
        if ok.any():
            lay = act[ok]
            pa, pb = pa1[ok], pb1[ok]
            B.apply(lay, pa, pb, t1[ok])
            swaps[lay] += 1
            touched = ((c_pa[lay] == pa[:, None]) | (c_pa[lay] == pb[:, None]) |
                       (c_pb[lay] == pa[:, None]) | (c_pb[lay] == pb[:, None]))
            c_ok[lay] &= ~touched
        age[act] += 1
        done = act[~ok]
        active[done] = False
        stop[done] = "converged"
    infos = []
    for l in range(n):
        infos.append({"swaps": int(swaps[l]), "wide_stages": int(wide[l]), "stop": str(stop[l]),
                      "sum_max_init": float(tot0[l]), "sum_max": float(B.tot[l])})
    return B.row, infos


def _prepare(samples):
    C = np.asarray(samples)
    if C.ndim == 1:
        C = C[None]
    if C.ndim != 2:
        raise ValueError(f"samples must be [S, E], got shape {C.shape}")
    if C.size and C.min() < 0:
        raise ValueError("route counts must be non-negative")
    return C


def _run(Cs, inits, ep_size, max_iters, t_end, opts):
    n, S, E = Cs.shape
    infos = [{"samples": int(S), "kept_init": True, "moved": 0, "swaps": 0, "wide_stages": 0,
              "stop": "no samples", "objective_init": 0.0, "objective": 0.0} for _ in range(n)]
    rows = inits.copy()
    if S == 0 or ep_size == 1 or n == 0:
        return rows, infos
    Cf = Cs.astype(np.float64)
    peak = float(Cf.sum(2).max()) if Cf.size else 0.0
    if peak >= 2.0 ** 24 or peak * peak * S >= _EXACT:
        raise ValueError("a sample has 2**24 routes or more (or S * routes**2 >= 2**53): split the samples")
    found, core = _fit_core(Cf, inits, ep_size, max_iters, t_end, opts)
    for l in range(n):
        c = core[l]
        info = infos[l]
        info.update(swaps=c["swaps"], wide_stages=c["wide_stages"], stop=c["stop"],
                    objective_init=c["sum_max_init"] / S, objective=c["sum_max_init"] / S)
        gain = c["sum_max_init"] - c["sum_max"]
        if c["sum_max_init"] <= 0 or gain < opts["min_improvement"] * c["sum_max_init"]:
            if c["swaps"]:
                info["stop"] += ", gain below min_improvement: init kept"
            continue
        rows[l] = found[l]
        info.update(kept_init=False, moved=moved_slots(found[l], inits[l]), objective=c["sum_max"] / S)
    return rows, infos


def _options(options):
    opts = dict(DEFAULTS)
    unknown = set(options) - set(opts)
    if unknown:
        raise TypeError(f"unknown options {sorted(unknown)}")
    opts.update(options)
    return opts


def fit_layer(samples, ep_size, init, max_iters=192, time_budget_s=None, *, return_info=False, **options):
    """New phys_to_logical list for one layer."""
    opts = _options(options)
    t0 = time.perf_counter()
    C = _prepare(samples)
    init_arr = validate_row(init, C.shape[1], ep_size)
    t_end = t0 + time_budget_s if time_budget_s is not None else float("inf")
    rows, infos = _run(C[None].astype(np.int64), init_arr[None], ep_size, max_iters, t_end, opts)
    infos[0]["seconds"] = time.perf_counter() - t0
    out = [int(x) for x in rows[0]]
    return (out, infos[0]) if return_info else out


def fit_all(per_layer_samples, ep_size, inits, total_budget_s=None, max_iters=192, *, return_info=False,
            **options):
    """fit_layer for every layer under one wall-clock budget, the layers searched in lockstep."""
    opts = _options(options)
    t0 = time.perf_counter()
    n = len(inits)
    if len(per_layer_samples) != n:
        raise ValueError(f"{len(per_layer_samples)} sample sets for {n} layers")
    Cs = [_prepare(s) for s in per_layer_samples]
    rows_in = [validate_row(inits[l], Cs[l].shape[1], ep_size) for l in range(n)]
    t_end = t0 + total_budget_s if total_budget_s is not None else float("inf")
    out_rows, out_infos = [None] * n, [None] * n
    groups = {}
    for l in range(n):
        groups.setdefault(Cs[l].shape, []).append(l)
    for shape, layers in sorted(groups.items(), key=lambda kv: kv[1][0]):
        stack = np.stack([Cs[l] for l in layers]).astype(np.int64)
        rows, infos = _run(stack, np.stack([rows_in[l] for l in layers]), ep_size, max_iters, t_end, opts)
        for k, l in enumerate(layers):
            out_rows[l] = [int(x) for x in rows[k]]
            out_infos[l] = infos[k]
    if return_info:
        return out_rows, {"seconds": time.perf_counter() - t0, "layers": out_infos}
    return out_rows
