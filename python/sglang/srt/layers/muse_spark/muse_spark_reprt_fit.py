# Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
# Modified by team maxgrev, Nov 16 2026: new file (patch REPRT), numpy only: run as a child process beside serving.
# Modified by team maxgrev, Nov 16 2026 (patch REPRT3fix): the child lowers its own priority (os.nice), so serving keeps the CPU.
"""REPRT's pick of copies: python muse_spark_reprt_fit.py IN.npz OUT.json (fit blocks, check blocks, copies in force)."""
import json
import os
import sys
import numpy as np
R, E = 8, 256
def _fill(loads, n, q):
    W, h = loads.shape
    s = np.sort(loads, 1)
    cs = np.cumsum(s, 1)
    level, done = np.empty(W), np.zeros(W, bool)
    for m in range(1, h + 1):
        lv = (n + cs[:, m - 1]) / m
        ok = ~done & ((m == h) | (lv <= (s[:, m] if m < h else np.inf)))
        level[ok], done = lv[ok], done | ok
    a = np.maximum(0.0, level[:, None] - loads)
    a[:, 1:] = np.minimum(np.floor(a[:, 1:] / q) * q, n[:, None])
    a[:, 0] = n - a[:, 1:].sum(1)
    return a
def ratio(hist, pairs, q):
    hold = {}
    for e, d in pairs:
        hold.setdefault(int(e), [int(e) // 32]).append(int(d))
    lo = np.bincount(np.arange(E) // 32, weights=hist, minlength=R)[None, :].astype(np.float64)
    sh = {e: np.eye(len(h))[0] * hist[e] for e, h in hold.items()}
    for _ in range(2):
        for e, h in hold.items():
            lo[0, h] -= sh[e]
            sh[e] = _fill(lo[:, h], np.array([float(hist[e])]), q)[0]
            lo[0, h] += sh[e]
    return float(lo.max() / max(lo.mean(), 1e-9))
def pick(W, q, cap=1, cand=24):
    W = W / np.maximum(W.sum(1, keepdims=True), 1) * W.sum(1).mean()
    owner = np.arange(E) // 32
    loads = np.stack([W[:, owner == r].sum(1) for r in range(R)], 1)
    r_of = lambda lo: float(np.mean(lo.max(1) / lo.mean(1)))
    hot = [int(e) for e in np.argsort(-W.mean(0), kind="mergesort")[:cand]]
    pairs, used, cur = [], [0] * R, r_of(loads)
    free = set(range(R))
    while free:
        best = (cur - 1e-6, None, None)
        for e in hot:
            if any(x == e for x, _ in pairs):
                continue
            o = e // 32
            base = loads.copy()
            base[:, o] -= W[:, e]
            for d in sorted(free - {o}):
                a = _fill(base[:, [o, d]], W[:, e], q)
                lo = base.copy()
                lo[:, o] += a[:, 0]
                lo[:, d] += a[:, 1]
                sc = r_of(lo)
                if sc < best[0]:
                    best = (sc, (e, d), lo)
        if best[1] is None:
            break
        pairs.append(best[1])
        used[best[1][1]] += 1
        if used[best[1][1]] >= cap:
            free.discard(best[1][1])
        cur, loads = best[0], best[2]
    return pairs, cur
def fit(a, b, now, layers, k, q, margin):
    p1, p2, g1, g2 = {}, {}, {}, {}
    for l in layers:
        W = a[l].astype(np.float64)
        W = W[W.sum(1) > 0]
        if not len(W):
            continue
        base = np.mean([ratio(w, [], q) for w in W])
        p1[l], r1 = pick(W, q, 1)
        g1[l] = base - r1
        if k > len(layers):
            p2[l], r2 = pick(W, q, 2)
            g2[l] = r1 - r2
    order = sorted(p1, key=lambda l: (-g1[l], l))
    two = set(sorted(p2, key=lambda l: (-g2[l], l))[: max(0, k - len(order))])
    chosen = {l: (p2[l] if l in two else p1[l]) for l in order[:k]}
    B = b.sum(1)
    cur = {l: [(int(e), int(d)) for e, d in now[l] if e >= 0] for l in layers}
    check_now = float(np.mean([ratio(B[l], cur[l], q) for l in layers]))
    check_fit = float(np.mean([ratio(B[l], chosen.get(l, []), q) for l in layers]))
    return {"switch": bool(check_fit <= check_now - margin), "check_now": check_now, "check_fit": check_fit,
            "pairs": {str(l): [list(map(int, x)) for x in v] for l, v in chosen.items()}}
if __name__ == "__main__":
    try:
        os.nice(10)
    except OSError:
        pass
    z = np.load(sys.argv[1])
    out = fit(z["a"], z["b"], z["now"], [int(x) for x in z["layers"]], int(z["k"]), int(z["q"]), float(z["margin"]))
    with open(sys.argv[2], "w") as f:
        json.dump(out, f)
