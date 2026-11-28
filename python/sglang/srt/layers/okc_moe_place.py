"""Swap-limited expert placement on EP8 (SGLANG_OPT_MUSE_MOE_PLACEMENT). Physical expert id = 32 x rank + slot."""
import logging
import time

import torch

logger = logging.getLogger(__name__)
LAYERS = []
COUNT, K = 1 << 25, 8
_S = {"ticks": 0, "todo": None, "done": [0, 0, 0.0]}


def tick():
    from sglang.srt.distributed import get_tp_group

    ls = [st for st in LAYERS if st["rep"] is not None]
    _S["ticks"] += 1
    if not ls or _S["todo"] == []:
        return
    tp = get_tp_group()
    if _S["ticks"] == 1:
        for st in ls:
            st["w"][14].zero_()
    elif _S["todo"] is None and _S["ticks"] % 64 == 0:
        c = [x for _, x in sorted(tp.all_gather_object((ls[0]["lo"], torch.stack([st["w"][14] for st in ls]).tolist())))]
        if sum(sum(map(sum, x)) for x in c) >= COUNT:
            ready = len({len(x) for x in c}) == 1
            _S["todo"] = [(st, fit([v for x in c for v in x[i]], K)) for i, st in enumerate(ls)][::-1] if ready else []
    elif _S["todo"]:
        t, (st, swaps) = time.perf_counter(), _S["todo"].pop()
        if swap(st, swaps, lambda ok: all(tp.all_gather_object(ok))):
            d = _S["done"] = [x + y for x, y in zip(_S["done"], (1, len(swaps), time.perf_counter() - t))]
            if not _S["todo"]:
                logger.info("MoE expert placement: %d layers switched, %d swaps, %.2f s of pauses", *d)
        else:
            _S["todo"] = []
            logger.warning("MoE expert placement stopped: a rank failed to move experts (%d layers switched)", _S["done"][0])


def fit(score, k):
    rank, swaps = [e >> 5 for e in range(256)], []
    for _ in range(k):
        load = [sum(s for e, s in enumerate(score) if rank[e] == r) for r in range(8)]
        hi, lo = load.index(max(load)), load.index(min(load))
        gap = load[hi] - load[lo]
        pairs = [(abs(gap - 2 * (score[a] - score[b])), a, b) for a in range(32 * hi, 32 * hi + 32) for b in range(32 * lo, 32 * lo + 32)
                 if 0 < score[a] - score[b] < gap and rank[a] == hi and rank[b] == lo]
        if not pairs:
            break
        _, a, b = min(pairs)
        rank[a], rank[b] = lo, hi
        swaps.append((a, b))
    return swaps


def swap(st, swaps, vote, flip=True):
    from sglang.srt.layers.okc_moe_prefill import module

    rep, p = st["rep"], list(range(256))
    me, n, dev = rep["rank"], rep["slots"], st["map"].device
    agree = lambda ok: torch.cuda.synchronize() or vote(ok)
    torch.cuda.synchronize()
    for i in range(0, len(swaps), n):
        got, ok = [(b, a & 31) if a >> 5 == me else (a, b & 31) for a, b in swaps[i:i + n] if me in (a >> 5, b >> 5)], True
        try:
            plan = torch.tensor([[x >> 5, x & 31, me] for x, _ in got] + [[0, 0, -1]] * (n - len(got)), dtype=torch.int32, device=dev)
            module(st["sc6"]).w4_pull(plan, rep["peers"], rep["x13"], rep["x2"], me)
        except Exception:
            logger.exception("MoE expert placement: pull failed")
            ok = False
        if not agree(ok):
            if i and not swap(st, swaps[:i], vote, False):
                raise RuntimeError("MoE expert placement: undo failed, a layer is half-switched")
            return False
        for j, x in ((12, rep["x13"]), (13, rep["x2"])):
            for r, (_, slot) in enumerate(got):
                st["w"][j].view(32, -1)[slot].copy_(x.view(n, -1)[r])
    for a, b in swaps if flip else []:
        p[a], p[b] = b, a
    p = torch.tensor(p, device=dev)
    for t in [rep["gs13x"], rep["gs2x"]] + ([st["m1rs"]["gs"]] if st.get("m1rs") else []):
        t.copy_(t[p])
    for x, j in (("gs13x", 2), ("gs2x", 5)):
        st[x].copy_(rep[x][st["lo"]:st["lo"] + 32])
        st["w"][j].copy_(st[x] / 2048)
    st["map"].copy_(p[st["map"].long()])
    if flip:
        st["w"][14].zero_()
    return agree(True)
