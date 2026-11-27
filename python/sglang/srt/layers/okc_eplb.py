"""Runtime EP load balancing for Muse Spark NVFP4 experts on Hopper (okc_moe_hy).

Each MoE layer waits for the EP rank with the most routes. A few Muse experts take most prefill tokens and the
contiguous stock placement can stack them on one rank (real routing: busiest rank 1.8x the mean; its expert GEMMs 40%
faster when balanced). Ranks count large prefill batches' routes per layer (served batches only: the counters restart
after the graph-capture warmups); after SGLANG_OKC_EPLB_TOKENS prefill tokens all ranks derive one swap plan from rank
0's counts, broadcast the moved experts' kernel-layout slices between forwards
(NCCL, outside CUDA graphs) and update each layer's id table (expert -> owner * 32 + slot) that both kernels read.
Weights move, never change. SGLANG_OKC_EPLB=0: stock placement."""
import logging
import os
import time

import torch

logger = logging.getLogger(__name__)
ENABLED = os.environ.get("SGLANG_OKC_EPLB", "1") == "1"
AT_TOKENS = [int(v) for v in os.environ.get("SGLANG_OKC_EPLB_TOKENS", "65536,524288,4194304").split(",") if v]
MAX_SWAPS = int(os.environ.get("SGLANG_OKC_EPLB_SWAPS", "12"))
MIN_GAIN = 0.005  # a swap must lower the busiest rank's load by this share of the mean load
COUNT_MIN = 1024  # count the routes of batches at least this large (prefill chunks, not decode)
EP, PER = 8, 32
_S = {"layers": [], "owner": {}, "tokens": 0, "round": 0, "off": not ENABLED, "ones": {}, "live": False}


def register(st):
    """Once per NVFP4 MoE layer, in load order, on every rank: its okc_moe_hy state or None."""
    if st is not None and not _S["off"]:
        dev = st["w13r"].device
        if dev not in _S["ones"]:
            _S["ones"][dev] = torch.ones(32768 * 8, dtype=torch.float32, device=dev)
        st["eplb"] = {"tab": torch.arange(256, dtype=torch.int32, device=dev),
                      "cnt": torch.zeros(256, dtype=torch.float32, device=dev), "ones": _S["ones"][dev]}
        if st.get("wgs") is not None:
            st["wgs"]["w"].append(st["eplb"]["tab"])  # w[14]: the WGS kernel's id remap
    _S["layers"].append(st if st is not None and "eplb" in st else None)


def count(st, topk_ids):
    eb = st.get("eplb")
    n = topk_ids.numel()
    if eb is not None and topk_ids.shape[0] >= COUNT_MIN and n <= eb["ones"].numel():
        eb["cnt"].index_add_(0, topk_ids.reshape(-1).long(), eb["ones"][:n])


def remap(st, topk_ids):
    eb = st.get("eplb")
    return topk_ids if eb is None else eb["tab"].index_select(0, topk_ids.reshape(-1)).view(topk_ids.shape)


def step(runner, forward_batch):
    """Before each target forward on every rank (all ranks run the same batches)."""
    if _S["off"] or _S["round"] >= len(AT_TOKENS) or getattr(runner, "is_draft_worker", False):
        return
    mode = getattr(forward_batch, "forward_mode", None)
    n = int(getattr(forward_batch, "extend_num_tokens", 0) or 0)
    if getattr(mode, "name", "") not in ("EXTEND", "MIXED") or n < COUNT_MIN or torch.cuda.is_current_stream_capturing():
        return
    if not _S["live"]:  # first served prefill batch: drop the routes of the graph-capture warmups (dummy tokens)
        _S["live"] = True
        for st in _S["layers"]:
            if st is not None:
                st["eplb"]["cnt"].zero_()
    if _S["tokens"] >= AT_TOKENS[_S["round"]]:
        _S["round"] += 1
        try:
            from sglang.srt.distributed import get_tp_group

            g = get_tp_group()
            rebalance(g.world_size, g.rank_in_group, g.device_group, list(g.ranks))
        except Exception as e:  # noqa: BLE001  (raised before any move, on every rank alike)
            _S["off"] = True
            logger.warning("okc_eplb: off (%r)", e)
    _S["tokens"] += n


def plan(h, owner, max_swaps):
    """Swap experts off the busiest rank while that lowers the max load (few moves)."""
    import bisect

    owner = list(owner)
    on = [[e for e in range(256) if owner[e] == r] for r in range(EP)]
    load = [sum(h[e] for e in on[r]) for r in range(EP)]
    eps = MIN_GAIN * sum(load) / EP
    for _ in range(max_swaps):
        hi = max(range(EP), key=lambda r: (load[r], -r))
        best = None
        for r in range(EP):
            gap = load[hi] - load[r]
            if r == hi or gap <= 0:
                continue
            bs = sorted((h[b], b) for b in on[r])
            keys = [v for v, _ in bs]
            for a in on[hi]:  # partner b with h[a] - h[b] closest to gap / 2
                i = bisect.bisect_left(keys, h[a] - gap / 2)
                for j in (i - 1, i):
                    if 0 <= j < len(bs) and h[a] > bs[j][0]:
                        d = h[a] - bs[j][0]
                        m = max(load[hi] - d, load[r] + d)
                        if best is None or m < best[0]:
                            best = (m, a, bs[j][1], r)
        if best is None or best[0] > load[hi] - eps:
            break
        _, a, b, r = best
        d = h[a] - h[b]
        on[hi].remove(a), on[r].remove(b), on[hi].append(b), on[r].append(a)
        load[hi], load[r] = load[hi] - d, load[r] + d
        owner[a], owner[b] = r, hi
    return owner, load


def rebalance(world, rank, group, ranks):
    t0 = time.time()
    layers = _S["layers"]
    if world != EP:
        raise RuntimeError(f"needs EP{EP}, got {world}")
    dev = next((st["w13r"].device for st in layers if st is not None), torch.device("cuda"))  # never a rank-local raise
    n = torch.tensor([len(layers), -len(layers)], dtype=torch.int64, device=dev)
    torch.distributed.all_reduce(n, op=torch.distributed.ReduceOp.MAX, group=group)
    if int(n[0]) != len(layers) or -int(n[1]) != len(layers):
        raise RuntimeError("ranks registered different MoE layer counts")
    # balance a layer only if every rank runs it on WGS + pf with the same scale decode
    code = [0 if st is None or st.get("wgs") is None else 1 + int(st["mod"] is _fast_mod()) for st in layers]
    lo_hi = torch.tensor(code + [-c for c in code], dtype=torch.int32, device=dev)
    torch.distributed.all_reduce(lo_hi, op=torch.distributed.ReduceOp.MAX, group=group)
    mx = lo_hi.tolist()
    active = [i for i in range(len(layers)) if code[i] and mx[i] == code[i] and -mx[len(layers) + i] == code[i]]
    flag = torch.tensor([len(active)], dtype=torch.int32, device=dev)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN, group=group)
    if int(flag) != len(active):
        raise RuntimeError("ranks disagree on the layers to balance")
    if not active:
        return
    cnt = torch.stack([layers[i]["eplb"]["cnt"] for i in active])
    torch.distributed.broadcast(cnt, src=ranks[0], group=group)  # identical plans on every rank
    gs = torch.stack([torch.stack((layers[i]["w13_gs"], layers[i]["w2_gs"])) for i in active])  # [A, 2, 32]
    gs_all = [torch.empty_like(gs) for _ in range(world)]
    torch.distributed.all_gather(gs_all, gs, group=group)
    counts = cnt.cpu().tolist()
    plans, before, after = [], 0.0, 0.0
    for li, i in enumerate(active):
        h = counts[li]
        own = _S["owner"].setdefault(i, [[e // PER, e % PER] for e in range(256)])
        new_owner, load = plan(h, [o[0] for o in own], MAX_SWAPS)
        mean = max(sum(h) / EP, 1.0)
        before += max(sum(h[e] for e in range(256) if own[e][0] == r) for r in range(EP)) / mean
        after += max(load) / mean
        free = {r: sorted(own[e][1] for e in range(256) if own[e][0] == r and new_owner[e] != r) for r in range(EP)}
        plans.append([(e, own[e][0], own[e][1], new_owner[e], free[new_owner[e]].pop(0))
                      for e in range(256) if new_owner[e] != own[e][0]])
    # allocate before the first move, then vote: no rank can fail half way
    st0 = layers[active[0]]
    nmax = max([sum(1 for m in mv if m[3] == rank) for mv in plans] + [1])
    go = 1
    try:
        stage13 = torch.empty((nmax + 1,) + tuple(st0["w13r"].shape[1:]), dtype=st0["w13r"].dtype, device=dev)
        stage2 = torch.empty((nmax + 1,) + tuple(st0["w2r"].shape[1:]), dtype=st0["w2r"].dtype, device=dev)
    except RuntimeError:
        go = 0
    vote = torch.tensor([go], dtype=torch.int32, device=dev)
    torch.distributed.all_reduce(vote, op=torch.distributed.ReduceOp.MIN, group=group)
    if not int(vote):
        raise RuntimeError("no memory to stage the moved experts on some rank")
    for li, i in enumerate(active):
        st, moves, own = layers[i], plans[li], _S["owner"][i]
        w13, w2 = st["w13r"], st["w2r"]
        mine = []
        for e, rs, ss, rd, sd in moves:  # the same order on every rank
            if rank == rs:
                t13, t2 = w13[ss], w2[ss]
            elif rank == rd:
                t13, t2 = stage13[len(mine)], stage2[len(mine)]
                mine.append((rs, ss, sd))
            else:
                t13, t2 = stage13[nmax], stage2[nmax]
            torch.distributed.broadcast(t13, src=ranks[rs], group=group)
            torch.distributed.broadcast(t2, src=ranks[rs], group=group)
        for j, (rs, ss, sd) in enumerate(mine):
            w13[sd].copy_(stage13[j])
            w2[sd].copy_(stage2[j])
            st["w13_gs"][sd] = gs_all[rs][li, 0, ss]
            st["w2_gs"][sd] = gs_all[rs][li, 1, ss]
        for e, rs, ss, rd, sd in moves:
            own[e] = [rd, sd]
        st["eplb"]["tab"].copy_(torch.tensor([o[0] * PER + o[1] for o in own], dtype=torch.int32))
    del stage13, stage2
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
    if rank == 0:
        a = len(active)
        logger.warning("okc_eplb: round %d after %d prefill tokens: %d layers, busiest/mean %.2f -> %.2f, %d experts "
                       "moved, %.2f s", _S["round"], _S["tokens"], a, before / a, after / a,
                       sum(len(m) for m in plans), time.time() - t0)


def _fast_mod():
    try:
        from sglang.srt.layers import okc_moe_pf as pf
    except ImportError:
        import okc_moe_pf as pf
    return pf._MOD.get(True)
