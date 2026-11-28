import logging
from dataclasses import dataclass

import torch
import torch.distributed as dist

from sglang.srt.runtime_context import get_exec

logger = logging.getLogger(__name__)


@dataclass
class State:
    layers: list | None = None
    samples: int = 0
    refreshes: int = 0
    window: int = 0
    done: bool = False


def attach_buffers(layer):
    if get_exec().deterministic.enable_deterministic_inference:
        return
    z = torch.zeros(layer.global_num_experts, dtype=torch.int64)
    layer.register_buffer("_hopper_adapt_count", z, persistent=False)


def count_prefill(exps, topk_ids, local_ids, ep_rank, mode):
    c = getattr(exps, "_hopper_adapt_count", None)
    if c is None or mode is None or not mode.is_extend() or mode.is_target_verify():
        return
    if local_ids or ep_rank == 0:
        idx = topk_ids.reshape(-1).long()
        c.index_add_(0, idx.clamp_min(0), (idx >= 0).long())


def _collect(model):
    return sorted(
        (
            (int(m._hopper_layer_idx), m)
            for m in model.modules()
            if getattr(m, "_hopper_adapt_count", None) is not None
            and getattr(m, "_hopper_rep_table", None) is not None
            and getattr(m, "_hopper_moe_state", m) is not None
        ),
        key=lambda x: x[0],
    )


def _groups():
    from sglang.srt.runtime_context import get_parallel

    g = get_parallel().tp_group
    return g.device_group, g.cpu_group, g.rank_in_group, g.world_size


def maybe_refresh(model, st, forward_batch):
    if (
        not torch.cuda.is_available()
        or torch.cuda.is_current_stream_capturing()
        or st.done
    ):
        return
    if st.layers is None:
        st.layers = _collect(model)
        if not st.layers:
            st.done = True
            logger.info("Adaptive replicas: no pg layer with replicas; off.")
            return
        # Refresh after one prefill/replica slot, then 8x more; exclude dummy warm-ups.
        st.window = max(len(m.replica_plan["order"]) for _, m in st.layers)
        for _, m in st.layers:
            m._hopper_adapt_count.zero_()
        logger.info("Adaptive replicas on for %d layers.", len(st.layers))
    mode = forward_batch.forward_mode
    if mode.is_extend() and not mode.is_target_verify():
        st.samples += 1
        if st.samples >= st.window:
            st.samples, st.window = 0, st.window * 8
            _refresh(st)
            st.refreshes += 1
            st.done = st.done or st.refreshes >= 2


def _plan_greedy(home, total, R, world):
    """Place R replicas/rank, hottest first, on the least-loaded rank; each takes half its expert's traffic."""
    load = [0.0] * world
    for e, h in enumerate(home):
        load[h] += total[e]
    slots, pairs = [R] * world, []
    for e in sorted(range(len(home)), key=lambda x: (-total[x], x)):
        free = [q for q in range(world) if slots[q] and q != home[e]]
        if free and len(pairs) < R * world:
            q = min(free, key=load.__getitem__)
            pairs.append((e, q))
            slots[q] -= 1
            load[q] += total[e] / 2
            load[home[e]] -= total[e] / 2
    return pairs


def _refresh(st):
    dev_g, _, _, world = _groups()
    if _sp() is None:
        st.layers = []
        st.done = True
        logger.info("Adaptive replicas: no SP buffers; off.")
        return
    totals = torch.stack([m._hopper_adapt_count for _, m in st.layers])
    dist.all_reduce(totals, group=dev_g)
    plans = {}
    for (li, m), tot in zip(st.layers, totals.tolist()):
        R = len(m.replica_plan["order"]) // world
        plans[li] = _plan_greedy(m.replica_plan["home"], tot, R, world)
    _apply_plans(st, plans)
    logger.info("Adaptive replicas: refresh %d applied.", st.refreshes + 1)


def _sp():
    from sglang.srt.layers.muse_spark.hopper.sp import hopper_sp

    return hopper_sp().ce


def _peer_transfer(st, copies):
    """Transfer between forwards through symmetric peers; NCCL P2P would add unbudgeted buffers (3.6 GiB/GPU on TP8)."""
    cap, at, put, get = 4 * st.g[0].numel(), [0] * st.world, [], []
    for src, dst, s_tens, d_tens, sizes in copies:
        for i, n in enumerate(sizes):
            if st.rank == src:
                put.append((at[src], s_tens[i].reshape(-1).view(torch.uint8), src))
            if st.rank == dst:
                get.append((at[src], d_tens[i].view(-1).view(torch.uint8), src))
            at[src] += n
    if not max(at):
        return
    torch.cuda.synchronize()
    bufs = [st.hdl.get_buffer(p, (cap,), torch.uint8, 0) for p in range(st.world)]
    for lo in range(0, max(at), cap):
        for jobs in (put, get):
            for a, t, src in jobs:
                x0, x1 = max(a, lo), min(a + t.numel(), lo + cap)
                if x0 < x1:
                    part, mine = bufs[src][x0 - lo : x1 - lo], t[x0 - a : x1 - a]
                    if jobs is put:
                        part.copy_(mine)
                    else:
                        mine.copy_(part)
            st.hdl.barrier(channel=3)


def plan_slots(old_ord, old_rk, pairs, world, R, nh, me, mine):
    old = [[e for e, r in zip(old_ord, old_rk) if r == q] for q in range(world)]
    old[me] = list(mine)
    new = [[e for e, r in pairs if r == q] for q in range(world)]
    loc, cp = [], []
    for q in range(world):
        keep = set(old[q]) & set(new[q])
        s = [e if e in keep else None for e in old[q]] + [None] * (R - len(old[q]))
        for e in new[q]:
            if e not in keep:
                i = s.index(None)
                s[i] = e
                cp.append((e, q, nh + i))
        loc.append(s)
    return loc, cp


def _apply_plans(st, plan):
    from sglang.srt.layers.muse_spark.hopper.pg_moe import rep_table

    _, _, rank, world = _groups()
    copies_all, todo = [], []
    keys = ("pg_wsf13", "pg_wsf2", "w13_gs32", "w2_gs32")
    for li, m in st.layers:
        pairs = plan.get(li)
        if not pairs:
            continue
        rp = m.replica_plan
        R, home = len(rp["order"]) // world, rp["home"]
        if (
            any(home[e] == r for e, r in pairs)
            or any(sum(r == q for _, r in pairs) != R for q in range(world))
            or len({e for e, _ in pairs}) != len(pairs)
        ):
            logger.warning("Adaptive replicas: layer %d bad plan; kept.", li)
            continue
        local, copies = plan_slots(
            rp["order"],
            rp["rank"],
            pairs,
            world,
            R,
            m.num_home_experts,
            rank,
            rp["local"],
        )
        mine_home = [e for e, h in enumerate(home) if h == rank]
        ts = getattr(m, "_slots", None) or [m._hopper_moe_state[k] for k in keys]
        sizes = [t[0].numel() * t.element_size() for t in ts]
        for e, q, slot in copies:
            h = home[e]
            s = [t[mine_home.index(e)] for t in ts] if rank == h else []
            d = [t[slot] for t in ts] if rank == q else []
            copies_all.append((h, q, s, d, sizes))
        todo.append((m, rp, pairs, local[rank], mine_home))
    _peer_transfer(_sp(), copies_all)
    for m, rp, pairs, my_loc, mine_home in todo:
        mine = [e for e in my_loc if e is not None]
        ids = mine_home + mine
        order, holder = [e for e, _ in pairs], [r for _, r in pairs]
        tab = m._hopper_rep_table
        tab.copy_(rep_table(rp, ids, order, holder).to(tab.device))
        m.replica_plan = dict(rp, order=order, rank=holder, local=mine)
        if getattr(m, "local_expert_ids", None) is not None:
            m.local_expert_ids = ids
