# Copyright 2026 KarLex AI, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Adaptive expert placement for the Hopper NVFP4 MoE engine (EP).

With expert parallelism each rank serves a fixed slice of the 256 experts, so
the step waits for the rank whose experts received the most routes. This module
counts the routes per expert as the server runs and, from time to time, swaps
experts between ranks so that the busiest rank's load drops:

* prefill: routes are counted in the remap kernel that maps logical to
  physical expert ids; after ``FIRST_CHUNKS`` prefill chunks, and then every
  ``EVERY_CHUNKS``, a plan swaps hot experts of the busiest rank with cold ones;
* verify: the physical ids of sampled verify steps are counted too, and the
  plan is then refined to lower the busiest rank's modelled verify cost while
  every rank's prefill load stays within the prefill plan's maximum.

Moves are applied in place, a few layers per forward, with an all-to-all of
the experts' packed weights on a dedicated NCCL group; every rank computes the
same plan from the same broadcast counts. The model's output is unchanged up to
the floating-point rounding of the tensor-parallel sums, which depends on which
rank holds an expert. ``SGLANG_MUSE_SPARK_HOPPER_PLACEMENT=off`` keeps the
checkpoint's placement.
"""
import logging

import torch
import torch.distributed as dist

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

ADAPT = envs.SGLANG_MUSE_SPARK_HOPPER_PLACEMENT.get() == "adaptive"
# Rebalance cadence, in prefill chunks (of --chunked-prefill-size tokens): the
# first plan after FIRST_CHUNKS chunks, then every EVERY_CHUNKS; verify history
# halves every HALF_CHUNKS chunks' worth of verify tokens.
FIRST_CHUNKS, EVERY_CHUNKS, HALF_CHUNKS = 3, 16, 128
# Set from the chunk size when the first layer registers (tokens).
FIRST = EVERY = HALF = DEVERY = 0
# Swaps per layer and plan, forwards to wait before moving, layers moved per
# forward, NCCL CTAs of the move group, experts per rank and round of the
# all-to-all, and the sampling of prefill routes.
SWAPS, WAIT, STEP, CTAS, SLOTS, SAMPLE = 4, 64, 2, 2, 1, 1
# A plan must lower the busiest rank's load by MIN_GAIN; route history decays
# by DECAY per plan; batches of at least BIG tokens are counted as prefill.
MIN_GAIN, DECAY, BIG = 0.03, 0.5, 1024
# Verify objective: every DSAMPLE-th verify forward is counted, up to DSWAPS
# extra swaps per layer. Modelled verify cost of a rank: CA us per expert it
# touches plus CB us per route (a fit of the decode kernels' cost on SM90); a plan
# is applied when it lowers the busiest rank by DGAIN of the mean, with every
# rank's prefill routes at most (1 + PTOL) x the prefill plan's busiest.
DECODE, DSAMPLE, DSWAPS = ADAPT, 4, 4
CA, CB, DGAIN, PTOL = 7.6, 0.13, 0.02, 0.0
# Verify batches of up to DMAX tokens are counted: the largest verify batch,
# max running requests x draft tokens per request (set when the first layer registers).
DMAX = 0


def _set_cadence(chunk: int) -> None:
    global FIRST, EVERY, HALF, DEVERY
    FIRST, EVERY, HALF = FIRST_CHUNKS * chunk, EVERY_CHUNKS * chunk, HALF_CHUNKS * chunk
    DEVERY = EVERY
    _AD["next"] = FIRST


_SRC = r'''
// logical -> physical ids (ids outside [0, ne) -> -1); with cnt, also the logical route counts of every every-th token;
// with ti, also a copy of the physical ids (the verify ids that pl_dcount counts)
extern "C" __global__ void __launch_bounds__(256) pl_remap(const int* __restrict__ ids, const int* __restrict__ l2p,
                                                           int* __restrict__ out, int n, int ne, int* __restrict__ cnt,
                                                           int every, int* __restrict__ ti) {
  __shared__ int s[256];
  if (cnt != nullptr) {
    for (int i = threadIdx.x; i < ne; i += 256) s[i] = 0;
    __syncthreads();
  }
  for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
    const int e = ids[i];
    const bool ok = (unsigned)e < (unsigned)ne;
    out[i] = ok ? l2p[e] : -1;
    if (ti != nullptr) ti[i] = out[i];
    if (cnt != nullptr && ok && (i >> 3) % every == 0) atomicAdd(&s[e], 1);
  }
  if (cnt != nullptr) {
    __syncthreads();
    for (int i = threadIdx.x; i < ne; i += 256)
      if (s[i] != 0) atomicAdd(&cnt[i], s[i]);
  }
}
'''
_DSRC = r'''
extern "C" __global__ void __launch_bounds__(256) pl_dcount(int* __restrict__ ids, const long long* __restrict__ l2p,
                                                            int n, int ld, int ne, int* __restrict__ dc, int dld) {
  __shared__ int inv[256], h[256];
  const int L = blockIdx.x;
  const int* map = reinterpret_cast<const int*>(l2p[L]);
  for (int i = threadIdx.x; i < 256; i += 256) {
    inv[i] = -1;
    h[i] = 0;
  }
  __syncthreads();
  for (int i = threadIdx.x; i < ne; i += 256) {
    const int p = map[i];
    if ((unsigned)p < (unsigned)ne) inv[p] = i;
  }
  __syncthreads();
  int* row = ids + (long long)L * ld;
  for (int i = threadIdx.x; i < n; i += 256) {
    const int p = row[i];
    row[i] = -1;
    if ((unsigned)p < (unsigned)ne && inv[p] >= 0) atomicAdd(&h[inv[p]], 1);
  }
  __syncthreads();
  for (int e = threadIdx.x; e < ne; e += 256) {
    const int c = h[e];
    if (c != 0) {
      atomicAdd(&dc[(long long)L * ne + e], c);
      atomicAdd(&dc[dld + (long long)L * ne + e], 1);
    }
  }
}
'''
_MOD = None
_DMOD = None
_AD = {"layers": [], "counts": None, "hist": None, "tokens": 0, "next": FIRST, "n": 0, "state": "off", "due_n": 0,
       "snap": None, "snap_ev": None, "todo": [], "run": None, "live": False, "fwd": 0, "due_at": (0, 0),
       "fwd_ev": None, "grp": None, "ids": None, "dc": None, "dsnap": None, "dhist": None, "ptrs": None, "vfwd": 0,
       "dsteps": 0, "dtok": 0, "vtok": 0, "last_tok": 0, "dsnap_steps": (0, 0, 0)}


class _Module:
    def __init__(self, src=_SRC, name="muse_moe_placement", fns=("pl_remap",)):
        from cuda.bindings import driver as cu

        from sglang.srt.layers.muse_spark_hopper.kernels import nvrtc as nv

        self.cu, self.nv = cu, nv
        self.module = nv.load_module(nv.compile_cubin(src, name))
        self.fns = {f: nv.check(cu.cuModuleGetFunction(self.module, f.encode())) for f in fns}

    def launch(self, fn, grid, stream, args):
        self.nv.launch(self.fns[fn], grid, 256, stream, self.nv.pointers(args))


def build():
    global _MOD, _DMOD
    if _MOD is None:
        _MOD = _Module()
    if DECODE and _DMOD is None:
        _DMOD = _Module(_DSRC, "muse_moe_placement_dc", ("pl_dcount",))
    return _MOD


def _schedule_sizes():
    """(prefill chunk tokens, largest verify batch in tokens) from the server arguments; 0 when unknown."""
    try:
        from sglang.srt.runtime_context import get_schedule, get_spec

        chunk = int(get_schedule().chunked_prefill_size or 0)
        verify = int(get_schedule().max_running_requests or 0) * int(get_spec().speculative_num_draft_tokens or 0)
        return chunk, verify
    except Exception:  # noqa: BLE001 - not known in this process
        return 0, 0


def register(layer, state) -> None:
    """Put one MoE layer (just repacked by moe.prepare_in_place) under adaptive placement."""
    global ADAPT, DECODE, DMAX
    if not ADAPT or type(layer).__name__ != "MuseSpark1xFp4Experts":
        return
    ne, per = layer.global_num_experts, layer.num_local_experts
    dev = state["m8"]["w13p"].device
    if _AD["counts"] is None:
        chunk, DMAX = _schedule_sizes()
        if DMAX <= 0:
            # The request limit is not fixed yet at load: count verify batches of up to
            # one eighth of a prefill chunk (graph-sized decode batches are far smaller).
            DMAX = chunk // 8
        DECODE = DECODE and DMAX > 0
        from sglang.srt.layers.dp_attention import is_dp_attention_enabled

        # The counts and plans need every EP rank to see the same batches (no DP attention) and 8 routes per token.
        if ne > 256 or ne % per or chunk <= 0 or is_dp_attention_enabled() or getattr(layer, "top_k", 8) != 8:
            logger.info("Muse Spark Hopper expert placement: off (%d experts, %d per rank, prefill chunk %d, "
                        "top-%s, DP attention %s)", ne, per, chunk, getattr(layer, "top_k", None),
                        is_dp_attention_enabled())
            ADAPT = DECODE = False
            return
        _set_cadence(chunk)
        build()
        # One row of route counts per MoE layer (up to 128 layers), one column per expert.
        _AD["counts"] = torch.zeros((128, ne), dtype=torch.int32, device=dev)
        if DECODE:
            # The physical ids (top-8 per token) of each layer's last verify-sized batch.
            _AD["ids"] = torch.full((128, DMAX * 8), -1, dtype=torch.int32, device=dev)
            _AD["dc"] = torch.zeros((2, 128, ne), dtype=torch.int32, device=dev)
        _setup(state["m8"])
    if len(_AD["layers"]) >= _AD["counts"].shape[0]:
        return  # more MoE layers than count rows: the rest keep their placement
    pl = {"l2p": torch.arange(ne, dtype=torch.int32, device=dev), "p2l": list(range(ne)),
          "row": _AD["counts"][len(_AD["layers"])], "idx": len(_AD["layers"])}
    state["placement"] = pl
    _AD["layers"].append({"pl": pl, "m8": state["m8"], "pf": state.get("pf"), "per": per})


def _group(g):
    opts = dist.ProcessGroupNCCL.Options()
    opts.config.max_ctas = CTAS
    return dist.new_group(g.ranks, backend="nccl", pg_options=opts, use_local_synchronization=True)


def _setup(m8) -> None:
    """At load (before the KV pool is sized): move buffers and group, warmed on every peer pair as the moves use it."""
    from sglang.srt.distributed.parallel_state import get_moe_ep_group

    g = get_moe_ep_group()
    nr, r = g.world_size, g.rank_in_group
    w13, w2 = m8["w13p"], m8["w2p"]
    b0, b1 = w13[0].numel() * w13.element_size(), w2[0].numel() * w2.element_size()
    so = (b0 + b1 + 15) // 16 * 16
    dev = w13.device
    _AD.update(nr=nr, rank=r, eb=(b0, b1, so, so + 16), cuda=dev.type == "cuda",
               buf=torch.empty((2, SLOTS * (so + 16)), dtype=torch.uint8, device=dev))
    if nr > 1:
        _AD["grp"] = _group(g)
        for k in range(1, nr):
            _a2a({(r + k) % nr: 1}, {(r - k) % nr: 1})
        dist.broadcast(_AD["counts"], group=_AD["grp"], group_src=0)
        if _AD["dc"] is not None:
            dist.broadcast(_AD["dc"], group=_AD["grp"], group_src=0)
        if _AD["cuda"]:
            torch.cuda.synchronize(dev)
    logger.info("Muse Spark Hopper expert placement: adaptive (first plan after %d prefill tokens, then every %d; "
                "%d EP ranks; verify objective %s)", FIRST, EVERY, nr, "on" if DECODE else "off")


def remap(pl, ids):
    """Logical expert ids [T, 8] -> physical ids under the current placement (and the route counts)."""
    n = ids.numel()
    if n == 0:
        return ids
    out = torch.empty_like(ids)
    s = torch.cuda.current_stream(ids.device).cuda_stream
    l2p = pl["l2p"]
    cnt = pl["row"].data_ptr() if pl["row"] is not None and ids.shape[0] >= BIG else 0
    # Verify-sized batches also leave their physical ids for the verify counts (_dcount).
    ti = _AD["ids"][pl["idx"]].data_ptr() if _AD["ids"] is not None and ids.shape[0] <= DMAX else 0
    build().launch("pl_remap", min(128, (n + 255) // 256), s,
                   (ids.data_ptr(), l2p.data_ptr(), out.data_ptr(), n, l2p.numel(), cnt, SAMPLE, ti))
    return out


def on_forward_pass_end(forward_batch) -> None:
    if not _AD["layers"]:
        return
    if not _AD["live"]:
        _AD["live"] = True
        _AD["counts"].zero_()
        if _AD["dc"] is not None:
            _AD["dc"].zero_()
    _AD["fwd"] += 1
    mode = forward_batch.forward_mode
    if _AD["dc"] is not None and mode.is_target_verify():
        _dcount(forward_batch)
    if mode.is_extend() and not mode.is_target_verify():
        _AD["tokens"] += int(getattr(forward_batch, "extend_num_tokens", 0) or 0)
        if _AD["state"] == "off" and _AD["tokens"] >= _AD["next"]:
            _AD["next"] = _AD["tokens"] + EVERY
            _snapshot()
    if _AD["state"] == "due":
        _AD["due_n"] += 1
        if _AD["due_n"] >= WAIT:
            _start("incremental")
    if _AD["state"] == "moving":
        _step(STEP)
    if _AD["fwd_ev"] is None:
        _AD["fwd_ev"] = torch.cuda.Event()
    _AD["fwd_ev"].record()


def _dcount(fb) -> None:
    _AD["vfwd"] += 1
    ii = getattr(fb, "input_ids", None)
    n = 0 if ii is None else int(ii.shape[0])
    _AD["vtok"] += n
    if _AD["vfwd"] % DSAMPLE == 0 and 0 < n <= DMAX:
        ids, dc = _AD["ids"], _AD["dc"]
        if _AD["ptrs"] is None:
            _AD["ptrs"] = torch.tensor([L["pl"]["l2p"].data_ptr() for L in _AD["layers"]], dtype=torch.int64,
                                       device=ids.device)
        build()
        _DMOD.launch("pl_dcount", len(_AD["layers"]), torch.cuda.current_stream(ids.device).cuda_stream,
                     (ids.data_ptr(), _AD["ptrs"].data_ptr(), n * 8, ids.shape[1], dc.shape[2], dc.data_ptr(),
                      dc.shape[1] * dc.shape[2]))
        _AD["dsteps"] += 1
        _AD["dtok"] += n
    if DECODE and _AD["state"] == "off" and _AD["vtok"] >= DEVERY:
        _snapshot()


def _snapshot() -> None:
    n = len(_AD["layers"])
    if _AD["grp"] is not None:
        dist.broadcast(_AD["counts"], group=_AD["grp"], group_src=0)
        if _AD["dc"] is not None:
            dist.broadcast(_AD["dc"], group=_AD["grp"], group_src=0)
    if _AD["snap"] is None:
        _AD["snap"] = torch.empty((n, _AD["counts"].shape[1]), dtype=torch.int32, pin_memory=True)
    _AD["snap"].copy_(_AD["counts"][:n], non_blocking=True)
    if _AD["dc"] is not None:
        if _AD["dsnap"] is None:
            _AD["dsnap"] = torch.empty((2, n, _AD["dc"].shape[2]), dtype=torch.int32, pin_memory=True)
        _AD["dsnap"].copy_(_AD["dc"][:, :n], non_blocking=True)
        _AD["dc"].zero_()
        _AD["dsnap_steps"] = (_AD["dsteps"], _AD["dtok"], _AD["vtok"])
        _AD.update(dsteps=0, dtok=0, vtok=0)
    _AD["snap_ev"] = torch.cuda.Event()
    _AD["snap_ev"].record()
    _AD["counts"].zero_()
    _AD.update(due_n=0, due_at=(_AD["fwd"], _AD["tokens"]), state="due")


def _start(trigger) -> None:
    _AD["snap_ev"].synchronize()
    cnt = _AD["snap"].to(torch.float64)
    _AD["hist"] = cnt if _AD["hist"] is None else _AD["hist"] * DECAY + cnt
    f = DECAY
    if DECODE:
        f = DECAY ** ((_AD["due_at"][1] - _AD["last_tok"] + _AD["dsnap_steps"][2]) / HALF)
        _AD["last_tok"] = _AD["due_at"][1]
    if _AD["dsnap"] is not None:
        dc = _AD["dsnap"].to(torch.float64)
        _AD["dhist"] = dc if _AD["dhist"] is None else _AD["dhist"] * f + dc
    _AD["n"] += 1
    _AD.update(todo=list(range(len(_AD["layers"]))), state="moving")
    _AD["run"] = {"n": _AD["n"], "trigger": trigger, "changed": 0, "moved": 0}


@torch.no_grad()
def _step(k) -> None:
    run = _AD["run"]
    for _ in range(min(k, len(_AD["todo"]))):
        i = _AD["todo"].pop(0)
        L = _AD["layers"][i]
        old = L["pl"]["p2l"]
        new = _plan_layer(i, L, old)
        if new != old:
            _move_layer(L, old, new)
            run["changed"] += 1
            run["moved"] += sum(1 for a, b in zip(old, new) if a != b)
    if not _AD["todo"]:
        _AD.update(state="off", run=None)
        logger.info("Muse Spark Hopper expert placement: plan %d applied (%d layers changed, %d experts moved)",
                    run["n"], run["changed"], run["moved"])


def _plan_layer(i, L, old):
    c, nr = _AD["hist"][i].tolist(), _AD["nr"]
    new = _sorted_local(_swap_plan(c, old, nr, SWAPS), nr)
    if _busiest(c, new, nr) > _busiest(c, old, nr) * (1.0 - MIN_GAIN):
        new = list(old)
    if DECODE:
        return _plan_verify(i, c, new, nr)
    return new


def _plan_verify(i, c, base, nr):
    """Refine the prefill plan `base` for the verify cost (see the module docstring)."""
    new, dh = base, _AD["dhist"]
    if dh is not None:
        d = [DSAMPLE * (CA * t + CB * r) for r, t in zip(dh[0][i].tolist(), dh[1][i].tolist())]
        mean = sum(d) / nr
        v0 = _busiest_abs(d, base, nr)
        if mean > 0 and v0 - mean >= DGAIN * mean:
            cand = _sorted_local(_capped_plan(c, d, base, nr, DSWAPS, PTOL), nr)
            if v0 - _busiest_abs(d, cand, nr) >= DGAIN * mean:
                new = cand
    return new


def _busiest_abs(w, p2l, nr):
    per = len(p2l) // nr
    return max(sum(w[e] for e in p2l[per * r:per * (r + 1)]) for r in range(nr))


def _capped_plan(c, d, p2l, nr, max_swaps, ptol):
    """Swaps between the busiest-verify rank and any other rank that lower the busiest verify load d most while every rank's prefill load c stays <= (1 + ptol) x p2l's busiest, until no swap helps or max_swaps."""
    import numpy as np

    per = len(p2l) // nr
    if nr < 2:
        return list(p2l)
    slots = np.array(p2l, dtype=np.int64).reshape(nr, per)
    P, V = np.asarray(c, dtype=np.float64)[slots], np.asarray(d, dtype=np.float64)[slots]
    lp, lv = P.sum(axis=1), V.sum(axis=1)
    cap = lp.max() * (1.0 + ptol) * (1.0 + 1e-12)
    for _ in range(max_swaps):
        hi = int(lv.argmax())
        oth = np.array([k for k in range(nr) if k != hi])
        rv, rp = np.full(nr - 1, -np.inf), np.full(nr - 1, -np.inf)
        for j, lo in enumerate(oth.tolist()):
            keep = oth[oth != lo]
            if keep.size:
                rv[j], rp[j] = lv[keep].max(), lp[keep].max()
        dv = V[oth][None, :, :] - V[hi][:, None, None]
        dp = P[oth][None, :, :] - P[hi][:, None, None]
        fv = np.maximum(np.maximum(lv[hi] + dv, lv[oth][None, :, None] - dv), rv[None, :, None])
        fp = np.maximum(np.maximum(lp[hi] + dp, lp[oth][None, :, None] - dp), rp[None, :, None])
        fv = np.where(fp <= cap, fv, np.inf)
        k = int(fv.argmin())
        if not fv.flat[k] < lv.max() * (1.0 - 1e-9):
            break
        ia, il, ib = (int(x) for x in np.unravel_index(k, fv.shape))
        lo = int(oth[il])
        for M, ld in ((P, lp), (V, lv)):
            ca, cb = M[hi, ia], M[lo, ib]
            ld[hi] += cb - ca
            ld[lo] += ca - cb
            M[hi, ia], M[lo, ib] = cb, ca
        slots[hi, ia], slots[lo, ib] = slots[lo, ib], slots[hi, ia]
    return [int(e) for e in slots.reshape(-1)]


def _swap_plan(c, p2l, nr, max_swaps):
    """Swap a hot expert of the busiest rank with a colder one of the least loaded (the pair that lowers the busiest load most) until busiest <= 1.02 x mean, no swap helps or max_swaps."""
    ne = len(p2l)
    per = ne // nr
    owner = [0] * ne
    for slot, e in enumerate(p2l):
        owner[e] = slot // per
    new = list(p2l)
    pos = {e: slot for slot, e in enumerate(new)}
    for _ in range(max_swaps):
        load = [0.0] * nr
        for e in range(ne):
            load[owner[e]] += c[e]
        mean = sum(load) / nr
        hi = max(range(nr), key=lambda k: load[k])
        if mean <= 0 or load[hi] <= 1.02 * mean:
            break
        lo = min(range(nr), key=lambda k: load[k])
        best, pair = load[hi], None
        for a in new[per * hi:per * (hi + 1)]:
            for b in new[per * lo:per * (lo + 1)]:
                d = c[a] - c[b]
                if d > 0 and max(load[hi] - d, load[lo] + d) < best:
                    best, pair = max(load[hi] - d, load[lo] + d), (a, b)
        if pair is None:
            break
        a, b = pair
        sa, sb = pos[a], pos[b]
        new[sa], new[sb] = b, a
        pos[a], pos[b] = sb, sa
        owner[a], owner[b] = lo, hi
    return new


def _sorted_local(p2l, nr):
    per = len(p2l) // nr
    return [e for r in range(nr) for e in sorted(p2l[per * r:per * (r + 1)])]


def _busiest(c, p2l, nr):
    per = len(p2l) // nr
    loads = [sum(c[e] for e in p2l[per * r:per * (r + 1)]) for r in range(nr)]
    mean = sum(loads) / nr
    return max(loads) / mean if mean > 0 else 1.0


def _rounds(old, new, nr, per):
    """Experts that change rank as cycles [(rank, expert it sends to the next hop), ...] over distinct ranks, packed in order into rounds of at most _SLOTS cycles per rank."""
    pos = {e: s for s, e in enumerate(old)}
    out = [[] for _ in range(nr)]
    for s, e in enumerate(new):
        if pos[e] // per != s // per:
            out[pos[e] // per].append((s // per, e))
    cycles = []
    for a in range(nr):
        while out[a]:
            path, sent = [a], []
            while True:
                d, e = out[path[-1]].pop(0)
                sent.append(e)
                if d not in path:
                    path.append(d)
                    continue
                i = path.index(d)
                cycles.append(list(zip(path[i:], sent[i:])))
                del path[i + 1:], sent[i:]
                if len(path) == 1:
                    break
    rounds, use = [], []
    for c in cycles:
        for rd, u in zip(rounds, use):
            if all(u[q] < SLOTS for q, _ in c):
                break
        else:
            rd, u = [], [0] * nr
            rounds.append(rd)
            use.append(u)
        rd.append(c)
        for q, _ in c:
            u[q] += 1
    return rounds


def _a2a(sends, recvs) -> None:
    ebs, nr, buf = _AD["eb"][3], _AD["nr"], _AD["buf"]
    so = [sends.get(p, 0) * ebs for p in range(nr)]
    ro = [recvs.get(p, 0) * ebs for p in range(nr)]
    dist.all_to_all_single(buf[1, :sum(ro)], buf[0, :sum(so)], ro, so, group=_AD["grp"])


def _xfer(L, j, side, k, load) -> None:
    """Slot j's banks and scales to (load: from) slot k of buffer side (0 send, 1 receive)."""
    b0, b1, so, ebs = _AD["eb"]
    m8 = L["m8"]
    v = _AD["buf"][side, k * ebs:(k + 1) * ebs]
    for a, b in ((m8["w13p"][j].reshape(-1).view(torch.uint8), v[:b0]),
                 (m8["w2p"][j].reshape(-1).view(torch.uint8), v[b0:b0 + b1]),
                 (m8["gs13"][j:j + 1], v[so:so + 4].view(torch.float32)),
                 (m8["gs2"][j:j + 1], v[so + 4:so + 8].view(torch.float32))):
        if load:
            a.copy_(b)
        else:
            b.copy_(a)


def _copy_slot(L, s, j) -> None:
    m8 = L["m8"]
    for t in ("w13p", "w2p"):
        m8[t][j].copy_(m8[t][s])
    for t in ("gs13", "gs2"):
        m8[t][j:j + 1].copy_(m8[t][s:s + 1])


def _move_layer(L, old, new) -> int:
    """Move the experts of one layer from placement `old` to `new` in place, on the current stream; returns the rounds."""
    nr, r, per = _AD["nr"], _AD["rank"], L["per"]
    pos = {e: s for s, e in enumerate(old)}
    cur = old[r * per:(r + 1) * per]
    rounds = _rounds(old, new, nr, per)
    for rd in rounds:
        outs, ins = [], []
        for c in rd:
            for h, (q, e) in enumerate(c):
                if q == r:
                    j = pos[e] % per
                    outs.append((c[(h + 1) % len(c)][0], e, j))
                    ins.append((c[h - 1][0], c[h - 1][1], j))
                    cur[j] = c[h - 1][1]
        outs.sort()
        ins.sort()
        for k, (_, _, j) in enumerate(outs):
            _xfer(L, j, 0, k, False)
        _a2a(_count(outs), _count(ins))
        for k, (_, _, j) in enumerate(ins):
            _xfer(L, j, 1, k, True)
    at = {e: s for s, e in enumerate(cur)}
    local = {j: at[e] for j, e in enumerate(new[r * per:(r + 1) * per]) if at[e] != j}
    reader = {s: d for d, s in local.items()}
    pending = set(local)
    while pending:
        ready = [j for j in pending if reader.get(j) not in pending]
        if not ready:
            j = min(pending)
            _xfer(L, j, 0, 0, False)
            local[reader.pop(j)] = None
            ready = [j]
        for j in sorted(ready):
            if local[j] is None:
                _xfer(L, j, 0, 0, True)
            else:
                _copy_slot(L, local[j], j)
            pending.discard(j)
    m8, pf = L["m8"], L["pf"]
    if pf is not None:
        torch.mul(m8["gs13"], 128.0, out=pf["gs13x"])
        torch.mul(m8["gs2"], 128.0, out=pf["gs2x"])
    l2p = [0] * len(new)
    for s, e in enumerate(new):
        l2p[e] = s
    h = torch.tensor(l2p, dtype=torch.int32)
    L["pl"]["l2p"].copy_(h.pin_memory() if _AD["cuda"] else h, non_blocking=True)
    L["pl"]["p2l"] = list(new)


def _count(items):
    d = {}
    for p, _, _ in items:
        d[p] = d.get(p, 0) + 1
    return d
