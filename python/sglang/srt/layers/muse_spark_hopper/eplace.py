"""Expert placement under EP (Config.eplace): prefill calls count their routes per expert; after TOKENS prefill tokens
every rank plans one LPT packing of the summed counts (as srt/eplb's balanced_packing) and renames each layer that
gains: new expert id n is old expert pi[n]. The router is permuted in place and the experts move by NCCL P2P (as
srt/eplb's expert_location_updater moves them): slot j of rank r holds expert pi[r L + j].
"""

from __future__ import annotations

import logging
import time
from typing import Any, List

import torch

from . import hooks, jit

logger = logging.getLogger(__name__)

TOKENS = 1 << 17  # prefill tokens before the placement
GAIN = 0.95  # a layer moves if its busiest rank's routes drop to GAIN times or less
MIN_ROWS = 256  # calls of more rows count (prefill: a verify step has at most 256)


class _State:
    def __init__(self) -> None:
        self.layers: List[tuple] = []  # (index, decoder layer) on the bank
        self.group = self.counts = self.scratch = None  # routes [layers, experts]; an expert's bytes
        self.real, self.weights, self.seen = None, {}, {}  # the forward's real tokens, row weights, rows by layer
        self.tokens, self.done, self.marked = -1, False, False  # (marked: the banks hold their counts)


STATE = _State()


def setup() -> None:
    """hooks.model_loaded, every rank, before the KV pool is sized and before the banks exist (built next, in
    process_weights_after_loading): counts, scratch and NCCL set up for place()."""
    import torch.distributed as dist

    st = STATE
    if not hooks.get_config().eplace or st.layers or not hooks.kernels_ready():
        return
    features = hooks._setting("exec", "features")  # (returned routed experts would carry new ids)
    if getattr(features, "enable_return_routed_experts", True) or hooks._setting("parallel", "attn_dp_enabled"):
        return
    group = hooks._tp_group()
    layers = [(i, layer) for i, layer in enumerate(hooks.STATE.layers)
              if layer.is_moe_layer and hooks._nvfp4_experts(layer.mlp.experts)]
    names = (*hooks.EXPERT_TENSORS, "gate_up_proj_input_scale", "down_proj_input_scale")
    try:
        w = layers[0][1].mlp.gate.weight
        counts = torch.zeros((len(hooks.STATE.layers), w.shape[0]), dtype=torch.int64, device=w.device)
        # (an expert's checkpoint tensors, which its bank repacks: _blocks' row is at most their bytes, _ok checks it)
        row = max(sum(getattr(layer.mlp.experts, k)[0].nbytes for k in names) for _, layer in layers)
        torch.cuda.empty_cache()  # a block of its own, not carved from a cached one it would pin
        scratch = torch.empty(row, dtype=torch.uint8, device=w.device)
        ok = group.world_size > 1
    except Exception as e:  # noqa: BLE001 - off on every rank
        ok = False
        logger.warning("Muse Spark Hopper expert placement off: %s: %s", type(e).__name__, str(e)[:200])
    if not jit.agree(ok):
        return
    st.layers, st.group, st.counts, st.scratch = layers, group, counts, scratch
    n, me, dg, part = group.world_size, group.rank_in_group, group.device_group, row // (2 * group.world_size)
    dist.all_reduce(torch.zeros(counts.numel() + len(layers), dtype=torch.int64, device=w.device), group=dg)
    dist.all_reduce(torch.zeros(2, dtype=torch.int64, device=w.device), op=dist.ReduceOp.MAX, group=dg)
    _batch([dist.P2POp(op, scratch[k * part:(k + 1) * part], group.ranks[q], dg)
            for q in range(n) if q != me for op, k in ((dist.isend, me), (dist.irecv, n + q))])
    if hooks.STATE.rank0:
        logger.info("Muse Spark Hopper expert placement armed: %d layers, at %d prefill tokens", len(layers), TOKENS)


def layer_start(layer: Any, forward_batch: Any) -> None:
    """MuseSpark1xDecoderLayer.forward: at the first layer, the forward's real-token count (in graphs, a buffer). The
    first forward, eager and before any capture (the first graph warm-up), attaches the counts to the banks."""
    st = STATE
    if st.layers and layer is hooks.STATE.layers[0]:
        st.real, st.weights, st.seen = getattr(forward_batch, "num_token_non_padded", None), {}, {}
        if not st.marked:
            st.marked = True
            for i, lay in st.layers:
                if lay.mlp.experts.hopper_bank is not None:  # (else stock's experts here: _ok declines the layer)
                    lay.mlp.experts.hopper_bank["route_counts"] = st.counts[i]


def count(bank: dict, ids: torch.Tensor) -> None:
    """hooks.small_batch_moe: a prefill call's routes, this rank's 1 / n of the rows, padded ones weighing 0 (no host
    sync: captured). A layer's calls in a forward hold consecutive rows (sp_pipe's halves), counted or not."""
    st, row, t = STATE, bank.get("route_counts"), ids.shape[0]
    if row is None or st.real is None or st.done:
        return
    base = st.seen.get(id(bank), 0)
    st.seen[id(bank)] = base + t
    if t <= MIN_ROWS:
        return
    rows = -(-t // st.group.world_size)
    lo = min(t, st.group.rank_in_group * rows)
    key = (lo, min(t, lo + rows), base)
    if key not in st.weights:  # (once a forward)
        real = torch.arange(lo + base, key[1] + base, device=ids.device) < st.real
        st.weights[key] = real.long().repeat_interleave(ids.shape[1])
    row.index_add_(0, (ids[lo:key[1]] % row.numel()).reshape(-1), st.weights[key])


def forward_pass_end(forward_batch: Any) -> None:
    """MuseSparkTextForCausalLM.on_forward_pass_end, every TP rank: the prefill tokens, then the placement, once."""
    st = STATE
    if st.counts is None or st.done:
        return
    if st.tokens < 0:  # (the first pass: the routes so far are the graph captures')
        st.counts.zero_()
        st.tokens = 0
    elif forward_batch.forward_mode.is_extend_or_draft_extend_or_mixed():
        st.tokens += forward_batch.extend_num_tokens or 0
    if st.tokens >= TOKENS:
        st.done = True
        try:
            place()
        finally:
            st.scratch = None


def plan(counts: List[int], ranks: int) -> tuple:
    """A layer's routes per expert -> (pi, cycles, busiest rank over the mean before, after): LPT packs of L experts,
    each to the rank holding most of it, unrouted experts home while there is room; the moves as cycles of distinct
    ranks, each expert taking the next one's slot."""
    ne = len(counts)
    loc = ne // ranks
    load, packs, dest, owner = [0] * ranks, [[] for _ in range(ranks)], [-1] * ne, [-1] * ranks
    for e in sorted((e for e in range(ne) if counts[e]), key=lambda e: (-counts[e], e)):
        p = min((p for p in range(ranks) if len(packs[p]) < loc), key=lambda p: (load[p], p))
        packs[p].append(e)
        load[p] += counts[e]
    for _, p, r in sorted((-sum(e // loc == r for e in packs[p]), p, r) for p in range(ranks) for r in range(ranks)):
        if owner[p] < 0 and r not in owner:
            owner[p] = r
            for e in packs[p]:
                dest[e] = r
    room = [loc - len(packs[owner.index(r)]) for r in range(ranks)]
    for home in (True, False):
        for e in [e for e in range(ne) if dest[e] < 0]:
            r = e // loc if home else next(q for q in range(ranks) if room[q])
            if room[r]:
                dest[e], room[r] = r, room[r] - 1
    pi, cycles = list(range(ne)), []
    out = [[e for e in range(r * loc, (r + 1) * loc) if dest[e] != r] for r in range(ranks)]
    while any(out):
        r, path, at = next(r for r in range(ranks) if out[r]), [], {}
        while r not in at:  # (a rank sends as many as it receives: the walk closes)
            at[r] = len(path)
            path.append(out[r].pop(0))
            r = dest[path[-1]]
        for e in path[:at[r]]:
            out[e // loc].insert(0, e)
        cycle = path[at[r]:]
        cycles.append(cycle)
        for k, e in enumerate(cycle):
            pi[cycle[(k + 1) % len(cycle)]] = e
    mean = max(sum(counts), 1) / ranks
    return pi, cycles, max(sum(counts[r * loc:(r + 1) * loc]) for r in range(ranks)) / mean, max(load) / mean


def place() -> None:
    """Every rank: counts and checks summed, plans compared, then each placed layer's experts and router renamed."""
    import torch.distributed as dist

    st, group, start = STATE, STATE.group, time.monotonic()
    n, me, dg = group.world_size, group.rank_in_group, group.device_group
    ne, dev = st.counts.shape[1], st.counts.device
    oks = []
    for _, layer in st.layers:
        try:
            oks.append(_ok(layer, n, me))
        except Exception:  # noqa: BLE001 - declined here, so on every rank
            oks.append(False)
    v = torch.cat((st.counts.view(-1), torch.tensor(oks, dtype=torch.int64, device=dev)))
    dist.all_reduce(v, group=dg)
    v, placed, notes, h = v.tolist(), {}, [], 0
    try:
        for k, (i, layer) in enumerate(st.layers):
            c = v[i * ne:(i + 1) * ne]
            if v[st.counts.numel() + k] == n and sum(c):
                p = plan(c, n)
                if p[3] <= GAIN * p[2]:
                    placed[i] = p
                    widths = [b.shape[1] for b in _blocks(layer)]
                    for x in [i, *p[0], *(e for cycle in p[1] for e in (*cycle, -1)), *widths]:
                        h = (h * 1000003 + x) % (1 << 61)
                notes.append(f"{i} {p[2]:.2f}{'>' if i in placed else '='}{p[3]:.2f}")
    except Exception:  # noqa: BLE001 - a digest no other rank has: every rank skips
        h = -1
    d = torch.tensor([h, -h], device=dev)
    dist.all_reduce(d, op=dist.ReduceOp.MAX, group=dg)
    differ, moved = h < 0 or d.tolist() != [h, -h], time.monotonic()
    for i, layer in st.layers:
        if i in placed and not differ:
            _exchange(_blocks(layer), placed[i][1], group)
            _rename(layer, torch.tensor(placed[i][0], device=dev))
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    end = time.monotonic()
    if hooks.STATE.rank0:
        logger.info("Muse Spark Hopper expert placement at %d prefill tokens: %s in %.2f s, %.2f s of it moving "
                    "(busiest EP rank / mean, placed >, kept =: %s)", st.tokens, "plans differ, none placed"
                    if differ else f"{len(placed)} of {len(st.layers)} layers placed", end - start, end - moved,
                    " ".join(notes))


def _blocks(layer: Any) -> List[torch.Tensor]:
    """The per-expert tensors as [L, bytes]: the bank's blocks and scales, the module's input scales (unread here)."""
    ex = layer.mlp.experts
    bank = ex.hopper_bank
    ts = (bank["w13"], bank["w2"], bank["gs1"], bank["gs2"], ex.gate_up_proj_input_scale, ex.down_proj_input_scale)
    return [t.data.view(bank["n_exp"], -1).view(torch.uint8) for t in ts]


def _router(layer: Any) -> List[tuple]:
    """(tensor, experts' dim) of stock's router weight, bias and split BF16 pair, and the verify layer's pairs."""
    g, verify = layer.mlp.gate, hooks.STATE.verify
    plan = getattr(layer, verify.PLAN_ATTR, None) if verify is not None else None
    ts = ((g.weight.data, 0), (g.e_score_correction_bias, 0), (g._split2_hi, 1), (g._split2_lo, 1),
          (plan and plan.router_pairs.view(g.weight.shape[0], -1), 0))
    return [(t, d) for t, d in ts if t is not None]


def _ok(layer: Any, n: int, me: int) -> bool:
    """Whether this rank can rename the layer: then neither the exchange nor the renames can fail."""
    mlp, sc = layer.mlp, STATE.scratch
    loc, op = mlp.experts.hopper_bank["n_exp"], getattr(mlp, "_fused_routing_op", None)
    emap = torch.full((n * loc,), -1, dtype=torch.int32)  # (stock's contiguous map)
    emap[me * loc:(me + 1) * loc] = torch.arange(loc, dtype=torch.int32)
    blocks = _blocks(layer)
    return (torch.equal(mlp.experts._expert_map.cpu(), emap)
            and (op is None or op.expert_bias is mlp.gate.e_score_correction_bias)
            and all(b.shape[0] == loc for b in blocks) and sum(b.shape[1] for b in blocks) <= sc.numel()
            and all(t.shape[d] == n * loc and t.is_contiguous() and t.nbytes <= sc.numel() for t, d in _router(layer)))


def _batch(ops: list) -> None:
    import torch.distributed as dist

    for req in dist.batch_isend_irecv(ops) if ops else ():
        req.wait()


def _exchange(blocks: List[torch.Tensor], cycles: list, group: Any) -> None:
    """A cycle in one batch: its ranks send their expert on and receive the previous one's into the slot sent, through
    the scratch; every rank walks one list, so a pair's transfers match."""
    import torch.distributed as dist

    me, loc, dg, cut = group.rank_in_group, blocks[0].shape[0], group.device_group, [0]
    for b in blocks:
        cut.append(cut[-1] + b.shape[1])
    parts = [STATE.scratch[lo:hi] for lo, hi in zip(cut, cut[1:])]
    for cycle in cycles:
        k = next((k for k, e in enumerate(cycle) if e // loc == me), None)
        if k is not None:
            e, to, src = cycle[k], group.ranks[cycle[(k + 1) % len(cycle)] // loc], group.ranks[cycle[k - 1] // loc]
            _batch([dist.P2POp(dist.isend, b[e % loc], to, dg) for b in blocks]
                   + [dist.P2POp(dist.irecv, part, src, dg) for part in parts])
            for b, part in zip(blocks, parts):
                b[e % loc].copy_(part)


def _rename(layer: Any, pi: torch.Tensor) -> None:
    """The router side in place, through the scratch: new id n's slice becomes expert pi[n]'s."""
    for t, d in _router(layer):
        tmp = STATE.scratch[:t.nbytes].view(t.dtype).view(t.shape)
        torch.index_select(t, d, pi, out=tmp)
        t.copy_(tmp)
