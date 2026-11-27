"""OKC ep_replica: lossless EP load balancing for Muse SP prefill (Hopper Marlin).

With EP8 each rank owns 1/8 of every layer's experts, and the MoE step of a
prefill chunk waits for the rank whose experts drew the most tokens (n1 trace:
~257 ms of a 1262 ms 16K chunk is that wait). okc_sp_prefill already
all-gathers the expert input and top-k, so every rank holds every token. This
component gives each rank ONE spare expert slot per covered MoE layer. A
host-side planner (identical on all ranks, from all-gathered routing counts)
replicates the hottest experts of overloaded ranks into the spare slots of
underloaded ranks. Inside the CUDA graph, the odd-token slots routed to a
replicated expert (up to a static capacity) are dropped on the owner (top-k id
-1, the stock drop sentinel) and computed on the holder by the stock Marlin
kernels on the spare weights, followed by the stock post-expert norm and
weighted sum. Each token-slot is still computed exactly once, with the same
weights and kernels, and the reduce-scatter still sums the partials, so the
result matches stock up to reduction order.

Plans are device tables updated in place, so the captured graphs stay valid.
Replication runs eagerly between forwards (NCCL broadcast of the expert's
packed weights), every PERIOD qualifying prefill forwards. Each later plan is
scored on the routing seen since the previous plan was installed; if the
realised max-rank-load reduction stays below MIN_BENEFIT, replication is
switched off for good (tables cleared).

Enabled only by a startup self-test (numerics vs the plain SP bridge on real
weights, a skewed-routing speed gate and a balanced-routing overhead gate),
MIN-agreed across ranks. Requires okc_sp_prefill enabled. Opt-out:
``OKC_EP_REPLICA=0``.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

# Spare-slot memory cap per rank (bytes). Arbitrary: keeps the component well
# under the +2 GB rule together with the other components.
SPARE_BUDGET_BYTES = int(1.25 * (1 << 30))
CAPACITY_FACTOR = 3  # spare capacity = factor x mean slots per expert
MIN_CAPACITY = 256
WARMUP_FORWARDS = 2
PERIOD = 16
MIN_BENEFIT = 0.02
JUDGE_PLANS = 3
SKEW_SPEED_GATE = 1.10
BALANCED_OVERHEAD_GATE = 1.03
REL_RMS_TOL = 1e-2
_WEIGHT_NAMES = (
    "w13_weight",
    "w13_weight_scale",
    "w13_weight_scale_2",
    "w2_weight",
    "w2_weight_scale",
    "w2_weight_scale_2",
)


# ------------------------------------------------------------ pure host logic


def owner_of(expert: int, experts_per_rank: int) -> int:
    return expert // experts_per_rank


def rank_loads(counts: Sequence[int], world: int, experts_per_rank: int) -> List[int]:
    loads = [0] * world
    for e, c in enumerate(counts):
        loads[owner_of(e, experts_per_rank)] += int(c)
    return loads


def plan_layer(counts: Sequence[int], world: int, experts_per_rank: int) -> Dict[int, int]:
    """Greedy {expert: holder}: move half of the busiest rank's hottest expert to the idlest free rank."""
    loads = rank_loads(counts, world, experts_per_rank)
    free = set(range(world))
    used = set()
    plan: Dict[int, int] = {}
    for _ in range(world):
        src = max(range(world), key=lambda r: (loads[r], -r))
        cands = [
            e
            for e in range(src * experts_per_rank, (src + 1) * experts_per_rank)
            if e not in used
        ]
        if not cands:
            break
        e = max(cands, key=lambda x: (int(counts[x]), -x))
        move = int(counts[e]) // 2
        dsts = [r for r in free if r != src]
        if move <= 0 or not dsts:
            break
        dst = min(dsts, key=lambda r: (loads[r], r))
        if loads[dst] + move >= loads[src]:
            break
        plan[e] = dst
        used.add(e)
        free.discard(dst)
        loads[src] -= move
        loads[dst] += move
    # Moves that only split a tie at the maximum would copy weights for nothing.
    if plan and max(loads) >= max(rank_loads(counts, world, experts_per_rank)):
        return {}
    return plan


def planned_max(counts: Sequence[int], plan: Dict[int, int], world: int, experts_per_rank: int) -> int:
    loads = rank_loads(counts, world, experts_per_rank)
    for e, h in plan.items():
        move = int(counts[e]) // 2
        loads[owner_of(e, experts_per_rank)] -= move
        loads[h] += move
    return max(loads)


def capacity(num_slots: int, num_experts: int) -> int:
    cap = -(-num_slots * CAPACITY_FACTOR // num_experts)
    return max(min(cap, num_slots), min(MIN_CAPACITY, num_slots))


# ------------------------------------------------------------ device-side remap (graph-capturable)


def remap(full_ids: torch.Tensor, rep_of_expert: torch.Tensor, rank: int, world: int, cap: int):
    """Split the odd-token slots of replicated experts off to their holders.

    Returns (main_ids, slots, valid): ``main_ids`` is ``full_ids`` with this
    step's moved slots set to -1 (on every rank); ``slots`` [cap] are the flat
    slot indices this rank computes on its spare expert, ``valid`` marks the
    used entries. Static shapes only; identical decisions on every rank.
    """
    m, k = full_ids.shape
    n = m * k
    flat = full_ids.reshape(-1).long()
    holder = rep_of_expert.index_select(0, flat.clamp_min(0)).long()
    token = torch.arange(n, device=full_ids.device) // k
    moved = (holder >= 0) & (flat >= 0) & (token % 2 == 1)
    ranks = torch.arange(world, device=full_ids.device)
    onehot = moved.unsqueeze(1) & (holder.unsqueeze(1) == ranks.unsqueeze(0))
    order = onehot.to(torch.int32).cumsum(0)
    pos = order.gather(1, holder.clamp_min(0).unsqueeze(1)).squeeze(1).long() - 1
    kept = moved & (pos < cap)
    main_ids = torch.where(kept.view(m, k), torch.full_like(full_ids, -1), full_ids)
    mine = kept & (holder == rank)
    dest = torch.where(mine, pos, torch.full_like(pos, cap))
    buf = torch.full((cap + 1,), -1, dtype=torch.long, device=full_ids.device)
    buf.scatter_(0, dest, torch.arange(n, device=full_ids.device))
    slots = buf[:cap]
    return main_ids, slots, slots >= 0


def replica_bridge(
    full_x: torch.Tensor,
    full_scores: torch.Tensor,
    full_ids: torch.Tensor,
    run_main: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    run_spare: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    rep_of_expert: torch.Tensor,
    rank: int,
    world: int,
    counters: Sequence[torch.Tensor] = (),
) -> torch.Tensor:
    """Partial MoE output for all gathered tokens (before the reduce-scatter)."""
    m, k = full_ids.shape
    cap = capacity(m * k, rep_of_expert.shape[0])
    flat = full_ids.reshape(-1).long().clamp_min(0)
    if counters:
        ones = torch.ones_like(flat)
        for counter in counters:
            counter.index_add_(0, flat, ones)
    main_ids, slots, valid = remap(full_ids, rep_of_expert, rank, world, cap)
    partial = run_main(full_x, full_scores, main_ids)
    safe = slots.clamp_min(0)
    tokens = safe // k
    x_c = full_x.index_select(0, tokens)
    s_c = full_scores.reshape(-1).index_select(0, safe).view(cap, 1)
    ids_c = torch.where(valid, 0, -1).to(torch.int32).view(cap, 1)
    y = run_spare(x_c, s_c, ids_c)
    y = torch.where(valid.unsqueeze(1), y, torch.zeros_like(y))
    # A token has at most one slot on this rank's single spare expert, so rows are unique except padding (zeros).
    return partial.index_add(0, tokens, y.to(partial.dtype))


# ------------------------------------------------------------ per-layer state


class _Proxy:
    """Attribute view consumed by MuseSpark1xFp4Experts._marlin_expert_outputs (one local expert)."""

    def __init__(self, experts, spares: Dict[str, torch.Tensor]):
        self.intermediate_size_per_partition = experts.intermediate_size_per_partition
        self.num_local_experts = 1
        self.global_num_experts = 1
        self._expert_map = None
        for name, tensor in spares.items():
            setattr(self, name, tensor)


class LayerReplica:
    def __init__(self, moe, layer_idx: int):
        experts = moe.experts
        self.moe = moe
        self.layer_idx = layer_idx
        self.num_experts = int(experts.global_num_experts)
        self.experts_per_rank = int(experts.num_local_experts)
        self.offset = int(experts.local_expert_offset)
        dev = experts.w13_weight.device
        self.spares = {n: torch.empty_like(getattr(experts, n)[0:1]) for n in _WEIGHT_NAMES}
        self.proxy = _Proxy(experts, self.spares)
        self.rep_of_expert = torch.full((self.num_experts,), -1, dtype=torch.int32, device=dev)
        self.ema = torch.zeros(self.num_experts, dtype=torch.long, device=dev)
        self.window = torch.zeros(self.num_experts, dtype=torch.long, device=dev)
        self.plan: Dict[int, int] = {}

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.spares.values())

    def run_spare(self, x_c, s_c, ids_c):
        from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
            fused_post_expert_norm_weighted_sum,
        )

        experts = self.moe.experts
        outputs, local = type(experts)._marlin_expert_outputs(self.proxy, x_c, s_c, ids_c, _stock_only=True)
        return fused_post_expert_norm_weighted_sum(
            outputs,
            s_c,
            norm_weight=experts._post_expert_norm_weight,
            eps=experts._post_expert_norm_eps,
            weight_first=experts._post_expert_norm_weight_first,
            slot_expert_ids=local,
        )


def spare_bytes(experts) -> int:
    return sum(getattr(experts, n)[0:1].numel() * getattr(experts, n).element_size() for n in _WEIGHT_NAMES)


def forward(rep: LayerReplica, full_x, full_scores, full_ids, run_main, group) -> torch.Tensor:
    """Called from okc_sp_prefill.forward_moe between the gathers and the reduce-scatter."""
    ctrl = CONTROLLER
    counters = (rep.ema, rep.window) if ctrl.counting else ()
    return replica_bridge(
        full_x,
        full_scores,
        full_ids,
        run_main,
        rep.run_spare,
        rep.rep_of_expert,
        group.rank_in_group,
        group.world_size,
        counters,
    )


# ------------------------------------------------------------ controller (host, lockstep)


class Controller:
    def __init__(self):
        self.enabled = False
        self.counting = False
        self.layers: List[LayerReplica] = []
        self.min_tokens = 1 << 30
        self.forwards = 0
        self.plans_judged = 0
        self.benefit_sum = 0.0
        self.logged = 0

    def reset(self) -> None:
        self.__init__()


CONTROLLER = Controller()


def _pack(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    return torch.cat([t.contiguous().view(-1).view(torch.uint8) for t in tensors])


def _unpack(buf: torch.Tensor, outs: Sequence[torch.Tensor]) -> None:
    start = 0
    for out in outs:
        n = out.numel() * out.element_size()
        out.view(-1).view(torch.uint8).copy_(buf[start : start + n])
        start += n


def install_plan(rep: LayerReplica, plan: Dict[int, int], group) -> int:
    """Copy each newly assigned expert into its holder's spare slot and rewrite the device table. Returns copies."""
    import torch.distributed as dist

    experts = rep.moe.experts
    rank = group.rank_in_group
    copies = 0
    old_by_holder = {h: e for e, h in rep.plan.items()}
    for e, h in sorted(plan.items()):
        if old_by_holder.get(h) == e:
            continue
        src = owner_of(e, rep.experts_per_rank)
        local = e - src * rep.experts_per_rank
        if rank == src:
            buf = _pack([getattr(experts, n)[local : local + 1] for n in _WEIGHT_NAMES])
        else:
            buf = torch.empty(rep.nbytes(), dtype=torch.uint8, device=rep.rep_of_expert.device)
        dist.broadcast(buf, src=dist.get_global_rank(group.device_group, src), group=group.device_group)
        if rank == h:
            _unpack(buf, [rep.spares[n] for n in _WEIGHT_NAMES])
        copies += 1
    table = torch.full_like(rep.rep_of_expert, -1)
    for e, h in plan.items():
        table[e] = h
    rep.rep_of_expert.copy_(table)
    rep.plan = dict(plan)
    return copies


def clear_plans(group) -> None:
    for rep in CONTROLLER.layers:
        install_plan(rep, {}, group)


def on_forward(forward_batch, num_tokens: int) -> None:
    """Host hook at the start of every Muse CausalLM forward (all ranks, same order)."""
    ctrl = CONTROLLER
    if not ctrl.enabled or not ctrl.counting:
        return
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    if forward_batch.forward_mode != ForwardMode.EXTEND or num_tokens < ctrl.min_tokens:
        return
    ctrl.forwards += 1
    due = ctrl.forwards == WARMUP_FORWARDS or (
        ctrl.forwards > WARMUP_FORWARDS and (ctrl.forwards - WARMUP_FORWARDS) % PERIOD == 0
    )
    if not due:
        return
    try:
        _rebalance()
    except Exception as exc:  # noqa: BLE001
        # A host error here is deterministic on every rank; device tables were cleared before re-planning.
        ctrl.enabled = False
        ctrl.counting = False
        logger.warning("OKC-COMPONENT ep_replica status=fallback reason=rebalance_error selftest=pass err=%s", repr(exc)[:200])


def _rebalance() -> None:
    from sglang.srt.runtime_context import get_parallel

    ctrl = CONTROLLER
    group = get_parallel().tp_group
    world = group.world_size
    stats = torch.stack([torch.stack([r.ema, r.window]) for r in ctrl.layers]).cpu()
    gain_old = gain_new = 0.0
    plans = []
    for li, rep in enumerate(ctrl.layers):
        ema, window = stats[li, 0].tolist(), stats[li, 1].tolist()
        if rep.plan and sum(window) > 0:
            base = max(rank_loads(window, world, rep.experts_per_rank))
            gain_old += (base - planned_max(window, rep.plan, world, rep.experts_per_rank)) / max(base, 1)
        plans.append(plan_layer(ema, world, rep.experts_per_rank))
        if sum(ema) > 0:
            base = max(rank_loads(ema, world, rep.experts_per_rank))
            gain_new += (base - planned_max(ema, plans[-1], world, rep.experts_per_rank)) / max(base, 1)
    n = max(len(ctrl.layers), 1)
    if any(rep.plan for rep in ctrl.layers):
        ctrl.plans_judged += 1
        ctrl.benefit_sum += gain_old / n
    copies = 0
    if ctrl.plans_judged >= JUDGE_PLANS and ctrl.benefit_sum / ctrl.plans_judged < MIN_BENEFIT:
        clear_plans(group)
        ctrl.counting = False
        _log(
            "OKC-COMPONENT ep_replica status=fallback reason=no_benefit selftest=pass err=none realised_gain=%.4f",
            ctrl.benefit_sum / ctrl.plans_judged,
        )
        return
    for rep, plan in zip(ctrl.layers, plans):
        copies += install_plan(rep, plan, group)
        rep.ema.div_(2, rounding_mode="floor")
        rep.window.zero_()
    if ctrl.logged < 8:
        ctrl.logged += 1
        _log(
            "OKC-DETAIL ep_replica rebalance forwards=%d copies=%d planned_gain=%.4f realised_gain_prev=%.4f",
            ctrl.forwards,
            copies,
            gain_new / n,
            gain_old / n,
        )


# ------------------------------------------------------------ self-test


def _agree(flag: bool) -> bool:
    from sglang.srt.runtime_context import get_parallel

    t = torch.tensor([1 if flag else 0], dtype=torch.int32)
    group = get_parallel().tp_group.cpu_group
    if torch.distributed.get_world_size(group) > 1:
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MIN, group=group)
    return bool(t.item())


def _log(msg: str, *args) -> None:
    from sglang.srt.runtime_context import get_parallel

    if get_parallel().tp_rank == 0:
        logger.info(msg, *args)


def _emit(status, reason, selftest, err, extra=""):
    _log("OKC-COMPONENT ep_replica status=%s reason=%s selftest=%s err=%s %s", status, reason, selftest, err, extra)


def _eligible_layers(inner) -> List:
    from sglang.srt.runtime_context import get_parallel

    if os.environ.get("OKC_EP_REPLICA", "1") == "0":
        raise RuntimeError("env_off")
    if inner is None or inner.okc_sp is None or not inner.okc_sp.enabled:
        raise RuntimeError("sp_prefill_not_enabled")
    world = get_parallel().tp_size
    out = []
    for layer in inner.layers:
        moe = layer.mlp
        experts = moe.experts
        if not moe.nvfp4_checkpoint or not getattr(experts, "use_marlin", False):
            continue
        if experts._post_expert_norm_weight is None or experts._expert_map is None:
            raise RuntimeError("unsupported_marlin_state")
        e, epr, off = int(experts.global_num_experts), int(experts.num_local_experts), int(experts.local_expert_offset)
        if e != epr * world or off != get_parallel().tp_rank * epr:
            raise RuntimeError("non_contiguous_ep_layout")
        for n in _WEIGHT_NAMES:
            t = getattr(experts, n)
            if t.shape[0] != epr or not t.is_contiguous():
                raise RuntimeError("unexpected_weight_layout_" + n)
        out.append(layer)
    if not out:
        raise RuntimeError("no_marlin_layers")
    return out


def _synthetic_routing(m: int, k: int, num_experts: int, epr: int, hot_rank: int, skew: float, seed: int):
    """Top-k with ``skew`` of the slots on hot_rank's experts (two of them very hot); distinct ids per row."""
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)
    noise = torch.rand(m, num_experts, device="cuda", generator=gen)
    bias = torch.zeros(num_experts, device="cuda")
    lo = hot_rank * epr
    bias[lo : lo + epr] = skew
    bias[lo : lo + 2] = 3 * skew
    ids = torch.topk(noise + bias, k, dim=-1).indices.to(torch.int32)
    scores = torch.rand(m, k, device="cuda", generator=gen).float()
    return scores, ids


def _bridge_out(moe, x_sh, s_sh, i_sh, use_rep: bool):
    from sglang.srt.layers.muse_spark import okc_sp_prefill

    saved = moe.okc_rep
    if not use_rep:
        moe.okc_rep = None
    try:
        return okc_sp_prefill.forward_moe(moe, x_sh, s_sh, i_sh)
    finally:
        moe.okc_rep = saved


def _timed(fn, iters: int = 3) -> float:
    fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best * 1e3


def _shard_inputs(moe, m: int, skew: float, seed: int):
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().tp_group
    world, rank = group.world_size, group.rank_in_group
    experts = moe.experts
    scores, ids = _synthetic_routing(m, moe.top_k, int(experts.global_num_experts), int(experts.num_local_experts), 0, skew, seed)
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed + 1)
    x = torch.randn(m, moe.expert_hidden_size, device="cuda", generator=gen).to(torch.bfloat16)
    rows = m // world
    sl = slice(rank * rows, (rank + 1) * rows)
    return x[sl].contiguous(), scores[sl].contiguous(), ids[sl].contiguous(), ids


@torch.no_grad()
def _check_layer(layer, m: int) -> Tuple[float, float, float, float, float]:
    """(rel_rms vs plain bridge, t_plain_skew, t_rep_skew, t_plain_bal, t_rep_bal) on one layer."""
    from sglang.srt.layers.muse_spark import okc_sp_prefill
    from sglang.srt.runtime_context import get_forward, get_parallel

    moe, rep = layer.mlp, layer.mlp.okc_rep
    group = get_parallel().tp_group
    world = group.world_size
    x, s, i, full_ids = _shard_inputs(moe, m, skew=0.6, seed=11)
    counts = torch.bincount(full_ids.reshape(-1).long(), minlength=rep.num_experts).tolist()
    plan = plan_layer(counts, world, rep.experts_per_rank)
    fwd = get_forward()
    okc_sp_prefill.ACTIVE.on = True
    fwd.set("sp_active", True)
    try:
        install_plan(rep, {}, group)
        ref = _bridge_out(moe, x, s, i, use_rep=False)
        install_plan(rep, plan, group)
        new = _bridge_out(moe, x, s, i, use_rep=True)
        rel = okc_sp_prefill.compare(new, ref)[0] if plan else float("inf")
        t_plain_skew = _timed(lambda: _bridge_out(moe, x, s, i, use_rep=False))
        t_rep_skew = _timed(lambda: _bridge_out(moe, x, s, i, use_rep=True))
        install_plan(rep, {}, group)
        xb, sb, ib, _ = _shard_inputs(moe, m, skew=0.0, seed=12)
        t_plain_bal = _timed(lambda: _bridge_out(moe, xb, sb, ib, use_rep=False))
        t_rep_bal = _timed(lambda: _bridge_out(moe, xb, sb, ib, use_rep=True))
    finally:
        fwd.set("sp_active", False)
        okc_sp_prefill.ACTIVE.on = False
    return rel, t_plain_skew, t_rep_skew, t_plain_bal, t_rep_bal


def run_selftest(runner) -> None:
    """After okc_sp_prefill.run_selftest, before prefill graph capture; every rank, lockstep."""
    if getattr(runner.model_runner, "is_draft_worker", False):
        return
    try:
        _run_selftest(runner)
    except Exception as exc:  # noqa: BLE001
        # Only reached on a bug in this function itself; keep stock behaviour.
        _drop_all()
        logger.warning("OKC-COMPONENT ep_replica status=disabled reason=selftest_exception selftest=fail err=%s", repr(exc)[:200])
    finally:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _drop_all() -> None:
    for rep in CONTROLLER.layers:
        rep.moe.okc_rep = None
    CONTROLLER.reset()


def _run_selftest(runner) -> None:
    from sglang.srt.layers.muse_spark import okc_sp_prefill
    from sglang.srt.runtime_context import get_parallel

    CONTROLLER.reset()
    inner, err, layers = None, "none", []
    try:
        inner = okc_sp_prefill.find_inner(runner.model_runner.model)
        layers = _eligible_layers(inner)
        per = spare_bytes(layers[0].mlp.experts)
        layers = layers[: max(0, SPARE_BUDGET_BYTES // max(per, 1))]
        if not layers:
            raise RuntimeError("budget_too_small")
    except Exception as exc:  # noqa: BLE001
        layers, err = [], repr(exc)[:160]
    if not _agree(bool(layers)):
        _emit("disabled", "not_eligible", "skip", err)
        return
    ok = True
    try:
        for layer in layers:
            rep = LayerReplica(layer.mlp, layer.layer_idx)
            layer.mlp.okc_rep = rep
            CONTROLLER.layers.append(rep)
    except Exception as exc:  # noqa: BLE001
        ok, err = False, "alloc:" + repr(exc)[:160]
    if not _agree(ok):
        _drop_all()
        _emit("disabled", "alloc_failed", "fail", err)
        return
    res = (float("inf"), 1.0, 1.0, 1.0, 1.0)
    try:
        res = _check_layer(layers[0], 16384)
        _log("OKC-DETAIL ep_replica layer=%d rel_rms=%.5f skew_ms plain=%.2f rep=%.2f balanced_ms plain=%.2f rep=%.2f", layers[0].layer_idx, *res)
    except Exception as exc:  # noqa: BLE001
        err = repr(exc)[:160]
    rel, t_ps, t_rs, t_pb, t_rb = res
    numerics = _agree(rel <= REL_RMS_TOL)
    faster = _agree(t_rs * SKEW_SPEED_GATE < t_ps)
    cheap = _agree(t_rb < t_pb * BALANCED_OVERHEAD_GATE)
    try:
        clear_plans(get_parallel().tp_group)
        for rep in CONTROLLER.layers:
            rep.ema.zero_()
            rep.window.zero_()
    except Exception as exc:  # noqa: BLE001
        numerics, err = False, "clear:" + repr(exc)[:160]
    numerics = _agree(numerics)
    if not (numerics and faster and cheap):
        reason = "correctness_failed" if not numerics else ("not_faster" if not faster else "overhead_too_high")
        _drop_all()
        _emit("disabled", reason, "fail", err, "rel_rms=%.5f" % rel)
        return
    CONTROLLER.min_tokens = inner.okc_sp.min_tokens
    CONTROLLER.enabled = True
    CONTROLLER.counting = True
    mib = sum(r.nbytes() for r in CONTROLLER.layers) / (1 << 20)
    _emit(
        "enabled",
        "layers=%d" % len(CONTROLLER.layers),
        "pass",
        "none",
        "spare_mib=%.0f rel_rms=%.5f skew_speedup=%.3f balanced_overhead=%.3f" % (mib, rel, t_ps / t_rs, t_rb / t_pb),
    )
