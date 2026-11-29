"""--moe-expert-rebalance-tokens: count routes per expert in prefill (in-graph), then swap whole experts between
EP ranks to even out the busiest rank's load. No replicas or extra weight memory; each expert keeps its bytes and
kernels. ``_expert_map`` (router local ids, Marlin, wgmma) is rewritten in place, so graphs stay valid."""

from __future__ import annotations

import logging
import time
from typing import List, Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

COUNT_MIN_TOKENS = 512  # count only prefill-sized batches (shape rule: decode graphs get no launch)
MAX_SWAPS_PER_LAYER = 16
MIN_GAIN = 0.03  # move a layer only if its busiest-rank load drops by at least this fraction
MAX_INTERVAL_DOUBLINGS = 4
REQUIRED_TENSORS = (  # prepare_moe_nvfp4_layer_for_marlin's per-expert tensors
    "w13_weight", "w13_weight_scale", "w13_weight_scale_2", "w2_weight", "w2_weight_scale", "w2_weight_scale_2",
)


def rebalance_tokens() -> int:
    from sglang.srt.runtime_context import get_exec

    try:
        moe = get_exec().moe
    except Exception:  # no server arguments in scope: off
        return 0
    return int(getattr(moe, "moe_expert_rebalance_tokens", 0) or 0)


@triton.jit
def _count_routes_kernel(ids_ptr, counts_ptr, n, num_local, BINS: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ids = tl.load(ids_ptr + offs, mask=offs < n, other=-1)
    ids = tl.where((ids >= 0) & (ids < num_local), ids, BINS - 1)  # -1 / tail -> unused last bin
    hist = tl.histogram(ids, BINS)
    bins = tl.arange(0, BINS)
    tl.atomic_add(counts_ptr + bins, hist.to(tl.int64), mask=bins < num_local)


def count_local_routes(local_topk_ids: torch.Tensor, counts: torch.Tensor) -> None:
    """counts[e] += routes to local expert e (-1 = another rank's expert)."""
    n = local_topk_ids.numel()
    if n:
        bins = triton.next_power_of_2(counts.numel() + 1)
        _count_routes_kernel[(triton.cdiv(n, 4096),)](
            local_topk_ids.reshape(-1), counts, n, counts.numel(), BINS=bins, BLOCK=4096
        )


def plan_layer_swaps(counts, owner, num_ranks, max_swaps=MAX_SWAPS_PER_LAYER, min_gain=MIN_GAIN):
    """Swaps (a, b) evening out one layer's rank loads: busiest-rank expert <-> another rank's, minimising the
    larger new load, while it beats the busiest load. Deterministic integer math; [] below ``min_gain``."""
    counts = counts.to(torch.int64).cpu()
    owner = owner.to(torch.int64).cpu().clone()
    loads = torch.zeros(num_ranks, dtype=torch.int64).index_add_(0, owner, counts)
    start_max = int(loads.max())
    swaps: List[Tuple[int, int]] = []
    for _ in range(max_swaps):
        r = int(torch.argmax(loads))
        mine, others = torch.nonzero(owner == r).flatten(), torch.nonzero(owner != r).flatten()
        if mine.numel() == 0 or others.numel() == 0:
            break
        d = counts[mine][:, None] - counts[others][None, :]
        pair_max = torch.maximum(loads[r] - d, loads[owner[others]][None, :] + d)
        pair_max = torch.where(d > 0, pair_max, torch.full_like(pair_max, start_max * 4 + 1))
        best = int(torch.argmin(pair_max))
        if int(pair_max.view(-1)[best]) >= int(loads[r]):
            break
        i, j = divmod(best, others.numel())
        a, b = int(mine[i]), int(others[j])
        q, delta = int(owner[b]), int(d[i, j])
        owner[a], owner[b] = q, r
        loads[r] -= delta
        loads[q] += delta
        swaps.append((a, b))
    if not swaps or int(loads.max()) > start_max * (1.0 - min_gain):
        return []
    return swaps


def _swap_rounds(swaps: Sequence[Tuple[int, int]], owner: Sequence[int]) -> List[List[Tuple[int, int]]]:
    """Rounds in which each rank exchanges at most one expert, in order where swaps share a rank."""
    rounds, busy, last, owner = [], [], {}, list(owner)
    for a, b in swaps:
        ra, rb = owner[a], owner[b]
        k = max(last.get(ra, -1), last.get(rb, -1)) + 1
        while k < len(rounds) and (ra in busy[k] or rb in busy[k]):
            k += 1
        if k == len(rounds):
            rounds.append([])
            busy.append(set())
        rounds[k].append((a, b))
        busy[k].update((ra, rb))
        last[ra] = last[rb] = k
        owner[a], owner[b] = rb, ra
    return rounds


def expert_tensors(experts: torch.nn.Module, num_local: int) -> List[Tuple[str, torch.Tensor]]:
    """Per-expert tensors (params, buffers, tensor attributes with dim 0 == num_local), once per storage;
    names starting with '_' (id table, counters, norm weights) are skipped."""
    seen, out = set(), []
    items = list(experts._parameters.items()) + list(experts._buffers.items())
    items += [(k, v) for k, v in vars(experts).items() if isinstance(v, torch.Tensor)]
    for name, t in items:
        if t is None or name.startswith("_") or t.dim() == 0 or t.shape[0] != num_local:
            continue
        key = (t.untyped_storage().data_ptr(), t.storage_offset())
        if key in seen:
            continue
        if not t.is_contiguous():
            raise ValueError(f"expert rebalance: per-expert tensor {name} is not contiguous")
        seen.add(key)
        out.append((name, t.data if isinstance(t, torch.nn.Parameter) else t))
    return out


def _slot_bytes(t: torch.Tensor, slot: int) -> torch.Tensor:
    return t[slot].reshape(-1).view(torch.uint8)


def _copy_slot(tensors, slot: int, buf: torch.Tensor, to_buf: bool) -> None:
    off = 0
    for t in tensors:
        v = _slot_bytes(t, slot)
        dst, src = (buf[off : off + v.numel()], v) if to_buf else (v, buf[off : off + v.numel()])
        dst.copy_(src)
        off += v.numel()


class ExpertRebalancer:
    """Counts routes and re-places experts across the EP group. All EP ranks call ``on_forward_end`` after
    the same forwards with the same token counts (TP/EP ranks run identical batches)."""

    def __init__(self, layers: Sequence[Tuple[int, torch.nn.Module]], every_tokens: int, group) -> None:
        self.layers, self.every_tokens, self.group = list(layers), int(every_tokens), group
        self.tokens_seen, self.started, self.rebalances = 0, False, 0
        self.num_ranks, self.rank = group.world_size, group.rank_in_group
        self.num_experts = int(self.layers[0][1]._expert_map.numel())
        self.num_local = int(self.layers[0][1]._route_counts.numel())
        self.owner: Optional[torch.Tensor] = None  # [L, E] rank of each global expert
        self.slot: Optional[torch.Tensor] = None  # [L, E] its local slot

    @torch.no_grad()
    def _start(self) -> None:
        # Drop capture/warm-up counts; placement comes from every rank's table.
        local = []
        for _, experts in self.layers:
            experts._route_counts.zero_()
            m = experts._expert_map
            g = torch.full((self.num_local,), -1, dtype=torch.int64, device=m.device)
            held = torch.nonzero(m >= 0).flatten()
            g[m[held].long()] = held
            local.append(g)
        gathered = self._all_gather(torch.stack(local)).cpu()  # [P, L, num_local]
        if (gathered < 0).any():
            raise ValueError("expert rebalance: a rank holds fewer experts than its slots")
        L = len(self.layers)
        self.owner = torch.empty((L, self.num_experts), dtype=torch.int64)
        self.slot = torch.empty((L, self.num_experts), dtype=torch.int64)
        ranks = torch.arange(self.num_ranks)[:, None].expand(-1, self.num_local).reshape(-1)
        slots = torch.arange(self.num_local)[None, :].expand(self.num_ranks, -1).reshape(-1)
        for li in range(L):
            self.owner[li, gathered[:, li].reshape(-1)] = ranks
            self.slot[li, gathered[:, li].reshape(-1)] = slots
        self.started = True

    def on_forward_end(self, num_tokens: int) -> None:
        if not self.started:
            self._start()
            return
        if num_tokens < COUNT_MIN_TOKENS:
            return
        self.tokens_seen += int(num_tokens)
        # The interval doubles after each rebalance (capped) to amortise the one-off stall.
        if self.tokens_seen >= self.every_tokens << min(self.rebalances, MAX_INTERVAL_DOUBLINGS):
            self.tokens_seen = 0
            self.rebalance()

    @torch.no_grad()
    def rebalance(self) -> None:
        t0 = time.perf_counter()
        dev = self.layers[0][1]._route_counts.device
        counts = torch.zeros((len(self.layers), self.num_experts), dtype=torch.int64, device=dev)
        for li, (_, experts) in enumerate(self.layers):
            mine = torch.nonzero(self.owner[li] == self.rank).flatten()
            counts[li, mine.to(dev)] = experts._route_counts[self.slot[li, mine].to(dev)]
        self._all_reduce(counts)
        counts = counts.cpu()
        moved, before, after = 0, [], []
        for li, (_, experts) in enumerate(self.layers):
            experts._route_counts.zero_()
            c = counts[li]
            loads = torch.zeros(self.num_ranks, dtype=torch.int64).index_add_(0, self.owner[li], c)
            mean = max(float(loads.float().mean()), 1.0)
            before.append(float(loads.max()) / mean)
            swaps = plan_layer_swaps(c, self.owner[li], self.num_ranks)
            if swaps:
                self._apply_swaps(li, experts, swaps)
                moved += 2 * len(swaps)
            loads = torch.zeros(self.num_ranks, dtype=torch.int64).index_add_(0, self.owner[li], c)
            after.append(float(loads.max()) / mean)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        self.rebalances += 1
        if self.rank == 0:
            n = max(len(before), 1)
            logger.info(
                "MoE expert rebalance #%d: %d experts moved in %.2f s; busiest/mean %.3f -> %.3f (worst %.3f -> %.3f)",
                self.rebalances, moved, time.perf_counter() - t0, sum(before) / n, sum(after) / n,
                max(before, default=0.0), max(after, default=0.0),
            )

    def _apply_swaps(self, li: int, experts: torch.nn.Module, swaps: Sequence[Tuple[int, int]]) -> None:
        tensors = [t for _, t in expert_tensors(experts, self.num_local)]
        owner, slot = self.owner[li], self.slot[li]
        dev = experts._expert_map.device
        send = recv = None
        for rnd in _swap_rounds(swaps, owner.tolist()):
            for a, b in rnd:
                ra, rb = int(owner[a]), int(owner[b])
                if self.rank in (ra, rb):
                    mine, peer = (a, rb) if self.rank == ra else (b, ra)
                    s = int(slot[mine])
                    if send is None:
                        nbytes = sum(_slot_bytes(t, 0).numel() for t in tensors)
                        send = torch.empty(nbytes, dtype=torch.uint8, device=dev)
                        recv = torch.empty_like(send)
                    _copy_slot(tensors, s, send, to_buf=True)
                    self._exchange(send, recv, peer)
                    _copy_slot(tensors, s, recv, to_buf=False)
                sa, sb = int(slot[a]), int(slot[b])  # a takes b's slot on b's rank and vice versa
                owner[a], owner[b] = rb, ra
                slot[a], slot[b] = sb, sa
        new_map = torch.full((self.num_experts,), -1, dtype=torch.int32)
        held = torch.nonzero(owner == self.rank).flatten()
        new_map[held] = slot[held].to(torch.int32)
        experts._expert_map.copy_(new_map.to(dev))  # in place: graphs and the router read this storage

    # GPU tensors: the EP group's existing PyNccl communicator on the current stream; else torch.distributed.
    def _nccl(self, t: torch.Tensor):
        comm = getattr(self.group, "pynccl_comm", None)
        return comm if comm is not None and t.is_cuda else None

    def _all_reduce(self, t: torch.Tensor) -> None:
        if (comm := self._nccl(t)) is not None:
            with comm.change_state(enable=True):
                comm.all_reduce(t)
        else:
            torch.distributed.all_reduce(t, group=self.group.device_group)

    def _all_gather(self, t: torch.Tensor) -> torch.Tensor:
        if (comm := self._nccl(t)) is not None:
            out = torch.empty((self.num_ranks,) + tuple(t.shape), dtype=t.dtype, device=t.device)
            with comm.change_state(enable=True):
                comm.all_gather(out, t.contiguous())
            return out
        parts = [torch.empty_like(t) for _ in range(self.num_ranks)]
        torch.distributed.all_gather(parts, t, group=self.group.device_group)
        return torch.stack(parts)

    def _exchange(self, send: torch.Tensor, recv: torch.Tensor, peer_in_group: int) -> None:
        if (comm := self._nccl(send)) is not None:
            with comm.change_state(enable=True):  # one NCCL group: the two directions cannot block each other
                comm.group_start()
                comm.send(send, peer_in_group)
                comm.recv(recv, peer_in_group)
                comm.group_end()
            return
        peer, group = self.group.ranks[peer_in_group], self.group.device_group
        ops = [torch.distributed.P2POp(torch.distributed.isend, send, peer, group),
               torch.distributed.P2POp(torch.distributed.irecv, recv, peer, group)]
        for req in torch.distributed.batch_isend_irecv(ops):
            req.wait()


def maybe_create_expert_rebalancer(model: torch.nn.Module) -> Optional[ExpertRebalancer]:
    """The rebalancer when the flag is on and some experts count routes, else None."""
    every = rebalance_tokens()
    if every <= 0:
        return None
    layers = []
    for module in model.modules():
        if getattr(module, "_route_counts", None) is None:
            continue
        names = {name for name, _ in expert_tensors(module, module._route_counts.numel())}
        missing = sorted(set(REQUIRED_TENSORS) - names)
        if missing:  # unknown layout: cannot move (a job-major expert is its slot's bytes, like a Marlin one)
            logger.warning("expert rebalance: layer kept in place (missing %s)", missing)
            module._route_counts = None
            continue
        layers.append((len(layers), module))
    if not layers:
        logger.warning("--moe-expert-rebalance-tokens set but no MoE layer supports re-placement; ignored")
        return None
    from sglang.srt.distributed.parallel_state import get_moe_ep_group

    return ExpertRebalancer(layers, every, get_moe_ep_group())
