import bisect
import logging
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import msgspec
import torch
import torch.distributed as dist

from sglang.srt.layers.muse_spark import muse_spark_expert_load
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.dflash_tree_probe import TREE_PROBE_WARMUP

logger = logging.getLogger(__name__)

_FIRST_PLAN_TOKENS = 65536
_PLAN_TOKENS = 262144
_SWAPS_PER_LAYER = 12
_MIN_GAIN = 0.02
_DECAY = 0.5


class EplbLayer(msgspec.Struct, kw_only=True):
    layer_idx: int
    mapping: torch.Tensor
    tensors: List[torch.Tensor]


def _rank_loads(loads: Sequence[float], placement: Sequence[int], slots: int) -> List[float]:
    totals = [0.0] * (len(placement) // slots)
    for expert, load in enumerate(loads):
        totals[placement[expert] // slots] += load
    return totals


def plan_swaps(
    *, loads: Sequence[float], placement: List[int], slots: int, budget: int, min_gain: float
) -> List[Tuple[int, int]]:
    totals = _rank_loads(loads, placement, slots)
    mean = sum(totals) / len(totals)
    swaps = []
    for _ in range(budget):
        heavy = max(range(len(totals)), key=totals.__getitem__)
        light = min(range(len(totals)), key=totals.__getitem__)
        gap = totals[heavy] - totals[light]
        cold = sorted((loads[e], e) for e in range(len(loads)) if placement[e] // slots == light)
        cold_loads = [load for load, _ in cold]
        best = None
        for x in range(len(loads)):
            if placement[x] // slots != heavy:
                continue
            at = bisect.bisect_left(cold_loads, loads[x] - gap / 2)
            for j in (at - 1, at):
                if 0 <= j < len(cold) and 0 < loads[x] - cold_loads[j] < gap:
                    d = loads[x] - cold_loads[j]
                    peak = max(totals[heavy] - d, totals[light] + d)
                    if best is None or peak < best[0]:
                        best = (peak, x, cold[j][1], d)
        if best is None or totals[heavy] - best[0] < min_gain * mean:
            break
        _, x, y, d = best
        placement[x], placement[y] = placement[y], placement[x]
        totals[heavy] -= d
        totals[light] += d
        swaps.append((x, y))
    return swaps


class MuseSparkEplb:
    def __init__(self, layers: List[EplbLayer]):
        self.layers = layers
        self.slots = layers[0].tensors[0].shape[0]
        n = layers[0].mapping.numel()
        self._placement = [list(range(n)) for _ in layers]
        self._loads = [[0.0] * n for _ in layers]
        group = get_parallel().tp_group
        self._rank, self._world = group.rank_in_group, group.world_size
        self._device_group, self._cpu_group = group.device_group, group.cpu_group
        self._peers = [dist.get_global_rank(self._device_group, r) for r in range(self._world)]
        self._baseline = None
        self._counting = False
        self._new_tokens = 0
        self._plans = 0

    def wrap(self, forward: Callable) -> Callable:
        def run(batch, *args, **kwargs):
            result = forward(batch, *args, **kwargs)
            if batch.forward_mode == ForwardMode.EXTEND:
                self._after_prefill(batch)
            return result

        return run

    def _after_prefill(self, batch) -> None:
        if any(req.rid.startswith((TREE_PROBE_WARMUP, "muse_diag-")) for req in batch.reqs):
            self._counting = False
            return
        if not self._counting:
            self._counting, self._new_tokens = True, 0
            self._baseline = muse_spark_expert_load.snapshot() if self._rank == 0 else None
            return
        self._new_tokens += batch.extend_num_tokens or 0
        if self._new_tokens < (_PLAN_TOKENS if self._plans else _FIRST_PLAN_TOKENS):
            return
        self._new_tokens = 0
        self._plans += 1
        plan = [self._plan() if self._rank == 0 else None]
        dist.broadcast_object_list(plan, src=self._peers[0], group=self._cpu_group)
        for index, placement in plan[0].items():
            self._move(index, placement)

    def _plan(self) -> Dict[int, List[int]]:
        counts = muse_spark_expert_load.snapshot()
        fresh, self._baseline = (counts - self._baseline).tolist(), counts
        plan, before, after, mean = {}, 0.0, 0.0, 0.0
        for index, layer in enumerate(self.layers):
            rows, placement = fresh[layer.layer_idx], self._placement[index]
            loads = [_DECAY * old + rows[placement[e]] for e, old in enumerate(self._loads[index])]
            self._loads[index] = loads
            new = list(placement)
            moved = plan_swaps(loads=loads, placement=new, slots=self.slots, budget=_SWAPS_PER_LAYER, min_gain=_MIN_GAIN)
            totals = _rank_loads(loads, new, self.slots)
            if moved:
                plan[index] = new
            before += max(_rank_loads(loads, placement, self.slots))
            after += max(totals)
            mean += sum(loads) / self._world
        logger.info(
            "Muse EPLB plan %d: %d of %d layers move experts; busiest/mean rank load %.3f -> %.3f",
            self._plans, len(plan), len(self.layers), before / max(mean, 1.0), after / max(mean, 1.0),
        )
        return plan

    def _move(self, index: int, new: List[int]) -> None:
        layer, old = self.layers[index], self._placement[index]
        ops, incoming = [], []
        for expert, (src, dst) in enumerate(zip(old, new)):
            if src == dst:
                continue
            (src_rank, src_slot), (dst_rank, dst_slot) = divmod(src, self.slots), divmod(dst, self.slots)
            if dst_rank == self._rank:
                if src_rank == self._rank:
                    bufs = [t[src_slot].clone() for t in layer.tensors]
                else:
                    bufs = [torch.empty_like(t[dst_slot]) for t in layer.tensors]
                    ops += [dist.P2POp(dist.irecv, b, self._peers[src_rank], self._device_group) for b in bufs]
                incoming.append((dst_slot, bufs))
            elif src_rank == self._rank:
                ops += [
                    dist.P2POp(dist.isend, t[src_slot], self._peers[dst_rank], self._device_group)
                    for t in layer.tensors
                ]
        if ops:
            for work in dist.batch_isend_irecv(ops):
                work.wait()
        for slot, bufs in incoming:
            for tensor, buf in zip(layer.tensors, bufs):
                tensor[slot].copy_(buf)
        layer.mapping.copy_(torch.tensor(new, dtype=torch.int32))
        self._placement[index] = new
