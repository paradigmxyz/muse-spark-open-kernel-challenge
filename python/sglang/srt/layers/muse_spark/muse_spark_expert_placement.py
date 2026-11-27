"""Online expert placement for Muse Spark under EP (--enable-muse-spark-expert-rebalance):
packed weights swapped in place, router rows and score bias permuted alike; graphs untouched."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, List, Optional, Sequence

import torch
import triton
import triton.language as tl
from torch import nn

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_exec, get_parallel, get_spec

logger = logging.getLogger(__name__)

# Replan a layer only from this many (decayed) routes (~4K tokens), not on noise. Arbitrary.
_MIN_ROUTES_PER_LAYER = 32768
# A swap must lower the busiest rank's load by this fraction of the mean rank load. Arbitrary.
_MIN_GAIN = 0.02
# Swaps per layer and update. Arbitrary.
_MAX_SWAPS = 4
# Layers whose experts are exchanged per forward pass, bounding the pause of any one pass.
_LAYERS_PER_PASS = 8
# Decode placement (min gain, extend-load slack, swaps/layer, decay/round, min steps, steps per
# fold), picked by replaying recorded decode routes.
_MIN_COACT_GAIN, _COACT_LOAD_SLACK, _COACT_SWAPS, _COACT_DECAY = 0.001, 0.02, 8, 0.94
_MIN_COACT_STEPS = _COACT_FOLD = 64
_PLANNER = ThreadPoolExecutor(1)


def plan_expert_swaps(
    load: torch.Tensor, *, num_ranks: int, max_swaps: int, min_gain: float = _MIN_GAIN
) -> torch.Tensor:
    """Greedy swaps lowering each layer's busiest-rank load (``load``: [L, E] routes per slot,
    rank-major). Returns int64 ``perm`` [L, E]: new slot ``s`` holds old slot ``perm[l, s]``'s."""
    num_layers, num_slots = load.shape
    per_rank = num_slots // num_ranks
    assert per_rank * num_ranks == num_slots, (num_slots, num_ranks)
    w = load.to(torch.float64).clone()
    perm = torch.arange(num_slots).repeat(num_layers, 1)
    layers = torch.arange(num_layers)
    threshold = min_gain * w.sum(1) / num_ranks
    for _ in range(max_swaps):
        rank_load = w.view(num_layers, num_ranks, per_rank).sum(-1)
        busiest = rank_load.argmax(1)
        top = rank_load[layers, busiest]
        w_busy = w.view(num_layers, num_ranks, per_rank)[layers, busiest]
        # moved[l, b, i, j]: load leaving the busiest rank if its slot i swaps with rank b's slot j
        moved = w_busy[:, None, :, None] - w.view(num_layers, num_ranks, 1, per_rank)
        pair_max = torch.maximum(
            top[:, None, None, None] - moved, rank_load[:, :, None, None] + moved
        )
        pair_max[layers, busiest] = float("inf")
        best, flat = pair_max.view(num_layers, -1).min(1)
        accept = (top - best) > threshold
        if not bool(accept.any()):
            break
        rank_b = flat // (per_rank * per_rank)
        slot_a = busiest * per_rank + (flat // per_rank) % per_rank
        slot_b = rank_b * per_rank + flat % per_rank
        for layer in accept.nonzero().flatten().tolist():
            a, b = int(slot_a[layer]), int(slot_b[layer])
            w[layer, [a, b]] = w[layer, [b, a]]
            perm[layer, [a, b]] = perm[layer, [b, a]]
    return perm


def plan_coactivation_swaps(coact, load, *, num_ranks, max_swaps, min_gain=_MIN_COACT_GAIN,
                            load_slack=_COACT_LOAD_SLACK) -> torch.Tensor:
    """Greedy swaps minimizing the summed E[(experts a decode step activates on a rank)^2]
    (``coact``: [L, E, E] steps activating both slots); no rank's ``load`` may exceed
    max(busiest, (1 + load_slack) * mean). Returns ``perm`` as plan_expert_swaps does."""
    num_layers, num_slots = load.shape
    per_rank = num_slots // num_ranks
    device = coact.device
    m = coact.to(torch.float64)
    w = load.to(device=device, dtype=torch.float64)
    rank = torch.arange(num_slots, device=device) // per_rank
    same_rank = rank[:, None] == rank[None, :]
    perm = torch.arange(num_slots, device=device).repeat(num_layers, 1)
    rank_load = w.view(num_layers, num_ranks, per_rank).sum(-1)
    cap = torch.maximum(rank_load.amax(1), (1 + load_slack) * rank_load.mean(1))
    for _ in range(max_swaps):
        into = m.view(num_layers, num_slots, num_ranks, per_rank).sum(-1)  # [L, slot, rank]
        own = into.gather(2, rank.expand(num_layers, -1)[..., None]).squeeze(2)
        cross = into[:, :, rank]
        diag = m.diagonal(dim1=1, dim2=2)
        # delta[l, a, b]: change of the within-rank sum if slots a and b swap
        delta = 2 * (cross + cross.transpose(1, 2) - own[:, :, None] - own[:, None, :])
        delta += 2 * (diag[:, :, None] + diag[:, None, :]) - 4 * m
        shift, slot_load = w[:, None, :] - w[:, :, None], rank_load[:, rank]
        new_load = torch.maximum(slot_load[:, :, None] + shift, slot_load[:, None, :] - shift)
        delta.masked_fill_(same_rank | (new_load > cap[:, None, None]), float("inf"))
        best, flat = delta.view(num_layers, -1).min(1)
        accept = best < -min_gain * own.sum(1)
        if not bool(accept.any()):
            break
        index = torch.arange(num_slots, device=device).repeat(num_layers, 1)
        layers = accept.nonzero().flatten()
        a, b = flat[layers] // num_slots, flat[layers] % num_slots
        index[layers, a], index[layers, b] = b, a
        m = m.gather(1, index[:, :, None].expand_as(m)).gather(2, index[:, None, :].expand_as(m))
        w, perm = w.gather(1, index), perm.gather(1, index)
        rank_load = w.view(num_layers, num_ranks, per_rank).sum(-1)
    return perm


def _exchange_slots(
    tensors: Sequence[torch.Tensor], perm: List[int], *, rank: int, device_group
) -> None:
    """Global slot s gets slot ``perm[s]``'s rows, broadcast by the owner (point-to-point NCCL
    would keep ~2-3 GB of buffers per GPU)."""
    per_rank = tensors[0].shape[0]
    rows = [t.view(per_rank, -1).view(torch.uint8) for t in tensors]
    widths = [r.shape[1] for r in rows]
    scratch = rows[0].new_empty(sum(widths))
    received = []  # (local destination slot, packed bytes); applied after every source is read
    for dst, src in enumerate(perm):
        if src == dst:
            continue
        src_rank, dst_rank = src // per_rank, dst // per_rank
        if src_rank == rank:
            torch.cat([r[src % per_rank] for r in rows], out=scratch)
        if src_rank != dst_rank:
            src_global = torch.distributed.get_global_rank(device_group, src_rank)
            torch.distributed.broadcast(scratch, src=src_global, group=device_group)
        if dst_rank == rank:
            received.append((dst % per_rank, scratch.clone()))
    for slot, packed in received:
        for r, part in zip(rows, packed.split(widths)):
            r[slot].copy_(part)


@triton.jit(do_not_specialize=["num_rows"])  # one compile per row dtype
def _copy_rows_kernel(addr_ptr, num_rows, n, DTYPE: tl.constexpr, BLOCK: tl.constexpr):
    # Row j: n elements from address addr[j] to addr[num_rows + j].
    src = tl.load(addr_ptr + tl.program_id(0)).to(tl.pointer_type(DTYPE))
    dst = tl.load(addr_ptr + num_rows + tl.program_id(0)).to(tl.pointer_type(DTYPE))
    for off in range(tl.program_id(1) * BLOCK, n, tl.num_programs(1) * BLOCK):
        o = off + tl.arange(0, BLOCK)
        tl.store(dst + o, tl.load(src + o, mask=o < n), mask=o < n)


class MuseSparkExpertPlacement:
    """Route histograms (``route_counts[i]``, filled in CUDA graphs too) and online swaps; all
    TP ranks decide alike after each target forward."""

    def __init__(self, moe_layers: Sequence[nn.Module], *, num_experts: int) -> None:
        parallel = get_parallel()
        self._layers = layers = list(moe_layers)
        self._group = parallel.tp_group
        self._rank = parallel.tp_rank
        self._num_ranks = parallel.tp_size
        self._interval = envs.SGLANG_MUSE_SPARK_EXPERT_REBALANCE_INTERVAL.get()
        self._max_swaps = _MAX_SWAPS

        max_rounds = envs.SGLANG_MUSE_SPARK_EXPERT_REBALANCE_MAX_ROUNDS.get()
        self._rounds_left = max_rounds if max_rounds > 0 else -1
        shape = (len(layers), num_experts)
        self.route_counts = torch.zeros(shape, dtype=torch.int32, device="cuda")

        for index, layer in enumerate(layers):
            layer.route_counts = self.route_counts[index]
        self._snapshot = torch.empty_like(self.route_counts, device="cpu").pin_memory()
        self._snapshot_ready: Optional[torch.cuda.Event] = None
        self._pending: List[tuple[int, List[int]]] = []
        self._passes = 0
        self._disabled_reason: Optional[str] = None
        self._async_moves = get_exec().moe.enable_muse_spark_async_expert_moves
        self._mover = self._planning = None
        # Decode-aware: the router itself writes decode top-k slots here.
        self._coact: Optional[torch.Tensor] = None
        if get_exec().moe.enable_muse_spark_decode_aware_placement:
            # Rows of the largest CUDA-graph decode/verify batch.
            spec, graph = get_spec(), get_exec().graph.cuda_graph_config
            per_req = (spec.speculative_num_draft_tokens or 1) if spec.speculative_algorithm else 1
            decode_rows = ((graph and graph.decode.max_bs) or 256) * per_req
            shape = (len(layers), decode_rows, layers[0].top_k)
            self.decode_topk_ids = torch.zeros(shape, dtype=torch.int32, device="cuda")
            for index, layer in enumerate(layers):
                layer.decode_topk_ids = self.decode_topk_ids[index]
            self._coact = torch.zeros((len(layers), num_experts, num_experts), device="cuda")
            self._active = self._coact.new_zeros((len(layers), _COACT_FOLD, num_experts))
            self._num_active = 0
            self._coact_snapshot: Optional[torch.Tensor] = None
            self._coact_steps = self._coact_window = 0.0
        logger.info(
            "Muse Spark expert rebalance: every %d forward passes, at most %d swaps per layer",
            self._interval,
            self._max_swaps,
        )

    def disable_rebalance(self, reason: str) -> None:
        self._disabled_reason = reason

    def enable_rebalance(self) -> None:
        self._disabled_reason = None

    def on_forward_pass_end(self, forward_batch=None) -> None:
        if self._disabled_reason is not None:
            return
        if torch.cuda.is_current_stream_capturing():
            return
        self._passes += 1
        if self._coact is not None and forward_batch is not None:
            mode = forward_batch.forward_mode
            if mode.is_decode() or mode.is_target_verify():
                self._sample_decode_step(forward_batch.input_ids.shape[0])
        if self._pending:
            self._apply_some()
        elif self._snapshot_ready is not None:
            if self._async_moves and not self._planning:  # CPU planner in a thread, joined 4 passes on
                self._snapshot_ready.synchronize()
                load = self._snapshot.to(torch.float64)
                self._planning = (self._passes + 4, _PLANNER.submit(self._plan_extend, load))
            elif not self._planning or self._passes >= self._planning[0]:
                self._plan()
                self._apply_some()
        elif self._passes % self._interval == 0 and self._rounds_left != 0:
            self._rounds_left -= 1
            self._take_snapshot()

    def _sample_decode_step(self, num_rows: int) -> None:
        if not 0 < num_rows <= self.decode_topk_ids.shape[1]:
            return
        slots = self.decode_topk_ids[:, :num_rows].flatten(1).long()
        self._active[:, self._num_active].zero_().scatter_(1, slots, 1.0)
        self._num_active += 1
        self._coact_steps += 1
        if self._num_active == _COACT_FOLD:
            self._fold_active()

    def _fold_active(self) -> None:
        # Exact even in TF32: 0/1 products.
        active, self._num_active = self._active[:, : self._num_active], 0
        self._coact.baddbmm_(active.transpose(1, 2), active)

    def _take_snapshot(self) -> None:
        # Rank 0's histogram for everyone: identical inputs make identical plans on every rank.
        counts = self._group.broadcast(self.route_counts.clone(), src=0)
        self.route_counts.bitwise_right_shift_(1)
        self._snapshot.copy_(counts, non_blocking=True)
        if self._coact is not None:
            self._fold_active()
            self._coact_snapshot = self._group.broadcast(self._coact.clone(), src=0)
            self._coact.mul_(_COACT_DECAY)
            self._coact_window = self._coact_steps
            self._coact_steps *= _COACT_DECAY
        self._snapshot_ready = torch.cuda.Event()
        self._snapshot_ready.record()

    def _plan_extend(self, load: torch.Tensor) -> torch.Tensor:
        perm = plan_expert_swaps(load, num_ranks=self._num_ranks, max_swaps=self._max_swaps)
        identity = torch.arange(perm.shape[1])
        return torch.where((load.sum(1) >= _MIN_ROUTES_PER_LAYER)[:, None], perm, identity)

    def _plan(self) -> None:
        self._snapshot_ready.synchronize()
        self._snapshot_ready = None
        load = self._snapshot.to(torch.float64)
        planning, self._planning = self._planning, None
        perm = planning[1].result() if planning else self._plan_extend(load)
        identity = torch.arange(perm.shape[1])
        if self._coact is not None:
            perm = self._plan_decode(perm, load)
        moved = (perm != identity).sum(1)
        replan = moved > 0
        self._pending = [(i, perm[i].tolist()) for i in replan.nonzero().flatten().tolist()]
        if self._rank == 0 and self._pending:
            before = _max_over_mean(load, self._num_ranks)
            after = _max_over_mean(torch.gather(load, 1, perm), self._num_ranks)
            logger.info(
                "Muse Spark expert rebalance: moving %d experts in %d layers; "
                "busiest rank / mean routed rows %.3f -> %.3f "
                "(mean over those layers, by the last window's counts)",
                int(moved[replan].sum()),
                len(self._pending),
                float(before[replan].mean()),
                float(after[replan].mean()),
            )

    def _plan_decode(self, perm: torch.Tensor, load: torch.Tensor) -> torch.Tensor:
        coact, self._coact_snapshot = self._coact_snapshot, None
        if coact is None or self._coact_window < _MIN_COACT_STEPS:
            return perm
        load, index = load.gather(1, perm), perm.to(coact.device)
        decode_perm = []
        for i in range(0, len(perm), _LAYERS_PER_PASS):  # bounds the planner's scratch memory
            part, idx = slice(i, i + _LAYERS_PER_PASS), index[i : i + _LAYERS_PER_PASS]
            sub = coact[part].gather(1, idx[:, :, None].expand(-1, -1, idx.shape[1]))
            sub = sub.gather(2, idx[:, None, :].expand_as(sub))
            plan = plan_coactivation_swaps(
                sub, load[part], num_ranks=self._num_ranks, max_swaps=_COACT_SWAPS
            )
            decode_perm.append(plan)
        # Rank 0's plan: GPU planner ties must not split the ranks.
        decode_perm = self._group.broadcast(torch.cat(decode_perm), src=0)
        return perm.gather(1, decode_perm.cpu())

    def _move_async(self, batch) -> None:
        """Every rank pulls the slots it receives from their owners (CUDA IPC) into scratch, then
        writes them; NCCL barriers keep it stream-ordered."""
        from sglang.srt.layers.muse_spark.muse_spark_expert_borrow import _peer_pointers

        if self._mover is None:
            slots = [list(layer.expert_slot_tensors()) for layer in self._layers]
            self._mover = [_peer_pointers(t, self._group) for t in slots]  # [layer][rank][tensor]
            self._flag = self.route_counts.new_zeros(1)
        per, rank, peers = self.route_counts.shape[1] // self._num_ranks, self._rank, self._mover
        widths = [t[0].numel() * t.element_size() for t in self._layers[0].expert_slot_tensors()]
        jobs = [(i, src, dst % per) for i, perm in batch for dst, src in enumerate(perm)
                if src != dst and dst // per == rank]
        n = len(jobs)
        scratch = [self._flag.new_empty((n, w), dtype=torch.uint8) for w in widths]
        addr = torch.tensor([[[peers[i][s // per][t] + s % per * w for i, s, _ in jobs],
                              [buf.data_ptr() + k * w for k in range(n)],
                              [peers[i][rank][t] + d * w for i, _, d in jobs]]
                             for t, (w, buf) in enumerate(zip(widths, scratch))], dtype=torch.int64)
        addr = addr.pin_memory().to(self._flag.device, non_blocking=True)
        for phase in range(2):  # pull into scratch, then scratch into the slots
            torch.distributed.all_reduce(self._flag, group=self._group.device_group)
            for t, w in enumerate(widths if n else []):
                size = next(s for s in (8, 4, 1) if w % s == 0)
                _copy_rows_kernel[(n, triton.cdiv(w, 1 << 18))](
                    addr[t, phase : phase + 2], n, w // size, BLOCK=1024,
                    DTYPE={8: tl.int64, 4: tl.int32, 1: tl.int8}[size],
                )

    def _apply_some(self) -> None:
        if self._coact is not None:
            self._fold_active()  # rows use the slots before the move
        # Moves per pass stay within what extend rebalancing alone can move in one pass.
        batch, budget = [], _LAYERS_PER_PASS * 2 * self._max_swaps
        while self._pending and len(batch) < _LAYERS_PER_PASS:
            moved = sum(src != dst for dst, src in enumerate(self._pending[0][1]))
            if batch and moved > budget:
                break
            budget -= moved
            batch.append(self._pending.pop(0))
        if self._async_moves and batch:
            self._move_async(batch)
        for index, perm in batch:
            layer, group = self._layers[index], self._group.device_group
            if not self._async_moves:
                _exchange_slots(layer.expert_slot_tensors(), perm, rank=self._rank, device_group=group)
            perm_device = torch.tensor(perm, dtype=torch.long, pin_memory=self._async_moves)
            perm_device = perm_device.to(self.route_counts.device, non_blocking=self._async_moves)

            layer.gate.permute_experts_(perm_device)
            counts = self.route_counts[index]
            counts.copy_(counts.index_select(0, perm_device))
            if self._coact is not None:
                coact = self._coact[index]
                coact.copy_(coact[perm_device][:, perm_device])


def _max_over_mean(load: torch.Tensor, num_ranks: int) -> torch.Tensor:
    rank_load = load.view(load.shape[0], num_ranks, -1).sum(-1)
    return rank_load.amax(1) / rank_load.mean(1).clamp_min(1.0)


class MuseSparkExpertRebalancer:
    """The model runner's EPLB-manager hook, forwarding to the loaded model's placement."""

    def __init__(self, get_model: Callable[[], nn.Module]) -> None:
        self._get_model = get_model

    def on_forward_pass_end(self, forward_batch=None) -> None:
        self._get_model().expert_placement.on_forward_pass_end(forward_batch)

    def disable_rebalance(self, reason: str) -> None:
        self._get_model().expert_placement.disable_rebalance(reason)

    def enable_rebalance(self) -> None:
        self._get_model().expert_placement.enable_rebalance()
