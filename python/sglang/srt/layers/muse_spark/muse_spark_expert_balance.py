"""Online expert placement that levels Muse Spark's EP MoE load across ranks.

Every EP rank sees every token and the step waits for the busiest rank; with
the checkpoint's contiguous placement the same ranks stay the busiest. The
balancer counts large batches' routes per expert and, between forward passes,
swaps experts between a layer's busiest and least loaded rank: their packed
weights trade places and the ``expert -> local slot`` table the kernels take is
rewritten, so it costs no memory, nothing per batch, and changes no math.
Every rank plans from the same all-reduced counts; the counts reach the host
one large pass before they are used, so nothing waits for the GPU.
"""

from __future__ import annotations

import logging
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist

from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.model_executor.runner_utils.forward_batch import get_forward_batch

logger = logging.getLogger(__name__)

# Smaller batches are neither counted nor balanced for: short expert GEMMs.
MIN_TOKENS = 4096
# Token rows sampled per counted batch and layer (a strided subset).
_SAMPLE_ROWS = 2048
# Counted tokens between two rebalances: the first value, doubling up to the
# second, so the placement settles quickly and is then revisited rarely.
_WINDOW_TOKENS = (16384, 131072)
# Rebalance a layer once its busiest rank exceeds the mean pair count by
# _TRIGGER, by swaps that each gain at least _MIN_GAIN of the mean.
_TRIGGER = 0.08
_MIN_GAIN = 0.02
# The per-expert parameters of MuseSpark1xFp4Experts (leading dim: local expert).
_EXPERT_PARAMS = (
    "gate_up_proj",
    "gate_up_proj_weight_scale",
    "gate_up_proj_weight_scale_2",
    "gate_up_proj_input_scale",
    "down_proj",
    "down_proj_weight_scale",
    "down_proj_weight_scale_2",
    "down_proj_input_scale",
)


def count_routes(counts: torch.Tensor, topk_ids: torch.Tensor) -> None:
    """Add a strided sample of ``topk_ids``' routes to ``counts`` (from
    ``MIN_TOKENS`` rows; no host sync, so CUDA-graph capturable)."""
    if topk_ids.shape[0] < MIN_TOKENS:
        return
    stride = max(1, topk_ids.shape[0] // _SAMPLE_ROWS)
    index = topk_ids[::stride].reshape(-1).long()
    counts.scatter_add_(0, index, index.new_ones(()).expand_as(index))


def plan_expert_swaps(
    load: np.ndarray, owner: np.ndarray, num_ranks: int
) -> List[Tuple[int, int]]:
    """Expert pairs to swap, in order, to level the ranks' loads (``load[e]``:
    expert ``e``'s pair count, ``owner[e]``: its rank). Each step swaps the
    busiest and least loaded ranks' experts whose load difference best halves
    their gap; integer math and first-index ties make the plan deterministic."""
    load = np.asarray(load, dtype=np.int64)
    owner = np.array(owner, dtype=np.int64)
    rank_load = np.zeros(num_ranks, dtype=np.int64)
    np.add.at(rank_load, owner, load)
    total = int(rank_load.sum())
    swaps: List[Tuple[int, int]] = []
    if int(rank_load.max()) * num_ranks <= (1.0 + _TRIGGER) * total:
        return swaps
    min_gain_pairs = max(1, int(_MIN_GAIN * total / num_ranks))
    for _ in range(4 * num_ranks):
        src, dst = int(rank_load.argmax()), int(rank_load.argmin())
        gap = int(rank_load[src] - rank_load[dst])
        hot, cold = np.flatnonzero(owner == src), np.flatnonzero(owner == dst)
        moved = load[hot][:, None] - load[cold][None, :]
        i, j = divmod(int(np.abs(2 * moved - gap).argmin()), cold.size)
        # The busier of the two ranks ends min(moved, gap - moved) lower.
        if min(int(moved[i, j]), gap - int(moved[i, j])) < min_gain_pairs:
            break
        swaps.append((int(hot[i]), int(cold[j])))
        owner[hot[i]], owner[cold[j]] = dst, src
        rank_load[src] -= moved[i, j]
        rank_load[dst] += moved[i, j]
    return swaps


class MuseSparkExpertBalancer:
    """Balances one model's EP-sharded ``MuseSpark1xFp4Experts`` ``layers``;
    each owns its placement (``expert_slots``, ``_expert_map``) and counts."""

    def __init__(self, layers: Sequence, *, ep_rank: int, ep_size: int):
        self.layers = list(layers)
        self.min_tokens = MIN_TOKENS
        self.ep_rank = ep_rank
        self.ep_size = ep_size
        self.group = None
        self._window, self._max_window = _WINDOW_TOKENS
        self._pending_tokens = 0
        self._load: Optional[np.ndarray] = None  # [layer, expert] decayed pair counts
        self._staging: Optional[torch.Tensor] = None  # one expert's bytes, kept
        # Counts in flight to the host (copy-done event, device counts kept
        # alive until the copy lands) and pinned host copies of the counts and
        # of the next expert maps.
        self._snapshot: Optional[Tuple[torch.cuda.Event, torch.Tensor]] = None
        self._host_counts: Optional[torch.Tensor] = None
        self._host_maps: Optional[torch.Tensor] = None
        self._maps_done: Optional[torch.cuda.Event] = None
        for layer in self.layers:
            layer.enable_route_counts()

    @classmethod
    def create(cls, experts: Sequence) -> Optional[MuseSparkExpertBalancer]:
        """A balancer for SM90-kernel NVFP4 ``experts`` sharded one EP rank per
        TP rank (every rank runs them on the same rows), or None."""
        from sglang.srt.environ import envs
        from sglang.srt.layers.dp_attention import is_dp_attention_enabled
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        layers = [
            e
            for e in experts
            if getattr(e, "use_sm90_w4a16", False) and e._expert_map is not None
        ]
        if (
            not layers
            or not envs.SGLANG_ENABLE_MUSE_SPARK_EXPERT_BALANCE.get()
            or parallel.moe_ep_size <= 1
            or parallel.moe_ep_size != parallel.tp_size
            or parallel.moe_tp_size != 1
            or is_dp_attention_enabled()
            or parallel.tp_group.pynccl_comm is None
        ):
            return None
        # Connect the point-to-point channels now, not in the first request's rebalance (~1 s).
        comm, n = parallel.tp_group.pynccl_comm, parallel.tp_size << 22
        buf = torch.zeros(2 * n, dtype=torch.uint8, device=comm.device)
        with comm.change_state(enable=True):
            comm.all_to_all_single(buf[n:], buf[:n])
        return cls(layers, ep_rank=parallel.moe_ep_rank, ep_size=parallel.moe_ep_size)

    @eager_on_graph
    def step(self, num_tokens: int, forward_batch) -> None:
        """Account a pass of ``num_tokens`` (>= ``MIN_TOKENS``) rows before its
        first expert layer (an eager break under a breakable CUDA graph);
        rebalance when due. Passes without sampling info (capture, warm-up,
        autotune) are skipped; every rank decides alike, so collectives match.
        """
        try:
            forward_batch = get_forward_batch()  # the live batch of a graph replay
        except RuntimeError:
            pass
        if (
            forward_batch.sampling_info is None
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        if self._load is None:
            # Layers whose weights could not take the SM90 layout run Marlin.
            self.layers = [e for e in self.layers if e.use_sm90_w4a16]
            num_experts = self.layers[0].global_num_experts if self.layers else 0
            shape = (len(self.layers), num_experts)
            self._load = np.zeros(shape, dtype=np.int64)
            self._host_counts = torch.empty(shape, dtype=torch.int64, pin_memory=True)
            self._host_maps = torch.empty(shape, dtype=torch.int32, pin_memory=True)
            for layer in self.layers:
                layer._route_counts.zero_()  # routes of the dummy passes
        if not self.layers:
            return
        if self._snapshot is not None:
            self.rebalance()
        elif self._pending_tokens >= self._window:
            self._pending_tokens = 0
            self._window = min(2 * self._window, self._max_window)
            self._take_snapshot()
        self._pending_tokens += num_tokens

    @torch.no_grad()
    def _take_snapshot(self) -> None:
        """Queue the window's counts: reset, all-reduce and copy to the host."""
        counts = torch.stack([layer._route_counts for layer in self.layers])
        for layer in self.layers:
            layer._route_counts.zero_()
        group = self._group()
        if group is not None:
            # Routing is replicated, so the ranks already agree; the maximum
            # makes the plans identical by construction.
            dist.all_reduce(counts, op=dist.ReduceOp.MAX, group=group)
        self._host_counts.copy_(counts, non_blocking=True)
        done = torch.cuda.Event()
        done.record()
        self._snapshot = (done, counts)

    @torch.no_grad()
    def rebalance(self) -> None:
        """Fold the last window into the history and swap experts where it pays.

        The window's copy was queued one large pass earlier, so it has landed;
        the swaps are queued behind the work already on the stream.
        """
        start = time.perf_counter()
        done, _ = self._snapshot
        self._snapshot = None
        done.synchronize()
        self._load = self._load // 2 + self._host_counts.numpy()
        if self._maps_done is not None:
            self._maps_done.synchronize()  # the last maps' copies (long done)
        num_local = self.layers[0].num_local_experts
        num_swaps, num_layers = 0, 0
        for i, (layer, load) in enumerate(zip(self.layers, self._load)):
            owner = layer.expert_slots // num_local
            swaps = plan_expert_swaps(load, owner, self.ep_size)
            if swaps:
                self._exchange(layer, swaps, self._host_maps[i])
                num_swaps += len(swaps)
                num_layers += 1
        if num_layers:
            self._maps_done = torch.cuda.Event()
            self._maps_done.record()
        if self.ep_rank == 0:
            logger.info(
                "Muse Spark expert balance: swapped %d expert pairs in %d of %d layers"
                " (host %.1f ms)",
                num_swaps,
                num_layers,
                len(self.layers),
                (time.perf_counter() - start) * 1e3,
            )

    def _group(self):
        if self.group is None and dist.is_initialized():
            from sglang.srt.runtime_context import get_parallel

            self.group = get_parallel().tp_group.device_group
        return self.group

    def _exchange(
        self, layer, swaps: Sequence[Tuple[int, int]], host_map: torch.Tensor
    ) -> None:
        """Queue ``swaps`` on ``layer``: weights, placement and expert map.

        Runs in rounds in which every rank trades at most one expert: the two
        ranks of a trade send each other the expert's bytes point to point on
        the stream, into a staging buffer and then the outgoing expert's slot.
        The new expert map goes up from the pinned ``host_map``.
        """
        from sglang.srt.runtime_context import get_parallel

        comm = get_parallel().tp_group.pynccl_comm
        num_local = layer.num_local_experts
        slots = layer.expert_slots
        params = [getattr(layer, name) for name in _EXPERT_PARAMS]
        sizes = [p[0].numel() * p.element_size() for p in params]
        if self._staging is None:
            self._staging = params[0].new_empty(sum(sizes), dtype=torch.uint8)
        received = self._staging.split(sizes)
        pending = list(swaps)
        while pending:
            trades, busy = [], set()
            while pending:
                ranks = {int(slots[e]) // num_local for e in pending[0]}
                if busy & ranks:
                    break
                busy |= ranks
                trades.append(pending.pop(0))
            for a, b in trades:
                if int(slots[b]) // num_local == self.ep_rank:
                    a, b = b, a
                if int(slots[a]) // num_local != self.ep_rank:
                    continue
                local_slot = int(slots[a]) % num_local
                partner = int(slots[b]) // num_local
                views = [p[local_slot].reshape(-1).view(torch.uint8) for p in params]
                with comm.change_state(enable=True):
                    comm.group_start()
                    for view, buf in zip(views, received):
                        comm.send(view, partner)
                        comm.recv(buf, partner)
                    comm.group_end()
                for view, buf in zip(views, received):
                    view.copy_(buf)
            for a, b in trades:
                slots[a], slots[b] = slots[b], slots[a]
        layer.write_expert_map(host_map)
