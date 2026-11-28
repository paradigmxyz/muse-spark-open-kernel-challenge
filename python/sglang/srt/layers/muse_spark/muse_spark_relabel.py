"""Online EP8 placement of Muse Spark's W4A16 experts from its own decode routes.

Twice, at full scheduler idles, all ranks take rank 0's route counts (the first
time only calls of >= STEP tokens) and per layer make the same 8 swaps between the
ranks of most and fewest active experts, permuting router rows alike: only the rank
that sums a route changes. Copy rows take hot experts for decode calls."""

import hashlib
import logging
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist

from sglang.kernels.ops.moe.muse_spark_w4a16_moe import TOP_K
from sglang.srt.environ import envs
from sglang.srt.layers.muse_spark.muse_spark_nvfp4_moe import experts_of
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.model_executor.runner_utils import capture_mode
from sglang.srt.runtime_context import get_parallel, get_resources
from sglang.srt.utils.cuda_vmm_utils import all_ranks_ok

R, PER, SWAPS = 8, 32, 8
# Tokens per step at which a uniform router sends one route per expert.
STEP = R * PER // TOP_K
# A W4A16 layer's per-expert tensors: what experts_of() reads, then load-time scales.
ROWS = ("gate_up_proj", "gate_up_proj_weight_scale", "down_proj")
ROWS += ("down_proj_weight_scale", "w4a16_gs13", "w4a16_gs2")
ROWS += ("gate_up_proj_weight_scale_2", "down_proj_weight_scale_2")
ROWS += ("gate_up_proj_input_scale", "down_proj_input_scale")
BF16_ROWS = ("gate_up_proj", "down_proj")  # ~100 MB an expert
CHUNK = 1 << 20  # bytes of an expert's row per all-reduce slot
RDUP = 2  # fewest copy rows per rank in a layer that has any
# Copy rows' memory per rank: 240 rows of ~28.3 MB, 4 per layer (extras to even ones).
COPY_BYTES = 6_800_000_000
BF16_RDUP = 7  # rows of ~100 MB: per byte they cut more skew than W4A16 rows
logger = logging.getLogger(__name__)


def setup_relabel(moes: list, bf16_moes: list):
    """A Relabel over ``moes`` (W4A16) and ``bf16_moes``, or None; pre graph capture."""
    tokens = envs.SGLANG_MUSE_SPARK_RELABEL_TOKENS.get()
    group = get_parallel().tp_group
    moes = [m for m in moes if m.experts.use_w4a16]
    bf16 = [m for m in bf16_moes if m.experts.use_triton]
    if tokens <= 0 or not moes or group.world_size != R:
        return None
    # Each rank checks its own layout; all agree before any device collective.
    rank = group.rank_in_group
    ok = all(_fits(m.experts, rank, ROWS, m.experts.global_num_experts) for m in moes)
    ok &= all(_fits(m.experts, rank, BF16_ROWS, m.experts.num_experts) for m in bf16)
    ok = all_ranks_ok(group.cpu_group, ok)
    return Relabel(moes, bf16, tokens, group) if ok else None


def _fits(experts, rank: int, names: tuple, num_experts: int) -> bool:
    rows = [getattr(experts, name) for name in names]
    return (
        experts.num_local_experts == PER
        and num_experts == R * PER
        and experts.local_expert_offset == rank * PER
        and all(t.is_contiguous() and len(t) == PER for t in rows)
    )


class Relabel:
    def __init__(self, moes: list, bf16: list, tokens: int, group):
        self.moes, self.group, self.routes = moes, group, TOP_K * tokens
        self.bf16 = bf16
        device = moes[0].gate.weight.device
        # Allocated before KV sizing: graphs hold the counts, the move uses only these buffers.
        # Per layer, under STEP tokens then the rest: [counting on, routes per expert].
        shape = (len(moes) + len(bf16), 2, 1 + R * PER)
        self.stats = torch.zeros(shape, dtype=torch.int32, device=device)
        self.stats[..., 0].fill_(1)
        self.counts = torch.zeros_like(self.stats)
        self.idx = torch.empty(R * PER, dtype=torch.long, device=device)
        row = sum(getattr(moes[0].experts, name)[0].nbytes for name in ROWS[:6])
        n = min(len(moes), COPY_BYTES // (RDUP * row))
        rdup, more = divmod(COPY_BYTES // row, max(n, 1))
        slots = R * max(2 * SWAPS // R, rdup + (more > 0), BF16_RDUP)  # moved rows
        size = max(slots * CHUNK, moes[0].gate.weight.nbytes)
        self.buf = torch.zeros(size, dtype=torch.uint8, device=device)
        # The move's one all-reduce: slot j carries a chunk of moved expert j's row.
        self.slots = self.buf[: slots * CHUNK].view(slots, CHUNK)
        for m, s in zip(moes + bf16, self.stats):
            m.experts.route_stats = tuple(s)
            m.expert_ids = torch.arange(R * PER, device=device)
        # Connect both collectives now, at the only sizes the fire uses.
        dist.broadcast(self.counts, group.ranks[0], group=group.device_group)
        dist.all_reduce(self.slots, group=group.device_group)
        self.calls, self.idle_calls, self.placed, self.layers = 0, 0, 0, iter(())
        get_resources().idle_tasks.append(self.idle)
        extra = {j * n // more for j in range(more)}
        for i in range(n):
            experts = moes[i * len(moes) // n].experts
            bank = _grow(experts, rdup + (i in extra), ROWS[:6])
            experts.copy_rows = experts_of(bank)
        for m in bf16:
            bank = _grow(m.experts, BF16_RDUP, BF16_ROWS)
            m.experts.copy_rows = (bank.gate_up_proj, bank.down_proj)

    @eager_on_graph(capture_stub=lambda self: None)
    def step(self) -> None:
        """Called at each forward's start, alike on every rank."""
        if capture_mode.is_capture_mode:
            return
        self.calls += 1
        if self.calls == 1:  # graph capture's warm-ups counted dummy routes
            self.stats[..., 1:].zero_()

    def idle(self) -> None:
        """At full scheduler idle, alike on all ranks; one layer moves per call."""
        for _ in self.layers:  # a placement under way moves its next layer
            return
        if self.placed == 2 or self.idle_calls == self.calls:  # once per idle period
            return
        self.idle_calls = self.calls
        torch.cuda.synchronize(self.stats.device)
        self.counts.copy_(self.stats)
        dist.broadcast(self.counts, self.group.ranks[0], group=self.group.device_group)
        # Contiguous: no temporary.
        counts = self.counts.cpu().numpy()[..., 1:].astype(np.int64)
        counts = counts[:, 1] if self.placed else counts.sum(1)
        if counts[0].sum() >= self.routes:
            self.stats[:, self.placed, 0].fill_(0)  # the graphs' counting of these stops
            self.layers = self._place(counts)

    def _place(self, counts: np.ndarray):
        """Places a layer per next(), its device work done on return; then logs."""
        self.placed += 1
        device = self.stats.device
        free = torch.cuda.mem_get_info(device)[0]
        times, swaps, md5 = [], [], hashlib.md5()
        for i, (m, c) in enumerate(zip(self.moes + self.bf16, counts)):
            start, rows = time.perf_counter(), m.experts.copy_rows
            if i < len(self.moes):  # BF16 layers only refill their copy rows
                q = c / max(c.sum(), 1)
                swaps.append(_swaps(1 - (1 - np.minimum(TOP_K * q, 1)) ** STEP))
                order = _order(swaps[-1])
                md5.update(np.array(order, dtype=np.int16).tobytes())
                if order != list(range(R * PER)):
                    self._move(m, order)
                c = c[order]
                if rows is not None:
                    rows = rows.expert_tensors().values()
            if m.experts.copy_table is not None:
                md5.update(self._fill(m.experts, c, rows).tobytes())
            self.stats[i, 1, 1:].zero_()  # the second placement counts from here
            torch.cuda.synchronize(device)
            times.append(time.perf_counter() - start)
            yield
        used = free - torch.cuda.mem_get_info(device)[0]
        # Every rank logs: equal md5s show the ranks placed alike.
        logger.info(
            f"EP8 expert re-placement on rank {self.group.rank_in_group} after "
            f"{counts[0].sum() // TOP_K} routed decode positions: swaps per layer "
            f"{[len(s) for s in swaps]}, {sum(times):.3f} s, longest layer "
            f"{max(times) * 1e3:.1f} ms, device memory used {used} B, placement md5 "
            f"{md5.hexdigest()}"
        )

    def _move(self, m, order: list) -> None:
        # Physical expert p takes old p' = order[p]: its rows, router row and bias.
        moved = [(o, p) for p, o in enumerate(order) if p != o]  # <= 2 * SWAPS
        self._send([getattr(m.experts, name).data for name in ROWS], moved, PER)
        self.idx.copy_(torch.tensor(order))
        gate = m.gate
        for t in (m.expert_ids, gate.e_score_correction_bias, gate.weight.data):
            tmp = self.buf[: t.nbytes].view(t.dtype).view(t.shape)
            torch.index_select(t, 0, self.idx, out=tmp)
            t.copy_(tmp)
        if (s2 := gate._split2_weight) is not None:  # graphs read it: refill in place
            w, n = gate.weight.data, tmp.shape[0]
            s2[:, :n].copy_(w.t())  # hi; tmp still holds w: lo = w - hi in FP32
            s2[:, n:].copy_(tmp.sub_(s2[:, :n].t()).t())
            gate._split2_key = (w.data_ptr(), w.shape, w._version)  # as _build_split2

    def _fill(self, experts, counts: np.ndarray, tensors) -> np.ndarray:
        rdup = experts.copy_table.numel() // R
        hot = np.argsort(-counts.reshape(R, PER), 1, kind="stable")[:, :rdup]
        rows = PER + rdup
        pairs = [
            (h * rows + int(e), (h + 1 + j) % R * rows + PER + j)
            for (h, j), e in np.ndenumerate(hot)
        ]
        self._send(list(tensors), pairs, rows)
        experts.copy_table.copy_(torch.from_numpy(hot.astype(np.int32).ravel()))
        return hot

    def _send(self, tensors: list, pairs: list, rows: int) -> None:
        # Row dst takes row src (rows per rank); slot j carries pair j's chunk.
        rank, slots = self.group.rank_in_group, self.slots
        for t in tensors:
            view = t.view(torch.uint8).view(rows, -1)
            for c in range(0, view.shape[1], CHUNK):
                part = view[:, c : c + CHUNK]
                n = part.shape[1]
                slots.zero_()
                for j, (src, _) in enumerate(pairs):
                    if src // rows == rank:
                        slots[j, :n].copy_(part[src % rows])
                dist.all_reduce(slots, group=self.group.device_group)
                for j, (_, dst) in enumerate(pairs):
                    if dst // rows == rank:
                        part[dst % rows].copy_(slots[j, :n])


def _grow(experts, rdup: int, names: tuple) -> SimpleNamespace:
    # Kernel tensors move into PER + rdup row banks; the layer views the first PER.
    start = experts.local_expert_offset
    bank = SimpleNamespace(num_local_experts=PER, local_expert_offset=start)
    for name in names:
        t = getattr(experts, name)
        setattr(bank, name, torch.cat((t.data, t.data[:rdup])))
        t.data = getattr(bank, name)[:PER]
        torch.cuda.empty_cache()  # the old rows go back to the driver before KV sizing
    experts.copy_table = torch.full((R * rdup,), -1, dtype=torch.int32, device=t.device)
    return bank


def _swaps(act: np.ndarray) -> list:
    rank_of, swaps = np.arange(R * PER) // PER, []
    for _ in range(SWAPS):
        load = np.bincount(rank_of, weights=act, minlength=R)
        hi, lo = int(np.argmax(load)), int(np.argmin(load))
        gap = load[hi] - load[lo]
        eh, el = np.where(rank_of == hi)[0], np.where(rank_of == lo)[0]
        diff = act[eh][:, None] - act[el][None, :]
        ok = (diff > 0) & (diff < gap)
        if gap <= 1e-12 or not ok.any():
            break
        cost = np.where(ok, np.abs(gap - 2 * diff), np.inf)
        i, j = np.unravel_index(np.argmin(cost), ok.shape)
        rank_of[eh[i]], rank_of[el[j]] = lo, hi
        swaps.append((int(eh[i]), int(el[j])))
    return swaps


def _order(swaps: list) -> list:
    pos = list(range(R * PER))
    for a, b in swaps:
        pos[a], pos[b] = pos[b], pos[a]
    return np.argsort(pos).tolist()
