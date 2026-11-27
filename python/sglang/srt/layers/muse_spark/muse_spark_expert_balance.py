"""Online expert placement for Muse Spark EP (EP == TP, replicated routing): every rank counts the same prefill expert
loads (rank 0's broadcast) and at token milestones applies the same peak-lowering swaps per layer, rewriting the expert
map in place (captured CUDA graphs stay valid); with copies, ranks also hold copies of other ranks' experts.
"""

from __future__ import annotations

import logging
import time
from typing import Callable, Optional, Sequence

import numpy as np
import torch

logger = logging.getLogger(__name__)

# Prefill tokens after which a rebalance runs.
DEFAULT_MILESTONES = (64 * 1024, 256 * 1024, 1024 * 1024, 4096 * 1024)
# Incoming experts per rank and layer (NVFP4 ~28 MB each); larger BF16 experts (~101 MB) swap as many as staging holds.
MAX_SWAPS_PER_LAYER = 8
# A swap must lower the layer's peak rank load by at least this share of the mean load.
MIN_GAIN = 0.01
# A chunk of plan_chunk_swaps: one prefill forward, or short ones together up to this many tokens.
CHUNK_TOKENS = 8192


def plan_swaps(load: np.ndarray, owner: np.ndarray, world_size: int, max_swaps: int) -> np.ndarray:
    """Return a new expert -> rank assignment reached by peak-lowering swaps."""
    owner = owner.copy()
    rank_load = np.bincount(owner, weights=load, minlength=world_size)
    min_gain = MIN_GAIN * rank_load.mean()
    for _ in range(max_swaps):
        hot = int(np.argmax(rank_load))
        hot_experts = np.flatnonzero(owner == hot)
        best = None
        for cold in range(world_size):
            if cold == hot:
                continue
            cold_experts = np.flatnonzero(owner == cold)
            # Moving expert a off the hot rank and expert b onto it shifts load[a] - load[b].
            shift = load[hot_experts][:, None] - load[cold_experts][None, :]
            peak = np.maximum(rank_load[hot] - shift, rank_load[cold] + shift)
            i, j = np.unravel_index(int(np.argmin(peak)), peak.shape)
            if best is None or peak[i, j] < best[0]:
                best = (peak[i, j], hot_experts[i], cold_experts[j], cold)
        if best is None or best[0] > rank_load[hot] - min_gain:
            break
        _, a, b, cold = best
        owner[a], owner[b] = cold, hot
        rank_load[hot] -= load[a] - load[b]
        rank_load[cold] += load[a] - load[b]
    return owner


def plan_chunk_swaps(cnt: np.ndarray, owner: np.ndarray, world_size: int, max_swaps: int) -> np.ndarray:
    """plan_swaps minimizing the sum over chunks (rows of cnt) of each chunk's busiest rank load; ties: lowest ids."""
    owner = owner.copy()
    loads = cnt @ np.eye(world_size, dtype=np.int64)[owner]
    cnt2 = 2 * cnt.astype(np.int32)
    ranks = np.arange(world_size)
    others = (ranks != ranks[:, None, None]) & (ranks != ranks[None, :, None])
    pairs = [(r, s) for r in ranks for s in ranks[r + 1 :]]
    min_gain = 2 * MIN_GAIN * loads.sum() / world_size  # doubled loads below
    for _ in range(max_swaps):
        peak = loads.max(1)
        rest = np.where(others, loads[:, None, None, :], -1).max(-1)
        # A swap between ranks r and s leaves each chunk's peak >= max(rest, their mean).
        bound = (2 * peak[:, None, None] - np.maximum(2 * rest, loads[:, :, None] + loads[:, None, :])).sum(0)
        best = (-min_gain,)
        for r, s in sorted(pairs, key=lambda p: -bound[p]):
            if bound[r, s] < -best[0]:
                break
            a, b = np.flatnonzero(owner == r), np.flatnonzero(owner == s)
            x, y = loads[:, r], loads[:, s]
            # 2 max(x - d, y + d) = x + y + |2d - x + y| for the swap's shift d = cnt[a] - cnt[b].
            t = np.abs((cnt2[:, a] - (x - y).astype(np.int32)[:, None])[:, :, None] - cnt2[:, None, b])
            v = np.maximum(t, (2 * rest[:, r, s] - x - y).astype(np.int32)[:, None, None]).sum(0)
            gain = 2 * peak.sum() - (x + y).sum() - v.min()
            if gain >= -best[0]:
                ties = np.argwhere(v == v.min())
                best = min(best, min((-gain, *sorted((a[i], b[j]))) for i, j in ties))
        if len(best) == 1:
            break
        _, a, b = best
        d = cnt[:, a] - cnt[:, b]
        loads[:, owner[a]] -= d
        loads[:, owner[b]] += d
        owner[a], owner[b] = owner[b], owner[a]
    return owner


def plan_copies(cnt: torch.Tensor, owner: torch.Tensor, world_size: int, copies: int) -> torch.Tensor:
    """Greedy (expert, rank) copies by plan_chunk_swaps' objective: [layers, chunks, experts] -> [layers, steps, 2]."""
    c = cnt.double()
    n, k, e = c.shape
    hot = torch.nn.functional.one_hot(owner, world_size)
    loads = c @ hot.double()
    ranks = torch.arange(world_size, device=c.device)
    others = (ranks != ranks[:, None, None]) & (ranks != ranks[None, :, None])
    own = owner[:, None, :, None].expand(n, k, e, world_size)
    taken, rows, out = hot.bool(), torch.arange(n, device=c.device), []
    free = torch.full((n, world_size), copies, device=c.device)
    for _ in range(world_size * copies):
        lq = loads.gather(2, own[..., 0])
        x = ((lq[..., None] - loads[:, :, None]) / 2).clamp(min=0).minimum(c[..., None])  # [layer, chunk, expert, rank]
        rest = torch.where(others, loads[:, :, None, None], -torch.inf).amax(-1).gather(2, own)  # busiest other rank
        peak = torch.maximum(rest, torch.maximum(lq[..., None] - x, loads[:, :, None] + x)).sum(1)
        i = peak.masked_fill_(taken | (free == 0)[:, None], torch.inf).view(n, -1).argmin(1)
        i, r = i // world_size, i % world_size
        x = x[rows, :, i, r]
        loads[rows, :, owner[rows, i]] -= x
        loads[rows, :, r] += x
        free[rows, r] -= 1
        taken[rows, i] = True
        out.append(torch.stack([i, r], 1))
    return torch.stack(out, 1)


class MuseExpertBalancer:
    def __init__(self, experts: Sequence[torch.nn.Module], *, num_experts: int, num_local_experts: int, tp_group,
                 device: torch.device, copies: int, copy_rows: Sequence[bool],
                 scratch: Callable[[], Optional[torch.Tensor]]):
        self._experts = list(experts)
        self._num_local = num_local_experts
        self._rank = tp_group.rank_in_group
        self._world_size = world_size = tp_group.world_size
        # pynccl: a first collective on the torch process group would allocate GBs of NCCL buffers.
        self._comm, self._group = tp_group.pynccl_comm, tp_group.device_group
        # scratch(): symmetric bytes idle between forwards for the moves' staging, or None.
        self._scratch = scratch
        self._milestones = list(DEFAULT_MILESTONES)
        self._prefill_tokens = 0
        self._counting = False
        # Counts are int64 so they stay exact over long runs.
        self.counts = torch.zeros((len(self._experts), num_experts), dtype=torch.int64, device=device)
        self._forward = torch.zeros_like(self.counts)
        # The last 32 chunks' counts once half are filled, else cumulative.
        self._chunks = torch.zeros((32, *self.counts.shape), dtype=torch.int32, device=device)
        self._num_chunks = self._chunk_tokens = 0
        self._token_index = torch.arange(1 << 16, dtype=torch.int32, device=device)
        contiguous = np.repeat(np.arange(world_size), num_local_experts)
        self._owner = np.tile(contiguous, (len(self._experts), 1))
        self._slot = np.tile(np.tile(np.arange(num_local_experts), world_size), (len(self._experts), 1))
        # _copy -1: no copy. The MoE's split solves <= 32 copies per layer in one warp, <= 64 slots.
        self._copies = copies = min(copies, 32 // world_size, 64 - num_local_experts)
        # copy_rows: per layer, whether its MoE runs copies (copy slots after the local experts); the others only swap.
        self._holds_copies = [bool(holds) and copies > 0 for holds in copy_rows]
        self._copy = np.full((len(self._experts), world_size, copies), -1)
        self.copy_table = torch.tensor(
            np.stack([self._copy_row(r) for r in range(len(self._experts))]), dtype=torch.int32, device=device)
        self.copy_map = torch.stack([e._expert_map for e in self._experts]).to(device)
        for experts, holds in zip(self._experts, self._holds_copies):
            if holds:
                experts.copy_slots = copies

    def _copy_row(self, row: int) -> np.ndarray:
        """Each expert's rank, then (expert, rank) per copy slot, rank-major."""
        ranks = np.repeat(np.arange(self._world_size), self._copies)
        return np.concatenate([self._owner[row], np.stack([self._copy[row].reshape(-1), ranks], 1).reshape(-1)])

    def copies(self, row: int, counted: bool = True):
        """muse_spark_w4a16_moe's copies for layer row: with the prefill's counts, or without (decode: _pick_copies)."""
        if self._holds_copies[row]:
            return self._forward[row] if counted else None, self.copy_table[row], self.copy_map[row], self._rank

    def record(self, row: int, topk_ids: torch.Tensor, num_valid_tokens: Optional[torch.Tensor]) -> None:
        """Count one prefill forward's routes (a shared-memory histogram, graph-capturable); padded rows excluded."""
        num_tokens = topk_ids.shape[0]
        if num_valid_tokens is not None and num_tokens <= self._token_index.numel():
            topk_ids = topk_ids.masked_fill(self._token_index[:num_tokens, None] >= num_valid_tokens, -1)
        n = self._forward.shape[1]
        self._forward[row] += torch.histc(topk_ids, bins=n, min=0, max=n)

    def on_forward_end(self, forward_batch) -> None:
        """Advance the prefill-token clock; rebalance at the next milestone (same step on every rank)."""
        mode = forward_batch.forward_mode
        if not mode.is_extend() or mode.is_target_verify() or not forward_batch.extend_num_tokens:
            return
        if not self._counting:
            # CUDA-graph warmup and capture replayed the counting on dummy tokens; start from zero.
            self._forward.zero_()
            self._counting = True
            return
        self.counts += self._forward
        self._chunks[self._num_chunks % len(self._chunks)] += self._forward
        self._chunk_tokens += forward_batch.extend_num_tokens
        if self._chunk_tokens >= CHUNK_TOKENS:
            self._num_chunks += 1
            self._chunk_tokens = 0
            self._chunks[self._num_chunks % len(self._chunks)].zero_()
        self._forward.zero_()
        self._prefill_tokens += forward_batch.extend_num_tokens
        if not self._milestones or self._prefill_tokens < self._milestones[0]:
            return
        while self._milestones and self._prefill_tokens >= self._milestones[0]:
            self._milestones.pop(0)
        self._rebalance()

    @torch.no_grad()
    def _rebalance(self) -> None:
        start = time.perf_counter()
        expert_bytes = [sum(t[0].numel() * t.element_size() for t in e.per_expert_tensors()) for e in self._experts]
        staging = self._scratch()
        # A swap brings a rank at most one expert, so a layer's arrivals fit staging (scratch or MAX_SWAPS_PER_LAYER).
        room = max(0 if staging is None else staging.numel(), MAX_SWAPS_PER_LAYER * min(expert_bytes))
        copy_rows = [row for row, holds in enumerate(self._holds_copies) if holds]
        chunked = len(self._chunks) <= 2 * self._num_chunks
        ring = counts = (self._chunks if chunked else self.counts[None]).clone()
        self._broadcast(counts, 0)
        if copy_rows and not chunked and self._num_chunks:  # copies for a per-chunk split: the chunks so far
            ring = self._chunks[: min(self._num_chunks, len(self._chunks))].clone()
            self._broadcast(ring, 0)
        loads = counts.cpu().numpy().astype(np.int64)  # [chunks, layers, experts]
        onehot = np.eye(self._world_size)
        old = self._owner.copy(), self._slot.copy()
        moves, before, after = [], 0.0, 0.0
        for row in range(len(self._experts)):
            max_swaps = min(MAX_SWAPS_PER_LAYER, room // expert_bytes[row])
            if chunked:
                new_owner = plan_chunk_swaps(loads[:, row], old[0][row], self._world_size, max_swaps)
            else:
                new_owner = plan_swaps(loads[0, row], old[0][row], self._world_size, max_swaps)
            before += (loads[:, row] @ onehot[old[0][row]]).max(1).sum()
            after += (loads[:, row] @ onehot[new_owner]).max(1).sum()
            moves.append(self._assign_slots(row, new_owner))
        if copy_rows:
            owner = torch.from_numpy(self._owner[copy_rows]).to(ring.device)
            plan = plan_copies(ring[:, copy_rows].transpose(0, 1), owner, self._world_size, self._copies).tolist()
            for row, row_plan in zip(copy_rows, plan):
                moves[row] += self._assign_copies(row, row_plan, old[0][row], old[1][row])
        self._move_experts(moves, expert_bytes, staging)
        mean = loads.sum() / self._world_size
        logger.info(
            "Muse expert rebalance at %d prefill tokens: moved %d experts; "
            "sum over layers and %d chunks of peak rank load / mean %.3f -> %.3f; %.3f s",
            self._prefill_tokens, sum(map(len, moves)), len(loads), before / max(mean, 1.0), after / max(mean, 1.0),
            time.perf_counter() - start,
        )

    def _assign_slots(self, row: int, new_owner: np.ndarray) -> list[tuple[int, int, int, int, int]]:
        """Moves (expert, src rank, src slot, dst rank, dst slot); arrivals fill freed slots in id order."""
        old_owner, slot = self._owner[row], self._slot[row]
        movers = np.flatnonzero(old_owner != new_owner)
        freed = {r: sorted(int(slot[e]) for e in movers if old_owner[e] == r) for r in range(self._world_size)}
        moves = []
        for e in movers:  # ascending expert id: identical order on every rank
            dst = int(new_owner[e])
            moves.append((int(e), int(old_owner[e]), int(slot[e]), dst, freed[dst].pop(0)))
        for e, _, _, dst, dst_slot in moves:
            self._owner[row, e] = dst
            self._slot[row, e] = dst_slot
        return moves

    def _assign_copies(self, row: int, plan, old_owner, old_slot) -> list[tuple[int, int, int, int, int]]:
        """Moves into the copy slots whose expert changed, sent from where the expert was before this rebalance."""
        old = self._copy[row].copy()
        self._copy[row] = [sorted(e for e, q in plan if q == r) for r in range(self._world_size)]
        return [(int(e), int(old_owner[e]), int(old_slot[e]), int(r), self._num_local + int(j))
                for (r, j), e in np.ndenumerate(self._copy[row]) if e != old[r, j]]

    def _broadcast(self, tensor: torch.Tensor, src: int) -> None:
        with self._comm.change_state(enable=True):
            self._comm.broadcast(tensor, src)

    def _move_experts(self, moves, expert_bytes: list[int], staging: Optional[torch.Tensor]) -> None:
        """Per layer, copies, then swaps (they refill slots copies read): old ranks write movers to new ranks."""
        import torch.distributed._symmetric_memory as symm_mem

        passes = [[[m for m in layer if (m[4] < self._num_local) == swap] for swap in (False, True)] for layer in moves]
        need = max(width * sum(m[3] == r for m in part) for layer, width in zip(passes, expert_bytes) for part in layer
                   for r in range(self._world_size))
        if not need:
            return
        if staging is None or staging.numel() < need:  # the same on every rank
            staging = symm_mem.empty(need, dtype=torch.uint8, device=self.counts.device)
        handle = symm_mem.rendezvous(staging, self._group)
        peers = {w: [handle.get_buffer(r, (staging.numel() // w, w), torch.uint8) for r in range(self._world_size)]
                 for w in set(expert_bytes)}
        for row, (experts, layer) in enumerate(zip(self._experts, passes)):
            tensors = [t.view(len(t), -1).view(torch.uint8) for t in experts.per_expert_tensors()]
            widths = [t.shape[1] for t in tensors]
            for part in filter(None, layer):
                free_rows, arrivals = [iter(peer) for peer in peers[expert_bytes[row]]], []
                handle.barrier(channel=0)  # every rank has copied the last arrivals out and is past its forward
                for _, src, src_slot, dst, dst_slot in part:
                    staged = next(free_rows[dst])
                    if src == self._rank:
                        torch.cat([t[src_slot] for t in tensors], out=staged)
                    if dst == self._rank:
                        arrivals.append((dst_slot, staged))
                handle.barrier(channel=0)  # every mover is sent, so freed slots can be overwritten
                for dst_slot, staged in arrivals:
                    for piece, t in zip(staged.split(widths), tensors):
                        t[dst_slot].copy_(piece)
            self._write_expert_map(experts, row)
        handle.barrier(channel=0)  # the staging is idle again before any rank's next forward

    def _write_expert_map(self, experts: torch.nn.Module, row: int) -> None:
        mine = self._owner[row] == self._rank
        new_map = np.full(self._owner.shape[1], -1, dtype=np.int32)
        new_map[mine] = self._slot[row][mine]
        experts._expert_map.copy_(torch.from_numpy(new_map), non_blocking=False)
        if self._holds_copies[row]:
            mine = self._copy[row, self._rank]
            new_map[mine[mine >= 0]] = self._num_local + np.flatnonzero(mine >= 0)
            self.copy_map[row].copy_(torch.from_numpy(new_map))
            self.copy_table[row].copy_(torch.from_numpy(self._copy_row(row)))
