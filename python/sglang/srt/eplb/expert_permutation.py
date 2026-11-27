# Copyright 2023-2025 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""EPLB without redundant experts: a rebalance is a permutation of experts over the EP ranks, planned by swaps
(``rebalance_incremental``) and applied to the weights in place (``move_experts_in_place``: captured CUDA graphs stay
valid)."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

DEFAULT_STAGING_BYTES = 256 << 20




def _rank_cycles(
    old_rank: Sequence[int], new_rank: Sequence[int], movers: Sequence[int]
) -> List[List[int]]:
    """Split the moves (in == out degree per rank) into simple rank cycles:
    expert c[k] goes to the rank c[k + 1] leaves. Deterministic."""
    out: Dict[int, List[int]] = {}
    for e in movers:
        out.setdefault(old_rank[e], []).append(e)
    for r in out:
        out[r].reverse()
    cycles = []
    while any(out.values()):
        start = min(r for r, v in out.items() if v)
        path: List[int] = []
        pos = {start: 0}
        cur = start
        while True:
            if not out.get(cur):
                assert not path, "unbalanced moves"
                break
            e = out[cur].pop()
            path.append(e)
            nxt = new_rank[e]
            if nxt in pos:
                k = pos[nxt]
                cycles.append(path[k:])
                del path[k:]
                pos = {r: p for r, p in pos.items() if p <= k}
            else:
                pos[nxt] = len(path)
            cur = nxt
            if not path and not out.get(cur):
                break
    return cycles


def plan_slots(
    old_physical_to_logical: Sequence[int],
    new_rank_of_logical: Sequence[int],
    num_local_physical_experts: int,
) -> List[int]:
    """One layer: target rank per logical expert -> new physical_to_logical row (staying experts keep
        their slot)."""
    old = list(old_physical_to_logical)
    num_physical = len(old)
    assert sorted(old) == list(range(num_physical))
    slot_of = [0] * num_physical
    for p, e in enumerate(old):
        slot_of[e] = p
    old_rank = [slot_of[e] // num_local_physical_experts for e in range(num_physical)]
    new_rank = list(new_rank_of_logical)
    counts = np.bincount(new_rank, minlength=num_physical // num_local_physical_experts)
    assert (counts == num_local_physical_experts).all(), counts.tolist()
    movers = [e for e in sorted(range(num_physical), key=slot_of.__getitem__)
              if new_rank[e] != old_rank[e]]
    new = list(old)
    for cycle in _rank_cycles(old_rank, new_rank, movers):
        for k, e in enumerate(cycle):
            new[slot_of[cycle[(k + 1) % len(cycle)]]] = e
    return new




class P2PTransport:
    """Batched point-to-point exchanges in group-local ranks, over the group's PyNccl
    communicator or torch.distributed."""

    def __init__(self, group_coordinator):
        self._pynccl = getattr(group_coordinator, "pynccl_comm", None)
        self._process_group = group_coordinator.device_group
        self._rank_to_global = list(group_coordinator.ranks)

    def exchange(self, ops: List[Tuple[str, torch.Tensor, int]]) -> None:
        if not ops:
            return
        if self._pynccl is not None:
            with self._pynccl.change_state(enable=True):
                self._pynccl.group_start()
                try:
                    for kind, tensor, peer in ops:
                        if kind == "send":
                            self._pynccl.send(tensor, peer)
                        else:
                            self._pynccl.recv(tensor, peer)
                finally:
                    self._pynccl.group_end()
            return
        p2p = [
            torch.distributed.P2POp(
                torch.distributed.isend if kind == "send" else torch.distributed.irecv,
                tensor,
                self._rank_to_global[peer],
                group=self._process_group,
            )
            for kind, tensor, peer in ops
        ]
        for req in torch.distributed.batch_isend_irecv(p2p):
            req.wait()


def _slot_cycles(old_row: Sequence[int], new_row: Sequence[int]) -> List[List[int]]:
    """Cycles of the slot permutation: content of slot c[k] moves to c[k + 1]."""
    slot_of = {e: p for p, e in enumerate(old_row)}
    dest = {slot_of[e]: p for p, e in enumerate(new_row) if old_row[p] != e}
    seen, cycles = set(), []
    for start in sorted(dest):
        if start in seen:
            continue
        cycle, p = [], start
        while p not in seen:
            seen.add(p)
            cycle.append(p)
            p = dest[p]
        cycles.append(cycle)
    return cycles


def plan_rounds(
    old_row: Sequence[int],
    new_row: Sequence[int],
    num_local_physical_experts: int,
    staging_slots: int,
) -> List[List[Tuple[int, int]]]:
    """Rounds of (src_slot, dst_slot) moves: whole slot cycles, at most
    ``staging_slots`` arrivals per rank per round. Identical on every rank."""
    rounds: List[List[Tuple[int, int]]] = []
    used: List[Dict[int, int]] = []
    for cycle in _slot_cycles(old_row, new_row):
        transfers = [(cycle[k], cycle[(k + 1) % len(cycle)]) for k in range(len(cycle))]
        need: Dict[int, int] = {}
        for _, dst in transfers:
            r = dst // num_local_physical_experts
            need[r] = need.get(r, 0) + 1
        for i, u in enumerate(used):
            if all(u.get(r, 0) + n <= staging_slots for r, n in need.items()):
                rounds[i].extend(transfers)
                for r, n in need.items():
                    u[r] = u.get(r, 0) + n
                break
        else:
            rounds.append(list(transfers))
            used.append(dict(need))
    return rounds


@torch.no_grad()
def move_experts_in_place(
    tensors: List[torch.Tensor],
    old_row: Sequence[int],
    new_row: Sequence[int],
    *,
    num_local_physical_experts: int,
    rank: int,
    transport: P2PTransport,
    staging: Optional[List[torch.Tensor]] = None,
) -> None:
    """Permute one layer's [num_local, ...] expert tensors in place so local slot
    j holds physical slot rank * num_local + j of ``new_row``. Collective."""
    nl = num_local_physical_experts
    assert all(t.shape[0] == nl for t in tensors), [tuple(t.shape) for t in tensors]
    expert_bytes = sum(t[0].numel() * t.element_size() for t in tensors)
    if staging is None:
        slots = max(1, min(nl, DEFAULT_STAGING_BYTES // max(1, expert_bytes)))
    else:
        slots = min(s.shape[0] for s in staging)
    rounds = plan_rounds(old_row, new_row, nl, slots)
    if not rounds:
        return
    lo = rank * nl
    for transfers in rounds:
        n_in = sum(1 for _, dst in transfers if dst // nl == rank)
        if staging is None or n_in > slots:
            buffers = [torch.empty((max(1, n_in), *t.shape[1:]), dtype=t.dtype, device=t.device) for t in tensors]
        else:
            buffers = staging
        ops, landings, k = [], [], 0
        for src, dst in transfers:
            src_rank, dst_rank = src // nl, dst // nl
            if dst_rank == rank:
                if src_rank == rank:
                    for t, b in zip(tensors, buffers):
                        b[k].copy_(t[src - lo])
                else:
                    ops += [("recv", b[k], src_rank) for b in buffers]
                landings.append((k, dst - lo))
                k += 1
            elif src_rank == rank:
                ops += [("send", t[src - lo], dst_rank) for t in tensors]
        transport.exchange(ops)
        for k, j in landings:
            for t, b in zip(tensors, buffers):
                t[j].copy_(b[k])


def carve_staging(
    raw: torch.Tensor, tensors: List[torch.Tensor], slots: int
) -> Optional[List[torch.Tensor]]:
    """[slots, *t.shape[1:]] staging views of the flat uint8 ``raw`` for each
    tensor, or None if they do not fit."""
    out, offset = [], 0
    for t in tensors:
        n = slots * t[0].numel() * t.element_size()
        offset = (offset + 255) // 256 * 256
        if offset + n > raw.numel():
            return None
        out.append(raw[offset : offset + n].view(t.dtype).view(slots, *t.shape[1:]))
        offset += n
    return out


def staging_slots_for(tensors: List[torch.Tensor], staging_bytes: int) -> int:
    expert_bytes = sum(t[0].numel() * t.element_size() + 256 for t in tensors)
    return max(1, min(tensors[0].shape[0], staging_bytes // expert_bytes))



MIN_SWAP_GAIN = 0.01
MAX_SWAPS_PER_LAYER = 48
MIN_LAYER_GAIN = 0.04


def rebalance_layer_incremental(
    weight: np.ndarray,
    rank_of: np.ndarray,
    num_gpus: int,
) -> np.ndarray:
    """Swap experts between the busiest rank and another while the best swap
    lowers that pair's maximum by >= MIN_SWAP_GAIN x mean; keep the old placement
    if the layer's busiest rank drops by < MIN_LAYER_GAIN x mean."""
    w = weight.astype(np.float64)
    start, rank_of = rank_of, rank_of.copy()
    mean = w.sum() / num_gpus
    if mean <= 0:
        return rank_of
    loads = np.bincount(rank_of, weights=w, minlength=num_gpus)
    if loads.max() - mean < MIN_LAYER_GAIN * mean * (1 - 1e-6):
        return start
    for _ in range(MAX_SWAPS_PER_LAYER):
        h = int(np.argmax(loads))
        on_h = np.flatnonzero(rank_of == h)
        off_h = np.flatnonzero(rank_of != h)
        delta = w[on_h][:, None] - w[off_h][None, :]
        new_h = loads[h] - delta
        new_j = loads[rank_of[off_h]][None, :] + delta
        pair_max = np.maximum(new_h, new_j)
        pair_max = np.where(delta > 0, pair_max, np.inf)
        i, j = np.unravel_index(int(np.argmin(pair_max)), pair_max.shape)
        if loads[h] - pair_max[i, j] < MIN_SWAP_GAIN * mean:
            break
        a, b = on_h[i], off_h[j]
        rb = rank_of[b]
        loads[h] -= delta[i, j]
        loads[rb] += delta[i, j]
        rank_of[a], rank_of[b] = rb, h
    before = np.bincount(start, weights=w, minlength=num_gpus).max()
    if before - loads.max() < MIN_LAYER_GAIN * mean:
        return start
    return rank_of


def rebalance_incremental(
    tokens_per_expert: torch.Tensor,
    previous_physical_to_logical_map: torch.Tensor,
    num_gpus: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Incremental EPLB without redundant experts: tokens_per_expert [(X,) layers,
    logical], previous map [layers, physical == logical] -> (p2l, l2p [.., 1], count)."""
    weight = tokens_per_expert
    if weight.dim() == 3:
        weight = weight.sum(dim=0)
    weight = weight.float().cpu().numpy()
    prev = previous_physical_to_logical_map.cpu()
    num_layers, num_physical = prev.shape
    assert weight.shape == (num_layers, num_physical), (weight.shape, prev.shape)
    nl = num_physical // num_gpus
    rows = []
    for layer in range(num_layers):
        old_row = prev[layer].tolist()
        rank_of = np.empty(num_physical, dtype=np.int64)
        rank_of[np.asarray(old_row)] = np.arange(num_physical) // nl
        new_rank = rebalance_layer_incremental(weight[layer], rank_of, num_gpus)
        rows.append(plan_slots(old_row, new_rank.tolist(), nl))
    p2l = torch.tensor(rows, dtype=torch.int64)
    l2p = torch.empty_like(p2l)
    l2p.scatter_(1, p2l, torch.arange(num_physical, dtype=torch.int64).expand(num_layers, -1))
    return p2l, l2p.unsqueeze(-1), torch.ones_like(p2l)
