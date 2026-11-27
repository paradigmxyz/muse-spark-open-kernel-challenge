from __future__ import annotations
import logging
from typing import List, Optional, Sequence, Tuple
import torch
import torch.distributed as dist
from torch import nn
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
logger = logging.getLogger(__name__)
_HISTORY_DECAY = 0.5
_MIN_LAYER_GAIN = 0.05
_MIN_SWAP_GAIN = 0.0025
def per_expert_tensors(module: nn.Module, num_local_experts: int) -> List[torch.Tensor]:
    candidates = [*module._parameters.values(), *module._buffers.values(),
        *(v for v in vars(module).values() if isinstance(v, torch.Tensor))]
    tensors, storages = [], {}
    for tensor in candidates:
        if tensor is None or tensor.dim() == 0 or tensor.shape[0] != num_local_experts:
            continue
        if not tensor.is_contiguous():
            raise ValueError("per-expert tensors must be contiguous to be moved")
        storage = tensor.untyped_storage().data_ptr()
        layout = (tensor.data_ptr(), tensor.stride(0) * tensor.element_size())
        if storage in storages:
            if storages[storage] != layout:
                raise ValueError("per-expert tensors overlap with different layouts")
            continue
        storages[storage] = layout
        tensors.append(tensor.data)
    return tensors
def schedule_exchange_rounds(moves: Sequence[Tuple[int, int]], num_ranks: int) -> List[List[int]]:
    out_degree, in_degree = [0] * num_ranks, [0] * num_ranks
    for src, dst in moves:
        assert src != dst
        out_degree[src] += 1
        in_degree[dst] += 1
    assert out_degree == in_degree, "every rank must keep its expert count"
    num_rounds = max(out_degree, default=0)
    edges = list(moves) + [(rank, rank) for rank in range(num_ranks) for _ in range(num_rounds - out_degree[rank])]
    color = [-1] * len(edges)
    at = [[{} for _ in range(num_ranks)] for _ in range(2)]
    def set_color(edge: int, value: int) -> None:
        color[edge] = value
        at[0][edges[edge][0]][value] = edge
        at[1][edges[edge][1]][value] = edge
    for edge, (src, dst) in enumerate(edges):
        a = next(c for c in range(num_rounds) if c not in at[0][src])
        b = next(c for c in range(num_rounds) if c not in at[1][dst])
        if a in at[1][dst]:
            path, side, rank, want = [], 1, dst, a
            while want in at[side][rank]:
                path.append(at[side][rank][want])
                rank = edges[path[-1]][side ^ 1]
                side, want = side ^ 1, b if want == a else a
            for e in path:
                del at[0][edges[e][0]][color[e]], at[1][edges[e][1]][color[e]]
            for e in path:
                set_color(e, b if color[e] == a else a)
        set_color(edge, a)
    rounds = [[] for _ in range(num_rounds)]
    for move in range(len(moves)):
        rounds[color[move]].append(move)
    return rounds
def swap_toward_balance(load: torch.Tensor, current: torch.Tensor, num_ranks: int, *, max_swaps: int) -> torch.Tensor:
    ranks = current.clone()
    min_gain = _MIN_SWAP_GAIN * load.sum() / num_ranks
    for _ in range(max_swaps):
        rank_loads = _rank_loads(load, ranks, num_ranks)
        busiest = int(rank_loads.argmax())
        mine = (ranks == busiest).nonzero().view(-1)
        theirs = (ranks != busiest).nonzero().view(-1)
        shift = load[mine].unsqueeze(1) - load[theirs].unsqueeze(0)
        their_loads = rank_loads[ranks[theirs]].unsqueeze(0)
        new_max = torch.maximum(rank_loads[busiest] - shift, their_loads + shift)
        new_max[(shift <= 0) | (their_loads + shift >= rank_loads[busiest])] = float("inf")
        best = int(new_max.argmin())
        if not rank_loads[busiest] - new_max.view(-1)[best] > min_gain:
            break
        i, j = divmod(best, theirs.numel())
        ranks[mine[i]], ranks[theirs[j]] = ranks[theirs[j]].item(), busiest
    return ranks
def _rank_loads(load: torch.Tensor, ranks: torch.Tensor, num_ranks: int) -> torch.Tensor:
    return torch.zeros(num_ranks, dtype=load.dtype, device=load.device).index_add_(0, ranks, load)
class InplaceExpertRebalancer:
    def __init__(self, *, experts_of_layer: dict, num_layers: int, num_experts: int, ep_rank: int, ep_size: int,
            cpu_group, pynccl_comm, device: torch.device, first_rebalance_tokens: int):
        assert num_experts % ep_size == 0
        self._experts_of_layer = dict(experts_of_layer)
        self._num_experts = num_experts
        self._num_local = num_experts // ep_size
        self._ep_rank = ep_rank
        self._ep_size = ep_size
        self._cpu_group = cpu_group
        self._comm = pynccl_comm
        self._device = device
        identity = torch.arange(num_experts, dtype=torch.int32, device="cpu").repeat(num_layers, 1)
        self.logical_to_physical = identity.to(device, copy=True)
        self.physical_to_logical = identity.to(device, copy=True)
        self._physical_to_logical_cpu = identity.to(torch.int64)
        self._pair_counts = torch.zeros(num_layers, num_experts + 1, dtype=torch.int32, device=device)
        self._one = torch.ones(1, dtype=torch.int32, device=device)
        self._counts_are_stale = False
        self._load = torch.zeros(num_layers, num_experts, dtype=torch.float64, device="cpu")
        self._counting = False
        self._first_rebalance_tokens = first_rebalance_tokens
        self._interval = first_rebalance_tokens
        self._tokens_until_rebalance = first_rebalance_tokens
        self.num_moved_experts = 0
        self._connect_peers()
    def restart(self) -> None:
        self._counts_are_stale = True
        self._load = torch.zeros_like(self._load)
        self._interval = self._tokens_until_rebalance = self._first_rebalance_tokens
    def begin_forward(self, *, is_prefill: bool, num_tokens: int) -> None:
        if not is_prefill:
            return
        if self._counts_are_stale:
            self._pair_counts.zero_()
            self._counts_are_stale = False
        if self._tokens_until_rebalance <= 0:
            self._interval *= 2
            self._tokens_until_rebalance = self._interval
            self.rebalance()
        self._tokens_until_rebalance -= num_tokens
    def set_counting(self, enabled: bool) -> None:
        self._counting = enabled
    def record(self, layer_id: int, physical_topk_ids: torch.Tensor, *, replicated: bool) -> None:
        if not self._counting or (replicated and self._ep_rank != 0):
            return
        if get_is_capture_mode():
            self._counts_are_stale = True
        ids = physical_topk_ids.reshape(-1)
        self._pair_counts[layer_id].index_add_(0, ids + 1, self._one.expand(ids.numel()))
    def to_logical(self, layer_id: int, physical_topk_ids: torch.Tensor) -> torch.Tensor:
        ids = physical_topk_ids.reshape(-1)
        return self.physical_to_logical[layer_id].index_select(0, ids).view(physical_topk_ids.shape)
    @torch.no_grad()
    def rebalance(self) -> None:
        counts = self._pair_counts.cpu().to(torch.int64)
        self._pair_counts.zero_()
        dist.all_reduce(counts, group=self._cpu_group)
        physical = counts[:, 1:].to(torch.float64)
        logical = torch.zeros_like(physical)
        window = logical.scatter_add_(1, self._physical_to_logical_cpu, physical)
        current = self._physical_to_logical_cpu.argsort(dim=1) // self._num_local
        layers = sorted(self._experts_of_layer)
        self._load = self._load * _HISTORY_DECAY + window
        planned = current.clone()
        moved = 0
        for layer_id in layers:
            ranks = self._plan(layer_id, current[layer_id])
            if ranks is not None:
                planned[layer_id] = ranks
                moved += self._move_layer(layer_id, ranks)
        self.num_moved_experts += moved
        if self._ep_rank == 0:
            logger.info(
                "Expert rebalance: window max/mean rank load %.3f, planned %.3f on the "
                "decayed history; moved %d experts.",
                self._imbalance(window, current, layers),
                self._imbalance(self._load, planned, layers),
                moved,
            )
    def _imbalance(self, load: torch.Tensor, ranks: torch.Tensor, layers: List[int]) -> float:
        busiest = total = 0.0
        for layer_id in layers:
            busiest += _rank_loads(load[layer_id], ranks[layer_id], self._ep_size).max().item()
            total += load[layer_id].sum().item() / self._ep_size
        return busiest / total if total > 0 else 1.0
    def _plan(self, layer_id: int, current: torch.Tensor) -> Optional[torch.Tensor]:
        load = self._load[layer_id]
        if load.sum() <= 0:
            return None
        ranks = swap_toward_balance(load, current, self._ep_size, max_swaps=2 * self._num_local)
        current_max = _rank_loads(load, current, self._ep_size).max()
        planned_max = _rank_loads(load, ranks, self._ep_size).max()
        if current_max - planned_max < _MIN_LAYER_GAIN * load.sum() / self._ep_size:
            return None
        return ranks
    def _move_layer(self, layer_id: int, ranks: torch.Tensor) -> int:
        n = self._num_local
        physical_of = self._physical_to_logical_cpu[layer_id].argsort().tolist()
        moved = [e for e in range(self._num_experts) if physical_of[e] // n != ranks[e]]
        rounds = schedule_exchange_rounds([(physical_of[e] // n, int(ranks[e])) for e in moved], self._ep_size)
        tensors = per_expert_tensors(self._experts_of_layer[layer_id], n)
        sizes = [t[0].numel() * t.element_size() for t in tensors]
        staging = torch.empty(sum(sizes), dtype=torch.uint8, device=self._device).split(sizes)
        for round_moves in rounds:
            sent = {physical_of[moved[m]] // n: moved[m] for m in round_moves}
            received = {int(ranks[moved[m]]): moved[m] for m in round_moves}
            if self._ep_rank in sent:
                out = sent[self._ep_rank]
                slot = physical_of[out] - self._ep_rank * n
                slots = [t[slot : slot + 1].view(torch.uint8).view(-1) for t in tensors]
                src = physical_of[received[self._ep_rank]] // n
                self._send_recv(slots, staging, dst=int(ranks[out]), src=src)
                for tensor, buffer in zip(slots, staging):
                    tensor.copy_(buffer)
            landed = {received[rank]: physical_of[out] for rank, out in sent.items()}
            for logical, physical in landed.items():
                physical_of[logical] = physical
        logical_to_physical = torch.tensor(physical_of, dtype=torch.int64, device="cpu")
        physical_to_logical = logical_to_physical.argsort()
        self._physical_to_logical_cpu[layer_id] = physical_to_logical
        self.logical_to_physical[layer_id].copy_(logical_to_physical)
        self.physical_to_logical[layer_id].copy_(physical_to_logical)
        return len(moved)
    def _send_recv(self, sends: Sequence[torch.Tensor], recvs: Sequence[torch.Tensor], *, dst: int, src: int) -> None:
        with self._comm.change_state(enable=True):
            self._comm.group_start()
            for tensor in sends:
                self._comm.send(tensor, dst)
            for buffer in recvs:
                self._comm.recv(buffer, src)
            self._comm.group_end()
    def _connect_peers(self) -> None:
        send = torch.zeros(1 << 20, dtype=torch.uint8, device=self._device)
        recv = torch.empty_like(send)
        for shift in range(1, self._ep_size):
            dst, src = (self._ep_rank + shift) % self._ep_size, (self._ep_rank - shift) % self._ep_size
            self._send_recv([send], [recv], dst=dst, src=src)
