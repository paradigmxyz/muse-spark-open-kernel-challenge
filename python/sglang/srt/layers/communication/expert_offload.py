from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence

import msgspec
import torch
import torch.distributed as dist

from sglang.kernels.ops.communication.expert_peer_copy import MAX_TENSORS, copy_lent_experts
from sglang.kernels.ops.moe.expert_offload import MAX_STAGE_SLOTS, plan_expert_loans
from sglang.srt.layers.communication.peer_maps import close_peer_maps, map_peer_tensors

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup

_COPY_RATES: dict[int, list] = {}


_STAGES: dict[tuple, list[torch.Tensor]] = {}


def _stage_tensors(templates: Sequence[torch.Tensor], slots: int) -> list[torch.Tensor]:
    key = (slots, templates[0].device, tuple((tuple(t.shape[1:]), t.dtype) for t in templates))
    if key not in _STAGES:
        _STAGES[key] = [torch.empty((slots, *t.shape[1:]), dtype=t.dtype, device=t.device) for t in templates]
    return _STAGES[key]


class LoanPlan(msgspec.Struct, frozen=True, kw_only=True):
    local_map: torch.Tensor
    dest: torch.Tensor
    stage_src: torch.Tensor


class PeerMappingUnavailable(RuntimeError):
    pass


def _local_problem(tensors: Sequence[torch.Tensor], stage_slots: int) -> Optional[str]:
    if not 0 < len(tensors) <= MAX_TENSORS:
        return f"1-{MAX_TENSORS} expert tensors, got {len(tensors)}"
    if not 0 < stage_slots <= MAX_STAGE_SLOTS:
        return f"1-{MAX_STAGE_SLOTS} stage slots, got {stage_slots}"
    if not all(t.is_contiguous() for t in tensors):
        return "expert tensors must be contiguous"
    if any(t.data_ptr() % 4 for t in tensors):
        return "expert tensors must be 4-byte aligned (the copy moves 4-byte words)"
    return None


class ExpertOffload:
    def __init__(
        self, *, tensors: Sequence[torch.Tensor], owner: Sequence[int], owner_slot: Sequence[int], group: ProcessGroup,
        stage_slots: int, job_routes: int, copy_jobs: int, unavailable: Optional[str] = None,
        replicas: Optional[torch.Tensor] = None) -> None:
        self._mapped = False
        self.world = group.size()
        self.rank = group.rank()
        peer, reason = map_peer_tensors(
            tensors, cpu_group=group, problem=unavailable or _local_problem(tensors, stage_slots))
        if peer is None:
            raise PeerMappingUnavailable(reason)
        self._mapped = True
        device = tensors[0].device
        self.num_owned = tensors[0].shape[0]
        self.stage_slots = stage_slots
        self.stages = _stage_tensors(tensors, stage_slots)
        self._peer_ptr = torch.tensor(peer, dtype=torch.int64, device=device)
        per_tensor = [t[0].numel() * t.element_size() for t in tensors]
        self._expert_bytes = torch.tensor(per_tensor, dtype=torch.int64, device=device)
        self.expert_bytes = sum(per_tensor)
        self._stage_ptrs = torch.tensor([s.data_ptr() for s in self.stages], dtype=torch.int64, device=device)
        self._owner = torch.tensor(owner, dtype=torch.int32, device=device)
        self._counts = torch.zeros(len(owner), dtype=torch.int32, device=device)
        self._owner_slot = torch.tensor(owner_slot, dtype=torch.int32, device=device)
        self._job_routes = job_routes
        self._copy_jobs = copy_jobs
        self._copy_blocks = torch.cuda.get_device_properties(device).multi_processor_count
        self._even = torch.ones(self.world, dtype=torch.int32, device=device)
        self._replicas = replicas

    def tensor_table(self) -> torch.Tensor:
        return torch.cat([self._peer_ptr, self._expert_bytes[None]])

    def set_copy_jobs(self, copy_jobs: int) -> None:
        self._copy_jobs = copy_jobs

    def close(self) -> None:
        close_peer_maps(self)

    __del__ = close

    def plan(self, topk_ids: torch.Tensor, times: Optional[torch.Tensor] = None) -> LoanPlan:
        ids = topk_ids.reshape(-1).to(torch.int32)
        plan = LoanPlan(
            local_map=torch.empty_like(self._owner), dest=torch.empty_like(self._owner),
            stage_src=torch.empty(self.stage_slots, dtype=torch.int32, device=ids.device))
        cj = self._copy_jobs
        hidden = ids.numel() >= 3 * self.stage_slots * cj * self._job_routes * self.world // 2
        if hidden:
            cj = -(-cj * 16 // self._copy_blocks)
        if times is None or not hidden or not torch.cuda.is_current_stream_capturing():
            times = self._even
        plan_expert_loans(
            ids.contiguous(), self._counts, self._owner, self._owner_slot, plan.local_map, plan.stage_src, plan.dest,
            times, num_owned=self.num_owned, rank=self.rank, world=self.world, job_routes=self._job_routes,
            copy_jobs=cj, replicas=self._replicas)
        return plan

    def copy(self, plan: LoanPlan) -> None:
        self._copy_stage(plan.stage_src, 16)

    def _copy_stage(self, stage_src: torch.Tensor, blocks: int = 0) -> None:
        copy_lent_experts(
            stage_src, self._owner, self._owner_slot, self._peer_ptr, self._expert_bytes, self._stage_ptrs,
            num_blocks=blocks or self._copy_blocks, trigger=blocks > 0)


def measured_copy_bytes_per_s(offload: ExpertOffload, *, cpu_group: ProcessGroup) -> float:
    key = id(cpu_group)
    if key not in _COPY_RATES:
        stage_src = torch.full((offload.stage_slots,), -1, dtype=torch.int32, device=offload._owner.device)
        stage_src[0] = offload._owner.tolist().index((offload.rank + 1) % offload.world)
        times = []
        for rep in range(7):
            start, end = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            start.record()
            offload._copy_stage(stage_src)
            end.record()
            end.synchronize()
            if rep >= 2:
                times.append(start.elapsed_time(end) / 1e3)
        rate = torch.DoubleTensor([offload.expert_bytes / sorted(times)[len(times) // 2], offload._copy_blocks])
        dist.all_reduce(rate, op=dist.ReduceOp.MIN, group=cpu_group)
        _COPY_RATES[key] = rate.long().tolist()
    rate, offload._copy_blocks = _COPY_RATES[key]
    return rate
