# SPDX-License-Identifier: Apache-2.0
"""Expert swaps between EP ranks on Muse Spark's SP prefill with the Hopper K256 bank."""

from __future__ import annotations

import ctypes
import logging
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

from sglang.kernels.ops.moe import muse_spark_expert_swap as kernels
from sglang.srt.environ import envs
from sglang.srt.layers import layernorm_sp
from sglang.srt.runtime_context import get_flags, get_parallel

if TYPE_CHECKING:
    from sglang.srt.models.muse_spark import MuseSpark1xMoE

logger = logging.getLogger(__name__)

MIN_TOKENS = 4096
SWAP_COST_PAIRS = 640
_SLOT_PARAMS = (
    "gate_up_proj_weight_scale_2",
    "down_proj_weight_scale_2",
    "gate_up_proj_input_scale",
    "down_proj_input_scale",
)


def max_swaps() -> int:
    return max(0, min(kernels.MAX_SWAPS, envs.SGLANG_MUSE_SPARK_SP_EXPERT_SWAPS.get()))


def swaps_possible(moe: MuseSpark1xMoE) -> bool:
    return (
        max_swaps() > 0
        and layernorm_sp.layernorm_sp_enabled()
        and 1 < moe.ep_size == moe.tp_size
        and moe.moe_tp_size == 1
        and not moe.use_megamoe
        and getattr(moe.experts, "fp4_bank_enabled", False)
        and not get_flags().moe.in_speculative_scope
    )


def attach(moe_layers: List[MuseSpark1xMoE]) -> None:
    layers = [m for m in moe_layers if m.sp_dispatcher is None and swaps_possible(m)]
    for moe in layers:
        if moe.logical_to_physical is None:
            moe.logical_to_physical = torch.arange(moe.num_experts, dtype=torch.int32)
            moe.physical_to_logical = torch.arange(moe.num_experts, dtype=torch.int32)
    swap = MuseSparkExpertSwap(layers, swaps=max_swaps()) if layers else None
    for moe in layers:
        moe.expert_swap = swap


def _slot_tensors(moe: MuseSpark1xMoE) -> Optional[List[torch.Tensor]]:
    experts, slots = moe.experts, moe.num_local_experts
    bank = getattr(experts, "fp4_bank", None)
    if bank is None or getattr(moe, "logical_to_physical", None) is None:
        return None
    tensors = [bank.w13, bank.w2, bank.gs13, bank.gs2]
    tensors += [getattr(experts, n).data for n in _SLOT_PARAMS if hasattr(experts, n)]
    ok = all(
        t.shape[0] == slots and t.is_contiguous() and t.nbytes % (4 * slots) == 0
        for t in tensors
    )
    return tensors if ok and all(t.device == bank.w13.device for t in tensors) else None


def _region_size(moe: MuseSpark1xMoE) -> int:
    tensors = _slot_tensors(moe) or []
    size = sum(-(-t.nbytes // moe.num_local_experts // 16) * 16 for t in tensors)
    return -(-size // 256) * 256


def _agree(values: List[int], group) -> List[int]:
    agreed = torch.tensor(values, dtype=torch.int64)
    dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=group)
    return agreed.tolist()


def share_buffer(size: int, group) -> Tuple[Optional[int], List[int], Optional[str]]:
    from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

    lib = CudaRTLibrary()
    rank, world = dist.get_rank(group=group), dist.get_world_size(group=group)
    own = handle = reason = None
    try:
        own = lib.cudaMalloc(size)
        lib.cudaMemset(own, 0, size)
        lib.cudaDeviceSynchronize()
        handle = lib.cudaIpcGetMemHandle(own)
    except Exception as error:
        reason = f"{type(error).__name__}: {error}"
    handles = [None] * world
    dist.all_gather_object(handles, handle, group=group)
    pointers = []
    if reason is None and any(h is None for h in handles):
        reason = "another rank has no buffer"
    if reason is None:
        try:
            pointers = [
                own.value if r == rank else lib.cudaIpcOpenMemHandle(h).value
                for r, h in enumerate(handles)
            ]
        except Exception as error:
            reason = f"{type(error).__name__}: {error}"
    if _agree([int(reason is None)], group)[0]:
        return own.value, pointers, None
    if own is not None and own.value:
        lib.cudaFree(own)
    return None, [], reason or "another rank cannot map the buffers"


class MuseSparkExpertSwap:
    def __init__(self, moe_layers: List[MuseSpark1xMoE], *, swaps: int) -> None:
        self.moe_layers, self.swaps = moe_layers, swaps
        self.built = self.warned = False
        self.segments: Dict[int, torch.Tensor] = {}

    def install(self, *, buffers, rank: int, region_bytes: int, blocks: int) -> None:
        device = buffers.device
        self.buffers, self.rank, self.blocks = buffers, rank, blocks
        self.region_bytes = region_bytes
        self.counts = torch.zeros(256, dtype=torch.int32, device=device)
        self.done = torch.zeros(1, dtype=torch.int32, device=device)
        self.plan = torch.zeros(kernels.PLAN_INTS, dtype=torch.int32, device=device)
        for moe in self.moe_layers:
            if (tensors := _slot_tensors(moe)) is not None:
                table = [[t.data_ptr(), t.nbytes // moe.num_local_experts] for t in tensors]
                self.segments[moe.layer_idx] = torch.tensor(table, device=device)
        self.built = True

    def build(self) -> None:
        self.built = True
        group = get_parallel().tp_group
        cpu_group = group.cpu_group
        device = torch.device("cuda", torch.cuda.current_device())
        blocks = torch.cuda.get_device_properties(device).multi_processor_count
        sizes = {_region_size(moe) for moe in self.moe_layers} - {0}
        region = max(sizes, default=0)
        reason = None
        if len(sizes) != 1 or group.world_size != 8:
            reason = "no common bank slot, or TP is not 8 ranks"
        elif group.rank_in_group != self.moe_layers[0].ep_rank:
            reason = "EP ranks are not the TP ranks"
        else:
            try:
                kernels.jit_module()
            except Exception as error:
                reason = f"{type(error).__name__}: {error}"
        layout = [blocks, region, self.swaps]
        ready = [int(reason is None)]
        ready += [int(_slot_tensors(moe) is not None) for moe in self.moe_layers]
        agreed = _agree(ready + layout + [-v for v in layout], cpu_group)
        lows, highs = agreed[len(ready) :][:3], agreed[len(ready) :][3:]
        if agreed[0] and lows != [-v for v in highs]:
            agreed[0], reason = 0, "ranks differ in SM count or bank slot"
        own = None
        if agreed[0]:
            size = kernels.flag_bytes(blocks) + self.swaps * region
            own, pointers, reason = share_buffer(size, cpu_group)
            agreed[0] = int(own is not None)
        if agreed[0]:
            try:
                self.moe_layers = [m for m, ok in zip(self.moe_layers, agreed[1:]) if ok]
                buffers = torch.tensor(pointers, dtype=torch.int64, device=device)
                self.install(
                    buffers=buffers, rank=group.rank_in_group, region_bytes=region, blocks=blocks
                )
                probe = self._probe(device, world=group.world_size)
            except Exception as error:
                reason = f"{type(error).__name__}: {error}"
            agreed[0] = _agree([int(reason is None)], cpu_group)[0]
        if agreed[0]:
            try:
                reason = self._run_probe(*probe)
            except Exception as error:
                reason = f"{type(error).__name__}: {error}"
            agreed[0] = _agree([int(reason is None)], cpu_group)[0]
        if not agreed[0]:
            self.segments.clear()
            if own is not None:
                from sglang.srt.distributed.device_communicators.cuda_wrapper import (
                    CudaRTLibrary,
                )

                CudaRTLibrary().cudaFree(ctypes.c_void_p(own))
            logger.warning("Muse expert swaps off: %s", reason or "another rank cannot")
            return
        self.own = own
        logger.info(
            "Muse expert swaps: up to %d a layer and pass on %d layers, %.1f MB buffer",
            self.swaps,
            len(self.segments),
            (kernels.flag_bytes(blocks) + self.swaps * region) / 1e6,
        )

    def _probe(self, device: torch.device, *, world: int) -> tuple:
        ids = torch.full((1, 8), -1, dtype=torch.int32, device=device)
        identity = torch.arange(256, dtype=torch.int32, device=device)
        self._plan(ids, identity, identity.clone(), swaps=0)
        probe = torch.full((32, 4), self.rank, dtype=torch.int32, device=device)
        rounds = []
        for k in range(world // 2):
            a, b = 64 * k, 64 * k + 32
            perm = list(range(256))
            perm[a], perm[b] = b, a
            plan = [1, a, b, 2 * k, 2 * k + 1] + [0] * (64 - 5) + perm
            rounds.append(torch.tensor(plan, dtype=torch.int32, device=device))
        table = torch.tensor([[probe.data_ptr(), probe.nbytes // 32]], device=device)
        want = torch.full_like(probe, self.rank)
        want[0] = self.rank ^ 1
        torch.cuda.synchronize(device)
        return ids, probe, rounds, table, want

    def _run_probe(self, ids, probe, rounds, table, want) -> Optional[str]:
        for plan in rounds:
            self.plan.copy_(plan)
            kernels.push_slots(ids, **self._args(table))
            kernels.pull_slots(ids, **self._args(table))
        self.plan.zero_()
        torch.cuda.synchronize(probe.device)
        return None if torch.equal(probe, want) else "the probe exchange returned wrong data"

    def _plan(self, ids, l2p, p2l, *, swaps: int) -> None:
        kernels.plan_swaps(
            ids,
            counts=self.counts,
            done=self.done,
            l2p=l2p,
            p2l=p2l,
            plan=self.plan,
            max_swaps=swaps,
            cost=SWAP_COST_PAIRS,
        )

    def _args(self, segments: torch.Tensor) -> dict:
        return dict(
            plan=self.plan,
            buffers=self.buffers,
            segments=segments,
            region_bytes=self.region_bytes,
            regions=self.swaps,
            rank=self.rank,
            blocks=self.blocks,
        )

    def apply(self, moe: MuseSpark1xMoE, topk_ids: torch.Tensor) -> torch.Tensor:
        if not self.built:
            if torch.cuda.is_current_stream_capturing():
                if not self.warned:
                    logger.warning("Muse expert swaps: first SP pass under graph capture")
                    self.warned = True
                return topk_ids
            self.build()
        segments = self.segments.get(moe.layer_idx)
        if segments is None or topk_ids.shape[0] < MIN_TOKENS:
            return topk_ids
        topk_ids = topk_ids.to(torch.int32).contiguous()
        l2p, p2l = moe.logical_to_physical, moe.physical_to_logical
        self._plan(topk_ids, l2p, p2l, swaps=self.swaps)
        kernels.push_slots(topk_ids, **self._args(segments))
        kernels.pull_slots(topk_ids, **self._args(segments))
        return topk_ids
