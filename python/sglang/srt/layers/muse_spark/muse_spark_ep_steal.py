"""Per-process setup of expert-parallel work stealing (``--enable-moe-ep-work-stealing``) for the Muse Spark W4A16
experts: staging slots, every layer's view of its peers' weights, and the cross-rank votes. Kernels:
``sglang.kernels.ops.moe.muse_spark_ep_steal``.

Every decision that can differ between ranks is taken locally and then voted before any rank-specific path, so a rank
that cannot steal turns it off everywhere instead of leaving its peers waiting in a collective. Peer reads use CUDA
IPC handles of the loader's own ``cudaMalloc`` weights (``IPCManager``), which torch ``symm_mem`` cannot map; under
VMM allocations (``expandable_segments``) IPC export fails and stealing turns off.
"""

from __future__ import annotations

import atexit
import logging
import os
from typing import Optional

import msgspec
import torch
import torch.distributed as dist

from sglang.kernels.ops.moe.muse_spark_ep_steal import STEAL_SLOTS, jit_module
from sglang.srt.disaggregation.utils import all_reduce_flags
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


class EpStealComm(msgspec.Struct, frozen=True):
    """Per-process stealing state."""

    rank: int
    world: int
    slots: tuple  # staging: w13 [S, ...] uint8, w2 [S, ...] uint8, gs13 [S], gs2 [S] bf16 (shared by all layers)
    ipc: object  # keeps the peer mappings open
    plan_check: Optional[object] = (
        None  # _PlanCheck under SGLANG_DEBUG_EP_STEAL_PLAN_CHECK
    )


class EpStealExperts(msgspec.Struct, frozen=True):
    """One MoE layer's view of every rank's weight units."""

    peer_w13: torch.Tensor  # [world] int64: each rank's w13_units base
    peer_w2: torch.Tensor  # [world] int64
    gs13_all: (
        torch.Tensor
    )  # [num_experts] bf16: every expert's global scale, in expert order
    gs2_all: torch.Tensor


# One entry per EP group, decided once (None included): the staging slots serve every MoE layer of the process, which
# run one after another on one stream.
_comms: dict[int, Optional[EpStealComm]] = {}
_announced: set[int] = set()


def _all_ranks(group, *flags: bool) -> list[bool]:
    """Each flag ANDed over the ranks of ``group`` (one small all-reduce)."""
    return [
        bool(f)
        for f in all_reduce_flags(
            flags=[int(f) for f in flags], group=group, op=dist.ReduceOp.MIN
        )
    ]


def _announce(key: int, rank: int, text: str) -> None:
    if key not in _announced:
        _announced.add(key)
        if rank == 0:
            logger.info("Muse Spark EP work stealing: %s", text)


class _PlanCheck:
    """SGLANG_DEBUG_EP_STEAL_PLAN_CHECK: all-gather every call's plan over the EP group and count the calls where a
    rank's plan differs from rank 0's, and the calls that move routes; logged every 256 calls and at exit."""

    _LOG_EVERY = 256

    def __init__(self, *, group, world, rank, device):
        self.group, self.world, self.rank, self.calls = group, world, rank, 0
        self.counts = torch.zeros(
            2, dtype=torch.int64, device=device
        )  # [plan differs, engaged]
        atexit.register(self.log)

    def __call__(self, slices: torch.Tensor, meta: torch.Tensor) -> None:
        mine = torch.cat([meta, slices.view(-1)])
        every = torch.empty(
            (self.world, mine.numel()), dtype=mine.dtype, device=mine.device
        )
        dist.all_gather_into_tensor(every, mine, group=self.group)
        self.counts += torch.stack([(every != every[0]).any(), meta[0] > 0]).long()
        self.calls += 1
        if (
            self.calls % self._LOG_EVERY == 0
            and not torch.cuda.is_current_stream_capturing()
        ):
            self.log()

    def log(self) -> None:
        try:
            differ, engaged = self.counts.tolist()
        except RuntimeError:  # CUDA already torn down at exit
            return
        if self.rank == 0:
            logger.info(
                "Muse Spark EP work stealing plan check: %d of %d calls had a rank with a different plan; "
                "%d calls moved routes",
                differ,
                self.calls,
                engaged,
            )


def _local_nvlink_ok(device: torch.device, every: list) -> bool:
    """This rank's view, from the gathered (local index, physical id) of every rank: distinct GPUs, P2P access from
    this GPU to each peer's, all pairs NVLinked. No communication."""
    from sglang.srt.distributed.device_communicators.custom_all_reduce_utils import (
        is_full_nvlink,
    )

    return (
        len({p for _, p in every}) == len(every)
        and all(
            torch.cuda.can_device_access_peer(device.index, d)
            for d, _ in every
            if d != device.index
        )
        and is_full_nvlink([p for _, p in every], len(every))
    )


def _local_nvlink_view(cpu_group, device: torch.device) -> bool:
    """Collective (every rank runs the same gathers), then a local check that may fail but never raises."""
    from sglang.srt.distributed.parallel_state import in_the_same_node_as

    same_node = all(in_the_same_node_as(cpu_group, source_rank=0))
    every: list = [None] * dist.get_world_size(cpu_group)
    try:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        mine = (
            device.index,
            int(visible.split(",")[device.index]) if visible else device.index,
        )
    except (ValueError, IndexError):  # e.g. UUID-form CUDA_VISIBLE_DEVICES
        mine = None
    dist.all_gather_object(every, mine, group=cpu_group)
    if not same_node or any(e is None for e in every):
        return False
    try:
        return _local_nvlink_ok(device, every)
    except Exception as e:  # a local query failing only turns this rank's vote to no
        logger.warning("Muse Spark EP work stealing: NVLink / P2P query failed (%r)", e)
        return False


def _peer_addresses(tensors, *, rank, cpu_group, ipc) -> Optional[list[torch.Tensor]]:
    """Every rank's address of each tensor ([R] int64 per tensor, usable from this rank's kernels), via the custom
    all-reduce's IPC handle exchange. None on every rank if any rank cannot export (e.g. VMM allocations)."""
    try:
        mine = [
            (list(h), int(off))
            for h, off in ipc.batch_get_handles([t.data_ptr() for t in tensors])
        ]
    except RuntimeError as e:
        logger.warning(
            "Muse Spark EP work stealing: cannot export CUDA IPC handles (%s)", e
        )
        mine = None
    every: list = [None] * dist.get_world_size(cpu_group)
    dist.all_gather_object(every, mine, group=cpu_group)
    if any(m is None for m in every):
        return None
    try:
        per_rank = [
            [t.data_ptr() for t in tensors]
            if r == rank
            else list(ipc.batch_open_handles(h))
            for r, h in enumerate(every)
        ]
    except Exception as e:  # a failed open only turns this rank's vote to no; the vote below reaches every rank
        logger.warning(
            "Muse Spark EP work stealing: cannot open a peer's CUDA IPC handle (%r)", e
        )
        per_rank = None
    (opened,) = _all_ranks(cpu_group, per_rank is not None)
    if not opened:
        return None
    device = tensors[0].device
    return [
        torch.tensor([p[i] for p in per_rank], dtype=torch.int64, device=device)
        for i in range(len(tensors))
    ]


def _allocate_slots(*, w13_units, w2_units, w13_scale, w2_scale):
    device = w13_units.device
    slots = (
        torch.empty(
            (STEAL_SLOTS, *w13_units.shape[1:]), dtype=torch.uint8, device=device
        ),
        torch.empty(
            (STEAL_SLOTS, *w2_units.shape[1:]), dtype=torch.uint8, device=device
        ),
        torch.empty((STEAL_SLOTS,), dtype=w13_scale.dtype, device=device),
        torch.empty((STEAL_SLOTS,), dtype=w2_scale.dtype, device=device),
    )
    torch.cuda.synchronize(device)
    return slots


def _create_comm(
    *, key, rank, cpu_group, device_group, w13_units, w2_units, w13_scale, w2_scale
):
    from sglang.kernels.ops.communication.all_reduce import IPCManager

    world = dist.get_world_size(cpu_group)
    try:
        slots = _allocate_slots(
            w13_units=w13_units,
            w2_units=w2_units,
            w13_scale=w13_scale,
            w2_scale=w2_scale,
        )
    except (torch.OutOfMemoryError, RuntimeError) as e:
        logger.warning(
            "Muse Spark EP work stealing: cannot allocate the staging slots (%r)", e
        )
        slots = None
    nvlink, allocated = _all_ranks(
        cpu_group, _local_nvlink_view(cpu_group, w13_units.device), slots is not None
    )
    if not nvlink:
        _announce(
            key,
            rank,
            "off (the EP ranks are not one node with full NVLink and P2P access)",
        )
        return None
    if not allocated:
        _announce(key, rank, "off (a rank could not allocate the staging slots)")
        return None
    from sglang.srt.distributed.parallel_state import register_model_parallel_teardown

    register_model_parallel_teardown(close_ep_steal)
    check = None
    if envs.SGLANG_DEBUG_EP_STEAL_PLAN_CHECK.get() and device_group is not None:
        check = _PlanCheck(
            group=device_group, world=world, rank=rank, device=w13_units.device
        )
    return EpStealComm(
        rank=rank, world=world, slots=slots, ipc=IPCManager(), plan_check=check
    )


def ep_steal_state(
    *,
    w13_units,
    w13_scale,
    w2_units,
    w2_scale,
    rank,
    cpu_group,
    device_group=None,
    layout_ok: bool = True,
    build=None,
) -> Optional[tuple[EpStealComm, EpStealExperts]]:
    """One layer's (comm, experts), or None on every rank when stealing cannot run here. Collective over the EP group's
    CPU group: every rank calls it, layer by layer in the same order. ``layout_ok`` (the caller's per-rank layout
    check) and ``build`` (the stealing-call kernels, built before the first vote) are voted like every per-rank
    condition. ``device_group`` is only used by SGLANG_DEBUG_EP_STEAL_PLAN_CHECK."""
    key = id(cpu_group)
    contiguous = (
        w13_units.is_contiguous() and w2_units.is_contiguous()
    )  # whole experts are copied as bytes
    try:  # kernel builds are per rank and may fail: before the vote
        jit_module()
        if build is not None:
            build()
        built = True
    except Exception as e:
        logger.warning(
            "Muse Spark EP work stealing: cannot build the stealing kernels (%r)", e
        )
        built = False
    layout, contiguous, built = _all_ranks(cpu_group, layout_ok, contiguous, built)
    if not (layout and contiguous and built):
        reason = (
            "experts are not split evenly over the EP ranks in rank order"
            if not layout
            else "the expert weight units are not contiguous"
            if not contiguous
            else "a rank could not build the stealing kernels"
        )
        _announce(key, rank, f"off ({reason})")
        return None
    if key not in _comms:
        _comms[key] = _create_comm(
            key=key,
            rank=rank,
            cpu_group=cpu_group,
            device_group=device_group,
            w13_units=w13_units,
            w2_units=w2_units,
            w13_scale=w13_scale,
            w2_scale=w2_scale,
        )
    comm = _comms[key]
    if comm is None:
        return None
    peers = _peer_addresses(
        [w13_units, w2_units], rank=rank, cpu_group=cpu_group, ipc=comm.ipc
    )
    if peers is None:
        _announce(
            key,
            rank,
            "off (CUDA IPC export failed, e.g. VMM allocations under expandable_segments)",
        )
        return None
    mib = sum(s.numel() * s.element_size() for s in comm.slots) / 2**20
    _announce(
        key,
        rank,
        f"on ({comm.world} EP ranks on one NVLink node; per GPU {STEAL_SLOTS} staged experts, {mib:.0f} MiB)",
    )
    every: list = [
        None
    ] * comm.world  # every expert's global scales, in rank (= expert) order
    dist.all_gather_object(every, (w13_scale.cpu(), w2_scale.cpu()), group=cpu_group)
    gs13_all = torch.cat([g13 for g13, _ in every]).to(w13_scale.device)
    gs2_all = torch.cat([g2 for _, g2 in every]).to(w2_scale.device)
    return comm, EpStealExperts(
        peer_w13=peers[0], peer_w2=peers[1], gs13_all=gs13_all, gs2_all=gs2_all
    )


def close_ep_steal() -> None:
    """Close this process's mappings of its peers' memory (no communication; safe in any order across ranks)."""
    for comm in _comms.values():
        if comm is not None:
            torch.cuda.synchronize(comm.slots[0].device)
            comm.ipc.destroy()
    _comms.clear()
    _announced.clear()


__all__ = ["EpStealComm", "EpStealExperts", "close_ep_steal", "ep_steal_state"]
