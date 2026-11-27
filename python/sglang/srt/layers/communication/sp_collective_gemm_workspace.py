"""Symmetric-memory workspaces of the SP collective GEMMs.

The kernels are ``all_gather_matmul`` / ``matmul_reduce_scatter`` in
``sglang.kernels.ops.communication.sp_collective_gemm``; pass
:func:`sp_collective_gemm_workspace` as their ``workspace``. One workspace per
``(kind, group, width, dtype, device)`` lives for the process and grows by
reallocation outside CUDA-graph capture.
"""

import logging

import torch
import torch.distributed as dist

from sglang.kernels.ops.communication.sp_collective_gemm import _TILE_M, _TILE_N
from sglang.srt.utils.common import print_info_once

logger = logging.getLogger(__name__)

_workspaces = {}

# torch symmetric memory maps every buffer for NVSwitch multicast at rendezvous when the device supports it, unless
# this is set; torch reads it at each rendezvous (verified on torch 2.14 / H200).
_DISABLE_MULTICAST_ENV = "TORCH_SYMM_MEM_DISABLE_MULTICAST"


def rendezvous_without_multicast(tensor: torch.Tensor, group):
    """symm_mem.rendezvous for a buffer that peers only read and write point to point.

    Such a buffer needs no multicast mapping, and a multicast fault there (cuMulticastAddDevice failing on one
    rank) only warns and leaves every rank waiting in the rendezvous. Multicast-reading buffers (custom
    all-reduce, the CUTLASS GEMM-RS workspace) keep the default."""

    import os

    import torch.distributed._symmetric_memory as symm_mem

    previous = os.environ.get(_DISABLE_MULTICAST_ENV)
    os.environ[_DISABLE_MULTICAST_ENV] = "1"
    try:
        handle = symm_mem.rendezvous(tensor, group)
    finally:
        if previous is None:
            del os.environ[_DISABLE_MULTICAST_ENV]
        else:
            os.environ[_DISABLE_MULTICAST_ENV] = previous
    if handle.multicast_ptr:
        raise RuntimeError(f"{_DISABLE_MULTICAST_ENV} did not take effect; the buffer was mapped for multicast")
    print_info_once("Point-to-point symmetric buffers are mapped without multicast")
    return handle


class SPCollectiveGemmWorkspace:
    def __init__(
        self,
        kind,
        group,
        rows,
        width,
        dtype,
        device,
        row_align=_TILE_M,
        flag_tile_mn=(_TILE_M, _TILE_N),
    ):
        import torch.distributed._symmetric_memory as symm_mem

        # Power of two >= row_align, so capacity stays a whole number of M tiles.
        self.capacity = max(row_align, 1 << (rows - 1).bit_length())
        self.world = dist.get_world_size(group)
        self.sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.storage = symm_mem.empty(
            (self.capacity, width), dtype=dtype, device=device
        )
        # The all-gather reads peers' storage point to point; the CUTLASS reduce-scatter reads its multicast view.
        self.handle = (
            rendezvous_without_multicast(self.storage, group)
            if kind == "ag"
            else symm_mem.rendezvous(self.storage, group)
        )
        if kind == "ag":
            self.gathered = torch.empty(
                (self.capacity * self.world, width), dtype=dtype, device=device
            )
            self.flags = torch.zeros(self.world, dtype=torch.int32, device=device)
            self.copy_stream = torch.cuda.Stream(device=device)
        else:
            import cutlass.torch as cutlass_torch

            if not self.handle.multicast_ptr:
                raise RuntimeError(
                    "CUTLASS GEMM-RS requires NVSwitch multicast mapping"
                )
            self.multicast = cutlass_torch.as_tensor(
                self.handle.multicast_ptr, self.storage.shape, dtype
            )
            num_flags = (
                self.capacity // flag_tile_mn[0] * (width // flag_tile_mn[1])
                + self.sms
                + 8
            )
            self.flags = symm_mem.empty((num_flags,), dtype=torch.int32, device=device)
            self.flags.zero_()
            self.flag_handle = symm_mem.rendezvous(self.flags, group)
            if not self.flag_handle.multicast_ptr:
                raise RuntimeError("CUTLASS GEMM-RS requires multicast flag storage")
            self.flag_multicast = cutlass_torch.as_tensor(
                self.flag_handle.multicast_ptr, self.flags.shape, self.flags.dtype
            )
            self.peer_flags = tuple(
                self.flag_handle.get_buffer(r, self.flags.shape, self.flags.dtype)
                for r in range(self.world)
            )
        self.handle.barrier(channel=0)


def sp_collective_gemm_workspace(
    kind, group, rows, width, x, row_align=_TILE_M, flag_tile_mn=(_TILE_M, _TILE_N)
):
    key = (kind, group, width, x.dtype, x.device)
    ws = _workspaces.get(key)
    if ws is None or rows > ws.capacity:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up CUTLASS SP workspace before CUDA graph capture")
        if ws is not None:
            # Peer mappings must stay alive until all ranks stop reading them.
            ws.handle.barrier(channel=0)
            torch.cuda.current_stream().synchronize()
        ws = SPCollectiveGemmWorkspace(
            kind, group, rows, width, x.dtype, x.device, row_align, flag_tile_mn
        )
        _workspaces[key] = ws
    return ws


class SPReduceScatterSlots:
    """Per-destination staging slots for the point-to-point SP matmul reduce-scatter.

    Producer rank p writes its partial for destination d into its own slot (d - p - 1) % world and raises d's
    ready flag for p; d pulls it after that flag. Allocated once at the largest pass size and never reallocated:
    captured graphs hold the addresses.
    """

    def __init__(self, group, rows, width, dtype, device):
        import torch.distributed._symmetric_memory as symm_mem

        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.rows = rows
        self.slots = symm_mem.empty((self.world - 1, rows, width), dtype=dtype, device=device)
        self.handle = rendezvous_without_multicast(self.slots, group)
        self.flags = symm_mem.empty((self.world,), dtype=torch.int32, device=device)
        self.flags.zero_()
        self.flag_handle = rendezvous_without_multicast(self.flags, group)
        self.slot_bytes = rows * width * self.slots.element_size()
        self.copy_stream = torch.cuda.Stream(device=device)
        self.backend_stream = torch.cuda.Stream(device=device)
        self.handle.barrier(channel=0)


_rs_slots = {}
# Free memory each rank must keep after the slots, for the activations and graph pools allocated later. Arbitrary.
_RS_SLOT_HEADROOM_BYTES = 1 << 30


def sp_reduce_scatter_slots(group, cpu_group, x, width, max_tokens):
    """The slots for this (group, width, dtype), allocated on first use outside capture; None means the stock path.

    Every rank agrees over the CPU group before allocating, so all ranks get slots or all fall back.

    """
    key = (group, width, x.dtype, x.device)
    if key in _rs_slots:
        return _rs_slots[key]
    if torch.cuda.is_current_stream_capturing():
        # Not cached: the eager warm-up before capture allocates; this captured call keeps the stock path.
        return None
    world = dist.get_world_size(group)
    rows = -(-max(max_tokens, x.shape[0]) // world)
    need = (world - 1) * rows * width * x.element_size()
    free, _ = torch.cuda.mem_get_info(x.device)
    ok = torch.tensor([1 if free > need + _RS_SLOT_HEADROOM_BYTES else 0], dtype=torch.int32)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=cpu_group)
    slots = None
    if int(ok.item()):
        try:
            slots = SPReduceScatterSlots(group, rows, width, x.dtype, x.device)
            ok = torch.tensor([1], dtype=torch.int32)
        except Exception:  # noqa: BLE001 - any failure means the stock path on every rank
            ok = torch.tensor([0], dtype=torch.int32)
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=cpu_group)
        if not int(ok.item()):
            slots = None
    _rs_slots[key] = slots
    if dist.get_rank(group) == 0:
        if slots is None:
            logger.info("SP p2p reduce-scatter unavailable (width %d); the stock reduce-scatter is used", width)
        else:
            logger.info(
                "SP p2p reduce-scatter: %d slots of %d x %d allocated (%.0f MiB per GPU)",
                world - 1, rows, width, need / (1 << 20),
            )
    return slots
