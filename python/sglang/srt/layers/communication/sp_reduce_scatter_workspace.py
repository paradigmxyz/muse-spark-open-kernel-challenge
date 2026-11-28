"""Landing buffers of the exact SP reduce-scatter
(``sglang.kernels.ops.communication.sp_exact_reduce_scatter``; pass
:func:`sp_reduce_scatter_workspace` as its ``workspace``). One per ``(group,
width, dtype, device)``: ``planes[r]`` receives rank ``r``'s version of this
rank's rows, written by rank ``r`` through its mapping. Grows by reallocation
outside CUDA-graph capture. Each use is bracketed by two barriers: before the
ranks write (the previous local sums are done) and after (all writes landed).
"""

import torch
import torch.distributed as dist

from sglang.srt.layers.communication.sp_peer_buffer import (
    allocate_peer_buffer,
    peer_buffer_transport,
)

_workspaces = {}


class SPReduceScatterWorkspace:
    def __init__(self, group, rows, width, dtype, device):
        self.capacity = 1 << max(rows - 1, 0).bit_length()
        world = dist.get_world_size(group)
        self.handle = allocate_peer_buffer(
            (world, self.capacity, width), dtype, device, group
        )
        self.planes = self.handle.storage
        self.plane_bytes = self.capacity * width * self.planes.element_size()
        self.copy_stream = torch.cuda.Stream(device=device)
        self.handle.barrier(channel=0)


def sp_reduce_scatter_workspace(group, rows, width, dtype, device):
    key = (group, width, dtype, device)
    ws = _workspaces.get(key)
    if (
        ws is None
        or rows > ws.capacity
        or ws.handle.transport != peer_buffer_transport()
    ):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Warm up the SP reduce-scatter before CUDA graph capture"
            )
        if ws is not None:
            ws.handle.barrier(channel=0)
            torch.cuda.current_stream().synchronize()
        ws = SPReduceScatterWorkspace(group, rows, width, dtype, device)
        _workspaces[key] = ws
    return ws
