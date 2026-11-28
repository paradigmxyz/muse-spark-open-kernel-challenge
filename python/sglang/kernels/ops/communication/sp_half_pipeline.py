"""The reductions and the expert-input gather of a sequence-parallel prefill
layer, as a pipeline over two halves of every rank's shard.

Between two attentions every token is on its own, so a rank's rows can go
through the layer in two halves: one half's rows are on the wire while the
other half is summed, normed and projected. All copies use ONE copy stream
(peer copies of a device do not overlap anyway): issued in turn, a half lands
after half the time. Reductions add a half's rows at their place in the full
tensor's order (``sp_exact_reduce_scatter.fold_rows``: the all-reduce's bits);
the gather is copies from the peers' published buffers; ranks meet at counter
barriers. The caller issues the same calls in the same order on every rank and
answers for its row-wise kernels returning a half's bits as the shard's.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.distributed as dist

from sglang.kernels.ops.communication.sp_exact_reduce_scatter import fold_rows
from sglang.kernels.ops.communication.sp_reduce_order import ReduceOrder


class SPHalfPipeline:
    """One layer's transfers for this rank's ``rows`` rows (an even number)."""

    def __init__(self, group, rows: int, gather_workspace, reduce_workspace: Callable):
        import cuda.bindings.driver as cuda

        self._cuda = cuda
        self.world, self.rank = dist.get_world_size(group), dist.get_rank(group)
        self.rows, self.half = rows, rows // 2
        self.gws = gather_workspace
        self._reduce_workspace = reduce_workspace
        self.main = torch.cuda.current_stream()
        self.copy = gather_workspace.copy_stream
        self._copy = cuda.CUstream(self.copy.cuda_stream)
        self._published = gather_workspace.storage.view(-1).view(torch.uint8)
        self._reduction = None
        self._inputs = None

    def barrier(self) -> None:
        self.gws.handle.barrier(channel=0)

    def _copy_async(self, dst: int, src: int, size: int) -> None:
        (status,) = self._cuda.cuMemcpyDtoDAsync(dst, src, size, self._copy)
        if status != self._cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"SP half pipeline: peer copy failed: {status}")

    # Reductions: this rank's rows of all_reduce(partial), a half at a time.

    def matmul_reduce_start(
        self, x: torch.Tensor, weight: torch.Tensor, order: ReduceOrder
    ) -> None:
        """Start ``all_reduce(x @ weight.T)`` for ``x`` ``[world * rows, K]``,
        a (half, destination) block at a time, each sent while the next is
        computed."""
        world, rank, rows, half = self.world, self.rank, self.rows, self.half
        ws = self._reduce_workspace(weight.shape[0])
        row_bytes = weight.shape[0] * x.element_size()
        weight_t = weight.t()
        product = x.new_empty((world * rows, weight.shape[0]))
        self.barrier()  # every rank is done with the landing planes
        events = []
        for first in (0, half):
            for step in range(1, world):
                peer = (rank + step) % world
                lo = peer * rows + first
                torch.mm(x[lo : lo + half], weight_t, out=product[lo : lo + half])
                self.copy.wait_stream(self.main)
                self._copy_async(
                    ws.handle.buffer_ptrs[peer]
                    + rank * ws.plane_bytes
                    + first * row_bytes,
                    product.data_ptr() + lo * row_bytes,
                    half * row_bytes,
                )
            lo = rank * rows + first
            torch.mm(
                x[lo : lo + half], weight_t, out=ws.planes[rank, first : first + half]
            )
            events.append(self.copy.record_event())
        self._reduction = (ws, order, events, product)

    def reduce_start(self, partial: torch.Tensor, order: ReduceOrder) -> None:
        """Start ``all_reduce(partial)`` for ``partial`` ``[world * rows, W]``."""
        world, rank, rows, half = self.world, self.rank, self.rows, self.half
        partial = partial.contiguous()
        ws = self._reduce_workspace(partial.shape[1])
        row_bytes = partial.shape[1] * partial.element_size()
        self.barrier()
        self.copy.wait_stream(self.main)
        events = []
        for first in (0, half):
            for step in range(1, world):
                peer = (rank + step) % world
                self._copy_async(
                    ws.handle.buffer_ptrs[peer]
                    + rank * ws.plane_bytes
                    + first * row_bytes,
                    partial.data_ptr() + (peer * rows + first) * row_bytes,
                    half * row_bytes,
                )
            events.append(self.copy.record_event())
        ws.planes[rank, :rows].copy_(partial[rank * rows : (rank + 1) * rows])
        self._reduction = (ws, order, events, partial)  # the copies read partial

    def reduced(self, h: int, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Half ``h`` of this rank's rows of the reduction that was started."""
        ws, order, events, _ = self._reduction
        first, half = h * self.half, self.half
        self.main.wait_event(events[h])
        self.barrier()  # every rank's rows of this half have landed
        if out is None:
            out = ws.planes.new_empty((half, ws.planes.shape[2]))
        if h:
            self._reduction = None  # all copies are over: release their source
        return fold_rows(
            order, ws.planes, self.rank * self.rows + first, half, out, plane_row=first
        )

    # All-gather of the shards, a half at a time.

    def gather_start(self, h: int, shard_half: torch.Tensor) -> None:
        """Start the all-gather of half ``h`` of this rank's ``[rows, W]``."""
        rows, first, count = self.rows, h * self.half, self.half
        shard_half = shard_half.contiguous()
        if self._inputs is None:
            self._inputs = shard_half.new_empty(
                (self.world * rows, shard_half.shape[1])
            )
        row_bytes = shard_half.shape[1] * shard_half.element_size()
        at, size = first * row_bytes, count * row_bytes
        self._published[at : at + size].copy_(shard_half.view(-1).view(torch.uint8))
        own = self.rank * rows + first
        self._inputs[own : own + count] = shard_half
        self.barrier()  # every rank has published this half
        self.copy.wait_stream(self.main)
        for step in range(1, self.world):
            peer = (self.rank + step) % self.world
            self._copy_async(
                self._inputs.data_ptr() + (peer * rows + first) * row_bytes,
                self.gws.handle.buffer_ptrs[peer] + at,
                size,
            )

    def gather_finish(self) -> torch.Tensor:
        """The rows gathered since ``gather_start``, complete on return."""
        self.main.wait_stream(self.copy)
        inputs, self._inputs = self._inputs, None
        return inputs
