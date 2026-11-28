"""Muse Spark SP o_proj as a token all-to-all plus one full-weight GEMM per rank.

Under LayerNorm SP the o_proj reduce-scatter sends (tp - 1) / tp * T * H partial
sums per rank. Sending each token shard's attention output to its owner instead
moves (tp - 1) / tp^2 * T * K elements, and the owner multiplies its [T / tp, K]
rows by the whole [H, K] weight. Copy engines pull that weight from every rank's
[H, K / tp] slice (mapped once over CUDA IPC) into one of two buffers, one layer
ahead; weights are static, so the pull needs no cross-rank sync. It moves
H * K * (tp - 1) / tp bytes, so the path is used only when T >= K.
"""

from __future__ import annotations

import contextlib
from typing import Optional

import torch

from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import (
    _cuda_runtime,
    _exchange_peer_pointers,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.utils.common import ceil_align


class MuseSparkSpOProj:
    """The SP o_proj path for every attention layer of one model, in layer order."""

    def __init__(self, linears: list, group):
        self.linears = linears
        self.group = group
        self.index = {id(linear): i for i, linear in enumerate(linears)}
        self.peer_ptrs: Optional[list[list[int]]] = None
        self.mapped: Optional[frozenset[int]] = None
        # Two gathered weights: layer i uses buffer i % 2 while i + 1's is pulled.
        self.buffers: list[Optional[torch.Tensor]] = [None, None]
        self.holds: list[Optional[int]] = [None, None]
        self.pulled = [torch.cuda.Event(), torch.cuda.Event()]
        self.stream: Optional[torch.cuda.Stream] = None

    def applies(self, linear, num_tokens: int) -> bool:
        """Static per (model, token count), so every rank and every capture agree."""
        in_features = linear.weight.shape[1] * self.group.world_size
        if num_tokens < in_features or not (
            is_in_breakable_cuda_graph() or not torch.cuda.is_current_stream_capturing()
        ):
            return False
        return self._map_weights(linear) is not None

    def _map_weights(self, linear) -> Optional[list[list[int]]]:
        """Exchanged outside a capture on first use, and again once weights move."""
        if (
            self.mapped is None or linear.weight.data_ptr() not in self.mapped
        ) and not torch.cuda.is_current_stream_capturing():
            self.mapped = frozenset(lin.weight.data_ptr() for lin in self.linears)
            self.holds = [None, None]
            weights = tuple(lin.weight for lin in self.linears)
            self.peer_ptrs = None
            if all(w.is_contiguous() and w.shape == weights[0].shape for w in weights):
                self.peer_ptrs = _exchange_peer_pointers(weights, group=self.group)
            if self.peer_ptrs is not None and self.buffers[0] is None:
                out_features, in_slice = weights[0].shape
                shape = (out_features, in_slice * self.group.world_size)
                self.buffers = [weights[0].new_empty(shape) for _ in range(2)]
                self.stream = torch.cuda.Stream()
        return self.peer_ptrs

    def forward(self, linear, x: torch.Tensor) -> torch.Tensor:
        """This rank's [ceil(T / tp), H] rows of `x @ full_weight.T` (the g-bar)."""
        world = self.group.world_size
        x = x.contiguous()
        padded = ceil_align(x.shape[0], world)
        if padded != x.shape[0]:
            x = torch.nn.functional.pad(x, (0, 0, 0, padded - x.shape[0]))
        out = x.new_empty((padded // world, linear.weight.shape[0]))
        self._matmul_into(self.index[id(linear)], x, out)
        return out

    @eager_on_graph(capture_stub=lambda *args, **kwargs: None)
    def _matmul_into(self, layer: int, x: torch.Tensor, out: torch.Tensor) -> None:
        main = torch.cuda.current_stream()
        world = self.group.world_size
        slot = layer % 2
        if self.holds[slot] != layer:
            self._pull(layer, after=None)
        received = torch.empty_like(x)
        # Always pynccl, the communicator graph capture already connected: falling back to the
        # torch process group at serve time would set up a second set of NCCL p2p buffers.
        # Flat views: pynccl's all_to_all_single splits numel, not rows.
        pynccl = self.group.pynccl_comm
        with pynccl.change_state() if pynccl is not None else contextlib.nullcontext():
            self.group.all_to_all_single(received.view(-1), x.view(-1))
        if layer + 1 < len(self.linears) and self.holds[1 - slot] != layer + 1:
            # The other buffer's last reader, layer - 1's GEMM, is queued before here.
            sent = torch.cuda.Event()
            sent.record(main)
            self._pull(layer + 1, after=sent)
        rows = received.view(world, -1, received.shape[1]).transpose(0, 1)
        rows = rows.reshape(rows.shape[0], -1)
        main.wait_event(self.pulled[slot])
        torch.mm(rows, self.buffers[slot].t(), out=out)

    def _pull(self, layer: int, after: Optional[torch.cuda.Event]) -> None:
        """Copy every rank's slice of `layer`'s weight into buffer layer % 2."""
        slot, stream = layer % 2, self.stream
        if after is None:
            stream.wait_stream(torch.cuda.current_stream())
        else:
            stream.wait_event(after)
        buffer = self.buffers[slot]
        out_features, in_features = buffer.shape
        world, rank = self.group.world_size, self.group.rank_in_group
        width = in_features // world * buffer.element_size()
        runtime = _cuda_runtime()
        # Rotated so no rank's slice is read by every peer at once.
        for step in range(world):
            source = (rank + step) % world
            runtime.cudaMemcpy2DAsync(
                buffer.data_ptr() + source * width,
                buffer.stride(0) * buffer.element_size(),
                self.peer_ptrs[layer][source],
                width,
                width,
                out_features,
                stream.cuda_stream,
            )
        self.pulled[slot].record(stream)
        self.holds[slot] = layer
