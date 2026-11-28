from __future__ import annotations

from typing import List, Optional

import torch

from sglang.srt.layers.communication.peer_maps import close_peer_maps, map_peer_tensors
from sglang.srt.layers.communication.sp_row_exchange import RowExchangeUnavailable, SPRowExchange


_CHUNKS = 4


class SPGatheredWeights:
    def __init__(self, linears: List[torch.nn.Module], *, group, max_rows: int) -> None:
        weight = linears[0].weight
        out_features, shard_features = weight.shape
        world = group.world_size
        problem = None
        if any(
            lin.weight.shape != weight.shape or lin.weight.dtype != weight.dtype or not lin.weight.is_contiguous()
            for lin in linears):
            problem = "row-parallel weights of different shapes, dtypes or layouts"
        self._mapped = False
        peer, reason = map_peer_tensors([lin.weight for lin in linears], cpu_group=group.cpu_group, problem=problem)
        if peer is None:
            raise RowExchangeUnavailable(reason)
        self._mapped = True
        self._peer_weights = peer
        self._exchange = SPRowExchange(
            group=group, max_rows=max_rows, width=shard_features, dtype=weight.dtype, device=weight.device, reduce=False
        )
        self._max_rows = max_rows
        self.rows_end = self._exchange._gather_counters
        self._group = group
        self._world = world
        self.num_linears = len(linears)
        self._out_features = out_features
        self._shard_bytes = shard_features * weight.element_size()
        self._full = torch.empty((out_features, self._world * shard_features), dtype=weight.dtype, device=weight.device)
        self._shard_features = shard_features
        self._copy_stream = torch.cuda.Stream(device=weight.device)
        self._a2a_stream = torch.cuda.Stream(device=weight.device)
        self._push_stream = torch.cuda.Stream(device=weight.device)
        self._peer_recv = self._exchange._peer_gathered.tolist()
        self._pending: Optional[torch.cuda.Event] = None
        self._buffered: Optional[int] = None
        self.active = False

    def start(self, index: int, *, after: Optional[torch.cuda.Event] = None) -> None:
        import cuda.bindings.runtime as rt

        from sglang.srt.utils.common import check_cuda_result

        self._copy_stream.wait_stream(torch.cuda.current_stream())
        if after is not None:
            self._copy_stream.wait_event(after)
        n, stream = self._shard_bytes, rt.cudaStream_t(self._copy_stream.cuda_stream)
        for step in range(1, self._world + 1):
            rank = (self._group.rank_in_group + step) % self._world
            check_cuda_result(rt.cudaMemcpy2DAsync(
                self._full.data_ptr() + rank * n, self._world * n, self._peer_weights[rank][index], n, n,
                self._out_features, rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice, stream))
        ready = torch.cuda.Event()
        ready.record(self._copy_stream)
        self._pending = ready
        self._buffered = index

    def join(self) -> None:
        if self._pending is not None:
            torch.cuda.current_stream().wait_event(self._pending)
            self._pending = None

    def matmul(self, index: int, x: torch.Tensor) -> torch.Tensor:
        if self._buffered != index:
            self.start(index)
        rows = x.shape[0] // self._world
        if rows == self._max_rows >= 4096 and rows % _CHUNKS == 0:
            return self._chunked_matmul(x.contiguous(), rows)
        if rows <= self._max_rows:
            tokens = self._exchange.all_to_all(x, rows)
        else:
            received = x.new_empty((self._world, rows, self._shard_features))
            self._group.all_to_all_single(received.view(-1), x.reshape(-1))
            tokens = received.permute(1, 0, 2).reshape(rows, self._world * self._shard_features)
        self.join()
        return torch.mm(tokens, self._full.t())

    def _chunked_matmul(self, x, rows):
        import cuda.bindings.runtime as rt

        from sglang.kernels.ops.communication.ipc_row_exchange import ipc_barrier
        from sglang.srt.utils.common import check_cuda_result

        ex, w, n, me, c = self._exchange, self._world, self._shard_bytes, self._group.rank_in_group, rows // _CHUNKS
        main, push, side = torch.cuda.current_stream(), self._push_stream, self._a2a_stream
        ex.all_to_all(x, c)
        landed = []
        push.wait_stream(main)
        side.wait_stream(main)
        for k in range(1, _CHUNKS):
            for step in range(w):
                p = (me + step) % w
                check_cuda_result(rt.cudaMemcpy2DAsync(
                    self._peer_recv[p] + (k * c * w + me) * n, w * n, x.data_ptr() + (p * rows + k * c) * n, n, n,
                    c, rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice, rt.cudaStream_t(push.cuda_stream)))
            side.wait_event(push.record_event())
            with torch.cuda.stream(side):
                ipc_barrier(peer_flags=ex._peer_reduce_flags, counters=ex._reduce_counters, rank=me)
            landed.append(side.record_event())
        self.join()
        tokens, out = ex._gathered.view(self._max_rows, -1), x.new_empty((rows, self._out_features))
        for k in range(_CHUNKS):
            if k:
                main.wait_event(landed[k - 1])
            torch.mm(tokens[k * c : (k + 1) * c], self._full.t(), out=out[k * c : (k + 1) * c])
        return out

    def close(self) -> None:
        close_peer_maps(self)

    __del__ = close
