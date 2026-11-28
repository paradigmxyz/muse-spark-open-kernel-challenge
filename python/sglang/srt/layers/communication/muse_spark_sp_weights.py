"""Full weights of TP-sharded projections for Muse Spark sequence-parallel (SP) prefill.

Under SP each rank holds ``1 / tp`` of the tokens, so the MoE pooler / unpooler and
the attention o_proj need their full weights there. ``SPWeightGatherer`` maps every
rank's shards once (CUDA IPC) and rebuilds a full weight with copy-engine memcpys:
the shards never change, so no cross-rank synchronization and no SMs. The o_proj's
all-to-all (``_A2A_SRC``) replaces its reduce-scatter of ``[M, hidden]`` partial sums.
"""

from __future__ import annotations

import ctypes
import logging
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
from torch import nn

from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.common import ceil_align

logger = logging.getLogger(__name__)

# Weight kinds, each with one full-weight buffer.
_PRE, _POST, _O_PROJ = 0, 1, 2
# Shards hold output rows (stacked along dim 0) or input columns (along dim 1).
_ROW_SHARDED = (True, True, False)
# Stream 0: this rank's own shard (a kernel copy, may wait for SMs); stream 1: the peer
# copies (copy engines). More streams add nothing (H200 traces: peer copies serialize).
_NUM_COPY_STREAMS = 2


# The o_proj all-to-all: row t of this rank's [M][n16 * 16 B] goes to rank t / rows, as
# columns [rank * n16, (rank + 1) * n16) of its [rows][nranks * n16] buffer.
_A2A_SRC = r"""
struct A2A { const uint4* src; uint4* dst[8]; int* arrive[8]; int M, rows, n16, rank, nranks, grid; };
extern "C" __global__ void sp_a2a_push(const A2A a) {
  const int lane = threadIdx.x & 31, nw = blockDim.x >> 5, total = a.rows * a.nranks;
  for (int i = blockIdx.x * nw + (threadIdx.x >> 5); i < total; i += gridDim.x * nw) {
    const int t = (i + a.rank * a.rows) % total, ow = t / a.rows;  // (each rank starts at its own rows)
    uint4* d = a.dst[ow] + ((size_t)(t - ow * a.rows) * a.nranks + a.rank) * a.n16;
    for (int j = lane; j < a.n16; j += 32) d[j] = t < a.M ? a.src[(size_t)t * a.n16 + j] : make_uint4(0, 0, 0, 0);
  }
  __threadfence_system();  // this CTA's stores are visible before it is counted
  __syncthreads();
  if (threadIdx.x < a.nranks)
    asm volatile("red.release.sys.global.add.s32 [%0], 1;" :: "l"(a.arrive[threadIdx.x]) : "memory");
}
// Waits until every CTA of every rank's push is counted here, then clears the count for the next exchange.
extern "C" __global__ void sp_a2a_wait(const A2A a) {
  unsigned long long t0, now;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  for (int c = 0; c < a.nranks * a.grid;) {
    asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(c) : "l"(a.arrive[a.rank]) : "memory");
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    if (now - t0 > 60000000000ull) __trap();  // a peer never pushed: fail instead of hanging
  }
  asm volatile("st.release.sys.global.s32 [%0], %1;" :: "l"(a.arrive[a.rank]), "r"(0) : "memory");
}
"""


class _A2AArgs(ctypes.Structure):  # _A2A_SRC's A2A
    _fields_ = [
        ("src", ctypes.c_void_p),
        ("dst", ctypes.c_void_p * 8),
        ("arrive", ctypes.c_void_p * 8),
    ] + [(n, ctypes.c_int) for n in ("M", "rows", "n16", "rank", "nranks", "grid")]


def _check(result):
    err, *values = result
    if int(err) != 0:
        raise RuntimeError(f"CUDA call failed: {err}")
    return values[0] if len(values) == 1 else values


class SPWeightGatherer:
    """Rebuilds the full pooler, unpooler and o_proj weights of the decoder layers.

    Each buffer holds one weight at a time; a returned weight stays valid until the
    next gather into its buffer. Which weight a buffer holds is tracked in forward
    (Python) order, so CUDA graph capture records the same copies as an eager forward.
    """

    def __init__(self, layers: Sequence[nn.Module]):
        self._linears: List[List[Optional[nn.Module]]] = [[], [], []]
        self._position: Dict[int, int] = {}
        for i, layer in enumerate(layers):
            mlp = (
                layer.mlp
                if layer.is_moe_layer and layer.mlp.shard_projections
                else None
            )
            self._linears[_PRE].append(mlp.pre_expert_proj if mlp else None)
            self._linears[_POST].append(mlp.post_expert_proj if mlp else None)
            self._linears[_O_PROJ].append(layer.self_attn.o_proj)
            self._position[id(layer.mlp)] = self._position[id(layer.self_attn)] = i
        self._world = get_parallel().tp_group.world_size
        self._buffers: List[Optional[torch.Tensor]] = [None, None, None]
        for kind, linears in enumerate(self._linears):
            shards = [linear.weight for linear in linears if linear is not None]
            if shards:
                self._buffers[kind] = torch.empty(
                    max(w.numel() for w in shards) * self._world,
                    dtype=shards[0].dtype,
                    device=shards[0].device,
                )
        # Peer shard pointers per weight, mapped on first use; empty if unavailable.
        self._peer_ptrs: Optional[Dict[int, List[int]]] = None
        self._held: List[Optional[nn.Module]] = [None, None, None]
        self._streams: List[torch.cuda.Stream] = []
        self._pending = False
        # The unpooler being prefetched and an event per stream behind its copies: its
        # GEMM waits for those, not for the next layer's weights queued after them.
        self._post_ready: Tuple[Optional[nn.Module], list] = (None, [])
        # The symmetric all-to-all buffers: this rank's rows (the GEMM input) and its
        # arrival count.
        self._exchange: List[Tuple[torch.Tensor, object]] = []
        self._outgrown: List[Tuple[torch.Tensor, object]] = []
        self._kernels = None

    def available(self) -> bool:
        """Whether the shards are mapped for copy-engine gathers (collective on first call)."""
        if self._peer_ptrs is None:
            self._peer_ptrs = self._map_peer_shards()
        return bool(self._peer_ptrs)

    def begin(self) -> None:
        """Prefetch the first layer's o_proj and pooler at the start of an SP forward."""
        if self.available():
            self._prefetch([(_O_PROJ, 0), (_PRE, 0)])

    def heads_to_rows(self, heads: torch.Tensor) -> torch.Tensor:
        """The SP o_proj all-to-all: ``heads`` ``[M, hidden / tp]`` (every token, this
        rank's heads) -> ``[M_pad / tp, hidden]`` (this rank's token rows, ``M`` padded
        to a multiple of tp; every rank's heads in rank order)."""
        num_tokens, cols = heads.shape
        rows = ceil_align(num_tokens, self._world) // self._world
        heads = heads.contiguous()
        out, counter = self._exchange_buffers(rows, heads)
        grid = min(
            self._sms, -(-rows * self._world // 32)
        )  # (32 warps each: the stores are latency-bound)
        args = _A2AArgs(
            heads.data_ptr(),
            (ctypes.c_void_p * 8)(*out[1].buffer_ptrs),
            (ctypes.c_void_p * 8)(*counter[1].buffer_ptrs),
            num_tokens,
            rows,
            cols * heads.element_size() // 16,
            get_parallel().tp_group.rank_in_group,
            self._world,
            grid,
        )
        self._kernels.launch("sp_a2a_push", grid, 1024, 0, args)
        # A peer pushes again only after the next collective, which follows this wait.
        self._kernels.launch("sp_a2a_wait", 1, 32, 0, args)
        return out[0][:rows]

    def _exchange_buffers(self, rows: int, like: torch.Tensor):
        import torch.distributed._symmetric_memory as symm_mem

        if not self._exchange or self._exchange[0][0].shape[0] < rows:
            # Collective; the breakable graph runner warms the largest bucket first.
            # Outgrown buffers stay alive: captured graphs may still address them.
            assert not torch.cuda.is_current_stream_capturing()
            from sglang.kernels.jit.utils.nvrtc import NvrtcModule

            group = get_parallel().tp_group.device_group
            self._outgrown.extend(self._exchange)
            self._exchange = []
            self._sms = torch.cuda.get_device_properties(
                like.device
            ).multi_processor_count
            if self._kernels is None:
                self._kernels = NvrtcModule(
                    [(_A2A_SRC, [], {"sp_a2a_push": 0, "sp_a2a_wait": 0})]
                )
            for shape, dtype in (
                ((rows, like.shape[1] * self._world), like.dtype),
                ((16,), torch.int32),
            ):
                buffer = symm_mem.empty(shape, dtype=dtype, device=like.device).zero_()
                self._exchange.append(
                    (buffer, symm_mem.rendezvous(buffer, group=group))
                )
        return self._exchange

    def prefetch(self, moe: nn.Module) -> None:
        """Prefetch the layer's unpooler and the next layer's o_proj and pooler, once
        the layer's own o_proj and pooler GEMMs are issued: their buffers are free, and
        no weight of this layer is fetched after the copy streams fork."""
        position = self._position[id(moe)]
        if self.available():
            self._prefetch(
                [(_POST, position), (_O_PROJ, position + 1), (_PRE, position + 1)]
            )

    def pre_weight(self, moe: nn.Module) -> torch.Tensor:
        return self._weight(_PRE, self._position[id(moe)])

    def post_weight(self, moe: nn.Module) -> torch.Tensor:
        position = self._position[id(moe)]
        linear, events = self._post_ready
        if linear is not self._linears[_POST][position]:
            return self._weight(_POST, position)
        # Recorded in this forward (under capture: in this segment) by prefetch.
        for event in events:
            torch.cuda.current_stream().wait_event(event)
        self._post_ready = (None, [])
        return self._full_weight(_POST, position)

    def o_proj_weight(self, attn: nn.Module) -> torch.Tensor:
        return self._weight(_O_PROJ, self._position[id(attn)])

    def _fork_streams(self) -> List[torch.cuda.Stream]:
        if not self._streams:
            self._streams = [torch.cuda.Stream() for _ in range(_NUM_COPY_STREAMS)]
        for stream in self._streams:
            # Also orders the copies after the last reads of the buffers they overwrite.
            stream.wait_stream(torch.cuda.current_stream())
        self._pending = True
        return self._streams

    def _join_streams(self) -> None:
        if self._pending:
            for stream in self._streams:
                torch.cuda.current_stream().wait_stream(stream)
            self._pending = False

    def _prefetch(self, weights: List[Tuple[int, int]]) -> None:
        streams = self._fork_streams()
        for kind, position in weights:
            linear = (
                position < len(self._linears[kind]) and self._linears[kind][position]
            )
            if linear:
                self._full_weight(kind, position, streams)
                if kind == _POST:
                    self._post_ready = (linear, [s.record_event() for s in streams])

    def _weight(self, kind: int, position: int) -> torch.Tensor:
        self._join_streams()
        return self._full_weight(kind, position)

    def _full_weight(
        self,
        kind: int,
        position: int,
        streams: Optional[List[torch.cuda.Stream]] = None,
    ) -> torch.Tensor:
        linear = self._linears[kind][position]
        shard = linear.weight
        rows, cols = shard.shape
        shape = (
            (rows * self._world, cols)
            if _ROW_SHARDED[kind]
            else (rows, cols * self._world)
        )
        full = self._buffers[kind][: shard.numel() * self._world].view(shape)
        if self._held[kind] is not linear:
            if self.available():
                rank = get_parallel().tp_group.rank_in_group
                # This rank's shard, then the peers in rotation: the ranks issue the
                # same copies at the same time, and this way each reads a different peer.
                ranks = [(rank + step) % self._world for step in range(self._world)]
                self._copy_shards(
                    full,
                    shard,
                    self._peer_ptrs[id(shard)],
                    ranks,
                    rank,
                    row_sharded=_ROW_SHARDED[kind],
                    streams=streams or [torch.cuda.current_stream()],
                )
            elif _ROW_SHARDED[kind]:
                get_parallel().tp_group.all_gather_into_tensor(full, shard)
            else:
                raise RuntimeError(
                    "Column-sharded SP weights need CUDA IPC peer access."
                )
            self._held[kind] = linear
        return full

    @staticmethod
    def _copy_shards(
        full: torch.Tensor,
        shard: torch.Tensor,
        peer_ptrs: List[int],
        ranks: List[int],
        own_rank: int,
        *,
        row_sharded: bool,
        streams: List[torch.cuda.Stream],
    ) -> None:
        from cuda.bindings import runtime as rt

        kind = rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice
        nbytes = shard.numel() * shard.element_size()
        width = shard.shape[1] * shard.element_size()
        for rank in ranks:
            src = peer_ptrs[rank]
            stream = streams[0 if rank == own_rank else -1].cuda_stream
            if row_sharded:
                dst = full.data_ptr() + rank * nbytes
                _check(rt.cudaMemcpyAsync(dst, src, nbytes, kind, stream))
            else:
                dst = full.data_ptr() + rank * width
                pitch = full.shape[1] * full.element_size()
                _check(
                    rt.cudaMemcpy2DAsync(
                        dst, pitch, src, width, width, shard.shape[0], kind, stream
                    )
                )

    def _map_peer_shards(self) -> Dict[int, List[int]]:
        """Exchange CUDA IPC handles of every shard and open the peers' ones."""
        from cuda.bindings import driver as drv

        from sglang.srt.distributed.device_communicators.cuda_wrapper import (
            CudaRTLibrary,
            cudaIpcMemHandle_t,
        )

        cudart = CudaRTLibrary()
        shards = [
            linear.weight
            for linears in self._linears
            for linear in linears
            if linear is not None
        ]
        exported = None
        try:
            exported = []
            for shard in shards:
                # IPC handles name whole allocations: export the base and an offset.
                base, _ = _check(drv.cuMemGetAddressRange(shard.data_ptr()))
                handle = cudart.cudaIpcGetMemHandle(ctypes.c_void_p(int(base)))
                exported.append((bytes(handle), shard.data_ptr() - int(base)))
        except Exception as e:  # e.g. expandable segments: no legacy IPC handles
            logger.warning("SP weight gather falls back to NCCL: %s", e)
            exported = None
        tp_group = get_parallel().tp_group
        tables = [None] * self._world
        dist.all_gather_object(tables, exported, group=tp_group.cpu_group)
        if any(table is None for table in tables):
            return {}
        opened: Dict[bytes, int] = {}
        peer_ptrs = {}
        try:
            for i, shard in enumerate(shards):
                ptrs = []
                for rank, table in enumerate(tables):
                    if rank == tp_group.rank_in_group:
                        ptrs.append(shard.data_ptr())
                        continue
                    raw, offset = table[i]
                    if raw not in opened:
                        handle = cudaIpcMemHandle_t.from_buffer_copy(raw)
                        opened[raw] = cudart.cudaIpcOpenMemHandle(handle).value
                    ptrs.append(opened[raw] + offset)
                peer_ptrs[id(shard)] = ptrs
        except Exception as e:
            logger.warning("SP weight gather falls back to NCCL: %s", e)
            peer_ptrs = {}
        # A rank that cannot open its peers' shards sends every rank to the NCCL gather.
        ok = torch.tensor([int(bool(peer_ptrs))])
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=tp_group.cpu_group)
        return peer_ptrs if ok.item() else {}
