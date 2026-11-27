"""Weight-gathered row-parallel projection for row-sharded prefill.

In the row-sharded prefill, a row-parallel linear (o_proj) holds the partial products of this rank's input columns for
every token, and a reduce-scatter sums them into the token rows each rank keeps: about ``T * N * 2 * (tp - 1) / tp``
bytes of activations per rank. For long prefills the full weight is smaller than that, and it does not depend on the
batch: here every rank copies its peers' weight shards into a full weight ahead of use (copy engines, a side stream,
under the previous layer's work), the inputs go to the rank that owns their token rows (an all-to-all of
``T * K * 2 * (tp - 1) / tp`` bytes, K = the rank's input columns), and each rank runs one GEMM over the full K for its
rows. Each output element is one full-K fp32 accumulation rounded once to bf16, where the reduce-scatter path rounds
every rank's partial first.

The weight copies are peer ``cudaMemcpy2DAsync`` on CUDA IPC addresses; the inputs go out in one kernel that stores
each rank's rows into its symmetric-memory buffer (the copy-engine calls it replaces, one per peer, run one after the
other, and stay as the fallback). The path is CUDA-graph capturable. Every rank of the TP group must construct it
(collective) and take it for the same batches.
"""

from __future__ import annotations

import ctypes
import logging
from typing import Dict, List, Optional

import torch

logger = logging.getLogger(__name__)

_IPC_HANDLE_BYTES = 64
_IPC_OPENED: Dict[bytes, int] = {}  # peer allocation handle -> base address mapped in this process
_CUDART = None


_SCATTER_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <algorithm>

namespace {
struct PeerRows { uint4* p[8]; };

// Rows [q * rows, (q + 1) * rows) of x (w16 16-byte vectors each) -> rank q's buffer, whose rows are pitch16 vectors
// apart, from vector column col16. Grid column q serves rank q.
__global__ void __launch_bounds__(256) scatter_row_blocks(const uint4* __restrict__ x, PeerRows bufs, int rows,
                                                          int w16, int pitch16, int col16) {
  const int q = blockIdx.y;
  uint4* dst = bufs.p[q] + col16;
  const uint4* src = x + (size_t)q * rows * w16;
  const int n = rows * w16, stride = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    const int r = i / w16;
    dst[(size_t)r * pitch16 + (i - r * w16)] = src[i];
  }
}
}  // namespace

void scatter_row_blocks_to_peers(torch::Tensor x, torch::Tensor peer_ptrs, int64_t col_bytes, int64_t pitch_bytes) {
  const int64_t world = peer_ptrs.numel();
  const int64_t width = x.size(1) * (int64_t)x.element_size();
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2 && world >= 1 && world <= 8 && x.size(0) % world == 0, "x");
  TORCH_CHECK(!peer_ptrs.is_cuda() && peer_ptrs.scalar_type() == torch::kInt64, "peer_ptrs");
  TORCH_CHECK(width % 16 == 0 && pitch_bytes % 16 == 0 && col_bytes % 16 == 0 &&
              reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "16-byte vectors");
  PeerRows bufs = {};
  const int64_t* a = peer_ptrs.data_ptr<int64_t>();
  for (int64_t q = 0; q < world; ++q) bufs.p[q] = reinterpret_cast<uint4*>(a[q]);
  const int rows = (int)(x.size(0) / world), w16 = (int)(width / 16);
  const int blocks = (int)std::min<int64_t>(128, std::max<int64_t>(1, ((int64_t)rows * w16 + 4095) / 4096));
  scatter_row_blocks<<<dim3(blocks, (unsigned)world), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(x.data_ptr()), bufs, rows, w16, (int)(pitch_bytes / 16), (int)(col_bytes / 16));
}
"""
_SCATTER_CPP_SRC = """
void scatter_row_blocks_to_peers(torch::Tensor x, torch::Tensor peer_ptrs, int64_t col_bytes, int64_t pitch_bytes);
"""
_SCATTER_EXT = None


def _scatter_kernel():
    """The row-block scatter kernel (built once per process, before any CUDA graph capture)."""
    global _SCATTER_EXT
    if _SCATTER_EXT is None:
        from torch.utils.cpp_extension import load_inline

        _SCATTER_EXT = load_inline(
            name="muse_spark_scatter_row_blocks",
            cpp_sources=_SCATTER_CPP_SRC,
            cuda_sources=_SCATTER_CUDA_SRC,
            functions=["scatter_row_blocks_to_peers"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _SCATTER_EXT


def open_peer_allocation(handle_bytes: bytes) -> int:
    """Base address of a peer's cudaMalloc allocation (opened once per process)."""
    from sglang.srt.distributed.device_communicators.cuda_wrapper import (
        CudaRTLibrary,
        cudaIpcMemHandle_t,
    )

    base = _IPC_OPENED.get(handle_bytes)
    if base is None:
        handle = cudaIpcMemHandle_t()
        ctypes.memmove(ctypes.addressof(handle), handle_bytes, min(len(handle_bytes), ctypes.sizeof(handle)))
        base = CudaRTLibrary().cudaIpcOpenMemHandle(handle).value
        _IPC_OPENED[handle_bytes] = base
    return base


def tensor_ipc_handle(t: torch.Tensor):
    """(allocation handle bytes, byte offset) of a tensor in a cudaMalloc segment."""
    info = t.untyped_storage()._share_cuda_()
    raw = bytes(info[1])
    # PyTorch's shareable handle: version byte, type byte ('c': a cudaMalloc segment), cudaIpcMemHandle.
    if len(raw) != 2 + _IPC_HANDLE_BYTES or raw[1:2] != b"c":
        raise RuntimeError("tensor is not in a cudaMalloc segment")
    return raw[2:], int(info[3]) + t.storage_offset() * t.element_size()


def _memcpy2d():
    global _CUDART
    if _CUDART is None:
        from sglang.srt.distributed.device_communicators.cuda_wrapper import find_loaded_library

        lib = ctypes.CDLL(find_loaded_library("libcudart"))
        fn = lib.cudaMemcpy2DAsync
        fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
                       ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        _CUDART = fn
    return _CUDART


class WeightGatheredRowParallel:
    """Row-parallel projections of every layer (weights ``[N, K_local]``, this rank's input columns) for prefill
    batches whose token rows are sharded across the TP group."""

    def __init__(self, weights: List[torch.Tensor], peers: List[List[int]], rank: int, max_rows: int, group_name):
        import torch.distributed._symmetric_memory as symm_mem

        self.world = len(peers[0])
        self.rank = rank
        self.n, self.k_local = weights[0].shape
        self.k = self.k_local * self.world
        self.max_rows = max_rows
        self.peers = peers  # per layer, per rank: device address of that rank's weight shard
        dev = weights[0].device
        dtype = weights[0].dtype
        self.elem = weights[0].element_size()
        self.full = [torch.empty((self.n, self.k), dtype=dtype, device=dev) for _ in range(2)]
        self.inputs = []
        self.handles = []
        for _ in range(2):  # layer-parity double buffer: a layer's barrier frees the buffer two layers back
            buf = symm_mem.empty((max_rows, self.k), dtype=dtype, device=dev)
            self.inputs.append(buf)
            self.handles.append(symm_mem.rendezvous(buf, group_name))
        # One kernel stores every rank's rows of the inputs (16-byte vectors); else one copy-engine call per peer.
        self.scatter = None
        self.input_ptrs = [torch.tensor([int(a) for a in h.buffer_ptrs], dtype=torch.int64) for h in self.handles]
        if self.world <= 8 and (self.k_local * self.elem) % 16 == 0:
            try:
                self.scatter = _scatter_kernel().scatter_row_blocks_to_peers
            except Exception as exc:
                logger.warning("Row-block scatter kernel unavailable, using peer copies: %s", exc)
        self.side = torch.cuda.Stream(device=dev)
        self.copy_streams = [torch.cuda.Stream(device=dev) for _ in range(self.world)]
        self._pending = False
        self._deferred: Optional[int] = None

    @classmethod
    def create(cls, weights: List[torch.Tensor], group, max_rows: int) -> Optional["WeightGatheredRowParallel"]:
        """Collective over ``group`` (a GroupCoordinator); None on every rank unless every rank maps every peer."""
        import torch.distributed as dist

        world = group.world_size
        rank = group.rank_in_group
        handles = None
        ok = (
            world > 1
            and max_rows > 0
            and len(weights) > 0
            and all(w.dim() == 2 and w.is_contiguous() and w.shape == weights[0].shape for w in weights)
            and all(w.dtype == weights[0].dtype and w.dtype in (torch.bfloat16, torch.float16) for w in weights)
        )
        try:
            if ok:
                handles = [tensor_ipc_handle(w) for w in weights]
        except Exception as exc:
            logger.warning("Weight-gathered row-parallel projection unavailable: %s", exc)
            handles = None
        gathered = [None] * world
        dist.all_gather_object(gathered, handles, group=group.cpu_group)
        peers = None
        try:
            if all(h is not None for h in gathered):
                peers = []
                for layer in range(len(weights)):
                    row = []
                    for r in range(world):
                        if r == rank:
                            row.append(weights[layer].data_ptr())
                        else:
                            hb, off = gathered[r][layer]
                            row.append(open_peer_allocation(hb) + off)
                    peers.append(row)
        except Exception as exc:
            logger.warning("Weight-gathered row-parallel projection unavailable: %s", exc)
            peers = None
        flags = [None] * world
        dist.all_gather_object(flags, peers is not None, group=group.cpu_group)
        if not all(flags):
            return None
        return cls(weights, peers, rank, max_rows, group.device_group.group_name)

    def supports(self, num_tokens: int) -> bool:
        return num_tokens % self.world == 0 and num_tokens // self.world <= self.max_rows

    def prefetch(self, layer: int) -> None:
        """Start copying ``layer``'s peer shards into its full weight (layer-parity buffer), behind the work queued so
        far on the current stream; ``join`` before the weight is used."""
        main = torch.cuda.current_stream()
        self.side.wait_stream(main)
        dst = self.full[layer % 2]
        pitch = self.k * self.elem
        width = self.k_local * self.elem
        cp = _memcpy2d()
        for i in range(self.world):
            p = (self.rank + i) % self.world
            s = self.copy_streams[i]
            s.wait_stream(self.side)
            rc = cp(dst.data_ptr() + p * width, pitch, self.peers[layer][p], width, width, self.n, 3,
                    ctypes.c_void_p(s.cuda_stream))
            if rc != 0:
                raise RuntimeError(f"cudaMemcpy2DAsync failed ({rc})")
        for s in self.copy_streams:
            self.side.wait_stream(s)
        self._pending = True

    def defer_prefetch(self, layer: int) -> None:
        """Ask for ``layer``'s prefetch at the next ``launch_deferred`` (e.g. after the caller's own collectives, so the
        weight copies do not share the links with them); ``join`` launches it at the latest."""
        self._deferred = layer

    def launch_deferred(self) -> None:
        if self._deferred is not None:
            layer, self._deferred = self._deferred, None
            self.prefetch(layer)

    def join(self) -> None:
        self.launch_deferred()
        if self._pending:
            torch.cuda.current_stream().wait_stream(self.side)
            self._pending = False

    def forward(self, x: torch.Tensor, layer: int) -> torch.Tensor:
        """``x`` [T, K_local]: this rank's input columns for all T tokens. Returns this rank's T / world token rows of
        the full projection [T / world, N]."""
        return torch.nn.functional.linear(*self.gathered_input(x, layer))

    def gathered_input(self, x: torch.Tensor, layer: int):
        """``forward`` up to the GEMM: this rank's rows of the gathered input ``[T / world, K]`` and the full weight
        (valid until the layer after next), for a caller that projects the rows in blocks."""
        self.join()
        x = x.contiguous()
        rows = x.shape[0] // self.world
        buf, handle = self.inputs[layer % 2], self.handles[layer % 2]
        main = torch.cuda.current_stream()
        pitch = self.k * self.elem
        width = self.k_local * self.elem
        if self.scatter is not None and x.data_ptr() % 16 == 0:
            # rank q's rows of my input columns -> rank q's buffer, column block of my rank (every q at once)
            self.scatter(x, self.input_ptrs[layer % 2], self.rank * width, pitch)
        else:
            cp = _memcpy2d()
            for i in range(self.world):
                q = (self.rank + i) % self.world
                s = self.copy_streams[i]
                s.wait_stream(main)
                rc = cp(handle.buffer_ptrs[q] + self.rank * width, pitch, x.data_ptr() + q * rows * width, width, width,
                        rows, 3, ctypes.c_void_p(s.cuda_stream))
                if rc != 0:
                    raise RuntimeError(f"cudaMemcpy2DAsync failed ({rc})")
            for s in self.copy_streams:
                main.wait_stream(s)
        handle.barrier(channel=0)  # every peer's block has landed in this rank's buffer
        return buf[:rows], self.full[layer % 2]


class SymmetricRowGather:
    """All-gather of token rows across a TP group through symmetric memory, in row sub-blocks.

    Each rank writes a sub-block of its rows into its buffer on the current stream and goes on; a side stream meets the
    other ranks (barrier) and copies their sub-block with the copy engines, so the gather overlaps the work that
    produces the next sub-block. ``finish`` joins. The gathered values are an NCCL all-gather's; the path is CUDA-graph
    capturable. The buffer is reused by the next gather: the caller's ranks meet in another collective between two
    gathers (the reduce of the experts' outputs), so no peer still reads rows that are being rewritten.
    Every rank of the group must construct it (collective) and take it for the same batches.
    """

    def __init__(self, group, max_rows: int, width: int, dtype: torch.dtype, device: torch.device, min_rows: int = 1):
        import torch.distributed._symmetric_memory as symm_mem

        self.world = group.world_size
        self.rank = group.rank_in_group
        self.min_rows = min_rows  # below it the copies are too short to hide: the caller keeps its other path
        self.local = symm_mem.empty((max_rows, width), dtype=dtype, device=device)
        self.handle = symm_mem.rendezvous(self.local, group.device_group.group_name)
        self.peers = [self.handle.get_buffer(p, (max_rows, width), dtype) for p in range(self.world)]
        self.side = torch.cuda.Stream(device=device)
        self.rows = 0
        self.out: Optional[torch.Tensor] = None

    def supports(self, rows: int, width: int, dtype: torch.dtype) -> bool:
        return (
            self.min_rows <= rows <= self.local.shape[0] and width == self.local.shape[1] and dtype == self.local.dtype
        )

    def begin(self, rows: int) -> torch.Tensor:
        """This rank's ``rows`` buffer rows, to be written sub-block by sub-block (``publish`` after each)."""
        self.rows = rows
        self.out = self.local.new_empty((rows * self.world, self.local.shape[1]))
        return self.local[:rows]

    def publish(self, start: int, stop: int) -> None:
        """Rows ``[start, stop)`` of this rank are written (queued on the current stream): fetch the peers' rows."""
        main = torch.cuda.current_stream()
        rows, out = self.rows, self.out
        out[self.rank * rows + start : self.rank * rows + stop].copy_(self.local[start:stop])
        self.side.wait_stream(main)
        with torch.cuda.stream(self.side):
            self.handle.barrier(channel=0)  # every rank has written this sub-block
            for step in range(1, self.world):  # staggered: no two ranks read the same peer at once
                p = (self.rank + step) % self.world
                out[p * rows + start : p * rows + stop].copy_(self.peers[p][start:stop])

    def publish_each(self) -> list:
        """``publish`` of all the rows written, returning ``(rank, event)`` per peer in arrival order: the peer's rows
        are in the gathered tensor once its event has passed (``stream.wait_event``)."""
        main = torch.cuda.current_stream()
        rows, out = self.rows, self.out
        out[self.rank * rows : (self.rank + 1) * rows].copy_(self.local[:rows])
        self.side.wait_stream(main)
        arrivals = []
        with torch.cuda.stream(self.side):
            self.handle.barrier(channel=0)
            for step in range(1, self.world):
                p = (self.rank + step) % self.world
                out[p * rows : (p + 1) * rows].copy_(self.peers[p][:rows])
                arrivals.append((p, self.side.record_event()))
        return arrivals

    def finish(self) -> torch.Tensor:
        """The gathered rows ``[rows * world, width]``, rank-major (an all-gather's order)."""
        torch.cuda.current_stream().wait_stream(self.side)
        out, self.out = self.out, None
        return out
