# SPDX-License-Identifier: Apache-2.0
"""Chunked all-gather for SP prefill."""

import contextlib
import ctypes
import logging
import socket
import time
from typing import Callable, List, Optional, Tuple

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

_WAIT_EQ = 1


@contextlib.contextmanager
def fp32_split_reduction():
    """If cuBLAS splits K at a new GEMM shape, reduce the splits in FP32."""
    matmul = torch.backends.cuda.matmul
    saved = matmul.allow_bf16_reduced_precision_reduction
    matmul.allow_bf16_reduced_precision_reduction = False
    try:
        yield
    finally:
        matmul.allow_bf16_reduced_precision_reduction = saved


def all_ranks_agree(cpu_group, reason: str, feature: str) -> bool:
    """Whether no rank opts out of ``feature``; every rank returns the same answer."""
    agreed = torch.tensor([int(not reason)], dtype=torch.int32)
    dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=cpu_group)
    if not agreed.item():
        logger.info("%s off: %s", feature, reason or "a peer opted out")
    return bool(agreed.item())


def _ipc_shareable_empty(numel: int, dtype: torch.dtype, device) -> torch.Tensor:
    """A buffer CUDA IPC can export: kept out of expandable segments."""
    get = getattr(torch._C, "_accelerator_getAllocatorSettings", None)
    if get is None or "expandable_segments:True" not in get():
        return torch.empty(numel, dtype=dtype, device=device)
    torch._C._accelerator_setAllocatorSettings("expandable_segments:False")
    try:
        return torch.empty(numel, dtype=dtype, device=device)
    finally:
        torch._C._accelerator_setAllocatorSettings("expandable_segments:True")


def _share(t: torch.Tensor, rank: int, world: int, cpu_group) -> List[torch.Tensor]:
    """Every member's ``t``, the peers' opened in this device's context."""
    from torch.multiprocessing.reductions import reduce_tensor

    handles: list = [None] * world
    dist.all_gather_object(handles, reduce_tensor(t), group=cpu_group)
    dev = torch.cuda.current_device()
    out = []
    for member, (fn, args) in enumerate(handles):
        if member == rank:
            out.append(t)
            continue
        args = list(args)
        for i, v in enumerate(args):
            if isinstance(v, torch.device):
                args[i] = torch.device(f"cuda:{dev}")
            elif isinstance(v, int) and i == 6:
                args[i] = dev  # rebuild_cuda_tensor's positional device index
        out.append(fn(*args))
    return out


class _MemOps:
    """cuStreamWaitValue32 / cuStreamWriteValue32 on a flag."""

    def __init__(self):
        cuda = ctypes.CDLL("libcuda.so.1")
        self._write, self._wait = (
            cuda.cuStreamWriteValue32_v2,
            cuda.cuStreamWaitValue32_v2,
        )
        for fn in (self._write, self._wait):
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.c_uint32,
                ctypes.c_uint,
            ]
            fn.restype = ctypes.c_int

    def set(self, flag: torch.Tensor, value: int) -> None:
        stream = torch.cuda.current_stream().cuda_stream
        if rc := self._write(stream, flag.data_ptr(), value, 0):
            raise RuntimeError(f"cuStreamWriteValue32 failed with CUresult {rc}")

    def wait(self, flag: torch.Tensor, value: int) -> None:
        stream = torch.cuda.current_stream().cuda_stream
        if rc := self._wait(stream, flag.data_ptr(), value, _WAIT_EQ):
            raise RuntimeError(f"cuStreamWaitValue32 failed with CUresult {rc}")


class _FlagKernels:
    """The same two operations as one-thread kernels."""

    def __init__(self):
        from sglang.kernels.jit.utils import load_jit

        module = load_jit(
            "muse_spark_stream_flag",
            cuda_files=["muse_spark/stream_flag.cuh"],
            cuda_wrappers=[
                (n, f"muse_spark_stream_{n}") for n in ("flag_set", "flag_wait")
            ],
        )
        self.set, self.wait = module.flag_set, module.flag_wait


def chunk_plan(
    rank: int, world: int, rows: int, num_tokens: int, chunks: int, streams: int
) -> Tuple[List[List[Tuple[int, int, int, int]]], List[Tuple[int, int, int, int]]]:
    """The sends of ``rank`` per copy stream and its receives in landing order."""
    step = -(-rows // chunks)
    cuts = [(c, c * step, min((c + 1) * step, rows)) for c in range(chunks)]

    def real(owner: int, hi: int) -> int:
        return min(hi, max(0, num_tokens - owner * rows))

    sends: List[List[Tuple[int, int, int, int]]] = [[] for _ in range(streams)]
    lanes: List[List[Tuple[int, int, int, int]]] = [[] for _ in range(streams)]
    for k in range(1, world):
        dst, src = (rank + k) % world, (rank - k) % world
        for c, lo, hi in cuts:
            if real(rank, hi) > lo:
                sends[k % streams].append((dst, c, lo, real(rank, hi)))
            if real(src, hi) > lo:
                lanes[k % streams].append((src, c, lo, real(src, hi)))
    # Lanes fill side by side: read them round-robin, as the wire delivers.
    receives = []
    for i in range(max(map(len, lanes), default=0)):
        receives += [lane[i] for lane in lanes[1:] + lanes[:1] if i < len(lane)]
    return sends, receives


class SPChunkedGather:
    """Push-based row all-gather whose consumer starts per chunk."""

    MAX_CHUNKS = 8

    def __init__(
        self,
        rank: int,
        world: int,
        width: int,
        bufs: List[torch.Tensor],
        flags: List[torch.Tensor],
        chunks: int,
        min_chunk_rows: int,
        streams: int,
    ):
        self.rank, self.world, self.width = rank, world, width
        self.bufs, self.flags = bufs, flags
        self.max_rows = bufs[rank].shape[1] // width
        self.chunks = max(1, min(chunks, self.MAX_CHUNKS))
        self.min_chunk_rows = max(1, min_chunk_rows)
        self.streams = [
            torch.cuda.Stream() for _ in range(max(1, min(streams, world - 1)))
        ]
        # The consumer side waits with memops; the side bracketing the memcpy uses kernels.
        self.memops, self.copy_sync = _MemOps(), _FlagKernels()

    def fits(self, shard: torch.Tensor) -> bool:
        return (
            shard.dim() == 2
            and shard.shape[1] == self.width
            and shard.shape[0] <= self.max_rows
            and shard.dtype == self.bufs[self.rank].dtype
            and shard.is_contiguous()
        )

    def _slot(self, member: int, src: int, rows: int) -> torch.Tensor:
        """Where ``src``'s shard lands in ``member``'s buffer, ``[rows, width]``."""
        return self.bufs[member][src, : rows * self.width].view(rows, self.width)

    def gather_consume(
        self,
        shard: torch.Tensor,
        num_tokens: int,
        consume: Callable[[torch.Tensor, int, int], None],
    ) -> None:
        """All-gather ``shard``, calling ``consume(rows, lo, hi)`` per piece of the gathered rows: own rows first, then
        each peer chunk as it lands. Pieces are valid only during the call."""
        rank, rows = self.rank, shard.shape[0]
        chunks = max(1, min(self.chunks, rows // self.min_chunk_rows))
        sends, receives = chunk_plan(
            rank, self.world, rows, num_tokens, chunks, len(self.streams)
        )
        main = torch.cuda.current_stream()
        for stream, lane in zip(self.streams, sends):
            if not lane:
                continue
            stream.wait_stream(main)  # the shard is produced on the main stream
            with torch.cuda.stream(stream):
                for dst, c, lo, hi in lane:
                    flag = self.flags[dst][rank, c : c + 1]
                    self.copy_sync.wait(flag, 0)
                    self._slot(dst, rank, rows)[lo:hi].copy_(
                        shard[lo:hi], non_blocking=True
                    )
                    self.copy_sync.set(flag, 1)
        base = rank * rows
        if (own := min(rows, num_tokens - base)) > 0:
            consume(shard[:own], base, base + own)
        for src, c, lo, hi in receives:
            flag = self.flags[rank][src, c : c + 1]
            self.memops.wait(flag, 1)
            consume(
                self._slot(rank, src, rows)[lo:hi], src * rows + lo, src * rows + hi
            )
            self.memops.set(flag, 0)
        # The shard must outlive the pushes; a captured graph must end joined.
        for stream, lane in zip(self.streams, sends):
            if lane:
                main.wait_stream(stream)

    @classmethod
    def create(
        cls,
        group,
        max_rows: int,
        width: int,
        chunks: int = 2,
        min_chunk_rows: int = 1024,
        streams: int = 2,
        dtype: torch.dtype = torch.bfloat16,
    ) -> Optional["SPChunkedGather"]:
        """Export this rank's buffer and flags, open the peers'; None if any rank cannot."""
        rank, world, cpu_group = group.rank_in_group, group.world_size, group.cpu_group
        dev = torch.cuda.current_device()
        members: list = [None] * world
        dist.all_gather_object(members, (socket.gethostname(), dev), group=cpu_group)
        reason = ""
        if len({host for host, _ in members}) != 1:
            reason = "ranks span hosts"
        elif any(
            d != dev and not torch.cuda.can_device_access_peer(dev, d)
            for _, d in members
        ):
            reason = "no peer access between some GPUs"
        if not all_ranks_agree(cpu_group, reason, "SP chunked gather"):
            return None
        buf = _ipc_shareable_empty(world * max_rows * width, dtype, dev)
        flag = _ipc_shareable_empty(world * cls.MAX_CHUNKS, torch.int32, dev).zero_()
        torch.cuda.synchronize()
        bufs = _share(buf.view(world, -1), rank, world, cpu_group)
        flags = _share(flag.view(world, -1), rank, world, cpu_group)
        torch.cuda.synchronize()
        dist.barrier(group=cpu_group)
        gather, reason = None, ""
        try:
            gather = cls(
                rank, world, width, bufs, flags, chunks, min_chunk_rows, streams
            )
            gather._probe()
        except Exception as e:  # noqa: BLE001
            reason = f"probe failed ({e})"
        if not all_ranks_agree(cpu_group, reason, "SP chunked gather"):
            return None
        logger.info(
            "Muse Spark: SP prefill gathers the attention input on the copy engines: "
            "%d chunks per shard of %d+ rows, %d streams, %.0f MiB receive buffer.",
            gather.chunks,
            gather.min_chunk_rows,
            len(gather.streams),
            buf.numel() * buf.element_size() / 2**20,
        )
        return gather

    def _probe(self, timeout_s: float = 20.0) -> None:
        """Raise unless the flag protocol captures and replays in a CUDA graph on this rank alone."""
        flag = self.flags[self.rank][self.rank, :1]  # the unused own-rank flag
        src = torch.arange(4096, device=flag.device).to(self.bufs[self.rank].dtype)
        dst, seen = torch.zeros_like(src), torch.zeros_like(src)
        side = self.streams[0]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            main = torch.cuda.current_stream()
            side.wait_stream(main)
            with torch.cuda.stream(side):
                self.copy_sync.wait(flag, 0)
                dst.copy_(src, non_blocking=True)
                self.copy_sync.set(flag, 1)
            self.memops.wait(flag, 1)
            seen.copy_(dst)
            self.memops.set(flag, 0)
            main.wait_stream(side)
        done = torch.cuda.Event()
        for _ in range(2):
            dst.zero_()
            graph.replay()
            done.record()
            deadline = time.monotonic() + timeout_s
            while not done.query():
                if time.monotonic() > deadline:
                    # Release any stuck wait, so the device stays usable.
                    with torch.cuda.stream(torch.cuda.Stream()):
                        for value in (0, 1, 0):
                            self.memops.set(flag, value)
                            time.sleep(0.05)
                    raise RuntimeError("flag operations did not complete")
                time.sleep(0.001)
            if int(flag.item()) != 0 or not torch.equal(seen, src):
                raise RuntimeError("flag operations replayed wrongly")
        del graph
