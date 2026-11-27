"""GEMM collectives for prefill sequence parallelism.

Torch symmetric memory is used only to allocate/register NVLink-accessible
buffers. AG dispatches between a tile-gated CUTLASS GEMM and per-shard cuBLAS
GEMMs; RS uses a fused CUTLASS kernel. The CUTLASS kernels need Blackwell; the
cuBLAS AG backend runs on any NVLink-connected GPU.

The symmetric-memory workspaces are owned by
``sglang.srt.layers.communication.sp_collective_gemm_workspace``: each entry
point takes its getter as ``workspace`` and calls it with the tile-padded shape
``(kind, group, rows, width, x, row_align, flag_tile_mn)``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from sglang.srt.layers.communication.sp_collective_gemm_workspace import (
        SPCollectiveGemmWorkspace,
    )

_TILE_M = 64
_TILE_N = 128
_AG_TILES = (
    (256, 256, True, (2, 1)),
    (128, 256, False, (1, 1)),
    (64, 128, False, (1, 1)),
)
_RS_TILES = ((128, 256, False, (1, 1)), (64, 128, False, (1, 1)))
_compiled = {}


def _use_ag_cublas(x: torch.Tensor, world: int) -> bool:
    return x.dtype == torch.bfloat16 and x.shape[0] * world >= 2048


def _pick_tile(tiles, n: int):
    """(mma_m, mma_n, use_2cta, cluster_mn) for an N that the tile must divide."""
    return next(t for t in tiles if n % t[1] == 0)


def _ag_tile(n: int):
    return _pick_tile(_AG_TILES, n)


def _rs_tile(n: int):
    return _pick_tile(_RS_TILES, n)


def _pad_shards(
    x: torch.Tensor, world_size: int, tile_m: int = _TILE_M
) -> torch.Tensor:
    """Pad INSIDE each rank's token range, never just at the end of the batch."""
    rows = x.shape[0] // world_size
    padded = (rows + tile_m - 1) // tile_m * tile_m
    if rows == padded:
        return x
    shards = x.reshape(world_size, rows, x.shape[1])
    return torch.nn.functional.pad(shards, (0, 0, 0, padded - rows)).reshape(
        world_size * padded, x.shape[1]
    )


def _unpad_shards(x: torch.Tensor, rows: int, world_size: int) -> torch.Tensor:
    return x.reshape(world_size, -1, x.shape[1])[:, :rows].reshape(
        world_size * rows, x.shape[1]
    )


def _tensor(x):
    from cutlass.cute.runtime import from_dlpack

    if x.ndim == 2:
        x = x.unsqueeze(-1)
    return from_dlpack(x, assumed_align=16).mark_layout_dynamic(
        leading_dim=1 if x.ndim == 3 else 0
    )


def _check_inputs(x, weight, group):
    if (
        not x.is_cuda
        or x.ndim != 2
        or weight.ndim != 2
        or x.dtype not in (torch.bfloat16, torch.float16)
        or weight.dtype != x.dtype
        or weight.device != x.device
        or weight.shape[1] != x.shape[1]
        or not weight.is_contiguous()
        or x.shape[1] % 8
        or weight.shape[0] % _TILE_N
    ):
        raise ValueError(
            "CUTLASS SP requires CUDA bf16/fp16 [M,K], contiguous [N,K], K%8=N%128=0"
        )
    world = dist.get_world_size(group)
    if world not in (2, 4, 8):
        raise ValueError("CUTLASS SP collectives require 2, 4, or 8 ranks")
    return world, dist.get_rank(group)


def _check_cutlass_device(x):
    if torch.cuda.get_device_capability(x.device)[0] != 10:
        raise ValueError("CUTLASS SP collectives require NVLink Blackwell GPUs")
def _all_gather_matmul_cublas(
    local: torch.Tensor,
    weight: torch.Tensor,
    ws: SPCollectiveGemmWorkspace,
    rank: int,
    rows: int,
    out: torch.Tensor,
) -> None:
    """Overlap peer copies with per-shard GEMMs using cuStreamWaitValue32."""
    import cuda.bindings.driver as cuda

    padded, k = local.shape
    gathered = ws.gathered[: padded * ws.world]
    main = torch.cuda.current_stream()
    h0, ws.c1h0 = getattr(ws, "c1h0", None), None
    if not h0:
        ws.handle.barrier(channel=0)
        ws.storage[:padded].copy_(local)
    ws.flags.zero_()
    ws.handle.barrier(channel=0)
    for copy_stream in ws.copy_streams:
        copy_stream.wait_stream(main)
    size = padded * k * local.element_size()
    skip = padded // 2 * k * local.element_size() if h0 else 0
    flag_base = ws.flags.data_ptr()
    flag_bytes = ws.flags.element_size()
    for step in range(1, ws.world):
        copy_stream = ws.copy_streams[(step - 1) % len(ws.copy_streams)]
        with torch.cuda.stream(copy_stream):
            stream = cuda.CUstream(copy_stream.cuda_stream)
            peer = (rank + step) % ws.world
            (status,) = cuda.cuMemcpyDtoDAsync(
                gathered.data_ptr() + peer * size + skip,
                ws.handle.buffer_ptrs[peer] + skip,
                size - skip,
                stream,
            )
            if status != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"SP cuBLAS peer copy failed: {status}")
            # Default flags fence the peer copy's writes before publishing readiness.
            (status,) = cuda.cuStreamWriteValue32(
                stream, cuda.CUdeviceptr(flag_base + peer * flag_bytes), 1, 0
            )
            if status != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"SP cuBLAS readiness flag set failed: {status}")
    weight_t = weight.t()
    main_stream = cuda.CUstream(main.cuda_stream)
    for step in range(ws.world):
        peer = (rank + step) % ws.world
        if step:
            if h0:
                main.wait_event(h0[step - 1])
            (status,) = cuda.cuStreamWaitValue32(
                main_stream,
                cuda.CUdeviceptr(flag_base + peer * flag_bytes),
                1,
                cuda.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_EQ,
            )
            if status != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"SP cuBLAS readiness wait failed: {status}")
        # Keep communication padded, but write valid rows directly to compact output.
        # The local shard is already staged; only remote shards need gathering.
        torch.mm(
            ws.storage[:rows]
            if step == 0
            else gathered[peer * padded : peer * padded + rows],
            weight_t,
            out=out[peer * rows : (peer + 1) * rows],
        )
    for copy_stream in ws.copy_streams:
        main.wait_stream(copy_stream)
def matmul_reduce_scatter_cublas(x, weight, *, ws, copy_streams, reduce=True):
    world, rank = ws.world, ws.handle.rank
    rows, n = x.shape[0] // world, weight.shape[0]
    slots = ws.gathered.view(-1)[: world * rows * n].view(world, rows, n)
    partial = x.new_empty((x.shape[0], n))
    main = torch.cuda.current_stream()
    ws.handle.barrier(channel=0)
    tail, halves = ws.tail, []
    for lo, hi in ((0, rows // 2), (rows // 2, rows)):
        for step in range(1, world):
            owner = (rank + step) % world
            out = partial[owner * rows + lo : owner * rows + hi]
            torch.mm(x[owner * rows + lo : owner * rows + hi], weight.t(), out=out)
            copy_stream = copy_streams[(step - 1) % len(copy_streams)]
            copy_stream.wait_stream(main)
            _peer_copy(_slot(ws, owner, slots[rank, lo]), out.data_ptr(), out.nbytes, copy_stream)
        halves.append((lo, hi, [stream.record_event() for stream in copy_streams]))
    torch.mm(x[rank * rows :][:rows], weight.t(), out=slots[rank])
    for lo, hi, events in halves if tail else [(0, rows, halves[-1][2])]:
        for event in events:
            main.wait_event(event)
        ws.handle.barrier(channel=0)
        if tail:
            tail(slots[:, lo:hi], lo)
    return slots.sum(0) if reduce else slots
class CopyEngineGather:
    def __init__(self, ws, rows, row_nbytes, *, pull_streams, push_streams):
        self.ws, self.rows, self.row_nbytes, self.blocks = ws, rows, row_nbytes, []
        self.pull_streams, self.push_streams, self.main = pull_streams, push_streams, torch.cuda.current_stream()
        ws.handle.barrier(channel=0)
    def publish(self, x, lo):
        if lo + len(x) < self.rows:
            self.blocks.append((lo, *self._publish(x, lo * self.row_nbytes, self.pull_streams)))
        else:
            self._stage(x, lo * self.row_nbytes)
            self.last = lo, x
    def _stage(self, t, at):
        self.ws.storage.view(-1).view(torch.uint8)[at:][: t.nbytes].copy_(t.view(-1).view(torch.uint8))
    def _publish(self, t, at, streams, staged=False):
        ws = self.ws
        if not staged:
            self._stage(t, at)
            ws.handle.barrier(channel=0)
        full = t.new_empty((ws.world, *t.shape))
        for stream in streams:
            stream.wait_stream(self.main)
        for step in range(ws.world):
            peer = (ws.handle.rank + step) % ws.world
            src = ws.handle.buffer_ptrs[peer] + at
            _peer_copy(full[peer].data_ptr(), src, full[peer].nbytes, streams[step % len(streams)])
        return full, [stream.record_event() for stream in streams]
    def finish(self, fn, aux, tail, c1=None):
        ws, main, world, rank = self.ws, self.main, self.ws.world, self.ws.handle.rank
        full_aux, _ = self._publish(aux, self.rows * self.row_nbytes, [main])
        lo, x = self.last
        self.blocks.append((lo, *self._publish(x, lo * self.row_nbytes, self.pull_streams, staged=True)))
        width = self.blocks[0][1].shape[-1]
        slots = ws.gathered.view(-1)[: world * self.rows * width].view(world, self.rows, width)
        if c1:
            hid, half = ws.storage.shape[1], self.rows // 2
            slots = ws.gathered.view(-1)[: world * self.rows * hid].view(world, -1)[:, half * hid :].view(world, self.rows, width)
        outs, pushed = [], []
        for lo, full, events in self.blocks:
            n = full.shape[1]
            for event in events:
                main.wait_event(event)
            outs.append(fn(full.view(-1, width), full_aux[:, lo : lo + n].flatten(0, 1)))
            for stream in self.push_streams:
                stream.wait_stream(main)
            for step in range(world):
                owner, stream = (rank + step) % world, self.push_streams[step % len(self.push_streams)]
                out = outs[-1][owner * n :][:n]
                _peer_copy(_slot(ws, owner, slots[rank, lo]), out.data_ptr(), out.nbytes, stream)
            pushed.append([stream.record_event() for stream in self.push_streams])
        for (lo, full, _), events in zip(self.blocks, pushed):
            for event in events:
                main.wait_event(event)
            ws.handle.barrier(channel=0)
            tail(slots[:, lo : lo + full.shape[1]].sum(0), lo)
            if c1 and not lo:
                ws.handle.barrier(channel=0)
                nbytes, events = half * hid * ws.storage.element_size(), []
                for step, stream in enumerate(c1, 1):
                    stream.wait_stream(main)
                    peer = (rank + step) % world
                    _peer_copy(ws.gathered.data_ptr() + 2 * peer * nbytes, ws.handle.buffer_ptrs[peer], nbytes, stream)
                    events.append(stream.record_event())
                ws.c1h0 = events
        for stream in self.pull_streams + self.push_streams:
            main.wait_stream(stream)
def _slot(ws, owner: int, local: torch.Tensor) -> int:
    return ws.gathered_handle.buffer_ptrs[owner] + local.data_ptr() - ws.gathered.data_ptr()
def _peer_copy(dst: int, src: int, nbytes: int, stream: torch.cuda.Stream) -> None:
    import cuda.bindings.driver as cuda
    (status,) = cuda.cuMemcpyDtoDAsync(dst, src, nbytes, cuda.CUstream(stream.cuda_stream))
    if status != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"SP peer copy failed: {status}")


def all_gather_matmul(
    x,
    weight,
    group,
    *,
    workspace: Callable[..., SPCollectiveGemmWorkspace],
    backend: str = "auto",
):
    """all_gather(x, dim=0) @ weight.T, with shape-based backend selection.

    Backend overrides must agree across ranks and are fixed at graph capture.
    """
    if backend not in ("auto", "cutlass", "cublas"):
        raise ValueError(f"Unknown SP AG backend: {backend}")
    world, rank = _check_inputs(x, weight, group)
    rows, k = x.shape
    n = weight.shape[0]
    if rows == 0:
        return x.new_empty((0, n))
    if backend == "auto":
        backend = "cublas" if _use_ag_cublas(x, world) else "cutlass"
    if backend == "cutlass":
        _check_cutlass_device(x)
    mma_m, mma_n, use_2cta, cluster = _ag_tile(n)
    local = x.contiguous() if backend == "cublas" else _pad_shards(x.contiguous(), 1, mma_m)
    padded = local.shape[0]
    ws = workspace("ag", group, padded, k, x, mma_m)
    gathered = ws.gathered[: padded * world]
    if backend == "cublas":
        out = x.new_empty((rows * world, n))
        _all_gather_matmul_cublas(local, weight, ws, rank, rows, out)
        return out

    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from sglang.kernels.ops.communication.cutlass_all_gather_gemm import (PersistentDenseGemmKernel, ReleaseFlagSet)
    out = x.new_empty((padded * world, n))
    a, b, c = _tensor(gathered), _tensor(weight), _tensor(out)
    flags = _tensor(ws.flags)
    main = torch.cuda.current_stream()
    stream = cuda.CUstream(main.cuda_stream)
    key = ("ag", x.device, x.dtype, k, n, world)
    if key not in _compiled:
        gemm = PersistentDenseGemmKernel(
            cutlass.Float32,
            use_2cta,
            (mma_m, mma_n),
            cluster,
            True,
            gated_a_load=True,
        )
        # Keep SMs available for the copy-stream flag publication kernel.
        fn = cute.compile(
            gemm,
            a,
            b,
            c,
            (ws.sms - 2) // (cluster[0] * cluster[1]),
            stream,
            rows_per_rank=cutlass.Int32(padded),
            gate_a_flags=flags,
        )
        flag_fn = cute.compile(ReleaseFlagSet(), flags, cutlass.Int32(0), stream)
        _compiled[key] = fn, flag_fn
    fn, flag_fn = _compiled[key]

    # First barrier protects the previous invocation's peer reads; the second
    # publishes the new local shard. Never reset flags while a peer uses them.
    ws.handle.barrier(channel=0)
    ws.storage[:padded].copy_(local)
    ws.flags.zero_()
    ws.handle.barrier(channel=0)
    gathered[rank * padded : (rank + 1) * padded].copy_(local)
    flag_fn(flags, cutlass.Int32(rank), stream)
    # Record this dependency BEFORE launching a GEMM that waits on copy flags.
    ws.copy_stream.wait_stream(main)
    fn(a, b, c, stream, rows_per_rank=cutlass.Int32(padded), gate_a_flags=flags)
    with torch.cuda.stream(ws.copy_stream):
        copy_stream = cuda.CUstream(ws.copy_stream.cuda_stream)
        size = padded * k * x.element_size()
        for step in range(1, world):
            peer = (rank + step) % world
            (status,) = cuda.cuMemcpyDtoDAsync(
                gathered.data_ptr() + peer * size,
                ws.handle.buffer_ptrs[peer],
                size,
                copy_stream,
            )
            if status != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"CUTLASS SP peer copy failed: {status}")
            flag_fn(flags, cutlass.Int32(peer), copy_stream)
    main.wait_stream(ws.copy_stream)
    return _unpad_shards(out, rows, world)


def matmul_reduce_scatter(
    x, weight, group, *, workspace: Callable[..., SPCollectiveGemmWorkspace]
):
    """reduce_scatter(x @ weight.T, SUM, dim=0), one fused GEMM-RS kernel."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    from sglang.kernels.ops.communication.cutlass_gemm_reduce_scatter import (
        Sm100PersistentDenseGemmReduceScatterLDMCKernel,
    )

    world, rank = _check_inputs(x, weight, group)
    _check_cutlass_device(x)
    if x.shape[0] % world:
        raise ValueError("GEMM-RS input rows must be padded to the TP world size")
    rows = x.shape[0] // world
    n, k = weight.shape
    if rows == 0:
        return x.new_empty((0, n))
    mma_m, mma_n, use_2cta, cluster = _rs_tile(n)
    cta_m = mma_m // (2 if use_2cta else 1)
    padded_input = _pad_shards(x.contiguous(), world, cta_m)
    m = padded_input.shape[0]
    ws = workspace("rs", group, m, n, x, cta_m, (cta_m, mma_n))
    out = x.new_empty((m // world, n))
    args = dict(
        a=_tensor(padded_input),
        b=_tensor(weight),
        c=_tensor(ws.storage[:m]),
        comm_in_multicast_tensor=_tensor(ws.multicast[:m]),
        comm_out_unicast_tensor=_tensor(out),
        barrier_flag_unicast=_tensor(ws.flags),
        barrier_flag_multicast=_tensor(ws.flag_multicast),
        barrier_flag_unicast_per_peer=tuple(_tensor(t) for t in ws.peer_flags),
        stream=cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    key = ("rs", x.device, x.dtype, k, n, world, rank)
    if key not in _compiled:
        dtype = cutlass.BFloat16 if x.dtype == torch.bfloat16 else cutlass.Float16
        gemm = Sm100PersistentDenseGemmReduceScatterLDMCKernel(
            cutlass.Float32,
            dtype,
            use_2cta,
            (mma_m, mma_n),
            cluster,
            True,
            rank,
            world,
        )
        gemm.can_implement((m, n, k, 1), dtype, dtype, "k", "k", "n")
        _compiled[key] = cute.compile(
            gemm,
            **args,
            max_active_clusters=ws.sms // (cluster[0] * cluster[1]),
        )
    # The kernel's exit-flag offsets depend on M. Even after this rank exits,
    # a peer may still be resetting its previous exit slots. A changed M can
    # reuse those slots as producer flags, so fence ALL peers before reuse.
    ws.handle.barrier(channel=0)
    _compiled[key](**args)
    return out[:rows]
