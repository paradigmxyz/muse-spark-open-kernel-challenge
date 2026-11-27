"""GEMM collectives for Blackwell prefill sequence parallelism.

Torch symmetric memory is used only to allocate/register NVLink-accessible
buffers. AG dispatches between a tile-gated CUTLASS GEMM and per-shard cuBLAS
GEMMs; RS uses a fused CUTLASS kernel.

The symmetric-memory workspaces are owned by
``sglang.srt.layers.communication.sp_collective_gemm_workspace``: each entry
point takes its getter as ``workspace`` and calls it with the tile-padded shape
``(kind, group, rows, width, x, row_align, flag_tile_mn)``.
"""

from __future__ import annotations

import logging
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


def _check_inputs(x, weight, group, *, allow_sm90=False):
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
    major = torch.cuda.get_device_capability(x.device)[0]
    if major != 10 and not (allow_sm90 and major == 9):
        raise ValueError("CUTLASS SP collectives require NVLink Blackwell GPUs")
    world = dist.get_world_size(group)
    if world not in (2, 4, 8):
        raise ValueError("CUTLASS SP collectives require 2, 4, or 8 ranks")
    return world, dist.get_rank(group)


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
    # Protect the previous invocation's peer reads, then publish the new shard.
    ws.handle.barrier(channel=0)
    ws.storage[:padded].copy_(local)
    from sglang.srt.environ import envs

    ev = envs.SGLANG_MUSE_SPARK_SP_AG_EVENTS.get()  # events, not flag memops (~15-20 us each in graph replay)
    if not ev:
        ws.flags.zero_()
    ws.handle.barrier(channel=0)
    # Capture the staging dependency before GEMMs wait on the copy stream.
    ws.copy_stream.wait_stream(main)
    size = padded * k * local.element_size()
    flag_base = ws.flags.data_ptr()
    flag_bytes = ws.flags.element_size()
    if ev and not hasattr(ws, "ready"):  # one event per peer, reused across calls
        ws.ready = [torch.cuda.Event() for _ in range(ws.world)]
    with torch.cuda.stream(ws.copy_stream):
        stream = cuda.CUstream(ws.copy_stream.cuda_stream)
        for step in range(1, ws.world):
            peer = (rank + step) % ws.world
            (status,) = cuda.cuMemcpyDtoDAsync(
                gathered.data_ptr() + peer * size,
                ws.handle.buffer_ptrs[peer],
                size,
                stream,
            )
            if status != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"SP cuBLAS peer copy failed: {status}")
            if ev:
                ws.ready[peer].record()
                continue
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
        if step and ev:
            main.wait_event(ws.ready[peer])
        elif step:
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
    main.wait_stream(ws.copy_stream)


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
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    from sglang.kernels.ops.communication.cutlass_all_gather_gemm import (
        PersistentDenseGemmKernel,
        ReleaseFlagSet,
    )

    if backend not in ("auto", "cutlass", "cublas"):
        raise ValueError(f"Unknown SP AG backend: {backend}")
    if torch.cuda.get_device_capability(x.device)[0] == 9:
        backend = "cublas"
    world, rank = _check_inputs(x, weight, group, allow_sm90=backend == "cublas")
    rows, k = x.shape
    n = weight.shape[0]
    if rows == 0:
        return x.new_empty((0, n))
    if backend == "auto":
        backend = "cublas" if _use_ag_cublas(x, world) else "cutlass"
    mma_m, mma_n, use_2cta, cluster = _ag_tile(n)
    local = _pad_shards(x.contiguous(), 1, mma_m)
    padded = local.shape[0]
    ws = workspace("ag", group, padded, k, x, mma_m)
    gathered = ws.gathered[: padded * world]
    if backend == "cublas":
        out = x.new_empty((rows * world, n))
        _all_gather_matmul_cublas(local, weight, ws, rank, rows, out)
        return out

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


def _sum_slots(recv: torch.Tensor) -> torch.Tensor:
    """[world, rows, n] -> [rows, n]: FP32 sum over the world dim in rank order, one pass, rounded once."""
    import triton
    import triton.language as tl

    global _sum_slots_kernel
    if _sum_slots_kernel is None:

        @triton.jit
        def kernel(src, out, numel, WORLD: tl.constexpr, BLOCK: tl.constexpr):
            offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = offs < numel
            acc = tl.zeros([BLOCK], dtype=tl.float32)
            for r in tl.static_range(WORLD):
                acc += tl.load(src + r * numel + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(out + offs, acc.to(out.dtype.element_ty), mask=mask)

        _sum_slots_kernel = kernel
    world, rows, n = recv.shape
    out = recv.new_empty((rows, n))
    numel = rows * n
    block = 4096
    _sum_slots_kernel[(triton.cdiv(numel, block),)](recv, out, numel, WORLD=world, BLOCK=block)
    return out


_sum_slots_kernel = None


def _matmul_reduce_scatter_ce(x, weight, group, workspace):
    """Hopper GEMM-RS: per-destination row-shard GEMMs, each pushed to its owner by a copy engine while
    the next GEMM runs, then an FP32 sum of the world partials on the owner."""
    import cuda.bindings.driver as cuda

    world, rank = _check_inputs(x, weight, group, allow_sm90=True)
    if x.shape[0] % world:
        raise ValueError("GEMM-RS input rows must be padded to the TP world size")
    rows = x.shape[0] // world
    n = weight.shape[0]
    if rows == 0:
        return x.new_empty((0, n))
    ws = workspace("rs_ce", group, rows, n, x)
    recv = ws.storage.view(-1)[: world * rows * n].view(world, rows, n)
    size = rows * n * x.element_size()
    staging = x.new_empty((world - 1, rows, n))
    weight_t = weight.t()
    main = torch.cuda.current_stream()
    ws.handle.barrier(channel=0)
    for i, step in enumerate(range(1, world)):
        peer = (rank + step) % world
        torch.mm(x[peer * rows : (peer + 1) * rows], weight_t, out=staging[i])
        stream = ws.copy_streams[i % len(ws.copy_streams)]
        stream.wait_stream(main)
        with torch.cuda.stream(stream):
            (status,) = cuda.cuMemcpyDtoDAsync(
                ws.handle.buffer_ptrs[peer] + rank * size,
                staging[i].data_ptr(),
                size,
                cuda.CUstream(stream.cuda_stream),
            )
            if status != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"SP GEMM-RS peer push failed: {status}")
    torch.mm(x[rank * rows : (rank + 1) * rows], weight_t, out=recv[rank])
    for stream in ws.copy_streams:
        main.wait_stream(stream)
    ws.handle.barrier(channel=0)
    return _sum_slots(recv)


_wg_ok = None
# weight address -> (weight, its copy kept on this rank or None). The copy is the peers' shards [world - 1, n, k],
# or with SGLANG_MUSE_SPARK_SP_RS_ONE_GEMM the whole weight [n, world * k], every rank's shard in rank order.
_wg_rep = {}


def _rs_wg(x, weight, group, workspace, keep=False):
    """The CE path's partials and owner sum, bit for bit, with each GEMM piece run by the owner of its rows: a
    peer's row shard and weight are pulled here (k * (rows + n) bytes, not rows * n) while earlier pieces run.
    A weight kept in _wg_rep is not pulled again: only the row shards move (k * rows bytes)."""
    import cuda.bindings.driver as cuda

    from sglang.srt.environ import envs

    world, rank = _check_inputs(x, weight, group, allow_sm90=True)
    rows = x.shape[0] // world
    n, k = weight.shape
    # Published [world * rows + n, k]: x, then the weight. The partials land in the CE path's slots.
    ws = workspace("rs_ce", group, rows + -(-n // world), k, x)
    recv = workspace("rs_ce", group, rows, n, x).storage.view(-1)[: world * rows * n].view(world, rows, n)
    pub = ws.storage.view(-1)[: (world * rows + n) * k].view(-1, k)
    rep = _wg_rep.get(weight.data_ptr(), (0, None))[1]
    wb = 0 if rep is not None else n * k * x.element_size()
    got = x.new_empty((world, rows + (n if wb else 0), k))
    xb = rows * k * x.element_size()
    ev = envs.SGLANG_MUSE_SPARK_SP_AG_EVENTS.get()
    if not hasattr(ws, "ready"):
        ws.ready = [torch.cuda.Event() for _ in range(world)]
        ws.flags = torch.zeros(world, dtype=torch.int32, device=x.device)
    flag = ws.flags.data_ptr()
    main, cs = torch.cuda.current_stream(), ws.copy_streams[0]
    ws.handle.barrier(channel=0)  # peers finished pulling the previous publication
    pub[: world * rows].copy_(x)
    if wb:
        pub[world * rows :].copy_(weight)
    ws.flags.zero_()
    ws.handle.barrier(channel=0)  # every rank has published
    cs.wait_stream(main)
    with torch.cuda.stream(cs):
        s = cuda.CUstream(cs.cuda_stream)
        for step in range(1, world):
            peer = (rank + step) % world
            src, dst = ws.handle.buffer_ptrs[peer], got[peer].data_ptr()
            st = [cuda.cuMemcpyDtoDAsync(dst, src + rank * xb, xb, s)]
            if wb:
                st.append(cuda.cuMemcpyDtoDAsync(dst + xb, src + world * xb, wb, s))
            if ev:
                ws.ready[peer].record()
            else:
                st.append(cuda.cuStreamWriteValue32(s, cuda.CUdeviceptr(flag + 4 * peer), 1, 0))
            if any(int(e) for (e,) in st):
                raise RuntimeError(f"SP GEMM-RS peer pull failed: {st}")
    s = cuda.CUstream(main.cuda_stream)
    for step in range(world):
        peer = (rank + step) % world
        a, w = got[peer, :rows], got[peer, rows:] if wb else rep[step - 1]
        if not step:
            a, w = x[rank * rows : (rank + 1) * rows], weight
        elif ev:
            main.wait_event(ws.ready[peer])
        else:
            (e,) = cuda.cuStreamWaitValue32(
                s, cuda.CUdeviceptr(flag + 4 * peer), 1, cuda.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_EQ
            )
            if int(e):
                raise RuntimeError(f"SP GEMM-RS readiness wait failed: {e}")
        torch.mm(a, w.t(), out=recv[peer])
    main.wait_stream(cs)
    if keep:
        _wg_rep[weight.data_ptr()] = weight, torch.stack([got[(rank + i) % world, rows:] for i in range(1, world)])
    return _sum_slots(recv)


def _row_piece(rows, world):
    """Rows per GEMM piece of the one-GEMM path: whole pieces of at least 512 rows, at most one per rank."""
    return -(-rows // max(1, min(world, rows // 512)))


def _rs_one_gemm(x, whole, group, workspace):
    """GEMM-RS with the whole weight kept on this rank: each rank's row shard for this rank is pulled into its k
    columns of one [rows, world * k] operand, and one K = world * k GEMM sums the world partials in FP32 and rounds
    once (the CE path rounds every partial to x's dtype, then their sum). Nothing [world, rows, n] is written or
    summed. The rows run in pieces, each GEMM starting once its piece has arrived."""
    import cuda.bindings.driver as cuda

    world, rank = dist.get_world_size(group), dist.get_rank(group)
    rows, k = x.shape[0] // world, x.shape[1]
    n = whole.shape[0]
    # The pulled path's workspace and publication layout; only the row shards are published here.
    ws = workspace("rs_ce", group, rows + -(-n // world), k, x)
    pub = ws.storage.view(-1)[: world * rows * k].view(world * rows, k)
    if not hasattr(ws, "ready"):  # the same fields as _rs_wg, which shares this workspace
        ws.ready = [torch.cuda.Event() for _ in range(world)]
        ws.flags = torch.zeros(world, dtype=torch.int32, device=x.device)
    a = x.new_empty((rows, world * k))
    out = x.new_empty((rows, n))
    size = x.element_size()
    piece = _row_piece(rows, world)
    main, cs = torch.cuda.current_stream(), ws.copy_streams[0]
    ws.handle.barrier(channel=0)  # peers finished pulling the previous publication
    pub.copy_(x)
    ws.handle.barrier(channel=0)  # every rank has published
    cs.wait_stream(main)
    with torch.cuda.stream(cs):
        copy = cuda.CUDA_MEMCPY2D()
        copy.srcMemoryType = copy.dstMemoryType = cuda.CUmemorytype.CU_MEMORYTYPE_DEVICE
        copy.srcPitch, copy.dstPitch, copy.WidthInBytes = k * size, world * k * size, k * size
        for i, r0 in enumerate(range(0, rows, piece)):
            copy.Height = min(piece, rows - r0)
            for step in range(world):
                peer = (rank + step) % world
                copy.srcDevice = cuda.CUdeviceptr(ws.handle.buffer_ptrs[peer] + (rank * rows + r0) * k * size)
                copy.dstDevice = cuda.CUdeviceptr(a[r0, peer * k :].data_ptr())
                (status,) = cuda.cuMemcpy2DAsync(copy, cuda.CUstream(cs.cuda_stream))
                if int(status):
                    raise RuntimeError(f"SP one-GEMM RS peer pull failed: {status}")
            ws.ready[i].record()
    for i, r0 in enumerate(range(0, rows, piece)):
        main.wait_event(ws.ready[i])
        torch.mm(a[r0 : r0 + piece], whole.t(), out=out[r0 : r0 + piece])
    main.wait_stream(cs)
    return out


def _synthetic_rows(shape, rank, dtype, device):
    t = torch.arange(shape[0] * shape[1], dtype=torch.float32, device=device)
    return t.mul_(0.37 + rank).sin_().to(dtype).view(shape)


def _keep_whole_weight(x, t, weight, group, workspace):
    """Keep the whole weight [n, world * k], gathered once with NCCL. True if this rank's shard sits in its own
    columns and the one-GEMM path on the synthetic rows t equals the same GEMM pieces on the same rows assembled
    here, bit for bit (the pulls)."""
    world, rank = dist.get_world_size(group), dist.get_rank(group)
    rows, (n, k) = x.shape[0] // world, weight.shape
    shards = weight.new_empty((world, n, k))
    dist.all_gather_into_tensor(shards, weight, group=group)
    whole = shards.permute(1, 0, 2).reshape(n, world * k)
    del shards
    _wg_rep[weight.data_ptr()] = weight, whole
    a = [_synthetic_rows(x.shape, r, x.dtype, x.device)[rank * rows : (rank + 1) * rows] for r in range(world)]
    a = torch.cat(a, dim=1)
    piece = _row_piece(rows, world)
    want = torch.cat([torch.mm(a[r0 : r0 + piece], whole.t()) for r0 in range(0, rows, piece)])
    placed = torch.equal(whole[:, rank * k : (rank + 1) * k], weight)
    return torch.equal(_rs_one_gemm(t, whole, group, workspace), want) and placed


def _keep_peer_shards(t, weight, group, workspace):
    """Keep the peers' shards [world - 1, n, k]. True if the kept copy reproduces the pulled result bit for bit."""
    args = weight, group, workspace
    try:
        pulled = _rs_wg(t, *args, keep=True)
    except Exception:  # this rank keeps nothing; its next call still pairs with the peers' barriers
        logging.getLogger(__name__).exception("SP reduce-scatter weight copy")
        pulled = None
    kept = _rs_wg(t, *args)
    return pulled is not None and torch.equal(pulled, kept)


def _rs_sm90(x, weight, group, workspace):
    global _wg_ok
    from sglang.srt.environ import envs

    world = dist.get_world_size(group)
    n, k = weight.shape
    args = weight, group, workspace
    if (
        _wg_ok is False
        or not 0 < envs.SGLANG_MUSE_SPARK_SP_RS_WG_MIN_ROWS.get() <= x.shape[0] // world
        or x.shape[0] % world
        or k * world > n
        or (_wg_ok is None and torch.cuda.is_current_stream_capturing())
    ):
        return _matmul_reduce_scatter_ce(x, *args)
    new = weight.data_ptr() not in _wg_rep and not torch.cuda.is_current_stream_capturing()
    log = logging.getLogger(__name__)
    if new or _wg_ok is None:
        t = _synthetic_rows(x.shape, dist.get_rank(group), x.dtype, x.device)
    if _wg_ok is None:
        # Once, eager, on every rank: both paths must agree bit for bit on a synthetic input, or CE stays.
        try:
            ok = torch.equal(_rs_wg(t, *args), _matmul_reduce_scatter_ce(t, *args))
        except Exception:  # the same failure on every rank leaves the collectives aligned; CE stays
            log.exception("SP weight-gathered reduce-scatter self-check")
            ok = False
        ok = torch.tensor([int(ok)], device=x.device)
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
        _wg_ok = bool(ok.item())
        log.warning("SP weight-gathered reduce-scatter: %s", "on" if _wg_ok else "OFF")
        if not _wg_ok:
            return _matmul_reduce_scatter_ce(x, *args)
    one = envs.SGLANG_MUSE_SPARK_SP_RS_ONE_GEMM.get()
    if new:
        # First eager use of a weight, the same on every rank: keep a copy while the budget lasts, and use it only
        # if it passes its check on every rank.
        used = sum(r.numel() for _, r in _wg_rep.values() if r is not None)
        copy = (world if one else world - 1) * n * k
        _wg_rep[weight.data_ptr()] = weight, None
        if (used + copy) * x.element_size() <= envs.SGLANG_MUSE_SPARK_SP_RS_WREP_MB.get() << 20:
            try:
                ok = _keep_whole_weight(x, t, *args) if one else _keep_peer_shards(t, *args)
            except Exception:
                log.exception("SP reduce-scatter weight copy")
                ok = False
            ok = torch.tensor([int(ok)], device=x.device)
            dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
            if not ok.item():
                _wg_rep[weight.data_ptr()] = weight, None
    kept = _wg_rep[weight.data_ptr()][1]
    if one and kept is not None:
        return _rs_one_gemm(x, kept, group, workspace)
    return _rs_wg(x, *args)


def matmul_reduce_scatter(
    x, weight, group, *, workspace: Callable[..., SPCollectiveGemmWorkspace]
):
    """reduce_scatter(x @ weight.T, SUM, dim=0), one fused GEMM-RS kernel."""
    import cuda.bindings.driver as cuda

    if torch.cuda.get_device_capability(x.device)[0] == 9:
        return _rs_sm90(x, weight, group, workspace)
    import cutlass
    import cutlass.cute as cute

    from sglang.kernels.ops.communication.cutlass_gemm_reduce_scatter import (
        Sm100PersistentDenseGemmReduceScatterLDMCKernel,
    )

    world, rank = _check_inputs(x, weight, group)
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
