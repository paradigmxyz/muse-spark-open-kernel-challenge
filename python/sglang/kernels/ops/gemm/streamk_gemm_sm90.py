"""Stream-K GEMMs for decode-sized batches on SM90 (Hopper).

out[M, N] = x[M, K] @ W[N, K]^T (+ x @ lo[N, K]^T) with FP32 accumulation,
for the shapes in _CONFIGS:
BF16 operands, or FP32 operands multiplied in TF32 where torch's float32 matmul
precision lets cuBLAS do so.
At these M the time is mostly the weight read.
The kernel distributes output tiles and K blocks across a bounded grid:
- The work is (M tile, N tile, K block) units.
  Programs take contiguous, nearly equal runs of units (stream-K).
  The configuration may instead assign one whole output tile per program.
- A program whose run covers only part of a tile's K range adds its FP32 partial sums
  into a workspace.
  The last program to finish the tile (an arrival counter) writes the output and zeroes
  its workspace tile and counter, so it is one launch with no memset or second
  reduction kernel.
- x and W are read through TMA tensor descriptors; rows past M read as zeros.
- SWAP computes the tile transposed, W x^T,
  so the weight tile is the wgmma's 64-row operand when M is small.
The optional second weight `lo` serves an FP32 matrix stored as a BF16 hi + lo pair
(the router's logits): both products accumulate in FP32 and are added, as torch.mm on
the pair does.
Partial sums meet through atomics, so the summation order, unlike the precision,
differs from cuBLAS's and from run to run.
"""

import functools
from typing import Optional

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

# ints between tile counters: one 128-byte line each,
# so arrivals at different tiles do not queue on one line
CNT_STRIDE = tl.constexpr(32)

# (N, K, operand dtype, with lo): ((largest M, (BLOCK_M, BLOCK_N, BLOCK_K, warps,
# stages, programs per SM, SWAP)), ...) for H200;
# a call takes the first entry whose largest M is at least its M.
# Programs per SM 0: one program per output tile over all of K, so no partial sums.
# Programs per SM -1: use tiles * clamp(SMs // tiles, 1, K // BLOCK_K) programs.
# Each tile's K-block runs may differ in length by one block.
# Shapes and M not listed stay on cuBLAS, which is as fast there.
_CONFIGS = {
    (2304, 8192, torch.bfloat16, False): (
        (8, (16, 64, 256, 4, 4, -1, True)),
        (16, (16, 64, 128, 4, 6, -1, True)),
        (32, (32, 64, 256, 4, 4, -1, True)),
        (128, (128, 64, 64, 4, 8, -1, False)),
    ),
    (8192, 1024, torch.bfloat16, False): (
        (16, (16, 64, 256, 4, 3, 0, True)),
        (32, (32, 64, 256, 4, 4, 0, True)),
        (128, (64, 128, 64, 4, 8, -1, False)),
    ),
    (4096, 8192, torch.bfloat16, False): (
        (16, (16, 64, 128, 4, 8, 0, True)),
        (32, (32, 64, 128, 4, 8, 0, True)),
        (128, (64, 64, 64, 4, 12, 0, False)),
        (256, (64, 128, 64, 4, 8, -1, False)),
    ),
    (256, 8192, torch.bfloat16, True): (
        (16, (16, 64, 128, 4, 4, 1, True)),
        (32, (32, 64, 128, 4, 4, -1, True)),
        (256, (64, 64, 128, 4, 4, -1, False)),
    ),
    # The same FP32 matrix read whole: its bytes per K block equal the hi + lo pair's.
    (256, 8192, torch.float32, False): ((8, (16, 64, 128, 4, 4, 1, True)),),
}

_workspaces = {}  # (device index, stream) -> (FP32 partial sums, int32 tile counters)
_retired = (
    []
)  # replaced workspaces, which CUDA graphs captured before may still address
# Keys (device index, config, dtype, with lo, out dtype) of the kernels already loaded
_launched = set()


@triton.jit
def _finish_tile(
    acc,
    out_ptr,
    ws_ptr,
    cnt_ptr,
    offs_m,
    offs_n,
    M,
    N,
    tile,
    count,
    kb_per_tile,
    TRANS: tl.constexpr,
):
    """Writes acc, one tile's sum over `count` of its `kb_per_tile` K blocks;
    TRANS: acc is [BLOCK_N, BLOCK_M].

    A whole tile is stored directly.
    A part is added into ws; the program that brings the tile's counter to kb_per_tile
    writes the total and zeroes its ws tile and counter.
    """
    if TRANS:
        mask = (offs_n[:, None] < N) & (offs_m[None, :] < M)
        idx = offs_m[None, :] * N + offs_n[:, None]
    else:
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        idx = offs_m[:, None] * N + offs_n[None, :]
    if count == kb_per_tile:
        tl.store(out_ptr + idx, acc.to(out_ptr.dtype.element_ty), mask=mask)
    else:
        tl.atomic_add(ws_ptr + idx, acc, mask=mask, sem="relaxed")
        # every thread's adds are issued before the counter's release
        tl.debug_barrier()
        arrived = tl.atomic_add(cnt_ptr + tile * CNT_STRIDE, count, sem="acq_rel")
        if arrived + count == kb_per_tile:
            # Read through L2, where the adds were performed.
            # The barrier keeps every zero below every read,
            # as the load's and the store's layouts can give an element to another
            # thread.
            total = tl.load(ws_ptr + idx, mask=mask, cache_modifier=".cg")
            tl.debug_barrier()
            tl.store(ws_ptr + idx, tl.zeros_like(acc), mask=mask)
            tl.store(out_ptr + idx, total.to(out_ptr.dtype.element_ty), mask=mask)
            tl.store(cnt_ptr + tile * CNT_STRIDE, 0)


@triton.jit(do_not_specialize=["M"])
def _streamk_gemm(
    x_desc,
    w_desc,
    lo_desc,
    out_ptr,
    ws_ptr,
    cnt_ptr,
    M,
    N,
    K,
    HAS_LO: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SWAP: tl.constexpr,
):
    pid = tl.program_id(0)
    progs = tl.num_programs(0)
    kb_per_tile = K // BLOCK_K
    tiles_m = tl.cdiv(M, BLOCK_M)
    units = tiles_m * tl.cdiv(N, BLOCK_N) * kb_per_tile
    u = pid * units // progs
    end = (pid + 1) * units // progs
    while u < end:
        # M tiles fastest,
        # so the M tiles of one weight slice run together and share it in L2
        tile = u // kb_per_tile
        kb0 = u - tile * kb_per_tile
        count = tl.minimum(kb_per_tile - kb0, end - u)
        pid_n = tile // tiles_m
        off_m = (tile - pid_n * tiles_m) * BLOCK_M
        off_n = pid_n * BLOCK_N
        if SWAP:
            acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
            acc_lo = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
        else:
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            acc_lo = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for i in range(0, count):
            off_k = (kb0 + i) * BLOCK_K
            x = x_desc.load([off_m, off_k])
            w = w_desc.load([off_n, off_k])
            # input_precision applies to FP32 operands only: TF32,
            # as cuBLAS under torch's "high" float32 matmul precision
            acc = (
                tl.dot(w, tl.trans(x), acc, input_precision="tf32")
                if SWAP
                else tl.dot(x, tl.trans(w), acc, input_precision="tf32")
            )
            if HAS_LO:
                lo = lo_desc.load([off_n, off_k])
                acc_lo = (
                    tl.dot(lo, tl.trans(x), acc_lo)
                    if SWAP
                    else tl.dot(x, tl.trans(lo), acc_lo)
                )
        if HAS_LO:
            acc += acc_lo
        offs_m = off_m + tl.arange(0, BLOCK_M)
        offs_n = off_n + tl.arange(0, BLOCK_N)
        _finish_tile(
            acc,
            out_ptr,
            ws_ptr,
            cnt_ptr,
            offs_m,
            offs_n,
            M,
            N,
            tile,
            count,
            kb_per_tile,
            TRANS=SWAP,
        )
        u += count


@functools.lru_cache(maxsize=None)
def _device_info(index: int):
    """(whether the device is an NVIDIA SM90, its SM count)."""
    props = torch.cuda.get_device_properties(index)
    return (
        torch.version.cuda is not None and (props.major, props.minor) == (9, 0),
        props.multi_processor_count,
    )


def _tma_ok(t: torch.Tensor) -> bool:
    """Check this GEMM's 2D row-major TMA layout.

    The base address and row stride must be multiples of 16 bytes.
    """
    return (
        t.dim() == 2
        and t.stride(1) == 1
        and t.data_ptr() % 16 == 0
        and (t.stride(0) * t.element_size()) % 16 == 0
    )


def _config(m: int, n: int, k: int, dtype: torch.dtype, has_lo: bool):
    for max_m, cfg in _CONFIGS.get((n, k, dtype, has_lo), ()):
        if m <= max_m:
            return cfg
    return None


def _grid(m: int, n: int, k: int, cfg, sms: int) -> int:
    block_m, block_n, block_k, per_sm = cfg[0], cfg[1], cfg[2], cfg[5]
    tiles = triton.cdiv(m, block_m) * triton.cdiv(n, block_n)
    if per_sm == 0:
        return tiles
    if per_sm == -1:
        return tiles * max(1, min(k // block_k, sms // tiles))
    return max(1, min(tiles * (k // block_k), per_sm * sms))


def _workspace(device: torch.device, elems: int, tiles: int):
    """FP32 partial sums and tile counters, zero between calls; per stream,
    so calls on concurrent streams never share them.

    Grown outside graph capture only (None inside one): the capture's warm-up runs,
    on the same stream, size it first.
    """
    key = (device.index, torch.cuda.current_stream(device).cuda_stream)
    ws = _workspaces.get(key)
    if ws is None or ws[0].numel() < elems or ws[1].numel() < tiles * CNT_STRIDE.value:
        if torch.cuda.is_current_stream_capturing():
            return None
        if ws is not None:
            _retired.append(ws)
            elems, tiles = max(elems, ws[0].numel()), max(
                tiles, ws[1].numel() // CNT_STRIDE.value
            )
        ws = (
            torch.zeros(elems, dtype=torch.float32, device=device),
            torch.zeros(tiles * CNT_STRIDE.value, dtype=torch.int32, device=device),
        )
        _workspaces[key] = ws
    return ws


def gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    lo: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Optional[torch.Tensor]:
    """x [M, K] @ w [N, K]^T (+ x @ lo^T) in out_dtype,
    or None where this kernel does not cover the shape, dtype, device or layout.

    BF16 x and w (and lo); or FP32 x and w, in TF32 as torch.mm would,
    so None under torch's "highest" float32 matmul precision.
    """
    if (
        not x.is_cuda
        or x.dim() != 2
        or w.dim() != 2
        or x.dtype != w.dtype
        or x.dtype not in (torch.bfloat16, torch.float32)
    ):
        return None
    if x.dtype == torch.float32 and (
        lo is not None or torch.get_float32_matmul_precision() == "highest"
    ):
        return None
    m, k = x.shape
    n = w.shape[0]
    cfg = _config(m, n, k, x.dtype, lo is not None)
    if cfg is None or m == 0 or w.shape[1] != k or not _device_info(x.device.index)[0]:
        return None
    if not (
        _tma_ok(x)
        and _tma_ok(w)
        and (
            lo is None
            or (lo.dtype == torch.bfloat16 and lo.shape == w.shape and _tma_ok(lo))
        )
    ):
        return None
    block_m, block_n, block_k, warps, stages, per_sm, swap = cfg
    key = (x.device.index, cfg, x.dtype, lo is not None, out_dtype)
    if key not in _launched and torch.cuda.is_current_stream_capturing():
        # never compile or load a kernel inside a graph capture;
        # the warm-up runs before it launch it first
        return None
    if k % block_k:
        return None
    ws = _workspace(x.device, m * n, triton.cdiv(m, block_m) * triton.cdiv(n, block_n))
    if ws is None:
        return None
    ws, cnt = ws
    grid = _grid(m, n, k, cfg, _device_info(x.device.index)[1])
    out = torch.empty((m, n), dtype=out_dtype, device=x.device)
    x_desc = TensorDescriptor.from_tensor(x, [block_m, block_k])
    w_desc = TensorDescriptor.from_tensor(w, [block_n, block_k])
    lo_desc = (
        TensorDescriptor.from_tensor(lo, [block_n, block_k])
        if lo is not None
        else w_desc
    )
    _streamk_gemm[(grid,)](
        x_desc,
        w_desc,
        lo_desc,
        out,
        ws,
        cnt,
        m,
        n,
        k,
        HAS_LO=lo is not None,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        SWAP=swap,
        num_warps=warps,
        num_stages=stages,
    )
    _launched.add(key)
    return out
