"""One TP rank's column slice or token row block of a replicated bf16 linear (or of an FP32-out
``torch.mm``) with the full product's cuBLASLt plan (why exact: ``column_slice_linear.cuh``). Callers
check it with the ``verify_*`` functions: cuBLASLt does not document it and torch must pick the same plan.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F

from sglang.kernels.jit.utils import cache_once, cuda_stubs_dir, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# cuBLASLt rejects bf16 operands below this alignment.
OPERAND_ALIGNMENT_BYTES = 16


@cache_once
def _jit_module() -> Module:
    cuda_lib_dir = os.path.dirname(cuda_stubs_dir())
    return load_jit(
        "column_slice_linear",
        cuda_files=["gemm/column_slice_linear.cuh"],
        cuda_wrappers=[
            ("run", "ColumnSliceLinear::run"),
            ("prepare", "ColumnSliceLinear::prepare"),
            ("run_f32", "RowBlockMatmulF32::run"),
            ("prepare_f32", "RowBlockMatmulF32::prepare"),
        ],
        extra_ldflags=[f"-L{cuda_lib_dir}", "-lcublasLt"],
    )


@cache_once
def cublas_workspace_bytes(device_index: int) -> int:
    """torch's cuBLAS workspace bound (``at::cuda::getChosenWorkspaceSize``), parsed from
    ``CUBLAS_WORKSPACE_CONFIG`` like torch; a wrong bound fails the startup check."""
    config = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if config:
        fields = [int(v) for v in config.split(":") if v]
        if fields and len(fields) % 2 == 0:
            return sum(
                size * count * 1024 for size, count in zip(fields[::2], fields[1::2])
            )
    if torch.cuda.get_device_capability(device_index)[0] >= 9:
        return 4096 * 8 * 1024
    return (4096 * 2 + 16 * 8) * 1024


def prepare_column_slice_linear(
    weight: torch.Tensor, world_size: int, num_tokens: int
) -> bool:
    """Plan the slice GEMM for ``num_tokens`` rows; False if cuBLASLt has no plan (never raises)."""
    full_n, k = weight.shape
    return bool(
        _jit_module().prepare(
            weight.device.index,
            int(num_tokens),
            int(num_tokens),
            full_n,
            full_n // world_size,
            k,
            cublas_workspace_bytes(weight.device.index),
        )
    )


def column_slice_linear(
    x: torch.Tensor, weight: torch.Tensor, rank: int, world_size: int
) -> torch.Tensor:
    """Columns ``[rank * n, (rank + 1) * n)`` of ``F.linear(x, weight)``, ``n = N / world_size``;
    ``x`` contiguous ``[M, K]``, ``weight`` the full contiguous ``[N, K]``, bf16, CUDA, 16-byte aligned."""
    full_n = weight.shape[0]
    n = full_n // world_size
    out = torch.empty((x.shape[0], n), dtype=x.dtype, device=x.device)
    _jit_module().run(
        x,
        weight[rank * n : (rank + 1) * n],
        out,
        x.shape[0],
        full_n,
        cublas_workspace_bytes(x.device.index),
    )
    return out


def verify_column_slice_linear(
    weight: torch.Tensor, world_size: int, num_tokens: Iterable[int]
) -> List[int]:
    """Token counts at which every rank's slice equals ``F.linear``'s columns bitwise (real weight)."""
    passed = []
    n = weight.shape[0] // world_size
    generator = torch.Generator(device=weight.device)
    for m in sorted(set(int(m) for m in num_tokens)):
        if not prepare_column_slice_linear(weight, world_size, m):
            continue
        generator.manual_seed(m)
        x = torch.randn(
            (m, weight.shape[1]),
            generator=generator,
            device=weight.device,
            dtype=weight.dtype,
        )
        full = F.linear(x, weight)
        if all(
            torch.equal(
                column_slice_linear(x, weight, rank, world_size),
                full[:, rank * n : (rank + 1) * n],
            )
            for rank in range(world_size)
        ):
            passed.append(m)
        del x, full
    return passed


def prepare_row_block_linear(weight: torch.Tensor, num_tokens: int, rows: int) -> bool:
    """Plan ``row_block_linear``; False if cuBLASLt has no plan (never raises)."""
    full_n, k = weight.shape
    return bool(
        _jit_module().prepare(
            weight.device.index,
            int(rows),
            int(num_tokens),
            full_n,
            full_n,
            k,
            cublas_workspace_bytes(weight.device.index),
        )
    )


def row_block_linear(
    x_rows: torch.Tensor, weight: torch.Tensor, num_tokens: int
) -> torch.Tensor:
    """Rows of ``F.linear(x, weight)`` for ``x_rows``, a row block of a ``num_tokens``-row ``x``, with the
    full product's plan (bit-identical wherever verified). ``x_rows`` contiguous ``[rows, K]`` (padding rows
    give unspecified outputs), ``weight`` contiguous ``[N, K]``; bf16, CUDA, 16-byte aligned."""
    out = torch.empty(
        (x_rows.shape[0], weight.shape[0]), dtype=x_rows.dtype, device=x_rows.device
    )
    _jit_module().run(
        x_rows,
        weight,
        out,
        int(num_tokens),
        weight.shape[0],
        cublas_workspace_bytes(x_rows.device.index),
    )
    return out


def verify_row_block_linear(
    weight: torch.Tensor, blocks: Iterable[Tuple[int, int]]
) -> List[Tuple[int, int]]:
    """``(num_tokens, rows)`` pairs at which every row block gives ``F.linear``'s rows bitwise (real weight)."""
    passed = []
    generator = torch.Generator(device=weight.device)
    for m, rows in sorted(set((int(m), int(r)) for m, r in blocks)):
        if not prepare_row_block_linear(weight, m, rows):
            continue
        generator.manual_seed(m)
        x = torch.randn(
            (m, weight.shape[1]),
            generator=generator,
            device=weight.device,
            dtype=weight.dtype,
        )
        full = F.linear(x, weight)
        if all(
            torch.equal(
                row_block_linear(_padded_block(x, start, rows), weight, m)[
                    : min(rows, m - start)
                ],
                full[start : start + rows],
            )
            for start in range(0, m, rows)
        ):
            passed.append((m, rows))
        del x, full
    return passed


def prepare_row_block_mm_f32(weight: torch.Tensor, num_tokens: int, rows: int) -> bool:
    """Plan ``row_block_mm_f32``; False if cuBLASLt has no plan (never raises)."""
    k, n = weight.shape
    return bool(
        _jit_module().prepare_f32(
            weight.device.index,
            int(rows),
            int(num_tokens),
            n,
            k,
            cublas_workspace_bytes(weight.device.index),
        )
    )


def row_block_mm_f32(
    x_rows: torch.Tensor,
    weight: torch.Tensor,
    num_tokens: int,
    accumulate_into: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Rows of ``torch.mm(x, weight, out_dtype=torch.float32)`` for ``x_rows``, a row block of a
    ``num_tokens``-row ``x``, with the full product's plan; with ``accumulate_into`` (FP32 ``[rows, N]``) the
    rows of ``torch.addmm(acc, x, weight, out_dtype=torch.float32)``, in place. ``x_rows`` contiguous bf16
    ``[rows, K]`` (padding rows give unspecified outputs), ``weight`` contiguous bf16 ``[K, N]``, 16-byte aligned."""
    out = accumulate_into
    if out is None:
        out = torch.empty(
            (x_rows.shape[0], weight.shape[1]),
            dtype=torch.float32,
            device=x_rows.device,
        )
    _jit_module().run_f32(
        x_rows,
        weight,
        out,
        int(num_tokens),
        accumulate_into is not None,
        cublas_workspace_bytes(x_rows.device.index),
    )
    return out


def verify_row_block_split2_mm(
    hi: torch.Tensor, lo: torch.Tensor, blocks: Iterable[Tuple[int, int]]
) -> List[Tuple[int, int]]:
    """``(num_tokens, rows)`` pairs at which every row block gives, bitwise, ``acc = mm(x, hi)`` then
    ``addmm(acc, x, lo, out=acc)`` in FP32 (real ``[K, N]`` weights, planned for both)."""
    passed = []
    generator = torch.Generator(device=hi.device)
    for m, rows in sorted(set((int(m), int(r)) for m, r in blocks)):
        if not prepare_row_block_mm_f32(hi, m, rows):
            continue
        generator.manual_seed(m)
        x = torch.randn(
            (m, hi.shape[0]), generator=generator, device=hi.device, dtype=hi.dtype
        )
        full = torch.mm(x, hi, out_dtype=torch.float32)
        torch.addmm(full, x, lo, out_dtype=torch.float32, out=full)
        exact = True
        for start in range(0, m, rows):
            block = _padded_block(x, start, rows)
            acc = row_block_mm_f32(block, hi, m)
            row_block_mm_f32(block, lo, m, accumulate_into=acc)
            exact &= torch.equal(
                acc[: min(rows, m - start)], full[start : start + rows]
            )
        if exact:
            passed.append((m, rows))
        del x, full
    return passed


def _padded_block(x: torch.Tensor, start: int, rows: int) -> torch.Tensor:
    """Rows ``[start, start + rows)`` of ``x``, zero-padded; copies only a short last block."""
    block = x[start : start + rows]
    if block.shape[0] == rows and block.data_ptr() % OPERAND_ALIGNMENT_BYTES == 0:
        return block
    padded = block.new_zeros((rows, x.shape[1]))
    padded[: block.shape[0]] = block
    return padded
