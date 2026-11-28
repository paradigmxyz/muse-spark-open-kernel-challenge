"""A reduce-scatter that returns an all-reduce's bits.

``all_reduce(x)[rank's rows]`` moves every rank's whole tensor around the ring
twice. Here every rank copies only each peer's rows into that peer's landing
buffer (which it has mapped), and each rank adds the ``world`` versions of its
own rows itself, element by element the way the all-reduce would have
(:mod:`sglang.kernels.ops.communication.sp_reduce_order`): half the bytes, the
same sums bit for bit. :func:`fold_rows` is the local half: it adds any range
of rows in the full tensor's order, so rows delivered in blocks can be reduced
block by block. The landing buffer comes from
``sglang.srt.layers.communication.sp_reduce_scatter_workspace`` (``workspace``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from sglang.kernels.ops.communication.sp_reduce_order import MAX_WORLD, ReduceOrder

if TYPE_CHECKING:
    from sglang.srt.layers.communication.sp_reduce_scatter_workspace import (
        SPReduceScatterWorkspace,
    )

# Elements per kernel program: half a 4 KiB page of every plane.
_BLOCK = 1024


@triton.jit
def _bf16_to_float(bits):
    # Exact: the 16 bits are the float's upper half.
    wide = bits.to(tl.uint16, bitcast=True).to(tl.uint32)
    return (wide << 16).to(tl.uint32).to(tl.float32, bitcast=True)


@triton.jit
def _add_as_bf16(a, b):
    # One step of the all-reduce: add in FP32, round to bf16 (to nearest, ties
    # to even). The result stays an FP32 holding a bf16 value.
    total = (a + b).to(tl.uint32, bitcast=True)
    tie_to_even = (total >> 16) & 1
    rounded = (((total + 0x7FFF + tie_to_even) >> 16) << 16).to(tl.uint32)
    is_nan = (total & 0x7FFFFFFF) > 0x7F800000
    quiet_nan = (total | 0x00400000).to(tl.uint32)
    return tl.where(is_nan, quiet_nan, rounded).to(tl.float32, bitcast=True)


@triton.jit
def _pick(i: tl.constexpr, r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13):
    # Register i of an addition program (i is fixed at compile time).
    x = r0
    if i == 1: x = r1
    if i == 2: x = r2
    if i == 3: x = r3
    if i == 4: x = r4
    if i == 5: x = r5
    if i == 6: x = r6
    if i == 7: x = r7
    if i == 8: x = r8
    if i == 9: x = r9
    if i == 10: x = r10
    if i == 11: x = r11
    if i == 12: x = r12
    if i == 13: x = r13
    return x  # fmt: skip


@triton.jit
def _add(a: tl.constexpr, b: tl.constexpr, r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13):
    return _add_as_bf16(
        _pick(a, r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13),
        _pick(b, r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13),
    )  # fmt: skip


@triton.jit
def _plane(
    planes, leaves, program, k: tl.constexpr, plane_elements, offsets, mask,
    WORLD: tl.constexpr, UNIFORM: tl.constexpr,
):  # fmt: skip
    # The k-th rank of an element's addition program, as FP32.
    if UNIFORM:
        rank = tl.load(leaves + program * WORLD + k).to(tl.int64)
    else:
        rank = tl.load(leaves + program * WORLD + k, mask=mask, other=0).to(tl.int64)
    return _bf16_to_float(
        tl.load(planes + rank * plane_elements + offsets, mask=mask, other=0)
    )


@triton.jit(
    do_not_specialize=[
        "num_elements",
        "first_element",
        "plane_elements",
        "cell_elements",
        "shape_id",
    ]
)
def _sum_kernel(
    planes,  # int16 view of [world, plane_elements] bf16
    out,  # int16 view of [num_elements] bf16
    cell_order,  # uint8 [cells of the full tensor]: the cell's program
    program_shape,  # uint8 [programs]: the program's shape
    leaves,  # int32 [programs, WORLD]: the ranks in the shape's order
    num_elements,
    first_element,  # of the full tensor
    plane_elements,
    cell_elements,
    shape_id,  # the shape this launch sums
    WORLD: tl.constexpr,
    # The shape: step i adds registers A_i and B_i into register 8 + i;
    # register k < WORLD is the k-th rank of the element's program.
    A0: tl.constexpr, B0: tl.constexpr, A1: tl.constexpr, B1: tl.constexpr,
    A2: tl.constexpr, B2: tl.constexpr, A3: tl.constexpr, B3: tl.constexpr,
    A4: tl.constexpr, B4: tl.constexpr, A5: tl.constexpr, B5: tl.constexpr,
    A6: tl.constexpr, B6: tl.constexpr,
    UNIFORM: tl.constexpr,
    BLOCK: tl.constexpr,
):  # fmt: skip
    start = tl.program_id(0).to(tl.int64) * BLOCK
    offsets = start + tl.arange(0, BLOCK)
    mask = offsets < num_elements
    if UNIFORM:
        program = tl.load(cell_order + (first_element + start) // cell_elements).to(tl.int64)
        mask = mask & (tl.load(program_shape + program) == shape_id)
    else:
        cell = (first_element + offsets) // cell_elements
        program = tl.load(cell_order + cell, mask=mask, other=0).to(tl.int64)
        mask = mask & (tl.load(program_shape + program, mask=mask, other=0) == shape_id)
    r0 = _plane(planes, leaves, program, 0, plane_elements, offsets, mask, WORLD, UNIFORM)
    r1 = _plane(planes, leaves, program, 1, plane_elements, offsets, mask, WORLD, UNIFORM)
    r2 = _plane(planes, leaves, program, 2, plane_elements, offsets, mask, WORLD, UNIFORM)
    r3 = _plane(planes, leaves, program, 3, plane_elements, offsets, mask, WORLD, UNIFORM)
    r4 = r0
    r5 = r0
    r6 = r0
    r7 = r0
    if WORLD > 4:
        r4 = _plane(planes, leaves, program, 4, plane_elements, offsets, mask, WORLD, UNIFORM)
        r5 = _plane(planes, leaves, program, 5, plane_elements, offsets, mask, WORLD, UNIFORM)
        r6 = _plane(planes, leaves, program, 6, plane_elements, offsets, mask, WORLD, UNIFORM)
        r7 = _plane(planes, leaves, program, 7, plane_elements, offsets, mask, WORLD, UNIFORM)
    r8 = _add(A0, B0, r0, r1, r2, r3, r4, r5, r6, r7, r0, r0, r0, r0, r0, r0)
    r9 = _add(A1, B1, r0, r1, r2, r3, r4, r5, r6, r7, r8, r0, r0, r0, r0, r0)
    total = _add(A2, B2, r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r0, r0, r0, r0)
    if WORLD > 4:
        r10 = total
        r11 = _add(A3, B3, r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r0, r0, r0)
        r12 = _add(A4, B4, r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r0, r0)
        r13 = _add(A5, B5, r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r0)
        total = _add(A6, B6, r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13)
    result = (total.to(tl.uint32, bitcast=True) >> 16).to(tl.uint16)
    tl.store(out + offsets, result.to(tl.int16, bitcast=True), mask=mask)


def fold_rows(
    order: ReduceOrder,
    planes: torch.Tensor,
    first_row: int,
    num_rows: int,
    out: torch.Tensor,
    plane_row: int = 0,
) -> torch.Tensor:
    """Add the ranks' versions of rows ``[first_row, first_row + num_rows)`` of
    the full tensor the way the all-reduce adds those elements.
    """
    world, capacity_rows, width = planes.shape
    if (
        planes.dtype != torch.bfloat16
        or out.dtype != torch.bfloat16
        or not planes.is_contiguous()
        or not out.is_contiguous()
        or world != order.world
        or world not in (4, 8)
        or out.shape != (num_rows, width)
        or plane_row + num_rows > capacity_rows
        or (first_row + num_rows) * width > order.num_elements
    ):
        raise ValueError("fold_rows: planes / out do not match the reduce order")
    num_elements = num_rows * width
    if not num_elements:
        return out
    grid = (triton.cdiv(num_elements, _BLOCK),)
    uniform = order.cell_elements % _BLOCK == 0 and (first_row * width) % _BLOCK == 0
    for shape_id, shape in enumerate(order.shapes):
        steps = shape + (0,) * (2 * (MAX_WORLD - 1) - len(shape))
        _sum_kernel[grid](
            planes.view(-1).view(torch.int16)[plane_row * width :],
            out.view(-1).view(torch.int16),
            order.cell_order,
            order.program_shape,
            order.leaves,
            num_elements,
            first_row * width,
            capacity_rows * width,
            order.cell_elements,
            shape_id,
            world,
            *steps,
            UNIFORM=uniform,
            BLOCK=_BLOCK,
        )
    return out


def exact_reduce_scatter(
    partial: torch.Tensor,
    group,
    order: ReduceOrder,
    *,
    workspace: Callable[..., SPReduceScatterWorkspace],
) -> torch.Tensor:
    """``all_reduce(partial)[rank * rows : (rank + 1) * rows]`` for ``partial``
    ``[world * rows, width]`` bf16, bit for bit, given the all-reduce's
    ``order`` for this shape."""
    import cuda.bindings.driver as cuda

    world, rank = dist.get_world_size(group), dist.get_rank(group)
    partial = partial.contiguous()
    rows, width = partial.shape[0] // world, partial.shape[1]
    if partial.numel() != order.num_elements or partial.shape[0] % world:
        raise ValueError("exact_reduce_scatter: the order is for another shape")
    ws = workspace(group, rows, width, partial.dtype, partial.device)
    main = torch.cuda.current_stream()
    ws.handle.barrier(channel=0)
    ws.copy_stream.wait_stream(main)
    size = rows * width * partial.element_size()
    with torch.cuda.stream(ws.copy_stream):
        stream = cuda.CUstream(ws.copy_stream.cuda_stream)
        for step in range(1, world):
            peer = (rank + step) % world
            (status,) = cuda.cuMemcpyDtoDAsync(
                ws.handle.buffer_ptrs[peer] + rank * ws.plane_bytes,
                partial.data_ptr() + peer * size,
                size,
                stream,
            )
            if status != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"exact reduce-scatter: peer copy failed: {status}")
    ws.planes[rank, :rows].copy_(partial[rank * rows : (rank + 1) * rows])
    main.wait_stream(ws.copy_stream)
    ws.handle.barrier(channel=0)
    out = partial.new_empty((rows, width))
    return fold_rows(order, ws.planes, rank * rows, rows, out)
