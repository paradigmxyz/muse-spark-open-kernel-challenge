"""Fuse global-to-local expert mapping while preserving dropped routes."""

import torch
import triton
import triton.language as tl


@triton.jit
def _map_local_experts_kernel(
    ids,
    mapping,
    output,
    count,
    width: tl.constexpr,
    row_stride: tl.constexpr,
    col_stride: tl.constexpr,
    map_stride: tl.constexpr,
    map_size: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    present = offset < count
    expert = tl.load(
        ids + (offset // width) * row_stride + (offset % width) * col_stride,
        mask=present,
        other=-1,
    )
    valid = present & (expert >= 0)
    in_range = expert < map_size
    tl.device_assert(~valid | in_range, "global expert ID exceeds mapping size")
    local = tl.load(mapping + expert * map_stride, mask=valid & in_range, other=-1)
    tl.store(output + offset, local, mask=present)


def map_local_experts(ids: torch.Tensor, mapping: torch.Tensor) -> torch.Tensor:
    output = torch.empty(ids.shape, dtype=mapping.dtype, device=ids.device)
    count = ids.numel()
    if count:
        with torch.cuda.device(ids.device):
            _map_local_experts_kernel[(triton.cdiv(count, 256),)](
                ids,
                mapping,
                output,
                count,
                ids.shape[1],
                ids.stride(0),
                ids.stride(1),
                mapping.stride(0),
                mapping.numel(),
                BLOCK=256,
                num_warps=4,
                debug=True,
            )
    return output
