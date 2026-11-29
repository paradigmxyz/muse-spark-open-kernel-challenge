"""Fuse global-to-local expert lookup with preservation of negative route IDs."""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _map_topk_ids_kernel(ids_ptr, mapping_ptr, output_ptr, numel, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ids = tl.load(ids_ptr + offsets, mask=offsets < numel, other=-1)
    local_ids = tl.load(mapping_ptr + ids, mask=(offsets < numel) & (ids >= 0), other=-1)
    tl.store(output_ptr + offsets, local_ids, mask=offsets < numel)


@triton.jit
def _map_placed_topk_ids_kernel(
    ids_ptr,
    placement_ptr,
    mapping_ptr,
    output_ptr,
    numel,
    BLOCK: tl.constexpr,
    STRIDE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ids = tl.load(ids_ptr + offsets, mask=offsets < numel, other=-1)
    valid = (offsets < numel) & (ids >= 0)
    # logical expert -> its physical slot (first column of the placement rows)
    physical = tl.load(placement_ptr + ids * STRIDE, mask=valid, other=-1)
    local_ids = tl.load(mapping_ptr + physical, mask=valid & (physical >= 0), other=-1)
    tl.store(output_ptr + offsets, local_ids, mask=offsets < numel)


def map_topk_ids(
    topk_ids: torch.Tensor,
    local_expert_mapping: torch.Tensor,
    placement: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Map contiguous CUDA IDs; nonnegative IDs must index the mapping table.

    With ``placement`` (``[num_logical, width]``, first column the physical
    expert of every logical one) the IDs are logical.
    """
    output = torch.empty_like(topk_ids, dtype=local_expert_mapping.dtype)
    numel = topk_ids.numel()
    if numel:
        with torch.cuda.device(topk_ids.device):
            grid = (triton.cdiv(numel, 256),)
            if placement is None:
                _map_topk_ids_kernel[grid](
                    topk_ids, local_expert_mapping, output, numel, BLOCK=256, num_warps=4
                )
            else:
                _map_placed_topk_ids_kernel[grid](
                    topk_ids,
                    placement,
                    local_expert_mapping,
                    output,
                    numel,
                    BLOCK=256,
                    STRIDE=placement.stride(0),
                    num_warps=4,
                )
    return output
