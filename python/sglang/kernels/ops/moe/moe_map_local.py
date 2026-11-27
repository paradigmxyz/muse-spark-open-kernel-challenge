"""Map routed expert IDs in one launch, preserving dropped routes."""

import torch
import triton
import triton.language as tl


@triton.jit
def _map_local_experts_kernel(
    ids_ptr,
    mapping_ptr,
    out_ptr,
    numel,
    mapping_stride,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = offsets < numel
    expert = tl.load(ids_ptr + offsets, mask=active, other=-1)
    local = tl.load(
        mapping_ptr + expert * mapping_stride,
        mask=active & (expert >= 0),
        other=-1,
    )
    tl.store(out_ptr + offsets, local, mask=active)


def map_topk_ids_to_local_experts(
    topk_ids: torch.Tensor, local_expert_mapping: torch.Tensor
) -> torch.Tensor:
    """Map contiguous signed IDs using a 1D mapping on the same CUDA device.

    Nonnegative IDs index the mapping; negative IDs all produce -1. Output
    dtype follows the mapping, as in torch indexing followed by torch.where.
    """
    output = torch.empty_like(topk_ids, dtype=local_expert_mapping.dtype)
    numel = topk_ids.numel()
    if numel:
        _map_local_experts_kernel[(triton.cdiv(numel, 256),)](
            topk_ids,
            local_expert_mapping,
            output,
            numel,
            local_expert_mapping.stride(0),
            BLOCK=256,
        )
    return output
