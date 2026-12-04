"""Map global routing IDs to local experts in one launch."""

import torch
import triton
import triton.language as tl


@triton.jit
def _map_expert_ids_kernel(ids_ptr, map_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < numel
    ids = tl.load(ids_ptr + offsets, mask=valid, other=-1)
    # Dropped routes need no mapping-table access, including the all-dropped case.
    local = tl.load(map_ptr + ids, mask=valid & (ids >= 0), other=-1)
    tl.store(out_ptr + offsets, local, mask=valid)


def map_expert_ids(
    topk_ids: torch.Tensor, local_expert_mapping: torch.Tensor
) -> torch.Tensor:
    """Map contiguous integer IDs, preserving negative IDs as the -1 sentinel."""
    out = torch.empty(
        topk_ids.shape, dtype=local_expert_mapping.dtype, device=topk_ids.device
    )
    numel = topk_ids.numel()
    if numel:
        _map_expert_ids_kernel[(triton.cdiv(numel, 256),)](
            topk_ids, local_expert_mapping, out, numel, BLOCK=256
        )
    return out
