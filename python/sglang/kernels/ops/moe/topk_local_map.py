"""Map routed expert IDs in one launch, preserving negative drop sentinels."""

import torch
import triton
import triton.language as tl


@triton.jit
def _map_topk_ids_kernel(
    ids_ptr, mapping_ptr, out_ptr, numel, num_experts, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < numel
    ids = tl.load(ids_ptr + offsets, mask=valid, other=-1)
    mapped = tl.load(
        mapping_ptr + tl.maximum(ids, 0),
        mask=valid & (ids >= 0) & (ids < num_experts),
        other=-1,
    )
    tl.store(out_ptr + offsets, mapped, mask=valid)


def map_topk_ids_to_local_experts(
    topk_ids: torch.Tensor, local_expert_mapping: torch.Tensor
) -> torch.Tensor:
    """Gather Muse Marlin routes, whose IDs are global experts or -1 padding.

    Bounds masks also keep malformed IDs from reading outside the mapping.
    The caller retains the stock helper for other layouts and dtypes.
    """
    output = torch.empty(
        topk_ids.shape, dtype=local_expert_mapping.dtype, device=topk_ids.device
    )
    if topk_ids.numel():
        _map_topk_ids_kernel[(triton.cdiv(topk_ids.numel(), 256),)](
            topk_ids,
            local_expert_mapping,
            output,
            topk_ids.numel(),
            local_expert_mapping.numel(),
            BLOCK=256,
        )
    return output
