"""Global-to-local expert id translation for expert parallelism, in one launch.

``torch.where(ids < 0, -1, mapping[ids.clamp_min(0)])`` costs six small kernels
(compare, clamp, index cast, gather, fill, where). On a decode step those are
pure launch latency on the critical path between routing and the expert GEMMs.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _local_expert_ids_kernel(
    topk_ids_ptr,  # [numel] int32/int64, global expert ids, < 0 = dropped
    mapping_ptr,  # [num_experts] int32, -1 for experts not on this rank
    out_ptr,  # [numel], mapping dtype
    numel,
    num_experts,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    ids = tl.load(topk_ids_ptr + offs, mask=mask, other=-1)
    valid = mask & (ids >= 0) & (ids < num_experts)
    local = tl.load(mapping_ptr + ids, mask=valid, other=-1)
    tl.store(out_ptr + offs, local, mask=mask)


def local_expert_ids(
    topk_ids: torch.Tensor, local_expert_mapping: torch.Tensor
) -> torch.Tensor:
    """``mapping[topk_ids]``, keeping ``-1`` for dropped (negative) ids."""
    topk_ids = topk_ids.contiguous()
    mapping = local_expert_mapping.contiguous()
    out = torch.empty(topk_ids.shape, dtype=mapping.dtype, device=topk_ids.device)
    numel = topk_ids.numel()
    if numel == 0:
        return out
    block = 1024
    _local_expert_ids_kernel[(triton.cdiv(numel, block),)](
        topk_ids, mapping, out, numel, mapping.numel(), BLOCK=block, num_warps=4
    )
    return out
