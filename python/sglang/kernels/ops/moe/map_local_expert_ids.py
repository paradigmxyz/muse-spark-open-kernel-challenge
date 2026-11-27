"""Global-to-local expert ids for expert parallelism, as one kernel.

Same result as ``torch.where(ids < 0, -1, mapping[ids.clamp_min(0)])``, which runs as four
small kernels whose launches dominate at decode sizes.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _map_local_expert_ids_kernel(
    ids_ptr, mapping_ptr, out_ptr, numel, BLOCK: tl.constexpr
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_range = offs < numel
    ids = tl.load(ids_ptr + offs, mask=in_range, other=-1)
    # A negative id is the drop sentinel and stays -1.
    local = tl.load(mapping_ptr + ids, mask=in_range & (ids >= 0), other=-1)
    tl.store(out_ptr + offs, local, mask=in_range)


def map_local_expert_ids(
    topk_ids: torch.Tensor, local_expert_mapping: torch.Tensor
) -> torch.Tensor:
    """``local_expert_mapping[topk_ids]`` with ``-1`` kept as the drop sentinel.

    Returns a contiguous tensor of ``topk_ids``' shape and the mapping's dtype.
    """
    ids = topk_ids.contiguous()
    out = torch.empty(ids.shape, dtype=local_expert_mapping.dtype, device=ids.device)
    numel = ids.numel()
    if numel == 0:
        return out
    block = min(1024, triton.next_power_of_2(numel))
    _map_local_expert_ids_kernel[(triton.cdiv(numel, block),)](
        ids, local_expert_mapping.contiguous(), out, numel, BLOCK=block
    )
    return out
