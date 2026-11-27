"""Single-launch global-to-local expert id mapping for expert parallelism.

Under expert parallelism a rank owns a slice of the experts and maps the
router's global top-k ids to local ones, keeping ``-1`` for a filtered or
non-local route. The eager form, ``torch.where(ids < 0, -1,
mapping[ids.clamp_min(0)])``, issues several launch-latency-bound kernels per
call (compare, clamp, index cast, gather, fill, select). This kernel writes the
same tensor, for every id the eager gather accepts, in one launch.
"""

import torch
import triton
import triton.language as tl

from sglang.srt.utils import is_cuda

_is_cuda = is_cuda()

# Ids per program: one program covers a small decode batch, larger inputs only
# widen the grid.
_BLOCK_SIZE = 256


@triton.jit(do_not_specialize=["numel", "num_experts"])
def _map_local_expert_ids_kernel(
    topk_ids_ptr,  # [numel] int32, flattened (token, slot) global ids, < 0 = filtered
    expert_map_ptr,  # [num_experts] int32, global -> local expert id, -1 = not local
    out_ptr,  # [numel] int32, local expert ids, -1 = filtered or not local
    numel,
    num_experts,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    ids = tl.load(topk_ids_ptr + offs, mask=mask, other=-1)
    # Only ids inside the map are dereferenced; every other lane stores -1.
    in_map = mask & (ids >= 0) & (ids < num_experts)
    local_ids = tl.load(
        expert_map_ptr + tl.where(in_map, ids, 0), mask=in_map, other=-1
    )
    tl.store(out_ptr + offs, local_ids, mask=mask)


def can_map_local_expert_ids(topk_ids: torch.Tensor, expert_map: torch.Tensor) -> bool:
    # The kernel is CUDA-only and walks the ids and the map as flat int32
    # arrays on one device (metadata-only checks, no device sync); fall back to
    # eager for anything else.
    return (
        _is_cuda
        and topk_ids.is_cuda
        and topk_ids.dtype == torch.int32
        and expert_map.dtype == torch.int32
        and expert_map.dim() == 1
        and expert_map.is_contiguous()
        and expert_map.device == topk_ids.device
    )


def map_local_expert_ids(
    topk_ids: torch.Tensor, expert_map: torch.Tensor
) -> torch.Tensor:
    """Map global expert ids to local ones, preserving the ``-1`` drop sentinel,
    using a single Triton launch.

    Returns the values, dtype and shape of ``torch.where(topk_ids < 0, -1,
    expert_map[topk_ids.clamp_min(0)])`` in a new, always C-contiguous tensor:
    ``-1`` for a negative id and ``expert_map[id]`` otherwise. An id at or past
    the end of the map is out of bounds for the eager gather; here it is not
    dereferenced and maps to ``-1``.

    The grid and the scalar arguments are derived from shapes only and the
    kernel is not specialized on them, so one binary serves every batch size;
    like the other Triton MoE kernels it must have run once eagerly before it is
    captured in a CUDA graph.
    """
    # Metadata-only check (no device sync). Use an explicit raise (not an
    # assert) so it survives ``python -O`` and an input the kernel does not take
    # fails loudly instead of being read as flat int32 memory.
    if not can_map_local_expert_ids(topk_ids, expert_map):
        raise ValueError(
            "map_local_expert_ids needs int32 CUDA ids and a contiguous 1-D int32 "
            "expert_map on the same device"
        )
    topk_ids = topk_ids.contiguous()
    out = torch.empty(topk_ids.shape, dtype=torch.int32, device=topk_ids.device)
    numel = topk_ids.numel()
    if numel == 0:
        return out
    _map_local_expert_ids_kernel[(triton.cdiv(numel, _BLOCK_SIZE),)](
        topk_ids,
        expert_map,
        out,
        numel,
        expert_map.numel(),
        BLOCK=_BLOCK_SIZE,
    )
    return out


__all__ = ["can_map_local_expert_ids", "map_local_expert_ids"]
