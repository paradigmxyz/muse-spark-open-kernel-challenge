"""Map bounded router expert ids, preserving negative drop sentinels."""

import math

import torch
import triton
import triton.language as tl

_BLOCK = 1024


@triton.jit
def _map_expert_ids_kernel(
    ids_ptr,
    mapping_ptr,
    out_ptr,
    n_elements,
    mapping_len,
    BLOCK: tl.constexpr,
):
    """Gather local expert ids and restore negative router ids to the drop sentinel."""
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    in_bounds = offs < n_elements
    ids = tl.load(ids_ptr + offs, mask=in_bounds, other=0)
    # clamp_min(0) keeps the gather in bounds for the negative sentinel; the
    # select below restores that exact -1 afterwards. The upper clamp keeps
    # the load in bounds for ids a caller's router should never emit.
    clamped = tl.minimum(tl.maximum(ids, 0), mapping_len - 1)
    mapped = tl.load(mapping_ptr + clamped, mask=in_bounds, other=0)
    out = tl.where(ids < 0, -1, mapped)
    tl.store(out_ptr + offs, out, mask=in_bounds)


def _fusable(topk_ids: torch.Tensor, local_expert_mapping: torch.Tensor) -> bool:
    """Shape/dtype/device guards of the fused path (no data-dependent host sync)."""
    return (
        topk_ids.is_cuda
        and topk_ids.dtype is torch.int32
        and topk_ids.is_contiguous()
        and local_expert_mapping.dtype is torch.int32
        and local_expert_mapping.is_contiguous()
        and local_expert_mapping.device == topk_ids.device
        and local_expert_mapping.numel() > 0
    )


def map_router_expert_ids_to_local(
    topk_ids: torch.Tensor, local_expert_mapping: torch.Tensor
) -> torch.Tensor:
    """Map router-produced ids; nonnegative ids must be in mapping bounds.

    Single fused launch for contiguous int32 ``topk_ids`` and int32
    ``local_expert_mapping`` on the same CUDA device; everything else takes
    the eager reference unchanged.
    """
    if _fusable(topk_ids, local_expert_mapping):
        out = torch.empty_like(topk_ids)
        n = out.numel()
        if n:
            _map_expert_ids_kernel[(triton.cdiv(n, _BLOCK),)](
                topk_ids.view(-1),
                local_expert_mapping,
                out.view(-1),
                n,
                local_expert_mapping.numel(),
                BLOCK=_BLOCK,
                num_warps=4,
            )
        return out
    from sglang.srt.layers.moe.token_dispatcher.standard import (
        _map_topk_ids_to_local_experts,
    )

    return _map_topk_ids_to_local_experts(topk_ids, local_expert_mapping)


def _prewarm_sizes(top_k):
    """Cover reachable scalar specialization classes for flattened top-k rows."""
    # Triton specializes positive integers by type, equality to one and
    # divisibility by 16. Token rows contribute exactly top_k entries.
    period = math.lcm(top_k, 16)
    sizes = {top_k, period}
    if top_k % 16:
        sizes.add(period + top_k)
    return sorted(sizes)


def prewarm_expert_ids(mapping, top_k):
    """Compile all routing-id specialization classes without launching the kernel.

    The NVFP4 MoE weight-process hook calls this right after the Marlin
    repack, before requests are served. Only int32 contiguous CUDA mappings
    use the fused remap. IDs can be contiguous views with unaligned storage offsets;
    output storage is always newly allocated and aligned. Cover both input
    pointer alignment classes using small temporary tensor views.
    Mapping length is the same model property passed by the live wrapper.
    """
    if (
        mapping is None
        or not mapping.is_cuda
        or mapping.dtype is not torch.int32
        or not mapping.is_contiguous()
        or not mapping.numel()
        or top_k <= 0
    ):
        return
    # Real storage supplies Triton's dtype/device/alignment metadata. Four
    # extra elements cover the unaligned int32 view without fake pointers.
    ids = torch.empty(5, dtype=torch.int32, device=mapping.device)
    maps = torch.empty(5, dtype=torch.int32, device=mapping.device)
    out = torch.empty(1, dtype=torch.int32, device=mapping.device)
    for n in _prewarm_sizes(top_k):
        for ids_offset in (0, 4):
            for map_offset in (0, 4):
                _map_expert_ids_kernel.warmup(
                    ids[ids_offset // 4 :],
                    maps[map_offset // 4 :],
                    out,
                    n,
                    mapping.numel(),
                    BLOCK=_BLOCK,
                    grid=(1,),
                    num_warps=4,
                )
