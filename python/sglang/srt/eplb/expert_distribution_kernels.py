"""Fused per-layer EPLB bookkeeping: count routed expert ids and map logical to physical ids.

Each runs once per MoE layer per forward, inside CUDA graphs. The eager tensor expressions they
replace launch about ten small kernels per layer, which shows up in small-batch decode.
"""

import torch
import triton
import triton.language as tl

_BLOCK = 1024


@triton.jit
def _count_expert_ids_kernel(ids_ptr, counts_ptr, n, num_experts, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_range = offs < n
    ids = tl.load(ids_ptr + offs, mask=in_range, other=-1)
    valid = in_range & (ids >= 0) & (ids < num_experts)
    tl.atomic_add(counts_ptr + tl.where(valid, ids, 0), 1, mask=valid, sem="relaxed")


def count_expert_ids(topk_ids: torch.Tensor, counts: torch.Tensor) -> None:
    """Add one to ``counts[e]`` per entry ``e`` of ``topk_ids``; ids outside ``[0, len(counts))`` are skipped."""
    ids = topk_ids.reshape(-1)
    n = ids.numel()
    if n == 0:
        return
    _count_expert_ids_kernel[(triton.cdiv(n, _BLOCK),)](
        ids, counts, n, counts.numel(), BLOCK=_BLOCK
    )


@triton.jit
def _gather_ids_kernel(ids_ptr, table_ptr, table_stride, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_range = offs < n
    ids = tl.load(ids_ptr + offs, mask=in_range, other=0)
    mapped = tl.load(table_ptr + ids.to(tl.int64) * table_stride, mask=in_range, other=0)
    tl.store(out_ptr + offs, mapped.to(out_ptr.dtype.element_ty), mask=in_range)


def gather_ids(topk_ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """``table[topk_ids]`` for a 1-D (possibly strided) table, returned in ``topk_ids``'s dtype."""
    out = torch.empty_like(topk_ids)
    n = topk_ids.numel()
    if n == 0:
        return out
    _gather_ids_kernel[(triton.cdiv(n, _BLOCK),)](
        topk_ids.contiguous(), table, table.stride(0), out, n, BLOCK=_BLOCK
    )
    return out
