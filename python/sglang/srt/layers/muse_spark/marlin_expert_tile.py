"""Capture-safe partition of local routes for existing Marlin tiles."""

import torch


def supports_partition(hidden_states, ids, block_size_m, experts):
    """Admit compatible metadata with at most 16 routed rows per global expert."""
    return (
        block_size_m > 16
        and experts > 0
        and hidden_states.ndim == 2
        and ids.ndim == 2
        and hidden_states.shape[0] == ids.shape[0]
        and hidden_states.shape[0] > 0
        and ids.shape[1] > 0
        and hidden_states.shape[0] * ids.shape[1] <= 16 * experts
        and hidden_states.dtype in (torch.bfloat16, torch.float16)
        and ids.dtype == torch.int32
        and hidden_states.is_cuda
        and ids.device == hidden_states.device
        and torch.cuda.get_device_capability(hidden_states.device) == (9, 0)
    )


def partition(ids, experts):
    """Keep each live slot in exactly one class; IDs must be in [-1, experts)."""
    if ids.dtype != torch.int32 or ids.ndim != 2 or experts <= 0:
        raise ValueError("expected 2D int32 local IDs and a positive expert count")
    index = ids.reshape(-1).long() + 1
    counts = torch.zeros(experts + 1, dtype=torch.int32, device=ids.device)
    counts.scatter_add_(0, index, torch.ones_like(index, dtype=torch.int32))
    per_route = counts[index].view_as(ids)
    valid = ids >= 0
    small = valid & (per_route <= 16)
    big = valid & (per_route > 16)
    return torch.where(small, ids, -1), torch.where(big, ids, -1)
