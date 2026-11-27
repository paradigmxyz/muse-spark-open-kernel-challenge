"""Radix top-k over the vocabulary dimension."""

from __future__ import annotations

import torch

try:
    from flashinfer import top_k as _flashinfer_top_k
except ImportError:
    _flashinfer_top_k = None


def radix_topk(scores: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the k largest values per row and their int64 ids, sorted descending."""
    if _flashinfer_top_k is None or not scores.is_cuda:
        return torch.topk(scores, k, dim=-1)
    values, ids = _flashinfer_top_k(
        scores.contiguous(), k, sorted=True, deterministic=True
    )
    return values, ids.long()
