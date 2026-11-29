"""Pure-Python reference for the DFlash prompt-lookup kernels."""

from __future__ import annotations

import random
from typing import List, Tuple

import torch


def reference_lookup_drafts(
    *, history: List[int], prefix_len: int, block: List[int], max_match: int, min_match: int
) -> Tuple[List[int], int]:
    """The verify block after lookup, and the match length. ``block[0]`` is the
    bonus token; only ``history[:prefix_len]`` may be read."""
    seq = history[:prefix_len] + [block[0]]
    best_len, best_end = 0, -1
    for end in range(prefix_len):
        length = 0
        while (
            length < max_match
            and end - length >= 0
            and seq[end - length] == seq[prefix_len - length]
        ):
            length += 1
        if length > 0 and length >= best_len:
            best_len, best_end = length, end
    if best_len < min_match:
        return list(block), best_len
    out = [block[0]]
    for m in range(1, len(block)):
        src = best_end + m
        while src > prefix_len:
            src -= prefix_len - best_end
        out.append(seq[src])
    return out, best_len


def make_lookup_case(
    *, rng: random.Random, prefix_len: int, width: int, vocab: int, kind: str
) -> Tuple[List[int], int]:
    """A history row and its bonus token. Positions past ``prefix_len`` hold stale
    tokens a scan must not read; ``kind`` is random, planted or periodic."""
    if kind == "periodic":
        period = rng.randint(1, 40)
        base = [rng.randrange(vocab) for _ in range(period)]
        tokens = [base[i % period] for i in range(prefix_len + 1)]
    else:
        tokens = [rng.randrange(vocab) for _ in range(prefix_len + 1)]
        if kind == "planted" and prefix_len > 80:
            length = rng.randint(1, 60)
            src = rng.randrange(0, prefix_len - length - 8)
            tokens[prefix_len + 1 - length :] = tokens[src : src + length]
    stale = [rng.randrange(vocab) for _ in range(width - prefix_len)]
    return tokens[:prefix_len] + stale, tokens[prefix_len]


def to_device_rows(rows: List[List[int]], device) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.int32, device=device)
