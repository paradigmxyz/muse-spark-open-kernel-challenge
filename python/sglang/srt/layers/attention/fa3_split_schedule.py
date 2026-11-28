"""Length-balanced split-KV schedule for FlashAttention-3 paged attention with one query block per request
(speculative verify). FA3's own rule caps the splits of the longest request (2 at 29-33 requests) or spills tiles into
a second round, so a batch of unequal lengths waits for its longest tile. This builds FA3's scheduler_metadata
(hopper/flash_api.cpp: num_splits, num_m_blocks, batch order, heads in L2, then the tile semaphore) with per-request
splits sized to the wave, in one kernel and without host synchronisation (safe inside CUDA graph capture).
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)
_unavailable = False  # set when the kernel cannot be built here


@triton.jit
def _smallest_budget(n_blocks, valid, max_blocks, max_tiles, num_kv_heads, ITERS: tl.constexpr):
    # Smallest key-block budget per tile whose tiles fit max_tiles; max_blocks (no split) if none does.
    lo = max_blocks * 0 + 1
    hi = max_blocks
    for _ in tl.static_range(ITERS):
        mid = (lo + hi) // 2
        tiles = tl.sum(tl.where(valid, (n_blocks + mid - 1) // mid, 0), 0) * num_kv_heads
        fits = tiles <= max_tiles
        hi = tl.where(fits, mid, hi)
        lo = tl.where(fits, lo, mid + 1)
    return hi


@triton.jit(do_not_specialize=["batch", "b_rounded", "max_splits"])  # one compile per BLOCK
def _balanced_split_kernel(seqlens, out, batch, b_rounded, num_kv_heads, num_sms, max_splits,
                           BLOCK: tl.constexpr, BLOCK_N: tl.constexpr, ITERS: tl.constexpr):
    i = tl.arange(0, BLOCK)
    valid = i < batch
    n_blocks = (tl.load(seqlens + i, mask=valid, other=0) + BLOCK_N - 1) // BLOCK_N
    n_blocks = tl.where(valid, tl.maximum(n_blocks, 1), 0)
    max_blocks = tl.max(n_blocks, 0)
    one_wave = _smallest_budget(n_blocks, valid, max_blocks, num_sms, num_kv_heads, ITERS)
    two_waves = _smallest_budget(n_blocks, valid, max_blocks, 2 * num_sms, num_kv_heads, ITERS)
    # Two waves only when two of their tiles (plus a tile switch) are shorter than one tile of a single wave.
    budget = tl.where(one_wave <= 2 * two_waves + 2, one_wave, two_waves)
    splits = tl.minimum(tl.maximum((n_blocks + budget - 1) // budget, 1), max_splits)
    per_split = tl.maximum((n_blocks + splits - 1) // splits, 1)
    splits = (n_blocks + per_split - 1) // per_split
    # FA3 hands out tiles in batch order: longest tiles first (ties: more splits, then lower index).
    key = (per_split.to(tl.int64) << 18) | (splits.to(tl.int64) << 10) | (1023 - i)
    key = tl.sort(tl.where(valid, key, -1), descending=True)
    per_split = (key >> 18).to(tl.int32)
    heads_in_l2 = tl.where(per_split * 16 <= 512, 16, tl.where(per_split * 8 <= 512, 8, tl.where(
        per_split * 4 <= 512, 4, tl.where(per_split * 2 <= 512, 2, 1))))
    store = i < b_rounded
    tl.store(out + i, tl.where(valid, (key >> 10) & 255, 0), mask=store)
    tl.store(out + b_rounded + i, tl.where(valid, 1, 0), mask=store)
    tl.store(out + 2 * b_rounded + i, tl.where(valid, 1023 - (key & 1023), 0), mask=store)
    tl.store(out + 3 * b_rounded + i, tl.where(valid, tl.minimum(heads_in_l2, num_kv_heads), 0), mask=store)
    tl.store(out + 4 * b_rounded, 0)


def balanced_split_metadata(cache_seqlens, max_seqlen_q, num_q_heads, num_kv_heads, num_sms):
    """(scheduler_metadata, num_splits) for a causal, non-local, varlen, paged flash_attn_with_kvcache call, or None
    to keep FA3's own schedule: one request (FA3 already splits it evenly), more than 1024 requests, or more than one
    query block per request (seqlen_q x query heads per KV head > 64)."""
    global _unavailable
    batch = cache_seqlens.shape[0]
    if _unavailable or not (2 <= batch <= 1024 and max_seqlen_q * num_q_heads <= 64 * num_kv_heads):
        return None
    b_rounded = (batch + 3) // 4 * 4
    # Static split bound: sizes FA3's partial-output buffer (about 4 x num_sms tiles at any batch size).
    max_splits = min(128, max(16, -(-4 * num_sms // (num_kv_heads * batch))))
    out = torch.empty(4 * b_rounded + 1, dtype=torch.int32, device=cache_seqlens.device)
    try:
        _balanced_split_kernel[(1,)](cache_seqlens, out, batch, b_rounded, num_kv_heads, num_sms, max_splits,
                                     BLOCK=triton.next_power_of_2(b_rounded), BLOCK_N=128, ITERS=24)
    except Exception:  # e.g. Triton cannot compile here: FA3's own schedule is always correct
        _unavailable = True
        logger.warning("FA3 split schedule kernel unavailable; keeping FA3's own schedule", exc_info=True)
        return None
    return out, max_splits
