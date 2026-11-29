"""Split count for FA3's split-KV extend pass of one request over a long context, chosen to balance tiles.

FA3 runs one persistent CTA per SM and gives each the next (m-block, KV head, split) tile. With its own count the
tiles often divide unevenly over the SMs (936 tokens, 77K context: 156 tiles on 132 SMs, so the layer takes two
tile-times for 1.18 of work). The count minimising the busiest SM's work cut that call from 816 to 560 us on H200.

Lossless under RULES-SERVING.md "Lossless": the count changes only how FA3 splits the keys before its fp32
combine. Capped at 4, a count stock FA3 itself picks; rel L2 0.024 against FA3's own count (its own 1 vs 4: 0.028).
"""

from typing import Optional

# FA3's tile for E4M3 KV, head dim 64, packed GQA on SM90, from a profiler trace of the sgl-kernel build.
_BLOCK_M = 192
_BLOCK_N = 160
# Stock FA3 picks 1 to 4 splits here; staying within that stays within stock's split-order variation.
_MAX_SPLITS = 4
# Extra time per split, as a fraction of the unsplit work: hand-picked to rank 1-4 splits as an H200 sweep did.
_SPLIT_OVERHEAD = 0.012
# KV tokens: override only from this context length (shorter contexts gained nothing); arbitrary within 8K-64K.
_MIN_SEQLEN_K = 16384
# Override only when the predicted busiest-SM time falls by this fraction: a margin over the model's 3-6% error.
_MIN_GAIN = 0.10


def _cost(tiles: int, splits: int, num_sm: int) -> float:
    # Tile-times of the busiest SM per split's worth of work; the ceil term tracked H200 timings within 3-6%.
    return -(-tiles * splits // num_sm) / splits * (1.0 + _SPLIT_OVERHEAD * splits)


def balanced_split_count(
    *, num_tokens: int, seqlen_k: int, q_heads: int, kv_heads: int, num_sm: int
) -> Optional[int]:
    """The split count to pass to FA3, or None to keep FA3's own."""
    if seqlen_k < _MIN_SEQLEN_K or q_heads % kv_heads != 0:
        return None
    m_blocks = -(-num_tokens * (q_heads // kv_heads) // _BLOCK_M)
    tiles = m_blocks * kv_heads
    n_blocks = -(-seqlen_k // _BLOCK_N)
    # An estimate of FA3's own count, after upstream's num_splits heuristic.
    blocks_per_sm = max(1, -(-int(m_blocks * n_blocks * 1.1 * kv_heads + 0.999) // num_sm))
    own = max(1, min(-(-n_blocks // blocks_per_sm), 128))
    best = min(range(1, _MAX_SPLITS + 1), key=lambda s: _cost(tiles, s, num_sm))
    if _cost(tiles, best, num_sm) > (1.0 - _MIN_GAIN) * _cost(tiles, own, num_sm):
        return None
    return best
