"""Per-request split-KV plans for FA3 SM90 FP8 head-dim-64 extends over long prefixes."""

from __future__ import annotations

import functools
import itertools
import math
from typing import Optional, Sequence

import torch

from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache

_BLOCK_M, _BLOCK_N = 192, 160
_MAX_SPLITS = 16
# TUNING: costs in 192 x 160 tile steps: 0.02 per split block (its FP32 partial write and merge,
# estimated from HBM bandwidth), 3 per FA3 call; take the fewest splits within 3 % of the
# best, and plan only when >= 5 % fewer steps than FA3's own heuristic. Checked on one H200
# against forced split counts; not fitted.
_SPLIT_BLOCK_COST, _CALL_COST = 0.02, 3.0
_SPLIT_BAND, _MIN_GAIN, _MIN_PREFIX_RATIO = 1.03, 0.95, 4

ExtendSplitPlan = tuple[tuple[int, int, int, int], ...]


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


@functools.lru_cache(maxsize=4096)
def _fa3_split_heuristic(total_m_blocks: int, num_n_blocks: int, num_sms: int) -> int:
    fills = total_m_blocks >= 0.8 * num_sms
    if fills or num_n_blocks <= 4:
        return 1
    eff = []
    for s in range(1, min(128, num_sms, num_n_blocks) + 1):
        w = total_m_blocks * s / num_sms
        eff.append(w / math.ceil(w))
    bound = 0.85 * max(eff)
    return next(s for s, e in enumerate(eff, 1) if e >= bound)


def _blocks_per_sm(total: int, num_kv_heads: int, num_sms: int) -> int:
    return math.ceil(total * 1.1 * num_kv_heads / num_sms)


def _wave_steps(blocks: Sequence[tuple[int, int]], num_sms: int) -> int:
    steps = free = 0
    for count, width in sorted(blocks, key=lambda b: -b[1]):
        used = min(free, count)
        free -= used
        count -= used
        if count:
            waves = _cdiv(count, num_sms)
            steps += waves * width
            free = waves * num_sms - count
    return steps


def _stock_splits(
    m_blocks: list[int], n_blocks: list[int], num_kv_heads: int, num_sms: int
) -> list[int]:
    n_max = min(max(n_blocks), 129)  # the heuristic reads at most 128 split counts
    cap = _fa3_split_heuristic(num_kv_heads * max(m_blocks), n_max, num_sms)
    total = sum(m * n for m, n in zip(m_blocks, n_blocks, strict=True))
    per_sm = _blocks_per_sm(total, num_kv_heads, num_sms)
    return [max(min(_cdiv(n, per_sm), cap), 1) for n in n_blocks]


def _stock_steps(
    m_blocks: list[int],
    n_blocks: list[int],
    splits: list[int],
    num_kv_heads: int,
    num_sms: int,
) -> int:
    groups = [
        (num_kv_heads * m * s, _cdiv(n, s))
        for m, n, s in zip(m_blocks, n_blocks, splits, strict=True)
    ]
    return _wave_steps(groups, num_sms)


def _request_splits(
    m_blocks: int, n_blocks: int, num_kv_heads: int, num_sms: int
) -> tuple[int, float]:
    costs = []
    for splits in range(1, _MAX_SPLITS + 1):
        blocks = num_kv_heads * m_blocks * splits
        cost = _cdiv(blocks, num_sms) * _cdiv(n_blocks, splits)
        costs.append(cost + (_SPLIT_BLOCK_COST * blocks if splits > 1 else 0.0))
    bound = _SPLIT_BAND * min(costs)
    return next((s, c) for s, c in enumerate(costs, 1) if c <= bound)


def plan_extend_splits(
    *,
    q_lens: Sequence[int],
    prefix_lens: Sequence[int],
    num_q_heads: int,
    num_kv_heads: int,
    num_sms: int,
) -> Optional[ExtendSplitPlan]:
    if not q_lens or any(
        q <= 0 or p < _MIN_PREFIX_RATIO * q
        for q, p in zip(q_lens, prefix_lens, strict=True)
    ):
        return None
    rows_per_query = num_q_heads // num_kv_heads
    seq_lens = [q + p for q, p in zip(q_lens, prefix_lens, strict=True)]
    m_blocks = [_cdiv(q * rows_per_query, _BLOCK_M) for q in q_lens]
    n_blocks = [_cdiv(s, _BLOCK_N) for s in seq_lens]
    stock = _stock_splits(m_blocks, n_blocks, num_kv_heads, num_sms)
    picks = [
        _request_splits(m, n, num_kv_heads, num_sms)
        for m, n in zip(m_blocks, n_blocks, strict=True)
    ]
    planned = sum(cost for _, cost in picks) + _CALL_COST * len(picks)
    stock_cost = _stock_steps(m_blocks, n_blocks, stock, num_kv_heads, num_sms)
    if planned <= _MIN_GAIN * stock_cost:
        return _as_plan(q_lens, seq_lens, [s for s, _ in picks])
    return None


def _as_plan(
    q_lens: Sequence[int], seq_lens: list[int], splits: list[int]
) -> ExtendSplitPlan:
    starts = itertools.accumulate(q_lens[:-1], initial=0)
    return tuple(zip(starts, q_lens, seq_lens, splits, strict=True))


def run_extend_split_plan(
    *,
    plan: ExtendSplitPlan,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    softmax_scale: float,
    out: Optional[torch.Tensor],
) -> torch.Tensor:
    if out is None:
        out_dtype = torch.bfloat16 if q.dtype == torch.float8_e4m3fn else q.dtype
        out = q.new_empty((*q.shape[:2], v_cache.shape[-1]), dtype=out_dtype)
    for row, (start, q_len, seq_len, num_splits) in enumerate(plan):
        dst = out[start : start + q_len].unsqueeze(0)
        res = flash_attn_with_kvcache(
            q=q[start : start + q_len].unsqueeze(0),
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table[row : row + 1, :seq_len],
            softmax_scale=softmax_scale,
            causal=True,
            num_splits=num_splits,
            out=dst,
            ver=3,
        )
        if res.data_ptr() != dst.data_ptr():
            dst.copy_(res)
    return out
