"""The pinned per-shape picks of the dense projections (no load-time tuner).

Taken from the judged board entry of ``muse_bf16_proj`` (scored run ``0807446a``, 1.2865, commit
``0aed6ba``): its tuner's picks at m = 8, 16 and 32, which are the decode/verify sizes the server
runs at concurrency 1 to 4 (8 tokens per request). Board TUNE lines, us, cold L2, graph replay:

    qkv    m=8  tsk 1/5/6/2 16.32 vs cuBLAS 18.08   m=16 tsk 1/5/6/2 16.22 vs 17.82   m=32 tsk 2/5/5/2 16.86 vs 18.18
    pooler m=8  skt_tma 16/64/128/4/4/4 21.82 vs 24.67 (sk_tma 16/64/128/4/3/4 22.0)
           m=16 skt_tma 16/64/128/4/4/4 21.76 vs 24.42 (sk_tma 16/64/128/4/3/4 22.1)
           m=32 sk_tma 32/64/128/4/3/4 22.66 vs 25.06
    o      cuBLAS at m = 8, 16 and 32; unpooler cuBLAS at 16 and 32 (its m=8 entry is the 1024-row
           gemm_local slice, which serving does not route through this hook)

The pooler keeps the untiled ``sk_tma`` plan the same run timed next to the pick: the tiled one
reads a second copy of the weight (4 GB per GPU for 60 layers). m = 1 picks (gsk, cmpw2) are not
ported: serving never runs a one-token projection. A size between two buckets takes the larger
bucket's plan (both kernels mask the rows past m); above 32 tokens stock's cuBLAS runs.
"""

from __future__ import annotations

from typing import Optional, Tuple

# kind -> (N, K) per rank at TP8/EP8 (hidden 8192, D_expert 4096, 16 q / 2 kv heads of 64 plus the
# query-sized output gate).
SHAPES = {
    "qkv": (2304, 8192),
    "o": (8192, 1024),
    "pooler": (4096, 8192),
    "unpooler": (8192, 4096),
}

# kind -> ((largest m, kernel, plan), ...) in increasing m. tsk plan: (MT 16-token tiles, NT 8-row
# tiles per row group, stages, CTAs per cluster splitting K). sk_tma plan: (bm, bn, bk, warps,
# stages, K splits).
PICKS = {
    "qkv": ((16, "tsk", (1, 5, 6, 2)), (32, "tsk", (2, 5, 5, 2))),
    "pooler": ((16, "sk_tma", (16, 64, 128, 4, 3, 4)), (32, "sk_tma", (32, 64, 128, 4, 3, 4))),
}

MAX_M = 32


def choose(kind: str, m: int) -> Optional[Tuple[str, tuple]]:
    """(kernel, plan) for ``kind`` at ``m`` tokens, or None for stock."""
    for hi, kernel, plan in PICKS.get(kind, ()):
        if 0 < m <= hi:
            return kernel, plan
    return None


def kernels(kind: str) -> Tuple[Tuple[str, tuple], ...]:
    """Every (kernel, plan) a kind can dispatch to, smallest bucket first."""
    return tuple((kernel, plan) for _, kernel, plan in PICKS.get(kind, ()))
