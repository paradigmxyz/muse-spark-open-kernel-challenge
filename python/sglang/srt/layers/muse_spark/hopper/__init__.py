# Muse Spark calls these Hopper kernels for supported shapes and dtypes.
# Sizes below come from H200 measurements or kernel limits, as noted.
def replica_count(num_experts: int, ep_size: int) -> int:
    if ep_size < 2 or num_experts <= 0 or num_experts % ep_size:
        return 0
    return min(num_experts // ep_size, ep_size, 64 // ep_size)


def replica_plan(num_experts, ep_size, ep_rank, count):
    if count <= 0 or not 2 <= ep_size <= 8 or num_experts != 256:
        return None
    n = num_experts // ep_size
    if num_experts % ep_size or count > n:
        raise ValueError(f"replica plan: {count}, {num_experts}, {ep_size}")
    split = [list(range(r * n, (r + 1) * n)) for r in range(ep_size)]
    pairs = [
        (split[(q + 1 + j * (count < ep_size)) % ep_size][j], q)
        for j in range(count)
        for q in range(ep_size)
    ]
    return {
        "home": [r for r in range(ep_size) for _ in range(n)],
        "order": [e for e, _ in pairs],
        "rank": [r for _, r in pairs],
        "local": [e for e, r in pairs if r == ep_rank],
        "me": ep_rank,
    }


def warm_rows(n: int) -> list[int]:
    n = int(n)
    if n <= 0:
        return []
    buckets = {n, 1, 2, 4, 8, 16, 24, 32}
    p = 1
    while p < n:
        buckets.add(p)
        p <<= 1
    return sorted((m for m in buckets if m <= n), reverse=True)


MOE_REP_CUT_PASSES = 2  # pg_plan pass cap (algorithm bound, independent of traffic)
PG_NARROW_MAX_T = 24576 // 8  # pg_route RT_MAX (128-row build) / top-k
PG64_MAX_T = 2048 // 8  # pg_route RT_MAX (64-row build) / top-k
SP_MIN_TOKENS = 512  # H200 crossover: shard above 512-token prefill graph bucket
SP_SYMM_MIN_SHARD_BYTES = 8 << 20  # H200 TP8 H=8192 pipelined SP break-even shard size
EXT_AG_MAX_BYTES = 64 << 20  # H200 TP8 multimem AG cap (1.56x at 8 MiB, 1.10x at 64)
EXT_BUF_BYTES = 128 << 20  # NVLS buffer: the multimem AG cap


def sp_symm_min_tokens(hidden_size, world) -> int:
    bytes_per_row = max(1, hidden_size * 2)
    shard_rows = (SP_SYMM_MIN_SHARD_BYTES + bytes_per_row - 1) // bytes_per_row
    return max(1, world) * max(1, shard_rows)


# H200 shape/capacity crossovers from the fused front and unpooler-boundary measurements.
GEMM_AG_POOLER_MAX_TOKENS = 256
GEMM_AG_UNPOOLER_MAX_TOKENS = 256
# Attention row blocks a call (sliding 1, full 4) and the two SP_ROWS sizes: each read
# best of the values tried (1-8, 4-8, 256-2,048, 2-16) on 32K-token passes, 8x H200 TP8.
RS_ATTN_BLOCKS_GROUP = 1
RS_ATTN_BLOCKS_FULL = 4
SP_ROWS_BLOCK_ROWS = 512  # H200 pooler GEMM rows per multicast send
SP_ROWS_STORE_CTAS = 4  # rows_mc 2-CTA clusters beside 64 GEMM clusters on H200
# fmha7 vs FA3 (1 H200): FA3 wins only below 80 new tokens (full layers, 74K context),
# never on sliding ones (8-768). Deferred row blocks above 640 rows: the older kernel's crossover.
PFMHA_MIN_TOKENS = 80
PFMHA_SLIDING_MIN_TOKENS = 8
PFMHA_BLOCK_MIN_ROWS = 640
