"""Shape-only Humming kernel choice for expert-parallel NVFP4 W4A16 experts.

Humming picks a GEMM config, and with it the block M the routes are aligned to,
from ``valid_shape_m``, which it reads as the number of routes the GEMM serves.
CUDA graphs fix the choice at capture, so it can depend on shapes only. Plain
Python with no imports, so the rule can be checked without a GPU.
"""

from __future__ import annotations

# A Humming tuning table: [min_m, max_m, config] rows; a row serves
# min_m < valid_shape_m <= max_m.
TuningTable = list[list]

# Measured on H200 (Muse Spark, EP8: top-8, 32 of 256 experts, NVFP4 W4A16,
# stream-K tables): sizing tiles past 64 routes per local expert ran 0.81x of
# Marlin at 768 uniform tokens, sizing for only the expected share 0.48-0.85x
# at 32-256 skewed tokens.
MAX_ASSUMED_ROUTES_PER_EXPERT = 64

# Humming's sm90 heuristic gives block M <= 16 warp N 32, and block N 128 when
# N <= 4096; block (m, 256, 128) with warp (m, 64, 64) was the fastest legal
# WGMMA tile of both expert GEMMs at block M 8 and 16 in an H200 search run
# with stream-K on, and still within 0.4% of the best stream-K-off pair at
# 64 routes under normal routing.
SMALL_BLOCK_M = 16


def _tile(block_shape: list, warp_shape: list, num_stages: int) -> dict:
    return {
        "block_shape": block_shape,
        "warp_shape": warp_shape,
        "use_stream_k": False,
        "use_f16_accum": False,
        "num_stages": num_stages,
    }


# Measured on H200 for Muse Spark's expert GEMMs (w13 8192 x 4096, w2
# 4096 x 4096, 32 local experts) at the decode graph sizes: the fastest legal
# stream-K-off WGMMA indexed pair sharing one block M, by mean over uniform,
# normal and skewed routing, kept where it beat the heuristic rows; past 384
# routes it must also stay within 2% of them under every routing, since a
# small block M re-reads a hot expert's weights. (384, 512] keeps Humming's pick.
# Rows: [min_m, max_m, w13 config, w2 config].
_SM90_DECODE_TILES = [
    [
        64,
        128,
        _tile([16, 128, 128], [16, 32, 64], 6),
        _tile([16, 128, 128], [16, 32, 64], 6),
    ],
    [
        128,
        192,
        _tile([24, 128, 256], [24, 32, 64], 4),
        _tile([24, 128, 256], [24, 32, 64], 4),
    ],
    [
        192,
        256,
        _tile([32, 256, 128], [32, 32, 64], 4),
        _tile([32, 128, 256], [32, 32, 64], 4),
    ],
    [
        256,
        384,
        _tile([24, 256, 128], [24, 32, 64], 6),
        _tile([24, 256, 128], [24, 32, 64], 6),
    ],
    [
        384,
        512,
        _tile([32, 256, 128], [32, 32, 64], 4),
        _tile([32, 128, 256], [32, 32, 64], 4),
    ],
    [
        512,
        640,
        _tile([24, 256, 128], [24, 32, 64], 6),
        _tile([24, 256, 128], [24, 32, 64], 6),
    ],
    [
        640,
        768,
        _tile([48, 256, 128], [48, 64, 64], 4),
        _tile([48, 128, 256], [48, 32, 64], 3),
    ],
    [
        768,
        1280,
        _tile([40, 256, 128], [40, 64, 64], 3),
        _tile([40, 256, 128], [40, 64, 64], 3),
    ],
    [
        1280,
        1920,
        _tile([64, 256, 128], [64, 32, 64], 4),
        _tile([64, 256, 128], [64, 32, 64], 4),
    ],
]


def _splice_decode_tiles(table: TuningTable, sublayer: int) -> TuningTable:
    lo, hi = _SM90_DECODE_TILES[0][0], _SM90_DECODE_TILES[-1][1]
    head = [[a, min(b, lo), c] for a, b, c in table if a < lo]
    rows = [[row[0], row[1], dict(row[2 + sublayer])] for row in _SM90_DECODE_TILES]
    tail = [[max(a, hi), b, c] for a, b, c in table if b > hi]
    return head + rows + tail


def ep_valid_shape_m(
    *, num_tokens: int, top_k: int, num_local_experts: int, num_global_experts: int
) -> int:
    """The route count one EP rank's Humming expert GEMMs are picked for.

    The slowest rank sets the step, so assume the busiest case, every route of
    the batch landing on this rank, but at most MAX_ASSUMED_ROUTES_PER_EXPERT
    per local expert unless the expected share is larger: past that, padding
    block M on lightly hit experts costs more than the weight re-reads it
    saves on hot ones. Without EP this is num_tokens * top_k, SGLang's rule.
    """
    expected = num_tokens * top_k * num_local_experts // num_global_experts
    busiest = num_tokens * min(top_k, num_local_experts)
    cap = MAX_ASSUMED_ROUTES_PER_EXPERT * num_local_experts
    return max(1, expected, min(busiest, cap))


def config_for(table: TuningTable, valid_shape_m: int) -> dict:
    for min_m, max_m, config in table:
        if min_m < valid_shape_m <= max_m:
            return config
    raise ValueError(f"No Humming config covers valid_shape_m={valid_shape_m}")


def block_m_for(table: TuningTable, valid_shape_m: int) -> int:
    return config_for(table, valid_shape_m)["block_shape"][0]


def _with_small_block_m_tiles(config: dict) -> dict:
    block_m = config["block_shape"][0]
    if block_m > SMALL_BLOCK_M:
        return config
    return {
        **config,
        "block_shape": [block_m, 256, 128],
        "warp_shape": [block_m, 64, 64],
        "num_stages": 4,
    }


def _muse_config(config: dict, *, use_wgmma: bool) -> dict:
    if use_wgmma:
        config = _with_small_block_m_tiles(config)
    # Stream-K sums a tile's partial K slices in BF16 in the output buffer
    # (atomically past three slices), where Marlin reduces split-K in FP32.
    # Without it each output is one FP32 accumulation over full K, rounded
    # once to BF16, and the same on every replay.
    return {**config, "use_stream_k": False}


def ep_tuning_tables(
    w13: TuningTable, w2: TuningTable, *, use_wgmma: bool
) -> tuple[TuningTable, TuningTable]:
    """Humming's heuristic tables without stream-K, measured decode tiles on WGMMA.

    The small-block-M tiles need N % 256 == 0 and K % 128 == 0, which Humming's
    MoE padding guarantees; the decode tiles also need K % 256 == 0, which
    Muse Spark's expert sizes (multiples of 4096) meet.
    """
    w13, w2 = (
        [
            [min_m, max_m, _muse_config(config, use_wgmma=use_wgmma)]
            for min_m, max_m, config in table
        ]
        for table in (w13, w2)
    )
    if use_wgmma:
        w13, w2 = _splice_decode_tiles(w13, 0), _splice_decode_tiles(w2, 1)
    _check_tables(w13, w2)
    return w13, w2


def _check_tables(w13: TuningTable, w2: TuningTable) -> None:
    # Humming's own default is stream-K on, so a row without the key counts.
    if any(config.get("use_stream_k", True) for _, _, config in w13 + w2):
        raise ValueError("Muse's Humming experts must not use stream-K")
    # Both GEMMs read one alignment, and a block M mismatch returns garbage.
    for min_m in sorted({row[0] for row in w13} | {row[0] for row in w2}):
        if block_m_for(w13, min_m + 1) != block_m_for(w2, min_m + 1):
            raise ValueError(
                "Humming's w13 and w2 configs pick different block M at "
                f"valid_shape_m={min_m + 1}; both GEMMs read one alignment."
            )
