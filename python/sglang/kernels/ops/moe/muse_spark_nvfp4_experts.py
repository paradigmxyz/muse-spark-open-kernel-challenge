"""Routed NVFP4 experts of one Muse Spark EP rank as one persistent kernel.

It replaces the Marlin chain for W4A16 on Hopper. Packing only permutes codes and
exactly re-encodes block scales, and the chain's BF16 rounding points are kept:
outputs differ only by fp32 sum order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import msgspec
import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.jit.utils.arch import get_activation_cuda_cflags
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Fixed by the kernel: one EP8 rank of Muse Spark Open.
NUM_LOCAL_EXPERTS = 32
HIDDEN_SIZE = 4096
TOP_K = 8
# The kernel's post-expert RMSNorm: weight first, then normalize with this eps.
POST_NORM_EPS = 1e-8
# Tokens per launch (kernel MAXM): route lists must fit in shared memory.
_MAX_TOKENS_PER_LAUNCH = 1024
_MAX_PAIRS = _MAX_TOKENS_PER_LAUNCH * TOP_K
# Rows of a route-row launch (that build's MAXM); arbitrary.
_MAX_ROWS_PER_LAUNCH = 20480
# Kernel SCRATCH_PAIRS: rows per copy of the row scratch, in every build.
_SCRATCH_ROWS = max(_MAX_PAIRS, _MAX_ROWS_PER_LAUNCH)
# Kernel LAUNCH_FILL_ROWS: rows laid out before the next token opens a launch.
_LAUNCH_FILL_ROWS = _MAX_ROWS_PER_LAUNCH - (TOP_K - 1)
_LAYOUT_CHUNK_TOKENS = 256  # kernel CHUNK_TOKENS (route-row layout)
# Kernel WMAXN: routes of the widest expert pass.
_MAX_ROUTES_PER_PASS = 128
# Kernel TILE_PAD_ROWS: padding rows of a launch's packed operand tiles (kernel-checked).
_TILE_PAD_ROWS = (
    16
    * (
        (_SCRATCH_ROWS + NUM_LOCAL_EXPERTS * (_MAX_ROUTES_PER_PASS - 1))
        // _MAX_ROUTES_PER_PASS
    )
    - NUM_LOCAL_EXPERTS
)
_TILE_SCRATCH_BYTES = (_SCRATCH_ROWS + _TILE_PAD_ROWS) * 2 * HIDDEN_SIZE
_SENTINEL = -1  # 0xFFFF in the BF16 scratch rows: not written yet
_CTRL_INTS = 1024  # the kernel's control counters
# Kernel WMIN: the tokens an expert needs to take the wide-tile path.
_WIDE_PATH_MIN_TOKENS = 9
# Kernel MAX_CALL_TOKENS of the multi-pass build (its 64 (expert, pass) entries).
_MULTI_PASS_MAX_TOKENS = 32
# Kernel MAX_CTAS: the persistent grid its schedule arrays hold.
_MAX_CTAS = 135
_GRANULE_BYTES = 1152  # 16 rows x 128 columns: 1024 B of codes + 128 B of scales
# Kernel RMAX: bank rows after the local experts, for copies of other ranks' experts.
MAX_REPLICA_ROWS = 4
# Kernel replica table: the count, then an entry per replica row of each of 8 ranks.
REPLICA_TABLE_INTS = 1 + 8 * MAX_REPLICA_ROWS
# Larger calls run as route-row launches, which do not move experts to replicas.
MAX_REPLICA_TOKENS = _MAX_TOKENS_PER_LAUNCH


class MuseSparkNvfp4ExpertsScratch(msgspec.Struct, frozen=True):
    """Per-device scratch shared by every layer (1.06 GB); calls on a device must be
    serialized. Allocate while the weights load: first use may be in a CUDA graph
    capture, and the KV pool is sized from what is free after loading."""

    inter: torch.Tensor
    zbuf: torch.Tensor
    token_tiles: torch.Tensor
    inter_tiles: torch.Tensor
    prev_routes: torch.Tensor
    ctrl: torch.Tensor
    no_replicas: torch.Tensor  # an empty replica table
    num_blocks: int


@cache_once
def muse_spark_nvfp4_experts_scratch(
    device: torch.device,
) -> MuseSparkNvfp4ExpertsScratch:
    rows = 2 * (_SCRATCH_ROWS + 1)

    def sentinel_rows() -> torch.Tensor:
        filled = torch.full(
            (rows, HIDDEN_SIZE), _SENTINEL, dtype=torch.int16, device=device
        )
        return filled.view(torch.bfloat16)

    return MuseSparkNvfp4ExpertsScratch(
        inter=sentinel_rows(),
        zbuf=sentinel_rows(),
        token_tiles=torch.zeros(_TILE_SCRATCH_BYTES, dtype=torch.uint8, device=device),
        inter_tiles=torch.zeros(_TILE_SCRATCH_BYTES, dtype=torch.uint8, device=device),
        prev_routes=torch.full(
            (2 * _SCRATCH_ROWS,), NUM_LOCAL_EXPERTS, dtype=torch.uint8, device=device
        ),
        ctrl=torch.zeros(_CTRL_INTS, dtype=torch.int32, device=device),
        no_replicas=torch.zeros(REPLICA_TABLE_INTS, dtype=torch.int32, device=device),
        num_blocks=min(
            torch.cuda.get_device_properties(device).multi_processor_count, _MAX_CTAS
        ),
    )


def _variant(num_tokens: int) -> tuple[str, tuple[str, ...]]:
    # Up to 32 tokens: builds without the wide-tile path. Bounds are capacities, not tuning.
    if num_tokens < _WIDE_PATH_MIN_TOKENS:
        return "rows8", ("-DA_PATH_ONLY", "-DEARLYARR")
    if num_tokens <= _MULTI_PASS_MAX_TOKENS:
        return "rows32", ("-DA_PATH_ONLY", "-DMPASS", "-DEARLYARR")
    if num_tokens <= _MAX_TOKENS_PER_LAUNCH:
        return "full", ()
    return "route_rows", ("-DROW_SLOTS_N=1",)


@cache_once
def _jit_module(variant: str, flags: tuple[str, ...]) -> Module:
    route_rows = variant == "route_rows"
    return load_jit(
        "muse_spark_nvfp4_experts",
        variant,
        cuda_files=["muse_spark/nvfp4_experts_launch.cuh"],
        extra_cuda_cflags=[
            *get_activation_cuda_cflags(),
            f"-DMAXM_N={_MAX_ROWS_PER_LAUNCH if route_rows else _MAX_TOKENS_PER_LAUNCH}",
            f"-DSCRATCH_PAIRS_N={_SCRATCH_ROWS}",
            *flags,
        ],
        cuda_wrappers=[
            (
                "forward",
                "muse_spark_nvfp4_experts_route_rows_forward"
                if route_rows
                else "muse_spark_nvfp4_experts_forward",
            )
        ],
    )


def _scale_bytes(scale: torch.Tensor) -> torch.Tensor:
    """E4M3 block scales -> the E5M3 bytes Marlin keeps: the high byte of
    ``fp16(scale * 2^7) << 1``, exact for every finite E4M3 value (sign shifted out)."""
    half = scale.to(torch.bfloat16).to(torch.half) * 128.0
    return (half.view(torch.int16) << 1).view(torch.uint8)[..., 1::2].to(torch.int64)


def _place_code_bits(
    cv: torch.Tensor, m: int, e0: int, e1: int, s: int
) -> torch.Tensor:
    return (
        ((cv & 1) << m)
        | (((cv >> 1) & 1) << e0)
        | (((cv >> 2) & 1) << e1)
        | (((cv >> 3) & 1) << s)
    )


def _pack_matrix(w: torch.Tensor, sf: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """One expert's matrix: w uint8 [R, K/2], sf e4m3 [R, K/16], rows [n_mt, 16] (row of
    each m-tile row) -> uint8 [n_mt, 32 granules, 1152], granule G for K [128 G, 128 G +
    128): codes [chunk 2][lane 32][16 B] (a lane's word: its 8 codes of an mma k-step),
    then scales [lane 32][chunk 2][rows g, g + 8]."""
    dev = w.device
    R = w.shape[0]
    K = w.shape[1] * 2
    assert K == HIDDEN_SIZE
    codes = torch.stack([w & 0x0F, w >> 4], dim=-1).view(R, K).to(torch.int32)
    # A zero block scale zeroes the block whatever its codes are.
    codes.mul_((sf.float() != 0).repeat_interleave(16, dim=1))
    sbytes = _scale_bytes(sf)
    n_mt = rows.shape[0]
    lane = torch.arange(32, device=dev)
    g, c = lane // 4, lane % 4
    p = torch.arange(8, device=dev).view(8, 1, 1, 1)
    j = torch.arange(8, device=dev).view(1, 8, 1, 1)
    s = torch.arange(4, device=dev).view(1, 1, 1, 4)
    k0 = (512 * p + 64 * j + 16 * c.view(1, 1, 32, 1) + 4 * s).view(1, 8, 8, 32, 4)
    rg = rows[:, g].view(n_mt, 1, 1, 32, 1)
    rh = rows[:, g + 8].view(n_mt, 1, 1, 32, 1)
    # bit positions (m, e0, e1, s) per code: a0 in place, a1 / a2 rotated left by 10 / 13, a3 via the multiply spread
    word = (
        _place_code_bits(cv=codes[rg, k0], m=6, e0=7, e1=8, s=15)
        | _place_code_bits(cv=codes[rg, k0 + 1], m=22, e0=23, e1=24, s=31)
        | _place_code_bits(cv=codes[rh, k0], m=28, e0=29, e1=30, s=5)
        | _place_code_bits(cv=codes[rh, k0 + 1], m=12, e0=13, e1=14, s=21)
        | _place_code_bits(cv=codes[rg, k0 + 2], m=25, e0=26, e1=27, s=2)
        | _place_code_bits(cv=codes[rg, k0 + 3], m=9, e0=10, e1=11, s=18)
        | _place_code_bits(cv=codes[rh, k0 + 2], m=4, e0=0, e1=1, s=3)
        | _place_code_bits(cv=codes[rh, k0 + 3], m=20, e0=16, e1=17, s=19)
    )
    # word: int32 [n_mt, 8p, 8j, 32, 4]
    code_bytes = (
        word.contiguous().view(torch.uint8).view(n_mt, 32, 1024)
    )  # j = 2 G' + jj: granule 4p + G'
    # scales: [n_mt, 8p, 32 lanes, 8j, 2 (rows g, g+8)] of block 32p + 4j + c
    h = torch.arange(2, device=dev)
    srow = rows[:, (g.view(32, 1) + 8 * h.view(1, 2))].view(n_mt, 1, 32, 1, 2)
    blk = (
        32 * torch.arange(8, device=dev).view(8, 1, 1, 1)
        + 4 * torch.arange(8, device=dev).view(1, 1, 8, 1)
        + c.view(1, 32, 1, 1)
    ).view(1, 8, 32, 8, 1)
    sc = (
        sbytes[srow, blk]
        .to(torch.uint8)
        .view(n_mt, 8, 32, 4, 2, 2)
        .permute(0, 1, 3, 2, 4, 5)
    )
    scale_bytes = sc.contiguous().view(n_mt, 32, 128)
    return torch.cat([code_bytes, scale_bytes], dim=-1).contiguous()


def kernel_global_scale(global_scale: torch.Tensor) -> torch.Tensor:
    """Per-expert fp32 scale the kernel multiplies by: 2^7 x the BF16 global scale."""
    return (global_scale.to(torch.bfloat16).to(torch.float32) * 128.0).contiguous()


def pack_muse_spark_nvfp4_experts(
    *,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    spare_rows: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack NVFP4 expert weights into the kernel's unit layout.

    ``w13`` uint8 ``[experts, 2 * 4096, 4096 / 2]`` (two E2M1 codes a byte, gate then up
    rows), E4M3 block scales ``[experts, 2 * 4096, 4096 / 16]``; ``w2`` likewise, 4096
    rows. Returns uint8 ``[experts + spare_rows, 512 / 256, 32, 1152]`` (w13 / w2): a unit
    per 16 output rows (8 gate + 8 up for w13) of 32 granules; spare (replica) rows zero.
    """
    device = w13.device
    inter = w13.shape[1] // 2
    lane8 = torch.arange(8, device=device)
    unit = torch.arange(inter // 8, device=device).view(-1, 1)
    rows13 = torch.cat([8 * unit + lane8, inter + 8 * unit + lane8], dim=1)
    rows2 = 16 * torch.arange(w2.shape[1] // 16, device=device).view(
        -1, 1
    ) + torch.arange(16, device=device)
    num_experts = w13.shape[0]
    packed13 = torch.zeros(
        (num_experts + spare_rows, rows13.shape[0], 32, _GRANULE_BYTES),
        dtype=torch.uint8,
        device=device,
    )
    packed2 = torch.zeros(
        (num_experts + spare_rows, rows2.shape[0], 32, _GRANULE_BYTES),
        dtype=torch.uint8,
        device=device,
    )
    for e in range(num_experts):
        packed13[e] = _pack_matrix(w=w13[e], sf=w13_scale[e], rows=rows13)
        packed2[e] = _pack_matrix(w=w2[e], sf=w2_scale[e], rows=rows2)
    return packed13, packed2


def _route_table_ints(num_tokens: int) -> int:
    """int32 elements of the route-row build's layout scratch (kernel RouteTable::ints)."""
    num_launches = -(-num_tokens * TOP_K // _LAUNCH_FILL_ROWS)
    num_chunks = -(-num_tokens // _LAYOUT_CHUNK_TOKENS)
    return (
        3 * num_launches * _MAX_ROWS_PER_LAUNCH
        + num_tokens * (TOP_K + 1)
        + (num_launches + 1)
        + 2 * num_launches * NUM_LOCAL_EXPERTS
        + num_chunks * (NUM_LOCAL_EXPERTS + 1)
    )


@debug_kernel_api
def muse_spark_nvfp4_experts(
    *,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    post_norm_weight: torch.Tensor,
    local_start: int,
    replica_table: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Weighted sum of the post-normed outputs of the local experts each token routes to.

    ``hidden_states`` bf16 ``[tokens, 4096]`` (pre-expert normed), ``topk_ids`` int32 /
    ``topk_weights`` fp32 ``[tokens, 8]`` (global ids), local experts ``local_start ..
    local_start + 31``, ``w13`` / ``w2`` from `pack_muse_spark_nvfp4_experts`, scales from
    `kernel_global_scale` per bank row, ``post_norm_weight`` fp32 ``[4096]``. Tokens
    without a local expert get zeros. Bank rows past the 32 local ones hold the experts of
    ``replica_table`` (int32 ``[REPLICA_TABLE_INTS]``, the same on every rank: the count,
    then every rank's ``id | host rank << 8 | bank row << 16``, most popular first, a host
    never the owner); in calls of <= 1,024 tokens a routed entry moves to its host when
    that leaves the host fewer experts than the owner had.
    """
    num_tokens = hidden_states.shape[0]
    scratch = muse_spark_nvfp4_experts_scratch(hidden_states.device)
    variant, flags = _variant(num_tokens)
    if out is None:
        out = torch.empty_like(hidden_states)
    operands = (
        w13,
        w2,
        w13_scale,
        w2_scale,
        post_norm_weight,
        scratch.inter,
        scratch.zbuf,
        scratch.token_tiles,
        scratch.inter_tiles,
        scratch.prev_routes,
        scratch.ctrl,
        out,
        local_start,
        scratch.num_blocks,
    )
    if num_tokens > _MAX_TOKENS_PER_LAUNCH:
        # Launches filled with local routes (a row per route), not tokens.
        route_table = torch.empty(
            _route_table_ints(num_tokens), dtype=torch.int32, device=out.device
        )
        _jit_module(variant=variant, flags=flags).forward(
            hidden_states, topk_ids, topk_weights, route_table, *operands
        )
    else:
        _jit_module(variant=variant, flags=flags).forward(
            hidden_states,
            topk_ids,
            topk_weights,
            scratch.no_replicas if replica_table is None else replica_table,
            *operands,
        )
    return out
