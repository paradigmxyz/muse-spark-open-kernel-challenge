"""Routed NVFP4 experts for Muse Spark on Hopper (CUDA JIT).

Replaces the Marlin W4A16 sequence (align, gate/up GEMM, SiLU, down GEMM) with one streaming
kernel that returns the same per-route expert outputs, bit for bit: it groups and cuts its sums
the way the Marlin launch for the batch does (``MarlinLaunch``). See
``muse_spark/nvfp4_moe_sm90.cuh``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# The kernel is compiled for these shapes (see the constants in nvfp4_moe_sm90.cuh).
EXPERT_SIZE = 4096  # expert hidden size and intermediate size
TOPK = 8
MAX_LOCAL_EXPERTS = 32
# A launch plans its passes in the shared memory of every thread block up to these sizes, and
# with moe_plan's tables in global memory above them (nvfp4_moe_sm90.cuh).
_FUSED_TOKENS = 512
_FUSED_PASSES = 192
MAX_TOKENS = 16384  # per launch
_PASS_TOKENS = 32
# In a launch without cuts that moe_plan plans, where an expert has many passes and each one
# re-reads the expert's weights.
_WIDE_PASS_TOKENS = 96
_WORK_INTS = 3 + _FUSED_PASSES  # struct Work
_PLAN_ROUTING_SLICES = 32  # PLAN_NCW in nvfp4_moe_sm90.cuh
# K per stage of the weight stream, in 64-wide chunks; one bulk copy brings a 256-row block's stage.
_STAGE_CHUNKS = 4
# The decode leaves each weight at e2m1 * scale * 2^-62; the global scale carries the rest.
_GLOBAL_SCALE_SHIFT = 2.0**62

# Where the four bits (sign, e1, e0, m) of the eight codes in a 32-bit word go: one entry per
# A register and half (lo = the lower K index). fp4x8 in the kernel reads them back.
_BIT_POS = {
    (0, 0): (15, 8, 7, 6),
    (0, 1): (31, 24, 23, 22),
    (1, 0): (12, 5, 4, 3),
    (1, 1): (28, 21, 20, 19),
    (2, 0): (9, 2, 1, 0),
    (2, 1): (25, 18, 17, 16),
    (3, 0): (13, 11, 10, 14),
    (3, 1): (29, 27, 26, 30),
}


class PackedNvfp4Experts(NamedTuple):
    w13: torch.Tensor  # uint8, gate/up weights in the kernel's stage layout
    s13: torch.Tensor  # uint8, their block scales
    w2: torch.Tensor  # uint8, down weights
    s2: torch.Tensor  # uint8, their block scales
    gs13: torch.Tensor  # [E] bf16, bf16(global scale) * 2^62
    gs2: torch.Tensor  # [E] bf16
    scales_normal: bool  # every block scale is a normal E4M3 value


def nvfp4_moe_sm90_supports(
    *,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_local_experts: int,
) -> bool:
    """Whether the kernel, compiled for Muse Spark's expert shapes, covers this layer."""
    return (
        hidden_size == EXPERT_SIZE
        and intermediate_size == EXPERT_SIZE
        and top_k == TOPK
        and num_local_experts <= MAX_LOCAL_EXPERTS
    )


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_spark_nvfp4_moe_sm90",
        cuda_files=["muse_spark/nvfp4_moe_sm90.cuh"],
        cuda_wrappers=[("run", "muse_spark_nvfp4_moe_sm90")],
    )


def _pack_weights(
    packed: torch.Tensor, lo_rows: torch.Tensor, hi_rows: torch.Tensor
) -> torch.Tensor:
    """Packed E2M1 [E, R, K/2] uint8 -> int32 [E, tiles, K/64, 32 lanes, 4 words].

    Tile t's MMA rows g and g + 8 are weight rows lo_rows[t, g] and hi_rows[t, g]. MMA step j
    of chunk c takes K [64c + 16j, 64c + 16j + 16), one NVFP4 scale block per row; word j of
    lane 4g + q holds the step's k positions 2q, 2q + 1, 2q + 8 and 2q + 9 of both rows.
    """
    codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).flatten(-2)
    num_experts, _, k = codes.shape
    tiles = lo_rows.shape[0]
    # [e, tile, g, chunk, step, k position]
    shape = (num_experts, tiles, 8, k // 64, 4, 16)
    q = torch.arange(4, device=packed.device)[:, None]
    kpos = 2 * q + torch.tensor([0, 1, 8, 9], device=packed.device)[None, :]
    # [e, tile, g, chunk, step, q, value] -> [e, tile, g, chunk, q, word, value]
    lo = codes[:, lo_rows.reshape(-1)].view(shape)[..., kpos].transpose(4, 5)
    hi = codes[:, hi_rows.reshape(-1)].view(shape)[..., kpos].transpose(4, 5)
    word = torch.zeros(lo.shape[:-1], dtype=torch.int32, device=packed.device)
    for reg, (src, first) in enumerate(((lo, 0), (hi, 0), (lo, 2), (hi, 2))):
        for half in range(2):
            code = src[..., first + half].to(torch.int32)
            for bit, pos in zip((3, 2, 1, 0), _BIT_POS[(reg, half)]):
                word |= ((code >> bit) & 1) << pos
    # [e, tile, g, chunk, q, word] -> [e, tile, chunk, g, q, word]: lane = 4g + q
    return word.permute(0, 1, 3, 2, 4, 5).contiguous()


def _pack_scales(
    scales: torch.Tensor, lo_rows: torch.Tensor, hi_rows: torch.Tensor
) -> torch.Tensor:
    """E4M3 block scales [E, R, K/16] -> uint8 [E, tiles, K/64, 8 row pairs, 8 bytes].

    Row pair g of a chunk holds, for MMA steps 0-1 and then 2-3, the bytes
    [lo row of the first, lo row of the second, hi row of the first, hi row of the second].
    """
    s = scales.view(torch.uint8)
    num_experts = s.shape[0]
    tiles = lo_rows.shape[0]
    # [e, tile, g, chunk, step pair, step]
    shape = (num_experts, tiles, 8, s.shape[-1] // 4, 2, 2)
    lo = s[:, lo_rows.reshape(-1)].view(shape)
    hi = s[:, hi_rows.reshape(-1)].view(shape)
    both = torch.stack((lo, hi), dim=-2)  # [e, tile, g, chunk, step pair, row, step]
    # -> [e, tile, chunk, g, step pair, row, step]
    both = both.permute(0, 1, 3, 2, 4, 5, 6)
    return both.reshape(num_experts, tiles, -1, 8, 8).contiguous()


def _to_stage_layout(
    weights: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Group 16 tiles (a 256-row block) per K stage, so that a stage is one bulk copy each."""
    e, tiles = weights.shape[0], weights.shape[1]
    ch = _STAGE_CHUNKS
    w = weights.view(torch.uint8).view(e, tiles // 16, 16, 64 // ch, ch, 32, 16)
    w = w.permute(0, 1, 3, 2, 4, 5, 6).contiguous()
    s = scales.view(e, tiles // 16, 16, 64 // ch, ch, 8, 8)
    s = s.permute(0, 1, 3, 2, 4, 5, 6).contiguous()
    return w, s


@torch.no_grad()
def pack_nvfp4_experts_sm90(
    *,
    w13: torch.Tensor,  # [E, 2I, H/2] uint8, gate rows then up rows, two E2M1 codes per byte
    w13_scale: torch.Tensor,  # [E, 2I, H/16] float8_e4m3fn
    w13_global_scale: torch.Tensor,  # [E] fp32, the gate scale (shared with up, as in Marlin)
    w2: torch.Tensor,  # [E, H, I/2] uint8
    w2_scale: torch.Tensor,  # [E, H, I/16] float8_e4m3fn
    w2_global_scale: torch.Tensor,  # [E] fp32
) -> PackedNvfp4Experts:
    """Repack one layer's local experts for ``nvfp4_moe_sm90``."""
    device = w13.device
    inter = w13.shape[1] // 2
    g = torch.arange(8, device=device)[None, :]
    r13 = torch.arange(inter // 8, device=device)[:, None]
    r2 = torch.arange(w2.shape[1] // 16, device=device)[:, None]
    # A gate/up tile pairs 8 gate rows with their up rows; a down tile is 16 rows.
    w13_rows = (8 * r13 + g, inter + 8 * r13 + g)
    w2_rows = (16 * r2 + g, 16 * r2 + 8 + g)
    w13_packed, s13_packed = _to_stage_layout(
        _pack_weights(w13, *w13_rows), _pack_scales(w13_scale, *w13_rows)
    )
    w2_packed, s2_packed = _to_stage_layout(
        _pack_weights(w2, *w2_rows), _pack_scales(w2_scale, *w2_rows)
    )
    scales_normal = all(
        bool(((s.view(torch.uint8) & 0x78) != 0).all()) for s in (w13_scale, w2_scale)
    )

    def global_scale(gs: torch.Tensor) -> torch.Tensor:
        # Marlin multiplies by bf16(global scale); the shift is exact.
        rounded = gs.to(torch.bfloat16).to(torch.float32)
        return (rounded * _GLOBAL_SCALE_SHIFT).to(torch.bfloat16).contiguous()

    return PackedNvfp4Experts(
        w13=w13_packed,
        s13=s13_packed,
        w2=w2_packed,
        s2=s2_packed,
        gs13=global_scale(w13_global_scale),
        gs2=global_scale(w2_global_scale),
        scales_normal=scales_normal,
    )


class MarlinLaunch(NamedTuple):
    """What the Marlin path would do with a batch; its sums depend on it."""

    block_size_m: int  # rows per routing block
    # CUDA grid of the gate/up GEMM; 0: its cuts are not reproduced.
    gate_up_thread_blocks: int
    down_thread_blocks: int


# Passes of up to _PASS_TOKENS (or _WIDE_PASS_TOKENS) routes and no cuts.
_NO_CUTS = MarlinLaunch(_PASS_TOKENS, 0, 0)
_NO_CUTS_WIDE = MarlinLaunch(_WIDE_PASS_TOKENS, 0, 0)


def nvfp4_moe_sm90_work_buffer(device: torch.device) -> torch.Tensor:
    """The kernel's cross-CTA counters; it leaves them zero after every call."""
    return torch.zeros(_WORK_INTS, dtype=torch.int32, device=device)


def _pass_bound(
    num_tokens: int, block_size_m: int, num_local_experts: int, pass_tokens: int
) -> int:
    """pass_bound in nvfp4_moe_sm90.cuh: upper bound on a launch's passes."""
    passes_per_block = -(-block_size_m // pass_tokens)
    routes_per_pass = block_size_m // passes_per_block
    return num_tokens * TOPK // routes_per_pass + 2 * num_local_experts


def _plan_ints(num_tokens: int, passes: int) -> int:
    """plan_ints in nvfp4_moe_sm90.cuh: header, pass table, counters, pass of each route, routing."""
    routing = (
        3 * MAX_LOCAL_EXPERTS
        + 3
        + _PLAN_ROUTING_SLICES * MAX_LOCAL_EXPERTS
        + 16 * num_tokens
    )
    return 8 + 5 * passes + 4 + passes + 8 * num_tokens + routing


def nvfp4_moe_sm90(
    x: torch.Tensor,  # [M, 4096] bf16, after the pre-expert norm
    topk_ids: torch.Tensor,  # [M, 8] int32, global expert ids
    experts: PackedNvfp4Experts,
    *,
    local_expert_start: int,
    num_local_experts: int,
    num_experts: int,
    work: torch.Tensor,
    marlin: MarlinLaunch,
) -> torch.Tensor:
    """Each route's expert output, [M, 8, 4096] bf16; other ranks' slots stay undefined.

    ``num_experts`` is the layer's expert count over all ranks. With more than one row block
    of routes per expert on average, some expert spans several blocks; Marlin's sort kernel
    then fills them in a different order on every call, and its sums with it, so there are
    no cuts to reproduce.
    """
    num_tokens = x.shape[0]
    out = torch.empty((num_tokens, TOPK, EXPERT_SIZE), dtype=x.dtype, device=x.device)
    module = _jit_module()
    no_cuts = num_tokens * TOPK > num_experts * marlin.block_size_m
    if no_cuts:
        marlin = _NO_CUTS
    # Marlin's cuts follow the whole batch; without them the tokens are independent.
    assert num_tokens <= MAX_TOKENS or no_cuts
    for start in range(0, num_tokens, MAX_TOKENS):
        stop = min(start + MAX_TOKENS, num_tokens)
        launch, pass_tokens = marlin, _PASS_TOKENS
        passes = _pass_bound(
            stop - start, launch.block_size_m, num_local_experts, pass_tokens
        )
        fused = stop - start <= _FUSED_TOKENS and passes <= _FUSED_PASSES
        if no_cuts and not fused:
            launch, pass_tokens = _NO_CUTS_WIDE, _WIDE_PASS_TOKENS
            passes = _pass_bound(
                stop - start, launch.block_size_m, num_local_experts, pass_tokens
            )
        act_tiles = torch.empty(
            (pass_tokens * passes, EXPERT_SIZE), dtype=x.dtype, device=x.device
        )
        inter_tiles = torch.empty_like(act_tiles)
        plan = torch.empty(
            0 if fused else _plan_ints(stop - start, passes),
            dtype=torch.int32,
            device=x.device,
        )
        module.run(
            x[start:stop],
            topk_ids[start:stop],
            experts.w13,
            experts.s13,
            experts.w2,
            experts.s2,
            experts.gs13,
            experts.gs2,
            act_tiles,
            inter_tiles,
            out[start:stop],
            work,
            plan,
            local_expert_start,
            num_local_experts,
            launch.block_size_m,
            launch.gate_up_thread_blocks,
            launch.down_thread_blocks,
            experts.scales_normal,
            pass_tokens,
        )
    return out
