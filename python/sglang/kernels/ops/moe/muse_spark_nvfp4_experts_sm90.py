"""Routed NVFP4 experts for Muse Spark on Hopper (CUDA JIT).

Replaces the two Marlin GEMMs and the activation between them for one rank's
experts: pre-expert RMSNorm, gate/up GEMM, SwiGLU and down GEMM run in two
kernel launches, with the NVFP4 weights dequantized in registers and fed to
``wgmma`` as BF16. Above 256 tokens two launches come first, four in all: a fill
that zeroes the route counts and a kernel that counts the routes. Products are
exact and accumulate in fp32, as on the Marlin path; see
``muse_spark/nvfp4_experts_sm90.cuh``.

The kernel is specialized to the released checkpoint's expert shape (32 local
experts of 4096 x 4096, top-8); other shapes and devices keep Marlin.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# The expert shape the kernel is compiled for: kNumLocalExperts, kExpertDim and
# kTopK in nvfp4_experts_sm90.cuh.
_NUM_LOCAL_EXPERTS = 32
_EXPERT_DIM = 4096
_TOPK = 8

# Weight layout shared with nvfp4_experts_sm90.cuh: per (128 output rows, 64 input
# columns) one block of 4096 code bytes followed by 512 block-scale bytes
# (kWeightBlockBytes).
_ROWS_PER_BLOCK = 128
_COLS_PER_BLOCK = 64
_BLOCK_BYTES = 4608
# E4M3 byte of 1.0, the scale given to a block whose own scale is zero.
_UNIT_SCALE_BYTE = 0x38

# An expert's routes fill row tiles, which hold under 64 rows beyond the routes. The
# plan has room for a tile per 32 routes plus two per expert, more than any plan
# lists. These bound the buffers below and must match kMaxPadRows, kPlanTileRoutes
# and kPlanTileDone (the plan header) in the .cuh.
_MAX_PAD_ROWS = 64
_PLAN_TILE_ROUTES = 32
_PLAN_HEADER_INTS = 128
# kBlockRoutesMaxTokens in the .cuh: up to here the gather kernel works out the
# routes itself; above, a route-position kernel counts them with atomics into
# plan[:32], which must then start at zero.
_BLOCK_ROUTES_MAX_TOKENS = 256

# Bit positions of (m0, m1, m2, sign) of the E2M1 code in nibble slot i of a 32-bit
# weight word; convert8() in the .cuh extracts each slot with one mask after a rotate.
_CODE_BIT_POS = (
    (0, 1, 26, 9),
    (28, 29, 30, 5),
    (2, 3, 4, 11),
    (6, 7, 8, 15),
    (16, 17, 10, 25),
    (12, 13, 14, 21),
    (18, 19, 20, 27),
    (22, 23, 24, 31),
)
# Nibble slot of the code at (row half, column pair, column parity) within a word.
_SLOT_ORDER = (3, 7, 1, 5, 2, 6, 0, 4)


def nvfp4_experts_sm90_supported(
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    device_capability: Optional[Tuple[int, int]],
) -> bool:
    return (
        device_capability == (9, 0)
        and num_local_experts == _NUM_LOCAL_EXPERTS
        and hidden_size == _EXPERT_DIM
        and intermediate_size == _EXPERT_DIM
        and top_k == _TOPK
    )


def block_scales_supported(*block_scales: torch.Tensor) -> bool:
    """Whether the kernel decodes every block scale exactly.

    It does for positive normal E4M3 bytes (0x08..0x7E), and for zero, which the
    repack turns into zero codes. Subnormal, negative and NaN encodings are not.
    """
    for scale in block_scales:
        raw = scale.view(torch.uint8)
        if bool((((raw < 0x08) & (raw != 0)) | (raw > 0x7E)).any()):
            return False
    return True


def pack_nvfp4_expert_weights(
    weight: torch.Tensor,  # [E, N, K / 2] uint8, E2M1 code pairs, low nibble first
    block_scale: torch.Tensor,  # [E, N, K / 16] fp8 e4m3
    *,
    gated: bool,
) -> torch.Tensor:
    """Lossless repack to [E, N / 128, K / 64, 4608] uint8 for the sm_90 kernel.

    ``gated`` interleaves the gate and up halves of ``N`` so that one 128-row block
    holds 64 gate rows and their 64 up rows. A block with a zero scale is stored as
    zero codes with scale 1.0: the same weights, and no zero for the kernel to decode.
    """
    num_experts, n, half_k = weight.shape
    k = 2 * half_k
    row_blocks, col_blocks = n // _ROWS_PER_BLOCK, k // _COLS_PER_BLOCK
    device = weight.device
    if gated:
        block = torch.arange(row_blocks, device=device).view(row_blocks, 1, 1)
        group = torch.arange(8, device=device).view(1, 8, 1)
        lane = torch.arange(16, device=device).view(1, 1, 16)
        base = 64 * block + 8 * group + lane
        row_perm = torch.where(lane < 8, base, n // 2 + base - 8).reshape(-1)
    else:
        row_perm = torch.arange(n, device=device)

    packed = torch.empty(
        (num_experts, row_blocks, col_blocks, _BLOCK_BYTES),
        dtype=torch.uint8,
        device=device,
    )
    scale_bytes = block_scale.view(torch.uint8)
    for expert in range(num_experts):
        rows, scales = weight[expert], scale_bytes[expert]
        zero_scale = scales == 0
        if bool(zero_scale.any()):
            # One scale covers 16 codes, i.e. 8 weight bytes.
            rows = rows.masked_fill(zero_scale.repeat_interleave(8, dim=-1), 0)
            scales = scales.masked_fill(zero_scale, _UNIT_SCALE_BYTE)
        rows = rows[row_perm]
        codes = torch.stack((rows & 15, rows >> 4), dim=-1).flatten(-2)  # [N, K]
        # Rows split as [block, warpgroup, warp, half, lane group]; columns as
        # [column block, k16 step, column pair, thread, parity].
        codes = codes.view(row_blocks, 2, 4, 2, 8, col_blocks, 4, 2, 4, 2)
        codes = codes.permute(0, 5, 1, 2, 4, 8, 6, 3, 7, 9)
        codes = codes.reshape(row_blocks, col_blocks, -1, 8).to(torch.int32)
        words = torch.zeros(codes.shape[:-1], dtype=torch.int32, device=device)
        for index, slot in enumerate(_SLOT_ORDER):
            for bit, position in enumerate(_CODE_BIT_POS[slot]):
                words |= ((codes[..., index] >> bit) & 1) << position
        # Little-endian bytes of each word, in place.
        packed[expert, :, :, :4096] = words.view(torch.uint8).reshape(
            row_blocks, col_blocks, 4096
        )
        # Scales follow the same row order, one per k16 step and row.
        scales = scales[row_perm].view(row_blocks, 2, 4, 2, 8, col_blocks, 4)
        packed[expert, :, :, 4096:] = scales.permute(0, 5, 1, 2, 4, 6, 3).reshape(
            row_blocks, col_blocks, 512
        )
    return packed


@cache_once
def _jit_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "muse_spark_nvfp4_experts_sm90",
        *args,
        cuda_files=["muse_spark/nvfp4_experts_sm90.cuh"],
        cuda_wrappers=[
            (
                "muse_spark_nvfp4_experts_sm90",
                f"muse_spark_nvfp4_experts_sm90<{args}>",
            )
        ],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


def build_nvfp4_experts_sm90() -> None:
    """Compile the kernels behind ``nvfp4_experts_sm90``, or load them from the JIT cache.

    Meant for weight-loading time: a build failure then surfaces while the layer can
    still keep another backend, not at the first forward.
    """
    _jit_module()


@cache_once
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def nvfp4_experts_sm90(
    x: torch.Tensor,  # [T, 4096] bf16, before the pre-expert norm
    topk_ids: torch.Tensor,  # [T, 8] int32, global expert ids
    *,
    gate_up: torch.Tensor,  # [32, 64, 64, 4608] uint8, from pack_nvfp4_expert_weights
    down: torch.Tensor,  # [32, 32, 64, 4608] uint8
    gate_up_scale: torch.Tensor,  # [32] fp32, per-expert global scale
    down_scale: torch.Tensor,  # [32] fp32
    local_expert_offset: int,
    apply_norm: bool,
    norm_weight: Optional[torch.Tensor],  # [4096] bf16
    norm_eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns (rows [R, 4096] bf16, slot_rows [T, 8] int32).

    ``slot_rows[t, k]`` is the row of ``rows`` holding the output of token ``t``'s
    k-th expert, or -1 when that expert lives on another rank.
    """
    num_tokens = x.shape[0]
    max_rows = num_tokens * _TOPK + _NUM_LOCAL_EXPERTS * _MAX_PAD_ROWS
    max_tiles = num_tokens * _TOPK // _PLAN_TILE_ROUTES + 2 * _NUM_LOCAL_EXPERTS
    # A multiple of 4 keeps the int4 tile list after the progress counters aligned.
    max_tiles = -(-max_tiles // 4) * 4
    # [0]: gathered input, [1]: gate/up output after SwiGLU, [2]: down output.
    rows = torch.empty(
        (3, max_rows, _EXPERT_DIM), dtype=torch.bfloat16, device=x.device
    )
    # [0]: local expert id, [1]: position within the expert, [2]: slot_rows.
    routes = torch.empty((3, num_tokens, _TOPK), dtype=torch.int32, device=x.device)
    # [0:32]: route counts, then the work counter, per-tile progress and the tile plan.
    plan = torch.empty(
        _PLAN_HEADER_INTS + 5 * max_tiles, dtype=torch.int32, device=x.device
    )
    if num_tokens > _BLOCK_ROUTES_MAX_TOKENS:
        plan[:_NUM_LOCAL_EXPERTS].zero_()
    _jit_module().muse_spark_nvfp4_experts_sm90(
        x,
        topk_ids,
        norm_weight,
        gate_up,
        down,
        gate_up_scale,
        down_scale,
        rows,
        routes,
        plan,
        local_expert_offset,
        _num_sms(x.device.index),
        norm_eps,
        apply_norm,
    )
    return rows[2], routes[2]
