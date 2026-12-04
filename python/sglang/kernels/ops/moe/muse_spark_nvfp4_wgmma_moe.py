"""Muse Spark routed NVFP4 experts on Hopper as one WGMMA op (CUDA JIT).

Replaces the Marlin W4A16 sequence behind ``MuseSpark1xFp4Experts`` on SM90:
expert-local route selection, both expert GEMMs, SwiGLU and the post-expert
RMSNorm weighted sum; see ``muse_spark/nvfp4_wgmma_moe.cuh``. The weights stay
NVFP4 (4-bit codes, one scale byte per 16 weights, one global scale per
expert); ``pack_nvfp4_for_wgmma`` only reorders them into the layout the
kernel streams, at the same size as the checkpoint tensors.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# ---- layout constants shared with muse_spark/nvfp4_wgmma_{moe,ptx}.cuh ----------

_BLOCK_ROWS = 128  # kBlockRows: weight rows per GEMM item
_GROUP_K = 64  # kGroupK: reduction columns per ring stage
_MAX_LOCAL_EXPERTS = 32  # kMaxLocalExperts
_SORT_BLOCK_PAIRS = 2048  # kSortBlockPairs
_SORT_STATE_HEADER = 64  # kSortStateHeader
_META_INTS = 65  # kMetaInts
_TMA_BOX_ROWS = 32  # kTmaBoxRows: padding rows the GEMMs may read past the pairs
_COMBINE_ROW_UNIT = 2048  # combine_kernel: 256 threads x whole 16-byte units
# Bit positions (mantissa, exponent bit 0, exponent bit 1, sign) of the low
# value of each wgmma A register, indexed [row half][k half]; the high value
# sits 16 bits up. Mirrors the shifts in `decode_fragment`.
_CODE_BIT_POSITIONS = (
    ((6, 7, 8, 15), (0, 1, 2, 9)),
    ((3, 4, 5, 12), (10, 11, 13, 14)),
)
_SCALE_EXP_BIAS = 100  # kScaleExpBias
# E2M1 codes decode as value * 2^-126 and scales as scale * 2^100; the global
# scale carries the remaining 2^26.
_GLOBAL_SCALE_CORRECTION = 2.0 ** (126 - _SCALE_EXP_BIAS)

# Tokens per kernel call. Bounds the pair scratch (2 x tokens x top_k rows of
# bf16) and sizes `sort_state`; 16384 is the eager prefill chunk.
MAX_TOKENS_PER_CALL = 16384
# Weight rows repacked at a time, to bound the repack's temporaries.
_PACK_CHUNK_BLOCKS = 8


def nvfp4_wgmma_moe_supports(
    *, hidden_size: int, intermediate_size: int, num_local_experts: int
) -> bool:
    """Whether the kernel's static shape requirements hold."""
    return (
        hidden_size % _COMBINE_ROW_UNIT == 0
        and intermediate_size % _GROUP_K == 0
        and 1 <= num_local_experts <= _MAX_LOCAL_EXPERTS
    )


def nvfp4_wgmma_sort_state_size(*, top_k: int) -> int:
    """Entries of the persistent int32 ``sort_state`` buffer (zero-initialized)."""
    sort_blocks = -(-MAX_TOKENS_PER_CALL * top_k // _SORT_BLOCK_PAIRS)
    return _SORT_STATE_HEADER + _MAX_LOCAL_EXPERTS * sort_blocks


def nvfp4_scales_are_packable(scales: torch.Tensor) -> bool:
    """Whether every E4M3 block scale is finite and non-negative.

    The one-byte scale code has no sign, and NaN has no code.
    """
    assert scales.dtype == torch.float8_e4m3fn
    # Sign-magnitude bytes: 0x00..0x7E are the non-negative finite values.
    return bool((scales.view(torch.uint8) <= 0x7E).all())


def nvfp4_wgmma_global_scale(scale_2: torch.Tensor) -> torch.Tensor:
    """Per-expert global scale as the kernel applies it: fp32 [experts].

    Rounded to BF16 first because the Marlin path multiplies in BF16; the
    power-of-two correction is exact.
    """
    assert scale_2.dim() == 1
    rounded = scale_2.to(torch.bfloat16).to(torch.float32)
    return (rounded * _GLOBAL_SCALE_CORRECTION).contiguous()


def _scale_code(byte: int) -> int:
    """One-byte code of a non-negative E4M3 scale byte.

    bf16(scale * 2^100)'s exponent field minus 218, then its top 3 mantissa bits.
    """
    exponent, mantissa = byte >> 3, byte & 7
    if exponent == 0:
        if mantissa == 0:
            return 0
        value = mantissa * 2.0**-9
    else:
        value = (8 + mantissa) * 2.0 ** (exponent - 10)
    # value = fraction * 2^exp2 with fraction in [0.5, 1)
    fraction, exp2 = math.frexp(value)
    return ((exp2 - 1 + 9) << 3) | int((fraction * 2 - 1) * 8)


def _scale_code_table(device: torch.device) -> torch.Tensor:
    codes = [_scale_code(byte) for byte in range(0x7F)]
    return torch.tensor(codes + [0] * (256 - len(codes)), dtype=torch.uint8).to(device)


def _code_placement_table(device: torch.device) -> torch.Tensor:
    """An E2M1 code's bits at its place in the packed word.

    int32 [row half, k half, value, 16 codes].
    """
    table = torch.zeros((2, 2, 2, 16), dtype=torch.int64)
    for row_half in range(2):
        for k_half in range(2):
            mant, exp0, exp1, sign = _CODE_BIT_POSITIONS[row_half][k_half]
            for value in range(2):
                for code in range(16):
                    bits = (
                        ((code & 1) << mant)
                        | (((code >> 1) & 1) << exp0)
                        | (((code >> 2) & 1) << exp1)
                        | (((code >> 3) & 1) << sign)
                    ) << (16 * value)
                    table[row_half, k_half, value, code] = (
                        bits - (1 << 32) if bits >= (1 << 31) else bits
                    )
    return table.to(torch.int32).to(device)


def _take_rows(
    matrix: torch.Tensor, *, first_block: int, last_block: int, gate_up: bool
) -> torch.Tensor:
    """Rows of blocks [first_block, last_block) in kernel order.

    ``gate_up`` matrices hold gate rows then up rows; the kernel wants each
    16-row tile as 8 gate rows followed by their 8 up rows, so one wgmma
    accumulator fragment carries the gate and up value of the same column.
    """
    if not gate_up:
        return matrix[first_block * _BLOCK_ROWS : last_block * _BLOCK_ROWS]
    half = matrix.shape[0] // 2
    lo, hi = first_block * _BLOCK_ROWS // 2, last_block * _BLOCK_ROWS // 2
    gate = matrix[lo:hi].reshape(-1, 8, matrix.shape[1])
    up = matrix[half + lo : half + hi].reshape(-1, 8, matrix.shape[1])
    return torch.stack((gate, up), dim=1).reshape(-1, matrix.shape[1])


def _pack_rows(
    codes: torch.Tensor,  # uint8 [rows, K / 2], two E2M1 codes per byte, low first
    scale_bytes: torch.Tensor,  # uint8 view of E4M3 [rows, K / 16]
    *,
    placement: torch.Tensor,
    scale_codes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack whole 128-row blocks.

    Returns int32 [blocks, K/64, 8, 32, 4] and int16 [blocks, K/64, 8, 32].
    """
    rows, k = codes.shape[0], codes.shape[1] * 2
    tiles, groups, warps = rows // 16, k // _GROUP_K, _BLOCK_ROWS // 16

    nibbles = torch.stack((codes & 0xF, codes >> 4), dim=-1).view(rows, k // 16, 16)
    # A zero scale zeroes its block; its byte code is not zero, so clear the codes.
    nibbles = nibbles.masked_fill((scale_bytes == 0).unsqueeze(-1), 0)
    # row = tile * 16 + row_half * 8 + g
    # k = group * 64 + i * 16 + k_half * 8 + t * 2 + value
    nibbles = nibbles.view(tiles, 2, 8, groups, 4, 2, 4, 2).permute(
        0, 3, 2, 6, 4, 1, 5, 7
    )  # (tile, group, g, t, i, row_half, k_half, value)
    words = torch.zeros(tiles * groups * 32 * 4, dtype=torch.int32, device=codes.device)
    for row_half in range(2):
        for k_half in range(2):
            for value in range(2):
                index = nibbles[..., row_half, k_half, value].reshape(-1).int()
                words |= placement[row_half, k_half, value].index_select(0, index)
    # Lane = g * 4 + t holds word i for K columns group * 64 + i * 16 .. + 15.
    words = words.view(tiles // warps, warps, groups, 32, 4).transpose(1, 2)

    pairs = scale_codes.index_select(0, scale_bytes.reshape(-1).int())
    # Lane (g, t) holds the scales of rows g (low byte) and g + 8 of 16-column block t.
    pairs = pairs.view(tiles, 2, 8, groups, 4).permute(0, 3, 2, 4, 1).contiguous()
    pairs = pairs.view(torch.int16).view(tiles // warps, warps, groups, 32)
    return words.contiguous(), pairs.transpose(1, 2).contiguous()


@torch.no_grad()
def pack_nvfp4_for_wgmma(
    codes: torch.Tensor,  # uint8 [experts, N, K / 2]
    scales: torch.Tensor,  # float8_e4m3fn [experts, N, K / 16]
    *,
    gate_up: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reorder NVFP4 expert weights into the kernel's streaming layout.

    Returns ``(words, scale_pairs)``: int32 [experts, N/128, K/64, 8, 32, 4] and
    int16 [experts, N/128, K/64, 8, 32], block-major so one (block, K group) is
    one contiguous bulk copy. Lossless and the same size as the inputs. Works
    in chunks of ``_PACK_CHUNK_BLOCKS`` blocks, so temporaries stay a small
    fraction of one expert. Requires ``nvfp4_scales_are_packable(scales)``.
    """
    experts, n, half_k = codes.shape
    k = half_k * 2
    assert codes.dtype == torch.uint8 and scales.dtype == torch.float8_e4m3fn
    assert scales.shape == (experts, n, k // 16)
    assert n % _BLOCK_ROWS == 0 and k % _GROUP_K == 0
    blocks, groups, warps = n // _BLOCK_ROWS, k // _GROUP_K, _BLOCK_ROWS // 16
    device = codes.device
    # Byte views keep the row shuffles below on a dtype every torch op supports.
    scale_bytes = scales.view(torch.uint8)
    placement = _code_placement_table(device)
    scale_codes = _scale_code_table(device)

    words = torch.empty(
        (experts, blocks, groups, warps, 32, 4), dtype=torch.int32, device=device
    )
    pairs = torch.empty(
        (experts, blocks, groups, warps, 32), dtype=torch.int16, device=device
    )
    for expert in range(experts):
        for first in range(0, blocks, _PACK_CHUNK_BLOCKS):
            last = min(first + _PACK_CHUNK_BLOCKS, blocks)
            words[expert, first:last], pairs[expert, first:last] = _pack_rows(
                _take_rows(
                    codes[expert], first_block=first, last_block=last, gate_up=gate_up
                ),
                _take_rows(
                    scale_bytes[expert],
                    first_block=first,
                    last_block=last,
                    gate_up=gate_up,
                ),
                placement=placement,
                scale_codes=scale_codes,
            )
    return words, pairs


@cache_once
def _jit_module(
    hidden_size: int,
    intermediate_size: int,
    num_local_experts: int,
    top_k: int,
    weight_first: bool,
) -> Module:
    args = make_cpp_args(
        hidden_size, intermediate_size, num_local_experts, top_k, weight_first
    )
    return load_jit(
        "muse_spark_nvfp4_wgmma_moe",
        *args,
        cuda_files=["muse_spark/nvfp4_wgmma_moe.cuh"],
        cuda_wrappers=[
            ("muse_spark_nvfp4_wgmma_moe", f"muse_spark_nvfp4_wgmma_moe<{args}>")
        ],
    )


def muse_spark_nvfp4_wgmma_moe(
    *,
    hidden_states: torch.Tensor,  # bf16 [M, H], after the pre-expert norm
    topk_ids: torch.Tensor,  # [M, top_k] global ids; non-local and negative are skipped
    topk_weights: torch.Tensor,  # [M, top_k]
    w13_words: torch.Tensor,  # int32 [E, I/64, H/64, 8, 32, 4], packed with gate_up=True
    w13_scale_pairs: torch.Tensor,  # int16 [E, I/64, H/64, 8, 32]
    w13_global_scale: torch.Tensor,  # fp32 [E], nvfp4_wgmma_global_scale
    w2_words: torch.Tensor,  # int32 [E, H/128, I/64, 8, 32, 4]
    w2_scale_pairs: torch.Tensor,  # int16 [E, H/128, I/64, 8, 32]
    w2_global_scale: torch.Tensor,  # fp32 [E]
    norm_weight: torch.Tensor,  # bf16 [H], effective post-expert norm weight
    sort_state: torch.Tensor,  # int32 [nvfp4_wgmma_sort_state_size], owned by the layer
    local_expert_offset: int,
    eps: float,
    weight_first: bool,
) -> torch.Tensor:
    """Routed NVFP4 experts for this rank's local experts: bf16 [M, H].

    ``out[m] = sum_k topk_weights[m, k] * post_norm(down_e(silu(gate_e(x)) * up_e(x)))``
    over the slots whose expert ``e`` is local; tokens with none get zeros. The
    caller applies the cross-rank all-reduce.

    CUDA-graph capturable: scratch sizes depend only on M, and nothing is read
    back on the host. ``sort_state`` is reset by each call, so calls sharing it
    (captured graphs and eager prefill of one layer) must run one after another.
    """
    num_tokens, hidden_size = hidden_states.shape
    top_k = topk_ids.shape[1]
    assert hidden_states.dtype == torch.bfloat16
    assert norm_weight.dtype == torch.bfloat16
    module = _jit_module(
        hidden_size,
        w13_words.shape[1] * _GROUP_K,
        w13_words.shape[0],
        top_k,
        weight_first,
    )
    hidden_states = hidden_states.contiguous()
    topk_ids = topk_ids.to(torch.int32).contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()
    out = torch.empty_like(hidden_states)
    for start in range(0, num_tokens, MAX_TOKENS_PER_CALL):
        end = min(start + MAX_TOKENS_PER_CALL, num_tokens)
        # GEMM1 reads `gathered` and writes `inter`; GEMM2 writes back into `gathered`.
        pair_rows = (end - start) * top_k + _TMA_BOX_ROWS
        device = hidden_states.device
        module.muse_spark_nvfp4_wgmma_moe(
            hidden_states[start:end],
            topk_ids[start:end],
            topk_weights[start:end],
            w13_words,
            w13_scale_pairs,
            w13_global_scale,
            w2_words,
            w2_scale_pairs,
            w2_global_scale,
            norm_weight,
            sort_state,
            torch.empty(_META_INTS, dtype=torch.int32, device=device),
            torch.empty((end - start) * top_k, dtype=torch.int32, device=device),
            torch.empty(
                (pair_rows, hidden_size), dtype=torch.bfloat16, device=device
            ),
            torch.empty(
                (pair_rows, w2_words.shape[2] * _GROUP_K),
                dtype=torch.bfloat16,
                device=device,
            ),
            out[start:end],
            local_expert_offset,
            eps,
        )
    return out


__all__ = [
    "MAX_TOKENS_PER_CALL",
    "muse_spark_nvfp4_wgmma_moe",
    "nvfp4_scales_are_packable",
    "nvfp4_wgmma_global_scale",
    "nvfp4_wgmma_moe_supports",
    "nvfp4_wgmma_sort_state_size",
    "pack_nvfp4_for_wgmma",
]
