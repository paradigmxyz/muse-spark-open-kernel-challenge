"""Large-batch NVFP4 MoE GEMM over Marlin-packed expert weights (Triton, tensor cores).

Marlin's MoE kernel issues mma.sync on routing blocks of at most 64 rows and
dequantizes every weight tile again per block; at prefill sizes on H200 it runs
both projections at about a third of the dense BF16 tensor-core rate. This
kernel reads the same packed tensors that ``prepare_moe_nvfp4_layer_for_marlin``
produces (no second copy of the experts), dequantizes each weight tile once per
256 routed rows and lets ``tl.dot`` issue asynchronous wgmma with the weights as
the register operand. It reproduces Marlin's arithmetic: the dequantized
weights are the bit patterns Marlin feeds its MMAs, accumulation is FP32, and
the epilogue rounds to BF16 before applying the per-expert global scale.
Only the FP32 summation order differs.

Packed layouts read here (per expert, from ``gptq_marlin_repack`` and
``marlin_permute_scales`` + ``nvfp4_marlin_process_scales``):

* weights ``int32 [K / 16, 2 * N]``: 16 x 64 (k x n) tiles, k-tile major, 128
  words per tile. Word ``4 * lane + w`` of a tile holds the MMA fragment of
  lane ``lane = 4 * g + t`` for the 16 columns ``16 * w + {g, g + 8}`` and the
  rows ``{2t, 2t + 1, 2t + 8, 2t + 9}``; FP4 code ``(hi, khi, kl)`` (column
  ``+8``, row ``+8``, row ``+1``) sits in nibble ``4 * kl + 2 * hi + khi``.
* scales ``uint8 [K / 16, N]``: the E4M3 block scale of column ``n`` sits at a
  permuted column of its 64-column chunk and is stored re-encoded as the FP16
  bits 7..14 of ``scale * 2^7`` (see ``_scale_byte``).
"""

from functools import lru_cache

import torch
import triton
import triton.language as tl

# The kernel's tile: 256 routed rows x 128 output columns x 64 reduction steps.
# Routing blocks must use the same row count, so callers align with it.
LARGE_M_BLOCK_M = 256
_BLOCK_N = 128
_BLOCK_K = 64
# Arbitrary; groups of routing blocks walked together for L2 reuse.
_GROUP_M = 8


@triton.jit
def _scale_byte(n):
    """Byte of the packed scale row that holds output column ``n``."""
    # marlin_permute_scales sends column 16w + 8hi + g of a 64-column chunk to
    # 8g + 2w + hi, then nvfp4_marlin_process_scales swaps the middle pair of every 4.
    chunk = n % 64
    w = chunk // 16
    hi = (chunk // 8) % 2
    g = chunk % 8
    return n - chunk + 8 * g + 4 * (w // 2) + 2 * hi + w % 2


@triton.jit
def _dequant_tile(
    words, scale_words, scale_shift, BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr
):
    """Packed words [BLOCK_K / 4, BLOCK_N / 2] and the scale words [BLOCK_K / 16, BLOCK_N]
    holding each column's scale byte at ``scale_shift`` -> BF16 weights
    [BLOCK_K, BLOCK_N] (k in order, columns in the kernel's logical order), valued
    as Marlin's dequantized MMA operand (FP4 value * block scale * 2^-119)."""
    # Word row 4 * k_tile + t covers k = 16 * k_tile + 8 * khi + 2 * t + kl;
    # logical column hi * BLOCK_N / 2 + c holds column c's g + 8 * hi.
    words = tl.reshape(
        tl.broadcast_to(
            tl.reshape(words, (BLOCK_K // 16, 1, 4, BLOCK_N // 2)),
            (BLOCK_K // 16, 2, 4, BLOCK_N // 2),
        ),
        (BLOCK_K // 2, BLOCK_N // 2),
    )
    khi = ((tl.arange(0, BLOCK_K // 2) // 4) % 2)[:, None, None]
    kl = tl.arange(0, 2)[None, :, None]
    hi = tl.arange(0, 2)[None, None, :]
    # Moves the element's nibble 4 * kl + 2 * hi + khi to bits 28..31. Shifts are
    # written as multiplies, which run off the integer ALU pipe.
    nibble_to_top = 1 << (28 - 4 * (4 * kl + 2 * hi + khi))
    top = words[:, None, None, :] * nibble_to_top[:, :, :, None]
    top = tl.reshape(top, (BLOCK_K, BLOCK_N))
    # Marlin's FP4 -> BF16 bit move (sign to bit 15, exponent and mantissa to bits
    # 6..8), here in FP32 bits: the FP4 value times 2^-126 (code 1 is subnormal).
    fp4_bits = (top & -0x80000000) | (tl.umulhi(top, 1 << 26) & 0x01C00000)
    fp4 = fp4_bits.to(tl.float32, bitcast=True)
    # Marlin's scale byte -> BF16 bit move (byte bit 7 to bit 14, bits 0..6 to
    # bits 4..10), in FP32 bits: scale * 2^7 for scales >= 2^-6. Subnormal E4M3
    # scales decode to ~2^-105 x and their products underflow to zero, as in Marlin.
    scale_byte = (scale_words >> scale_shift) & 0xFF
    scale_bits = (((scale_byte & 0x80) << 7) | ((scale_byte & 0x7F) << 4)) << 16
    scale = scale_bits.to(tl.float32, bitcast=True)
    scale = tl.reshape(
        tl.broadcast_to(scale[:, None, :], (BLOCK_K // 16, 16, BLOCK_N)),
        (BLOCK_K, BLOCK_N),
    )
    # Exact (at most 6 significant bits), so equal to Marlin's BF16 multiply.
    return (fp4 * scale).to(tl.bfloat16)


@triton.jit
def _marlin_nvfp4_moe_gemm_kernel(
    a_ptr,
    b_ptr,
    s_ptr,
    global_scale_ptr,
    c_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    num_inactive_routes_ptr,
    num_routes,
    stride_am,
    stride_cm,
    N: tl.constexpr,
    K: tl.constexpr,
    TOP_K: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    # Routing blocks are sorted by expert with the blocks of inactive routes
    # (expert id < 0) first, so the active ones are one contiguous range.
    num_padded = tl.load(num_tokens_post_padded_ptr)
    num_inactive_blocks = tl.cdiv(tl.load(num_inactive_routes_ptr), BLOCK_M)
    num_blocks_m = num_padded // BLOCK_M - num_inactive_blocks
    num_blocks_n: tl.constexpr = N // BLOCK_N
    num_tiles = num_blocks_m * num_blocks_n

    offs_m = tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    # Word (k-quad, column pair): k-quad 4 * k_tile + t, column pair
    # 32 * n_tile + 4 * g + w -> lane 4 * g + t, word w of the (k_tile, n_tile) tile.
    quad = tl.arange(0, BLOCK_K // 4)
    pair = tl.arange(0, BLOCK_N // 2)
    word_offs = (
        (quad // 4)[:, None] * (2 * N)
        + (pair // 32)[None, :] * 128
        + 16 * ((pair // 4) % 8)[None, :]
        + 4 * (quad % 4)[:, None]
        + (pair % 4)[None, :]
    )
    # Logical column hi * BLOCK_N / 2 + pair -> output column of the tile.
    offs_n = tl.arange(0, BLOCK_N)
    n_pair = offs_n % (BLOCK_N // 2)
    n_cols = (
        64 * (n_pair // 32)
        + 16 * (n_pair % 4)
        + 8 * (offs_n // (BLOCK_N // 2))
        + (n_pair // 4) % 8
    )
    group = tl.arange(0, BLOCK_K // 16)
    scale_byte_offs = _scale_byte(n_cols)

    for tile in tl.range(tl.program_id(0), num_tiles, NUM_PROGRAMS):
        tiles_per_group = GROUP_M * num_blocks_n
        first_m = (tile // tiles_per_group) * GROUP_M
        group_rows = min(num_blocks_m - first_m, GROUP_M)
        block_m = num_inactive_blocks + first_m + (tile % tiles_per_group) % group_rows
        n_start = ((tile % tiles_per_group) // group_rows) * BLOCK_N

        expert = tl.load(expert_ids_ptr + block_m).to(tl.int64)
        routes = tl.load(sorted_token_ids_ptr + block_m * BLOCK_M + offs_m)
        route_mask = routes < num_routes
        a_ptrs = (
            a_ptr
            + (routes // TOP_K).to(tl.int64)[:, None] * stride_am
            + offs_k[None, :]
        )
        b_ptrs = (
            b_ptr + expert * (K // 16) * (2 * N) + (n_start // 64) * 128 + word_offs
        )
        # Scales are read as the int32 words holding each column's byte; the
        # byte loads would not pipeline.
        s_ptrs = (
            s_ptr
            + expert * (K // 16) * (N // 4)
            + group[:, None] * (N // 4)
            + ((n_start + scale_byte_offs) // 4)[None, :]
        )
        scale_shift = (8 * (scale_byte_offs % 4))[None, :]

        acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
        for k_step in range(K // BLOCK_K):
            a = tl.load(a_ptrs, mask=route_mask[:, None], other=0.0)
            words = tl.load(b_ptrs)
            scale_words = tl.load(s_ptrs)
            b = _dequant_tile(words, scale_words, scale_shift, BLOCK_K, BLOCK_N)
            # Weights as the register operand of the MMA (output transposed): the
            # MMAs then run asynchronously under the next tile's dequantization.
            acc = tl.dot(tl.trans(b), tl.trans(a), acc)
            a_ptrs += BLOCK_K
            b_ptrs += (BLOCK_K // 16) * (2 * N)
            s_ptrs += (BLOCK_K // 16) * (N // 4)

        # Marlin's epilogue: round to BF16, then a BF16 multiply by the expert's
        # global scale (stored with 2^119 folded in, cancelling the operand's 2^-119).
        global_scale = tl.load(global_scale_ptr + expert).to(tl.float32)
        out = tl.trans(acc).to(tl.bfloat16).to(tl.float32)
        out = (out * global_scale).to(tl.bfloat16)
        # Logical column order (hi, n_tile, g, w) -> output order (n_tile, w, hi, g).
        out = tl.reshape(out, (BLOCK_M, 2, BLOCK_N // 64, 8, 4))
        out = tl.reshape(tl.permute(out, (0, 2, 4, 1, 3)), (BLOCK_M, BLOCK_N))
        c_ptrs = (
            c_ptr
            + routes.to(tl.int64)[:, None] * stride_cm
            + (n_start + offs_n)[None, :]
        )
        tl.store(c_ptrs, out, mask=route_mask[:, None])


@lru_cache(maxsize=8)
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def supports_marlin_nvfp4_moe_large_m(*, size_n: int, size_k: int) -> bool:
    """Whether the GEMM handles an [*, size_k] x [size_k, size_n] expert projection."""
    return size_n % _BLOCK_N == 0 and size_k % _BLOCK_K == 0


def marlin_nvfp4_moe_large_m_gemm(
    *,
    a: torch.Tensor,
    c: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    global_scale: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    num_inactive_routes: torch.Tensor,
    top_k: int,
    size_n: int,
    size_k: int,
) -> torch.Tensor:
    """Grouped NVFP4 GEMM ``c[r] = a[r // top_k] @ W[expert(r)]^T`` over routed rows.

    Takes the arguments of ``moe_wna16_marlin_gemm`` for NVFP4 weights with
    ``mul_topk_weights=False``. The routing must come from
    ``moe_align_block_size`` with block size ``LARGE_M_BLOCK_M``;
    ``num_inactive_routes`` is the device count of routes with expert id < 0.
    Rows of inactive or padded routes are left unwritten.
    """
    assert supports_marlin_nvfp4_moe_large_m(size_n=size_n, size_k=size_k)
    assert a.dtype == torch.bfloat16 and c.dtype == torch.bfloat16
    assert a.stride(1) == 1 and c.stride(1) == 1
    assert b_q_weight.dtype == torch.int32 and b_q_weight.is_contiguous()
    assert b_q_weight.shape[1:] == (size_k // 16, 2 * size_n)
    assert b_scales.is_contiguous() and b_scales.shape[1:] == (size_k // 16, size_n)
    assert global_scale.dtype == torch.bfloat16

    num_programs = _num_sms(a.device.index)
    _marlin_nvfp4_moe_gemm_kernel[(num_programs,)](
        a,
        b_q_weight,
        b_scales.view(torch.int32),
        global_scale,
        c,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        num_inactive_routes,
        c.shape[0],
        a.stride(0),
        c.stride(0),
        N=size_n,
        K=size_k,
        TOP_K=top_k,
        NUM_PROGRAMS=num_programs,
        BLOCK_M=LARGE_M_BLOCK_M,
        BLOCK_N=_BLOCK_N,
        BLOCK_K=_BLOCK_K,
        GROUP_M=_GROUP_M,
        num_warps=8,
        num_stages=3,
    )
    return c
