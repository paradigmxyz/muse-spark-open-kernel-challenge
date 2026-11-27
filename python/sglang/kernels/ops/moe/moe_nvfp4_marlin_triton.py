"""Grouped BF16 x NVFP4 expert GEMM for large batches of Marlin-packed weights.

Marlin's mma.sync kernel is the right choice for small batches, but it leaves
most of a Hopper GPU's tensor-core throughput unused once each expert sees
hundreds of tokens. Dequantizing inside such a GEMM costs more than the MMA
it feeds, so this path expands a few experts at a time into a bounded BF16
scratch buffer and runs a plain BF16 grouped GEMM (wgmma) over it. The
arithmetic matches Marlin's: exact BF16 dequantized weights, FP32
accumulation, a BF16 round, then the BF16 global scale.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

BLOCK_SIZE_M = 128
_BLOCK_SIZE_N = 256
_BLOCK_SIZE_K = 64
_GROUP_SIZE_M = 8
_NUM_STAGES = 3
_DEQUANT_BLOCK_SIZE_N = 128
_DEQUANT_BLOCK_SIZE_K = 64
_EXPERT_SCAN_SIZE = 1024
# Bounds the extra memory; eight 4096x8192 gate/up experts per group.
_DEQUANT_SCRATCH_BYTES = 512 * 1024 * 1024

# nvfp4_marlin_process_global_scale stores bf16(scale_2) * 2^119.
_GLOBAL_SCALE_UNBIAS = tl.constexpr(2.0**-119)
# _scale_values decodes Marlin's scale bytes to s * 2^7; _weight_values yields w * 2^-14.
_SCALE_REBIAS = tl.constexpr(128.0)


@triton.jit
def _weight_values(words, BLOCK_SIZE_K: tl.constexpr, BLOCK_SIZE_N: tl.constexpr):
    """[BK/4, BN/2] Marlin words -> [BK, BN] e2m1 values * 2^-14 in FP32.

    gptq_marlin_repack stores the 16x64 tile at (k-tile kt, n-tile nt) as words
    [c:8][l:4][j:4]; nibble 4b + 2h + a of a word holds W[n, k] with
    k = 16kt + 8a + 2l + b and n = 64nt + 16j + 8h + c. Word rows are (kt, l)
    and word columns (nt, c, j); output rows are natural k and output columns
    are n' = (nt, c, j, h), which _output_columns maps back to n.
    """
    words = tl.reshape(words, (BLOCK_SIZE_K // 16, 1, 4, 1, BLOCK_SIZE_N // 2, 1))
    i = tl.arange(0, 8)
    shifts = tl.reshape(
        4 * (i // 4) + 16 * ((i // 2) % 2) + 8 * (i % 2), (1, 2, 1, 2, 1, 2)
    )
    codes = tl.reshape((words >> shifts) & 0xF, (BLOCK_SIZE_K, BLOCK_SIZE_N))
    # e2m1 bits placed in an FP16 exponent/mantissa give w * 2^-14 exactly.
    fp16_bits = ((codes & 0x8) << 12) | ((codes & 0x7) << 9)
    return fp16_bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _scale_values(words, BLOCK_SIZE_K: tl.constexpr, BLOCK_SIZE_N: tl.constexpr):
    """[BK/16, BN/4] Marlin scale words -> [BK, BN] block scales * 2^14 in FP32.

    Within a 64-column tile, nvfp4_marlin_process_scales puts the scale of
    n = 64nt + 16j + 8h + c at byte 8c + 4(j // 2) + 2h + j % 2, so word
    column (nt, c, j // 2) expands to columns n' = (nt, c, j, h) in the order
    _weight_values uses.
    """
    words = tl.reshape(words, (BLOCK_SIZE_K // 16, BLOCK_SIZE_N // 4, 1, 1))
    i = tl.arange(0, 4)
    shifts = tl.reshape(8 * (2 * (i % 2) + i // 2), (1, 1, 2, 2))
    marlin_bytes = tl.reshape(
        (words >> shifts) & 0xFF, (BLOCK_SIZE_K // 16, BLOCK_SIZE_N)
    )
    # Marlin keeps a BF16 exponent/mantissa in each byte (dequant_fp8_scales).
    bits = ((marlin_bytes & 0x80) << 23) | ((marlin_bytes & 0x7F) << 20)
    scales = bits.to(tl.float32, bitcast=True) * _SCALE_REBIAS
    scales = tl.broadcast_to(scales[:, None, :], (BLOCK_SIZE_K // 16, 16, BLOCK_SIZE_N))
    return tl.reshape(scales, (BLOCK_SIZE_K, BLOCK_SIZE_N))


@triton.jit
def _output_columns(BLOCK_SIZE_N: tl.constexpr):
    """Column n of each n' = (nt, c, j, h) produced by _weight_values."""
    i = tl.arange(0, BLOCK_SIZE_N)
    return 64 * (i // 64) + 16 * ((i % 8) // 2) + 8 * (i % 2) + (i % 64) // 8


@triton.jit
def _dequantize_kernel(
    b_ptr,
    b_scale_ptr,
    out_ptr,
    first_expert,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """out[e - first_expert, k, n'] = W[e, n, k] in BF16, columns in n' order."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    group_expert = tl.program_id(2)
    expert = (first_expert + group_expert).to(tl.int64)

    word_rows = tl.arange(0, BLOCK_SIZE_K // 4)
    word_cols = tl.arange(0, BLOCK_SIZE_N // 2)
    word_offs = ((word_rows // 4) * (2 * N) + (word_rows % 4) * 4)[:, None] + (
        (word_cols // 32) * 128 + ((word_cols % 32) // 4) * 16 + word_cols % 4
    )[None, :]
    scale_offs = (tl.arange(0, BLOCK_SIZE_K // 16) * (N // 4))[:, None] + tl.arange(
        0, BLOCK_SIZE_N // 4
    )[None, :]
    b_ptrs = (
        b_ptr
        + expert * (N * K // 8)
        + pid_k * ((BLOCK_SIZE_K // 16) * (2 * N))
        + pid_n * (BLOCK_SIZE_N * 2)
        + word_offs
    )
    s_ptrs = (
        b_scale_ptr
        + expert * (N * K // 64)
        + pid_k * ((BLOCK_SIZE_K // 16) * (N // 4))
        + pid_n * (BLOCK_SIZE_N // 4)
        + scale_offs
    )
    w = _weight_values(tl.load(b_ptrs), BLOCK_SIZE_K, BLOCK_SIZE_N)
    s = _scale_values(tl.load(s_ptrs), BLOCK_SIZE_K, BLOCK_SIZE_N)

    offs_k = pid_k * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    out_ptrs = (
        out_ptr
        + group_expert.to(tl.int64) * (K * N)
        + offs_k[:, None] * N
        + offs_n[None, :]
    )
    # w * s is an exact e2m1 x e4m3 product, so the BF16 cast is lossless.
    tl.store(out_ptrs, (w * s).to(tl.bfloat16))


@triton.jit
def _grouped_gemm_kernel(
    a_ptr,
    b_ptr,
    b_global_scale_ptr,
    c_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    first_expert,
    end_expert,
    num_valid_tokens,
    stride_am,
    stride_cm,
    N: tl.constexpr,
    K: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    EXPERT_SCAN_SIZE: tl.constexpr,
):
    """c[route] = a[route // TOP_K] @ b[expert - first_expert] for this expert group."""
    # Block expert IDs ascend after the inactive prefix of -1 blocks, so the
    # group's blocks are those with an ID in [first_expert, end_expert).
    num_blocks = tl.load(num_tokens_post_padded_ptr) // BLOCK_SIZE_M
    blocks_before = tl.zeros((EXPERT_SCAN_SIZE,), dtype=tl.int32)
    blocks_through = tl.zeros((EXPERT_SCAN_SIZE,), dtype=tl.int32)
    for scan_start in range(0, num_blocks, EXPERT_SCAN_SIZE):
        offs_block = scan_start + tl.arange(0, EXPERT_SCAN_SIZE)
        ids = tl.load(
            expert_ids_ptr + offs_block, mask=offs_block < num_blocks, other=1 << 30
        )
        blocks_before += (ids < first_expert).to(tl.int32)
        blocks_through += (ids < end_expert).to(tl.int32)
    first_block = tl.sum(blocks_before)
    num_pid_m = tl.sum(blocks_through) - first_block

    num_pid_n: tl.constexpr = N // BLOCK_SIZE_N
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    num_tiles = num_pid_m * num_pid_n

    offs_m = tl.arange(0, BLOCK_SIZE_M)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    offs_n = tl.arange(0, BLOCK_SIZE_N)
    offs_cn = _output_columns(BLOCK_SIZE_N)

    for tile in range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        group_id = tile // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_block + first_pid_m + (tile % num_pid_in_group) % group_size_m
        pid_n = (tile % num_pid_in_group) // group_size_m

        offs_token = tl.load(sorted_token_ids_ptr + pid_m * BLOCK_SIZE_M + offs_m)
        token_mask = offs_token < num_valid_tokens
        expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)

        a_ptrs = (
            a_ptr
            + (offs_token // TOP_K).to(tl.int64)[:, None] * stride_am
            + offs_k[None, :]
        )
        b_ptrs = (
            b_ptr
            + (expert - first_expert) * (K * N)
            + offs_k[:, None] * N
            + (pid_n * BLOCK_SIZE_N + offs_n)[None, :]
        )

        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for _ in range(0, K // BLOCK_SIZE_K):
            a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
            b = tl.load(b_ptrs)
            acc = tl.dot(a, b, acc=acc)
            a_ptrs += BLOCK_SIZE_K
            b_ptrs += BLOCK_SIZE_K * N

        global_scale = (
            tl.load(b_global_scale_ptr + expert).to(tl.float32) * _GLOBAL_SCALE_UNBIAS
        )
        out = (acc.to(tl.bfloat16).to(tl.float32) * global_scale).to(tl.bfloat16)
        c_ptrs = (
            c_ptr
            + offs_token.to(tl.int64)[:, None] * stride_cm
            + (pid_n * BLOCK_SIZE_N + offs_cn)[None, :]
        )
        tl.store(c_ptrs, out, mask=token_mask[:, None])


@functools.lru_cache(maxsize=None)
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def moe_nvfp4_marlin_gemm(
    a: torch.Tensor,
    c: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    global_scale: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    *,
    top_k: int,
) -> torch.Tensor:
    """c[route] = (a[route // top_k] @ W[expert].T) for Marlin-packed NVFP4 weights.

    `weight`, `weight_scale` and `global_scale` are the tensors produced by
    prepare_moe_nvfp4_layer_for_marlin. The routing tensors come from
    moe_align_block_size(..., BLOCK_SIZE_M, return_inactive_prefix_count=True)
    with local expert ids; rows of non-local routes are left unwritten.
    """
    num_experts, k_tiles, n_words = weight.shape
    size_k, size_n = k_tiles * 16, n_words // 2
    assert weight.dtype == torch.int32 and weight.is_contiguous()
    assert weight_scale.shape == (num_experts, k_tiles, size_n)
    assert weight_scale.is_contiguous() and global_scale.dtype == torch.bfloat16
    assert size_k % _BLOCK_SIZE_K == 0 and size_k % _DEQUANT_BLOCK_SIZE_K == 0
    assert size_n % _BLOCK_SIZE_N == 0 and size_n % _DEQUANT_BLOCK_SIZE_N == 0
    assert a.shape[1] == size_k and a.stride(1) == 1
    assert c.shape[1] == size_n and c.stride(1) == 1

    expert_bytes = size_k * size_n * torch.bfloat16.itemsize
    group_size = max(1, min(num_experts, _DEQUANT_SCRATCH_BYTES // expert_bytes))
    scratch = torch.empty(
        (group_size, size_k, size_n), dtype=torch.bfloat16, device=a.device
    )
    max_tiles = (sorted_token_ids.numel() // BLOCK_SIZE_M) * (size_n // _BLOCK_SIZE_N)
    num_programs = min(_num_sms(a.device.index), max_tiles)
    weight_scale_words = weight_scale.view(torch.int32)

    for first_expert in range(0, num_experts, group_size):
        end_expert = min(first_expert + group_size, num_experts)
        _dequantize_kernel[
            (
                size_n // _DEQUANT_BLOCK_SIZE_N,
                size_k // _DEQUANT_BLOCK_SIZE_K,
                end_expert - first_expert,
            )
        ](
            weight,
            weight_scale_words,
            scratch,
            first_expert,
            N=size_n,
            K=size_k,
            BLOCK_SIZE_N=_DEQUANT_BLOCK_SIZE_N,
            BLOCK_SIZE_K=_DEQUANT_BLOCK_SIZE_K,
            num_warps=4,
            num_stages=1,
        )
        _grouped_gemm_kernel[(num_programs,)](
            a,
            scratch,
            global_scale,
            c,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            first_expert,
            end_expert,
            a.shape[0] * top_k,
            a.stride(0),
            c.stride(0),
            N=size_n,
            K=size_k,
            TOP_K=top_k,
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=_BLOCK_SIZE_N,
            BLOCK_SIZE_K=_BLOCK_SIZE_K,
            GROUP_SIZE_M=_GROUP_SIZE_M,
            EXPERT_SCAN_SIZE=_EXPERT_SCAN_SIZE,
            num_warps=8,
            num_stages=_NUM_STAGES,
        )
    return c
