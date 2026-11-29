"""Dense BF16 route GEMM over Marlin-packed NVFP4 MoE weights, for large M.

1. ``_marlin_nvfp4_dequant_kernel`` expands a group of experts' E2M1 codes and
   E4M3 group scales into a BF16 scratch (``[experts, N, K]``) with the bit
   operations of Marlin's ``dequant`` / ``dequant_fp8_scales`` and ``__hmul2``,
   so every value is Marlin's BF16 operand, bit for bit.
2. ``_dense_grouped_gemm_kernel`` multiplies the routed rows by the scratch with
   FP32 accumulation over the ``moe_align_block_size`` blocks and applies the
   global scale after rounding to BF16, as Marlin's epilogue does.

Only the FP32 summation order differs from Marlin. The scratch holds a bounded
group of experts, unless the caller passes all experts already expanded by
``nvfp4_marlin_dense_dequant``.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.kernel_api_logging import debug_kernel_api

logger = logging.getLogger(__name__)

# Scratch for one group of dequantized experts, 512 MiB / (N * K * 2 B) of them per
# launch; under CUDA graphs it is allocated once, from the shared graph pool.
DENSE_SCRATCH_BYTES = 512 * 1024 * 1024

# Route block size the caller aligns with for this path, and its GEMM tile:
# 128 x 256 x 64 with two consumer warpgroups and a 4-stage ring (routed rows
# by cp.async, weights by TMA; 192 KiB of shared memory, one persistent
# program per SM). The fastest of the tile and stage variants tried on Hopper;
# re-tune for other GPUs or Triton versions.
DENSE_BLOCK_SIZE_M = 128
DENSE_GEMM_CONFIGS = {
    128: dict(BLOCK_N=256, BLOCK_K=64, GROUP_M=8, num_warps=8, num_stages=4),
}
DENSE_PROGRAMS_PER_SM = 1
# k tiles (of 16) per dequant program: one program writes 64 rows x 128 k
# (faster on Hopper than 4 or 16 tiles).
DEQUANT_K_TILES = 8


@triton.jit
def _marlin_fp4_scale_index(k, n, size_n):
    # Inverse of marlin_permute_scales (64-wide scale_perm) followed by the
    # [0, 2, 1, 3] reorder in nvfp4_marlin_process_scales, for the scale of
    # group k // 16 and column n of one expert ([K / 16, N] bytes).
    flat = (k // 16) * size_n + n
    c = flat % 64
    d = flat - c + (c % 8) * 8 + c // 8
    u = d % 4
    return d - u + (u % 2) * 2 + u // 2


@triton.jit
def _bf16x2_mul(x, y):
    # __hmul2 on packed BF16 pairs: one round-to-nearest product per half.
    return tl.inline_asm_elementwise(
        "mul.rn.bf16x2 $0, $1, $2;",
        "=r,r,r",
        [x, y],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _marlin_fp4_pair(q, nibble: tl.constexpr, scale2):
    # Marlin's E2M1 decode of the codes in nibbles ``nibble`` and
    # ``nibble + 4`` (bits 12..15 and 28..31 after the shift) into the BF16
    # pair (s << 15) | (e1e0m << 6), times the scale pair.
    t = q << (4 * (3 - nibble))
    return _bf16x2_mul((t & 0x80008000) | ((t & 0x70007000) >> 6), scale2)


@triton.jit
def _marlin_fp4_row_pairs(q, s_base, kt, n, size_n, a: tl.constexpr):
    # Pairs for row n + 8a of every word: nibbles 2a (k offset 0) and 2a + 1
    # (k offset 8), stacked on a new last axis. The E4M3 group scale is
    # decoded as dequant_fp8_scales does: ((b & 0x80) << 7) | ((b & 0x7F) << 4).
    byte = tl.load(s_base + _marlin_fp4_scale_index(kt * 16, n + 8 * a, size_n))
    byte = byte.to(tl.uint32) & 0xFF
    scale = ((byte & 0x80) << 7) | ((byte & 0x7F) << 4)
    scale2 = scale | (scale << 16)
    return tl.join(
        _marlin_fp4_pair(q, 2 * a, scale2), _marlin_fp4_pair(q, 2 * a + 1, scale2)
    )


@triton.jit
def _marlin_nvfp4_dequant_kernel(
    q_ptr,
    s_ptr,
    out_ptr,
    expert_bounds_ptr,
    expert_start,
    size_n,
    size_k,
    K_TILES: tl.constexpr,
):
    # One program: a 64-column strip times K_TILES 16-deep k tiles of one
    # expert. gptq_marlin_repack stores each 16 x 64 tile as 128 contiguous
    # words; word th * 4 + j (th = 4 * nh + t) holds rows n0 = 16 j + nh and
    # n0 + 8 at k = 2 t + {0, 1, 8, 9}, and its nibbles p and p + 4 are the
    # adjacent pair (k, k + 1) of row n0 + 8 (p // 2) at k offset 8 (p % 2).
    # The decoded pairs are transposed in registers to [n, k] so that each
    # program stores contiguous rows.
    group_idx = tl.program_id(2)
    expert = expert_start + group_idx
    # Experts without a routed block are never read by the GEMM (it uses the
    # routing-derived bounds, also when the prefetch expands with static 0..E).
    if tl.load(expert_bounds_ptr + expert + 1) == tl.load(expert_bounds_ptr + expert):
        return
    n_tile = tl.program_id(0)
    kt = tl.program_id(1) * K_TILES + tl.arange(0, K_TILES)[:, None, None, None]
    nh = tl.arange(0, 8)[None, :, None, None]
    t = tl.arange(0, 4)[None, None, :, None]
    j = tl.arange(0, 4)[None, None, None, :]
    q_base = q_ptr + expert.to(tl.int64) * (size_k // 16) * (size_n * 2)
    word = (kt * (size_n // 64) + n_tile) * 128 + nh * 16 + t * 4 + j
    q = tl.load(q_base + word).to(tl.uint32, bitcast=True)
    s_base = s_ptr + expert.to(tl.int64) * (size_k // 16) * size_n
    n0 = n_tile * 64 + j * 16 + nh
    # [kt, nh, t, j, b, a] -> rows (j, a, nh), pair columns (kt, b, t).
    pairs = tl.join(
        _marlin_fp4_row_pairs(q, s_base, kt, n0, size_n, 0),
        _marlin_fp4_row_pairs(q, s_base, kt, n0, size_n, 1),
    )
    pairs = tl.reshape(tl.permute(pairs, (3, 5, 1, 0, 4, 2)), (64, K_TILES * 8))
    rows = n_tile * 64 + tl.arange(0, 64)[:, None]
    cols = tl.program_id(1) * (K_TILES * 8) + tl.arange(0, K_TILES * 8)[None, :]
    out = out_ptr + group_idx.to(tl.int64) * size_n * size_k
    out = out.to(tl.pointer_type(tl.uint32))
    tl.store(out + rows.to(tl.int64) * (size_k // 2) + cols, pairs)


@triton.jit
def _dense_grouped_gemm_kernel(
    a_ptr,
    b_desc,
    c_ptr,
    global_scale_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    expert_bounds_ptr,
    expert_start,
    group_experts,
    size_n,
    size_k,
    num_valid_rows,
    a_row_div,
    stride_am,
    stride_cm,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
):
    # A rows are gathered by route (cp.async); B, the dense scratch viewed as
    # [group_experts * N, K], is loaded by TMA through ``b_desc``.
    first_block = tl.load(expert_bounds_ptr + expert_start)
    num_m = tl.load(expert_bounds_ptr + expert_start + group_experts) - first_block
    num_n = size_n // BLOCK_N
    offs_m = tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    # Persistent loop over (row block, column block) tiles of this expert
    # group, in bands of GROUP_M row blocks so that each weight tile is reused
    # from L2 by the row blocks of its expert.
    for tile in range(tl.program_id(0), num_m * num_n, NUM_PROGRAMS):
        band = tile // (GROUP_M * num_n)
        band_m = tl.minimum(num_m - band * GROUP_M, GROUP_M)
        in_band = tile - band * GROUP_M * num_n
        m_block = first_block + band * GROUP_M + in_band % band_m
        n_start = (in_band // band_m) * BLOCK_N
        offs_n = n_start + tl.arange(0, BLOCK_N)

        expert = tl.load(expert_ids_ptr + m_block)
        rows = tl.load(sorted_token_ids_ptr + m_block * BLOCK_M + offs_m)
        row_ok = rows < num_valid_rows
        a_rows = tl.where(row_ok, rows // a_row_div, 0).to(tl.int64)
        a_ptrs = a_ptr + a_rows[:, None] * stride_am + offs_k[None, :]
        b_row = (expert - expert_start) * size_n + n_start
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, size_k, BLOCK_K):
            a = tl.load(a_ptrs, mask=row_ok[:, None], other=0.0)
            b = b_desc.load([b_row, k])
            acc = tl.dot(a, b.T, acc, out_dtype=tl.float32)
            a_ptrs += BLOCK_K
        # Marlin's epilogue: round the FP32 sum to BF16, then multiply by the
        # BF16 global scale in BF16 (both products are exact in FP32, so one
        # FP32 multiply followed by one rounding matches __hmul2).
        out = acc.to(tl.bfloat16).to(tl.float32)
        scale = tl.load(global_scale_ptr + expert).to(tl.float32)
        out = (out * scale).to(tl.bfloat16)
        c_ptrs = c_ptr + rows.to(tl.int64)[:, None] * stride_cm + offs_n[None, :]
        tl.store(c_ptrs, out, mask=row_ok[:, None])


def _expert_block_bounds(
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    block_m: int,
    num_experts: int,
) -> torch.Tensor:
    """First route block of each expert 0..num_experts (int32, on device).

    The aligner emits ascending block expert IDs with inactive (-1) blocks
    first; entries past the padded token count are undefined and are keyed
    out here, so no host synchronization is needed.
    """
    index = torch.arange(
        expert_ids.numel(), device=expert_ids.device, dtype=torch.int32
    )
    valid_blocks = num_tokens_post_padded[:1] // block_m
    keyed = torch.where(index < valid_blocks, expert_ids, torch.iinfo(torch.int32).max)
    experts = torch.arange(num_experts + 1, device=expert_ids.device, dtype=torch.int32)
    return torch.searchsorted(keyed, experts, out_int32=True)


def _scratch_descriptor(scratch_2d: torch.Tensor):
    """Host TMA descriptor of the dense scratch ([rows, K] BF16) for the GEMM tile."""
    from triton.tools.tensor_descriptor import TensorDescriptor

    config = DENSE_GEMM_CONFIGS[DENSE_BLOCK_SIZE_M]
    return TensorDescriptor.from_tensor(
        scratch_2d, [config["BLOCK_N"], config["BLOCK_K"]]
    )


_KERNELS_READY: dict = {}


def dense_moe_kernels_ready(
    device: torch.device, top_k: int, hidden_size: int, intermediate_size: int
) -> bool:
    """Compile and load both kernels once per shape; False keeps Marlin.

    Triton's ``warmup`` does no stream work, so this is safe under graph capture.
    A failure warns once and sticks for the process; ranks may then disagree,
    which is safe: both paths compute the same values and run no collective.
    """
    key = (device.index, top_k, hidden_size, intermediate_size)
    ready = _KERNELS_READY.get(key)
    if ready is not None:
        return ready
    config = DENSE_GEMM_CONFIGS[DENSE_BLOCK_SIZE_M]
    bf16, i32, u8 = torch.bfloat16, torch.int32, torch.uint8
    try:
        with torch.cuda.device(device):
            programs = (
                torch.cuda.get_device_properties(device).multi_processor_count
                * DENSE_PROGRAMS_PER_SM
            )
            # A real (tiny) tensor: the TMA descriptor needs a device address.
            probe_b = torch.empty(
                (config["BLOCK_N"], config["BLOCK_K"]), dtype=bf16, device=device
            )
            # Triton specialises integer arguments equal to 1 or divisible by
            # 16; cover each class of expert_start / group_experts launched
            # (inline groups and the all-experts prefetch path alike).
            for size_n, size_k, row_div in (
                (2 * intermediate_size, hidden_size, top_k),
                (hidden_size, intermediate_size, 1),
            ):
                kernels = [
                    _marlin_nvfp4_dequant_kernel.warmup(
                        i32,
                        u8,
                        bf16,
                        i32,
                        expert_start,
                        size_n,
                        size_k,
                        K_TILES=DEQUANT_K_TILES,
                        num_warps=4,
                        grid=(1,),
                    )
                    for expert_start in (0, 1, 3)
                ]
                kernels += [
                    _dense_grouped_gemm_kernel.warmup(
                        bf16,
                        _scratch_descriptor(probe_b),
                        bf16,
                        bf16,
                        i32,
                        i32,
                        i32,
                        0,
                        group_experts,
                        size_n,
                        size_k,
                        size_k,
                        row_div,
                        size_k,
                        size_n,
                        BLOCK_M=DENSE_BLOCK_SIZE_M,
                        NUM_PROGRAMS=programs,
                        grid=(1,),
                        **config,
                    )
                    for group_experts in (8, 16)
                ]
                for kernel in kernels:
                    kernel._init_handles()
        ready = True
    except Exception as exc:  # noqa: BLE001 - any failure keeps Marlin
        logger.warning(
            "Dense NVFP4 MoE kernels unavailable (%s: %s); using Marlin for "
            "all route GEMMs in this process.",
            type(exc).__name__,
            exc,
        )
        ready = False
    _KERNELS_READY[key] = ready
    return ready


def all_expert_bounds(num_experts: int, device: torch.device) -> torch.Tensor:
    """Block bounds 0, 1, ..., E: every expert holds one route block."""
    return torch.arange(num_experts + 1, dtype=torch.int32, device=device)


def nvfp4_marlin_dense_dequant(
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    out: torch.Tensor,
    expert_bounds: Optional[torch.Tensor] = None,
    experts_per_launch: Optional[int] = None,
) -> torch.Tensor:
    """Expand every expert of Marlin-packed NVFP4 weights into ``out`` ([E, N, K] BF16).

    Writes the same BF16 values the GEMM's own scratch would hold, for all
    experts whether or not they are routed, so it can run before routing.
    ``expert_bounds`` (from ``all_expert_bounds``) can be passed to skip
    building it per call. ``experts_per_launch`` (default: all) bounds each
    launch's grid, so that a kernel on another stream which becomes ready
    meanwhile waits for one small grid to drain, not the whole expansion.
    """
    num_experts, size_n, size_k = out.shape
    assert out.dtype == torch.bfloat16 and out.is_contiguous()
    assert b_q_weight.is_contiguous() and b_scales.is_contiguous()
    assert b_q_weight.size(0) == num_experts and b_scales.size(1) * 16 == size_k
    if size_n % 64 or size_k % (16 * DEQUANT_K_TILES):
        raise ValueError(f"unsupported shape N={size_n}, K={size_k}")
    if expert_bounds is None:
        expert_bounds = all_expert_bounds(num_experts, out.device)
    step = experts_per_launch or num_experts
    for expert_start in range(0, num_experts, step):
        group_experts = min(step, num_experts - expert_start)
        _marlin_nvfp4_dequant_kernel[
            (size_n // 64, size_k // (16 * DEQUANT_K_TILES), group_experts)
        ](
            b_q_weight,
            b_scales.view(torch.uint8),
            out[expert_start],
            expert_bounds,
            expert_start,
            size_n,
            size_k,
            K_TILES=DEQUANT_K_TILES,
            num_warps=4,
        )
    return out


@debug_kernel_api
def nvfp4_marlin_dense_moe_gemm(
    a: torch.Tensor,
    c_or_none: Optional[torch.Tensor],
    b_q_weight: torch.Tensor,
    b_bias_or_none: Optional[torch.Tensor],
    b_scales: torch.Tensor,
    global_scale: torch.Tensor,
    b_zeros_or_none: Optional[torch.Tensor],
    g_idx_or_none: Optional[torch.Tensor],
    perm_or_none: Optional[torch.Tensor],
    workspace: Optional[torch.Tensor],
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk_weights: Optional[torch.Tensor],
    moe_block_size: int,
    top_k: int,
    mul_topk_weights: bool,
    is_ep: bool,
    b_q_type=None,
    size_m: int = 0,
    size_n: int = 0,
    size_k: int = 0,
    is_k_full: bool = True,
    use_atomic_add: bool = False,
    use_fp32_reduce: bool = True,
    is_zp_float: bool = False,
    expert_ids_are_sorted: bool = False,
    zero_inactive_output: bool = False,
    has_inactive_prefix_count: bool = False,
    dequantized: Optional[torch.Tensor] = None,
    tail_experts: int = 0,
    before_tail=None,
) -> torch.Tensor:
    """Drop-in for ``moe_wna16_marlin_gemm`` on BF16 NVFP4 (group 16) weights.

    Accepts the same arguments; supports only the configuration Marlin's NVFP4
    MoE callers use without bias, zero points, act-order or top-k weighting.
    ``expert_ids`` must be ascending with inactive blocks first (both aligners
    guarantee it). Rows of inactive blocks are left untouched, like Marlin.
    ``dequantized``, if given, holds every expert of ``b_q_weight`` as written
    by ``nvfp4_marlin_dense_dequant``; the GEMM then reads it in one launch.
    It may hold extra experts after them; the last ``tail_experts`` run in a
    second launch, after ``before_tail()``.
    """
    del workspace, topk_weights, is_ep, b_q_type, use_fp32_reduce
    del expert_ids_are_sorted, has_inactive_prefix_count
    if (
        b_bias_or_none is not None
        or b_zeros_or_none is not None
        or (g_idx_or_none is not None and g_idx_or_none.numel() > 0)
        or (perm_or_none is not None and perm_or_none.numel() > 0)
        or mul_topk_weights
        or use_atomic_add
        or is_zp_float
        or zero_inactive_output
        or not is_k_full
    ):
        raise ValueError("Dense NVFP4 MoE GEMM supports the plain NVFP4 path only")
    if a.dtype != torch.bfloat16 or b_scales.size(1) * 16 != size_k:
        raise ValueError("Dense NVFP4 MoE GEMM needs BF16 activations and group 16")
    if moe_block_size not in DENSE_GEMM_CONFIGS:
        raise ValueError(f"unsupported moe_block_size={moe_block_size}")
    config = DENSE_GEMM_CONFIGS[moe_block_size]
    if size_n % config["BLOCK_N"] or size_n % 64 or size_k % (16 * DEQUANT_K_TILES):
        raise ValueError(f"unsupported shape N={size_n}, K={size_k}")

    device = a.device
    c = c_or_none
    if c is None:
        c = torch.zeros((size_m * top_k, size_n), dtype=a.dtype, device=device)
    if size_m == 0:
        return c
    assert a.is_contiguous() and c.is_contiguous() and global_scale.is_contiguous()
    assert b_q_weight.is_contiguous() and b_scales.is_contiguous()

    num_experts = b_q_weight.size(0)
    if dequantized is not None:
        assert dequantized.shape[1:] == (size_n, size_k)
        assert dequantized.size(0) >= num_experts and dequantized.is_contiguous()
        num_experts = dequantized.size(0)
    assert tail_experts == 0 or (dequantized is not None and tail_experts < num_experts)
    bounds = _expert_block_bounds(
        expert_ids=expert_ids,
        num_tokens_post_padded=num_tokens_post_padded,
        block_m=moe_block_size,
        num_experts=num_experts,
    )
    if dequantized is not None and tail_experts:
        num_programs = (
            torch.cuda.get_device_properties(device).multi_processor_count
            * DENSE_PROGRAMS_PER_SM
        )
        head = num_experts - tail_experts
        for expert_start, group_experts in ((0, head), (head, tail_experts)):
            if expert_start:
                if before_tail is not None:
                    before_tail()
            part = dequantized[expert_start : expert_start + group_experts]
            _dense_grouped_gemm_kernel[(num_programs,)](
                a,
                _scratch_descriptor(part.view(group_experts * size_n, size_k)),
                c,
                global_scale,
                sorted_token_ids,
                expert_ids,
                bounds,
                expert_start,
                group_experts,
                size_n,
                size_k,
                size_m * top_k,
                top_k,
                a.stride(0),
                c.stride(0),
                BLOCK_M=moe_block_size,
                NUM_PROGRAMS=num_programs,
                **config,
            )
        return c
    if dequantized is not None:
        group, scratch = num_experts, dequantized
    else:
        expert_bytes = size_n * size_k * a.element_size()
        group = max(1, min(num_experts, DENSE_SCRATCH_BYTES // expert_bytes))
        scratch = torch.empty((group, size_n, size_k), dtype=a.dtype, device=device)
    scales = b_scales.view(torch.uint8)
    num_programs = (
        torch.cuda.get_device_properties(device).multi_processor_count
        * DENSE_PROGRAMS_PER_SM
    )
    scratch_desc = _scratch_descriptor(scratch.view(group * size_n, size_k))
    for expert_start in range(0, num_experts, group):
        group_experts = min(group, num_experts - expert_start)
        if dequantized is None:
            _marlin_nvfp4_dequant_kernel[
                (size_n // 64, size_k // (16 * DEQUANT_K_TILES), group_experts)
            ](
                b_q_weight,
                scales,
                scratch,
                bounds,
                expert_start,
                size_n,
                size_k,
                K_TILES=DEQUANT_K_TILES,
                num_warps=4,
            )
        _dense_grouped_gemm_kernel[(num_programs,)](
            a,
            scratch_desc,
            c,
            global_scale,
            sorted_token_ids,
            expert_ids,
            bounds,
            expert_start,
            group_experts,
            size_n,
            size_k,
            size_m * top_k,
            top_k,
            a.stride(0),
            c.stride(0),
            BLOCK_M=moe_block_size,
            NUM_PROGRAMS=num_programs,
            **config,
        )
    return c
