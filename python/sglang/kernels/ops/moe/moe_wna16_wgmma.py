from __future__ import annotations

import math
from typing import TYPE_CHECKING, Callable, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.jit.utils.arch import (
    get_activation_cuda_cflags,
    get_jit_cuda_arch,
    is_arch_support_pdl,
)
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from tvm_ffi.module import Module

SUPPORTED_BLOCK_SIZES = (8, 16, 32, 48, 64, 128, 256)
_TILE_FEATURES = 256
_STAGE_K = 64
_STAGE_WEIGHT_BYTES_PER_FEATURE = 64
_SMEM_RESERVED_PER_CTA = 1024
_NARROW_BLOCK = 32
_LARGE_M_BLOCK = 128
_WIDE_BLOCK = 256
_TWO_WG_BLOCKS = (_LARGE_M_BLOCK, _WIDE_BLOCK)
_SPLITS = (1, 2, 4)
_CTA_OVERHEAD = 1 / 16
_LATENCY_BOUND_MAX_WAVES = 10.0
_LARGE_M_ROWS_PER_LOCAL_EXPERT = 88
_WIDE_ROWS_PER_LOCAL_EXPERT = 256
_HIT_EXPERT_SHARE = 0.3
_NARROW_ISSUE_CTAS = 1.8
_REGISTER_CTAS = {8: 5, 16: 4, 32: 3}
_SLOT_HEADROOM = 0.8


def routed_rows_per_expert(
    num_tokens: int,
    top_k: int,
    num_experts: int,
    local_share: Optional[float] = None,
) -> float:
    if local_share is None:
        return num_tokens * top_k / num_experts
    return num_tokens * top_k * local_share / num_experts


def moe_wna16_wgmma_block_size(
    num_tokens: int,
    top_k: int,
    num_local_experts: int,
    local_share: float,
    marlin_block: int,
) -> int:
    rows = routed_rows_per_expert(num_tokens, top_k, num_local_experts, local_share)
    if rows >= _WIDE_ROWS_PER_LOCAL_EXPERT:
        return _WIDE_BLOCK
    if rows >= _LARGE_M_ROWS_PER_LOCAL_EXPERT:
        return _LARGE_M_BLOCK
    return marlin_block


_PLACEMENT = (
    (6, 0x01C001C0),
    (12, 0x80008000),
    (19, 0x00030003),
    (20, 0x70087008),
    (21, 0x0E000E00),
    (24, 0x00100010),
    (26, 0x00200020),
    (27, 0x00040004),
)


def _place_bits(u):
    return sum(((u << rot) | (u >> (32 - rot))) & bits for rot, bits in _PLACEMENT)


@torch.no_grad()
def moe_wna16_wgmma_prepare_weights(w: torch.Tensor) -> torch.Tensor:
    for e in range(w.shape[0]):
        w[e] = _place_bits(w[e].to(torch.int64) & 0xFFFFFFFF).to(torch.int32)
    return w


def _expected_blocks(
    block_size: int,
    num_slots: int,
    num_experts: int,
    local_share: float,
    capped: bool,
    hit_share: float = 1.0,
) -> float:
    local = num_slots * local_share
    spread = num_experts * hit_share
    hit = spread * (1.0 - math.exp(-local / spread))
    blocks = hit + max(0.0, local - hit) / block_size
    return max(1.0, min(float(num_experts), blocks) if capped else blocks)


def _split_k(
    block_size, num_slots, num_experts, size_n, size_k, device_limits, local_share
) -> int:
    narrow = block_size <= _NARROW_BLOCK
    hit_share = _HIT_EXPERT_SHARE if narrow else 1.0
    blocks = _expected_blocks(
        block_size, num_slots, num_experts, local_share, True, hit_share
    )
    ctas = size_n // _TILE_FEATURES * blocks
    resident = device_limits[0] * max(1, device_limits[1])
    if narrow:
        resident = min(resident, device_limits[0] * _REGISTER_CTAS[block_size])
    best, best_cost = 1, float("inf")
    for split in _SPLITS:
        if (size_k // _STAGE_K) % split:
            continue
        if narrow and split > 1 and ctas * split > _SLOT_HEADROOM * resident:
            continue
        waves = math.ceil(ctas * split / resident)
        if narrow:
            waves = max(waves, ctas * split / (device_limits[0] * _NARROW_ISSUE_CTAS))
        cost = waves * (1.0 / split + _CTA_OVERHEAD)
        if cost < best_cost:
            best, best_cost = split, cost
    return best


def _latency_bound(
    block_size, num_slots, num_experts, size_n, device_limits, local_share
) -> bool:
    blocks = _expected_blocks(
        block_size, num_slots, num_experts, local_share, capped=False
    )
    resident = device_limits[0] * max(1, device_limits[1])
    waves = size_n // _TILE_FEATURES * blocks / resident
    return waves <= _LATENCY_BOUND_MAX_WAVES


@cache_once
def _select(
    block_size, num_slots, num_experts, size_n, size_k, device_limits, local_share
) -> tuple:
    if block_size in _TWO_WG_BLOCKS:
        return 1, False
    shape = (block_size, num_slots, num_experts, size_n)
    split = _split_k(*shape, size_k, device_limits, local_share)
    latency_bound = _latency_bound(*shape, device_limits, local_share)
    return split, latency_bound


@cache_once
def _device_limits(device_index: int, block_size: int) -> tuple:
    props = torch.cuda.get_device_properties(device_index)
    module = _jit_moe_wna16_wgmma_block_module(block_size)
    smem = module.cta_smem_bytes() + _SMEM_RESERVED_PER_CTA
    return props.multi_processor_count, props.shared_memory_per_multiprocessor // smem


def _check_target(block_size: int) -> None:
    if get_jit_cuda_arch().major != 9:
        raise RuntimeError("moe_wna16_wgmma needs an SM90 GPU")
    if block_size not in SUPPORTED_BLOCK_SIZES:
        raise ValueError(
            f"moe_wna16_wgmma: block size {block_size} not in {SUPPORTED_BLOCK_SIZES}"
        )


@cache_once
def _jit_moe_wna16_wgmma_block_module(block_size: int) -> Module:
    _check_target(block_size)
    pdl = is_arch_support_pdl()

    def form(split, lb):
        args = make_cpp_args(block_size, split, lb, pdl, False)
        return f"gemm_{split}_{lb:d}", f"moe_wna16_wgmma_gemm<{args}>"

    forms = [(1, False)]
    if block_size not in _TWO_WG_BLOCKS:
        forms = [(s, lb) for s in _SPLITS for lb in (True, False)]
    smem = ("cta_smem_bytes", f"moe_wna16_wgmma_cta_smem_bytes<{block_size}>")
    wrappers = [form(s, lb) for s, lb in forms] + [smem]
    if block_size == _LARGE_M_BLOCK:
        args = make_cpp_args(block_size, 1, False, pdl, False, _WIDE_BLOCK)
        wrappers.append(("gemm_wide_routing", f"moe_wna16_wgmma_gemm<{args}>"))
    return _load_jit("moe_wna16_wgmma", block_size, pdl, wrappers)


def _load_jit(name, block_size, pdl, wrappers, **kwargs) -> Module:
    return load_jit(
        name,
        *make_cpp_args(block_size, pdl),
        cuda_files=["gemm/marlin_moe/moe_wna16_wgmma.cuh"],
        extra_dependencies=["cutlass"],
        cuda_wrappers=wrappers,
        **kwargs,
    )


def _jit_launcher(block_size: int, split: int, latency_bound: bool) -> Callable:
    module = _jit_moe_wna16_wgmma_block_module(block_size)
    return getattr(module, f"gemm_{split}_{latency_bound:d}")


def moe_wna16_wgmma_build(
    block_size: int,
    num_slots: int,
    num_experts: int,
    size_n: int,
    size_k: int,
    device: torch.device,
    local_share: float = 1.0,
) -> Callable:
    index = device.index if device.index is not None else torch.cuda.current_device()
    if block_size == _WIDE_BLOCK:
        return _jit_moe_wna16_wgmma_block_module(_LARGE_M_BLOCK).gemm_wide_routing
    limits = _device_limits(index, block_size)
    picked = _select(
        block_size, num_slots, num_experts, size_n, size_k, limits, local_share
    )
    return _jit_launcher(block_size, *picked)


def can_use_moe_wna16_wgmma(
    dtype: torch.dtype, size_n: int, size_k: int, moe_block_size: int
) -> bool:
    return (
        dtype == torch.bfloat16
        and size_n % _TILE_FEATURES == 0
        and size_n * _STAGE_WEIGHT_BYTES_PER_FEATURE < 2**32
        and size_k > 0
        and size_k % _STAGE_K == 0
        and moe_block_size in SUPPORTED_BLOCK_SIZES
    )


@debug_kernel_api
def moe_wna16_wgmma_gemm(
    *,
    a: torch.Tensor,
    c_or_none: Optional[torch.Tensor],
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    global_scale: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    moe_block_size: int,
    top_k: int,
    size_m: int,
    size_n: int,
    local_share: float = 1.0,
    num_experts: Optional[int] = None,
    silu: bool = False,
) -> torch.Tensor:
    if c_or_none is None:
        width = size_n // 2 if silu else size_n
        c_or_none = a.new_empty((size_m * top_k, width))
    if not size_m:
        return c_or_none
    if silu:
        gemm = moe_wna16_wgmma_silu_build(moe_block_size).moe_wna16_wgmma_gemm1_silu
    else:
        num_slots, k = size_m * top_k, b_q_weight.shape[1] * 16
        experts = num_experts or b_q_weight.shape[0]
        gemm = moe_wna16_wgmma_build(
            moe_block_size, num_slots, experts, size_n, k, a.device, local_share
        )
    weights = (b_q_weight, b_scales, global_scale)
    routing = (sorted_token_ids, expert_ids, num_tokens_post_padded)
    gemm(a, c_or_none, *weights, *routing, top_k)
    return c_or_none


@cache_once
def moe_wna16_wgmma_silu_build(block_size: int) -> Module:
    _check_target(block_size)
    if block_size not in _TWO_WG_BLOCKS:
        raise ValueError(f"moe_wna16_wgmma: no fused G1 at block {block_size}")
    pdl = is_arch_support_pdl()
    args = make_cpp_args(block_size, 1, False, pdl, True)
    return _load_jit(
        "moe_wna16_wgmma_silu",
        block_size,
        pdl,
        [("moe_wna16_wgmma_gemm1_silu", f"moe_wna16_wgmma_gemm<{args}>")],
        extra_cuda_cflags=get_activation_cuda_cflags(),
    )


def moe_wna16_wgmma_fuses_silu(block_size: int, size_n: int) -> bool:
    return block_size in _TWO_WG_BLOCKS and size_n % (2 * _TILE_FEATURES) == 0
