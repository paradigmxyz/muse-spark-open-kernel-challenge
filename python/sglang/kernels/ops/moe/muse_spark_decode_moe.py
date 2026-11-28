"""Decode-size NVFP4 W4A16 routed experts for Muse Spark (CUDA JIT).

Same contract as ``MuseSpark1xFp4Experts._marlin_expert_outputs``: reads the
weights Marlin's MoE preparation produced (``prepare_moe_nvfp4_layer_for_marlin``)
and returns un-combined expert outputs ``[T, topk, H]`` (inactive slots left
undefined) plus the local expert id of every slot. See ``decode_moe.cuh``.
On SM90 the experts with more than ``_FAT_MIN_ROUTES`` routes run on a wgmma
kernel on a side stream, concurrently with the others.

``to_decode_order`` permutes the bits of each 32-bit word of those weights and
scales in place, into the order the kernels' ``decode_order`` build reads in
fewer instructions; the decoded values are the same bits.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    get_activation_cuda_cflags,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# (warps, Marlin tiles per register batch) for each GEMM.
# Measured on H200 at H = I = 4096, 32 local experts; re-tune for other shapes.
_GEMM1_CONFIG = (8, 2)
_GEMM2_CONFIG = (8, 2)
# Experts with more routes than this run on the wgmma kernel (64-route items).
# Measured on H200 against 8, 24, 32 and 48: one 16-route split-K item wins below.
_FAT_MIN_ROUTES = 16
# Fat grid rows per SM; CTAs loop over the items past them. Measured: one row
# per possible item leaves idle CTAs holding shared memory the split-K kernels need.
_FAT_ROWS_PER_SM = 4
_FAT_ROUTES = 64  # decode_moe.cuh kFatRoutes


def _item_rows(num_experts: int, num_tokens: int, max_items: int) -> int:
    # Grid rows: one item per expert plus num_tokens / 32 more (measured; extra
    # rows cost little and items beyond them loop).
    return min(max_items, num_experts + -(-num_tokens // 32))


@cache_once
def _jit_module(
    hidden: int,
    inter: int,
    gemm1: tuple,
    gemm2: tuple,
    overlap: bool,
    decode_order: bool = False,
) -> Module:
    pdl = is_arch_support_pdl()
    # gemm2 overlapping gemm1's tail (decode_moe.cuh kOverlap) needs PDL.
    overlap = overlap and pdl
    order = decode_order
    args1 = make_cpp_args(hidden, 2 * inter, *gemm1, True, overlap, order, pdl)
    args2 = make_cpp_args(inter, hidden, *gemm2, False, overlap, order, pdl)
    fat1 = make_cpp_args(hidden, 2 * inter, True, order, pdl)
    fat2 = make_cpp_args(inter, hidden, False, order, pdl)
    return load_jit(
        "muse_spark_decode_moe",
        *make_cpp_args(hidden, inter, *gemm1, *gemm2, overlap, order, pdl),
        cuda_files=["muse_spark/decode_moe.cuh"],
        cuda_wrappers=[
            ("route", f"muse_spark_decode_moe_route<{make_cpp_args(pdl)}>"),
            ("gemm1", f"muse_spark_decode_moe_gemm<{args1}>"),
            ("gemm2", f"muse_spark_decode_moe_gemm<{args2}>"),
            ("fat1", f"muse_spark_decode_moe_fat_gemm<{fat1}>"),
            ("fat2", f"muse_spark_decode_moe_fat_gemm<{fat2}>"),
        ],
        # The fused SiLU must round like the activation kernel it replaces.
        extra_cuda_cflags=get_activation_cuda_cflags(),
    )


def muse_spark_decode_moe_supported(
    *, hidden_size: int, intermediate_size: int, dtype: torch.dtype
) -> bool:
    """Whether the compiled tile split covers these expert shapes."""

    def fits(k: int, n_out: int, config: tuple, groups: int) -> bool:
        warps, unroll = config
        # Each warp takes an even number of register batches of Marlin k tiles.
        return k % (16 * (warps // groups) * 2 * unroll) == 0 and n_out % 64 == 0

    # The wgmma kernel streams K in 64-wide stages, 5 deep.
    return (
        dtype == torch.bfloat16
        and fits(hidden_size, intermediate_size, _GEMM1_CONFIG, 2)
        and fits(intermediate_size, hidden_size, _GEMM2_CONFIG, 1)
        and min(hidden_size, intermediate_size) >= 5 * 64
    )


@cache_once
def _has_wgmma(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index)[0] == 9


@cache_once
def _side_stream(device_index: int) -> torch.cuda.Stream:
    return torch.cuda.Stream(device_index)


@cache_once
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _fat_rows(grid_x: int, max_items: int, device: torch.device) -> int:
    rows = -(-_FAT_ROWS_PER_SM * _num_sms(device.index or 0) // grid_x)
    return max(1, min(max_items, rows))


def muse_spark_decode_moe(
    hidden_states: torch.Tensor,  # [T, H] bf16
    topk_ids: torch.Tensor,  # [T, topk] global expert ids
    expert_map: Optional[torch.Tensor],  # [E_global] int32 -> local id or -1
    w13: torch.Tensor,  # Marlin [E, H / 16, 2 * 2I] int32
    w13_scale: torch.Tensor,  # Marlin-processed E4M3 [E, H / 16, 2I]
    w13_global_scale: torch.Tensor,  # Marlin-processed bf16 [E]
    w2: torch.Tensor,  # Marlin [E, I / 16, 2 * H] int32
    w2_scale: torch.Tensor,  # Marlin-processed E4M3 [E, I / 16, H]
    w2_global_scale: torch.Tensor,  # Marlin-processed bf16 [E]
    decode_order: bool = False,  # the weights went through to_decode_order
) -> Tuple[torch.Tensor, torch.Tensor]:
    num_tokens, hidden = hidden_states.shape
    topk = topk_ids.shape[1]
    num_experts = w13.shape[0]
    inter = w13_scale.shape[2] // 2
    num_slots = num_tokens * topk
    device = hidden_states.device

    has_wgmma = _has_wgmma(device.index or 0)
    module = _jit_module(
        hidden, inter, _GEMM1_CONFIG, _GEMM2_CONFIG, has_wgmma, decode_order
    )
    i32 = dict(dtype=torch.int32, device=device)
    local_ids = torch.empty(num_slots, **i32)
    counts = torch.empty(num_experts, **i32)
    routes = torch.empty((num_experts, num_slots), **i32)
    # Work items are 8- or 16-route chunks of an expert: at most one partial
    # chunk per expert plus num_slots / 8 full ones.
    items = torch.empty(num_experts + -(-num_slots // 8), **i32)
    num_items = torch.empty(1, **i32)
    item_done = torch.empty_like(items)
    # An expert holds at most one route per token, so below this no expert is fat.
    use_fat = num_tokens > _FAT_MIN_ROUTES and has_wgmma
    fat_items = torch.empty(num_experts + -(-num_slots // _FAT_ROUTES), **i32)
    num_fat_items = torch.empty(1, **i32)
    module.route(
        topk_ids.to(torch.int32).reshape(-1),
        expert_map,
        local_ids,
        counts,
        routes,
        items,
        num_items,
        fat_items,
        num_fat_items,
        item_done,
        _FAT_MIN_ROUTES if use_fat else num_slots,
    )
    item_rows = _item_rows(num_experts, num_tokens, items.numel())
    tables = (counts, routes, items, num_items)

    hidden_states = hidden_states.contiguous()
    act = torch.empty((num_slots, inter), dtype=hidden_states.dtype, device=device)
    out = torch.empty((num_slots, hidden), dtype=hidden_states.dtype, device=device)
    main = torch.cuda.current_stream(device)
    if use_fat:
        # The hot experts' slots are disjoint from the rest, so their two GEMMs
        # run beside the split-K pair and fill the SMs it leaves idle.
        side = _side_stream(device.index or 0)
        side.wait_stream(main)
        fat_tables = (counts, routes, fat_items, num_fat_items)
        with torch.cuda.stream(side):
            module.fat1(
                hidden_states,
                w13,
                w13_scale,
                w13_global_scale,
                *fat_tables,
                act,
                topk,
                _fat_rows(inter // 64, fat_items.numel(), device),
            )
            module.fat2(
                act,
                w2,
                w2_scale,
                w2_global_scale,
                *fat_tables,
                out,
                1,
                _fat_rows(hidden // 64, fat_items.numel(), device),
            )
    module.gemm1(
        hidden_states,
        w13,
        w13_scale,
        w13_global_scale,
        *tables,
        item_done,
        num_fat_items,
        act,
        topk,
        item_rows,
    )
    module.gemm2(
        act,
        w2,
        w2_scale,
        w2_global_scale,
        *tables,
        item_done,
        num_fat_items,
        out,
        1,
        item_rows,
    )
    if use_fat:
        main.wait_stream(side)
    return out.view(num_tokens, topk, hidden), local_ids.view(num_tokens, topk)


# Decode order of a 32-bit word: bit i holds bit _*_SOURCE[i] of the Marlin
# word. Built from what decode_moe.cuh reads in that order: register j takes its
# output bit p from word bit (p - shift) % 32 for each (j, shift, bits p) below;
# in Marlin's order the same output bit is a fixed bit of the word.
_BF16_E2M1_BITS = (6, 7, 8, 15)  # e2m1 code bits 0..3 in a bf16 (e2m1x8_to_bf16)
_BF16_E4M3_BITS = (4, 5, 6, 7, 8, 9, 10, 14)  # scale byte bits 0..7 (scale_pair_to_bf16)


def _source_bits(windows, marlin_bit) -> tuple:
    source = [None] * 32
    for reg, shift, bits in windows:
        for half in (0, 16):
            for p in bits:
                source[(p + half - shift) % 32] = marlin_bit(reg, half, p)
    assert sorted(source) == list(range(32))
    return tuple(source)


# e2m1x8_to_bf16: register j holds nibbles j (low half) and j + 4 (high half).
_CODE_SOURCE = _source_bits(
    [(0, 0, _BF16_E2M1_BITS), (1, 4, _BF16_E2M1_BITS), (2, 10, _BF16_E2M1_BITS)]
    + [(3, 6, (6, 7, 15)), (3, 30, (8,))],
    lambda j, half, p: 4 * (j + half // 4) + _BF16_E2M1_BITS.index(p),
)
# scale_pair_to_bf16: pair j holds bytes j (low half) and j + 2 (high half).
_SCALE_SOURCE = _source_bits(
    [(0, 0, _BF16_E4M3_BITS), (1, 8, (4, 5, 7, 8, 9, 10)), (1, 3, (6, 14))],
    lambda j, half, p: 8 * (j + half // 8) + _BF16_E4M3_BITS.index(p),
)


def permute_bits(words: torch.Tensor, source: tuple, chunk: int = 1 << 24) -> None:
    """In place on int32 `words`: bit i of each word becomes its bit source[i]."""
    masks = {}
    for i, j in enumerate(source):
        masks[i - j] = masks.get(i - j, 0) | 1 << i
    # As int32: bit 31 is the sign bit.
    masks = {s: m - (1 << 32) if m >> 31 else m for s, m in masks.items()}
    flat = words.view(-1)
    for start in range(0, flat.numel(), chunk):
        part = flat[start : start + chunk]
        out = torch.zeros_like(part)
        for shift, mask in masks.items():
            moved = part << shift if shift >= 0 else part >> -shift
            out |= moved & mask
        part.copy_(out)


def to_decode_order(weight: torch.Tensor, scale: torch.Tensor) -> None:
    """Permute Marlin NVFP4 expert weights (int32 words) and their processed
    E4M3 scales (4 per word) in place into the kernels' decode order."""
    permute_bits(weight, _CODE_SOURCE)
    permute_bits(scale.view(torch.int32), _SCALE_SOURCE)
