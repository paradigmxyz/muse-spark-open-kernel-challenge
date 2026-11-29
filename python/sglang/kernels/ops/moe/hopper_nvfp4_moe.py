"""Routed experts of a gated NVFP4 MoE on Hopper, over Marlin-packed weights in their P6S order."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, get_activation_cuda_cflags, load_jit
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# kMaxLocalExperts (one plan-kernel lane an expert), kMaxTopK and kChunkRoutes in gemm/hopper_nvfp4_moe/kernel.cuh;
# sizes must be multiples of SIZE_MULTIPLE (HopperNvfp4Moe::run) and a last tile pads < _TILE_PAD_ROWS rows.
MAX_LOCAL_EXPERTS = 32
MAX_TOP_K = 16
SIZE_MULTIPLE = 2048
_TILE_PAD_ROWS = 64
_CHUNK_ROUTES = 256
# Up to here: 8-64-route tiles (narrow), same output bits. H200 EP8, judge routings, vs 32-256 widths: 0.89-0.92
# at 35-160 tokens, 0.95 at 192-256, 0.99 at 320-384, 1.02-1.04 at 448-2048. Re-tune when the kernel changes.
_NARROW_MAX_TOKENS = 256
# kVerifyMaxTokens, kMaxJobs and kMaxJobRoutes in gemm/hopper_nvfp4_moe/verify.cuh.
VERIFY_MAX_TOKENS = 256
_VERIFY_MAX_JOBS = 48
_VERIFY_MAX_JOB_ROUTES = 128


@cache_once
def _jit_hopper_nvfp4_moe_module() -> Module:
    if torch.cuda.get_device_capability()[0] != 9:
        raise RuntimeError("hopper_nvfp4_moe requires an SM90 (Hopper) device")
    return load_jit(
        "hopper_nvfp4_moe",
        cuda_files=["gemm/hopper_nvfp4_moe/entry.cuh"],
        cuda_wrappers=[("run", "HopperNvfp4Moe::run")],
        # The gate is activation.cuh's silu_and_mul: build it as that op is built.
        extra_cuda_cflags=get_activation_cuda_cflags(),
    )


@cache_once
def _jit_hopper_nvfp4_moe_verify_module() -> Module:
    if torch.cuda.get_device_capability()[0] != 9:
        raise RuntimeError("hopper_nvfp4_moe_verify requires an SM90 (Hopper) device")
    return load_jit(
        "hopper_nvfp4_moe_verify",
        cuda_files=["gemm/hopper_nvfp4_moe/verify_entry.cuh"],
        cuda_wrappers=[("run", "HopperNvfp4MoeVerify::run")],
        extra_cuda_cflags=get_activation_cuda_cflags(),
    )


def hopper_nvfp4_moe_supports(
    *, num_local_experts: int, top_k: int, hidden_size: int, intermediate_size: int
) -> bool:
    """Whether the kernel takes a layer of these sizes (on an SM90 device)."""
    return (
        num_local_experts <= MAX_LOCAL_EXPERTS
        and top_k <= MAX_TOP_K
        and hidden_size % SIZE_MULTIPLE == 0
        and intermediate_size % SIZE_MULTIPLE == 0
    )


@debug_kernel_api
def hopper_nvfp4_moe(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: Optional[torch.Tensor],
    w13_weight: torch.Tensor,
    w13_weight_scale: torch.Tensor,
    w13_weight_scale_2: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_weight_scale: torch.Tensor,
    w2_weight_scale_2: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gate/up GEMM, SiLU-and-mul and down GEMM of the routed experts: replaces two ``moe_wna16_marlin_gemm`` calls
    with ``silu_and_mul`` between them, on ``prepare_moe_nvfp4_layer_for_marlin``'s weights after
    ``repack_nvfp4_experts_to_p6s_``.

    hidden_states: [num_tokens, hidden] BF16. topk_ids: [num_tokens, top_k] int32, global with ``expert_map``
    ([global experts] int32 local id or -1, mapped as ``_map_topk_ids_to_local_experts``), else local with -1 for
    another rank. Returns [num_tokens, top_k, hidden] BF16 (rows of local id -1 undefined) and the local ids.
    """
    num_tokens, hidden = hidden_states.shape
    top_k = topk_ids.shape[1]
    num_experts = w13_weight.shape[0]
    inter = w2_weight.shape[1] * 16
    device, dtype = hidden_states.device, hidden_states.dtype

    num_routes = num_tokens * top_k
    # Every route may be local, and each expert's last tile is padded.
    rows = num_routes + _TILE_PAD_ROWS * num_experts
    max_tiles = (rows + 31) // 32
    out = torch.empty((num_routes, hidden), dtype=dtype, device=device)
    x_tiles = torch.empty((rows, hidden), dtype=dtype, device=device)
    inter_tiles = torch.empty((rows, inter), dtype=dtype, device=device)
    row_slot = torch.full((rows,), -1, dtype=torch.int32, device=device)
    tiles = torch.empty((max_tiles, 4), dtype=torch.int32, device=device)
    done = torch.empty((max_tiles,), dtype=torch.int32, device=device)
    state = torch.empty((128,), dtype=torch.int32, device=device)
    rank = torch.empty((num_routes,), dtype=torch.int32, device=device)
    chunks = (num_routes + _CHUNK_ROUTES - 1) // _CHUNK_ROUTES
    hist = torch.empty((chunks, MAX_LOCAL_EXPERTS), dtype=torch.int32, device=device)
    if expert_map is None:
        expert_map = torch.empty((0,), dtype=torch.int32, device=device)
        local_topk_ids = topk_ids
    else:
        local_topk_ids = torch.empty_like(topk_ids)

    _jit_hopper_nvfp4_moe_module().run(
        hidden_states,
        topk_ids,
        expert_map,
        local_topk_ids,
        w13_weight,
        w13_weight_scale,
        w13_weight_scale_2.reshape(-1),
        w2_weight,
        w2_weight_scale,
        w2_weight_scale_2.reshape(-1),
        out,
        x_tiles,
        inter_tiles,
        row_slot,
        tiles,
        done,
        state,
        rank,
        hist,
        num_tokens <= _NARROW_MAX_TOKENS,
    )
    return out.view(num_tokens, top_k, hidden), local_topk_ids


@debug_kernel_api
def hopper_nvfp4_moe_verify(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: Optional[torch.Tensor],
    w13_weight: torch.Tensor,
    w13_weight_scale: torch.Tensor,
    w13_weight_scale_2: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_weight_scale: torch.Tensor,
    w2_weight_scale_2: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``hopper_nvfp4_moe`` for 1 to ``VERIFY_MAX_TOKENS`` tokens, one pass over each hit expert; same arguments
    and result, only the order of the FP32 sums differs."""
    num_tokens, hidden = hidden_states.shape
    top_k = topk_ids.shape[1]
    inter = w2_weight.shape[1] * 16
    device, dtype = hidden_states.device, hidden_states.dtype

    num_routes = num_tokens * top_k
    # Widths are powers of two, so a job pads by less than its routes, plus 32 rows each above 64 tokens.
    rows = 2 * num_routes + 32 * _VERIFY_MAX_JOBS
    max_width = (
        _VERIFY_MAX_JOB_ROUTES if num_tokens > 64 else max(8, 1 << (num_tokens - 1).bit_length())
    )
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    out = torch.empty((num_routes, hidden), dtype=dtype, device=device)
    x_tiles = torch.empty((rows, hidden), dtype=dtype, device=device)
    inter_tiles = torch.empty((rows, inter), dtype=dtype, device=device)
    row_slot = torch.empty((rows,), dtype=torch.int32, device=device)
    jobs = torch.empty((_VERIFY_MAX_JOBS, 4), dtype=torch.int32, device=device)
    state = torch.empty(
        (32 + _VERIFY_MAX_JOBS * (inter // 64 + hidden // 128 + 1),),
        dtype=torch.int32,
        device=device,
    )
    partials = torch.empty(
        (sms * 4 * 128 * max_width,), dtype=torch.float32, device=device
    )
    if expert_map is None:
        expert_map = torch.empty((0,), dtype=torch.int32, device=device)
        local_topk_ids = topk_ids
    else:
        local_topk_ids = torch.empty_like(topk_ids)

    _jit_hopper_nvfp4_moe_verify_module().run(
        hidden_states,
        topk_ids,
        expert_map,
        local_topk_ids,
        w13_weight,
        w13_weight_scale,
        w13_weight_scale_2.reshape(-1),
        w2_weight,
        w2_weight_scale,
        w2_weight_scale_2.reshape(-1),
        out,
        x_tiles,
        inter_tiles,
        row_slot,
        jobs,
        state,
        partials,
    )
    return out.view(num_tokens, top_k, hidden), local_topk_ids


# ===== P6S: the experts' bytes in the order the Hopper kernels decode with the fewest instructions =====
# Each byte stays in its tensor. A 128-row group's K step of 64: 4096 B of code words (a lane's 4 K tiles in one
# 16 B load), then 512 B of scales; gate and up column c in rows r and r + 8 of a 16-row tile; code bits where
# p6s_fragment (hopper_nvfp4_moe/kernel.cuh) reads them, from where its MarlinLayout reads each value.

# Bits (magnitude 0-2, sign) of the low and high code of A registers 0-3 in a P6S word.
_P6S_BITS = (
    ((6, 7, 8, 15), (22, 23, 24, 31)),
    ((2, 3, 4, 11), (18, 19, 20, 27)),
    ((12, 13, 14, 21), (28, 29, 30, 5)),
    ((0, 9, 10, 17), (16, 25, 26, 1)),
)
# Marlin's scale byte of tile w of a gate or up block (w13), and of tile 4 b + w // 2, rows r + 8 (w % 2) of
# block b (w2); the permutation is its own inverse.
_P6S_SCALE_BYTE = (0, 2, 1, 3, 4, 6, 5, 7)


def _p6s_table(registers) -> List[Tuple[int, int]]:
    """Bit d of a P6S word as (source word, bit); registers[i] = (source, low nibble, high nibble)."""
    table = [(0, 0)] * 32
    for reg, (src, *nibbles) in enumerate(registers):
        for half, nibble in enumerate(nibbles):
            for b, d in enumerate(_P6S_BITS[reg][half]):
                table[d] = (src, 4 * nibble + b)
    return table


# w13: tile w = 2 j + o takes nibbles 2o, 2o + 4 (K 2t, 2t + 1) and 2o + 1, 2o + 5 (K 2t + 8, 2t + 9) of word j
# of the gate block (source 0) and of the up block (source 1). w2: one word, rows r and r + 8 in its n1 / n2.
_W13_TABLES = [
    _p6s_table(((0, 2 * o, 2 * o + 4), (1, 2 * o, 2 * o + 4), (0, 2 * o + 1, 2 * o + 5), (1, 2 * o + 1, 2 * o + 5)))
    for o in (0, 1)
]
_W2_TABLE = _p6s_table(((0, 0, 4), (0, 2, 6), (0, 1, 5), (0, 3, 7)))


def _gather_bits(sources: List[torch.Tensor], table) -> torch.Tensor:
    """int32 words whose bit d is bit table[d][1] of sources[table[d][0]]."""
    masks: Dict[Tuple[int, int], int] = {}
    for d, (src, b) in enumerate(table):
        masks[(src, d - b)] = masks.get((src, d - b), 0) | (1 << d)
    out = None
    for (src, shift), mask in masks.items():
        v = sources[src] << shift if shift >= 0 else sources[src] >> -shift
        # An arithmetic right shift fills only bits the mask drops.
        v &= mask - (1 << 32) if mask >> 31 else mask
        out = v if out is None else out.bitwise_or_(v)
    return out


# Per expert: Marlin's words of one expert to P6S order. hidden, inter: the GEMMs' sizes.
def _w13_codes_to_p6s(m, hidden, inter, index):
    v = m.view(hidden // 64, 4, 2, inter // 64, 32, 4)  # [K step][K tile][gate, up][group][lane][word]
    sources = [v[:, :, h].permute(2, 0, 4, 3, 1).contiguous() for h in (0, 1)]  # [g][s][j][lane][q]
    return torch.stack([_gather_bits(sources, t) for t in _W13_TABLES], dim=3)


def _w2_codes_to_p6s(m, hidden, inter, index):
    v = m.view(inter // 64, 4, hidden // 128, 2, 32, 4)  # [K step][K tile][group][block][lane][word]
    return _gather_bits([v.permute(2, 0, 3, 5, 4, 1).contiguous()], _W2_TABLE)


def _w13_scales_to_p6s(m, hidden, inter, index):
    v = m.view(hidden // 64, 4, 2, inter // 64, 8, 8)  # [K step][K tile][gate, up][group][row][byte]
    return v.index_select(5, index).permute(3, 0, 5, 4, 2, 1)  # [g][s][w][r][h][q]


def _w2_scales_to_p6s(m, hidden, inter, index):
    v = m.view(inter // 64, 4, hidden // 128, 2, 8, 8).index_select(5, index)  # byte 2 j + h of tile 4 block + j
    return v.view(inter // 64, 4, hidden // 128, 2, 8, 4, 2).permute(2, 0, 3, 5, 4, 6, 1)


@torch.no_grad()
def _reorder_experts(w13, w13_scale, w2, w2_scale, steps) -> None:
    num_experts, hidden, inter = w13.shape[0], w13.shape[1] * 16, w2.shape[1] * 16
    if not (
        hopper_nvfp4_moe_supports(
            num_local_experts=num_experts, top_k=1, hidden_size=hidden, intermediate_size=inter
        )
        and w13.dtype == w2.dtype == torch.int32
        and w13.shape[2] == 4 * inter
        and w2.shape[2] == 2 * hidden
        and w13_scale.shape == (num_experts, hidden // 16, 2 * inter)
        and w2_scale.shape == (num_experts, inter // 16, hidden)
        and all(t.is_contiguous() for t in (w13, w13_scale, w2, w2_scale))
    ):
        raise ValueError("the experts are not Marlin-packed NVFP4 of a size the Hopper kernels take")
    index = torch.tensor(_P6S_SCALE_BYTE, device=w13.device)
    tensors = (w13, w13_scale.view(torch.uint8), w2, w2_scale.view(torch.uint8))
    for tensor, step in zip(tensors, steps):
        for e in range(num_experts):
            tensor[e].copy_(step(tensor[e], hidden, inter, index).reshape(tensor[e].shape))


def repack_nvfp4_experts_to_p6s_(
    w13_weight: torch.Tensor,
    w13_weight_scale: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_weight_scale: torch.Tensor,
) -> None:
    """Reorder Marlin-packed experts (``prepare_moe_nvfp4_layer_for_marlin``) into P6S in place, one expert's
    tensor at a time; shapes and dtypes stay, but only the Hopper kernels may read them afterwards, never Marlin."""
    _reorder_experts(
        w13_weight,
        w13_weight_scale,
        w2_weight,
        w2_weight_scale,
        (_w13_codes_to_p6s, _w13_scales_to_p6s, _w2_codes_to_p6s, _w2_scales_to_p6s),
    )
