# Copyright vjeux (vjeux/okc-2026, f35a41e) and 2026 alygg77.
# Modified by lxe.
# Licensed under the Apache License, Version 2.0.
# http://www.apache.org/licenses/LICENSE-2.0
# Distributed on an AS IS BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.
"""NVFP4 (W4A16) expert projections on SM90 tensor cores, for 32 local experts of hidden size 4096.

`expert_slots_mapped` (wgmma.cuh) serves up to 3,072 expected local routes in 64-token jobs; above that,
`expert_rows` (grouped.cuh) gathers each expert's rows into 32-256-row tiles. Both decode NVFP4 in registers
into wgmma A fragments and run gate/up and down in one persistent launch.

Lossless: `pack_projection` only permutes bytes (no code or scale changes); the kernels accumulate in FP32 and round
to BF16 where Marlin does, with stock's SiLU, so they differ from Marlin only in FP32 summation order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HIDDEN = 4096
LOCAL_EXPERTS = 32
TOP_K = 8
# Tokens per slot-kernel launch: its route slots (token x top-k) are EMAX in the kernel.
_LAUNCH_TOKENS = 384
_LAUNCH_SLOTS = _LAUNCH_TOKENS * TOP_K
# Expected local routes above which `expert_rows` runs instead of the slot kernel: one launch's route capacity.
# Past it the slot path needs another launch, which streams every active expert's weights again (H200 sweep agrees).
GROUPED_MIN_ROUTES = _LAUNCH_SLOTS
# Slot-kernel workspace, as Sm90Nvfp4Moe::run checks it: 2 GEMMs x WGS_SLOTS split units x 4 warpgroups, JMAX jobs.
_SPLIT_SLOTS = 2 * 160 * 4
_MAX_JOBS = 88
_TILE_ROWS = 256
_TILE_BYTES = 16 * 36864
# Plan header ahead of the int4 tiles, as the grouped kernel lays it out: offsets[64] | rows[64] | ntiles | pad[3].
_PLAN_HEADER = 132
# Tokens from which the grouped kernel cuts an expert's last rows into 160/192-row tiles (FINE) instead of
# 128 + 32/64; set by an H200 sweep.
_FINE_TILES_MIN_TOKENS = 2048

Workspace = Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
# One workspace per device, shared by every layer: layers run one at a time.
_WORKSPACES: dict[int, Workspace] = {}


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "sm90_nvfp4_moe_wgmma",
        cuda_files=["gemm/sm90_nvfp4_moe_wgmma.cuh"],
        cuda_wrappers=[
            ("run", "sglang::Sm90Nvfp4Moe::run"),
            ("pack", "sglang::Sm90Nvfp4Moe::pack"),
        ],
        extra_cuda_cflags=["-O3"],
    )


@cache_once
def _grouped_module() -> Module:
    return load_jit(
        "sm90_nvfp4_moe_grouped",
        cuda_files=["gemm/sm90_nvfp4_moe_grouped.cuh"],
        cuda_wrappers=[("run", "sglang::Sm90Nvfp4MoeGrouped::run")],
        extra_cuda_cflags=["-O3"],
    )


def build() -> None:
    _jit_module()
    _grouped_module()


def workspace(device: torch.device) -> Workspace:
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _WORKSPACES:
        # counters: split units + per job 1 input-ready and 16 gate/up-ready; operand rows: route slots + 8 pad/job, x2 GEMMs.
        operand_rows = _LAUNCH_SLOTS + 8 * _MAX_JOBS
        _WORKSPACES[index] = (
            torch.zeros(
                _SPLIT_SLOTS + _MAX_JOBS * 17, dtype=torch.int32, device=device
            ),
            torch.zeros(_SPLIT_SLOTS * HIDDEN, dtype=torch.float32, device=device),
            torch.zeros(2 * operand_rows * HIDDEN, dtype=torch.bfloat16, device=device),
        )
    return _WORKSPACES[index]


# Code bits sit at BF16 mantissa / exponent / sign positions so that after a rotation `word & 0x81C081C0` is
# the BF16 pair code * 2^-126; the kernel spreads the fourth column by one multiply.
_CODE_BITS = (
    ((6, 7, 8, 15), (22, 23, 24, 31)),
    ((9, 10, 11, 18), (25, 26, 27, 2)),
    ((12, 13, 14, 21), (28, 29, 30, 5)),
    ((4, 0, 1, 3), (20, 16, 17, 19)),
)


def _stage_column_order() -> torch.Tensor:
    """Column order in a stage; the kernel gathers activations in the same order (a dot product does not
    depend on a shared permutation of its terms)."""
    position = torch.arange(256)
    step, lane_slot = position >> 4, position & 15
    group, part = step >> 2, step & 3
    pair, within = lane_slot >> 1 & 3, lane_slot & 1 | lane_slot >> 3 << 1
    order = 16 * (4 * pair + part) + 4 * group + within
    assert sorted(order.tolist()) == list(range(256))
    return order


def _permute_stage_columns(codes: torch.Tensor) -> torch.Tensor:
    rows, columns = codes.shape[0], codes.shape[1] * 2
    nibbles = torch.stack((codes & 15, codes >> 4), -1).reshape(
        rows, columns // 256, 256
    )
    nibbles = nibbles.index_select(2, _stage_column_order().to(codes.device))
    nibbles = nibbles.reshape(rows, columns // 2, 2)
    return (nibbles[..., 0] | nibbles[..., 1] << 4).contiguous()


def _gate_up_row_order(rows: int, device: torch.device) -> torch.Tensor:
    half = rows // 2
    channel = torch.arange(half, device=device)
    channel = (channel >> 8) * 256 + _stage_column_order().to(device)[channel & 255]
    return torch.stack((channel.view(-1, 8), channel.view(-1, 8) + half), 1).reshape(-1)


def _scatter_code_bits(codes: torch.Tensor) -> torch.Tensor:
    rows = codes.shape[0]
    nibbles = torch.stack((codes & 15, codes >> 4), -1).reshape(rows, -1)
    n = nibbles.view(rows // 16, 2, 8, 8, 8, 4, 2, 4, 2)
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for column, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for half in range(2):
            code = n[..., h, q, half]
            for bit in range(4):
                word |= (code >> bit & 1) << _CODE_BITS[column][half][bit]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _pack_tile(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Pack B stacked 256-row tiles as 16 stages of 256 columns (the kernel's layout); scale bytes are only moved.
    Every step is per row or per tile, so B tiles at once equal B single-tile calls."""
    tiles = codes.shape[0] // _TILE_ROWS
    words = _scatter_code_bits(_permute_stage_columns(codes))
    w = words.view(tiles, 16, 8, 8, 8, 4, 4)
    w = w.permute(0, 1, 2, 3, 6, 4, 5).contiguous().view(tiles, 16, 256, 32)
    w = w.view(tiles, 4, 4, 16, 4, 4, 32)
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()
    code_bytes = w.view(torch.uint8).view(tiles, 16, 2, 2, 4, 2048)
    code_bytes = code_bytes.permute(0, 1, 2, 4, 3, 5).reshape(tiles, 16, 2, 16384)
    s = scales.view(tiles, 4, 4, 2, 8, 16, 4, 4)
    s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(tiles, 16, 2, 2048)
    return torch.cat([code_bytes, s], dim=3).contiguous().view(-1)


# Tiles packed per call: 16 keeps the transient int64 code tensor near 0.15 GB; per-tile calls were CPU launch-bound.

_PACK_TILES_PER_CALL = 16


def pack_projection(
    codes: torch.Tensor, scales: torch.Tensor, *, gate_up: bool
) -> torch.Tensor:
    """Repack one projection's codes and block scales: same bytes and values, permuted."""
    experts, rows, _ = codes.shape
    tiles_per_expert = rows // _TILE_ROWS
    packed = torch.empty(
        experts * tiles_per_expert * _TILE_BYTES, dtype=torch.uint8, device=codes.device
    )
    if gate_up:
        row_order = _gate_up_row_order(rows, codes.device)
    else:
        row_order = torch.arange(rows, device=codes.device)
    scale_bytes = scales.view(torch.uint8)
    for expert in range(experts):
        for tile in range(0, tiles_per_expert, _PACK_TILES_PER_CALL):
            count = min(_PACK_TILES_PER_CALL, tiles_per_expert - tile)
            selected = row_order[tile * _TILE_ROWS : (tile + count) * _TILE_ROWS]
            start = (expert * tiles_per_expert + tile) * _TILE_BYTES
            packed[start : start + count * _TILE_BYTES].copy_(
                _pack_tile(
                    codes[expert].index_select(0, selected),
                    scale_bytes[expert].index_select(0, selected),
                )
            )
    return packed


def expert_slots_mapped(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    id_map: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    gate_up_scale: torch.Tensor,
    down_scale: torch.Tensor,
    scratch: Workspace,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = x.shape[0]
    out = torch.empty((tokens, TOP_K, HIDDEN), dtype=x.dtype, device=x.device)
    local_ids = torch.empty_like(topk_ids)
    bank = (gate_up, down, gate_up_scale, down_scale, *scratch)
    module = _jit_module()
    if tokens <= _LAUNCH_TOKENS:
        module.run(x, topk_ids, *bank, out, None, id_map, local_ids)
        return out, local_ids
    # `pack` moves the local routes to the front in token order; launches past the last local route find no work.
    slots = tokens * TOP_K
    packed_ids = torch.empty(slots, dtype=torch.int32, device=x.device)
    slot_map = torch.empty(slots, dtype=torch.int32, device=x.device)
    module.pack(topk_ids, id_map, local_ids, packed_ids, slot_map)
    for start in range(0, slots, _LAUNCH_SLOTS):
        stop = min(slots, start + _LAUNCH_SLOTS)
        module.run(
            x,
            packed_ids[start:stop].view(-1, TOP_K),
            *bank,
            out,
            slot_map[start:stop],
            None,
            None,
        )
    return out, local_ids


def expert_rows(
    x: torch.Tensor,
    local_ids: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    gate_up_scale: torch.Tensor,
    down_scale: torch.Tensor,
    *,
    helper: Optional[
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ] = None,
    route_data: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # helper: a one-expert bank (gate_up, down, gate_up_scale, down_scale) served as local id 32 in the same launch.
    tokens = x.shape[0]
    device = x.device
    experts = LOCAL_EXPERTS + (helper is not None)
    from sglang.kernels.ops.gemm.sm90_nvfp4_moe_route import local_expert_positions

    if route_data is None:
        counts, positions = local_expert_positions(local_ids, experts)
    else:
        counts, positions = route_data

    max_rows = tokens * TOP_K + experts * 256
    # Every expert ends in at most two partial tiles (one more pair with the helper): the 64 + 2 spare tiles.
    max_tiles = tokens * TOP_K // 32 + 66
    rows = torch.empty((max_rows, HIDDEN), dtype=x.dtype, device=device)
    intermediate = torch.empty((max_rows, HIDDEN), dtype=x.dtype, device=device)
    slot_rows = torch.empty((tokens, TOP_K), dtype=torch.int32, device=device)
    plan = torch.empty(_PLAN_HEADER + 4 * max_tiles, dtype=torch.int32, device=device)
    progress = torch.zeros(1 + max_tiles, dtype=torch.int32, device=device)
    _grouped_module().run(
        x,
        local_ids,
        positions.view(tokens, TOP_K),
        counts[:experts].contiguous(),
        gate_up,
        down,
        gate_up_scale,
        down_scale,
        *(helper if helper is not None else (gate_up, down, gate_up_scale, down_scale)),
        rows,
        intermediate,
        slot_rows,
        plan,
        progress,
        int(tokens >= _FINE_TILES_MIN_TOKENS),
    )
    return rows, slot_rows
