"""NVFP4 W4A16 routed experts for MuseSpark on Hopper: one persistent RS-wgmma kernel.

Replaces the Marlin path's two grouped GEMMs, SwiGLU and post-expert-norm weighted
sum with a single kernel (``muse_spark/moe_w4a16_wgs.cuh``). The checkpoint's
NVFP4 codes and E4M3 block scales are only permuted (bits and bytes) into the
kernel's layout at load time, never requantized; activations stay BF16.

Layout, per local expert and 256-row unit and 256-wide K stage: four 9216-byte
pieces, one per consumer warpgroup (its 64 rows). A piece holds 8 KB of codes in
``[k16 group (4)][warp (4)][lane (32)][4 words]`` order, each 32-bit word holding the
8 codes of one lane's wgmma A fragment for one k16 step (bits scattered for the
kernel's shift-and-mask decode), then 1 KB of scales ``[group][warp][row g][step][h]``.
Gate and up rows are interleaved in groups of 8, so a fragment's rows g / g + 8
are the gate / up of the same SwiGLU column.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HIDDEN_SIZE = 4096
INTERMEDIATE_SIZE = 4096
TOP_K = 8
MAX_LOCAL_EXPERTS = 32
GROUP_SIZE = 16
# One K stage of a 256-row unit (mirrors UNIT_BYTES in the kernel).
_STAGE_BYTES = 36864
_W13_EXPERT_BYTES = 2 * INTERMEDIATE_SIZE // 256 * 16 * _STAGE_BYTES
_W2_EXPERT_BYTES = HIDDEN_SIZE // 256 * 16 * _STAGE_BYTES

# E4M3 scale bytes each decode handles: the fast decode needs positive normals,
# the exact one also takes zero and subnormals.
_FAST_SCALE_BYTES = (0x08, 0x7E)
_EXACT_SCALE_BYTES = (0x00, 0x7E)


@cache_once
def _jit_module(exact_scales: bool) -> Module:
    args = make_cpp_args(exact_scales)
    return load_jit(
        "muse_spark_moe_w4a16_wgs",
        *args,
        cuda_files=["muse_spark/moe_w4a16_wgs.cuh"],
        cuda_wrappers=[
            ("run", f"MuseSparkMoeW4A16<{args}>::run"),
            ("scratch_bytes", f"MuseSparkMoeW4A16<{args}>::scratch_bytes"),
        ],
    )


_scratch: Dict[torch.device, torch.Tensor] = {}


def _get_scratch(device: torch.device, module: Module) -> torch.Tensor:
    """The kernel's persistent state, one zeroed buffer per device shared by all layers.

    Every launch restores the zeros it relies on and bumps a generation counter, so
    layers and CUDA graphs replaying on one stream can share it. Allocated at weight
    loading, before any graph capture.
    """
    scratch = _scratch.get(device)
    if scratch is None:
        size = module.scratch_bytes()
        scratch = torch.zeros(size, dtype=torch.uint8, device=device)
        _scratch[device] = scratch
    return scratch


@dataclass
class MoeW4A16Bank:
    """One layer's local experts in the kernel's layout."""

    w13: torch.Tensor  # uint8 [E, _W13_EXPERT_BYTES]
    w2: torch.Tensor  # uint8 [E, _W2_EXPERT_BYTES]
    w13_global_scale: torch.Tensor  # fp32 [E], the gate column
    w2_global_scale: torch.Tensor  # fp32 [E]
    local_expert_offset: int
    exact_scales: bool
    scratch: torch.Tensor


def moe_w4a16_wgs_supported(
    device: torch.device,
    *,
    hidden_size: int,
    intermediate_size: int,
    num_local_experts: int,
    top_k: int,
    group_size: int,
    is_gated: bool,
) -> bool:
    """Shapes and device the kernel is built for (H200 / H100: SM90)."""
    return (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device) == (9, 0)
        and hidden_size == HIDDEN_SIZE
        and intermediate_size == INTERMEDIATE_SIZE
        and 1 <= num_local_experts <= MAX_LOCAL_EXPERTS
        and top_k == TOP_K
        and group_size == GROUP_SIZE
        and is_gated
    )


def _scales_within(scales: torch.Tensor, bounds: tuple[int, int]) -> bool:
    b = scales.view(torch.uint8)
    return not bool(((b < bounds[0]) | (b > bounds[1])).any())


def select_scale_decode(*scales: torch.Tensor) -> Optional[bool]:
    """``False`` for the fast decode, ``True`` for the exact one, ``None`` if neither
    represents every scale byte (a negative or NaN scale)."""
    if all(_scales_within(s, _FAST_SCALE_BYTES) for s in scales):
        return False
    if all(_scales_within(s, _EXACT_SCALE_BYTES) for s in scales):
        return True
    return None


def _code_bit_positions() -> list[list[list[int]]]:
    """``pos[reg][half][bit]``: the word bit holding ``bit`` of the code for bf16
    half ``half`` of A-fragment register ``reg``.

    The kernel decodes register r as r0 = w, r1 = w << 4, r2 = rotl(w, 10),
    r3 = w << 6 (rotl(w, 14) for the e1 bits), each masked to the bf16 bits that hold
    an E2M1 value times 2^-126: mantissa 6, exponent 7 and 8, sign 15 (+16 for the
    upper half). So a code bit is stored where the register's shift moves it from.
    """
    pos = [[[0] * 4 for _ in range(2)] for _ in range(4)]
    for reg in range(4):
        for half in range(2):
            for bit, out in enumerate((6, 7, 8, 15)):
                shift = (0, 28, 22, 18 if bit == 2 else 26)[reg]
                pos[reg][half][bit] = (out + 16 * half + shift) % 32
    assert sorted(p for r in pos for h in r for p in h) == list(range(32))
    return pos


_CODE_BIT_POS = _code_bit_positions()


def _pack_expert(codes: torch.Tensor, scales: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """One expert's ``codes`` (uint8 [R0, K/2], two E2M1 per byte, low nibble first)
    and ``scales`` (E4M3 [R0, K/16]), rows taken in ``rows`` order, into the kernel
    layout: uint8 [R/256 units][16 stages][4 warpgroups][8192 codes + 1024 scales]."""
    c = codes.index_select(0, rows)
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1)
    num_rows = nib.shape[0]
    nb, nub = num_rows // 16, num_rows // 256
    # k = 64 c + 16 s + 8 q + 2 t + e within a 512-wide warp slice w; rows = 16-row
    # block, h (row g or g + 8), g. Word (rb, w, c, g, t, s) holds the 8 codes of
    # lane (g, t) for k16 step (w, c, s): registers (h, q) in (0,0) (1,0) (0,1) (1,1).
    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)  # rb, h, g, w, c, s, q, t, e
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)  # rb, w, c, g, t, s, h, q, e
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for reg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for half in range(2):
            code = n[..., h, q, half]
            for bit in range(4):
                word |= ((code >> bit) & 1) << _CODE_BIT_POS[reg][half][bit]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    w = word.view(nb, 8, 8, 8, 4, 4)  # rb, w, c, g, t, s
    w = w.permute(0, 1, 2, 5, 3, 4).reshape(nb, 256, 32)  # rb, k16 step, lane
    w = w.view(nub, 4, 4, 16, 4, 4, 32)  # unit, warpgroup, warp, stage, group, step, lane
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()  # unit, stage, warpgroup, group, warp, lane, step
    code_bytes = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = scales.view(torch.uint8).index_select(0, rows)
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)  # unit, warpgroup, warp, h, g, stage, group, step
    s = s.permute(0, 5, 1, 6, 2, 4, 7, 3).reshape(nub, 16, 4, 1024)
    return torch.cat([code_bytes, s], dim=3).view(-1)


def pack_moe_w4a16_bank(
    *,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_scale_2: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_scale_2: torch.Tensor,
    local_expert_offset: int,
) -> Optional[MoeW4A16Bank]:
    """Repack one layer's local NVFP4 experts (checkpoint layout: ``w13`` [E, 2I, H/2]
    with gate rows first, ``w2`` [E, H, I/2], E4M3 block scales per 16 weights).

    Returns ``None`` if some block scale is out of the kernel's range; the caller then
    keeps the Marlin path for this layer.
    """
    exact_scales = select_scale_decode(w13_scale, w2_scale)
    if exact_scales is None:
        return None
    num_experts = w13.shape[0]
    device = w13.device
    # Gate and up rows interleaved in groups of 8 (the mma row-group size).
    group = torch.arange(INTERMEDIATE_SIZE // 8, device=device)[:, None] * 8
    g = torch.arange(8, device=device)[None, :]
    rows_13 = torch.stack((group + g, INTERMEDIATE_SIZE + group + g), 1).reshape(-1)
    rows_2 = torch.arange(HIDDEN_SIZE, device=device)
    packed_13 = torch.empty(num_experts, _W13_EXPERT_BYTES, dtype=torch.uint8, device=device)
    packed_2 = torch.empty(num_experts, _W2_EXPERT_BYTES, dtype=torch.uint8, device=device)
    for e in range(num_experts):
        packed_13[e] = _pack_expert(w13[e], w13_scale[e], rows_13)
        packed_2[e] = _pack_expert(w2[e], w2_scale[e], rows_2)
    # Marlin carries one global scale per expert for gate and up; like it, take the
    # gate column (the post-expert norm cancels the resulting constant gain of up).
    if w13_scale_2.dim() == 2:
        w13_scale_2 = w13_scale_2[:, 0]
    module = _jit_module(exact_scales)  # compiled at load, not under graph capture
    return MoeW4A16Bank(
        w13=packed_13,
        w2=packed_2,
        w13_global_scale=w13_scale_2.to(torch.float32).contiguous(),
        w2_global_scale=w2_scale_2.to(torch.float32).contiguous(),
        local_expert_offset=local_expert_offset,
        exact_scales=exact_scales,
        scratch=_get_scratch(device, module),
    )


def moe_w4a16_wgs(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    bank: MoeW4A16Bank,
    norm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """This rank's experts plus the weight-first post-expert norm and top-k sum.

    ``topk_ids`` holds global expert ids; ids of other ranks' experts and -1 are
    skipped. ``norm_weight`` is the norm's effective BF16 weight. Returns the BF16
    [M, H] partial that the MoE all-reduce sums across ranks, bitwise repeatable for
    given inputs.
    """
    x = hidden_states.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    if ids.data_ptr() % 16:  # the routing loads ids 16 bytes at a time
        ids = ids.clone()
    weights = topk_weights.to(torch.float32).contiguous()
    out = torch.empty_like(x)
    _jit_module(bank.exact_scales).run(
        x,
        ids,
        weights,
        bank.w13,
        bank.w13_global_scale,
        bank.w2,
        bank.w2_global_scale,
        norm_weight,
        bank.scratch,
        out,
        bank.local_expert_offset,
        eps,
    )
    return out
