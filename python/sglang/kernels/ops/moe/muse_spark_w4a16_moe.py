"""Muse Spark routed experts on SM90: NVFP4 weights, BF16 activations, one persistent JIT kernel.

The kernel (``kernels/jit/csrc/moe/muse_spark_w4a16_moe.cuh``) is adapted from the Open Kernel
Challenge 2026 ``muse_moe_w4a16`` kernel by team alygg77
(https://github.com/alygg77/okc-muse-spark-kernels, commit 6cae49a), built on vjeux's kernels
(https://github.com/vjeux/okc-2026, commit f35a41e). Copyright 2026 alygg77; portions Copyright vjeux.
Its streaming build follows gauravjain14's ``muse_moe_w4a16`` kernel
(https://github.com/gauravjain14/muse-okc-submissions). Licensed under the Apache License, Version 2.0.
The weight packing below follows alygg77's file.

One EP rank's routed experts (GEMM1, SwiGLU, GEMM2, weight-first post-expert RMSNorm, top-k
weighted sum) with Marlin W4A16 math (exact BF16 dequant, FP32 scale and accumulation; GEMM outputs
stay FP32 up to the norm), deterministic. Width and intermediate 4096, top-8, <= 32 local experts.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import msgspec
import torch

from sglang.kernels.jit.utils import cache_once, cuda_stubs_dir, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HIDDEN = 4096
TOP_K = 8
MAX_LOCAL_EXPERTS = 32
# Tokens per launch the workspace (inter / ybuf / norm statistics) is sized for.
MAX_TOKENS_PER_LAUNCH = 384
_ROUTES_PER_LAUNCH = MAX_TOKENS_PER_LAUNCH * TOP_K
# Unit = 16 weight rows x K: 16 k-stage pieces of 256 K, each 2 KB of codes + 256 B of e4m3 block
# scales (192 B as 6-bit offsets, see _compact_scales).
_STAGES = HIDDEN // 256
_PIECE_CODES = 16 * 256 // 2
_PIECE_SCALES = 16 * 256 // 16
_PACK_BLOCKS = 32  # 16-row blocks packed per step (~40 MB of int64 temporaries)
# 6-bit block scales: every byte of a layer is in [offset, offset + 63]
COMPACT_SCALE_SPAN = 64
_COMPACT_PIECE_SCALES = _PIECE_SCALES * 6 // 8
# per route: one sum-of-squares slot per 16-row down block (fixed summation order)
_SS_SLOTS = HIDDEN // 16
_WS_INTS = 8 + 1024
_WS_FLOATS = _ROUTES_PER_LAUNCH * _SS_SLOTS + _ROUTES_PER_LAUNCH * HIDDEN
_WS_BF16 = _ROUTES_PER_LAUNCH * HIDDEN

# Builds picked by token count (gauravjain14's configs): FT_T tokens of one expert x 128 (SRB=1) or 256 rows.
_BUILDS: dict[str, tuple[int, tuple[str, ...]]] = {
    "s8": (8, ("FT_T=8", "SRB=1")),
    "s16": (16, ("FT_T=16", "SRB=1")),
    "s32": (256, ("FT_T=32", "SRB=2")),
    "s64": (1 << 62, ("FT_T=64", "SRB=2")),
}


@cache_once
def _jit_muse_spark_w4a16_moe_module(
    build: str, exact_scale_decode: bool, compact_scales: bool
) -> Module:
    _, knobs = _BUILDS[build]
    defines = [f"-DW4A16_{k}" for k in knobs]
    if exact_scale_decode:
        defines.append("-DW4A16_PRMTSC=1")
    if compact_scales:
        defines.append("-DW4A16_SC6=1")
    return load_jit(
        "muse_spark_w4a16_moe",
        build,
        "prmt" if exact_scale_decode else "lut",
        *(("sc6",) if compact_scales else ()),
        cuda_files=["moe/muse_spark_w4a16_moe.cuh"],
        cuda_wrappers=[("run", "MuseSparkW4A16Moe::run")],
        extra_cuda_cflags=defines,
        extra_ldflags=[f"-L{cuda_stubs_dir()}", "-lcuda"],
    )


def _pick_build(num_tokens: int) -> str:
    for name, (max_m, _) in _BUILDS.items():
        if num_tokens <= max_m:
            return name
    return "s64"


# --- packing
# A 32-bit word: 8 e2m1 codes of one lane's mma.sync A fragment for one k16 step; register R (0..3)
# is (row half h, k pair j0) = (0,0) (1,0) (0,2) (1,2), i.e. rows g / g+8, k = 4s + j0 (+1 for the
# upper bf16), its code bits (m, e0, e1, s) placed where the kernel's 7-op decode rotates them from.
_REG_HJ = ((0, 0), (1, 0), (0, 2), (1, 2))


def _code_bit_positions() -> dict[tuple[int, int, int], int]:
    pos = {}
    for reg in range(4):
        for up in range(2):
            out_bits = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}
            for b, o in out_bits.items():
                # register R reads source bit (o + d) mod 32: r0 as stored, r1 = word << 4, r2 = rotl 10,
                # r3 = word << 6 except the e1 bits (output 8 / 24), which come from rotl 14
                d = (0, 28, 22, 18 if b == 2 else 26)[reg]
                pos[(reg, up, b)] = (o + d) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_POS = _code_bit_positions()


def _pack_codes(codes: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """codes uint8 [R, K/2] (two e2m1 codes per byte, low nibble first) of one expert, taken in `rows`
    order -> int32 words [16-row block][k slice w 8][64-k chunk c 8][g 8][t 4][k16 step s 4]."""
    c = codes.index_select(0, rows)
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1)
    nb = c.shape[0] // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 4, 4)  # rb, h, g, w, c, t, s, j
    n = n.permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)  # rb, w, c, g, t, s, h, j
    word = torch.zeros(n.shape[:-2], dtype=torch.int64, device=codes.device)
    for reg, (h, j0) in enumerate(_REG_HJ):
        for up in range(2):
            code = n[..., h, j0 + up]
            for b in range(4):
                word |= ((code >> b) & 1) << _POS[(reg, up, b)]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _pack_scales(sf: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """e4m3 [R, K/16] -> bytes [16-row block][w 8][half 2][g 8][t 4][chunk-in-half 4][h 2]. A k-stage of
    256 K is (w, half): its scales are one contiguous 256 B piece per block, for the fat stream."""
    s = sf.view(torch.uint8).index_select(0, rows)
    nb = s.shape[0] // 16
    s = s.view(
        nb, 2, 8, 8, 2, 4, 4
    )  # rb, h, g, w, half, chunk, t   (K group = 32 w + 4 (4 half + chunk) + t)
    s = s.permute(0, 3, 4, 2, 6, 5, 1)  # rb, w, half, g, t, chunk, h
    return s.contiguous().view(-1)


def _compact_scales(scales: torch.Tensor, offset: int) -> torch.Tensor:
    """Pieces' scale bytes [..., 256] (lane l: bytes 8 l .. 8 l + 7) -> 6-bit offsets [..., 192]:
    128 B of low nibbles (lane l: 4 B, byte k = v[k] & 15 | (v[k + 4] & 15) << 4), then 64 B of high
    bits (lane l: 2 B, nibble k = v[k] >> 4 | (v[k + 4] >> 4) << 2); muse_spark_w4a16_scales.cuh."""
    v = (scales.view(*scales.shape[:-1], 32, 2, 4).to(torch.int32) - offset)
    lo = (v[..., 0, :] & 15) | ((v[..., 1, :] & 15) << 4)
    nib = (v[..., 0, :] >> 4) | ((v[..., 1, :] >> 4) << 2)
    hi = nib[..., 0::2] | (nib[..., 1::2] << 4)
    flat = scales.shape[:-1]
    return torch.cat(
        (lo.to(torch.uint8).reshape(*flat, 128), hi.to(torch.uint8).reshape(*flat, 64)), -1
    )


def _pack_units(
    codes: torch.Tensor,
    sf: torch.Tensor,
    rows: torch.Tensor,
    out: torch.Tensor,
    scale_offset: Optional[int],
) -> None:
    """One expert's units into uint8 `out` (16 pieces per 16-row block, stage = 2 w + half)."""
    nblk = rows.numel() // 16
    pieces = out.view(nblk, _STAGES, -1)
    # A few blocks at a time: whole-expert int64 temporaries (~1 GB) fragment the allocator.
    for b0 in range(0, nblk, _PACK_BLOCKS):
        b1 = min(nblk, b0 + _PACK_BLOCKS)
        sub = rows[16 * b0 : 16 * b1]
        words = _pack_codes(codes, sub).view(torch.uint8).view(b1 - b0, _STAGES, _PIECE_CODES)
        scales = _pack_scales(sf, sub).view(b1 - b0, _STAGES, _PIECE_SCALES)
        if scale_offset is not None:
            scales = _compact_scales(scales, scale_offset)
        pieces[b0:b1, :, :_PIECE_CODES].copy_(words)
        pieces[b0:b1, :, _PIECE_CODES:].copy_(scales)


def scale_byte_range(*sfs: torch.Tensor) -> tuple[int, int]:
    """(min, max) of the e4m3 block scale bytes of these tensors."""
    lo = min(int(sf.view(torch.uint8).min()) for sf in sfs)
    hi = max(int(sf.view(torch.uint8).max()) for sf in sfs)
    return lo, hi


def _scale_lut(device: torch.device) -> torch.Tensor:
    """e4m3 byte -> its value * 2^64 as bf16, duplicated into both halves of an int32."""
    v = (
        torch.arange(256, dtype=torch.int32, device=device)
        .to(torch.uint8)
        .view(torch.float8_e4m3fn)
    )
    lut = (v.float() * 2.0**64).to(torch.bfloat16).view(torch.int16).to(
        torch.int32
    ) & 0xFFFF
    return (lut | (lut << 16)).contiguous()


class MuseSparkW4A16MoeWeights(msgspec.Struct, frozen=True):
    """Packed expert weights of one layer (one copy, the checkpoint's size) and their scales."""

    w13: torch.Tensor  # uint8 [E, 2 * HIDDEN / 16 units]
    w2: torch.Tensor  # uint8 [E, HIDDEN / 16 units]
    w13_scale_2: torch.Tensor  # fp32 [E]
    w2_scale_2: torch.Tensor  # fp32 [E]
    scale_lut: torch.Tensor  # int32 [256]
    exact_scale_decode: bool
    local_expert_offset: int
    # 6-bit block scales stored as byte - scale_offset; None: the e4m3 bytes as is
    scale_offset: Optional[int] = None


def pack_muse_spark_w4a16_moe_weights(
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_scale_2: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_scale_2: torch.Tensor,
    local_expert_offset: int,
    scale_offset: Optional[int] = None,
) -> MuseSparkW4A16MoeWeights:
    """Repack NVFP4 experts (bit / byte permutations only): w13 uint8 [E, 2 * 4096, 2048] (gate
    rows, then up), w2 [E, 4096, 2048], *_scale e4m3 [E, N, 256], *_scale_2 fp32 [E]."""
    num_experts, n13, half_k = w13.shape
    assert n13 == 2 * HIDDEN and half_k == HIDDEN // 2, w13.shape
    assert tuple(w2.shape) == (num_experts, HIDDEN, HIDDEN // 2), w2.shape
    assert w13_scale.dtype == w2_scale.dtype == torch.float8_e4m3fn
    assert num_experts <= MAX_LOCAL_EXPERTS, num_experts
    lo, hi = scale_byte_range(w13_scale, w2_scale)
    span_ok = scale_offset is None or scale_offset <= lo and hi < scale_offset + COMPACT_SCALE_SPAN
    assert span_ok, (lo, hi)
    piece_bytes = _PIECE_CODES + (
        _COMPACT_PIECE_SCALES if scale_offset is not None else _PIECE_SCALES
    )
    device = w13.device
    # GEMM1 rows: 8 gate then the matching 8 up rows per 16-row block (SwiGLU in the epilogue)
    rb = torch.arange(HIDDEN // 8, device=device)
    g = torch.arange(8, device=device)
    rows13 = torch.stack(
        (8 * rb[:, None] + g[None, :], HIDDEN + 8 * rb[:, None] + g[None, :]), 1
    ).reshape(-1)
    rows2 = torch.arange(HIDDEN, device=device)
    p13, p2 = (
        torch.empty((num_experts, n // 16 * _STAGES * piece_bytes), dtype=torch.uint8, device=device)
        for n in (2 * HIDDEN, HIDDEN)
    )
    for e in range(num_experts):
        _pack_units(w13[e], w13_scale[e], rows13, p13[e], scale_offset)
        _pack_units(w2[e], w2_scale[e], rows2, p2[e], scale_offset)
    return MuseSparkW4A16MoeWeights(
        w13=p13,
        w2=p2,
        w13_scale_2=w13_scale_2.to(torch.float32).contiguous(),
        w2_scale_2=w2_scale_2.to(torch.float32).contiguous(),
        scale_lut=_scale_lut(device),
        # the byte-permute scale decode is exact for positive normal e4m3 bytes 0x08..0x7E only
        exact_scale_decode=0x08 <= lo and hi <= 0x7E,
        local_expert_offset=int(local_expert_offset),
        scale_offset=scale_offset,
    )


# --- large batches (prefill)
_GROUPED_TILE_ROWS = 128  # mirrors kTileRows in muse_spark_w4a16_grouped.cuh


@cache_once
def _jit_muse_spark_w4a16_grouped_module(compact_scales: bool) -> Module:
    return load_jit(
        "muse_spark_w4a16_grouped",
        *(("sc6",) if compact_scales else ()),
        cuda_files=["moe/muse_spark_w4a16_grouped.cuh"],
        cuda_wrappers=[
            ("gather", "MuseSparkW4A16Grouped::gather"),
            ("gemm", "MuseSparkW4A16Grouped::gemm"),
        ],
        extra_dependencies=["cutlass"],
        extra_cuda_cflags=["--expt-relaxed-constexpr"]
        + (["-DW4A16_SC6=1"] if compact_scales else []),
    )


def muse_spark_w4a16_grouped_experts(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    weights: MuseSparkW4A16MoeWeights,
    num_local: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Large batches: expert outputs of every local route, before the post-expert norm.

    Routes sorted by local expert (8-row blocks), gathered once; grouped wgmma GEMMs decode the
    weights in registers. GEMM1 stores bf16(silu(gate) * up) of BF16-rounded, FP32-scaled gate /
    up; GEMM2 bf16(global scale * acc). Returns bf16 ``[R, 4096]`` rows, the int32 ``[M, top_k]``
    row of each local route and the local expert ids (-1 elsewhere).
    """
    from sglang.kernels.ops.moe.moe_align_local_experts import moe_align_local_experts

    top_k = topk_ids.shape[1]
    local_ids, sorted_ids, block_experts, num_rows = moe_align_local_experts(
        topk_ids,
        8,
        expert_offset=weights.local_expert_offset,
        num_local_experts=num_local,
    )
    rows = 8 * block_experts.numel()
    device = hidden_states.device
    # gathered tokens, later the down outputs; the intermediate
    xt = torch.empty((rows * HIDDEN,), dtype=torch.bfloat16, device=device)
    inter = torch.empty_like(xt)
    tiles = torch.empty(
        (4 * (2 + rows // _GROUPED_TILE_ROWS + num_local),),
        dtype=torch.int32,
        device=device,
    )
    slot_rows = torch.empty((topk_ids.numel(),), dtype=torch.int32, device=device)
    offset = weights.scale_offset
    module = _jit_muse_spark_w4a16_grouped_module(offset is not None)
    module.gather(
        hidden_states, sorted_ids, block_experts, num_rows, xt, slot_rows, tiles, top_k, num_local
    )
    sc = -1 if offset is None else offset
    module.gemm(weights.w13, weights.w13_scale_2, weights.scale_lut, xt, inter, tiles, True, sc)
    module.gemm(weights.w2, weights.w2_scale_2, weights.scale_lut, inter, xt, tiles, False, sc)
    return xt.view(rows, HIDDEN), slot_rows.view(-1, top_k), local_ids


# --- workspace
_WORKSPACES: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def muse_spark_w4a16_moe_workspace(device: torch.device):
    """Per-device workspace (~79 MB) shared by every layer; its zero-initialized grid-barrier and
    launch counters need stream-ordered launches."""
    index = torch.device(device).index
    ws = _WORKSPACES.get(index)
    if ws is None:
        dev = torch.device("cuda", index)
        ws = (
            torch.zeros(_WS_INTS, dtype=torch.int32, device=dev),
            torch.zeros(_WS_FLOATS, dtype=torch.float32, device=dev),
            torch.zeros(_WS_BF16, dtype=torch.bfloat16, device=dev),
        )
        _WORKSPACES[index] = ws
    return ws


def prepare_muse_spark_w4a16_moe(weights: MuseSparkW4A16MoeWeights) -> None:
    """Compile every build for these weights and allocate the workspace (call before graph capture)."""
    muse_spark_w4a16_moe_workspace(weights.w13.device)
    compact = weights.scale_offset is not None
    for build in _BUILDS:
        _jit_muse_spark_w4a16_moe_module(build, weights.exact_scale_decode, compact)
    _jit_muse_spark_w4a16_grouped_module(compact)


def muse_spark_w4a16_moe(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    weights: MuseSparkW4A16MoeWeights,
    norm_weight: torch.Tensor,
    eps: float,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sum over local slots of w * rms_norm(expert(x) * norm_weight): x bf16 [M, 4096], topk_ids
    int32 [M, 8] global (non-local skipped), fp32 weights; rows without a local route are zero."""
    num_tokens = hidden_states.shape[0]
    out = torch.empty(
        (num_tokens, HIDDEN), dtype=torch.bfloat16, device=hidden_states.device
    ) if out is None else out
    if num_tokens == 0:
        return out
    module = _jit_muse_spark_w4a16_moe_module(
        _pick_build(num_tokens),
        weights.exact_scale_decode,
        weights.scale_offset is not None,
    )
    ws = muse_spark_w4a16_moe_workspace(hidden_states.device)
    sc = -1 if weights.scale_offset is None else weights.scale_offset
    for m0 in range(0, num_tokens, MAX_TOKENS_PER_LAUNCH):
        m = slice(m0, m0 + MAX_TOKENS_PER_LAUNCH)
        module.run(
            weights.w13, weights.w2, weights.w13_scale_2, weights.w2_scale_2, weights.scale_lut,
            norm_weight, *ws, hidden_states[m], topk_ids[m], topk_weights[m], out[m],
            weights.local_expert_offset, sc, eps,
        )  # fmt: skip
    return out


# --- BF16 weights
@cache_once
def _jit_muse_spark_bf16_moe_module() -> Module:
    return load_jit(
        "muse_spark_w4a16_moe",
        "bf16",
        cuda_files=["moe/muse_spark_w4a16_moe.cuh"],
        cuda_wrappers=[("run", "MuseSparkW4A16Moe::run")],
        extra_cuda_cflags=["-DW4A16_FT_T=64", "-DW4A16_SRB=2", "-DW4A16_BF16W=1"],
        extra_ldflags=[f"-L{cuda_stubs_dir()}", "-lcuda"],
    )


def muse_spark_bf16_moe_supported(experts, post_expert_norm) -> bool:
    """Whether MuseSpark1xBf16Experts fit the BF16-weight build; if so, build it before graph capture."""
    norm_weight, _, weight_first = experts._finalize_norm_params(post_expert_norm)
    w13, w2 = experts.gate_up_proj, experts.down_proj
    if not (
        torch.cuda.get_device_capability(w13.device) == (9, 0)
        and w13.shape[1:] + w2.shape[1:] == (2 * HIDDEN, HIDDEN, HIDDEN, HIDDEN)
        and experts.top_k == TOP_K
        and w13.shape[0] <= MAX_LOCAL_EXPERTS
        and norm_weight is not None
        and weight_first
    ):
        return False
    _jit_muse_spark_bf16_moe_module()
    muse_spark_w4a16_moe_workspace(w13.device)
    # unit global scales, unused scale LUT
    experts.fused_scales = (w13.new_ones(w13.shape[0], dtype=torch.float32), w13.new_zeros(256, dtype=torch.int32))
    return True


def muse_spark_bf16_moe(x, topk_ids, topk_weights, experts, post_expert_norm) -> torch.Tensor:
    """muse_spark_w4a16_moe on MuseSpark1xBf16Experts' bf16 [E, gate | up, K] / [E, N, K] weights,
    <= MAX_TOKENS_PER_LAUNCH tokens; GEMM outputs round to bf16 where Triton stores them."""
    norm_weight, eps, _ = experts._finalize_norm_params(post_expert_norm)
    w13, w2 = (w.view(torch.uint8).flatten(1) for w in (experts.gate_up_proj, experts.down_proj))
    unit, lut = experts.fused_scales
    out = torch.empty_like(x)
    _jit_muse_spark_bf16_moe_module().run(
        w13, w2, unit, unit, lut, norm_weight,
        *muse_spark_w4a16_moe_workspace(x.device), x.contiguous(), topk_ids.to(torch.int32).contiguous(),
        topk_weights.to(torch.float32).contiguous(), out, experts.local_expert_offset, -1, eps,
    )  # fmt: skip
    return out
