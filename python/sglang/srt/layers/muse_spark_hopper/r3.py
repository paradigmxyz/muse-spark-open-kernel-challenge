"""Routed experts of prefill-sized calls on R3 (csrc/r3.cu), and the expert bank R3 and moe_v3 share.

The bank, per layer: w13 [E][2I / 128][32][4][2][1152] and w2 [E][H / 128][32][4][2][1152] bytes. A 16-row tile of
one 64-wide k group is 576 bytes: the E2M1 codes as mma A fragments (layout 1), then its 16 x 4 E4M3 block scales;
tiles are paired (w13: gate i with up i; w2: 2j with 2j + 1), 4 pairs x 2 k groups a stage. The tensor scales are
BF16 as Marlin keeps them, the gate's for both halves of w13 (the post-expert norm cancels the up half's gain).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch

WIDTH = 4096  # hidden and intermediate size of Muse Spark's experts
MAX_LOCAL_EXPERTS = 64  # a rank's experts the routing tables hold (EP4 or wider)
SO = 3  # the bank order the kernels read: moe_v3's stages as two 4-record boxes
# r3_route's grid covers at most this many routes; larger calls (never from chunked prefill) run in pieces
MAX_ROUTES = 1024 * 2048
# From here the main kernel also takes its 65-96-row tiles on a 96-wide path (r3_gemm's light | 4)
N96_MIN_TOKENS = 640
# Up to here the work items go longest first, so the last wave is short
LPT_MAX_TOKENS = 4096
# From here K2 runs as a chain (r3_gemm_w2), with the same sums bit for bit
WIDE_MIN_TOKENS = 1025

# Bit positions (sign, e1, e0, m) of register r's low / high element in a lane's word, r = h + 2 kh (layout 1).
_POS1 = [
    [(9, 2, 1, 0), (25, 18, 17, 16)],
    [(3, 28, 27, 26), (19, 12, 11, 10)],
    [(13, 6, 5, 4), (29, 22, 21, 20)],
    [(15, 8, 7, 30), (31, 24, 23, 14)],
]
_SHIFTS1 = torch.tensor(
    [
        [
            [[_POS1[h + 2 * kh][p][3 - b] for b in range(4)] for p in range(2)]
            for kh in range(2)
        ]
        for h in range(2)
    ],
    dtype=torch.int64,
)


def scales_ok(sf: torch.Tensor) -> bool:
    """The kernels decode the E4M3 block scales as positive normals, or zero (pack_bank zeroes such a block's codes:
    the block is zero either way)."""
    b = sf.view(torch.uint8)
    return bool(((b & 0x80) == 0).all() and (((b & 0x78) != 0) | (b == 0)).all())


def _zero_blocks(packed: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """packed [n, k / 2] with the codes of each zero-scale 16-element block set to 0 (copied only if there is one)."""
    zero = sf.view(torch.uint8) == 0
    if not bool(zero.any()):
        return packed
    out = packed.clone()
    out.view(zero.shape[0], zero.shape[1], 8)[zero] = 0
    return out


def _pack_codes(packed: torch.Tensor) -> torch.Tensor:
    """uint8 [n, k / 2] E2M1 codes (even k in the low nibble) -> int32 [n / 16, k / 64, 32 lanes, 4 registers]."""
    codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).flatten(-2)
    n, k = codes.shape
    v = (
        codes.to(torch.int64)
        .view(n // 16, 2, 8, k // 16, 2, 4, 2)
        .permute(0, 3, 2, 5, 1, 4, 6)
    )
    shift = _SHIFTS1.to(v.device)
    words = torch.zeros(v.shape[:4], dtype=torch.int64, device=v.device)
    for b in range(4):
        words += (((v >> b) & 1) << shift[..., b]).sum(dim=(-3, -2, -1))
    words = words.view(n // 16, k // 64, 4, 32).permute(0, 1, 3, 2)
    return words.bitwise_and(0xFFFFFFFF).to(torch.int32).contiguous()


def _pack_tiles(packed: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """One matrix [n, k] -> its tiles [n / 16][k / 64][576]: the codes, then the scales [g][k16 step][rows g, g + 8]."""
    words = _pack_codes(packed).view(torch.uint8).flatten(-2)
    n, kb = sf.shape
    b = sf.view(torch.uint8).view(n // 16, 2, 8, kb // 4, 4)
    scales = b.permute(0, 3, 2, 1, 4).contiguous().view(n // 16, kb // 4, 64)
    return torch.cat((words, scales), dim=-1)


def _stage_view(t: torch.Tensor) -> torch.Tensor:
    """One expert's [pairs][kg][2][576] -> [pairs / 4][kg / 2][4][2][1152] (a view): 4 pairs x 2 k groups a stage."""
    pairs, kg = t.shape[:2]
    return t.reshape(pairs // 4, 4, kg // 2, 2, 1152).permute(0, 2, 1, 3, 4)


def bf16_scale(gs: torch.Tensor) -> torch.Tensor:
    """A tensor scale as Marlin keeps it (BF16), back in FP32."""
    return gs.float().to(torch.bfloat16).float()


def supported(
    gate_up: torch.Tensor,
    gate_up_sf: torch.Tensor,
    down: torch.Tensor,
    down_sf: torch.Tensor,
) -> bool:
    """On the GPU, with the kernels' shapes and block scales they decode (a host sync, at load)."""
    e = gate_up.shape[0]
    shapes = (
        gate_up.shape == (e, 2 * WIDTH, WIDTH // 2)
        and down.shape == (e, WIDTH, WIDTH // 2)
        and gate_up_sf.shape == (e, 2 * WIDTH, WIDTH // 16)
        and down_sf.shape == (e, WIDTH, WIDTH // 16)
        and gate_up.dtype == torch.uint8
        and down.dtype == torch.uint8
        and 0 < e <= MAX_LOCAL_EXPERTS
    )
    return gate_up.is_cuda and shapes and scales_ok(gate_up_sf) and scales_ok(down_sf)


def pack_bank(
    gate_up: torch.Tensor,
    gate_up_sf: torch.Tensor,
    gate_up_gs: torch.Tensor,
    down: torch.Tensor,
    down_sf: torch.Tensor,
    down_gs: torch.Tensor,
) -> Dict[str, Any]:
    """One layer's checkpoint experts -> the bank, packed expert by expert (the temporaries stay at one expert's)."""
    n_exp, dev = gate_up.shape[0], gate_up.device
    w13 = w2 = None
    for e in range(n_exp):
        t = _pack_tiles(_zero_blocks(gate_up[e], gate_up_sf[e]), gate_up_sf[e])
        half = t.shape[0] // 2
        t = _stage_view(
            torch.stack((t[:half], t[half:]), dim=2)
        )  # (gate tile i, up tile i)
        if w13 is None:
            w13 = torch.empty((n_exp,) + tuple(t.shape), dtype=torch.uint8, device=dev)
        w13[e].copy_(t)
        t = _pack_tiles(_zero_blocks(down[e], down_sf[e]), down_sf[e])
        t = _stage_view(
            t.view(t.shape[0] // 2, 2, t.shape[1], t.shape[2]).transpose(1, 2)
        )  # (tile 2j, tile 2j + 1)
        if w2 is None:
            w2 = torch.empty((n_exp,) + tuple(t.shape), dtype=torch.uint8, device=dev)
        w2[e].copy_(t)
        del t
    gs1 = (
        gate_up_gs[:, 0] if gate_up_gs.dim() == 2 else gate_up_gs
    )  # Marlin's gate column
    return {
        "w13": w13,
        "w2": w2,
        "gs1": bf16_scale(gs1).contiguous(),
        "gs2": bf16_scale(down_gs).contiguous(),
        "n_exp": n_exp,
        "none_i32": torch.empty((0,), dtype=torch.int32, device=dev),
        "none_bf16": torch.empty((0,), dtype=torch.bfloat16, device=dev),
        "ctas": torch.cuda.get_device_properties(dev).multi_processor_count,
    }


def gemm_light(tokens: int) -> int:
    """r3_gemm's light argument for both GEMMs: 2, mlight2 runs the light list, | 4 with the 96-wide main path."""
    return 6 if tokens >= N96_MIN_TOKENS else 2


def fused_norm(
    pre_expert_norm: Any, h: torch.Tensor
) -> Optional[Tuple[torch.Tensor, float]]:
    """(weight, eps) if r3_gather can apply this pre-expert norm itself, else None: exactly MuseSpark1xRMSNorm's math
    (its subclasses change it) with a BF16 weight."""
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNorm

    if type(pre_expert_norm) is not MuseSpark1xRMSNorm or h.dtype != torch.bfloat16:
        return None
    w = pre_expert_norm.effective_weight()
    if (
        w is None
        or w.dtype != torch.bfloat16
        or w.numel() != h.shape[-1]
        or w.device != h.device
    ):
        return None
    return w.contiguous(), float(pre_expert_norm.eps)


def expert_outputs(
    ext: Any,
    bank: Dict[str, Any],
    h: torch.Tensor,
    local_ids: torch.Tensor,
    norm: Optional[Tuple[torch.Tensor, float]] = None,
) -> torch.Tensor:
    """h [T, H] (pre-expert-normed, or normed here by `norm`), local_ids [T, top_k] -> y [T, top_k, H] in stock's slot
    layout; other ranks' slots (-1) are left unwritten: stock's combine skips them."""
    tokens, d = h.shape
    top_k = local_ids.shape[1]
    step = MAX_ROUTES // top_k
    if tokens > step:  # (each token's outputs depend on its own row only)
        parts = [
            expert_outputs(ext, bank, h[i : i + step], local_ids[i : i + step], norm)
            for i in range(0, tokens, step)
        ]
        return torch.cat(parts)
    n_exp = bank["n_exp"]
    dev = h.device
    routes = tokens * top_k
    ids = local_ids.reshape(-1).to(torch.int32).contiguous()
    offs = torch.empty((n_exp,), dtype=torch.int32, device=dev)
    order = torch.empty((routes,), dtype=torch.int32, device=dev)
    inv = torch.empty((routes,), dtype=torch.int32, device=dev)
    tiles = (routes + 127) // 128 + n_exp
    items1 = torch.empty((tiles * 32 * 4,), dtype=torch.int32, device=dev)
    items2 = torch.empty((tiles * 16 * 4,), dtype=torch.int32, device=dev)
    light1 = torch.empty(
        (n_exp * 32 * 4,), dtype=torch.int32, device=dev
    )  # (at most one light tile an expert)
    light2 = torch.empty((n_exp * 16 * 4,), dtype=torch.int32, device=dev)
    meta = torch.empty((18,), dtype=torch.int32, device=dev)
    x = torch.empty(
        (routes + 1, d), dtype=torch.bfloat16, device=dev
    )  # (TMA boxes may read one row past the end)
    lpt = tokens <= LPT_MAX_TOKENS
    light = gemm_light(tokens)
    wide = tokens >= WIDE_MIN_TOKENS
    wl2 = (
        torch.empty_like(items2) if wide else None
    )  # (K2's whole 256-row tiles, on their own list)
    if wide:
        ext.r3_route_w2(
            ids, offs, order, inv, items1, items2, light1, light2, wl2, meta, lpt
        )
    else:
        ext.r3_route(ids, offs, order, inv, items1, items2, light1, light2, meta, lpt)
    # (r3_route's programmatic dependent: right after it, on the same stream)
    ext.r3_gather(
        h.contiguous(), order, offs, x, top_k, *(norm or (bank["none_bf16"], 0.0))
    )
    inter = torch.empty_like(x)
    ext.r3_gemm(
        x,
        bank["w13"],
        bank["gs1"],
        bank["none_bf16"],
        inter,
        bank["none_i32"],
        items1,
        light1,
        meta,
        True,
        bank["ctas"],
        SO,
        light,
    )
    y = torch.empty((routes, d), dtype=torch.bfloat16, device=dev)
    if wide:
        ext.r3_gemm_w2(
            inter,
            bank["w2"],
            bank["gs2"],
            bank["none_bf16"],
            y,
            order,
            items2,
            light2,
            wl2,
            meta,
            bank["ctas"],
            SO,
        )
    else:
        ext.r3_gemm(
            inter,
            bank["w2"],
            bank["gs2"],
            bank["none_bf16"],
            y,
            order,
            items2,
            light2,
            meta,
            False,
            bank["ctas"],
            SO,
            light,
        )
    return y.view(tokens, top_k, d)
