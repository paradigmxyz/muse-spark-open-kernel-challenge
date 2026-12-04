"""Repack ModelOpt NVFP4 MoE weights into the layout of the Hopper NVFP4 W4A16 MoE op (ops/moe/nvfp4_w4a16_sm90).

Adapted from sgl-project/sglang@81502f7 (Apache-2.0) for reversible Muse checkpoint loading.

Input, per layer (the parameters ``ModelOptNvFp4FusedMoEMethod.create_weights`` registers, gate rows first):
    w13_weight          uint8          [E, 2 I, H / 2]  two E2M1 codes per byte, element 2 i in the low nibble
    w13_weight_scale    float8_e4m3fn  [E, 2 I, H / 16] one block scale per 16 values along k
    gate_scale          float32        [E] effective global scale for the first GEMM
    w2_weight, w2_weight_scale, down_scale: [E, H, I / 2], [E, H, I / 16], [E]
Output: one copy of each GEMM's weights with the checkpoint's own size (512B of codes and 64B of block scales per
16 x 64 unit), plus one FP32 global scale per expert per GEMM. The repack is lossless, subnormal E4M3 block scales
included. Callers supply the two effective global scales for their implementation.
"""

from __future__ import annotations

from typing import Optional

import torch

# Bit positions of the code bits (b0, b1, b2, sign) of A pair m's first and second value in the kernel's decode4.
_POS = [
    [(6, 7, 8, 15), (22, 23, 24, 31)],
    [(3, 4, 5, 12), (19, 20, 21, 28)],
    [(0, 1, 2, 9), (16, 17, 18, 25)],
    [(30, 26, 27, 29), (14, 10, 11, 13)],
]


class Nvfp4Sm90Experts(torch.nn.Module):
    """One persistent, device-movable copy of a layer's local experts."""

    def __init__(self, w13, w2, gs13, gs2, hidden, intermediate):
        super().__init__()
        self.register_buffer("w13", w13)
        self.register_buffer("w2", w2)
        self.register_buffer("gs13", gs13)
        self.register_buffer("gs2", gs2)
        self.hidden = hidden
        self.intermediate = intermediate


def kperm_index(n: int, device=None) -> torch.Tensor:
    """K order inside every 64-wide chunk: position 16 kk + 8 half + 2 q + j holds column 16 q + 4 kk + 2 half + j,
    so the 16 values lane q multiplies in one chunk share one block scale."""
    p = torch.arange(n, device=device)
    c, r = p // 64 * 64, p % 64
    kk, half, q, j = r // 16, (r // 8) % 2, (r // 2) % 4, r % 2
    return c + 16 * q + 4 * kk + 2 * half + j


def _scale_code(v: torch.Tensor) -> torch.Tensor:
    """Encode positive E4M3 scales, using 255 for zero and 0 for 2**-9."""
    v = v.to(torch.int32)
    e, m = (v >> 3) & 15, v & 7
    p = torch.where(
        m >= 4, 2, torch.where(m >= 2, 1, 0)
    )  # subnormal m * 2^-9 = 1.x * 2^(p - 9)
    code = torch.where(e == 0, p * 8 + ((m << (3 - p)) & 7), (e + 2) * 8 + m)
    return torch.where(v == 0, 255, code).to(torch.uint8)


def _decode4_layout(words: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Permute the bits of four E2M1 pairs between natural and device order."""
    w = words.to(torch.int64) & 0xFFFFFFFF
    out = torch.zeros_like(w)
    for m in range(4):
        for h in range(2):
            for b, pos in enumerate(_POS[m][h]):
                source, target = 16 * h + 4 * m + b, pos
                if inverse:
                    source, target = target, source
                out |= ((w >> source) & 1) << target
    return torch.where(out >= 1 << 31, out - (1 << 32), out).to(torch.int32)


def _pack_one(w: torch.Tensor, sf: torch.Tensor, out: torch.Tensor) -> None:
    """One expert: codes [N, K / 2] and scale bytes [N, K / 16], rows in tile order -> out [N / 256, K / 64, 16, 576].
    Each 16-row x 64-k unit holds per lane and k16 step one word of codes, then the unit's 64 block scales."""
    N, K = w.shape[0], 2 * w.shape[1]
    codes = torch.stack((w & 0x0F, w >> 4), dim=-1).reshape(N, K)
    codes = codes.index_select(1, kperm_index(K, codes.device))
    G, C = N // 256, K // 64
    v = codes.view(G, 16, 2, 8, C, 4, 2, 4, 2)  # [G, tile, rr, g, c, kk, half, q, j]
    v = v.permute(0, 4, 1, 3, 7, 5, 8, 6, 2)  # [G, c, tile, g, q, kk, j, half, rr]
    nib = (v[..., 0] | (v[..., 1] << 4)).reshape(G, C, 16, 512)
    s = (
        _scale_code(sf)
        .view(G, 16, 2, 8, C, 4)
        .permute(0, 4, 1, 3, 5, 2)
        .reshape(G, C, 16, 64)
    )
    out[..., :512] = (
        _decode4_layout(nib.contiguous().view(torch.int32))
        .view(torch.uint8)
        .view(G, C, 16, 512)
    )
    out[..., 512:] = s


def _check_block_scales(sf: torch.Tensor, name: str) -> None:
    b = sf.view(torch.uint8)
    if bool((b & 0x80).any()):
        raise ValueError(f"{name}: negative E4M3 block scales are not supported")
    if bool(((b & 0x7F) == 0x7F).any()):
        raise ValueError(f"{name}: NaN E4M3 block scales")


def _gate_up_rows(I: int, device) -> torch.Tensor:
    ki = kperm_index(I, device).view(I // 128, 2, 64)
    return torch.stack((ki, I + ki), dim=2).reshape(-1)


def checkpoint_views(packed: torch.Tensor, N: int, K: int, gated: bool):
    """Restore canonical weight/scale views in the same storage for a weight update."""
    E, G, C = packed.shape[:3]
    byte_count = N * K // 2
    flat = packed.view(E, -1)
    weights = flat[:, :byte_count].view(E, N, K // 2)
    scales = flat[:, byte_count:].view(E, N, K // 16)
    reverse_k = torch.argsort(kperm_index(K, packed.device))
    rows = _gate_up_rows(N // 2, packed.device) if gated else None
    raw = torch.arange(127, device=packed.device, dtype=torch.uint8)
    reverse_scale = torch.empty(256, device=packed.device, dtype=torch.uint8)
    reverse_scale[_scale_code(raw).long()] = raw
    for e in range(E):
        tile = packed[e]
        native = _decode4_layout(
            tile[..., :512].contiguous().view(torch.int32), inverse=True
        )
        nib = native.view(torch.uint8)
        codes = torch.stack((nib & 15, nib >> 4), dim=-1)
        codes = codes.view(G, C, 16, 8, 4, 4, 2, 2, 2)
        codes = (
            codes.permute(0, 2, 8, 3, 1, 5, 7, 4, 6)
            .reshape(N, K)
            .index_select(1, reverse_k)
        )
        raw_weight = codes[:, ::2] | (codes[:, 1::2] << 4)
        encoded = tile[..., 512:].reshape(G, C, 16, 8, 4, 2).permute(0, 2, 5, 3, 1, 4)
        raw_scale = reverse_scale[encoded.reshape(N, K // 16).long()]
        # Both decoded tensors are independent of the aliased destination.
        if rows is None:
            weights[e].copy_(raw_weight)
            scales[e].copy_(raw_scale)
        else:
            weights[e].index_copy_(0, rows, raw_weight)
            scales[e].index_copy_(0, rows, raw_scale)
    return weights, scales.view(torch.float8_e4m3fn)


def repack_modelopt_nvfp4_moe_for_sm90(
    w13_weight: torch.Tensor,
    w13_weight_scale: torch.Tensor,
    gate_scale: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_weight_scale: torch.Tensor,
    down_scale: torch.Tensor,
    out: Optional[Nvfp4Sm90Experts] = None,
) -> Nvfp4Sm90Experts:
    """Repack one layer's local experts, into ``out`` when given (weight reload: captured CUDA graphs keep reading
    the same buffers). One expert at a time bounds the temporaries to one expert's size."""
    E, N13, H2 = w13_weight.shape
    H, I = 2 * H2, N13 // 2
    if (
        w13_weight_scale.dtype != torch.float8_e4m3fn
        or w2_weight_scale.dtype != torch.float8_e4m3fn
    ):
        raise ValueError("block scales must be float8_e4m3fn")
    if H % 256 or I % 128 or N13 % 2:
        raise ValueError(
            f"hidden must be a multiple of 256 and intermediate of 128, got hidden {H}, intermediate {I}"
        )
    if (
        tuple(w13_weight_scale.shape) != (E, 2 * I, H // 16)
        or tuple(w2_weight.shape) != (E, H, I // 2)
        or tuple(w2_weight_scale.shape) != (E, H, I // 16)
    ):
        raise ValueError(
            f"inconsistent NVFP4 MoE shapes: w13 {tuple(w13_weight.shape)}, w13 scale {tuple(w13_weight_scale.shape)}, "
            f"w2 {tuple(w2_weight.shape)}, w2 scale {tuple(w2_weight_scale.shape)}"
        )
    _check_block_scales(w13_weight_scale, "w13_weight_scale")
    _check_block_scales(w2_weight_scale, "w2_weight_scale")
    dev = w13_weight.device
    reloading = out is not None
    if out is None:
        out = Nvfp4Sm90Experts(
            w13=torch.empty(
                (E, 2 * I // 256, H // 64, 16, 576), dtype=torch.uint8, device=dev
            ),
            w2=torch.empty(
                (E, H // 256, I // 64, 16, 576), dtype=torch.uint8, device=dev
            ),
            gs13=torch.empty(E, dtype=torch.float32, device=dev),
            gs2=torch.empty(E, dtype=torch.float32, device=dev),
            hidden=H,
            intermediate=I,
        )
    elif (out.hidden, out.intermediate, out.gs13.shape[0]) != (H, I, E):
        raise ValueError("out holds a different layer shape")
    # GEMM1 rows: each 256-row block covers 128 intermediate columns as two halves of 64 gate rows then the same 64 up
    # rows, and the intermediate columns run in the K order of GEMM2's packed weights, so GEMM1 writes the
    # intermediate in GEMM2's input order.
    if dev.type == "cuda":
        from sglang.kernels.ops.moe.nvfp4_w4a16_sm90 import _module

        pack = _module(0).pack
        for weights, scales, packed, gated in (
            (w13_weight, w13_weight_scale, out.w13, True),
            (w2_weight, w2_weight_scale, out.w2, False),
        ):
            sf = scales.view(torch.uint8)
            if reloading:
                scratch = torch.empty_like(packed[:1])
                for e in range(E):
                    part = slice(e, e + 1)
                    pack(weights[part], sf[part], scratch, gated)
                    packed[part].copy_(scratch)
            else:
                pack(weights.contiguous(), sf.contiguous(), packed, gated)
    else:
        rows = _gate_up_rows(I, dev)
        for e in range(E):
            _pack_one(
                w13_weight[e].index_select(0, rows),
                w13_weight_scale[e].view(torch.uint8).index_select(0, rows),
                out.w13[e],
            )
            _pack_one(w2_weight[e], w2_weight_scale[e].view(torch.uint8), out.w2[e])
    out.gs13.copy_(gate_scale.reshape(E))
    out.gs2.copy_(down_scale.reshape(E))
    return out
