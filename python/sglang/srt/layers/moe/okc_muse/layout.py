"""Lossless Muse NVFP4 weight adapter for the H200 persistent MoE kernel.

Call before ModelOpt's Marlin preparation: that conversion replaces the original
FP4 layout and collapses the gate/up global scales into a single value.
"""

import torch

from sglang.srt.layers.moe.okc_muse.pack import pack_matrix, unpack_matrix


def prepare_native_experts(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, *, layouts=(0, 1)):
    """Keep separate gate/up scales and repack codes and FP8 block scales exactly.

    Inputs are *local*, deinterleaved checkpoint tensors, before Marlin shuffles
    them. No numeric weights are dequantized or rounded. The caller owns the
    resulting per-layer buffers and must not mutate the checkpoint parameters.
    """
    count = w13.shape[0]
    if not (count == w13_sf.shape[0] == w13_gs.shape[0] == w2.shape[0]
            == w2_sf.shape[0] == w2_gs.shape[0]):
        raise ValueError("expert count mismatch")
    if w13_gs.shape != (count, 2) or w2_gs.shape != (count,):
        raise ValueError("expected separate gate/up FP32 scales and one down scale")
    if w13.dtype != torch.uint8 or w2.dtype != torch.uint8:
        raise ValueError("NVFP4 code tensors must be uint8")
    if w13_sf.dtype != torch.float8_e4m3fn or w2_sf.dtype != torch.float8_e4m3fn:
        raise ValueError("NVFP4 block scales must be FP8 E4M3")
    if not (w13.shape[1] % 32 == 0 and w2.shape[1] % 16 == 0
            and w13.shape[2] % 32 == 0 and w2.shape[2] % 32 == 0):
        raise ValueError("invalid tensor-core block alignment")
    if w13_sf.shape != (*w13.shape[:2], w13.shape[2] // 8):
        raise ValueError("gate/up scale shape mismatch")
    if w2_sf.shape != (*w2.shape[:2], w2.shape[2] // 8):
        raise ValueError("down scale shape mismatch")

    if not layouts or any(layout not in (0, 1) for layout in layouts) or len(set(layouts)) != len(layouts):
        raise ValueError("invalid packed layout selection")
    banks = {}
    for layout in layouts:
        a, b = [], []
        for e in range(count):
            a.append(pack_matrix(w13[e], w13_sf[e], True, layout=layout))
            b.append(pack_matrix(w2[e], w2_sf[e], False, layout=layout))
        banks[layout] = (torch.stack(a), torch.stack(b))
    return banks, w13_gs.contiguous(), w2_gs.contiguous()


def verify_repack(banks, w13, w13_sf, w2, w2_sf):
    """Strong load-time check for every expert in each selected layout."""
    for layout, (a, b) in banks.items():
        for e in range(w13.shape[0]):
            for packed, codes, scales, gated in (
                (a[e], w13[e], w13_sf[e], True),
                (b[e], w2[e], w2_sf[e], False),
            ):
                c, s = unpack_matrix(packed, gated, layout=layout)
                if not (torch.equal(c, codes) and
                        torch.equal(s, scales.contiguous().view(torch.uint8))):
                    raise ValueError("lossless NVFP4 repack verification failed")
