"""Routed NVFP4 experts on Hopper with custom CUDA kernels, in place of Marlin.

The weights stay NVFP4. ``pack_layer`` reorders the native checkpoint tensors (E2M1 codes and
E4M3 block scales) losslessly into mma.sync A-fragment order and frees the originals, so the
layer uses the same memory as the Marlin copy it replaces. As in the stock Marlin path, the
gate/up global scale is collapsed to its gate column; the post-expert RMSNorm cancels the
constant per-expert gain this gives.

Per call: route -> up GEMM (+SiLU*up) -> down GEMM (+sum of squares) -> post-norm weighted sum,
all BF16 activations with FP32 accumulation. Up to ``TILED_MIN`` tokens, persistent GEMMs that
stream each weight once per pass of up to 16 tokens; above it, a tiled kernel where 64 tokens
share each dequantized weight tile.
"""

import logging
import os
from pathlib import Path

import torch

from . import _pack

logger = logging.getLogger(__name__)

TOP_K = 8
TILED_MIN = 512
_EXT = None


def enabled() -> bool:
    if os.environ.get("SGLANG_OKC_NVFP4_MOE", "1") == "0" or not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability() == (9, 0) or os.environ.get("SGLANG_OKC_NVFP4_MOE") == "force"


def _ext():
    global _EXT
    if _EXT is None:
        from sglang.srt.utils.cpp_extension_loader import load_extension_with_recovery

        src = Path(__file__).with_name("okc_nvfp4_moe.cu")
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major == 9 else "")
        _EXT = load_extension_with_recovery(
            f"okc_nvfp4_moe_sm{arch}",
            [str(src)],
            extra_cuda_cflags=["-O3", "--use_fast_math", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
        )
    return _EXT


@torch.no_grad()
def pack_layer(layer) -> None:
    """Build the packed weights from the native parameters, then drop the natives."""
    _ext()
    w13, w13_sf = layer.gate_up_proj.data, layer.gate_up_proj_weight_scale.data
    w2, w2_sf = layer.down_proj.data, layer.down_proj_weight_scale.data
    gs13 = layer.gate_up_proj_weight_scale_2.data
    w13_gs = (gs13[:, 0] if gs13.dim() == 2 else gs13).float().contiguous()
    w2_gs = layer.down_proj_weight_scale_2.data.float().reshape(-1).contiguous()
    gen = 0 if _pack._normal_scales(w13_sf, w2_sf) else 1
    w13q = _pack._pack_codes(w13)
    w13s = _pack._pack_scales(w13_sf).contiguous()
    del w13, w13_sf
    for name in ("gate_up_proj", "gate_up_proj_weight_scale", "gate_up_proj_weight_scale_2"):
        if name in layer._parameters:
            del layer._parameters[name]
    w2q = _pack._pack_codes(w2)
    w2s = _pack._pack_scales(w2_sf).contiguous()
    del w2, w2_sf
    for name in ("down_proj", "down_proj_weight_scale", "down_proj_weight_scale_2"):
        if name in layer._parameters:
            del layer._parameters[name]
    layer.okc_state = {
        "w13q": w13q, "w13s": w13s, "w13_gs": w13_gs,
        "w2q": w2q, "w2s": w2s, "w2_gs": w2_gs,
        "gen": gen, "nw": None, "nw_src": None,
    }
    torch.cuda.empty_cache()


_BUF = {}


def _get_buf(dev, lc, i, h):
    key = (dev, lc, i, h)
    buf = _BUF.get(key)
    if buf is None:
        n_pairs = TILED_MIN * TOP_K
        buf = (
            torch.empty((lc * TILED_MIN,), dtype=torch.int32, device=dev),
            torch.empty((lc,), dtype=torch.int32, device=dev),
            torch.empty((lc,), dtype=torch.int32, device=dev),
            torch.empty((lc + 1,), dtype=torch.int32, device=dev),
            torch.empty((1,), dtype=torch.int32, device=dev),
            torch.empty((0,), dtype=torch.int32, device=dev),
            torch.empty((n_pairs,), dtype=torch.float32, device=dev),
            torch.zeros((n_pairs, i), dtype=torch.bfloat16, device=dev),
            torch.zeros((n_pairs, h), dtype=torch.bfloat16, device=dev),
        )
        _BUF[key] = buf
    return buf


def _cfg(m):
    if m <= 2:
        return 1, 8, 8, 1, 1
    if m <= 32:
        return 1, 4, 4, 1, 1
    if m <= 64:
        return 2, 4, 4, 1, 1
    if m <= 256:
        return 2, 1, 1, 8, 8
    return 4, 1, 1, 8, 8


def forward(state, x, topk_scores, topk_ids, local_start, local_count, norm_weight, eps):
    """out[t] = sum over local slots of topk_score * rms_norm(norm_weight * y) (weight first)."""
    m, h = x.shape
    if m == 0:
        return x.new_zeros((0, h))
    if state["nw_src"] is not norm_weight:
        state["nw"] = norm_weight.float().contiguous()
        state["nw_src"] = norm_weight
    if not x.is_contiguous():
        x = x.contiguous()
    i = state["w2q"].shape[2] * 64
    ids = (
        topk_ids
        if topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()
        else topk_ids.to(torch.int32).contiguous()
    )
    tw = (
        topk_scores
        if topk_scores.dtype == torch.float32 and topk_scores.is_contiguous()
        else topk_scores.to(torch.float32).contiguous()
    )
    ls, lc = local_start, local_count
    n_pairs = m * TOP_K
    dev = x.device
    tt, ks1, ks2, w1, w2 = _cfg(m)
    tiled = m > TILED_MIN
    cp = 64 if tiled else tt * 8
    if not tiled:
        pairs, counts, actl, poff, meta, done, ss, inter_b, y_b = _get_buf(
            dev, lc, i, h
        )
        inter = inter_b[:n_pairs]
        y = y_b[:n_pairs]
    else:
        pairs = torch.empty((lc, m), dtype=torch.int32, device=dev)
        counts = torch.empty((lc,), dtype=torch.int32, device=dev)
        actl = torch.empty((lc,), dtype=torch.int32, device=dev)
        poff = torch.empty((lc + 1,), dtype=torch.int32, device=dev)
        meta = torch.empty((1,), dtype=torch.int32, device=dev)
        done = torch.empty((0,), dtype=torch.int32, device=dev)
        ss = torch.empty((n_pairs,), dtype=torch.float32, device=dev)
        inter = torch.empty((n_pairs, i), dtype=torch.bfloat16, device=dev)
        y = torch.empty((n_pairs, h), dtype=torch.bfloat16, device=dev)
    out = torch.empty((m, h), dtype=torch.bfloat16, device=dev)
    ext = _ext()
    ext.route(ids, m, ls, lc, cp, pairs, counts, actl, poff, meta, ss, done)
    nw, gen = state["nw"], state["gen"]
    if tiled:
        ext.moe_tiled_call(x, pairs, counts, actl, poff, meta, m, 0, state["w13q"], state["w13s"], state["w13_gs"],
                           state["w2q"], state["w2s"], state["w2_gs"], i, h, inter, y, nw, ss, gen)
    else:
        max_passes = min(lc, n_pairs) * ((m + cp - 1) // cp)
        ext.moe_up(x, pairs, counts, actl, poff, meta, m, 0, state["w13q"], state["w13s"], state["w13_gs"], i, h,
                   inter, nw, ss, tt, ks1, w1, gen, max_passes * (i // 16 // w1))
        ext.moe_down(inter, pairs, counts, actl, poff, meta, m, 0, state["w2q"], state["w2s"], state["w2_gs"], i, h,
                     y, nw, ss, tt, ks2, w2, gen, max_passes * (h // 16 // w2))
    ext.final_sum(ids, tw, ss, y, out, ls, lc, eps)
    return out
