"""Muse Spark single-bank, race-free SAB experts from frozen MoE R8/DQ.

Source: cd6a88e72ea0068a1234f908f1ed98fbd626788cab6fb6851e22f8e752255f88.
DQ configs221/260/252/257/226/261/220; non-DQ medium configs stay frozen.
Original route/DQ geometry extends through1024 after actual-serving comparisons.
Both queues reset each call; packing/layout helpers stay frozen v12.
"""
import logging
from pathlib import Path
import time
import types

import torch
from torch.utils.cpp_extension import load_inline
import triton as tr
import triton.language as tl

logger = logging.getLogger(__name__)
_LIB = None
# Upper M, W13 config, W2 config, groups of eight routes per chunk.
# Geometry/scheduling policy only; all dimensions and routes remain runtime device arguments.
SAB_POLICY = (
    (1, 221, 221, 1, False),
    (16, 260, 252, 1, False),
    (32, 257, 226, 2, False),
    (1024, 261, 220, 2, False),
    (1536, 129, 129, 5, True),
    (2048, 177, 176, 4, True),
    (3072, 197, 197, 5, True),
    (4096, 135, 178, 5, True),
    (6144, 179, 179, 5, True),
    (8191, 197, 197, 5, True),
)
# Updated from paired whole-expert measurements. No input-dependent policy or persistent routing state.
EXPERT_DISPATCH = ((8191, "sab"), (None, "grouped"))
_CONFIG_PAIRS = (
    (129, 0),
    (129, 1),
    (135, 0),
    (176, 1),
    (177, 0),
    (178, 1),
    (179, 0),
    (179, 1),
    (197, 0),
    (197, 1),
    (220, 1),
    (221, 0),
    (221, 1),
    (226, 1),
    (252, 1),
    (257, 0),
    (260, 0),
    (261, 0),
)
_CPP = r'''
void sab_route_flat(torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, bool);
void sab_route(torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, bool);
int64_t sab_gemm(int64_t, int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                 torch::Tensor, torch::Tensor, int64_t, bool, bool);
void sab_pack(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, bool);
void sab_to_marlin(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, bool);
void sab_expand(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t);
void sab_expand_slice(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t);
'''


def _lib():
    global _LIB
    if _LIB is None:
        t0 = time.monotonic()
        _LIB = load_inline(
            name="muse_spark_sab_p13_297e54fd", cpp_sources=_CPP,
            cuda_sources=Path(__file__).with_suffix(".cu").read_text(),
            functions=["sab_route_flat", "sab_route", "sab_gemm", "sab_pack", "sab_to_marlin", "sab_expand", "sab_expand_slice"],
            extra_cflags=["-O3", "-std=c++20"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-lineinfo", "-gencode=arch=compute_90a,code=sm_90a"],
            verbose=False,
        )
        logger.info("Muse SAB extension compile/load: %.3f s, 18 selected GEMM instantiations", time.monotonic() - t0)
    return _LIB


def _scales_ok(sf):
    b = sf.view(torch.uint8)
    return bool((((b & 0x80) == 0) & ((b & 0x78) != 0) & (b != 0x7f)).all())


def pack(w, sf, interleave):
    """Pure NVFP4 nibble/scale-byte permutation, equivalent to the frozen source's _sab_pack."""
    e, n, k = w.shape
    if k != 2048 or sf.shape != (e, n, 256):
        raise ValueError("Muse SAB packing needs width 4096 and group size 16")
    words = torch.empty((e, n // 16, 64, 32, 4), dtype=torch.int32, device=w.device)
    scales = torch.empty((e, n // 16, 64, 32), dtype=torch.int16, device=w.device)
    _lib().sab_pack(w, sf, words, scales, n, interleave)
    return words, scales


def prepare_sab(layer):
    """Called on the original checkpoint tensors before the existing Marlin post-processing."""
    w13, w2 = layer.gate_up_proj.data, layer.down_proj.data
    s13, s2 = layer.gate_up_proj_weight_scale.data, layer.down_proj_weight_scale.data
    if not (
        w13.is_cuda and w13.device == w2.device == s13.device == s2.device
        and w13.shape == (32, 8192, 2048) and w2.shape == (32, 4096, 2048)
        and w13.dtype == w2.dtype == torch.uint8
        and s13.shape == (32, 8192, 256) and s2.shape == (32, 4096, 256)
        and s13.dtype == s2.dtype == torch.float8_e4m3fn
        and all(t.is_contiguous() for t in (w13, w2, s13, s2))
    ):
        return None
    if not (_scales_ok(s13) and _scales_ok(s2)):
        logger.info("Muse SAB unsupported scale bytes: retaining the Marlin bank")
        return None
    t0 = time.monotonic()
    lib = _lib()
    w13, s13 = pack(w13, s13, True)
    w2, s2 = pack(w2, s2, False)
    dummy = torch.empty(1, device=w13.device)
    for cfg, mode in _CONFIG_PAIRS:
        if lib.sab_gemm(cfg, mode, w13, s13, dummy, dummy, dummy, dummy, 0, True, False) != 0:
            raise RuntimeError("Muse SAB preparation names an uncompiled config/mode")
    g13 = layer.gate_up_proj_weight_scale_2.data
    if g13.ndim == 2:
        g13 = g13[:, 0]
    state = {
        "w13": w13, "s13": s13, "g13": (g13.float() * 128.0).contiguous(),
        "w2": w2, "s2": s2, "g2": (layer.down_proj_weight_scale_2.data.float() * 128.0).contiguous(),
        "local_start": layer.local_expert_offset, "count": 32, "lib": lib,
    }
    logger.info("Muse SAB pack enqueued in %.3f s, bank %d bytes", time.monotonic() - t0,
                sum(state[k].numel() * state[k].element_size() for k in ("w13", "s13", "g13", "w2", "s2", "g2")))
    return state


def bind_single_bank(layer):
    """Replace the transient Marlin bank with SAB storage, retaining registered parameter shapes."""
    state = layer._sab_state
    if state is None:
        return
    shapes = {}
    for param, key in (("w13_weight", "w13"), ("w13_weight_scale", "s13"),
                       ("w2_weight", "w2"), ("w2_weight_scale", "s2")):
        p = getattr(layer, param)
        shapes[key] = (p.shape, p.dtype)
        p.data = state[key].view(p.dtype).view(p.shape)
    state["marlin_shapes"] = shapes
    layer._prefill_state["expand_module"] = types.SimpleNamespace(expand_cuda=_expand, expand_slice=_expand_slice)
    layer._prefill_state["bank"] = dict(layer._prefill_state["bank"],
                                       w13=state["w13"], w13_s=state["s13"], w2=state["w2"], w2_s=state["s2"])


def marlin_bank(state, layer):
    """Call-local inverse permutation; never rebind the captured SAB parameters."""
    bank = types.SimpleNamespace(
        w13_weight_scale_2=layer.w13_weight_scale_2,
        w2_weight_scale_2=layer.w2_weight_scale_2,
    )
    for wk, sk, n, inter in (("w13", "s13", 8192, True), ("w2", "s2", 4096, False)):
        ws, wd = state["marlin_shapes"][wk]
        ss, sd = state["marlin_shapes"][sk]
        w = torch.empty(ws, dtype=wd, device=state[wk].device)
        s = torch.empty(ss, dtype=sd, device=state[sk].device)
        state["lib"].sab_to_marlin(state[wk], state[sk], w, s, n, inter)
        setattr(bank, wk + "_weight", w)
        setattr(bank, wk + "_weight_scale", s)
    return bank


def _expand(w, s, g, dst, active, n, k, blocks):
    _LIB.sab_expand(w, s, g, dst, active, n, k, blocks)


def _expand_slice(w, s, g, dst, active, n, first, rows):
    _LIB.sab_expand_slice(w, s, g, dst, active, n, first, rows)


@tr.jit(do_not_specialize=["TOP", "START"])
def _norm(Y, Ids, Weights, Norm, Out, TOP, START, H: tl.constexpr = 4096, E: tl.constexpr = 32):
    t = tl.program_id(0)
    h = tl.arange(0, H)
    total = tl.full((H,), 0, tl.float32)
    w = tl.load(Norm + h).to(tl.float32)
    for slot in range(TOP):
        e = tl.load(Ids + t * TOP + slot) - START
        if (e >= 0) & (e < E):
            y = tl.load(Y + (t * TOP + slot) * H + h).to(tl.float32) * w
            ss = tl.sum(y * y, 0) / H
            scale = tl.rsqrt(ss + 1.e-8) * tl.load(Weights + t * TOP + slot)
            total += y * scale
    tl.store(Out + t * H + h, total.to(tl.bfloat16))


def expert_method(m):
    for limit, method in EXPERT_DISPATCH:
        if limit is None or m <= limit:
            return method
    raise RuntimeError("Muse expert dispatch has no final range")


def expansion_module():
    return types.SimpleNamespace(expand_cuda=_expand, expand_slice=_expand_slice)


def sab_experts(x, ids, weights, norm, state):
    """Only this EP rank's contributions; all route/queue metadata is overwritten on every replay."""
    m, h = x.shape
    top = ids.shape[1]
    if m == 0:
        return torch.empty_like(x)
    if h != 4096 or not x.is_contiguous():
        raise ValueError("Muse SAB expects contiguous BF16 width 4096")
    for limit, cfg13, cfg2, ng, flat in SAB_POLICY:
        if limit is None or m <= limit:
            break
    total = m * top
    meta = torch.empty((130 + 2 * total + 98,), dtype=torch.int32, device=x.device)
    inter = torch.empty((total, 4096), dtype=torch.bfloat16, device=x.device)
    y = torch.empty_like(inter)
    lib = state["lib"]
    route = lib.sab_route_flat if flat else lib.sab_route
    route(ids, meta, total, 8 * ng, top, state["local_start"], state["count"], True)
    lib.sab_gemm(cfg13, 0, state["w13"], state["s13"], state["g13"], x, meta, inter, total, False, True)
    lib.sab_gemm(cfg2, 1, state["w2"], state["s2"], state["g2"], inter, meta, y, total, False, True)
    # Both native GEMMs use the current stream. The ordinary norm launch
    # waits for them, so its output can reuse the dead W2 input/route storage.
    del inter, meta
    out = torch.empty_like(x)
    _norm[(m,)](y, ids, weights, norm, out, top, state["local_start"], num_warps=4)
    return out
