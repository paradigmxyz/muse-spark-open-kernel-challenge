"""Muse Spark BF16 dense projections at small M (decode / verify) on SM90.

Cluster split-K swap-AB wgmma kernel: weight rows on the MMA M side, tokens on N, FP32 accumulation, one launch per
projection. Weights and activations come in through TMA tensor maps (128-B swizzle) straight from the row-major
weight, so nothing is repacked or duplicated. CFG holds the configurations tuned on H200 for the Muse TP8 and TP4
shapes and the DFlash draft's, per token bucket TN (entries that beat cuBLAS under CUDA-graph replay); other shapes and M fall through to stock.
Same FP32 accumulation and one BF16 rounding as cuBLAS; only the split-K summation order differs. The Muse model
registers maybe_linear with the unquantized linear method (register()).
"""

from __future__ import annotations

import os
import threading

import torch

from sglang.srt.layers.muse_spark_sm90 import dense_enabled

_DIR = os.path.dirname(os.path.abspath(__file__))
_ext = None
_LOCK = threading.Lock()

# (layer, TN) -> (K split, cluster split S, CTAs per SM for the smem budget, reduce-scatter, warpgroups, alias);
# None or missing -> stock. M runs the smallest of its layer's buckets TN >= M. The kernel dispatch (bf16_linear.cu, ck)
# instantiates exactly these configurations.
CFG = {
    ("qkv_gate", 8): (2, 3, 2, 0, 1, 0), ("qkv_gate", 16): (2, 3, 2, 0, 1, 0), ("qkv_gate", 24): (2, 6, 2, 1, 1, 0),
    ("qkv_gate", 32): (2, 4, 1, 1, 2, 0), ("qkv_gate", 48): (2, 6, 2, 1, 1, 0), ("qkv_gate", 64): (1, 6, 2, 1, 1, 0),
    ("qkv_gate", 96): (2, 3, 1, 1, 1, 0), ("qkv_gate", 112): (2, 3, 1, 1, 1, 0), ("qkv_gate", 128): (2, 3, 1, 1, 1, 0),
    ("qkv_gate", 136): None, ("qkv_gate", 160): (2, 3, 1, 1, 1, 1),
    ("o", 8): (2, 1, 2, 1, 1, 0),
    ("pooler", 8): (2, 2, 2, 0, 1, 0), ("pooler", 16): (2, 2, 2, 0, 1, 0), ("pooler", 32): (2, 2, 1, 0, 1, 0),
    ("pooler", 64): (2, 2, 1, 0, 1, 0), ("pooler", 128): (2, 2, 1, 0, 1, 0),
    ("unpooler", 8): None, ("unpooler", 16): (2, 1, 2, 1, 1, 0),
    ("pooler_s", 8): (2, 8, 2, 0, 1, 0), ("pooler_s4", 8): (2, 3, 2, 1, 1, 0),
    ("unpooler_s", 8): (2, 8, 2, 0, 1, 0), ("unpooler_s", 16): (2, 8, 2, 1, 1, 0),
    ("unpooler_s", 24): (2, 12, 2, 1, 1, 0), ("unpooler_s", 32): (2, 4, 1, 0, 1, 0),
    ("unpooler_s", 48): (2, 6, 1, 1, 1, 0), ("unpooler_s", 64): (2, 4, 1, 1, 1, 0),
    ("unpooler_s", 96): (2, 6, 1, 1, 1, 0), ("unpooler_s", 112): (2, 6, 1, 1, 1, 0),
    ("unpooler_s", 128): (2, 5, 1, 1, 1, 0),
    ("qkv_gate4", 8): (2, 3, 2, 1, 1, 0), ("qkv_gate4", 16): (2, 3, 2, 0, 1, 0), ("qkv_gate4", 24): (2, 3, 2, 1, 1, 0),
    ("qkv_gate4", 32): (2, 3, 2, 1, 1, 0), ("qkv_gate4", 48): (2, 3, 2, 1, 1, 0),
    ("qkv_gate4", 64): (1, 3, 2, 1, 1, 0), ("qkv_gate4", 72): None,
    ("qkv_gate4", 96): (1, 3, 2, 1, 1, 1), ("qkv_gate4", 144): None, ("qkv_gate4", 160): (1, 3, 1, 1, 2, 1),
    ("unpooler_s4", 8): (2, 4, 1, 0, 2, 0), ("unpooler_s4", 16): (2, 4, 1, 1, 2, 0),
    ("unpooler_s4", 24): (2, 7, 2, 1, 1, 0), ("unpooler_s4", 32): (2, 7, 2, 1, 1, 0),
    ("unpooler_s4", 48): (2, 7, 2, 1, 1, 0), ("unpooler_s4", 64): (2, 3, 1, 1, 1, 0),
    ("unpooler_s4", 72): None, ("unpooler_s4", 96): (2, 3, 1, 1, 1, 0), ("unpooler_s4", 112): (2, 3, 1, 1, 1, 0),
    # DFlash draft (n169): conv kernel projection, TP4 qkv / down; None rows keep stock at the M these were not tuned for
    ("dconv", 8): (2, 4, 2, 0, 1, 0), ("dconv", 16): (2, 5, 2, 0, 1, 0), ("dconv", 32): (2, 3, 2, 0, 1, 0),
    ("dconv", 64): (2, 3, 1, 0, 1, 0), ("dconv", 96): None, ("dconv", 112): None, ("dconv", 128): (2, 3, 1, 1, 1, 0),
    ("dqkv4", 8): (2, 4, 2, 0, 1, 0), ("dqkv4", 16): (2, 3, 2, 1, 1, 0), ("dqkv4", 32): (2, 5, 2, 0, 1, 0),
    ("dqkv4", 64): (2, 2, 1, 0, 1, 0), ("ddown4", 32): None, ("ddown4", 64): (2, 1, 1, 0, 1, 0),
}
# TP8 shapes (pooler_s / unpooler_s: one rank's row block of the TP-sharded pooler / unpooler, shard_proj) and TP4 ones. The
# pooler slice runs beside the side-stream router: it has rows only at <= 8 tokens (few CTAs, next to the exact-FP32 router);
# above 8 tokens the pooler slice and the router share one launch (pooler_router), and where that has no row the slice's own
# cuBLAS GEMM runs (measured faster than lt_slice's 1/world grid beside the router, TP4 above 128 tokens).
LAYERS = {(2304, 8192): "qkv_gate", (8192, 1024): "o", (4096, 8192): "pooler", (8192, 4096): "unpooler",
          (512, 8192): "pooler_s", (1024, 4096): "unpooler_s", (4608, 8192): "qkv_gate4", (1024, 8192): "pooler_s4",
          (2048, 4096): "unpooler_s4", (2048, 8192): "dconv", (2560, 8192): "dqkv4", (8192, 7168): "ddown4"}
MAX_M = 256


def register() -> None:
    """Route the bias-free unquantized projections of tuned shapes through maybe_linear (Muse Spark on SM90)."""
    if dense_enabled():
        from sglang.srt.layers.quantization.unquant import register_small_m_linear

        register_small_m_linear(maybe_linear)


def _build():
    if _ext is not None:
        return _ext
    with _LOCK:
        return _build_locked()


def _build_locked():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline

        with open(os.path.join(_DIR, "bf16_linear.cu")) as f:
            src = f.read()
        _ext = load_inline(
            "muse_bf16_linear", "", cuda_sources=src,
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
            extra_include_paths=[_DIR], verbose=False,
        )
        _ext.ck_init()
    return _ext


def _smem_ns(tn, ks, s, ctas_per_sm, rs=1, nwg=1, al=0):
    red = 0 if (s == 1 or al) else (16 * s * ((16 * tn * nwg + s - 1) // s) if rs else 256 * tn * nwg * (s - 1))
    budget = (228 * 1024) // ctas_per_sm - 1024 - 1024 - red
    return min(16, budget // ((8192 * nwg + 128 * tn) * ks))


_BUCKETS = {}
for _layer, _tn in sorted(CFG):
    _BUCKETS.setdefault(_layer, []).append(_tn)


def _cfg(layer, m):
    if m > MAX_M or m < 1:
        return None
    tn = next((t for t in _BUCKETS.get(layer, ()) if t >= m), None)
    if tn is None or CFG[(layer, tn)] is None:
        return None
    ks, S, cps, rs, nw, al = CFG[(layer, tn)]
    return tn, ks, S, _smem_ns(tn, ks, S, cps, rs, nw, al), rs, nw, al


# One launch for the TP-sharded pooler slice and the router's split-BF16 rows (stock's router above 8 tokens): the activation
# tile is read once and the two small weight streams no longer contend for SMs on two streams. (nA, nB, K) -> table name;
# PR_CFG rows as CFG's, tuned beside the gather on H200 at verify M; split counts keep the logits error vs the FP64 product at
# or below forward_split2's (shorter per-CTA FP32 chains). Precision (lossless audit): GRAY = forward_split2's own BF16 hi / lo
# operands and FP32 accumulation, summed in a different order; logits error vs the FP64 product of the FP32 router measured at
# <= 1.002x forward_split2's at every M 9..256 (TP8) / 9..128 (TP4), top-8 ids equal; the pooler slice's error = the replicated
# GEMM's (ratio 1.000). Only above 8 tokens, where stock itself runs forward_split2; <= 8 tokens keep router.cu's exact FP32.
PR_LAYERS = {(512, 512, 8192): "pr8", (1024, 512, 8192): "pr4"}
PR_CFG = {
    ("pr8", 16): (2, 4, 1, 0, 1, 0), ("pr8", 24): (2, 6, 2, 1, 1, 0), ("pr8", 32): (2, 4, 1, 1, 1, 0), ("pr8", 48): (2, 6, 1, 1, 1, 0),
    ("pr8", 64): (2, 4, 1, 1, 1, 0), ("pr8", 96): (2, 6, 1, 1, 1, 0), ("pr8", 112): (2, 6, 1, 1, 1, 0), ("pr8", 128): (2, 6, 1, 1, 1, 0),
    ("pr8", 160): (1, 5, 1, 1, 1, 0), ("pr8", 176): (1, 5, 1, 1, 1, 0), ("pr8", 192): (1, 6, 1, 1, 1, 0), ("pr8", 224): (1, 6, 1, 1, 1, 0),
    ("pr8", 256): (1, 5, 1, 1, 1, 0),
    ("pr4", 16): (2, 4, 2, 0, 1, 0), ("pr4", 24): (2, 8, 2, 1, 1, 0), ("pr4", 32): (2, 6, 2, 1, 1, 0), ("pr4", 48): (2, 8, 2, 1, 1, 0),
    ("pr4", 64): (2, 3, 1, 1, 1, 0), ("pr4", 96): (2, 8, 2, 1, 1, 0), ("pr4", 112): (2, 8, 1, 1, 1, 0), ("pr4", 128): (2, 8, 1, 1, 1, 0),
}
_PR_BUCKETS = {}
for _layer, _tn in sorted(PR_CFG):
    _PR_BUCKETS.setdefault(_layer, []).append(_tn)


def pooler_router(x: torch.Tensor, w_slice: torch.Tensor, w_split: torch.Tensor):
    """(x @ w_slice.T in BF16, x @ w_split.T in FP32) in one launch, or None when no tuned row covers this shape and M."""
    if x.dtype != torch.bfloat16 or x.dim() != 2 or not x.is_cuda or torch.compiler.is_compiling():
        return None
    m, k = x.shape
    layer = PR_LAYERS.get((w_slice.shape[0], w_split.shape[0], k))
    tn = next((t for t in _PR_BUCKETS.get(layer, ()) if t >= m), None)
    if tn is None or PR_CFG[(layer, tn)] is None or w_slice.stride(1) != 1 or w_slice.data_ptr() % 16 or x.data_ptr() % 16:
        return None
    ks, S, cps, rs, nw, al = PR_CFG[(layer, tn)]
    out = torch.empty((m, w_slice.shape[0]), dtype=torch.bfloat16, device=x.device)
    out2 = torch.empty((m, w_split.shape[0]), dtype=torch.float32, device=x.device)
    _build().ckpr(x.contiguous(), w_slice, w_slice.stride(0), w_split, out, out2, tn, ks, S, _smem_ns(tn, ks, S, cps, rs, nw, al), rs, nw, al)
    return out, out2


def maybe_linear(x: torch.Tensor, weight: torch.Tensor):
    """x @ weight.T for the tuned Muse shapes and small M, else None (caller runs stock)."""
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or not x.is_cuda:
        return None
    if torch.compiler.is_compiling() or weight.dim() != 2 or weight.requires_grad:
        return None
    n, k = weight.shape
    layer = LAYERS.get((n, k))
    if layer is None or x.shape[-1] != k:
        return None
    m = x.numel() // k
    cfg = _cfg(layer, m)
    if cfg is None:
        return None
    if weight.stride(1) != 1 or weight.stride(0) % 8 or weight.data_ptr() % 16:
        return None
    x2 = x.reshape(m, k)
    if not x2.is_contiguous() or x2.data_ptr() % 16:
        return None
    tn, ks, S, ns, rs, nw, al = cfg
    if n % (64 * nw):
        return None
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _build().ck(x2, weight, weight.stride(0), out, n, k, tn, ks, S, ns, rs, nw, al)
    return out.view(*x.shape[:-1], n)


__all__ = ["maybe_linear", "pooler_router", "register"]
