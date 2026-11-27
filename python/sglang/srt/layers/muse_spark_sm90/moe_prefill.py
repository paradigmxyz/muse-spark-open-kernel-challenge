"""Muse Spark prefill-chunk MoE on SM90: a persistent warp-specialised NVFP4 grouped kernel (moe_prefill.cu).

For M >= WS_MIN_M tokens the routed experts run as
  moe_prep    histogram + scatter of this rank's routes into 128-token tiles per local expert;
  moe_gather  the routed tokens into a 128-B-swizzled tiled layout;
  moe_ws      one persistent launch: gate/up GEMM with SiLU(gate) * up in the epilogue, then the down GEMM per tile
              once its inputs are stored (per-tile done flags); the producer reads the decode kernels' stage-major
              bank (moe_layer) directly, E2M1 x scale dequant in registers is exact in BF16;
then the stock post-expert norm / weighted sum (Triton). Numerics: FP32 accumulation, the gate column's global scale
for gate and up (rounded to BF16, as Marlin), BF16 intermediate and output.
Every buffer is sized for the worst case (all routes local), so the path is CUDA-graph safe and never syncs.
"""

from __future__ import annotations

import os
import threading

import torch

_DIR = os.path.dirname(os.path.abspath(__file__))
_EXT = []
_LOCK = threading.Lock()
# up to 2K tokens moe_kernels' vb kernel is faster (this kernel's 128-token tiles are mostly padding at <= 64 routes per expert)
WS_MIN_M = 2049
_LOGGED = []
H = 4096
TOP_K = 8
NL = 32  # moe_prep buckets exactly 32 local experts


def threshold() -> int:
    return WS_MIN_M


def _ext():
    if not _EXT:
        with _LOCK:
            if not _EXT:
                from torch.utils.cpp_extension import load_inline

                with open(os.path.join(_DIR, "moe_prefill.cu")) as f:
                    src = f.read()
                _EXT.append(load_inline(
                    name="muse_moe_prefill", cpp_sources="", cuda_sources=src,
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
                    extra_cflags=["-O3"], extra_include_paths=[_DIR], verbose=False))
    return _EXT[0]


def _bank_for(moe, dev):
    """The layer's own decode-kernel bank (convert-free: nothing to convert)."""
    return {"w13": moe.w13, "s13": moe.s13, "w2": moe.w2, "s2": moe.s2,
            "sms": torch.cuda.get_device_properties(dev).multi_processor_count}


def prepare(device) -> None:
    """Build the extension before capture."""
    _ext()
    if not _LOGGED:
        import logging

        _LOGGED.append(True)
        logging.getLogger(__name__).info("Muse SM90 prefill MoE on for M >= %d", WS_MIN_M)


def forward(moe, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor, norm_w: torch.Tensor,
            eps: float, weight_first: bool) -> torch.Tensor:
    from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
        fused_post_expert_norm_weighted_sum,
    )

    ext = _ext()
    dev = x.device
    bank = _bank_for(moe, dev)
    M = x.shape[0]
    ids = topk_ids.to(torch.int32)
    loc = ids - moe.ls
    local_ids = torch.where((loc >= 0) & (loc < NL), loc, torch.full_like(loc, -1)).contiguous()
    nv = M * TOP_K
    max_tiles = (nv + 127) // 128 + NL
    sorted_route = torch.empty((nv,), device=dev, dtype=torch.int32)
    tiles = torch.empty((max_tiles, 4), device=dev, dtype=torch.int32)
    num_tiles = torch.empty((2,), device=dev, dtype=torch.int32)
    done1 = torch.empty((max_tiles,), device=dev, dtype=torch.int32)
    bh = torch.empty(((nv + 4095) // 4096 * 32,), device=dev, dtype=torch.int32)
    ext.moe_prep(local_ids, sorted_route, tiles, num_tiles, done1, bh)
    xs = torch.empty((max_tiles * 64 * 128 * 64,), device=dev, dtype=torch.bfloat16)
    ext.moe_gather(x.contiguous(), sorted_route, tiles, num_tiles, xs, None, 0.0)
    inter = torch.empty((max_tiles * 64 * 128 * 64,), device=dev, dtype=torch.bfloat16)
    y = torch.empty((nv, H), device=dev, dtype=torch.bfloat16)
    ext.moe_ws(xs, inter, y, bank["w13"], bank["s13"], moe.gs13, bank["w2"], bank["s2"], moe.gs2,
               sorted_route, tiles, num_tiles, done1, bank["sms"])
    del xs, inter
    return fused_post_expert_norm_weighted_sum(
        y.view(M, TOP_K, H), topk_weights.to(torch.float32).contiguous(), norm_weight=norm_w.contiguous(), eps=eps,
        weight_first=weight_first, slot_expert_ids=local_ids)


__all__ = ["forward", "prepare", "threshold"]
