"""Single-pass router logits for MuseSpark v1.2 decode and verify.

``x @ w.T`` for bf16 activations and the fp32 router weight in its checkpoint
layout ``[experts, hidden]``, without dropping a bit of the fp32 weight: each
weight is split in registers into three bf16 terms that sum to it exactly and
the products are accumulated in fp32 on tensor cores. The weight is read once,
as fp32, in one launch at every token count up to MAX_TOKENS; larger batches
use the GEMM.

Up to FP32_MAX_TOKENS tokens ``x`` may be fp32, the router's input before it is
rounded to bf16: it is split into three exact bf16 terms like the weight, and
every pair of terms is multiplied, so the logits are about as accurate as an
fp32 GEMM's (see the kernel's header).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_TOKENS = 256
# An fp32 x (the router's input before it is rounded to bf16) is taken up to this
# many tokens: one 8-token MMA tile per CTA, which keeps the kernel's fp32 path
# in registers.
FP32_MAX_TOKENS = 8
_TILE_TOKENS = 8
_TILE_EXPERTS = 16
_WARP_K = 128
_MAX_WARPS = 16
_TERMS = 3

_workspaces: Dict[torch.device, torch.Tensor] = {}


# Up to this many 8-token tiles per block (the router runs beside the pooler
# GEMM), a block parks its weight slice in shared memory ahead of its PDL wait:
# 128 KB for a block of 16 warps. Wider blocks (from 65 tokens, where the
# router runs only if the pooler and the router are not one GEMM) keep the
# slice in registers.
_PARK_MAX_TILES = 4


@cache_once
def _jit_module(
    hidden_size, tiles, split_x, park, warps
):
    args = make_cpp_args(
        hidden_size, tiles, warps, _TERMS, split_x, is_arch_support_pdl(), park
    )
    return load_jit(
        "muse_spark_router_single_pass",
        *args,
        cuda_files=["muse_spark/router_single_pass.cuh"],
        cuda_wrappers=[("run", f"MuseSparkRouterGemm<{args}>::run")],
    )


def _warps(tiles):
    """Warps per CTA, each on 128 of the hidden size.

    Up to 16 while the warps' partial sums fit in 32 KB of shared memory:
    fewer, wider CTAs share fewer SMs with the pooler GEMM the router overlaps.
    """
    return min(_MAX_WARPS, 64 // tiles)


def _token_tiles(num_tokens):
    """8-token MMA tiles per CTA; each chunk of that many tokens takes its own CTAs.

    Two 32-token chunks of 16-warp CTAs beat one 64-token chunk of 8-warp CTAs,
    so 64-token chunks only start above 64 tokens.
    """
    for tiles, max_tokens in ((1, 8), (2, 16), (4, 64)):
        if num_tokens <= max_tokens:
            return tiles
    return 8


def _workspace(
    hidden_size, num_experts, device
):
    # One workspace per device: launches on it are serialized by the stream order.
    split_k = hidden_size // (_warps(8) * _WARP_K)
    counters = (num_experts // _TILE_EXPERTS) * (MAX_TOKENS // _TILE_TOKENS)
    size = split_k * MAX_TOKENS * num_experts + counters
    ws = _workspaces.get(device)
    if ws is None or ws.numel() < size:
        ws = torch.zeros(size, dtype=torch.float32, device=device)
        _workspaces[device] = ws
    return ws


def router_gemm_supported(x, w):
    max_tokens = FP32_MAX_TOKENS if x.dtype == torch.float32 else MAX_TOKENS
    return (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float32)
        and w.dtype == torch.float32
        and x.dim() == 2
        and w.dim() == 2
        and 1 <= x.shape[0] <= max_tokens
        and x.shape[1] == w.shape[1]
        and x.shape[1] % (_MAX_WARPS * _WARP_K) == 0
        and w.shape[0] % _TILE_EXPERTS == 0
        and x.is_contiguous()
        and w.is_contiguous()
        # 16-byte vector loads of both.
        and x.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0
        and x.device == w.device
    )


def router_gemm(
    x,
    w,
    out=None,
):
    """fp32 ``x @ w.T`` for fp32 ``w: [N, K]`` and ``x: [T, K]``, bf16 (T <= MAX_TOKENS)
    or fp32 (T <= FP32_MAX_TOKENS)."""
    assert router_gemm_supported(x, w)
    num_tokens, hidden_size = x.shape
    num_experts = w.shape[0]
    if out is None:
        out = torch.empty(num_tokens, num_experts, dtype=torch.float32, device=x.device)
    tiles = _token_tiles(num_tokens)
    park = is_arch_support_pdl() and tiles <= _PARK_MAX_TILES
    _jit_module(hidden_size, tiles, x.dtype == torch.float32, park, _warps(tiles)).run(
        x, w, out, _workspace(hidden_size, num_experts, x.device)
    )
    return out
