"""okc_nvfp4: sm_90a routed-expert kernel for Muse Spark's NVFP4 experts at decode / verify token counts.

The kernel (okc_v4d.cu) reads the Marlin-repacked tensors SGLang already holds (no second copy of the weights) and
produces the experts' post-norm weighted sum. try_run() returns None for every shape, dtype or device it does not
support, and the caller then runs stock Marlin unchanged. OKC_MOE=0 turns the whole path off.
"""
from __future__ import annotations

import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "okc_v4d.cu")
_MODS: dict = {}
_STATE = {"disabled": False}

# Token-count window (per GPU, i.e. rows of hidden_states) in which the kernel runs; outside it stock Marlin runs.
# Lower bound: below 64 tokens an active expert sees about 1-2 of the 8 token columns of an m16n8k16 tile, so the
# in-register weight dequant is amortised over almost no tokens and Marlin's own fused path does the same work.
_MIN_TOKENS = 64
# Upper bound: at 256 tokens each of the (at most 32) local experts holds about one full 8-column tile on average; above
# it the number of 8-token passes, and with it the number of times a weight tile is re-read, grows past what Marlin's
# batched GEMM pays. (The route kernel itself is one 1024-thread CTA: 8 * 256 expert slots = 2 per thread.)
_MAX_TOKENS = 256
_TOPK = 8  # expert slots per token; the kernel's route/finalize stages are written for 8
_META_INTS = 166  # must equal M_INTS in okc_v4d.cu (checked by test_layout.py and by the kernel's TORCH_CHECK)
_MAX_LOCAL_EXPERTS = 32  # one lane per expert in the route kernel's scan (a warp)
# K (hidden) and N (intermediate) tile granularity: gemm1 splits N into 64-wide gate/up tile pairs, gemm2 splits K into
# 128-wide pairs of 64-wide tiles, and each warp owns K/64 consecutive 16-row k-tiles.
_HIDDEN_MULTIPLE = 128
_INTER_MULTIPLE = 128


def _enabled() -> bool:
    return os.environ.get("OKC_MOE", "1") != "0" and not _STATE["disabled"]


def _is_sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def _eligible_tokens(num_tokens: int) -> bool:
    """Whether the kernel is used for this many tokens (the only place the token window is applied)."""
    return _MIN_TOKENS <= num_tokens <= _MAX_TOKENS


def _build(hidden: int, inter: int):
    """JIT-compile okc_v4d.cu for these dims (cached on disk by torch's extension builder)."""
    key = (hidden, inter)
    if key not in _MODS:
        from torch.utils.cpp_extension import load

        _MODS[key] = load(
            name=f"okc_v4d_k{hidden}_n{inter}",
            sources=[_SRC],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr",
                               f"-DOKC_K={hidden}", f"-DOKC_N={inter}"],
            verbose=False,
        )
    return _MODS[key]


def prebuild(hidden: int, inter: int) -> None:
    """Compile at model construction (before any CUDA graph capture); any failure disables the path."""
    if not _enabled() or not _is_sm90() or hidden % _HIDDEN_MULTIPLE or inter % _INTER_MULTIPLE:
        return
    try:
        _build(hidden, inter)
    except Exception as exc:  # noqa: BLE001
        _STATE["disabled"] = True
        logger.warning("okc_nvfp4 build failed, using stock Marlin: %s", exc)


def _supported(experts, hidden_states: torch.Tensor, topk_ids: torch.Tensor) -> bool:
    if not (_enabled() and hidden_states.is_cuda and _is_sm90()):
        return False
    t, k = hidden_states.shape
    w13, w2 = experts.w13_weight, experts.w2_weight
    inter = w2.shape[1] * 16
    return (
        hidden_states.dtype == torch.bfloat16
        and _eligible_tokens(t)
        and topk_ids.shape[1] == _TOPK
        and experts.num_local_experts <= _MAX_LOCAL_EXPERTS
        and w13.dtype == torch.int32
        and experts.w13_weight_scale_2.dtype == torch.bfloat16
        and experts.w2_weight_scale_2.dtype == torch.bfloat16
        and w13.shape[1] * 16 == k
        and w13.shape[2] == 4 * inter
        and w2.shape[2] == 2 * k
        and (k, inter) in _MODS  # built by prebuild(); never compile inside a graph capture
    )


def try_run(experts, hidden_states: torch.Tensor, topk_scores: torch.Tensor, topk_ids: torch.Tensor) -> Optional[torch.Tensor]:
    """Return the experts' output [T, hidden] (bf16), or None when the caller must run stock Marlin."""
    if not _supported(experts, hidden_states, topk_ids):
        return None
    t, k = hidden_states.shape
    inter_size = experts.w2_weight.shape[1] * 16
    dev = hidden_states.device
    out = torch.empty((t, k), dtype=torch.bfloat16, device=dev)
    inter = torch.empty((t * _TOPK, inter_size), dtype=torch.bfloat16, device=dev)
    y = torch.empty((t * _TOPK, k), dtype=torch.bfloat16, device=dev)
    ibuf = torch.empty(_META_INTS + 2 * _TOPK * t, dtype=torch.int32, device=dev)  # route metadata, row_tok, slot_row
    _MODS[(k, inter_size)].run(
        hidden_states.contiguous(),
        topk_ids.to(torch.int32).contiguous(),
        topk_scores.to(torch.float32).contiguous(),
        experts.w13_weight,
        experts.w13_weight_scale,
        experts.w13_weight_scale_2.reshape(-1),
        experts.w2_weight,
        experts.w2_weight_scale,
        experts.w2_weight_scale_2.reshape(-1),
        experts._post_expert_norm_weight.contiguous(),
        out,
        inter,
        y,
        ibuf,
        experts.local_expert_offset,
        experts.num_local_experts,
        experts._post_expert_norm_eps,
        int(experts._post_expert_norm_weight_first),
    )
    return out
