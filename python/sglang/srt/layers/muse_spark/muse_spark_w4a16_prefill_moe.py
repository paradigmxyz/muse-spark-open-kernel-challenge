"""Large-batch (prefill) W4A16 MoE for Muse Spark's NVFP4 routed experts on Hopper.

Numerics: weights dequantized exactly to BF16 and FP32 accumulation, as in
Marlin. The FP32 global scale multiplies the FP32 accumulators (Marlin rounds
each GEMM result to BF16 and then multiplies it by a BF16 global scale), SwiGLU
reads those FP32 values, its output and the expert outputs are rounded to BF16,
and the post-expert RMSNorm and the top-k weighted sum run in FP32. Every
route to a local expert is computed.

Scope: layers repacked for the streaming kernel (SM90, 32 local experts of
hidden and intermediate size 4096, top-8), batches of at least ``MIN_TOKENS``
tokens.
"""

from __future__ import annotations

import threading
from pathlib import Path

import torch

from sglang.srt.layers.muse_spark import muse_spark_w4a16_stream_moe as stream_moe

HIDDEN_SIZE = 4096
TOP_K = 8
# Tokens per launch (one --chunked-prefill-size chunk). Scratch is sized for the
# worst case of every route local (16 KB per route): at most 2.2 GB for 16384
# tokens, from the caching allocator (the graph pool under capture); Marlin's
# intermediates for the same chunk take 3 GB.
MAX_TOKENS_PER_LAUNCH = 16384
_ROUTE_TILE = 128

_KERNEL_PATH = (
    Path(__file__).resolve().parents[3]
    / "kernels"
    / "jit"
    / "csrc"
    / "moe"
    / "muse_spark_w4a16_prefill_moe.cu"
)
_CPP_DECL = (
    "void prefill_moe_fwd(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13p,"
    " torch::Tensor w2p, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor nw, int64_t lo,"
    " torch::Tensor xs, torch::Tensor inter, torch::Tensor ss, torch::Tensor off_of, torch::Tensor done,"
    " torch::Tensor meta, torch::Tensor cnt, torch::Tensor out);"
)

_modules = {}
_module_lock = threading.Lock()


def _load_module(sc6: bool):
    """The kernels for the streaming tiles with 8-bit (``sc6=False``) or 6-bit block scales."""
    with _module_lock:
        if sc6 not in _modules:
            from torch.utils.cpp_extension import load_inline

            _modules[sc6] = load_inline(
                name="sglang_muse_spark_w4a16_prefill_moe" + ("_sc6" if sc6 else ""),
                cpp_sources=_CPP_DECL,
                cuda_sources=_KERNEL_PATH.read_text(),
                functions=["prefill_moe_fwd"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", f"-DMUSE_SC6={int(sc6)}"],
                verbose=False,
            )
    return _modules[sc6]


# Up to one streaming launch (1024 tokens) the streaming kernel is faster.
MIN_TOKENS = 1025


def prepare(layer) -> None:
    """Build the kernels ahead of the first prefill (called once per repacked layer)."""
    _load_module(stream_moe.uses_sc6(layer))


def applies(layer, num_tokens: int) -> bool:
    """Whether this batch of a streaming-repacked layer runs here instead of the streaming kernel."""
    return num_tokens >= MIN_TOKENS and getattr(layer, "use_stream_moe", False)


class _Counters:
    """Per-device routing counters; the kernels leave them zeroed for the next call."""

    def __init__(self, device: torch.device):
        self.cnt = torch.zeros((64,), dtype=torch.int32, device=device)
        self.meta = torch.zeros((256,), dtype=torch.int32, device=device)


_counters_by_device: dict = {}


def _counters(device: torch.device) -> _Counters:
    key = torch.device(device).index
    counters = _counters_by_device.get(key)
    if counters is None:
        counters = _Counters(torch.device(device))
        _counters_by_device[key] = counters
    return counters


def forward(
    layer,
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    norm_weight: torch.Tensor,
) -> torch.Tensor:
    """sum over local routes of weight * post_norm(expert(x)), BF16 [M, hidden].

    Same contract as ``muse_spark_w4a16_stream_moe.forward``: ``hidden_states``
    is the pre-expert-normed BF16 input, ``topk_ids`` global expert ids and
    ``norm_weight`` the post-expert norm's effective weight.
    """
    num_tokens = hidden_states.shape[0]
    device = hidden_states.device
    out = torch.empty((num_tokens, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
    if num_tokens == 0:
        return out
    module = _load_module(stream_moe.uses_sc6(layer))
    counters = _counters(device)
    x = hidden_states.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    weights = topk_weights.to(torch.float32).contiguous()
    cached = getattr(layer, "_prefill_norm_weight", None)
    if cached is None or cached[0] is not norm_weight:
        cached = (norm_weight, norm_weight.float().contiguous())
        layer._prefill_norm_weight = cached
    nw = cached[1]
    piece = min(num_tokens, MAX_TOKENS_PER_LAUNCH)
    slots = TOP_K * piece + 384
    xs = torch.empty((slots, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
    inter = torch.empty((64 * slots * 128,), dtype=torch.uint8, device=device)
    ss = torch.empty((slots, 32), dtype=torch.float32, device=device)
    off_of = torch.empty((piece, TOP_K), dtype=torch.int32, device=device)
    done = torch.empty((TOP_K * piece // _ROUTE_TILE + 64,), dtype=torch.int32, device=device)
    # Expert relocation's route counts of this rank's slots (ExpertPlacement.counts).
    counts = getattr(layer, "route_counts", None)
    for start in range(0, num_tokens, piece):
        end = min(num_tokens, start + piece)
        module.prefill_moe_fwd(
            x[start:end],
            ids[start:end],
            weights[start:end],
            layer.stream_w13,
            layer.stream_w2,
            layer.stream_gs13,
            layer.stream_gs2,
            nw,
            layer.local_expert_offset,
            xs,
            inter,
            ss,
            off_of,
            done,
            counters.meta,
            counters.cnt,
            out[start:end],
        )
        if counts is not None:  # meta[:32] = this launch's routes per local expert
            counts += counters.meta[: counts.numel()]
    return out


__all__ = ["applies", "forward", "prepare"]
