"""Hopper (sm_90a) NVFP4 W4A16 routed experts for Muse Spark: one fused launch per MoE layer.

Computes ``out[t] = sum over t's local routes (e, g) of g * rmsnorm(expert_e(x[t]) * norm_w)`` from weights that
``muse_spark_hopper_nvfp4_repack`` laid out for the kernel; see ``muse_spark/hopper_nvfp4_moe.cuh`` for the design.
Batches up to ``SMALL_MAX_TOKENS`` run the small-batch kernel, up to ``BIG_MAX_TOKENS`` the large-batch (wgmma)
kernel, and anything larger is processed in ``BIG_MAX_TOKENS``-token chunks.

Buffer ownership stays with the caller: ``workspace_layout`` sizes the scratch tensors and one ``ctrl`` word array
(zeroed once) may be shared by every layer, since launches on a stream run one at a time.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HIDDEN_SIZE = 4096
INTERMEDIATE_SIZE = 4096
TOP_K = 8
MAX_LOCAL_EXPERTS = 32
CTRL_WORDS = 64
SMALL_MAX_TOKENS = 32
# Bounded by the kernel's int16 route ids and shared-memory routing tables.
BIG_MAX_TOKENS = 2048

# (routes per expert group, ring stages, CTAs per SM, half-tile mode) of the small-batch kernel. Half-tile
# items (the last field) shorten the tail of the smallest batches.
_SMALL_CONFIGS = {
    "d4": (8, 9, 1, 2),
    "d8": (8, 4, 2, 2),
    "t16": (16, 4, 2, 0),
    "t32": (32, 3, 2, 0),
}
# (routes per expert group, ring stages, CTAs per SM, finalize items per token) of the large-batch kernel. Groups
# of >= 3 token tiles use wgmma, so large groups are cheap; 56 routes once the routing tables of a large batch no
# longer leave room for two CTAs per SM with 64.
_BIG_CONFIGS = {"g64": (64, 2, 2, 1), "g56": (56, 2, 2, 1)}
# Largest batch that still fits two g64 CTAs per SM next to the routing tables; measured, not derived.
_G64_MAX_TOKENS = 448


def _small_config(num_tokens: int) -> str:
    if num_tokens <= 4:
        return "d4"
    if num_tokens <= 8:
        return "d8"
    if num_tokens <= 16:
        return "t16"
    return "t32"


def _big_config(num_tokens: int) -> str:
    return "g64" if num_tokens <= _G64_MAX_TOKENS else "g56"


@cache_once
def _jit_module() -> Module:
    wrappers = []
    for name, cfg in _SMALL_CONFIGS.items():
        wrappers.append((f"small_{name}", "MuseSparkHopperMoeSmall<{}, {}, {}, {}>::run".format(*cfg)))
    for name, cfg in _BIG_CONFIGS.items():
        wrappers.append((f"big_{name}", "MuseSparkHopperMoeBig<{}, {}, {}, {}>::run".format(*cfg)))
    return load_jit(
        "muse_spark_hopper_nvfp4_moe",
        cuda_files=["muse_spark/hopper_nvfp4_moe.cuh"],
        cuda_wrappers=wrappers,
        extra_cuda_cflags=["-O3"],
    )


def load_module() -> Module:
    """Compile (or load from the JIT cache) the kernels; call before CUDA graph capture."""
    return _jit_module()


def workspace_layout(max_tokens: int) -> Dict[str, Tuple[Tuple[int, ...], torch.dtype]]:
    """Name -> (shape, dtype) of the scratch tensors a launch of up to ``max_tokens`` tokens needs.

    ``max_tokens`` is capped at ``BIG_MAX_TOKENS``; larger batches reuse the buffers chunk by chunk.
    """
    rows = min(max_tokens, BIG_MAX_TOKENS) * TOP_K
    ntok = _BIG_CONFIGS["g56"][0]
    groups = MAX_LOCAL_EXPERTS + -(-rows // ntok)
    image_bytes = groups * (INTERMEDIATE_SIZE // 256) * (ntok // 8) * 4096
    return {
        "inter": ((rows, INTERMEDIATE_SIZE), torch.bfloat16),
        "y": ((rows, HIDDEN_SIZE), torch.float32),
        "ssp": ((rows, 256), torch.float32),
        "ximg": ((image_bytes,), torch.uint8),
        "iimg": ((image_bytes,), torch.uint8),
        "ctrl": ((CTRL_WORDS,), torch.int32),
    }


def fused_experts(
    hidden_states: torch.Tensor,  # [M, 4096] bf16
    topk_ids: torch.Tensor,  # [M, 8] int32, global expert ids
    topk_weights: torch.Tensor,  # [M, 8] fp32
    w13: torch.Tensor,  # [E_local, bytes] uint8, repacked
    w2: torch.Tensor,  # [E_local, bytes] uint8, repacked
    gs13: torch.Tensor,  # [E_local] fp32, global scale * 256
    gs2: torch.Tensor,  # [E_local] fp32, global scale * 256
    norm_weight: torch.Tensor,  # [4096] fp32, effective post-expert norm weight
    workspace: Dict[str, torch.Tensor],
    *,
    local_expert_offset: int,
    eps: float,
) -> torch.Tensor:
    """Post-expert-normed, top-k-weighted sum of the local experts' outputs; zeros for rows without local routes."""
    module = _jit_module()
    num_tokens = hidden_states.shape[0]
    out = torch.empty_like(hidden_states)
    num_local = w13.shape[0]
    for begin in range(0, num_tokens, BIG_MAX_TOKENS):
        end = min(begin + BIG_MAX_TOKENS, num_tokens)
        _launch(
            module,
            hidden_states[begin:end],
            topk_ids[begin:end],
            topk_weights[begin:end],
            w13,
            w2,
            gs13,
            gs2,
            norm_weight,
            workspace,
            out[begin:end],
            local_expert_offset,
            num_local,
            eps,
        )
    return out


def _launch(
    module, x, ids, topk_w, w13, w2, gs13, gs2, norm_weight, ws, out, local_expert_offset, num_local, eps
) -> None:
    num_tokens = x.shape[0]
    common = (w13, w2, gs13, gs2, x, ids, topk_w, norm_weight, ws["inter"], ws["y"], ws["ssp"], out, ws["ctrl"])
    if num_tokens <= SMALL_MAX_TOKENS:
        getattr(module, f"small_{_small_config(num_tokens)}")(*common, local_expert_offset, num_local, eps)
    else:
        getattr(module, f"big_{_big_config(num_tokens)}")(
            *common, ws["ximg"], ws["iimg"], local_expert_offset, num_local, eps
        )
