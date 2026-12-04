"""Routed NVFP4 experts of Muse Spark for prompt-sized batches on SM90.

Runs the Marlin GEMM1, SwiGLU, Marlin GEMM2 chain as one persistent grouped kernel
(``muse_spark/prefill_experts.cuh``). Each call first rewrites this rank's experts from
Marlin's bank into the kernel's weight blocks, so Marlin keeps its own tensors and still
serves every other batch size.

Supported shape only: hidden = intermediate = 4096, 32 local experts, top-8 routing,
BF16 activations. Memory: the weight blocks take 864 MiB per GPU. ``allocate`` reserves
them at load time, before the KV cache is sized, for the layers that use the kernel;
``release`` frees them once no layer on that GPU does.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Hashable, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
    fused_post_expert_norm_weighted_sum,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# The shapes the kernel is built for; its launchers check them.
HIDDEN = 4096
INTERMEDIATE = 4096
LOCAL_EXPERTS = 32
TOP_K = 8
_KS, _WBLK = 64, 4608
_TILE_SLACK = 64
_PAD_ROWS_PER_EXPERT = 256
# Remainder tiles of 160 and 192 rows as well, from this many tokens (tuned on H200).
_FINE_MIN_TOKENS = 2048
# nvfp4_marlin_process_global_scale stores BF16 global scales times 2^119.
_GLOBAL_SCALE_UNBIAS = 2.0**-119
# The kernel decodes a block scale exactly only if it is a positive normal E4M3 value.
_MIN_NORMAL_E4M3 = 0x08

# One layer's weight blocks, 864 MiB per GPU, reused by every layer: one GPU runs its
# layers one after another on one stream. _HOLDERS: the layers using them, per GPU.
_BLOCKS: dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}
_HOLDERS: dict[torch.device, set] = {}


def _device_key(device: torch.device) -> torch.device:
    """``cuda`` and ``cuda:N`` are one GPU: key per-GPU state by the explicit index."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_spark_prefill_experts",
        cuda_files=["muse_spark/prefill_experts.cuh"],
        cuda_wrappers=[
            ("convert", "muse_spark_prefill_convert"),
            ("gather", "muse_spark_prefill_gather"),
            ("experts", "muse_spark_prefill_experts"),
        ],
    )


@cache_once
def marlin_scale_lut() -> torch.Tensor:
    """Marlin's stored scale byte -> E4M3 byte.

    0 where no non-negative E4M3 scale lands.
    """
    from sglang.srt.layers.quantization.marlin_utils_fp4 import (
        nvfp4_marlin_process_scales,
    )

    e4m3 = torch.arange(0x7F, dtype=torch.uint8)  # 0x7F is NaN
    # Four equal values per group make nvfp4_marlin_process_scales' [0, 2, 1, 3]
    # shuffle a no-op.
    scales = e4m3.view(torch.float8_e4m3fn).to(torch.bfloat16).repeat_interleave(4)
    marlin = nvfp4_marlin_process_scales(scales.view(1, -1)).view(torch.uint8)[0, ::4]
    lut = torch.zeros(256, dtype=torch.uint8)
    lut[marlin.long()] = e4m3
    return lut


def _device_lut(device: torch.device) -> torch.Tensor:
    return _lut_on(_device_key(device))


@cache_once
def _lut_on(device: torch.device) -> torch.Tensor:
    return marlin_scale_lut().to(device)


@torch.no_grad()
def bank_supported(*, w13_scale: torch.Tensor, w2_scale: torch.Tensor) -> bool:
    """Whether every block scale of the local experts is a positive normal E4M3 value.

    Counts the scale bytes per expert (a 256-bin histogram), so no index tensor the size
    of the bank is built.
    """
    exact = (marlin_scale_lut() >= _MIN_NORMAL_E4M3).to(w13_scale.device)
    for scales in (w13_scale, w2_scale):
        for expert in scales[:LOCAL_EXPERTS]:
            present = (
                torch.bincount(expert.reshape(-1).view(torch.uint8), minlength=256) > 0
            )
            if bool((present & ~exact).any()):
                return False
    return True


def allocate(device: torch.device, holder: Hashable) -> None:
    """Compile the kernels; reserve ``device``'s weight blocks for layer ``holder``.

    Runs at load time, before the KV cache is sized: a first compile or allocation
    inside a forward pass could trip the watchdog.
    """
    key = _device_key(device)
    _jit_module()
    _device_lut(key)
    if key not in _BLOCKS:
        _BLOCKS[key] = (
            torch.empty((LOCAL_EXPERTS, 64, _KS, _WBLK), dtype=torch.uint8, device=key),
            torch.empty((LOCAL_EXPERTS, 32, _KS, _WBLK), dtype=torch.uint8, device=key),
        )
    _HOLDERS.setdefault(key, set()).add(holder)


def release(device: torch.device, holder: Hashable) -> None:
    """Drop ``holder``'s claim; the blocks are freed with the last claim."""
    key = _device_key(device)
    holders = _HOLDERS.get(key)
    if holders is None:
        return
    holders.discard(holder)
    if not holders:
        del _HOLDERS[key]
        _BLOCKS.pop(key, None)


def local_routes(
    topk_ids: torch.Tensor, local_expert_offset: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Local expert per route, the route's rank among that expert's routes, counts.

    A route to an expert off this rank gets local expert -1.
    """
    lid = topk_ids.to(torch.int32) - local_expert_offset
    local = (lid >= 0) & (lid < LOCAL_EXPERTS)
    lid = torch.where(local, lid, -1)
    key = torch.where(local, lid, LOCAL_EXPERTS).flatten().long()
    order = torch.argsort(key, stable=True)
    # scatter_add_ rather than bincount: bincount reads its length on the host, a
    # sync per layer.
    counts = torch.zeros(LOCAL_EXPERTS + 1, dtype=torch.long, device=key.device)
    counts.scatter_add_(0, key, torch.ones_like(key))
    starts = torch.cumsum(counts, 0) - counts
    pos = torch.empty_like(key)
    pos[order] = torch.arange(key.numel(), device=key.device) - starts[key[order]]
    return (
        lid.contiguous(),
        pos.view(lid.shape).to(torch.int32),
        counts[:LOCAL_EXPERTS].to(torch.int32),
    )


def _unbiased(global_scale: torch.Tensor) -> torch.Tensor:
    # Read live on every call, so in-place weight updates are picked up (32 values).
    return (global_scale[:LOCAL_EXPERTS].float() * _GLOBAL_SCALE_UNBIAS).contiguous()


def prefill_experts(
    *,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_scores: torch.Tensor,
    w13_weight: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    local_expert_offset: int,
    norm_weight: torch.Tensor,
    eps: float,
    weight_first: bool,
    scattered_words: bool = False,
) -> torch.Tensor:
    """``[T, 4096]`` BF16: post-expert-normed, route-weighted sum over local experts.

    Takes the layer's Marlin NVFP4 tensors as they are now (codes, block scales and
    global scales are all read on this call). ``allocate`` must have run for this GPU.
    ``scattered_words``: the codes are in ``scatter_marlin_words`` order (the decode
    expert kernel's bank).
    """
    module = _jit_module()
    device = hidden_states.device
    num_tokens = hidden_states.shape[0]
    w13, w2 = _BLOCKS[_device_key(device)]
    module.convert(
        w13_weight,
        w13_scale,
        w2_weight,
        w2_scale,
        _device_lut(device),
        w13,
        w2,
        int(scattered_words),
    )
    lid, pos, counts = local_routes(topk_ids, local_expert_offset)
    max_rows = num_tokens * TOP_K + LOCAL_EXPERTS * _PAD_ROWS_PER_EXPERT
    max_tiles = num_tokens * TOP_K // 32 + _TILE_SLACK
    xt = torch.empty((max_rows, HIDDEN), dtype=torch.bfloat16, device=device)
    inter = torch.empty_like(xt)
    # GEMM2 writes a token tile's rows only after every GEMM1 n-tile of that tile has
    # read them, so y can reuse xt's bytes (1.1 GB less at 16K tokens).
    y = xt
    rrow = torch.empty((num_tokens, TOP_K), dtype=torch.int32, device=device)
    ntiles = torch.empty((1,), dtype=torch.int32, device=device)
    tiles = torch.empty((max_tiles, 4), dtype=torch.int32, device=device)
    work = torch.zeros((1 + max_tiles,), dtype=torch.int32, device=device)
    module.gather(
        hidden_states.contiguous(),
        lid,
        pos,
        counts,
        xt,
        rrow,
        tiles,
        ntiles,
        int(num_tokens >= _FINE_MIN_TOKENS),
    )
    module.experts(
        w13,
        w2,
        xt,
        inter,
        y,
        tiles,
        ntiles,
        _unbiased(w13_global_scale),
        _unbiased(w2_global_scale),
        work,
    )
    return fused_post_expert_norm_weighted_sum(
        y,
        topk_scores,
        norm_weight=norm_weight,
        eps=eps,
        weight_first=weight_first,
        slot_rows=rrow,
    )
