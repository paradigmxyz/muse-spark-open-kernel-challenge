"""Grouped W4A16 NVFP4 experts on Hopper: BF16 activations, exact FP4
dequantization, FP32 accumulation and BF16 global scale, as in Marlin.

Only split words, compact block scales and gate/up rows interleaved by eights
are supported (muse_spark_nvfp4_moe.py). Marlin layouts keep the Marlin kernel.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.jit.utils.arch import get_activation_cuda_cflags

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# _SORT_CHUNK and _TILE_COUNTERS must match nvfp4_prefill_gemm.cuh; kMaxExperts there counts groups.
_SORT_CHUNK = 4096
_MAX_EXPERTS = 64
_TILE_COUNTERS = 4
# Two CTAs per SM amortize weight streaming for medium route counts; larger
# forwards use wider tiles. Smaller forwards normally take other kernels.
_TILE_KERNEL_MIN_ROUTES = 4097
_TILE_KERNEL_MAX_ROUTES = 16384


@cache_once
def prepare_prefill_module():
    """Build or reuse the module, also before split-layout repacking."""
    return load_jit(
        "muse_spark_nvfp4_prefill_gemm",
        cuda_files=["muse_spark/nvfp4_prefill_gemm.cuh"],
        # The fused SwiGLU epilogue repeats the activation kernel's FP32 math, so
        # the module is built with that kernel's flags.
        extra_cuda_cflags=get_activation_cuda_cflags(),
        cuda_wrappers=[
            ("gemm", "muse_spark_nvfp4_prefill_gemm"),
            ("route_group", "muse_spark_nvfp4_prefill_route_group"),
            ("place", "muse_spark_nvfp4_prefill_place"),
            ("steal", "muse_spark_nvfp4_prefill_steal"),
            ("steal_plan", "muse_spark_nvfp4_prefill_steal_plan"),
            ("route_map", "muse_spark_nvfp4_prefill_route_map"),
        ],
    )


@cache_once
def _num_sms(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def nvfp4_prefill_supported(
    device, size_k, size_n, num_local_experts
):
    """Whether the kernels can serve a layer: Hopper only and shapes the tile
    layout covers. Its forwards need BF16 activations and contiguous, 16-byte
    aligned storage for the TMA copies, which the kernels check."""
    # K in multiples of 256: the kernels walk K four 64-K stages at a time. The
    # second projection's K is the first's N.
    return (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device) == (9, 0)
        and size_k % 256 == 0
        and size_n % 256 == 0
        and 0 < num_local_experts <= _MAX_EXPERTS
    )


def nvfp4_prefill_route_group(
    local_topk_ids, num_local_experts, share=(0, 0, 0)
):
    """Group routes by local expert: ``local_topk_ids`` is int32 ``[tokens,
    top_k]`` with -1 for other ranks' routes; the flat route indices of local
    expert ``e`` are ``sorted_routes[offsets[e]:offsets[e + 1]]``, and ``pos``
    (shaped like the ids) has each local route's index in ``sorted_routes``,
    -1 for the others. The entries of ``offsets`` past the group starts are
    the GEMM launches' work counters, zeroed here. ``share`` = (lo, hi, n): routes
    lo..hi of the first ``n`` experts get ``n`` more groups, in tiles of 256."""
    shift = num_local_experts
    num_local_experts += share[2]
    ids = local_topk_ids.reshape(-1)
    numel = ids.numel()
    device = ids.device
    grid = (numel + _SORT_CHUNK - 1) // _SORT_CHUNK
    cta_counts = torch.empty(grid * num_local_experts, dtype=torch.int32, device=device)
    offsets = torch.empty(
        num_local_experts + 1 + _TILE_COUNTERS, dtype=torch.int32, device=device
    )
    sorted_routes = torch.empty(numel, dtype=torch.int32, device=device)
    pos = torch.empty(numel, dtype=torch.int32, device=device)
    prepare_prefill_module().route_group(
        ids, cta_counts, offsets, sorted_routes, pos, num_local_experts, *share[:2], shift
    )
    return sorted_routes, offsets, pos.view_as(local_topk_ids)


def nvfp4_prefill_place(
    hidden_states,
    pos,
    gathered,
    skip=-1,
    norm_weight=None,
    eps=0.0,
):
    """The activations in the order of ``nvfp4_prefill_route_group``, one pass
    over the rows: ``gathered[pos[t, s]] = hidden_states[t]`` for the local
    routes. With ``norm_weight`` (BF16 ``[4096]``) each row is RMS-normalised on
    the way, ``rms_norm(hidden_states[t]) * norm_weight`` with the bits of the
    stock norm kernel (FlashInfer's, via ``sgl_kernel.rmsnorm``). A list of
    ``hidden_states``: equal runs of the rows, each read where it is, but ``skip``."""
    runs = hidden_states if isinstance(hidden_states, list) else [hidden_states]
    if norm_weight is None:
        norm_weight = gathered.view(-1)[:0]
    ptrs = torch.tensor([r.data_ptr() * (i * 8 // len(runs) != skip) for i, r in enumerate(runs)])
    prepare_prefill_module().place(runs[0], ptrs, pos, gathered, norm_weight, eps)


def nvfp4_prefill_steal(pairs, sel, ctas):
    """For every ``(ptrs, dst)``: ``dst[s]`` = block ``sel[s, 1]`` at address
    ``ptrs[sel[s, 0]]`` (>= 0). One launch of ``ctas`` CTAs per slot."""
    rows = [[*p.tolist(), d.data_ptr(), d[0].nbytes // 16] for p, d in pairs]
    prepare_prefill_module().steal(torch.tensor(rows), sel, ctas)


def nvfp4_prefill_steal_plan(ids, base, slots, rank):
    """For 8 ranks x 32 experts, return banded local ids, owners and weight slots.

    Bands use row % 16; ownership transfers routes without dropping them.
    """
    lmap = base.new_empty(16 * 258)
    own = torch.empty(16 * 258, dtype=torch.int64, device=ids.device)
    sel = base.new_empty((slots, 2))
    prepare_prefill_module().steal_plan(ids, base, lmap, own, sel, rank)
    return lmap, own, sel


def nvfp4_prefill_route_map(recv, lmap, own=None):
    """The gathered ``[rows, 16]`` (8 ids | 8 scores) as ids, scores, local ids and the
    ``[rows, 128]`` scatter mask."""
    n = len(recv)
    ids, scores, lids = (recv.new_empty((n, 8)) for _ in range(3))
    mask = torch.empty((n, 128), dtype=torch.uint8, device=recv.device)
    prepare_prefill_module().route_map(
        recv, lmap, lmap if own is None else own, ids, scores, lids, mask, 0 if own is None else 258
    )
    return ids, scores.view(torch.float32), lids, mask


def nvfp4_prefill_gemm(
    a,
    c,
    b_q_weight,
    b_scales,
    global_scale,
    sorted_routes,
    offsets,
    fuse_silu,
    launch_index,
    ctas=0,
):
    """The grouped expert projection ``y[i] = (a[i] @ W_expert(i)) * global_scale``
    (row ``i`` belongs to route ``sorted_routes[i]``). Without ``fuse_silu``,
    ``c[sorted_routes[i]] = y[i]``; with it ``c[i] = silu(gate(y[i])) * up(y[i])``,
    grouped. ``launch_index`` (0 or 1) names this launch of the route grouping's two.
    """
    prepare_prefill_module().gemm(
        a,
        c,
        b_q_weight,
        b_scales.view(torch.uint8),
        global_scale,
        sorted_routes,
        offsets,
        int(fuse_silu),
        launch_index,
        ctas or _num_sms(a.device.index),
        # tile_kernel instead of gemm_kernel: the same result bits.
        int(_TILE_KERNEL_MIN_ROUTES <= a.shape[0] <= _TILE_KERNEL_MAX_ROUTES),
    )
    return c
