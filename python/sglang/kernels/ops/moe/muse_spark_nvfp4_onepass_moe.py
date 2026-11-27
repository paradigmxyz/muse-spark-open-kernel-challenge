"""One-pass NVFP4 (W4A16) routed experts for Muse Spark on Hopper.

Both expert projections of a decode- or verify-sized forward as one launch of
persistent thread blocks, reading the Marlin-repacked weights in place in the
split layout with interleaved gate/up rows. Same operands, FP32 accumulation,
BF16 global scale and SwiGLU as the Marlin path (``moe_wna16_marlin_gemm`` and
``silu_and_mul``). See ``jit/csrc/muse_spark/nvfp4_onepass_moe.cuh``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Must match the constants in nvfp4_onepass_moe.cuh.
_SIZE = 4096
_MAX_EXPERTS = 256
_META_HEADER = 16
# Forwards of up to this many routes are planned (512 tokens at top-k 8). The
# route kernel keeps, in shared memory, a bitmask over the routes and its
# running counts per local expert (6 bytes per expert and 32 routes) beside two
# tables of _MAX_EXPERTS ints: 194 KB at both limits, of a Hopper block's 227.
_MAX_ROUTES = 4096
_CHUNK_ROUTES = 48  # routes per chunk
_SPLIT_MAX = 96  # flags of the units cut in two (kSplitMax)
# Four 128-thread blocks per SM leave 128 registers per thread.
_BLOCKS_PER_SM = 4


@cache_once
def prepare_onepass_module():
    """Build or reuse the module, also before split-layout repacking."""
    return load_jit(
        "muse_spark_nvfp4_onepass_moe",
        cuda_files=["muse_spark/nvfp4_onepass_moe.cuh"],
        extra_cuda_cflags=["--maxrregcount=128"],
        cuda_wrappers=[
            ("route", "muse_spark_nvfp4_onepass_route"),
            ("gemm", "muse_spark_nvfp4_onepass_gemm"),
        ],
    )


@cache_once
def _num_sms(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def onepass_layer_supported(
    device, size_k, size_n, num_local_experts
):
    """Whether the kernel can serve a layer: Hopper only, and Muse Spark's
    expert shapes (hidden ``size_k``, intermediate ``size_n``)."""
    return (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device) == (9, 0)
        and size_k == size_n == _SIZE
        and 0 < num_local_experts <= _MAX_EXPERTS
    )


def onepass_supported(topk_ids):
    """Whether a forward of such a layer is within the route plan's range."""
    return 0 < topk_ids.numel() <= _MAX_ROUTES


def onepass_route(
    topk_ids,
    local_expert_offset,
    num_local_experts,
):
    """Plan a forward from its routing alone.

    Returns ``(config, meta, local_topk_ids)``: the launch
    configuration, the plan ``onepass_gemm`` follows, and each route's local
    expert (-1 for another rank's), shaped as ``topk_ids``. The plan lists an
    expert's routes in route order, so the same routing always gives the same
    plan, and the forward the same bits.
    """
    numel = topk_ids.numel()
    max_chunks = numel // _CHUNK_ROUTES + num_local_experts + 1
    device = topk_ids.device
    meta = torch.empty(
        _META_HEADER + 5 * max_chunks + numel + _SPLIT_MAX,
        dtype=torch.int32,
        device=device,
    )
    local_topk_ids = torch.empty_like(topk_ids)
    prepare_onepass_module().route(
        topk_ids.reshape(-1),
        meta,
        local_topk_ids.view(-1),
        local_expert_offset,
        num_local_experts,
        max_chunks,
    )
    return ("onepass", max_chunks), meta, local_topk_ids


def onepass_gemm(
    hidden_states,
    config,
    meta,
    top_k,
    w13,
    w13_scales,
    w13_global_scale,
    w2,
    w2_scales,
    w2_global_scale,
):
    """The expert outputs ``[tokens, top_k, hidden]`` of the planned forward.

    Rows of routes that other ranks own are left undefined, as on the Marlin
    path; finalization skips them.
    """
    max_chunks = config[1]
    num_tokens, size = hidden_states.shape
    routes = num_tokens * top_k
    h = torch.empty(
        (routes, size), dtype=hidden_states.dtype, device=hidden_states.device
    )
    y = torch.empty(
        (routes, size), dtype=hidden_states.dtype, device=hidden_states.device
    )
    prepare_onepass_module().gemm(
        hidden_states,
        h,
        y,
        w13,
        w13_scales.view(torch.uint8),
        w13_global_scale,
        w2,
        w2_scales.view(torch.uint8),
        w2_global_scale,
        meta,
        top_k,
        max_chunks,
        _num_sms(hidden_states.device.index) * _BLOCKS_PER_SM,
    )
    return y.view(num_tokens, top_k, size)
