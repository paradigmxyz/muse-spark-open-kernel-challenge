"""Stream NVFP4 (W4A16) routed experts for Muse Spark on Hopper, for forwards
of up to 32 tokens: the numerics of the Marlin path (``moe_wna16_marlin_gemm``
and ``silu_and_mul``). See ``jit/csrc/muse_spark/nvfp4_stream_moe.cuh``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Must match the constants in nvfp4_stream_moe.cuh.
_SLOTS = 8
_MAX_ROUTES = 256
# Forwards of up to this many tokens take this kernel (at top-k 8, the plan
# kernel's _MAX_ROUTES); above that, the one-pass kernel is tried.
_MAX_TOKENS = 32
_META_HEADER = 1
# The launch plan: one block of 16 warps per SM in both launches, so that an
# SM's warps share one window of activation rows and a run of units twice as
# long as two blocks of 8 would each have (runs are whole units, and the SM
# with the longest run ends the launch).
_WARPS = 16
# An SM's registers allow a block of 512 threads 128 a thread. The kernels
# are built to a lower cap: left to itself the compiler takes 112 and 122,
# capped at 102 it takes 95 for both without spilling, which measured faster.
_MAX_REGISTERS = 102


@cache_once
def prepare_stream_module():
    """Build or reuse the module, also before split-layout repacking."""
    return load_jit(
        "muse_spark_nvfp4_stream_moe",
        cuda_files=["muse_spark/nvfp4_stream_moe.cuh"],
        extra_cuda_cflags=[f"--maxrregcount={_MAX_REGISTERS}"],
        cuda_wrappers=[
            ("route", "muse_spark_nvfp4_stream_route"),
            ("gemm", "muse_spark_nvfp4_stream_gemm"),
        ],
    )


@cache_once
def _num_sms(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def stream_supported(topk_ids):
    """Forwards of at most ``_MAX_TOKENS`` tokens of a layer the one-pass
    kernel serves (``onepass_layer_supported``). An expert with more than
    ``_SLOTS`` routes gets a chunk, and a pass over its weights, per
    ``_SLOTS`` of them."""
    return topk_ids.shape[0] <= _MAX_TOKENS and 0 < topk_ids.numel() <= _MAX_ROUTES


def stream_route(
    topk_ids,
    local_expert_offset,
    num_local_experts,
):
    """Plan a forward from its routing: ``(config, meta, local_topk_ids)``,
    the last each route's local expert (-1 for another rank's)."""
    numel = topk_ids.numel()
    meta = torch.empty(
        _META_HEADER + 2 * numel, dtype=torch.int32, device=topk_ids.device
    )
    local_topk_ids = torch.empty_like(topk_ids)
    prepare_stream_module().route(
        topk_ids.reshape(-1),
        meta,
        local_topk_ids.view(-1),
        topk_ids.shape[1],
        local_expert_offset,
        num_local_experts,
    )
    return ("stream",), meta, local_topk_ids


def stream_gemm(
    hidden_states,
    meta,
    top_k,
    w13,
    w13_scales,
    w13_global_scale,
    w2,
    w2_scales,
    w2_global_scale,
):
    """The expert outputs ``[tokens, top_k, hidden]`` of the planned forward
    (rows of other ranks' routes undefined, as on the Marlin path)."""
    num_tokens, size = hidden_states.shape
    routes = num_tokens * top_k
    h = torch.empty(
        (routes, size), dtype=hidden_states.dtype, device=hidden_states.device
    )
    y = torch.empty(
        (routes, size), dtype=hidden_states.dtype, device=hidden_states.device
    )
    prepare_stream_module().gemm(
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
        _num_sms(hidden_states.device.index),
        _WARPS,
    )
    return y.view(num_tokens, top_k, size)
