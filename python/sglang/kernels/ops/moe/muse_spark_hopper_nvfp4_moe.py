# SPDX-License-Identifier: Apache-2.0
"""Hopper (SM90a) WGMMA grouped NVFP4 x BF16 MoE wrapper for Muse Spark."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import TYPE_CHECKING, Any, Optional

import torch
from torch import nn

from sglang.kernels.jit.utils import (
    cache_once,
    get_activation_cuda_cflags,
    load_jit,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_T_STATIC_MAX = 512
_T_PREFILL_WORKSPACE_CAP = 16384


@dataclass
class _HopperMoeWorkspace:
    max_t: int
    zbuf: torch.Tensor
    lid: torch.Tensor
    pos: torch.Tensor
    rrow: torch.Tensor
    offsets: torch.Tensor
    rows: torch.Tensor
    tiles: torch.Tensor
    ntiles: torch.Tensor
    xt: torch.Tensor
    inter: torch.Tensor
    y: torch.Tensor


_DEVICE_INFO: dict[int, tuple[int, int]] = {}
_STATIC_WORKSPACES: dict[int, _HopperMoeWorkspace] = {}
_EAGER_OVERFLOW_WORKSPACES: dict[int, _HopperMoeWorkspace] = {}


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_spark_hopper_nvfp4_moe",
        cuda_files=["muse_spark/hopper_nvfp4_moe.cuh"],
        cuda_wrappers=[
            ("init_device", "MuseSparkHopperNvFp4Moe::init_device"),
            ("repack", "MuseSparkHopperNvFp4Moe::repack"),
            ("forward_fast", "MuseSparkHopperNvFp4Moe::forward<true>"),
            ("forward_slow", "MuseSparkHopperNvFp4Moe::forward<false>"),
        ],
        extra_cuda_cflags=get_activation_cuda_cflags(),
    )


def _device_index(device: torch.device) -> int:
    return int(device.index) if device.index is not None else torch.cuda.current_device()


def _device_launch_info(dev_idx: int) -> tuple[int, int]:
    info = _DEVICE_INFO.get(dev_idx)
    if info is None:
        packed = int(_jit_module().init_device(int(dev_idx)))
        if packed <= 0:
            info = (0, 0)
        else:
            info = (int(packed >> 32), int(packed & 0xFFFFFFFF))
        _DEVICE_INFO[dev_idx] = info
    return info


def _alloc_workspace(max_t: int, device: torch.device) -> _HopperMoeWorkspace:
    max_tiles = max(256, (max_t * 8) // 32) + 64
    zlen = 33 + max_tiles
    max_rows = max_t * 8 + 32 * 256
    xt = torch.empty((max_rows, 8192), dtype=torch.uint8, device=device)
    return _HopperMoeWorkspace(
        max_t=max_t,
        zbuf=torch.empty((zlen,), dtype=torch.int32, device=device),
        lid=torch.empty((max_t, 8), dtype=torch.int32, device=device),
        pos=torch.empty((max_t, 8), dtype=torch.int32, device=device),
        rrow=torch.empty((max_t, 8), dtype=torch.int32, device=device),
        offsets=torch.empty((32,), dtype=torch.int32, device=device),
        rows=torch.empty((32,), dtype=torch.int32, device=device),
        tiles=torch.empty((max_tiles, 4), dtype=torch.int32, device=device),
        ntiles=torch.empty((1,), dtype=torch.int32, device=device),
        xt=xt,
        inter=torch.empty((max_rows, 8192), dtype=torch.uint8, device=device),
        y=xt,
    )


def _resolve_static_max_tokens() -> int:
    try:
        from sglang.srt.runtime_context import get_schedule

        chunked = getattr(get_schedule(), "chunked_prefill_size", None)
        if chunked is not None and int(chunked) > 0:
            return max(_T_STATIC_MAX, min(int(chunked), _T_PREFILL_WORKSPACE_CAP))
    except Exception:
        pass
    return _T_STATIC_MAX


def _get_static_workspace(device: torch.device) -> _HopperMoeWorkspace:
    dev_idx = _device_index(device)
    ws = _STATIC_WORKSPACES.get(dev_idx)
    if ws is None:
        ws = _alloc_workspace(_resolve_static_max_tokens(), device)
        _STATIC_WORKSPACES[dev_idx] = ws
    return ws


def _get_workspace(num_tokens: int, device: torch.device) -> _HopperMoeWorkspace:
    ws = _get_static_workspace(device)
    if num_tokens <= ws.max_t:
        return ws
    if torch.cuda.is_current_stream_capturing():
        return _alloc_workspace(num_tokens, device)
    dev_idx = _device_index(device)
    ows = _EAGER_OVERFLOW_WORKSPACES.get(dev_idx)
    if ows is None or ows.max_t < num_tokens:
        grow_t = max(num_tokens, 1 << (num_tokens - 1).bit_length())
        ows = _alloc_workspace(grow_t, device)
        _EAGER_OVERFLOW_WORKSPACES[dev_idx] = ows
    return ows


def hopper_nvfp4_moe_supported(layer: nn.Module) -> bool:
    if os.environ.get("SGLANG_DISABLE_HOPPER_NVFP4_MOE") == "1":
        return False
    if not torch.cuda.is_available():
        return False
    w13 = getattr(layer, "gate_up_proj", None)
    w2 = getattr(layer, "down_proj", None)
    s13 = getattr(layer, "gate_up_proj_weight_scale", None)
    s2 = getattr(layer, "down_proj_weight_scale", None)
    gs13 = getattr(layer, "gate_up_proj_weight_scale_2", None)
    gs2 = getattr(layer, "down_proj_weight_scale_2", None)
    if any(t is None for t in (w13, w2, s13, s2, gs13, gs2)):
        return False
    if w13.device.type != "cuda":
        return False
    if torch.cuda.get_device_capability(w13.device) != (9, 0):
        return False
    if (
        getattr(layer, "num_local_experts", None) != 32
        or getattr(layer, "hidden_size", None) != 4096
        or getattr(layer, "intermediate_size_per_partition", None) != 4096
        or getattr(layer, "top_k", None) != 8
        or not getattr(layer.moe_runner_config, "is_gated", False)
        or getattr(layer.quant_config, "group_size", None) != 16
    ):
        return False
    if (
        tuple(w13.shape) != (32, 8192, 2048)
        or w13.dtype != torch.uint8
        or tuple(w2.shape) != (32, 4096, 2048)
        or w2.dtype != torch.uint8
        or tuple(s13.shape) != (32, 8192, 256)
        or s13.dtype != torch.float8_e4m3fn
        or tuple(s2.shape) != (32, 4096, 256)
        or s2.dtype != torch.float8_e4m3fn
        or tuple(gs13.shape) != (32, 2)
        or tuple(gs2.shape) != (32,)
    ):
        return False
    nctas, smem_bytes = _device_launch_info(_device_index(w13.device))
    return nctas > 0 and smem_bytes >= 212 * 1024


def _drop_param(layer: nn.Module, name: str) -> None:
    if name in layer._parameters:
        del layer._parameters[name]
    elif hasattr(layer, name):
        delattr(layer, name)


def prepare_hopper_nvfp4_moe_weights(layer: nn.Module) -> None:
    device = layer.gate_up_proj.device
    dev_idx = _device_index(device)
    _device_launch_info(dev_idx)
    _get_static_workspace(device)

    mod = _jit_module()
    subnormal_flag = torch.zeros((1,), dtype=torch.int32, device=device)

    w13_hopper = torch.empty((32, 64, 64, 4608), dtype=torch.uint8, device=device)
    mod.repack(
        layer.gate_up_proj.data.contiguous(),
        layer.gate_up_proj_weight_scale.data.view(torch.uint8).contiguous(),
        w13_hopper,
        subnormal_flag,
        True,
    )
    _drop_param(layer, "gate_up_proj")
    _drop_param(layer, "gate_up_proj_weight_scale")
    torch.cuda.empty_cache()

    w2_hopper = torch.empty((32, 32, 64, 4608), dtype=torch.uint8, device=device)
    mod.repack(
        layer.down_proj.data.contiguous(),
        layer.down_proj_weight_scale.data.view(torch.uint8).contiguous(),
        w2_hopper,
        subnormal_flag,
        False,
    )
    _drop_param(layer, "down_proj")
    _drop_param(layer, "down_proj_weight_scale")
    torch.cuda.empty_cache()

    gs13_hopper = layer.gate_up_proj_weight_scale_2.data.to(torch.float32).contiguous()
    gs2_hopper = layer.down_proj_weight_scale_2.data.to(torch.float32).contiguous()
    _drop_param(layer, "gate_up_proj_weight_scale_2")
    _drop_param(layer, "down_proj_weight_scale_2")
    _drop_param(layer, "gate_up_proj_input_scale")
    _drop_param(layer, "down_proj_input_scale")

    layer.register_parameter("w13_hopper", nn.Parameter(w13_hopper, requires_grad=False))
    layer.register_parameter("w2_hopper", nn.Parameter(w2_hopper, requires_grad=False))
    layer.register_parameter("gs13_hopper", nn.Parameter(gs13_hopper, requires_grad=False))
    layer.register_parameter("gs2_hopper", nn.Parameter(gs2_hopper, requires_grad=False))

    layer._hopper_fast_scale = int(subnormal_flag.item()) == 0
    layer._use_hopper_nvfp4_moe = True


def hopper_nvfp4_moe_forward(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    pre_weight: Optional[torch.Tensor],
    pre_eps: float,
    post_weight: torch.Tensor,
    post_eps: float,
    weight_first: bool,
    ar_workspace: Optional[Any] = None,
) -> torch.Tensor:
    orig_dtype = hidden_states.dtype
    x = hidden_states
    if x.dtype != torch.bfloat16 or not x.is_contiguous():
        x = x.to(torch.bfloat16).contiguous()
    num_tokens = x.shape[0]
    out = torch.empty_like(x)
    if num_tokens == 0:
        return out.to(orig_dtype) if orig_dtype != torch.bfloat16 else out

    comm_obj = None
    ar_multicast = False
    if ar_workspace is not None:
        ar_workspace.validate(out, cluster_size=1)
        comm_obj = ar_workspace.communicator.obj
        ar_multicast = bool(ar_workspace.multicast)

    ids_i32 = (
        topk_ids
        if topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()
        else topk_ids.to(torch.int32).contiguous()
    )
    scores_f32 = (
        topk_scores
        if topk_scores.dtype == torch.float32 and topk_scores.is_contiguous()
        else topk_scores.to(torch.float32).contiguous()
    )

    device = x.device
    nctas, smem_bytes = _device_launch_info(_device_index(device))
    ws = _get_workspace(num_tokens, device)

    mod = _jit_module()
    fn = mod.forward_fast if layer._hopper_fast_scale else mod.forward_slow
    fn(
        x,
        pre_weight,
        float(pre_eps),
        ids_i32,
        scores_f32,
        int(layer.local_expert_offset),
        layer.w13_hopper,
        layer.w2_hopper,
        layer.gs13_hopper,
        layer.gs2_hopper,
        post_weight,
        float(post_eps),
        bool(weight_first),
        out,
        ws.zbuf,
        ws.lid[:num_tokens],
        ws.pos[:num_tokens],
        ws.rrow[:num_tokens],
        ws.offsets,
        ws.rows,
        ws.tiles,
        ws.ntiles,
        ws.xt,
        ws.inter,
        ws.y,
        int(nctas),
        int(smem_bytes),
        comm_obj,
        ar_multicast,
    )
    return out.to(orig_dtype) if orig_dtype != torch.bfloat16 else out
