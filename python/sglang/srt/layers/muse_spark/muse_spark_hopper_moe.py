"""Muse Spark Open's routed experts (NVFP4 weights, BF16 activations) on Hopper for every token count, in place of
the Marlin MoE runner, on ONE repacked weight copy.

Load: hopper_moe_pack_layer repacks the native NVFP4 parameters into muse_spark_hopper_moe_fused's WGS layout (lossless: E2M1 codes
permuted, e4m3 block scales kept as bytes) and frees the native tensors; every CUDA module is built before CUDA-graph
capture and a module that is not resident or spills raises.
Forward (hopper_moe_forward, after the stock pre-expert norm; returns the post-expert-norm weighted sum, BF16):
1..HOPPER_MOE_FUSED_MAX_TOKENS tokens run muse_spark_hopper_moe_fused's persistent kernel (routing, GEMM1 + SwiGLU, GEMM2, post-norm and the top-8
sum in one launch per 384 tokens); more tokens run muse_spark_hopper_moe_grouped.grouped_forward. Every decoded weight is the exact
e2m1 x e4m3 value; the fp32 accumulation order differs from Marlin's (equally precise vs float64).
muse_spark_hopper_moe_fused.py (Apache License 2.0) and muse_spark_hopper_moe_grouped.py (MIT License + Apache License 2.0) are ported code and carry
their notices.
"""

import threading

import torch

import sglang.kernels.ops.moe.muse_spark_hopper_moe_fused as _FUSED
import sglang.kernels.ops.moe.muse_spark_hopper_moe_grouped as _GROUPED
from sglang.srt.layers.muse_spark.muse_spark_hopper import (
    hopper_enabled,
    hopper_unsupported,
)

TOP_K = 8
POST_NORM_EPS = 1e-8
LOCAL = 32
D_HIDDEN = 4096
D_EXPERT = 4096


HOPPER_MOE_FUSED_MAX_TOKENS = 384
_KM = {}
_BUILD = {"threads": None, "errors": {}}
_BUILD_LOCK = threading.Lock()
_SHARED = {}


def _build_grouped(device):
    try:
        torch.cuda.set_device(device)  # a new thread starts on device 0
        _KM["grouped"] = _GROUPED.grouped_build()
    except Exception as ex:  # noqa: BLE001 (raised by hopper_moe_join_builds)
        _BUILD["errors"]["grouped"] = ex


def _build_fused(device):
    try:
        torch.cuda.set_device(device)
        _KM["k"] = _FUSED.fused_build()
    except Exception as ex:  # noqa: BLE001 (raised by hopper_moe_join_builds)
        _BUILD["errors"]["fused"] = ex


def hopper_moe_start_builds():
    with _BUILD_LOCK:
        if _BUILD["threads"] is not None:
            return
        device = torch.cuda.current_device()
        _BUILD["threads"] = [
            threading.Thread(target=_build_fused, args=(device,)),
            threading.Thread(target=_build_grouped, args=(device,)),
        ]
        for th in _BUILD["threads"]:
            th.start()


def hopper_moe_join_builds():
    hopper_moe_start_builds()
    for th in _BUILD["threads"]:
        th.join()
    if _BUILD["errors"]:
        key, ex = next(iter(_BUILD["errors"].items()))
        raise RuntimeError(
            f"Muse Spark Hopper MoE: CUDA module {key} failed to build"
        ) from ex


def _shared_buffers(dev):
    if dev not in _SHARED:
        _SHARED[dev] = {
            "fused_scratch": _FUSED.fused_scratch(dev),
            "fused_lut": _FUSED.fused_lut(dev),
            "nul": torch.empty((0,), dtype=torch.uint8, device=dev),
        }
    return _SHARED[dev]


def hopper_moe_pack(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_w_eff):
    shapes = (
        (w13, (LOCAL, 2 * D_EXPERT, D_HIDDEN // 2), torch.uint8),
        (w2, (LOCAL, D_HIDDEN, D_EXPERT // 2), torch.uint8),
        (w13_sf, (LOCAL, 2 * D_EXPERT, D_HIDDEN // 16), torch.float8_e4m3fn),
        (w2_sf, (LOCAL, D_HIDDEN, D_EXPERT // 16), torch.float8_e4m3fn),
    )
    for t, shape, dtype in shapes:
        if tuple(t.shape) != shape or t.dtype != dtype:
            raise ValueError(
                f"Muse Spark Hopper MoE: expected {dtype} {shape}, got {t.dtype} {tuple(t.shape)}"
            )
    hopper_moe_start_builds()
    dev = w13.device
    gs13 = w13_gs.float()
    if gs13.dim() == 2:
        gs13 = gs13[:, 0]
    state = {
        "w13_gs": gs13.contiguous(),
        "w2_gs": w2_gs.float().reshape(-1).contiguous(),
    }
    state["wgs13"], state["wgs2"] = _FUSED.wgs_pack(w13, w13_sf, w2, w2_sf)
    eff = post_w_eff.to(torch.bfloat16).float()
    kw = (eff - 1.0).to(torch.bfloat16)
    if not torch.equal(kw.float() + 1.0, eff):
        raise ValueError(
            "Muse Spark Hopper MoE: the post-expert norm weight is not exact as the fused kernel's FP32 1 + bf16 w"
        )
    sh = _shared_buffers(dev)
    nul = sh["nul"]
    state["fused_w"] = [
        nul,
        nul,
        state["w13_gs"],
        nul,
        nul,
        state["w2_gs"],
        sh["fused_lut"],
        kw.contiguous(),
        nul,
        nul,
        nul,
        nul,
        state["wgs13"],
        state["wgs2"],
    ]
    state["fused_scratch"] = sh["fused_scratch"]
    state["grouped_post_w"] = kw.contiguous()
    state["local_start"] = 0
    state["grid"] = torch.cuda.get_device_properties(dev).multi_processor_count
    hopper_moe_join_builds()
    return state


def hopper_moe_fits(layer):
    from sglang.srt.layers.muse_spark.muse_spark_layers import (
        MuseSpark1xRMSNormWithInputScale,
    )

    why = hopper_unsupported()
    if not why and not getattr(layer, "use_marlin", False):
        why = "not the Marlin MoE runner"
    norm = getattr(layer, "post_expert_norm", None)
    if not why and (
        not isinstance(norm, MuseSpark1xRMSNormWithInputScale)
        or float(norm.eps) != POST_NORM_EPS
    ):
        why = "not the weight-first post-expert norm with eps 1e-8"
    dims = (
        layer.num_local_experts,
        layer.top_k,
        layer.hidden_size,
        layer.intermediate_size_per_partition,
    )
    if not why and dims != (LOCAL, TOP_K, D_HIDDEN, D_EXPERT):
        why = f"(local experts, top_k, hidden, intermediate) {dims}"
    return hopper_enabled("MOE", why)


def hopper_moe_gate(model):
    for layer in model.modules():
        if type(layer).__name__ == "MuseSpark1xFp4Experts":
            hopper_moe_fits(layer)


def hopper_moe_pack_layer(layer):
    norm = layer.post_expert_norm
    eff = norm._get_effective_weight()
    if eff is None:
        raise RuntimeError(
            "Muse Spark Hopper MoE: the post-expert norm has no effective weight"
        )
    state = hopper_moe_pack(
        layer.gate_up_proj.data,
        layer.gate_up_proj_weight_scale.data,
        layer.gate_up_proj_weight_scale_2.data,
        layer.down_proj.data,
        layer.down_proj_weight_scale.data,
        layer.down_proj_weight_scale_2.data,
        eff.detach(),
    )
    state["local_start"] = int(layer.local_expert_offset)
    state["post_norm"] = norm
    return state


def _run_fused(state, x, tw, ids):
    out = torch.empty((x.shape[0], D_HIDDEN), dtype=torch.bfloat16, device=x.device)
    return _FUSED.fused_run(
        _KM["k"],
        state["fused_w"],
        state["fused_scratch"],
        x,
        ids,
        tw,
        out,
        state["local_start"],
        state["grid"],
    )


def _run_grouped(state, x, tw, ids):
    return _GROUPED.grouped_forward(
        _KM["grouped"],
        state["wgs13"],
        state["wgs2"],
        state["w13_gs"],
        state["w2_gs"],
        state["grouped_post_w"],
        x,
        tw,
        ids,
        state["local_start"],
        state["grid"],
    )


def hopper_moe_forward(state, hidden_states, topk_scores, topk_ids):
    tokens = hidden_states.shape[0]
    if tokens == 0:
        return hidden_states.new_empty((0, D_HIDDEN))
    if hidden_states.dtype != torch.bfloat16 or topk_ids.shape[1] != TOP_K:
        raise ValueError("Muse Spark Hopper MoE: bf16 input and top-8 routing expected")
    x = hidden_states.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    if ids.data_ptr() & 15:
        ids = ids.clone()
    tw = topk_scores.to(torch.float32).contiguous()
    if tokens <= HOPPER_MOE_FUSED_MAX_TOKENS:
        return _run_fused(state, x, tw, ids)
    return _run_grouped(state, x, tw, ids)
