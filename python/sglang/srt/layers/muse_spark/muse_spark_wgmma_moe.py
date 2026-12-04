"""NVFP4 routed experts for Muse Spark on Hopper: one persistent wgmma kernel instead of Marlin.

The expert weights are stored once, in the kernel's own layout (the same bits as the
checkpoint, permuted), so a layer that takes this path keeps no Marlin copy. A layer
that cannot take it (other shapes, block scales outside the fast decode's range, a
failed build or self-test) stays on Marlin.
"""

from __future__ import annotations

import logging
import os
import tempfile
import time
import types
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_EXPERT_DIM = 4096
_LOCAL_EXPERTS = 32
_TOP_K = 8
_PRE_NORM_EPS = 1e-5
_POST_NORM_EPS = 1e-8
# Self-test bound on |ours - marlin| / |marlin|; the two differ by BF16 rounding, about 0.007.
_SELF_TEST_TOL = 0.03

# Process-wide: None until the first layer decides, then whether layers take this path.
_STATE = {"enabled": None, "kernel": None, "mod": None, "layers": 0, "marlin_layers": 0, "notes": []}


def _note(message: str) -> None:
    if message not in _STATE["notes"]:
        _STATE["notes"].append(message)
        logger.info("wgmma experts: %s", message)


def status_line() -> str:
    return (
        f"wgmma experts: enabled={_STATE['enabled']} layers={_STATE['layers']} "
        f"marlin_layers={_STATE['marlin_layers']} notes={' | '.join(_STATE['notes'])}"
    )


def extension_dir() -> str:
    return os.path.join(tempfile.gettempdir(), "sglang_wgmma_experts")


def load_kernel():
    """Build (or load the cached build of) the extension; returns (python module, extension)."""
    if _STATE["mod"] is None:
        os.makedirs(extension_dir(), exist_ok=True)
        os.environ.setdefault("TORCH_EXTENSIONS_DIR", extension_dir())
        from sglang.srt.layers.muse_spark import okc_prefill_kernel as kernel

        mod = kernel._build(True)
        mod.moe_init(kernel.MOE_SMEM_SM90)
        _STATE["kernel"], _STATE["mod"] = kernel, mod
    return _STATE["kernel"], _STATE["mod"]


def _shape_supported(layer) -> Optional[str]:
    """None when the layer fits the kernel, else why not."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        return "not a Hopper device"
    w13, w2 = layer.w13_weight.data, layer.w2_weight.data
    if not w13.is_cuda:
        return "weights not on a GPU at packing time"
    if tuple(w13.shape) != (_LOCAL_EXPERTS, 2 * _EXPERT_DIM, _EXPERT_DIM // 2):
        return f"gate/up shape {tuple(w13.shape)}"
    if tuple(w2.shape) != (_LOCAL_EXPERTS, _EXPERT_DIM, _EXPERT_DIM // 2):
        return f"down shape {tuple(w2.shape)}"
    if layer.top_k != _TOP_K or not layer.moe_runner_config.is_gated:
        return "top_k or activation"
    if layer.params_dtype != torch.bfloat16:
        return f"activations {layer.params_dtype}"
    for scale in (layer.w13_weight_scale.data, layer.w2_weight_scale.data):
        raw = scale.view(torch.uint8)
        # The kernel's block-scale decode covers positive normal E4M3 values only.
        if scale.dtype != torch.float8_e4m3fn or int(raw.min()) < 0x08 or int(raw.max()) > 0x7E:
            return "block scales outside the fast decode's range"
    return None


def _repack_exact(kernel, weight: torch.Tensor, scale: torch.Tensor, gated: bool) -> torch.Tensor:
    # The packed tensor outlives the load. Taken from a cached block left by the repack's
    # temporaries it would pin the rest of that block (up to 0.5 GB per tensor), so start from
    # an empty cache and hand the temporaries back afterwards.
    torch.cuda.empty_cache()
    packed = kernel._repack(weight, scale, gated)
    torch.cuda.empty_cache()
    return packed


def _pack(kernel, layer) -> dict:
    dev = layer.w13_weight.device
    gs13 = layer.w13_weight_scale_2.data
    if gs13.dim() == 2:
        # One scale per expert, the gate's, as the Marlin path does; the post-expert norm cancels the rest.
        gs13 = gs13[:, 0]
    return {
        "mod": _STATE["mod"],
        "w13r": _repack_exact(kernel, layer.w13_weight.data, layer.w13_weight_scale.data, True),
        "w2r": _repack_exact(kernel, layer.w2_weight.data, layer.w2_weight_scale.data, False),
        "w13_gs": gs13.float().contiguous().clone(),
        "w2_gs": layer.w2_weight_scale_2.data.float().reshape(-1).contiguous().clone(),
        "ones32": torch.ones(_LOCAL_EXPERTS, dtype=torch.float32, device=dev),
        "no_zero": torch.empty((0,), dtype=torch.int32, device=dev),
        "no_zero_f": torch.empty((0,), dtype=torch.float32, device=dev),
        "no_zero_b": torch.empty((0,), dtype=torch.bfloat16, device=dev),
        "moe_dbg": torch.empty((0,), dtype=torch.int64, device=dev),
        "moe_flags": 0,
        "smem": kernel.MOE_SMEM_SM90,
        "nsm": torch.cuda.get_device_properties(dev).multi_processor_count,
        "emap": None,
        "g_pre_expert_norm": None,
        "g_post_expert_norm": None,
    }


def run(state: dict, x: torch.Tensor, topk_scores: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
    """x [T, 4096] bf16 before the pre-expert norm; returns the combined expert output [T, 4096] bf16."""
    kernel = _STATE["kernel"]
    if x.dtype != torch.bfloat16 or x.shape[1] != _EXPERT_DIM:
        raise RuntimeError(f"wgmma experts take BF16 [T, {_EXPERT_DIM}] input, got {x.dtype} {tuple(x.shape)}")
    tokens = x.shape[0]
    dev = x.device
    x = x.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    scores = topk_scores.to(torch.float32).contiguous()
    max_tiles = kernel._max_tiles(tokens)
    # Route counters, then the expert kernel's work counter and per-tile completion flags.
    zeros = torch.zeros((_LOCAL_EXPERTS + 1 + max_tiles,), dtype=torch.int32, device=dev)
    counts = zeros[:_LOCAL_EXPERTS]
    lid = torch.empty((tokens, _TOP_K), dtype=torch.int32, device=dev)
    pos = torch.empty((tokens, _TOP_K), dtype=torch.int32, device=dev)
    state["mod"].moe_route_ids(ids, state["emap"], lid, pos, counts)
    ex = kernel._moe_forward(state, x, lid, pos, counts, tokens, zb=zeros[_LOCAL_EXPERTS:])
    out = torch.empty((tokens, _EXPERT_DIM), dtype=torch.bfloat16, device=dev)
    kernel._combine_kernel[(tokens,)](
        ex["y"], ex["rrow"], lid, scores, state["ones32"], state["g_post_expert_norm"], out,
        H=_EXPERT_DIM, num_warps=kernel.COMBINE_NW_SMALL if tokens <= kernel.COMBINE_SMALL_T else 8,
    )
    return out


def _raw_norm_weight(norm, eps: float, what: str, dev) -> torch.Tensor:
    """w such that the kernels' 1 + w is exactly the BF16 weight the Marlin path multiplies by."""
    if norm is None or norm.weight is None:
        return torch.zeros((_EXPERT_DIM,), dtype=torch.bfloat16, device=dev)
    if abs(float(norm.eps) - eps) > 1e-12:
        raise RuntimeError(f"wgmma experts: {what} eps {norm.eps} is not {eps}")
    effective = norm._get_effective_weight().detach().to(device=dev, dtype=torch.bfloat16).float()
    raw = (effective - 1.0).to(torch.bfloat16)
    inexact = int((raw.float() + 1.0 != effective).sum())
    if inexact and not _STATE.get("norm_noted"):
        # Only weights under 0.5 can need a ninth bit for w; the difference is at most 2^-10.
        _STATE["norm_noted"] = True
        _note(f"{what}: {inexact} of {effective.numel()} weights are 1 + w only to BF16 rounding")
    return raw.contiguous()


def bind_norms(state: dict, layer, pre_expert_norm, post_expert_norm) -> None:
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNormWithInputScale

    if not isinstance(post_expert_norm, MuseSpark1xRMSNormWithInputScale):
        raise RuntimeError("wgmma experts need the weight-first post-expert norm")
    dev = state["w13r"].device
    state["g_pre_expert_norm"] = _raw_norm_weight(pre_expert_norm, _PRE_NORM_EPS, "pre-expert norm", dev)
    state["g_post_expert_norm"] = _raw_norm_weight(post_expert_norm, _POST_NORM_EPS, "post-expert norm", dev)
    state["norms"] = (pre_expert_norm, post_expert_norm)


def _expert_map(layer, dev) -> torch.Tensor:
    emap = layer._expert_map
    if emap is None:
        emap = torch.arange(layer.global_num_experts, dtype=torch.int32)
    return emap.to(device=dev, dtype=torch.int32).contiguous()


def _self_test(kernel, state: dict, layer) -> str:
    """Compare against the Marlin path on this layer's real weights; returns '' or what differed."""
    from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import fused_post_expert_norm_weighted_sum
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts

    dev = state["w13r"].device
    gen = torch.Generator(device=dev).manual_seed(20261114)
    marlin = types.SimpleNamespace(
        intermediate_size_per_partition=_EXPERT_DIM, _expert_map=state["emap"],
        num_local_experts=_LOCAL_EXPERTS, global_num_experts=state["emap"].numel(),
        w13_weight=layer.w13_weight, w13_weight_scale=layer.w13_weight_scale,
        w13_weight_scale_2=layer.w13_weight_scale_2, w2_weight=layer.w2_weight,
        w2_weight_scale=layer.w2_weight_scale, w2_weight_scale_2=layer.w2_weight_scale_2,
    )
    test = dict(state)
    for name in ("g_pre_expert_norm", "g_post_expert_norm"):
        test[name] = (0.1 * torch.randn((_EXPERT_DIM,), generator=gen, device=dev)).to(torch.bfloat16)
    pre_eff = (1.0 + test["g_pre_expert_norm"].float()).to(torch.bfloat16)
    post_eff = (1.0 + test["g_post_expert_norm"].float()).to(torch.bfloat16)
    local = (state["emap"] >= 0).nonzero().flatten()
    worst = []
    for tokens in (5, 37, 300, 2100):
        x = torch.randn((tokens, _EXPERT_DIM), generator=gen, device=dev).to(torch.bfloat16)
        # Each token: 8 distinct experts, a few of them local.
        ids = torch.rand((tokens, state["emap"].numel()), generator=gen, device=dev).topk(_TOP_K).indices
        ids[:, 0] = local[torch.randint(0, 3, (tokens,), generator=gen, device=dev)]
        dup = (ids[:, 1:] == ids[:, :1]).any(-1)
        ids[dup, 0] = -1
        ids = ids.to(torch.int32)
        scores = torch.rand((tokens, _TOP_K), generator=gen, device=dev) + 0.05
        scores = scores / scores.sum(-1, keepdim=True)
        ours = run(test, x, scores, ids)
        h = torch.nn.functional.rms_norm(x, (_EXPERT_DIM,), weight=pre_eff, eps=_PRE_NORM_EPS)
        y, local_ids = MuseSpark1xFp4Experts._marlin_expert_outputs(marlin, h, scores, ids)
        ref = fused_post_expert_norm_weighted_sum(
            y, scores, norm_weight=post_eff, eps=_POST_NORM_EPS, weight_first=True, slot_expert_ids=local_ids
        )
        torch.cuda.synchronize()
        err = float((ours.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-30))
        worst.append(f"T={tokens}:{err:.4f}")
        if not bool(torch.isfinite(ours.float()).all()) or not err < _SELF_TEST_TOL:
            return "self-test mismatch " + " ".join(worst)
    _note("self-test vs marlin " + " ".join(worst))
    return ""


def try_pack_before_marlin(layer) -> Optional[dict]:
    """Pack one layer's experts for the wgmma kernel, from the native NVFP4 tensors.

    Returns the state for a layer that takes this path, else None. The first layer of a
    process returns ``{"pending": ...}`` so the caller can pack Marlin too and call
    ``confirm_first_layer``.
    """
    if _STATE["enabled"] is False:
        return None
    try:
        why = _shape_supported(layer)
        if why is not None:
            _note(f"layer stays on marlin: {why}")
            return None
        start = time.time()
        kernel, _ = load_kernel()
        state = _pack(kernel, layer)
        state["emap"] = _expert_map(layer, state["w13r"].device)
        if _STATE["enabled"] is None:
            _note(f"extension ready and first layer packed in {time.time() - start:.1f}s")
            return {"pending": state}
        return state
    except Exception as exc:  # noqa: BLE001
        _STATE["enabled"] = False
        _note(f"disabled, packing failed: {exc!r}"[:600])
        return None


def confirm_first_layer(pending: dict, layer) -> Optional[dict]:
    """After Marlin packed the same layer: keep the wgmma state only if both paths agree."""
    state = pending["pending"]
    try:
        problem = _self_test(_STATE["kernel"], state, layer)
    except Exception as exc:  # noqa: BLE001
        problem = f"self-test raised {exc!r}"[:600]
    torch.cuda.empty_cache()
    if problem:
        _STATE["enabled"] = False
        _note("disabled: " + problem)
        return None
    _STATE["enabled"] = True
    return state


def count_layer(state: Optional[dict]) -> None:
    _STATE["layers" if state is not None else "marlin_layers"] += 1
