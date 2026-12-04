# The kernels this module drives are gauravjain14's milestone-11 NVFP4 MoE kernels (gauravjain14/muse-okc-submissions,
# commit 30a2bcf, Apache-2.0; see sglang/kernels/ops/moe/muse_spark_m11). The weight-capture pattern (layouts built
# on a side stream and copied to a keep stream, a captured layer dropping its raw tensors) follows okc_patch/moe.py
# of ZhimaoL/sglang, commit c6a515ee36f4e7ce65844ce448881f9701cbd889 (Apache-2.0, Copyright the SGLang contributors
# and Zhimao Liu).
"""Milestone-11 kernel path for the NVFP4 Marlin experts of Muse Spark on Hopper."""

import logging
import os
import weakref

import torch

logger = logging.getLogger(__name__)


EXTRA_MEMORY_BUDGET_BYTES = 2 * 10**9
_ENV = "SGLANG_MUSE_SPARK_M11_MOE"
HIDDEN = 4096
NUM_LOCAL_EXPERTS = 32
TOP_K = 8
NORM_EPS = 1e-8

_disabled = False
_logged_first_call = False
_extra_bytes = 0
_weight_layers = weakref.WeakSet()
_weight_log_calls = 0

_status = {"captured": 0, "declined": 0, "budget": 0, "unsupported": 0, "reason": "", "scales": "", "s8": 0}


_scale_stats = {"lo": 255, "hi": 0, "n": 0, "lt40": 0, "sub": 0, "neg": 0, "nan": 0}


def _scale_bytes(layer) -> str:
    """Range of the raw NVFP4 block-scale bytes (w13, w2) of a declined layer. Diagnostics only, computed for the
    first declined layer."""
    out = []
    for name in ("w13_weight_scale", "w2_weight_scale"):
        b = getattr(layer, name).data.view(torch.uint8)
        low = int(torch.where(b == 0, torch.full_like(b, 255), b).min())
        below = int(((b != 0) & (b < 0x40)).sum())
        out.append(f"{name[:3]} {low:#04x}..{int(b.max()):#04x} <0x40:{below}/{b.numel()}")
    return " ".join(out)


def _count_scales(layer) -> None:
    """Adds this layer's raw block-scale bytes to _scale_stats (diagnostics for the MUSE_KERNELS line)."""
    st = _scale_stats
    for name in ("w13_weight_scale", "w2_weight_scale"):
        b = getattr(layer, name).data.view(torch.uint8)
        a = b & 0x7F
        st["lo"] = min(st["lo"], int(torch.where(b == 0, torch.full_like(b, 255), b).min()))
        st["hi"] = max(st["hi"], int(b.max()))
        st["n"] += b.numel()
        st["lt40"] += int(((a != 0) & (a < 0x40)).sum())
        st["sub"] += int(((a != 0) & (a < 0x08)).sum())
        st["neg"] += int((b >= 0x80).sum())
        st["nan"] += int((a == 0x7F).sum())


def _scale_text() -> str:
    st = _scale_stats
    if not st["n"]:
        return ""
    return (f"; bytes {st['lo']:#04x}..{st['hi']:#04x} <0x40 {st['lt40']}/{st['n']} sub {st['sub']} "
            f"neg {st['neg']} nan {st['nan']}")


def _build_text() -> str:
    """V6: the NVRTC ladder notes of kernels that kept local memory at rung n (m11_moe.build_text)."""
    try:
        from sglang.kernels.ops.moe.muse_spark_m11 import m11_moe

        text = m11_moe.build_text()
    except Exception:
        text = ""
    return f"; rungs {text}" if text else ""


def status_text() -> str:
    """One field of the MUSE_KERNELS line: on(captured/total layers) or off(why)."""
    _log_weight_bytes()
    st = _status
    total = st["captured"] + st["declined"] + st["budget"] + st["unsupported"]
    if _disabled:
        return f"off(disabled: {st['reason']}{_scale_text()}{_build_text()})"
    if total == 0:
        return "off(no layer offered)"
    text = f"{'on' if st['captured'] else 'off'}({st['captured']}/{total} layers"
    if st["s8"]:
        text += f", {st['s8']} 8-bit"
    if st["declined"]:
        text += f"; declined {st['declined']}: {st['reason']}; scales {st['scales']}"
    if st["budget"]:
        text += f"; budget {st['budget']}"
    if st["unsupported"]:
        text += f"; unsupported {st['unsupported']}"
    return text + _scale_text() + _build_text() + ")"


def _weight_bytes():
    """Unique live expert storage per path, including backing storage shared by layout views."""
    from sglang.kernels.ops.moe.muse_spark_m11 import m11_moe

    paths = {k: 0 for k in ("m11", "aux", "shared", "raw", "marlin")}
    seen = set()

    def add(path, tensor):
        if not isinstance(tensor, torch.Tensor) or tensor.numel() == 0:
            return
        storage = tensor.untyped_storage()
        key = (str(tensor.device), storage.data_ptr(), storage.nbytes())
        if key not in seen:
            seen.add(key)
            paths[path] += storage.nbytes()

    for layer in list(_weight_layers):
        state = getattr(layer, "_m11_moe_state", None) or {}
        for name in ("l13", "l2"):
            add("m11", state.get(name))
        for name in ("gs13", "gs2", "nw1"):
            add("aux", state.get(name))
        for name in m11_moe.SHARED:
            add("shared", state.get(name))
        for name in ("gate_up_proj", "down_proj", "gate_up_proj_weight_scale", "down_proj_weight_scale"):
            add("raw", getattr(layer, name, None))
        for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
            add("marlin", getattr(layer, name, None))
    return paths


def _log_weight_bytes():
    """Separate bounded startup line: weight storage and allocator fragmentation, never forward work."""
    global _weight_log_calls
    if _weight_log_calls >= 2 or not _weight_layers:
        return
    _weight_log_calls += 1
    try:
        paths = _weight_bytes()
        stats = torch.cuda.memory_stats()
        logger.info(
            "MUSE_WEIGHT_BYTES layers=%d %s allocated=%d reserved=%d inactive_split=%d",
            len(_weight_layers), " ".join(f"{k}={v}" for k, v in paths.items()),
            stats.get("allocated_bytes.all.current", 0), stats.get("reserved_bytes.all.current", 0),
            stats.get("inactive_split_bytes.all.current", 0),
        )
    except Exception:
        logger.debug("Expert storage diagnostics unavailable", exc_info=True)


def _norm_supported(norm) -> bool:
    """The kernels compute rms_norm(weight * y) with eps 1e-8: MuseSpark1xRMSNormWithInputScale, as
    MuseSpark1xFp4Experts.set_post_expert_norm reads it."""
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNormWithInputScale

    if not isinstance(norm, MuseSpark1xRMSNormWithInputScale):
        return False
    return abs(float(getattr(norm, "eps", 1e-8)) - NORM_EPS) <= 1e-12


def _supported(layer) -> bool:
    """Hopper only (sm_90a PTX), Marlin backend, one rank of 32 local experts, top-8 routing, 4096 x 4096 experts,"""
    if _disabled or not getattr(layer, "use_marlin", False) or not torch.cuda.is_available():
        return False
    if os.environ.get(_ENV, "1").lower() in ("0", "false", "no", "off"):
        return False
    if torch.cuda.get_device_capability() != (9, 0):
        return False
    if layer.num_local_experts != NUM_LOCAL_EXPERTS or layer.top_k != TOP_K:
        return False
    if getattr(layer, "params_dtype", None) is not torch.bfloat16:
        return False
    runner = getattr(layer, "moe_runner_config", None)
    if runner is not None and (not getattr(runner, "is_gated", True) or getattr(runner, "activation", "silu") != "silu"):
        return False
    if getattr(layer, "w13_bias", None) is not None or getattr(layer, "w2_bias", None) is not None:
        return False
    return _norm_supported(getattr(layer, "post_expert_norm", None))


def _weights(layer):
    w13, w2 = layer.w13_weight.data, layer.w2_weight.data
    sf13, sf2 = layer.w13_weight_scale.data, layer.w2_weight_scale.data
    gs13, gs2 = layer.w13_weight_scale_2.data, layer.w2_weight_scale_2.data
    E, H = layer.num_local_experts, HIDDEN
    if w13.dtype != torch.uint8 or w2.dtype != torch.uint8 or not w13.is_cuda:
        return None
    if tuple(w13.shape) != (E, 2 * H, H // 2) or tuple(w2.shape) != (E, H, H // 2):
        return None
    if tuple(sf13.shape) != (E, 2 * H, H // 16) or tuple(sf2.shape) != (E, H, H // 16):
        return None

    if gs13.dim() == 2:
        gs13 = gs13[:, 0]
    if gs13.numel() != E or gs2.numel() != E:
        return None
    return {"w13": w13.contiguous(), "w13_sf": sf13.contiguous(), "w13_gs": gs13.reshape(E).float(),
            "w2": w2.contiguous(), "w2_sf": sf2.contiguous(), "w2_gs": gs2.reshape(E).float()}


def _build_state(layer):
    from sglang.kernels.ops.moe.muse_spark_m11 import m11_moe

    weights = _weights(layer)
    if weights is None:
        return None

    state = m11_moe.prepare(weights)
    state["nw_src"] = None
    return state


def _state_bytes(state, shared=False):
    """Bytes of this layer's own tensors (shared=False) or of the per-device scratch every layer shares (True)."""
    from sglang.kernels.ops.moe.muse_spark_m11 import m11_moe

    return sum(t.numel() * t.element_size() for k, t in state.items()
               if isinstance(t, torch.Tensor) and (k in m11_moe.SHARED) == shared)


def maybe_capture_nvfp4_packs(layer) -> bool:
    """Builds the milestone-11 layouts of this layer while the raw NVFP4 tensors still exist."""
    global _disabled, _extra_bytes
    try:
        _weight_layers.add(layer)
    except TypeError:
        pass
    if not _supported(layer):
        _status["unsupported"] += 1
        return False
    marlin_bytes = sum(getattr(layer, n).data.numel() * getattr(layer, n).data.element_size()
                       for n in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"))
    try:
        _count_scales(layer)
    except Exception:
        pass
    try:


        torch.cuda.empty_cache()
        state = _build_state(layer)
    except ValueError as exc:
        logger.info("Milestone-11 NVFP4 MoE declined for a layer (%s); it stays on Marlin.", exc)
        _status["declined"] += 1
        if not _status["scales"]:
            _status["reason"] = str(exc)[:48]
            try:
                _status["scales"] = _scale_bytes(layer)
            except Exception as err:
                _status["scales"] = f"n/a ({type(err).__name__})"
        return False
    except Exception as exc:
        _disabled = True
        _status["reason"] = f"{type(exc).__name__}: {str(exc)[:72]}"
        logger.warning("Milestone-11 NVFP4 MoE disabled (kernel build or pack failed); using Marlin.", exc_info=True)
        return False
    if state is None:
        _status["unsupported"] += 1
        return False
    extra = _state_bytes(state) - marlin_bytes + (0 if _status["captured"] else _state_bytes(state, shared=True))
    if _extra_bytes + extra > EXTRA_MEMORY_BUDGET_BYTES:
        del state
        torch.cuda.empty_cache()
        logger.info("Milestone-11 NVFP4 MoE: memory budget spent (%.2f GiB more per layer); layer stays on Marlin.",
                    extra / 2**30)
        _status["budget"] += 1
        return False
    _extra_bytes += extra
    layer._m11_moe_state = state
    _status["captured"] += 1
    _status["s8"] += int(bool(state.get("s8")))
    for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
        old = getattr(layer, name)
        setattr(layer, name, torch.nn.Parameter(old.data.new_empty((0,)), requires_grad=False))
    return True


def forward(layer, hidden_states, topk_scores, topk_ids, post_expert_norm, pre_expert_norm=None):
    """Same contract as _forward_marlin: applies pre_expert_norm itself, returns the EP-partial [T, H] output."""
    global _logged_first_call
    from sglang.kernels.ops.moe.muse_spark_m11 import m11_moe

    state = layer._m11_moe_state
    tokens = hidden_states.shape[0]
    if tokens == 0:
        return hidden_states.new_empty((0, hidden_states.shape[1]))
    if post_expert_norm is None:
        raise ValueError("The milestone-11 NVFP4 MoE path requires moe_use_post_expert_norm=True (see _forward_marlin).")
    if layer._post_expert_norm is not post_expert_norm:
        layer.set_post_expert_norm(post_expert_norm)
    norm_weight = layer._post_expert_norm_weight

    if norm_weight is None or not layer._post_expert_norm_weight_first or abs(layer._post_expert_norm_eps - NORM_EPS) > 1e-12:
        raise RuntimeError("Milestone-11 NVFP4 MoE: the kernels compute rms_norm(weight * y) with eps 1e-8 only.")
    if hidden_states.shape[1] != HIDDEN or hidden_states.dtype is not torch.bfloat16 or topk_ids.shape[1] != TOP_K:
        raise RuntimeError(f"Milestone-11 NVFP4 MoE cannot run this batch: {tuple(hidden_states.shape)} {hidden_states.dtype}")
    if state["nw_src"] is not norm_weight:
        state["nw_src"] = norm_weight
        m11_moe.set_norm_weight(state, norm_weight)
    if not _logged_first_call:
        _logged_first_call = True
        logger.info("Milestone-11 NVFP4 MoE active (first T=%d).", tokens)
    if pre_expert_norm is not None:
        hidden_states = pre_expert_norm(hidden_states)
    hidden_states = hidden_states.contiguous()
    ids = topk_ids.to(torch.int32)
    if layer._expert_map is not None:
        from sglang.srt.layers.moe.token_dispatcher.standard import _map_topk_ids_to_local_experts


        ids = _map_topk_ids_to_local_experts(ids, layer._expert_map)
    ids = ids.contiguous()
    weights = topk_scores.to(torch.float32).contiguous()
    from sglang.kernels.ops.moe.muse_spark_m11 import large_moe

    native = large_moe.run(hidden_states, ids, weights, state)
    if native is not None:
        return native
    if tokens <= m11_moe.MAX_M:
        return m11_moe.kernel_fn(hidden_states, ids, weights, state)
    output = hidden_states.new_empty((tokens, HIDDEN))
    for first in range(0, tokens, m11_moe.MAX_M):
        last = min(first + m11_moe.MAX_M, tokens)
        m11_moe.kernel_fn(hidden_states[first:last], ids[first:last], weights[first:last], state, out=output[first:last])
    return output
