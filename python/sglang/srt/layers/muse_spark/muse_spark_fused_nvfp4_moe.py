"""Single-layout fused NVFP4 routed experts for Muse Spark on Hopper.

With ``--moe-runner-backend marlin`` on SM90, each MoE call runs Marlin's
sequence of kernels (alignment, two W4A16 GEMMs, SiLU-and-mul, and the
post-expert-norm weighted sum) over Marlin's copy of the experts. This module
repacks a layer's NVFP4 experts once, at load, into the layout of a fused
W4A16 kernel (``muse_spark_fused_moe_w4a16``) that does routing, both GEMMs,
SiLU and the post-expert-norm weighted sum in one launch per slice of at most
384 tokens.

The fused layout replaces Marlin's: one copy of the weights (about 9% smaller),
NVFP4 codes and block scales permuted bit-exactly, exact decode and FP32
accumulation, the same SiLU formulation as SGLang's ``silu_and_mul``, and the
same bf16-rounded global scales and post-norm weight that the Marlin path
binds. A layer is converted only where the kernel applies (SM90, 32 local
experts, hidden and intermediate size 4096, top-8 routing, a weight-first
post-expert RMSNorm with eps 1e-8, and block-scale bytes the kernel decodes
exactly); every other layer keeps the Marlin path. The first layer of each
process that uses a given kernel build is compared with Marlin before
Marlin's copy is dropped; on a mismatch, or on a build error, that layer and
every later layer keep Marlin. Set ``SGLANG_MUSE_FUSED_NVFP4_MOE=0`` to keep
Marlin everywhere.

Batches of at least ``SGLANG_MUSE_FUSED_NVFP4_MOE_PREFILL_TOKENS`` tokens
(default 2048; 0 turns this off) run a second fused kernel built for large
batches (``muse_spark_fused_moe_w4a16_prefill``: both GEMMs in one persistent
launch over token tiles of up to 256 rows per expert). It reads its own weight
layout, which is rebuilt from the stored one on the GPU before each such call
(a byte permutation into one buffer per device that every layer shares), so a
layer still keeps a single copy of its experts. It is checked against Marlin
on the same first layer (at 2048 and 16384 tokens, after a twin build whose
one cross-CTA wait is bounded); if that check fails, the first kernel runs
every batch size.
"""

from __future__ import annotations

import logging

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.muse_spark import muse_spark_fused_moe_w4a16 as fused_moe
from sglang.srt.layers.muse_spark import (
    muse_spark_fused_moe_w4a16_prefill as fused_moe_prefill,
)
from sglang.srt.layers.muse_spark.muse_spark_layers import (
    MuseSpark1xRMSNormWithInputScale,
)

logger = logging.getLogger(__name__)

_TOL = 0.02  # relative error vs Marlin above this disables the fused path
_CHECK_TOKENS = (8, 256, 2048)
_RAW_SHAPE = (32, 8192, 2048)
# Batch sizes of the large-batch kernel's check against Marlin (the largest is
# the default chunked-prefill size).
_PREFILL_CHECK_TOKENS = (2048, 16384)

_status = {
    "enabled": None,
    "checked": set(),
    "layers": 0,
    "bytes": 0,
    "logged": False,
    "prefill": None,
    "prefill_min": None,
    # Post-expert norm channels whose weight the earlier 1 + bf16(w - 1) form
    # changed (it is exact only for weights >= 0.5), and all channels seen.
    "norm_changed": 0,
    "norm_channels": 0,
}
# Device index -> the large-batch kernel's weight-layout buffers (gate/up,
# down), rebuilt from each layer's stored layout before each large call. All
# layers on a device run one after another on one stream, so they share them.
_PREFILL_LAYOUT = {}


def _enabled() -> bool:
    if _status["enabled"] is None:
        _status["enabled"] = envs.SGLANG_MUSE_FUSED_NVFP4_MOE.get()
    return bool(_status["enabled"])


def _disable(reason: str) -> None:
    _status["enabled"] = False
    logger.warning("Fused NVFP4 MoE disabled; using Marlin (%s).", reason)


def _prefill_min_tokens() -> int:
    """Batch-size cutover between the two fused kernels: from this many tokens
    the large-batch kernel (plus its per-call layout rebuild) is faster than
    the first kernel's 384-token slices. 0 keeps the first kernel for every
    batch size."""
    if _status["prefill_min"] is None:
        _status["prefill_min"] = max(
            0, envs.SGLANG_MUSE_FUSED_NVFP4_MOE_PREFILL_TOKENS.get()
        )
    return _status["prefill_min"]


def _disable_prefill(reason: str, release_layout: bool = True) -> None:
    _status["prefill"] = False
    if release_layout:  # only before any graph capture: the load-time check
        _PREFILL_LAYOUT.clear()
    logger.warning(
        "Fused NVFP4 MoE: large-batch kernel disabled; the first kernel runs every batch size (%s).",
        reason,
    )


def _prefill_layout(dev):
    key = torch.device(dev).index
    if key not in _PREFILL_LAYOUT:
        _PREFILL_LAYOUT[key] = (
            torch.empty((fused_moe_prefill.W13_BYTES,), dtype=torch.uint8, device=dev),
            torch.empty((fused_moe_prefill.W2_BYTES,), dtype=torch.uint8, device=dev),
        )
    return _PREFILL_LAYOUT[key]


def _eligible(layer) -> bool:
    if not _enabled():
        return False
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        return False
    raw = getattr(layer, "gate_up_proj", None)
    norm = getattr(layer, "post_expert_norm", None)
    if raw is None or not raw.is_cuda or tuple(raw.shape) != _RAW_SHAPE:
        return False
    if getattr(norm, "weight", None) is None:
        return False
    eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", None))
    return (
        layer.num_local_experts == 32
        and layer.hidden_size == 4096
        and layer.intermediate_size_per_partition == 4096
        and layer.top_k == 8
        and isinstance(norm, MuseSpark1xRMSNormWithInputScale)
        and eps is not None
        and abs(float(eps) - 1e-8) <= 1e-12
    )


def _build_state(layer):
    norm = layer.post_expert_norm
    effective = norm._get_effective_weight()
    if effective is None:  # the norm has no weight: it multiplies by one
        post_w = torch.ones(
            layer.hidden_size, dtype=torch.bfloat16, device=layer.gate_up_proj.device
        )
    else:
        # The bf16 effective weight the Marlin path binds; both kernels multiply
        # by it in FP32, as finalize does.
        post_w = effective.detach().to(torch.bfloat16).contiguous()
    w = post_w.float()
    old = 1.0 + (w - 1.0).to(torch.bfloat16).float()
    _status["norm_changed"] += int((old != w).sum())
    _status["norm_channels"] += w.numel()
    state = fused_moe.prepare_weights(
        {
            "w13": layer.gate_up_proj.data,
            "w13_sf": layer.gate_up_proj_weight_scale.data,
            # Marlin keeps one global scale per expert for gate and up (the
            # gate column; the post-expert norm cancels the ratio) in bf16.
            "w13_gs": layer.gate_up_proj_weight_scale_2.data[:, 0]
            .to(torch.bfloat16)
            .float()
            .contiguous(),
            "w2": layer.down_proj.data,
            "w2_sf": layer.down_proj_weight_scale.data,
            "w2_gs": layer.down_proj_weight_scale_2.data.to(torch.bfloat16)
            .float()
            .contiguous(),
            "post_norm_w": post_w.contiguous(),
        }
    )
    if state is not None:
        # The large-batch kernel combines with the same weight.
        state["norm_eff"] = post_w
        state["eps"] = float(getattr(norm, "eps", 1e-8))
    return state


def _drop_params(layer, names) -> None:
    for name in names:
        if name in layer._parameters:
            del layer._parameters[name]
        elif hasattr(layer, name):
            delattr(layer, name)


def _random_batch(layer, dev, m):
    """A reproducible batch of m tokens with uniform top-8 routing."""
    n_experts = int(layer._expert_map.numel()) if layer._expert_map is not None else 256
    gen = torch.Generator(device=dev)
    gen.manual_seed(1234 + m)
    hidden = torch.randn(
        m, layer.hidden_size, device=dev, generator=gen, dtype=torch.float32
    )
    hidden = (hidden * 0.5).to(torch.bfloat16)
    draw = torch.rand(m, n_experts, device=dev, generator=gen, dtype=torch.float32)
    top = draw.topk(8, dim=-1)
    scores = (top.values / top.values.sum(-1, keepdim=True)).contiguous()
    ids = top.indices.to(torch.int32).contiguous()
    return hidden, scores, ids


def _relative_error(out, ref) -> float:
    den = float(ref.norm().item())
    if den > 0:
        return float((out.float() - ref).norm().item()) / den
    return float(out.float().abs().max().item())


def _check_against_marlin(layer, state) -> list:
    """Relative error of the fused path vs Marlin on random inputs; raises on
    a mismatch."""
    dev = layer.w13_weight.device
    norm = layer.post_expert_norm
    errors = []
    try:
        for m in _CHECK_TOKENS:
            hidden, scores, ids = _random_batch(layer, dev, m)
            ref = layer._forward_marlin(hidden, scores, ids, norm, None).float()
            out = fused_moe.routed_experts(
                hidden,
                ids,
                scores,
                state,
                layer.local_expert_offset,
                layer.num_local_experts,
            ).float()
            torch.cuda.synchronize()
            err = _relative_error(out, ref)
            errors.append(round(err, 6))
            if not err <= _TOL:
                raise RuntimeError(
                    f"fused vs Marlin relative error {err:.4g} at {m} tokens"
                )
    finally:
        # The Marlin path binds the post-expert norm lazily on its first call;
        # undo that so the layer is left as loading found it.
        layer.set_post_expert_norm(None)
    return errors


def _prefill_forward(layer, state, hidden_states, topk_scores, topk_ids, **kwargs):
    w13, w2 = _prefill_layout(hidden_states.device)
    fused_moe_prefill.repack_from_wgs(
        state["w13"], state["w2"], state["scales_6bit"], w13, w2
    )
    return fused_moe_prefill.routed_experts(
        hidden_states,
        topk_ids,
        topk_scores,
        w13,
        w2,
        state["gs13"],
        state["gs2"],
        layer.local_expert_offset,
        state["norm_eff"],
        state["eps"],
        True,
        **kwargs,
    )


def _check_prefill(layer, state) -> tuple:
    """(batch sizes, relative errors) of the large-batch path vs Marlin;
    raises on a mismatch.

    At each size the local-route kernel is compared with its torch
    computation, then the twin build with the bounded cross-CTA wait runs, and
    only then the kernel itself.
    """
    dev = layer.w13_weight.device
    norm = layer.post_expert_norm
    fused_moe_prefill.extension()
    tokens = list(_PREFILL_CHECK_TOKENS)
    if 0 < _prefill_min_tokens() < fused_moe_prefill.FINE_MIN_T:
        tokens.insert(0, _prefill_min_tokens())  # small token tiles too
    errors = []
    try:
        for m in tokens:
            hidden, scores, ids = _random_batch(layer, dev, m)
            lo = layer.local_expert_offset
            got = fused_moe_prefill.local_routes(ids, lo)
            want = fused_moe_prefill.route_reference(ids, lo)
            if not all(torch.equal(a, b) for a, b in zip(got, want)):
                raise RuntimeError(f"local-route kernel mismatch at {m} tokens")
            ref = layer._forward_marlin(hidden, scores, ids, norm, None).float()
            hang = torch.zeros((1,), dtype=torch.int32, device=dev)
            twin = _prefill_forward(
                layer,
                state,
                hidden,
                scores,
                ids,
                variant=fused_moe_prefill.VARIANT_BOUNDED,
                hang=hang,
            )
            torch.cuda.synchronize()
            if int(hang.item()) != 0:
                raise RuntimeError(f"a cross-CTA wait gave up at {m} tokens")
            err = _relative_error(twin, ref)
            if not err <= _TOL:
                raise RuntimeError(
                    f"large-batch twin vs Marlin relative error {err:.4g} at {m} tokens"
                )
            out = _prefill_forward(layer, state, hidden, scores, ids)
            torch.cuda.synchronize()
            err = _relative_error(out, ref)
            errors.append(round(err, 6))
            if not err <= _TOL:
                raise RuntimeError(
                    f"large-batch vs Marlin relative error {err:.4g} at {m} tokens"
                )
    finally:
        layer.set_post_expert_norm(None)
    return tokens, errors


def _maybe_check_prefill(layer, state) -> None:
    """Enable the large-batch kernel if it matches Marlin on this layer (never
    raises; on any failure the first kernel keeps every batch size)."""
    if _status["prefill"] is False:
        return
    if _prefill_min_tokens() <= 0:
        _status["prefill"] = False
        return
    try:
        tokens, errors = _check_prefill(layer, state)
    except Exception as exc:  # noqa: BLE001 -- mismatch, give-up, build error, memory
        _disable_prefill(f"check against Marlin failed: {exc}")
        return
    _status["prefill"] = True
    logger.info(
        "Fused NVFP4 MoE: large-batch kernel matches Marlin (relative error %s "
        "at %s tokens); batches of >= %d tokens use it.",
        errors,
        tokens,
        _prefill_min_tokens(),
    )


def maybe_convert(method, layer) -> bool:
    """Prepare ``layer``'s experts for the fused path where it applies.

    Returns True when this function finished the layer's weight processing
    (converted to the fused path, or, after a failed check, left on the
    Marlin copy it built), and False when the caller should run the usual
    Marlin processing.
    """
    if not _eligible(layer):
        return False
    # Hand the blocks freed from the previous layer's raw weights back to the
    # device before this layer's fused copies are allocated: the post-load
    # staging releases a layer's raw parameters only after its hook returns, and
    # a smaller fused tensor carved out of such a cached block strands the rest.
    torch.cuda.empty_cache()
    build_failed = False
    try:
        state = _build_state(layer)
    except Exception:  # noqa: BLE001 -- e.g. no CUDA toolchain: keep Marlin
        logger.warning(
            "Fused NVFP4 MoE: building the fused layer failed.", exc_info=True
        )
        build_failed = True
    if build_failed:
        _disable("build error")
        torch.cuda.empty_cache()
        return False
    if state is None:
        return False
    try:
        return _commit(method, layer, state)
    finally:
        # The fused tensors differ in size from the raw ones they replace, so
        # blocks freed here would otherwise stay cached, get split and be
        # stranded; hand them back, since the KV cache is sized from the
        # memory the device reports free.
        torch.cuda.empty_cache()


def _commit(method, layer, state) -> bool:
    native_names = [native for _, native in method._MARLIN_PARAM_ALIASES]
    marlin_names = [alias for alias, _ in method._MARLIN_PARAM_ALIASES]
    build = state["scales_6bit"]
    if build not in _status["checked"]:
        # First layer of this process on this kernel build: build Marlin's
        # copy as well, compare the two paths, then keep exactly one of them.
        method._process_weights_for_marlin(layer)
        try:
            errors = _check_against_marlin(layer, state)
        except Exception as exc:  # noqa: BLE001 -- mismatch or failure: keep Marlin
            state.clear()
            _disable(f"check against Marlin failed: {exc}")
            return True  # Marlin's copy is built and stays
        _status["checked"].add(build)
        logger.info(
            "Fused NVFP4 MoE: matches Marlin (relative error %s at %s tokens).",
            errors,
            list(_CHECK_TOKENS),
        )
        # The large-batch kernel reads a layout rebuilt from this build's.
        _maybe_check_prefill(layer, state)
        _drop_params(layer, marlin_names)
    else:
        _drop_params(layer, native_names)
    layer._fused_nvfp4_state = state
    _status["layers"] += 1
    _status["bytes"] += state["bytes"]
    return True


def forward(layer, hidden_states, topk_scores, topk_ids):
    """Routed experts of a converted layer (any batch size)."""
    state = layer._fused_nvfp4_state
    if not _status["logged"]:
        _status["logged"] = True
        logger.info(
            "Fused NVFP4 MoE active: %d layers, %.2f GB of expert weights; "
            "large-batch kernel %s; post-expert norm weights as stock binds them "
            "(%d of %d channels differed under the earlier 1 + (w - 1) form).",
            _status["layers"],
            _status["bytes"] / 2**30,
            ("from %d tokens" % _prefill_min_tokens()) if _status["prefill"] else "off",
            _status["norm_changed"],
            _status["norm_channels"],
        )
    if _status["prefill"] and hidden_states.shape[0] >= _prefill_min_tokens():
        try:
            return _prefill_forward(layer, state, hidden_states, topk_scores, topk_ids)
        except Exception as exc:  # noqa: BLE001 -- never fail a batch: fall back
            # Keep the layout buffer: prefill graphs captured before this call
            # hold its address. Their replays still run the large-batch kernel
            # (a graph does not consult this flag), which stays correct because
            # the buffer stays allocated.
            _disable_prefill(f"error in a call: {exc!r}", release_layout=False)
    return fused_moe.routed_experts(
        hidden_states,
        topk_ids,
        topk_scores,
        state,
        layer.local_expert_offset,
        layer.num_local_experts,
    )
