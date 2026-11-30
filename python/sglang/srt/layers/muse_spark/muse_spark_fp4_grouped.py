"""Grouped sm_90 kernel for Muse Spark's NVFP4 (W4A16) routed experts, a peer of Marlin.

Chosen per layer when its weights are prepared: on a supported device and expert
geometry the checkpoint tensors are repacked for `kernels/ops/moe/nvfp4_grouped_sm90.py`
instead of Marlin (one copy either way). Each kernel build is first validated on a real
layer against that layer's Marlin preparation. Rows outside the limits keep that layer
on Marlin, and from then on every later layer is enabled only by its own validation
(at most _MAX_VALIDATIONS in all; a layer past them stays on Marlin); any other failure
leaves that layer and every later one on Marlin. The kernel's epilogues reproduce
Marlin's conversion and global-scale rounding, so its rows are Marlin's up to FP32
accumulation order.
"""

# Review map: seven parts, each readable and revertible on its own; part 6 is the only large one.
#   1. HiCache merged write-back: kernels/jit/csrc/kvcacheio/staged_write_back.cuh.
#   2. Prompt segment cache: srt/entrypoints/openai/parallel_prompt_encode.py.
#   3. No prompt-text decode when the ids are sent as they are: srt/entrypoints/openai/serving_chat.py.
#   4. Draft batch preparation and column-sharded context projection: srt/speculative/dflash_*_v2.py.
#   5. Prefill row-sharded projections and SP tail: srt/models/muse_spark.py, srt/environ.py.
#   6. Grouped NVFP4 experts for sm_90: kernels/jit/csrc/moe/nvfp4_grouped_sm90*.cuh, kernels/ops/moe/,
#      this module, and its call sites in muse_spark_nvfp4_moe.py and muse_spark_fp4_moe.py.
#   7. Marlin M-block rule and lock arrays: muse_spark_fp4_moe.py.
# Parts 6 and 7 share muse_spark_fp4_moe.py. Part 6 is checked at load by _validate below.

from __future__ import annotations

import logging
from typing import Callable, Optional

import torch
from torch import nn

from sglang.kernels.ops.moe import nvfp4_grouped_sm90 as grouped
from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
    fused_post_expert_norm_weighted_sum,
    fused_post_expert_norm_weighted_sum_rows,
)
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

MARLIN = "marlin"
SM90_GROUPED = "sm90_grouped"
_RAW = ("gate_up_proj", "down_proj")
_RAW += ("gate_up_proj_weight_scale", "down_proj_weight_scale")
_MARLIN_TENSORS = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
_MARLIN_TENSORS += ("w13_weight_scale_2", "w2_weight_scale_2")
_PACKED = ("w13_grouped_weight", "w2_grouped_weight", "w13_grouped_scale")
_PACKED += ("w2_grouped_scale", "grouped_expert_map")
_META = ("grouped_num_sms",)

# Kernel build state: absent untested, None validated, str why it was rejected;
# a validated build serves every later layer that passes the scan (_ineligible), until
# a validation finds rows outside the limits: _EACH_LAYER then holds that reason and
# each later layer is enabled only by its own validation.
_BUILD = "sm90_grouped"
_EACH_LAYER = "sm90_grouped, each layer"
_build_state: dict[str, Optional[str]] = {}
# Ordinary declines log one INFO line per process; each distinct unexpected failure logs
# an ERROR and keeps the MoE layers (preparation order) it left on Marlin.
_decline_logged = False
# Every ordinary decline: reason -> MoE layer (preparation order; None at construction).
_declines: dict[str, list[Optional[int]]] = {}
_failures: dict[str, list[int]] = {}
_MAX_FAILURE_LINES = 8  # arbitrary bound on ERROR lines; every reason stays in _failures
_layers_prepared = 0
# One per NVFP4 MoE layer of Muse Spark (60), so after a mismatch every layer can be
# decided by its own validation; a count, not a time, so every run enables the same
# layers. Measured on an H200, a validated layer takes 1.1-1.4 s to prepare and one on
# the validated build 0.3 s: the 59 after a first one add ~47-65 s to a rank's startup.
_MAX_VALIDATIONS = 60
_validations = 0


class MarlinMismatch(RuntimeError):
    """The grouped rows of a validation case lie outside the limits against Marlin."""


# Token counts from the kernels' structure, on skewed routes over all experts: route_kernel's
# blocks and iterations per warp (ROUTE_*_TOKENS).
#   1     one partial block; at most 8 local rows in 8-row tiles, often no local route
#   8     two full warps, 30 idle
#   33    a partial last block (264 routes)
#   128   exactly one block per warp
#   257   three blocks per warp, the last warp short; hot experts reach 64 / 128-row tiles
#   767   one full iteration and a two-block tail, the last warp short
#   2047  four iterations, the last warp short; hot experts fill several 128-row tiles
#   2048  exactly four iterations per warp
#   2049  a one-block fifth iteration
_BLOCK, _STEP = grouped.ROUTE_BLOCK_TOKENS, grouped.ROUTE_STEP_TOKENS
_ITER4 = 4 * _STEP
_TEST_TOKENS = (1, 8, 33, _BLOCK, 2 * _BLOCK + 1, _STEP + 2 * _BLOCK - 1)
_TEST_TOKENS += (_ITER4 - 1, _ITER4, _ITER4 + 1)
# Captured, then replayed on new inputs: a decode-sized batch and two prefill sizes.
_GRAPH_TOKENS = (16, _ITER4 - 1, _ITER4 + 1)
# Up to NARROW_MAX_TOKENS (1 .. 128 and 16 above) the plan has 8- and 16-row tiles.
# Forced local row counts for it: no tile, then every width at its edges (8, 16, 32,
# 64, 128 rows, a 128-row tile plus 8 and 16, two 128-row tiles); one more plan holds
# all of them.
_NARROW = grouped.NARROW_MAX_TOKENS
_NARROW_ROWS = (0, 1, 4, 8, 9, 16, 17, 32, 33, 64, 128, 129, 144, _NARROW)
# Limits on post-norm rows (RMS 1) and the finalized partial, measured on NVFP4 weights;
# 3.5x / 3.9x / 4.5x the worst of Marlin reruns, other M blocks and reordered FP32 sums.
_MAX_ROUTE_RMS, _MAX_COORD, _MAX_REL_L2 = 1e-2, 0.2, 2e-3
# Past _MAX_COORD, a coordinate fails only on its raw BF16 values;
# |a - b| > _MAX_ULPS spacings at max(|a|, |b|, _ULP_FLOOR x that Marlin row's RMS).
# Both measured on H200: grouped and Marlin rows against an FP64 reference.
_MAX_ULPS, _ULP_FLOOR = 4.0, 2.0**-8
# FP32 elements per chunk of the coordinate test (8 MiB); arbitrary, it keeps the test's
# temporaries to a few chunks at any batch size.
_ULP_CHUNK = 2**21
# Repeated for determinism; its grouped and Marlin times are logged, not compared.
_TIMED_TOKENS = _TEST_TOKENS[-1]


def unsupported_reason(*, layer: nn.Module, capability) -> Optional[str]:
    """Why the grouped kernel cannot serve `layer`, or None; no weight is touched."""
    if envs.SGLANG_MUSE_SPARK_NVFP4_W4A16_KERNEL.get() == MARLIN:
        return f"SGLANG_MUSE_SPARK_NVFP4_W4A16_KERNEL={MARLIN}"
    if capability != (9, 0):
        if capability is None:
            return "needs CUDA"
        return f"needs SM90, device is SM{capability[0]}{capability[1]}"
    # Built for one TP8 / EP8 rank of Muse Spark (32 local experts, top-8, hidden = intermediate = 4096)
    # on sm_90; any other geometry or device, Blackwell included, returns a reason and the layer keeps
    # its existing expert path.
    geometry = (
        layer.hidden_size,
        layer.intermediate_size_per_partition,
        layer.num_local_experts,
        layer.top_k,
    )
    supported = (grouped.HIDDEN, grouped.HIDDEN, grouped.LOCAL_EXPERTS, grouped.TOP_K)
    if geometry != supported:
        return f"(hidden, intermediate, local experts, top_k) {geometry} != {supported}"
    if layer.params_dtype != torch.bfloat16 or layer.quant_config.group_size != 16:
        return "needs BF16 activations and NVFP4 group size 16"
    return None


def decline(reason: str, *, index: Optional[int] = None) -> None:
    """Keep Marlin for `reason`: logged once per process, an error in strict mode.

    index: the MoE layer (preparation order) a weight scan declined; None at construction.
    """
    global _decline_logged
    if envs.SGLANG_MUSE_SPARK_NVFP4_W4A16_KERNEL.get() == SM90_GROUPED:
        raise ValueError(f"W4A16 kernel {SM90_GROUPED} requested, but: {reason}")
    _declines.setdefault(reason, []).append(index)
    if not _decline_logged:
        _decline_logged = True
        logger.info("[muse-fp4] sm90 grouped W4A16 kernel not used: %s", reason)


def preparation_failures() -> dict[str, list[int]]:
    """Unexpected failures so far: reason -> MoE layers (preparation order) on Marlin."""
    return {reason: list(layers) for reason, layers in _failures.items()}


def preparation_declines() -> dict[str, list[Optional[int]]]:
    """Ordinary declines so far: reason -> MoE layer per decline (None at construction)."""
    return {reason: list(layers) for reason, layers in _declines.items()}


def prepare_w4a16_experts(
    layer: nn.Module, *, prepare_marlin: Callable[[nn.Module], None]
) -> str:
    """Prepare `layer` for the grouped kernel, else Marlin; returns the kernel used.

    Transactional: the checkpoint tensors (or Marlin's, made by the validation) stay
    until the grouped parameters are all registered; any earlier failure rolls them back.
    """
    global _layers_prepared, _validations
    index, _layers_prepared = _layers_prepared, _layers_prepared + 1
    packed = meta = None
    build_tried = False
    eager_workspaces = set(layer._marlin_workspaces)
    try:
        reason = _ineligible(layer)
        if reason is not None:
            decline(reason, index=index)
        elif _build_state.get(_BUILD) is not None:  # an earlier failure rejected it
            _failures.setdefault(_build_state[_BUILD], []).append(index)
        elif _needs_validation() and _validations >= _MAX_VALIDATIONS:
            unvalidated = (
                f"not validated: all {_MAX_VALIDATIONS} validations used after rows "
                "outside the limits"
            )
            _report_failure(unvalidated, index, later_layers=True)
        else:
            build_tried = True
            packed, meta = _pack(layer)
            if _needs_validation():
                _validations += 1
                _validate(layer, packed, meta, prepare_marlin)  # prepares Marlin
                _build_state[_BUILD] = None
            _commit(layer, packed, meta)
            return SM90_GROUPED
    except Exception as e:
        packed = meta = None  # free the rejected tensors before Marlin's preparation
        _rollback(layer, eager_workspaces)
        if envs.SGLANG_MUSE_SPARK_NVFP4_W4A16_KERNEL.get() == SM90_GROUPED:
            raise
        reason = f"{type(e).__name__}: {e}"
        mismatch = isinstance(e, MarlinMismatch)
        if mismatch:  # this layer's own rows; a later pass never clears it
            _build_state.setdefault(_EACH_LAYER, reason)
        elif build_tried:
            _build_state[_BUILD] = reason
        _report_failure(reason, index, later_layers=build_tried and not mismatch)
    return _ensure_marlin(layer, prepare_marlin)


def _needs_validation() -> bool:
    """The build is untested, or a validation found rows outside the limits."""
    return _BUILD not in _build_state or _EACH_LAYER in _build_state


def _report_failure(reason: str, index: int, *, later_layers: bool) -> None:
    layers = _failures.setdefault(reason, [])
    layers.append(index)
    if len(layers) == 1 and len(_failures) <= _MAX_FAILURE_LINES:
        logger.error(
            "[muse-fp4] sm90 grouped W4A16 kernel failed on MoE layer %d: %s; "
            "Marlin for it%s",
            index,
            reason,
            " and later layers" if later_layers else "",
        )


def grouped_expert_rows(
    layer: nn.Module, hidden_states: torch.Tensor, topk_ids: torch.Tensor
):
    """(y [rows, H], row_ids [T, 8], local_ids [T, 8]) from the packed weights."""
    return grouped.grouped_expert_rows(
        hidden_states.contiguous(),
        topk_ids.to(torch.int32).contiguous(),
        w13=layer.w13_grouped_weight,
        w2=layer.w2_grouped_weight,
        w13_scale=layer.w13_grouped_scale,
        w2_scale=layer.w2_grouped_scale,
        expert_map=layer.grouped_expert_map,
        num_sms=layer.grouped_num_sms,
    )


def _gate_global_scale(layer: nn.Module) -> torch.Tensor:
    w13_scale_2 = layer.gate_up_proj_weight_scale_2
    if w13_scale_2.dim() == 2:
        # Marlin's gate-column collapse; the post-expert norm cancels the up/gate ratio.
        w13_scale_2 = w13_scale_2[:, 0]
    return w13_scale_2


def _ineligible(layer: nn.Module) -> Optional[str]:
    """Why the layer's tensors are outside the validated regime, or None (a scan)."""
    for weight, scale in (
        (layer.gate_up_proj, layer.gate_up_proj_weight_scale),
        (layer.down_proj, layer.down_proj_weight_scale),
    ):
        if not grouped.decodes_like_marlin(weight, scale):
            return (
                "negative or NaN block scales, or nonzero codes under zero or "
                "subnormal ones"
            )
    for scale_2 in (_gate_global_scale(layer), layer.down_proj_weight_scale_2):
        if grouped.kernel_global_scale(scale_2) is None:
            return "global scales negative, NaN or >= 4"
    return None


def _pack(layer: nn.Module):
    dev = layer.gate_up_proj.device
    expert_map = layer._expert_map
    if expert_map is None:
        expert_map = torch.arange(grouped.LOCAL_EXPERTS, dtype=torch.int32, device=dev)
    w13 = grouped.repack_nvfp4_weight(
        layer.gate_up_proj, layer.gate_up_proj_weight_scale, gated=True
    )
    # The loader frees a layer's checkpoint tensors only after its hook returns, so the
    # previous layer's are cached here: w2 (288 MiB) would split its 512 MiB block.
    # Every empty_cache() in this module runs while weights load, never while serving.
    torch.cuda.empty_cache()
    packed = dict(
        w13_grouped_weight=w13,
        w2_grouped_weight=grouped.repack_nvfp4_weight(
            layer.down_proj, layer.down_proj_weight_scale, gated=False
        ),
        w13_grouped_scale=grouped.kernel_global_scale(_gate_global_scale(layer)),
        w2_grouped_scale=grouped.kernel_global_scale(layer.down_proj_weight_scale_2),
        grouped_expert_map=expert_map.to(device=dev, dtype=torch.int32).contiguous(),
    )
    num_sms = torch.cuda.get_device_properties(dev).multi_processor_count
    return packed, dict(grouped_num_sms=num_sms)


def _commit(layer: nn.Module, packed: dict, meta: dict) -> None:
    for name, tensor in packed.items():
        layer.register_parameter(name, nn.Parameter(tensor, requires_grad=False))
    for name, value in meta.items():
        setattr(layer, name, value)
    layer.w4a16_kernel = SM90_GROUPED
    try:  # the layer is complete; a failure from here on only leaks memory
        for name in _RAW + _MARLIN_TENSORS + ("workspace",):
            _drop(layer, name)
        layer._marlin_workspaces.clear()  # the validation's eager Marlin lock arrays
        torch.cuda.empty_cache()  # packed blocks match no freed checkpoint block
    except Exception as e:
        logger.warning("[muse-fp4] releasing replaced expert tensors failed: %s", e)


def _rollback(layer: nn.Module, eager_workspaces: set) -> None:
    for name in _PACKED + _META:
        _drop(layer, name)
    # The validation's eager Marlin lock arrays; the prepared `workspace` stays.
    for key in set(layer._marlin_workspaces) - eager_workspaces:
        del layer._marlin_workspaces[key]
    layer.w4a16_kernel = MARLIN


def _ensure_marlin(layer: nn.Module, prepare_marlin) -> str:
    if not _marlin_ready(layer):
        if not all(name in layer._parameters for name in _RAW):
            raise RuntimeError("NVFP4 experts lost their checkpoint and Marlin tensors")
        torch.cuda.empty_cache()
        prepare_marlin(layer)
        if not _marlin_ready(layer):
            raise RuntimeError("Marlin preparation of the NVFP4 experts is incomplete")
    layer.w4a16_kernel = MARLIN
    return MARLIN


def _marlin_ready(layer: nn.Module) -> bool:
    return (
        all(name in layer._parameters for name in _MARLIN_TENSORS)
        and "workspace" in layer.__dict__
        and not any(name in layer._parameters for name in _RAW)
    )


def _drop(layer: nn.Module, name: str) -> None:
    if name in layer._parameters:
        del layer._parameters[name]
    elif name in layer._buffers:
        del layer._buffers[name]
    elif name in layer.__dict__:
        delattr(layer, name)


def _norm_params(layer: nn.Module):
    """The finalize's post-expert norm (weight, eps, weight-first) of this layer."""
    if layer.post_expert_norm is not None:
        layer.set_post_expert_norm(layer.post_expert_norm)
        return (
            layer._post_expert_norm_weight,
            layer._post_expert_norm_eps,
            layer._post_expert_norm_weight_first,
        )
    dev = layer.gate_up_proj.device
    return torch.ones(layer.hidden_size, dtype=torch.bfloat16, device=dev), 1e-8, True


def _post_norm(rows, weight, eps, weight_first):
    w = weight.float()
    y = rows * w if weight_first else rows
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    return y if weight_first else y * w


def _bf16_ulps(a, b):
    """|a - b| in BF16 spacings at max(|a|, |b|, _ULP_FLOOR x RMS of b's row)."""
    # FP64 RMS: an FP32 sum of squares overflows from |b| ~ 2^58, and an infinite floor
    # would read every difference as 0 ulps.
    rms = b.double().pow_(2).mean(-1, keepdim=True).sqrt_().float()
    m = torch.maximum(torch.maximum(a.abs(), b.abs()), rms.mul_(_ULP_FLOOR))
    # The exponent bits give 2^floor(log2 m); BF16 keeps 7 explicit mantissa bits, and
    # below 2^-126 its spacing is the subnormal one, 2^-133.
    pow2 = (m.clamp_(min=2.0**-126).view(torch.int32) & 0x7F800000).view(torch.float32)
    return (a - b).abs_().div_(pow2).mul_(128)


def _norm_overflows(rows, weight, eps, weight_first):
    """Rows whose FP32 sum of squares in _post_norm is inf (it maps them to zeros)."""
    y = rows * weight.float() if weight_first else rows
    return ~torch.isfinite(y.pow(2).mean(-1, keepdim=True))


def _coordinate_ulps(a, b, diff, norm) -> float:
    """Worst _bf16_ulps where |diff| > _MAX_COORD, u is not finite or a row's post-norm
    overflowed, _ULP_CHUNK elements at a time."""
    rows = max(1, _ULP_CHUNK // a.shape[-1])
    worst = torch.zeros((), device=a.device)
    for i in range(0, a.shape[0], rows):
        x, y = a[i : i + rows], b[i : i + rows]
        u = _bf16_ulps(x, y)
        read = (diff[i : i + rows].abs() > _MAX_COORD) | ~torch.isfinite(u)
        read |= _norm_overflows(x, *norm) | _norm_overflows(y, *norm)
        worst = torch.maximum(worst, torch.where(read, u, 0.0).max())
    return worst.item()


def compare_with_marlin(t, lid, ref_lid, rows, ref_rows, out, ref_out, norm) -> str:
    """Raise unless the candidate matches Marlin per route and on the finalized partial.

    rows / ref_rows: [T, k, H] expert rows (live slots compared); out / ref_out: the
    finalized local partials; norm: (weight, eps, weight_first) of the post-expert norm.
    """
    if not torch.equal(lid, ref_lid):
        raise RuntimeError(f"T={t}: local expert ids differ from Marlin's")
    live = lid >= 0
    a, b = rows[live].float(), ref_rows[live].float()
    for what, x in (("expert", a), ("Marlin expert", b), ("output", out)):
        if not bool(torch.isfinite(x.float()).all()):
            raise RuntimeError(f"T={t}: non-finite {what} rows")
    if not bool(torch.isfinite(ref_out.float()).all()):
        raise RuntimeError(f"T={t}: non-finite Marlin output")
    route = coord = 0.0
    if b.numel():
        diff = _post_norm(a, *norm) - _post_norm(b, *norm)
        route = diff.pow(2).mean(-1).sqrt().max().item()
        coord = _coordinate_ulps(a, b, diff, norm)
    o, r = out.float(), ref_out.float()
    rel = ((o - r).norm() / r.norm().clamp(min=1e-30)).item()
    ok = route <= _MAX_ROUTE_RMS and coord <= _MAX_ULPS and rel <= _MAX_REL_L2
    if not ok:  # NaN fails too
        raise MarlinMismatch(
            f"T={t}: worst route RMS {route:.2e}, coordinate {coord:.2e}, "
            f"rel L2 {rel:.2e} (coordinate in BF16 ulps past {_MAX_COORD} post-norm)"
        )
    return f"T={t} {route:.1e}/{coord:.1e}/{rel:.1e}"


def _same_bits(a: list, b: list) -> bool:
    """Bitwise equality of results (NaN-safe; non-finite rows are reported later)."""
    bits = lambda t: t.view(torch.int16) if t.dtype == torch.bfloat16 else t
    return all(torch.equal(bits(x), bits(y)) for x, y in zip(a, b))


def _routes(num_tokens: int, num_experts: int, gen: torch.Generator, dev):
    weight = torch.arange(1, num_experts + 1, device=dev, dtype=torch.float32) ** -0.8
    weight = weight[torch.randperm(num_experts, generator=gen, device=dev)]
    ids = torch.multinomial(weight.expand(num_tokens, -1), grouped.TOP_K, generator=gen)
    scores = torch.rand(num_tokens, grouped.TOP_K, generator=gen, device=dev)
    return ids.to(torch.int32), scores


def _forced_routes(num_tokens: int, counts, local_ids: list, gen, dev):
    """Routes giving the i-th local expert counts[i] rows; free slots are -1.

    The experts' token windows lie end to end around the batch, so a token holds at
    most ceil(sum(counts) / num_tokens) routes and no expert twice.
    """
    ids = [[-1] * grouped.TOP_K for _ in range(num_tokens)]
    used = [0] * num_tokens
    start = 0
    for expert, count in zip(local_ids, counts):
        for t in range(start, start + count):
            t %= num_tokens
            ids[t][used[t]] = expert
            used[t] += 1
        start += count
    scores = torch.rand(num_tokens, grouped.TOP_K, generator=gen, device=dev)
    return torch.tensor(ids, dtype=torch.int32, device=dev), scores


def _time(fn, reps: int = 5) -> float:
    fn()
    times = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[reps // 2]


def _replay_cases(run, pairs):
    """Capture `run` on each pair's first inputs, replay it on the second; yields each
    case (inputs, eager outputs) after its capture pool is released."""
    side = torch.cuda.Stream()
    for static, fresh in pairs:
        t = fresh[0].shape[0]
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            # The eager result, which is also the warm-up outside the capture: its
            # scratch is freed before the capture pool exists.
            eager = run(*fresh)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run(*static)
        for dst, src in zip(static, fresh):
            dst.copy_(src)
        graph.replay()
        same = _same_bits(captured, eager)
        del graph, captured, static
        torch.cuda.empty_cache()  # a released capture pool is returned only here
        if not same:
            raise RuntimeError(f"T={t}: graph replay differs from the eager result")
        yield (*fresh, *eager)
        del fresh, eager


def _validate(layer: nn.Module, packed: dict, meta: dict, prepare_marlin) -> None:
    """Grouped vs Marlin on this layer's weights (raises on mismatch); preps Marlin."""
    dev = layer.gate_up_proj.device
    gen = torch.Generator(device=dev)
    gen.manual_seed(0)
    norm = _norm_params(layer)

    def experts(hidden, ids):
        return grouped.grouped_expert_rows(
            hidden,
            ids,
            w13=packed["w13_grouped_weight"],
            w2=packed["w2_grouped_weight"],
            w13_scale=packed["w13_grouped_scale"],
            w2_scale=packed["w2_grouped_scale"],
            expert_map=packed["grouped_expert_map"],
            num_sms=meta["grouped_num_sms"],
        )

    def run(hidden, ids, scores):  # no host synchronization: also runs under capture
        y, rrow, lid = experts(hidden, ids)
        out = fused_post_expert_norm_weighted_sum_rows(y, rrow, scores, *norm)
        # Dead slots (row -1) have no row; y is unwritten when no route is local.
        rows = torch.where((lid >= 0).unsqueeze(-1), y[rrow.clamp(min=0).long()], 0)
        return rows, lid, out

    def inputs(t):
        hidden = torch.randn(t, grouped.HIDDEN, generator=gen, device=dev)
        ids, scores = _routes(t, layer.global_num_experts, gen, dev)
        return hidden.to(torch.bfloat16), ids, scores

    def check(hidden, ids, scores, rows, lid, out) -> str:
        # Reference: Marlin at the layer's M-block choice (_select_marlin_block_size_m,
        # one of _MARLIN_BLOCK_SIZE_M_CANDIDATES); a change can change which layers pass.
        ref_rows, ref_lid = layer._marlin_expert_outputs(hidden, scores, ids)
        ref_out = fused_post_expert_norm_weighted_sum(
            ref_rows, scores, norm_weight=norm[0], eps=norm[1],
            weight_first=norm[2], slot_expert_ids=ref_lid,
        )  # fmt: skip
        ref_lid = ref_lid.view_as(lid)
        t = hidden.shape[0]
        return compare_with_marlin(t, lid, ref_lid, rows, ref_rows, out, ref_out, norm)

    # Marlin's layout replaces the checkpoint tensors before any case runs, and each case
    # is checked and released before the next: three layouts coexist only while Marlin
    # repacks.
    torch.cuda.empty_cache()  # the repack's freed temporaries
    prepare_marlin(layer)
    report = []
    for t in _TEST_TOKENS:
        hidden, ids, scores = inputs(t)
        result = run(hidden, ids, scores)
        if t == _TIMED_TOKENS:
            # The kernel is deterministic by construction: no atomic accumulation, each
            # output tile summed in a fixed order whatever CTA claims it.
            if not _same_bits(run(hidden, ids, scores), result):
                raise RuntimeError("grouped kernel is not deterministic")
            fast = _time(lambda: experts(hidden, ids))  # logged, never compared
            slow = _time(lambda: layer._marlin_expert_outputs(hidden, scores, ids))
        report.append(check(hidden, ids, scores, *result))
        del result
    del hidden, ids, scores
    torch.cuda.empty_cache()  # the eager cases' blocks; a capture pool cannot reuse them
    for case in _replay_cases(run, ((inputs(t), inputs(t)) for t in _GRAPH_TOKENS)):
        report.append(check(*case))
        del case
    # The narrow plan's own cases come last: the cases above keep their random draws.
    local_ids = torch.nonzero(packed["grouped_expert_map"] >= 0).flatten().tolist()

    def forced(t, counts):
        ids, scores = _forced_routes(t, counts, local_ids, gen, dev)
        hidden = torch.randn(t, grouped.HIDDEN, generator=gen, device=dev)
        return hidden.to(torch.bfloat16), ids, scores

    cases = [inputs(_NARROW)] + [forced(max(8, c), (c, c)) for c in _NARROW_ROWS]
    cases.append(forced(_NARROW, _NARROW_ROWS))
    for case in cases:
        report.append(check(*case, *run(*case)))
    del cases, case
    torch.cuda.empty_cache()
    # Replays under changed routes: skewed -> every width, no local route -> skewed.
    pairs = (
        (inputs(_NARROW), forced(_NARROW, _NARROW_ROWS)),
        (forced(_NARROW, ()), inputs(_NARROW)),
    )
    for case in _replay_cases(run, pairs):
        report.append(check(*case))
        del case
    logger.info(
        "[muse-fp4] sm90 grouped W4A16 kernel validated against Marlin (route RMS / "
        "coordinate BF16 ulps past 0.2 / rel L2): %s; "
        "grouped vs Marlin at T=%d %.3f vs %.3f ms",
        ", ".join(report),
        _TIMED_TOKENS,
        fast,
        slow,
    )


__all__ = [
    "MARLIN",
    "SM90_GROUPED",
    "MarlinMismatch",
    "unsupported_reason",
    "decline",
    "preparation_failures",
    "preparation_declines",
    "prepare_w4a16_experts",
    "grouped_expert_rows",
    "compare_with_marlin",
]
