"""Dense BF16 execution of NVFP4 Marlin MoE experts for long extends.

Marlin converts each FP4 weight to BF16 in registers once per M tile. When the
experts see hundreds of routes each, as in long prefill chunks, that repeated
conversion rather than the tensor cores bounds the GEMMs. This path expands
each expert's Marlin-packed weights once per call, one column slice at a time,
into the exact BF16 operand Marlin forms in registers, and runs the BF16 Triton
MoE kernel on it with Marlin's per-expert global-scale epilogue.

At load time the expanded weights of every expert are compared with what Marlin
itself computes, and the path is enabled only if it beats Marlin on the device.
"""

from __future__ import annotations

import logging
from typing import List, Optional

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_exec

logger = logging.getLogger(__name__)

# 16-row K groups of a 64-column Marlin tile expanded by one program.
_EXPAND_K_GROUPS = 4
_CONFIG_KEYS = (
    "BLOCK_SIZE_M",
    "BLOCK_SIZE_N",
    "BLOCK_SIZE_K",
    "GROUP_SIZE_M",
    "num_warps",
    "num_stages",
)
# Routes per expert from which the dense path runs, decided on the first layer
# and shared by all layers (0: disabled).
_min_routes: Optional[int] = None
# Layers on which the dense path was enabled at load.
_enabled_layers: List[torch.nn.Module] = []
# Load-time measurements of the expert engines on the first layer, logged once
# memory sizing is final (see engine_report).
_report: List[str] = []
# Token counts at which the first layer's Marlin experts are timed at load.
_PROFILE_TOKENS = (8, 32, 128, 256, 1024, 4096)
# Standard large-M BF16 tiles timed against the tuned config at load, at the
# extend size the dense path serves most (a full prefill chunk). They share its
# K block, so each output element accumulates in the same order.
_TILE_TOKENS = 16384
_CANDIDATE_TILES = tuple(
    dict(
        BLOCK_SIZE_M=m,
        BLOCK_SIZE_N=n,
        BLOCK_SIZE_K=64,
        GROUP_SIZE_M=8,
        num_warps=warps,
        num_stages=stages,
    )
    for m, n, warps, stages in ((128, 128, 8, 3), (128, 256, 8, 3), (64, 256, 4, 4))
)
# The tile chosen at load for both projections (None: the tuned config).
_tile: Optional[dict] = None


@triton.jit
def _expand_marlin_nvfp4_kernel(
    q_ptr,
    s_ptr,
    out_ptr,
    size_n,
    num_k_groups,
    first_chunk,
    stride_qe,
    stride_se,
    stride_oe,
    stride_on,
    K_GROUPS: tl.constexpr,
):
    # gptq_marlin_repack stores each 16 x 64 (k x n) tile as 128 int32 words:
    # word 4 * (4 * (n % 8) + (k % 8) // 2) + (n % 64) // 16 holds the FP4 code
    # of (n, k) at bit 4 * (2 * ((n % 16) // 8) + (k % 16) // 8 + 4 * (k % 2)).
    # marlin_permute_scales and nvfp4_marlin_process_scales keep one scale byte
    # per (k // 16, n), permuted within each group of 64 columns.
    expert = tl.program_id(0).to(tl.int64)
    col_chunk = tl.program_id(1)
    chunk = first_chunk + col_chunk
    n = tl.arange(0, 64)[:, None]
    kc = tl.arange(0, 16 * K_GROUPS)[None, :]
    kk = kc % 16
    kg = tl.program_id(2) * K_GROUPS + kc // 16
    mask = (kg < num_k_groups) & (n < 64)
    word_idx = 4 * (4 * (n % 8) + (kk % 8) // 2) + n // 16
    shift = 4 * (2 * ((n % 16) // 8) + kk // 8 + 4 * (kk % 2))
    y = 8 * (n % 8) + (n % 16) // 8 + 2 * (n // 16)
    ym = y % 4
    scale_idx = 4 * (y // 4) + ym + (ym == 1).to(tl.int32) - (ym == 2).to(tl.int32)

    word = tl.load(
        q_ptr + expert * stride_qe + kg * (2 * size_n) + 128 * chunk + word_idx,
        mask=mask,
        other=0,
    )
    code = (word >> shift) & 15
    sbyte = tl.load(
        s_ptr + expert * stride_se + kg * size_n + 64 * chunk + scale_idx,
        mask=mask,
        other=0,
    ).to(tl.int32)

    # Marlin places the code's exponent and mantissa bits into a BF16, which is
    # the E2M1 value times 2^-126, and builds the scale from the stored byte b as
    # the BF16 with exponent field 128 * (b >> 7) + ((b >> 3) & 15) and mantissa
    # b & 7. Their product is |s| * 2^-119 times the E2M1 value when b >= 128 and
    # rounds to zero otherwise. Every value below is a normal FP32 number, and
    # the product has at most 6 significant bits, so the BF16 store is exact.
    low = code & 7
    magnitude = tl.where(
        low >= 2,
        ((low << 22) + (126 << 23)).to(tl.float32, bitcast=True),
        0.5 * low.to(tl.float32),
    )
    value = tl.where((code & 8) != 0, -magnitude, magnitude)
    scale = tl.where(
        sbyte >= 128, ((sbyte << 20) - (14 << 23)).to(tl.float32, bitcast=True), 0.0
    )
    tl.store(
        out_ptr + expert * stride_oe + (col_chunk * 64 + n) * stride_on + kg * 16 + kk,
        (value * scale).to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def expand_marlin_nvfp4(
    qweight: torch.Tensor, scales: torch.Tensor, n0: int, out: torch.Tensor
) -> None:
    """Write the BF16 weights of output rows [n0, n0 + out.shape[1]) into out.

    qweight is [E, K / 16, 2 * N] int32 and scales is [E, K / 16, N] E4M3, both
    in Marlin's layout; out is a contiguous [E, width, K] BF16 tensor.
    """
    num_experts, num_k_groups, packed_n = qweight.shape
    size_n = packed_n // 2
    width = out.shape[1]
    assert qweight.is_contiguous() and scales.is_contiguous() and out.is_contiguous()
    assert scales.shape == (num_experts, num_k_groups, size_n)
    assert out.shape == (num_experts, width, 16 * num_k_groups)
    assert n0 % 64 == 0 and width % 64 == 0 and n0 + width <= size_n
    grid = (num_experts, width // 64, triton.cdiv(num_k_groups, _EXPAND_K_GROUPS))
    _expand_marlin_nvfp4_kernel[grid](
        qweight,
        scales.view(torch.uint8),
        out,
        size_n,
        num_k_groups,
        n0 // 64,
        qweight.stride(0),
        scales.stride(0),
        out.stride(0),
        out.stride(1),
        K_GROUPS=_EXPAND_K_GROUPS,
    )


def _slice_width(size_n: int, elems_per_row: int, capacity: int, block_n: int) -> int:
    """Widest power-of-two fraction of size_n whose expanded weights fit, or 0."""
    width = size_n
    while width * elems_per_row > capacity and width % 2 == 0:
        width //= 2
    fits = width * elems_per_row <= capacity and size_n % width == 0
    return width if fits and width % 64 == 0 and width % block_n == 0 else 0


def _configs(layer, num_tokens: int, top_k: int, hidden_size: int):
    from sglang.srt.layers.moe.moe_runner.triton_utils import (
        try_get_optimal_moe_config,
    )

    num_experts = layer.num_local_experts
    inter = layer.intermediate_size_per_partition
    up, (down, _) = try_get_optimal_moe_config(
        (num_experts, 2 * inter, hidden_size),
        (num_experts, hidden_size, inter),
        top_k,
        None,
        num_tokens,
        return_down_config=True,
    )
    down = down or up
    if _tile is not None:
        # Both projections share sorted_ids, so they share BLOCK_SIZE_M too.
        return dict(_tile), dict(_tile)
    return (
        {k: up[k] for k in _CONFIG_KEYS if k in up},
        {k: down[k] for k in _CONFIG_KEYS if k in down},
    )


def dense_marlin_moe(
    layer,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> Optional[torch.Tensor]:
    """The Marlin path's [T, top_k, H] expert outputs, local routes only.

    topk_ids holds local expert ids, with -1 for routes to other ranks' experts.
    Returns None, so that the caller runs Marlin, when the expanded weights do
    not fit the scratch buffers or the path fails; a failure disables it for
    this layer.
    """
    try:
        return _dense_marlin_moe(layer, hidden_states, topk_ids, topk_weights)
    except Exception:
        logger.warning(
            "Dense NVFP4 MoE extend disabled for a layer after an error.",
            exc_info=True,
        )
        layer._dense_extend_ok = False
        return None


def _dense_marlin_moe(
    layer,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> Optional[torch.Tensor]:
    from sglang.kernels.ops.activation.activation import silu_and_mul
    from sglang.kernels.ops.moe.fused_moe_triton_kernels import (
        invoke_fused_moe_kernel,
    )
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size

    num_tokens, hidden_size = hidden_states.shape
    if hidden_states.dtype != torch.bfloat16:
        return None
    top_k = topk_ids.shape[1]
    num_experts = layer.num_local_experts
    inter = layer.intermediate_size_per_partition
    routes = num_tokens * top_k
    up_config, down_config = _configs(layer, num_tokens, top_k, hidden_size)
    # The expanded weights live in scratch that the Marlin path allocates anyway:
    # cache2 is unused until the activation writes it, and the part of cache13
    # past cache3 is unused once the activation has read cache1.
    up_width = _slice_width(
        2 * inter, num_experts * hidden_size, routes * inter, up_config["BLOCK_SIZE_N"]
    )
    down_width = _slice_width(
        hidden_size,
        num_experts * inter,
        routes * (max(2 * inter, hidden_size) - hidden_size),
        down_config["BLOCK_SIZE_N"],
    )
    if not up_width or not down_width:
        return None

    sorted_ids, expert_ids, num_post_pad = moe_align_block_size(
        topk_ids, up_config["BLOCK_SIZE_M"], num_experts, ignore_invalid_expert=True
    )
    cache2 = hidden_states.new_empty((routes, inter))
    cache13 = hidden_states.new_empty((routes * max(2 * inter, hidden_size),))
    cache1 = cache13[: routes * 2 * inter].view(routes, 2 * inter)
    cache3 = cache13[: routes * hidden_size].view(routes, hidden_size)

    def project(a, qweight, scales, global_scale, out, scratch, width, a_top_k, cfg):
        size_k = a.shape[1]
        for n0 in range(0, out.shape[1], width):
            weight = scratch[: num_experts * width * size_k].view(
                num_experts, width, size_k
            )
            expand_marlin_nvfp4(qweight, scales, n0, weight)
            invoke_fused_moe_kernel(
                a,
                weight,
                None,
                out[:, n0 : n0 + width],
                None,
                global_scale,
                None,
                topk_weights,
                topk_ids,
                sorted_ids,
                expert_ids,
                num_post_pad,
                False,
                a_top_k,
                cfg,
                tl.bfloat16,
                False,
                False,
                False,
                False,
                False,
                per_expert_out_scale=True,
            )

    project(
        hidden_states,
        layer.w13_weight,
        layer.w13_weight_scale,
        layer.w13_weight_scale_2,
        cache1,
        cache2.view(-1),
        up_width,
        top_k,
        up_config,
    )
    silu_and_mul(cache1, cache2, expert_ids=topk_ids.view(-1), expert_step=1)
    project(
        cache2,
        layer.w2_weight,
        layer.w2_weight_scale,
        layer.w2_weight_scale_2,
        cache3,
        cache13[routes * hidden_size :],
        down_width,
        1,
        down_config,
    )
    return cache3.view(num_tokens, top_k, hidden_size)


def _supported(layer) -> bool:
    w13, w2 = layer.w13_weight, layer.w2_weight
    hidden_size = 16 * w13.shape[1]
    inter = layer.intermediate_size_per_partition
    return (
        envs.SGLANG_NVFP4_MARLIN_DENSE_MIN_ROUTES.get() > 0
        and w13.is_cuda
        and torch.cuda.get_device_capability(w13.device)[0] >= 8
        and not get_exec().deterministic.enable_deterministic_inference
        and hasattr(layer, "_marlin_expert_outputs")
        and layer.moe_runner_config.is_gated
        and layer.params_dtype == torch.bfloat16
        and getattr(layer, "w13_bias", None) is None
        and getattr(layer, "w2_bias", None) is None
        and w13.dtype == w2.dtype == torch.int32
        and w13.shape == (layer.num_local_experts, hidden_size // 16, 4 * inter)
        and w2.shape == (layer.num_local_experts, inter // 16, 2 * hidden_size)
        and layer.w13_weight_scale.dtype == torch.float8_e4m3fn
        and layer.w2_weight_scale.dtype == torch.float8_e4m3fn
        and hidden_size % 128 == 0
        and inter % 64 == 0
    )


def _matches_marlin(layer) -> bool:
    """Whether every expanded weight equals Marlin's own operand, bit for bit.

    Marlin multiplies one-hot rows (an identity matrix) by each expert with unit
    global scales, so its output is exactly the transposed BF16 operand.
    """
    from sgl_kernel.scalar_type import scalar_types

    from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
    from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace

    device = layer.w13_weight.device
    num_experts = layer.num_local_experts
    # Align and launch as the layer's own Marlin path does.
    is_ep = layer._expert_map is not None
    align_experts = layer.global_num_experts if is_ep else num_experts
    unit_scales = torch.ones(num_experts, dtype=torch.bfloat16, device=device)
    workspace = marlin_make_workspace(device, max_blocks_per_sm=4)
    group = min(8, num_experts)
    for qweight, scales in (
        (layer.w13_weight, layer.w13_weight_scale),
        (layer.w2_weight, layer.w2_weight_scale),
    ):
        size_k = 16 * qweight.shape[1]
        size_n = qweight.shape[2] // 2
        eye = torch.eye(size_k, dtype=torch.bfloat16, device=device)
        for e0 in range(0, num_experts, group):
            count = min(group, num_experts - e0)
            ids = torch.arange(e0, e0 + count, dtype=torch.int32, device=device)
            ids = ids.repeat(size_k, 1)
            sorted_ids, expert_ids, num_post_pad = moe_align_block_size(
                ids, 64, align_experts, return_inactive_prefix_count=not is_ep
            )
            marlin = moe_wna16_marlin_gemm(
                eye,
                eye.new_empty((size_k * count, size_n)),
                qweight,
                None,
                scales,
                unit_scales,
                None,
                None,
                None,
                workspace,
                sorted_ids,
                expert_ids,
                num_post_pad,
                torch.ones(ids.shape, dtype=torch.float32, device=device),
                moe_block_size=64,
                top_k=count,
                mul_topk_weights=False,
                is_ep=is_ep,
                b_q_type=scalar_types.float4_e2m1f,
                size_m=size_k,
                size_n=size_n,
                size_k=size_k,
                is_k_full=True,
                use_atomic_add=False,
                use_fp32_reduce=True,
                is_zp_float=False,
                expert_ids_are_sorted=True,
                has_inactive_prefix_count=not is_ep,
            )
            dense = eye.new_empty((count, size_n, size_k))
            expand_marlin_nvfp4(
                qweight[e0 : e0 + count], scales[e0 : e0 + count], 0, dense
            )
            marlin = marlin.view(size_k, count, size_n).permute(1, 2, 0)
            if not torch.equal(marlin, dense):
                return False
    return True


def _time_ms(fn, reps: int = 3) -> float:
    fn()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(reps):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / reps


def _random_routes(layer, num_tokens: int):
    """Activations and uniformly random top-k routes over all global experts."""
    device = layer.w13_weight.device
    hidden_size = 16 * layer.w13_weight.shape[1]
    hidden = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)
    scores = torch.rand(num_tokens, layer.global_num_experts, device=device)
    topk_scores, topk_ids = scores.topk(layer.top_k, dim=1)
    return hidden, topk_scores, topk_ids


def _profile_engines(layer) -> None:
    """Time this layer's Marlin experts, and the dense path where it fits."""
    marlin_us, dense_us = [], []
    for num_tokens in _PROFILE_TOKENS:
        hidden, topk_scores, topk_ids = _random_routes(layer, num_tokens)
        ms = _time_ms(
            lambda: layer._marlin_expert_outputs(hidden, topk_scores, topk_ids), 20
        )
        marlin_us.append(f"{num_tokens}:{1000 * ms:.0f}")
        if num_tokens >= 1024:
            _, local_ids = layer._marlin_expert_outputs(hidden, topk_scores, topk_ids)
            weights = topk_scores.contiguous()
            if _dense_marlin_moe(layer, hidden, local_ids, weights) is not None:
                ms = _time_ms(
                    lambda: _dense_marlin_moe(layer, hidden, local_ids, weights), 5
                )
                dense_us.append(f"{num_tokens}:{1000 * ms:.0f}")
    _report.append(
        "Expert engines at load, us by tokens: Marlin "
        + " ".join(marlin_us)
        + "; dense "
        + (" ".join(dense_us) or "n/a")
    )


def engine_report() -> List[str]:
    """Lines describing the expert engines chosen and measured at load time."""
    active = sum(layer._dense_extend_ok for layer in _enabled_layers)
    summary = (
        f"Dense NVFP4 MoE extend active on {active} of {len(_enabled_layers)} "
        f"layers, from {_min_routes or 0} routes per expert."
    )
    return [summary] + _report


def _compare(layer, num_tokens: int):
    """Both paths on random routes: (inputs, accurate, description), or None.

    None means the dense path does not fit the scratch buffers at num_tokens.
    Errors propagate so that enable_dense_extend disables the path.
    """
    hidden, topk_scores, topk_ids = _random_routes(layer, num_tokens)
    weights = topk_scores.contiguous()
    marlin, local_ids = layer._marlin_expert_outputs(hidden, topk_scores, topk_ids)
    dense = _dense_marlin_moe(layer, hidden, local_ids, weights)
    if dense is None:
        return None
    local = local_ids >= 0
    accurate, description = _accuracy(dense[local], marlin[local].float())
    del marlin, dense
    return (hidden, topk_scores, topk_ids, local_ids, weights), accurate, description


def _accuracy(dense: torch.Tensor, ref: torch.Tensor):
    """Whether local dense routes match Marlin's (in fp32), and a description."""
    diff = dense.float() - ref
    rel_diff = (diff.norm() / ref.norm().clamp_min(1e-30)).item()
    # Also bound every route, so that an error confined to a few routes, which
    # the aggregate barely registers, still disables the path.
    route_diff = (diff.norm(dim=1) / ref.norm(dim=1).clamp_min(1e-30)).max().item()
    accurate = rel_diff < 1e-2 and route_diff < 5e-2
    description = (
        f"relative difference {rel_diff:.1e} (largest per route {route_diff:.1e})"
    )
    return accurate, description


def _tile_name(tile: Optional[dict]) -> str:
    if tile is None:
        return "tuned"
    return "M{BLOCK_SIZE_M}/N{BLOCK_SIZE_N}/w{num_warps}/s{num_stages}".format(**tile)


def _choose_tile(layer) -> None:
    """Use the fastest accurate tile at a full prefill chunk on this device."""
    global _tile
    _tile = None
    try:
        hidden, topk_scores, topk_ids = _random_routes(layer, _TILE_TOKENS)
        weights = topk_scores.contiguous()
        marlin, local_ids = layer._marlin_expert_outputs(hidden, topk_scores, topk_ids)
        local = local_ids >= 0
        ref = marlin[local].float()
        del marlin
    except Exception as e:
        _note(f"Dense NVFP4 MoE extend keeps the tuned tile: {type(e).__name__}.")
        return
    timings = []
    for tile in (None,) + _CANDIDATE_TILES:
        _tile = tile
        try:
            dense = _dense_marlin_moe(layer, hidden, local_ids, weights)
            if dense is None:
                continue
            accurate, _ = _accuracy(dense[local], ref)
            del dense
            if accurate:
                ms = _time_ms(
                    lambda: _dense_marlin_moe(layer, hidden, local_ids, weights)
                )
                timings.append((ms, tile))
        except Exception:  # For example, a tile that exceeds shared memory.
            logger.info("Tile %s failed.", _tile_name(tile), exc_info=True)
        torch.cuda.empty_cache()
    _tile = min(timings, key=lambda t: t[0])[1] if timings else None
    _note(
        f"Dense NVFP4 MoE extend tiles at {_TILE_TOKENS} tokens, ms: "
        + " ".join(f"{_tile_name(tile)} {ms:.2f}" for ms, tile in timings)
        + f"; using {_tile_name(_tile)}."
    )


def _note(line: str) -> None:
    logger.info(line)
    _report.append(line)


def _faster_at(layer, min_routes: int) -> bool:
    """Compare both paths at the smallest extend with min_routes per expert."""
    num_tokens = triton.cdiv(min_routes * layer.global_num_experts, layer.top_k)
    compared = _compare(layer, num_tokens)
    if compared is None:
        return False
    (hidden, topk_scores, topk_ids, local_ids, weights), accurate, description = (
        compared
    )
    marlin_ms = _time_ms(
        lambda: layer._marlin_expert_outputs(hidden, topk_scores, topk_ids)
    )
    dense_ms = _time_ms(lambda: _dense_marlin_moe(layer, hidden, local_ids, weights))
    _note(
        f"Dense NVFP4 MoE extend at {num_tokens} tokens: Marlin {marlin_ms:.2f} ms, "
        f"dense {dense_ms:.2f} ms, {description}."
    )
    return accurate and dense_ms <= 0.95 * marlin_ms


def _accurate_from(layer, min_routes: int) -> bool:
    """Check the dense path at an odd and at a full-chunk extend above the threshold.

    This also compiles the kernels for odd token counts before serving starts.
    """
    num_tokens = triton.cdiv(min_routes * layer.global_num_experts, layer.top_k)
    for count in sorted({num_tokens + 1, max(num_tokens + 1, 16384)}):
        compared = _compare(layer, count)
        if compared is None:
            continue
        accurate, description = compared[1:]
        _note(f"Dense NVFP4 MoE extend check at {count} tokens: {description}.")
        if not accurate:
            return False
        del compared
        torch.cuda.empty_cache()
    return True


def _choose_min_routes(layer) -> int:
    """The configured threshold, or twice it, if the dense path wins there; else 0."""
    min_routes = envs.SGLANG_NVFP4_MARLIN_DENSE_MIN_ROUTES.get()
    for candidate in (min_routes, 2 * min_routes):
        if _faster_at(layer, candidate):
            torch.cuda.empty_cache()
            _choose_tile(layer)
            return candidate if _accurate_from(layer, candidate) else 0
        torch.cuda.empty_cache()
    return 0


def _disable(reason: str) -> None:
    """Disable the dense path on all layers, including those already enabled."""
    global _min_routes
    _min_routes = 0
    for layer in _enabled_layers:
        layer._dense_extend_ok = False
    message = f"Dense NVFP4 MoE extend disabled: {reason}"
    logger.warning(message)
    _report.append(message)


def enable_dense_extend(layer) -> None:
    """Enable the dense path for this layer if it matches Marlin and is faster."""
    global _min_routes
    layer._dense_extend_ok = False
    if _min_routes == 0:
        return
    first_layer = _min_routes is None
    try:
        if not _supported(layer):
            return
        with torch.no_grad():
            if not _matches_marlin(layer):
                _disable("weights differ from Marlin's.")
            elif first_layer:
                _min_routes = _choose_min_routes(layer)
                message = "Dense NVFP4 MoE extend: " + (
                    f"from {_min_routes} routes per expert."
                    if _min_routes
                    else "disabled, Marlin is faster."
                )
                _note(message)
            if _min_routes:
                layer._dense_min_routes = _min_routes
                layer._dense_extend_ok = True
                _enabled_layers.append(layer)
    except Exception as e:
        logger.warning("Dense NVFP4 MoE extend disabled.", exc_info=True)
        _disable(f"{type(e).__name__}: {str(e)[:200]}")
    if first_layer:
        try:
            with torch.no_grad():
                _profile_engines(layer)
        except Exception as e:
            _report.append(f"Expert engine profile failed: {type(e).__name__}: {str(e)[:200]}")
    torch.cuda.empty_cache()
