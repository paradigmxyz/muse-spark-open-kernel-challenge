"""Humming W4A16 routed experts for Muse Spark's packed NVFP4 checkpoints on SM80-SM90.

Opt-in with ``--moe-runner-backend humming``. Stock serves these experts on
SM80-SM90 through Marlin W4A16 (``MuseSpark1xFp4Experts._marlin_expert_outputs``);
this is the same forward with Marlin's two GEMMs replaced by humming's indexed
MoE GEMM. Routing, ``silu_and_mul`` and the post-expert-norm finalize are
stock's, unchanged.

Muse can't use ``MoeRunner(HUMMING)``: that runner combines the top-k outputs,
and Muse normalizes each expert's output before the combine. So the experts are
converted after loading and called through ``HummingMethod.forward_layer``, as
SGLang's humming runner calls it.

Precision stays stock's (W4A16, as Marlin). That needs three settings humming
would not pick by itself for a ModelOpt NVFP4 checkpoint:

- BF16 activations, via ``HummingInputSchema()``. Humming's ModelOpt input
  schema would quantize activations to FP8 E4M3 on SM89+.
- One FP32 global scale per expert, kept as a TENSOR scale. ``w13``'s gate and
  up scales are collapsed to the gate column first, exactly as stock's Marlin
  branch does (the post-expert RMSNorm cancels the constant gain); otherwise
  humming folds the scale into BF16 group scales. Both global scales are first
  rounded to BF16, as Marlin rounds them.
- FP32 accumulation (``use_f16_accum=False``), whatever
  ``SGLANG_HUMMING_USE_F16_ACCUM`` says.

``check_lossless`` asserts all three on every converted layer. If humming is
missing, fails to convert, compile or run its self-test, or a check fails, the
layer is prepared for Marlin instead and one warning says why; every later layer
then goes straight to Marlin. ``log_moe_backend_summary`` logs one startup line
naming the backend that is actually active.
"""

from __future__ import annotations

import json
import logging
from typing import Callable, Dict, Optional, Sequence

import torch
from torch import nn

logger = logging.getLogger(__name__)

# SGLang's humming MoE weights pad to these (HummingMoEMethod.process_weights_after_loading).
HUMMING_PAD_N = 256
HUMMING_PAD_K = 128
# Stream-K workspace, sized as SGLang registers it (quantization/humming_utils.py).
HUMMING_LOCKS_SIZE = 1024
COMPUTE_CONFIG = {"use_f16_accum": False, "gemm_type": "indexed"}
SUBLAYERS = ("w13", "w2")
NATIVE_EXPERT_PARAMS = (
    "gate_up_proj",
    "down_proj",
    "gate_up_proj_weight_scale",
    "down_proj_weight_scale",
    "gate_up_proj_weight_scale_2",
    "down_proj_weight_scale_2",
)

# Process-wide: why humming was given up (None while it works), whether a layer
# has passed the self-test, and how many layers each backend serves.
_fallback_reason: Optional[str] = None
_self_tested = False
_layer_counts: Dict[str, int] = {"humming": 0, "marlin": 0}
_summary_logged = False
_scale_mismatch_warned = False


class HummingLosslessError(AssertionError):
    """A converted layer would run at lower precision than stock's Marlin path."""


# ---------------------------------------------------------------- pure helpers
def valid_shape_m(num_tokens: int, top_k: int) -> int:
    """Rows humming tunes for: every routed pair, as SGLang's humming runner
    estimates it. An upper bound on this rank's rows for any routing, and a host
    int, so a CUDA graph bakes it in."""
    return max(1, num_tokens * top_k)


def pick_block_size(tuning: Sequence, shape_m: int) -> int:
    """The M block of the tuning entry covering ``shape_m``, as SGLang's humming
    runner picks it (``HummingRunnerCore._prepare_indexed_gemm_kwargs``)."""
    for min_m, max_m, config in tuning:
        if min_m < shape_m <= max_m:
            return int(config["block_shape"][0])
    raise ValueError(f"no humming tuning entry covers shape_m={shape_m}")


def collapse_w13_global_scale(scale_2: torch.Tensor) -> torch.Tensor:
    """One w13 global scale per expert: the gate column, as stock's Marlin branch."""
    global _scale_mismatch_warned
    if scale_2.dim() == 1:
        return scale_2
    if (
        not _scale_mismatch_warned
        and scale_2.shape[1] >= 2
        and not torch.allclose(scale_2[:, 0], scale_2[:, 1])
    ):
        _scale_mismatch_warned = True
        logger.warning(
            "w1_weight_scale_2 differs from w3_weight_scale_2; using the gate scale, "
            "as the Marlin path does. The post-expert norm cancels the gain."
        )
    return scale_2[:, 0]


def marlin_rounded_global_scale(scale_2: torch.Tensor) -> torch.Tensor:
    """The global scale at Marlin's precision (BF16), held as FP32 for humming."""
    return scale_2.to(torch.bfloat16).to(torch.float32).contiguous()


def check_lossless(
    metas: Dict[str, object], compute_config: dict, dtypes, tensor_scale_type
) -> None:
    """Raise HummingLosslessError unless every sublayer keeps stock's precision."""
    if compute_config.get("use_f16_accum") is not False:
        raise HummingLosslessError("humming must accumulate in FP32 (use_f16_accum=False)")
    for name in SUBLAYERS:
        meta = metas.get(name)
        if meta is None:
            raise HummingLosslessError(f"{name}: not converted")
        if meta.a_dtype != dtypes.bfloat16 or meta.c_dtype != dtypes.bfloat16:
            raise HummingLosslessError(
                f"{name}: activations must stay BF16, got a={meta.a_dtype} c={meta.c_dtype}"
            )
        if meta.bs_dtype != dtypes.float8e4m3 or meta.weight_scale_group_size != 16:
            raise HummingLosslessError(
                f"{name}: group scales must stay E4M3 per 16, got {meta.bs_dtype} "
                f"per {meta.weight_scale_group_size}"
            )
        if meta.weight_scale_2_type != tensor_scale_type:
            raise HummingLosslessError(
                f"{name}: the global scale must stay a per-expert TENSOR scale, "
                f"got {meta.weight_scale_2_type}"
            )


def backend_summary_line() -> Optional[str]:
    """The startup line; None if no layer asked for humming."""
    if _layer_counts["humming"] + _layer_counts["marlin"] == 0:
        return None
    if _layer_counts["marlin"] == 0:
        active = "humming"
    elif _layer_counts["humming"] == 0:
        active = "marlin"
    else:
        active = "mixed"
    reason = "none" if _fallback_reason is None else json.dumps(_fallback_reason)
    return (
        f"MUSE_MOE_BACKEND v1 requested=humming active={active} "
        f"layers_humming={_layer_counts['humming']} "
        f"layers_marlin={_layer_counts['marlin']} fallback={reason}"
    )


def log_moe_backend_summary() -> None:
    """Log the backend line once per process if humming was requested. Never raises."""
    global _summary_logged
    try:
        line = backend_summary_line()
        if line is None or _summary_logged:
            return
        _summary_logged = True
        logger.info(line)
    except Exception:  # noqa: BLE001 - logging only
        pass


# ---------------------------------------------------------------- GPU path
def convert_experts(
    *,
    weights: Dict[str, Dict[str, torch.Tensor]],
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
) -> nn.Module:
    """A humming layer from Muse's native NVFP4 tensors, which are not modified.

    ``weights[name]`` holds ``weight``, ``weight_scale`` and ``weight_scale_2`` for
    ``w13`` ([E, 2I, H/2] uint8, rows ``[w1; w3]``) and ``w2`` ([E, H, I/2]). The
    module returned holds ``w13_*``/``w2_*``, ``humming_metas``, the stream-K
    ``locks`` buffer and the tuning tables.
    """
    from humming import dtypes
    from humming.config import GemmType, WeightScale2Type
    from humming.layer import HummingMethod
    from humming.schema import HummingInputSchema
    from humming.schema.modelopt import ModeloptNvfp4WeightSchema

    shapes = {
        # name: (shape_n, shape_k, shape_n_stacks)
        "w13": (2 * intermediate_size, hidden_size, [intermediate_size, intermediate_size]),
        "w2": (hidden_size, intermediate_size, [hidden_size]),
    }
    experts = nn.Module()
    for name, (shape_n, shape_k, n_stacks) in shapes.items():
        schema, converted = ModeloptNvfp4WeightSchema().convert_humming(
            tensors=weights[name],
            shape_n_stacks=n_stacks,
            shape_k_stacks=[shape_k],
            param_dtype=torch.bfloat16,
            num_experts=num_experts,
        )
        for key, tensor in converted.items():
            setattr(experts, f"{name}_{key}", nn.Parameter(tensor, requires_grad=False))
        HummingMethod.prepare_layer_meta(
            layer=experts,
            shape_n=shape_n,
            shape_k=shape_k,
            pad_n_to_multiple=HUMMING_PAD_N,
            pad_k_to_multiple=HUMMING_PAD_K,
            input_schema=HummingInputSchema(),
            weight_schema=schema,
            has_bias=False,
            num_experts=num_experts,
            torch_dtype=torch.bfloat16,
            sublayer_name=name,
        )
        HummingMethod.transform_humming_layer(experts, sublayer_name=name)
    check_lossless(
        metas=experts.humming_metas,
        compute_config=COMPUTE_CONFIG,
        dtypes=dtypes,
        tensor_scale_type=WeightScale2Type.TENSOR,
    )
    # forward_layer reads getattr(layer, "locks", None), and the launcher
    # refuses None whenever a tuning entry uses stream-K.
    device = weights["w13"]["weight"].device
    experts.register_buffer(
        "locks", torch.zeros(HUMMING_LOCKS_SIZE, dtype=torch.int32, device=device)
    )
    gemm_type = GemmType(COMPUTE_CONFIG["gemm_type"])
    experts.tuning = {
        name: HummingMethod.get_default_tuning_configs(
            layer=experts, use_f16_accum=False, gemm_type=gemm_type, sublayer_name=name
        )
        for name in SUBLAYERS
    }
    experts.tuning_json = {name: json.dumps(t) for name, t in experts.tuning.items()}
    experts.compute_json = json.dumps(COMPUTE_CONFIG)
    return experts


def expert_outputs(
    *,
    experts: nn.Module,
    hidden_states: torch.Tensor,
    local_topk_ids: torch.Tensor,
    num_local_experts: int,
    intermediate_size: int,
) -> torch.Tensor:
    """Un-combined expert outputs [tokens, top_k, H]; slots with local id -1 are
    left undefined, as on the Marlin path, and the finalize skips them."""
    from humming.layer import HummingMethod

    from sglang.kernels.ops.activation.activation import silu_and_mul
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size

    num_tokens, size_k = hidden_states.shape
    top_k = local_topk_ids.shape[1]
    rows = num_tokens * top_k
    shape_m = valid_shape_m(num_tokens=num_tokens, top_k=top_k)
    sorted_ids, expert_ids, num_tokens_padded = moe_align_block_size(
        topk_ids=local_topk_ids,
        block_size=pick_block_size(experts.tuning["w13"], shape_m),
        num_experts=num_local_experts,
        ignore_invalid_expert=True,
    )
    # Marlin's scratch: gate_up and down share one buffer.
    cache13 = torch.empty(
        (rows * max(2 * intermediate_size, size_k),),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    gate_up = cache13[: rows * 2 * intermediate_size].view(rows, 2 * intermediate_size)
    down = cache13[: rows * size_k].view(rows, size_k)
    act = torch.empty(
        (rows, intermediate_size), device=hidden_states.device, dtype=hidden_states.dtype
    )
    common = dict(
        sorted_ids=sorted_ids,
        expert_ids=expert_ids,
        num_tokens_padded=num_tokens_padded,
        valid_shape_m=shape_m,
        compute_config=experts.compute_json,
    )
    HummingMethod.forward_layer(
        layer=experts,
        inputs=hidden_states,
        outputs=gate_up,
        top_k=top_k,
        tuning_config=experts.tuning_json["w13"],
        sublayer_name="w13",
        **common,
    )
    silu_and_mul(gate_up, act, expert_ids=local_topk_ids.view(-1), expert_step=1)
    HummingMethod.forward_layer(
        layer=experts,
        inputs=act,
        outputs=down,
        top_k=1,
        tuning_config=experts.tuning_json["w2"],
        sublayer_name="w2",
        **common,
    )
    return down.view(num_tokens, top_k, size_k)


def _self_test(
    *, experts: nn.Module, hidden_size: int, top_k: int, num_local_experts: int, intermediate_size: int
) -> None:
    """One decode-sized forward, so humming's JIT compile and launcher run while
    falling back to Marlin is still possible. Raises on any failure."""
    used = min(top_k, num_local_experts)
    device = experts.locks.device
    ids = torch.full((1, top_k), -1, dtype=torch.int32, device=device)
    ids[0, :used] = torch.arange(used, dtype=torch.int32, device=device)
    x = torch.ones((1, hidden_size), dtype=torch.bfloat16, device=device)
    out = expert_outputs(
        experts=experts,
        hidden_states=x,
        local_topk_ids=ids,
        num_local_experts=num_local_experts,
        intermediate_size=intermediate_size,
    )
    torch.cuda.synchronize()
    if not bool(torch.isfinite(out[0, :used]).all()):
        raise RuntimeError("humming self-test produced non-finite expert outputs")


def _native_weights(layer: nn.Module) -> Dict[str, Dict[str, torch.Tensor]]:
    return {
        "w13": {
            "weight": layer.gate_up_proj.data,
            "weight_scale": layer.gate_up_proj_weight_scale.data,
            "weight_scale_2": marlin_rounded_global_scale(
                collapse_w13_global_scale(layer.gate_up_proj_weight_scale_2.data)
            ),
        },
        "w2": {
            "weight": layer.down_proj.data,
            "weight_scale": layer.down_proj_weight_scale.data,
            "weight_scale_2": marlin_rounded_global_scale(layer.down_proj_weight_scale_2.data),
        },
    }


def _try_convert(layer: nn.Module) -> Optional[nn.Module]:
    """The converted experts, or None after recording why humming can't be used."""
    global _fallback_reason, _self_tested
    try:
        experts = convert_experts(
            weights=_native_weights(layer),
            num_experts=layer.num_local_experts,
            hidden_size=layer.hidden_size,
            intermediate_size=layer.intermediate_size_per_partition,
        )
        if not _self_tested:
            _self_test(
                experts=experts,
                hidden_size=layer.hidden_size,
                top_k=layer.top_k,
                num_local_experts=layer.num_local_experts,
                intermediate_size=layer.intermediate_size_per_partition,
            )
            _self_tested = True
        return experts
    except Exception as e:  # noqa: BLE001 - any failure means "use Marlin"
        _fallback_reason = f"{type(e).__name__}: {e}"[:300]
        logger.warning(
            "Muse NVFP4 experts: humming is unavailable (%s); falling back to "
            "Marlin W4A16 for this and every later layer.",
            _fallback_reason,
        )
        return None


def process_weights_for_humming(
    layer: nn.Module, prepare_marlin: Callable[[nn.Module], None]
) -> bool:
    """Convert ``layer``'s experts for humming, or prepare them for Marlin when
    humming is unavailable. Returns True when the layer runs on humming."""
    experts = _try_convert(layer) if _fallback_reason is None else None
    if experts is None:
        layer.use_humming = False
        prepare_marlin(layer)
        _layer_counts["marlin"] += 1
        return False
    layer.humming_experts = experts
    for name in NATIVE_EXPERT_PARAMS:
        delattr(layer, name)
    layer.use_humming = True
    _layer_counts["humming"] += 1
    return True


def _reset_for_tests() -> None:
    global _fallback_reason, _self_tested, _summary_logged, _scale_mismatch_warned
    _fallback_reason = None
    _self_tested = False
    _summary_logged = False
    _scale_mismatch_warned = False
    _layer_counts.update(humming=0, marlin=0)


__all__ = [
    "HummingLosslessError",
    "backend_summary_line",
    "check_lossless",
    "expert_outputs",
    "log_moe_backend_summary",
    "process_weights_for_humming",
]
