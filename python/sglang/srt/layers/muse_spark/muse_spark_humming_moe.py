"""Humming W4A16 GEMMs for Muse Spark's NVFP4 routed experts.

Humming consumes the serialized ModelOpt NVFP4 layout (e2m1 values, e4m3
group-16 scales, one FP32 tensor scale per expert) and runs BF16-activation
GEMMs with FP32 accumulation. The tensor scales are the ones the Marlin path
uses -- w13's gate column, each rounded to BF16 -- so the dequantized expert
weights equal Marlin's; only the GEMM accumulation order differs.

The routed-expert contract matches ``_marlin_expert_outputs``: un-combined
per-slot outputs ``[num_tokens, top_k, hidden]``, with slots routed to other
EP ranks left undefined for the post-expert finalize to skip. Large batches
return the rows in expert order plus each slot's row instead.
"""

from __future__ import annotations

import bisect
import functools
import json
import logging
import time

import torch
from torch import nn

logger = logging.getLogger(__name__)

# Humming pads N and K to these multiples; Muse's expert sizes are multiples
# already, so no padding is materialized.
_PAD_N = 256
_PAD_K = 128
# Stream-K semaphores; Humming's own MoE integration sizes them the same.
_NUM_LOCKS = 1024
_SUBLAYERS = ("w13", "w2")
# Local routed rows from which the grouped GEMM (TMA, warp-specialized on SM90)
# replaces the indexed one; decode stays indexed. Arbitrary, not swept.
_GROUPED_MIN_ROWS = 1024
# Indexed config ranges ending at or below this many rows get their launch timed
# at startup; larger ones keep Humming's default. Arbitrary.
_TUNE_MAX_ROWS = 512
# A range that straddles this row count is timed as two: below it there are fewer
# tiles than CTAs, above it several tiles per CTA. Arbitrary.
_TUNE_SPLIT_ROWS = 16
# A launch must beat the default by this much to replace it; less is timing noise.
_TUNE_MIN_GAIN = 0.03
# Wall-clock cap on the startup timing, once its kernels are built.
_TUNE_BUDGET_S = 120.0


def prepare_humming_nvfp4_experts(layer: nn.Module) -> None:
    """Replace the native NVFP4 expert tensors with Humming's layout in place."""
    from humming import dtypes
    from humming.config import GemmType
    from humming.config.enum import WeightScale2Type, WeightScaleType
    from humming.layer import HummingMethod
    from humming.schema import HummingWeightSchema
    from humming.transform import transform_humming_tensors

    schema = HummingWeightSchema(
        b_dtype=dtypes.float4e2m1,
        bs_dtype=dtypes.float8e4m3,
        weight_scale_group_size=16,
        weight_scale_type=WeightScaleType.GROUP,
        weight_scale_2_type=WeightScale2Type.TENSOR,
    )
    gate_up_scale_2 = layer.gate_up_proj_weight_scale_2
    if gate_up_scale_2.dim() == 2:
        # One tensor scale per expert, as on the Marlin path: the gate's.
        gate_up_scale_2 = gate_up_scale_2[:, 0]
    native = {
        "w13": ("gate_up_proj", gate_up_scale_2),
        "w2": ("down_proj", layer.down_proj_weight_scale_2),
    }
    for sublayer, (name, scale_2) in native.items():
        weight = getattr(layer, name)
        num_experts, shape_n, packed_k = weight.shape
        meta = HummingMethod.prepare_layer_meta(
            layer=layer,
            shape_n=shape_n,
            shape_k=packed_k * 2,
            weight_schema=schema,
            num_experts=num_experts,
            pad_n_to_multiple=_PAD_N,
            pad_k_to_multiple=_PAD_K,
            torch_dtype=layer.params_dtype,
            sublayer_name=sublayer,
        )
        tensors = transform_humming_tensors(
            meta,
            {
                "weight": weight.data.view(torch.int32),
                "weight_scale": getattr(layer, f"{name}_weight_scale").data,
                "weight_scale_2": scale_2.to(torch.bfloat16).float().contiguous(),
            },
        )
        for key in ("weight", "weight_scale", "weight_scale_2"):
            setattr(
                layer,
                f"{sublayer}_{key}",
                nn.Parameter(tensors[key], requires_grad=False),
            )
        del tensors
        # Free the native copies instead of keeping them alive at full size.
        for suffix in ("", "_weight_scale", "_weight_scale_2"):
            del layer._parameters[name + suffix]

    layer.register_buffer(
        "locks",
        torch.zeros(_NUM_LOCKS, dtype=torch.int32, device=layer.w13_weight.device),
        persistent=False,
    )
    layer.humming_compute_configs = {
        gemm: json.dumps({"use_f16_accum": False, "gemm_type": gemm.value})
        for gemm in (GemmType.INDEXED, GemmType.GROUPED_CONTIGUOUS)
    }
    # Stream-K sums the K-split partials of a tile across CTAs in BF16; without
    # it every tile reduces its full K in FP32, like Marlin's use_fp32_reduce.
    tuning = {
        (gemm, sublayer): [
            (low, high, {**config, "use_stream_k": False})
            for low, high, config in HummingMethod.get_default_tuning_configs(
                layer=layer, gemm_type=gemm, sublayer_name=sublayer
            )
        ]
        for gemm in (GemmType.INDEXED, GemmType.GROUPED_CONTIGUOUS)
        for sublayer in _SUBLAYERS
    }
    layer.humming_tuning_configs = {
        sublayer: tuning[GemmType.INDEXED, sublayer] for sublayer in _SUBLAYERS
    }
    layer.humming_tuning_config_strs = {
        key: json.dumps(configs) for key, configs in tuning.items()
    }
    # Both GEMMs read the sorted ids padded to w13's block size.
    bounds = {
        bound
        for configs in layer.humming_tuning_configs.values()
        for low, high, _ in configs
        for bound in (low + 1, high)
    }
    for rows in sorted(bounds):
        if _block_size_m(layer, "w13", rows) != _block_size_m(layer, "w2", rows):
            raise RuntimeError(
                "Humming picked different M block sizes for w13 and w2 at "
                f"{rows} rows; the shared token alignment needs them equal."
            )


def _block_size_m(layer: nn.Module, sublayer: str, valid_shape_m: int) -> int:
    configs = layer.humming_tuning_configs[sublayer]
    index = bisect.bisect_left([hi for _, hi, _ in configs], valid_shape_m)
    return configs[index][2]["block_shape"][0]


def humming_expert_outputs(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Expert outputs, the local expert ids and the slots' rows.

    Without rows the outputs are per slot, ``[num_tokens, top_k, hidden]``, and
    slots routed to other ranks (id -1) are left undefined. With rows they are
    ``[rows, hidden]`` and slot ``i`` owns row ``rows[i]`` (-1: another rank's).
    """
    local_topk_ids = _local_expert_ids(layer, topk_ids)
    hidden_states = hidden_states.contiguous()
    num_tokens, size_k = hidden_states.shape
    topk = local_topk_ids.shape[1]
    valid_shape_m = _expected_local_rows(layer, num_tokens, topk)
    if valid_shape_m >= _GROUPED_MIN_ROWS:
        outputs, slot_to_row = _grouped_expert_outputs(
            layer, hidden_states, local_topk_ids, valid_shape_m
        )
        return outputs, local_topk_ids, slot_to_row
    down = _indexed_expert_outputs(
        layer,
        hidden_states,
        local_topk_ids,
        valid_shape_m,
        layer.humming_tuning_config_strs,
    )
    return down.view(num_tokens, topk, size_k), local_topk_ids, None


def _local_expert_ids(layer: nn.Module, topk_ids: torch.Tensor) -> torch.Tensor:
    if layer._expert_map is None:
        local_topk_ids = topk_ids.to(torch.int32)
    else:
        # One gather: id -1 (dropped) reads the map's last entry, which is -1.
        local_topk_ids = layer._expert_map[topk_ids]
    return local_topk_ids.contiguous()


def _expected_local_rows(layer: nn.Module, num_tokens: int, topk: int) -> int:
    # Routes spread over all experts, so the local experts hold about
    # num_tokens * topk * local / global rows; this only selects the kernel.
    return max(
        1, num_tokens * topk * layer.num_local_experts // layer.global_num_experts
    )


def _indexed_expert_outputs(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    local_topk_ids: torch.Tensor,
    valid_shape_m: int,
    tuning_config_strs: dict,
) -> torch.Tensor:
    """Per-slot expert outputs ``[num_tokens * top_k, hidden]`` from the indexed
    GEMMs; slots routed to other ranks (id -1) are left undefined."""
    from humming.config import GemmType
    from humming.layer import HummingMethod

    from sglang.kernels.ops.activation.activation import silu_and_mul
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size

    num_tokens, size_k = hidden_states.shape
    topk = local_topk_ids.shape[1]
    size_n = layer.intermediate_size_per_partition
    sorted_ids, expert_ids, num_tokens_padded = moe_align_block_size(
        topk_ids=local_topk_ids,
        block_size=_block_size_m(layer, "w13", valid_shape_m),
        num_experts=layer.num_local_experts,
        ignore_invalid_expert=True,
    )
    # gate_up and down share one buffer, as on the Marlin path.
    num_slots = num_tokens * topk
    cache13 = hidden_states.new_empty((num_slots * max(2 * size_n, size_k),))
    gate_up = cache13[: num_slots * 2 * size_n].view(num_slots, 2 * size_n)
    down = cache13[: num_slots * size_k].view(num_slots, size_k)
    activation = hidden_states.new_empty((num_slots, size_n))
    common = dict(
        layer=layer,
        sorted_ids=sorted_ids,
        expert_ids=expert_ids,
        num_tokens_padded=num_tokens_padded,
        valid_shape_m=valid_shape_m,
        compute_config=layer.humming_compute_configs[GemmType.INDEXED],
    )
    HummingMethod.forward_layer(
        inputs=hidden_states,
        outputs=gate_up,
        top_k=topk,
        tuning_config=tuning_config_strs[GemmType.INDEXED, "w13"],
        sublayer_name="w13",
        **common,
    )
    silu_and_mul(
        gate_up, activation, expert_ids=local_topk_ids.view(-1), expert_step=1
    )
    HummingMethod.forward_layer(
        inputs=activation,
        outputs=down,
        top_k=1,
        tuning_config=tuning_config_strs[GemmType.INDEXED, "w2"],
        sublayer_name="w2",
        **common,
    )
    return down


def _grouped_expert_outputs(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    local_topk_ids: torch.Tensor,
    valid_shape_m: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Large batches: sort the routes by local expert and run the grouped GEMMs
    on the local rows. Returns the rows and each slot's row (-1: not local)."""
    from humming.config import GemmType
    from humming.layer import HummingMethod

    from sglang.kernels.ops.activation.activation import silu_and_mul
    from sglang.kernels.ops.moe.ep_moe_kernels import _moe_permute_rows

    num_tokens, size_k = hidden_states.shape
    topk = local_topk_ids.shape[1]
    size_n = layer.intermediate_size_per_partition
    num_experts = layer.num_local_experts
    num_slots = num_tokens * topk
    # Row r of the GEMM input is sorted route r. Other ranks' routes (id -1) sort
    # first and get no data; the local ones must end the rows because Humming
    # sizes the last expert as rows - expert_offsets[num_experts - 1].
    flat_ids = local_topk_ids.view(-1)
    row_expert_ids, row_to_slot = torch.sort(flat_ids)
    row_ids = torch.arange(num_slots, dtype=torch.int32, device=flat_ids.device)
    slot_to_row = torch.empty_like(row_ids).index_put_((row_to_slot,), row_ids)
    slot_to_row = torch.where(flat_ids >= 0, slot_to_row, -1)
    expert_offsets = torch.searchsorted(
        row_expert_ids,
        torch.arange(num_experts + 1, dtype=torch.int32, device=flat_ids.device),
        out_int32=True,
    )
    # Two buffers, as many bytes as the indexed path: rows -> activation in the
    # first, gate_up -> down in the second; each is dead before reuse.
    rows_buf = hidden_states.new_empty((num_slots * max(size_k, size_n),))
    cache13 = hidden_states.new_empty((num_slots * max(2 * size_n, size_k),))
    rows = _moe_permute_rows(
        hidden_states,
        local_topk_ids,
        slot_to_row,
        rows_buf[: num_slots * size_k].view(num_slots, size_k),
    )
    gate_up = cache13[: num_slots * 2 * size_n].view(num_slots, 2 * size_n)
    down = cache13[: num_slots * size_k].view(num_slots, size_k)
    activation = rows_buf[: num_slots * size_n].view(num_slots, size_n)
    common = dict(
        layer=layer,
        valid_shape_m=valid_shape_m,
        expert_layout=expert_offsets,
        compute_config=layer.humming_compute_configs[GemmType.GROUPED_CONTIGUOUS],
    )
    HummingMethod.forward_layer(
        inputs=rows,
        outputs=gate_up,
        tuning_config=layer.humming_tuning_config_strs[
            GemmType.GROUPED_CONTIGUOUS, "w13"
        ],
        sublayer_name="w13",
        **common,
    )
    silu_and_mul(gate_up, activation, expert_ids=row_expert_ids, expert_step=1)
    HummingMethod.forward_layer(
        inputs=activation,
        outputs=down,
        tuning_config=layer.humming_tuning_config_strs[
            GemmType.GROUPED_CONTIGUOUS, "w2"
        ],
        sublayer_name="w2",
        **common,
    )
    return down, slot_to_row


@torch.no_grad()
def tune_indexed_launch(*, layers: list[nn.Module]) -> None:
    """Time the decode-size (indexed) GEMM launches once and keep the fastest.

    With stream-K off a CTA walks whole (m, n) tiles over all of K, so at small
    row counts one CTA per SM leaves tiles queued behind each other. The variants
    change how many CTAs run at once and how the work is cut into tiles, not the
    precision (BF16 rows, FP32 accumulation), and one is used only if it
    reproduces the default's outputs. ``layers`` hold weights in Humming's layout.
    Must run before the decode CUDA graphs are captured: a graph keeps the launch
    it was captured with.
    """
    try:
        with torch.cuda.device(layers[0].w13_weight.device):
            _tune_indexed_launch(layers=layers)
    except Exception:
        # Startup must not depend on the timing run; the defaults stay in place.
        logger.warning("Humming indexed launch timing failed", exc_info=True)
    # The KV cache is sized from the free memory after this.
    torch.cuda.empty_cache()


def _tune_indexed_launch(*, layers: list[nn.Module]) -> None:
    from humming.config import GemmType

    layer = layers[0]
    configs = layer.humming_tuning_configs
    ranges = [(low, high) for low, high, _ in configs["w13"]]
    if ranges != [(low, high) for low, high, _ in configs["w2"]]:
        logger.info("Humming indexed launch not timed: w13 and w2 row ranges differ")
        return
    _build_trial_kernels(layer=layer)
    deadline = time.monotonic() + _TUNE_BUDGET_S
    tuned = {sublayer: [] for sublayer in _SUBLAYERS}
    # (sublayer, variant index) that could not be built or run; not tried again.
    failed = set()
    notes = []
    for index, (low, high) in enumerate(ranges):
        defaults = {sublayer: configs[sublayer][index][2] for sublayer in _SUBLAYERS}
        if low < _TUNE_SPLIT_ROWS < high:
            pieces = [(low, _TUNE_SPLIT_ROWS), (_TUNE_SPLIT_ROWS, high)]
        else:
            pieces = [(low, high)]
        for piece_low, piece_high in pieces:
            chosen = defaults
            if high > _TUNE_MAX_ROWS:
                pass
            elif time.monotonic() > deadline:
                notes.append(f"{piece_low + 1}-{piece_high} rows: not timed")
            else:
                chosen = _fastest_launch(
                    layer=layer,
                    low=piece_low,
                    high=piece_high,
                    defaults=defaults,
                    failed=failed,
                )
                notes.append(
                    f"{piece_low + 1}-{piece_high} rows: "
                    + ", ".join(
                        f"{sublayer} {_describe_launch(chosen[sublayer])}"
                        for sublayer in _SUBLAYERS
                    )
                )
            for sublayer in _SUBLAYERS:
                tuned[sublayer].append((piece_low, piece_high, chosen[sublayer]))

    default_strs = {
        sublayer: layer.humming_tuning_config_strs[GemmType.INDEXED, sublayer]
        for sublayer in _SUBLAYERS
    }
    for other in layers:
        for sublayer in _SUBLAYERS:
            key = (GemmType.INDEXED, sublayer)
            # Only layers with the timed layer's shapes and configs take its result.
            if (
                other.humming_metas[sublayer].to_str()
                != layer.humming_metas[sublayer].to_str()
                or other.humming_tuning_config_strs[key] != default_strs[sublayer]
            ):
                continue
            other.humming_tuning_configs = {
                **other.humming_tuning_configs,
                sublayer: tuned[sublayer],
            }
            other.humming_tuning_config_strs = {
                **other.humming_tuning_config_strs,
                key: json.dumps(tuned[sublayer]),
            }
    logger.info("Humming indexed launch: %s", "; ".join(notes))


def _launch_variants(config: dict) -> list[dict]:
    """Humming's default first, then launches with more CTAs per SM.

    ``num_ctas_per_sm`` is Humming's own setting: the kernel is compiled with that
    launch bound, so its registers leave room for the other CTAs, and the grid
    grows by it. A CTA of half the warps lets more of them share an SM: half the
    N tile where that still leaves WGMMA its four warps along N, else half the K
    step (which regroups the FP32 partial sums over K). Arbitrary set, not swept.
    """
    variants = [config, {**config, "num_ctas_per_sm": 2}]
    block_m, block_n, block_k = config["block_shape"]
    _, warp_n, warp_k = config["warp_shape"]
    if block_n // 2 >= 4 * warp_n:
        small = {**config, "block_shape": (block_m, block_n // 2, block_k)}
    elif block_k // 2 >= warp_k:
        small = {**config, "block_shape": (block_m, block_n, block_k // 2)}
    else:
        return variants
    return variants + [
        {**small, "num_ctas_per_sm": 3},
        {**small, "num_ctas_per_sm": 4},
    ]


def _probe_rows(low: int, high: int) -> int:
    # Row count a range (low, high] is timed at: a quarter into it, in steps of
    # Humming's smallest M block. Arbitrary.
    return min(high, low + max(8, -(-(high - low) // 32) * 8))


def _describe_launch(config: dict) -> str:
    if "num_ctas_per_sm" not in config:
        return "default"
    _, block_n, block_k = config["block_shape"]
    return f"block {block_n}x{block_k}, {config['num_ctas_per_sm']} CTAs per SM"


def _random_routes(
    *, layer: nn.Module, rows: int, generator: torch.Generator
) -> tuple[int, int, torch.Tensor]:
    # Uniform random routes giving about ``rows`` local rows: the token count, the
    # row count Humming is told and the local expert ids.
    topk = layer.top_k
    num_tokens = -(-rows * layer.global_num_experts // (topk * layer.num_local_experts))
    scores = torch.rand(
        (num_tokens, layer.global_num_experts),
        generator=generator,
        device=generator.device,
    )
    local_topk_ids = _local_expert_ids(layer, scores.topk(topk, dim=1).indices)
    return num_tokens, _expected_local_rows(layer, num_tokens, topk), local_topk_ids


def _random_rows(
    *, layer: nn.Module, num_tokens: int, generator: torch.Generator
) -> torch.Tensor:
    return torch.randn(
        (num_tokens, layer.hidden_size), generator=generator, device=generator.device
    ).to(layer.params_dtype)


def _build_trial_kernels(*, layer: nn.Module) -> None:
    # Humming compiles the entries of one list 16 at a time but separate lists one
    # after the other, so the kernels the trials use are built here from whole
    # lists: the default ones (needed for serving anyway), then all the variants.
    from humming.config import GemmType

    configs = layer.humming_tuning_configs
    low, high, _ = configs["w13"][0]
    generator = torch.Generator(device=layer.w13_weight.device).manual_seed(0)
    num_tokens, valid_shape_m, local_topk_ids = _random_routes(
        layer=layer, rows=_probe_rows(low, high), generator=generator
    )
    hidden_states = _random_rows(
        layer=layer, num_tokens=num_tokens, generator=generator
    )
    default_strs = layer.humming_tuning_config_strs
    _indexed_expert_outputs(
        layer, hidden_states, local_topk_ids, valid_shape_m, default_strs
    )
    for sublayer in _SUBLAYERS:
        # Overlapping ranges are fine here: Humming builds every entry of a list
        # and launches the first one that matches the row count.
        entries = [
            (low, high, variant)
            for low, high, config in configs[sublayer]
            if high <= _TUNE_MAX_ROWS
            for variant in _launch_variants(config)[1:]
        ]
        strs = {**default_strs, (GemmType.INDEXED, sublayer): json.dumps(entries)}
        try:
            _indexed_expert_outputs(
                layer, hidden_states, local_topk_ids, valid_shape_m, strs
            )
        except Exception:
            # The trials then find out one by one which of these kernels exist.
            logger.info(
                "Humming %s indexed launch variants not built as a list",
                sublayer,
                exc_info=True,
            )


def _fastest_launch(
    *, layer: nn.Module, low: int, high: int, defaults: dict, failed: set
) -> dict:
    """The fastest launch per sublayer for the row range (low, high], timed on
    random rows and uniform random routes. Variants that raise join ``failed``."""
    from humming.config import GemmType

    generator = torch.Generator(device=layer.w13_weight.device).manual_seed(0)
    num_tokens, valid_shape_m, local_topk_ids = _random_routes(
        layer=layer, rows=_probe_rows(low, high), generator=generator
    )
    if not low < valid_shape_m <= high:
        return defaults
    local_slots = local_topk_ids.view(-1) >= 0

    def chain(tuning_config_strs: dict, hidden_states: torch.Tensor) -> torch.Tensor:
        return _indexed_expert_outputs(
            layer, hidden_states, local_topk_ids, valid_shape_m, tuning_config_strs
        )

    def strs_of(trial: dict) -> dict:
        # One unbounded range: only this launch is looked up and timed.
        return {
            (GemmType.INDEXED, sublayer): json.dumps([[0, 0, trial[sublayer]]])
            for sublayer in _SUBLAYERS
        }

    default_strs = strs_of(defaults)
    chosen = dict(defaults)
    for sublayer in _SUBLAYERS:
        baseline = best = None
        for index, variant in enumerate(_launch_variants(defaults[sublayer])):
            if (sublayer, index) in failed:
                continue
            strs = strs_of({**chosen, sublayer: variant})
            # Fresh rows per variant, and the variant runs first: the output buffer
            # is uninitialized memory that may still hold an earlier run's result.
            hidden_states = _random_rows(
                layer=layer, num_tokens=num_tokens, generator=generator
            )
            try:
                outputs = chain(strs, hidden_states)[local_slots]
                if variant is not defaults[sublayer] and not _outputs_agree(
                    outputs, chain(default_strs, hidden_states)[local_slots]
                ):
                    continue
                seconds = _replay_seconds(functools.partial(chain, strs, hidden_states))
            except Exception:
                if baseline is None:
                    raise
                # A variant Humming rejects or cannot build is just not a candidate.
                failed.add((sublayer, index))
                continue
            if baseline is None:
                baseline = best = seconds
            elif seconds < best and seconds < baseline * (1 - _TUNE_MIN_GAIN):
                best = seconds
                chosen[sublayer] = variant
    return chosen


def _outputs_agree(outputs: torch.Tensor, reference: torch.Tensor) -> bool:
    # Whether a launch reproduces the default's outputs up to the BF16 rounding of
    # FP32 sums taken in another order: two ulp per value, plus a floor for values
    # that cancel to near zero. Arbitrary bounds, far below a wrong tile.
    outputs, reference = outputs.float(), reference.float()
    # Nothing to compare against: no local route, or a reference that overflowed.
    if reference.numel() == 0 or not torch.isfinite(reference).all():
        return False
    bound = reference.abs() / 64 + reference.abs().max() / 1024
    return bool(((outputs - reference).abs() <= bound).all())


def _replay_seconds(run, calls: int = 16, replays: int = 5) -> float:
    # GPU seconds per call of ``run``: the best replay of a CUDA graph of ``calls``
    # calls, so eager launch overhead is not what gets compared.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            run()
    # Untimed: the GPU may still be ramping up after an idle stretch.
    for _ in range(2):
        graph.replay()
    best = float("inf")
    for _ in range(replays):
        torch.cuda.synchronize()
        start = time.perf_counter()
        graph.replay()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - start)
    return best / calls
