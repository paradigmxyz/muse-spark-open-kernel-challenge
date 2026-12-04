# The kernel and weight layout are adapted from AshishKumar4/open-kernel-challenge (commit
# 103ca7b9a016e2e518b69213a1eee51aa74c9a5a), Apache License 2.0; see moe_wgs.cuh and layout.py.
"""Muse Spark NVFP4 routed experts on the fused Hopper expert kernel.

With ``SGLANG_ENABLE_MUSE_SPARK_WGS_MOE`` on the Marlin path, each eligible layer's
checkpoint experts are repacked at load into the kernel layout (``layout.py``) and the
checkpoint tensors are freed; no Marlin copy is kept. The first two layers of each
block-scale format are also prepared for Marlin and checked against it (outputs,
batches without a local route, CUDA graph replay, the Marlin rebuild below); a
failure keeps Marlin for those layers and for every later one. Batches above
``SGLANG_MUSE_SPARK_WGS_MOE_MAX_TOKENS`` tokens run the prefill expert kernel on the
same weights, also checked against Marlin on the self-test layers; if that check
fails on this rank, they run the decode kernel in 384-token launches instead. Inputs
neither kernel takes (not bf16, or no weight-first post-expert norm; neither occurs
for Muse Spark) rebuild the layer's Marlin weights into buffers shared by all layers,
allocated on first use, and run Marlin. Layers run one at a time on one stream, which
the shared kernel workspace and rebuild buffers rely on.

Both kernels bound their waits: a launch that stalls gives up with garbage output and
sets an abort word, which the self-tests read (synchronizing) and count as a failure.
The forward path never reads it; ``report_aborted_launches`` reads it once after CUDA
graph capture.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

import msgspec
import torch
from torch import nn

from sglang.kernels.ops.moe.muse_spark_wgs import (
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    MAX_LOCAL_EXPERTS,
    TOP_K,
    muse_spark_wgs_devices,
    muse_spark_wgs_experts,
    muse_spark_wgs_experts_aborted,
    muse_spark_wgs_prefill_experts,
    muse_spark_wgs_prefill_experts_aborted,
    muse_spark_wgs_unpack,
)
from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
    fused_post_expert_norm_weighted_sum,
)
from sglang.kernels.ops.quantization.gptq_marlin_repack import gptq_marlin_repack
from sglang.srt.distributed import get_tp_group
from sglang.srt.environ import envs
from sglang.srt.layers.moe.muse_spark_wgs import layout
from sglang.srt.layers.muse_spark import muse_spark_startup_report as startup_report
from sglang.srt.layers.quantization.marlin_utils import get_scale_perms
from sglang.srt.layers.quantization.marlin_utils_fp4 import (
    nvfp4_marlin_process_global_scale,
)

logger = logging.getLogger(__name__)

_NATIVE_PARAMS = (
    "gate_up_proj",
    "gate_up_proj_weight_scale",
    "gate_up_proj_weight_scale_2",
    "down_proj",
    "down_proj_weight_scale",
    "down_proj_weight_scale_2",
)
_MARLIN_PARAMS = (
    "w13_weight",
    "w13_weight_scale",
    "w13_weight_scale_2",
    "w2_weight",
    "w2_weight_scale",
    "w2_weight_scale_2",
)
_SELF_TEST_LAYERS = 2
# 128 and 256 are the verify widths at 16 and 32 requests (8 draft tokens each).
_SELF_TEST_TOKENS = (1, 8, 64, 128, 256, 384, 512)
# One launch and two launches, as replayed in decode and breakable prefill graphs.
_SELF_TEST_GRAPH_TOKENS = (64, 512)
# Decode and verify batch sizes at concurrency 1; every route goes to other ranks.
_ALL_REMOTE_TOKENS = (1, 8)
# 512 also times the decode kernel's largest batch against the prefill kernel; 16384 is
# the judge's --chunked-prefill-size.
_PREFILL_SELF_TEST_TOKENS = (512, 1024, 2500, 16384)
# Breakable prefill CUDA graphs capture forwards of up to --chunked-prefill-size tokens.
_PREFILL_GRAPH_TOKENS = (600, 2048, 16384)
_PREFILL_ALL_REMOTE_TOKENS = 600
# Two breakable prefill graph buckets each with one launch of the same kernels: deduplicated
# CUDA graphs share one executable and re-point it between them.
_DEDUP_GRAPH_TOKENS = (64, 256)
_PREFILL_DEDUP_GRAPH_TOKENS = (600, 2048)
_PREFILL_TIMING_ITERS = 5
# Arbitrary first values: both paths round expert outputs and SwiGLU activations to
# bf16, so they differ by a few bf16 units; layout or scale bugs give O(1) errors.
_SELF_TEST_MAX_REL_ERROR = 0.02
_SELF_TEST_MAX_TOKEN_REL_ERROR = 0.05


class MarlinExpertWeights(msgspec.Struct, frozen=True):
    """One layer's experts as prepare_moe_nvfp4_layer_for_marlin leaves them."""

    w13: torch.Tensor
    w13_scale: torch.Tensor
    w13_global_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor
    w2_global_scale: torch.Tensor

    @classmethod
    def from_layer(cls, layer: nn.Module) -> MarlinExpertWeights:
        return cls(
            w13=layer.w13_weight,
            w13_scale=layer.w13_weight_scale,
            w13_global_scale=layer.w13_weight_scale_2,
            w2=layer.w2_weight,
            w2_scale=layer.w2_weight_scale,
            w2_global_scale=layer.w2_weight_scale_2,
        )


class WgsExpertWeights(msgspec.Struct, frozen=True):
    """One layer's experts in the kernel layout; see layout.py."""

    gate_up_codes: torch.Tensor  # uint8 [E, 2 * I * H / 2], rows in gate_up_row_order
    gate_up_scales: torch.Tensor  # uint8 [E, packed_scale_bytes(2 * I, H)]
    down_codes: torch.Tensor  # uint8 [E, H * I / 2]
    down_scales: torch.Tensor  # uint8 [E, packed_scale_bytes(H, I)]
    # fp32 [E], rounded to bf16 as Marlin applies them; the gate column also scales up,
    # as on Marlin, and the post-expert RMSNorm cancels the resulting gain on up.
    gate_up_global_scale: torch.Tensor
    down_global_scale: torch.Tensor
    # bf16 [E], Marlin's encoding of the same scales, for the Marlin rebuild.
    marlin_gate_up_global_scale: torch.Tensor
    marlin_down_global_scale: torch.Tensor
    scale_format: str


class _MarlinRebuildBuffers(msgspec.Struct, frozen=True):
    w13: torch.Tensor  # int32 [E, H / 16, 2 * I * 2], Marlin layout
    w13_scale: torch.Tensor  # fp8 [E, H / 16, 2 * I]
    w2: torch.Tensor  # int32 [E, I / 16, H * 2]
    w2_scale: torch.Tensor  # fp8 [E, I / 16, H]
    codes: torch.Tensor  # uint8 [2 * I * H / 2]: one expert's checkpoint-layout codes
    scales: torch.Tensor  # uint8 [E * 2 * I * H / 16]: all experts' checkpoint-layout scales
    gate_up_rows: torch.Tensor  # int32 [2 * I]
    down_rows: torch.Tensor  # int32 [H]
    code_decode_masks: torch.Tensor  # int32 [32]


class _LoadState:
    """Self-test bookkeeping over the layers this process loads, in load order."""

    def __init__(self) -> None:
        self.disabled = False
        self.max_tokens = envs.SGLANG_MUSE_SPARK_WGS_MOE_MAX_TOKENS.get()
        self.passed: dict[str, int] = {}
        # Converted self-test layers that still hold their Marlin weights, so a later
        # failure can return them to Marlin.
        self.pending: list[nn.Module] = []
        # Allocated on first use; the forward path never needs them for Muse Spark.
        self.rebuild: Optional[_MarlinRebuildBuffers] = None
        # Prefill self-tests passed per scale format; one failure disables the prefill
        # kernel for every layer.
        self.prefill_passed: dict[str, int] = {}
        self.prefill_disabled = False
        self.ineligible_layers = 0
        self.ineligible_reason: Optional[str] = None


_STATE = _LoadState()


def prepare_experts(
    layer: nn.Module, *, prepare_marlin: Callable[[nn.Module], None]
) -> None:
    """Prepare ``layer`` (MuseSpark1xFp4Experts) for the fused kernel, else for Marlin.

    ``prepare_marlin`` is the stock Marlin preparation; it frees the checkpoint tensors.
    Sets ``layer.wgs_weights`` to the kernel-layout weights, or None on the Marlin path.
    """
    layer.wgs_weights = None
    if _STATE.disabled:
        prepare_marlin(layer)
        return
    scale_format, reason = _eligible_scale_format(layer)
    if scale_format is None:
        _STATE.ineligible_layers += 1
        if _STATE.ineligible_reason is None:
            _STATE.ineligible_reason = reason
            startup_report.log(
                logger, logging.WARNING, "[muse-wgs] layer stays on Marlin: %s", reason
            )
        prepare_marlin(layer)
        return
    try:
        weights = _pack_layer(layer, scale_format)
    except Exception as e:
        _disable(f"preparing the kernel layout failed: {e!r}")
        prepare_marlin(layer)
        return
    if _STATE.passed.get(scale_format, 0) >= _SELF_TEST_LAYERS:
        _free_params(layer, _NATIVE_PARAMS)
        layer.wgs_weights = weights
        return
    prepare_marlin(layer)
    if _self_test_passes(layer, weights):
        layer.wgs_weights = weights
        _STATE.pending.append(layer)
        _STATE.passed[scale_format] = _STATE.passed.get(scale_format, 0) + 1
        if _STATE.passed[scale_format] == _SELF_TEST_LAYERS:
            for tested in _STATE.pending:
                _free_params(tested, _MARLIN_PARAMS)
            _STATE.pending.clear()


def forward_supported(
    hidden_states: torch.Tensor,
    *,
    norm_weight: Optional[torch.Tensor],
    weight_first: bool,
) -> bool:
    return (
        hidden_states.dtype == torch.bfloat16
        and norm_weight is not None
        and weight_first
    )


def forward(
    weights: WgsExpertWeights,
    hidden_states: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    norm_weight: torch.Tensor,
    norm_eps: float,
    expert_offset: int,
) -> torch.Tensor:
    """Experts, weight-first post-expert RMSNorm and top-k sum, as the Marlin path computes.

    Batches above ``SGLANG_MUSE_SPARK_WGS_MOE_MAX_TOKENS`` tokens run the prefill kernel
    if it passed its self-test on this rank, else the decode kernel in 384-token launches.
    """
    kernel, path = muse_spark_wgs_experts, "fused kernel"
    if hidden_states.shape[0] > _STATE.max_tokens and _prefill_kernel_passed(
        weights.scale_format
    ):
        kernel, path = muse_spark_wgs_prefill_experts, "prefill kernel"
    startup_report.note_expert_path(path, hidden_states.shape[0])
    return _run_kernel(
        kernel,
        weights,
        hidden_states,
        topk_scores,
        topk_ids,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        expert_offset=expert_offset,
    )


def report_aborted_launches() -> None:
    """Log this rank's kernel choices and every launch that gave up a stalled wait since the
    self-tests (warmup and CUDA graph capture run real launches), then clear the abort words.

    Call once after the last CUDA graph capture; synchronizes the devices.
    """
    rank = get_tp_group().rank_in_group
    gave_up = []
    for device in muse_spark_wgs_devices():
        torch.cuda.synchronize(device)
        # Clearing re-zeroes the decode kernel's workspace, which a give-up leaves inconsistent.
        if muse_spark_wgs_experts_aborted(device):
            gave_up.append(f"fused expert kernel on {device}")
        if muse_spark_wgs_prefill_experts_aborted(device):
            gave_up.append(f"prefill expert kernel on {device}")
    for kernel in gave_up:
        logger.error(
            "[muse-wgs] rank %d: a %s launch gave up a stalled wait (hang protection) "
            "after the self-test, during warmup or CUDA graph capture; its output was "
            "garbage. Abort word cleared, the kernel stays in use.",
            rank,
            kernel,
        )
    logger.info(
        "[muse-wgs] rank %d: fused kernel %s, self-tests passed %s; prefill kernel %s, "
        "self-tests passed %s; %d layers ineligible (%s); %d launches gave up",
        rank,
        "disabled" if _STATE.disabled else "enabled",
        _STATE.passed,
        "disabled" if _STATE.prefill_disabled else "enabled",
        _STATE.prefill_passed,
        _STATE.ineligible_layers,
        _STATE.ineligible_reason,
        len(gave_up),
    )


def _prefill_kernel_passed(scale_format: str) -> bool:
    return (
        not _STATE.prefill_disabled and _STATE.prefill_passed.get(scale_format, 0) > 0
    )


def _forward_decode(
    weights: WgsExpertWeights,
    hidden_states: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    norm_weight: torch.Tensor,
    norm_eps: float,
    expert_offset: int,
) -> torch.Tensor:
    """``forward`` on the fused decode kernel, uncounted, for the self-test."""
    return _run_kernel(
        muse_spark_wgs_experts,
        weights,
        hidden_states,
        topk_scores,
        topk_ids,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        expert_offset=expert_offset,
    )


def _forward_prefill(
    weights: WgsExpertWeights,
    hidden_states: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    norm_weight: torch.Tensor,
    norm_eps: float,
    expert_offset: int,
) -> torch.Tensor:
    """``forward`` on the prefill expert kernel at any token count, for the self-test."""
    return _run_kernel(
        muse_spark_wgs_prefill_experts,
        weights,
        hidden_states,
        topk_scores,
        topk_ids,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        expert_offset=expert_offset,
    )


def _run_kernel(
    kernel: Callable[..., torch.Tensor],
    weights: WgsExpertWeights,
    hidden_states: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    norm_weight: torch.Tensor,
    norm_eps: float,
    expert_offset: int,
) -> torch.Tensor:
    return kernel(
        hidden_states.contiguous(),
        topk_ids.to(torch.int32).contiguous(),
        topk_scores.to(torch.float32).contiguous(),
        gate_up_codes=weights.gate_up_codes,
        gate_up_scales=weights.gate_up_scales,
        down_codes=weights.down_codes,
        down_scales=weights.down_scales,
        gate_up_global_scale=weights.gate_up_global_scale,
        down_global_scale=weights.down_global_scale,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        expert_offset=expert_offset,
        scale_format=weights.scale_format,
    )


def rebuild_marlin(weights: WgsExpertWeights) -> MarlinExpertWeights:
    """This layer's Marlin weights, rebuilt into buffers that every layer shares.

    Valid until the next rebuild; costs a few passes over the layer's weights. The
    buffers (about 0.95 GB on Muse Spark) are allocated on the first call.
    """
    if _STATE.rebuild is None:
        _STATE.rebuild = _alloc_rebuild_buffers(weights)
    buffers = _STATE.rebuild
    _rebuild_matrix(
        weights.gate_up_codes,
        weights.gate_up_scales,
        rows=buffers.gate_up_rows,
        k=HIDDEN_SIZE,
        scale_format=weights.scale_format,
        buffers=buffers,
        out_codes=buffers.w13,
        out_scales=buffers.w13_scale,
    )
    _rebuild_matrix(
        weights.down_codes,
        weights.down_scales,
        rows=buffers.down_rows,
        k=INTERMEDIATE_SIZE,
        scale_format=weights.scale_format,
        buffers=buffers,
        out_codes=buffers.w2,
        out_scales=buffers.w2_scale,
    )
    return MarlinExpertWeights(
        w13=buffers.w13,
        w13_scale=buffers.w13_scale,
        w13_global_scale=weights.marlin_gate_up_global_scale,
        w2=buffers.w2,
        w2_scale=buffers.w2_scale,
        w2_global_scale=weights.marlin_down_global_scale,
    )


# ===== Load-time preparation =====


def _eligible_scale_format(layer: nn.Module) -> tuple[Optional[str], str]:
    """The kernel's scale format for this layer, or None and why it must stay on Marlin."""
    device = layer.gate_up_proj.device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (9, 0):
        return None, f"needs compute capability 9.0, not {device}"
    shape = (layer.hidden_size, layer.intermediate_size_per_partition, layer.top_k)
    if shape != (HIDDEN_SIZE, INTERMEDIATE_SIZE, TOP_K):
        return None, f"hidden, intermediate, top-k {shape} unsupported"
    if layer.num_local_experts > MAX_LOCAL_EXPERTS:
        return None, f"{layer.num_local_experts} local experts > {MAX_LOCAL_EXPERTS}"
    if layer.params_dtype != torch.bfloat16 or layer.quant_config.group_size != 16:
        return None, "needs bf16 params and group size 16"
    scale_format = layout.scale_format(
        layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale
    )
    return scale_format, "block scales hold NaN or negative bytes"


@torch.no_grad()
def _pack_layer(layer: nn.Module, scale_format: str) -> WgsExpertWeights:
    """Kernel-layout copies of the checkpoint experts; the checkpoint tensors stay intact."""
    device = layer.gate_up_proj.device
    gate_up_rows = layout.gate_up_row_order(INTERMEDIATE_SIZE, device)
    down_rows = layout.identity_row_order(HIDDEN_SIZE, device)
    gate_scale = layer.gate_up_proj_weight_scale_2.data[:, 0].to(torch.bfloat16)
    down_scale = layer.down_proj_weight_scale_2.data.to(torch.bfloat16)
    return WgsExpertWeights(
        gate_up_codes=layout.pack_expert_codes(layer.gate_up_proj.data, gate_up_rows),
        gate_up_scales=layout.pack_expert_scales(
            layer.gate_up_proj_weight_scale.data, gate_up_rows, scale_format
        ),
        down_codes=layout.pack_expert_codes(layer.down_proj.data, down_rows),
        down_scales=layout.pack_expert_scales(
            layer.down_proj_weight_scale.data, down_rows, scale_format
        ),
        gate_up_global_scale=gate_scale.float(),
        down_global_scale=down_scale.float(),
        marlin_gate_up_global_scale=nvfp4_marlin_process_global_scale(gate_scale),
        marlin_down_global_scale=nvfp4_marlin_process_global_scale(down_scale),
        scale_format=scale_format,
    )


def _alloc_rebuild_buffers(weights: WgsExpertWeights) -> _MarlinRebuildBuffers:
    device = weights.gate_up_codes.device
    num_experts = weights.gate_up_codes.shape[0]
    hidden, inter = HIDDEN_SIZE, INTERMEDIATE_SIZE
    return _MarlinRebuildBuffers(
        w13=torch.empty(
            (num_experts, hidden // 16, 4 * inter), dtype=torch.int32, device=device
        ),
        w13_scale=torch.empty(
            (num_experts, hidden // 16, 2 * inter),
            dtype=torch.float8_e4m3fn,
            device=device,
        ),
        w2=torch.empty(
            (num_experts, inter // 16, 2 * hidden), dtype=torch.int32, device=device
        ),
        w2_scale=torch.empty(
            (num_experts, inter // 16, hidden),
            dtype=torch.float8_e4m3fn,
            device=device,
        ),
        codes=torch.empty(inter * hidden, dtype=torch.uint8, device=device),
        scales=torch.empty(
            num_experts * 2 * inter * hidden // 16, dtype=torch.uint8, device=device
        ),
        gate_up_rows=layout.gate_up_row_order(inter, device).to(torch.int32),
        down_rows=layout.identity_row_order(hidden, device).to(torch.int32),
        code_decode_masks=layout.code_decode_masks(device),
    )


def _free_params(layer: nn.Module, names: tuple[str, ...]) -> None:
    for name in names:
        delattr(layer, name)


def _disable(reason: str) -> None:
    """Keep Marlin for every later layer and return the pending self-test layers to it."""
    startup_report.log(
        logger,
        logging.WARNING,
        "[muse-wgs] fused expert kernel disabled, keeping Marlin: %s",
        reason,
    )
    _STATE.disabled = True
    for layer in _STATE.pending:
        layer.wgs_weights = None
    _STATE.pending.clear()


# ===== Marlin rebuild for large batches =====


def _rebuild_matrix(
    packed_codes: torch.Tensor,
    packed_scales: torch.Tensor,
    *,
    rows: torch.Tensor,
    k: int,
    scale_format: str,
    buffers: _MarlinRebuildBuffers,
    out_codes: torch.Tensor,
    out_scales: torch.Tensor,
) -> None:
    """Same result as prepare_moe_nvfp4_layer_for_marlin on the checkpoint tensors."""
    num_experts, n = packed_codes.shape[0], rows.numel()
    codes = buffers.codes[: n * k // 2].view(1, n, k // 2)
    scales = buffers.scales[: num_experts * n * k // 16].view(num_experts, n, k // 16)
    perm = torch.empty(0, dtype=torch.int32, device=packed_codes.device)
    for e in range(num_experts):
        muse_spark_wgs_unpack(
            packed_codes[e : e + 1],
            packed_scales[e : e + 1],
            rows=rows,
            code_decode_masks=buffers.code_decode_masks,
            scale_format=scale_format,
            codes=codes,
            scales=scales[e : e + 1],
        )
        gptq_marlin_repack(
            b_q_weight=codes[0].view(torch.int32).T.contiguous(),
            perm=perm,
            size_k=k,
            size_n=n,
            num_bits=4,
            out=out_codes[e],
        )
    out_scales.copy_(_marlin_scales(scales, n=n, k=k))


def _marlin_scales(scales: torch.Tensor, *, n: int, k: int) -> torch.Tensor:
    """uint8 E4M3 [E, N, K / 16] -> Marlin's fp8 [E, K / 16, N], all experts at once.

    marlin_permute_scales and nvfp4_marlin_process_scales act on rows and 64-element
    groups, so stacking experts does not change their result. The sign check of
    nvfp4_marlin_process_scales is left out: scale_format excludes negative scales,
    and the check would stall the host on every rebuild.
    """
    num_experts = scales.shape[0]
    s = scales.view(torch.float8_e4m3fn).to(torch.bfloat16).transpose(1, 2)
    scale_perm, _ = get_scale_perms()
    s = s.reshape(-1, len(scale_perm))[:, scale_perm]
    s = s.to(torch.half).view(-1, 4)[:, [0, 2, 1, 3]]
    s = (s * 2**7).view(torch.int16) << 1
    s = s.view(torch.float8_e4m3fn).reshape(num_experts * k // 16, 2 * n)[:, 1::2]
    return s.reshape(num_experts, k // 16, n)


# ===== Self-test against Marlin =====


class _SelfTestFailure(Exception):
    pass


def _self_test_passes(layer: nn.Module, weights: WgsExpertWeights) -> bool:
    """Check the kernel against the layer's freshly prepared Marlin weights."""
    test_index = sum(_STATE.passed.values()) + 1
    marlin = MarlinExpertWeights.from_layer(layer)
    try:
        summary, timing = _self_test(layer, weights, marlin)
    except Exception as e:
        _disable(f"self-test {test_index} ({weights.scale_format} scales): {e!r}")
        return False
    finally:
        # The self-test's Marlin rebuild must not hold its buffers through serving.
        _STATE.rebuild = None
        torch.cuda.empty_cache()
    if get_tp_group().rank_in_group == 0:
        startup_report.log(
            logger,
            logging.INFO,
            "[muse-wgs] self-test %d (%s scales) passed: %s",
            test_index,
            weights.scale_format,
            summary,
        )
        startup_report.log(
            logger, logging.INFO, "[muse-wgs] timing, kernel vs Marlin: %s", timing
        )
    if not _STATE.prefill_disabled:
        _prefill_self_test(layer, weights, marlin, test_index=test_index)
    return True


def _prefill_self_test(
    layer: nn.Module,
    weights: WgsExpertWeights,
    marlin: MarlinExpertWeights,
    *,
    test_index: int,
) -> None:
    """Check the prefill kernel against Marlin; a failure sends every layer's large
    batches on this rank to the decode kernel in 384-token launches."""
    try:
        summary, timing = _run_prefill_self_test(layer, weights, marlin)
    except Exception as e:
        _STATE.prefill_disabled = True
        startup_report.log(
            logger,
            logging.WARNING,
            "[muse-wgs] prefill expert kernel disabled, large batches run the fused "
            "decode kernel in 384-token launches: self-test %d (%s scales): %r",
            test_index,
            weights.scale_format,
            e,
        )
        return
    finally:
        # The large test batches must not stay cached: the KV cache is sized after loading.
        torch.cuda.empty_cache()
    _STATE.prefill_passed[weights.scale_format] = (
        _STATE.prefill_passed.get(weights.scale_format, 0) + 1
    )
    if get_tp_group().rank_in_group == 0:
        startup_report.log(
            logger,
            logging.INFO,
            "[muse-wgs] prefill self-test %d (%s scales) passed: %s",
            test_index,
            weights.scale_format,
            summary,
        )
        startup_report.log(
            logger,
            logging.INFO,
            "[muse-wgs] prefill timing, kernel vs Marlin: %s",
            timing,
        )


@torch.no_grad()
def _self_test(
    layer: nn.Module, weights: WgsExpertWeights, marlin: MarlinExpertWeights
) -> tuple[str, str]:
    expected_marlin = msgspec.structs.asdict(marlin)
    for name, got in msgspec.structs.asdict(rebuild_marlin(weights)).items():
        if not torch.equal(
            got.view(torch.uint8), expected_marlin[name].view(torch.uint8)
        ):
            raise _SelfTestFailure(f"rebuilt Marlin {name} differs from Marlin's")

    generator = torch.Generator(device=weights.gate_up_codes.device)
    generator.manual_seed(0)
    run_wgs, run_marlin = _self_test_runners(
        _forward_decode, layer=layer, weights=weights, marlin=marlin, generator=generator
    )
    device = weights.gate_up_codes.device
    worst = 0.0
    timing = []
    for num_tokens in _SELF_TEST_TOKENS:
        inputs = _self_test_inputs(layer, num_tokens, generator)
        expected = run_marlin(*inputs)
        got = run_wgs(*inputs)
        _raise_if_aborted(muse_spark_wgs_experts_aborted, device, f"at M={num_tokens}")
        worst = max(worst, _check_close(got, expected, num_tokens))
        timing.append(
            f"M={num_tokens} {_time_us(run_wgs, inputs):.0f} vs "
            f"{_time_us(run_marlin, inputs):.0f} us"
        )
        if num_tokens in _SELF_TEST_GRAPH_TOKENS:
            graph_out = _replay_in_graph(run_wgs, inputs)
            _raise_if_aborted(
                muse_spark_wgs_experts_aborted,
                device,
                f"in graph replay at M={num_tokens}",
            )
            _check_close(graph_out, expected, num_tokens)
    _raise_if_aborted(muse_spark_wgs_experts_aborted, device, "in timing runs")
    all_remote = _check_all_remote(
        run_wgs, layer, _ALL_REMOTE_TOKENS, generator, muse_spark_wgs_experts_aborted
    )
    dedup = _check_deduped_replays(
        run_wgs,
        run_marlin,
        layer,
        _DEDUP_GRAPH_TOKENS,
        generator,
        muse_spark_wgs_experts_aborted,
    )
    rebuild_ms = _time_us(lambda: rebuild_marlin(weights), (), iters=3) / 1000
    timing.append(f"Marlin rebuild {rebuild_ms:.2f} ms per layer")
    summary = (
        f"max relative error {worst:.1e} vs Marlin over M={_SELF_TEST_TOKENS}, "
        f"{all_remote}, rebuilt Marlin weights bit-exact, "
        f"CUDA graph replay matches at M={_SELF_TEST_GRAPH_TOKENS}, {dedup}"
    )
    return summary, "; ".join(timing)


@torch.no_grad()
def _run_prefill_self_test(
    layer: nn.Module, weights: WgsExpertWeights, marlin: MarlinExpertWeights
) -> tuple[str, str]:
    generator = torch.Generator(device=weights.gate_up_codes.device)
    generator.manual_seed(1)
    run_prefill, run_marlin = _self_test_runners(
        _forward_prefill,
        layer=layer,
        weights=weights,
        marlin=marlin,
        generator=generator,
    )
    device = weights.gate_up_codes.device
    worst = 0.0
    timing = []
    for num_tokens in _PREFILL_SELF_TEST_TOKENS:
        inputs = _self_test_inputs(layer, num_tokens, generator)
        expected = run_marlin(*inputs)
        got = run_prefill(*inputs)
        _raise_if_aborted(
            muse_spark_wgs_prefill_experts_aborted, device, f"at M={num_tokens}"
        )
        worst = max(worst, _check_close(got, expected, num_tokens))
        del expected, got
        timing.append(
            f"M={num_tokens} "
            f"{_time_us(run_prefill, inputs, iters=_PREFILL_TIMING_ITERS):.0f} vs "
            f"{_time_us(run_marlin, inputs, iters=_PREFILL_TIMING_ITERS):.0f} us"
        )
    _raise_if_aborted(muse_spark_wgs_prefill_experts_aborted, device, "in timing runs")
    replay_exact = []
    for num_tokens in _PREFILL_GRAPH_TOKENS:
        inputs = _self_test_inputs(layer, num_tokens, generator)
        expected = run_marlin(*inputs)
        eager = run_prefill(*inputs)
        graph_out = _replay_in_graph(run_prefill, inputs)
        _raise_if_aborted(
            muse_spark_wgs_prefill_experts_aborted,
            device,
            f"in graph replay at M={num_tokens}",
        )
        worst = max(
            worst,
            _check_close(eager, expected, num_tokens),
            _check_close(graph_out, expected, num_tokens),
        )
        replay_exact.append(bool(torch.equal(graph_out, eager)))
    all_remote = _check_all_remote(
        run_prefill,
        layer,
        (_PREFILL_ALL_REMOTE_TOKENS,),
        generator,
        muse_spark_wgs_prefill_experts_aborted,
    )
    dedup = _check_deduped_replays(
        run_prefill,
        run_marlin,
        layer,
        _PREFILL_DEDUP_GRAPH_TOKENS,
        generator,
        muse_spark_wgs_prefill_experts_aborted,
    )
    summary = (
        f"max relative error {worst:.1e} vs Marlin over "
        f"M={_PREFILL_SELF_TEST_TOKENS + _PREFILL_GRAPH_TOKENS}, {all_remote}, "
        f"CUDA graph replay matches at M={_PREFILL_GRAPH_TOKENS} "
        f"(bit-identical to eager: {replay_exact}), {dedup}"
    )
    return summary, "; ".join(timing)


def _self_test_runners(
    kernel_forward: Callable[..., torch.Tensor],
    *,
    layer: nn.Module,
    weights: WgsExpertWeights,
    marlin: MarlinExpertWeights,
    generator: torch.Generator,
) -> tuple[Callable, Callable]:
    """(kernel, Marlin reference) on the same random post-expert norm weight."""
    device = weights.gate_up_codes.device
    norm_weight = (
        1 + 0.1 * torch.randn(HIDDEN_SIZE, generator=generator, device=device)
    ).to(torch.bfloat16)
    norm_eps = 1e-6

    def run_kernel(x, scores, ids):
        return kernel_forward(
            weights,
            x,
            scores,
            ids,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            expert_offset=layer.local_expert_offset,
        )

    def run_marlin(x, scores, ids):
        expert_outputs, local_ids = layer.marlin_expert_outputs(x, scores, ids, marlin)
        return fused_post_expert_norm_weighted_sum(
            expert_outputs,
            scores,
            norm_weight=norm_weight,
            eps=norm_eps,
            weight_first=True,
            slot_expert_ids=local_ids,
        )

    return run_kernel, run_marlin


def _self_test_inputs(
    layer: nn.Module,
    num_tokens: int,
    generator: torch.Generator,
    *,
    all_remote: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unit-scale activations and skewed routing over all experts: some local experts
    get many tokens, some none. In a multi-token batch every fourth token from token 0
    routes only to other ranks' experts and every other token to at least one local
    expert; with ``all_remote``, every token routes only to other ranks' experts."""
    device = generator.device
    num_experts, offset = layer.global_num_experts, layer.local_expert_offset
    num_local = layer.num_local_experts
    shape = (num_tokens, HIDDEN_SIZE)
    x = torch.randn(shape, generator=generator, device=device, dtype=torch.bfloat16)
    popularity = torch.randn(num_experts, generator=generator, device=device).exp()
    ids = torch.multinomial(
        popularity.repeat(num_tokens, 1), TOP_K, replacement=False, generator=generator
    )
    is_local = (ids >= offset) & (ids < offset + num_local)
    some_local = offset + torch.randint(
        num_local, (num_tokens,), generator=generator, device=device
    )
    ids[:, 0] = torch.where(is_local.any(-1), ids[:, 0], some_local)
    expert = torch.arange(num_experts, device=device)
    remote = torch.nonzero((expert < offset) | (expert >= offset + num_local)).flatten()
    rows = torch.arange(num_tokens, device=device)
    if not all_remote:
        rows = rows[::4] if num_tokens > 1 else rows[:0]
    if rows.numel() > 0 and remote.numel() >= TOP_K:
        picks = torch.multinomial(
            torch.ones(rows.numel(), remote.numel(), device=device),
            TOP_K,
            replacement=False,
            generator=generator,
        )
        ids[rows] = remote[picks]
    logits = torch.randn(num_tokens, TOP_K, generator=generator, device=device)
    scores = logits.softmax(-1)
    return x, scores, ids.to(torch.int32)


def _check_all_remote(
    run: Callable,
    layer: nn.Module,
    token_counts: tuple[int, ...],
    generator: torch.Generator,
    aborted: Callable[[torch.device], bool],
) -> str:
    """Batches whose every route goes to another rank's expert must give exact zeros."""
    if layer.global_num_experts - layer.num_local_experts < TOP_K:
        return "no batch without a local route possible"
    for num_tokens in token_counts:
        got = run(*_self_test_inputs(layer, num_tokens, generator, all_remote=True))
        where = f"batch without a local route at M={num_tokens}"
        _raise_if_aborted(aborted, got.device, where)
        if not bool((got == 0).all()):
            raise _SelfTestFailure(f"nonzero output for a {where}")
    return f"exact zeros without a local route at M={token_counts}"


def _raise_if_aborted(
    aborted: Callable[[torch.device], bool], device: torch.device, where: str
) -> None:
    if aborted(device):
        raise _SelfTestFailure(
            f"the kernel gave up a stalled wait (hang protection) {where}"
        )


def _check_close(got: torch.Tensor, expected: torch.Tensor, num_tokens: int) -> float:
    got, expected = got.float(), expected.float()
    if not bool(torch.isfinite(got).all()):
        raise _SelfTestFailure(f"non-finite output at M={num_tokens}")
    diff = (got - expected).norm(dim=-1)
    ref = expected.norm(dim=-1)
    if not bool((diff[ref == 0] == 0).all()):
        raise _SelfTestFailure(
            f"nonzero output for a token without local routes, M={num_tokens}"
        )
    rel = (diff.norm() / ref.norm()).item()
    token_rel = (diff[ref > 0] / ref[ref > 0]).max().item()
    if rel > _SELF_TEST_MAX_REL_ERROR or token_rel > _SELF_TEST_MAX_TOKEN_REL_ERROR:
        raise _SelfTestFailure(
            f"relative error {rel:.2e} (worst token {token_rel:.2e}) at M={num_tokens}"
        )
    return max(rel, token_rel)


def _replay_in_graph(fn: Callable, inputs: tuple) -> torch.Tensor:
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, capture_error_mode="thread_local"):
        out = fn(*inputs)
    graph.replay()
    graph.replay()
    torch.cuda.synchronize()
    return out.clone()


def _check_deduped_replays(
    run_kernel: Callable,
    run_marlin: Callable,
    layer: nn.Module,
    token_counts: tuple[int, ...],
    generator: torch.Generator,
    aborted: Callable[[torch.device], bool],
) -> str:
    """Capture one graph per token count and register them as the breakable prefill graph
    runner does with SGLANG_ENABLE_CUDA_GRAPH_DEDUP: graphs of the same topology share one
    executable that cudaGraphExecUpdate re-points before each replay. Replays alternate
    between the captures and must match Marlin."""
    from sglang.srt.model_executor.runner_backend.cuda_graph_dedup_mixin import (
        DedupedCudaGraphMixin,
    )

    registry = DedupedCudaGraphMixin().build_deduped_cuda_graph()
    if registry is None:
        return "CUDA graph dedup off"
    try:
        pool = torch.cuda.graph_pool_handle()
        cases = []
        for num_tokens in token_counts:
            inputs = _self_test_inputs(layer, num_tokens, generator)
            graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(graph, pool=pool, capture_error_mode="thread_local"):
                out = run_kernel(*inputs)
            cases.append((registry.register(graph), out, run_marlin(*inputs)))
        _, executables = registry.stats()
        stream = torch.cuda.current_stream().cuda_stream
        for (deduped, out, expected), num_tokens in zip(
            cases + cases, token_counts + token_counts
        ):
            deduped.replay(stream)
            torch.cuda.synchronize()
            where = f"in deduplicated graph replay at M={num_tokens}"
            _raise_if_aborted(aborted, out.device, where)
            _check_close(out, expected, num_tokens)
    finally:
        registry.close()
    return (
        f"deduplicated CUDA graph replays match at M={token_counts} "
        f"({len(token_counts)} captures sharing {executables} executable(s))"
    )


def _time_us(fn: Callable, inputs: tuple, iters: int = 20) -> float:
    for _ in range(2):
        fn(*inputs)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn(*inputs)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / iters
