# Wraps moe_wgs.cuh, adapted from AshishKumar4/open-kernel-challenge (commit
# 103ca7b9a016e2e518b69213a1eee51aa74c9a5a), Copyright 2026 Ashish Kumar Singh, Apache License 2.0;
# see that file's header for the full attribution and NOTICE credits.
"""Fused NVFP4 routed experts for Muse Spark on Hopper (``muse_spark_wgs/moe_wgs.cuh``).

One cooperative launch over every SM computes, for up to ``MAX_TOKENS_PER_LAUNCH``
tokens and this GPU's local experts, the routing-weighted sum over local routes of
``rmsnorm(norm_weight * down(silu(gate(x)) * up(x)))``, where the weights use the
layout of ``sglang.srt.layers.moe.muse_spark_wgs.layout``. Larger batches run as
consecutive launches. ``muse_spark_wgs_prefill_experts`` computes the same for large
token counts (``muse_spark_wgs/moe_wgs_prefill.cuh``) from the same weights.

Both kernels bound their hand-off waits: a launch whose hand-offs stall for about
1.5 s gives up, finishes with garbage output and sets a sticky abort word instead of
hanging the GPU (a stall inside a named barrier or a matrix-multiply wait still hangs).
Only ``muse_spark_wgs_experts_aborted`` / ``muse_spark_wgs_prefill_experts_aborted``
read it, synchronizing, so callers must check it in an untimed self-test before
trusting the kernels. Giving up is per launch in both kernels: later launches wait
their full budget again and start from clean hand-off state.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# moe_wgs.cuh's MMAX: its shared-memory routing tables and workspace are sized for it.
MAX_TOKENS_PER_LAUNCH = 384
# moe_wgs_prefill.cuh's kMaxTokens: its workspace grows by 128 KB per token.
MAX_PREFILL_TOKENS_PER_LAUNCH = 16384
HIDDEN_SIZE = 4096
INTERMEDIATE_SIZE = 4096
TOP_K = 8
MAX_LOCAL_EXPERTS = 32
# Numbered as moe_wgs.cuh's kScaleSixBit, kScaleByte and kScaleTable.
_SCALE_FORMAT_IDS = {"six_bit": 0, "byte": 1, "table": 2}

# moe_wgs.cuh's MF_ABORT: index of the workspace's sticky abort word, viewed as int32.
_WORKSPACE_ABORT_INDEX = 4064

# One per device, shared by every layer: the kernel keeps launch-parity counters and
# hand-off flags in it, so launches that share it must run in order on one stream.
_workspaces: Dict[torch.device, torch.Tensor] = {}
# int32 [1] per device: set when a prefill call gave up a wait; the calls do not read it.
_prefill_abort_words: Dict[torch.device, torch.Tensor] = {}


@cache_once
def _jit_module(scale_format_id: int) -> Module:
    args = make_cpp_args(scale_format_id)
    return load_jit(
        "muse_spark_wgs_moe",
        *args,
        cuda_files=["muse_spark_wgs/moe_wgs.cuh"],
        cuda_wrappers=[
            ("run", f"MuseSparkWgsMoe<{args}>::run"),
            ("workspace_bytes", f"MuseSparkWgsMoe<{args}>::workspace_bytes"),
            ("unpack", f"MuseSparkWgsUnpack<{args}>::run"),
        ],
    )


@cache_once
def _jit_prefill_module(scale_format_id: int) -> Module:
    args = make_cpp_args(scale_format_id)
    return load_jit(
        "muse_spark_wgs_prefill",
        *args,
        cuda_files=["muse_spark_wgs/moe_wgs_prefill.cuh"],
        cuda_wrappers=[
            ("run", f"MuseSparkWgsPrefillMoe<{args}>::run"),
            ("workspace_bytes", f"MuseSparkWgsPrefillMoe<{args}>::workspace_bytes"),
        ],
    )


def _module(scale_format: str) -> Module:
    return _jit_module(_SCALE_FORMAT_IDS[scale_format])


def _zeroed_once(
    cache: Dict[torch.device, torch.Tensor],
    device: torch.device,
    *,
    numel: int,
    dtype: torch.dtype,
    op_name: str,
) -> torch.Tensor:
    tensor = cache.get(device)
    if tensor is None:
        # Zeroed once and then owned by the kernel; a capture would replay the zeroing.
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"{op_name} must run once outside CUDA graph capture "
                "to allocate its state"
            )
        tensor = torch.zeros(numel, dtype=dtype, device=device)
        cache[device] = tensor
    return tensor


def _workspace(module: Module, device: torch.device) -> torch.Tensor:
    return _zeroed_once(
        _workspaces,
        device,
        numel=module.workspace_bytes(),
        dtype=torch.uint8,
        op_name="muse_spark_wgs_experts",
    )


def muse_spark_wgs_experts(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    gate_up_codes: torch.Tensor,
    gate_up_scales: torch.Tensor,
    down_codes: torch.Tensor,
    down_scales: torch.Tensor,
    gate_up_global_scale: torch.Tensor,
    down_global_scale: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    expert_offset: int,
    scale_format: str,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Routed experts, post-expert RMSNorm and top-k weighted sum in one launch.

    ``x``: normalized expert input, bf16 [M, 4096]. ``topk_ids``: global expert ids,
    int32 [M, 8]; ids outside [expert_offset, expert_offset + E) are skipped.
    ``topk_weights``: fp32 [M, 8]. Codes and scales: uint8 [E, ...] in the kernel
    layout and ``scale_format``. ``gate_up_global_scale`` / ``down_global_scale``:
    fp32 [E]; the gate scale also scales up. ``norm_weight``: bf16 [4096], applied
    before the normalization (weight-first). Returns bf16 [M, 4096]; rows without
    a local route are zero.
    """
    if out is None:
        out = torch.empty_like(x)
    module = _module(scale_format)
    workspace = _workspace(module, x.device)
    for start in range(0, x.shape[0], MAX_TOKENS_PER_LAUNCH):
        end = min(start + MAX_TOKENS_PER_LAUNCH, x.shape[0])
        module.run(
            gate_up_codes,
            gate_up_scales,
            down_codes,
            down_scales,
            gate_up_global_scale,
            down_global_scale,
            norm_weight,
            x[start:end],
            topk_ids[start:end],
            topk_weights[start:end],
            out[start:end],
            workspace,
            expert_offset,
            norm_eps,
        )
    return out


def muse_spark_wgs_prefill_experts(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    gate_up_codes: torch.Tensor,
    gate_up_scales: torch.Tensor,
    down_codes: torch.Tensor,
    down_scales: torch.Tensor,
    gate_up_global_scale: torch.Tensor,
    down_global_scale: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    expert_offset: int,
    scale_format: str,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``muse_spark_wgs_experts`` for large token counts: same arguments and result.

    Five launches (routing count, plan, gather, persistent expert kernel, combine)
    per up to ``MAX_PREFILL_TOKENS_PER_LAUNCH`` tokens. The workspace (128 KB per
    token, sized for every route being local) lives only during the call.
    """
    if out is None:
        out = torch.empty_like(x)
    module = _jit_prefill_module(_SCALE_FORMAT_IDS[scale_format])
    abort_word = _zeroed_once(
        _prefill_abort_words,
        x.device,
        numel=1,
        dtype=torch.int32,
        op_name="muse_spark_wgs_prefill_experts",
    )
    num_tokens = x.shape[0]
    workspace = torch.empty(
        module.workspace_bytes(min(num_tokens, MAX_PREFILL_TOKENS_PER_LAUNCH)),
        dtype=torch.uint8,
        device=x.device,
    )
    for start in range(0, num_tokens, MAX_PREFILL_TOKENS_PER_LAUNCH):
        end = min(start + MAX_PREFILL_TOKENS_PER_LAUNCH, num_tokens)
        module.run(
            gate_up_codes,
            gate_up_scales,
            down_codes,
            down_scales,
            gate_up_global_scale,
            down_global_scale,
            norm_weight,
            x[start:end],
            topk_ids[start:end],
            topk_weights[start:end],
            out[start:end],
            workspace,
            abort_word,
            expert_offset,
            norm_eps,
        )
    return out


def muse_spark_wgs_experts_aborted(device: torch.device) -> bool:
    """Whether a ``muse_spark_wgs_experts`` launch on ``device`` gave up a wait since the
    last call; then re-zeroes the whole workspace. Synchronizes the device."""
    workspace = _workspaces.get(device)
    if workspace is None:
        return False
    if workspace.view(torch.int32)[_WORKSPACE_ABORT_INDEX].item() == 0:
        return False
    workspace.zero_()
    return True


def muse_spark_wgs_prefill_experts_aborted(device: torch.device) -> bool:
    """Whether a ``muse_spark_wgs_prefill_experts`` call on ``device`` gave up a wait
    since the last call; then clears the word. Synchronizes the device."""
    abort_word = _prefill_abort_words.get(device)
    if abort_word is None or abort_word.item() == 0:
        return False
    abort_word.zero_()
    return True


def muse_spark_wgs_devices() -> list[torch.device]:
    """Devices where either kernel allocated its state (and so may have set an abort word)."""
    return list(_workspaces.keys() | _prefill_abort_words.keys())


def muse_spark_wgs_unpack(
    packed_codes: torch.Tensor,
    packed_scales: torch.Tensor,
    *,
    rows: torch.Tensor,
    code_decode_masks: torch.Tensor,
    scale_format: str,
    codes: torch.Tensor,
    scales: torch.Tensor,
) -> None:
    """Write kernel-layout weights back in checkpoint layout (layout.py's ``unpack_*``).

    ``packed_codes`` / ``packed_scales``: uint8 [E, ...] in the kernel layout.
    ``rows``: int32 [R], layout.py's row order. ``code_decode_masks``: int32 [32],
    layout.py's ``code_decode_masks()``. ``codes``: uint8 [E, R, K / 2] output;
    ``scales``: uint8 [E, R, K / 16] output (E4M3 bytes).
    """
    _module(scale_format).unpack(
        packed_codes, packed_scales, rows, code_decode_masks, codes, scales
    )
