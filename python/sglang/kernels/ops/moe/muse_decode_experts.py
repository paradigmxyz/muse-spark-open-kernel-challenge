"""Muse Spark's routed experts at 8 to 16 tokens on stock's Marlin NVFP4 bank, read in place: one persistent launch per call
in place of _marlin_expert_outputs (route align, two Marlin GEMMs and silu_and_mul), with its contract, dtypes and rounding
points (kernels/jit/csrc/moe/muse_decode_experts.cuh lists them); the FP32 summation order differs, and so does the
accumulator's grid where Marlin's partial sums are FP32 subnormals.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, Iterable, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, get_activation_cuda_cflags, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MIN_TOKENS = 8
# The kernel takes up to 32; measured on an H200 against stock on real busiest-rank loads, it wins every pair at 8 and 16
# tokens but not at 24 or 32, so above 16 stock runs.
MAX_TOKENS = 16
_TOP_K = 8
_HIDDEN = 4096
_INTERMEDIATE = 4096
_LOCAL_EXPERTS = 32
_MAX_JOBS = 64  # the kernel's plan: jobs of up to 8 routes, 64 of them cover every routing at 32 tokens

# Per device: the job counts and the exit counter, zero between calls (the kernel's last CTA resets them).
_COUNTERS: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
_logger = logging.getLogger(__name__)
_SCAN_CHUNK = 1 << 22


@cache_once
def _module() -> Module:
    # The activation kernel's flags, so the SiLU is silu_and_mul's (the kernel keeps its other arithmetic round-to-nearest).
    return load_jit(
        "muse_decode_experts",
        cuda_files=["moe/muse_decode_experts.cuh"],
        extra_cuda_cflags=get_activation_cuda_cflags(),
        cuda_wrappers=[
            ("run", "MuseDecodeExperts::run"),
            ("silu_mul", "MuseDecodeExpertsSiluMul::run"),
        ],
    )


def decode_experts_supported(
    *,
    num_tokens: int,
    top_k: int,
    hidden_size: int,
    intermediate_size: int,
    num_local_experts: int,
    num_global_experts: int,
    device: torch.device,
) -> bool:
    """Shapes and arch only; no tensor reads, no device sync. Same answer on every rank."""
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (9, 0):
        return False
    return (
        MIN_TOKENS <= num_tokens <= MAX_TOKENS
        and top_k == _TOP_K
        and hidden_size == _HIDDEN
        and intermediate_size == _INTERMEDIATE
        and num_local_experts == _LOCAL_EXPERTS
        and num_global_experts >= num_local_experts
    )


def _counters(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    key = device.index if device.index is not None else torch.cuda.current_device()
    if key not in _COUNTERS:
        _COUNTERS[key] = (
            torch.zeros(_MAX_JOBS, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
        )
    return _COUNTERS[key]


def decode_expert_outputs(
    *,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: Optional[torch.Tensor],
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_scale_2: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_scale_2: torch.Tensor,
    num_local_experts: int,
    intermediate_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """(expert_outputs [T, top_k, H] bf16, other GPUs' and dropped slots unwritten; local_ids [T, top_k] int32, -1 for those
    slots): _marlin_expert_outputs' contract. hidden_states [T, H] bf16 contiguous and pre-normed; topk_ids [T, top_k] int32
    or int64 global ids, -1 dropped; expert_map [E_global] int32 global -> local (-1 another GPU) or None; the six bank
    tensors as _process_weights_for_marlin leaves them, read in place."""
    num_tokens = hidden_states.shape[0]
    device = hidden_states.device
    done1, fin = _counters(device)
    out = torch.empty(
        (num_tokens * _TOP_K, _HIDDEN), dtype=torch.bfloat16, device=device
    )
    local_ids = torch.empty((num_tokens, _TOP_K), dtype=torch.int32, device=device)
    inter = torch.empty(
        (_MAX_JOBS * _TOP_K, _INTERMEDIATE), dtype=torch.bfloat16, device=device
    )
    if expert_map is not None:
        emap, num_ids = expert_map, expert_map.numel()
    else:  # no expert parallelism: ids are local
        emap, num_ids = (
            torch.empty(0, dtype=torch.int32, device=device),
            num_local_experts,
        )
    _module().run(
        hidden_states,
        topk_ids,
        emap,
        w13,
        w13_scale.view(torch.uint8),
        w13_scale_2.reshape(-1),
        w2,
        w2_scale.view(torch.uint8),
        w2_scale_2.reshape(-1),
        inter,
        done1,
        fin,
        out,
        local_ids.view(-1),
        num_ids,
        torch.cuda.get_device_properties(device).multi_processor_count,
    )
    return out.view(num_tokens, _TOP_K, _HIDDEN), local_ids


def warm(*, token_counts: Iterable[int], device: torch.device, **shapes) -> None:
    """Builds the kernel and the counters before graph capture. One build serves every token count (a launch argument), so
    token_counts and the layer's shapes (decode_experts_supported's arguments) need no per-count work."""
    del token_counts, shapes
    _module()
    _counters(device)


def _has_subnormal_codes(codes: torch.Tensor) -> bool:
    # 4 MiB chunks, so the scan leaves the allocator a few MiB of temporaries before KV sizing, not one per bank tensor.
    for chunk in codes.reshape(-1).split(_SCAN_CHUNK):
        if bool(((chunk > 0) & (chunk < 128)).any()):
            return True
    return False


def prepare_layer(
    *,
    expert_map: Optional[torch.Tensor],
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_scale_2: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_scale_2: torch.Tensor,
    num_local_experts: int,
    intermediate_size: int,
) -> bool:
    """At load, after warm: whether this layer may use the kernel. False, never an exception, when a scale code is one the
    decode does not reproduce (1..127: a subnormal e4m3 scale after stock's repack, whose products Marlin rounds to zero)
    or when one real launch at 8 tokens on zero input fails or returns anything but zeros and stock's local ids."""
    try:
        for codes in (w13_scale.view(torch.uint8), w2_scale.view(torch.uint8)):
            if _has_subnormal_codes(codes):
                _logger.warning("Muse decode experts off: subnormal NVFP4 block scales")
                return False
        device = w13.device
        if expert_map is not None:
            local = torch.nonzero(expert_map >= 0).flatten().to(torch.int32)
            mapping = expert_map
        else:
            local = torch.arange(num_local_experts, dtype=torch.int32, device=device)
            mapping = torch.arange(num_local_experts, dtype=torch.int32, device=device)
        tokens = MIN_TOKENS
        pick = torch.arange(tokens * _TOP_K, device=device) % local.numel()
        ids = local[pick].view(tokens, _TOP_K).contiguous()
        x = torch.zeros((tokens, _HIDDEN), dtype=torch.bfloat16, device=device)
        out, lids = decode_expert_outputs(
            hidden_states=x,
            topk_ids=ids,
            expert_map=expert_map,
            w13=w13,
            w13_scale=w13_scale,
            w13_scale_2=w13_scale_2,
            w2=w2,
            w2_scale=w2_scale,
            w2_scale_2=w2_scale_2,
            num_local_experts=num_local_experts,
            intermediate_size=intermediate_size,
        )
        torch.cuda.synchronize(device)
        if not torch.equal(lids, mapping[ids.long()]) or bool(out.ne(0).any()):
            _logger.warning("Muse decode experts off: the warm-up launch disagreed")
            return False
        return True
    except Exception as e:
        _logger.warning("Muse decode experts off: %r", e)
        return False


def _silu_mul_for_test(gate_up: torch.Tensor) -> torch.Tensor:
    """The kernel's epilogue activation alone on [N, 2 I] bf16, for the bitwise test against silu_and_mul."""
    out = torch.empty(
        (gate_up.shape[0], gate_up.shape[1] // 2),
        dtype=gate_up.dtype,
        device=gate_up.device,
    )
    _module().silu_mul(gate_up, out)
    return out
