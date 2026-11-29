# SPDX-License-Identifier: Apache-2.0
"""Muse Spark prefill experts (above the verify sizes) on the K256 bank, with Marlin's arithmetic.

Reads the bank muse_spark_verify_moe.pack_verify_bank builds, whose block scales are nonnegative
and normal or zero. The output is one BF16 row per local (token, slot), for the stock's
fused_post_expert_norm_weighted_sum. A call takes its scratch from the allocator, as the Marlin
path does, and does not synchronize with the host; the caller warms the JIT before graph capture.
"""

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_TOKENS = 16384
_EXPERTS, _HIDDEN, _TOP_K = 32, 4096, 8


@cache_once
def _jit_module() -> "Module":
    return load_jit(
        "muse_spark_prefill_moe",
        cuda_files=["muse_spark/prefill_moe.cuh"],
        cuda_wrappers=[("run", "sglang::muse_prefill_moe")],
        extra_cuda_cflags=["-O3"],
    )


def prefill_expert_outputs(
    *,
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    local_start: int,
    w13: torch.Tensor,
    w2: torch.Tensor,
    gs13: torch.Tensor,
    gs2: torch.Tensor,
    sm_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """[T, 8, 4096] BF16 for x [T, 4096] BF16 and the router's expert_ids [T, 8] int32, of which
    local_start..local_start + 31 are the bank's experts (the other slots' rows are undefined),
    and [T, 8] int32, negative on those other slots; T within 1..MAX_TOKENS."""
    tokens = x.shape[0]
    if not 1 <= tokens <= MAX_TOKENS:
        raise ValueError(f"prefill MoE takes 1..{MAX_TOKENS} tokens")
    if x.shape != (tokens, _HIDDEN) or expert_ids.shape != (tokens, _TOP_K):
        raise ValueError("expected x[T,4096] and expert_ids[T,8]")
    if x.dtype != torch.bfloat16 or expert_ids.dtype != torch.int32:
        raise TypeError("expected BF16 activations and int32 expert IDs")
    for tensor in (x, expert_ids, w13, w2, gs13, gs2):
        if not tensor.is_contiguous() or tensor.device != x.device:
            raise ValueError("prefill tensors must be contiguous on one device")
    # Shared with prefill_moe.cuh: the local rows lie grouped by expert in tiles of 8 * mt rows
    # (mt: 8 up to 512 tokens, 16 up to 4096, 32 above), each expert's last tile padded.
    mt = 8 if tokens <= 512 else (16 if tokens <= 4096 else 32)
    elements = (_TOP_K * tokens + _EXPERTS * 8 * mt) * _HIDDEN
    inter = torch.empty(elements, dtype=torch.bfloat16, device=x.device)
    # The gathered x is dead once the first GEMM has read it; the output rows reuse its storage.
    gathered = torch.empty(elements, dtype=torch.bfloat16, device=x.device)
    output = gathered[: tokens * _TOP_K * _HIDDEN].view(tokens, _TOP_K, _HIDDEN)
    # route: the experts' counts and offsets, then each pair's slot and each slot's pair.
    first = 72 + _TOP_K * tokens
    route = torch.empty(first + _TOP_K * tokens, dtype=torch.int32, device=x.device)
    histogram = torch.empty(_EXPERTS * ((tokens + 127) // 128), dtype=torch.int32, device=x.device)
    _jit_module().run(
        w13, w2, gs13, gs2, x, expert_ids, output, inter, gathered, route, histogram,
        local_start, sm_count,
    )
    return output, route[first:].view(tokens, _TOP_K)
