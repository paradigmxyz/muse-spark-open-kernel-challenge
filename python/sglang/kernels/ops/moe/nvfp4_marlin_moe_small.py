# Modified by EdDiboi, 2026-11-05: new file. JIT op for the small-batch NVFP4 Marlin-layout MoE engine
# (moe/nvfp4_marlin_moe_small.cuh): GEMM1 + SiLU-mul and GEMM2, without the top-k combine.
# Modified by EdDiboi, 2026-11-14: use_pdl and split_k switches (same device code), so the startup
# check can fall back to a launch without PDL or without split-K partials.
"""Small-batch NVFP4 MoE experts on Marlin-layout weights (SM90).

Reads the tensors ``prepare_moe_nvfp4_layer_for_marlin`` leaves on the layer and
returns the per-route expert outputs that ``moe_wna16_marlin_gemm``'s GEMM2 would
write (``mul_topk_weights=False``), plus the local expert id per route. The
caller applies its own top-k combine.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import msgspec
import torch

from sglang.kernels.jit.utils import (
    cache_once,
    get_activation_cuda_cflags,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Must match nvfp4_moe_small::kMaxRoutes / kMaxJobs / kMaxRowBlocks / kJobTokens / kMaxKSplit / kXsDataBytes
# in the .cuh.
NVFP4_MARLIN_MOE_SMALL_MAX_ROUTES = 2048
_MAX_JOBS = 384
_MAX_ROW_BLOCKS = 64
_JOB_TOKENS = 32
_MAX_K_SPLIT = 4
_XS_DATA_BYTES = 64 * 1024
_NUM_STAGES = 5
# A partial buffer this small fits no k-split (KS > 1 needs at least 2 * n * 8 floats), so the
# planner splits every job that would need one into jobs of at most 8 tokens with KS = 1.
NO_SPLIT_K_PARTIAL_FLOATS = 4


def _max_split_k_partial_floats(n: int, k: int, routes: int) -> int:
    """Upper bound on the split-K partials (floats) of one GEMM's plan at the smallest k-split.

    The kernel splits a job of t <= 32 routes into KS k-slices so its activations (t rounded up to 8
    rows of k / KS bf16) fit 64 KiB; KS > 1 needs KS * n * round_up8(t) floats. Summed over jobs this is
    at most routes times the largest per-route ratio, so a buffer this big never forces the kernel's
    fallback (8-token jobs without split-K, which re-stream the expert's weights).
    """
    worst = 0
    for t in range(1, _JOB_TOKENS + 1):
        t_pad = (t + 7) // 8 * 8
        ks = 1
        while ks < _MAX_K_SPLIT and t_pad * (k // ks) * 2 > _XS_DATA_BYTES:
            ks *= 2
        if ks > 1:
            worst = max(worst, -(-routes * ks * n * t_pad // t))
    return worst


@cache_once
def _jit_nvfp4_marlin_moe_small_module(num_stages: int, use_pdl: bool) -> Module:
    args = make_cpp_args(num_stages, use_pdl)
    # The SiLU-mul epilogue must compile exactly like silu_and_mul (activation_module), fast-math included.
    return load_jit(
        "nvfp4_marlin_moe_small",
        *args,
        cuda_files=["moe/nvfp4_marlin_moe_small.cuh"],
        cuda_wrappers=[("run", f"Nvfp4MarlinMoeSmall<{args}>::run")],
        extra_cuda_cflags=get_activation_cuda_cflags(),
    )


def load_nvfp4_marlin_moe_small() -> Module:
    """Build (or load the cached build of) the engine; call before CUDA-graph capture."""
    return _jit_nvfp4_marlin_moe_small_module(_NUM_STAGES, is_arch_support_pdl())


class Nvfp4MarlinMoeWorkspace(msgspec.Struct, frozen=True):
    """Persistent scratch shared by every layer that runs on one stream."""

    inter: torch.Tensor  # [max_routes, intermediate] bf16, expert-sorted route order
    expert_out: torch.Tensor  # [max_routes, hidden] bf16, (token, slot) order
    slot_ids: torch.Tensor  # [max_routes] int32
    # fp32 split-K partials, sized for the worst plan of max_routes
    partials: torch.Tensor
    counters: torch.Tensor  # [2, 384, 64] int32, zero between launches
    num_ctas: int

    @classmethod
    def allocate(
        cls,
        *,
        device: torch.device,
        max_routes: int,
        hidden_size: int,
        intermediate_size: int,
    ) -> Nvfp4MarlinMoeWorkspace:
        assert max_routes <= NVFP4_MARLIN_MOE_SMALL_MAX_ROUTES
        partial_floats = max(
            _max_split_k_partial_floats(2 * intermediate_size, hidden_size, max_routes),
            _max_split_k_partial_floats(hidden_size, intermediate_size, max_routes),
            4,
        )
        return cls(
            inter=torch.empty(
                (max_routes, intermediate_size), dtype=torch.bfloat16, device=device
            ),
            expert_out=torch.empty(
                (max_routes, hidden_size), dtype=torch.bfloat16, device=device
            ),
            slot_ids=torch.empty((max_routes,), dtype=torch.int32, device=device),
            partials=torch.empty((partial_floats,), dtype=torch.float32, device=device),
            counters=torch.zeros(
                (2, _MAX_JOBS, _MAX_ROW_BLOCKS), dtype=torch.int32, device=device
            ),
            num_ctas=torch.cuda.get_device_properties(device).multi_processor_count,
        )


def nvfp4_marlin_moe_small(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    expert_offset: int,
    workspace: Nvfp4MarlinMoeWorkspace,
    use_pdl: bool = True,
    split_k: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gated SiLU NVFP4 experts for ``topk_ids`` [M, top_k] (global ids; others are skipped).

    Returns ``(expert_out [M, top_k, H] bf16, slot_ids [M, top_k] int32)``, both views of
    ``workspace`` valid until the next call. Rows whose ``slot_ids`` is -1 are not written.
    ``use_pdl=False`` launches GEMM2 without programmatic dependent launch (it starts after
    GEMM1 has finished). ``split_k=False`` passes a partial buffer too small for any k-split,
    so the kernel's own fallback plans jobs of at most 8 tokens without split-K: no partials,
    no counters. Both give the same products; only the FP32 summation order can differ.
    """
    num_tokens, top_k = topk_ids.shape
    routes = num_tokens * top_k
    hidden_size = hidden_states.shape[1]
    load_nvfp4_marlin_moe_small().run(
        hidden_states,
        topk_ids,
        w13,
        w13_scale,
        w13_global_scale,
        w2,
        w2_scale,
        w2_global_scale,
        workspace.inter,
        workspace.expert_out,
        workspace.slot_ids,
        workspace.partials if split_k else workspace.partials[:NO_SPLIT_K_PARTIAL_FLOATS],
        workspace.counters,
        expert_offset,
        workspace.num_ctas,
        int(use_pdl),
    )
    return (
        workspace.expert_out[:routes].view(num_tokens, top_k, hidden_size),
        workspace.slot_ids[:routes].view(num_tokens, top_k),
    )


__all__ = [
    "NVFP4_MARLIN_MOE_SMALL_MAX_ROUTES",
    "NO_SPLIT_K_PARTIAL_FLOATS",
    "Nvfp4MarlinMoeWorkspace",
    "load_nvfp4_marlin_moe_small",
    "nvfp4_marlin_moe_small",
]
