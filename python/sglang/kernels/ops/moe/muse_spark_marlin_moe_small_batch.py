"""Fused W4A16 MoE for 1-32 token batches over the Marlin NVFP4 expert bank (SM90).

One persistent launch computes a rank's whole MoE block from the Marlin runner's own bank (no weight copy); see
``marlin_moe_small_batch.cuh``. The kernel is a template over (local experts, hidden, intermediate, top-k), one module
per shape the model uses. The caller allocates one workspace per device (``allocate_workspace``) and binds each layer
to it with ``prepare``, both before CUDA graph capture; ``forward`` is capturable. Calls that share a workspace must be
stream-ordered.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    cuda_stubs_dir,
    is_hip_runtime,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# The kernel's hard limit (kMaxTokens): its routing, per-token counters and workspace cover 32 tokens x top-k.
MAX_TOKENS = 32
# The persistent grid is 128 CTAs, at most one per SM; fewer SMs stay correct (units are claimed dynamically) but slow.
MIN_SMS = 128


def shape_supported(
    num_local_experts: int, hidden_size: int, intermediate_size: int, top_k: int
) -> bool:
    """The kernel's static shape limits: routing gives each local expert one lane of a warp, and a ring stage covers
    256 K of the gate/up GEMM and 512 K of the down GEMM."""
    return (
        1 <= num_local_experts <= 32
        and 1 <= top_k <= num_local_experts
        and hidden_size > 0
        and hidden_size % 256 == 0
        and intermediate_size > 0
        and intermediate_size % 512 == 0
    )


class MarlinMoeSmallBatchWeights(NamedTuple):
    module: Module
    w13: torch.Tensor
    w13_scale: torch.Tensor
    w13_global_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor
    w2_global_scale: torch.Tensor
    norm_weight: torch.Tensor
    local_start: torch.Tensor
    workspace: torch.Tensor
    fast_scales: bool


@cache_once
def _jit_module(
    num_local_experts: int, hidden_size: int, intermediate_size: int, top_k: int
) -> Module:
    args = make_cpp_args(num_local_experts, hidden_size, intermediate_size, top_k)
    return load_jit(
        "marlin_moe_small_batch",
        *args,
        cuda_files=["muse_spark/marlin_moe_small_batch.cuh"],
        cuda_wrappers=[
            (name, f"MarlinMoeSmallBatch<{args}>::{name}")
            for name in ("prepare", "run")
        ],
        # cuTensorMapEncodeTiled is a driver API call.
        extra_ldflags=[f"-L{cuda_stubs_dir()}", "-lcuda"],
    )


def supported(
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    device: torch.device | str,
) -> bool:
    """Whether the kernel takes this shape and the device is an SM90 CUDA GPU with enough SMs."""
    if is_hip_runtime() or not shape_supported(
        num_local_experts, hidden_size, intermediate_size, top_k
    ):
        return False
    device = torch.device(device)
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (9, 0):
        return False
    return torch.cuda.get_device_properties(device).multi_processor_count >= MIN_SMS


def workspace_bytes(
    hidden_size: int = 4096, intermediate_size: int = 4096, top_k: int = 8
) -> int:
    """Bytes of the shared workspace (the kernel's ``Workspace::kBytes``)."""
    pairs = MAX_TOKENS * top_k
    activations = (
        pairs * intermediate_size * 2 + pairs * hidden_size * 4
    )  # bf16 inter, fp32 y
    counters = (
        2 * (64 * 32 + 32 * 32) * 4 + 8 + 16
    )  # slot/token counters x2, call counter, claims
    return activations + counters + 2 * 4 * pairs  # per-pair sums x2


def allocate_workspace(
    device, hidden_size: int = 4096, intermediate_size: int = 4096, top_k: int = 8
) -> torch.Tensor:
    """The zero-filled workspace every layer on ``device`` shares; allocate once, before CUDA graph capture.

    It holds the per-call counters the kernel advances itself, so it must not be cleared or reused for anything else.
    """
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "allocate the small-batch MoE workspace before CUDA graph capture"
        )
    nbytes = workspace_bytes(hidden_size, intermediate_size, top_k)
    return torch.zeros(nbytes, dtype=torch.uint8, device=device)


def prepare(
    workspace: torch.Tensor,
    w13,
    w13_scale,
    w13_global_scale,
    w2,
    w2_scale,
    w2_global_scale,
    norm_weight,
    local_expert_start: int,
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    fast_scales: bool,
) -> Optional[MarlinMoeSmallBatchWeights]:
    """Bind one layer to ``workspace`` before CUDA graph capture; None when the grid cannot be fully resident.

    ``workspace`` comes from ``allocate_workspace`` on the bank's device. The bank tensors are the Marlin runner's
    repacked weights and scale bytes (used in place, any dtype); the global scales are per local expert.
    ``fast_scales`` selects the one multiply-add scale decode: every block scale of the checkpoint is a positive
    normal E4M3 value, i.e. every stored Marlin scale byte has its top bit set (what
    ``muse_spark_marlin_moe_large_m.fast_scales`` checks).
    """
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "marlin_moe_small_batch.prepare must run before CUDA graph capture"
        )
    nbytes = workspace_bytes(hidden_size, intermediate_size, top_k)
    aligned = workspace.is_contiguous() and workspace.data_ptr() % 16 == 0
    if workspace.dtype != torch.uint8 or workspace.numel() != nbytes or not aligned:
        raise ValueError(f"workspace needs {nbytes} contiguous uint8, 16-byte aligned")
    module = _jit_module(num_local_experts, hidden_size, intermediate_size, top_k)
    with torch.cuda.device(w13.device):
        if not module.prepare(w13, w13_scale, w2, w2_scale):
            return None
    return MarlinMoeSmallBatchWeights(
        module,
        w13,
        w13_scale,
        w13_global_scale.float().contiguous(),
        w2,
        w2_scale,
        w2_global_scale.float().contiguous(),
        norm_weight.float().contiguous(),
        torch.tensor([local_expert_start], dtype=torch.int32, device=w13.device),
        workspace,
        bool(fast_scales),
    )


def forward(
    weights: MarlinMoeSmallBatchWeights, x, topk_ids, topk_weights, out=None
) -> torch.Tensor:
    """The MoE block of ``x`` [T, hidden] bf16 (1 <= T <= 32, 16-byte aligned) over the rank's local experts.

    ``topk_ids`` [T, top_k] int32 global expert ids, ``topk_weights`` [T, top_k] fp32; pairs routed to other ranks
    contribute nothing, as in the Marlin runner's expert-parallel output.
    """
    if out is None:
        out = torch.empty_like(x)
    w = weights
    w.module.run(
        x,
        topk_ids,
        topk_weights,
        w.w13,
        w.w13_scale,
        w.w13_global_scale,
        w.w2,
        w.w2_scale,
        w.w2_global_scale,
        w.norm_weight,
        w.local_start,
        w.workspace,
        out,
        w.fast_scales,
    )
    return out
