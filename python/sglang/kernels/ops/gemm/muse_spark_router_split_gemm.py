"""Single-launch split-BF16 router logits for MuseSpark decode above eight tokens.

``logits[T, E] = x[T, K] @ hi[K, E] + x[T, K] @ lo[K, E]`` in FP32, where ``hi`` and
``lo`` are the BF16 halves of the FP32 router weight that ``MuseSpark1xRouter`` keeps
for its split-BF16 path. That path runs two cuBLAS GEMMs, each with its own split-K
reduce, and an add; here both halves meet the same x fragment on BF16 tensor cores in
one launch, with a deterministic in-kernel split-K reduction. Every logit is still the
FP32 sum of exact BF16 products, so the two differ only in FP32 summation order.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Dict, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    is_hip_runtime,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Above 64 rows the two cuBLAS GEMMs were faster on H200 (TP8 router shape).
MAX_TOKENS = 64
# (max tokens, 16-token tiles per CTA, experts per CTA, K splits) per token bucket.
# Each keeps the grid at 128 CTAs for 256 experts; picked by arithmetic, not swept.
_BUCKETS = (
    (16, 1, 16, 8),
    (32, 2, 16, 8),
    (64, 4, 16, 8),
)
# Mirror router_split_gemm::kChunkK and ::kCounterSlots in router_split_gemm.cuh.
_CHUNK_K = 64
_COUNTER_SLOTS = 1024
_MAX_SPLITS = max(bucket[3] for bucket in _BUCKETS)
_MAX_TILE_N = max(bucket[2] for bucket in _BUCKETS)
_MIN_TILE_N = min(bucket[2] for bucket in _BUCKETS)
_MAX_M_GROUPS = max(-(-bucket[0] // (16 * bucket[1])) for bucket in _BUCKETS)

_workspaces: Dict[Tuple[torch.device, int], torch.Tensor] = {}


@cache_once
def _jit_module(use_pdl: bool) -> Module:
    wrappers = [
        (
            f"run_{index}",
            f"MuseSparkRouterSplitGemm<{make_cpp_args(m_tiles, tile_n, splits, use_pdl)}>::run",
        )
        for index, (_, m_tiles, tile_n, splits) in enumerate(_BUCKETS)
    ]
    return load_jit(
        "muse_spark_router_split_gemm",
        *make_cpp_args(use_pdl),
        cuda_files=["muse_spark/router_split_gemm.cuh"],
        cuda_wrappers=wrappers,
    )


@functools.cache
def _arch_supported(device_index: int) -> bool:
    # Registered and measured for SM90 only; ROCm reports gfx90a as (9, 0) too.
    if is_hip_runtime():
        return False
    return torch.cuda.get_device_capability(device_index) == (9, 0)


def _bucket(num_tokens: int) -> int:
    for index, bucket in enumerate(_BUCKETS):
        if num_tokens <= bucket[0]:
            return index
    raise ValueError(f"num_tokens {num_tokens} exceeds {MAX_TOKENS}")


def _workspace(device: torch.device, num_experts: int) -> torch.Tensor:
    """Counter slots (zero between launches) followed by the largest bucket's partials."""
    key = (device, num_experts)
    ws = _workspaces.get(key)
    if ws is None:
        partials = max(
            splits * max_tokens * num_experts for max_tokens, _, _, splits in _BUCKETS
        )
        ws = torch.zeros(_COUNTER_SLOTS + partials, dtype=torch.float32, device=device)
        _workspaces[key] = ws
    return ws


def router_split_gemm_supported(
    x: torch.Tensor, hi: torch.Tensor, lo: torch.Tensor
) -> bool:
    """Contiguous BF16 ``x [T, K]`` and ``hi``/``lo [K, E]`` with T <= MAX_TOKENS.

    The workspace is created on first use, which a CUDA graph capture must not do:
    its zeroing would only be recorded. A capture before any eager call keeps the
    two-GEMM path, the same on every rank since all ranks run the same forwards.
    """
    num_experts = hi.shape[1] if hi.dim() == 2 else 0
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and hi.dtype == torch.bfloat16
        and lo.dtype == torch.bfloat16
        and x.dim() == 2
        and hi.dim() == 2
        and lo.shape == hi.shape
        and 1 <= x.shape[0] <= MAX_TOKENS
        and x.shape[1] == hi.shape[0]
        and hi.shape[0] % (_MAX_SPLITS * _CHUNK_K) == 0
        and num_experts % _MAX_TILE_N == 0
        and num_experts // _MIN_TILE_N * _MAX_M_GROUPS <= _COUNTER_SLOTS
        and x.is_contiguous()
        and hi.is_contiguous()
        and lo.is_contiguous()
        and x.data_ptr() % 16 == 0
        and hi.data_ptr() % 16 == 0
        and lo.data_ptr() % 16 == 0
        and x.device == hi.device == lo.device
        and _arch_supported(x.device.index)
        and (
            (x.device, num_experts) in _workspaces
            or not torch.cuda.is_current_stream_capturing()
        )
    )


def router_split_gemm(
    x: torch.Tensor, hi: torch.Tensor, lo: torch.Tensor
) -> torch.Tensor:
    """``x @ hi + x @ lo`` as a contiguous FP32 ``[T, E]`` tensor.

    Callers guard with ``router_split_gemm_supported``.
    """
    out = torch.empty(x.shape[0], hi.shape[1], dtype=torch.float32, device=x.device)
    module = _jit_module(is_arch_support_pdl())
    run = getattr(module, f"run_{_bucket(x.shape[0])}")
    run(x, hi, lo, out, _workspace(x.device, hi.shape[1]))
    return out
