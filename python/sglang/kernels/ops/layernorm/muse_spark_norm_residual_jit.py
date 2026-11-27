"""Fused post-norm + residual-add + pre-norm for MuseSpark v1.2.

CUDA replacement for ``_fused_norm_residual_triton_kernel`` in
``sglang.kernels.ops.layernorm.muse_spark_norm_residual``. It dispatches between the original
one-CTA kernel and the measured multi-CTA cluster kernel from the row count.

The bf16 round-trips reproduced here are load-bearing for parity with the torch
reference: the MuseSpark1x norm modules return the input dtype, so the
normalized branch is rounded through bf16 before the residual add, and the
pre-norm input/output are rounded when ``pre_norm_bf16`` is set.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# 16B vectorized bf16 access per thread; hidden_size must be a multiple of
# num_threads * 8 (static_assert in the .cuh).
_VEC = 8
_THREAD_CHOICES = (1024, 512, 256, 128)
_CLUSTER_SIZES = (1, 2, 4, 8, 16)
# Measured on B300 / hidden_size 8192: below this the launch is latency bound and
# up-front weight loads win; above it they cost occupancy. 256 threads beat 1024
# by 0.3-0.5 us per call at M<=32.
_SMALL_M = 192
_SMALL_M_THREAD_CHOICES = (256, 512, 1024, 128)


def _launch_config(hidden_size: int, num_tokens: int) -> tuple[int, bool]:
    small = num_tokens < _SMALL_M
    for threads in _SMALL_M_THREAD_CHOICES if small else _THREAD_CHOICES[1:]:
        if hidden_size % (threads * _VEC) == 0:
            return threads, small
    raise RuntimeError(
        f"muse_spark norm_residual: hidden_size={hidden_size} must be a multiple of "
        f"{_THREAD_CHOICES[-1] * _VEC}"
    )


def cluster_size_for_num_tokens(num_tokens: int) -> int:
    """Return the measured GB300 decode dispatch policy."""
    if num_tokens < 0:
        raise ValueError("num_tokens must be non-negative")
    if num_tokens == 0:
        return 1
    if num_tokens <= 8:
        return 16
    if num_tokens <= 16:
        return 8
    if num_tokens <= 32:
        return 4
    if num_tokens <= 64:
        return 2
    return 1


# Hopper: clusters of up to 8 CTAs are portable there. A few-row launch leaves most
# SMs idle and is one CTA's serial walk over a wide row, so split each row over as
# many CTAs as keep the grid within about one CTA per SM (132 on H100 / H200),
# or two per SM up to 64 rows.
_HOPPER_MAX_ROW_CTAS = 8
_HOPPER_MAX_GRID = 128
_HOPPER_MAX_CTA_THREADS = 512
PAIR_MIN_TOKENS = 512


def hopper_row_ctas_for_num_tokens(hidden_size, num_tokens):
    """CTAs per row of the row-split kernel on sm_90 (1 = the one-CTA kernel)."""
    row_ctas = _HOPPER_MAX_ROW_CTAS
    max_grid = _HOPPER_MAX_GRID * (2 if num_tokens <= 64 else 1)
    while row_ctas > 1 and (
        num_tokens * row_ctas > max_grid
        or _cluster_num_threads(hidden_size, row_ctas) is None
    ):
        row_ctas //= 2
    return row_ctas


def hopper_row_split_threads(hidden_size, row_ctas):
    """(threads per CTA, elements per thread) of a row split over ``row_ctas`` CTAs.

    A few-row launch is bound by one thread's serial walk over its elements, so
    every thread takes a single vectorized access: 4 elements where that keeps the
    CTA within ``_HOPPER_MAX_CTA_THREADS`` threads, else 8 (2 measured slower).
    """
    for vec in (_VEC // 2, _VEC):
        num_threads = hidden_size // (row_ctas * vec)
        if (
            hidden_size % (row_ctas * vec * 32) == 0
            and num_threads <= _HOPPER_MAX_CTA_THREADS
        ):
            return num_threads, vec
    return _cluster_num_threads(hidden_size, row_ctas), _VEC


def hopper_one_cta_config(
    hidden_size, num_tokens
):
    """(threads, prefetch weights, elements per access) of the one-CTA kernel on
    sm_90 for 65 to 384 rows, where 4-element accesses with the weight loads issued
    up front measured faster than the general config; else None."""
    if not 65 <= num_tokens <= 384 or hidden_size % (512 * (_VEC // 2)) != 0:
        return None
    return 512, True, _VEC // 2


def _cluster_num_threads(hidden_size: int, cluster_size: int) -> Optional[int]:
    if cluster_size == 1:
        return None
    num_threads = min(256, hidden_size // (cluster_size * _VEC))
    num_threads -= num_threads % 32
    if num_threads < 32 or hidden_size % (cluster_size * num_threads * _VEC):
        return None
    return num_threads


def _cluster_size_for_shape(hidden_size: int, num_tokens: int) -> int:
    cluster_size = cluster_size_for_num_tokens(num_tokens)
    while cluster_size > 1 and _cluster_num_threads(hidden_size, cluster_size) is None:
        cluster_size //= 2
    return cluster_size


def norm_residual_launch_config(
    hidden_size: int, num_tokens: int
) -> tuple[int, int, bool]:
    """Return (cluster size, threads, prefetch) for the automatic shape policy."""
    if torch.cuda.get_device_capability()[0] == 9 and hidden_size % 8192 == 0:
        return 1, 1024, True  # Hopper: one CTA per row, one vector per thread
    cluster_size = _cluster_size_for_shape(hidden_size, num_tokens)
    threads, prefetch = _cluster_launch_config(hidden_size, num_tokens, cluster_size)
    return cluster_size, threads, prefetch


def _cluster_launch_config(
    hidden_size: int, num_tokens: int, cluster_size: int
) -> tuple[int, bool]:
    if cluster_size not in _CLUSTER_SIZES:
        raise ValueError(f"cluster_size must be one of {_CLUSTER_SIZES}")
    if cluster_size == 1:
        return _launch_config(hidden_size, num_tokens)

    # Every lane owns complete 16-byte vectors. C=8/16 reduce the CTA width
    # rather than introducing partial vector accesses.
    num_threads = _cluster_num_threads(hidden_size, cluster_size)
    if num_threads is None:
        raise ValueError(
            f"unsupported cluster shape: H={hidden_size}, cluster={cluster_size}"
        )
    return num_threads, num_tokens < _SMALL_M


@cache_once
def _jit_module(
    hidden_size: int,
    num_threads: int,
    prefetch_weights: bool,
    cluster_size: int,
    row_split: bool,
    vec: int = _VEC,
    pair_build: int = 0,
) -> Module:
    args = make_cpp_args(
        hidden_size,
        num_threads,
        is_arch_support_pdl(),
        prefetch_weights,
        cluster_size,
        row_split,
        vec,
    )
    # The pair's two launches are builds of their own; others keep their module.
    extra = (
        {"extra_cuda_cflags": [f"-DSGL_NORM_RESIDUAL_PAIR={pair_build}"]}
        if pair_build
        else {}
    )
    return load_jit(
        "muse_spark_norm_residual",
        *args,
        *([f"pair{pair_build}"] if pair_build else []),
        **extra,
        cuda_files=["muse_spark/norm_residual.cuh"],
        cuda_wrappers=[
            ("run_std", f"MuseSparkNormResidual<{args}, false, false>::run"),
            ("run_std_router", f"MuseSparkNormResidual<{args}, false, true>::run"),
            ("run_scale", f"MuseSparkNormResidual<{args}, true, false>::run"),
            ("run_scale_router", f"MuseSparkNormResidual<{args}, true, true>::run"),
        ],
    )


def fused_norm_residual(
    branch: torch.Tensor,
    stream: torch.Tensor,
    post_eps: float,
    pre_eps: float,
    post_norm_is_input_scale: bool = False,
    post_weight: Optional[torch.Tensor] = None,
    pre_weight: Optional[torch.Tensor] = None,
    alpha: Optional[torch.Tensor] = None,
    beta: Optional[torch.Tensor] = None,
    want_router: bool = False,
    pre_norm_bf16: bool = False,
    output: Optional[torch.Tensor] = None,
    new_stream_out: Optional[torch.Tensor] = None,
    router_out: Optional[torch.Tensor] = None,
    launch_config: Optional[tuple[int, bool]] = None,
    cluster_size: Optional[int] = None,
    pair: Optional[tuple] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Return ``(output, new_stream, router_out)`` for a ``[M, H]`` row batch.

    ``branch`` is bf16, ``stream`` is fp32, both contiguous. ``post_weight`` /
    ``pre_weight`` are the already-resolved effective weights (bf16 ``[H]``);
    ``alpha`` / ``beta`` are the residual-gate coefficients (fp32, ``[H]`` for
    channel-wise or ``[1]`` for scalar). Passing ``alpha=None`` selects the plain
    ``stream + normed_branch`` add. ``launch_config`` overrides the measured
    ``(num_threads, prefetch_weights)`` choice, for benchmarking.
    """
    assert branch.dtype == torch.bfloat16 and stream.dtype == torch.float32
    assert branch.dim() == 2 and stream.shape == branch.shape
    assert branch.is_contiguous() and stream.is_contiguous()

    m, hidden_size = branch.shape

    if output is None:
        output = torch.empty_like(branch)
    if new_stream_out is None:
        new_stream_out = torch.empty_like(stream)
    if want_router and router_out is None:
        router_out = torch.empty_like(stream)
    if not want_router:
        router_out = None

    if m == 0:
        return output, new_stream_out, router_out

    auto_cluster = cluster_size is None
    if auto_cluster:
        supports_clusters = torch.cuda.get_device_capability(branch.device)[0] >= 10
        cluster_size = (
            _cluster_size_for_shape(hidden_size, m)
            if supports_clusters and not pre_norm_bf16
            else 1
        )
        major = torch.cuda.get_device_capability(branch.device)[0]
        if major == 9:
            cluster_size = hopper_row_ctas_for_num_tokens(hidden_size, m)

    assert cluster_size is not None
    row_split = cluster_size == 1 or (auto_cluster and major == 9)
    num_threads, prefetch_weights = _cluster_launch_config(hidden_size, m, cluster_size)
    if cluster_size == 1:
        num_threads, prefetch_weights = launch_config or (
            num_threads,
            prefetch_weights,
        )
    else:
        if launch_config is not None:
            raise ValueError("launch_config only applies to cluster_size=1")
        if pre_norm_bf16 and not row_split:
            raise ValueError("cluster kernel requires FP32 pre-norm input")
    vec = _VEC
    if row_split and cluster_size > 1:
        num_threads, vec = hopper_row_split_threads(hidden_size, cluster_size)
    elif auto_cluster and launch_config is None and major == 9:
        one_cta = hopper_one_cta_config(hidden_size, m)
        if one_cta is not None and not (pair and m >= 192):
            num_threads, prefetch_weights, vec = one_cta
    # The pair's build (1 or 2) and its tensors: one-CTA launches only.
    pair = pair or ()
    if pair and not (auto_cluster and launch_config is None and cluster_size == 1):
        raise ValueError("pair needs norm_residual_pair_supported")
    module = _jit_module(
        hidden_size,
        num_threads,
        prefetch_weights,
        cluster_size,
        row_split,
        vec,
        *pair[:1],
    )
    fn = getattr(
        module,
        ("run_scale" if post_norm_is_input_scale else "run_std")
        + ("_router" if want_router else ""),
    )
    fn(
        branch,
        stream,
        output,
        new_stream_out,
        router_out,
        post_weight,
        pre_weight,
        alpha,
        beta,
        float(post_eps),
        float(pre_eps),
        bool(pre_norm_bf16),
        *pair[1:],
    )
    return output, new_stream_out, router_out


def norm_residual_pair_supported(
    branch, stream, first, second
):
    """Whether a layer's two boundaries (their ``jit_kernel_kwargs()``) can run as
    the pair: ``fused_norm_residual`` with ``pair=(1, branch, alpha, beta, rstd)``
    for the first, then ``pair=(2, ...)`` for the second, on the old stream."""
    hidden = branch.shape[-1]
    return (
        branch.dim() == 2
        and branch.shape[0] > PAIR_MIN_TOKENS
        and branch.dtype == torch.bfloat16
        and stream.dtype == torch.float32
        and stream.shape == branch.shape
        and branch.is_contiguous()
        and stream.is_contiguous()
        and first["post_weight"] is None
        and not first["post_norm_is_input_scale"]
        and all(
            gate is not None and gate.dim() == 1 and gate.numel() == hidden
            for kwargs in (first, second)
            for gate in (kwargs["alpha"], kwargs["beta"])
        )
        and branch.is_cuda
        and torch.cuda.get_device_capability(branch.device)[0] == 9
        and hopper_row_ctas_for_num_tokens(hidden, branch.shape[0]) == 1
    )
