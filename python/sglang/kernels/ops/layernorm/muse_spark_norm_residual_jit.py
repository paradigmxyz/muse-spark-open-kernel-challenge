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
) -> Module:
    args = make_cpp_args(
        hidden_size,
        num_threads,
        is_arch_support_pdl(),
        prefetch_weights,
        cluster_size,
    )
    return load_jit(
        "muse_spark_norm_residual",
        *args,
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
    write_stream: bool = True,
    tap_out: Optional[torch.Tensor] = None,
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
    if want_router and router_out is None:
        router_out = torch.empty_like(stream)
    if not want_router:
        router_out = None

    if m == 0:
        if write_stream and new_stream_out is None:
            new_stream_out = torch.empty_like(stream)
        return output, (new_stream_out if write_stream else stream), router_out

    auto_cluster = cluster_size is None
    if auto_cluster and launch_config is None:
        jit_ok, sm90a, pdl = _jit_caps(branch.device)
        # Before Blackwell, the row kernel needs a channel-wise gate and either
        # input-scale post-norm or unweighted post-norm with FP32 pre-norm input.
        # Anything else runs the stock kernel below.
        mod = (
            _row_norm_mod(hidden_size, m, sm90a, pdl, 2)
            if (
                jit_ok
                and alpha is not None
                and alpha.numel() == hidden_size
                and (
                    post_norm_is_input_scale
                    if post_weight is not None
                    else not pre_norm_bf16
                )
                and torch.cuda.get_device_capability(branch.device)[0] < 10
            )
            else None
        )
        if mod is not None:
            use_tap = tap_out is not None and _tap_ok(
                tap_out, m, hidden_size, branch.device
            )
            use_ws = (
                write_stream or want_router or (tap_out is not None and not use_tap)
            )
            if use_ws and new_stream_out is None:
                new_stream_out = torch.empty_like(stream)
            mod.boundary(
                branch.detach(),
                stream.detach(),
                output,
                new_stream_out if use_ws else None,
                router_out,
                tap_out if use_tap else None,
                post_weight,
                pre_weight,
                alpha,
                beta,
                float(post_eps),
                float(pre_eps),
                post_weight is not None,
                bool(pre_norm_bf16),
                # The unweighted (attention) boundary feeds the MoE router on a side
                # stream. A late PDL trigger keeps the pooler GEMM next on this stream
                # from taking the SMs first: with FP32 router input (pooler issued
                # first) or above 64 rows (one CTA per row; measured on H200).
                post_weight is None and (want_router or m > 64),
            )
            if tap_out is not None and not use_tap:
                tap_out.copy_(new_stream_out)
            return output, (new_stream_out if write_stream else stream), router_out

    if new_stream_out is None:
        new_stream_out = torch.empty_like(stream)
    if auto_cluster:
        supports_clusters = torch.cuda.get_device_capability(branch.device)[0] >= 10
        cluster_size = (
            _cluster_size_for_shape(hidden_size, m)
            if supports_clusters and not pre_norm_bf16
            else 1
        )

    assert cluster_size is not None
    num_threads, prefetch_weights = _cluster_launch_config(hidden_size, m, cluster_size)
    if cluster_size == 1:
        num_threads, prefetch_weights = launch_config or (
            num_threads,
            prefetch_weights,
        )
    else:
        if launch_config is not None:
            raise ValueError("launch_config only applies to cluster_size=1")
        if pre_norm_bf16:
            raise ValueError("cluster kernel requires FP32 pre-norm input")
    module = _jit_module(hidden_size, num_threads, prefetch_weights, cluster_size)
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
    )
    if tap_out is not None:
        tap_out.copy_(new_stream_out)
    return output, (new_stream_out if write_stream else stream), router_out


def _jit_caps(device: torch.device) -> Tuple[bool, bool, bool]:
    """Report JIT, SM90a cluster and PDL support."""
    if device.type != "cuda" or torch.version.cuda is None:
        return False, False, False
    from sglang.kernels.jit.utils import get_jit_cuda_arch
    from sglang.srt.environ import envs

    if envs.SGLANG_CRASH_ON_JIT_COMPILE.get():
        return False, False, False
    arch = get_jit_cuda_arch()
    if torch.cuda.get_device_capability(device) != (arch.major, arch.minor):
        return False, False, False
    pdl = is_arch_support_pdl()
    return True, bool(pdl and (arch.major, arch.minor, arch.suffix) == (9, 0, "a")), pdl


def _tap_ok(t: torch.Tensor, m: int, h: int, dev: torch.device) -> bool:
    """Tap stores require aligned BF16 vectors."""
    return (
        type(t) is torch.Tensor
        and t.dtype == torch.bfloat16
        and t.device == dev
        and t.dim() == 2
        and t.shape == (m, h)
        and not t.requires_grad
        and t.data_ptr() % 16 == 0
        and (
            m <= 1
            or (t.stride(1) == 1 and t.stride(0) >= h and t.stride(0) % _VEC == 0)
        )
    )


def _plain_tensor_mode(*ts: Optional[torch.Tensor]) -> bool:
    """Direct JIT calls bypass compilation, tensor dispatch and autograd."""
    return (
        not torch.compiler.is_compiling()
        and not torch._C._is_torch_function_mode_enabled()
        and torch._C._len_torch_dispatch_stack() == 0
        and not (
            torch.is_grad_enabled()
            and any(t is not None and t.requires_grad for t in ts)
        )
    )


def boundary_call(
    boundary,
    stream: torch.Tensor,
    branch: torch.Tensor,
    branch_dtype: torch.dtype,
    router_dtype: Optional[torch.dtype] = None,
    pre_norm_dtype: Optional[torch.dtype] = None,
    write_stream: bool = True,
    tap_out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Capture the updated residual in tap_out even with write_stream=False."""
    if (
        not (boundary._forward_hooks or boundary._forward_pre_hooks)
        and type(stream) is torch.Tensor
        and type(branch) is torch.Tensor
        and _plain_tensor_mode(stream, branch)
        and boundary.jit_selected()
        and branch.numel() > 0
        and boundary._triton_supported(
            stream, branch, branch_dtype, router_dtype, pre_norm_dtype
        )
    ):
        return fused_norm_residual(
            branch,
            stream,
            **boundary.jit_kernel_kwargs(branch_dtype),
            want_router=router_dtype is not None,
            pre_norm_bf16=pre_norm_dtype is torch.bfloat16,
            write_stream=write_stream,
            tap_out=tap_out,
        )
    out, new_s, router = boundary(
        stream,
        branch,
        branch_dtype=branch_dtype,
        router_dtype=router_dtype,
        pre_norm_dtype=pre_norm_dtype,
    )
    if tap_out is not None:
        tap_out.copy_(new_s)
    return out, (new_s if write_stream else stream), router


def _weight_ok(w: Optional[torch.Tensor], h: int, dev: torch.device) -> bool:
    """Weights must support aligned BF16 vector loads."""
    return w is None or (
        type(w) in (torch.Tensor, torch.nn.Parameter)
        and w.dtype == torch.bfloat16
        and w.device == dev
        and w.dim() == 1
        and w.shape[0] == h
        and w.is_contiguous()
        and w.data_ptr() % 32 == 0
    )


def rms_norm_rows(
    x: torch.Tensor, weight: Optional[torch.Tensor], h: int, eps: float
) -> Optional[torch.Tensor]:
    if not (
        type(x) is torch.Tensor
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.dim() >= 2
        and x.shape[-1] == h
        and x.numel() > 0
        and x.is_contiguous()
        and x.data_ptr() % 32 == 0
        and type(eps) is float
        and _weight_ok(weight, h, x.device)
        and _plain_tensor_mode(x, weight)
    ):
        return None
    jit_ok, sm90a, pdl = _jit_caps(x.device)
    if not jit_ok:
        return None
    x2 = x.detach() if x.dim() == 2 else x.detach().view(-1, h)
    w = weight.detach() if weight is not None else None
    m = x2.shape[0]
    mod = _row_norm_mod(h, m, sm90a, pdl, 1)
    if mod is not None:
        out = torch.empty_like(x2)
        mod.rmsnorm(x2, w, out, None, eps)
        return out if x.dim() == 2 else out.view(x.shape)
    if w is not None:
        try:
            from sglang.kernels.ops.layernorm import norm as jit_norm

            if jit_norm._is_supported_rmsnorm_hidden_size(h):
                out = torch.empty_like(x2)
                jit_norm._jit_rmsnorm_module(h, x.dtype).rmsnorm(x2, w, out, eps)
                return out if x.dim() == 2 else out.view(x.shape)
        except Exception:
            # The caller uses F.rms_norm if the weighted JIT path fails.
            return None
    return None


def stream_input_norm(
    hidden_states: torch.Tensor,
    input_norm,
    residual_dtype: torch.dtype,
    operator_dtype: torch.dtype,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNorm

    if (
        type(input_norm) is not MuseSpark1xRMSNorm
        or input_norm._forward_hooks
        or input_norm._forward_pre_hooks
        or residual_dtype != torch.float32
        or operator_dtype != torch.bfloat16
        or type(hidden_states) is not torch.Tensor
        or not hidden_states.is_cuda
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.dim() != 2
        or hidden_states.numel() == 0
        or not hidden_states.is_contiguous()
        or hidden_states.data_ptr() % 32 != 0
        or type(input_norm.eps) is not float
    ):
        return None
    m, h = hidden_states.shape
    if input_norm.hidden_size != h or h < 256 or (h & (h - 1)):
        return None
    w = input_norm._get_effective_weight()
    if not (
        _weight_ok(w, h, hidden_states.device) and _plain_tensor_mode(hidden_states, w)
    ):
        return None
    jit_ok, sm90a, pdl = _jit_caps(hidden_states.device)
    if not jit_ok:
        return None
    mod = _row_norm_mod(h, m, sm90a, pdl, 0)
    if mod is None:
        return None
    stream = torch.empty((m, h), dtype=torch.float32, device=hidden_states.device)
    out = torch.empty_like(hidden_states)
    mod.rmsnorm(
        hidden_states.detach(),
        w.detach() if w is not None else None,
        out,
        stream,
        input_norm.eps,
    )
    return stream, out


@cache_once
def _row_norm_lib(h: int, nt: int, c: int, pdl: bool, pf: bool) -> Optional[Module]:
    try:
        args = make_cpp_args(h, nt, c, pdl, pf)
        return load_jit(
            "muse_spark_rms_rows",
            *args,
            cuda_files=["muse_spark/rms_rows.cuh"],
            cuda_wrappers=[
                (f, f"rms_rows::RowNorm<{args}>::{f}") for f in ("boundary", "rmsnorm")
            ],
        )
    except Exception:
        # Norm and residual callers can fall back if this row kernel fails to build or load.
        return None


def _row_norm_mod(
    h: int, m: int, sm90a: bool, pdl: bool, norms: int
) -> Optional[Module]:
    """Select a kernel for m rows of width h (a multiple of 1024 up to 16384).

    norms is the caller's work per row and sets the launch shape: 0 RMSNorm that
    also writes the FP32 stream, 1 RMSNorm alone, 2 both norms and the residual
    add. SM90a uses eight CTAs per row if h is divisible by 8192 and m <= 64
    (m <= 4 for RMSNorm alone). Otherwise one CTA handles each row and loads its
    weights before the wait unless that costs occupancy: above 128 rows for
    both norms, from 512 rows for RMSNorm alone (measured on H200).
    """
    if h % 1024 or h > 16384:
        return None
    if sm90a and m <= (4 if norms == 1 else 64) and h % 8192 == 0:
        return _row_norm_lib(h, 128, 8, pdl, True)
    if norms == 2:
        nt, pf = 512, m <= 128
    elif m >= 512 and norms:
        nt, pf = 256, False
    else:
        nt, pf = (512 if h % 4096 == 0 else 256), True
    return _row_norm_lib(h, nt if h % (nt * _VEC) == 0 else 128, 1, pdl, pf)
