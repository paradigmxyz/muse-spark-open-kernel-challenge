"""Multicast all-gather of bf16 column slices through the CustomAllReduceV2 push workspace.

``out[:, rank slice] = local`` (+ b) (+ c) for every rank's ``[M, N / world]``
slice: one kernel multicast-stores the slice into every peer's push workspace
and Lamport-spins the full rows together. Any TP world size; needs the plane's
multicast mapping. The column-parallel projection that produces the slices
lives in ``sglang.srt.layers.communication.muse_spark_gemm_ag``.

Unlike ``communication.gemm_ag`` (Kimi-K3), whose producer fuses the GEMV for
one fixed TP8 shape, this gathers slices an external GEMM already computed.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

from sglang.srt.environ import envs
from sglang.srt.layers.muse_spark import sm90_fast_paths as fast_paths

if TYPE_CHECKING:
    from tvm_ffi.module import Module

    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

SMALL_PROJECTION_MAX_TOKENS = 8
MAX_TOKENS = 512
_VEC = 8
# Archs that also slice the 4096 / 8192-wide projections above
# SMALL_PROJECTION_MAX_TOKENS rows; elsewhere those stay replicated GEMMs.
_WIDE_PROJECTION_CAPABILITIES = ((9, 0), (10, 3))


@functools.cache
def _wide_projection_capability() -> tuple:
    # ROCm reports gfx90a as (9, 0) too.
    if torch.version.hip is not None or not torch.cuda.is_available():
        return ()
    capability = torch.cuda.get_device_capability()
    return capability if capability in _WIDE_PROJECTION_CAPABILITIES else ()


def sm90_projection_slice() -> bool:
    """Whether this is the arch whose wide slicing is the fail-open fast path rather than stock."""
    return _wide_projection_capability() == (9, 0)


def wide_projection_supported() -> bool:
    capability = _wide_projection_capability()
    return bool(capability) and (
        capability != (9, 0) or fast_paths.enabled(fast_paths.PROJECTION_SLICE)
    )


@cache_once
def _jit_module(n: int, world_size: int) -> Module:
    args = make_cpp_args(n, world_size, is_arch_support_pdl())
    return load_jit(
        "muse_spark_all_gather",
        *args,
        cuda_files=["muse_spark/all_gather.cuh"],
        cuda_wrappers=[("run", f"MuseSparkAllGather<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


@cache_once
def _split_jit_module(a_units: int, b_units: int, world_size: int) -> Module:
    args = make_cpp_args(a_units, b_units, world_size, is_arch_support_pdl())
    return load_jit(
        "muse_spark_all_gather_split",
        *args,
        cuda_files=["muse_spark/all_gather.cuh"],
        cuda_wrappers=[("run", f"MuseSparkAllGatherSplit<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def gather_rows_per_launch(comm: CustomAllReduceV2, n: int) -> int:
    """Rows of an ``[M, n]`` BF16 gather that one launch carries: what the reserved push slot holds."""
    return min(MAX_TOKENS, comm.max_push_size // (n * 2))


def gemm_ag_supported(
    comm: Optional[CustomAllReduceV2], x: torch.Tensor, weight: torch.Tensor
) -> bool:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    if (
        not isinstance(comm, CustomAllReduceV2)
        or comm.disabled
        or not comm.has_multicast
        or comm.world_size < 2
    ):
        return False
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or x.dim() != 2:
        return False
    m, k = x.shape
    n = weight.shape[0]
    wide = comm.world_size in (4, 8) and n in (4096, 8192) and wide_projection_supported()
    # More rows than one launch carries (prefill): gemm_ag gathers them in several launches.
    any_rows = wide and sm90_projection_slice() and envs.SGLANG_MUSE_SPARK_PROJECTION_SLICE_ANY_ROWS.get()
    return (
        m >= 1
        and (m <= SMALL_PROJECTION_MAX_TOKENS or wide)
        and (m <= gather_rows_per_launch(comm, n) or any_rows)
        and weight.shape[1] == k
        and n % (comm.world_size * _VEC) == 0
        and comm.max_push_size >= n * 2
        and comm.config.num_push_blocks >= 2
        and weight.is_contiguous()
    )


def all_gather(
    comm: CustomAllReduceV2,
    local: torch.Tensor,
    out: torch.Tensor,
    b: Optional[torch.Tensor] = None,
    c: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``out[:, rank slice] = local`` gathered from every rank, (+ b) (+ c)."""
    _jit_module(out.shape[1], comm.world_size).run(
        comm.obj, local.contiguous(), b, c, out
    )
    return out


def prepare_all_gather(n: int, world_size: int) -> None:
    """Compile the plain gather of ``n`` columns at load time."""
    _jit_module(n, world_size)


def prepare_all_gather_split(a_cols: int, b_cols: int, world_size: int) -> None:
    """Compile the split gather of ``[M, a_cols]`` BF16 and ``[M, b_cols]`` FP32 full rows at load time."""
    _split_jit_module(a_cols // world_size, 2 * b_cols // world_size, world_size)


def all_gather_split_supported(
    comm: CustomAllReduceV2, num_tokens: int, a_cols: int, b_cols: int
) -> bool:
    """Whether ``all_gather_split`` can gather ``[M, a_cols]`` BF16 and ``[M, b_cols]`` FP32 full rows."""
    world = comm.world_size
    return (
        a_cols % (world * _VEC) == 0
        and b_cols % world == 0
        and (2 * b_cols // world) % _VEC == 0
        and num_tokens * (a_cols + 2 * b_cols) * 2 <= comm.max_push_size
    )


def all_gather_split(
    comm: CustomAllReduceV2, local_a: torch.Tensor, local_b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather every rank's ``[M, A / world]`` BF16 and ``[M, B / world]`` FP32 column slices in one
    launch into ``[M, A]`` BF16 and ``[M, B]`` FP32, both bit-exact by value."""
    world = comm.world_size
    m = local_a.shape[0]
    out_a = local_a.new_empty(m, local_a.shape[1] * world)
    out_b = local_b.new_empty(m, local_b.shape[1] * world)
    _split_jit_module(local_a.shape[1], 2 * local_b.shape[1], world).run(
        comm.obj, local_a.contiguous(), local_b.contiguous(), out_a, out_b
    )
    return out_a, out_b
