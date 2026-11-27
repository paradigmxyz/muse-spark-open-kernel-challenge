"""Multicast all-gather fused with the FFN norm-residual boundary."""

from __future__ import annotations

import logging
import weakref
from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.ops.communication.muse_spark_all_gather import MAX_TOKENS
from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import (
    norm_residual_launch_config,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

logger = logging.getLogger(__name__)

_VEC = 8
# communicator -> {(hidden size, boundary flavour): {launch config: most rows}}; weak keys,
# so a communicator retired by a TP group rebuild is freed with its workspaces.
_row_limits: weakref.WeakKeyDictionary[
    CustomAllReduceV2, dict[tuple, dict[tuple[int, int, bool], int]]
] = weakref.WeakKeyDictionary()


@cache_once
def _supports_clusters() -> bool:
    # Clusters, DSMEM and multicast exist from SM90; prepare_all_gather_norm_residual
    # checks which launch configs this device can run.
    return torch.cuda.get_device_capability()[0] >= 9


@cache_once
def _exact_pre_norm() -> bool:
    # Below SM100 the unfused path is the row kernel, which squares the updated stream
    # for the pre-norm; the cluster kernel then does the same, so the two agree up to
    # the order of the FP32 sums. SM100 keeps the one-pass moments.
    return torch.cuda.get_device_capability()[0] < 10


@cache_once
def _jit_module(
    hidden_size: int,
    world_size: int,
    config: tuple[int, int, bool],
    post_norm_is_input_scale: bool,
    has_post_weight: bool,
    has_gate: bool,
) -> Module:
    cluster_size, num_threads, prefetch_weights = config
    args = make_cpp_args(
        hidden_size,
        world_size,
        num_threads,
        cluster_size,
        is_arch_support_pdl(),
        post_norm_is_input_scale,
        prefetch_weights,
        has_post_weight,
        has_gate,
        _exact_pre_norm(),
    )
    return load_jit(
        "muse_spark_all_gather_norm_residual",
        *args,
        cuda_files=["muse_spark/all_gather_norm_residual.cuh"],
        cuda_wrappers=[
            ("run", f"MuseSparkAllGatherNormResidual<{args}>::run"),
            ("max_resident", f"MuseSparkAllGatherNormResidual<{args}>::max_resident"),
        ],
        extra_cuda_cflags=["-O3"],
    )


def _launch_config(
    comm: Optional[CustomAllReduceV2], num_tokens: int, hidden_size: int
) -> Optional[tuple[int, int, bool]]:
    """The shape policy's launch config if ``comm`` can carry these rows, else None."""
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    if (
        not isinstance(comm, CustomAllReduceV2)
        or comm.disabled
        or not comm.has_multicast
        or comm.world_size < 2
        or num_tokens <= 0
        or hidden_size % (comm.world_size * _VEC)
        or num_tokens * hidden_size * 2 > comm.max_push_size
        or comm.config.num_push_blocks < 2
        or not _supports_clusters()
    ):
        return None
    try:
        config = norm_residual_launch_config(
            hidden_size=hidden_size, num_tokens=num_tokens
        )
    except RuntimeError:
        return None
    if config[0] > 1 and num_tokens * config[0] > comm.config.num_push_blocks:
        return None
    return config


def prepare_all_gather_norm_residual(
    comm: Optional[CustomAllReduceV2],
    hidden_size: int,
    cpu_group: torch.distributed.ProcessGroup,
    *,
    post_norm_is_input_scale: bool,
    has_post_weight: bool,
    has_gate: bool,
) -> dict[tuple[int, int, bool], int]:
    """Build each launch config the op can use; return the most rows each may take.

    Every rank of ``cpu_group`` calls this once per boundary flavour, in the same order,
    before any forward. The limits are MIN-reduced over a list that depends only on the
    hidden size, so all ranks fuse the same row counts. A config that fails to build, or
    whose clusters (or blocks) the device cannot keep resident for its rows, gets 0.
    """
    # Without a communicator nothing fuses; ca_comm is None on every rank or on none.
    if comm is None:
        return {}
    per_comm = _row_limits.setdefault(comm, {})
    key = (hidden_size, post_norm_is_input_scale, has_post_weight, has_gate)
    if key in per_comm:
        return per_comm[key]
    rows_by_config: dict[tuple[int, int, bool], int] = {}
    # gemm_ag never defers more than MAX_TOKENS rows to this op (gemm_ag_supported).
    for num_tokens in range(1, MAX_TOKENS + 1):
        try:
            config = norm_residual_launch_config(
                hidden_size=hidden_size, num_tokens=num_tokens
            )
        except RuntimeError:
            continue
        rows_by_config.setdefault(config, 0)
        if _launch_config(comm, num_tokens, hidden_size) == config:
            # the largest row count that uses this config and that this rank can carry
            rows_by_config[config] = num_tokens
    limits = [
        _resident_rows(
            comm,
            hidden_size,
            config,
            rows,
            (post_norm_is_input_scale, has_post_weight, has_gate),
        )
        for config, rows in rows_by_config.items()
    ]
    agreed = torch.tensor(limits or [0], dtype=torch.int64)
    torch.distributed.all_reduce(
        agreed, op=torch.distributed.ReduceOp.MIN, group=cpu_group
    )
    per_comm[key] = dict(zip(rows_by_config, agreed.tolist()))
    return per_comm[key]


def row_limits_summary(comm: Optional[CustomAllReduceV2]) -> str:
    """The most rows the fused op takes for ``comm`` as prepared, for the routed-experts log line; reads state only."""
    per_comm = _row_limits.get(comm) if comm is not None else None
    rows = max(
        (max(limits.values(), default=0) for limits in (per_comm or {}).values()),
        default=0,
    )
    return f"AG + norm-residual up to {rows} rows" if rows else "AG + norm-residual off"


def _resident_rows(
    comm: Optional[CustomAllReduceV2],
    hidden_size: int,
    config: tuple[int, int, bool],
    rows: int,
    flags: tuple[bool, bool, bool],
) -> int:
    """Rows up to ``rows`` this device can run with ``config`` (0: none)."""
    if rows == 0:
        return 0
    try:
        module = _jit_module(hidden_size, comm.world_size, config, *flags)
        resident = int(module.max_resident())
    except Exception:  # any JIT build, load or probe failure keeps the unfused path
        logger.warning("AG + norm-residual %s unavailable", config, exc_info=True)
        return 0
    if config[0] > 1:
        return min(rows, resident)  # one cluster per row
    return rows if resident >= min(rows, comm.config.num_push_blocks) else 0


def all_gather_norm_residual_supported(
    comm: Optional[CustomAllReduceV2],
    num_tokens: int,
    hidden_size: int,
    row_limits: Optional[dict[tuple[int, int, bool], int]],
) -> bool:
    """Whether the fused op runs these rows.

    ``row_limits`` comes from prepare_all_gather_norm_residual; None means never.
    """
    if row_limits is None:
        return False
    config = _launch_config(comm, num_tokens, hidden_size)
    return config is not None and num_tokens <= row_limits.get(config, 0)


def all_gather_norm_residual(
    comm: CustomAllReduceV2,
    local: torch.Tensor,
    stream: torch.Tensor,
    post_eps: float,
    pre_eps: float,
    *,
    post_norm_is_input_scale: bool = False,
    post_weight: Optional[torch.Tensor] = None,
    pre_weight: Optional[torch.Tensor] = None,
    alpha: Optional[torch.Tensor] = None,
    beta: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return BF16 normalized output and FP32 residual for the gathered branch."""
    num_tokens, hidden_size = stream.shape
    config = norm_residual_launch_config(hidden_size=hidden_size, num_tokens=num_tokens)
    output = torch.empty(
        num_tokens, hidden_size, dtype=torch.bfloat16, device=stream.device
    )
    new_stream = torch.empty_like(stream)

    module = _jit_module(
        hidden_size,
        comm.world_size,
        config,
        post_norm_is_input_scale,
        post_weight is not None,
        alpha is not None,
    )
    module.run(
        comm.obj,
        local.contiguous(),
        stream,
        output,
        new_stream,
        post_weight,
        pre_weight,
        alpha,
        beta,
        post_eps,
        pre_eps,
    )
    return output, new_stream
