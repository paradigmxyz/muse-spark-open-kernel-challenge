"""Run qualified rank-sliced projections with fallbacks."""

import logging

import torch
import torch.distributed as dist

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.gemm.decode_projection import _split_known, decode_dense_slice
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.environ import envs
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)
POOLER_MAX_ROWS = 112
POOLER_MIN_ROWS = 2
UNPOOLER_MAX_ROWS = 96
_logged = set()
_fallback_logged = set()


def _fallback_once(reason):
    if reason not in _fallback_logged:
        logger.info(
            "Dedicated projection output slices not selected: %s; retaining the existing projection gate",
            reason,
        )
        _fallback_logged.add(reason)


@cache_once
def _gather_module(n, graph):
    header = (
        "projection_graph_gather.cuh" if graph else "projection_lossless_gather.cuh"
    )
    wrapper = f"GraphGather<{n},8>::run" if graph else f"LosslessGather<{n},8>::run"
    return load_jit(
        "projection_slice_gather",
        n,
        graph,
        cuda_files=["distributed/" + header],
        cuda_wrappers=[("run", wrapper)],
    )


def log_projection_qualification():
    group = get_parallel().tp_group
    decisions = getattr(group, "_projection_slice_decisions", {})
    if not decisions or getattr(group, "_projection_slice_summary_logged", False):
        return
    group._projection_slice_summary_logged = True
    if group.rank_in_group == 0:
        counts = [
            sum(
                ready and key[1] == n and key[3] == graph
                for key, ready in decisions.items()
            )
            for n in (4096, 8192)
            for graph in (False, True)
        ]
        logger.info(
            "Projection slice TP qualification complete: pooler eager=%d graph=%d; "
            "unpooler eager=%d graph=%d; cached=%d",
            *counts,
            len(decisions),
        )


def prebuild_gather_modules() -> None:
    for n in 4096, 8192:
        _gather_module(n, False)
        _gather_module(n, True)


def _local_eligible(comm, x, weight):
    return (
        envs.SGLANG_ENABLE_MUSE_SPARK_DECODE_PROJECTION_KERNEL.get()
        and isinstance(comm, CustomAllReduceV2)
        and not comm.disabled
        and comm.world_size == 8
        and comm.has_multicast
        and comm.max_push_size >= 8 * 1024 * 1024
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == x.dtype
        and weight.device == x.device
        and x.is_contiguous()
        and weight.is_contiguous()
        and not x.requires_grad
        and not weight.requires_grad
        and x.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
        and _split_known(x.device.index)
    )


def sliced_projection(comm, x, weight):
    if torch.compiler.is_compiling() or x.dim() != 2 or weight.dim() != 2:
        return None
    n, k = weight.shape
    m = x.shape[0]
    if x.shape[1] != k:
        return None
    if (n, k) == (4096, 8192):
        if not POOLER_MIN_ROWS <= m <= POOLER_MAX_ROWS:
            return None
    elif (n, k) == (8192, 4096):
        if not 8 < m <= UNPOOLER_MAX_ROWS:
            return None
    else:
        return None
    group = get_parallel().tp_group
    if group.world_size != 8:
        _fallback_once("requires TP8 for the measured output-slice plans")
        return None
    capturing = torch.cuda.is_current_stream_capturing()
    graph = capturing and not is_in_tc_piecewise_cuda_graph()
    decisions = getattr(group, "_projection_slice_decisions", None)
    if decisions is None:
        decisions = {}
        group._projection_slice_decisions = decisions
    key = m, n, k, graph
    if key in decisions and not decisions[key]:
        return None
    if key not in decisions and capturing:
        _fallback_once("capture key was not qualified during warm-up")
        return None
    eligible = _local_eligible(comm, x, weight)
    local = None
    if eligible:
        local = decode_dense_slice(x, weight, comm.rank, comm.world_size)
    available = local is not None
    graph_available = available and comm.pull_enabled and comm._is_graph_mode_supported
    if key not in decisions:
        ready = torch.tensor(
            [available, graph_available], dtype=torch.int32, device="cpu"
        )
        dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=group.cpu_group)
        eager_ready, graph_ready = map(bool, ready.tolist())
        decisions[m, n, k, False] = eager_ready
        decisions[m, n, k, True] = graph_ready
        if not eager_ready or not graph_ready:
            logger.info(
                "Projection slice TP agreement: rows=%d N=%d K=%d eager=%s graph=%s",
                m,
                n,
                k,
                eager_ready,
                graph_ready,
            )
        if not decisions[key]:
            return None
    # A rank that cannot run an agreed plan must raise: taking another path would leave its peers waiting.
    if not available or (graph and not (graph_available and comm._can_use_graph())):
        raise RuntimeError(
            f"Previously agreed projection slice plan is unavailable on this rank: {key}"
        )
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    _gather_module(n, False)
    _gather_module(n, True)
    if graph:
        table = comm._allocate_graph_row(local, local.numel() * local.element_size())
        _gather_module(n, True).run(comm.obj, table, out)
    else:
        _gather_module(n, False).run(comm.obj, local, out)
    log_key = n, k, graph, m <= 8
    if log_key not in _logged:
        logger.info(
            "Hopper TP8 dedicated output slice active: N=%d K=%d limit=%d graph=%s rows=%d",
            n,
            k,
            POOLER_MAX_ROWS if n == 4096 else UNPOOLER_MAX_ROWS,
            graph,
            m,
        )
        _logged.add(log_key)
    return out
