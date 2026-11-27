"""Muse Spark on Hopper TP8: in-place all-reduce of o_proj / MoE outputs at decode, verify and short-prefill sizes (producer writes into a multicast-bound buffer, the NVLS pull reduces it in place)."""

from __future__ import annotations

import logging
from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_exec, get_forward

logger = logging.getLogger(__name__)

MAX_ROWS = 1024
O_PROJ = "muse_o_proj"
MOE_OUT = "muse_moe_out"

_comm = None
_obj = None
_group_name = None


def setup(widths: dict[str, int]) -> None:
    global _comm, _obj, _group_name
    if _comm is not None or not envs.SGLANG_OPT_MUSE_INPLACE_AR.get():
        return
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        return
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import CustomAllReduceV2
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    group = parallel.tp_group
    comm = group.ca_comm
    if (parallel.tp_size != 8 or parallel.attn_tp_size != parallel.tp_size or not isinstance(comm, CustomAllReduceV2) or comm.disabled or not comm.has_multicast
        or group.pymscclpp_comm is not None or group._fi_workspace_hint is not None or get_exec().comm.enable_symm_mem
        or get_exec().moe.moe_a2a_backend != "none"
    ):
        logger.warning("Muse in-place all-reduce unavailable: needs TP8 on SM90 with a multicast custom all-reduce")
        return
    from sglang.kernels.ops.communication import all_reduce_residual
    from sglang.srt.layers.communication import k3_ar_fusion

    all_reduce_residual.register_comm(comm.obj)
    name_of_group = group.cpu_group.group_name
    for name, width in widths.items():
        k3_ar_fusion.symm_buffer(name, 1, width, torch.bfloat16, group_name=name_of_group, max_rows=MAX_ROWS)
    _comm, _obj, _group_name = comm, comm.obj, name_of_group
    logger.info("Muse in-place all-reduce on: %s, %d rows", widths, MAX_ROWS)


def buffer(name: str, *, rows: int, width: int, forward_mode) -> Optional[torch.Tensor]:
    if _comm is None or forward_mode is None or not 0 < rows <= MAX_ROWS:
        return None
    if not (forward_mode.is_decode() or forward_mode.is_extend()) or get_forward().sp_active:
        return None
    if _comm.obj is not _obj or not _comm.uses_multicast(rows * width * 2):
        return None
    from sglang.srt.layers.communication import k3_ar_fusion

    return k3_ar_fusion.symm_buffer(name, rows, width, torch.bfloat16, group_name=_group_name)


def all_reduce(x: torch.Tensor) -> torch.Tensor:
    from sglang.kernels.ops.communication import all_reduce_residual
    from sglang.srt.layers.communication import k3_ar_fusion

    n = x.numel() * x.element_size()
    return all_reduce_residual.all_reduce_pull_res(_comm.world_size, x, None, input_mc_ptr=k3_ar_fusion.get_mc_ptr(x), num_blocks=16 if n > 4 * 1024 * 1024 else None, unroll=None)
