"""Sequence-parallel prefill on Hopper (SM90) on stock's SP flow over NCCL: large EXTEND forwards split their rows
across the TP ranks."""

import torch

from sglang.srt.layers import layernorm_sp as lsp
from sglang.srt.layers.muse_spark.muse_spark_hopper import (
    hopper_enabled,
    hopper_sp_drafter,
    hopper_unsupported,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_forward, get_parallel

HOPPER_SP_MIN_ROWS = 256
# Bytes per row of the narrowest tensor SP reduces (the BF16 expert output, 4096 wide).
HOPPER_SP_ROW_BYTES = 4096 * 2
_SP = {"on": None, "custom_bytes": 0}


def hopper_sp_on():
    return bool(_SP["on"])


def hopper_sp_gate():
    if _SP["on"] is None:
        why = hopper_unsupported() or ("one rank" if get_parallel().tp_size < 2 else "")
        why = why or ("stock's SP flag is on" if lsp.layernorm_sp_enabled() else "")
        _SP["on"] = hopper_enabled("SP", why)
        if _SP["on"]:
            lsp._HAS_TORCH_SYMM_MEM_FUSED = False
            comm = get_parallel().tp_group.ca_comm
            if comm is not None and not comm.disabled:
                _SP["custom_bytes"] = comm.max_size
    return _SP["on"]


def hopper_sp_runs(fb, x):
    p = get_parallel()
    on = (
        hopper_sp_gate()
        and fb.forward_mode == ForwardMode.EXTEND
        and x.shape[0] >= HOPPER_SP_MIN_ROWS * p.tp_size
        # Only where stock's own all-reduce is NCCL on BF16, as the reduce-scatter here is: below this size
        # stock's custom all-reduce accumulates in FP32.
        and x.shape[0] * HOPPER_SP_ROW_BYTES > _SP["custom_bytes"]
    )
    return on


def _ag(t):
    g = get_parallel().tp_group
    out = t.new_empty((t.shape[0] * g.world_size, *t.shape[1:]))
    g.all_gather_into_tensor(out, t.contiguous())
    return out


def hopper_sp_moe(x, scores, ids):
    if (scores.dtype, ids.dtype) != (torch.float32, torch.int32):
        raise RuntimeError(f"Muse Spark Hopper SP: routes {scores.dtype} / {ids.dtype}")
    r = _ag(torch.cat((scores.view(torch.int32), ids), 1))
    k = ids.shape[1]
    return _ag(x), r[:, :k].contiguous().view(torch.float32), r[:, k:].contiguous()


def hopper_sp_reduce(x):
    g = get_parallel().tp_group
    out = x.new_empty((x.shape[0] // g.world_size, *x.shape[1:]))
    g.reduce_scatter_tensor(out, x.contiguous())
    return out


def hopper_sp_exit(h, aux):
    get_forward().set("sp_active", False)
    n = lsp.sp_num_tokens()
    dm = hopper_sp_drafter()
    if dm is not None and aux:
        # SPf: the DFlash context projection on this rank's rows; only its output is gathered
        aux = [dm.project_target_hidden(torch.cat(aux, 1))]
    return lsp.sp_exit_gather(h, n), [lsp.sp_exit_gather(a, n) for a in aux]
