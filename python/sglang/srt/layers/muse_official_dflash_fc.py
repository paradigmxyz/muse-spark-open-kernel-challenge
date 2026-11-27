# Copyright 2026. Apache-2.0; see SGLang LICENSE.
"""Match stock context-FC reduction while computing contiguous output rows."""
import ctypes as ct
import torch
import torch.nn.functional as F
from sglang.srt.runtime_context import get_parallel
from sglang.srt.layers.muse_official_projection import (
    _LtLibrary, _LtHeuristic, _LtAlgo, P, I, Z,
)


class State:
    def __init__(self,device):
        self.device=device
        self.plans={}
        self.library=None
        props=torch.cuda.get_device_properties(device)
        if (props.major,props.minor)!=(9,0) or 'H200' not in props.name:
            return
        library=_LtLibrary()
        if library.version!=130101:
            return
        library.lib.cublasLtMatmulAlgoConfigGetAttribute.argtypes=[ct.POINTER(_LtAlgo),I,P,Z,ct.POINTER(Z)]
        library.lib.cublasLtMatmulAlgoConfigGetAttribute.restype=I
        self.library=library

    def plan(self,m):
        if m in self.plans:return self.plans[m]
        if self.library is None or torch.cuda.is_current_stream_capturing():return None
        library=self.library
        full=library.operation(m,8192,40960,max_workspace=32*1024*1024)
        narrow=library.operation(m,1024,40960,max_workspace=32*1024*1024)
        plan=None;best=-1.
        if full.algorithms and narrow.algorithms:
            index=6 if m>=192 else 3 if m>=96 else 0
            indices=[min(index,len(narrow.algorithms)-1)] if m<=256 else range(min(8,len(narrow.algorithms)))
            for index in indices:
                result=_LtHeuristic.from_buffer_copy(narrow.algorithms[index])
                ok=True
                for attr in [2,3]:
                    value=ct.c_uint32();written=Z()
                    rc=library.lib.cublasLtMatmulAlgoConfigGetAttribute(ct.byref(full.algorithms[0].algo),attr,ct.byref(value),4,ct.byref(written))
                    if rc:ok=False;break
                    rc=library.lib.cublasLtMatmulAlgoConfigSetAttribute(ct.byref(result.algo),attr,ct.byref(value),4)
                    if rc:ok=False;break
                if ok:
                    checked=_LtHeuristic.from_buffer_copy(result)
                    rc=library.lib.cublasLtMatmulAlgoCheck(library.handle,narrow.desc,*narrow.layouts,ct.byref(result.algo),ct.byref(checked))
                    if not rc and checked.state==0 and checked.workspaceSize<=8*1024*1024:
                        score=1. if m<=256 else min(checked.wavesCount,1.)
                        if score>best:best=score;plan=checked
            if plan is not None:narrow.algorithms=[plan];plan=narrow
        self.plans[m]=plan
        return plan


def partial_rows(layer,x,rank):
    state=getattr(layer,'_dflash_fc_tactic_state',None)
    if state is None or state.device!=x.device:
        if torch.cuda.is_current_stream_capturing():
            state=None
        else:
            try:state=State(x.device)
            except (OSError,RuntimeError):state=None
            layer._dflash_fc_tactic_state=state
    try:plan=None if state is None else state.plan(x.shape[0])
    except RuntimeError:
        state.plans[x.shape[0]]=None
        plan=None
    if plan is not None:
        # Scratch is allocated inside this call, including inside graph capture.
        # It carries no weight/request cache and follows the active CUDA stream.
        return plan.run(x,layer.weight.narrow(0,rank*1024,1024))
    # Readiness/version support may differ locally; callers still issue one
    # gather with the same contiguous shape on every admitted TP rank.
    full=F.linear(x,layer.weight)
    return full[:,rank*1024:(rank+1)*1024].contiguous()


def try_project(layer, x):
    # Admission uses common released-model, input-shape and TP metadata.
    # Once admitted, every rank always gathers one identically shaped tensor.
    if (
        type(layer) is not torch.nn.Linear
        or layer.bias is not None
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or x.ndim != 2
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.shape[1] != 40960
        or not 1 <= x.shape[0] <= 16384
        or tuple(layer.weight.shape) != (8192, 40960)
    ):
        return None
    # The worker enters draft_tp_context here: with attention-DP enabled,
    # this is the replica's attention-TP group, not the deployment-wide group.
    # Admission must not depend on rank-local plan/hardware readiness: every
    # member gathers, including members using full FC followed by a row slice.
    group = getattr(get_parallel(), "tp_group", None)
    if group is None or group.world_size != 8:
        return None
    compatible = (
        torch.cuda.current_device() == x.device.index
        and layer.weight.dtype == x.dtype
        and layer.weight.device == x.device
        and layer.weight.is_contiguous()
        and x.is_contiguous()
        and layer.weight.data_ptr() % 256 == 0
        and x.data_ptr() % 256 == 0
    )
    if compatible:
        local = partial_rows(layer, x, group.rank_in_group)
    else:
        full = F.linear(x, layer.weight)
        local = full[:, group.rank_in_group * 1024:(group.rank_in_group + 1) * 1024].contiguous()
    return group.all_gather(local, dim=-1)
