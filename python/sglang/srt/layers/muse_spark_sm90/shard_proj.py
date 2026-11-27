"""TP-sharded expert projections for Muse Spark on SM90 (pre_expert_proj 8192->4096, post_expert_proj 4096->8192).

Stock replicates both 67 MB BF16 projections on every GPU except at <= 8 tokens (post) or on SM103 (gemm_ag gate).
Here each rank multiplies by its contiguous N/world row block of the (unchanged, full) weight and the slices are
gathered: through gemm_ag's multicast push workspace up to gemm_ag.MAX_TOKENS tokens, and with an NCCL all-gather
above that (prefill chunks). For a slice shape bf16_linear tunes at verify M (<= bf16_linear.MAX_M) the slice GEMM is the
slice's own (the small-M kernel, else for the unpooler cuBLAS on the slice, as stock's gemm_ag runs it at <= 8 tokens): same
FP32 accumulation and BF16 rounding, only the split-K order differs. The pooler beyond its rows keeps a small 1/world grid
there, which leaves the side-stream router its SMs. exact=False callers run the slice's own GEMM at every other M too;
otherwise the slice GEMM replays the cublasLt algorithm chosen for the FULL shape (lt_slice.cu), so every output element is
bitwise the replicated GEMM's.
"""

from __future__ import annotations

import os
import threading

import torch
import torch.nn.functional as F

from sglang.srt.layers.muse_spark_sm90 import dense_enabled

_DIR = os.path.dirname(os.path.abspath(__file__))
_EXT = []
_LOCK = threading.Lock()
_WS = {}
_WS_BYTES = 32 << 20  # cublasLt workspace for the slice GEMMs (the heuristic is queried with the same limit)


def _ext():
    if not _EXT:
        with _LOCK:
            if not _EXT:
                from torch.utils.cpp_extension import load_inline

                with open(os.path.join(_DIR, "lt_slice.cu")) as f:
                    src = f.read()
                _EXT.append(load_inline(
                    "muse_lt_slice",
                    cpp_sources="", cuda_sources=src, extra_ldflags=["-lcublasLt"], verbose=False))
    return _EXT[0]


def prepare(device) -> None:
    """Build the extension and allocate the slice-GEMM workspace before CUDA-graph capture."""
    key = str(torch.device(device))
    if key not in _WS:
        _WS[key] = torch.empty(_WS_BYTES, dtype=torch.uint8, device=device)
    _ext()


def slice_mm(x: torch.Tensor, weight: torch.Tensor, rank: int, world: int, exact: bool = True) -> torch.Tensor:
    """This rank's [M, N/world] columns of x @ weight.T: the slice's own GEMM at verify M (lt_slice idles most SMs on a
    1/world slice) or with exact=False (same error vs FP32), else bitwise equal to the replicated GEMM's columns."""
    from sglang.srt.layers.muse_spark_sm90 import bf16_linear

    n = weight.shape[0]
    nl = n // world
    w = weight[rank * nl:(rank + 1) * nl]
    layer = bf16_linear.LAYERS.get((w.shape[0], w.shape[1]))
    if x.shape[0] <= bf16_linear.MAX_M and layer is not None:
        out = bf16_linear.maybe_linear(x, w)
        return out if out is not None else F.linear(x, w)
    if not exact:
        return F.linear(x, w)
    out = torch.empty((x.shape[0], nl), dtype=x.dtype, device=x.device)
    ws = _WS.get(str(x.device))
    if ws is not None and _ext().lt_slice_mm(x, w, out, n, ws):
        return out
    return F.linear(x, w)


def gemm_ag_ok(comm, x: torch.Tensor, weight: torch.Tensor) -> bool:
    """gemm_ag_supported without its SM103 gate (H200 has the same multicast push plane)."""
    from sglang.kernels.ops.communication.muse_spark_all_gather import _VEC, MAX_TOKENS
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import CustomAllReduceV2

    if not isinstance(comm, CustomAllReduceV2) or comm.disabled or not comm.has_multicast or comm.world_size not in (4, 8):
        return False
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or x.dim() != 2:
        return False
    m, k = x.shape
    n = weight.shape[0]
    return (1 <= m <= MAX_TOKENS and n in (4096, 8192) and weight.shape[1] == k and n % (comm.world_size * _VEC) == 0
            and m * n * 2 <= comm.max_push_size and comm.config.num_push_blocks >= 2 and weight.is_contiguous())


def shard_gather(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """x @ weight.T with the weight's rows split across the TP group, then an all-gather of the column slices."""
    from sglang.srt.distributed import get_tp_group

    tp = get_tp_group()
    local = slice_mm(x.contiguous(), weight, tp.rank_in_group, tp.world_size)
    return tp.all_gather(local, dim=-1)


def pooler_router(comm, x: torch.Tensor, weight: torch.Tensor, router_split: torch.Tensor):
    """This rank's pooler slice and the router's split-BF16 logits halves in one launch (bf16_linear.pooler_router), for the
    sharded pooler path (gemm_ag_ok), or None."""
    if not dense_enabled() or x.dim() != 2 or not x.is_cuda or not gemm_ag_ok(comm, x, weight):
        return None
    from sglang.srt.layers.muse_spark_sm90 import bf16_linear

    nl = weight.shape[0] // comm.world_size
    return bf16_linear.pooler_router(x, weight[comm.rank * nl:(comm.rank + 1) * nl], router_split)


def project(comm, x: torch.Tensor, weight: torch.Tensor, exact: bool = True, local=None):
    """The sharded projection, or None when the stock path should run. local: this rank's slice, already computed."""
    if not dense_enabled() or x.dim() != 2 or x.shape[0] == 0 or not x.is_cuda or torch.compiler.is_compiling():
        return None
    from sglang.srt.distributed import get_tp_group

    tp = get_tp_group()
    if tp.world_size not in (4, 8) or weight.shape[0] % tp.world_size:
        return None
    if gemm_ag_ok(comm, x, weight):
        from sglang.kernels.ops.communication.muse_spark_all_gather import all_gather

        if local is None:
            local = slice_mm(x.contiguous(), weight, comm.rank, comm.world_size, exact)
        out = torch.empty(x.shape[0], weight.shape[0], dtype=x.dtype, device=x.device)
        return all_gather(comm, local, out)
    from sglang.kernels.ops.communication.muse_spark_all_gather import MAX_TOKENS

    if x.shape[0] > MAX_TOKENS:
        return shard_gather(x, weight)
    return None


__all__ = ["gemm_ag_ok", "pooler_router", "prepare", "project", "shard_gather", "slice_mm"]
