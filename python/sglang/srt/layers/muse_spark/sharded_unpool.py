"""Reduce and project contiguous BF16 expert partials on eight Hopper TP ranks.

For 2,049 to 16,384 rows in uncompiled inference, a plain NCCL reduce-scatter
sums every rank's contribution to each row. Ranks project their shards and
all-gather them in token order. The BF16 sum can reorder additions. The default
GEMM accumulates in FP32 and rounds once to BF16 for full and sharded inputs.

Custom FP32 reductions, NVLS and fused GEMM/all-gather use their usual paths.
Buffers are per call. Zero padding affects only rows discarded after the gather.
"""

import os

import torch
import torch.nn.functional as F

from sglang.kernels.ops.communication.muse_spark_all_gather import gemm_ag_supported
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.unquant import (
    bf16_gemm_dispatch,
    get_bf16_gemm_backend,
)
from sglang.srt.runtime_context import get_parallel


def try_sharded_unpool(proj, rows):
    """Return the projected sum of ``rows``, or None for the usual all-reduce.

    ``rows`` holds this rank's expert partials and ``proj`` is the replicated
    post-expert projection. The row floor targets batches that outgrow the
    default custom all-reduce workspace; the row cap and TP size are the ones
    measured. Tensor overrides, deterministic inference and batch-invariant
    mode retain their configured paths.
    """
    if (
        proj is None
        or torch.compiler.is_compiling()
        or type(rows) is not torch.Tensor
        or rows.ndim != 2
        or not 2048 < rows.shape[0] <= 16384
        or not rows.is_cuda
        or rows.dtype != torch.bfloat16
        or not rows.is_contiguous()
        or torch.is_grad_enabled()
        or torch._C._is_torch_function_mode_enabled()
        or torch._C._len_torch_dispatch_stack()
        or os.environ.get("NCCL_NVLS_ENABLE") != "0"
        or envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
        or is_batch_invariant_mode_enabled()
        or not get_bf16_gemm_backend().is_auto()
        or torch.cuda.get_device_capability(rows.device) != (9, 0)
    ):
        return None
    weight = proj.weight
    if (
        type(weight) not in (torch.Tensor, torch.nn.Parameter)
        or weight.dtype != rows.dtype
        or weight.device != rows.device
        or weight.ndim != 2
        or weight.shape[1] != rows.shape[1]
        or not weight.is_contiguous()
    ):
        return None
    group = get_parallel().tp_group
    if (
        group.world_size != 8
        or group.pymscclpp_comm is not None
        or group.is_symmetric_memory_enabled()
        or group._can_use_flashinfer_allreduce(rows)
        or group._resolve_outplace_all_reduce_method(rows) is not None
        or gemm_ag_supported(group.ca_comm, rows, weight)
    ):
        return None
    tokens, width = rows.shape
    shard_rows = (tokens + group.world_size - 1) // group.world_size
    padded_rows = shard_rows * group.world_size
    if padded_rows != tokens:
        rows = F.pad(rows, (0, 0, 0, padded_rows - tokens))
    reduced = rows.new_empty((shard_rows, width))
    group.reduce_scatter_tensor(reduced, rows)
    projected = bf16_gemm_dispatch(reduced, weight, None)
    gathered = projected.new_empty((padded_rows, projected.shape[1]))
    group.all_gather_into_tensor(gathered, projected.contiguous())
    return gathered[:tokens]
