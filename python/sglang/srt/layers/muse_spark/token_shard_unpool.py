"""Shard replicated BF16 rows for the MoE pooler and unpooler.

The pooler maps hidden rows to expert width before the all-reduce. The unpooler
maps them back afterward. Each output depends on one row, so eight TP ranks can
use the replicated GEMM's products and FP32 sums on disjoint contiguous shards.
Large batches amortize the all-gather that returns every row in token order to
every rank. Other inputs use the regular projection.
"""

from __future__ import annotations

import torch

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.layers.quantization.unquant import (
    bf16_gemm_dispatch,
    get_bf16_gemm_backend,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_cpu
from sglang.srt.utils.custom_op import (
    _PLAIN_TENSORS,
    _call_directly_in_eager,
    _dispatch_modes,
    _function_modes,
    _grad_enabled,
    _is_compiling,
    _profiling,
)

_is_cpu = is_cpu()

# Prefill graph buckets in multiples of 128 split evenly over eight TP ranks.
# Use the tested TP size and range above the 16 MiB custom all-reduce limit
# (2,048 rows at 4,096 BF16 columns).
TOKEN_SHARD_MIN_TOKENS = 2176
TOKEN_SHARD_MAX_TOKENS = 16384
TOKEN_SHARD_TOKEN_MULTIPLE = 128
TOKEN_SHARD_WORLD_SIZE = 8


def unpools_on_token_shards(post_expert_proj, output: torch.Tensor) -> bool:
    """The all-reduce gives every rank identical input rows for unpooling."""
    weight = None if post_expert_proj is None else post_expert_proj.weight
    return _shards_rows(weight, output)


def pools_on_token_shards(
    pre_expert_proj, hidden_states: torch.Tensor, sp_active: bool
) -> bool:
    """Pooling requires replicated inputs across TP. Attention DP, CP and sequence
    parallelism can give ranks different rows.
    """
    if sp_active or get_parallel().attn_tp_size != get_parallel().tp_group.world_size:
        return False
    weight = None if pre_expert_proj is None else pre_expert_proj.weight
    return _shards_rows(weight, hidden_states)


def _shards_rows(weight, rows: torch.Tensor) -> bool:
    """Require direct eager GEMM on plain 2-D BF16 rows outside batch-invariant mode."""
    if _is_compiling():
        return False
    group = get_parallel().tp_group
    if (
        _is_cpu
        or weight is None
        or rows.dim() != 2
        or rows.dtype != torch.bfloat16
        or rows.shape[0] < TOKEN_SHARD_MIN_TOKENS
        or rows.shape[0] > TOKEN_SHARD_MAX_TOKENS
        or rows.shape[0] % TOKEN_SHARD_TOKEN_MULTIPLE != 0
        or group.world_size != TOKEN_SHARD_WORLD_SIZE
    ):
        return False
    # Tested with torch.distributed in eager mode and PyNccl during capture.
    # MSCCL++ and symmetric memory route the gather elsewhere.
    if (
        group.pymscclpp_comm is not None and not group.pymscclpp_comm.disabled
    ) or group.is_symmetric_memory_enabled():
        return False
    if (
        _dispatch_modes()
        or _function_modes()
        or _profiling()
        or _grad_enabled()
        or is_batch_invariant_mode_enabled()
        or type(rows) not in _PLAIN_TENSORS
        or type(weight) not in _PLAIN_TENSORS
        or not _gemm_called_directly()
    ):
        return False
    # A shard must take the whole batch's kernel: auto dispatch uses cuBLAS for
    # both (GEMV, CuTe DSL and split-K depend on row count), and a 256-byte stride
    # multiple aligns each shard like the whole.
    return (
        get_bf16_gemm_backend().is_auto()
        and rows.stride(0) * rows.element_size() % 256 == 0
    )


def _gemm_called_directly() -> bool:
    """Whether bf16_gemm_dispatch is the direct eager wrapper. API logging or a
    prior registration of the name binds another one at import."""
    ask = _call_directly_in_eager(lambda *a, **k: True, lambda *a, **k: False)
    return getattr(bf16_gemm_dispatch, "__code__", None) is ask.__code__


def pool(pre_expert_proj, hidden_states: torch.Tensor, sp_active: bool) -> torch.Tensor:
    """Return pooled rows on every TP rank."""
    if pools_on_token_shards(pre_expert_proj, hidden_states, sp_active):
        return pool_token_shards(pre_expert_proj, hidden_states)
    return bf16_gemm_dispatch(hidden_states, pre_expert_proj.weight, None)


def pool_token_shards(pre_expert_proj, hidden_states: torch.Tensor) -> torch.Tensor:
    """Pool rows accepted by pools_on_token_shards."""
    return _gemm_token_shards(hidden_states, pre_expert_proj.weight)


def unpool_token_shards(post_expert_proj, output: torch.Tensor) -> torch.Tensor:
    """Unpool reduced rows accepted by unpools_on_token_shards."""
    return _gemm_token_shards(output, post_expert_proj.weight)


def _gemm_token_shards(rows: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Run the GEMM on this rank's contiguous shard and all-gather the shards in
    token order. Nothing is kept between calls."""
    group = get_parallel().tp_group
    world_size, rank = group.world_size, group.rank_in_group
    num_tokens = rows.shape[0]
    shard_rows = num_tokens // world_size
    start = rank * shard_rows
    part = bf16_gemm_dispatch(rows[start : start + shard_rows], weight, None)
    gathered = part.new_empty((num_tokens, part.shape[1]))
    group.all_gather_into_tensor(gathered, part.contiguous())
    return gathered
