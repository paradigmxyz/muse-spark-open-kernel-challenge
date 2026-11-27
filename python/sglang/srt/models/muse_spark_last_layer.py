"""Muse Spark extends: the last decoder layer past its K/V on the read rows only.

Only the logits read its output (DFLASH taps stop below it). Every row's K/V is
stored; the rest runs on the read rows via the non-SP path, in an eager break of
the prefill CUDA graph since the rows depend on the live batch.
"""

from __future__ import annotations

import bisect
import itertools
import logging
from typing import TYPE_CHECKING, List, Optional, Sequence

import msgspec
import torch

from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    get_tc_piecewise_forward_context,
)
from sglang.srt.runtime_context import get_exec, get_forward, get_parallel
from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer
from sglang.srt.utils.common import async_h2d

if TYPE_CHECKING:
    from sglang.srt.models.muse_spark import MuseSpark1xModel

logger = logging.getLogger(__name__)


class ReadRows(msgspec.Struct, frozen=True):
    """Final normed hidden states at the read rows, replicated across TP ranks."""

    hidden: torch.Tensor
    # [num_read_rows] int64 index into the forward's token rows.
    index: torch.Tensor


def read_row_counts(
    model: MuseSpark1xModel, forward_batch: ForwardBatch
) -> Optional[List[int]]:
    if forward_batch.forward_mode not in (ForwardMode.EXTEND, ForwardMode.MIXED):
        return None
    capture = forward_batch.capture_hidden_mode
    # A FULL capture of a DFLASH target stores the taps, not the final states.
    if capture.need_capture() and not (capture.is_full() and model.layers_to_capture):
        return None
    if (
        forward_batch.return_logprob
        or forward_batch.return_hidden_states_before_norm
        or forward_batch.multi_item_delimiter_indices is not None
        or forward_batch.token_indices_to_pool is not None
        or forward_batch.extend_seq_lens_cpu is None
        or len(model.layers) - 1 in model.layers_to_capture
        or get_global_experts_capturer() is not None
        or get_exec().features.aux_hidden_state_capture is not None
        or is_dp_attention_enabled()
        or get_parallel().pp_size > 1
    ):
        return None
    from sglang.srt.layers.attention.flashattention_backend import (
        FlashAttentionBackend,
    )

    backend = get_attn_backend()
    if not (
        isinstance(backend, FlashAttentionBackend)
        and backend.supports_trailing_query_extend(
            model.layers[-1].self_attn.attn, forward_batch
        )
    ):
        return None
    # Host lengths give identical rank decisions. Only ascending per-request suffixes preserve causal attention;
    # other selections return None.
    extend_lens = forward_batch.extend_seq_lens_cpu
    select_index = forward_batch.logits_select_index_cpu
    if select_index is None:
        return [int(length > 0) for length in extend_lens]
    ends = itertools.accumulate(extend_lens, initial=0)
    firsts = [bisect.bisect_left(select_index, end) for end in ends]
    counts = [hi - lo for lo, hi in zip(firsts, firsts[1:])]
    if list(select_index) != selected_rows(extend_lens, counts):
        return None
    return counts


def selected_rows(extend_seq_lens: Sequence[int], counts: Sequence[int]) -> List[int]:
    rows = []
    end = 0
    for length, count in zip(extend_seq_lens, counts):
        end += length
        rows.extend(range(end - count, end))
    return rows


def _skip_during_capture(model: MuseSpark1xModel, *args) -> None:
    """Capture stub: the segments before this break are captured, not run, so the body would
    read unwritten buffers and run its collectives and K/V store for nothing. Replay runs it."""
    model.last_layer_read_rows = None


@eager_on_graph(capture_stub=_skip_during_capture)
def finish_last_layer_on_read_rows(
    model: MuseSpark1xModel,
    stream: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o_gate: Optional[torch.Tensor],
    forward_batch: ForwardBatch,
) -> None:
    # Under graph replay the captured batch is stale; read the live one.
    context = get_tc_piecewise_forward_context()
    if context is not None:
        forward_batch = context.forward_batch
    counts = read_row_counts(model, forward_batch)
    # The prefill graph runner keeps such batches off a trimmed graph.
    assert counts is not None, "batch needs every last-layer row"
    extend_lens = forward_batch.extend_seq_lens_cpu
    num_tokens = sum(extend_lens)
    device = q.device
    index = async_h2d(
        selected_rows(extend_lens, counts), dtype=torch.int64, device=device
    )
    cu_seqlens_q = async_h2d(
        list(itertools.accumulate(counts, initial=0)), dtype=torch.int32, device=device
    )
    layer = model.layers[-1]
    attn = layer.self_attn
    sequence_sharded = layernorm_sp.runs_sp(forward_batch.forward_mode)

    # Graph replay pads every row to the bucket; store only the real rows.
    out_cache_loc = forward_batch.out_cache_loc
    forward_batch.out_cache_loc = out_cache_loc[:num_tokens]
    try:
        attn_rows = get_attn_backend().forward_extend_trailing_queries(
            q.index_select(0, index),
            k[:num_tokens],
            v[:num_tokens],
            attn.attn,
            forward_batch,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max(counts),
        )
    finally:
        forward_batch.out_cache_loc = out_cache_loc
    gate = o_gate.index_select(0, index) if o_gate is not None else None
    attn_rows = attn._fused_o_norm_gate(attn_rows, gate)

    get_forward().set("sp_active", False)
    attn_output, _ = attn.o_proj(attn_rows)
    if sequence_sharded:
        stream_rows = _gather_owned_rows(stream, index)
    else:
        stream_rows = stream.index_select(0, index)
    stream_rows, _ = layer.forward_after_attention(
        stream_rows, attn_output, forward_batch
    )
    hidden = model.norm(stream_rows.to(model.operator_dtype)).to(model.operator_dtype)
    if not model.logged_last_layer_trim:
        model.logged_last_layer_trim = True
        logger.info(
            "Muse Spark last-layer trim active: %d of %d rows (sequence sharded: %s)",
            index.shape[0],
            num_tokens,
            sequence_sharded,
        )
    model.last_layer_read_rows = ReadRows(hidden=hidden, index=index)


def _gather_owned_rows(shard: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    group = get_parallel().tp_group
    shard_rows = shard.shape[0]
    local = (index - group.rank_in_group * shard_rows).clamp(0, shard_rows - 1)
    rows = shard.index_select(0, local)
    gathered = layernorm_sp.sp_exit_gather(rows, group.world_size * rows.shape[0])
    gathered = gathered.view(group.world_size, rows.shape[0], *rows.shape[1:])
    owner = torch.div(index, shard_rows, rounding_mode="floor")
    return gathered[owner, torch.arange(index.shape[0], device=index.device)]
