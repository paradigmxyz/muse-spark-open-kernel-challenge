"""The Muse residual stream by rows, for long plain-TP prefill forwards.

The residual boundaries, the pooler, the pre-expert norm and the router each work a row
at a time, so between the attention's all-reduce and the MoE's sum each TP rank can run
them on its own rows and gather only what the next step reads: the attention input, the
expert input and the routes. The MoE's sum then needs only this rank's rows too: with
moe_reduce_scatter_proj_by_rows it is a reduce-scatter, and the unpooler's rows go to the
FFN boundary without a gather. The FP32 stream stays sharded across layers; the final
hidden states and the DFlash draft's captured layers are gathered once, at the end.

The boundaries, pooler and norm work each row alone, so by construction a rank's rows
come out as in the full-row call. The router does not: cuBLAS can pick another GEMM
kernel at a rank's row count, so its FP32 logits can differ in the last bits and a few
top-k ids can flip.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, List, Optional, Tuple

import torch

from sglang.srt.layers.communication.muse_spark_moe_proj_by_rows import (
    _MIN_ROWS_PER_RANK,
    custom_ar_takes,
)
from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
from sglang.srt.runtime_context import get_exec, get_flags, get_forward, get_parallel
from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

if TYPE_CHECKING:
    from sglang.srt.models.muse_spark import MuseSpark1xMoE

logger = logging.getLogger(__name__)

_logged: set = set()


def _layer_takes(layer) -> bool:
    # A dense layer's TP MLP reduces across ranks over the same rows: it needs them all.
    if not layer.is_moe_layer:
        return False
    moe = layer.mlp
    op = moe._routing_op()
    return (
        # By-rows carries the gathers this relies on, and takes BF16 rows only.
        moe._proj_by_rows_enabled
        and layer.operator_dtype == torch.bfloat16
        and moe.moe_tp_size == 1
        and moe.pre_expert_proj is not None
        and moe.post_expert_proj is not None
        and moe.router_in_fp32
        and moe.gate.weight.dtype == torch.float32
        # A padding mask, a capture buffer or a rank's id map would need the full rows.
        and op.num_valid_tokens is None
        and op.sol_topk_out is None
        and op.local_expert_mapping is None
    )


def _attn_group_is_tp() -> bool:
    # The rows a rank keeps are its TP rows: attention's group (context parallel shrinks
    # it) must be the TP group, rank for rank.
    parallel = get_parallel()
    attn, tp = parallel.attn_tp_group, parallel.tp_group
    return attn.world_size == tp.world_size and attn.rank_in_group == tp.rank_in_group


def _takes(enabled: bool, layers, stream: torch.Tensor, forward_batch) -> bool:
    # First: a traced row count would be guarded on below.
    if torch.compiler.is_compiling():
        return False
    from sglang.srt.models.muse_spark import _use_split_bf16_router

    m, tp_size = stream.shape[0], get_parallel().tp_group.world_size
    return (
        # Must match across nodes: a rank that skips a gather hangs the others in it.
        enabled
        and tp_size > 1
        and m >= _MIN_ROWS_PER_RANK * tp_size
        and m % tp_size == 0
        and stream.is_cuda
        # The bits are measured on Hopper.
        and torch.cuda.get_device_capability(stream.device)[0] == 9
        and forward_batch is not None
        and forward_batch.forward_mode.is_extend()
        and not forward_batch.forward_mode.is_target_verify()
        and not get_forward().sp_active
        and not get_flags().dp.enabled
        and _attn_group_is_tp()
        and _use_split_bf16_router(m)
        and all(_layer_takes(layer) for layer in layers)
    )


def _o_takes(layers, m: int) -> bool:
    # The attention output's sum by rows: stock's all-reduce runs on the attention TP group,
    # which must be the TP group, rank for rank, must not quantize the sum, and must not
    # send o_proj's [m, hidden] partial to the custom all-reduce (checked on its shape).
    o_proj = layers[0].self_attn.o_proj
    partial = torch.empty(
        (m, o_proj.output_size), dtype=o_proj.weight.dtype, device="meta"
    )
    return (
        _attn_group_is_tp()
        and not get_exec().comm.enable_quant_communications
        and not custom_ar_takes(get_parallel().attn_tp_group, partial)
        and all(layer.self_attn.o_proj.reduce_results for layer in layers)
    )


def enter_stream_by_rows(
    enabled: bool,
    layers,
    stream: torch.Tensor,
    forward_batch,
    o_reduce_scatter: bool = False,
) -> None:
    """Decide once per forward, before the first layer; the flags stay set until
    leave_stream_by_rows(). With o_reduce_scatter, the attention output is summed into
    this rank's rows too (moe_o_reduce_scatter)."""
    takes = _takes(enabled, layers, stream, forward_batch)
    get_forward().set("moe_stream_by_rows", takes)
    get_forward().set(
        "moe_o_reduce_scatter",
        takes and o_reduce_scatter and _o_takes(layers, stream.shape[0]),
    )
    if takes:
        _log_first(stream.shape[0])


def o_reduce_scatter_rows(partial: torch.Tensor) -> torch.Tensor:
    """o_proj's partial sum [M, H] into this rank's rows of the sum [M / tp, H]: the rows
    the attention boundary takes, by a reduce-scatter in place of the all-reduce. The
    same per-hop BF16 rounding as stock's ring all-reduce, another order of the ranks'
    partials."""
    group = get_parallel().attn_tp_group
    output = partial.new_empty((partial.shape[0] // group.world_size, partial.shape[1]))
    group.reduce_scatter_tensor(output, partial.contiguous())
    return output


def _local_rows(x: torch.Tensor) -> torch.Tensor:
    tp_group = get_parallel().tp_group
    rows = x.shape[0] // tp_group.world_size
    r0 = tp_group.rank_in_group * rows
    return x[r0 : r0 + rows]


def _gather(x: torch.Tensor) -> torch.Tensor:
    tp_group = get_parallel().tp_group
    output = x.new_empty((x.shape[0] * tp_group.world_size, *x.shape[1:]))
    tp_group.all_gather_into_tensor(output, x.contiguous())
    return output


def stream_boundary_rows(
    stream: torch.Tensor, attn_output: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """This rank's rows of the attention branch, and of the stream on the first layer,
    the only one where it still has every row."""
    if not get_forward().moe_stream_by_rows:
        return stream, attn_output
    if (
        get_forward().moe_o_reduce_scatter
    ):  # the attention output is already this rank's rows
        if stream.shape[0] != attn_output.shape[0]:
            stream = _local_rows(stream)
        return stream, attn_output
    if stream.shape[0] == attn_output.shape[0]:
        stream = _local_rows(stream)
    return stream, _local_rows(attn_output)


def stream_gathered(attn_input: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """The next layer's attention input on all rows."""
    if attn_input is None or not get_forward().moe_stream_by_rows:
        return attn_input
    return _gather(attn_input)


def leave_stream_by_rows(
    hidden_states: torch.Tensor, aux_hidden_states: List[torch.Tensor]
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """The final hidden states and the captured layers on all rows, and the flag off."""
    if not get_forward().moe_stream_by_rows:
        return hidden_states, aux_hidden_states
    end_stream_by_rows()
    return _gather(hidden_states), [_gather(a) for a in aux_hidden_states]


def end_stream_by_rows() -> None:
    """Both flags off, also when a forward throws before leave_stream_by_rows()."""
    get_forward().set("moe_stream_by_rows", False)
    get_forward().set("moe_o_reduce_scatter", False)


def forward_experts_by_rows(
    moe: MuseSpark1xMoE, hidden_states: torch.Tensor
) -> torch.Tensor:
    """MuseSpark1xMoE._forward_experts on this rank's rows: the pooler and the
    pre-expert norm gathered for the experts, the router on the side stream with its
    routes gathered."""
    main_stream, side_stream = torch.cuda.current_stream(), moe._side_stream()
    side_stream.wait_stream(main_stream)
    shard = bf16_gemm_dispatch(hidden_states, moe.pre_expert_proj.weight, None)
    if moe.pre_expert_norm is not None:
        shard = moe.pre_expert_norm(shard)
    expert_input = _gather(shard)
    with torch.cuda.stream(side_stream):
        scores, ids, packed = moe._routing_op()(
            None,
            moe.gate.forward_split2(hidden_states),
            moe.top_k,
            True,
            want_packed=True,
        )
    main_stream.wait_stream(side_stream)
    if not torch.cuda.is_current_stream_capturing():
        for tensor in (scores, ids, packed):
            tensor.record_stream(main_stream)
    # One gather for the routes: FP32 weights, int32 ids and packed ids, per row.
    k = scores.shape[1]
    routes = _gather(torch.cat((scores.view(torch.int32), ids, packed), dim=1))
    scores = routes[:, :k].contiguous().view(torch.float32)
    ids = routes[:, k : 2 * k].contiguous()
    packed = routes[:, 2 * k :].contiguous()
    if (capturer := get_global_experts_capturer()) is not None:
        capturer.capture(layer_id=moe.layer_idx, topk_indices=ids)
    # The input is normed above, so the experts take no pre_expert_norm.
    return moe.experts(
        expert_input,
        scores,
        ids,
        moe.experts.post_expert_norm,
        packed_topk_ids=packed,
        ar_workspace=None,
    )


def _log_first(m: int) -> None:
    # Under a CUDA graph this runs at capture only.
    capturing = torch.cuda.is_current_stream_capturing()
    key = (m, capturing)
    if get_parallel().tp_group.rank_in_group == 0 and key not in _logged:
        _logged.add(key)
        logger.info(
            "Muse residual stream by rows at %d rows (%s)",
            m,
            "capturing" if capturing else "not capturing",
        )
