"""Muse Spark's NVFP4 experts on one weight layout for every token count, on Hopper TP8/EP8.

Only the router, the routing and the experts change. Attention, the dense GEMMs, the boundaries
and the collectives stay stock, so routes match stock's and no cross-rank seam moves.
"""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn.functional as F

from sglang.kernels.ops.communication.muse_spark_all_gather import (
    PROJECTION_SPLIT_CAPABILITIES,
    gemm_ag_supported,
)
from sglang.kernels.ops.moe.muse_spark_okc_moe import (
    D_EXPERT,
    LOCAL_EXPERTS,
    TOP_K,
    experts_forward,
    load_kernels,
    make_bank,
    make_layer_state,
    route,
    scales_are_normal,
    work_buffer,
)
from sglang.srt.distributed import get_tp_group
from sglang.srt.layers.communication.muse_spark_gemm_ag import gemm_ag
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.layernorm_sp import (
    sp_gather_into,
    sp_overlap_bounds,
    sp_overlap_carveout,
    sp_reduce_scatter_into,
    sp_side_stream,
)
from sglang.srt.layers.muse_spark.muse_spark_expert_balance import (
    MIN_SAMPLE_TOKENS,
    count_routes,
)
from sglang.srt.layers.muse_spark.muse_spark_layers import (
    MuseSpark1xRMSNormWithInputScale,
)
from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
from sglang.srt.runtime_context import get_parallel
from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer
from sglang.srt.utils import log_info_on_rank0
from sglang.srt.utils.common import get_device_capability, is_cuda

logger = logging.getLogger(__name__)

# Every MoE layer bind_layer has seen, by layer index: the layer and why the kernels refused it
# (None: accepted). Read once, by the first OKC forward, for the startup summary.
_SEEN_LAYERS: dict = {}
_ANNOUNCED = False

# moe_route and the combine kernel hardcode these.
_NUM_EXPERTS = 256
_ROUTER_MULTIPLIER = 0.1767766952966369
_ROUTE_EPS = 1e-15
_PRE_EXPERT_NORM_EPS = 1e-5
_POST_EXPERT_NORM_EPS = 1e-8
_NATIVE_PARAMS = (
    "gate_up_proj",
    "down_proj",
    "gate_up_proj_weight_scale",
    "down_proj_weight_scale",
    "gate_up_proj_weight_scale_2",
    "down_proj_weight_scale_2",
)


def enabled() -> bool:
    if not is_cuda() or get_device_capability()[0] != 9:
        return False
    parallel = get_parallel()
    return (
        parallel.tp_size == 8
        and parallel.moe_ep_size == 8
        and not is_dp_attention_enabled()
    )


def _fast_scales(experts) -> bool:
    return scales_are_normal(
        experts.gate_up_proj_weight_scale, experts.down_proj_weight_scale
    )


@functools.cache
def _kernels_usable(fast_scales: bool) -> bool:
    try:
        load_kernels(fast_scales)
    except Exception:  # noqa: BLE001
        logger.exception("The OKC expert kernels did not build; keeping Marlin's")
        return False
    return True


def _install_bank(experts, fast_scales: bool) -> bool:
    if not (
        experts.num_local_experts == LOCAL_EXPERTS
        and experts.hidden_size == D_EXPERT
        and experts.intermediate_size_per_partition == D_EXPERT
        and experts.top_k == TOP_K
        and experts.moe_runner_config.is_gated
    ):
        logger.warning(
            "The OKC expert kernels hardcode Muse Spark's TP8/EP8 shapes; keeping Marlin's experts"
        )
        return False
    # Marlin's branch collapses w13's scales to the gate column in the same way.
    experts.okc_bank = make_bank(
        w13=experts.gate_up_proj.data,
        w13_sf=experts.gate_up_proj_weight_scale.data,
        w13_gs=experts.gate_up_proj_weight_scale_2.data[:, 0],
        w2=experts.down_proj.data,
        w2_sf=experts.down_proj_weight_scale.data,
        w2_gs=experts.down_proj_weight_scale_2.data,
        fast_scales=fast_scales,
    )
    for name in _NATIVE_PARAMS:
        del experts._parameters[name]
    torch.cuda.empty_cache()
    return True


def install_bank(experts) -> bool:
    """Replace Marlin's repack, from the checkpoint's parameters; False keeps the stock path."""
    # Repacking deletes Marlin's parameters, so only a layer bind_layer accepted is repacked.
    if not (enabled() and experts.okc_bound):
        return False
    fast_scales = _fast_scales(experts)
    if not _kernels_usable(fast_scales):
        return False
    if not _install_bank(experts, fast_scales):
        return False
    log_info_on_rank0(
        logger,
        f"Muse Spark experts repacked for the OKC kernels, fast scales {fast_scales}",
    )
    return True


def _check_layer(moe) -> str | None:
    """None if the kernels' hardcoded routing and norms match the layer, else the reason."""
    pre, post = moe.pre_expert_norm, moe.experts.post_expert_norm
    if not (
        abs(moe.router_multiplier - _ROUTER_MULTIPLIER) < 1e-7
        and moe.route_scale == 1.0
        and moe.route_eps == _ROUTE_EPS
        and isinstance(post, MuseSpark1xRMSNormWithInputScale)
        and pre.eps == _PRE_EXPERT_NORM_EPS
        and post.eps == _POST_EXPERT_NORM_EPS
    ):
        return (
            "the OKC expert kernels hardcode Muse Spark's routing and norms (router "
            f"multiplier {moe.router_multiplier!r}, route scale {moe.route_scale!r}, "
            f"route eps {moe.route_eps!r}, norm eps {pre.eps!r} / {post.eps!r}, "
            f"post norm {type(post).__name__})"
        )
    for norm in (pre, post):
        # The kernels apply the BF16 weight w as 1 + w in FP32. Decided from the norm's
        # settings, not its weights: stock's BF16 1 + w is off by up to half an ulp.
        if not (norm.zero_centered_gamma and norm.gain_center == 1.0):
            return (
                "the OKC expert kernels need a norm gain centered at one (zero "
                f"centered {norm.zero_centered_gamma}, center {norm.gain_center!r})"
            )
    return None


def _layer_state(moe) -> dict:
    return make_layer_state(
        router=moe.gate.weight.data,
        router_bias=moe.gate.e_score_correction_bias,
        pre_norm=moe.pre_expert_norm.weight.data,
        post_norm=moe.experts.post_expert_norm.weight.data,
    )


def bind_layer(moe) -> None:
    """Once the layer's weights are loaded, before process_weights_after_loading
    repacks them (install_bank) and before the first graph capture."""
    if not (enabled() and moe.nvfp4_checkpoint):
        return
    reason = _check_layer(moe)
    _SEEN_LAYERS[moe.layer_idx] = (moe, reason)
    if reason is None:
        moe.okc_state = _layer_state(moe)
        moe.experts.okc_bound = True
    elif moe.experts.okc_bank is None:
        logger.warning("%s; layer %d keeps the stock experts", reason, moe.layer_idx)
    else:
        # The bank replaced Marlin's weights at load time, so the stock path cannot run this layer any more.
        raise RuntimeError(
            f"{reason}; layer {moe.layer_idx}'s experts were already repacked for them"
        )


def _announce_once() -> None:
    """Log, once, where the kernels serve: the bank installs and refusals happen at weight
    load, a part of the startup log that runs can lose."""
    global _ANNOUNCED
    if _ANNOUNCED:
        return
    _ANNOUNCED = True
    served = [
        moe
        for moe, reason in _SEEN_LAYERS.values()
        if moe.okc_state is not None and moe.experts.okc_bank is not None
    ]
    fast = sum(1 for moe in served if moe.experts.okc_bank["fast"])
    stock: dict = {}
    for moe, reason in _SEEN_LAYERS.values():
        if moe not in served:
            key = reason or "the kernels did not build or the shapes differ"
            stock[key] = stock.get(key, 0) + 1
    log_info_on_rank0(
        logger,
        f"OKC expert kernels serve {len(served)} of {len(_SEEN_LAYERS)} MoE layers "
        f"({fast} with the fast scale decode); on Marlin: "
        + ("; ".join(f"{n} ({why})" for why, n in stock.items()) or "none"),
    )


def _pool(moe, hidden_states: torch.Tensor) -> torch.Tensor:
    """The pooler as MuseSpark1xMoE._forward_experts runs it: slice GEMM + all-gather
    where the arch and M allow it, else the replicated GEMM."""
    weight = moe.pre_expert_proj.weight
    if (
        moe.tp_size in (4, 8)
        and torch.cuda.get_device_capability(hidden_states.device)
        in PROJECTION_SPLIT_CAPABILITIES
    ):
        comm = get_tp_group().ca_comm
        if gemm_ag_supported(comm, hidden_states, weight):
            return gemm_ag(comm, hidden_states, weight)
    return bf16_gemm_dispatch(hidden_states, weight, None)


def forward_experts(
    moe, hidden_states: torch.Tensor, router_input: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """This GPU's un-reduced MoE output [T, 4096] and the routes [T, 8].

    router_input None takes the split BF16 router; otherwise stock's FP32 router, whose
    logits fill the kernel's hi half.
    """
    _announce_once()
    st, experts = moe.okc_state, moe.experts
    bank = experts.okc_bank
    work = work_buffer(hidden_states.shape[0], hidden_states.device)
    main_stream, side_stream = torch.cuda.current_stream(), moe._side_stream()
    side_stream.wait_stream(main_stream)
    with torch.cuda.stream(side_stream):
        if router_input is None:
            logits = torch.mm(
                hidden_states, st["router_hilo"].t(), out_dtype=torch.float32
            )
        else:
            logits = F.pad(moe.gate(router_input), (0, _NUM_EXPERTS))
        topk_ids, weights, lid, pos = route(
            st=st, bank=bank, expert_map=experts._expert_map, logits=logits, work=work
        )
    pooled = _pool(moe, hidden_states)
    main_stream.wait_stream(side_stream)
    if not torch.cuda.is_current_stream_capturing():
        for tensor in (topk_ids, weights, lid, pos):
            tensor.record_stream(main_stream)
    if (capturer := get_global_experts_capturer()) is not None:
        capturer.capture(layer_id=moe.layer_idx, topk_indices=topk_ids)
    if moe.route_counts is not None and topk_ids.shape[0] >= MIN_SAMPLE_TOKENS:
        count_routes(topk_ids, moe.route_counts)
    output = experts_forward(
        st=st, bank=bank, pooled=pooled, weights=weights, lid=lid, pos=pos, work=work
    )
    return output, topk_ids


def _piece_major_tokens(world: int, rows: int, bounds) -> torch.Tensor:
    """Token index of each row in piece-major order (piece j's rows of every rank)."""
    return torch.cat(
        [
            torch.arange(start, end) + rank * rows
            for start, end in bounds
            for rank in range(world)
        ]
    )


# SMs the persistent expert kernel leaves to the collectives beside it under SP.
# Arbitrary: a few CTAs keep NVLink busy; untested on the node.
EXPERT_OVERLAP_SMS = 8


def _gather_inputs(moe, shard: torch.Tensor, *, world: int, bounds, main, side):
    """Every rank's router logits and pooled input in piece-major order.

    Returns them, the event after the logits' gathers, an event after each piece's
    pooled gather, and the pooler pieces the side stream still reads (the caller keeps
    them alive until it joins the side stream).
    """
    weight = moe.pre_expert_proj.weight
    rows = shard.shape[0]
    shard_logits = torch.mm(
        shard, moe.okc_state["router_hilo"].t(), out_dtype=torch.float32
    )
    logits = shard_logits.new_empty((world * rows, shard_logits.shape[1]))
    pooled = shard.new_empty((world * rows, weight.shape[0]))
    side.wait_stream(main)
    with torch.cuda.stream(side):
        for start, end in bounds:
            sp_gather_into(logits[world * start : world * end], shard_logits[start:end])
    logits_ready = torch.cuda.Event()
    logits_ready.record(side)
    pieces, pooled_ready = [], []
    for start, end in bounds:
        # Beside the logits' gathers or the previous piece's.
        with sp_overlap_carveout(len(bounds) > 1):
            piece = bf16_gemm_dispatch(shard[start:end], weight, None)
        pieces.append(piece)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            sp_gather_into(pooled[world * start : world * end], piece)
        event = torch.cuda.Event()
        event.record(side)
        pooled_ready.append(event)
    return logits, pooled, logits_ready, pooled_ready, pieces


def _reduce_and_unpool_pieces(
    output: torch.Tensor, unpool_weight, *, rows: int, world: int, bounds, main, side
) -> torch.Tensor:
    """This rank's shard of the reduced sum, each piece unpooled while the next is reduced."""
    reduced = output.new_empty((rows, output.shape[1]))
    side.wait_stream(main)
    reduced_ready = []
    with torch.cuda.stream(side):
        for start, end in bounds:
            sp_reduce_scatter_into(
                reduced[start:end], output[world * start : world * end]
            )
            event = torch.cuda.Event()
            event.record(side)
            reduced_ready.append(event)
    if unpool_weight is None:
        main.wait_stream(side)
        return reduced
    # Rows j of the output are one contiguous block: the GEMM writes them in place
    # (bf16_gemm_dispatch is F.linear on Hopper, the same cuBLAS GEMM).
    unpooled = reduced.new_empty((rows, unpool_weight.shape[0]))
    for index, ((start, end), event) in enumerate(zip(bounds, reduced_ready)):
        main.wait_event(event)
        # Beside the next piece's reduce-scatter, except the last.
        with sp_overlap_carveout(index < len(bounds) - 1):
            torch.mm(reduced[start:end], unpool_weight.t(), out=unpooled[start:end])
    main.wait_stream(side)
    return unpooled


def sp_forward_experts(
    moe, shard: torch.Tensor, unpool_weight=None, on_unpooled=None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sequence-parallel prefill: this rank's token shard in, its shard of the reduced sum out
    (unpooled when unpool_weight is given), and the routes in piece-major order.

    The router and pooler run on the shard; every rank's experts then read all tokens,
    since a token's 8 experts sit on most ranks. Shards are long enough for the split router.
    The MoE runs on the rows in piece-major order so that each piece's gather and
    reduce-scatter overlap the GEMM of a neighbouring piece without reorder copies.
    """
    _announce_once()
    st, experts = moe.okc_state, moe.experts
    bank = experts.okc_bank
    world = get_parallel().tp_group.world_size
    rows = shard.shape[0]
    bounds = sp_overlap_bounds(rows)
    main, side = torch.cuda.current_stream(), sp_side_stream()
    logits, pooled, logits_ready, pooled_ready, pieces = _gather_inputs(
        moe, shard, world=world, bounds=bounds, main=main, side=side
    )
    main.wait_event(logits_ready)
    if len(bounds) > 1:
        return _sp_experts_by_piece(
            moe,
            logits=logits,
            pooled=pooled,
            pooled_ready=pooled_ready,
            pieces=pieces,
            unpool_weight=unpool_weight,
            rows=rows,
            world=world,
            bounds=bounds,
            main=main,
            side=side,
            on_unpooled=on_unpooled,
        )
    work = work_buffer(pooled.shape[0], pooled.device)
    topk_ids, weights, lid, pos = route(
        st=st, bank=bank, expert_map=experts._expert_map, logits=logits, work=work
    )
    if (capturer := get_global_experts_capturer()) is not None:
        token_ids = torch.empty_like(topk_ids)
        token_ids[_piece_major_tokens(world, rows, bounds).to(topk_ids.device)] = (
            topk_ids
        )
        capturer.capture(layer_id=moe.layer_idx, topk_indices=token_ids)
    if moe.route_counts is not None and topk_ids.shape[0] >= MIN_SAMPLE_TOKENS:
        count_routes(topk_ids, moe.route_counts)
    main.wait_stream(side)
    del pieces
    output = experts_forward(
        st=st, bank=bank, pooled=pooled, weights=weights, lid=lid, pos=pos, work=work
    )
    reduced = _reduce_and_unpool_pieces(
        output,
        unpool_weight,
        rows=rows,
        world=world,
        bounds=bounds,
        main=main,
        side=side,
    )
    return reduced, topk_ids


def _sp_experts_by_piece(
    moe,
    *,
    logits,
    pooled,
    pooled_ready,
    pieces,
    unpool_weight,
    rows: int,
    world: int,
    bounds,
    main,
    side,
    on_unpooled=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """sp_forward_experts past the gathers, one piece at a time: piece j's experts beside
    piece j+1's gather and piece j-1's reduce-scatter, then piece j-1's unpooler."""
    st, experts = moe.okc_state, moe.experts
    bank = experts.okc_bank
    # Persistent kernel: leave SMs to the collectives beside it.
    piece_st = dict(st, nsm=max(1, st["nsm"] - EXPERT_OVERLAP_SMS))
    counts = moe.route_counts is not None and pooled.shape[0] >= MIN_SAMPLE_TOKENS
    reduced = pooled.new_empty((rows, pooled.shape[1]))
    unpooled = (
        None
        if unpool_weight is None
        else reduced.new_empty((rows, unpool_weight.shape[0]))
    )
    routes, outputs, reduced_ready = [], [], []

    def unpool(index: int) -> None:
        start, end = bounds[index]
        main.wait_event(reduced_ready[index])
        torch.mm(reduced[start:end], unpool_weight.t(), out=unpooled[start:end])
        if on_unpooled is not None:
            on_unpooled(start, end, unpooled[start:end])

    for index, (start, end) in enumerate(bounds):
        rows_j = slice(world * start, world * end)
        main.wait_event(pooled_ready[index])
        work = work_buffer(world * (end - start), pooled.device)
        topk_ids, weights, lid, pos = route(
            st=st,
            bank=bank,
            expert_map=experts._expert_map,
            logits=logits[rows_j],
            work=work,
        )
        routes.append(topk_ids)
        if counts:
            count_routes(topk_ids, moe.route_counts)
        output = experts_forward(
            st=piece_st,
            bank=bank,
            pooled=pooled[rows_j],
            weights=weights,
            lid=lid,
            pos=pos,
            work=work,
        )
        outputs.append(output)  # read by the side stream until it is joined
        side.wait_stream(main)
        with torch.cuda.stream(side):
            sp_reduce_scatter_into(reduced[start:end], output)
        event = torch.cuda.Event()
        event.record(side)
        reduced_ready.append(event)
        if unpooled is not None and index > 0:
            # Beside this piece's reduce-scatter.
            with sp_overlap_carveout():
                unpool(index - 1)
    if unpooled is not None:
        unpool(len(bounds) - 1)
    main.wait_stream(side)
    del pieces, outputs
    topk_ids = torch.cat(routes)
    if (capturer := get_global_experts_capturer()) is not None:
        token_ids = torch.empty_like(topk_ids)
        token_ids[_piece_major_tokens(world, rows, bounds).to(topk_ids.device)] = (
            topk_ids
        )
        capturer.capture(layer_id=moe.layer_idx, topk_indices=token_ids)
    return (reduced if unpooled is None else unpooled), topk_ids


__all__ = [
    "bind_layer",
    "enabled",
    "forward_experts",
    "install_bank",
    "sp_forward_experts",
]
