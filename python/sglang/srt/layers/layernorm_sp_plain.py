"""Megatron-style LayerNorm sequence parallelism (SP) for Muse Spark prefill.

For Marlin without all-to-all, the tensor-parallel (TP) group gathers rows
for GEMMs and experts and sums their partials. The FlashInfer all-to-all and
CUTLASS collectives in ``layernorm_sp`` require Blackwell.

To amortize communication, SP starts at 128 rows per rank in captured prefill
and 1,024 in eager prefill. Eager reductions must also exceed the custom all-reduce
limit. Above it, NCCL all-reduce is a reduce-scatter and an all-gather of the
same sums. Graphs can use either reduction. Smaller forwards keep replicated rows.

Sections cover dispatch, workspace, projections, model setup, DFlash, and MoE.
"""

from __future__ import annotations

import torch

from sglang.srt.layers import layernorm_sp
from sglang.srt.runtime_context import get_parallel

# SP dispatch and workspace

# Eager prefill uses a higher per-rank row threshold to amortize host launches.
# The router and pooler sum tiles in FP32; only the addition order changes.
SP_EAGER_MIN_SHARD_ROWS = 1024
# Fused thresholds count rows per rank. The fused reduce-scatter sums BF16
# partials in FP32 and rounds once.
SP_FUSED_AG_GRAPH_ROWS = 512
SP_FUSED_RS_GRAPH_ROWS = 1024
SP_FUSED_EAGER_ROWS = 2 * SP_EAGER_MIN_SHARD_ROWS

_fused_bytes = 0
_graph_min_tokens = 0
_eager_min_tokens = 0


def plain_sp_by_default(architectures) -> bool:
    """Check eligibility for SP without ``--enable-layernorm-sp``.

    Local Marlin experts use serialized NVFP4 and matching TP and expert
    parallel (EP) groups of four or eight ranks.
    Attention DP assigns ranks different sequences. Pipeline stages expect
    replicated rows. Speculation is supported only with DFlash.

    Large BF16 reductions must use the NCCL ring with NVLS off: there a
    reduce-scatter adds the same partials along the same ring as the all-reduce
    it replaces. Deterministic inference keeps replicated rows, as do full
    prefill graphs because their eager tail counts unpadded tokens.
    """
    if not architectures or not layernorm_sp.is_muse_spark_architecture(
        architectures[0]
    ):
        return False
    import os

    from sglang.srt.model_executor.cuda_graph_config import (
        Backend,
        Phase,
        check_cuda_graph_backend,
    )
    from sglang.srt.runtime_context import get_exec, get_model, get_spec

    parallel = get_parallel()
    moe, comm = get_exec().moe, get_exec().comm
    return (
        get_model().quantization == "modelopt_fp4"
        and moe.moe_runner_backend == "marlin"
        and moe.moe_a2a_backend in (None, "none")
        and (parallel.tp_size, parallel.moe_ep_size) in ((4, 4), (8, 8))
        and parallel.attn_dp_size == 1
        and parallel.pp_size == 1
        and get_spec().speculative_algorithm in (None, "DFLASH")
        and not getattr(parallel, "enable_megamoe_for_layernorm_sp", False)
        and not comm.enable_mscclpp
        and not comm.enable_symm_mem
        and not comm.enable_nccl_nvls
        and os.environ.get("NCCL_NVLS_ENABLE") == "0"
        and not get_exec().deterministic.enable_deterministic_inference
        and not check_cuda_graph_backend(Phase.PREFILL, Backend.FULL)
    )


def runs_sp_for(forward_mode, num_tokens: int) -> bool:
    """Check SP eligibility and the token threshold for this prefill mode."""
    if not layernorm_sp.runs_sp(forward_mode):
        return False
    from sglang.srt.model_executor.runner_utils.prefill_graph import (
        is_in_prefill_graph_scope,
    )

    floor = _graph_min_tokens if is_in_prefill_graph_scope() else _eager_min_tokens
    return num_tokens >= floor


def _fused_workspace_bytes(num_tokens: int, width: int, world: int) -> int:
    return 4 * -(-num_tokens // world) * width


def reserve_fused_workspace(width: int) -> None:
    """Reserve symmetric workspace for the widest fused linear at startup.

    Ranks reserve it in the same order, and capture never grows it. Larger
    forwards use separate TP collectives. Explicit SP on SM100+ uses CUTLASS.
    """
    global _fused_bytes
    _fused_bytes = 0
    if (
        not layernorm_sp._HAS_TORCH_SYMM_MEM_FUSED
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability()[0] >= 10
    ):
        return
    from sglang.srt.runtime_context import get_exec, get_schedule

    group = get_parallel().tp_group
    if group.world_size <= 1:
        return
    chunk = get_schedule().chunked_prefill_size or 0
    cg = get_exec().graph.cuda_graph_config
    bs = getattr(cg.prefill, "bs", None) if cg is not None else None
    bound = (
        max(chunk, max(bs or (), default=0)) if chunk > 0 else max(bs or (), default=0)
    )
    if bound <= 0:
        return
    import torch.distributed._symmetric_memory as symm_mem

    need = _fused_workspace_bytes(bound, width, group.world_size)
    name = group.device_group.group_name
    try:
        symm_mem.get_symm_mem_workspace(name, min_size=need)
    except Exception:
        # A failed workspace reservation leaves linear layers on separate TP collectives.
        return
    _fused_bytes = need


def takes_fused_collectives(linear) -> bool:
    """Check the row threshold and workspace capacity for the fused linear."""
    if _fused_bytes <= 0:
        return False
    from sglang.srt.layers.linear import RowParallelLinear
    from sglang.srt.model_executor.runner_utils.prefill_graph import (
        is_in_prefill_graph_scope,
    )

    num_tokens = layernorm_sp.sp_num_tokens()
    world = get_parallel().tp_group.world_size
    is_row = isinstance(linear, RowParallelLinear)
    if is_in_prefill_graph_scope():
        min_rows = SP_FUSED_RS_GRAPH_ROWS if is_row else SP_FUSED_AG_GRAPH_ROWS
    else:
        min_rows = SP_FUSED_EAGER_ROWS
    width = linear.weight.shape[0] if is_row else linear.weight.shape[1]
    return (
        num_tokens >= min_rows * world
        and _fused_workspace_bytes(num_tokens, width, world) <= _fused_bytes
    )


# Attention output projections

# The tuple holds the handle, slots, gathered weights, streams (input, weight),
# and row capacity.
_oproj = None
_oproj_next = {}
_oproj_ready = None  # Identifies the staged projection.


def link_oproj_pulls(layers) -> None:
    """Initialize projection buffers on every rank.

    Each linked MoE layer stages the next projection's weights. For K input
    columns per rank and N output columns, pulling inputs for this rank's rows
    moves K/N of a reduce-scatter's bytes. The GEMMs and ``reduce_partials`` match
    ``fused_matmul_reduce_scatter`` bit for bit. Other projections use regular SP.

    Each call zeros the input slot. Only weight copies persist. Each MoE layer
    resets the marker so only the forward that gathers the weights reads them.
    """
    global _oproj, _oproj_ready
    _oproj_next.clear()
    _oproj_ready = None
    from sglang.srt.layers.linear import RowParallelLinear
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.runtime_context import get_exec, get_schedule

    world = get_parallel().tp_group.world_size
    projs = [
        getattr(getattr(layer, "self_attn", None), "o_proj", None) for layer in layers
    ]
    cg = get_exec().graph.cuda_graph_config
    bs = getattr(cg.prefill, "bs", None) if cg is not None else None
    rows = -(
        -max(get_schedule().chunked_prefill_size or 0, max(bs or (), default=0))
        // world
    )
    if (
        _fused_bytes <= 0
        or rows <= 0
        or not projs
        or not all(
            isinstance(p, RowParallelLinear)
            and getattr(p, "_sp_plain_collectives", False)
            and isinstance(p.quant_method, UnquantizedLinearMethod)
            and p.bias is None
            and p.weight.dtype == torch.bfloat16
            and p.weight.shape == projs[0].weight.shape
            for p in projs
        )
    ):
        _oproj = None
        return
    n, k = projs[0].weight.shape
    if _oproj is None or _oproj[2].shape != (world, n, k) or _oproj[4] < rows:
        import torch.distributed._symmetric_memory as symm_mem

        _oproj = None
        try:
            device = torch.device("cuda", torch.cuda.current_device())
            slots = symm_mem.empty(
                world * rows * k + n * k, dtype=torch.bfloat16, device=device
            )
            slots.zero_()
            handle = symm_mem.rendezvous(
                slots, get_parallel().tp_group.device_group.group_name
            )
            gathered = torch.zeros((world, n, k), dtype=torch.bfloat16, device=device)
        except Exception:
            # The regular SP projection can run if peer buffer setup fails.
            return
        _oproj = (
            handle,
            slots,
            gathered,
            (torch.cuda.Stream(), torch.cuda.Stream()),
            rows,
        )
    for layer, nxt in zip(layers, projs[1:]):
        if getattr(layer, "is_moe_layer", False):
            _oproj_next[layer.mlp] = nxt


def gather_oproj_weights(moe, rows: int):
    """Return the stream gathering the next projection's weights, or None.

    Captured shards must fit the slots and reach the fused all-gather floor.
    Small shards cannot hide the transfer. Eager expert calls synchronize the host.
    """
    global _oproj_ready
    _oproj_ready = None
    from sglang.srt.model_executor.runner_utils.prefill_graph import (
        is_in_prefill_graph_scope,
    )

    nxt = (
        _oproj_next.get(moe)
        if _oproj is not None and SP_FUSED_AG_GRAPH_ROWS <= rows <= _oproj[4]
        else None
    )
    if nxt is None or not is_in_prefill_graph_scope():
        return None
    handle, slots, gathered, sides, max_rows = _oproj
    group = get_parallel().tp_group
    world, rank = group.world_size, group.rank_in_group
    n, k = gathered.shape[1:]
    at = world * max_rows * k
    side = sides[1]
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        handle.barrier(channel=2)  # Peers must finish reading before slot reuse.
        slots[at : at + n * k].view(n, k).copy_(nxt.weight)
        handle.barrier(channel=2)  # Publish all weight slices.
        for step in range(1, world):
            src = (rank + step) % world
            gathered[src].copy_(
                handle.get_buffer(src, (n, k), torch.bfloat16, handle.offset // 2 + at)
            )
    _oproj_ready = nxt
    return side


def pulled_oproj_matmul(linear, x):
    """Return this rank's rows of the TP sum of ``x @ linear.weight.T``, or None."""
    global _oproj_ready
    if _oproj is None or _oproj_ready is not linear:
        return None
    _oproj_ready = None
    handle, slots, gathered, sides, max_rows = _oproj
    group = get_parallel().tp_group
    world, rank = group.world_size, group.rank_in_group
    n, k = gathered.shape[1:]
    rows = x.shape[0] // world
    if (
        x.dtype != torch.bfloat16
        or x.shape[1] != k
        or x.shape[0] != rows * world
        or rows > max_rows
    ):
        return None
    from torch.distributed._symmetric_memory import reduce_partials

    mine = slots[: world * rows * k].view(world * rows, k)
    main = torch.cuda.current_stream()
    mine.copy_(x)
    pulled = x.new_empty((world, rows, k))
    pieces = x.new_empty((world, rows, n))
    side = sides[0]
    side.wait_stream(main)
    arrived = {}
    with torch.cuda.stream(side):
        handle.barrier(channel=0)  # Publish all input rows.
        for step in range(1, world):
            src = (rank + step) % world
            pulled[src].copy_(
                handle.get_buffer(
                    src, (rows, k), x.dtype, handle.offset // 2 + rank * rows * k
                )
            )
            arrived[src] = torch.cuda.Event()
            arrived[src].record(side)
        handle.barrier(channel=0)  # Peers must finish reading before zeroing.
        mine.zero_()
    torch.ops.aten.mm.out(
        x[rank * rows : (rank + 1) * rows], linear.weight.t(), out=pieces[rank]
    )
    for step in range(1, world):
        src = (rank + step) % world
        main.wait_event(arrived[src])
        torch.ops.aten.mm.out(pulled[src], gathered[src].t(), out=pieces[src])
    out = reduce_partials(
        pieces, dim=0, reduce_op="sum", output_dtype=x.dtype, group_size=world
    )
    main.wait_stream(side)
    return out


# Model setup


def sp_needs_fused_setup(config, layers) -> bool:
    """Set up default SP. Return True if explicit SP needs CUTLASS setup."""
    enabled = layernorm_sp.layernorm_sp_enabled()
    if not enabled or get_parallel().enable_layernorm_sp:
        return enabled
    global _graph_min_tokens, _eager_min_tokens
    from sglang.srt.layers.linear import RowParallelLinear

    group = get_parallel().tp_group
    widths = [config.hidden_size]
    fused_widths = [config.hidden_size]
    for layer in layers:
        linears = [layer.self_attn.qkv_proj, layer.self_attn.o_proj]
        if layer.is_moe_layer:
            widths.append(layer.mlp.expert_hidden_size)
        else:
            linears.extend([layer.mlp.gate_up_proj, layer.mlp.down_proj])
        for linear in linears:
            linear._sp_plain_collectives = True
            fused_widths.append(
                linear.weight.shape[0]
                if isinstance(linear, RowParallelLinear)
                else linear.weight.shape[1]
            )
    comm = group.ca_comm
    # Other TP backends can change the reduction order.
    if group.pynccl_comm is None or any(
        getattr(group, name, None) is not None
        for name in ("qr_comm", "pcie_ipc_comm", "_fi_workspace_hint")
    ):
        _graph_min_tokens = _eager_min_tokens = 1 << 62
    else:
        # Use the narrowest BF16 row to convert the byte limit to tokens.
        ca_floor = (
            0
            if comm is None or comm.disabled
            else comm.max_size // (2 * min(widths)) + 1
        )
        _graph_min_tokens = SP_ANY_REDUCTION_GRAPH_MIN_SHARD_ROWS * group.world_size
        _eager_min_tokens = max(SP_EAGER_MIN_SHARD_ROWS * group.world_size, ca_floor)
        reserve_fused_workspace(max(fused_widths))
        link_oproj_pulls(layers)
    return False


# DFlash context projection


def gather_aux_hidden_states(model, aux_hidden_states, num_tokens: int):
    """Gather ``num_tokens`` unpadded rows of packed auxiliary hidden states.

    With ``model.sp_aux_projection``, DFlash's row-wise ``fc`` and ``hidden_norm``
    run once on each row's rank. All ranks receive all projected rows.
    """
    project = getattr(model, "sp_aux_projection", None)
    if project is not None:
        aux_hidden_states = project(aux_hidden_states)
    return layernorm_sp.sp_exit_gather(aux_hidden_states, num_tokens=num_tokens)


def lend_context_projection(model, drafter):
    """Attach the draft projection before graph capture and return its width.

    Return None for raw states if SP is off, the client requests them, prefill
    and decode are disaggregated, or ``fc`` is not a width-changing plain linear.
    """
    from sglang.srt.layers.linear import ReplicatedLinear
    from sglang.srt.runtime_context import get_disagg, get_exec

    fc = getattr(drafter, "fc", None)
    if (
        not layernorm_sp.layernorm_sp_enabled()
        or get_exec().features.aux_hidden_state_capture is not None
        or get_disagg().disaggregation_mode != "null"
        or not isinstance(fc, (torch.nn.Linear, ReplicatedLinear))
    ):
        return None
    width = int(drafter.config.hidden_size)
    if width == (fc.input_size if isinstance(fc, ReplicatedLinear) else fc.in_features):
        return None
    model.sp_aux_projection = drafter.project_target_hidden
    return width


def context_rows(drafter, target_hidden, width):
    """Return projected draft context rows.

    Replay skips model Python, so ``width`` identifies rows the target projected.
    """
    if target_hidden.shape[-1] == width:
        return target_hidden
    from sglang.srt.distributed.device_communicators.vocab_gather import (
        make_vocab_gather,
    )
    from sglang.srt.models.dflash import DFlashDraftModel

    fc, tp = drafter.fc, get_parallel()
    w = getattr(fc, "out_features", 0) // tp.tp_size
    # Each rank's output columns must fit its push slot in the same TP group.
    if (
        0
        < target_hidden.shape[0] * w * target_hidden.element_size()
        <= getattr(tp.tp_group.ca_comm, "max_push_size", 0)
        and type(drafter).project_target_hidden
        is DFlashDraftModel.project_target_hidden
        and type(fc) is torch.nn.Linear
        and fc.bias is None
        and not (fc._forward_hooks or fc._forward_pre_hooks)
        and target_hidden.ndim == 2
        and target_hidden.shape[1] == fc.in_features
        and fc.out_features % tp.tp_size == 0
        and tp.attn_tp_size == tp.tp_size
        and not torch.cuda.is_current_stream_capturing()
    ):
        gather = make_vocab_gather(
            tp.tp_group, local_width=w, dtype=target_hidden.dtype, symm_rows=0
        )
        if hasattr(gather, "slot_bytes"):
            s = tp.tp_group.rank_in_group * w
            return drafter.hidden_norm(
                gather(torch.nn.functional.linear(target_hidden, fc.weight[s : s + w]))
            )
    return drafter.project_target_hidden(target_hidden)


# TP reductions and MoE

SP_ANY_REDUCTION_GRAPH_MIN_SHARD_ROWS = 128


def reduce_scatter_as_all_reduce(group, out, full):
    """Return ``out``: this rank's rows of the group's all-reduce of ``full``.

    Push matches custom all-reduce's rank-ordered FP32 sum and one BF16 rounding.
    Otherwise slice another outplace all-reduce, or reduce-scatter on NCCL's ring.
    """
    from sglang.srt.layers.communication import sp_push_rows

    if sp_push_rows.reduce_scatter(group, out, full):
        return out
    if group._resolve_outplace_all_reduce_method(full) is None:
        group.reduce_scatter_tensor(out, full)
    else:
        rows = out.shape[0]
        out.copy_(
            group.all_reduce(full)[
                group.rank_in_group * rows : (group.rank_in_group + 1) * rows
            ]
        )
    return out


def forward_sp_experts(
    moe,
    expert_input: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    """Run the replicated path's expert call between an all-gather and a reduce-scatter.

    Under EP every rank holds a slice of the experts, so its expert layer needs every token.
    The pre-expert norm is row-wise, so it ran on the shard.
    """
    group = get_parallel().tp_group
    num_tokens = layernorm_sp.sp_num_tokens()
    gathered = [
        layernorm_sp.sp_exit_gather(t, num_tokens)
        for t in (expert_input, topk_scores, topk_ids)
    ]
    side = gather_oproj_weights(moe, expert_input.shape[0])
    output = moe.experts(*gathered, moe.experts.post_expert_norm)
    if side is not None:
        torch.cuda.current_stream().wait_stream(side)
    padded = expert_input.shape[0] * group.world_size
    if padded != num_tokens:
        output = torch.nn.functional.pad(output, (0, 0, 0, padded - num_tokens))
    shard = output.new_empty((expert_input.shape[0], *output.shape[1:]))
    reduce_scatter_as_all_reduce(group, shard, output.contiguous())
    return shard
