import logging
from itertools import combinations

import torch

from sglang.srt.environ import envs
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.communication.muse_spark_prefill_projection import (
    MuseSparkPrefillProjection,
)
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.runtime_context import attention_backends, get_exec, get_parallel

logger = logging.getLogger(__name__)

REGION_WORDS = 256
SMALL = 0.125


def reduction_motifs(world, device):
    triples = torch.tensor(list(combinations(range(world), 3)), device=device)
    words = torch.arange(triples.numel(), device=device)
    motifs = torch.zeros(world, REGION_WORDS, device=device, dtype=torch.bfloat16)
    motifs[triples.flatten(), words] = SMALL
    motifs[triples.roll(1, dims=1).flatten(), words] = 512
    motifs[triples.roll(2, dims=1).flatten(), words] = -512
    return triples, motifs


def decode_orders(output, triples, world):
    words = output.view(-1, REGION_WORDS)
    samples = words[:, : triples.numel()]
    small = samples == SMALL
    if not (samples.eq(0) | small).all() or not words[:, triples.numel() :].eq(0).all():
        return None
    if not small.view(-1, *triples.shape).sum(dim=-1).eq(1).all():
        return None
    counts = torch.zeros(words.shape[0], world, device=output.device, dtype=torch.int32)
    counts.scatter_add_(1, triples.flatten().expand_as(small), small.to(torch.int32))
    rank = torch.arange(world, device=output.device)
    order = counts.argsort(dim=-1, stable=True)
    if not counts.gather(1, order).eq(rank * (rank - 1) // 2).all():
        return None
    return order


def reduce_in_order(partials, order):
    region = torch.arange(order.shape[0], device=partials.device)
    parts = partials.view(partials.shape[0], order.shape[0], REGION_WORDS)
    out = parts[order[:, 0], region]
    for rank in order[:, 1:].unbind(-1):
        out.add_(parts[rank, region])
    return out


def pack_orders(order):
    shifts = 3 * torch.arange(order.shape[1], device=order.device)
    return (order << shifts).sum(dim=-1).to(torch.int32)


def agreed(group, recipe):
    votes = group.all_gather_object(recipe)
    return recipe is not None and all(peer == recipe for peer in votes)


def qualify_fold(group, arena, eager, replay):
    parts = arena.o_partials
    world, stripe, width = parts.shape
    rank = group.rank_in_group
    ready = None
    try:
        triples, motifs = reduction_motifs(world, parts.device)
        parts.view(-1, REGION_WORDS).copy_(motifs[rank])
        packed = parts.view(-1, width)
        graph = torch.cuda.CUDAGraph()
        ready = True
    except RuntimeError:
        pass
    if not agreed(group, ready):
        return False
    with layernorm_sp._pynccl_on(group):
        group.reduce_scatter_tensor(eager, packed)
        with torch.cuda.graph(graph):
            group.reduce_scatter_tensor(replay, packed)
    graph.replay()
    orders = None
    try:
        if torch.equal(eager, replay):
            orders = decode_orders(eager, triples, world)
        if orders is not None:
            generator = torch.Generator(device=parts.device)
            for peer, plane in enumerate(parts):
                plane.normal_(generator=generator.manual_seed(rank * world + peer))
    except RuntimeError:
        orders = None
    if not agreed(group, True if orders is not None else None):
        return False

    with layernorm_sp._pynccl_on(group):
        group.reduce_scatter_tensor(eager, packed)
    graph.replay()
    if not torch.equal(eager.view(torch.int16), replay.view(torch.int16)):
        return False
    try:
        for peer, plane in enumerate(parts):
            plane.normal_(generator=generator.manual_seed(peer * world + rank))
        folded = reduce_in_order(parts, orders).view(stripe, width)
        if not torch.equal(eager.view(torch.int16), folded.view(torch.int16)):
            return False
        arena.fold_orders.copy_(pack_orders(orders))
    except RuntimeError:
        return False
    return True


def qualify_projections(group, arena, qkv_weight, o_weight):
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    parts = arena.o_partials
    rank = group.rank_in_group
    stream = torch.cuda.current_stream(parts.device)
    qkv_expected = None
    try:
        generator = torch.Generator(device=parts.device).manual_seed(752)
        activation = parts.view(arena.rows, -1).normal_(generator=generator)
        shard = activation.chunk(group.world_size)[rank]
        qkv_expected = bf16_gemm_dispatch(activation, qkv_weight, None)
        stream.synchronize()
    except RuntimeError:
        qkv_expected = None
    if not agreed(group, True if qkv_expected is not None else None):
        return False

    arena.prefetch(qkv_weight)
    ready = None
    try:
        arena._project_qkv(shard)
        stream.synchronize()
        ready = True
    except RuntimeError:
        pass
    if not agreed(group, ready):
        return False

    result = arena._exchange_qkv()
    ready = None
    try:
        qkv_ok = torch.equal(qkv_expected.view(torch.int16), result.view(torch.int16))
        del qkv_expected
        if qkv_ok:
            heads = o_weight.new_empty((arena.rows, o_weight.shape[1]))
            heads.normal_(generator=generator.manual_seed(279 + rank))
            expected = bf16_gemm_dispatch(heads, o_weight, None)
            stock_output = torch.empty_like(parts[0])
            stream.synchronize()
            ready = True
    except RuntimeError:
        pass
    if not agreed(group, ready):
        return False

    with layernorm_sp._pynccl_on(group):
        group.reduce_scatter_tensor(stock_output, expected)
    del expected
    with arena.attention_weights(o_weight):
        pass
    try:
        partials = arena.output(heads)
        shifts = 3 * torch.arange(group.world_size, device=parts.device)
        order = ((arena.fold_orders[:, None] >> shifts) & 7).long()
        folded = reduce_in_order(partials, order).view_as(stock_output)
        return torch.equal(stock_output.view(torch.int16), folded.view(torch.int16))
    except RuntimeError:
        return False


@torch.no_grad()
def prepare_projection_startup(runner):
    from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
        get_prefill_num_tokens_to_capture,
    )
    from sglang.srt.models.muse_spark import MuseSpark1xModel

    parallel = get_parallel()
    group = parallel.tp_group
    if group.world_size != 8:
        return
    graph_config = get_exec().graph
    config = graph_config.cuda_graph_config.prefill
    comm = group.pynccl_comm
    recipe = None
    try:
        if (
            config.backend == Backend.BREAKABLE
            and config.bs
            and not graph_config.debug_cuda_graph
            and runner.startup_weight_load is None
            and runner.lora_manager is None
            and attention_backends() == ("fa3", "fa3")
            and parallel.pp_size == 1
            and not parallel.attn_dp_enabled
            and not parallel.enable_prefill_cp
            and layernorm_sp.sp_local_experts()
            and comm is not None
            and comm.available
            and torch.cuda.get_device_capability(comm.device) == (9, 0)
            and not envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
        ):
            model = runner.model.model.language_model
            if type(model) is MuseSpark1xModel:
                buckets = get_prefill_num_tokens_to_capture(config.bs)
                rows = buckets[-1]
                layer = model.layers[0].self_attn
                qkv, o = layer.qkv_proj.weight, layer.o_proj.weight
                table = torch.empty(
                    rows * o.shape[0] // (group.world_size * REGION_WORDS),
                    dtype=torch.int32,
                    device=o.device,
                )
                arena = MuseSparkPrefillProjection(group, rows, qkv, o, table)
                model.bind_prefill_projection(arena, validate_only=True)
                for decoder_layer in model.layers:
                    norm = decoder_layer._fused_attn_boundary.jit_kernel_kwargs()
                    if (
                        norm["post_norm_is_input_scale"]
                        or norm["post_weight"] is not None
                    ):
                        raise ValueError(
                            "Projected prefill requires unweighted attention post-norm"
                        )
                eager, replay = (
                    torch.empty_like(arena.o_partials[0]) for _ in range(2)
                )
                recipe = (
                    tuple(buckets),
                    tuple(qkv.shape),
                    tuple(o.shape),
                    comm.nccl_version,
                    tuple(group.ranks),
                )
    except (AttributeError, RuntimeError, ValueError):
        logger.info("Projected prefill refused")
    if not agreed(group, recipe):
        return
    if not agreed(group, True if qualify_fold(group, arena, eager, replay) else None):
        return
    del eager, replay
    if not agreed(group, True if qualify_projections(group, arena, qkv, o) else None):
        return

    def bind(backend, buckets):
        from sglang.srt.layers.attention.flashattention_backend import (
            FlashAttentionBackend,
        )

        ready = (
            rows in buckets
            and isinstance(backend, FlashAttentionBackend)
            and backend.fa_impl_ver == 3
        )
        if agreed(group, rows if ready else None):
            from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import (
                KernelBackend,
                get_fused_op_backend,
            )

            fp8 = (
                get_exec().kernel.enable_muse_spark_fp8_prefill_transport
                and (gather := layernorm_sp.available(group)) is not None
                and (arena.qkv_shape[0], arena.o_shape[1]) == (2304, 1024)
                and get_fused_op_backend() in (None, KernelBackend.TRITON)
                and all(
                    a.use_o_gate
                    and a._fused_qk_norm is not None
                    and (a.head_dim, a.q_size, a.kv_size) == (64, 1024, 128)
                    and not a._fused_qk_norm.is_torch_compile
                    and a._fa3_cache_accepts_precast(backend)
                    for a in (layer.self_attn for layer in model.layers)
                )
            )
            slot = None
            if fp8:
                workspace = gather.workspace()
                prefix = max(
                    gather.comm.max_pull_size, 2 * rows * model.config.moe_hidden_size
                )
                start = workspace.numel() - arena.o_weights.nbytes
                if start >= prefix and (workspace.data_ptr() + start) % 256 == 0:
                    slot = (
                        workspace[start:].view(torch.bfloat16).view_as(arena.o_weights)
                    )
            if agreed(group, True if slot is not None else None):
                arena.enable_fp8(slot)
                logger.info("Projected prefill uses FP8 Q/K/V exchange")
            model.bind_prefill_projection(arena)
            logger.info("Projected prefill bound for %d rows, DFlash=False", rows)

            from sglang.srt.layers.communication.muse_spark_split_activation import (
                SplitActivation,
            )

            return SplitActivation.prepare(
                model, arena, get_exec().kernel.muse_spark_split_experts
            )

    runner._projection_startup = bind
    logger.info("Projected prefill reserved for %d rows, DFlash=False", rows)
