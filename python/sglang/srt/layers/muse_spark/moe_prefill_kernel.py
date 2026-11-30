"""Capture-safe Marlin-layout expert projections for large pure EXTEND batches."""

import torch
from torch import Tensor

MIN_TOKENS = 4096
MAX_TOKENS = 16384
_NATIVE = {}
QUALIFICATION_TOKENS = (MIN_TOKENS, 8192, MAX_TOKENS)


def eligible(layer, x):
    meta = getattr(layer, "_mpk_meta", None)
    return (
        meta is not None
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and x.shape[0] in meta._mpk_graph_tokens
    )


def prepare_native(device):
    from sglang.srt.layers.muse_spark.prefill_nvrtc import Kernel

    if torch.cuda.get_device_capability(device) != (9, 0):
        raise ValueError("requires SM90")
    with torch.cuda.device(device):
        if device.index not in _NATIVE:
            _NATIVE[device.index] = Kernel(
                2 * torch.cuda.get_device_properties(device).multi_processor_count
            )


@torch.library.custom_op(
    "sglang::muse_prefill_wgmma_out", mutates_args=("out",), device_types="cuda"
)
def _project(
    x: Tensor,
    w: Tensor,
    s: Tensor,
    gs: Tensor,
    perm: Tensor,
    pairs: Tensor,
    queue: Tensor,
    out: Tensor,
    divisor: int,
) -> None:
    kernel = _NATIVE[x.device.index]
    n, k = out.shape[-1], x.shape[-1]
    kernel.run(
        (x, w, s, gs, perm, pairs, queue, out),
        (queue.shape[0], n, k, divisor),
        torch.cuda.current_stream(x.device).cuda_stream,
    )


@_project.register_fake
def _fake_project(x, w, s, gs, perm, pairs, queue, out, divisor):
    return None


def scratch_bytes(tokens, topk, experts):
    slots = tokens * topk
    blocks = (slots + 255) // 256
    # Packed pairs, histogram + scan, bases, four queue columns, mapped IDs.
    # The two large BF16 buffers have the same shapes/lifetimes as Marlin's.
    return 8 * slots + 8 * experts * blocks + 20 * experts + (1 << 20)


def working_bytes(layer, tokens):
    """Total call-owned BF16 buffers plus routing; storage aliases gate/down.

    Marlin has the same large BF16 buffers. This is total temporary memory, not
    extra memory relative to Marlin or retained serving graph-pool memory.
    """
    h, i, k = layer.hidden_size, layer.intermediate_size_per_partition, layer.top_k
    return 2 * tokens * k * (max(h, 2 * i) + i) + scratch_bytes(
        tokens, k, layer.num_local_experts
    )


def check_memory(layer, tokens):
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info(layer.w13_weight.device)
    # Keep room for the input, combined clone, sampled Marlin references, CUDA
    # libraries, allocator rounding and the disposable worker's context.
    required = (
        working_bytes(layer, tokens) + 2 * tokens * layer.hidden_size * 2 + (1 << 30)
    )
    if free < required:
        raise MemoryError(f"T={tokens} needs {required} free bytes; observed {free}")


def warm_routes(device, layers, tokens):
    from sglang.srt.layers.muse_spark.prefill_queue import route

    for experts in sorted({l.num_local_experts for l in layers}):
        for n in sorted(tokens):
            ids = torch.full((n, 8), -1, dtype=torch.int32, device=device)
            route(ids, experts)
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()


def prepare_layer(layer):
    from sglang.srt.layers.muse_spark.decode_gate import _metadata

    if (
        layer.hidden_size % 256
        or layer.intermediate_size_per_partition % 256
        or layer.top_k != 8
        or not 1 <= layer.num_local_experts <= 256
    ):
        raise ValueError("unsupported expert geometry")
    # Reuse the merged decode gate's bounded real-Marlin layout validation;
    # avoid allocating full N*K int64 permutation probes in every TP child.
    return _metadata(layer)


def evaluate(layer, meta, x, ids, *, portable=False):
    from sglang.kernels.ops.activation.activation import silu_and_mul
    from sglang.srt.layers.muse_spark.prefill_queue import portable_tiles, route

    pairs, queue = route(ids, layer.num_local_experts)
    topk = ids.shape[1]
    slots, h, i = ids.numel(), x.shape[1], layer.intermediate_size_per_partition
    storage = x.new_empty(slots * max(h, 2 * i))
    gate = storage[: slots * 2 * i].view(slots, 2 * i)
    act = x.new_empty((slots, i))
    down = storage[: slots * h].view(slots, h)
    if portable:
        from sglang.srt.layers.muse_spark.nvfp4_triton_moe import _get_grouped_kernel

        schedule = portable_tiles(queue, slots)

    def gemm(prefix, layout, scale_map, gs, src, dst, divisor):
        w, s = (
            getattr(layer, prefix + "_weight"),
            getattr(layer, prefix + "_weight_scale"),
        )
        if portable:
            _get_grouped_kernel()[(schedule.shape[0], layout.n // 64)](
                w,
                s.view(torch.uint8),
                layout.p,
                scale_map,
                meta.lut,
                gs,
                src,
                pairs,
                schedule,
                dst,
                layout.n,
                layout.k,
                src.stride(0),
                1,
                divisor,
                True,
                True,
                64,
                64,
                32,
                False,
                PADDED_SCHEDULE=True,
            )
        else:
            _project(
                src, w, s.view(torch.uint8), gs, layout.p, pairs, queue, dst, divisor
            )

    gemm("w13", meta.layout13, meta.map13, meta.gs13, x, gate, topk)
    silu_and_mul(gate, act, expert_ids=ids.view(-1), expert_step=1)
    gemm("w2", meta.layout2, meta.map2, meta.gs2, act, down, 1)
    return down.view(x.shape[0], topk, h)


def combine(layer, outputs, ids, weights):
    from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
        fused_post_expert_norm_weighted_sum,
    )

    return fused_post_expert_norm_weighted_sum(
        outputs,
        weights,
        norm_weight=layer._post_expert_norm_weight,
        eps=layer._post_expert_norm_eps,
        weight_first=layer._post_expert_norm_weight_first,
        slot_expert_ids=ids,
    )


def local_ids(layer, ids):
    from sglang.srt.layers.moe.token_dispatcher.standard import (
        _map_topk_ids_to_local_experts,
    )

    ids = ids.to(torch.int32)
    if layer._expert_map is not None:
        ids = _map_topk_ids_to_local_experts(ids, layer._expert_map)
    return ids.contiguous()


def inputs(layer, size, seed, *, hot=False):
    device = layer.w13_weight.device
    rng = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(
        (size, layer.hidden_size), device=device, dtype=torch.bfloat16, generator=rng
    )
    # Sample without replacement from a reproducible, moderately skewed router.
    # Global routes retain remote slots under EP. These are synthetic inputs.
    logits = torch.randn((size, layer.global_num_experts), device=device, generator=rng)
    if hot:
        logits[:, layer.local_expert_offset : layer.local_expert_offset + 3] += 5.0
    else:
        logits += (
            torch.arange(layer.global_num_experts, device=device)
            % layer.num_local_experts
        ) * (1.2 / max(1, layer.num_local_experts - 1)) - 0.6
    values, ids = logits.topk(layer.top_k)
    return x, values.softmax(dim=-1), ids.int()


def noise_check(actual, ref1, ref2, valid):
    # Compare each local slot to two legitimate Marlin tilings. At tiny T both
    # tilings can be bit-identical, which would demand bit equality from any other
    # FP32 accumulation order, so each element may also differ by 2 BF16 ulps of
    # the reference, and each row by 1 ulp RMS. This is qualification, not a KL bound.
    a, b, c = actual[valid].float(), ref1[valid].float(), ref2[valid].float()
    if a.numel() == 0:
        raise ValueError("self-test generated no local routes")
    err, noise = a - b, c - b
    peak = err.abs().amax(dim=-1)
    if not torch.isfinite(peak).all().item() or not torch.isfinite(noise).all().item():
        raise ValueError("non-finite expert output in comparison")
    maximum = peak.amax().item()
    ulp = torch.exp2(torch.floor(torch.log2(b.abs().clamp_min(2.0**-126))) - 7)
    bound = torch.maximum(noise.abs().amax(dim=-1, keepdim=True), 2 * ulp)
    ok = (
        (err.abs() <= bound).all(dim=-1)
        & (err.norm(dim=-1) <= torch.maximum(noise.norm(dim=-1), ulp.norm(dim=-1)))
    ).all()
    return bool(ok.item()), maximum


def qualify(layer, meta, capture, tokens=None):
    n = tokens if tokens is not None else (MIN_TOKENS if capture else 96)
    check_memory(layer, n)
    x, scores, gids = inputs(layer, n, 8717, hot=True)
    if not capture:
        # Each real local expert is tested, including experts a skewed random
        # router would otherwise omit. Remote routes are tested by capture cases.
        routes = torch.arange(n * layer.top_k, device=x.device).view(n, layer.top_k)
        gids.copy_((routes % layer.num_local_experts + layer.local_expert_offset).int())
    ids = local_ids(layer, gids)
    check_graph = None
    if capture:
        evaluate(layer, meta, x, ids)
        torch.cuda.synchronize(x.device)
        torch.cuda.empty_cache()
        check_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(check_graph):
            result = evaluate(layer, meta, x, ids)
    maximum = 0.0
    for iteration in range(2 if capture else 1):
        if iteration:
            nx, nw, ni = inputs(layer, n, 92)
            x.copy_(nx)
            scores.copy_(nw)
            gids.copy_(ni)
            ids.copy_(local_ids(layer, ni))
        if check_graph is None:
            result = evaluate(layer, meta, x, ids)
        else:
            check_graph.replay()
        # GEMM reductions are row-independent. Sample throughout a real serving
        # graph and keep both comparison workspaces small during qualification.
        selected = torch.arange(257 if capture else n, device=x.device)
        if capture:
            selected = selected * (n - 1) // 256
        sx, sw, sg = x[selected], scores[selected], gids[selected]
        a, _ = layer._marlin_expert_outputs(sx, sw, sg, reference_block_size=16)
        b, _ = layer._marlin_expert_outputs(sx, sw, sg, reference_block_size=64)
        ok, diff = noise_check(result[selected], a, b, ids[selected] >= 0)
        maximum = max(maximum, diff)
        if not ok:
            return False, diff
        actual = combine(layer, result[selected], ids[selected], sw)
        ca, cb = (
            combine(layer, a, ids[selected], sw),
            combine(layer, b, ids[selected], sw),
        )
        ok, diff = noise_check(
            actual[:, None],
            ca[:, None],
            cb[:, None],
            torch.ones((selected.numel(), 1), device=x.device, dtype=torch.bool),
        )
        maximum = max(maximum, diff)
        if not ok:
            return False, maximum
        if check_graph is not None:
            saved = result[selected].clone()
            check_graph.replay()
            valid = ids[selected] >= 0
            if not torch.equal(saved[valid], result[selected][valid]):
                raise ValueError("prefill graph output is nondeterministic")
    return True, maximum
