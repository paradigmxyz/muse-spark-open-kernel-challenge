"""Sequence-parallel MoE block for Muse Spark prefill on Marlin (SM80-SM90).

Under TP every rank runs the per-row parts of a MoE block on all T tokens of a prefill
chunk: the post-attention boundary, the pooler, the pre-expert norm, the unpooler and the
post-FFN boundary. Here each rank runs them on its own n = ceil(T / tp) rows and the
residual stream stays row-sharded from layer to layer. Attention and the experts see the
same rows as before, so outputs are stock's except where a collective changes:

  attention             stock module on all T rows (its o_proj all-reduce unchanged)
  boundary 1, pooler,   this rank's n rows
  pre-expert norm
  router                at M = T with this rank's rows in place (see _router_logits), n rows kept
  all-gather            pooled rows (BF16 [T, 4096]) + top-k scores and ids
  experts               stock Marlin on all T rows (this rank's experts)
  all-reduce            stock's, then this rank's rows (or one reduce-scatter, see below)
  unpooler, boundary 2  n rows
  all-gather            next layer's attention input (BF16 [T, 8192])

Row slices of the pooler and unpooler GEMMs and of the norm kernels give the same bits as
the full-T calls (H200, cuBLAS 13: T 4096-16392). cuBLAS picks its GEMM kernel by M, so a
load-time self-test checks the pooler and unpooler at the smallest extend the stage takes,
the full chunk and one size between, on every rank, and turns the stage off if any differs. The router's narrow N makes cuBLAS
split K at small M, so it keeps M = T. The stock ``layernorm_sp`` path covers SM100 with
the TRT-LLM runner and raises on Marlin; this module is skipped whenever it is enabled.

Reduce-scatter: each "all-reduce, keep my rows" (the attention o_proj's and the post-MoE
one) can be one reduce-scatter of the same partial sums, half the bytes. It is used only
where it gives the very same bits: at load, a self-test on the real communicators runs RS
and AR + slice on random partial sums of the real widths at the chunked-prefill size,
through the forward's own calls, once on the eager communicators (torch.distributed) and once
on the ones graph_capture switches on (PyNccl, PyMscclpp), which the captured prefill graphs
replay; RS stays off unless torch.equal holds in both and on every rank. The
first eager calls of each passing size (the warmup forwards, or chunks above the captured
sizes) are checked again, and one mismatch turns RS off for later eager calls; a captured
graph keeps the path it was captured with, and no check runs under capture.

Layers whose experts are BF16 (Muse's first and last layer, stock's Triton path) run the
same stage, so the stream stays row-sharded from layer 0 to the end of the model. The last
layer has no next layer: its tail (residual gate of the post-FFN norm) runs on n rows,
then one gather. DFlash's hidden-state taps gather the stream when it is sharded
(capture()).

T is global and the gate depends only on T and the forward mode, so every rank takes the
same path. Attention data parallelism (attn_tp_size < tp_size) gives ranks different T, so
the stage stays off there.

CUDA graphs: on CUDA, stock captures prefill as breakable graphs up to chunked_prefill_size
(cuda_graph_config.default_prefill_backend, memory_hook's prefill max_bs), so extends of
SGLANG_MUSE_SPARK_SP_MOE_MIN_TOKENS tokens or more run the stage inside captured graphs: the
same kernels and collectives replay. Nothing here syncs the host under capture.
"""

import contextlib
import logging

import torch

from sglang.srt.utils.startup_notes import add_startup_note

logger = logging.getLogger(__name__)

# Real calls per (kind, T) that run both RS and AR + slice after the load-time self-test.
_RS_VERIFY_CALLS = 2


class _Settings:
    """Read once at load (post_load) from SGLang's env registry and the schedule."""

    enabled = False
    min_tokens = 4096
    reduce_scatter = False
    rs_sizes = ()
    bf16_layers = False


SETTINGS = _Settings()


def _read_settings():
    from sglang.srt.environ import envs
    from sglang.srt.layers import layernorm_sp

    SETTINGS.enabled = envs.SGLANG_MUSE_SPARK_SP_MOE.get() and not layernorm_sp.layernorm_sp_enabled()
    SETTINGS.min_tokens = envs.SGLANG_MUSE_SPARK_SP_MOE_MIN_TOKENS.get()
    SETTINGS.reduce_scatter = envs.SGLANG_MUSE_SPARK_SP_MOE_REDUCE_SCATTER.get()
    SETTINGS.bf16_layers = envs.SGLANG_MUSE_SPARK_SP_MOE_BF16_LAYERS.get()
    SETTINGS.rs_sizes = _chunk_sizes()


def _chunk_sizes():
    """The full prefill chunk: where long prompts spend their prefill time."""
    try:
        from sglang.srt.runtime_context import get_schedule

        chunk = get_schedule().chunked_prefill_size
    except Exception:  # noqa: BLE001
        return ()
    return (chunk,) if chunk and chunk > 0 else ()


def _tp():
    from sglang.srt.distributed import get_tp_group

    return get_tp_group()


def eligible(layer, forward_batch, T) -> bool:
    if not SETTINGS.enabled or T < SETTINGS.min_tokens:
        return False
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    if forward_batch.forward_mode != ForwardMode.EXTEND:  # not MIXED, verify, split prefill
        return False
    if not layer._sp_moe_ok:
        return False
    from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

    return get_global_experts_capturer() is None


def _rows(T, tp):
    n = (T + tp - 1) // tp
    return n, n * tp


def _gather_rows(group, x, T):
    """[n, ...] per rank -> [T, ...] (rank order, padding rows dropped)."""
    return group.all_gather(x.contiguous(), dim=0)[:T]


# --- reduce-scatter in place of all-reduce + slice --------------------------------------------------

_RS = {"ok": set(), "left": {}, "off": False, "attn_group": None}


def _agree(group, flag) -> bool:
    """MIN over the TP ranks (CPU group): every rank ends with the same answer."""
    import torch.distributed as dist

    t = torch.tensor([int(bool(flag))], dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=group.cpu_group)
    return bool(t.item())


def _rs_rows(group, x, n):
    out = x.new_empty((n,) + tuple(x.shape[1:]))
    group.reduce_scatter_tensor(out, x.contiguous())
    return out


def _check(group, x, ar, n, lo):
    """RS, then AR + slice of the same partial sums x (the AR may run in place, so it goes second).
    Returns (RS rows, AR rows, equal on every rank)."""
    rs = _rs_rows(group, x, n)
    ref = ar(x)[lo : lo + n]
    return rs, ref, _agree(group, torch.equal(rs, ref))


def rs_on(kind, T) -> bool:
    return not _RS["off"] and (kind, T) in _RS["ok"]


def _reduced_rows(kind, T, x, ar, group, n, lo):
    """This rank's n rows of sum-over-ranks(x), [T = n * tp, h]: RS where the self-test passed it."""
    key = (kind, T)
    if not rs_on(kind, T) or x.dtype != torch.bfloat16:
        return ar(x)[lo : lo + n]
    left = _RS["left"].get(key, 0)
    if left <= 0 or (x.is_cuda and torch.cuda.is_current_stream_capturing()):  # the check syncs the host
        return _rs_rows(group, x, n)
    _RS["left"][key] = left - 1
    rs, ref, eq = _check(group, x, ar, n, lo)
    if eq:
        return rs
    _RS["off"] = True
    logger.warning("SP MoE: reduce-scatter differs from all-reduce on a real call (%s, T=%d); all-reduce from now on",
                   kind, T)
    return ref


def _attn_group(attn, group):
    """The group stock's o_proj all-reduces over, when the RS path may replace it, else None.
    _attn_partial calls MuseSpark1xAttention.forward with skip_all_reduce=True (passed on to
    o_proj), so the module must be stock's."""
    from sglang.srt.models.muse_spark import MuseSpark1xAttention
    from sglang.srt.runtime_context import get_parallel

    o = getattr(attn, "o_proj", None)
    if type(attn).forward is not MuseSpark1xAttention.forward or o is None:
        return None
    if not (o.use_dp_attention_reduce and o.reduce_results and not o.use_decode_attn_tp
            and getattr(o, "bias", None) is None):
        return None
    ag = get_parallel().attn_tp_group
    if ag is None or ag.world_size != group.world_size or ag.rank_in_group != group.rank_in_group:
        return None
    return ag


def _attn_partial(attn, positions, x, forward_batch):
    """MuseSpark1xAttention.forward without the o_proj all-reduce: this rank's partial sums."""
    return attn(positions, x, forward_batch, skip_all_reduce=True)


@contextlib.contextmanager
def _graph_comms(*groups):
    """The communicators GroupCoordinator.graph_capture switches on (PyNccl, PyMscclpp), without capturing:
    collectives inside captured prefill graphs run there, eager ones on torch.distributed."""
    with contextlib.ExitStack() as stack:
        for g in {id(g): g for g in groups if g is not None}.values():
            for comm in (getattr(g, "pynccl_comm", None), getattr(g, "pymscclpp_comm", None)):
                if comm:
                    stack.enter_context(comm.change_state(enable=True))
        yield


def rs_selftest(model) -> dict:
    """At load, collective on every TP rank (before any graph capture): which (kind, T) use RS. Each case runs
    twice, on the eager communicators and on the graph-mode ones, and RS is used only where both give AR's bits."""
    _RS.update(ok=set(), left={}, off=False, attn_group=None)
    if not (SETTINGS.enabled and SETTINGS.reduce_scatter):
        return {}
    group = _tp()
    tp, rank = group.world_size, group.rank_in_group
    first = next((la for la in model.model.language_model.layers if la._sp_moe_ok), None)
    if tp == 1 or first is None:
        return {}
    from sglang.srt.distributed import tensor_model_parallel_all_reduce

    ag = _attn_group(first.self_attn, group)
    if not _agree(group, ag is not None):
        ag = None
    dev = first.mlp.post_expert_proj.weight.device
    h_moe = first.mlp.post_expert_proj.weight.shape[1]
    sizes = [T for T in SETTINGS.rs_sizes if T % tp == 0 and T >= SETTINGS.min_tokens]
    verdict = {}
    for mode in ("eager", "graph"):
        comms = _graph_comms(group, ag) if mode == "graph" else contextlib.nullcontext()
        with comms:
            for T in sizes:
                n = T // tp
                lo = rank * n
                gen = torch.Generator(device=dev).manual_seed(7919 * T + rank)  # each rank its own partial sums
                x = (torch.randn(T, h_moe, generator=gen, device=dev) * 0.05).to(torch.bfloat16)
                eq = _check(group, x, tensor_model_parallel_all_reduce, n, lo)[2]
                verdict[("moe", T)] = verdict.get(("moe", T), True) and eq
                del x
                if ag is not None:
                    o = first.self_attn.o_proj
                    xin = (torch.randn(T, o.input_size_per_partition, generator=gen, device=dev) * 0.05).to(
                        torch.bfloat16)
                    part, _ = o(xin, skip_all_reduce=True)  # the forward's own GEMM and buffer
                    del xin
                    eq = _check(ag, part, ag.all_reduce, n, lo)[2]
                    verdict[("attn", T)] = verdict.get(("attn", T), True) and eq
                    del part
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    _RS["ok"] = {k for k, v in verdict.items() if v}
    _RS["left"] = {k: _RS_VERIFY_CALLS for k in _RS["ok"]}
    _RS["attn_group"] = ag
    if rank == 0:
        for (kind, T), v in sorted(verdict.items()):
            logger.info("SP MoE: reduce-scatter %s at T=%d (eager and graph communicators): %s", kind, T,
                        "bit-identical, on" if v else "differs, off")
    return verdict


# --- the layer ---------------------------------------------------------------------------------------


def capture(stream, dtype, positions):
    """DFlash hidden-state tap: the full stream, also when this stage row-sharded it. With the stage off
    (e.g. stock layernorm_sp, which shards the stream itself and gathers at the model's exit) it is stock's."""
    T = positions.shape[0]
    if not SETTINGS.enabled or stream.shape[0] == T:
        return stream.to(dtype)
    return _gather_rows(_tp(), stream.to(dtype), T)


def _router_logits(mlp, x, use_split2, T, n, lo):
    """The router GEMM at M = T, with this rank's rows at their full-batch positions, then this rank's n rows.
    Its N (the expert count) is narrow, so at M = T / tp cuBLAS may split K (H200, cuBLAS 13: from about
    1250 rows down) and the logits change in the last bits, which can flip routes. At M = T it runs the
    full batch's own tile. A GEMM never mixes rows, so the other rows (left uninitialized) cannot change
    these. Where the split starts depends on the cuBLAS version, so there is no size threshold."""
    real = max(0, min(n, T - lo))
    full = x.new_empty((T, x.shape[1]))
    full[lo : lo + real] = x[:real]
    out = mlp.gate.forward_split2(full) if use_split2 else mlp.gate(full)
    logits = out.new_zeros((n, out.shape[1]))  # padding rows (last rank): dropped by the gathers
    logits[:real] = out[lo : lo + real]
    return logits


def layer_forward(layer, positions, stream, attn_input, forward_batch):
    """MuseSpark1xDecoderLayer.forward on this rank's rows: (stream, next_attn_input), or None for stock."""
    from sglang.srt.distributed import tensor_model_parallel_all_reduce
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
    from sglang.srt.models.muse_spark import _use_split_bf16_router

    T = attn_input.shape[0]
    if not eligible(layer, forward_batch, T):
        return None
    group = _tp()
    tp, rank = group.world_size, group.rank_in_group
    n, Tp = _rows(T, tp)
    lo = rank * n
    if stream.shape[0] == T:  # first SP layer: keep this rank's rows (zero padding rows)
        if Tp != T:
            stream = torch.nn.functional.pad(stream, (0, 0, 0, Tp - T))
        stream = stream[lo : lo + n].contiguous()
    elif stream.shape[0] != n:
        raise RuntimeError(f"SP MoE: stream rows {stream.shape[0]}, expected {T} or {n}")

    if rs_on("attn", T):
        ag = _RS["attn_group"]
        part = _attn_partial(layer.self_attn, positions, attn_input, forward_batch)
        attn_s = _reduced_rows("attn", T, part, ag.all_reduce, ag, n, lo)
        del part
    else:
        attn_output = layer.self_attn(positions, attn_input, forward_batch)
        if Tp != T:
            attn_output = torch.nn.functional.pad(attn_output, (0, 0, 0, Tp - T))
        attn_s = attn_output[lo : lo + n]

    # Router precision is picked from the global T, as the stock forward picks it.
    router_dtype = layer._router_dtype
    if router_dtype is not None and _use_split_bf16_router(T):
        router_dtype = None
    ffn_in, stream, router_in = layer._fused_attn_boundary(
        stream, attn_s, branch_dtype=layer.operator_dtype, router_dtype=router_dtype
    )

    mlp = layer.mlp
    use_split2 = (
        mlp.router_in_fp32
        and _use_split_bf16_router(T)
        and mlp.gate.weight.dtype == torch.float32
        and ffn_in.dtype in (torch.bfloat16, torch.float16)
    )
    if not use_split2 and router_in is None:
        router_in = ffn_in.float() if mlp.router_in_fp32 else ffn_in
    expert_in = bf16_gemm_dispatch(ffn_in, mlp.pre_expert_proj.weight, None)
    logits = _router_logits(mlp, ffn_in if use_split2 else router_in, use_split2, T, n, lo)
    scores, ids, _ = mlp._routing_op()(None, logits, mlp.top_k, True, want_packed=True)
    if mlp.pre_expert_norm is not None:
        expert_in = mlp.pre_expert_norm(expert_in)

    expert_in = _gather_rows(group, expert_in, T)
    scores = _gather_rows(group, scores, T)
    ids = _gather_rows(group, ids, T)
    out = mlp.experts(expert_in, scores, ids, mlp.experts.post_expert_norm)
    del expert_in
    if rs_on("moe", T):
        out_s = _reduced_rows("moe", T, out, tensor_model_parallel_all_reduce, group, n, lo)
    else:
        out = tensor_model_parallel_all_reduce(out)
        if Tp != T:
            out = torch.nn.functional.pad(out, (0, 0, 0, Tp - T))
        out_s = out[lo : lo + n]
    ffn_out = bf16_gemm_dispatch(out_s.contiguous(), mlp.post_expert_proj.weight, None)
    del out_s, out
    if layer._fused_ffn_boundary is None:  # the model's last layer: stock's tail, no next input
        stream = layer.post_feedforward_residual_gate(stream, layer.post_feedforward_layernorm(ffn_out))
        return _gather_rows(group, stream, T), None
    next_in, stream, _ = layer._fused_ffn_boundary(stream, ffn_out, branch_dtype=layer.operator_dtype)
    next_in = _gather_rows(group, next_in, T)
    if layer._sp_moe_last:
        stream = _gather_rows(group, stream, T)
    return stream, next_in


def _bf16_experts(mlp, experts) -> bool:
    """Muse's BF16-expert layers on stock's eager Triton path (pre-expert norm outside, then the experts on all
    T rows, as stock's _forward_experts runs a non-NVFP4 layer)."""
    return (SETTINGS.bf16_layers and getattr(mlp, "nvfp4_checkpoint", True) is False
            and type(experts).__name__ == "MuseSpark1xBf16Experts"
            and getattr(experts, "use_triton", False) and not getattr(experts, "use_trtllm", False))


def mark_layers(model) -> int:
    """Which layers may run the stage (Marlin NVFP4 or Triton BF16 experts, stock module layout), and the
    last layer of each run, which hands a full stream to the next (stock) layer."""
    layers = model.model.language_model.layers
    ok = []
    from sglang.srt.runtime_context import get_parallel

    ag = get_parallel().attn_tp_group
    # Attention DP: each attention group runs its own requests, so ranks see different T. TP 1: nothing to shard.
    same_rows = ag is not None and ag.world_size == _tp().world_size and _tp().world_size > 1
    for i, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        experts = getattr(mlp, "experts", None)
        last = i + 1 == len(layers)
        good = (
            SETTINGS.enabled
            and same_rows
            and getattr(layer, "is_moe_layer", False)
            and (getattr(experts, "use_marlin", False) or _bf16_experts(mlp, experts))
            and getattr(mlp, "pre_expert_proj", None) is not None
            and getattr(mlp, "post_expert_proj", None) is not None
            and getattr(mlp, "moe_tp_size", 1) == 1
            and layer._fused_attn_boundary is not None
            and (layer._fused_ffn_boundary is not None or last)
        )
        ok.append(good)
    for i, layer in enumerate(layers):
        layer._sp_moe_ok = ok[i]
        layer._sp_moe_last = ok[i] and (i + 1 >= len(layers) or not ok[i + 1])
    return sum(ok)


def _gemm_sizes():
    """Extend sizes the GEMM self-test covers: the stage's smallest, the full chunk, and one in between."""
    lo, hi = SETTINGS.min_tokens, max(SETTINGS.rs_sizes, default=0)
    return sorted({lo, hi, (lo + hi) // 2 + 1} if hi > lo else {lo})


def gemm_selftest(model) -> bool:
    """At load, collective on every TP rank: the pooler and unpooler GEMMs on this rank's n rows give the
    bits of the full-T call (cuBLAS picks its kernel by M, so a row slice could round differently).
    The stage turns off on every rank unless every projection shape agrees at every tested size."""
    group = _tp()
    tp, rank = group.world_size, group.rank_in_group
    layers = [la for la in model.model.language_model.layers if la._sp_moe_ok]
    if not layers:
        return True
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    weights = {}
    for la in layers:  # one check per projection shape
        for w in (la.mlp.pre_expert_proj.weight, la.mlp.post_expert_proj.weight):
            weights.setdefault((tuple(w.shape), w.dtype), w)
    ok = True
    for T in _gemm_sizes():
        n, Tp = _rows(T, tp)
        lo = rank * n
        for w in weights.values():
            gen = torch.Generator(device=w.device).manual_seed(104729 * T + w.shape[1])
            x = (torch.randn(Tp, w.shape[1], generator=gen, device=w.device) * 0.05).to(torch.bfloat16)
            x[T:] = 0  # the last rank's padding rows, as the stage pads them
            full = bf16_gemm_dispatch(x[:T], w, None)
            part = bf16_gemm_dispatch(x[lo : lo + n].contiguous(), w, None)
            real = max(0, min(n, T - lo))
            ok = ok and torch.equal(part[:real], full[lo : lo + real])
            del x, full, part
    ok = _agree(group, ok)
    if not ok:
        for la in layers:
            la._sp_moe_ok = la._sp_moe_last = False
    if rank == 0:
        logger.info("SP MoE: pooler/unpooler row slices at T=%s: %s", _gemm_sizes(),
                    "bit-identical, on" if ok else "differ from the full-batch GEMM, stage off")
    return ok


def post_load(model) -> None:
    """After stock post-load, on every TP rank (the self-tests are collective), before graph capture. Runs once:
    load_weights() calls it again on weight updates, after the graphs are captured."""
    if getattr(model, "_sp_moe_loaded", False):
        return
    model._sp_moe_loaded = True
    _read_settings()
    n = mark_layers(model)
    stage = bool(n) and gemm_selftest(model)
    if stage:
        logger.info("SP MoE prefill: %d layers, extends of at least %d tokens", n, SETTINGS.min_tokens)
    rs = rs_selftest(model)
    add_startup_note(
        "sp moe prefill",
        f"{'on' if stage else 'off'}, {n} layers; reduce-scatter "
        + (", ".join(f"{kind} T={T} {'on' if v else 'off'}" for (kind, T), v in sorted(rs.items())) or "not used"),
    )
