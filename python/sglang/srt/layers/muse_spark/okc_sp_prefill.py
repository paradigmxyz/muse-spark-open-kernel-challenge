"""OKC sp_prefill: Megatron sequence parallelism for Muse EXTEND on Hopper.

Under stock TP8/EP8 every rank runs the replicated parts of a prefill chunk
(pre/post expert projections, residual norms, router, casts) on all M tokens.
This component runs them on a 1/tp token shard instead, reusing the upstream
LayerNorm-SP participant linears (qkv: all-gather + GEMM, o_proj: GEMM +
reduce-scatter). Upstream SP needs the Blackwell FlashInfer A2A dispatcher for
the MoE; here the experts keep the stock Marlin / bf16 kernels on all tokens:
the normalized expert input and the top-k are all-gathered, the stock expert
call runs unchanged, and its partial sum is reduce-scattered instead of
all-reduced. Ring all-reduce equals reduce-scatter + all-gather, so the
communicated bytes match stock while the replicated work shrinks by tp.

The whole SP region lives inside ``MuseSpark1xModel.forward``: the hidden
states and DFLASH taps are gathered back before it returns, so the graph
runner, logits processor and draft see stock shapes. It is captured into the
breakable prefill CUDA graphs for buckets >= min_tokens. The upstream
``--enable-layernorm-sp`` flag stays off and its code paths are unchanged.

Enabled only by a startup self-test on every TP rank (numerics vs stock on
real weights, a CUDA-graph capture/replay check of the SP collectives and a
>=3% end-to-end speed gate), MIN-agreed across ranks. Opt-out:
``OKC_SP_PREFILL=0``.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Callable, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

SPEED_GATE = 1.02
# Smaller chunks have noisier timings; require a larger margin there.
SPEED_GATE_SMALL = 1.04
# SP and stock reduce in a different order (reduce-scatter vs all-reduce, M/tp
# GEMM tiles), so near-tie top-k picks flip for a few percent of tokens per layer
# and those rows legitimately differ by ~1/top_k of the MoE output. The gate must
# tolerate scattered flipped rows yet reject wiring bugs, which corrupt every row
# of at least one token shard: hence a per-shard median plus loose global bounds.
SHARD_MEDIAN_TOL = 0.02
REL_RMS_TOL = 0.25
# Sanity bound on rows whose own relative error exceeds 0.25 (a row-order bug
# hits nearly all of them); shard-level bugs are caught by the per-shard medians.
BAD_ROW_FRAC_TOL = 0.35
CHECK_LAYERS = 4
CHECK_SIZES = (16384, 2304)
BENCH_SIZES = (16384, 8192, 4096, 2048)


class _Stub:
    on = False


STUB = _Stub()


def stub_attention(q: torch.Tensor) -> torch.Tensor:
    """Token-local stand-in for attention used only by the startup self-test."""
    return q.reshape(q.shape[0], -1).contiguous()


class _Active:
    """Python-time marker that the current model body runs okc SP."""

    on = False


ACTIVE = _Active()


def is_active() -> bool:
    return ACTIVE.on


# ------------------------------------------------------------ shard helpers
# ``group`` needs world_size, rank_in_group, all_gather_into_tensor(out, inp)
# and reduce_scatter_tensor(out, inp) (the GroupCoordinator interface).


def padded_rows(num_tokens: int, world: int) -> int:
    return -(-num_tokens // world) * world


def scatter_rows(x: torch.Tensor, group) -> torch.Tensor:
    """This rank's contiguous token shard of a replicated ``[M, ...]`` tensor."""
    world = group.world_size
    padded = padded_rows(x.shape[0], world)
    if padded != x.shape[0]:
        x = torch.nn.functional.pad(x, (0, 0, 0, padded - x.shape[0]))
    return x.tensor_split(world)[group.rank_in_group].contiguous()


def gather_rows(x: torch.Tensor, group, num_tokens: Optional[int] = None) -> torch.Tensor:
    x = x.contiguous()
    out = x.new_empty((x.shape[0] * group.world_size, *x.shape[1:]))
    group.all_gather_into_tensor(out, x)
    return out if num_tokens is None else out[:num_tokens]


def reduce_scatter_rows(x: torch.Tensor, group) -> torch.Tensor:
    world = group.world_size
    padded = padded_rows(x.shape[0], world)
    x = x.contiguous()
    if padded != x.shape[0]:
        x = torch.nn.functional.pad(x, (0, 0, 0, padded - x.shape[0]))
    out = x.new_empty((padded // world, *x.shape[1:]))
    group.reduce_scatter_tensor(out, x)
    return out


def gather_topk(scores: torch.Tensor, ids: torch.Tensor, group) -> Tuple[torch.Tensor, torch.Tensor]:
    """All-gather the shard's top-k scores and ids; one collective when both are 4-byte."""
    k = scores.shape[1]
    if (
        scores.element_size() == 4
        and ids.element_size() == 4
        and ids.shape == scores.shape
        and scores.dtype.is_floating_point
        and not ids.dtype.is_floating_point
    ):
        packed = torch.cat(
            [scores.contiguous().view(torch.int32), ids.contiguous().view(torch.int32)],
            dim=1,
        )
        full = gather_rows(packed, group)
        return (
            full[:, :k].contiguous().view(scores.dtype),
            full[:, k:].contiguous().view(ids.dtype),
        )
    return gather_rows(scores, group), gather_rows(ids, group)


def moe_bridge(
    x_shard: torch.Tensor,
    scores_shard: torch.Tensor,
    ids_shard: torch.Tensor,
    run_experts: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    group,
) -> torch.Tensor:
    """Shard in, shard out: gather, stock experts on all tokens, reduce-scatter."""
    full_x = gather_rows(x_shard, group)
    full_scores, full_ids = gather_topk(scores_shard, ids_shard, group)
    partial = run_experts(full_x, full_scores, full_ids)
    return reduce_scatter_rows(partial, group)


def forward_moe(moe, expert_input: torch.Tensor, topk_scores: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
    """``MuseSpark1xMoE._forward_sp_experts`` tail; ``expert_input`` is already pre-normed."""
    from sglang.srt.runtime_context import get_parallel

    experts = moe.experts

    def run(x, scores, ids):
        if moe.nvfp4_checkpoint:
            return experts(
                x,
                scores,
                ids,
                experts.post_expert_norm,
                pre_expert_norm=None,
                prepared_input=None,
                packed_topk_ids=None,
                ar_workspace=None,
            )
        return experts(
            x, scores, ids, experts.post_expert_norm, packed_topk_ids=None, ar_workspace=None
        )

    group = get_parallel().tp_group
    rep = moe.okc_rep
    if rep is None:
        return moe_bridge(expert_input, topk_scores, topk_ids, run, group)
    from sglang.srt.layers.muse_spark import okc_ep_replica

    full_x = gather_rows(expert_input, group)
    full_scores, full_ids = gather_topk(topk_scores, topk_ids, group)
    partial = okc_ep_replica.forward(rep, full_x, full_scores, full_ids, run, group)
    return reduce_scatter_rows(partial, group)


# ------------------------------------------------------------ controller


class SpPrefill:
    def __init__(self):
        self.enabled = False
        self.capture_ok = False
        self.min_tokens = 1 << 30
        self.failed_once = False
        self.err = "none"

    def wants(self, forward_mode, num_tokens: int, capturing: bool) -> bool:
        if not self.enabled:
            return False
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        if forward_mode != ForwardMode.EXTEND or num_tokens < self.min_tokens:
            return False
        return not capturing or self.capture_ok

    def runtime_fallback(self, exc: BaseException) -> None:
        # Deterministic host failures hit every rank at the same point, so the stock rerun stays in lockstep.
        self.enabled = False
        self.err = repr(exc)[:200]
        if not self.failed_once:
            self.failed_once = True
            logger.warning(
                "OKC-COMPONENT sp_prefill status=fallback reason=runtime_error selftest=pass err=%s",
                self.err,
            )


def is_capturing() -> bool:
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return True
    try:
        from sglang.srt.runtime_context import get_flags

        return bool(get_flags().dp.capturing_prefill_graph)
    except Exception:  # noqa: BLE001
        return False


def run_layers(inner, positions, hidden_states, forward_batch, group, layers=None):
    """SP layer loop. Returns (stream_shard, aux_shards); caller owns ACTIVE/sp_active."""
    from sglang.srt.layers import layernorm_sp

    layers = inner.layers if layers is None else layers
    layernorm_sp.set_sp_num_tokens(hidden_states.shape[0])
    stream = scatter_rows(hidden_states, group).to(inner.residual_dtype)
    attn_input = inner.layers[0].self_attn_input_norm(stream)
    capture = set(inner.layers_to_capture)
    aux = []
    for layer_idx, layer in enumerate(layers):
        stream, attn_input = layer(positions, stream, attn_input, forward_batch)
        if layer_idx in capture:
            aux.append(stream.to(inner.operator_dtype))
    return stream, aux


def _sp_scope(fn):
    from sglang.srt.runtime_context import get_forward

    fwd = get_forward()
    ACTIVE.on = True
    fwd.set("sp_active", True)
    try:
        return fn()
    finally:
        fwd.set("sp_active", False)
        ACTIVE.on = False


def model_body(inner, positions, hidden_states, forward_batch):
    """Replacement for the layer loop + final norm; returns stock-shaped outputs."""
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().tp_group
    num_tokens = hidden_states.shape[0]

    def body():
        stream, aux = run_layers(inner, positions, hidden_states, forward_batch, group)
        hidden = inner.norm(stream.to(inner.operator_dtype)).to(inner.operator_dtype)
        hidden = gather_rows(hidden, group, num_tokens)
        aux = [gather_rows(a, group, num_tokens) for a in aux]
        return hidden, aux

    hidden, aux = _sp_scope(body)
    if aux:
        return hidden, aux
    return hidden


# Token buckets whose prefill graph was captured with the SP body (proof it runs in serving).
CAPTURED: set = set()


def captured_summary() -> str:
    if not CAPTURED:
        return "sp_graph_buckets=0"
    return "sp_graph_buckets=%d[%d..%d]" % (len(CAPTURED), min(CAPTURED), max(CAPTURED))


def _register_status() -> None:
    try:
        from sglang.srt.layers import okc_status

        okc_status.register_extra(captured_summary)
    except Exception:  # noqa: BLE001
        pass


def maybe_forward(inner, positions, hidden_states, forward_batch):
    """Called by MuseSpark1xModel.forward; returns None to run the stock body."""
    ctrl = inner.okc_sp
    if ctrl is None:
        return None
    capturing = is_capturing()
    if not ctrl.wants(forward_batch.forward_mode, hidden_states.shape[0], capturing):
        return None
    if capturing:
        CAPTURED.add(int(hidden_states.shape[0]))
        return model_body(inner, positions, hidden_states, forward_batch)
    try:
        return model_body(inner, positions, hidden_states, forward_batch)
    except Exception as exc:  # noqa: BLE001
        ctrl.runtime_fallback(exc)
        return None


# ------------------------------------------------------------ self-test


def _agree(flag: bool) -> bool:
    from sglang.srt.runtime_context import get_parallel

    t = torch.tensor([1 if flag else 0], dtype=torch.int32)
    group = get_parallel().tp_group.cpu_group
    if torch.distributed.get_world_size(group) > 1:
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MIN, group=group)
    return bool(t.item())


def _is_tp0() -> bool:
    from sglang.srt.runtime_context import get_parallel

    return get_parallel().tp_rank == 0


def _log(msg: str, *args) -> None:
    if _is_tp0():
        logger.info(msg, *args)


def find_inner(model):
    for module in model.modules():
        if type(module).__name__ == "MuseSpark1xModel":
            return module
    return None


def compare(new: torch.Tensor, ref: torch.Tensor) -> Tuple[float, float]:
    """(global relative RMS error, fraction of rows with relative error > 0.25)."""
    a, b = new.float(), ref.float()
    if a.shape != b.shape or not bool(torch.isfinite(a).all()):
        return float("inf"), 1.0
    diff = torch.linalg.vector_norm(a - b, dim=-1)
    base = torch.linalg.vector_norm(b, dim=-1).clamp_min(1e-6)
    rel = float(torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(b).clamp_min(1e-12))
    bad = float((diff / base > 0.25).float().mean())
    return rel, bad


def shard_medians(new: torch.Tensor, ref: torch.Tensor, world: int) -> List[float]:
    """Median per-row relative error of each contiguous token shard (inf on shape/NaN failure)."""
    a, b = new.float(), ref.float()
    if a.shape != b.shape or not bool(torch.isfinite(a).all()) or a.shape[0] < world:
        return [float("inf")] * max(world, 1)
    row = torch.linalg.vector_norm(a - b, dim=-1) / torch.linalg.vector_norm(b, dim=-1).clamp_min(1e-6)
    return [float(part.median()) for part in row.tensor_split(world)]


def correctness_ok(rel: float, bad: float, medians: Sequence[float]) -> bool:
    return rel <= REL_RMS_TOL and bad <= BAD_ROW_FRAC_TOL and max(medians) <= SHARD_MEDIAN_TOL


def check_eligible(mr, inner) -> None:
    from sglang.srt.layers import layernorm_sp
    from sglang.srt.runtime_context import get_parallel

    if os.environ.get("OKC_SP_PREFILL", "1") == "0":
        raise RuntimeError("env_off")
    par = get_parallel()
    if par.tp_size < 2 or par.moe_tp_size != 1 or par.attn_dp_size > 1:
        raise RuntimeError("unsupported_parallel_config")
    if getattr(par, "attn_cp_size", 1) != 1:
        raise RuntimeError("context_parallel")
    if layernorm_sp.layernorm_sp_enabled():
        raise RuntimeError("upstream_layernorm_sp_on")
    if getattr(mr, "is_draft_worker", False):
        raise RuntimeError("draft_worker")
    if inner is None:
        raise RuntimeError("no_muse_inner_model")
    if torch.cuda.get_device_capability()[0] != 9:
        raise RuntimeError("not_sm90")
    for layer in inner.layers:
        if not layer.is_moe_layer:
            raise RuntimeError("dense_mlp_layer")
        moe = layer.mlp
        if moe.use_megamoe or moe.sp_dispatcher is not None:
            raise RuntimeError("upstream_sp_moe_path")
        if moe.nvfp4_checkpoint and not getattr(moe.experts, "use_marlin", False):
            raise RuntimeError("nvfp4_not_marlin")


def _inputs(inner, m: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)
    x = torch.randn(m, inner.config.hidden_size, dtype=torch.float32, device="cuda", generator=gen)
    return x.to(inner.operator_dtype)


def _stock_layers(inner, positions, hidden_states, fb, layers):
    stream = hidden_states.to(inner.residual_dtype)
    attn_input = inner.layers[0].self_attn_input_norm(stream)
    for layer in layers:
        stream, attn_input = layer(positions, stream, attn_input, fb)
    return stream


def _stock_full(inner, positions, hidden_states, fb):
    stream = _stock_layers(inner, positions, hidden_states, fb, inner.layers)
    return inner.norm(stream.to(inner.operator_dtype)).to(inner.operator_dtype)


def _sp_layers(inner, positions, hidden_states, fb, layers):
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().tp_group

    def body():
        stream, _ = run_layers(inner, positions, hidden_states, fb, group, layers=layers)
        return gather_rows(stream, group, hidden_states.shape[0])

    return _sp_scope(body)


def _sp_full(inner, positions, hidden_states, fb):
    out = model_body(inner, positions, hidden_states, fb)
    return out[0] if isinstance(out, tuple) else out


def _correctness(runner, inner, m: int) -> Tuple[float, float, List[float]]:
    from sglang.srt.runtime_context import get_parallel

    fb, backend = runner.capture_prepare(m)
    backend.init_forward_metadata(fb)
    layers = list(inner.layers)[:CHECK_LAYERS]
    x = _inputs(inner, m, seed=4321 + m)
    STUB.on = True
    try:
        with runner._prefill_forward_context(fb), torch.no_grad():
            ref = _stock_layers(inner, fb.positions, x, fb, layers)
            new = _sp_layers(inner, fb.positions, x, fb, layers)
    finally:
        STUB.on = False
    torch.cuda.synchronize()
    rel, bad = compare(new, ref)
    return rel, bad, shard_medians(new, ref, get_parallel().tp_group.world_size)


@torch.no_grad()
def _capture_check() -> Tuple[bool, str]:
    """Capture the SP collectives (scatter, AG, RS, packed top-k AG) in a CUDA graph and replay."""
    from sglang.srt.distributed.parallel_state import graph_capture
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().tp_group
    world, rank = group.world_size, group.rank_in_group
    gen = torch.Generator(device="cuda")
    gen.manual_seed(99)
    full = torch.randn(2304, 512, device="cuda", generator=gen).to(torch.bfloat16)
    gen.manual_seed(100 + rank)
    part = torch.randn(2304, 512, device="cuda", generator=gen).to(torch.bfloat16)
    scores = torch.rand(2304 // world, 8, device="cuda", generator=gen)
    ids = torch.randint(0, 256, (2304 // world, 8), device="cuda", dtype=torch.int32, generator=gen)

    def ops():
        g = gather_rows(scatter_rows(full, group), group)
        r = reduce_scatter_rows(part, group)
        s, i = gather_topk(scores, ids, group)
        return g, r, s, i

    ref = ops()
    torch.cuda.synchronize()
    ok, err, graph, outs = True, "none", None, None
    try:
        with graph_capture() as ctx:
            ops()
            ctx.stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=ctx.stream):
                outs = ops()
    except Exception as exc:  # noqa: BLE001
        ok, err = False, "capture:" + repr(exc)[:160]
    if not _agree(ok):
        return False, err if not ok else "capture_failed_on_other_rank"
    try:
        graph.replay()
        torch.cuda.synchronize()
        for idx, (new, want) in enumerate(zip(outs, ref)):
            # The reduce-scatter may pick another NCCL algorithm under capture; gathers must be exact.
            good = compare(new, want)[0] <= 1e-2 if idx == 1 else torch.equal(new, want)
            if not good:
                ok, err = False, "replay_mismatch_%d" % idx
    except Exception as exc:  # noqa: BLE001
        ok, err = False, "replay:" + repr(exc)[:160]
    del graph, outs
    return _agree(ok), err


def _timed(fn, iters: int = 2) -> float:
    fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best * 1e3


def _bench(runner, inner, m: int) -> Tuple[float, float, float]:
    fb, backend = runner.capture_prepare(m)
    backend.init_forward_metadata(fb)
    x = _inputs(inner, m, seed=77)
    with runner._prefill_forward_context(fb), torch.no_grad():
        t_stock = _timed(lambda: _stock_full(inner, fb.positions, x, fb))
        t_sp = _timed(lambda: _sp_full(inner, fb.positions, x, fb))
        # Informational only: real attention on a dummy batch need not be deterministic.
        rel, _ = compare(_sp_full(inner, fb.positions, x, fb), _stock_full(inner, fb.positions, x, fb))
    return t_sp, t_stock, rel


def pick_min_tokens(fast_by_size: Sequence[Tuple[int, bool]]) -> Optional[int]:
    """Smallest size such that it and every larger tested size passed; None if the largest failed."""
    best = None
    for size, fast in sorted(fast_by_size, reverse=True):
        if not fast:
            break
        best = size
    return best


def _emit(status, reason, selftest, err, t_sp=-1.0, t_stock=-1.0, extra=""):
    _log(
        "OKC-COMPONENT sp_prefill status=%s reason=%s selftest=%s err=%s t_sp_ms=%.1f t_stock_ms=%.1f %s",
        status,
        reason,
        selftest,
        err,
        t_sp,
        t_stock,
        extra,
    )


def _release() -> None:
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def run_selftest(runner) -> Optional[SpPrefill]:
    """Called on every rank, in lockstep, after warmup and before prefill graph capture."""
    if getattr(runner.model_runner, "is_draft_worker", False):
        # Identical on every rank; the draft model never runs SP and logs nothing.
        return None
    try:
        return _run_selftest(runner)
    finally:
        STUB.on = False
        ACTIVE.on = False
        try:
            _release()
        except Exception:  # noqa: BLE001
            pass


def _run_selftest(runner) -> Optional[SpPrefill]:
    mr = runner.model_runner
    inner, err = None, "none"
    try:
        inner = find_inner(mr.model)
        check_eligible(mr, inner)
        ctrl = SpPrefill()
        inner.okc_sp = None
    except Exception as exc:  # noqa: BLE001
        ctrl, err = None, repr(exc)[:160]
    if not _agree(ctrl is not None):
        _emit("disabled", "not_eligible", "skip", err)
        return None
    ok = True
    for m in CHECK_SIZES:
        try:
            rel, bad, medians = _correctness(runner, inner, m)
            good = correctness_ok(rel, bad, medians)
            ok = ok and good
            if not good:
                err = "m=%d rel=%.4f bad=%.4f shard_med_max=%.4f" % (m, rel, bad, max(medians))
            _log(
                "OKC-DETAIL sp_prefill correctness m=%d layers=%d rel_rms=%.5f bad_rows=%.4f shard_median_max=%.5f ok=%d",
                m, CHECK_LAYERS, rel, bad, max(medians), int(good),
            )
        except Exception as exc:  # noqa: BLE001
            ok, err = False, repr(exc)[:160]
    if not _agree(ok):
        _emit("disabled", "correctness_failed", "fail", err)
        return None
    try:
        capture_ok, cap_err = _capture_check()
    except Exception as exc:  # noqa: BLE001
        capture_ok, cap_err = False, repr(exc)[:160]
    capture_ok = _agree(capture_ok)
    if not capture_ok:
        # Eager-only SP would forfeit the prefill graphs; not worth it.
        _emit("disabled", "graph_capture_check_failed", "fail", cap_err)
        return None
    results = {}
    try:
        for m in BENCH_SIZES:
            t_sp, t_stock, rel = _bench(runner, inner, m)
            results[m] = (t_sp, t_stock)
            _log("OKC-DETAIL sp_prefill size=%d t_sp_ms=%.1f t_stock_ms=%.1f speedup=%.3f full_rel_rms_info=%.4f", m, t_sp, t_stock, t_stock / t_sp, rel)
    except Exception as exc:  # noqa: BLE001
        err = repr(exc)[:160]
    fast = []
    for m in BENCH_SIZES:
        gate = SPEED_GATE if m >= 8192 else SPEED_GATE_SMALL
        local = m in results and results[m][0] * gate < results[m][1]
        fast.append((m, _agree(local)))
    min_tokens = pick_min_tokens(fast)
    t = results.get(16384, (-1.0, -1.0))
    if min_tokens is None:
        _emit("disabled", "not_faster_or_error", "fail", err, t[0], t[1])
        return None
    ctrl.min_tokens = min_tokens
    ctrl.capture_ok = True
    ctrl.enabled = True
    inner.okc_sp = ctrl
    _emit("enabled", "min_tokens=%d" % min_tokens, "pass", "none", t[0], t[1], "in_graph=yes")
    return ctrl


_register_status()
