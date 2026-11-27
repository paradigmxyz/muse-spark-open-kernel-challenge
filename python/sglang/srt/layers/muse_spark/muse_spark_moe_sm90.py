"""Public NVFP4 MoE kernel for Muse Spark's routed experts on sm_90 (SGLANG_MUSE_SPARK_SM90_MOE, off by default).

Kernel and weight packing: ops/moe/muse_spark_moe_sm90.py and csrc/muse_spark/moe_nvfp4_sm90.cuh (alygg77 / vjeux, Apache-2.0; notices
there). Large prefills: our grouped GEMMs on the same weight copy (ops/moe/muse_spark_moe_sm90_prefill.py), when the build has them.

Flow (switch off: none of this runs and the stock Marlin path is untouched):

1. ``defer_marlin`` is called by ``MuseSparkNvFp4FusedMoEMethod._process_weights_for_marlin``. For a layer the kernel supports
   (sm_90, 32 local experts of 4096 x 4096, top-8, BF16 activations) it keeps the checkpoint-layout tensors and marks the layer
   pending instead of building the Marlin layout.
2. ``prepare_model`` runs from ``precompile_kernels_after_loading`` (before KV sizing and graph capture). It builds Marlin for
   the first pending layer from a copy of its tensors, compares the kernel against Marlin on random routes (1 .. 1536 tokens,
   uniform and single-expert-hot routing, no-local routes, the input conversions, fresh-input CUDA-graph replay) and the
   prefill GEMMs at 1100 .. 4096 tokens, and takes the MIN of the verdicts over the TP ranks. Pass: every pending layer is
   repacked in place into the kernel's layout (same byte count as Marlin's; the checkpoint tensors are freed as it goes).
   Fail anywhere: every pending layer gets the stock Marlin layout. A layer whose repack fails also gets Marlin; layers may
   then differ between ranks, which is fine: each rank computes only its own experts and the outputs are summed.
3. ``forward`` replaces ``_forward_marlin`` for repacked layers.

Every wait in the kernels is bounded (100 ms): a timeout writes NaN into the output instead of hanging.
"""

import importlib.util
import logging
import time
from typing import Dict, List, Optional, Tuple

import torch

from sglang.kernels.ops.moe import muse_spark_moe_sm90 as moe_pub
from sglang.srt.environ import envs
from sglang.srt.layers.muse_spark import muse_spark_sm90_kernels as sm90

logger = logging.getLogger(__name__)

REL_L2_TOL = 1.5e-2  # relative L2 bound against Marlin
ROW_FACTOR = 5.0  # any single row within 5x the bound, measured against max(row norm, 0.1 * mean row norm)
ROW_NORM_FLOOR = 0.1
DECODE_CASES = [(1, False), (8, False), (16, False), (33, False), (64, True), (128, False), (256, False), (400, False), (512, False)]
PREFILL_CASES = [(600, False), (1536, True)]  # 384-token launches
WGS_CASES = [(1100, False), (1536, True), (3000, False), (4096, True)]  # both prefill GEMM configs (small / large token tiles)

_NATIVES = (
    "gate_up_proj",
    "gate_up_proj_weight_scale",
    "gate_up_proj_weight_scale_2",
    "down_proj",
    "down_proj_weight_scale",
    "down_proj_weight_scale_2",
)
_MARLIN_NAMES = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale", "w13_weight_scale_2", "w2_weight_scale_2")


def _prefill_gemms_present() -> bool:
    return importlib.util.find_spec("sglang.kernels.ops.moe.muse_spark_moe_sm90_prefill") is not None


def _prefill_gemms_wanted() -> bool:
    return envs.SGLANG_MUSE_SPARK_SM90_MOE_PREFILL_GEMM.get() and _prefill_gemms_present()


def wanted() -> bool:
    return envs.SGLANG_MUSE_SPARK_SM90_MOE.get() and sm90.sm90()


def _geometry_ok(layer) -> bool:
    return (
        layer.hidden_size == moe_pub.HIDDEN
        and layer.intermediate_size_per_partition == moe_pub.HIDDEN
        and layer.num_local_experts == moe_pub.LOCAL_EXPERTS
        and layer.top_k == moe_pub.TOP_K
        and layer.params_dtype == torch.bfloat16
        and layer.moe_runner_config.is_gated
        and not layer.use_megamoe
    )


def defer_marlin(layer) -> bool:
    """True if the layer keeps its checkpoint tensors for ``prepare_model`` instead of building Marlin now."""
    if not wanted() or not _geometry_ok(layer):
        return False
    layer._sm90_moe_pending = True
    return True


# ----------------------------------------------------------------------------- weights


def _natives(layer) -> Dict[str, torch.Tensor]:
    return {name: getattr(layer, name).data for name in _NATIVES}


def _build_weights(nat: Dict[str, torch.Tensor]) -> moe_pub.Weights:
    wAs, wBs = moe_pub.repack_experts(
        nat["gate_up_proj"], nat["gate_up_proj_weight_scale"], nat["down_proj"], nat["down_proj_weight_scale"]
    )
    # Marlin keeps one global scale per expert for w13, the gate column; the post-expert norm cancels the constant this puts on
    # the up half. Use the same column so both paths see the same values.
    g13 = nat["gate_up_proj_weight_scale_2"]
    g13 = g13[:, 0] if g13.dim() == 2 else g13
    return moe_pub.Weights(wAs, wBs, g13.float().contiguous(), nat["down_proj_weight_scale_2"].float().contiguous())


def _drop(layer, names) -> None:
    for name in names:
        if name in layer._parameters:
            del layer._parameters[name]
        else:
            layer.__dict__.pop(name, None)


def _empty_cache() -> None:
    try:
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001  (best effort only)
        pass


def _register_natives(layer, nat: Dict[str, torch.Tensor]) -> None:
    for name in _NATIVES:
        _drop(layer, (name,))
        layer.register_parameter(name, torch.nn.Parameter(nat[name], requires_grad=False))


def _build_marlin(layer, nat: Optional[Dict[str, torch.Tensor]] = None) -> None:
    """Stock Marlin layout for a pending layer. If the build raises, the half-built tensors are dropped and, when ``nat`` (a
    copy of the checkpoint tensors) is given, the layer is put back to pending with them."""
    try:
        layer.quant_method._build_marlin(layer)
    except BaseException:
        if nat is not None:
            _drop(layer, _MARLIN_NAMES + ("workspace",))
            _register_natives(layer, nat)
        raise
    layer._sm90_moe_pending = False


def _convert(layer) -> None:
    """Checkpoint tensors -> the kernel's layout. Everything that can fail runs before the layer is touched."""
    weights = _build_weights(_natives(layer))
    _drop(layer, _NATIVES)
    layer._sm90_moe = weights
    layer._sm90_moe_pending = False
    _empty_cache()


def _stock_for_pending(layers: List) -> None:
    """Build Marlin on every layer that is still pending (one retry after emptying the cache). A layer that can be built neither
    way cannot be served, so that raises."""
    for i, layer in enumerate(layers):
        if not layer._sm90_moe_pending:
            continue
        for attempt in (0, 1):
            try:
                _build_marlin(layer)
                break
            except Exception:  # noqa: BLE001
                logger.exception("Muse Spark sm90 MoE: Marlin build of MoE layer %d failed (attempt %d)", i, attempt + 1)
                _empty_cache()
        else:
            raise RuntimeError(f"Muse Spark sm90 MoE: MoE layer {i} has neither the kernel's layout nor Marlin's")


# ----------------------------------------------------------------------------- forward


def forward(layer, hidden_states, topk_scores, topk_ids, post_expert_norm, pre_expert_norm):
    if post_expert_norm is None:
        raise ValueError("moe_public needs the post-expert norm (as the Marlin path does)")
    if pre_expert_norm is not None:
        hidden_states = pre_expert_norm(hidden_states)
    if layer._post_expert_norm is not post_expert_norm:
        layer.set_post_expert_norm(post_expert_norm)
    return _apply(layer, hidden_states, topk_scores, topk_ids)


def _apply(layer, x, topk_scores, topk_ids) -> torch.Tensor:
    if x.shape[0] == 0:
        return x.new_zeros((0, moe_pub.HIDDEN))
    # Normally no-ops (BF16 contiguous activations, int32 ids, FP32 scores); the kernel loads x and ids 16 B at a time.
    x = x.to(torch.bfloat16).contiguous()
    if x.data_ptr() % 16:
        x = x.clone()
    ids = topk_ids.to(torch.int32).contiguous()
    if ids.data_ptr() % 16:
        ids = ids.clone()
    return moe_pub.moe_forward(
        x,
        ids,
        topk_scores.to(torch.float32).contiguous(),
        layer._sm90_moe,
        layer._post_expert_norm_weight,
        local_start=layer.local_expert_offset,
        eps=layer._post_expert_norm_eps,
    )


# ----------------------------------------------------------------------------- load-time checks


def _make_routes(t: int, local_start: int, gen: torch.Generator, device, hot: bool = False):
    """x [t, 4096] BF16, global ids [t, 8] int32 (about half local), FP32 weights summing to 1."""
    x = torch.randn((t, moe_pub.HIDDEN), generator=gen, device=device).to(torch.bfloat16)
    if hot:  # every token on the same 8 local experts
        ids = (local_start + torch.arange(8, device=device)).expand(t, 8).contiguous()
    else:
        score = torch.rand((t, 256), generator=gen, device=device)
        score[:, local_start : local_start + moe_pub.LOCAL_EXPERTS] += 0.5
        ids = score.topk(8, dim=-1).indices
    w = torch.rand((t, 8), generator=gen, device=device) + 0.1
    return x, ids.to(torch.int32), (w / w.sum(-1, keepdim=True)).float()


def _compare(out: torch.Tensor, ref: torch.Tensor) -> Tuple[bool, float]:
    o, r = out.float(), ref.float()
    if not bool(torch.isfinite(o).all()) or not bool((r != 0).any()):
        return False, float("inf")
    diff = o - r
    err = float(diff.norm() / r.norm().clamp(min=1e-12))
    rows_ref = r.norm(dim=-1)
    floor = (ROW_NORM_FLOOR * rows_ref.mean()).clamp(min=1e-12)
    worst = float((diff.norm(dim=-1) / torch.maximum(rows_ref, floor)).max())
    return err <= REL_L2_TOL and worst <= ROW_FACTOR * REL_L2_TOL, err


def _case(layer, device, gen, t: int, hot: bool, tag: str) -> bool:
    x, ids, tw = _make_routes(t, layer.local_expert_offset, gen, device, hot)
    ours = _apply(layer, x, tw, ids)
    stock = layer._forward_marlin(x, tw, ids, layer.post_expert_norm, pre_expert_norm=None)
    ok, err = _compare(ours, stock)
    if sm90.is_rank0():
        logger.info("Muse Spark sm90 MoE self test %s T=%d%s: rel L2 vs Marlin %.2e", tag, t, " hot" if hot else "", err)
    if not ok:
        logger.error("Muse Spark sm90 MoE self test FAILED (%s T=%d hot=%s): rel L2 vs Marlin %.3e", tag, t, hot, err)
    return ok


def _no_local_case(layer, device, gen) -> bool:
    """Tokens whose 8 routes are all on other ranks' experts must come out exactly zero: whole launches (1 and 8 tokens, and
    the second launch of 392 tokens) and rows of a mixed batch, whose other rows must still match Marlin."""
    ls, n = layer.local_expert_offset, moe_pub.LOCAL_EXPERTS
    for t, lo, hi in ((1, 0, 1), (8, 0, 8), (40, 8, 24), (392, 384, 392)):
        x, ids, tw = _make_routes(t, ls, gen, device)
        ids[lo:hi] = (((ids[lo:hi].long() - ls) % (256 - n) + n + ls) % 256).to(torch.int32)
        out = _apply(layer, x, tw, ids)
        ok = bool(torch.isfinite(out.float()).all()) and not bool(out[lo:hi].float().abs().gt(0).any())
        if not ok:
            logger.error("Muse Spark sm90 MoE self test FAILED: no-local-route rows are not exactly zero (T=%d, rows %d..%d)", t, lo, hi - 1)
            return False
        if hi - lo < t:
            live = torch.ones(t, dtype=torch.bool, device=device)
            live[lo:hi] = False
            stock = layer._forward_marlin(x, tw, ids, layer.post_expert_norm, pre_expert_norm=None)
            ok, err = _compare(out[live], stock[live])
            if not ok:
                logger.error("Muse Spark sm90 MoE self test FAILED: rows next to no-local-route rows, T=%d: rel L2 vs Marlin %.3e", t, err)
                return False
    return True


def _input_conversion_case(layer, device, gen) -> bool:
    """int64 ids, BF16 scores, FP32 / strided / misaligned activations give the plain call's result."""
    for t in (1, 40, 600):
        x, ids, tw = _make_routes(t, layer.local_expert_offset, gen, device)
        base = _apply(layer, x, tw, ids)
        wide = torch.zeros((t, 2 * moe_pub.HIDDEN), dtype=torch.bfloat16, device=device)
        wide[:, : moe_pub.HIDDEN] = x
        skew = torch.zeros(t * moe_pub.HIDDEN + 1, dtype=torch.bfloat16, device=device)
        skew[1:].view(t, moe_pub.HIDDEN).copy_(x)
        variants = {
            "int64 ids": (x, tw, ids.long()),
            "bf16 scores": (x, tw.to(torch.bfloat16), ids),
            "fp32 activations": (x.float(), tw, ids),
            "strided activations": (wide[:, : moe_pub.HIDDEN], tw, ids),
            "misaligned activations": (skew[1:].view(t, moe_pub.HIDDEN), tw, ids),
        }
        for name, (xv, twv, idv) in variants.items():
            ok, err = _compare(_apply(layer, xv, twv, idv), base)
            if not ok and not (name == "bf16 scores" and err < 0.01):
                logger.error("Muse Spark sm90 MoE self test FAILED: %s differs from the plain call at T=%d (%.2e)", name, t, err)
                return False
    return True


def _graph_case(layer, device, t: int) -> bool:
    """Fresh-input graph replay (two calls per graph: consecutive layers share the scratch) against eager."""
    gen = torch.Generator(device=device).manual_seed(4646 + t)
    sx, sids, stw = _make_routes(t, layer.local_expert_offset, gen, device)
    _apply(layer, sx, stw, sids)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        o1 = _apply(layer, sx, stw, sids)
        o2 = _apply(layer, o1, stw, sids)
    worst = 0.0
    for _ in range(3):
        x, ids, tw = _make_routes(t, layer.local_expert_offset, gen, device)
        sx.copy_(x)
        sids.copy_(ids)
        stw.copy_(tw)
        graph.replay()
        e1 = _apply(layer, x, tw, ids)
        e2 = _apply(layer, e1, tw, ids)
        worst = max(worst, _compare(o1, e1)[1], _compare(o2, e2)[1])
    torch.cuda.synchronize()
    if sm90.is_rank0():
        logger.info("Muse Spark sm90 MoE graph replay T=%d: rel L2 graph vs eager %.2e", t, worst)
    return worst <= 1e-3


def _fault_test(layer, device, w: moe_pub.Weights) -> bool:
    """Force the kernel's two timeout paths (a weight stage never issued; CTA 0 skips the grid barrier) and require: every output
    NaN, the fault flag set with the right site bit, the flag sticky, and a finite result equal to the healthy one after
    ``reset_faults``."""
    gen = torch.Generator(device=device).manual_seed(4647)
    kw = dict(local_start=layer.local_expert_offset, eps=layer._post_expert_norm_eps)
    pnw = layer._post_expert_norm_weight
    x, ids, tw = _make_routes(8, layer.local_expert_offset, gen, device)
    base = moe_pub.run(x, ids, tw, w, pnw, **kw)
    torch.cuda.synchronize()
    ok = bool(torch.isfinite(base.float()).all()) and not moe_pub.fault_counters(device).any().item()
    for inject, site in ((1, 1), (2, 16)):
        bad = moe_pub.run(x, ids, tw, w, pnw, inject=inject, **kw)
        torch.cuda.synchronize()
        hl = moe_pub.fault_counters(device).cpu().tolist()
        nan = bool(torch.isnan(bad.float()).all())
        sticky = bool(torch.isnan(moe_pub.run(x, ids, tw, w, pnw, **kw).float()).all())
        torch.cuda.synchronize()
        moe_pub.reset_faults(device)
        again = moe_pub.run(x, ids, tw, w, pnw, **kw)
        torch.cuda.synchronize()
        recovered = bool(torch.isfinite(again.float()).all()) and _compare(again, base)[1] <= 1e-3
        good = nan and sticky and hl[0] >= 1 and (hl[1] & site) != 0 and recovered
        logger.info("Muse Spark sm90 MoE fault test inject=%d: NaN %s, sticky %s, counters %s, recovered %s",
                    inject, nan, sticky, hl, recovered)  # fmt: skip
        ok = ok and good
    moe_pub.reset_faults(device)
    return ok


def _wgs_test(layer, device, gen) -> bool:
    """Prefill GEMMs on the WGS copy against Marlin, a fresh-input graph replay, and no wait timeouts."""
    from sglang.kernels.ops.moe import muse_spark_moe_sm90_prefill as moe_prefill

    try:
        moe_prefill.build_wgs_module()
        moe_prefill.workspace(device, envs.SGLANG_MUSE_SPARK_SM90_MOE_PREFILL_MAX_TOKENS.get())
        moe_prefill.wgs_scratch(device)
        moe_prefill.reset_error_calls(device)
        moe_pub.set_wgs_min_tokens(min(t for t, _ in WGS_CASES))
        ok = all([_case(layer, device, gen, t, hot, "prefill") for t, hot in WGS_CASES])
        ok = ok and _graph_case(layer, device, 4096) and _graph_case(layer, device, 1100)
        timeouts = moe_prefill.error_calls(device)
        if timeouts:
            logger.error("Muse Spark sm90 MoE: prefill GEMMs timed out %d time(s) in their self test", timeouts)
        return ok and not timeouts
    except Exception:  # noqa: BLE001  (only the prefill GEMMs are lost; the 384-token launches stay)
        logger.exception("Muse Spark sm90 MoE: prefill GEMM self test raised")
        return False
    finally:
        moe_pub.set_wgs_min_tokens(0)


def _preflight(layers: List) -> bool:
    for layer in layers:
        layer.set_post_expert_norm(layer.post_expert_norm)
        pnw = layer._post_expert_norm_weight
        if pnw is None or not layer._post_expert_norm_weight_first or pnw.shape != (moe_pub.HIDDEN,):
            logger.error("Muse Spark sm90 MoE: the post-expert norm is not the weight-first form the kernel fuses")
            return False
        nat = _natives(layer)
        # The kernel decodes E4M3 block scales with PRMT, exact only for positive normal values.
        if not (moe_pub.scales_ok(nat["gate_up_proj_weight_scale"]) and moe_pub.scales_ok(nat["down_proj_weight_scale"])):
            logger.error("Muse Spark sm90 MoE: block scales outside the kernel's decode range")
            return False
        for name in ("gate_up_proj_weight_scale_2", "down_proj_weight_scale_2"):
            g = nat[name]
            if not bool(torch.isfinite(g).all()) or not bool((g > 0).all()):
                logger.error("Muse Spark sm90 MoE: bad global scale %s", name)
                return False
    return True


def _self_test(layer, device) -> Tuple[bool, bool, Optional[moe_pub.Weights]]:
    """(kernel ok, prefill GEMMs ok, the layer's kernel weights). The layer leaves with Marlin built (or still pending with its
    checkpoint tensors if the Marlin build itself failed)."""
    nat = {k: v.clone() for k, v in _natives(layer).items()}
    _build_marlin(layer, nat)  # frees the layer's checkpoint tensors; `nat` keeps the copy
    moe_pub.build_module()
    moe_pub.workspace(device)
    w = _build_weights(nat)
    del nat
    layer._sm90_moe = w
    try:
        gen = torch.Generator(device=device).manual_seed(46)
        ok = all([_case(layer, device, gen, t, hot, "decode") for t, hot in DECODE_CASES])
        ok = ok and _no_local_case(layer, device, gen) and _input_conversion_case(layer, device, gen)
        ok = ok and all([_case(layer, device, gen, t, hot, "chunked prefill") for t, hot in PREFILL_CASES])
        ok = ok and _graph_case(layer, device, 128) and _graph_case(layer, device, 8)
        if ok and envs.SGLANG_MUSE_SPARK_SM90_MOE_FAULT_TEST.get():
            ok = _fault_test(layer, device, w)
        wgs_ok = ok and _prefill_gemms_wanted() and _wgs_test(layer, device, gen)
        torch.cuda.synchronize()
        return ok, wgs_ok, (w if ok else None)
    finally:
        layer._sm90_moe = None


def prepare_model(model: torch.nn.Module) -> None:
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts

    # Rank-independent conditions only before the collectives below (the switch, the GPU generation): every rank must run them.
    if not wanted():
        return
    layers = [m for m in model.modules() if isinstance(m, MuseSpark1xFp4Experts) and m._sm90_moe_pending]
    device = torch.device("cuda", torch.cuda.current_device())
    t0 = time.time()
    ok, wgs_ok, weights = False, False, None
    try:
        if not layers:
            logger.error("Muse Spark sm90 MoE: no MoE layer on this rank has the supported shape")
        elif _preflight(layers):
            ok, wgs_ok, weights = _self_test(layers[0], device)
    except Exception:  # noqa: BLE001
        logger.exception("Muse Spark sm90 MoE: self test raised")
        ok = False
    local_ok = ok
    ok = sm90.all_ranks_ok(ok, device)
    wgs = sm90.all_ranks_ok(wgs_ok, device) if ok and _prefill_gemms_wanted() else False
    if wgs:
        moe_pub.set_wgs_min_tokens(envs.SGLANG_MUSE_SPARK_SM90_MOE_PREFILL_MIN_TOKENS.get())
    elif _prefill_gemms_present():
        from sglang.kernels.ops.moe import muse_spark_moe_sm90_prefill as moe_prefill

        moe_prefill.release_workspace(device)
    if not ok:
        weights = None
        moe_pub._workspaces.pop(device, None)
        _stock_for_pending(layers)
        _empty_cache()
        logger.error("Muse Spark sm90 MoE: OFF (self test failed on %s); every MoE layer uses stock Marlin",
                     "another rank" if local_ok else "this rank")  # fmt: skip
        return
    first = layers[0]
    _drop(first, _MARLIN_NAMES + ("workspace",))
    first._sm90_moe = weights
    weights = None
    _empty_cache()
    for i, layer in enumerate(layers[1:], 1):
        try:
            _convert(layer)
        except Exception:  # noqa: BLE001  (the layer keeps its checkpoint tensors and gets Marlin below)
            logger.exception("Muse Spark sm90 MoE: repack of MoE layer %d failed; it uses stock Marlin", i)
            _empty_cache()
    _stock_for_pending(layers)
    on_kernel = sum(1 for layer in layers if layer._sm90_moe is not None)
    if sm90.is_rank0():
        scratch = moe_pub.scratch_bytes(device)
        if wgs:
            from sglang.kernels.ops.moe import muse_spark_moe_sm90_prefill as moe_prefill

            scratch += moe_prefill.scratch_bytes(device)
        logger.info(
            "Muse Spark sm90 MoE: ON for %d of %d MoE layers in %.1f s (+%.0f MiB static scratch); prefill GEMMs %s",
            on_kernel, len(layers), time.time() - t0, scratch / 2**20,
            f"from {envs.SGLANG_MUSE_SPARK_SM90_MOE_PREFILL_MIN_TOKENS.get()} tokens" if wgs else "off (384-token launches)",
        )  # fmt: skip
