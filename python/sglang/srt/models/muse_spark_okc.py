"""Agora0x's kernels (``okc_layer``) in Muse Spark's serving path.

``muse_spark.py`` calls the hooks below. Each returns None when our kernels
don't cover the call, and the caller then runs its stock code.

``setup`` runs at the end of ``post_load_weights`` on every TP rank: it builds
the module, prepares every decoder layer and self-tests each part against
stock's own modules and an FP32 reference on synthetic inputs. A MIN all-reduce
over the TP group's CPU group then turns each part on for all ranks or none.

The switches are module constants, set per patch: the judge's launch flags
never change.
"""

from __future__ import annotations

import logging
import time

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

OKC_ATTN = False  # verify steps: our attention half, from the qkv to the o projection
OKC_POOLER = False  # verify steps: our pooler GEMM
OKC_ROUTER = False  # verify steps above 8 tokens: our split-BF16 router GEMM
OKC_SPLIT_EXTEND = False  # EXTEND: pooler and unpooler split by output rows, all-gathered
OKC_EXPERTS = True  # every M: NVFP4 experts on our kernels, repacked at load instead of Marlin
EXPERT_AB_TOKENS = (8, 64, 600)  # c19's small-M kernels, then route_large + wg1 above 256
OKC_PF_MIN_M = 4096  # okc_layer_pf only: 64-token expert tiles from this M up (OKC_LAYER_API.md 7)
OKC_MAX_TOKENS = 256  # the largest verify step the hooks take: 8 tokens x batch 32, okc_layer's limit
# Arbitrary, from a bandwidth estimate: below it the all-gather costs about what the split saves.
OKC_SPLIT_MIN_TOKENS = 512
SPLIT_TEST_TOKENS = (512, 753, 4096)
DRAFT_TOKENS = 8  # the judge's --speculative-num-draft-tokens
SEED = 20261102

MODULE_PARTS = ("attn_sliding", "attn_full", "pooler", "router")  # need okc_layer
PARTS = MODULE_PARTS + ("split",)  # split is SGLang-only
FP8 = torch.float8_e4m3fn

_on = dict.fromkeys(PARTS, False)
_supported = {}
_noted = set()
_declined = set()
_ones = {}
_built = {"state": None, "dir": None}  # the one-per-node build
_shared = {}  # tp_rank and the shared side stream, for prepare_layer
_mod = None


def _module():
    global _mod
    if _mod is None:
        from sglang.kernels.ops.moe import muse_spark_okc_layer as okc_layer

        # The pf build (B2, AB2, ABC2) reads PF_MIN_M in experts() and in its experts
        # self-check, which runs inside the first prepare: set it before any other call.
        if hasattr(okc_layer, "PF_MIN_M"):
            okc_layer.PF_MIN_M = OKC_PF_MIN_M
            if _tp_rank0():
                logger.info("okc: okc_layer_pf, PF_MIN_M = %d", OKC_PF_MIN_M)
        _mod = okc_layer
    return _mod


def _wanted() -> set:
    parts = {
        "attn_sliding": OKC_ATTN,
        "attn_full": OKC_ATTN,
        "pooler": OKC_POOLER,
        "router": OKC_ROUTER,
        "split": OKC_SPLIT_EXTEND,
    }
    return {part for part, on in parts.items() if on}


def _layers(model):
    return model.model.language_model.layers


def _is_sliding(attn) -> bool:
    window = attn.attn.sliding_window_size
    return window is not None and window > -1


def _tp_rank0() -> bool:
    from sglang.srt.distributed import get_tp_group

    return get_tp_group().rank_in_group == 0


def _rel(out, ref) -> float:
    out, ref = out.float(), ref.float()
    return float((out - ref).norm() / ref.norm().clamp_min(1e-30))


def _one(device) -> torch.Tensor:
    one = _ones.get(device)
    if one is None:
        one = torch.ones((), dtype=torch.float32, device=device)
        _ones[device] = one
    return one


def _supports(part, tokens, state) -> bool:
    # States live as long as the process, so their ids are stable keys.
    key = (part, tokens, id(state))
    if key not in _supported:
        _supported[key] = bool(_module().supports(part, tokens, state))
    return _supported[key]


def _note(part, tokens) -> None:
    if (part, tokens) not in _noted:
        _noted.add((part, tokens))
        if _tp_rank0():
            logger.info("okc: %s runs our kernels at %d tokens", part, tokens)


# ===== Startup =====


def setup(model) -> None:
    """Prepare and self-test our kernels; never raises (any failure keeps stock)."""
    try:
        with torch.no_grad():
            _setup(model)
    except Exception:
        logger.exception("okc: setup failed, the run stays on stock code")
        _on.update(dict.fromkeys(PARTS, False))
        try:
            _attach(model, {})
        except Exception:
            logger.exception("okc: detaching after the failure failed too")


def _setup(model) -> None:
    from sglang.srt.distributed import get_tp_group

    _on.update(dict.fromkeys(PARTS, False))
    _supported.clear()
    want = _wanted()
    reason = _static_reason(model) if want else "switched off"
    if reason is not None:
        _attach(model, {})
        if _tp_rank0():
            logger.info("okc: off (%s)", reason)
        return
    group = get_tp_group()
    local = dict.fromkeys(PARTS, 0)
    states, notes = {}, []
    # Every rank makes the same collectives in the same order, whatever fails locally:
    # _build's one all-reduce, the split test's six all-gathers, then the flags all-reduce.
    try:
        if want & set(MODULE_PARTS):
            if _build():
                try:
                    states, summary, results = _prepare_and_test(model, want)
                    notes.append(summary)
                    for part, (ok, msg) in results.items():
                        local[part] = int(ok)
                        if not ok:
                            logger.warning(
                                "okc: rank %d: %s failed: %s", group.rank_in_group, part, msg
                            )
                except Exception:
                    logger.exception("okc: rank %d: prepare or self-test failed", group.rank_in_group)
                    notes.append("module setup failed")
            else:
                notes.append("okc_layer build failed")
        if "split" in want:
            ok, msg = _test_split(model, group)
            local["split"] = int(ok)
            notes.append(f"split {'ok' if ok else 'FAIL'} [{msg}]")
    except Exception:
        logger.exception("okc: rank %d: setup failed", group.rank_in_group)
        local = dict.fromkeys(PARTS, 0)
        notes.append("setup failed")
    finally:
        flags = torch.tensor([local[part] for part in PARTS], dtype=torch.int32)
        torch.distributed.all_reduce(
            flags, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
        )
    _on.update({part: bool(f) for part, f in zip(PARTS, flags.tolist())})
    _attach(model, states)
    if group.rank_in_group == 0:
        on = ", ".join(part for part in PARTS if _on[part]) or "nothing"
        logger.info("okc: %s | on: %s", "; ".join(notes), on)


def _static_reason(model):
    """Why this run can't use our kernels at all: the same answer on every rank."""
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled
    from sglang.srt.runtime_context import get_parallel

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        return "needs SM90"
    par = get_parallel()
    sizes = (par.tp_size, par.attn_tp_size, par.moe_ep_size)
    if sizes != (8, 8, 8) or is_dp_attention_enabled():
        return f"needs TP8, EP8 and no DP attention; tp, attn tp, ep = {sizes}"
    for layer in _layers(model):
        attn = layer.self_attn
        dims = (attn.hidden_size, attn.num_heads, attn.num_kv_heads, attn.head_dim)
        if dims != (8192, 16, 2, 64):
            return f"layer {attn.layer_idx}: attention dims {dims}"
        if not (attn.use_o_gate and attn.use_o_norm and attn.use_qk_norm):
            return f"layer {attn.layer_idx}: no output gate, output norm or QK norm"
        if abs(attn.attn.scaling - attn.head_dim**-0.5 * attn.scale_query_by) > 1e-6:
            return f"layer {attn.layer_idx}: softmax scale {attn.attn.scaling}"
        if _is_sliding(attn) and attn.attn.sliding_window_size != 2047:
            return f"layer {attn.layer_idx}: window {attn.attn.sliding_window_size + 1}"
    return None


def _static_cfg(attn, config) -> dict:
    """c19's Config fields that are fixed per layer."""
    sliding = _is_sliding(attn)
    return {
        "hidden": attn.hidden_size,
        "num_q_heads": attn.num_heads,
        "num_kv_heads": attn.num_kv_heads,
        "head_dim": attn.head_dim,
        "page_size": 1,
        "window": attn.attn.sliding_window_size + 1 if sliding else 0,
        "rope_theta": (
            float(config.layer_rope_theta[attn.layer_idx]) if attn.use_rope else 0.0
        ),
        "qk_scale_factor": float(attn.scale_query_by),
        "sm_scale": attn.head_dim**-0.5,
        "kv_scale": 1.0,
        "n_experts": 256,
        "top_k": 8,
        "local_experts": 32,
        # The RoPE table's length, as MuseSpark1xAttention sizes its rotary_emb.
        "max_positions": int(
            getattr(config, "context_len", config.max_position_embeddings)
        ),
    }


# name -> (shape, dtype) as SGLang registers them under TP8/EP8.
_EXPECTED = {
    "qkv_gate": ((2304, 8192), torch.bfloat16),
    "o": ((8192, 1024), torch.bfloat16),
    "pooler": ((4096, 8192), torch.bfloat16),
    "router": ((256, 8192), torch.float32),
    "router_bias": ((256,), torch.float32),
}


def _layer_weights(layer, want) -> dict:
    """SGLang's own parameters, by c19's Weights names (references, not copies)."""
    attn = layer.self_attn
    weights = {"qkv_gate": attn.qkv_proj.weight, "o": attn.o_proj.weight}
    mlp = layer.mlp if layer.is_moe_layer else None
    if mlp is not None and "pooler" in want and mlp.pre_expert_proj is not None:
        weights["pooler"] = mlp.pre_expert_proj.weight
    if mlp is not None and "router" in want:
        weights["router"] = mlp.gate.weight
        weights["router_bias"] = mlp.gate.e_score_correction_bias
    for name, tensor in weights.items():
        shape, dtype = _EXPECTED[name]
        if tuple(tensor.shape) != shape or tensor.dtype != dtype:
            raise ValueError(
                f"layer {attn.layer_idx} {name}: {tuple(tensor.shape)} {tensor.dtype}"
            )
    return weights


def _prepare_and_test(model, want):
    """prepare_layer for every MoE layer, then the self-tests; no collectives in here."""
    from sglang.srt.distributed import get_tp_group

    okc = _module()
    if okc.API != 1:
        raise RuntimeError(f"okc_layer speaks API {okc.API}; this glue speaks 1")
    layers = [x for x in _layers(model) if x.is_moe_layer]  # okc_layer covers MoE layers only
    # attn_half applies RMS_EPS in its QK norm and output gate norm; stock uses these.
    eps = {float(x.self_attn.norm_eps) for x in layers}
    eps |= {float(x.self_attn._o_norm_module.eps) for x in layers}
    if eps != {float(okc.RMS_EPS)}:
        raise ValueError(f"attention norm eps {sorted(eps)} != okc_layer.RMS_EPS {okc.RMS_EPS}")
    t1 = time.time()
    mem0 = torch.cuda.memory_allocated()
    _shared["tp_rank"] = get_tp_group().rank_in_group
    _shared["side_stream"] = torch.cuda.Stream()  # one per device, shared by every layer
    states = {}
    for layer in layers:
        cfg = _static_cfg(layer.self_attn, model.config)
        states[layer.layer_idx] = (_prepare_layer(layer, cfg, want), cfg)
    torch.cuda.synchronize()
    t2 = time.time()
    gib = (torch.cuda.memory_allocated() - mem0) / 2**30
    results = _selftest(model, want, states)
    summary = (
        f"prepare {t2 - t1:.1f} s (+{gib:.2f} GiB), self-test {time.time() - t2:.1f} s, "
        f"built in {_built['dir']}"
    )
    for part, (ok, msg) in results.items():
        summary += f"; {part} {'ok' if ok else 'FAIL'} [{msg}]"
    return states, summary, results


def _prepare_layer(layer, cfg, want):
    return _module().prepare_layer(
        _layer_weights(layer, want),
        cfg,
        tp_rank=_shared["tp_rank"],
        local_start=layer.mlp.local_expert_start,
        side_stream=_shared["side_stream"],
    )


def _build_dir(okc):
    """One build directory per node and module version: $OKC_BUILD_DIR, ~/.cache, else /tmp."""
    import hashlib
    import os

    if os.environ.get("OKC_BUILD_DIR"):
        return os.environ["OKC_BUILD_DIR"]
    with open(okc.__file__, "rb") as f:
        tag = hashlib.md5(f.read()).hexdigest()[:8]
    for root in (os.path.expanduser("~/.cache"), "/tmp"):
        path = os.path.join(root, f"okc_build_{tag}")
        try:
            os.makedirs(path, exist_ok=True)
        except OSError:
            continue
        if os.access(path, os.W_OK):
            return path
    return None


def _build() -> bool:
    """Compile the module's extensions once per node; never raises.

    TP rank 0 builds into the shared directory while the others wait at a MIN all-reduce that
    every rank reaches; then the others load what it built. Only the first call is collective."""
    if _built["state"] is not None:
        return _built["state"] == "ok"
    from sglang.srt.distributed import get_tp_group

    group = get_tp_group()
    rank0 = group.rank_in_group == 0
    ok = torch.ones(1, dtype=torch.int32)
    okc = build_dir = None
    t0 = time.time()
    try:
        okc = _module()
        build_dir = _build_dir(okc)
        if rank0:
            okc.build(build_dir=build_dir)
    except Exception:
        logger.exception("okc: rank %d: okc_layer import or build failed", group.rank_in_group)
        ok.zero_()
    torch.distributed.all_reduce(ok, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group)
    state = "ok" if bool(ok.item()) else "failed"
    if state == "ok" and not rank0:
        try:
            okc.build(build_dir=build_dir)  # loads rank 0's build
        except Exception:
            logger.exception("okc: rank %d: loading rank 0's build failed", group.rank_in_group)
            state = "failed"  # this rank's parts then vote off
    _built.update(state=state, dir=build_dir)
    if rank0:
        logger.info("okc: okc_layer build %s in %s (%.1f s)", state, build_dir, time.time() - t0)
    return state == "ok"


def _attach(model, states) -> None:
    """Hook the agreed parts onto the layers, and free whatever an off part had prepared."""
    mlp_on = _on["pooler"] or _on["router"]
    for layer in _layers(model):
        if layer.is_moe_layer:  # first: every rank attaches the split the same way
            layer.mlp._okc_split = _split_views(layer.mlp) if _on["split"] else None
    for layer in _layers(model):
        entry = states.pop(layer.layer_idx, None)
        state, cfg = entry if entry is not None else (None, None)
        entry = None
        kind = "attn_sliding" if _is_sliding(layer.self_attn) else "attn_full"
        try:
            if state is not None and not _on[kind]:
                state = None  # prepare_layer needs the attention part for any other part
            if state is not None and not mlp_on and _has_mlp_part(state):
                state = None  # freed before the attention-only state is built
                state = _reprepare_attn_only(layer, cfg)
        except Exception:
            logger.exception("okc: layer %d stays on stock", layer.layer_idx)
            state = None
        layer.self_attn._okc = (
            {"state": state, "cfg": cfg, "cfgs": {}} if state is not None else None
        )
        if layer.is_moe_layer:
            layer.mlp._okc = {"state": state} if state is not None and mlp_on else None
    states.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _has_mlp_part(state) -> bool:
    okc = _module()
    return bool(okc.supports("pooler", 8, state) or okc.supports("router", 16, state))


def _reprepare_attn_only(layer, cfg):
    """The attention part alone, so an off pooler or router frees its repacks; None on failure."""
    try:
        return _prepare_layer(layer, cfg, set())
    except Exception:
        logger.exception("okc: layer %d: attention-only prepare failed", layer.layer_idx)
        return None


# ===== EXTEND: the pooler and unpooler split by output rows (SGLang only) =====


def _split_views(mlp):
    """This rank's output rows of the replicated pooler and unpooler: views, no copies."""
    from sglang.srt.distributed import get_tp_group

    if mlp.pre_expert_proj is None or mlp.post_expert_proj is None:
        return None
    group = get_tp_group()
    views = {}
    for name, proj in (("pooler", mlp.pre_expert_proj), ("unpooler", mlp.post_expert_proj)):
        weight = proj.weight
        rows = weight.shape[0] // group.world_size
        if weight.shape[0] % group.world_size or not weight.is_contiguous():
            return None
        views[name] = weight.narrow(0, group.rank_in_group * rows, rows)
    return views


def _test_split(model, group):
    """Each rank's slice of the pooler and unpooler, all-gathered, against stock's full GEMM.

    Never raises: every rank builds its six inputs, makes the same six all-gathers whatever
    failed locally, and only then computes the verdicts."""
    from sglang.srt.distributed import tensor_model_parallel_all_gather
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    errors, cases = [], []
    mlp = views = None
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    try:
        mlps = [x.mlp for x in _layers(model) if x.is_moe_layer]
        mlp = next((m for m in mlps if _split_views(m) is not None), None)
        views = _split_views(mlp) if mlp is not None else None
        if views is None:
            errors.append("no MoE layer with a splittable pooler and unpooler")
        else:
            device = mlp.pre_expert_proj.weight.device
    except Exception as e:  # noqa: BLE001
        errors.append(f"views: {e!r}"[:160])
    for name, n_out in (("pooler", 4096), ("unpooler", 8192)):
        for tokens in SPLIT_TEST_TOKENS:
            full = part = None
            try:
                weight = (mlp.pre_expert_proj if name == "pooler" else mlp.post_expert_proj).weight
                n_out = weight.shape[0]
                x = _randn_bf16((tokens, weight.shape[1]), device=weight.device, seed=SEED + tokens)
                full = bf16_gemm_dispatch(x, weight, None)
                part = bf16_gemm_dispatch(x, views[name], None)
            except Exception as e:  # noqa: BLE001
                errors.append(f"{name} T={tokens}: {e!r}"[:160])
            rows = n_out // group.world_size
            if part is None or tuple(part.shape) != (tokens, rows):
                part = torch.zeros((tokens, rows), dtype=torch.bfloat16, device=device)
            cases.append((f"{name} T={tokens}", full, part))
    gathered = [tensor_model_parallel_all_gather(part, dim=-1) for _, _, part in cases]
    runs = [(False, e) for e in errors]
    for (label, full, _), out in zip(cases, gathered):
        try:
            if full is not None:
                runs.append(_split_verdict(out, full, label=label))
        except Exception as e:  # noqa: BLE001
            runs.append((False, f"{label}: {e!r}"[:160]))
    return _verdict(runs)


def _ordered_bits(x) -> torch.Tensor:
    """BF16 bit patterns as integers that grow with the value: differences count ulps."""
    bits = x.contiguous().view(torch.int16).to(torch.int32)
    return torch.where(bits < 0, -(bits & 0x7FFF), bits)


def _split_verdict(out, ref, *, label):
    """Pass within 1e-3 relative L2 of stock; reports how much is bit-identical and the max ulp."""
    torch.cuda.synchronize()
    if tuple(out.shape) != tuple(ref.shape):
        return False, f"{label}: shape {tuple(out.shape)} against {tuple(ref.shape)}"
    ulps = (_ordered_bits(out) - _ordered_bits(ref)).abs()
    same = float((ulps == 0).float().mean())
    rel = _rel(out, ref)
    ok = bool(torch.isfinite(out).all()) and rel <= 1e-3
    return ok, f"{label}: {same:.1%} bit-identical, max {int(ulps.max())} ulp, rel {rel:.1e}"


def pooler_split(moe, hidden_states):
    """EXTEND: this rank's pooler columns, all-gathered; None for stock's full GEMM."""
    return _split_gemm(moe._okc_split["pooler"], hidden_states, name="pooler")


def unpooler_split(moe, hidden_states):
    """EXTEND: this rank's unpooler columns, all-gathered; None for stock's full GEMM."""
    return _split_gemm(moe._okc_split["unpooler"], hidden_states, name="unpooler")


def _split_gemm(weight, x, *, name):
    tokens = x.shape[0]
    if not _on["split"] or tokens < OKC_SPLIT_MIN_TOKENS:
        return None
    if x.dim() != 2 or x.dtype != torch.bfloat16:
        return None
    # Prefill graphs keep stock's GEMM: capturing the all-gather in breakable graphs is unverified.
    if torch.cuda.is_current_stream_capturing():
        return None
    from sglang.srt.distributed import tensor_model_parallel_all_gather
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    if name not in _noted:
        _noted.add(name)
        if _tp_rank0():
            logger.info("okc: split %s first runs at %d tokens", name, tokens)
    # all_gather on the last dim concatenates in rank order, which is row order of the views.
    return tensor_model_parallel_all_gather(bf16_gemm_dispatch(x, weight, None), dim=-1)


# ===== Self-test =====


def _selftest(model, want, states) -> dict:
    layers = [x for x in _layers(model) if x.layer_idx in states]
    results = {}
    pairs = {}  # one layer per distinct (window, rope_theta), so every variant runs
    for x in layers:
        cfg = states[x.layer_idx][1]
        pairs.setdefault((cfg["window"], cfg["rope_theta"]), x)
    for part in ("attn_sliding", "attn_full"):
        if part not in want:
            continue
        runs = []
        for (window, _), layer in pairs.items():
            if (window > 0) != (part == "attn_sliding"):
                continue
            state_cfg = states[layer.layer_idx]
            for batch in (1, 3, 8, 13, 32):
                if _supports(part, DRAFT_TOKENS * batch, state_cfg[0]):
                    runs.append(
                        _test_attn(layer.self_attn, state_cfg, batch=batch, seed=SEED + batch)
                    )
            if _supports(part, DRAFT_TOKENS, state_cfg[0]):
                # Long context: positions near 120K on sliding layers, 100K keys on full ones.
                ctx = [120_000 if window else 100_000]
                runs.append(
                    _test_attn(layer.self_attn, state_cfg, batch=1, seed=SEED + 7, contexts=ctx)
                )
        results[part] = _verdict(runs)
    moe = [x for x in layers if x.mlp.pre_expert_proj is not None]
    tests = (
        ("pooler", _test_pooler, (8, 24, 64, 104, 256)),
        ("router", _test_router, (16, 64, 256)),
    )
    for part, test, sizes in tests:
        if part not in want:
            continue
        runs = []
        for tokens in sizes if moe else ():
            state = states[moe[0].layer_idx][0]
            if _supports(part, tokens, state):
                runs.append(test(moe[0].mlp, state, tokens=tokens, seed=SEED + tokens))
        results[part] = _verdict(runs)
    return results


def _verdict(runs):
    if not runs:
        return False, "not covered"
    return all(ok for ok, _ in runs), "; ".join(msg for _, msg in runs)


def _synthetic_batch(attn, *, batch, window, seed, contexts=None) -> dict:
    """A verify step over a permuted page table; slot 0 stays the dummy slot.

    On sliding layers the entries before a request's window point at slot 0, as SGLang's SWA
    table does, so a long context needs live slots only for its window."""
    dev = attn.qkv_proj.weight.device
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    length = DRAFT_TOKENS
    base = 6000 if window else 3000  # sliding contexts run well past the 2048 window
    ctx = list(contexts) if contexts else [base - base // (batch + 1) * b for b in range(batch)]
    ntok = [c + length for c in ctx]
    first = [max(0, c - window + 1) if window else 0 for c in ctx]  # first key any query reads
    slots = sum(n - lo for n, lo in zip(ntok, first)) + 1
    perm = torch.randperm(slots - 1, generator=gen, device=dev).to(torch.int32) + 1
    page_table = torch.zeros((batch, max(ntok) + 256), dtype=torch.int32, device=dev)
    start = 0
    for b, (n, lo) in enumerate(zip(ntok, first)):
        page_table[b, lo:n] = perm[start : start + n - lo]
        start += n - lo
    kv_shape = (slots, 1, attn.num_kv_heads, attn.head_dim)
    f32 = torch.float32
    x = torch.randn((batch * length, attn.hidden_size), generator=gen, device=dev, dtype=f32)
    return {
        "ctx": ctx,
        "first": first,
        "page_table": page_table,
        "cache_seqlens": torch.tensor(ntok, dtype=torch.int32, device=dev),
        "positions": torch.cat([torch.arange(c, c + length, device=dev) for c in ctx]),
        "cache_loc": torch.cat(
            [page_table[b, c : c + length] for b, c in enumerate(ctx)]
        ).long(),
        "cu_seqlens_q": torch.arange(
            0, batch * length + 1, length, dtype=torch.int32, device=dev
        ),
        "k_cache": torch.randn(kv_shape, generator=gen, device=dev, dtype=f32).to(FP8),
        "v_cache": torch.randn(kv_shape, generator=gen, device=dev, dtype=f32).to(FP8),
        "x": (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True))).to(torch.bfloat16),
    }


def _stock_attn(attn, sb, *, window):
    """MuseSpark1xAttention.forward with the FA3 backend's store and call, minus the all-reduce."""
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    tokens, qs, ks = sb["x"].shape[0], attn.q_size, attn.kv_size
    rows = (tokens, 1, attn.num_kv_heads, attn.head_dim)
    k_cache, v_cache = sb["k_cache"].clone(), sb["v_cache"].clone()
    qkv, _ = attn.qkv_proj(sb["x"])
    if attn.rotary_emb is not None:
        q, k = attn._fused_qk_norm(qkv, sb["positions"], attn.rotary_emb.cos_sin_cache)
    else:
        q, k = attn._fused_qk_norm(qkv)
    v, gate = qkv[:, qs + ks : qs + 2 * ks], qkv[:, qs + 2 * ks :]
    loc, u8 = sb["cache_loc"], torch.uint8
    k_cache.view(u8)[loc] = k.reshape(rows).to(FP8).view(u8)
    v_cache.view(u8)[loc] = v.reshape(rows).to(FP8).view(u8)
    out = flash_attn_with_kvcache(
        q=q.reshape(tokens, attn.num_heads, attn.head_dim).to(FP8),
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=sb["page_table"],
        cache_seqlens=sb["cache_seqlens"],
        cu_seqlens_q=sb["cu_seqlens_q"],
        max_seqlen_q=DRAFT_TOKENS,
        softmax_scale=attn.attn.scaling,
        causal=True,
        window_size=(window - 1, 0) if window else (-1, -1),
    )
    out = out[0] if isinstance(out, tuple) else out
    gated = attn._fused_o_norm_gate(out.reshape(tokens, qs), gate)
    return F.linear(gated, attn.o_proj.weight), q, gate, k_cache, v_cache


def _ref_attn(attn, sb, *, q, gate, k_cache, v_cache, window) -> torch.Tensor:
    """Exact FP32 attention over the given cache from stock's q, then the gate norm and o."""
    length, nq, nkv, hd = DRAFT_TOKENS, attn.num_heads, attn.num_kv_heads, attn.head_dim
    tokens, dev, rep = q.shape[0], q.device, nq // nkv
    qf = q.reshape(tokens, nkv, rep, hd).float()  # q head h reads KV head h // rep
    kf, vf = k_cache.float()[:, 0], v_cache.float()[:, 0]
    o = torch.empty((tokens, nq, hd), dtype=torch.float32, device=dev)
    for b, (c, lo) in enumerate(zip(sb["ctx"], sb["first"])):
        n = c + length
        idx = sb["page_table"][b, lo:n].long()
        kk, vv = kf[idx], vf[idx]
        rows = slice(b * length, (b + 1) * length)
        s = torch.einsum("lgrd,mgd->grlm", qf[rows], kk) * attn.attn.scaling
        qpos = torch.arange(c, n, device=dev)[:, None]
        kpos = torch.arange(lo, n, device=dev)[None, :]
        keep = kpos <= qpos
        if window:
            keep &= kpos > qpos - window
        s = s.masked_fill(~keep, float("-inf"))
        o[rows] = torch.einsum("grlm,mgd->lgrd", s.softmax(-1), vv).reshape(length, nq, hd)
    o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + attn.norm_eps)
    o = o * torch.sigmoid(gate.float().reshape(tokens, nq, hd))
    return o.reshape(tokens, nq * hd) @ attn.o_proj.weight.float().t()


def _test_attn(attn, state_cfg, *, batch, seed, contexts=None):
    state, cfg = state_cfg
    window = cfg["window"]
    sb = _synthetic_batch(attn, batch=batch, window=window, seed=seed, contexts=contexts)
    stock, q, gate, k_ref, v_ref = _stock_attn(attn, sb, window=window)
    ref = _ref_attn(attn, sb, q=q, gate=gate, k_cache=k_ref, v_cache=v_ref, window=window)
    k_ours, v_ours = sb["k_cache"].clone(), sb["v_cache"].clone()
    tokens = sb["x"].shape[0]
    one = _one(sb["x"].device)
    data = {
        "attn_input": sb["x"],
        "k_cache": k_ours,
        "v_cache": v_ours,
        "positions": sb["positions"],
        "cache_loc": sb["cache_loc"],
        "cache_seqlens": sb["cache_seqlens"],
        "cu_seqlens_q": sb["cu_seqlens_q"],
        "scheduler_metadata": None,
        "k_scale": one,
        "v_scale": one,
        "page_table": sb["page_table"],
        "seq_lens": None,
        "local_start": None,
        "config": dict(cfg, batch=batch, q_len=DRAFT_TOKENS, tokens=tokens),
    }
    ours = _module().attn_half(state, data)
    torch.cuda.synchronize()
    loc = sb["cache_loc"]
    e_ours, e_stock = _rel(ours, ref), _rel(stock, ref)
    e_k, e_v = _rows_rel(k_ours, k_ref, loc), _rows_rel(v_ours, v_ref, loc)
    clean = _only_rows_differ(k_ours, k_ref, loc) and _only_rows_differ(v_ours, v_ref, loc)
    ok = (
        tuple(ours.shape) == tuple(stock.shape)
        and bool(torch.isfinite(ours).all())
        and e_ours <= 2 * e_stock + 2e-3
        and max(e_k, e_v) <= 0.08
        and clean
    )
    msg = (
        f"B={batch} ctx {max(sb['ctx'])}: ours {e_ours:.4f} vs stock {e_stock:.4f} from FP32, "
        f"new K/V rows {e_k:.4f}/{e_v:.4f}, other rows untouched {clean}"
    )
    return ok, msg


def _rows_rel(cache, ref, rows) -> float:
    u8 = torch.uint8
    return _rel(cache.view(u8)[rows].view(FP8), ref.view(u8)[rows].view(FP8))


def _only_rows_differ(cache, ref, rows) -> bool:
    patched = cache.view(torch.uint8).clone()
    patched[rows] = ref.view(torch.uint8)[rows]
    return torch.equal(patched, ref.view(torch.uint8))


def _randn_bf16(shape, *, device, seed) -> torch.Tensor:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    x = torch.randn(shape, generator=gen, device=device, dtype=torch.float32)
    return x.to(torch.bfloat16)


def _close(out, ref, *, tol, label):
    torch.cuda.synchronize()
    same = tuple(out.shape) == tuple(ref.shape)
    err = _rel(out, ref) if same else float("inf")
    return same and bool(torch.isfinite(out).all()) and err <= tol, f"{label}: {err:.2e}"


def _test_pooler(mlp, state, *, tokens, seed):
    weight = mlp.pre_expert_proj.weight
    x = _randn_bf16((tokens, weight.shape[1]), device=weight.device, seed=seed)
    out = _module().pooler(x, state)
    return _close(out, F.linear(x, weight), tol=5e-3, label=f"T={tokens}")


def _test_router(mlp, state, *, tokens, seed):
    weight = mlp.gate.weight
    x = _randn_bf16((tokens, weight.shape[1]), device=weight.device, seed=seed)
    out = _module().router_split2(x, state)
    return _close(out, mlp.gate.forward_split2(x), tol=1e-4, label=f"T={tokens}")


# ===== Hooks =====


def attn_forward(attn, positions, hidden_states, forward_batch):
    """Our attention half, then stock's all-reduce, on a verify step; None for stock."""
    tokens = hidden_states.shape[0]
    if tokens > OKC_MAX_TOKENS or not forward_batch.forward_mode.is_target_verify():
        return None
    hook = attn._okc
    data = _attn_inputs(attn, hook, positions, hidden_states, forward_batch)
    if data is None:
        return None
    from sglang.srt.distributed.device_communicators.pynccl_allocator import (
        use_symmetric_memory,
    )
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().attn_tp_group
    # Allocated the way RowParallelLinear allocates o_proj's output (linear.py).
    with use_symmetric_memory(group):
        out = torch.empty(
            (tokens, attn.hidden_size),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
    out = _module().attn_half(hook["state"], data, out=out)
    _note("attn_sliding" if data["config"]["window"] else "attn_full", tokens)
    return group.all_reduce(out) if group.world_size > 1 else out


def _attn_inputs(attn, hook, positions, x, forward_batch):
    """c19's Inputs for this layer and step, read where stock's FA3 call reads them."""
    from sglang.srt.model_executor.forward_context import get_attn_backend

    layer = attn.attn
    sliding = _is_sliding(attn)
    part = "attn_sliding" if sliding else "attn_full"
    tokens, bs = x.shape[0], forward_batch.batch_size
    if not _on[part] or tokens != DRAFT_TOKENS * bs or x.dtype != torch.bfloat16:
        return None
    cfg = _step_cfg(hook, bs)
    if cfg is None or not _supports(part, tokens, hook["state"]):
        return _decline(f"{part} not covered at batch {bs}")
    backend = get_attn_backend()
    reason = _backend_reason(backend, layer, forward_batch)
    if reason is not None:
        return _decline(reason)
    md = backend.forward_metadata
    loc, page_table = forward_batch.out_cache_loc, md.page_table
    if sliding and backend.use_sliding_window_kv_pool:
        # The SWA sub-pool's write rows and table, as FlashAttentionBackend.forward_extend reads them.
        loc, page_table = md.swa_out_cache_loc, md.swa_page_table
        if page_table is None and md.page_table is not None:
            pool = backend.token_to_kv_pool
            page_table = pool.translate_loc_from_full_to_swa(md.page_table).to(torch.int32)
    seqlens, cu_q = md.cache_seqlens_int32, md.cu_seqlens_q
    shapes = dict(loc=loc, page_table=page_table, seqlens=seqlens, cu_q=cu_q)
    if not _shapes_ok(**shapes, tokens=tokens, bs=bs):
        return _decline("attention metadata shapes")
    k_cache, v_cache = backend.get_paged_mha_kv_cache(layer)
    if not (_cache_ok(k_cache, attn) and _cache_ok(v_cache, attn)):
        return _decline(f"KV buffer layout {tuple(k_cache.shape)} {k_cache.dtype}")
    one = _one(x.device)
    return {
        "attn_input": x,
        "k_cache": k_cache,
        "v_cache": v_cache,
        "positions": positions if positions.dtype == torch.int64 else positions.long(),
        "cache_loc": loc if loc.dtype == torch.int64 else loc.long(),
        "cache_seqlens": seqlens,
        "cu_seqlens_q": cu_q,
        "scheduler_metadata": None,
        "k_scale": one,
        "v_scale": one,
        "page_table": page_table,
        "seq_lens": None,
        "local_start": None,
        "config": cfg,
    }


def _decline(reason):
    """Log once (TP rank 0) why a call stays on stock, then return None."""
    if reason not in _declined:
        _declined.add(reason)
        if _tp_rank0():
            logger.info("okc: attention stays on stock code: %s", reason)
    return None


def _backend_reason(backend, layer, forward_batch):
    """The first way this step differs from the FA3 setup our kernels cover, or None."""
    from sglang.srt.layers.attention.flashattention_backend import (
        FlashAttentionBackend,
    )
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.layers.moe.utils import should_skip_mlp_all_reduce

    if not isinstance(backend, FlashAttentionBackend):
        return f"attention backend {type(backend).__name__}"
    md = backend.forward_metadata
    if md is None:
        return "no attention metadata"
    builder = backend.local_attn_builder
    checks = (
        ("FA version", backend.fa_impl_ver == 3),
        ("page size", backend.page_size == 1),
        ("speculative topk", backend.topk <= 1),
        ("MLA", not backend.use_mla),
        ("KV cache dtype", backend.kv_cache_dtype == FP8 and not backend.kv_cache_is_mxfp8),
        ("fa_skip_kv_cache", not backend.fa_skip_kv_cache),
        ("draft tokens", backend.speculative_num_draft_tokens == DRAFT_TOKENS),
        ("KV scales", layer.k_scale is None and layer.v_scale is None),
        ("softcap", not layer.logit_cap),
        ("cross attention", not layer.is_cross_attention),
        ("context parallel", not is_cp_active(forward_batch)),
        ("DCP KV mask", forward_batch.dcp_kv_mask is None),
        ("skipped all-reduce", not should_skip_mlp_all_reduce()),
        ("query length", md.max_seq_len_q == DRAFT_TOKENS),
        ("topk>1 SWA metadata", md.swa_spec_metadata is None),
        ("local attention", builder is None or not builder.applies(layer, md)),
    )
    return next((name for name, ok in checks if not ok), None)


def _shapes_ok(*, loc, page_table, seqlens, cu_q, tokens, bs) -> bool:
    if loc is None or page_table is None or seqlens is None or cu_q is None:
        return False
    return (
        loc.shape[0] == tokens
        and page_table.dim() == 2
        and page_table.shape[0] == bs
        and page_table.dtype == torch.int32
        and seqlens.shape[0] == bs
        and cu_q.shape[0] == bs + 1
    )


def _cache_ok(cache, attn) -> bool:
    # [slots, page_size 1, kv heads, head_dim], FP8 E4M3, slot-major and dense.
    shape = (1, attn.num_kv_heads, attn.head_dim)
    return (
        cache.dtype == FP8
        and cache.dim() == 4
        and tuple(cache.shape[1:]) == shape
        and cache.is_contiguous()
    )


def _step_cfg(hook, bs):
    """The step's Config, or None where okc_layer.covered() rejects it."""
    if bs not in hook["cfgs"]:
        cfg = dict(hook["cfg"], batch=bs, q_len=DRAFT_TOKENS, tokens=DRAFT_TOKENS * bs)
        hook["cfgs"][bs] = cfg if _module().covered(cfg) else None
    return hook["cfgs"][bs]


def pooler(moe, hidden_states):
    """Our pooler GEMM on a verify step; None for stock's."""
    tokens, state = hidden_states.shape[0], moe._okc["state"]
    if not _on["pooler"] or tokens > OKC_MAX_TOKENS:
        return None
    if hidden_states.dtype != torch.bfloat16 or not _supports("pooler", tokens, state):
        return None
    out = _module().pooler(hidden_states, state)
    _note("pooler", tokens)
    return out


def router_split2(moe, hidden_states):
    """Our split-BF16 router GEMM on a verify step above 8 tokens; None for stock's."""
    tokens, state = hidden_states.shape[0], moe._okc["state"]
    if not _on["router"] or not 8 < tokens <= OKC_MAX_TOKENS:
        return None
    if hidden_states.dtype != torch.bfloat16 or not _supports("router", tokens, state):
        return None
    out = _module().router_split2(hidden_states, state)
    _note("router", tokens)
    return out


# ===== Experts (patch B): our NVFP4 repack instead of Marlin's, at every M =====

# The rank-agreed decision, made at the first NVFP4 experts layer; None until then.
_experts_on = None


def experts_prepare(layer, *, natives, marlin, marlin_names=()) -> bool:
    """process_weights_after_loading for one NVFP4 experts layer bound for Marlin.

    True when handled here (our repack committed, or Marlin already run); False when the
    caller should run Marlin."""
    if _experts_on is None:
        return _experts_decide(layer, marlin=marlin, marlin_names=marlin_names)
    if not _experts_on:
        return False
    try:
        with torch.no_grad():
            est = _prepare_experts(layer)
    except Exception:
        logger.exception("okc: prepare_experts raised; this layer stays on Marlin")
        est = None
    if est is None:
        return False
    _commit_experts(layer, est, natives)
    return True


def _experts_decide(layer, *, marlin, marlin_names) -> bool:
    """The first layer: ours beside stock's Marlin, then one MIN decision for every rank.

    On: this layer moves to ours too and Marlin's bank is freed; off: it stays on Marlin."""
    global _experts_on
    reason = _experts_static_reason() if OKC_EXPERTS else "switched off"
    if reason is not None:
        _experts_on = False
        if OKC_EXPERTS and _tp_rank0():
            logger.info("okc: experts off (%s)", reason)
        return False
    from sglang.srt.distributed import get_tp_group

    group = get_tp_group()
    ok, msg, marlin_done, est = False, "not run", False, None
    built = _build()  # collective only if setup didn't build already
    # Every rank must reach the all-reduce below, whatever fails in here.
    try:
        with torch.no_grad():
            msg = "okc_layer build failed" if not built else _experts_norm_reason(layer)
            if msg is None:
                est = _prepare_experts(layer)
                if est is None:
                    msg = "prepare_experts gave None (not covered, or its self-check failed)"
            marlin()
            marlin_done = True
            if est is not None:
                ok, msg = _experts_ab(layer, est)
    except Exception as e:  # noqa: BLE001
        msg = repr(e)[:200]
        logger.exception("okc: rank %d: experts self-test failed", group.rank_in_group)
    flag = torch.tensor([int(ok)], dtype=torch.int32)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group)
    _experts_on = bool(flag.item())
    if _experts_on:  # every rank passed, so this one holds est; Marlin already freed the natives
        _commit_experts(layer, est, marlin_names)
    est = None
    if not ok:
        logger.warning("okc: rank %d: experts self-test: %s", group.rank_in_group, msg)
    if group.rank_in_group == 0:
        logger.info("okc: experts %s: %s", "on" if _experts_on else "off", msg)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return marlin_done


def _experts_norm_reason(layer):
    """How stock's post-expert norm differs from the one okc_layer applies, or None."""
    from sglang.srt.layers.muse_spark.muse_spark_layers import (
        MuseSpark1xRMSNormWithInputScale,
    )

    post = layer.post_expert_norm
    if not isinstance(post, MuseSpark1xRMSNormWithInputScale):
        return f"post-expert norm is {type(post).__name__}, not the weight-first form"
    eps = float(getattr(post, "eps", 1e-8))  # as set_post_expert_norm reads it
    if eps != float(_module().POST_NORM_EPS):
        return f"post-expert norm eps {eps} != okc_layer.POST_NORM_EPS {_module().POST_NORM_EPS}"
    return None


def _post_norm_weight(post) -> torch.Tensor:
    """w with 1 + w equal to stock's effective post-expert norm weight, bf16(weight + gain_center).

    okc_layer applies 1 + w in FP32 and stock its BF16 effective weight; w = eff - 1 is exact
    for eff in [0.5, 4), and anything inexact raises so the layer stays on Marlin."""
    eff = post._get_effective_weight()
    if eff is None:
        raise ValueError("the post-expert norm has no weight")
    eff = eff.detach().to(torch.bfloat16).float()
    w = (eff - 1.0).to(torch.bfloat16)
    if not torch.equal(w.float() + 1.0, eff):
        raise ValueError("the post-expert norm weight is not exactly 1 + w in BF16")
    return w


def _experts_static_reason():
    """Why our experts can't run at all: the same answer on every rank."""
    from sglang.srt.layers import layernorm_sp
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled
    from sglang.srt.runtime_context import get_parallel

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        return "needs SM90"
    par = get_parallel()
    sizes = (par.tp_size, par.moe_ep_size, par.moe_tp_size)
    if sizes != (8, 8, 1) or is_dp_attention_enabled():
        return f"needs TP8, EP8, no expert TP and no DP attention; tp, ep, moe tp = {sizes}"
    if layernorm_sp.layernorm_sp_enabled():
        return "sequence-parallel prefill dispatches experts elsewhere"
    return None


def _prepare_experts(layer):
    """okc_layer.prepare_experts on this layer's natives, before anything frees them."""
    okc = _module()
    if okc.API != 1:
        raise RuntimeError(f"okc_layer speaks API {okc.API}; this glue speaks 1")
    if not _build():
        raise RuntimeError("okc_layer build failed")
    return okc.prepare_experts(
        layer.gate_up_proj,
        layer.gate_up_proj_weight_scale,
        layer.gate_up_proj_weight_scale_2,
        layer.down_proj,
        layer.down_proj_weight_scale,
        layer.down_proj_weight_scale_2,
        _post_norm_weight(layer.post_expert_norm),
        local_start=layer.local_expert_offset,
    )


def _commit_experts(layer, est, natives) -> None:
    """Our repack replaces the natives, as _process_weights_for_marlin replaces them with Marlin's."""
    layer._okc_experts = est
    for name in natives:
        if name in layer._parameters:
            del layer._parameters[name]
        elif hasattr(layer, name):
            delattr(layer, name)


def _ab_routing(tokens, *, n_experts, n_local, start, gen, device) -> torch.Tensor:
    """8 distinct global experts per token: 3 of this rank's, 5 of the others'."""
    mine = torch.rand((tokens, n_local), generator=gen, device=device).argsort(dim=-1)[:, :3]
    others = torch.tensor(
        [e for e in range(n_experts) if not start <= e < start + n_local], device=device
    )
    pick = torch.rand((tokens, others.numel()), generator=gen, device=device).argsort(dim=-1)
    return torch.cat([mine + start, others[pick[:, :5]]], dim=-1).to(torch.int32)


def _experts_ab(layer, est):
    """Ours against stock's _forward_marlin on one layer, same pre-normed input and routing."""
    device = layer.post_expert_norm.weight.device
    runs = []
    for tokens in EXPERT_AB_TOKENS:
        gen = torch.Generator(device=device)
        gen.manual_seed(SEED + tokens)
        x = torch.randn((tokens, layer.hidden_size), generator=gen, device=device)
        x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True))).to(torch.bfloat16)
        ids = _ab_routing(
            tokens,
            n_experts=layer.global_num_experts,
            n_local=layer.num_local_experts,
            start=layer.local_expert_offset,
            gen=gen,
            device=device,
        )
        scores = torch.rand((tokens, ids.shape[1]), generator=gen, device=device) + 0.1
        scores = scores / scores.sum(-1, keepdim=True)
        ref = layer._forward_marlin(x, scores, ids, layer.post_expert_norm, pre_expert_norm=None)
        ours = _module().experts(x, ids, scores, est)
        runs.append(_close(ours, ref, tol=2e-2, label=f"T={tokens} against Marlin"))
    return _verdict(runs)


def experts_forward(experts, hidden_states, topk_scores, topk_ids, pre_expert_norm):
    """MuseSpark1xFp4Experts.forward on our kernels at every M, under _forward_marlin's contract."""
    if hidden_states.shape[0] == 0:
        return hidden_states.new_zeros((0, experts.hidden_size))
    if pre_expert_norm is not None:
        hidden_states = pre_expert_norm(hidden_states)
    if "experts" not in _noted:
        _noted.add("experts")
        if _tp_rank0():
            logger.info("okc: experts first run at %d tokens", hidden_states.shape[0])
    # Stock's global top-8 ids; okc_layer.experts localizes them with the layer's local_start.
    return _module().experts(hidden_states, topk_ids, topk_scores, experts._okc_experts)
