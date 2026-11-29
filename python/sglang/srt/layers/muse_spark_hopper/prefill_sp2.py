# Copyright 2026 KarLex AI, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Sequence-parallel prefill for Muse Spark on Hopper TP, with stock's bits.

Stock SGLang has a sequence-parallel (SP) prefill for Muse Spark on Blackwell
(layers/layernorm_sp.py): between the attention and MoE collectives each TP
rank keeps only its 1 / TP of the rows, so norms and residuals run on fewer
rows and each all-reduce becomes an all-gather plus a reduce-scatter. This
module enables that mode on Hopper and keeps the output bit-identical to the
non-SP path:

* the replicated projections (router, MoE pooler / unpooler) run on this
  rank's rows only from the size where a load-time check shows the row slice
  gives the same bits as the full GEMM (``exact_floor``);
* each reduce-scatter reproduces stock's all-reduce sum order (ers.py), or
  runs stock's all-reduce and keeps this rank's rows;
* the routed experts run on the Hopper MoE engine over all ranks' rows (EP),
  and the embedding is a reduce-scatter of the vocab-parallel lookups (one
  nonzero term per sum, so exact).

Forwards with fewer than ``SP_MIN_TOKENS`` tokens keep stock's all-reduce path.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Dict, Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.layers import muse_spark_hopper as hopper

logger = logging.getLogger(__name__)

# Below this many tokens per forward the all-reduce path is kept: the SP
# collectives' fixed cost is not paid back by the shorter norms and residuals.
SP_MIN_TOKENS = 1024
# ERS buffers and learned orders cover prefill forwards whose token count is a
# multiple of this (the prefill CUDA graph sizes).
ERS_SIZE_STEP = 512


def flag() -> bool:
    return bool(envs.SGLANG_MUSE_SPARK_HOPPER_PREFILL_SP2.get())


def _chunked_prefill_size() -> int:
    from sglang.srt.runtime_context import get_schedule

    try:
        return int(get_schedule().chunked_prefill_size or 0)
    except Exception:  # noqa: BLE001 - not known in this process
        return 0


def wanted(architectures) -> bool:
    """Whether Muse Spark runs SP prefill on this Hopper TP worker (once, after distributed setup)."""
    if not flag():
        return False
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled
    from sglang.srt.layers.layernorm_sp import MUSE_SP_ARCHITECTURES
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    checks = {
        "architecture": bool(architectures) and architectures[0] in MUSE_SP_ARCHITECTURES,
        "tp > 1": parallel.tp_size > 1,
        "ep == tp": getattr(parallel, "moe_ep_size", 1) == parallel.tp_size,
        "no dp attention": not is_dp_attention_enabled(),
        "no attention cp": getattr(parallel, "attn_cp_size", 1) == 1,
        "sm90": torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0),
        "bounded prefill chunks": _chunked_prefill_size() > 0,
    }
    ok = all(checks.values())
    if ok:
        logger.info("Muse Spark Hopper: sequence-parallel prefill on (TP %d)", parallel.tp_size)
    elif checks["architecture"] and checks["sm90"]:
        logger.info("Muse Spark Hopper: sequence-parallel prefill off (%s)",
                    ", ".join(k for k, v in checks.items() if not v))
    return ok


def active() -> bool:
    """SP prefill is on for this worker (wanted() turned on stock's SP flag)."""
    from sglang.srt.layers import layernorm_sp

    return flag() and layernorm_sp.layernorm_sp_enabled()


def setup_model(layers) -> None:
    """Route the SP participant linears to the Hopper paths (MuseSpark1xModel.__init__ under active()).

    Never CUTLASS's Blackwell kernels: qkv (and a dense MLP's gate_up) use torch's
    symmetric-memory all-gather + GEMM, o_proj (and a dense down) the exact
    reduce-scatter.
    """
    from sglang.srt.layers import layernorm_sp

    fused_col = layernorm_sp._HAS_TORCH_SYMM_MEM_FUSED
    for layer in layers:
        dense = not layer.is_moe_layer
        hooks = layernorm_sp.set_sp_linear_hooks
        hooks(layer.self_attn.qkv_proj, layernorm_sp.SPLinearHooks(plain=not fused_col, all_gather_matmul=qkv_ag_mm))
        hooks(layer.self_attn.o_proj, layernorm_sp.SPLinearHooks(
            plain=True, matmul_reduce_scatter=row_mm_rs, reduce_scatter=o_proj_reduce_scatter))
        if dense:
            hooks(layer.mlp.gate_up_proj, layernorm_sp.SPLinearHooks(plain=not fused_col))
            hooks(layer.mlp.down_proj, layernorm_sp.SPLinearHooks(plain=True, reduce_scatter=o_proj_reduce_scatter))
    n_moe = sum(1 for layer in layers if layer.is_moe_layer)
    moe = next((layer.mlp for layer in layers if layer.is_moe_layer), None)
    if moe is not None:
        layernorm_sp.set_sp_min_tokens(exact_floor(moe, layernorm_sp.sp_min_tokens(), _chunked_prefill_size(),
                                                   qkv=layers[0].self_attn.qkv_proj.weight))
        if n_moe == len(layers):
            setup_ers(layernorm_sp.sp_min_tokens(), layers[0].self_attn.o_proj)
        setup_pull()


def setup_pull() -> None:
    """The routed-row pull (ers.Pull) for the MoE input of SP forwards, sized for the prefill chunk."""
    from sglang.srt.distributed import get_tp_group
    from sglang.srt.layers.muse_spark_hopper import ers

    tp = get_tp_group()
    if envs.SGLANG_MUSE_SPARK_HOPPER_ERS.get() and tp.world_size == ers.W and _chunked_prefill_size() > 0:
        ers.set_pull(ers.create_pull(tp, _chunked_prefill_size()))


def _pull_for(moe, x: torch.Tensor, M: int):
    """ers.Pull when the prefill engine (whose gather reads only rows with a local route) takes these M BF16 rows."""
    from sglang.srt.layers.muse_spark_hopper import ers
    from sglang.srt.layers.muse_spark_hopper import moe as hopper_moe

    p = ers.pull_instance()
    ex = moe.experts
    if p is None or M > p.rows or x.dtype != torch.bfloat16 or x.shape[1] != p.width:
        return None
    if moe.pre_expert_norm is None or not getattr(ex, "use_marlin", False) or getattr(ex, "top_k", None) != 8:
        return None  # ers_pull reads 8 routes per row
    return p if hopper_moe.prepared(ex) and hopper.engine("moe").norm_fused(M) else None


def pooler(moe, h: torch.Tensor, gemm) -> torch.Tensor:
    """The SP pooler gemm(h, W, None); when the routed-row pull takes the MoE input, the same
    matmul writes straight into this rank's staged rows (saving the staging copy)."""
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.distributed import get_tp_group
    from sglang.srt.layers.quantization import unquant as u

    w, m = moe.pre_expert_proj.weight, h.shape[0]
    p = _pull_for(moe, h.new_empty(0, w.shape[0]), get_tp_group().world_size * m)
    # Only where bf16_gemm_dispatch is a plain torch matmul (batch-invariant mode overrides
    # aten::mm but not aten::mm.out), so the bits are the same.
    if (p is None or not moe.nvfp4_checkpoint or u._enable_bf16_splitk_gemm or u._use_hopper_bf16_gemv
            or u._use_cutedsl_bf16_gemm or is_batch_invariant_mode_enabled()):
        return gemm(h, w, None)
    return torch.mm(h, w.t(), out=p.own(m))


def _direct_for(moe, x: torch.Tensor, M: int):
    """The ERS instance when the MoE combine can write this [M, 4096] site straight into the owners' slots."""
    from sglang.srt.layers.muse_spark_hopper import ers
    from sglang.srt.layers.muse_spark_hopper import moe as hopper_moe

    inst = ers.instance()
    if inst is None or not inst.direct_ok(M):
        return None
    if x.dtype != torch.bfloat16 or x.shape[1] != 4096 or moe.pre_expert_norm is None:
        return None
    ex = moe.experts
    if not getattr(ex, "use_marlin", False) or not hopper_moe.prepared(ex):
        return None
    return inst if hopper.engine("moe").norm_fused(M) else None


def setup_ers(floor: int, o_proj=None) -> None:
    """Learn the exact reduce-scatter (ers.py) for the SP prefill sizes, from ``floor`` up to the prefill chunk."""
    from sglang.srt.distributed import get_tp_group
    from sglang.srt.layers.muse_spark_hopper import ers

    if not envs.SGLANG_MUSE_SPARK_HOPPER_ERS.get():
        logger.info("Muse Spark Hopper: exact reduce-scatter off (SGLANG_MUSE_SPARK_HOPPER_ERS=0)")
        return
    top = _chunked_prefill_size()
    sizes = [b for b in range(ERS_SIZE_STEP, top + 1, ERS_SIZE_STEP) if b >= floor and b % ers.W == 0]
    tp = get_tp_group()
    if not sizes or tp.world_size != ers.W:
        logger.info("Muse Spark Hopper: exact reduce-scatter not used (sizes %s, TP %d)", sizes, tp.world_size)
        return
    inst = ers.create(tp, sizes)
    ers.set_instance(inst)
    if inst is not None and o_proj is not None:
        inst.learn_row(o_proj, sizes)


def ffn_boundary(layer, stream: torch.Tensor, branch: torch.Tensor):
    """The SP FFN boundary as forward_jit computes it, written straight into the rows the
    next qkv all-gather reads (no staging copy); None when that buffer is not available."""
    from sglang.srt.layers.muse_spark_hopper import ers

    b, inst, dt = layer._fused_ffn_boundary, ers.instance(), layer.operator_dtype
    out = inst.ag_view(branch.shape) if inst is not None and b is not None and branch.numel() else None
    if out is None or not b.jit_selected() or not b._triton_supported(stream, branch, dt, None, None):
        return None
    from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import fused_norm_residual

    b._ensure_cached_weights(dt)
    return fused_norm_residual(
        branch, stream, b._post_norm.eps, b._pre_norm.eps, post_norm_is_input_scale=b._post_norm_is_input_scale,
        post_weight=b._cc_post_weight if b._post_norm.has_weight else None,
        pre_weight=b._cc_pre_weight if b._pre_norm.has_weight else None, alpha=b._cc_alpha if b._use_residual_gate
        else None, beta=b._cc_beta if b._use_residual_gate else None, output=out)


def a2ao_load(layers) -> None:
    """At post_load_weights, on every rank: replicas of every rank's o_proj weight for the
    all-to-all form of o_proj (each rank computes its own rows from all ranks' inputs);
    kept only when every rank can hold them."""
    from sglang.srt.layers.muse_spark_hopper import ers

    inst = ers.instance()
    if inst is None or 1024 not in inst.bufs:
        return
    m0, r, pyn, mods = torch.cuda.memory_allocated(), inst.rank, inst.tp.pynccl_comm, []
    why = "" if inst.a2a_ok and pyn is not None and pyn.available else "no size passed or no pynccl"
    try:
        mods = [] if why else [layer.self_attn.o_proj for layer in layers]
        for o in mods:
            assert o.weight.is_contiguous() and o.weight.shape == mods[0].weight.shape and o.weight.shape[1] == 1024
        if mods and getattr(mods[0], "_a2ao", None) is None:
            torch.cuda.empty_cache()
            rep = mods[0].weight.new_empty(len(mods), ers.W - 1, *mods[0].weight.shape)
            for i, o in enumerate(mods):
                o._a2ao = [o.weight if s == r else rep[i, s - (s > r)] for s in range(ers.W)]
    except Exception as e:  # noqa: BLE001
        why = f"{e!r}"
    mib = (torch.cuda.memory_allocated() - m0) / 2**20 / max(1, len(mods))
    if not ers.agree(inst.tp, not why):
        for o in mods:
            o._a2ao = None
        logger.info("Muse Spark Hopper ERS: o_proj all-to-all not used (%s)", why or "another rank failed")
        return
    with pyn.change_state(enable=True):
        for o in mods:
            for s in range(ers.W):
                inst.tp.broadcast(o._a2ao[s], s)
    torch.cuda.current_stream().synchronize()
    logger.info("Muse Spark Hopper ERS: o_proj all-to-all at %d sizes (row blocks at %s); replicas in %d layers, "
                "%.1f MiB per layer per rank)", len(inst.a2a_ok), sorted(inst.row_ok - inst.a2a_ok) or "none",
                len(mods), mib)


_ZB32: Dict[Tuple[int, int], torch.Tensor] = {}


def _split2_zb(x: torch.Tensor, hi_t: torch.Tensor, lo_t: torch.Tensor) -> torch.Tensor:
    key = (hi_t.shape[1], x.device.index)
    zb = _ZB32.get(key)
    if zb is None:
        zb = _ZB32[key] = torch.zeros(key[0], dtype=torch.float32, device=x.device)
    acc = torch.addmm(zb, x, hi_t, out_dtype=torch.float32)
    acc += torch.addmm(zb, x, lo_t, out_dtype=torch.float32)
    return acc


def router(gate, x: torch.Tensor) -> torch.Tensor:
    """The FP32 router logits of this rank's rows, as stock's split2 router computes them for all rows."""
    gate._build_split2()
    return _split2_zb(x.to(torch.bfloat16), gate._split2_hi, gate._split2_lo)


def exact_floor(moe, lo: int, top: int, qkv: Optional[torch.Tensor] = None) -> int:
    """At load time: the smallest forward size from which every replicated projection
    (router split2, pooler, unpooler) and the row-block qkv GEMM of ``qkv_ag_mm`` give the
    same bits on a 1 / TP row slice as on all rows, checked with random weights of the
    model's shapes on this GPU up to ``top`` (the prefill chunk) and agreed by all ranks;
    SP runs only from there."""
    if top <= 0:
        return 1 << 30
    from sglang.srt.distributed import get_tp_group
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    tp = get_tp_group()
    world = tp.world_size
    dev = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=dev).manual_seed(20261025)

    def rnd(shape, dtype, scale=1.0):
        return (torch.randn(tuple(shape), generator=gen, device=dev, dtype=torch.float32) * scale).to(dtype)

    wr = rnd(moe.gate.weight.shape, torch.float32, 0.02)
    hi = wr.to(torch.bfloat16)
    hi_t, lo_t = hi.t().contiguous(), (wr - hi.float()).to(torch.bfloat16).t().contiguous()
    projs = [p.weight for p in (moe.pre_expert_proj, moe.post_expert_proj) if p is not None]
    ws = [rnd(w.shape, torch.bfloat16, 0.02) for w in projs]
    wq = rnd(qkv.shape, torch.bfloat16, 0.02) if qkv is not None else None
    ks = {hi_t.shape[0]} | {w.shape[1] for w in ws} | ({wq.shape[1]} if wq is not None else set())
    xs = {k: rnd((top, k), torch.bfloat16) for k in ks}

    def same(a, b):
        iv = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
        return torch.equal(a.view(iv), b.view(iv))

    def ok(n):
        m = -(-n // world)
        x = xs[hi_t.shape[0]][:n]
        ref = torch.mm(x, hi_t, out_dtype=torch.float32)
        ref += torch.mm(x, lo_t, out_dtype=torch.float32)
        if not same(_split2_zb(x[:m], hi_t, lo_t), ref[:m]):
            return False
        for w in ws:
            y = xs[w.shape[1]][:n]
            if not same(bf16_gemm_dispatch(y[:m], w, None), bf16_gemm_dispatch(y, w, None)[:m]):
                return False
        if wq is not None:
            # qkv_ag_mm runs torch.mm on each rank's row block against weight.t() (ERS.ag_mm).
            y = xs[wq.shape[1]][:n]
            if not same(torch.mm(y[:m], wq.t()), torch.mm(y, wq.t())[:m]):
                return False
        return True

    coarse_bad = next((n for n in range(top, lo - 1, -256) if not ok(n)), None)
    first = top + 1 if coarse_bad == top else (lo if coarse_bad is None else coarse_bad + 256)
    fine_bad = []
    while first <= top:
        bad = next((n for n in range(first, min(first + 1024, top) + 1, 16) if not ok(n)), None)
        if bad is None:
            break
        fine_bad.append(bad)
        first = bad + 16
    floor = first + 512 if first <= top else 1 << 30
    t = torch.tensor([floor], dtype=torch.int64, device="cpu")
    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX, group=tp.cpu_group)
    floor = max(lo, int(t.item()))
    del xs, ws, wr, hi, hi_t, lo_t
    logger.info("Muse Spark Hopper SP prefill: from %d tokens on %s (bit-exact m-row router / pooler / "
                "unpooler from %d up to %d; coarse failure %s, fine failures %s); smaller forwards keep stock's path",
                floor, torch.cuda.get_device_name(dev), first, top, coarse_bad, fine_bad[:8])
    return floor


def _gather_rows(tp, x: torch.Tensor) -> torch.Tensor:
    x = x if x.is_contiguous() else x.contiguous()
    out = x.new_empty(tp.world_size * x.shape[0], *x.shape[1:])
    tp.all_gather_into_tensor(out, x)
    return out


def _gather_routes(tp, topk_scores: torch.Tensor, topk_ids: torch.Tensor):
    """All ranks' (scores, ids) rows from this rank's, in one all-gather when the dtypes allow packing."""
    if topk_scores.dtype == torch.float32 and topk_ids.dtype == torch.int32:
        k = topk_ids.shape[1]
        packed = _gather_rows(tp, torch.cat((topk_ids, topk_scores.view(torch.int32)), dim=1))
        return packed[:, k:].contiguous().view(torch.float32), packed[:, :k].contiguous()
    return _gather_rows(tp, topk_scores), _gather_rows(tp, topk_ids)




def reduce_scatter(tp, local: torch.Tensor, full: torch.Tensor) -> None:
    """local [M / W, H] = this rank's rows of the sum over ranks of full [M, H], with stock's all-reduce bits."""
    from sglang.srt.layers.muse_spark_hopper import ers

    inst = ers.instance()
    if inst is not None and inst.run(local, full):
        return
    m = local.shape[0]
    r0 = tp.rank_in_group * m
    local.copy_(tp.all_reduce(full)[r0:r0 + m])


def o_proj_reduce_scatter(output: torch.Tensor, full: torch.Tensor) -> None:
    """layernorm_sp.row_parallel_gbar_matmul's reduce-scatter (SPLinearHooks.reduce_scatter) for o_proj and a dense MLP's down."""
    from sglang.srt.distributed import get_tp_group

    reduce_scatter(get_tp_group(), output, full)


def qkv_ag_mm(x: torch.Tensor, weight: torch.Tensor) -> Optional[torch.Tensor]:
    """SPLinearHooks.all_gather_matmul for qkv: all-gather + GEMM without staging copies, or None."""
    from sglang.srt.layers.muse_spark_hopper import ers

    inst = ers.instance()
    if inst is None or x.dtype != torch.bfloat16 or inst.ag_view(x.shape) is None:
        return None
    return inst.ag_mm(x.contiguous(), weight.t())


def row_mm_rs(linear, x: torch.Tensor, bias) -> Optional[torch.Tensor]:
    """SPLinearHooks.matmul_reduce_scatter for o_proj: GEMM and reduce-scatter in row blocks, or None."""
    from sglang.srt.layers.muse_spark_hopper import ers

    inst = ers.instance()
    if inst is None or bias is not None:
        return None
    return inst.run_row(linear, x)


def experts(moe, expert_input: torch.Tensor, topk_scores: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
    """MuseSpark1xMoE._forward_sp_experts on Hopper: this rank's rows of the experts' summed output.

    Every rank runs its local experts (EP) on all ranks' rows, then the partial
    sums are reduce-scattered.
    """
    from sglang.srt.distributed import get_tp_group
    from sglang.srt.layers.muse_spark_hopper.kernels import moe_prefill

    tp = get_tp_group()
    m = expert_input.shape[0]
    direct = None
    if moe.nvfp4_checkpoint:
        pull = _pull_for(moe, expert_input, tp.world_size * m)
        direct = _direct_for(moe, expert_input, tp.world_size * m)
        x_all = pull.stage(expert_input) if pull is not None else _gather_rows(tp, expert_input)
        scores_all, ids_all = _gather_routes(tp, topk_scores, topk_ids)
        with contextlib.ExitStack() as hooks:
            pre = hooks.enter_context(moe_prefill.PreGather(pull.pull)) if pull is not None else None
            combine = hooks.enter_context(moe_prefill.DirectCombine(direct)) if direct is not None else None
            out = moe.experts(
                x_all, scores_all, ids_all, moe.experts.post_expert_norm, pre_expert_norm=moe.pre_expert_norm
            )
        if pre is not None and not pre.taken:
            # x_all holds this rank's rows only (the peers' rows arrive by the pull): no other path may read it.
            raise RuntimeError("Muse Spark Hopper routed-row pull: the prefill engine did not run")
        if combine is not None and not combine.taken:
            direct = None  # the engine did not take it; reduce-scatter as usual
    else:
        x = moe.pre_expert_norm(expert_input) if moe.pre_expert_norm is not None else expert_input
        x_all = _gather_rows(tp, x)
        scores_all, ids_all = _gather_routes(tp, topk_scores, topk_ids)
        out = moe.experts(x_all, scores_all, ids_all, moe.experts.post_expert_norm)
    local = out.new_empty(m, out.shape[1])
    if direct is not None:
        direct.run_direct(local, out)
    else:
        reduce_scatter(tp, local, out if out.is_contiguous() else out.contiguous())
    return local


def embed_sp(embed, norm, input_ids: torch.Tensor) -> Optional[torch.Tensor]:
    """This rank's rows of norm(embed(input_ids)): a reduce-scatter of the vocab-parallel lookups, or None."""
    from sglang.srt.distributed import get_tp_group
    from sglang.srt.layers import layernorm_sp
    from sglang.srt.layers.vocab_parallel_embedding import get_attn_tp_context, maybe_detect_oob

    tp = get_tp_group()
    W = tp.world_size
    if W == 1 or embed.tp_size != W or embed.use_attn_tp_group or get_attn_tp_context().input_scattered:
        return None
    M = input_ids.shape[0]
    Mp = -(-M // W) * W
    maybe_detect_oob(input_ids, 0, embed.num_embeddings, "VocabParallelEmbedding input id")
    local = embed._embed_local_shard(torch.nn.functional.pad(input_ids, (0, Mp - M)) if Mp > M else input_ids)
    if Mp > M:
        local[M:].zero_()
    out = local.new_empty((Mp // W, local.shape[1]))
    tp.reduce_scatter_tensor(out, local)
    layernorm_sp.set_sp_num_tokens(M)
    return norm(out)


def embed_sp_full(lm, input_ids: torch.Tensor, forward_batch) -> Optional[torch.Tensor]:
    """The text embedding of an SP forward with only this rank's rows filled (the rows SP entry keeps), or None."""
    from sglang.srt.distributed import get_tp_group
    from sglang.srt.layers import layernorm_sp

    M = input_ids.shape[0]
    if not active() or lm.embed_norm is None or not layernorm_sp.runs_sp(forward_batch.forward_mode, M):
        return None
    rows = embed_sp(lm.embed_tokens, lm.embed_norm, input_ids)
    if rows is None:
        return None
    r0 = get_tp_group().rank_in_group * rows.shape[0]
    out = rows.new_zeros((M, rows.shape[1]))
    if r0 < M:
        out[r0:r0 + rows.shape[0]].copy_(rows[:M - r0])
    return out
