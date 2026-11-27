"""Muse Spark's decoder layer at a DFLASH verify step on Hopper, on our kernels (hooks.verify_layer).

forward() computes stock's math at stock's rounding points with stock's collectives in stock's order (plus exact
gathers of the replicated pooler's and unpooler's slices); None keeps the stock path. Exceptions propagate: stock's
forward on the raising rank alone would change its collectives and hang the others. Up to 8 tokens, where stock's FP32
router reads boundary 1's unrounded output (stock_router_lo), the router's BF16 hi / lo pair also reads its BF16 low
part: FP32-equivalent, not bit-identical (a near-tie may pick another expert). Choices depend only on shared state.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch

from . import attn_vj, triton_ops

logger = logging.getLogger(__name__)

HIDDEN = 8192
D_EXPERT = 4096
N_EXPERTS = 256
TOP_K = 8
ROUTER_ROWS = 2 * N_EXPERTS  # the router's hi / lo BF16 rows, interleaved
QKV_ROWS = 2 * (attn_vj.Q_HEADS + attn_vj.KV_HEADS) * attn_vj.HEAD_DIM  # q, k, v, gate
O_COLS = attn_vj.Q_HEADS * attn_vj.HEAD_DIM
MAX_TOKENS = 256  # the largest verify forward the path takes

# triton_ops.mm's (block_n, block_k, split_k, num_warps, num_stages) by matrix and token bucket (none: cuBLAS)
PROJ_CONFIGS: Dict[Tuple[str, int], Tuple[int, int, int, int, int]] = {
    ("qkv", 8): (64, 128, 4, 4, 4),
    ("qkv", 16): (64, 128, 4, 4, 4),
    ("qkv", 32): (64, 128, 4, 4, 4),
    ("o", 8): (64, 128, 1, 4, 5),
    ("o", 16): (64, 256, 1, 4, 4),
    ("o", 32): (64, 256, 1, 4, 4),
    ("o", 64): (64, 128, 1, 4, 5),
    ("pooler", 8): (64, 128, 4, 4, 3),
    ("pooler", 16): (64, 128, 4, 4, 3),
    ("pooler", 32): (64, 128, 2, 4, 4),
    ("pooler", 64): (64, 128, 2, 4, 4),
    ("pooler_slice", 8): (32, 128, 8, 4, 3),
    ("pooler_slice", 16): (32, 128, 8, 4, 3),
    ("pooler_slice", 32): (32, 128, 8, 4, 3),
    ("pooler_slice", 64): (32, 128, 8, 4, 3),
    ("pooler_slice", 128): (64, 128, 8, 8, 4),
    ("pooler_slice", 256): (64, 128, 4, 4, 3),
    ("unpooler_slice", 8): (32, 128, 8, 2, 4),
    ("unpooler_slice", 16): (32, 128, 8, 2, 4),
    ("unpooler_slice", 32): (32, 128, 8, 2, 4),
    ("unpooler_slice", 64): (32, 128, 4, 4, 3),
    ("unpooler", 16): (64, 256, 1, 4, 4),
    ("unpooler", 32): (64, 128, 1, 4, 4),
    ("unpooler", 64): (64, 128, 2, 4, 3),
    ("pooler_rs", 8): (32, 128, 16, 4, 3),
    ("pooler_rs", 16): (64, 128, 8, 4, 5),
    ("pooler_rs", 32): (64, 128, 8, 4, 5),
    ("pooler_rs", 64): (64, 128, 8, 4, 5),
}
BUCKETS = (8, 16, 32, 64, 128, 256)
# Up to these, above gemm_ag's sizes, the slices are gathered by the padded all-reduce
POOL_SLICE_AR_MAX = 256
UNPOOL_SLICE_AR_MAX = 64
BND_WARPS = (32, 16)  # the boundary kernel's warps up to 8 tokens, then above
RN_WARPS = 2  # route_norm: its 8 argmax rounds within 2 warps
# triton_ops.mm's split-K partials and tile counters (a call that does not fit runs cuBLAS)
SPLITK_FLOATS = 1 << 20
SPLITK_COUNTERS = 4096


@dataclass
class LayerPlan:
    """What forward reads for one layer."""

    qkv: torch.Tensor
    o: torch.Tensor
    attn: bool  # attn_vj computes this layer's attention
    freqs: Optional[torch.Tensor]  # a sliding layer's RoPE inverse frequencies
    pooler: torch.Tensor
    router_pairs: torch.Tensor  # the FP32 router weight as interleaved BF16 hi / lo rows
    router: torch.Tensor
    router_bias: torch.Tensor
    router_mult: float
    route_eps: float
    wn: torch.Tensor  # the pre-expert norm's effective weight
    pre_eps: float
    unpooler: torch.Tensor
    bnd1: Tuple[torch.Tensor, ...]  # alpha, beta, the pre-FFN norm weight
    bnd1_eps: Tuple[float, float]
    # None on the last layer (stock's post-FFN step)
    bnd2: Optional[Tuple[torch.Tensor, ...]]
    bnd2_eps: Optional[Tuple[float, float]]
    pool_slice: Optional[torch.Tensor] = None  # this rank's pooler rows
    unpool_slice: Optional[torch.Tensor] = None  # this rank's unpooler rows
    router_slice: Optional[torch.Tensor] = None  # this rank's experts' rows of router_pairs
    next_ours: bool = False  # the next layer takes the path too (boundary 2 may trigger it early)


class _State:
    def __init__(self) -> None:
        self.prepared = False
        self.layers = 0  # layers on the path (0: off)
        self.ext: Any = None
        self.draft_tokens = 0
        self.max_tokens = 0
        self.sms = 0
        self.splitk_ws: Optional[torch.Tensor] = None
        self.splitk_cnt: Optional[torch.Tensor] = None
        # for hooks.status_line
        self.declined: Dict[str, int] = {}
        self.off = ""
        self.attn_off = ""
        self.attn_layers = 0


STATE = _State()
PLAN_ATTR = "_hopper_verify_plan"


def launch_limits(spec: Any, schedule: Any, graph: Any) -> Optional[Tuple[int, int]]:
    """(the largest draft block, the most verify tokens) of this launch, or None: the path stays off."""
    algo = getattr(spec, "speculative_algorithm", None)
    sizes = [
        int(n)
        for n in (
            getattr(spec, "speculative_num_draft_tokens", None),
            getattr(spec, "max_speculative_num_draft_tokens", None),
        )
        if isinstance(n, int) and n >= 1
    ]
    if not algo or not sizes:
        return None
    decode = getattr(getattr(graph, "cuda_graph_config", None), "decode", None)
    batch = getattr(schedule, "max_running_requests", None) or getattr(
        decode, "max_bs", None
    )
    if not batch or int(batch) < 1:
        return None
    return max(sizes), min(max(sizes) * int(batch), MAX_TOKENS)


def _boundary_weights(b: Any, post_scale: bool) -> Optional[tuple]:
    """The boundary's cached kernel weights if triton_ops.boundary computes it, else None."""
    from sglang.srt.layers.muse_spark.muse_spark_layers import (
        MuseSpark1xRMSNormWithInputScale,
    )

    if b is None:
        return None
    b._ensure_cached_weights(torch.bfloat16)  # as stock's kernels do
    ok = (
        b._use_residual_gate
        and b._post_norm_is_input_scale == post_scale
        and not isinstance(b._pre_norm, MuseSpark1xRMSNormWithInputScale)
        and bool(b._post_norm.has_weight) == post_scale
        and b._pre_norm.has_weight
        and all(
            t.numel() == HIDDEN and t.dtype == torch.float32
            for t in (b._cc_alpha, b._cc_beta)
        )
        and b._cc_pre_weight.numel() == HIDDEN
        and b._cc_pre_weight.dtype == torch.bfloat16
        and (
            not post_scale
            or (
                b._cc_post_weight.numel() == HIDDEN
                and b._cc_post_weight.dtype == torch.bfloat16
            )
        )
    )
    if not ok:
        return None
    eps = (float(b._post_norm.eps), float(b._pre_norm.eps))
    if post_scale:
        return (b._cc_alpha, b._cc_beta, b._cc_post_weight, b._cc_pre_weight), eps
    return (b._cc_alpha, b._cc_beta, b._cc_pre_weight), eps


def _attention_projections(
    attn: Any,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """(qkv, o) weights where our GEMMs compute stock's projections, else (None, None)."""
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    qkv, o = getattr(attn, "qkv_proj", None), getattr(attn, "o_proj", None)
    if qkv is None or o is None:
        return None, None
    ok = (
        getattr(qkv, "bias", None) is None
        and getattr(o, "bias", None) is None
        and isinstance(getattr(qkv, "quant_method", None), UnquantizedLinearMethod)
        and isinstance(getattr(o, "quant_method", None), UnquantizedLinearMethod)
        and qkv.weight.dtype == torch.bfloat16
        and o.weight.dtype == torch.bfloat16
        and qkv.weight.shape == (QKV_ROWS, HIDDEN)
        and o.weight.shape == (HIDDEN, O_COLS)
        and qkv.weight.is_contiguous()
        and o.weight.is_contiguous()
        and not getattr(qkv, "gather_output", True)
        and getattr(o, "input_is_parallel", False)
        and getattr(o, "reduce_results", False)
        and getattr(o, "use_dp_attention_reduce", False)
        and not getattr(o, "use_decode_attn_tp", False)
    )
    return (qkv.weight, o.weight) if ok else (None, None)


def _experts_ok(mlp: Any) -> bool:
    """The experts module takes pre-normed rows, as stock calls it: the bank or BF16 experts."""
    from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import (
        MuseSpark1xBf16Experts,
    )

    experts = getattr(mlp, "experts", None)
    if experts is None or getattr(mlp, "finalize_ar_workspace", None) is not None:
        return False
    if getattr(mlp, "nvfp4_checkpoint", False):
        return getattr(experts, "hopper_bank", None) is not None
    return isinstance(experts, MuseSpark1xBf16Experts)


def _declined(reason: str) -> None:
    """prepare_layer's None, the reason counted for the status line."""
    STATE.declined[reason] = STATE.declined.get(reason, 0) + 1
    return None


@torch.no_grad()
def prepare_layer(layer: Any, comm: Any, attention_ok: bool) -> Optional[LayerPlan]:
    """This layer's LayerPlan (views of stock's weights, which must stay in place), or None: the layer stays stock."""
    mlp = getattr(layer, "mlp", None)
    if not getattr(layer, "is_moe_layer", False) or not _experts_ok(mlp):
        return _declined("experts")
    if (
        getattr(layer, "operator_dtype", None) != torch.bfloat16
        or getattr(layer, "_router_dtype", None) != torch.float32
    ):
        return _declined("dtypes")
    if (
        mlp.pre_expert_proj is None
        or mlp.post_expert_proj is None
        or mlp.top_k != TOP_K
        or float(mlp.route_scale) != 1.0
        or getattr(mlp, "moe_tp_size", 1) != 1
        or not getattr(mlp, "router_in_fp32", False)
    ):
        return _declined("moe block")
    b1 = _boundary_weights(layer._fused_attn_boundary, post_scale=False)
    b2 = _boundary_weights(layer._fused_ffn_boundary, post_scale=True)
    # (no FFN boundary: the last layer)
    if b1 is None or (b2 is None and layer._fused_ffn_boundary is not None):
        return _declined("boundary")
    pooler, router, unpooler = (
        mlp.pre_expert_proj.weight,
        mlp.gate.weight,
        mlp.post_expert_proj.weight,
    )
    if (
        pooler.shape != (D_EXPERT, HIDDEN)
        or pooler.dtype != torch.bfloat16
        or not pooler.is_contiguous()
        or router.shape != (N_EXPERTS, HIDDEN)
        or router.dtype != torch.float32
        or unpooler.shape != (HIDDEN, D_EXPERT)
        or unpooler.dtype != torch.bfloat16
        or not unpooler.is_contiguous()
    ):
        return _declined("moe weights")
    wn = mlp.pre_expert_norm.effective_weight()
    if wn is None or wn.dtype != torch.bfloat16 or wn.numel() != D_EXPERT:
        return _declined("moe weights")
    qkv_w, o_w = _attention_projections(layer.self_attn)
    if qkv_w is None:
        return _declined("projections")
    attn = attention_ok and attn_vj.layer_supported(layer.self_attn)
    pairs = torch.empty(
        (ROUTER_ROWS, HIDDEN), dtype=torch.bfloat16, device=pooler.device
    )
    hi = router.to(torch.bfloat16)  # MuseSpark1xRouter._build_split2's pair
    pairs[0::2] = hi
    pairs[1::2] = (router - hi.float()).to(torch.bfloat16)
    plan = LayerPlan(
        qkv=qkv_w,
        o=o_w,
        attn=attn,
        freqs=attn_vj.inv_freq(layer.self_attn) if attn else None,
        pooler=pooler,
        router_pairs=pairs,
        router=router,
        router_bias=mlp.gate.e_score_correction_bias,
        router_mult=float(mlp.router_multiplier),
        route_eps=float(mlp.route_eps),
        wn=wn,
        pre_eps=float(mlp.pre_expert_norm.eps),
        unpooler=unpooler,
        bnd1=b1[0],
        bnd1_eps=b1[1],
        bnd2=b2 and b2[0],
        bnd2_eps=b2 and b2[1],
    )
    world, rank = getattr(comm, "world_size", 0), getattr(comm, "rank", 0)
    if world >= 1 and HIDDEN % world == 0 and D_EXPERT % world == 0:
        rows = HIDDEN // world  # gemm_local's slice
        plan.unpool_slice = unpooler[rank * rows : (rank + 1) * rows]
        rows = D_EXPERT // world
        plan.pool_slice = pooler[rank * rows : (rank + 1) * rows]
        # (each rank's experts' ids are contiguous and ascending by rank)
        if N_EXPERTS % world == 0:
            rows = ROUTER_ROWS // world
            plan.router_slice = pairs[rank * rows : (rank + 1) * rows]
    return plan


def _prepare_guarded(layer: Any, comm: Any, attention_ok: bool) -> Optional[LayerPlan]:
    """prepare_layer, an exception declining the layer: every rank must still reach the agreement."""
    try:
        return prepare_layer(layer, comm, attention_ok)
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "Muse Spark Hopper verify path: layer %s stays stock (%s: %s)",
            getattr(layer, "layer_idx", "?"),
            type(e).__name__,
            str(e)[:200],
        )
        return _declined(type(e).__name__)


def _setup(device: torch.device, ext: Any, attention: bool) -> Tuple[bool, bool]:
    """(the workspaces made, attn_vj's setup done), before the agreement: a failure declines on every rank."""
    try:
        STATE.sms = attn_vj.sm_count(device)
        STATE.splitk_ws = torch.empty(SPLITK_FLOATS, dtype=torch.float32, device=device)
        STATE.splitk_cnt = torch.zeros(
            SPLITK_COUNTERS, dtype=torch.int32, device=device
        )
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "Muse Spark Hopper verify path: no workspaces (%s: %s)",
            type(e).__name__,
            str(e)[:200],
        )
        return False, False
    if not attention:
        return True, False
    try:
        attn_vj.setup(ext, device, STATE.sms)
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "Muse Spark Hopper verify path: attn_vj's setup failed (%s: %s)",
            type(e).__name__,
            str(e)[:200],
        )
        STATE.attn_off = "setup failed"
        return True, False
    return True, True


def _plan_model(
    layers: list, ext: Any, limits: Optional[Tuple[int, int]]
) -> Tuple[list, bool, bool]:
    """(each layer's LayerPlan or None, the workspaces made, attn_vj's setup done) on this rank."""
    from sglang.srt.distributed import get_tp_group
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled

    able = limits is not None and not is_dp_attention_enabled()
    if not able:
        STATE.off = "DP attention" if limits is not None else "launch limits unknown"
    comm = get_tp_group().ca_comm
    device = layers[0].self_attn.qkv_proj.weight.device
    attention_ok = able and limits[0] >= attn_vj.BLOCK and hasattr(ext, "attn_vj")
    if able and not attention_ok:
        STATE.attn_off = (
            f"{limits[0]} draft tokens" if limits[0] < attn_vj.BLOCK else "not built"
        )
    plans = [
        _prepare_guarded(layer, comm, attention_ok) if able else None
        for layer in layers
    ]
    ready, attention = False, False
    if any(p is not None for p in plans):
        ready, attention = _setup(
            device, ext, any(p is not None and p.attn for p in plans)
        )
    return plans, ready, attention


def prepare_model(
    layers: list, ext: Any, limits: Optional[Tuple[int, int]], agree: Any
) -> int:
    """Every layer's LayerPlan, once, at the same call on every rank (outside any capture), agreed by the ranks."""
    STATE.prepared = True
    n = len(layers)
    try:
        plans, ready, attention = _plan_model(layers, ext, limits)
    # (every rank must reach the agreement: all stock)
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "Muse Spark Hopper verify path off: its preparation failed (%s: %s)",
            type(e).__name__,
            str(e)[:200],
        )
        STATE.off = f"prepare raised {type(e).__name__}"
        plans, ready, attention = [None] * n, False, False
    # (the same layers, and attention, on every rank)
    flags = agree(
        [p is not None and ready for p in plans]
        + [p is not None and p.attn and attention for p in plans]
    )
    count = 0
    for i, (layer, plan) in enumerate(zip(layers, plans)):
        if plan is not None and not flags[i]:
            plan = _declined("another rank" if ready else "no workspaces")
        if plan is not None:
            plan.attn = flags[n + i]
            plan.freqs = plan.freqs if plan.attn else None
            plan.next_ours = i + 1 < n and flags[i + 1] and plans[i + 1] is not None
            count += 1
        setattr(layer, PLAN_ATTR, plan)
    if count:
        STATE.ext, (STATE.draft_tokens, STATE.max_tokens) = ext, limits
    STATE.layers = count
    STATE.attn_layers = sum(
        1 for layer in layers if getattr(getattr(layer, PLAN_ATTR), "attn", False)
    )
    return count


def eligible(
    layer: Any, forward_batch: Any, attn_input: torch.Tensor, stream: torch.Tensor
) -> int:
    """The call's block (draft tokens a request) where the path takes it, else 0, decided from what all ranks share."""
    if getattr(layer, PLAN_ATTR, None) is None:
        return 0
    mode = getattr(forward_batch, "forward_mode", None)
    if mode is None or not mode.is_target_verify():
        return 0
    if (
        attn_input.dim() != 2
        or attn_input.dtype != torch.bfloat16
        or attn_input.shape[1] != HIDDEN
        or stream.dtype != torch.float32
        or stream.shape != attn_input.shape
    ):
        return 0
    spec = getattr(forward_batch, "spec_info", None)
    block = getattr(spec, "draft_token_num", None)
    requests = getattr(forward_batch, "batch_size", None)
    tokens = attn_input.shape[0]
    if (
        not isinstance(block, int)
        or not isinstance(requests, int)
        or block < 1
        or getattr(spec, "num_tokens_per_req", block) != block
        or getattr(spec, "topk", 1) != 1
        or getattr(spec, "ragged_verify_layout", None) is not None
        or tokens != requests * block
        or not 0 < tokens <= STATE.max_tokens
    ):
        return 0
    return block


def forward(
    layer: Any,
    positions: torch.Tensor,
    stream: torch.Tensor,
    attn_input: torch.Tensor,
    forward_batch: Any,
    block: int,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """(stream, next_attn_input) as MuseSpark1xDecoderLayer.forward returns them."""
    from sglang.srt.distributed import get_tp_group

    plan: LayerPlan = getattr(layer, PLAN_ATTR)
    tokens = attn_input.shape[0]
    dev = attn_input.device

    # S1
    qkv = _project(attn_input, plan.qkv, "qkv", tokens, launch=False)
    gated = None
    if plan.attn and block != attn_vj.BLOCK:
        attn_vj._declined(f"block {block}")
    elif plan.attn:
        inputs = attn_vj.gather(layer.self_attn, forward_batch)
        if inputs is not None:
            gated = attn_vj.run(
                STATE.ext, inputs, qkv, plan.freqs, STATE.sms, pdl=False
            )
    if gated is None:
        gated = layer.self_attn.gated_attention(positions, qkv, forward_batch)
    a = _o_projection(gated, plan.o, tokens)

    # S2
    stream1 = torch.empty((tokens, HIDDEN), dtype=torch.float32, device=dev)
    h = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
    warps = BND_WARPS[tokens > 8]
    late = tokens > STATE.sms  # (from one wave on: the norm weights load where used)
    # (v's BF16 low part, where stock's FP32 router reads v unrounded)
    lo = (
        torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
        if stock_router_lo(layer, tokens)
        else None
    )
    alpha1, beta1, wpre1 = plan.bnd1
    triton_ops.boundary(
        a.contiguous(),
        stream.contiguous(),
        alpha1,
        beta1,
        None,
        wpre1,
        *plan.bnd1_eps,
        stream1,
        h,
        post_scale=False,
        warps=warps,
        lo=lo,
        late=late,
    )
    comm = get_tp_group().ca_comm
    p, logits, pairs, chunk = _pooler_router(h, plan, tokens, comm, lo)
    ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=dev)
    wts = torch.empty((tokens, TOP_K), dtype=torch.float32, device=dev)
    x = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev)
    experts = layer.mlp.experts
    triton_ops.route_norm(
        logits,
        plan.router_bias,
        p,
        plan.wn,
        ids,
        wts,
        x,
        plan.router_mult,
        plan.route_eps,
        plan.pre_eps,
        pairs=pairs,
        chunk=chunk,
        warps=RN_WARPS,
        launch=False,
    )
    _capture_experts(layer, ids)
    # stock's call (x pre-normed), then _reduce_and_unpool's all-reduce
    y = experts(x, wts, ids, experts.post_expert_norm)
    if layer.mlp.tp_size > 1:
        y = _all_reduce(y)

    # S3
    last = plan.bnd2 is None  # (no FFN boundary to defer a gather into)
    unpool = (
        stock_unpool(layer.mlp, comm, y)
        if plan.unpool_slice is not None
        else "replicated"
    )
    if unpool != "replicated":
        # gemm_local
        local = _project(y, plan.unpool_slice, "unpooler_slice", tokens, launch=False)
        if unpool == "deferred" and not last:  # (the gather inside stock's boundary 2)
            next_attn_input, stream2 = _all_gather_boundary(
                comm, local, stream1, layer._fused_ffn_boundary
            )
            return stream2, next_attn_input
        f = _all_gather(comm, local)
    elif (
        plan.unpool_slice is not None
        and comm.world_size > 1
        and tokens <= UNPOOL_SLICE_AR_MAX
    ):
        f = _project(
            y, plan.unpool_slice, "unpooler_slice", tokens, launch=False, ar=comm
        )
    else:
        f = _project(y, plan.unpooler, "unpooler", tokens, launch=not last)
    if last:  # stock's post-FFN norm and residual gate
        return (
            layer.post_feedforward_residual_gate(
                stream1, layer.post_feedforward_layernorm(f)
            ),
            None,
        )
    stream2 = torch.empty((tokens, HIDDEN), dtype=torch.float32, device=dev)
    next_attn_input = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
    alpha2, beta2, wpost2, wpre2 = plan.bnd2
    # (stream1 is boundary 1's, done before the experts' all-reduce began: read before the wait)
    triton_ops.boundary(
        f,
        stream1,
        alpha2,
        beta2,
        wpost2,
        wpre2,
        *plan.bnd2_eps,
        stream2,
        next_attn_input,
        post_scale=True,
        stream_early=True,
        warps=warps,
        launch=plan.next_ours,
        late=late,
    )
    return stream2, next_attn_input


# Stock's decisions the collectives and the router must match, from stock's own helpers (muse_spark.py)


def stock_router_fp32(mlp: Any, tokens: int) -> bool:
    """Whether stock routes `tokens` rows in FP32 (MuseSpark1xMoE._forward_experts' not use_split2)."""
    from sglang.srt.models import muse_spark

    return not (
        mlp.router_in_fp32
        and muse_spark._use_split_bf16_router(tokens)
        and mlp.gate.weight.dtype == torch.float32
    )


def stock_router_lo(layer: Any, tokens: int) -> bool:
    """Whether stock's FP32 router reads boundary 1's unrounded output (its JIT kernel's), not the BF16 upcast."""
    return stock_router_fp32(
        layer.mlp, tokens
    ) and layer._fused_attn_boundary.jit_selected()


def stock_unpool(mlp: Any, comm: Any, y: torch.Tensor) -> str:
    """Which unpooler stock's _reduce_and_unpool runs on y outside SP: "deferred", "gather" or "replicated"."""
    from sglang.kernels.ops.communication.muse_spark_all_gather import (
        gemm_ag_supported,
    )

    comm = comm if mlp.tp_size > 1 else None
    if not gemm_ag_supported(comm, y, mlp.post_expert_proj.weight):
        return "replicated"
    return "deferred" if mlp._defers_unpool_gather(comm, y.shape[0]) else "gather"


def _bucket(tokens: int) -> int:
    return next((b for b in BUCKETS if tokens <= b), 0)


def _fits(name: str, tokens: int, k: int, n: int) -> Optional[Tuple[int, ...]]:
    cfg = PROJ_CONFIGS.get((name, _bucket(tokens)))
    if cfg is None or not triton_ops.mm_fits(
        tokens, k, n, cfg, SPLITK_FLOATS, SPLITK_COUNTERS
    ):
        return None
    return cfg


def _pooler_router(
    h: torch.Tensor, plan: LayerPlan, tokens: int, comm: Any, lo: Optional[torch.Tensor]
) -> Tuple[torch.Tensor, Optional[torch.Tensor], bool, int]:
    """S2's projections of h -> (p, logits, pairs, chunk) for route_norm, the pooler sliced across the ranks where a
    gather takes it (with "pooler_rs", p also carries each rank's experts' logits: chunk > 0)."""
    dev = h.device
    # (room: gemm_ag's push slot)
    gather, room, ar = None, 1 << 62, 0
    if plan.pool_slice is not None:
        if _gemm_ag_takes(comm, h, plan.pooler):
            gather = lambda local: _all_gather(comm, local)  # noqa: E731
            room = getattr(comm, "max_push_size", 0)
        elif comm.world_size > 1 and tokens <= POOL_SLICE_AR_MAX:
            gather = lambda local: _ar_gather(comm, local)  # noqa: E731
            ar = comm.world_size
    w = plan.pool_slice if gather is not None else plan.pooler
    xlo = lo
    if gather is not None and plan.router_slice is not None:
        rs = plan.router_slice
        chunk = w.shape[0] + 3 * rs.shape[0] // 2
        cfg = _fits("pooler_rs", tokens, HIDDEN, w.shape[0] + rs.shape[0])
        if cfg is not None and room >= 2 * tokens * chunk * comm.world_size:
            full, local = _ar_local(comm, tokens, chunk, dev, ar)
            triton_ops.mm(
                h,
                w,
                local,
                cfg,
                STATE.splitk_ws,
                STATE.splitk_cnt,
                w2=rs,
                epi=3,
                xlo=xlo,
                launch=False,
                ranks=ar,
                rank=comm.rank if ar else 0,
            )
            return (_all_reduce(full) if ar else gather(local)), None, False, chunk
    rows = w.shape[0] + ROUTER_ROWS
    cfg = _fits(
        "pooler_slice" if gather is not None else "pooler", tokens, HIDDEN, rows
    )
    if cfg is not None:
        full, p = _ar_local(comm, tokens, w.shape[0], dev, ar)
        logits = torch.empty((tokens, N_EXPERTS), dtype=torch.float32, device=dev)
        # (a gather after it is a stock kernel: no early trigger then)
        triton_ops.mm(
            h,
            w,
            p,
            cfg,
            STATE.splitk_ws,
            STATE.splitk_cnt,
            w2=plan.router_pairs,
            out2=logits,
            epi=2,
            xlo=xlo,
            launch=gather is None,
            ranks=ar,
            rank=comm.rank if ar else 0,
        )
        if ar:
            return _all_reduce(full), logits, False, 0
        return (gather(p) if gather is not None else p), logits, False, 0
    # cuBLAS: the pooler, then the router's pairs with FP32 output (summed in route_norm)
    p = torch.nn.functional.linear(h, w)
    logits = _mm_fp32(h, plan.router_pairs)
    if xlo is not None:
        logits += _mm_fp32(xlo, plan.router_pairs)
    return (gather(p) if gather is not None else p), logits, True, 0


def _project(
    x: torch.Tensor,
    w: torch.Tensor,
    name: str,
    tokens: int,
    launch: bool,
    ar: Any = None,
) -> torch.Tensor:
    """x @ w.T in BF16 (triton_ops.mm, else cuBLAS); ar: gathered by the padded all-reduce."""
    cfg = _fits(name, tokens, x.shape[1], w.shape[0])
    if cfg is None:
        out = torch.nn.functional.linear(x, w)
        return out if ar is None else _ar_gather(ar, out)
    ranks = ar.world_size if ar is not None else 0
    full, out = _ar_local(ar, tokens, w.shape[0], x.device, ranks)
    triton_ops.mm(
        x,
        w,
        out,
        cfg,
        STATE.splitk_ws,
        STATE.splitk_cnt,
        launch=launch,
        ranks=ranks,
        rank=ar.rank if ranks else 0,
    )
    return _all_reduce(full) if ranks else out


def _ar_local(
    comm: Any, tokens: int, cols: int, device: torch.device, ranks: int
) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
    """(the padded all-reduce's buffer, this rank's columns of it), or (None, a new tensor)."""
    if not ranks:
        return None, torch.empty((tokens, cols), dtype=torch.bfloat16, device=device)
    full = torch.empty((tokens, ranks * cols), dtype=torch.bfloat16, device=device)
    return full, full[:, comm.rank * cols : (comm.rank + 1) * cols]


def _mm_fp32(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return torch.mm(x, w.t(), out_dtype=torch.float32)


def _o_projection(gated: torch.Tensor, w: torch.Tensor, tokens: int) -> torch.Tensor:
    """RowParallelLinear.forward of o_proj with our GEMM (into the attention group's symmetric memory)."""
    from sglang.srt.distributed.device_communicators.pynccl_allocator import (
        use_symmetric_memory,
    )
    from sglang.srt.layers.moe.utils import should_skip_mlp_all_reduce
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().attn_tp_group
    with use_symmetric_memory(group):
        out = _project(gated, w, "o", tokens, launch=False)
    if group.world_size > 1 and not should_skip_mlp_all_reduce():
        out = group.all_reduce(out)
    return out


def _all_reduce(x: torch.Tensor) -> torch.Tensor:
    from sglang.srt.distributed import tensor_model_parallel_all_reduce

    return tensor_model_parallel_all_reduce(x)


def _gemm_ag_takes(comm: Any, x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Stock's gemm_ag_supported, for the pooler (which stock on Hopper never gathers)."""
    from sglang.kernels.ops.communication.muse_spark_all_gather import (
        gemm_ag_supported,
    )

    return gemm_ag_supported(comm, x, weight)


def _all_gather(comm: Any, local: torch.Tensor) -> torch.Tensor:
    """gemm_ag's all-gather of the ranks' column slices."""
    from sglang.kernels.ops.communication.muse_spark_all_gather import all_gather

    out = torch.empty(
        (local.shape[0], local.shape[1] * comm.world_size),
        dtype=local.dtype,
        device=local.device,
    )
    return all_gather(comm, local, out)


def _all_gather_boundary(
    comm: Any, local: torch.Tensor, stream: torch.Tensor, boundary: Any
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Stock's deferred unpooler gather (all_gather_norm_residual)."""
    from sglang.kernels.ops.communication.muse_spark_all_gather_norm_residual import (
        all_gather_norm_residual,
    )

    return all_gather_norm_residual(
        comm, local, stream, **boundary.jit_kernel_kwargs()
    )


def _ar_gather(comm: Any, local: torch.Tensor) -> torch.Tensor:
    """The ranks' column slices gathered by the TP all-reduce of zero-padded slices: exact (one non-zero term)."""
    cols = local.shape[1]
    pad = (comm.rank * cols, (comm.world_size - 1 - comm.rank) * cols)
    return _all_reduce(torch.nn.functional.pad(local, pad))


def _capture_experts(layer: Any, topk_ids: torch.Tensor) -> None:
    from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

    capturer = get_global_experts_capturer()
    if capturer is not None:  # as stock's _forward_experts
        capturer.capture(layer_id=layer.layer_idx, topk_indices=topk_ids)
