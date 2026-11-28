"""Agree on pg support across ranks before replacing Marlin's expert packs."""

import functools
import logging

import torch

from sglang.srt.layers.muse_spark.hopper import PG64_MAX_T, PG_NARROW_MAX_T, m1, pg_moe
from sglang.srt.layers.muse_spark.hopper.capabilities import (
    current_hopper_capability,
)
from sglang.srt.utils.common import cdiv, is_cuda, print_info_once

logger = logging.getLogger(__name__)


def pg_moe_capability(layer) -> str | None:
    from sglang.srt.runtime_context import get_parallel

    if get_parallel().attn_dp_size > 1:
        return "attention DP"
    if not isinstance(getattr(layer, "w13_weight", None), torch.Tensor):
        return "missing NVFP4 weights"
    if not layer.w13_weight.is_cuda or not is_cuda():
        return "non-CUDA weights"
    if not current_hopper_capability(layer.w13_weight.device).supported:
        return "requires CUDA SM90"
    if getattr(layer, "num_local_experts", 0) > 64:
        return "more than 64 local slots"
    if getattr(layer, "global_num_experts", 0) > pg_moe.REP_EXPERTS:
        return "more than 256 global experts"
    if getattr(layer, "hidden_size", pg_moe.HIDDEN) != pg_moe.HIDDEN:
        return "hidden size is not 4096"
    if (
        getattr(layer, "intermediate_size_per_partition", pg_moe.HIDDEN)
        != pg_moe.HIDDEN
    ):
        return "intermediate size is not 4096"
    if getattr(layer, "top_k", None) != pg_moe.TOP_K:
        return "top-k is not 8"
    return None


@functools.cache
def _streams(device):
    return torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)


def _agreed(ok: bool, what: str) -> bool:
    from sglang.srt.layers.muse_spark.hopper.ext_coll import agree

    res = agree(ok) if torch.distributed.is_initialized() else ok
    if ok and not res:
        logger.warning("pg %s failed on peer rank; keeping Marlin.", what)
    return res


def pg_available() -> bool:
    import torch.distributed as dist

    from sglang.srt.runtime_context import get_flags, get_parallel, get_resources

    compile_enabled = get_flags().capture.enable_torch_compile
    group = get_parallel().tp_group.cpu_group if dist.is_initialized() else None
    key = ("muse_spark_hopper.pg_available", group, compile_enabled)
    available = get_resources().buffers
    if key not in available:
        if compile_enabled:
            logger.info("pg capture declined: --enable-torch-compile is on.")
        from sglang.srt.layers.muse_spark.hopper import cuda_ext

        ok = not compile_enabled and cuda_ext.built()
        available[key] = _agreed(ok, "MoE build/capture policy")
    return available[key]


def _build_packs(layer) -> dict | None:
    w13, w2 = layer.w13_weight.data, layer.w2_weight.data
    sf13, sf2 = layer.w13_weight_scale.data, layer.w2_weight_scale.data
    gs13, gs2 = layer.w13_weight_scale_2.data, getattr(layer, "w2_weight_scale_2", None)
    if gs2 is None or {w13.dtype, w2.dtype} != {torch.uint8} or not w13.is_cuda:
        return None
    gs2, H = gs2.data, pg_moe.HIDDEN
    if {w13.dim(), w2.dim(), sf13.dim(), sf2.dim()} != {3}:
        return None
    E, I2, HB = w13.shape
    if (
        (I2, HB * 2, *w2.shape[:2], w2.shape[2] * 2) != (2 * H, H, E, H, H)
        or gs13.shape != (E,)
        or gs2.shape != (E,)
        or sf13.shape[:2] != (E, I2)
        or sf2.shape[:2] != (E, H)
        or any(
            bool((((v & 0x78) == 0) | (v >= 0x7F)).any())
            for v in (sf13.view(torch.uint8), sf2.view(torch.uint8))
        )
    ):
        return None
    side, keep = _streams(w13.device)
    cur = torch.cuda.current_stream()
    side.wait_stream(cur)
    with torch.cuda.stream(side):

        def u8(t):
            return t.contiguous().view(torch.uint8)

        built = {
            "w13_gs32": gs13.float().contiguous(),
            "w2_gs32": gs2.float().contiguous(),
            "pg_wsf13": pg_moe.pack_wsf(w13.contiguous(), u8(sf13), gated=True),
            "pg_wsf2": pg_moe.pack_wsf(w2.contiguous(), u8(sf2), gated=False),
        }
    keep.wait_stream(side)
    with torch.cuda.stream(keep):
        packs = {"H": H, **{k: torch.empty_like(t).copy_(t) for k, t in built.items()}}
    cur.wait_stream(keep)
    keep.synchronize()
    del built
    return packs


def maybe_capture_nvfp4_packs(layer) -> bool:
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts

    if not isinstance(layer, MuseSpark1xFp4Experts):
        return False
    reason = pg_moe_capability(layer)
    if reason:
        logger.info("pg capture declined; keeping Marlin: %s", reason)
        return False
    if not pg_available():
        return False
    try:
        state = _build_packs(layer)
    except Exception as e:  # noqa: BLE001
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        logger.warning("pg pack build failed; keeping Marlin: %s", str(e)[-2000:])
        state = None

    if not _agreed(state is not None, "pack build") or state is None:
        logger.warning("pg pack capture declined; layer stays on Marlin.")
        return False
    layer._hopper_moe_state = state
    layer._derived_weight_cache_error = (
        "Online weight updates are not supported: pg MoE packs replace expert weights."
    )
    for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
        old = getattr(layer, name)
        setattr(
            layer,
            name,
            torch.nn.Parameter(old.data.new_empty((0,)), requires_grad=False),
        )
    del old
    torch.cuda.empty_cache()
    logger.info("pg packs captured for MoE layer (pg only).")
    return True


def maybe_forward(layer, hs, scores, ids, post_norm, pre_expert_norm=None):
    st, T = layer._hopper_moe_state, hs.shape[0]
    if T == 0:
        return hs.new_empty((0, hs.shape[1]))
    if bad := _decline_reason(layer, hs, ids, post_norm, st):
        raise RuntimeError(f"pg-only MoE layer cannot run this batch: {bad}")
    print_info_once("pg MoE active.")
    early_key = (ids.data_ptr(), tuple(ids.shape), tuple(ids.stride()))
    ids, hs = ids.to(torch.int32).contiguous(), hs.contiguous()
    if T <= PG64_MAX_T and (s := _small_front(hs, pre_expert_norm)) is not None:
        return _moe_pg(layer, hs, scores, ids, st, True, *s, True, early_key)
    if pre_expert_norm is not None:
        hs = pre_expert_norm(hs).contiguous()
    return _moe_pg(
        layer, hs, scores, ids, st, T <= PG_NARROW_MAX_T, early_key=early_key
    )


def _small_front(hs, norm):
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNorm

    if type(norm) is not MuseSpark1xRMSNorm:
        return None
    sms = torch.cuda.get_device_properties(hs.device).multi_processor_count
    w = norm._get_effective_weight() if hs.shape[0] <= 2 * (sms - 1) else None
    return (
        (w, float(norm.eps))
        if w is not None
        and w.dtype is torch.bfloat16
        and w.is_contiguous()
        and w.numel() == hs.shape[1]
        else None
    )


def _decline_reason(layer, hs, ids, post_norm, st):
    if torch.compiler.is_compiling():
        return "inside torch.compile"
    if hs.shape[1] != st["H"] or hs.dtype is not torch.bfloat16:
        return f"hidden {tuple(hs.shape)} {hs.dtype}"
    if ids.shape[1] != 8:
        return f"topk {ids.shape[1]}"
    if post_norm is None:
        return "no post-expert norm"
    if layer._post_expert_norm is not post_norm:
        layer.set_post_expert_norm(post_norm)
    return (
        None if layer._post_expert_norm_weight is not None else "unweighted post-norm"
    )


def pg_prep(layer, topk_ids, rs):
    n = layer.num_local_experts
    return pg_moe.route_front(
        topk_ids, *_route_map(layer), n, pg_moe.round_blocks(n), ordered=rs is not None
    )


def prep_early(layer, topk_ids, main):
    state, T = getattr(layer, "_hopper_moe_state", None), topk_ids.shape[0]
    if state is None or T <= PG64_MAX_T or layer._post_expert_norm_weight is None:
        return
    key = (topk_ids.data_ptr(), tuple(topk_ids.shape), tuple(topk_ids.stride()))
    ids = topk_ids.to(torch.int32).contiguous()
    rs = m1.rs_slot(layer, T, ids.device)
    front = pg_prep(layer, ids, rs)
    layer._pg_early = (key, front, rs)
    if not torch.cuda.is_current_stream_capturing():
        for t in front:
            t.record_stream(main)


def _route_map(layer):
    if layer._hopper_rep_table is None:
        return layer._expert_map, None
    return None, (layer._hopper_rep_table, layer.replica_plan["me"])


def finalize_routes(layer, y, scores, lids):
    from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
        fused_post_expert_norm_weighted_sum,
    )

    return fused_post_expert_norm_weighted_sum(
        y,
        scores,
        norm_weight=layer._post_expert_norm_weight,
        eps=layer._post_expert_norm_eps,
        weight_first=layer._post_expert_norm_weight_first,
        slot_expert_ids=lids,
        out=getattr(layer, "_mc_out", None),
    )


def _moe_pg(
    layer,
    x,
    scores,
    ids,
    st,
    route,
    norm_weight=None,
    norm_eps=0.0,
    pdl=False,
    early_key=None,
):
    e, layer._pg_early = getattr(layer, "_pg_early", None), None
    bm = pg_moe.block_m(x.shape[0])
    if e and e[0] == early_key:
        _, e, rs = e
    else:
        e = None
        rs = None if bm == 64 else m1.rs_slot(layer, x.shape[0], x.device)
    if route:
        emap, rep = _route_map(layer)
    else:
        lids, *prep = e or pg_prep(layer, ids, rs)
    kw = dict(
        wsf13=st["pg_wsf13"],
        gs13=st["w13_gs32"],
        wsf2=st["pg_wsf2"],
        gs2=st["w2_gs32"],
        bm=bm,
        rs=None if rs is None else (rs[1].data_ptr(), rs[3], rs[0].shape[0]),
    )
    if route:
        y, lids = pg_moe.grouped_pg_small(
            x,
            ids,
            emap,
            rep=rep,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            # Enable dependent-launch PDL on 128-row gather and expert GEMMs.
            pdl=pdl or bm == 128,
            routed=e,
            **kw,
        )
    else:
        cap = pg_moe.round_blocks(layer.num_local_experts)
        y = pg_moe.grouped_pg(x, *prep, cap=cap, **kw)
        rounds = cdiv(prep[1].shape[0], cap) if cap else 1
    if rs is not None:
        return m1.rs_receive(layer, rs, scores, 1 if route else rounds)
    return finalize_routes(layer, y.view(x.shape[0], 8, x.shape[1]), scores, lids)
