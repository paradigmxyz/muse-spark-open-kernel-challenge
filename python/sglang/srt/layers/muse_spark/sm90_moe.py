"""Fused NVFP4 routed experts for Muse Spark on sm_90, in place of the Marlin MoE.

prepare_layer repacks the experts into Marlin's own storage; after its first write a failure raises OwnedStorageError.
"""

from __future__ import annotations

import logging
import types
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.moe import muse_spark_fp4_moe_sm90
from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
    _post_expert_norm_weighted_sum_kernel,
)
from sglang.srt.layers.muse_spark.sm90_moe_snapshot import NATIVE_NAMES
from sglang.srt.runtime_context import get_exec

logger = logging.getLogger(__name__)

# The CUDA kernel is specialised to this per-rank layout (experts per rank, top-k, hidden,
# intermediate); a layer with any other layout takes the stock Marlin path.
E_LOCAL, TOPK, H, I = 32, 8, 4096, 4096
SELFTEST_TOL = 2e-2
ROUTE_FOLD_T = 128
# The one-pass route kernel runs cdiv(N, 1024) dependent steps in each of its E_LOCAL programs;
# above four steps the two-pass form (one step per program, one more launch) has less to wait on.
ROUTE_SPLIT_MIN_N = 4 * 1024
ROUTE_SPLIT_BLOCK = 512
# Cleared when the two-pass route kernels fail the startup self-test.
_route_split_ok = True
# Token counts for the route-table-only self-test: several count blocks, and more
# blocks than one scan step reads.
ROUTE_SPLIT_SELFTEST_T = (1 << 12, 1 << 14, 5 << 12)

_ready = False
_MOD = None


@triton.jit(do_not_specialize=["N"])
def muse_spark_sm90_moe_pos(lid_ptr, pos_ptr, cnt_ptr, N, BLOCK: tl.constexpr):
    e = tl.program_id(0)
    run = 0
    for s in range(0, N, BLOCK):
        offs = s + tl.arange(0, BLOCK)
        inb = offs < N
        lv = tl.load(lid_ptr + offs, mask=inb, other=-1)
        m = (lv == e).to(tl.int32)
        c = tl.cumsum(m, 0)
        tl.store(pos_ptr + offs, run + c - 1, mask=inb & (m > 0))
        run += tl.sum(m, 0)
    tl.store(cnt_ptr + e, run)


@triton.jit
def muse_spark_sm90_moe_combine(
    y_ptr,
    rrow_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    TOPK_: tl.constexpr,
    H_: tl.constexpr,
    eps,
    WEIGHT_FIRST: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    tok = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H_
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for k in tl.static_range(TOPK_):
        row = tl.load(rrow_ptr + tok * TOPK_ + k)
        if row >= 0:
            x = tl.load(y_ptr + row.to(tl.int64) * H_ + offs, mask=mask, other=0.0).to(
                tl.float32
            )
            if WEIGHT_FIRST:
                y = x * w
                var = tl.sum(y * y, axis=0) / H_
                y = y * tl.rsqrt(var + eps)
            else:
                var = tl.sum(x * x, axis=0) / H_
                y = x * tl.rsqrt(var + eps) * w
            s = tl.load(s_ptr + tok * TOPK_ + k).to(tl.float32)
            acc += y * s
    tl.store(
        out_ptr + tok.to(tl.int64) * H_ + offs,
        acc.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit(do_not_specialize=["N", "NZ"])
def muse_spark_sm90_moe_route(
    ids_ptr,
    map_ptr,
    lid_ptr,
    pos_ptr,
    cnt_ptr,
    zb_ptr,
    N,
    NZ,
    E_: tl.constexpr,
    HAS_MAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    e = tl.program_id(0)
    run = 0
    for s in range(0, N, BLOCK):
        offs = s + tl.arange(0, BLOCK)
        inb = offs < N
        g = tl.load(ids_ptr + offs, mask=inb, other=0).to(tl.int32)
        if HAS_MAP:
            lv = tl.load(map_ptr + g, mask=inb & (g >= 0), other=-1).to(tl.int32)
        else:
            lv = g
        lv = tl.where(inb, lv, -1)
        m = (lv == e).to(tl.int32)
        c = tl.cumsum(m, 0)
        tl.store(pos_ptr + offs, run + c - 1, mask=inb & (m > 0))
        if e == 0:
            tl.store(lid_ptr + offs, lv, mask=inb)
            tl.store(pos_ptr + offs, lv * 0, mask=inb & ((lv < 0) | (lv >= E_)))
        run += tl.sum(m, 0)
    tl.store(cnt_ptr + e, run)
    if e == 0:
        for s in range(0, NZ, BLOCK):
            offs = s + tl.arange(0, BLOCK)
            tl.store(zb_ptr + offs, tl.zeros([BLOCK], dtype=tl.int32), mask=offs < NZ)


# Two-pass form of muse_spark_sm90_moe_route for large N, with identical outputs: each route is
# read once, and pos = routes to the same expert in earlier blocks + rank within this block.
@triton.jit(do_not_specialize=["N"])
def muse_spark_sm90_moe_route_count(
    ids_ptr,
    map_ptr,
    lid_ptr,
    rank_ptr,
    bcnt_ptr,
    N,
    E_: tl.constexpr,
    HAS_MAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    offs = b * BLOCK + tl.arange(0, BLOCK)
    inb = offs < N
    g = tl.load(ids_ptr + offs, mask=inb, other=0).to(tl.int32)
    if HAS_MAP:
        lv = tl.load(map_ptr + g, mask=inb & (g >= 0), other=-1).to(tl.int32)
    else:
        lv = g
    lv = tl.where(inb, lv, -1)
    tl.store(lid_ptr + offs, lv, mask=inb)
    rank = tl.full([BLOCK], -1, tl.int32)
    for e in tl.static_range(E_):
        m = (lv == e).to(tl.int32)
        rank = tl.where(m > 0, tl.cumsum(m, 0) - 1, rank)
        tl.store(bcnt_ptr + b * E_ + e, tl.sum(m, 0))
    tl.store(rank_ptr + offs, rank, mask=inb)


@triton.jit(do_not_specialize=["N", "NZ", "NB"])
def muse_spark_sm90_moe_route_scan(
    lid_ptr,
    pos_ptr,
    bcnt_ptr,
    cnt_ptr,
    zb_ptr,
    N,
    NZ,
    NB,
    E_: tl.constexpr,
    BLOCK: tl.constexpr,
    RB: tl.constexpr,
):
    b = tl.program_id(0)
    eids = tl.arange(0, E_)
    start = tl.zeros([E_], dtype=tl.int32)
    for s in range(0, b, RB):
        rows = s + tl.arange(0, RB)
        c = tl.load(
            bcnt_ptr + rows[:, None] * E_ + eids[None, :],
            mask=(rows < b)[:, None],
            other=0,
        )
        start += tl.sum(c, 0)
    offs = b * BLOCK + tl.arange(0, BLOCK)
    inb = offs < N
    lv = tl.load(lid_ptr + offs, mask=inb, other=-1)
    rank = tl.load(pos_ptr + offs, mask=inb, other=0)
    first = tl.sum(tl.where(lv[:, None] == eids[None, :], start[None, :], 0), 1)
    valid = (lv >= 0) & (lv < E_)
    tl.store(pos_ptr + offs, tl.where(valid, first + rank, 0), mask=inb)
    if b == NB - 1:
        tl.store(cnt_ptr + eids, start + tl.load(bcnt_ptr + b * E_ + eids))
    if b == 0:
        for s in range(0, NZ, BLOCK):
            zo = s + tl.arange(0, BLOCK)
            tl.store(zb_ptr + zo, tl.zeros([BLOCK], dtype=tl.int32), mask=zo < NZ)


def _shape(t):
    return tuple(t.shape)


def _dtype_name(t):
    return str(t.dtype).replace("torch.", "")


def _layer_shape_ok(experts) -> bool:
    return (
        experts.num_local_experts == E_LOCAL
        and experts.top_k == TOPK
        and experts.hidden_size == H
        and experts.intermediate_size_per_partition == I
    )


def _native_layout_ok(native) -> bool:
    want = (
        (native["gate_up_proj"], (E_LOCAL, 2 * I, H // 2), "uint8"),
        (native["down_proj"], (E_LOCAL, H, I // 2), "uint8"),
        (
            native["gate_up_proj_weight_scale"],
            (E_LOCAL, 2 * I, H // 16),
            "float8_e4m3fn",
        ),
        (
            native["down_proj_weight_scale"],
            (E_LOCAL, H, I // 16),
            "float8_e4m3fn",
        ),
    )
    for t, shape, dt in want:
        if _shape(t) != shape or _dtype_name(t) != dt:
            return False
    s13 = native["gate_up_proj_weight_scale_2"]
    s2 = native["down_proj_weight_scale_2"]
    if _shape(s13)[:1] != (E_LOCAL,) or _shape(s2)[:1] != (E_LOCAL,):
        return False
    return True


def _device_ok() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def ineligible(experts, native) -> Optional[str]:
    """Why the layer cannot take the kernel, judged from its native NVFP4 tensors (keyed by
    sm90_moe_snapshot.NATIVE_NAMES) without writing anything; None if it can."""
    # The same device check as setup(), made before the snapshot clones anything.
    if not _device_ok():
        return "no sm_90 GPU"
    # Its row tiles accumulate in batch-size-dependent orders. The setting is resolved before
    # model load, while the batch-invariant mode it enables is switched on only after it.
    if get_exec().deterministic.enable_deterministic_inference:
        return "deterministic inference"
    # Stock Marlin also serves FP16 activations (layer.params_dtype); this kernel is BF16 only.
    if experts.params_dtype != torch.bfloat16:
        return f"activation dtype {experts.params_dtype}"
    if not _layer_shape_ok(experts) or not _native_layout_ok(native):
        return "unsupported layout"
    if not (
        _scales_finite(native["gate_up_proj_weight_scale"])
        and _scales_finite(native["down_proj_weight_scale"])
    ):
        return "NaN block scales"
    return None


def supports(experts, hidden_states, topk_scores, topk_ids, pre_norm=None) -> bool:
    if not _ready or experts.sm90_moe_state is None:
        return False
    hs, ts, ti = _shape(hidden_states), _shape(topk_scores), _shape(topk_ids)
    if len(hs) != 2 or hs[1] != H:
        return False
    if ts != (hs[0], TOPK) or ti != (hs[0], TOPK):
        return False
    if _dtype_name(hidden_states) != "bfloat16" or not hidden_states.is_cuda:
        return False
    if experts._post_expert_norm_weight is None:
        return False
    return True


def _scales_finite(sf) -> bool:
    # E4M3 NaN (0x7f / 0xff) has no exact BF16 Marlin equivalent; repack handles every other byte.
    return not bool(((sf.view(torch.uint8) & 0x7F) == 0x7F).any())


def _module():
    global _MOD
    if _MOD is None:
        _MOD = muse_spark_fp4_moe_sm90.build()
        _MOD.moe_init(muse_spark_fp4_moe_sm90.MOE_SMEM_SM90)
    return _MOD


def _shared(device):
    return {
        "no_zero": torch.empty((0,), dtype=torch.int32, device=device),
        "no_zero_f": torch.empty((0,), dtype=torch.float32, device=device),
        "no_zero_b": torch.empty((0,), dtype=torch.bfloat16, device=device),
        "g_pre_expert_norm": torch.empty((0,), dtype=torch.bfloat16, device=device),
        "g_post_expert_norm": torch.empty((0,), dtype=torch.bfloat16, device=device),
        "moe_dbg": torch.empty((0,), dtype=torch.int64, device=device),
        "smem": muse_spark_fp4_moe_sm90.MOE_SMEM_SM90,
        "nsm": torch.cuda.get_device_properties(device).multi_processor_count,
    }


def _split_dst(E, n, device):
    nt = n // 128
    ks = muse_spark_fp4_moe_sm90.KS
    return (
        torch.empty((E, nt, ks, 4096), dtype=torch.uint8, device=device),
        torch.empty((E, nt, ks, 512), dtype=torch.uint8, device=device),
    )


def _repack_into(w, sf, gated, codes, scales, before_write=None):
    for e in range(w.shape[0]):
        r = muse_spark_fp4_moe_sm90.repack(w[e : e + 1], sf[e : e + 1], gated)
        if before_write is not None:
            before_write()
            before_write = None
        codes[e].copy_(r[0, :, :, :4096])
        scales[e].copy_(r[0, :, :, 4096:])
        del r


def _layer_state(w13, w13_sf, gs13, w2, w2_sf, gs2, dst=None, before_write=None):
    """before_write runs once, right before the first copy into dst."""
    st = _shared(w13.device)
    st["mod"] = _module()
    if dst is None:
        dst = _split_dst(w13.shape[0], w13.shape[1], w13.device) + _split_dst(
            w2.shape[0], w2.shape[1], w2.device
        )
    st["w13r"], st["w13s"], st["w2r"], st["w2s"] = dst
    _repack_into(w13, w13_sf, True, st["w13r"], st["w13s"], before_write)
    _repack_into(w2, w2_sf, False, st["w2r"], st["w2s"])
    st["w13_gs"] = gs13.float().contiguous()
    st["w2_gs"] = gs2.float().contiguous()
    return st


def _marlin_view(prm, E, n, inner):
    ks = muse_spark_fp4_moe_sm90.KS
    t = prm.data
    nbytes = t.numel() * t.element_size()
    want = E * (n // 128) * ks * inner
    if not t.is_contiguous() or nbytes != want:
        return None
    return t.view(-1).view(torch.uint8).view(E, n // 128, ks, inner)


def _takeover_plan(experts):
    """Read-only: the Marlin storage views and global scales, or None (with a warning) if ineligible."""
    native = {n: getattr(experts, "native_" + n) for n in NATIVE_NAMES}
    reason = ineligible(experts, native)
    if reason is None:
        params = (
            experts.w13_weight,
            experts.w13_weight_scale,
            experts.w2_weight,
            experts.w2_weight_scale,
        )
        if any(not isinstance(p, torch.nn.Parameter) for p in params):
            reason = "no Marlin Parameters to take over"
    if reason is None:
        dst = (
            _marlin_view(experts.w13_weight, E_LOCAL, 2 * I, 4096),
            _marlin_view(experts.w13_weight_scale, E_LOCAL, 2 * I, 512),
            _marlin_view(experts.w2_weight, E_LOCAL, H, 4096),
            _marlin_view(experts.w2_weight_scale, E_LOCAL, H, 512),
        )
        if any(d is None for d in dst):
            reason = "Marlin storage does not match the split repack byte for byte"
    if reason is not None:
        logger.warning("Muse Spark sm90 MoE: %s; stock path for this layer", reason)
        return None
    s13 = native["gate_up_proj_weight_scale_2"]
    gs13 = (s13[:, 0] if len(_shape(s13)) == 2 else s13).to(torch.bfloat16).float()
    gs2 = native["down_proj_weight_scale_2"].reshape(-1).to(torch.bfloat16).float()
    return dst, gs13, gs2


def prepare_layer(experts) -> bool:
    if not _ready:
        return False
    if experts.sm90_moe_state is not None:
        return True
    try:
        plan = _takeover_plan(experts)
    except Exception as exc:
        # Nothing is written before this point, so the layer keeps its Marlin path.
        logger.warning(
            "Muse Spark sm90 MoE: layer check failed, stock path for this layer: %s: %s",
            type(exc).__name__,
            exc,
        )
        return False
    if plan is None:
        return False
    dst, gs13, gs2 = plan

    def own_storage():
        experts.sm90_owns_storage = True

    try:
        st = _layer_state(
            experts.native_gate_up_proj,
            experts.native_gate_up_proj_weight_scale,
            gs13,
            experts.native_down_proj,
            experts.native_down_proj_weight_scale,
            gs2,
            dst=dst,
            before_write=own_storage,
        )
    except Exception as exc:
        # After the first copy into Marlin's storage there is no stock path left.
        if experts.sm90_owns_storage:
            raise
        logger.warning(
            "Muse Spark sm90 MoE: repack failed before writing, stock path for this layer: %s: %s",
            type(exc).__name__,
            exc,
        )
        return False
    experts.sm90_moe_state = st
    for name in (
        "native_gate_up_proj",
        "native_down_proj",
        "native_gate_up_proj_weight_scale",
        "native_down_proj_weight_scale",
    ):
        if name in experts.__dict__:
            delattr(experts, name)
    return True


def _local_ids(experts, topk_ids):
    ids = topk_ids.to(torch.int32)
    emap = experts._expert_map
    if emap is not None:
        ids = torch.where(ids < 0, -1, emap[ids.clamp_min(0)])
    return ids.to(torch.int32).contiguous()


def _routes(lids):
    n = lids.numel()
    pos = torch.zeros_like(lids)
    cnt = torch.empty((E_LOCAL,), dtype=torch.int32, device=lids.device)
    muse_spark_sm90_moe_pos[(E_LOCAL,)](lids, pos, cnt, n, BLOCK=1024, num_warps=4)
    return pos, cnt


def _combine(y, rrow, topk_scores, weight, eps, weight_first, out_dtype):
    T = rrow.shape[0]
    out = torch.empty((T, H), dtype=out_dtype, device=y.device)
    muse_spark_sm90_moe_combine[(T,)](
        y,
        rrow,
        weight,
        topk_scores.contiguous(),
        out,
        TOPK_=TOPK,
        H_=H,
        eps=eps,
        WEIGHT_FIRST=weight_first,
        BLOCK_H=H,
        num_warps=8,
        num_stages=2,
    )
    return out


def _forward_pairs(st, x, lids, pos, cnt, zb=None):
    return muse_spark_fp4_moe_sm90.moe_forward(st, x, lids, pos, cnt, x.shape[0], zb=zb)


def _fold_ok(experts, topk_ids):
    emap = experts._expert_map
    if (
        topk_ids.dtype != torch.int32
        or topk_ids.dim() != 2
        or topk_ids.shape[1] != TOPK
    ):
        return False
    return emap is None or (
        emap.dtype == torch.int32 and emap.dim() == 1 and emap.is_contiguous()
    )


def _forward_ids(st, x, experts, topk_ids):
    emap = experts._expert_map
    ids = topk_ids if topk_ids.is_contiguous() else topk_ids.contiguous()
    return muse_spark_fp4_moe_sm90.moe_forward(
        st,
        x,
        None,
        None,
        None,
        x.shape[0],
        route=(ids, emap if emap is not None else ids.new_empty((0,))),
    )


def _fused_norm_weight(pre_norm):
    if (
        type(pre_norm).__name__ != "MuseSpark1xRMSNorm"
        or not pre_norm.zero_centered_gamma
    ):
        return None
    if float(pre_norm.gain_center) != 1.0 or float(pre_norm.eps) != 1e-5:
        return None
    w = pre_norm.weight
    if (
        w is None
        or w.dtype != torch.bfloat16
        or w.numel() != H
        or not w.is_contiguous()
        or not w.is_cuda
    ):
        return None
    return w


def _norm_state(experts, st, w):
    cached = experts.sm90_moe_normed
    if cached is None or cached[0] is not w:
        cached = (w, dict(st, g_pre_expert_norm=w))
        experts.sm90_moe_normed = cached
    return cached[1]


def _fused_routes_ok(experts, topk_ids):
    emap = experts._expert_map
    if topk_ids.dtype not in (torch.int32, torch.int64):
        return False
    return emap is None or (
        emap.dtype == torch.int32 and emap.dim() == 1 and emap.is_contiguous()
    )


def _routes_fused(experts, topk_ids, T, split=None):
    ids = topk_ids if topk_ids.is_contiguous() else topk_ids.contiguous()
    emap = experts._expert_map
    dev = ids.device
    lids = torch.empty(ids.shape, dtype=torch.int32, device=dev)
    pos = torch.empty_like(lids)
    cnt = torch.empty((E_LOCAL,), dtype=torch.int32, device=dev)
    nz = 1 + muse_spark_fp4_moe_sm90.max_tiles(T)
    zb = torch.empty((nz,), dtype=torch.int32, device=dev)
    n = ids.numel()
    if split is None:
        split = _route_split_ok and n > ROUTE_SPLIT_MIN_N
    if split:
        nb = triton.cdiv(n, ROUTE_SPLIT_BLOCK)
        bcnt = torch.empty((nb, E_LOCAL), dtype=torch.int32, device=dev)
        muse_spark_sm90_moe_route_count[(nb,)](
            ids,
            emap if emap is not None else lids,
            lids,
            pos,
            bcnt,
            n,
            E_=E_LOCAL,
            HAS_MAP=emap is not None,
            BLOCK=ROUTE_SPLIT_BLOCK,
            num_warps=8,
        )
        muse_spark_sm90_moe_route_scan[(nb,)](
            lids,
            pos,
            bcnt,
            cnt,
            zb,
            n,
            nz,
            nb,
            E_=E_LOCAL,
            BLOCK=ROUTE_SPLIT_BLOCK,
            RB=256,
            num_warps=8,
        )
        return lids, pos, cnt, zb
    muse_spark_sm90_moe_route[(E_LOCAL,)](
        ids,
        emap if emap is not None else lids,
        lids,
        pos,
        cnt,
        zb,
        ids.numel(),
        nz,
        E_=E_LOCAL,
        HAS_MAP=emap is not None,
        BLOCK=1024,
        num_warps=4,
    )
    return lids, pos, cnt, zb


def run(experts, hidden_states, topk_scores, topk_ids, pre_norm=None):
    T = hidden_states.shape[0]
    if T == 0:
        return hidden_states.new_zeros((0, H))
    st = experts.sm90_moe_state
    if pre_norm is not None:
        w = _fused_norm_weight(pre_norm)
        if w is None:
            hidden_states = pre_norm(hidden_states)
        else:
            st = _norm_state(experts, st, w)
    x = hidden_states.contiguous()
    if T <= ROUTE_FOLD_T and _fold_ok(experts, topk_ids):
        out = _forward_ids(st, x, experts, topk_ids)
    elif _fused_routes_ok(experts, topk_ids):
        lids, pos, cnt, zb = _routes_fused(experts, topk_ids, T)
        out = _forward_pairs(st, x, lids, pos, cnt, zb)
    else:
        lids = _local_ids(experts, topk_ids)
        pos, cnt = _routes(lids)
        out = _forward_pairs(st, x, lids, pos, cnt, None)
    return _combine(
        out["y"],
        out["rrow"],
        topk_scores,
        experts._post_expert_norm_weight,
        experts._post_expert_norm_eps,
        bool(experts._post_expert_norm_weight_first),
        hidden_states.dtype,
    )


def _deq(q, sf, gs):
    lut = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        device=q.device,
    )
    v = torch.stack((lut[(q & 15).long()], lut[(q >> 4).long()]), dim=-1).reshape(
        q.shape[0], -1
    )
    # As BF16 Marlin decodes the scales: sign dropped, zero and subnormal scales give zero weights.
    mag = sf.view(torch.uint8) & 0x7F
    s = torch.where(mag < 8, 0.0, mag.view(torch.float8_e4m3fn).float())
    return (v.view(q.shape[0], -1, 16) * (s * gs).unsqueeze(-1)).reshape(
        q.shape[0], -1
    )


def _special_scales(sf, g, rows):
    """Give 1 in 8 blocks a zero or subnormal scale, 1 in 16 a negative one, and every block of
    sf[rows] a zero or subnormal one (zero weights, so that expert's outputs must be zero)."""
    b = sf.view(torch.uint8)
    pick = torch.randint(0, 16, b.shape, generator=g, device=b.device)
    tiny = torch.randint(0, 8, b.shape, generator=g, device=b.device).to(torch.uint8)
    tiny = tiny | ((pick & 1) << 7).to(torch.uint8)
    b = torch.where(pick < 2, tiny, torch.where(pick == 2, b | 0x80, b))
    b[rows] = tiny[rows]
    return b.view(torch.float8_e4m3fn)


def _disable_route_split(exc):
    # The two-pass tables are optional: keep the one-pass kernel.
    global _route_split_ok
    _route_split_ok = False
    logger.warning(
        "Muse Spark sm90 MoE: two-pass route tables disabled, using one pass: %s: %s",
        type(exc).__name__,
        exc,
    )


def _selftest_split_routes(dev, g):
    """Check the two-pass route tables alone at prefill sizes, against the reference."""
    emap = torch.full((256,), -1, dtype=torch.int32, device=dev)
    emap[:E_LOCAL] = torch.arange(E_LOCAL, dtype=torch.int32, device=dev)
    holder = types.SimpleNamespace(_expert_map=emap)
    for T in ROUTE_SPLIT_SELFTEST_T:
        ids = torch.randint(0, 256, (T, TOPK), generator=g, device=dev).to(
            torch.int32
        )
        lids = emap[ids.long()].contiguous()
        pos, cnt = _routes(lids)
        fl, fp, fc, fz = _routes_fused(holder, ids, T, split=True)
        if not (
            torch.equal(fl, lids)
            and torch.equal(fp, pos)
            and torch.equal(fc, cnt)
            and not bool(fz.any())
        ):
            raise RuntimeError(
                f"Muse Spark sm90 MoE self-test: two-pass routes differ at T={T}"
            )


def _selftest():
    dev = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=dev).manual_seed(4242)
    E = E_LOCAL
    w13 = torch.randint(
        0, 256, (E, 2 * I, H // 2), generator=g, device=dev, dtype=torch.uint8
    )
    w2 = torch.randint(
        0, 256, (E, H, I // 2), generator=g, device=dev, dtype=torch.uint8
    )
    w13_sf = torch.exp2(
        7 + 0.4 * torch.randn((E, 2 * I, H // 16), generator=g, device=dev)
    ).clamp(8, 448)
    w2_sf = torch.exp2(
        7 + 0.4 * torch.randn((E, H, I // 16), generator=g, device=dev)
    ).clamp(8, 448)
    w13_sf, w2_sf = w13_sf.to(torch.float8_e4m3fn), w2_sf.to(torch.float8_e4m3fn)
    # Expert 1 loses its up projection and expert 2 its down projection.
    w13_sf = _special_scales(w13_sf, g, (1, slice(I, 2 * I)))
    w2_sf = _special_scales(w2_sf, g, (2,))
    gs = (
        torch.full((E,), 1.0 / (8.6 * 2**14 * 4096) ** 0.5, device=dev)
        .to(torch.bfloat16)
        .float()
    )
    st = _layer_state(w13, w13_sf, gs, w2, w2_sf, gs)
    pw = (1.0 + 0.1 * torch.randn((H,), generator=g, device=dev)).to(torch.bfloat16)
    for T in (1, 8, 40, 64, 80, 127, 200, 480, 700):
        x = torch.randn((T, H), generator=g, device=dev).to(torch.bfloat16)
        ids = torch.stack(
            [3 + torch.randperm(253, generator=g, device=dev)[:TOPK] for _ in range(T)]
        ).to(torch.int32)
        ids[:, 0] = torch.randint(0, 3, (T,), generator=g, device=dev).to(torch.int32)
        if T == 127:
            ids[:, 0] = 0
        emap = torch.full((256,), -1, dtype=torch.int32, device=dev)
        emap[:E] = torch.arange(E, dtype=torch.int32, device=dev)
        lids = emap[ids].contiguous()
        pos, cnt = _routes(lids)
        holder = types.SimpleNamespace(_expert_map=emap)
        for split in (False, True):
            if split and not _route_split_ok:
                continue
            try:
                for raw in (ids, ids.long()):
                    fl, fp, fc, fz = _routes_fused(holder, raw, T, split=split)
                    if not (
                        torch.equal(fl, lids)
                        and torch.equal(fp, pos)
                        and torch.equal(fc, cnt)
                        and not bool(fz.any())
                    ):
                        raise RuntimeError(
                            f"Muse Spark sm90 MoE self-test: fused routes differ at T={T} ({raw.dtype}, split={split})"
                        )
                fl, fp, fc, fz = _routes_fused(
                    types.SimpleNamespace(_expert_map=None), lids, T, split=split
                )
                if not (
                    torch.equal(fl, lids) and torch.equal(fp, pos) and torch.equal(fc, cnt)
                ):
                    raise RuntimeError(
                        f"Muse Spark sm90 MoE self-test: fused routes (no map) differ at T={T} (split={split})"
                    )
            except Exception as exc:
                if not split:
                    raise
                _disable_route_split(exc)
        ref_cnt = torch.bincount(lids[lids >= 0].long(), minlength=E).to(torch.int32)
        if not torch.equal(cnt, ref_cnt):
            raise RuntimeError(
                f"Muse Spark sm90 MoE self-test: route counts differ at T={T}"
            )
        out = _forward_pairs(st, x, lids, pos, cnt)
        y, rrow = out["y"], out["rrow"]
        if T <= ROUTE_FOLD_T:
            for holder2, raw in (
                (holder, ids),
                (types.SimpleNamespace(_expert_map=None), lids),
            ):
                fo = _forward_ids(st, x, holder2, raw)
                sel2 = rrow >= 0
                if not (
                    torch.equal(fo["rrow"], rrow)
                    and torch.equal(fo["y"][rrow[sel2].long()], y[rrow[sel2].long()])
                ):
                    raise RuntimeError(
                        f"Muse Spark sm90 MoE self-test: folded routing differs at T={T}"
                    )
        nw = (0.1 * torch.randn((H,), generator=g, device=dev)).to(torch.bfloat16)
        xs = x * 3.0
        ref_n = torch.nn.functional.rms_norm(xs, (H,), (nw.float() + 1.0), 1e-5).to(
            torch.bfloat16
        )
        ya = _forward_pairs(st, ref_n, lids, pos, cnt)
        yb = _forward_pairs(
            dict(st, g_pre_expert_norm=nw), xs.contiguous(), lids, pos, cnt
        )
        sel = ya["rrow"][ya["rrow"] >= 0].long()
        nerr = float(
            (yb["y"][sel].float() - ya["y"][sel].float()).norm()
            / ya["y"][sel].float().norm().clamp(min=1e-20)
        )
        if not (torch.equal(ya["rrow"], yb["rrow"]) and nerr < 1e-2):
            raise RuntimeError(
                f"Muse Spark sm90 MoE self-test: fused pre-expert norm differs at T={T}: {nerr:.3e}"
            )
        worst = 0.0
        for e in torch.unique(lids[lids >= 0]).tolist()[:4]:
            tok, slot = (lids == e).nonzero(as_tuple=True)
            hh = x[tok].float() @ _deq(w13[e], w13_sf[e], float(gs[e])).T
            a = (
                (torch.nn.functional.silu(hh[:, :I]) * hh[:, I:])
                .to(torch.bfloat16)
                .float()
            )
            ref = a @ _deq(w2[e], w2_sf[e], float(gs[e])).T
            got = y[rrow[tok, slot].long()].float()
            worst = max(worst, float((got - ref).norm() / ref.norm().clamp(min=1e-20)))
        if not worst < SELFTEST_TOL:
            raise RuntimeError(
                f"Muse Spark sm90 MoE self-test failed at T={T}: rel err {worst:.3e}"
            )
        scores = torch.rand((T, TOPK), generator=g, device=dev)
        mine = _combine(y, rrow, scores, pw, 1e-8, True, torch.bfloat16)
        pairs = y[rrow.clamp(min=0).long()].contiguous()
        stock = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
        _post_expert_norm_weighted_sum_kernel[(T,)](
            pairs,
            pw,
            scores.contiguous(),
            stock,
            lids,
            TOPK=TOPK,
            H=H,
            eps=1e-8,
            APPLY_NORM=True,
            HAS_WEIGHT=True,
            WEIGHT_FIRST=True,
            HAS_IDS=True,
            ROUND_PRODUCT=False,
            BLOCK_H=H,
            num_warps=8,
            num_stages=2,
        )
        if not torch.equal(mine, stock):
            raise RuntimeError(
                f"Muse Spark sm90 MoE self-test: combine differs from stock's fused finalize at T={T}"
            )
        logger.info("Muse Spark sm90 MoE: self-test T=%d ok (rel err %.2e)", T, worst)
    if _route_split_ok:
        try:
            _selftest_split_routes(dev, g)
        except Exception as exc:
            _disable_route_split(exc)


def setup() -> None:
    global _ready
    if not _device_ok():
        raise RuntimeError("the Muse Spark sm90 MoE kernel needs an sm_90 GPU")
    _selftest()
    _ready = True
