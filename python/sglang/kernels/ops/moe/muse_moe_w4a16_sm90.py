"""Persistent SM90a TMA-ring NVFP4 W4A16 MoE (all M >= 1) + lossless in-place weight repack."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextlib
import functools
import logging
import os
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

H_MOE = 4096
I_MOE = 4096
TOPK = 8
NLOCAL = 32
TMA_MOE_MAX_M = 1536
TMA_MOE_LARGE_MAX_M = 16384
_LARGE_M_CFG = (8, 8, 1, 3, 0)
_L256_CFG = (5, 3)
L256_MIN_M = 4096
_STATIC_WS_MAX_M = 256
_CTR_WORDS = 49152
_SMEM_MAX = 232448

_POS = (
    ((15, 8, 7, 6), (31, 24, 23, 22)),
    ((11, 4, 3, 2), (27, 20, 19, 18)),
    ((5, 30, 29, 28), (21, 14, 13, 12)),
    ((9, 26, 1, 0), (25, 10, 17, 16)),
)

_BUCKETS = (
    (16, (4, 1, 1)),
    (32, (8, 4, 2)),
    (128, (8, 4, 1)),
    (248, (8, 8, 1)),
    (512, (8, 4, 1)),
    (TMA_MOE_MAX_M, (8, 8, 1)),
)


def _stage_bytes(rw: int, nt: int) -> int:
    kw = 8 // rw
    rgs = 2 * rw
    wb, sb = rgs * 2048 * kw, rgs * 256 * kw
    xb = 8 * nt * (256 * kw * 2 + 16)
    if rw == 8 and nt >= 8:
        return (wb + sb + max(xb, 8 * nt * 512) + 1023) // 1024 * 1024
    return (wb + sb + xb + 127) // 128 * 128


def _smem_bytes(rw: int, nt: int, ns: int, mw: int) -> int:
    kw = 8 // rw
    t = 8 * nt
    maxp = mw * 32 * 8
    maxt = 32 + maxp // t
    route = (32 * mw * 8 + maxt * 16 + maxp * 3 + 127) // 128 * 128
    red = (kw - 1) * rw * 1024 * nt
    return (
        (1152 + route + (2 * red + 127) // 128 * 128 + 1023) // 1024 * 1024
        + ns * _stage_bytes(rw, nt)
    )


def _mw(m: int) -> int:
    if m <= 32:
        return 1
    if m <= 128:
        return 4
    if m <= 256:
        return 8
    return 48


def _kernel_cfg(m: int) -> tuple[int, int, int, int, int]:
    rw, nt, ks2 = 8, 8, 1
    for bound, cfg in _BUCKETS:
        if m <= bound:
            rw, nt, ks2 = cfg
            break
    mw = _mw(m)
    ns = 4
    while ns > 2 and _smem_bytes(rw, nt, ns, mw) > _SMEM_MAX:
        ns -= 1
    return rw, nt, ks2, ns, mw


def _cfg_name(cfg: tuple[int, int, int, int, int]) -> str:
    return "run_" + "_".join(str(x) for x in cfg)


def _all_cfgs() -> list[tuple[int, int, int, int, int]]:
    probes = (8, 32, 128, 248, 256, 512, TMA_MOE_MAX_M)
    return sorted({_kernel_cfg(m) for m in probes} | {_LARGE_M_CFG})


@functools.lru_cache(maxsize=None)
def _jit_cfg_mod(cfg: tuple[int, int, int, int, int]) -> Module:
    name = _cfg_name(cfg)
    cls = f"sglang::muse_moe_w4a16::MuseMoeW4A16Launcher<{cfg[0]}, {cfg[1]}, {cfg[2]}, {cfg[3]}, {cfg[4]}>"
    wrappers = (
        [(name, f"{cls}::run_large_m")]
        if cfg[4] == 0
        else [(name, f"{cls}::run"), (f"{name}_push_ar", f"{cls}::run_push_ar"),
              (f"{name}_dr", f"{cls}::run_dr"), (f"{name}_push_ar_dr", f"{cls}::run_push_ar_dr")]
    )
    return load_jit(
        f"muse_moe_w4a16_{name}",
        cuda_files=["gemm/marlin_moe/muse_moe_w4a16_sm90.cuh"],
        cuda_wrappers=wrappers,
        extra_cuda_cflags=["-O3", "--ftz=false"],
    )


@functools.lru_cache(maxsize=None)
def _jit_l256_mod() -> Module:
    cls = f"sglang::muse_moe_w4a16::MuseMoeL256Launcher<{_L256_CFG[0]}, {_L256_CFG[1]}>"
    return load_jit(
        "muse_moe_l256_" + "_".join(str(x) for x in _L256_CFG),
        cuda_files=["gemm/marlin_moe/muse_moe_w4a16_sm90.cuh"],
        cuda_wrappers=[("run", f"{cls}::run"),
                       ("hot_prepare", "sglang::muse_moe_w4a16::MuseMoeHotDyn::prepare"), ("run_fc", f"{cls}::run_fc")],
        extra_cuda_cflags=["-O3", "--ftz=false"],
    )


@cache_once
def muse_moe_w4a16_available() -> bool:
    try:
        cfgs = _all_cfgs()
        with ThreadPoolExecutor(max_workers=len(cfgs) + 1) as pool:
            jobs = [pool.submit(_jit_cfg_mod, c) for c in cfgs] + [pool.submit(_jit_l256_mod)]
            for j in jobs:
                j.result()
        return True
    except Exception as exc:
        logger.warning("SM90 persistent TMA-ring MoE unavailable: %s", exc)
        return False


def gate_up_interleave_rows(device: torch.device) -> torch.Tensor:
    j = torch.arange(512, device=device).view(512, 1)
    r = torch.arange(16, device=device).view(1, 16)
    return torch.where(r < 8, 8 * j + r, 4096 + 8 * j + (r - 8)).flatten()


def repack_nvfp4_expert(
    packed: torch.Tensor, sf: torch.Tensor, rows: Optional[torch.Tensor] = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Losslessly permute one expert's [R, 2048] E2M1 codes & [R, 256] E4M3 scales."""
    num_rows = packed.shape[0]
    codes = torch.stack((packed & 15, packed >> 4), -1).reshape(num_rows, 4096)
    sb = sf.view(torch.uint8)
    codes = codes.masked_fill((sb == 0).repeat_interleave(16, dim=1), 0)
    if rows is not None:
        codes, sb = codes[rows], sb[rows]
    c = codes.view(num_rows // 16, 2, 8, 16, 4, 4, 4, 2, 2).permute(
        3, 0, 4, 2, 5, 6, 7, 1, 8
    )
    c = c.reshape(-1, 8).to(torch.int64)
    q = torch.zeros(c.shape[0], dtype=torch.int64, device=c.device)
    for v in range(8):
        o, h = v // 2, v % 2
        sgn, m2, m1, m0 = _POS[o][h]
        cv = c[:, v]
        q |= ((cv >> 3) & 1) << sgn
        q |= ((cv >> 2) & 1) << m2
        q |= ((cv >> 1) & 1) << m1
        q |= (cv & 1) << m0
    words = q.view(torch.int32).view(-1, 2)[:, 0].contiguous()
    s = (
        sb.reshape(num_rows // 16, 2, 8, 16, 4, 4)
        .permute(3, 0, 2, 5, 4, 1)
        .contiguous()
        .flatten()
    )
    return words, s


def repack_nvfp4_layer_in_place(layer) -> None:
    """Repack w13 & w2 weights/scales in place one expert at a time (+0 B VRAM)."""
    w13 = layer.w13_weight
    s13 = layer.w13_weight_scale
    w2 = layer.w2_weight
    s2 = layer.w2_weight_scale
    dev = w13.device
    n_exp = w13.shape[0]
    rows13 = gate_up_interleave_rows(dev)
    for e in range(n_exp):
        w13_e, s13_e = repack_nvfp4_expert(w13[e], s13[e], rows13)
        w13[e].view(torch.uint8).copy_(
            w13_e.view(torch.uint8).view_as(w13[e].view(torch.uint8))
        )
        s13[e].view(torch.uint8).copy_(s13_e.view_as(s13[e].view(torch.uint8)))
        w2_e, s2_e = repack_nvfp4_expert(w2[e], s2[e], None)
        w2[e].view(torch.uint8).copy_(
            w2_e.view(torch.uint8).view_as(w2[e].view(torch.uint8))
        )
        s2[e].view(torch.uint8).copy_(s2_e.view_as(s2[e].view(torch.uint8)))

    gs13 = layer.w13_weight_scale_2.float()
    if gs13.ndim == 2 and gs13.shape[1] >= 2:
        layer._sm90_gs13_gate = gs13[:, 0].contiguous()
        layer._sm90_gs13_up = gs13[:, 1].contiguous()
    else:
        flat_gs = gs13.reshape(-1).contiguous()
        layer._sm90_gs13_gate = flat_gs
        layer._sm90_gs13_up = flat_gs
    layer._sm90_gs2 = layer.w2_weight_scale_2.float().reshape(-1).contiguous()
    layer._sm90_repacked = True


_workspaces: dict[int, dict] = {}
def get_tma_moe_workspace(device: torch.device) -> dict:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ws = _workspaces.get(idx)
    if ws is None:
        pmax_s = _STATIC_WS_MAX_M * TOPK
        max_inter = max(64 * 16 * 64 * 528 // 2, 48 * 8 * 8 * 1040 // 2)
        ws = {
            "sms": torch.cuda.get_device_properties(idx).multi_processor_count,
            "ctr": torch.zeros(_CTR_WORDS, dtype=torch.int32, device=device),
            "inter": torch.empty(max_inter, dtype=torch.bfloat16, device=device),
            "xs": torch.empty(max_inter, dtype=torch.bfloat16, device=device),
            "ypart": torch.empty((4, pmax_s * H_MOE), dtype=torch.float32, device=device),
            "ssq": torch.empty(16 * TOPK * 64, dtype=torch.float32, device=device),
        }
        _workspaces[idx] = ws
    return ws


def _run_tma_slice(
    x: torch.Tensor,
    lids: torch.Tensor,
    tw: torch.Tensor,
    w13_weight: torch.Tensor,
    w13_weight_scale: torch.Tensor,
    gs13_gate: torch.Tensor,
    gs13_up: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_weight_scale: torch.Tensor,
    gs2: torch.Tensor,
    nw1_fp32: torch.Tensor,
    eps: float,
    out: torch.Tensor,
    push_ar_comm=None,
    dr: Optional[dict] = None,
) -> None:
    m = x.shape[0]
    ws = get_tma_moe_workspace(x.device)
    kc = _kernel_cfg(m)
    rw, nt, ks2, _, _ = kc
    pmax = m * TOPK
    if m <= _STATIC_WS_MAX_M:
        inter = ws["inter"]
        xs = ws["xs"] if nt >= 4 else inter
        ypart = ws["ypart"]
    else:
        kw = 8 // rw
        t = 8 * nt
        xp = 256 * kw * 2 + 16
        tiles_max = NLOCAL + (pmax + t - 1) // t
        inter = torch.empty(
            tiles_max * (16 // kw) * t * xp // 2, dtype=torch.bfloat16, device=x.device
        )
        xs = torch.empty_like(inter) if nt >= 4 else inter
        ypart = torch.empty(
            (max(ks2, 4 if rw == 8 else ks2), pmax, H_MOE),
            dtype=torch.float32,
            device=x.device,
        )
    mod = _jit_cfg_mod(kc)
    name = _cfg_name(kc)
    if dr is not None:
        args = (x, lids, tw, w13_weight, w13_weight_scale, gs13_gate, gs13_up, w2_weight, w2_weight_scale, gs2, nw1_fp32,
                inter, ypart, out, ws["ctr"], xs, ws["ssq"], float(eps), int(ws["sms"]), dr["gids"], dr["table"],
                dr["w13"], dr["s13"], dr["w2"], dr["s2"], dr["gs"], int(dr["rank"]))
        if push_ar_comm is not None:
            getattr(mod, f"{name}_push_ar_dr")(push_ar_comm.obj, *args)
        else:
            getattr(mod, f"{name}_dr")(*args)
        return
    if push_ar_comm is not None:
        getattr(mod, f"{name}_push_ar")(
            push_ar_comm.obj,
            x,
            lids,
            tw,
            w13_weight,
            w13_weight_scale,
            gs13_gate,
            gs13_up,
            w2_weight,
            w2_weight_scale,
            gs2,
            nw1_fp32,
            inter,
            ypart,
            out,
            ws["ctr"],
            xs,
            ws["ssq"],
            float(eps),
            int(ws["sms"]),
        )
        return
    getattr(mod, name)(
        x,
        lids,
        tw,
        w13_weight,
        w13_weight_scale,
        gs13_gate,
        gs13_up,
        w2_weight,
        w2_weight_scale,
        gs2,
        nw1_fp32,
        inter,
        ypart,
        out,
        ws["ctr"],
        xs,
        ws["ssq"],
        float(eps),
        int(ws["sms"]),
    )


def _run_tma_large_m_slice(
    x: torch.Tensor,
    lids: torch.Tensor,
    tw: torch.Tensor,
    w13_weight: torch.Tensor,
    w13_weight_scale: torch.Tensor,
    gs13_gate: torch.Tensor,
    gs13_up: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_weight_scale: torch.Tensor,
    gs2: torch.Tensor,
    nw1_fp32: torch.Tensor,
    eps: float,
    out: torch.Tensor,
    copy_weights: Optional[dict] = None,
    fc: Optional[dict] = None,
) -> None:
    m = lids.shape[0]
    ws = get_tma_moe_workspace(lids.device)
    pmax = m * TOPK
    l256 = fc is not None or m >= int(os.environ.get("SGLANG_MUSE_MOE_L256_MIN_M", str(L256_MIN_M)))
    ne = NLOCAL + (copy_weights["w13_weight"].shape[0] if copy_weights is not None else 0)
    if ne > NLOCAL and not l256:
        raise ValueError("hot-expert copies need the L256 path (one slice of at least L256_MIN_M tokens)")
    if l256:
        tiles_max = ne + (pmax + 255) // 256
        inter_elems = tiles_max * 64 * 256 * 64
    else:
        tiles_max = NLOCAL + (pmax + 63) // 64
        inter_elems = tiles_max * 16 * 64 * 264
    dev = lids.device
    inter = torch.empty(inter_elems, dtype=torch.bfloat16, device=dev)
    xs = torch.empty(inter_elems, dtype=torch.bfloat16, device=dev)
    y_bf16 = torch.empty((pmax, H_MOE), dtype=torch.bfloat16, device=dev)
    tmp_tok = torch.empty((ne * m,), dtype=torch.uint16, device=dev)
    pair_tok = torch.empty((pmax,), dtype=torch.uint16, device=dev)
    pair_idx = torch.empty((pmax,), dtype=torch.int32, device=dev)
    tiles = torch.empty((tiles_max, 4), dtype=torch.int32, device=dev)
    meta = torch.empty((256,), dtype=torch.int32, device=dev)
    num_sms = int(ws["sms"])
    if l256:
        c = copy_weights or dict(w13_weight=w13_weight, w13_weight_scale=w13_weight_scale, gs13_gate=gs13_gate, gs13_up=gs13_up,
                                 w2_weight=w2_weight, w2_weight_scale=w2_weight_scale, gs2=gs2)
        a = (lids, tw, w13_weight, w13_weight_scale, gs13_gate, gs13_up, w2_weight, w2_weight_scale, gs2, nw1_fp32,
             c["w13_weight"], c["w13_weight_scale"], c["gs13_gate"], c["gs13_up"], c["w2_weight"], c["w2_weight_scale"], c["gs2"], ne,
             inter, y_bf16, out, ws["ctr"], xs, tmp_tok, pair_tok, pair_idx, tiles, meta, float(eps), num_sms)
        if fc is None:
            _jit_l256_mod().run(x, *a)
        else:
            _jit_l256_mod().run_fc(m, *a, fc["ptrs"], fc["state"], fc["slots"], fc["flags"], fc["epochs"], int(fc["rows"]), int(fc["phase"]))
        return
    mod = _jit_cfg_mod(_LARGE_M_CFG)
    getattr(mod, _cfg_name(_LARGE_M_CFG))(
        x,
        lids,
        tw,
        w13_weight,
        w13_weight_scale,
        gs13_gate,
        gs13_up,
        w2_weight,
        w2_weight_scale,
        gs2,
        nw1_fp32,
        inter,
        y_bf16,
        out,
        ws["ctr"],
        xs,
        tmp_tok,
        pair_tok,
        pair_idx,
        tiles,
        meta,
        float(eps),
        num_sms,
    )


def muse_moe_hot_prepare(ids: torch.Tensor, rank: int, state: dict) -> torch.Tensor:
    """Dynamic hot-expert copies for one MoE call: count this call's routes, plan the copies (same plan on every rank),
    pull this rank's copies from the owners over NVLink, and return this rank's local ids (own 0..31, copies 32..)."""
    ids = ids.to(torch.int32).contiguous()
    lids = torch.empty_like(ids)
    ws = get_tma_moe_workspace(ids.device)
    c = state["copy"]
    _jit_l256_mod().hot_prepare(
        ids, int(rank), int(state["k"]), state["counts"], state["gs_all"], state["frac"], state["slot"], state["fetch"],
        state["gsc"], state["cached"], state["peers"], c["w13_weight"], c["w13_weight_scale"], c["w2_weight"], c["w2_weight_scale"], lids,
        int(ws["sms"]),
        2,  # planner mode: balance each rank's summed tile cost under the even tile split (l2_tcost)
    )
    return lids


def muse_moe_l256_fc(m: int, local_ids: torch.Tensor, topk_scores: torch.Tensor, w13_weight, w13_weight_scale, gs13_gate,
                     gs13_up, w2_weight, w2_weight_scale, gs2, nw1_fp32, eps: float, copy_weights: dict, fc: dict,
                     phase: int = 3) -> torch.Tensor:
    """SP prefill MoE, one L256 slice, fused collectives (see Params): returns this rank's [rows, 4096] shard."""
    out = torch.empty((fc["rows"], H_MOE), dtype=torch.bfloat16, device=local_ids.device)
    _run_tma_large_m_slice(None, local_ids.to(torch.int32).contiguous()[:m], topk_scores.to(torch.float32).contiguous(), w13_weight,
                           w13_weight_scale, gs13_gate, gs13_up, w2_weight, w2_weight_scale, gs2, nw1_fp32, eps, out, copy_weights,
                           dict(fc, phase=phase | fc["own"]))
    return out


def muse_moe_w4a16_copies_ok(m: int) -> bool:
    """Shapes that run as one L256 slice, the only path that takes hot-expert copies."""
    return int(os.environ.get("SGLANG_MUSE_MOE_L256_MIN_M", str(L256_MIN_M))) <= m <= int(
        os.environ.get("SGLANG_MUSE_TMA_LARGE_MAX_M", str(TMA_MOE_LARGE_MAX_M))
    )


def muse_moe_w4a16_forward(
    *,
    hidden_states: torch.Tensor,
    local_topk_ids: torch.Tensor,
    topk_scores: torch.Tensor,
    w13_weight: torch.Tensor,
    w13_weight_scale: torch.Tensor,
    gs13_gate: torch.Tensor,
    gs13_up: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_weight_scale: torch.Tensor,
    gs2: torch.Tensor,
    nw1_fp32: torch.Tensor,
    eps: float = 1e-8,
    push_ar_comm=None,
    out: Optional[torch.Tensor] = None,
    copy_weights: Optional[dict] = None,
    decode_replicas: Optional[dict] = None,
) -> torch.Tensor:
    """copy_weights (hot-expert copies): dict of w13_weight / w13_weight_scale / gs13_gate / gs13_up / w2_weight /
    w2_weight_scale / gs2 for K copied experts in the repacked layout, addressed by local ids 32..32+K-1 in
    local_topk_ids. Only for shapes where muse_moe_w4a16_copies_ok(m)."""
    x = hidden_states.contiguous()
    m = x.shape[0]
    if out is None or not out.is_contiguous():
        out = torch.empty((m, H_MOE), dtype=torch.bfloat16, device=x.device)
    if m == 0:
        return out
    if copy_weights is not None:
        if not muse_moe_w4a16_copies_ok(m):
            raise ValueError(f"hot-expert copies need one L256 slice, got M={m}")
        lids = local_topk_ids.to(torch.int32).contiguous()
        tw = topk_scores.to(torch.float32).contiguous()
        _run_tma_large_m_slice(
            x, lids, tw, w13_weight, w13_weight_scale, gs13_gate, gs13_up, w2_weight, w2_weight_scale, gs2,
            nw1_fp32, eps, out, copy_weights=copy_weights,
        )
        return out
    lids = local_topk_ids.to(torch.int32).contiguous()
    tw = topk_scores.to(torch.float32).contiguous()
    if m <= TMA_MOE_MAX_M:
        _run_tma_slice(
            x,
            lids,
            tw,
            w13_weight,
            w13_weight_scale,
            gs13_gate,
            gs13_up,
            w2_weight,
            w2_weight_scale,
            gs2,
            nw1_fp32,
            eps,
            out,
            push_ar_comm=push_ar_comm if m <= _STATIC_WS_MAX_M else None,
            dr=decode_replicas,
        )
        return out
    large_cap = int(os.environ.get("SGLANG_MUSE_TMA_LARGE_MAX_M", str(TMA_MOE_LARGE_MAX_M)))
    if large_cap > TMA_MOE_MAX_M:
        for s in range(0, m, large_cap):
            e = min(s + large_cap, m)
            if e - s <= TMA_MOE_MAX_M:
                _run_tma_slice(
                    x[s:e],
                    lids[s:e],
                    tw[s:e],
                    w13_weight,
                    w13_weight_scale,
                    gs13_gate,
                    gs13_up,
                    w2_weight,
                    w2_weight_scale,
                    gs2,
                    nw1_fp32,
                    eps,
                    out[s:e],
                )
            else:
                _run_tma_large_m_slice(
                    x[s:e],
                    lids[s:e],
                    tw[s:e],
                    w13_weight,
                    w13_weight_scale,
                    gs13_gate,
                    gs13_up,
                    w2_weight,
                    w2_weight_scale,
                    gs2,
                    nw1_fp32,
                    eps,
                    out[s:e],
                )
        return out
    for s in range(0, m, TMA_MOE_MAX_M):
        e = min(s + TMA_MOE_MAX_M, m)
        _run_tma_slice(
            x[s:e],
            lids[s:e],
            tw[s:e],
            w13_weight,
            w13_weight_scale,
            gs13_gate,
            gs13_up,
            w2_weight,
            w2_weight_scale,
            gs2,
            nw1_fp32,
            eps,
            out[s:e],
        )
    return out
