# SPDX-License-Identifier: Apache-2.0
# 2026 Tyler Corbett

"""Fused NVFP4 expert GEMMs for prefill sizes on the stage-block layout.

Same contract as stock `_marlin_expert_outputs`: per-route expert outputs
[M, top_k, 4096] (rows of nonlocal routes unspecified) and the local ids for
stock's finalize. Reads the okc_moe_repack.py stage blocks, the layout the
decode kernel reads. Two kernel launches per call; see okc_moe_prefill_rp.cuh.
No host syncs: the route plan (stable sort by local expert, per-expert ends)
stays on the device and the kernels size their tile lists from it.
"""
from __future__ import annotations

import os
from functools import lru_cache
from types import SimpleNamespace

import torch

_E = 32
_WS: dict = {}


@lru_cache(None)
def _module():
    from sglang.kernels.jit.utils import load_jit

    pad = int(os.environ.get("OKC_PF_PAD", "0"))  # diagnostic builds only
    dbg = int(os.environ.get("OKC_PF_DBG", "0"))
    kb = int(os.environ.get("OKC_PF_KB", "8"))
    sw = int(os.environ.get("OKC_PF_SW", "1"))
    tn = int(os.environ.get("OKC_PF_TN", "1"))  # wide tiles: wgmma N fitted to the tile's routes
    epv = int(os.environ.get("OKC_PF_EPV", "1"))  # wide epilogue: staged 16 B stores
    sym = int(os.environ.get("OKC_PF_SYM", "0"))  # wide phase-1 epilogue split over both warpgroups
    evf = int(os.environ.get("OKC_PF_EVF", "0"))  # weight stage copies as L2 evict_first
    return load_jit(
        "okc_moe_prefill_rp" + (f"_pad{pad}" if pad else "") + (f"_dbg{dbg}" if dbg else "") + (f"_kb{kb}" if kb != 8 else "") + ("_sw0" if not sw else "") + ("_tn0" if not tn else "") + ("_epv0" if not epv else "") + ("_sym" if sym else "") + ("_evf" if evf else ""),
        cuda_files=["gemm/okc_moe_prefill_rp/okc_moe_prefill_rp.cuh"],
        cuda_wrappers=[("run", "OkcMoePrefillRp::run"), ("gather", "OkcMoePrefillRp::gather"), ("plan", "OkcMoePrefillRp::plan")],
        extra_cuda_cflags=["-O3", "-lineinfo", f"-DOKC_PF_PAD={pad}", f"-DOKC_PF_DBG={dbg}", f"-DOKC_PF_KB={kb}", f"-DOKC_PF_SW={sw}", f"-DOKC_PF_TN={tn}", f"-DOKC_PF_EPV={epv}", f"-DOKC_PF_SYM={sym}", f"-DOKC_PF_EVF={evf}"],
    )


def _workspace(device: torch.device) -> SimpleNamespace:
    key = (device.type, device.index)
    ws = _WS.get(key)
    if ws is None:
        ws = SimpleNamespace(
            ctl=torch.zeros((64,), dtype=torch.int32, device=device),
            bounds=torch.arange(1, _E + 1, dtype=torch.int32, device=device),
            sms=torch.cuda.get_device_properties(device).multi_processor_count,
        )
        _WS[key] = ws
    return ws


# Wide tiles fit wgmma N to their used routes below this many tokens (bitwise equal either way).
_FIT_MAX_M = int(os.environ.get("OKC_PF_FIT_MAX", "12288"))
# Route plan on the device (two launches) instead of torch.where + stable sort + searchsorted; same order and offs.
_PLAN = os.environ.get("OKC_PF_PLAN", "1") == "1"


def route_plan(local: torch.Tensor, ws: SimpleNamespace, device_plan: bool | None = None):
    """order (int32, stable by local expert, other routes last) and offs[e] (end of expert e)."""
    flat = local.view(-1)
    if device_plan is None:
        device_plan = _PLAN
    if device_plan and flat.numel() > 0:
        chunks = (flat.numel() + 2047) // 2048
        counts = torch.empty((chunks * (_E + 1),), dtype=torch.int32, device=flat.device)
        order = torch.empty((flat.numel(),), dtype=torch.int32, device=flat.device)
        offs = torch.empty((_E,), dtype=torch.int32, device=flat.device)
        _module().plan(flat, counts, order, offs)
        return order, offs
    keys = torch.where(flat < 0, _E, flat)
    sorted_keys, order = torch.sort(keys, stable=True)
    order = order.to(torch.int32)
    offs = torch.searchsorted(sorted_keys, ws.bounds, out_int32=True)
    return order, offs


def okc_prefill_rp_expert_outputs(layer, hidden_states, topk_scores, topk_ids, w13_rp, w2_rp,
                                  nt: int = 8, mode: int = 0, grid=None):
    del topk_scores
    x = hidden_states.contiguous()
    m = x.shape[0]
    topk = topk_ids.shape[1]
    local = topk_ids.to(torch.int32)
    if layer._expert_map is not None:
        from sglang.srt.layers.moe.token_dispatcher.standard import _map_topk_ids_to_local_experts

        local = _map_topk_ids_to_local_experts(local, layer._expert_map)
    local = local.contiguous()
    ws = _workspace(x.device)
    order, offs = route_plan(local, ws)
    rows = m * topk
    out = torch.empty((rows, 4096), dtype=torch.bfloat16, device=x.device)
    xs = out  # gathered rows live in the output buffer until phase 2 writes it
    z = torch.empty((rows, 4096), dtype=torch.bfloat16, device=x.device)
    g = grid or ws.sms
    if nt == 16 and m < _FIT_MAX_M:
        mode |= 256  # fit wgmma N to each tile's routes: 15-17% faster at 1,792-3,012 rows, 1% slower at 16,384
    mod = _module()
    mod.gather(x, order, offs, xs)
    mod.run(w13_rp, layer.w13_weight_scale_2, xs, order, offs, z, ws.ctl, 1, nt, g, mode)
    mod.run(w2_rp, layer.w2_weight_scale_2, z, order, offs, out, ws.ctl, 2, nt, g, mode)
    return out.view(m, topk, 4096), local
