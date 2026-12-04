"""Prefill routed experts on the public kernel's WGS weight copy (csrc/muse_spark/moe_nvfp4_sm90_prefill.cuh), team paldee.

From ``muse_spark_moe_sm90.set_wgs_min_tokens`` tokens, ``muse_spark_moe_sm90.moe_forward`` runs two persistent wgmma grouped GEMMs over the SAME WGS
tiles the public decode kernel reads (no second layout, no extra weights). The GEMMs are our prefill kernel
(csrc/muse_spark/moe_nvfp4_sm90_gemm.cuh: routed experts 1.2-2.1x faster than Marlin at 753 - 16384 tokens on H200), instantiated for the WGS byte layout (index algebra in moe_nvfp4_sm90_layout.cuh).

Pipeline (capture-safe: static shapes, no host sync, static scratch; only the align buffers come from torch.empty, as in
SGLang's own wrapper):

    local_ids = global id - local_start, -1 outside [0, 32)                    (elementwise)
    sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, bs, 256, ignore_invalid_expert=True)
    xp    = x with KPERM3 applied per 256 columns (the WGS copy's K order)     (xperm)
    inter = SwiGLU(xp @ W13[e]^T)  per route                                   (GEMM1, fused epilogue)
    y     = inter @ W2[e]^T        per route                                   (GEMM2)
    out   = fused_post_expert_norm_weighted_sum(y, tw, ...)                    (SGLang's kernel, unchanged)

Token counts above ``Workspace.max_tokens`` run in chunks of that size: the scratch is 128 KiB per token (inter + y, BF16,
indexed by route id, 8 routes per token) plus 8 KiB per token for xp, about 1.1 GiB at the default cap of 8192.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Dict, NamedTuple, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HIDDEN = 4096
LOCAL_EXPERTS = 32
TOP_K = 8
RG_BYTES = 64 * 2304  # one 64-row group of 2304 B rows (2048 B E2M1 codes + 256 B E4M3 scales)
# The align kernel's bucket count: the global expert count, with local ids 0..31 and -1 for other ranks' experts.
ALIGN_EXPERTS = 256
# 64-token tiles win below about 1.5k tokens and 128-token tiles above (measured on H200 between 753 and 16384 tokens).
SMALL_CFG = (64, 1101)  # MT 2 (256 weight rows per CTA), 64-token tiles
LARGE_CFG = (128, 1001)  # MT 1 (128 weight rows per CTA), 128-token tiles
SWITCH_TOKENS = 1506
DEFAULT_MAX_TOKENS = 8192


@cache_once
def _wgs_module() -> Module:
    return load_jit(
        "muse_spark_moe_sm90_prefill",
        # all three listed so that the build cache key covers every header the module compiles
        cuda_files=["muse_spark/moe_nvfp4_sm90_layout.cuh", "muse_spark/moe_nvfp4_sm90_gemm.cuh", "muse_spark/moe_nvfp4_sm90_prefill.cuh"],
        cuda_wrappers=[("gemm", "MuseSparkMoePrefillWgs::gemm"), ("init", "MuseSparkMoePrefillWgs::init"), ("xperm", "MuseSparkMoePrefillX::xperm")],
    )


def build_wgs_module() -> None:
    """Compile, load and set the shared-memory attributes of every instantiation, before any capture."""
    _wgs_module().init()


def prefill_cfg(tokens: int) -> Tuple[int, int]:
    """(token tile, which) for the first GEMM; the second uses which + 1."""
    return SMALL_CFG if tokens <= SWITCH_TOKENS else LARGE_CFG


# ----------------------------------------------------------------------------- scratch


class Weights(NamedTuple):
    wq13: torch.Tensor  # uint8 [32, 128, RG_BYTES]: gate / up
    wq2: torch.Tensor  # uint8 [32, 64, RG_BYTES]: down
    gs13: torch.Tensor  # FP32 [32] global scales
    gs2: torch.Tensor  # FP32 [32]


class Workspace(NamedTuple):
    inter: torch.Tensor  # BF16 [8 * max_tokens, 4096], SwiGLU output, indexed by route id
    y: torch.Tensor  # BF16 [8 * max_tokens, 4096], down projection output, indexed by route id
    err: torch.Tensor  # int32 [4]; err[0] counts CTAs that gave up on a wait (the kernel only adds to it; their tiles are NaN)
    grid: int  # CTAs: one per SM
    max_tokens: int


_workspaces: Dict[torch.device, Workspace] = {}
_ws_lock = threading.Lock()
_xperm: Dict[torch.device, torch.Tensor] = {}  # BF16 [max_tokens, 4096], x in KPERM3 column order


def workspace(device: torch.device, max_tokens: Optional[int] = None) -> Workspace:
    """Static scratch, one set per device. Every layer and every graph reuses it: all launches run in stream order and
    nothing is read after the next layer starts. Allocate outside graph capture (the glue does, before capture)."""
    ws = _workspaces.get(device)
    if ws is None:
        assert not torch.cuda.is_current_stream_capturing(), "allocate the MoE prefill workspace before capture"
        with _ws_lock:
            ws = _workspaces.get(device)
            if ws is None:
                cap = max(1, int(max_tokens or DEFAULT_MAX_TOKENS))
                rows = TOP_K * cap
                ws = Workspace(
                    torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=device),
                    torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=device),
                    torch.zeros((4,), dtype=torch.int32, device=device),
                    torch.cuda.get_device_properties(device).multi_processor_count,
                    cap,
                )
                _workspaces[device] = ws
    return ws


def wgs_scratch(device: torch.device) -> torch.Tensor:
    """Static KPERM3 copy of x (8 KiB per token, 64 MiB at the default cap). Allocate before capture."""
    xp = _xperm.get(device)
    if xp is None:
        assert not torch.cuda.is_current_stream_capturing(), "allocate the WGS prefill scratch before capture"
        cap = workspace(device).max_tokens  # outside _ws_lock: workspace() takes it
        with _ws_lock:
            xp = _xperm.get(device)
            if xp is None:
                xp = torch.empty((cap, HIDDEN), dtype=torch.bfloat16, device=device)
                _xperm[device] = xp
    return xp


def scratch_bytes(device: torch.device) -> int:
    ws = _workspaces[device]
    xp = _xperm.get(device)
    return sum(t.numel() * t.element_size() for t in (ws.inter, ws.y, ws.err)) + (0 if xp is None else xp.numel() * 2)


def error_calls(device: torch.device) -> int:
    """Waits that hit the kernel's timeout since the last reset (host sync; diagnostics and the self-test)."""
    return int(_workspaces[device].err[0].item())


def reset_error_calls(device: torch.device) -> None:
    _workspaces[device].err.zero_()


def release_workspace(device: torch.device) -> int:
    """Free the static scratch and return the bytes released. For a failed load-time self-test: nothing may be left running
    that reads it. Not for use once a graph that captured the scratch exists."""
    with _ws_lock:
        ws = _workspaces.pop(device, None)
        _xperm.pop(device, None)  # sized from the workspace
    if ws is None:
        return 0
    n = sum(t.numel() * t.element_size() for t in (ws.inter, ws.y, ws.err))
    del ws
    return n


# ----------------------------------------------------------------------------- forward


def _align(local_ids: torch.Tensor, bs: int):
    # SGLang's own wrapper; imported lazily to keep this module free of srt imports at load time.
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size

    return moe_align_block_size(local_ids, bs, ALIGN_EXPERTS, ignore_invalid_expert=True)


def _forward_chunk(x, ids, tw, w, nw, ws: Workspace, *, local_start: int, eps: float) -> torch.Tensor:
    from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
        fused_post_expert_norm_weighted_sum,
    )

    n = x.shape[0]
    nroutes = TOP_K * n
    bs, which = prefill_cfg(n)
    local_ids = ids - local_start
    local_ids.masked_fill_((local_ids < 0) | (local_ids >= LOCAL_EXPERTS), -1)
    sorted_ids, block_experts, n_padded = _align(local_ids, bs)
    inter = ws.inter[:nroutes]
    y = ws.y[:nroutes]
    mod = _wgs_module()
    xp = _xperm[x.device][:n]
    mod.xperm(x, xp)
    x = xp
    mod.gemm(which, x, inter, w.wq13, w.gs13, sorted_ids, block_experts, n_padded, ws.err, nroutes, bs, ws.grid)
    mod.gemm(which + 1, inter, y, w.wq2, w.gs2, sorted_ids, block_experts, n_padded, ws.err, nroutes, bs, ws.grid)
    return fused_post_expert_norm_weighted_sum(
        y.view(n, TOP_K, HIDDEN),
        tw,
        norm_weight=nw,
        eps=eps,
        weight_first=True,
        slot_expert_ids=local_ids,
    )


def forward(
    x: torch.Tensor,
    ids: torch.Tensor,
    tw: torch.Tensor,
    w: Weights,
    pnw: torch.Tensor,
    *,
    local_start: int,
    eps: float,
    pnb: float = 0.0,
    chunk: Optional[int] = None,
) -> torch.Tensor:
    """Routed experts for ``m`` tokens (any size).

    x BF16 [m, 4096] (16 B aligned, contiguous), ids int32 [m, 8] GLOBAL expert ids, tw FP32 [m, 8], pnw BF16 [4096]
    effective post-norm weight (multiplied as pnb + pnw, SGLang passes pnb = 0). ``w``: the WGS copies viewed as
    [32, 128 | 64, RG_BYTES] (muse_spark_moe_sm90.wgs_view). Returns BF16 [m, 4096]; tokens without a local route get zeros (the finalize
    skips slots whose local id is -1). ``chunk`` caps the tokens per pass (tests). Needs ``build_wgs_module`` and
    ``wgs_scratch`` first."""
    m = x.shape[0]
    ws = workspace(x.device)
    cap = ws.max_tokens if chunk is None else max(1, min(int(chunk), ws.max_tokens))
    nw = pnw if pnb == 0.0 else (pnw.float() + pnb).to(torch.bfloat16)
    if m <= cap:
        return _forward_chunk(x, ids, tw, w, nw, ws, local_start=local_start, eps=eps)
    outs = []
    for i in range(0, m, cap):
        n = min(cap, m - i)
        outs.append(
            _forward_chunk(x[i : i + n], ids[i : i + n], tw[i : i + n], w, nw, ws, local_start=local_start, eps=eps)
        )
    return torch.cat(outs, dim=0)
