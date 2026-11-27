"""Public NVFP4 routed-expert kernel (alygg77 / vjeux, WGS build) on ONE weight layout, ported for SGLang by team paldee.

Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0.
Submitted by alygg77 under the Apache License 2.0 with this notice retained
(https://github.com/alygg77/okc-muse-spark-kernels, commit 6cae49a, kernels/muse_moe_w4a16.py).
The weight-packing functions below (`_stored_pos` .. `_wgs_copy`) are that file's, unchanged except that DQ7 is fixed on;
the CUDA source is csrc/muse_spark/moe_nvfp4_sm90.cuh (see its header for the modifications).

Why one layout: the public `prepare` keeps four copies (packed, fat, unit, WGS; 54 GB each per GPU under EP8). The skinny
builds (TINY / TINY2 / MID, M <= 16) read the unit copy, the MAIN build (WGS RS-wgmma) reads only the WGS copy. Serving keeps
the WGS copy alone (the same byte count as Marlin's layout, which it replaces) and runs the MAIN build at every decode /
verify token count. Prefills run the same kernel in 384-token launches, or (from ``set_wgs_min_tokens`` tokens) our prefill
GEMMs on the same WGS copy (ops/moe/muse_spark_moe_sm90_prefill.py, an optional part of the build).
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Dict, NamedTuple, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HIDDEN = 4096
LOCAL_EXPERTS = 32
TOP_K = 8
ROW_BYTES = 2304  # bytes per row per expert matrix in every layout (2048 B codes + 256 B scales)
CHUNK_TOKENS = 384  # kernel limit per launch (MMAX in the .cuh)
EMAX = CHUNK_TOKENS * TOP_K
# Scratch sizes of the public `_make_scratch` (WGS_XROWS is the Python bound, larger than the device's EMAX + 8 * JMAX).
WGS_SLOTS = 160
WGS_FIXW = 4096
WGS_FIXF = 2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16
WGS_XROWS = EMAX + 8 * (32 + EMAX // 32 + 8)


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_spark_moe_sm90",
        cuda_files=["muse_spark/moe_nvfp4_sm90.cuh"],
        cuda_wrappers=[("run", "MuseSparkMoeSm90::run"), ("init", "MuseSparkMoeSm90::init")],
    )


def build_module() -> None:
    """Compile and load the kernel (cached across the TP ranks by load_jit's file lock); set its shared-memory limit once,
    outside any graph capture."""
    _jit_module().init()


# ----------------------------------------------------------------------------- weight packing (public file, DQ7 on)
_REG_HJ = [(0, 0), (1, 0), (0, 2), (1, 2)]


def _stored_pos():
    """(register, upper-half, code-bit) -> source bit of the packed word (DQ7 layout)."""
    pos = {}
    for R in range(4):
        for up in range(2):
            outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}  # code bit -> output bit
            for b, o in outb.items():
                d = (0, 28, 22, 18 if b == 2 else 26)[R]
                pos[(R, up, b)] = (o + d) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_POS = _stored_pos()


def _split_nibbles(codes, rows):
    c = codes.index_select(0, rows)
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1)
    return nib, c.shape[0]


def _scatter_code_bits(word, code, reg, up):
    for b in range(4):
        word |= ((code >> b) & 1) << _POS[(reg, up, b)]
    return word


def _pack_codes_nat(codes, rows):
    nib, R = _split_nibbles(codes, rows)
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)  # rb, h, g, w, c, s, q, t, e
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)  # rb, w, c, g, t, s, h, q, e
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            code = n[..., h, q, up]
            word = _scatter_code_bits(word, code, Rg, up)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _kperm_src():
    p = torch.arange(256)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    k = 16 * (4 * t + j) + 4 * lg + i
    assert sorted(k.tolist()) == list(range(256))
    return k


def _kperm_codes(codes):
    R, K = codes.shape[0], codes.shape[1] * 2
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(R, K // 256, 256)
    nib = nib.index_select(2, _kperm_src().to(codes.device)).reshape(R, K // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()


def _kperm_rows(rowsA):
    r = rowsA.view(-1, 2, 8)
    gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
    P = torch.arange(gate.numel(), device=rowsA.device)
    cm = (P >> 8) * 256 + _kperm_src().to(rowsA.device)[P & 255]
    return torch.stack((gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1).reshape(-1)


def _wgs_copy(codes, sf, rows):
    """WGS copy: [256-row unit][stage (16)][warpgroup q (4)][9216 B] (codes in natural mma k order after KPERM3, then scales)."""
    wn = _pack_codes_nat(_kperm_codes(codes), rows)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4)
    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
    w = w.view(nub, 4, 4, 16, 4, 4, 32)
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows)
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)
    s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


def rows_a(inter: int, device) -> torch.Tensor:
    """The public `prepare`'s gate / up row order (8-row interleave), before `_kperm_rows`."""
    rb = torch.arange(inter // 8, device=device)
    g = torch.arange(8, device=device)
    return torch.stack((8 * rb[:, None] + g[None, :], inter + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)


def scales_ok(sf: torch.Tensor) -> bool:
    """True if every E4M3 block scale is a positive normal number (0x08..0x7E): the WGS build's PRMT scale decode is exact
    only then (public `_scales_prmt_exact`). One host sync."""
    b = sf.contiguous().view(torch.uint8)
    return not bool(((b < 0x08) | (b > 0x7E)).any())


class Weights(NamedTuple):
    wAs: torch.Tensor  # uint8 [32 * 8192 * 2304], WGS copy of w13 (gate / up), expert-major
    wBs: torch.Tensor  # uint8 [32 * 4096 * 2304], WGS copy of w2
    gs13: torch.Tensor  # FP32 [32]
    gs2: torch.Tensor  # FP32 [32]


def repack_experts(w13, w13_sf, w2, w2_sf):
    """Native expert tensors (checkpoint layout: uint8 E2M1 codes [E, rows, 2048], E4M3 block scales [E, rows, 256]) ->
    (wAs, wBs), newly allocated; bit / byte permutations only.
    The public `prepare` builds the same bytes with `torch.cat`; here each expert is written into its slice (no cat peak)."""
    dev = w13.device
    n, r13, r2 = w13.shape[0], w13.shape[1], w2.shape[1]
    wAs = torch.empty((n * r13 * ROW_BYTES,), dtype=torch.uint8, device=dev)
    wBs = torch.empty((n * r2 * ROW_BYTES,), dtype=torch.uint8, device=dev)
    rows13 = _kperm_rows(rows_a(r13 // 2, dev))
    rows2 = torch.arange(r2, device=dev)
    for e in range(n):
        wAs[e * r13 * ROW_BYTES : (e + 1) * r13 * ROW_BYTES] = _wgs_copy(w13[e], w13_sf[e], rows13)
        wBs[e * r2 * ROW_BYTES : (e + 1) * r2 * ROW_BYTES] = _wgs_copy(w2[e], w2_sf[e], rows2)
    return wAs, wBs


def wgs_view(w: Weights):
    """The WGS copies as the moe_prefill.Weights it takes ([32, 128 | 64, 147456]: same bytes, no copy)."""
    from sglang.kernels.ops.moe import muse_spark_moe_sm90_prefill as moe_prefill

    n = w.gs13.numel()
    rg = moe_prefill.RG_BYTES
    return moe_prefill.Weights(w.wAs.view(n, 2 * HIDDEN // 64, rg), w.wBs.view(n, HIDDEN // 64, rg), w.gs13, w.gs2)


# ----------------------------------------------------------------------------- scratch


class Workspace(NamedTuple):
    s0: torch.Tensor  # int32 [8 + 1024 + EMAX]: counters, doneA / xready, second ss copy
    s1: torch.Tensor  # FP32 [EMAX + EMAX * 4096 + WGS_FIXF]: ss, ybuf, stream-K fixups, doneAs
    s2: torch.Tensor  # BF16 [(EMAX + 2 * WGS_XROWS) * 4096]: inter, xA, xB
    grid: int
    hl: torch.Tensor  # int32 [16] health: [0] CTAs that saw a wait timeout, [1] OR of the site codes (non-zero = sticky fault)


_workspaces: Dict[torch.device, Workspace] = {}
_lock = threading.Lock()


def workspace(device: torch.device) -> Workspace:
    """Static scratch of the public kernel (~165 MB), zeroed ONCE here; the kernel leaves it ready for the next launch, so one
    set serves every layer and every graph on one stream. Allocate before capture."""
    ws = _workspaces.get(device)
    if ws is None:
        assert not torch.cuda.is_current_stream_capturing(), "allocate the public MoE workspace before capture"
        with _lock:
            ws = _workspaces.get(device)
            if ws is None:
                ws = Workspace(
                    torch.zeros(8 + 1024 + EMAX, dtype=torch.int32, device=device),
                    torch.zeros(EMAX + EMAX * HIDDEN + WGS_FIXF, dtype=torch.float32, device=device),
                    torch.zeros((EMAX + 2 * WGS_XROWS) * HIDDEN, dtype=torch.bfloat16, device=device),
                    torch.cuda.get_device_properties(device).multi_processor_count,
                    torch.zeros(16, dtype=torch.int32, device=device),
                )
                _workspaces[device] = ws
    return ws


def scratch_bytes(device: torch.device) -> int:
    n = 0
    ws = _workspaces.get(device)
    if ws is not None:
        n += sum(t.numel() * t.element_size() for t in (ws.s0, ws.s1, ws.s2))
    return n


# ----------------------------------------------------------------------------- forward


FAULT_SITES = {1: "TMA / mbarrier wait", 2: "x rows gathered", 4: "phase A -> B dependency", 8: "split-unit fixup count",
               16: "grid barrier", 32: "fault of an earlier launch", 64: "job counter (skinny builds)"}


def fault_counters(device: torch.device) -> Optional[torch.Tensor]:
    """int32 view [CTAs that saw a wait timeout, OR of the site codes] (a non-zero second value is the kernel's sticky fault flag),
    or None before the workspace exists. The kernel NaN-poisons every output while it is set; the health poll reads this view
    through an async copy (never inside a graph)."""
    ws = _workspaces.get(device)
    return None if ws is None else ws.hl[0:2]


def reset_faults(device: torch.device) -> None:
    """Re-zero the whole workspace and the health buffer after a (forced) timeout left the scratch counters dirty. Synchronizes;
    only for tests and the load-time fault test, never while a forward is in flight."""
    ws = _workspaces.get(device)
    if ws is None:
        return
    torch.cuda.synchronize(device)
    for t in (ws.s0, ws.s1, ws.s2, ws.hl):
        t.zero_()
    torch.cuda.synchronize(device)


def run(x, ids, tw, w: Weights, pnw, *, local_start: int, eps: float, pnb: float = 0.0, out=None, inject: int = 0) -> torch.Tensor:
    """Any M >= 1 tokens on the WGS build, in launches of at most 384 tokens (each launch streams the touched experts once).
    x BF16 [M, 4096] contiguous 16 B aligned, ids int32 [M, 8] GLOBAL ids contiguous 16 B aligned, tw FP32 [M, 8].
    Capture-safe: shape-only control flow, static scratch, ``out`` from torch.empty. Every wait in the kernel is bounded (100 ms):
    a timeout makes every output BF16 NaN from then on (sticky, see ``fault_counters``). ``inject`` is the debug fault injection
    (bit 0: a weight stage is never issued, bit 1: CTA 0 skips the grid barrier); 0 in serving."""
    ws = workspace(x.device)
    m = x.shape[0]
    if out is None:
        out = torch.empty_like(x)
    mod = _jit_module()
    for i in range(0, m, CHUNK_TOKENS):
        j = min(m, i + CHUNK_TOKENS)
        mod.run(
            x[i:j], ids[i:j], tw[i:j], out[i:j], w.wAs, w.wBs, w.gs13, w.gs2, pnw, ws.s0, ws.s1, ws.s2, ws.hl,
            int(inject), local_start, LOCAL_EXPERTS, ws.grid, float(pnb), float(eps),
        )  # fmt: skip
    return out


_wgs_min_tokens = 0  # 0: off (flag moe_public_wgs_prefill)


def set_wgs_min_tokens(n: int) -> None:
    """Prefill token count from which our prefill GEMMs run on the resident WGS copy (0 = never); the glue sets it only after
    they passed their self test on every rank."""
    global _wgs_min_tokens
    _wgs_min_tokens = max(0, int(n))


def moe_forward(x, ids, tw, w: Weights, pnw, *, local_start: int, eps: float, pnb: float = 0.0) -> torch.Tensor:
    """Routed experts for any token count: the public kernel in 384-token launches, or our prefill GEMMs on the same WGS copy
    from ``set_wgs_min_tokens`` tokens."""
    if _wgs_min_tokens and x.shape[0] >= _wgs_min_tokens:
        from sglang.kernels.ops.moe import muse_spark_moe_sm90_prefill as moe_prefill  # set only after its self test, so it is present

        return moe_prefill.forward(x, ids, tw, wgs_view(w), pnw, local_start=local_start, eps=eps, pnb=pnb)
    return run(x, ids, tw, w, pnw, local_start=local_start, eps=eps, pnb=pnb)
