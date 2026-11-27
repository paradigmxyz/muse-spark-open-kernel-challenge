"""Muse Spark WU-4: bf16 dense projection GEMV (qkv_proj) at m=1 via the compressed
`cgemv` kernel (lossless 12-bit planes + exact escape correction). Reuses the
muse_spark_bf16_router JIT module (the cgemv kernel is already shipped there). m=1 is
the c1 rung; a None return keeps the stock projection path."""
from __future__ import annotations
from typing import Optional
import torch
from sglang.kernels.ops.gemm.muse_spark_router import (
    _is_hopper,
    _module as _router_module,
)

# --- 12-bit compression packing (verbatim from the OKC bf16 projection reference) ---
EXPONENT_VALUES = 128
EXPONENT_WINDOW = 8
BASE4_REPLICATE = 0x01010101
MAX_ESCAPE_DENOMINATOR = 200
SELFTEST_TOL = 5e-3


def _exponent_window(e71):
    """Best EXPONENT_WINDOW-wide window of BF16 exponent bits 7..1; (base, offset)."""
    hist = torch.bincount(e71.flatten(), minlength=EXPONENT_VALUES)
    win = torch.stack(
        [hist[b : b + EXPONENT_WINDOW].sum() for b in range(EXPONENT_VALUES - EXPONENT_WINDOW + 1)]
    )
    base = int(win.argmax())
    return base, (e71 - base).clamp(0, EXPONENT_WINDOW - 1)


def _escapes(e71, base):
    return (e71 < base) | (e71 > base + EXPONENT_WINDOW - 1)


def cg_compress(w, rows_per_cta):
    """Row-major 12-bit planes for cgemv (lossless; escapes corrected exactly from a
    per-CTA table). Returns None when the matrix doesn't suit the 12-bit form."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi, low = bits >> 8, bits & 0xFF
    e71, sign = hi & 0x7F, hi >> 7
    base, o = _exponent_window(e71)
    code = ((sign << 3) | o).to(torch.uint8)
    esc = _escapes(e71, base)
    if int(esc.sum()) > n * k // MAX_ESCAPE_DENOMINATOR:
        return None
    g = code.view(n, k // 8, 8)
    C = (g[:, :, 0:4] | (g[:, :, 4:8] << 4)).reshape(n, k // 2).contiguous()
    L = low.to(torch.uint8).contiguous()
    rows, cols = esc.nonzero(as_tuple=True)  # row-major order
    dec = (
        (((sign[rows, cols] << 7) | (base + o[rows, cols])) << 8) | low[rows, cols]
    ).to(torch.int16).view(torch.bfloat16).float()
    wtrue = w[rows, cols].float()
    delta = (wtrue - dec).contiguous()
    if not bool(((dec + delta) == wtrue).all()):
        return None
    ncta = n // rows_per_cta
    cta = rows // rows_per_cta
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max()) + 1 if rows.numel() else 1
    start = torch.cumsum(counts, 0) - counts
    pos = torch.arange(rows.numel(), device=w.device) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=w.device)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, pos, 0] = (((rows - cta * rows_per_cta) << 16) | cols).to(torch.int32)
    tab[cta, pos, 1] = bits[rows, cols].to(torch.int32)  # original BF16 bits; kernel corrects
    return {"L": L, "C": C, "tab": tab.contiguous(), "pmax": pmax, "base4": base * BASE4_REPLICATE}


# cgemv instantiations present in the router .cuh: K -> (rows per CTA, threads).
# qkv_proj is ColumnParallel [N, hidden=8192] -> K=8192 (the only WU-4 target this cycle).
_CGEMV_CFG = {8192: (2, 256)}

_WC: dict = {}  # weight data_ptr -> (L, C, tab, pmax, base4, rows, nth)
_RD = {"fired": 0, "fb": 0, "why": {}}


def _rd(fired: bool, reason: str = "") -> None:
    if fired:
        _RD["fired"] += 1
    else:
        _RD["fb"] += 1
        if reason:
            _RD["why"][reason] = _RD["why"].get(reason, 0) + 1


def _is_target(weight: torch.Tensor) -> bool:
    return (
        weight.dim() == 2
        and weight.shape[1] in _CGEMV_CFG
        and weight.shape[0] % 2 == 0
        and weight.dtype == torch.bfloat16
    )


def muse_proj_prepare(weight: torch.Tensor) -> None:
    """Pack the weight for cgemv + run a load-time self-test vs a reference matmul.
    On mismatch (or non-Hopper / unsuited matrix) the weight is left unpacked -> stock."""
    if not _is_hopper() or not _is_target(weight):
        return
    key = weight.data_ptr()
    if key in _WC:
        return
    rows, nth = _CGEMV_CFG[weight.shape[1]]
    cg = cg_compress(weight, rows)
    if cg is None:
        return
    try:
        m = _router_module()
        x = torch.randn(1, weight.shape[1], dtype=torch.bfloat16, device=weight.device)
        out = torch.empty(1, weight.shape[0], dtype=torch.bfloat16, device=weight.device)
        m.cgemv(cg["L"], cg["C"], x, cg["tab"], cg["pmax"], out, cg["base4"], rows, nth)
        torch.cuda.synchronize()
        ref = (x.float() @ weight.float().T).to(torch.bfloat16)
        err = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
        if not err < SELFTEST_TOL:
            return  # kernel misbehaves on this GPU/shape -> bail to stock
    except Exception:
        return
    _WC[key] = (cg["L"], cg["C"], cg["tab"], cg["pmax"], cg["base4"], rows, nth)


def muse_proj_ensure_ready() -> None:
    if _is_hopper():
        _router_module()


def muse_proj_diag() -> str:
    w = ",".join(f"{k}:{v}" for k, v in sorted(_RD["why"].items()))
    return f"proj fired={_RD['fired']} fb={_RD['fb']} why[{w}]"


def muse_proj(x: torch.Tensor, weight: torch.Tensor) -> Optional[torch.Tensor]:
    """x @ weight.T via cgemv (m=1, K=8192 qkv); None keeps the stock projection."""
    if x.shape[0] != 1 or not _is_target(weight) or not x.is_contiguous() or not weight.is_contiguous():
        _rd(False, "gate")
        return None
    ent = _WC.get(weight.data_ptr())
    if ent is None:
        _rd(False, "wcache")
        return None
    L, C, tab, pmax, base4, rows, nth = ent
    out = torch.empty(1, weight.shape[0], dtype=torch.bfloat16, device=x.device)
    _router_module().cgemv(L, C, x, tab, pmax, out, base4, rows, nth)
    _rd(True)
    return out
