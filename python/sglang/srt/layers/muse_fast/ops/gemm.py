
from __future__ import annotations

import functools

import torch

from sglang.srt.layers.muse_fast.ops._build import load_ext

_MTS = (8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256)
_STAGES = 16
_PFC = 4

_TABLE = {
    (36, 8192): "131 131 131 131 131 131 131 131 131 131 131 131 131 131 131 131 131 131 0 0",
    (128, 1024): "211 211 211 211 211 211 111 111 111 111 111 111 111 111 111 111 111 111 111 111",
    (8, 8192): "161 161 161 161 161 161 181 181 181 161 152 152 152 152 132 152 132 132 132 152",
    (64, 8192): "121 121 121 121 121 121 121 121 121 121 121 121 121 121 121 121 121 121 121 121",
    (16, 4096): "261 261 131 131 131 261 141 141 141 141 141 132 132 132 132 132 122 132 132 132",
    (128, 4096): "111 111 111 111 111 111 111 111 111 111 111 111 111 111 111 111 111 111 111 111",
}
_RTABLE = {
    (8, 8192): "181 181 181 181 181 181 181 181 181 181 181 181 181 181 181 181 181 282 181 282",
    (9, 8192): "181 181 181 181 181 181 181 181 181 181 181 181 181 181 181 181 181 181 181 181",
    (16, 8192): "281 281 281 281 281 281 281 281 281 281 281 281 281 281 281 281 181 182 181 182",
}


@functools.lru_cache(maxsize=1)
def _ext():
    return load_ext("gemm", ("gemm.cu",))


@functools.lru_cache(maxsize=1)
def _num_sms() -> int:
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


def _mt(m: int) -> int:
    return next(t for t in _MTS if t >= m)


@functools.lru_cache(maxsize=None)
def _clusters(k: int, nb: int, mt: int, sk: int) -> int:
    try:
        return _ext().occupancy(k, nb, mt, 1, sk, _STAGES)[0]
    except RuntimeError:
        return 0


@functools.lru_cache(maxsize=None)
def _config(nb: int, k: int, mb: int, router: bool):
    lo = min(8, -(-k // 1024)) if router else 1
    row = (_RTABLE if router else _TABLE).get((nb, k))
    if row is not None:
        e = row.split()[_MTS.index(mb)]
        if e == "0":
            return None
        nwg, sk, tt = (int(c) for c in e)
    else:
        nwg, tt = 1, 1
        sk = max(lo, min(8, _num_sms() // nb, k // 64))
        while sk > lo and _clusters(k, nb, mb, sk) < nb:
            sk -= 1
    return nwg, max(sk, lo), tt, _mt(-(-mb // tt))


def _fits(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor | None) -> bool:
    return (
        x.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and 0 < x.shape[0] <= 256
        and x.shape[1] % 64 == 0
        and x.stride(1) == 1
        and w.stride(1) == 1
        and x.stride(0) % 8 == 0
        and w.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0
        and (out is None or (out.stride(1) == 1 and out.stride(0) % 8 == 0 and out.data_ptr() % 16 == 0))
    )


def gemm(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    m, n = x.shape[0], w.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    cfg = None
    if n % 64 == 0 and _fits(x, w, out):
        cfg = _config(n // 64, x.shape[1], _mt(m), False)
    if cfg is None:
        torch.mm(x, w.t(), out=out)
    else:
        nwg, sk, tt, mt = cfg
        _ext().gemm(x, w, out, mt, nwg, sk, tt, _STAGES, _PFC if mt <= 64 else 0)
    return out


def pool_router(
    h: torch.Tensor,
    w_cat: torch.Tensor,
    np: int,
    nr: int,
    rows: tuple | None = None,
    p: torch.Tensor | None = None,
    lg: torch.Tensor | None = None,
):
    rp, rh, rl = rows if rows is not None else (0, np, np + nr)
    m, k = h.shape
    if p is None:
        p = torch.empty((m, np), dtype=torch.bfloat16, device=h.device)
    if lg is None:
        lg = torch.empty((m, nr), dtype=torch.float32, device=h.device)
    nb = np // 64 + nr // 32
    ok = np % 64 == 0 and nr % 32 == 0 and lg.stride(1) == 1 and lg.stride(0) % 4 == 0 and lg.data_ptr() % 16 == 0
    cfg = _config(nb, k, _mt(m), True) if ok and _fits(h, w_cat, p) else None
    if cfg is None:
        torch.mm(h, w_cat[rp : rp + np].t(), out=p)
        torch.mm(h, w_cat[rh : rh + nr].t(), out_dtype=torch.float32, out=lg)
        lg += torch.mm(h, w_cat[rl : rl + nr].t(), out_dtype=torch.float32)
        return p, lg
    nwg, sk, tt, mt = cfg
    if nb % nwg or (nb // nwg) * sk * tt > _num_sms():
        gemm(h, w_cat[rp : rp + np], out=p)
        np, nb = 0, nr // 32
        nwg, sk, tt, mt = _config(nb, k, _mt(m), True)
    _ext().pool_router(h, w_cat, p, lg, np, nr, rp, rh, rl, mt, nwg, sk, tt, _STAGES)
    return p, lg
