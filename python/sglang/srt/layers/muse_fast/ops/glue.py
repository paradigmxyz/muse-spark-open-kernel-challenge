
from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.layers.muse_fast.ops._build import load_ext


def _ext():
    return load_ext("glue", ("glue.cu",))


def _bnd_cfg(rows: int, stock_rows: Optional[int], early: bool) -> tuple:
    if (rows if stock_rows is None else stock_rows) >= 192:
        return 512, 1, False, early
    if rows <= 112:
        return 256, 8, True, early
    return (256, 1, True, False) if rows <= 132 else (256, 1, False, early)


def boundary_attn(stream, a, alpha, beta, w_pre, want_h32, s_out=None, stock_rows=None, stream_early=True):
    T = stream.shape[0]
    assert stream.is_contiguous() and a.is_contiguous() and a.shape == stream.shape and stream.shape[1] == 8192
    assert a.dtype == torch.bfloat16 and stream.dtype == torch.float32
    s1 = torch.empty_like(stream) if s_out is None else s_out
    h = torch.empty_like(a)
    h32 = torch.empty_like(stream) if want_h32 else None
    if T:
        h32_ = s1 if h32 is None else h32
        _ext().boundary(stream, a, alpha, beta, w_pre, w_pre, s1, h, h32_, int(bool(want_h32)),
                        *_bnd_cfg(T, stock_rows, stream_early))
    return s1, h, h32


def boundary_ffn(stream1, u, w_post, alpha, beta, w_next, s_out=None, stock_rows=None, stream_early=True, x_out=None):
    T = stream1.shape[0]
    assert stream1.is_contiguous() and u.is_contiguous() and u.shape == stream1.shape and stream1.shape[1] == 8192
    assert u.dtype == torch.bfloat16 and stream1.dtype == torch.float32
    s2 = torch.empty_like(stream1) if s_out is None else s_out
    x = None if w_next is None else torch.empty_like(u) if x_out is None else x_out
    assert x is None or (x.is_contiguous() and x.shape == u.shape and x.dtype == torch.bfloat16)
    if T and x is None:
        _ext().tail(stream1, u, alpha, beta, w_post, s2)
    elif T:
        _ext().boundary(stream1, u, alpha, beta, w_post, w_next, s2, x, s2, 2, *_bnd_cfg(T, stock_rows, stream_early))
    return s2, x


def router_fp32(h32: torch.Tensor, w: torch.Tensor, out: Optional[torch.Tensor] = None,
                x_early: bool = False) -> torch.Tensor:
    assert h32.is_contiguous() and w.is_contiguous() and 1 <= h32.shape[0] <= 8
    if out is None:
        out = torch.empty(h32.shape[0], w.shape[0], dtype=torch.float32, device=h32.device)
    _ext().router32(h32, w, out, bool(x_early))
    return out


def route(logits, bias, p, w_pre_exp, logits_early: bool = False, out=None):
    T = logits.shape[0]
    assert logits.stride(1) == 1 and p.stride(1) == 1 and logits.shape[1] == 256 and p.shape[1] == 4096
    assert p.dtype == torch.bfloat16 and logits.dtype == torch.float32
    if out is None:
        dev = logits.device
        out = (torch.empty(T, 8, dtype=torch.int32, device=dev), torch.empty(T, 8, dtype=torch.float32, device=dev),
               torch.empty(T, 4096, dtype=torch.bfloat16, device=dev))
    if T:
        _ext().route(logits, bias, p, w_pre_exp, out[0], out[1], out[2], bool(logits_early))
    return out
