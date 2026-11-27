
from __future__ import annotations

import ctypes
import functools
import os
import struct

import torch

from sglang.srt.layers.muse_fast.ops import _nvrtc

WINDOW = 2048
PAGE_SIZES = (1,)
SCALE = 0.125 * 5.4730064863875
_KERNELS = {"os": "wide_os", "ws2": "wide_ws2", "bal": "wide_bal", "c2": "wide_c2"}
_WS = {}


class _Params(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("qkv", "csl", "wloc", "pos", "pt", "kc", "vc", "cs", "po", "plse", "out")]
    _fields_ += [("pts", ctypes.c_longlong)]


@functools.lru_cache(maxsize=None)
def _source(kind: str) -> str:
    d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "csrc")
    with open(os.path.join(d, "attn_verify.cuh")) as f:
        head = f.read()
    with open(os.path.join(d, f"attn_verify_{kind}.cu")) as f:
        return head + f.read()


@functools.lru_cache(maxsize=None)
def _num_sms() -> int:
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


def _qsc(scale: float) -> str:
    return struct.unpack("f", struct.pack("f", scale * 1.4426950408889634))[0].hex() + "f"


def _plan(b: int, sliding: bool, nsm: int):
    if sliding and b <= 2:
        s = 64
        return "os", (f"S={s}", "MODE=0"), b * (s + 1) * 2, 128, 0, b * 8 * (s + 1) * 16
    if sliding:
        s, nst = max(2, 1 << ((128 // b).bit_length() - 1)), 4
        off_v = (16 * nst + 1023) // 1024 * 1024 + nst * 2 * 4096
        smem = (off_v + nst * 2 * (64 * 64 + 64) + 1023) // 1024 * 1024 + 2 * 9216 + 1024
        return "ws2", (f"S={s}", f"NST={nst}", f"SMEM={smem}", "MODE=1"), b * s, 384, smem, b * s * 128
    if b <= 2:
        p, nst = nsm, 4
        off_v = (16 * nst + 1023) // 1024 * 1024 + nst * 2 * 4096
        smem = (off_v + nst * 2 * (64 * 64 + 64) + 1023) // 1024 * 1024 + 2 * 4096 + 4 * 72 * 64 + 1024
        return "bal", (f"NCTA={p}", f"NST={nst}", "NEWW=256", f"SMEM={smem}", "MODE=2"), p, 384, smem, (b + p) * 128
    p = 2 * nsm
    hdr = (((2 * 2 * 8 + 4 * 8 + 8 + 15) // 16 * 16 + (b + 1) * 16) + 15) // 16 * 16 + 4 * 128 * 4
    smem = (hdr + 1023) // 1024 * 1024 + 4 * 2 * 8192 + 8192 + 4 * 72 * 64 + 1024
    return "c2", (f"NCTA={p}", "NEWW=256", f"SMEM={smem}", "MODE=2"), p, 256, smem, (b + p) * 128


def _merge_cfg(kind: str, b: int, nsm: int):
    if kind == "os":
        return 8, 9
    if kind == "ws2":
        return max(1, (1 << ((128 // b).bit_length() - 1)) // 4), 4
    if kind == "bal":
        return 8, (nsm + 9) // 8
    return (8, 2) if b <= 8 else (4, 4)


def _pg(page_size: int) -> int:
    assert page_size in PAGE_SIZES, page_size
    return page_size.bit_length() - 1


@functools.lru_cache(maxsize=None)
def _spec(b: int, sliding: bool, rope: bool, scale: float, pg: int = 0):
    kind, defs, grid, block, smem, rows = _plan(b, sliding, _num_sms())
    sgn, mu = _merge_cfg(kind, b, _num_sms())
    base = (f"B={b}", f"WIN={WINDOW if sliding else 0}", f"ROPE={int(rope)}", f"TRV={int(b >= 8)}", f"QSC={_qsc(scale)}")
    return kind, base + defs + (f"SGN={sgn}", f"MU={mu}", f"PG={pg}"), grid, block, smem, rows, 16 * b * sgn


def _workspace(rows: int, device):
    ws = _WS.get(device)
    if ws is None:
        n = max(_plan(b, s, _num_sms())[5] for b in range(1, 33) for s in (False, True))
        ws = _WS[device] = (torch.empty(n * 64, dtype=torch.float32, device=device), torch.empty(n, dtype=torch.float32, device=device))
    assert rows <= ws[1].numel()
    return ws


def precompile(batch_sizes=range(1, 33), scale: float = SCALE, workers: int = 16, page_size: int = 1) -> None:
    jobs = []
    for b in batch_sizes:
        for sliding in (False, True):
            pg = _pg(page_size)
            kind, defs = _spec(b, sliding, sliding, scale, pg)[:2]
            jobs.append((_source(kind), defs))
    _nvrtc.precompile(jobs, workers)


def warmup(batch_sizes=range(1, 33), scale: float = SCALE, device=None, page_size: int = 1) -> None:
    precompile(batch_sizes, scale, page_size=page_size)
    for b in batch_sizes:
        for sliding in (False, True):
            pg = _pg(page_size)
            kind, defs, _, _, smem = _spec(b, sliding, sliding, scale, pg)[:5]
            _nvrtc.functions(_source(kind), (_KERNELS[kind], "vmerge"), defs, {_KERNELS[kind]: smem})
    _workspace(0, device or torch.device("cuda", torch.cuda.current_device()))


def attn_verify(qkv: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, page_table: torch.Tensor,
                cache_seqlens: torch.Tensor, write_loc: torch.Tensor, positions: torch.Tensor, sliding: bool,
                cos_sin: torch.Tensor | None, out: torch.Tensor | None = None, scale: float = SCALE,
                page_size: int = 1) -> torch.Tensor:
    t = qkv.shape[0]
    b = t // 8
    assert t == 8 * b and 1 <= b <= 32 and qkv.shape[1] == 2304 and qkv.is_contiguous() and qkv.dtype == torch.bfloat16
    assert page_table.dtype == torch.int32 and page_table.stride(1) == 1 and cache_seqlens.dtype == torch.int32
    assert write_loc.dtype == torch.int64 and positions.dtype == torch.int64 and k_cache.stride(0) == 128
    assert cache_seqlens.stride(0) == 1 and write_loc.stride(0) == 1 and positions.stride(0) == 1 and v_cache.stride(0) == 128
    assert cos_sin is None or (cos_sin.dtype == torch.float32 and cos_sin.stride() == (64, 1))
    out = torch.empty((t, 1024), dtype=torch.bfloat16, device=qkv.device) if out is None else out
    assert out.dtype == torch.bfloat16 and out.stride() == (1024, 1)
    pg = _pg(page_size)
    kind, defs, grid, block, smem, rows, mgrid = _spec(b, sliding, cos_sin is not None, scale, pg)
    fn, mfn = _nvrtc.functions(_source(kind), (_KERNELS[kind], "vmerge"), defs, {_KERNELS[kind]: smem})
    po, plse = _workspace(rows, qkv.device)
    pr = _Params(qkv.data_ptr(), cache_seqlens.data_ptr(), write_loc.data_ptr(), positions.data_ptr(),
                 page_table.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(),
                 cos_sin.data_ptr() if cos_sin is not None else 0, po.data_ptr(), plse.data_ptr(), out.data_ptr(),
                 page_table.stride(0))
    _nvrtc.launch(fn, grid, block, smem, (pr,))
    _nvrtc.launch(mfn, mgrid, 128, 0, (pr,))
    return out
