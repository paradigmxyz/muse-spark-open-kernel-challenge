"""Column-parallel bf16 GEMM + all-gather for a replicated projection at decode M.

``out = x @ weight.T (+ b) (+ c)`` where ``x`` is identical on every TP rank
(e.g. an all-reduced tensor) and every rank needs the full result. Each rank
runs the bf16 GEMM dispatcher on its contiguous ``N / world`` row block of the
weight (reading ``1 / world`` of the bytes), then one kernel multicast-stores the
slice into every peer's CustomAllReduceV2 push workspace and Lamport-spins the
full rows together. Any TP world size. On SM90 above M 8 the slice GEMM is
pinned to a cuBLASLt config that reproduces the stock replicated GEMM's bits
(``pinned``), so the gathered rows equal stock's; without multicast the kernel
stores once per peer.
"""

from __future__ import annotations

import ctypes
import logging
from typing import TYPE_CHECKING, Optional

import torch
import torch.distributed as dist

from sglang.kernels.ops.communication.muse_spark_all_gather import (
    MAX_TOKENS,
    SMALL_PROJECTION_MAX_TOKENS,
    UNICAST_MAX_TOKENS,
    all_gather,
)

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )


def reserve_projection_workspace(comm: Optional[CustomAllReduceV2], n: int) -> None:
    """Reserve shared push storage during model construction, before capture.

    Keep the all-reduce thresholds and counter/launch geometry unchanged.
    The gather strides over its output using the existing counter capacity.
    """
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    if (
        isinstance(comm, CustomAllReduceV2)
        and not comm.disabled
        and comm.world_size in (4, 8)
        and n in (4096, 8192)
    ):
        # SM90 TP8: the 16 push slots grow from 128 KiB to 4 MiB (unicast) or 8 MiB (multicast) each, +62 / +126 MiB per GPU
        tokens = MAX_TOKENS if comm.has_multicast else UNICAST_MAX_TOKENS
        comm.reserve_push_capacity(tokens * n * 2)


def gemm_local(
    comm: CustomAllReduceV2, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """This rank's ``[M, N / world]`` column slice of ``x @ weight.T``."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    n_local = weight.shape[0] // comm.world_size
    w_slice = weight[comm.rank * n_local : (comm.rank + 1) * n_local]
    a = _PIN.get((*weight.shape, x.shape[0]))
    if a is None:
        return bf16_gemm_dispatch(x.contiguous(), w_slice, None)
    out = torch.empty(x.shape[0], n_local, dtype=x.dtype, device=x.device)
    if _mm(a, w_slice, x, out, _lt()[4]):
        return out
    _FALLBACK[0] += 1  # refused at enqueue: this rank's columns of the stock replicated GEMM (stock bits)
    return bf16_gemm_dispatch(x, weight, None)[:, comm.rank * n_local : (comm.rank + 1) * n_local]


def gemm_ag(
    comm: CustomAllReduceV2,
    x: torch.Tensor,
    weight: torch.Tensor,
    b: Optional[torch.Tensor] = None,
    c: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``x @ weight.T (+ b) (+ c)``; ``weight`` is the FULL replicated [N, K]."""
    local = gemm_local(comm, x, weight)
    if out is None:
        out = torch.empty(x.shape[0], weight.shape[0], dtype=x.dtype, device=x.device)
    return all_gather(comm, local, out, b, c)


# Pinned slices (SM90, above M 8). Output bits depend only on the split-K count and the reduction scheme: read the
# pair off the cuBLASLt config that reproduces the stock full GEMM, force it on slice candidates, keep the fastest
# candidate whose 8 slices all match stock bit for bit. Calibrated once per shape, every M, in the capture warmup.
_WS = 4 << 20
_PIN = {}
_LT = []
_FALLBACK = [0]  # pinned calls cuBLASLt refused (served by the stock replicated GEMM)
_V, _S = ctypes.c_void_p, ctypes.c_size_t


class _Algo(ctypes.Structure):
    _fields_ = [("d", ctypes.c_uint64 * 8)]


class _Heur(ctypes.Structure):
    _fields_ = [("a", _Algo), ("ws", _S), ("st", ctypes.c_int), ("w", ctypes.c_float), ("r", ctypes.c_int * 4)]


def _lt():
    # torch's own cuBLASLt, loaded by the stock GEMM that runs first
    if not _LT:
        p = next(l.split()[-1] for l in open("/proc/self/maps") if "libcublasLt.so" in l)
        L, h, d = ctypes.CDLL(p.rsplit("/", 1)[1]), _V(), _V()
        L.cublasLtCreate(ctypes.byref(h))
        L.cublasLtMatmulDescCreate(ctypes.byref(d), 68, 0)  # fp32 compute and scale
        for a, v in ((3, 1), (4, 0)):  # out^T = W x^T, as F.linear
            L.cublasLtMatmulDescSetAttribute(d, a, ctypes.byref(ctypes.c_int32(v)), _S(4))
        _LT.extend([L, h, d, {}, torch.empty(_WS, dtype=torch.uint8, device="cuda")])
    return _LT


def _lays(n, k, m):
    L, c = _lt()[0], _lt()[3]
    keys = ((k, n, k), (k, m, k), (n, m, n))
    for key in keys:
        if key not in c:
            c[key] = _V()
            L.cublasLtMatrixLayoutCreate(ctypes.byref(c[key]), 14, *map(ctypes.c_uint64, key))
    return [c[key] for key in keys]


def _mm(a, w, x, out, ws):
    L, h, d = _lt()[:3]
    A, B, C = _lays(out.shape[1], x.shape[1], x.shape[0])
    f, o = ctypes.c_float, _V(out.data_ptr())
    return 0 == L.cublasLtMatmul(
        h, d, ctypes.byref(f(1)), _V(w.data_ptr()), A, _V(x.data_ptr()), B, ctypes.byref(f(0)), o, C, o, C,
        ctypes.byref(a), _V(ws.data_ptr()), _S(ws.numel()), _V(torch.cuda.current_stream().cuda_stream),
    )


def _heur(n, k, m, ws):
    L, h, d, c = _lt()[:4]
    if ws not in c:
        c[ws] = _V()
        L.cublasLtMatmulPreferenceCreate(ctypes.byref(c[ws]))
        L.cublasLtMatmulPreferenceSetAttribute(c[ws], 1, ctypes.byref(ctypes.c_uint64(ws)), _S(8))
    res, got = (_Heur * 32)(), ctypes.c_int()
    A, B, C = _lays(n, k, m)
    L.cublasLtMatmulAlgoGetHeuristic(h, d, A, B, C, C, c[ws], 32, res, ctypes.byref(got))
    return [_Algo.from_buffer_copy(r.a) for r in res[: got.value] if r.st == 0]


def _cfg(a, attr, v=None):
    L, b = _lt()[0], ctypes.c_uint32(v or 0)
    if v is None:
        L.cublasLtMatmulAlgoConfigGetAttribute(ctypes.byref(a), attr, ctypes.byref(b), _S(4), ctypes.byref(_S()))
        return b.value
    return 0 == L.cublasLtMatmulAlgoConfigSetAttribute(ctypes.byref(a), attr, ctypes.byref(b), _S(4))


def _search(comm, weight, m):
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    (n, k), w = weight.shape, comm.world_size
    nl, dev = n // w, weight.device
    x = torch.randn(m, k, generator=torch.Generator(device=dev).manual_seed(m), device=dev, dtype=weight.dtype)
    x[0] = 0
    ref = bf16_gemm_dispatch(x, weight, None).view(torch.int16)
    out = torch.empty(w, m, nl, dtype=weight.dtype, device=dev)
    want, ws = ref.view(m, w, nl).transpose(0, 1), torch.empty(16 << 20, dtype=torch.uint8, device=dev)
    best, t = None, 1e9
    for a in _heur(n, k, m, 16 << 20):
        if _mm(a, weight, x, out.view(m, n), ws) and torch.equal(out.view(m, n).view(torch.int16), ref):
            sk, red = _cfg(a, 2), _cfg(a, 3)
            cands = _heur(nl, k, m, _WS) + [a]
            # Extra tile ids (fastest on H200); every candidate is still checked bit for bit and timed below.
            for i in (10, 12, 13, 15, 47, 59, 312, 313, 314, 315, 316, 317):
                cands.append(_Algo.from_buffer_copy(a))
                _cfg(cands[-1], 1, i)
            for b in cands:
                run = lambda: all(_mm(b, weight[r * nl :], x, out[r], _LT[4]) for r in range(w))  # noqa: E731
                if _cfg(b, 2, sk) and _cfg(b, 3, red) and run() and torch.equal(out.view(torch.int16), want):
                    e = [torch.cuda.Event(enable_timing=True) for _ in "ab"]
                    torch.cuda._sleep(1 << 20)  # the host enqueues behind the spin
                    e[0].record()
                    run()
                    e[1].record()
                    e[1].synchronize()
                    if e[0].elapsed_time(e[1]) < t:
                        best, t = b, e[0].elapsed_time(e[1])
            break
    return best


def _calibrate(comm, weight, m):
    try:
        best = _search(comm, weight, m)
    except Exception:  # e.g. a cuBLASLt this code does not know: unpinned here, so (MIN below) on every rank
        best = None
    f = torch.tensor([best is not None], dtype=torch.int32)
    dist.all_reduce(f, op=dist.ReduceOp.MIN, group=comm.group)  # every rank pins, or none gathers
    return best if f.item() else None


def pinned(comm: CustomAllReduceV2, x: torch.Tensor, weight: torch.Tensor) -> bool:
    """SM90 above M 8 (M <= 8 keeps stock's path), contiguous x: whether M has a pinned slice config. Every M of a shape
    is calibrated at the shape's first call in the capture warmup (capture mode, not capturing) on all ranks together;
    live requests never do."""
    from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

    (n, k), m = weight.shape, x.shape[0]
    if m <= SMALL_PROJECTION_MAX_TOKENS or not x.is_contiguous() or torch.cuda.get_device_capability(x.device) != (9, 0):
        return False
    if (n, k) not in _PIN and get_is_capture_mode() and not torch.cuda.is_current_stream_capturing():
        _PIN[n, k] = ms = range(SMALL_PROJECTION_MAX_TOKENS + 1, min(MAX_TOKENS, comm.max_push_size // (2 * n)) + 1)
        for i in ms:
            _PIN[n, k, i] = _calibrate(comm, weight, i)
        logging.getLogger(__name__).info(
            "Muse projections: N %d column slices + %s gather pinned at %d of %d M",
            n, "multicast" if comm.has_multicast else "unicast", sum(_PIN[n, k, i] is not None for i in ms), len(ms),
        )
    return _PIN.get((n, k, m)) is not None
