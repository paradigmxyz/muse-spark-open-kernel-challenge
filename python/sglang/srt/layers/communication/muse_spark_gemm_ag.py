"""Column-parallel bf16 GEMM + all-gather for a replicated projection at decode M.

``out = x @ weight.T (+ b) (+ c)`` where ``x`` is identical on every TP rank
(e.g. an all-reduced tensor) and every rank needs the full result. Each rank
runs the bf16 GEMM dispatcher on its contiguous ``N / world`` row block of the
weight (reading ``1 / world`` of the bytes), then one kernel multicast-stores the
slice into every peer's CustomAllReduceV2 push workspace and Lamport-spins the
full rows together. Any TP world size; needs the plane's multicast mapping.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.communication.muse_spark_all_gather import (
    MAX_TOKENS,
    SM90_PUSH_BYTES,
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
        and comm.has_multicast
        and comm.world_size in (4, 8)
        and n in (4096, 8192)
    ):
        if torch.cuda.get_device_capability(comm.device)[0] == 9:
            comm.reserve_push_capacity(SM90_PUSH_BYTES // (2 * comm.world_size))
        else:
            comm.reserve_push_capacity(MAX_TOKENS * n * 2)


_LT = {}


def lt_slice(x, w, c0, n):
    """Columns c0 : c0 + n of x @ w.T by the whole call's cuBLASLt algorithm."""
    import ctypes as C

    # cublasLt enums: 68 COMPUTE_32F, 14 R_16BF, desc 3 TRANSA = 1 (OP_T), pref 1 MAX_WORKSPACE_BYTES
    (m, k), N, ws, V = x.shape, w.shape[0], C.c_size_t(32 << 20), C.c_void_p
    h, key = V(torch.cuda.current_blas_handle()), (x.device, m, N, k, n)
    s = V(torch.cuda.current_stream().cuda_stream)
    if key not in _LT:
        L = C.CDLL("libcublasLt.so." + torch.version.cuda.split(".")[0])
        d, a, c, b, aw, cw, p = (V() for _ in range(7))
        L.cublasLtMatmulDescCreate(C.byref(d), 68, 0)
        L.cublasLtMatmulDescSetAttribute(d, 3, C.byref(C.c_int(1)), 4)
        for q, r, j in ((a, k, n), (c, n, m), (b, k, m), (aw, k, N), (cw, N, m)):
            L.cublasLtMatrixLayoutCreate(C.byref(q), 14, *map(C.c_uint64, (r, j, r)))
        L.cublasLtMatmulPreferenceCreate(C.byref(p))
        L.cublasLtMatmulPreferenceSetAttribute(p, 1, C.byref(ws), 8)
        res, got = C.create_string_buffer(96), C.c_int()
        L.cublasLtMatmulAlgoGetHeuristic(h, d, aw, b, cw, cw, p, 1, res, C.byref(got))
        if got.value != 1:
            raise RuntimeError("cublasLt", got.value)
        _LT[key] = L, d, a, b, c, res
    if s.value not in _LT:
        _LT[s.value] = x.new_empty(ws.value, dtype=torch.uint8)
    L, d, a, b, c, algo = _LT[key]
    out, f1, f0 = x.new_empty(m, n), C.byref(C.c_float(1)), C.byref(C.c_float(0))
    pw, px, po, pb = (V(t.data_ptr()) for t in (w[c0:], x, out, _LT[s.value]))
    st = L.cublasLtMatmul(h, d, f1, pw, a, px, b, f0, po, c, po, c, algo, pb, ws, s)
    if st:
        raise RuntimeError("cublasLtMatmul", st)
    return out


def gemm_local(
    comm: CustomAllReduceV2, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """This rank's ``[M, N / world]`` column slice of ``x @ weight.T``."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    n_local = weight.shape[0] // comm.world_size
    w_slice = weight[comm.rank * n_local : (comm.rank + 1) * n_local]
    return bf16_gemm_dispatch(x.contiguous(), w_slice, None)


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
