"""BF16 GEMM ``out = x @ w.T`` through cuBLASLt with a pinned kernel configuration.

cuBLAS picks a configuration (tile, stages, cluster shape, ...) heuristically. For
most shapes the pick is within 1% of the best, but not at some token counts: on
H200 the default for a 2304 x 8192 projection is 17-21% slower than the best at
320-512 and 704-768 tokens. ``_PINNED`` lists the shapes and token counts where a
named configuration beat the default by at least 2% in every pass of an offline
measurement (CUDA-graph replays, cold L2); nothing is searched at run time. For
anything unlisted, another GPU architecture or cuBLASLt build, or a configuration
cuBLASLt rejects, ``pinned_linear`` returns ``None`` and the caller keeps its
default route.

Numerics are the default GEMM's (BF16 operands, FP32 accumulation, one rounding to
BF16); only the order of the FP32 sum can differ. No configuration uses split-K.
"""

from __future__ import annotations

import ctypes
import logging
from typing import Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

# The table was measured on H200 (compute capability major 9) with cuBLAS 13.1.1.
_MEASURED_SM_MAJOR = 9
_MEASURED_CUBLASLT_VERSION = 130101

# (weight rows N, weight cols K) -> ((first M, last M, tile id, custom option,
# cluster shape id), ...): token counts M in [first, last] run that configuration of
# algorithm 66 (see _config_attributes for the other attributes). Measured at the
# CUDA-graph token counts and, for the replicated MoE pooler and unpooler, at 1/8 of
# each (their share under sequence-parallel prefill). From 1024 tokens up a count is
# listed only if it wins at full clock and is not slower at the GPU power cap.
# fmt: off
_PINNED: Dict[Tuple[int, int], Tuple[Tuple[int, ...], ...]] = {
    (2304, 8192): (  # qkv + gate projection
        (128, 128, 92, 2, 5), (176, 192, 124, 0, 4), (240, 256, 124, 0, 2),
        (320, 320, 27, 0, 2), (352, 512, 183, 0, 2), (704, 768, 165, 0, 2),
        (1536, 1536, 126, 2, 2),
    ),
    (8192, 1024): (  # attention output projection (TP8 slice)
        (64, 64, 15, 0, 2), (384, 384, 208, 0, 2), (448, 448, 20, 0, 2),
        (512, 512, 20, 0, 2), (1280, 1536, 20, 0, 5), (2048, 2304, 184, 2, 5),
        (2560, 2560, 30, 2, 5), (2816, 2816, 201, 2, 5), (3072, 3072, 166, 0, 3),
        (3328, 3328, 20, 2, 5), (3584, 3584, 201, 2, 5), (3840, 6656, 184, 2, 5),
        (7168, 7680, 29, 1, 3), (8192, 16384, 201, 2, 5), (576, 576, 151, 0, 3),
        (640, 640, 29, 3, 2),
    ),
    (1024, 4096): (  # unpooler, TP8 row slice
        (176, 192, 12, 0, 2), (224, 256, 13, 1, 2), (288, 320, 15, 0, 2),
        (416, 416, 157, 2, 9), (448, 448, 15, 0, 2), (704, 768, 157, 0, 9),
        (832, 832, 18, 0, 2),
    ),
    (4096, 8192): (  # pooler
        (1, 2, 10, 1, 2), (3, 8, 10, 1, 4), (10, 16, 10, 1, 2), (18, 32, 13, 3, 4),
        (36, 64, 15, 0, 4), (88, 104, 134, 2, 7), (112, 128, 134, 0, 7),
        (176, 176, 164, 0, 2), (192, 192, 26, 3, 5), (208, 224, 125, 0, 4),
        (240, 256, 18, 0, 2), (288, 288, 33, 1, 3), (352, 384, 33, 1, 3),
        (416, 416, 20, 1, 3), (1728, 1792, 189, 2, 5), (1856, 1920, 29, 3, 5),
    ),
    (8192, 4096): (  # unpooler
        (64, 64, 15, 0, 2), (112, 112, 18, 0, 5), (176, 192, 33, 1, 2),
        (208, 224, 21, 0, 2), (640, 640, 29, 1, 2), (832, 896, 29, 1, 3),
        (1664, 1664, 197, 0, 2), (1856, 1920, 29, 1, 3), (2816, 2816, 189, 2, 5),
        (3328, 3328, 189, 2, 5), (3584, 3584, 201, 2, 5), (3840, 4096, 184, 2, 5),
        (5120, 5120, 197, 2, 5), (5632, 5632, 189, 2, 5), (7168, 7680, 189, 2, 5),
        (8192, 8192, 184, 2, 5), (9216, 11776, 184, 2, 5), (12800, 16384, 184, 2, 5),
    ),
}
# fmt: on

# cublas_api.h / library_types.h / cublasLt.h
_CUBLAS_COMPUTE_32F = 68
_CUDA_R_32F = 0
_CUDA_R_16BF = 14
_CUBLAS_OP_T = 1
_CUBLASLT_MATMUL_DESC_TRANSA = 3
_ALGO_ID = 66


def _config_attributes(tile: int, custom_option: int, cluster_shape: int) -> tuple:
    """Values of cublasLtMatmulAlgoConfigAttributes_t 1..8 for a table entry."""
    return (
        ctypes.c_uint32(tile),
        ctypes.c_int32(1),  # split-K count: none
        ctypes.c_uint32(0),  # reduction scheme
        ctypes.c_uint32(0),  # CTA swizzling
        ctypes.c_uint32(custom_option),
        ctypes.c_uint32(35),  # stages id
        ctypes.c_uint16(0),  # inner shape id
        ctypes.c_uint16(cluster_shape),
    )


class _MatmulAlgo(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint64 * 8)]


class _HeuristicResult(ctypes.Structure):
    _fields_ = [
        ("algo", _MatmulAlgo),
        ("workspace_size", ctypes.c_size_t),
        ("state", ctypes.c_int),
        ("waves_count", ctypes.c_float),
        ("reserved", ctypes.c_int * 4),
    ]


# Workspace per stream: the listed configurations need at most 4 bytes, and cuBLASLt
# wants the pointer 256-byte aligned. _MAX_STREAMS is the number of streams per
# device that can run a configuration that needs one.
_WORKSPACE_BYTES = 256
_MAX_STREAMS = 8

_ONE = ctypes.c_float(1.0)
_ZERO = ctypes.c_float(0.0)
_UNSET = object()

_lib = _UNSET
_handles: Dict[int, ctypes.c_void_p] = {}
# (m, n, k, device index) -> (desc, layouts of w, x, out, algo, needs workspace) or None
_plans: Dict[Tuple[int, int, int, int], Optional[tuple]] = {}
# device index -> (uint8 [_MAX_STREAMS, _WORKSPACE_BYTES], {stream: row})
_workspaces: Dict[int, Tuple[torch.Tensor, Dict[int, int]]] = {}


def _load_cublaslt() -> Optional[ctypes.CDLL]:
    """The cuBLASLt PyTorch loaded (libcublas depends on it), or None."""
    try:
        with open("/proc/self/maps") as f:
            paths = {line.split()[-1] for line in f if "libcublasLt.so" in line}
        if len(paths) != 1:
            # e.g. torch's pip cuBLAS plus a JIT module linked to CUDA_HOME's.
            logger.info(
                "Pinned cuBLASLt GEMM table off: %d libcublasLt copies loaded",
                len(paths),
            )
            return None
        lib = ctypes.CDLL(paths.pop())
        lib.cublasLtGetVersion.restype = ctypes.c_size_t
        ptr, i64, u64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_uint64
        lib.cublasLtMatrixLayoutCreate.argtypes = [ptr, ctypes.c_int, u64, u64, i64]
        lib.cublasLtMatmul.argtypes = [ptr] * 14 + [ctypes.c_size_t, ptr]
        return lib
    except (OSError, AttributeError):
        return None


def pinned_linear_available() -> bool:
    """Whether this process has the cuBLASLt build the table was measured with."""
    global _lib
    if _lib is _UNSET:
        lib = _load_cublaslt()
        if lib is not None and lib.cublasLtGetVersion() != _MEASURED_CUBLASLT_VERSION:
            lib = None
        _lib = lib
        if lib is not None:
            logger.info(
                "Pinned cuBLASLt GEMM table on (cuBLASLt %d)", lib.cublasLtGetVersion()
            )
    return _lib is not None


def _check(status: int, what: str) -> None:
    if status != 0:
        raise RuntimeError(f"cuBLASLt {what} failed with status {status}")


def _handle(device_index: int) -> ctypes.c_void_p:
    handle = _handles.get(device_index)
    if handle is None:
        handle = ctypes.c_void_p()
        with torch.cuda.device(device_index):
            _check(_lib.cublasLtCreate(ctypes.byref(handle)), "create")
        _handles[device_index] = handle
    return handle


def _make_plan(m: int, n: int, k: int, device_index: int) -> Optional[tuple]:
    config = next((c for lo, hi, *c in _PINNED[(n, k)] if lo <= m <= hi), None)
    if (
        config is None
        or torch.cuda.get_device_capability(device_index)[0] != _MEASURED_SM_MAJOR
    ):
        return None
    lib, handle = _lib, _handle(device_index)
    types = (_CUDA_R_16BF,) * 4
    algo = _MatmulAlgo()
    if lib.cublasLtMatmulAlgoInit(
        handle, _CUBLAS_COMPUTE_32F, _CUDA_R_32F, *types, _ALGO_ID, ctypes.byref(algo)
    ):
        return None
    for attribute, value in enumerate(_config_attributes(*config), start=1):
        if lib.cublasLtMatmulAlgoConfigSetAttribute(
            ctypes.byref(algo), attribute, ctypes.byref(value), ctypes.sizeof(value)
        ):
            return None
    # Row-major out[m, n] = x[m, k] @ w[n, k].T is, in cuBLAS's column-major view,
    # D[n, m] = A.T @ B with A = w seen as [k, n] and B = x seen as [k, m].
    desc, a, b, d = (ctypes.c_void_p() for _ in range(4))
    _check(
        lib.cublasLtMatmulDescCreate(
            ctypes.byref(desc), _CUBLAS_COMPUTE_32F, _CUDA_R_32F
        ),
        "matmul descriptor",
    )
    transpose = ctypes.c_int32(_CUBLAS_OP_T)
    _check(
        lib.cublasLtMatmulDescSetAttribute(
            desc, _CUBLASLT_MATMUL_DESC_TRANSA, ctypes.byref(transpose), 4
        ),
        "matmul descriptor",
    )
    for layout, rows, cols in ((a, k, n), (b, k, m), (d, n, m)):
        _check(
            lib.cublasLtMatrixLayoutCreate(
                ctypes.byref(layout), _CUDA_R_16BF, rows, cols, rows
            ),
            "matrix layout",
        )
    result = _HeuristicResult()
    status = lib.cublasLtMatmulAlgoCheck(
        handle, desc, a, b, d, d, ctypes.byref(algo), ctypes.byref(result)
    )
    if status or result.state or result.workspace_size > _WORKSPACE_BYTES:
        logger.warning(
            "cuBLASLt rejects the pinned %dx%dx%d config; using default", m, n, k
        )
        return None
    return desc, a, b, d, algo, result.workspace_size > 0


def _workspace(device: torch.device, stream: int) -> Optional[int]:
    """Address of this stream's workspace, or None when there is none to give."""
    entry = _workspaces.get(device.index)
    if entry is None:
        # Graph pools are replayed and lent out; a tensor that outlives the capture
        # must not come from one.
        if torch.cuda.is_current_stream_capturing():
            return None
        entry = _workspaces[device.index] = (
            torch.empty(
                (_MAX_STREAMS, _WORKSPACE_BYTES), dtype=torch.uint8, device=device
            ),
            {},
        )
    buffer, rows = entry
    row = rows.get(stream)
    if row is None:
        if len(rows) == _MAX_STREAMS:
            return None
        row = rows[stream] = len(rows)
    return buffer.data_ptr() + row * _WORKSPACE_BYTES


def pinned_linear(
    x: torch.Tensor, weight: torch.Tensor, out: Optional[torch.Tensor] = None
) -> Optional[torch.Tensor]:
    """``x @ weight.T`` for BF16 ``x`` [M, K] and ``weight`` [N, K] with the pinned
    configuration for the shape, or ``None`` when there is none (run the default).

    Call only when ``pinned_linear_available()``.
    """
    n, k = weight.shape
    if (n, k) not in _PINNED:
        return None
    if (
        x.dim() != 2
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not x.is_cuda
        or weight.device != x.device
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or x.requires_grad
        or weight.requires_grad
        or torch.compiler.is_compiling()
    ):
        return None
    m = x.shape[0]
    device_index = x.device.index
    key = (m, n, k, device_index)
    plan = _plans.get(key, _UNSET)
    if plan is _UNSET:
        try:
            plan = _make_plan(m, n, k, device_index)
        except RuntimeError as e:
            logger.warning("%s; keeping the default GEMM for %dx%dx%d.", e, m, n, k)
            plan = None
        _plans[key] = plan
    if plan is None:
        return None
    desc, a, b, d, algo, needs_workspace = plan
    stream = torch.cuda.current_stream(x.device).cuda_stream
    workspace = None
    if needs_workspace:
        workspace = _workspace(x.device, stream)
        if workspace is None:
            return None
    if out is None:  # else caller-owned [M, N] BF16 storage
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    status = _lib.cublasLtMatmul(
        _handles[device_index],
        desc,
        ctypes.byref(_ONE),
        weight.data_ptr(),
        a,
        x.data_ptr(),
        b,
        ctypes.byref(_ZERO),
        out.data_ptr(),
        d,
        out.data_ptr(),
        d,
        ctypes.byref(algo),
        workspace,
        _WORKSPACE_BYTES if needs_workspace else 0,
        stream,
    )
    if status:
        logger.warning(
            "cuBLASLt status %d on pinned %dx%dx%d; using default", status, m, n, k
        )
        _plans[key] = None
        return None
    return out
