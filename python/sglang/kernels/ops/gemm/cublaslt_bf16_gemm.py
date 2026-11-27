"""bf16 GEMM through cuBLASLt with a chosen algorithm.

``torch.mm`` leaves the kernel to the library's heuristic, and the split of K it picks,
hence the order of the FP32 sums, depends on the shape: a row block of a weight
multiplied on its own does not return the bits the whole GEMM has in those columns.
With one of ``block_gemm_tactics`` it does.
"""

from __future__ import annotations

import ctypes
from typing import List, Optional

import torch

_F32, _BF16, _COMPUTE_32F = 0, 14, 68  # CUDA_R_32F, CUDA_R_16BF, CUBLAS_COMPUTE_32F
_ONE, _ZERO = ctypes.c_float(1.0), ctypes.c_float(0.0)
_lib = None
_handles: dict = {}
_plans: dict = {}


class _Heuristic(ctypes.Structure):
    _fields_ = [
        ("algo", ctypes.c_ubyte * 64),  # cublasLtMatmulAlgo_t: a tactic
        ("workspace_size", ctypes.c_size_t),
        ("state", ctypes.c_int),
        ("waves_count", ctypes.c_float),
        ("reserved", ctypes.c_int * 4),
    ]


def _library():
    """The cuBLASLt torch has loaded, or False."""
    global _lib
    if _lib is None:
        _lib = False
        for name in ("libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"):
            try:
                _lib = ctypes.CDLL(name)
            except OSError:
                continue
            _lib.cublasLtMatmul.argtypes = [ctypes.c_void_p] * 14 + [ctypes.c_size_t, ctypes.c_void_p]
            break
    return _lib


class _Plan:
    """``out[m, n] = x[m, k] @ w[n, k]^T`` in cuBLASLt's column-major terms: op(A) = A^T
    with A the stored weight as [k, n], B = x as [k, m], C = out as [n, m]."""

    def __init__(self, device: torch.device, m: int, n: int, k: int, tactic: Optional[bytes] = None):
        lib = self.lib = _library()
        if device.index not in _handles:
            _handles[device.index] = ctypes.c_void_p()
            with torch.cuda.device(device):
                lib.cublasLtCreate(ctypes.byref(_handles[device.index]))
        self.handle = _handles[device.index]
        self.desc, self.a, self.b, self.c = (ctypes.c_void_p() for _ in range(4))
        self.algo, result = ctypes.create_string_buffer(tactic or b"", 64), _Heuristic()
        # Owned by the plan and never reallocated: a CUDA graph replays its address.
        self.workspace: Optional[torch.Tensor] = None
        trans = ctypes.c_int(1)  # CUBLAS_OP_T as CUBLASLT_MATMUL_DESC_TRANSA (3)
        self.valid = not (
            lib.cublasLtMatmulDescCreate(ctypes.byref(self.desc), _COMPUTE_32F, _F32)
            or lib.cublasLtMatmulDescSetAttribute(self.desc, 3, ctypes.byref(trans), 4)
            or any(
                lib.cublasLtMatrixLayoutCreate(
                    ctypes.byref(layout), _BF16, ctypes.c_uint64(rows), ctypes.c_uint64(cols), ctypes.c_int64(rows)
                )
                for layout, rows, cols in ((self.a, k, n), (self.b, k, m), (self.c, n, m))
            )
            or tactic is not None
            and (
                lib.cublasLtMatmulAlgoCheck(
                    self.handle, self.desc, self.a, self.b, self.c, self.c, self.algo, ctypes.byref(result)
                )
                or result.state
            )
        )
        if self.valid and result.workspace_size:
            self.workspace = torch.empty(result.workspace_size, dtype=torch.uint8, device=device)

    def heuristics(self, count: int) -> List[bytes]:
        """The library's candidates for this problem, its own choice first."""
        lib, preference = self.lib, ctypes.c_void_p()
        limit, found = ctypes.c_uint64(64 << 20), ctypes.c_int()
        results = (_Heuristic * count)()
        if (
            not self.valid
            or lib.cublasLtMatmulPreferenceCreate(ctypes.byref(preference))
            # CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES
            or lib.cublasLtMatmulPreferenceSetAttribute(preference, 1, ctypes.byref(limit), 8)
            or lib.cublasLtMatmulAlgoGetHeuristic(
                self.handle, self.desc, self.a, self.b, self.c, self.c, preference, count, results, ctypes.byref(found)
            )
        ):
            return []
        return [bytes(result.algo) for result in results[: found.value] if result.state == 0]


def _with_split_of(tactic: bytes, other: bytes) -> bytes:
    """``tactic`` with the split-K count and the reduction scheme of ``other``
    (CUBLASLT_ALGO_CONFIG_SPLITK_NUM = 2, _REDUCTION_SCHEME = 3)."""
    lib, value, written = _library(), ctypes.c_uint32(), ctypes.c_size_t()
    algo, source = ctypes.create_string_buffer(tactic, 64), ctypes.create_string_buffer(other, 64)
    for attribute in (2, 3):
        lib.cublasLtMatmulAlgoConfigGetAttribute(source, attribute, ctypes.byref(value), 4, ctypes.byref(written))
        lib.cublasLtMatmulAlgoConfigSetAttribute(algo, attribute, ctypes.byref(value), 4)
    return algo.raw


def cublaslt_bf16_gemm(x: torch.Tensor, w: torch.Tensor, tactic: bytes) -> Optional[torch.Tensor]:
    """``x[M, K] @ w[N, K]^T`` in bf16 with FP32 sums by the cuBLASLt algorithm
    ``tactic``, or None where the library refuses it."""
    if not (_library() and x.is_contiguous() and w.is_contiguous()):
        return None
    m, (n, k) = x.shape[0], w.shape
    key = (x.device.index, m, n, k, tactic)
    plan = _plans.get(key)
    if plan is None:
        plan = _plans[key] = _Plan(x.device, m, n, k, tactic)
    if not plan.valid:
        return None
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    workspace = plan.workspace
    status = plan.lib.cublasLtMatmul(
        plan.handle, plan.desc, ctypes.byref(_ONE), w.data_ptr(), plan.a, x.data_ptr(), plan.b,
        ctypes.byref(_ZERO), out.data_ptr(), plan.c, out.data_ptr(), plan.c, plan.algo,
        workspace.data_ptr() if workspace is not None else None,
        workspace.numel() if workspace is not None else 0,
        torch.cuda.current_stream(x.device).cuda_stream,
    )
    if status:
        raise RuntimeError(f"cublasLtMatmul failed with status {status}")
    return out


def block_gemm_tactics(weight: torch.Tensor, num_tokens: int, blocks: int) -> List[bytes]:
    """Algorithms to try for ``num_tokens`` rows against ONE of ``blocks`` equal row
    blocks of ``weight`` when the result has to have the bits the whole GEMM has in that
    block's columns: the library's candidates for the block with the split of K and the
    reduction it picks for the whole problem, then its candidates for the whole problem.
    Which of them does is for the caller to compare (another order of sums differs in
    about one element of a thousand)."""
    n, k = weight.shape
    if not _library() or weight.dtype != torch.bfloat16 or n % blocks:
        return []
    whole = _Plan(weight.device, num_tokens, n, k).heuristics(4)
    block = _Plan(weight.device, num_tokens, n // blocks, k).heuristics(4) if whole else []
    return list(dict.fromkeys([_with_split_of(c, whole[0]) for c in block] + whole))
