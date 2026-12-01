"""Column slices of a BF16 cuBLAS GEMM, bit-identical to the full GEMM's columns: bits depend only
on the first heuristic's split-K count and reduction scheme, so the slice runs with the full
problem's (ctypes on torch's libcublasLt). Planning (may time/sync) happens at load only.
"""

from __future__ import annotations

import ctypes
import logging
import threading
from typing import Dict, Iterable, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

_CUDA_R_32F = 0
_CUDA_R_16BF = 14
_CUBLAS_COMPUTE_32F = 68
_CUBLAS_OP_N = 0
_CUBLAS_OP_T = 1
_DESC_TRANSA = 3
_DESC_TRANSB = 4
_PREF_MAX_WORKSPACE_BYTES = 1
_ALGO_CONFIG_ID = 0
_ALGO_CONFIG_SPLITK_NUM = 2
_ALGO_CONFIG_REDUCTION_SCHEME = 3
_NUM_FULL_HEURISTICS = 1
_NUM_SLICE_HEURISTICS = 16

_c_void_p = ctypes.c_void_p
_c_int = ctypes.c_int
_c_size_t = ctypes.c_size_t


class _Algo(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint64 * 8)]


class _HeuristicResult(ctypes.Structure):
    _fields_ = [
        ("algo", _Algo),
        ("workspace_size", ctypes.c_size_t),
        ("state", ctypes.c_int),
        ("waves_count", ctypes.c_float),
        ("reserved", ctypes.c_int * 4),
    ]


def _find_loaded_cublaslt() -> Optional[str]:
    """Path of the libcublasLt already mapped into this process by torch."""
    with open("/proc/self/maps") as maps:
        for line in maps:
            path = line.split()[-1]
            if "/libcublasLt.so" in path:
                return path
    return None


def _check_status(status: int, func, args) -> int:
    if status != 0:
        raise RuntimeError(f"{func.__name__} failed with status {status}")
    return status


class _CublasLt:
    """Minimal cuBLASLt bindings for row-major BF16 ``x @ w.T`` (FP32 compute, as torch)."""

    # Calls whose status the caller inspects; every other nonzero status raises.
    _UNCHECKED = (
        "cublasLtMatmulPreferenceDestroy",
        "cublasLtMatmulAlgoCheck",
        "cublasLtMatmulAlgoConfigSetAttribute",
    )

    def __init__(self, path: str) -> None:
        lib = ctypes.CDLL(path)
        p, i, s, u64 = _c_void_p, _c_int, _c_size_t, ctypes.c_uint64
        signatures = {
            "cublasLtCreate": [p],
            "cublasLtMatmulDescCreate": [p, i, i],
            "cublasLtMatmulDescSetAttribute": [p, i, p, s],
            "cublasLtMatrixLayoutCreate": [p, i, u64, u64, ctypes.c_int64],
            "cublasLtMatmulPreferenceCreate": [p],
            "cublasLtMatmulPreferenceSetAttribute": [p, i, p, s],
            "cublasLtMatmulPreferenceDestroy": [p],
            "cublasLtMatmulAlgoGetHeuristic": [p, p, p, p, p, p, p, i, p, p],
            "cublasLtMatmulAlgoCheck": [p, p, p, p, p, p, p, p],
            "cublasLtMatmulAlgoConfigGetAttribute": [p, i, p, s, p],
            "cublasLtMatmulAlgoConfigSetAttribute": [p, i, p, s],
            "cublasLtMatmul": [p, p, p, p, p, p, p, p, p, p, p, p, p, p, s, p],
        }
        for name, argtypes in signatures.items():
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = argtypes, ctypes.c_int
            if name not in self._UNCHECKED:
                fn.errcheck = _check_status
        self.lib = lib
        self.handle, self.desc = _c_void_p(), _c_void_p()
        lib.cublasLtCreate(ctypes.byref(self.handle))
        lib.cublasLtMatmulDescCreate(
            ctypes.byref(self.desc), _CUBLAS_COMPUTE_32F, _CUDA_R_32F
        )
        # C[N, M] (col-major) = W[K, N]^T @ X[K, M], matching torch's linear.
        for attr, op in ((_DESC_TRANSA, _CUBLAS_OP_T), (_DESC_TRANSB, _CUBLAS_OP_N)):
            value = ctypes.c_int32(op)
            lib.cublasLtMatmulDescSetAttribute(
                self.desc, attr, ctypes.byref(value), ctypes.sizeof(value)
            )
        self._layouts: Dict[Tuple[int, int], _c_void_p] = {}
        self.one, self.zero = ctypes.c_float(1.0), ctypes.c_float(0.0)

    def _layout(self, rows: int, cols: int) -> _c_void_p:
        """Column-major ``[rows, cols]`` BF16, leading dimension ``rows``."""
        layout = self._layouts.get((rows, cols))
        if layout is None:
            layout = _c_void_p()
            self.lib.cublasLtMatrixLayoutCreate(
                ctypes.byref(layout), _CUDA_R_16BF, rows, cols, rows
            )
            self._layouts[rows, cols] = layout
        return layout

    def layouts(self, m: int, n: int, k: int):
        """(A, B, C/D) layouts of contiguous ``out[m, n] = x[m, k] @ w[n, k].T``."""
        return self._layout(k, n), self._layout(k, m), self._layout(n, m)

    def heuristics(self, m: int, n: int, k: int, count: int) -> List[_HeuristicResult]:
        pref = _c_void_p()
        self.lib.cublasLtMatmulPreferenceCreate(ctypes.byref(pref))
        try:
            limit = ctypes.c_uint64(_torch_workspace_bytes())
            self.lib.cublasLtMatmulPreferenceSetAttribute(
                pref,
                _PREF_MAX_WORKSPACE_BYTES,
                ctypes.byref(limit),
                ctypes.sizeof(limit),
            )
            results = (_HeuristicResult * count)()
            returned = ctypes.c_int(0)
            a, b, c = self.layouts(m, n, k)
            self.lib.cublasLtMatmulAlgoGetHeuristic(
                self.handle,
                self.desc,
                a,
                b,
                c,
                c,
                pref,
                count,
                results,
                ctypes.byref(returned),
            )
        finally:
            self.lib.cublasLtMatmulPreferenceDestroy(pref)
        return [results[i] for i in range(returned.value) if results[i].state == 0]

    def get_config(self, algo: _Algo, attr: int) -> int:
        value, written = ctypes.c_uint32(0), ctypes.c_size_t(0)
        self.lib.cublasLtMatmulAlgoConfigGetAttribute(
            ctypes.byref(algo),
            attr,
            ctypes.byref(value),
            ctypes.sizeof(value),
            ctypes.byref(written),
        )
        return value.value

    def with_split_k(
        self, algo: _Algo, split_k: int, reduction: int
    ) -> Optional[_Algo]:
        forced = _Algo()
        ctypes.memmove(ctypes.byref(forced), ctypes.byref(algo), ctypes.sizeof(_Algo))
        for attr, val in (
            (_ALGO_CONFIG_SPLITK_NUM, split_k),
            (_ALGO_CONFIG_REDUCTION_SCHEME, reduction),
        ):
            value = ctypes.c_uint32(val)
            if self.lib.cublasLtMatmulAlgoConfigSetAttribute(
                ctypes.byref(forced), attr, ctypes.byref(value), ctypes.sizeof(value)
            ):
                return None
        return forced

    def check(self, algo: _Algo, m: int, n: int, k: int) -> Optional[int]:
        """Workspace bytes ``algo`` needs, or None if unsupported."""
        result = _HeuristicResult()
        a, b, c = self.layouts(m, n, k)
        status = self.lib.cublasLtMatmulAlgoCheck(
            self.handle, self.desc, a, b, c, c, ctypes.byref(algo), ctypes.byref(result)
        )
        if status != 0 or result.state != 0:
            return None
        return int(result.workspace_size)

    def matmul(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        out: torch.Tensor,
        algo: _Algo,
        workspace: torch.Tensor,
    ) -> None:
        m, k = x.shape
        a, b, c = self.layouts(m, out.shape[1], k)
        self.lib.cublasLtMatmul(
            self.handle,
            self.desc,
            ctypes.byref(self.one),
            w.data_ptr(),
            a,
            x.data_ptr(),
            b,
            ctypes.byref(self.zero),
            out.data_ptr(),
            c,
            out.data_ptr(),
            c,
            ctypes.byref(algo),
            workspace.data_ptr(),
            workspace.numel(),
            torch.cuda.current_stream().cuda_stream,
        )


_lock = threading.Lock()
_lt: Optional[_CublasLt] = None
_lt_failed = False
# Per (device, stream): GEMMs on concurrent streams must not share split-K workspaces.
_workspaces: Dict[Tuple[int, int], torch.Tensor] = {}
# (device, m, n_full, k, width) -> algo for the width-column problem
_plans: Dict[Tuple[int, int, int, int, int], _Algo] = {}
# (device, n_full, k, width) -> {m: split config of the full problem}
_SplitConfig = Tuple[int, int, int]
_planned_configs: Dict[Tuple[int, int, int, int], Dict[int, _SplitConfig]] = {}


class _PlanningState(threading.local):
    allowed = False


_planning = _PlanningState()


def _torch_workspace_bytes() -> int:
    return int(torch._C._cuda_getCublasWorkspaceSize())


def _get_lt() -> Optional[_CublasLt]:
    global _lt, _lt_failed
    if _lt is None and not _lt_failed:
        with _lock:
            if _lt is None and not _lt_failed:
                try:
                    path = _find_loaded_cublaslt()
                    if path is None:
                        raise RuntimeError("libcublasLt is not loaded by torch")
                    _lt = _CublasLt(path)
                except Exception as e:  # pragma: no cover - environment dependent
                    logger.warning("cuBLASLt column slices unavailable: %s", e)
                    _lt_failed = True
    return _lt


def _workspace(device: torch.device) -> torch.Tensor:
    """Current stream's slice workspace on ``device``, allocated on first use."""
    index = torch.device(device).index
    key = (index, torch.cuda.current_stream(index).cuda_stream)
    workspace = _workspaces.get(key)
    if workspace is None:
        workspace = torch.empty(
            _torch_workspace_bytes(), dtype=torch.uint8, device=device
        )
        _workspaces[key] = workspace
    return workspace


def column_slice_linear_supported(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Static eligibility: a BF16 ``F.linear`` that torch runs on cuBLAS."""
    return (
        x.dtype == weight.dtype == torch.bfloat16
        and x.shape[1] == weight.shape[1]
        and x.is_cuda
        and x.dim() == 2
        and weight.dim() == 2
        and x.is_contiguous()
        and weight.is_contiguous()
        # The heuristic assumes 256-byte aligned operands, as torch's are.
        and x.data_ptr() % 256 == 0
        and weight.data_ptr() % 256 == 0
        and torch.backends.cuda.preferred_blas_library() == torch._C._BlasBackend.Cublas
        and any(index == x.device.index for index, _ in _workspaces)
    )


def _time_algo(fn, iters: int = 3) -> float:
    fn()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)


def _split_config(lt: _CublasLt, algo: _Algo) -> _SplitConfig:
    """Bits-relevant params: algorithm family, split-K count, reduction scheme."""
    return (
        lt.get_config(algo, _ALGO_CONFIG_ID),
        lt.get_config(algo, _ALGO_CONFIG_SPLITK_NUM),
        lt.get_config(algo, _ALGO_CONFIG_REDUCTION_SCHEME),
    )


def _plan(
    lt: _CublasLt, x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, n_full: int
) -> _Algo:
    """Algorithm for this slice problem; may time candidates and synchronize."""
    device = x.device.index
    m, k = x.shape
    width = out.shape[1]
    key = (device, m, n_full, k, width)
    algo = _plans.get(key)
    if algo is not None:
        return algo
    full = lt.heuristics(m, n_full, k, _NUM_FULL_HEURISTICS)
    if not full:
        raise RuntimeError(f"no cuBLASLt algorithm for {(m, n_full, k)}")
    full_algo = full[0].algo
    algo_id, split_k, reduction = config = _split_config(lt, full_algo)
    workspace = _workspace(x.device)
    natural, forced = [], []
    for result in lt.heuristics(m, width, k, _NUM_SLICE_HEURISTICS):
        # Other algorithm families may accumulate in a different order.
        if lt.get_config(result.algo, _ALGO_CONFIG_ID) != algo_id:
            continue
        candidate = lt.with_split_k(result.algo, split_k, reduction)
        if candidate is None:
            continue
        need = lt.check(candidate, m, width, k)
        if need is None or need > workspace.numel():
            continue
        same = lt.get_config(result.algo, _ALGO_CONFIG_SPLITK_NUM) == split_k
        (natural if same else forced).append(candidate)
    need = lt.check(full_algo, m, width, k)
    if need is not None and need <= workspace.numel():
        forced.append(full_algo)
    if natural:
        algo = natural[0]
    elif len(forced) > 1 and not torch.cuda.is_current_stream_capturing():
        # A forced split count may be badly shaped: pick the fastest (same bits).
        algo = min(
            forced,
            key=lambda a: _time_algo(lambda: lt.matmul(x, w, out, a, workspace)),
        )
    elif forced:
        algo = forced[0]
    else:
        raise RuntimeError(f"no cuBLASLt slice algorithm for {(m, n_full, k, width)}")
    _plans[key] = algo
    _planned_configs.setdefault((device, n_full, k, width), {})[m] = config
    return algo


def _extend_plans(
    lt: _CublasLt,
    device: int,
    n_full: int,
    k: int,
    width: int,
    verified: Set[int],
    max_m: int,
) -> Set[int]:
    """Plan counts up to ``max_m`` whose full GEMM shares a verified count's split
    config, borrowing its algorithm (host-only); returns the counts planned."""
    donors: Dict[_SplitConfig, List[int]] = {}
    for m, config in _planned_configs.get((device, n_full, k, width), {}).items():
        if m in verified:
            donors.setdefault(config, []).append(m)
    if not donors:
        return set()
    # Every slice workspace is this large.
    ws_limit = _torch_workspace_bytes()
    extended = set()
    for m in range(1, max_m + 1):
        if (device, m, n_full, k, width) in _plans:
            continue
        full = lt.heuristics(m, n_full, k, _NUM_FULL_HEURISTICS)
        if not full:
            continue
        candidates = donors.get(_split_config(lt, full[0].algo))
        if not candidates:
            continue
        donor = min(candidates, key=lambda d: abs(d - m))
        algo = _plans[(device, donor, n_full, k, width)]
        need = lt.check(algo, m, width, k)
        if need is None or need > ws_limit:
            continue
        _plans[(device, m, n_full, k, width)] = algo
        extended.add(m)
    return extended


def column_slice_linear(
    x: torch.Tensor, weight: torch.Tensor, start: int, width: int
) -> torch.Tensor:
    """Bit-exact ``F.linear(x, weight)[:, start:start + width]`` at a planned token count."""
    lt = _get_lt()
    w_slice = weight[start : start + width]
    out = torch.empty(x.shape[0], w_slice.shape[0], dtype=x.dtype, device=x.device)
    key = (x.device.index, x.shape[0], weight.shape[0], x.shape[1], out.shape[1])
    algo = _plans.get(key)
    if algo is None:
        if not _planning.allowed:
            raise RuntimeError(f"column slice problem {key[1:]} was not planned")
        algo = _plan(lt, x, w_slice, out, weight.shape[0])
    lt.matmul(x, w_slice, out, algo, _workspace(x.device))
    return out


def verified_column_slice_tokens(
    weight: torch.Tensor,
    width: int,
    token_counts: Iterable[int],
    max_tokens: int = 0,
) -> Set[int]:
    """``token_counts`` where every slice equals the full GEMM on random inputs (planned here),
    plus counts up to ``max_tokens`` sharing a verified split config. Rank-local."""
    token_counts = tuple(token_counts)
    if not weight.is_cuda or weight.shape[0] % width or _get_lt() is None:
        return set()
    _workspace(weight.device)
    probe = weight.new_empty(1, weight.shape[1])
    if not column_slice_linear_supported(probe, weight):
        return set()
    n_full, k = weight.shape
    generator = torch.Generator(device=weight.device).manual_seed(0)
    matched = set()
    previous, _planning.allowed = _planning.allowed, True
    try:
        for m in token_counts:
            x = torch.randn(
                m, k, device=weight.device, generator=generator, dtype=torch.float32
            ).to(weight.dtype)
            try:
                ref = F.linear(x, weight)
                if all(
                    torch.equal(
                        column_slice_linear(x, weight, start, width),
                        ref[:, start : start + width],
                    )
                    for start in range(0, n_full, width)
                ):
                    matched.add(m)
            except RuntimeError as e:
                logger.warning("cuBLASLt column slice check failed at M=%d: %s", m, e)
    finally:
        _planning.allowed = previous
    missing = sorted(set(token_counts) - matched)
    if missing:
        logger.warning(
            "cuBLASLt column slice differs from the full GEMM (N=%d K=%d "
            "width=%d) at M=%s; not slicing there",
            n_full,
            k,
            width,
            missing[:8],
        )
    if max_tokens > 0 and matched:
        matched |= _extend_plans(
            _get_lt(), weight.device.index, n_full, k, width, matched, max_tokens
        )
    return matched
