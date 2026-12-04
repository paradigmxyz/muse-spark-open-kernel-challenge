import ctypes
import os
import torch
from sglang.srt.layers.muse_spark_opt.component import Component, check_close, run_in_cuda_graph
ENABLED = True
_PICKS = {
    (8192, 1024): ((2048, 16384, (197, 35, 5)),),
    (8192, 4096): ((8192, 16384, (23, 35, 3)),),
    (2304, 8192): ((5120, 16384, (184, 35, 5)),),
}
_WORKSPACE_BYTES = 4 << 20
_SELF_TEST_ROWS = {(8192, 1024): (2048, 3000, 16384), (8192, 4096): (8192, 12288), (2304, 8192): (5120, 6144)}
_COMPUTE_32F, _R_32F, _R_16BF = 68, 0, 14
_LT = {}
def _lib():
    if "lib" in _LT:
        return _LT["lib"]
    names = ["libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"]
    root = os.path.dirname(os.path.dirname(torch.__file__))
    names += [os.path.join(root, "nvidia", d, "lib", f) for d in ("cu13", "cublas", "cu12") for f in ("libcublasLt.so.13", "libcublasLt.so.12")]
    lib = None
    for name in names:
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError:
            continue
    if lib is None:
        raise RuntimeError("libcublasLt not found")
    P, I, U64, SZ = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64, ctypes.c_size_t
    class Heuristic(ctypes.Structure):
        _fields_ = [("algo", U64 * 8), ("workspaceSize", SZ), ("state", I), ("wavesCount", ctypes.c_float), ("reserved", I * 4)]
    class Algo(ctypes.Structure):
        _fields_ = [("data", U64 * 8)]
    lib.cublasLtCreate.argtypes = [ctypes.POINTER(P)]
    lib.cublasLtMatmulDescCreate.argtypes = [ctypes.POINTER(P), I, I]
    lib.cublasLtMatmulDescSetAttribute.argtypes = [P, I, P, SZ]
    lib.cublasLtMatrixLayoutCreate.argtypes = [ctypes.POINTER(P), I, U64, U64, ctypes.c_int64]
    lib.cublasLtMatmulPreferenceCreate.argtypes = [ctypes.POINTER(P)]
    lib.cublasLtMatmulPreferenceSetAttribute.argtypes = [P, I, P, SZ]
    lib.cublasLtMatmulAlgoGetHeuristic.argtypes = [P, P, P, P, P, P, P, I, ctypes.POINTER(Heuristic), ctypes.POINTER(I)]
    lib.cublasLtMatmul.argtypes = [P, P, P, P, P, P, P, P, P, P, P, P, ctypes.POINTER(Algo), P, SZ, P]
    lib.cublasLtMatmulAlgoConfigGetAttribute.argtypes = [ctypes.POINTER(Algo), I, P, SZ, ctypes.POINTER(SZ)]
    handle = P()
    if lib.cublasLtCreate(ctypes.byref(handle)) != 0:
        raise RuntimeError("cublasLtCreate failed")
    _LT.update(lib=lib, handle=handle, Heuristic=Heuristic, Algo=Algo, alpha=ctypes.c_float(1.0), beta=ctypes.c_float(0.0))
    return lib
def _config(algo, attr: int, size: int) -> int:
    buf, written = ctypes.create_string_buffer(8), ctypes.c_size_t(0)
    if _lib().cublasLtMatmulAlgoConfigGetAttribute(ctypes.byref(algo), attr, buf, size, ctypes.byref(written)) != 0:
        return -1
    return int.from_bytes(buf.raw[:size], "little")
class _Plan:
    def __init__(self, n: int, k: int, m: int, pick: tuple) -> None:
        lib, P = _lib(), ctypes.c_void_p
        self.desc, self.la, self.lb, self.lc = P(), P(), P(), P()
        assert lib.cublasLtMatmulDescCreate(ctypes.byref(self.desc), _COMPUTE_32F, _R_32F) == 0
        transa, transb = ctypes.c_int32(1), ctypes.c_int32(0)
        assert lib.cublasLtMatmulDescSetAttribute(self.desc, 3, ctypes.byref(transa), 4) == 0
        assert lib.cublasLtMatmulDescSetAttribute(self.desc, 4, ctypes.byref(transb), 4) == 0
        assert lib.cublasLtMatrixLayoutCreate(ctypes.byref(self.la), _R_16BF, k, n, k) == 0
        assert lib.cublasLtMatrixLayoutCreate(ctypes.byref(self.lb), _R_16BF, k, m, k) == 0
        assert lib.cublasLtMatrixLayoutCreate(ctypes.byref(self.lc), _R_16BF, n, m, n) == 0
        self.algo, self.workspace = None, 0
        pref = P()
        assert lib.cublasLtMatmulPreferenceCreate(ctypes.byref(pref)) == 0
        cap, mask = ctypes.c_uint64(_WORKSPACE_BYTES), ctypes.c_uint32(3)
        assert lib.cublasLtMatmulPreferenceSetAttribute(pref, 1, ctypes.byref(cap), 8) == 0
        assert lib.cublasLtMatmulPreferenceSetAttribute(pref, 3, ctypes.byref(mask), 4) == 0
        res = (_LT["Heuristic"] * 32)()
        count = ctypes.c_int(0)
        if lib.cublasLtMatmulAlgoGetHeuristic(_LT["handle"], self.desc, self.la, self.lb, self.lc, self.lc, pref, 32, res, ctypes.byref(count)) != 0:
            return
        for i in range(count.value):
            if res[i].state != 0 or int(res[i].workspaceSize) > _WORKSPACE_BYTES:
                continue
            algo = _LT["Algo"]()
            for j in range(8):
                algo.data[j] = res[i].algo[j]
            if (_config(algo, 1, 4), _config(algo, 2, 4), _config(algo, 6, 4), _config(algo, 8, 2)) == (pick[0], 1, pick[1], pick[2]):
                self.algo, self.workspace = algo, int(res[i].workspaceSize)
                return
    def run(self, x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        status = _lib().cublasLtMatmul(
            _LT["handle"], self.desc, ctypes.byref(_LT["alpha"]), ctypes.c_void_p(w.data_ptr()), self.la, ctypes.c_void_p(x.data_ptr()), self.lb,
            ctypes.byref(_LT["beta"]), ctypes.c_void_p(out.data_ptr()), self.lc, ctypes.c_void_p(out.data_ptr()), self.lc, ctypes.byref(self.algo),
            ctypes.c_void_p(_LT["workspace"].data_ptr()), self.workspace, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
        if status != 0:
            raise RuntimeError(f"cublasLtMatmul status {status}")
def _pick(n: int, k: int, m: int):
    for first, last, pick in _PICKS.get((n, k), ()):
        if first <= m <= last:
            return pick
    return None
def _build():
    if torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("measured on sm_90 only")
    _lib()
    _LT["workspace"] = torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device="cuda")
    plans = {}
    def run(x, weight, bias=None):
        if bias is not None or x.dim() != 2 or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or weight.dim() != 2:
            return None
        n, k = weight.shape
        m = x.shape[0]
        pick = _pick(n, k, m)
        if pick is None or x.shape[1] != k or not (x.is_contiguous() and weight.is_contiguous()) or x.data_ptr() % 16 or weight.data_ptr() % 16:
            return None
        plan = plans.get((n, k, m))
        if plan is None:
            plan = plans[(n, k, m)] = _Plan(n, k, m, pick)
        if plan.algo is None:
            return None
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        plan.run(x, weight, out)
        return out
    return run
def _self_test(run, **_) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device)
    gen.manual_seed(5)
    resolved = 0
    for (n, k), rows in _SELF_TEST_ROWS.items():
        weight = (torch.randn(n, k, generator=gen, device=device) / k**0.5).to(torch.bfloat16)
        for m in rows:
            x = torch.randn(m, k, generator=gen, device=device).to(torch.bfloat16)
            got = run(x, weight)
            if got is None:
                continue
            resolved += 1
            want = torch.nn.functional.linear(x, weight)
            check_close(got, want, tol=0.0, what=f"dense_algo {n}x{k} m={m}")
            check_close(run_in_cuda_graph(lambda: run(x, weight)), want, tol=0.0, what=f"dense_algo {n}x{k} m={m} in a CUDA graph")
    if resolved == 0:
        raise AssertionError("dense_algo: no pick resolved on this GPU")
    if run(torch.randn(1000, 1024, device=device).to(torch.bfloat16), torch.randn(8192, 1024, device=device).to(torch.bfloat16)) is not None:
        raise AssertionError("dense_algo: a row count outside the table was not declined")
COMPONENT = Component(name="dense_algo", enabled=ENABLED, build=_build, self_test=_self_test)
def _declined(x, weight, bias=None):
    return None
def linear(x: torch.Tensor, weight: torch.Tensor, bias=None):
    return COMPONENT.call(_declined, x, weight, bias)
