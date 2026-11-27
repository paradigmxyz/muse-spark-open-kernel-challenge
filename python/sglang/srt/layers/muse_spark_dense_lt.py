# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
# The fixed-plan form follows keell0renz/muse-open-kernel-challenge (https://github.com/keell0renz/muse-open-kernel-challenge), Copyright 2026 keell0renz, Apache License 2.0.
# The o and pooler plans match LT_PIN in vjeux/okc-2026 (https://github.com/vjeux/okc-2026), Copyright vjeux, Apache License 2.0; the picks were measured on an H200 for these three shapes.
"""Fixed cuBLASLt plans for three BF16 GEMMs of Muse Spark at exactly T = 16,384 tokens (the default prefill chunk).

The library's heuristic picks a plan per call; for these three shapes a fixed plan measured 2.5 to 6.5% faster on an H200 with
bit-identical output, so the plan is a constant here. It runs by ctypes on the cuBLASLt torch loaded: no compile, no search at
run time, no weights moved, no copies. Reach: 2-D BF16 x and weight, contiguous, 256-byte aligned, no bias, at exactly the three
(T, N, K) below; everything else returns None and the caller runs F.linear as before. Warmup runs once per process at the first
matching GEMM: it opens the library, checks each plan (AlgoCheck) and runs it once against F.linear on random data at its own
shape (rel L2 <= _DLT_SELF_TEST_REL, or that plan is off). Every failure turns the module or that plan off with one log line.
"""
import ctypes as _dlt_c
import logging
import threading as _dlt_threading

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# (T, N, K) of y[T, N] = x[T, K] @ weight[N, K]^T: (GEMM, plan as algo id / tile / stages / split-K / reduction / swizzle / custom / cluster).
DLT_PICKS = {
    (16384, 8192, 1024): ("o", "a66/t201/s35/k1/r0/w0/c2/cl5"),
    (16384, 4096, 8192): ("pooler", "a66/t29/s35/k1/r0/w0/c1/cl3"),
    (16384, 8192, 4096): ("unpooler", "a66/t197/s35/k1/r0/w0/c2/cl5"),
}
_DLT_SONAMES = ("libcublasLt.so.12", "libcublasLt.so.13", "libcublasLt.so.11", "libcublasLt.so")
_DLT_NOLOAD = 6        # RTLD_NOW | RTLD_NOLOAD: the copy torch loaded comes first
_DLT_COMPUTE_32F, _DLT_R_32F, _DLT_R_16BF = 68, 0, 14
_DLT_DESC_TRANSA, _DLT_DESC_TRANSB, _DLT_OP_T, _DLT_OP_N, _DLT_PREF_MAX_WS = 3, 4, 1, 0, 1
_DLT_WS_MAX = 64 << 20  # bytes; AlgoCheck says what a plan really needs
_DLT_REQ = 32           # heuristic entries asked for: the measurement that found the picks asked this many
_DLT_ALIGN = 256        # on every pointer: the form the picks were timed in
_DLT_SELF_TEST_REL = 1e-3  # the warmup self-test's bar on rel L2 against F.linear (BF16 outputs; the plans read bitwise on an H200)
# In the order the picks print; a, the algo id, is read-only after AlgoInit.
_DLT_ATTRS = (("a", 0, _dlt_c.c_int32), ("t", 1, _dlt_c.c_uint32), ("s", 6, _dlt_c.c_uint32), ("k", 2, _dlt_c.c_int32),
              ("r", 3, _dlt_c.c_uint32), ("w", 4, _dlt_c.c_uint32), ("c", 5, _dlt_c.c_uint32), ("cl", 8, _dlt_c.c_uint16))


class _DltAlgo(_dlt_c.Structure):
    _fields_ = [("data", _dlt_c.c_uint64 * 8)]


class _DltResult(_dlt_c.Structure):
    _fields_ = [("algo", _DltAlgo), ("workspaceSize", _dlt_c.c_size_t), ("state", _dlt_c.c_int),
                ("wavesCount", _dlt_c.c_float), ("reserved", _dlt_c.c_int * 4)]


_DLT_P, _DLT_I, _DLT_Z = _dlt_c.c_void_p, _dlt_c.c_int, _dlt_c.c_size_t
_DLT_PP, _DLT_AP, _DLT_RP = _dlt_c.POINTER(_DLT_P), _dlt_c.POINTER(_DltAlgo), _dlt_c.POINTER(_DltResult)
_DLT_SIGS = {
    "cublasLtCreate": [_DLT_PP],
    "cublasLtMatmulDescCreate": [_DLT_PP, _DLT_I, _DLT_I],
    "cublasLtMatmulDescSetAttribute": [_DLT_P, _DLT_I, _DLT_P, _DLT_Z],
    "cublasLtMatrixLayoutCreate": [_DLT_PP, _DLT_I, _dlt_c.c_uint64, _dlt_c.c_uint64, _dlt_c.c_int64],
    "cublasLtMatmulPreferenceCreate": [_DLT_PP],
    "cublasLtMatmulPreferenceSetAttribute": [_DLT_P, _DLT_I, _DLT_P, _DLT_Z],
    "cublasLtMatmulPreferenceDestroy": [_DLT_P],
    "cublasLtMatmulAlgoGetHeuristic": [_DLT_P] * 7 + [_DLT_I, _DLT_RP, _dlt_c.POINTER(_DLT_I)],
    "cublasLtMatmulAlgoInit": [_DLT_P] + [_DLT_I] * 7 + [_DLT_AP],
    "cublasLtMatmulAlgoConfigSetAttribute": [_DLT_AP, _DLT_I, _DLT_P, _DLT_Z],
    "cublasLtMatmulAlgoConfigGetAttribute": [_DLT_AP, _DLT_I, _DLT_P, _DLT_Z, _dlt_c.POINTER(_DLT_Z)],
    "cublasLtMatmulAlgoCheck": [_DLT_P] * 6 + [_DLT_AP, _DLT_RP],
    "cublasLtMatmul": [_DLT_P] * 12 + [_DLT_AP, _DLT_P, _DLT_Z, _DLT_P],
}
_DLT = {"ran": False, "why": "warmup not run", "lib": None, "soname": "", "handle": None, "desc": None, "alpha": _dlt_c.c_float(1.0),
        "beta": _dlt_c.c_float(0.0), "plans": {}, "off": {}, "ws": None, "seen": {}}
_DLT_LOCK = _dlt_threading.Lock()


def _dlt_call(name, *args):
    code = getattr(_DLT["lib"], name)(*args)
    if code:
        raise RuntimeError(f"{name} status {code}")


def _dlt_open():
    """The library, its calls and the one descriptor (FP32 compute, T x N); raises on anything missing."""
    lib = None
    for mode in (_DLT_NOLOAD, _dlt_c.RTLD_GLOBAL):
        for soname in _DLT_SONAMES:
            if lib is None:
                try:
                    lib, _DLT["soname"] = _dlt_c.CDLL(soname, mode=mode), soname + (" loaded" if mode == _DLT_NOLOAD else " opened")
                except OSError:
                    pass
    if lib is None:
        raise RuntimeError("no libcublasLt")
    for name, sig in _DLT_SIGS.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = sig, _DLT_I
    _DLT["lib"] = lib
    handle, desc = _DLT_P(), _DLT_P()
    _dlt_call("cublasLtCreate", _dlt_c.byref(handle))
    _dlt_call("cublasLtMatmulDescCreate", _dlt_c.byref(desc), _DLT_COMPUTE_32F, _DLT_R_32F)
    for attr, op in ((_DLT_DESC_TRANSA, _DLT_OP_T), (_DLT_DESC_TRANSB, _DLT_OP_N)):
        box = _DLT_I(op)
        _dlt_call("cublasLtMatmulDescSetAttribute", desc, attr, _dlt_c.byref(box), _dlt_c.sizeof(box))
    _DLT["handle"], _DLT["desc"] = handle, desc


def _dlt_text(algo):
    """An algorithm's attributes, as the picks print them."""
    parts = []
    for tag, attr, ctype in _DLT_ATTRS:
        value, written = ctype(), _DLT_Z()
        _dlt_call("cublasLtMatmulAlgoConfigGetAttribute", _dlt_c.byref(algo), attr, _dlt_c.byref(value), _dlt_c.sizeof(value), _dlt_c.byref(written))
        parts.append(f"{tag}{value.value}")
    return "/".join(parts)


def _dlt_heuristic(layouts, pick):
    """The heuristic's entry whose attributes equal the pick, or None."""
    pref, max_ws = _DLT_P(), _dlt_c.c_uint64(_DLT_WS_MAX)
    _dlt_call("cublasLtMatmulPreferenceCreate", _dlt_c.byref(pref))
    _dlt_call("cublasLtMatmulPreferenceSetAttribute", pref, _DLT_PREF_MAX_WS, _dlt_c.byref(max_ws), _dlt_c.sizeof(max_ws))
    results, got = (_DltResult * _DLT_REQ)(), _DLT_I()
    code = _DLT["lib"].cublasLtMatmulAlgoGetHeuristic(_DLT["handle"], _DLT["desc"], *layouts, layouts[2], pref, _DLT_REQ, results, _dlt_c.byref(got))
    _DLT["lib"].cublasLtMatmulPreferenceDestroy(pref)
    for i in range(0 if code else got.value):
        if not results[i].state and _dlt_text(results[i].algo) == pick:
            return _DltAlgo.from_buffer_copy(results[i].algo)
    return None


def _dlt_init(pick):
    """AlgoInit and the pick's attributes."""
    values, algo = [int(part.lstrip("atskrwcl")) for part in pick.split("/")], _DltAlgo()
    _dlt_call("cublasLtMatmulAlgoInit", _DLT["handle"], _DLT_COMPUTE_32F, _DLT_R_32F, _DLT_R_16BF, _DLT_R_16BF, _DLT_R_16BF, _DLT_R_16BF, values[0], _dlt_c.byref(algo))
    for (_, attr, ctype), value in list(zip(_DLT_ATTRS, values))[1:]:
        box = ctype(value)
        _dlt_call("cublasLtMatmulAlgoConfigSetAttribute", _dlt_c.byref(algo), attr, _dlt_c.byref(box), _dlt_c.sizeof(box))
    return algo


def dlt_plan(T, N, K, pick):
    """One problem's plan, or raises. Either way AlgoCheck passes it and says its workspace."""
    layouts = []
    for rows, cols, ld in ((K, N, K), (K, T, K), (N, T, N)):  # weight, x, y: row-major, so each is column-major transposed
        layout = _DLT_P()
        _dlt_call("cublasLtMatrixLayoutCreate", _dlt_c.byref(layout), _DLT_R_16BF, rows, cols, ld)
        layouts.append(layout)
    algo, via = _dlt_heuristic(layouts, pick), "heuristic"
    if algo is None:
        algo, via = _dlt_init(pick), "init"
    checked = _DltResult()
    _dlt_call("cublasLtMatmulAlgoCheck", _DLT["handle"], _DLT["desc"], *layouts, layouts[2], _dlt_c.byref(algo), _dlt_c.byref(checked))
    text = _dlt_text(algo)
    if text != pick:
        raise RuntimeError(f"the plan reads {text}")
    if checked.workspaceSize > _DLT_WS_MAX:
        raise RuntimeError(f"workspace {checked.workspaceSize} B")
    return {"pick": pick, "via": via, "algo": algo, "layouts": tuple(layouts), "ws": checked.workspaceSize}


def _dlt_self_test(key, plan, ws, device):
    """The plan against F.linear on random BF16 data at its own shape: None when rel L2 <= _DLT_SELF_TEST_REL, else why."""
    T, N, K = key
    gen = torch.Generator(device=device).manual_seed(0)
    x = torch.randn((T, K), dtype=torch.bfloat16, device=device, generator=gen)
    w = torch.randn((N, K), dtype=torch.bfloat16, device=device, generator=gen) / K ** 0.5
    y, why = dlt_run(x, w, plan, ws)
    if why is not None:
        return f"self-test launch: {why}"
    ref = F.linear(x, w)
    torch.cuda.synchronize(device)
    ref32 = ref.float()
    rel = (y.float() - ref32).norm().item() / max(ref32.norm().item(), 1e-30)
    same = int((y == ref).sum().item())
    logger.info("muse_spark_dense_lt T=%d %s self-test: rel %.2e, bitwise %d of %d", T, DLT_PICKS[key][0], rel, same, y.numel())
    return None if rel <= _DLT_SELF_TEST_REL else f"self-test rel {rel:.2e} > {_DLT_SELF_TEST_REL}"


def _dlt_warm(device):
    try:
        _dlt_open()
        plans = {}
        for key, (name, pick) in DLT_PICKS.items():
            try:
                plans[key] = dlt_plan(*key, pick)
            except Exception as ex:  # noqa: BLE001
                _DLT["off"][key] = f"plan {ex!r}"[:120]
                logger.warning("muse_spark_dense_lt T=%d %s off: %s", key[0], name, _DLT["off"][key])
        if not plans:
            raise RuntimeError("no plan")
        ws = torch.empty(max([_DLT_ALIGN] + [p["ws"] for p in plans.values()]), dtype=torch.uint8, device=device)
        if ws.data_ptr() % _DLT_ALIGN:
            raise RuntimeError(f"workspace at {ws.data_ptr() % _DLT_ALIGN} mod {_DLT_ALIGN}")
        for key in list(plans):
            why = _dlt_self_test(key, plans[key], ws, device)
            if why is not None:
                _DLT["off"][key] = why
                plans.pop(key)
                logger.warning("muse_spark_dense_lt T=%d %s off: %s", key[0], DLT_PICKS[key][0], why)
        if not plans:
            raise RuntimeError("every plan failed its self-test")
        _DLT["ws"], _DLT["plans"] = ws, plans
        logger.info("muse_spark_dense_lt on: %s, plans %s, workspace %d B", _DLT["soname"],
                    " ".join(f"{DLT_PICKS[k][0]}:{p['via']}" for k, p in plans.items()), ws.numel())
    except Exception as ex:  # noqa: BLE001
        _DLT["why"], _DLT["plans"] = f"{ex!r}"[:160], {}
        logger.warning("muse_spark_dense_lt off: %s", _DLT["why"])


def dlt_warmup(device):
    """Once per process. Off with one line on any failure; a plan that fails turns only its GEMM off. -> how many plans are on."""
    with _DLT_LOCK:
        if not _DLT["ran"]:
            _DLT["ran"] = True
            _dlt_warm(device)
    return len(_DLT["plans"])


def dlt_run(x, weight, plan, workspace):
    """One launch on the current stream, captured or not. -> (BF16 output, None), or (None, why) with nothing launched."""
    y = torch.empty((x.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=x.device)
    if y.data_ptr() % _DLT_ALIGN:
        return None, f"y%{_DLT_ALIGN}={y.data_ptr() % _DLT_ALIGN}"
    a, b, c = plan["layouts"]
    code = _DLT["lib"].cublasLtMatmul(_DLT["handle"], _DLT["desc"], _dlt_c.byref(_DLT["alpha"]), weight.data_ptr(), a, x.data_ptr(), b, _dlt_c.byref(_DLT["beta"]),
                                      y.data_ptr(), c, y.data_ptr(), c, _dlt_c.byref(plan["algo"]), workspace.data_ptr(), plan["ws"], torch.cuda.current_stream().cuda_stream)
    return (None, f"status {code}") if code else (y, None)


def _dlt_why(x, weight, bias):
    if bias is not None:
        return "bias"
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return f"dtype {x.dtype} {weight.dtype}"
    if not x.is_contiguous() or not weight.is_contiguous():
        return "not contiguous"
    if x.device != _DLT["ws"].device or weight.device != _DLT["ws"].device:
        return f"device {x.device} {weight.device}"
    for tag, t in (("x", x), ("w", weight)):
        if t.data_ptr() % _DLT_ALIGN:
            return f"{tag}%{_DLT_ALIGN}={t.data_ptr() % _DLT_ALIGN}"
    return None


def dlt_path(key, x, weight, bias):
    """-> (y, "PIN plan"), or (None, "FALL why") with nothing launched."""
    plan = _DLT["plans"].get(key)
    why = _DLT["off"].get(key, _DLT["why"]) if plan is None else _dlt_why(x, weight, bias)
    if why is not None:
        return None, f"FALL {why}"
    y, why = dlt_run(x, weight, plan, _DLT["ws"])
    return (None, f"FALL {why}") if why else (y, f"PIN {plan['pick']}")


def gemm(x, weight, bias=None):
    """y[T, N] = x[T, K] @ weight[N, K]^T by its fixed plan, or None: the caller runs what it ran before. Decides on shapes, dtypes and addresses only."""
    if x.dim() != 2 or weight.dim() != 2 or x.shape[1] != weight.shape[1]:
        return None
    key = (x.shape[0], weight.shape[0], weight.shape[1])
    pick = DLT_PICKS.get(key)
    if pick is None or not x.is_cuda:
        return None
    if not _DLT["ran"]:
        dlt_warmup(x.device)
    y, path = dlt_path(key, x, weight, bias)
    seen = _DLT["seen"].setdefault(pick[0], {})
    seen[path] = seen.get(path, 0) + 1
    if seen[path] == 1:  # one line per GEMM and path, at its first use; later calls take the same path silently
        logger.info("muse_spark_dense_lt T=%d %s %s", key[0], pick[0], path)
    return y
