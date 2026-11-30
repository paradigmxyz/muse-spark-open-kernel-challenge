# Original-layout projection wrappers from jsaurabh's published candidate45.
# Official job bacd9b83d3604b53; source SHA256:
# 9b7e7d0f6dd6c04738094a1690e8de2ed52279c7ee18954fb2f3501cdb88f80c
# Changes: serving shape/library guards and weight-versioned metadata plans.
# Portions adapted from NathenFernandes/muse-bf16-proj, published v18.
# MIT License
#
# Copyright (c) 2026 Nathen Fernandes
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# Apache-2.0 terms are included in the repository LICENSE.



import ctypes as ct
import torch

P = ct.c_void_p
I = ct.c_int
Z = ct.c_size_t


class _LtAlgo(ct.Structure):
    _fields_ = [("data", ct.c_uint64 * 8)]


class _LtHeuristic(ct.Structure):
    _fields_ = [('algo', _LtAlgo), ('workspaceSize', Z), ('state', I), ('wavesCount', ct.c_float), ('reserved', I * 4)]


def _lt_check(status):
    if status:
        raise RuntimeError(f"cuBLASLt status {status}")


class _LtLibrary:

    def __init__(self):
        self.lib = ct.CDLL("libcublasLt.so.13")
        self.runtime = ct.CDLL("libcudart.so.13")
        self.runtime.cudaSetDevice.argtypes = [I]
        self.runtime.cudaSetDevice.restype = I
        signatures = {
            "cublasLtMatmulAlgoCheck": [P, P, P, P, P, P, ct.POINTER(_LtAlgo), ct.POINTER(_LtHeuristic)],
            "cublasLtCreate": [ct.POINTER(P)],
            "cublasLtDestroy": [P],
            "cublasLtMatmulDescCreate": [ct.POINTER(P), I, I],
            "cublasLtMatmulDescDestroy": [P],
            "cublasLtMatmulDescSetAttribute": [P, I, P, Z],
            "cublasLtMatrixLayoutCreate": [ct.POINTER(P), I, ct.c_uint64, ct.c_uint64, ct.c_int64],
            "cublasLtMatrixLayoutDestroy": [P],
            "cublasLtMatmulPreferenceCreate": [ct.POINTER(P)],
            "cublasLtMatmulPreferenceDestroy": [P],
            "cublasLtMatmulPreferenceSetAttribute": [P, I, P, Z],
            "cublasLtMatmulAlgoGetHeuristic": [P, P, P, P, P, P, P, I, ct.POINTER(_LtHeuristic), ct.POINTER(I)],
            "cublasLtMatmul": [P, P, P, P, P, P, P, P, P, P, P, P, ct.POINTER(_LtAlgo), P, Z, P],
        }
        for name, args in signatures.items():
            fn = getattr(self.lib, name)
            fn.argtypes = args
            fn.restype = I
        self.lib.cublasLtGetVersion.argtypes = []
        self.lib.cublasLtGetVersion.restype = Z
        self.version = int(self.lib.cublasLtGetVersion())
        self.handle = P()
        _lt_check(self.lib.cublasLtCreate(ct.byref(self.handle)))

    def operation(self, m, n, k, wcol=False, flipped=False, max_workspace=128 * 1024 * 1024):
        return _PrefillOperation(self, m, n, k, wcol, flipped, max_workspace)


class _LtOperation:

    def __init__(self, library, m, n, k, wcol, flipped, max_workspace):
        self.owner = library
        self.lib = library.lib
        self.m = m
        self.n = n
        self.k = k
        self.wcol = wcol
        self.flipped = flipped
        self.desc = P()
        _lt_check(self.lib.cublasLtMatmulDescCreate(ct.byref(self.desc), 68, 0))
        if not flipped:
            ta, tb = (0 if wcol else 1, 0)
            adims = (n, k, n) if wcol else (k, n, k)
            bdims = (k, m, k)
            cdims = (n, m, n)
        else:
            ta, tb = (1, 1 if wcol else 0)
            adims = (k, m, k)
            bdims = (n, k, n) if wcol else (k, n, k)
            cdims = (m, n, m)
        for attr, value in ((3, ta), (4, tb)):
            v = I(value)
            _lt_check(self.lib.cublasLtMatmulDescSetAttribute(self.desc, attr, ct.byref(v), ct.sizeof(v)))
        self.layouts = []
        for dims in (adims, bdims, cdims, cdims):
            d = P()
            _lt_check(self.lib.cublasLtMatrixLayoutCreate(ct.byref(d), 14, *dims))
            self.layouts.append(d)
        self._select_algorithms(library, max_workspace)

    def _select_algorithms(self, library, max_workspace):
        self.pref = P()
        _lt_check(self.lib.cublasLtMatmulPreferenceCreate(ct.byref(self.pref)))
        ws = ct.c_uint64(max_workspace)
        _lt_check(self.lib.cublasLtMatmulPreferenceSetAttribute(self.pref, 1, ct.byref(ws), ct.sizeof(ws)))
        candidates = (_LtHeuristic * 64)()
        count = I()
        _lt_check(
            self.lib.cublasLtMatmulAlgoGetHeuristic(
                library.handle,
                self.desc,
                *self.layouts,
                self.pref,
                64,
                candidates,
                ct.byref(count),
            )
        )
        self.algorithms = [
            _LtHeuristic.from_buffer_copy(candidates[i])
            for i in range(count.value)
            if candidates[i].state == 0
        ]
        self.alpha = ct.c_float(1)
        self.beta = ct.c_float(0)

    def run(self, x, w, index=0, workspace=None):
        # A fresh caller thread may not have a current CUDA context yet.
        status = self.owner.runtime.cudaSetDevice(x.device.index)
        if status:
            raise RuntimeError(f"CUDA device status {status}")
        h = self.algorithms[index]
        shape = (self.n, self.m) if self.flipped else (self.m, self.n)
        if workspace is None:
            # One call-local allocation; workspace stays outside output bytes.
            nbytes = 2 * self.m * self.n
            offset = (nbytes + 255) // 256 * 256
            storage = torch.empty(offset + int(h.workspaceSize), device=x.device, dtype=torch.uint8)
            out = storage[:nbytes].view(torch.bfloat16).view(shape)
            workspace = storage[offset:]
        else:
            out = torch.empty(shape, device=x.device, dtype=torch.bfloat16)
        a, b = (x, w) if self.flipped else (w, x)
        ad, bd, cd, dd = self.layouts
        _lt_check(
            self.lib.cublasLtMatmul(
                self.owner.handle,
                self.desc,
                ct.byref(self.alpha),
                P(a.data_ptr()),
                ad,
                P(b.data_ptr()),
                bd,
                ct.byref(self.beta),
                P(out.data_ptr()),
                cd,
                P(out.data_ptr()),
                dd,
                ct.byref(h.algo),
                P(workspace.data_ptr()),
                workspace.numel(),
                P(torch.cuda.current_stream().cuda_stream),
            )
        )
        return out.T if self.flipped else out


class _LtBatchedOperation(_LtOperation):

    def __init__(
        self,
        library,
        m,
        n,
        k,
        batches,
        wcol=False,
        flipped=False,
        axis="n",
        max_workspace=128 * 1024 * 1024,
    ):
        self.owner = library
        self.lib = library.lib
        self.m = m
        self.n = n
        self.k = k
        self.wcol = wcol
        self.flipped = flipped
        self.desc = P()
        _lt_check(self.lib.cublasLtMatmulDescCreate(ct.byref(self.desc), 68, 0))
        bm, bn = (m, n // batches) if axis == "n" else (m // batches, n)
        wstride = bn * k if axis == "n" else 0
        xstride = 0 if axis == "n" else bm * k
        ostride = (bn * m if flipped else bn) if axis == "n" else bm if flipped else bm * n
        if not flipped:
            ta, tb = (0 if wcol else 1, 0)
            adims = (bn, k, bn) if wcol else (k, bn, k)
            bdims = (k, bm, k)
            cdims = (bn, bm, n)
            strides = (wstride, xstride, ostride, ostride)
        else:
            ta, tb = (1, 1 if wcol else 0)
            adims = (k, bm, k)
            bdims = (bn, k, bn) if wcol else (k, bn, k)
            cdims = (bm, bn, m)
            strides = (xstride, wstride, ostride, ostride)
        for attr, value in ((3, ta), (4, tb)):
            v = I(value)
            _lt_check(self.lib.cublasLtMatmulDescSetAttribute(self.desc, attr, ct.byref(v), ct.sizeof(v)))
        self.lib.cublasLtMatrixLayoutSetAttribute.argtypes = [P, I, P, Z]
        self.lib.cublasLtMatrixLayoutSetAttribute.restype = I
        self.layouts = []
        for dims, stride in zip((adims, bdims, cdims, cdims), strides):
            d = P()
            _lt_check(self.lib.cublasLtMatrixLayoutCreate(ct.byref(d), 14, *dims))
            batch = I(batches)
            offset = ct.c_int64(stride)
            _lt_check(self.lib.cublasLtMatrixLayoutSetAttribute(d, 5, ct.byref(batch), 4))
            _lt_check(self.lib.cublasLtMatrixLayoutSetAttribute(d, 6, ct.byref(offset), 8))
            self.layouts.append(d)
        self._select_algorithms(library, max_workspace)


# Serving policy derived from the published original-layout projection path.
# Plans and library handles are metadata; output/workspace remain call-local.
from functools import lru_cache


class _ServingPoolerOperation(_LtBatchedOperation):
    def __del__(self):
        # Descriptor ownership is local to the plan, including partial setup.
        try:
            lib = getattr(self, "lib", None)
            if lib is None:
                return
            for layout in getattr(self, "layouts", ()):
                if layout:
                    lib.cublasLtMatrixLayoutDestroy(layout)
            pref = getattr(self, "pref", None)
            if pref:
                lib.cublasLtMatmulPreferenceDestroy(pref)
            desc = getattr(self, "desc", None)
            if desc:
                lib.cublasLtMatmulDescDestroy(desc)
        except Exception:
            pass


@lru_cache(maxsize=None)
def _serving_library(device_index):
    try:
        with torch.cuda.device(device_index):
            library = _LtLibrary()
    except (OSError, RuntimeError):
        return None
    if library.version != 130101:
        return None
    library.pooler_templates = {}
    for tokens, index in ((128, 1),):
        probe = _ServingPoolerOperation(library, tokens, 4096, 8192, 4, max_workspace=128 * 1024 * 1024)
        if len(probe.algorithms) <= index:
            return None
        library.pooler_templates[tokens] = _LtHeuristic.from_buffer_copy(probe.algorithms[index])
    return library


def _weight_version(weight):
    try:
        return weight._version
    except RuntimeError:
        return None


def try_pooler(x, layer):
    """Return None outside the measured original-layout H200 projection path."""
    weight = layer.weight
    if (
        x.ndim != 2
        or x.shape[1] != 8192
        or not 96 <= x.shape[0] <= 128
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or not x.is_contiguous()
        or x.data_ptr() % 256
        or weight.shape != (4096, 8192)
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or weight.data_ptr() % 256
        or weight.device != x.device
        or layer.bias is not None
        or torch.cuda.current_device() != x.device.index
    ):
        return None
    key = (weight.data_ptr(), _weight_version(weight), weight.device)
    entry = getattr(layer, "_official_pooler_lt_entry", None)
    if entry is None or entry[0] != key:
        if torch.cuda.is_current_stream_capturing():
            return None
        props = torch.cuda.get_device_properties(x.device)
        if (props.major, props.minor) != (9, 0) or "H200" not in props.name:
            library = None
        else:
            library = _serving_library(x.device.index)
        state = dict(library=library, plans={})
        layer._official_pooler_lt_entry = (key, state)
    else:
        state = entry[1]
    if state["library"] is None:
        return None
    m = x.shape[0]
    if m not in state["plans"]:
        if torch.cuda.is_current_stream_capturing():
            return None
        try:
            op = _ServingPoolerOperation(state['library'], m, 4096, 8192, 4, max_workspace=128 * 1024 * 1024)
        except RuntimeError:
            state["plans"][m] = None
            return None
        template = state["library"].pooler_templates[128]
        checked = _LtHeuristic.from_buffer_copy(template)
        # Official API validates this fixed configuration against every actual
        # shape/stride. It updates workspace/waves; the algo field stays intact.
        rc = op.lib.cublasLtMatmulAlgoCheck(
            op.owner.handle,
            op.desc,
            *op.layouts,
            ct.byref(checked.algo),
            ct.byref(checked),
        )
        if rc or checked.state or checked.workspaceSize:
            state["plans"][m] = None
        else:
            op.algorithms = [checked]
            state["plans"][m] = (op, 0)
    plan = state["plans"][m]
    if plan is None:
        return None
    return plan[0].run(x, weight, plan[1])


# Original-layout kernels from published BF16 projection candidate45,
# official job bacd9b83d3604b53. The complete attribution notices above apply.
import triton as tr
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@tr.jit
def _gemv(
    X, W, P, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, S: tl.constexpr
):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    s = 0
    k = tl.arange(0, BK)
    x = tl.load(X + k, k < K, 0).to(tl.float32)
    w = tl.load(W + n[:, None] * K + k[None, :], (n[:, None] < N) & (k[None, :] < K), 0).to(tl.float32)
    acc = tl.sum(w * x[None, :], axis=1)
    tl.store(P + s * N + n, acc, n < N)


@tr.jit
def _reduce(P, Y, SIZE: tl.constexpr, S: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    s = tl.arange(0, S)
    v = tl.load(P + s[:, None] * SIZE + i[None, :], i[None, :] < SIZE, 0)
    tl.store(Y + i, tl.sum(v, axis=0), i < SIZE)


@tr.jit
def _tma_flipped(
    XD,
    WD,
    LD,
    P,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    S: tl.constexpr,
    ROUTER: tl.constexpr,
):
    pn = tl.program_id(0)
    pm = tl.program_id(1)
    split = tl.program_id(2)
    acc = tl.zeros((BN, BM), tl.float32)
    if ROUTER:
        low = tl.zeros((BN, BM), tl.float32)
    for block in range(tr.cdiv(K, BK * S)):
        offset = (block * S + split) * BK
        w = WD.load([pn * BN, offset])
        x = XD.load([pm * BM, offset])
        acc = tl.dot(w, x.T, acc)
        if ROUTER:
            lo = LD.load([pn * BN, offset])
            low = tl.dot(lo, x.T, low)
    if ROUTER:
        acc += low
    n = pn * BN + tl.arange(0, BN)
    m = pm * BM + tl.arange(0, BM)
    tl.store(P + split * M * N + m[None, :] * N + n[:, None], acc, (m[None, :] < M) & (n[:, None] < N))


def _tma_run(x, w, lo, m, n, k, bm, bn, bk, splits, router):
    out = torch.empty((m, n), device=x.device, dtype=torch.float32 if router else torch.bfloat16)
    temp = out if splits == 1 else torch.empty((splits, m, n), device=x.device, dtype=torch.float32)
    xd = TensorDescriptor.from_tensor(x, [bm, bk])
    wd = TensorDescriptor.from_tensor(w[:n], [bn, bk])
    ld = TensorDescriptor.from_tensor(lo[:n], [bn, bk]) if router else wd
    _tma_flipped[tr.cdiv(n, bn), tr.cdiv(m, bm), splits](
        xd, wd, ld, temp, m, n, k, bm, bn, bk, splits, router, num_warps=4, num_stages=3
    )
    if splits > 1:
        rb, rw = (
            (32, 1)
            if router and m <= 16
            else (32, 4) if router and m <= 64 else (128, 1) if router else (256, 4)
        )
        _reduce[tr.cdiv(m * n, rb),](temp, out, m * n, splits, rb, num_warps=rw)
    return out


@gluon.jit
def _router_vector(
    X,
    W,
    Y,
    N: gl.constexpr,
    K: gl.constexpr,
    BN: gl.constexpr,
    BK: gl.constexpr,
    WR: gl.constexpr,
    V: gl.constexpr,
):
    layout: gl.constexpr = gl.BlockedLayout([1, V], [1, 32], [WR, gl.num_warps() // WR], [1, 0])
    n = gl.program_id(0) * BN + gl.arange(0, BN, layout=gl.SliceLayout(1, layout))
    k = gl.arange(0, BK, layout=gl.SliceLayout(0, layout))
    w = gl.load(W + n[:, None] * K + k[None, :], (n[:, None] < N) & (k[None, :] < K), 0).to(gl.float32)
    x = gl.load(X + k, k < K, 0).to(gl.float32)
    val = gl.sum(w * x[None, :], axis=1)
    val = gl.convert_layout(val, gl.SliceLayout(1, layout))
    gl.store(Y + n, val, n < N)


# Original-layout small-token tactics, measured against the H200 dispatcher.
# Kernel definitions above are unchanged subsets of the published projection
# source. No weights, inputs, outputs or tensor descriptors are cached here.
_DENSE_PREPARED = set()


@lru_cache(maxsize=None)
def _dense_h200(device_index):
    return torch.cuda.get_device_capability(device_index) == (9, 0) and "H200" in torch.cuda.get_device_name(device_index)


def try_original(x, weight, bias=None):
    """Original-weight BF16 matmul, or None for the stock dispatcher."""
    if (
        bias is not None
        or x.ndim != 2
        or weight.ndim != 2
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or x.device != weight.device
        or x.shape[1] != weight.shape[1]
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or x.data_ptr() % 16
        or weight.data_ptr() % 16
        or x.requires_grad
        or weight.requires_grad
        or torch.compiler.is_compiling()
    ):
        return None
    m, k = x.shape
    n = weight.shape[0]
    shape = (n, k)
    if m >= 1024:
        return _try_prefill(x, weight, m, n, k)
    if m == 1:
        if shape == (2304, 8192):
            kind, bn, warps = "vector", 1, 4
        elif shape == (8192, 1024):
            kind, bn, warps = "gemv", 2, 4
        elif shape in ((4096, 8192), (1024, 4096)):
            kind, bn, warps = "gemv", 1, 8
        else:
            return None
    elif 2 <= m <= 8 and shape in ((2304, 8192), (1024, 4096)):
        kind, bn, warps = "tma", 64, 4
    else:
        return None
    if not _dense_h200(x.device.index):
        return None
    key = (x.device.index, m, n, k, kind, bn, warps)
    if torch.cuda.is_current_stream_capturing() and key not in _DENSE_PREPARED:
        return None
    if kind == "tma":
        out = _tma_run(x, weight, weight, m, n, k, 16, bn, 128 if n == 2304 else 256, 8, False)
    else:
        out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        if kind == "vector":
            _router_vector[(tr.cdiv(n, bn),)](x, weight, out, n, k, bn, k, 1, 4, num_warps=warps)
        else:
            _gemv[(tr.cdiv(n, bn),)](x, weight, out, n, k, bn, k, 1, num_warps=warps)
    if not torch.cuda.is_current_stream_capturing():
        _DENSE_PREPARED.add(key)
    return out


from threading import RLock

_PREFILL_PLANS = {}
_PREFILL_LOCK = RLock()


class _PrefillOperation(_LtOperation):
    __del__ = _ServingPoolerOperation.__del__


def _prefill_plan(device, m, n, k):
    library = _serving_library(device)
    if library is None:
        return None
    op = _PrefillOperation(library, m, n, k, False, False, 128 * 1024 * 1024)
    cfg = library.lib.cublasLtMatmulAlgoConfigGetAttribute
    cap = library.lib.cublasLtMatmulAlgoCapGetAttribute
    for fn in (cfg, cap):
        fn.argtypes = [ct.POINTER(_LtAlgo), I, P, Z, ct.POINTER(Z)]
        fn.restype = I

    def attribute(fn, algo, key, dtype):
        value, size = dtype(), Z()
        status = fn(ct.byref(algo), key, ct.byref(value), ct.sizeof(value), ct.byref(size))
        return None if status else value.value

    eligible = []
    for i, h in enumerate(op.algorithms):
        flags = attribute(cap, h.algo, 15, ct.c_uint64)
        if (flags is not None and flags & 65280 == 512
                and attribute(cfg, h.algo, 2, I) in (0, 1)
                and attribute(cfg, h.algo, 3, ct.c_uint32) == 0):
            eligible.append(i)
    if 0 not in eligible:
        return None
    with torch.cuda.device(device):
        probe = torch.full((m, k), .125, device=device, dtype=torch.bfloat16)
        weight = torch.full((n, k), .125, device=device, dtype=torch.bfloat16)
        flush = torch.ones(32 * 1024 * 1024, device=device)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

        def measure(index):
            for _ in range(2):
                op.run(probe, weight, index=index)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = op.run(probe, weight, index=index)
            times = []
            for _ in range(3):
                flush.sum()
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end))
            return sorted(times)[1]

        baseline = measure(0)
        best, index = min((measure(i), i) for i in eligible)
    # Allow 10us for eager dispatch.
    return (op, index) if best < .98 * baseline and baseline - best > .01 and index else None


def _try_prefill(x, weight, m, n, k):
    key = (x.device.index, m, n, k)
    entry = _PREFILL_PLANS.get(key, False)
    if entry is None:
        return None
    if 2 * (m * (k + n) + n * k) > 512 * 1024 * 1024:
        return None
    device = key[0]
    if (x.data_ptr() % 256 or weight.data_ptr() % 256
            or torch.cuda.current_device() != device or not _dense_h200(device)):
        return None
    if entry is False:
        if torch.cuda.is_current_stream_capturing():
            return None
        with _PREFILL_LOCK:
            if key not in _PREFILL_PLANS:
                if len(_PREFILL_PLANS) >= 128:
                    _PREFILL_PLANS.pop(next(iter(_PREFILL_PLANS)))
                try:
                    _PREFILL_PLANS[key] = _prefill_plan(*key)
                except RuntimeError:
                    _PREFILL_PLANS[key] = None
            entry = _PREFILL_PLANS[key]
    return None if entry is None else entry[0].run(x, weight, index=entry[1])
