# okc: problem=muse_bf16_proj
# One decoder layer of Muse Spark Open on one H200 (TP8 / EP8), as one file: SGLang's computation with faster
# kernels for every stage (attention, projections, router, experts, boundaries). Built from muse_decode_layer/src/
# by muse_decode_layer/build.py; src/README.md is the design document.
# Team bigboateng's judged solution, from https://github.com/operatorstack/open-kernel-challenge-solutions
# (MIT, below; the SGLang-derived parts listed in that repository's NOTICE stay under Apache-2.0).
#
# MIT License
#
# Copyright (c) 2026 bigboateng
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
from typing import TypedDict

import torch

import triton

import triton.language as tl

from triton.experimental import gluon

import triton.experimental.gluon.language as gl

from triton.experimental.gluon.language.nvidia.ampere import async_copy as gcp

from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared, warpgroup_mma

from triton.experimental.gluon.language.nvidia.hopper import mbarrier as hmbar, tma as htma  # TMA-fed _w2

from triton.experimental.gluon.nvidia.hopper import TensorDescriptor as _GTD

from triton.tools.tensor_descriptor import TensorDescriptor as _TTD  # TMA-fed swap GEMM

HIDDEN = 8192

UNPOOL_SLICE = HIDDEN // 8

_PDL = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9

_PDL_KW = {"USE_PDL": True, "launch_pdl": True} if _PDL else {}

import ctypes, glob, hashlib, os, sys, time  # noqa: E401,E402

_LIBS = {}

def _nvrtc():
    if "nvrtc" not in _LIBS:
        cands = []
        for p in sys.path:  # torch's pip dependency first: it matches torch's CUDA
            cands += sorted(glob.glob(os.path.join(p, "nvidia", "cuda_nvrtc", "lib", "libnvrtc.so*")))
        home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"
        cands += sorted(glob.glob(os.path.join(home, "lib64", "libnvrtc.so*")))
        cands += ["libnvrtc.so.12", "libnvrtc.so.13", "libnvrtc.so"]
        err = None
        for c in cands:
            if "builtins" in c:
                continue
            try:
                lib = ctypes.CDLL(c)
                lib.nvrtcGetErrorString.restype = ctypes.c_char_p
                _LIBS["nvrtc"] = lib
                _LIBS["nvrtc_path"] = c
                break
            except OSError as ex:
                err = ex
        else:
            raise RuntimeError(f"libnvrtc not found ({err})")
    return _LIBS["nvrtc"]

def _cuda():
    if "cuda" not in _LIBS:
        lib = ctypes.CDLL("libcuda.so.1")
        lib.cuGetErrorString.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        _LIBS["cuda"] = lib
    return _LIBS["cuda"]

def _ck(res, what):
    if res != 0:
        s = ctypes.c_char_p()
        _cuda().cuGetErrorString(res, ctypes.byref(s))
        raise RuntimeError(f"{what}: CUDA error {res} ({s.value.decode() if s.value else '?'})")

def _nck(res, what, prog=None):
    if res != 0:
        msg = _nvrtc().nvrtcGetErrorString(res).decode()
        log = _prog_log(prog) if prog is not None else ""
        raise RuntimeError(f"{what}: NVRTC error {res} ({msg})\n{log}")

def _prog_log(prog):
    n = ctypes.c_size_t()
    _nvrtc().nvrtcGetProgramLogSize(prog, ctypes.byref(n))
    buf = ctypes.create_string_buffer(n.value)
    _nvrtc().nvrtcGetProgramLog(prog, buf)
    return buf.value.decode(errors="replace")

def _ensure_context():
    """The driver API acts on the calling thread's current context: torch's primary context. Once per process (the
    first call may launch a tiny kernel to initialize CUDA; never inside a captured call)."""
    if _LIBS.get("ctx_ok"):
        return
    torch.cuda.current_device()
    torch.zeros(1, device="cuda")  # the runtime has made the primary context current
    ctx = ctypes.c_void_p()
    _ck(_cuda().cuCtxGetCurrent(ctypes.byref(ctx)), "cuCtxGetCurrent")
    if not ctx.value:
        dev = ctypes.c_int()
        _ck(_cuda().cuDeviceGet(ctypes.byref(dev), torch.cuda.current_device()), "cuDeviceGet")
        _ck(_cuda().cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), "cuDevicePrimaryCtxRetain")
        _ck(_cuda().cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
    _LIBS["ctx_ok"] = True

def compile_cubin(source, name="kernel.cu", options=(), arch="sm_90a"):
    """NVRTC: CUDA C++ source -> (cubin bytes, ptxas / NVRTC log)."""
    lib = _nvrtc()
    prog = ctypes.c_void_p()
    _nck(lib.nvrtcCreateProgram(ctypes.byref(prog), source.encode(), name.encode(), 0, None, None),
         "nvrtcCreateProgram")
    opts = [f"--gpu-architecture={arch}", "--std=c++17", "-default-device", "--ptxas-options=-v",
            "-DNVRTC_BUILD=1", *options]
    arr = (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts])
    res = lib.nvrtcCompileProgram(prog, len(opts), arr)
    log = _prog_log(prog)
    if res != 0:
        lib.nvrtcDestroyProgram(ctypes.byref(prog))
        raise RuntimeError(f"NVRTC compile of {name} failed ({lib.nvrtcGetErrorString(res).decode()}):\n{log}")
    n = ctypes.c_size_t()
    _nck(lib.nvrtcGetCUBINSize(prog, ctypes.byref(n)), "nvrtcGetCUBINSize")
    buf = ctypes.create_string_buffer(n.value)
    _nck(lib.nvrtcGetCUBIN(prog, buf), "nvrtcGetCUBIN")
    lib.nvrtcDestroyProgram(ctypes.byref(prog))
    return buf.raw, log

class Function:
    def __init__(self, module, name, handle):
        self.module, self.name, self.handle = module, name, handle

    def attr(self, which):
        """cuFuncGetAttribute: 0 max threads, 1 static smem, 3 local bytes (spills), 4 num regs (CU_FUNC_ATTRIBUTE_*)."""
        v = ctypes.c_int()
        _ck(_cuda().cuFuncGetAttribute(ctypes.byref(v), which, self.handle), "cuFuncGetAttribute")
        return v.value

    @property
    def num_regs(self):
        return self.attr(4)

    @property
    def local_bytes(self):
        return self.attr(3)

class Module:
    def __init__(self, cubin, log):
        _ensure_context()
        self.cubin, self.log = cubin, log
        self.handle = ctypes.c_void_p()
        self._buf = ctypes.create_string_buffer(cubin, len(cubin))
        _ck(_cuda().cuModuleLoadData(ctypes.byref(self.handle), self._buf), "cuModuleLoadData")
        self._funcs = {}

    def function(self, name, smem=0):
        """The kernel `name`, with its dynamic shared memory limit raised to smem when that is above 48 KB."""
        if name not in self._funcs:
            h = ctypes.c_void_p()
            _ck(_cuda().cuModuleGetFunction(ctypes.byref(h), self.handle, name.encode()), f"cuModuleGetFunction {name}")
            self._funcs[name] = Function(self, name, h)
        f = self._funcs[name]
        if smem > 48 * 1024:
            _ck(_cuda().cuFuncSetAttribute(f.handle, 8, int(smem)), "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE)")
        return f

_MODULES = {}  # (pair.py --sass reads the cubins of every module loaded here)

def compile_module(source, name="kernel.cu", options=(), arch="sm_90a"):
    """Compile (once per process per (source, options)) and load."""
    key = hashlib.sha1((source + "\0" + "\0".join(options) + arch).encode()).hexdigest()
    if key not in _MODULES:
        cubin, log = compile_cubin(source, name, options, arch)
        _MODULES[key] = Module(cubin, log)
    return _MODULES[key]

class _LaunchAttr(ctypes.Structure):
    _fields_ = [("id", ctypes.c_int), ("pad", ctypes.c_int), ("val", ctypes.c_ubyte * 64)]

class _LaunchConfig(ctypes.Structure):
    _fields_ = [("gridDimX", ctypes.c_uint), ("gridDimY", ctypes.c_uint), ("gridDimZ", ctypes.c_uint),
                ("blockDimX", ctypes.c_uint), ("blockDimY", ctypes.c_uint), ("blockDimZ", ctypes.c_uint),
                ("sharedMemBytes", ctypes.c_uint), ("hStream", ctypes.c_void_p),
                ("attrs", ctypes.POINTER(_LaunchAttr)), ("numAttrs", ctypes.c_uint)]

def ptr(t):
    """A tensor's (or an int's) device address as a kernel argument."""
    return ctypes.c_void_p(t.data_ptr() if isinstance(t, torch.Tensor) else int(t))

def launch(fn, grid, block, smem, args, stream=None, pdl=False, cluster=None):
    """cuLaunchKernelEx on torch's current stream (or `stream`, a torch.cuda.Stream): args are ctypes values in the
    kernel's parameter order (TMap objects for tensor maps). pdl: programmatic stream serialization (the kernel may
    start before the previous one ends; it must griddepcontrol.wait before reading its outputs)."""
    g = tuple(grid) + (1,) * (3 - len(grid))
    b = tuple(block) + (1,) * (3 - len(block))
    s = (stream or torch.cuda.current_stream()).cuda_stream
    attrs = []
    if pdl:
        a = _LaunchAttr()
        a.id = 6  # CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        ctypes.c_int.from_buffer(a.val).value = 1
        attrs.append(a)
    if cluster:
        a = _LaunchAttr()
        a.id = 4  # CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        c = tuple(cluster) + (1,) * (3 - len(cluster))
        (ctypes.c_uint * 3).from_buffer(a.val)[:] = c
        attrs.append(a)
    arr = (_LaunchAttr * max(1, len(attrs)))(*attrs) if attrs else None
    cfg = _LaunchConfig(g[0], g[1], g[2], b[0], b[1], b[2], int(smem), ctypes.c_void_p(s),
                        ctypes.cast(arr, ctypes.POINTER(_LaunchAttr)) if arr is not None else None, len(attrs))
    vals = [a.buf if hasattr(a, "buf") else a for a in args]
    params = (ctypes.c_void_p * max(1, len(vals)))(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in vals])
    _ck(_cuda().cuLaunchKernelEx(ctypes.byref(cfg), fn.handle, params, None), f"cuLaunchKernelEx {fn.name}")

class TMap:
    """A CUtensorMap (128 bytes) built by cuTensorMapEncodeTiled, passed by value as a kernel parameter."""
    DT = {torch.uint8: 0, torch.int32: 3, torch.float32: 7, torch.bfloat16: 9, torch.float16: 6}

    def __init__(self, t, box, swizzle=3, l2_promo=3, dims=None, strides=None):
        """t: a contiguous 2-D tensor (rows, cols) unless dims / strides (elements, bytes) are given; box: (box cols,
        box rows) in elements, innermost first. swizzle 3 = 128B, l2_promo 3 = 256B."""
        _ensure_context()
        if dims is None:
            assert t.dim() == 2 and t.stride(1) == 1
            dims = (t.shape[1], t.shape[0])
            strides = (t.stride(0) * t.element_size(),)
        rank = len(dims)
        raw = ctypes.create_string_buffer(128 + 64)
        off = (-ctypes.addressof(raw)) % 64
        mp = ctypes.c_void_p(ctypes.addressof(raw) + off)
        gd = (ctypes.c_uint64 * rank)(*dims)
        gs = (ctypes.c_uint64 * max(1, rank - 1))(*strides)
        bd = (ctypes.c_uint32 * rank)(*box)
        es = (ctypes.c_uint32 * rank)(*([1] * rank))
        _ck(_cuda().cuTensorMapEncodeTiled(mp, self.DT[t.dtype], rank, ctypes.c_void_p(t.data_ptr()), gd, gs, bd, es,
                                           0, swizzle, l2_promo, 0), "cuTensorMapEncodeTiled")
        self.buf = (ctypes.c_ubyte * 128)()
        ctypes.memmove(self.buf, mp, 128)

SWAP_CFG = {(2304, 8192, 8): (128, 128, 4, 5), (2304, 8192, 16): (128, 128, 4, 4), (2304, 8192, 32): (128, 128, 4, 5),
            (8192, 1024, 8): (64, 256, 1, 5), (8192, 1024, 16): (64, 128, 1, 5), (8192, 1024, 32): (64, 128, 1, 5),
            (4096, 8192, 8): (64, 128, 4, 3), (4096, 8192, 16): (32, 256, 1, 5), (4096, 8192, 32): (64, 256, 1, 4),
            (8192, 4096, 16): (64, 128, 1, 5), (8192, 4096, 32): (64, 128, 1, 5)}

OPRE = {("full", 1, 32): 64, ("full", 1, 16): 64, ("sliding", 1, 1): 64, ("sliding", 8, 1): 64, ("full", 1, 1): 64,
        ("full", 8, 1): 64, ("sliding", 1, 16): 64, ("sliding", 1, 32): 64}

POOL_NORM_M = (8, 16, 32)

POOL_NORM_CFG = {8: (64, 256, 1, 5)}  # the pooler's (BN, BK, split, stages) at these counts (SWAP_CFG's is split-K)

POOL_TMA = {32: (64, 256, 4, 4)}  # tokens -> (BN, BK, stages, warps) of _pool_tma

POOL_TILED_PREP = ((64, 256),)  # (BN, BK) tile-major copies of the pooler weight that prepare() builds

G12_POOL_MT = {8: (8, 3, 1), 16: (8, 3, 1)}  # pooler: tokens -> (consumer warps, ring stages, x rounds loaded ahead)

GU_M = (8, 16, 32)  # token counts whose W13 uses the gate/up-paired (GU) copy

SLICED_UNPOOL_MAX_TOKENS = 8

UPRE = {8: (64, 4)}  # tokens -> (BN, KS) of the unpooler slice preloaded before the wait

G12W_UNPOOL_T = (32,)  # token counts whose unpooler runs on g12w

G12_UNPOOL_MT = {16: (64, 64, 512, 8, 3, 1)}  # unpooler: tokens -> (R, SB, KW, consumer warps, ring stages, x ahead)

B3CL_UNPOOL8 = (64, 256, 4, 4, 4)  # unpooler slice (1024 rows) at 2-8 tokens: 16 tiles x 4-CTA clusters

@triton.jit
def router_hilo_kernel(X, HI, LO, OUT, T, K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                       BK: tl.constexpr, KS: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    ks = tl.program_id(2)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    mm = rm < T
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(ks * (K // KS), (ks + 1) * (K // KS), BK):
        x = tl.load(X + rm[:, None] * K + (k0 + rk)[None, :], mask=mm[:, None], other=0.0)
        hi = tl.load(HI + (k0 + rk)[:, None] * N + rn[None, :])  # hi/lo stored K-major [K, N]
        lo = tl.load(LO + (k0 + rk)[:, None] * N + rn[None, :])
        acc = tl.dot(x, hi, acc)
        acc = tl.dot(x, lo, acc)
    tl.atomic_add(OUT + rm[:, None] * N + rn[None, :], acc, mask=mm[:, None], sem="relaxed")

def _router_hilo(x, hi_t, lo_t):
    t, k = x.shape
    n = hi_t.shape[1]
    # tiles from an H200 sweep (by token count, a shape-only choice)
    if t <= 64:
        bm, bn, bk, ks, nw, ns = 16, 32, 128, 32, 4, 3
    elif t <= 128:
        bm, bn, bk, ks, nw, ns = 64, 64, 128, 16, 4, 4
    else:
        bm, bn, bk, ks, nw, ns = 64, 64, 128, 8, 4, 4
    out = torch.zeros((t, n), dtype=torch.float32, device=x.device)
    router_hilo_kernel[(triton.cdiv(t, bm), n // bn, ks)](x, hi_t, lo_t, out, t, K=k, N=n, BM=bm, BN=bn, BK=bk, KS=ks,
                                                         num_warps=nw, num_stages=ns)
    return out

@triton.jit
def _gemm_swap_kernel(X, W, OUT, M, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr,
                      BK: tl.constexpr, USE_PDL: tl.constexpr = False):
    """OUT[:M] = X[:M] @ W^T for BN weight rows per CTA (MMA M side) and the tokens padded to BM (N side)."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    pn = tl.program_id(0)
    rn = pn * BN + tl.arange(0, BN)
    rm = tl.arange(0, BM)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BN, BM), tl.float32)
    for k0 in range(0, K, BK):
        w = tl.load(W + rn[:, None] * K + (k0 + rk)[None, :])
        x = tl.load(X + rm[None, :] * K + (k0 + rk)[:, None], mask=rm[None, :] < M, other=0.0)
        acc = tl.dot(w, x, acc)
    tl.store(OUT + rm[None, :] * N + rn[:, None], acc.to(tl.bfloat16), mask=rm[None, :] < M)

@triton.jit
def _gemm_swap_splitk_kernel(X, W, P, M, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr,
                             BK: tl.constexpr, SPLIT: tl.constexpr, USE_PDL: tl.constexpr = False):
    """_gemm_swap_kernel over the K range of split program_id(1): FP32 partials P[split, M, N]."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    pn = tl.program_id(0)
    ps = tl.program_id(1)
    rn = pn * BN + tl.arange(0, BN)
    rm = tl.arange(0, BM)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BN, BM), tl.float32)
    KS: tl.constexpr = K // SPLIT
    for k0 in range(ps * KS, ps * KS + KS, BK):
        w = tl.load(W + rn[:, None] * K + (k0 + rk)[None, :])
        x = tl.load(X + rm[None, :] * K + (k0 + rk)[:, None], mask=rm[None, :] < M, other=0.0)
        acc = tl.dot(w, x, acc)
    tl.store(P + ps * M * N + rm[None, :] * N + rn[:, None], acc, mask=rm[None, :] < M)

@gluon.jit
def _splitk_reduce_g(P, OUT, MN, SPLIT: gl.constexpr, BLOCK: gl.constexpr, NW: gl.constexpr,
                     USE_PDL: gl.constexpr = False, EARLY: gl.constexpr = False):
    """OUT = bf16(sum over s of P[s]) in split order from zero. The SPLIT partials come in by cp.async (no registers
    held while in flight, so ptxas can't serialize them), then are summed from shared memory. EARLY: the dependent
    launches before this grid waits for its producer (its own wait covers this grid)."""
    L: gl.constexpr = gl.BlockedLayout([BLOCK // (32 * NW)], [32], [NW], [0])
    smem = gl.allocate_shared_memory(gl.float32, [SPLIT, BLOCK], gl.SwizzledSharedLayout(1, 1, 1, [0]))  # order: one slot's rank
    if USE_PDL and EARLY:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    elif USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    o = gl.program_id(0) * BLOCK + gl.arange(0, BLOCK, layout=L)
    m = o < MN
    for s in gl.static_range(SPLIT):
        gcp.async_copy_global_to_shared(smem.index(s), P + s * MN + o, mask=m)
    gcp.commit_group()
    gcp.wait_group(0)
    a = gl.zeros([BLOCK], gl.float32, layout=L)
    for s in gl.static_range(SPLIT):
        a += smem.index(s).load(L)
    gl.store(OUT + o, a.to(gl.bfloat16), mask=m)

_AD_RED_EARLY = [False]  # set by kernel_fn around the qkv projection: the reduce launches its dependent first

def _gemm_swap(x, w, cfg):
    """x @ w^T (BF16) on the swap-AB kernels with cfg = SWAP_CFG's (BN, BK, SPLIT, stages)."""
    m, k = x.shape
    n = w.shape[0]
    bn, bk, split, stages = cfg
    bm = max(16, triton.next_power_of_2(m))
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if split == 1:
        _gemm_swap_kernel[(n // bn,)](x, w, out, m, N=n, K=k, BN=bn, BM=bm, BK=bk, num_warps=4, num_stages=stages,
                                      **_PDL_KW)
    else:
        p = torch.empty((split, m, n), dtype=torch.float32, device=x.device)
        _gemm_swap_splitk_kernel[(n // bn, split)](x, w, p, m, N=n, K=k, BN=bn, BM=bm, BK=bk, SPLIT=split,
                                                   num_warps=4, num_stages=stages, **_PDL_KW)
        _splitk_reduce_g[(triton.cdiv(m * n, 1024),)](p, out, m * n, SPLIT=split, BLOCK=1024, NW=4, num_warps=4,
                                                      **_PDL_KW, **({"EARLY": True} if _AD_RED_EARLY[0] and _PDL_KW else {}))
    return out

_SWAP_TMA_W = {}  # the pooler part's TMA descriptor cache (pool32's _pool_tma), keyed by weight and tile

from triton.experimental.gluon.language.nvidia.hopper import warpgroup_mma_wait

def _gemm(x, w):
    """A dense projection x @ w^T (BF16): the swap GEMM at SWAP_CFG's fixed shapes, else SGLang's dispatch."""
    cfg = SWAP_CFG.get((w.shape[0], w.shape[1], x.shape[0]))
    if cfg is not None and x.is_contiguous() and w.is_contiguous():
        return _gemm_swap(x, w, cfg)
    return _bf16_gemm_dispatch_impl(x, w, None)

import ctypes as _lt_ct

import glob as _lt_glob

import os as _lt_os

from triton.tools.tensor_descriptor import TensorDescriptor as _B3CL_TD

LT_ENUMS = {'CUBLAS_COMPUTE_32F': 68, 'CUDA_R_32F': 0, 'CUDA_R_16BF': 14, 'CUBLAS_OP_N': 0, 'CUBLAS_OP_T': 1, 'CUBLASLT_MATMUL_DESC_TRANSA': 3, 'CUBLASLT_MATMUL_DESC_TRANSB': 4, 'CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES': 1, 'CUBLASLT_ALGO_CAP_SPLITK_SUPPORT': 0, 'CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK': 1, 'CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT': 2, 'CUBLASLT_ALGO_CAP_TILE_IDS': 6, 'CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX': 7, 'CUBLASLT_ALGO_CAP_STAGES_IDS': 13, 'CUBLASLT_ALGO_CONFIG_ID': 0, 'CUBLASLT_ALGO_CONFIG_TILE_ID': 1, 'CUBLASLT_ALGO_CONFIG_SPLITK_NUM': 2, 'CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME': 3, 'CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING': 4, 'CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION': 5, 'CUBLASLT_ALGO_CONFIG_STAGES_ID': 6, 'CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID': 7, 'CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID': 8, 'CUBLASLT_REDUCTION_SCHEME_NONE': 0, 'CUBLASLT_REDUCTION_SCHEME_INPLACE': 1, 'CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE': 2, 'CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE': 4}

LT_TABLE = {('pooler', 128): {'id': 66, 'tile': 27, 'stages': 35, 'splitk': 1, 'red': 2, 'swz': 0, 'custom': 2, 'inner': 0, 'cluster': 6, 'ws': 0, 'raw': [115964117058, 4294967331, 2, 1688849860263938, 558779540176897, 60129542158, 292058693646, 0]}, ('pooler', 256): {'id': 66, 'tile': 135, 'stages': 35, 'splitk': 1, 'red': 0, 'swz': 0, 'custom': 2, 'inner': 0, 'cluster': 7, 'ws': 0, 'raw': [579820585026, 4294967331, 0, 1970324836974594, 558779540176897, 60129542158, 292058693646, 0], 'ref': 'inorder'}, ('qkv_gate', 256): {'id': 66, 'tile': 124, 'stages': 35, 'splitk': 1, 'red': 0, 'swz': 0, 'custom': 0, 'inner': 0, 'cluster': 2, 'ws': 0, 'raw': [532575944770, 4294967331, 0, 562949953421312, 558779540176897, 60129542158, 292058693646, 0]}, ('o', 256): {'id': 66, 'tile': 20, 'stages': 35, 'splitk': 1, 'red': 0, 'swz': 0, 'custom': 6, 'inner': 0, 'cluster': 2, 'ws': 0, 'raw': [85899345986, 4294967331, 0, 562949953421318, 558779540176897, 60129542158, 292058693646, 0]}, ('unpooler', 256): {'id': 66, 'tile': 20, 'stages': 35, 'splitk': 1, 'red': 0, 'swz': 0, 'custom': 4, 'inner': 0, 'cluster': 2, 'ws': 0, 'raw': [85899345986, 4294967331, 0, 562949953421316, 558779540176897, 60129542158, 292058693646, 0]}, ('unpooler', 128): {'id': 66, 'tile': 18, 'stages': 35, 'splitk': 1, 'red': 0, 'swz': 0, 'custom': 4, 'inner': 0, 'cluster': 2, 'ws': 0, 'raw': [77309411394, 4294967331, 0, 562949953421316, 558779540176897, 60129542158, 292058693646, 0]}, ('qkv_gate', 128): {'id': 66, 'tile': 15, 'stages': 35, 'splitk': 1, 'red': 0, 'swz': 0, 'custom': 3, 'inner': 0, 'cluster': 7, 'ws': 0, 'raw': [64424509506, 4294967331, 0, 1970324836974595, 558779540176897, 60129542158, 292058693646, 0], 'ref': 'inorder'}, ('pooler', 32): {'id': 66, 'tile': 13, 'stages': 35, 'splitk': 1, 'red': 0, 'swz': 0, 'custom': 1, 'inner': 0, 'cluster': 4, 'ws': 0, 'raw': [55834574914, 4294967331, 0, 1125899906842625, 558779540176897, 60129542158, 292058693646, 0], 'ref': 'inorder'}}

LT_SHAPES = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096)}

LT_WS_BYTES = 64 << 20

_LT_OK = [False]  # every table entry active (diagnostic flag)

_LT_STATUS = {}  # "layer:T" -> "active" or why that shape keeps the default call

_LT_LAUNCH_FALLBACKS = [0]

class _LtAlgo(_lt_ct.Structure):
    _fields_ = [("data", _lt_ct.c_uint64 * 8)]

class _LtResult(_lt_ct.Structure):
    _fields_ = [("algo", _LtAlgo), ("workspaceSize", _lt_ct.c_size_t), ("state", _lt_ct.c_int),
                ("wavesCount", _lt_ct.c_float), ("reserved", _lt_ct.c_int * 4)]

def _lt_lib(device):
    torch.mm(torch.ones(128, 64, device=device, dtype=torch.bfloat16), torch.ones(64, 64, device=device, dtype=torch.bfloat16))
    path = next((l.split()[-1] for l in open("/proc/self/maps") if "libcublasLt.so" in l), None)
    if path is None:
        site = _lt_os.path.dirname(_lt_os.path.dirname(torch.__file__))
        hits = sorted(_lt_glob.glob(_lt_os.path.join(site, "nvidia", "**", "libcublasLt.so*"), recursive=True))
        path = hits[0] if hits else "libcublasLt.so"
    lib = _lt_ct.CDLL(path)
    vp, sz, i32, u64, i64, P = _lt_ct.c_void_p, _lt_ct.c_size_t, _lt_ct.c_int, _lt_ct.c_uint64, _lt_ct.c_int64, _lt_ct.POINTER
    sig = {"cublasLtCreate": [P(vp)], "cublasLtMatmulDescCreate": [P(vp), i32, i32],
           "cublasLtMatmulDescSetAttribute": [vp, i32, vp, sz], "cublasLtMatrixLayoutCreate": [P(vp), i32, u64, u64, i64],
           "cublasLtMatmulAlgoInit": [vp, i32, i32, i32, i32, i32, i32, i32, vp],
           "cublasLtMatmulAlgoConfigSetAttribute": [vp, i32, vp, sz],
           "cublasLtMatmulAlgoCheck": [vp, vp, vp, vp, vp, vp, vp, vp],
           "cublasLtMatmul": [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, sz, vp]}
    for fn, at in sig.items():
        getattr(lib, fn).argtypes = at
        getattr(lib, fn).restype = _lt_ct.c_int
    return lib, path

def _lt_ok(st, what):
    if st != 0:
        raise RuntimeError("cuBLASLt %s: status %d" % (what, st))

def _lt_prepare(state, device):
    """The pinned plans, built once from shape and configuration only (no value-dependent choice). A shape whose
    plan cannot be built, rebuilt byte-equal, checked, or reproduce the default call's raw bits on a fixed self-test input
    keeps the default call; _LT_OK[0] says whether every table entry is active, _LT_STATUS says why not."""
    _LT_OK[0] = False
    _LT_STATUS.clear()
    if not LT_TABLE:
        return
    plans = {}
    try:
        E = LT_ENUMS
        lib, path = _lt_lib(device)
        h = _lt_ct.c_void_p()
        _lt_ok(lib.cublasLtCreate(_lt_ct.byref(h)), "create")
        bf = E["CUDA_R_16BF"]
        types7 = (E["CUBLAS_COMPUTE_32F"], E["CUDA_R_32F"], bf, bf, bf, bf)
        lt = {"lib": lib, "path": path, "h": h, "plans": plans, "one": _lt_ct.c_float(1.0), "zero": _lt_ct.c_float(0.0),
              "ws": torch.empty(LT_WS_BYTES, dtype=torch.uint8, device=device)}
    except Exception as exc:  # no cuBLASLt here: every shape keeps the default call
        for key in LT_TABLE:
            _LT_STATUS["%s:%d" % key] = "library: %s" % str(exc)[:120]
        return
    for (layer, t), cfg in LT_TABLE.items():
        key = "%s:%d" % (layer, t)
        try:
            n, k = LT_SHAPES[layer]
            desc = _lt_ct.c_void_p()
            _lt_ok(lib.cublasLtMatmulDescCreate(_lt_ct.byref(desc), E["CUBLAS_COMPUTE_32F"], E["CUDA_R_32F"]), "desc")
            ta, tb = _lt_ct.c_int32(E["CUBLAS_OP_T"]), _lt_ct.c_int32(E["CUBLAS_OP_N"])
            _lt_ok(lib.cublasLtMatmulDescSetAttribute(desc, E["CUBLASLT_MATMUL_DESC_TRANSA"], _lt_ct.byref(ta), 4), "transa")
            _lt_ok(lib.cublasLtMatmulDescSetAttribute(desc, E["CUBLASLT_MATMUL_DESC_TRANSB"], _lt_ct.byref(tb), 4), "transb")
            lay = []
            for rows, cols, ld in ((k, n, k), (k, t, k), (n, t, n)):
                m = _lt_ct.c_void_p()
                _lt_ok(lib.cublasLtMatrixLayoutCreate(_lt_ct.byref(m), bf, rows, cols, ld), "layout")
                lay.append(m)
            algo = _LtAlgo()
            _lt_ok(lib.cublasLtMatmulAlgoInit(h, *types7, cfg["id"], _lt_ct.byref(algo)), "init")
            for attr, name, size in (("CUBLASLT_ALGO_CONFIG_TILE_ID", "tile", 4), ("CUBLASLT_ALGO_CONFIG_STAGES_ID", "stages", 4),
                                     ("CUBLASLT_ALGO_CONFIG_SPLITK_NUM", "splitk", 4),
                                     ("CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME", "red", 4),
                                     ("CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING", "swz", 4), ("CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION", "custom", 4),
                                     ("CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID", "inner", 2),
                                     ("CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID", "cluster", 2)):
                v = (_lt_ct.c_uint32 if size == 4 else _lt_ct.c_uint16)(cfg[name])
                _lt_ok(lib.cublasLtMatmulAlgoConfigSetAttribute(_lt_ct.byref(algo), E[attr], _lt_ct.byref(v), size), name)
            if [int(v) for v in algo.data] != [int(v) for v in cfg["raw"]]:
                raise RuntimeError("rebuilt algorithm differs from the recorded one")
            chk = _LtResult()
            _lt_ok(lib.cublasLtMatmulAlgoCheck(h, desc, lay[0], lay[1], lay[2], lay[2], _lt_ct.byref(algo), _lt_ct.byref(chk)), "check")
            if chk.workspaceSize > LT_WS_BYTES:
                raise RuntimeError("workspace %d > %d" % (chk.workspaceSize, LT_WS_BYTES))
            plan = (desc, lay, algo, chk.workspaceSize, n)
            # self-test: the pinned plan must reproduce the default call bit for bit on a fixed input
            g = torch.Generator(device=device).manual_seed(1009 + t)
            x = torch.randn((t, k), generator=g, device=device).to(torch.bfloat16)
            w = state["dense"][layer]
            y = torch.empty((t, n), dtype=torch.bfloat16, device=device)
            _lt_ok(lib.cublasLtMatmul(h, desc, _lt_ct.byref(lt["one"]), w.data_ptr(), lay[0], x.data_ptr(), lay[1],
                                      _lt_ct.byref(lt["zero"]), y.data_ptr(), lay[2], y.data_ptr(), lay[2], _lt_ct.byref(algo),
                                      lt["ws"].data_ptr(), chk.workspaceSize, torch.cuda.current_stream().cuda_stream), "self-test launch")
            z = _lt_inorder(x, w) if cfg.get("ref") == "inorder" else _gemm(x, w)
            torch.cuda.synchronize()
            if not torch.equal(y.view(torch.int16), z.contiguous().view(torch.int16)):
                raise RuntimeError("self-test output differs from the parent's call")
            plans[(layer, t)] = plan
            _LT_STATUS[key] = "active"
        except Exception as exc:
            _LT_STATUS[key] = "fallback to the parent's call: %s" % str(exc)[:160]
    state["lt"] = lt
    _LT_OK[0] = len(plans) == len(LT_TABLE)

@triton.jit
def _lt_inorder_kernel(X, W, OUT, M, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                       BK: tl.constexpr):
    """x @ W^T with K summed in order in FP32, BF16 out: the self-test reference of an LT_TABLE entry marked
    "ref": "inorder" (a split-free plan where the default call splits K: qkv at 128 tokens)."""
    om = tl.program_id(0) * BM + tl.arange(0, BM)
    on = tl.program_id(1) * BN + tl.arange(0, BN)
    ok = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        x = tl.load(X + om[:, None] * K + (k0 + ok)[None, :], mask=om[:, None] < M, other=0.0)
        w = tl.load(W + on[:, None] * K + (k0 + ok)[None, :])
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(OUT + om[:, None] * N + on[None, :], acc.to(tl.bfloat16), mask=om[:, None] < M)

def _lt_inorder(x, w):
    m, k = x.shape
    n = w.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _lt_inorder_kernel[(triton.cdiv(m, 64), n // 128)](x, w, out, m, N=n, K=k, BM=64, BN=128, BK=64, num_warps=4,
                                                       num_stages=3)
    return out

def _lt_dense(x, layer, state):
    """The pinned cuBLASLt product for this (layer, T), or None (no active plan: the default call). A launch the
    library rejects (a host-side status, never a data value) drops the plan and is counted in _LT_LAUNCH_FALLBACKS."""
    lt = state.get("lt")
    plan = lt["plans"].get((layer, x.shape[0])) if lt is not None else None
    if plan is None or not x.is_contiguous():
        return None
    desc, lay, algo, ws, n = plan
    w = state["dense"][layer]
    out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
    st = lt["lib"].cublasLtMatmul(lt["h"], desc, _lt_ct.byref(lt["one"]), w.data_ptr(), lay[0], x.data_ptr(), lay[1],
                                  _lt_ct.byref(lt["zero"]), out.data_ptr(), lay[2], out.data_ptr(), lay[2], _lt_ct.byref(algo),
                                  lt["ws"].data_ptr(), ws, torch.cuda.current_stream().cuda_stream)
    if st != 0:
        del lt["plans"][(layer, x.shape[0])]
        _LT_LAUNCH_FALLBACKS[0] += 1
        _LT_STATUS["%s:%d" % (layer, x.shape[0])] = "launch status %d: fallback to the parent's call" % st
        _LT_OK[0] = False
        return None
    return out

def _dense(x, layer, state, out=None):
    """The projection `layer` of x at this token count (a shape-only dispatch; out: the destination rows where the
    caller has them):
    - qkv at 1 token: the 12-bit lossless GEMV (g12_proj; the pooler and unpooler at 1 token run in g12r / mk_experts);
    - the unpooler's 1024-row slice up to 8 tokens: its weights in shared memory before the PDL wait (_pre_sk) or the
      cluster DSMEM split-K kernel;
    - the unpooler at 16 / 32 tokens: 12-bit lossless (g12mt / g12w);
    - 128 / 256 tokens: the pinned cuBLASLt plans;
    - otherwise _gemm (swap-AB tiles at 8-32 tokens, torch.mm above)."""
    t = x.shape[0]
    if t == 1 and layer == "qkv_gate" and x.is_contiguous():
        return g12_proj(x, state["g12"]["qkv"])  # the 12-bit one-token qkv GEMV
    if layer == "unpooler" and t <= SLICED_UNPOOL_MAX_TOKENS:  # the slice of this GPU's rows
        ucfg = UPRE.get(t)
        if ucfg and x.is_contiguous():  # weights in shared memory before the PDL wait
            w = state["dense"]["unpool_slice"] if t == 1 else state["dense"]["unpooler"][:UNPOOL_SLICE]
            return _pre_sk(x, w, out, *ucfg)
        if t == 1:
            raise ValueError("one-token unpooler: only the UPRE path (a contiguous x) is supported")
        if x.is_contiguous():  # cluster DSMEM split-K into the zero-padded rows
            return _b3cl_launch(x, state["dense"]["unpooler"][:UNPOOL_SLICE], UNPOOL_SLICE, B3CL_UNPOOL8, 16, out=out)
        return torch.mm(x, state["dense"]["unpooler"][:UNPOOL_SLICE].t(), out=out[:, :UNPOOL_SLICE])
    if layer == "unpooler" and t in G12W_UNPOOL_T and x.is_contiguous():  # g12w: 12-bit weights
        st12w = state.get("g12", {}).get("g12w_unpooler")
        if st12w is not None:
            return g12w(x, st12w, out=out)
    if layer == "unpooler" and t in G12_UNPOOL_MT and x.is_contiguous():  # g12mt: 12-bit weights
        st12 = state.get("g12", {}).get("umt", {}).get(t)
        if st12 is not None:
            y = out if out is not None else torch.empty((t, st12["n"]), dtype=torch.bfloat16, device=x.device)
            return g12mt(x, st12, x, x, y, False)
    if t >= 128:  # the pinned cuBLASLt plan, if this (layer, T) has one
        y = _lt_dense(x, layer, state)
        if y is not None:
            return y
    return _gemm(x, state["dense"][layer])

_B3CL_KERNELS = {}

def _b3cl_v4copy(n):
    body = ["{ .reg .u32 t, l, r; .reg .f32 a, b, c, d; mov.u32 t, %tid.x; shl.b32 t, t, 4; add.u32 l, $1, t; "
            "mapa.shared::cluster.u32 r, $2, 0; add.u32 r, r, t;"]
    for i in range(n):
        body.append(" ld.shared.v4.f32 {a, b, c, d}, [l+%d]; st.shared::cluster.v4.f32 [r+%d], {a, b, c, d};"
                    % (2048 * i, 2048 * i))
    body.append(" mov.u32 $0, 0; }")
    return "".join(body)

B3CL_V4COPY2 = tl.constexpr(_b3cl_v4copy(2))  # 4 KB tile (64 x 16 FP32), 128 threads x 16 bytes x 2

@triton.jit
def _b3cl_gemm(x_desc, w_desc, out_ptr, M, N, K, OUT_STRIDE, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
               BLOCK_K: tl.constexpr, SPLIT_K: tl.constexpr):
    """out[:M, :N] (row stride OUT_STRIDE) = x @ W^T with K split over the SPLIT_K CTAs of a cluster: ranks 1..S-1
    copy their FP32 tiles into rank 0's shared memory (DSMEM), rank 0 adds them in rank order and stores BF16."""
    pid_k = tl.program_id(0)  # rank in the cluster
    pid_n = tl.program_id(1)
    pid_m = tl.program_id(2)
    # rank 0's landing slots for the other ranks' tiles (16 KB: up to 3 x 4 KB)
    base = tl.inline_asm_elementwise(".shared .align 16 .b8 b3cl_slots[16384]; mov.u32 $0, b3cl_slots;", "=r,r",
                                     [pid_k], dtype=tl.int32, is_pure=False, pack=1)
    started = tl.inline_asm_elementwise("barrier.cluster.arrive.relaxed.aligned; mov.u32 $0, 0;", "=r,r", [pid_k],
                                        dtype=tl.int32, is_pure=False, pack=1)
    kb_total = K // BLOCK_K
    kb0 = pid_k * kb_total // SPLIT_K
    kb1 = (pid_k + 1) * kb_total // SPLIT_K
    n0 = pid_n * BLOCK_N
    m0 = pid_m * BLOCK_M
    k = kb0 * BLOCK_K
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for _ in range(kb0, kb1):
        xt = x_desc.load([m0, k]).T
        acc = tl.dot(w_desc.load([n0, k]), xt, acc)
        k += BLOCK_K
    idx4 = (tl.arange(0, BLOCK_N)[:, None] * BLOCK_M + tl.arange(0, BLOCK_M)[None, :]) * 4
    TILE_BYTES: tl.constexpr = BLOCK_N * BLOCK_M * 4
    if pid_k != 0:
        tl.inline_asm_elementwise("st.shared.f32 [$1], $2; mov.u32 $0, 0;", "=r,r,f", [base + idx4, acc],
                                  dtype=tl.int32, is_pure=False, pack=1)
        tl.debug_barrier()
        ready = tl.inline_asm_elementwise("barrier.cluster.wait.aligned; mov.u32 $0, 0;", "=r,r", [pid_k + started],
                                          dtype=tl.int32, is_pure=False, pack=1)
        dst = base + (pid_k - 1) * TILE_BYTES + ready
        tl.inline_asm_elementwise(B3CL_V4COPY2, "=r,r,r", [base, dst], dtype=tl.int32, is_pure=False, pack=1)
        tl.inline_asm_elementwise("barrier.cluster.arrive.release.aligned; mov.u32 $0, 0;", "=r,r", [pid_k],
                                  dtype=tl.int32, is_pure=False, pack=1)
    else:
        ready = tl.inline_asm_elementwise("barrier.cluster.wait.aligned; mov.u32 $0, 0;", "=r,r", [pid_k + started],
                                          dtype=tl.int32, is_pure=False, pack=1)
        done = tl.inline_asm_elementwise("barrier.cluster.arrive.release.aligned; "
                                         "barrier.cluster.wait.acquire.aligned; mov.u32 $0, 0;", "=r,r",
                                         [pid_k + ready], dtype=tl.int32, is_pure=False, pack=1)
        tot = acc
        for s in tl.static_range(1, SPLIT_K):
            tot += tl.inline_asm_elementwise("ld.shared.f32 $0, [$1];", "=f,r",
                                             [base + (s - 1) * TILE_BYTES + done + idx4], dtype=tl.float32,
                                             is_pure=False, pack=1)
        offs_n = n0 + tl.arange(0, BLOCK_N)
        offs_m = m0 + tl.arange(0, BLOCK_M)
        out_ptrs = out_ptr + offs_m[None, :].to(tl.int64) * OUT_STRIDE + offs_n[:, None]
        tl.store(out_ptrs, tot.to(tl.bfloat16), mask=offs_m[None, :] < M)

def _b3cl_launch(x, w, n, cfg, block_m, out=None):
    """x @ w[:n]^T on _b3cl_gemm with cfg = (BLOCK_N, BLOCK_K, SPLIT_K, num_warps, num_stages), launched as
    clusters of SPLIT_K CTAs through the compiled kernel's run (Triton's launcher has no cluster dimension)."""
    from triton import knobs
    block_n, block_k, split_k, warps, stages = cfg
    m, k = x.shape
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    x_desc = _B3CL_TD.from_tensor(x, [block_m, block_k])
    w_desc = _B3CL_TD.from_tensor(w, [block_n, block_k])
    grid = (1, n // block_n, triton.cdiv(m, block_m))  # axis 0 is the cluster: split_k CTAs at launch
    args = (x_desc, w_desc, out, m, n, k, out.stride(0), block_m, block_n, block_k, split_k)  # every parameter, in order
    key = (cfg, block_m, m, out.stride(0))  # m: Triton specialises integer divisibility
    kern = _B3CL_KERNELS.get(key)
    if kern is None:
        if n % block_n or k % block_k or warps != 4 or block_n * block_m * 4 != 4096 or split_k > 4:
            raise ValueError("cluster kernel: unsupported shape or tiling (4 KB FP32 tiles, at most 4 ranks)")
        ck = _b3cl_gemm.warmup(*args[:7], BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, SPLIT_K=split_k,
                               num_warps=warps, num_stages=stages, grid=grid)
        ck._init_handles()
        pm = list(ck.packed_metadata)  # (num_warps, num_ctas, shared)
        if len(pm) != 3 or pm[1] != 1 or pm[2] <= 49152:  # the 48 KB opt-in (static slots) is done by Triton above it
            raise ValueError("cluster kernel: unexpected launch metadata %r" % (pm,))
        pm[1] = split_k
        kern = _B3CL_KERNELS[key] = (ck, tuple(pm))
    ck, pm = kern
    stream = torch.cuda.current_stream().cuda_stream
    ck.run(grid[0], grid[1], grid[2], stream, ck.function, pm, ck.launch_metadata(grid, stream, *args),
           knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook, *args)
    return out

def _pool_norm(t):
    """POOL_NORM_M applies at t: the pre-expert norm split between the pooler (its sums of squares) and W13."""
    return t in POOL_NORM_M and t in GU_M

from triton.experimental.gluon.language.nvidia.hopper import warpgroup_mma_init  # noqa: E402

G12W_NR, G12W_NX = 3, 4  # stages of the record ring and of the activation ring

G12W_WREGS, G12W_PREGS = 168, 40  # registers per thread: the worker warpgroups, the producer warps

_E_STAGE = 8  # escape words per stage: the count, then up to 7 entries

_RAW_TMA = gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=8, rank=2)  # [24 KD, 256] u8, row-major

_ESC_TMA = gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=32, rank=2)  # [stages, 8] i32, row-major

_X_TMA = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)  # [32, 64] bf16

_E3_SL = gl.constexpr(gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=32, rank=2))  # escapes [stages, 1, 8]

_LE8 = gl.constexpr(gl.DistributedLinearLayout(reg_bases=[[0, 1], [0, 2], [0, 4]], lane_bases=[[0, 0]] * 5,
                                               warp_bases=[[0, 0]] * 2, block_bases=[], shape=[1, 8]))

_DEC_ASM = gl.constexpr("""
{
.reg .b32 a, b;
lop3.b32 a, $6, 0x87878787, $7, 0xEA;
shf.l.wrap.b32 b, $6, $6, 4;
lop3.b32 b, b, 0x87878787, $7, 0xEA;
prmt.b32 $0, $4, a, 0x5140;
prmt.b32 $1, $4, a, 0x7362;
prmt.b32 $2, $5, b, 0x5140;
prmt.b32 $3, $5, b, 0x7362;
}
""")

def g12w_prepare(w, verbose=True):
    """The 12-bit records and descriptors of BF16 w [n, k] (n, k multiples of 64, k / 64 <= 128), or None (with the
    reason printed) when a scaled value leaves the normal range or a 4-chunk stage has more than 7 escapes."""
    n, k = w.shape
    if n % 64 or k % 64 or k // 64 > 128 or (k // 64) % 4:
        return None
    # 16-row groups (whole 32-byte output runs) dealt to the 64-row tiles by escape count in snake order, 4 per tile
    b0 = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    e0 = (b0 >> 7) & 0xFF
    nrm = (e0 >= 1) & (e0 <= 254)
    em0 = torch.where(nrm, e0, torch.zeros_like(e0)).amax(dim=1, keepdim=True)
    per_grp = (~(nrm & (e0 >= em0 - 15))).sum(1).view(n // 16, 16).sum(1)
    srt0 = torch.argsort(per_grp, descending=True, stable=True)
    nt = n // 64
    lane = torch.arange(n // 16, device=w.device)
    rnd, pos = lane // nt, lane % nt
    tile = torch.where(rnd % 2 == 0, pos, nt - 1 - pos)
    gmap = torch.empty(n // 16, device=w.device, dtype=torch.long)
    gmap[tile * 4 + rnd] = srt0
    rowmap = (gmap[:, None] * 16 + torch.arange(16, device=w.device)[None, :]).reshape(-1).to(torch.int32)
    w = w[rowmap.long()]
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    s = bits >> 15
    e = (bits >> 7) & 0xFF
    normal = (e >= 1) & (e <= 254)
    emax = torch.where(normal, e, torch.zeros_like(e)).amax(dim=1)
    emax = torch.where(emax == 0, torch.full_like(emax, 127), emax)  # no normal weight: scale 1, all escapes
    base = (emax - 15)[:, None]
    code = normal & (e >= base)
    o = torch.where(code, e - base, torch.zeros_like(e))
    lo = (((o & 1) << 7) | (bits & 0x7F)).to(torch.uint8)
    # w' exactly, and the round trip of every weight
    kpow = (127 - emax).to(torch.float32)[:, None]
    wp = (w.float() * torch.exp2(kpow)).to(torch.bfloat16)
    if not torch.equal(wp.float() * torch.exp2(-kpow), w.float()):
        return _fail("a scaled weight is not exact", verbose)
    wpb = wp.view(torch.int16).to(torch.int32) & 0xFFFF
    wpe = (wpb >> 7) & 0xFF
    if bool(((wpe == 0) & ((wpb & 0x7FFF) != 0)).any()) or bool((wpe == 255).any()):
        return _fail("a scaled weight is denormal or not finite", verbose)
    lo_t, hi_t = _rs_planes(lo, s, o >> 1)
    if not torch.equal(torch.where(_rs_order(code), _rs_ref_decode(lo_t, hi_t), _rs_order(wpb)), _rs_order(wpb)):
        return _fail("the planes do not decode to w'", verbose)
    # records: per (tile, chunk) the lo plane (4096 B) then the hi plane (2048 B); grouped 4 chunks per stage (their
    # lo planes, then their hi planes), stored [stage, tile] so the CTAs' concurrent loads are adjacent
    nkc = k // 64
    nrec = (n // 64) * nkc
    raw = torch.cat([lo_t.view(torch.uint8).reshape(nrec, 4096), hi_t.reshape(nrec, 2048)], 1)
    r = raw.view(n // 64, nkc // 4, 4, 6144)
    grp = torch.cat([r[..., :4096].reshape(n // 64, -1, 4 * 4096), r[..., 4096:].reshape(n // 64, -1, 4 * 2048)], -1)
    grp = grp.transpose(0, 1).contiguous().view(-1, 256)
    # escapes per (tile, stage): count, then entries chunk << 28 | row << 22 | column << 16 | bf16 bits of w'
    er, ec = (~code).nonzero(as_tuple=True)
    stage = (er // 64) * (nkc // 4) + ec // 256
    cnt = torch.bincount(stage, minlength=nrec // 4)
    if cnt.numel() and int(cnt.max()) > _E_STAGE - 1:
        return _fail(f"a stage has {int(cnt.max())} escapes (> {_E_STAGE - 1})", verbose)
    srt = torch.argsort(stage, stable=True)
    stage, er, ec = stage[srt], er[srt], ec[srt]
    rank = torch.arange(stage.numel(), device=w.device) - (torch.cumsum(cnt, 0) - cnt)[stage]
    tab = torch.zeros(nrec // 4, _E_STAGE, dtype=torch.int64, device=w.device)
    tab[:, 0] = cnt
    tab[stage, 1 + rank] = (((ec // 64) % 4) << 28) | ((er % 64) << 22) | ((ec % 64) << 16) | wpb[er, ec].to(torch.int64)
    etab = tab.to(torch.int32).contiguous()
    # per CTA, a 128-bit mask of the chunks that have escapes (two int64 words; bit 63 wraps to the sign)
    chunk = torch.bincount((er // 64) * nkc + ec // 64, minlength=nrec).view(-1, nkc) > 0
    pad = torch.zeros(n // 64, 128 - nkc, dtype=torch.int64, device=w.device)
    bitsw = torch.cat([chunk.to(torch.int64), pad], 1).view(-1, 2, 64)
    words = (bitsw << torch.arange(64, device=w.device)).sum(-1).contiguous()
    return {"n": n, "k": k, "raw": grp, "etab": etab, "words": words, "rowmap": rowmap,
            "scale": torch.exp2((emax - 127).to(torch.float32)).contiguous(),
            "dlo": _GTD.from_tensor(grp, [64, 256], _RAW_TMA), "dhi": _GTD.from_tensor(grp, [32, 256], _RAW_TMA),
            "desc": _GTD.from_tensor(etab, [nkc // 4, _E_STAGE], _ESC_TMA), "nesc": int(cnt.sum())}

def _bits(x, n, k):
    """[n, k] -> [T, r5, r4, r3, r2, r1, r0, C, p4, p3, p2, p1, p0, h] (64-row tiles T, 64-K chunks C, k = 2 p + h)."""
    return x.reshape(n // 64, 2, 2, 2, 2, 2, 2, k // 64, 2, 2, 2, 2, 2, 2)

_RS_PERM = (0, 7, 1, 2, 4, 5, 6, 11, 12, 8, 9, 10, 3)  # [T, r.., C, p..] -> [T, C, physical bits, MSB first]

def _rs_planes(lo, s, o3):
    """lo bytes, signs and o >> 1 [n, k] -> the register-A lo plane [T, C, 2048] i16 and hi plane [T, C, 2048] u8.
    A pack group (4 consecutive elements: a0..a3) holds the 8 weights w_i, i = 4 p2 + 2 r3 + h, and its 4 hi bytes
    are the H word of _DEC_ASM over them."""
    n, k = lo.shape
    lb = _bits(lo.to(torch.int32), n, k)
    lo16 = (lb[..., 0] | (lb[..., 1] << 8)).permute(*_RS_PERM).reshape(n // 64, k // 64, 2048)
    lo16 = torch.where(lo16 >= 32768, lo16 - 65536, lo16).to(torch.int16)
    grp = (0, 1, 2, 4, 5, 6, 7, 8, 9, 11, 12, 10, 3, 13)  # -> [T, r5, r4, r2, r1, r0, C, p4, p3, p1, p0, p2, r3, h]
    s8 = _bits(s, n, k).permute(*grp).reshape(*([n // 64] + [2] * 5 + [k // 64] + [2] * 4), 8)
    o8 = _bits(o3, n, k).permute(*grp).reshape(*([n // 64] + [2] * 5 + [k // 64] + [2] * 4), 8)
    hb = torch.stack([(s8[..., j] << 7) | o8[..., j] | (s8[..., 4 + j] << 3) | (o8[..., 4 + (j + 1) % 4] << 4)
                      for j in range(4)], -1)  # byte j = r3 + 2 p2
    hb = hb.reshape(*hb.shape[:-1], 2, 2)  # [..., p2, r3]
    hi = hb.permute(0, 6, 1, 2, 3, 4, 5, 9, 10, 7, 8, 11, 12).reshape(n // 64, k // 64, 2048).to(torch.uint8)
    return lo16, hi

def _rs_order(x):
    """[n, k] -> [T, C, 512 pack groups, 8 weights w_i] in register-A order."""
    n, k = x.shape
    perm = (0, 7, 1, 2, 4, 5, 6, 11, 12, 8, 9, 10, 3, 13)
    return _bits(x, n, k).permute(*perm).reshape(n // 64, k // 64, 512, 8)

def _rs_ref_decode(lo16, hi):
    """The kernel's decode in torch, on register-A planes: w' bits [T, C, 512, 8]."""
    lw = lo16.to(torch.int64) & 0xFFFF
    lw = lw.view(*lw.shape[:2], 512, 4)
    lob = torch.stack([(lw >> (8 * b)) & 0xFF for b in range(2)], -1).reshape(*lw.shape[:3], 8)  # w_0 .. w_7
    h = hi.view(*hi.shape[:2], 512, 4).to(torch.int64)
    word = h[..., 0] | h[..., 1] << 8 | h[..., 2] << 16 | h[..., 3] << 24
    rot = ((word << 4) | (word >> 28)) & 0xFFFFFFFF
    a = (word & 0x87878787) | 0x38383838
    b = (rot & 0x87878787) | 0x38383838
    hb = torch.stack([(a >> (8 * i)) & 0xFF for i in range(4)] + [(b >> (8 * i)) & 0xFF for i in range(4)], -1)
    return (hb << 8 | lob).to(torch.int32)

def _fail(why, verbose):
    if verbose:
        print("g12w: not encoded:", why)
    return None

@gluon.jit
def _w_pdl_wait():
    gl.inline_asm_elementwise("griddepcontrol.wait; // dummy $0", "=r", [], dtype=gl.int32, is_pure=False, pack=1)

@gluon.jit
def _w_pdl_launch():
    gl.inline_asm_elementwise("griddepcontrol.launch_dependents; // dummy $0", "=r", [], dtype=gl.int32,
                              is_pure=False, pack=1)

@gluon.jit
def _w_rprod(dlo, dhi, desc, r_lo, r_hi, e_s, rfull, rempty, efull, rec0, tile, sp, NT: gl.constexpr,
             NKC: gl.constexpr, NR: gl.constexpr, KD: gl.constexpr):
    """R producer: this CTA's escape table once, then one record group (KD chunks: their lo planes, then their hi
    planes) per stage, in two TMAs. No PDL wait: the weights are constants."""
    hmbar.expect(efull, NKC // KD * 8 * 4)
    htma.async_copy_global_to_shared(desc, [rec0 // KD, 0], efull, e_s)
    for g in range(NKC // KD):
        s = g % NR
        hmbar.wait(rempty.index(s), ((g // NR) & 1) ^ 1)
        fence_async_shared()  # the workers' generic reads of this stage before the async-proxy refill
        hmbar.expect(rfull.index(s), KD * 6144)
        row = ((sp * (NKC // KD) + g) * NT + tile) * (24 * KD)
        htma.async_copy_global_to_shared(dlo, [row, 0], rfull.index(s), r_lo.index(s))
        htma.async_copy_global_to_shared(dhi, [row + 16 * KD, 0], rfull.index(s), r_hi.index(s))

@gluon.jit
def _w_xprod(dx, x_s, xfull, xempty, k0, NKC: gl.constexpr, NX: gl.constexpr, KD: gl.constexpr):
    """X producer: the activations [32 tokens, 64 K] of every chunk (KD per stage), after the producer grid."""
    _w_pdl_wait()
    _w_pdl_launch()
    for g in range(NKC // KD):
        s = g % NX
        hmbar.wait(xempty.index(s), ((g // NX) & 1) ^ 1)  # only wgmma (async proxy) reads ring X: no fence
        hmbar.expect(xfull.index(s), KD * 32 * 64 * 2)
        for u in gl.static_range(KD):
            htma.async_copy_global_to_shared(dx, [0, k0 + (g * KD + u) * 64], xfull.index(s), x_s.index(s * KD + u))

@gluon.jit
def _w_cvt(lo, hi, cv):
    """w' pairs [64, 32] i32 (escapes not yet patched)."""
    return gl.inline_asm_elementwise(_DEC_ASM, "=r,=r,=r,=r,r,r,r,r,r,r,r", [lo, hi, cv], dtype=gl.int32,
                                     is_pure=True, pack=4)

_TP = gl.constexpr(gl.DistributedLinearLayout(
    reg_bases=[[8, 0], [0, 4], [0, 8], [0, 16]], lane_bases=[[0, 1], [0, 2], [1, 0], [2, 0], [4, 0]],
    warp_bases=[[16, 0], [32, 0]], block_bases=[], shape=[64, 32]))

_TP_SL = gl.constexpr(gl.SharedLinearLayout(offset_bases=[[8, 0], [0, 4], [0, 8], [0, 16], [0, 1], [0, 2], [1, 0],
                                                          [2, 0], [4, 0], [16, 0], [32, 0]]))

_ACC16_SL = gl.constexpr(gl.SharedLinearLayout(offset_bases=[[0, 1], [8, 0], [0, 8], [0, 2], [0, 4], [1, 0], [2, 0],
                                                             [4, 0], [16, 0], [32, 0]]))

@gluon.jit
def _r_ld(r_lo4, r_hi4, ci):
    lo = r_lo4.index(ci)._reinterpret(gl.int16, [64, 32], _TP_SL).load(_TP)
    hi = r_hi4.index(ci)._reinterpret(gl.uint8, [64, 32], _TP_SL).load(_TP)
    return lo, hi

@gluon.jit
def _r_patch4(v0, v1, v2, v3, ev, rows, pidx, eidx):
    """A stage's escapes (count in word 0, then entries u << 28 | r << 22 | j << 16 | bf16 bits) patched into its four
    decoded chunks, after all four are decoded so ptxas can overlap their decodes. A dynamic loop: unrolling the
    slots multiplies the code and spills."""
    n = gl.max(gl.sum(gl.where(eidx == 0, ev, 0), axis=1), axis=0)
    for j in range(n):
        ent = gl.max(gl.sum(gl.where(eidx == j + 1, ev, 0), axis=1), axis=0)
        u = (ent >> 28) & 3
        sh = ((ent >> 16) & 1) * 16
        keep = ~(0xFFFF << sh)
        put = (ent & 0xFFFF) << sh
        hit = (rows == ((ent >> 22) & 63)) & (pidx == ((ent >> 17) & 31))
        if u == 0:
            v0 = gl.where(hit, (v0 & keep) | put, v0)
        elif u == 1:
            v1 = gl.where(hit, (v1 & keep) | put, v1)
        elif u == 2:
            v2 = gl.where(hit, (v2 & keep) | put, v2)
        else:
            v3 = gl.where(hit, (v3 & keep) | put, v3)
    return v0, v1, v2, v3

@gluon.jit
def _r_stage(r_lo4, r_hi4, e_s, rfull, rempty, g, m0, m1, NR: gl.constexpr):
    """Stage g's planes (4 chunks), escape list and chunk bits into registers; ring R's stage released."""
    s = g % NR
    hmbar.wait(rfull.index(s), (g // NR) & 1)
    lo0, hi0 = _r_ld(r_lo4, r_hi4, s * 4)
    lo1, hi1 = _r_ld(r_lo4, r_hi4, s * 4 + 1)
    lo2, hi2 = _r_ld(r_lo4, r_hi4, s * 4 + 2)
    lo3, hi3 = _r_ld(r_lo4, r_hi4, s * 4 + 3)
    ev = e_s.index(g).load(_LE8)
    kc = g * 4
    mw = (gl.where(kc < 64, m0, m1) >> (kc % 64).to(gl.int64)) & 15
    hmbar.arrive(rempty.index(s), count=1)
    return lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3, ev, mw

@gluon.jit
def _r_op(v, a_l: gl.constexpr):
    """Decoded w' pairs [64, 32] i32 (_TP) -> the bf16 [64, 64] wgmma A operand (a register relabelling)."""
    pr = gl.join((v & 0xFFFF).to(gl.int16), (v >> 16).to(gl.int16))  # [64, 32, 2]: weights 2p, 2p + 1
    return gl.convert_layout(pr.reshape([64, 64]).to(gl.bfloat16, bitcast=True), a_l)

@gluon.jit
def _r_store(acc, sc, offs, msk, out_ptr):
    gl.store(out_ptr + offs, (acc * gl.expand_dims(sc, 1)).to(gl.bfloat16), mask=msk)

@gluon.jit
def _r_worker(r_lo, r_hi, e_s, x_s, acc_sa, acc_sb, rfull, rempty, xfull, xempty, accf, efull, mask_ptr, scale_ptr,
              rowmap_ptr, out_ptr, M, n0, cst, W: gl.constexpr, N: gl.constexpr, NKC: gl.constexpr,
              NR: gl.constexpr, NX: gl.constexpr):
    """Worker W (0, 1): stages W, W + 2, ... (4 chunks each) of this CTA, the 32 tokens as two n16 accumulator
    chains whose wgmmas interleave."""
    KD: gl.constexpr = 4
    NG: gl.constexpr = NKC // KD
    TN: gl.constexpr = 16
    mma: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, TN, 16])
    a_l: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=2)
    rn = n0 + gl.arange(0, 64, layout=gl.SliceLayout(1, mma))
    sc = gl.load(scale_ptr + rn)
    col = gl.load(rowmap_ptr + rn)  # the rows' output columns
    rows = gl.expand_dims(gl.arange(0, 64, layout=gl.SliceLayout(1, _TP)), 1)
    pidx = gl.expand_dims(gl.arange(0, 32, layout=gl.SliceLayout(0, _TP)), 0)
    cv = gl.zeros([64, 32], gl.int32, _TP) + cst
    eidx = gl.expand_dims(gl.arange(0, 8, layout=gl.SliceLayout(0, _LE8)), 0)
    cta = gl.program_id(0) * gl.num_programs(1) + gl.program_id(1)
    m0 = gl.load(mask_ptr + cta * 2)
    m1 = gl.load(mask_ptr + cta * 2 + 1)
    r_lo4 = r_lo._reinterpret(gl.uint8, [NR * KD, 16, 256], _RAW_TMA)  # one chunk's plane per index
    r_hi4 = r_hi._reinterpret(gl.uint8, [NR * KD, 8, 256], _RAW_TMA)
    hmbar.wait(efull, 0)
    # (loading the next stage's planes during this stage's wgmmas spills at 168 registers)
    for g in range(W, NG, 2):
        sx = g % NX
        lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3, ev, mw = _r_stage(r_lo4, r_hi4, e_s, rfull, rempty, g, m0, m1, NR)
        v0 = _w_cvt(lo0, hi0, cv)
        v1 = _w_cvt(lo1, hi1, cv)
        v2 = _w_cvt(lo2, hi2, cv)
        v3 = _w_cvt(lo3, hi3, cv)
        if mw != 0:  # a uniform branch: the stage has escapes
            v0, v1, v2, v3 = _r_patch4(v0, v1, v2, v3, ev, rows, pidx, eidx)
        a0 = _r_op(v0, a_l)
        a1 = _r_op(v1, a_l)
        a2 = _r_op(v2, a_l)
        a3 = _r_op(v3, a_l)
        if g == 0:
            acc = gl.zeros([64, TN], gl.float32, layout=mma)
            acc2 = gl.zeros([64, TN], gl.float32, layout=mma)
        else:  # the accumulator from the other worker
            hmbar.wait(accf, (g - 1) & 1)
            acc = acc_sa.load(mma)
            acc2 = acc_sb.load(mma)
        hmbar.wait(xfull.index(sx), (g // NX) & 1)
        acc = warpgroup_mma_init(acc)
        acc2 = warpgroup_mma_init(acc2)
        acc = warpgroup_mma(a0, x_s.index(sx * KD).slice(0, TN, dim=0).permute((1, 0)), acc, is_async=True)
        acc2 = warpgroup_mma(a0, x_s.index(sx * KD).slice(TN, TN, dim=0).permute((1, 0)), acc2, is_async=True)
        acc = warpgroup_mma(a1, x_s.index(sx * KD + 1).slice(0, TN, dim=0).permute((1, 0)), acc, is_async=True)
        acc2 = warpgroup_mma(a1, x_s.index(sx * KD + 1).slice(TN, TN, dim=0).permute((1, 0)), acc2, is_async=True)
        acc = warpgroup_mma(a2, x_s.index(sx * KD + 2).slice(0, TN, dim=0).permute((1, 0)), acc, is_async=True)
        acc2 = warpgroup_mma(a2, x_s.index(sx * KD + 2).slice(TN, TN, dim=0).permute((1, 0)), acc2, is_async=True)
        acc = warpgroup_mma(a3, x_s.index(sx * KD + 3).slice(0, TN, dim=0).permute((1, 0)), acc, is_async=True)
        acc2 = warpgroup_mma(a3, x_s.index(sx * KD + 3).slice(TN, TN, dim=0).permute((1, 0)), acc2, is_async=True)
        acc, acc2, a0, a1, a2, a3 = warpgroup_mma_wait(num_outstanding=0, deps=(acc, acc2, a0, a1, a2, a3))
        hmbar.arrive(xempty.index(sx), count=1)
        if g < NG - 1:  # hand the accumulator on
            acc_sa.store(acc)
            acc_sb.store(acc2)
            hmbar.arrive(accf, count=1)
        else:
            rm = gl.arange(0, TN, layout=gl.SliceLayout(0, mma))
            offs = gl.expand_dims(rm, 0) * N + gl.expand_dims(col, 1)
            _r_store(acc, sc, offs, gl.expand_dims(rm, 0) < M, out_ptr)
            _r_store(acc2, sc, offs + TN * N, gl.expand_dims(rm + TN, 0) < M, out_ptr)

@gluon.jit
def _g12wr_kernel(dlo, dhi, desc, dx, mask_ptr, scale_ptr, rowmap_ptr, out_ptr, M, cst, N: gl.constexpr,
                  K: gl.constexpr, NR: gl.constexpr, NX: gl.constexpr, WREGS: gl.constexpr, PREGS: gl.constexpr):
    KD: gl.constexpr = 4
    NKC: gl.constexpr = K // 64
    tile = gl.program_id(0)
    sp = gl.program_id(1)
    rec0 = (tile + sp) * NKC
    r_lo = gl.allocate_shared_memory(gl.uint8, [NR, 16 * KD, 256], dlo.layout)
    r_hi = gl.allocate_shared_memory(gl.uint8, [NR, 8 * KD, 256], dhi.layout)
    e2 = gl.allocate_shared_memory(gl.int32, [NKC // KD, 8], desc.layout)
    e_s = e2._reinterpret(gl.int32, [NKC // KD, 1, 8], _E3_SL)
    x_s = gl.allocate_shared_memory(gl.bfloat16, [NX * KD, 32, 64], dx.layout)
    acc_sa = gl.allocate_shared_memory(gl.float32, [64, 16], _ACC16_SL)
    acc_sb = gl.allocate_shared_memory(gl.float32, [64, 16], _ACC16_SL)
    rfull = gl.allocate_shared_memory(gl.int64, [NR, 1], hmbar.MBarrierLayout())
    rempty = gl.allocate_shared_memory(gl.int64, [NR, 1], hmbar.MBarrierLayout())
    xfull = gl.allocate_shared_memory(gl.int64, [NX, 1], hmbar.MBarrierLayout())
    xempty = gl.allocate_shared_memory(gl.int64, [NX, 1], hmbar.MBarrierLayout())
    accf = gl.allocate_shared_memory(gl.int64, [1], hmbar.MBarrierLayout())
    efull = gl.allocate_shared_memory(gl.int64, [1], hmbar.MBarrierLayout())
    for i in gl.static_range(NR):
        hmbar.init(rfull.index(i), count=1)
        hmbar.init(rempty.index(i), count=1)
    for i in gl.static_range(NX):
        hmbar.init(xfull.index(i), count=1)
        hmbar.init(xempty.index(i), count=1)
    hmbar.init(accf, count=1)
    hmbar.init(efull, count=1)
    gl.warp_specialize([
        (_r_worker, (r_lo, r_hi, e_s, x_s, acc_sa, acc_sb, rfull, rempty, xfull, xempty, accf, efull, mask_ptr,
                     scale_ptr, rowmap_ptr, out_ptr, M, tile * 64, cst, 0, N, NKC, NR, NX)),
        (_r_worker, (r_lo, r_hi, e_s, x_s, acc_sa, acc_sb, rfull, rempty, xfull, xempty, accf, efull, mask_ptr,
                     scale_ptr, rowmap_ptr, out_ptr, M, tile * 64, cst, 1, N, NKC, NR, NX)),
        (_w_rprod, (dlo, dhi, desc, r_lo, r_hi, e2, rfull, rempty, efull, rec0, tile, sp, N // 64, NKC, NR, KD)),
        (_w_xprod, (dx, x_s, xfull, xempty, sp * NKC * 64, NKC, NX, KD)),
    ], [4, 1, 1], [WREGS, PREGS, PREGS])

def g12w(x, st, out=None):
    """x [m <= 32, k] BF16 (contiguous) times the prepared weights: BF16 [m, n] (PDL launch)."""
    m, k = x.shape
    n = st["n"]
    assert k == st["k"] and m <= 32
    dx = _GTD.from_tensor(x, [32, 64], _X_TMA)
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _g12wr_kernel[(n // 64, 1)](st["dlo"], st["dhi"], st["desc"], dx, st["words"], st["scale"], st["rowmap"], out, m,
                                0x38383838, N=n, K=k, NR=G12W_NR, NX=G12W_NX, WREGS=G12W_WREGS, PREGS=G12W_PREGS,
                                num_warps=4, launch_pdl=True)
    return out

def _pooler_pe(x, state, kp=False):
    """The pooler at 8 / 16 / 32 tokens with POOL_NORM's epilogue; kp: the columns in the engine's k' order."""
    m, k = x.shape
    w = state["dense"]["pooler"]
    n = w.shape[0]
    assert x.is_contiguous()
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    st12 = state["g12"].get("mt", {}).get(m)
    if st12 is not None:
        return g12mt(x, st12, state["pre_expert_w"], state["pe_ssq"], out, kp, pdl=bool(_PDL_KW))
    if m in POOL_TMA:
        return _pool_tma(x, out, state, kp)
    bn, bk, split, stages = POOL_NORM_CFG.get(m) or SWAP_CFG[(n, k, m)]  # weights the 12-bit encoder refused
    assert split == 1
    _gemm_swap_kernel[(n // bn,)](x, w, out, m, N=n, K=k, BN=bn, BM=max(16, triton.next_power_of_2(m)), BK=bk,
                                  NW=state["pre_expert_w"], SSQ=state["pe_ssq"], EPI=True, NWPRE=True, KP=kp,
                                  num_warps=4, num_stages=stages, **_PDL_KW)
    return out

@triton.jit
def _pool_epi(acc, rn, rm, M, N: tl.constexpr, SSQ, OUT, NWV, KP: tl.constexpr = False):
    """POOL_NORM's epilogue on the tile's FP32 accumulator [BN rows, BM tokens]: each token's sum of squares into SSQ,
    then the norm weight rows NWV (FP32, loaded before the wait); KP stores the columns in the engine's k' order."""
    tl.atomic_add(SSQ + rm, tl.sum(acc * acc, 0), mask=rm < M)
    acc = acc * NWV[:, None]
    if KP:
        tl.store(OUT + rm[None, :] * N + _kperm(rn)[:, None], acc.to(tl.bfloat16), mask=rm[None, :] < M)
    else:
        tl.store(OUT + rm[None, :] * N + rn[:, None], acc.to(tl.bfloat16), mask=rm[None, :] < M)

@triton.jit
def _kperm(c):
    """Column c's position in the engine's k' order (_e5_pack's: within each 256-wide K block, k' = 32 w + 16 b3 + 8 b2
    + 2 q + b0 for physical k = 64 q + 8 w + 4 b3 + 2 b2 + b0). Also used by _gemm_swap_kernel's KP store."""
    cl = c % 256
    return (c // 256) * 256 + 32 * ((cl // 8) % 8) + 16 * ((cl // 4) % 2) + 8 * ((cl // 2) % 2) + 2 * (cl // 64) \
        + cl % 2

@triton.jit
def _pool_tma_kernel(x_desc, w_desc, OUT, NW, SSQ, M, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr,
                     BM: tl.constexpr, BK: tl.constexpr, KP: tl.constexpr = False):
    # the constant norm weight before the wait (after the K loop it is a cold round trip at the end of the GEMM)
    nwv = tl.load(NW + tl.program_id(0) * BN + tl.arange(0, BN)).to(tl.float32)
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    KB: tl.constexpr = K // BK
    pn = tl.program_id(0)
    acc = tl.zeros((BN, BM), tl.float32)
    for kb in tl.range(0, KB):
        w = w_desc.load([(pn * KB + kb) * BN, 0])  # tile (pn, kb): one contiguous [BN, BK] block
        x = x_desc.load([0, kb * BK])
        acc = tl.dot(w, x.T, acc)
    _pool_epi(acc, pn * BN + tl.arange(0, BN), tl.arange(0, BM), M, N, SSQ, OUT, nwv, KP=KP)

def _pool_tiled(w, bn, bk):
    """Exact repack: tile (n, k) of the [N, K] weight as rows (n * K / bk + k) * bn .. + bn of a [*, bk] matrix."""
    n, k = w.shape
    return w.view(n // bn, bn, k // bk, bk).permute(0, 2, 1, 3).contiguous().view(-1, bk)

def _pool_tma(x, out, state, kp):
    m, k = x.shape
    bn, bk, stages, warps = POOL_TMA[m]
    w = state["pool_tiled"][(bn, bk)]
    n = state["dense"]["pooler"].shape[0]
    bm = max(16, triton.next_power_of_2(m))
    key = (w.data_ptr(), bn, bk, True)
    if key not in _SWAP_TMA_W:
        _SWAP_TMA_W[key] = _TTD.from_tensor(w, [bn, bk])
    _pool_tma_kernel[(n // bn,)](_TTD.from_tensor(x, [bm, bk]), _SWAP_TMA_W[key], out, state["pre_expert_w"],
                                 state["pe_ssq"], m, N=n, K=k, BN=bn, BM=bm, BK=bk, num_warps=warps,
                                 num_stages=stages, KP=kp, launch_pdl=bool(_PDL_KW))
    return out

XB_SMEM = gl.constexpr(gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2))

MMA3_8 = gl.constexpr(gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 8, 16]))

MMA3_16 = gl.constexpr(gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 16, 16]))

OPRE_W_LAYOUT = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)

OPRE_MMA32 = gl.constexpr(gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 32, 16]))

LXO = gl.constexpr(gl.BlockedLayout(size_per_thread=[1, 8], threads_per_warp=[4, 8], warps_per_cta=[4, 1], order=[1, 0]))

LXO8 = gl.constexpr(gl.BlockedLayout(size_per_thread=[1, 4], threads_per_warp=[2, 16], warps_per_cta=[4, 1], order=[1, 0]))

_OPRE_DESC = {}  # weight descriptors, by (data pointer, BN[, KS])

@gluon.jit
def _oproj_pre_kernel(w_desc, x_ptr, out_ptr, M, N: gl.constexpr, K: gl.constexpr, BN: gl.constexpr,
                      BM: gl.constexpr):
    KB: gl.constexpr = K // 64
    mma: gl.constexpr = MMA3_8 if BM == 8 else (MMA3_16 if BM == 16 else OPRE_MMA32)
    n0 = gl.program_id(0) * BN
    w_s = gl.allocate_shared_memory(gl.bfloat16, [KB, BN, 64], w_desc.layout)
    x_s = gl.allocate_shared_memory(gl.bfloat16, [KB, BM, 64], XB_SMEM)
    bar = gl.allocate_shared_memory(gl.int64, [1, 1], hmbar.MBarrierLayout())
    hmbar.init(bar.index(0), count=1)
    hmbar.expect(bar.index(0), KB * BN * 64 * 2)
    for kb in gl.static_range(KB):  # the weight slice, before the wait
        htma.async_copy_global_to_shared(w_desc, [n0, kb * 64], bar.index(0), w_s.index(kb))
    tl.extra.cuda.gdc_wait()  # the attention output is ready (launch_pdl=True launch)
    tl.extra.cuda.gdc_launch_dependents()
    lx: gl.constexpr = LXO8 if BM == 8 else LXO
    rm = gl.arange(0, BM, layout=gl.SliceLayout(1, lx))
    rk = gl.arange(0, 64, layout=gl.SliceLayout(0, lx))
    xo = gl.expand_dims(rm, 1) * K + gl.expand_dims(rk, 0)
    xm = gl.expand_dims(rm < M, 1) & gl.expand_dims(rk >= 0, 0)
    for kb in gl.static_range(KB):  # rows past M feed only output columns that are never stored
        gcp.async_copy_global_to_shared(x_s.index(kb), x_ptr + xo + kb * 64, mask=xm)
    gcp.commit_group()
    gcp.wait_group(0)
    fence_async_shared()
    gl.barrier()
    hmbar.wait(bar.index(0), 0)
    acc = gl.zeros([BN, BM], gl.float32, layout=mma)
    for kb in gl.static_range(KB):  # issued asynchronously, one wait for the chain
        acc = warpgroup_mma(w_s.index(kb), x_s.index(kb).permute((1, 0)), acc, is_async=True)
    acc = warpgroup_mma_wait(0, deps=[acc])
    hmbar.invalidate(bar.index(0))
    n_o = gl.arange(0, BN, layout=gl.SliceLayout(1, mma))
    m_o = gl.arange(0, BM, layout=gl.SliceLayout(0, mma))
    optr = out_ptr + gl.expand_dims(m_o, 0) * N + gl.expand_dims(n0 + n_o, 1)
    gl.store(optr, acc.to(gl.bfloat16), mask=gl.expand_dims(m_o < M, 0) & gl.expand_dims(n_o >= 0, 1))

def _oproj_pre(x, w, bn):
    m, k = x.shape
    n = w.shape[0]
    key = (w.data_ptr(), bn)
    if key not in _OPRE_DESC:
        _OPRE_DESC[key] = _GTD.from_tensor(w, [bn, 64], OPRE_W_LAYOUT)
    bm = 8 if m <= 8 else (16 if m <= 16 else 32)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _oproj_pre_kernel[(n // bn,)](_OPRE_DESC[key], x, out, m, N=n, K=k, BN=bn, BM=bm, launch_pdl=True, num_warps=4)
    return out

_UPRE_CNT = {}  # self-resetting per-tile arrival counters, by (device, tiles)

@gluon.jit
def _pre_sk_kernel(w_desc, x_ptr, out_ptr, part_ptr, cnt_ptr, M, OUT_STRIDE, N: gl.constexpr, K: gl.constexpr,
                   BN: gl.constexpr, BM: gl.constexpr, KS: gl.constexpr):
    KC: gl.constexpr = K // KS
    KB: gl.constexpr = KC // 64
    mma: gl.constexpr = MMA3_8 if BM == 8 else (MMA3_16 if BM == 16 else OPRE_MMA32)
    pid_n = gl.program_id(0)
    pid_k = gl.program_id(1)
    n0 = pid_n * BN
    k0 = pid_k * KC
    w_s = gl.allocate_shared_memory(gl.bfloat16, [KB, BN, 64], w_desc.layout)
    x_s = gl.allocate_shared_memory(gl.bfloat16, [KB, BM, 64], XB_SMEM)
    bar = gl.allocate_shared_memory(gl.int64, [1, 1], hmbar.MBarrierLayout())
    hmbar.init(bar.index(0), count=1)
    hmbar.expect(bar.index(0), KB * BN * 64 * 2)
    for kb in gl.static_range(KB):  # the weight slice, before the wait
        htma.async_copy_global_to_shared(w_desc, [n0, k0 + kb * 64], bar.index(0), w_s.index(kb))
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    lx: gl.constexpr = LXO8 if BM == 8 else LXO
    rm = gl.arange(0, BM, layout=gl.SliceLayout(1, lx))
    rk = gl.arange(0, 64, layout=gl.SliceLayout(0, lx))
    xo = gl.expand_dims(rm, 1) * K + k0 + gl.expand_dims(rk, 0)
    xm = gl.expand_dims(rm < M, 1) & gl.expand_dims(rk >= 0, 0)
    for kb in gl.static_range(KB):
        gcp.async_copy_global_to_shared(x_s.index(kb), x_ptr + xo + kb * 64, mask=xm)
    gcp.commit_group()
    gcp.wait_group(0)
    fence_async_shared()
    gl.barrier()
    hmbar.wait(bar.index(0), 0)
    acc = gl.zeros([BN, BM], gl.float32, layout=mma)
    for kb in gl.static_range(KB):
        acc = warpgroup_mma(w_s.index(kb), x_s.index(kb).permute((1, 0)), acc, is_async=True)
    acc = warpgroup_mma_wait(0, deps=[acc])
    hmbar.invalidate(bar.index(0))
    n_o = gl.arange(0, BN, layout=gl.SliceLayout(1, mma))
    m_o = gl.arange(0, BM, layout=gl.SliceLayout(0, mma))
    omask = gl.expand_dims(m_o < M, 0) & gl.expand_dims(n_o >= 0, 1)
    ooff = gl.expand_dims(m_o, 0) * OUT_STRIDE + gl.expand_dims(n0 + n_o, 1)
    # this split's FP32 partial [KS, M, N]; the tile's last arriver sums them in split order
    poff = gl.expand_dims(m_o, 0) * N + gl.expand_dims(n0 + n_o, 1)
    gl.store(part_ptr + pid_k * M * N + poff, acc, mask=omask)
    gl.barrier()
    done = gl.atomic_add(cnt_ptr + pid_n, 1, sem="acq_rel")  # the arrival itself acquires the others' partials
    if done == KS - 1:
        z0 = done - (KS - 1)  # == 0; makes the reloads depend on the acquiring atomic
        gl.barrier()
        tot = gl.zeros([BN, BM], gl.float32, layout=mma)
        for sp in gl.static_range(KS):
            tot += gl.load(part_ptr + sp * M * N + poff + z0, mask=omask, other=0.0, cache_modifier=".cg")
        gl.store(out_ptr + ooff, tot.to(gl.bfloat16), mask=omask)
        gl.atomic_xchg(cnt_ptr + pid_n, 0)

def _pre_sk(x, w, out, bn, ks):
    """x [m, K] times the slice w [N, K] (KS > 1 splits along K) into out (row stride out.stride(0))."""
    m, k = x.shape
    n = w.shape[0]
    assert ks > 1
    key = (w.data_ptr(), bn, ks)
    if key not in _OPRE_DESC:
        _OPRE_DESC[key] = _GTD.from_tensor(w, [bn, 64], OPRE_W_LAYOUT)
    ckey = (x.device, n // bn)
    if ckey not in _UPRE_CNT:
        _UPRE_CNT[ckey] = torch.zeros(n // bn, dtype=torch.int32, device=x.device)
    part = torch.empty((ks, m, n), dtype=torch.float32, device=x.device)
    bm = 8 if m <= 8 else (16 if m <= 16 else 32)
    _pre_sk_kernel[(n // bn, ks)](_OPRE_DESC[key], x, out, part, _UPRE_CNT[ckey], m, out.stride(0), N=n, K=k, BN=bn,
                                  BM=bm, KS=ks, launch_pdl=True, num_warps=4)
    return out

import ctypes

G12_XLO, G12_XHI = 79, 174    # x: nonzero |x| in [2^-48, 2^48) (bf16 exponent field 79 .. 174), else the exact path

G12_EMIN, G12_EMAX = 87, 138  # rows: nonzero |w| in [2^-40, 2^12) (exponent field 87 .. 138), else not encoded

G12G_LAYOUTS = {"pooler": dict(ncw=16, e=8, c=2), "qkv": dict(ncw=8, e=2, c=16)}  # the reference GEMVs' thread layouts

G12_QKV_CFG = dict(rb=4, ns=8, infl=6)  # rows per reduction batch (116 CTAs x 20 rows), ring slots, rows in flight

_G12G_SRC = r"""// g12g: the one-token qkv GEMV (y = W x, W BF16 [2304, 8192] stored as 12-bit rows) on SM90, bit-identical to the
// reference Triton GEMV (_gemv_kernel: BN 1, BK 512, 8 warps).
//
// Row format (12288 B per row; g12_proj.py's g12g_encode): per row emax = the largest exponent of its nonzero
// weights. A weight with exponent in [emax - 15, emax] is a 12-bit code (sign, 4-bit offset o, 7-bit mantissa): the
// lo bytes [thread][32] (o's low bit | mantissa), then one hi word per 8 weights (signs and o's 3 high bits). Every
// other weight (zero, or below the window) is an escape: its exact FP32 bits in the CTA's blob, patched in place.
//
// Decode (dec8: one funnel shift, 4 LOP3, 8 PRMT per 8 weights) builds each weight's FP32 bits with exponent field
// 112 + o, i.e. w 2^k with k = 127 - emax. Every product and partial sum is then the reference's times 2^k exactly
// (all values stay normal: rows' nonzero |w| in [2^-40, 2^12), checked at prepare, and x's nonzero |x| in
// [2^-48, 2^48), checked here per CTA), and the row total times 2^-k (one multiply by a power of two) is the
// reference's FP32 sum bit for bit. Out of range, a CTA decodes the exact weights instead (consume<true>), which is
// exact for any x, inf and NaN included.
//
// Summation order = the reference's (Triton 3.8 on sm_90, read from its PTX): thread t = 32 w + l owns columns
// c (E NT) + E t + e (chain step c, accumulator e); the E = 2 accumulators added, the lanes' xor butterfly
// (16 .. 1), then the 8 warps' (4, 2, 1).
//
// Launch: 116 CTAs x 20 rows (the last CTA 4), NCW 8 consumer warps + 1 producer warp; a ring of NS 8 row slots in
// shared memory filled by cp.async.bulk (evict-first), infl rows in flight. The producer lane initialises the
// barriers and issues the blob and the ring's first fill from the code next to the entry: ptxas places the
// warp-specialized producer branch past the ~60 KB of consumer code, and in the layer (code cold after the L2 flush)
// a first copy issued from there waits for a second cold fetch. The consumers meet the producer at named barrier 3
// after their x loads. Rows and blob offsets come from blockIdx (p.per, p.nrows, p.bstr), so the first copies wait
// for no load. PDL: the consumers wait (griddepcontrol.wait) before reading x and let the dependents launch after it.
//
// From the host: NCW 8, E 2, C 16 (the qkv layout), RB 4 (rows per reduction batch), NS 8, OFF_RING.

typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
typedef unsigned char u8;

#define NT (NCW * 32)
#define W (E * C)                // weights per thread per row
#define SLOT 12288
#define NTHR (NT + 32)
#define OFF_BAR 0                // full[NS], empty[NS], ebar
#define OFF_RED 384              // per-warp row sums [2][RB][NCW] FP32
#define OFF_ESC (OFF_RED + 2 * RB * NCW * 4)
static_assert(E == 2 && W == 32, "g12g is built for the qkv layout (E 2, C 16)");

extern __shared__ __align__(1024) u8 smem[];

struct Params {
    const u16* x; const u8* rows; const int* row0; const u32* blob; const int* boff; u16* out; float* dbg;
    u64* stamps;  // optional %globaltimer stamps per CTA (null in the layer)
    int xlo; int xhi; u32 km0; u32 kc0; u32 km1; u32 kc1;  // dec8's masks and exponent bits (opaque to ptxas)
    int infl;     // rows in flight per CTA (<= NS)
    int* sig;     // optional throttle (null in the layer): [0] a concurrent kernel's done count, [1] this kernel's
                  // launches so far, [2] CTAs finished in this launch
    int sig_target; int infl_lo;  // until [0] reaches ([1] + 1) sig_target only infl_lo rows in flight
    int per; int nrows; int bstr;  // rows per CTA, rows, blob words per CTA (runtime values: as compile-time constants
                                   // ptxas specialized the loops, 166 registers instead of 128)
};

__device__ __forceinline__ u32 smem_u32(const void* p) {
    u32 r; asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p)); return r; }
__device__ __forceinline__ void mbar_init(u32 b, u32 c) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(c) : "memory"); }
__device__ __forceinline__ void mbar_expect(u32 b, u32 tx) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(tx) : "memory"); }
__device__ __forceinline__ void mbar_arrive(u32 b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void mbar_wait(u32 b, u32 ph) {
    u32 ok;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                     : "=r"(ok) : "r"(b), "r"(ph) : "memory");
    } while (!ok);
}
__device__ __forceinline__ void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory"); }
__device__ __forceinline__ void bulk_g2s_ef(u32 dst, const void* src, u32 bytes, u32 bar, u64 pol) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory"); }
__device__ __forceinline__ u64 policy_evict_first() {
    u64 pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol)); return pol; }
__device__ __forceinline__ uint4 lds128(u32 a) {
    uint4 v; asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
    return v; }
__device__ __forceinline__ u32 lds8(u32 a) {
    u32 v; asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(a) : "memory"); return v; }
__device__ __forceinline__ u32 lds32(u32 a) {
    u32 v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory"); return v; }
__device__ __forceinline__ void sts32(u32 a, u32 v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
__device__ __forceinline__ int ld_acquire(const int* p) {
    int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ u64 gtimer() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void bar_sync(u32 id, u32 n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(u32 id, u32 n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ int bar_or(u32 id, u32 n, int c) {
    int r;
    asm volatile("{ .reg .pred p, q; setp.ne.s32 q, %1, 0; bar.red.or.pred p, %2, %3, q; selp.s32 %0, 1, 0, p; }"
                 : "=r"(r) : "r"(c), "r"(id), "r"(n) : "memory");
    return r;
}
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) { u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ u16 f2bf(float x) { u16 h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x)); return h; }
__device__ __forceinline__ int xbad(u32 u, int lo, int hi) {  // a bf16 x outside [2^(lo-127), 2^(hi-126)) (or not finite)
    const int e = (int)((u >> 7) & 0xffu);
    return (u & 0x7fffu) != 0u && (e < lo || e > hi);
}

// 8 weights from one hi word N and two lo words L0 (weights 0..3), L1 (4..7): FP32 bits s | 112 + o | m | 0
__device__ __forceinline__ void dec8(const u32* k, u32 N, u32 L0, u32 L1, u32* F) {
    const u32 NB = __funnelshift_l(N, N, 4);
    const u32 H0 = (N & k[0]) | k[1], H1 = (N & k[2]) | k[3];
    const u32 H2 = (NB & k[0]) | k[1], H3 = (NB & k[2]) | k[3];
    F[0] = prmt(H0, L0, 0x0422u); F[1] = prmt(H0, L0, 0x1522u); F[2] = prmt(H1, L0, 0x2600u); F[3] = prmt(H1, L0, 0x3700u);
    F[4] = prmt(H2, L1, 0x0422u); F[5] = prmt(H2, L1, 0x1522u); F[6] = prmt(H3, L1, 0x2600u); F[7] = prmt(H3, L1, 0x3700u);
}

// the E accumulators as Triton 3.8 adds them on sm_90 (a pairwise tree)
template <int N>
__device__ __forceinline__ float tree(const float* a) {
    if constexpr (N == 1) return a[0];
    else return tree<N / 2>(a) + tree<N / 2>(a + N / 2);
}
__device__ __forceinline__ float fold(const float* a) {
    return tree<E>(a);
}

// the lanes' butterfly (16, 8, .., 1) as a reduce-scatter over CNT rows: split levels first (lane bit D set: the
// upper half of the rows), then plain levels; all distances compile-time
template <int D>
__device__ __forceinline__ void rs_plain(float* h) {
    if constexpr (D >= 1) {
        h[0] = h[0] + __shfl_xor_sync(0xffffffffu, h[0], D);
        rs_plain<D / 2>(h);
    }
}
template <int CNT, int D>
__device__ __forceinline__ void rs_split(float* h, int lane) {
    if constexpr (CNT > 1) {
        const bool up = lane & D;
        #pragma unroll
        for (int r = 0; r < CNT / 2; r++)
            h[r] = (up ? h[r + CNT / 2] : h[r]) + __shfl_xor_sync(0xffffffffu, up ? h[r] : h[r + CNT / 2], D);
        rs_split<CNT / 2, D / 2>(h, lane);
    } else {
        rs_plain<D>(h);
    }
}
// the warps' butterfly (H, H / 2, .., 1) on one lane's copy of the NCW warp sums
template <int H>
__device__ __forceinline__ void wtree(float* v) {
    if constexpr (H >= 1) {
        #pragma unroll
        for (int q = 0; q < H; q++) v[q] = v[q] + v[q + H];
        wtree<H / 2>(v);
    }
}

// The consumer warps: the CTA's n rows in batches of RB. Per row: wait for its slot, load the 12-bit codes, release
// the slot, decode (EXACT: the true exponents instead of the 2^k-scaled ones), patch this warp's escapes, the E
// chains of C FMAs. Per batch: the lanes' butterfly as a reduce-scatter over the batch's rows, then each row's NCW
// warp sums through shared memory, finished (the warps' butterfly, x 2^-k, BF16) by one warp per row.
template <bool EXACT>
__device__ __forceinline__ void consume(const Params& p, u32 sb, int w, int lane, int n, int r0, const float* xx) {
    const int t = w * 32 + lane;
    const int nb = n / RB;
    const u32 blob = sb + OFF_ESC, emx = blob + 64, bmask = emx + n + w * nb;
    const u32 e0 = (64 + n + NCW * nb + 7) & ~7;  // the entries' first byte
    u32 ep = blob + e0 + 8 * lds32(blob + 4 * w);
    int ej = (int)(lds32(ep) >> 16);
    u32 k[4] = {p.km0, p.kc0, p.km1, p.kc1};
    #pragma unroll
    for (int q = 0; q < 4; q++) k[q] = __shfl_sync(0xffffffffu, k[q], 0);  // in registers (not reloaded per row)
    const u32 lo_off = OFF_RING + t * W, hi_off = OFF_RING + 8192 + t * (W / 2);
    for (int b = 0; b < nb; b++) {
        const int s0 = (b % (NS / RB)) * RB;          // the batch's first slot
        const u32 ph = (u32)((b / (NS / RB)) & 1);
        const u32 full = sb + OFF_BAR + s0 * 8, empty = sb + OFF_BAR + (NS + s0) * 8, ring = sb + s0 * SLOT;
        const u32 em = __reduce_or_sync(0xffffffffu, lds8(bmask + b));  // rows with this warp's escapes (uniform)
        float acc[RB];
        #pragma unroll
        for (int jj = 0; jj < RB; jj++) {
            const int j = b * RB + jj;
            mbar_wait(full + jj * 8, ph);
            if (p.stamps && t == 0 && (j == 0 || j == n - 1)) p.stamps[blockIdx.x * 8 + (j == 0 ? 2 : 3)] = gtimer();
            u32 L[W / 4], H[W / 8];
            #pragma unroll
            for (int q = 0; q < W / 16; q++) {
                const uint4 v = lds128(ring + jj * SLOT + lo_off + 16 * q);
                L[4 * q] = v.x; L[4 * q + 1] = v.y; L[4 * q + 2] = v.z; L[4 * q + 3] = v.w;
            }
            #pragma unroll
            for (int q = 0; q < W / 32; q++) {
                const uint4 v = lds128(ring + jj * SLOT + hi_off + 16 * q);
                H[4 * q] = v.x; H[4 * q + 1] = v.y; H[4 * q + 2] = v.z; H[4 * q + 3] = v.w;
            }
            // one row late (ring-audit, Oct 29): an arrive right after this row's loads can retire before their data
            // is back; row j's arrive frees row j - 1's slot (the producer needs infl >= 2 rows in flight)
            if (j > 0) mbar_arrive(sb + OFF_BAR + (NS + (s0 + jj + NS - 1) % NS) * 8);  // row j - 1's slot
            u32 F[W];
            #pragma unroll
            for (int g = 0; g < W / 8; g++) dec8(k, H[g], L[2 * g], L[2 * g + 1], F + 8 * g);
            u32 adj = 0u;
            if (EXACT) {  // the exact weights: exponent field 112 + o -> e = base + o
                adj = (u32)(((int)lds8(emx + j) - 127) << 23);
                #pragma unroll
                for (int q = 0; q < W; q++) F[q] += adj;
            }
            if (__builtin_expect((em >> jj) & 1u, 0)) {  // this warp's escapes in this row (entries in row order)
                do {
                    const u32 key = lds32(ep);
                    u32 v = lds32(ep + 4);
                    if (EXACT && (v & 0x7fffffffu)) v += adj;
                    const int kk = (int)((key >> 8) & 31u) == lane ? (int)(key & 255u) : W;
                    #pragma unroll
                    for (int q = 0; q < W; q++) F[q] = q == kk ? v : F[q];
                    ep += 8;
                    ej = (int)(lds32(ep) >> 16);
                } while (ej == j);
            }
            float a[E];
            #pragma unroll
            for (int e = 0; e < E; e++) a[e] = __fmaf_rn(__uint_as_float(F[e]), xx[e], 0.f);
            #pragma unroll
            for (int c = 1; c < C; c++) {
                #pragma unroll
                for (int e = 0; e < E; e++) a[e] = __fmaf_rn(__uint_as_float(F[c * E + e]), xx[c * E + e], a[e]);
            }
            acc[jj] = fold(a);
        }
        // the lanes' butterfly (16, 8, .., 1) as a reduce-scatter over the batch's rows: the first log2(RB) levels
        // split the rows (lane bit set: the upper half), the rest as is; lane l then holds row l >> (5 - log2 RB)
        rs_split<RB, 16>(acc, lane);
        const float* h = acc;
        constexpr int LG = RB == 1 ? 0 : RB == 2 ? 1 : RB == 4 ? 2 : 3;
        const u32 red = sb + OFF_RED + (u32)(b & 1) * (RB * NCW * 4);
        if ((lane & ((32 >> LG) - 1)) == 0) sts32(red + ((lane >> (5 - LG)) * NCW + w) * 4, __float_as_uint(h[0]));
        bar_sync(1, NT);
        constexpr int WPR = NCW / RB;  // warps per row: row jj finished by warp jj WPR + b % WPR
        if (w % WPR == b % WPR && lane == 0) {  // the warps' butterfly (NCW / 2, .., 1) for that row
            const int jj = w / WPR, j = b * RB + jj;
            float v[NCW];
            #pragma unroll
            for (int q = 0; q < NCW / 4; q++) {
                const uint4 u = lds128(red + (jj * NCW + 4 * q) * 4);
                v[4 * q] = __uint_as_float(u.x); v[4 * q + 1] = __uint_as_float(u.y);
                v[4 * q + 2] = __uint_as_float(u.z); v[4 * q + 3] = __uint_as_float(u.w);
            }
            wtree<NCW / 2>(v);
            float dd = v[0];
            if (!EXACT) dd = dd * __int_as_float((int)lds8(emx + j) << 23);  // x 2^(emax - 127) = 2^-k, exact
            p.out[r0 + j] = f2bf(dd);
            if (p.dbg) p.dbg[r0 + j] = dd;  // the FP32 total (checks; null in the layer)
            if (p.stamps && j == n - 1) p.stamps[blockIdx.x * 8 + 4] = gtimer();
        }
    }
}

extern "C" __global__ void __launch_bounds__(NTHR, 1) g12g(const Params p) {
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const u32 sb = smem_u32(smem);
    const u32 full = sb + OFF_BAR, empty = full + NS * 8, ebar = full + 2 * NS * 8;
    const int c = blockIdx.x, r0 = c * p.per, n = min(p.per, p.nrows - r0);
    if (tid == NT) {  // the producer lane: barriers, then the blob and the ring's first fill (code next to the entry)
        if (p.stamps) p.stamps[c * 8] = gtimer();
        for (int i = 0; i < NS; i++) { mbar_init(full + i * 8, 1); mbar_init(empty + i * 8, NT); }
        mbar_init(ebar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        const u64 pol0 = policy_evict_first();
        mbar_expect(ebar, p.bstr * 4);
        bulk_g2s(sb + OFF_ESC, p.blob + c * p.bstr, p.bstr * 4, ebar);
        const int j1 = min(p.infl, n);
        for (int j = 0; j < j1; j++) {
            mbar_expect(full + j * 8, SLOT);
            bulk_g2s_ef(sb + OFF_RING + j * SLOT, p.rows + (size_t)(r0 + j) * SLOT, SLOT, full + j * 8, pol0);
        }
    }
    if (w == NCW) { __syncwarp(); bar_arrive(3, NTHR); }  // the consumers sync on it after their x loads
    if (w == NCW) {  // producer: the rest of the CTA's rows through the ring
        if (lane == 0) {
            const u64 pol = policy_evict_first();
            bool ramped = p.sig == nullptr;
            const int target = p.sig ? (ld_acquire(p.sig + 1) + 1) * p.sig_target : 0;  // this launch's count
            for (int j = min(p.infl, n); j < n; j++) {  // (from the first refill)
                if (!ramped) ramped = ld_acquire(p.sig) - target >= 0;  // wrap-safe
                const int sl = j % NS, jw = j - (ramped ? p.infl : p.infl_lo);  // row jw consumed: slot sl is free
                if (jw >= 0) mbar_wait(empty + (jw % NS) * 8, (jw / NS) & 1);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // generic reads before the async refill
                mbar_expect(full + sl * 8, SLOT);
                bulk_g2s_ef(sb + OFF_RING + sl * SLOT, p.rows + (size_t)(r0 + j) * SLOT, SLOT, full + sl * 8, pol);
            }
            if (p.sig && atomicAdd(p.sig + 2, 1) == (int)gridDim.x - 1) {  // the last CTA: the launch count + 1
                p.sig[2] = 0;  // (no wait for the other kernel: a late count only throttles the next launch longer)
                __threadfence();
                atomicAdd(p.sig + 1, 1);
            }
        }
        return;
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // x: this thread's columns c (E NT) + E t + e, as FP32 (exact), range-checked
    float xx[W];
    int bad = 0;
    #pragma unroll
    for (int cc = 0; cc < C; cc++) {
        const u16* xp = p.x + cc * (E * NT) + E * tid;
        const u32 xw[1] = {*(const u32*)xp};
        #pragma unroll
        for (int q = 0; q < E / 2; q++) {
            xx[cc * E + 2 * q] = __uint_as_float(xw[q] << 16);
            xx[cc * E + 2 * q + 1] = __uint_as_float(xw[q] & 0xffff0000u);
            bad |= xbad(xw[q] & 0xffffu, p.xlo, p.xhi) | xbad(xw[q] >> 16, p.xlo, p.xhi);
        }
    }
    bad = bar_or(2, NT, bad);
    if (p.stamps && tid == 0) p.stamps[c * 8 + 1] = gtimer();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    bar_sync(3, NTHR);  // the producer lane has initialised the barriers
    mbar_wait(ebar, 0);
    if (bad) consume<true>(p, sb, w, lane, n, r0, xx);
    else consume<false>(p, sb, w, lane, n, r0, xx);
}
"""

class _G12GParams(ctypes.Structure):
    _fields_ = [("x", ctypes.c_void_p), ("rows", ctypes.c_void_p), ("row0", ctypes.c_void_p),
                ("blob", ctypes.c_void_p), ("boff", ctypes.c_void_p), ("out", ctypes.c_void_p),
                ("dbg", ctypes.c_void_p), ("stamps", ctypes.c_void_p), ("xlo", ctypes.c_int), ("xhi", ctypes.c_int),
                ("km0", ctypes.c_uint), ("kc0", ctypes.c_uint), ("km1", ctypes.c_uint), ("kc1", ctypes.c_uint),
                ("infl", ctypes.c_int), ("sig", ctypes.c_void_p), ("sig_target", ctypes.c_int),
                ("infl_lo", ctypes.c_int), ("per", ctypes.c_int), ("nrows", ctypes.c_int), ("bstr", ctypes.c_int)]

def _g12g_split(n, nsm, rb):
    """Rows per CTA: equal multiples of RB (the last CTA gets the rest), as few CTAs as that allows."""
    assert n % rb == 0
    per = rb * -(-n // (rb * nsm))
    row0 = list(range(0, n, per)) + [n]
    return row0

def _g12g_u32(t64):
    t64 = t64 & 0xFFFFFFFF
    return torch.where(t64 >= 2 ** 31, t64 - 2 ** 32, t64).to(torch.int32)

def g12g_encode(w, lay):
    """BF16 [N, 8192] -> (rows uint8 [N, 12288], emax int32 [N], escapes (row, col, FP32 bits), info) or (None, ..,
    reason). Every coded weight's decode (an exact emulation of dec8) is checked against w 2^k."""
    N, K = w.shape
    ncw, E, C = lay["ncw"], lay["e"], lay["c"]
    NT, Wt = 32 * ncw, E * C
    assert K == 8192 == C * E * NT
    b = w.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    s, e, m = b >> 15, (b >> 7) & 0xFF, b & 0x7F
    nz = (b & 0x7FFF) != 0
    emax = torch.where(nz, e, torch.full_like(e, -1)).amax(1)
    emin = torch.where(nz, e, torch.full_like(e, 999)).amin(1)
    if int(emax.min()) < G12_EMIN or int(emin.min()) < G12_EMIN or int(emax.max()) > G12_EMAX:
        return None, None, None, (f"weights outside [2^-40, 2^12): exponent fields {int(emin.min())} .. "
                                  f"{int(emax.max())}, smallest row max {int(emax.min())}")
    base = (emax - 15)[:, None]
    o = e - base
    coded = nz & (o >= 0)
    k = (127 - emax)[:, None]
    oc, sc, mc = torch.where(coded, o, 0), torch.where(coded, s, 0), torch.where(coded, m, 0)

    def tm(a):  # column c (E NT) + E t + e -> [N, t, groups of 8 of q = c E + e, 8]
        return a.view(N, C, NT, E).permute(0, 2, 1, 3).reshape(N, NT, Wt // 8, 8)

    lo = tm(((oc & 1) << 7) | mc)
    sg, og = tm(sc), tm(oc)
    o3, o2, o1 = (og >> 3) & 1, (og >> 2) & 1, (og >> 1) & 1
    word = torch.zeros((N, NT, Wt // 8), dtype=torch.int64, device=w.device)
    for j in range(4):  # weights 0..3 of a group: hi byte j of N
        word |= (sg[..., j] << (8 * j + 7)) | (o3[..., j] << (8 * j + 2)) | (o2[..., j] << (8 * j + 1)) | (o1[..., j] << (8 * j))
    for j in range(4):  # weights 4..7: hi byte j of rotl(N, 4)
        i = 4 + j
        word |= ((sg[..., i] << (8 * j + 3)) | (o3[..., i] << ((8 * j - 2) % 32)) | (o2[..., i] << ((8 * j - 3) % 32))
                 | (o1[..., i] << ((8 * j - 4) % 32)))
    NB = ((word << 4) | (word >> 28)) & 0xFFFFFFFF
    hib = torch.stack([((word >> (8 * j)) & 0x87) | 0x38 for j in range(4)]
                      + [((NB >> (8 * j)) & 0x87) | 0x38 for j in range(4)], dim=-1)
    F = (hib << 24) | (lo << 16)
    want = ((tm(b) << 16) + (tm(k.expand(N, K)) << 23)) & 0xFFFFFFFF
    cm = tm(coded)
    assert torch.equal(torch.where(cm, F, 0), torch.where(cm, want, 0)), "12-bit decode mismatch"
    rows = torch.cat([lo.to(torch.uint8).reshape(N, 8192),
                      _g12g_u32(word).reshape(N, NT * Wt // 8).view(torch.uint8).reshape(N, 4096)], dim=1).contiguous()
    er, ec = (~coded).nonzero(as_tuple=True)
    eb = b[er, ec]
    ev = torch.where((eb & 0x7FFF) != 0, (eb << 16) + (k[er, 0] << 23), eb << 16) & 0xFFFFFFFF  # w 2^k (zeros kept)
    info = {"escapes": int(er.numel()), "max_row_escapes": int((~coded).sum(1).max())}
    return rows, emax.to(torch.int32), (er, ec, ev), info

def _g12g_blobs(emax, esc, row0, lay, rb, stride=False):
    """Per CTA: [16 warp entry offsets (u32)][emax of its rows (u8)][per warp, per batch: the mask of rows with that
    warp's escapes (u8)][from an 8-byte boundary: entries (key = j << 16 | lane << 8 | q, FP32 bits), each warp's
    ending with 0xFFFF0000], 16-byte padded; -> (blob int32, word offsets int32 [grid + 1], max bytes). stride: every
    CTA's blob at c * (max bytes / 4) words (g12g finds it from blockIdx)."""
    ncw, E = lay["ncw"], lay["e"]
    NT = 32 * ncw
    g = len(row0) - 1
    er, ec, ev = (t.cpu() for t in esc)
    emax = emax.cpu()
    r0 = torch.tensor(row0[:-1])
    cta = torch.searchsorted(torch.tensor(row0[1:]), er, right=True)
    j = er - r0[cta]
    cc, rem = ec // (E * NT), ec % (E * NT)
    t, ee = rem // E, rem % E
    wi, lane, qq = t // 32, t % 32, cc * E + ee
    key = (j << 16) | (lane << 8) | qq
    order = torch.argsort(cta * (1 << 40) + wi * (1 << 32) + key)
    cta, wi, key, ev = cta[order], wi[order], key[order], ev[order]
    words, boff, most = [], [0], 0
    for c in range(g):
        n = row0[c + 1] - row0[c]
        sel = cta == c
        ws, ks, vs = wi[sel].tolist(), key[sel].tolist(), ev[sel].tolist()
        nb = n // rb
        head, ent, masks = [], [], [0] * (ncw * nb)
        for w in range(16):
            head.append(len(ent) // 2)
            for wq, kq, vq in zip(ws, ks, vs):
                if wq == w:
                    ent += [kq, vq]
                    jq = kq >> 16
                    masks[w * nb + jq // rb] |= 1 << (jq % rb)
            ent += [0xFFFF0000, 0]
        by = bytes(torch.tensor(head, dtype=torch.int32).numpy().tobytes()) + bytes(emax[row0[c]:row0[c + 1]].tolist()) \
            + bytes(masks)
        by += bytes(-len(by) % 8)
        body = list(torch.frombuffer(bytearray(by), dtype=torch.int32).tolist()) + ent
        body += [0] * (-len(body) % 4)
        most = max(most, 4 * len(body))
        words += body
        boff.append(len(words))
    if stride:
        padded = []
        for c in range(g):
            body = words[boff[c]:boff[c + 1]]
            padded += body + [0] * (most // 4 - len(body))
        words, boff = padded, [c * (most // 4) for c in range(g + 1)]
    blob = _g12g_u32(torch.tensor(words, dtype=torch.int64))
    return blob, torch.tensor(boff, dtype=torch.int32), most

def g12_proj_prepare(w):
    """The qkv projection's BF16 weights [2304, 8192] -> g12g's state, or None (printed) if a row cannot be encoded."""
    lay = G12G_LAYOUTS["qkv"]
    rb, ns = G12_QKV_CFG["rb"], G12_QKV_CFG["ns"]
    props = torch.cuda.get_device_properties(w.device)
    N = w.shape[0]
    row0 = _g12g_split(N, props.multi_processor_count, rb)
    rows, emax, esc, info = g12g_encode(w, lay)
    if rows is None:
        print("g12: qkv not encoded:", info)
        return None
    blob, boff, most = _g12g_blobs(emax, esc, row0, lay, rb, stride=True)
    off_ring = -(-(384 + 2 * rb * lay["ncw"] * 4 + most) // 128) * 128
    smem = off_ring + ns * 12288
    assert smem <= 227 * 1024 and ns % rb == 0 and rb <= lay["ncw"], (smem, ns, off_ring, rb)
    opts = [f"-DNCW={lay['ncw']}", f"-DE={lay['e']}", f"-DC={lay['c']}", f"-DRB={rb}", f"-DNS={ns}",
            f"-DOFF_RING={off_ring}", "-lineinfo"]
    fn = compile_module(_G12G_SRC, "g12g.cu", opts).function("g12g", smem=smem)
    return {"fn": fn, "grid": len(row0) - 1, "ns": ns, "smem": smem, "rows": rows, "nthr": 32 * lay["ncw"] + 32,
            "row0": torch.tensor(row0, dtype=torch.int32, device=w.device), "blob": blob.to(w.device),
            "boff": boff.to(w.device), "infl": min(ns, G12_QKV_CFG["infl"]), "per": row0[1] - row0[0], "nrows": N,
            "bstr": most // 4}

def g12_proj(x, st):
    """One token: x BF16 [1, 8192] -> BF16 [1, 2304] = W x, bit-identical to the reference GEMV; launched with PDL."""
    assert x.is_contiguous() and x.dtype == torch.bfloat16 and x.numel() == 8192
    out = torch.empty((1, st["rows"].shape[0]), dtype=torch.bfloat16, device=x.device)
    pr = _G12GParams()
    pr.x, pr.rows, pr.row0 = x.data_ptr(), st["rows"].data_ptr(), st["row0"].data_ptr()
    pr.blob, pr.boff, pr.out = st["blob"].data_ptr(), st["boff"].data_ptr(), out.data_ptr()
    pr.dbg = pr.stamps = pr.sig = None
    assert st["infl"] >= 2  # g12g releases a row's slot one row late: one row in flight would deadlock
    pr.infl, pr.sig_target, pr.infl_lo = st["infl"], 0, 1
    pr.km0, pr.kc0, pr.km1, pr.kc1 = 0x00008787, 0x00003838, 0x87870000, 0x38380000
    pr.xlo, pr.xhi = G12_XLO, G12_XHI
    pr.per, pr.nrows, pr.bstr = st["per"], st["nrows"], st["bstr"]
    launch(st["fn"], (st["grid"],), (st["nthr"],), st["smem"], [pr], pdl=True)
    return out

def g12m_encode(w, R, SB=64):
    """BF16 [N, 8192] -> (blocks uint8 [N / R, 16, 8, BLK], emax int32 [N], escapes (row, col, bf16 bits w 2^k), info)
    or (None, None, None, reason). Block (c, w, s): rows c R .. + R - 1, K w 512 + s 64 .. + 63, as lo [kk][mt][lane][8 B]
    then hi [kk][mt][lane][4 B]; lane l = 4 g + t holds rows (g, g + 8) x k (2t, 2t + 1, 2t + 8, 2t + 9) of each m-tile,
    k-step (q 0..7 = a0.lo, a0.hi, a1.lo, ..), the mma.sync A-fragment order. Every coded weight's decode is checked."""
    N, K = w.shape
    assert K == 8192 and N % R == 0 and R % 16 == 0
    MT = R // 16
    b = w.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    s, e, m = b >> 15, (b >> 7) & 0xFF, b & 0x7F
    nz = (b & 0x7FFF) != 0
    emax = torch.where(nz, e, torch.full_like(e, -1)).amax(1)
    emin = torch.where(nz, e, torch.full_like(e, 999)).amin(1)
    if int(emax.min()) < G12_EMIN or int(emin.min()) < G12_EMIN or int(emax.max()) > G12_EMAX:
        return None, None, None, "weights outside [2^-40, 2^12)"
    base = (emax - 15)[:, None]
    o = e - base
    coded = nz & (o >= 0)
    k = (127 - emax)[:, None]
    oc, sc, mc = torch.where(coded, o, 0), torch.where(coded, s, 0), torch.where(coded, m, 0)
    # per CTA c: index tensors [w, s, kk, mt, lane, q] -> (row, col)
    dev = w.device
    nc = N // R
    NSB, KSB = 512 // SB, SB // 16
    wI, sI, kkI, mtI, lI, qI = torch.meshgrid(*(torch.arange(n, device=dev) for n in (16, NSB, KSB, MT, 32, 8)),
                                              indexing="ij")
    g, t = lI // 4, lI % 4
    rowoff = torch.tensor([0, 0, 8, 8, 0, 0, 8, 8], device=dev)[qI]
    # K permuted inside each block (the kernel's x loads): lane (g, t)'s k-step kk takes columns 16 t + 4 kk + (0, 1)
    # (a0 / a1) and + (2, 3) (a2 / a3)
    coloff = torch.tensor([0, 1, 0, 1, 2, 3, 2, 3], device=dev)[qI]
    row_rel = mtI * 16 + g + rowoff
    col = wI * 512 + sI * SB + (SB // 4) * t + 4 * kkI + coloff
    lo_code = ((oc & 1) << 7) | mc
    blocks = torch.empty((nc, NSB, 16, R * SB * 3 // 2), dtype=torch.uint8, device=dev)
    idx_all, ev_all = [], []
    for c in range(nc):
        row = c * R + row_rel
        lo = lo_code[row, col]
        sg, og = sc[row, col], oc[row, col]
        o3, o2, o1 = (og >> 3) & 1, (og >> 2) & 1, (og >> 1) & 1
        word = torch.zeros(lo.shape[:-1], dtype=torch.int64, device=dev)
        for j in range(4):
            word |= (sg[..., j] << (8 * j + 7)) | (o3[..., j] << (8 * j + 2)) | (o2[..., j] << (8 * j + 1)) | (o1[..., j] << (8 * j))
        for j in range(4):
            i = 4 + j
            word |= ((sg[..., i] << (8 * j + 3)) | (o3[..., i] << ((8 * j - 2) % 32)) | (o2[..., i] << ((8 * j - 3) % 32))
                     | (o1[..., i] << ((8 * j - 4) % 32)))
        # the decode check: decA's bf16 halves == (b + (k << 7)) for every coded weight
        NB = ((word << 4) | (word >> 28)) & 0xFFFFFFFF
        hib = torch.stack([((word >> (8 * j)) & 0x87) | 0x38 for j in range(4)]
                          + [((NB >> (8 * j)) & 0x87) | 0x38 for j in range(4)], dim=-1)
        bf = ((hib << 8) | lo) - (k[row, 0] << 7)  # the kernel's __vadd2 of (emax - 127) << 7: the exact weight
        want = b[row, col]
        cm = coded[row, col]
        assert torch.equal(torch.where(cm, bf, 0), torch.where(cm, want, 0)), "12-bit decode mismatch"
        lo_b = lo.to(torch.uint8).reshape(16, NSB, KSB * MT * 32 * 8)
        hi_b = _g12g_u32(word).reshape(16, NSB, KSB * MT * 32).view(torch.uint8).reshape(16, NSB, KSB * MT * 32 * 4)
        blocks[c] = torch.cat([lo_b, hi_b], dim=-1).permute(1, 0, 2)  # [s][w][BLK]: a round is contiguous
        esc = ~cm
        rr, cc_ = row[esc], col[esc]
        idx_all.append(torch.stack([rr, cc_], dim=1))
        # (w_true, w_decoded): the code 0 decodes to 2^(base - 127) (exponent field base = emax - 15, sign +)
        ev_all.append(torch.stack([b[rr, cc_], ((emax[rr] - 15) << 7) & 0xFFFF], dim=1))
    idx, ev = torch.cat(idx_all), torch.cat(ev_all)
    info = {"escapes": int(idx.shape[0]), "max_row_escapes": int((~coded).sum(1).max())}
    return blocks.contiguous(), emax.to(torch.int32), (idx, ev), info

def _g12m_blobs(emax, esc, nc, R):
    """Per CTA: [emax of its R rows (u8)][escapes per row (u8)][from an 8-byte boundary: entries in row order (col |
    local row << 16, w_true bf16 | w_decoded bf16 << 16)], 16-byte padded -> (blob, word offsets, max bytes, max
    escapes per CTA)."""
    idx, ev = esc[0].cpu(), esc[1].cpu()
    emax = emax.cpu()
    words, boff, most, emost = [], [0], 0, 0
    for c in range(nc):
        sel = (idx[:, 0] // R) == c
        ic, vc = idx[sel], ev[sel]
        order = torch.argsort(ic[:, 0] * 8192 + ic[:, 1])
        ic, vc = ic[order], vc[order]
        cnt = [0] * R
        ent = []
        for (rq, cq), (wt, wd) in zip(ic.tolist(), vc.tolist()):
            cnt[rq - c * R] += 1
            ent += [cq | ((rq - c * R) << 16), wt | (wd << 16)]
        assert max(cnt) < 256
        emost = max(emost, len(ent) // 2)
        by = bytes(emax[c * R:(c + 1) * R].tolist()) + bytes(cnt)
        by += bytes(-len(by) % 8)
        body = list(torch.frombuffer(bytearray(by), dtype=torch.int32).tolist()) + ent
        body += [0] * (-len(body) % 4)
        most = max(most, 4 * len(body))
        words += body
        boff.append(len(words))
    return _g12g_u32(torch.tensor(words, dtype=torch.int64)), torch.tensor(boff, dtype=torch.int32), most, emost

G12_POOL8_CFG = dict(R=64, SB=32)  # rows per CTA (64 CTAs) and K per block of the 8-32 token pooler encoding

def g12_pool8_prepare(w):
    """The pooler's BF16 weights [4096, 8192] -> its 12-bit block state for g12mt.py (rows per CTA R, K per block SB),
    or None (printed) if a row cannot be encoded."""
    R, SB = G12_POOL8_CFG["R"], G12_POOL8_CFG["SB"]
    blocks, emax, esc, info = g12m_encode(w, R, SB)
    if blocks is None:
        print("g12: pooler (8-32 tokens) not encoded:", info)
        return None
    nc = w.shape[0] // R
    blob, boff, most, emost = _g12m_blobs(emax, esc, nc, R)
    assert most <= 8192, most  # (g12mt stages the blob in an 8 KB region)
    info.update(R=R, SB=SB, grid=nc, blob_max=most, cta_escapes_max=emost)
    return {"grid": nc, "rows": blocks, "blob": blob.to(w.device), "boff": boff.to(w.device), "n": w.shape[0],
            "info": info}

_G12MT_SRC = r"""
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
typedef unsigned char u8;

// from the host: R, NST, OFF_RING, NESC, SB, NCW, MTOK (8 / 16 / 32), XPF (rounds of x loaded ahead); optional KDIM
// (K, the x row stride: 8192), KW (K per slice: 512), EPI (1: POOL_NORM's epilogue; 0: a plain BF16 store)
#ifndef KDIM
#define KDIM 8192
#endif
#ifndef KW
#define KW 512
#endif
#ifndef EPI
#define EPI 1
#endif
#define NSL (KDIM / KW)        // K slices in the layout (g12m's warps)
#define SPW (NSL / NCW)        // slices per consumer warp
#define NT (NCW * 32)
#define NTHR (NT + 64)  // consumers, the producer warp, the escape warp
#define KSB (SB / 16)
#define NSB (KW / SB)
#define MT (R / 16)
#define NTN (MTOK / 8)
#define XR (SB / 32)           // 16-byte x loads per (slice, block, n-tile) per lane
#define BLK (R * SB * 3 / 2)
#define LO_BYTES (R * SB)
#define STAGE (NSL * BLK)
#define OFF_BAR 0
#define OFF_ESC 2048
#define OFF_XE (OFF_ESC + 8192)          // x at the escapes' columns [NESC][MTOK] FP32
#define OFF_SQ (OFF_XE + NESC * MTOK * 4)  // per-warp sums of squares [NCW][MTOK]
#define OFF_EST (OFF_SQ + NCW * MTOK * 4)  // escape start per row [R] int
#define NOUT ((R * MTOK) / NT)

extern __shared__ __align__(1024) u8 smem[];

struct Params {
    const u16* x; const u8* rows; const u32* blob; const int* boff; const u16* nw; float* ssq; u16* out;
    float* dbg;
    int n; int m; u32 km; u32 kc; int kp;
};

__device__ __forceinline__ u32 smem_u32(const void* p) {
    u32 r; asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p)); return r; }
__device__ __forceinline__ void mbar_init(u32 b, u32 c) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(c) : "memory"); }
__device__ __forceinline__ void mbar_expect(u32 b, u32 tx) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(tx) : "memory"); }
__device__ __forceinline__ void mbar_arrive(u32 b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void mbar_wait(u32 b, u32 ph) {
    u32 ok;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                     : "=r"(ok) : "r"(b), "r"(ph) : "memory");
    } while (!ok);
}
__device__ __forceinline__ void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory"); }
__device__ __forceinline__ void bulk_g2s_ef(u32 dst, const void* src, u32 bytes, u32 bar, u64 pol) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory"); }
__device__ __forceinline__ u64 policy_evict_first() {
    u64 pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol)); return pol; }
__device__ __forceinline__ uint2 lds64(u32 a) {
    uint2 v; asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory"); return v; }
__device__ __forceinline__ u32 lds32(u32 a) {
    u32 v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory"); return v; }
__device__ __forceinline__ u32 lds8(u32 a) {
    u32 v; asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(a) : "memory"); return v; }
__device__ __forceinline__ void bar_sync(u32 id, u32 n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) { u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ u16 f2bf(float x) { u16 h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x)); return h; }
__device__ __forceinline__ void mma(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%0, %1, %2, %3};" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int kperm(int c) {  // column c's position in the engine's k' order (_kperm)
    const int cl = c & 255;
    return (c & ~255) + 32 * ((cl >> 3) & 7) + 16 * ((cl >> 2) & 1) + 8 * ((cl >> 1) & 1) + 2 * (cl >> 6) + (cl & 1);
}
// lane (g, t)'s x for slice sl, block s, n-tile nt: XR 16-byte loads (tokens >= m: 0)
__device__ __forceinline__ void xload(const u16* x, int m, int sl, int s, int nt, int g, int t, u32* dst) {
    const int tok = nt * 8 + g;
    #pragma unroll
    for (int h = 0; h < XR; h++) {
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (tok < m) v = *(const uint4*)(x + tok * KDIM + sl * KW + s * SB + (SB / 4) * t + 8 * h);
        dst[4 * h] = v.x; dst[4 * h + 1] = v.y; dst[4 * h + 2] = v.z; dst[4 * h + 3] = v.w;
    }
}

extern "C" __global__ void __launch_bounds__(NTHR, 1) g12mt(const Params p) {
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const u32 sb = smem_u32(smem);
    const u32 fullb = sb + OFF_BAR, emptyb = fullb + NST * 8, ebar = fullb + 2 * NST * 8;
    const int c = blockIdx.x, r0 = c * R;
    if (tid == 0) {
        for (int i = 0; i < NST; i++) { mbar_init(fullb + i * 8, 1); mbar_init(emptyb + i * 8, NCW); }
        mbar_init(ebar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (w == NCW) {  // producer: the blob, then the rounds (every slice's next block, one copy)
        if (lane == 0) {
            const u64 pol = policy_evict_first();
            const int bo = p.boff[c], bl = (p.boff[c + 1] - bo) * 4;
            mbar_expect(ebar, bl);
            bulk_g2s(sb + OFF_ESC, p.blob + bo, bl, ebar);
            const u8* src = p.rows + (size_t)c * NSB * STAGE;
            for (int s = 0; s < NSB; s++) {
                const int sl = s % NST;
                if (s >= NST) mbar_wait(emptyb + sl * 8, (u32)(((s / NST) - 1) & 1));
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // generic reads before the async refill
                mbar_expect(fullb + sl * 8, STAGE);
                bulk_g2s_ef(sb + OFF_RING + sl * STAGE, src + (size_t)s * STAGE, STAGE, fullb + sl * 8, pol);
            }
        }
        return;
    }
    const u32 blob = sb + OFF_ESC, emx = blob, ecnt = blob + R, e0 = blob + ((2 * R + 7) & ~7);
    int* est = (int*)(smem + OFF_EST);
    float* xe = (float*)(smem + OFF_XE);
    if (w == NCW + 1) {  // the escape warp: the epilogue's escape tables, off the consumers' path
        asm volatile("griddepcontrol.wait;" ::: "memory");
        mbar_wait(ebar, 0);
        if (lane == 0) {
            int e = 0;
            for (int r = 0; r < R; r++) { est[r] = e; e += (int)lds8(ecnt + r); }
            est[R] = e;
        }
        __syncwarp();
        const int ne = est[R];
        for (int i = lane; i < ne * MTOK; i += 32) {
            const int e = i / MTOK, mm = i % MTOK;
            const int col = (int)(lds32(e0 + 8 * e) & 0xffffu);
            xe[i] = mm < p.m ? __uint_as_float((u32)p.x[mm * KDIM + col] << 16) : 0.f;
        }
        asm volatile("bar.arrive 2, %0;" :: "r"(NT + 32) : "memory");
        return;
    }
    float nwr[NOUT];  // the norm weight of this thread's outputs (constant: before the wait)
    #pragma unroll
    for (int i = 0; i < NOUT; i++) nwr[i] = EPI ? __uint_as_float((u32)p.nw[r0 + (tid + i * NT) / MTOK] << 16) : 1.f;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    const int g = lane >> 2, t = lane & 3;
    u32 xw[XPF][SPW][NTN][4 * XR];
    #pragma unroll
    for (int d = 0; d < XPF; d++)
        #pragma unroll
        for (int j = 0; j < SPW; j++)
            #pragma unroll
            for (int nt = 0; nt < NTN; nt++) xload(p.x, p.m, w + j * NCW, d, nt, g, t, xw[d][j][nt]);
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    const u32 km = __shfl_sync(0xffffffffu, p.km, 0), kc = __shfl_sync(0xffffffffu, p.kc, 0);
    // no per-weight exponent re-bias: the decoded weights are w 2^(127 - emax[row]) and each row's FP32 sum is
    // scaled by 2^(emax[row] - 127) in the epilogue (a power of two: the same sum, exactly)
    float acc[NTN][MT][4];
    #pragma unroll
    for (int nt = 0; nt < NTN; nt++)
        #pragma unroll
        for (int mt = 0; mt < MT; mt++) acc[nt][mt][0] = acc[nt][mt][1] = acc[nt][mt][2] = acc[nt][mt][3] = 0.f;
    // unrolled XPF times so xw[s % XPF] is a static index (a dynamic one puts xw in local memory)
#if XPF == 4
    #pragma unroll 4
#elif XPF == 2
    #pragma unroll 2
#else
    #pragma unroll 1
#endif
    for (int s = 0; s < NSB; s++) {
        u32 xc[SPW][NTN][4 * XR];
        #pragma unroll
        for (int j = 0; j < SPW; j++)
            #pragma unroll
            for (int nt = 0; nt < NTN; nt++)
                #pragma unroll
                for (int q = 0; q < 4 * XR; q++) xc[j][nt][q] = xw[s % XPF][j][nt][q];
        if (s + XPF < NSB) {
            #pragma unroll
            for (int j = 0; j < SPW; j++)
                #pragma unroll
                for (int nt = 0; nt < NTN; nt++) xload(p.x, p.m, w + j * NCW, s + XPF, nt, g, t, xw[s % XPF][j][nt]);
        }
        mbar_wait(fullb + (s % NST) * 8, (u32)((s / NST) & 1));
        #pragma unroll
        for (int j = 0; j < SPW; j++) {
            const u32 slot = sb + OFF_RING + (u32)(s % NST) * STAGE + (u32)(w + j * NCW) * BLK;
            #pragma unroll
            for (int kk = 0; kk < KSB; kk++) {
                #pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    const uint2 Lw = lds64(slot + ((kk * MT + mt) * 32 + lane) * 8);
                    const u32 Nw = lds32(slot + LO_BYTES + ((kk * MT + mt) * 32 + lane) * 4);
                    const u32 HA = (Nw & km) | kc, HB = (__funnelshift_l(Nw, Nw, 4) & km) | kc;
                    const u32 a0 = prmt(Lw.x, HA, 0x5140u);
                    const u32 a1 = prmt(Lw.x, HA, 0x7362u);
                    const u32 a2 = prmt(Lw.y, HB, 0x5140u);
                    const u32 a3 = prmt(Lw.y, HB, 0x7362u);
                    #pragma unroll
                    for (int nt = 0; nt < NTN; nt++)
                        mma(acc[nt][mt], a0, a1, a2, a3, xc[j][nt][2 * kk], xc[j][nt][2 * kk + 1]);
                }
            }
        }
        __syncwarp();
#if NST >= 3
        // a slot is released one round late: ptxas issues a round's last shared loads just before the arrive and
        // uses their data after it, so an arrive right after the round could free a slot that is still being read
        if (lane == 0 && s > 0) mbar_arrive(emptyb + ((s + NST - 1) % NST) * 8);
#else
#error "g12mt needs NST >= 3: a same-slot release right after the round's loads races the refill (ring-audit)"
#endif
    }
    bar_sync(1, NT);
    asm volatile("bar.sync 2, %0;" :: "r"(NT + 32) : "memory");  // the escape warp's tables are in
    float* red = (float*)(smem + OFF_RING);  // [NCW][R][MTOK]
    #pragma unroll
    for (int nt = 0; nt < NTN; nt++)
        #pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            const int r = mt * 16 + g, tk = nt * 8 + 2 * t;
            red[(w * R + r) * MTOK + tk] = acc[nt][mt][0];
            red[(w * R + r) * MTOK + tk + 1] = acc[nt][mt][1];
            red[(w * R + r + 8) * MTOK + tk] = acc[nt][mt][2];
            red[(w * R + r + 8) * MTOK + tk + 1] = acc[nt][mt][3];
        }
    bar_sync(1, NT);
    float* ssq_s = (float*)(smem + OFF_SQ);
    float sq = 0.f;  // this thread's token is (tid + i NT) % MTOK = lane % MTOK for every i
    #pragma unroll
    for (int i = 0; i < NOUT; i++) {
        const int o = tid + i * NT, r = o / MTOK, mm = o % MTOK;
        float v = 0.f;
        #pragma unroll
        for (int ww = 0; ww < NCW; ww++) v += red[(ww * R + r) * MTOK + mm];
        v *= __uint_as_float(lds8(emx + r) << 23);  // 2^(emax - 127)
        for (int e = est[r]; e < est[r + 1]; e++) {
            const u32 wv = lds32(e0 + 8 * e + 4);
            const float xv = xe[e * MTOK + mm];
            v = __fmaf_rn(__uint_as_float(wv << 16), xv, v);
            v = __fmaf_rn(-__uint_as_float(wv & 0xffff0000u), xv, v);
        }
        const int n = r0 + r;
        if (p.dbg && mm < p.m) p.dbg[mm * p.n + n] = v;
        sq += v * v;
        if (mm < p.m) p.out[mm * p.n + (p.kp ? kperm(n) : n)] = EPI ? f2bf(v * nwr[i]) : f2bf(v);
    }
#if EPI
    #pragma unroll
    for (int d = MTOK; d < 32; d <<= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
    if (lane < MTOK) ssq_s[w * MTOK + lane] = sq;
    bar_sync(1, NT);
    if (w == 0 && lane < p.m) {
        float v = 0.f;
        #pragma unroll
        for (int ww = 0; ww < NCW; ww++) v += ssq_s[ww * MTOK + lane];
        atomicAdd(p.ssq + lane, v);
    }
#endif
}
"""

class _G12MTParams(ctypes.Structure):
    _fields_ = [("x", ctypes.c_void_p), ("rows", ctypes.c_void_p), ("blob", ctypes.c_void_p), ("boff", ctypes.c_void_p),
                ("nw", ctypes.c_void_p), ("ssq", ctypes.c_void_p), ("out", ctypes.c_void_p), ("dbg", ctypes.c_void_p),
                ("n", ctypes.c_int), ("m", ctypes.c_int), ("km", ctypes.c_uint), ("kc", ctypes.c_uint),
                ("kp", ctypes.c_int)]  # dbg: always null (an optional FP32 dump of the outputs in the kernel)

def _mtok(t):
    return 8 if t <= 8 else (16 if t <= 16 else 32)

def g12mt_build(state):
    """prepare()'s g12mt states and kernels: the unpooler at G12_UNPOOL_MT's token counts (its own encoding) into
    state["g12"]["umt"], the pooler at G12_POOL_MT's over g12m's prepared pooler state into state["g12"]["mt"]."""
    g = state["g12"]
    ust = {}
    for t, cfg in G12_UNPOOL_MT.items():
        if cfg[:3] not in ust:
            ust[cfg[:3]] = g12mt_state(state["dense"]["unpooler"], *cfg[:3], epi=0)
        if ust[cfg[:3]] is not None:
            g.setdefault("umt", {})[t] = g12mt_prepare(ust[cfg[:3]], _mtok(t), *cfg[3:])
    if g.get("pool8_64") is not None:
        g["mt"] = {t: g12mt_prepare(g["pool8_64"], _mtok(t), *cfg) for t, cfg in G12_POOL_MT.items()}

def g12mt_prepare(st8, mtok, ncw=8, nst=3, xpf=1):
    """A g12mt kernel over a prepared 12-bit state st8 (g12m's pooler state or g12mt_state's), for up to mtok tokens."""
    info = st8["info"]
    R, SB = info["R"], info["SB"]
    kdim, kw, epi = info.get("K", 8192), info.get("KW", 512), info.get("EPI", 1)
    nsl = kdim // kw
    assert mtok in (8, 16, 32) and nsl % ncw == 0 and kw // SB >= nst
    assert R * mtok % (ncw * 32) == 0 and R * mtok >= ncw * 32  # NOUT, the outputs per thread, is a whole number >= 1
    nesc = max(8, -(-info["cta_escapes_max"] // 8) * 8)
    blk = R * SB * 3 // 2
    stage = nsl * blk
    off_ring = -(-(2048 + 8192 + nesc * mtok * 4 + ncw * mtok * 4 + (R + 1) * 4 + 256) // 128) * 128
    ring = max(nst * stage, ncw * R * mtok * 4)
    smem = off_ring + ring
    assert smem <= 227 * 1024, smem
    opts = [f"-DR={R}", f"-DNST={nst}", f"-DOFF_RING={off_ring}", f"-DNESC={nesc}", f"-DSB={SB}", f"-DNCW={ncw}",
            f"-DMTOK={mtok}", f"-DXPF={xpf}", f"-DKDIM={kdim}", f"-DKW={kw}", f"-DEPI={epi}", "-lineinfo"]
    m = compile_module(_G12MT_SRC, "g12mt.cu", opts, arch="sm_90a")
    fn = m.function("g12mt", smem=smem)
    return {"fn": fn, "grid": st8["grid"], "smem": smem, "rows": st8["rows"], "blob": st8["blob"],
            "boff": st8["boff"], "n": st8["n"], "ncw": ncw, "mtok": mtok,
            "info": dict(info, mtok=mtok, ncw=ncw, nst=nst, xpf=xpf, smem=smem, regs=fn.num_regs,
                         local=fn.local_bytes)}

def g12mt(x, st, nw, ssq, out, kp, pdl=True):
    """x [m <= mtok, K] BF16 times the 12-bit weights into out (BF16 [m, N]); EPI 1 states add each token's sum of
    squares into ssq and scale by nw; kp: the columns in the engine's k' order."""
    m = x.shape[0]
    assert m <= st["mtok"] and x.is_contiguous() and x.dtype == torch.bfloat16
    pr = _G12MTParams()
    pr.x, pr.rows, pr.blob, pr.boff = x.data_ptr(), st["rows"].data_ptr(), st["blob"].data_ptr(), st["boff"].data_ptr()
    pr.nw, pr.ssq, pr.out = nw.data_ptr(), ssq.data_ptr(), out.data_ptr()
    pr.dbg = None
    pr.n, pr.m, pr.kp = st["n"], m, int(bool(kp))
    pr.km, pr.kc = 0x87878787, 0x38383838
    launch(st["fn"], (st["grid"],), (st["ncw"] * 32 + 64,), st["smem"], [pr], pdl=pdl)
    return out

def g12mt_encode(w, R, SB=64, KW=512, emin=87, emax_max=138):
    """g12m_encode (g12_proj.py) for K = NSL x KW (NSL slices of KW, blocks of SB): BF16 [N, K] -> (blocks uint8 [N / R, NSB,
    NSL, BLK], emax int32 [N], escapes (idx (row, col), (w_true, w_decoded)), info) or (None, None, None, reason).
    Block (c, s, sl): rows c R .. + R - 1, K sl KW + s SB .. + SB - 1 in A-fragment order (lo [kk][mt][lane][8 B], hi
    [kk][mt][lane][4 B]); every coded weight's decode (decA's emulation) is checked."""
    N, K = w.shape
    assert K % KW == 0 and KW % SB == 0 and N % R == 0 and R % 16 == 0
    NSL, NSB, KSB, MT = K // KW, KW // SB, SB // 16, R // 16
    b = w.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    s, e, m = b >> 15, (b >> 7) & 0xFF, b & 0x7F
    nz = (b & 0x7FFF) != 0
    emax = torch.where(nz, e, torch.full_like(e, -1)).amax(1)
    emn = torch.where(nz, e, torch.full_like(e, 999)).amin(1)
    if int(emax.min()) < emin or int(emn.min()) < emin or int(emax.max()) > emax_max:
        return None, None, None, "weights outside [2^-40, 2^12)"
    base = (emax - 15)[:, None]
    o = e - base
    coded = nz & (o >= 0)
    k = (127 - emax)[:, None]
    oc, sc, mc = torch.where(coded, o, 0), torch.where(coded, s, 0), torch.where(coded, m, 0)
    dev = w.device
    nc = N // R
    wI, sI, kkI, mtI, lI, qI = torch.meshgrid(*(torch.arange(n, device=dev) for n in (NSL, NSB, KSB, MT, 32, 8)),
                                              indexing="ij")
    g, t = lI // 4, lI % 4
    rowoff = torch.tensor([0, 0, 8, 8, 0, 0, 8, 8], device=dev)[qI]
    coloff = torch.tensor([0, 1, 0, 1, 2, 3, 2, 3], device=dev)[qI]
    row_rel = mtI * 16 + g + rowoff
    col = wI * KW + sI * SB + (SB // 4) * t + 4 * kkI + coloff
    lo_code = ((oc & 1) << 7) | mc
    blocks = torch.empty((nc, NSB, NSL, R * SB * 3 // 2), dtype=torch.uint8, device=dev)
    idx_all, ev_all = [], []
    for c in range(nc):
        row = c * R + row_rel
        lo = lo_code[row, col]
        sg, og = sc[row, col], oc[row, col]
        o3, o2, o1 = (og >> 3) & 1, (og >> 2) & 1, (og >> 1) & 1
        word = torch.zeros(lo.shape[:-1], dtype=torch.int64, device=dev)
        for j in range(4):
            word |= (sg[..., j] << (8 * j + 7)) | (o3[..., j] << (8 * j + 2)) | (o2[..., j] << (8 * j + 1)) | (o1[..., j] << (8 * j))
        for j in range(4):
            i = 4 + j
            word |= ((sg[..., i] << (8 * j + 3)) | (o3[..., i] << ((8 * j - 2) % 32)) | (o2[..., i] << ((8 * j - 3) % 32))
                     | (o1[..., i] << ((8 * j - 4) % 32)))
        NB = ((word << 4) | (word >> 28)) & 0xFFFFFFFF
        hib = torch.stack([((word >> (8 * j)) & 0x87) | 0x38 for j in range(4)]
                          + [((NB >> (8 * j)) & 0x87) | 0x38 for j in range(4)], dim=-1)
        bf = ((hib << 8) | lo) - (k[row, 0] << 7)
        want = b[row, col]
        cm = coded[row, col]
        assert torch.equal(torch.where(cm, bf, 0), torch.where(cm, want, 0)), "12-bit decode mismatch"
        lo_b = lo.to(torch.uint8).reshape(NSL, NSB, KSB * MT * 32 * 8)
        w32 = (word & 0xFFFFFFFF).to(torch.int64)
        w32 = torch.where(w32 >= 2 ** 31, w32 - 2 ** 32, w32).to(torch.int32)
        hi_b = w32.reshape(NSL, NSB, KSB * MT * 32).contiguous().view(torch.uint8).reshape(NSL, NSB, KSB * MT * 32 * 4)
        blocks[c] = torch.cat([lo_b, hi_b], dim=-1).permute(1, 0, 2)
        esc = ~cm
        rr, cc_ = row[esc], col[esc]
        idx_all.append(torch.stack([rr, cc_], dim=1))
        ev_all.append(torch.stack([b[rr, cc_], ((emax[rr] - 15) << 7) & 0xFFFF], dim=1))
    idx, ev = torch.cat(idx_all), torch.cat(ev_all)
    info = {"escapes": int(idx.shape[0]), "max_row_escapes": int((~coded).sum(1).max())}
    return blocks.contiguous(), emax.to(torch.int32), (idx, ev), info

def g12mt_state(w, R=64, SB=32, KW=512, epi=0):
    """A g12mt weight state for any [N, K] weight (the unpooler: K 4096, a plain epilogue), in g12m's blob format (_g12m_blobs)."""
    blocks, emax, esc, info = g12mt_encode(w, R, SB, KW)
    if blocks is None:
        return None
    nc = w.shape[0] // R
    blob, boff, most, emost = _g12m_blobs(emax, esc, nc, R)
    assert most <= 8192, most
    info.update(R=R, SB=SB, KW=KW, K=w.shape[1], EPI=epi, grid=nc, cta_escapes_max=emost, blob_max=most)
    return {"rows": blocks, "blob": blob.to(w.device), "boff": boff.to(w.device), "n": w.shape[0], "grid": nc,
            "info": info}

class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]

class Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str

class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [m, k]
    config: Config

BOARD_OPRE = {kind[1] * kind[2]: bn for kind, bn in OPRE.items()}

def prepare(weights):
    device = weights["qkv_gate"].device
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    state = {
        "dense": {**{name: weights[name].contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler")},
                  "unpool_slice": weights["unpooler"][:UNPOOL_SLICE].contiguous()},
        "router": router.contiguous(),
        "router_hi_t": hi.t().contiguous(),
        "router_lo_t": lo.t().contiguous(),
        # the pooler's epilogue: bf16(p * w) with w = 1 is bf16(p), the plain projection; its sums of squares land in
        # a scratch row nobody reads
        "pre_expert_w": torch.ones((weights["pooler"].shape[0],), dtype=torch.bfloat16, device=device),
        "pe_ssq": torch.zeros(1024, dtype=torch.float32, device=device),
    }
    state["pool_tiled"] = {c: _pool_tiled(state["dense"]["pooler"], *c) for c in POOL_TILED_PREP}  # exact repacks
    _lt_prepare(state, device)  # pinned cuBLASLt plans
    state["g12"] = {"qkv": g12_proj_prepare(state["dense"]["qkv_gate"]),  # 12-bit lossless rows (exact, checked)
                    "pool8_64": g12_pool8_prepare(state["dense"]["pooler"])}  # the 8-32 token pooler's (g12mt)
    st12w = g12w_prepare(state["dense"]["unpooler"])  # the unpooler's 12-bit state (g12w, G12W_UNPOOL_T tokens)
    if st12w is not None:
        g12w(torch.zeros((32, st12w["k"]), dtype=torch.bfloat16, device=device), st12w)  # compiled before capture
        state["g12"]["g12w_unpooler"] = st12w
    g12mt_build(state)  # the 12-bit pooler at 8 / 16 and unpooler at 16 tokens (g12mt)
    _skg_prepare(state, router)  # the board-only split-K GEMMs (router: hi + lo)
    _bmt_prepare(state)  # the board-only 12-bit g12mt states
    state["g12"]["pool1"] = _g12_pool1_prepare(state["dense"]["pooler"])  # the one-token pooler
    _sgv_prepare(state)  # the board's small-m tensor-core GEMVs (sgv)
    torch.cuda.synchronize()
    return state

from triton.tools.tensor_descriptor import TensorDescriptor as _SKG_TD  # noqa: E402

BOARD_SKG = {('unpooler', 8): (16, 64, 64, 16, 1, 4, 4)}  # (layer, m) -> _skg_kernel config (BM, BN, BK, KS, TILED, warps, stages)

BOARD_POOL1 = True  # the one-token pooler on g12g (12-bit rows)

BOARD_POOL1_CFG = dict(rb=8, ns=8, infl=8)  # rows per reduction batch, ring slots, rows in flight per CTA

@triton.jit
def _skg_kernel(x_desc, w_desc, w2_desc, OUT, ACC, CNT, M, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr,
                BN: tl.constexpr, BK: tl.constexpr, KS: tl.constexpr, TILED: tl.constexpr, HILO: tl.constexpr,
                OUT_BF16: tl.constexpr):
    """out [M, N] = x [M, K] W^T (HILO: W = hi + lo, two BF16 products per element, FP32 accumulation). Grid (M tiles,
    N tiles, KS splits); with KS > 1 the splits' FP32 partials add into a persistent zeroed scratch and the tile's last
    arriving split writes the output and re-zeroes its part of the scratch."""
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    ps = tl.program_id(2)
    KB: tl.constexpr = K // KS // BK
    KT: tl.constexpr = K // BK
    acc = tl.zeros((BM, BN), tl.float32)
    for i in tl.range(0, KB):
        kb = ps * KB + i
        x = x_desc.load([pm * BM, kb * BK])
        if TILED:
            w = w_desc.load([(pn * KT + kb) * BN, 0])
        else:
            w = w_desc.load([pn * BN, kb * BK])
        acc = tl.dot(x, w.T, acc)
        if HILO:
            if TILED:
                w2 = w2_desc.load([(pn * KT + kb) * BN, 0])
            else:
                w2 = w2_desc.load([pn * BN, kb * BK])
            acc = tl.dot(x, w2.T, acc)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    offs = rm[:, None] * N + rn[None, :]
    msk = rm[:, None] < M
    if KS == 1:
        if OUT_BF16:
            tl.store(OUT + offs, acc.to(tl.bfloat16), mask=msk)
        else:
            tl.store(OUT + offs, acc, mask=msk)
    else:
        tl.atomic_add(ACC + offs, acc, mask=msk, sem="relaxed")
        tl.debug_barrier()
        tile = pm * (N // BN) + pn
        done = tl.atomic_add(CNT + tile, 1, sem="acq_rel")
        if done == KS - 1:
            v = tl.load(ACC + offs, mask=msk, other=0.0, cache_modifier=".cg")
            if OUT_BF16:
                tl.store(OUT + offs, v.to(tl.bfloat16), mask=msk)
            else:
                tl.store(OUT + offs, v, mask=msk)
            tl.store(ACC + offs, tl.zeros((BM, BN), tl.float32), mask=msk)
            tl.atomic_xchg(CNT + tile, 0)

def _skg_tiled(w, bn, bk):
    n, k = w.shape
    return w.view(n // bn, bn, k // bk, bk).permute(0, 2, 1, 3).contiguous().view(-1, bk)

def _skg_prepare(state, router):
    hi = router.to(torch.bfloat16).contiguous()
    lo = (router - hi.float()).to(torch.bfloat16).contiguous()
    st = {"w": {"router": (hi, lo), "unpool_slice": (state["dense"]["unpool_slice"], None),
                **{name: (state["dense"][name], None) for name in ("qkv_gate", "o", "pooler", "unpooler")}},
          "desc": {}, "keep": []}
    st["acc"] = torch.zeros(256 * 8192, dtype=torch.float32, device=router.device)  # zero between calls
    st["cnt"] = torch.zeros(8192, dtype=torch.int32, device=router.device)
    state["skg"] = st
    for (layer, m), c in BOARD_SKG.items():
        _skg_desc(st, _skg_wname(layer, m), c)

def _skg_wname(layer, m):
    return "unpool_slice" if layer == "unpooler" and m <= SLICED_UNPOOL_MAX_TOKENS else layer

def _skg_desc(st, wname, cfg):
    """A weight's descriptors for a config (built in prepare, or on a config's first, eager use)."""
    bm, bn, bk, ks, tiled = cfg[:5]
    key = (wname, bn, bk, tiled)
    if key not in st["desc"]:
        w, w2 = st["w"][wname]
        if tiled:
            w = _skg_tiled(w, bn, bk)
            w2 = _skg_tiled(w2, bn, bk) if w2 is not None else None
        st["keep"].extend([w, w2])
        st["desc"][key] = (_SKG_TD.from_tensor(w, [bn, bk]),
                           _SKG_TD.from_tensor(w2, [bn, bk]) if w2 is not None else None)
    return st["desc"][key]

def _skg_run(x, st, layer, m, n, cfg):
    bm, bn, bk, ks, tiled, warps, stages = cfg
    k = x.shape[1]
    wd, wd2 = _skg_desc(st, _skg_wname(layer, m), cfg)
    hilo = wd2 is not None
    out = torch.empty((m, n), dtype=torch.float32 if hilo else torch.bfloat16, device=x.device)
    _skg_kernel[(triton.cdiv(m, bm), n // bn, ks)](_SKG_TD.from_tensor(x, [bm, bk]), wd, wd2 if hilo else wd, out,
                                                   st["acc"], st["cnt"], m, N=n, K=k, BM=bm, BN=bn, BK=bk, KS=ks,
                                                   TILED=bool(tiled), HILO=hilo, OUT_BF16=not hilo, num_warps=warps,
                                                   num_stages=stages)
    return out

BOARD_G12MT = {('pooler', 8): (16, 32, 512, 4, 4, 4), ('pooler', 16): (16, 32, 512, 8, 3, 2), ('qkv_gate', 8): (32, 32, 512, 8, 6, 4)}  # (layer, m) -> (R, SB, KW, consumer warps, ring stages, x rounds ahead)

BOARD_G12MT_PREP = (('pooler', 16, 32, 512, 8, 4, 4, 4), ('pooler', 16, 32, 512, 16, 8, 3, 2), ('qkv_gate', 32, 32, 512, 8, 8, 6, 4))  # (weight, R, SB, KW, mtok, ncw, nst, xpf) built in prepare

def _bmt_prepare(state):
    g = state["g12"]
    g["bmt"] = {}
    enc = {}
    for wname, R, SB, KW, mtok, ncw, nst, xpf in BOARD_G12MT_PREP:
        key = (wname, R, SB, KW)
        if key not in enc:
            try:
                enc[key] = g12mt_state(state["dense"][wname], R, SB, KW, epi=0)
            except AssertionError as exc:
                print("g12mt: not encoded:", key, exc)
                enc[key] = None
        if enc[key] is None:
            continue
        try:
            g["bmt"][(wname, R, SB, KW, mtok, ncw, nst, xpf)] = g12mt_prepare(enc[key], mtok, ncw, nst, xpf)
        except AssertionError as exc:
            print("g12mt: config refused:", (wname, R, SB, KW, mtok, ncw, nst, xpf), exc)

def _bmt_run(x, state, layer, m, cfg):
    R, SB, KW, ncw, nst, xpf = cfg
    mtok = 8 if m <= 8 else (16 if m <= 16 else 32)
    st = state["g12"]["bmt"].get((_skg_wname(layer, m), R, SB, KW, mtok, ncw, nst, xpf))
    if st is None or not x.is_contiguous():
        return None
    out = torch.empty((m, st["n"]), dtype=torch.bfloat16, device=x.device)
    return g12mt(x, st, x, x, out, False, pdl=True)

def _g12_pool1_prepare(w):
    """The one-token pooler's BF16 weights [4096, 8192] -> g12g's state, or None. g12g is built for one thread
    layout (the layer's qkv); the board needs no bit-equality with the reference GEMV's order."""
    lay = G12G_LAYOUTS["qkv"]
    rb, ns = BOARD_POOL1_CFG["rb"], BOARD_POOL1_CFG["ns"]
    props = torch.cuda.get_device_properties(w.device)
    N = w.shape[0]
    row0 = _g12g_split(N, props.multi_processor_count, rb)
    rows, emax, esc, info = g12g_encode(w, lay)
    if rows is None:
        print("g12: pooler not encoded:", info)
        return None
    blob, boff, most = _g12g_blobs(emax, esc, row0, lay, rb, stride=True)
    off_ring = -(-(384 + 2 * rb * lay["ncw"] * 4 + most) // 128) * 128
    smem = off_ring + ns * 12288
    assert smem <= 227 * 1024 and ns % rb == 0 and rb <= lay["ncw"], (smem, ns, off_ring, rb)
    opts = [f"-DNCW={lay['ncw']}", f"-DE={lay['e']}", f"-DC={lay['c']}", f"-DRB={rb}", f"-DNS={ns}",
            f"-DOFF_RING={off_ring}", "-lineinfo"]
    fn = compile_module(_G12G_SRC, "g12g.cu", opts).function("g12g", smem=smem)
    return {"fn": fn, "grid": len(row0) - 1, "ns": ns, "smem": smem, "rows": rows, "nthr": 32 * lay["ncw"] + 32,
            "row0": torch.tensor(row0, dtype=torch.int32, device=w.device), "blob": blob.to(w.device),
            "boff": boff.to(w.device), "infl": min(ns, BOARD_POOL1_CFG["infl"]), "per": row0[1] - row0[0], "nrows": N,
            "bstr": most // 4}

BOARD_SGV = {('unpooler', 8): ('b', 8, 1, 1, 16, 8)}  # (layer, m) -> (variant, mtok, cs, wr, wk, u)

_SGV_SRC = r"""// sgv (see sgv.py): out[m, N] = x[m, K] W[N, K]^T for m <= MTOK, swap-AB mma.sync, cluster split-K.
#define NT (MTOK / 8)
#define NWARP (WR * WK)
#define P4 (HILO ? 2 : 1)
#define NCH (KSTEPS / U)

__device__ __forceinline__ uint4 ldw(const uint4* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ uint2 ldx(const unsigned short* p) {
    uint2 r;
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
}

__device__ __forceinline__ void mma(float (&d)[4], const uint4& a, const uint2& b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

// (NWARP x 32, 1): without the minimum ptxas targets occupancy (32 registers) and re-serializes the loads
extern "C" __global__ void __launch_bounds__(NWARP * 32, 1) sgv(const uint4* __restrict__ wp,
                                                            const unsigned short* __restrict__ x,
                                                            void* __restrict__ out, int m) {
    __shared__ float red[NWARP][MTOK][16];
    __shared__ float part[MTOK][WR * 16];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int wr = warp % WR, wk = warp / WR;
    unsigned rank = 0;
#if CS > 1
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
#endif
    const int rg = blockIdx.x / CS;
    const int rt = rg * WR + wr;
    const int s0 = (rank * WK + wk) * KSTEPS;
    const int g = lane >> 2, t = lane & 3;
    const uint4* wq = wp + ((size_t)rt * (KDIM / 16) + s0) * 32 * P4 + lane * P4;
    const unsigned short* xq[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int tok = nt * 8 + g;
        xq[nt] = x + (size_t)(tok < m ? tok : 0) * KDIM + s0 * 16 + 4 * t;
    }
    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
    uint4 a[2][U][P4];
    uint2 b[2][U][NT];
#pragma unroll
    for (int c = 0; c <= NCH; ++c) {
        if (c < NCH) {  // chunk c's loads, one chunk ahead of its products
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int s = c * U + u;
#pragma unroll
                for (int p = 0; p < P4; ++p) a[c & 1][u][p] = ldw(wq + (size_t)s * 32 * P4 + p);
#pragma unroll
                for (int nt = 0; nt < NT; ++nt)
                    b[c & 1][u][nt] = ldx(xq[nt] + s * 16);  // tokens >= m read row 0: their columns are dropped
            }
        }
        if (c > 0) {
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int p = 0; p < P4; ++p)
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) mma(acc[nt], a[(c - 1) & 1][u][p], b[(c - 1) & 1][u][nt]);
        }
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        red[warp][nt * 8 + 2 * t][g] = acc[nt][0];
        red[warp][nt * 8 + 2 * t + 1][g] = acc[nt][1];
        red[warp][nt * 8 + 2 * t][g + 8] = acc[nt][2];
        red[warp][nt * 8 + 2 * t + 1][g + 8] = acc[nt][3];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < MTOK * WR * 16; i += NWARP * 32) {
        const int n = i / (WR * 16), r = i % (WR * 16), w0 = r / 16, rr = r % 16;
        float v = 0.f;
#pragma unroll
        for (int k = 0; k < WK; ++k) v += red[k * WR + w0][n][rr];
        part[n][r] = v;
    }
#if CS > 1
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    constexpr int O = MTOK * WR * 16, PER = (O + CS - 1) / CS;
    for (int j = threadIdx.x; j < PER; j += NWARP * 32) {
        const int i = rank * PER + j;
        if (i < O) {
            const int n = i / (WR * 16), r = i % (WR * 16);
            const unsigned la = (unsigned)__cvta_generic_to_shared(&part[n][r]);
            float v = 0.f;
#pragma unroll
            for (int q = 0; q < CS; ++q) {
                unsigned ra;
                float f;
                asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(la), "r"(q));
                asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(f) : "r"(ra) : "memory");
                v += f;
            }
            if (n < m) {
                const size_t o = (size_t)n * NOUT + (size_t)rg * WR * 16 + r;
#if HILO
                reinterpret_cast<float*>(out)[o] = v;
#else
                unsigned short h;
                asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(v));
                reinterpret_cast<unsigned short*>(out)[o] = h;
#endif
            }
        }
    }
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#else
    __syncthreads();
    for (int i = threadIdx.x; i < MTOK * WR * 16; i += NWARP * 32) {
        const int n = i / (WR * 16), r = i % (WR * 16);
        if (n < m) {
            const size_t o = (size_t)n * NOUT + (size_t)rg * WR * 16 + r;
#if HILO
            reinterpret_cast<float*>(out)[o] = part[n][r];
#else
            unsigned short h;
            asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(part[n][r]));
            reinterpret_cast<unsigned short*>(out)[o] = h;
#endif
        }
    }
#endif
}
"""

_SGVB_SRC = r"""// sgvb (see sgv.py): out[m, N] = x[m, K] W[N, K]^T for m <= MTOK, mma.sync with x as A (16 tokens per m tile) and
// 8 weight rows as B, so a CTA needs no split-K partner: WR row tiles x WK K-split warps, reduced in shared memory
// (and over a cluster of CS CTAs when CS > 1).
#define MT ((MTOK + 15) / 16)
#define NWARP (WR * WK)
#define P4 (HILO ? 2 : 1)
#define NCH (KPW / U)  // KPW: 32-wide k chunks per warp

__device__ __forceinline__ uint4 ldw(const uint4* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ uint4 ldx(const unsigned short* p) {
    uint4 r;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ void mma(float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                    unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// (NWARP x 32, 1): without the minimum ptxas targets occupancy (32 registers) and re-serializes the loads
extern "C" __global__ void __launch_bounds__(NWARP * 32, 1) sgvb(const uint4* __restrict__ wp,
                                                                const unsigned short* __restrict__ x,
                                                                void* __restrict__ out, int m) {
    __shared__ float red[NWARP][MTOK][8];
    __shared__ float part[MTOK][WR * 8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int wr = warp % WR, wk = warp / WR;
    unsigned rank = 0;
#if CS > 1
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
#endif
    const int rg = blockIdx.x / CS;
    const int rt = rg * WR + wr;
    const int c0 = (rank * WK + wk) * KPW;
    const int g = lane >> 2, t = lane & 3;
    const uint4* wq = wp + ((size_t)rt * KCH + c0) * 32 * P4 + lane * P4;
    // x rows: m tile i's tokens 16 i + g and 16 i + g + 8 (tokens >= m read row 0: their outputs are dropped)
    const unsigned short* xq[MT][2];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tok = 16 * i + g + 8 * h;
            xq[i][h] = x + (size_t)(tok < m ? tok : 0) * KDIM + c0 * 32 + 8 * t;
        }
    float acc[MT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    constexpr int XH = MTOK > 8 ? 2 : 1;  // at <= 8 tokens the tile's upper 8 rows reuse the lower ones (dropped)
    uint4 a[2][U][P4];
    uint4 b[2][U][MT][XH];
#pragma unroll
    for (int c = 0; c <= NCH; ++c) {
        if (c < NCH) {
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int s = c * U + u;
#pragma unroll
                for (int p = 0; p < P4; ++p) a[c & 1][u][p] = ldw(wq + (size_t)s * 32 * P4 + p);
#pragma unroll
                for (int i = 0; i < MT; ++i)
#pragma unroll
                    for (int h = 0; h < XH; ++h) b[c & 1][u][i][h] = ldx(xq[i][h] + s * 32);
            }
        }
        if (c > 0) {
            const int q = (c - 1) & 1;
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int p = 0; p < P4; ++p)
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        const uint4 lo = b[q][u][i][0], hi = b[q][u][i][XH - 1];
                        const uint4 w = a[q][u][p];
                        mma(acc[i], lo.x, hi.x, lo.y, hi.y, w.x, w.y);
                        mma(acc[i], lo.z, hi.z, lo.w, hi.w, w.z, w.w);
                    }
        }
    }
#pragma unroll
    for (int i = 0; i < MT; ++i) {
        const int tk = 16 * i + g;
        if (tk < MTOK) {
            red[warp][tk][2 * t] = acc[i][0];
            red[warp][tk][2 * t + 1] = acc[i][1];
        }
        if (tk + 8 < MTOK) {
            red[warp][tk + 8][2 * t] = acc[i][2];
            red[warp][tk + 8][2 * t + 1] = acc[i][3];
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < MTOK * WR * 8; i += NWARP * 32) {
        const int n = i / (WR * 8), r = i % (WR * 8), w0 = r / 8, rr = r % 8;
        float v = 0.f;
#pragma unroll
        for (int k = 0; k < WK; ++k) v += red[k * WR + w0][n][rr];
        part[n][r] = v;
    }
#if CS > 1
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    constexpr int O = MTOK * WR * 8, PER = (O + CS - 1) / CS;
    for (int j = threadIdx.x; j < PER; j += NWARP * 32) {
        const int i = rank * PER + j;
        if (i < O) {
            const int n = i / (WR * 8), r = i % (WR * 8);
            const unsigned la = (unsigned)__cvta_generic_to_shared(&part[n][r]);
            float v = 0.f;
#pragma unroll
            for (int q = 0; q < CS; ++q) {
                unsigned ra;
                float f;
                asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(la), "r"(q));
                asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(f) : "r"(ra) : "memory");
                v += f;
            }
            if (n < m) {
                const size_t o = (size_t)n * NOUT + (size_t)rg * WR * 8 + r;
#if HILO
                reinterpret_cast<float*>(out)[o] = v;
#else
                unsigned short h;
                asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(v));
                reinterpret_cast<unsigned short*>(out)[o] = h;
#endif
            }
        }
    }
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#else
    __syncthreads();
    for (int i = threadIdx.x; i < MTOK * WR * 8; i += NWARP * 32) {
        const int n = i / (WR * 8), r = i % (WR * 8);
        if (n < m) {
            const size_t o = (size_t)n * NOUT + (size_t)rg * WR * 8 + r;
#if HILO
            reinterpret_cast<float*>(out)[o] = part[n][r];
#else
            unsigned short h;
            asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(part[n][r]));
            reinterpret_cast<unsigned short*>(out)[o] = h;
#endif
        }
    }
#endif
}
"""

def _sgv_pack(w):
    """W [N, K] (BF16, or FP32: BF16 hi + lo) -> uint8 [N/16, K/16, 32 lanes, P4 x 16 B] in A-fragment order with
    lane t's k at 4t .. 4t + 3 of each 16-wide step (the order sgv's x loads use)."""
    n, k = w.shape
    assert n % 16 == 0 and k % 16 == 0
    if w.dtype == torch.float32:
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        parts = [hi, lo]
    else:
        parts = [w]
    out = []
    for p in parts:
        v = p.contiguous().view(n // 16, 2, 8, k // 16, 4, 2, 2)  # rt, half, g, s, t, pair, elem
        out.append(v.permute(0, 3, 2, 4, 5, 1, 6))  # rt, s, g, t, pair, half, elem (reg = pair x 2 + half)
    q = torch.stack(out, dim=4)  # rt, s, g, t, which, pair, half, elem
    return q.contiguous().view(torch.uint8).reshape(n // 16, k // 16, 32, -1)

def _sgv_pack_b(w):
    """W [N, K] (BF16, or FP32: BF16 hi + lo) -> uint8 [N/8, K/32, 32 lanes, P4 x 16 B]: lane (g, t) holds row g's
    k 8t .. 8t + 7 of each 32-wide chunk (B fragments of two k16 steps; sgvb's x loads use the same order)."""
    n, k = w.shape
    assert n % 8 == 0 and k % 32 == 0
    if w.dtype == torch.float32:
        hi = w.to(torch.bfloat16)
        parts = [hi, (w - hi.float()).to(torch.bfloat16)]
    else:
        parts = [w]
    q = torch.stack([p.contiguous().view(n // 8, 8, k // 32, 4, 8).permute(0, 2, 1, 3, 4) for p in parts], dim=4)
    return q.contiguous().view(torch.uint8).reshape(n // 8, k // 32, 32, -1)

def _sgv_state(w, cfg):
    variant, mtok, cs, wr, wk, u = cfg
    n, k = w.shape
    hilo = int(w.dtype == torch.float32)
    rows, kc = (16, 16) if variant == "a" else (8, 32)  # rows per tile, k per step / chunk
    steps = k // kc
    ks = steps // (cs * wk)
    assert (n // rows) % wr == 0 and steps % (cs * wk) == 0 and ks % u == 0, cfg
    opts = [f"-DMTOK={mtok}", f"-DWR={wr}", f"-DWK={wk}", f"-DCS={cs}", f"-DU={u}", f"-DHILO={hilo}", f"-DKDIM={k}",
            f"-DNOUT={n}"]
    if variant == "a":
        fn = compile_module(_SGV_SRC, "sgv.cu", opts + [f"-DKSTEPS={ks}"], arch="sm_90a").function("sgv")
        wp = _sgv_pack(w)
    else:
        fn = compile_module(_SGVB_SRC, "sgvb.cu", opts + [f"-DKCH={steps}", f"-DKPW={ks}"],
                            arch="sm_90a").function("sgvb")
        wp = _sgv_pack_b(w)
    if cs > 8:
        _ck(_cuda().cuFuncSetAttribute(fn.handle, 14, 1), "cuFuncSetAttribute(NON_PORTABLE_CLUSTER_SIZE_ALLOWED)")
    return {"fn": fn, "wp": wp, "grid": (n // rows // wr) * cs, "block": wr * wk * 32, "cs": cs, "n": n,
            "mtok": mtok, "hilo": hilo}

def _sgv_prepare(state):
    """prepare(): the sgv states of BOARD_SGV (weights repacked into A-fragment order: an exact copy)."""
    state["sgv"] = {}
    for (layer, m), cfg in BOARD_SGV.items():
        if layer == "router":
            w = state["router"]
        elif layer == "unpooler" and m <= SLICED_UNPOOL_MAX_TOKENS:
            w = state["dense"]["unpool_slice"]
        else:
            w = state["dense"][layer]
        state["sgv"][(layer, m)] = _sgv_state(w, cfg)

def _sgv_run(x, st):
    m = x.shape[0]
    out = torch.empty((m, st["n"]), dtype=torch.float32 if st["hilo"] else torch.bfloat16, device=x.device)
    launch(st["fn"], (st["grid"],), (st["block"],), 0, [ptr(st["wp"]), ptr(x), ptr(out), ctypes.c_int(m)],
           cluster=(st["cs"],) if st["cs"] > 1 else None)
    return out

def kernel_fn(data, state):
    x = data["x"]
    cfg = data["config"]
    layer, m, n = cfg["layer"], cfg["m"], cfg["n"]
    sgs = state["sgv"].get((layer, m))
    if sgs is not None and x.is_contiguous():  # the small-m tensor-core GEMV (sgv)
        return _sgv_run(x, sgs)
    mtc = BOARD_G12MT.get((layer, m))
    if mtc is not None:  # the board's 12-bit g12mt
        y = _bmt_run(x, state, layer, m, mtc)
        if y is not None:
            return y
    skc = BOARD_SKG.get((layer, m))
    if skc is not None and x.is_contiguous():  # a board-only split-K GEMM
        return _skg_run(x, state["skg"], layer, m, n, skc)
    if layer == "pooler" and m == 1 and BOARD_POOL1 and state["g12"].get("pool1") is not None:
        return g12_proj(x.contiguous(), state["g12"]["pool1"])
    if layer == "router":
        return _router_hilo(x, state["router_hi_t"], state["router_lo_t"])
    if layer == "unpooler" and m <= SLICED_UNPOOL_MAX_TOKENS:  # this GPU's 1024-row slice
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        if m == 1:  # the layer's one-token slice runs inside mk_experts; here the 8-token preloaded split-K (UPRE)
            return _pre_sk(x.contiguous(), state["dense"]["unpool_slice"], out, *UPRE[8])
        _dense(x, layer, state, out=out)
        return out
    if layer == "o" and m in BOARD_OPRE and x.is_contiguous():
        return _oproj_pre(x, state["dense"]["o"], BOARD_OPRE[m])
    if m < 128 and (layer, m) in LT_TABLE:  # a pinned cuBLASLt plan below the layer's 128-token gate
        y = _lt_dense(x, layer, state)
        if y is not None:
            return y
    if layer == "pooler" and _pool_norm(m) and x.is_contiguous():
        return _pooler_pe(x, state)
    return _dense(x, layer, state)

from typing import TypedDict

import triton

import triton.language as tl

import torch.nn.functional as F

from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl

_bbp_ROUTER_FP32_MAX_TOKENS = 8

@triton.jit
def _bbp__cbf_skinny_gemm(x_ptr, w_ptr, w2_ptr, out_ptr, part_ptr, cnt_ptr, M, N, K,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                 SPLIT_K: tl.constexpr, HILO: tl.constexpr, OUT_F32: tl.constexpr, ATOMIC: tl.constexpr = False):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    # K is cut into SPLIT_K ranges of whole BLOCK_K blocks (they may differ by one block), so the
    # program count can match the SM count for any split.
    kb_total = K // BLOCK_K
    kb0 = pid_k * kb_total // SPLIT_K
    kb1 = (pid_k + 1) * kb_total // SPLIT_K
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    k0 = kb0 * BLOCK_K
    w_off = offs_n[:, None].to(tl.int64) * K + (k0 + offs_k)[None, :]
    x_ptrs = x_ptr + offs_m[None, :].to(tl.int64) * K + (k0 + offs_k)[:, None]
    m_mask = offs_m[None, :] < M
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for _ in range(kb0, kb1):
        xt = tl.load(x_ptrs, mask=m_mask, other=0.0)
        w = tl.load(w_ptr + w_off)
        acc = tl.dot(w, xt, acc)
        if HILO:
            w2 = tl.load(w2_ptr + w_off)
            acc = tl.dot(w2, xt, acc)
        w_off += BLOCK_K
        x_ptrs += BLOCK_K
    out_ptrs = out_ptr + offs_m[None, :].to(tl.int64) * N + offs_n[:, None]
    if ATOMIC:
        # FP32 output zeroed by the caller: each K range adds its partial directly (no reduction tail).
        tl.atomic_add(out_ptrs, acc, mask=m_mask, sem="relaxed", scope="gpu")
    elif SPLIT_K == 1:
        if OUT_F32:
            tl.store(out_ptrs, acc, mask=m_mask)
        else:
            tl.store(out_ptrs, acc.to(tl.bfloat16), mask=m_mask)
    else:
        # Partials: [m_tiles, SPLIT_K, BLOCK_M, N] FP32, written once per call before being read.
        tile = pid_m * SPLIT_K
        p_base = part_ptr + (tile * BLOCK_M).to(tl.int64) * N
        p_off = (tl.arange(0, BLOCK_M)[None, :] * N + offs_n[:, None]).to(tl.int64)
        tl.store(p_base + pid_k * BLOCK_M * N + p_off, acc)
        tl.debug_barrier()
        cnt_idx = pid_m * tl.num_programs(0) + pid_n
        arrived = tl.atomic_add(cnt_ptr + cnt_idx, 1, sem="acq_rel", scope="gpu")
        if arrived == SPLIT_K - 1:
            tot = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
            for s in tl.static_range(SPLIT_K):
                tot += tl.load(p_base + s * BLOCK_M * N + p_off, cache_modifier=".cg")
            if OUT_F32:
                tl.store(out_ptrs, tot, mask=m_mask)
            else:
                tl.store(out_ptrs, tot.to(tl.bfloat16), mask=m_mask)
            tl.atomic_xchg(cnt_ptr + cnt_idx, 0, sem="relaxed", scope="gpu")

def _bbp__cbf_launch(x, w, n, state, cfg, block_m):
    m, k = x.shape
    block_n, block_k, split_k, warps, stages = cfg
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    grid = (n // block_n, split_k, triton.cdiv(m, block_m))
    _bbp__cbf_skinny_gemm[grid](x, w, w, out, state["cbf_partials"], state["cbf_counters"], m, n, k,
                           BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, SPLIT_K=split_k,
                           HILO=False, OUT_F32=False, ATOMIC=False, num_warps=warps, num_stages=stages)
    return out

_bbp_CBF_STREAM = {
    ("qkv_gate", 16): (32, 64, 11, 4, 4),     # 72 tiles x 11 K ranges = 792 programs (chosen by H200 measurement against SGLang at m=1)
    ("o", 16): (64, 128, 1, 4, 4),            # 128 tiles, no K split (chosen by H200 measurement against SGLang at m8 / m16)
    ("o", 32): (64, 128, 1, 4, 4),            # chosen by H200 measurement against SGLang at m32
}

_bbp_CBF_ENABLED = {("qkv_gate", 1), ("qkv_gate", 16), ("o", 16), ("o", 32)}

try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except Exception:  # older Triton: the pointer kernel is used everywhere
    TensorDescriptor = None  # older Triton: the pooler case keeps the base path

@triton.jit
def _bbp__cbf_skinny_gemm_tma(x_desc, w_desc, w2_desc, out_ptr, part_ptr, cnt_ptr, M, N, K,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                     SPLIT_K: tl.constexpr, HILO: tl.constexpr, OUT_F32: tl.constexpr):
    """_skinny_gemm with weight and activation tiles fetched by TMA (host-built tensor descriptors);
    rows of x beyond M are zero-filled by the copy engine. K is cut into SPLIT_K ranges of whole blocks."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    kb_total = K // BLOCK_K
    kb0 = pid_k * kb_total // SPLIT_K
    kb1 = (pid_k + 1) * kb_total // SPLIT_K
    n0 = pid_n * BLOCK_N
    m0 = pid_m * BLOCK_M
    k = kb0 * BLOCK_K
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for _ in range(kb0, kb1):
        xt = x_desc.load([m0, k]).T
        acc = tl.dot(w_desc.load([n0, k]), xt, acc)
        if HILO:
            acc = tl.dot(w2_desc.load([n0, k]), xt, acc)
        k += BLOCK_K
    offs_n = n0 + tl.arange(0, BLOCK_N)
    offs_m = m0 + tl.arange(0, BLOCK_M)
    m_mask = offs_m[None, :] < M
    out_ptrs = out_ptr + offs_m[None, :].to(tl.int64) * N + offs_n[:, None]
    if SPLIT_K == 1:
        if OUT_F32:
            tl.store(out_ptrs, acc, mask=m_mask)
        else:
            tl.store(out_ptrs, acc.to(tl.bfloat16), mask=m_mask)
    else:
        tile = pid_m * SPLIT_K
        p_base = part_ptr + (tile * BLOCK_M).to(tl.int64) * N
        p_off = (tl.arange(0, BLOCK_M)[None, :] * N + offs_n[:, None]).to(tl.int64)
        tl.store(p_base + pid_k * BLOCK_M * N + p_off, acc)
        tl.debug_barrier()
        cnt_idx = pid_m * tl.num_programs(1) + pid_n
        arrived = tl.atomic_add(cnt_ptr + cnt_idx, 1, sem="acq_rel", scope="gpu")
        if arrived == SPLIT_K - 1:
            tot = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
            for s in tl.static_range(SPLIT_K):
                tot += tl.load(p_base + s * BLOCK_M * N + p_off, cache_modifier=".cg")
            if OUT_F32:
                tl.store(out_ptrs, tot, mask=m_mask)
            else:
                tl.store(out_ptrs, tot.to(tl.bfloat16), mask=m_mask)
            tl.atomic_xchg(cnt_ptr + cnt_idx, 0, sem="relaxed", scope="gpu")

def _bbp__cbf_launch_tma(x, w, w2, n, state, cfg, block_m, out_dtype):
    m, k = x.shape
    block_n, block_k, split_k, warps, stages = cfg
    if split_k > 1 and triton.cdiv(m, block_m) * split_k * block_m * n > state["cbf_partials"].numel():
        raise ValueError("split-K scratch too small for this shape")
    out = torch.empty((m, n), dtype=out_dtype, device=x.device)
    x_desc = TensorDescriptor.from_tensor(x, [block_m, block_k])
    w_desc = TensorDescriptor.from_tensor(w, [block_n, block_k])
    w2_desc = TensorDescriptor.from_tensor(w2 if w2 is not None else w, [block_n, block_k])
    grid = (triton.cdiv(m, block_m), n // block_n, split_k)
    _bbp__cbf_skinny_gemm_tma[grid](x_desc, w_desc, w2_desc, out, state["cbf_partials"], state["cbf_counters"], m, n, k,
                           BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, SPLIT_K=split_k,
                           HILO=w2 is not None, OUT_F32=out_dtype == torch.float32,
                           num_warps=warps, num_stages=stages)
    return out

_bbp_CBF_TMA32 = {"qkv_gate": (64, 128, 3, 4, 4)}

_bbp_CBF_TMA = {
    "pooler": (32, 256, 1, 4, 5),     # 128 programs, no K split (H200: 5-6% faster than (32, 128, 2, 4, 5))
    "o": (64, 256, 1, 4, 4),          # 2-32 tokens; on the H200 3-8% faster than the swap-AB streaming tile
    "unpooler": (64, 256, 1, 4, 4),   # 9-32 tokens (2-8 take the slice path first); H200: 17.0 vs 17.2-17.4 us for SGLang
}

@triton.jit
def _bbp__cbf_gemv_rows(X, W, Y, K: tl.constexpr, N: tl.constexpr, SX: tl.constexpr, SW: tl.constexpr,
                   ROWS: tl.constexpr, TILE_K: tl.constexpr):
    """One token on CUDA cores: ROWS weight rows per program, TILE_K columns per step, FP32 accumulation,
    weights loaded with .cg (the form of the base one-token pooler GEMV)."""
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    columns = tl.arange(0, TILE_K)
    accum = tl.full((ROWS, TILE_K), 0, tl.float32)
    for tile in range(triton.cdiv(K, TILE_K)):
        k = tile * TILE_K + columns
        x = tl.load(X + k * SX, mask=k < K, other=0).to(tl.float32)
        w = tl.load(W + rows[:, None] * SW + k[None, :], mask=(rows[:, None] < N) & (k[None, :] < K),
                    other=0, cache_modifier=".cg").to(tl.float32)
        accum += w * x[None, :]
    tl.store(Y + rows, tl.sum(accum, axis=1).to(tl.bfloat16), mask=rows < N)

def _bbp__cbf_launch_gemv(x, w, n, cfg):
    rows, tile_k, warps = cfg
    out = torch.empty((1, n), dtype=torch.bfloat16, device=x.device)
    _bbp__cbf_gemv_rows[(triton.cdiv(n, rows),)](x, w, out, x.shape[1], n, x.stride(1), w.stride(0),
                                            ROWS=rows, TILE_K=tile_k, num_warps=warps, num_stages=1)
    return out

_bbp_CBF_GEMV1 = {
    "qkv_gate": (1, 4096, 16),  # 2304 programs, one row and one load burst each
    "pooler": (1, 4096, 16),    # H200: 15.5 vs 18.2 us for the base (4, 2048, 16) tiling
    "o": (2, 1024, 4),          # H200: 4.56 vs SGLang 5.50 us
    "unpooler": (1, 2048, 4),   # the 1024-row slice: 1024 programs (H200: 2.84 vs 3.49 us for (2, 4096, 4))
}

@triton.jit
def _bbp__cbf_lm_partials(x_desc, w_desc, part_ptr, out_ptr, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                     BLOCK_K: tl.constexpr, SPLIT_K: tl.constexpr):
    """Standard orientation (all tokens of a 128-token tile x BLOCK_N weight rows), TMA-loaded tiles, K split into
    SPLIT_K ranges of whole blocks; FP32 partials (SPLIT_K > 1) or the BF16 output (SPLIT_K == 1)."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    kb_total = K // BLOCK_K
    kb0 = pid_k * kb_total // SPLIT_K
    kb1 = (pid_k + 1) * kb_total // SPLIT_K
    m0 = pid_m * BLOCK_M
    n0 = pid_n * BLOCK_N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k = kb0 * BLOCK_K
    for _ in range(kb0, kb1):
        a = x_desc.load([m0, k])
        b = w_desc.load([n0, k])
        acc = tl.dot(a, b.T, acc)
        k += BLOCK_K
    offs_m = m0 + tl.arange(0, BLOCK_M)
    offs_n = n0 + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    off = offs_m[:, None].to(tl.int64) * N + offs_n[None, :]
    if SPLIT_K == 1:
        tl.store(out_ptr + off, acc.to(tl.bfloat16), mask=mask)
    else:
        tl.store(part_ptr + pid_k.to(tl.int64) * M * N + off, acc, mask=mask)

@triton.jit
def _bbp__cbf_lm_reduce(part_ptr, out_ptr, MN, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < MN
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(part_ptr + s * MN + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, acc.to(tl.bfloat16), mask=mask)

def _bbp__cbf_launch_lm(x, w, n, state, cfg):
    block_n, block_k, split_k, warps, block_m = cfg
    m, k = x.shape
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if split_k > 1 and split_k * m * n > state["cbf_lm_partials"].numel():
        raise ValueError("split-K scratch too small for this shape")
    x_desc = TensorDescriptor.from_tensor(x, [block_m, block_k])
    w_desc = TensorDescriptor.from_tensor(w, [block_n, block_k])
    grid = (triton.cdiv(n, block_n), split_k, triton.cdiv(m, block_m))
    _bbp__cbf_lm_partials[grid](x_desc, w_desc, state["cbf_lm_partials"], out, m, n, k, BLOCK_M=block_m, BLOCK_N=block_n,
                           BLOCK_K=block_k, SPLIT_K=split_k, num_warps=warps, num_stages=state["cbf_lm_stages"])
    if split_k > 1:
        _bbp__cbf_lm_reduce[(triton.cdiv(m * n, 1024),)](state["cbf_lm_partials"], out, m * n, SPLIT_K=split_k,
                                                    BLOCK=1024, num_warps=4)
    return out

_bbp_CBF_LM128 = {
    "qkv_gate": (64, 128, 3, 4, 128),  # 36 x 3 = 108 programs (H200: 15.2 vs 16.0 us for cuBLAS)
    "pooler": (64, 128, 2, 4, 128),    # 64 x 2 = 128 programs (H200: 22.6 vs 23.3 us for (128, 64, 4, 8))
}

_bbp_CBF_UNPOOL8 = (32, 128, 4, 4, 4)

@triton.jit
def _bbp__cbf_router_partials(X, HI, LO, PARTIAL, M, K: tl.constexpr, N: tl.constexpr, SXM, SXK,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, SPLIT_K: tl.constexpr):
    """The base router partials kernel generalised over the tiling: BF16 hi and lo products with separate FP32
    accumulators over one of SPLIT_K K ranges, summed and stored as an FP32 partial."""
    pid_n = tl.program_id(0)
    split = tl.program_id(1)
    pid_m = tl.program_id(2)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    iterations = triton.cdiv(K, SPLIT_K * BLOCK_K)
    acc_hi = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
    acc_lo = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
    for tile in range(iterations):
        kk = (split * iterations + tile) * BLOCK_K + ks
        xx = tl.load(X + rows[:, None] * SXM + kk[None, :] * SXK, mask=(rows[:, None] < M) & (kk[None, :] < K),
                     other=0)
        hi = tl.load(HI + kk[:, None] * N + cols[None, :], mask=(kk[:, None] < K) & (cols[None, :] < N), other=0)
        lo = tl.load(LO + kk[:, None] * N + cols[None, :], mask=(kk[:, None] < K) & (cols[None, :] < N), other=0)
        acc_hi = tl.dot(xx, hi, acc_hi, input_precision="ieee")
        acc_lo = tl.dot(xx, lo, acc_lo, input_precision="ieee")
    off = rows[:, None] * N + cols[None, :]
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    tl.store(PARTIAL + split * M * N + off, acc_hi + acc_lo, mask=mask)

@triton.jit
def _bbp__cbf_router_reduce(PARTIAL, OUT, MN, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    splits = tl.arange(0, SPLIT_K)
    values = tl.load(PARTIAL + splits[:, None] * MN + offsets[None, :], mask=offsets[None, :] < MN, other=0)
    tl.store(OUT + offsets, tl.sum(values, axis=0), mask=offsets < MN)

def _bbp__cbf_launch_router(x, n, state, cfg):
    block_n, block_k, split_k, warps, stages, block_m = cfg
    m, k = x.shape
    if split_k * m * n > state["cbf_router_partials"].numel():
        raise ValueError("router scratch too small for this shape")
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    _bbp__cbf_router_partials[(triton.cdiv(n, block_n), split_k, triton.cdiv(m, block_m))](
        x, state["router_hi_t"], state["router_lo_t"], state["cbf_router_partials"], m, k, n, x.stride(0), x.stride(1),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, SPLIT_K=split_k, num_warps=warps, num_stages=stages)
    _bbp__cbf_router_reduce[(triton.cdiv(m * n, 128),)](state["cbf_router_partials"], out, m * n, SPLIT_K=split_k, BLOCK=128,
                                                   num_warps=4)
    return out

_bbp_CBF_ROUTER_HILO = {
    8: (32, 128, 16, 4, 4, 16),      # H200: 5.10 us vs ~6.0 us for an FP32 CUDA-core kernel
    16: (32, 64, 32, 4, 4, 16),
    32: (64, 64, 16, 4, 5, 16),      # H200: 5.79 us vs ~7.1 us for the base tiling
    128: (32, 128, 8, 4, 5, 64),
    256: (64, 64, 8, 4, 5, 64),
}

_bbp_CBF_TMA16 = {"qkv_gate": (32, 128, 6, 4, 4)}

@triton.jit
def _bbp__cbf_gemv_rows32(X, W, Y, K: tl.constexpr, N: tl.constexpr, SX: tl.constexpr, SW: tl.constexpr,
                     ROWS: tl.constexpr, TILE_K: tl.constexpr):
    """One token on CUDA cores with FP32 weights and FP32 output (the router), the base one-token GEMV form."""
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    columns = tl.arange(0, TILE_K)
    accum = tl.full((ROWS, TILE_K), 0, tl.float32)
    for tile in range(triton.cdiv(K, TILE_K)):
        k = tile * TILE_K + columns
        x = tl.load(X + k * SX, mask=k < K, other=0).to(tl.float32)
        w = tl.load(W + rows[:, None] * SW + k[None, :], mask=(rows[:, None] < N) & (k[None, :] < K), other=0,
                    cache_modifier=".cg")
        accum += w * x[None, :]
    tl.store(Y + rows, tl.sum(accum, axis=1), mask=rows < N)

def _bbp__cbf_launch_router1(x, w, n, cfg):
    rows, tile_k, warps = cfg
    out = torch.empty((1, n), dtype=torch.float32, device=x.device)
    _bbp__cbf_gemv_rows32[(triton.cdiv(n, rows),)](x, w, out, x.shape[1], n, x.stride(1), w.stride(0), ROWS=rows,
                                              TILE_K=tile_k, num_warps=warps, num_stages=1)
    return out

_bbp_CBF_ROUTER1_ROWS = (1, 2048, 32)

def _bbp__cbf_v4copy(n):
    body = ["{ .reg .u32 t, l, r; .reg .f32 a, b, c, d; mov.u32 t, %tid.x; shl.b32 t, t, 4; add.u32 l, $1, t; "
            "mapa.shared::cluster.u32 r, $2, 0; add.u32 r, r, t;"]
    for i in range(n):
        body.append(" ld.shared.v4.f32 {a, b, c, d}, [l+%d]; st.shared::cluster.v4.f32 [r+%d], {a, b, c, d};"
                    % (2048 * i, 2048 * i))
    body.append(" mov.u32 $0, 0; }")
    return "".join(body)

_bbp_CBF_V4COPY2 = tl.constexpr(_bbp__cbf_v4copy(2))  # 4 KB tile (64 x 16 FP32), 128 threads x 16 bytes x 2

_bbp_CBF_V4COPY4 = tl.constexpr(_bbp__cbf_v4copy(4))  # 8 KB tile (64 x 32 FP32)

@triton.jit
def _bbp__cbf_cluster_gemm(x_desc, w_desc, out_ptr, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                      BLOCK_K: tl.constexpr, SPLIT_K: tl.constexpr, SLOT_KB: tl.constexpr):
    pid_k = tl.program_id(0)  # rank in the cluster
    pid_n = tl.program_id(1)
    pid_m = tl.program_id(2)
    if SLOT_KB == 8:
        base = tl.inline_asm_elementwise(".shared .align 16 .b8 cbf_slots[8192]; mov.u32 $0, cbf_slots;", "=r,r",
                                         [pid_k], dtype=tl.int32, is_pure=False, pack=1)
    else:
        base = tl.inline_asm_elementwise(".shared .align 16 .b8 cbf_slots[16384]; mov.u32 $0, cbf_slots;", "=r,r",
                                         [pid_k], dtype=tl.int32, is_pure=False, pack=1)
    started = tl.inline_asm_elementwise("barrier.cluster.arrive.relaxed.aligned; mov.u32 $0, 0;", "=r,r", [pid_k],
                                        dtype=tl.int32, is_pure=False, pack=1)
    kb_total = K // BLOCK_K
    kb0 = pid_k * kb_total // SPLIT_K
    kb1 = (pid_k + 1) * kb_total // SPLIT_K
    n0 = pid_n * BLOCK_N
    m0 = pid_m * BLOCK_M
    k = kb0 * BLOCK_K
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for _ in range(kb0, kb1):
        xt = x_desc.load([m0, k]).T
        acc = tl.dot(w_desc.load([n0, k]), xt, acc)
        k += BLOCK_K
    idx4 = (tl.arange(0, BLOCK_N)[:, None] * BLOCK_M + tl.arange(0, BLOCK_M)[None, :]) * 4
    TILE_BYTES: tl.constexpr = BLOCK_N * BLOCK_M * 4
    if pid_k != 0:
        tl.inline_asm_elementwise("st.shared.f32 [$1], $2; mov.u32 $0, 0;", "=r,r,f", [base + idx4, acc],
                                  dtype=tl.int32, is_pure=False, pack=1)
        tl.debug_barrier()
        ready = tl.inline_asm_elementwise("barrier.cluster.wait.aligned; mov.u32 $0, 0;", "=r,r", [pid_k + started],
                                          dtype=tl.int32, is_pure=False, pack=1)
        dst = base + (pid_k - 1) * TILE_BYTES + ready
        if TILE_BYTES == 4096:
            tl.inline_asm_elementwise(_bbp_CBF_V4COPY2, "=r,r,r", [base, dst], dtype=tl.int32, is_pure=False, pack=1)
        else:
            tl.inline_asm_elementwise(_bbp_CBF_V4COPY4, "=r,r,r", [base, dst], dtype=tl.int32, is_pure=False, pack=1)
        tl.inline_asm_elementwise("barrier.cluster.arrive.release.aligned; mov.u32 $0, 0;", "=r,r", [pid_k],
                                  dtype=tl.int32, is_pure=False, pack=1)
    else:
        ready = tl.inline_asm_elementwise("barrier.cluster.wait.aligned; mov.u32 $0, 0;", "=r,r", [pid_k + started],
                                          dtype=tl.int32, is_pure=False, pack=1)
        done = tl.inline_asm_elementwise("barrier.cluster.arrive.release.aligned; "
                                         "barrier.cluster.wait.acquire.aligned; mov.u32 $0, 0;", "=r,r",
                                         [pid_k + ready], dtype=tl.int32, is_pure=False, pack=1)
        tot = acc
        for s in tl.static_range(1, SPLIT_K):
            tot += tl.inline_asm_elementwise("ld.shared.f32 $0, [$1];", "=f,r",
                                             [base + (s - 1) * TILE_BYTES + done + idx4], dtype=tl.float32,
                                             is_pure=False, pack=1)
        offs_n = n0 + tl.arange(0, BLOCK_N)
        offs_m = m0 + tl.arange(0, BLOCK_M)
        out_ptrs = out_ptr + offs_m[None, :].to(tl.int64) * N + offs_n[:, None]
        tl.store(out_ptrs, tot.to(tl.bfloat16), mask=offs_m[None, :] < M)

_bbp_CBF_CLUSTER = (64, 256, 3, 4, 4)

_bbp_CBF_CLUSTER_UNPOOL8 = (64, 256, 4, 4, 4)  # unpooler slice (1024 rows) at 2-8 tokens: 16 tiles x 4-CTA clusters

def _bbp__cbf_launch_cluster(x, w, n, state, cfg, block_m):
    from triton import knobs
    block_n, block_k, split_k, warps, stages = cfg
    m, k = x.shape
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    x_desc = TensorDescriptor.from_tensor(x, [block_m, block_k])
    w_desc = TensorDescriptor.from_tensor(w, [block_n, block_k])
    grid = (1, n // block_n, triton.cdiv(m, block_m))  # axis 0 is the cluster: split_k CTAs at launch
    slot_kb = 8 if (split_k - 1) * block_n * block_m * 4 <= 8192 else 16
    args = (x_desc, w_desc, out, m, n, k, block_m, block_n, block_k, split_k, slot_kb)  # every parameter, in order
    key = (cfg, block_m, m)  # m: Triton specialises integer divisibility
    kern = state["cbf_cluster_kernels"].get(key)
    if kern is None:
        if n % block_n or k % block_k or warps != 4 or block_n * block_m * 4 not in (4096, 8192):
            raise ValueError("cluster kernel: unsupported shape or tiling")
        ck = _bbp__cbf_cluster_gemm.warmup(*args[:6], BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
                                      SPLIT_K=split_k, SLOT_KB=slot_kb, num_warps=warps, num_stages=stages, grid=grid)
        ck._init_handles()
        pm = list(ck.packed_metadata)  # (num_warps, num_ctas, shared)
        if len(pm) != 3 or pm[1] != 1 or pm[2] <= 49152:  # the 48 KB opt-in (static slots) is done by Triton above it
            raise ValueError("cluster kernel: unexpected launch metadata %r" % (pm,))
        pm[1] = split_k
        kern = state["cbf_cluster_kernels"][key] = (ck, tuple(pm))
    ck, pm = kern
    stream = torch.cuda.current_stream().cuda_stream
    ck.run(grid[0], grid[1], grid[2], stream, ck.function, pm, ck.launch_metadata(grid, stream, *args),
           knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook, *args)
    return out

@triton.jit
def _bbp__cbf_router_partials_pdl(X, HI, LO, PARTIAL, M, K: tl.constexpr, N: tl.constexpr, SXM, SXK,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                             SPLIT_K: tl.constexpr, TRIG: tl.constexpr):
    """_cbf_router_partials plus griddepcontrol.launch_dependents (TRIG 1: at the start, 2: after the K loop)."""
    pid_n = tl.program_id(0)
    split = tl.program_id(1)
    pid_m = tl.program_id(2)
    t = 0
    if TRIG == 1:
        t = tl.inline_asm_elementwise("griddepcontrol.launch_dependents; mov.u32 $0, 0;", "=r,r", [pid_n],
                                      dtype=tl.int32, is_pure=False, pack=1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    iterations = triton.cdiv(K, SPLIT_K * BLOCK_K)
    acc_hi = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
    acc_lo = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
    for tile in range(iterations):
        kk = (split * iterations + tile) * BLOCK_K + ks
        xx = tl.load(X + rows[:, None] * SXM + kk[None, :] * SXK, mask=(rows[:, None] < M) & (kk[None, :] < K),
                     other=0)
        hi = tl.load(HI + kk[:, None] * N + cols[None, :], mask=(kk[:, None] < K) & (cols[None, :] < N), other=0)
        lo = tl.load(LO + kk[:, None] * N + cols[None, :], mask=(kk[:, None] < K) & (cols[None, :] < N), other=0)
        acc_hi = tl.dot(xx, hi, acc_hi, input_precision="ieee")
        acc_lo = tl.dot(xx, lo, acc_lo, input_precision="ieee")
    if TRIG == 2:
        t = tl.inline_asm_elementwise("griddepcontrol.launch_dependents; mov.u32 $0, 0;", "=r,r", [pid_n],
                                      dtype=tl.int32, is_pure=False, pack=1)
    off = rows[:, None] * N + cols[None, :] + t
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    tl.store(PARTIAL + split * M * N + off, acc_hi + acc_lo, mask=mask)

@triton.jit
def _bbp__cbf_router_reduce_pdl(PARTIAL, OUT, MN, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
    """_cbf_router_reduce behind griddepcontrol.wait (the partials grid has completed and its writes are visible)."""
    w = tl.inline_asm_elementwise("griddepcontrol.wait; mov.u32 $0, 0;", "=r,r", [tl.program_id(0)],
                                  dtype=tl.int32, is_pure=False, pack=1)
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK) + w
    splits = tl.arange(0, SPLIT_K)
    values = tl.load(PARTIAL + splits[:, None] * MN + offsets[None, :], mask=offsets[None, :] < MN, other=0)
    tl.store(OUT + offsets, tl.sum(values, axis=0), mask=offsets < MN)

def _bbp__cbf_launch_router_pdl(x, n, state, cfg):
    block_n, block_k, split_k, warps, stages, block_m = cfg
    m, k = x.shape
    if split_k * m * n > state["cbf_router_partials"].numel():
        raise ValueError("router scratch too small for this shape")
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    _bbp__cbf_router_partials_pdl[(triton.cdiv(n, block_n), split_k, triton.cdiv(m, block_m))](
        x, state["router_hi_t"], state["router_lo_t"], state["cbf_router_partials"], m, k, n, x.stride(0), x.stride(1),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, SPLIT_K=split_k, TRIG=2 if m == 256 else 1,
        num_warps=warps, num_stages=stages)
    _bbp__cbf_router_reduce_pdl[(triton.cdiv(m * n, 128),)](state["cbf_router_partials"], out, m * n, SPLIT_K=split_k,
                                                       BLOCK=128, num_warps=4, launch_pdl=True)
    return out

@triton.jit
def _bbp__cbf_skinny_gemm_tma_tiled(x_desc, w_desc, w2_desc, out_ptr, part_ptr, cnt_ptr, M, N, K,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                     SPLIT_K: tl.constexpr, HILO: tl.constexpr, OUT_F32: tl.constexpr):
    """_skinny_gemm with weight and activation tiles fetched by TMA (host-built tensor descriptors);
    rows of x beyond M are zero-filled by the copy engine. K is cut into SPLIT_K ranges of whole blocks."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    kb_total = K // BLOCK_K
    kb0 = pid_k * kb_total // SPLIT_K
    kb1 = (pid_k + 1) * kb_total // SPLIT_K
    n0 = pid_n * BLOCK_N
    m0 = pid_m * BLOCK_M
    k = kb0 * BLOCK_K
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for kb in range(kb0, kb1):
        xt = x_desc.load([m0, k]).T
        acc = tl.dot(w_desc.load([(pid_n * kb_total + kb) * BLOCK_N, 0]), xt, acc)
        if HILO:
            acc = tl.dot(w2_desc.load([n0, k]), xt, acc)
        k += BLOCK_K
    offs_n = n0 + tl.arange(0, BLOCK_N)
    offs_m = m0 + tl.arange(0, BLOCK_M)
    m_mask = offs_m[None, :] < M
    out_ptrs = out_ptr + offs_m[None, :].to(tl.int64) * N + offs_n[:, None]
    if SPLIT_K == 1:
        if OUT_F32:
            tl.store(out_ptrs, acc, mask=m_mask)
        else:
            tl.store(out_ptrs, acc.to(tl.bfloat16), mask=m_mask)
    else:
        tile = pid_m * SPLIT_K
        p_base = part_ptr + (tile * BLOCK_M).to(tl.int64) * N
        p_off = (tl.arange(0, BLOCK_M)[None, :] * N + offs_n[:, None]).to(tl.int64)
        tl.store(p_base + pid_k * BLOCK_M * N + p_off, acc)
        tl.debug_barrier()
        cnt_idx = pid_m * tl.num_programs(1) + pid_n
        arrived = tl.atomic_add(cnt_ptr + cnt_idx, 1, sem="acq_rel", scope="gpu")
        if arrived == SPLIT_K - 1:
            tot = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
            for s in tl.static_range(SPLIT_K):
                tot += tl.load(p_base + s * BLOCK_M * N + p_off, cache_modifier=".cg")
            if OUT_F32:
                tl.store(out_ptrs, tot, mask=m_mask)
            else:
                tl.store(out_ptrs, tot.to(tl.bfloat16), mask=m_mask)
            tl.atomic_xchg(cnt_ptr + cnt_idx, 0, sem="relaxed", scope="gpu")

def _bbp__cbf_tile_weights(w, bn, bk):
    """Lossless repack: the same BF16 values, laid out so tile (n, k) is rows (n * K/bk + k) * bn ... + bn of BK."""
    n, k = w.shape
    return w.view(n // bn, bn, k // bk, bk).permute(0, 2, 1, 3).contiguous().view(-1, bk)

def _bbp__cbf_launch_tma_tiled(x, wt, n, state, cfg, block_m):
    m, k = x.shape
    block_n, block_k, split_k, warps, stages = cfg
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    x_desc = TensorDescriptor.from_tensor(x, [block_m, block_k])
    w_desc = TensorDescriptor.from_tensor(wt, [block_n, block_k])
    _bbp__cbf_skinny_gemm_tma_tiled[(triton.cdiv(m, block_m), n // block_n, split_k)](
        x_desc, w_desc, w_desc, out, state["cbf_partials"], state["cbf_counters"], m, n, k, BLOCK_M=block_m,
        BLOCK_N=block_n, BLOCK_K=block_k, SPLIT_K=split_k, HILO=False, OUT_F32=False, num_warps=warps,
        num_stages=stages)
    return out

_bbp_CBF_TILED = {"unpooler": (64, 256, 1, 4, 4), "pooler": (64, 256, 1, 4, 4)}  # unpooler 9-32, pooler 2-32 tokens

@triton.jit
def _bbp__cbf_lm_partials_tiled(x_desc, w_desc, part_ptr, out_ptr, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                       BLOCK_K: tl.constexpr, SPLIT_K: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    kb_total = K // BLOCK_K
    kb0 = pid_k * kb_total // SPLIT_K
    kb1 = (pid_k + 1) * kb_total // SPLIT_K
    m0 = pid_m * BLOCK_M
    n0 = pid_n * BLOCK_N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k = kb0 * BLOCK_K
    for kb in range(kb0, kb1):
        a = x_desc.load([m0, k])
        b = w_desc.load([(pid_n * kb_total + kb) * BLOCK_N, 0])
        acc = tl.dot(a, b.T, acc)
        k += BLOCK_K
    offs_m = m0 + tl.arange(0, BLOCK_M)
    offs_n = n0 + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    off = offs_m[:, None].to(tl.int64) * N + offs_n[None, :]
    if SPLIT_K == 1:
        tl.store(out_ptr + off, acc.to(tl.bfloat16), mask=mask)
    else:
        tl.store(part_ptr + pid_k.to(tl.int64) * M * N + off, acc, mask=mask)

def _bbp__cbf_launch_lm_tiled(x, wt, n, state, cfg):
    block_n, block_k, split_k, warps, block_m = cfg
    m, k = x.shape
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if split_k > 1 and split_k * m * n > state["cbf_lm_partials"].numel():
        raise ValueError("split-K scratch too small for this shape")
    x_desc = TensorDescriptor.from_tensor(x, [block_m, block_k])
    w_desc = TensorDescriptor.from_tensor(wt, [block_n, block_k])
    _bbp__cbf_lm_partials_tiled[(n // block_n, split_k, triton.cdiv(m, block_m))](
        x_desc, w_desc, state["cbf_lm_partials"], out, m, n, k, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
        SPLIT_K=split_k, num_warps=warps, num_stages=state["cbf_lm_stages"])
    if split_k > 1:
        _bbp__cbf_lm_reduce[(triton.cdiv(m * n, 1024),)](state["cbf_lm_partials"], out, m * n, SPLIT_K=split_k,
                                                    BLOCK=1024, num_warps=4)
    return out

def _bbp__cbf_prepare(state, device):
    state["cbf_partials"] = torch.empty(1 << 20, dtype=torch.float32, device=device)
    state["cbf_counters"] = torch.zeros(4096, dtype=torch.int32, device=device)
    state["cbf_lm_partials"] = torch.empty(4 << 20, dtype=torch.float32, device=device)  # 16 MiB of FP32 partials
    state["cbf_router_partials"] = torch.empty(1 << 20, dtype=torch.float32, device=device)  # 4 MiB
    # 4 pipeline stages need 131 KB of shared memory (H200: 228 KB); 3 elsewhere (e.g. 101 KB on sm_120)
    state["cbf_lm_stages"] = 4 if torch.cuda.get_device_capability(device)[0] == 9 else 3
    state["cbf_cluster_kernels"] = {}
    if TensorDescriptor is not None:
        state["cbf_tiled"] = {layer: _bbp__cbf_tile_weights(state[layer], cfg[0], cfg[1]) for layer, cfg in _bbp_CBF_TILED.items()}
        state["cbf_tiled_lm"] = {"qkv_gate": _bbp__cbf_tile_weights(state["qkv_gate"], _bbp_CBF_LM128["qkv_gate"][0],
                                                                _bbp_CBF_LM128["qkv_gate"][1])}
    state["cbf_pdl_ok"] = torch.cuda.get_device_capability(device)[0] >= 9  # griddepcontrol: sm_90+
    state["cbf_cluster_ok"] = torch.cuda.get_device_capability(device)[0] == 9  # Hopper (227 KB shared memory)

def _bbp__cbf_dispatch(x, layer, n, state):
    """This block's output for the call, or None when the case is not one it serves."""
    m = x.shape[0]
    if layer == "router" and m in _bbp_CBF_ROUTER_HILO:
        if state["cbf_pdl_ok"]:
            try:
                return _bbp__cbf_launch_router_pdl(x, n, state, _bbp_CBF_ROUTER_HILO[m])
            except Exception as exc:  # first use happens before capture; the plain two-kernel launches serve the router from then on
                state["cbf_pdl_ok"] = False
                print("c047: dependent launch unavailable (%s: %s); the router keeps c043's launches" % (type(exc).__name__, exc))
        return _bbp__cbf_launch_router(x, n, state, _bbp_CBF_ROUTER_HILO[m])
    if m == 128 and layer == "pooler":
        # cuBLAS on swapped operands; the column-major view has the required shape and dtype
        return torch.mm(state[layer][:n], x.t()).t()
    if m == 128 and layer == "qkv_gate" and "cbf_tiled_lm" in state:
        return _bbp__cbf_launch_lm_tiled(x, state["cbf_tiled_lm"][layer], n, state, _bbp_CBF_LM128[layer])
    if m == 128 and layer in _bbp_CBF_LM128 and TensorDescriptor is not None:
        return _bbp__cbf_launch_lm(x, state[layer][:n], n, state, _bbp_CBF_LM128[layer])
    if m > 32:
        return None
    if layer == "unpooler" and 1 < m <= 8:
        if state["cbf_cluster_ok"] and TensorDescriptor is not None:
            try:
                return _bbp__cbf_launch_cluster(x, state[layer][:n], n, state, _bbp_CBF_CLUSTER_UNPOOL8, 16)
            except Exception as exc:  # first use happens before capture; the global-reduction streaming kernel serves from then on
                state["cbf_cluster_ok"] = False
                print("c048: cluster kernel unavailable (%s: %s); c043's kernels serve" % (type(exc).__name__, exc))
        return _bbp__cbf_launch(x, state[layer][:n], n, state, _bbp_CBF_UNPOOL8, 16)
    if m == 1 and layer in _bbp_CBF_GEMV1:
        return _bbp__cbf_launch_gemv(x, state[layer][:n], n, _bbp_CBF_GEMV1[layer])
    if m == 1 and layer == "router":
        return _bbp__cbf_launch_router1(x, state["router"], n, _bbp_CBF_ROUTER1_ROWS)
    if layer == "qkv_gate" and 1 < m <= 32 and state["cbf_cluster_ok"] and TensorDescriptor is not None:
        try:
            return _bbp__cbf_launch_cluster(x, state[layer][:n], n, state, _bbp_CBF_CLUSTER, max(16, triton.next_power_of_2(m)))
        except Exception as exc:  # first use happens before capture; the non-cluster kernels serve qkv_gate from then on
            state["cbf_cluster_ok"] = False
            print("c046: cluster kernel unavailable (%s: %s); qkv_gate keeps c043's kernels" % (type(exc).__name__, exc))
    if 16 < m and layer in _bbp_CBF_TMA32 and TensorDescriptor is not None:
        return _bbp__cbf_launch_tma(x, state[layer][:n], None, n, state, _bbp_CBF_TMA32[layer], max(16, triton.next_power_of_2(m)),
                               torch.bfloat16)
    if 8 < m <= 16 and layer in _bbp_CBF_TMA16 and TensorDescriptor is not None:
        return _bbp__cbf_launch_tma(x, state[layer][:n], None, n, state, _bbp_CBF_TMA16[layer], 16, torch.bfloat16)
    if ((layer == "unpooler" and 8 < m) or (layer == "pooler" and 1 < m)) and "cbf_tiled" in state:
        return _bbp__cbf_launch_tma_tiled(x, state["cbf_tiled"][layer], n, state, _bbp_CBF_TILED[layer],
                                     max(16, triton.next_power_of_2(m)))
    if 1 < m and layer in _bbp_CBF_TMA and TensorDescriptor is not None:
        return _bbp__cbf_launch_tma(x, state[layer][:n], None, n, state, _bbp_CBF_TMA[layer], max(16, triton.next_power_of_2(m)),
                               torch.bfloat16)
    if (layer, 1 if m == 1 else 16 if m <= 16 else 32) not in _bbp_CBF_ENABLED:
        return None
    cfg = _bbp_CBF_STREAM.get((layer, 16 if m <= 16 else 32))
    if cfg is None:
        return None
    return _bbp__cbf_launch(x, state[layer][:n], n, state, cfg, max(16, triton.next_power_of_2(m)))

def _bbp_prepare(weights):
    state = {name: w.contiguous() for name, w in weights.items()}
    state["_pooler_use_library"] = torch.cuda.get_device_capability(weights["pooler"].device)[0] == 9
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    state["router_hi_t"] = hi.t().contiguous()
    state["router_lo_t"] = lo.t().contiguous()
    _bbp__cbf_prepare(state, router.device)
    return state

@triton.jit
def _bbp__router_single_token(X, W, Y, K: tl.constexpr, SX: tl.constexpr,
                         SW: tl.constexpr, TILE_K: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.arange(0, TILE_K)
    accum = tl.full((TILE_K,), 0, tl.float32)
    for tile in range(triton.cdiv(K, TILE_K)):
        k = tile * TILE_K + columns
        x = tl.load(X + k * SX, mask=k < K, other=0).to(tl.float32)
        w = tl.load(W + row * SW + k, mask=k < K, other=0)
        accum += w * x
    tl.store(Y + row, tl.sum(accum, axis=0))

@triton.jit
def _bbp__router_eight_tokens(X, W, Y, K: tl.constexpr, N: tl.constexpr,
                         SXM: tl.constexpr, SXK: tl.constexpr,
                         SW: tl.constexpr, TILE_K: tl.constexpr):
    row = tl.program_id(0)
    tokens = tl.arange(0, 8)
    columns = tl.arange(0, TILE_K)
    accum = tl.full((8, TILE_K), 0, tl.float32)
    for tile in range(triton.cdiv(K, TILE_K)):
        k = tile * TILE_K + columns
        x = tl.load(X + tokens[:, None] * SXM + k[None, :] * SXK,
                    mask=k[None, :] < K, other=0).to(tl.float32)
        w = tl.load(W + row * SW + k, mask=k < K, other=0)
        accum += x * w[None, :]
    tl.store(Y + tokens * N + row, tl.sum(accum, axis=1))

@triton.jit
def _bbp__router_m16_hilo_partials(X, HI, LO, PARTIAL, K: tl.constexpr,
                             N: tl.constexpr, SXM: tl.constexpr,
                             SXK: tl.constexpr, BLOCK_N: tl.constexpr,
                             BLOCK_K: tl.constexpr, SPLIT_K: tl.constexpr):
    rows = tl.arange(0, 16)
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    split = tl.program_id(1)
    ks = tl.arange(0, BLOCK_K)
    iterations = triton.cdiv(K, SPLIT_K * BLOCK_K)
    acc_hi = tl.full((16, BLOCK_N), 0, tl.float32)
    acc_lo = tl.full((16, BLOCK_N), 0, tl.float32)
    for tile in range(iterations):
        kk = (split * iterations + tile) * BLOCK_K + ks
        xx = tl.load(X + rows[:, None] * SXM + kk[None, :] * SXK,
                     mask=kk[None, :] < K, other=0)
        hi = tl.load(HI + kk[:, None] * N + cols[None, :],
                     mask=(kk[:, None] < K) & (cols[None, :] < N), other=0)
        lo = tl.load(LO + kk[:, None] * N + cols[None, :],
                     mask=(kk[:, None] < K) & (cols[None, :] < N), other=0)
        acc_hi = tl.dot(xx, hi, acc_hi, input_precision="ieee")
        acc_lo = tl.dot(xx, lo, acc_lo, input_precision="ieee")
    tl.store(PARTIAL + split * 16 * N + rows[:, None] * N + cols[None, :],
             acc_hi + acc_lo, mask=cols[None, :] < N)

@triton.jit
def _bbp__router_m16_hilo_reduce(PARTIAL, OUT, N: tl.constexpr,
                           SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    splits = tl.arange(0, SPLIT_K)
    values = tl.load(PARTIAL + splits[:, None] * 16 * N + offsets[None, :],
                     mask=offsets[None, :] < 16 * N, other=0)
    tl.store(OUT + offsets, tl.sum(values, axis=0), mask=offsets < 16 * N)

@triton.jit
def _bbp__router_m32_hilo_partials(X, HI, LO, PARTIAL, K: tl.constexpr,
                             N: tl.constexpr, SXM: tl.constexpr,
                             SXK: tl.constexpr, BLOCK_N: tl.constexpr,
                             BLOCK_K: tl.constexpr, SPLIT_K: tl.constexpr):
    rows = tl.arange(0, 32)
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    split = tl.program_id(1)
    ks = tl.arange(0, BLOCK_K)
    iterations = triton.cdiv(K, SPLIT_K * BLOCK_K)
    acc_hi = tl.full((32, BLOCK_N), 0, tl.float32)
    acc_lo = tl.full((32, BLOCK_N), 0, tl.float32)
    for tile in range(iterations):
        kk = (split * iterations + tile) * BLOCK_K + ks
        xx = tl.load(X + rows[:, None] * SXM + kk[None, :] * SXK,
                     mask=kk[None, :] < K, other=0)
        hi = tl.load(HI + kk[:, None] * N + cols[None, :],
                     mask=(kk[:, None] < K) & (cols[None, :] < N), other=0)
        lo = tl.load(LO + kk[:, None] * N + cols[None, :],
                     mask=(kk[:, None] < K) & (cols[None, :] < N), other=0)
        acc_hi = tl.dot(xx, hi, acc_hi, input_precision="ieee")
        acc_lo = tl.dot(xx, lo, acc_lo, input_precision="ieee")
    tl.store(PARTIAL + split * 32 * N + rows[:, None] * N + cols[None, :],
             acc_hi + acc_lo, mask=cols[None, :] < N)

@triton.jit
def _bbp__router_m32_hilo_reduce(PARTIAL, OUT, N: tl.constexpr,
                           SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    splits = tl.arange(0, SPLIT_K)
    values = tl.load(PARTIAL + splits[:, None] * 32 * N + offsets[None, :],
                     mask=offsets[None, :] < 32 * N, other=0)
    tl.store(OUT + offsets, tl.sum(values, axis=0), mask=offsets < 32 * N)

@triton.jit
def _bbp__router_m128_hilo_partials(X, HI, LO, PARTIAL, K: tl.constexpr,
                             N: tl.constexpr, SXM: tl.constexpr,
                             SXK: tl.constexpr, BLOCK_N: tl.constexpr,
                             BLOCK_K: tl.constexpr, SPLIT_K: tl.constexpr):
    rows = tl.program_id(2) * 32 + tl.arange(0, 32)
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    split = tl.program_id(1)
    ks = tl.arange(0, BLOCK_K)
    iterations = triton.cdiv(K, SPLIT_K * BLOCK_K)
    acc_hi = tl.full((32, BLOCK_N), 0, tl.float32)
    acc_lo = tl.full((32, BLOCK_N), 0, tl.float32)
    for tile in range(iterations):
        kk = (split * iterations + tile) * BLOCK_K + ks
        xx = tl.load(X + rows[:, None] * SXM + kk[None, :] * SXK,
                     mask=kk[None, :] < K, other=0)
        hi = tl.load(HI + kk[:, None] * N + cols[None, :],
                     mask=(kk[:, None] < K) & (cols[None, :] < N), other=0)
        lo = tl.load(LO + kk[:, None] * N + cols[None, :],
                     mask=(kk[:, None] < K) & (cols[None, :] < N), other=0)
        acc_hi = tl.dot(xx, hi, acc_hi, input_precision="ieee")
        acc_lo = tl.dot(xx, lo, acc_lo, input_precision="ieee")
    tl.store(PARTIAL + split * 128 * N + rows[:, None] * N + cols[None, :],
             acc_hi + acc_lo, mask=cols[None, :] < N)

@triton.jit
def _bbp__router_m128_hilo_reduce(PARTIAL, OUT, N: tl.constexpr,
                           SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    splits = tl.arange(0, SPLIT_K)
    values = tl.load(PARTIAL + splits[:, None] * 128 * N + offsets[None, :],
                     mask=offsets[None, :] < 128 * N, other=0)
    tl.store(OUT + offsets, tl.sum(values, axis=0), mask=offsets < 128 * N)

@triton.jit
def _bbp__router_m256_hilo_partials(X, HI, LO, PARTIAL, K: tl.constexpr,
                             N: tl.constexpr, SXM: tl.constexpr,
                             SXK: tl.constexpr, BLOCK_N: tl.constexpr,
                             BLOCK_K: tl.constexpr, SPLIT_K: tl.constexpr):
    rows = tl.program_id(2) * 64 + tl.arange(0, 64)
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    split = tl.program_id(1)
    ks = tl.arange(0, BLOCK_K)
    iterations = triton.cdiv(K, SPLIT_K * BLOCK_K)
    acc_hi = tl.full((64, BLOCK_N), 0, tl.float32)
    acc_lo = tl.full((64, BLOCK_N), 0, tl.float32)
    for tile in range(iterations):
        kk = (split * iterations + tile) * BLOCK_K + ks
        xx = tl.load(X + rows[:, None] * SXM + kk[None, :] * SXK,
                     mask=kk[None, :] < K, other=0)
        hi = tl.load(HI + kk[:, None] * N + cols[None, :],
                     mask=(kk[:, None] < K) & (cols[None, :] < N), other=0)
        lo = tl.load(LO + kk[:, None] * N + cols[None, :],
                     mask=(kk[:, None] < K) & (cols[None, :] < N), other=0)
        acc_hi = tl.dot(xx, hi, acc_hi, input_precision="ieee")
        acc_lo = tl.dot(xx, lo, acc_lo, input_precision="ieee")
    tl.store(PARTIAL + split * 256 * N + rows[:, None] * N + cols[None, :],
             acc_hi + acc_lo, mask=cols[None, :] < N)

@triton.jit
def _bbp__router_m256_hilo_reduce(PARTIAL, OUT, N: tl.constexpr,
                           SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    splits = tl.arange(0, SPLIT_K)
    values = tl.load(PARTIAL + splits[:, None] * 256 * N + offsets[None, :],
                     mask=offsets[None, :] < 256 * N, other=0)
    tl.store(OUT + offsets, tl.sum(values, axis=0), mask=offsets < 256 * N)

@triton.jit
def _bbp__pooler_m16_direct(X, W, OUT, K: tl.constexpr, N: tl.constexpr,
                       SXM: tl.constexpr, SXK: tl.constexpr, SW: tl.constexpr,
                       BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    rows = tl.arange(0, 16)
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    acc = tl.full((16, BLOCK_N), 0, tl.float32)
    for tile in range(triton.cdiv(K, BLOCK_K)):
        kk = tile * BLOCK_K + ks
        xx = tl.load(X + rows[:, None] * SXM + kk[None, :] * SXK,
                     mask=kk[None, :] < K, other=0)
        ww = tl.load(W + cols[:, None] * SW + kk[None, :],
                     mask=(cols[:, None] < N) & (kk[None, :] < K), other=0)
        acc = tl.dot(xx, tl.trans(ww), acc, input_precision="ieee")
    tl.store(OUT + rows[:, None] * N + cols[None, :], acc,
             mask=cols[None, :] < N)

@triton.jit
def _bbp__pooler_m8_direct(X, W, OUT, K: tl.constexpr, N: tl.constexpr,
                       SXM: tl.constexpr, SXK: tl.constexpr, SW: tl.constexpr,
                       BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    rows = tl.arange(0, 16)
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    acc = tl.full((16, BLOCK_N), 0, tl.float32)
    for tile in range(triton.cdiv(K, BLOCK_K)):
        kk = tile * BLOCK_K + ks
        xx = tl.load(X + rows[:, None] * SXM + kk[None, :] * SXK,
                     mask=(rows[:, None] < 8) & (kk[None, :] < K), other=0)
        ww = tl.load(W + cols[:, None] * SW + kk[None, :],
                     mask=(cols[:, None] < N) & (kk[None, :] < K), other=0)
        acc = tl.dot(xx, tl.trans(ww), acc, input_precision="ieee")
    tl.store(OUT + rows[:, None] * N + cols[None, :], acc,
             mask=(rows[:, None] < 8) & (cols[None, :] < N))

@triton.jit
def _bbp__pooler_single_token(X, W, Y, K: tl.constexpr, N: tl.constexpr,
                         SX: tl.constexpr, SW: tl.constexpr,
                         ROWS: tl.constexpr, TILE_K: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    columns = tl.arange(0, TILE_K)
    accum = tl.full((ROWS, TILE_K), 0, tl.float32)
    for tile in range(triton.cdiv(K, TILE_K)):
        k = tile * TILE_K + columns
        x = tl.load(X + k * SX, mask=k < K, other=0).to(tl.float32)
        w = tl.load(W + rows[:, None] * SW + k[None, :],
                    mask=(rows[:, None] < N) & (k[None, :] < K),
                    other=0, cache_modifier=".cg").to(tl.float32)
        accum += w * x[None, :]
    out = tl.sum(accum, axis=1)
    tl.store(Y + rows, out, mask=rows < N)

def _bbp_kernel_fn(data, state):
    x, layer = data["x"], data["config"]["layer"]
    out = _bbp__cbf_dispatch(x, layer, data["config"]["n"], state)
    if out is not None:  # served by one of the kernels above (see _cbf_dispatch)
        return out
    if layer == "pooler" and x.shape[0] == 1:
        weight = state["pooler"]
        n = data["config"]["n"]
        out = torch.empty((1, n), device=x.device, dtype=torch.bfloat16)
        _bbp__pooler_single_token[(triton.cdiv(n, 4),)](
            x, weight, out, x.shape[1], n, x.stride(1), weight.stride(0),
            ROWS=4, TILE_K=2048, num_warps=16,
        )
        return out
    if layer == "router" and x.shape[0] == 1:
        weight = state["router"]
        n = data["config"]["n"]
        out = torch.empty((1, n), device=x.device, dtype=torch.float32)
        _bbp__router_single_token[(n,)](
            x, weight, out, x.shape[1], x.stride(1), weight.stride(0),
            TILE_K=2048, num_warps=4,
        )
        return out
    if layer == "router" and x.shape[0] == 8:
        weight = state["router"]
        n = data["config"]["n"]
        out = torch.empty((8, n), device=x.device, dtype=torch.float32)
        _bbp__router_eight_tokens[(n,)](
            x, weight, out, x.shape[1], n, x.stride(0), x.stride(1),
            weight.stride(0), TILE_K=1024, num_warps=8,
        )
        return out
    if layer == "router" and x.shape[0] == 16:
        n = data["config"]["n"]
        partial = torch.empty((16, 16, n), device=x.device, dtype=torch.float32)
        out = torch.empty((16, n), device=x.device, dtype=torch.float32)
        _bbp__router_m16_hilo_partials[(triton.cdiv(n, 32), 16)](
            x, state["router_hi_t"], state["router_lo_t"], partial,
            x.shape[1], n, x.stride(0), x.stride(1),
            BLOCK_N=32, BLOCK_K=64, SPLIT_K=16, num_warps=4,
        )
        _bbp__router_m16_hilo_reduce[(triton.cdiv(16 * n, 128),)](
            partial, out, n, SPLIT_K=16, BLOCK=128, num_warps=4,
        )
        return out
    if layer == "router" and x.shape[0] == 32:
        n = data["config"]["n"]
        partial = torch.empty((32, 32, n), device=x.device, dtype=torch.float32)
        out = torch.empty((32, n), device=x.device, dtype=torch.float32)
        _bbp__router_m32_hilo_partials[(triton.cdiv(n, 32), 32)](
            x, state["router_hi_t"], state["router_lo_t"], partial,
            x.shape[1], n, x.stride(0), x.stride(1),
            BLOCK_N=32, BLOCK_K=64, SPLIT_K=32, num_warps=4,
        )
        _bbp__router_m32_hilo_reduce[(triton.cdiv(32 * n, 128),)](
            partial, out, n, SPLIT_K=32, BLOCK=128, num_warps=4,
        )
        return out
    if layer == "router" and x.shape[0] == 256:
        n = data["config"]["n"]
        partial = torch.empty((8, 256, n), device=x.device, dtype=torch.float32)
        out = torch.empty((256, n), device=x.device, dtype=torch.float32)
        _bbp__router_m256_hilo_partials[(triton.cdiv(n, 64), 8, 4)](
            x, state["router_hi_t"], state["router_lo_t"], partial,
            x.shape[1], n, x.stride(0), x.stride(1),
            BLOCK_N=64, BLOCK_K=64, SPLIT_K=8, num_warps=4,
        )
        _bbp__router_m256_hilo_reduce[(triton.cdiv(256 * n, 128),)](
            partial, out, n, SPLIT_K=8, BLOCK=128, num_warps=4,
        )
        return out
    if layer == "router" and x.shape[0] == 128:
        n = data["config"]["n"]
        partial = torch.empty((8, 128, n), device=x.device, dtype=torch.float32)
        out = torch.empty((128, n), device=x.device, dtype=torch.float32)
        _bbp__router_m128_hilo_partials[(triton.cdiv(n, 64), 8, 4)](
            x, state["router_hi_t"], state["router_lo_t"], partial,
            x.shape[1], n, x.stride(0), x.stride(1),
            BLOCK_N=64, BLOCK_K=64, SPLIT_K=8, num_warps=4,
        )
        _bbp__router_m128_hilo_reduce[(triton.cdiv(128 * n, 128),)](
            partial, out, n, SPLIT_K=8, BLOCK=128, num_warps=4,
        )
        return out
    if layer == "pooler" and x.shape[0] == 8 and not state["_pooler_use_library"]:
        n = data["config"]["n"]
        weight = state["pooler"]
        out = torch.empty((8, n), device=x.device, dtype=torch.bfloat16)
        _bbp__pooler_m8_direct[(triton.cdiv(n, 16),)](
            x, weight, out, x.shape[1], n, x.stride(0), x.stride(1),
            weight.stride(0), BLOCK_N=16, BLOCK_K=128, num_warps=4,
        )
        return out
    if layer == "pooler" and x.shape[0] == 16 and not state["_pooler_use_library"]:
        n = data["config"]["n"]
        weight = state["pooler"]
        out = torch.empty((16, n), device=x.device, dtype=torch.bfloat16)
        _bbp__pooler_m16_direct[(triton.cdiv(n, 16),)](
            x, weight, out, x.shape[1], n, x.stride(0), x.stride(1),
            weight.stride(0), BLOCK_N=16, BLOCK_K=128, num_warps=4,
        )
        return out
    if layer != "router":
        # The unpooler's slice is its first N rows (all of them above 8 tokens).
        return _bf16_gemm_dispatch_impl(x, state[layer][: data["config"]["n"]], None)
    if x.shape[0] <= _bbp_ROUTER_FP32_MAX_TOKENS:
        return F.linear(x.float(), state["router"])
    acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
    acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
    return acc

PROJ_BUCKETS = False  # other m: the choice of the scored m bucket (1, 2-8, 9-16, 17-32, 33-128, 129+), router aside

_ours_prepare, _ours_kernel_fn = prepare, kernel_fn

def prepare(weights):
    state = _ours_prepare(weights)
    state["bbp"] = _bbp_prepare(weights)
    torch.cuda.synchronize()
    return state

def kernel_fn(data, state):
    cfg = data["config"]
    m = cfg["m"]
    if PROJ_BUCKETS and cfg["layer"] != "router":  # shape-only: bigboateng's dispatch serves ranges of m
        m = 1 if m <= 1 else 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else 128 if m <= 128 else 256
    if PROJ_IMPL.get((cfg["layer"], m), "ours") == "bb":
        return _bbp_kernel_fn(data, state["bbp"])
    return _ours_kernel_fn(data, state)

PROJ_IMPL = {('qkv_gate', 1): 'bb', ('o', 1): 'bb', ('unpooler', 1): 'bb', ('router', 1): 'bb', ('qkv_gate', 16): 'bb', ('o', 16): 'bb', ('qkv_gate', 32): 'bb', ('o', 32): 'bb', ('router', 32): 'bb'}  # make_hybrid_d.py

def _p12_records(st, kd):
    """src g12w state -> [stage of kd chunks][tile][kd][6144] records (lo halves 2 KB apart, then the hi plane)."""
    n, k = st["n"], st["k"]
    nt, nkc = n // 64, k // 64
    r = st["raw"].reshape(nkc // 4, nt, 24576)
    lo = r[..., :16384].reshape(nkc // 4, nt, 4, 128, 2, 16).transpose(3, 4).reshape(nkc // 4, nt, 4, 4096)
    hi = r[..., 16384:].reshape(nkc // 4, nt, 4, 2048)
    rec = torch.cat([lo, hi], -1)  # [stage4][tile][4][6144]
    rec = rec.permute(1, 0, 2, 3).reshape(nt, nkc, 6144)  # [tile][chunk]
    return rec.reshape(nt, nkc // kd, kd, 6144).transpose(0, 1).contiguous()

def _p12_esc_thread_queues(st):
    """src g12w escape table -> per (tile, consumer thread) a chunk-sorted queue of NSL words c << 24 | register q << 20
    | half << 16 | bf16 bits of w' (empty: 0xFFFFFFFF); NSL = the most per thread (>= 1), ESM = the most of one
    thread in one chunk. Thread 32 (r >> 4) + 4 (r & 7) + (j & 7) / 2 holds row r, column j of a chunk in register
    q = (r >> 3 & 1) + 2 (j >> 3 & 1) + 4 (j >> 4), half j & 1."""
    n, k = st["n"], st["k"]
    nt, nkc = n // 64, k // 64
    tc = (st["etab"].to(torch.int64) & 0xFFFFFFFF).cpu().tolist()
    q = [[[] for _ in range(128)] for _ in range(nt)]
    for row, ent in enumerate(tc):
        tile, s4 = row // (nkc // 4), row % (nkc // 4)
        for e in range(int(ent[0])):
            v = int(ent[1 + e])
            u, r, j = (v >> 28) & 3, (v >> 22) & 63, (v >> 16) & 63
            c = s4 * 4 + u
            tid = 32 * (r >> 4) + 4 * (r & 7) + ((j & 7) >> 1)
            qi = ((r >> 3) & 1) + 2 * ((j >> 3) & 1) + 4 * (j >> 4)
            q[tile][tid].append((c << 24) | (qi << 20) | ((j & 1) << 16) | (v & 0xFFFF))
    nsl = max(1, max(len(x) for t in q for x in t))
    esm = 1
    out = torch.full((nt, 128, nsl), 0xFFFFFFFF, dtype=torch.int64)
    for t in range(nt):
        for i in range(128):
            lst = sorted(q[t][i])
            for z, v in enumerate(lst):
                out[t, i, z] = v
            cs = [v >> 24 for v in lst]
            esm = max([esm] + [cs.count(c) for c in set(cs)])
    out = torch.where(out >= 2 ** 31, out - 2 ** 32, out).to(torch.int32).contiguous().to(st["etab"].device)
    return out, st["words"], nsl, esm

_P12K_SRC = r"""// p12k: p12 (decode once, register-A) with each 64-row tile's K split over an S-CTA cluster (proj12, board rows):
// rank r runs chunks [CLO(r), CLO(r + 1)); ranks 1.. push their FP32 accumulators into rank 0's shared memory
// (DSMEM), rank 0 adds them in rank order and stores. Lossless, not bit-identical (S in-order chains, added once).
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
struct __align__(64) TMap { u64 v[16]; };

// from the host: NKC (K / 64), KD (chunks per stage), NR, NX (ring stages), TA (tokens, padded to 8), GRP (chunks per
// wgmma commit group: KD % GRP == 0, NKC / GRP even), NSL (escape slots per thread), ESM (most escapes of one thread
// in one chunk)
#define RCH 6144
#define RSTG (KD * RCH)
#define XCH (TA * 128)
#define XSTG (KD * XCH)
#define NG (NKC / KD)
#define OFF_R 0
#define OFF_X (NR * RSTG)
#define OFF_C (OFF_X + NX * XSTG)          // the other ranks' accumulators (rank 0): (S - 1) x TA x 256 B
#define OFF_O (OFF_C + (S - 1) * TA * 256)
#define OFF_BAR (OFF_O + ((TA * 144 + 127) / 128) * 128)
// rank r's chunks: [CLO(r), CLO(r + 1)), each a multiple of 2 KD (host-checked via the table CL0 .. CL3)
__device__ __forceinline__ int clo(int r) { return r == 0 ? 0 : r == 1 ? CL1 : r == 2 ? CL2 : r == 3 ? CL3 : NKC; }
__device__ __forceinline__ void cluster_sync() {
    asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ u32 cluster_rank() { u32 r; asm volatile("mov.u32 %0, %cluster_ctarank;" : "=r"(r)); return r; }

__device__ __forceinline__ u32 smem_u32(const void* p) {
    u32 r; asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p)); return r; }
__device__ __forceinline__ void mbar_init(u32 b, u32 c) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(c) : "memory"); }
__device__ __forceinline__ void mbar_expect(u32 b, u32 tx) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(tx) : "memory"); }
__device__ __forceinline__ void mbar_arrive_if(u32 b, u32 pred) {  // predicated: no divergent branch
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %1, 0; @p mbarrier.arrive.shared::cta.b64 _, [%0]; }"
                 :: "r"(b), "r"(pred) : "memory"); }
__device__ __forceinline__ void mbar_wait(u32 b, u32 ph) {
    u32 ok;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                     : "=r"(ok) : "r"(b), "r"(ph) : "memory");
    } while (!ok);
}
__device__ __forceinline__ void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory"); }
__device__ __forceinline__ void tma2d_g2s(u32 dst, const TMap* m, int c0, int c1, u32 bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(dst), "l"(m), "r"(c0), "r"(c1), "r"(bar) : "memory"); }
__device__ __forceinline__ uint4 lds128(u32 a) {
    uint4 v; asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
    return v; }
__device__ __forceinline__ void sts16(u32 a, u16 v) {
    asm volatile("st.shared.u16 [%0], %1;" :: "r"(a), "h"(v) : "memory"); }
// K-major, 128-byte swizzle: SBO = 1024 B (8 rows of 128 B), LBO unused (1)
__device__ __forceinline__ u32 desc_lo(u32 saddr) { return __shfl_sync(0xffffffffu, ((saddr & 0x3FFFFu) >> 4) | 0x10000u, 0); }
__device__ __forceinline__ u64 desc_hi(u32 lo) { u64 d; asm("mov.b64 %0, {%1, %2};" : "=l"(d) : "r"(lo), "r"(0x40000040u)); return d; }
__device__ __forceinline__ u16 f2bf(float x) { u16 h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x)); return h; }

// one k16 A fragment (rows r, r + 8 x K k, k + 8 pairs) from two lo words and one hi word (g12w's _DEC_ASM)
__device__ __forceinline__ void dec(u32 l0, u32 l1, u32 h, u32 kc, u32& a0, u32& a1, u32& a2, u32& a3) {
    asm("{ .reg .b32 a, b;\n"
        "lop3.b32 a, %6, 0x87878787, %7, 0xEA;\n"
        "shf.l.wrap.b32 b, %6, %6, 4;\n"
        "lop3.b32 b, b, 0x87878787, %7, 0xEA;\n"
        "prmt.b32 %0, %4, a, 0x5140;\n"
        "prmt.b32 %1, %4, a, 0x7362;\n"
        "prmt.b32 %2, %5, b, 0x5140;\n"
        "prmt.b32 %3, %5, b, 0x7362; }"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(l0), "r"(l1), "r"(h), "r"(kc));
}
template <int V> struct IC { static constexpr int value = V; };
// a register set stays live (and unmoved) up to here: wgmma reads it asynchronously
__device__ __forceinline__ void pin_set(u32 (&a)[16 * GRP]) {
#pragma unroll
    for (int i = 0; i < 16 * GRP; i++) asm volatile("" : "+r"(a[i]) :: "memory");
}
__device__ __forceinline__ void mma(float (&d)[TA / 2], u32 a0, u32 a1, u32 a2, u32 a3, u64 desc, u32 sc) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %SC, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64nTAk16.f32.bf16.bf16 {MMA_D}, {%A0, %A1, %A2, %A3}, %DS, p, 1, 1, 0; }"
                 : MMA_OUT : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(sc) : "memory");
}
__device__ __forceinline__ void pin_acc(float (&d)[TA / 2]) { asm volatile("" : MMA_OUT :: "memory"); }

extern "C" __global__ void __launch_bounds__(256, 1) p12(
    const __grid_constant__ TMap xm, const unsigned char* __restrict__ raw, const u32* __restrict__ escq,
    const float* __restrict__ scale, const int* __restrict__ rowmap, u16* __restrict__ out, const int M,
    const int N) {
    extern __shared__ unsigned char dsm[];
    const u32 base = (smem_u32(dsm) + 1023u) & ~1023u;
    const u32 rfull = base + OFF_BAR, rempty = rfull + 8 * NR, xfull = rempty + 8 * NR, xempty = xfull + 8 * NX, cbar = xempty + 8 * NX;
    const u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rk = (int)cluster_rank(), T = blockIdx.x / S, NT = gridDim.x / S;
    const int c_lo = clo(rk), c_hi = clo(rk + 1), ng = (c_hi - c_lo) / KD;  // this rank's chunks and stages
    if (threadIdx.x == 0) {
        for (int i = 0; i < NR; i++) { mbar_init(rfull + 8 * i, 1); mbar_init(rempty + 8 * i, 4); }
        for (int i = 0; i < NX; i++) { mbar_init(xfull + 8 * i, 1); mbar_init(xempty + 8 * i, 4); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#if SA
        mbar_init(cbar, 1);  // rank 0's exchange barrier: one arrival (the expect_tx below), then the pushed bytes
        if (rk == 0) mbar_expect(cbar, (S - 1) * TA * 256);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
    }
    __syncthreads();
#if SA
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");  // init visible; waited before the first push
#endif
    if (warp < 4) {
        // two producer threads (neither ring's refills wait behind the other's releases): thread 0 the 12-bit
        // records (no PDL wait: constant weights), thread 32 the activations (after the producer grid)
        if (threadIdx.x == 0) {
            const unsigned char* rsrc = raw + ((size_t)(c_lo / KD) * NT + T) * RSTG;  // [stage][tile][KD][6144]
            for (int g = 0; g < ng; g++) {
                const int s = g % NR;
                mbar_wait(rempty + 8 * s, ((g / NR) & 1) ^ 1);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbar_expect(rfull + 8 * s, RSTG);
                bulk_g2s(base + OFF_R + s * RSTG, rsrc + (size_t)g * NT * RSTG, RSTG, rfull + 8 * s);
            }
        } else if (threadIdx.x == 32) {
            asm volatile("griddepcontrol.wait;" ::: "memory");
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
            for (int g = 0; g < ng; g++) {
                const int sx = g % NX;
                mbar_wait(xempty + 8 * sx, ((g / NX) & 1) ^ 1);
                mbar_expect(xfull + 8 * sx, XSTG);
#pragma unroll
                for (int u = 0; u < KD; u++)
                    tma2d_g2s(base + OFF_X + sx * XSTG + u * XCH, &xm, (c_lo + g * KD + u) * 64, 0, xfull + 8 * sx);
            }
        }
#if SA
        asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // (the early arrive's phase: every thread takes part)
#else
        if (!NS1) cluster_sync();  // (every thread of the cluster takes part in the hand-off barrier; S == 1: nothing to hand off)
#endif
        return;
    }
    const u32 tid = threadIdx.x - 128, ww = tid >> 5;
    const u32 kc = 0x38383838u;
    const u32 t4 = lane & 3;
    float acc[TA / 2];
    u32 a[2][16 * GRP];  // GRP chunks per register set and per wgmma group; the sets alternate by group
    // the epilogue's per-row constants and output columns now (cold loads at the very end otherwise)
    const int r0 = T * 64 + ww * 16 + (lane >> 2);
    const float s0 = scale[r0], s8 = scale[r0 + 8];
    const int ocol = rowmap[T * 64 + 16 * ((tid & 7) >> 1)] + 8 * (tid & 1);
    u32 eq[NSL];  // this thread's escapes, chunk-sorted: c << 24 | register << 20 | half << 16 | bf16 bits of w'
#pragma unroll
    for (int j = 0; j < NSL; j++) eq[j] = escq[(((size_t)T * S + rk) * 128 + tid) * NSL + j];
    // one group: GRP chunks' planes loaded, decoded into set B and patched, then 4 GRP wgmmas in one commit group,
    // then wait_group 1 (the previous group, which read set B ^ 1, is complete). Commit groups of 16 wgmmas: with 4
    // the consumer ran ~2x slower (per-group latency on the one dependent accumulator chain).
    auto group = [&](auto bc, const int q) {
        constexpr int B = decltype(bc)::value;
        uint4 lo[GRP][2], hi[GRP];
#pragma unroll
        for (int i = 0; i < GRP; i++) {
            const int c = q * GRP + i, g = c / KD, u = c % KD, s = g % NR;
            if (u == 0) mbar_wait(rfull + 8 * s, (g / NR) & 1);
            const u32 rst = base + OFF_R + s * RSTG;
            lo[i][0] = lds128(rst + u * RCH + tid * 16);  // lo halves 2 KB apart: conflict-free 128-bit loads
            lo[i][1] = lds128(rst + u * RCH + 2048 + tid * 16);
            hi[i] = lds128(rst + u * RCH + 4096 + tid * 16);
            if (u == KD - 1) {
                __syncwarp();
                mbar_arrive_if(rempty + 8 * s, lane == 0);
            }
        }
#pragma unroll
        for (int i = 0; i < GRP; i++) {
            const int c = c_lo + q * GRP + i;  // the global chunk (the escape queues hold global chunks)
            u32* const ab = &a[B][16 * i];
            const u32 lw[8] = {lo[i][0].x, lo[i][0].y, lo[i][0].z, lo[i][0].w,
                               lo[i][1].x, lo[i][1].y, lo[i][1].z, lo[i][1].w};
            const u32 hw[4] = {hi[i].x, hi[i].y, hi[i].z, hi[i].w};
#pragma unroll
            for (int st = 0; st < 4; st++)
                dec(lw[2 * st], lw[2 * st + 1], hw[st], kc, ab[4 * st], ab[4 * st + 1], ab[4 * st + 2], ab[4 * st + 3]);
            // escapes: a warp-uniform branch, taken about once per escape, with predicated selects only (shared-memory
            // escape lists walked here put each escape's load latency on the consumer's serial path: +3 us)
            if (__any_sync(0xffffffffu, (eq[0] >> 24) == (u32)c)) {
#pragma unroll
                for (int r = 0; r < ESM; r++) {
                    const bool hit = (eq[0] >> 24) == (u32)c;
                    const u32 qi = (eq[0] >> 20) & 15, sh = ((eq[0] >> 16) & 1) * 16;
                    const u32 keep = ~(0xFFFFu << sh), put = (eq[0] & 0xFFFFu) << sh;
#pragma unroll
                    for (int qq = 0; qq < 16; qq++)
                        ab[qq] = (hit && (u32)qq == qi) ? ((ab[qq] & keep) | put) : ab[qq];
#pragma unroll
                    for (int j = 0; j < NSL - 1; j++) eq[j] = hit ? eq[j + 1] : eq[j];
                    eq[NSL - 1] = hit ? 0xFFFFFFFFu : eq[NSL - 1];
                }
            }
        }
#pragma unroll
        for (int i = 0; i < GRP; i++) {  // x of every stage this group starts (a spin loop between wgmma.fence and the
            const int c = q * GRP + i, g = c / KD;  // wgmmas serializes every wgmma: ptxas C7520)
            if (c % KD == 0) mbar_wait(xfull + 8 * (g % NX), (g / NX) & 1);
        }
        pin_set(a[B]);
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
        for (int i = 0; i < GRP; i++) {
            const int c = q * GRP + i, g = c / KD, u = c % KD;
            const u32 x0 = base + OFF_X + (g % NX) * XSTG + u * XCH;
            const u32* const ab = &a[B][16 * i];
            const u32 dlo = desc_lo(x0);  // uniform descriptors (no R2UR per HGMMA)
#pragma unroll
            for (int st = 0; st < 4; st++)
                mma(acc, ab[4 * st], ab[4 * st + 1], ab[4 * st + 2], ab[4 * st + 3], desc_hi(dlo + 2 * st),
                    (c | st) != 0);
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
        pin_set(a[B ^ 1]);
        // the previous group has completed: release the x stage that ended in it
        const int c0 = q * GRP;
        mbar_arrive_if(xempty + 8 * ((c0 / KD + NX - 1) % NX), lane == 0 && c0 > 0 && c0 % KD == 0);
    };
    for (int q = 0; q < (c_hi - c_lo) / GRP; q += 2) {
        group(IC<0>{}, q);
        group(IC<1>{}, q + 1);
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    pin_acc(acc);
#if SA
    if (rk > 0) {  // push this rank's accumulator into rank 0's buffer slot rk - 1: st.async, complete_tx on rank 0's cbar
        asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // rank 0's cbar is initialised
        u32 rb;
        asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(rb) : "r"(cbar));
#pragma unroll
        for (int i = 0; i < TA / 8; i++) {
            u32 ra;
            asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(ra) : "r"(base + OFF_C + (rk - 1) * TA * 256 + (i * 128 + tid) * 16));
            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                         :: "r"(ra), "f"(acc[4 * i]), "f"(acc[4 * i + 1]), "f"(acc[4 * i + 2]), "f"(acc[4 * i + 3]), "r"(rb) : "memory");
        }
        return;
    }
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    {   // rank 0: all (S - 1) x TA x 256 pushed bytes have landed
        u32 ok;
        do {
            asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }"
                         : "=r"(ok) : "r"(cbar) : "memory");
        } while (!ok);
    }
#else
    if (rk > 0) {  // push this rank's accumulator into rank 0's buffer slot rk - 1 (16-byte DSMEM stores)
#pragma unroll
        for (int i = 0; i < TA / 8; i++) {
            u32 ra;
            asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(ra) : "r"(base + OFF_C + (rk - 1) * TA * 256 + (i * 128 + tid) * 16));
            asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};"
                         :: "r"(ra), "f"(acc[4 * i]), "f"(acc[4 * i + 1]), "f"(acc[4 * i + 2]), "f"(acc[4 * i + 3]) : "memory");
        }
    }
    if (!NS1) cluster_sync();
    if (rk > 0) return;
#endif
#pragma unroll
    for (int r = 1; r < S; r++)  // rank order
#pragma unroll
        for (int i = 0; i < TA / 8; i++) {
            const uint4 v = lds128(base + OFF_C + (r - 1) * TA * 256 + (i * 128 + tid) * 16);
            acc[4 * i] += __uint_as_float(v.x); acc[4 * i + 1] += __uint_as_float(v.y);
            acc[4 * i + 2] += __uint_as_float(v.z); acc[4 * i + 3] += __uint_as_float(v.w);
        }
    // BF16 [token][row] staging (rows 144 B apart), then 16-byte vectors to the rows' output columns
    const u32 ob = base + OFF_O, rl = ww * 16 + (lane >> 2);
#pragma unroll
    for (int i = 0; i < TA / 8; i++) {
        const u32 t0 = 8 * i + 2 * t4;
        sts16(ob + (t0 * 72 + rl) * 2, f2bf(acc[4 * i] * s0));
        sts16(ob + ((t0 + 1) * 72 + rl) * 2, f2bf(acc[4 * i + 1] * s0));
        sts16(ob + (t0 * 72 + rl + 8) * 2, f2bf(acc[4 * i + 2] * s8));
        sts16(ob + ((t0 + 1) * 72 + rl + 8) * 2, f2bf(acc[4 * i + 3] * s8));
    }
    asm volatile("bar.sync 1, 128;" ::: "memory");
#pragma unroll
    for (int q = 0; q < (TA + 15) / 16; q++) {
        const int t = (tid >> 3) + 16 * q;
        if (t < M) {
            const uint4 v = lds128(ob + t * 144 + (tid & 7) * 16);
            *reinterpret_cast<uint4*>(out + (size_t)t * N + ocol) = v;
        }
    }
}
"""

def _p12k_source(ta):
    h = ta // 2
    s = _P12K_SRC.replace("m64nTAk16", f"m64n{ta}k16")
    s = s.replace("{MMA_D}", "{" + ", ".join(f"%{i}" for i in range(h)) + "}")
    s = s.replace("MMA_OUT", ", ".join(f'"+f"(d[{i}])' for i in range(h)))
    for a, b in (("%A0", h), ("%A1", h + 1), ("%A2", h + 2), ("%A3", h + 3), ("%DS", h + 4), ("%SC", h + 5)):
        s = s.replace(a, f"%{b}")
    return s

def _p12k_rank_queues(st, bounds):
    """Per (tile, rank, consumer thread) chunk-sorted escape queues (p12's words), NSL, ESM."""
    q, _, _, esm = _p12_esc_thread_queues(st)
    nt = st["n"] // 64
    qc = (q.cpu().to(torch.int64) & 0xFFFFFFFF).tolist()
    S = len(bounds) - 1
    rk = lambda c: max(r for r in range(S) if bounds[r] <= c)  # noqa: E731
    cells = [[[[e for e in qc[t][i] if e != 0xFFFFFFFF and rk(e >> 24) == r] for i in range(128)] for r in range(S)]
             for t in range(nt)]
    nsl = max(1, max(len(v) for t in cells for r in t for v in r))
    out = torch.full((nt, S, 128, nsl), 0xFFFFFFFF, dtype=torch.int64)
    for t in range(nt):
        for r in range(S):
            for i in range(128):
                for z, e in enumerate(cells[t][r][i]):
                    out[t, r, i, z] = e
    return torch.where(out >= 2 ** 31, out - 2 ** 32, out).to(torch.int32).contiguous().to(st["etab"].device), nsl, esm

def p12k_prepare(mod, st, ta=32, cuts=(64,), kd=4, nr=3, nx=3, grp=4):
    n, k = st["n"], st["k"]
    nkc = k // 64
    bounds = (0,) + tuple(cuts) + (nkc,)
    S = len(bounds) - 1
    assert 1 <= S <= 4 and all(b % kd == 0 and b % (2 * grp) == 0 for b in bounds) and kd % grp == 0
    assert all(bounds[i] < bounds[i + 1] for i in range(S))
    smem = nr * kd * 6144 + nx * kd * ta * 128 + (S - 1) * ta * 256 + ((ta * 144 + 127) // 128) * 128 \
        + 8 * (2 * nr + 2 * nx + 1) + 1024
    assert smem <= 227 * 1024, smem
    key = ("p12rec", kd)
    if key not in st:
        st[key] = _p12_records(st, kd)
    qk = ("p12kq", bounds)
    if qk not in st:
        st[qk] = _p12k_rank_queues(st, bounds)
    escq, nsl, esm = st[qk]
    cl = list(bounds[1:-1]) + [nkc] * (4 - (S - 1))
    opts = [f"-DNKC={nkc}", f"-DKD={kd}", f"-DNR={nr}", f"-DNX={nx}", f"-DTA={ta}", f"-DGRP={grp}", f"-DNSL={nsl}",
            f"-DESM={esm}", f"-DS={S}", f"-DCL1={cl[0]}", f"-DCL2={cl[1]}", f"-DCL3={cl[2]}", f"-DSA={int(P12K_SA and S > 1)}", f"-DNS1={int(P12K_SA and S == 1)}", "-lineinfo"]
    m = mod.compile_module(_p12k_source(ta), "p12k.cu", opts, arch="sm_90a")
    fn = m.function("p12", smem=smem)
    return {"fn": fn, "raw": st[key], "escq": escq, "scale": st["scale"], "rowmap": st["rowmap"], "n": n, "k": k,
            "ta": ta, "smem": smem, "S": S, "regs": fn.num_regs, "local": fn.local_bytes, "log": m.log}

def p12k(mod, x, cs, out=None):
    m, k = x.shape
    n = cs["n"]
    assert k == cs["k"] and m <= cs["ta"] and x.is_contiguous()
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    mod.launch(cs["fn"], (n // 64 * cs["S"],), (256,), cs["smem"],
               [mod.TMap(x, (64, cs["ta"])), mod.ptr(cs["raw"]), mod.ptr(cs["escq"]), mod.ptr(cs["scale"]),
                mod.ptr(cs["rowmap"]), mod.ptr(out), ctypes.c_int(m), ctypes.c_int(n)], pdl=True, cluster=(cs["S"], 1, 1))
    return out

def _p12_rt():
    import types
    g = globals()
    return types.SimpleNamespace(**{k: g[k] for k in ("compile_module", "launch", "TMap", "ptr")})

P12K_BOARD = {('unpooler', 16): {'cuts': []}, ('unpooler', 32): {'cuts': []}, ('pooler', 32): {'cuts': [64]}, ('pooler', 16): {'cuts': [64]}, ('qkv_gate', 32): {'cuts': [48, 88]}, ('qkv_gate', 16): {'cuts': [48, 88]}}  # proj12: (layer, bucket m) -> p12k build ({}: off)

P12K_SA = 1  # proj-stall: p12k exchange as st.async + rank-0 mbarrier instead of the end-of-kernel cluster barrier (S > 1)

_p12_prev_prepare, _p12_prev_kernel_fn = prepare, kernel_fn

def prepare(weights):
    state = _p12_prev_prepare(weights)
    state["p12"] = {}
    sts = {}
    for (layer, mb), cfg in P12K_BOARD.items():
        if layer not in sts:
            sts[layer] = g12w_prepare(state["dense"][layer], verbose=False)
        st = sts[layer]
        if st is None:
            continue
        cs = p12k_prepare(_p12_rt(), st, ta=mb, **cfg)
        p12k(_p12_rt(), torch.zeros((mb, st["k"]), dtype=torch.bfloat16, device=st["raw"].device), cs)
        state["p12"][(layer, mb)] = cs
    for st in sts.values():  # only the re-laid records stay
        if st is not None:
            st.pop("raw", None)
    torch.cuda.synchronize()
    return state

def kernel_fn(data, state):
    cfg = data["config"]
    x = data["x"]
    if x.is_contiguous():
        m = cfg["m"]
        key = (cfg["layer"], 16 if 8 < m <= 16 else 32 if 16 < m <= 32 else 0)
        cs = state["p12"].get(key) if key in P12K_BOARD else None
        if cs is not None:
            return p12k(_p12_rt(), x, cs)
    return _p12_prev_kernel_fn(data, state)

SKM_TABLE = {('qkv_gate', 128): (72, 4, 6, 5)}  # (layer, m) -> (BN, S, NS, EPI)

_SKM_SRC = r"""
typedef unsigned int u32;
typedef unsigned long long u64;
struct __align__(64) TMap { u64 v[16]; };
#define BK 64
#ifndef WPK
#define WPK 0   // 1: W prepacked [N / BN][K / 64][BN][64] with the 128-byte swizzle applied, one bulk copy per stage
#endif
#ifndef LA
#define LA 0
#endif
#ifndef OWNX
#define OWNX 0  // EPI 14: extra K blocks for the owner
#endif
#ifndef FOLD0
#define FOLD0 0 // EPI 14: the owner checks its mailbox from this K block on
#endif
#ifndef CU
#define CU 0    // compact epilogue code (loops not unrolled): cold-L2 instruction fetch
#endif
#ifndef RQ
#define RQ 1    // EPI 8: threads issuing the bulk reduce (each a 1 / RQ slice)
#endif
#ifndef DBG
#define DBG 0   // 1: CTA (0, 0) stamps %globaltimer at each issue (producer) and full wait (consumer) into P as u64
#endif
#ifndef V
#define V 0     // diagnostics: 1 consumers skip the wgmmas, 2 + the producer loads W only; EPI 10: 3 no pushes, 4 no stores
#endif
#define MB (M_ / 128)                         // m64 blocks per consumer warpgroup
#define XST (M_ * BK * 2)                     // x bytes per stage
#define WST (BN * BK * 2)                     // W bytes per stage
#ifndef KPS
#define KPS 1   // 64-K blocks per ring stage (one W bulk copy, KPS x TMA boxes)
#endif
#ifndef CSP
#define CSP 1   // EPI 5: counter spacing in ints (32 = one 128-byte line per tile)
#endif
#ifndef RL
#define RL 0    // 1: release each ring slot right after its own wgmmas (wait_group 0), not one stage later
#endif
#ifndef UD
#define UD 0    // 1: wgmma descriptors warp-uniform (low word shfl'd from lane 0, constant high word)
#endif
#define STG (((KPS * (XST + WST)) + 1023) / 1024 * 1024)
#ifndef RING
#define RING (NS * STG)
#endif
#define OFF_BAR RING
#define QCH (MB * BN / 8)                     // fragment chunks (float4 per consumer thread) of the tile
#define SLICE (QCH / S_ * 4096)               // EPI 10: bytes of one owner's slice
#define OFF_RCV (OFF_BAR + 1024)              // EPI 10: (S - 1) received slices

__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(u32 b, u32 c) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(c) : "memory"); }
__device__ __forceinline__ void mbar_expect(u32 b, u32 tx) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(tx) : "memory"); }
__device__ __forceinline__ void mbar_wait_acq_cluster(u32 b, u32 ph) {
    u32 ok;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                     : "=r"(ok) : "r"(b), "r"(ph) : "memory");
    } while (!ok);
}
__device__ __forceinline__ void mbar_wait(u32 b, u32 ph) {
    u32 ok;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                     : "=r"(ok) : "r"(b), "r"(ph) : "memory");
    } while (!ok);
}
// arrive on the barrier at the same offset in CTA `rank` of the cluster, predicated (no branch in the wgmma pipeline)
__device__ __forceinline__ void mbar_arrive_cl_if(u32 b, u32 rank, u32 pred) {
#if CL > 1
    asm volatile("{ .reg .pred p; .reg .b32 r; setp.ne.u32 p, %2, 0; mapa.shared::cluster.u32 r, %0, %1;\n"
                 "@p mbarrier.arrive.shared::cluster.b64 _, [r]; }"
                 :: "r"(b), "r"(rank), "r"(pred) : "memory");
#else
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %1, 0; @p mbarrier.arrive.shared::cta.b64 _, [%0]; }"
                 :: "r"(b), "r"(pred) : "memory");
#endif
}
__device__ __forceinline__ void tma2d(u32 dst, const TMap* m, int c0, int c1, u32 bar, u64 pol) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
                 " [%0], [%1, {%2, %3}], [%4], %5;"
                 :: "r"(dst), "l"(m), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory"); }
__device__ __forceinline__ void tma2d_mc(u32 dst, const TMap* m, int c0, int c1, u32 bar, unsigned short mask, u64 pol) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster"
                 ".L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5, %6;"
                 :: "r"(dst), "l"(m), "r"(c0), "r"(c1), "r"(bar), "h"(mask), "l"(pol) : "memory"); }
__device__ __forceinline__ void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar, u64 pol) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory"); }
__device__ __forceinline__ float4 ldpoll(const float4* p) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
    return v; }
__device__ __forceinline__ bool is_sent(float4 v) {
    return (__float_as_uint(v.x) == 0xffffffffu) | (__float_as_uint(v.y) == 0xffffffffu) |
           (__float_as_uint(v.z) == 0xffffffffu) | (__float_as_uint(v.w) == 0xffffffffu); }
__device__ __forceinline__ void stsent(float4* p) {
    asm volatile("st.global.cg.v4.u32 [%0], {%1, %1, %1, %1};" :: "l"(p), "r"(0xffffffffu) : "memory"); }
__device__ __forceinline__ u64 gtimer() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define STAMP(k) do { if (DBG == 2 && threadIdx.x == 128) ((u64*)cnt)[2048 + (blockIdx.y * gridDim.x + blockIdx.x) * 4 + (k)] = gtimer(); } while (0)
__device__ __forceinline__ u64 desc_sw128(u32 saddr) {
#if UD
    u32 lo = ((saddr & 0x3FFFF) >> 4) | (1u << 16);
    lo = __shfl_sync(0xffffffffu, lo, 0);
    return ((u64)0x40000040u << 32) | lo;
#else
    return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)64 << 32) | ((u64)1 << 62);
#endif
}
__device__ __forceinline__ u32 cluster_rank() { u32 r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ void cluster_sync() {
    asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
#define WG_FENCE() asm volatile("wgmma.fence.sync.aligned;" ::: "memory")
#define WG_COMMIT() asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory")
#define WG_WAIT(n) asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(n) : "memory")
WGMMA_MACRO

#if EPI == 14
// add the published partials of the feeders in mask (fragment order: chunk q = b (BN / 8) + j of consumer thread ct at
// P4[((f - 1) NT + nt) QCH + q) 256 + ct]) into the accumulators, in feeder order, 8 chunks in flight
__device__ __forceinline__ void fold(float (&d)[MB][BN / 2], const float* P, int nt, u32 mask, int NT, int ct) {
    constexpr int Q = MB * BN / 8;
    const float4* P4 = (const float4*)P;
#pragma unroll 1
    for (int f = 1; f < 32; f++) {
        if (!(mask & (1u << f))) continue;
        const float4* src = P4 + (size_t)((f - 1) * NT + nt) * Q * 256 + ct;
#pragma unroll
        for (int q0 = 0; q0 < Q; q0 += 8) {
            float4 v[8];
#pragma unroll
            for (int g = 0; g < 8; g++) if (q0 + g < Q) v[g] = __ldcg(src + (q0 + g) * 256);
#pragma unroll
            for (int g = 0; g < 8; g++) {
                const int q = q0 + g;
                if (q < Q) {
                    const int b = q / (BN / 8), j = q % (BN / 8);
                    d[b][4 * j] += v[g].x; d[b][4 * j + 1] += v[g].y; d[b][4 * j + 2] += v[g].z; d[b][4 * j + 3] += v[g].w;
                }
            }
        }
    }
}
#endif

extern "C" __global__ void __launch_bounds__(384, 1) skm(const __grid_constant__ TMap xm, const __grid_constant__ TMap wm,
        const unsigned char* __restrict__ wp, float* __restrict__ P, unsigned short* __restrict__ out, int* __restrict__ cnt, int N, int K) {
    extern __shared__ __align__(1024) unsigned char smraw[];
    const u32 base = (smem_u32(smraw) + 1023) & ~1023u;
    const u32 FULL = base + OFF_BAR, EMPTY = FULL + 8 * NS;
    const int wg = __shfl_sync(0xffffffffu, threadIdx.x >> 7, 0), tid = threadIdx.x & 127;
    const int nt = blockIdx.x, sp = blockIdx.y;
#if EPI == 14
    // owner (sp 0) takes nkb / S + OWNX blocks, the S - 1 feeders split the rest evenly
    const int nkb = K / BK, L0 = (S_ == 1) ? nkb : nkb / S_ + OWNX, RR = nkb - L0;
    const int kb0 = sp == 0 ? 0 : L0 + (sp - 1) * RR / (S_ > 1 ? S_ - 1 : 1);
    const int kb1 = sp == 0 ? L0 : L0 + sp * RR / (S_ > 1 ? S_ - 1 : 1), nk = kb1 - kb0;
    const u32 MBOX = FULL + 16 * NS + 16;  // owner: bitmask of feeders whose partial is published
#else
    const int nkb = K / BK, ng = nkb / KPS, kb0 = (sp * ng / S_) * KPS, kb1 = ((sp + 1) * ng / S_) * KPS, nk = (kb1 - kb0) / KPS;
#endif
#if CL > 1 || EPI == 7 || EPI == 10 || EPI == 11
    const u32 crank = cluster_rank();
#else
    const u32 crank = 0;
#endif
    if (threadIdx.x == 0) {
        for (int s = 0; s < NS; s++) { mbar_init(FULL + 8 * s, 1); mbar_init(EMPTY + 8 * s, 8 * CL); }
        mbar_init(FULL + 16 * NS, EPI == 11 ? 8 * (S_ - 1) : 1);  // EPI 10 / 11's receive barrier
#if EPI == 14
        asm volatile("st.shared.u32 [%0], 0;" :: "r"(MBOX) : "memory");
#endif
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    STAMP(0);
#if CL > 1 || EPI == 7 || EPI == 10 || EPI == 11
    cluster_sync();
#endif
    if (wg == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
#if EPI == 14
        if (tid == 32 && sp == 0 && S_ > 1) {
            // the owner's poller: its generation from the per-tile call counter, then each feeder's flag
            int g;
            asm volatile("atom.add.relaxed.gpu.global.s32 %0, [%1], 1;" : "=r"(g) : "l"(cnt + nt) : "memory");
            u32 seen = 0;
            const u32 all = ((1u << S_) - 1) & ~1u;
            while (seen != all) {
#pragma unroll 1
                for (int f = 1; f < S_; f++) {
                    if (seen & (1u << f)) continue;
                    int v;
                    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(cnt + 1024 + nt * 16 + f) : "memory");
                    if (v > g) {
                        seen |= 1u << f;
                        asm volatile("st.release.cta.shared.u32 [%0], %1;" :: "r"(MBOX), "r"(seen) : "memory");
                    }
                }
                if (seen != all) __nanosleep(64);
            }
        }
#endif
        if (tid == 0) {
            u64 pw, px;
            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
            asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
            for (int i = 0; i < nk; i++) {
                const int s = i % NS;
                if (i >= NS) mbar_wait(EMPTY + 8 * s, ((i / NS) - 1) & 1);
                const int kb = kb0 + i * KPS;
                const u32 st = base + s * STG;
                if (DBG && blockIdx.x == 0 && blockIdx.y == 0) ((u64*)P)[1024 + i] = gtimer();
                mbar_expect(FULL + 8 * s, KPS * ((V == 2 ? 0 : XST) + WST));
#if WPK
                bulk_g2s(st + KPS * XST, wp + ((size_t)nt * nkb + kb) * WST, KPS * WST, FULL + 8 * s, pw);
#else
                for (int j = 0; j < KPS; j++) tma2d(st + KPS * XST + j * WST, &wm, (kb + j) * BK, nt * BN, FULL + 8 * s, pw);
#endif
                if (V == 2) continue;
                for (int j = 0; j < KPS; j++) {
#if CL > 1
                    tma2d_mc(st + j * XST + crank * (XST / CL), &xm, (kb + j) * BK, crank * (M_ / CL), FULL + 8 * s, (unsigned short)((1 << CL) - 1), px);
#else
                    tma2d(st + j * XST, &xm, (kb + j) * BK, 0, FULL + 8 * s, px);
#endif
                }
            }
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
        const int c = wg - 1, lane = threadIdx.x & 31, warp = tid >> 5;
        float d[MB][BN / 2];
#pragma unroll
        for (int b = 0; b < MB; b++)
#pragma unroll
            for (int j = 0; j < BN / 2; j++) d[b][j] = 0.f;
#if EPI == 14
        u32 folded = 0;
#endif
        for (int i = 0; i < nk; i++) {
            const int s = i % NS;
            mbar_wait(FULL + 8 * s, (i / NS) & 1);
            if (DBG && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 128) ((u64*)P)[i] = gtimer();
            const u32 st = base + s * STG;
            WG_FENCE();
#pragma unroll
            for (int k = 0; k < ((V == 1 || V == 2) ? 0 : 4 * KPS); k++) {
                const u64 db = desc_sw128(st + KPS * XST + (k / 4) * WST) + 2 * (k % 4);
#pragma unroll
                for (int b = 0; b < MB; b++) {
                    const u64 da = desc_sw128(st + (k / 4) * XST + (c * MB + b) * 64 * 128) + 2 * (k % 4);
                    WG_SS(d[b], da, db);
                }
            }
            WG_COMMIT();
#if RL
            WG_WAIT(0);
#pragma unroll
            for (int r = 0; r < CL; r++) mbar_arrive_cl_if(EMPTY + 8 * s, r, lane == 0);
#else
            WG_WAIT(1);
            {
                const u32 ps = EMPTY + 8 * ((i + NS - 1) % NS);
#pragma unroll
                for (int r = 0; r < CL; r++) mbar_arrive_cl_if(ps, r, (lane == 0) & (i > 0));
            }
#endif
#if EPI == 14
            if (sp == 0 && S_ > 1 && i >= FOLD0) {
                u32 rdy = 0;
                if (lane == 0) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(rdy) : "r"(MBOX) : "memory");
                rdy = __shfl_sync(0xffffffffu, rdy, 0) & ~folded;
                if (rdy) {
                    WG_WAIT(0);
                    fold(d, P, nt, rdy, gridDim.x, tid + 128 * c);
                    folded |= rdy;
                }
            }
#endif
        }
        WG_WAIT(0);
#if EPI == 14
        STAMP(1);
        if (sp == 0 && S_ > 1) {
            const u32 all = ((1u << S_) - 1) & ~1u;
            while (folded != all) {
                u32 rdy = 0;
                if (lane == 0) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(rdy) : "r"(MBOX) : "memory");
                rdy = __shfl_sync(0xffffffffu, rdy, 0) & ~folded;
                if (rdy) { fold(d, P, nt, rdy, gridDim.x, tid + 128 * c); folded |= rdy; }
            }
        }
        STAMP(2);
#else
        STAMP(1);
#endif
        // (the last stage's slot is never refilled: no release needed)
        const int row0 = c * (M_ / 2) + warp * 16 + (lane >> 2), col0 = nt * BN + 2 * (lane & 3);
#if EPI == 0
        float t = 0.f;
#pragma unroll
        for (int b = 0; b < MB; b++)
#pragma unroll
            for (int j = 0; j < BN / 2; j++) t += d[b][j];
        if (t == 1234.5f) P[threadIdx.x] = t;
#elif EPI == 3 || EPI == 4
        // EPI 3: FP32 partials P[sp] to L2 (deterministic, split-order sums); EPI 4: red.add.v2 into the zeroed FP32
        // scratch P[0] (re-zeroed by whoever converts). The S CTAs of the n tile then meet on a monotonic counter.
        // LA 0: all wait, CTA sp converts rows [sp M / S, (sp + 1) M / S); LA 1: the last arriver converts the tile.
#pragma unroll
        for (int b = 0; b < MB; b++)
#pragma unroll
            for (int j = 0; j < BN / 8; j++)
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int row = row0 + b * 64 + 8 * h, col = col0 + 8 * j;
                    const float v0 = d[b][4 * j + 2 * h], v1 = d[b][4 * j + 2 * h + 1];
#if EPI == 3
                    __stcg((float2*)(P + ((size_t)sp * M_ + row) * N + col), make_float2(v0, v1));
#else
                    asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" :: "l"(P + (size_t)row * N + col), "f"(v0), "f"(v1) : "memory");
#endif
                }
        asm volatile("bar.sync 1, 256;" ::: "memory");
        __shared__ int s_last;
        if (tid == 0 && c == 0) {
            int old;
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
            asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt + nt) : "memory");
#if LA
            s_last = (old % S_) == S_ - 1;
#else
            const int target = (old / S_ + 1) * S_;
            int v;
            do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(cnt + nt) : "memory"); } while (v < target);
#endif
        }
        asm volatile("bar.sync 1, 256;" ::: "memory");
#if LA
        if (!s_last) return;
        const int r0 = 0, r1 = M_;
#else
        const int r0 = sp * M_ / S_, r1 = (sp + 1) * M_ / S_;
#endif
        const int ct = threadIdx.x - 128;
        for (int e = ct; e < (r1 - r0) * (BN / 4); e += 256) {
            const int row = r0 + e / (BN / 4), col = nt * BN + 4 * (e % (BN / 4));
            float4 a = __ldcg((const float4*)(P + (size_t)row * N + col));
#if EPI == 3
#pragma unroll
            for (int q = 1; q < S_; q++) {
                const float4 v = __ldcg((const float4*)(P + ((size_t)q * M_ + row) * N + col));
                a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
            }
#else
            __stcg((float4*)(P + (size_t)row * N + col), make_float4(0.f, 0.f, 0.f, 0.f));
#endif
            u32 p0, p1;
            asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p0) : "f"(a.x), "f"(a.y));
            asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p1) : "f"(a.z), "f"(a.w));
            *(uint2*)(out + (size_t)row * N + col) = make_uint2(p0, p1);
        }
#elif EPI == 5 || EPI == 6
        // FP32 partials in fragment order: chunk q = (b, j) of consumer thread ct at P[((sp NT + nt) Q + q) 256 + ct]
        // (float4), so every warp store and load is 512 contiguous bytes. EPI 6: the stores only (no reduce).
        const int ct = threadIdx.x - 128, NT = gridDim.x;
        constexpr int Q = MB * BN / 8;
        float4* P4 = (float4*)P;
#pragma unroll
        for (int b = 0; b < MB; b++)
#pragma unroll
            for (int j = 0; j < BN / 8; j++)
                __stcg(P4 + ((size_t)(sp * NT + nt) * Q + b * (BN / 8) + j) * 256 + ct,
                       make_float4(d[b][4 * j], d[b][4 * j + 1], d[b][4 * j + 2], d[b][4 * j + 3]));
#if EPI == 5
        asm volatile("bar.sync 1, 256;" ::: "memory");
        if (ct == 0) {
            int old;
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
            asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt + nt * CSP) : "memory");
            const int target = (old / S_ + 1) * S_;
            int v;
            do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(cnt + nt * CSP) : "memory"); } while (v < target);
        }
        asm volatile("bar.sync 1, 256;" ::: "memory");
        STAMP(2);
        const int q0 = sp * Q / S_, q1 = (sp + 1) * Q / S_;
        constexpr int QM = (Q + S_ - 1) / S_;
        float4 v[QM][S_];
#pragma unroll
        for (int qi = 0; qi < QM; qi++)
#pragma unroll
            for (int z = 0; z < S_; z++)
                v[qi][z] = __ldcg(P4 + ((size_t)(z * NT + nt) * Q + (q0 + qi < q1 ? q0 + qi : q0)) * 256 + ct);
#pragma unroll
        for (int qi = 0; qi < QM; qi++) {
            const int q = q0 + qi;
            if (q >= q1) break;
            float4 a = v[qi][0];
#pragma unroll
            for (int z = 1; z < S_; z++) { a.x += v[qi][z].x; a.y += v[qi][z].y; a.z += v[qi][z].z; a.w += v[qi][z].w; }
            const int bq = q / (BN / 8), jq = q % (BN / 8);
            const int row = row0 + bq * 64, col = col0 + 8 * jq;
            u32 p0, p1;
            asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p0) : "f"(a.x), "f"(a.y));
            asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p1) : "f"(a.z), "f"(a.w));
            *(u32*)(out + (size_t)row * N + col) = p0;
            *(u32*)(out + (size_t)(row + 8) * N + col) = p1;
        }
        STAMP(3);
#endif
#elif EPI == 7
        // cluster (1, S) along K: park the partial in this CTA's ring in fragment order (chunk q of thread ct at
        // base + (q 256 + ct) 16); after the cluster barrier, rank r sums chunks [r Q / S, (r + 1) Q / S) over the
        // cluster's CTAs in rank order (DSMEM) and stores BF16
        {
            const int ct = threadIdx.x - 128;
            asm volatile("bar.sync 1, 256;" ::: "memory");  // the other consumer warpgroup may still read the ring
#pragma unroll
            for (int b = 0; b < MB; b++)
#pragma unroll
                for (int j = 0; j < BN / 8; j++)
                    asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};"
                                 :: "r"(base + ((b * (BN / 8) + j) * 256 + ct) * 16), "f"(d[b][4 * j]), "f"(d[b][4 * j + 1]),
                                    "f"(d[b][4 * j + 2]), "f"(d[b][4 * j + 3]) : "memory");
        }
#elif EPI == 8
        // split-K without waiting: CTAs take a role on arrival (monotonic counter cnt[nt]); the first S - 1 stage their
        // partial in the ring (fragment order: chunk q of thread ct at (q 256 + ct) 16) and TMA-reduce-add it into the
        // zeroed FP32 scratch P (tile nt at [nt][q][ct]), then count completion on cnt2[nt]. The last arriver waits for
        // those S - 1 completions, adds the scratch to its registers, stores BF16 and re-zeros the scratch.
        {
            const int ct = threadIdx.x - 128;
            constexpr int Q = MB * BN / 8;
            int* cnt2 = cnt + 1024;
            __shared__ int s_last, s_gen;
            asm volatile("bar.sync 1, 256;" ::: "memory");  // both warpgroups are done reading the ring
            if (ct == 0) {
                int old;
                asm volatile("atom.add.relaxed.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt + nt) : "memory");
                s_last = (old % S_) == S_ - 1;
                s_gen = old / S_;
            }
            asm volatile("bar.sync 1, 256;" ::: "memory");
            float4* P4 = (float4*)P + (size_t)nt * Q * 256;
            if (!s_last) {
#pragma unroll
                for (int b = 0; b < MB; b++)
#pragma unroll
                    for (int j = 0; j < BN / 8; j++)
                        asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};"
                                     :: "r"(base + ((b * (BN / 8) + j) * 256 + ct) * 16), "f"(d[b][4 * j]), "f"(d[b][4 * j + 1]),
                                        "f"(d[b][4 * j + 2]), "f"(d[b][4 * j + 3]) : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile("bar.sync 1, 256;" ::: "memory");
                if (ct < RQ) {  // RQ threads issue a slice of the bulk reduce each
                    const u32 bytes = Q * 256 * 16 / RQ;
                    asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;"
                                 :: "l"((const char*)P4 + ct * bytes), "r"(base + ct * bytes), "r"(bytes) : "memory");
                    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
                    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
                    asm volatile("fence.proxy.async.global;" ::: "memory");
                    asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(cnt2 + nt) : "memory");
                }
            } else {
                if (ct == 0) {
                    const int target = (s_gen + 1) * (S_ - 1) * RQ;
                    int v;
                    do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(cnt2 + nt) : "memory"); } while (v < target);
                }
                asm volatile("bar.sync 1, 256;" ::: "memory");
                const int c2 = ct >> 7, lane2 = ct & 31, warp2 = (ct & 127) >> 5;
                const int r0 = c2 * (M_ / 2) + warp2 * 16 + (lane2 >> 2), cc0 = nt * BN + 2 * (lane2 & 3);
#pragma unroll
                for (int b = 0; b < MB; b++) {
#pragma unroll
                    for (int j0 = 0; j0 < BN / 8; j0 += 8) {
                        float4 v[8];
#pragma unroll
                        for (int jj = 0; jj < 8; jj++)
                            if (j0 + jj < BN / 8) v[jj] = __ldcg(P4 + (b * (BN / 8) + j0 + jj) * 256 + ct);
#pragma unroll
                        for (int jj = 0; jj < 8; jj++) {
                            const int j = j0 + jj;
                            if (j >= BN / 8) break;
                            __stcg(P4 + (b * (BN / 8) + j) * 256 + ct, make_float4(0.f, 0.f, 0.f, 0.f));
                            const float a0 = d[b][4 * j] + v[jj].x, a1 = d[b][4 * j + 1] + v[jj].y;
                            const float a2 = d[b][4 * j + 2] + v[jj].z, a3 = d[b][4 * j + 3] + v[jj].w;
                            const int row = r0 + b * 64, col = cc0 + 8 * j;
                            u32 p0, p1;
                            asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p0) : "f"(a0), "f"(a1));
                            asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p1) : "f"(a2), "f"(a3));
                            *(u32*)(out + (size_t)row * N + col) = p0;
                            *(u32*)(out + (size_t)(row + 8) * N + col) = p1;
                        }
                    }
                }
            }
            STAMP(3);
        }
#elif EPI == 9
        // last arriver over fragment-order partials: a CTA takes its role on arrival (cnt[nt]); the first S - 1 store
        // their partial to slot (arrival order) and publish it (fence + cnt2), the last adds the S - 1 slots to its
        // registers once cnt2 shows them, and stores BF16. Nobody else waits.
        {
            const int ct = threadIdx.x - 128, NT = gridDim.x;
            constexpr int Q = MB * BN / 8;
            int* cnt2 = cnt + 1024;
            __shared__ int s_slot, s_gen;
            asm volatile("bar.sync 1, 256;" ::: "memory");
            if (ct == 0) {
                int old;
                asm volatile("atom.add.relaxed.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt + nt) : "memory");
                s_slot = old % S_;
                s_gen = old / S_;
            }
            asm volatile("bar.sync 1, 256;" ::: "memory");
            const int slot = s_slot;
            float4* P4 = (float4*)P;
            if (slot < S_ - 1) {
#pragma unroll
                for (int b = 0; b < MB; b++)
#pragma unroll
                    for (int j = 0; j < BN / 8; j++)
                        __stcg(P4 + ((size_t)(slot * NT + nt) * Q + b * (BN / 8) + j) * 256 + ct,
                               make_float4(d[b][4 * j], d[b][4 * j + 1], d[b][4 * j + 2], d[b][4 * j + 3]));
                asm volatile("bar.sync 1, 256;" ::: "memory");
                if (ct == 0) {
                    asm volatile("fence.acq_rel.gpu;" ::: "memory");
                    asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(cnt2 + nt) : "memory");
                }
            } else {
                if (ct == 0) {
                    const int target = (s_gen + 1) * (S_ - 1);
                    int v;
                    do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(cnt2 + nt) : "memory"); } while (v < target);
                }
                asm volatile("bar.sync 1, 256;" ::: "memory");
                const int c2 = ct >> 7, lane2 = ct & 31, warp2 = (ct & 127) >> 5;
                const int r0 = c2 * (M_ / 2) + warp2 * 16 + (lane2 >> 2), cc0 = nt * BN + 2 * (lane2 & 3);
                constexpr int JB = (S_ - 1) * 4 <= 16 ? 4 : 2;  // chunks per batch (all S - 1 slots in flight)
#pragma unroll
                for (int b = 0; b < MB; b++) {
#pragma unroll
                    for (int j0 = 0; j0 < BN / 8; j0 += JB) {
                        float4 v[JB][S_ - 1];
#pragma unroll
                        for (int jj = 0; jj < JB; jj++)
#pragma unroll
                            for (int z = 0; z < S_ - 1; z++)
                                if (j0 + jj < BN / 8)
                                    v[jj][z] = __ldcg(P4 + ((size_t)(z * NT + nt) * Q + b * (BN / 8) + j0 + jj) * 256 + ct);
#pragma unroll
                        for (int jj = 0; jj < JB; jj++) {
                            const int j = j0 + jj;
                            if (j >= BN / 8) break;
                            float a0 = d[b][4 * j], a1 = d[b][4 * j + 1], a2 = d[b][4 * j + 2], a3 = d[b][4 * j + 3];
#pragma unroll
                            for (int z = 0; z < S_ - 1; z++) { a0 += v[jj][z].x; a1 += v[jj][z].y; a2 += v[jj][z].z; a3 += v[jj][z].w; }
                            const int row = r0 + b * 64, col = cc0 + 8 * j;
                            u32 p0, p1;
                            asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p0) : "f"(a0), "f"(a1));
                            asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p1) : "f"(a2), "f"(a3));
                            *(u32*)(out + (size_t)row * N + col) = p0;
                            *(u32*)(out + (size_t)(row + 8) * N + col) = p1;
                        }
                    }
                }
            }
            STAMP(3);
        }
#elif EPI == 10
        // cluster (1, S) along K: park the partial in the ring in fragment order, chunk q = j MB + b of thread ct at
        // base + (q 256 + ct) 16; owner o takes columns j in [o JS, (o + 1) JS) (a contiguous run of chunks): every
        // CTA TMA-pushes each owner's run into the owner's receive buffer (mbarrier complete_tx), the owner sums
        // the S partials in rank order from local SMEM, assembles its BF16 column band in SMEM and stores it with
        // coalesced 16-byte row segments (full sectors)
        {
            constexpr int JS = BN / 8 / S_;
            const int ct = threadIdx.x - 128;
            const u32 RB = FULL + 16 * NS, RCV = base + OFF_RCV, OT = base + QCH * 4096;
            asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll
            for (int b = 0; b < MB; b++)
#pragma unroll
                for (int j = 0; j < BN / 8; j++)
                    asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};"
                                 :: "r"(base + ((j * MB + b) * 256 + ct) * 16), "f"(d[b][4 * j]), "f"(d[b][4 * j + 1]),
                                    "f"(d[b][4 * j + 2]), "f"(d[b][4 * j + 3]) : "memory");
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            asm volatile("bar.sync 1, 256;" ::: "memory");
            if (ct == 0) mbar_expect(RB, V == 3 ? 0 : (S_ - 1) * SLICE);
            if (ct < RQ) {  // RQ threads push a 1 / RQ sub-slice to every owner
                constexpr u32 SUB = SLICE / RQ;
#pragma unroll 1
                for (int o = 0; o < S_; o++) {
                    if (o == (int)crank || V == 3) continue;
                    const u32 slot = crank < (u32)o ? crank : crank - 1;
                    asm volatile("{ .reg .b32 rd, rb; mapa.shared::cluster.u32 rd, %0, %2; mapa.shared::cluster.u32 rb, %1, %2;\n"
                                 "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [rd], [%3], %4, [rb]; }"
                                 :: "r"(RCV + slot * SLICE + ct * SUB), "r"(RB), "r"(o), "r"(base + o * SLICE + ct * SUB), "r"(SUB) : "memory");
                }
            }
            mbar_wait(RB, 0);
            STAMP(2);
            const int c2 = ct >> 7, lane2 = ct & 31, warp2 = (ct & 127) >> 5;
            const int r0 = c2 * (M_ / 2) + warp2 * 16 + (lane2 >> 2);
            const int q0 = crank * (JS * MB);
#if CU
#pragma unroll 1
#else
#pragma unroll
#endif
            for (int qi = 0; qi < JS * MB; qi++) {
                float4 v[S_];
#pragma unroll
                for (int z = 0; z < S_; z++) {
                    const u32 ad = z == (int)crank ? base + ((q0 + qi) * 256 + ct) * 16
                                 : RCV + (z < (int)crank ? z : z - 1) * SLICE + (qi * 256 + ct) * 16;
                    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v[z].x), "=f"(v[z].y), "=f"(v[z].z), "=f"(v[z].w) : "r"(ad));
                }
                float4 a = v[0];
#pragma unroll
                for (int z = 1; z < S_; z++) { a.x += v[z].x; a.y += v[z].y; a.z += v[z].z; a.w += v[z].w; }
                const int jl = qi / MB, bq = qi % MB;
                const int row = r0 + bq * 64, cl = 8 * jl + 2 * (lane2 & 3);
                u32 p0, p1;
                asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p0) : "f"(a.x), "f"(a.y));
                asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p1) : "f"(a.z), "f"(a.w));
                asm volatile("st.shared.u32 [%0], %1;" :: "r"(OT + (row * (8 * JS) + cl) * 2), "r"(p0) : "memory");
                asm volatile("st.shared.u32 [%0], %1;" :: "r"(OT + ((row + 8) * (8 * JS) + cl) * 2), "r"(p1) : "memory");
            }
            asm volatile("bar.sync 1, 256;" ::: "memory");
            const int c0 = nt * BN + crank * 8 * JS;
#if CU
#pragma unroll 1
#else
#pragma unroll 4
#endif
            for (int u = ct; u < M_ * JS; u += 256) {
                const int row = u / JS, cu = u % JS;
                uint4 w;
                asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w)
                             : "r"(OT + (row * (8 * JS) + 8 * cu) * 2));
                if (V != 4) *(uint4*)(out + (size_t)row * N + c0 + 8 * cu) = w;
            }
            STAMP(3);
        }
#elif EPI == 11
        // as EPI 10, but every consumer thread stores its chunks of owner o's columns straight from registers into
        // the owner's receive slot (st.shared::cluster.v4), then each warp arrives (release.cluster) on the owner's
        // barrier (count 8 (S - 1)); own chunks go to the local staging
        {
            constexpr int JS = BN / 8 / S_;
            const int ct = threadIdx.x - 128, lane = threadIdx.x & 31;
            const u32 RB = FULL + 16 * NS, RCV = base + OFF_RCV, OT = base + QCH * 4096;
            asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll
            for (int b = 0; b < MB; b++)
#pragma unroll
                for (int j = 0; j < BN / 8; j++) {
                    const int o = j / JS, qi = (j % JS) * MB + b;
                    if (o == (int)crank) {
                        asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};"
                                     :: "r"(base + ((j * MB + b) * 256 + ct) * 16), "f"(d[b][4 * j]), "f"(d[b][4 * j + 1]),
                                        "f"(d[b][4 * j + 2]), "f"(d[b][4 * j + 3]) : "memory");
                    } else {
                        const u32 slot = crank < (u32)o ? crank : crank - 1;
                        asm volatile("{ .reg .b32 rd; mapa.shared::cluster.u32 rd, %0, %1; st.shared::cluster.v4.f32 [rd], {%2, %3, %4, %5}; }"
                                     :: "r"(RCV + slot * SLICE + (qi * 256 + ct) * 16), "r"(o), "f"(d[b][4 * j]), "f"(d[b][4 * j + 1]),
                                        "f"(d[b][4 * j + 2]), "f"(d[b][4 * j + 3]) : "memory");
                    }
                }
            __syncwarp();
#pragma unroll
            for (int o = 0; o < S_; o++)
                if (o != (int)crank && lane == 0)
                    asm volatile("{ .reg .b32 rb; mapa.shared::cluster.u32 rb, %0, %1; mbarrier.arrive.release.cluster.shared::cluster.b64 _, [rb]; }"
                                 :: "r"(RB), "r"(o) : "memory");
            asm volatile("bar.sync 1, 256;" ::: "memory");  // own staging visible to the other warps
            mbar_wait_acq_cluster(RB, 0);
            STAMP(2);
            const int c2 = ct >> 7, lane2 = ct & 31, warp2 = (ct & 127) >> 5;
            const int r0 = c2 * (M_ / 2) + warp2 * 16 + (lane2 >> 2);
            const int q0 = crank * (JS * MB);
#pragma unroll
            for (int qi = 0; qi < JS * MB; qi++) {
                float4 v[S_];
#pragma unroll
                for (int z = 0; z < S_; z++) {
                    const u32 ad = z == (int)crank ? base + ((q0 + qi) * 256 + ct) * 16
                                 : RCV + (z < (int)crank ? z : z - 1) * SLICE + (qi * 256 + ct) * 16;
                    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v[z].x), "=f"(v[z].y), "=f"(v[z].z), "=f"(v[z].w) : "r"(ad));
                }
                float4 a = v[0];
#pragma unroll
                for (int z = 1; z < S_; z++) { a.x += v[z].x; a.y += v[z].y; a.z += v[z].z; a.w += v[z].w; }
                const int jl = qi / MB, bq = qi % MB;
                const int row = r0 + bq * 64, cl = 8 * jl + 2 * (lane2 & 3);
                u32 p0, p1;
                asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p0) : "f"(a.x), "f"(a.y));
                asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p1) : "f"(a.z), "f"(a.w));
                asm volatile("st.shared.u32 [%0], %1;" :: "r"(OT + (row * (8 * JS) + cl) * 2), "r"(p0) : "memory");
                asm volatile("st.shared.u32 [%0], %1;" :: "r"(OT + ((row + 8) * (8 * JS) + cl) * 2), "r"(p1) : "memory");
            }
            asm volatile("bar.sync 1, 256;" ::: "memory");
            const int c0 = nt * BN + crank * 8 * JS;
#pragma unroll 4
            for (int u = ct; u < M_ * JS; u += 256) {
                const int row = u / JS, cu = u % JS;
                uint4 w;
                asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w)
                             : "r"(OT + (row * (8 * JS) + 8 * cu) * 2));
                *(uint4*)(out + (size_t)row * N + c0 + 8 * cu) = w;
            }
            STAMP(3);
        }
#elif EPI == 12
        // global split-K, column bands: partials in fragment order, chunk q = j MB + b of thread ct at
        // P4[((sp NT + nt) QCH + q) 256 + ct] (512-byte warp stores); the S CTAs of the tile meet on a monotonic counter;
        // CTA sp sums columns j in [sp (BN/8) / S, (sp + 1) (BN/8) / S) over the S partials in split order, assembles the
        // BF16 band in SMEM (the ring is free) and stores full 16-byte row segments
        {
            const int ct = threadIdx.x - 128, NT = gridDim.x;
            float4* P4 = (float4*)P;
#pragma unroll
            for (int b = 0; b < MB; b++)
#pragma unroll
                for (int j = 0; j < BN / 8; j++)
                    __stcg(P4 + ((size_t)(sp * NT + nt) * QCH + j * MB + b) * 256 + ct,
                           make_float4(d[b][4 * j], d[b][4 * j + 1], d[b][4 * j + 2], d[b][4 * j + 3]));
            asm volatile("bar.sync 1, 256;" ::: "memory");
            if (ct == 0 && V != 5) {
                int old;
                asm volatile("fence.acq_rel.gpu;" ::: "memory");
                asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt + nt) : "memory");
                const int target = (old / S_ + 1) * S_;
                int v;
                do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(cnt + nt) : "memory"); } while (v < target);
            }
            asm volatile("bar.sync 1, 256;" ::: "memory");
            STAMP(2);
            const int j0 = sp * (BN / 8) / S_, j1 = (sp + 1) * (BN / 8) / S_, W8 = 8 * (j1 - j0);
            const int c2 = ct >> 7, lane2 = ct & 31, warp2 = (ct & 127) >> 5;
            const int r0 = c2 * (M_ / 2) + warp2 * 16 + (lane2 >> 2);
            const u32 OT = base;
            constexpr int G = (24 / S_) < 1 ? 1 : (24 / S_);  // chunks per batch: G S loads in flight
#pragma unroll 1
            for (int qb = j0 * MB; qb < j1 * MB; qb += G) {
                float4 v[G][S_];
#pragma unroll
                for (int g = 0; g < G; g++)
#pragma unroll
                    for (int z = 0; z < S_; z++)
                        if (qb + g < j1 * MB) v[g][z] = __ldcg(P4 + ((size_t)(z * NT + nt) * QCH + qb + g) * 256 + ct);
#pragma unroll
                for (int g = 0; g < G; g++) {
                    const int q = qb + g;
                    if (q >= j1 * MB) break;
                    float4 a = v[g][0];
#pragma unroll
                    for (int z = 1; z < S_; z++) { a.x += v[g][z].x; a.y += v[g][z].y; a.z += v[g][z].z; a.w += v[g][z].w; }
                    const int jl = q / MB - j0, bq = q % MB;
                    const int row = r0 + bq * 64, cl = 8 * jl + 2 * (lane2 & 3);
                    u32 p0, p1;
                    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p0) : "f"(a.x), "f"(a.y));
                    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p1) : "f"(a.z), "f"(a.w));
                    asm volatile("st.shared.u32 [%0], %1;" :: "r"(OT + (row * W8 + cl) * 2), "r"(p0) : "memory");
                    asm volatile("st.shared.u32 [%0], %1;" :: "r"(OT + ((row + 8) * W8 + cl) * 2), "r"(p1) : "memory");
                }
            }
            asm volatile("bar.sync 1, 256;" ::: "memory");
            const int c0 = nt * BN + 8 * j0, JW = j1 - j0;
#pragma unroll 1
            for (int u = ct; u < M_ * JW; u += 256) {
                const int row = u / JW, cu = u % JW;
                uint4 w;
                asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w)
                             : "r"(OT + (row * W8 + 8 * cu) * 2));
                *(uint4*)(out + (size_t)row * N + c0 + 8 * cu) = w;
            }
            STAMP(3);
        }
#elif EPI == 13
        // EPI 13 = EPI 12 without the fence / counter: the scratch holds the sentinel 0xffffffff (a NaN no GEMM
        // produces) wherever no partial is pending; the reducer polls its band until no word is the sentinel, sums,
        // and re-arms the sentinel. global split-K, column bands: partials in fragment order, chunk q = j MB + b of thread ct at
        // P4[((sp NT + nt) QCH + q) 256 + ct] (512-byte warp stores); the S CTAs of the tile meet on a monotonic counter;
        // CTA sp sums columns j in [sp (BN/8) / S, (sp + 1) (BN/8) / S) over the S partials in split order, assembles the
        // BF16 band in SMEM (the ring is free) and stores full 16-byte row segments
        {
            const int ct = threadIdx.x - 128, NT = gridDim.x;
            float4* P4 = (float4*)P;
#pragma unroll
            for (int b = 0; b < MB; b++)
#pragma unroll
                for (int j = 0; j < BN / 8; j++)
                    __stcg(P4 + ((size_t)(sp * NT + nt) * QCH + j * MB + b) * 256 + ct,
                           make_float4(d[b][4 * j], d[b][4 * j + 1], d[b][4 * j + 2], d[b][4 * j + 3]));
            STAMP(2);
            const int j0 = sp * (BN / 8) / S_, j1 = (sp + 1) * (BN / 8) / S_, W8 = 8 * (j1 - j0);
            const int c2 = ct >> 7, lane2 = ct & 31, warp2 = (ct & 127) >> 5;
            const int r0 = c2 * (M_ / 2) + warp2 * 16 + (lane2 >> 2);
            const u32 OT = base;
            constexpr int G = (24 / S_) < 1 ? 1 : (24 / S_);  // chunks per batch: G S loads in flight
#pragma unroll 1
            for (int qb = j0 * MB; qb < j1 * MB; qb += G) {
                float4 v[G][S_];
#pragma unroll
                for (int g = 0; g < G; g++)
#pragma unroll
                    for (int z = 0; z < S_; z++)
                        if (qb + g < j1 * MB) v[g][z] = ldpoll(P4 + ((size_t)(z * NT + nt) * QCH + qb + g) * 256 + ct);
#pragma unroll
                for (int g = 0; g < G; g++)
#pragma unroll
                    for (int z = 0; z < S_; z++)
                        if (qb + g < j1 * MB) {
                            float4* src = P4 + ((size_t)(z * NT + nt) * QCH + qb + g) * 256 + ct;
                            while (is_sent(v[g][z])) v[g][z] = ldpoll(src);
                            stsent(src);
                        }
#pragma unroll
                for (int g = 0; g < G; g++) {
                    const int q = qb + g;
                    if (q >= j1 * MB) break;
                    float4 a = v[g][0];
#pragma unroll
                    for (int z = 1; z < S_; z++) { a.x += v[g][z].x; a.y += v[g][z].y; a.z += v[g][z].z; a.w += v[g][z].w; }
                    const int jl = q / MB - j0, bq = q % MB;
                    const int row = r0 + bq * 64, cl = 8 * jl + 2 * (lane2 & 3);
                    u32 p0, p1;
                    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p0) : "f"(a.x), "f"(a.y));
                    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p1) : "f"(a.z), "f"(a.w));
                    asm volatile("st.shared.u32 [%0], %1;" :: "r"(OT + (row * W8 + cl) * 2), "r"(p0) : "memory");
                    asm volatile("st.shared.u32 [%0], %1;" :: "r"(OT + ((row + 8) * W8 + cl) * 2), "r"(p1) : "memory");
                }
            }
            asm volatile("bar.sync 1, 256;" ::: "memory");
            const int c0 = nt * BN + 8 * j0, JW = j1 - j0;
#pragma unroll 1
            for (int u = ct; u < M_ * JW; u += 256) {
                const int row = u / JW, cu = u % JW;
                uint4 w;
                asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w)
                             : "r"(OT + (row * W8 + 8 * cu) * 2));
                *(uint4*)(out + (size_t)row * N + c0 + 8 * cu) = w;
            }
            STAMP(3);
        }
#elif EPI == 14
        {
            const int ct = threadIdx.x - 128, NT = gridDim.x;
            constexpr int Q = MB * BN / 8;
            if (sp > 0) {
                // feeder: publish the partial (512-byte warp stores), then the flag
                float4* dst = (float4*)P + (size_t)((sp - 1) * NT + nt) * Q * 256 + ct;
#pragma unroll
                for (int b = 0; b < MB; b++)
#pragma unroll
                    for (int j = 0; j < BN / 8; j++)
                        __stcg(dst + (b * (BN / 8) + j) * 256, make_float4(d[b][4 * j], d[b][4 * j + 1], d[b][4 * j + 2], d[b][4 * j + 3]));
                asm volatile("bar.sync 1, 256;" ::: "memory");
                if (ct == 0) {
                    asm volatile("fence.acq_rel.gpu;" ::: "memory");
                    asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(cnt + 1024 + nt * 16 + sp) : "memory");
                }
            } else {
                // owner: the full sum is in the registers; assemble the BF16 tile in the ring and store row segments
                asm volatile("bar.sync 1, 256;" ::: "memory");
                const u32 OT = base;
#pragma unroll
                for (int b = 0; b < MB; b++)
#pragma unroll
                    for (int j = 0; j < BN / 8; j++) {
                        const int row = row0 + b * 64, cl = 8 * j + 2 * (lane & 3);
                        u32 p0, p1;
                        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p0) : "f"(d[b][4 * j]), "f"(d[b][4 * j + 1]));
                        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p1) : "f"(d[b][4 * j + 2]), "f"(d[b][4 * j + 3]));
                        asm volatile("st.shared.u32 [%0], %1;" :: "r"(OT + (row * BN + cl) * 2), "r"(p0) : "memory");
                        asm volatile("st.shared.u32 [%0], %1;" :: "r"(OT + ((row + 8) * BN + cl) * 2), "r"(p1) : "memory");
                    }
                asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll 1
                for (int u = ct; u < M_ * (BN / 8); u += 256) {
                    const int row = u / (BN / 8), cu = u % (BN / 8);
                    uint4 w;
                    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w)
                                 : "r"(OT + (row * BN + 8 * cu) * 2));
                    *(uint4*)(out + (size_t)row * N + nt * BN + 8 * cu) = w;
                }
            }
            STAMP(3);
        }
#elif EPI == 15
        // global split-K through the async proxy: park the partial in the ring in owner-run order (chunk q = j MB + b of
        // thread ct at base + (q 256 + ct) 16; owner o's columns j in [o J / S, (o + 1) J / S) are one contiguous run);
        // one thread bulk-stores every other owner's run to P[nt][o][sender], waits for the writes and counts in on the
        // owner's counter; the owner bulk-loads the S - 1 runs addressed to it into the ring (mbarrier complete_tx), sums
        // the S partials in split order from SMEM, assembles its BF16 column band and stores full 16-byte row segments
        {
            constexpr int J = BN / 8, JMAX = (J + S_ - 1) / S_;
            constexpr u32 SLOT = JMAX * MB * 4096;
            const int ct = threadIdx.x - 128;
            const u32 RB = FULL + 16 * NS, RCV = base + QCH * 4096, OT = RCV + (S_ - 1) * SLOT;
            const int j0 = sp * J / S_, j1 = (sp + 1) * J / S_;
            char* PB = (char*)P;
            asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll
            for (int b = 0; b < MB; b++)
#pragma unroll
                for (int j = 0; j < BN / 8; j++)
                    asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};"
                                 :: "r"(base + ((j * MB + b) * 256 + ct) * 16), "f"(d[b][4 * j]), "f"(d[b][4 * j + 1]),
                                    "f"(d[b][4 * j + 2]), "f"(d[b][4 * j + 3]) : "memory");
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            asm volatile("bar.sync 1, 256;" ::: "memory");
            if (ct == 0) {
#pragma unroll 1
                for (int o = 0; o < S_; o++) {
                    const int a0 = o * J / S_, a1 = (o + 1) * J / S_;
                    if (o == sp || a1 == a0) continue;
                    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                                 :: "l"(PB + (((size_t)nt * S_ + o) * S_ + sp) * SLOT), "r"(base + a0 * MB * 4096),
                                    "r"((a1 - a0) * MB * 4096) : "memory");
                }
                asm volatile("cp.async.bulk.commit_group;" ::: "memory");
                asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
                asm volatile("fence.proxy.async.global;" ::: "memory");
                asm volatile("fence.acq_rel.gpu;" ::: "memory");
#pragma unroll 1
                for (int o = 0; o < S_; o++)
                    if (o != sp) asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;" :: "l"(cnt + nt * S_ + o) : "memory");
                int old, v;
                asm volatile("atom.add.relaxed.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt + nt * S_ + sp) : "memory");
                const int target = (old / S_ + 1) * S_;
                do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(cnt + nt * S_ + sp) : "memory"); } while (v < target);
                asm volatile("fence.proxy.async.global;" ::: "memory");
                if (j1 > j0) {
                    u64 pp;
                    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pp));
                    mbar_expect(RB, (S_ - 1) * (j1 - j0) * MB * 4096);
#pragma unroll 1
                    for (int z = 0; z < S_; z++) {
                        if (z == sp) continue;
                        bulk_g2s(RCV + (z < sp ? z : z - 1) * SLOT, PB + (((size_t)nt * S_ + sp) * S_ + z) * SLOT,
                                 (j1 - j0) * MB * 4096, RB, pp);
                    }
                }
            }
            if (j1 > j0) {
                mbar_wait(RB, 0);
                STAMP(2);
                const int c2 = ct >> 7, lane2 = ct & 31, warp2 = (ct & 127) >> 5;
                const int r0 = c2 * (M_ / 2) + warp2 * 16 + (lane2 >> 2), W8 = 8 * (j1 - j0);
#pragma unroll 1
                for (int qi = 0; qi < (j1 - j0) * MB; qi++) {
                    float4 v[S_];
#pragma unroll
                    for (int z = 0; z < S_; z++) {
                        const u32 ad = z == sp ? base + ((j0 * MB + qi) * 256 + ct) * 16
                                     : RCV + (z < sp ? z : z - 1) * SLOT + (qi * 256 + ct) * 16;
                        asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v[z].x), "=f"(v[z].y), "=f"(v[z].z), "=f"(v[z].w) : "r"(ad));
                    }
                    float4 a = v[0];
#pragma unroll
                    for (int z = 1; z < S_; z++) { a.x += v[z].x; a.y += v[z].y; a.z += v[z].z; a.w += v[z].w; }
                    const int jl = qi / MB, bq = qi % MB;
                    const int row = r0 + bq * 64, cl = 8 * jl + 2 * (lane2 & 3);
                    u32 p0, p1;
                    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p0) : "f"(a.x), "f"(a.y));
                    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p1) : "f"(a.z), "f"(a.w));
                    asm volatile("st.shared.u32 [%0], %1;" :: "r"(OT + (row * W8 + cl) * 2), "r"(p0) : "memory");
                    asm volatile("st.shared.u32 [%0], %1;" :: "r"(OT + ((row + 8) * W8 + cl) * 2), "r"(p1) : "memory");
                }
                asm volatile("bar.sync 1, 256;" ::: "memory");
                const int c0 = nt * BN + 8 * j0, JW = j1 - j0;
#pragma unroll 1
                for (int u = ct; u < M_ * JW; u += 256) {
                    const int row = u / JW, cu = u % JW;
                    uint4 w;
                    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w)
                                 : "r"(OT + (row * W8 + 8 * cu) * 2));
                    *(uint4*)(out + (size_t)row * N + c0 + 8 * cu) = w;
                }
            }
            STAMP(3);
        }
#elif EPI == 16
        // global split-K through the async proxy: park the partial in the ring in owner-run order (chunk q = j MB + b of
        // thread ct at base + (q 256 + ct) 16; owner o's columns j in [o J / S, (o + 1) J / S) are one contiguous run);
        // one thread bulk-stores every other owner's run to P[nt][o][sender], waits for the writes and counts in on the
        // owner's counter; the owner bulk-loads the S - 1 runs addressed to it into the ring (mbarrier complete_tx), sums
        // the S partials in split order from SMEM, assembles its BF16 column band and stores full 16-byte row segments
        {
            constexpr int J = BN / 8, JMAX = (J + S_ - 1) / S_;
            constexpr u32 SLOT = JMAX * MB * 4096;
            const int ct = threadIdx.x - 128;
            const u32 RB = FULL + 16 * NS, RCV = base + QCH * 4096, OT = RCV + (S_ - 1) * SLOT;
            const int j0 = sp * J / S_, j1 = (sp + 1) * J / S_;
            char* PB = (char*)P;
            asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll
            for (int b = 0; b < MB; b++)
#pragma unroll
                for (int j = 0; j < BN / 8; j++) {
                    const int o = (j * S_ + S_ - 1) / J;  // owner of column group j (j in [o J / S, (o + 1) J / S))
                    const int ob = o * J / S_;
                    if (o == sp)
                        asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};"
                                     :: "r"(base + ((j * MB + b) * 256 + ct) * 16), "f"(d[b][4 * j]), "f"(d[b][4 * j + 1]),
                                        "f"(d[b][4 * j + 2]), "f"(d[b][4 * j + 3]) : "memory");
                    else
                        __stcg((float4*)(PB + (((size_t)nt * S_ + o) * S_ + sp) * SLOT) + ((j - ob) * MB + b) * 256 + ct,
                               make_float4(d[b][4 * j], d[b][4 * j + 1], d[b][4 * j + 2], d[b][4 * j + 3]));
                }
            asm volatile("bar.sync 1, 256;" ::: "memory");
            if (ct == 0) {
                asm volatile("fence.acq_rel.gpu;" ::: "memory");
#pragma unroll 1
                for (int o = 0; o < S_; o++)
                    if (o != sp) asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;" :: "l"(cnt + (nt * S_ + o) * 32) : "memory");
                int old, v;
                asm volatile("atom.add.relaxed.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt + (nt * S_ + sp) * 32) : "memory");
                const int target = (old / S_ + 1) * S_;
                do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(cnt + (nt * S_ + sp) * 32) : "memory"); } while (v < target);
                asm volatile("fence.proxy.async.global;" ::: "memory");
                if (j1 > j0) {
                    u64 pp;
                    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pp));
                    mbar_expect(RB, (S_ - 1) * (j1 - j0) * MB * 4096);
#pragma unroll 1
                    for (int z = 0; z < S_; z++) {
                        if (z == sp) continue;
                        bulk_g2s(RCV + (z < sp ? z : z - 1) * SLOT, PB + (((size_t)nt * S_ + sp) * S_ + z) * SLOT,
                                 (j1 - j0) * MB * 4096, RB, pp);
                    }
                }
            }
            if (j1 > j0) {
                mbar_wait(RB, 0);
                STAMP(2);
                const int c2 = ct >> 7, lane2 = ct & 31, warp2 = (ct & 127) >> 5;
                const int r0 = c2 * (M_ / 2) + warp2 * 16 + (lane2 >> 2), W8 = 8 * (j1 - j0);
#pragma unroll 1
                for (int qi = 0; qi < (j1 - j0) * MB; qi++) {
                    float4 v[S_];
#pragma unroll
                    for (int z = 0; z < S_; z++) {
                        const u32 ad = z == sp ? base + ((j0 * MB + qi) * 256 + ct) * 16
                                     : RCV + (z < sp ? z : z - 1) * SLOT + (qi * 256 + ct) * 16;
                        asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v[z].x), "=f"(v[z].y), "=f"(v[z].z), "=f"(v[z].w) : "r"(ad));
                    }
                    float4 a = v[0];
#pragma unroll
                    for (int z = 1; z < S_; z++) { a.x += v[z].x; a.y += v[z].y; a.z += v[z].z; a.w += v[z].w; }
                    const int jl = qi / MB, bq = qi % MB;
                    const int row = r0 + bq * 64, cl = 8 * jl + 2 * (lane2 & 3);
                    u32 p0, p1;
                    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p0) : "f"(a.x), "f"(a.y));
                    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p1) : "f"(a.z), "f"(a.w));
                    asm volatile("st.shared.u32 [%0], %1;" :: "r"(OT + (row * W8 + cl) * 2), "r"(p0) : "memory");
                    asm volatile("st.shared.u32 [%0], %1;" :: "r"(OT + ((row + 8) * W8 + cl) * 2), "r"(p1) : "memory");
                }
                asm volatile("bar.sync 1, 256;" ::: "memory");
                const int c0 = nt * BN + 8 * j0, JW = j1 - j0;
#pragma unroll 1
                for (int u = ct; u < M_ * JW; u += 256) {
                    const int row = u / JW, cu = u % JW;
                    uint4 w;
                    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w)
                                 : "r"(OT + (row * W8 + 8 * cu) * 2));
                    *(uint4*)(out + (size_t)row * N + c0 + 8 * cu) = w;
                }
            }
            STAMP(3);
        }
#elif EPI == 1 || EPI == 2
#pragma unroll
        for (int b = 0; b < MB; b++)
#pragma unroll
            for (int j = 0; j < BN / 8; j++)
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int row = row0 + b * 64 + 8 * h, col = col0 + 8 * j;
                    const float v0 = d[b][4 * j + 2 * h], v1 = d[b][4 * j + 2 * h + 1];
#if EPI == 1
                    *(float2*)(P + ((size_t)sp * M_ + row) * N + col) = make_float2(v0, v1);
#else
                    u32 pk;
                    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(pk) : "f"(v0), "f"(v1));
                    *(u32*)(out + (size_t)row * N + col) = pk;
#endif
                }
#endif
    }
#if EPI == 7
    cluster_sync();
    STAMP(2);
    if (wg > 0) {
        constexpr int Q = MB * BN / 8;
        const int ct = threadIdx.x - 128, r = (int)cluster_rank();
        const int c = ct >> 7, lane = ct & 31, warp = (ct & 127) >> 5;
        const int row0 = c * (M_ / 2) + warp * 16 + (lane >> 2), col0 = nt * BN + 2 * (lane & 3);
        const int q0 = r * Q / S_, q1 = (r + 1) * Q / S_;
        constexpr int QM = (Q + S_ - 1) / S_;
        float4 v[QM][S_];
#pragma unroll
        for (int qi = 0; qi < QM; qi++)
#pragma unroll
            for (int z = 0; z < S_; z++) {
                const u32 la = base + ((q0 + qi < q1 ? q0 + qi : q0) * 256 + ct) * 16;
                asm volatile("{ .reg .b32 ra; mapa.shared::cluster.u32 ra, %4, %5; ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [ra]; }"
                    : "=f"(v[qi][z].x), "=f"(v[qi][z].y), "=f"(v[qi][z].z), "=f"(v[qi][z].w) : "r"(la), "r"(z));
            }
#pragma unroll
        for (int qi = 0; qi < QM; qi++) {
            const int q = q0 + qi;
            if (q >= q1) break;
            float4 a = v[qi][0];
#pragma unroll
            for (int z = 1; z < S_; z++) { a.x += v[qi][z].x; a.y += v[qi][z].y; a.z += v[qi][z].z; a.w += v[qi][z].w; }
            const int bq = q / (BN / 8), jq = q % (BN / 8);
            const int row = row0 + bq * 64, col = col0 + 8 * jq;
            u32 p0, p1;
            asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p0) : "f"(a.x), "f"(a.y));
            asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p1) : "f"(a.z), "f"(a.w));
            *(u32*)(out + (size_t)row * N + col) = p0;
            *(u32*)(out + (size_t)(row + 8) * N + col) = p1;
        }
        STAMP(3);
    }
    cluster_sync();
#endif
#if CL > 1 || EPI == 10 || EPI == 11
    cluster_sync();
#endif
}
"""

def wgmma_macro(n):
    nd = n // 2
    dl = ", ".join(f"%{i}" for i in range(nd))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
    return (f'#define WG_SS(d, da, db) asm volatile("{{ .reg .pred p; setp.ne.b32 p, %{nd + 2}, 0; '
            f'wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{dl}}}, %{nd}, %{nd + 1}, p, 1, 1, 0, 0; }}" '
            f': {outs} : "l"(da), "l"(db), "r"(1))\n')

def pack_w(w, bn):
    """[N, K] -> [N / bn][K / 64][bn][64] with the 128-byte swizzle (16-byte chunk j of row r at j ^ (r % 8))."""
    n, k = w.shape
    t = w.view(n // bn, bn, k // 64, 8, 8).permute(0, 2, 1, 3, 4)  # [nt][kb][r][j][e]
    r = torch.arange(bn, device=w.device).view(bn, 1)
    j = torch.arange(8, device=w.device).view(1, 8)
    src = (j ^ (r % 8))  # destination chunk j holds source chunk j ^ (r % 8) (XOR is an involution)
    idx = src.view(1, 1, bn, 8, 1).expand(n // bn, k // 64, bn, 8, 8)
    return torch.gather(t, 3, idx).contiguous()

def stg_bytes(m, bn):
    return (((m * 64 * 2 + bn * 64 * 2)) + 1023) // 1024 * 1024

def _skm_prepare(state):
    out = {}
    for (layer, m), (bn, s, ns, epi) in SKM_TABLE.items():
        w = state["dense"][layer]
        n, k = w.shape
        ring = (ns * stg_bytes(m, bn) + 1023) // 1024 * 1024
        smem = ring + 2048
        opts = ["-DRL=1", "-DUD=1", "-DKPS=1", "-DOWNX=0", "-DFOLD0=0", "-DCU=0", f"-DRING={ring}", "-DRQ=1", "-DLA=0", "-DDBG=0", "-DWPK=1", "-DV=0", f"-DM_={m}",
                f"-DBN={bn}", f"-DNS={ns}", f"-DS_={s}", "-DCL=1", f"-DEPI={epi}"]
        fn = compile_module(_SKM_SRC.replace("WGMMA_MACRO", wgmma_macro(bn)), "skm.cu", opts,
                            arch="sm_90a").function("skm", smem=smem)
        # the S CTAs of a tile spin on each other: run only where the whole grid fits in one wave, else keep the
        # previous path for this key
        nb = ctypes.c_int()
        _ck(_cuda().cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(nb), fn.handle, 384, smem),
            "cuOccupancyMaxActiveBlocksPerMultiprocessor")
        nsm = torch.cuda.get_device_properties(w.device).multi_processor_count
        if nb.value < 1 or (n // bn) * s > nb.value * nsm:
            continue
        wp = pack_w(w, bn)
        out[(layer, m)] = dict(fn=fn, smem=smem, wp=wp, wm=TMap(w, (64, bn)), bn=bn, s=s, n=n, k=k, m=m,
                               p=torch.zeros(max(s, 2) * m * n, dtype=torch.float32, device=w.device),
                               cnt=torch.zeros(4096, dtype=torch.int32, device=w.device), xmaps={})
    return out

def _skm_run(x, st):
    key = (x.data_ptr(), x.shape[0])
    xm = st["xmaps"].get(key)
    if xm is None:
        if len(st["xmaps"]) > 64:
            st["xmaps"].clear()
        xm = st["xmaps"][key] = TMap(x, (64, st["m"]))
    out = torch.empty((st["m"], st["n"]), dtype=torch.bfloat16, device=x.device)
    launch(st["fn"], (st["n"] // st["bn"], st["s"]), (384,), st["smem"],
           [xm, st["wm"], ptr(st["wp"]), ptr(st["p"]), ptr(out), ptr(st["cnt"]), ctypes.c_int(st["n"]),
            ctypes.c_int(st["k"])])
    return out

_skm_prev_prepare, _skm_prev_kernel_fn = prepare, kernel_fn

def prepare(weights):
    state = _skm_prev_prepare(weights)
    state["skm"] = _skm_prepare(state)
    torch.cuda.synchronize()
    return state

def kernel_fn(data, state):
    cfg = data["config"]
    st = state["skm"].get((cfg["layer"], cfg["m"]))
    x = data["x"]
    if st is not None and x.is_contiguous() and x.shape[0] == st["m"]:
        return _skm_run(x, st)
    return _skm_prev_kernel_fn(data, state)

_RTC_SRC = r"""
typedef unsigned int u32;
typedef unsigned short u16;
#define NG 8
#define KS 16
#define GC 32
#define KC 512
#define WBYTES (2 * GC * KC * 2)       // hi + lo rows of one (group, split): 64 KB
#define XOFF WBYTES                    // x [32, 512] bf16 after the weights: 32 KB
#define BAR (XOFF + 32 * KC * 2)

__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(u32 a, u32& r0, u32& r1, u32& r2, u32& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a)); }
__device__ __forceinline__ void mma(float (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%0, %1, %2, %3};" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
// byte address of 16-byte chunk c of row r in a [rows][KC] bf16 tile with the chunk swizzle c ^ (r & 7)
__device__ __forceinline__ u32 swz(u32 base, int r, int c) { return base + r * (KC * 2) + ((c ^ (r & 7)) << 4); }

extern "C" __global__ void __launch_bounds__(128, 1) rtc(const u16* __restrict__ x, const u16* __restrict__ wp,
        float* __restrict__ out, int* __restrict__ cnt, int T) {
    extern __shared__ __align__(1024) unsigned char sm[];
    const u32 base = smem_u32(sm), sw = base, sx = base + XOFF, bar = base + BAR;
    __shared__ int s_gen;
    __shared__ float red[4][2][4][4][32];  // warp, m16 tile, n8 tile, accumulator, lane
    const int g = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    int* zc = cnt + 64 * g;       // zeroings done (one per launch)
    int* gc = cnt + 64 * g + 32;  // arrivals of the other splits (KS - 1 per launch)
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (tid == 0) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(WBYTES) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(sw), "l"(wp + (size_t)(g * KS + s) * (WBYTES / 2)), "r"(WBYTES), "r"(bar) : "memory");
    }
    const int k0 = s * KC;
    for (int i = tid; i < 32 * (KC / 8); i += 128) {
        const int r = i / (KC / 8), c = i % (KC / 8);
        const u32 dst = swz(sx, r, c);
        if (r < T)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(x + (size_t)r * (KS * KC) + k0 + c * 8) : "memory");
        else
            asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" :: "r"(dst), "r"(0) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    if (s == 0) {
        for (int i = tid; i < T * GC; i += 128) out[(size_t)(i / GC) * (NG * GC) + g * GC + i % GC] = 0.f;
        __syncthreads();
        if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(zc) : "memory");
    } else if (tid == 0) {
        int old;
        asm volatile("atom.add.relaxed.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(gc) : "memory");
        s_gen = old / (KS - 1);
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    {
        u32 ok;
        do {
            asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }"
                         : "=r"(ok) : "r"(bar) : "memory");
        } while (!ok);
    }
    __syncthreads();
    float acc[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int b = 0; b < 4; b++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[a][b][e] = 0.f;
    const int nmt = T > 16 ? 2 : 1;
#pragma unroll
    for (int hl = 0; hl < 2; hl++) {
        const u32 wb = sw + hl * (GC * KC * 2);
#pragma unroll 4
        for (int st = 0; st < 8; st++) {
            const int kc = (w * 8 + st) * 2;  // first 16-byte chunk of this k16 step
            u32 b[4][2];
#pragma unroll
            for (int jj = 0; jj < 2; jj++) {
                const int row = jj * 16 + (lane & 7) + (lane >> 4) * 8, ch = kc + ((lane >> 3) & 1);
                ldsm4(swz(wb, row, ch), b[2 * jj][0], b[2 * jj][1], b[2 * jj + 1][0], b[2 * jj + 1][1]);
            }
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                if (mt >= nmt) break;
                u32 a0, a1, a2, a3;
                const int row = mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, ch = kc + (lane >> 4);
                ldsm4(swz(sx, row, ch), a0, a1, a2, a3);
#pragma unroll
                for (int nt = 0; nt < 4; nt++) mma(acc[mt][nt], a0, a1, a2, a3, b[nt][0], b[nt][1]);
            }
        }
    }
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) red[w][mt][nt][e][lane] = acc[mt][nt][e];
    if (s != 0 && tid == 0) {
        int z;
        do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(z) : "l"(zc) : "memory"); } while (z <= s_gen);
    }
    __syncthreads();
    // thread (w, lane) sums tiles (mt, nt) = combos 2w, 2w + 1 over the 4 warps and adds them to the output
#pragma unroll
    for (int q = 0; q < 2; q++) {
        const int combo = 2 * w + q, mt = combo >> 2, nt = combo & 3;
        if (mt >= nmt) continue;
        float v[4];
#pragma unroll
        for (int e = 0; e < 4; e++) v[e] = red[0][mt][nt][e][lane] + red[1][mt][nt][e][lane] + red[2][mt][nt][e][lane] + red[3][mt][nt][e][lane];
        const int r0 = mt * 16 + (lane >> 2), col = g * GC + nt * 8 + 2 * (lane & 3);
        if (r0 < T)
            asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};" :: "l"(out + (size_t)r0 * (NG * GC) + col), "f"(v[0]), "f"(v[1]) : "memory");
        if (r0 + 8 < T)
            asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};" :: "l"(out + (size_t)(r0 + 8) * (NG * GC) + col), "f"(v[2]), "f"(v[3]) : "memory");
    }
}
"""

_RTC_NG, _RTC_KS, _RTC_GC, _RTC_KC = 8, 16, 32, 512

_RTC_SMEM = 2 * _RTC_GC * _RTC_KC * 2 + 32 * _RTC_KC * 2 + 64

RTR_RTC_MAX, RTR_HZ_MAX = 32, 256  # token ranges: rtc for 2..32, router_hz for 33..256

def _rtc_pack(router):
    """FP32 router [256, 8192] -> BF16 hi / lo packed [8 g][16 s][2 hl][32 r][64 chunks][8], chunk c of row r at
    c ^ (r & 7)."""
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    hl = torch.stack([hi, lo])  # [2, 256, 8192]
    t = hl.view(2, _RTC_NG, _RTC_GC, _RTC_KS, _RTC_KC // 8, 8).permute(1, 3, 0, 2, 4, 5)  # [g][s][hl][r][c][e]
    r = torch.arange(_RTC_GC, device=router.device).view(_RTC_GC, 1)
    c = torch.arange(_RTC_KC // 8, device=router.device).view(1, _RTC_KC // 8)
    src = c ^ (r % 8)
    idx = src.view(1, 1, 1, _RTC_GC, _RTC_KC // 8, 1).expand(_RTC_NG, _RTC_KS, 2, _RTC_GC, _RTC_KC // 8, 8)
    return torch.gather(t, 4, idx).contiguous()

@triton.jit
def router_hz_kernel(X, HI, LO, OUT, CNT, T, K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                     BK: tl.constexpr, KS: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    ks = tl.program_id(2)
    tile = pm * (N // BN) + pn
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    mm = rm < T
    optr = OUT + rm[:, None] * N + rn[None, :]
    if ks == 0:
        tl.store(optr, tl.zeros((BM, BN), tl.float32), mask=mm[:, None])
        tl.debug_barrier()
        tl.atomic_add(CNT + 64 * tile, 1, sem="release")
    gen = tl.atomic_add(CNT + 64 * tile + 32, 1, sem="relaxed", mask=ks != 0) // (KS - 1)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(ks * (K // KS), (ks + 1) * (K // KS), BK):
        x = tl.load(X + rm[:, None] * K + (k0 + rk)[None, :], mask=mm[:, None], other=0.0)
        hi = tl.load(HI + (k0 + rk)[:, None] * N + rn[None, :])
        lo = tl.load(LO + (k0 + rk)[:, None] * N + rn[None, :])
        acc = tl.dot(x, hi, acc)
        acc = tl.dot(x, lo, acc)
    if ks != 0:
        z = tl.atomic_add(CNT + 64 * tile, 0, sem="acquire")
        it = 0
        while (z <= gen) & (it < 2000000):  # bounded for experiments: a lost generation shows as an error, not a hang
            z = tl.atomic_add(CNT + 64 * tile, 0, sem="acquire")
            it += 1
    tl.atomic_add(optr, acc, mask=mm[:, None], sem="relaxed")

def _rtr_occupancy_ok(fn, block, smem, grid):
    nb = ctypes.c_int()
    _ck(_cuda().cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(nb), fn.handle, block, smem),
        "cuOccupancyMaxActiveBlocksPerMultiprocessor")
    return nb.value >= 1 and grid <= nb.value * torch.cuda.get_device_properties(0).multi_processor_count

def _rtr_hz_cfg(t):
    return (64, 64, 128, 16, 4, 4) if t <= 128 else (64, 64, 128, 8, 4, 4)

def _rtr_prepare(state):
    router = state["router"]
    # one counter buffer per K-split count: the generation arithmetic (count // (KS - 1)) needs one KS per counter
    rs = {"cnt_hz": {ks: torch.zeros(65536, dtype=torch.int32, device=router.device) for ks in (8, 16)}}
    fn = compile_module(_RTC_SRC, "rtc.cu", [], arch="sm_90a").function("rtc", smem=_RTC_SMEM)
    if _rtr_occupancy_ok(fn, 128, _RTC_SMEM, _RTC_NG * _RTC_KS):
        rs["rtc"] = dict(fn=fn, wp=_rtc_pack(router), cnt=torch.zeros(64 * _RTC_NG, dtype=torch.int32, device=router.device))
    hi = state["router_hi_t"]
    nsm = torch.cuda.get_device_properties(router.device).multi_processor_count
    ok = True
    for t in range(RTR_RTC_MAX + 1, RTR_HZ_MAX + 1):  # every grid of the range fits in one wave (>= 1 CTA per SM)
        bm, bn, bk, ks, nw, ns = _rtr_hz_cfg(t)
        ok &= triton.cdiv(t, bm) * (hi.shape[1] // bn) * ks <= nsm
    rs["hz_ok"] = ok
    for t in (RTR_RTC_MAX + 1, RTR_HZ_MAX):  # compile both configs (Triton JIT) before any graph capture
        _rtr_hz_run(torch.zeros((t, hi.shape[0]), dtype=torch.bfloat16, device=router.device), state, rs)
    return rs

def _rtr_rtc_run(x, rs):
    st = rs["rtc"]
    t = x.shape[0]
    out = torch.empty((t, _RTC_NG * _RTC_GC), dtype=torch.float32, device=x.device)
    launch(st["fn"], (_RTC_NG, _RTC_KS), (128,), _RTC_SMEM, [ptr(x), ptr(st["wp"]), ptr(out), ptr(st["cnt"]), ctypes.c_int(t)])
    return out

def _rtr_hz_run(x, state, rs):
    hi_t, lo_t = state["router_hi_t"], state["router_lo_t"]
    t, k = x.shape
    n = hi_t.shape[1]
    bm, bn, bk, ks, nw, ns = _rtr_hz_cfg(t)
    out = torch.empty((t, n), dtype=torch.float32, device=x.device)
    router_hz_kernel[(triton.cdiv(t, bm), n // bn, ks)](x, hi_t, lo_t, out, rs["cnt_hz"][ks], t, K=k, N=n, BM=bm, BN=bn,
                                                       BK=bk, KS=ks, num_warps=nw, num_stages=ns)
    return out

_rtr_prev_prepare, _rtr_prev_kernel_fn = prepare, kernel_fn

def prepare(weights):
    state = _rtr_prev_prepare(weights)
    state["rtr"] = _rtr_prepare(state)
    torch.cuda.synchronize()
    return state

def kernel_fn(data, state):
    cfg = data["config"]
    x = data["x"]
    if cfg["layer"] == "router" and x.is_contiguous():
        m = x.shape[0]
        rs = state["rtr"]
        if 2 <= m <= RTR_RTC_MAX and "rtc" in rs:
            return _rtr_rtc_run(x, rs)
        if RTR_RTC_MAX < m <= RTR_HZ_MAX and rs.get("hz_ok"):
            return _rtr_hz_run(x, state, rs)
    return _rtr_prev_kernel_fn(data, state)

P12B_G12MT = {('pooler', 1): (16, 32, 512, 4, 4, 4), ('pooler', 16): (16, 32, 512, 8, 4, 2)}  # (layer, m) -> (R, SB, KW, consumer warps, ring stages, x rounds ahead); {}: off

BOARD_G12MT = {**BOARD_G12MT, **P12B_G12MT}

BOARD_G12MT_PREP = tuple(dict.fromkeys(BOARD_G12MT_PREP + tuple(
    (layer, R, SB, KW, 8 if m <= 8 else (16 if m <= 16 else 32), ncw, nst, xpf)
    for (layer, m), (R, SB, KW, ncw, nst, xpf) in P12B_G12MT.items())))

def _rb_safe(fn, what, default=None):
    def inner(*a, **k):
        try:
            return fn(*a, **k)
        except AssertionError as exc:  # the weights do not fit the 12-bit block / smem layout
            print(f"proj-robust: {what} not encoded ({exc!r}); its rows use the plain kernels")
            return default
    return inner

g12_pool8_prepare = _rb_safe(g12_pool8_prepare, "pooler 12-bit rows")

g12_proj_prepare = _rb_safe(g12_proj_prepare, "qkv 12-bit rows")

_g12_pool1_prepare = _rb_safe(_g12_pool1_prepare, "one-token pooler 12-bit rows")

g12mt_state = _rb_safe(g12mt_state, "g12mt state")

g12mt_prepare = _rb_safe(g12mt_prepare, "g12mt kernel")

_rb_g12mt_build = g12mt_build

def g12mt_build(state):
    try:
        _rb_g12mt_build(state)
    except (AssertionError, TypeError, KeyError) as exc:  # a state came back None or a kernel does not fit
        print(f"proj-robust: g12mt states dropped ({exc!r})")
        state["g12"].pop("mt", None)
        state["g12"].pop("umt", None)

_rb_pooler_pe = _pooler_pe

def _pooler_pe(x, state, kp=False):
    """_pooler_pe, except that without the pooler's 12-bit state (and off the TMA path) the plain projection runs."""
    if kp or x.shape[0] in POOL_TMA or state["g12"].get("mt", {}).get(x.shape[0]) is not None:
        return _rb_pooler_pe(x, state, kp)
    return _dense(x, "pooler", state)

_rb_prev_prepare, _rb_prev_kernel_fn = prepare, kernel_fn

def prepare(weights):
    try:
        state = _rb_prev_prepare(weights)
    except Exception as exc:  # noqa: BLE001  any other prepare failure: the plain path for every layer
        print(f"proj-robust: prepare failed ({type(exc).__name__}: {exc}); plain kernels for every layer")
        router = weights["router"]
        state = {"rb_plain": {name: w.contiguous() for name, w in weights.items()}, "router": router.contiguous()}
        torch.cuda.synchronize()
    return state

def kernel_fn(data, state):
    plain = state.get("rb_plain")
    if plain is None:
        return _rb_prev_kernel_fn(data, state)
    layer, n = data["config"]["layer"], data["config"]["n"]
    if layer == "router":  # FP32 weights, FP32 accumulation
        return F.linear(data["x"].float(), plain["router"])
    return torch.mm(data["x"], plain[layer][:n].t())

_W12B_SRC = r"""
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
struct __align__(64) TMap { u64 v[16]; };

#define MT (TOKR >= 16 ? TOKR / 16 : 1)
#define TOKS (16 * MT)
#define NW (NWR * WSK)
#define NC (NW * 32)
#define R (NWR * NT * 8)
#define UPS (WSK * UPW)
#define TU 768
#define WBY (NW * UPW * NT * TU)
#define XBY (UPS * TOKR * 128)
#define SST (((XBY + WBY) + 1023) & ~1023)
#define RP (R + ((40 - (R % 32)) % 32))  // = 8 (mod 32): conflict-free 64-bit partial stores
#define CP (R + 1)                        // corrections [token][CP]: odd stride
#define CSZ ((TOKS * CP + 3) & ~3)  // a correction tile [token][CP]
#define NTHR ((NW + 1 + NESC) * 32)
#define NSTG (NK / (UPS * 64))
#define OFF_BAR (NS * SST)
#define OFF_CORR (OFF_BAR + 16 * NS + 16)
#define NCORR (ESC == 0 ? NESC : 1)  // ESC 0: one private tile per escape warp; ESC 1: one shared tile (atomics)
#define OFF_TAB (OFF_CORR + NCORR * CSZ * 4)
#define OFF_Z (OFF_TAB + PMAX * 8)
#define OFF_DEP (OFF_Z + 128)  // [NW] u32: the release dependency words
#ifndef DBG
#define DBG 0  // ablations (wrong outputs): 1 consumers skip decode + mma, 2 escape warps skip their escapes,
               // 4 consumers skip the x ldmatrix
#endif
#ifndef ESC
#define ESC 0  // escapes: 0 from the ring's x tiles (escape warps in the empty-barrier count), 1 from global x (off the ring)
#endif
#ifndef XSPIN
#define XSPIN 1  // escape warps (ESC 0) spin on the full barriers (1) or wait with a suspend hint (0)
#endif
#define NEMP (NW + (ESC == 0 ? NESC : 0))  // arrivals per empty barrier
#ifndef REL
#define REL 1  // consumer slot release: 1 the stage's own slot, after an STS of an XOR of every register the stage
               // loaded (the store waits for every load, release order puts it before the arrive); 0 the previous
               // stage's slot (one stage of ring depth lost)
#endif
static_assert(NESC >= 1, "w12b: at least one escape warp");
static_assert(REL == 1 || NS >= 3, "w12b: the one-stage-late release needs NS >= 3");
static_assert(NK % (UPS * 64) == 0, "w12b: K must be whole stages");
static_assert(WSK * TOKS * RP * 4 <= NS * SST, "w12b: the partials must fit in the ring");

__device__ __forceinline__ u32 smem_u32(const void* p) {
    u32 r; asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p)); return r; }
__device__ __forceinline__ void mbar_init(u32 b, u32 c) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(c) : "memory"); }
__device__ __forceinline__ void mbar_expect(u32 b, u32 tx) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(tx) : "memory"); }
__device__ __forceinline__ void mbar_arrive(u32 b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void mbar_wait(u32 b, u32 ph) {  // consumers spin
    u32 ok;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                     : "=r"(ok) : "r"(b), "r"(ph) : "memory");
    } while (!ok);
}
__device__ __forceinline__ void mbar_wait_sleep(u32 b, u32 ph) {  // producer / escape warps: suspend hint
    u32 ok;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, 10000000; "
                     "selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(b), "r"(ph) : "memory");
    } while (!ok);
}
__device__ __forceinline__ void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory"); }
__device__ __forceinline__ void tma3d(u32 dst, const TMap* m, int c0, int c1, int c2, u32 bar) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2, %3, %4}], [%5];"
                 :: "r"(dst), "l"(m), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory"); }
__device__ __forceinline__ uint4 lds128(u32 a) {
    uint4 v; asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
    return v; }
__device__ __forceinline__ uint2 lds64(u32 a) {
    uint2 v; asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory"); return v; }
__device__ __forceinline__ void ldsm4(u32 a, u32* r) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory"); }
__device__ __forceinline__ void mma(float* c, const u32* a, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)); }
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) {
    u32 r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
__device__ __forceinline__ void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float(h << 16); }

// 8 weights: lo0 / lo1 = low bytes of values 0-3 / 4-7, nw byte b = code[b] | code[4 + b] << 4 (code = s << 3 | o)
// -> high bytes s << 7 | (base + o); four bf16x2 registers (values 0-1, 2-3, 4-5, 6-7)
__device__ __forceinline__ void dec8(u32 lo0, u32 lo1, u32 nw, u32 base4, u32* b) {
    const u32 ha = ((nw & 0x07070707u) | ((nw << 4) & 0x80808080u)) + base4;
    const u32 hb = (((nw >> 4) & 0x07070707u) | (nw & 0x80808080u)) + base4;
    b[0] = prmt(lo0, ha, 0x5140u); b[1] = prmt(lo0, ha, 0x7362u);
    b[2] = prmt(lo1, hb, 0x5140u); b[3] = prmt(lo1, hb, 0x7362u);
}
// an escape's exact value minus what its slot decodes to (offset clamped to 0 or 7, its own low byte)
__device__ __forceinline__ float esc_delta(u32 bits, u32 bq) {
    const u32 e71 = (bits >> 8) & 0x7Fu;
    const u32 dec = (bits & 0x80FFu) | ((e71 < bq ? bq : bq + 7u) << 8);
    return bf2f(bits & 0xFFFFu) - bf2f(dec);
}

extern "C" __global__ void __launch_bounds__(NTHR, 1) w12b(const __grid_constant__ TMap xmap,
        const unsigned char* __restrict__ ws, const int2* __restrict__ ptab, u16* __restrict__ out, int M, u32 base4,
        const u16* __restrict__ xg) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    const u32 sraw = smem_u32(smem_raw), sb = (sraw + 1023u) & ~1023u;
    unsigned char* gb = smem_raw + (sb - sraw);
    const u32 full0 = sb + OFF_BAR, empty0 = full0 + 8 * NS, pbar = empty0 + 8 * NS, cbar = pbar + 8;
    float* corr = (float*)(gb + OFF_CORR);
    const int2* tab = (const int2*)(gb + OFF_TAB);
    const u32 zrow = sb + OFF_Z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, cta = blockIdx.x;
    const u32 XU = (u32)M * 128u, XBYR = UPS * XU;
    const unsigned char* wsrc = ws + (size_t)cta * WBY;
    const size_t wstride = (size_t)gridDim.x * WBY;  // stage-major: [stage][cta][...]

    if (tid == 0) {  // stage 0 first: the first bytes' latency is the kernel's ramp
        asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
        mbar_init(full0, 1);
        mbar_init(pbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        mbar_expect(full0, XBYR + WBY);
        bulk_g2s(sb + XBY, wsrc, WBY, full0);
        tma3d(sb, &xmap, 0, 0, 0, full0);
        mbar_expect(pbar, PMAX * 8);
        bulk_g2s(sb + OFF_TAB, ptab + (size_t)cta * PMAX, PMAX * 8, pbar);
        mbar_init(empty0, NEMP);
        for (int i = 1; i < NS; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NEMP); }
        mbar_init(cbar, 32 * NESC);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (tid >= 32 && tid < 64) ((u32*)(gb + OFF_Z))[tid - 32] = 0u;
    for (int i = tid; i < NCORR * CSZ; i += NTHR) corr[i] = 0.f;
    __syncthreads();

    if (warp == NW) {  // producer
        if (lane == 0) {
            for (int st = 1; st < NSTG; ++st) {
                const int slot = st % NS;
                if (st >= NS) {
                    mbar_wait_sleep(empty0 + 8 * slot, ((st / NS) - 1) & 1);
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // generic reads before the refill
                }
                const u32 s0 = sb + slot * SST;
                mbar_expect(full0 + 8 * slot, XBYR + WBY);
                bulk_g2s(s0 + XBY, wsrc + (size_t)st * wstride, WBY, full0 + 8 * slot);
                tma3d(s0, &xmap, 0, 0, st * UPS, full0 + 8 * slot);
            }
        }
        return;
    }
#if ESC == 0
    if (warp > NW) {
        // escape warps on the ring: stage st is warp st % NESC's; lane = token, x read from the stage's tile, the
        // corrections added into the CTA's tile (shared atomics); every escape warp hands every stage back
        const int ew = warp - NW - 1;
        mbar_wait_sleep(pbar, 0);
        const int cnt = tab[0].x;
        const u32 bq = base4 & 0xFFu;
        int pe = 1;
        for (int st = 0; st < NSTG; ++st) {
            const int kbeg = st * (UPS * 64), kend = kbeg + UPS * 64, slot = st % NS;
            if (XSPIN) mbar_wait(full0 + 8 * slot, (st / NS) & 1);
            else mbar_wait_sleep(full0 + 8 * slot, (st / NS) & 1);
            if (st % NESC == ew) {
                const unsigned char* xs = gb + slot * SST;
                for (; pe <= cnt; ++pe) {
                    const int2 e = tab[pe];
                    const int kk = e.x & 0xFFFF;
                    if (kk >= kend) break;
                    if (lane < M) {
                        const int kl = kk - kbeg, u = kl >> 6, kc = kl & 63, ln = u * M + lane;
                        const u32 v = *(const u16*)(xs + ln * 128 + ((((kc >> 3) ^ ln) & 7) << 4) + (kc & 7) * 2);
                        corr[ew * CSZ + lane * CP + (e.x >> 16)] += esc_delta((u32)e.y, bq) * bf2f(v);
                    }
                }
            } else {
                while (pe <= cnt && (tab[pe].x & 0xFFFF) < kend) ++pe;
            }
            __syncwarp();
            if (lane == 0) mbar_arrive(empty0 + 8 * slot);
        }
        mbar_arrive(cbar);
        return;
    }
#else
    if (warp > NW) {
        // ESC 1: escape warps off the ring: one lane per escape, x[:, k] read from global (L2: TMA reads it every stage),
        // (w - decoded) * x added to the CTA's correction tile with shared atomics; done long before the stream ends
        const int ew = warp - NW - 1;
        mbar_wait_sleep(pbar, 0);
        const int cnt = tab[0].x;
        const u32 bq = base4 & 0xFFu;
        for (int e = 1 + ew * 32 + lane; e <= cnt; e += NESC * 32) {
            const int2 en = tab[e];
            const int row = en.x >> 16, k = en.x & 0xFFFF;
            const float d = esc_delta((u32)en.y, bq);
            const u16* xc = xg + k;
            float xv[TOKS];  // every token's x first (independent loads in flight), then the atomics
#pragma unroll
            for (int tt = 0; tt < TOKS; ++tt) xv[tt] = tt < M ? bf2f(__ldg(xc + (size_t)tt * NK)) : 0.f;
#pragma unroll
            for (int tt = 0; tt < TOKS; ++tt)
                if (tt < M) atomicAdd(corr + tt * CP + row, d * xv[tt]);
        }
        mbar_arrive(cbar);
        return;
    }
#endif

    // consumers
    const int wr = warp / WSK, wk = warp % WSK, g = lane >> 2, t4 = lane & 3, q = lane >> 3, chi = q >> 1;
    int trow[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) trow[mt] = TOKR >= 16 ? mt * 16 + (lane & 7) + 8 * (q & 1) : (lane & 7);
    float acc[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
    for (int st = 0; st < NSTG; ++st) {
        const int slot = st % NS;
        mbar_wait(full0 + 8 * slot, (st / NS) & 1);
        const u32 s0 = sb + slot * SST;
#if REL == 1
        u32 dep = 0;
#endif
#pragma unroll
        for (int uu = 0; uu < UPW; ++uu) {
            const int ui = wk * UPW + uu;
            const u32 xt = s0 + ui * XU, wb = s0 + XBY + (warp * UPW + uu) * (NT * TU);
            uint4 lw[NT];
            uint2 cw[NT];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                lw[nt] = lds128(wb + nt * TU + lane * 16);
                cw[nt] = lds64(wb + nt * TU + 512 + lane * 8);
            }
            u32 a[4][MT][4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if (DBG & 4) { a[j][mt][0] = a[j][mt][1] = a[j][mt][2] = a[j][mt][3] = lane; continue; }
                    const int ln = ui * M + trow[mt];
                    ldsm4(trow[mt] >= M ? zrow : xt + trow[mt] * 128 + ((((2 * j + chi) ^ ln) & 7) << 4), a[j][mt]);
                }
            if (DBG & 1) {  // keep the loads live, nothing else
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) acc[0][nt][0] += __uint_as_float(lw[nt].x ^ lw[nt].w ^ cw[nt].x ^ cw[nt].y ^ a[0][0][0] ^ a[3][MT - 1][3]);
                continue;
            }
#if REL == 1
            {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) dep ^= lw[nt].x ^ lw[nt].y ^ lw[nt].z ^ lw[nt].w ^ cw[nt].x ^ cw[nt].y;
#pragma unroll
                for (int j = 0; j < 4; ++j)
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) dep ^= a[j][mt][0] ^ a[j][mt][1] ^ a[j][mt][2] ^ a[j][mt][3];
            }
#endif
            u32 b[NT][8];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                dec8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);
                dec8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) mma(acc[mt][nt], a[j][mt], b[nt][2 * j], b[nt][2 * j + 1]);
        }
        // the PREVIOUS stage's slot is released: ptxas may hoist an arrive above this stage's HMMAs (they are not
        // memory ops), so the slot just read can still have ldmatrix / LDS results in flight; stage st - 1's were all
        // consumed before this stage's wait (ring lint R1). The producer keeps NS - 1 stages ahead.
#if REL == 1
        asm volatile("st.shared.u32 [%0], %1;" :: "r"(sb + OFF_DEP + 4 * warp), "r"(dep) : "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
#elif REL == 2  // the stage's own slot, plain arrive (release semantics order the stage's reads before it)
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
#else
        __syncwarp();
        if (lane == 0 && st > 0) mbar_arrive(empty0 + 8 * ((st + NS - 1) % NS));
#endif
    }

    // epilogue: the K-warps' partials meet in the dead ring (escape warps done reading it, every consumer done)
    mbar_wait(cbar, 0);
    named_bar(1, NC);
    float* red = (float*)gb;  // [WSK][TOKS][RP]
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int row = (wr * NT + nt) * 8 + 2 * t4, tok = mt * 16 + g;
            float* r0 = red + (wk * TOKS + tok) * RP + row;
            *(float2*)r0 = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
            *(float2*)(r0 + 8 * RP) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
        }
    named_bar(1, NC);
    for (int idx = tid; idx < (R / 4) * M; idx += NC) {
        const int tt = idx / (R / 4), row = (idx - tt * (R / 4)) * 4;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int c = 0; c < NCORR; ++c) {
            const float* cc = corr + c * CSZ + tt * CP + row;
            v.x += cc[0]; v.y += cc[1]; v.z += cc[2]; v.w += cc[3];
        }
#pragma unroll
        for (int w = 0; w < WSK; ++w) {
            const float4 p = *(const float4*)(red + (w * TOKS + tt) * RP + row);
            v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
        }
        u32 lo, hi;
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(lo) : "f"(v.y), "f"(v.x));
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(hi) : "f"(v.w), "f"(v.z));
        *(uint2*)(out + (size_t)tt * NN + cta * R + row) = make_uint2(lo, hi);
    }
}
"""

def _w12b_encode(w, max_esc_frac=1 / 200):
    """BF16 w [n, k] -> (base, low bytes u8 [n, k], codes [n, k], escape mask [n, k], bits [n, k]) or None."""
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    e71 = (bits >> 8) & 0x7F
    s = bits >> 15
    hist = torch.bincount(e71.reshape(-1), minlength=128).to(torch.int64)
    win = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(torch.argmax(win))
    esc = (e71 < base) | (e71 > base + 7)
    if int(esc.sum()) > max_esc_frac * w.numel():
        return None
    code = (s << 3) | (e71 - base).clamp(0, 7)
    return base, (bits & 0xFF), code, esc, bits

def _w12b_tiles(lo, code, n, k):
    """Low bytes / codes [n, k] -> tile units u8 [n / 8, k / 64, 768] (lane (g, t), value v = 4 j + 2 h + p)."""
    def lane_vals(a):  # [n/8, k/64, 32 lanes, 16 values]
        a = a.view(n // 8, 8, k // 64, 4, 2, 4, 2)  # [rb, g, u, j, h, t, p]
        return a.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)
    lv, cv = lane_vals(lo), lane_vals(code)
    cb = torch.cat([cv[..., 0:4] | (cv[..., 4:8] << 4), cv[..., 8:12] | (cv[..., 12:16] << 4)], -1)  # [.., 32, 8]
    return torch.cat([lv.reshape(n // 8, k // 64, 512), cb.reshape(n // 8, k // 64, 256)], -1).to(torch.uint8)

def _w12b_untiles(t, base, n, k):
    """Tile units -> the BF16 bits every slot decodes to (escape slots: their clamped value), the kernel's dec8."""
    t = t.to(torch.int32)
    lv = t[..., :512].reshape(n // 8, k // 64, 32, 16)
    cb = t[..., 512:].reshape(n // 8, k // 64, 32, 8)
    cv = torch.cat([cb[..., 0:4] & 15, cb[..., 0:4] >> 4, cb[..., 4:8] & 15, cb[..., 4:8] >> 4], -1)
    hi = ((cv >> 3) << 7) | (base + (cv & 7))
    v = (hi << 8) | lv  # [rb, u, lane, v]
    v = v.view(n // 8, k // 64, 8, 4, 4, 2, 2)  # [rb, u, g, t, j, h, p]
    return v.permute(0, 2, 1, 4, 5, 3, 6).reshape(n, k)

def w12b_prepare(rt, w, tokr, nt, nwr, wsk, upw, ns, nesc=None, emode=0, xspin=1, rel=1, cache=None, dbg=0):
    """w12b's stream, escape tables and kernel for BF16 w [n, k] up to tokr tokens, or None (with the reason)."""
    n, k = w.shape
    R = nwr * nt * 8
    ups = wsk * upw
    nesc = 1 if nesc is None else nesc
    if n % R or k % (ups * 64) or k > 65535 or R > 32767:
        return None
    key = (id(w), nt, nwr, wsk, upw)
    if cache is not None and key in cache:
        base, s, tab, nesc_tot = cache[key]
    else:
        enc = _w12b_encode(w)
        if enc is None:
            return None
        base, lo, code, esc, bits = enc
        t = _w12b_tiles(lo, code, n, k)
        if not torch.equal(_w12b_untiles(t, base, n, k)[~esc], bits[~esc]):  # lossless: codes decode exactly
            return None
        # stage-major stream: [stage][cta][warp = wr * WSK + wk][uu][nt][768]
        ncta, nstg = n // R, k // (ups * 64)
        s = t.view(ncta, nwr, nt, nstg, wsk, upw, 768).permute(3, 0, 1, 4, 5, 2, 6).contiguous().view(-1)
        del t, lo, code
        # escape tables: per CTA [pmax] int2, entry 0 = (count, 0), then (row_local << 16 | k, bits) sorted by k
        er, ec = esc.nonzero(as_tuple=True)
        cta = er // R
        order = torch.argsort(cta * k + ec, stable=True)
        er, ec, cta = er[order], ec[order], cta[order]
        cnt = torch.bincount(cta, minlength=ncta)
        pmax = int(cnt.max()) + 1 if er.numel() else 2
        pmax += pmax % 2
        tab = torch.zeros((ncta, pmax, 2), dtype=torch.int32, device=w.device)
        tab[:, 0, 0] = cnt.to(torch.int32)
        if er.numel():
            off = torch.cumsum(cnt, 0) - cnt
            rank = torch.arange(er.numel(), device=w.device) - off[cta]
            tab[cta, 1 + rank, 0] = (((er % R) << 16) | ec).to(torch.int32)
            tab[cta, 1 + rank, 1] = bits[er, ec].to(torch.int32)
        tab = tab.contiguous()
        nesc_tot = int(er.numel())
        if cache is not None:
            cache[key] = (base, s, tab, nesc_tot)
    pmax = tab.shape[1]
    mt = tokr // 16 if tokr >= 16 else 1
    toks, rp, cp = 16 * mt, R + ((40 - R % 32) % 32), R + 1
    sst = (ups * tokr * 128 + (wsk * nwr) * upw * nt * 768 + 1023) // 1024 * 1024
    csz = (toks * cp + 3) // 4 * 4
    smem = 1024 + ns * sst + 16 * ns + 16 + (nesc if emode == 0 else 1) * csz * 4 + pmax * 8 + 128 + 128
    if smem > 227 * 1024 or wsk * toks * rp * 4 > ns * sst:
        return None
    opts = [f"-DTOKR={tokr}", f"-DNT={nt}", f"-DNWR={nwr}", f"-DWSK={wsk}", f"-DUPW={upw}", f"-DNS={ns}",
            f"-DNESC={nesc}", f"-DNK={k}", f"-DNN={n}", f"-DPMAX={pmax}", f"-DDBG={dbg}", f"-DESC={emode}", f"-DXSPIN={xspin}", f"-DREL={rel}"]
    mod = rt.compile_module(_W12B_SRC, "w12b.cu", opts, arch="sm_90a")
    fn = mod.function("w12b", smem=smem)
    return {"fn": fn, "stream": s, "tab": tab, "base4": base * 0x01010101, "n": n, "k": k, "tokr": tokr,
            "ups": ups, "grid": n // R, "nt": (wsk * nwr + 1 + nesc) * 32, "smem": smem, "nesc": nesc_tot,
            "regs": fn.num_regs, "local": fn.local_bytes, "cubin": mod.cubin, "kind": "b",
            "cfg": ("b", tokr, nt, nwr, wsk, upw, ns, nesc, emode, xspin, rel), "xr": tokr, "dbg": dbg}

def w12b_run(rt, x, st, out=None):
    m, k = x.shape
    assert k == st["k"] and 1 <= m <= st["tokr"] and x.is_contiguous() and x.dtype == torch.bfloat16
    if out is None:
        out = torch.empty((m, st["n"]), dtype=torch.bfloat16, device=x.device)
    # x as [K / 64 units][m rows][64]: box (64, m, UPS), 128-byte swizzle
    xmap = rt.TMap(x, (64, m, st["ups"]), swizzle=3, dims=(64, m, k // 64), strides=(k * 2, 128))
    rt.launch(st["fn"], (st["grid"],), (st["nt"],), st["smem"],
              [xmap, rt.ptr(st["stream"]), rt.ptr(st["tab"]), rt.ptr(out), ctypes.c_int(m),
               ctypes.c_uint(st["base4"]), rt.ptr(x)])
    return out

W12B_BOARD = {('qkv_gate', 1): (8, 3, 1, 4, 2, 5, 1, 1, 1, 2), ('qkv_gate', 8): (8, 3, 1, 4, 2, 5, 1, 1, 1, 2), ('qkv_gate', 16): (16, 3, 1, 4, 2, 4, 4, 0, 0, 2), ('qkv_gate', 32): (32, 3, 1, 4, 2, 4, 4, 0, 0, 2), ('o', 1): (8, 4, 1, 4, 1, 4, 1, 1, 1, 2), ('o', 8): (8, 4, 1, 4, 1, 4, 4, 0, 0, 2), ('o', 16): (16, 4, 1, 4, 1, 4, 4, 0, 0, 2), ('o', 32): (32, 2, 2, 2, 2, 3, 3, 0, 0, 2),
              # proj-router: pooler m1/8/16 and unpooler m16 on the same kernel (r12_bench job 6849, same-process: pooler m1 13.17 -> 12.59,
              # m8 13.73 -> 13.09, m16 13.71 -> 13.25, unpooler m16 13.60 -> 13.04); m32 rows lose, kept on p12k
              ('pooler', 1): (8, 2, 1, 4, 1, 4, 1, 1, 1, 2), ('pooler', 8): (8, 2, 1, 4, 2, 3, 1, 1, 1, 2),
              ('pooler', 16): (16, 4, 1, 4, 2, 4, 4, 0, 0, 2), ('unpooler', 16): (16, 4, 1, 4, 1, 4, 4, 0, 0, 2)}  # proj-12bit: (layer, m bucket) -> (tokr, nt, nwr, wsk, upw, ns[, nesc]); {}: off

def _w12b_bucket(m):
    return 1 if m <= 1 else 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else 0

def _w12b_rt():
    import types
    g = globals()
    return types.SimpleNamespace(**{k: g[k] for k in ("compile_module", "launch", "TMap", "ptr")})

_w12b_prev_prepare, _w12b_prev_kernel_fn = prepare, kernel_fn

def prepare(weights):
    state = _w12b_prev_prepare(weights)
    state["w12b"] = {}
    cache = {}
    for (layer, mb), cfg in W12B_BOARD.items():
        try:  # any refusal or failure keeps the base file's path for that row
            w = weights[layer].contiguous()
            st = w12b_prepare(_w12b_rt(), w, *cfg, cache=cache)
            if st is None:
                continue
            # self-test against an FP32 product (the row stays on the base path if it is off)
            x = torch.randn((max(1, min(mb, st["tokr"])), w.shape[1]), device=w.device).to(torch.bfloat16)
            y = w12b_run(_w12b_rt(), x, st).float()
            ref = x.float() @ w.float().t()
            if not bool(torch.isfinite(y).all()) or float((y - ref).norm() / ref.norm()) > 5e-3:
                print(f"w12b: self-test failed for {(layer, mb)}; base path kept")
                continue
            state["w12b"][(layer, mb)] = st
        except Exception as exc:  # noqa: BLE001
            print(f"w12b: {(layer, mb)} not built ({type(exc).__name__}: {exc}); base path kept")
    torch.cuda.synchronize()
    return state

def kernel_fn(data, state):
    cfg = data["config"]
    st = state.get("w12b", {}).get((cfg["layer"], _w12b_bucket(cfg["m"])))
    x = data["x"]
    if st is not None and x.is_contiguous() and cfg["n"] == st["n"]:
        return w12b_run(_w12b_rt(), x, st)
    return _w12b_prev_kernel_fn(data, state)

RTW_KS, RTW_POLL, RTW_MAX = 32, 1, 32

_RTW_SRC = r"""
typedef unsigned int u32;
typedef unsigned long long u64;
struct __align__(64) TMap { u64 v[16]; };
// from the host: KS (K splits), NB (token columns, a multiple of 8), POLL (1: the zero-flag poll overlaps the wgmmas)
#define KC (8192 / KS)
#define NQ (KC / 64)
#define WQ 16384                       // hi + lo rows of one chunk: 2 x 64 rows x 128 B
#define XQ (NB * 128)
#define OFF_X (NQ * WQ)
#define OFF_T (OFF_X + NQ * XQ)          // staged partial [NB][68] FP32 (reuses nothing: own region)
#define OFF_BAR (OFF_T + NB * 68 * 4)
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ u64 desc_sw128(u32 a) {
    return (u64)((a & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)64 << 32) | ((u64)1 << 62); }
WGMMA_MACRO

extern "C" __global__ void __launch_bounds__(128, 1) rtw(const __grid_constant__ TMap xm,
        const unsigned char* __restrict__ wp, float* __restrict__ out, int* __restrict__ cnt, int T) {
    extern __shared__ __align__(1024) unsigned char smraw[];
    const u32 base = (smem_u32(smraw) + 1023) & ~1023u, bar = base + OFF_BAR;
    __shared__ int s_gen;
    const int g = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int* zc = cnt + 64 * g;       // zeroings done (one per launch)
    int* gc = cnt + 64 * g + 32;  // arrivals of the other splits (KS - 1 per launch)
    if (tid == 0) {
        for (int q = 0; q < NQ; q++) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar + 8 * q) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (tid == 0) {  // every chunk issued now, in K order (weights first within a chunk)
        u64 pw, px;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
        const unsigned char* src = wp + ((size_t)g * KS + s) * NQ * WQ;
        for (int q = 0; q < NQ; q++) {
            const u32 b = bar + 8 * q;
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(WQ + XQ) : "memory");
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                         :: "r"(base + q * WQ), "l"(src + (size_t)q * WQ), "r"(WQ), "r"(b), "l"(pw) : "memory");
            asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
                         " [%0], [%1, {%2, %3}], [%4], %5;"
                         :: "r"(base + OFF_X + q * XQ), "l"(&xm), "r"(s * KC + q * 64), "r"(0), "r"(b), "l"(px) : "memory");
        }
    }
    if (s == 0) {  // zero this row group's [T, 64] output block, then release it
        for (int i = tid; i < T * (RG / 4); i += 128)
            *(float4*)(out + (size_t)(i / (RG / 4)) * 256 + g * RG + 4 * (i % (RG / 4))) = make_float4(0.f, 0.f, 0.f, 0.f);
        __syncthreads();
        if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(zc) : "memory");
    } else if (tid == 0) {
        int old;
        asm volatile("atom.add.relaxed.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(gc) : "memory");
        s_gen = old / (KS - 1);
    }
    float d[NB / 2];
#pragma unroll
    for (int j = 0; j < NB / 2; j++) d[j] = 0.f;
#pragma unroll
    for (int q = 0; q < NQ; q++) {
        u32 ok;
        do {
            asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }"
                         : "=r"(ok) : "r"(bar + 8 * q) : "memory");
        } while (!ok);
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        const u64 dh = desc_sw128(base + q * WQ), dl = desc_sw128(base + q * WQ + 8192), dx = desc_sw128(base + OFF_X + q * XQ);
#pragma unroll
        for (int k = 0; k < 4; k++) {
            WG_SS(d, dh + 2 * k, dx + 2 * k);
            WG_SS(d, dl + 2 * k, dx + 2 * k);
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    }
#if POLL
    if (s != 0 && tid == 0) {  // the zeroing was done long ago; its round trip overlaps the tail wgmmas
        int z;
        do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(z) : "l"(zc) : "memory"); } while (z <= s_gen);
    }
#endif
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#if !POLL
    if (s != 0 && tid == 0) {
        int z;
        do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(z) : "l"(zc) : "memory"); } while (z <= s_gen);
    }
#endif
    // accumulator (m64 x nNB): d[4j + e] = row 16 warp + lane / 4 (+ 8 for e >= 2), token 8 j + 2 (lane % 4) + (e & 1);
    // staged token-major [NB][68] so each token's 64 outputs are one contiguous run
    float* tile = (float*)(smraw + (base - smem_u32(smraw)) + OFF_T);
    const int r0 = 16 * warp + (lane >> 2), c0 = 2 * (lane & 3);
#pragma unroll
    for (int j = 0; j < NB / 8; j++) {
        tile[(8 * j + c0) * 68 + r0] = d[4 * j];
        tile[(8 * j + c0 + 1) * 68 + r0] = d[4 * j + 1];
        tile[(8 * j + c0) * 68 + r0 + 8] = d[4 * j + 2];
        tile[(8 * j + c0 + 1) * 68 + r0 + 8] = d[4 * j + 3];
    }
    __syncthreads();
    for (int i = tid; i < T * (RG / 4); i += 128) {
        const int t = i / (RG / 4), c = 4 * (i % (RG / 4));
        const float4 v = *(const float4*)(tile + t * 68 + c);
        asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                     :: "l"(out + (size_t)t * 256 + g * RG + c), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
}
"""

def _rtw_macro(n):
    nd = n // 2
    dl = ", ".join(f"%{i}" for i in range(nd))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
    return (f'#define WG_SS(d, da, db) asm volatile("{{ .reg .pred p; setp.ne.b32 p, %{nd + 2}, 0; '
            f'wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{dl}}}, %{nd}, %{nd + 1}, p, 1, 1, 0, 0; }}" '
            f': {outs} : "l"(da), "l"(db), "r"(1))\n')

def _rtw_pack(router, ks):
    """FP32 router [256, 8192] -> [4 rg][ks][nq][hl][64 rows][64] BF16, 16-byte chunk j of row r at j ^ (r % 8)."""
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    hl = torch.stack([hi, lo])
    t = hl.view(2, 4, 64, 128, 8, 8).permute(1, 3, 0, 2, 4, 5)  # [rg][kb][hl][r][j][e], kb = s nq + q
    r = torch.arange(64, device=router.device).view(64, 1)
    j = torch.arange(8, device=router.device).view(1, 8)
    idx = (j ^ (r % 8)).view(1, 1, 1, 64, 8, 1).expand(4, 128, 2, 64, 8, 8)
    return torch.gather(t, 4, idx).contiguous()

def _rtw_prepare(state):
    router = state["router"]
    ks = RTW_KS
    nq = 8192 // ks // 64
    out = {"wp": _rtw_pack(router.contiguous(), ks), "cnt": torch.zeros(64 * 4, dtype=torch.int32, device=router.device),
           "fn": {}}
    for nb in (8, 16, 24, 32):
        smem = nq * 16384 + nq * nb * 128 + nb * 68 * 4 + 8 * nq + 1024
        fn = compile_module(_RTW_SRC.replace("WGMMA_MACRO", _rtw_macro(nb)), "rtw.cu",
                            [f"-DKS={ks}", f"-DNB={nb}", f"-DPOLL={RTW_POLL}", "-DRG=64"], arch="sm_90a").function("rtw", smem=smem)
        if not _rtr_occupancy_ok(fn, 128, smem, 4 * ks):  # every split's split 0 must be resident: one wave
            return None
        out["fn"][nb] = (fn, smem)
    for nb in (8, 16, 24, 32):  # first launches before any graph capture
        _rtw_run(torch.zeros((nb, 8192), dtype=torch.bfloat16, device=router.device), out)
    return out

def _rtw_run(x, st):
    t = x.shape[0]
    nb = (t + 7) // 8 * 8
    fn, smem = st["fn"][nb]
    out = torch.empty((t, 256), dtype=torch.float32, device=x.device)
    launch(fn, (4, RTW_KS), (128,), smem, [TMap(x, (64, nb)), ptr(st["wp"]), ptr(out), ptr(st["cnt"]), ctypes.c_int(t)])
    return out

_rtw_prev_prepare, _rtw_prev_kernel_fn = prepare, kernel_fn

def prepare(weights):
    state = _rtw_prev_prepare(weights)
    try:
        state["rtw"] = _rtw_prepare(state)
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        print(f"rtw: section disabled ({type(e).__name__}: {str(e)[:200]})")
        state["rtw"] = None
    return state

def kernel_fn(data, state):
    cfg = data["config"]
    x = data["x"]
    st = state.get("rtw")
    if st is not None and cfg["layer"] == "router" and x.is_contiguous() and 2 <= x.shape[0] <= RTW_MAX \
            and x.shape[1] == 8192:
        return _rtw_run(x, st)
    return _rtw_prev_kernel_fn(data, state)

import ctypes

import torch

FFMA_NE = 8  # escape slots per row (C macro NE in the source)

_FFMA_SRC = r"""
typedef unsigned int u32;
typedef unsigned short u16;
#ifndef NS
#define NS 4   // cp.async slots (passes in flight) per thread
#endif
#define KJ (K / 1024)
#define SEG KJ
#define WARPS (NT / 32)
#define RP (WARPS / SEG)
#define RMAXC ((N + G - 1) / G)
#define PASSES ((RMAXC + RP - 1) / RP)
#define NE 8
#define MINB (1024 / NT)   // 1024 resident threads per SM at most: 64 registers
#ifndef HINT
#define HINT 1
#endif
#ifndef CREP
#define CREP 1
#endif
#ifndef DBG
#define DBG 0   // 1: no compute (loads + x only, XOR), 2: no escapes, 3: no x, 4: no x, no compute, no shuffle (stream only)
#endif

__device__ __forceinline__ uint4 ldw(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ u16 f2bf(float f) { u16 h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }

// lo0 / lo1: low bytes of weights 0..3 / 4..7, h: the H word -> BF16 pairs a0 (w0, w1) a1 (w2, w3) a2 (w4, w5) a3 (w6, w7)
#if CREP > 1
#define DECASM asm volatile
#else
#define DECASM asm
#endif
__device__ __forceinline__ void dec(u32 lo0, u32 lo1, u32 h, u32* a) {
  DECASM("{\n.reg .b32 p, q;\n"
      "lop3.b32 p, %6, 0x87878787, 0x38383838, 0xEA;\n"
      "shf.l.wrap.b32 q, %6, %6, 4;\n"
      "lop3.b32 q, q, 0x87878787, 0x38383838, 0xEA;\n"
      "prmt.b32 %0, %4, p, 0x5140;\n"
      "prmt.b32 %1, %4, p, 0x7362;\n"
      "prmt.b32 %2, %5, q, 0x5140;\n"
      "prmt.b32 %3, %5, q, 0x7362;\n}"
      : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(lo0), "r"(lo1), "r"(h));
}
__device__ __forceinline__ float flo(u32 a) { return __uint_as_float(a << 16); }
__device__ __forceinline__ float fhi(u32 a) { return __uint_as_float(a & 0xffff0000u); }

__device__ __forceinline__ void cpa(u32 dst, const void* src) {
#if HINT
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
#else
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
#endif
}
__device__ __forceinline__ void cpa_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int NW_> __device__ __forceinline__ void cpa_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(NW_) : "memory"); }
__device__ __forceinline__ void cpa_wait_n(int n) {  // n is a compile-time constant after unrolling
  if (n >= 7) cpa_wait<7>(); else if (n == 6) cpa_wait<6>(); else if (n == 5) cpa_wait<5>(); else if (n == 4) cpa_wait<4>();
  else if (n == 3) cpa_wait<3>(); else if (n == 2) cpa_wait<2>(); else if (n == 1) cpa_wait<1>(); else cpa_wait<0>();
}
#define NSL (NS < PASSES ? NS : PASSES)
#ifndef MAP
#define MAP 0   // 1: strided row-to-CTA map
#endif
#ifndef XW
#define XW 4   // warps that stage x
#endif
#define XT (XW * 32)
#ifndef STAMP
#define STAMP 0
#endif
#if STAMP
__device__ unsigned long long stamps[1024][36];
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
#endif

__device__ __forceinline__ void pass_compute(const uint4 u0, const uint4 u1, const uint4 u2, const float4* xs4, int xb,
                                             float* part, int rl, int R, int seg, int lane) {
  if (rl >= R) return;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
#if DBG == 1 || DBG == 4
  acc[0] = __uint_as_float(u0.x ^ u0.y ^ u0.z ^ u0.w ^ u1.x ^ u1.y ^ u1.z ^ u1.w ^ u2.x ^ u2.y ^ u2.z ^ u2.w);
#else
  const u32 L[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
  const u32 H[4] = {u2.x, u2.y, u2.z, u2.w};
#pragma unroll
  for (int rep = 0; rep < CREP; rep++) {  // CREP > 1 only for the compute-cost diagnostic (asm volatile decode)
#pragma unroll
  for (int g = 0; g < 4; g++) {
    u32 a[4];
    dec(L[2 * g], L[2 * g + 1], H[g], a);
    const float4 xa = xs4[xb + 32 * (2 * g)], xc = xs4[xb + 32 * (2 * g + 1)];
    acc[0] = fmaf(flo(a[0]), xa.x, acc[0]); acc[1] = fmaf(fhi(a[0]), xa.y, acc[1]);
    acc[2] = fmaf(flo(a[1]), xa.z, acc[2]); acc[3] = fmaf(fhi(a[1]), xa.w, acc[3]);
    acc[0] = fmaf(flo(a[2]), xc.x, acc[0]); acc[1] = fmaf(fhi(a[2]), xc.y, acc[1]);
    acc[2] = fmaf(flo(a[3]), xc.z, acc[2]); acc[3] = fmaf(fhi(a[3]), xc.w, acc[3]);
  }
  }
#endif
  float s = (acc[0] + acc[1]) + (acc[2] + acc[3]);
#if DBG != 4
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
#endif
  if (lane == 0) part[rl * SEG + seg] = s;
}

extern "C" __global__ void __launch_bounds__(NT, MINB) ffma1(
    const uint4* __restrict__ rec, const float* __restrict__ scale, const int4* __restrict__ esc,
    const u16* __restrict__ x, u16* __restrict__ out) {
  extern __shared__ __align__(16) float sm[];
  float* xs = sm;
  float* part = sm + K;
  uint4* ring = (uint4*)(sm + K + ((RMAXC * SEG + 3) & ~3));
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
#if STAMP
  if (tid == 0) stamps[blockIdx.x][0] = gt();
#endif
  const int seg = warp % SEG, rg = warp / SEG;
#if MAP
  // rows c, c + G, c + 2 G, ...: the chip's concurrent streams sit in one moving window of the matrix
  const int R = (N - (int)blockIdx.x + G - 1) / G;
#define GROW(rl) ((int)blockIdx.x + G * (rl))
#else
  const int row0 = (int)(((long long)blockIdx.x * N) / G), row1 = (int)(((long long)(blockIdx.x + 1) * N) / G);
  const int R = row1 - row0;
#define GROW(rl) (row0 + (rl))
#endif
  const u32 rbase = (u32)__cvta_generic_to_shared(ring) + tid * 16;
  // Each thread streams its own 48 B per pass through its private smem slots (cp.async, no registers, no barriers):
  // NSL passes are in flight from the first instruction on; a slot is refilled right after its pass was read.
#define ISSUE(p) {                                                                                \
    int rl_ = (p) * RP + rg;                                                                      \
    if (rl_ < R) {                                                                                \
      const uint4* q_ = rec + ((size_t)GROW(rl_) * KJ + seg) * 96 + lane;                      \
      u32 d_ = rbase + ((p) % NSL) * 3 * NT * 16;                                                 \
      cpa(d_, q_); cpa(d_ + NT * 16, q_ + 32); cpa(d_ + 2 * NT * 16, q_ + 64);                    \
    }                                                                                             \
    cpa_commit(); }
  // x is staged by XT dedicated threads (the last warps) before they issue their own weights: a thread's x conversion
  // would otherwise sit behind its own cp.asyncs in the issue order, throttled by the memory pipe (x ready at ~4 us).
  // Barrier 2: the x threads among themselves; barrier 1: x threads arrive, the others wait.
#if DBG != 3 && DBG != 4
  if (tid >= NT - XT) {
    const int xt = tid - (NT - XT);
    uint4 xv[(K / 8 + XT - 1) / XT];
#pragma unroll
    for (int t = 0; t < (K / 8 + XT - 1) / XT; t++) {
      const int i = (xt + t * XT) * 8;
      if (i < K) xv[t] = *(const uint4*)(x + i);
    }
#pragma unroll
    for (int t = 0; t < (K / 8 + XT - 1) / XT; t++) {
      const int i = (xt + t * XT) * 8;
      if (i < K) {
        const uint4 v = xv[t];
        float4 f0, f1;
        f0.x = __uint_as_float(v.x << 16); f0.y = __uint_as_float(v.x & 0xffff0000u);
        f0.z = __uint_as_float(v.y << 16); f0.w = __uint_as_float(v.y & 0xffff0000u);
        f1.x = __uint_as_float(v.z << 16); f1.y = __uint_as_float(v.z & 0xffff0000u);
        f1.z = __uint_as_float(v.w << 16); f1.w = __uint_as_float(v.w & 0xffff0000u);
        *(float4*)(xs + i) = f0; *(float4*)(xs + i + 4) = f1;
      }
    }
    asm volatile("bar.sync 2, %0;" :: "n"(XT) : "memory");
    asm volatile("bar.arrive 1, %0;" :: "n"(NT) : "memory");
  }
#endif
#pragma unroll
  for (int p = 0; p < NSL; p++) ISSUE(p)
#if DBG != 3 && DBG != 4
  if (tid < NT - XT) asm volatile("bar.sync 1, %0;" :: "n"(NT) : "memory");
#endif
#if STAMP
  if (tid == 0) stamps[blockIdx.x][1] = gt();
#endif
  int4 ev[NE / 2];
  float sc = 0.f;
  const float4* xs4 = (const float4*)xs;
  const int xb = seg * 256 + lane;
#define ESCLOAD(p) if ((p) == (PASSES > 1 ? PASSES - 2 : 0) && tid < R) {                         \
    _Pragma("unroll") for (int i = 0; i < NE / 2; i++) ev[i] = esc[(size_t)GROW(tid) * (NE / 2) + i];  \
    sc = scale[GROW(tid)]; }
#pragma unroll
  for (int p = 0; p < PASSES; p++) {
    ESCLOAD(p)
    cpa_wait_n(NSL - 1 < PASSES - 1 - p ? NSL - 1 : PASSES - 1 - p);
    uint4 u0, u1, u2;
    {
      const uint4* sl = ring + (p % NSL) * 3 * NT + tid;
      u0 = sl[0]; u1 = sl[NT]; u2 = sl[2 * NT];
    }
    if (p + NSL < PASSES) ISSUE(p + NSL)
    pass_compute(u0, u1, u2, xs4, xb, part, p * RP + rg, R, seg, lane);
  }
#if STAMP
  if (lane == 0) stamps[blockIdx.x][2 + warp] = gt();
#endif
  __syncthreads();
#if STAMP
  if (tid == 0) stamps[blockIdx.x][34] = gt();
#endif
  if (tid < R) {
    float s = part[tid * SEG];
#pragma unroll
    for (int j = 1; j < SEG; j++) s += part[tid * SEG + j];
#if DBG != 2
#pragma unroll
    for (int i = 0; i < NE / 2; i++) {
      if (ev[i].x >= 0) s = fmaf(__int_as_float(ev[i].y), xs[ev[i].x], s);
      if (ev[i].z >= 0) s = fmaf(__int_as_float(ev[i].w), xs[ev[i].z], s);
    }
#endif
    out[GROW(tid)] = f2bf(s * sc);
  }
#if STAMP
  if (tid == 0) stamps[blockIdx.x][35] = gt();
#endif
}
"""

def _ffma_wrap32(v):
    """int64 holding a value in [0, 2^32) -> int32 with the same bits."""
    return (v - ((v >> 31) & 1) * (1 << 32)).to(torch.int32)

def _ffma_kidx(kj, dev):
    j = torch.arange(kj, device=dev)[:, None, None, None]
    l = torch.arange(32, device=dev)[None, :, None, None]
    c = torch.arange(8, device=dev)[None, None, :, None]
    e = torch.arange(4, device=dev)[None, None, None, :]
    return j * 1024 + 128 * c + 4 * l + e  # [kj, 32, 8, 4]

def ffma_encode(w, ne=FFMA_NE):
    """BF16 w [n, k] -> (rec int32 [n * kj * 96 * 4], scale fp32 [n], esc int32 [n * ne * 2], nesc) or None."""
    n, k = w.shape
    dev = w.device
    assert k % 1024 == 0
    kj = k // 1024
    bits = w.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    e = (bits >> 7) & 0xFF
    s = (bits >> 15) & 1
    m = bits & 0x7F
    if bool((e == 255).any()):
        return None
    normal = e > 0
    emax = torch.where(normal, e, torch.zeros_like(e)).amax(1)
    if int(emax.min()) < 16 or int(emax.max()) > 235:
        return None
    off = e - (emax - 15)[:, None]
    inwin = normal & (off >= 0)
    code = torch.where(inwin, (s << 11) | (off << 7) | m, torch.zeros_like(e))
    escm = ~inwin
    cnt = escm.sum(1)
    if int(cnt.max()) > ne:
        return None
    er, ec = escm.nonzero(as_tuple=True)
    start = torch.cumsum(cnt, 0) - cnt
    rank = torch.arange(er.numel(), device=dev) - start[er]
    in_scale = ((254 - emax[er]) << 23).to(torch.int32).view(torch.float32)  # 2^(127 - emax)
    coef = w[er, ec].float() * in_scale - 2.0 ** -15
    esc = torch.zeros((n, ne, 2), dtype=torch.int32, device=dev)
    esc[:, :, 0] = -1
    esc[er, rank, 0] = ec.to(torch.int32)
    esc[er, rank, 1] = coef.contiguous().view(torch.int32)
    scale = (emax << 23).to(torch.int32).view(torch.float32)  # 2^(emax - 127)
    kidx = _ffma_kidx(kj, dev)
    cg = code[:, kidx.reshape(-1)].reshape(n, kj, 32, 8, 4)
    lo = (((cg >> 7) & 1) << 7) | (cg & 0x7F)
    lw = lo[..., 0] | (lo[..., 1] << 8) | (lo[..., 2] << 16) | (lo[..., 3] << 24)  # [n, kj, 32, 8]
    sg = (cg >> 11) & 1
    oh = (cg >> 8) & 7
    sa, sb = sg[..., 0::2, :], sg[..., 1::2, :]  # [n, kj, 32, 4 (g), 4 (e)]
    oa, ob = oh[..., 0::2, :], oh[..., 1::2, :]
    by = (sa << 7) | oa | (sb << 3) | (torch.roll(ob, shifts=-1, dims=-1) << 4)
    hw = by[..., 0] | (by[..., 1] << 8) | (by[..., 2] << 16) | (by[..., 3] << 24)  # [n, kj, 32, 4]
    rec = torch.stack([lw[..., 0:4], lw[..., 4:8], hw], dim=2)  # [n, kj, 3, 32, 4]
    rec = _ffma_wrap32(rec).contiguous().view(-1)
    # round trip through the kernel's decode, in torch
    chk = _ffma_emulate(rec, n, kj)
    exp16 = ((cg >> 11) << 15) | ((112 + ((cg >> 7) & 15)) << 7) | (cg & 0x7F)
    if not torch.equal(chk, exp16):
        raise AssertionError("ffma encode: record round trip failed")
    return rec, scale.contiguous(), esc.reshape(-1).contiguous(), int(er.numel())

def _ffma_emulate(rec, n, kj):
    """The kernel's decode on the records, per weight -> BF16 pattern [n, kj, 32, 8, 4] (int64)."""
    r = (rec.to(torch.int64) & 0xFFFFFFFF).reshape(n, kj, 3, 32, 4)
    L = torch.cat([r[:, :, 0], r[:, :, 1]], dim=-1)  # [n, kj, 32, 8]
    H = r[:, :, 2]  # [n, kj, 32, 4]
    p = (H & 0x87878787) | 0x38383838
    rot = ((H << 4) | (H >> 28)) & 0xFFFFFFFF
    q = (rot & 0x87878787) | 0x38383838
    out = torch.empty(n, kj, 32, 8, 4, dtype=torch.int64, device=rec.device)
    for g in range(4):
        for half, hb in ((0, p), (1, q)):
            lo = L[..., 2 * g + half]
            for e in range(4):
                lob = (lo >> (8 * e)) & 0xFF
                hib = (hb[..., g] >> (8 * e)) & 0xFF
                out[..., 2 * g + half, e] = lob | (hib << 8)
    return out

def ffma_prepare(rt, w, nt=1024, g=132, ns=4, dbg=0, hint=1, stamp=0, xw=4, rmap=0, crep=1):
    """Records, scales, escapes and the kernel for BF16 w [n, k] at one token; None when the weights do not encode."""
    n, k = w.shape
    enc = ffma_encode(w)
    if enc is None:
        return None
    rec, scale, esc, nesc = enc
    kj = k // 1024
    rmaxc = (n + g - 1) // g  # rows per CTA, at most
    rp = nt // 32 // kj
    passes = (rmaxc + rp - 1) // rp
    nsl = min(ns, passes)
    smem = (k + ((rmaxc * kj + 3) & ~3)) * 4 + nsl * 3 * nt * 16
    if smem > 227 * 1024:
        return None
    opts = [f"-DN={n}", f"-DK={k}", f"-DG={g}", f"-DNT={nt}", f"-DNS={ns}", f"-DDBG={dbg}", f"-DHINT={hint}", f"-DSTAMP={stamp}", f"-DXW={xw}", f"-DMAP={rmap}", f"-DCREP={crep}"]
    mod = rt.compile_module(_FFMA_SRC, "ffma1.cu", opts, arch="sm_90a")
    fn = mod.function("ffma1", smem=smem)
    return {"fn": fn, "rec": rec, "scale": scale, "esc": esc, "n": n, "k": k, "grid": g, "nt": nt, "smem": smem,
            "nesc": nesc, "regs": fn.num_regs, "local": fn.local_bytes, "cubin": mod.cubin, "kind": "ffma"}

def ffma_run(rt, x, st, out=None):
    assert x.shape == (1, st["k"]) and x.is_contiguous()
    if out is None:
        out = torch.empty((1, st["n"]), dtype=torch.bfloat16, device=x.device)
    rt.launch(st["fn"], (st["grid"],), (st["nt"],), st["smem"],
              [rt.ptr(st["rec"]), rt.ptr(st["scale"]), rt.ptr(st["esc"]), rt.ptr(x), rt.ptr(out)])
    return out

FFMA_BOARD = {'o': (512, 256, 1, 1), 'unpooler': (512, 264, 1, 1)}  # proj-ffma: layer -> (threads, CTAs, cp.async slots, L2 hint) at m = 1; {}: off

def _ffma_rt():
    import types
    g = globals()
    return types.SimpleNamespace(**{k: g[k] for k in ("compile_module", "launch", "ptr")})

_ffma_prev_prepare, _ffma_prev_kernel_fn = prepare, kernel_fn

def prepare(weights):
    state = _ffma_prev_prepare(weights)
    state["ffma"] = {}
    for layer, (nt, grid, ns, hint) in FFMA_BOARD.items():
        try:  # any refusal or failure keeps the base file's path for that row
            w = weights[layer][:1024] if layer == "unpooler" else weights[layer]  # the unpooler's slice at 1 token
            st = ffma_prepare(_ffma_rt(), w.contiguous(), nt=nt, g=grid, ns=ns, hint=hint)
            if st is None:
                continue
            # self-test against an FP32 product (the row stays on the base path if it is off)
            x = torch.randn((1, w.shape[1]), device=w.device).to(torch.bfloat16)
            y = ffma_run(_ffma_rt(), x, st).float()
            ref = x.float() @ w.float().t()
            if not bool(torch.isfinite(y).all()) or float((y - ref).norm() / ref.norm()) > 5e-3:
                print(f"ffma: self-test failed for {layer}; base path kept")
                continue
            state["ffma"][layer] = st
        except Exception as exc:  # noqa: BLE001
            print(f"ffma: {layer} not built ({type(exc).__name__}: {exc}); base path kept")
    torch.cuda.synchronize()
    return state

def kernel_fn(data, state):
    cfg = data["config"]
    x = data["x"]
    st = state.get("ffma", {}).get(cfg["layer"]) if cfg["m"] == 1 else None
    if st is not None and x.is_contiguous() and cfg["n"] == st["n"]:
        return ffma_run(_ffma_rt(), x, st)
    return _ffma_prev_kernel_fn(data, state)

P12E_TABLE = {('pooler', 32): (64,), ('unpooler', 32): (), ('qkv_gate', 32): (48, 88)}  # (layer, bucket m) -> K cuts in 64-k chunks (the board's p12k cuts)

_P12E_SRC = r"""// p12k: p12 (decode once, register-A) with each 64-row tile's K split over an S-CTA cluster (proj12, board rows):
// rank r runs chunks [CLO(r), CLO(r + 1)); ranks 1.. push their FP32 accumulators into rank 0's shared memory
// (DSMEM), rank 0 adds them in rank order and stores. Lossless, not bit-identical (S in-order chains, added once).
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
struct __align__(64) TMap { u64 v[16]; };

// from the host: NKC (K / 64), KD (chunks per stage), NR, NX (ring stages), TA (tokens, padded to 8), GRP (chunks per
// wgmma commit group: KD % GRP == 0, NKC / GRP even), NSL (escape slots per thread), ESM (most escapes of one thread
// in one chunk)
#define RCH 6144
#define RSTG (KD * RCH)
#define XCH (TA * 128)
#define XSTG (KD * XCH)
#define NG (NKC / KD)
#define OFF_R 0
#define OFF_X (NR * RSTG)
#define OFF_C (OFF_X + NX * XSTG)          // the other ranks' accumulators (rank 0): (S - 1) x TA x 256 B
#define OFF_O (OFF_C + (S - 1) * TA * 256)
#define OFF_E (OFF_O + ((TA * 144 + 127) / 128) * 128)  // p12e: the [64][TA] FP32 escape correction tile
#define OFF_BAR (OFF_E + 64 * TA * 4)
// rank r's chunks: [CLO(r), CLO(r + 1)), each a multiple of 2 KD (host-checked via the table CL0 .. CL3)
__device__ __forceinline__ int clo(int r) { return r == 0 ? 0 : r == 1 ? CL1 : r == 2 ? CL2 : r == 3 ? CL3 : NKC; }
__device__ __forceinline__ void cluster_sync() {
    asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ u32 cluster_rank() { u32 r; asm volatile("mov.u32 %0, %cluster_ctarank;" : "=r"(r)); return r; }

__device__ __forceinline__ u32 smem_u32(const void* p) {
    u32 r; asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p)); return r; }
__device__ __forceinline__ void mbar_init(u32 b, u32 c) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(c) : "memory"); }
__device__ __forceinline__ void mbar_expect(u32 b, u32 tx) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(tx) : "memory"); }
__device__ __forceinline__ void mbar_arrive_if(u32 b, u32 pred) {  // predicated: no divergent branch
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %1, 0; @p mbarrier.arrive.shared::cta.b64 _, [%0]; }"
                 :: "r"(b), "r"(pred) : "memory"); }
__device__ __forceinline__ void mbar_wait(u32 b, u32 ph) {
    u32 ok;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                     : "=r"(ok) : "r"(b), "r"(ph) : "memory");
    } while (!ok);
}
__device__ __forceinline__ void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory"); }
__device__ __forceinline__ void tma2d_g2s(u32 dst, const TMap* m, int c0, int c1, u32 bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(dst), "l"(m), "r"(c0), "r"(c1), "r"(bar) : "memory"); }
__device__ __forceinline__ uint4 lds128(u32 a) {
    uint4 v; asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
    return v; }
__device__ __forceinline__ void sts16(u32 a, u16 v) {
    asm volatile("st.shared.u16 [%0], %1;" :: "r"(a), "h"(v) : "memory"); }
// K-major, 128-byte swizzle: SBO = 1024 B (8 rows of 128 B), LBO unused (1)
__device__ __forceinline__ u32 desc_lo(u32 saddr) { return __shfl_sync(0xffffffffu, ((saddr & 0x3FFFFu) >> 4) | 0x10000u, 0); }
__device__ __forceinline__ u64 desc_hi(u32 lo) { u64 d; asm("mov.b64 %0, {%1, %2};" : "=l"(d) : "r"(lo), "r"(0x40000040u)); return d; }
__device__ __forceinline__ u16 f2bf(float x) { u16 h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x)); return h; }

// one k16 A fragment (rows r, r + 8 x K k, k + 8 pairs) from two lo words and one hi word (g12w's _DEC_ASM)
__device__ __forceinline__ void dec(u32 l0, u32 l1, u32 h, u32 kc, u32& a0, u32& a1, u32& a2, u32& a3) {
    asm("{ .reg .b32 a, b;\n"
        "lop3.b32 a, %6, 0x87878787, %7, 0xEA;\n"
        "shf.l.wrap.b32 b, %6, %6, 4;\n"
        "lop3.b32 b, b, 0x87878787, %7, 0xEA;\n"
        "prmt.b32 %0, %4, a, 0x5140;\n"
        "prmt.b32 %1, %4, a, 0x7362;\n"
        "prmt.b32 %2, %5, b, 0x5140;\n"
        "prmt.b32 %3, %5, b, 0x7362; }"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(l0), "r"(l1), "r"(h), "r"(kc));
}
template <int V> struct IC { static constexpr int value = V; };
// a register set stays live (and unmoved) up to here: wgmma reads it asynchronously
__device__ __forceinline__ void pin_set(u32 (&a)[16 * GRP]) {
#pragma unroll
    for (int i = 0; i < 16 * GRP; i++) asm volatile("" : "+r"(a[i]) :: "memory");
}
__device__ __forceinline__ void mma(float (&d)[TA / 2], u32 a0, u32 a1, u32 a2, u32 a3, u64 desc, u32 sc) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %SC, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64nTAk16.f32.bf16.bf16 {MMA_D}, {%A0, %A1, %A2, %A3}, %DS, p, 1, 1, 0; }"
                 : MMA_OUT : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(sc) : "memory");
}
__device__ __forceinline__ void pin_acc(float (&d)[TA / 2]) { asm volatile("" : MMA_OUT :: "memory"); }

extern "C" __global__ void __launch_bounds__(256, 1) p12(
    const __grid_constant__ TMap xm, const unsigned char* __restrict__ raw, const int4* __restrict__ esc, const int* __restrict__ eoff, const u16* __restrict__ xg,
    const float* __restrict__ scale, const int* __restrict__ rowmap, u16* __restrict__ out, const int M,
    const int N) {
    extern __shared__ unsigned char dsm[];
    const u32 base = (smem_u32(dsm) + 1023u) & ~1023u;
    const u32 rfull = base + OFF_BAR, rempty = rfull + 8 * NR, xfull = rempty + 8 * NR, xempty = xfull + 8 * NX, cbar = xempty + 8 * NX;
    const u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rk = (int)cluster_rank(), T = blockIdx.x / S, NT = gridDim.x / S;
    const int c_lo = clo(rk), c_hi = clo(rk + 1), ng = (c_hi - c_lo) / KD;  // this rank's chunks and stages
    if (threadIdx.x == 0) {
        for (int i = 0; i < NR; i++) { mbar_init(rfull + 8 * i, 1); mbar_init(rempty + 8 * i, 4); }
        for (int i = 0; i < NX; i++) { mbar_init(xfull + 8 * i, 1); mbar_init(xempty + 8 * i, 4); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#if SA
        mbar_init(cbar, 1);  // rank 0's exchange barrier: one arrival (the expect_tx below), then the pushed bytes
        if (rk == 0) mbar_expect(cbar, (S - 1) * TA * 256);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
    }
    __syncthreads();
#if SA
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");  // init visible; waited before the first push
#endif
    if (warp < 4) {
        // two producer threads (neither ring's refills wait behind the other's releases): thread 0 the 12-bit
        // records (no PDL wait: constant weights), thread 32 the activations (after the producer grid)
        if (threadIdx.x == 0) {
            const unsigned char* rsrc = raw + ((size_t)(c_lo / KD) * NT + T) * RSTG;  // [stage][tile][KD][6144]
            for (int g = 0; g < ng; g++) {
                const int s = g % NR;
                mbar_wait(rempty + 8 * s, ((g / NR) & 1) ^ 1);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbar_expect(rfull + 8 * s, RSTG);
                bulk_g2s(base + OFF_R + s * RSTG, rsrc + (size_t)g * NT * RSTG, RSTG, rfull + 8 * s);
            }
        } else if (threadIdx.x == 32) {
            asm volatile("griddepcontrol.wait;" ::: "memory");
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
            for (int g = 0; g < ng; g++) {
                const int sx = g % NX;
                mbar_wait(xempty + 8 * sx, ((g / NX) & 1) ^ 1);
                mbar_expect(xfull + 8 * sx, XSTG);
#pragma unroll
                for (int u = 0; u < KD; u++)
                    tma2d_g2s(base + OFF_X + sx * XSTG + u * XCH, &xm, (c_lo + g * KD + u) * 64, 0, xfull + 8 * sx);
            }
        } else if (warp == 2) {
            // p12e escape warp, outside the rings: x[t, k] for this CTA's escapes straight from global memory (after the
            // producer grid), lane t = token t; corr[r][t] += x w_true - x w_dec in k order; then the tile is complete
            float* corr = (float*)(dsm + (base - smem_u32(dsm)) + OFF_E);
            for (int i = lane; i < 64 * TA; i += 32) corr[i] = 0.f;
            const int* eo = eoff + ((size_t)T * S + rk);
            const int e0 = eo[0], e1 = eo[1];
            asm volatile("griddepcontrol.wait;" ::: "memory");
            for (int eb = e0; eb < e1; eb += 8) {  // 8 escapes' loads in flight per lane
                float xv[8];
                int4 v[8];
#pragma unroll
                for (int q = 0; q < 8; q++) {
                    v[q] = esc[eb + q < e1 ? eb + q : e0];
                    const int k = (c_lo + (v[q].x >> 12)) * 64 + (v[q].x & 63);
                    xv[q] = lane < M ? __uint_as_float((u32)xg[(size_t)lane * (NKC * 64) + k] << 16) : 0.f;
                }
#pragma unroll
                for (int q = 0; q < 8; q++) {
                    if (eb + q >= e1) break;
                    const int r = (v[q].x >> 6) & 63;
                    float c = corr[r * TA + lane];
                    c = fmaf(xv[q], __int_as_float(v[q].y), c);
                    c = fmaf(xv[q], -__int_as_float(v[q].z), c);
                    corr[r * TA + lane] = c;
                }
            }
            __syncwarp();
            asm volatile("bar.arrive 3, 160;" ::: "memory");  // the tile is complete
        }
#if SA
        asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // (the early arrive's phase: every thread takes part)
#else
        if (!NS1) cluster_sync();  // (every thread of the cluster takes part in the hand-off barrier; S == 1: nothing to hand off)
#endif
        return;
    }
    const u32 tid = threadIdx.x - 128, ww = tid >> 5;
    const u32 kc = 0x38383838u;
    const u32 t4 = lane & 3;
    float acc[TA / 2];
    u32 a[2][16 * GRP];  // GRP chunks per register set and per wgmma group; the sets alternate by group
    // the epilogue's per-row constants and output columns now (cold loads at the very end otherwise)
    const int r0 = T * 64 + ww * 16 + (lane >> 2);
    const float s0 = scale[r0], s8 = scale[r0 + 8];
    const int ocol = rowmap[T * 64 + 16 * ((tid & 7) >> 1)] + 8 * (tid & 1);
    // one group: GRP chunks' planes loaded, decoded into set B and patched, then 4 GRP wgmmas in one commit group,
    // then wait_group 1 (the previous group, which read set B ^ 1, is complete). Commit groups of 16 wgmmas: with 4
    // the consumer ran ~2x slower (per-group latency on the one dependent accumulator chain).
    auto group = [&](auto bc, const int q) {
        constexpr int B = decltype(bc)::value;
        uint4 lo[GRP][2], hi[GRP];
#pragma unroll
        for (int i = 0; i < GRP; i++) {
            const int c = q * GRP + i, g = c / KD, u = c % KD, s = g % NR;
            if (u == 0) mbar_wait(rfull + 8 * s, (g / NR) & 1);
            const u32 rst = base + OFF_R + s * RSTG;
            lo[i][0] = lds128(rst + u * RCH + tid * 16);  // lo halves 2 KB apart: conflict-free 128-bit loads
            lo[i][1] = lds128(rst + u * RCH + 2048 + tid * 16);
            hi[i] = lds128(rst + u * RCH + 4096 + tid * 16);
            if (u == KD - 1) {
                __syncwarp();
                mbar_arrive_if(rempty + 8 * s, lane == 0);
            }
        }
#pragma unroll
        for (int i = 0; i < GRP; i++) {
            const int c = c_lo + q * GRP + i;  // the global chunk (the escape queues hold global chunks)
            u32* const ab = &a[B][16 * i];
            const u32 lw[8] = {lo[i][0].x, lo[i][0].y, lo[i][0].z, lo[i][0].w,
                               lo[i][1].x, lo[i][1].y, lo[i][1].z, lo[i][1].w};
            const u32 hw[4] = {hi[i].x, hi[i].y, hi[i].z, hi[i].w};
#pragma unroll
            for (int st = 0; st < 4; st++)
                dec(lw[2 * st], lw[2 * st + 1], hw[st], kc, ab[4 * st], ab[4 * st + 1], ab[4 * st + 2], ab[4 * st + 3]);
        }
#pragma unroll
        for (int i = 0; i < GRP; i++) {  // x of every stage this group starts (a spin loop between wgmma.fence and the
            const int c = q * GRP + i, g = c / KD;  // wgmmas serializes every wgmma: ptxas C7520)
            if (c % KD == 0) mbar_wait(xfull + 8 * (g % NX), (g / NX) & 1);
        }
        pin_set(a[B]);
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
        for (int i = 0; i < GRP; i++) {
            const int c = q * GRP + i, g = c / KD, u = c % KD;
            const u32 x0 = base + OFF_X + (g % NX) * XSTG + u * XCH;
            const u32* const ab = &a[B][16 * i];
            const u32 dlo = desc_lo(x0);  // uniform descriptors (no R2UR per HGMMA)
#pragma unroll
            for (int st = 0; st < 4; st++)
                mma(acc, ab[4 * st], ab[4 * st + 1], ab[4 * st + 2], ab[4 * st + 3], desc_hi(dlo + 2 * st),
                    (c | st) != 0);
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
        pin_set(a[B ^ 1]);
        // the previous group has completed: release the x stage that ended in it
        const int c0 = q * GRP;
        mbar_arrive_if(xempty + 8 * ((c0 / KD + NX - 1) % NX), lane == 0 && c0 > 0 && c0 % KD == 0);
    };
    for (int q = 0; q < (c_hi - c_lo) / GRP; q += 2) {
        group(IC<0>{}, q);
        group(IC<1>{}, q + 1);
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    pin_acc(acc);
    {   // p12e: add the escape warp's correction tile (scaled units, before the row scale and the exchange)
        asm volatile("bar.sync 3, 160;" ::: "memory");
        const float* corr = (const float*)(dsm + (base - smem_u32(dsm)) + OFF_E);
        const int rr = ww * 16 + (lane >> 2);
#pragma unroll
        for (int i = 0; i < TA / 8; i++) {
            const int t0 = 8 * i + 2 * t4;
            acc[4 * i] += corr[rr * TA + t0];
            acc[4 * i + 1] += corr[rr * TA + t0 + 1];
            acc[4 * i + 2] += corr[(rr + 8) * TA + t0];
            acc[4 * i + 3] += corr[(rr + 8) * TA + t0 + 1];
        }
    }
#if SA
    if (rk > 0) {  // push this rank's accumulator into rank 0's buffer slot rk - 1: st.async, complete_tx on rank 0's cbar
        asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // rank 0's cbar is initialised
        u32 rb;
        asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(rb) : "r"(cbar));
#pragma unroll
        for (int i = 0; i < TA / 8; i++) {
            u32 ra;
            asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(ra) : "r"(base + OFF_C + (rk - 1) * TA * 256 + (i * 128 + tid) * 16));
            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                         :: "r"(ra), "f"(acc[4 * i]), "f"(acc[4 * i + 1]), "f"(acc[4 * i + 2]), "f"(acc[4 * i + 3]), "r"(rb) : "memory");
        }
        return;
    }
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    {   // rank 0: all (S - 1) x TA x 256 pushed bytes have landed
        u32 ok;
        do {
            asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }"
                         : "=r"(ok) : "r"(cbar) : "memory");
        } while (!ok);
    }
#else
    if (rk > 0) {  // push this rank's accumulator into rank 0's buffer slot rk - 1 (16-byte DSMEM stores)
#pragma unroll
        for (int i = 0; i < TA / 8; i++) {
            u32 ra;
            asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(ra) : "r"(base + OFF_C + (rk - 1) * TA * 256 + (i * 128 + tid) * 16));
            asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};"
                         :: "r"(ra), "f"(acc[4 * i]), "f"(acc[4 * i + 1]), "f"(acc[4 * i + 2]), "f"(acc[4 * i + 3]) : "memory");
        }
    }
    if (!NS1) cluster_sync();
    if (rk > 0) return;
#endif
#pragma unroll
    for (int r = 1; r < S; r++)  // rank order
#pragma unroll
        for (int i = 0; i < TA / 8; i++) {
            const uint4 v = lds128(base + OFF_C + (r - 1) * TA * 256 + (i * 128 + tid) * 16);
            acc[4 * i] += __uint_as_float(v.x); acc[4 * i + 1] += __uint_as_float(v.y);
            acc[4 * i + 2] += __uint_as_float(v.z); acc[4 * i + 3] += __uint_as_float(v.w);
        }
    // BF16 [token][row] staging (rows 144 B apart), then 16-byte vectors to the rows' output columns
    const u32 ob = base + OFF_O, rl = ww * 16 + (lane >> 2);
#pragma unroll
    for (int i = 0; i < TA / 8; i++) {
        const u32 t0 = 8 * i + 2 * t4;
        sts16(ob + (t0 * 72 + rl) * 2, f2bf(acc[4 * i] * s0));
        sts16(ob + ((t0 + 1) * 72 + rl) * 2, f2bf(acc[4 * i + 1] * s0));
        sts16(ob + (t0 * 72 + rl + 8) * 2, f2bf(acc[4 * i + 2] * s8));
        sts16(ob + ((t0 + 1) * 72 + rl + 8) * 2, f2bf(acc[4 * i + 3] * s8));
    }
    asm volatile("bar.sync 1, 128;" ::: "memory");
#pragma unroll
    for (int q = 0; q < (TA + 15) / 16; q++) {
        const int t = (tid >> 3) + 16 * q;
        if (t < M) {
            const uint4 v = lds128(ob + t * 144 + (tid & 7) * 16);
            *reinterpret_cast<uint4*>(out + (size_t)t * N + ocol) = v;
        }
    }
}
"""

def _p12e_escapes(st, w, bounds, kd):
    """Escape entries per (64-row tile, rank) in k order, and their offsets per local x stage."""
    n, k = st["n"], st["k"]
    nt, nkc = n // 64, k // 64
    S = len(bounds) - 1
    wp = w[st["rowmap"].long()].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF  # rows as the records hold them
    tc = (st["etab"].to(torch.int64) & 0xFFFFFFFF).cpu()
    wpc = wp.cpu()
    lists = [[[] for _ in range(S)] for _ in range(nt)]
    for row in range(tc.shape[0]):
        tile, s4 = row // (nkc // 4), row % (nkc // 4)
        for e in range(int(tc[row, 0])):
            v = int(tc[row, 1 + e])
            u4, r, j, bt = (v >> 28) & 3, (v >> 22) & 63, (v >> 16) & 63, v & 0xFFFF
            c = s4 * 4 + u4
            rk = max(i for i in range(S) if bounds[i] <= c)
            ob = int(wpc[tile * 64 + r, c * 64 + j])
            bd = ((ob >> 15) << 15) | (112 << 7) | (ob & 0x7F)  # what the planes decode to at an escape (offset 0)
            lists[tile][rk].append((c, j, r, bt, bd))
    ngm = max((bounds[i + 1] - bounds[i]) // kd for i in range(S))
    ents, offs = [], []
    for tile in range(nt):
        for rk in range(S):
            lst = sorted(lists[tile][rk])
            offs.append(len(ents))
            for (c, j, r, bt, bd) in lst:  # a BF16 value's FP32 bits are its 16 bits << 16 (as signed int32)
                i32 = lambda v: v - (1 << 32) if v >= (1 << 31) else v  # noqa: E731
                ents.append(((c - bounds[rk]) << 12 | r << 6 | j, i32(bt << 16), i32(bd << 16), 0))
    offs.append(len(ents))  # entries of (tile, rank) i: [offs[i], offs[i + 1])
    dev = st["etab"].device
    esc = torch.tensor(ents if ents else [(0, 0, 0, 0)], dtype=torch.int32, device=dev).contiguous()
    emax = max(1, max(len(lists[t][r]) for t in range(nt) for r in range(S)))
    return esc, torch.tensor(offs, dtype=torch.int32, device=dev).contiguous(), ngm, emax

def _p12e_build(rt, st, w, ta, cuts, kd=4, nr=3, nx=3, grp=4):
    n, k = st["n"], st["k"]
    nkc = k // 64
    bounds = (0,) + tuple(cuts) + (nkc,)
    S = len(bounds) - 1
    assert 1 <= S <= 4 and all(b % kd == 0 and b % (2 * grp) == 0 for b in bounds) and kd % grp == 0 and kd == 4
    smem = nr * kd * 6144 + nx * kd * ta * 128 + (S - 1) * ta * 256 + ((ta * 144 + 127) // 128) * 128 + 64 * ta * 4 \
        + 8 * (2 * nr + 2 * nx + 1) + 1024
    assert smem <= 227 * 1024, smem
    esc, eoff, ngm, emax = _p12e_escapes(st, w, bounds, kd)

    cl = list(bounds[1:-1]) + [nkc] * (4 - (S - 1))
    opts = [f"-DNKC={nkc}", f"-DKD={kd}", f"-DNR={nr}", f"-DNX={nx}", f"-DTA={ta}", f"-DGRP={grp}", "-DNSL=1",
            "-DESM=1", f"-DS={S}", f"-DCL1={cl[0]}", f"-DCL2={cl[1]}", f"-DCL3={cl[2]}", f"-DSA={int(P12K_SA and S > 1)}",
            f"-DNS1={int(P12K_SA and S == 1)}", f"-DNGM={ngm}", f"-DEMAX={emax}"]
    src = _P12E_SRC
    h = ta // 2
    src = src.replace("m64nTAk16", f"m64n{ta}k16")
    src = src.replace("{MMA_D}", "{" + ", ".join(f"%{i}" for i in range(h)) + "}")
    src = src.replace("MMA_OUT", ", ".join(f'"+f"(d[{i}])' for i in range(h)))
    for a, b in (("%A0", h), ("%A1", h + 1), ("%A2", h + 2), ("%A3", h + 3), ("%DS", h + 4), ("%SC", h + 5)):
        src = src.replace(a, f"%{b}")
    fn = rt.compile_module(src, "p12e.cu", opts, arch="sm_90a").function("p12", smem=smem)
    return {"fn": fn, "raw": _p12_records(st, kd), "esc": esc, "eoff": eoff, "scale": st["scale"], "rowmap": st["rowmap"],
            "n": n, "k": k, "ta": ta, "smem": smem, "S": S, "nesc": int(esc.shape[0])}

def _p12e_run(rt, x, cs):
    m, k = x.shape
    n = cs["n"]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    rt.launch(cs["fn"], (n // 64 * cs["S"],), (256,), cs["smem"],
              [rt.TMap(x, (64, cs["ta"])), rt.ptr(cs["raw"]), rt.ptr(cs["esc"]), rt.ptr(cs["eoff"]), rt.ptr(x), rt.ptr(cs["scale"]),
               rt.ptr(cs["rowmap"]), rt.ptr(out), ctypes.c_int(m), ctypes.c_int(n)], pdl=True, cluster=(cs["S"], 1, 1))
    return out

_p12e_prev_prepare, _p12e_prev_kernel_fn = prepare, kernel_fn

def prepare(weights):
    state = _p12e_prev_prepare(weights)
    state["p12e"] = {}
    try:
        for (layer, mb), cuts in P12E_TABLE.items():
            w = state["dense"][layer]
            st = g12w_prepare(w, verbose=False)
            if st is None:
                continue
            cs = _p12e_build(_p12_rt(), st, w, mb, cuts)
            _p12e_run(_p12_rt(), torch.zeros((mb, st["k"]), dtype=torch.bfloat16, device=w.device), cs)
            state["p12e"][(layer, mb)] = cs
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        print(f"p12e: section disabled ({type(e).__name__}: {str(e)[:200]})")
        state["p12e"] = {}
    return state

def kernel_fn(data, state):
    cfg = data["config"]
    x = data["x"]
    m = cfg["m"]
    key = (cfg["layer"], 16 if 8 < m <= 16 else 32 if 16 < m <= 32 else 0)
    cs = state["p12e"].get(key)
    if cs is not None and x.is_contiguous() and x.shape[1] == cs["k"]:
        return _p12e_run(_p12_rt(), x, cs)
    return _p12e_prev_kernel_fn(data, state)

RTX_TABLE = {128: (0, 0, 0, 1, 0)}

_RTX_LO = {8: 2, 16: 9, 32: 17, 128: 65, 256: 129}

_RTX_SRC = r"""
typedef unsigned int u32;
typedef unsigned long long u64;
struct __align__(64) TMap { u64 v[16]; };
#define KC (8192 / KS)
#define NQ (KC / 64)
#define WQ 16384                       // hi + lo rows of one chunk: 2 x 64 rows x 128 B
#define XQ (NB * 128)
#define OFF_X (NQ * WQ)
#if ALIAS
#define OFF_T 0                        // partial staged over the operands once every wgmma has read them
#define OFF_BAR (OFF_X + NQ * XQ)
#else
#define OFF_T (OFF_X + NQ * XQ)
#define OFF_BAR (OFF_T + NB * 68 * 4)
#endif
#ifndef PI
#define PI 1
#endif
#ifndef ZF
#define ZF 0
#endif
#ifndef NW
#define NW 0
#endif
#if PW
#define NT 160
#if PI
#define ISSUER 128
#else
#define ISSUER 0
#endif
#else
#define NT 128
#define ISSUER 0
#endif
#define POLL_ZC(gen) { int z_; do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(z_) : "l"(zc) : "memory"); } while (z_ <= (gen)); }
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ u64 desc_sw128(u32 a) {
    return (u64)((a & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)64 << 32) | ((u64)1 << 62); }
WGMMA_MACRO

extern "C" __global__ void __launch_bounds__(NT, 1) rtx(const __grid_constant__ TMap xm,
        const unsigned char* __restrict__ wp, float* __restrict__ out, int* __restrict__ cnt, int T) {
    extern __shared__ __align__(1024) unsigned char smraw[];
    const u32 base = (smem_u32(smraw) + 1023) & ~1023u, bar = base + OFF_BAR;
    const int g = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int* zc = cnt + 64 * g;       // zeroings done (one per launch)
    int* gc = cnt + 64 * g + 32;  // arrivals of the other splits (KS - 1 per launch)
    if (tid == ISSUER) {
        for (int q = 0; q < NQ; q++) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar + 8 * q) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
#if PW && !PI && ZF
    if (s == 0 && warp == 0) asm volatile("bar.sync 3, 64;" ::: "memory");  // split 0: after the helper's release
#endif
    if (tid == ISSUER) {  // every chunk issued now, in K order (weights first within a chunk)
        u64 pw, px;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
        const unsigned char* src = wp + ((size_t)g * KS + s) * NQ * WQ;
        for (int q = 0; q < NQ; q++) {
            const u32 b = bar + 8 * q;
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(WQ + XQ) : "memory");
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                         :: "r"(base + q * WQ), "l"(src + (size_t)q * WQ), "r"(WQ), "r"(b), "l"(pw) : "memory");
            asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
                         " [%0], [%1, {%2, %3}], [%4], %5;"
                         :: "r"(base + OFF_X + q * XQ), "l"(&xm), "r"(s * KC + q * 64), "r"(0), "r"(b), "l"(px) : "memory");
        }
    }
#if PW
    if (warp == 4) {  // helper warp: zero (split 0) or ticket + poll, off the warpgroup's path
        if (s == 0) {
            for (int i = lane; i < T * (RG / 4); i += 32)
                *(float4*)(out + (size_t)(i / (RG / 4)) * 256 + g * RG + 4 * (i % (RG / 4))) = make_float4(0.f, 0.f, 0.f, 0.f);
            __syncwarp();
            if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(zc) : "memory");
            __syncwarp();
#if !PI && ZF
            asm volatile("bar.arrive 3, 64;" ::: "memory");
#endif
        } else if (lane == 0) {
            int old;
            asm volatile("atom.add.relaxed.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(gc) : "memory");
            POLL_ZC(old / (KS - 1))
        }
        __syncwarp();
#if !NW
        asm volatile("bar.arrive 1, 160;" ::: "memory");
#endif
        return;
    }
#else
    __shared__ int s_gen;
    if (s == 0) {  // zero this row group's [T, 64] output block, then release it
        for (int i = tid; i < T * (RG / 4); i += 128)
            *(float4*)(out + (size_t)(i / (RG / 4)) * 256 + g * RG + 4 * (i % (RG / 4))) = make_float4(0.f, 0.f, 0.f, 0.f);
        __syncthreads();
        if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(zc) : "memory");
    } else if (tid == 0) {
        int old;
        asm volatile("atom.add.relaxed.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(gc) : "memory");
        s_gen = old / (KS - 1);
    }
#endif
    float d[NB / 2];
#pragma unroll
    for (int j = 0; j < NB / 2; j++) d[j] = 0.f;
#pragma unroll
    for (int q = 0; q < NQ; q++) {
        u32 ok;
        do {
            asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }"
                         : "=r"(ok) : "r"(bar + 8 * q) : "memory");
        } while (!ok);
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        const u64 dh = desc_sw128(base + q * WQ), dl = desc_sw128(base + q * WQ + 8192), dx = desc_sw128(base + OFF_X + q * XQ);
#pragma unroll
        for (int k = 0; k < 4; k++) {
            WG_SS(d, dh + 2 * k, dx + 2 * k);
            WG_SS(d, dl + 2 * k, dx + 2 * k);
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#if !PW && EP
        if (q == NQ - 2 && s != 0 && tid == 0) POLL_ZC(s_gen)  // before the last chunk's wait
#endif
    }
#if !PW && !EP
    if (s != 0 && tid == 0) POLL_ZC(s_gen)  // rtw's place: overlaps the tail wgmmas
#endif
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#if ALIAS
#if PW
    asm volatile("bar.sync 2, 128;" ::: "memory");
#else
    __syncthreads();
#endif
#endif
    // accumulator (m64 x nNB): d[4j + e] = row 16 warp + lane / 4 (+ 8 for e >= 2), token 8 j + 2 (lane % 4) + (e & 1);
    // staged token-major [NB][68] so each token's 64 outputs are one contiguous run
    float* tile = (float*)(smraw + (base - smem_u32(smraw)) + OFF_T);
    const int r0 = 16 * warp + (lane >> 2), c0 = 2 * (lane & 3);
#pragma unroll
    for (int j = 0; j < NB / 8; j++) {
        tile[(8 * j + c0) * 68 + r0] = d[4 * j];
        tile[(8 * j + c0 + 1) * 68 + r0] = d[4 * j + 1];
        tile[(8 * j + c0) * 68 + r0 + 8] = d[4 * j + 2];
        tile[(8 * j + c0 + 1) * 68 + r0 + 8] = d[4 * j + 3];
    }
#if BR
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // the staged rows, visible to the bulk reads
#endif
#if PW && NW
    asm volatile("bar.sync 2, 128;" ::: "memory");  // timing only: the staging, not the helper
#elif PW
    asm volatile("bar.sync 1, 160;" ::: "memory");  // the staging and the helper's zero / poll
#else
    __syncthreads();
#endif
#if BR
    if (tid < T) {
        const u32 ts = smem_u32(tile);
        asm volatile("fence.proxy.async.global;" ::: "memory");  // the observed zeroing, before the async-proxy adds
        for (int t = tid; t < T; t += 128)
            asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;"
                         :: "l"(out + (size_t)t * 256 + g * RG), "r"(ts + (u32)t * 272u), "r"(256) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
#else
    for (int i = tid; i < T * (RG / 4); i += 128) {
        const int t = i / (RG / 4), c = 4 * (i % (RG / 4));
        const float4 v = *(const float4*)(tile + t * 68 + c);
        asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                     :: "l"(out + (size_t)t * 256 + g * RG + c), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
#endif
}
"""

def _rtx_bucket(m):
    for b in (8, 16, 32, 128, 256):
        if _RTX_LO[b] <= m <= b:
            return b
    return None

def _rtx_nb(m):
    return (m + 7) // 8 * 8 if m <= 32 else (m + 31) // 32 * 32

def _rtx_run(x, st):
    t = x.shape[0]
    nb = _rtx_nb(t)
    fn, smem, nt = st["fn"][nb]
    out = torch.empty((t, 256), dtype=torch.float32, device=x.device)
    launch(fn, (4, 32), (nt,), smem, [TMap(x, (64, nb)), ptr(st["wp"]), ptr(out), ptr(st["cnt"]), ctypes.c_int(t)])
    return out

def _rtx_prepare(state):
    router = state["router"].contiguous()
    st = {"wp": _rtw_pack(router, 32), "cnt": torch.zeros(64 * 4, dtype=torch.int32, device=router.device), "fn": {}}
    gen = torch.Generator(device=router.device).manual_seed(1104)
    for b, (pw, br, ep, pi, zf) in sorted(RTX_TABLE.items()):
        for nb in sorted({_rtx_nb(m) for m in range(_RTX_LO[b], b + 1)}):
            try:
                alias = 1 if nb > 128 else 0
                smem = 4 * 16384 + 4 * nb * 128 + (0 if alias else nb * 68 * 4) + 32 + 1024
                nt = 160 if pw else 128
                fn = compile_module(_RTX_SRC.replace("WGMMA_MACRO", _rtw_macro(nb)), "rtx.cu",
                                    ["-DKS=32", f"-DNB={nb}", "-DRG=64", f"-DPW={pw}", f"-DBR={br}",
                                     f"-DEP={0 if pw else ep}", f"-DALIAS={alias}", f"-DPI={pi}",
                                     f"-DZF={zf if pw and not pi else 0}", "-DNW=0"], arch="sm_90a").function("rtx", smem=smem)
                if not _rtr_occupancy_ok(fn, nt, smem, 128):  # every split's split 0 must be resident: one wave
                    print(f"rtx: NB {nb} not resident in one wave; previous path kept")
                    continue
                st["fn"][nb] = (fn, smem, nt)
                lo = max(_RTX_LO[b], nb - (7 if nb <= 32 else 31))
                for t in sorted({lo, min(nb, b)}):  # self-test the NB's smallest and largest token counts, twice each
                    x = torch.randn((t, 8192), generator=gen, device=router.device).to(torch.bfloat16)
                    yd = x.double() @ router.double().T
                    for _ in range(2):
                        o = _rtx_run(x, st)
                        torch.cuda.synchronize()
                        e = ((o.double() - yd).norm() / yd.norm()).item()
                        if not e < 2e-5:
                            raise RuntimeError(f"self-test m {t}: rel err {e:.3e}")
            except Exception as ex:  # noqa: BLE001
                print(f"rtx: NB {nb} disabled ({type(ex).__name__}: {str(ex)[:300]})")
                st["fn"].pop(nb, None)
    return st

_rtx_prev_prepare, _rtx_prev_kernel_fn = prepare, kernel_fn

def prepare(weights):
    state = _rtx_prev_prepare(weights)
    try:
        state["rtx"] = _rtx_prepare(state) if RTX_TABLE else None
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        print(f"rtx: section disabled ({type(e).__name__}: {str(e)[:200]})")
        state["rtx"] = None
    return state

def kernel_fn(data, state):
    cfg = data["config"]
    x = data["x"]
    st = state.get("rtx")
    if st is not None and cfg["layer"] == "router" and x.is_contiguous() and x.shape[1] == 8192:
        b = _rtx_bucket(x.shape[0])
        if b in RTX_TABLE and _rtx_nb(x.shape[0]) in st["fn"]:
            return _rtx_run(x, st)
    return _rtx_prev_kernel_fn(data, state)



# =====================================================================================================================
# proj-rtr-1104 rkx (experiments/proj-20261104/proj-rtr-1104/rk_kernel.py, appended by make_rk_cand.py): the router at
# 65-256 tokens as a warp-specialized split-K GEMM. CTA = 64 NWG router rows x NBT tokens x 1/S of K: a producer warp
# fills an NS-stage ring (prepacked hi + lo chunks, one bulk copy each; the x tile by TMA, tokens >= T zero-filled),
# NWG consumer warpgroups run SS-wgmma m64 nNBT k16 (hi then lo per k16 step, one FP32 accumulator) and free each slot
# after wgmma.wait_group 1, a helper warp clears this CTA's share of the output and passes a grid-wide counter barrier
# (release arrive, acquire poll) that the consumers sync on only before their red.global.add.v4.f32 adds.
# Numerics as rtw / router_hz: x @ (hi + lo)^T with the BF16 split of the FP32 weight, FP32 accumulation; the order of
# the S split adds is not fixed. BOARD-ONLY: the grid barrier needs one resident wave (checked; the poll is bounded, so a
# lost barrier shows as a wrong result, not a hang); a failed build, occupancy check or self-test leaves the previous
# path for that bucket. RK_TABLE: bucket (128: m 65-128, 256: m 129-256) -> (NWG, NBT, S, NS).
# =====================================================================================================================
RK_TABLE = {128: (1, 64, 16, 6), 256: (1, 128, 16, 6)}
_RK_LO = {128: 65, 256: 129}
_RK_SRC = r"""
typedef unsigned int u32;
typedef unsigned long long u64;
struct __align__(64) TMap { u64 v[16]; };
#ifndef RM
#define RM 0
#endif
#ifndef BOUND
#define BOUND 0
#endif
#define WROWS (64 * NWG)
#define WSTG (16384 * NWG)
#define XSTG (NBT * 128)
#define STG (WSTG + XSTG)
#define NCT (NWG * 128)
#define NT (NCT + 64)
#define TROW (WROWS + 4)
#define OFF_BAR (NS * STG)
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ u64 desc_sw128(u32 a) {
    return (u64)((a & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)64 << 32) | ((u64)1 << 62); }
__device__ __forceinline__ void mbar_wait(u32 b, u32 parity) {
    u32 ok;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                     : "=r"(ok) : "r"(b), "r"(parity) : "memory");
    } while (!ok);
}
WGMMA_MACRO

extern "C" __global__ void __launch_bounds__(NT, 1) rkx(const __grid_constant__ TMap xm,
        const unsigned char* __restrict__ wp, float* __restrict__ out, int* __restrict__ gbar, int T) {
    extern __shared__ __align__(1024) unsigned char smraw[];
    const u32 base = (smem_u32(smraw) + 1023) & ~1023u, fullb = base + OFF_BAR, emptyb = fullb + 8 * NS;
    const int g = blockIdx.x, tt = blockIdx.y, s = blockIdx.z, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int kb0 = (s * 128) / S, nk = ((s + 1) * 128) / S - kb0;
    if (tid == 0) {
        for (int q = 0; q < NS; q++) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(fullb + 8 * q) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(emptyb + 8 * q), "r"(NWG * 4) : "memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == NWG * 4) {  // producer
        if (lane == 0) {
            u64 pw, px;
            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
            asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
            for (int i = 0; i < nk; i++) {
                const int q = i % NS;
                if (i >= NS) mbar_wait(emptyb + 8 * q, ((i / NS) - 1) & 1);
                const u32 st = base + q * STG, fb = fullb + 8 * q;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"(STG) : "memory");
#pragma unroll
                for (int w = 0; w < NWG; w++)
                    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                                 :: "r"(st + w * 16384), "l"(wp + ((size_t)(g * NWG + w) * 128 + kb0 + i) * 16384), "r"(16384),
                                    "r"(fb), "l"(pw) : "memory");
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
                             " [%0], [%1, {%2, %3}], [%4], %5;"
                             :: "r"(st + WSTG), "l"(&xm), "r"((kb0 + i) * 64), "r"(tt * NBT), "r"(fb), "l"(px) : "memory");
            }
        }
        return;
    }
    if (warp == NWG * 4 + 1) {  // helper: clear this CTA's share of the output, then the grid-wide barrier
#if RM == 0
        const int nct = gridDim.x * gridDim.y * gridDim.z;
        const int cid = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
        const int n4 = T * 64, per = (n4 + nct - 1) / nct, i0 = cid * per, i1 = min(n4, i0 + per);
        for (int i = i0 + lane; i < i1; i += 32) ((float4*)out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        __syncwarp();
        if (lane == 0) {
            int old, v;
            asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(gbar) : "memory");
            const int target = (old / nct + 1) * nct;
#if BOUND
            int it = 0;
            do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(gbar) : "memory"); } while (v < target && ++it < (1 << 22));
#else
            do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(gbar) : "memory"); } while (v < target);
#endif
        }
        __syncwarp();
        asm volatile("bar.arrive 1, %0;" :: "r"(NCT + 32) : "memory");
#endif
        return;
    }
    // consumers: warpgroup wg (64 W rows), warp wl within it
    const int wg = warp >> 2, wl = warp & 3;
    float d[NBT / 2];
#pragma unroll
    for (int j = 0; j < NBT / 2; j++) d[j] = 0.f;
    for (int i = 0; i < nk; i++) {
        const int q = i % NS;
        mbar_wait(fullb + 8 * q, (i / NS) & 1);
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        const u32 st = base + q * STG;
        const u64 dh = desc_sw128(st + wg * 16384), dl = desc_sw128(st + wg * 16384 + 8192), dx = desc_sw128(st + WSTG);
#pragma unroll
        for (int k = 0; k < 4; k++) {
            WG_SS(d, dh + 2 * k, dx + 2 * k);
            WG_SS(d, dl + 2 * k, dx + 2 * k);
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");  // stage i - 1's wgmmas are done
        if (i > 0 && lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(emptyb + 8 * ((i - 1) % NS)) : "memory");
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    asm volatile("bar.sync 2, %0;" :: "r"(NCT) : "memory");  // every consumer is done with the ring: stage over it
    float* tile = (float*)(smraw + (base - smem_u32(smraw)));
    const int r0 = 64 * wg + 16 * wl + (lane >> 2), c0 = 2 * (lane & 3);
#pragma unroll
    for (int j = 0; j < NBT / 8; j++) {
        tile[(8 * j + c0) * TROW + r0] = d[4 * j];
        tile[(8 * j + c0 + 1) * TROW + r0] = d[4 * j + 1];
        tile[(8 * j + c0) * TROW + r0 + 8] = d[4 * j + 2];
        tile[(8 * j + c0 + 1) * TROW + r0 + 8] = d[4 * j + 3];
    }
#if RM == 0
    asm volatile("bar.sync 1, %0;" :: "r"(NCT + 32) : "memory");  // the staging and the helper's grid barrier
    for (int i = tid; i < NBT * (WROWS / 4); i += NCT) {
        const int tl = i / (WROWS / 4), c = 4 * (i % (WROWS / 4)), t = tt * NBT + tl;
        if (t < T) {
            const float4 v = *(const float4*)(tile + tl * TROW + c);
            asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                         :: "l"(out + (size_t)t * 256 + g * WROWS + c), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
        }
    }
#else
    asm volatile("bar.sync 2, %0;" :: "r"(NCT) : "memory");
    const size_t cta = ((size_t)blockIdx.z * gridDim.y + tt) * gridDim.x + g;
    for (int i = tid; i < NBT * (WROWS / 4); i += NCT) {
        const int tl = i / (WROWS / 4), c = 4 * (i % (WROWS / 4));
        *(float4*)(out + (cta * NBT + tl) * WROWS + c) = *(const float4*)(tile + tl * TROW + c);
    }
#endif
}
"""


def _rk_bucket(m):
    for b in (128, 256):
        if _RK_LO[b] <= m <= b:
            return b
    return None


def _rk_run(x, st):
    t = x.shape[0]
    fn, smem, nt, (nwg, nbt, s, ns) = st["fn"][_rk_bucket(t)]
    ntt = (t + nbt - 1) // nbt
    out = torch.empty((t, 256), dtype=torch.float32, device=x.device)
    launch(fn, (4 // nwg, ntt, s), (nt,), smem, [TMap(x, (64, nbt)), ptr(st["wp"]), ptr(out),
                                                 ptr(st["cnt"][(nwg, nbt, s, ntt)]), ctypes.c_int(t)])
    return out


def _rk_prepare(state):
    router = state["router"].contiguous()
    st = {"wp": _rtw_pack(router, 32), "cnt": {}, "fn": {}}
    gen = torch.Generator(device=router.device).manual_seed(1105)
    for b, cfg in sorted(RK_TABLE.items()):
        nwg, nbt, s, ns = cfg
        try:
            smem = ns * (16384 * nwg + nbt * 128) + 16 * ns + 1024
            nt = nwg * 128 + 64
            fn = compile_module(_RK_SRC.replace("WGMMA_MACRO", _rtw_macro(nbt)), "rkx.cu",
                                [f"-DNWG={nwg}", f"-DNBT={nbt}", f"-DS={s}", f"-DNS={ns}", "-DRM=0", "-DBOUND=1"],
                                arch="sm_90a").function("rkx", smem=smem)
            ntts = sorted({(m + nbt - 1) // nbt for m in range(_RK_LO[b], b + 1)})
            if not _rtr_occupancy_ok(fn, nt, smem, (4 // nwg) * max(ntts) * s):  # grid barrier: one resident wave
                print(f"rkx: bucket {b} not resident in one wave; previous path kept")
                continue
            for ntt in ntts:  # one counter per grid size: the barrier's generation arithmetic needs a fixed CTA count
                st["cnt"].setdefault((nwg, nbt, s, ntt), torch.zeros(64, dtype=torch.int32, device=router.device))
            st["fn"][b] = (fn, smem, nt, cfg)
            for t in sorted({_RK_LO[b], (_RK_LO[b] + b) // 2, b}):  # self-test the bucket's ends and middle, twice
                x = torch.randn((t, 8192), generator=gen, device=router.device).to(torch.bfloat16)
                yd = x.double() @ router.double().T
                for _ in range(2):
                    o = _rk_run(x, st)
                    torch.cuda.synchronize()
                    e = ((o.double() - yd).norm() / yd.norm()).item()
                    if not e < 2e-5:
                        raise RuntimeError(f"self-test m {t}: rel err {e:.3e}")
        except Exception as ex:  # noqa: BLE001
            print(f"rkx: bucket {b} disabled ({type(ex).__name__}: {str(ex)[:300]})")
            st["fn"].pop(b, None)
    return st


_rk_prev_prepare, _rk_prev_kernel_fn = prepare, kernel_fn


def prepare(weights):
    state = _rk_prev_prepare(weights)
    try:
        state["rkx"] = _rk_prepare(state) if RK_TABLE else None
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        print(f"rkx: section disabled ({type(e).__name__}: {str(e)[:200]})")
        state["rkx"] = None
    return state


def kernel_fn(data, state):
    cfg = data["config"]
    x = data["x"]
    st = state.get("rkx")
    if st is not None and cfg["layer"] == "router" and x.is_contiguous() and x.shape[1] == 8192:
        if _rk_bucket(x.shape[0]) in st["fn"]:
            return _rk_run(x, st)
    return _rk_prev_kernel_fn(data, state)


# proj-v32-1104 round 6: fresh CUTLASS collective-builder instantiation.
# API references: NVIDIA BSD examples 48 and 49. No competitor source imported.
# W [N,K] is A; x [tokens,K] is B in CUTLASS's [N,K] stride convention.
# D [N,tokens] column-major is exactly the required [tokens,N] row-major output.
V32PP_TABLE = {("pooler", 256): 0}

_V32PP_CUDA = r'''
#include <cstdint>
#include <vector>
#include <stdexcept>
#include <string>
#include <cuda_runtime.h>
#include <cuda.h>
#include <memory>
#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/kernel/tile_scheduler_params.h"
#include "cutlass/util/packed_stride.hpp"
using namespace cute;
using BF = cutlass::bfloat16_t;
using RM = cutlass::layout::RowMajor;
using CM = cutlass::layout::ColumnMajor;

template<int R, int T> struct PP {
  using Tile = Shape<Int<R>, Int<T>, _64>;
  using Cluster = Shape<_1, _1, _1>;
  using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, Tile, Cluster,
      cutlass::epilogue::collective::EpilogueTileAuto, float, float,
      BF, CM, 8, BF, CM, 8, cutlass::epilogue::TmaWarpSpecialized>::CollectiveOp;
  using Main = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
      BF, RM, 8, BF, CM, 8, float, Tile, Cluster,
      cutlass::gemm::collective::StageCountAutoCarveout<sizeof(typename Epi::SharedStorage)>,
      cutlass::gemm::KernelTmaWarpSpecializedPingpong>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<
      Shape<int,int,int,int>, Main, Epi, cutlass::gemm::PersistentScheduler>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
  static void check(cutlass::Status s, const char* where) {
    if (s != cutlass::Status::kSuccess)
      throw std::runtime_error(std::string(where) + ": " + cutlassGetStatusString(s));
  }
  static typename Gemm::Arguments args(int64_t w, int64_t x, int64_t y,
                                       int n, int m, int k, int sm_count) {
    auto sa = cutlass::make_cute_packed_stride(typename Kernel::StrideA{}, {n,k,1});
    auto sb = cutlass::make_cute_packed_stride(typename Kernel::StrideB{}, {m,k,1});
    auto sd = cutlass::make_cute_packed_stride(typename Kernel::StrideD{}, {n,m,1});
    cutlass::KernelHardwareInfo hw{};
    hw.device_id = 0;
    hw.sm_count = sm_count;
    typename Gemm::Arguments a{
        cutlass::gemm::GemmUniversalMode::kGemm, {n,m,k,1},
        {reinterpret_cast<const BF*>(w), sa, reinterpret_cast<const BF*>(x), sb},
        {{1.f,0.f}, nullptr, sd, reinterpret_cast<BF*>(y), sd}, hw};
    using Raster = cutlass::gemm::kernel::detail::PersistentTileSchedulerSm90Params::RasterOrderOptions;
    // AlongN makes token tiles adjacent for each W-row block (swap-AB N = tokens).
    a.scheduler.raster_order = Raster::AlongN;
    a.scheduler.max_swizzle_size = 1;
    return a;
  }
  static void run(int64_t w, int64_t x, int64_t y, int n, int m, int k,
                  int64_t stream, int64_t workspace, int64_t capacity, int sm_count) {
    auto a = args(w,x,y,n,m,k,sm_count);
    if (Gemm::get_workspace_size(a) > size_t(capacity))
      throw std::runtime_error("insufficient prepared CUTLASS workspace");
    Gemm op;
    check(op.can_implement(a), "can_implement");
    auto s = reinterpret_cast<cudaStream_t>(stream);
    check(op.initialize(a,reinterpret_cast<void*>(workspace),s), "initialize");
    check(op.run(s), "run");
  }
  static std::vector<int64_t> info() {
    return {R,T,64,1,1,Kernel::SharedStorageSize,Main::DispatchPolicy::Stages,Kernel::MaxThreadsPerBlock};
  }
};
void v32pp_run(int64_t w, int64_t x, int64_t y, int64_t n, int64_t m, int64_t k,
               int64_t variant, int64_t stream, int64_t workspace, int64_t capacity, int64_t sm_count) {
  if (variant == 0) PP<128,64>::run(w,x,y,n,m,k,stream,workspace,capacity,sm_count);
  else if (variant == 1) PP<128,128>::run(w,x,y,n,m,k,stream,workspace,capacity,sm_count);
  else if (variant == 2) PP<64,128>::run(w,x,y,n,m,k,stream,workspace,capacity,sm_count);
  else throw std::runtime_error("invalid v32pp variant");
}
std::vector<int64_t> v32pp_info(int64_t variant) {
  if (variant == 0) return PP<128,64>::info();
  if (variant == 1) return PP<128,128>::info();
  if (variant == 2) return PP<64,128>::info();
  throw std::runtime_error("invalid v32pp variant");
}
using FixedPP = PP<128,64>;
struct PreparedPP {
  FixedPP::Gemm op;
  using ReplaceAddress = CUresult (*)(CUtensorMap*, void*);
  ReplaceAddress replace_address = nullptr;
  int64_t last_x;
  PreparedPP(int64_t w, int64_t x, int64_t y, int n, int m, int k,
             int64_t stream, int64_t workspace, int64_t capacity, int sm_count): last_x(x) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult query;
    auto err = cudaGetDriverEntryPointByVersion("cuTensorMapReplaceAddress", &fn, 12000,
                                               cudaEnableDefault, &query);
    if (err != cudaSuccess || query != cudaDriverEntryPointSuccess || !fn)
      throw std::runtime_error("cuTensorMapReplaceAddress lookup failed");
    replace_address = reinterpret_cast<ReplaceAddress>(fn);
    if ((w | x | y) % 16 != 0) throw std::runtime_error("16-byte TMA alignment required");
    auto a = FixedPP::args(w,x,y,n,m,k,sm_count);
    if (FixedPP::Gemm::get_workspace_size(a) > size_t(capacity))
      throw std::runtime_error("insufficient prepared workspace");
    FixedPP::check(op.can_implement(a), "prepare can_implement");
    FixedPP::check(op.initialize(a,reinterpret_cast<void*>(workspace),
                                reinterpret_cast<cudaStream_t>(stream)), "prepare initialize");
  }
  void run(int64_t x, int64_t stream) {
    // Only the base address changes for fresh activations; no descriptor encoding,
    // workspace reset, initialize(), input copy or extra GPU launch occurs here.
    if (x % 16 != 0) throw std::runtime_error("unaligned activation");
    if (x != last_x) {
      auto& params = const_cast<FixedPP::Gemm::Params&>(op.params());
      auto* descriptor = const_cast<CUtensorMap*>(params.mainloop.tma_load_b.get_tma_descriptor());
      if (replace_address(descriptor,reinterpret_cast<void*>(x)) != CUDA_SUCCESS)
        throw std::runtime_error("activation descriptor address replacement failed");
      last_x = x;
    }
    FixedPP::check(op.run(reinterpret_cast<cudaStream_t>(stream)), "prepared run");
  }
};
int64_t v32pp_create(int64_t w,int64_t x,int64_t y,int64_t n,int64_t m,int64_t k,
                    int64_t stream,int64_t workspace,int64_t capacity,int64_t sm_count) {
  return reinterpret_cast<int64_t>(new PreparedPP(w,x,y,n,m,k,stream,workspace,capacity,sm_count));
}
void v32pp_prepared_run(int64_t handle,int64_t x,int64_t stream) {
  reinterpret_cast<PreparedPP*>(handle)->run(x,stream);
}
void v32pp_destroy(int64_t handle) { delete reinterpret_cast<PreparedPP*>(handle); }

'''

_V32PP_CPP = r'''
#include <cstdint>
#include <vector>
void v32pp_run(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t);
std::vector<int64_t> v32pp_info(int64_t);
int64_t v32pp_create(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t);
void v32pp_prepared_run(int64_t,int64_t,int64_t);
void v32pp_destroy(int64_t);
'''
_V32PP_EXT = None
_V32PP_COMPILE_SECONDS = None


def _v32pp_extension():
    global _V32PP_EXT, _V32PP_COMPILE_SECONDS
    if _V32PP_EXT is None:
        import importlib.util
        import time
        from pathlib import Path
        from torch.utils.cpp_extension import load_inline
        fi = importlib.util.find_spec("flashinfer")
        if fi is None or fi.origin is None:
            raise RuntimeError("flashinfer CUTLASS headers unavailable")
        root = Path(fi.origin).parent / "data" / "cutlass"
        if not (root / "include/cutlass/cutlass.h").is_file():
            raise RuntimeError(f"missing bundled CUTLASS headers: {root}")
        t = time.monotonic()
        _V32PP_EXT = load_inline(
            name="okc_proj_v32_1104_pp6_" + hashlib.sha256(_V32PP_CUDA.encode()).hexdigest()[:12],
            cpp_sources=_V32PP_CPP, cuda_sources=_V32PP_CUDA,
            functions=["v32pp_run", "v32pp_info", "v32pp_create", "v32pp_prepared_run", "v32pp_destroy"],
            extra_include_paths=[str(root / "include"), str(root / "tools/util/include")],
            extra_cflags=["-O3", "-DNDEBUG", "-std=c++20"],
            extra_cuda_cflags=["-O3", "-DNDEBUG", "-std=c++20", "--expt-relaxed-constexpr",
                              "-gencode=arch=compute_90a,code=sm_90a", "-Xptxas=-v"],
            with_cuda=True, verbose=True)
        _V32PP_COMPILE_SECONDS = time.monotonic() - t
    return _V32PP_EXT


class _V32PPOp:
    def __init__(self, ext, handle):
        self.ext, self.handle = ext, handle

    def __del__(self):
        if getattr(self, "handle", 0):
            self.ext.v32pp_destroy(self.handle)
            self.handle = 0


def _v32pp_build(w, m, variant):
    assert variant == 0, "r6 is fixed 128x64x64, cluster 1"
    ext = _v32pp_extension()
    assert w.dtype == torch.bfloat16 and w.is_contiguous() and m in (128,256)
    x = torch.empty((m,w.shape[1]),device=w.device,dtype=torch.bfloat16)
    out = torch.empty((m,w.shape[0]),device=w.device,dtype=torch.bfloat16)
    workspace = torch.empty(1 << 20,device=w.device,dtype=torch.uint8)
    sm_count = torch.cuda.get_device_properties(w.device).multi_processor_count
    handle = ext.v32pp_create(w.data_ptr(),x.data_ptr(),out.data_ptr(),w.shape[0],m,w.shape[1],
        torch.cuda.current_stream().cuda_stream,workspace.data_ptr(),workspace.numel(),sm_count)
    return dict(ext=ext,w=w,m=m,n=w.shape[0],k=w.shape[1],variant=variant,
                workspace=workspace,sm_count=sm_count,dummy_x=x,out=out,op=_V32PPOp(ext,handle))


def _v32pp_run(x, st):
    out = torch.empty((st["m"], st["n"]), device=x.device, dtype=torch.bfloat16)
    st["ext"].v32pp_run(st["w"].data_ptr(), x.data_ptr(), out.data_ptr(), st["n"], st["m"], st["k"], st["variant"],
                        torch.cuda.current_stream().cuda_stream, st["workspace"].data_ptr(), st["workspace"].numel(),
                        st["sm_count"])
    return out


_v32pp_previous_prepare, _v32pp_previous_kernel_fn = prepare, kernel_fn


def prepare(weights):
    state = _v32pp_previous_prepare(weights)
    state["v32pp"] = {key:_v32pp_build(state["dense"][key[0]],key[1],variant)
                      for key,variant in V32PP_TABLE.items()}
    return state


def kernel_fn(data, state):
    cfg,x = data["config"],data["x"]
    st = state["v32pp"].get((cfg["layer"],cfg["m"]))
    if st is not None and x.is_contiguous():
        return _v32pp_run(x,st)
    return _v32pp_previous_kernel_fn(data,state)

V32PP_TABLE = {('pooler', 256): 0}
