# okc: problem=muse_attention_decode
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
"""SGLang's decoder layer for Muse Spark Open, as one H200 runs it under TP8/EP8, at SGLang commit
a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f (MuseSpark1xDecoderLayer.forward), with the same modules:

  qkv_gate projection              bf16_gemm_dispatch (cuBLAS on H200)
  FusedQKNorm (Triton)             per-head RMSNorm of q and k, read from the fused projection,
                                   with the interleaved RoPE fused in on sliding layers
  cache store, q to FP8            as FlashAttentionBackend and set_kv_buffer do for an FP8 cache
                                   (cast, then the store_cache JIT kernel at the step's rows)
  flash_attn_with_kvcache (FA3)    paged, causal, window (2047, 0) on sliding layers
  FusedRMSNormGate (JIT)           per-head output norm x sigmoid(gate)
  o projection                     bf16_gemm_dispatch; then the all-reduce (identity here)
  FusedPostNormResidualPreNorm     post-attention norm + residual gate + pre-FFN norm (JIT);
                                   it also writes the FP32 router input up to 8 tokens
  router                           FP32 F.linear up to 8 tokens, above that two BF16 GEMMs
                                   on a hi/lo split of the weight (MuseSpark1xRouter); on a
                                   side stream, overlapping the pooler
  FusedMuseSparkRouting (JIT)      sigmoid, biased top-8, renormalize (on the side stream)
  pooler                           bf16_gemm_dispatch, replicated on every GPU
  pre-expert norm                  MuseSpark1xRMSNorm (F.rms_norm)
  experts                          moe_align_block_size, two moe_wna16_marlin_gemm (W4A16),
                                   silu_and_mul, Triton post-expert norm weighted sum
                                   (MuseSpark1xFp4Experts._forward_marlin); then the
                                   all-reduce (identity here)
  unpooler                         up to 8 tokens, this GPU's 1/8 slice of the weight, then
                                   the all-gather (identity here: zeros in the other columns);
                                   above that, the whole weight (bf16_gemm_dispatch)
  FusedPostNormResidualPreNorm     post-FFN norm + residual gate + the next layer's pre-attention
                                   norm (JIT)

Differs from SGLang:
  * The step's positions, cache rows, FA3 lengths and FA3 scheduler metadata come in with the
    inputs; SGLang builds them once per step for all layers.
  * All-reduces are the identity; the all-gather is a zero pad of the unpooler's output."""

from typing import TypedDict

import types

import torch
import torch.nn.functional as F
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sgl_kernel.scalar_type import scalar_types
from torch import nn
import triton
import triton.language as tl
from triton.experimental import gluon
import triton.experimental.gluon.language as gl
from triton.experimental.gluon.language.nvidia.ampere import mma_v2
from triton.experimental.gluon.language.nvidia.ampere import async_copy as gcp
from triton.experimental.gluon.language.nvidia.ampere import mbarrier as gmbar
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared, warpgroup_mma
from triton.experimental.gluon.language.nvidia.hopper import mbarrier as hmbar, tma as htma  # TMA-fed _w2
from triton.experimental.gluon.language.nvidia.hopper import warpgroup_mma_wait
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor as _GTD
from triton.tools.tensor_descriptor import TensorDescriptor as _TTD  # TMA-fed swap GEMM

from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
    _post_expert_norm_weighted_sum_kernel,
)
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.muse_spark_layers import (
    MuseSpark1xNormPreservingResidualConnection,
    MuseSpark1xRMSNorm,
    MuseSpark1xRMSNormWithInputScale,
)
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl


class Weights(TypedDict):
    qkv_gate: torch.Tensor            # bfloat16 [2304, 8192]: q 16x64, k 2x64, v 2x64, output gate 16x64
    o: torch.Tensor                   # bfloat16 [8192, 1024]
    attn_residual_gate: torch.Tensor  # bfloat16 [8192], the post-attention residual gate's weight
    pre_ffn_norm: torch.Tensor        # bfloat16 [8192] (applied as 1 + w)
    router: torch.Tensor              # float32 [256, 8192]
    router_bias: torch.Tensor         # float32 [256], added to the scores only to choose experts
    pooler: torch.Tensor              # bfloat16 [4096, 8192]
    pre_expert_norm: torch.Tensor     # bfloat16 [4096] (applied as 1 + w)
    w13: torch.Tensor                 # uint8 [32, 8192, 2048]: this GPU's experts, gate then up rows, packed E2M1
    w13_sf: torch.Tensor              # float8_e4m3fn [32, 8192, 256]
    w13_gs: torch.Tensor              # float32 [32]
    w2: torch.Tensor                  # uint8 [32, 4096, 2048]
    w2_sf: torch.Tensor               # float8_e4m3fn [32, 4096, 256]
    w2_gs: torch.Tensor               # float32 [32]
    post_expert_norm: torch.Tensor    # bfloat16 [4096] (applied as 1 + w, before normalizing)
    unpooler: torch.Tensor            # bfloat16 [8192, 4096]; up to 8 tokens only rows 0-1023 (this GPU's slice)
    post_ffn_norm: torch.Tensor       # bfloat16 [8192] (applied as 1 + w, before normalizing)
    ffn_residual_gate: torch.Tensor   # bfloat16 [8192]
    next_pre_attn_norm: torch.Tensor  # bfloat16 [8192], the next layer's input norm (applied as 1 + w)


class Config(TypedDict):
    batch: int            # B sequences
    q_len: int            # L: 1 for decode, 8 for a verify block (causal inside it); 200-16384 on muse_prefill_layer
    tokens: int           # T = B * L, request-major
    hidden: int           # 8192
    num_q_heads: int      # 16 per GPU under TP8
    num_kv_heads: int     # 2
    head_dim: int         # 64
    page_size: int        # 1 in the scored cases (as SGLang serves Muse on H200), 64 in some tests
    window: int           # 2048 on sliding-window layers (a token and the 2,047 before it); 0 = all
    rope_theta: float     # 500000 on sliding-window layers (interleaved RoPE); 0 = no RoPE
    qk_scale_factor: float
    sm_scale: float       # 1/8
    kv_scale: float       # the cache scales' value: 1 in the scored cases (SGLang leaves them unset)
    n_experts: int        # 256
    top_k: int            # 8
    local_experts: int    # 32: this GPU computes experts local_start .. local_start + 31


class Inputs(TypedDict):
    stream: torch.Tensor      # float32 [T, 8192], the residual stream
    attn_input: torch.Tensor  # bfloat16 [T, 8192], the normalized stream (the previous layer's boundary wrote it)
    k_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    v_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    positions: torch.Tensor   # int64 [T], each new token's position
    cache_loc: torch.Tensor   # int64 [T], each new token's flat cache row
    cache_seqlens: torch.Tensor  # int32 [B], seq_lens + L
    cu_seqlens_q: torch.Tensor   # int32 [B+1], 0, L, 2L, ...
    scheduler_metadata: torch.Tensor | None  # int32, FA3's tile schedule on full-attention decode steps
    k_scale: torch.Tensor     # float32 [], key = e4m3 * k_scale
    v_scale: torch.Tensor     # float32 []
    page_table: torch.Tensor  # int32 [B, max_pages], physical page of each logical page (-1 unused)
    seq_lens: torch.Tensor    # int32 [B], cached tokens per request; the block starts at this position
    local_start: torch.Tensor # int32 [1], this GPU's first expert (a multiple of 32; its weights are w13[0], ...)
    config: Config


HIDDEN = 8192
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
FP8 = torch.float8_e4m3fn
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
D_EXPERT = 4096
UNPOOL_SLICE = HIDDEN // 8
# Programmatic dependent launch for this file's Triton kernels on SM90, as SGLang's kernels use.
_PDL = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9
_PDL_KW = {"USE_PDL": True, "launch_pdl": True} if _PDL else {}


ROPE_POSITIONS = 1 << 21
ROPE_THETA = 500_000.0


"""The NVRTC runtime: raw CUDA C++ compiled in-process and launched through the driver API, with no C++ build step.

Defines: compile_cubin, compile_module (cached per (source, options)), Module / Function, launch (cuLaunchKernelEx on
torch's current stream, optionally with PDL and a cluster shape), ptr, and the tensor-map wrappers TMap / TMapArray
(cuTensorMapEncodeTiled, passed by value).
Uses from other parts: torch (header.py).
Used by: every raw-CUDA kernel of the layer: g12g, g12r, g12mt, mk_experts, moe_cuda and its routing kernels, the
glue's finalize kernel.

How it works: libnvrtc (torch's pip copy first, so the toolchain matches torch's CUDA) compiles the source to a cubin
for sm_90a; libcuda loads it into torch's primary context and launches with cuLaunchKernelEx. Kernel arguments are
ctypes values in parameter order (a ctypes Structure for a by-value Params struct). Compiling happens in prepare();
the timed calls only launch, so they are CUDA-graph capturable.

Invariants: SM90 (sm_90a cubins); one process, one device (torch's current one).
"""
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


class TMapArray:
    """Tensor maps passed as one by-value array parameter (`const __grid_constant__ struct { TMap m[n]; }`)."""

    def __init__(self, maps):
        self.buf = (ctypes.c_ubyte * (128 * len(maps)))()
        for i, m in enumerate(maps):
            ctypes.memmove(ctypes.addressof(self.buf) + 128 * i, m.buf, 128)
"""config.py: the layer's per-stage tables, in the order kernel_fn runs the stages.

Every choice the dispatch makes is shape-only and lives here: which kernel serves a stage at a token count T (or, in
attention, at (layer kind, q_len class, batch)), and that launch's shape. Each table holds its final value, tuned on
the H200 at the scored shapes (experiments/simplify/SIMPLIFY.md's knob descent is folded in); off-grid token counts
take their bucket's entry (_tb, nearby.py). Kernel-internal constants (layouts, encodings, PTX, register splits) stay
with their kernels.
"""


# ---- token counts off the scored grid (_tb, nearby.py) and the attention batch thresholds
_SCORED_T = (1, 8, 16, 32, 128, 256)
NEARBY_T_BUCKETS = ((8, 8), (16, 16), (64, 32), (128, 128), (1 << 30, 256))  # ((upper, bucket), ...): first T <= upper
GLUON_DECODE_MIN_BATCH = 7  # full single-token decode: the custom kernels from this batch on (FA3 below)
VERIFY_FP8_MIN_BATCH = 8  # full verify blocks: verify_attention from this batch on (FA3 below)
B_FULL_MIN_BATCH = 16  # full single-token decode on pages other than 1: _b_full_attention from this batch on
# full layers at q_len 1 / 8 with at most this many requests take _s_full_attention (0 = off; q_len 1: see
# SMALL_FULL_MAX_BATCH_Q1)
SMALL_FULL_MAX_BATCH = 1
SMALL_FULL_MAX_BATCH_Q1 = 6  # full single-token decode: _s_full_attention up to this batch (None: SMALL_FULL_MAX_BATCH)


# ---- qkv projection
QKV_FOLD = {(8, 1)}  # (q_len class, batch) of sliding layers whose qkv split-K partials attention sums
# (N, K, M) -> (BN, BK, SPLIT, stages), from an H200 sweep. The 32-token pooler runs BN 64 / 4 stages (64 CTAs, the
# same K order, so bitwise the same output), chosen in the full layer, where it beats (32, 256, 1, 5) beside the
# side-stream router.
SWAP_CFG = {(2304, 8192, 8): (128, 128, 4, 5), (2304, 8192, 16): (128, 128, 4, 4), (2304, 8192, 32): (128, 128, 4, 5),
            (8192, 1024, 8): (64, 256, 1, 5), (8192, 1024, 16): (64, 128, 1, 5), (8192, 1024, 32): (64, 128, 1, 5),
            (4096, 8192, 8): (64, 128, 4, 3), (4096, 8192, 16): (32, 256, 1, 5), (4096, 8192, 32): (64, 256, 1, 4),
            (8192, 4096, 16): (64, 128, 1, 5), (8192, 4096, 32): (64, 128, 1, 5)}


# ---- attention, sliding layers
# Sliding q_len-1 batches that run sb_slide_decode (page size 1), and their launch shapes: bn: keys per tile; split:
# most splits per request (a CTA's chunk is whole tiles); wg: 1 QK as E4M3 wgmma, 2 QK as FP16 wgmma on the E4M3
# values (exact products); pt: the partial pushed to the merging CTA straight from the wgmma accumulator; p1: one
# tile's P^T buffer, reused; gm: 2 no cluster, the last-arriving split merges from global memory (at 32 the 8-CTA
# clusters would land on only 124 of 132 SMs), 0 a cluster of the request's splits merging over DSMEM.
SB_M = (1, 16, 32)
SB_CFG = {1: dict(bn=128, split=16, wg=2, pt=1, p1=0, gm=0),
          16: dict(bn=128, split=8, wg=2, pt=1, p1=0, gm=0),
          32: dict(bn=128, split=4, wg=1, pt=0, p1=1, gm=2)}
# Sliding q_len-1 batches whose qkv reduce lets attention launch before the reduce's own wait (_AD_RED_EARLY): at 16
# sb_slide_decode gathers its whole window into shared memory during the GEMM; at 32 off page 1, _fused_attn preloads
# its first K/V tile (FUSED_BATCH's pre 1).
SDEC_EARLYB = (16, 32)
# sv7 launch: the sliding verify batches kernel_fn routes here, and the tile geometry: keys per tile, splits per
# request (one 128-key tile each over the 2047-key window), row blocks per KV head (2: 32 query rows per CTA).
SV7_M = (1,)
SV7_CFG = dict(bn=128, split=16, nrb=2)
# Board-only: sv7's verify-1 kernel in the board's load order (_sv8_kernel, attn-sliding): every load that
# doesn't need seq_lens at entry, V by cp.async (0: _sv7_kernel).
SV8 = 1
SV7_P4 = 1  # sv7 / _sv8_kernel: the cluster push as st.async.v4, 16-byte pushes (mk_p4.py)
# _fused_attn's launch per (layer kind, q_len class): keys per tile, warps, pipeline stages, most splits per unit,
# units per SM targeted, QK in E4M3 (qk8), row blocks per head block; `small` applies at batch <= 4, `big` from
# big_min_batch on, then FUSED_BATCH's per-batch entries.
FUSED_CFG = {
    ("sliding", 1): dict(block_n=128, warps=4, stages=2, max_split=16, per_sm=4, qk8=False,
                         small=dict(warps=8, max_split=32, per_sm=64, prefetch=True),
                         big=dict(max_split=8, stages=3), big_min_batch=32),
    ("sliding", 8): dict(block_n=64, warps=4, stages=3, max_split=8, per_sm=4, row_blocks=1,
                         small=dict(block_n=128, stages=2, max_split=16, row_blocks=4, qk8=False, prefetch=True),
                         big=dict(max_split=4), big_min_batch=32),
}
# Per-(kind, q_len class, batch) overrides of FUSED_CFG, applied after its small / big entries. pre: the first K/V
# tile loads before the PDL wait (2: its V half after it); prefetch: page-table rows one tile ahead; pdl: PDL above
# batch 1 too (the kernel waits for the producer first, so only the launch overlaps the previous kernel's tail);
# stages 1 at decode 16: no register spills.
FUSED_BATCH = {("sliding", 1, 1): {"pre": 2}, ("sliding", 8, 1): {"pre": 2},
               ("sliding", 8, 16): {"prefetch": True}, ("sliding", 8, 32): {"prefetch": True},
               ("sliding", 1, 16): {"stages": 1, "pdl": True},
               ("sliding", 1, 32): {"pdl": True, **({"pre": 1} if 32 in SDEC_EARLYB else {})}}
# (kind, q_len class, batch) -> rows per CTA of _fa_merge_kernel, which then merges _fused_attn's split partials
# instead of its last-arriving split.
SEP_MERGE = {("sliding", 8, 16): 8, ("sliding", 8, 32): 8}


# ---- attention, full layers
# Launch shapes. split: splits per request ({batch: splits}, the largest key not above the batch; "fill": one CTA per
# SM, SMs // batch splits, at most 32); stages: K/V ring depth (128-key tiles); vst: V^T ring depth; lr / ir / cr:
# registers of the transposer, issuer and consumer warp groups; p_shift: log2 of P's scale before E4M3; pst:
# page-table tiles staged ahead in shared memory; pm: the splits merged by _ad_merge_gate (else by the last-arriving
# split); trig: the batches at which the next kernel launches at this one's start (its CTAs take SMs as this grid's
# tail frees them; its own wait still orders it after this grid).
AD_CFG = dict(split={1: "fill", 16: 8, 32: 4}, stages=3, vst=2, lr=104, ir=64, cr=128, p_shift=8, pst=4, pm=0,
              trig=(16, 32))  # batch >= 7
AD_B1_CFG = dict(split=128, stages=5, vst=3, lr=104, ir=64, cr=128, p_shift=8, pst=2, pm=1,
                 trig=(), bal=1, mpdl=1, tend=1)  # batch 1: 128 balanced splits, _ad_merge_gate launched at their end
# Launch shapes. hpc: KV heads per CTA (2: one CTA reads whole 128-byte cache rows); split: splits per request (a
# number, or {batch: splits}: the largest key not above the batch); stages: K/V ring depth (128-key tiles); vst: V^T
# ring depth; lr / cr: registers of the loader and consumer warp groups; mreg: the launch's register cap (default
# from cr); p_shift: log2 of P's scale before E4M3; qreg: Q in registers as S's A operand (else from shared memory);
# eq: the consumers wait for the projection and build Q, the loader streams from launch; kf: the async-proxy fence
# PTX requires between K's cp.async writes (generic proxy) and wgmma's reads (async proxy): 1 after each K wait, 4 K
# of tile t+2 acquired and fenced right after step t's wgmma wait (nothing in flight: free at 4 stages, ATTN.md part
# 6), 0 none in the tile loop; lean: CTAs of the balanced kernel (0: the split kernel; or {batch: CTAs}); l1s: the
# softmax row sums on the tensor cores (P x ones beside P V: no FADD trees, P used once, l the sum of the E4M3 weights
# O is built from).
AV_CFG = dict(hpc=2, split={1: 32, 16: 8, 32: 4}, stages=4, vst=1, lr=104, cr=168, p_shift=8, qreg=False, eq=0,
              kf=4, lean={16: 0, 32: 0}, l1s=1, spl=2, ir=48, oskip=1, icx=3)  # spl: the split loader (issuer + transposer groups), non-lean kernel only  # batch >= 8
AV_B1_CFG = dict(hpc=1, split=128, stages=2, vst=2, lr=80, cr=168, mreg=128, p_shift=8, qreg=True, eq=1, kf=1,
                 lean=0, l1s=1, bal=1, mpdl=1, tend=1)  # batch 1: 128 balanced splits of one KV head, 2 CTAs per SM
# (q_len, batch) of the small-batch full layers whose merge applies the output norm-gate itself; the partition kernel
# and the merge then launch with PDL, the merge letting the o projection launch before its own wait.
MERGE_GATE = {(1, 1), (8, 1)}
SMALL_FULL_PARTITIONS = {1: 128, 8: 128}  # q_len -> splits at batch < 16 (measured on the H200)


# ---- o projection
# (layer kind, q_len class, batch) -> BN of _oproj_pre (its weight slice in shared memory before the PDL wait; 64: one
# warpgroup, wgmma M = 64); missing: _dense
OPRE = {("full", 1, 32): 64, ("full", 1, 16): 64, ("sliding", 1, 1): 64, ("sliding", 8, 1): 64, ("full", 1, 1): 64,
        ("full", 8, 1): 64, ("sliding", 1, 16): 64, ("sliding", 1, 32): 64}


# ---- boundaries
# The cluster kernel's cluster size per boundary and token count; other token counts keep the module's own call.
BOUNDARY_CLUSTER = {"attn": {1: 16, 8: 16, 16: 16, 32: 16}, "ffn": {1: 16, 8: 16, 16: 16, 32: 16}}
# bnd_rows' rows per CTA per (boundary, token count), taking precedence over BOUNDARY_CLUSTER.
BOUNDARY_ROWS = {("attn", 256): 2}


# ---- router and pooler
# The router's FP32 input up to this many tokens (g12r at one token); above it the boundary emits BF16 and the router
# runs as the split hi / lo BF16 GEMMs (router_hilo), as MuseSpark1xRouter does (8 tokens: +2-4% at [6] / [7])
ROUTER_FP32_MAX_TOKENS = 1
# Token counts whose pre-expert RMSNorm is split between the pooler and the experts' W13: the pooler writes
# bf16(p * w) and adds each token's sum of p^2 into state["pe_ssq"], W13 scales each token's accumulator column by its
# rstd, the post-expert finalize clears the sums. No norm kernel runs (+0.27% of score over a separate norm launch).
POOL_NORM_M = (8, 16, 32)
POOL_NORM_CFG = {8: (64, 256, 1, 5)}  # the pooler's (BN, BK, split, stages) at these counts (SWAP_CFG's is split-K)
POOL_TMA = {32: (64, 256, 4, 4)}  # tokens -> (BN, BK, stages, warps) of _pool_tma
POOL_TILED_PREP = ((64, 256),)  # (BN, BK) tile-major copies of the pooler weight that prepare() builds
G12_POOL_MT = {8: (8, 2, 1), 16: (8, 2, 1)}  # pooler: tokens -> (consumer warps, ring stages, x rounds loaded ahead)


# ---- experts
# Configuration per token bucket (_tb). 128 and 256 tokens run moe_cuda, so the 256 entries serve only nearby counts
# above 512 tokens (more than moe_cuda's 4096 pairs); one token runs mk_experts.
ENGINE_M = (8, 16, 32, 256)  # token buckets whose expert block runs on the engine
CU_M = (128, 256)  # token counts on moe_cuda (kernel_fn checks it before the engine's ENGINE_M)
GU_M = (8, 16, 32)  # token counts whose W13 uses the gate/up-paired (GU) copy
E5_GATHER = {8, 16, 32}  # token counts whose pooler writes k' order, so the producer gathers W13's rows (no pack)
ENG5_BMAX = {8: 8, 16: 16, 32: 32, 256: 32}  # rows per chunk at most (at 8 tokens an expert never gets more than 8)
ENG5_OCC = {8: 3, 16: 4, 32: 4, 256: 4}  # CTAs per SM
ENG5_MAXNREG = {8: 80, 16: 64, 32: 64, 256: 64}  # registers per thread of the CTA (the producer warpgroup takes 40)
ENG5_NS = {8: 4}  # ring stages; elsewhere as many as fit the occupancy (2-6)
ENG5_TP = {256: 2}  # 64-row weight tiles per item (default 1): two decode / wgmma chains share each activation block
ENG5_W2KS = {8: 2, 16: 2, 32: 2}  # W2 items split over K into FP32 parts, summed by the finalize (default 1)
ENG5_TAIL = {8: 1, 16: 2, 32: 2}  # the last n chunks' W2 items split once more over K (smaller items end the queue)
# buckets whose items walk their K blocks from a per-tile offset, so CTAs starting together don't read the same blocks
# in lockstep (FP32 sums in another order)
ENG5_KROT = (16,)
ENG5_G2 = (8, 16)  # buckets (with the gather) whose W2 items gather exactly their chunk's inter rows by cp.async
ENG5_S5 = (8, 16, 32)  # buckets that read the 5-bit scale planes (when engine_prepare could build them)
ENG5_WREGS = 40  # registers of the producer warpgroup (one working warp, three idle)


# ---- post-expert finalize
# token counts on the cluster finalize (pe_fin_k, glue.py); others run _post_expert_ws_pdl_kernel
FIN_CU_TS = (8, 16, 32)
# Threads per CTA by token count (4 columns each), else 128: BH = 512, an 8-CTA cluster at H = 4096. 256 (4-CTA
# clusters) at 16 tokens: there 8-CTA clusters launched with PDL behind the two expert streams' join lose ~3%.
FIN_CU_NT = {16: 256}
# pe_fin_k's load schedule (TRL) by token count; 3: ids, slot rows and routing weights in one load round after the
# PDL wait, the norm weight loaded before it, a relaxed exit arrive (bit-identical to the other schedules)
TG_FINL = {8: 3, 16: 3, 32: 3}


# ---- unpooler
# Up to this many tokens the unpooler runs on this GPU's slice and is all-gathered.
SLICED_UNPOOL_MAX_TOKENS = 8
UPRE = {8: (64, 4)}  # tokens -> (BN, KS) of the unpooler slice preloaded before the wait
G12W_UNPOOL_T = (32,)  # token counts whose unpooler runs on g12w
G12_UNPOOL_MT = {16: (64, 64, 512, 8, 2, 1)}  # unpooler: tokens -> (R, SB, KW, consumer warps, ring stages, x ahead)
# BLOCK_N, BLOCK_K, SPLIT_K (= cluster size), num_warps (4: the DSMEM copy assumes 128 threads), num_stages
B3CL_UNPOOL8 = (64, 256, 4, 4, 4)  # unpooler slice (1024 rows) at 2-8 tokens: 16 tiles x 4-CTA clusters
# =====================================================================================================================
# glue.py: the small kernels between the big stages.
# - _qk_norm_rope_fp8_store_kernel: q/k RMSNorm (+ RoPE), q to FP8 and the K/V store, for the full layers the custom
#   attention kernels don't take (paged caches, other batch sizes; tests and nearby shapes).
# - The post-expert finalize, the expert outputs' RMSNorm (1 + w) and weighted sum over the 8 slots:
#   - pe_fin_k (src/cuda/fin_cu.cu), a thread-block-cluster kernel at 8-32 tokens (4-7 µs);
#   - SGLang's _post_expert_ws_pdl_kernel elsewhere (128 / 256 and off-grid counts; 6-7 µs at 256, ids and weights
#     loaded in one round, then every live row).
# - _rms_norm_local_ids_kernel: the pre-expert RMSNorm with this GPU's local expert ids, where the pooler's epilogue
#   and the CUDA kernel's pack don't apply it (off-grid token counts).
# Invariants: BF16 activations, FP32 accumulation, the norms' arithmetic as SGLang's (bit-identical where noted).
# Provenance: SGLang's _post_expert_norm_weighted_sum_kernel (Apache-2.0) and bigboateng's glue (MIT); the cluster
# finalize is ours.
# =====================================================================================================================
# ---- fused glue kernels (everything else stays SGLang's) ------------------------------------

@triton.jit
def _qk_norm_rope_fp8_store_kernel(QKV, POS, COS_SIN, Q8, KC, VC, LOC, KS, VS, eps, stride_qkv, n_rows,
                                   HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr,
                                   HAS_ROPE: tl.constexpr, SCALED: tl.constexpr, USE_PDL: tl.constexpr = False):
    """One (token, head) row per lane: per-head RMS norm of q and k (+ interleaved RoPE on sliding
    layers) exactly as FusedQKNorm, then q -> FP8 (FA3's input), k and v -> FP8 cache rows at
    cache_loc (as k.to(fp8) / v.to(fp8) + store_cache). Replaces 5 kernels with 1."""
    if USE_PDL:  # as SGLang's SM90 kernels: wait for the producer, then let the next kernel launch
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    HEADS: tl.constexpr = HQ + 2 * HKV
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < n_rows
    cols = tl.arange(0, D)
    mask = row_mask[:, None] & (cols < D)[None, :]
    token = rows // HEADS
    head = rows % HEADS
    is_q = head < HQ
    is_k = (head >= HQ) & (head < HQ + HKV)
    is_v = head >= HQ + HKV
    src = token.to(tl.int64) * stride_qkv + head * D
    raw = tl.load(QKV + src[:, None] + cols[None, :], mask=mask, other=0.0)
    x = raw.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
    x = x * rstd[:, None]
    if HAS_ROPE:
        x = x.to(tl.bfloat16).to(tl.float32)
        xp = tl.load(QKV + src[:, None] + (cols ^ 1)[None, :], mask=mask, other=0.0).to(tl.float32)
        xp = (xp * rstd[:, None]).to(tl.bfloat16).to(tl.float32)
        pos = tl.load(POS + token, mask=row_mask, other=0).to(tl.int64)
        freq = cols // 2
        cos = tl.load(COS_SIN + pos[:, None] * D + freq[None, :], mask=mask, other=1.0)
        sin = tl.load(COS_SIN + pos[:, None] * D + D // 2 + freq[None, :], mask=mask, other=0.0)
        is_even = (cols % 2 == 0)[None, :]
        x = tl.where(is_even, x * cos - xp * sin, xp * sin + x * cos)
    x = x.to(tl.bfloat16).to(tl.float32)  # q and k leave the norm as BF16
    x = tl.where(is_v[:, None], raw.to(tl.float32), x)
    if SCALED:  # k / k_scale and v / v_scale on BF16 tensors round to BF16 before the FP8 cast
        ks = tl.load(KS)
        vs = tl.load(VS)
        x = tl.where(is_k[:, None], (x / ks).to(tl.bfloat16).to(tl.float32), x)
        x = tl.where(is_v[:, None], (x / vs).to(tl.bfloat16).to(tl.float32), x)
    x8 = x.to(tl.float8e4nv)
    q_dst = tl.where(is_q, (token * HQ + head) * D, 0)
    tl.store(Q8 + q_dst[:, None] + cols[None, :], x8, mask=mask & is_q[:, None])
    loc = tl.load(LOC + token, mask=row_mask, other=0).to(tl.int64)
    kv_head = tl.where(is_v, head - HQ - HKV, head - HQ)
    dst = loc * (HKV * D) + kv_head * D
    tl.store(KC + dst[:, None] + cols[None, :], x8, mask=mask & is_k[:, None])
    tl.store(VC + dst[:, None] + cols[None, :], x8, mask=mask & is_v[:, None])


def _qk_norm_fp8_store(qkv, data, cfg, cos_sin):
    tokens = cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    q8 = torch.empty((tokens, hq, d), dtype=FP8, device=qkv.device)
    n_rows = tokens * (hq + 2 * hkv)
    # Two values per thread: with four or more FP8 values per thread this Triton build packs the
    # contiguous FP8 store wrongly on SM89 (bytes 0-1 of each 4-byte group are garbage).
    block_m = 4 if n_rows < 1024 else 8
    rope = bool(cfg["rope_theta"])
    _qk_norm_rope_fp8_store_kernel[(triton.cdiv(n_rows, block_m),)](
        qkv, data["positions"], cos_sin, q8, data["k_cache"], data["v_cache"], data["cache_loc"],
        data["k_scale"], data["v_scale"], RMS_EPS, qkv.stride(0), n_rows,
        HQ=hq, HKV=hkv, D=d, BLOCK_M=block_m, HAS_ROPE=rope, SCALED=cfg["kv_scale"] != 1.0, num_warps=block_m, **_PDL_KW)
    return q8


# ---- SGLang's _post_expert_norm_weighted_sum_kernel (fused_post_expert_norm_weighted_sum_triton.py),
# body verbatim, plus PDL (as in the one-token GEMV) so the PDL-launched unpooler that follows can launch early ----
@triton.jit
def _post_expert_ws_pdl_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    ids_ptr,
    TOPK: tl.constexpr,
    H: tl.constexpr,
    eps,
    APPLY_NORM: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    WEIGHT_FIRST: tl.constexpr,
    HAS_IDS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    KS: tl.constexpr = 1,
    HOIST: tl.constexpr = False,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    tok = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    if HAS_WEIGHT:
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    acc = tl.zeros([BLOCK_H], dtype=tl.float32)

    if HOIST:  # Ids and routing weights in one load round, then every live row in one
        tl.static_assert(APPLY_NORM and HAS_WEIGHT and WEIGHT_FIRST and HAS_IDS and TOPK == 8 and KS == 1)
        i0 = tl.load(ids_ptr + tok * TOPK + 0) >= 0
        i1 = tl.load(ids_ptr + tok * TOPK + 1) >= 0
        i2 = tl.load(ids_ptr + tok * TOPK + 2) >= 0
        i3 = tl.load(ids_ptr + tok * TOPK + 3) >= 0
        i4 = tl.load(ids_ptr + tok * TOPK + 4) >= 0
        i5 = tl.load(ids_ptr + tok * TOPK + 5) >= 0
        i6 = tl.load(ids_ptr + tok * TOPK + 6) >= 0
        i7 = tl.load(ids_ptr + tok * TOPK + 7) >= 0
        s0 = tl.load(s_ptr + tok * TOPK + 0).to(tl.float32)
        s1 = tl.load(s_ptr + tok * TOPK + 1).to(tl.float32)
        s2 = tl.load(s_ptr + tok * TOPK + 2).to(tl.float32)
        s3 = tl.load(s_ptr + tok * TOPK + 3).to(tl.float32)
        s4 = tl.load(s_ptr + tok * TOPK + 4).to(tl.float32)
        s5 = tl.load(s_ptr + tok * TOPK + 5).to(tl.float32)
        s6 = tl.load(s_ptr + tok * TOPK + 6).to(tl.float32)
        s7 = tl.load(s_ptr + tok * TOPK + 7).to(tl.float32)
        x0 = tl.load(x_ptr + (tok * TOPK + 0) * H + offs, mask=mask & i0, other=0.0)
        x1 = tl.load(x_ptr + (tok * TOPK + 1) * H + offs, mask=mask & i1, other=0.0)
        x2 = tl.load(x_ptr + (tok * TOPK + 2) * H + offs, mask=mask & i2, other=0.0)
        x3 = tl.load(x_ptr + (tok * TOPK + 3) * H + offs, mask=mask & i3, other=0.0)
        x4 = tl.load(x_ptr + (tok * TOPK + 4) * H + offs, mask=mask & i4, other=0.0)
        x5 = tl.load(x_ptr + (tok * TOPK + 5) * H + offs, mask=mask & i5, other=0.0)
        x6 = tl.load(x_ptr + (tok * TOPK + 6) * H + offs, mask=mask & i6, other=0.0)
        x7 = tl.load(x_ptr + (tok * TOPK + 7) * H + offs, mask=mask & i7, other=0.0)
        if i0:
            y = x0.to(tl.float32) * w
            var = tl.sum(y * y, axis=0) / H
            y = y * tl.rsqrt(var + eps)
            acc += y * s0
        if i1:
            y = x1.to(tl.float32) * w
            var = tl.sum(y * y, axis=0) / H
            y = y * tl.rsqrt(var + eps)
            acc += y * s1
        if i2:
            y = x2.to(tl.float32) * w
            var = tl.sum(y * y, axis=0) / H
            y = y * tl.rsqrt(var + eps)
            acc += y * s2
        if i3:
            y = x3.to(tl.float32) * w
            var = tl.sum(y * y, axis=0) / H
            y = y * tl.rsqrt(var + eps)
            acc += y * s3
        if i4:
            y = x4.to(tl.float32) * w
            var = tl.sum(y * y, axis=0) / H
            y = y * tl.rsqrt(var + eps)
            acc += y * s4
        if i5:
            y = x5.to(tl.float32) * w
            var = tl.sum(y * y, axis=0) / H
            y = y * tl.rsqrt(var + eps)
            acc += y * s5
        if i6:
            y = x6.to(tl.float32) * w
            var = tl.sum(y * y, axis=0) / H
            y = y * tl.rsqrt(var + eps)
            acc += y * s6
        if i7:
            y = x7.to(tl.float32) * w
            var = tl.sum(y * y, axis=0) / H
            y = y * tl.rsqrt(var + eps)
            acc += y * s7
    for k in tl.static_range(0 if HOIST else TOPK):  # The loop is the HOIST block's when on
        base = (tok * TOPK + k) * H
        live = True
        if HAS_IDS:
            live = tl.load(ids_ptr + tok * TOPK + k) >= 0
        if live:
            if KS > 1:  # W2's KS FP32 partials, summed and rounded as W2's BF16 output
                x = tl.zeros([BLOCK_H], dtype=tl.float32)
                for s in tl.static_range(KS):
                    x += tl.load(x_ptr + base * KS + s * H + offs, mask=mask, other=0.0)
                x = x.to(tl.bfloat16).to(tl.float32)
            else:
                x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)

            if APPLY_NORM:
                if HAS_WEIGHT and WEIGHT_FIRST:
                    y = x * w
                    var = tl.sum(y * y, axis=0) / H
                    y = y * tl.rsqrt(var + eps)
                elif HAS_WEIGHT:
                    var = tl.sum(x * x, axis=0) / H
                    y = x * tl.rsqrt(var + eps) * w
                else:
                    var = tl.sum(x * x, axis=0) / H
                    y = x * tl.rsqrt(var + eps)
            else:
                y = x

            s = tl.load(s_ptr + tok * TOPK + k).to(tl.float32)
            acc += y * s

    tl.store(out_ptr + tok * H + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


# ---- post-expert finalize at FIN_CU_TS's token counts (config.py): one thread-block cluster per token (pe_fin_k,
# CUDA via NVRTC). The token's H / BH CTAs each load their BH-column chunk of every live slot once, publish per-slot
# partial sums of squares in shared memory, read the cluster's partials over DSMEM (one cluster barrier) and combine
# their chunk from registers. Element math as SGLang's finalize (BF16-rounded W2 sum, x * w, * rstd, fma(., s, acc)
# in slot order, BF16 store); only the sum of squares is added in another order (chunk partials). FIN_CU_NT sets
# the threads per CTA, TG_FINL the load schedule.
TG_PE = True  # _post_expert_ws_pdl_kernel: ids and routing weights in one load round, then every live row in one
_FIN_CU_FNS = {}
_FIN_CU_SRC = r"""
#define NW (NT / 32)
#define BH (NT * 4)
#define CL (HH / BH)

__device__ __forceinline__ float bf_lo(unsigned v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf_hi(unsigned v) { return __uint_as_float(v & 0xffff0000u); }
__device__ __forceinline__ unsigned f2bf(float f) {
    unsigned short h;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return (unsigned)h;
}
__device__ __forceinline__ unsigned smem_addr(const void* p) {
    unsigned a;
    asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
    return a;
}

extern "C" __global__ void __launch_bounds__(NT) pe_fin_k(
        const float* __restrict__ xf, const unsigned short* __restrict__ xb, const unsigned short* __restrict__ w,
        const float* __restrict__ s, const int* __restrict__ ids, unsigned short* __restrict__ out,
        float* __restrict__ z, int zn, float eps) {
    __shared__ float wpart[NW][TOPK];
    __shared__ float cpart[TOPK];
    __shared__ float rs[TOPK];
    const int c = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int e0 = c * BH + tid * 4;
    float wf[4];
    {
#if TRL
        // Ours (tricks): a volatile load stays before the wait (ptxas sank the plain .nc load below ACQBULK)
        uint2 v;
        asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(w + e0));
#else
        const uint2 v = *reinterpret_cast<const uint2*>(w + e0);  // constant weights: before the PDL wait
#endif
        wf[0] = bf_lo(v.x); wf[1] = bf_hi(v.x); wf[2] = bf_lo(v.y); wf[3] = bf_hi(v.y);
    }
#if TRL >= 4
    // Ours (glue): the ids and routing weights are the route's (side stream, complete before the expert kernel
    // began), not the producer's: load them before the wait, where they overlap its flush. Volatile, so ptxas keeps
    // them above ACQBULK.
    int id[TOPK];
    float sw[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; k++) {
        asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(id[k]) : "l"(ids + tok * TOPK + k));
        asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(sw[k]) : "l"(s + tok * TOPK + k));
    }
#endif
#if PDL
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
#if TRL
    // Ours (tricks): one load round after the wait. The ids, every slot's row (all P rows exist; a non-local row is
    // read and then dropped by a select, never multiplied) and the routing weights don't depend on each other, so
    // they are issued together instead of ids -> rows (behind id >= 0) -> weights (after the cluster barriers).
#if TRL < 4
    int id[TOPK];
    float sw[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; k++) { id[k] = ids[tok * TOPK + k]; sw[k] = s[tok * TOPK + k]; }
#endif
    float y[TOPK][4], ss[TOPK];
#if KS > 1
    float4 pr[TOPK][KS];
#pragma unroll
    for (int k = 0; k < TOPK; k++)
#pragma unroll
        for (int sp = 0; sp < KS; sp++)
            pr[k][sp] = (TRL < 3 || id[k] >= 0)  // Ours (glue): from TRL 3 on, the live slots' rows only
                ? *reinterpret_cast<const float4*>(xf + (size_t)(tok * TOPK + k) * HH * KS + (size_t)sp * HH + e0)
                : make_float4(0.f, 0.f, 0.f, 0.f);
#else
    uint2 rv[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; k++)  // Ours (glue): from TRL 3 on, the live slots' rows only
        rv[k] = (TRL < 3 || id[k] >= 0) ? *reinterpret_cast<const uint2*>(xb + (size_t)(tok * TOPK + k) * HH + e0)
                                         : make_uint2(0u, 0u);
#endif
    if (zn > 0 && c == 0 && tok == 0)  // POOL_NORM_M: every W13 has read the pooler's sums of squares
        for (int i = tid; i < zn; i += NT) z[i] = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; k++) {
        float x[4] = {0.f, 0.f, 0.f, 0.f};
        {
#if KS > 1
            float t[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int sp = 0; sp < KS; sp++) {  // W2's FP32 partials in split order, rounded as W2's BF16 output
                t[0] += pr[k][sp].x; t[1] += pr[k][sp].y; t[2] += pr[k][sp].z; t[3] += pr[k][sp].w;
            }
#pragma unroll
            for (int i = 0; i < 4; i++) x[i] = id[k] >= 0 ? __uint_as_float(f2bf(t[i]) << 16) : 0.f;
#else
            x[0] = id[k] >= 0 ? bf_lo(rv[k].x) : 0.f; x[1] = id[k] >= 0 ? bf_hi(rv[k].x) : 0.f;
            x[2] = id[k] >= 0 ? bf_lo(rv[k].y) : 0.f; x[3] = id[k] >= 0 ? bf_hi(rv[k].y) : 0.f;
#endif
        }
#else
    if (zn > 0 && c == 0 && tok == 0)  // POOL_NORM_M: every W13 has read the pooler's sums of squares
        for (int i = tid; i < zn; i += NT) z[i] = 0.f;
    int id[TOPK];
    float y[TOPK][4], ss[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; k++) id[k] = ids[tok * TOPK + k];
#pragma unroll
    for (int k = 0; k < TOPK; k++) {
        float x[4] = {0.f, 0.f, 0.f, 0.f};
        if (id[k] >= 0) {
            const size_t base = (size_t)(tok * TOPK + k) * HH;
#if KS > 1
#pragma unroll
            for (int sp = 0; sp < KS; sp++) {  // W2's FP32 partials in split order, rounded as W2's BF16 output
                const float4 p = *reinterpret_cast<const float4*>(xf + base * KS + (size_t)sp * HH + e0);
                x[0] += p.x; x[1] += p.y; x[2] += p.z; x[3] += p.w;
            }
#pragma unroll
            for (int i = 0; i < 4; i++) x[i] = __uint_as_float(f2bf(x[i]) << 16);
#else
            const uint2 v = *reinterpret_cast<const uint2*>(xb + base + e0);
            x[0] = bf_lo(v.x); x[1] = bf_hi(v.x); x[2] = bf_lo(v.y); x[3] = bf_hi(v.y);
#endif
        }
#endif
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            y[k][i] = x[i] * wf[i];
            a = fmaf(y[k][i], y[k][i], a);
        }
        ss[k] = a;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
#pragma unroll
        for (int k = 0; k < TOPK; k++) ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], off);
    if (lane == 0)
#pragma unroll
        for (int k = 0; k < TOPK; k++) wpart[wid][k] = ss[k];
    __syncthreads();
    if (tid < TOPK) {
        float a = 0.f;
#pragma unroll
        for (int q = 0; q < NW; q++) a += wpart[q][tid];
        cpart[tid] = a;
    }
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (tid < TOPK * CL) {  // slot k's partial from cluster rank q, summed over the group's CL lanes
        const int k = tid / CL, q = tid % CL;
        unsigned ra;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(smem_addr(&cpart[k])), "r"(q));
        float v;
        asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(ra) : "memory");
#pragma unroll
        for (int off = CL / 2; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (q == 0) {
            float r;
            asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(v / (float)HH + eps));
            rs[k] = r;
        }
    }
#if TRL  // Ours (tricks): this arrive only keeps CTAs alive while peers read them; the reads were consumed already
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#else
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");  // done reading the cluster's partials
#endif
    __syncthreads();
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < TOPK; k++)
        if (id[k] >= 0) {
#if TRL
            const float r = rs[k], sk = sw[k];
#else
            const float r = rs[k], sk = s[tok * TOPK + k];
#endif
#pragma unroll
            for (int i = 0; i < 4; i++) acc[i] = fmaf(y[k][i] * r, sk, acc[i]);
        }
    uint2 o;
    o.x = f2bf(acc[0]) | (f2bf(acc[1]) << 16);
    o.y = f2bf(acc[2]) | (f2bf(acc[3]) << 16);
    *reinterpret_cast<uint2*>(out + (size_t)tok * HH + e0) = o;
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // no CTA leaves while its partials are read
}
"""


def _fin_cu_arch():
    major, minor = torch.cuda.get_device_capability()
    return "sm_90a" if (major, minor) == (9, 0) else f"sm_{major}{minor}"


def _fin_cu_fn(topk, ks, hidden, pdl, nt, trl):
    key = (topk, ks, hidden, nt, pdl, trl)
    if key not in _FIN_CU_FNS:
        opts = (f"-DTOPK={topk}", f"-DKS={ks}", f"-DHH={hidden}", f"-DNT={nt}", f"-DPDL={int(pdl)}", f"-DTRL={trl}")
        _FIN_CU_FNS[key] = compile_module(_FIN_CU_SRC, "pe_fin.cu", opts, arch=_fin_cu_arch()).function("pe_fin_k")
    return _FIN_CU_FNS[key]


def fin_cu_warmup(topk=8, hidden=4096):
    """Compile and load the cluster finalize's variants (NVRTC, driver) before any graph capture."""
    for ks in (1, 2):
        for pdl in (False, True):
            for nt in (128, 256):
                if hidden % (nt * 4) == 0 and hidden // (nt * 4) <= 8:
                    for trl in sorted(set(TG_FINL.values())):
                        _fin_cu_fn(topk, ks, hidden, pdl, nt, trl)


def _fin_cu_ok(y, topk_weights, norm_weight, local_ids, hidden, ks, zero):
    bh = FIN_CU_NT.get(local_ids.shape[0], 128) * 4
    return (hidden % bh == 0 and hidden // bh <= 8 and topk_weights.dtype == torch.float32
            and norm_weight.dtype == torch.bfloat16 and local_ids.dtype == torch.int32
            and y.dtype == (torch.float32 if ks > 1 else torch.bfloat16)
            and all(t.is_contiguous() for t in (y, topk_weights, norm_weight, local_ids))
            and (zero is None or (zero.dtype == torch.float32 and zero.is_contiguous())))


def _fin_cu(y, topk_weights, norm_weight, local_ids, out, tokens, topk, hidden, ks, zero):
    """The cluster finalize: grid (H / BH, tokens), clusters of H / BH CTAs along x."""
    pdl = bool(_PDL_KW)
    nt = FIN_CU_NT.get(tokens, 128)
    assert nt in (128, 256), f"FIN_CU_NT[{tokens}] = {nt}: only 128 / 256 are compiled (512 hangs the GPU)"
    cl = hidden // (nt * 4)
    null = ctypes.c_void_p(0)
    launch(_fin_cu_fn(topk, ks, hidden, pdl, nt, TG_FINL[tokens]), (cl, tokens), (nt,), 0,
           [ptr(y) if ks > 1 else null, ptr(y) if ks == 1 else null, ptr(norm_weight), ptr(topk_weights),
            ptr(local_ids), ptr(out), ptr(zero) if zero is not None else null,
            ctypes.c_int(0 if zero is None else zero.numel()), ctypes.c_float(POST_NORM_EPS)],
           pdl=pdl, cluster=(cl, 1, 1))
    return out


def _post_expert_weighted_sum_ks(y, topk_weights, norm_weight, local_ids, ks, zero=None):
    """y = W2's FP32 partials [tokens * TOPK, ks, H]; BF16 output as SGLang's; zero (POOL_NORM_M's sums of squares) is cleared."""
    tokens, topk = local_ids.shape
    hidden = y.shape[-1]
    out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=y.device)
    if tokens in FIN_CU_TS:  # the cluster finalize (a shape-only branch on T)
        if not _fin_cu_ok(y, topk_weights, norm_weight, local_ids, hidden, ks, zero):
            raise RuntimeError(f"post-expert finalize at {tokens} tokens: pe_fin_k's operand layout")
        return _fin_cu(y, topk_weights, norm_weight, local_ids, out, tokens, topk, hidden, ks, zero)
    assert zero is None
    _post_expert_ws_pdl_kernel[(tokens,)](
        y, norm_weight, topk_weights, out, local_ids, TOPK=topk, H=hidden, eps=POST_NORM_EPS,
        APPLY_NORM=True, HAS_WEIGHT=True, WEIGHT_FIRST=True, HAS_IDS=True,
        BLOCK_H=triton.next_power_of_2(hidden), num_warps=8, num_stages=2, KS=ks,
        HOIST=bool(TG_PE) and ks == 1 and topk == 8, **_PDL_KW)  # TG_PE
    return out


@triton.jit
def _rms_norm_local_ids_kernel(X, W, OUT, eps, IDS, LS, LOCAL, SORTED, EXPERT_IDS, NPOST, n_tok, block_size,
                               H: tl.constexpr, TOPK: tl.constexpr, N_EXP: tl.constexpr, N_LOCAL: tl.constexpr,
                               DO_ALIGN: tl.constexpr, NP: tl.constexpr, NB: tl.constexpr,
                               USE_PDL: tl.constexpr = False, LSOUT=0, DO_LS: tl.constexpr = False):
    """Programs 0..n_tok-1: pre-expert F.rms_norm(x, (H,), w, eps) for one token, plus its local expert
    ids ((ids - local_start) % 256, then SGLang's expert_map: 0-31 or -1). With DO_ALIGN, program
    n_tok also runs SGLang's single-CTA moe_align_small_numel algorithm (same "+1 offset" buckets,
    num_experts = 257) on those local ids, replacing its separate launch."""
    if USE_PDL:  # as SGLang's SM90 kernels: wait for the producer, then let the next kernel launch
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0)
    if DO_ALIGN:
        if row == n_tok:
            numel = n_tok * TOPK
            offs_p = tl.arange(0, NP)
            mask_p = offs_p < numel
            gid = tl.load(IDS + offs_p, mask=mask_p, other=0)
            rel = (gid - tl.load(LS) + N_EXP) % N_EXP
            lid = tl.where(rel < N_LOCAL, rel, -1)
            bucket = tl.where(mask_p, (lid + 1).to(tl.int32), N_EXP + 1)
            same = (bucket[None, :] == bucket[:, None]) & mask_p[None, :] & mask_p[:, None]
            earlier = offs_p[None, :] < offs_p[:, None]
            rank = tl.sum((same & earlier).to(tl.int32), axis=1)
            cnt = tl.sum(same.to(tl.int32), axis=1)
            padded_cnt = ((cnt + block_size - 1) // block_size) * block_size
            is_rep = (rank == 0) & mask_p
            smaller_rep = (bucket[None, :] < bucket[:, None]) & is_rep[None, :]
            excl = tl.sum(smaller_rep.to(tl.int32) * padded_cnt[None, :], axis=1)
            total = tl.sum(tl.where(is_rep, padded_cnt, 0), axis=0)
            tl.store(NPOST, total.to(tl.int32))
            offs_b = tl.arange(0, NB)
            block_start = offs_b * block_size
            in_range = ((block_start[:, None] >= excl[None, :]) & (block_start[:, None] < (excl + padded_cnt)[None, :])
                        & is_rep[None, :])
            eid = tl.sum(in_range.to(tl.int32) * (bucket[None, :] - 1), axis=1)
            tl.store(EXPERT_IDS + offs_b, eid.to(tl.int32), mask=block_start < total)
            n_fill = (total + NP - 1) // NP
            for it in range(n_fill):
                f_offs = it * NP + offs_p
                tl.store(SORTED + f_offs, tl.full([NP], 0, tl.int32) + numel, mask=f_offs < total)
            tl.debug_barrier()
            tl.store(SORTED + excl + rank, offs_p.to(tl.int32), mask=mask_p)
            return
    if DO_LS:  # local_start into the one-token path's slot buffer (saves a separate device-to-device copy)
        if row == 0:
            tl.store(LSOUT, tl.load(LS))
    offs = tl.arange(0, H)
    x = tl.load(X + row * H + offs).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / H + eps)
    tl.store(OUT + row * H + offs, (x * rstd * tl.load(W + offs).to(tl.float32)).to(tl.bfloat16))
    k = tl.arange(0, TOPK)
    ids = tl.load(IDS + row * TOPK + k)
    rel = (ids - tl.load(LS) + N_EXP) % N_EXP
    tl.store(LOCAL + row * TOPK + k, tl.where(rel < N_LOCAL, rel, -1))


def _rms_norm_local_ids(x, w, eps, topk_ids, local_start, ls_out=None):
    """The pre-expert RMSNorm (x * rstd * w, BF16) and this GPU's local expert ids (global id - local_start, -1 when
    the expert lives elsewhere), in one launch: (normed x, local ids, None)."""
    out = torch.empty_like(x)
    local = torch.empty_like(topk_ids, dtype=torch.int32)
    n_tok = x.shape[0]
    numel = topk_ids.numel()
    # the kernel's alignment outputs (Marlin's block sort, DO_ALIGN) are off: their pointers alias `local`
    _rms_norm_local_ids_kernel[(n_tok,)](
        x, w, out, eps, topk_ids, local_start, local, local, local, local, n_tok, 1,
        H=x.shape[1], TOPK=topk_ids.shape[1], N_EXP=N_EXPERTS, N_LOCAL=LOCAL_EXPERTS, DO_ALIGN=False,
        NP=triton.next_power_of_2(max(numel, 2)), NB=2, num_warps=4,
        LSOUT=ls_out if ls_out is not None else local_start, DO_LS=ls_out is not None, **_PDL_KW)
    return out, local, None


# =====================================================================================================================
# router_hilo.py: the router at 2-256 tokens. SGLang's MuseSpark1xRouter computes it as two BF16 GEMMs on a hi / lo
# split of the FP32 weight; here one launch does both products with FP32 accumulation, split-K over 8-32 CTAs per
# column tile, on the side stream beside the pooler (5.5-9 µs). Tiles by token count (an H200 sweep).
# =====================================================================================================================
# ---- one-launch split-K router for T > 8 (BF16 hi + lo of the FP32 router, FP32 accumulation) ----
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


"""Full-attention fallbacks: split-KV attention over the paged FP8 KV cache, for the full-layer shapes the FP8-wgmma
kernels (attn_verify.py, attn_decode.py) don't take.

What it computes
    The attention of a full (global) layer for queries that `_qk_norm_fp8_store` has already normed and stored as
    E4M3 (q8 [T, 16, 64]): partial attention per (token or request, KV head, split of the cached keys), then an exact
    log-sum-exp merge of the splits. Output [T, 16, 64] BF16 before the output norm-gate, or after it (see below).
    - `_b_full_attention`: single-token decode over 64 splits, `_full_partition_kernel` + `_merge_full_kernel`.
    - `_s_full_attention`: small batches over SMALL_FULL_PARTITIONS splits. `_full_partition_kernel` at q_len 1, or
      `_verify_partition_kernel` at q_len 8: one [8 tokens x 8 query heads, 64] tile per (request, KV head, split),
      so a key block is read once for the whole draft, with the causal mask applied per row. Then
      `_merge_vec_kernel`, one program per query head over all its splits at once; or, when kernel_fn passes qkv
      (the (q_len, batch) pairs in MERGE_GATE), `_merge_gate_kernel`, which also applies the output RMSNorm x
      sigmoid(gate), so the result is the attention block's output.

Where it runs (experiments/clean/LIVE.md)
    No scored shape. These are the fallbacks behind kernel_fn's full-layer dispatch: page size 64 (test 1: decode
    batch 1, test 8 and nearby 38: verify), full decode at batch 2-6 (nearby 1, 3, 18) and page 64 at batch >= 16
    (`_b_full_attention`, nearby 34). The other full shapes off page 1 or off the GQA / head-dim geometry go to FA3.

Technique
    FlashDecoding: at small batch the 2 KV heads of a request give too few programs, so the cache is split into up
    to 128 key ranges and the partials are merged exactly. Each program streams 128-key blocks through FP16 tensor-
    core dots (E4M3 K / V converted to FP16, exact) with an FP32 online softmax. The verify tile kernel packs the
    draft's 8 tokens x 8 query heads into the 64 rows of one MMA tile per KV head, reading each key once instead of
    once per token. `_merge_gate_kernel` folds the output norm-gate into the merge (one launch fewer) and issues its
    partial and gate loads with the LSE load, ahead of the reductions; with PDL the o projection launches as soon as
    the merge starts. No judge number: the scored batch-1 shapes they once served moved to attn_decode.py /
    attn_verify.py.

Invariants
    Any page size (page-table walk per key), E4M3 KV cache with per-tensor scales, FP16 operands from E4M3 (exact),
    P rounded to FP16, FP32 softmax and accumulation, BF16 output. 16 query heads in 2 KV-head groups, head_dim 64.

Provenance
    `_full_partition_kernel`, `_merge_full_kernel`, `_b_full_attention`, `_verify_partition_kernel`,
    `_merge_vec_kernel` and `_s_full_attention` derive from team bigboateng's judged solution
    (https://github.com/operatorstack/open-kernel-challenge-solutions), MIT License; `_merge_gate_kernel` and the
    PDL launches are ours (the bubbles session).


    MIT License

    Copyright (c) 2026 bigboateng

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

Uses from other parts: `_PDL_KW`, RMS_EPS (header). Used by: kernel_fn (layer.py), `_sfmb` (nearby.py).
"""


@triton.jit
def _full_partition_kernel(Q, K, V, PT, POS, KS, VS, PART, LSE,
                          HQ: tl.constexpr, HK: tl.constexpr, L: tl.constexpr,
                          PAGE: tl.constexpr, PT_STRIDE: tl.constexpr,
                          SCALE: tl.constexpr, GROUP: tl.constexpr,
                          NS: tl.constexpr, SP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                          USE_PDL: tl.constexpr = False):
    if USE_PDL:  # let the merge launch now (its own wait covers this grid), then wait for q
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    token = tl.program_id(0)
    kvhead = tl.program_id(1)
    split = tl.program_id(2)
    batch = token // L
    gh = tl.arange(0, BM)
    qheads = kvhead * GROUP + gh
    d = tl.arange(0, 64)
    pos = tl.load(POS + token).to(tl.int32)
    first = split * SP
    part_base = ((token * HK + kvhead) * NS + split) * GROUP
    if first <= pos:
        query = tl.load(Q + (token * HQ + qheads[:, None]) * 64 + d[None, :],
                        mask=(gh < GROUP)[:, None], other=0.0).to(tl.float16)
        count = tl.minimum(SP, pos - first + 1)
        maximum = tl.full((BM,), -float('inf'), tl.float32)
        denom = tl.full((BM,), 0.0, tl.float32)
        accum = tl.zeros((BM, 64), tl.float32)
        scale = SCALE * tl.load(KS)
        for block in range(tl.cdiv(count, BN)):
            logical = first + block * BN + tl.arange(0, BN)
            valid = logical <= pos
            physical = tl.load(PT + batch * PT_STRIDE + logical // PAGE, mask=valid, other=0).to(tl.int64)
            rows = physical * PAGE + logical % PAGE
            keys = tl.load(K + (rows[None, :] * HK + kvhead) * 64 + d[:, None],
                           mask=valid[None, :], other=0.0).to(tl.float16)
            logits = tl.dot(query, keys) * scale
            logits = tl.where(valid[None, :], logits, -float('inf'))
            next_max = tl.maximum(maximum, tl.max(logits, axis=1))
            alpha = tl.exp(maximum - next_max)
            probs = tl.exp(logits - next_max[:, None])
            denom = denom * alpha + tl.sum(probs, axis=1)
            values = tl.load(V + (rows[:, None] * HK + kvhead) * 64 + d[None, :],
                             mask=valid[:, None], other=0.0).to(tl.float16)
            accum = accum * alpha[:, None] + tl.dot(probs.to(tl.float16), values)
            maximum = next_max
        partial = accum * (tl.load(VS) / denom)[:, None]
        lse = maximum + tl.log(denom)
    else:
        partial = tl.zeros((BM, 64), tl.float32)
        lse = tl.full((BM,), -float('inf'), tl.float32)
    tl.store(PART + (part_base + gh[:, None]) * 64 + d[None, :], partial, mask=(gh < GROUP)[:, None])
    tl.store(LSE + part_base + gh, lse, mask=gh < GROUP)


@triton.jit
def _merge_full_kernel(PART, LSE, O, HQ: tl.constexpr, HK: tl.constexpr,
                         GROUP: tl.constexpr, BG: tl.constexpr, NS: tl.constexpr):
    token = tl.program_id(0)
    kvhead = tl.program_id(1)
    split = tl.arange(0, NS)
    gh = tl.arange(0, BG)
    d = tl.arange(0, 64)
    base = ((token * HK + kvhead) * NS + split[:, None]) * GROUP + gh[None, :]
    lse = tl.load(LSE + base, mask=gh[None, :] < GROUP, other=-float('inf'))
    maximum = tl.max(lse, axis=0)
    weights = tl.exp(lse - maximum[None, :])
    partial = tl.load(PART + base[:, :, None] * 64 + d[None, None, :],
                      mask=(gh[None, :, None] < GROUP), other=0.0)
    accum = tl.sum(partial * weights[:, :, None], axis=0)
    result = accum / tl.sum(weights, axis=0)[:, None]
    qheads = kvhead * GROUP + gh
    tl.store(O + (token * HQ + qheads[:, None]) * 64 + d[None, :], result, mask=(gh < GROUP)[:, None])


def _b_full_attention(q, data):
    """full_attention for single-token full-attention decode (64 partitions, then merge)."""
    cfg = data["config"]
    hq, hk, length = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["q_len"]
    tokens = cfg["batch"] * length
    group = hq // hk
    capacity = data["page_table"].shape[1] * cfg["page_size"]
    partitions = 64
    partition_tokens = triton.cdiv(capacity, partitions * 128) * 128
    out = torch.empty((tokens, hq, 64), device=q.device, dtype=torch.bfloat16)
    partial = torch.empty((tokens, hk, partitions, group, 64), device=q.device, dtype=torch.float32)
    lse = torch.empty((tokens, hk, partitions, group), device=q.device, dtype=torch.float32)
    _full_partition_kernel[(tokens, hk, partitions)](q, data["k_cache"], data["v_cache"],
        data["page_table"], data["positions"], data["k_scale"], data["v_scale"], partial, lse,
        hq, hk, length, cfg["page_size"], data["page_table"].stride(0),
        cfg["sm_scale"] * cfg["qk_scale_factor"], group, partitions, partition_tokens,
        max(16, triton.next_power_of_2(group)), 128, num_warps=4, num_stages=3)  # 3 stages (measured on the H200)
    _merge_full_kernel[(tokens, hk)](partial, lse, out, hq, hk, group,
        triton.next_power_of_2(group), partitions, num_warps=8)
    return out


# ---- full-attention verify blocks (q_len 8) as one 64-row tile per request and KV head ----
# _full_partition_kernel runs one program per token: at q_len 8 the 8 tokens of a request re-read the same
# keys. Here one program per (request, KV head, split) holds the request's L tokens x GROUP query heads as one
# [L * GROUP, 64] tile (64 rows at L = 8, GROUP = 8), reads each key block once, and masks per row: token t of the
# request attends to keys 0 .. positions[t] (causal within the draft). Same FP8 -> FP16 operands, FP32 softmax and
# scale handling as _full_partition_kernel; partials are written in its [token, KV head, split, group, 64] layout,
# so _merge_full_kernel merges them unchanged.
@triton.jit
def _verify_partition_kernel(Q, K, V, PT, POS, KS, VS, PART, LSE,
                             HQ: tl.constexpr, HK: tl.constexpr, L: tl.constexpr,
                             PAGE: tl.constexpr, PT_STRIDE: tl.constexpr,
                             SCALE: tl.constexpr, GROUP: tl.constexpr,
                             NS: tl.constexpr, SP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                             USE_PDL: tl.constexpr = False):
    if USE_PDL:  # let the merge launch now (its own wait covers this grid), then wait for q
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    batch = tl.program_id(0)
    kvhead = tl.program_id(1)
    split = tl.program_id(2)
    r = tl.arange(0, BM)
    t = r // GROUP
    g = r % GROUP
    live = t < L
    token = batch * L + t
    qheads = kvhead * GROUP + g
    d = tl.arange(0, 64)
    pos_row = tl.load(POS + token, mask=live, other=-1).to(tl.int32)
    pos = tl.load(POS + batch * L + L - 1).to(tl.int32)  # the request's last (largest) position
    first = split * SP
    part_row = ((token * HK + kvhead) * NS + split) * GROUP + g
    if first <= pos:
        query = tl.load(Q + (token[:, None] * HQ + qheads[:, None]) * 64 + d[None, :], mask=live[:, None], other=0.0)
        query = query.to(tl.float16)
        count = tl.minimum(SP, pos - first + 1)
        maximum = tl.full((BM,), -float('inf'), tl.float32)
        denom = tl.full((BM,), 0.0, tl.float32)
        accum = tl.zeros((BM, 64), tl.float32)
        scale = SCALE * tl.load(KS)
        for block in range(tl.cdiv(count, BN)):
            logical = first + block * BN + tl.arange(0, BN)
            valid = logical <= pos
            physical = tl.load(PT + batch * PT_STRIDE + logical // PAGE, mask=valid, other=0).to(tl.int64)
            rows = physical * PAGE + logical % PAGE
            keys = tl.load(K + (rows[None, :] * HK + kvhead) * 64 + d[:, None], mask=valid[None, :], other=0.0)
            keys = keys.to(tl.float16)
            logits = tl.dot(query, keys) * scale
            seen = logical[None, :] <= pos_row[:, None]
            logits = tl.where(seen, logits, -float('inf'))
            next_max = tl.maximum(maximum, tl.max(logits, axis=1))
            # a row whose keys all lie past its position in this block keeps -inf: guard the exponent base
            base = tl.where(next_max == -float('inf'), 0.0, next_max)
            alpha = tl.exp(maximum - base)
            probs = tl.exp(logits - base[:, None])
            denom = denom * alpha + tl.sum(probs, axis=1)
            values = tl.load(V + (rows[:, None] * HK + kvhead) * 64 + d[None, :], mask=valid[:, None], other=0.0)
            accum = accum * alpha[:, None] + tl.dot(probs.to(tl.float16), values.to(tl.float16))
            maximum = next_max
        some = denom > 0
        partial = accum * tl.where(some, tl.load(VS) / tl.where(some, denom, 1.0), 0.0)[:, None]
        lse = tl.where(some, maximum + tl.log(tl.where(some, denom, 1.0)), -float('inf'))
    else:
        partial = tl.zeros((BM, 64), tl.float32)
        lse = tl.full((BM,), -float('inf'), tl.float32)
    tl.store(PART + part_row[:, None] * 64 + d[None, :], partial, mask=live[:, None])
    tl.store(LSE + part_row, lse, mask=live)


@triton.jit
def _merge_vec_kernel(PART, LSE, O, HQ: tl.constexpr, HK: tl.constexpr, GROUP: tl.constexpr, NS: tl.constexpr):
    """One program per (token, KV head, grouped query head): all NS partials of that head in one [NS, 64] load
    (the streaming merge above is serial over the splits and only has tokens x HK programs)."""
    token = tl.program_id(0)
    kvhead = tl.program_id(1)
    g = tl.program_id(2)
    s = tl.arange(0, NS)
    d = tl.arange(0, 64)
    rows = ((token * HK + kvhead) * NS + s) * GROUP + g
    lse = tl.load(LSE + rows)
    maximum = tl.max(lse, axis=0)
    w = tl.exp(lse - maximum)
    part = tl.load(PART + rows[:, None] * 64 + d[None, :])
    result = tl.sum(part * w[:, None], axis=0) / tl.sum(w, axis=0)
    tl.store(O + (token * HQ + kvhead * GROUP + g) * 64 + d, result)


@triton.jit
def _merge_gate_kernel(PART, LSE, QKV, O, qkv_stride, eps, HQ: tl.constexpr, HK: tl.constexpr, GROUP: tl.constexpr,
                       NS: tl.constexpr, USE_PDL: tl.constexpr = False):
    """_merge_vec_kernel, then that head's output RMSNorm x sigmoid(gate) as _emit_pre does (the merged row rounded
    to BF16 first, as the merge's store): one launch instead of the merge and the norm-gate. The partials and the
    gate don't depend on the LSEs, so they load with them, ahead of the reductions."""
    if USE_PDL:  # let the o projection launch now (its own wait covers this grid), then wait
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    token = tl.program_id(0)
    kvhead = tl.program_id(1)
    g = tl.program_id(2)
    s = tl.arange(0, NS)
    d = tl.arange(0, 64)
    rows = ((token * HK + kvhead) * NS + s) * GROUP + g
    lse = tl.load(LSE + rows)
    qh = kvhead * GROUP + g
    part = tl.load(PART + rows[:, None] * 64 + d[None, :])
    gate = tl.load(QKV + token.to(tl.int64) * qkv_stride + (HQ + 2 * HK) * 64 + qh * 64 + d).to(tl.float32)
    maximum = tl.max(lse, axis=0)
    w = tl.exp(lse - maximum)
    o = (tl.sum(part * w[:, None], axis=0) / tl.sum(w, axis=0)).to(tl.bfloat16).to(tl.float32)
    o = o * tl.rsqrt(tl.sum(o * o, 0) / 64 + eps)
    o = o * tl.sigmoid(gate)
    tl.store(O + (token * HQ + qh) * 64 + d, o.to(tl.bfloat16))


SMALL_FULL_BN = 128


def _s_full_attention(q, data, partitions=None, qkv=None):
    """Full attention at small batch: the one-token split kernel (q_len 1) or the verify tile kernel (q_len 8)
    over `partitions` splits per request and KV head, then the vector merge (with qkv: the merge also applies the
    output RMSNorm x sigmoid(gate), and the result is the attention block's output)."""
    cfg = data["config"]
    hq, hk, length, batch = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["q_len"], cfg["batch"]
    tokens = batch * length
    group = hq // hk
    partitions = partitions or SMALL_FULL_PARTITIONS[length]
    capacity = data["page_table"].shape[1] * cfg["page_size"]
    partition_tokens = triton.cdiv(capacity, partitions * SMALL_FULL_BN) * SMALL_FULL_BN
    out = torch.empty((tokens, hq, 64), device=q.device, dtype=torch.bfloat16)
    partial = torch.empty((tokens, hk, partitions, group, 64), device=q.device, dtype=torch.float32)
    lse = torch.empty((tokens, hk, partitions, group), device=q.device, dtype=torch.float32)
    args = (q, data["k_cache"], data["v_cache"], data["page_table"], data["positions"], data["k_scale"],
            data["v_scale"], partial, lse, hq, hk, length, cfg["page_size"], data["page_table"].stride(0),
            cfg["sm_scale"] * cfg["qk_scale_factor"], group, partitions, partition_tokens)
    pkw = _PDL_KW if qkv is not None else {}
    if length == 1:
        _full_partition_kernel[(tokens, hk, partitions)](*args, max(16, triton.next_power_of_2(group)), SMALL_FULL_BN,
                                                         num_warps=4, num_stages=3, **pkw)
    else:
        _verify_partition_kernel[(batch, hk, partitions)](*args, max(16, triton.next_power_of_2(length * group)),
                                                          SMALL_FULL_BN, num_warps=4, num_stages=3, **pkw)
    if qkv is not None:  # merge + norm-gate in one launch
        _merge_gate_kernel[(tokens, hk, group)](partial, lse, qkv, out, qkv.stride(0), RMS_EPS, hq, hk, group, partitions,
                                                num_warps=4 if partitions <= 128 else 8, **_PDL_KW)
        return out
    _merge_vec_kernel[(tokens, hk, group)](partial, lse, out, hq, hk, group, partitions,
                                           num_warps=4 if partitions <= 128 else 8)
    return out


"""Dense projections at 8-32 tokens: swap-AB Triton GEMMs, with split-K into an FP32 buffer where it is faster.

What it computes. out = x @ W^T (x BF16 [M, K] with M = 8-32 tokens, W BF16 [N, K], FP32 accumulation, BF16 out) for
the projections that SWAP_CFG lists by (N, K, M). With so few tokens a normal tile would waste the MMA's M side, so the
tile is swapped: BN weight rows sit on the MMA's M side and the tokens, padded to BM (16 or 32), on its N side.
- split 1: _gemm_swap_kernel, one CTA per BN rows over the whole K.
- split S > 1 (qkv at 8-32 tokens, K = 8192): _gemm_swap_splitk_kernel writes S FP32 partials, then _splitk_reduce_g
  sums them in split order and rounds to BF16. The reduce brings the S partials in by cp.async, so none of them holds
  registers while in flight (the register version's loads were re-serialized by ptxas: a second dependent L2 trip).
Where it runs (LIVE.md): qkv at the 8-32-token shapes [2]-[7] (split 4), o at 8-32 tokens on the tests and nearby
cases. Callers: _gemm (attention part) through _gemm_swap; the bubble part's qkv partials launch
_gemm_swap_splitk_kernel directly. The configurations are from an H200 sweep.
PDL: every kernel waits for its producer, then lets its dependent launch. With _AD_RED_EARLY set (by kernel_fn
around the qkv projection when the attention kernel after it takes an early launch), the reduce lets the dependent
launch first; the dependent's own wait still covers the reduce.
Invariants: SM90; BF16 activations and weights, FP32 accumulation; the split-K sums are deterministic (fixed order).
"""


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
"""Full-layer verify attention on FP8 wgmma: the attention block of a full (global) layer for 8-token verify blocks,
end to end, at batch 1 and batch >= 8 on page size 1.

What it computes
    qkv [T, 2304] BF16 -> [T, 1024] BF16, the input of the o projection: RMSNorm of the queries and of the block's
    new keys (full layers have no RoPE), the new K / V rows stored to the E4M3 cache, attention over the request's
    cached keys plus the block's own keys (causal within the block), and the output RMSNorm x sigmoid(gate).
    - `_av_verify_kernel`: CTA (request, block of HPC KV heads, split of the cached keys). A loader warp group
      gathers 128-key tiles by cp.async into a K/V ring and transposes each V tile into a V^T ring; one consumer
      warp group per KV head runs S = Q K^T and O += P V as E4M3 wgmma with an FP32 online softmax and stores the
      split's partial (O, max, sum). `_av_merge_gate` merges the splits exactly and applies the norm-gate.
    - `_av_lean_kernel` (batch >= 32): P = 132 CTAs split the batch's concatenated tiles evenly instead of a fixed
      number of splits per request; a CTA's range can cross requests (one unit per request it touches, the ring
      running on across units). `_av_lmerge_gate` merges each request's slots.

Where it runs (experiments/clean/LIVE.md)
    Scored [7] (batch 1: AV_B1_CFG, 96 splits of one KV head, 2 CTAs per SM), [9] (batch 16: 8 splits, both KV
    heads per CTA) and [11] (batch 32: lean, 132 CTAs); nearby 27, 29, 33, 40, 47, 49, 53. kernel_fn routes here
    full verify at batch 1 or >= VERIFY_FP8_MIN_BATCH (8), page size 1, 16 query heads in 2 KV heads, head_dim 64;
    the rest takes attn_legacy_a.py's kernels or FA3.

Technique
    - The draft's 8 tokens x 8 query heads of a KV head are the 64 rows of one m64 wgmma tile, so each key is read
      once per KV head, and with HPC 2 one CTA reads whole 128-byte cache rows (both heads; 64-byte half rows gather
      at 2.5 TB/s against 3.6-3.9 for whole rows).
    - Q and K in E4M3 (FA3's FP8 path), P rounded to E4M3 for P V with its columns relabeled so the accumulator's
      register layout is the A operand's (no shuffles); V^T is built with conflict-free 16-byte loads and 32-bit
      stores through a key permutation (rho / sigma) instead of a transposing shuffle.
    - Half-pipelined consumer: P V of tile t and S of tile t+1 are issued together (`_av_hstep`).
    - Splits sized to fill the GPU, the merge in a separate light kernel launched early with PDL; batch 1 keeps two
      CTAs per SM with a 128-register cap; at 32 the balanced (lean) split removes the longest request's tail.
    Measured (forge H200, paired cold-L2 graph replays in the layer, experiments/attn/ATTN.md): the FP8 verify
    kernel against the FA3 path it replaced +0.93% of score ([11] ~+10%); the separate merge with PDL [9] 1.033 /
    [11] 1.018; lean at 32 [11] +1.4-2.0%, score +0.09-0.12%; batch 1 at 2 CTAs / SM [7] +2-3%, score +0.08-0.15%;
    the knob descent's vst 1 / Q from shared memory / no K fence [9] / [11] +0.5-1.1% each (SIMPLIFY.md).

Invariants
    SM90 (wgmma, cp.async, mbarriers, setmaxnreg, PDL). Page size 1, E4M3 KV cache with per-tensor scales, BF16
    activations, head_dim 64, 16 query heads in 2 KV heads, q_len 8. Q.K and P.V in E4M3 with FP32 accumulation,
    FP32 softmax over every key; the new cache rows are bit-identical to `_qk_norm_fp8_store`'s. Every K tile is
    fenced (fence.proxy.async) between its cp.async writes and the wgmma reads, as PTX requires: kf 1 after each K
    wait at batch 1, kf 4 a step ahead (while no wgmma is in flight, so free at 4 stages) at batch >= 8.

Provenance
    Ours (the attn session: experiments/attn/attn_verify*.py, ATTN.md parts 1, 2b, 6-8; the knob descent's values
    from the simplify session, experiments/simplify/SIMPLIFY.md), derived in structure from team bigboateng's
    `_g_full_verify` (the split merge and its RMSNorm x sigmoid(gate) epilogue, the m64 GQA x draft packing), from
    https://github.com/operatorstack/open-kernel-challenge-solutions, MIT License:

    MIT License

    Copyright (c) 2026 bigboateng

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

Uses from other parts: `_counter` (attn_fused.py), `_PDL_KW`, RMS_EPS (header). Used by: kernel_fn (layer.py).
"""

from triton.experimental.gluon.language.nvidia.hopper import warpgroup_mma_wait

BN_AV = 128

# V^T without shuffles. The loader gathers V rows into the ring in rho order (key bits 0 and 4 swapped) and reads a
# 128 x 64 tile with _AV_VLOAD: each thread 4 keys x 16 dims, conflict-free 16-byte loads. It stores them through
# _AV_VT_ALIAS, a view of the 128B-swizzled V^T [64, 128] buffer indexed by ring row: column k of V^T gets the key
# sigma(k) (sigma: key bits 1..3 rotated, see below), 4 consecutive columns per 32-bit store, conflict-free.
_AV_VLOAD = gl.DistributedLinearLayout(reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [16, 0], [8, 0]],
                                       lane_bases=[[2, 0], [4, 0], [1, 0], [32, 0], [64, 0]],
                                       warp_bases=[[0, 16], [0, 32]], block_bases=[], shape=[BN_AV, 64])
_AV_VT_ALIAS = gl.SharedLinearLayout(offset_bases=[[16, 0], [8, 0], [2, 0], [4, 0], [1, 0], [32, 0], [64, 0], [1, 1],
                                                   [32, 2], [64, 4], [0, 8], [0, 16], [0, 32]])
# The V ring [BN, HPC * D] (its 128- or 64-byte swizzle, keyed by HPC) seen with key bits 0 and 4 swapped: V's copies
# take K's page-table rows and still land in rho order (key n at ring row rho(n)), as the transpose reads them.
_AV_RHO = {2: gl.SharedLinearLayout(offset_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [16, 16],
                                                  [2, 32], [4, 64], [8, 0], [1, 0], [32, 0], [64, 0]]),
           1: gl.SharedLinearLayout(offset_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [16, 0], [2, 16],
                                                  [4, 32], [8, 0], [1, 0], [32, 0], [64, 0]])}


@gluon.jit
def _av_rows(pt_row, start, end, tn, kn, BN: gl.constexpr):
    """Page-table rows of tile tn in key order (0 past the end): one load per row, offsets and bounds from the tile
    base. K's and V's copies both use them."""
    base = start + tn * BN
    return gl.load(pt_row + base + kn, mask=kn < end - base, other=0)


@gluon.jit
def _av_issue(start, end, k_cache, v_cache, k_ring, v_ring, kv_full, h0, tn, slot, rk, kn, dq, BN: gl.constexpr,
              HPC: gl.constexpr, D: gl.constexpr, ROW: gl.constexpr, RHO: gl.constexpr):
    """cp.async gather of tile tn (rows rk) into ring slot `slot`: one copy per 16 bytes of the CTA's HPC x 64-byte
    part of each cache row (whole 128-byte rows when HPC=2). V's copies write through RHO, so V lands in rho order."""
    base = start + tn * BN
    mk = (kn < end - base)[:, None] & (dq[None, :] < HPC * D)
    off = rk.to(gl.int64)[:, None] * ROW + h0 * D + dq[None, :]
    gcp.async_copy_global_to_shared(k_ring.index(slot), k_cache + off, mask=mk)
    gcp.async_copy_global_to_shared(v_ring.index(slot)._reinterpret(gl.float8e4nv, [BN, HPC * D], RHO), v_cache + off,
                                    mask=mk)
    gcp.mbarrier_arrive(kv_full.index(slot), increment_count=False)


@gluon.jit
def _av_loader(pt_row, start, ntiles, end, k_cache, v_cache, k_ring, v_ring, vt_ring, kv_full, kv_empty, vt_full,
               vt_empty, h0, BN: gl.constexpr, STAGES: gl.constexpr, VST: gl.constexpr, HPC: gl.constexpr,
               D: gl.constexpr, ROW: gl.constexpr, VLOAD: gl.constexpr, VT_ALIAS: gl.constexpr, RHO: gl.constexpr):
    """Loader warp group: keeps STAGES tiles of K/V in flight and transposes each landed V tile into the V^T ring."""
    ld: gl.constexpr = gl.BlockedLayout([1, 16], [32 // (HPC * D // 16), HPC * D // 16], [4, 1], [1, 0])
    kn = gl.arange(0, BN, layout=gl.SliceLayout(1, ld))
    dq = gl.arange(0, HPC * D, layout=gl.SliceLayout(0, ld))
    for t in range(0, gl.minimum(ntiles, STAGES)):
        rk = _av_rows(pt_row, start, end, t, kn, BN)
        _av_issue(start, end, k_cache, v_cache, k_ring, v_ring, kv_full, h0, t, t, rk, kn, dq, BN, HPC, D, ROW, RHO)
    # The rows of the next tile to issue load one iteration ahead: their DRAM round trip overlaps the waits and
    # the transpose instead of stalling the issue.
    rk_nx = _av_rows(pt_row, start, end, STAGES, kn, BN)
    for t in range(0, ntiles):
        rk = rk_nx
        rk_nx = _av_rows(pt_row, start, end, t + STAGES + 1, kn, BN)
        slot = t % STAGES
        gmbar.wait(kv_full.index(slot), (t // STAGES) & 1)
        j = t % VST
        gmbar.wait(vt_empty.index(j), ((t // VST) & 1) ^ 1)
        for i in gl.static_range(HPC):
            vt_ring.index(j * HPC + i)._reinterpret(gl.float8e4nv, [BN, D], VT_ALIAS).store(
                v_ring.index(slot).slice(i * D, D, dim=1).load(VLOAD))
        fence_async_shared()
        gl.barrier()
        gmbar.arrive(vt_full.index(j))
        gmbar.arrive(kv_empty.index(slot))
        tn = t + STAGES
        if tn < ntiles:
            gmbar.wait(kv_empty.index(slot), (t // STAGES) & 1)
            _av_issue(start, end, k_cache, v_cache, k_ring, v_ring, kv_full, h0, tn, slot, rk, kn, dq, BN, HPC, D,
                      ROW, RHO)


@gluon.jit
def _av_softmax(sc, m, l, scale, shift, base, end, MASK: gl.constexpr, BNS: gl.constexpr, R: gl.constexpr,
                D: gl.constexpr, L1S: gl.constexpr = 0):
    """Online-softmax step on S [R, BNS] (key base + n in column n, valid below `end`): new max and sum, P as the
    E4M3 A operand of P V with its columns relabeled k = sigma^-1(n) (no data movement), O's rescale. L1S: l passes
    through; its sum runs on the tensor cores beside P V (_av_hstep)."""
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BNS, 32])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, D, 32])
    if MASK:  # (a runtime branch here crashes ptxas 13)
        sn = gl.arange(0, BNS, layout=gl.SliceLayout(0, mma_s))
        sc = gl.where(((base + sn) < end)[None, :], sc, -float("inf"))
    mn = gl.maximum(m, gl.max(sc, axis=1))
    alpha = gl.exp2((m - mn) * scale)
    p = gl.exp2(sc * scale - (mn * scale - shift)[:, None])
    if not L1S:
        l = l * alpha + gl.sum(p.to(gl.float32), axis=1)
    # n = 32c + 16h + 8j + 2q + b (the accumulator's column) -> k = 32c + 16h + 4q + 2j + b (the A operand's)
    p8 = gl.reshape(gl.permute(gl.reshape(p.to(gl.float8e4nv), [R, BNS // 32, 2, 2, 4, 2]), [0, 1, 2, 4, 3, 5]),
                    [R, BNS])
    p8 = gl.convert_layout(p8, gl.DotOperandLayout(0, mma_o, 4), assert_trivial=True)
    return mn, l, p8, gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))


# _av_oskip: o * alpha in one asm block over a thread's 32 accumulator registers, branched around per warp. Elements
# 0 and 2 of the block are the thread's two rows (r and r + 8 in the wgmma accumulator layout).
_AV_OS_ASM = gl.constexpr("{\n\t.reg .pred %osp;\n\t.reg .b32 %osf;\n\tor.b32 %osf, $96, $98;\n\t"
                          "setp.ne.u32 %osp, %osf, 0;\n\t"
                          "vote.sync.any.pred %osp, %osp, 0xffffffff;\n\t@!%osp bra.uni AV_OS_SKIP_${:uid};\n\t"
                          + "".join(f"mul.f32 ${i}, ${i}, ${64 + i};\n\t" for i in range(32))
                          + "AV_OS_SKIP_${:uid}:\n\t}")
_AV_OS_CON = gl.constexpr(",".join(["=f"] * 32 + [str(i) for i in range(32)] + ["f"] * 32 + ["r"] * 32))


@gluon.jit
def _av_oskip(o, alpha, moved, R: gl.constexpr, D: gl.constexpr):
    """O's rescale, skipped by a warp none of whose 16 rows moved its max: alpha is exactly 1 there, so the result is
    bit-identical to o * alpha[:, None] (moved: 1 where the row's max changed this tile)."""
    return gl.inline_asm_elementwise(_AV_OS_ASM, _AV_OS_CON, [o, alpha[:, None].broadcast_to(R, D),
                                                              moved[:, None].broadcast_to(R, D)],
                                     dtype=gl.float32, is_pure=True, pack=32)


# FP8-precision exp2 (ICX): P is E4M3 (as FA3's FP8 P V), and its E4M3 codes are computed directly instead of
# exp2 in FP32 then E4M3 rounding (experiments/afv/AFV.md; the guardrails in memory okc-exact-exp-rule).
# - ICX 3: every code is within 1 E4M3 step of that path at the same row reference
#   (board inputs at verify 16/32, 8 draws, 1.96e9 codes: 15-21% differ by one step, none by two).
# - Row sums are P x ones on the same codes (l1s), so the normalization is consistent.
# - Output error / bound: +0.003 at most over 8 seeds at verify 16/32 (err_seeds.py).

# ICX (experiments/afv/AFV.md): P's E4M3 code straight from one FP16 FMA. S (FP32, as today: an FP16 accumulator
# makes Triton unpack it before the wgmma wait, which serializes every wgmma) is rounded to f16x2, then y = s * c + B with c = fp16(8 * scale)
# and B = 1536 + 56 + 8 * shift - J lands in [1024, 2048), where FP16's ulp is 1, so the FMA's single rounding gives
# round(8 * (u - M) + 56 + 8 * shift) + 1536 for the row reference M = (J - delta) / 8 (J an integer >= 8 u_max +
# delta): its low byte is the E4M3 code of ~2^(u - M + shift) (piecewise-linear mantissa, delta re-centres it). A max
# with 1536 clamps the underflow to code 0; one PRMT packs 4 codes. alpha and the merge use M exactly.
_AV_ICX_ASM = gl.constexpr("{\n\t.reg .b32 %y0, %y1, %fl;\n\tmov.b32 %fl, 0x66006600;\n\t"
                           "cvt.rn.f16x2.f32 %y0, $2, $1;\n\tcvt.rn.f16x2.f32 %y1, $4, $3;\n\t"
                           "fma.rn.f16x2 %y0, %y0, $7, $5;\n\tfma.rn.f16x2 %y1, %y1, $8, $6;\n\t"
                           "max.f16x2 %y0, %y0, %fl;\n\tmax.f16x2 %y1, %y1, %fl;\n\t"
                           "prmt.b32 $0, %y0, %y1, 0x6420;\n\t}")
_AV_ICX_DELTA = gl.constexpr(0.5)


@gluon.jit
def _av_ceil(x):
    return gl.inline_asm_elementwise("cvt.rpi.f32.f32 $0, $1;", "=f,f", [x], dtype=gl.float32, is_pure=True,
                                     pack=1)


@gluon.jit
def _av_softmax_icx(sc, m, l, cv, shift, base, end, MASK: gl.constexpr, BNS: gl.constexpr, R: gl.constexpr,
                    D: gl.constexpr):
    """_av_softmax with ICX (L1S only): sc FP32 [R, BNS] (rounded to FP16 in the asm), m the rows' integer J (FP32), cv fp16(8 * scale) per row."""
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BNS, 32])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, D, 32])
    if MASK:
        sn = gl.arange(0, BNS, layout=gl.SliceLayout(0, mma_s))
        sc = gl.where(((base + sn) < end)[None, :], sc, -float("inf"))
    mx = gl.max(sc, axis=1)
    mn = gl.maximum(m, _av_ceil(mx * cv.to(gl.float32) + _AV_ICX_DELTA))
    alpha = gl.exp2((m - mn) * 0.125)
    bh = (1592.0 + 8.0 * shift - mn).to(gl.float16)
    code = gl.inline_asm_elementwise(_AV_ICX_ASM, "=r,r,r,r,r,r,r,r,r",
                                     [sc, bh[:, None].broadcast_to(R, BNS), cv[:, None].broadcast_to(R, BNS)],
                                     dtype=gl.uint8, is_pure=True, pack=4)
    p8 = code.to(gl.float8e4nv, bitcast=True)
    # n = 32c + 16h + 8j + 2q + b (the accumulator's column) -> k = 32c + 16h + 4q + 2j + b (the A operand's)
    p8 = gl.reshape(gl.permute(gl.reshape(p8, [R, BNS // 32, 2, 2, 4, 2]), [0, 1, 2, 4, 3, 5]), [R, BNS])
    p8 = gl.convert_layout(p8, gl.DotOperandLayout(0, mma_o, 4), assert_trivial=True)
    return mn, l, p8, gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))

# ICX 2: the same per score, but 8 scores per asm and the two rows' codes packed straight in P V's A-operand order
# (row r: columns c, c+1, c+8, c+9), so no repacking PRMTs follow. The tensor then holds P with row bit 3 and column
# bit 3 swapped; a logical permute undoes it before the usual relabel.
_AV_ICX8_ASM = gl.constexpr("{\n\t.reg .b32 %y0, %y1, %y2, %y3, %fl;\n\tmov.b32 %fl, 0x66006600;\n\t"
                            "cvt.rn.f16x2.f32 %y0, $3, $2;\n\tcvt.rn.f16x2.f32 %y1, $5, $4;\n\t"
                            "cvt.rn.f16x2.f32 %y2, $7, $6;\n\tcvt.rn.f16x2.f32 %y3, $9, $8;\n\t"
                            "fma.rn.f16x2 %y0, %y0, $14, $10;\n\tfma.rn.f16x2 %y1, %y1, $15, $11;\n\t"
                            "fma.rn.f16x2 %y2, %y2, $16, $12;\n\tfma.rn.f16x2 %y3, %y3, $17, $13;\n\t"
                            "max.f16x2 %y0, %y0, %fl;\n\tmax.f16x2 %y1, %y1, %fl;\n\t"
                            "max.f16x2 %y2, %y2, %fl;\n\tmax.f16x2 %y3, %y3, %fl;\n\t"
                            "prmt.b32 $0, %y0, %y2, 0x6420;\n\tprmt.b32 $1, %y1, %y3, 0x6420;\n\t}")
_AV_ICX8_CON = gl.constexpr(",".join(["=r"] * 2 + ["r"] * 16))


@gluon.jit
def _av_softmax_icx2(sc, m, l, cv, shift, base, end, MASK: gl.constexpr, BNS: gl.constexpr, R: gl.constexpr,
                     D: gl.constexpr):
    """_av_softmax_icx with the codes written in A-operand order (_AV_ICX8_ASM)."""
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BNS, 32])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, D, 32])
    if MASK:
        sn = gl.arange(0, BNS, layout=gl.SliceLayout(0, mma_s))
        sc = gl.where(((base + sn) < end)[None, :], sc, -float("inf"))
    mx = gl.max(sc, axis=1)
    mn = gl.maximum(m, _av_ceil(mx * cv.to(gl.float32) + _AV_ICX_DELTA))
    alpha = gl.exp2((m - mn) * 0.125)
    bh = (1592.0 + 8.0 * shift - mn).to(gl.float16)
    code = gl.inline_asm_elementwise(_AV_ICX8_ASM, _AV_ICX8_CON,
                                     [sc, bh[:, None].broadcast_to(R, BNS), cv[:, None].broadcast_to(R, BNS)],
                                     dtype=gl.uint8, is_pure=True, pack=8)
    p8 = code.to(gl.float8e4nv, bitcast=True)
    p8 = gl.reshape(gl.permute(gl.reshape(p8, [R // 16, 2, 8, BNS // 16, 2, 8]), [0, 4, 2, 3, 1, 5]), [R, BNS])
    # n = 32c + 16h + 8j + 2q + b (the accumulator's column) -> k = 32c + 16h + 4q + 2j + b (the A operand's)
    p8 = gl.reshape(gl.permute(gl.reshape(p8, [R, BNS // 32, 2, 2, 4, 2]), [0, 1, 2, 4, 3, 5]), [R, BNS])
    p8 = gl.convert_layout(p8, gl.DotOperandLayout(0, mma_o, 4), assert_trivial=True)
    return mn, l, p8, gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))

# ICX 3 (v4): ICX 2 plus one chord for E4M3's subnormal range, where a linear code is up to 4 steps off:
# code = max(y, fma(y, 5/16, 1061), 1536) - 1536 (the fma one rounding at ulp 1). With delta 0.5 every code is within
# 1 E4M3 step of exp2 in FP32 -> E4M3 RN at the same row reference (afv gate 1).
_AV_ICX8S_ASM = gl.constexpr("{\n\t.reg .b32 %y0, %y1, %y2, %y3, %z, %fl, %a1, %b1;\n\t"
                             "mov.b32 %fl, 0x66006600;\n\tmov.b32 %a1, 0x35003500;\n\tmov.b32 %b1, 0x64256425;\n\t"
                             "cvt.rn.f16x2.f32 %y0, $3, $2;\n\tcvt.rn.f16x2.f32 %y1, $5, $4;\n\t"
                             "cvt.rn.f16x2.f32 %y2, $7, $6;\n\tcvt.rn.f16x2.f32 %y3, $9, $8;\n\t"
                             "fma.rn.f16x2 %y0, %y0, $14, $10;\n\tfma.rn.f16x2 %y1, %y1, $15, $11;\n\t"
                             "fma.rn.f16x2 %y2, %y2, $16, $12;\n\tfma.rn.f16x2 %y3, %y3, $17, $13;\n\t"
                             + "".join(f"fma.rn.f16x2 %z, %y{i}, %a1, %b1;\n\tmax.f16x2 %z, %z, %fl;\n\t"
                                       f"max.f16x2 %y{i}, %y{i}, %z;\n\t" for i in range(4))
                             + "prmt.b32 $0, %y0, %y2, 0x6420;\n\tprmt.b32 $1, %y1, %y3, 0x6420;\n\t}")


@gluon.jit
def _av_softmax_icx3(sc, m, l, cv, shift, base, end, MASK: gl.constexpr, BNS: gl.constexpr, R: gl.constexpr,
                     D: gl.constexpr):
    """_av_softmax_icx2 with the subnormal chord (_AV_ICX8S_ASM)."""
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BNS, 32])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, D, 32])
    if MASK:
        sn = gl.arange(0, BNS, layout=gl.SliceLayout(0, mma_s))
        sc = gl.where(((base + sn) < end)[None, :], sc, -float("inf"))
    mx = gl.max(sc, axis=1)
    mn = gl.maximum(m, _av_ceil(mx * cv.to(gl.float32) + _AV_ICX_DELTA))
    alpha = gl.exp2((m - mn) * 0.125)
    bh = (1592.0 + 8.0 * shift - mn).to(gl.float16)
    code = gl.inline_asm_elementwise(_AV_ICX8S_ASM, _AV_ICX8_CON,
                                     [sc, bh[:, None].broadcast_to(R, BNS), cv[:, None].broadcast_to(R, BNS)],
                                     dtype=gl.uint8, is_pure=True, pack=8)
    p8 = code.to(gl.float8e4nv, bitcast=True)
    p8 = gl.reshape(gl.permute(gl.reshape(p8, [R // 16, 2, 8, BNS // 16, 2, 8]), [0, 4, 2, 3, 1, 5]), [R, BNS])
    # n = 32c + 16h + 8j + 2q + b (the accumulator's column) -> k = 32c + 16h + 4q + 2j + b (the A operand's)
    p8 = gl.reshape(gl.permute(gl.reshape(p8, [R, BNS // 32, 2, 2, 4, 2]), [0, 1, 2, 4, 3, 5]), [R, BNS])
    p8 = gl.convert_layout(p8, gl.DotOperandLayout(0, mma_o, 4), assert_trivial=True)
    return mn, l, p8, gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))


@gluon.jit
def _av_kslice(k_ring, slot, hh, x, BNS: gl.constexpr, D: gl.constexpr):
    """K rows x*BNS .. of head hh in ring slot `slot`, as the K-major B operand [D, BNS] of S = Q K^T."""
    return k_ring.index(slot).slice(hh * D, D, dim=1).slice(x * BNS, BNS, dim=0).permute([1, 0])


@gluon.jit
def _av_vslice(vt_ring, j, hh, x, BNS: gl.constexpr, HPC: gl.constexpr):
    """V^T columns x*BNS .. of head hh in V^T slot j, as the K-major B operand [BNS, D] of O += P V."""
    return vt_ring.index(j * HPC + hh).slice(x * BNS, BNS, dim=1).permute([1, 0])


@gluon.jit
def _av_hstep(qs, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, t, m, l, o, sc, scale, shift, start, end,
              hh, NEXT: gl.constexpr, MASK: gl.constexpr, BN: gl.constexpr, R: gl.constexpr, D: gl.constexpr,
              STAGES: gl.constexpr, VST: gl.constexpr, HPC: gl.constexpr, KF: gl.constexpr, ones_s=None,
              L1S: gl.constexpr = 0, OSKIP: gl.constexpr = 0, ICX: gl.constexpr = 0, cv=None):
    """Half-pipelined step: softmax of tile t, then P V of t and S of t+1 issued together (only S is carried
    across iterations: an E4M3 P carried in the loop costs a byte unpack and repack). KF, the K proxy fence: 1 fence
    after the wait for K of t+1; 4 K of t+1 already acquired and fenced by the caller, a step ahead; 0 none.
    L1S: l is the [R, 8] FP32 accumulator of P x ones (an m64n8k32 wgmma beside P V), rescaled by alpha like O."""
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BN, 32])
    mma_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 8, 32])
    mold = m
    if ICX == 3:
        m, l, p8, alpha = _av_softmax_icx3(sc, m, l, cv, shift, start + t * BN, end, MASK, BN, R, D)
    elif ICX == 2:
        m, l, p8, alpha = _av_softmax_icx2(sc, m, l, cv, shift, start + t * BN, end, MASK, BN, R, D)
    elif ICX:
        m, l, p8, alpha = _av_softmax_icx(sc, m, l, cv, shift, start + t * BN, end, MASK, BN, R, D)
    else:
        m, l, p8, alpha = _av_softmax(sc, m, l, scale, shift, start + t * BN, end, MASK, BN, R, D, L1S)
    if OSKIP:
        mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, D, 32])
        o = _av_oskip(o, alpha, gl.convert_layout((m != mold).to(gl.int32), gl.SliceLayout(1, mma_o)), R, D)
    else:
        o = o * alpha[:, None]
    if L1S:
        l = l * gl.convert_layout(alpha, gl.SliceLayout(1, mma_l))[:, None]
    j = t % VST
    gmbar.wait(vt_full.index(j), (t // VST) & 1)
    t1 = t + 1
    slot = t1 % STAGES
    o_tok = warpgroup_mma(p8, _av_vslice(vt_ring, j, hh, 0, BN, HPC), o, is_async=True)
    if L1S:
        l_tok = warpgroup_mma(gl.convert_layout(p8, gl.DotOperandLayout(0, mma_l, 4), assert_trivial=True),
                              ones_s.permute([1, 0]), l, is_async=True)
    if NEXT:
        if KF != 4:  # (kf 4: acquired and fenced a step ahead, with no wgmma in flight)
            gmbar.wait(kv_full.index(slot), (t1 // STAGES) & 1)
        if KF == 1:
            fence_async_shared()  # K landed by cp.async (generic proxy); wgmma reads it (async proxy)
        s_tok = warpgroup_mma(qs, _av_kslice(k_ring, slot, hh, 0, BN, D),
                              gl.zeros([R, BN], gl.float32, layout=mma_s),
                              use_acc=False, is_async=True)
        if L1S:
            o, l, sc = warpgroup_mma_wait(0, deps=[o_tok, l_tok, s_tok])
        else:
            o, sc = warpgroup_mma_wait(0, deps=[o_tok, s_tok])
        gmbar.arrive(kv_empty.index(slot))
    else:
        if L1S:
            o, l = warpgroup_mma_wait(0, deps=[o_tok, l_tok])
        else:
            o = warpgroup_mma_wait(0, deps=[o_tok])
    gmbar.arrive(vt_empty.index(j))
    return m, l, o, sc


@gluon.jit
def _av_build_q(qkv_ptr, q_s, b, h, hh, qkv_stride, eps, HQ: gl.constexpr, D: gl.constexpr, L: gl.constexpr):
    """Q of KV head h into q_s[hh] (E4M3 [L x 8 rows, D]): RMSNorm, BF16, E4M3."""
    G: gl.constexpr = HQ // 2
    R: gl.constexpr = L * G
    blk: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])
    rq = gl.arange(0, R, layout=gl.SliceLayout(1, blk))
    dq = gl.arange(0, D, layout=gl.SliceLayout(0, blk))
    tok = b * L + rq // G
    qrow = qkv_ptr + tok.to(gl.int64)[:, None] * qkv_stride + (h * G + rq % G)[:, None] * D
    qx = gl.load(qrow + dq[None, :]).to(gl.float32)
    qinv = gl.rsqrt(gl.sum(qx * qx, axis=1) / D + eps)
    qn = (qx * qinv[:, None]).to(gl.bfloat16).to(gl.float32)
    q_s.index(hh).store(qn.to(gl.float8e4nv))


@gluon.jit
def _av_consumer(qkv_ptr, loc_ptr, k_cache, v_cache, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, q_s,
                 kn_s, vnt_s, part_o, part_ml, b, s, h, hh, start, end, ntiles, qkv_stride, scale, shift, k_scale,
                 v_scale, eps, HQ: gl.constexpr, HKV: gl.constexpr, D: gl.constexpr, L: gl.constexpr,
                 NPT: gl.constexpr, BN: gl.constexpr, STAGES: gl.constexpr, VST: gl.constexpr, HPC: gl.constexpr,
                 QREG: gl.constexpr, EQ: gl.constexpr, KF: gl.constexpr, ones_s=None, L1S: gl.constexpr = 0,
                 OSKIP: gl.constexpr = 0, ICX: gl.constexpr = 0):
    """Consumer warp group of head h (hh in the CTA) over every tile of the split: its own online softmax, one
    partial (O, max, sum) of NPT per head; split 0 also takes the block's own keys."""
    G: gl.constexpr = HQ // HKV
    R: gl.constexpr = L * G
    ROW: gl.constexpr = HKV * D
    NP: gl.constexpr = 32
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BN, 32])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, D, 32])
    mma_n: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, NP, 32])
    if EQ:  # eq=1: this warp group waits for the projection and builds its head's Q (the loader never waits)
        gl.inline_asm_elementwise("griddepcontrol.wait; // dummy $0", "=r", [], dtype=gl.int32, is_pure=False, pack=1)
        _av_build_q(qkv_ptr, q_s, b, h, hh, qkv_stride, eps, HQ, D, L)
        fence_async_shared()
        gl.barrier()
    qsm = q_s.index(hh)
    if QREG:  # Q as the register A operand of S: no shared-memory reads of Q per tile
        qs = qsm.load(gl.DotOperandLayout(0, mma_s, 4))
    else:
        qs = qsm
    m = gl.full([R], -391.0 if ICX else -float("inf"), gl.float32, layout=gl.SliceLayout(1, mma_s))
    cv = gl.zeros([R], gl.float16, layout=gl.SliceLayout(1, mma_s)) + (scale * 8.0).to(gl.float16)
    if L1S:
        l = gl.zeros([R, 8], gl.float32, layout=gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1],
                                                                         instr_shape=[16, 8, 32]))
    else:
        l = gl.zeros([R], gl.float32, layout=gl.SliceLayout(1, mma_s))
    o = gl.zeros([R, D], gl.float32, layout=mma_o)
    if ntiles > 0:
        gmbar.wait(kv_full.index(0), 0)
        if KF == 4 and ntiles > 1:
            gmbar.wait(kv_full.index(1), 0)
        if KF == 1 or KF == 4:
            fence_async_shared()  # K landed by cp.async (generic proxy); wgmma reads it (async proxy)
        sc = warpgroup_mma(qs, _av_kslice(k_ring, 0, hh, 0, BN, D), gl.zeros([R, BN], gl.float32, layout=mma_s),
                           use_acc=False)
        gmbar.arrive(kv_empty.index(0))
        if ntiles == 1:
            m, l, o, sc = _av_hstep(qs, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, 0, m, l, o, sc,
                                    scale, shift, start, end, hh, False, True, BN, R, D, STAGES, VST, HPC,
                                    KF, ones_s, L1S, OSKIP, ICX, cv)
        else:
            m, l, o, sc = _av_hstep(qs, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, 0, m, l, o, sc,
                                    scale, shift, start, end, hh, True, False, BN, R, D, STAGES, VST, HPC,
                                    KF, ones_s, L1S, OSKIP, ICX, cv)
            if KF == 4 and ntiles > 2:  # K of tile 2, acquired and fenced while no wgmma is in flight
                gmbar.wait(kv_full.index(2 % STAGES), (2 // STAGES) & 1)
                fence_async_shared()  # K landed by cp.async (generic proxy); wgmma reads it (async proxy)
            for t in range(1, ntiles - 1):
                m, l, o, sc = _av_hstep(qs, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, t, m, l, o, sc,
                                        scale, shift, start, end, hh, True, False, BN, R, D, STAGES, VST, HPC,
                                        KF, ones_s, L1S, OSKIP, ICX, cv)
                if KF == 4 and t + 2 < ntiles:
                    gmbar.wait(kv_full.index((t + 2) % STAGES), ((t + 2) // STAGES) & 1)
                    fence_async_shared()  # K landed by cp.async (generic proxy); wgmma reads it (async proxy)
            m, l, o, sc = _av_hstep(qs, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, ntiles - 1, m, l, o,
                                    sc, scale, shift, start, end, hh, False, True, BN, R, D, STAGES, VST, HPC,
                                    KF, ones_s, L1S, OSKIP, ICX, cv)

    if ICX:  # J back to the raw-score max the fp32 code after the loop uses
        m = (m - _AV_ICX_DELTA) / cv.to(gl.float32)
    if L1S:  # every column of P x ones is the row sum
        l = gl.convert_layout(gl.max(l, axis=1), gl.SliceLayout(1, mma_s))
    if s == 0:
        # The block's own keys: normalize, store to the FP8 cache, attend causally (key j <= token r // G).
        nl: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])
        jn = gl.arange(0, NP, layout=gl.SliceLayout(1, nl))
        dn = gl.arange(0, D, layout=gl.SliceLayout(0, nl))
        jm = jn < L
        m2 = jm[:, None] & (dn[None, :] < D)
        ntok = b * L + jn
        nrow = qkv_ptr + ntok.to(gl.int64)[:, None] * qkv_stride
        kx = gl.load(nrow + (HQ + h) * D + dn[None, :], mask=m2, other=0.0).to(gl.float32)
        kinv = gl.rsqrt(gl.sum(kx * kx, axis=1) / D + eps)
        kn2 = (kx * kinv[:, None]).to(gl.bfloat16).to(gl.float32)
        k8 = (kn2 / k_scale).to(gl.float8e4nv)
        vx = gl.load(nrow + (HQ + HKV + h) * D + dn[None, :], mask=m2, other=0.0).to(gl.float32)
        v8 = (vx / v_scale).to(gl.float8e4nv)
        loc = gl.load(loc_ptr + ntok, mask=jm, other=0).to(gl.int64)
        coff = loc[:, None] * ROW + h * D + dn[None, :]
        gl.store(k_cache + coff, k8, mask=m2)
        gl.store(v_cache + coff, v8, mask=m2)
        kn = kn_s.index(hh)
        vn = vnt_s.index(hh)
        kn.store(k8)
        vn.permute([1, 0]).store(v8)
        fence_async_shared()
        gl.barrier()
        sn = warpgroup_mma(qsm, kn.permute([1, 0]), gl.zeros([R, NP], gl.float32, layout=mma_n), use_acc=False)
        rr = gl.arange(0, R, layout=gl.SliceLayout(1, mma_n))
        cc = gl.arange(0, NP, layout=gl.SliceLayout(0, mma_n))
        okn = (cc[None, :] < L) & (cc[None, :] <= (rr // G)[:, None])
        sn = gl.where(okn, sn, -float("inf"))
        mq = gl.convert_layout(m, gl.SliceLayout(1, mma_n))
        mn = gl.maximum(mq, gl.max(sn, axis=1))
        alpha = gl.exp2((mq - mn) * scale)
        p = gl.exp2(sn * scale - (mn * scale - shift)[:, None])
        l = l * gl.convert_layout(alpha, gl.SliceLayout(1, mma_s)) + gl.convert_layout(gl.sum(p, axis=1),
                                                                                       gl.SliceLayout(1, mma_s))
        o = o * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
        p8 = gl.convert_layout(p.to(gl.float8e4nv), gl.DotOperandLayout(0, mma_o, 4))
        o = warpgroup_mma(p8, vn.permute([1, 0]), o)
        m = gl.convert_layout(mn, gl.SliceLayout(1, mma_s))

    pbase = ((b * HKV + h) * NPT + s) * R
    ro = gl.arange(0, R, layout=gl.SliceLayout(1, mma_o))
    do = gl.arange(0, D, layout=gl.SliceLayout(0, mma_o))
    gl.store(part_o + (pbase + ro[:, None]) * D + do[None, :], o)
    r2 = gl.arange(0, R, layout=gl.SliceLayout(1, mma_s))
    gl.store(part_ml + (pbase + r2) * 2, m * scale)
    gl.store(part_ml + (pbase + r2) * 2 + 1, l)
    return ntiles  # the default partition must yield a value


@gluon.jit
def _av_transposer(ntiles, v_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, BN: gl.constexpr,
                   STAGES: gl.constexpr, VST: gl.constexpr, HPC: gl.constexpr, D: gl.constexpr,
                   VLOAD: gl.constexpr, VT_ALIAS: gl.constexpr):
    """Transposer warp group (split loader): each landed V tile into the V^T ring, then the K / V slot released."""
    for m in range(0, ntiles):
        _av_ltrans(m, v_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, BN, STAGES, VST, HPC, D, VLOAD,
                   VT_ALIAS)


@gluon.jit
def _av_issuer(pt_row, start, ntiles, end, k_cache, v_cache, k_ring, v_ring, kv_full, kv_empty, h0,
               BN: gl.constexpr, STAGES: gl.constexpr, HPC: gl.constexpr, D: gl.constexpr, ROW: gl.constexpr,
               RHO: gl.constexpr):
    """Issuer warp group (split loader): only cp.async; tile t is issued once its slot was released (by the consumers
    and the transposer), the page-table rows of the next tile loading one issue ahead."""
    ld: gl.constexpr = gl.BlockedLayout([1, 16], [32 // (HPC * D // 16), HPC * D // 16], [4, 1], [1, 0])
    kn = gl.arange(0, BN, layout=gl.SliceLayout(1, ld))
    dq = gl.arange(0, HPC * D, layout=gl.SliceLayout(0, ld))
    rk = _av_rows(pt_row, start, end, 0, kn, BN)
    for t in range(0, ntiles):
        rk_nx = _av_rows(pt_row, start, end, t + 1, kn, BN)
        if t >= STAGES:
            gmbar.wait(kv_empty.index(t % STAGES), ((t - STAGES) // STAGES) & 1)
        _av_issue(start, end, k_cache, v_cache, k_ring, v_ring, kv_full, h0, t, t % STAGES, rk, kn, dq, BN, HPC, D,
                  ROW, RHO)
        rk = rk_nx


@gluon.jit
def _av_transposer_d(ntiles, v_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, BN: gl.constexpr,
                     STAGES: gl.constexpr, VST: gl.constexpr, HPC: gl.constexpr, D: gl.constexpr,
                     VLOAD: gl.constexpr, VT_ALIAS: gl.constexpr):
    """The transposer as the default partition (SPL 2: keeps the launch register count; the consumers are workers)."""
    for m in range(0, ntiles):
        _av_ltrans(m, v_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, BN, STAGES, VST, HPC, D, VLOAD,
                   VT_ALIAS)
    return ntiles


@gluon.jit
def _av_lissuer(pt_ptr, pt_stride, seq_ptr, b0, lt0, NT, nunits, k_cache, v_cache, k_ring, v_ring, kv_full, kv_empty,
                BN: gl.constexpr, STAGES: gl.constexpr, HPC: gl.constexpr, D: gl.constexpr, ROW: gl.constexpr,
                RHO: gl.constexpr):
    """_av_issuer over the lean CTA's units (as _av_lloader's issue order, minus the transposes)."""
    ld: gl.constexpr = gl.BlockedLayout([1, 16], [32 // (HPC * D // 16), HPC * D // 16], [4, 1], [1, 0])
    kn = gl.arange(0, BN, layout=gl.SliceLayout(1, ld))
    dq = gl.arange(0, HPC * D, layout=gl.SliceLayout(0, ld))
    n = NT * 0
    for u in range(0, nunits):
        b = b0 + u
        lo = lt0 - lt0 * gl.minimum(u, 1)
        seq = gl.load(seq_ptr + b)
        ntu = gl.minimum(gl.cdiv(seq, BN) - lo, NT - n)
        start = lo * BN
        pt_row = pt_ptr + b.to(gl.int64) * pt_stride
        rk = _av_rows(pt_row, start, seq, 0, kn, BN)
        for t in range(0, ntu):
            rk_nx = _av_rows(pt_row, start, seq, t + 1, kn, BN)
            if n >= STAGES:
                gmbar.wait(kv_empty.index(n % STAGES), ((n - STAGES) // STAGES) & 1)
            _av_issue(start, seq, k_cache, v_cache, k_ring, v_ring, kv_full, 0, t, n % STAGES, rk, kn, dq, BN, HPC, D,
                      ROW, RHO)
            rk = rk_nx
            n = n + 1


@gluon.jit
def _av_ltransposer(NT, v_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, BN: gl.constexpr,
                    STAGES: gl.constexpr, VST: gl.constexpr, HPC: gl.constexpr, D: gl.constexpr,
                    VLOAD: gl.constexpr, VT_ALIAS: gl.constexpr):
    for m in range(0, NT):
        _av_ltrans(m, v_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, BN, STAGES, VST, HPC, D, VLOAD,
                   VT_ALIAS)



@gluon.jit
def _av_verify_kernel(qkv_ptr, loc_ptr, ks_ptr, vs_ptr, k_cache, v_cache, pt_ptr, seq_ptr, part_o, part_ml, cnt_ptr,
                      out_ptr, qkv_stride, pt_stride, sm_scale, eps, shift,
                      HQ: gl.constexpr, HKV: gl.constexpr, D: gl.constexpr, L: gl.constexpr,
                      NSPLIT: gl.constexpr, BN: gl.constexpr, STAGES: gl.constexpr, VST: gl.constexpr,
                      HPC: gl.constexpr, LR: gl.constexpr, CR: gl.constexpr, VLOAD: gl.constexpr,
                      VT_ALIAS: gl.constexpr, QREG: gl.constexpr, EQ: gl.constexpr, KF: gl.constexpr,
                      L1S: gl.constexpr = 0, RHO: gl.constexpr = None, SPL: gl.constexpr = 0, IR: gl.constexpr = 64,
                      BAL: gl.constexpr = 0, TEND: gl.constexpr = 0, OSKIP: gl.constexpr = 0, ICX: gl.constexpr = 0):
    """Full verify, split kernel: CTA (request, block of HPC KV heads, split) streams its split's 128-key
    tiles through a cp.async K/V ring (the loader warp group, which also transposes V into a V^T ring) to one
    consumer warp group per KV head (S = Q K^T and O += P V on E4M3 wgmma, FP32 online softmax), and stores each
    head's partial (O, max, sum); `_av_merge_gate` merges the splits. With PDL the merge launches at once; EQ: the
    loader streams before the projection's results are waited for. cnt_ptr and out_ptr are not read (the in-kernel
    merge that used them is gone); they stay so the parameter layout is unchanged."""
    # PDL: let the merge launch now (its own wait covers this grid), then wait for the projection
    if not TEND:  # (TEND: at the end, below)
        gl.inline_asm_elementwise("griddepcontrol.launch_dependents; // dummy $0", "=r", [], dtype=gl.int32,
                                  is_pure=False, pack=1)
    if not EQ:  # (eq=1: the consumers wait, the loader starts at once)
        gl.inline_asm_elementwise("griddepcontrol.wait; // dummy $0", "=r", [], dtype=gl.int32, is_pure=False,
                                  pack=1)
    G: gl.constexpr = HQ // HKV
    R: gl.constexpr = L * G
    ROW: gl.constexpr = HKV * D
    NP: gl.constexpr = 32
    NPT: gl.constexpr = NSPLIT
    LOG2E_C: gl.constexpr = 1.4426950408889634
    b = gl.program_id(0)
    hg = gl.program_id(1)
    s = gl.program_id(2)
    h0 = hg * HPC
    seq = gl.load(seq_ptr + b)
    k_scale = gl.load(ks_ptr)
    v_scale = gl.load(vs_ptr)
    scale = sm_scale * k_scale * LOG2E_C
    lo = seq * 0  # full layers attend from key 0
    if BAL:  # balanced: split s takes tiles s*T/S .. (s+1)*T/S - 1 of the T tiles
        ntot = gl.cdiv(seq - lo, BN)
        t0 = (s * ntot) // NSPLIT
        t1 = ((s + 1) * ntot) // NSPLIT
        start = lo + t0 * BN
        end = gl.minimum(lo + t1 * BN, seq)
        ntiles = t1 - t0
    else:
        chunk = gl.cdiv(gl.cdiv(seq - lo, NSPLIT), BN) * BN
        start = lo + s * chunk
        end = gl.minimum(start + chunk, seq)
        ntiles = gl.maximum(gl.cdiv(end - start, BN), 0)

    blk: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])
    k_sl: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=8, rank=2)
    vt_sl: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=8, rank=2)
    vn_sl: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=NP, element_bitwidth=8, rank=2)
    q_s = gl.allocate_shared_memory(gl.float8e4nv, [HPC, R, D], k_sl)
    kn_s = gl.allocate_shared_memory(gl.float8e4nv, [HPC, NP, D], k_sl)
    vnt_s = gl.allocate_shared_memory(gl.float8e4nv, [HPC, D, NP], vn_sl)
    ring_sl: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=HPC * D, element_bitwidth=8, rank=2)
    k_ring = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BN, HPC * D], ring_sl)
    v_ring = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BN, HPC * D], ring_sl)
    vt_ring = gl.allocate_shared_memory(gl.float8e4nv, [VST * HPC, D, BN], vt_sl)
    ones_s = gl.allocate_shared_memory(gl.float8e4nv, [8, BN], vt_sl)  # L1S: P x ones (B operand [BN, 8])
    if L1S:
        ones_s.store(gl.full([8, BN], 1.0, gl.float8e4nv, layout=gl.BlockedLayout([1, 16], [4, 8], [4, 1], [1, 0])))

    rq = gl.arange(0, R, layout=gl.SliceLayout(1, blk))
    dq = gl.arange(0, D, layout=gl.SliceLayout(0, blk))
    tok = b * L + rq // G
    qrow = qkv_ptr + tok.to(gl.int64)[:, None] * qkv_stride
    for i in gl.static_range(HPC * (1 - EQ)):
        qx = gl.load(qrow + ((h0 + i) * G + rq % G)[:, None] * D + dq[None, :]).to(gl.float32)
        qinv = gl.rsqrt(gl.sum(qx * qx, axis=1) / D + eps)
        qn = (qx * qinv[:, None]).to(gl.bfloat16).to(gl.float32)
        q_s.index(i).store(qn.to(gl.float8e4nv))
    kv_full = gmbar.allocate_mbarrier(batch=STAGES)
    kv_empty = gmbar.allocate_mbarrier(batch=STAGES)
    vt_full = gmbar.allocate_mbarrier(batch=VST)
    vt_empty = gmbar.allocate_mbarrier(batch=VST)
    for i in gl.static_range(STAGES):
        gmbar.init(kv_full.index(i), count=128)
        gmbar.init(kv_empty.index(i), count=HPC + 1)
    for i in gl.static_range(VST):
        gmbar.init(vt_full.index(i), count=1)
        gmbar.init(vt_empty.index(i), count=HPC)
    fence_async_shared()
    gl.barrier()
    pt_row = pt_ptr + b.to(gl.int64) * pt_stride
    # (partition argument tuples are written out: Gluon cannot keep the constexpr layouts in a tuple variable)
    if SPL == 2:
        gl.static_assert(HPC == 2)
        gl.warp_specialize([
            (_av_transposer_d, (
            ntiles, v_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, BN, STAGES, VST, HPC, D, VLOAD,
            VT_ALIAS)),
            (_av_issuer, (
            pt_row, start, ntiles, end, k_cache, v_cache, k_ring, v_ring, kv_full, kv_empty, h0, BN, STAGES, HPC, D,
            ROW, RHO)),
            (_av_consumer, (
            qkv_ptr, loc_ptr, k_cache, v_cache, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, q_s, kn_s,
            vnt_s, part_o, part_ml, b, s, h0, 0, start, end, ntiles, qkv_stride, scale, shift, k_scale, v_scale, eps,
            HQ, HKV, D, L, NPT, BN, STAGES, VST, HPC, QREG, EQ, KF, ones_s, L1S, OSKIP, ICX)),
            (_av_consumer, (
            qkv_ptr, loc_ptr, k_cache, v_cache, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, q_s, kn_s,
            vnt_s, part_o, part_ml, b, s, h0 + 1, 1, start, end, ntiles, qkv_stride, scale, shift, k_scale, v_scale,
            eps, HQ, HKV, D, L, NPT, BN, STAGES, VST, HPC, QREG, EQ, KF, ones_s, L1S, OSKIP, ICX))], [4, 4, 4], [IR, CR, CR])
    elif SPL:
        gl.static_assert(HPC == 2)
        gl.warp_specialize([
            (_av_consumer, (
            qkv_ptr, loc_ptr, k_cache, v_cache, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, q_s, kn_s,
            vnt_s, part_o, part_ml, b, s, h0, 0, start, end, ntiles, qkv_stride, scale, shift, k_scale, v_scale, eps,
            HQ, HKV, D, L, NPT, BN, STAGES, VST, HPC, QREG, EQ, KF, ones_s, L1S, OSKIP, ICX)),
            (_av_consumer, (
            qkv_ptr, loc_ptr, k_cache, v_cache, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, q_s, kn_s,
            vnt_s, part_o, part_ml, b, s, h0 + 1, 1, start, end, ntiles, qkv_stride, scale, shift, k_scale, v_scale,
            eps, HQ, HKV, D, L, NPT, BN, STAGES, VST, HPC, QREG, EQ, KF, ones_s, L1S, OSKIP, ICX)),
            (_av_transposer, (
            ntiles, v_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, BN, STAGES, VST, HPC, D, VLOAD,
            VT_ALIAS)),
            (_av_issuer, (
            pt_row, start, ntiles, end, k_cache, v_cache, k_ring, v_ring, kv_full, kv_empty, h0, BN, STAGES, HPC, D,
            ROW, RHO))], [4, 4, 4], [CR, LR, IR])
    elif HPC == 2:
        gl.warp_specialize([
            (_av_consumer, (
            qkv_ptr, loc_ptr, k_cache, v_cache, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, q_s, kn_s,
            vnt_s, part_o, part_ml, b, s, h0, 0, start, end, ntiles, qkv_stride, scale, shift, k_scale, v_scale, eps,
            HQ, HKV, D, L, NPT, BN, STAGES, VST, HPC, QREG, EQ, KF, ones_s, L1S, OSKIP, ICX)),
            (_av_consumer, (
            qkv_ptr, loc_ptr, k_cache, v_cache, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, q_s, kn_s,
            vnt_s, part_o, part_ml, b, s, h0 + 1, 1, start, end, ntiles, qkv_stride, scale, shift, k_scale, v_scale,
            eps, HQ, HKV, D, L, NPT, BN, STAGES, VST, HPC, QREG, EQ, KF, ones_s, L1S, OSKIP, ICX)),
            (_av_loader, (
            pt_row, start, ntiles, end, k_cache, v_cache, k_ring, v_ring, vt_ring, kv_full, kv_empty, vt_full,
            vt_empty, h0, BN, STAGES, VST, HPC, D, ROW, VLOAD, VT_ALIAS, RHO))], [4, 4], [CR, LR])
    else:
        gl.warp_specialize([
            (_av_consumer, (
            qkv_ptr, loc_ptr, k_cache, v_cache, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, q_s, kn_s,
            vnt_s, part_o, part_ml, b, s, h0, 0, start, end, ntiles, qkv_stride, scale, shift, k_scale, v_scale, eps,
            HQ, HKV, D, L, NPT, BN, STAGES, VST, HPC, QREG, EQ, KF, ones_s, L1S, OSKIP, ICX)),
            (_av_loader, (
            pt_row, start, ntiles, end, k_cache, v_cache, k_ring, v_ring, vt_ring, kv_full, kv_empty, vt_full,
            vt_empty, h0, BN, STAGES, VST, HPC, D, ROW, VLOAD, VT_ALIAS, RHO))], [4], [LR])
    if TEND:  # the merge launches as the split CTAs finish (their partials are stored)
        gl.inline_asm_elementwise("griddepcontrol.launch_dependents; // dummy $0", "=r", [], dtype=gl.int32,
                                  is_pure=False, pack=1)


@triton.jit
def _av_merge_gate(part_o, part_ml, qkv_ptr, vs_ptr, out_ptr, qkv_stride, eps, HQ: tl.constexpr, HKV: tl.constexpr,
                   D: tl.constexpr, L: tl.constexpr, NPT: tl.constexpr, NPT2: tl.constexpr, USE_PDL: tl.constexpr):
    """Program (token, KV head, query head g) merges its row of every split exactly, then RMSNorm x sigmoid(gate)."""
    if USE_PDL:  # let the next kernel launch now (its own wait covers this grid), then wait for the splits
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    tok = tl.program_id(0)
    h = tl.program_id(1)
    g = tl.program_id(2)
    G: tl.constexpr = HQ // HKV
    R: tl.constexpr = L * G
    b = tok // L
    r = (tok % L) * G + g
    k = tl.arange(0, NPT2)
    km = k < NPT
    idx = ((b * HKV + h) * NPT + k) * R + r
    ms = tl.load(part_ml + idx * 2, mask=km, other=-float("inf"))
    ls = tl.load(part_ml + idx * 2 + 1, mask=km, other=0.0)
    mx = tl.max(ms, axis=0)
    mx = tl.where(mx == -float("inf"), 0.0, mx)
    w = tl.exp2(ms - mx)
    d = tl.arange(0, D)
    o = tl.load(part_o + idx[:, None] * D + d[None, :], mask=km[:, None], other=0.0)
    acc = tl.sum(o * w[:, None], axis=0) / tl.sum(w * ls, axis=0) * tl.load(vs_ptr)
    acc = acc.to(tl.bfloat16).to(tl.float32)
    acc = acc * tl.rsqrt(tl.sum(acc * acc, axis=0) / D + eps)
    qh = h * G + g
    gate = tl.load(qkv_ptr + tok.to(tl.int64) * qkv_stride + (HQ + 2 * HKV) * D + qh * D + d).to(tl.float32)
    acc = acc * tl.sigmoid(gate)
    tl.store(out_ptr + (tok.to(tl.int64) * HQ + qh) * D + d, acc.to(tl.bfloat16))


@triton.jit
def _av_merge_gate2(part_o, part_ml, qkv_ptr, vs_ptr, out_ptr, qkv_stride, eps, HQ: tl.constexpr, HKV: tl.constexpr,
                    D: tl.constexpr, L: tl.constexpr, NPT: tl.constexpr, NPT2: tl.constexpr, USE_PDL: tl.constexpr):
    """_av_merge_gate with the program's own inputs (gate row, v_scale) read before the PDL wait (attn-qlen1's m2):
    they are kernel inputs, never written by the splits; only the partials are read after the wait."""
    if USE_PDL:  # let the next kernel launch now (its own wait covers this grid)
        tl.extra.cuda.gdc_launch_dependents()
    tok = tl.program_id(0)
    h = tl.program_id(1)
    g = tl.program_id(2)
    G: tl.constexpr = HQ // HKV
    R: tl.constexpr = L * G
    b = tok // L
    r = (tok % L) * G + g
    d = tl.arange(0, D)
    qh = h * G + g
    gate = tl.load(qkv_ptr + tok.to(tl.int64) * qkv_stride + (HQ + 2 * HKV) * D + qh * D + d).to(tl.float32)
    v_scale = tl.load(vs_ptr)
    if USE_PDL:  # the splits' partials from here on
        tl.extra.cuda.gdc_wait()
    k = tl.arange(0, NPT2)
    km = k < NPT
    idx = ((b * HKV + h) * NPT + k) * R + r
    ms = tl.load(part_ml + idx * 2, mask=km, other=-float("inf"))
    ls = tl.load(part_ml + idx * 2 + 1, mask=km, other=0.0)
    o = tl.load(part_o + idx[:, None] * D + d[None, :], mask=km[:, None], other=0.0)
    mx = tl.max(ms, axis=0)
    mx = tl.where(mx == -float("inf"), 0.0, mx)
    w = tl.exp2(ms - mx)
    acc = tl.sum(o * w[:, None], axis=0) / tl.sum(w * ls, axis=0) * v_scale
    acc = acc.to(tl.bfloat16).to(tl.float32)
    acc = acc * tl.rsqrt(tl.sum(acc * acc, axis=0) / D + eps)
    acc = acc * tl.sigmoid(gate)
    tl.store(out_ptr + (tok.to(tl.int64) * HQ + qh) * D + d, acc.to(tl.bfloat16))


# lean=P (hpc=2): P CTAs split the batch's concatenated 128-key tiles evenly, instead of NSPLIT equal
# chunks per request, so the longest request (+6-7% keys under the agentic spread) no longer sets the time of a
# consumer-bound kernel. CTA p takes tiles [p T / P', (p+1) T / P') of T, P' = min(P, T) (every CTA has a tile). A
# range can cross requests: one unit (own Q, online softmax and partial) per request it touches, the ring running on
# across units (each partition walks them in nested loops, every tile handled as in the split kernel). Unit (p, b)
# writes partial slot p + b (one-to-one: ranges and requests are both in tile order); _av_lmerge_gate merges request
# b's slots pf + b .. pl + b, pf / pl the CTAs holding its first / last tile.


@gluon.jit
def _av_ltrans(m, v_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, BN: gl.constexpr, STAGES: gl.constexpr,
               VST: gl.constexpr, HPC: gl.constexpr, D: gl.constexpr, VLOAD: gl.constexpr, VT_ALIAS: gl.constexpr):
    """Ring tile m: once landed, its V into the V^T ring (as _av_loader), then release its K/V slot."""
    slot = m % STAGES
    gmbar.wait(kv_full.index(slot), (m // STAGES) & 1)
    j = m % VST
    gmbar.wait(vt_empty.index(j), ((m // VST) & 1) ^ 1)
    for i in gl.static_range(HPC):
        vt_ring.index(j * HPC + i)._reinterpret(gl.float8e4nv, [BN, D], VT_ALIAS).store(
            v_ring.index(slot).slice(i * D, D, dim=1).load(VLOAD))
    fence_async_shared()
    gl.barrier()
    gmbar.arrive(vt_full.index(j))
    gmbar.arrive(kv_empty.index(slot))


@gluon.jit
def _av_lloader(pt_ptr, pt_stride, seq_ptr, b0, lt0, NT, nunits, k_cache, v_cache, k_ring, v_ring, vt_ring, kv_full,
                kv_empty, vt_full, vt_empty, BN: gl.constexpr, STAGES: gl.constexpr, VST: gl.constexpr,
                HPC: gl.constexpr, D: gl.constexpr, ROW: gl.constexpr, VLOAD: gl.constexpr, VT_ALIAS: gl.constexpr,
                RHO: gl.constexpr):
    """_av_loader over the CTA's units: ring tile n is issued after tile n - STAGES is transposed and released (the
    split loader's order), each tile's page-table rows loaded one issue ahead within a unit."""
    ld: gl.constexpr = gl.BlockedLayout([1, 16], [32 // (HPC * D // 16), HPC * D // 16], [4, 1], [1, 0])
    kn = gl.arange(0, BN, layout=gl.SliceLayout(1, ld))
    dq = gl.arange(0, HPC * D, layout=gl.SliceLayout(0, ld))
    n = NT * 0
    for u in range(0, nunits):
        b = b0 + u
        lo = lt0 - lt0 * gl.minimum(u, 1)  # (the first unit may start mid-request)
        seq = gl.load(seq_ptr + b)
        ntu = gl.minimum(gl.cdiv(seq, BN) - lo, NT - n)
        start = lo * BN
        pt_row = pt_ptr + b.to(gl.int64) * pt_stride
        rk = _av_rows(pt_row, start, seq, 0, kn, BN)
        for t in range(0, ntu):
            rk_nx = _av_rows(pt_row, start, seq, t + 1, kn, BN)
            if n >= STAGES:
                _av_ltrans(n - STAGES, v_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, BN, STAGES, VST, HPC, D,
                           VLOAD, VT_ALIAS)
                gmbar.wait(kv_empty.index(n % STAGES), ((n - STAGES) // STAGES) & 1)
            _av_issue(start, seq, k_cache, v_cache, k_ring, v_ring, kv_full, 0, t, n % STAGES, rk, kn, dq, BN, HPC, D,
                      ROW, RHO)
            rk = rk_nx
            n = n + 1
    for m in range(gl.maximum(n - STAGES, 0), n):
        _av_ltrans(m, v_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, BN, STAGES, VST, HPC, D, VLOAD, VT_ALIAS)


@gluon.jit
def _av_lown(qkv_ptr, loc_ptr, k_cache, v_cache, qsm, kn_s, vnt_s, m, l, o, b, h, hh, qkv_stride, scale, shift,
             k_scale, v_scale, eps, HQ: gl.constexpr, HKV: gl.constexpr, D: gl.constexpr, L: gl.constexpr,
             BN: gl.constexpr):
    """The block's own keys (as _av_consumer's split 0): normalize, store to the FP8 cache, attend causally."""
    G: gl.constexpr = HQ // HKV
    R: gl.constexpr = L * G
    ROW: gl.constexpr = HKV * D
    NP: gl.constexpr = 32
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BN, 32])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, D, 32])
    mma_n: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, NP, 32])
    nl: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])
    jn = gl.arange(0, NP, layout=gl.SliceLayout(1, nl))
    dn = gl.arange(0, D, layout=gl.SliceLayout(0, nl))
    jm = jn < L
    m2 = jm[:, None] & (dn[None, :] < D)
    ntok = b * L + jn
    nrow = qkv_ptr + ntok.to(gl.int64)[:, None] * qkv_stride
    kx = gl.load(nrow + (HQ + h) * D + dn[None, :], mask=m2, other=0.0).to(gl.float32)
    kinv = gl.rsqrt(gl.sum(kx * kx, axis=1) / D + eps)
    kn2 = (kx * kinv[:, None]).to(gl.bfloat16).to(gl.float32)
    k8 = (kn2 / k_scale).to(gl.float8e4nv)
    vx = gl.load(nrow + (HQ + HKV + h) * D + dn[None, :], mask=m2, other=0.0).to(gl.float32)
    v8 = (vx / v_scale).to(gl.float8e4nv)
    loc = gl.load(loc_ptr + ntok, mask=jm, other=0).to(gl.int64)
    coff = loc[:, None] * ROW + h * D + dn[None, :]
    gl.store(k_cache + coff, k8, mask=m2)
    gl.store(v_cache + coff, v8, mask=m2)
    kn = kn_s.index(hh)
    vn = vnt_s.index(hh)
    kn.store(k8)
    vn.permute([1, 0]).store(v8)
    fence_async_shared()
    gl.barrier()
    sn = warpgroup_mma(qsm, kn.permute([1, 0]), gl.zeros([R, NP], gl.float32, layout=mma_n), use_acc=False)
    rr = gl.arange(0, R, layout=gl.SliceLayout(1, mma_n))
    cc = gl.arange(0, NP, layout=gl.SliceLayout(0, mma_n))
    okn = (cc[None, :] < L) & (cc[None, :] <= (rr // G)[:, None])
    sn = gl.where(okn, sn, -float("inf"))
    mq = gl.convert_layout(m, gl.SliceLayout(1, mma_n))
    mn = gl.maximum(mq, gl.max(sn, axis=1))
    alpha = gl.exp2((mq - mn) * scale)
    p = gl.exp2(sn * scale - (mn * scale - shift)[:, None])
    l = l * gl.convert_layout(alpha, gl.SliceLayout(1, mma_s)) + gl.convert_layout(gl.sum(p, axis=1),
                                                                                   gl.SliceLayout(1, mma_s))
    o = o * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
    p8 = gl.convert_layout(p.to(gl.float8e4nv), gl.DotOperandLayout(0, mma_o, 4))
    o = warpgroup_mma(p8, vn.permute([1, 0]), o)
    return gl.convert_layout(mn, gl.SliceLayout(1, mma_s)), l, o


@gluon.jit
def _av_lconsumer(qkv_ptr, loc_ptr, seq_ptr, k_cache, v_cache, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty,
                  q_s, kn_s, vnt_s, part_o, part_ml, p, h, hh, b0, lt0, NT, nunits, qkv_stride, scale, shift, k_scale,
                  v_scale, eps, HQ: gl.constexpr, HKV: gl.constexpr, D: gl.constexpr, L: gl.constexpr,
                  BN: gl.constexpr, STAGES: gl.constexpr, VST: gl.constexpr, HPC: gl.constexpr, KF: gl.constexpr,
                  ones_s=None, L1S: gl.constexpr = 0, ICX: gl.constexpr = 0):
    """Consumer warp group of head h over the CTA's units: per unit its request's Q, the half-pipelined tile loop
    (_av_consumer's, with the ring index running on from tb), the block's own keys if the unit holds the
    request's first tile, and the partial in slot p + b."""
    G: gl.constexpr = HQ // HKV
    R: gl.constexpr = L * G
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BN, 32])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, D, 32])
    qsm = q_s.index(hh)
    tb = NT * 0
    for u in range(0, nunits):
        b = b0 + u
        lo = lt0 - lt0 * gl.minimum(u, 1)  # (the first unit may start mid-request)
        seq = gl.load(seq_ptr + b)
        ntu = gl.minimum(gl.cdiv(seq, BN) - lo, NT - tb)
        end = seq
        start = (lo - tb) * BN  # ring tile t holds keys start + t * BN ..
        _av_build_q(qkv_ptr, q_s, b, h, hh, qkv_stride, eps, HQ, D, L)
        fence_async_shared()
        gl.barrier()
        qs = qsm.load(gl.DotOperandLayout(0, mma_s, 4))
        m = gl.full([R], -391.0 if ICX else -float("inf"), gl.float32, layout=gl.SliceLayout(1, mma_s))
        cv = gl.zeros([R], gl.float16, layout=gl.SliceLayout(1, mma_s)) + (scale * 8.0).to(gl.float16)
        if L1S:
            l = gl.zeros([R, 8], gl.float32, layout=gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1],
                                                                             instr_shape=[16, 8, 32]))
        else:
            l = gl.zeros([R], gl.float32, layout=gl.SliceLayout(1, mma_s))
        o = gl.zeros([R, D], gl.float32, layout=mma_o)
        s0 = tb % STAGES
        gmbar.wait(kv_full.index(s0), (tb // STAGES) & 1)
        if KF == 4:
            if ntu > 1:
                gmbar.wait(kv_full.index((tb + 1) % STAGES), ((tb + 1) // STAGES) & 1)
        fence_async_shared()  # K landed by cp.async (generic proxy); wgmma reads it (async proxy); at kf 0 the
        # unit's later tiles go unfenced
        sc = warpgroup_mma(qs, _av_kslice(k_ring, s0, hh, 0, BN, D), gl.zeros([R, BN], gl.float32, layout=mma_s),
                           use_acc=False)
        gmbar.arrive(kv_empty.index(s0))
        if ntu == 1:
            m, l, o, sc = _av_hstep(qs, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, tb, m, l, o, sc, scale,
                                    shift, start, end, hh, False, True, BN, R, D, STAGES, VST, HPC, KF, ones_s, L1S, 0, ICX, cv)
        else:
            m, l, o, sc = _av_hstep(qs, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, tb, m, l, o, sc, scale,
                                    shift, start, end, hh, True, False, BN, R, D, STAGES, VST, HPC, KF, ones_s, L1S, 0, ICX, cv)
            if KF == 4:
                if ntu > 2:  # K of the unit's third tile, acquired and fenced while no wgmma is in flight
                    gmbar.wait(kv_full.index((tb + 2) % STAGES), ((tb + 2) // STAGES) & 1)
                    fence_async_shared()
            for t in range(tb + 1, tb + ntu - 1):
                m, l, o, sc = _av_hstep(qs, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, t, m, l, o, sc,
                                        scale, shift, start, end, hh, True, False, BN, R, D, STAGES, VST, HPC,
                                        KF, ones_s, L1S, 0, ICX, cv)
                if KF == 4:
                    if t + 2 < tb + ntu:
                        gmbar.wait(kv_full.index((t + 2) % STAGES), ((t + 2) // STAGES) & 1)
                        fence_async_shared()
            m, l, o, sc = _av_hstep(qs, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, tb + ntu - 1, m, l, o,
                                    sc, scale, shift, start, end, hh, False, True, BN, R, D, STAGES, VST, HPC,
                                    KF, ones_s, L1S, 0, ICX, cv)
        if ICX:  # J back to the raw-score max the fp32 code after the loop uses
            m = (m - _AV_ICX_DELTA) / cv.to(gl.float32)
        if L1S:  # every column of P x ones is the row sum
            l = gl.convert_layout(gl.max(l, axis=1), gl.SliceLayout(1, mma_s))
        if lo == 0:
            m, l, o = _av_lown(qkv_ptr, loc_ptr, k_cache, v_cache, qsm, kn_s, vnt_s, m, l, o, b, h, hh, qkv_stride,
                               scale, shift, k_scale, v_scale, eps, HQ, HKV, D, L, BN)
        pbase = ((p + b) * HKV + h) * R
        ro = gl.arange(0, R, layout=gl.SliceLayout(1, mma_o))
        do = gl.arange(0, D, layout=gl.SliceLayout(0, mma_o))
        gl.store(part_o + (pbase + ro[:, None]) * D + do[None, :], o)
        r2 = gl.arange(0, R, layout=gl.SliceLayout(1, mma_s))
        gl.store(part_ml + (pbase + r2) * 2, m * scale)
        gl.store(part_ml + (pbase + r2) * 2 + 1, l)
        tb = tb + ntu
    return nunits  # the default partition must yield a value


@gluon.jit
def _av_lean_kernel(qkv_ptr, loc_ptr, ks_ptr, vs_ptr, k_cache, v_cache, pt_ptr, seq_ptr, part_o, part_ml, batch,
                    qkv_stride, pt_stride, sm_scale, eps, shift, P, HQ: gl.constexpr, HKV: gl.constexpr,
                    D: gl.constexpr, L: gl.constexpr, BP: gl.constexpr, BN: gl.constexpr, STAGES: gl.constexpr,
                    VST: gl.constexpr, LR: gl.constexpr, CR: gl.constexpr, VLOAD: gl.constexpr,
                    VT_ALIAS: gl.constexpr, KF: gl.constexpr, L1S: gl.constexpr = 0, RHO: gl.constexpr = None, SPL: gl.constexpr = 0,
                    IR: gl.constexpr = 64, ICX: gl.constexpr = 0):
    """Full verify over P balanced CTAs (lean=P); both KV heads per CTA (whole 128-byte cache rows)."""
    # PDL: let the merge launch now (its own wait covers this grid), then wait for the projection
    gl.inline_asm_elementwise("griddepcontrol.launch_dependents; // dummy $0", "=r", [], dtype=gl.int32,
                              is_pure=False, pack=1)
    gl.inline_asm_elementwise("griddepcontrol.wait; // dummy $0", "=r", [], dtype=gl.int32, is_pure=False,
                              pack=1)
    G: gl.constexpr = HQ // HKV
    R: gl.constexpr = L * G
    ROW: gl.constexpr = HKV * D
    NP: gl.constexpr = 32
    HPC: gl.constexpr = 2
    LOG2E_C: gl.constexpr = 1.4426950408889634
    p = gl.program_id(0)
    k_scale = gl.load(ks_ptr)
    v_scale = gl.load(vs_ptr)
    scale = sm_scale * k_scale * LOG2E_C
    # The CTA's tile range and the request / tile it starts at, from the requests' tile counts. Scalar loads and
    # adds, not tensor reductions: ptxas must see these as uniform, or the ring arithmetic of every partition leaves
    # the uniform datapath (R2UR, convergence barriers: +13% per tile).
    total = p * 0
    for i in gl.static_range(BP):
        total = total + gl.cdiv(gl.load(seq_ptr + i, mask=i < batch, other=0), BN)
    pe = gl.minimum(P, total)
    g0 = gl.minimum((p * total) // pe, total)  # (CTAs from pe on: g0 = g1 = total, no units)
    g1 = gl.minimum(((p + 1) * total) // pe, total)
    nt = g1 - g0
    cend = p * 0
    b0 = p * 0
    c0 = p * 0
    b1 = p * 0
    for i in gl.static_range(BP):
        ni = gl.cdiv(gl.load(seq_ptr + i, mask=i < batch, other=0), BN)
        cend = cend + ni
        d0 = ((cend <= g0) & (i < batch)).to(gl.int32)
        b0 = b0 + d0
        c0 = c0 + ni * d0
        b1 = b1 + ((cend <= g1 - 1) & (i < batch)).to(gl.int32)
    lt0 = g0 - c0
    nunits = b1 - b0 + 1  # (0 when nt = 0)

    k_sl: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=8, rank=2)
    vt_sl: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=8, rank=2)
    vn_sl: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=NP, element_bitwidth=8, rank=2)
    q_s = gl.allocate_shared_memory(gl.float8e4nv, [HPC, R, D], k_sl)
    kn_s = gl.allocate_shared_memory(gl.float8e4nv, [HPC, NP, D], k_sl)
    vnt_s = gl.allocate_shared_memory(gl.float8e4nv, [HPC, D, NP], vn_sl)
    ring_sl: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=HPC * D, element_bitwidth=8, rank=2)
    k_ring = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BN, HPC * D], ring_sl)
    v_ring = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BN, HPC * D], ring_sl)
    vt_ring = gl.allocate_shared_memory(gl.float8e4nv, [VST * HPC, D, BN], vt_sl)
    ones_s = gl.allocate_shared_memory(gl.float8e4nv, [8, BN], vt_sl)  # L1S: P x ones (B operand [BN, 8])
    if L1S:
        ones_s.store(gl.full([8, BN], 1.0, gl.float8e4nv, layout=gl.BlockedLayout([1, 16], [4, 8], [4, 1], [1, 0])))
    kv_full = gmbar.allocate_mbarrier(batch=STAGES)
    kv_empty = gmbar.allocate_mbarrier(batch=STAGES)
    vt_full = gmbar.allocate_mbarrier(batch=VST)
    vt_empty = gmbar.allocate_mbarrier(batch=VST)
    for i in gl.static_range(STAGES):
        gmbar.init(kv_full.index(i), count=128)
        gmbar.init(kv_empty.index(i), count=HPC + 1)
    for i in gl.static_range(VST):
        gmbar.init(vt_full.index(i), count=1)
        gmbar.init(vt_empty.index(i), count=HPC)
    fence_async_shared()
    gl.barrier()
    if SPL == 2:
        gl.warp_specialize([
            (_av_transposer_d, (
            nt, v_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, BN, STAGES, VST, HPC, D, VLOAD, VT_ALIAS)),
            (_av_lissuer, (
            pt_ptr, pt_stride, seq_ptr, b0, lt0, nt, nunits, k_cache, v_cache, k_ring, v_ring, kv_full, kv_empty, BN,
            STAGES, HPC, D, ROW, RHO)),
            (_av_lconsumer, (
            qkv_ptr, loc_ptr, seq_ptr, k_cache, v_cache, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, q_s,
            kn_s, vnt_s, part_o, part_ml, p, 0, 0, b0, lt0, nt, nunits, qkv_stride, scale, shift, k_scale, v_scale, eps,
            HQ, HKV, D, L, BN, STAGES, VST, HPC, KF, ones_s, L1S, ICX)),
            (_av_lconsumer, (
            qkv_ptr, loc_ptr, seq_ptr, k_cache, v_cache, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, q_s,
            kn_s, vnt_s, part_o, part_ml, p, 1, 1, b0, lt0, nt, nunits, qkv_stride, scale, shift, k_scale, v_scale, eps,
            HQ, HKV, D, L, BN, STAGES, VST, HPC, KF, ones_s, L1S, ICX))], [4, 4, 4], [IR, CR, CR])
    elif SPL:
        gl.warp_specialize([
            (_av_lconsumer, (
            qkv_ptr, loc_ptr, seq_ptr, k_cache, v_cache, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, q_s,
            kn_s, vnt_s, part_o, part_ml, p, 0, 0, b0, lt0, nt, nunits, qkv_stride, scale, shift, k_scale, v_scale, eps,
            HQ, HKV, D, L, BN, STAGES, VST, HPC, KF, ones_s, L1S, ICX)),
            (_av_lconsumer, (
            qkv_ptr, loc_ptr, seq_ptr, k_cache, v_cache, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, q_s,
            kn_s, vnt_s, part_o, part_ml, p, 1, 1, b0, lt0, nt, nunits, qkv_stride, scale, shift, k_scale, v_scale, eps,
            HQ, HKV, D, L, BN, STAGES, VST, HPC, KF, ones_s, L1S, ICX)),
            (_av_ltransposer, (
            nt, v_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, BN, STAGES, VST, HPC, D, VLOAD, VT_ALIAS)),
            (_av_lissuer, (
            pt_ptr, pt_stride, seq_ptr, b0, lt0, nt, nunits, k_cache, v_cache, k_ring, v_ring, kv_full, kv_empty, BN,
            STAGES, HPC, D, ROW, RHO))], [4, 4, 4], [CR, LR, IR])
    else:
      gl.warp_specialize([
        (_av_lconsumer, (
        qkv_ptr, loc_ptr, seq_ptr, k_cache, v_cache, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, q_s,
        kn_s, vnt_s, part_o, part_ml, p, 0, 0, b0, lt0, nt, nunits, qkv_stride, scale, shift, k_scale, v_scale, eps,
        HQ, HKV, D, L, BN, STAGES, VST, HPC, KF, ones_s, L1S, ICX)),
        (_av_lconsumer, (
        qkv_ptr, loc_ptr, seq_ptr, k_cache, v_cache, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, q_s,
        kn_s, vnt_s, part_o, part_ml, p, 1, 1, b0, lt0, nt, nunits, qkv_stride, scale, shift, k_scale, v_scale, eps,
        HQ, HKV, D, L, BN, STAGES, VST, HPC, KF, ones_s, L1S, ICX)),
        (_av_lloader, (
        pt_ptr, pt_stride, seq_ptr, b0, lt0, nt, nunits, k_cache, v_cache, k_ring, v_ring, vt_ring, kv_full,
        kv_empty, vt_full, vt_empty, BN, STAGES, VST, HPC, D, ROW, VLOAD, VT_ALIAS, RHO))],
        [4, 4], [CR, LR])


@triton.jit
def _av_lmerge_gate(part_o, part_ml, qkv_ptr, vs_ptr, seq_ptr, out_ptr, qkv_stride, eps, batch, P, HQ: tl.constexpr,
                HKV: tl.constexpr, D: tl.constexpr, L: tl.constexpr, BP: tl.constexpr, BN: tl.constexpr,
                NK: tl.constexpr, USE_PDL: tl.constexpr):
    """_av_merge_gate for lean=P: program (token, KV head) merges its G query heads' rows of request b's partials,
    slots pf + b .. pl + b (NK at a time, online; their range from seq_lens, an input, before the PDL wait), then
    RMSNorm x sigmoid(gate). One program per row (_av_merge_gate's grid, 8x larger) loses ~3 us: the balanced CTAs
    end together, so its CTAs cannot fill SMs as splits finish and launch in one long ramp at the end."""
    if USE_PDL:  # let the next kernel launch now (its own wait covers this grid)
        tl.extra.cuda.gdc_launch_dependents()
    tok = tl.program_id(0)
    h = tl.program_id(1)
    G: tl.constexpr = HQ // HKV
    R: tl.constexpr = L * G
    b = tok // L
    r0 = (tok % L) * G
    i = tl.arange(0, BP)
    nt = tl.cdiv(tl.load(seq_ptr + i, mask=i < batch, other=0), BN)
    total = tl.sum(nt, axis=0)
    pe = tl.minimum(P, total)
    cb = tl.sum(tl.where(i < b, nt, 0), axis=0)
    ntb = tl.sum(tl.where(i == b, nt, 0), axis=0)
    pf = ((cb + 1) * pe - 1) // total
    n = ((cb + ntb) * pe - 1) // total - pf + 1
    if USE_PDL:  # wait for the splits
        tl.extra.cuda.gdc_wait()
    g = tl.arange(0, G)
    d = tl.arange(0, D)
    mx = tl.full([G], -float("inf"), tl.float32)
    den = tl.zeros([G], tl.float32)
    acc = tl.zeros([G, D], tl.float32)
    for k0 in range(0, n, NK):
        k = k0 + tl.arange(0, NK)
        km = k < n
        idx = (((pf + b + k) * HKV + h) * R + r0)[:, None] + g[None, :]
        ms = tl.load(part_ml + idx * 2, mask=km[:, None], other=-float("inf"))
        ls = tl.load(part_ml + idx * 2 + 1, mask=km[:, None], other=0.0)
        mn = tl.maximum(mx, tl.max(ms, axis=0))
        mn = tl.where(mn == -float("inf"), 0.0, mn)
        c = tl.exp2(mx - mn)
        w = tl.exp2(ms - mn[None, :])
        o = tl.load(part_o + idx[:, :, None] * D + d[None, None, :], mask=km[:, None, None], other=0.0)
        acc = acc * c[:, None] + tl.sum(o * w[:, :, None], axis=0)
        den = den * c + tl.sum(w * ls, axis=0)
        mx = mn
    acc = acc / den[:, None] * tl.load(vs_ptr)
    acc = acc.to(tl.bfloat16).to(tl.float32)
    acc = acc * tl.rsqrt(tl.sum(acc * acc, axis=1) / D + eps)[:, None]
    qh = h * G + g
    gate = tl.load(qkv_ptr + tok.to(tl.int64) * qkv_stride + (HQ + 2 * HKV) * D + qh[:, None] * D + d[None, :])
    acc = acc * tl.sigmoid(gate.to(tl.float32))
    tl.store(out_ptr + (tok.to(tl.int64) * HQ + qh[:, None]) * D + d[None, :], acc.to(tl.bfloat16))


def _av_pick(table, batch):
    """A per-batch table's entry: the largest key not above the batch (the smallest key below them all)."""
    keys = sorted(k for k in table if k <= batch)
    return table[keys[-1]] if keys else table[min(table)]


def verify_attention(data, cfg, qkv, tokens, fc):
    """Full-layer verify attention on FP8 wgmma: qkv [T, 2304] BF16 -> [B, L, 1024] BF16 (normed x gated), with the
    block's new K/V rows stored to the FP8 cache. fc: AV_CFG, or AV_B1_CFG at batch 1."""
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    hpc = fc["hpc"]
    # kf 4 holds K of tiles t+1 and t+2 while step t runs: the ring needs a third slot for the loader
    assert fc["kf"] in (0, 1, 4) and (fc["kf"] != 4 or fc["stages"] >= 3), (fc["kf"], fc["stages"])
    page_table = data["page_table"]
    rows = length * (hq // hkv)
    nsplit = _av_pick(fc["split"], batch) if isinstance(fc["split"], dict) else fc["split"]
    lean = _av_pick(fc["lean"], batch) if isinstance(fc["lean"], dict) else fc["lean"]
    if lean:  # (hpc 2)
        part_o = torch.empty(((lean + batch) * hkv, rows, d), dtype=torch.float32, device=qkv.device)
        part_ml = torch.empty(((lean + batch) * hkv, rows, 2), dtype=torch.float32, device=qkv.device)
        out = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=qkv.device)
        bp = triton.next_power_of_2(batch)
        _av_lean_kernel[(lean,)](
            qkv, data["cache_loc"], data["k_scale"], data["v_scale"], data["k_cache"], data["v_cache"], page_table,
            data["seq_lens"], part_o, part_ml, batch, qkv.stride(0), page_table.stride(0),
            cfg["sm_scale"] * cfg["qk_scale_factor"], RMS_EPS, float(fc["p_shift"]), lean, HQ=hq, HKV=hkv, D=d,
            L=length, BP=bp, BN=BN_AV, STAGES=fc["stages"], VST=fc["vst"], LR=fc["lr"], CR=fc["cr"], VLOAD=_AV_VLOAD,
            VT_ALIAS=_AV_VT_ALIAS, KF=fc["kf"], L1S=int(fc.get("l1s", 0)), RHO=_AV_RHO[2], SPL=int(fc.get("lspl", 0)),
            IR=fc.get("ir", 64), ICX=int(fc.get("icx", 0)), num_warps=4,
            maxnreg=fc.get("mreg") or min(fc["cr"], (65536 // (32 * (16 if fc.get("lspl") else 12))) // 8 * 8),
            launch_pdl=True)
        _av_lmerge_gate[(tokens, hkv)](part_o, part_ml, qkv, data["v_scale"], data["seq_lens"], out, qkv.stride(0),
                                       RMS_EPS, batch, lean, HQ=hq, HKV=hkv, D=d, L=length, BP=bp, BN=BN_AV, NK=16,
                                       num_warps=4, **_PDL_KW)
        return out.view(batch, length, hq * d)
    part_o = torch.empty((batch * hkv, nsplit, rows, d), dtype=torch.float32, device=qkv.device)
    part_ml = torch.empty((batch * hkv, nsplit, rows, 2), dtype=torch.float32, device=qkv.device)
    out = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=qkv.device)
    nw = 4 + 4 * hpc + (4 if fc.get("spl") else 0)
    maxnreg = fc.get("mreg") or min(fc["cr"], (65536 // (32 * nw)) // 8 * 8)  # mreg: the launch cap (2 CTAs / SM)
    # (cnt_ptr and out_ptr are not read; see _av_verify_kernel)
    _av_verify_kernel[(batch, hkv // hpc, nsplit)](
        qkv, data["cache_loc"], data["k_scale"], data["v_scale"], data["k_cache"], data["v_cache"], page_table,
        data["seq_lens"], part_o, part_ml, _counter(batch * (hkv // hpc), qkv.device), out, qkv.stride(0),
        page_table.stride(0), cfg["sm_scale"] * cfg["qk_scale_factor"], RMS_EPS, float(fc["p_shift"]),
        HQ=hq, HKV=hkv, D=d, L=length, NSPLIT=nsplit, BN=BN_AV, STAGES=fc["stages"], VST=fc["vst"], HPC=hpc,
        LR=fc["lr"], CR=fc["cr"], VLOAD=_AV_VLOAD, VT_ALIAS=_AV_VT_ALIAS, QREG=fc["qreg"], EQ=int(fc["eq"]),
        KF=fc["kf"], L1S=int(fc.get("l1s", 0)), RHO=_AV_RHO[hpc], BAL=int(fc.get("bal", 0)), TEND=int(fc.get("tend", 0)), SPL=int(fc.get("spl", 0)), IR=fc.get("ir", 64), OSKIP=int(fc.get("oskip", 0)), ICX=int(fc.get("icx", 0)), num_warps=4, maxnreg=maxnreg, launch_pdl=True)
    merge = _av_merge_gate2 if fc.get("m2", 0) else _av_merge_gate  # (m2: own inputs before the PDL wait)
    merge[(tokens, hkv, hq // hkv)](part_o, part_ml, qkv, data["v_scale"], out, qkv.stride(0), RMS_EPS,
                                    HQ=hq, HKV=hkv, D=d, L=length, NPT=nsplit,
                                    NPT2=triton.next_power_of_2(nsplit), num_warps=4,
                                    **(_PDL_KW if fc.get("mpdl", 1) else {"USE_PDL": False}))
    return out.view(batch, length, hq * d)


"""Full-layer decode attention on FP8 wgmma: the attention block of a full (global) layer for one new token per
request, end to end, at batch 1 and batch >= 7 on page size 1.

What it computes
    qkv [B, 2304] BF16 -> [B, 1024] BF16, the input of the o projection: RMSNorm of the query heads and of the step's
    new key (full layers have no RoPE), the new K / V row stored to the E4M3 cache, attention over the request's
    cached keys plus the new one, and the output RMSNorm x sigmoid(gate). `_ad_decode_kernel` runs CTA (request,
    split of the cached keys) with four warp groups: an issuer (cp.async gathers of whole 128-byte cache rows, the
    page-table rows staged ahead in shared memory), a transposer (V -> V^T), and two consumer groups on alternate
    tiles (S^T = K Q^T [64 keys, 8 heads] and O^T += V^T P^T on E4M3 wgmma, FP32 online softmax). The splits are
    merged exactly by the last-arriving split (batch >= 7), or by `_ad_merge_gate` (batch 1, 96 splits).

Where it runs (experiments/clean/LIVE.md)
    Scored [1] (batch 1: AD_B1_CFG, 96 splits, `_ad_merge_gate`), [3] (batch 16: 8 splits) and [5] (batch 32: 4
    splits); tests 6, 10, 12 and nearby 5, 7, 9, 11, 13, 15, 17, 20, 39, 43, 45, 48. kernel_fn routes here full decode
    at batch 1 or >= GLUON_DECODE_MIN_BATCH (7), page size 1, 16 query heads in 2 KV heads, head_dim 64; the rest
    takes attn_legacy_a.py's kernels.

Technique
    - Keys as the wgmma M dimension (64 keys x 8 query heads per KV head), so one token's 8 heads fill an m64 tile;
      Q and K in E4M3, P rounded to E4M3 into shared memory as the B operand of O^T = V^T P^T.
    - Whole 128-byte cache rows (both KV heads) per gather: 3.6-3.9 TB/s against 2.5 for 64-byte half rows.
    - Warp-specialized ring (issuer, transposer, two consumer groups) at 128 registers per thread, two CTAs per SM,
      so the DRAM stream never waits on the softmax; V lands in rho row order so the transpose is conflict-free.
    - Splits sized to one wave ("fill" below batch 16), the merge by the last arriver or a separate PDL kernel, and
      TRIG lets the o projection launch at this kernel's start, taking SMs as its tail frees them.
    Measured (forge H200, paired cold-L2 graph replays in the layer, experiments/attn/ATTN.md part 2): the FP8 decode
    kernel against the Triton split-K path it replaced about +0.15% of score; rounds 3-4 (the FP8 wgmma consumer,
    two consumer groups, early trigger) about +0.3%.

Invariants
    SM90 (wgmma, cp.async, mbarriers, setmaxnreg, PDL). Page size 1, E4M3 KV cache with per-tensor scales, BF16
    activations, head_dim 64, 16 query heads in 2 KV heads. Q.K and P.V in E4M3 with FP32 accumulation, FP32 softmax
    over every key; every wgmma read of a cp.async- or st.shared-written tile is behind an async-proxy fence. The new
    cache row is bit-identical to `_qk_norm_fp8_store`'s.

Provenance
    Ours (the attn session: experiments/attn/attn_decode*.py, ATTN.md part 2; `_ad_merge_gate` and the batch-1 launch
    from parts 5 and 8), derived in structure from team bigboateng's `_g_full_decode` (the last-arrival merge, the new
    key added on split 0, the RMSNorm x sigmoid(gate) epilogue), from
    https://github.com/operatorstack/open-kernel-challenge-solutions, MIT License:

    MIT License

    Copyright (c) 2026 bigboateng

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

Uses from other parts: `_counter` (attn_fused.py), `_PDL_KW`, RMS_EPS (header). Used by: kernel_fn (layer.py).
"""


BN_AD = 128

# The loader's V^T layouts (as attn_verify's): a 128 x 64 V tile read 4 keys x 16 dims per thread from a ring in rho
# order, stored through a view of the 128B-swizzled V^T [64, 128] indexed by ring row (V^T column k gets key
# sigma(k), sigma: key bits 1..3 rotated).
_AD_VLOAD = gl.DistributedLinearLayout(reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [16, 0], [8, 0]],
                                       lane_bases=[[2, 0], [4, 0], [1, 0], [32, 0], [64, 0]],
                                       warp_bases=[[0, 16], [0, 32]], block_bases=[], shape=[BN_AD, 64])
_AD_VT_ALIAS = gl.SharedLinearLayout(offset_bases=[[16, 0], [8, 0], [2, 0], [4, 0], [1, 0], [32, 0], [64, 0], [1, 1],
                                                   [32, 2], [64, 4], [0, 8], [0, 16], [0, 32]])
# The V ring slot viewed with its rows in rho order (key k at physical row rho(k), the 128B swizzle on the physical
# row): cp.async writes V through it, so one page-table gather serves K and V.
_AD_VRHO = gl.SharedLinearLayout(offset_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [16, 16],
                                               [2, 32], [4, 64], [8, 0], [1, 0], [32, 0], [64, 0]])


# The consumers' P_h stored as the K-major B operand [8 query heads, 128 columns] of O_h^T = V_h^T P_h^T,
# column c holding key sigma(c) as the V^T ring does (128B swizzle: chunk ^= row); this view takes [128 keys, 8 heads].
_AD_P_ALIAS = gl.SharedLinearLayout(offset_bases=[[1, 0], [8, 0], [2, 0], [4, 0], [16, 0], [32, 0], [64, 0], [16, 1],
                                                  [32, 2], [64, 4]])

@gluon.jit
def _ad_gdc_wait():
    gl.inline_asm_elementwise("griddepcontrol.wait; // dummy $0", "=r", [], dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _ad_gdc_launch():
    gl.inline_asm_elementwise("griddepcontrol.launch_dependents; // dummy $0", "=r", [], dtype=gl.int32,
                              is_pure=False, pack=1)


@gluon.jit
def _ad_issue(start, end, k_cache, v_cache, k_ring, v_ring, kv_full, tn, slot, rk, kn, dq, BN: gl.constexpr,
              ROW: gl.constexpr, VRHO: gl.constexpr):
    """cp.async gather of tile tn (page-table rows rk) into ring slot `slot`: one copy per 16 bytes of whole rows; V
    lands in rho row order through the slot's VRHO view."""
    m = ((start + tn * BN + kn) < end)[:, None] & (dq[None, :] < ROW)
    off = rk.to(gl.int64)[:, None] * ROW + dq[None, :]
    gcp.async_copy_global_to_shared(k_ring.index(slot), k_cache + off, mask=m)
    gcp.async_copy_global_to_shared(v_ring.index(slot)._reinterpret(gl.float8e4nv, [BN, ROW], VRHO), v_cache + off,
                                    mask=m)
    gcp.mbarrier_arrive(kv_full.index(slot), increment_count=False)


@gluon.jit
def _ad_issuer(pt_row, start, ntiles, end, k_cache, v_cache, k_ring, v_ring, kv_full, kv_empty, pt_ring,
               BN: gl.constexpr, STAGES: gl.constexpr, ROW: gl.constexpr, VRHO: gl.constexpr, PST: gl.constexpr,
               sq, PTW: gl.constexpr):
    """Issuer warp group: only cp.async, STAGES tiles ahead; a slot is reissued once its readers released it. The
    page-table rows go through shared memory by cp.async PST tiles ahead (the copy group committed with tile t's K/V
    also carries tile t+PST's rows), so no issue waits for a page-table round trip."""
    ld: gl.constexpr = gl.BlockedLayout([1, 16], [32 // (ROW // 16), ROW // 16], [4, 1], [1, 0])
    pl: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    kn = gl.arange(0, BN, layout=gl.SliceLayout(1, ld))
    dq = gl.arange(0, ROW, layout=gl.SliceLayout(0, ld))
    pn = gl.arange(0, BN, layout=pl)
    for i in gl.static_range(PST):
        n = start + i * BN + pn
        gcp.async_copy_global_to_shared(pt_ring.index(i), pt_row + n, mask=n < end)
        gcp.commit_group()
    if PTW:  # (ptw) the range was cut from the page table's width: clip it to this request's keys
        end = gl.minimum(end, gl.load(sq))
        ntiles = gl.maximum(gl.cdiv(end - start, BN), 0)
    for t in range(0, ntiles):
        slot = t % STAGES
        gcp.wait_group(PST - 1)
        gl.barrier()  # every thread's page-table copies of tile t have landed
        rk = pt_ring.index(t % PST).load(gl.SliceLayout(1, ld))
        gmbar.wait(kv_empty.index(slot), ((t // STAGES) & 1) ^ 1)
        _ad_issue(start, end, k_cache, v_cache, k_ring, v_ring, kv_full, t, slot, rk, kn, dq, BN, ROW, VRHO)
        gl.barrier()  # every thread has read tile t's rows before the slot is refilled
        n = start + (t + PST) * BN + pn
        gcp.async_copy_global_to_shared(pt_ring.index(t % PST), pt_row + n, mask=n < end)
        gcp.commit_group()


@gluon.jit
def _ad_transposer(ntiles, v_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, BN: gl.constexpr,
                   STAGES: gl.constexpr, VST: gl.constexpr, D: gl.constexpr, VLOAD: gl.constexpr,
                   VT_ALIAS: gl.constexpr, start, end, sq, PTW: gl.constexpr):
    """Transposer warp group: each landed V tile (rho order) into the V^T ring (the consumers fence before their
    wgmma reads it)."""
    if PTW:  # (ptw) the range was cut from the page table's width: clip it to this request's keys
        end = gl.minimum(end, gl.load(sq))
        ntiles = gl.maximum(gl.cdiv(end - start, BN), 0)
    for t in range(0, ntiles):
        slot = t % STAGES
        gmbar.wait(kv_full.index(slot), (t // STAGES) & 1)
        j = t % VST
        gmbar.wait(vt_empty.index(j), ((t // VST) & 1) ^ 1)
        for i in gl.static_range(2):
            vt_ring.index(j * 2 + i)._reinterpret(gl.float8e4nv, [BN, D], VT_ALIAS).store(
                v_ring.index(slot).slice(i * D, D, dim=1).load(VLOAD))
        gl.barrier()
        gmbar.arrive(vt_full.index(j))
        gmbar.arrive(kv_empty.index(slot))


@gluon.jit
def _ad_cwg_core(qkv_ptr, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, scr_o, scr_m, scr_l, q_s, p_s, b,
                 start, end, ntiles, qkv_stride, scale, shift, eps, HQ: gl.constexpr, D: gl.constexpr, BN: gl.constexpr,
                 STAGES: gl.constexpr, VST: gl.constexpr, P_ALIAS: gl.constexpr, X: gl.constexpr, NCG: gl.constexpr,
                 sq, PTW: gl.constexpr):
    """The consumer warp group on FP8 wgmma: per 64-key half x and KV head h, S^T = K Q_h^T [64 keys, 8 heads]
    straight from the K ring; online softmax over keys (one cross-warp max per tile, the row sums kept per thread);
    P_h (E4M3) into shared memory; O_h^T += V_h^T P_h^T [64 dims, 8 heads] straight from the V^T ring. Returns the
    state through shared memory (scr_*) as [16, 64] / [16]. Group X of NCG takes tiles X, X + NCG, ..."""
    G: gl.constexpr = 8
    HB: gl.constexpr = 64  # keys per wgmma (M)
    mma8: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 8, 32])
    if PTW:  # (ptw) the range was cut from the page table's width: clip it to this request's keys
        end = gl.minimum(end, gl.load(sq))
        ntiles = gl.maximum(gl.cdiv(end - start, BN), 0)
    _ad_gdc_wait()
    # Q_h [8 heads, 64 dims] E4M3 into shared memory (RMSNorm, BF16, E4M3), the B operand of S^T.
    ql: gl.constexpr = gl.BlockedLayout([1, 4], [2, 16], [4, 1], [1, 0])
    qg = gl.arange(0, G, layout=gl.SliceLayout(1, ql))
    qd = gl.arange(0, D, layout=gl.SliceLayout(0, ql))
    for h in gl.static_range(2):
        qptr = qkv_ptr + b.to(gl.int64) * qkv_stride + (h * G + qg)[:, None] * D
        qx = gl.load(qptr + qd[None, :]).to(gl.float32)
        qinv = gl.rsqrt(gl.sum(qx * qx, axis=1) / D + eps)
        qn = (qx * qinv[:, None]).to(gl.bfloat16).to(gl.float32)
        q_s.index(h).store(qn.to(gl.float8e4nv))
    fence_async_shared()
    gl.barrier()
    sl: gl.constexpr = gl.SliceLayout(0, mma8)
    m0 = gl.full([G], -float("inf"), gl.float32, layout=sl)
    m1 = gl.full([G], -float("inf"), gl.float32, layout=sl)
    l0 = gl.zeros([HB, G], gl.float32, layout=mma8)
    l1 = gl.zeros([HB, G], gl.float32, layout=mma8)
    o0 = gl.zeros([D, G], gl.float32, layout=mma8)
    o1 = gl.zeros([D, G], gl.float32, layout=mma8)
    rk = gl.arange(0, HB, layout=gl.SliceLayout(1, mma8))
    for t in range(X, ntiles, NCG):
        slot = t % STAGES
        gmbar.wait(kv_full.index(slot), (t // STAGES) & 1)
        fence_async_shared()  # K landed by cp.async (generic proxy), read by wgmma (async proxy)
        kt = k_ring.index(slot)
        z = gl.zeros([HB, G], gl.float32, layout=mma8)
        s00 = warpgroup_mma(kt.slice(0, HB, dim=0).slice(0, D, dim=1), q_s.index(0).permute([1, 0]), z, use_acc=False,
                            is_async=True)
        s10 = warpgroup_mma(kt.slice(HB, HB, dim=0).slice(0, D, dim=1), q_s.index(0).permute([1, 0]), z, use_acc=False,
                            is_async=True)
        s01 = warpgroup_mma(kt.slice(0, HB, dim=0).slice(D, D, dim=1), q_s.index(1).permute([1, 0]), z, use_acc=False,
                            is_async=True)
        s11 = warpgroup_mma(kt.slice(HB, HB, dim=0).slice(D, D, dim=1), q_s.index(1).permute([1, 0]), z, use_acc=False,
                            is_async=True)
        s00, s10, s01, s11 = warpgroup_mma_wait(0, deps=[s00, s10, s01, s11])
        gmbar.arrive(kv_empty.index(slot))
        base = start + t * BN
        ok0 = ((base + rk) < end)[:, None]
        ok1 = ((base + HB + rk) < end)[:, None]
        s00 = gl.where(ok0, s00, -float("inf"))
        s10 = gl.where(ok1, s10, -float("inf"))
        s01 = gl.where(ok0, s01, -float("inf"))
        s11 = gl.where(ok1, s11, -float("inf"))
        mn0 = gl.maximum(m0, gl.max(gl.maximum(s00, s10), axis=0))  # one cross-warp reduction per head
        mn1 = gl.maximum(m1, gl.max(gl.maximum(s01, s11), axis=0))
        mu0 = gl.where(mn0 == -float("inf"), 0.0, mn0)
        mu1 = gl.where(mn1 == -float("inf"), 0.0, mn1)
        a0 = gl.exp2((m0 - mu0) * scale)
        a1 = gl.exp2((m1 - mu1) * scale)
        c0 = (mu0 * scale - shift)[None, :]
        c1 = (mu1 * scale - shift)[None, :]
        p00 = gl.exp2(s00 * scale - c0)
        p10 = gl.exp2(s10 * scale - c0)
        p01 = gl.exp2(s01 * scale - c1)
        p11 = gl.exp2(s11 * scale - c1)
        l0 = l0 * a0[None, :] + p00 + p10
        l1 = l1 * a1[None, :] + p01 + p11
        m0 = mn0
        m1 = mn1
        # P_h [128 keys, 8 heads] (key = 64 x + row) through the sigma view; the last PV read of p_s is complete
        pv0 = gl.reshape(gl.permute(gl.join(p00, p10), [2, 0, 1]), [BN, G])
        pv1 = gl.reshape(gl.permute(gl.join(p01, p11), [2, 0, 1]), [BN, G])
        p_s.index(0)._reinterpret(gl.float8e4nv, [BN, G], P_ALIAS).store(pv0.to(gl.float8e4nv))
        p_s.index(1)._reinterpret(gl.float8e4nv, [BN, G], P_ALIAS).store(pv1.to(gl.float8e4nv))
        fence_async_shared()
        gl.barrier()
        j = t % VST
        gmbar.wait(vt_full.index(j), (t // VST) & 1)
        fence_async_shared()  # V^T stored by the transposer with plain stores
        o0 = warpgroup_mma(vt_ring.index(j * 2), p_s.index(0).permute([1, 0]), o0 * a0[None, :], is_async=True)
        o1 = warpgroup_mma(vt_ring.index(j * 2 + 1), p_s.index(1).permute([1, 0]), o1 * a1[None, :], is_async=True)
        o0, o1 = warpgroup_mma_wait(0, deps=[o0, o1])
        gmbar.arrive(vt_empty.index(j))
    # [64 dims, 8 heads] -> rows h*8.. of [16, 64] through shared memory, the row sums reduced over the keys.
    scr_o.slice(0, G, dim=0).permute((1, 0)).store(o0)
    scr_o.slice(G, G, dim=0).permute((1, 0)).store(o1)
    scr_m.slice(0, G).store(m0)
    scr_m.slice(G, G).store(m1)
    scr_l.slice(0, G).store(gl.sum(l0, axis=0))
    scr_l.slice(G, G).store(gl.sum(l1, axis=0))
    gl.barrier()


@gluon.jit
def _ad_cwg0(qkv_ptr, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, scr_o, scr_m, scr_l, q_s, p_s, b, start,
             end, ntiles, qkv_stride, scale, shift, eps, HQ: gl.constexpr, D: gl.constexpr, BN: gl.constexpr,
             STAGES: gl.constexpr, VST: gl.constexpr, P_ALIAS: gl.constexpr, NCG: gl.constexpr, sq,
             PTW: gl.constexpr):
    """Consumer group 0 (the default partition, even tiles): its state in the epilogue's layouts."""
    _ad_cwg_core(qkv_ptr, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, scr_o, scr_m, scr_l, q_s, p_s, b,
                 start, end, ntiles, qkv_stride, scale, shift, eps, HQ, D, BN, STAGES, VST, P_ALIAS, 0, NCG, sq,
                 PTW)
    o2_l: gl.constexpr = gl.SliceLayout(0, gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[4, 1, 1],
                                                                     instr_shape=[1, 16, 8]))
    sr_l: gl.constexpr = gl.SliceLayout(1, o2_l)
    return scr_m.load(sr_l), scr_l.load(sr_l), scr_o.load(o2_l)


@gluon.jit
def _ad_cwg1(qkv_ptr, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, scr_o, scr_m, scr_l, q_s, p_s, b, start,
             end, ntiles, qkv_stride, scale, shift, eps, HQ: gl.constexpr, D: gl.constexpr, BN: gl.constexpr,
             STAGES: gl.constexpr, VST: gl.constexpr, P_ALIAS: gl.constexpr, NCG: gl.constexpr, sq,
             PTW: gl.constexpr):
    """Consumer group 1 (odd tiles): its state stays in its own scratch for the epilogue."""
    _ad_cwg_core(qkv_ptr, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, scr_o, scr_m, scr_l, q_s, p_s, b,
                 start, end, ntiles, qkv_stride, scale, shift, eps, HQ, D, BN, STAGES, VST, P_ALIAS, 1, NCG, sq,
                 PTW)


@gluon.jit
def _ad_decode_kernel(qkv_ptr, loc_ptr, ks_ptr, vs_ptr, k_cache, v_cache, pt_ptr, seq_ptr, part_o, part_ml, cnt_ptr,
                      out_ptr, cs_ptr, qkv_stride, pt_stride, sm_scale, eps, shift,
                      HQ: gl.constexpr, HKV: gl.constexpr, D: gl.constexpr, NSPLIT: gl.constexpr,
                      NSP2: gl.constexpr, BN: gl.constexpr, STAGES: gl.constexpr, VST: gl.constexpr,
                      LR: gl.constexpr, CR: gl.constexpr, VLOAD: gl.constexpr, VT_ALIAS: gl.constexpr,
                      IR: gl.constexpr, VRHO: gl.constexpr, PST: gl.constexpr, TRIG: gl.constexpr,
                      P_ALIAS: gl.constexpr, PM: gl.constexpr, BAL: gl.constexpr = 0,
                      TEND: gl.constexpr = 0, PTW: gl.constexpr = 0, MNK: gl.constexpr = 0, maxk=0):
    """Full decode: CTA (request, split of the cached keys). An issuer warp group gathers 128-key tiles
    (whole 128-byte rows of both KV heads, page-table rows staged PST tiles ahead in shared memory) into the K/V
    ring by cp.async, V landing in rho row order; a transposer warp group turns each V tile into V^T; two consumer
    warp groups take alternate tiles (S^T = K Q^T and O^T += V^T P^T on E4M3 wgmma, FP32 online softmax) and merge
    their states; split 0 adds the step's own key (normed, stored to the FP8 cache). Then the partial, merged by the
    last-arriving split with the norm-gate, or by `_ad_merge_gate` (PM). TRIG: the next kernel launches at this
    one's start. cs_ptr is not read (full layers have no RoPE); it stays so the parameter layout is unchanged."""
    G: gl.constexpr = HQ // HKV
    ROW: gl.constexpr = HKV * D
    W: gl.constexpr = 4
    LOG2E_C: gl.constexpr = 1.4426950408889634
    if TRIG == 1:
        _ad_gdc_launch()
    b = gl.program_id(0)
    s = gl.program_id(1)
    if PTW:  # (ptw) the page table's width, a shape: the partitions clip to seq themselves
        seq = maxk
    else:
        seq = gl.load(seq_ptr + b)
    sq = seq_ptr + b
    k_scale = gl.load(ks_ptr)
    v_scale = gl.load(vs_ptr)
    scale = sm_scale * k_scale * LOG2E_C
    lo = seq * 0  # full layers attend from key 0
    if BAL:  # balanced: split s takes tiles s*T/S .. (s+1)*T/S - 1 of the T tiles
        ntot = gl.cdiv(seq - lo, BN)
        t0 = (s * ntot) // NSPLIT
        t1 = ((s + 1) * ntot) // NSPLIT
        start = lo + t0 * BN
        end = gl.minimum(lo + t1 * BN, seq)
        ntiles = t1 - t0
    else:
        chunk = gl.cdiv(gl.cdiv(seq - lo, NSPLIT), BN) * BN
        start = lo + s * chunk
        end = gl.minimum(start + chunk, seq)
        ntiles = gl.maximum(gl.cdiv(end - start, BN), 0)

    ring_sl: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=8, rank=2)
    k_ring = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BN, ROW], ring_sl)
    v_ring = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BN, ROW], ring_sl)
    vt_ring = gl.allocate_shared_memory(gl.float8e4nv, [VST * HKV, D, BN], ring_sl)
    kv_full = gmbar.allocate_mbarrier(batch=STAGES)
    kv_empty = gmbar.allocate_mbarrier(batch=STAGES)
    vt_full = gmbar.allocate_mbarrier(batch=VST)
    vt_empty = gmbar.allocate_mbarrier(batch=VST)
    for i in gl.static_range(STAGES):
        gmbar.init(kv_full.index(i), count=128)
        gmbar.init(kv_empty.index(i), count=2)  # the consumers, and the transposer
    for i in gl.static_range(VST):
        gmbar.init(vt_full.index(i), count=1)
        gmbar.init(vt_empty.index(i), count=1)
    pt_ring = gl.allocate_shared_memory(gl.int32, [PST, BN], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    flat1: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    scr_o = gl.allocate_shared_memory(gl.float32, [HQ, D], flat)
    scr_m = gl.allocate_shared_memory(gl.float32, [HQ], flat1)
    scr_l = gl.allocate_shared_memory(gl.float32, [HQ], flat1)
    fence_async_shared()
    gl.barrier()
    pt_row = pt_ptr + b.to(gl.int64) * pt_stride
    # two FP8-wgmma consumer groups on alternate tiles, each with its own Q, P and scratch
    q_s = gl.allocate_shared_memory(gl.float8e4nv, [HKV, G, D],
                                    gl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=8, rank=2))
    p_s = gl.allocate_shared_memory(gl.float8e4nv, [HKV, G, BN], ring_sl)
    q_s1 = gl.allocate_shared_memory(gl.float8e4nv, [HKV, G, D],
                                     gl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=8, rank=2))
    p_s1 = gl.allocate_shared_memory(gl.float8e4nv, [HKV, G, BN], ring_sl)
    scr1_o = gl.allocate_shared_memory(gl.float32, [HQ, D], flat)
    scr1_m = gl.allocate_shared_memory(gl.float32, [HQ], flat1)
    scr1_l = gl.allocate_shared_memory(gl.float32, [HQ], flat1)
    mt, lt, ot = gl.warp_specialize(
        [(_ad_cwg0, (qkv_ptr, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, scr_o, scr_m, scr_l,
                     q_s, p_s, b, start, end, ntiles, qkv_stride, scale, shift, eps, HQ, D, BN, STAGES, VST, P_ALIAS,
                     2, sq, PTW)),
         (_ad_cwg1, (qkv_ptr, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, scr1_o, scr1_m,
                     scr1_l, q_s1, p_s1, b, start, end, ntiles, qkv_stride, scale, shift, eps, HQ, D, BN, STAGES,
                     VST, P_ALIAS, 2, sq, PTW)),
         (_ad_transposer, (ntiles, v_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, BN, STAGES, VST, D,
                           VLOAD, VT_ALIAS, start, end, sq, PTW)),
         (_ad_issuer, (pt_row, start, ntiles, end, k_cache, v_cache, k_ring, v_ring, kv_full, kv_empty, pt_ring, BN, STAGES,
                       ROW, VRHO, PST, sq, PTW))],
        [4, 4, 4], [CR, LR, IR])

    mma3: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[W, 1, 1], instr_shape=[1, 16, 8])
    o2_l: gl.constexpr = gl.SliceLayout(0, mma3)
    sr_l: gl.constexpr = gl.SliceLayout(1, o2_l)
    sd_l: gl.constexpr = gl.SliceLayout(0, o2_l)
    # group 1's state, from its own scratch
    m1 = scr1_m.load(sr_l)
    l1 = scr1_l.load(sr_l)
    o1 = scr1_o.load(o2_l)
    mn = gl.maximum(mt, m1)
    mz = gl.where(mn == -float("inf"), 0.0, mn)
    a0 = gl.exp2((mt - mz) * scale)
    a1 = gl.exp2((m1 - mz) * scale)
    lt = lt * a0 + l1 * a1
    ot = ot * a0[:, None] + o1 * a1[:, None]
    mt = mn
    rr = gl.arange(0, HQ, layout=sr_l)
    dd = gl.arange(0, D, layout=sd_l)
    qrow = qkv_ptr + b.to(gl.int64) * qkv_stride
    # The gate is needed only by the last-arriving split, after its atomic: load it now, off that serial tail.
    gate_pre = gl.load(qrow + (HQ + 2 * HKV) * D + rr[:, None] * D + dd[None, :])
    if MNK == 0:  # (mnk: the merge attends and stores the step's own key)
        if s == 0:
            # The step's own key: normalized, E4M3, stored to the cache; attended by every query row of its KV head.
            hr = rr // G
            kx = gl.load(qrow + (HQ + hr[:, None]) * D + dd[None, :]).to(gl.float32)
            kinv = gl.rsqrt(gl.sum(kx * kx, axis=1) / D + eps)
            kn = (kx * kinv[:, None]).to(gl.bfloat16).to(gl.float32)
            k8 = (kn / k_scale).to(gl.float8e4nv)
            vx = gl.load(qrow + (HQ + HKV + hr[:, None]) * D + dd[None, :]).to(gl.float32)
            v8 = (vx / v_scale).to(gl.float8e4nv)
            loc = gl.load(loc_ptr + b).to(gl.int64)
            first = (rr % G) == 0
            coff = loc * ROW + hr[:, None] * D + dd[None, :]
            gl.store(k_cache + coff, k8, mask=first[:, None] & (dd[None, :] < D))
            gl.store(v_cache + coff, v8, mask=first[:, None] & (dd[None, :] < D))
            qx = gl.load(qrow + rr[:, None] * D + dd[None, :]).to(gl.float32)
            qinv = gl.rsqrt(gl.sum(qx * qx, axis=1) / D + eps)
            qf = (qx * qinv[:, None]).to(gl.bfloat16).to(gl.float32)
            qf = qf.to(gl.float8e4nv).to(gl.float32)
            sn = gl.sum(qf * k8.to(gl.float32), axis=1)
            mn = gl.maximum(mt, sn)
            an = gl.exp2((mt - mn) * scale)
            pn = gl.exp2((sn - mn) * scale + shift)
            lt = lt * an + pn
            ot = ot * an[:, None] + pn[:, None] * v8.to(gl.float32)
            mt = mn
    pbase = (b * NSPLIT + s) * HQ
    gl.store(part_o + (pbase + rr[:, None]) * D + dd[None, :], ot)
    gl.store(part_ml + (pbase + rr) * 2, mt * scale)
    gl.store(part_ml + (pbase + rr) * 2 + 1, lt)

    if TEND:  # the merge launches as the split CTAs finish (their partials are stored)
        _ad_gdc_launch()
    if not PM:  # (PM: _ad_merge_gate merges the splits, one program per query head)
        gl.barrier()
        done = gl.atomic_add(cnt_ptr + b, 1)
        if done == NSPLIT - 1:
            # Every split's partial in one batch of loads (one L2 round trip), then the exact merge, norm and gate.
            L3: gl.constexpr = gl.BlockedLayout([1, 1, 4], [1, 2, 16], [1, 4, 1], [2, 1, 0])
            si = gl.arange(0, NSP2, layout=gl.SliceLayout(1, gl.SliceLayout(2, L3)))
            ri = gl.arange(0, HQ, layout=gl.SliceLayout(0, gl.SliceLayout(2, L3)))
            di = gl.arange(0, D, layout=gl.SliceLayout(0, gl.SliceLayout(1, L3)))
            sm = (si < NSPLIT)[:, None] & (ri[None, :] < HQ)
            pidx = (b * NSPLIT + si)[:, None] * HQ + ri[None, :]
            ms = gl.load(part_ml + pidx * 2, mask=sm, other=-float("inf"), cache_modifier=".cg")
            ls = gl.load(part_ml + pidx * 2 + 1, mask=sm, other=0.0, cache_modifier=".cg")
            os = gl.load(part_o + pidx[:, :, None] * D + di[None, None, :], mask=sm[:, :, None] & (di[None, None, :] < D),
                         other=0.0, cache_modifier=".cg")
            mx = gl.max(ms, axis=0)
            mx = gl.where(mx == -float("inf"), 0.0, mx)
            wj = gl.exp2(ms - mx[None, :])
            lsum = gl.sum(wj * ls, axis=0)
            acc = gl.sum(os * wj[:, :, None], axis=0)
            o2: gl.constexpr = gl.SliceLayout(0, L3)
            lsum = gl.convert_layout(lsum, gl.SliceLayout(1, o2))
            acc = (acc / lsum[:, None] * v_scale).to(gl.bfloat16).to(gl.float32)
            acc = acc * gl.rsqrt(gl.sum(acc * acc, axis=1) / D + eps)[:, None]
            gate = gl.convert_layout(gate_pre, o2).to(gl.float32)
            acc = acc * (1.0 / (1.0 + gl.exp(-gate)))
            ro = gl.arange(0, HQ, layout=gl.SliceLayout(1, o2))
            do = gl.arange(0, D, layout=gl.SliceLayout(0, o2))
            gl.store(out_ptr + (b.to(gl.int64) * HQ + ro[:, None]) * D + do[None, :], acc.to(gl.bfloat16))
            gl.atomic_xchg(cnt_ptr + b, 0)


@triton.jit
def _ad_merge_gate(part_o, part_ml, qkv_ptr, vs_ptr, out_ptr, qkv_stride, eps, HQ: tl.constexpr, HKV: tl.constexpr,
                   D: tl.constexpr, NSPLIT: tl.constexpr, NSP2: tl.constexpr, USE_PDL: tl.constexpr):
    """Program (request b, query head r) merges row r of every split exactly, then RMSNorm x sigmoid(gate),
    as the in-kernel last-arriver merge does; under PDL it lets the o projection launch at its start."""
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    b = tl.program_id(0)
    r = tl.program_id(1)
    k = tl.arange(0, NSP2)
    km = k < NSPLIT
    idx = (b * NSPLIT + k) * HQ + r
    ms = tl.load(part_ml + idx * 2, mask=km, other=-float("inf"))
    ls = tl.load(part_ml + idx * 2 + 1, mask=km, other=0.0)
    mx = tl.max(ms, axis=0)
    mx = tl.where(mx == -float("inf"), 0.0, mx)
    w = tl.exp2(ms - mx)
    d = tl.arange(0, D)
    o = tl.load(part_o + idx[:, None] * D + d[None, :], mask=km[:, None], other=0.0)
    acc = (tl.sum(o * w[:, None], axis=0) / tl.sum(w * ls, axis=0) * tl.load(vs_ptr)).to(tl.bfloat16).to(tl.float32)
    acc = acc * tl.rsqrt(tl.sum(acc * acc, axis=0) / D + eps)
    gate = tl.load(qkv_ptr + b.to(tl.int64) * qkv_stride + (HQ + 2 * HKV) * D + r * D + d).to(tl.float32)
    acc = acc * (1.0 / (1.0 + tl.exp(-gate)))
    tl.store(out_ptr + (b.to(tl.int64) * HQ + r) * D + d, acc.to(tl.bfloat16))


@triton.jit
def _ad_merge_gate2(part_o, part_ml, qkv_ptr, ks_ptr, vs_ptr, loc_ptr, k_cache, v_cache, out_ptr, qkv_stride, sm_scale,
                    eps, shift, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, NSPLIT: tl.constexpr,
                    NSP2: tl.constexpr, MNK: tl.constexpr, USE_PDL: tl.constexpr):
    """_ad_merge_gate (attn-qlen1's m2): the step's own inputs (the gate; with MNK the new q / k / v row) are read
    before the PDL wait, while the splits still run (they are kernel inputs, never written by the splits); only the
    partials are read after it. MNK: the step's own key joins as one more partial (m = s scale, l = 2^shift,
    o = 2^shift v, as split 0 added it), and program r = 0 mod G stores its KV head's new E4M3 row."""
    G: tl.constexpr = HQ // HKV
    ROW: tl.constexpr = HKV * D
    LOG2E_C: tl.constexpr = 1.4426950408889634
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    b = tl.program_id(0)
    r = tl.program_id(1)
    d = tl.arange(0, D)
    qrow = qkv_ptr + b.to(tl.int64) * qkv_stride
    gate = tl.load(qrow + (HQ + 2 * HKV) * D + r * D + d).to(tl.float32)
    v_scale = tl.load(vs_ptr)
    if MNK:
        k_scale = tl.load(ks_ptr)
        h = r // G
        qx = tl.load(qrow + r * D + d).to(tl.float32)
        kx = tl.load(qrow + (HQ + h) * D + d).to(tl.float32)
        vx = tl.load(qrow + (HQ + HKV + h) * D + d).to(tl.float32)
        loc = tl.load(loc_ptr + b).to(tl.int64)
        kn = (kx * tl.rsqrt(tl.sum(kx * kx, axis=0) / D + eps)).to(tl.bfloat16).to(tl.float32)
        k8 = (kn / k_scale).to(tl.float8e4nv)
        v8 = (vx / v_scale).to(tl.float8e4nv)
        qf = (qx * tl.rsqrt(tl.sum(qx * qx, axis=0) / D + eps)).to(tl.bfloat16).to(tl.float32)
        qf = qf.to(tl.float8e4nv).to(tl.float32)
        mnew = tl.sum(qf * k8.to(tl.float32), axis=0) * (sm_scale * k_scale * LOG2E_C)
        first = (d < D) & (r % G == 0)
        tl.store(k_cache + loc * ROW + h * D + d, k8, mask=first)
        tl.store(v_cache + loc * ROW + h * D + d, v8, mask=first)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    k = tl.arange(0, NSP2)
    km = k < NSPLIT
    idx = (b * NSPLIT + k) * HQ + r
    ms = tl.load(part_ml + idx * 2, mask=km, other=-float("inf"))
    ls = tl.load(part_ml + idx * 2 + 1, mask=km, other=0.0)
    o = tl.load(part_o + idx[:, None] * D + d[None, :], mask=km[:, None], other=0.0)
    mx = tl.max(ms, axis=0)
    if MNK:
        mx = tl.maximum(mx, mnew)
    mx = tl.where(mx == -float("inf"), 0.0, mx)
    w = tl.exp2(ms - mx)
    lsum = tl.sum(w * ls, axis=0)
    acc = tl.sum(o * w[:, None], axis=0)
    if MNK:
        wn = tl.exp2(mnew - mx + shift)
        lsum = lsum + wn
        acc = acc + wn * v8.to(tl.float32)
    acc = (acc / lsum * v_scale).to(tl.bfloat16).to(tl.float32)
    acc = acc * tl.rsqrt(tl.sum(acc * acc, axis=0) / D + eps)
    acc = acc * (1.0 / (1.0 + tl.exp(-gate)))
    tl.store(out_ptr + (b.to(tl.int64) * HQ + r) * D + d, acc.to(tl.bfloat16))


# ---- attn-qlen1: cross-request ("lean") full decode (experiments/attn-qlen1/mk_e.py)
@gluon.jit
def _adl_start(seq_ptr, batch, g0, BP: gl.constexpr, BN: gl.constexpr):
    """The request holding global tile g0 and that request's first global tile (scalar, uniform)."""
    cend = g0 * 0
    b0 = g0 * 0
    c0 = g0 * 0
    for i in gl.static_range(BP):
        ni = gl.cdiv(gl.load(seq_ptr + i, mask=i < batch, other=0), BN)
        cend = cend + ni
        d0 = ((cend <= g0) & (i < batch)).to(gl.int32)
        b0 = b0 + d0
        c0 = c0 + ni * d0
    return b0, c0


@gluon.jit
def _adl_issuer(pt_ptr, pt_stride, seq_ptr, g0, nt, b0, c0, k_cache, v_cache, k_ring, v_ring, kv_full, kv_empty,
                pt_ring, BN: gl.constexpr, STAGES: gl.constexpr, ROW: gl.constexpr, VRHO: gl.constexpr,
                PST: gl.constexpr):
    """_ad_issuer over the CTA's global tiles [g0, g0 + nt): cursor (ib, iub, iseq, iue) = the request of the tile
    being issued, its first global tile, its keys, its end tile; (sb, ...) the same PST tiles ahead for the
    page-table rows."""
    ld: gl.constexpr = gl.BlockedLayout([1, 16], [32 // (ROW // 16), ROW // 16], [4, 1], [1, 0])
    pl: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    kn = gl.arange(0, BN, layout=gl.SliceLayout(1, ld))
    dq = gl.arange(0, ROW, layout=gl.SliceLayout(0, ld))
    pn = gl.arange(0, BN, layout=pl)
    ge = g0 + nt
    sb = b0
    sub = c0
    sseq = gl.load(seq_ptr + sb, mask=nt > 0, other=1)
    sue = sub + gl.cdiv(sseq, BN)
    for i in gl.static_range(PST):
        gt = g0 + i
        while (gt >= sue) & (gt < ge):
            sb = sb + 1
            sub = sue
            sseq = gl.load(seq_ptr + sb)
            sue = sub + gl.cdiv(sseq, BN)
        n = (gt - sub) * BN + pn
        gcp.async_copy_global_to_shared(pt_ring.index(i), pt_ptr + sb.to(gl.int64) * pt_stride + n,
                                        mask=(n < sseq) & (gt < ge))
        gcp.commit_group()
    ib = b0
    iub = c0
    iseq = gl.load(seq_ptr + ib, mask=nt > 0, other=1)
    iue = iub + gl.cdiv(iseq, BN)
    for t in range(0, nt):
        gt = g0 + t
        while gt >= iue:
            ib = ib + 1
            iub = iue
            iseq = gl.load(seq_ptr + ib)
            iue = iub + gl.cdiv(iseq, BN)
        slot = t % STAGES
        gcp.wait_group(PST - 1)
        gl.barrier()  # every thread's page-table copies of tile t have landed
        rk = pt_ring.index(t % PST).load(gl.SliceLayout(1, ld))
        gmbar.wait(kv_empty.index(slot), ((t // STAGES) & 1) ^ 1)
        _ad_issue((gt - iub) * BN, iseq, k_cache, v_cache, k_ring, v_ring, kv_full, 0, slot, rk, kn, dq, BN, ROW,
                  VRHO)
        gl.barrier()  # every thread has read tile t's rows before the slot is refilled
        gt2 = gt + PST
        while (gt2 >= sue) & (gt2 < ge):
            sb = sb + 1
            sub = sue
            sseq = gl.load(seq_ptr + sb)
            sue = sub + gl.cdiv(sseq, BN)
        n = (gt2 - sub) * BN + pn
        gcp.async_copy_global_to_shared(pt_ring.index(t % PST), pt_ptr + sb.to(gl.int64) * pt_stride + n,
                                        mask=(n < sseq) & (gt2 < ge))
        gcp.commit_group()


@gluon.jit
def _adl_q(qkv_ptr, q_s, b, sel, qkv_stride, eps, G: gl.constexpr, D: gl.constexpr):
    """Q_h [8 heads, 64 dims] of request b, E4M3 into Q buffer sel (RMSNorm, BF16, E4M3), as _ad_cwg_core."""
    ql: gl.constexpr = gl.BlockedLayout([1, 4], [2, 16], [4, 1], [1, 0])
    qg = gl.arange(0, G, layout=gl.SliceLayout(1, ql))
    qd = gl.arange(0, D, layout=gl.SliceLayout(0, ql))
    for h in gl.static_range(2):
        qptr = qkv_ptr + b.to(gl.int64) * qkv_stride + (h * G + qg)[:, None] * D
        qx = gl.load(qptr + qd[None, :]).to(gl.float32)
        qinv = gl.rsqrt(gl.sum(qx * qx, axis=1) / D + eps)
        qn = (qx * qinv[:, None]).to(gl.bfloat16).to(gl.float32)
        q_s.index(sel * 2 + h).store(qn.to(gl.float8e4nv))
    fence_async_shared()
    gl.barrier()


@gluon.jit
def _adl_flush(part_o, part_ml, slot, m0, m1, l0, l1, o0, o1, scale, G: gl.constexpr, D: gl.constexpr):
    """One consumer group's state of one unit as a partial: rows h * 8 + g, o [16, 64], (m * scale, l)."""
    mma8: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 8, 32])
    dd = gl.arange(0, D, layout=gl.SliceLayout(1, mma8))
    gg = gl.arange(0, G, layout=gl.SliceLayout(0, mma8))
    ob = part_o + slot.to(gl.int64) * (2 * G * D)
    gl.store(ob + gg[None, :] * D + dd[:, None], o0)
    gl.store(ob + (G + gg)[None, :] * D + dd[:, None], o1)
    mb = part_ml + slot.to(gl.int64) * (4 * G)
    gl.store(mb + gg * 2, m0 * scale)
    gl.store(mb + (G + gg) * 2, m1 * scale)
    gl.store(mb + gg * 2 + 1, gl.sum(l0, axis=0))
    gl.store(mb + (G + gg) * 2 + 1, gl.sum(l1, axis=0))


@gluon.jit
def _adl_cwg(qkv_ptr, seq_ptr, part_o, part_ml, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, q_s, p_s, p,
             pe, total, g0, nt, b0, cs0, P, qkv_stride, scale, shift, eps, D: gl.constexpr, BN: gl.constexpr,
             STAGES: gl.constexpr, VST: gl.constexpr, P_ALIAS: gl.constexpr, X: gl.constexpr, NCG: gl.constexpr):
    """_ad_cwg_core over the CTA's global tiles: group X takes tiles X, X + NCG, ...; at each unit (request)
    boundary it stores its partial of the finished unit(s) and switches Q (the second request's Q is built at the start
    into the other buffer; later ones at their boundary); at the end it stores the rest."""
    G: gl.constexpr = 8
    HB: gl.constexpr = 64
    mma8: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 8, 32])
    sl: gl.constexpr = gl.SliceLayout(0, mma8)
    ge = g0 + nt
    cb = b0
    cub = cs0
    cseq = gl.load(seq_ptr + cb, mask=nt > 0, other=1)
    cue = cub + gl.cdiv(cseq, BN)
    _ad_gdc_wait()
    qsel = nt * 0
    if nt > 0:
        _adl_q(qkv_ptr, q_s, cb, 0, qkv_stride, eps, G, D)
        if cue < ge:  # the CTA's second request: its Q now, off the boundary
            _adl_q(qkv_ptr, q_s, cb + 1, 1, qkv_stride, eps, G, D)
    m0 = gl.full([G], -float("inf"), gl.float32, layout=sl)
    m1 = gl.full([G], -float("inf"), gl.float32, layout=sl)
    l0 = gl.zeros([HB, G], gl.float32, layout=mma8)
    l1 = gl.zeros([HB, G], gl.float32, layout=mma8)
    o0 = gl.zeros([D, G], gl.float32, layout=mma8)
    o1 = gl.zeros([D, G], gl.float32, layout=mma8)
    rk = gl.arange(0, HB, layout=gl.SliceLayout(1, mma8))
    for t in range(X, nt, NCG):
        gt = g0 + t
        if gt >= cue:  # unit boundary: the finished unit(s), then this request's Q
            _adl_flush(part_o, part_ml, (cb * P + p - ((cub + 1) * pe - 1) // total) * 2 + X, m0, m1, l0, l1, o0, o1,
                       scale, G, D)
            m0 = gl.full([G], -float("inf"), gl.float32, layout=sl)
            m1 = gl.full([G], -float("inf"), gl.float32, layout=sl)
            l0 = gl.zeros([HB, G], gl.float32, layout=mma8)
            l1 = gl.zeros([HB, G], gl.float32, layout=mma8)
            o0 = gl.zeros([D, G], gl.float32, layout=mma8)
            o1 = gl.zeros([D, G], gl.float32, layout=mma8)
            cb = cb + 1
            cub = cue
            cseq = gl.load(seq_ptr + cb)
            cue = cub + gl.cdiv(cseq, BN)
            while gt >= cue:  # units this group has no tile of: empty partials
                _adl_flush(part_o, part_ml, (cb * P + p - ((cub + 1) * pe - 1) // total) * 2 + X, m0, m1, l0, l1,
                           o0, o1, scale, G, D)
                cb = cb + 1
                cub = cue
                cseq = gl.load(seq_ptr + cb)
                cue = cub + gl.cdiv(cseq, BN)
            qsel = qsel ^ 1
            if cb != b0 + 1:  # (the second request's Q was built at the start)
                _adl_q(qkv_ptr, q_s, cb, qsel, qkv_stride, eps, G, D)
        slot = t % STAGES
        gmbar.wait(kv_full.index(slot), (t // STAGES) & 1)
        fence_async_shared()  # K landed by cp.async (generic proxy), read by wgmma (async proxy)
        kt = k_ring.index(slot)
        z = gl.zeros([HB, G], gl.float32, layout=mma8)
        s00 = warpgroup_mma(kt.slice(0, HB, dim=0).slice(0, D, dim=1), q_s.index(qsel * 2).permute([1, 0]), z, use_acc=False,
                            is_async=True)
        s10 = warpgroup_mma(kt.slice(HB, HB, dim=0).slice(0, D, dim=1), q_s.index(qsel * 2).permute([1, 0]), z, use_acc=False,
                            is_async=True)
        s01 = warpgroup_mma(kt.slice(0, HB, dim=0).slice(D, D, dim=1), q_s.index(qsel * 2 + 1).permute([1, 0]), z, use_acc=False,
                            is_async=True)
        s11 = warpgroup_mma(kt.slice(HB, HB, dim=0).slice(D, D, dim=1), q_s.index(qsel * 2 + 1).permute([1, 0]), z, use_acc=False,
                            is_async=True)
        s00, s10, s01, s11 = warpgroup_mma_wait(0, deps=[s00, s10, s01, s11])
        gmbar.arrive(kv_empty.index(slot))
        base = (g0 + t - cub) * BN
        ok0 = ((base + rk) < cseq)[:, None]
        ok1 = ((base + HB + rk) < cseq)[:, None]
        s00 = gl.where(ok0, s00, -float("inf"))
        s10 = gl.where(ok1, s10, -float("inf"))
        s01 = gl.where(ok0, s01, -float("inf"))
        s11 = gl.where(ok1, s11, -float("inf"))
        mn0 = gl.maximum(m0, gl.max(gl.maximum(s00, s10), axis=0))  # one cross-warp reduction per head
        mn1 = gl.maximum(m1, gl.max(gl.maximum(s01, s11), axis=0))
        mu0 = gl.where(mn0 == -float("inf"), 0.0, mn0)
        mu1 = gl.where(mn1 == -float("inf"), 0.0, mn1)
        a0 = gl.exp2((m0 - mu0) * scale)
        a1 = gl.exp2((m1 - mu1) * scale)
        c0 = (mu0 * scale - shift)[None, :]
        c1 = (mu1 * scale - shift)[None, :]
        p00 = gl.exp2(s00 * scale - c0)
        p10 = gl.exp2(s10 * scale - c0)
        p01 = gl.exp2(s01 * scale - c1)
        p11 = gl.exp2(s11 * scale - c1)
        l0 = l0 * a0[None, :] + p00 + p10
        l1 = l1 * a1[None, :] + p01 + p11
        m0 = mn0
        m1 = mn1
        # P_h [128 keys, 8 heads] (key = 64 x + row) through the sigma view; the last PV read of p_s is complete
        pv0 = gl.reshape(gl.permute(gl.join(p00, p10), [2, 0, 1]), [BN, G])
        pv1 = gl.reshape(gl.permute(gl.join(p01, p11), [2, 0, 1]), [BN, G])
        p_s.index(0)._reinterpret(gl.float8e4nv, [BN, G], P_ALIAS).store(pv0.to(gl.float8e4nv))
        p_s.index(1)._reinterpret(gl.float8e4nv, [BN, G], P_ALIAS).store(pv1.to(gl.float8e4nv))
        fence_async_shared()
        gl.barrier()
        j = t % VST
        gmbar.wait(vt_full.index(j), (t // VST) & 1)
        fence_async_shared()  # V^T stored by the transposer with plain stores
        o0 = warpgroup_mma(vt_ring.index(j * 2), p_s.index(0).permute([1, 0]), o0 * a0[None, :], is_async=True)
        o1 = warpgroup_mma(vt_ring.index(j * 2 + 1), p_s.index(1).permute([1, 0]), o1 * a1[None, :], is_async=True)
        o0, o1 = warpgroup_mma_wait(0, deps=[o0, o1])
        gmbar.arrive(vt_empty.index(j))
    if nt > 0:
        _adl_flush(part_o, part_ml, (cb * P + p - ((cub + 1) * pe - 1) // total) * 2 + X, m0, m1, l0, l1, o0, o1,
                   scale, G, D)
        m0 = gl.full([G], -float("inf"), gl.float32, layout=sl)
        m1 = gl.full([G], -float("inf"), gl.float32, layout=sl)
        l0 = gl.zeros([HB, G], gl.float32, layout=mma8)
        l1 = gl.zeros([HB, G], gl.float32, layout=mma8)
        o0 = gl.zeros([D, G], gl.float32, layout=mma8)
        o1 = gl.zeros([D, G], gl.float32, layout=mma8)
        while cue < ge:  # the CTA's later units this group had no tile of
            cb = cb + 1
            cub = cue
            cseq = gl.load(seq_ptr + cb)
            cue = cub + gl.cdiv(cseq, BN)
            _adl_flush(part_o, part_ml, (cb * P + p - ((cub + 1) * pe - 1) // total) * 2 + X, m0, m1, l0, l1, o0,
                       o1, scale, G, D)


@gluon.jit
def _adl_transposer(nt, v_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, BN: gl.constexpr,
                    STAGES: gl.constexpr, VST: gl.constexpr, D: gl.constexpr, VLOAD: gl.constexpr,
                    VT_ALIAS: gl.constexpr):
    _ad_transposer(nt, v_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, BN, STAGES, VST, D, VLOAD, VT_ALIAS,
                   nt * 0, nt * 0, nt * 0, 0)


@gluon.jit
def _adl_kernel(qkv_ptr, ks_ptr, k_cache, v_cache, pt_ptr, seq_ptr, part_o, part_ml, batch, P, qkv_stride, pt_stride,
                sm_scale, eps, shift, HQ: gl.constexpr, HKV: gl.constexpr, D: gl.constexpr, BP: gl.constexpr,
                BN: gl.constexpr, STAGES: gl.constexpr, VST: gl.constexpr, LR: gl.constexpr, CR: gl.constexpr,
                VLOAD: gl.constexpr, VT_ALIAS: gl.constexpr, IR: gl.constexpr, VRHO: gl.constexpr,
                PST: gl.constexpr, P_ALIAS: gl.constexpr):
    """_ad_decode_kernel with cross-request CTA ranges (see mk_e.py); the merge launches as this grid's CTAs end."""
    G: gl.constexpr = HQ // HKV
    ROW: gl.constexpr = HKV * D
    LOG2E_C: gl.constexpr = 1.4426950408889634
    p = gl.program_id(0)
    k_scale = gl.load(ks_ptr)
    scale = sm_scale * k_scale * LOG2E_C
    total = p * 0
    for i in gl.static_range(BP):
        total = total + gl.cdiv(gl.load(seq_ptr + i, mask=i < batch, other=0), BN)
    pe = gl.minimum(P, total)
    g0 = gl.minimum((p * total) // pe, total)  # (CTAs from pe on: g0 = g1 = total, no tiles)
    g1 = gl.minimum(((p + 1) * total) // pe, total)
    nt = g1 - g0
    b0, c0 = _adl_start(seq_ptr, batch, g0, BP, BN)
    ring_sl: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=8, rank=2)
    k_ring = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BN, ROW], ring_sl)
    v_ring = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BN, ROW], ring_sl)
    vt_ring = gl.allocate_shared_memory(gl.float8e4nv, [VST * HKV, D, BN], ring_sl)
    kv_full = gmbar.allocate_mbarrier(batch=STAGES)
    kv_empty = gmbar.allocate_mbarrier(batch=STAGES)
    vt_full = gmbar.allocate_mbarrier(batch=VST)
    vt_empty = gmbar.allocate_mbarrier(batch=VST)
    for i in gl.static_range(STAGES):
        gmbar.init(kv_full.index(i), count=128)
        gmbar.init(kv_empty.index(i), count=2)  # the consumers, and the transposer
    for i in gl.static_range(VST):
        gmbar.init(vt_full.index(i), count=1)
        gmbar.init(vt_empty.index(i), count=1)
    pt_ring = gl.allocate_shared_memory(gl.int32, [PST, BN], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    fence_async_shared()
    gl.barrier()
    q_s = gl.allocate_shared_memory(gl.float8e4nv, [2 * HKV, G, D],
                                    gl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=8, rank=2))
    p_s = gl.allocate_shared_memory(gl.float8e4nv, [HKV, G, BN], ring_sl)
    q_s1 = gl.allocate_shared_memory(gl.float8e4nv, [2 * HKV, G, D],
                                     gl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=8, rank=2))
    p_s1 = gl.allocate_shared_memory(gl.float8e4nv, [HKV, G, BN], ring_sl)
    gl.warp_specialize(
        [(_adl_cwg, (qkv_ptr, seq_ptr, part_o, part_ml, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, q_s,
                     p_s, p, pe, total, g0, nt, b0, c0, P, qkv_stride, scale, shift, eps, D, BN, STAGES, VST,
                     P_ALIAS, 0, 2)),
         (_adl_cwg, (qkv_ptr, seq_ptr, part_o, part_ml, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, q_s1,
                     p_s1, p, pe, total, g0, nt, b0, c0, P, qkv_stride, scale, shift, eps, D, BN, STAGES, VST,
                     P_ALIAS, 1, 2)),
         (_adl_transposer, (nt, v_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, BN, STAGES, VST, D, VLOAD,
                            VT_ALIAS)),
         (_adl_issuer, (pt_ptr, pt_stride, seq_ptr, g0, nt, b0, c0, k_cache, v_cache, k_ring, v_ring, kv_full,
                        kv_empty, pt_ring, BN, STAGES, ROW, VRHO, PST))],
        [4, 4, 4], [CR, LR, IR])
    _ad_gdc_launch()  # the merge launches as the CTAs end (its own wait still orders it after this grid)


@triton.jit
def _adl_merge(part_o, part_ml, qkv_ptr, ks_ptr, vs_ptr, loc_ptr, seq_ptr, k_cache, v_cache, out_ptr, batch, P,
               qkv_stride, sm_scale, eps, shift, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
               BP: tl.constexpr, BN: tl.constexpr, OC: tl.constexpr, USE_PDL: tl.constexpr):
    """Program (request b, query head r): request b's 2 n_b partials (slots (b P + j) 2 + X, n_b its CTAs, from the
    same tile split as _adl_kernel) merged exactly OC at a time, the step's own key as one more partial (and its
    E4M3 row stored by r = 0 mod G), then RMSNorm x sigmoid(gate); its inputs are read before the PDL wait."""
    G: tl.constexpr = HQ // HKV
    ROW: tl.constexpr = HKV * D
    LOG2E_C: tl.constexpr = 1.4426950408889634
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    b = tl.program_id(0)
    r = tl.program_id(1)
    d = tl.arange(0, D)
    qrow = qkv_ptr + b.to(tl.int64) * qkv_stride
    gate = tl.load(qrow + (HQ + 2 * HKV) * D + r * D + d).to(tl.float32)
    v_scale = tl.load(vs_ptr)
    k_scale = tl.load(ks_ptr)
    h = r // G
    qx = tl.load(qrow + r * D + d).to(tl.float32)
    kx = tl.load(qrow + (HQ + h) * D + d).to(tl.float32)
    vx = tl.load(qrow + (HQ + HKV + h) * D + d).to(tl.float32)
    loc = tl.load(loc_ptr + b).to(tl.int64)
    kn = (kx * tl.rsqrt(tl.sum(kx * kx, axis=0) / D + eps)).to(tl.bfloat16).to(tl.float32)
    k8 = (kn / k_scale).to(tl.float8e4nv)
    v8 = (vx / v_scale).to(tl.float8e4nv)
    qf = (qx * tl.rsqrt(tl.sum(qx * qx, axis=0) / D + eps)).to(tl.bfloat16).to(tl.float32)
    qf = qf.to(tl.float8e4nv).to(tl.float32)
    mnew = tl.sum(qf * k8.to(tl.float32), axis=0) * (sm_scale * k_scale * LOG2E_C)
    first = (d < D) & (r % G == 0)
    tl.store(k_cache + loc * ROW + h * D + d, k8, mask=first)
    tl.store(v_cache + loc * ROW + h * D + d, v8, mask=first)
    # request b's CTA span: first tile sb, end tile se, T tiles in all, over pe = min(P, T) CTAs
    i = tl.arange(0, BP)
    ti = tl.cdiv(tl.load(seq_ptr + i, mask=i < batch, other=0), BN)
    total = tl.sum(ti, axis=0)
    sb = tl.sum(tl.where(i < b, ti, 0), axis=0)
    se = sb + tl.sum(tl.where(i == b, ti, 0), axis=0)
    pe = tl.minimum(P, total)
    cfirst = ((sb + 1) * pe - 1) // total
    clast = (se * pe - 1) // total
    ns = 2 * (clast - cfirst + 1)
    s0 = b.to(tl.int64) * P * 2
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    k = tl.arange(0, OC)
    mx = mnew
    for k0 in range(0, ns, OC):
        km = (k0 + k) < ns
        ms = tl.load(part_ml + ((s0 + k0 + k) * HQ + r) * 2, mask=km, other=-float("inf"))
        mx = tl.maximum(mx, tl.max(ms, axis=0))
    mx = tl.where(mx == -float("inf"), 0.0, mx)
    lsum = tl.exp2(mnew - mx + shift)
    acc = lsum * v8.to(tl.float32)
    for k0 in range(0, ns, OC):
        km = (k0 + k) < ns
        idx = (s0 + k0 + k) * HQ + r
        w = tl.exp2(tl.load(part_ml + idx * 2, mask=km, other=-float("inf")) - mx)
        ls = tl.load(part_ml + idx * 2 + 1, mask=km, other=0.0)
        o = tl.load(part_o + idx[:, None] * D + d[None, :], mask=km[:, None], other=0.0)
        lsum += tl.sum(w * ls, axis=0)
        acc += tl.sum(o * w[:, None], axis=0)
    acc = (acc / lsum * v_scale).to(tl.bfloat16).to(tl.float32)
    acc = acc * tl.rsqrt(tl.sum(acc * acc, axis=0) / D + eps)
    acc = acc * (1.0 / (1.0 + tl.exp(-gate)))
    tl.store(out_ptr + (b.to(tl.int64) * HQ + r) * D + d, acc.to(tl.bfloat16))


def adl_decode_attention(data, cfg, qkv, tokens, fc, P):
    """Full-layer decode attention over P cross-request CTAs (_adl_kernel) + _adl_merge."""
    batch = cfg["batch"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    assert fc["stages"] >= 2 and fc["vst"] >= 2, (fc["stages"], fc["vst"])
    page_table = data["page_table"]
    bp = triton.next_power_of_2(batch)
    part_o = torch.empty((batch * P * 2, hq, d), dtype=torch.float32, device=qkv.device)
    part_ml = torch.empty((batch * P * 2, hq, 2), dtype=torch.float32, device=qkv.device)
    out = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=qkv.device)
    sm_scale = cfg["sm_scale"] * cfg["qk_scale_factor"]
    _adl_kernel[(P,)](qkv, data["k_scale"], data["k_cache"], data["v_cache"], page_table, data["seq_lens"], part_o,
                      part_ml, batch, P, qkv.stride(0), page_table.stride(0), sm_scale, RMS_EPS,
                      float(fc["p_shift"]), HQ=hq, HKV=hkv, D=d, BP=bp, BN=BN_AD, STAGES=fc["stages"], VST=fc["vst"],
                      LR=fc["lr"], CR=fc["cr"], VLOAD=_AD_VLOAD, VT_ALIAS=_AD_VT_ALIAS, IR=fc["ir"], VRHO=_AD_VRHO,
                      PST=fc["pst"], P_ALIAS=_AD_P_ALIAS, num_warps=4, maxnreg=fc["cr"], launch_pdl=True)
    _adl_merge[(batch, hq)](part_o, part_ml, qkv, data["k_scale"], data["v_scale"], data["cache_loc"],
                            data["seq_lens"], data["k_cache"], data["v_cache"], out, batch, P, qkv.stride(0),
                            sm_scale, RMS_EPS, float(fc["p_shift"]), HQ=hq, HKV=hkv, D=d, BP=bp, BN=BN_AD, OC=32,
                            num_warps=4, **_PDL_KW)
    return out.view(batch, 1, hq * d)


_SMS = {}


def _sms(device):
    if device not in _SMS:
        _SMS[device] = torch.cuda.get_device_properties(device).multi_processor_count
    return _SMS[device]


def _ad_pick(table, batch):
    """A per-batch table's entry: the largest key not above the batch (the smallest key below them all)."""
    keys = sorted(k for k in table if k <= batch)
    return table[keys[-1]] if keys else table[min(table)]


def decode_attention(data, cfg, qkv, tokens, fc):
    """Full-layer decode attention (q_len 1): qkv [B, 2304] BF16 -> [B, 1, 1024] BF16 (normed x gated), with the
    step's new K/V rows stored to the FP8 cache. fc: AD_CFG, or AD_B1_CFG at batch 1."""
    batch = cfg["batch"]
    lean = _ad_pick(fc["adl"], batch) if fc.get("adl") else 0
    if lean:  # (attn-qlen1) cross-request CTA ranges
        return adl_decode_attention(data, cfg, qkv, tokens, fc, lean)
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    # The two consumer groups take alternate tiles, so a K/V or V^T slot is used by both in turn. Their parity waits
    # are ordered through the transposer, which handles every tile in order: a consumer at tile t has already waited
    # for tile t-2's V^T, so every tile up to t-2 has landed, and each slot's previous phase is complete once both
    # rings are at least 2 deep. A ring of 1 would let a wait pass a phase early.
    assert fc["stages"] >= 2 and fc["vst"] >= 2, (fc["stages"], fc["vst"])
    page_table = data["page_table"]
    nsplit = _ad_pick(fc["split"], batch) if isinstance(fc["split"], dict) else fc["split"]
    if nsplit == "fill":  # shape-only: one wave of CTAs
        nsplit = max(1, min(32, _sms(qkv.device) // batch))
    pm = int(fc["pm"])
    part_o = torch.empty((batch, nsplit, hq, d), dtype=torch.float32, device=qkv.device)
    part_ml = torch.empty((batch, nsplit, hq, 2), dtype=torch.float32, device=qkv.device)
    out = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=qkv.device)
    # (cs_ptr, here qkv, is not read: full layers have no RoPE)
    _ad_decode_kernel[(batch, nsplit)](
        qkv, data["cache_loc"], data["k_scale"], data["v_scale"], data["k_cache"], data["v_cache"], page_table,
        data["seq_lens"], part_o, part_ml, _counter(batch, qkv.device), out, qkv, qkv.stride(0),
        page_table.stride(0), cfg["sm_scale"] * cfg["qk_scale_factor"], RMS_EPS, float(fc["p_shift"]),
        HQ=hq, HKV=hkv, D=d, NSPLIT=nsplit, NSP2=triton.next_power_of_2(nsplit), BN=BN_AD, STAGES=fc["stages"],
        VST=fc["vst"], LR=fc["lr"], CR=fc["cr"], VLOAD=_AD_VLOAD, VT_ALIAS=_AD_VT_ALIAS, IR=fc["ir"], VRHO=_AD_VRHO,
        PST=fc["pst"], TRIG=int(batch in fc["trig"]), P_ALIAS=_AD_P_ALIAS, PM=pm, BAL=int(fc.get("bal", 0)),
        TEND=int(fc.get("tend", 0)), PTW=int(fc.get("ptw", 0)), MNK=int(pm and fc.get("m2", 0) and fc.get("mnk", 0)),
        maxk=page_table.shape[1], num_warps=4, maxnreg=fc["cr"],
        launch_pdl=True)
    if pm and fc.get("m2", 0):
        _ad_merge_gate2[(batch, hq)](part_o, part_ml, qkv, data["k_scale"], data["v_scale"], data["cache_loc"],
                                     data["k_cache"], data["v_cache"], out, qkv.stride(0),
                                     cfg["sm_scale"] * cfg["qk_scale_factor"], RMS_EPS, float(fc["p_shift"]), HQ=hq,
                                     HKV=hkv, D=d, NSPLIT=nsplit, NSP2=triton.next_power_of_2(nsplit),
                                     MNK=int(fc.get("mnk", 0)), num_warps=fc.get("mw", 4),
                                     **(_PDL_KW if fc.get("mpdl", 1) else {"USE_PDL": False}))
    elif pm:
        _ad_merge_gate[(batch, hq)](part_o, part_ml, qkv, data["v_scale"], out, qkv.stride(0), RMS_EPS, HQ=hq,
                                    HKV=hkv, D=d, NSPLIT=nsplit, NSP2=triton.next_power_of_2(nsplit), num_warps=4,
                                    **(_PDL_KW if fc.get("mpdl", 1) else {"USE_PDL": False}))
    return out.view(batch, 1, hq * d)
"""Sliding-window decode attention at small batch: the attention block of a sliding (local) layer for one new token
per request, end to end, at batch 1, 16 and 32 on page size 1 (SB_M); plus the cluster helpers sv7 shares.

What it computes
    qkv [B, 2304] BF16 -> [B, 1024] BF16, the input of the o projection: RMSNorm + RoPE of the query heads and of the
    step's new key, the new K / V row stored to the E4M3 cache, attention over the window's 2047 cached keys plus the
    new one, and the output RMSNorm x sigmoid(gate). `_sb_kernel1w` runs one CTA per (request, KV head, split of the
    window, 1-4 tiles of 128 keys): the split's tiles gathered by cp.async in one shot, S^T = K Q^T and O^T = V^T P^T
    on wgmma, the softmax over the CTA's whole chunk at once. At batch 1 / 16 the splits of a (request, KV head) form
    a thread-block cluster: each CTA pushes its partial rows over DSMEM (st.async) to the CTA owning each query head,
    which merges them exactly and applies the norm-gate; at 32 the partials go to global memory and the last-arriving
    split merges.

Where it runs (experiments/clean/LIVE.md)
    Scored [0] (batch 1: 16 splits of one tile, clusters of 16, FP16 QK), [2] (batch 16: 8 splits of 2 tiles,
    clusters of 8) and [4] (batch 32: 4 splits of 4 tiles, E4M3 QK, no cluster); nearby 41, 46, 51, 52. kernel_fn
    routes here sliding decode at SB_M's batches on page size 1 without the qkv fold; the other sliding shapes go to
    `_fused_attn`. sv7 (attn_sliding_verify.py) uses `_sb_pdl`, `_sb_cl`, `_sb_cm_init`, `_sb_cm_wait`, `_sb_cm_ld`
    and `_sb_cm_launch`.

Technique
    - A CTA holds its whole chunk: every K / V tile is in flight before the PDL wait (page indices and gathers issued
      during the qkv GEMM's tail), so after the wait only the query and the new key are read.
    - One cross-warp max and one sum per CTA (the softmax over the chunk, not per tile); V^T converted once into a
      reused FP16 buffer; P^T through shared memory.
    - The split merge never leaves the cluster: DSMEM pushes counted on the owner's mbarrier, no global round trip or
      atomics; at batch 32 no cluster, because 8-CTA clusters land on only 124 of the 132 SMs.
    - The o projection launches once the PDL wait has passed, so its weight stream overlaps the attention.
    Measured (forge H200, paired cold-L2 graph replays in the layer, experiments/attn/ATTN.md parts 3-4 and the
    decode session's experiments/sdec/SDEC.md): against `_fused_attn` at [0] / [2] / [4], each a few percent of its
    shape, about +0.15% of score at [0] (the attention ends 1.9 us after the qkv GEMV).

Invariants
    SM90 (wgmma, clusters, DSMEM st.async, mbarriers, PDL). Page size 1, sliding window with RoPE, E4M3 KV cache with
    per-tensor scales, BF16 activations, head_dim 64, 8 query heads per KV head, at most 16 splits. Q.K in E4M3 (WG 1,
    FA3's FP8 path) or exact FP16 products of the E4M3 values (WG 2); P.V in FP16 with FP32 accumulation, FP32
    softmax. The new cache rows are bit-identical to `_fused_attn`'s.

Provenance
    Ours: the attn session (experiments/attn/attn_sb.py, from the decode session's sdec_tc.py) and the decode
    session (the wgmma kernel `_sb_kernel1w`, the cluster exchange, the batch-32 global merge; experiments/sdec/SDEC.md).
    The partial layout and the last-arriver merge follow `_fused_attn`; the epilogue follows team bigboateng's
    `_g_full_decode` (https://github.com/operatorstack/open-kernel-challenge-solutions), MIT License:

    MIT License

    Copyright (c) 2026 bigboateng

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

Uses from other parts: `_counter` (attn_fused.py), RMS_EPS (header). Used by: kernel_fn (layer.py), sv7
(attn_sliding_verify.py).
"""


@gluon.jit
def _sb_pdl(t, LAUNCH: gl.constexpr):
    if LAUNCH:
        r = gl.inline_asm_elementwise("griddepcontrol.launch_dependents;\n\tmov.u32 $0, 0;", "=r,r", [t],
                                      dtype=gl.int32, is_pure=False, pack=1)
    else:
        r = gl.inline_asm_elementwise("griddepcontrol.wait;\n\tmov.u32 $0, 0;", "=r,r", [t], dtype=gl.int32,
                                      is_pure=False, pack=1)
    return gl.max(r, axis=0)


@gluon.jit
def _sb_cl(t, OP: gl.constexpr):
    """Cluster barrier wait (OP 1, the one step its callers use), every thread. Returns 0 (to thread a dependency
    into later addresses)."""
    gl.static_assert(OP == 1)
    r = gl.inline_asm_elementwise("barrier.cluster.wait.aligned;\n\tmov.u32 $0, 0;", "=r,r", [t],
                                  dtype=gl.int32, is_pure=False, pack=1)
    return gl.max(r, axis=0)


@gluon.jit
def _sb_cm_ld(off):
    """FP32 at byte offset `off` of this CTA's dynamic shared memory."""
    return gl.inline_asm_elementwise(
        "{\n\t.reg .b32 %cma;\n\tmov.u32 %cma, global_smem;\n\tadd.u32 %cma, %cma, $1;\n\t"
        "ld.shared.f32 $0, [%cma];\n\t}", "=f,r", [off], dtype=gl.float32, is_pure=False, pack=1)


@gluon.jit
def _sb_cm_init(t, bar, nbytes):
    """Thread 0 initializes this CTA's mbarrier at byte offset `bar` of the dynamic shared memory
    (count 1) and arms it for `nbytes` of st.async; then every thread arrives (relaxed) on the cluster barrier."""
    r = gl.inline_asm_elementwise(
        "{\n\t.reg .pred %cmp;\n\t.reg .b32 %cma, %cmt;\n\t.reg .b64 %cms;\n\t"
        "mov.u32 %cmt, %tid.x;\n\tsetp.eq.u32 %cmp, %cmt, 0;\n\t"
        "mov.u32 %cma, global_smem;\n\tadd.u32 %cma, %cma, $1;\n\t"
        "@%cmp mbarrier.init.shared::cta.b64 [%cma], 1;\n\t"
        "@%cmp mbarrier.arrive.expect_tx.shared::cta.b64 %cms, [%cma], $2;\n\t"
        "@%cmp fence.mbarrier_init.release.cluster;\n\t"
        "barrier.cluster.arrive.relaxed.aligned;\n\t}\n\tmov.u32 $0, 0;",
        "=r,r,r", [t + bar, t + nbytes], dtype=gl.int32, is_pure=False, pack=1)
    return gl.max(r, axis=0)


@gluon.jit
def _sb_cm_wait(t, bar):
    """Wait for phase 0 of this CTA's mbarrier (all pushed bytes landed)."""
    r = gl.inline_asm_elementwise(
        "{\n\t.reg .pred %cmp;\n\t.reg .b32 %cma;\n\tmov.u32 %cma, global_smem;\n\tadd.u32 %cma, %cma, $1;\n\t"
        "CM_WAIT:\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 %cmp, [%cma], 0;\n\t"
        "@!%cmp bra CM_WAIT;\n\t}\n\tmov.u32 $0, 0;",
        "=r,r", [t + bar], dtype=gl.int32, is_pure=False, pack=1)
    return gl.max(r, axis=0)


@gluon.jit
def _sb_q(qrow, cq, sq, h, eps, G: gl.constexpr, D: gl.constexpr, e3: gl.constexpr):
    """Head group h's 8 query rows [G, D] as E4M3 values in FP32: RMSNorm, BF16, RoPE, BF16, E4M3."""
    HALF: gl.constexpr = D // 2
    fg = gl.arange(0, G, layout=gl.SliceLayout(1, gl.SliceLayout(2, e3)))
    fi = gl.arange(0, HALF, layout=gl.SliceLayout(0, gl.SliceLayout(2, e3)))  # (cq, sq: this layout)
    f2 = gl.arange(0, 2, layout=gl.SliceLayout(0, gl.SliceLayout(1, e3)))
    x = gl.load(qrow + (h * G + fg)[:, None, None] * D + 2 * fi[None, :, None] + f2[None, None, :]).to(gl.float32)
    inv = gl.rsqrt(gl.sum(gl.sum(x * x, axis=2), axis=1) / D + eps)
    x = (x * inv[:, None, None]).to(gl.bfloat16).to(gl.float32)
    xe, xo = gl.split(x)
    c = gl.convert_layout(cq[None, :], xe.type.layout)
    s = gl.convert_layout(sq[None, :], xe.type.layout)
    re = (xe * c - xo * s).to(gl.bfloat16).to(gl.float32)
    ro = (xe * s + xo * c).to(gl.bfloat16).to(gl.float32)
    return gl.reshape(gl.join(re, ro), [G, D]).to(gl.float8e4nv).to(gl.float32)


@gluon.jit
def _sb_newkv(qrow, ck, sk, h, k_scale, v_scale, eps, HQ: gl.constexpr, HKV: gl.constexpr, D: gl.constexpr,
              kl: gl.constexpr, dl: gl.constexpr):
    """The step's own key of KV head h (RMSNorm, BF16, RoPE, BF16, / k_scale, E4M3) and value (/ v_scale, E4M3)."""
    HALF: gl.constexpr = D // 2
    ki = gl.arange(0, HALF, layout=gl.SliceLayout(1, kl))  # (ck, sk: this layout)
    k2 = gl.arange(0, 2, layout=gl.SliceLayout(0, kl))
    kx = gl.load(qrow + (HQ + h) * D + 2 * ki[:, None] + k2[None, :]).to(gl.float32)
    kinv = gl.rsqrt(gl.sum(gl.sum(kx * kx, axis=1), axis=0) / D + eps)
    kx = (kx * kinv).to(gl.bfloat16).to(gl.float32)
    ke, ko = gl.split(kx)
    ck = gl.convert_layout(ck, ke.type.layout)
    sk = gl.convert_layout(sk, ke.type.layout)
    kre = (ke * ck - ko * sk).to(gl.bfloat16).to(gl.float32)
    kro = (ke * sk + ko * ck).to(gl.bfloat16).to(gl.float32)
    k8 = gl.convert_layout((gl.reshape(gl.join(kre, kro), [D]) / k_scale).to(gl.float8e4nv), dl)
    dd = gl.arange(0, D, layout=dl)
    v8 = (gl.load(qrow + (HQ + HKV + h) * D + dd).to(gl.float32) / v_scale).to(gl.float8e4nv)
    return k8, v8


@gluon.jit
def _sb_cm_put2t(acc, m, l, s, z, poff, NSPLIT: gl.constexpr, D: gl.constexpr, G: gl.constexpr,
                 o_l: gl.constexpr, RPC: gl.constexpr = 1):
    """Push this split's partial over DSMEM straight from O^T [D, G] in the wgmma accumulator layout (st.async,
    counted on the receiver's mbarrier): element (d, g) goes to CTA g // RPC's slot s * RPC + g % RPC, element d == 0 / 1 of column g also pushes m / l ([G],
    SliceLayout(0, o_l))."""
    dd = gl.arange(0, D, layout=gl.SliceLayout(1, o_l))
    gg = gl.arange(0, G, layout=gl.SliceLayout(0, o_l))
    zi = gl.zeros([D, G], gl.int32, layout=o_l)
    d2 = zi + dd[:, None]
    g2 = zi + gg[None, :]
    zf = gl.zeros([D, G], gl.float32, layout=o_l)
    ml = gl.where(d2 == 0, m[None, :] + zf, l[None, :] + zf)
    gl.inline_asm_elementwise(
        "{\n\t.reg .pred %cmp;\n\t.reg .b32 %cma, %cmb, %cmc;\n\tmov.u32 %cmc, global_smem;\n\t"
        "add.u32 %cmb, %cmc, $3;\n\tmapa.shared::cluster.u32 %cmb, %cmb, $2;\n\t"
        "add.u32 %cma, %cmc, $1;\n\tmapa.shared::cluster.u32 %cma, %cma, $2;\n\t"
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%cma], $4, [%cmb];\n\t"
        "setp.lt.u32 %cmp, $5, 2;\n\tadd.u32 %cma, %cmc, $6;\n\tmapa.shared::cluster.u32 %cma, %cma, $2;\n\t"
        "@%cmp st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%cma], $7, [%cmb];\n\t}\n\t"
        "mov.u32 $0, 0;",
        "=r,r,r,r,f,r,r,f",
        [zi + (poff + 16 + z) + (s * RPC + g2 % RPC) * (D * 4) + d2 * 4, g2 // RPC, zi + poff + z, acc, d2,
         zi + (poff + 16 + z + NSPLIT * RPC * D * 4) + (s * RPC + g2 % RPC) * 8 + d2 * 4, ml],
        dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _sb_cm_put4t(acc, m, l, s, z, poff, NSPLIT: gl.constexpr, D: gl.constexpr, G: gl.constexpr,
                 o_l: gl.constexpr, RPC: gl.constexpr = 1):
    """_sb_cm_put2t with 16-byte pushes (SB_CFG p4, mk_p4.py): O^T [D, G] moved to a layout of 4 consecutive d per
    thread, then each thread's 4 values go to CTA g // RPC's slot s * RPC + g % RPC as one st.async.v4, and the d == 0
    thread of column g pushes its (m, l) pair as one st.async.v2."""
    pl: gl.constexpr = gl.BlockedLayout([4, 1], [16, 2], [1, 4], [0, 1])   # [D, G]: 4 consecutive d per thread
    a = gl.convert_layout(acc, pl)
    dd = gl.arange(0, D, layout=gl.SliceLayout(1, pl))
    gg = gl.arange(0, G, layout=gl.SliceLayout(0, pl))
    zi = gl.zeros([D, G], gl.int32, layout=pl)
    zf = gl.zeros([D, G], gl.float32, layout=pl)
    d2 = zi + dd[:, None]
    g2 = zi + gg[None, :]
    mm = gl.convert_layout(m, gl.SliceLayout(0, pl))[None, :] + zf
    ll = gl.convert_layout(l, gl.SliceLayout(0, pl))[None, :] + zf
    gl.inline_asm_elementwise(
        "{\n\t.reg .pred %cmp;\n\t.reg .b32 %cma, %cmb, %cmc;\n\tmov.u32 %cmc, global_smem;\n\t"
        "add.u32 %cmb, %cmc, $12;\n\tmapa.shared::cluster.u32 %cmb, %cmb, $8;\n\t"
        "add.u32 %cma, %cmc, $4;\n\tmapa.shared::cluster.u32 %cma, %cma, $8;\n\t"
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%cma], {$16, $17, $18, $19}, [%cmb];\n\t"
        "setp.eq.u32 %cmp, $20, 0;\n\tadd.u32 %cma, %cmc, $24;\n\tmapa.shared::cluster.u32 %cma, %cma, $8;\n\t"
        "@%cmp st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%cma], {$28, $32}, [%cmb];\n\t}\n\t"
        "mov.u32 $0, 0;\n\tmov.u32 $1, 0;\n\tmov.u32 $2, 0;\n\tmov.u32 $3, 0;",
        "=r,=r,=r,=r," + "r,r,r,r," * 3 + "f,f,f,f," + "r,r,r,r," * 2 + "f,f,f,f,f,f,f,f",
        [zi + (poff + 16 + z) + (s * RPC + g2 % RPC) * (D * 4) + d2 * 4, g2 // RPC, zi + poff + z, a, d2,
         zi + (poff + 16 + z + NSPLIT * RPC * D * 4) + (s * RPC + g2 % RPC) * 8, mm, ll],
        dtype=gl.int32, is_pure=False, pack=4)


@gluon.jit
def _sb_cm_merge1w(poff, z, v_scale, eps, gate, out_row, NSPLIT: gl.constexpr, D: gl.constexpr, mW: gl.constexpr,
                   RPC: gl.constexpr = 1, I: gl.constexpr = 0):
    """The owning CTA's merge of query head slot I: the exact log-sum-exp merge of the NSPLIT pushed partials, then
    RMSNorm x sigmoid(gate), stored. Each thread holds every split of its columns and each warp all D columns,
    so the split sums stay in registers and the RMS sum takes one warp's shuffles."""
    si = gl.arange(0, NSPLIT, layout=gl.SliceLayout(1, mW))
    dm = gl.arange(0, D, layout=gl.SliceLayout(0, mW))
    oa = _sb_cm_ld(poff + z + ((si * RPC + I) * (D * 4))[:, None] + dm[None, :] * 4)
    mo = poff + z + NSPLIT * RPC * D * 4 + (si * RPC + I) * 8
    ms = _sb_cm_ld(mo)
    ls = _sb_cm_ld(mo + 4)
    mx = gl.max(ms, axis=0)
    mx = gl.where(mx == -float("inf"), 0.0, mx)
    w = gl.exp2(ms - mx)
    acc = gl.sum(oa * w[:, None], axis=0) / gl.sum(w * ls, axis=0)
    acc = (acc * v_scale).to(gl.bfloat16).to(gl.float32)
    acc = acc * gl.rsqrt(gl.sum(acc * acc, axis=0) / D + eps)
    acc = acc * (1.0 / (1.0 + gl.exp(-gate)))
    gl.store(out_row + dm, acc.to(gl.bfloat16))


@gluon.jit
def _sb_kernel1w(qkv_ptr, loc_ptr, cs_ptr, ks_ptr, vs_ptr, k_cache, v_cache, pt_ptr, seq_ptr, out_ptr, qkv_stride,
                 pt_stride, chunk, sm_scale, eps, poff,
                 HQ: gl.constexpr, HKV: gl.constexpr, D: gl.constexpr, NSPLIT: gl.constexpr, BN: gl.constexpr,
                 NT: gl.constexpr, WINDOW: gl.constexpr, WG: gl.constexpr = 1, PT: gl.constexpr = 0,
                 P1: gl.constexpr = 0, part_o=None, part_ml=None, GM: gl.constexpr = 0, cnt_ptr=None,
                 P4: gl.constexpr = 0):
    """Sliding decode, CTA (request, KV head, split of the window's cached keys): the split's NT tiles
    gathered by cp.async (page indices and K/V issued before the PDL wait), S^T [BN, G] = K Q^T on wgmma (WG 1: E4M3,
    the tensor core's FP8 path as FA3; WG 2: FP16 on the E4M3 values, exact), the softmax down the keys of the whole
    chunk at once (one cross-warp max, one cross-warp sum), O^T [D, G] = V^T P^T (FP16: V^T converted into one reused
    buffer, P^T through shared memory); split 0 adds the step's own key (normed, RoPE, stored to the FP8 cache). GM 0:
    the partials are pushed over DSMEM to the cluster CTA that owns each query head (PT: from the wgmma accumulator)
    and merged there with the norm-gate; GM 2: stored to global memory and merged by the last-arriving split. The
    next kernel launches once the PDL wait has passed."""
    gl.static_assert(GM == 0 or GM == 2)
    gl.static_assert(GM == 2 or PT == 1)  # the cluster pushes from the accumulator
    G: gl.constexpr = HQ // HKV
    ROW: gl.constexpr = HKV * D
    LOG2E: gl.constexpr = 1.4426950408889634
    gl.static_assert(G == 8)
    gl.static_assert(NT <= 4 and (WG != 2 or NT <= 2))  # wg 2 holds each K tile as a register A operand
    RPC: gl.constexpr = G // NSPLIT if NSPLIT < G else 1   # query heads each merging CTA merges
    gl.static_assert(RPC <= 2 and (RPC == 1 or RPC * NSPLIT == G))
    t1 = gl.full([1], 0, gl.int32, layout=gl.BlockedLayout([1], [32], [4], [0]))
    pid = gl.program_id(0)
    s = pid % NSPLIT
    bh = pid // NSPLIT
    b = bh // HKV
    h = bh % HKV
    if not GM:  # (GM 2: no cluster)
        _sb_cm_init(t1, poff, NSPLIT * RPC * (D + 2) * 4)

    s_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 8, 16 if WG == 2 else 32])
    o_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 8, 16])
    ld: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])           # [BN, 64 B] half rows, 16 B each
    k8_l: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=8, rank=2)    # 64-byte rows
    kv_l: gl.constexpr = gl.SwizzledSharedLayout(16, 2, 4, [1, 0])
    f16_l: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)
    e3: gl.constexpr = gl.BlockedLayout([1, 1, 2], [2, 16, 1], [4, 1, 1], [2, 1, 0])   # [G, D/2, 2]
    el: gl.constexpr = gl.BlockedLayout([1, 2], [2, 16], [4, 1], [1, 0])               # [G, D]
    kl: gl.constexpr = gl.BlockedLayout([1, 2], [32, 1], [4, 1], [1, 0])               # [D/2, 2]
    vl: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])
    mW: gl.constexpr = gl.BlockedLayout([NSPLIT, 2], [1, 32], [1, 4], [1, 0])           # [NSPLIT, D]: one warp's worth
    if PT:
        gl.static_assert(WG == 2)  # S^T and O^T then share one accumulator layout

    k_s = gl.allocate_shared_memory(gl.float8e4nv, [NT, BN, D], k8_l)
    v_s = gl.allocate_shared_memory(gl.float8e4nv, [NT, BN, D], kv_l)
    v16_s = gl.allocate_shared_memory(gl.float16, [BN, D], f16_l)  # V as FP16, row-major: A = V^T is MN-major
    q_s = gl.allocate_shared_memory(gl.float8e4nv, [G, D], k8_l)
    p_s = gl.allocate_shared_memory(gl.float16, [NT if P1 == 0 else 1, G, BN], f16_l)  # P1: one tile's P^T at a time
    if WG == 2:  # exact QK: the queries as FP16 in shared memory, K tiles as FP16 register A operands
        q16_s = gl.allocate_shared_memory(gl.float16, [G, D], f16_l)
        ka_l: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=s_l, k_width=2)

    seq = gl.load(seq_ptr + b)
    lo = gl.maximum(seq - WINDOW + 1, 0)
    start = lo + s * chunk
    end = gl.minimum(start + chunk, seq)
    kn = gl.arange(0, BN, layout=gl.SliceLayout(1, ld))
    cb = gl.arange(0, D, layout=gl.SliceLayout(0, ld))
    pt_row = pt_ptr + b.to(gl.int64) * pt_stride
    for t in gl.static_range(NT):
        n = start + t * BN + kn
        nm = n < end
        rows = gl.load(pt_row + n, mask=nm, other=0)
        off = rows.to(gl.int64)[:, None] * ROW + h * D + cb[None, :]
        m2 = nm[:, None] & (cb[None, :] < D)
        gcp.async_copy_global_to_shared(k_s.index(t), k_cache + off, mask=m2)
        gcp.async_copy_global_to_shared(v_s.index(t), v_cache + off, mask=m2)
    gcp.commit_group()
    k_scale = gl.load(ks_ptr)
    v_scale = gl.load(vs_ptr)
    scale = sm_scale * k_scale * LOG2E
    loc = gl.load(loc_ptr + b).to(gl.int64)
    cs_row = cs_ptr + seq.to(gl.int64) * D
    HALF: gl.constexpr = D // 2
    fiq = gl.arange(0, HALF, layout=gl.SliceLayout(0, gl.SliceLayout(2, e3)))
    fik = gl.arange(0, HALF, layout=gl.SliceLayout(1, kl))
    z = _sb_pdl(t1, False)
    z = z + _sb_pdl(t1, True)

    qrow = qkv_ptr + (b + z).to(gl.int64) * qkv_stride
    dl: gl.constexpr = gl.SliceLayout(0, el)
    cq = gl.load(cs_row + fiq)
    sq = gl.load(cs_row + HALF + fiq)
    cnk = gl.load(cs_row + fik)
    snk = gl.load(cs_row + HALF + fik)
    q = _sb_q(qrow, cq, sq, h, eps, G, D, e3)
    if WG == 2:
        q16_s.store(q.to(gl.float16))
    else:
        q_s.store(q.to(gl.float8e4nv))
    dm = gl.arange(0, D, layout=gl.SliceLayout(0, mW))
    gate = gl.load(qrow + (HQ + 2 * HKV) * D + (h * G + (s * RPC) % G) * D + dm).to(gl.float32)
    L3: gl.constexpr = gl.BlockedLayout([1, 1, 4], [1, 2, 16], [1, 4, 1], [2, 1, 0])   # [NSPLIT, G, D] (GM 2)
    o2: gl.constexpr = gl.SliceLayout(0, L3)
    if GM == 2:  # every split may be the last arriver: all G gate rows of head h
        ggi = gl.arange(0, G, layout=gl.SliceLayout(1, o2))
        gdd = gl.arange(0, D, layout=gl.SliceLayout(0, o2))
        gate_all = gl.load(qrow + (HQ + 2 * HKV) * D + (h * G + ggi)[:, None] * D + gdd[None, :]).to(gl.float32)

    k8 = gl.zeros([D], gl.float32, layout=dl).to(gl.float8e4nv)
    v8 = gl.zeros([D], gl.float32, layout=dl).to(gl.float8e4nv)
    if s == 0:
        k8, v8 = _sb_newkv(qrow, cnk, snk, h, k_scale, v_scale, eps, HQ, HKV, D, kl, dl)
        ed = gl.arange(0, D, layout=dl)
        gl.store(k_cache + loc * ROW + h * D + ed, k8)
        gl.store(v_cache + loc * ROW + h * D + ed, v8)

    gcp.wait_group(0)
    fence_async_shared()
    gl.barrier()
    # S^T = K Q^T for every tile (async), V of tile 0 converted meanwhile
    if WG == 2:
        ka0 = k_s.index(0).load(ka_l).to(gl.float16)
        s0 = warpgroup_mma(ka0, q16_s.permute((1, 0)), gl.zeros([BN, G], gl.float32, layout=s_l),
                           use_acc=False, is_async=True)
        if NT == 2:
            ka1 = k_s.index(1).load(ka_l).to(gl.float16)
            s1 = warpgroup_mma(ka1, q16_s.permute((1, 0)), gl.zeros([BN, G], gl.float32, layout=s_l),
                               use_acc=False, is_async=True)
    else:
        s0 = warpgroup_mma(k_s.index(0), q_s.permute((1, 0)), gl.zeros([BN, G], gl.float32, layout=s_l),
                           use_acc=False, is_async=True)
        if NT >= 2:
            s1 = warpgroup_mma(k_s.index(1), q_s.permute((1, 0)), gl.zeros([BN, G], gl.float32, layout=s_l),
                               use_acc=False, is_async=True)
        if NT >= 3:
            s2 = warpgroup_mma(k_s.index(2), q_s.permute((1, 0)), gl.zeros([BN, G], gl.float32, layout=s_l),
                               use_acc=False, is_async=True)
        if NT >= 4:
            s3 = warpgroup_mma(k_s.index(3), q_s.permute((1, 0)), gl.zeros([BN, G], gl.float32, layout=s_l),
                               use_acc=False, is_async=True)
    v16_s.store(v_s.index(0).load(vl).to(gl.float16))
    sk = gl.arange(0, BN, layout=gl.SliceLayout(1, s_l))
    if NT == 4:
        s0, s1, s2, s3 = warpgroup_mma_wait(0, deps=[s0, s1, s2, s3])
    elif NT == 3:
        s0, s1, s2 = warpgroup_mma_wait(0, deps=[s0, s1, s2])
    elif NT == 2:
        if WG == 2:
            s0, s1, ka0, ka1 = warpgroup_mma_wait(0, deps=[s0, s1, ka0, ka1])
        else:
            s0, s1 = warpgroup_mma_wait(0, deps=[s0, s1])
    else:
        if WG == 2:
            s0, ka0 = warpgroup_mma_wait(0, deps=[s0, ka0])
        else:
            s0 = warpgroup_mma_wait(0, deps=[s0])
    if NT >= 2:
        x1 = gl.where(((start + BN + sk) < end)[:, None], s1 * scale, -float("inf"))
    if NT >= 3:
        x2 = gl.where(((start + 2 * BN + sk) < end)[:, None], s2 * scale, -float("inf"))
    if NT >= 4:
        x3 = gl.where(((start + 3 * BN + sk) < end)[:, None], s3 * scale, -float("inf"))
    x0 = gl.where(((start + sk) < end)[:, None], s0 * scale, -float("inf"))
    xm = x0
    if NT >= 2:
        xm = gl.maximum(xm, x1)
    if NT >= 3:
        xm = gl.maximum(xm, x2)
    if NT >= 4:
        xm = gl.maximum(xm, x3)
    mt = gl.max(xm, axis=0)                                                      # [G]
    mu = gl.where(mt == -float("inf"), 0.0, mt)
    p0 = gl.exp2(x0 - mu[None, :])
    ps = p0
    p_s.index(0).store(gl.permute(p0.to(gl.float16), [1, 0]))
    if NT >= 2:
        p1 = gl.exp2(x1 - mu[None, :])
        ps = ps + p1
        if P1 == 0:
            p_s.index(1).store(gl.permute(p1.to(gl.float16), [1, 0]))
    if NT >= 3:
        p2 = gl.exp2(x2 - mu[None, :])
        ps = ps + p2
        if P1 == 0:
            p_s.index(2).store(gl.permute(p2.to(gl.float16), [1, 0]))
    if NT >= 4:
        p3 = gl.exp2(x3 - mu[None, :])
        ps = ps + p3
        if P1 == 0:
            p_s.index(3).store(gl.permute(p3.to(gl.float16), [1, 0]))
    lt = gl.sum(ps, axis=0)
    fence_async_shared()
    gl.barrier()
    # O^T = V^T P^T, tile by tile through the one V buffer (stored row-major, 16-byte stores; read as MN-major A)
    acc = warpgroup_mma(v16_s.permute((1, 0)), p_s.index(0).permute((1, 0)), gl.zeros([D, G], gl.float32, layout=o_l),
                        use_acc=False, is_async=True)
    for t in gl.static_range(1, NT):
        acc = warpgroup_mma_wait(0, deps=[acc])
        gl.barrier()
        v16_s.store(v_s.index(t).load(vl).to(gl.float16))
        if P1:  # this tile's P^T into the one buffer the previous wgmma has finished reading
            if t == 1:
                p_s.index(0).store(gl.permute(p1.to(gl.float16), [1, 0]))
            elif t == 2:
                p_s.index(0).store(gl.permute(p2.to(gl.float16), [1, 0]))
            else:
                p_s.index(0).store(gl.permute(p3.to(gl.float16), [1, 0]))
        fence_async_shared()
        gl.barrier()
        acc = warpgroup_mma(v16_s.permute((1, 0)), p_s.index(0 if P1 else t).permute((1, 0)), acc, is_async=True)
    acc = warpgroup_mma_wait(0, deps=[acc])

    if GM:  # (GM 2) the new key folded in the accumulator layout, the partial (O, m, l) to global memory
        mto = gl.convert_layout(mt, gl.SliceLayout(0, o_l))
        lto = gl.convert_layout(lt, gl.SliceLayout(0, o_l))
        if s == 0:
            qf = gl.convert_layout(q, el)
            sn = gl.convert_layout(gl.sum(qf * k8.to(gl.float32)[None, :], axis=1) * scale,
                                   gl.SliceLayout(0, o_l))
            v8o = gl.convert_layout(v8.to(gl.float32), gl.SliceLayout(1, o_l))
            mn = gl.maximum(mto, sn)
            an = gl.exp2(mto - mn)
            pn = gl.exp2(sn - mn)
            lto = lto * an + pn
            acc = acc * an[None, :] + v8o[:, None] * pn[None, :]
            mto = mn
        gd = gl.arange(0, D, layout=gl.SliceLayout(1, o_l))
        gg = gl.arange(0, G, layout=gl.SliceLayout(0, o_l))
        prow = ((b * NSPLIT + s) * HQ + h * G + gg).to(gl.int64)
        gl.store(part_o + prow[None, :] * D + gd[:, None], acc)
        gl.store(part_ml + prow * 2, mto)
        gl.store(part_ml + prow * 2 + 1, lto)
        if GM == 2:  # the last-arriving split of (b, h) merges its G query heads
            gl.barrier()
            done = gl.atomic_add(cnt_ptr + bh, 1)
            if done == NSPLIT - 1:
                si = gl.arange(0, NSPLIT, layout=gl.SliceLayout(1, gl.SliceLayout(2, L3)))
                ri = gl.arange(0, G, layout=gl.SliceLayout(0, gl.SliceLayout(2, L3)))
                di = gl.arange(0, D, layout=gl.SliceLayout(0, gl.SliceLayout(1, L3)))
                pidx = (b * NSPLIT + si)[:, None] * HQ + h * G + ri[None, :]
                ms = gl.load(part_ml + pidx * 2, cache_modifier=".cg")
                ls = gl.load(part_ml + pidx * 2 + 1, cache_modifier=".cg")
                os = gl.load(part_o + pidx[:, :, None] * D + di[None, None, :], cache_modifier=".cg")
                mx = gl.max(ms, axis=0)
                mx = gl.where(mx == -float("inf"), 0.0, mx)
                wj = gl.exp2(ms - mx[None, :])
                lsum = gl.convert_layout(gl.sum(wj * ls, axis=0), gl.SliceLayout(1, o2))
                om = gl.sum(os * wj[:, :, None], axis=0)
                om = (om / lsum[:, None] * v_scale).to(gl.bfloat16).to(gl.float32)
                om = om * gl.rsqrt(gl.sum(om * om, axis=1) / D + eps)[:, None]
                om = om * (1.0 / (1.0 + gl.exp(-gate_all)))
                ro = gl.arange(0, G, layout=gl.SliceLayout(1, o2))
                do = gl.arange(0, D, layout=gl.SliceLayout(0, o2))
                gl.store(out_ptr + (b.to(gl.int64) * HQ + h * G + ro[:, None]) * D + do[None, :], om.to(gl.bfloat16))
                gl.atomic_xchg(cnt_ptr + bh, 0)
    else:  # (PT) the new key folded in and the partial pushed in the accumulator layout itself
        if s == 0:
            qf = gl.convert_layout(q, el)
            sn = gl.convert_layout(gl.sum(qf * k8.to(gl.float32)[None, :], axis=1) * scale,
                                   gl.SliceLayout(0, o_l))
            v8o = gl.convert_layout(v8.to(gl.float32), gl.SliceLayout(1, o_l))
            mn = gl.maximum(mt, sn)
            an = gl.exp2(mt - mn)
            pn = gl.exp2(sn - mn)
            lt = lt * an + pn
            acc = acc * an[None, :] + v8o[:, None] * pn[None, :]
            mt = mn
        z1 = _sb_cl(t1, 1)
        if P4:  # 16-byte pushes (mk_p4.py)
            _sb_cm_put4t(acc, mt, lt, s, z1, poff, NSPLIT, D, G, o_l, RPC)
        else:
            _sb_cm_put2t(acc, mt, lt, s, z1, poff, NSPLIT, D, G, o_l, RPC)
    if not GM:
        if s * RPC < G:
            z3 = _sb_cm_wait(t1, poff)
            orow = out_ptr + (b.to(gl.int64) * HQ + h * G + s * RPC) * D
            _sb_cm_merge1w(poff + 16, z3, v_scale, eps, gate, orow, NSPLIT, D, mW, RPC, 0)


_CM_OPTIN = set()


def _sb_cm_launch(args, kw, batch, ncta, extra, kernel):
    """`kernel` compiled for one CTA (warmup: no launch) and launched by Triton's launcher as clusters of ncta
    CTAs along x (grid batch * ncta), with `extra` bytes of dynamic shared memory past Triton's own
    allocation, at byte offset poff."""
    import inspect
    k = kernel.warmup(*args, grid=(batch * ncta,), **{**kw, "poff": 128})
    pm = tuple(k.packed_metadata)
    assert len(pm) == 3 and pm[1] == 1, pm
    poff = (k.metadata.shared + 127) // 128 * 128
    params = kernel.params
    vals = {p.name: p.default for p in params if p.default is not inspect.Parameter.empty}
    vals.update(zip([p.name for p in params], args))
    vals.update({n: v for n, v in kw.items() if n in vals or n in {p.name for p in params}})
    vals["poff"] = poff
    run = k.run  # (loads the module: k.function is set from here on)
    if poff + extra > 48 * 1024 and k.function not in _CM_OPTIN:  # Triton opts in only past its own
        import ctypes  # allocation; the exchange region can cross 48 KB on its own
        lib = ctypes.CDLL("libcuda.so.1")
        rc = lib.cuFuncSetAttribute(ctypes.c_void_p(k.function), 8, ctypes.c_int(227 * 1024 - 1024))
        assert rc == 0, rc  # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        _CM_OPTIN.add(k.function)
    run(batch, 1, 1, torch.cuda.current_stream().cuda_stream, k.function, (pm[0], ncta, poff + extra), None, None,
        None, *[vals[p.name] for p in params])
    return k


def sb_slide_decode(data, cfg, qkv, tokens, cos_sin):
    """Sliding-layer decode attention (q_len 1) at SB_M's batches: qkv [B, 2304] BF16 -> [B, 1, 1024] BF16 (normed x
    gated), with the step's new K/V rows stored to the FP8 cache. cos_sin: the RoPE table."""
    batch = cfg["batch"]
    fc = SB_CFG[batch]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    window = cfg["window"]
    assert cfg["q_len"] == 1 and cfg["page_size"] == 1 and window and cfg["rope_theta"] and hq // hkv == 8 and d == 64
    bn = fc["bn"]
    span = window - 1
    nsplit = max(1, min(fc["split"], triton.cdiv(span, bn)))
    chunk = triton.cdiv(triton.cdiv(span, nsplit), bn) * bn
    nsplit = triton.cdiv(span, chunk)
    # one CTA per (request, KV head, split); with fewer splits than query heads a CTA merges (hq // hkv) // nsplit
    assert nsplit <= 16 and (hq // hkv <= nsplit or (hq // hkv) % nsplit == 0), (nsplit, hq, hkv)
    out = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=qkv.device)
    args = (qkv, data["cache_loc"], cos_sin, data["k_scale"], data["v_scale"], data["k_cache"], data["v_cache"],
            data["page_table"], data["seq_lens"], out, qkv.stride(0), data["page_table"].stride(0), chunk,
            cfg["sm_scale"] * cfg["qk_scale_factor"], RMS_EPS)
    kw = dict(HQ=hq, HKV=hkv, D=d, NSPLIT=nsplit, BN=bn, NT=chunk // bn, WINDOW=window, WG=fc["wg"], PT=fc["pt"],
              P1=fc["p1"], num_warps=4, launch_pdl=True, **({"P4": 1} if fc.get("p4") else {}))
    if fc["gm"]:  # no cluster: partials to global memory, the last-arriving split merges
        part_o = torch.empty((batch, nsplit, hq, d), dtype=torch.float32, device=qkv.device)
        part_ml = torch.empty((batch, nsplit, hq, 2), dtype=torch.float32, device=qkv.device)
        _sb_kernel1w[(batch * hkv * nsplit,)](*args, 0, part_o=part_o, part_ml=part_ml, GM=2,
                                              cnt_ptr=_counter(batch * hkv, qkv.device), **kw)
    else:  # one cluster of nsplit CTAs per (request, KV head), the partials exchanged over DSMEM
        _sb_cm_launch(args, kw, batch * hkv, nsplit, 16 + nsplit * max(1, hq // hkv // nsplit) * (d + 2) * 4,
                      kernel=_sb_kernel1w)
    return out.view(batch, 1, hq * d)
"""Fused sliding-window attention: the attention block of a sliding (local) layer in one kernel, for every sliding
shape the small-batch decode kernel (attn_sliding_decode.py) and sv7 (attn_sliding_verify.py) don't take.

What it computes
    qkv [T, 2304] BF16 (or the qkv GEMM's FP32 split-K partials) -> [T, 1024] BF16, the input of the o projection:
    RMSNorm + interleaved RoPE of the queries (rounded to E4M3, as FA3 does) and of the block's new keys, the new
    K / V rows stored to the E4M3 cache, attention over the window's 2047 cached keys plus the block's own keys
    (causal), and the output RMSNorm x sigmoid(gate). `_fused_attn` runs one program per (request, block of HPB KV
    heads, block of ROWS query rows, split of the cached keys); the last-arriving split of each unit merges all
    splits exactly (log-sum-exp) and emits the output, or `_fa_merge_kernel` does (SEP_MERGE's batches).
    Its launcher `_fused` (attn_sliding_verify.py) picks the launch shape from FUSED_CFG and FUSED_BATCH.

Where it runs (experiments/clean/LIVE.md)
    Scored [8] and [10] (sliding verify at batch 16 / 32: QK8, 64-key tiles, 8 / 4 splits, page-table prefetch,
    `_fa_merge_kernel` at 8 rows per CTA). Tests 0, 2, 3, 5, 7, 9, 11 and 21 nearby cases: sliding decode at the
    batches outside SB_M, sliding verify at batches other than 1 / 16 / 32, and page size 64.

Technique
    One kernel instead of norm, RoPE, cache store, attention, merge and norm-gate launches. Split-KV so that a
    small batch still fills the SMs (FUSED_CFG targets per_sm units per SM), with a merge that costs no extra
    launch: a per-unit arrival counter (`_counter`), and the last split merges. The query rows of HPB KV heads
    share each 128-byte cache row (whole rows per gather); the 8 tokens x 8 query heads of a verify block form the
    MMA's M rows. QK8: Q and K stay E4M3 in the QK dot, which is exact in the FP32 accumulator. PRE moves the
    first key tile's loads before the PDL wait, into the qkv GEMM's tail. At [8] / [10] the separate row-parallel
    merge `_fa_merge_kernel` beats the last-arriver merge, because the balanced splits end together: standalone
    19.5 -> 16.0 us (d16) and 24.6 -> 21.6 us (d32), attention ends ~15.4 us after its launch at [8]
    (experiments/attn/ATTN.md, parts 4 and 9).

Invariants
    SM90 build (PDL); sliding layers only (WINDOW > 0, RoPE); any page size; E4M3 KV cache with per-tensor
    scales; BF16 activations; P.V in FP16 with FP32 accumulation, FP32 softmax over every key. The new cache rows
    are written exactly as `_qk_norm_fp8_store` would (the bit-identity other sliding kernels match).

Provenance
    `_fused_attn`, `_combine_ml`, `_combine`, `_emit_pre`, FUSED_CFG, MERGE_ELEMS and `_counter` derive from team
    bigboateng's judged solution (https://github.com/operatorstack/open-kernel-challenge-solutions), MIT License.
    Ours on top: `_fold_ld` and PRE (the bubbles session); `_fa_tile`, the QK8 path, page-table prefetch,
    FUSED_BATCH, SEP_MERGE and `_fa_merge_kernel` (the decode session, experiments/sdec/SDEC.md).

    MIT License

    Copyright (c) 2026 bigboateng

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

Uses from other parts: nothing at import; `_fused` (attn_sliding_verify.py) launches it. `_counter` is shared with
attn_verify.py, attn_decode.py and `_fused`.
"""

_COUNTERS = {}


def _counter(n, device):
    """Per-unit arrival counters for a last-arriver merge, cached per (device, n): zero at rest, each merge resets
    its own to zero (shape-sized, not data-derived; one kernel at a time uses a given counter)."""
    key = (device, n)
    if key not in _COUNTERS:
        _COUNTERS[key] = torch.zeros(n, dtype=torch.int32, device=device)
    return _COUNTERS[key]


# partial elements loaded per step of the last-arriver merge
MERGE_ELEMS = tl.constexpr(16384)

@triton.jit
def _combine_ml(part_o, part_ml, first, count, r, dd, ROWS: tl.constexpr, D: tl.constexpr, NP2: tl.constexpr):
    """Exact log-sum-exp merge of `count` partials starting at index `first`: (unnormalized o, l, m)."""
    SB1: tl.constexpr = MERGE_ELEMS // (ROWS * D) if MERGE_ELEMS // (ROWS * D) > 0 else 1
    if SB1 >= NP2:
        # Every partial fits in one step: issue the m, l and o loads together (one L2 round trip).
        sa = tl.arange(0, NP2)
        sam = sa < count
        mptr1 = part_ml + ((first + sa[:, None]) * ROWS + r[None, :]) * 2
        ma = tl.load(mptr1, mask=sam[:, None], other=-float("inf"), cache_modifier=".cg")
        la = tl.load(mptr1 + 1, mask=sam[:, None], other=0.0, cache_modifier=".cg")
        oa = tl.load(part_o + ((first + sa[:, None, None]) * ROWS + r[None, :, None]) * D + dd[None, None, :],
                     mask=sam[:, None, None], other=0.0, cache_modifier=".cg")
        mx1 = tl.max(ma, 0)
        mx1 = tl.where(mx1 == -float("inf"), 0.0, mx1)
        wa = tl.exp2(ma - mx1[None, :])
        return tl.sum(wa[:, :, None] * oa, 0), tl.sum(wa * la, 0), mx1
    si = tl.arange(0, NP2)
    smask = si[:, None] < count
    mptr = part_ml + ((first + si[:, None]) * ROWS + r[None, :]) * 2
    ms = tl.load(mptr, mask=smask, other=-float("inf"), cache_modifier=".cg")
    ls = tl.load(mptr + 1, mask=smask, other=0.0, cache_modifier=".cg")
    mx = tl.max(ms, 0)
    mx = tl.where(mx == -float("inf"), 0.0, mx)
    lsum = tl.sum(tl.exp2(ms - mx[None, :]) * ls, 0)
    o = tl.zeros([ROWS, D], tl.float32)
    SB: tl.constexpr = MERGE_ELEMS // (ROWS * D) if MERGE_ELEMS // (ROWS * D) > 0 else 1
    sb = tl.arange(0, SB)
    for k0 in range(0, count, SB):
        sj = k0 + sb
        sjm = sj < count
        mj = tl.load(part_ml + ((first + sj[:, None]) * ROWS + r[None, :]) * 2,
                     mask=sjm[:, None], other=-float("inf"), cache_modifier=".cg")
        oj = tl.load(part_o + ((first + sj[:, None, None]) * ROWS + r[None, :, None]) * D + dd[None, None, :],
                     mask=sjm[:, None, None], other=0.0, cache_modifier=".cg")
        o += tl.sum(tl.exp2(mj - mx[None, :])[:, :, None] * oj, 0)
    return o, lsum, mx

@triton.jit
def _combine(part_o, part_ml, first, count, r, dd, ROWS: tl.constexpr, D: tl.constexpr, NP2: tl.constexpr):
    o, lsum, mx = _combine_ml(part_o, part_ml, first, count, r, dd, ROWS, D, NP2)
    return o, lsum

@triton.jit
def _emit_pre(o, lsum, v_scale, eps, gate, out_ptr, tok, qh, rvalid, dd, HQ: tl.constexpr, D: tl.constexpr):
    """Normalize the merged attention, round to BF16 as FA3's output is, then RMSNorm x sigmoid(gate), the gate preloaded
    in registers (at kernel start, off the merge's critical path)."""
    o = (o / lsum[:, None] * v_scale).to(tl.bfloat16).to(tl.float32)
    o = o * tl.rsqrt(tl.sum(o * o, 1) / D + eps)[:, None]
    o = o * tl.sigmoid(gate.to(tl.float32))
    tl.store(out_ptr + (tok.to(tl.int64)[:, None] * HQ + qh[:, None]) * D + dd[None, :], o.to(tl.bfloat16),
             mask=rvalid[:, None])

@triton.jit
def _fold_ld(ptr, off, mask, MN, FOLD: tl.constexpr):
    """A load of the BF16 qkv activation, or with FOLD > 0 the sum of the qkv GEMM's FOLD FP32 split-K
    partials (ptr + s MN + off) in split order from zero, rounded to BF16: _splitk_reduce_kernel's arithmetic exactly."""
    if FOLD == 0:
        return tl.load(ptr + off, mask=mask, other=0.0)
    a = tl.zeros_like(off).to(tl.float32)
    for sp in tl.static_range(FOLD):
        a += tl.load(ptr + sp * MN + off, mask=mask, other=0.0)
    return a.to(tl.bfloat16)


@triton.jit
def _fa_tile(q, q8, k, v, n, nm, qpos, m_i, l_i, acc, scale, WINDOW: tl.constexpr, QK8: tl.constexpr):
    """One key tile of _fused_attn's loop body, from the cache's raw FP8 rows (the same arithmetic)."""
    if QK8:
        sc = tl.dot(q8, tl.trans(k), out_dtype=tl.float32) * scale
    else:
        sc = tl.dot(q, tl.trans(k.to(tl.float16))) * scale
    ok = nm[None, :]
    ok = ok & (n[None, :] > qpos[:, None] - WINDOW)
    sc = tl.where(ok, sc, -float("inf"))
    m_new = tl.maximum(m_i, tl.max(sc, 1))
    m_use = tl.where(m_new == -float("inf"), 0.0, m_new)
    p = tl.exp2(sc - m_use[:, None])
    alpha = tl.exp2(m_i - m_use)
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v.to(tl.float16))
    return m_new, l_i, acc


@triton.jit
def _fused_attn(qkv_ptr, loc_ptr, cos_sin_ptr, ks_ptr, vs_ptr, k_cache, v_cache, pt_ptr, seq_ptr,
                part_o, part_ml, part2_o, part2_ml, cnt_ptr, out_ptr,
                qkv_stride, pt_stride, chunk, sm_scale, eps,
                HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, L: tl.constexpr, HPB: tl.constexpr,
                ROWS: tl.constexpr, LP: tl.constexpr, PAGE: tl.constexpr, BLOCK_N: tl.constexpr,
                NSPLIT: tl.constexpr, NSP2: tl.constexpr, WINDOW: tl.constexpr,
                PREFETCH: tl.constexpr, NRB: tl.constexpr, QK8: tl.constexpr, GPRE: tl.constexpr,
                USE_PDL: tl.constexpr = False, MN=0, FOLD: tl.constexpr = 0, PRE: tl.constexpr = False,
                SEPM: tl.constexpr = False):
    """Sliding-window attention end to end for one (request, block of HPB KV heads, block of ROWS query
    rows, split of the window's cached keys): q norm + RoPE (rounded to E4M3, as FA3), the split's key tiles
    (E4M3 x E4M3 or FP16 QK dots, FP16 PV, FP32 online softmax), split 0 also the block's own new keys (normed, RoPE,
    stored to the FP8 cache, attended causally), then the partial; the last-arriving split merges the unit exactly
    and applies RMSNorm x sigmoid(gate) (SEPM: `_fa_merge_kernel` does instead). PRE: the first tile loads before
    the PDL wait; FOLD > 0: qkv is the qkv GEMM's FP32 split-K partials (see `_fold_ld`)."""
    tl.static_assert(WINDOW > 0, "sliding layers only")
    tl.static_assert(GPRE or SEPM, "the in-kernel merge emits with the preloaded gate")
    if SEPM:  # _fa_merge_kernel (PDL) may launch now; its wait covers this whole grid
        tl.extra.cuda.gdc_launch_dependents()
    if USE_PDL and not PRE:  # wait for the producer grid, then let the next kernel launch
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    G: tl.constexpr = HQ // HKV
    NHB: tl.constexpr = HKV // HPB
    b = tl.program_id(0)
    hblk = tl.program_id(1) // NRB             # block of HPB KV heads
    rb = tl.program_id(1) % NRB                # block of ROWS query rows within it
    s = tl.program_id(2)                       # split of the cached keys
    DB: tl.constexpr = HPB * D                 # columns of one block: HPB heads side by side
    HALF: tl.constexpr = D // 2
    LOG2E: tl.constexpr = 1.4426950408889634
    seq = tl.load(seq_ptr + b)                 # cached tokens; the block's tokens sit at seq .. seq+L-1
    k_scale = tl.load(ks_ptr)
    v_scale = tl.load(vs_ptr)
    scale = sm_scale * k_scale * LOG2E
    if PRE:  # this split's first key tile (cached rows, never the producer's output) before the wait
        lo_p = tl.maximum(seq - WINDOW + 1, 0)
        start_p = lo_p + s * chunk
        n_p = start_p + tl.arange(0, BLOCK_N)
        nm_p = n_p < tl.minimum(start_p + chunk, seq)
        row_p = tl.load(pt_ptr + b.to(tl.int64) * pt_stride + n_p // PAGE, mask=nm_p, other=0).to(tl.int64) * PAGE \
            + n_p % PAGE
        off_p = row_p[:, None] * (HKV * D) + hblk * (HPB * D) + tl.arange(0, HPB * D)[None, :]
        k_p = tl.load(k_cache + off_p, mask=nm_p[:, None], other=0.0)
        if PRE != 2:  # PRE == 2: the V tile after the wait (fewer live registers across the query prologue)
            v_p = tl.load(v_cache + off_p, mask=nm_p[:, None], other=0.0)
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()

    # Query rows r = (head in block, token, group); block-diagonal columns (zero off the row's head).
    r = tl.arange(0, ROWS)
    rg = rb * ROWS + r                         # row index within the head block
    hb = rg // (L * G)
    j = (rg // G) % L
    g = rg % G
    rvalid = rg < HPB * L * G
    qh = (hblk * HPB + hb) * G + g
    tok = b * L + j
    c2 = tl.arange(0, DB // 2)                 # RoPE pair index across the block
    chb = c2 // HALF
    ci = c2 % HALF
    qmask = rvalid[:, None] & (chb[None, :] == hb[:, None])
    qoff = tok.to(tl.int64)[:, None] * qkv_stride + qh[:, None] * D + 2 * ci[None, :]
    qe = _fold_ld(qkv_ptr, qoff, qmask, MN, FOLD).to(tl.float32)
    qo = _fold_ld(qkv_ptr, qoff + 1, qmask, MN, FOLD).to(tl.float32)
    inv = tl.rsqrt((tl.sum(qe * qe, 1) + tl.sum(qo * qo, 1)) / D + eps)[:, None]
    qe = (qe * inv).to(tl.bfloat16).to(tl.float32)
    qo = (qo * inv).to(tl.bfloat16).to(tl.float32)
    qpos = seq + j
    cs = cos_sin_ptr + qpos.to(tl.int64)[:, None] * D + ci[None, :]
    cq = tl.load(cs, mask=qmask, other=0.0)
    sq = tl.load(cs + HALF, mask=qmask, other=0.0)
    qe, qo = (qe * cq - qo * sq).to(tl.bfloat16).to(tl.float32), (qe * sq + qo * cq).to(tl.bfloat16).to(tl.float32)
    # Queries rounded to E4M3, as FA3 does.
    q8 = tl.reshape(tl.join(qe, qo), [ROWS, DB]).to(tl.float8e4nv)
    q = q8.to(tl.float16)
    # The gate is needed only by the merging program, but loading it here takes its DRAM round trip off the
    # merge's critical path (every program loads it; 2 KB).
    if GPRE:
        dgt = tl.arange(0, D)
        gate_pre = _fold_ld(qkv_ptr, tok.to(tl.int64)[:, None] * qkv_stride + (HQ + 2 * HKV) * D + qh[:, None] * D
                            + dgt[None, :], rvalid[:, None], MN, FOLD)

    dcol = tl.arange(0, DB)
    m_i = tl.full([ROWS], -float("inf"), tl.float32)
    l_i = tl.zeros([ROWS], tl.float32)
    acc = tl.zeros([ROWS, DB], tl.float32)

    # Cached keys of this split: the window's cached part.
    lo = tl.maximum(seq - WINDOW + 1, 0)
    start = lo + s * chunk
    end = tl.minimum(start + chunk, seq)
    pt_row = pt_ptr + b.to(tl.int64) * pt_stride
    lo_loop = start
    if PRE:  # the tile preloaded before the wait, then the rest of the split as usual
        if PRE == 2:
            v_p = tl.load(v_cache + off_p, mask=nm_p[:, None], other=0.0)
        m_i, l_i, acc = _fa_tile(q, q8, k_p, v_p, n_p, nm_p, qpos, m_i, l_i, acc, scale, WINDOW, QK8)
        lo_loop = start + BLOCK_N
    n = lo_loop + tl.arange(0, BLOCK_N)
    if PREFETCH:
        page = tl.load(pt_row + n // PAGE, mask=n < end, other=0)
    else:
        page = n
    for n0 in range(lo_loop, end, BLOCK_N):
        n = n0 + tl.arange(0, BLOCK_N)
        nm = n < end
        if PREFETCH:
            # The next tile's page indices load while this tile's rows are fetched and used.
            nn = n + BLOCK_N
            page_next = tl.load(pt_row + nn // PAGE, mask=nn < end, other=0)
            row = page.to(tl.int64) * PAGE + n % PAGE
            page = page_next
        else:
            row = tl.load(pt_row + n // PAGE, mask=nm, other=0).to(tl.int64) * PAGE + n % PAGE
        off = row[:, None] * (HKV * D) + hblk * DB + dcol[None, :]
        if QK8:
            k = tl.load(k_cache + off, mask=nm[:, None], other=0.0)
        else:
            k = tl.load(k_cache + off, mask=nm[:, None], other=0.0).to(tl.float16)
        v = tl.load(v_cache + off, mask=nm[:, None], other=0.0).to(tl.float16)
        if QK8:
            # E4M3 x E4M3 products are exact in the fp32 accumulator; q is already E4M3-rounded, as FA3 does.
            sc = tl.dot(q8, tl.trans(k), out_dtype=tl.float32) * scale
        else:
            sc = tl.dot(q, tl.trans(k)) * scale
        ok = nm[None, :]
        ok = ok & (n[None, :] > qpos[:, None] - WINDOW)
        sc = tl.where(ok, sc, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        m_use = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.exp2(sc - m_use[:, None])
        alpha = tl.exp2(m_i - m_use)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
        m_i = m_new

    if s == 0:
        # The block's new keys and values: normalized (+ RoPE), stored to the cache as E4M3, and attended
        # causally from registers (other programs read only rows below seq).
        jn = tl.arange(0, LP)
        jm = jn < L
        ntok = b * L + jn
        koff = ntok.to(tl.int64)[:, None] * qkv_stride + (HQ + hblk * HPB) * D + 2 * c2[None, :]
        ke = _fold_ld(qkv_ptr, koff, jm[:, None], MN, FOLD).to(tl.float32)
        ko = _fold_ld(qkv_ptr, koff + 1, jm[:, None], MN, FOLD).to(tl.float32)
        ke3 = tl.reshape(ke, [LP, HPB, HALF])
        ko3 = tl.reshape(ko, [LP, HPB, HALF])
        kinv = tl.rsqrt((tl.sum(ke3 * ke3, 2) + tl.sum(ko3 * ko3, 2)) / D + eps)[:, :, None]
        ke = tl.reshape((ke3 * kinv).to(tl.bfloat16).to(tl.float32), [LP, DB // 2])
        ko = tl.reshape((ko3 * kinv).to(tl.bfloat16).to(tl.float32), [LP, DB // 2])
        npos = seq + jn
        csk = cos_sin_ptr + npos.to(tl.int64)[:, None] * D + ci[None, :]
        ck = tl.load(csk, mask=jm[:, None], other=0.0)
        sk = tl.load(csk + HALF, mask=jm[:, None], other=0.0)
        ke, ko = (ke * ck - ko * sk).to(tl.bfloat16).to(tl.float32), (ke * sk + ko * ck).to(tl.bfloat16).to(tl.float32)
        k8 = (tl.reshape(tl.join(ke, ko), [LP, DB]) / k_scale).to(tl.float8e4nv)
        vraw = _fold_ld(qkv_ptr, ntok.to(tl.int64)[:, None] * qkv_stride + (HQ + HKV + hblk * HPB) * D
                        + dcol[None, :], jm[:, None], MN, FOLD).to(tl.float32)
        loc = tl.load(loc_ptr + ntok, mask=jm, other=0)
        v8 = (vraw / v_scale).to(tl.float8e4nv)
        coff = loc[:, None] * (HKV * D) + hblk * DB + dcol[None, :]
        tl.store(k_cache + coff, k8, mask=jm[:, None] & (rb == 0))
        tl.store(v_cache + coff, v8, mask=jm[:, None] & (rb == 0))
        sc = tl.dot(q, tl.trans(k8.to(tl.float16))) * scale
        sc = tl.where(jm[None, :] & (jn[None, :] <= j[:, None]), sc, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        p = tl.exp2(sc - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v8.to(tl.float16))
        m_i = m_new

    # This split's partial: each row keeps only its own head's columns.
    dd = tl.arange(0, D)
    if HPB == 1:
        o_part = acc
    else:
        acc3 = tl.reshape(acc, [ROWS, HPB, D])
        sel = tl.arange(0, HPB)[None, :, None] == hb[:, None, None]
        o_part = tl.sum(tl.where(sel, acc3, 0.0), 1)
    unit = ((b * NHB + hblk) * NRB + rb).to(tl.int64)
    pbase = (unit * NSPLIT + s) * ROWS
    tl.store(part_o + (pbase + r[:, None]) * D + dd[None, :], o_part)
    tl.store(part_ml + (pbase + r) * 2, m_i)
    tl.store(part_ml + (pbase + r) * 2 + 1, l_i)

    tl.debug_barrier()
    if not SEPM:  # (SEPM: _fa_merge_kernel merges)
        done = tl.atomic_add(cnt_ptr + unit, 1)
        if done == NSPLIT - 1:
            # Last program of this unit: exact merge of every split, then RMSNorm x sigmoid(gate).
            o, lsum = _combine(part_o, part_ml, unit * NSPLIT, NSPLIT, r, dd, ROWS, D, NSP2)
            _emit_pre(o, lsum, v_scale, eps, gate_pre, out_ptr, tok, qh, rvalid, dd, HQ, D)
            tl.atomic_xchg(cnt_ptr + unit, 0)


@triton.jit
def _fa_merge_kernel(part_o, part_ml, qkv_ptr, vs_ptr, out_ptr, qkv_stride, eps, MN,
                     HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, L: tl.constexpr, HPB: tl.constexpr,
                     ROWS: tl.constexpr, NRB: tl.constexpr, NSPLIT: tl.constexpr, NSP2: tl.constexpr,
                     RS: tl.constexpr, FOLD: tl.constexpr = 0, GEARLY: tl.constexpr = False,
                     USE_PDL: tl.constexpr = False):
    """Rows [RS * program_id(1), + RS) of _fused_attn's unit program_id(0): the exact
    log-sum-exp merge of its NSPLIT partials (all in one step), then _emit_pre. GEARLY: the gate rows load before the
    PDL wait (only when the attention kernel itself was launched after its producer completed)."""
    unit = tl.program_id(0)
    G: tl.constexpr = HQ // HKV
    NHB: tl.constexpr = HKV // HPB
    b = unit // (NHB * NRB)
    hblk = (unit // NRB) % NHB
    rb = unit % NRB
    r = tl.program_id(1) * RS + tl.arange(0, RS)   # rows within the unit's ROWS
    rg = rb * ROWS + r
    hb = rg // (L * G)
    j = (rg // G) % L
    g = rg % G
    rvalid = rg < HPB * L * G
    qh = (hblk * HPB + hb) * G + g
    tok = b * L + j
    dd = tl.arange(0, D)
    goff = tok.to(tl.int64)[:, None] * qkv_stride + (HQ + 2 * HKV) * D + qh[:, None] * D + dd[None, :]
    if GEARLY:
        gate = _fold_ld(qkv_ptr, goff, rvalid[:, None], MN, FOLD)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    if not GEARLY:
        gate = _fold_ld(qkv_ptr, goff, rvalid[:, None], MN, FOLD)
    v_scale = tl.load(vs_ptr)
    sa = tl.arange(0, NSP2)
    sam = sa < NSPLIT
    first = unit * NSPLIT
    mptr = part_ml + ((first + sa[:, None]) * ROWS + r[None, :]) * 2
    ma = tl.load(mptr, mask=sam[:, None], other=-float("inf"), cache_modifier=".cg")
    la = tl.load(mptr + 1, mask=sam[:, None], other=0.0, cache_modifier=".cg")
    oa = tl.load(part_o + ((first + sa[:, None, None]) * ROWS + r[None, :, None]) * D + dd[None, None, :],
                 mask=sam[:, None, None], other=0.0, cache_modifier=".cg")
    mx = tl.max(ma, 0)
    mx = tl.where(mx == -float("inf"), 0.0, mx)
    wa = tl.exp2(ma - mx[None, :])
    o = tl.sum(wa[:, :, None] * oa, 0)
    lsum = tl.sum(wa * la, 0)
    _emit_pre(o, lsum, v_scale, eps, gate, out_ptr, tok, qh, rvalid, dd, HQ, D)


"""Sliding-window verify attention at batch 1 (sv7), and the host launchers of the fused attention kernel and of the
dense projections.

What it computes
    `sv7_slide_verify`: the attention of a sliding-window layer for one request's 8-token verify block (q_len 8,
    16 query heads in 2 KV-head groups of 8, head_dim 64, window 2048), end to end, as `_fused_attn` does it:
    RMSNorm + RoPE of the queries and of the block's new keys, the new K / V rows stored to the FP8 cache, attention
    over the 2047 cached keys of the window plus the block's own keys (causal), and the output RMSNorm x
    sigmoid(gate). qkv [8, 2304] (or the qkv GEMM's FP32 split-K partials, see QKV_FOLD) -> [1, 8, 1024] BF16.
    `_fused`: the launcher of `_fused_attn` (the fused attention kernel) for every other sliding-window shape.
    `_gemm`: the dense projection dispatch (the swap GEMM at its fixed shapes, else SGLang's).

Where it runs
    `_sv7_kernel`: sliding layers, batch 1, q_len 8, page size 1 (scored shape [6]; kernel_fn routes batches in
    SV7_M). `_fused`: the other sliding shapes (decode at batches the small-batch kernel doesn't take, verify at
    batch > 1, page sizes other than 1). `_gemm`: the dense projections `_dense` doesn't send to the 12-bit or
    small-m kernels.

Technique (sv7)
    64 CTAs = (KV head, row block of 32 query rows, split of 128 cached keys), in clusters of 16 (the splits of a
    row block). Launched with PDL while the qkv GEMM still runs; before the PDL wait each CTA gathers its 128 keys
    (K by cp.async into shared memory as the E4M3 wgmma operand, V through registers into FP16 shared memory), the
    RoPE rows and the cache locations, so after the wait only the 32 query rows (and split s < 8 the new key / value
    of token s) are read. One E4M3 QK wgmma (M = 64: 32 query rows plus zero padding), the online softmax in FP32,
    one FP16 PV wgmma with FP32 accumulation; split s < 8 adds token s's own key causally. The 16 partials of each
    query row are merged exactly (log-sum-exp) over distributed shared memory: each CTA pushes its partial rows to
    their owners with 8-byte st.async and merges RPC = 2 rows. The o projection is triggered once the query rows
    are loaded, so its weight stream overlaps the rest of the attention without competing with those loads.
    Why it is fast: everything that does not depend on the qkv GEMM happens during it; a CTA needs ~37 KB of shared
    memory, which lets its clusters sit beside the GEMM's CTAs (180 KB each) and start ~9 us early; the new keys are
    spread over 8 splits, so no split trails the others; the merge never leaves the cluster.
    Measured (forge H200, in the layer, paired cold-L2 graph replays): [6] 1.015-1.030 forward / 0.969-0.981 revert
    on two router seeds against `_fused_attn` with its cluster merge, about +0.2-0.3% of the score; attention ends
    5.9 us after the qkv GEMM against 9.0.

Invariants
    SM90 (wgmma, clusters, st.async, PDL). Page size 1, E4M3 KV cache with per-tensor scales, BF16 activations.
    Q.K in E4M3 with FP32 accumulation (FA3's FP8 path); P.V in FP16 with FP32 accumulation; FP32 softmax over every
    key. The new K / V cache rows are bit-identical to `_fused_attn`'s; the output is within E4M3-QK rounding of it
    (relative L2 1.8e-3).

Provenance
    `_sv7_*` and `sv7_slide_verify`: the decode session (experiments/sdec/SDEC.md, "[6] redesign"; the cluster
    helpers `_sb_*` live with the small-batch sliding decode attention). `_fused` and `_gemm` derive from team
    bigboateng's judged solution (https://github.com/operatorstack/open-kernel-challenge-solutions), MIT License:

    MIT License

    Copyright (c) 2026 bigboateng

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

Uses from other parts: `_sb_cm_init`, `_sb_cm_wait`, `_sb_cm_ld`, `_sb_cl`, `_sb_pdl`, `_sb_cm_launch` (cluster and
PDL helpers, small-batch sliding decode attention); `_fused_attn`, `_fa_merge_kernel`, FUSED_CFG, FUSED_BATCH,
SEP_MERGE (fused attention); `_counter`, RMS_EPS, _PDL_KW (header); SWAP_CFG, `_gemm_swap`,
`_bf16_gemm_dispatch_impl` (dense projections).
"""


@gluon.jit
def _sv7_ld(ptr, off, mask, MN, FOLD: gl.constexpr):
    """qkv values at `off` as FP32: a BF16 load, or with FOLD > 0 the qkv GEMM's FOLD FP32 split-K partials
    (ptr + k * MN + off) summed in split order from zero and rounded to BF16, exactly as the split-K reduce does."""
    if FOLD == 0:
        return gl.load(ptr + off, mask=mask, other=0.0).to(gl.float32)
    a = gl.load(ptr + off, mask=mask, other=0.0) + 0.0  # 0 + p0: a -0.0 partial sums to +0.0, as from zero
    for k in gl.static_range(1, FOLD):
        a = a + gl.load(ptr + k * MN + off, mask=mask, other=0.0)
    return a.to(gl.bfloat16).to(gl.float32)


@gluon.jit
def _sv7_put(o, m, l, q, s, z, poff, RB: gl.constexpr, NSPLIT: gl.constexpr, RPC: gl.constexpr, D: gl.constexpr,
             el: gl.constexpr, P4: gl.constexpr = 0, NW: gl.constexpr = 4):
    """Push this CTA's partial (O, and the row max m / sum l) to the cluster CTAs that merge it: row q < RB goes to
    CTA q // RPC, slot s * RPC + q % RPC, as 8-byte st.async completing on that CTA's mbarrier at shared offset poff
    (O at poff + 16, then the (m, l) pairs, sent with the d = 0 column pair). Rows from RB are padding."""
    if P4:  # (SV7_P4, mk_p4.py) 4 consecutive d per thread: one st.async.v4 per 4 values, (m, l) as one v2
        pl: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [NW, 1], [1, 0])   # [R, D]
        o = gl.convert_layout(o, pl)
        q = gl.convert_layout(q, gl.SliceLayout(1, pl))
        m = gl.convert_layout(m, gl.SliceLayout(1, pl))
        l = gl.convert_layout(l, gl.SliceLayout(1, pl))
        dd = gl.arange(0, D, layout=gl.SliceLayout(0, pl))
        zi = gl.zeros(o.shape, gl.int32, layout=pl)
        zf = gl.zeros(o.shape, gl.float32, layout=pl)
        d2 = zi + dd[None, :]
        ok = q < RB
        rank = gl.where(ok, q // RPC, 0)
        slot = s * RPC + q % RPC
        gl.inline_asm_elementwise(
            "{\n\t.reg .pred %svp, %svq;\n\t.reg .b32 %sva, %svb, %svc;\n\tsetp.ne.u32 %svq, $36, 0;\n\t"
            "mov.u32 %svc, global_smem;\n\tadd.u32 %svb, %svc, $12;\n\tmapa.shared::cluster.u32 %svb, %svb, $8;\n\t"
            "add.u32 %sva, %svc, $4;\n\tmapa.shared::cluster.u32 %sva, %sva, $8;\n\t"
            "@%svq st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%sva], {$16, $17, $18, $19}, [%svb];\n\t"
            "setp.eq.u32 %svp, $24, 0;\n\tand.pred %svp, %svp, %svq;\n\tadd.u32 %sva, %svc, $20;\n\t"
            "mapa.shared::cluster.u32 %sva, %sva, $8;\n\t"
            "@%svp st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%sva], {$28, $32}, [%svb];\n\t}\n\t"
            "mov.u32 $0, 0;\n\tmov.u32 $1, 0;\n\tmov.u32 $2, 0;\n\tmov.u32 $3, 0;",
            "=r,=r,=r,=r," + "r,r,r,r," * 3 + "f,f,f,f," + "r,r,r,r," * 2 + "f,f,f,f," * 2 + "r,r,r,r",
            [zi + (poff + 16 + z + slot * (D * 4))[:, None] + d2 * 4, zi + rank[:, None], zi + poff + z, o,
             zi + (poff + 16 + z + NSPLIT * RPC * D * 4 + slot * 8)[:, None], d2, m[:, None] + zf, l[:, None] + zf,
             zi + ok.to(gl.int32)[:, None]],
            dtype=gl.int32, is_pure=False, pack=4)
    else:
        dd = gl.arange(0, D, layout=gl.SliceLayout(0, el))
        zi = gl.zeros(o.shape, gl.int32, layout=el)
        d2 = zi + dd[None, :]
        zf = gl.zeros(o.shape, gl.float32, layout=el)
        ml = gl.where(d2 % 2 == 0, m[:, None] + zf, l[:, None] + zf)
        ok = q < RB
        rank = gl.where(ok, q // RPC, 0)
        slot = s * RPC + q % RPC
        gl.inline_asm_elementwise(
            "{\n\t.reg .pred %svp, %svq;\n\t.reg .b32 %sva, %svb, %svc;\n\tsetp.ne.u32 %svq, $16, 0;\n\t"
            "mov.u32 %svc, global_smem;\n\tadd.u32 %svb, %svc, $6;\n\tmapa.shared::cluster.u32 %svb, %svb, $4;\n\t"
            "add.u32 %sva, %svc, $2;\n\tmapa.shared::cluster.u32 %sva, %sva, $4;\n\t"
            "@%svq st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%sva], {$8, $9}, [%svb];\n\t"
            "setp.eq.u32 %svp, $12, 0;\n\tand.pred %svp, %svp, %svq;\n\tadd.u32 %sva, %svc, $10;\n\t"
            "mapa.shared::cluster.u32 %sva, %sva, $4;\n\t"
            "@%svp st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%sva], {$14, $15}, [%svb];\n\t}\n\t"
            "mov.u32 $0, 0;\n\tmov.u32 $1, 0;",
            "=r,=r,r,r,r,r,r,r,f,f,r,r,r,r,f,f,r,r",
            [zi + (poff + 16 + z + slot * (D * 4))[:, None] + d2 * 4, zi + rank[:, None], zi + poff + z, o,
             zi + (poff + 16 + z + NSPLIT * RPC * D * 4 + slot * 8)[:, None], d2, ml, zi + ok.to(gl.int32)[:, None]],
            dtype=gl.int32, is_pure=False, pack=2)


@gluon.jit
def _sv7_merge(poff, z, v_scale, eps, gate, out_ptr, b, h, s, NSPLIT: gl.constexpr, RPC: gl.constexpr,
               D: gl.constexpr, L: gl.constexpr, G: gl.constexpr, HQ: gl.constexpr, m3: gl.constexpr):
    """This CTA's RPC merged rows (s * RPC + i): the exact log-sum-exp merge of the NSPLIT partials pushed into its
    shared memory at poff, / l, x v_scale, BF16, then RMSNorm x sigmoid(gate) ([RPC, D] in SliceLayout(0, m3)), stored
    as BF16."""
    si = gl.arange(0, NSPLIT, layout=gl.SliceLayout(1, gl.SliceLayout(2, m3)))
    ii = gl.arange(0, RPC, layout=gl.SliceLayout(0, gl.SliceLayout(2, m3)))
    dm = gl.arange(0, D, layout=gl.SliceLayout(0, gl.SliceLayout(1, m3)))
    slot = si[:, None] * RPC + ii[None, :]
    oa = _sb_cm_ld(poff + z + (slot * (D * 4))[:, :, None] + dm[None, None, :] * 4)
    mo = poff + z + NSPLIT * RPC * D * 4 + slot * 8
    ms = _sb_cm_ld(mo)
    ls = _sb_cm_ld(mo + 4)
    mx = gl.max(ms, axis=0)
    mx = gl.where(mx == -float("inf"), 0.0, mx)
    w = gl.exp2(ms - mx[None, :])
    den = gl.convert_layout(gl.sum(w * ls, axis=0), gl.SliceLayout(1, gl.SliceLayout(0, m3)))
    o = gl.sum(oa * w[:, :, None], axis=0) / den[:, None]
    o = (o * v_scale).to(gl.bfloat16).to(gl.float32)
    o = o * gl.rsqrt(gl.sum(o * o, axis=1) / D + eps)[:, None]
    o = o * (1.0 / (1.0 + gl.exp(-gate)))
    io = gl.arange(0, RPC, layout=gl.SliceLayout(1, gl.SliceLayout(0, m3)))
    do = gl.arange(0, D, layout=gl.SliceLayout(0, gl.SliceLayout(0, m3)))
    r = s * RPC + io
    gl.store(out_ptr + ((b * L + r // G).to(gl.int64) * HQ + h * G + r % G)[:, None] * D + do[None, :],
             o.to(gl.bfloat16))


@gluon.jit
def _sv7_newkv(kx, vx, c0, s0, loc0, k_cache, v_cache, h, k_scale, v_scale, eps, st, sel, L: gl.constexpr,
               NB: gl.constexpr, HKV: gl.constexpr, D: gl.constexpr, vl: gl.constexpr):
    """The block's new keys / values as `_fused_attn` makes them (k: RMSNorm, BF16, RoPE, BF16, / k_scale, E4M3;
    v: / v_scale, E4M3), from rows loaded with the queries (kx [NB, D / 2, 2], vx [NB, D] in vl; zero rows from L) and
    the RoPE rows / cache locations loaded before the PDL wait. Rows selected by `sel` are stored to their cache rows
    when `st`; returns E4M3 k and FP16 v, [NB, D] in vl."""
    ROW: gl.constexpr = HKV * D
    kinv = gl.rsqrt(gl.sum(gl.sum(kx * kx, axis=2), axis=1) / D + eps)
    kx = (kx * kinv[:, None, None]).to(gl.bfloat16).to(gl.float32)
    ke, ko = gl.split(kx)
    c = gl.convert_layout(c0, ke.type.layout)
    sn = gl.convert_layout(s0, ke.type.layout)
    kre = (ke * c - ko * sn).to(gl.bfloat16).to(gl.float32)
    kro = (ke * sn + ko * c).to(gl.bfloat16).to(gl.float32)
    k8 = gl.convert_layout((gl.reshape(gl.join(kre, kro), [NB, D]) / k_scale).to(gl.float8e4nv), vl)
    jv = gl.arange(0, NB, layout=gl.SliceLayout(1, vl))
    dv = gl.arange(0, D, layout=gl.SliceLayout(0, vl))
    jmv = ((jv < L) & sel & st)[:, None] & (dv[None, :] < D)
    v8 = (vx / v_scale).to(gl.float8e4nv)
    coff = loc0.to(gl.int64)[:, None] * ROW + h * D + dv[None, :]
    gl.store(k_cache + coff, k8, mask=jmv)
    gl.store(v_cache + coff, v8, mask=jmv)
    return k8, v8.to(gl.float16)


@gluon.jit
def _sv7_kernel(qkv_ptr, loc_ptr, cs_ptr, ks_ptr, vs_ptr, k_cache, v_cache, pt_ptr, seq_ptr, out_ptr, qkv_stride,
                pt_stride, chunk, sm_scale, eps, poff, MN,
                HQ: gl.constexpr, HKV: gl.constexpr, D: gl.constexpr, L: gl.constexpr, NSPLIT: gl.constexpr,
                NRB: gl.constexpr, BN: gl.constexpr, NT: gl.constexpr, WINDOW: gl.constexpr, FOLD: gl.constexpr,
                dry=0, P4: gl.constexpr = 0):
    """One CTA = (request b, KV head h, row block rb, split s) = pid, in a cluster of the NSPLIT splits of a row
    block. Its RB query rows (row r: token r // G, query head h * G + r % G) against the split's keys, then the
    cluster merge (RPC rows per CTA). The exchange region of the dynamic shared memory starts at byte offset poff.
    dry != 0 exits at entry (a do-nothing launch that stages the code; no launch uses it, kept because removing a
    runtime argument changes the kernel's SASS)."""
    if dry != 0:
        return
    G: gl.constexpr = HQ // HKV
    R: gl.constexpr = L * G                    # query rows per KV head: the wgmma M (64)
    RB: gl.constexpr = R // NRB                # rows of this CTA's block (the rest of the tile is zero padding)
    ROW: gl.constexpr = HKV * D                # bytes of a cache row
    NB: gl.constexpr = 16                      # the new-key tile (L keys, padded)
    HALF: gl.constexpr = D // 2
    LOG2E: gl.constexpr = 1.4426950408889634
    gl.static_assert(R == 64)
    RPC: gl.constexpr = RB // NSPLIT           # merged rows per CTA
    gl.static_assert(RB == NSPLIT * RPC)
    t1 = gl.full([1], 0, gl.int32, layout=gl.BlockedLayout([1], [32], [4], [0]))
    pid = gl.program_id(0)
    s = pid % NSPLIT
    unit = pid // NSPLIT
    rb = unit % NRB
    bh = unit // NRB
    b = bh // HKV
    h = bh % HKV
    _sb_cm_init(t1, poff, NSPLIT * RPC * (D + 2) * 4)

    s_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BN, 32])
    n_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, NB, 32])
    o_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, D, 16])
    vl: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])           # [rows, 64 B]: 16 B per thread
    f16_l: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)
    k8_l: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=8, rank=2)
    e3: gl.constexpr = gl.BlockedLayout([1, 1, 2], [2, 16, 1], [4, 1, 1], [2, 1, 0])   # [rows, D / 2, 2]
    m3: gl.constexpr = gl.BlockedLayout([NSPLIT, 1, 2], [1, 1, 32], [1, 4, 1], [2, 1, 0])  # [NSPLIT, RPC, D]
    k_s = gl.allocate_shared_memory(gl.float8e4nv, [NT, BN, D], k8_l)
    v16_s = gl.allocate_shared_memory(gl.float16, [NT, BN, D], f16_l)
    q8_s = gl.allocate_shared_memory(gl.float8e4nv, [R, D], k8_l)
    kn_s = gl.allocate_shared_memory(gl.float8e4nv, [NB, D], k8_l)
    vn_s = gl.allocate_shared_memory(gl.float16, [NB, D], f16_l)

    # Before the PDL wait (the qkv GEMM is still running): the split's K rows (cp.async), its V rows (registers ->
    # FP16), the zero padding of the query tile, the RoPE rows and the cache locations.
    seq = gl.load(seq_ptr + b)
    lo = gl.maximum(seq - WINDOW + 1, 0)
    start = lo + s * chunk
    end = gl.minimum(start + chunk, seq)
    kn = gl.arange(0, BN, layout=gl.SliceLayout(1, vl))
    cb = gl.arange(0, D, layout=gl.SliceLayout(0, vl))
    pt_row = pt_ptr + b.to(gl.int64) * pt_stride
    for t in gl.static_range(NT):
        n = start + t * BN + kn
        nm = n < end
        rows = gl.load(pt_row + n, mask=nm, other=0)
        off = rows.to(gl.int64)[:, None] * ROW + h * D + cb[None, :]
        m2 = nm[:, None] & (cb[None, :] < D)
        gcp.async_copy_global_to_shared(k_s.index(t), k_cache + off, mask=m2)
        v16_s.index(t).store(gl.load(v_cache + off, mask=m2, other=0.0).to(gl.float16))
    gcp.commit_group()
    q8_s.store(gl.zeros([R, D], gl.float8e4nv, layout=vl))  # the padding rows (from RB) stay zero
    gl.barrier()  # (before any thread writes the block's rows over them)
    k_scale = gl.load(ks_ptr)
    v_scale = gl.load(vs_ptr)
    scale = sm_scale * k_scale * LOG2E
    fr = gl.arange(0, RB, layout=gl.SliceLayout(1, gl.SliceLayout(2, e3)))
    fi = gl.arange(0, HALF, layout=gl.SliceLayout(0, gl.SliceLayout(2, e3)))
    f2 = gl.arange(0, 2, layout=gl.SliceLayout(0, gl.SliceLayout(1, e3)))
    gq = rb * RB + fr                          # the block's query rows
    pcq = cs_ptr + (seq + gq // G).to(gl.int64)[:, None] * D + fi[None, :]
    cq0 = gl.load(pcq)
    sq0 = gl.load(pcq + HALF)
    # Split s < L takes token s's new key and value (load, cache store, causal attention), so the new-key work is
    # spread over 8 splits instead of trailing on one.
    nr = gl.arange(0, NB, layout=gl.SliceLayout(1, gl.SliceLayout(2, e3)))
    nkm = (nr < L) & (nr == s)
    pck = cs_ptr + (seq + nr).to(gl.int64)[:, None] * D + fi[None, :]
    ck0 = gl.load(pck, mask=nkm[:, None] & (fi[None, :] < HALF), other=0.0)
    sk0 = gl.load(pck + HALF, mask=nkm[:, None] & (fi[None, :] < HALF), other=0.0)
    jv = gl.arange(0, NB, layout=gl.SliceLayout(1, vl))
    jvm = (jv < L) & (jv == s)
    loc0 = gl.load(loc_ptr + b * L + jv, mask=jvm, other=0)

    z = _sb_pdl(t1, False)  # the PDL wait: the qkv GEMM's output is visible from here
    qkvz = qkv_ptr + z

    # After it: the new key / value rows of token s, the block's query rows and this CTA's gate rows, in one round.
    kx0 = _sv7_ld(qkvz, ((b * L + nr).to(gl.int64) * qkv_stride + (HQ + h) * D)[:, None, None]
                  + 2 * fi[None, :, None] + f2[None, None, :], nkm[:, None, None] & (f2[None, None, :] < 2), MN, FOLD)
    vx0 = _sv7_ld(qkvz, ((b * L + jv).to(gl.int64) * qkv_stride + (HQ + HKV + h) * D)[:, None] + cb[None, :],
                  jvm[:, None] & (cb[None, :] < D), MN, FOLD)
    x = _sv7_ld(qkvz, ((b * L + gq // G).to(gl.int64) * qkv_stride + (h * G + gq % G) * D)[:, None, None]
                + 2 * fi[None, :, None] + f2[None, None, :], (fr < RB)[:, None, None] & (f2[None, None, :] < 2),
                MN, FOLD)
    gi = gl.arange(0, RPC, layout=gl.SliceLayout(1, gl.SliceLayout(0, m3)))
    gd = gl.arange(0, D, layout=gl.SliceLayout(0, gl.SliceLayout(0, m3)))
    gr = rb * RB + s * RPC + gi
    gate = _sv7_ld(qkvz, ((b * L + gr // G).to(gl.int64) * qkv_stride + (HQ + 2 * HKV) * D
                          + (h * G + gr % G) * D)[:, None] + gd[None, :], (gi < RPC)[:, None] & (gd[None, :] < D),
                   MN, FOLD)
    inv = gl.rsqrt(gl.sum(gl.sum(x * x, axis=2), axis=1) / D + eps)
    # The o projection may launch now: its weight stream then overlaps the rest of this kernel without competing
    # with the query loads (earlier or later triggers measured slower).
    _sb_pdl(t1, True)
    x = (x * inv[:, None, None]).to(gl.bfloat16).to(gl.float32)
    xe, xo = gl.split(x)
    c = gl.convert_layout(cq0, xe.type.layout)
    sn = gl.convert_layout(sq0, xe.type.layout)
    re = (xe * c - xo * sn).to(gl.bfloat16).to(gl.float32)
    ro = (xe * sn + xo * c).to(gl.bfloat16).to(gl.float32)
    q8_s.slice(0, RB).store(gl.convert_layout(gl.reshape(gl.join(re, ro), [RB, D]).to(gl.float8e4nv), vl))
    if s < L:
        kn8, vn16 = _sv7_newkv(kx0, vx0, ck0, sk0, loc0, k_cache, v_cache, h, k_scale, v_scale, eps, rb == 0, jvm, L,
                               NB, HKV, D, vl)
        kn_s.store(kn8)
        vn_s.store(vn16)

    # The cached keys of this split: S = Q K^T (E4M3), the online softmax, O = P V (FP16), FP32 accumulation.
    rr = gl.arange(0, R, layout=gl.SliceLayout(1, s_l))
    qpos = seq + (rb * RB + rr) // G
    sk = gl.arange(0, BN, layout=gl.SliceLayout(0, s_l))
    m_i = gl.full([R], -float("inf"), gl.float32, layout=gl.SliceLayout(1, s_l))
    l_i = gl.zeros([R], gl.float32, layout=gl.SliceLayout(1, s_l))
    acc = gl.zeros([R, D], gl.float32, layout=o_l)
    gcp.wait_group(0)
    fence_async_shared()  # the gathered K, the stored V / queries / new keys before any wgmma reads them
    gl.barrier()
    for t in gl.static_range(NT):
        sc = warpgroup_mma(q8_s, k_s.index(t).permute((1, 0)), gl.zeros([R, BN], gl.float32, layout=s_l),
                           use_acc=False, is_async=True)
        sc = warpgroup_mma_wait(0, deps=[sc])
        n = start + t * BN + sk
        ok = (n < end)[None, :] & (n[None, :] > qpos[:, None] - WINDOW)
        sc = gl.where(ok, sc * scale, -float("inf"))
        m_new = gl.maximum(m_i, gl.max(sc, axis=1))
        m_use = gl.where(m_new == -float("inf"), 0.0, m_new)
        p = gl.exp2(sc - m_use[:, None])
        alpha = gl.exp2(m_i - m_use)
        l_i = l_i * alpha + gl.sum(p, axis=1)
        pa = gl.convert_layout(p.to(gl.float16), gl.DotOperandLayout(operand_index=0, parent=o_l, k_width=2))
        acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, o_l))[:, None]
        acc = warpgroup_mma(pa, v16_s.index(t), acc, is_async=True)
        acc, pa = warpgroup_mma_wait(0, deps=[acc, pa])
        m_i = m_new
    if s < L:  # token s's own key, causally: visible to the block's tokens j >= s
        sn_ = warpgroup_mma(q8_s, kn_s.permute((1, 0)), gl.zeros([R, NB], gl.float32, layout=n_l), use_acc=False)
        rn = gl.arange(0, R, layout=gl.SliceLayout(1, n_l))
        jn = gl.arange(0, NB, layout=gl.SliceLayout(0, n_l))
        okn = (jn < L)[None, :] & (jn[None, :] <= ((rb * RB + rn) // G)[:, None]) & (jn == s)[None, :]
        sn_ = gl.where(okn, sn_ * scale, -float("inf"))
        mi = gl.convert_layout(m_i, gl.SliceLayout(1, n_l))
        mn = gl.maximum(mi, gl.max(sn_, axis=1))
        mn_use = gl.where(mn == -float("inf"), 0.0, mn)  # (a row with no key yet: token < s and no cached key)
        pn = gl.exp2(sn_ - mn_use[:, None])
        an = gl.exp2(mi - mn_use)
        ln = gl.convert_layout(l_i, gl.SliceLayout(1, n_l)) * an + gl.sum(pn, axis=1)
        pan = gl.convert_layout(pn.to(gl.float16), gl.DotOperandLayout(operand_index=0, parent=o_l, k_width=2))
        acc = acc * gl.convert_layout(an, gl.SliceLayout(1, o_l))[:, None]
        acc = warpgroup_mma(pan, vn_s, acc)
        m_i = gl.convert_layout(mn, gl.SliceLayout(1, s_l))
        l_i = gl.convert_layout(ln, gl.SliceLayout(1, s_l))

    # The cluster merge: push the partial rows to their owners, wait for this CTA's NSPLIT partials, merge.
    ro_ = gl.arange(0, R, layout=gl.SliceLayout(1, o_l))
    z1 = _sb_cl(t1, 1)  # every CTA of the cluster has armed its mbarrier
    _sv7_put(acc, gl.convert_layout(m_i, gl.SliceLayout(1, o_l)), gl.convert_layout(l_i, gl.SliceLayout(1, o_l)),
             ro_, s, z1, poff, RB, NSPLIT, RPC, D, o_l, P4)
    z3 = _sb_cm_wait(t1, poff)
    _sv7_merge(poff + 16, z3, v_scale, eps, gate, out_ptr, b, h, rb * NSPLIT + s, NSPLIT, RPC, D, L, G, HQ, m3)


@gluon.jit
def _sv8_kernel(qkv_ptr, loc_ptr, cs_ptr, ks_ptr, vs_ptr, k_cache, v_cache, pt_ptr, seq_ptr, out_ptr, qkv_stride,
                pt_stride, chunk, sm_scale, eps, poff, MN,
                HQ: gl.constexpr, HKV: gl.constexpr, D: gl.constexpr, L: gl.constexpr, NSPLIT: gl.constexpr,
                NRB: gl.constexpr, BN: gl.constexpr, NT: gl.constexpr, WINDOW: gl.constexpr, FOLD: gl.constexpr,
                dry=0, P4: gl.constexpr = 0):
    """_sv7_kernel in the board's load order (mk_sv8.py).
    One CTA = (request b, KV head h, row block rb, split s) = pid, in a cluster of the NSPLIT splits of a row
    block. Its RB query rows (row r: token r // G, query head h * G + r % G) against the split's keys, then the
    cluster merge (RPC rows per CTA). The exchange region of the dynamic shared memory starts at byte offset poff.
    dry != 0 exits at entry (a do-nothing launch that stages the code; no launch uses it, kept because removing a
    runtime argument changes the kernel's SASS)."""
    if dry != 0:
        return
    G: gl.constexpr = HQ // HKV
    R: gl.constexpr = L * G                    # query rows per KV head: the wgmma M (64)
    RB: gl.constexpr = R // NRB                # rows of this CTA's block (the rest of the tile is zero padding)
    ROW: gl.constexpr = HKV * D                # bytes of a cache row
    NB: gl.constexpr = 16                      # the new-key tile (L keys, padded)
    HALF: gl.constexpr = D // 2
    LOG2E: gl.constexpr = 1.4426950408889634
    gl.static_assert(R == 64)
    RPC: gl.constexpr = RB // NSPLIT           # merged rows per CTA
    gl.static_assert(RB == NSPLIT * RPC)
    t1 = gl.full([1], 0, gl.int32, layout=gl.BlockedLayout([1], [32], [4], [0]))
    pid = gl.program_id(0)
    s = pid % NSPLIT
    unit = pid // NSPLIT
    rb = unit % NRB
    bh = unit // NRB
    b = bh // HKV
    h = bh % HKV
    _sb_cm_init(t1, poff, NSPLIT * RPC * (D + 2) * 4)

    s_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BN, 32])
    n_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, NB, 32])
    o_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, D, 16])
    vl: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])           # [rows, 64 B]: 16 B per thread
    f16_l: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)
    k8_l: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=8, rank=2)
    e3: gl.constexpr = gl.BlockedLayout([1, 1, 2], [2, 16, 1], [4, 1, 1], [2, 1, 0])   # [rows, D / 2, 2]
    m3: gl.constexpr = gl.BlockedLayout([NSPLIT, 1, 2], [1, 1, 32], [1, 4, 1], [2, 1, 0])  # [NSPLIT, RPC, D]
    k_s = gl.allocate_shared_memory(gl.float8e4nv, [NT, BN, D], k8_l)
    v16_s = gl.allocate_shared_memory(gl.float16, [NT, BN, D], f16_l)
    v8_s = gl.allocate_shared_memory(gl.float8e4nv, [NT, BN, D], gl.SwizzledSharedLayout(16, 2, 4, [1, 0]))
    q8_s = gl.allocate_shared_memory(gl.float8e4nv, [R, D], k8_l)
    kn_s = gl.allocate_shared_memory(gl.float8e4nv, [NB, D], k8_l)
    vn_s = gl.allocate_shared_memory(gl.float16, [NB, D], f16_l)

    # Board order: the board's graph has no producer kernel, so the PDL wait returns at once and every load that
    # doesn't need seq_lens issues at entry (queries, the block's new key / value rows, gate rows, scales, cache
    # locations); then seq_lens -> the page-table and RoPE rows together; then the page table -> K and V by
    # cp.async. (In the layer, sv7's order keeps the K/V gather ahead of the qkv GEMM's end instead.)
    z = _sb_pdl(t1, False)
    qkvz = qkv_ptr + z
    seq = gl.load(seq_ptr + b)
    k_scale = gl.load(ks_ptr)
    v_scale = gl.load(vs_ptr)
    fr = gl.arange(0, RB, layout=gl.SliceLayout(1, gl.SliceLayout(2, e3)))
    fi = gl.arange(0, HALF, layout=gl.SliceLayout(0, gl.SliceLayout(2, e3)))
    f2 = gl.arange(0, 2, layout=gl.SliceLayout(0, gl.SliceLayout(1, e3)))
    gq = rb * RB + fr                          # the block's query rows
    nr = gl.arange(0, NB, layout=gl.SliceLayout(1, gl.SliceLayout(2, e3)))
    nkm = (nr < L) & (nr == s)
    kn = gl.arange(0, BN, layout=gl.SliceLayout(1, vl))
    cb = gl.arange(0, D, layout=gl.SliceLayout(0, vl))
    jv = gl.arange(0, NB, layout=gl.SliceLayout(1, vl))
    jvm = (jv < L) & (jv == s)
    x = _sv7_ld(qkvz, ((b * L + gq // G).to(gl.int64) * qkv_stride + (h * G + gq % G) * D)[:, None, None]
                + 2 * fi[None, :, None] + f2[None, None, :], (fr < RB)[:, None, None] & (f2[None, None, :] < 2),
                MN, FOLD)
    kx0 = _sv7_ld(qkvz, ((b * L + nr).to(gl.int64) * qkv_stride + (HQ + h) * D)[:, None, None]
                  + 2 * fi[None, :, None] + f2[None, None, :], nkm[:, None, None] & (f2[None, None, :] < 2), MN, FOLD)
    vx0 = _sv7_ld(qkvz, ((b * L + jv).to(gl.int64) * qkv_stride + (HQ + HKV + h) * D)[:, None] + cb[None, :],
                  jvm[:, None] & (cb[None, :] < D), MN, FOLD)
    gi = gl.arange(0, RPC, layout=gl.SliceLayout(1, gl.SliceLayout(0, m3)))
    gd = gl.arange(0, D, layout=gl.SliceLayout(0, gl.SliceLayout(0, m3)))
    gr = rb * RB + s * RPC + gi
    gate = _sv7_ld(qkvz, ((b * L + gr // G).to(gl.int64) * qkv_stride + (HQ + 2 * HKV) * D
                          + (h * G + gr % G) * D)[:, None] + gd[None, :], (gi < RPC)[:, None] & (gd[None, :] < D),
                   MN, FOLD)
    loc0 = gl.load(loc_ptr + b * L + jv, mask=jvm, other=0)
    lo = gl.maximum(seq - WINDOW + 1, 0)
    start = lo + s * chunk
    end = gl.minimum(start + chunk, seq)
    pt_row = pt_ptr + b.to(gl.int64) * pt_stride
    pcq = cs_ptr + (seq + gq // G).to(gl.int64)[:, None] * D + fi[None, :]
    cq0 = gl.load(pcq)
    sq0 = gl.load(pcq + HALF)
    # Split s < L takes token s's new key and value (load, cache store, causal attention), so the new-key work is
    # spread over 8 splits instead of trailing on one.
    pck = cs_ptr + (seq + nr).to(gl.int64)[:, None] * D + fi[None, :]
    ck0 = gl.load(pck, mask=nkm[:, None] & (fi[None, :] < HALF), other=0.0)
    sk0 = gl.load(pck + HALF, mask=nkm[:, None] & (fi[None, :] < HALF), other=0.0)
    for t in gl.static_range(NT):
        n = start + t * BN + kn
        nm = n < end
        rows = gl.load(pt_row + n, mask=nm, other=0)
        off = rows.to(gl.int64)[:, None] * ROW + h * D + cb[None, :]
        m2 = nm[:, None] & (cb[None, :] < D)
        gcp.async_copy_global_to_shared(k_s.index(t), k_cache + off, mask=m2)
        gcp.async_copy_global_to_shared(v8_s.index(t), v_cache + off, mask=m2)
    gcp.commit_group()
    q8_s.store(gl.zeros([R, D], gl.float8e4nv, layout=vl))  # the padding rows (from RB) stay zero
    gl.barrier()  # (before any thread writes the block's rows over them)
    scale = sm_scale * k_scale * LOG2E
    inv = gl.rsqrt(gl.sum(gl.sum(x * x, axis=2), axis=1) / D + eps)
    _sb_pdl(t1, True)
    x = (x * inv[:, None, None]).to(gl.bfloat16).to(gl.float32)
    xe, xo = gl.split(x)
    c = gl.convert_layout(cq0, xe.type.layout)
    sn = gl.convert_layout(sq0, xe.type.layout)
    re = (xe * c - xo * sn).to(gl.bfloat16).to(gl.float32)
    ro = (xe * sn + xo * c).to(gl.bfloat16).to(gl.float32)
    q8_s.slice(0, RB).store(gl.convert_layout(gl.reshape(gl.join(re, ro), [RB, D]).to(gl.float8e4nv), vl))
    if s < L:
        kn8, vn16 = _sv7_newkv(kx0, vx0, ck0, sk0, loc0, k_cache, v_cache, h, k_scale, v_scale, eps, rb == 0, jvm, L,
                               NB, HKV, D, vl)
        kn_s.store(kn8)
        vn_s.store(vn16)

    # The cached keys of this split: S = Q K^T (E4M3), the online softmax, O = P V (FP16), FP32 accumulation.
    rr = gl.arange(0, R, layout=gl.SliceLayout(1, s_l))
    qpos = seq + (rb * RB + rr) // G
    sk = gl.arange(0, BN, layout=gl.SliceLayout(0, s_l))
    m_i = gl.full([R], -float("inf"), gl.float32, layout=gl.SliceLayout(1, s_l))
    l_i = gl.zeros([R], gl.float32, layout=gl.SliceLayout(1, s_l))
    acc = gl.zeros([R, D], gl.float32, layout=o_l)
    gcp.wait_group(0)
    gl.barrier()
    for t in gl.static_range(NT):  # the landed E4M3 V tiles as FP16 (P V runs in FP16)
        v16_s.index(t).store(v8_s.index(t).load(vl).to(gl.float16))
    fence_async_shared()  # the gathered K, the stored V / queries / new keys before any wgmma reads them
    gl.barrier()
    for t in gl.static_range(NT):
        sc = warpgroup_mma(q8_s, k_s.index(t).permute((1, 0)), gl.zeros([R, BN], gl.float32, layout=s_l),
                           use_acc=False, is_async=True)
        sc = warpgroup_mma_wait(0, deps=[sc])
        n = start + t * BN + sk
        ok = (n < end)[None, :] & (n[None, :] > qpos[:, None] - WINDOW)
        sc = gl.where(ok, sc * scale, -float("inf"))
        m_new = gl.maximum(m_i, gl.max(sc, axis=1))
        m_use = gl.where(m_new == -float("inf"), 0.0, m_new)
        p = gl.exp2(sc - m_use[:, None])
        alpha = gl.exp2(m_i - m_use)
        l_i = l_i * alpha + gl.sum(p, axis=1)
        pa = gl.convert_layout(p.to(gl.float16), gl.DotOperandLayout(operand_index=0, parent=o_l, k_width=2))
        acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, o_l))[:, None]
        acc = warpgroup_mma(pa, v16_s.index(t), acc, is_async=True)
        acc, pa = warpgroup_mma_wait(0, deps=[acc, pa])
        m_i = m_new
    if s < L:  # token s's own key, causally: visible to the block's tokens j >= s
        sn_ = warpgroup_mma(q8_s, kn_s.permute((1, 0)), gl.zeros([R, NB], gl.float32, layout=n_l), use_acc=False)
        rn = gl.arange(0, R, layout=gl.SliceLayout(1, n_l))
        jn = gl.arange(0, NB, layout=gl.SliceLayout(0, n_l))
        okn = (jn < L)[None, :] & (jn[None, :] <= ((rb * RB + rn) // G)[:, None]) & (jn == s)[None, :]
        sn_ = gl.where(okn, sn_ * scale, -float("inf"))
        mi = gl.convert_layout(m_i, gl.SliceLayout(1, n_l))
        mn = gl.maximum(mi, gl.max(sn_, axis=1))
        mn_use = gl.where(mn == -float("inf"), 0.0, mn)  # (a row with no key yet: token < s and no cached key)
        pn = gl.exp2(sn_ - mn_use[:, None])
        an = gl.exp2(mi - mn_use)
        ln = gl.convert_layout(l_i, gl.SliceLayout(1, n_l)) * an + gl.sum(pn, axis=1)
        pan = gl.convert_layout(pn.to(gl.float16), gl.DotOperandLayout(operand_index=0, parent=o_l, k_width=2))
        acc = acc * gl.convert_layout(an, gl.SliceLayout(1, o_l))[:, None]
        acc = warpgroup_mma(pan, vn_s, acc)
        m_i = gl.convert_layout(mn, gl.SliceLayout(1, s_l))
        l_i = gl.convert_layout(ln, gl.SliceLayout(1, s_l))

    # The cluster merge: push the partial rows to their owners, wait for this CTA's NSPLIT partials, merge.
    ro_ = gl.arange(0, R, layout=gl.SliceLayout(1, o_l))
    z1 = _sb_cl(t1, 1)  # every CTA of the cluster has armed its mbarrier
    _sv7_put(acc, gl.convert_layout(m_i, gl.SliceLayout(1, o_l)), gl.convert_layout(l_i, gl.SliceLayout(1, o_l)),
             ro_, s, z1, poff, RB, NSPLIT, RPC, D, o_l, P4)
    z3 = _sb_cm_wait(t1, poff)
    _sv7_merge(poff + 16, z3, v_scale, eps, gate, out_ptr, b, h, rb * NSPLIT + s, NSPLIT, RPC, D, L, G, HQ, m3)


def sv7_slide_verify(data, cfg, qkv, tokens, cos_sin, fold=0):
    """Sliding-window verify attention (q_len 8) on _sv7_kernel: qkv (BF16 [B * 8, 2304], or with fold > 0 the qkv
    GEMM's FP32 split-K partials [fold, B * 8, 2304]) -> [B, 8, 1024] BF16 (normed x gated), with the block's new
    K / V rows stored to the FP8 cache. cos_sin: the RoPE table."""
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    window = cfg["window"]
    assert length == 8 and cfg["page_size"] == 1 and window and cfg["rope_theta"] and hq // hkv == 8 and d == 64
    bn = SV7_CFG["bn"]
    span = window - 1
    nsplit = max(1, min(SV7_CFG["split"], triton.cdiv(span, bn)))
    chunk = triton.cdiv(triton.cdiv(span, nsplit), bn) * bn
    nsplit = triton.cdiv(span, chunk)
    nrb = SV7_CFG["nrb"]
    rpc = (length * hq // hkv) // nrb // nsplit
    assert rpc * nsplit * nrb == length * hq // hkv, (nsplit, nrb)
    out = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=qkv.device)
    args = (qkv, data["cache_loc"], cos_sin, data["k_scale"], data["v_scale"], data["k_cache"], data["v_cache"],
            data["page_table"], data["seq_lens"], out, qkv.shape[-1] if fold else qkv.stride(0),
            data["page_table"].stride(0), chunk, cfg["sm_scale"] * cfg["qk_scale_factor"], RMS_EPS)
    kw = dict(MN=qkv.shape[1] * qkv.shape[2] if fold else 0, HQ=hq, HKV=hkv, D=d, L=length, NSPLIT=nsplit, NRB=nrb,
              BN=bn, NT=chunk // bn, WINDOW=window, FOLD=fold, num_warps=4, launch_pdl=True,
              **({"P4": 1} if SV7_P4 else {}))
    # clusters of nsplit CTAs; the exchange region: an mbarrier (16 bytes), then nsplit * rpc rows of O and (m, l)
    _sb_cm_launch(args, kw, batch * hkv * nrb, nsplit, 16 + nsplit * rpc * (d + 2) * 4,
                  kernel=_sv8_kernel if SV8 else _sv7_kernel)
    return out.view(batch, length, hq * d)


def _fused(data, cfg, qkv, tokens, cos_sin, fold=0):
    """Sliding-window attention on `_fused_attn` (kernel_fn routes here every sliding shape that sv7 and the small-
    batch decode kernel don't take): the launch shape from FUSED_CFG (by q_len class, then its small / big entries,
    then FUSED_BATCH's per-batch overrides), split-KV partials merged by the kernel's last-arriving program, or by
    `_fa_merge_kernel` at SEP_MERGE's batches. qkv may be the qkv GEMM's FP32 split-K partials (fold > 0: batch-1
    verify at a page size sv7 doesn't take)."""
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    window = cfg["window"]
    kind = "sliding" if window else "full"
    fc = FUSED_CFG[(kind, 1 if length == 1 else 8)]
    if batch <= 4 and "small" in fc:   # small batches favour more, smaller programs
        fc = {**fc, **fc["small"]}
    if batch >= fc.get("big_min_batch", 1 << 30) and "big" in fc:
        fc = {**fc, **fc["big"]}
    fc = {**fc, **FUSED_BATCH.get((kind, 1 if length == 1 else 8, batch), {})}
    group = hq // hkv
    hpb = fc.get("hpb", 2) if (length == 1 and hkv % 2 == 0) else 1
    rows = max(16, triton.next_power_of_2(hpb * length * group))
    nrb = max(1, min(fc.get("row_blocks", 1), rows // 16))
    rows = rows // nrb
    page_table = data["page_table"]
    span = (window - 1) if window else page_table.shape[1] * page   # cached keys a request can attend
    units = batch * (hkv // hpb) * nrb
    target = fc["per_sm"] * torch.cuda.get_device_properties(qkv.device).multi_processor_count
    nsplit = max(1, min(fc["max_split"], triton.cdiv(span, max(fc["block_n"], fc.get("min_chunk", 1))),
                        triton.cdiv(target, units)))
    chunk = triton.cdiv(triton.cdiv(span, nsplit), fc["block_n"]) * fc["block_n"]
    nsplit = triton.cdiv(span, chunk)
    assert nsplit <= 16, "_fused_attn merges at most 16 splits in one level"
    part_o = torch.empty((units, nsplit, rows, d), dtype=torch.float32, device=qkv.device)
    part_ml = torch.empty((units, nsplit, rows, 2), dtype=torch.float32, device=qkv.device)
    out = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=qkv.device)
    fold_kw = dict(MN=qkv.shape[1] * qkv.shape[2], FOLD=fold) if fold else {}  # qkv = the FP32 split-K partials
    sm_rs = SEP_MERGE.get((kind, 1 if length == 1 else 8, batch))  # the row-parallel merge
    att_pdl = batch == 1 or bool(fc.get("pdl"))
    if fc.get("pre"):  # the first key tile loaded before the PDL wait (2: its V half after the wait)
        fold_kw["PRE"] = fc["pre"]
    fa_args = (qkv, data["cache_loc"], cos_sin, data["k_scale"], data["v_scale"], data["k_cache"], data["v_cache"],
               page_table, data["seq_lens"], part_o, part_ml, part_o, part_ml, _counter(units * 2, qkv.device),
               out, qkv.shape[-1] if fold else qkv.stride(0), page_table.stride(0), chunk,
               cfg["sm_scale"] * cfg["qk_scale_factor"], RMS_EPS)
    fa_kw = dict(
        HQ=hq, HKV=hkv, D=d, L=length, HPB=hpb, ROWS=rows, LP=max(16, triton.next_power_of_2(length)), PAGE=page,
        BLOCK_N=fc["block_n"], NSPLIT=nsplit, NSP2=triton.next_power_of_2(nsplit), WINDOW=window,
        PREFETCH=fc.get("prefetch", False), NRB=nrb, QK8=fc.get("qk8", True),
        GPRE=fc.get("gate_pre", True) and not sm_rs, SEPM=bool(sm_rs),
        num_warps=fc["warps"], num_stages=fc["stages"],
        **(_PDL_KW if batch == 1 or fc.get("pdl") else {}), **fold_kw)  # PDL at batch 1, or by FUSED_BATCH
    _fused_attn[(batch, hkv // hpb * nrb, nsplit)](*fa_args, **fa_kw)
    if sm_rs:
        _fa_merge_kernel[(units, triton.cdiv(rows, sm_rs))](
            part_o, part_ml, qkv, data["v_scale"], out, qkv.shape[-1] if fold else qkv.stride(0), RMS_EPS,
            qkv.shape[1] * qkv.shape[2] if fold else 0, HQ=hq, HKV=hkv, D=d, L=length, HPB=hpb, ROWS=rows,
            NRB=nrb, NSPLIT=nsplit, NSP2=triton.next_power_of_2(nsplit), RS=sm_rs, FOLD=fold,
            GEARLY=not att_pdl, num_warps=4, **_PDL_KW)
    return out.view(batch, length, hq * d)


def _gemm(x, w):
    """A dense projection x @ w^T (BF16): the swap GEMM at SWAP_CFG's fixed shapes, else SGLang's dispatch."""
    cfg = SWAP_CFG.get((w.shape[0], w.shape[1], x.shape[0]))
    if cfg is not None and x.is_contiguous() and w.is_contiguous():
        return _gemm_swap(x, w, cfg)
    return _bf16_gemm_dispatch_impl(x, w, None)
"""Dense projections that dispatch by token count (_dense), the pinned cuBLASLt plans at 128 / 256 tokens, and the
cluster split-K kernel for the sliced unpooler at 2-8 tokens.

What it computes. y = x @ W^T for the layer's four projections (qkv_gate [2304, 8192], o [8192, 1024], pooler
[4096, 8192], unpooler [8192, 4096]; BF16 in and out, FP32 accumulation). _dense picks the implementation by layer
and token count T; most of them live in other parts (named in its body).

The pinned cuBLASLt plans (T = 128 / 256). cuBLAS's heuristic picks one nvjet kernel per shape; an exhaustive search
of nvjet's configurations found faster ones that give the same bits (the same in-order FP32 accumulation over K):
qkv@256 72x64 tiles with 1x1 clusters, 128 CTAs (16.2 vs 17.9 µs); the pooler at 256 on 88 CTAs, which leaves 44 SMs
to the side-stream router; o / unpooler at 256 and the unpooler at 128 with other cluster shapes and custom options
(1.7-2.8% each). qkv@128 runs split-free (40x64 tiles, 116 CTAs: 14.1 vs 15.0 µs and no splitKreduce launch); its
reference is an in-order FP32 GEMM, not the default call, which splits K in two. prepare() rebuilds each plan from
its configuration attributes and keeps it only if the rebuilt 64-byte algorithm equals the recorded one,
cublasLtMatmulAlgoCheck accepts it, and a fixed self-test input reproduces its reference bit for bit; otherwise that
shape keeps the default call (_LT_STATUS says why). In the layer: the five bit-equal entries +0.2% of score, the
split-free qkv@128 +0.1% (two router seeds each).

The cluster split-K kernel (_b3cl_gemm): the unpooler's 1024-row slice at 2-8 tokens (nearby cases), K split over a
4-CTA cluster whose partial tiles meet in rank 0's shared memory through DSMEM (no FP32 round trip through global
memory, no reduce launch).

Uses: _gemm (attention part), g12_proj / g12w / g12mt (12-bit parts), _pre_sk (bubble part), the G12_* / UPRE /
G12W_* knobs, state["dense"] / state["g12"] (prepare). prepare() calls _lt_prepare.
Invariants: SM90; BF16 activations and weights, FP32 accumulation; every plan bit-equal to its reference; plans are
chosen by shape only, never by data.
"""
import ctypes as _lt_ct
import glob as _lt_glob
import os as _lt_os

from triton.tools.tensor_descriptor import TensorDescriptor as _B3CL_TD


# ---- pinned cuBLASLt plans at 128 / 256 tokens ----
LT_ENUMS = {'CUBLAS_COMPUTE_32F': 68, 'CUDA_R_32F': 0, 'CUDA_R_16BF': 14, 'CUBLAS_OP_N': 0, 'CUBLAS_OP_T': 1, 'CUBLASLT_MATMUL_DESC_TRANSA': 3, 'CUBLASLT_MATMUL_DESC_TRANSB': 4, 'CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES': 1, 'CUBLASLT_ALGO_CAP_SPLITK_SUPPORT': 0, 'CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK': 1, 'CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT': 2, 'CUBLASLT_ALGO_CAP_TILE_IDS': 6, 'CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX': 7, 'CUBLASLT_ALGO_CAP_STAGES_IDS': 13, 'CUBLASLT_ALGO_CONFIG_ID': 0, 'CUBLASLT_ALGO_CONFIG_TILE_ID': 1, 'CUBLASLT_ALGO_CONFIG_SPLITK_NUM': 2, 'CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME': 3, 'CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING': 4, 'CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION': 5, 'CUBLASLT_ALGO_CONFIG_STAGES_ID': 6, 'CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID': 7, 'CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID': 8, 'CUBLASLT_REDUCTION_SCHEME_NONE': 0, 'CUBLASLT_REDUCTION_SCHEME_INPLACE': 1, 'CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE': 2, 'CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE': 4}
LT_TABLE = {('pooler', 128): {'id': 66, 'tile': 27, 'stages': 35, 'splitk': 1, 'red': 2, 'swz': 0, 'custom': 2, 'inner': 0, 'cluster': 6, 'ws': 0, 'raw': [115964117058, 4294967331, 2, 1688849860263938, 558779540176897, 60129542158, 292058693646, 0]}, ('pooler', 256): {'id': 66, 'tile': 28, 'stages': 35, 'splitk': 1, 'red': 0, 'swz': 0, 'custom': 4, 'inner': 0, 'cluster': 6, 'ws': 0, 'raw': [120259084354, 4294967331, 0, 1688849860263940, 558779540176897, 60129542158, 292058693646, 0]},
            ('qkv_gate', 256): {'id': 66, 'tile': 124, 'stages': 35, 'splitk': 1, 'red': 0, 'swz': 0, 'custom': 0, 'inner': 0, 'cluster': 2, 'ws': 0, 'raw': [532575944770, 4294967331, 0, 562949953421312, 558779540176897, 60129542158, 292058693646, 0]},
            ('o', 256): {'id': 66, 'tile': 20, 'stages': 35, 'splitk': 1, 'red': 0, 'swz': 0, 'custom': 6, 'inner': 0, 'cluster': 2, 'ws': 0, 'raw': [85899345986, 4294967331, 0, 562949953421318, 558779540176897, 60129542158, 292058693646, 0]},
            ('unpooler', 256): {'id': 66, 'tile': 20, 'stages': 35, 'splitk': 1, 'red': 0, 'swz': 0, 'custom': 4, 'inner': 0, 'cluster': 2, 'ws': 0, 'raw': [85899345986, 4294967331, 0, 562949953421316, 558779540176897, 60129542158, 292058693646, 0]},
            ('unpooler', 128): {'id': 66, 'tile': 18, 'stages': 35, 'splitk': 1, 'red': 0, 'swz': 0, 'custom': 4, 'inner': 0, 'cluster': 2, 'ws': 0, 'raw': [77309411394, 4294967331, 0, 562949953421316, 558779540176897, 60129542158, 292058693646, 0]},
            ('qkv_gate', 128): {'id': 66, 'tile': 80, 'stages': 35, 'splitk': 1, 'red': 0, 'swz': 0, 'custom': 2, 'inner': 0, 'cluster': 5, 'ws': 0, 'raw': [343597383746, 4294967331, 0, 1407374883553282, 558779540176897, 60129542158, 292058693646, 0], 'ref': 'inorder'}}
# Every entry is bit-equal to the default call (no split-K where the default has none, the same in-order
# K blocks; prepare's self-test). ('pooler', 256): 96x128 tiles, 2x2 clusters, coopA (88 CTAs: the router keeps 44 SMs);
# ('qkv_gate', 256): 72x64 tiles, 1x1 (128 CTAs instead of 96); o / unpooler at 256 and the unpooler at 128: the
# default tile with 1x1 clusters and another custom option. Found by an exhaustive search of
# nvjet's configurations (tile x stages x custom option x cluster shape), each checked bit-equal and timed.
# ('qkv_gate', 128) "ref": "inorder": 40x64 tiles, 1x2 clusters, 116 CTAs, no split-K, where the default call is nvjet
# split-K 2 + a splitKreduce launch: K summed in order in FP32 (not the default's two halves), so its self-test compares
# against an in-order FP32 GEMM (_lt_inorder) instead of the default call.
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


# ---- cluster DSMEM split-K for the sliced unpooler (the muse_bf16_proj cluster kernel, with an output row stride) ----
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
"""Lossless 12-bit projection weights decoded straight into wgmma operands: the unpooler at 32 tokens (decode batch
32, sliding and full layers: scored [4] / [5]).

Computes y = x W^T for x BF16 [m <= 32, K] and W BF16 [N, K] held in 12 bits per weight; BF16 out, bit-identical to
the BF16 swap GEMM it replaces (_gemm_swap_kernel).

Format (g12w_prepare). Per row, emax is the largest exponent of its normal weights. A normal weight with exponent in
[emax - 15, emax] is a code: sign, a 4-bit exponent offset o and the 7-bit mantissa. Zeros, denormals and weights
below the window are escapes (about 5e-5 of the weights, at most 7 per 4-chunk stage), stored as exact values. The
decoder rebuilds w' = w * 2^(127 - emax), whose exponent field is 112 + o:
- one lo byte per weight: (o & 1) << 7 | mantissa, the BF16 low byte of w';
- one hi word H per 8 weights, in wgmma A-fragment order. (H & 0x87878787) | 0x38383838 gives the BF16 high bytes
  of weights 0..3, and the same of rotl(H, 4) those of weights 4..7. With 4 PRMTs that is 7 ALU ops per 8 weights
  (_DEC_ASM).
Escapes are patched into the decoded registers. The epilogue multiplies each FP32 row by 2^(emax - 127). Every
product is exact in FP32 and every partial sum is the BF16 kernel's times one power of two; the wgmma sequence is
the same (m64, K ascending, 64-row tiles), so the output is bit-identical. Rows are dealt to the 64-row tiles in
16-row groups by escape count (snake order), so every CTA patches about the same number; each row is stored at its
own output column (rowmap). prepare() checks the round trip of every weight.

Kernel (_g12wr_kernel, warp-specialized, one 64-row tile per CTA, 128 CTAs at N = 8192):
- an R producer warp TMAs 4-chunk record groups (24 KB) into a 3-stage ring, before the PDL wait (the weights are
  constants);
- an X producer warp waits for the producer grid and TMAs the activations [32, 64] per chunk into a 4-stage ring;
- two worker warpgroups take alternate stages. Each loads its stage's planes, releases ring R, decodes the 4 chunks
  straight into wgmma A-operand registers (decoded weights never touch shared memory), patches the stage's escapes,
  takes the FP32 accumulator from the other worker through 8 KB of shared memory, runs the stage's wgmmas
  (register A, ring X as B) and hands the accumulator on. That is one in-order chain. A worker never decodes while
  its own wgmmas are in flight. The 32 tokens run as two interleaved n16 chains (each element's sequence is
  unchanged).

Why it is fast: 25% fewer weight bytes (50.6 vs 67.1 MB for the unpooler), and ~96 KB of shared-memory traffic per
stage against ~144 KB when decoded tiles go through shared memory (that variant hits the shared-memory bandwidth
wall). Measured: 14.7 vs 16.8 us standalone (cold L2); in the layer [4] +1.0-1.2%, [5] +0.2-0.8%, score +0.12%.

Invariants: SM90 (wgmma, TMA, warp specialization); m <= 32; N, K multiples of 64; K / 64 <= 128; lossless and
bit-identical. Weights the format can't hold (a scaled value leaving the normal range, or more than 7 escapes in a
stage) give g12w_prepare() -> None, and the unpooler stays on the BF16 kernel.

Provenance: the fp8-verify-attn session's g12w core (experiments/g12w/g12w.py); its integration into the layer by
the bubbles session.
Uses from earlier parts: gl, hmbar, htma, fence_async_shared, warpgroup_mma, warpgroup_mma_wait, _GTD (header).
Used by: _dense (the unpooler at G12W_UNPOOL_T tokens), prepare() (g12w_prepare, one warm-up launch).
"""
from triton.experimental.gluon.language.nvidia.hopper import warpgroup_mma_init  # noqa: E402

G12W_NR, G12W_NX = 3, 4  # stages of the record ring and of the activation ring
G12W_WREGS, G12W_PREGS = 168, 40  # registers per thread: the worker warpgroups, the producer warps

_E_STAGE = 8  # escape words per stage: the count, then up to 7 entries
_RAW_TMA = gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=8, rank=2)  # [24 KD, 256] u8, row-major
_ESC_TMA = gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=32, rank=2)  # [stages, 8] i32, row-major
_X_TMA = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)  # [32, 64] bf16
_E3_SL = gl.constexpr(gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=32, rank=2))  # escapes [stages, 1, 8]
# A stage's 8 escape words, all in every thread's registers (broadcast over lanes and warps: in-thread reductions)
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


# ---- prepare ----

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


# Register-A order of a chunk (64 rows r, 32 weight pairs p): element (r, p) at offset r3 + 2 p2 + 4 p3 + 8 p4 + 16 p0
# + 32 p1 + 64 r0 + 128 r1 + 256 r2 + 512 r4 + 1024 r5 (_TP_SL), so each thread's 16 pairs (_TP) are contiguous and
# every 4 consecutive ones are one wgmma k16 A fragment (a0..a3: rows r, r + 8, K k, k + 8 of the pair).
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


# ---- kernel ----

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


# The worker's layouts: a chunk's planes in registers (_TP: each thread's 16 pairs contiguous, in A-fragment order)
# and in shared memory (_TP_SL); the accumulator relay for the two n16 chains (each thread's 8 FP32 contiguous).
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
"""The pooler (hidden 8192 -> 4096) at 8, 16 and 32 tokens with POOL_NORM's epilogue fused: each token's sum of squares
over the pooler's output is added into state["pe_ssq"] (cleared by the post-expert combine), and the output times the
pre-expert norm weight is stored in BF16. With kp (E5_GATHER: the engine gathers W13 rows from the pooler's output),
the columns are stored in the engine's k' order, so no pack kernel runs.

Dispatch (_pooler_pe):
- 8 and 16 tokens: g12mt (lossless 12-bit weights, mma.sync; g12mt.py);
- 32 tokens: _pool_tma, below;
- a weight the 12-bit encoder refused: the BF16 swap GEMM with the same epilogue (_gemm_swap_kernel's EPI).
The router (hi/lo, on the side stream) runs beside the pooler, so the pooler keeps 64 CTAs: a wider one takes the
router's SMs and the pair gets slower.

_pool_tma: the unsplit swap GEMM (one 64-row tile per CTA, K ascending, FP32 accumulation) fed by TMA from a
tile-major copy of the weight (an exact repack, _pool_tiled), so every TMA box is one contiguous [64, 256] block. The
gain is DRAM locality, not CTA count. The norm weight loads before the PDL wait. Standalone 19.4 vs 20.3 us (21.9 vs
22.9 beside the router); in the layer [4] +0.9-1.1%.

Invariants: SM90 (TMA descriptors); m <= 32; exact (BF16 output of an FP32 K-ordered sum).
Uses from earlier parts: _TTD, _SWAP_TMA_W, _PDL_KW (header / dense_swap), SWAP_CFG, _gemm_swap_kernel (dense_swap),
g12mt (g12mt.py, resolved at call time), POOL_NORM_CFG (config).
Used by: kernel_fn (the pooler at POOL_NORM_M token counts), prepare() (_pool_tiled, POOL_TILED_PREP).
"""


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
"""Layer boundaries: SGLang's fused post-norm + gated residual + pre-norm, on the H200's fastest kernel per token count.

What it computes. At both boundaries of the layer (after attention, after the FFN), for every token row:
    new_stream = alpha * stream + beta * post_norm(branch)        (FP32 residual stream)
    output     = pre_norm(new_stream)                              (BF16, the next sublayer's input)
and, with a router dtype, the router's input too. The arithmetic is SGLang's MuseSparkNormResidual (the `op` the
layer holds, built in prepare()); this part only chooses the kernel for (boundary, token count):
- 1, 8, 16, 32 tokens: SGLang's 16-CTA cluster kernel, one row split over the cluster with the RMS partial sums
  exchanged through distributed shared memory. SGLang selects it only at capability >= 10; on the H200 it beats the
  one-CTA-per-row kernel at these token counts (1.05x on the one-token shapes). cuda/bnd_pf.cu is that kernel with
  the residual-stream, gate and weight loads issued before the PDL wait: the o-projection and the unpooler let their
  dependents launch early, so those DRAM loads overlap the GEMM's tail.
- 256 tokens, attention boundary: cuda/bnd_rows.cu, SGLang's one-CTA-per-row kernel with two rows per CTA and the
  residual gates and norm weights bulk-copied into shared memory once per CTA. Its second pass is L2-bound, and half
  of that traffic was the 64 KB of gates re-read for every row: -0.6 to -0.9 µs, +0.3-0.4% at [10] / [11].
- every other token count: the module's own call.
Both kernels keep SGLang's thread map and reduction tree for each row, so every output is bit-identical to SGLang's.

Uses: HIDDEN (header). prepare() calls bnd_pf_warmup() and bnd_rows_warmup(state) before any graph capture, with the
modules in state["attn_boundary"] / state["ffn_boundary"]; kernel_fn calls _boundary(op, which, stream, branch[,
router_dtype]).
Invariants: SM90; BF16 branch rows, FP32 residual stream, contiguous; the module's JIT path (op.jit_selected()).
License: cuda/bnd_pf.cu and cuda/bnd_rows.cu are modified copies of SGLang's muse_spark_v12/norm_residual.cuh
(Apache License 2.0, the SGLang authors).
"""
from sglang.kernels.ops.muse_spark_v12 import norm_residual as _sgl_norm_residual


_BND_PF_SRC = r"""// Derived from SGLang's muse_spark_v12/norm_residual.cuh (Apache License 2.0, the SGLang authors), as installed in the
// judge container: its multi-CTA (cluster) boundary kernel, which loads its producer-independent inputs (the residual
// stream, the gates, the norm weights) before the PDL wait, so those DRAM loads overlap the producer GEMM's tail.
// Every sum keeps SGLang's order, so the outputs are bit-identical. Names carry a PF suffix so the module builds beside
// SGLang's own.
/**
 * \brief Fused post-norm + gated residual + pre-norm for the MuseSpark v1.2 layer boundary.
 *
 * branch: [M, H] bf16, the sublayer output.
 * stream: [M, H] fp32, the residual stream.
 * output: [M, H] bf16, pre-norm of the new stream (next sublayer input).
 * new_stream: [M, H] fp32, gate_a * stream + gate_b * post_norm(branch).
 * router_out: [M, H] fp32, fp32 copy of output; null when unused.
 * post_weight / pre_weight: [H] bf16, null when absent.
 * alpha / beta: [H] or [1] fp32 residual gates, null when ungated.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/cta.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cooperative_groups.h>
#include <cstdint>

namespace sglang {

struct NormResidualParams {
  const void* __restrict__ branch;
  const void* __restrict__ stream;
  void* __restrict__ output;
  void* __restrict__ new_stream;
  void* __restrict__ router_out;
  const void* __restrict__ post_weight;
  const void* __restrict__ pre_weight;
  const void* __restrict__ alpha;
  const void* __restrict__ beta;
  float post_eps;
  float pre_eps;
  int num_rows;
  bool gate_channel_wise;
  bool has_pre_weight;
  bool pre_norm_bf16;
};

namespace device::norm_residual {

// 16B per vectorized bf16 access; the fp32 tensors are covered by 256-bit
// accesses over the same element range (two 128-bit halves pre-Blackwell) so
// both dtypes share one thread map. All row data lives in registers as
// fp32x2_t pairs, so conversions and the bf16 round-trip use the paired
// cvt forms instead of per-element scalars.
inline constexpr int kVec = 8;
inline constexpr int kFVec = kMaxVecBytes >= 32 ? kVec : kVec / 2;
inline constexpr int kFParts = kVec / kFVec;
inline constexpr int kPairs = kVec / 2;
inline constexpr int kFPairs = kFVec / 2;

// Triton's `.to(tl.bfloat16).to(tl.float32)` round-trip; load-bearing for parity.
SGL_DEVICE fp32x2_t round_bf16(fp32x2_t v) {
  return cast<fp32x2_t>(cast<bf16x2_t>(v));
}

}  // namespace device::norm_residual

// Each row is partitioned over the cluster's CTAs, which exchange their FP32 partial sums through DSMEM.

namespace device::norm_residual_cluster {

template <int kClusterSize, int kNumWarps>
struct ReductionStorage4 {
  float warp_sums[4][kNumWarps];
  alignas(16) float partials[kClusterSize][4];
  alignas(8) uint64_t barrier;
};

}  // namespace device::norm_residual_cluster

namespace device::ptx {

SGL_DEVICE void publish_cluster_barriers() {
  asm volatile("fence.mbarrier_init.release.cluster;" : :);
}

SGL_DEVICE void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" : : : "memory");
}

SGL_DEVICE void cluster_wait() {
  asm volatile("barrier.cluster.wait.aligned;" : : : "memory");
}

SGL_DEVICE void mbar_wait_parity_acquire_cluster(uint64_t* barrier) {
  const uint32_t address = to_shared(barrier);
  uint32_t ready = 0;
  while (!ready) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 "
        "p, [%1], 0;\n\t"
        "selp.b32 %0, 1, 0, p;\n\t"
        "}"
        : "=r"(ready)
        : "r"(address)
        : "memory");
  }
}

SGL_DEVICE void st_async_remote4(
    float* destination, float value0, float value1, float value2, float value3, uint64_t* barrier, int peer) {
  uint32_t remote_destination;
  uint32_t remote_barrier;
  const uint32_t destination_address = to_shared(destination);
  const uint32_t barrier_address = to_shared(barrier);
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote_destination) : "r"(destination_address), "r"(peer));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote_barrier) : "r"(barrier_address), "r"(peer));
  asm volatile(
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 "
      "[%0], {%1, %2, %3, %4}, [%5];"
      :
      : "r"(remote_destination), "f"(value0), "f"(value1), "f"(value2), "f"(value3), "r"(remote_barrier)
      : "memory");
}

}  // namespace device::ptx

namespace device::norm_residual_cluster {

template <int kClusterSize, int kNumWarps>
SGL_DEVICE void local_reduce(
    float& value0, float& value1, float& value2, float& value3, ReductionStorage4<kClusterSize, kNumWarps>& storage) {
  using namespace device;

  const int lane = threadIdx.x % kWarpThreads;
  const int warp_index = threadIdx.x / kWarpThreads;
  value0 = warp::reduce_sum(value0);
  value1 = warp::reduce_sum(value1);
  value2 = warp::reduce_sum(value2);
  value3 = warp::reduce_sum(value3);
  if (lane == 0) {
    storage.warp_sums[0][warp_index] = value0;
    storage.warp_sums[1][warp_index] = value1;
    storage.warp_sums[2][warp_index] = value2;
    storage.warp_sums[3][warp_index] = value3;
  }
  // Reduce four moments together so they share one CTA barrier. Calling the
  // generic scalar cta::reduce_sum helper four times would require four.
  __syncthreads();

  value0 = warp::reduce_sum(lane < kNumWarps ? storage.warp_sums[0][lane] : 0.0f);
  value1 = warp::reduce_sum(lane < kNumWarps ? storage.warp_sums[1][lane] : 0.0f);
  value2 = warp::reduce_sum(lane < kNumWarps ? storage.warp_sums[2][lane] : 0.0f);
  value3 = warp::reduce_sum(lane < kNumWarps ? storage.warp_sums[3][lane] : 0.0f);
}

template <int kClusterSize, int kNumWarps>
SGL_DEVICE void dsmem_reduce(
    float& value0,
    float& value1,
    float& value2,
    float& value3,
    ReductionStorage4<kClusterSize, kNumWarps>& storage,
    int cluster_rank) {
  if (threadIdx.x < kClusterSize && threadIdx.x != cluster_rank) {
    ptx::st_async_remote4(
        &storage.partials[cluster_rank][0], value0, value1, value2, value3, &storage.barrier, threadIdx.x);
  }

  ptx::mbar_wait_parity_acquire_cluster(&storage.barrier);
  const int slot = threadIdx.x & (kClusterSize - 1);
  float total0 = 0.0f;
  float total1 = 0.0f;
  float total2 = 0.0f;
  float total3 = 0.0f;
  if (slot != cluster_rank) {
    const auto remote = reinterpret_cast<const float4*>(storage.partials)[slot];
    total0 = remote.x;
    total1 = remote.y;
    total2 = remote.z;
    total3 = remote.w;
  }
  total0 = warp::reduce_sum<kClusterSize>(total0);
  total1 = warp::reduce_sum<kClusterSize>(total1);
  total2 = warp::reduce_sum<kClusterSize>(total2);
  total3 = warp::reduce_sum<kClusterSize>(total3);
  value0 += total0;
  value1 += total1;
  value2 += total2;
  value3 += total3;
}

}  // namespace device::norm_residual_cluster

// Multiple CTAs per row exchange partial RMS statistics through DSM.
template <
    int64_t kHidden,
    int kNumThreads,
    int kClusterSize,
    bool kUsePDL,
    bool kPrefetchWeights,
    bool kPostNormIsInputScale,
    bool kHasRouter,
    bool kPostWeight,
    bool kGate>
__global__ void __launch_bounds__(kNumThreads)
    muse_spark_norm_residual_cluster_pf(const __grid_constant__ NormResidualParams params) {
  using namespace device;
  using namespace device::norm_residual;
  using namespace device::norm_residual_cluster;

  constexpr int kTotalThreads = kNumThreads * kClusterSize;
  constexpr int kPacks = kHidden / (kTotalThreads * kVec);
  constexpr int kNumWarps = kNumThreads / kWarpThreads;
  constexpr int kPreSlots = kPrefetchWeights ? kPacks : 1;
  constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);
  static_assert(kClusterSize == 2 || kClusterSize == 4 || kClusterSize == 8 || kClusterSize == 16);
  static_assert(kHidden % (kTotalThreads * kVec) == 0);

  using BF16Vec = AlignedVector<bf16x2_t, kPairs>;
  using F32Vec = AlignedVector<fp32x2_t, kFPairs>;

  const int cluster_rank = cooperative_groups::this_cluster().block_rank();
  const int row = static_cast<int>(blockIdx.x) / kClusterSize;
  const int64_t base = static_cast<int64_t>(row) * kHidden;
  const auto branch = static_cast<const bf16_t*>(params.branch) + base;
  const auto stream = static_cast<const fp32_t*>(params.stream) + base;
  const auto out = static_cast<bf16_t*>(params.output) + base;
  const auto new_stream = static_cast<fp32_t*>(params.new_stream) + base;
  const auto router = static_cast<fp32_t*>(params.router_out) + (kHasRouter ? base : 0);
  const auto post_weight = static_cast<const bf16_t*>(params.post_weight);
  const auto pre_weight = static_cast<const bf16_t*>(params.pre_weight);
  const auto alpha_ptr = static_cast<const fp32_t*>(params.alpha);
  const auto beta_ptr = static_cast<const fp32_t*>(params.beta);
  const bool channel_wise = kGate && params.gate_channel_wise;
  const bool has_pre_weight = params.has_pre_weight;

  __shared__ ReductionStorage4<kClusterSize, kNumWarps> reduction;
  if (threadIdx.x == 0) {
    ptx::mbar_init(&reduction.barrier, 1);
    ptx::mbar_arrive_expect_tx(&reduction.barrier, (kClusterSize - 1) * sizeof(float4));
    ptx::publish_cluster_barriers();
  }
  ptx::cluster_arrive_relaxed();

  fp32x2_t values[kPacks][kPairs];
  fp32x2_t post_w[kPostWeight ? kPacks : 1][kPairs];
  fp32x2_t residual_terms[kPacks][kPairs];
  fp32x2_t beta_values[kPacks][kPairs];
  BF16Vec pre_w_pf[kPreSlots];

  // The stream, the residual gates and the norm weights don't depend on the producer (the GEMM before this
  // kernel): load them, and form the residual terms and their sum of squares, before the PDL wait.
  // Every sum keeps its order (one fma chain per moment, in pack / pair order), so the results are bit-identical.
  float residual_sum = 0.0f;
  fp32x2_t gate_a = {1.0f, 1.0f};
  fp32x2_t gate_b = {1.0f, 1.0f};
  if constexpr (kGate) {
    if (!channel_wise) {
      gate_a.x = gate_a.y = *alpha_ptr;
      gate_b.x = gate_b.y = *beta_ptr;
    }
  }
#pragma unroll
  for (int pack = 0; pack < kPacks; ++pack) {
    const int index = cluster_rank * kNumThreads + threadIdx.x + pack * kTotalThreads;
    F32Vec stream_values[kFParts];
    F32Vec alpha_values[kFParts];
    F32Vec beta_vector[kFParts];
    if constexpr (kPostWeight) {
      BF16Vec post_weights;
      post_weights.load(post_weight, index);
#pragma unroll
      for (int pair = 0; pair < kPairs; ++pair)
        post_w[pack][pair] = cast<fp32x2_t>(post_weights[pair]);
    }
    if constexpr (kPrefetchWeights) {
      if (has_pre_weight) pre_w_pf[pack].load(pre_weight, index);
    }
#pragma unroll
    for (int part = 0; part < kFParts; ++part) {
      const int float_index = index * kFParts + part;
      stream_values[part].load(stream, float_index);
      if constexpr (kGate) {
        if (channel_wise) {
          alpha_values[part].load(alpha_ptr, float_index);
          beta_vector[part].load(beta_ptr, float_index);
        }
      }
    }
#pragma unroll
    for (int pair = 0; pair < kPairs; ++pair) {
      const int part = pair / kFPairs;
      const int lane = pair % kFPairs;
      const auto stream_value = stream_values[part][lane];
      auto alpha_value = gate_a;
      auto beta_value = gate_b;
      if constexpr (kGate) {
        if (channel_wise) {
          alpha_value = alpha_values[part][lane];
          beta_value = beta_vector[part][lane];
        }
      }
      const fp32x2_t residual = {
          alpha_value.x * stream_value.x,
          alpha_value.y * stream_value.y,
      };
      residual_terms[pack][pair] = residual;
      beta_values[pack][pair] = beta_value;
      residual_sum = fmaf(residual.x, residual.x, residual_sum);
      residual_sum = fmaf(residual.y, residual.y, residual_sum);
    }
  }

  PDLWaitPrimary<kUsePDL>();

  float branch_sum = 0.0f;
  float cross_sum = 0.0f;
  float scaled_branch_sum = 0.0f;
#pragma unroll
  for (int pack = 0; pack < kPacks; ++pack) {
    const int index = cluster_rank * kNumThreads + threadIdx.x + pack * kTotalThreads;
    BF16Vec branch_values;
    branch_values.load(branch, index);
#pragma unroll
    for (int pair = 0; pair < kPairs; ++pair) {
      auto value = cast<fp32x2_t>(branch_values[pair]);
      if constexpr (kPostWeight) {
        if constexpr (kPostNormIsInputScale) {
          const auto weight = post_w[pack][pair];
          value.x *= weight.x;
          value.y *= weight.y;
          value = round_bf16(value);
        }
      }
      auto moment_value = value;
      if constexpr (!kPostNormIsInputScale && kPostWeight) {
        const auto weight = post_w[pack][pair];
        moment_value.x *= weight.x;
        moment_value.y *= weight.y;
      }
      const auto residual = residual_terms[pack][pair];
      const auto beta_value = beta_values[pack][pair];
      const fp32x2_t scaled_branch = {
          beta_value.x * moment_value.x,
          beta_value.y * moment_value.y,
      };
      values[pack][pair] = value;
      branch_sum = fmaf(value.x, value.x, branch_sum);
      branch_sum = fmaf(value.y, value.y, branch_sum);
      cross_sum = fmaf(residual.x, scaled_branch.x, cross_sum);
      cross_sum = fmaf(residual.y, scaled_branch.y, cross_sum);
      scaled_branch_sum = fmaf(scaled_branch.x, scaled_branch.x, scaled_branch_sum);
      scaled_branch_sum = fmaf(scaled_branch.y, scaled_branch.y, scaled_branch_sum);
    }
  }
  // ---- PDL: Trigger next kernel here to increase overlap
  PDLTriggerSecondary<kUsePDL>();

  local_reduce(branch_sum, residual_sum, cross_sum, scaled_branch_sum, reduction);
  ptx::cluster_wait();
  dsmem_reduce(branch_sum, residual_sum, cross_sum, scaled_branch_sum, reduction, cluster_rank);
  const float post_rstd = math::rsqrt(branch_sum * kInvHidden + params.post_eps);
  const float pre_sum = fmaf(post_rstd, fmaf(post_rstd, scaled_branch_sum, 2.0f * cross_sum), residual_sum);
  const float pre_rstd = math::rsqrt(fmaxf(pre_sum, 0.0f) * kInvHidden + params.pre_eps);

#pragma unroll
  for (int pack = 0; pack < kPacks; ++pack) {
    const int index = cluster_rank * kNumThreads + threadIdx.x + pack * kTotalThreads;
    BF16Vec output_values;
    BF16Vec weight_v;
    F32Vec new_stream_values[kFParts];
    F32Vec router_values[kFParts];
    if (has_pre_weight) {
      if constexpr (kPrefetchWeights)
        weight_v = pre_w_pf[pack];
      else
        weight_v.load(pre_weight, index);
    }
#pragma unroll
    for (int pair = 0; pair < kPairs; ++pair) {
      const int part = pair / kFPairs;
      const int lane = pair % kFPairs;
      auto normed = values[pack][pair];
      normed.x *= post_rstd;
      normed.y *= post_rstd;
      if constexpr (!kPostNormIsInputScale && kPostWeight) {
        const auto weight = post_w[pack][pair];
        normed.x *= weight.x;
        normed.y *= weight.y;
      }
      normed = round_bf16(normed);
      const auto beta_value = beta_values[pack][pair];
      const auto residual = residual_terms[pack][pair];
      const fp32x2_t updated = {
          fmaf(beta_value.x, normed.x, residual.x),
          fmaf(beta_value.y, normed.y, residual.y),
      };
      new_stream_values[part][lane] = updated;
      fp32x2_t normalized = {updated.x * pre_rstd, updated.y * pre_rstd};
      if (has_pre_weight) {
        const auto weight = cast<fp32x2_t>(weight_v[pair]);
        normalized.x *= weight.x;
        normalized.y *= weight.y;
      }
      output_values[pair] = cast<bf16x2_t>(normalized);
      if constexpr (kHasRouter) router_values[part][lane] = normalized;
    }
    output_values.store(out, index);
#pragma unroll
    for (int part = 0; part < kFParts; ++part) {
      const int float_index = index * kFParts + part;
      new_stream_values[part].store(new_stream, float_index);
      if constexpr (kHasRouter) router_values[part].store(router, float_index);
    }
  }
}

template <
    int64_t kHidden,
    int kNumThreads,
    bool kUsePDL,
    bool kPrefetchWeights,
    int kClusterSize,
    bool kPostNormIsInputScale,
    bool kHasRouter>
// The host launcher, named apart from the original build's (MuseSparkNormResidualPF) so that its function-local
// statics (process-wide for a template) don't alias the original's when both builds share a process; the kernels keep
// their names.
struct BndPfLaunch {
  static_assert(kClusterSize == 2 || kClusterSize == 4 || kClusterSize == 8 || kClusterSize == 16);

  static void
  run(const tvm::ffi::TensorView branch,
      const tvm::ffi::TensorView stream,
      const tvm::ffi::TensorView output,
      const tvm::ffi::TensorView new_stream,
      const tvm::ffi::Optional<tvm::ffi::TensorView> router_out,
      const tvm::ffi::Optional<tvm::ffi::TensorView> post_weight,
      const tvm::ffi::Optional<tvm::ffi::TensorView> pre_weight,
      const tvm::ffi::Optional<tvm::ffi::TensorView> alpha,
      const tvm::ffi::Optional<tvm::ffi::TensorView> beta,
      double post_eps,
      double pre_eps,
      bool pre_norm_bf16) {
    using namespace host;

    auto M = SymbolicSize{"num_tokens"};
    auto H = SymbolicSize{"hidden_size"};
    auto G = SymbolicSize{"gate_dim"};
    auto device_ = SymbolicDevice{};
    H.set_value(kHidden);
    device_.set_options<kDLCUDA>();

    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).verify(branch);
    TensorMatcher({M, H}).with_dtype<fp32_t>().with_device(device_).verify(stream);
    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).verify(output);
    TensorMatcher({M, H}).with_dtype<fp32_t>().with_device(device_).verify(new_stream);
    RuntimeCheck(router_out.has_value() == kHasRouter, "router_out presence must match the kHasRouter instantiation");
    if constexpr (kHasRouter) {
      TensorMatcher({M, H}).with_dtype<fp32_t>().with_device(device_).verify(router_out.value());
    }
    if (post_weight.has_value()) {
      TensorMatcher({H}).with_dtype<bf16_t>().with_device(device_).verify(post_weight.value());
    }
    if (pre_weight.has_value()) {
      TensorMatcher({H}).with_dtype<bf16_t>().with_device(device_).verify(pre_weight.value());
    }

    const bool gate = alpha.has_value();
    RuntimeCheck(gate == beta.has_value(), "alpha and beta must both be present or both absent");
    bool gate_channel_wise = false;
    if (gate) {
      TensorMatcher({G}).with_dtype<fp32_t>().with_device(device_).verify(alpha.value());
      TensorMatcher({G}).with_dtype<fp32_t>().with_device(device_).verify(beta.value());
      const auto n = G.unwrap();
      RuntimeCheck(n == 1 || n == kHidden, "alpha/beta must have 1 or hidden_size elements");
      gate_channel_wise = (n == kHidden);
    }

    const auto num_rows = static_cast<int>(M.unwrap());
    if (num_rows == 0) return;

    const auto params = NormResidualParams{
        .branch = branch.data_ptr(),
        .stream = stream.data_ptr(),
        .output = output.data_ptr(),
        .new_stream = new_stream.data_ptr(),
        .router_out = kHasRouter ? router_out.value().data_ptr() : nullptr,
        .post_weight = post_weight.has_value() ? post_weight.value().data_ptr() : nullptr,
        .pre_weight = pre_weight.has_value() ? pre_weight.value().data_ptr() : nullptr,
        .alpha = gate ? alpha.value().data_ptr() : nullptr,
        .beta = gate ? beta.value().data_ptr() : nullptr,
        .post_eps = static_cast<float>(post_eps),
        .pre_eps = static_cast<float>(pre_eps),
        .num_rows = num_rows,
        .gate_channel_wise = gate_channel_wise,
        .has_pre_weight = pre_weight.has_value(),
        .pre_norm_bf16 = pre_norm_bf16,
    };
    const auto device = device_.unwrap();

    RuntimeCheck(!pre_norm_bf16, "Cluster path requires FP32 pre-norm input");

    const auto launch = [&]<bool kHasPostWeight, bool kHasGate>() {
      constexpr auto kernel = muse_spark_norm_residual_cluster_pf<
          kHidden,
          kNumThreads,
          kClusterSize,
          kUsePDL,
          kPrefetchWeights,
          kPostNormIsInputScale,
          kHasRouter,
          kHasPostWeight,
          kHasGate>;
      [[maybe_unused]] static const bool cluster_configured = [kernel] {
        if constexpr (kClusterSize > 8) {
          RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        }
        cudaLaunchConfig_t occupancy_config{};
        occupancy_config.gridDim = dim3(kClusterSize);
        occupancy_config.blockDim = dim3(kNumThreads);
        int max_cluster_size = 0;
        RuntimeDeviceCheck(cudaOccupancyMaxPotentialClusterSize(&max_cluster_size, kernel, &occupancy_config));
        RuntimeCheck(
            max_cluster_size >= kClusterSize,
            "Requested cluster size ",
            kClusterSize,
            " exceeds this kernel/device limit ",
            max_cluster_size);
        return true;
      }();
      LaunchKernel(num_rows * kClusterSize, kNumThreads, device)
          .config({
              .use_pdl = kUsePDL,
              .cluster_dim = dim3(kClusterSize, 1, 1),
          })(kernel, params);
    };

    if (post_weight.has_value()) {
      if (gate)
        launch.template operator()<true, true>();
      else
        launch.template operator()<true, false>();
    } else {
      if (gate)
        launch.template operator()<false, true>();
      else
        launch.template operator()<false, false>();
    }
  }
};

}  // namespace sglang
"""
_BND_ROWS_SRC = r"""// Derived from SGLang's muse_spark_v12/norm_residual.cuh (Apache License 2.0, the SGLang authors), as installed in the
// judge container: its one-CTA-per-row boundary kernel with kRows rows per CTA. Each row is one group of kNumThreads
// threads with SGLang's thread map and reduction tree, so every output is bit-identical to SGLang's kernel. The
// residual gates and both norm weights are copied once per CTA into shared memory by bulk copies (TMA), where
// SGLang's kernel re-reads them from global memory for every row: its second pass is L2-bound and half of that
// traffic was the gates.
/**
 * \brief Fused post-norm + gated residual + pre-norm for the MuseSpark v1.2 layer boundary.
 *
 * branch: [M, H] bf16, the sublayer output.
 * stream: [M, H] fp32, the residual stream.
 * output: [M, H] bf16, pre-norm of the new stream (next sublayer input).
 * new_stream: [M, H] fp32, gate_a * stream + gate_b * post_norm(branch).
 * post_weight / pre_weight: [H] bf16 (post_weight may be absent).
 * alpha / beta: [H] fp32 channel-wise residual gates.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/cta.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cstdint>

namespace sglang {

struct BndRowsParams {
  const void* __restrict__ branch;
  const void* __restrict__ stream;
  void* __restrict__ output;
  void* __restrict__ new_stream;
  const void* __restrict__ post_weight;
  const void* __restrict__ pre_weight;
  const void* __restrict__ alpha;
  const void* __restrict__ beta;
  float post_eps;
  float pre_eps;
  int num_rows;
};

namespace device::bnd_rows {

inline constexpr int kVec = 8;
inline constexpr int kFVec = kMaxVecBytes >= 32 ? kVec : kVec / 2;
inline constexpr int kFParts = kVec / kFVec;
inline constexpr int kPairs = kVec / 2;
inline constexpr int kFPairs = kFVec / 2;

// Triton's `.to(tl.bfloat16).to(tl.float32)` round-trip; load-bearing for parity.
SGL_DEVICE fp32x2_t round_bf16(fp32x2_t v) {
  return cast<fp32x2_t>(cast<bf16x2_t>(v));
}

// cta::reduce_sum<kNumThreads> for the group of kNumThreads threads this thread belongs to: the same warp
// butterfly, the same per-warp slots, the same second butterfly over them. `smem` is this group's kNumWarps
// slots; the barrier is CTA-wide (every group reduces at the same point).
template <int kNumThreads>
SGL_DEVICE float group_reduce_sum(float value, float* smem) {
  constexpr int kNumWarps = kNumThreads / kWarpThreads;
  value = warp::reduce_sum(value);
  if constexpr (kNumWarps == 1) {
    return value;
  } else {
    const int lane = threadIdx.x % kWarpThreads;
    if (lane == 0) smem[(threadIdx.x % kNumThreads) / kWarpThreads] = value;
    __syncthreads();
    return warp::reduce_sum(lane < kNumWarps ? smem[lane] : 0.0f);
  }
}

SGL_DEVICE uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

SGL_DEVICE void bar_init(uint64_t* bar) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(smem_addr(bar)) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

SGL_DEVICE void bar_expect(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_addr(bar)), "r"(bytes) : "memory");
}

SGL_DEVICE void bar_wait0(uint64_t* bar) {
  const uint32_t a = smem_addr(bar);
  uint32_t done = 0;
  while (!done) {
    asm volatile(
        "{\n\t.reg .pred p;\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n\t"
        "selp.b32 %0, 1, 0, p;\n\t}"
        : "=r"(done)
        : "r"(a)
        : "memory");
  }
}

SGL_DEVICE void bulk_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_addr(dst)),
      "l"(src), "r"(bytes), "r"(smem_addr(bar))
      : "memory");
}

}  // namespace device::bnd_rows

// Loads are issued in the order the passes need them, as SGLang's kernel does, so pass 1 and its reduction overlap
// the rest: the branch, the bulk copies (post_w, then alpha + beta, then pre_w, each with its own mbarrier, so each
// pass waits only for its weights), the residual stream. Threads read their weight slices from shared memory where
// SGLang's kernel reads them from global memory.
// kCluster 1, kWMode 1, kEarly 0 and kStop 9 are the one configuration this kernel supports; they stay template
// parameters so the kernel keeps the name it was validated under.
template <
    int64_t kHidden,
    int kNumThreads,
    int kRows,
    int kCluster,
    bool kUsePDL,
    int kWMode,
    int kEarly,
    bool kPostNormIsInputScale,
    bool kPostWeight,
    int kStop>
__global__ void __launch_bounds__(kNumThreads* kRows) muse_bnd_rows_kernel(const __grid_constant__ BndRowsParams params) {
  using namespace device;
  using namespace device::bnd_rows;
  static_assert(kCluster == 1 && kWMode == 1 && kEarly == 0 && kStop == 9, "the supported configuration");

  constexpr int kPacks = kHidden / (kNumThreads * kVec);
  constexpr int kNumWarps = kNumThreads / kWarpThreads;
  static_assert(kHidden % (kNumThreads * kVec) == 0);

  using BF16Vec = AlignedVector<bf16x2_t, kPairs>;
  using F32Vec = AlignedVector<fp32x2_t, kFPairs>;

  const int group = threadIdx.x / kNumThreads;
  const int tid = threadIdx.x % kNumThreads;
  const int64_t base = static_cast<int64_t>(blockIdx.x * kRows + group) * kHidden;
  const auto branch = static_cast<const bf16_t*>(params.branch) + base;
  const auto stream = static_cast<const fp32_t*>(params.stream) + base;
  const auto out = static_cast<bf16_t*>(params.output) + base;
  const auto new_stream = static_cast<fp32_t*>(params.new_stream) + base;

  // [0, kNumWarps) and [kNumWarps, 2*kNumWarps) are the two reduction scratch areas of a group.
  __shared__ float red[kRows][2 * kNumWarps];
  __shared__ alignas(8) uint64_t wbar[3];  // post_w, alpha + beta, pre_w
  extern __shared__ __align__(128) uint8_t wsmem[];  // post_w | pre_w | alpha | beta

  const bf16_t* post_weight = reinterpret_cast<const bf16_t*>(wsmem);
  const bf16_t* pre_weight = reinterpret_cast<const bf16_t*>(wsmem + 2 * kHidden);
  const fp32_t* alpha_ptr = reinterpret_cast<const fp32_t*>(wsmem + 4 * kHidden);
  const fp32_t* beta_ptr = reinterpret_cast<const fp32_t*>(wsmem + 8 * kHidden);
  if (threadIdx.x == 0) {
    bar_init(&wbar[0]);
    bar_init(&wbar[1]);
    bar_init(&wbar[2]);
  }
  __syncthreads();

  fp32x2_t vals[kPacks][kPairs];
  fp32x2_t post_w[kPostWeight ? kPacks : 1][kPairs];
  F32Vec stream_v[kPacks][kFParts];
  BF16Vec branch_v[kPacks];

  PDLWaitPrimary<kUsePDL>();

#pragma unroll
  for (int p = 0; p < kPacks; ++p)
    branch_v[p].load(branch, tid + p * kNumThreads);
  if (threadIdx.x == 0) {
    if constexpr (kPostWeight) {
      bar_expect(&wbar[0], 2 * kHidden);
      bulk_load(wsmem, params.post_weight, 2 * kHidden, &wbar[0]);
    }
    bar_expect(&wbar[1], 8 * kHidden);
    bulk_load(wsmem + 4 * kHidden, params.alpha, 4 * kHidden, &wbar[1]);
    bulk_load(wsmem + 8 * kHidden, params.beta, 4 * kHidden, &wbar[1]);
    bar_expect(&wbar[2], 2 * kHidden);
    bulk_load(wsmem + 2 * kHidden, params.pre_weight, 2 * kHidden, &wbar[2]);
  }
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const int idx = tid + p * kNumThreads;
#pragma unroll
    for (int j = 0; j < kFParts; ++j)
      stream_v[p][j].load(stream, idx * kFParts + j);
  }
  if constexpr (kPostWeight) bar_wait0(&wbar[0]);

  // pass 1: the post-norm's sum of squares of the branch (scaled first when the post-norm scales the input)
  float sum_sq = 0.0f;
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const int idx = tid + p * kNumThreads;
    if constexpr (kPostWeight) {
      BF16Vec weight_v;
      weight_v.load(post_weight, idx);
#pragma unroll
      for (int q = 0; q < kPairs; ++q)
        post_w[p][q] = cast<fp32x2_t>(weight_v[q]);
    }
#pragma unroll
    for (int q = 0; q < kPairs; ++q) {
      auto v = cast<fp32x2_t>(branch_v[p][q]);
      if constexpr (kPostNormIsInputScale && kPostWeight) {
        v.x *= post_w[p][q].x;
        v.y *= post_w[p][q].y;
        v = round_bf16(v);
      }
      vals[p][q] = v;
      sum_sq = fmaf(v.x, v.x, sum_sq);
      sum_sq = fmaf(v.y, v.y, sum_sq);
    }
  }
  sum_sq = group_reduce_sum<kNumThreads>(sum_sq, red[group]);
  const float post_rstd = math::rsqrt(sum_sq / kHidden + params.post_eps);
  bar_wait0(&wbar[1]);

  // pass 2: new_stream = alpha * stream + beta * post_norm(branch), and the pre-norm's sum of squares
  float pre_sum_sq = 0.0f;
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const int idx = tid + p * kNumThreads;
    F32Vec alpha_v[kFParts], beta_v[kFParts];
#pragma unroll
    for (int j = 0; j < kFParts; ++j) {
      alpha_v[j].load(alpha_ptr, idx * kFParts + j);
      beta_v[j].load(beta_ptr, idx * kFParts + j);
    }
    F32Vec new_stream_v[kFParts];
#pragma unroll
    for (int q = 0; q < kPairs; ++q) {
      const int h = q / kFPairs;
      const int l = q % kFPairs;
      fp32x2_t normed_b = vals[p][q];
      normed_b.x *= post_rstd;
      normed_b.y *= post_rstd;
      if constexpr (!kPostNormIsInputScale && kPostWeight) {
        normed_b.x *= post_w[p][q].x;
        normed_b.y *= post_w[p][q].y;
      }
      normed_b = round_bf16(normed_b);
      const fp32x2_t s = stream_v[p][h][l];
      fp32x2_t new_s;
      const fp32x2_t ga = alpha_v[h][l];
      const fp32x2_t gb = beta_v[h][l];
      new_s.x = ga.x * s.x + gb.x * normed_b.x;
      new_s.y = ga.y * s.y + gb.y * normed_b.y;
      new_stream_v[h][l] = new_s;
      vals[p][q] = new_s;
      pre_sum_sq = fmaf(new_s.x, new_s.x, pre_sum_sq);
      pre_sum_sq = fmaf(new_s.y, new_s.y, pre_sum_sq);
    }
#pragma unroll
    for (int j = 0; j < kFParts; ++j)
      new_stream_v[j].store(new_stream, idx * kFParts + j);
  }
  pre_sum_sq = group_reduce_sum<kNumThreads>(pre_sum_sq, kNumWarps == 1 ? red[group] : red[group] + kNumWarps);
  const float pre_rstd = math::rsqrt(pre_sum_sq / kHidden + params.pre_eps);
  bar_wait0(&wbar[2]);

  // pass 3: output = pre_norm(new_stream)
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const int idx = tid + p * kNumThreads;
    BF16Vec weight_v;
    weight_v.load(pre_weight, idx);
    BF16Vec out_v;
#pragma unroll
    for (int q = 0; q < kPairs; ++q) {
      fp32x2_t v = vals[p][q];
      v.x *= pre_rstd;
      v.y *= pre_rstd;
      const auto wf = cast<fp32x2_t>(weight_v[q]);
      v.x *= wf.x;
      v.y *= wf.y;
      out_v[q] = cast<bf16x2_t>(v);
    }
    out_v.store(out, idx);
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <
    int64_t kHidden,
    int kNumThreads,
    int kRows,
    int kCluster,
    bool kUsePDL,
    int kWMode,
    int kEarly,
    int kStop,
    bool kPostNormIsInputScale>
// The host launcher. Its name differs from the original build's (MuseBndRows) so that its function-local statics,
// which are process-wide (GNU unique) for a template, don't alias the original's when both builds are loaded in
// one process (pair.py's A/B); the kernel keeps its name.
struct BndRowsLaunch {
  static constexpr std::size_t kSmem = 12 * kHidden;  // post_w, pre_w (bf16), alpha, beta (fp32)

  static void
  run(const tvm::ffi::TensorView branch,
      const tvm::ffi::TensorView stream,
      const tvm::ffi::TensorView output,
      const tvm::ffi::TensorView new_stream,
      const tvm::ffi::Optional<tvm::ffi::TensorView> post_weight,
      const tvm::ffi::TensorView pre_weight,
      const tvm::ffi::TensorView alpha,
      const tvm::ffi::TensorView beta,
      double post_eps,
      double pre_eps) {
    using namespace host;

    auto M = SymbolicSize{"num_tokens"};
    auto H = SymbolicSize{"hidden_size"};
    auto device_ = SymbolicDevice{};
    H.set_value(kHidden);
    device_.set_options<kDLCUDA>();

    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).verify(branch);
    TensorMatcher({M, H}).with_dtype<fp32_t>().with_device(device_).verify(stream);
    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).verify(output);
    TensorMatcher({M, H}).with_dtype<fp32_t>().with_device(device_).verify(new_stream);
    if (post_weight.has_value()) {
      TensorMatcher({H}).with_dtype<bf16_t>().with_device(device_).verify(post_weight.value());
    }
    TensorMatcher({H}).with_dtype<bf16_t>().with_device(device_).verify(pre_weight);
    TensorMatcher({H}).with_dtype<fp32_t>().with_device(device_).verify(alpha);
    TensorMatcher({H}).with_dtype<fp32_t>().with_device(device_).verify(beta);

    const auto num_rows = static_cast<int>(M.unwrap());
    if (num_rows == 0) return;
    RuntimeCheck(num_rows % kRows == 0, "rows must be a multiple of kRows");

    const auto params = BndRowsParams{
        .branch = branch.data_ptr(),
        .stream = stream.data_ptr(),
        .output = output.data_ptr(),
        .new_stream = new_stream.data_ptr(),
        .post_weight = post_weight.has_value() ? post_weight.value().data_ptr() : nullptr,
        .pre_weight = pre_weight.data_ptr(),
        .alpha = alpha.data_ptr(),
        .beta = beta.data_ptr(),
        .post_eps = static_cast<float>(post_eps),
        .pre_eps = static_cast<float>(pre_eps),
        .num_rows = num_rows,
    };
    const auto device = device_.unwrap();

    const auto launch = [&]<bool kHasPostWeight>() {
      constexpr auto kernel = muse_bnd_rows_kernel<
          kHidden,
          kNumThreads,
          kRows,
          kCluster,
          kUsePDL,
          kWMode,
          kEarly,
          kPostNormIsInputScale,
          kHasPostWeight,
          kStop>;
      [[maybe_unused]] static const bool configured = [kernel] {
        if constexpr (kSmem > 48 * 1024) {
          RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
        }
        return true;
      }();
      LaunchKernel(num_rows / kRows, kNumThreads * kRows, device, kSmem).config({.use_pdl = kUsePDL})(kernel, params);
    };
    if (post_weight.has_value())
      launch.template operator()<true>();
    else
      launch.template operator()<false>();
  }
};

}  // namespace sglang
"""
_BND_MODS = {}


def _bnd_source_path(name, src):
    """The CUDA source as a file for SGLang's load_jit, named by its hash (written once, atomically)."""
    import hashlib
    import os
    import tempfile
    path = os.path.join(tempfile.gettempdir(), f"{name}_{hashlib.sha1(src.encode()).hexdigest()[:16]}.cuh")
    if not os.path.exists(path):
        tmp = f"{path}.{os.getpid()}"
        with open(tmp, "w") as f:
            f.write(src)
        os.replace(tmp, path)
    return path


def _bnd_pf_module(hidden, threads, prefetch, cluster):
    """The cluster kernel with early loads, built by SGLang's load_jit with SGLang's headers and flags."""
    key = ("pf", hidden, threads, prefetch, cluster)
    if key not in _BND_MODS:
        from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit, make_cpp_args
        args = make_cpp_args(hidden, threads, is_arch_support_pdl(), prefetch, cluster)
        _BND_MODS[key] = load_jit(
            "okc_norm_residual_pf", *args, cuda_files=[_bnd_source_path("okc_norm_residual_pf", _BND_PF_SRC)],
            cuda_wrappers=[("run_std", f"BndPfLaunch<{args}, false, false>::run"),
                           ("run_std_router", f"BndPfLaunch<{args}, false, true>::run"),
                           ("run_scale", f"BndPfLaunch<{args}, true, false>::run"),
                           ("run_scale_router", f"BndPfLaunch<{args}, true, true>::run")])
    return _BND_MODS[key]


def _bnd_pf_launch_config(hidden, tokens, cluster):
    """SGLang's (threads, prefetch) for its cluster kernel at this shape."""
    return _sgl_norm_residual._cluster_launch_config(hidden, tokens, cluster)


def bnd_pf_warmup(hidden=None):
    """Build the cluster module for every BOUNDARY_CLUSTER configuration (before any graph capture)."""
    hidden = hidden or HIDDEN
    for which in BOUNDARY_CLUSTER:
        for t, c in BOUNDARY_CLUSTER[which].items():
            _bnd_pf_module(hidden, *_bnd_pf_launch_config(hidden, t, c), c)


def _bnd_pf(op, stream, branch, cluster, want_router):
    """SGLang's fused_norm_residual cluster path (its argument handling) on the early-load module."""
    m, hidden = branch.shape
    op._ensure_cached_weights(torch.bfloat16)
    output = torch.empty_like(branch)
    new_stream = torch.empty_like(stream)
    router_out = torch.empty_like(stream) if want_router else None
    threads, prefetch = _bnd_pf_launch_config(hidden, m, cluster)
    fn = getattr(_bnd_pf_module(hidden, threads, prefetch, cluster),
                 ("run_scale" if op._post_norm_is_input_scale else "run_std") + ("_router" if want_router else ""))
    fn(branch, stream, output, new_stream, router_out, op._cc_post_weight if op._post_norm.has_weight else None,
       op._cc_pre_weight if op._pre_norm.has_weight else None, op._cc_alpha if op._use_residual_gate else None,
       op._cc_beta if op._use_residual_gate else None, float(op._post_norm.eps), float(op._pre_norm.eps), False)
    return output, new_stream, router_out


def _bnd_rows_threads(hidden, tokens):
    """SGLang's one-CTA-per-row thread count at this row count (256 below 192 rows, 512 above): the thread map and
    reduction tree bnd_rows reproduces for each row."""
    return _sgl_norm_residual._launch_config(hidden, tokens)[0]


def _bnd_rows_module(hidden, threads, rows):
    """bnd_rows at `rows` rows per CTA. Its other template arguments (one CTA per cluster, the shared-memory weight
    copies, no early loads, the full kernel) are the only configuration it supports; they stay in the instantiation
    so the kernel keeps the name it was validated under."""
    key = ("rows", hidden, threads, rows)
    if key not in _BND_MODS:
        from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit, make_cpp_args
        args = make_cpp_args(hidden, threads, rows, 1, is_arch_support_pdl(), 1, 0, 9)
        _BND_MODS[key] = load_jit(
            "okc_bnd_rows", *args, cuda_files=[_bnd_source_path("okc_bnd_rows", _BND_ROWS_SRC)],
            cuda_wrappers=[("run_std", f"BndRowsLaunch<{args}, false>::run"),
                           ("run_scale", f"BndRowsLaunch<{args}, true>::run")])
    return _BND_MODS[key]


def _bnd_rows_ok(op, stream, branch, rows):
    """bnd_rows covers this call: the gated residual with a pre-norm weight, whole CTAs of rows, contiguous rows."""
    m, hidden = branch.shape
    return (op.jit_selected() and op._use_residual_gate and op._pre_norm.has_weight and branch.is_contiguous()
            and stream.is_contiguous() and m % rows == 0 and op._cc_alpha.numel() == hidden)


def _bnd_rows(op, stream, branch, rows):
    """The module's (output, new_stream, None) on bnd_rows."""
    m, hidden = branch.shape
    op._ensure_cached_weights(torch.bfloat16)
    fn = getattr(_bnd_rows_module(hidden, _bnd_rows_threads(hidden, m), rows),
                 "run_scale" if op._post_norm_is_input_scale else "run_std")
    output = torch.empty_like(branch)
    new_stream = torch.empty_like(stream)
    fn(branch, stream, output, new_stream, op._cc_post_weight if op._post_norm.has_weight else None,
       op._cc_pre_weight, op._cc_alpha, op._cc_beta, float(op._post_norm.eps), float(op._pre_norm.eps))
    return output, new_stream, None


def bnd_rows_warmup(state):
    """Build every BOUNDARY_ROWS configuration and launch it once (before any graph capture)."""
    for (which, t), rows in sorted(BOUNDARY_ROWS.items()):
        op = state[f"{which}_boundary"]
        branch = torch.zeros((t, HIDDEN), dtype=torch.bfloat16, device="cuda")
        stream = torch.zeros((t, HIDDEN), dtype=torch.float32, device="cuda")
        if _bnd_rows_ok(op, stream, branch, rows):
            _bnd_rows(op, stream, branch, rows)
    torch.cuda.synchronize()


def _boundary(op, which, stream, branch, router_dtype=None):
    """The boundary `which` ("attn" / "ffn") on `op`: (output, new_stream, router input or None)."""
    t = branch.shape[0]
    rows = BOUNDARY_ROWS.get((which, t))
    if rows and router_dtype is None and _bnd_rows_ok(op, stream, branch, rows):
        return _bnd_rows(op, stream, branch, rows)
    cluster = BOUNDARY_CLUSTER[which].get(t)
    if cluster is None or not (op.jit_selected() and branch.is_contiguous() and stream.is_contiguous()):
        return op(stream, branch, branch_dtype=torch.bfloat16, router_dtype=router_dtype)
    return _bnd_pf(op, stream, branch, cluster, router_dtype is not None)
# =====================================================================================================================
# prepare.py: prepare(weights), run once before any timed call. It builds SGLang's modules for this layer (the norms,
# the residual gates, the fused boundary, routing and norm-gate ops) as the checkpoint loads them, then every weight
# copy the kernels read and every kernel they launch, compiled before any CUDA-graph capture:
#   - the router as BF16 hi and lo parts (MuseSpark1xRouter's split GEMMs), the RoPE cos | sin table;
#   - the expert weights as rot4 NVFP4 copies for the engine, moe_cuda and mk_experts (lossless permutations, each
#     checked against the original);
#   - 12-bit lossless BF16 rows for the one-token qkv, the pooler and the unpooler (escapes patched exactly, checked);
#   - the pinned cuBLASLt plans at 128 / 256 tokens (each self-tested bit for bit) and the pooler's tile-major copy;
#   - the boundaries', the finalize's and the expert kernels' NVRTC modules.
# Nothing here reads an activation: kernel_fn uses this state and the call's own data only.
# SM90 only: prepare() raises on any other GPU.
# =====================================================================================================================
def _param(w):
    return nn.Parameter(w.contiguous(), requires_grad=False)


def _norm(cls, w, size, eps, **kw):
    """A Muse norm module holding w (applied as 1 + w), as the checkpoint loads it."""
    norm = cls(size, eps=eps, has_weight=w is not None, zero_centered_gamma=True, **kw)
    if w is not None:
        norm.weight = _param(w)
        norm.precompute_effective_weight()
    return norm


def _residual(w):
    gate = MuseSpark1xNormPreservingResidualConnection(HIDDEN, temperature=0.3)
    gate.gate = _param(w)
    gate.precompute_coefficients()
    return gate


def prepare(weights):
    device = weights["qkv_gate"].device
    if not (torch.cuda.is_available() and torch.cuda.get_device_capability(device) == (9, 0)):
        raise RuntimeError("this decode layer targets SM90 (H100 / H200) only: its attention, expert and projection "
                           "kernels use wgmma, TMA, thread-block clusters and PDL")
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    # [2^21, 64] float32 cos | sin, as SGLang's RotaryEmbedding builds it.
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, 64, 2, dtype=torch.float, device=device) / 64))
    freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
    pre_ffn = _norm(MuseSpark1xRMSNorm, weights["pre_ffn_norm"], HIDDEN, RMS_EPS)
    next_pre_attn = _norm(MuseSpark1xRMSNorm, weights["next_pre_attn_norm"], HIDDEN, RMS_EPS)
    post_attn = _norm(MuseSpark1xRMSNorm, None, HIDDEN, POST_NORM_EPS, is_post_norm=True,
                      post_norm_gain_center_type="one", residual_id=1)
    post_ffn = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_ffn_norm"], HIDDEN, POST_NORM_EPS,
                     is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    post_expert = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_expert_norm"], D_EXPERT, POST_NORM_EPS,
                        is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    state = {
        "dense": {**{name: weights[name].contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler")},
                  "unpool_slice": weights["unpooler"][:UNPOOL_SLICE].contiguous()},
        "router": router.contiguous(),
        "router_hi_t": hi.t().contiguous(),
        "router_lo_t": lo.t().contiguous(),
        "routing": FusedMuseSparkRouting(expert_bias=weights["router_bias"].float().contiguous(), route_scale=1.0,
                                         router_output_multiplier=0.1767766952966369,
                                         router_score_division_eps=1e-15),
        "cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1),
        "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
        "attn_boundary": FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn),
        "ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn),
        "pre_expert_w": (weights["pre_expert_norm"] + 1.0).to(torch.bfloat16).contiguous(),
        # MuseSpark1xFp4Experts binds the post-expert norm's effective (1 + w) weight.
        "post_expert_w": post_expert._get_effective_weight().detach().to(torch.bfloat16),
        "unpool_rows": torch.zeros((SLICED_UNPOOL_MAX_TOKENS, HIDDEN), dtype=torch.bfloat16, device=device),
        "side_stream": torch.cuda.Stream(device),
        "pe_ssq": torch.zeros(32, dtype=torch.float32, device=device),  # the pooler epilogue's sums of squares
        "_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert),
    }
    del freqs
    for op in (state["attn_boundary"], state["ffn_boundary"]):
        op._ensure_cached_weights(torch.bfloat16)
    # Every NVRTC module and Triton / Gluon kernel the layer launches is compiled here, before any capture.
    bnd_pf_warmup()  # the early-load cluster boundary
    bnd_rows_warmup(state)  # the row-group boundary
    fin_cu_warmup()  # the cluster post-expert finalize
    state["cuda"] = cu_prepare(weights)  # moe_cuda's weight records (rot4 NVFP4, exact, checked)
    cu_warmup(CU_M)
    state["pool_tiled"] = {c: _pool_tiled(state["dense"]["pooler"], *c) for c in POOL_TILED_PREP}  # exact repacks
    # the engine's rot4 expert copies (exact, checked) and the global scales it reads
    state["grouped"] = {"w13_gs": weights["w13_gs"][:LOCAL_EXPERTS].float().contiguous(),
                        "w2_gs": weights["w2_gs"][:LOCAL_EXPERTS].float().contiguous(), **engine_prepare(weights)}
    _lt_prepare(state, device)  # pinned cuBLASLt plans
    state["mexp"] = me_prepare(weights, (*state["grouped"]["v2_w13g"], *state["grouped"]["v2_w2"]))  # mk_experts
    state["g12"] = {"qkv": g12_proj_prepare(state["dense"]["qkv_gate"]),  # 12-bit lossless rows (exact, checked)
                    "pool8_64": g12_pool8_prepare(state["dense"]["pooler"])}  # the 8-32 token pooler's (g12mt)
    state["g12"]["g12r"] = g12r_layer_prepare(state, weights)  # g12r (router + routing + pooler in one launch)
    st12w = g12w_prepare(state["dense"]["unpooler"])  # the unpooler's 12-bit state (g12w, G12W_UNPOOL_T tokens)
    if st12w is not None:
        g12w(torch.zeros((32, st12w["k"]), dtype=torch.bfloat16, device=device), st12w)  # compiled before capture
        state["g12"]["g12w_unpooler"] = st12w
    g12mt_build(state)  # the 12-bit pooler at 8 / 16 and unpooler at 16 tokens (g12mt)
    torch.cuda.synchronize()
    return state


# =====================================================================================================================
# gluon_layouts.py: the NVFP4 decode helpers the expert engine's Gluon kernels inline (from bigboateng's grouped MoE
# kernels, MIT): the MMA and decode layouts (MMA_L, L3, LW16C), the o projection's shared-memory and wgmma layouts
# (XB_SMEM, MMA3_8, MMA3_16; bubble.py) and the word / chunk shuffles (_x8, _wsplit4, _gu_split).
# Used by: engine.py, bubble.py.
# =====================================================================================================================
ACC_BIAS = gl.constexpr(2.0 ** 7)
BM = 16
BN = 64
BK = 256


# Layouts (CTA of 4 warps, BN = 64 weight rows, BM = 16 token rows, BK = 256).
MMA_L = gl.constexpr(gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[4, 1], instr_shape=[16, 8]))
# packed words [BN rows, 4 (q), 8 (j)]: j in registers (contiguous 32 bytes), q in lanes
L3 = gl.constexpr(gl.DistributedLinearLayout(
    reg_bases=[[0, 0, 1], [0, 0, 2], [0, 0, 4], [8, 0, 0]],
    lane_bases=[[0, 1, 0], [0, 2, 0], [1, 0, 0], [2, 0, 0], [4, 0, 0]],
    warp_bases=[[16, 0, 0], [32, 0, 0]], block_bases=[], shape=[64, 4, 8]))
# The same decode for one K chunk of 64: words [BN, 4 (q), 2 (word)], so a chunk's decoded A operand is 16
# registers per thread instead of 64.
LW16C = gl.constexpr(gl.DistributedLinearLayout(
    reg_bases=[[0, 0, 0, 1, 0, 0], [8, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1], [0, 0, 1, 0, 0, 0]],
    lane_bases=[[0, 1, 0, 0, 0, 0], [0, 2, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0], [4, 0, 0, 0, 0, 0]],
    warp_bases=[[16, 0, 0, 0, 0, 0], [32, 0, 0, 0, 0, 0]], block_bases=[], shape=[64, 4, 2, 2, 2, 2]))
# Shared-B mode: each K block of activations is stored once as [BM, BK] in the MMA's logical K order, 128-byte
# swizzled. On sm_90 (H200) the GEMMs read it with wgmma, the decoded weights being wgmma's register A operand (the
# k_width-2 operand layout below is the same register fragment); elsewhere mma_v2 reads it.
XB_SMEM = gl.constexpr(gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2))
MMA3_8 = gl.constexpr(gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 8, 16]))
MMA3_16 = gl.constexpr(gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 16, 16]))


@gluon.jit
def _x8(v):
    v2 = gl.join(v, v)
    v4 = gl.join(v2, v2)
    return gl.join(v4, v4)


@gluon.jit
def _wsplit4(w3, BN: gl.constexpr):
    """Packed words [BN, 4, 8] (word w = 4 c1 + 2 c0 + wl) -> the four K chunks c = 2 c1 + c0, each [BN, 4, 2]."""
    lo, hi = gl.split(gl.permute(gl.reshape(w3, [BN, 4, 2, 2, 2]), (0, 1, 4, 2, 3)))
    c0, c2 = gl.split(lo)
    c1, c3 = gl.split(hi)
    return c0, c1, c2, c3


@gluon.jit
def _gu_split(t, BN: gl.constexpr, BM: gl.constexpr):
    """[BN, BM] with rows 16 s + 8 g + i -> (g = 0 part, g = 1 part), each [BN / 16, 8, BM] (row 8 apart: one thread)."""
    return gl.split(gl.permute(gl.reshape(t, [BN // 16, 2, 8, BM]), (0, 2, 3, 1)))


# ---- NVFP4 expert weight layouts ----
"""Shared-memory and register layouts of the engine's TMA-fed weight tiles, and the gate/up-paired W13 row order
(_gu_rows: gate and up rows of the same output columns in one 64-row tile, so SiLU(gate) * up fuses into the W13
epilogue; a lossless row permutation, applied in engine_prepare). Used by engine.py.
"""
TMA_W_LAYOUT = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=32, rank=2)
# L3 (gluon_layouts.py) with the trailing dims flattened: codes [BN, 32 words].
L2W = gl.constexpr(gl.DistributedLinearLayout(
    reg_bases=[[0, 1], [0, 2], [0, 4], [8, 0]], lane_bases=[[0, 8], [0, 16], [1, 0], [2, 0], [4, 0]],
    warp_bases=[[16, 0], [32, 0]], block_bases=[], shape=[64, 32]))


def _gu_rows(I):
    """Row order of the gate/up-paired W13 copy. New row 64 t + 16 s + 8 g + i holds gate (g = 0) or up (g = 1)
    row of output column 32 t + 8 s + i (a lossless row permutation)."""
    r = torch.arange(2 * I)
    t, s, g, i = r // 64, (r % 64) // 16, (r % 16) // 8, r % 8
    return g * I + 32 * t + 8 * s + i


"""Pre-wait preloads around attention: work that doesn't depend on the producer kernel is issued while the producer
still runs (PDL early launch), so a kernel's post-wait chain stays short.

- The qkv fold (QKV_FOLD; verify-1 sliding layers, scored [6]): the qkv swap GEMM writes its FP32 split-K partials
  and attention (_fused_attn, with the gate preload) sums them in split order from zero and rounds to BF16 wherever
  it reads q, k, v or the gate. That is _splitk_reduce_kernel's arithmetic, so the values are bit-identical. The
  reduce launch disappears, and attention becomes the GEMM's direct PDL dependent, so its CTAs are resident (and
  preload their first key tile) during the GEMM. At [6] this is what makes the attention preload pay (+0.9% with it,
  ~+1.7% in the combined set). At batch 16 / 32 it loses 1-2% (each CTA re-reads the partials).
- OPRE (_oproj_pre_kernel; the o projection at T = 1, verify-1 and 16 / 32 tokens, sliding and full): each CTA
  TMAs its whole [64, 1024] BF16 weight slice (128 KB) into shared memory before griddepcontrol.wait. After the wait
  it cp.asyncs the attention output and runs 16 async wgmma from shared memory (FP32 accumulation, one wait, BF16
  out). The CTAs enter 1.5-6 us (median) before the release, set by attention's trigger, and their weights land
  first. [0] +1.8% alone, +3.1-4.6% with the attention preloads; [6] +2.6-3.2%; [1] / [7] +2.2-3.1% with MERGE_GATE's
  early chain. The o projection then adds 2.0 us after attention instead of 4.7.
- UPRE (_pre_sk_kernel; the unpooler slice at 8 tokens, verify-1): the [1024, 4096] slice the same way, split along K
  (16 tiles x 4 splits = 64 CTAs, a [64, 1024] slice each) while the post-expert finalize leaves the GPU idle. The
  tile's last arriving split sums the FP32 partials in split order (deterministic) and writes BF16 into the
  zero-padded rows. [6] +0.7-1.2%, [7] +0.3-0.5%.

Invariants: SM90 (TMA, wgmma, PDL); BN = 64 (the wgmma M); m <= 32. OPRE and the fold are exact; UPRE sums FP32 in a
fixed split order.
Uses from earlier parts: gl, gcp, hmbar, htma, fence_async_shared, warpgroup_mma, warpgroup_mma_wait, _GTD, _PDL_KW
(header), XB_SMEM, MMA3_8, MMA3_16 (gluon_layouts), SWAP_CFG, _gemm_swap_splitk_kernel (dense_swap).
Used by: kernel_fn (QKV_FOLD / _qkv_parts, OPRE / _oproj_pre), _dense (UPRE / _pre_sk).
"""


def _qkv_parts(x, state):
    """The qkv swap GEMM's FP32 split-K partials [split, m, n] and the split."""
    w = state["dense"]["qkv_gate"]
    m, k = x.shape
    n = w.shape[0]
    cfg = SWAP_CFG.get((n, k, m))
    if cfg is None or cfg[2] == 1 or not x.is_contiguous():
        raise RuntimeError(f"QKV_FOLD needs the split-K swap GEMM for qkv at {m} tokens")
    bn, bk, split, stages = cfg
    bm = max(16, triton.next_power_of_2(m))
    p = torch.empty((split, m, n), dtype=torch.float32, device=x.device)
    _gemm_swap_splitk_kernel[(n // bn, split)](x, w, p, m, N=n, K=k, BN=bn, BM=bm, BK=bk, SPLIT=split,
                                               num_warps=4, num_stages=stages, **_PDL_KW)
    return p, split


OPRE_W_LAYOUT = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)
OPRE_MMA32 = gl.constexpr(gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 32, 16]))
# x copies: [8, 64] or [16, 64] per layout tile, no replicated copies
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
# ---- the persistent MoE expert engine: one warp-specialized kernel for the expert block at 8-32 tokens ----
# Built on the decode helpers of team bigboateng's judged solution
# (https://github.com/operatorstack/open-kernel-challenge-solutions), MIT License:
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
"""The routed experts at 8, 16 and 32 tokens (decode 16 / decode 32 / verify 1: the scored [2]-[7], sliding and full
layers; nearby token counts up to 64, and above 512, where moe_cuda can't run). One persistent Gluon kernel,
_e5_kernel, runs W13 (gate/up + SiLU) and W2 for every routed (token, local expert) pair, from the NVFP4 weights.

Defines (its per-bucket configuration, ENGINE_M / ENG5_* / E5_GATHER, is in config.py): the rot4 decode (the v2 code / scale encoding with
its exactness check, engine_prepare, the decode PTX), the 5-bit scale planes, the v5 kernel and its partitions, and
the launch (engine_route, engine_experts, _engine_on). Uses from earlier parts: the layouts and helpers of
gluon_layouts.py / engine_layouts.py (MMA_L, L3, L2W, LW16C, TMA_W_LAYOUT, _x8, _wsplit4, _gu_split, _gu_rows,
ACC_BIAS), the finalize _post_expert_weighted_sum_ks (glue.py), _tb (nearby.py), _GTD and the Gluon imports (header).

How it works:
- Route (engine_route, at the end of this file): each local expert's pairs are cut into near-equal chunks of
  at most BMAX rows, listed heaviest first. An item is (chunk, 64-row weight tile[, K part of W2]). The queue holds
  every chunk's 128 W13 items, then the W2 items. A W2 item waits on its chunk's W13 counter (release / acquire), so
  there is no W13 / W2 kernel boundary and no idle worst-case grid.
- Partitions (gl.warp_specialize): one producer warp claims items from an atomic queue and streams each 256-wide K
  block's weights (rot4 codes + scales, TMA) and activations (TMA boxes from the pack, or cp.async gathers from the
  pooler's output) through an NS-stage mbarrier ring. One consumer warpgroup decodes into registers and runs mma_v2
  (items of at most 16 rows) or wgmma with the decoded A from registers.
- Activations come in the decode's K order k' = 32 w + 16 b3 + 8 b2 + 2 q + b0 within each 256 block, written once
  per step (the pack or the pooler; W13's epilogue writes inter the same way), so no tile is permuted in the loop.
- PDL: the producer issues its first W13 item's weight stages before griddepcontrol.wait (weights are constant).
- Tail: W2 runs split over K into FP32 parts (summed by the finalize); the last ENG5_TAIL chunks' W2 items are split
  once more, adding into parts their W13 items zeroed (two adds into zero: exact and order-free).

Measured in the layer (forge, judge routing, paired cold-L2 graph replays; experiments/engine/ENGINE.md): v5 against
the grouped kernels +0.8% of score at 32 tokens; with the rot4 decode +2.1% forward / -1.8% revert; PDL + mma_v2 +
the multi-CTA route +0.4-0.6%; the 5-bit scale planes +0.45-0.65%; the 8-token gather +0.4%.

Invariants: SM90 (TMA, wgmma, warp_specialize with setmaxnreg); BN 64, BK 256, 32 local experts, H = I = 4096;
weights re-encoded exactly (every weight checked at prepare); BF16 activations, FP32 accumulation; deterministic;
nothing derived from inputs is kept across calls (the route zeroes the queue and the counters every call).
"""

ENG_MMA3_32 = gl.constexpr(gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 32, 16]))

_E5_GATHER_NOW = [False]  # set by kernel_fn around the pooler and the experts
_ENG_NSM = torch.cuda.get_device_properties(0).multi_processor_count if torch.cuda.is_available() else 132


@triton.jit
def _eng_route_mc(ids_ptr, ls_ptr, local_ptr, sorted_ptr, chunk_ptr, meta_ptr, tok_ptr, ssq2_ptr, P,
                  LOCAL: tl.constexpr, RMAX: tl.constexpr, P_BLOCK: tl.constexpr, CMAX: tl.constexpr,
                  NT2: tl.constexpr):
    """_eng_route on LOCAL + 2 CTAs, without the single-CTA sort of every pair (as _route2_mc places them): CTA e < LOCAL
    writes expert e's pairs at starts[e] + their rank in pair order, CTA LOCAL the non-local pairs after the live ones
    plus the local ids and finalize state, CTA LOCAL + 1 the chunk list and meta. Same outputs as _eng_route."""
    pid = tl.program_id(0)
    offs = tl.arange(0, P_BLOCK)
    pm = offs < P
    gid = tl.load(ids_ptr + offs, mask=pm, other=-1)
    lid = gid - tl.load(ls_ptr)
    live = pm & (lid >= 0) & (lid < LOCAL)
    lid = tl.where(live, lid, -1)
    if pid < LOCAL:
        start = tl.sum((live & (lid < pid)).to(tl.int32), 0)
        mine = live & (lid == pid)
        rank = tl.cumsum(mine.to(tl.int32), 0) - 1
        tl.store(sorted_ptr + start + rank, offs, mask=mine)
    elif pid == LOCAL:
        dead = pm & (live == 0)
        n_live = tl.sum(live.to(tl.int32), 0)
        rank = tl.cumsum(dead.to(tl.int32), 0) - 1
        tl.store(sorted_ptr + n_live + rank, offs, mask=dead)
        tl.store(local_ptr + offs, lid, mask=pm)
        tl.store(ssq2_ptr + offs, tl.zeros([P_BLOCK], tl.float32), mask=pm)
        tk = tl.arange(0, P_BLOCK // 8)
        nloc = tl.sum(tl.reshape(live.to(tl.int32), [P_BLOCK // 8, 8]), 1)
        tl.store(tok_ptr + tk, -NT2 * nloc, mask=tk < P // 8)
    else:
        counts = tl.histogram(tl.maximum(lid, 0), LOCAL, mask=live)
        starts = tl.cumsum(counts, 0) - counts
        nck = (counts + RMAX - 1) // RMAX
        coff = tl.cumsum(nck, 0) - nck
        total = tl.sum(nck, 0)
        e_ar = tl.arange(0, LOCAL)
        c = tl.arange(0, CMAX)
        sel = (coff[None, :] <= c[:, None]) & ((coff + nck)[None, :] > c[:, None])
        jj = c - tl.sum(tl.where(sel, coff[None, :], 0), 1)
        n_e = tl.maximum(tl.sum(tl.where(sel, nck[None, :], 0), 1), 1)
        r_e = tl.sum(tl.where(sel, counts[None, :], 0), 1)
        size = ((jj + 1) * r_e) // n_e - (jj * r_e) // n_e
        key2 = tl.where(c < total, (RMAX + 1 - size) * CMAX + c, (2 * RMAX + 2) * CMAX + c)
        cs = tl.sort(key2) % CMAX  # chunk ids, most rows first
        sel2 = (coff[None, :] <= cs[:, None]) & ((coff + nck)[None, :] > cs[:, None])
        own = tl.sum(tl.where(sel2, e_ar[None, :], 0), 1)
        j2 = cs - tl.sum(tl.where(sel2, coff[None, :], 0), 1)
        n2 = tl.maximum(tl.sum(tl.where(sel2, nck[None, :], 0), 1), 1)
        rr = tl.sum(tl.where(sel2, counts[None, :], 0), 1)
        ss = tl.sum(tl.where(sel2, starts[None, :], 0), 1)
        wm = c < total
        tl.store(chunk_ptr + c * 4 + 0, own, mask=wm)
        tl.store(chunk_ptr + c * 4 + 1, ss + (j2 * rr) // n2, mask=wm)
        tl.store(chunk_ptr + c * 4 + 2, ss + ((j2 + 1) * rr) // n2, mask=wm)
        tl.store(chunk_ptr + c * 4 + 3, rr, mask=wm)
        tl.store(meta_ptr, total)
        tl.store(meta_ptr + 1, 0)
        tl.store(meta_ptr + 2 + c, tl.zeros([CMAX], tl.int32))


# ---- the rot4 (v2) NVFP4 decode: a lossless re-encoding of the codes and scales, checked at prepare, and the
# integer program that decodes it (4 shifts / rotates and masks per 8 weights, one bf16x2 multiply per pair) ----
# E5M3 re-encoding of each e4m3 scale byte: code | flip_signs << 8 | clear_magnitudes << 9
_V2_E5M3 = (512, 104, 112, 116, 120, 122, 124, 126, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 255, 768, 360, 368, 372, 376, 378, 380, 382, 384, 385, 386, 387, 388, 389, 390, 391, 392, 393, 394, 395, 396, 397, 398, 399, 400, 401, 402, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413, 414, 415, 416, 417, 418, 419, 420, 421, 422, 423, 424, 425, 426, 427, 428, 429, 430, 431, 432, 433, 434, 435, 436, 437, 438, 439, 440, 441, 442, 443, 444, 445, 446, 447, 448, 449, 450, 451, 452, 453, 454, 455, 456, 457, 458, 459, 460, 461, 462, 463, 464, 465, 466, 467, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477, 478, 479, 480, 481, 482, 483, 484, 485, 486, 487, 488, 489, 490, 491, 492, 493, 494, 495, 496, 497, 498, 499, 500, 501, 502, 255)
_V2_ROWMASKS = (  # rot4: row i of the GF(2) matrix that maps a code word
    16777220, 2852126720, 65536, 131072, 262144, 2048, 1, 2, 4, 2818572288, 67174400, 524288, 4096, 8192, 16384, 8, 268435520, 2684354560, 1048576, 2097152, 4194304, 32768, 16, 32, 64, 2147483648, 1074790400, 8388608, 256, 512, 1024, 128)
_V2_DESIGN = (  # the decode program: shifted copies of the word, masked and xored into the 4 outputs
    {'shifts': {'w10': ('W', 10), 'a4': ('L', 4), 'a6': ('L', 6), 'r2': ('R', 2)}, 'outputs': [[('w', 2176876992)], [('w10', 2176876992)], [('a4', 2176876992)], [('a6', 2176876992), ('r2', 2176876992)]]})
ENG_V2_PTX_ROT4 = gl.constexpr("""
{
.reg .b32 t, u, w, w10, a4, a6, r2;
.reg .b16 sl, sh;
.reg .b32 s0, s1;
mov.b32 {sl, sh}, $24;
mov.b32 s0, {sl, sl};
mov.b32 s1, {sh, sh};
mov.b32 w, $8;
shf.l.wrap.b32 w10, w, w, 10;
shl.b32 a4, w, 4;
shl.b32 a6, w, 6;
shr.u32 r2, w, 2;
and.b32 t, w, 0x81c081c0;
mul.rn.bf16x2 $0, t, s0;
and.b32 t, w10, 0x81c081c0;
mul.rn.bf16x2 $2, t, s0;
and.b32 t, a4, 0x81c081c0;
mul.rn.bf16x2 $4, t, s0;
xor.b32 t, a6, r2;
and.b32 t, t, 0x81c081c0;
mul.rn.bf16x2 $6, t, s0;
mov.b32 w, $10;
shf.l.wrap.b32 w10, w, w, 10;
shl.b32 a4, w, 4;
shl.b32 a6, w, 6;
shr.u32 r2, w, 2;
and.b32 t, w, 0x81c081c0;
mul.rn.bf16x2 $1, t, s1;
and.b32 t, w10, 0x81c081c0;
mul.rn.bf16x2 $3, t, s1;
and.b32 t, a4, 0x81c081c0;
mul.rn.bf16x2 $5, t, s1;
xor.b32 t, a6, r2;
and.b32 t, t, 0x81c081c0;
mul.rn.bf16x2 $7, t, s1;
}
""")
ENG_V2_SCALE_PTX = gl.constexpr("""
{
.reg .b32 t;
and.b32 t, $4, 0x00FF00FF;
mad.lo.u32 $0, t, 16, 0x70007000;
and.b32 t, $4, 0xFF00FF00;
shr.u32 t, t, 4;
or.b32 $1, t, 0x70007000;
and.b32 t, $5, 0x00FF00FF;
mad.lo.u32 $2, t, 16, 0x70007000;
and.b32 t, $5, 0xFF00FF00;
shr.u32 t, t, 4;
or.b32 $3, t, 0x70007000;
}
""")


def _v2_tables(device):
    t = torch.tensor(_V2_E5M3, dtype=torch.int32, device=device)
    return t & 0xFF, ((t >> 8) & 1).bool(), ((t >> 9) & 1).bool()


def _v2_parity(x):
    x = x ^ (x >> 16)
    x = x ^ (x >> 8)
    x = x ^ (x >> 4)
    x = x ^ (x >> 2)
    x = x ^ (x >> 1)
    return x & 1


def _v2_fold(packed, sf):
    """The E5M3 scale folds on natural codes uint8 [..., K/2]: a group with a +-0 scale gets its magnitudes cleared
    (sign kept, xor the scale's sign), a group with a negative scale its code signs flipped."""
    _, flip, clear = _v2_tables(packed.device)
    b = sf.contiguous().view(torch.uint8).long()
    g = packed.contiguous().view(*packed.shape[:-1], -1, 8)
    mask = torch.where(flip[b], 0x88, 0x00) & 0xFF
    keep = torch.where(clear[b], 0x88, 0xFF)
    g = (g & keep.unsqueeze(-1).to(torch.uint8)) ^ mask.unsqueeze(-1).to(torch.uint8)
    return g.reshape(packed.shape).contiguous()


def _v2_encode_codes(packed, sf):
    """Natural codes uint8 [..., K/2] -> v2 code bytes: the folds, then each 32-bit word mapped by the invertible
    GF(2) matrix _V2_ROWMASKS."""
    words = _v2_fold(packed, sf).view(torch.int32)
    out = torch.zeros_like(words)
    for i, m in enumerate(_V2_ROWMASKS):
        out |= _v2_parity(words & (m - (1 << 32) if m >= 1 << 31 else m)) << i
    return out.view(torch.uint8).view(packed.shape)


def _v2_encode_scales_tm(sf_tm):
    """Tile-major e4m3 scales [..., BN, 16] -> E5M3 bytes, row r's 4 bytes per q = [g0(r), g1(r), g0(r+8), g1(r+8)]
    and row r + 8's = [g2(r), g3(r), g2(r+8), g3(r+8)]."""
    code, _, _ = _v2_tables(sf_tm.device)
    b = code[sf_tm.contiguous().view(torch.uint8).long()].to(torch.uint8)
    *lead, bn, nb = b.shape
    assert bn % 16 == 0 and nb == 16
    x = b.view(*lead, bn // 16, 2, 8, 4, 4)
    r, r8 = x[..., 0, :, :, :], x[..., 1, :, :, :]
    wa = torch.stack((r[..., 0], r[..., 1], r8[..., 0], r8[..., 1]), dim=-1)
    wb = torch.stack((r[..., 2], r[..., 3], r8[..., 2], r8[..., 3]), dim=-1)
    return torch.stack((wa, wb), dim=-4).reshape(b.shape).contiguous()


def _v2_decode_words(words):
    """The kernel's decode program on the host: the 4 output words of each code word."""
    d = _V2_DESIGN
    var = {"w": words}
    for name, (kind, k) in d["shifts"].items():
        if kind == "L":
            var[name] = words << k
        elif kind == "R":
            var[name] = (words >> k) & ((1 << (32 - k)) - 1)
        else:
            var[name] = (words << k) | ((words >> (32 - k)) & ((1 << k) - 1))
    outs = []
    for terms in d["outputs"]:
        o = torch.zeros_like(words)
        for name, mask in terms:
            o ^= var[name] & (mask - (1 << 32) if mask >= 1 << 31 else mask)
        outs.append(o)
    return outs


def _v2_placed_bf16(nib):
    return ((nib >> 3) & 1) << 15 | ((nib >> 2) & 1) << 8 | ((nib >> 1) & 1) << 7 | (nib & 1) << 6


def _v2_bf16_mul(a_bits, b_bits):
    a = (a_bits.to(torch.int32) << 16).view(torch.float32)
    b = (b_bits.to(torch.int32) << 16).view(torch.float32)
    return (a * b).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF


def _v2_same_bf16(x, y):
    nan_x = ((x & 0x7F80) == 0x7F80) & ((x & 0x7F) != 0)
    nan_y = ((y & 0x7F80) == 0x7F80) & ((y & 0x7F) != 0)
    return torch.where(nan_x | nan_y, nan_x & nan_y, x == y)


def _v2_check(codes_nat, sf_nat, codes_v2):
    """Every weight of one matrix: the v2 integer program and E5M3 scale decode, multiplied as mul.rn.bf16x2 does,
    against today's decode (Marlin placement x bf16(e4m3 * 2^119)), bit for bit. Returns the mismatch count."""
    rows = codes_nat.shape[0]
    code_tab, _, _ = _v2_tables(codes_nat.device)
    b = sf_nat.contiguous().view(torch.uint8).long()
    ref_s = (sf_nat.float() * 2.0 ** 119).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    new_s = ((code_tab[b] << 4) | 0x7000) & 0xFFFF
    nat = codes_nat.contiguous().view(torch.int32).view(rows, -1)
    outs = _v2_decode_words(codes_v2.contiguous().view(torch.int32).view(rows, -1))
    bad = 0
    for r in range(4):
        for h in range(2):
            c = 2 * r + h
            ref = _v2_bf16_mul(_v2_placed_bf16((nat >> (4 * c)) & 0xF), ref_s.repeat_interleave(2, dim=1))
            got = _v2_bf16_mul((outs[r] >> (16 * h)) & 0xFFFF, new_s.repeat_interleave(2, dim=1))
            bad += int((~_v2_same_bf16(ref, got)).sum())
    return bad


def _v2_repack(codes_nat, sf_nat):
    """One natural NVFP4 matrix -> the v2 tile-major copies (codes [rows/BN, KB, BN, BK/2], scale bytes
    [rows/BN, KB, BN, BK/16]) at today's tile-major addresses; raises unless every weight decodes bit-identically."""
    rows, half_k = codes_nat.shape
    kb = 2 * half_k // BK
    cv = _v2_encode_codes(codes_nat, sf_nat)
    bad = _v2_check(codes_nat, sf_nat, cv)
    if bad:
        raise RuntimeError(f"rot4 repack: {bad} weights decode differently")
    c = cv.view(rows // BN, BN, kb, BK // 2).permute(0, 2, 1, 3).contiguous()
    sm = sf_nat.contiguous().view(torch.uint8).view(rows // BN, BN, kb, BK // 16).permute(0, 2, 1, 3).contiguous()
    return c, _v2_encode_scales_tm(sm)


def engine_prepare(weights):
    """Prepare-time copies: the gate/up-paired W13 and W2 of the local experts, rot4-encoded (exact, checked on every
    weight), and their 5-bit scale planes when every row's scales fit. mk_experts reads the same copies."""
    L = LOCAL_EXPERTS
    gu = _gu_rows(weights["w13"].shape[1] // 2).to(weights["w13"].device)
    c13, s13, c2, s2 = [], [], [], []
    for e in range(L):
        c, sc = _v2_repack(weights["w13"][e][gu], weights["w13_sf"][e][gu])
        c13.append(c)
        s13.append(sc)
        c, sc = _v2_repack(weights["w2"][e], weights["w2_sf"][e])
        c2.append(c)
        s2.append(sc)
    out = {"v2_design": "rot4", "v2_w13g": (torch.stack(c13), torch.stack(s13)), "v2_w2": (torch.stack(c2), torch.stack(s2))}
    p13, p2 = _s5_encode(out["v2_w13g"][1].flatten(0, 1)), _s5_encode(out["v2_w2"][1].flatten(0, 1))
    if p13 is not None and p2 is not None:  # the 5-bit scale planes (exact, or not at all)
        out["s5_13"], out["s5_2"] = p13, p2
    return out


_V2_SL = gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=32, rank=2)
_V2_DESCS = {}


def _v2_descs(codes, scales):
    """TMA descriptors over v2 codes [blocks * 64, 32] int32 and v2 scale words [blocks * 64, 4] int32."""
    key = (codes.data_ptr(), scales.data_ptr())
    if key not in _V2_DESCS:
        _V2_DESCS[key] = (_GTD.from_tensor(codes.view(torch.int32).reshape(-1, 32), [64, 32], TMA_W_LAYOUT),
                          _GTD.from_tensor(scales.view(torch.int32).reshape(-1, 4), [64, 4], _V2_SL))
    return _V2_DESCS[key]


# v2 scale words [BN rows, 4 (q)]: rows r and r + 8 in one thread's registers
ENG_LSW = gl.constexpr(gl.DistributedLinearLayout(
    reg_bases=[[8, 0]],
    lane_bases=[[0, 1], [0, 2], [1, 0], [2, 0], [4, 0]],
    warp_bases=[[16, 0], [32, 0]], block_bases=[], shape=[64, 4]))


@gluon.jit
def _v2_rows2(sg, BN: gl.constexpr):
    """[BN / 16, 8, 4] -> [BN, 4, 2]: the same value for rows r and r + 8 and both words of the chunk."""
    sr = gl.reshape(gl.permute(gl.join(sg, sg), (0, 3, 1, 2)), [BN, 4])
    return gl.join(sr, sr)


@gluon.jit
def _v2_scale_pairs4(sw, BN: gl.constexpr):
    """v2 scale words [BN, 4] -> the four groups' bf16x2 pair registers, each int32 [BN, 4, 2]."""
    wa, wb = gl.split(gl.permute(gl.reshape(sw, [BN // 16, 2, 8, 4]), (0, 2, 3, 1)))
    s0, s1, s2, s3 = gl.inline_asm_elementwise(ENG_V2_SCALE_PTX, "=r,=r,=r,=r,r,r", [wa, wb],
                                               dtype=(gl.int32, gl.int32, gl.int32, gl.int32), is_pure=True, pack=1)
    return _v2_rows2(s0, BN), _v2_rows2(s1, BN), _v2_rows2(s2, BN), _v2_rows2(s3, BN)


# ENG5_S5: one int32 / byte per consumer thread (pr, q) of the scale planes: q in lanes 0-1, pr % 8 in lanes 2-4,
# pr // 8 in the warps (the rows r = 16 (pr // 8) + pr % 8 and r + 8 of ENG_LSW's thread)
ENG_S5L = gl.constexpr(gl.DistributedLinearLayout(
    reg_bases=[], lane_bases=[[0, 1], [0, 2], [1, 0], [2, 0], [4, 0]],
    warp_bases=[[8, 0], [16, 0]], block_bases=[], shape=[32, 4]))
_S5_SL8 = gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=8, rank=2)


def _s5_encode(sc):
    """(ENG5_S5) v2 scale words [tiles, KB, 64, 16] uint8 -> (nibble plane [tiles * KB * 32, 4] int32, high plane
    [tiles * KB * 8, 16] uint8, base words [tiles * 32, 4] int32), or None if a row's codes span more than 31."""
    t, kb, bn, _ = sc.shape
    b = sc.to(torch.int32)
    rho = torch.arange(bn, device=sc.device)
    pos = torch.arange(16, device=sc.device) % 4
    act = (rho - 8 * ((rho % 16) >= 8).long())[:, None] + 8 * (pos >= 2).long()[None, :]  # [64, 16] natural row
    big = torch.full((t, bn), 1 << 20, dtype=torch.int32, device=sc.device)
    vals = b.permute(0, 2, 3, 1).reshape(t, bn * 16, kb).amin(2)  # per (tile, rho, byte): min over the K blocks
    base = big.scatter_reduce(1, act.reshape(1, -1).expand(t, -1).contiguous(), vals, "amin")  # [t, 64]
    off = b - base[:, None, :, None].expand(t, kb, bn, 16).gather(2, act[None, None].expand(t, kb, bn, 16))
    if int(off.min()) < 0 or int(off.max()) > 31:
        return None
    pr = torch.arange(32, device=sc.device)
    r = 16 * (pr // 8) + pr % 8
    oa = off[:, :, r, :].view(t, kb, 32, 4, 4)  # W(r, q) bytes
    ob = off[:, :, r + 8, :].view(t, kb, 32, 4, 4)  # W(r + 8, q) bytes
    sh = torch.arange(4, device=sc.device)
    lo = (((oa & 15) << (8 * sh)) | ((ob & 15) << (8 * sh + 4))).sum(-1)
    hi = (((oa >> 4) << sh) | ((ob >> 4) << (sh + 4))).sum(-1)
    bw = base[:, r].to(torch.int64) * 0x0101 + base[:, r + 8].to(torch.int64) * 0x01010000  # [t, 32] (E5M3 codes
    # reach ~246, so the word overflows int32: build it in int64, store its int32 bit pattern)
    lo = lo.to(torch.int64)
    lo = torch.where(lo >= 1 << 31, lo - (1 << 32), lo).to(torch.int32)  # (int32 bit pattern)
    # exactness: rebuild every word and compare
    lw, hw = lo.to(torch.int64) & 0xFFFFFFFF, hi.to(torch.int64)
    spread = lambda h: ((h & 15) * 0x02040810) & 0x10101010  # noqa: E731
    wa = (((lw & 0x0F0F0F0F) | spread(hw)) + bw[:, None, :, None]) & 0xFFFFFFFF
    wb = ((((lw >> 4) & 0x0F0F0F0F) | spread(hw >> 4)) + bw[:, None, :, None]) & 0xFFFFFFFF
    words = sc.contiguous().view(torch.int32).view(t, kb, bn, 4).to(torch.int64) & 0xFFFFFFFF
    if not (torch.equal(wa, words[:, :, r, :]) and torch.equal(wb, words[:, :, r + 8, :])):
        return None
    return (lo.reshape(t * kb * 32, 4).contiguous(), hi.to(torch.uint8).reshape(t * kb * 8, 16).contiguous(),
            torch.where(bw >= 1 << 31, bw - (1 << 32), bw)[:, :, None].expand(t, 32, 4).to(torch.int32)
            .reshape(t * 32, 4).contiguous())


def _s5_descs(lo, hi, bw):
    """(ENG5_S5) TMA descriptors over the nibble plane, the high plane and the base words."""
    key = (lo.data_ptr(), "s5")
    if key not in _V2_DESCS:
        _V2_DESCS[key] = (_GTD.from_tensor(lo, [32, 4], _V2_SL), _GTD.from_tensor(hi, [8, 16], _S5_SL8),
                          _GTD.from_tensor(bw, [32, 4], _V2_SL))
    return _V2_DESCS[key]


@gluon.jit
def _s5_scale_pairs4(lo_s, hi_s, bw, BN: gl.constexpr):
    """(ENG5_S5) The stage's v2 scale words rebuilt from the planes and the base words -> _v2_scale_pairs4's
    pair registers."""
    lo = lo_s.load(ENG_S5L)
    hi = hi_s.load(ENG_S5L).to(gl.int32)
    wa = ((lo & 0x0F0F0F0F) | (((hi & 15) * 0x02040810) & 0x10101010)) + bw
    wb = (((lo >> 4) & 0x0F0F0F0F) | (((hi >> 4) * 0x02040810) & 0x10101010)) + bw
    wa = gl.reshape(wa, [BN // 16, 8, 4])
    wb = gl.reshape(wb, [BN // 16, 8, 4])
    s0, s1, s2, s3 = gl.inline_asm_elementwise(ENG_V2_SCALE_PTX, "=r,=r,=r,=r,r,r", [wa, wb],
                                               dtype=(gl.int32, gl.int32, gl.int32, gl.int32), is_pure=True, pack=1)
    return _v2_rows2(s0, BN), _v2_rows2(s1, BN), _v2_rows2(s2, BN), _v2_rows2(s3, BN)


@gluon.jit
def _v2_dec(wc, spc, BN: gl.constexpr, a_l: gl.constexpr):
    """rot4 decode of one 64-wide K chunk: words [BN, 4, 2] + the group's pair registers -> the MMA's A operand."""
    w16 = gl.convert_layout(_x8(wc), LW16C)
    s16 = gl.convert_layout(_x8(spc), LW16C)
    t = gl.inline_asm_elementwise(ENG_V2_PTX_ROT4, "=r,=r,=r,=r,=r,=r,=r,=r," + ",".join(["r"] * 32), [w16, s16],
                                  dtype=gl.bfloat16, is_pure=True, pack=16)
    return gl.convert_layout(gl.reshape(gl.permute(t, (0, 2, 5, 4, 1, 3)), [BN, 64]), a_l)


@gluon.jit
def _v2_mma(wc, spc, xb, acc, BN: gl.constexpr, a_l: gl.constexpr, b_l: gl.constexpr, V2M: gl.constexpr):
    """rot4 decode of one 64-wide K chunk and its MMA: wgmma, or (V2M) mma_v2 with the activations loaded in b_l."""
    if V2M:
        return mma_v2(_v2_dec(wc, spc, BN, a_l), xb.permute((1, 0)).load(b_l), acc)
    else:
        return warpgroup_mma(_v2_dec(wc, spc, BN, a_l), xb.permute((1, 0)), acc)


# ---- the v5 kernel: a producer warp, a consumer warpgroup, an NS-stage ring ----
# The decode's A fragments come in a fixed K order k' = 32 w + 16 b3 + 8 b2 + 2 q + b0 within each 256-wide K block
# (physical K = 64 q + 8 w + 4 b3 + 2 b2 + b0). Instead of permuting every staged activation block in registers, the
# activations are written ONCE per step in k' order and in sorted-pair row order: W13's input by _e5_pack, W2's input
# by W13's epilogue. Every chunk's activations are then a contiguous [rows, 4096] block, which TMA loads straight into
# the 128-byte-swizzled wgmma B tile. A producer warp claims items, waits on the W13 counter for W2 items, and TMAs
# weights and activations into an NS-stage ring; the consumer warpgroup only waits on mbarriers, decodes and runs
# wgmma (A from registers).


@triton.jit
def _e5_pack(x_ptr, sorted_ptr, local_ptr, nw_ptr, xs_ptr, eps, K: tl.constexpr):
    """Row i of xs = the token row of sorted pair i in k' order per 256 block (the rows come normalized); non-local
    pairs are skipped. Used where the pooler doesn't write k' order (E5_GATHER). nw_ptr and eps are unused: they keep
    the launch signature. PDL: the engine may launch before this grid's wait (its own wait still covers this grid)."""
    tl.extra.cuda.gdc_launch_dependents()
    tl.extra.cuda.gdc_wait()
    i = tl.program_id(0)
    p = tl.load(sorted_ptr + i)
    if tl.load(local_ptr + p) >= 0:
        c = tl.arange(0, K)
        xv = tl.load(x_ptr + (p // 8) * K + c).to(tl.float32)
        cl = c % 256
        dst = (c // 256) * 256 + 32 * ((cl // 8) % 8) + 16 * ((cl // 4) % 2) + 8 * ((cl // 2) % 2) + 2 * (cl // 64) \
            + cl % 2
        tl.store(xs_ptr + i * K + dst, xv.to(tl.bfloat16))


@gluon.jit
def _e5_gdc_wait(NW: gl.constexpr):
    """griddepcontrol.wait on every thread of NW warps (PDL)."""
    L: gl.constexpr = gl.BlockedLayout([1], [32], [NW], [0])
    z = gl.full([32 * NW], 0, gl.int32, layout=L)
    gl.inline_asm_elementwise("griddepcontrol.wait; mov.b32 $0, $1;", "=r,r", [z], dtype=gl.int32, is_pure=False,
                              pack=1)


@gluon.jit
def _e5_fence_global(NW: gl.constexpr):
    """fence.proxy.async.global: generic-proxy global writes (inter, by other CTAs) before async-proxy (TMA) reads."""
    L: gl.constexpr = gl.BlockedLayout([1], [32], [NW], [0])
    z = gl.full([32 * NW], 0, gl.int32, layout=L)
    gl.inline_asm_elementwise("fence.proxy.async.global; mov.b32 $0, $1;", "=r,r", [z], dtype=gl.int32,
                              is_pure=False, pack=1)


@gluon.jit
def _e5_item2(it, n13, chunk_ptr, NI13: gl.constexpr, NI2: gl.constexpr, KS2: gl.constexpr):
    """v5 item -> (chunk slot, weight-tile group, K part of a W2 item (0 for W13), expert, r0, r1)."""
    if it < n13:
        slot = it // NI13
        pr = it % NI13
        kh = 0
    else:
        j = it - n13
        slot = j // (NI2 * KS2)
        pr = (j % (NI2 * KS2)) // KS2
        kh = j % KS2
    return slot, pr, kh, gl.load(chunk_ptr + slot * 4 + 0), gl.load(chunk_ptr + slot * 4 + 1), \
        gl.load(chunk_ptr + slot * 4 + 2)


@gluon.jit
def _e5_item2t(it, n13, nch, chunk_ptr, NI13: gl.constexpr, NI2: gl.constexpr, KS2: gl.constexpr,
               TAIL: gl.constexpr):
    """_e5_item2 plus fq: with ENG5_TAIL, the W2 items of the last TAIL chunks come in 2 * KS2 K parts (fq = 1, kh in
    [0, 2 * KS2)) after the other chunks' W2 items."""
    if TAIL == 0:
        slot, pr, kh, e, r0, r1 = _e5_item2(it, n13, chunk_ptr, NI13, NI2, KS2)
        fq = 0
    else:
        fq = it * 0
        if it < n13:
            slot = it // NI13
            pr = it % NI13
            kh = it * 0
        else:
            j = it - n13
            t0 = nch - gl.minimum(nch, TAIL)  # the first tail chunk
            b = t0 * (NI2 * KS2)
            if j < b:
                slot = j // (NI2 * KS2)
                pr = (j % (NI2 * KS2)) // KS2
                kh = j % KS2
            else:
                j2 = j - b
                slot = t0 + j2 // (NI2 * 2 * KS2)
                pr = (j2 % (NI2 * 2 * KS2)) // (2 * KS2)
                kh = j2 % (2 * KS2)
                fq = it * 0 + 1
        e = gl.load(chunk_ptr + slot * 4 + 0)
        r0 = gl.load(chunk_ptr + slot * 4 + 1)
        r1 = gl.load(chunk_ptr + slot * 4 + 2)
    return slot, pr, kh, e, r0, r1, fq


@gluon.jit
def _e5_gather_rows(x_ptr, r0, nr, k, bar, x_s, s, NB: gl.constexpr, W: gl.constexpr):
    """(ENG5_G2) _e5_gather_x without the token indirection: rows r0 .. r0 + nr of x ([rows, W], k' order) for K
    block k; rows past the chunk are zero-filled. Every lane then arrives on bar without incrementing it."""
    L: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [1, 1], [1, 0])  # one warp: 4 rows x 8 16-byte vectors
    rows = gl.arange(0, NB, layout=gl.SliceLayout(1, L))
    cols = gl.arange(0, 64, layout=gl.SliceLayout(0, L))
    valid = rows < nr
    src = x_ptr + (r0 + rows).to(gl.int64)[:, None] * W + (k * 256 + cols)[None, :]
    m = valid[:, None] & (cols[None, :] < 64)
    for c in gl.static_range(4):
        gcp.async_copy_global_to_shared(x_s.index(s * 4 + c).slice(0, NB, dim=0), src + 64 * c, mask=m)
    gcp.mbarrier_arrive(bar, increment_count=False)


@gluon.jit
def _e5_load_x(dx8, dx16, dx32, row, k, bar, x_s, s, NB: gl.constexpr):
    """The NB-row TMA box (8, 16 or 32 rows) of the activation block (4 x [NB, 64] chunks of K block k) into stage s."""
    for c in gl.static_range(4):
        dst = x_s.index(s * 4 + c).slice(0, NB, dim=0)
        if NB == 8:
            htma.async_copy_global_to_shared(dx8, [row, k * 256 + 64 * c], bar, dst)
        elif NB == 16:
            htma.async_copy_global_to_shared(dx16, [row, k * 256 + 64 * c], bar, dst)
        else:
            htma.async_copy_global_to_shared(dx32, [row, k * 256 + 64 * c], bar, dst)


@gluon.jit
def _e5_gather_x(sorted_ptr, xk_ptr, r0, nr, k, bar, x_s, s, NB: gl.constexpr, H: gl.constexpr):
    """(E5_GATHER) The NB activation rows of K block k gathered by cp.async from the pooler's output, written
    in k' order and token-major ([T, H]): row j is token sorted[r0 + j] // 8, rows past the chunk (j >= nr) are zero.
    Gluon writes through x_s's 128-byte-swizzled layout. Every lane then arrives on bar without incrementing it (the
    ready barriers count 33 arrivals in this mode: the 32 lanes and the producer's expect)."""
    L: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [1, 1], [1, 0])  # one warp: 4 rows x 8 16-byte vectors
    rows = gl.arange(0, NB, layout=gl.SliceLayout(1, L))
    cols = gl.arange(0, 64, layout=gl.SliceLayout(0, L))
    valid = rows < nr
    tok = gl.load(sorted_ptr + r0 + rows, mask=valid, other=0) // 8
    src = xk_ptr + tok[:, None] * H + (k * 256 + cols)[None, :]
    m = valid[:, None] & (cols[None, :] < 64)
    for c in gl.static_range(4):
        gcp.async_copy_global_to_shared(x_s.index(s * 4 + c).slice(0, NB, dim=0), src + 64 * c, mask=m)
    gcp.mbarrier_arrive(bar, increment_count=False)


@gluon.jit
def _e5_stream(is13, wrow, r0, d13w, d13s, d2w, d2s, dx8, dx16, dx32, w_s, s_s, x_s, ready, empty, s, ph,
               k0, nkb, NB: gl.constexpr, KB: gl.constexpr, BN: gl.constexpr, NS: gl.constexpr, TP: gl.constexpr,
               MODE: gl.constexpr, sorted_ptr, xk_ptr, nr, H: gl.constexpr, GATHER: gl.constexpr, kb0, kbn, rot,
               ROT: gl.constexpr, xi_ptr, G2: gl.constexpr, d13h, d2h, sh_s, S5: gl.constexpr):
    """Producer: the item's k-blocks k0 .. k0 + nkb - 1 (a W2 item split over K takes one part) through the ring: per
    stage the TP weight tiles (KB * BN rows apart in the TMA views; S5: codes, nibble plane and high plane) and the NB
    activation rows. MODE 1 issues only the weights (with the stage's whole expect-tx) and MODE 2 only the activations
    of the stages MODE 1 filled: the PDL prologue (weights before the grid-dependency wait)."""
    for ki in range(k0, k0 + nkb):
        if ROT:  # ENG5_KROT: the item's blocks from a per-tile offset
            k = kb0 + (ki - kb0 + rot) % kbn
        else:
            k = ki
        if MODE != 2:
            hmbar.wait(empty.index(s), ph ^ 1)
            fence_async_shared()  # the consumer's generic reads of this stage before the async-proxy refill
            if GATHER and (is13 or G2):  # the activations come by cp.async, not TMA bytes
                hmbar.expect(ready.index(s), TP * (BN * 138 if S5 else BN * 144))  # (S5: 640 B of scales, not 1 KB)
            else:
                hmbar.expect(ready.index(s), TP * (BN * 138 if S5 else BN * 144) + 4 * NB * 128)
            for j in gl.static_range(TP):
                row = wrow + j * (KB * BN) + k * BN
                if is13:
                    htma.async_copy_global_to_shared(d13w, [row, 0], ready.index(s), w_s.index(s * TP + j))
                    if S5:  # ENG5_S5: the stage's nibble plane (row // 2 = stage * 32) and high plane (stage * 8)
                        htma.async_copy_global_to_shared(d13s, [row // 2, 0], ready.index(s), s_s.index(s * TP + j))
                        htma.async_copy_global_to_shared(d13h, [row // 8, 0], ready.index(s), sh_s.index(s * TP + j))
                    else:
                        htma.async_copy_global_to_shared(d13s, [row, 0], ready.index(s), s_s.index(s * TP + j))
                else:
                    htma.async_copy_global_to_shared(d2w, [row, 0], ready.index(s), w_s.index(s * TP + j))
                    if S5:
                        htma.async_copy_global_to_shared(d2s, [row // 2, 0], ready.index(s), s_s.index(s * TP + j))
                        htma.async_copy_global_to_shared(d2h, [row // 8, 0], ready.index(s), sh_s.index(s * TP + j))
                    else:
                        htma.async_copy_global_to_shared(d2s, [row, 0], ready.index(s), s_s.index(s * TP + j))
        if MODE != 1:
            if is13 and GATHER:  # W13's rows from the pooler's output
                _e5_gather_x(sorted_ptr, xk_ptr, r0, nr, k, ready.index(s), x_s, s, NB, H)
            elif GATHER and G2:  # ENG5_G2: W2's inter rows by cp.async, exactly the chunk's
                _e5_gather_rows(xi_ptr, r0, nr, k, ready.index(s), x_s, s, NB, H)
            else:
                _e5_load_x(dx8, dx16, dx32, r0, k, ready.index(s), x_s, s, NB)
                if GATHER:  # the 32 arrivals the gather makes on W13 stages
                    hmbar.arrive(ready.index(s), count=32)
        s += 1
        if s == NS:
            s = 0
            ph ^= 1
    return s, ph


@gluon.jit
def _e5_stream_nb(is13, nr, wrow, r0, d13w, d13s, d2w, d2s, x13_8, x13_16, x13_32, x2_8, x2_16, x2_32, w_s, s_s, x_s,
                  ready, empty, s, ph, k0, nkb, KB: gl.constexpr, BN: gl.constexpr, NS: gl.constexpr,
                  BMAX: gl.constexpr, TP: gl.constexpr, MODE: gl.constexpr, sorted_ptr, xk_ptr, H: gl.constexpr,
                  GATHER: gl.constexpr, kb0, kbn, rot, ROT: gl.constexpr, xi_ptr, G2: gl.constexpr, d13h, d2h, sh_s,
                  S5: gl.constexpr):
    """_e5_stream with the activation box height (8, 16 or 32 rows, at most BMAX <= 32) picked from the item's rows nr
    (called three times under PDL: weights before the wait, their activations, the rest)."""
    if is13:
        if BMAX == 8:  # 8 tokens: no chunk has more than 8 rows
            s, ph = _e5_stream(True, wrow, r0, d13w, d13s, d2w, d2s, x13_8, x13_16, x13_32, w_s, s_s, x_s, ready,
                               empty, s, ph, k0, nkb, 8, KB, BN, NS, TP, MODE, sorted_ptr, xk_ptr, nr, H, GATHER, kb0,
                               kbn, rot, ROT, xi_ptr, G2, d13h, d2h, sh_s, S5)
        elif nr <= 8:
            s, ph = _e5_stream(True, wrow, r0, d13w, d13s, d2w, d2s, x13_8, x13_16, x13_32, w_s, s_s, x_s, ready,
                               empty, s, ph, k0, nkb, 8, KB, BN, NS, TP, MODE, sorted_ptr, xk_ptr, nr, H, GATHER, kb0,
                               kbn, rot, ROT, xi_ptr, G2, d13h, d2h, sh_s, S5)
        elif BMAX == 16:
            s, ph = _e5_stream(True, wrow, r0, d13w, d13s, d2w, d2s, x13_8, x13_16, x13_32, w_s, s_s, x_s, ready,
                               empty, s, ph, k0, nkb, 16, KB, BN, NS, TP, MODE, sorted_ptr, xk_ptr, nr, H, GATHER, kb0,
                               kbn, rot, ROT, xi_ptr, G2, d13h, d2h, sh_s, S5)
        elif nr <= 16:
            s, ph = _e5_stream(True, wrow, r0, d13w, d13s, d2w, d2s, x13_8, x13_16, x13_32, w_s, s_s, x_s, ready,
                               empty, s, ph, k0, nkb, 16, KB, BN, NS, TP, MODE, sorted_ptr, xk_ptr, nr, H, GATHER, kb0,
                               kbn, rot, ROT, xi_ptr, G2, d13h, d2h, sh_s, S5)
        else:  # BMAX == 32
            s, ph = _e5_stream(True, wrow, r0, d13w, d13s, d2w, d2s, x13_8, x13_16, x13_32, w_s, s_s, x_s, ready,
                               empty, s, ph, k0, nkb, 32, KB, BN, NS, TP, MODE, sorted_ptr, xk_ptr, nr, H, GATHER, kb0,
                               kbn, rot, ROT, xi_ptr, G2, d13h, d2h, sh_s, S5)
    else:
        if BMAX == 8:  # 8 tokens: no chunk has more than 8 rows
            s, ph = _e5_stream(False, wrow, r0, d13w, d13s, d2w, d2s, x2_8, x2_16, x2_32, w_s, s_s, x_s, ready,
                               empty, s, ph, k0, nkb, 8, KB, BN, NS, TP, MODE, sorted_ptr, xk_ptr, nr, H, GATHER, kb0,
                               kbn, rot, ROT, xi_ptr, G2, d13h, d2h, sh_s, S5)
        elif nr <= 8:
            s, ph = _e5_stream(False, wrow, r0, d13w, d13s, d2w, d2s, x2_8, x2_16, x2_32, w_s, s_s, x_s, ready,
                               empty, s, ph, k0, nkb, 8, KB, BN, NS, TP, MODE, sorted_ptr, xk_ptr, nr, H, GATHER, kb0,
                               kbn, rot, ROT, xi_ptr, G2, d13h, d2h, sh_s, S5)
        elif BMAX == 16:
            s, ph = _e5_stream(False, wrow, r0, d13w, d13s, d2w, d2s, x2_8, x2_16, x2_32, w_s, s_s, x_s, ready,
                               empty, s, ph, k0, nkb, 16, KB, BN, NS, TP, MODE, sorted_ptr, xk_ptr, nr, H, GATHER, kb0,
                               kbn, rot, ROT, xi_ptr, G2, d13h, d2h, sh_s, S5)
        elif nr <= 16:
            s, ph = _e5_stream(False, wrow, r0, d13w, d13s, d2w, d2s, x2_8, x2_16, x2_32, w_s, s_s, x_s, ready,
                               empty, s, ph, k0, nkb, 16, KB, BN, NS, TP, MODE, sorted_ptr, xk_ptr, nr, H, GATHER, kb0,
                               kbn, rot, ROT, xi_ptr, G2, d13h, d2h, sh_s, S5)
        else:  # BMAX == 32
            s, ph = _e5_stream(False, wrow, r0, d13w, d13s, d2w, d2s, x2_8, x2_16, x2_32, w_s, s_s, x_s, ready,
                               empty, s, ph, k0, nkb, 32, KB, BN, NS, TP, MODE, sorted_ptr, xk_ptr, nr, H, GATHER, kb0,
                               kbn, rot, ROT, xi_ptr, G2, d13h, d2h, sh_s, S5)
    return s, ph


@gluon.jit
def _e5_producer(meta_ptr, chunk_ptr, d13w, d13s, d2w, d2s, x13_8, x13_16, x13_32, x2_8, x2_16, x2_32,
                 w_s, s_s, x_s, ready, empty, it_s, it_ready, it_empty,
                 NT13: gl.constexpr, NT2: gl.constexpr, KB: gl.constexpr, BN: gl.constexpr, NS: gl.constexpr,
                 NI: gl.constexpr, BMAX: gl.constexpr, TP: gl.constexpr, KS2: gl.constexpr, sorted_ptr, xk_ptr,
                 H: gl.constexpr, GATHER: gl.constexpr, TAIL: gl.constexpr, ROT: gl.constexpr, xi_ptr,
                 G2: gl.constexpr, d13h, d2h, sh_s, S5: gl.constexpr, db13, db2, bw_s, bw_ready):
    """The producer warp: claims items from the queue (meta[1]), publishes each through the item ring (it_s), and
    streams its stages. A W2 item first waits for its chunk's W13 count (acquire) and fences for the async proxy. The
    first item's weight stages go out before griddepcontrol.wait (PDL): the weights don't depend on earlier grids."""
    LI: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, 1], [1, 0])
    NI13: gl.constexpr = NT13 // TP  # items (TP weight tiles each) per chunk
    NI2: gl.constexpr = NT2 // TP
    nch = gl.load(meta_ptr)
    n13 = nch * NI13
    total = n13 + nch * NI2 * KS2
    if TAIL > 0:  # ENG5_TAIL: the last TAIL chunks' W2 items come in 2 * KS2 parts
        total += gl.minimum(nch, TAIL) * (NI2 * KS2)
    zero = nch * 0  # an int32 zero (loop-carried values must start as tensors)
    s = zero
    ph = zero
    ii = 0
    iph = 0
    pre = zero  # k-blocks of the first item whose weights went out before the grid-dependency wait
    it = gl.atomic_add(meta_ptr + 1, 1, sem="relaxed")
    # (the route's kernel never triggers, so it has completed; the weights are constant)
    if it < n13:
        slot, pr, kh, e, r0, r1, fq = _e5_item2t(it, n13, nch, chunk_ptr, NI13, NI2, KS2, TAIL)
        kb0 = zero  # ENG5_KROT
        kbn = zero + KB
        rot = pr % KB
        s, ph = _e5_stream_nb(True, r1 - r0, ((e * NT13 + pr * TP) * KB) * BN, r0, d13w, d13s, d2w, d2s, x13_8,
                              x13_16, x13_32, x2_8, x2_16, x2_32, w_s, s_s, x_s, ready, empty, s,
                              ph, 0, NS, KB, BN, NS, BMAX, TP, 1, sorted_ptr, xk_ptr, H, GATHER, kb0=kb0, kbn=kbn,
                              rot=rot, ROT=ROT, xi_ptr=xi_ptr, G2=G2, d13h=d13h, d2h=d2h, sh_s=sh_s, S5=S5)
        pre = zero + NS
    _e5_gdc_wait(1)  # the pack's activations (and through it the pooler's) from here on
    while it < total:
        hmbar.wait(it_empty.index(ii), iph ^ 1)
        iw = ii  # this item's ring slot (S5: its base words land there)
        it_s.index(ii).store(gl.full([1, 32], it, gl.int32, layout=LI))
        hmbar.arrive(it_ready.index(ii), count=1)
        ii += 1
        if ii == NI:
            ii = 0
            iph ^= 1
        slot, pr, kh, e, r0, r1, fq = _e5_item2t(it, n13, nch, chunk_ptr, NI13, NI2, KS2, TAIL)
        is13 = it < n13
        if S5:  # the item's rows' base words, on its ring slot's barrier
            hmbar.expect(bw_ready.index(iw), 512)
            if is13:
                htma.async_copy_global_to_shared(db13, [(e * NT13 + pr * TP) * 32, 0], bw_ready.index(iw),
                                                 bw_s.index(iw))
            else:
                htma.async_copy_global_to_shared(db2, [(e * NT2 + pr * TP) * 32, 0], bw_ready.index(iw),
                                                 bw_s.index(iw))
        if is13:
            k0 = 0
            nkb = KB
            wrow = ((e * NT13 + pr * TP) * KB) * BN
        else:
            k0 = kh * (KB // KS2)
            nkb = KB // KS2
            if fq:  # ENG5_TAIL: a half-size W2 item
                k0 = kh * (KB // (2 * KS2))
                nkb = KB // (2 * KS2)
            wrow = ((e * NT2 + pr * TP) * KB) * BN
            seen = gl.atomic_add(meta_ptr + 2 + slot, 0, sem="acquire")
            while seen < NI13:  # the chunk's inter rows (W13 items claimed earlier, by running CTAs)
                seen = gl.atomic_add(meta_ptr + 2 + slot, 0, sem="acquire")
            _e5_fence_global(1)
        kb0 = k0  # ENG5_KROT: the item's K range, walked from a per-tile offset
        kbn = nkb
        rot = pr % nkb
        if pre > 0:  # the activations of the stages whose weights went out before the wait
            _e5_stream_nb(is13, r1 - r0, wrow, r0, d13w, d13s, d2w, d2s, x13_8, x13_16, x13_32, x2_8, x2_16,
                          x2_32, w_s, s_s, x_s, ready, empty, zero, zero, zero, pre, KB, BN, NS, BMAX, TP, 2, sorted_ptr, xk_ptr, H, GATHER, kb0=kb0, kbn=kbn, rot=rot, ROT=ROT, xi_ptr=xi_ptr, G2=G2, d13h=d13h, d2h=d2h, sh_s=sh_s, S5=S5)
            k0 = pre
            nkb = KB - pre
            pre = zero
        s, ph = _e5_stream_nb(is13, r1 - r0, wrow, r0, d13w, d13s, d2w, d2s, x13_8, x13_16, x13_32, x2_8,
                              x2_16, x2_32, w_s, s_s, x_s, ready, empty, s, ph, k0, nkb, KB, BN, NS, BMAX, TP,
                              0, sorted_ptr, xk_ptr, H, GATHER, kb0=kb0, kbn=kbn, rot=rot, ROT=ROT, xi_ptr=xi_ptr, G2=G2, d13h=d13h, d2h=d2h, sh_s=sh_s, S5=S5)
        it = gl.atomic_add(meta_ptr + 1, 1, sem="relaxed")
    hmbar.wait(it_empty.index(ii), iph ^ 1)  # end of work
    it_s.index(ii).store(gl.full([1, 32], -1, gl.int32, layout=LI))
    hmbar.arrive(it_ready.index(ii), count=1)


@gluon.jit
def _e5_epi(acc, is13, tile, kh, e, r0, r1, sorted_ptr, gs13_ptr, gs2_ptr, inter_ptr, y_ptr, ssq_ptr, eps,
            I: gl.constexpr, H: gl.constexpr, BN: gl.constexpr, BM: gl.constexpr, PSQ: gl.constexpr,
            mma: gl.constexpr, KS2: gl.constexpr, fq=0, zt=0, TAIL: gl.constexpr = 0):
    """Consumer epilogue of one weight tile: W13 (SiLU, inter in W2's k' order, packed rows) or W2 (BF16 y rows)."""
    n_o = gl.arange(0, BN, layout=gl.SliceLayout(1, mma))
    m_o = gl.arange(0, BM, layout=gl.SliceLayout(0, mma))
    ro = r0 + m_o
    rv = ro < r1
    if is13:
        y = acc * (gl.load(gs13_ptr + e) * ACC_BIAS)
        if PSQ:
            sq_t = gl.load(ssq_ptr + gl.load(sorted_ptr + ro, mask=rv, other=0) // 8, mask=rv, other=0.0)
            y = y * gl.expand_dims(gl.rsqrt(sq_t / H + eps), 0)
        rows2 = gl.expand_dims(n_o, 1) + gl.expand_dims(m_o * 0, 0)
        ro2 = gl.expand_dims(ro, 0) + gl.expand_dims(n_o * 0, 1)
        msk2 = gl.expand_dims(rv, 0) & gl.expand_dims(n_o >= 0, 1)
        hg, hu = _gu_split(y, BN, BM)
        rg, _ru = _gu_split(rows2, BN, BM)
        pg, _pu = _gu_split(ro2, BN, BM)
        mg, _mu = _gu_split(msk2.to(gl.int32), BN, BM)
        hg = hg.to(gl.bfloat16).to(gl.float32)
        hu = hu.to(gl.bfloat16).to(gl.float32)
        v = (hg / (1.0 + gl.exp(-hg))).to(gl.bfloat16).to(gl.float32) * hu
        col = tile * (BN // 2) + (rg // 16) * 8 + rg % 8  # inter column, stored in W2's k' order, packed rows
        cl = col % 256
        dst = (col // 256) * 256 + 32 * ((cl // 8) % 8) + 16 * ((cl // 4) % 2) + 8 * ((cl // 2) % 2) \
            + 2 * (cl // 64) + cl % 2
        gl.store(inter_ptr + pg * I + dst, v.to(gl.bfloat16), mask=mg != 0)
        if TAIL > 0:
            if zt:  # ENG5_TAIL: 64 floats of each pair's [KS2, H] y row (the chunk's 128 items cover it)
                pz = gl.load(sorted_ptr + ro, mask=rv, other=0)
                zptr = y_ptr + gl.expand_dims(pz, 0) * (KS2 * H) + tile * BN + gl.expand_dims(n_o, 1)
                gl.store(zptr, gl.zeros([BN, BM], gl.float32, layout=mma),
                         mask=gl.expand_dims(rv, 0) & gl.expand_dims(n_o >= 0, 1))
    else:
        y = acc * (gl.load(gs2_ptr + e) * ACC_BIAS)
        pair_o = gl.load(sorted_ptr + ro, mask=rv, other=0)
        if KS2 > 1:  # FP32 part [pair, K part, H]; the finalize sums the parts and rounds to BF16 (W2_KS's form)
            if fq:  # ENG5_TAIL: K part kh of 2 * KS2, added into part kh // 2 (zeroed; two adds into a zero are exact)
                optr = y_ptr + gl.expand_dims(pair_o, 0) * (KS2 * H) + (kh // 2) * H \
                    + gl.expand_dims(tile * BN + n_o, 1)
                gl.atomic_add(optr, y, mask=gl.expand_dims(rv, 0) & gl.expand_dims(n_o >= 0, 1), sem="relaxed")
            else:
                optr = y_ptr + gl.expand_dims(pair_o, 0) * (KS2 * H) + kh * H + gl.expand_dims(tile * BN + n_o, 1)
                gl.store(optr, y, mask=gl.expand_dims(rv, 0) & gl.expand_dims(n_o >= 0, 1))
        else:
            optr = y_ptr + gl.expand_dims(pair_o, 0) * H + gl.expand_dims(tile * BN + n_o, 1)
            gl.store(optr, y.to(gl.bfloat16), mask=gl.expand_dims(rv, 0) & gl.expand_dims(n_o >= 0, 1))


@gluon.jit
def _e5_kblock(w_s, s_s, x_s, s, j, acc, BN: gl.constexpr, BM: gl.constexpr, a_l: gl.constexpr, TP: gl.constexpr,
               b_l: gl.constexpr, V2M: gl.constexpr, bw, sh4, S5: gl.constexpr):
    """Consumer: weight tile j of ring stage s (its 4 K chunks of 64) into acc."""
    wq = gl.convert_layout(gl.reshape(w_s.index(s * TP + j).load(L2W), [BN, 4, 8]), L3)
    q0, q1, q2, q3 = _wsplit4(wq, BN)
    if S5:  # the exact v2 scale words from the 5-bit planes and the rows' base words
        p0, p1, p2, p3 = _s5_scale_pairs4(s_s.index(s * TP + j), sh4.index(s * TP + j), bw, BN)
    else:
        p0, p1, p2, p3 = _v2_scale_pairs4(s_s.index(s * TP + j).load(ENG_LSW), BN)
    acc = _v2_mma(q0, p0, x_s.index(s * 4 + 0).slice(0, BM, dim=0), acc, BN, a_l, b_l, V2M)
    acc = _v2_mma(q1, p1, x_s.index(s * 4 + 1).slice(0, BM, dim=0), acc, BN, a_l, b_l, V2M)
    acc = _v2_mma(q2, p2, x_s.index(s * 4 + 2).slice(0, BM, dim=0), acc, BN, a_l, b_l, V2M)
    acc = _v2_mma(q3, p3, x_s.index(s * 4 + 3).slice(0, BM, dim=0), acc, BN, a_l, b_l, V2M)
    return acc


@gluon.jit
def _e5_tile(it, n13, slot, pr, kh, e, r0, r1, sorted_ptr, gs13_ptr, gs2_ptr, inter_ptr, y_ptr, ssq_ptr, eps,
             w_s, s_s, x_s, ready, empty, s, ph, I: gl.constexpr, H: gl.constexpr, BN: gl.constexpr,
             KB: gl.constexpr, NS: gl.constexpr, BM: gl.constexpr, PSQ: gl.constexpr, TP: gl.constexpr,
             KS2: gl.constexpr, GATHER: gl.constexpr, fq, zt, TAIL: gl.constexpr, bw, sh4, S5: gl.constexpr):
    """Consumer: one item (TP weight tiles of one chunk) at BM rows; returns the ring position after its KB blocks.
    The stage is released by thread 0 after the block's last wgmma; wgmma is warpgroup-collective (.sync.aligned),
    so every consumer warp has issued it after its own reads of the stage (Triton adds a partition barrier anyway)."""
    V2M: gl.constexpr = BM <= 16  # mma_v2 for items of at most 16 rows (no warpgroup wait), wgmma at 32
    mma: gl.constexpr = MMA_L if V2M else ENG_MMA3_32
    a_l: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=2)
    b_l: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mma, k_width=2)
    is13 = it < n13
    acc0 = gl.zeros([BN, BM], gl.float32, layout=mma)
    if TP == 2:
        acc1 = gl.zeros([BN, BM], gl.float32, layout=mma)
    if is13:
        nkb = KB
    else:
        nkb = KB // KS2
        if fq:  # ENG5_TAIL: a half-size W2 item
            nkb = KB // (2 * KS2)
    for k in range(nkb):
        hmbar.wait(ready.index(s), ph)
        if GATHER:  # cp.async writes are generic-proxy; wgmma reads in the async proxy
            fence_async_shared()
        acc0 = _e5_kblock(w_s, s_s, x_s, s, 0, acc0, BN, BM, a_l, TP, b_l, V2M, bw, sh4, S5)
        if TP == 2:
            acc1 = _e5_kblock(w_s, s_s, x_s, s, 1, acc1, BN, BM, a_l, TP, b_l, V2M, bw, sh4, S5)
        hmbar.arrive(empty.index(s), count=1)
        s += 1
        if s == NS:
            s = 0
            ph ^= 1
    _e5_epi(acc0, is13, pr * TP, kh, e, r0, r1, sorted_ptr, gs13_ptr, gs2_ptr, inter_ptr, y_ptr, ssq_ptr, eps,
            I, H, BN, BM, PSQ, mma, KS2, fq, zt, TAIL)
    if TP == 2:
        _e5_epi(acc1, is13, pr * TP + 1, kh, e, r0, r1, sorted_ptr, gs13_ptr, gs2_ptr, inter_ptr, y_ptr, ssq_ptr,
                eps, I, H, BN, BM, PSQ, mma, KS2, fq, zt, TAIL)
    return s, ph


@gluon.jit
def _e5_consumer(meta_ptr, chunk_ptr, sorted_ptr, gs13_ptr, gs2_ptr, inter_ptr, y_ptr, ssq_ptr, eps,
                 w_s, s_s, x_s, ready, empty, it_s, it_ready, it_empty,
                 I: gl.constexpr, H: gl.constexpr, NT13: gl.constexpr, NT2: gl.constexpr, KB: gl.constexpr,
                 BN: gl.constexpr, NS: gl.constexpr, NI: gl.constexpr, BMAX: gl.constexpr, PSQ: gl.constexpr,
                 TP: gl.constexpr, KS2: gl.constexpr, GATHER: gl.constexpr, TAIL: gl.constexpr, sh4, bw_s, bw_ready,
                 S5: gl.constexpr):
    """The consumer warpgroup: takes items from the item ring, runs each (decode + MMA per stage, then the epilogue)
    and, after a W13 item, counts it on its chunk (release) for the W2 items waiting on it."""
    LI: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0])
    _e5_gdc_wait(4)  # the earlier grids' outputs (the pooler's sums of squares) after the wait
    NI13: gl.constexpr = NT13 // TP
    NI2: gl.constexpr = NT2 // TP
    n13 = gl.load(meta_ptr) * NI13
    bw = gl.zeros([32, 4], gl.int32, layout=ENG_S5L)  # (S5: the item's base words)
    s = 0
    ph = 0
    ii = 0
    iph = 0
    nch = n13 // NI13
    hmbar.wait(it_ready.index(ii), iph)
    it = gl.max(gl.max(it_s.index(ii).load(LI), axis=1), axis=0)
    if S5:  # the item's base words (the producer's TMA on the item ring)
        if it >= 0:
            hmbar.wait(bw_ready.index(ii), iph)
            bw = bw_s.index(ii).load(ENG_S5L)
    gl.barrier()
    hmbar.arrive(it_empty.index(ii), count=1)
    while it >= 0:
        slot, pr, kh, e, r0, r1, fq = _e5_item2t(it, n13, nch, chunk_ptr, NI13, NI2, KS2, TAIL)
        if TAIL > 0:  # the W13 items of a tail chunk zero its y parts
            zt = (it < n13) & (slot >= nch - gl.minimum(nch, TAIL))
        else:
            zt = 0
        nr = r1 - r0
        if BMAX == 8:  # 8 tokens: no chunk has more than 8 rows
            s, ph = _e5_tile(it, n13, slot, pr, kh, e, r0, r1, sorted_ptr, gs13_ptr, gs2_ptr, inter_ptr, y_ptr,
                             ssq_ptr, eps, w_s, s_s, x_s, ready, empty, s, ph, I, H, BN, KB, NS, 8, PSQ, TP, KS2,
                             GATHER, fq, zt, TAIL, bw, sh4, S5)
        elif nr <= 8:
            s, ph = _e5_tile(it, n13, slot, pr, kh, e, r0, r1, sorted_ptr, gs13_ptr, gs2_ptr, inter_ptr, y_ptr,
                             ssq_ptr, eps, w_s, s_s, x_s, ready, empty, s, ph, I, H, BN, KB, NS, 8, PSQ, TP, KS2,
                             GATHER, fq, zt, TAIL, bw, sh4, S5)
        elif BMAX == 16:
            s, ph = _e5_tile(it, n13, slot, pr, kh, e, r0, r1, sorted_ptr, gs13_ptr, gs2_ptr, inter_ptr, y_ptr,
                             ssq_ptr, eps, w_s, s_s, x_s, ready, empty, s, ph, I, H, BN, KB, NS, 16, PSQ, TP, KS2,
                             GATHER, fq, zt, TAIL, bw, sh4, S5)
        elif nr <= 16:
            s, ph = _e5_tile(it, n13, slot, pr, kh, e, r0, r1, sorted_ptr, gs13_ptr, gs2_ptr, inter_ptr, y_ptr,
                             ssq_ptr, eps, w_s, s_s, x_s, ready, empty, s, ph, I, H, BN, KB, NS, 16, PSQ, TP, KS2,
                             GATHER, fq, zt, TAIL, bw, sh4, S5)
        else:  # BMAX == 32
            s, ph = _e5_tile(it, n13, slot, pr, kh, e, r0, r1, sorted_ptr, gs13_ptr, gs2_ptr, inter_ptr, y_ptr,
                             ssq_ptr, eps, w_s, s_s, x_s, ready, empty, s, ph, I, H, BN, KB, NS, 32, PSQ, TP, KS2,
                             GATHER, fq, zt, TAIL, bw, sh4, S5)
        if it < n13:  # this item's inter columns are written: count it on the chunk (release)
            _e5_fence_global(4)
            gl.barrier()
            gl.atomic_add(meta_ptr + 2 + slot, 1, sem="release")
        ii += 1
        if ii == NI:
            ii = 0
            iph ^= 1
        hmbar.wait(it_ready.index(ii), iph)
        it = gl.max(gl.max(it_s.index(ii).load(LI), axis=1), axis=0)
        if S5:  # the item's base words (the producer's TMA on the item ring)
            if it >= 0:
                hmbar.wait(bw_ready.index(ii), iph)
                bw = bw_s.index(ii).load(ENG_S5L)
        gl.barrier()
        hmbar.arrive(it_empty.index(ii), count=1)


@gluon.jit
def _e5_kernel(meta_ptr, chunk_ptr, sorted_ptr, gs13_ptr, gs2_ptr, inter_ptr, y_ptr, ssq_ptr, eps,
               d13w, d13s, d2w, d2s, x13_8, x13_16, x13_32, x13_64, x2_8, x2_16, x2_32, x2_64,
               I: gl.constexpr, H: gl.constexpr, K: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr,
               BMAX: gl.constexpr, NS: gl.constexpr, PSQ: gl.constexpr, WREGS: gl.constexpr, TP: gl.constexpr,
               KS2: gl.constexpr, XK, GATHER: gl.constexpr, TAIL: gl.constexpr, ROT: gl.constexpr, G2: gl.constexpr,
               d13h, d2h, db13, db2, S5: gl.constexpr):
    """The expert block, persistent: shared memory for the ring (weights, scales, activations), the item ring and
    their mbarriers, then the producer warp and the consumer warpgroup. x13_64 / x2_64 (64-row activation boxes) are
    unused, as chunks have at most 32 rows; they keep the launch signature."""
    NT13: gl.constexpr = 2 * I // BN
    NT2: gl.constexpr = H // BN
    KB: gl.constexpr = K // BK
    gl.static_assert(I // BK == KB)
    gl.static_assert((NT13 % TP == 0) & (NT2 % TP == 0))
    NI: gl.constexpr = 2
    w_s = gl.allocate_shared_memory(gl.int32, [NS * TP, BN, 32], d13w.layout)
    if S5:  # the nibble planes (the high planes and the base words below)
        s_s = gl.allocate_shared_memory(gl.int32, [NS * TP, 32, 4], d13s.layout)
    else:  # v2 scale words
        s_s = gl.allocate_shared_memory(gl.int32, [NS * TP, BN, 4], d13s.layout)
    x_s = gl.allocate_shared_memory(gl.bfloat16, [NS * 4, BMAX, 64], x13_8.layout)
    ready = gl.allocate_shared_memory(gl.int64, [NS, 1], hmbar.MBarrierLayout())
    empty = gl.allocate_shared_memory(gl.int64, [NS, 1], hmbar.MBarrierLayout())
    it_s = gl.allocate_shared_memory(gl.int32, [NI, 1, 32], gl.SwizzledSharedLayout(1, 1, 1, [1, 0]))
    it_ready = gl.allocate_shared_memory(gl.int64, [NI, 1], hmbar.MBarrierLayout())
    it_empty = gl.allocate_shared_memory(gl.int64, [NI, 1], hmbar.MBarrierLayout())
    for i in gl.static_range(NS):
        if GATHER:  # the producer's expect + the gather's 32 lanes (TMA-fed W2 stages: one arrive of 32)
            hmbar.init(ready.index(i), count=33)
        else:
            hmbar.init(ready.index(i), count=1)
        hmbar.init(empty.index(i), count=1)
    for i in gl.static_range(NI):
        hmbar.init(it_ready.index(i), count=1)
        hmbar.init(it_empty.index(i), count=1)
    gl.static_assert((TAIL == 0) | (KS2 * H == 2 * I))  # TAIL: a chunk's NT13 W13 items zero [KS2, H]
    gl.static_assert((not G2) | (I == H))  # G2: the gather's row width
    gl.static_assert((not S5) | ((TP == 1) & (BN == 64)))  # S5: one 64-row tile per item
    if S5:  # the high planes ([8, 16] bytes per stage, read as [32, 4]) and the item ring's base words
        sh_s = gl.allocate_shared_memory(gl.uint8, [NS * TP, 8, 16], d13h.layout)
        sh4 = sh_s._reinterpret(gl.uint8, [NS * TP, 32, 4], gl.SwizzledSharedLayout(1, 1, 1, [1, 0]))
        bw_s = gl.allocate_shared_memory(gl.int32, [NI, 32, 4], db13.layout)
        bw_ready = gl.allocate_shared_memory(gl.int64, [NI, 1], hmbar.MBarrierLayout())
        for i in gl.static_range(NI):
            hmbar.init(bw_ready.index(i), count=1)
        gl.warp_specialize([
            (_e5_consumer, (meta_ptr, chunk_ptr, sorted_ptr, gs13_ptr, gs2_ptr, inter_ptr, y_ptr, ssq_ptr, eps,
                            w_s, s_s, x_s, ready, empty, it_s, it_ready, it_empty, I, H, NT13, NT2, KB, BN, NS, NI,
                            BMAX, PSQ, TP, KS2, GATHER, TAIL, sh4, bw_s, bw_ready, True)),
            (_e5_producer, (meta_ptr, chunk_ptr, d13w, d13s, d2w, d2s, x13_8, x13_16, x13_32, x2_8, x2_16, x2_32,
                            w_s, s_s, x_s, ready, empty, it_s, it_ready, it_empty, NT13, NT2, KB, BN, NS, NI, BMAX,
                            TP, KS2, sorted_ptr, XK, H, GATHER, TAIL, ROT, inter_ptr, G2, d13h, d2h, sh_s, True,
                            db13, db2, bw_s, bw_ready)),
        ], [1], [WREGS])
    else:
        gl.warp_specialize([
            (_e5_consumer, (meta_ptr, chunk_ptr, sorted_ptr, gs13_ptr, gs2_ptr, inter_ptr, y_ptr, ssq_ptr, eps,
                            w_s, s_s, x_s, ready, empty, it_s, it_ready, it_empty, I, H, NT13, NT2, KB, BN, NS, NI,
                            BMAX, PSQ, TP, KS2, GATHER, TAIL, it_s, it_s, it_ready, False)),
            (_e5_producer, (meta_ptr, chunk_ptr, d13w, d13s, d2w, d2s, x13_8, x13_16, x13_32, x2_8, x2_16, x2_32,
                            w_s, s_s, x_s, ready, empty, it_s, it_ready, it_empty, NT13, NT2, KB, BN, NS, NI, BMAX,
                            TP, KS2, sorted_ptr, XK, H, GATHER, TAIL, ROT, inter_ptr, G2, d13s, d2s, s_s, False,
                            d13s, d2s, it_s, it_ready)),
        ], [1], [WREGS])


_E5_XL = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)


def _e5_experts(x, topk_weights, route, state):
    g = state["grouped"]
    M, H = x.shape
    I = D_EXPERT
    P = M * TOP_K
    local, sorted_pairs, chunks, meta, rmax, tok, ssq2 = route
    psq = M > 1 and _pool_norm(M)
    gather = _E5_GATHER_NOW[0]  # x is the pooler's output in k' order; the producer gathers its rows (no pack)
    inter = torch.empty((P, I), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((P, H), dtype=torch.bfloat16, device=x.device)
    if gather:
        assert M > 1 and x.is_contiguous()
        xs = inter  # W13's activation descriptors are unused (their layout sizes x_s)
    else:
        xs = torch.empty((P, H), dtype=torch.bfloat16, device=x.device)
        _e5_pack[(P,)](x, sorted_pairs, local, state["pre_expert_w"], xs, RMS_EPS, K=H, num_warps=8, launch_pdl=True)
    d13w, d13s = _v2_descs(*g["v2_w13g"])
    d2w, d2s = _v2_descs(*g["v2_w2"])
    x13 = [_GTD.from_tensor(xs, [nb, 64], _E5_XL) for nb in (8, 16, 32, 64)]
    x2 = [_GTD.from_tensor(inter, [nb, 64], _E5_XL) for nb in (8, 16, 32, 64)]
    occ = ENG5_OCC[_tb(M)]
    mnr = ENG5_MAXNREG[_tb(M)]
    grid = (_ENG_NSM * occ,)
    tp = ENG5_TP.get(_tb(M), 1)
    ks2 = ENG5_W2KS.get(_tb(M), 1)
    if ks2 > 1:  # W2 split over K: FP32 parts, summed by the finalize
        y = torch.empty((P, ks2, H), dtype=torch.float32, device=x.device)
    stage = tp * BN * 144 + 4 * rmax * 128
    ns = ENG5_NS.get(_tb(M)) or max(2, min(6, (220 * 1024 // occ - 2048) // stage))
    s5 = _tb(M) in ENG5_S5 and "s5_13" in g and tp == 1  # the 5-bit scale planes
    d13h = d2h = db13 = db2 = d13s
    if s5:
        d13s, d13h, db13 = _s5_descs(*g["s5_13"])
        d2s, d2h, db2 = _s5_descs(*g["s5_2"])
    _e5_kernel[grid](meta, chunks, sorted_pairs, g["w13_gs"], g["w2_gs"], inter, y, state["pe_ssq"], RMS_EPS,
                     d13w, d13s, d2w, d2s, *x13, *x2, I=I, H=H, K=H, BN=BN, BK=BK, BMAX=rmax, NS=ns, PSQ=psq,
                     WREGS=ENG5_WREGS, TP=tp, KS2=ks2, TAIL=ENG5_TAIL.get(_tb(M), 0) if ks2 == 2 else 0,
                     ROT=_tb(M) in ENG5_KROT, G2=gather and _tb(M) in ENG5_G2, d13h=d13h, d2h=d2h, db13=db13, db2=db2,
                     S5=s5, num_warps=4, maxnreg=mnr, launch_pdl=True, XK=x, GATHER=gather)
    zero = state["pe_ssq"][:M] if psq else None
    return _post_expert_weighted_sum_ks(y, topk_weights.to(torch.float32).contiguous(), state["post_expert_w"],
                                        local, ks2, zero)


def engine_route(topk_ids, local_start):
    """The engine's routing step (depends only on topk_ids and local_start): (local ids [T, 8], pairs grouped by local
    expert, chunk list heaviest first, meta = [chunks, queue head, per-chunk W13 counters], RMAX, the finalize's
    per-token counts, its zeroed partial sums)."""
    M = topk_ids.shape[0]
    P = M * TOP_K
    dev = topk_ids.device
    rmax = ENG5_BMAX[_tb(M)]
    p_block = max(triton.next_power_of_2(P), 16)
    cmax = triton.next_power_of_2(triton.cdiv(P, rmax) + LOCAL_EXPERTS)
    local = torch.empty((M, TOP_K), dtype=torch.int32, device=dev)
    sorted_pairs = torch.empty((P,), dtype=torch.int32, device=dev)
    chunks = torch.empty((cmax, 4), dtype=torch.int32, device=dev)
    meta = torch.empty((2 + cmax,), dtype=torch.int32, device=dev)
    tok = torch.empty((M,), dtype=torch.int32, device=dev)
    ssq2 = torch.empty((P,), dtype=torch.float32, device=dev)
    _eng_route_mc[(LOCAL_EXPERTS + 2,)](topk_ids.to(torch.int32).contiguous(), local_start, local, sorted_pairs,
                                        chunks, meta, tok, ssq2, P, LOCAL=LOCAL_EXPERTS, RMAX=rmax,
                                        P_BLOCK=p_block, CMAX=cmax, NT2=D_EXPERT // BN,
                                        num_warps=16 if p_block >= 1024 else 4)
    return local, sorted_pairs, chunks, meta, rmax, tok, ssq2


def _engine_on(tokens, cfg):
    """kernel_fn's test for the engine: the token count's bucket is in ENGINE_M (a shape branch; cfg is unused)."""
    return _tb(tokens) in ENGINE_M


def engine_experts(x, topk_weights, route, state):
    """The expert block on the engine: x [T, 4096] in the form the layer feeds at T (POOL_NORM_M counts: bf16(p * w)
    with each token's sum of squares in state["pe_ssq"], else normalized rows; under E5_GATHER the pooler's k'-ordered
    output), route from engine_route; BF16 [T, 4096] out (after the finalize)."""
    return _e5_experts(x, topk_weights, route, state)


"""Token counts and batch sizes off the scored grid: which tuned configuration each one borrows.

What it decides. The layer's dispatch and its expert-engine configurations are tuned at the scored token counts
(1, 8, 16, 32, 128, 256). Any other token count T runs the configuration of a scored bucket (_tb), which keeps every
kernel on a shape it was built and validated for: T <= 8 -> 8, <= 16 -> 16, <= 64 -> 32, <= 128 -> 128, above -> 256.
Full-attention decode and verify switch kernels by batch size; the thresholds (config.py) are where each custom
kernel starts beating FA3 (or its smaller-batch sibling) on the H200.
Where it runs: the 54 nearby cases and the 13 tests (none of the scored shapes depends on it beyond _tb(T) = T).
Shape-only choices (no data-dependent branch).
"""


def _sfmb(length):
    """The largest batch _s_full_attention serves at this query length."""
    return SMALL_FULL_MAX_BATCH_Q1 if length == 1 and SMALL_FULL_MAX_BATCH_Q1 is not None else SMALL_FULL_MAX_BATCH


def _tb(t):
    """The scored token count whose dispatch and engine configuration T uses: T itself on the scored grid, else its
    NEARBY_T_BUCKETS bucket."""
    if t in _SCORED_T or not NEARBY_T_BUCKETS:
        return t
    for upper, bucket in NEARBY_T_BUCKETS:
        if t <= upper:
            return bucket
    raise ValueError(f"{t} tokens: above the largest NEARBY_T_BUCKETS bound")
# ---- moe_cuda's routing step and activation pack (128-512 tokens) ----
"""The routing step and activation pack of moe_cuda (moe_cuda_b.py), at 128 to 512 tokens.

- cu_route: cu_route2_k (src/cuda/cu_route2.cu), one CTA of 1024 threads launched with PDL. From topk_ids and
  local_start: local ids; the pairs grouped by local expert (in pair order, the non-local ones after); each expert's
  pairs cut into near-equal chunks of at most nmax rows, listed heaviest first; meta = [chunks, queue head, per-chunk
  W13 counters, the W13 phase's chunk order]. A counting sort (warp match_any ranks, warp scans): ~1 us at 2048
  pairs; each thread takes RR = 2 pairs up to 2048 and RR = 4 up to 4096 (512 tokens, the module compiled with -DRR=4).
  Above 4096 pairs it raises (the layer runs the engine there).
- _cu_pack: one program per sorted pair writes its token row normalized (rms * pre-expert norm weight, FP32) in the
  decode's K order per 256 block, chunk-major ([64-column chunk][pair][64]) for moe_cuda's 3-D TMA boxes.
"""


@triton.jit
def _cu_pack(x_ptr, sorted_ptr, local_ptr, nw_ptr, xs_ptr, P, eps, K: tl.constexpr):
    """Row i of xs = bf16((x * rstd) * w) of the token of sorted pair i, in the decode's K order per 256 block, stored
    chunk-major: logical column L of row i at ((L // 64) * P + i) * 64 + L % 64. Non-local pairs are skipped."""
    i = tl.program_id(0)
    p = tl.load(sorted_ptr + i)
    if tl.load(local_ptr + p) >= 0:
        c = tl.arange(0, K)
        xv = tl.load(x_ptr + (p // 8) * K + c).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(xv * xv, 0) / K + eps)
        xv = (xv * rstd) * tl.load(nw_ptr + c).to(tl.float32)
        # physical 256 kb + 64 q + 8 w + 4 b3 + 2 b2 + b0 -> logical 256 kb + 32 w + 16 b3 + 8 b2 + 2 q + b0
        v = tl.permute(tl.reshape(xv.to(tl.bfloat16), [K // 256, 4, 8, 2, 2, 2]), (0, 2, 3, 4, 1, 5))
        v = tl.reshape(v, [K // 64, 64])  # logical 64-column chunks, each stored contiguously (chunk-major)
        ch = tl.arange(0, K // 64)
        col = tl.arange(0, 64)
        tl.store(xs_ptr + (ch[:, None] * P + i) * 64 + col[None, :], v)


_CU_ROUTE2_SRC = r"""
// moe_cuda's routing step: one CTA of 1024 threads, at most 1024 RR routed pairs (RR 2: 256 tokens; RR 4: 512). From the top-k ids and
// local_start: local ids (-1 off this GPU); the pairs grouped by local expert, in pair order, the non-local ones after;
// the chunk list (expert, r0, r1, expert rows), each expert's pairs cut into near-equal chunks of at most RMAX rows,
// heaviest first; meta = [chunks, queue head 0, per-chunk W13 counters 0, the W13 phase's chunk order]. A counting
// sort: warp match_any ranks per (round, warp) group, one warp scan per bucket for the group prefixes, one warp for the
// expert starts and chunk offsets, the chunk ranks by comparing keys over the real chunks only (padding keys are
// larger). Launched with PDL: it waits for the routing kernel's grid before reading the ids.
__device__ __forceinline__ int warp_scan(int v, const int lane) {  // inclusive
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += n;
    }
    return v;
}
#ifndef RR
#define RR 2  // rounds of 1024 pairs: P <= 1024 RR (cu_route compiles RR 4 for 2,049-4,096 pairs)
#endif
extern "C" __global__ void __launch_bounds__(1024) cu_route2_k(const int* __restrict__ ids, const int* __restrict__ ls_ptr,
        int P, int RMAX, int CMAX, int* __restrict__ local, int* __restrict__ sorted, int* __restrict__ chunks,
        int* __restrict__ meta, int ILV) {
    __shared__ int gcnt[32 * RR][33];
    __shared__ int ecnt[33], estart[33], nck[32], coff[33], ckey[1024], cown[1024];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    for (int i = t; i < 32 * RR * 33; i += 1024) (&gcnt[0][0])[i] = 0;
    asm volatile("griddepcontrol.wait;" ::: "memory");  // a no-op unless launched with PDL
    __syncthreads();
    const int ls = ls_ptr[0];
    int lid[RR], rank[RR];
#pragma unroll
    for (int r = 0; r < RR; r++) {
        const int p = r * 1024 + t;
        const int g = p < P ? ids[p] - ls : -1;
        const int e = (p < P && g >= 0 && g < 32) ? g : 32;
        lid[r] = e;
        if (p < P) local[p] = e < 32 ? e : -1;
        const unsigned m = __match_any_sync(0xffffffffu, e);
        rank[r] = __popc(m & ((1u << lane) - 1u));
        if (rank[r] == 0) gcnt[r * 32 + w][e] = __popc(m);
    }
    __syncthreads();
    for (int b = w; b < 33; b += 32) {  // bucket b: exclusive prefix over the groups, and its count
#if RR == 2
        const int v0 = gcnt[lane][b], v1 = gcnt[32 + lane][b];
        const int s0 = warp_scan(v0, lane), s1 = warp_scan(v1, lane);
        const int t0 = __shfl_sync(0xffffffffu, s0, 31);
        gcnt[lane][b] = s0 - v0;
        gcnt[32 + lane][b] = t0 + s1 - v1;
        if (lane == 31) ecnt[b] = t0 + s1;
#else  // RR 4 (257-512 tokens): the same prefix over 32 RR groups, one warp scan per 32
        int run = 0;
#pragma unroll
        for (int k = 0; k < RR; k++) {
            const int v = gcnt[32 * k + lane][b], sk = warp_scan(v, lane);
            gcnt[32 * k + lane][b] = run + sk - v;
            run += __shfl_sync(0xffffffffu, sk, 31);
        }
        if (lane == 31) ecnt[b] = run;
#endif
    }
    __syncthreads();
    if (w == 0) {  // lane e: expert e's start, chunk count and first chunk; the non-local pairs after the local ones
        const int c = ecnt[lane], sc = warp_scan(c, lane);
        const int n = (c + RMAX - 1) / RMAX, sn = warp_scan(n, lane);
        estart[lane] = sc - c;
        nck[lane] = n;
        coff[lane] = sn - n;
        if (lane == 31) { estart[32] = sc; coff[32] = sn; }
        for (int j = 0; j < n; j++) cown[sn - n + j] = lane;
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < RR; r++) {
        const int p = r * 1024 + t;
        if (p < P) sorted[estart[lid[r]] + gcnt[r * 32 + w][lid[r]] + rank[r]] = p;
    }
    const int total = coff[32];
    if (t < CMAX) {
        int key = (2 * RMAX + 2) * CMAX + t;
        if (t < total) {
            const int e = cown[t], jj = t - coff[e], n = nck[e], re = ecnt[e];
            const int size = ((jj + 1) * re) / n - (jj * re) / n;
            key = (RMAX + 1 - size) * CMAX + t;
        }
        ckey[t] = key;
        meta[2 + t] = 0;
    }
    __syncthreads();
    if (t < total) {
        const int k = ckey[t];
        int rnk = 0;
#pragma unroll 8
        for (int u = 0; u < total; u++) rnk += ckey[u] < k;
        const int e = cown[t], jj = t - coff[e], n = nck[e], rr = ecnt[e], ss = estart[e];
        chunks[4 * rnk + 0] = e;
        chunks[4 * rnk + 1] = ss + (jj * rr) / n;
        chunks[4 * rnk + 2] = ss + ((jj + 1) * rr) / n;
        chunks[4 * rnk + 3] = rr;
        const int pos = ILV ? (rnk < (total + 1) / 2 ? 2 * rnk : 2 * (total - 1 - rnk) + 1) : rnk;
        meta[2 + CMAX + pos] = rnk;
    }
    if (t == 0) { meta[0] = total; meta[1] = 0; }
}
"""


def cu_route(topk_ids, local_start, nmax):
    """(local ids [T, 8], sorted pairs, chunk list, meta) for chunks of at most nmax rows (cu_route2_k, PDL)."""
    M = topk_ids.shape[0]
    P = M * TOP_K
    dev = topk_ids.device
    cmax = triton.next_power_of_2(triton.cdiv(P, nmax) + LOCAL_EXPERTS)
    if P > 4096 or cmax > 1024:
        raise ValueError(f"cu_route: {P} routed pairs, {cmax} chunk slots; cu_route2_k takes at most 4096 pairs (512 "
                         f"tokens) and 1024 chunks")
    local = torch.empty((M, TOP_K), dtype=torch.int32, device=dev)
    sorted_pairs = torch.empty((P,), dtype=torch.int32, device=dev)
    chunks = torch.empty((cmax, 4), dtype=torch.int32, device=dev)
    meta = torch.empty((2 + 2 * cmax,), dtype=torch.int32, device=dev)  # + the W13 phase's chunk order
    ids = topk_ids.to(torch.int32).contiguous()
    fn = compile_module(_CU_ROUTE2_SRC, "cu_route2.cu", [] if P <= 2048 else ["-DRR=4"]).function("cu_route2_k")
    launch(fn, (1,), (1024,), 0, [ptr(ids), ptr(local_start), ctypes.c_int(P), ctypes.c_int(nmax), ctypes.c_int(cmax),
                                 ptr(local), ptr(sorted_pairs), ptr(chunks), ptr(meta),
                                 ctypes.c_int(1)], pdl=True)  # ILV 1: the W13 phase takes chunks biggest, smallest, 2nd
    # biggest, ... (meta's chunk order), so heavy and light W13 items mix
    return local, sorted_pairs, chunks, meta


"""The routed experts at 128 and 256 tokens: moe_cuda, one persistent warp-specialized CUDA kernel (src/cuda/moe_cuda.cu,
compiled in-process by NVRTC) for every local expert's W13 (gate / up, SiLU) and W2 over all routed (token, expert)
pairs, from the NVFP4 weights.

What it computes
    `cu_experts(x, topk_weights, route, state)`: x [T, 4096] BF16 (raw pooler rows, the pre-expert norm applied in the
    pack) -> the expert block's output [T, 4096] BF16: per pair y = W2 (bf16(SiLU(bf16(g))) * bf16(u)) with [g, u] =
    W13 x_norm, then the post-expert norms and the routing-weighted sum (the finalize, `_post_expert_weighted_sum_ks`).

Where it runs
    T in CU_M = (128, 256): the verify-16 and verify-32 loads, sliding and full layers (scored [8]-[11]), plus the
    nearby shapes NEARBY_T_BUCKETS sends to those buckets (T <= 512). Other token counts stay on the engine.

Technique
    One CTA per SM (132), 384 threads. The producer warpgroup (40 registers after setmaxnreg): one thread claims items
    from a global queue (an item = a chunk of <= 64 rows of one expert x 4 weight tiles of 64 rows) and streams each
    256-K stage as one 36,864-byte bulk copy of weight records (evict-first in L2) plus one 3-D TMA box of the chunk's
    activations (evict-last); a W2 item waits for its chunk's 32 W13 items. A releaser warp fences the consumers'
    W13 stores for the async proxy and counts them, so the consumers never wait on a gpu-scope release. Two consumer
    warpgroups (232 registers), 2 tiles each, decode NVFP4 in registers straight into the A fragments (rot4: a few
    bit operations and one bf16x2 multiply per two values) and multiply with mma.sync for N <= 16 (no warpgroup sync)
    or register-A wgmma for N 32 / 64, the next batch's decode overlapping the wgmma in flight. W13 runs heaviest
    chunk first interleaved with the lightest; W2 heaviest first.
    Why it is fast: each weight byte is read once per chunk and decoded once, in registers; activations stay in the
    stage ring; no align / gather / scatter / combine kernels; the tensor-bound N 64 items overlap the DRAM-bound
    N 8 ones. Measured in the layer (paired cold-L2 graphs, judge routing): +0.84% of score at 256 tokens and +0.29%
    at 128 over the Triton path it replaced, plus +0.23% for the L2 policies (experiments/cuda/CUDA.md §4, §8).

Invariants
    SM90 only (sm_90a: wgmma, setmaxnreg, TMA, bulk copies). The NVFP4 weights are re-encoded exactly (a byte
    permutation of the rot4 records, every weight checked at prepare); BF16 activations, FP32 accumulation; the block's
    output equals the reference path's bit for bit at the scored shapes. T <= 512 (4096 pairs; cu_route's limit),
    chunks of <= 64 rows. CUDA-graph safe: the route zeroes the queue and counters every call; no state across calls.

Defines: cu_prepare, cu_config, cu_warmup, cu_experts, _cuda_on, _seam_np, _CU_NSM and the
record helpers (_cu_kperm, _cu_gu_rows, _cu_records). Uses: the NVRTC runtime (compile_module, launch, TMap,
TMapArray), the route and pack (cu_route's output, _cu_pack, _CU_ROUTE2_SRC, _v2_repack), the finalize
(_post_expert_weighted_sum_ks), _tb, _pool_norm, D_EXPERT, LOCAL_EXPERTS, RMS_EPS, TOP_K.

The decode and the rot4 encoding derive from team bigboateng's judged solution (MIT, below).
"""
# The decode helpers and the v2 (rot4) weight encoding derive from team bigboateng's judged solution
# (https://github.com/operatorstack/open-kernel-challenge-solutions), MIT License:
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

import ctypes
import struct

_CU_NSM = torch.cuda.get_device_properties(0).multi_processor_count if torch.cuda.is_available() else 132


# ---- weight records ----

def _cu_kperm(device=None):
    """p(k'): the physical K (within a 256 block) at logical position k' of the decode,
    k' = 32 w + 16 b3 + 8 b2 + 2 q + b0 <-> 64 q + 8 w + 4 b3 + 2 b2 + b0."""
    k = torch.arange(256, device=device)
    w, b3, b2, q, b0 = k // 32, (k // 16) % 2, (k // 8) % 2, (k // 2) % 4, k % 2
    return 64 * q + 8 * w + 4 * b3 + 2 * b2 + b0


def _cu_gu_rows(I, device=None):
    """GU row order: row 64 t + 16 s + 8 g + i holds gate (g = 0) or up (g = 1) of the inter column at W2's logical
    K position L = 32 t + 8 s + i (physical column 256 (L // 256) + p(L % 256)). A lossless row permutation."""
    r = torch.arange(2 * I, device=device)
    t, s, g, i = r // 64, (r % 64) // 16, (r % 16) // 8, r % 8
    L = 32 * t + 8 * s + i
    return g * I + 256 * (L // 256) + _cu_kperm(device)[L % 256]


def _cu_records(c, sm):
    """v2 tile-major codes [NT, KB, 64, 128] + scale words [NT, KB, 64, 16] -> records [NT / 4, KB, 2, 4, 4608]: per
    group of 4 tiles, K block and half h, each tile's [row r's words 8q + 4h .. + 3 per thread (2048 B)][row r + 8's
    (2048 B)][the thread's scale word (512 B)], thread = 32 a + 4 i + q for rows r = 16 a + i, r + 8. A byte
    permutation of the v2 records; 4 tiles' half K blocks are one contiguous copy."""
    nt, kb = c.shape[:2]
    cw = c.contiguous().view(torch.int32).view(nt, kb, 4, 2, 8, 4, 2, 4)  # [., ., a, hr, i, q, h, jj]
    codes = cw.permute(0, 1, 6, 3, 2, 4, 5, 7).contiguous().view(nt, kb, 2, 1024)  # int32 words
    sw = sm.contiguous().view(torch.int32).view(nt, kb, 4, 2, 8, 4)  # [., ., a, hr, i, q]
    scales = sw.permute(0, 1, 3, 2, 4, 5).contiguous().view(nt, kb, 2, 128)
    rec = torch.cat([codes.view(torch.uint8), scales.view(torch.uint8)], dim=3)  # [NT, KB, 2, 4608]
    return rec.view(nt // 4, 4, kb, 2, 4608).permute(0, 2, 3, 1, 4).contiguous()


def cu_prepare(weights):
    """Prepare-time copies: the local experts' GU-paired W13 and W2 as this kernel's records (exact; every weight
    checked by the v2 encoder), plus the global scales. About 0.9 GB."""
    L = LOCAL_EXPERTS
    dev = weights["w13"].device
    I = weights["w13"].shape[1] // 2
    gu = _cu_gu_rows(I, dev)
    r13 = torch.empty((L, 2 * I // 256, 16, 2, 4, 4608), dtype=torch.uint8, device=dev)
    r2 = torch.empty((L, weights["w2"].shape[1] // 256, 16, 2, 4, 4608), dtype=torch.uint8, device=dev)
    for e in range(L):
        r13[e] = _cu_records(*_v2_repack(weights["w13"][e][gu], weights["w13_sf"][e][gu]))
        r2[e] = _cu_records(*_v2_repack(weights["w2"][e], weights["w2_sf"][e]))
    return {"cu_w13": r13, "cu_w2": r2, "cu_gs13": weights["w13_gs"][:L].float().contiguous(),
            "cu_gs2": weights["w2_gs"][:L].float().contiguous()}


# ---- configuration (one for both token counts) ----

CU_NWG = 2  # consumer warpgroups per CTA
CU_TPW = 2  # 64-row weight tiles per consumer warpgroup (an item = CU_NWG x CU_TPW tiles of one chunk)
CU_NMAX = 64  # rows per chunk at most (and the activation tile's rows)
CU_SK = 256  # K per pipeline stage
CU_NBS = (1, 2, 4, 8)  # the N / 8 variants compiled (an item runs the smallest >= its rows / 8); more variants make
# ptxas serialize the wgmmas (C7512)
CU_MSNB = 2  # N / 8 up to which items run on mma.sync (ldmatrix B, no warpgroup sync) instead of wgmma
CU_BPW = 1  # word pairs decoded per wgmma batch
CU_SMEM_MAX = 227 * 1024
CU_PREGS = 40  # producer warpgroup registers after setmaxnreg.dec


def _cu_launch_regs(nwg):
    """The launch register count (all warpgroups start with it; setmaxnreg then moves registers to the consumers)."""
    return min(255, 65536 // (128 * (1 + nwg))) // 8 * 8


def cu_config(M=None):
    """moe_cuda's configuration (the same for every token count it runs): stage count NS = as many stages as fit."""
    g = CU_NWG * CU_TPW
    stage = (CU_SK // 64) * CU_NMAX * 128 + g * 4608 * (CU_SK // 128)
    ns = max(2, min(8, (CU_SMEM_MAX - 1024 - 1024 - (32 + 8 * CU_NMAX) * 4) // stage))
    smem = ns * stage + 8 * (2 * ns + 16) + (32 + 8 * CU_NMAX) * 4 + 16 + 1024
    assert smem <= CU_SMEM_MAX, smem
    return {"nwg": CU_NWG, "tpw": CU_TPW, "nmax": CU_NMAX, "sk": CU_SK, "ns": ns, "smem": smem, "nbs": CU_NBS,
            "msnb": CU_MSNB, "bpw": CU_BPW}


# ---- the CUDA kernel ----

def _cu_mma_struct(nb):
    """MMA<nb>: the m64n(8 nb)k16 BF16 wgmma with A from registers (its accumulator list spelled out for the asm)."""
    n = 8 * nb
    nd = n // 2
    dl = ", ".join(f"%{i}" for i in range(nd))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
    return f"""template <> struct MMA<{nb}> {{
    __device__ __forceinline__ static void mma(float (&d)[{nd}], u32 a0, u32 a1, u32 a2, u32 a3, u64 desc, u32 sc) {{
        asm volatile("{{ .reg .pred p; setp.ne.b32 p, %{nd + 5}, 0; "
                     "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{dl}}}, {{%{nd}, %{nd + 1}, %{nd + 2}, %{nd + 3}}}, %{nd + 4}, p, 1, 1, 0; }}"
                     : {outs} : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(sc) : "memory");
    }}
    __device__ __forceinline__ static void pin(float (&d)[{nd}]) {{ asm volatile("" : {outs} :: "memory"); }}
}};
"""


_ROT4_CUH = r"""// rot4.cuh: the NVFP4 decode of the v2 "rot4" weight encoding (E2M1 codes; the block scales as E5M3 bytes),
// shared by moe_cuda.cu and mk_experts.cu (each source includes it where these helpers were, so their text and SASS are
// unchanged). A weight word holds 8 E2M1 codes placed so that 4 masks, shifts and rotates put each code's bits
// in a bf16's sign / exponent / mantissa; one bf16x2 multiply by the scale pair then gives two A-fragment values
// (x 2^-7: the accumulator is scaled back by 2^7 with the global scale). Exact: every weight is checked at prepare.
//
// Derived from team bigboateng's judged solution (https://github.com/operatorstack/open-kernel-challenge-solutions),
// MIT License:
//
// Copyright (c) 2026 bigboateng
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// v2 scale word [g_lo(r), g_hi(r), g_lo(r + 8), g_hi(r + 8)] (E5M3) -> bf16x2 pair registers [s(r) | s(r + 8)]
__device__ __forceinline__ void scale_pairs(u32 w, u32& se, u32& so) {
    asm("{ .reg .b32 t; and.b32 t, %2, 0x00FF00FF; mad.lo.u32 %0, t, 16, 0x70007000;"
        " and.b32 t, %2, 0xFF00FF00; shr.u32 t, t, 4; or.b32 %1, t, 0x70007000; }" : "=r"(se), "=r"(so) : "r"(w));
}
// rot4: word j of rows r (w) and r + 8 (w8) -> the A fragments of k16 steps 2j (o0..o3) and 2j + 1 (o4..o7)
__device__ __forceinline__ void dec_rot4(u32 w, u32 w8, u32 sp, u32 (&o)[8]) {
    asm("{ .reg .b32 t, w10, a4, a6, r2; .reg .b16 sl, sh; .reg .b32 s0, s1;\n"
        "mov.b32 {sl, sh}, %10; mov.b32 s0, {sl, sl}; mov.b32 s1, {sh, sh};\n"
        "shf.l.wrap.b32 w10, %8, %8, 10; shl.b32 a4, %8, 4; shl.b32 a6, %8, 6; shr.u32 r2, %8, 2;\n"
        "and.b32 t, %8, 0x81c081c0; mul.rn.bf16x2 %0, t, s0;\n"
        "and.b32 t, w10, 0x81c081c0; mul.rn.bf16x2 %2, t, s0;\n"
        "and.b32 t, a4, 0x81c081c0; mul.rn.bf16x2 %4, t, s0;\n"
        "xor.b32 t, a6, r2; and.b32 t, t, 0x81c081c0; mul.rn.bf16x2 %6, t, s0;\n"
        "shf.l.wrap.b32 w10, %9, %9, 10; shl.b32 a4, %9, 4; shl.b32 a6, %9, 6; shr.u32 r2, %9, 2;\n"
        "and.b32 t, %9, 0x81c081c0; mul.rn.bf16x2 %1, t, s1;\n"
        "and.b32 t, w10, 0x81c081c0; mul.rn.bf16x2 %3, t, s1;\n"
        "and.b32 t, a4, 0x81c081c0; mul.rn.bf16x2 %5, t, s1;\n"
        "xor.b32 t, a6, r2; and.b32 t, t, 0x81c081c0; mul.rn.bf16x2 %7, t, s1; }"
        : "=r"(o[0]), "=r"(o[1]), "=r"(o[2]), "=r"(o[3]), "=r"(o[4]), "=r"(o[5]), "=r"(o[6]), "=r"(o[7])
        : "r"(w), "r"(w8), "r"(sp));
}
"""  # the rot4 decode, shared with mk_experts.cu
_CU_SRC = r"""
// moe_cuda: the routed experts (W13 -> SiLU * up -> W2) of muse_decode_layer at 128 and 256 tokens, for every local
// expert and routed (token, expert) pair in one persistent launch. src/moe_cuda.py builds, configures and launches it.
//
// One CTA per SM, NTHR = 384 threads:
// - warps 0-3, the producer warpgroup (PREGS registers after setmaxnreg.dec): thread 0 claims items from the global
//   queue (meta[1]) and streams each one's NSTG stages: one cp.async.bulk of the 4 tiles' weight records (evict-first
//   in L2) and one 3-D TMA box of the chunk's activations (evict-last) per stage, after gating a W2 item on its
//   chunk's W13 count. Warp 1, lane 0 is the releaser: it fences the consumers' W13 stores (inter) for the async proxy
//   and counts each W13 item on its chunk, so no consumer waits on a gpu-scope release.
// - warps 4-11, NWG = 2 consumer warpgroups (CREGS registers), TPW = 2 tiles each: decode the NVFP4 records in
//   registers straight into A fragments (rot4: dec_rot4) and multiply: mma.sync with ldmatrix B for N <= 8 MSNB (no
//   warpgroup sync), register-A wgmma for larger N, the decode of the next batch overlapping the wgmma in flight
//   (two A register sets). Epilogues: W13 -> bf16(SiLU(g)) * u -> BF16 inter (chunk-major, read back by TMA as W2's
//   activations); W2 -> BF16 y [pairs, 4096] (the finalize combines y outside).
//
// An item = one chunk (<= NMAXR rows of one expert) x G = 4 consecutive 64-row weight tiles. NI13 = 32 W13 items and
// NI2 = 16 W2 items per chunk. The Python side (_cu_source) compiles one NB variant of consume() per entry of the
// N / 8 set: it fills in the MMA<NB> specializations (the wgmma shapes), the dispatch cases and NBV (the smallest
// compiled NB >= an item's rows / 8).
//
// Shared memory: NS stages of [activations KCH x 128-B-swizzled 64-K chunk tiles | weights G x HPS records], the
// mbarriers (FULL / EMPTY per stage, ITF / ITE per item slot, DFULL / DEMPTY per releaser slot), NI item slots (the
// item's fields and its rows' pair indices / rstd), the releaser's ring.
//
// Requires sm_90a (wgmma, setmaxnreg, TMA, bulk copies) and a launch with exactly the register count the Python side
// checks (setmaxnreg moves registers between the warpgroups).
//
// The decode (dec_rot4, scale_pairs) and the rot4 weight encoding derive from team bigboateng's judged solution
// (https://github.com/operatorstack/open-kernel-challenge-solutions), MIT License:
//
// Copyright (c) 2026 bigboateng
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
struct __align__(64) TMap { u64 v[16]; };

#define G (NWG * TPW)  // weight tiles per item
#define HPS (SK / 128)
#define KCH (SK / 64)
#define NSTG (4096 / SK)
#define WREC 4608
#define WTILE (WREC * HPS)
#define WSTAGE (G * WTILE)
#define XTILE (NMAXR * 128)
#define XSTAGE (KCH * XTILE)
#define NI 4
#define NI13 (128 / G)
#define NI2 (64 / G)
#define NCW (NWG * 4)
#define NTHR (128 + NWG * 128)
#define OFF_X 0
#define OFF_W (OFF_X + NS * XSTAGE)
#define OFF_BAR (OFF_W + NS * WSTAGE)
#define NR 4  // W13 completions in flight to the releaser warp
#define OFF_ITEM (OFF_BAR + 8 * (2 * NS + 2 * NI + 2 * NR))
#define ISLOT (32 + 8 * NMAXR)  // item slot: 8 ints, then the chunk's pair indices, then (POOL_NORM) row rstd
#define OFF_DONE (OFF_ITEM + ISLOT * NI)
#define SMEM_USED (OFF_DONE + 4 * NR)

__device__ __forceinline__ u32 smem_u32(const void* p) {
    u32 r; asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p)); return r; }
__device__ __forceinline__ void mbar_init(u32 b, u32 c) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(c) : "memory"); }
__device__ __forceinline__ void mbar_expect(u32 b, u32 tx) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(tx) : "memory"); }
__device__ __forceinline__ void mbar_arrive(u32 b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
// predicated (not branched): a divergent branch inside the wgmma pipeline makes ptxas serialize it (C7512)
__device__ __forceinline__ void mbar_arrive_if(u32 b, u32 pred) {
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %1, 0; @p mbarrier.arrive.shared::cta.b64 _, [%0]; }"
                 :: "r"(b), "r"(pred) : "memory"); }
__device__ __forceinline__ void mbar_wait(u32 b, u32 ph) {
    u32 ok;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                     : "=r"(ok) : "r"(b), "r"(ph) : "memory");
    } while (!ok);
}
__device__ __forceinline__ void bulk_g2s_h(u32 dst, const void* src, u32 bytes, u32 bar, u64 pol) {  // with an L2 policy
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory"); }
__device__ __forceinline__ void tma3d_g2s_h(u32 dst, const TMap* m, int c0, int c1, int c2, u32 bar, u64 pol) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
                 " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                 :: "r"(dst), "l"(m), "r"(c0), "r"(c1), "r"(c2), "r"(bar), "l"(pol) : "memory"); }
struct XMaps { TMap m[NMAXR / 8]; };  // box (64 columns, 8 (k + 1) rows, KCH chunks) of a chunk-major [64][P][64] buffer
__device__ __forceinline__ uint4 lds128(u32 a) {
    uint4 v; asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
    return v; }
__device__ __forceinline__ u32 lds32(u32 a) {
    u32 v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory"); return v; }
__device__ __forceinline__ void sts32(u32 a, u32 v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
__device__ __forceinline__ int ld_acquire(const int* p) {
    int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void red_release_add(int* p, int v) {
    asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
// K-major, 128-byte swizzle: SBO = 1024 B (8 rows of 128 B), LBO unused (1)
__device__ __forceinline__ u64 desc_sw128(u32 saddr) {
    return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)64 << 32) | ((u64)1 << 62); }
__device__ __forceinline__ float bf16r(float x) {  // round to bf16 and back
    u16 h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x)); return __uint_as_float(((u32)h) << 16); }
__device__ __forceinline__ u16 f2bf(float x) { u16 h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x)); return h; }

#include "rot4.cuh"
// mma.sync path (small N): B fragments by ldmatrix from the 128-byte-swizzled tile, no warpgroup synchronization
__device__ __forceinline__ void ldsm_x4(u32 a, u32& r0, u32& r1, u32& r2, u32& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory"); }
__device__ __forceinline__ void ldsm_x2(u32 a, u32& r0, u32& r1) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(a) : "memory"); }
__device__ __forceinline__ void hmma(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
template <int NB> struct MMA;
__MMA_STRUCTS__

// wgmma.fence ordering the decode's writes of a register set before the wgmmas that read it
__device__ __forceinline__ void pin_a(u32 (&a)[TPW][8 * BPW]) {
#pragma unroll
    for (int u = 0; u < TPW; u++)
#pragma unroll
        for (int q = 0; q < BPW; q++)
            asm volatile("" : "+r"(a[u][8 * q + 0]), "+r"(a[u][8 * q + 1]), "+r"(a[u][8 * q + 2]), "+r"(a[u][8 * q + 3]),
                              "+r"(a[u][8 * q + 4]), "+r"(a[u][8 * q + 5]), "+r"(a[u][8 * q + 6]), "+r"(a[u][8 * q + 7])
                         :: "memory");
}
__device__ __forceinline__ void wg_fence(u32 (&a)[TPW][8 * BPW]) {
    pin_a(a);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
// all but the newest group complete; the older set's registers stay live up to here
__device__ __forceinline__ void wg_wait1(u32 (&a)[TPW][8 * BPW]) {
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    pin_a(a);
}

struct Prm {  // the kernel's parameters, read from the constant bank where used (no registers held for them)
    XMaps xa, xb;  // W13's activations (xs), W2's (inter)
    const unsigned char* w13; const unsigned char* w2;
    const float* gs13; const float* gs2;
    const int* chunks; int* meta; const int* sorted_pairs; const float* ssq;
    u16* inter; u16* y; const void* unused;  // (an unused slot: keeps eps .. cmax at their constant-bank offsets)
    float eps; int psq; int P; int cmax;  // cmax: the W13 phase's chunk order sits at meta[2 + cmax ...]
};
// a consumer thread's ring positions: the stage ring (s, ph) and the releaser ring (dslot, dph)
struct Cs { u32 s, ph, dslot, dph; };

#define FULL(b) ((b) + OFF_BAR)
#define EMPTY(b) ((b) + OFF_BAR + 8 * NS)
#define ITF(b) ((b) + OFF_BAR + 16 * NS)
#define ITE(b) ((b) + OFF_BAR + 16 * NS + 8 * NI)
#define DFULL(b) ((b) + OFF_BAR + 16 * NS + 16 * NI)
#define DEMPTY(b) ((b) + OFF_BAR + 16 * NS + 16 * NI + 8 * NR)

// W13 item done: each consumer warp hands its stores to the releaser warp (mbarrier release / acquire); the releaser
// then fences the generic writes for the async proxy and counts the item on the chunk (release, gpu scope).
__device__ __forceinline__ void done_w13(Cs& cs, u32 base, int chunk) {
    const u32 lane = threadIdx.x & 31, cw = (threadIdx.x >> 5) - 4;
    __syncwarp();
    if (lane == 0) {
        mbar_wait(DEMPTY(base) + 8 * cs.dslot, cs.dph ^ 1);
        if (cw == 0) sts32(base + OFF_DONE + 4 * cs.dslot, (u32)chunk);
        mbar_arrive(DFULL(base) + 8 * cs.dslot);
    }
    __syncwarp();
    if (++cs.dslot == NR) { cs.dslot = 0; cs.dph ^= 1; }
}

template <int NB>
__device__ __forceinline__ void consume(const Prm& p, Cs& cs, const u32 base, const int e, const int r0, const int nr,
                                        const int tile0, const int is13, const int chunk, const u32 XT, const u32 slot) {
    // XT: one 64-K chunk's activation tile (npad rows of 128 B, as the TMA box lays them out); the wgmma reads 8 NB
    // rows (NB from the compiled set, >= npad / 8): rows past npad are other data and only feed discarded columns
    constexpr int ND = 4 * NB;
    float acc[TPW][ND];
    u32 a[2][TPW][8 * BPW];
    const u32 ctid = threadIdx.x - 128;
    const u32 woff = (ctid & 127) * 16;
    const u32 lead = (threadIdx.x & 31) == 0;
    const u64 xt16 = XT >> 4;  // descriptor units (16 B) per 64-K chunk tile
    u32 s = cs.s, ph = cs.ph;
    if constexpr (NB <= MSNB) {  // mma.sync: each warp its own 16-row slabs; B by ldmatrix (rows n = lane-chosen)
#pragma unroll
        for (int u = 0; u < TPW; u++)
#pragma unroll
            for (int i = 0; i < ND; i++) acc[u][i] = 0.f;
        const u32 ln = threadIdx.x & 31;
        const u32 nrow = (NB >= 2 ? 8 * (ln >> 4) : 0) + (ln & 7), kh = (ln >> 3) & 1;
        u32 boff[4];  // per k16 position kk8 = 2 x (0..3) in a 64-K chunk: row n's 16-B group (kk8 + kh), swizzled
#pragma unroll
        for (int k = 0; k < 4; k++) boff[k] = nrow * 128 + (((2 * k + kh) ^ (nrow & 7)) << 4);
        for (int ks = 0; ks < NSTG; ks++) {
            mbar_wait(FULL(base) + 8 * s, ph);
            const u32 wst = base + OFF_W + s * WSTAGE + (ctid >> 7) * TPW * WREC;
            const u32 xst = base + OFF_X + s * XSTAGE;
#pragma unroll
            for (int hh = 0; hh < HPS; hh++) {
                uint4 c0[TPW], c1[TPW];
                u32 se[TPW], so[TPW];
#pragma unroll
                for (int u = 0; u < TPW; u++) {
                    const u32 rec = wst + (hh * G + u) * WREC;
                    c0[u] = lds128(rec + woff);
                    c1[u] = lds128(rec + 2048 + woff);
                    scale_pairs(lds32(rec + 4096 + (woff >> 2)), se[u], so[u]);
                }
#pragma unroll
                for (int jj = 0; jj < 4; jj++) {
                    u32 av[TPW][8];
#pragma unroll
                    for (int u = 0; u < TPW; u++) {
                        const u32 w0 = jj == 0 ? c0[u].x : jj == 1 ? c0[u].y : jj == 2 ? c0[u].z : c0[u].w;
                        const u32 w8 = jj == 0 ? c1[u].x : jj == 1 ? c1[u].y : jj == 2 ? c1[u].z : c1[u].w;
                        dec_rot4(w0, w8, jj < 2 ? se[u] : so[u], av[u]);
                    }
                    const u32 xc = xst + (2 * hh + (jj >> 1)) * XT;  // the 64-K chunk tile of steps 2jj, 2jj + 1
#pragma unroll
                    for (int st = 0; st < 2; st++) {
                        const int k16 = (2 * jj + st) & 3;
                        u32 bf[NB][2];  // n8 block nb: rows 8 nb..8 nb + 7, k halves; x4 loads two blocks (16 rows)
                        if (NB == 1) {
                            ldsm_x2(xc + boff[k16], bf[0][0], bf[0][1]);
                        } else {
#pragma unroll
                            for (int pp = 0; pp < NB / 2; pp++)
                                ldsm_x4(xc + pp * 2048 + boff[k16], bf[2 * pp][0], bf[2 * pp][1], bf[2 * pp + 1][0],
                                        bf[2 * pp + 1][1]);
                        }
#pragma unroll
                        for (int u = 0; u < TPW; u++)
#pragma unroll
                            for (int nb = 0; nb < NB; nb++)
                                hmma(&acc[u][4 * nb], av[u][4 * st], av[u][4 * st + 1], av[u][4 * st + 2],
                                     av[u][4 * st + 3], bf[nb][0], bf[nb][1]);
                    }
                }
            }
            mbar_arrive_if(EMPTY(base) + 8 * s, lead);  // this warp's reads of the stage are done (consumed by mma)
            if (++s == NS) { s = 0; ph ^= 1; }
        }
    } else {
    for (int ks = 0; ks < NSTG; ks++) {
        const u32 prev = s == 0 ? NS - 1 : s - 1;  // the stage before s in ring order
        mbar_wait(FULL(base) + 8 * s, ph);
        const u32 wst = base + OFF_W + s * WSTAGE + (ctid >> 7) * TPW * WREC;
        const u64 dst = desc_sw128(base + OFF_X + s * XSTAGE);  // the stage's first chunk tile; + 2 per k16 step
#pragma unroll
        for (int hh = 0; hh < HPS; hh++) {
            uint4 c0[TPW], c1[TPW];
            u32 se[TPW], so[TPW];
#pragma unroll
            for (int u = 0; u < TPW; u++) {
                const u32 rec = wst + (hh * G + u) * WREC;  // stage layout [half][tile][4608]
                c0[u] = lds128(rec + woff);
                c1[u] = lds128(rec + 2048 + woff);
                scale_pairs(lds32(rec + 4096 + (woff >> 2)), se[u], so[u]);
            }
#pragma unroll
            for (int jb = 0; jb < 4 / BPW; jb++) {  // a batch: BPW word pairs of each tile, 2 BPW k16 steps
                const int b = jb & 1;  // A register set: the decode fills one while the other's wgmmas run
#pragma unroll
                for (int q = 0; q < BPW; q++) {
                    const int jj = jb * BPW + q;
#pragma unroll
                    for (int u = 0; u < TPW; u++) {
                        const u32 w0 = jj == 0 ? c0[u].x : jj == 1 ? c0[u].y : jj == 2 ? c0[u].z : c0[u].w;
                        const u32 w8 = jj == 0 ? c1[u].x : jj == 1 ? c1[u].y : jj == 2 ? c1[u].z : c1[u].w;
                        dec_rot4(w0, w8, jj < 2 ? se[u] : so[u], *reinterpret_cast<u32 (*)[8]>(&a[b][u][8 * q]));
                    }
                }
                wg_fence(a[b]);
#pragma unroll
                for (int q = 0; q < BPW; q++) {
                    const int jj = jb * BPW + q;
                    // steps 2jj, 2jj + 1 of the half: chunk 2 hh + jj / 2, byte offset 64 (jj & 1) (+ 32)
                    const u64 d0 = dst + (u64)(2 * hh + (jj >> 1)) * xt16 + (u64)((jj & 1) * 4);
                    const u32 first = (ks | hh | jj) != 0;
#pragma unroll
                    for (int u = 0; u < TPW; u++) {
                        u32* const ar = &a[b][u][8 * q];
                        MMA<NB>::mma(acc[u], ar[0], ar[1], ar[2], ar[3], d0, first);
                        MMA<NB>::mma(acc[u], ar[4], ar[5], ar[6], ar[7], d0 + 2, 1u);
                    }
                }
                wg_commit();
                wg_wait1(a[b ^ 1]);
                if (hh == 0 && jb == 0)  // the previous stage's last group has completed: release it
                    mbar_arrive_if(EMPTY(base) + 8 * prev, lead & (ks > 0));
            }
        }
        if (++s == NS) { s = 0; ph ^= 1; }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
    for (int u = 0; u < TPW; u++) MMA<NB>::pin(acc[u]);
    mbar_arrive_if(EMPTY(base) + 8 * (s == 0 ? NS - 1 : s - 1), lead);
    }  // wgmma path
    cs.s = s; cs.ph = ph;
    // epilogue: thread (warp wiw, lane 4 i + t4) holds rows 16 wiw + i (+ 8) of each tile, columns 8 nb + 2 t4 (+ 1)
    const u32 lane = threadIdx.x & 31, wg = (threadIdx.x - 128) >> 7, wiw = (threadIdx.x >> 5) & 3;
    const u32 i = lane >> 2, t4 = lane & 3;
    if (is13) {
        const float g = p.gs13[e] * 128.f;
        const int col0 = 32 * (tile0 + wg * TPW) + 8 * wiw + i;  // W2's logical K position of tile u: + 32 u
        u16* ib[TPW];  // chunk-major inter: column L of row R at ((L / 64) P + R) 64 + L % 64
#pragma unroll
        for (int u = 0; u < TPW; u++)
            ib[u] = p.inter + ((size_t)((col0 + 32 * u) >> 6) * p.P + r0) * 64 + ((col0 + 32 * u) & 63);
#pragma unroll
        for (int nb = 0; nb < NB; nb++)
#pragma unroll
            for (int b0 = 0; b0 < 2; b0++) {
                const int n = 8 * nb + 2 * t4 + b0;
                if (n < nr) {
                    float rs = g;
                    if (p.psq) rs = g * __uint_as_float(lds32(slot + 32 + 4 * NMAXR + 4 * n));
#pragma unroll
                    for (int u = 0; u < TPW; u++) {
                        const float hg = bf16r(acc[u][4 * nb + b0] * rs);
                        const float hu = bf16r(acc[u][4 * nb + 2 + b0] * rs);
                        const float v = bf16r(__fdividef(hg, 1.f + __expf(-hg))) * hu;
                        ib[u][n * 64] = f2bf(v);
                    }
                }
            }
        done_w13(cs, base, chunk);  // the releaser warp counts it on the chunk once every warp's stores are in
    } else {
        const float g = p.gs2[e] * 128.f;
        const int h0 = 64 * (tile0 + wg * TPW) + 16 * wiw + i;
#pragma unroll
        for (int nb = 0; nb < NB; nb++)
#pragma unroll
            for (int b0 = 0; b0 < 2; b0++) {
                const int n = 8 * nb + 2 * t4 + b0;
                if (n < nr) {
                    u16* yr = p.y + (size_t)lds32(slot + 32 + 4 * n) * 4096 + h0;
#pragma unroll
                    for (int u = 0; u < TPW; u++) {
                        yr[64 * u] = f2bf(acc[u][4 * nb + b0] * g);
                        yr[64 * u + 8] = f2bf(acc[u][4 * nb + 2 + b0] * g);
                    }
                }
            }
    }
}

extern "C" __global__ void __launch_bounds__(NTHR, 1) moe_cuda(const __grid_constant__ Prm p) {
    extern __shared__ unsigned char dsm[];
    const u32 base = (smem_u32(dsm) + 1023u) & ~1023u;
    const u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (threadIdx.x == 0) {
        for (int i = 0; i < NS; i++) { mbar_init(FULL(base) + 8 * i, 1); mbar_init(EMPTY(base) + 8 * i, NCW); }
        for (int i = 0; i < NI; i++) { mbar_init(ITF(base) + 8 * i, 1); mbar_init(ITE(base) + 8 * i, NCW); }
        for (int i = 0; i < NR; i++) { mbar_init(DFULL(base) + 8 * i, NCW); mbar_init(DEMPTY(base) + 8 * i, 1); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp < 4) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(PREGS));
        if (warp == 1 && lane == 0) {  // the releaser: counts finished W13 items on their chunks
            u32 ds = 0, dp = 0;
            while (true) {
                mbar_wait(DFULL(base) + 8 * ds, dp);
                const int ch = (int)lds32(base + OFF_DONE + 4 * ds);
                if (ch < 0) break;
                asm volatile("fence.proxy.async.global;" ::: "memory");  // the consumers' writes, for other CTAs' TMA
                red_release_add(p.meta + 2 + ch, 1);
                mbar_arrive(DEMPTY(base) + 8 * ds);
                if (++ds == NR) { ds = 0; dp ^= 1; }
            }
            return;
        }
        if (warp != 0 || lane != 0) return;
        const int nch = p.meta[0];
        const int tot13 = nch * NI13, tot = tot13 + nch * NI2;
        u32 s = 0, ph = 0, ii = 0, iph = 0;
        // L2 policies: the weight stream (read once per chunk) evict-first, so it doesn't flush the kernel's code, the
        // packed rows and inter; the activation boxes (xs for W13, inter for W2, re-read by every item) evict-last
        u64 wpol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(wpol));
        u64 xpol; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(xpol));
        while (true) {
            const int it = atomicAdd(p.meta + 1, 1);
            int is13 = 0, chunk = 0, m = 0, e = 0, r0 = 0, nr = 0;
            if (it < tot13) { is13 = 1; chunk = p.meta[2 + p.cmax + it / NI13]; m = it % NI13; }
            else if (it < tot) { chunk = (it - tot13) / NI2; m = (it - tot13) % NI2; }
            if (it < tot) { e = p.chunks[4 * chunk]; r0 = p.chunks[4 * chunk + 1]; nr = p.chunks[4 * chunk + 2] - r0; }
            const int npad = (nr + 7) & ~7;
            mbar_wait(ITE(base) + 8 * ii, iph ^ 1);
            const u32 slot = base + OFF_ITEM + ISLOT * ii;
            sts32(slot + 0, it < tot ? it : -1); sts32(slot + 4, e); sts32(slot + 8, r0); sts32(slot + 12, nr);
            sts32(slot + 16, m * G); sts32(slot + 20, chunk); sts32(slot + 24, is13); sts32(slot + 28, npad);
            if (it < tot && (!is13 || p.psq)) {  // the epilogue's row data, off its critical path
                for (int n = 0; n < nr; n++) {
                    const int pr = p.sorted_pairs[r0 + n];
                    sts32(slot + 32 + 4 * n, (u32)pr);
                    if (is13) sts32(slot + 32 + 4 * NMAXR + 4 * n,
                                    __float_as_uint(rsqrtf(p.ssq[pr >> 3] * (1.f / 4096.f) + p.eps)));
                }
            }
            mbar_arrive(ITF(base) + 8 * ii);
            if (++ii == NI) { ii = 0; iph ^= 1; }
            if (it >= tot) break;
            // records [e][tile / 4][kb][half][tile % 4][4608]: the item's G tiles of one half K block are contiguous
            const int tile0 = m * G;
            const unsigned char* wsrc = (is13 ? p.w13 + (size_t)(e * 32 + tile0 / 4) * 16 * 8 * WREC
                                              : p.w2 + (size_t)(e * 16 + tile0 / 4) * 16 * 8 * WREC) + (tile0 % 4) * WREC;
            const TMap* xm = is13 ? &p.xa.m[(npad >> 3) - 1] : &p.xb.m[(npad >> 3) - 1];
            if (!is13) {
                while (ld_acquire(p.meta + 2 + chunk) < NI13) { }  // the chunk's inter rows (W13 items claimed earlier)
                asm volatile("fence.proxy.async.global;" ::: "memory");
            }
            const u32 tx = HPS * G * WREC + KCH * npad * 128;
            for (int ks = 0; ks < NSTG; ks++) {
                mbar_wait(EMPTY(base) + 8 * s, ph ^ 1);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                const u32 fb = FULL(base) + 8 * s;
                mbar_expect(fb, tx);
                const u32 wd = base + OFF_W + s * WSTAGE;
                const unsigned char* src = wsrc + (size_t)ks * HPS * 4 * WREC;  // half index 2 kb + h = ks * HPS + hh
                if (G == 4 && HPS == 2) {  // both halves' 4 records are one contiguous run
                    bulk_g2s_h(wd, src, 8 * WREC, fb, wpol);
                } else {  // (other geometries; kept: removing this dead branch changes ptxas's register choices)
                    for (int hh = 0; hh < HPS; hh++)
                        bulk_g2s_h(wd + hh * G * WREC, src + hh * 4 * WREC, G * WREC, fb, wpol);
                }
                tma3d_g2s_h(base + OFF_X + s * XSTAGE, xm, 0, r0, ks * KCH, fb, xpol);  // KCH chunks x npad rows
                if (++s == NS) { s = 0; ph ^= 1; }
            }
        }
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(CREGS));
    Cs cs;
    cs.s = 0; cs.ph = 0; cs.dslot = 0; cs.dph = 0;
    u32 ii = 0, iph = 0;
    while (true) {
        mbar_wait(ITF(base) + 8 * ii, iph);
        const u32 slot = base + OFF_ITEM + ISLOT * ii;
        const int it = (int)lds32(slot), e = (int)lds32(slot + 4), r0 = (int)lds32(slot + 8), nr = (int)lds32(slot + 12);
        const int tile0 = (int)lds32(slot + 16), chunk = (int)lds32(slot + 20), is13 = (int)lds32(slot + 24);
        const int npad = (int)lds32(slot + 28);
        const int nbv = NBV(npad >> 3);  // the compiled variant for npad / 8
        const u32 islot = ii;
        if (++ii == NI) { ii = 0; iph ^= 1; }
        if (it < 0) { done_w13(cs, base, -1); break; }  // and stop the releaser
        const u32 xt = (u32)npad * 128;
        switch (nbv) {
__DISPATCH__
            default: break;
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(ITE(base) + 8 * islot);  // the slot (and its row data) is free again
    }
}
""".replace('#include "rot4.cuh"\n', _ROT4_CUH)
assert '#include "rot4.cuh"' not in _CU_SRC


def _cu_source(cfg):
    """moe_cuda.cu for cfg: the geometry as #defines, one MMA<nb> and one consume<nb> case per compiled N variant,
    NBV(k) = the smallest compiled nb >= k."""
    nwg, nmaxr = cfg["nwg"], cfg["nmax"]
    nbs = sorted(set(cfg["nbs"]) | {nmaxr // 8})
    src = _CU_SRC.replace("__MMA_STRUCTS__", "".join(_cu_mma_struct(nb) for nb in nbs))
    src = src.replace("__DISPATCH__", "".join(
        f"            case {nb}: consume<{nb}>(p, cs, base, e, r0, nr, tile0, is13, chunk, xt, slot); break;\n" for nb in nbs))
    nbv = "#define NBV(k) (" + "".join(f"(k) <= {nb} ? {nb} : " for nb in nbs[:-1]) + f"{nbs[-1]})\n"
    src = src.replace("template <int NB> struct MMA;", nbv + "template <int NB> struct MMA;")
    launch_regs = _cu_launch_regs(nwg)
    cregs = min(232, (launch_regs + (launch_regs - CU_PREGS) // nwg) // 8 * 8)  # what the producer frees, split
    head = (f"#define NWG {nwg}\n#define TPW {cfg['tpw']}\n#define NMAXR {nmaxr}\n#define SK {cfg['sk']}\n"
            f"#define NS {cfg['ns']}\n#define PREGS {CU_PREGS}\n#define CREGS {cregs}\n#define BPW {cfg['bpw']}\n"
            f"#define MSNB {cfg['msnb']}\n")
    return head + src


_CU_FN = {}


def _cu_function(cfg):
    """The compiled kernel for cfg (once per process). setmaxnreg's budget assumes the exact launch register count."""
    key = tuple(sorted(cfg.items()))
    if key not in _CU_FN:
        want = _cu_launch_regs(cfg["nwg"])
        fn = compile_module(_cu_source(cfg), "moe_cuda.cu", [f"--maxrregcount={want}"]).function(
            "moe_cuda", smem=cfg["smem"])
        if fn.num_regs != want:
            raise RuntimeError(f"moe_cuda: {fn.num_regs} registers at launch, expected {want}")
        _CU_FN[key] = fn
    return _CU_FN[key]


def cu_warmup(tokens):
    """Compile and load the route kernel and moe_cuda (NVRTC, driver), untimed: in prepare(), before any capture."""
    compile_module(_CU_ROUTE2_SRC, "cu_route2.cu").function("cu_route2_k")
    compile_module(_CU_ROUTE2_SRC, "cu_route2.cu", ["-DRR=4"]).function("cu_route2_k")  # 257-512 tokens
    _cu_function(cu_config())


class _CuParams:
    def __init__(self, buf):
        self.buf = buf


def _cu_params(nm, xa, xb, ptrs, eps, psq, P, cmax):
    """The kernel's Prm struct by value: XMaps xa, xb (nm maps each), 11 pointers, eps, psq, P, cmax (C++ layout)."""
    size = (256 * nm + 8 * len(ptrs) + 16 + 63) // 64 * 64
    buf = (ctypes.c_ubyte * size)()
    ctypes.memmove(ctypes.addressof(buf), xa.buf, 128 * nm)
    ctypes.memmove(ctypes.addressof(buf) + 128 * nm, xb.buf, 128 * nm)
    vals = [t.data_ptr() if isinstance(t, torch.Tensor) else int(t) for t in ptrs]
    struct.pack_into(f"<{len(vals)}Q", buf, 256 * nm, *vals)
    struct.pack_into("<fiii", buf, 256 * nm + 8 * len(vals), eps, psq, P, cmax)
    return _CuParams(buf)


def cu_experts(x, topk_weights, route, state, cfg=None, norm=True):
    """The expert block on moe_cuda: x [T, 4096] the raw pooler rows (the pack applies the pre-expert norm: the layer
    skips its separate norm kernel, `_seam_np`), route from cu_route; BF16 [T, 4096] out."""
    g = state["cuda"]
    M, H = x.shape
    assert norm and not _pool_norm(M), "moe_cuda's pack normalizes raw pooler rows (POOL_NORM_M must not include T)"
    P = M * TOP_K
    local, sorted_pairs, chunks, meta = route
    cfg = cfg or cu_config()
    xs = torch.empty((P, H), dtype=torch.bfloat16, device=x.device)
    inter = torch.empty((P, D_EXPERT), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((P, H), dtype=torch.bfloat16, device=x.device)
    _cu_pack[(P,)](x, sorted_pairs, local, state["pre_expert_w"], xs, P, RMS_EPS, K=H, num_warps=4)
    fn = _cu_function(cfg)
    kch = cfg["sk"] // 64

    def maps(buf):  # chunk-major [64][P][64] viewed as 3-D (64 columns, P rows, 64 chunks)
        return TMapArray([TMap(buf, (64, 8 * k, kch), dims=(64, P, 64), strides=(128, P * 128))
                          for k in range(1, cfg["nmax"] // 8 + 1)])
    launch(fn, (_CU_NSM,), (128 * (1 + cfg["nwg"]),), cfg["smem"],
           [_cu_params(cfg["nmax"] // 8, maps(xs), maps(inter),
                       (g["cu_w13"], g["cu_w2"], g["cu_gs13"], g["cu_gs2"], chunks, meta, sorted_pairs,
                        state["pe_ssq"], inter, y, 0), RMS_EPS, 0, P, chunks.shape[0])])  # psq 0: no POOL_NORM rows
    return _post_expert_weighted_sum_ks(y, topk_weights.to(torch.float32).contiguous(), state["post_expert_w"],
                                        local, 1, None)


def _seam_np(tokens, cfg):
    """kernel_fn's test for the pre-expert norm inside the pack: every moe_cuda shape (its pack always normalizes)."""
    return _cuda_on(tokens, cfg)


def _cuda_on(tokens, cfg):
    """kernel_fn's test for moe_cuda. Up to 512 tokens (4096 routed pairs, its route's limit); token counts above 256
    use bucket 256's choice (NEARBY_T_BUCKETS). Above 512 tokens the layer runs the engine."""
    return tokens <= 512 and _tb(tokens) in CU_M
"""Lossless 12-bit BF16 weights for the DRAM-bound projections at small token counts, and the one-token qkv GEMV.

Defines:
- the 12-bit row format (g12g_encode, _g12g_blobs), used here for qkv and by g12r.py for the one-token pooler;
- the one-token qkv GEMV: g12_proj_prepare / g12_proj, the g12g kernel (cuda/g12g.cu);
- the 8-32 token pooler's 12-bit block format (g12m_encode, _g12m_blobs, g12_pool8_prepare), which g12mt.py's kernels
  run on.
Uses from other parts: compile_module, launch (nvrtc.py).
Runs: g12g at one token ([0], [1], the 1-token tests, nearby 36 / 48); the pooler encoding behind g12mt at 8 / 16
tokens.

Format: per row emax = the largest exponent of its nonzero weights. A weight with exponent in [emax - 15, emax] is
a 12-bit code (sign, 4-bit offset, 7-bit mantissa). Every other weight (zero, or more than 15 binades below the
row's largest) is an escape stored exactly beside the codes. 12288 instead of 16384 bytes per 8192-wide row (-25%),
lossless for any weights whose nonzero magnitudes lie in [2^-40, 2^12) (checked at prepare: otherwise the
projection is not encoded and the caller keeps its BF16 path).

Why it is fast: at one token these GEMVs are DRAM-bound, so 25% fewer bytes is ~25% less stream. The decode costs
~1.6 ALU ops per weight, and g12g reproduces the reference Triton GEMV's summation order, so its outputs are
bit-identical (FP32 totals included). Measured (forge, H200): the qkv stream runs at ~4.6 TB/s (~96% of peak); with
the ring's first fill issued next to the kernel's entry, +1.5% at [0] and +1.8% at [1] judge-like (~+0.25% of
score; experiments/mega/q12/Q12.md).

Invariants: SM90 (sm_90a cubins); x BF16 [1, 8192] contiguous; outputs bit-identical to _gemv_kernel (BN 1, BK 512,
8 warps); weights stay BF16 values (an exact re-encoding).
"""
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
            mbar_arrive(empty + jj * 8);  // every consumer thread (count NT): its reads are done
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
"""The pooler at 8 / 16 tokens and the unpooler at 16 tokens on lossless 12-bit weights (scored [2] / [3], [6] / [7]):
mma.sync m16n8k16 with the A fragments decoded straight from the 12-bit records into registers. CUDA (g12mt.cu),
compiled by NVRTC (compile_module).

Format: the megakernel session's g12m (g12_proj.py). Per row, an emax window of 16 exponents; codes are decoded with a few LOP3 / PRMT
per weight pair into the BF16 A fragment, and the few escapes (zeros, denormals, values below the window) are kept
out of the tile and added in the epilogue as exact FP32 corrections. g12mt generalizes g12m:
- 1, 2 or 4 n-tiles of 8 tokens, where each decoded A fragment feeds every n-tile;
- NCW consumer warps over the 16 K slices, their partials summed in warp order;
- any K (KDIM, in slices of KW);
- POOL_NORM's epilogue (EPI 1: sums of squares, norm weight, the engine's k' column order) or a plain BF16 store
  (EPI 0, the unpooler);
- a PDL launch.
The pooler reuses g12m's prepared state (state["g12"]["pool8_64"]: R 64, 64 CTAs, so the side-stream router keeps
its SMs). The unpooler has its own encoding (g12mt_state: [8192, 4096], R 64, SB 64).

Lossless but not bit-identical to the BF16 kernels: the warp partials and the escape corrections change the FP32
summation order. Measured in the layer: pooler at 16 [2] +2.5%, [3] +1.3% (score +0.34%); unpooler at 16 [2]
+2.3-2.5%, [3] +1.4-1.8% (+0.33-0.37%); pooler at 8 [6] +2.8-3.3%, [7] +1.3-2.0% (+0.41-0.47%).

Invariants: SM90 build (sm_90a); NOUT = R * MTOK / (NCW * 32) must be a whole number >= 1 (asserted); weights within
[2^-40, 2^12) per row (else g12mt_state -> None and the BF16 path serves).
Uses from earlier parts: compile_module, launch (nvrtc.py), _g12m_blobs (g12_proj.py).
Used by: _pooler_pe (the pooler at G12_POOL_MT's token counts), _dense (the unpooler at G12_UNPOOL_MT's), prepare()
(g12mt_build).
"""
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
#define NTHR (NT + 32)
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
                mbar_expect(fullb + sl * 8, STAGE);
                bulk_g2s_ef(sb + OFF_RING + sl * STAGE, src + (size_t)s * STAGE, STAGE, fullb + sl * 8, pol);
            }
        }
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
    mbar_wait(ebar, 0);
    const u32 blob = sb + OFF_ESC, emx = blob, ecnt = blob + R, e0 = blob + ((2 * R + 7) & ~7);
    int* est = (int*)(smem + OFF_EST);
    if (tid == 0) {
        int e = 0;
        for (int r = 0; r < R; r++) { est[r] = e; e += (int)lds8(ecnt + r); }
        est[R] = e;
    }
    bar_sync(1, NT);
    const int nesc = est[R];
    float* xe = (float*)(smem + OFF_XE);
    for (int i = tid; i < nesc * MTOK; i += NT) {
        const int e = i / MTOK, mm = i % MTOK;
        const int col = (int)(lds32(e0 + 8 * e) & 0xffffu);
        xe[i] = mm < p.m ? __uint_as_float((u32)p.x[mm * KDIM + col] << 16) : 0.f;
    }
    u32 adj[2 * MT];
    #pragma unroll
    for (int q = 0; q < 2 * MT; q++) {
        const u32 d = (u32)(((int)lds8(emx + (q >> 1) * 16 + g + (q & 1) * 8) - 127) << 7) & 0xffffu;
        adj[q] = d | (d << 16);
    }
    float acc[NTN][MT][4];
    #pragma unroll
    for (int nt = 0; nt < NTN; nt++)
        #pragma unroll
        for (int mt = 0; mt < MT; mt++) acc[nt][mt][0] = acc[nt][mt][1] = acc[nt][mt][2] = acc[nt][mt][3] = 0.f;
    #pragma unroll 1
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
                    const u32 a0 = __vadd2(prmt(Lw.x, HA, 0x5140u), adj[2 * mt]);
                    const u32 a1 = __vadd2(prmt(Lw.x, HA, 0x7362u), adj[2 * mt + 1]);
                    const u32 a2 = __vadd2(prmt(Lw.y, HB, 0x5140u), adj[2 * mt]);
                    const u32 a3 = __vadd2(prmt(Lw.y, HB, 0x7362u), adj[2 * mt + 1]);
                    #pragma unroll
                    for (int nt = 0; nt < NTN; nt++)
                        mma(acc[nt][mt], a0, a1, a2, a3, xc[j][nt][2 * kk], xc[j][nt][2 * kk + 1]);
                }
            }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(emptyb + (s % NST) * 8);
    }
    bar_sync(1, NT);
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
    launch(st["fn"], (st["grid"],), (st["ncw"] * 32 + 32,), st["smem"], [pr], pdl=pdl)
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


"""g12r: at one token, the router GEMV, the top-8 routing and the 12-bit pooler GEMV in one launch (cuda/g12r.cu).

Defines: g12r_layer_prepare (prepare time), g12r (the launch).
Uses from other parts: g12g_encode, _g12g_blobs, _g12g_split, G12G_LAYOUTS, G12_XLO / G12_XHI (g12_proj.py);
compile_module, launch (nvrtc.py).
Runs: every one-token layer ([0], [1], the 1-token tests, nearby 36 / 48), right after the attention boundary;
mk_experts.py follows it with PDL.

What it replaces, each bit-identical: the router GEMV (FP32 [256, 8192] x FP32 x, _g12_rows32_pdl's arithmetic), the
routing (SGLang's fused Muse Spark routing: sigmoid scores + bias, top 8, weights renormalized and scaled) and the
pooler GEMV (BF16 [4096, 8192] on lossless 12-bit rows, _gemv_sk_kernel's arithmetic). One routing CTA plus 128
pooler CTAs; the pooler CTAs compute two router rows each and publish epoch-tagged logits, the routing CTA routes and
triggers PDL only once the routing is written, so mk_experts reads it before its own wait. ZSKIP: when no expert is
routed to this GPU's 32, the pooler stops early (nothing reads its output then).

Why it is fast: the three steps are latency-bound at one token; fused, the router's 8.4 MB and the pooler's 50 MB
stream back to back with no launch gaps, no side stream (an empty fork / join around a PDL kernel stops its
dependent's early launch), and the 12-bit rows cut the pooler's bytes by 25%. Measured: forge score +0.30 / +0.49 /
+0.70% on three router seeds (experiments/mega/g12r/G12R.md); ZSKIP adds ~1.1-1.16x on the 1-token shapes whose
timed input routes nothing here (≈ 0 on the judge's draws).

Invariants: SM90; one token; the router has 256 rows and the split gives every pooler CTA exactly two (128 CTAs of
32 pooler rows); x BF16 / xr FP32 contiguous [1, 8192]; outputs bit-identical to the three kernels above.
"""
G12R_ROUTER_ROWS = 256
G12R_MULT, G12R_SCALE, G12R_EPS = 0.1767766952966369, 1.0, 1e-15  # the routing's score multiplier, scale and epsilon
G12R_RB, G12R_NS = 8, 8  # pooler rows per reduction batch, ring slots

_G12R_SRC = r"""// g12r: at one token, the router GEMV, the top-8 routing and the 12-bit pooler GEMV in one launch (SM90), each
// bit-identical to the kernel it replaces: the router GEMV _g12_rows32_pdl (FP32 [256, 8192] x FP32 x), SGLang's
// fused Muse Spark routing (sigmoid scores + bias, top 8, renormalized weights), and the pooler GEMV _gemv_sk_kernel
// (BF16 [4096, 8192] stored as 12-bit rows: g12_proj.py's format, decoded as in g12g.cu).
//
// Grid: 1 + 128 CTAs.
//   - CTA 0 routes: its warp NCW polls the 256 epoch-tagged logits until they all carry this launch's tag, runs the
//     routing, publishes the routing (and, for ZSKIP, how many of the 8 experts are local to this GPU), bumps the
//     launch count, and only then triggers PDL (after a release fence: the trigger synchronizes with the dependent
//     grid's start). mk_experts reads the routing before its own griddepcontrol.wait, so it relies on this order.
//     CTA 0 has no pooler or router rows: its SM is otherwise idle, so its fence and routing are fast.
//   - CTA pc + 1 takes the pooler's rows 32 pc .. + 31 and the router's rows 2 pc, 2 pc + 1. Its producer warp copies
//     the two router rows (64 KB) and 8 pooler rows into shared memory before the PDL wait (they don't depend on the
//     previous kernel), then streams the rest through the 8-slot ring. Its 16 consumer warps first compute the two
//     router rows (as the reference program's threads do), store the logits tagged with the launch's epoch (one
//     64-bit relaxed store each: no fence, which costs 1.5-4 us under this much TMA traffic), then run the pooler rows
//     as g12g does (decode, 8 chains of 2 FMAs, the lanes' and the 16 warps' butterflies).
//   - ZSKIP: when the routing sends no expert to this GPU's 32 experts, nothing reads the pooler's output (mk_experts
//     skips its expert work); the producers judge CTA 0's word two rows after loading it and stop at an even row, and
//     the consumers leave at the stop row. A launch routing an expert here never stops.
//
// The launch count (rcnt[32]) tags this launch's logits ((count + 1) << 32 | FP32 bits); CTA 0 bumps it only after
// every logit is in, so a CTA reading it before its own logits exist sees the last launch's value.
//
// route() reproduces the float operations of SGLang's muse_spark_v12 routing.cuh (Apache-2.0, the SGLang authors):
// div.full, ex2.approx, the stable sort, the per-round head election; the head election here uses redux.sync on an
// order-preserving key (zeros made +0 first), which selects the same expert as routing.cuh's float max and compare.
//
// From the host: NCW 16, E 8, C 2 (the pooler's layout), RB 8, NS 8, OFF_RING.

typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
typedef unsigned char u8;

#define NT (NCW * 32)
#define W (E * C)                // weights per thread per row
#define SLOT 12288
#define NTHR (NT + 32)           // consumers, the producer warp (in CTA 0: the routing warp)
#define OFF_BAR 0                // full[NS], empty[NS], ebar, rbar, xbar
#define OFF_RED 384              // per-warp row sums [2][RB][NCW] FP32
#define OFF_RRED (OFF_RED + 2 * RB * NCW * 4)  // the router rows' warp sums [2][8] FP32
#define OFF_ESC (OFF_RRED + 64)
#define OFF_RT (OFF_RING + NS * SLOT)          // the CTA's two router rows, FP32 [2][8192]
#define RT_BYTES 65536
#define PRE_ROWS 8               // ring rows issued before the PDL wait (the rest after it; <= NS)
#define NLOC 32                  // local experts per GPU
#define OFF_STOP (OFF_BAR + 2 * NS * 8 + 16)  // ZSKIP: the stop row (0x7fffffff: none)
static_assert(E == 8 && W == 16, "g12r is built for the pooler layout (E 8, C 2)");

extern __shared__ __align__(1024) u8 smem[];

struct Params {
    const u16* x; const u8* rows; const int* row0; const u32* blob; const int* boff; u16* out; float* dbg;
    u64* stamps;  // optional %globaltimer stamps, 16 per CTA (null in the layer)
    int xlo; int xhi; u32 km0; u32 kc0; u32 km1; u32 kc1;  // dec8's masks and exponent bits (opaque to ptxas)
    int infl;     // rows in flight per CTA (<= NS)
    const float* xr;    // the router's input, FP32 [8192]
    const float* rw;    // the router, FP32 [256, 8192]
    const float* rbias; // the routing's bias, FP32 [256]
    float* logits;      // FP32 [256] (out)
    int* topk_ids; float* topk_w;  // [8] (out)
    u32* rcnt;          // [32]: launches routed (CTA 0 bumps it once it has routed)
    u64* ltag;          // [256]: the logits tagged with their launch's epoch (launches routed + 1) << 32 | FP32 bits
    float rmult; float rscale; float reps;
    const int* lstart;  // this GPU's first local expert (ZSKIP: a launch routing none here skips the rest of the pooler)
    u64* zst;           // the routing CTA's {epoch << 32 | local experts routed here}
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
__device__ __forceinline__ uint2 lds64(u32 a) {
    uint2 v; asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory"); return v; }
__device__ __forceinline__ u32 lds8(u32 a) {
    u32 v; asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(a) : "memory"); return v; }
__device__ __forceinline__ u32 lds32(u32 a) {
    u32 v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory"); return v; }
__device__ __forceinline__ void sts32(u32 a, u32 v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
__device__ __forceinline__ u32 ld_relaxed_u32(const u32* p) {
    u32 v; asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void fence_acq_rel() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
__device__ __forceinline__ void st_relaxed_u64(u64* p, u64 v) {
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__device__ __forceinline__ u64 ld_relaxed_u64(const u64* p) {
    u64 v; asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void ld_relaxed_u64x2(const u64* p, u64& a, u64& b) {
    asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];" : "=l"(a), "=l"(b) : "l"(p) : "memory"); }
__device__ __forceinline__ u64 gtimer() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void bar_sync(u32 id, u32 n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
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

// the lanes' butterfly (16, 8, .., 1) as a reduce-scatter over CNT rows (as in g12g.cu)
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
// the warps' butterfly (H, H / 2, .., 1) on one lane's copy of the warp sums
template <int H>
__device__ __forceinline__ void wtree(float* v) {
    if constexpr (H >= 1) {
        #pragma unroll
        for (int q = 0; q < H; q++) v[q] = v[q] + v[q + H];
        wtree<H / 2>(v);
    }
}

// the router's input as thread t = tid % 256 of the reference program reads it
__device__ __forceinline__ void router_xload(const Params& p, int w, int lane, float4* xv) {
    const int t = (w & 7) * 32 + lane;
    const float4* xr = (const float4*)p.xr;
    #pragma unroll
    for (int i = 0; i < 4; i++) { xv[2 * i] = xr[512 * i + t]; xv[2 * i + 1] = xr[512 * i + 256 + t]; }
}

// The consumer warps' pooler rows (as g12g.cu's consume, with the pooler layout and the ZSKIP stop row).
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
            // ZSKIP: the producer stopped at this (even) row (stored before its arrive): every warp leaves
            if (!(jj & 1) && (int)lds32(sb + OFF_STOP) <= j) return;
            if (p.stamps && t == 0 && (j == 0 || j == n - 1)) p.stamps[blockIdx.x * 16 + (j == 0 ? 2 : 3)] = gtimer();
            u32 L[W / 4], H[W / 8];
            #pragma unroll
            for (int q = 0; q < W / 16; q++) {
                const uint4 v = lds128(ring + jj * SLOT + lo_off + 16 * q);
                L[4 * q] = v.x; L[4 * q + 1] = v.y; L[4 * q + 2] = v.z; L[4 * q + 3] = v.w;
            }
            { const uint2 v = lds64(ring + jj * SLOT + hi_off); H[0] = v.x; H[1] = v.y; }
            mbar_arrive(empty + jj * 8);  // every consumer thread (count NT): its reads are done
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
            if (p.stamps && j == n - 1) p.stamps[blockIdx.x * 16 + 4] = gtimer();
        }
    }
}

// the router rows 2c + g (g = w / 8) as _g12_rows32_pdl's program computes them: thread t = tid % 256
__device__ __forceinline__ void router_rows(const Params& p, u32 sb, int w, int lane, u32 rbar, const float4* xv) {
    const int g = w >> 3, t = (w & 7) * 32 + lane;
    mbar_wait(rbar, 0);
    const u32 row = sb + OFF_RT + g * 32768;
    if (p.stamps && w == 0 && lane == 0) p.stamps[blockIdx.x * 16 + 8] = gtimer();
    float a[8];
    #pragma unroll
    for (int e = 0; e < 8; e++) a[e] = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; i++) {  // tile i: accumulator e = fma(x, w, e)
        const uint4 u0 = lds128(row + (2048 * i + 4 * t) * 4), u1 = lds128(row + (2048 * i + 1024 + 4 * t) * 4);
        a[0] = __fmaf_rn(xv[2 * i].x, __uint_as_float(u0.x), a[0]);
        a[1] = __fmaf_rn(xv[2 * i].y, __uint_as_float(u0.y), a[1]);
        a[2] = __fmaf_rn(xv[2 * i].z, __uint_as_float(u0.z), a[2]);
        a[3] = __fmaf_rn(xv[2 * i].w, __uint_as_float(u0.w), a[3]);
        a[4] = __fmaf_rn(xv[2 * i + 1].x, __uint_as_float(u1.x), a[4]);
        a[5] = __fmaf_rn(xv[2 * i + 1].y, __uint_as_float(u1.y), a[5]);
        a[6] = __fmaf_rn(xv[2 * i + 1].z, __uint_as_float(u1.z), a[6]);
        a[7] = __fmaf_rn(xv[2 * i + 1].w, __uint_as_float(u1.w), a[7]);
    }
    float s = tree<8>(a);
    rs_plain<16>(&s);
    if (lane == 0) sts32(sb + OFF_RRED + (g * 8 + (w & 7)) * 4, __float_as_uint(s));
    bar_sync(3 + g, 256);
    if ((w & 7) == 0 && lane == 0) {  // the 8 warps' butterfly (4, 2, 1)
        const uint4 u = lds128(sb + OFF_RRED + g * 32), v4 = lds128(sb + OFF_RRED + g * 32 + 16);
        float v[8] = {__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w),
                      __uint_as_float(v4.x), __uint_as_float(v4.y), __uint_as_float(v4.z), __uint_as_float(v4.w)};
        wtree<4>(v);
        const int li = 2 * (blockIdx.x - 1) + g;
        p.logits[li] = v[0];
        // tagged with this launch's epoch (CTA 0 bumps "launches routed" only after every logit of this launch is in,
        // so this read sees the last launch's value): one single-copy-atomic store, no fence, no wait
        const u32 ep = ld_relaxed_u32(p.rcnt + 32) + 1u;
        st_relaxed_u64(p.ltag + li, ((u64)ep << 32) | __float_as_uint(v[0]));
        if (p.stamps && g == 0) p.stamps[blockIdx.x * 16 + 9] = gtimer();
    }
}

// the routing (topk 8, 8 experts per lane, sigmoid, one warp), the float ops of SGLang's routing.cuh
__device__ __forceinline__ float ex2_approx(float x) { float r; asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float div_full(float a, float b) { float r; asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float triton_sigmoid(float x) { return div_full(1.0f, ex2_approx((0.0f - x) * 1.4426950408889634f) + 1.0f); }

// lg: experts v 128 + 4 lane + j in slot 4 v + j (routing.cuh's layout); dry: no stores (the one call passes false;
// the parameter stays because ptxas schedules the routing differently without it)
__device__ __forceinline__ int route(const float* lg, int* topk_ids, float* topk_w, float rmult, float rscale,
                                     float reps, int lane, const float* biased, bool dry) {
    float score[8], key[8];
    int expert[8];
    #pragma unroll
    for (int v = 0; v < 2; v++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            score[v * 4 + j] = lg[v * 4 + j];
            expert[v * 4 + j] = v * 128 + lane * 4 + j;
        }
    }
    #pragma unroll
    for (int s = 0; s < 8; s++) score[s] *= rmult;
    #pragma unroll
    for (int s = 0; s < 8; s++) score[s] = triton_sigmoid(score[s]);
    #pragma unroll
    for (int s = 0; s < 8; s++) key[s] = biased[s] + score[s];
    // stable sort (equal keys keep their slot order: tl.argmax's lowest index wins)
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        #pragma unroll
        for (int i = r % 2; i + 1 < 8; i += 2) {
            const bool swap = key[i + 1] > key[i];
            const float k0 = swap ? key[i + 1] : key[i], k1 = swap ? key[i] : key[i + 1];
            const int e0 = swap ? expert[i + 1] : expert[i], e1 = swap ? expert[i] : expert[i + 1];
            const float s0 = swap ? score[i + 1] : score[i], s1 = swap ? score[i] : score[i + 1];
            key[i] = k0; key[i + 1] = k1; expert[i] = e0; expert[i + 1] = e1; score[i] = s0; score[i + 1] = s1;
        }
    }
    float score_sum = 0.0f, out_score = 0.0f;
    int out_id = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        // the round's largest key by redux.sync on an order-preserving u32 (zeros made +0 first: the same heads as
        // routing.cuh's float max and == compare)
        const u32 kb = __float_as_uint(key[0] + 0.0f), ok = kb ^ ((u32)((int)kb >> 31) | 0x80000000u);
        const bool is_head = ok == __reduce_max_sync(0xffffffffu, ok);
        unsigned owners = 0;
        #pragma unroll
        for (int g = 1; g >= 0; --g) {
            const unsigned m = __ballot_sync(0xffffffffu, is_head && expert[0] / 128 == g);
            owners = (m != 0u) ? m : owners;
        }
        const int owner = __ffs(owners) - 1;
        const int winner = __shfl_sync(0xffffffffu, expert[0], owner);
        const float selected = __shfl_sync(0xffffffffu, score[0], owner);
        const bool pop = expert[0] == winner;
        #pragma unroll
        for (int s = 0; s + 1 < 8; ++s)
            if (s + k <= 6) {
                key[s] = pop ? key[s + 1] : key[s];
                expert[s] = pop ? expert[s + 1] : expert[s];
                score[s] = pop ? score[s + 1] : score[s];
            }
        score_sum += selected;
        if (lane == k) { out_id = winner; out_score = selected; }
    }
    score_sum += reps;
    const float inv_sum_scaled = div_full(rscale, score_sum);
    if (lane < 8 && !dry) {
        topk_ids[lane] = out_id;
        topk_w[lane] = out_score * inv_sum_scaled;
    }
    return out_id;  // (lanes 0..7: the k-th expert)
}

// CTA 0, warp NCW: once all 256 logits carry this launch's tag, the routing, the ZSKIP word, the launch count, then
// this CTA's PDL trigger (after a release fence). The pooler CTAs trigger after their x loads, so the dependent
// launches once the routing exists. Nothing else waits: liveness holds for any number of resident CTAs.
__device__ __forceinline__ void routing_warp(const Params& p, int lane) {
    float biased[8];
    {
        const float4 b0 = *(const float4*)(p.rbias + lane * 4), b1 = *(const float4*)(p.rbias + 128 + lane * 4);
        biased[0] = b0.x; biased[1] = b0.y; biased[2] = b0.z; biased[3] = b0.w;
        biased[4] = b1.x; biased[5] = b1.y; biased[6] = b1.z; biased[7] = b1.w;
    }
    float lg[8];
    const u32 L = ld_relaxed_u32(p.rcnt + 32);  // launches routed so far (the last launch's CTA 0 wrote it)
    const u32 ep = L + 1u;                       // this launch's tag
    const int ls = *p.lstart;
    for (;;) {  // this lane's 8 tagged logits (experts v 128 + 4 lane + j), until all carry this launch's tag
        u64 t[8];
        #pragma unroll
        for (int v = 0; v < 2; v++) {
            ld_relaxed_u64x2(p.ltag + v * 128 + 4 * lane, t[4 * v], t[4 * v + 1]);
            ld_relaxed_u64x2(p.ltag + v * 128 + 4 * lane + 2, t[4 * v + 2], t[4 * v + 3]);
        }
        bool ok = true;
        #pragma unroll
        for (int s = 0; s < 8; s++) {
            ok &= (u32)(t[s] >> 32) == ep;
            lg[s] = __uint_as_float((u32)t[s]);
        }
        if (__all_sync(0xffffffffu, ok)) break;
        __nanosleep(32);
    }
    if (p.stamps && lane == 0) p.stamps[5] = p.stamps[10] = gtimer();
    const int oid = route(lg, p.topk_ids, p.topk_w, p.rmult, p.rscale, p.reps, lane, biased, false);
    // ZSKIP: the local experts routed here, published tagged with this launch's epoch (a hint to the pooler producers)
    const u32 live = __ballot_sync(0xffffffffu, lane < 8 && ((oid - ls) & 255) < NLOC);  // (id - local_start) mod 256
    if (lane == 0) st_relaxed_u64(p.zst, ((u64)ep << 32) | (u32)__popc(live));
    __syncwarp();
    if (lane == 0) {
        if (p.stamps) p.stamps[11] = gtimer();
        p.rcnt[32] = L + 1u;  // (read by the next launch, after this one completes)
        fence_acq_rel();
        if (p.stamps) p.stamps[12] = gtimer();
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        if (p.stamps) p.stamps[7] = gtimer();
    }
}

extern "C" __global__ void __launch_bounds__(NTHR, 1) g12r(const Params p) {
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const u32 sb = smem_u32(smem);
    const u32 full = sb + OFF_BAR, empty = full + NS * 8, ebar = full + 2 * NS * 8, rbar = ebar + 8, xbar = ebar + 24;
    const int c = blockIdx.x, pc = c - 1;  // CTA 0 routes; CTA pc + 1 takes pooler CTA pc's rows and router rows
    if (c == 0) {
        if (tid == 0 && p.stamps) p.stamps[0] = gtimer();
        if (w == NCW) routing_warp(p, lane);
        return;
    }
    const int r0 = p.row0[pc], n = p.row0[pc + 1] - r0;
    if (tid == 0) {
        if (p.stamps) p.stamps[c * 16] = gtimer();
        for (int i = 0; i < NS; i++) { mbar_init(full + i * 8, 1); mbar_init(empty + i * 8, NT); }
        mbar_init(ebar, 1);
        mbar_init(rbar, 1);
        mbar_init(xbar, 1);  // (unused barrier; kept: removing it changes the SASS)
        sts32(sb + OFF_STOP, 0x7fffffffu);  // the stop row (none)
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (w == NCW) {  // producer: the CTA's router rows, its blob, then its pooler rows through the ring
        if (lane == 0) {
            // this launch's epoch: read before this CTA's router rows exist (so before CTA 0 can have bumped it)
            const u32 zep = ld_relaxed_u32(p.rcnt + 32) + 1u;
            u64 zfa = 0;  // the ZSKIP word, loaded at every second row and judged two rows later (never waited for)
            const u64 pol = policy_evict_first();
            mbar_expect(rbar, RT_BYTES);
            bulk_g2s_ef(sb + OFF_RT, p.rw + (size_t)pc * 2 * 8192, RT_BYTES, rbar, pol);
            const int bo = p.boff[pc], bl = (p.boff[pc + 1] - bo) * 4;
            mbar_expect(ebar, bl);
            bulk_g2s(sb + OFF_ESC, p.blob + bo, bl, ebar);
            const int jpre = min(PRE_ROWS, p.infl);  // (before any wait for a free slot)
            for (int j = 0; j < n; j++) {
                if (j == jpre) asm volatile("griddepcontrol.wait;" ::: "memory");
                const int sl = j % NS, jw = j - p.infl;  // ring position jw consumed: slot sl free
                if (jw >= 0) mbar_wait(empty + (jw % NS) * 8, (jw / NS) & 1);
                if (!(j & 1) && j >= NS - 2) {  // only exactly {this launch's epoch, 0 local experts} stops, at an even
                    // row once the ring is full (its first fill never waits on the word)
                    const u64 f = zfa;
                    if (j >= NS && (u32)(f >> 32) == zep && (u32)f == 0u) {
                        sts32(sb + OFF_STOP, (u32)j);  // the stop row (before the arrive: its release)
                        mbar_arrive(full + sl * 8);    // its slot completes with no data: the consumers leave there
                        break;
                    }
                    zfa = ld_relaxed_u64(p.zst);
                }
                mbar_expect(full + sl * 8, SLOT);
                bulk_g2s_ef(sb + OFF_RING + sl * SLOT, p.rows + (size_t)(r0 + j) * SLOT, SLOT, full + sl * 8, pol);
            }
        }
        return;
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    float4 xv[8];  // the router's input first: its loads overlap the pooler x's
    router_xload(p, w, lane, xv);
    // x: this thread's columns c (E NT) + E t + e, as FP32 (exact), range-checked
    float xx[W];
    int bad = 0;
    #pragma unroll
    for (int cc = 0; cc < C; cc++) {
        const u16* xp = p.x + cc * (E * NT) + E * tid;
        const uint4 v = *(const uint4*)xp;
        const u32 xw[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int q = 0; q < E / 2; q++) {
            xx[cc * E + 2 * q] = __uint_as_float(xw[q] << 16);
            xx[cc * E + 2 * q + 1] = __uint_as_float(xw[q] & 0xffff0000u);
            bad |= xbad(xw[q] & 0xffffu, p.xlo, p.xhi) | xbad(xw[q] >> 16, p.xlo, p.xhi);
        }
    }
    bad = bar_or(2, NT, bad);
    if (p.stamps && tid == 0) p.stamps[c * 16 + 1] = gtimer();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // (CTA 0: once it has routed)
    router_rows(p, sb, w, lane, rbar, xv);
    mbar_wait(ebar, 0);
    if (bad) consume<true>(p, sb, w, lane, n, r0, xx);
    else consume<false>(p, sb, w, lane, n, r0, xx);
}
"""


class _G12RParams(ctypes.Structure):
    _fields_ = [("x", ctypes.c_void_p), ("rows", ctypes.c_void_p), ("row0", ctypes.c_void_p),
                ("blob", ctypes.c_void_p), ("boff", ctypes.c_void_p), ("out", ctypes.c_void_p),
                ("dbg", ctypes.c_void_p), ("stamps", ctypes.c_void_p), ("xlo", ctypes.c_int), ("xhi", ctypes.c_int),
                ("km0", ctypes.c_uint), ("kc0", ctypes.c_uint), ("km1", ctypes.c_uint), ("kc1", ctypes.c_uint),
                ("infl", ctypes.c_int), ("xr", ctypes.c_void_p), ("rw", ctypes.c_void_p), ("rbias", ctypes.c_void_p),
                ("logits", ctypes.c_void_p), ("topk_ids", ctypes.c_void_p), ("topk_w", ctypes.c_void_p),
                ("rcnt", ctypes.c_void_p), ("ltag", ctypes.c_void_p), ("rmult", ctypes.c_float), ("rscale", ctypes.c_float),
                ("reps", ctypes.c_float), ("lstart", ctypes.c_void_p), ("zst", ctypes.c_void_p)]


def g12r_layer_prepare(state, weights):
    """g12r's state over the layer's pooler (state["dense"]["pooler"]), router (state["router"]) and routing bias, or
    None (printed) if a pooler row cannot be encoded or the CTA split does not give every CTA two router rows."""
    w, router, rbias = state["dense"]["pooler"], state["router"], weights["router_bias"]
    lay = G12G_LAYOUTS["pooler"]
    rb, ns = G12R_RB, G12R_NS
    props = torch.cuda.get_device_properties(w.device)
    row0 = _g12g_split(w.shape[0], props.multi_processor_count, rb)
    grid = len(row0) - 1
    if tuple(router.shape) != (G12R_ROUTER_ROWS, 8192) or grid * 2 != G12R_ROUTER_ROWS:
        print(f"g12r: not prepared: router {tuple(router.shape)} over {grid} CTAs: not two rows each")
        return None
    rows, emax, esc, info = g12g_encode(w, lay)
    if rows is None:
        print("g12r: not prepared:", info)
        return None
    blob, boff, most = _g12g_blobs(emax, esc, row0, lay, rb)
    off_ring = -(-(384 + 2 * rb * lay["ncw"] * 4 + 64 + most) // 128) * 128
    smem = off_ring + ns * 12288 + 65536  # the ring, then the CTA's two FP32 router rows
    assert smem <= 227 * 1024, smem
    opts = [f"-DNCW={lay['ncw']}", f"-DE={lay['e']}", f"-DC={lay['c']}", f"-DRB={rb}", f"-DNS={ns}",
            f"-DOFF_RING={off_ring}", "-lineinfo"]
    fn = compile_module(_G12R_SRC, "g12r.cu", opts).function("g12r", smem=smem)
    dev = w.device
    return {"fn": fn, "grid": grid, "ns": ns, "smem": smem, "rows": rows, "nthr": 32 * lay["ncw"] + 32,
            "row0": torch.tensor(row0, dtype=torch.int32, device=dev), "blob": blob.to(dev), "boff": boff.to(dev),
            "rw": router.float().contiguous(), "rbias": rbias.float().contiguous(),
            "logits": torch.empty(G12R_ROUTER_ROWS, dtype=torch.float32, device=dev),
            "rcnt": torch.zeros(64, dtype=torch.int32, device=dev),
            "ltag": torch.zeros(G12R_ROUTER_ROWS, dtype=torch.int64, device=dev),
            "zst": torch.zeros(1, dtype=torch.int64, device=dev)}


def g12r(x, xr, st, local_start):
    """x BF16 [1, 8192] (the pooler's input), xr FP32 [1, 8192] (the router's), local_start int32 [1] (this GPU's first
    local expert) -> (pooler out BF16 [1, 4096], topk weights FP32 [1, 8], topk ids int32 [1, 8]); launched with PDL.
    ZSKIP: when the routing sends no expert to [local_start, local_start + 32) mod 256, the pooler rows still unread
    are skipped (nothing reads the pooler output then); the ids and weights are always computed."""
    assert x.is_contiguous() and x.dtype == torch.bfloat16 and x.numel() == 8192
    assert xr.is_contiguous() and xr.dtype == torch.float32 and xr.numel() == 8192
    dev = x.device
    out = torch.empty((1, st["rows"].shape[0]), dtype=torch.bfloat16, device=dev)
    topk_w = torch.empty((1, 8), dtype=torch.float32, device=dev)
    topk_ids = torch.empty((1, 8), dtype=torch.int32, device=dev)
    pr = _G12RParams()
    pr.x, pr.rows, pr.row0 = x.data_ptr(), st["rows"].data_ptr(), st["row0"].data_ptr()
    pr.blob, pr.boff, pr.out = st["blob"].data_ptr(), st["boff"].data_ptr(), out.data_ptr()
    pr.dbg = pr.stamps = None
    pr.infl = st["ns"]
    pr.km0, pr.kc0, pr.km1, pr.kc1 = 0x00008787, 0x00003838, 0x87870000, 0x38380000
    pr.xlo, pr.xhi = G12_XLO, G12_XHI
    pr.xr, pr.rw, pr.rbias = xr.data_ptr(), st["rw"].data_ptr(), st["rbias"].data_ptr()
    pr.logits = st["logits"].data_ptr()
    pr.topk_ids, pr.topk_w, pr.rcnt = topk_ids.data_ptr(), topk_w.data_ptr(), st["rcnt"].data_ptr()
    pr.ltag = st["ltag"].data_ptr()
    pr.rmult, pr.rscale, pr.reps = G12R_MULT, G12R_SCALE, G12R_EPS
    pr.lstart, pr.zst = local_start.data_ptr(), st["zst"].data_ptr()
    launch(st["fn"], (st["grid"] + 1,), (st["nthr"],), st["smem"], [pr], pdl=True)  # + CTA 0 (the routing CTA)
    return out, topk_w, topk_ids
"""mk_experts: the one-token MoE block after the pooler as one persistent kernel (cuda/mk_experts.cu).

Defines: me_prepare (prepare time), mk_experts (the launch).
Uses from other parts: compile_module, launch, _ck, _cuda (nvrtc.py); _ROT4_CUH (moe_cuda's part); the engine's rot4 NVFP4 copies of the expert
weights (engine_prepare(weights), passed in as v2).
Runs: every one-token layer ([0], [1], the 1-token tests, nearby 36 / 48), PDL-launched behind g12r.

What it computes: the pre-expert norm of the pooler's raw row, the routed local experts' W13 -> silu(gate) up -> W2,
the post-expert norms and the routing-weighted sum, the 1024-row unpooler slice of this GPU, and the FFN boundary
(residual gate, the next layer's pre-attention norm). One CTA per SM; per CTA a producer warp streaming the CTA's
expert units and unpooler rows through a shared-memory ring (cp.async.bulk), two GEMV warpgroups (the rot4 decode
into mma.sync m16n8k16), and a latency warpgroup (x_e, the inter vectors, the norms, the boundary). Cross-CTA
hand-offs are epoch-tagged 64-bit stores read after one thread per CTA polls a hint counter: no fences, no grid sync.
The design and the arithmetic are documented in cuda/mk_experts.cu's header.

Why it is fast: one launch instead of the expert kernel, the unpooler GEMV and the boundary; weights stream from the
first microseconds (before the PDL wait); every CTA computes x_e itself (no extra hop). Measured: +1.6% of score
(five router seeds, [0] / [1] +8-11%; experiments/mega/MEGA.md §7). Its decode is the limit (~7.2 us per local expert
against ~1.6 us of HBM time); 16 GEMV warps, epilogue warps and INT / FMA pipe balancing all measured slower.

Invariants: SM90, 132-SM grid (one CTA per SM, all co-resident); one token; 32 local experts; NVFP4 expert weights
exactly re-encoded (rot4 records, byte-permuted); BF16 tensor-core inputs, FP32 accumulation and norms. The rot4
decode (cuda/rot4.cuh, shared with moe_cuda) derives from team bigboateng's judged solution (MIT; the notice is there).
"""
ME_NTHR = 416  # warp 0 producer, warps 1-4 latency group, 5-8 GEMV group 0, 9-12 GEMV group 1
ME_SLOT = 18432  # ring slot: one expert chunk (32 rows x 1024 K of rot4 records)
ME_FIXED = 29696  # reductions, barriers, x_e / inter buffers / the moe vector
ME_SMEM_MAX = 227 * 1024
ME_NS_CAP = 16  # ring slots at most (the barrier arrays)
ME_INFL = 3  # chunks in flight per CTA (3 x 18 KB x 132 SMs ~ 7 MB: full HBM rate, shallow queues)
ME_POLL_NS = 64  # back-off of the one-thread hint polls

_ME_SRC = r"""// mk_experts: the one-token MoE block after the pooler as one persistent kernel (SM90), compiled in-process by
// NVRTC (nvrtc.py): at T = 1 it replaces the expert kernel, the unpooler GEMV and the FFN boundary. With no local
// expert routed here the latency group skips x_e (ZSKIP).
//
//   raw pooler row -> pre-expert norm -> routed local experts' W13 -> silu(gate) up -> W2 -> post-expert norms and the
//   weighted sum -> unpooler slice (1024 rows) -> FFN boundary (residual gate, the next layer's pre-attention norm)
//
// Launched with PDL behind g12r. Before griddepcontrol.wait it reads only weights and the routing (complete by then:
// g12r's routing CTA triggers PDL only after writing it, behind a release fence), so its producers fill their rings
// with expert weights while the pooler still runs.
//
// One CTA per SM (grid = the SM count, all co-resident once the pooler is done). Every CTA has
//   * a producer warp: streams the CTA's expert units (32 rows x 4096 K of one W13 or W2, as four 18 KB chunks of the
//     engine's exact rot4 records), then its unpooler rows (2 rows per 16 KB chunk), with cp.async.bulk into a
//     shared-memory ring; units v = c, c + grid, .. of [W13 of slot 0, 1, .., W2 of slot 0, 1, ..]: every CTA's count
//     is within one, each expert's W13 units are spread over all CTAs (its inter vector is complete early);
//   * two GEMV warpgroups: both take every expert chunk (group G = the unit's rows 16 G .. + 15, warp w = K block w of
//     the chunk): rot4 decode into mma.sync m16n8k16 against x broadcast into the 8 columns, four independent FP32
//     accumulator chains; then the unpooler rows (FP32 FMA);
//   * a latency warpgroup: x_e (every CTA from the raw row itself), the expert inter vectors this CTA's W2 units use,
//     the post-expert norms and weighted sum (expert by expert, as each one's W2 units are in), the FFN boundary.
// Cross-CTA values are epoch-tagged 64-bit {launch epoch, value} stores: a consumer reads them (warp-wide loads of
// 256 contiguous bytes) until they carry this launch's epoch, after one thread per CTA has polled a hint counter.
//
// How it meets the rules:
//  1. CUDA-graph capturable: one launch; no host synchronization; no allocation or host
//     control flow that depends on input values. Which experts and how many units each CTA takes are decided on the
//     device from the routing. Prepare compiles and loads the module and checks that the grid (one CTA per SM) fits,
//     which every cross-CTA wait relies on; those waits all come after griddepcontrol.wait (the pooler done, every CTA
//     resident).
//  2. All work inside the timed call, nothing cached across calls: tagged scratch is ignored unless it carries this
//     launch's epoch; the hint counters come in two banks by epoch parity, each launch clearing the bank the next one
//     uses; every CTA stores the epoch at exit (none can exit before all have read it). Prepare's data comes from the
//     weights only (exact weight layouts, (1 + w) vectors, residual coefficients) and zeroed scratch.
//  3. Precision: NVFP4 expert weights exactly re-encoded (the engine's checked rot4 copies, byte-permuted); BF16
//     unpooler weights as given. Tensor-core inputs are BF16 (x_e, silu(gate) up), the expert outputs cross CTAs in BF16
//     as SGLang's do; everything else is FP32: accumulators, gate / up, the norms, the weighted sum, the unpooler
//     output and the boundary.
//
// Arithmetic (the reference is FP32): x_e = rms(x, 1e-5) (1 + w) in BF16; gate / up FP32 (W13 x_e x global scale);
// inter = silu(gate) up in BF16; y = W2 inter x global scale, y' = y (1 + w) in BF16, rstd_e from its FP32 sum of
// squares (eps 1e-8); moe = sum_e tw_e rstd_e y'_e (FP32); f' = U moe (1 + w) on the 1024 rows of this GPU's slice (zero
// elsewhere); stream2 = alpha2 s1 + beta2 rms(f', 1e-8) over 8192; hidden = rms(stream2, 1e-5) (1 + w) in BF16, with
// the boundary's sums in one hop: sum stream2^2 = sum (alpha2 s1)^2 + 2 r2 sum alpha2 s1 beta2 f' + r2^2 sum (beta2 f')^2.
// With no local expert routed here, moe = 0: the unpooler is skipped (f' = 0 exactly).
//
// The rot4 decode (scale_pairs, dec_rot4) comes from rot4.cuh, shared with moe_cuda.cu and substituted for the
// #include line below by mk_experts.py: it derives from team bigboateng's judged solution (MIT; the notice is in
// rot4.cuh).

typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
typedef unsigned char u8;

#define HID 8192
#define DEXP 4096
#define CHUNK 16384  // an unpooler chunk: 2 rows of 4096 BF16
#define SLOT 18432   // ring slot stride; an expert chunk: 32 rows x 1024 K (records [group][warp][half][1152 B])
#define ECH 18432
#define NLOC 32      // local experts
#define U13 256      // W13 units per expert (32 gate / up paired rows x 4096 K, 4 chunks)
#define U2 128       // W2 units per expert (32 rows x 4096 K)
#define NUNP 512     // unpooler chunks (2 rows of the 1024-row slice)
#define NTHR 416

#define OFF_RED 0                  // scratch (+608) | route (+768) | f_s (+896) | red3 (+1152) | dry scratch (+3200)
#define OFF_BAR 4096               // full[16], empty[16], rtbar, xebar, ibar[2], moebar, ifree[2]
#define OFF_XE 5120                // x_e (BF16 [4096], 16-byte chunks swizzled)
#define OFF_IB0 (OFF_XE + 8192)    // the inter vectors of this CTA's W2 units (alternating)
#define OFF_IB1 (OFF_XE + 16384)
#define OFF_MOE OFF_XE             // the moe vector (FP32 [4096]), once every expert's W2 units are in
#define OFF_RING 29696
#define RT_NE (OFF_RED + 768)      // routing: live local slots, their local ids, their weights
#define RT_LID (OFF_RED + 772)
#define RT_TW (OFF_RED + 804)
#define OFF_FS (OFF_RED + 896)     // this CTA's unpooler outputs (<= 64)
#define OFF_RED3 (OFF_RED + 1152)  // expert units' per-warp partials [group][parity][warp][32 rows]
#define OFF_DRY (OFF_RED + 3200)   // the dry passes' scratch (768 B)
#define BAR_RT 32
#define BAR_XE 33
#define BAR_IB 34                  // + buffer
#define BAR_MOE 36
#define BAR_IF 37                  // + buffer

// hint counters (relaxed adds, no fences): "probably ready" for one polling thread; the tags make it exact
#define H_I 0      // + slot: W13 half units of that slot's expert written (target 2 x U13)
#define H_YE 8     // + slot: W2 half units of that slot's expert written (target 2 x U2)
#define H_F 16     // CTAs' FFN-boundary partial sums (target grid)
#define NCNT 17
// each counter on its own 1 KB; two banks, by the launch epoch's parity: a launch clears the next one's bank
#define CNT(i) (p.cnt + ((E & 1u) * NCNT + (i)) * 256)
#define EPOCHW (p.cnt + 2 * NCNT * 256)

extern __shared__ __align__(1024) u8 smem[];

struct Params {
    const u16* x_raw; const int* topk_ids; const float* topk_w; const int* local_start; const float* s_in;
    const u8* rec13; const u8* rec2; const float* gs13; const float* gs2; const float* pw; const u16* wpre;
    const u16* wunp; const float* wpost; const float* alpha2; const float* beta2; const float* wnext;
    u64* inter; u64* y; u64* part_ss; u64* part_d; int* cnt; u64* stamps;
    float* out_stream; u16* out_hidden;
    int ns; int infl; int poll_ns; int evf; int stamp_on; int dbg; int early;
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
__device__ __forceinline__ u32 lds32(u32 a) {
    u32 v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory"); return v; }
__device__ __forceinline__ void sts32(u32 a, u32 v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
__device__ __forceinline__ void sts128(u32 a, uint4 v) {
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory"); }
__device__ __forceinline__ int ld_relaxed(const int* p) {
    int v; asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ u64 gtimer() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void bar_sync(u32 id, u32 n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ float bf_lo(u32 w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(u32 w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ u32 pack_bf16(float lo, float hi) {
    u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
__device__ __forceinline__ u16 f2bf(float x) { u16 h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x)); return h; }
__device__ __forceinline__ void mma16816(float& c0, float& c1, float& c2, float& c3, u32 a0, u32 a1, u32 a2, u32 a3,
                                         u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%0, %1, %2, %3};" : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// epoch-tagged values: u64 = tag (bits 0-31) | value (bits 32-63), one single-copy-atomic 64-bit access
__device__ __forceinline__ void tput(u64* p, u32 e, float v) {
    const u64 w = (u64)e | ((u64)__float_as_uint(v) << 32);
    asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(p), "l"(w) : "memory");
}
__device__ __forceinline__ void tput_u(u64* p, u32 e, u32 v) {  // a 32-bit payload (two BF16 values)
    const u64 w = (u64)e | ((u64)v << 32);
    asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(p), "l"(w) : "memory");
}
__device__ __forceinline__ u64 tld(const u64* p) {
    u64 w; asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(w) : "l"(p) : "memory"); return w;
}
__device__ __forceinline__ float tval(u64 w) { return __uint_as_float((u32)(w >> 32)); }
// n tagged values p[0], p[S], .. (all requests in flight together), spun on until all carry the epoch (dry: no spin)
template <int N, int S = 1>
__device__ __forceinline__ void tgetn_u(const u64* p, u32 e, u32* out, bool dry = false) {
    u64 w[N];
    #pragma unroll
    for (int i = 0; i < N; i++) w[i] = tld(p + i * S);
    while (true) {
        bool ok = true;
        #pragma unroll
        for (int i = 0; i < N; i++) ok &= ((u32)w[i] == e);
        if (ok || dry) break;
        __nanosleep(20);
        #pragma unroll
        for (int i = 0; i < N; i++) if ((u32)w[i] != e) w[i] = tld(p + i * S);
    }
    #pragma unroll
    for (int i = 0; i < N; i++) out[i] = (u32)(w[i] >> 32);
}
__device__ __forceinline__ void hint(int* c) { asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;" :: "l"(c) : "memory"); }
__device__ __forceinline__ void red_add(int* c, int v) {
    asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;" :: "l"(c), "r"(v) : "memory"); }
__device__ __forceinline__ void wait_hint(const int* c, int target, int ns) {
    while (ld_relaxed(c) < target) __nanosleep(ns);
}
__device__ __forceinline__ void stamp(const Params& p, int i) {
    if (p.stamp_on) p.stamps[blockIdx.x * 32 + i] = gtimer();
}
__device__ __forceinline__ int part(int n, int i, int m) { return (int)(((long long)n * i) / m); }
// This CTA's expert work: npair unit pairs pp = c, c + grid, .. (see gemv_units), then at most one single unit decoded
// by both groups at once: the pairs past the last full round, as single units one per CTA when they fit (2 R <= grid)
// and are all W2 (W13 work must come before W2 work in every CTA), else as one more pair for the first R CTAs.
// Every CTA's total is then within half a pair of the others'. At one expert all W2 work waits for the whole W13, so
// W13 goes as pairs and W2 as single units, one per CTA: the wait is followed by one unit, not a pair, in every CTA.
__device__ __forceinline__ void work_split(int ne, int& npair, int& single) {
    const int nc = gridDim.x, c = blockIdx.x;
    if (ne == 1 && U2 <= nc) { npair = c < U13 / 2 ? 1 : 0; single = c < U2 ? U13 + c : -1; return; }
    const int P = ne * (U13 + U2) / 2, P13 = ne * U13 / 2, rounds = P / nc, P0 = rounds * nc, R = P - P0;
    if (2 * R <= nc && P0 >= P13) { npair = rounds; single = c < 2 * R ? 2 * P0 + c : -1; }
    else { npair = rounds + (c < R ? 1 : 0); single = -1; }
}
#include "rot4.cuh"
// x_e / inter vectors in shared memory: BF16 [16 K blocks][4 q][64 B]; thread q's 16-byte chunk c of a K block at
// q * 128 + ((c ^ 2q) << 4), so the four q of a quarter warp hit different banks
__device__ __forceinline__ u32 vswz(int k) {  // byte offset of element k (a multiple of 8)
    const int kb = k >> 8, q = (k >> 6) & 3, c = (k >> 3) & 7;
    return (u32)(kb * 512 + q * 128 + ((c ^ (2 * q)) << 4));
}
// sums of 4 floats over the 128 latency threads in a fixed order (xor trees, then 4 warps in order)
__device__ __forceinline__ void group_sum4(float (&v)[4], float* scratch, int lt) {
    #pragma unroll
    for (int i = 0; i < 4; i++) v[i] = warp_sum(v[i]);
    if ((lt & 31) == 0) {
        #pragma unroll
        for (int i = 0; i < 4; i++) scratch[(lt >> 5) * 4 + i] = v[i];
    }
    bar_sync(1, 128);
    #pragma unroll
    for (int i = 0; i < 4; i++) v[i] = (scratch[i] + scratch[4 + i]) + (scratch[8 + i] + scratch[12 + i]);
    bar_sync(1, 128);
}

// ---------------------------------------------------------------------------------------------------------------
// GEMV groups (G = 0, 1; gt = 0..127): the CTA's expert unit pairs, then its unpooler rows. Pair pp = units 2 pp, 2 pp + 1
// of the list (the same expert and kind: U13, U2 and the W13 / W2 boundary are even); pairs pp = c, c + grid, ..: group
// G takes unit 2 pp + G, whose chunks the producer puts in the ring slots of parity G (it interleaves the pair's chunks;
// the ring is even). Warp gw takes K block gw of each chunk for both 16-row blocks of the unit: two independent
// accumulator sets of four mma chains each, x loaded once for both; a unit's four per-warp partials are summed in a
// fixed order through shared memory, and warp 0 runs its epilogue (lane = row: rows 16 rb + r, rb = lane >> 4).
__device__ __forceinline__ void gemv_units(const Params& p, u32 sbase, int G, u32 E, int gt, int NS, int& s, u32& ph) {
    const u32 full = sbase + OFF_BAR, empty = full + 16 * 8;
    const int gw = gt >> 5, lane = gt & 31, q = lane & 3, i = lane >> 2;
    const int nc = gridDim.x, c = blockIdx.x;
    mbar_wait(full + BAR_RT * 8, 0);
    const int ne = *(const int*)(smem + RT_NE);
    const int T13 = ne * U13;
    int npair, single;
    work_split(ne, npair, single);
    float* red = (float*)(smem + OFF_RED3) + G * 256;  // [parity][warp][32 rows]
    int j2 = 0;  // this CTA's W2 entries so far: entry j2's inter vector is in buffer j2 & 1 (its (j2 >> 1)-th staging)
    int it = 0;
    #pragma unroll 1
    for (int pp = c; it < npair; pp += nc, it++) {
        if (it == 0 && 2 * c < T13) mbar_wait(full + BAR_XE * 8, 0);
        const int v = 2 * pp + G;
        const bool is13 = v < T13;
        const int w = is13 ? v : v - T13;
        const int slot = is13 ? w / U13 : w / U2, u = is13 ? w % U13 : w % U2;
        const int lid = *(const int*)(smem + RT_LID + 4 * slot);
        u32 xb = sbase + OFF_XE;
        if (!is13) {
            xb = sbase + ((j2 & 1) ? OFF_IB1 : OFF_IB0);
            mbar_wait(full + (BAR_IB + (j2 & 1)) * 8, (j2 >> 1) & 1);  // its inter vector is staged
        }
        // the epilogue's inputs (warp 0), loaded before the unit's chunks: the global scale, (1 + w) of the W2 rows
        const float gsc = gw == 0 ? (is13 ? p.gs13[lid] : p.gs2[lid]) * 128.f : 0.f;
        const float pwv = (!is13 && gw == 0) ? p.pw[32 * u + lane] : 0.f;
        float ca[2][4][4];  // [row block][word index jj][mma accumulators]: eight independent chains
        #pragma unroll
        for (int rb = 0; rb < 2; rb++)
            #pragma unroll
            for (int jj = 0; jj < 4; jj++) { ca[rb][jj][0] = 0.f; ca[rb][jj][1] = 0.f; ca[rb][jj][2] = 0.f; ca[rb][jj][3] = 0.f; }
        #pragma unroll 1
        for (int kk = 0; kk < 8; kk++, s = (s + 1 == NS) ? 0 : s + 1, ph ^= (s == 0)) {
            if ((kk & 1) != G) continue;  // the other group's unit
            const int ch = kk >> 1;
            mbar_wait(full + s * 8, ph);
            const u32 wb = sbase + OFF_RING + s * SLOT + gw * 2304;  // + rb * 4 * 2304
            const u32 xk = xb + (4 * ch + gw) * 512 + q * 128;
            if (!(p.dbg & 1)) {
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    uint4 xv[4];
                    #pragma unroll
                    for (int jj = 0; jj < 4; jj++) xv[jj] = lds128(xk + (((4 * h + jj) ^ (2 * q)) << 4));
                    #pragma unroll
                    for (int rb = 0; rb < 2; rb++) {
                        const u32 wr = wb + rb * 4 * 2304 + h * 1152;
                        const uint4 w0 = lds128(wr + lane * 16), w8 = lds128(wr + 512 + lane * 16);
                        u32 se, so;
                        scale_pairs(lds32(wr + 1024 + lane * 4), se, so);
                        const u32 wa[4] = {w0.x, w0.y, w0.z, w0.w}, wc[4] = {w8.x, w8.y, w8.z, w8.w};
                        #pragma unroll
                        for (int jj = 0; jj < 4; jj++) {
                            u32 a[8];
                            dec_rot4(wa[jj], wc[jj], jj < 2 ? se : so, a);
                            float* cc = ca[rb][jj];
                            mma16816(cc[0], cc[1], cc[2], cc[3], a[0], a[1], a[2], a[3], xv[jj].x, xv[jj].y);
                            mma16816(cc[0], cc[1], cc[2], cc[3], a[4], a[5], a[6], a[7], xv[jj].z, xv[jj].w);
                        }
                    }
                }
            }
            __syncwarp();
            if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], 2;" :: "r"(empty + s * 8) : "memory");
        }
        // unit end: lanes q = 0 hold rows i (c0) and i + 8 (c2) of each row block; the next unit uses the other buffer
        float* rbuf = red + (it & 1) * 128;
        if (q == 0) {
            #pragma unroll
            for (int rb = 0; rb < 2; rb++) {
                rbuf[gw * 32 + 16 * rb + i] = (ca[rb][0][0] + ca[rb][1][0]) + (ca[rb][2][0] + ca[rb][3][0]);
                rbuf[gw * 32 + 16 * rb + 8 + i] = (ca[rb][0][2] + ca[rb][1][2]) + (ca[rb][2][2] + ca[rb][3][2]);
            }
        }
        bar_sync(2 + G, 128);
        if (!is13) {  // this group is done with the inter buffer
            if (gt == 0) mbar_arrive(full + (BAR_IF + (j2 & 1)) * 8);
            j2++;
        }
        if (gw == 0) {  // lane = row 16 rb + r of the unit
            const int rb = lane >> 4, r = lane & 15;
            const float acc = ((rbuf[lane] + rbuf[32 + lane]) + (rbuf[64 + lane] + rbuf[96 + lane])) * gsc;
            if (is13) {  // rows r < 8 gate, r >= 8 up of inter columns 16 u + 8 rb + (r & 7): silu(gate) up, BF16 pairs
                const float up = __shfl_down_sync(0xffffffffu, acc, 8, 16);
                const float iv = acc / (1.f + __expf(-acc)) * up;
                const float ivn = __shfl_down_sync(0xffffffffu, iv, 1, 16);
                if (r < 8 && !(r & 1)) tput_u(p.inter + slot * 2048 + 8 * u + 4 * rb + (r >> 1), E, pack_bf16(iv, ivn));
                __syncwarp();
                if (lane == 0) red_add(CNT(H_I + slot), 2);  // (the counts are in half units)
            } else {  // y (1 + w) of rows 32 u + lane, BF16 pairs, and each row block's sum of squares
                const float yr = bf_lo((u32)f2bf(acc * pwv));
                const float yn = __shfl_down_sync(0xffffffffu, yr, 1);
                if (!(lane & 1)) tput_u(p.y + slot * 2048 + 16 * u + (lane >> 1), E, pack_bf16(yr, yn));
                float ss = yr * yr;
                ss += __shfl_xor_sync(0xffffffffu, ss, 8); ss += __shfl_xor_sync(0xffffffffu, ss, 4);
                ss += __shfl_xor_sync(0xffffffffu, ss, 2); ss += __shfl_xor_sync(0xffffffffu, ss, 1);
                if (r == 0) tput(p.part_ss + slot * 256 + 2 * u + rb, E, ss);
                __syncwarp();
                if (lane == 0) red_add(CNT(H_YE + slot), 2);
            }
        }
        if (it == 0 && G == 0 && gt == 0) stamp(p, 4);
        if (is13 && 2 * (pp + nc) >= T13 && G == 0 && gt == 0) stamp(p, 5);
    }
    // Past the pairs both groups read every chunk. In pair mode a group never waits on the other group's slots, so it
    // could be two phases behind on one of them, where a parity wait passes early; both groups meet here first (each
    // slot's last pair chunk is then consumed, and its next fill waits for both groups).
    asm volatile("bar.sync 6, 256;" ::: "memory");
    // the single unit (W2): both groups on each of its chunks, group G its rows 16 G .. + 15, warp gw K block gw
    if (single >= 0) {
        const int w = single - T13, slot = w / U2, u = w % U2;
        const int lid = *(const int*)(smem + RT_LID + 4 * slot);
        const u32 xb = sbase + ((j2 & 1) ? OFF_IB1 : OFF_IB0);
        mbar_wait(full + (BAR_IB + (j2 & 1)) * 8, (j2 >> 1) & 1);
        const float gsc = (gw == 0 && lane < 16) ? p.gs2[lid] * 128.f : 0.f;
        const float pwv = (gw == 0 && lane < 16) ? p.pw[32 * u + 16 * G + lane] : 0.f;
        float ca[4][4];
        #pragma unroll
        for (int jj = 0; jj < 4; jj++) { ca[jj][0] = 0.f; ca[jj][1] = 0.f; ca[jj][2] = 0.f; ca[jj][3] = 0.f; }
        #pragma unroll 1
        for (int ch = 0; ch < 4; ch++, s = (s + 1 == NS) ? 0 : s + 1, ph ^= (s == 0)) {
            mbar_wait(full + s * 8, ph);
            const u32 wr0 = sbase + OFF_RING + s * SLOT + (G * 4 + gw) * 2304;
            const u32 xk = xb + (4 * ch + gw) * 512 + q * 128;
            if (!(p.dbg & 1)) {
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    const u32 wr = wr0 + h * 1152;
                    const uint4 w0 = lds128(wr + lane * 16), w8 = lds128(wr + 512 + lane * 16);
                    u32 se, so;
                    scale_pairs(lds32(wr + 1024 + lane * 4), se, so);
                    const u32 wa[4] = {w0.x, w0.y, w0.z, w0.w}, wc[4] = {w8.x, w8.y, w8.z, w8.w};
                    #pragma unroll
                    for (int jj = 0; jj < 4; jj++) {
                        const uint4 xv = lds128(xk + (((4 * h + jj) ^ (2 * q)) << 4));
                        u32 a[8];
                        dec_rot4(wa[jj], wc[jj], jj < 2 ? se : so, a);
                        mma16816(ca[jj][0], ca[jj][1], ca[jj][2], ca[jj][3], a[0], a[1], a[2], a[3], xv.x, xv.y);
                        mma16816(ca[jj][0], ca[jj][1], ca[jj][2], ca[jj][3], a[4], a[5], a[6], a[7], xv.z, xv.w);
                    }
                }
            }
            __syncwarp();
            if (lane == 0) mbar_arrive(empty + s * 8);
        }
        float* rbuf = red + (it & 1) * 128;  // [warp][16 rows]
        if (q == 0) {
            rbuf[gw * 16 + i] = (ca[0][0] + ca[1][0]) + (ca[2][0] + ca[3][0]);
            rbuf[gw * 16 + 8 + i] = (ca[0][2] + ca[1][2]) + (ca[2][2] + ca[3][2]);
        }
        bar_sync(2 + G, 128);
        if (gt == 0) mbar_arrive(full + (BAR_IF + (j2 & 1)) * 8);
        if (gw == 0 && lane < 16) {  // y (1 + w) of rows 32 u + 16 G + lane, BF16 pairs, and their sum of squares
            const float acc = ((rbuf[lane] + rbuf[16 + lane]) + (rbuf[32 + lane] + rbuf[48 + lane])) * gsc;
            const float yr = bf_lo((u32)f2bf(acc * pwv));
            const float yn = __shfl_down_sync(0xffffu, yr, 1);
            if (!(lane & 1)) tput_u(p.y + slot * 2048 + 16 * u + 8 * G + (lane >> 1), E, pack_bf16(yr, yn));
            float ss = yr * yr;
            ss += __shfl_xor_sync(0xffffu, ss, 8); ss += __shfl_xor_sync(0xffffu, ss, 4);
            ss += __shfl_xor_sync(0xffffu, ss, 2); ss += __shfl_xor_sync(0xffffu, ss, 1);
            if (lane == 0) tput(p.part_ss + slot * 256 + 2 * u + G, E, ss);
            __syncwarp(0xffffu);
            if (lane == 0) red_add(CNT(H_YE + slot), 1);
        }
    }
    if (G == 0 && gt == 0) stamp(p, 7);
}

// unpooler rows: chunk ci holds rows 2 (uc0 + ci), + 1; group G takes row G, against moe (FP32, shared memory); the
// results go to the latency group (barrier 7). None when no local expert is routed here (moe = 0). Pass 0
// (ME_WARM & 8): dry, while moe is on its way
__device__ __forceinline__ void gemv_unpool(const Params& p, u32 sbase, int G, int gt, int NS, int& s, u32& ph) {
    const u32 full = sbase + OFF_BAR, empty = full + 16 * 8;
    const int gw = gt >> 5, lane = gt & 31, nc = gridDim.x, c = blockIdx.x;
    const int ne = *(const int*)(smem + RT_NE);
    const int uc0 = part(NUNP, c, nc), nu1 = ne > 0 ? part(NUNP, c + 1, nc) - uc0 : 0;
    #pragma unroll 1
    for (int pass = (p.dbg & 8) && nu1 > 0 ? 0 : 1; pass < 2; pass++) {
        const bool dry = pass == 0;
        const int nu = dry ? 1 : nu1;
        if (nu == 0) continue;
        if (!dry) mbar_wait(full + BAR_MOE * 8, 0);
        float mv[32];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const float4 a = *(const float4*)(smem + OFF_MOE + (j * 1024 + gt * 8) * 4);
            const float4 b = *(const float4*)(smem + OFF_MOE + (j * 1024 + gt * 8 + 4) * 4);
            mv[8 * j + 0] = a.x; mv[8 * j + 1] = a.y; mv[8 * j + 2] = a.z; mv[8 * j + 3] = a.w;
            mv[8 * j + 4] = b.x; mv[8 * j + 5] = b.y; mv[8 * j + 6] = b.z; mv[8 * j + 7] = b.w;
        }
        float* redg = dry ? (float*)(smem + OFF_DRY) : (float*)(smem + OFF_RED) + G * 8;
        float* fs = dry ? (float*)(smem + OFF_DRY) + 16 : (float*)(smem + OFF_FS);
        #pragma unroll 1
        for (int ci = 0; ci < nu; ci++) {
            if (!dry) mbar_wait(full + s * 8, ph);
            const u8* wb = smem + OFF_RING + s * SLOT + G * 8192;
            uint4 w[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) w[j] = *(const uint4*)(wb + (j * 1024 + gt * 8) * 2);
            float a0 = 0.f, a1 = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const float* m = mv + 8 * j;
                a0 = fmaf(bf_lo(w[j].x), m[0], a0); a1 = fmaf(bf_hi(w[j].x), m[1], a1);
                a0 = fmaf(bf_lo(w[j].y), m[2], a0); a1 = fmaf(bf_hi(w[j].y), m[3], a1);
                a0 = fmaf(bf_lo(w[j].z), m[4], a0); a1 = fmaf(bf_hi(w[j].z), m[5], a1);
                a0 = fmaf(bf_lo(w[j].w), m[6], a0); a1 = fmaf(bf_hi(w[j].w), m[7], a1);
            }
            __syncwarp();
            if (lane == 0 && !dry) mbar_arrive(empty + s * 8);
            const float vsum = warp_sum(a0 + a1);
            float* rb = redg + (ci & 1) * 4;
            if (lane == 0) rb[gw] = vsum;
            bar_sync(2 + G, 128);
            if (gt == 0) fs[2 * ci + G] = (rb[0] + rb[1]) + (rb[2] + rb[3]);
            if (!dry) { s = (s + 1 == NS) ? 0 : s + 1; ph ^= (s == 0); }
        }
    }
    if (G == 0 && gt == 0) stamp(p, 9);
    asm volatile("bar.arrive 7, 384;" ::: "memory");  // f_s to the latency group
}

// ---------------------------------------------------------------------------------------------------------------
// Latency group (lt = 0..127).
// x_e: rms (1e-5) x (1 + w) of the raw pooler row, every CTA for itself (thread lt: columns 32 lt .. + 31)
__device__ __forceinline__ void stage_xe(const Params& p, u32 sbase, int lt, u32 E, bool dry) {
    float* scratch = (float*)(smem + OFF_RED + 608);
    uint4 wv[4], xv[4];
    #pragma unroll
    for (int m = 0; m < 4; m++) wv[m] = *(const uint4*)(p.wpre + 32 * lt + 8 * m);  // a weight: any time
    if (!dry) asm volatile("griddepcontrol.wait;" ::: "memory");  // the pooler's row
    #pragma unroll
    for (int m = 0; m < 4; m++)
        asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(xv[m].x), "=r"(xv[m].y), "=r"(xv[m].z), "=r"(xv[m].w)
                     : "l"(p.x_raw + 32 * lt + 8 * m));
    if (lt == 0 && !dry) stamp(p, 2);
    if (!dry) {  // ZSKIP: no local expert routed here -> no W13 unit needs x_e (moe = 0): skip its norm and store
        mbar_wait(sbase + OFF_BAR + BAR_RT * 8, 0);
        if (*(const int*)(smem + RT_NE) == 0) return;
    }
    float ss[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int m = 0; m < 4; m++) {
        const u32 xw[4] = {xv[m].x, xv[m].y, xv[m].z, xv[m].w};
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            ss[k] = fmaf(bf_lo(xw[k]), bf_lo(xw[k]), ss[k]);
            ss[k] = fmaf(bf_hi(xw[k]), bf_hi(xw[k]), ss[k]);
        }
    }
    ss[0] = (ss[0] + ss[1]) + (ss[2] + ss[3]);
    group_sum4(ss, scratch, lt);
    const float rs = rsqrtf(ss[0] * (1.f / DEXP) + 1e-5f);
    const u32 dst = sbase + (dry ? OFF_IB1 : OFF_XE);
    #pragma unroll
    for (int m = 0; m < 4; m++) {
        const u32 xw[4] = {xv[m].x, xv[m].y, xv[m].z, xv[m].w}, ww[4] = {wv[m].x, wv[m].y, wv[m].z, wv[m].w};
        u32 o4[4];
        #pragma unroll
        for (int k = 0; k < 4; k++)
            o4[k] = pack_bf16(bf_lo(xw[k]) * rs * (1.f + bf_lo(ww[k])), bf_hi(xw[k]) * rs * (1.f + bf_hi(ww[k])));
        sts128(dst + vswz(32 * lt + 8 * m), make_uint4(o4[0], o4[1], o4[2], o4[3]));
    }
    bar_sync(1, 128);
    if (lt == 0 && !dry) { mbar_arrive(sbase + OFF_BAR + BAR_XE * 8); stamp(p, 3); }
}

// hop D: the unpooler rows' results (f_s, barrier 7 with the GEMV groups), this CTA's partial sums, then everyone's,
// then stream2 and the next attention input for this CTA's rows / columns. dry: no barrier 7, no waits, no stores
__device__ __forceinline__ void stage_hopd(const Params& p, u32 sbase, int lt, u32 E, bool hr, bool hf, int jr, int ncol,
                                           int cb, float s1r, float alr, float ber, float wnr, float wpo,
                                           const float (&s1c)[2], const float (&alc)[2], const float (&wnc)[2], bool dry) {
    const int nc = gridDim.x, c = blockIdx.x;
    float* scratch = (float*)(smem + OFF_RED + 608);
    if (!dry) asm volatile("bar.sync 7, 384;" ::: "memory");
    float ps4[4] = {0.f, 0.f, 0.f, 0.f};  // sum (alpha2 s1)^2, f'^2, alpha2 s1 beta2 f', (beta2 f')^2
    float fp = 0.f;
    if (hr) {
        fp = hf ? ((const float*)(smem + OFF_FS))[lt] * wpo : 0.f;
        const float as = alr * s1r, bf = ber * fp;
        ps4[0] = as * as; ps4[1] = fp * fp; ps4[2] = as * bf; ps4[3] = bf * bf;
    }
    #pragma unroll
    for (int i = 0; i < 2; i++) { const float as = alc[i] * s1c[i]; ps4[0] = fmaf(as, as, ps4[0]); }
    group_sum4(ps4, scratch, lt);
    if (lt < 4 && !dry) tput(p.part_d + c * 4 + lt, E, lt == 0 ? ps4[0] : lt == 1 ? ps4[1] : lt == 2 ? ps4[2] : ps4[3]);
    bar_sync(1, 128);
    if (lt == 0 && !dry) { hint(CNT(H_F)); wait_hint(CNT(H_F), nc, p.poll_ns); stamp(p, 10); }
    bar_sync(1, 128);
    float tot[4] = {0.f, 0.f, 0.f, 0.f};
    {  // CTAs lt and lt + 128 (grid <= 256): all 8 loads in flight at once
        const u64* pd = p.part_d + (dry ? 0 : lt * 4);
        const bool one = lt < nc, two = lt + 128 < nc;
        u64 w8[8];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            w8[i] = one ? tld(pd + i) : (u64)E;
            w8[4 + i] = two ? tld(pd + (dry ? 0 : 512) + i) : (u64)E;
        }
        while (!dry) {
            bool ok = true;
            #pragma unroll
            for (int i = 0; i < 8; i++) ok &= ((u32)w8[i] == E);
            if (ok) break;
            __nanosleep(20);
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                if ((u32)w8[i] != E) w8[i] = tld(pd + i);
                if ((u32)w8[4 + i] != E) w8[4 + i] = tld(pd + 512 + i);
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; i++) tot[i] = tval(w8[i]) + tval(w8[4 + i]);  // (a missing second CTA: tag only, 0.0)
    }
    group_sum4(tot, scratch, lt);
    const float r2 = rsqrtf(tot[1] * (1.f / HID) + 1e-8f);
    const float s2 = tot[0] + 2.f * r2 * tot[2] + r2 * r2 * tot[3];
    const float rs2 = rsqrtf(s2 * (1.f / HID) + 1e-5f);
    if (hr && !dry) {
        const float v = alr * s1r + ber * (r2 * fp);
        p.out_stream[jr] = v;
        p.out_hidden[jr] = f2bf(v * rs2 * wnr);
    }
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        if (lt + 128 * i < ncol && !dry) {
            const int col = cb + lt + 128 * i;
            const float v = alc[i] * s1c[i];
            p.out_stream[col] = v;
            p.out_hidden[col] = f2bf(v * rs2 * wnc[i]);
        }
    }
    if (lt == 0 && !dry) stamp(p, 11);
}

__device__ void latency_group(const Params& p, u32 sbase, int lt, u32 E) {
    const int nc = gridDim.x, c = blockIdx.x;
    const u32 full = sbase + OFF_BAR;
    float* scratch = (float*)(smem + OFF_RED + 608);
    const bool warm = (p.dbg & 2) != 0;
    // hop D's geometry: this CTA's unpooler rows 2 uc0 + lt (lt < nr) and output columns cb + lt + 128 i (>= 1024)
    const int uc0 = part(NUNP, c, nc), nr = 2 * (part(NUNP, c + 1, nc) - uc0), jr = 2 * uc0 + lt;
    const int cb = 1024 + part(HID - 1024, c, nc), ncol = 1024 + part(HID - 1024, c + 1, nc) - cb;
    const bool hr = lt < nr;
    float s1r = 0.f, alr = 0.f, ber = 0.f, wnr = 0.f, wpo = 0.f, s1c[2] = {0.f, 0.f}, alc[2] = {0.f, 0.f}, wnc[2] = {0.f, 0.f};
    // hop D's inputs: the weights before the PDL wait (they land while the pooler runs), stream1 (from the attention
    // boundary, complete) after it
    if (hr) { alr = p.alpha2[jr]; ber = p.beta2[jr]; wnr = p.wnext[jr]; wpo = p.wpost[jr]; }
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        const int col = cb + lt + 128 * i;
        if (lt + 128 * i < ncol) { alc[i] = p.alpha2[col]; wnc[i] = p.wnext[col]; }
    }
    stage_xe(p, sbase, lt, E, false);
    if (hr) s1r = __ldcg(p.s_in + jr);
    #pragma unroll
    for (int i = 0; i < 2; i++)
        if (lt + 128 * i < ncol) s1c[i] = __ldcg(p.s_in + cb + lt + 128 * i);
    // the inter vector of each of this CTA's W2 units, in turn into buffer j2 & 1 once both groups are done with that
    // buffer's previous unit
    mbar_wait(full + BAR_RT * 8, 0);
    const int ne = *(const int*)(smem + RT_NE);
    const int T13 = ne * U13;
    {
        const int P13 = T13 / 2;  // unit pairs (see gemv_units)
        int npair, single;
        work_split(ne, npair, single);
        const int e_single = single >= 0 ? (single - T13) / U2 : -1;
        int j2 = 0;
        #pragma unroll 1
        for (int i = 0; i < npair + (single >= 0 ? 1 : 0); i++) {
            const int v = c + i * nc;  // pair (or, past npair, the single unit)
            if (i < npair && v < P13) continue;  // a W13 pair
            const int e = i < npair ? (v - P13) / (U2 / 2) : e_single;
            if (j2 >= 2) mbar_wait(full + (BAR_IF + (j2 & 1)) * 8, ((j2 >> 1) - 1) & 1);
            if (lt == 0) wait_hint(CNT(H_I + e), 2 * U13, p.poll_ns);
            bar_sync(1, 128);
            u32 iv[16];
            tgetn_u<16, 128>(p.inter + e * 2048 + lt, E, iv);  // columns 2 (lt + 128 i), + 1
            const u32 ib = sbase + ((j2 & 1) ? OFF_IB1 : OFF_IB0);
            #pragma unroll
            for (int m = 0; m < 16; m++) {
                const int col = 2 * (lt + 128 * m);
                sts32(ib + vswz(col & ~7) + (col & 7) * 2, iv[m]);
            }
            bar_sync(1, 128);
            if (lt == 0) { mbar_arrive(full + (BAR_IB + (j2 & 1)) * 8); stamp(p, 6); }
            j2++;
        }
    }
    // p.dbg & 2 (off in the layer): hop D's code run dry while the expert units stream (it runs once per launch)
    if (warm) stage_hopd(p, sbase, lt, E, hr, false, jr, ncol, cb, s1r, alr, ber, wnr, wpo, s1c, alc, wnc, true);
    // moe, expert by expert as each one's W2 units are in (the first ones' overlap the others' W2): its 256 partial sums
    // of squares (two per thread) and its 2048 y pairs (16 per thread) in one round trip
    {
        float acc[32];
        #pragma unroll
        for (int k = 0; k < 32; k++) acc[k] = 0.f;
        #pragma unroll 1
        for (int e = 0; e < ne; e++) {
            if (lt == 0) wait_hint(CNT(H_YE + e), 2 * U2, p.poll_ns);
            bar_sync(1, 128);
            const u64* ya = p.y + e * 2048 + lt;  // pairs lt + 128 k: columns 2 (lt + 128 k), + 1
            const u64* sa = p.part_ss + e * 256 + lt;
            u64 w[18];
            #pragma unroll
            for (int k = 0; k < 16; k++) w[k] = tld(ya + 128 * k);
            w[16] = tld(sa); w[17] = tld(sa + 128);
            while (true) {
                bool ok = true;
                #pragma unroll
                for (int k = 0; k < 18; k++) ok &= ((u32)w[k] == E);
                if (ok) break;
                __nanosleep(20);
                #pragma unroll
                for (int k = 0; k < 16; k++) if ((u32)w[k] != E) w[k] = tld(ya + 128 * k);
                if ((u32)w[16] != E) w[16] = tld(sa);
                if ((u32)w[17] != E) w[17] = tld(sa + 128);
            }
            float s4[4] = {tval(w[16]) + tval(w[17]), 0.f, 0.f, 0.f};
            group_sum4(s4, scratch, lt);
            const float cf = *(const float*)(smem + RT_TW + 4 * e) * rsqrtf(s4[0] * (1.f / DEXP) + 1e-8f);
            #pragma unroll
            for (int k = 0; k < 16; k++) {
                const u32 yv = (u32)(w[k] >> 32);
                acc[2 * k] = fmaf(cf, bf_lo(yv), acc[2 * k]);
                acc[2 * k + 1] = fmaf(cf, bf_hi(yv), acc[2 * k + 1]);
            }
        }
        // every W2 unit is in (this CTA's too): x_e and the inter buffers are free for moe
        float2* md = (float2*)(smem + OFF_MOE) + lt;  // moe columns 2 (lt + 128 k), + 1
        #pragma unroll
        for (int k = 0; k < 16; k++) md[128 * k] = make_float2(acc[2 * k], acc[2 * k + 1]);
    }
    bar_sync(1, 128);
    if (lt == 0) { mbar_arrive(full + BAR_MOE * 8); stamp(p, 8); }
    stage_hopd(p, sbase, lt, E, hr, ne > 0, jr, ncol, cb, s1r, alr, ber, wnr, wpo, s1c, alc, wnc, false);
}

extern "C" __global__ void __launch_bounds__(NTHR, 1) mk_experts(const __grid_constant__ Params p) {
    const u32 sbase = smem_u32(smem);
    const int tid = threadIdx.x, warp = tid >> 5;
    const u32 full = sbase + OFF_BAR, empty = full + 16 * 8;
    const int NS = p.ns;
    const u32 E = (u32)ld_relaxed(EPOCHW) + 1u;  // this launch's epoch (the last one's + 1)
    if (tid == 0) {
        if ((int)blockIdx.x < NCNT) *(p.cnt + ((((E + 1u) & 1u) * NCNT) + blockIdx.x) * 256) = 0;  // the next bank
        for (int i = 0; i < 16; i++) { mbar_init(full + i * 8, 1); mbar_init(empty + i * 8, 8); }
        for (int i = BAR_RT; i <= BAR_MOE; i++) mbar_init(full + i * 8, 1);
        mbar_init(full + BAR_IF * 8, 2); mbar_init(full + (BAR_IF + 1) * 8, 2);  // both groups done with a buffer
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        stamp(p, 0);
    }
    __syncthreads();
    if (warp == 0) {
        if (tid == 0) {  // producer
            if (!p.early) asm volatile("griddepcontrol.wait;" ::: "memory");
            // the routing (complete: see the header): this GPU's live slots in top-k order
            const int4 i0 = *(const int4*)p.topk_ids, i1 = *(const int4*)(p.topk_ids + 4);  // one round trip
            const float4 w0 = *(const float4*)p.topk_w, w1 = *(const float4*)(p.topk_w + 4);
            const int ls = p.local_start[0];
            const int ids[8] = {i0.x, i0.y, i0.z, i0.w, i1.x, i1.y, i1.z, i1.w};
            const float tws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            int ne = 0;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                const int lid = (ids[j] - ls) & 255;  // (id - local_start) mod 256
                if (lid < NLOC) {
                    *(int*)(smem + RT_LID + 4 * ne) = lid;
                    *(float*)(smem + RT_TW + 4 * ne) = tws[j];
                    ne++;
                }
            }
            *(int*)(smem + RT_NE) = ne;
            mbar_arrive(full + BAR_RT * 8);  // release: the stores above are seen by its waiters
            stamp(p, 1);
            if (p.stamp_on && blockIdx.x == 0) p.stamps[31] = (u64)ne;  // the local experts this launch routes
            const int nc = gridDim.x, c = blockIdx.x;
            const int T13 = ne * U13;
            int npair, single;
            work_split(ne, npair, single);
            const int uc0 = part(NUNP, c, nc), nu = ne > 0 ? part(NUNP, c + 1, nc) - uc0 : 0;
            const int NP = 8 * npair, NE = NP + (single >= 0 ? 4 : 0), K = NE + nu;
            const u64 pol = policy_evict_first();
            int s = 0;
            u32 ph = 0;
            #pragma unroll 1
            for (int k = 0; k < K; k++, s = (s + 1 == NS) ? 0 : s + 1, ph ^= (s == 0)) {
                mbar_wait(empty + s * 8, ph ^ 1u);
                if (p.infl < NS && k >= p.infl) {  // at most infl chunks in flight (chunk k - infl's slot not yet reused)
                    int sd = s - p.infl; u32 pd = ph;
                    if (sd < 0) { sd += NS; pd ^= 1u; }
                    mbar_wait(full + sd * 8, pd);
                }
                const u8* src;
                u32 bytes = ECH;
                if (k < NE) {  // pair k >> 3: chunk (k >> 1) & 3 of its unit 2 pp + (k & 1); then the single unit
                    const int v = k < NP ? 2 * (c + (k >> 3) * nc) + (k & 1) : single;
                    const int ch = k < NP ? (k >> 1) & 3 : k - NP;
                    const bool is13 = v < T13;
                    const int w = is13 ? v : v - T13;
                    const int slot = is13 ? w / U13 : w / U2, u = is13 ? w % U13 : w % U2;
                    const int lid = *(const int*)(smem + RT_LID + 4 * slot);
                    src = is13 ? p.rec13 + ((long long)(lid * U13 + u) * 4 + ch) * ECH
                               : p.rec2 + ((long long)(lid * U2 + u) * 4 + ch) * ECH;
                } else {
                    src = (const u8*)(p.wunp + (long long)(uc0 + k - NE) * 2 * DEXP);
                    bytes = CHUNK;
                }
                mbar_expect(full + s * 8, bytes);
                if (p.evf) bulk_g2s_ef(sbase + OFF_RING + s * SLOT, src, bytes, full + s * 8, pol);
                else bulk_g2s(sbase + OFF_RING + s * SLOT, src, bytes, full + s * 8);
            }
        }
    } else if (warp < 5) {
        latency_group(p, sbase, tid - 32, E);
    } else {
        const int G = warp < 9 ? 0 : 1, gt = tid - (G ? 288 : 160);
        int s = 0;
        u32 ph = 0;
        gemv_units(p, sbase, G, E, gt, NS, s, ph);
        gemv_unpool(p, sbase, G, gt, NS, s, ph);
    }
    __syncthreads();
    if (tid == 0) {
        stamp(p, 12);
        // every CTA stores the epoch (the same value): none can get here before every CTA has started and read it
        // (each waits on hints all CTAs contribute to)
        asm volatile("st.relaxed.gpu.global.s32 [%0], %1;" :: "l"(EPOCHW), "r"((int)E) : "memory");
    }
}
""".replace('#include "rot4.cuh"\n', _ROT4_CUH)  # (moe_cuda.py's shared decode)
assert "#include \"rot4.cuh\"" not in _ME_SRC


class _me_Params(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in (
        "x_raw", "topk_ids", "topk_w", "local_start", "s_in", "rec13", "rec2", "gs13", "gs2", "pw", "wpre", "wunp",
        "wpost", "alpha2", "beta2", "wnext", "inter", "y", "part_ss", "part_d", "cnt", "stamps", "out_stream",
        "out_hidden")] + [(n, ctypes.c_int) for n in ("ns", "infl", "poll_ns", "evf", "stamp_on", "dbg", "early")]


def _me_residual(gate):
    w = gate.float() / 0.3
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-3))
    return alpha, beta


def _me_records(c, sc):
    """v2 codes [L, NT, 16, 64, 128] + scale words [L, NT, 16, 64, 16] (uint8) -> records [L, 2 NT, 4, 18432]: unit 2 t +
    half = rows 32 half .. + 31 of tile t, chunk ch = K blocks 4 ch .. 4 ch + 3; inside a chunk [group G][warp w][half
    h][1152 B], (G, w) = rows 16 G .. + 15 of the unit, K block 4 ch + w: [row r's words 4h .. 4h + 3 of lane 4i + q (32
    x 16 B)][row r + 8's (32 x 16 B)][the lane's scale word for that half (32 x 4 B)], r = i. A byte permutation."""
    L, NT, KB = c.shape[:3]
    assert KB == 16 and tuple(c.shape[3:]) == (64, 128) and tuple(sc.shape[3:]) == (64, 16)
    out = torch.empty((L, 2 * NT, 4, 18432), dtype=torch.uint8, device=c.device)
    for e in range(L):  # one expert at a time (bounded temporaries)
        cw = c[e].contiguous().view(NT, 4, 4, 2, 2, 2, 8, 4, 2, 16)  # [t, ch, w, half, G, rr, i, q, h, 16]
        codes = cw.permute(0, 3, 1, 4, 2, 8, 5, 6, 7, 9).reshape(NT, 2, 4, 2, 4, 2, 1024)
        sw = sc[e].contiguous().view(torch.uint8).view(NT, 4, 4, 2, 2, 2, 8, 4, 4)  # [t, ch, w, half, G, rr(=h), i, q, 4]
        scales = sw.permute(0, 3, 1, 4, 2, 5, 6, 7, 8).reshape(NT, 2, 4, 2, 4, 2, 128)
        out[e] = torch.cat([codes, scales], dim=-1).reshape(2 * NT, 4, 18432)
    return out


def me_prepare(weights, v2, device=None):
    """Prepare-time state (weights and constants only): the expert records from the engine's rot4 copies v2 = (c13, s13,
    c2, s2) (engine_prepare(weights, "rot4")), (1 + w) vectors, the FFN residual coefficients, the unpooler slice,
    zeroed tagged scratch and counters; the module compiled and loaded; a CTA's fit on an SM checked (every cross-CTA
    wait relies on all CTAs being resident)."""
    device = device or weights["pooler"].device
    props = torch.cuda.get_device_properties(device)
    nsm = props.multi_processor_count
    smem = min(ME_SMEM_MAX, getattr(props, "shared_memory_per_block_optin", ME_SMEM_MAX))
    ns = min(ME_NS_CAP, (smem - ME_FIXED) // ME_SLOT) & ~1  # even: slot parity = chunk parity (the unit pairs)
    assert ns >= 2, (smem, ns)
    alpha2, beta2 = _me_residual(weights["ffn_residual_gate"])
    one_plus = lambda w: (1.0 + w.float()).contiguous()  # noqa: E731  (the reference's (1 + w) in FP32)
    tagged = lambda n: torch.zeros(n, dtype=torch.int64, device=device)  # noqa: E731
    st = {
        "nsm": nsm, "ns": ns, "smem": ME_FIXED + ns * ME_SLOT,
        "rec13": _me_records(v2[0], v2[1]), "rec2": _me_records(v2[2], v2[3]),
        "gs13": weights["w13_gs"].float().contiguous(), "gs2": weights["w2_gs"].float().contiguous(),
        "pw": one_plus(weights["post_expert_norm"]), "wpre": weights["pre_expert_norm"].contiguous(),
        "wunp": weights["unpooler"][:1024].contiguous(), "wpost": one_plus(weights["post_ffn_norm"][:1024]),
        "alpha2": alpha2.contiguous(), "beta2": beta2.contiguous(), "wnext": one_plus(weights["next_pre_attn_norm"]),
        "inter": tagged(8 * 2048), "y": tagged(8 * 2048), "part_ss": tagged(8 * 256), "part_d": tagged(nsm * 4),
        "cnt": torch.zeros((2 * 17 + 1) * 256, dtype=torch.int32, device=device),  # two counter banks + the epoch
    }
    fn = compile_module(_ME_SRC, "mk_experts.cu", ["--maxrregcount=152", "-lineinfo"]).function("mk_experts", smem=st["smem"])
    per_sm = ctypes.c_int(0)
    _ck(_cuda().cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(per_sm), fn.handle, ME_NTHR,
                                                            ctypes.c_size_t(st["smem"])),
        "cuOccupancyMaxActiveBlocksPerMultiprocessor")
    assert per_sm.value >= 1, "mk_experts: a CTA does not fit on an SM"
    st["fn"] = fn
    return st


def mk_experts(x_raw, topk_ids, topk_w, local_start, stream1, st):
    """The one-token MoE block after the pooler: x_raw (the pooler's raw row, BF16 [1, 4096]), topk_ids int32 [1, 8],
    topk_w FP32 [1, 8], local_start int32 [1], stream1 (the attention boundary's residual, FP32 [1, 8192]) -> (the next
    layer's attention input BF16 [1, 8192], the residual stream FP32 [1, 8192]). Launched with PDL behind g12r, whose
    routing CTA triggers only once the routing is written: the producers read it before their wait."""
    device = x_raw.device
    out_stream = torch.empty((1, 8192), dtype=torch.float32, device=device)
    out_hidden = torch.empty((1, 8192), dtype=torch.bfloat16, device=device)
    pr = _me_Params()
    for name, t in (("x_raw", x_raw), ("topk_ids", topk_ids), ("topk_w", topk_w), ("local_start", local_start),
                    ("s_in", stream1), ("rec13", st["rec13"]), ("rec2", st["rec2"]), ("gs13", st["gs13"]),
                    ("gs2", st["gs2"]), ("pw", st["pw"]), ("wpre", st["wpre"]), ("wunp", st["wunp"]),
                    ("wpost", st["wpost"]), ("alpha2", st["alpha2"]), ("beta2", st["beta2"]), ("wnext", st["wnext"]),
                    ("inter", st["inter"]), ("y", st["y"]), ("part_ss", st["part_ss"]), ("part_d", st["part_d"]),
                    ("cnt", st["cnt"]), ("out_stream", out_stream), ("out_hidden", out_hidden)):
        assert t.is_contiguous()
        setattr(pr, name, t.data_ptr())
    pr.stamps = None
    pr.ns, pr.infl, pr.poll_ns = st["ns"], ME_INFL, ME_POLL_NS
    pr.evf, pr.stamp_on, pr.dbg, pr.early = 1, 0, 0, 1  # evict-first weights; no stamps, no dry passes; routing early
    launch(st["fn"], (st["nsm"],), (ME_NTHR,), st["smem"], [pr], pdl=True)
    return out_hidden, out_stream


# =====================================================================================================================
# layer.py: kernel_fn, the decode layer's dataflow (the judge's timed call).
#
#   x -> qkv projection -> attention (+ q/k norm, RoPE, FP8 K/V store, output norm x sigmoid(gate)) -> o projection
#     -> attention boundary (post-norm, residual, pre-FFN norm) -> router + routing | pooler (side stream / one launch)
#     -> experts (+ post-expert norm and weighted sum) -> unpooler -> FFN boundary (post-norm, residual, next pre-norm)
#
# One call per stage; every dispatch by token count, layer kind and batch is a shape-only branch (the inputs' values
# never pick a path). SM90 only (prepare() refuses other GPUs).
#   - 1 token: g12r (router, routing and the 12-bit pooler in one launch), then mk_experts (experts, unpooler slice and
#     FFN boundary in one persistent kernel), which returns the layer's outputs.
#   - 2-256 tokens: the router GEMM (BF16 hi + lo) and the routing on the side stream beside the pooler; the experts on
#     the persistent engine (8-32 tokens, and off-grid counts) or the CUDA expert kernel (128 / 256 tokens).
# Uses: every other part (attention, dense projections, boundaries, router, experts).
# =====================================================================================================================
def kernel_fn(data, state):
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    window, page1 = cfg["window"], cfg["page_size"] == 1
    tp8 = hq == 16 and hkv == 2 and d == 64  # this GPU's heads under TP8: the custom attention kernels assume them

    # ---- qkv projection (MuseSpark1xAttention.forward)
    fold = 0
    if window and (1 if length == 1 else 8, batch) in QKV_FOLD:  # FP32 split-K partials, summed inside attention
        qkv, fold = _qkv_parts(data["attn_input"], state)
    else:
        # attention launches early behind the qkv GEMM's split-K reduce (PDL) where the attention kernel allows it
        _AD_RED_EARLY[0] = bool((not window and length == 1 and batch >= 16 and page1)
                                or (window and length == 1 and batch in SDEC_EARLYB)
                                or (not window and length == 8 and batch == 1))
        qkv = _dense(data["attn_input"], "qkv_gate", state)
        _AD_RED_EARLY[0] = False

    # ---- attention: q/k norm (+ RoPE), the FP8 store of the new K/V rows, attention, RMSNorm x sigmoid(gate)
    if (not window and length == 8 and (batch >= VERIFY_FP8_MIN_BATCH or batch == 1) and page1
            and tp8):  # full verify blocks
        o = verify_attention(data, cfg, qkv, tokens, AV_B1_CFG if batch == 1 else AV_CFG).view(tokens, hq * d)
    elif window:  # sliding layers
        if length == 1 and batch in SB_M and page1 and not fold:
            o = sb_slide_decode(data, cfg, qkv, tokens, state["cos_sin"])
        elif length == 8 and batch in SV7_M and page1:
            o = sv7_slide_verify(data, cfg, qkv, tokens, state["cos_sin"], fold)
        else:
            o = _fused(data, cfg, qkv, tokens, state["cos_sin"], fold=fold)
        o = o.view(tokens, hq * d)
    elif (not window and length == 1 and (batch >= GLUON_DECODE_MIN_BATCH or batch == 1) and page1
            and tp8):  # full single-token decode
        o = decode_attention(data, cfg, qkv, tokens, AD_B1_CFG if batch == 1 else AD_CFG).view(tokens, hq * d)
    else:  # other full layers (paged caches, small batches, other heads): q/k norm + FP8 store, then the attention
        q8 = _qk_norm_fp8_store(qkv, data, cfg, state["cos_sin"])
        gate = qkv[:, hq * d + 2 * hkv * d:]
        descale = {}
        if cfg["kv_scale"] != 1.0:
            descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                           v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
        merged = length in (1, 8) and batch <= _sfmb(length) and (length, batch) in MERGE_GATE
        if length == 1 and batch >= B_FULL_MIN_BATCH:
            out = _b_full_attention(q8, data)
        elif length in (1, 8) and batch <= _sfmb(length):
            out = _s_full_attention(q8, data, qkv=qkv) if merged else _s_full_attention(q8, data)
        else:
            out = flash_attn_with_kvcache(
                q=q8, k_cache=data["k_cache"], v_cache=data["v_cache"], page_table=data["page_table"],
                cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
                softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True, window_size=(-1, -1),
                scheduler_metadata=data["scheduler_metadata"], **descale)
        if isinstance(out, tuple):
            out = out[0]
        if merged:  # the small-batch merge applied the norm-gate itself
            o = out.reshape(tokens, hq * d)
        else:
            o = state["o_norm_gate"](out.reshape(tokens, hq * d).to(torch.bfloat16), gate)

    # ---- o projection (all-reduce: identity)
    obn = OPRE.get(("sliding" if window else "full", 1 if length == 1 else 8, batch))
    if obn and o.is_contiguous() and tokens <= 32:  # its weight slice in shared memory before the PDL wait
        attn_output = _oproj_pre(o, state["dense"]["o"], obn)
    else:
        attn_output = _dense(o, "o", state)

    # ---- attention boundary, router, routing and pooler (MuseSpark1xMoE._forward_experts)
    split_router = tokens > ROUTER_FP32_MAX_TOKENS
    ffn_input, stream, router_input = _boundary(state["attn_boundary"], "attn", data["stream"], attn_output,
                                                router_dtype=None if split_router else torch.float32)
    main_stream = torch.cuda.current_stream()
    if tokens == 1:  # router, routing and the 12-bit pooler in one launch (g12r)
        if not (ffn_input.is_contiguous() and router_input.dtype == torch.float32 and router_input.is_contiguous()):
            raise RuntimeError("one-token layers run on g12r + mk_experts: contiguous rows, an FP32 router input")
        expert_input, topk_weights, topk_ids = g12r(ffn_input, router_input, state["g12"]["g12r"], data["local_start"])
        route = None
    else:  # the router and routing on the side stream, overlapping the pooler on the main one
        side_stream = state["side_stream"]
        side_stream.wait_stream(main_stream)
        if _pool_norm(tokens):  # the pooler's epilogue applies the pre-expert norm's weight and sums its squares
            _E5_GATHER_NOW[0] = bool(tokens in E5_GATHER and _engine_on(tokens, cfg) and not _cuda_on(tokens, cfg))
            expert_input = _pooler_pe(ffn_input, state, kp=_E5_GATHER_NOW[0])
        else:
            expert_input = _dense(ffn_input, "pooler", state)
        with torch.cuda.stream(side_stream):
            logits = _router_hilo(ffn_input, state["router_hi_t"], state["router_lo_t"])
            topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
            routed = torch.cuda.Event()
            routed.record(side_stream)
            if _cuda_on(tokens, cfg):  # the CUDA expert kernel's routing step
                route = cu_route(topk_ids, data["local_start"], cu_config(_tb(tokens))["nmax"])
            elif _engine_on(tokens, cfg):  # the expert engine's routing step
                route = engine_route(topk_ids, data["local_start"])
            else:
                raise RuntimeError(f"{tokens} tokens: no expert path (ENGINE_M / CU_M cover every token count)")
        main_stream.wait_event(routed)  # routing done; the route may still be running
    if not torch.cuda.is_current_stream_capturing():
        for tensor in (topk_weights, topk_ids):
            tensor.record_stream(main_stream)

    # ---- experts (this GPU's experts start at local_start, as SGLang's expert_map on that EP rank; all-reduce:
    # identity), unpooler and FFN boundary
    if tokens == 1:  # mk_experts: experts, unpooler slice and FFN boundary, returning the layer's outputs
        next_attn_input, stream = mk_experts(expert_input, topk_ids.to(torch.int32).contiguous(),
                                             topk_weights.to(torch.float32).contiguous(), data["local_start"],
                                             stream.contiguous(), state["mexp"])
        return next_attn_input, stream, topk_ids
    seam_np = _seam_np(tokens, cfg)  # the pre-expert norm inside the CUDA kernel's pack
    if not _pool_norm(tokens) and not seam_np:
        expert_input, _, _ = _rms_norm_local_ids(expert_input, state["pre_expert_w"], RMS_EPS, topk_ids,
                                                 data["local_start"])
    main_stream.wait_stream(side_stream)  # the route (side stream) before the experts
    if not torch.cuda.is_current_stream_capturing():
        for tensor in [t for t in route if isinstance(t, torch.Tensor)]:
            tensor.record_stream(main_stream)
    if _cuda_on(tokens, cfg):
        expert_output = cu_experts(expert_input, topk_weights, route, state)  # its pack applies the pre-expert norm
    else:
        expert_output = engine_experts(expert_input, topk_weights, route, state)
    _E5_GATHER_NOW[0] = False
    if tokens <= SLICED_UNPOOL_MAX_TOKENS:
        # The all-gather pads this GPU's slice with zeros: the slice goes into a zeroed row block (columns past the
        # slice are zero from prepare() and never written).
        ffn_output = state["unpool_rows"][:tokens]
        _dense(expert_output, "unpooler", state, out=ffn_output)
    else:
        ffn_output = _dense(expert_output, "unpooler", state)
    # FFN boundary, with the next layer's pre-attention norm (SGLang's JIT kernel)
    next_attn_input, stream, _ = _boundary(state["ffn_boundary"], "ffn", stream, ffn_output)
    return next_attn_input, stream, topk_ids


# =====================================================================================================================
# The muse_attention_decode board adapter (experiments/push/make_attn_board.py): the decode layer's attention above on
# this board's interface. kernel_fn takes the fused projection output and the step's metadata and returns
# RMSNorm(attention) x sigmoid(gate), with the block's new K/V rows stored to the FP8 cache; the dispatch is layer.py's.
# =====================================================================================================================


class Config(TypedDict):
    batch: int
    q_len: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    window: int
    rope_theta: float
    qk_scale_factor: float
    sm_scale: float
    kv_scale: float


class Inputs(TypedDict):
    qkv: torch.Tensor
    positions: torch.Tensor
    cache_loc: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    scheduler_metadata: torch.Tensor | None
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    config: Config


_BOARD_ATTN = {}  # (device, theta) -> the RoPE table and the norm-gate module: constants of the config, never of data


def _board_attn_state(device, theta):
    key = (str(device), float(theta or ROPE_THETA))
    st = _BOARD_ATTN.get(key)
    if st is None:
        # [2^21, 64] float32 cos | sin, as SGLang's RotaryEmbedding builds it (the decode layer's prepare()).
        inv_freq = 1.0 / (key[1] ** (torch.arange(0, 64, 2, dtype=torch.float, device=device) / 64))
        freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
        st = _BOARD_ATTN[key] = {
            "cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1),
            "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
        }
        del freqs
    return st


def kernel_fn(data):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    tokens = batch * length
    cfg = {**cfg, "tokens": tokens}  # the decode layer's config also carries the token count
    qkv = data["qkv"].view(tokens, -1)
    state = _board_attn_state(qkv.device, cfg["rope_theta"])
    window, page1 = cfg["window"], cfg["page_size"] == 1
    tp8 = hq == 16 and hkv == 2 and d == 64
    fold = 0  # the board's input is the projection output itself, never the qkv GEMM's split-K partials
    # ---- attention: q/k norm (+ RoPE), the FP8 store of the new K/V rows, attention, RMSNorm x sigmoid(gate)
    if (not window and length == 8 and (batch >= VERIFY_FP8_MIN_BATCH or batch == 1) and page1
            and tp8):  # full verify blocks
        o = verify_attention(data, cfg, qkv, tokens, AV_B1_CFG if batch == 1 else AV_CFG).view(tokens, hq * d)
    elif window:  # sliding layers
        if length == 1 and batch in SB_M and page1 and not fold:
            o = sb_slide_decode(data, cfg, qkv, tokens, state["cos_sin"])
        elif length == 8 and batch in SV7_M and page1:
            o = sv7_slide_verify(data, cfg, qkv, tokens, state["cos_sin"], fold)
        else:
            o = _fused(data, cfg, qkv, tokens, state["cos_sin"], fold=fold)
        o = o.view(tokens, hq * d)
    elif (not window and length == 1 and (batch >= GLUON_DECODE_MIN_BATCH or batch == 1) and page1
            and tp8):  # full single-token decode
        o = decode_attention(data, cfg, qkv, tokens, AD_B1_CFG if batch == 1 else AD_CFG).view(tokens, hq * d)
    else:  # other full layers (paged caches, small batches, other heads): q/k norm + FP8 store, then the attention
        q8 = _qk_norm_fp8_store(qkv, data, cfg, state["cos_sin"])
        gate = qkv[:, hq * d + 2 * hkv * d:]
        descale = {}
        if cfg["kv_scale"] != 1.0:
            descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                           v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
        merged = length in (1, 8) and batch <= _sfmb(length) and (length, batch) in MERGE_GATE
        if length == 1 and batch >= B_FULL_MIN_BATCH:
            out = _b_full_attention(q8, data)
        elif length in (1, 8) and batch <= _sfmb(length):
            out = _s_full_attention(q8, data, qkv=qkv) if merged else _s_full_attention(q8, data)
        else:
            out = flash_attn_with_kvcache(
                q=q8, k_cache=data["k_cache"], v_cache=data["v_cache"], page_table=data["page_table"],
                cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
                softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True, window_size=(-1, -1),
                scheduler_metadata=data["scheduler_metadata"], **descale)
        if isinstance(out, tuple):
            out = out[0]
        if merged:  # the small-batch merge applied the norm-gate itself
            o = out.reshape(tokens, hq * d)
        else:
            o = state["o_norm_gate"](out.reshape(tokens, hq * d).to(torch.bfloat16), gate)
    return o.view(batch, length, hq * d)


# attn-qlen1 candidate A, knobs on (experiments/attn-qlen1/NOTES.md; jobs 5765, 5781, 5813, 5833). Batch 1: the merge
# loads its own inputs before the PDL wait and attends / stores the step's own key (m2 + mnk). Batch >= 7: the same
# merge kernel (pm + m2 + mnk), launched as the split CTAs finish (tend), not at the splits' start (trig off).
AD_CFG = {**AD_CFG, "pm": 1, "tend": 1, "m2": 1, "mnk": 1, "trig": ()}
AD_B1_CFG = {**AD_B1_CFG, "m2": 1, "mnk": 1}


# attn-v1full (moe-bytes): the full-verify merge reads its own inputs (gate, v_scale) before the PDL wait (m2, as
# attn-qlen1's _ad_merge_gate2 does for decode). Default off; AV_B1_CFG["m2"] = 1 turns it on at batch 1 ([7]).
AV_B1_CFG = {**AV_B1_CFG, "m2": 1}
AV_CFG = {**AV_CFG, "m2": 0}

# attn-qlen1 candidate E, knob on (experiments/attn-qlen1/NOTES.md, jobs 6056-6064): full decode from batch 16 on the
# cross-request kernel (_adl_kernel over 132 CTAs, merged by _adl_merge); below 16 the per-request split kernel.
AD_CFG = {**AD_CFG, "adl": {7: 0, 16: 132}}  # (_ad_pick: the largest key not above the batch)
