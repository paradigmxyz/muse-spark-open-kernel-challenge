# okc: problem=muse_bf16_proj
# ---------------------------------------------------------------------------------------------------------------------
# Derived from muse_bf16_proj.py in https://github.com/vjeux/okc-2026 (commit f35a41ee1c13e316dabbf772830d47b23b453393)
# by Christopher Chedeau (vjeux), licensed under the Apache License, Version 2.0:
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
# an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.
#
# Modifications (booth-algo entry; readable source only, 2026-11-03):
#   - The public kernels are vjeux's CUDA (the device part of the original's load_inline translation unit for these
#     configurations; the torch host wrapper and the C++ launchers are replaced by the Python launchers below, with the
#     same grids, blocks, shared memory, cluster dims and tensor maps). At first use they are compiled by nvcc through
#     torch.utils.cpp_extension.load (the mechanism of the original's load_inline, without torch headers in the
#     translation unit; NVRTC as the fallback) by the builder section shared with booth-algo's other entries, together
#     with fork S's gv kernel, in parallel threads. Only the 34 instances the routes below use are instantiated.
#   - gqx (qkv_gate m 33..128), fork J 2026-10-29: vjeux's gqx kernel gains a PUSH option (off in the public
#     instances): the partial sums are pushed by st.async into the owner rank's fragment area and summed there in
#     vjeux's order behind an mbarrier wait (no cluster barrier after the main loop or at exit), stmatrix.trans BF16
#     staging, unrolled stores. The epilogue is one inline-PTX statement whose text fork J's generator (_gqx_push_asm,
#     our own code) writes at import; the qkv_gate instance runs with PUSH on.
# Host-side edits:
#   - qkv_gate m = 1 GEMV: 2 rows x 512 threads per CTA (the pooler's cgemv instantiation) instead of 2 x 256
#   - router m 33..256: wide / gemm90 candidates removed from the autotune (rk wins on H200), their kernels not built
# n256 (fork N, booth-algo, 2026-10-28/29): our own BF16 GEMM for m=129..256 and the m=128 pooler (hand-written PTX
#   from our own generator: TMA ring + wgmma; tiles over all K, qkv m=256 64x144 split-K 2 with a reduce-scatter),
#   appended as an extra prepare-time autotune candidate (route 'n256', kept only where faster). Public code unchanged.
# ro (fork S, booth-algo, 2026-10-29): our own router GEMM for m = 33..256 (hand-written PTX from our own generator:
#   swap-AB SS-wgmma, the BF16 hi | lo weights pre-packed as contiguous swizzled chunks, split-K partials added with
#   red.global.add.v4.f32), appended as an extra prepare-time autotune candidate (route 'ro', kept only where faster).
# j12 (fork J, booth-algo, 2026-10-28): our own hand-written 12-bit PTX kernel for m <= 32, ported from ptx_combo_v1.py
#   unchanged except that it compiles through this file's nvPTXCompiler helper; extra autotune candidate 'j12'.
# sk2b (fork J's escape balancing, booth-algo): the pooler's sk2 configs also get an escape-balanced stream (the
#   SK2_BALANCE packing v2 applies to qkv_gate), extra autotune candidate 'sk2b'. The public routes are unchanged.
# gv (fork S, booth-algo, 2026-10-29): our own m = 1 GEMV for qkv_gate and pooler on a denser lossless code (low byte,
#   2-bit exponent offset and sign per weight, plus an exact 32-bit entry per exception: about 11.45 bits per weight),
#   CUDA C++ (_GV_SRC, built with the public kernels at first use); the packing is checked bitwise at prepare; extra
#   autotune candidate 'gv' (kept only where faster).
# ro for m 17..32 (fork S, booth-algo, 2026-10-29): a third configuration of the router GEMM above (BT 32, 16 K splits,
#   8 slots, 'red'), offered to the autotuner like the other two.
# qx (booth-algo decode session, extends fork N's gen_t, 2026-10-29): qkv_gate m 129..256 PTX GEMM, autotune 'qx'.
# nearby m (fork B, 2026-10-29): untuned pooler m 33..115 run SGLang's call, not the m=128 pick n256 (0.57-0.95x).
# w12s (bf16-port, booth-algo, 2026-11-01): unpooler m 17..32 12-bit RS-wgmma GEMM (our own PTX generator), autotune 'w12s'.
# ---------------------------------------------------------------------------------------------------------------------
"""Dense projections for Muse Spark Open: skinny swap-AB tensor-core GEMV/GEMM with
losslessly compressed BF16 weights.

Math
----
``out[m, n] = x[m, k] @ W[n, k]^T`` for the five projection matrices of one
model (``qkv_gate``, ``o``, ``pooler``, ``unpooler``, ``router``). The router's
FP32 weights run as a BF16 hi + lo pair concatenated along K with FP32
accumulation, as SGLang does above 8 tokens.

Lossless 12-bit weights (BF16 projections)
-------------------------------------------
Each BF16 weight is stored as its low byte (exponent bit 0 + 7 mantissa bits,
raw) and a 4-bit code for its high byte (sign + exponent bits 7..1, as an
offset into an 8-value window chosen per matrix, the window covering the most
weights). The kernel rebuilds the exact BF16 bits in registers (a few integer
ops per weight). The rare weights whose exponent falls outside the window
(tiny magnitudes) are exact-corrected: the kernel adds ``x[:, k] * (w -
w_decoded)`` for each of them (both factors exact in FP32), so every output
equals the product with the original weights up to FP32 accumulation order.
``prepare()`` rejects a packing whose escape share exceeds
``1 / MAX_ESCAPE_DENOMINATOR`` or whose correction is not exact in FP32, and
falls back to uncompressed fragments.

Why the kernels look the way they do
------------------------------------
Weights dominate: for m <= 64 every weight byte is streamed once from HBM
straight into registers, in mma.m16n8k16 fragment order (prepared once), and
multiplied against x (staged in shared memory) on BF16 tensor cores with FP32
accumulation. Split-K across warps (shared-memory reduction) and across CTAs
(FP32 partials + a self-resetting semaphore; the last CTA of a row block
reduces) keeps ~128 CTAs streaming on every shape.

Routes (chosen per layer and token count m by ``_static_choice`` / ``_autotune``)
---------------------------------------------------------------------------------
* ``sk2`` -- m <= 32, swapped operands, no cross-CTA reduction (the production
  skinny path on sm_90). ``skinny`` (TMA-streamed tensor-core GEMV) is the
  fallback / pre-sk2 path, kept for non-sm_90 and as the autotuner's
  alternative.
* ``cgemv`` / ``sgemv`` / ``rgemv`` -- m == 1 scalar GEMV specialists.
* ``wide`` / ``gemm`` / ``gq`` / ``gqx`` -- m 33..256 TMA + wgmma GEMMs
  (``wide`` is the BF16 route; the router uses ``wide``/``gemm``/``rk``).
* ``rk`` -- router-only split-K GEMM (order-dependent FP32 adds, inside the
  router tolerance).
* ``cutlass`` -- CUTLASS pingpong GEMM, pooler m == 256 only, built in the
  background during ``prepare()``; a failed build just drops the route.
* ``torch`` / ``torchT`` -- cuBLAS fallbacks (``F.linear`` / ``mm`` on a
  K-major copy). Any custom path that fails ``_selftest`` is disabled in
  favour of cuBLAS.

Design of this file
--------------------
* One Python file; native CUDA only, compiled once by
  ``torch.utils.cpp_extension.load_inline`` (``_get_ext`` / ``_build_cutlass``).
* The CUDA sources are string constants, kept verbatim: the kernels, tile
  sizes, and launch configs in them are the tuned behaviour and are not
  touched by this refactor. Python only assembles dispatch tables into them
  (``@@PLACEHOLDER@@``) and prepares their inputs.
* ``prepare(weights)`` builds every weight layout once (compressed streams,
  escape tables, workspaces) into ``state``; ``kernel_fn(data, state)`` runs
  one projection. Fresh outputs are allocated on every call; nothing is
  cached across calls except the compiled extensions and the per-shape
  autotune choice in ``state``.
* CUDA-graph capturable: the timed paths perform no host synchronisation
  (``_selftest`` / ``_autotune`` synchronise only during ``prepare()``).
* Config tables live next to the kernel they configure. Constants that more
  than one helper needs live in the "Shared constants" section below.
"""

import importlib.util
import os
import sys
import threading
from typing import TypedDict

import torch
import torch.nn.functional as F

from torch.utils.cpp_extension import load_inline

# Debug only, from the environment: one random escape warp per CTA stalls this
# many ns at a random stage; ring waits trap after 2 s.
_SK2_DELAY = 0


# ---------------------------------------------------------------------------
# Shared constants (tuning numbers used by more than one helper)
# ---------------------------------------------------------------------------
# Lossless 12-bit packing: an exponent window of EXPONENT_WINDOW consecutive
# exponent values, picked per matrix to cover the most weights.
EXPONENT_WINDOW = 8
EXPONENT_VALUES = 128  # distinct values of BF16 exponent bits 7..1
# Packing is rejected when more than this share of weights escapes the window.
MAX_ESCAPE_DENOMINATOR = 200
# base4 packs one window base byte into each byte of a uint32 (see decode8).
BASE4_REPLICATE = 0x01010101
# Stage-count clamps for the TMA skinny kernel's pipeline.
TMA_MIN_STAGES = 2
TMA_MAX_STAGES = 8
# sm_90 / sm_80 shared-memory budgets (bytes) for that pipeline.
SM90_SMEM_BUDGET_BYTES = 112 * 1024
SM80_SMEM_BUDGET_BYTES = 40 * 1024
# Stage-count clamps for the sk2 kernel's ring.
SK2_MIN_STAGES = 2
SK2_MAX_STAGES = 16
# Failure seeds keep selftest / autotune reproducible across runs.
SELFTEST_SEED = 1234
AUTOTUNE_SEED = 4321
AUTOTUNE_REPS = 24
# Autotune replays from a cold L2: this read sweep is larger than L2.
L2_FLUSH_ROWS = 65_536  # 65_536 x 1024 float32 = 256 MiB
# sk2 ring sizing: a config name ending in _rNNN caps the ring at NNN KiB,
# otherwise the default applies; the ring also never exceeds the smem budget
# left after the rest of the kernel's shared-memory layout.
SK2_DEFAULT_RING_CAP_KB = 200
SK2_RING_SMEM_BUDGET_BYTES = 232_448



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


# Weight rows per layer (the full matrices; some routes run on a prefix, e.g.
# the unpooler slice at m <= 8).
WEIGHT_ROWS = {"qkv_gate": 2304, "o": 8192, "pooler": 4096, "unpooler": 8192, "router": 256}
COMPRESSED_LAYERS = {"qkv_gate", "o", "pooler", "unpooler"}
# At small m the unpooler runs on its first rows only (the slice SGLang scores).
UNPOOLER_SLICE_ROWS = 1024

_ext = None


# ---------------------------------------------------------------------------
# Skinny (TMA) route config
# ---------------------------------------------------------------------------
TMA_CONFIGS = {  # (layer, mt) -> (splits, RG, WS, KS); x chunk M*Kc*2 small, ~128 CTAs; mt 0 = m == 1
    ("pooler", 0): (1, 2, 8, 4), ("pooler", 1): (2, 4, 4, 4), ("pooler", 2): (4, 8, 2, 4), ("pooler", 4): (8, 16, 1, 4),
    ("unpooler", 0): (2, 1, 8, 4), ("unpooler", 1): (2, 1, 8, 4), ("unpooler", 2): (2, 8, 2, 4), ("unpooler", 4): (4, 16, 1, 4),
    ("qkv_gate", 0): (8, 9, 2, 4), ("qkv_gate", 1): (8, 9, 2, 4), ("qkv_gate", 2): (8, 9, 2, 4), ("qkv_gate", 4): (8, 9, 1, 8),
    ("o", 0): (1, 4, 4, 4), ("o", 1): (1, 4, 4, 4), ("o", 2): (1, 4, 4, 4), ("o", 4): (1, 4, 4, 4),
    ("router", 0): (8, 1, 8, 4), ("router", 1): (8, 1, 8, 4), ("router", 2): (8, 1, 8, 4), ("router", 4): (8, 1, 8, 4),
}
USE_WGM = True   # m >= 9 compressed configs with RG % 4 == 0 use RS-wgmma (sm_90)
WGM_SM80_TEST = False  # local check of the wgmma path's data layout (mma.sync emulation on sm_80)


def _tma_nstage(nw, comp, sm90, ks, hl=False):
    """Pipeline stages for a skinny config: as many as fit the smem budget."""
    chunk = (ks // 4) * 1536 if comp else ks * 512 * (2 if hl else 1)
    budget = SM90_SMEM_BUDGET_BYTES if sm90 else SM80_SMEM_BUDGET_BYTES
    return max(TMA_MIN_STAGES, min(TMA_MAX_STAGES, budget // (nw * chunk)))


# alternative skinny configs (more splits -> fewer x bytes per CTA); the prepare()-time autotuner times them
# against the default config and cuBLAS on every scored shape
TMA_ALT = {("pooler", 8): (8, 16, 1, 4), ("pooler", 16): (8, 16, 1, 4), ("unpooler", 1): (8, 4, 1, 4),
           ("unpooler", 8): (8, 4, 1, 4), ("unpooler", 16): (4, 16, 1, 4), ("o", 16): (4, 16, 1, 4),
           ("o", 32): (4, 16, 1, 4)}


def _tma_cfg_items():
    items = [((layer, mtk), cfg) for (layer, mtk), cfg in sorted(TMA_CONFIGS.items())]
    items += [(("alt", layer, m), cfg) for (layer, m), cfg in sorted(TMA_ALT.items())]
    return items


GEMM_CONFIGS = {  # (layer, bn) -> (nwg, splits, stages); grid = (N / (64 nwg), splits) <= 132 (co-resident)
    ("pooler", 64): (2, 4, 8), ("unpooler", 64): (2, 2, 8), ("qkv_gate", 64): (2, 7, 8), ("o", 64): (2, 2, 8),
    ("router", 64): (2, 32, 8),
    ("pooler", 128): (2, 4, 6), ("unpooler", 128): (2, 2, 6), ("qkv_gate", 128): (2, 7, 6), ("o", 128): (2, 2, 6),
    ("router", 128): (2, 32, 6),
    ("pooler", 256): (2, 4, 4), ("unpooler", 256): (2, 2, 4), ("qkv_gate", 256): (2, 7, 4), ("o", 256): (2, 2, 4),
    ("router", 256): (2, 32, 4),
}


GEMM_DIAG = False   # diagnostic: also time gemm90 variants (TMA-2D A vs contiguous pre-swizzled A) on m 65..256




GQ_CONFIGS = {  # (layer, bn) -> (nwg, cl, nstage): BM = 64*nwg rows per CTA, grid = N/BM * cl CTAs (cl-CTA clusters split K)
    # measured on H200 against cuBLAS (graph replay, cold L2): only the pooler shape wins (64 row blocks x 2 K halves)
    ("pooler", 64): (1, 2, 10), ("pooler", 128): (1, 2, 8),
}
USE_GQ = True

GQX_CONFIGS = {  # (layer, bn) -> (nwg, cl, nstage): grid = N / (64 nwg) * cl CTAs
    ("qkv_gate", 128): (1, 3, 8),   # m 33..128: 36 row blocks x 3 K-thirds = 108 CTAs (cuBLAS 16.4 -> 14.0 us at m=128)
}
USE_GQX = True
TORCHT_LAYERS = ("unpooler", "o")   # layers that also get a K-major BF16 copy for the "torchT" (mm(x, W^T)) route


def _gqx_bn(m):
    return 128 if m <= 128 else 256


def _run_gq_family(x, layer, m, n, k, state, configs, bn_of_m, method):
    """Run a gq/gqx cluster GEMM: same call shape, different config table and
    entry point (gq = plain BF16 weights, gqx = big tiles)."""
    bn = bn_of_m(m)
    nwg, cl, ns = configs[(layer, bn)]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    getattr(_get_ext(), method)(state["raw"][layer], x, out, m, n, k, bn, nwg, cl, ns)
    return out


def _run_gqx(x, layer, m, n, k, state):
    return _run_gq_family(x, layer, m, n, k, state, GQX_CONFIGS, _gqx_bn, "gqx")



def _gq_bn(m):
    return 64 if m <= 64 else 128 if m <= 128 else 256


def _run_gq(x, layer, m, n, k, state):
    return _run_gq_family(x, layer, m, n, k, state, GQ_CONFIGS, _gq_bn, "gq")



WIDE_CONFIGS = {  # (layer, tok, nz) -> (nwg, splits, stages); grid = (N / (64 nwg), splits, nz) <= 132 (co-resident)
    ("pooler", 64, 1): (1, 2, 8), ("unpooler", 64, 1): (1, 1, 8), ("qkv_gate", 64, 1): (1, 3, 8), ("o", 64, 1): (1, 1, 8),
    ("pooler", 128, 1): (1, 2, 7), ("unpooler", 128, 1): (1, 1, 7), ("qkv_gate", 128, 1): (1, 3, 7), ("o", 128, 1): (1, 1, 7),
    ("pooler", 128, 2): (2, 1, 5), ("unpooler", 128, 2): (4, 1, 4), ("qkv_gate", 128, 2): (1, 1, 7), ("o", 128, 2): (4, 1, 4),
    # router: BF16 hi|lo tiles (plain), 64-row blocks
    ("router", 64, 1): (1, 32, 4), ("router", 128, 1): (1, 32, 4), ("router", 128, 2): (1, 16, 4),
}


def _wide_key(m):
    return (64, 1) if m <= 64 else (128, 1) if m <= 128 else (128, 2)


# ---------------------------------------------------------------------------
# Public kernels (booth-algo): the CUDA text _BFP_SRC (end of file), built once at first use by the builder section
# (end of file); every launch goes through cuLaunchKernelEx. The launchers below port the
# public C++ host code (launch_sk2 / cgemv / sgemv / rgemv / launch_gq / launch_gqx / rk and make_map_x3d /
# make_map_2d / rk_map): same grids, blocks, dynamic shared memory, cluster dims and tensor maps.
# ---------------------------------------------------------------------------
import ctypes
import re
import struct
import time as _time

_CU_SUCCESS = 0
_CU_JIT_WALL_TIME, _CU_JIT_INFO_LOG_BUFFER, _CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES = 2, 3, 4
_CU_JIT_ERROR_LOG_BUFFER, _CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, _CU_JIT_LOG_VERBOSE = 5, 6, 12
_CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, _CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, _CU_FUNC_ATTRIBUTE_NUM_REGS = 1, 3, 4
_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, _CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED = 8, 14
_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, _CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 16, 97
_CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION = 4
_CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, _CU_TENSOR_MAP_SWIZZLE_128B, _CU_TENSOR_MAP_L2_PROMOTION_L2_256B = 9, 3, 3
_JIT_LOG_BYTES = 1 << 20

PTX_JIT = {}   # filled at load: wall time, driver JIT ms, info / error logs, per-entry registers / spills
_USE_PTXC = True   # compile with the toolkit's nvPTXCompiler when present; else / on failure the driver JIT
_DEV_CUBIN = None   # development builds only: load this offline-compiled cubin instead (None when shipped)


class _LaunchAttr(ctypes.Structure):
    _fields_ = [("id", ctypes.c_int), ("pad", ctypes.c_char * 4), ("value", ctypes.c_char * 64)]


class _LaunchCfg(ctypes.Structure):
    _fields_ = [("gridDimX", ctypes.c_uint), ("gridDimY", ctypes.c_uint), ("gridDimZ", ctypes.c_uint),
                ("blockDimX", ctypes.c_uint), ("blockDimY", ctypes.c_uint), ("blockDimZ", ctypes.c_uint),
                ("sharedMemBytes", ctypes.c_uint), ("hStream", ctypes.c_void_p),
                ("attrs", ctypes.POINTER(_LaunchAttr)), ("numAttrs", ctypes.c_uint)]


class _Driver:
    def __init__(self):
        lib = ctypes.CDLL("libcuda.so.1")
        vp, ci, cu, u64, u32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint, ctypes.c_uint64, ctypes.c_uint32

        def fn(name, argtypes):
            f = getattr(lib, name)
            f.restype = ci
            f.argtypes = argtypes
            return f
        self.cuCtxGetCurrent = fn("cuCtxGetCurrent", [ctypes.POINTER(vp)])
        self.cuCtxGetDevice = fn("cuCtxGetDevice", [ctypes.POINTER(ci)])
        self.cuModuleLoadDataEx = fn("cuModuleLoadDataEx", [ctypes.POINTER(vp), ctypes.c_char_p, cu,
                                                            ctypes.POINTER(ci), ctypes.POINTER(vp)])
        self.cuModuleGetFunction = fn("cuModuleGetFunction", [ctypes.POINTER(vp), vp, ctypes.c_char_p])
        self.cuModuleLoadData = fn("cuModuleLoadData", [ctypes.POINTER(vp), ctypes.c_char_p])
        self.cuFuncSetAttribute = fn("cuFuncSetAttribute", [vp, ci, ci])
        self.cuFuncGetAttribute = fn("cuFuncGetAttribute", [ctypes.POINTER(ci), ci, vp])
        self.cuDeviceGetAttribute = fn("cuDeviceGetAttribute", [ctypes.POINTER(ci), ci, ci])
        self.cuLaunchKernelEx = fn("cuLaunchKernelEx", [ctypes.POINTER(_LaunchCfg), vp, ctypes.POINTER(vp), ctypes.POINTER(vp)])
        self.cuTensorMapEncodeTiled = fn("cuTensorMapEncodeTiled", [vp, ci, cu, vp, ctypes.POINTER(u64), ctypes.POINTER(u64),
                                                                    ctypes.POINTER(u32), ctypes.POINTER(u32), ci, ci, ci, ci])
        self.cuGetErrorName = fn("cuGetErrorName", [ci, ctypes.POINTER(ctypes.c_char_p)])

    def check(self, r, what):
        if r != _CU_SUCCESS:
            s = ctypes.c_char_p()
            self.cuGetErrorName(r, ctypes.byref(s))
            raise RuntimeError(f"{what}: CUDA driver error {r} ({(s.value or b'?').decode()})")


# Our generator routes' PTX (n256, ro, j12, qx, w12s: hand-written PTX text produced at prepare by our own Python
# generators) is compiled in-process by the CUDA toolkit's own PTX compiler library (libnvptxcompiler_static, the
# ptxas of the toolkit that torch's load_inline uses). The tiny host-only helper is built with load_inline (g++, no
# torch headers). Without it the driver JIT-compiles that PTX.
_PTXC_SRC = r"""
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <nvPTXCompiler.h>
#include <stdexcept>
#include <string>
#include <vector>
static pybind11::tuple ptx_to_cubin(const std::string& ptx, const std::vector<std::string>& options) {
  nvPTXCompilerHandle h = nullptr;
  if (nvPTXCompilerCreate(&h, ptx.size(), ptx.c_str()) != NVPTXCOMPILE_SUCCESS)
    throw std::runtime_error("nvPTXCompilerCreate failed");
  std::vector<const char*> opts;
  for (const auto& o : options) opts.push_back(o.c_str());
  if (nvPTXCompilerCompile(h, (int)opts.size(), opts.data()) != NVPTXCOMPILE_SUCCESS) {
    size_t n = 0;
    nvPTXCompilerGetErrorLogSize(h, &n);
    std::string log(n, '\0');
    if (n) nvPTXCompilerGetErrorLog(h, &log[0]);
    nvPTXCompilerDestroy(&h);
    throw std::runtime_error("nvPTXCompilerCompile failed: " + log);
  }
  size_t n = 0;
  nvPTXCompilerGetCompiledProgramSize(h, &n);
  std::string out(n, '\0');
  nvPTXCompilerGetCompiledProgram(h, &out[0]);
  nvPTXCompilerGetInfoLogSize(h, &n);
  std::string info(n, '\0');
  if (n) nvPTXCompilerGetInfoLog(h, &info[0]);
  nvPTXCompilerDestroy(&h);
  return pybind11::make_tuple(pybind11::bytes(out), info);
}
static pybind11::tuple ptxc_version() {
  unsigned a = 0, b = 0;
  nvPTXCompilerGetVersion(&a, &b);
  return pybind11::make_tuple(a, b);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("ptx_to_cubin", &ptx_to_cubin);
  m.def("version", &ptxc_version);
}
"""


def _ptxc_module():
    """The host-only load_inline build of _PTXC_SRC (ptx_to_cubin, version)."""
    from torch.utils.cpp_extension import CUDA_HOME
    if CUDA_HOME is None:
        raise RuntimeError("no CUDA toolkit")
    libs = [d for d in (os.path.join(CUDA_HOME, "lib64"), os.path.join(CUDA_HOME, "targets", "x86_64-linux", "lib"))
            if os.path.exists(os.path.join(d, "libnvptxcompiler_static.a"))]
    if not libs:
        raise RuntimeError("libnvptxcompiler_static.a not found under " + CUDA_HOME)
    return load_inline(name="okc_ptx_pubproj_ptxc_v1", cpp_sources=_PTXC_SRC, functions=None,
                       extra_include_paths=[os.path.join(CUDA_HOME, "include")],
                       extra_ldflags=["-L" + libs[0], "-lnvptxcompiler_static", "-lpthread"], with_cuda=False,
                       no_implicit_headers=True, verbose=False)


def _toolkit_cubin(ptx):
    from torch.utils.cpp_extension import CUDA_HOME
    mod = _ptxc_module()
    major, minor = torch.cuda.get_device_capability()
    cubin, info = mod.ptx_to_cubin(ptx, [f"--gpu-name=sm_{major}{minor}a", "-O3", "--verbose"])
    PTX_JIT["info_log"] = info
    va, vb = mod.version()
    return cubin, f"toolkit nvPTXCompiler {va}.{vb} ({CUDA_HOME})"


class _TensorMap:
    """A CUtensorMap (128 bytes, 64-byte aligned) encoded by cuTensorMapEncodeTiled."""

    def __init__(self, drv, ptr, dims, strides, box):
        self._buf = ctypes.create_string_buffer(128 + 64)
        self.addr = (ctypes.addressof(self._buf) + 63) & ~63
        rank = len(dims)
        r = drv.cuTensorMapEncodeTiled(
            ctypes.c_void_p(self.addr), _CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, rank, ctypes.c_void_p(ptr),
            (ctypes.c_uint64 * rank)(*dims), (ctypes.c_uint64 * (rank - 1))(*strides), (ctypes.c_uint32 * rank)(*box),
            (ctypes.c_uint32 * rank)(*([1] * rank)), 0, _CU_TENSOR_MAP_SWIZZLE_128B, _CU_TENSOR_MAP_L2_PROMOTION_L2_256B, 0)
        drv.check(r, f"cuTensorMapEncodeTiled({rank}d)")


def _map_x3d(drv, ptr, m, k, box_rows, units):
    # x [M, K] bf16 as 3-D {64 (k in unit), M (token), K/64 (unit)}: one TMA brings `units` tiles of [rows x 128 B]
    return _TensorMap(drv, ptr, [64, m, k // 64], [k * 2, 128], [64, box_rows, units])


def _map_2d(drv, ptr, rows, cols, box_rows):
    return _TensorMap(drv, ptr, [cols, rows], [cols * 2], [64, box_rows])


class _PtxExt:
    """The public extension's entry points (same names and arguments), launching the PTX kernels."""

    def __init__(self):
        dev = torch.cuda.current_device()
        torch.cuda.init()
        torch.zeros(1, device=f"cuda:{dev}")   # make sure the primary context is current on this thread
        self.drv = d = _Driver()
        ctx = ctypes.c_void_p()
        d.check(d.cuCtxGetCurrent(ctypes.byref(ctx)), "cuCtxGetCurrent")
        if not ctx.value:
            raise RuntimeError("no current CUDA context")
        cdev = ctypes.c_int()
        d.check(d.cuCtxGetDevice(ctypes.byref(cdev)), "cuCtxGetDevice")
        v = ctypes.c_int()
        d.check(d.cuDeviceGetAttribute(ctypes.byref(v), _CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, cdev.value), "optin")
        self.optin = v.value
        d.check(d.cuDeviceGetAttribute(ctypes.byref(v), _CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, cdev.value), "sm count")
        self.nsm = v.value
        t0 = _time.perf_counter()
        bfp = _cu_modules(_MODULES)[0]   # (the public kernels and fork S's gv, built in parallel threads)
        wall = _time.perf_counter() - t0
        PTX_JIT.update(how=bfp.how, compile_s=wall, wall_s=wall)
        self.funcs = {}
        self.smem_set = {}
        regs = {}
        for key, kexpr in _BFP_ENTRIES.items():
            f = ctypes.c_void_p(int(bfp.funcs[kexpr]))
            self.funcs[key] = f
            nr, lb = ctypes.c_int(), ctypes.c_int()
            d.cuFuncGetAttribute(ctypes.byref(nr), _CU_FUNC_ATTRIBUTE_NUM_REGS, f)
            d.cuFuncGetAttribute(ctypes.byref(lb), _CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f)
            regs[key] = (nr.value, lb.value)
        PTX_JIT["regs_local"] = regs
        nspill = sum(1 for (_, lbytes) in regs.values() if lbytes)
        print(f"[okc] bfp: {len(self.funcs)} public kernels built in {wall:.1f} s by {bfp.how}; "
              f"kernels with local memory {nspill}", file=sys.stderr)

    # ---- launch plumbing ----
    def _func(self, key):
        f = self.funcs.get(key)
        if f is None:
            raise RuntimeError(f"no public kernel for {key}")
        return f

    def _set_smem(self, f, key, nbytes):
        if self.smem_set.get(key) != nbytes:
            self.drv.check(self.drv.cuFuncSetAttribute(f, _CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, int(nbytes)),
                           f"max dynamic smem {key}")
            self.smem_set[key] = nbytes

    def _static_smem(self, f):
        v = ctypes.c_int()
        self.drv.check(self.drv.cuFuncGetAttribute(ctypes.byref(v), _CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, f), "static smem")
        return v.value

    def _launch(self, f, grid, block, smem, args, cluster=1):
        """args: ctypes scalars or _TensorMap objects, in the kernel's parameter order."""
        cfg = _LaunchCfg(int(grid), 1, 1, int(block), 1, 1, int(smem),
                         ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), None, 0)
        attr = None
        if cluster > 1:
            attr = _LaunchAttr()
            attr.id = _CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
            ctypes.memmove(ctypes.addressof(attr) + _LaunchAttr.value.offset, struct.pack("III", int(cluster), 1, 1), 12)
            cfg.attrs = ctypes.pointer(attr)
            cfg.numAttrs = 1
        ptrs = (ctypes.c_void_p * len(args))(*[a.addr if isinstance(a, _TensorMap) else ctypes.addressof(a) for a in args])
        self.drv.check(self.drv.cuLaunchKernelEx(ctypes.byref(cfg), f, ptrs, None), "cuLaunchKernelEx")

    @staticmethod
    def _p(t):
        return ctypes.c_uint64(t.data_ptr())

    # ---- the public entry points ----
    def sk2(self, Ws, x, out, ptab, pmax, base4, M, N, K, cfg, tokr, dg, dbgt):
        key = _sk2_launch_key(int(cfg), int(tokr), int(M))
        _, mt, tokr_, NT, NWR, WSK, UPW, NSTAGE, COMP, HL, NACC, CL, _o, PK = key
        f = self._func(key)
        NW = NWR * WSK
        R = NWR * NT * 8
        UPS = WSK * UPW
        TU = 768 if COMP else (2048 if HL else 1024)
        WBY = NW * UPW * NT * TU
        XBY = UPS * tokr_ * 128
        SST = (XBY + WBY + 1023) & ~1023
        TOKS = 16 * mt
        RP = R + ((40 - (R % 32)) % 32)
        CP = R + 1
        NESC = (4 if NSTAGE >= 4 else NSTAGE) if COMP else 1
        smem = (1024 + NSTAGE * SST + 16 * NSTAGE + 32 + NESC * ((TOKS * CP + 3) & ~3) * 4
                + ((CL - 1) * WSK * TOKS * RP * 4 if CL > 1 else 0) + int(pmax) * 8 + 128)
        self._set_smem(f, key, self.optin - self._static_smem(f))
        xm = _map_x3d(self.drv, x.data_ptr(), int(M), int(K), int(M) if PK else tokr_, UPS)
        dbg = dbgt.data_ptr() if dbgt.numel() >= 8192 + 3 * 1024 else 0
        self._launch(f, int(N) // R * CL, (NW + 1 + NESC) * 32, smem,
                     [xm, self._p(Ws), self._p(x), self._p(out), self._p(ptab), ctypes.c_int32(int(pmax)),
                      ctypes.c_uint32(int(base4) & 0xFFFFFFFF), ctypes.c_int32(int(M)), ctypes.c_int32(int(N)),
                      ctypes.c_int32(int(K)), ctypes.c_int32(int(dg)), ctypes.c_uint64(dbg)], cluster=CL)

    def cgemv(self, L, C, x, etab, pmax, out, base4, rows, nth):
        N, K = out.size(1), L.size(1)
        if not (x.size(0) == 1 and N % rows == 0 and N <= L.size(0)):
            raise RuntimeError("cgemv: m = 1")
        key = ("cgemv", int(rows), int(nth), int(K))
        f = self._func(key)
        self._launch(f, N // rows, nth + 32, 0,
                     [self._p(L), self._p(C), self._p(x), self._p(etab), ctypes.c_int32(int(pmax)), self._p(out),
                      ctypes.c_uint32(int(base4) & 0xFFFFFFFF)])

    def sgemv(self, W, x, out, N):
        if not (W.size(1) == 4096 and x.size(0) == 1 and N % 4 == 0 and N <= W.size(0)):
            raise RuntimeError("sgemv: m = 1, K = 4096")
        f = self._func(("sgemv", 4, 512, 4096))
        self._launch(f, int(N) // 4, 512, 0, [self._p(W), self._p(x), self._p(out)])

    def rgemv(self, W, x, out, M):
        if not (W.size(1) == 8192 and M == 1):
            raise RuntimeError("rgemv: K = 8192, m = 1")
        f = self._func(("rgemv", 1, 1))
        self._launch(f, W.size(0), 256, 0, [self._p(W), self._p(x), self._p(out), ctypes.c_int32(int(M)),
                                            ctypes.c_int32(W.size(0))])

    def _gq_family(self, fam, W, x, out, M, N, K, bn, nwg, cl, nstage):
        key = (fam, int(bn), int(nwg), int(nstage), int(cl))
        f = self._func(key)
        BM = nwg * 64
        ST = BM * 128 + bn * 128
        if fam == "gq":
            if cl < 2:
                raise RuntimeError("gq: cluster split required")
            smem = 1024 + nstage * ST + 16 * nstage + 16 + (nwg * 64 * (bn // 2 + 4) * 4 if cl == 2
                                                             else (cl - 1) * nwg * (bn // 2) * 128 * 4)
        else:
            smem = 1024 + nstage * ST + 16 * nstage + 16 + ((bn // 8) * nwg * 128 * 16 if cl > 1 else 0)
            if cl > 8 and key not in self.smem_set:
                self.drv.check(self.drv.cuFuncSetAttribute(f, _CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1),
                               "non-portable cluster")
        self._set_smem(f, key, smem)
        mW = _map_2d(self.drv, W.data_ptr(), W.size(0), W.size(1), BM)
        mX = _map_2d(self.drv, x.data_ptr(), int(M), int(K), int(M) if M < bn else bn)
        self._launch(f, int(N) // BM * cl, nwg * 128 + 32, smem,
                     [mW, mX, self._p(out), ctypes.c_int32(int(M)), ctypes.c_int32(int(N)), ctypes.c_int32(int(K))],
                     cluster=cl)

    def gq(self, W, x, out, M, N, K, bn, nwg, cl, nstage):
        self._gq_family("gq", W, x, out, M, N, K, bn, nwg, cl, nstage)

    def gqx(self, W, x, out, M, N, K, bn, nwg, cl, nstage):
        self._gq_family("gqx", W, x, out, M, N, K, bn, nwg, cl, nstage)

    def rk(self, Wc, x, out, S, zc):
        M = x.size(0)
        if not (Wc.size(0) == 256 and Wc.size(1) == 16384 and x.size(1) == 8192 and 1 <= M <= 256):
            raise RuntimeError("rk: shape")
        ntt = (M + 63) // 64
        grid = 4 * ntt * int(S)
        if grid > self.nsm:
            raise RuntimeError(f"rk: grid {grid} exceeds the SM count {self.nsm}")
        f = self._func(("rk",))
        smem = 1024 + 6 * 24576 + 8 * (2 * 6 + 1) + 64   # RK_QS = 6
        self._set_smem(f, ("rk",), smem)
        mw = _map_2d(self.drv, Wc.data_ptr(), 256, 16384, 64)
        mx = _map_2d(self.drv, x.data_ptr(), M, 8192, 64)
        self._launch(f, grid, 192, smem, [mw, mx, self._p(out), ctypes.c_int32(M), ctypes.c_int32(int(S)),
                                          ctypes.c_int32(ntt), ctypes.c_uint64(zc.data_ptr() + 4 * ntt)])


def _get_ext():
    """The public kernels (built from their CUDA text on first use)."""
    global _ext
    if _ext is None:
        _ext = _PtxExt()
    return _ext


# ----------------------------------------------------------------------------------------- fork N: m = 256 PTX GEMM
# Our own hand-written PTX (generator below; standalone module + notes: ptx_proj_m256.py, evidence/proj-m128-20261028):
# swap-AB SS-wgmma, one CTA per 64|128 (W rows) x 128 (tokens) tile, all K, no split-K, TMA ring, TPC-pair tile order.
# H200, m = 256, judge-like raw us: pooler 27.6 (cuBLAS 32-34, CUTLASS ~31), unpooler 27.1 (27.6), o 12.0-12.3 (12.4).
# The autotuner keeps whichever candidate is fastest per (layer, m), so this route only ever replaces a slower one.
# v2 adds the m = 128 pooler (tokens-as-M 64 x 64 tiles, 128 CTAs, no split: 22.85 vs the public gq_0 24.7 us raw).
from dataclasses import dataclass

USE_N256 = True
N256_ROUTES = {("pooler", 256): dict(BN=128, MT=2, NWG=1, NS=8, XO=1),
               ("unpooler", 256): dict(BN=128, MT=2, NWG=2, NS=6, XO=0),
               ("o", 256): dict(BN=128, MT=2, NWG=2, NS=6, XO=0),
               ("qkv_gate", 256): dict(BW=144, MT=4, NS=8, OUT="bf16", S=2),   # tokens-as-M 64 x 144, split-K 2
               ("pooler", 128): dict(BW=64, MT=2, NS=12, OUT="bf16")}          # tokens-as-M 64 x 64 (32 < m <= 128)


def _n256_bucket(m):
    return 128 if 32 < m <= 128 else 256 if 128 < m <= 256 else 0


@dataclass(frozen=True)
class _N3Cfg:
    N: int
    K: int
    BN: int = 128      # tokens per tile (wgmma N)
    MT: int = 2        # token tiles: m <= MT * BN
    NWG: int = 1       # consumer warpgroups: BM = 64 * NWG weight rows per tile
    NS: int = 8        # ring stages
    XO: int = 0        # tile order (see module docstring)
    OUT: str = "bf16"  # "bf16" or "f32"

    @property
    def BM(self): return 64 * self.NWG
    @property
    def KB(self): return self.K // 64
    @property
    def NW(self): return self.N // self.BM
    @property
    def GRID(self): return self.NW * self.MT
    @property
    def WT(self): return self.BM * 128
    @property
    def XT(self): return self.BN * 128
    @property
    def ST(self): return self.WT + self.XT
    @property
    def NACC(self): return self.BN // 2
    @property
    def NC(self): return self.NWG * 128
    @property
    def BAR(self): return self.NS * self.ST
    @property
    def EPI(self): return self.BN * self.BM * (2 if self.OUT == "bf16" else 4)
    @property
    def SMEM(self): return max(self.BAR, self.EPI) + 16 * self.NS + 64 + 1024
    @property
    def THREADS(self): return 128 * (self.NWG + 1)
    @property
    def name(self):
        return f"okc_n256_n{self.N}_k{self.K}_bn{self.BN}_mt{self.MT}_w{self.NWG}_s{self.NS}_o{self.XO}_{self.OUT}"

    def check(self):
        assert self.K % 64 == 0 and self.N % self.BM == 0 and self.NWG in (1, 2) and self.BN in (64, 128, 256)
        assert self.ST % 1024 == 0 and self.OUT in ("bf16", "f32") and self.SMEM <= 232448
        if self.XO:
            assert self.MT == 2 and self.NW % 2 == 0


def _n3_tile_split(c, e, t, wt, mt, tmp):
    """wt = W tile, mt = token tile of the tile index in register t."""
    if not c.XO:
        e(f"div.u32 {wt}, {t}, {c.MT};")
        e(f"rem.u32 {mt}, {t}, {c.MT};")
    else:                                        # t = 4q + 2r + b -> W tile 2q + b, token tile r
        e(f"and.b32 {tmp}, {t}, 1;")
        e(f"shr.u32 {wt}, {t}, 2;")
        e(f"mad.lo.u32 {wt}, {wt}, 2, {tmp};")
        e(f"bfe.u32 {mt}, {t}, 1, 1;")

def _n3_gen(c: _N3Cfg) -> str:
    """PTX of one kernel: params (y, m, wmap, xmap)."""
    c.check()
    L, regs = [], {}

    def r(ty, *names):
        for n in names:
            regs[n] = ty

    def e(s):
        L.append("\t" + s)

    def lab(s):
        L.append(s + ":")

    NS, ST, WT, KB = c.NS, c.ST, c.WT, c.KB
    FULL, EMPTY = c.BAR, c.BAR + 8 * NS
    r(".b32", "%tx", "%warp", "%lane", "%wg", "%cid", "%sraw", "%sb", "%m", "%tile", "%mt0", "%ttmp")
    r(".b64", "%gy", "%gwm", "%gxm")
    r(".pred", "%pp")
    e("mov.u32 %tx, %tid.x;")
    e("shr.u32 %warp, %tx, 5;")
    e("and.b32 %lane, %tx, 31;")
    e("shr.u32 %wg, %tx, 7;")
    e("mov.u32 %cid, %ctaid.x;")
    e("mov.u32 %sraw, smem;")
    e("add.u32 %sb, %sraw, 1023;")
    e("and.b32 %sb, %sb, -1024;")
    e("ld.param.u64 %gy, [p_y];")
    e("cvta.to.global.u64 %gy, %gy;")
    e("ld.param.u32 %m, [p_m];")
    e("mov.b64 %gwm, p_wmap;")
    e("cvta.param.u64 %gwm, %gwm;")
    e("mov.b64 %gxm, p_xmap;")
    e("cvta.param.u64 %gxm, %gxm;")
    _n3_tile_split(c, e, "%cid", "%tile", "%mt0", "%ttmp")
    e(f"mul.lo.u32 %mt0, %mt0, {c.BN};")
    e("setp.ne.u32 %pp, %tx, 0;")
    e("@%pp bra INIT_DONE;")
    for s in range(NS):
        e(f"mbarrier.init.shared::cta.b64 [%sb+{FULL + 8 * s}], 1;")
        e(f"mbarrier.init.shared::cta.b64 [%sb+{EMPTY + 8 * s}], {c.NC};")
    e("fence.mbarrier_init.release.cluster;")
    e("fence.proxy.async.shared::cta;")
    lab("INIT_DONE")
    e("bar.sync 0;")
    e("setp.ne.u32 %pp, %wg, 0;")
    e("@%pp bra CONSUMER;")

    # ---------------------------------------------------------------- producer: thread 0 issues every TMA
    r(".b32", "%ps", "%pph", "%pfull", "%pdst", "%pk", "%pwr", "%pzero", "%pi")
    r(".pred", "%pwait", "%pwrap", "%plast")
    e("setp.ne.u32 %pp, %tx, 0;")
    e("@%pp bra PROD_DONE;")
    e("prefetch.tensormap [%gwm];")
    e("prefetch.tensormap [%gxm];")
    e("mov.u32 %pzero, 0;")
    e(f"mul.lo.u32 %pwr, %tile, {KB * c.BM};")    # repacked W row of (tile, k-block 0)
    e("mov.u32 %pk, 0;")
    e("mov.u32 %ps, 0;")
    e("mov.u32 %pph, 1;")
    e("mov.u32 %pi, 0;")
    lab("P_LOOP")
    e("mad.lo.u32 %pfull, %ps, 8, %sb;")
    lab("P_WAIT")
    e(f"mbarrier.try_wait.parity.shared::cta.b64 %pwait, [%pfull+{EMPTY}], %pph;")
    e("@!%pwait bra P_WAIT;")
    e(f"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%pfull+{FULL}], {ST};")
    e(f"mad.lo.u32 %pdst, %ps, {ST}, %sb;")
    e("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
      f"[%pdst], [%gwm, {{%pzero, %pwr}}], [%pfull+{FULL}];")
    e(f"add.u32 %pdst, %pdst, {WT};")
    e("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
      f"[%pdst], [%gxm, {{%pk, %mt0}}], [%pfull+{FULL}];")
    e("add.u32 %pk, %pk, 64;")
    e(f"add.u32 %pwr, %pwr, {c.BM};")
    e("add.u32 %ps, %ps, 1;")
    e(f"setp.eq.u32 %pwrap, %ps, {NS};")
    e("@%pwrap mov.u32 %ps, 0;")
    e("@%pwrap xor.b32 %pph, %pph, 1;")
    e("add.u32 %pi, %pi, 1;")
    e(f"setp.lt.u32 %plast, %pi, {KB};")
    e("@%plast bra P_LOOP;")
    lab("PROD_DONE")
    e("ret;")

    # ---------------------------------------------------------------- consumers
    lab("CONSUMER")
    NA = c.NACC
    for i in range(NA):
        r(".f32", f"%d{i}")
        e(f"mov.f32 %d{i}, 0f00000000;")
    r(".b32", "%cw", "%eq", "%ci", "%cs", "%cph", "%cfull", "%cst", "%ca", "%cb", "%cdh", "%cprev")
    r(".b64", "%da", "%db")
    r(".pred", "%pt", "%cwait", "%cwrap", "%clast", "%cfirst")
    e("sub.u32 %cw, %wg, 1;")
    e("and.b32 %eq, %warp, 3;")
    e("setp.eq.u32 %pt, %tx, %tx;")
    e("mov.u32 %cdh, 0x40000040;")                 # smem descriptor hi: SBO = 1024 B, 128B swizzle
    e("mov.u32 %ci, 0;")
    e("mov.u32 %cs, 0;")
    e("mov.u32 %cph, 0;")
    e(f"add.u32 %cprev, %sb, {EMPTY + 8 * (NS - 1)};")
    acc = "{" + ", ".join(f"%d{i}" for i in range(NA)) + "}"
    lab("C_LOOP")
    e("mad.lo.u32 %cfull, %cs, 8, %sb;")
    lab("C_WAIT")
    e(f"mbarrier.try_wait.parity.shared::cta.b64 %cwait, [%cfull+{FULL}], %cph;")
    e("@!%cwait bra C_WAIT;")
    e(f"mad.lo.u32 %cst, %cs, {ST}, %sb;")
    e("mad.lo.u32 %ca, %cw, 8192, %cst;")          # this warpgroup's 64 W rows (64 x 128 B)
    e(f"add.u32 %cb, %cst, {WT};")
    e("shr.u32 %ca, %ca, 4;")
    e("shr.u32 %cb, %cb, 4;")
    e("or.b32 %ca, %ca, 0x10000;")                 # descriptor lo: start address >> 4, LBO = 1
    e("or.b32 %cb, %cb, 0x10000;")
    e("wgmma.fence.sync.aligned;")
    for kk in range(4):
        e("mov.b64 %da, {%ca, %cdh};")
        e("mov.b64 %db, {%cb, %cdh};")
        e(f"wgmma.mma_async.sync.aligned.m64n{c.BN}k16.f32.bf16.bf16 {acc}, %da, %db, %pt, 1, 1, 0, 0;")
        if kk < 3:
            e("add.u32 %ca, %ca, 2;")                  # +32 B along K inside the 128B-swizzled row
            e("add.u32 %cb, %cb, 2;")
    e("wgmma.commit_group.sync.aligned;")
    e("wgmma.wait_group.sync.aligned 1;")
    e("setp.eq.u32 %cfirst, %ci, 0;")              # the previous stage's wgmmas are complete: release it
    e("@!%cfirst mbarrier.arrive.shared::cta.b64 _, [%cprev];")
    e(f"add.u32 %cprev, %cfull, {EMPTY};")
    e("add.u32 %ci, %ci, 1;")
    e("add.u32 %cs, %cs, 1;")
    e(f"setp.eq.u32 %cwrap, %cs, {NS};")
    e("@%cwrap mov.u32 %cs, 0;")
    e("@%cwrap xor.b32 %cph, %cph, 1;")
    e(f"setp.lt.u32 %clast, %ci, {KB};")
    e("@%clast bra C_LOOP;")
    e("wgmma.wait_group.sync.aligned 0;")
    e(f"bar.sync 1, {c.NC};")                      # every consumer is done with the ring: it holds the epilogue tile
    _n3_epi_bf16(c, e, r, lab)
    e("ret;")

    head = [".version 8.1", ".target sm_90a", ".address_size 64", "",
            ".extern .shared .align 1024 .b8 smem[];", "",
            f".visible .entry {c.name}(",
            "\t.param .u64 p_y, .param .u32 p_m,",
            "\t.param .align 64 .b8 p_wmap[128], .param .align 64 .b8 p_xmap[128]", ")",
            f".maxntid {c.THREADS}, 1, 1", "{"]
    decl = [f"\t.reg {ty} {nm};" for nm, ty in regs.items()]
    return "\n".join(head + decl + L + ["}", ""])

def _n3_copy_out(c, e, r, lab, esz):
    """[BN tokens][BM rows] tile of esz-byte elements (row bytes RB, 16-byte chunk index XOR (token & 7)) -> 16-byte
    coalesced stores of y[mt0 + token, tile * BM + ...] for tokens below m."""
    RB = c.BM * esz
    NCH = RB // 16
    assert NCH & (NCH - 1) == 0 and NCH >= 8
    r(".b32", "%o0", "%o1", "%o2", "%o3", "%ot", "%otok", "%och", "%oa", "%on", "%ogt")
    r(".b64", "%og")
    r(".pred", "%po")
    e("sub.u32 %ot, %tx, 128;")
    lab("O_LOOP")
    e(f"setp.ge.u32 %po, %ot, {c.BN * NCH};")
    e("@%po bra O_DONE;")
    e(f"shr.u32 %otok, %ot, {NCH.bit_length() - 1};")
    e(f"and.b32 %och, %ot, {NCH - 1};")
    e("add.u32 %ogt, %otok, %mt0;")
    e("setp.ge.u32 %po, %ogt, %m;")
    e("@%po bra O_DONE;")
    e("and.b32 %oa, %otok, 7;")
    e("xor.b32 %oa, %oa, %och;")
    e("shl.b32 %oa, %oa, 4;")
    e(f"mad.lo.u32 %oa, %otok, {RB}, %oa;")
    e("add.u32 %oa, %oa, %sb;")
    e("ld.shared.v4.b32 {%o0, %o1, %o2, %o3}, [%oa];")
    e(f"mul.lo.u32 %on, %tile, {c.BM};")
    e(f"mad.lo.u32 %on, %och, {16 // esz}, %on;")
    e(f"mad.lo.u32 %on, %ogt, {c.N}, %on;")
    e(f"mul.wide.u32 %og, %on, {esz};")
    e("add.u64 %og, %gy, %og;")
    e("st.global.v4.b32 [%og], {%o0, %o1, %o2, %o3};")
    e(f"add.u32 %ot, %ot, {c.NC};")
    e("bra.uni O_LOOP;")
    lab("O_DONE")

def _n3_epi_bf16(c, e, r, lab):
    """Fragment (warp q of warpgroup cw, lane l): rows cw*64 + q*16 + (l>>2) (+8), tokens 8j + 2(l&3) (+1).
    cvt to BF16 pairs, stmatrix.x4.trans 8x8 blocks into the [token][row] tile (16-byte chunk XOR (token & 7))."""
    RB = c.BM * 2
    for j in range(c.BN // 8):
        r(".b32", f"%x{2 * j}", f"%x{2 * j + 1}")
        e(f"cvt.rn.bf16x2.f32 %x{2 * j}, %d{4 * j + 1}, %d{4 * j};")
        e(f"cvt.rn.bf16x2.f32 %x{2 * j + 1}, %d{4 * j + 3}, %d{4 * j + 2};")
    # stmatrix.x4.trans: matrices (n8 block jj rows 0-7 | rows 8-15, block jj+1 rows 0-7 | rows 8-15); lane L addresses
    # row (L & 7) of matrix L >> 3: token jj*8 + (L >> 4)*8 + (L & 7), rows cw*64 + q*16 + ((L >> 3) & 1)*8
    r(".b32", "%sm_tok", "%sm_ch", "%sm_a", "%sm_t", "%sm_mat")
    e("shr.u32 %sm_mat, %lane, 3;")
    e("and.b32 %sm_tok, %lane, 7;")
    e("shr.u32 %sm_t, %sm_mat, 1;")
    e("mad.lo.u32 %sm_tok, %sm_t, 8, %sm_tok;")
    e("and.b32 %sm_t, %sm_mat, 1;")
    e("mad.lo.u32 %sm_ch, %cw, 8, %sm_t;")
    e("mad.lo.u32 %sm_ch, %eq, 2, %sm_ch;")
    for jj in range(0, c.BN // 8, 2):
        e(f"add.u32 %sm_t, %sm_tok, {jj * 8};")
        e("and.b32 %sm_a, %sm_t, 7;")
        e("xor.b32 %sm_a, %sm_a, %sm_ch;")
        e("shl.b32 %sm_a, %sm_a, 4;")
        e(f"mad.lo.u32 %sm_a, %sm_t, {RB}, %sm_a;")
        e("add.u32 %sm_a, %sm_a, %sb;")
        e(f"stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%sm_a], "
          f"{{%x{2 * jj}, %x{2 * jj + 1}, %x{2 * jj + 2}, %x{2 * jj + 3}}};")
    e(f"bar.sync 1, {c.NC};")
    _n3_copy_out(c, e, r, lab, 2)


@dataclass(frozen=True)
class _N3CfgT:
    """Non-swapped tile: 64 tokens (wgmma M, A = x tile) by BW weight rows (wgmma N, B = W tile), one consumer
    warpgroup, all K. For N that 64/128-row swap-AB tiles cannot split into one wave (4608 = 32 x 144 -> 128 CTAs)."""
    N: int
    K: int
    BW: int = 144      # weight rows per tile (wgmma N, multiple of 8, <= 256)
    MT: int = 4        # token tiles of 64: m <= 64 * MT
    NS: int = 8
    OUT: str = "f32"   # "f32" or "bf16"
    S: int = 1         # split-K: 1, or 2 (the two halves of K run on CTAs cid and cid + NT, reduce-scatter through
                       # a global workspace: each rank owns half of the tile's n8 blocks)

    @property
    def KB(self): return self.K // 64
    @property
    def NWT(self): return self.N // self.BW
    @property
    def NT(self): return self.NWT * self.MT
    @property
    def GRID(self): return self.NT * self.S
    @property
    def NBH(self): return self.BW // 16                 # n8 blocks per rank (S = 2)
    @property
    def XT(self): return 64 * 128
    @property
    def WT(self): return self.BW * 128
    @property
    def ST(self): return self.XT + self.WT
    @property
    def NACC(self): return self.BW // 2
    @property
    def BAR(self): return self.NS * self.ST
    @property
    def SMEM(self): return self.BAR + 16 * self.NS + 64 + 1024
    @property
    def THREADS(self): return 256
    @property
    def BN(self): return 64                    # x box rows (tokens per tile)
    @property
    def BM(self): return self.BW               # W box rows
    @property
    def name(self):
        return f"okc_n256t_n{self.N}_k{self.K}_bw{self.BW}_mt{self.MT}_s{self.NS}_{self.OUT}_k{self.S}"

    def check(self):
        assert self.K % 64 == 0 and self.N % self.BW == 0 and self.BW % 8 == 0 and 8 <= self.BW <= 256
        assert self.S in (1, 2) and (self.S == 1 or (self.BW % 16 == 0 and self.KB % 2 == 0))
        assert self.ST % 1024 == 0 and self.OUT in ("bf16", "f32") and self.SMEM <= 232448


def _n3_gen_t(c: _N3CfgT) -> str:
    """PTX of the tokens-as-M kernel: params (y, m, wmap, xmap). Tile t: W tile t / MT, tokens [(t % MT) * 64, +64);
    the two CTAs of a TPC share the W tile. Epilogue straight from the fragments (thread: tokens q*16 + l/4 (+8), rows
    8j + 2(l%4) (+1)), FP32 as 8-byte stores, BF16 as 4-byte stores."""
    c.check()
    L, regs = [], {}

    def r(ty, *names):
        for n in names:
            regs[n] = ty

    def e(s):
        L.append("\t" + s)

    def lab(s):
        L.append(s + ":")

    NS, ST, XT = c.NS, c.ST, c.XT
    KB = c.KB // c.S                               # k-blocks per CTA
    FULL, EMPTY = c.BAR, c.BAR + 8 * NS
    r(".b32", "%tx", "%warp", "%lane", "%wg", "%cid", "%sraw", "%sb", "%m", "%tile", "%mt0", "%rank", "%tq")
    r(".b64", "%gy", "%gwm", "%gxm", "%gws", "%gsy")
    r(".pred", "%pp")
    e("mov.u32 %tx, %tid.x;")
    e("shr.u32 %warp, %tx, 5;")
    e("and.b32 %lane, %tx, 31;")
    e("shr.u32 %wg, %tx, 7;")
    e("mov.u32 %cid, %ctaid.x;")
    e("mov.u32 %sraw, smem;")
    e("add.u32 %sb, %sraw, 1023;")
    e("and.b32 %sb, %sb, -1024;")
    e("ld.param.u64 %gy, [p_y];")
    e("cvta.to.global.u64 %gy, %gy;")
    e("ld.param.u32 %m, [p_m];")
    e("mov.b64 %gwm, p_wmap;")
    e("cvta.param.u64 %gwm, %gwm;")
    e("mov.b64 %gxm, p_xmap;")
    e("cvta.param.u64 %gxm, %gxm;")
    e("ld.param.u64 %gws, [p_ws];")
    e("cvta.to.global.u64 %gws, %gws;")
    e("ld.param.u64 %gsy, [p_sync];")
    e("cvta.to.global.u64 %gsy, %gsy;")
    e(f"rem.u32 %tq, %cid, {c.NT};")               # output tile: W tile tq / MT, tokens [(tq % MT) * 64, +64)
    e(f"div.u32 %rank, %cid, {c.NT};")             # split-K rank: k-blocks [rank * KB, +KB)
    e(f"div.u32 %tile, %tq, {c.MT};")
    e(f"rem.u32 %mt0, %tq, {c.MT};")
    e("shl.b32 %mt0, %mt0, 6;")
    e("setp.ne.u32 %pp, %tx, 0;")
    e("@%pp bra INIT_DONE;")
    for s_ in range(NS):
        e(f"mbarrier.init.shared::cta.b64 [%sb+{FULL + 8 * s_}], 1;")
        e(f"mbarrier.init.shared::cta.b64 [%sb+{EMPTY + 8 * s_}], 128;")
    e("fence.mbarrier_init.release.cluster;")
    e("fence.proxy.async.shared::cta;")
    lab("INIT_DONE")
    e("bar.sync 0;")
    e("setp.ne.u32 %pp, %wg, 0;")
    e("@%pp bra CONSUMER;")

    r(".b32", "%ps", "%pph", "%pfull", "%pdst", "%pk", "%pwr", "%pzero", "%pi")
    r(".pred", "%pwait", "%pwrap", "%plast")
    e("setp.ne.u32 %pp, %tx, 0;")
    e("@%pp bra PROD_DONE;")
    e("prefetch.tensormap [%gwm];")
    e("prefetch.tensormap [%gxm];")
    e("mov.u32 %pzero, 0;")
    e(f"mul.lo.u32 %pwr, %tile, {c.KB};")
    e(f"mad.lo.u32 %pwr, %rank, {KB}, %pwr;")
    e(f"mul.lo.u32 %pwr, %pwr, {c.BW};")           # repacked W row of (tile, first k-block)
    e(f"mul.lo.u32 %pk, %rank, {KB * 64};")
    e("mov.u32 %ps, 0;")
    e("mov.u32 %pph, 1;")
    e("mov.u32 %pi, 0;")
    lab("P_LOOP")
    e("mad.lo.u32 %pfull, %ps, 8, %sb;")
    lab("P_WAIT")
    e(f"mbarrier.try_wait.parity.shared::cta.b64 %pwait, [%pfull+{EMPTY}], %pph;")
    e("@!%pwait bra P_WAIT;")
    e(f"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%pfull+{FULL}], {ST};")
    e(f"mad.lo.u32 %pdst, %ps, {ST}, %sb;")
    e("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
      f"[%pdst], [%gxm, {{%pk, %mt0}}], [%pfull+{FULL}];")
    e(f"add.u32 %pdst, %pdst, {XT};")
    e("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
      f"[%pdst], [%gwm, {{%pzero, %pwr}}], [%pfull+{FULL}];")
    e("add.u32 %pk, %pk, 64;")
    e(f"add.u32 %pwr, %pwr, {c.BW};")
    e("add.u32 %ps, %ps, 1;")
    e(f"setp.eq.u32 %pwrap, %ps, {NS};")
    e("@%pwrap mov.u32 %ps, 0;")
    e("@%pwrap xor.b32 %pph, %pph, 1;")
    e("add.u32 %pi, %pi, 1;")
    e(f"setp.lt.u32 %plast, %pi, {KB};")
    e("@%plast bra P_LOOP;")
    lab("PROD_DONE")
    e("ret;")

    lab("CONSUMER")
    NA = c.NACC
    if c.S == 2:
        r(".b32", "%sflag")
        r(".b64", "%gfa", "%gca")
        e(f"mul.wide.u32 %gca, %tq, 4;")
        e("add.u64 %gca, %gsy, %gca;")                 # counter cnt[tq]
        e(f"add.u64 %gfa, %gca, {4 * c.NT};")          # sense flag flag[tq]
        e("ld.relaxed.gpu.global.u32 %sflag, [%gfa];")   # flips only after both ranks of this call arrived
    for i in range(NA):
        r(".f32", f"%d{i}")
        e(f"mov.f32 %d{i}, 0f00000000;")
    r(".b32", "%ci", "%cs", "%cph", "%cfull", "%cst", "%ca", "%cb", "%cdh", "%cprev")
    r(".b64", "%da", "%db")
    r(".pred", "%pt", "%cwait", "%cwrap", "%clast", "%cfirst")
    e("setp.eq.u32 %pt, %tx, %tx;")
    e("mov.u32 %cdh, 0x40000040;")
    e("mov.u32 %ci, 0;")
    e("mov.u32 %cs, 0;")
    e("mov.u32 %cph, 0;")
    e(f"add.u32 %cprev, %sb, {EMPTY + 8 * (NS - 1)};")
    acc = "{" + ", ".join(f"%d{i}" for i in range(NA)) + "}"
    lab("C_LOOP")
    e("mad.lo.u32 %cfull, %cs, 8, %sb;")
    lab("C_WAIT")
    e(f"mbarrier.try_wait.parity.shared::cta.b64 %cwait, [%cfull+{FULL}], %cph;")
    e("@!%cwait bra C_WAIT;")
    e(f"mad.lo.u32 %ca, %cs, {ST}, %sb;")          # A = x tile (64 tokens)
    e(f"add.u32 %cb, %ca, {XT};")                  # B = W tile (BW rows)
    e("shr.u32 %ca, %ca, 4;")
    e("shr.u32 %cb, %cb, 4;")
    e("or.b32 %ca, %ca, 0x10000;")
    e("or.b32 %cb, %cb, 0x10000;")
    e("wgmma.fence.sync.aligned;")
    for kk in range(4):
        e("mov.b64 %da, {%ca, %cdh};")
        e("mov.b64 %db, {%cb, %cdh};")
        e(f"wgmma.mma_async.sync.aligned.m64n{c.BW}k16.f32.bf16.bf16 {acc}, %da, %db, %pt, 1, 1, 0, 0;")
        if kk < 3:
            e("add.u32 %ca, %ca, 2;")
            e("add.u32 %cb, %cb, 2;")
    e("wgmma.commit_group.sync.aligned;")
    e("wgmma.wait_group.sync.aligned 1;")
    e("setp.eq.u32 %cfirst, %ci, 0;")
    e("@!%cfirst mbarrier.arrive.shared::cta.b64 _, [%cprev];")
    e(f"add.u32 %cprev, %cfull, {EMPTY};")
    e("add.u32 %ci, %ci, 1;")
    e("add.u32 %cs, %cs, 1;")
    e(f"setp.eq.u32 %cwrap, %cs, {NS};")
    e("@%cwrap mov.u32 %cs, 0;")
    e("@%cwrap xor.b32 %cph, %cph, 1;")
    e(f"setp.lt.u32 %clast, %ci, {KB};")
    e("@%clast bra C_LOOP;")
    e("wgmma.wait_group.sync.aligned 0;")
    jown = range(c.BW // 8)
    if c.S == 2:
        _n3_rs2_t(c, e, r, lab)
    # epilogue straight from the fragments
    esz = 4 if c.OUT == "f32" else 2
    r(".b32", "%et", "%ec", "%eq", "%ex0", "%ex1")
    r(".b64", "%ea", "%eb")
    r(".pred", "%pe0", "%pe1")
    e("and.b32 %eq, %warp, 3;")
    e("shr.u32 %et, %lane, 2;")
    e("mad.lo.u32 %et, %eq, 16, %et;")
    e("add.u32 %et, %et, %mt0;")                   # token of d[4j], d[4j+1]; +8 for d[4j+2], d[4j+3]
    e("setp.lt.u32 %pe0, %et, %m;")
    e("add.u32 %ec, %et, 8;")
    e("setp.lt.u32 %pe1, %ec, %m;")
    e("and.b32 %ec, %lane, 3;")
    e("shl.b32 %ec, %ec, 1;")
    e(f"mad.lo.u32 %ec, %tile, {c.BW}, %ec;")       # output column of d[4j]
    e(f"mad.lo.u32 %ec, %et, {c.N}, %ec;")
    e(f"mul.wide.u32 %ea, %ec, {esz};")
    e("add.u64 %ea, %gy, %ea;")
    e(f"add.u64 %eb, %ea, {8 * c.N * esz};")
    def stores(js):
        for j in js:
            if c.OUT == "f32":
                e(f"@%pe0 st.global.v2.f32 [%ea+{j * 8 * esz}], {{%d{4 * j}, %d{4 * j + 1}}};")
                e(f"@%pe1 st.global.v2.f32 [%eb+{j * 8 * esz}], {{%d{4 * j + 2}, %d{4 * j + 3}}};")
            else:
                e(f"cvt.rn.bf16x2.f32 %ex0, %d{4 * j + 1}, %d{4 * j};")
                e(f"cvt.rn.bf16x2.f32 %ex1, %d{4 * j + 3}, %d{4 * j + 2};")
                e(f"@%pe0 st.global.b32 [%ea+{j * 8 * esz}], %ex0;")
                e(f"@%pe1 st.global.b32 [%eb+{j * 8 * esz}], %ex1;")
    if c.S == 1:
        stores(jown)
    else:
        r(".pred", "%prk")
        e("setp.ne.u32 %prk, %rank, 0;")
        e("@%prk bra E_RANK1;")
        stores(range(c.NBH))
        e("ret;")
        lab("E_RANK1")
        stores(range(c.NBH, 2 * c.NBH))
    e("ret;")
    head = [".version 8.1", ".target sm_90a", ".address_size 64", "",
            ".extern .shared .align 1024 .b8 smem[];", "",
            f".visible .entry {c.name}(",
            "\t.param .u64 p_y, .param .u32 p_m, .param .u64 p_ws, .param .u64 p_sync,",
            "\t.param .align 64 .b8 p_wmap[128], .param .align 64 .b8 p_xmap[128]", ")",
            f".maxntid {c.THREADS}, 1, 1", "{"]
    decl = [f"\t.reg {ty} {nm};" for nm, ty in regs.items()]
    return "\n".join(head + decl + L + ["}", ""])


def _n3_rs2_t(c, e, r, lab):
    """S = 2 reduce-scatter. Rank 0 owns n8 blocks [0, NBH), rank 1 [NBH, 2 NBH). Each thread stores its other-rank
    blocks (fragment order: ws[((tq * 2 + dest) * NBH + jj) * 128 + thread] float4), then thread 0 of the warpgroup
    arrives: the second arriver (atom.add.acq_rel returns 1) resets the counter and flips the tile's sense flag
    (release); the first waits for the flip (acquire). Then every thread adds the peer's blocks (all loads in flight).
    Both ranks compute rank0 + rank1 (FP32 addition commutes): deterministic."""
    NBH = c.NBH
    r(".b32", "%rt", "%rz", "%rold")
    r(".b64", "%rp", "%rq")
    r(".pred", "%pr0", "%prl", "%prs")
    r(".f32", "%rv0", "%rv1", "%rv2", "%rv3")
    e("sub.u32 %rt, %tx, 128;")
    e("setp.eq.u32 %pr0, %rank, 0;")
    # send: dest = 1 - rank, jj = j - NBH * dest
    e("mul.lo.u32 %rz, %tq, 2;")
    e("selp.u32 %rold, 1, 0, %pr0;")                # dest
    e("add.u32 %rz, %rz, %rold;")
    e(f"mul.lo.u32 %rz, %rz, {NBH * 128};")
    e("add.u32 %rz, %rz, %rt;")
    e("mul.wide.u32 %rp, %rz, 16;")
    e("add.u64 %rp, %gws, %rp;")
    e("@!%pr0 bra RS_SEND1;")
    for jj in range(NBH):                             # rank 0 sends blocks NBH.. to rank 1
        j = NBH + jj
        e(f"st.global.v4.f32 [%rp+{jj * 128 * 16}], {{%d{4 * j}, %d{4 * j + 1}, %d{4 * j + 2}, %d{4 * j + 3}}};")
    e("bra.uni RS_SENT;")
    lab("RS_SEND1")
    for jj in range(NBH):                             # rank 1 sends blocks 0.. to rank 0
        j = jj
        e(f"st.global.v4.f32 [%rp+{jj * 128 * 16}], {{%d{4 * j}, %d{4 * j + 1}, %d{4 * j + 2}, %d{4 * j + 3}}};")
    lab("RS_SENT")
    e("bar.sync 1, 128;")
    e("setp.ne.u32 %prs, %rt, 0;")
    e("@%prs bra RS_SYNCED;")
    e("atom.add.acq_rel.gpu.global.u32 %rold, [%gca], 1;")
    e("setp.eq.u32 %prl, %rold, 1;")
    e("@!%prl bra RS_SPIN;")
    e("st.relaxed.gpu.global.u32 [%gca], 0;")
    e("xor.b32 %rold, %sflag, 1;")
    e("st.release.gpu.global.u32 [%gfa], %rold;")
    e("bra.uni RS_SYNCED;")
    lab("RS_SPIN")
    e("ld.acquire.gpu.global.u32 %rold, [%gfa];")
    e("setp.eq.u32 %prl, %rold, %sflag;")
    e("@%prl bra RS_SPIN;")
    lab("RS_SYNCED")
    e("bar.sync 1, 128;")
    # receive: my blocks from ws[tq][rank]
    e("mul.lo.u32 %rz, %tq, 2;")
    e("add.u32 %rz, %rz, %rank;")
    e(f"mul.lo.u32 %rz, %rz, {NBH * 128};")
    e("add.u32 %rz, %rz, %rt;")
    e("mul.wide.u32 %rq, %rz, 16;")
    e("add.u64 %rq, %gws, %rq;")
    for half in (0, 1):
        tag = f"RS_ADD{half}"
        if half == 0:
            e("@!%pr0 bra RS_ADD1;")
        else:
            lab(tag)
        for jj in range(NBH):
            r(".f32", f"%rw{jj}_0", f"%rw{jj}_1", f"%rw{jj}_2", f"%rw{jj}_3")
            e(f"ld.global.cg.v4.f32 {{%rw{jj}_0, %rw{jj}_1, %rw{jj}_2, %rw{jj}_3}}, [%rq+{jj * 128 * 16}];")
        for jj in range(NBH):
            j = jj + (0 if half == 0 else NBH)
            for q in range(4):
                e(f"add.f32 %d{4 * j + q}, %d{4 * j + q}, %rw{jj}_{q};")
        if half == 0:
            e("bra.uni RS_DONE;")
    lab("RS_DONE")


def _n_prepare(weights, state):
    """Compile and load the m = 256 kernels, repack W tile-major ([N/BM][K/64][BM][64], the same BF16 values) and build
    its TMA map. Any failure leaves the route out for that layer."""
    state["n256"] = {}
    if not (USE_N256 and state.get("sm90")):
        return
    ext = _get_ext()
    d = ext.drv
    packs = {}   # (layer, tile rows) -> (repacked W, TMA map): the m = 128 and m = 256 pooler tiles share one layout
    for (layer, bucket), cfgd in N256_ROUTES.items():
        if layer not in weights:
            continue
        try:
            w = weights[layer]
            n, k = w.shape
            tm = "BW" in cfgd                      # tokens-as-M family (qkv: split-K 2 + reduce-scatter)
            c = (_N3CfgT if tm else _N3Cfg)(N=n, K=k, **cfgd)
            c.check()
            if tm and c.S > 1 and ext.nsm < c.GRID:   # the split ranks spin-wait for each other: all CTAs resident
                raise RuntimeError(f"{c.GRID} CTAs need {c.GRID} SMs, have {ext.nsm}")
            ptx = _n3_gen_t(c) if tm else _n3_gen(c)
            info0 = PTX_JIT.get("info_log")
            try:
                image, _how = _toolkit_cubin(ptx) if _USE_PTXC else (None, "")
            except Exception:   # noqa: BLE001 - no toolkit compiler: the driver JIT compiles the PTX
                image = None
            if info0 is not None:
                PTX_JIT["info_log"] = info0
            if image is None:
                image = ptx.encode() + b"\0"
            mod, f = ctypes.c_void_p(), ctypes.c_void_p()
            d.check(d.cuModuleLoadData(ctypes.byref(mod), image), f"cuModuleLoadData {c.name}")
            d.check(d.cuModuleGetFunction(ctypes.byref(f), mod, c.name.encode()), f"cuModuleGetFunction {c.name}")
            d.check(d.cuFuncSetAttribute(f, _CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, c.SMEM), "n256 smem")
            if (layer, c.BM) not in packs:
                wp = w.contiguous().view(n // c.BM, c.BM, k // 64, 64).permute(0, 2, 1, 3).contiguous().view(-1, 64)
                packs[(layer, c.BM)] = (wp, _map_2d(d, wp.data_ptr(), wp.shape[0], 64, c.BM))
            wp, wmap = packs[(layer, c.BM)]
            ws = torch.empty(max(1, c.NT * 2 * c.NBH * 128 * 4) if tm else 1, dtype=torch.float32, device=w.device)
            sync = torch.zeros(2 * (c.NT if tm else 1), dtype=torch.int32, device=w.device)   # counters, sense flags
            state["n256"][(layer, bucket)] = (c, f, mod, wp, wmap, ws, sync)
        except Exception as e:   # noqa: BLE001
            print(f"[okc] n256 {layer} m<={bucket}: {type(e).__name__}: {str(e)[:200]} -> route off", file=sys.stderr)


def _run_n256(x, layer, m, n, k, state):
    c, f, _, _, wmap, ws, sync = state["n256"][(layer, _n256_bucket(m))]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    ext = _get_ext()
    xmap = _map_2d(ext.drv, x.data_ptr(), m, k, c.BN)
    if isinstance(c, _N3CfgT):
        args = [ctypes.c_uint64(out.data_ptr()), ctypes.c_uint32(m), ctypes.c_uint64(ws.data_ptr()),
                ctypes.c_uint64(sync.data_ptr()), wmap, xmap]
    else:
        args = [ctypes.c_uint64(out.data_ptr()), ctypes.c_uint32(m), wmap, xmap]
    ext._launch(f, c.GRID, c.THREADS, c.SMEM, args)
    return out



# ------------------------------------------------------------------------------------- fork S: router m = 33..256 PTX GEMM
# Our own hand-written PTX (generator below; standalone module and notes: evidence/proj-ro-20261029, dev/gr.py, qr.py):
# out[m, 256] (FP32) = x @ (hi + lo)^T, the FP32 router weights as a BF16 hi + lo pair with FP32 accumulation. Swap-AB
# SS-wgmma m64n64k16: a CTA owns 64 W rows x 64 tokens x a K range (row group rg of 4, token tile tt, split ks); each x
# tile feeds the hi and the lo wgmma. W is packed at prepare() so every CTA streams one contiguous run of 16 KB
# [hi | lo] chunks already in the 128B-swizzle order (1-D bulk copies); x comes by TMA. Split-K partials are added into
# the FP32 output with red.global.add.v4.f32 (order-dependent FP32 sums, like the public rk):
#   'red' (m 129..256): a helper warp clears this CTA's 1/grid slice of out, then a grid-wide counter barrier.
#   'st0' (m 33..128): split 0 takes only K0 k-blocks, stores its partial and releases a per-launch epoch flag; the other
#        splits add after that flag. No clear, no grid barrier (that barrier lands only when the read stream ends).
# H200, judge-like raw us (no idle gap), against the public rk: m = 128 -0.2, m = 256 -0.35 to -0.4.
# Offered to the autotuner as route 'ro'; it is kept only where it is faster. Every CTA must be resident (spin waits):
# grid 128 <= SMs, checked at prepare.
USE_RO = True
RO_ROUTES = {32: dict(BT=32, NTT=1, S=16, NS=8, MODE="red"),             # m 17..32 (2026-10-29)
             128: dict(BT=64, NTT=2, S=16, NS=6, MODE="st0", K0=2),   # m 33..128
             256: dict(BT=64, NTT=4, S=8, NS=8, MODE="red")}          # m 129..256
_RO_NKB = 128   # 8192 / 64 k-blocks


def _ro_bucket(m):
    return 32 if 16 < m <= 32 else 128 if 32 < m <= 128 else 256 if 128 < m <= 256 else 0


@dataclass(frozen=True)
class _RoCfg:
    BT: int        # token tile = wgmma N
    NTT: int       # token tiles: grid = 4 row groups x NTT x S
    S: int         # K splits
    NS: int        # ring slots
    MODE: str      # "red" | "st0"
    K0: int = 0    # st0: k-blocks of split 0

    @property
    def STAGE(self): return 2 * 8192 + self.BT * 128
    @property
    def P(self): return 68                                   # staging pitch (floats)
    @property
    def EMPTY(self): return 8 * self.NS
    @property
    def ZBAR(self): return 16 * self.NS
    @property
    def RING(self): return 1024
    @property
    def SMEM(self): return 1024 + self.RING + max(self.NS * self.STAGE, self.BT * self.P * 4)
    @property
    def THREADS(self): return 192
    @property
    def grid(self): return 4 * self.NTT * self.S
    @property
    def name(self): return f"okc_ro_b{self.BT}_t{self.NTT}_s{self.S}_n{self.NS}_{self.MODE}_k{self.K0}"


def _ro_gen(c: _RoCfg) -> str:
    assert c.BT % 8 == 0 and 8 <= c.BT <= 256 and c.MODE in ("red", "st0")
    assert c.MODE != "st0" or (2 <= c.S and 1 <= c.K0 < _RO_NKB)
    L, regs = [], {}

    def r(ty, *names):
        for nm in names:
            regs[nm] = ty

    def e(s):
        L.append("\t" + s)

    def lab(s):
        L.append(s + ":")

    BT, S, NS, P, STAGE, G = c.BT, c.S, c.NS, c.P, c.STAGE, 4
    NACC = BT // 2
    r(".b32", "%tx", "%warp", "%lane", "%cta", "%rg", "%ks", "%tt", "%trow", "%kb0", "%kb1", "%nk", "%sb", "%sraw", "%m",
      "%t0", "%t1", "%target", "%v0")
    r(".b64", "%gout", "%gcnt", "%gwp", "%gxm", "%a0", "%pwa")
    r(".pred", "%p0", "%p1")
    e("mov.u32 %tx, %tid.x;")
    e("shr.u32 %warp, %tx, 5;")
    e("and.b32 %lane, %tx, 31;")
    e("mov.u32 %cta, %ctaid.x;")
    e(f"rem.u32 %rg, %cta, {G};")
    e(f"div.u32 %ks, %cta, {G};")
    e(f"rem.u32 %tt, %ks, {c.NTT};")
    e(f"div.u32 %ks, %ks, {c.NTT};")
    e(f"mul.lo.u32 %trow, %tt, {BT};")
    if c.MODE == "st0":
        # split 0 takes K0 k-blocks; splits 1..S-1 share the other 128 - K0 evenly
        r(".pred", "%pk0")
        e("setp.eq.u32 %pk0, %ks, 0;")
        e("sub.u32 %t0, %ks, 1;")
        e(f"mul.lo.u32 %kb0, %t0, {_RO_NKB - c.K0};")
        e(f"div.u32 %kb0, %kb0, {S - 1};")
        e(f"add.u32 %kb0, %kb0, {c.K0};")
        e(f"mul.lo.u32 %kb1, %ks, {_RO_NKB - c.K0};")
        e(f"div.u32 %kb1, %kb1, {S - 1};")
        e(f"add.u32 %kb1, %kb1, {c.K0};")
        e("@%pk0 mov.u32 %kb0, 0;")
        e(f"@%pk0 mov.u32 %kb1, {c.K0};")
    else:
        e(f"mul.lo.u32 %kb0, %ks, {_RO_NKB};")
        e(f"div.u32 %kb0, %kb0, {S};")
        e(f"mad.lo.u32 %kb1, %ks, {_RO_NKB}, {_RO_NKB};")
        e(f"div.u32 %kb1, %kb1, {S};")
    e("sub.u32 %nk, %kb1, %kb0;")
    e("mov.u32 %sraw, smem;")
    e("add.u32 %sb, %sraw, 1023;")
    e("and.b32 %sb, %sb, -1024;")
    for g, pn in (("gout", "p_out"), ("gcnt", "p_cnt"), ("gwp", "p_wp")):
        e(f"ld.param.u64 %{g}, [{pn}];")
        e(f"cvta.to.global.u64 %{g}, %{g};")
    e("ld.param.u32 %m, [p_m];")
    e("mov.b64 %gxm, p_xmap;")
    e("cvta.param.u64 %gxm, %gxm;")
    e("setp.ne.u32 %p0, %tx, 0;")
    e("@%p0 bra INIT_DONE;")
    for s in range(NS):
        e(f"mbarrier.init.shared::cta.b64 [%sb+{8 * s}], 1;")
        e(f"mbarrier.init.shared::cta.b64 [%sb+{c.EMPTY + 8 * s}], 128;")
    e(f"mbarrier.init.shared::cta.b64 [%sb+{c.ZBAR}], 1;")
    e("fence.mbarrier_init.release.cluster;")
    e("fence.proxy.async.shared::cta;")
    lab("INIT_DONE")
    e("bar.sync 0;")
    e("setp.eq.u32 %p0, %warp, 4;")
    e("@%p0 bra PRODUCER;")
    e("setp.eq.u32 %p0, %warp, 5;")
    e("@%p0 bra HELPER;")
    e("bra.uni CONSUMER;")

    # ---------------- producer (warp 4, lane 0): [W chunk 16 KB by bulk copy | x tile by TMA] per k-block ----------------
    lab("PRODUCER")
    r(".b32", "%pi", "%pslot", "%pph", "%pfull", "%pdst", "%pc0")
    r(".pred", "%pw", "%pwrap")
    e("setp.ne.u32 %p0, %lane, 0;")
    e("@%p0 bra P_END;")
    e("prefetch.tensormap [%gxm];")
    e("mov.u32 %pi, 0;")
    e("mov.u32 %pslot, 0;")
    e("mov.u32 %pph, 1;")
    lab("P_LOOP")
    e("setp.ge.u32 %p0, %pi, %nk;")
    e("@%p0 bra P_END;")
    e("mad.lo.u32 %pfull, %pslot, 8, %sb;")
    lab("P_WAIT")
    e(f"mbarrier.try_wait.parity.shared::cta.b64 %pw, [%pfull+{c.EMPTY}], %pph;")
    e("@!%pw bra P_WAIT;")
    e(f"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%pfull], {STAGE};")
    e(f"mad.lo.u32 %pdst, %pslot, {STAGE}, %sb;")
    e(f"add.u32 %pdst, %pdst, {c.RING};")
    e("add.u32 %pc0, %kb0, %pi;")
    e(f"mad.lo.u32 %t1, %rg, {_RO_NKB}, %pc0;")
    e("mul.wide.u32 %pwa, %t1, 16384;")
    e("add.u64 %pwa, %gwp, %pwa;")
    e("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%pdst], [%pwa], 16384, [%pfull];")
    e("shl.b32 %pc0, %pc0, 6;")
    e("add.u32 %t0, %pdst, 16384;")
    e("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%t0], [%gxm, {%pc0, %trow}], [%pfull];")
    e("add.u32 %pi, %pi, 1;")
    e("add.u32 %pslot, %pslot, 1;")
    e(f"setp.eq.u32 %pwrap, %pslot, {NS};")
    e("@%pwrap mov.u32 %pslot, 0;")
    e("@%pwrap xor.b32 %pph, %pph, 1;")
    e("bra.uni P_LOOP;")
    lab("P_END")
    e("ret;")

    # ---------------- helper (warp 5): 'red' clears this CTA's slice of out, then a grid-wide counter barrier ----------
    lab("HELPER")
    if c.MODE == "red":
        r(".b32", "%hn4", "%hper", "%hz0", "%hz1", "%hi", "%hv")
        r(".pred", "%hp")
        r(".f32", "%fz")
        e("mov.f32 %fz, 0f00000000;")
        e("setp.ne.u32 %hp, %lane, 0;")
        e("@%hp bra H_NOCNT;")
        e("ld.relaxed.gpu.global.u32 %hv, [%gcnt];")      # launches before this one: value / grid (monotonic)
        e(f"div.u32 %target, %hv, {c.grid};")
        e(f"mad.lo.u32 %target, %target, {c.grid}, {c.grid};")
        lab("H_NOCNT")
        e("shl.b32 %hn4, %m, 6;")                         # float4s in out (m x 256 floats)
        e(f"add.u32 %hper, %hn4, {c.grid - 1};")
        e(f"div.u32 %hper, %hper, {c.grid};")
        e("mul.lo.u32 %hz0, %cta, %hper;")
        e("add.u32 %hz1, %hz0, %hper;")
        e("min.u32 %hz1, %hz1, %hn4;")
        e("add.u32 %hi, %hz0, %lane;")
        lab("H_ZLOOP")
        e("setp.ge.u32 %hp, %hi, %hz1;")
        e("@%hp bra H_ZDONE;")
        e("mul.wide.u32 %a0, %hi, 16;")
        e("add.u64 %a0, %gout, %a0;")
        e("st.global.v4.f32 [%a0], {%fz, %fz, %fz, %fz};")
        e("add.u32 %hi, %hi, 32;")
        e("bra.uni H_ZLOOP;")
        lab("H_ZDONE")
        e("bar.warp.sync 0xffffffff;")
        e("setp.ne.u32 %hp, %lane, 0;")
        e("@%hp bra H_END;")
        e("fence.acq_rel.gpu;")
        e("red.release.gpu.global.add.u32 [%gcnt], 1;")
        lab("H_SPIN")
        e("ld.acquire.gpu.global.u32 %hv, [%gcnt];")
        e("sub.u32 %hv, %hv, %target;")
        e("setp.lt.s32 %hp, %hv, 0;")
        e("@%hp nanosleep.u32 64;")
        e("@%hp bra H_SPIN;")
        e(f"mbarrier.arrive.shared::cta.b64 _, [%sb+{c.ZBAR}];")
    lab("H_END")
    e("ret;")

    # ---------------- consumers (warps 0-3): SS-wgmma m64n{BT}k16 on the hi tile, then the lo tile ----------------
    lab("CONSUMER")
    r(".b32", "%g", "%tq", "%ci", "%cslot", "%cph", "%cfull", "%cbase", "%rslot", "%dah", "%dal", "%db", "%dh")
    r(".b64", "%da_h", "%da_l", "%db_")
    r(".pred", "%pcw", "%pcwrap", "%pacc", "%prel")
    if c.MODE == "st0":
        # launch epoch: every CTA counts itself once per launch, so (count before mine) / grid = launches before this
        e("setp.ne.u32 %p0, %tx, 0;")
        e("@%p0 bra C_NOCNT0;")
        e("atom.relaxed.gpu.global.add.u32 %v0, [%gcnt], 1;")
        lab("C_NOCNT0")
    for i in range(NACC):
        r(".f32", f"%acc{i}")
        e(f"mov.f32 %acc{i}, 0f00000000;")
    e("shr.u32 %g, %lane, 2;")
    e("and.b32 %tq, %lane, 3;")
    e("setp.eq.u32 %pacc, %lane, %lane;")
    e(f"mov.u32 %dh, {64 | (1 << 30)};")
    acc_list = ", ".join(f"%acc{i}" for i in range(NACC))
    e("mov.u32 %ci, 0;")
    e("mov.u32 %cslot, 0;")
    e("mov.u32 %cph, 0;")
    e("mov.u32 %rslot, 0;")
    e("setp.eq.u32 %prel, 0, 1;")
    lab("C_LOOP")
    e("setp.ge.u32 %p0, %ci, %nk;")
    e("@%p0 bra C_DONE;")
    e("mad.lo.u32 %cfull, %cslot, 8, %sb;")
    lab("C_WAIT")
    e("mbarrier.try_wait.parity.shared::cta.b64 %pcw, [%cfull], %cph;")
    e("@!%pcw bra C_WAIT;")
    e(f"mad.lo.u32 %cbase, %cslot, {STAGE}, %sb;")
    e(f"add.u32 %cbase, %cbase, {c.RING};")
    for nm, off in (("%dah", 0), ("%dal", 8192), ("%db", 16384)):
        e(f"add.u32 %t0, %cbase, {off};")
        e(f"shr.u32 {nm}, %t0, 4;")
        e(f"and.b32 {nm}, {nm}, 0x3FFF;")
        e(f"or.b32 {nm}, {nm}, 0x10000;")
    e("wgmma.fence.sync.aligned;")
    for k16 in range(4):
        if k16:
            for nm in ("%dah", "%dal", "%db"):
                e(f"add.u32 {nm}, {nm}, 2;")
        e("mov.b64 %da_h, {%dah, %dh};")
        e("mov.b64 %da_l, {%dal, %dh};")
        e("mov.b64 %db_, {%db, %dh};")
        e(f"wgmma.mma_async.sync.aligned.m64n{BT}k16.f32.bf16.bf16 {{{acc_list}}}, %da_h, %db_, %pacc, 1, 1, 0, 0;")
        e(f"wgmma.mma_async.sync.aligned.m64n{BT}k16.f32.bf16.bf16 {{{acc_list}}}, %da_l, %db_, %pacc, 1, 1, 0, 0;")
    e("wgmma.commit_group.sync.aligned;")
    e("wgmma.wait_group.sync.aligned 1;")
    e("@%prel fence.proxy.async.shared::cta;")
    e(f"@%prel mbarrier.arrive.shared::cta.b64 _, [%rslot+{c.EMPTY}];")
    e("mov.u32 %rslot, %cfull;")
    e("setp.eq.u32 %prel, 0, 0;")
    e("add.u32 %ci, %ci, 1;")
    e("add.u32 %cslot, %cslot, 1;")
    e(f"setp.eq.u32 %pcwrap, %cslot, {NS};")
    e("@%pcwrap mov.u32 %cslot, 0;")
    e("@%pcwrap xor.b32 %cph, %cph, 1;")
    e("bra.uni C_LOOP;")
    lab("C_DONE")
    e("wgmma.wait_group.sync.aligned 0;")
    e("bar.sync 1, 128;")                                # every consumer is past the ring before it is reused

    # ---------------- stage the partial tile as T[token][row] (pitch P floats) ----------------
    r(".b32", "%tb")
    e("shl.b32 %t0, %warp, 4;")
    e("add.u32 %t0, %t0, %g;")                           # row = 16*warp + g (+8)
    e(f"mul.lo.u32 %t1, %tq, {2 * P};")                  # token = 8j + 2*tq (+1)
    e("add.u32 %t0, %t0, %t1;")
    e("shl.b32 %t0, %t0, 2;")
    e("add.u32 %tb, %sb, %t0;")
    for j in range(BT // 8):
        for q in range(4):
            e(f"st.shared.f32 [%tb+{c.RING + 4 * ((8 * j + (q & 1)) * P + 8 * (q >> 1))}], %acc{4 * j + q};")
    e("fence.proxy.async.shared::cta;")
    e("bar.sync 1, 128;")
    # v4 passes: f = tx + 128*it -> token = (tx>>4) + 8*it, quad q4 = tx & 15
    r(".b32", "%tok0", "%q4", "%sa", "%tok")
    r(".f32", "%x0", "%x1", "%x2", "%x3")
    e("shr.u32 %tok0, %tx, 4;")
    e("and.b32 %q4, %tx, 15;")
    e(f"mul.lo.u32 %sa, %tok0, {P};")
    e("shl.b32 %t0, %q4, 2;")
    e("add.u32 %sa, %sa, %t0;")
    e("shl.b32 %sa, %sa, 2;")
    e("add.u32 %sa, %sa, %sb;")
    NIT = BT * 16 // 128
    # out + ((trow + tok0) * 256 + rg * 64 + q4 * 4) * 4
    e("add.u32 %t0, %tok0, %trow;")
    e("shl.b32 %t0, %t0, 8;")
    e("shl.b32 %t1, %rg, 6;")
    e("add.u32 %t0, %t0, %t1;")
    e("shl.b32 %t1, %q4, 2;")
    e("add.u32 %t0, %t0, %t1;")
    e("mul.wide.u32 %a0, %t0, 4;")
    e("add.u64 %a0, %gout, %a0;")

    def adds(op):
        for it in range(NIT):
            e(f"add.u32 %tok, %tok0, {8 * it};")
            e("add.u32 %tok, %tok, %trow;")
            e("setp.lt.u32 %p1, %tok, %m;")
            e(f"@%p1 ld.shared.v4.f32 {{%x0, %x1, %x2, %x3}}, [%sa+{c.RING + 4 * 8 * it * P}];")
            e(f"@%p1 {op} [%a0+{4 * 8 * it * 256}], {{%x0, %x1, %x2, %x3}};")

    if c.MODE == "st0":
        r(".b64", "%afl")
        r(".b32", "%ep", "%fv")
        e(f"mad.lo.u32 %t0, %tt, {G}, %rg;")             # flag of this (row group, token tile): cnt + 4 * (1 + tt*4 + rg)
        e("add.u32 %t0, %t0, 1;")
        e("mul.wide.u32 %afl, %t0, 4;")
        e("add.u64 %afl, %afl, %gcnt;")
        e("@%pk0 bra S0_STORE;")
        # splits >= 1: wait until split 0 of this launch has stored its partial, then add
        e("setp.ne.u32 %p0, %tx, 0;")
        e("@%p0 bra S_WAITED;")
        e(f"div.u32 %ep, %v0, {c.grid};")
        e("add.u32 %ep, %ep, 1;")
        lab("S_SPIN")
        e("ld.acquire.gpu.global.u32 %fv, [%afl];")
        e("sub.u32 %fv, %fv, %ep;")
        e("setp.lt.s32 %p1, %fv, 0;")
        e("@%p1 nanosleep.u32 32;")
        e("@%p1 bra S_SPIN;")
        lab("S_WAITED")
        e("bar.sync 1, 128;")
        adds("red.relaxed.gpu.global.add.v4.f32")
        e("ret;")
        lab("S0_STORE")
        adds("st.global.v4.f32")
        e("bar.sync 1, 128;")
        e("setp.ne.u32 %p0, %tx, 0;")
        e("@%p0 bra S0_END;")
        e(f"div.u32 %ep, %v0, {c.grid};")
        e("add.u32 %ep, %ep, 1;")
        e("fence.acq_rel.gpu;")
        e("st.release.gpu.global.u32 [%afl], %ep;")
        lab("S0_END")
        e("ret;")
    else:
        e(f"LZ: mbarrier.try_wait.parity.shared::cta.b64 %p0, [%sb+{c.ZBAR}], 0;")
        e("@!%p0 bra LZ;")
        adds("red.relaxed.gpu.global.add.v4.f32")
        e("ret;")

    head = [".version 8.1", ".target sm_90a", ".address_size 64", "",
            ".extern .shared .align 1024 .b8 smem[];", "",
            f".visible .entry {c.name}(",
            "\t.param .u64 p_out, .param .u64 p_cnt, .param .u32 p_m, .param .u64 p_wp,",
            "\t.param .align 64 .b8 p_xmap[128]", ")", f".maxntid {c.THREADS}, 1, 1", "{"]
    decl = [f"\t.reg {ty} {nm};" for nm, ty in regs.items()]
    return "\n".join(head + decl + L + ["}", ""])


def _ro_pack(w):
    """FP32 router W [256, 8192] -> hi + lo BF16 (the split SGLang uses above 8 tokens), packed per (row group rg,
    k-block kb) as contiguous 16 KB chunks [hi 64 x 64 | lo 64 x 64] in the TMA 128B-swizzle order (row r, 16-byte
    chunk c -> chunk c ^ (r & 7)), rg-major. The same BF16 values; only their order changes."""
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    t = torch.stack([hi, lo], 0).view(2, 4, 64, _RO_NKB, 64).permute(1, 3, 0, 2, 4).contiguous()   # rg kb part r k
    t = t.view(4, _RO_NKB, 2, 64, 8, 8)                                                              # k = 8 chunk + e
    rr = torch.arange(64, device=w.device).view(64, 1)
    ch = torch.arange(8, device=w.device).view(1, 8)
    idx = (ch ^ (rr % 8)).view(1, 1, 1, 64, 8, 1).expand(4, _RO_NKB, 2, 64, 8, 8)
    out = torch.empty_like(t)
    out.scatter_(4, idx, t)
    return out.view(-1).contiguous()


def _ro_prepare(weights, state):
    """Compile and load the router kernels, pack W. Any failure leaves the route out."""
    state["ro"] = {}
    if not (USE_RO and state.get("sm90") and "router" in weights):
        return
    try:
        ext = _get_ext()
        d = ext.drv
        w = weights["router"]
        if tuple(w.shape) != (256, 8192):
            return
        wp = _ro_pack(w)
        for bucket, kw in RO_ROUTES.items():
            c = _RoCfg(**kw)
            if ext.nsm < c.grid:   # the in-kernel barrier / flag waits need every CTA resident
                raise RuntimeError(f"{c.grid} CTAs need {c.grid} SMs, have {ext.nsm}")
            ptx = _ro_gen(c)
            info0 = PTX_JIT.get("info_log")
            try:
                image, _how = _toolkit_cubin(ptx) if _USE_PTXC else (None, "")
            except Exception:   # noqa: BLE001 - no toolkit compiler: the driver JIT compiles the PTX
                image = None
            if info0 is not None:
                PTX_JIT["info_log"] = info0
            if image is None:
                image = ptx.encode() + b"\0"
            mod, f = ctypes.c_void_p(), ctypes.c_void_p()
            d.check(d.cuModuleLoadData(ctypes.byref(mod), image), f"cuModuleLoadData {c.name}")
            d.check(d.cuModuleGetFunction(ctypes.byref(f), mod, c.name.encode()), f"cuModuleGetFunction {c.name}")
            d.check(d.cuFuncSetAttribute(f, _CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, c.SMEM), "ro smem")
            cnt = torch.zeros(64, dtype=torch.int32, device=w.device)   # per-config counters (monotonic, no reset)
            state["ro"][bucket] = (c, f, mod, cnt)
        state["ro_wp"] = wp
    except Exception as e:   # noqa: BLE001
        state["ro"] = {}
        print(f"[okc] ro: {type(e).__name__}: {str(e)[:200]} -> route off", file=sys.stderr)


def _run_ro(x, layer, m, n, k, state):
    c, f, _, cnt = state["ro"][_ro_bucket(m)]
    out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
    ext = _get_ext()
    xmap = _map_2d(ext.drv, x.data_ptr(), m, k, c.BT)
    args = [ctypes.c_uint64(out.data_ptr()), ctypes.c_uint64(cnt.data_ptr()), ctypes.c_uint32(m),
            ctypes.c_uint64(state["ro_wp"].data_ptr()), xmap]
    ext._launch(f, c.grid, c.THREADS, c.SMEM, args)
    return out


# -------------------------------------------------------------------- fork J: escape-balanced pooler sk2 (route 'sk2b')
# The public sk2 kernel's CTA tail follows the CTA's escape count (the escape warps gate ring refills). v2 balances only
# qkv_gate (SK2_BALANCE_LAYERS). This offers the pooler's sk2 configs a second, escape-balanced stream (rows sorted by
# escape count and snake-dealt to row blocks, sk2_balance_perm, and the row map appended to the escape table, exactly
# as SK2_BALANCE does for qkv_gate) as an extra autotune candidate. The same sk2 kernels run it; nothing in the 'sk2'
# route changes. Fork J measured pooler m = 8 / 16 / 32: -0.22 / -0.08 / -0.27 us (evidence/proj-ptx-20261028,
# section "sk2 overhead").
USE_SK2B = True
SK2B_LAYERS = ("pooler",)


def _sk2b_prepare(weights, state):
    state["sk2b"] = {}
    if not (USE_SK2B and SK2_BALANCE and state.get("sk2")):
        return
    try:
        bal, shared = {}, {}
        for ci, cfg in enumerate(SK2_CONFIGS):
            name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
            if layer not in SK2B_LAYERS or layer in SK2_BALANCE_LAYERS or CL != 1 or name not in state["sk2"]:
                continue
            w = weights[layer]
            pkey = (layer, n_rows, R)
            if pkey not in bal:
                pr = sk2_balance_perm(w, n_rows, R)
                bal[pkey] = (pr, sk2_compress(w[:n_rows][pr].contiguous()))
            perm, comp = bal[pkey]
            if comp is None:
                continue
            lkey = (layer, n_rows, R, NT, NWR, WSK, UPW)
            if lkey not in shared:
                tab, pmax = sk2_table(comp, n_rows, R)
                tab, pmax = sk2_table_add_perm(tab, pmax, perm, R)
                shared[lkey] = (sk2_stream(comp["packed"], n_rows, R, NT, NWR, WSK, UPW), tab, pmax)
            stream, tab, pmax = shared[lkey]
            state["sk2b"][name] = (ci, stream, tab, pmax, comp["base4"], n_rows)
    except Exception as e:   # noqa: BLE001 - optional route: any failure leaves the public routes alone
        state["sk2b"] = {}
        print(f"[okc] sk2b: {type(e).__name__}: {str(e)[:200]} -> route off", file=sys.stderr)


def _run_sk2b(x, layer, m, n, k, state):
    ci, stream, tab, pmax, b4, n_rows = state["sk2b"][_sk2_name(layer, m)]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _get_ext().sk2(stream, x, out, tab, pmax, b4, m, n, k, ci, _sk2_tokr(m), 0, state["dummy"])
    return out


# ======================================================================================================================
# fork J (booth-algo, 2026-10-28): the j12 route, from evidence/proj-ptx-20261028/ptx_combo_v1.py
# ======================================================================================================================
# ---- j12 c12 ----
KW = 64


def bf16_bits(w):
    return w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF


def choose_bh(bits):
    """Window of 8 exponent pairs (16 exponents) with the most weights."""
    e71 = (bits >> 8) & 0x7F
    h = torch.bincount(e71.flatten(), minlength=128)
    win = torch.stack([h[b:b + 8].sum() for b in range(0, 121)])
    return int(win.argmax())


def encode(bits, bh):
    """bits: int32 [N, K] BF16 patterns -> (low u8, nib u8, esc mask bool, w_dec f32)."""
    s = (bits >> 15) & 1
    e71 = (bits >> 8) & 0x7F
    c = e71 - bh
    ok = (c >= 0) & (c <= 7)
    low = torch.where(ok, bits & 0xFF, torch.zeros_like(bits))
    nib = torch.where(ok, (s << 3) | c.clamp(0, 7), torch.zeros_like(bits))
    hi = ((nib >> 3) << 7) | (bh + (nib & 7))
    dec = ((hi << 8) | low).to(torch.int32)
    w_dec = (dec << 16).view(torch.float32)
    return low.to(torch.uint8), nib.to(torch.uint8), ~ok, w_dec


F_ROW = [0, 0, 8, 8, 0, 0, 8, 8]


F_COL = [0, 1, 0, 1, 8, 9, 8, 9]


def tile_rows(kind, p):
    return 16 if kind == "F" else p


def tile_bytes(kind, p):
    if kind == "F":
        return 1536
    if kind == "RT":
        return 3 * 64 * p
    return 96 * p


def _lane_positions(kind, p):
    """(plane, row-in-tile, col-in-warp-block) index tensors [lanes, weights]."""
    lane = torch.arange(32 if kind == "F" else 4 * p)
    g, q = lane >> 2, lane & 3
    if kind == "H":
        s = torch.arange(4).view(1, 4, 1)
        jj = torch.tensor([0, 1, 8, 9]).view(1, 1, 4)
        cols = (16 * s + 2 * q.view(-1, 1, 1) + jj).reshape(len(lane), 16)
        rows = g.view(-1, 1).expand(len(lane), 16)
        planes = torch.zeros_like(rows)
        return planes, rows, cols
    s = torch.arange(4).view(1, 4, 1)
    roff = torch.tensor(F_ROW).view(1, 1, 8)
    coff = torch.tensor(F_COL).view(1, 1, 8)
    cols = (16 * s + 2 * q.view(-1, 1, 1) + coff).reshape(len(lane), 32)
    if kind == "F":
        rows = (g.view(-1, 1, 1) + roff).expand(len(lane), 4, 8).reshape(len(lane), 32)
        planes = torch.zeros_like(rows)
    else:   # RT: low half = hi plane row g, high half = lo plane row g
        rows = g.view(-1, 1, 1).expand(len(lane), 4, 8).reshape(len(lane), 32)
        planes = (roff >= 8).long().expand(len(lane), 4, 8).reshape(len(lane), 32)
    return planes, rows, cols


def pack2(planes_low, planes_nib, tiles, NW, nrows):
    """planes_*: list of u8 [N, K] (one plane, or [hi, lo] for the router). Returns u8 [ncta, S, NW*WSTW]."""
    N, K = planes_low[0].shape
    R = sum(tile_rows(k, p) for k, p in tiles)
    assert nrows % R == 0
    ncta = nrows // R
    KS = NW * KW
    S = K // KS
    dev = planes_low[0].device
    lowf = torch.stack(planes_low).flatten()
    nibf = torch.stack(planes_nib).flatten()
    blocks = []
    r0 = 0
    cta = torch.arange(ncta, device=dev).view(ncta, 1, 1, 1, 1)
    t = torch.arange(S, device=dev).view(1, S, 1, 1, 1)
    w = torch.arange(NW, device=dev).view(1, 1, NW, 1, 1)
    for kind, p in tiles:
        pl, rr, cc = (v.to(dev) for v in _lane_positions(kind, p))
        nl, nwt = rr.shape
        rows = cta * R + r0 + rr.view(1, 1, 1, nl, nwt)
        cols = t * KS + w * KW + cc.view(1, 1, 1, nl, nwt)
        idx = pl.view(1, 1, 1, nl, nwt) * (N * K) + rows * K + cols          # [ncta, S, NW, nl, nwt]
        lw = lowf[idx].to(torch.int32)
        nw_ = nibf[idx].to(torch.int32)
        if kind == "H":
            nb = nw_.view(*nw_.shape[:-1], 2, 8)
            cbytes = (nb[..., 0:4] | (nb[..., 4:8] << 4)).reshape(*nw_.shape[:-1], 8)
            blk = torch.cat([lw.reshape(ncta, S, NW, nl * 16), cbytes.reshape(ncta, S, NW, nl * 8)], dim=-1)
        else:
            nb = nw_.view(*nw_.shape[:-1], 4, 8)
            cbytes = (nb[..., 0:4] | (nb[..., 4:8] << 4)).reshape(*nw_.shape[:-1], 16)
            blk = torch.cat([lw[..., 0:16].reshape(ncta, S, NW, nl * 16), lw[..., 16:32].reshape(ncta, S, NW, nl * 16),
                             cbytes.reshape(ncta, S, NW, nl * 16)], dim=-1)
        blocks.append(blk)
        r0 += tile_rows(kind, p)
    out = torch.cat(blocks, dim=-1)                                     # [ncta, S, NW, WSTW]
    return out.to(torch.uint8).reshape(ncta, S, -1).contiguous()


def prep_plane(w_bf16):
    bits = bf16_bits(w_bf16)
    bh = choose_bh(bits)
    low, nib, esc, wdec = encode(bits, bh)
    rr, cc = esc.nonzero(as_tuple=True)
    delta = w_bf16[rr, cc].float() - wdec[rr, cc]
    return bh, low, nib, (rr, cc, delta)


def stream_escapes(planes_esc, planes_w, tiles, NW, nrows, K):
    """Escape entries per (cta, stage, warp), appended to each warp's stage block.
    entry u32 = j | half<<3 | g<<4 | kc<<7 | plane<<13 | w_true_bf16<<16 ; sentinel 0xFFFFFFFF.
    Returns (u8 [ncta, S, NW, 4*EPS], EPS)."""
    R = sum(tile_rows(k, p) for k, p in tiles)
    ncta = nrows // R
    KS = NW * KW
    S = K // KS
    # local row -> (tile j, half, g) for each plane
    jl, hl, gl = [], [], []
    base = 0
    lut = {0: [None] * R, 1: [None] * R}
    for j, (kind, p) in enumerate(tiles):
        for i in range(tile_rows(kind, p)):
            if kind == "F":
                lut[0][base + i] = (j, i // 8, i % 8)
                lut[1][base + i] = (j, i // 8, i % 8)
            elif kind == "H":
                lut[0][base + i] = (j, 0, i)
            else:   # RT: plane 0 (hi) -> half 0, plane 1 (lo) -> half 1
                lut[0][base + i] = (j, 0, i)
                lut[1][base + i] = (j, 1, i)
        base += tile_rows(kind, p)
    entries = {}
    for plane, ((rr, cc, _), w) in enumerate(zip(planes_esc, planes_w)):
        keep = rr < nrows
        rr, cc = rr[keep], cc[keep]
        wts = bf16_bits(w)[rr, cc].tolist()
        rr, cc = rr.tolist(), cc.tolist()
        for r_, c_, wt in zip(rr, cc, wts):
            cta, lr = divmod(r_, R)
            j, half, g = lut[plane][lr]
            t, kin = divmod(c_, KS)
            wv, kc = divmod(kin, KW)
            e = j | half << 3 | g << 4 | kc << 7 | plane << 13 | wt << 16
            entries.setdefault((cta, t, wv), []).append(e)
    mx = max((len(v) for v in entries.values()), default=0)
    EPS = max(4, (mx + 3) // 4 * 4)
    arr = torch.full((ncta, S, NW, EPS), -1, dtype=torch.int64)
    for (cta, t, wv), lst in entries.items():
        for i, e in enumerate(lst):
            arr[cta, t, wv, i] = e
    arr = arr.to(torch.int64) & 0xFFFFFFFF
    arr = arr.to(torch.int32) if False else torch.where(arr >= 2**31, arr - 2**32, arr).to(torch.int32)
    return arr.contiguous().view(torch.uint8).reshape(ncta, S, NW, 4 * EPS), EPS, mx


def pack3(planes_low, planes_nib, planes_esc, planes_w, tiles, NW, nrows):
    """pack2 + per-warp in-stream escape block. Returns (u8 [ncta, S, NW*WSTW], EPS, max entries)."""
    data = pack2(planes_low, planes_nib, tiles, NW, nrows)      # [ncta, S, NW*WT]
    ncta, S, _ = data.shape
    esc, EPS, mx = stream_escapes(planes_esc, planes_w, tiles, NW, nrows, planes_low[0].shape[1])
    d = data.view(ncta, S, NW, -1)
    out = torch.cat([d, esc.to(d.device)], dim=-1)
    return out.reshape(ncta, S, -1).contiguous(), EPS, mx


# ---- j12 g15 ----
@dataclass(frozen=True)
class JCfg:
    TILES: tuple    # ((kind, p), ...)
    NW: int         # k-blocks per stage (one 64-column block each)
    NS: int         # ring slots
    NT: int         # n8 token tiles (m <= 8*NT)
    K: int
    N: int          # output width (y row pitch)
    EPS: int        # in-stream escape entries per (stage, k-block), multiple of 4
    ROT: int = 0
    OUT: str = "bf16"
    CL: int = 1     # cluster size: CTAs splitting K (partials summed into the leader through DSMEM)
    WT: int = 1     # warps per k-block (each takes NTL/WT of the tiles); consumer warps = NW*WT
    MB: int = 0     # x box rows (0: MP); tokens >= MB read a zero chunk (m = 1: MB = 1)
    X3: int = 1     # 1: x by ONE 3-D TMA box per stage ([64 k] x [MB tokens] x [NW blocks]); 0: NW 2-D boxes
    XO: int = 0     # 1: x loaded once per CTA (one 1-D bulk copy per token row, unswizzled, row pitch XP); NT = 1
    FMA: int = 0    # m = 1 only: FP32 FFMA dot products instead of mma.sync (keeps the SM clock at full boost)
    EA: int = 0     # empty-slot release: 0 every consumer thread (proxy fence + arrive); 1 per warp (warp sync, lane 0
                    # proxy fence + arrive); 2 per warp without the proxy fence (timing experiments only)
    STA: int = 0    # CL > 1: partials go to the leader by st.async + its mbarrier (no closing cluster barrier)
    TS: int = 0     # 1: %globaltimer stamps per CTA to p_dbg
    DBG: int = 0    # 2: no LDS/compute, 3: + no x copies, 4: + no W copies; 5: skip escape processing

    @property
    def R(self): return sum(tile_rows(k, p) for k, p in self.TILES)
    @property
    def NTL(self): return len(self.TILES)
    @property
    def NC(self): return self.NW * self.WT
    @property
    def KS(self): return self.NW * KW
    @property
    def S(self): return self.K // self.KS
    @property
    def SZ(self): return self.S // self.CL
    @property
    def TBY(self): return sum(tile_bytes(k, p) for k, p in self.TILES)
    @property
    def WSTW(self): return self.TBY + 4 * self.EPS
    @property
    def WST(self): return self.NW * self.WSTW
    @property
    def MP(self): return 8 * self.NT
    @property
    def MBX(self): return self.MB or self.MP
    @property
    def XBOX(self): return (self.MBX * 128 + 1023) // 1024 * 1024 if self.MBX >= 8 else self.MBX * 128
    @property
    def XST(self): return 0 if self.XO else self.NW * self.XBOX
    @property
    def KC(self): return self.K // self.CL
    @property
    def XP(self): return self.KC * 2 + 16
    @property
    def XREG(self): return (self.RING + max(self.NS * self.SLOT, self.RED) + 127) // 128 * 128
    @property
    def SLOT(self): return (self.XST + self.WST + 1023) // 1024 * 1024
    @property
    def FULL(self): return 0
    @property
    def EMPTY(self): return 8 * self.NS
    @property
    def ZERO(self): return 512
    @property
    def RING(self): return 1024
    @property
    def RED(self): return self.NW * self.NTL * self.NT * 512
    @property
    def RECV(self):
        return self.XREG + self.MBX * self.XP if self.XO else self.RING + max(self.NS * self.SLOT, self.RED)
    @property
    def SMEM(self): return self.RECV + (self.CL * self.R * self.MP * 4 if self.CL > 1 else 0) + 1024
    @property
    def THREADS(self): return 32 * (self.NC + 1)
    @property
    def name(self):
        t = "".join(f"{k}{p}" for k, p in self.TILES)
        return (f"s12_{t}_W{self.NW}x{self.WT}_S{self.NS}_N{self.NT}_K{self.K}_{self.OUT}_R{self.ROT}_E{self.EPS}"
                f"_C{self.CL}{'A' if self.STA else ''}_E{self.EA}{'_F' if self.FMA else ''}_B{self.MB}_X{self.X3}{'O' if self.XO else ''}_D{self.DBG}_T{self.TS}")


def j_gen(c: JCfg) -> str:
    assert c.K % c.KS == 0 and c.NC % 4 == 0 and c.EPS % 4 == 0 and 16 * c.NS <= 512 and c.S % c.CL == 0
    assert c.NTL % c.WT == 0
    assert not c.XO or c.NT == 1
    assert not c.FMA or (c.NT == 1 and c.MBX == 1 and not c.XO)
    L, regs = [], {}

    def r(ty, *names):
        for n in names:
            regs[n] = ty

    def e(s):
        L.append("\t" + s)

    def lab(s):
        L.append(s + ":")

    NW, NS, NT, K, N, MP, NC = c.NW, c.NS, c.NT, c.K, c.N, c.MP, c.NC
    XFULL = 528
    RBAR = 536
    TPW = c.NTL // c.WT

    def stamp(slot, pred=None):
        if not c.TS:
            return
        r(".b64", "%tsv", "%tsa")
        r(".b32", "%tsi")
        e("mov.u64 %tsv, %clock64;" if c.TS == 2 else "mov.u64 %tsv, %globaltimer;")
        e("mov.u32 %tsi, %ctaid.x;")
        e("mad.wide.u32 %tsa, %tsi, 64, %gdbg;")
        e(f"{'@' + pred + ' ' if pred else ''}st.global.u64 [%tsa+{8 * slot}], %tsv;")
        if c.TS == 3 and slot in (0, 4):     # also clock64 at start (slot 5) and end (slot 6)
            e("mov.u64 %tsv, %clock64;")
            e(f"{'@' + pred + ' ' if pred else ''}st.global.u64 [%tsa+{8 * (5 if slot == 0 else 6)}], %tsv;")

    # ---------------- prologue ----------------
    r(".b32", "%tx", "%warp", "%lane", "%cta", "%sb", "%m", "%bhc", "%rot", "%sraw", "%crank", "%zz")
    r(".b64", "%gw", "%gy", "%gtm", "%gdbg", "%gx")
    r(".pred", "%pp")
    e("mov.u32 %tx, %tid.x;")
    e("shr.u32 %warp, %tx, 5;")
    e("and.b32 %lane, %tx, 31;")
    if c.CL > 1:
        e("mov.u32 %cta, %clusterid.x;")
        e("mov.u32 %crank, %cluster_ctarank;")
    else:
        e("mov.u32 %cta, %ctaid.x;")
        e("mov.u32 %crank, 0;")
    e("mov.u32 %sraw, smem;")
    e("add.u32 %sb, %sraw, 1023;")
    e("and.b32 %sb, %sb, -1024;")
    for g, pn in (("gw", "p_w"), ("gy", "p_y")):
        e(f"ld.param.u64 %{g}, [{pn}];")
        e(f"cvta.to.global.u64 %{g}, %{g};")
    e("ld.param.u64 %gdbg, [p_dbg];")
    e("ld.param.u64 %gx, [p_x];")
    e("cvta.to.global.u64 %gx, %gx;")
    e("ld.param.u32 %m, [p_m];")
    e("ld.param.u32 %bhc, [p_bhc];")
    e("mov.b64 %gtm, p_xmap;")
    e("cvta.param.u64 %gtm, %gtm;")
    e(f"mul.lo.u32 %rot, %cta, {c.ROT};")
    e(f"rem.u32 %rot, %rot, {c.SZ};")
    if c.TS:
        r(".pred", "%pt0")
        e("setp.eq.u32 %pt0, %tx, 0;")
        stamp(0, "%pt0")
    e("setp.ne.u32 %pp, %tx, 0;")
    e("@%pp bra INIT_DONE;")
    for s in range(NS):
        e(f"mbarrier.init.shared::cta.b64 [%sb+{c.FULL + 8 * s}], 1;")
        e(f"mbarrier.init.shared::cta.b64 [%sb+{c.EMPTY + 8 * s}], {NC if c.EA else NC * 32};")
    if c.XO:
        e(f"mbarrier.init.shared::cta.b64 [%sb+{XFULL}], 1;")
    if c.STA and c.CL > 1:
        e(f"mbarrier.init.shared::cta.b64 [%sb+{RBAR}], 1;")
    e("mov.u32 %zz, 0;")
    e(f"st.shared.v4.u32 [%sb+{c.ZERO}], {{%zz, %zz, %zz, %zz}};")
    e("fence.mbarrier_init.release.cluster;")
    e("fence.proxy.async.shared::cta;")
    lab("INIT_DONE")
    e("bar.sync 0;")
    if c.CL > 1:
        e("barrier.cluster.arrive.relaxed.aligned;")
    e("setp.ne.u32 %pp, %warp, 0;")
    e("@%pp bra CONSUMER;")

    # ---------------- producer (warp 0) ----------------
    r(".b32", "%pt", "%pslot", "%pph", "%ptt", "%pbytes", "%pfull", "%pdst", "%psz", "%pslotb", "%pc0", "%pc1")
    r(".b64", "%psrc")
    r(".pred", "%pw0", "%plx", "%pwait", "%pwrap", "%plast")
    e("setp.eq.u32 %pw0, %lane, 0;")
    e(f"setp.lt.u32 %plx, %lane, {NW};")
    e("@%pw0 prefetch.tensormap [%gtm];")
    wb = 0 if c.DBG == 4 else c.WST
    xb = 0 if c.DBG == 3 else c.XST
    if c.XO:
        xb = 0
        r(".b32", "%pxb", "%pxd")
        r(".b64", "%pxs")
        r(".pred", "%pxl")
        e(f"mul.lo.u32 %pxb, %m, {2 * c.KC};")
        e(f"@%pw0 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%sb+{XFULL}], %pxb;")
        e("bar.warp.sync -1;")
        e("setp.lt.u32 %pxl, %lane, %m;")
        e(f"mad.lo.u32 %pxd, %lane, {c.XP}, %sb;")
        e(f"add.u32 %pxd, %pxd, {c.XREG};")
        e(f"mul.wide.u32 %pxs, %lane, {2 * K};")
        e("add.u64 %pxs, %gx, %pxs;")
        r(".b64", "%pxk")
        e(f"mul.wide.u32 %pxk, %crank, {2 * c.KC};")
        e("add.u64 %pxs, %pxs, %pxk;")
        e(f"@%pxl cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%pxd], [%pxs], {2 * c.KC}, [%sb+{XFULL}];")
    e(f"mov.u32 %pbytes, {wb + xb};")
    e("mov.u32 %pt, 0;")
    e("mov.u32 %pslot, 0;")
    e("mov.u32 %pph, 1;")
    lab("P_LOOP")
    e("mad.lo.u32 %pfull, %pslot, 8, %sb;")
    lab("P_WAIT")
    e(f"mbarrier.try_wait.parity.shared::cta.b64 %pwait, [%pfull+{c.EMPTY}], %pph;")
    e("@!%pwait bra P_WAIT;")
    e("@%pw0 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%pfull], %pbytes;")
    e("bar.warp.sync -1;")
    e("add.u32 %ptt, %pt, %rot;")
    e(f"setp.ge.u32 %pwrap, %ptt, {c.SZ};")
    e(f"@%pwrap sub.u32 %ptt, %ptt, {c.SZ};")
    e(f"mad.lo.u32 %ptt, %crank, {c.SZ}, %ptt;")
    e(f"mad.lo.u32 %pslotb, %pslot, {c.SLOT}, %sb;")
    e(f"add.u32 %pslotb, %pslotb, {c.RING};")
    e(f"mad.lo.u32 %psz, %cta, {c.S}, %ptt;")
    e("cvt.u64.u32 %psrc, %psz;")
    e(f"mul.lo.u64 %psrc, %psrc, {c.WST};")
    e("add.u64 %psrc, %gw, %psrc;")
    e(f"add.u32 %pdst, %pslotb, {c.XST};")
    if c.DBG != 4:
        e(f"@%pw0 cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%pdst], [%psrc], {c.WST}, [%pfull];")
    if c.XO:
        pass
    elif c.DBG != 3 and c.X3:
        r(".b32", "%pc2")
        e("mov.u32 %pc0, 0;")
        e("mov.u32 %pc1, 0;")
        e(f"mul.lo.u32 %pc2, %ptt, {NW};")
        e("@%pw0 cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
          "[%pslotb], [%gtm, {%pc0, %pc1, %pc2}], [%pfull];")
    elif c.DBG != 3:
        e(f"mad.lo.u32 %pdst, %lane, {c.XBOX}, %pslotb;")
        e(f"mul.lo.u32 %pc0, %ptt, {c.KS};")
        e(f"mad.lo.u32 %pc0, %lane, {KW}, %pc0;")
        e("mov.u32 %pc1, 0;")
        e("@%plx cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
          "[%pdst], [%gtm, {%pc0, %pc1}], [%pfull];")
    e("add.u32 %pt, %pt, 1;")
    e("add.u32 %pslot, %pslot, 1;")
    e(f"setp.eq.u32 %pwrap, %pslot, {NS};")
    e("@%pwrap mov.u32 %pslot, 0;")
    e("@%pwrap xor.b32 %pph, %pph, 1;")
    e(f"setp.lt.u32 %plast, %pt, {c.SZ};")
    e("@%plast bra P_LOOP;")
    if c.CL > 1:
        e("bra.uni CL_EPI;")
    else:
        e("exit;")

    # ---------------- consumers: shared setup ----------------
    lab("CONSUMER")
    r(".b32", "%w", "%wall", "%wt", "%ct", "%cslot", "%cph", "%cfull", "%cbase", "%cwl", "%cwl8", "%q", "%tok",
      "%xcol0", "%xcol1", "%h0", "%h1", "%t0", "%t1", "%a0", "%a1", "%a2", "%a3", "%xa", "%rr7", "%cwb", "%cwb8",
      "%g", "%tq", "%xbox", "%eo0", "%skey", "%wmb", "%zaddr")
    r(".pred", "%pcw", "%pcwrap", "%pclast")
    r(".f32", "%wd0", "%wd1")
    for i in range(12):
        r(".b32", f"%v{i}")
    for nt in range(NT):
        r(".b32", f"%xro{nt}")
        for st in range(4):
            r(".b32", f"%b{nt}_{st}_0", f"%b{nt}_{st}_1")
    plist = sorted({p for k, p in c.TILES if k != "F"})
    for p in plist:
        r(".pred", f"%pl{p}")
    e("sub.u32 %wall, %warp, 1;")
    e(f"div.u32 %w, %wall, {c.WT};")
    e(f"rem.u32 %wt, %wall, {c.WT};")
    for p in plist:
        e(f"setp.lt.u32 %pl{p}, %lane, {4 * p};")
    e("shr.u32 %g, %lane, 2;")
    e("and.b32 %tq, %lane, 3;")
    e("and.b32 %t0, %bhc, 255;")
    e("shl.b32 %t0, %t0, 24;")
    e("mov.b32 %wd0, %t0;")
    e("shr.u32 %t0, %bhc, 16;")
    e("and.b32 %t0, %t0, 255;")
    e("shl.b32 %t0, %t0, 24;")
    e("mov.b32 %wd1, %t0;")
    e("shr.u32 %q, %lane, 3;")
    e("and.b32 %t0, %q, 1;")
    e("shr.u32 %t1, %q, 1;")
    e("and.b32 %rr7, %lane, 7;")
    e(f"mul.lo.u32 %wmb, %w, {c.MBX};")
    e("add.u32 %skey, %wmb, %rr7;")
    e("and.b32 %skey, %skey, 7;")
    if c.XO:
        r(".b32", "%xso", "%xeb")
        r(".pred", "%pzx0", "%pxw")
        e(f"mul.lo.u32 %xro0, %rr7, {c.XP};")
        e("setp.ge.u32 %pzx0, %rr7, %m;")
        for h in range(2):   # per-lane x address (without the stage offset), unswizzled rows of pitch XP
            e(f"mad.lo.u32 %xcol{h}, %t1, 2, {4 * h};")
            e(f"add.u32 %xcol{h}, %xcol{h}, %t0;")
            e(f"shl.b32 %xcol{h}, %xcol{h}, 4;")
            e(f"mad.lo.u32 %xcol{h}, %w, 128, %xcol{h};")
            e(f"add.u32 %xcol{h}, %xcol{h}, %xro0;")
            e(f"add.u32 %xcol{h}, %xcol{h}, {c.XREG};")
            e(f"add.u32 %xcol{h}, %xcol{h}, %sb;")
        e(f"mul.lo.u32 %xso, %rot, {NW * 128};")
        e(f"mul.lo.u32 %xeb, %tq, {2 * c.XP};")
        e(f"mad.lo.u32 %xeb, %w, 128, %xeb;")
        e(f"add.u32 %xeb, %xeb, {c.XREG};")
        e("add.u32 %xeb, %xeb, %sb;")
    for h in range(2 if not c.XO else 0):
        e(f"mad.lo.u32 %xcol{h}, %t1, 2, {4 * h};")
        e(f"add.u32 %xcol{h}, %xcol{h}, %t0;")
        e(f"xor.b32 %xcol{h}, %xcol{h}, %skey;")
        e(f"shl.b32 %xcol{h}, %xcol{h}, 4;")
        e(f"mad.lo.u32 %xcol{h}, %w, {c.XBOX}, %xcol{h};")
    for nt in range(NT if not c.XO else 0):
        e(f"add.u32 %tok, %rr7, {8 * nt};")
        e(f"mul.lo.u32 %xro{nt}, %tok, 128;")
        if c.MBX < 8 * (nt + 1):
            r(".pred", f"%pzx{nt}")
            e(f"setp.ge.u32 %pzx{nt}, %tok, {c.MBX};")
    e(f"add.u32 %zaddr, %sb, {c.ZERO};")
    e(f"mul.lo.u32 %xbox, %w, {c.XBOX};")
    e("shl.b32 %t0, %tq, 8;")
    e("add.u32 %xbox, %xbox, %t0;")
    e(f"mul.lo.u32 %cwl, %w, {c.WSTW};")
    e("mad.lo.u32 %cwl8, %lane, 8, %cwl;")
    e("add.u32 %eo0, %cwl, " + str(c.XST + c.TBY) + ";")
    e("mad.lo.u32 %cwl, %lane, 16, %cwl;")
    if c.FMA:
        for cc in range(8):
            r(".b32", f"%xf{cc}")
            e("and.b32 %t1, %w, 7;")
            e(f"xor.b32 %t1, %t1, {cc};")
            e("shl.b32 %t1, %t1, 4;")
            e(f"mad.lo.u32 %t1, %w, {c.XBOX}, %t1;")
            e(f"mad.lo.u32 %xf{cc}, %tq, 4, %t1;")
    if c.XO:
        lab("XO_WAIT")
        e(f"mbarrier.try_wait.parity.shared::cta.b64 %pcw, [%sb+{XFULL}], 0;")
        e("@!%pcw bra XO_WAIT;")
    if c.WT > 1:
        for gidx in range(1, c.WT):
            e(f"setp.eq.u32 %pp, %wt, {gidx};")
            e(f"@%pp bra GROUP{gidx};")

    def hb(dst, nn, high):
        if high:
            e(f"shr.u32 %t0, {nn}, 4;")
            e("and.b32 %t0, %t0, 0x07070707;")
            e(f"and.b32 %t1, {nn}, 0x80808080;")
        else:
            e(f"and.b32 %t0, {nn}, 0x07070707;")
            e(f"shl.b32 %t1, {nn}, 4;")
            e("and.b32 %t1, %t1, 0x80808080;")
        e("or.b32 %t0, %t0, %t1;")
        e(f"add.u32 {dst}, %t0, %bhc;")

    def mma(j, s):
        if c.FMA:
            kind = c.TILES[j][0]
            xa0, xa1, xb0, xb1 = (f"%xk{4 * s + i}" for i in range(4))
            pairs = [("%a0", 0, xa0, xa1), ("%a2", 0, xb0, xb1)]
            if kind != "H":
                pairs += [("%a1", 2, xa0, xa1), ("%a3", 2, xb0, xb1)]
            for a_, q, xlo, xhi in pairs:
                e(f"shl.b32 %fw0, {a_}, 16;")
                e(f"and.b32 %fw1, {a_}, 0xffff0000;")
                e(f"fma.rn.f32 %acc{j}_0_{q}, %fw0, {xlo}, %acc{j}_0_{q};")
                e(f"fma.rn.f32 %acc{j}_0_{q}, %fw1, {xhi}, %acc{j}_0_{q};")
            return
        if c.DBG == 6:   # timing experiment: decode kept alive by an xor chain, no tensor-core instruction
            r(".b32", "%dmy")
            for a_ in ("%a0", "%a1", "%a2", "%a3"):
                e(f"xor.b32 %dmy, %dmy, {a_};")
            return
        for nt in range(NT):
            acc = ", ".join(f"%acc{j}_{nt}_{q}" for q in range(4))
            e(f"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{{acc}}}, {{%a0, %a1, %a2, %a3}}, "
              f"{{%b{nt}_{s}_0, %b{nt}_{s}_1}}, {{{acc}}};")

    offs, o = [], c.XST
    for kind, p in c.TILES:
        offs.append(o)
        o += tile_bytes(kind, p)
    TNT = c.NTL * NT

    # ---------------- consumers: one main loop per tile group ----------------
    for gidx in range(c.WT):
        sfx = f"_{gidx}"
        mine = list(range(gidx * TPW, (gidx + 1) * TPW))
        if gidx:
            lab(f"GROUP{gidx}")
        for j in mine:
            for nt in range(NT):
                for q in range(4):
                    r(".f32", f"%acc{j}_{nt}_{q}")
                    e(f"mov.f32 %acc{j}_{nt}_{q}, 0f00000000;")
        if c.DBG == 6:
            r(".b32", "%dmy")
            e("mov.u32 %dmy, 0;")
        e("mov.u32 %ct, 0;")
        e("mov.u32 %cslot, 0;")
        e("mov.u32 %cph, 0;")
        lab("C_LOOP" + sfx)
        e("mad.lo.u32 %cfull, %cslot, 8, %sb;")
        if c.TS and gidx == 0:
            r(".pred", "%pt1")
            e("setp.eq.u32 %pt1, %ct, 0;")
            e("setp.eq.and.u32 %pt1, %tx, 32, %pt1;")
        lab("C_WAIT" + sfx)
        e(f"mbarrier.try_wait.parity.shared::cta.b64 %pcw, [%cfull+{c.FULL}], %cph;")
        e(f"@!%pcw bra C_WAIT{sfx};")
        if c.TS and gidx == 0:
            stamp(1, "%pt1")
        e(f"mad.lo.u32 %cbase, %cslot, {c.SLOT}, %sb;")
        e(f"add.u32 %cbase, %cbase, {c.RING};")
        if c.FMA and c.DBG in (0, 1, 5):
            r(".b32", "%fw0", "%fw1", "%xw")
            for cc in range(8):
                r(".b32", f"%xk{2 * cc}", f"%xk{2 * cc + 1}")
                e(f"add.u32 %t0, %cbase, %xf{cc};")
                e("ld.shared.b32 %xw, [%t0];")
                e(f"shl.b32 %xk{2 * cc}, %xw, 16;")
                e(f"and.b32 %xk{2 * cc + 1}, %xw, 0xffff0000;")
        if c.DBG in (0, 1, 5, 6) and not c.FMA:
            for nt in range(NT):
                for h in range(2):
                    if c.XO:
                        e(f"add.u32 %xa, %xcol{h}, %xso;")
                        e("selp.b32 %xa, %zaddr, %xa, %pzx0;")
                    else:
                        e(f"add.u32 %xa, %cbase, %xro{nt};")
                        e(f"add.u32 %xa, %xa, %xcol{h};")
                    if c.MBX < 8 * (nt + 1) and not c.XO:
                        e(f"selp.b32 %xa, %zaddr, %xa, %pzx{nt};")
                    e(f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%b{nt}_{2*h}_0, %b{nt}_{2*h}_1, "
                      f"%b{nt}_{2*h+1}_0, %b{nt}_{2*h+1}_1}}, [%xa];")
        e("add.u32 %cwb, %cbase, %cwl;")
        e("add.u32 %cwb8, %cbase, %cwl8;")
        esc = c.DBG in (0, 1)
        if esc:
            for i in range(c.EPS):
                r(".b32", f"%en{i}")
            e("add.u32 %t0, %cbase, %eo0;")
            for i in range(0, c.EPS, 4):
                e(f"ld.shared.v4.u32 {{%en{i}, %en{i+1}, %en{i+2}, %en{i+3}}}, [%t0+{4 * i}];")
        for j in (mine if c.DBG in (0, 1, 5, 6) else ()):
            kind, p = c.TILES[j]
            off = offs[j]
            if kind in ("F", "RT"):
                nl = 32 if kind == "F" else 4 * p
                pr = "" if kind == "F" else f"@%pl{p} "
                e(f"{pr}ld.shared.v4.b32 {{%v0, %v1, %v2, %v3}}, [%cwb+{off}];")
                e(f"{pr}ld.shared.v4.b32 {{%v4, %v5, %v6, %v7}}, [%cwb+{off + nl * 16}];")
                e(f"{pr}ld.shared.v4.b32 {{%v8, %v9, %v10, %v11}}, [%cwb+{off + 2 * nl * 16}];")
                lows = [("%v0", "%v1"), ("%v2", "%v3"), ("%v4", "%v5"), ("%v6", "%v7")]
                for s in range(4):
                    nn = f"%v{8 + s}"
                    l01, l23 = lows[s]
                    hb("%h0", nn, False)
                    hb("%h1", nn, True)
                    e(f"prmt.b32 %a0, {l01}, %h0, 0x5140;")
                    e(f"prmt.b32 %a1, {l01}, %h0, 0x7362;")
                    e(f"prmt.b32 %a2, {l23}, %h1, 0x5140;")
                    e(f"prmt.b32 %a3, {l23}, %h1, 0x7362;")
                    if kind == "RT":
                        for a in ("%a0", "%a1", "%a2", "%a3"):
                            e(f"selp.b32 {a}, {a}, 0, %pl{p};")
                    mma(j, s)
            else:   # H
                e(f"@%pl{p} ld.shared.v4.b32 {{%v0, %v1, %v2, %v3}}, [%cwb+{off}];")
                e(f"@%pl{p} ld.shared.v2.b32 {{%v8, %v9}}, [%cwb8+{off + 64 * p}];")
                for s in range(4):
                    hb("%h0", f"%v{8 + s // 2}", s % 2 == 1)
                    e(f"prmt.b32 %a0, %v{s}, %h0, 0x5140;")
                    e(f"prmt.b32 %a2, %v{s}, %h0, 0x7362;")
                    e(f"selp.b32 %a0, %a0, 0, %pl{p};")
                    e(f"selp.b32 %a2, %a2, 0, %pl{p};")
                    e("mov.u32 %a1, 0;")
                    e("mov.u32 %a3, 0;")
                    mma(j, s)
        if esc:
            r(".b32", "%ee", "%ej", "%eh", "%eg", "%ekc", "%ech", "%eke", "%ea0", "%ea1", "%ewt")
            r(".b16", "%ex0", "%ex1")
            r(".f32", "%fx0", "%fx1", "%fdel", "%fwd")
            r(".pred", "%pnone", "%pg", "%pjh", "%ppl")
            done = f"ESKIP{sfx}"
            e("setp.eq.u32 %pnone, %en0, -1;")
            e(f"@%pnone bra {done};")
            for i in range(c.EPS):
                e(f"mov.u32 %ee, %en{i};")
                e("setp.eq.u32 %pnone, %ee, -1;")
                e(f"@%pnone bra {done};")
                e("and.b32 %ej, %ee, 7;")
                e("bfe.u32 %eh, %ee, 3, 1;")
                e("bfe.u32 %eg, %ee, 4, 3;")
                e("bfe.u32 %ekc, %ee, 7, 6;")
                e("bfe.u32 %t1, %ee, 13, 1;")
                e("setp.ne.u32 %ppl, %t1, 0;")
                e("and.b32 %ewt, %ee, -65536;")
                e("mov.b32 %fdel, %ewt;")
                e("selp.f32 %fwd, %wd1, %wd0, %ppl;")
                e("sub.f32 %fdel, %fdel, %fwd;")
                e("setp.eq.u32 %pg, %eg, %g;")
                e("shr.u32 %ech, %ekc, 3;")
                e("and.b32 %eke, %ekc, 7;")
                e("shl.b32 %eke, %eke, 1;")
                if c.XO:
                    e("shl.b32 %ea0, %ech, 4;")
                    e("add.u32 %ea0, %ea0, %eke;")
                    e("add.u32 %ea0, %ea0, %xeb;")
                    e("add.u32 %ea0, %ea0, %xso;")
                    e(f"add.u32 %ea1, %ea0, {c.XP};")
                if not c.XO:
                    e("shl.b32 %t1, %tq, 1;")
                    e("add.u32 %t1, %t1, %wmb;")
                    e("and.b32 %t1, %t1, 7;")
                    e("xor.b32 %ea0, %ech, %t1;")
                    e("shl.b32 %ea0, %ea0, 4;")
                    e("add.u32 %ea0, %ea0, %eke;")
                    e("shl.b32 %t1, %tq, 1;")
                    e("add.u32 %t1, %t1, 1;")
                    e("add.u32 %t1, %t1, %wmb;")
                    e("and.b32 %t1, %t1, 7;")
                    e("xor.b32 %ea1, %ech, %t1;")
                    e("shl.b32 %ea1, %ea1, 4;")
                    e("add.u32 %ea1, %ea1, %eke;")
                    e("add.u32 %ea1, %ea1, 128;")
                    e("add.u32 %t1, %cbase, %xbox;")
                    e("add.u32 %ea0, %ea0, %t1;")
                    e("add.u32 %ea1, %ea1, %t1;")
                for nt in range(NT):
                    if c.MBX < 8 * nt + 1:      # tokens of this n8 tile are all beyond the box
                        continue
                    if c.XO:   # rows >= m are outside the loaded rows (maybe outside shared memory): skip
                        r(".pred", "%pmb0", "%pmb1")
                        e("shl.b32 %t1, %tq, 1;")
                        e("setp.lt.u32 %pmb0, %t1, %m;")
                        e("add.u32 %t1, %t1, 1;")
                        e("setp.lt.u32 %pmb1, %t1, %m;")
                        e("mov.u16 %ex0, 0;")
                        e("mov.u16 %ex1, 0;")
                        e("@%pmb0 ld.shared.u16 %ex0, [%ea0];")
                        e("@%pmb1 ld.shared.u16 %ex1, [%ea1];")
                    else:
                        e(f"ld.shared.u16 %ex0, [%ea0+{nt * 1024}];")
                        e(f"ld.shared.u16 %ex1, [%ea1+{nt * 1024}];")
                    e("cvt.u32.u16 %t1, %ex0;")
                    e("shl.b32 %t1, %t1, 16;")
                    e("mov.b32 %fx0, %t1;")
                    e("cvt.u32.u16 %t1, %ex1;")
                    e("shl.b32 %t1, %t1, 16;")
                    e("mov.b32 %fx1, %t1;")
                    if c.MBX < 8 and not c.XO:   # box rows 2tq, 2tq+1 exist only below MBX
                        r(".pred", "%pmb0", "%pmb1")
                        e("shl.b32 %t1, %tq, 1;")
                        e(f"setp.lt.u32 %pmb0, %t1, {c.MBX};")
                        e("add.u32 %t1, %t1, 1;")
                        e(f"setp.lt.u32 %pmb1, %t1, {c.MBX};")
                        e("selp.f32 %fx0, %fx0, 0f00000000, %pmb0;")
                        e("selp.f32 %fx1, %fx1, 0f00000000, %pmb1;")
                    e("mul.f32 %fx0, %fdel, %fx0;")
                    e("mul.f32 %fx1, %fdel, %fx1;")
                    for jj in mine:
                        for hh in range(2):
                            if c.TILES[jj][0] == "H" and hh == 1:
                                continue
                            e(f"setp.eq.u32 %pjh, %ej, {jj};")
                            e(f"setp.eq.and.u32 %pjh, %eh, {hh}, %pjh;")
                            e("and.pred %pjh, %pjh, %pg;")
                            e(f"@%pjh add.f32 %acc{jj}_{nt}_{2 * hh}, %acc{jj}_{nt}_{2 * hh}, %fx0;")
                            e(f"@%pjh add.f32 %acc{jj}_{nt}_{2 * hh + 1}, %acc{jj}_{nt}_{2 * hh + 1}, %fx1;")
            lab(done)
        e("mad.lo.u32 %cfull, %cslot, 8, %sb;")
        if c.EA:
            r(".pred", "%pl0")
            e("setp.eq.u32 %pl0, %lane, 0;")
            e("bar.warp.sync -1;")
            if c.EA == 1:
                e("@%pl0 fence.proxy.async.shared::cta;")
            e(f"@%pl0 mbarrier.arrive.shared::cta.b64 _, [%cfull+{c.EMPTY}];")
        else:
            e("fence.proxy.async.shared::cta;")
            e(f"mbarrier.arrive.shared::cta.b64 _, [%cfull+{c.EMPTY}];")
        if c.XO:
            e(f"add.u32 %xso, %xso, {NW * 128};")
            e(f"setp.ge.u32 %pxw, %xso, {c.SZ * NW * 128};")
            e(f"@%pxw sub.u32 %xso, %xso, {c.SZ * NW * 128};")
        e("add.u32 %ct, %ct, 1;")
        e("add.u32 %cslot, %cslot, 1;")
        e(f"setp.eq.u32 %pcwrap, %cslot, {NS};")
        e("@%pcwrap mov.u32 %cslot, 0;")
        e("@%pcwrap xor.b32 %cph, %cph, 1;")
        e(f"setp.lt.u32 %pclast, %ct, {c.SZ};")
        e(f"@%pclast bra C_LOOP{sfx};")
        if c.DBG == 6:
            r(".pred", "%pdm")
            r(".b64", "%gdm")
            e("setp.eq.u32 %pdm, %dmy, 0x7f7f1234;")
            e("@%pdm st.global.u32 [%gy], %dmy;")
        if c.FMA:   # each lane holds a partial dot product over its k subset: sum the 4 lanes of a quad
            r(".f32", "%fsh")
            for j in mine:
                for q in (0, 2):
                    for d in (1, 2):
                        e(f"shfl.sync.bfly.b32 %fsh, %acc{j}_0_{q}, {d}, 0x1f, -1;")
                        e(f"add.f32 %acc{j}_0_{q}, %acc{j}_0_{q}, %fsh;")
        # partial sums of this group's tiles -> RED[w][j][nt][q][lane] (RED aliases the ring)
        if c.TS and gidx == 0:
            r(".pred", "%pt2")
            e("setp.eq.u32 %pt2, %tx, 32;")
            stamp(2, "%pt2")
        e(f"bar.sync 1, {NC * 32};")
        r(".b32", "%rb")
        e(f"mul.lo.u32 %rb, %w, {TNT * 128};")
        e("add.u32 %rb, %rb, %lane;")
        e("mad.lo.u32 %rb, %rb, 4, %sb;")
        for j in mine:
            for nt in range(NT):
                for q in range(4):
                    off_ = c.RING + ((j * NT + nt) * 128 + q * 32) * 4
                    e(f"st.shared.f32 [%rb+{off_}], %acc{j}_{nt}_{q};")
        e("bra.uni EPI_START;")

    # ---------------- epilogue (all consumer warps) ----------------
    lab("EPI_START")
    e(f"bar.sync 1, {NC * 32};")
    r(".b32", "%ci", "%cgrp", "%cq", "%cl", "%cg", "%ctq", "%crow", "%ctok", "%caddr", "%cn0", "%cyo")
    r(".f32", "%cs", "%cv")
    r(".b16", "%ch")
    r(".b64", "%cyg")
    r(".pred", "%pst")
    if c.CL > 1:
        e("barrier.cluster.wait.aligned;")
    if c.CL > 1 and c.STA:
        r(".pred", "%prl")
        r(".b32", "%rbar")
        e("setp.eq.u32 %prl, %crank, 0;")
        e("setp.eq.and.u32 %prl, %tx, 32, %prl;")
        e(f"@%prl mbarrier.arrive.expect_tx.shared::cta.b64 _, [%sb+{RBAR}], {c.CL * c.R * MP * 4};")
        e(f"add.u32 %rbar, %sb, {RBAR};")
        e("mapa.shared::cluster.u32 %rbar, %rbar, 0;")
    if c.TS:
        r(".pred", "%pt3")
        e("setp.eq.u32 %pt3, %tx, 32;")
        stamp(3, "%pt3")
    e("sub.u32 %ci, %tx, 32;")
    e("shr.u32 %cgrp, %ci, 7;")
    e("shr.u32 %cq, %ci, 5;")
    e("and.b32 %cq, %cq, 3;")
    e("and.b32 %cl, %ci, 31;")
    e("shr.u32 %cg, %cl, 2;")
    e("and.b32 %ctq, %cl, 3;")
    e(f"mul.lo.u32 %cn0, %cta, {c.R};")
    per = NC // 4
    rb = 0
    k = 0
    for j, (kind, p) in enumerate(c.TILES):
        for nt in range(NT):
            pidx = j * NT + nt
            lbl = f"EPI{k}"
            k += 1
            e(f"setp.ne.u32 %pst, %cgrp, {pidx % per};")
            e(f"@%pst bra {lbl};")
            if kind != "F":
                e("setp.gt.u32 %pst, %cq, 1;")
                e(f"@%pst bra {lbl};")
                e(f"setp.ge.u32 %pst, %cg, {p};")
                e(f"@%pst bra {lbl};")
            e("mad.lo.u32 %caddr, %cq, 32, %cl;")
            e(f"add.u32 %caddr, %caddr, {pidx * 128};")
            e("mad.lo.u32 %caddr, %caddr, 4, %sb;")
            e(f"ld.shared.f32 %cs, [%caddr+{c.RING}];")
            for w in range(1, NW):
                e(f"ld.shared.f32 %cv, [%caddr+{c.RING + w * TNT * 512}];")
                e("add.f32 %cs, %cs, %cv;")
            if kind == "RT":
                for w in range(NW):
                    e(f"ld.shared.f32 %cv, [%caddr+{c.RING + w * TNT * 512 + 256}];")
                    e("add.f32 %cs, %cs, %cv;")
            if kind == "F":
                e("shr.u32 %crow, %cq, 1;")
                e("mad.lo.u32 %crow, %crow, 8, %cg;")
                e(f"add.u32 %crow, %crow, {rb};")
            else:
                e(f"add.u32 %crow, %cg, {rb};")
            e("and.b32 %ctok, %cq, 1;")
            e("mad.lo.u32 %ctok, %ctq, 2, %ctok;")
            e(f"add.u32 %ctok, %ctok, {8 * nt};")
            if not (c.CL > 1 and c.STA):
                e("setp.ge.u32 %pst, %ctok, %m;")
                e(f"@%pst bra {lbl};")
            if c.CL > 1:
                e(f"mad.lo.u32 %cyo, %crank, {c.R}, %crow;")
                e(f"mad.lo.u32 %cyo, %cyo, {MP}, %ctok;")
                e("mad.lo.u32 %cyo, %cyo, 4, %sb;")
                e(f"add.u32 %cyo, %cyo, {c.RECV};")
                e("mapa.shared::cluster.u32 %cyo, %cyo, 0;")
                if c.STA:
                    e("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%cyo], %cs, [%rbar];")
                else:
                    e("st.shared::cluster.f32 [%cyo], %cs;")
            else:
                e(f"mad.lo.u32 %cyo, %ctok, {N}, %cn0;")
                e("add.u32 %cyo, %cyo, %crow;")
                if c.OUT == "bf16":
                    e("mul.wide.u32 %cyg, %cyo, 2;")
                    e("add.u64 %cyg, %gy, %cyg;")
                    e("cvt.rn.bf16.f32 %ch, %cs;")
                    e("st.global.b16 [%cyg], %ch;")
                else:
                    e("mul.wide.u32 %cyg, %cyo, 4;")
                    e("add.u64 %cyg, %gy, %cyg;")
                    e("st.global.f32 [%cyg], %cs;")
            lab(lbl)
        rb += tile_rows(kind, p)
    if c.CL > 1:
        if c.TS:
            r(".pred", "%pt5")
            e("setp.eq.u32 %pt5, %tx, 32;")
            stamp(5, "%pt5")
        if c.STA:
            r(".pred", "%prw")
            e("setp.ne.u32 %pp, %crank, 0;")
            e("@%pp bra CL_DONE;")
            lab("RB_WAIT")
            e(f"mbarrier.try_wait.parity.shared::cta.b64 %prw, [%sb+{RBAR}], 0;")
            e("@!%prw bra RB_WAIT;")
            e("bra.uni CL_RED;")
            lab("CL_EPI")
            e("barrier.cluster.wait.aligned;")
            e("exit;")
            lab("CL_RED")
        else:
            e("bra.uni CL_RED;")
            lab("CL_EPI")
            e("barrier.cluster.wait.aligned;")
            lab("CL_RED")
            e("barrier.cluster.arrive.release.aligned;")
            e("barrier.cluster.wait.acquire.aligned;")
        if c.TS:
            r(".pred", "%pt6")
            e("setp.eq.u32 %pt6, %tx, 32;")
            stamp(6, "%pt6")
        e("setp.ne.u32 %pp, %crank, 0;")
        e("@%pp bra CL_DONE;")
        r(".b32", "%fi", "%frow", "%ftok", "%fa")
        r(".f32", "%fs", "%fv")
        r(".b16", "%fh")
        r(".b64", "%fg")
        r(".pred", "%pf")
        e("sub.u32 %fi, %tx, 32;" if c.STA else "mov.u32 %fi, %tx;")
        lab("CL_LOOP")
        e(f"setp.ge.u32 %pf, %fi, {c.R * MP};")
        e("@%pf bra CL_DONE;")
        e(f"rem.u32 %ftok, %fi, {MP};")
        e(f"div.u32 %frow, %fi, {MP};")
        e("setp.lt.u32 %pf, %ftok, %m;")
        e("@!%pf bra CL_NEXT;")
        e("mad.lo.u32 %fa, %fi, 4, %sb;")
        e(f"ld.shared.f32 %fs, [%fa+{c.RECV}];")
        for z in range(1, c.CL):
            e(f"ld.shared.f32 %fv, [%fa+{c.RECV + z * c.R * MP * 4}];")
            e("add.f32 %fs, %fs, %fv;")
        e(f"mul.lo.u32 %fa, %cta, {c.R};")
        e("add.u32 %fa, %fa, %frow;")
        e(f"mad.lo.u32 %fa, %ftok, {N}, %fa;")
        if c.OUT == "bf16":
            e("mul.wide.u32 %fg, %fa, 2;")
            e("add.u64 %fg, %gy, %fg;")
            e("cvt.rn.bf16.f32 %fh, %fs;")
            e("st.global.b16 [%fg], %fh;")
        else:
            e("mul.wide.u32 %fg, %fa, 4;")
            e("add.u64 %fg, %gy, %fg;")
            e("st.global.f32 [%fg], %fs;")
        lab("CL_NEXT")
        e(f"add.u32 %fi, %fi, {NC * 32 if c.STA else c.THREADS};")
        e("bra.uni CL_LOOP;")
        lab("CL_DONE")
    if c.TS:
        r(".pred", "%pt4")
        e("setp.eq.u32 %pt4, %tx, 32;")
        stamp(4, "%pt4")
    e("ret;")

    head = [".version 8.1" if c.STA else ".version 8.0", ".target sm_90a", ".address_size 64", "",
            ".extern .shared .align 1024 .b8 smem[];", "",
            f".visible .entry {c.name}(",
            "\t.param .u64 p_w, .param .u64 p_y, .param .u64 p_dbg,",
            "\t.param .u32 p_m, .param .u32 p_bhc, .param .align 64 .b8 p_xmap[128], .param .u64 p_x", ")",
            f".maxntid {c.THREADS}, 1, 1"] + ([f".reqnctapercluster {c.CL}, 1, 1"] if c.CL > 1 else []) + ["{"]
    decl = [f"\t.reg {ty} {nm};" for nm, ty in regs.items()]
    return "\n".join(head + decl + L + ["}", ""])


# ---- j12 drv2 ----
J_COMPILER = None


def j_compile_ptx(ptx):
    """-> (image bytes, compiler name): this file's in-process nvPTXCompiler helper (_toolkit_cubin, whole program,
    --gpu-name=sm_90a -O3 as in fork J's own loader), or the PTX itself (driver JIT)."""
    global J_COMPILER
    info0 = PTX_JIT.get("info_log")
    try:
        if not _USE_PTXC:
            raise RuntimeError("nvPTXCompiler disabled")
        img, J_COMPILER = _toolkit_cubin(ptx)
        return img, J_COMPILER
    except Exception as ex:   # noqa: BLE001 - any failure -> driver JIT
        J_COMPILER = f"driver JIT ({ex})"
        return ptx.encode() + b"\0", J_COMPILER
    finally:
        if info0 is not None:
            PTX_JIT["info_log"] = info0


_J_CU = None


def _j_cu():
    global _J_CU
    if _J_CU is None:
        lib = ctypes.CDLL("libcuda.so.1")
        vp, i32 = ctypes.c_void_p, ctypes.c_int
        sigs = {
            "cuGetErrorString": [i32, ctypes.POINTER(ctypes.c_char_p)],
            "cuModuleLoadData": [ctypes.POINTER(vp), ctypes.c_char_p],
            "cuModuleGetFunction": [ctypes.POINTER(vp), vp, ctypes.c_char_p],
            "cuFuncSetAttribute": [vp, i32, i32],
            "cuFuncGetAttribute": [ctypes.POINTER(i32), i32, vp],
            "cuLaunchKernel": [vp, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                               ctypes.c_uint, ctypes.c_uint, vp, ctypes.POINTER(vp), ctypes.POINTER(vp)],
            "cuTensorMapEncodeTiled": [vp, i32, ctypes.c_uint, vp, ctypes.POINTER(ctypes.c_uint64),
                                       ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint),
                                       ctypes.POINTER(ctypes.c_uint), i32, i32, i32, i32],
        }
        for name, argtypes in sigs.items():
            fn = getattr(lib, name)
            fn.restype, fn.argtypes = i32, argtypes
        _J_CU = lib
    return _J_CU


def _j_check(res, what):
    if res:
        msg = ctypes.c_char_p()
        _j_cu().cuGetErrorString(res, ctypes.byref(msg))
        raise RuntimeError(f"{what} failed: CUDA driver error {res} ({(msg.value or b'').decode()})")


class JKernel:
    def __init__(self, ptx: str, name: str, smem: int, threads: int, image=None):
        torch.zeros(1, device="cuda")
        self.image = image if image is not None else j_compile_ptx(ptx)[0]
        mod = ctypes.c_void_p()
        _j_check(_j_cu().cuModuleLoadData(ctypes.byref(mod), self.image), "cuModuleLoadData")
        self.mod = mod
        fn = ctypes.c_void_p()
        _j_check(_j_cu().cuModuleGetFunction(ctypes.byref(fn), mod, name.encode()), "cuModuleGetFunction")
        self.fn = fn
        _j_check(_j_cu().cuFuncSetAttribute(fn, 8, smem), "cuFuncSetAttribute")   # MAX_DYNAMIC_SHARED_SIZE_BYTES
        nr = ctypes.c_int()
        _j_cu().cuFuncGetAttribute(ctypes.byref(nr), 4, fn)                         # NUM_REGS
        self.nregs = nr.value
        self.smem, self.threads = smem, threads

    def __call__(self, grid, args, stream=None):
        st = torch.cuda.current_stream().cuda_stream if stream is None else stream
        ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        _j_check(_j_cu().cuLaunchKernel(self.fn, grid, 1, 1, self.threads, 1, 1, self.smem, ctypes.c_void_p(st),
                                    ptrs, None), "cuLaunchKernel")


J_TMAP = ctypes.c_ubyte * 128


def j_xmap(x, box_rows, box_cols=64):
    """TMA map for x [m, K] bf16: box [box_rows tokens x box_cols k], 128B swizzle, rows >= m zero-filled."""
    m, k = x.shape
    buf = (ctypes.c_uint64 * 16)()
    gd = (ctypes.c_uint64 * 2)(k, m)
    gs = (ctypes.c_uint64 * 1)(k * 2)
    bd = (ctypes.c_uint * 2)(box_cols, box_rows)
    es = (ctypes.c_uint * 2)(1, 1)
    # dtype BFLOAT16 = 9, interleave NONE = 0, swizzle 128B = 3, L2 promotion 256B = 3, OOB fill NONE = 0
    _j_check(_j_cu().cuTensorMapEncodeTiled(ctypes.addressof(buf), 9, 2, ctypes.c_void_p(x.data_ptr()), gd, gs, bd, es,
                                        0, 3, 3, 0), "cuTensorMapEncodeTiled")
    out = J_TMAP()
    ctypes.memmove(out, buf, 128)
    return out


def j_xmap3(x, box_rows, nblk):
    """3-D TMA map for x [m, K] bf16 viewed as [K/64 blocks][m rows][64 k]: box [64 k, box_rows, nblk], 128B swizzle."""
    m, k = x.shape
    buf = (ctypes.c_uint64 * 16)()
    gd = (ctypes.c_uint64 * 3)(64, m, k // 64)
    gs = (ctypes.c_uint64 * 2)(k * 2, 128)
    bd = (ctypes.c_uint * 3)(64, box_rows, nblk)
    es = (ctypes.c_uint * 3)(1, 1, 1)
    _j_check(_j_cu().cuTensorMapEncodeTiled(ctypes.addressof(buf), 9, 3, ctypes.c_void_p(x.data_ptr()), gd, gs, bd, es,
                                        0, 3, 3, 0), "cuTensorMapEncodeTiled(3d)")
    out = J_TMAP()
    ctypes.memmove(out, buf, 128)
    return out


# ======================================================================================================================
# j12: our own 12-bit PTX kernel (fork J, booth-algo, 2026-10-28), a prepare-time autotune candidate for m <= 32.
# Hand-written PTX from the generator above (j_gen): 12-bit lossless weights (low byte + 4-bit sign/exponent code,
# in-stream exact escape corrections), TMA bulk ring, mma.sync with the decode in registers, cluster split-K with
# st.async partials. _candidates() offers it next to the public routes; _selftest() checks it; _autotune() keeps it
# only where it is faster on this GPU.
# ======================================================================================================================
_JF, _JF2, _JF4 = (("F", 8),), (("F", 8),) * 2, (("F", 8),) * 4
J_CONFIGS = {
    ("qkv_gate", 1): ((("F", 8), ("H", 2)), 8, 6, 1, 0, 0),
    ("qkv_gate", 8): ((("F", 8), ("H", 2)), 8, 4, 1, 1, 0),
    ("qkv_gate", 16): ((("F", 8), ("F", 8), ("H", 4)), 8, 3, 2, 0, 1),
    ("qkv_gate", 32): ((("F", 8), ("H", 2)), 8, 3, 1, 1, 0),
    ("o", 1): (_JF, 4, 4, 1, 0, 0),
    ("o", 8): (_JF2, 4, 2, 1, 1, 0),
    ("o", 16): (_JF2, 4, 2, 1, 1, 0),
    ("o", 32): (_JF2, 4, 2, 1, 1, 0),
    ("pooler", 1): (_JF, 8, 4, 1, 0, 0),
    ("pooler", 8): (_JF, 8, 4, 1, 0, 0),
    ("pooler", 16): (_JF2, 4, 6, 1, 1, 0),
    ("pooler", 32): (_JF2, 4, 6, 1, 1, 0),
    ("unpooler", 1): (_JF, 8, 8, 2, 0, 1),
    ("unpooler", 8): (_JF, 8, 8, 2, 0, 1),
    ("unpooler", 16): (_JF2, 4, 4, 1, 0, 0),
    ("unpooler", 32): (_JF4, 4, 4, 1, 0, 0),
    ("router", 1): ((("RT", 8),), 4, 4, 8, 0, 1),
    ("router", 8): ((("RT", 8),), 4, 4, 8, 0, 1),
    ("router", 16): ((("RT", 8),), 4, 4, 8, 0, 1),
    ("router", 32): ((("RT", 8),), 4, 4, 4, 0, 1),
}


def _j_bucket(m):
    return 1 if m == 1 else 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else None


class _JPacked:
    def __init__(self, w, tiles, NW, nrows, router):
        self.router = router
        if router:
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            ws = [hi, lo]
        else:
            ws = [w.contiguous()]
        planes = [prep_plane(x) for x in ws]
        self.K = w.shape[1]
        self.nrows = nrows
        self.tiles, self.NW = tuple(tiles), NW
        self.R = sum(tile_rows(k, p) for k, p in tiles)
        assert nrows % self.R == 0
        self.ncta = nrows // self.R
        bhs = [pl[0] for pl in planes]
        b1 = bhs[1] if router else bhs[0]
        self.bhc = bhs[0] | bhs[0] << 8 | b1 << 16 | b1 << 24
        self.packed, self.eps, _ = pack3([pl[1] for pl in planes], [pl[2] for pl in planes],
                                         [pl[3] for pl in planes], ws, self.tiles, NW, nrows)


class _JProj:
    def __init__(self, pk, NS, CL, X3, STA):
        self.pk, self.NS, self.CL, self.X3, self.STA = pk, NS, CL, X3, STA
        self.kern = {}

    def cfg(self, m):
        pk = self.pk
        return JCfg(TILES=pk.tiles, NW=pk.NW, NS=self.NS, NT=(m + 7) // 8, K=pk.K, N=pk.nrows, EPS=pk.eps,
                    OUT="f32" if pk.router else "bf16", CL=self.CL, MB=1 if m == 1 else 0, X3=self.X3,
                    STA=self.STA if self.CL > 1 else 0)

    def kernel(self, m):
        c = self.cfg(m)
        k = self.kern.get(c)
        if k is None:
            k = self.kern[c] = JKernel(j_gen(c), c.name, c.SMEM, c.THREADS)
        return c, k

    def __call__(self, x):
        m = x.shape[0]
        c, k = self.kernel(m)
        pk = self.pk
        y = torch.empty(m, pk.nrows, dtype=torch.float32 if pk.router else torch.bfloat16, device=x.device)
        k(pk.ncta * c.CL, [ctypes.c_void_p(pk.packed.data_ptr()), ctypes.c_void_p(y.data_ptr()), ctypes.c_void_p(0),
                           ctypes.c_uint32(m), ctypes.c_uint32(pk.bhc),
                           j_xmap3(x, c.MBX, c.NW) if c.X3 else j_xmap(x, c.MBX), ctypes.c_void_p(x.data_ptr())])
        return y


def _j_prepare(weights, state):
    """Pack the 12-bit streams and compile the j12 kernels (one per token-tile count) for every (layer, m bucket)."""
    packs, js = {}, {}
    try:
        for (layer, b), (tiles, NW, NS, CL, X3, STA) in J_CONFIGS.items():
            w = weights[layer]
            nrows = UNPOOLER_SLICE_ROWS if (layer == "unpooler" and b <= 8) else w.shape[0]
            key = (layer, nrows, tiles, NW)
            if key not in packs:
                packs[key] = _JPacked(w, tiles, NW, nrows, layer == "router")
            js[(layer, b)] = _JProj(packs[key], NS, CL, X3, STA)
        for (layer, b), proj in js.items():
            for m in {1: (1,), 8: (8,), 16: (16,), 32: (24, 32)}[b]:
                proj.kernel(m)
    except Exception as ex:   # noqa: BLE001 - j12 is optional: any failure leaves the public routes alone
        print(f"[okc] j12 off: {ex}", file=sys.stderr)
        return
    state["j12"] = js
    print(f"[okc] j12: {len(js)} shapes, kernels compiled by {J_COMPILER}", file=sys.stderr)



# ------------------------------------------------------------------------------- fork S: m = 1 GEMV on an 11-bit code
# Our own kernel (CUDA C++ compiled once by nvcc 13.0 to the PTX below; source, development variants and measurements:
# evidence/proj-bf16-top20-20261029/b1/gv_prod.cu and RESULTS.md section 9). The BF16 weights of qkv_gate and pooler
# (K = 8192) in a denser lossless code: the low byte (8 bits), a 2-bit offset of the high exponent bits from a window
# base bq, and the sign (1 bit), plus an exact 32-bit entry for every exception (high exponent bits outside the 4-value
# window: about 1.36 % of these weights) -- about 11.45 bits per weight against the public cgemv's 12. Rows are permuted
# so every 2-row CTA carries about the same number of exceptions (the CTA's original rows ride in its entry 0). The
# packing is checked bitwise against the weights at prepare; the route ('gv', m = 1) is validated by the selftest and
# offered to the autotuner, which keeps it only where it is faster. H200, judge-like paired us against cgemv: qkv_gate
# -0.23, pooler -0.18.
USE_GV = True
GV_LAYERS = ("qkv_gate", "pooler")
_GV_K, _GV_NTH, _GV_M32 = 8192, 512, (1 << 32) - 1


def _gv_i32(v):
    """int64 holding 32-bit patterns -> int32 tensor with the same bits."""
    v = v & _GV_M32
    return torch.where(v >= (1 << 31), v - (1 << 32), v).to(torch.int32)


def _gv_pack(w):
    """W [n, 8192] BF16 -> the planes and exception blocks of fs_gv11_k8192 (see its comment)."""
    n, k = w.shape
    if k != _GV_K or n % 2 or n > 65536:
        raise RuntimeError(f"gv: shape {tuple(w.shape)}")
    b = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi, lo = b >> 8, b & 0xFF
    s, e71 = hi >> 7, hi & 0x7F
    h = torch.bincount(e71.flatten(), minlength=128).to(torch.int64).cpu()
    cs = torch.cat([torch.zeros(1, dtype=torch.int64), torch.cumsum(h, 0)])
    bq = int(torch.argmax(cs[4:] - cs[:-4]))
    off = e71 - bq
    inw = (off >= 0) & (off < 4)
    # rows sorted by exception count, dealt snake-wise to the n / 2 CTAs: perm[j] = original row of packed row j
    ncta = n // 2
    order = torch.argsort((~inw).sum(1), descending=True, stable=True)
    idx = torch.arange(n, device=w.device)
    rnd, pos = idx // ncta, idx % ncta
    perm = torch.empty(n, dtype=torch.long, device=w.device)
    perm[torch.where(rnd % 2 == 0, pos, ncta - 1 - pos) * 2 + rnd] = order
    b, lo, s, off, inw = b[perm], lo[perm], s[perm], off[perm], inw[perm]
    L = torch.where(inw, lo, 0).to(torch.uint8).contiguous()
    offz = torch.where(inw, off, 0).to(torch.int64)
    sz = torch.where(inw, s, 0).to(torch.int64)
    j = torch.arange(16, device=w.device)
    kg = k // 16
    O = _gv_i32((offz.view(n, kg, 16) << (8 * (j % 4) + 2 * (j // 4))).sum(-1)).contiguous()
    shs = 8 * (j % 4).view(1, 16) + 4 * torch.arange(2, device=w.device).view(2, 1) + (j // 4).view(1, 16)
    S = _gv_i32((sz.view(n // 2, 2, kg, 16).permute(0, 2, 1, 3) << shs).sum((-1, -2))).contiguous()
    rows, ks = (~inw).nonzero(as_tuple=True)
    o_ = torch.argsort((rows // 2) * k + ks, stable=True)   # each CTA's entries in k order
    rows, ks = rows[o_], ks[o_]
    cta = rows // 2
    ent = ((rows % 2).to(torch.int64) << 29) | (ks.to(torch.int64) << 16) | b[rows, ks].to(torch.int64)
    counts = torch.bincount(cta, minlength=ncta)
    p1 = -(-(1 + int(counts.max() if len(rows) else 0)) // 8) * 8
    if p1 > _GV_NTH:
        raise RuntimeError(f"gv: {p1} exception entries per CTA > {_GV_NTH}")
    pad = bq << 8
    E = torch.full((ncta, p1), pad, dtype=torch.int64, device=w.device)
    pr = perm.view(ncta, 2).to(torch.int64)
    E[:, 0] = pr[:, 0] | (pr[:, 1] << 16)
    E[cta, 1 + torch.arange(len(rows), device=w.device) - (torch.cumsum(counts, 0) - counts)[cta]] = ent
    cval = float(torch.tensor([pad << 16], dtype=torch.int32).view(torch.float32)[0])
    return dict(L=L, O=O, S=S, E=_gv_i32(E).contiguous(), bq=bq, base4=bq * 0x01010101, cval=cval, p1=p1, n=n)


def _gv_unpack(P):
    """BF16 bit patterns [n, 8192] (int32) rebuilt from the packed planes (the prepare-time round trip)."""
    n, k, bq = P["n"], _GV_K, P["bq"]
    kg = k // 16
    dev = P["L"].device
    j = torch.arange(16, device=dev)
    off = ((P["O"].to(torch.int64) & _GV_M32).view(n, kg, 1) >> (8 * (j % 4) + 2 * (j // 4))) & 3
    hh = torch.arange(2, device=dev).view(1, 1, 2, 1)
    s = ((P["S"].to(torch.int64) & _GV_M32).view(n // 2, kg, 1, 1)
         >> (8 * (j % 4).view(1, 1, 1, 16) + 4 * hh + (j // 4).view(1, 1, 1, 16))) & 1
    s = s.permute(0, 2, 1, 3).reshape(n, kg, 16)
    b = ((((s << 7) | (bq + off)) << 8) | P["L"].to(torch.int64).view(n, kg, 16)).view(n, k)
    E = P["E"].to(torch.int64) & _GV_M32
    ent = E[:, 1:]
    ci, ei = (ent != (bq << 8)).nonzero(as_tuple=True)
    e = ent[ci, ei]
    b[ci * 2 + (e >> 29), (e >> 16) & 0x1FFF] = e & 0xFFFF
    out = torch.empty_like(b)
    out[torch.stack([E[:, 0] & 0xFFFF, E[:, 0] >> 16], -1).reshape(n)] = b
    return out.to(torch.int32)


def _gv_prepare(weights, state):
    """Get fs_gv11_k8192 (built from _GV_SRC), pack the GV_LAYERS and check the packing bitwise. Any failure leaves the
    layer (or the route) out."""
    state["gv"] = {}
    if not (USE_GV and state.get("sm90")):
        return
    try:
        ext = _get_ext()
        d = ext.drv
        f = ctypes.c_void_p(int(_cu_modules(_MODULES)[1].funcs["fs_gv11_k8192"]))   # (built with the public kernels)
        state["gv_fn"] = (None, f)
        for layer in GV_LAYERS:
            w = weights.get(layer)
            if w is None or w.dtype != torch.bfloat16 or w.shape[1] != _GV_K:
                continue
            try:
                P = _gv_pack(w)
                ok = torch.equal(_gv_unpack(P), w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF)
                if not ok:
                    raise RuntimeError("round trip mismatch")
                state["gv"][layer] = P
            except Exception as e:   # noqa: BLE001 - this layer stays on its other routes
                print(f"[okc] gv {layer}: {type(e).__name__}: {str(e)[:200]} -> off", file=sys.stderr)
    except Exception as e:   # noqa: BLE001
        state["gv"] = {}
        print(f"[okc] gv: {type(e).__name__}: {str(e)[:200]} -> route off", file=sys.stderr)


def _run_gv(x, layer, m, n, k, state):
    P = state["gv"][layer]
    if m != 1 or n != P["n"] or k != _GV_K:
        raise RuntimeError("gv: m = 1, full N, K = 8192")
    out = torch.empty((1, n), dtype=torch.bfloat16, device=x.device)
    ext = _get_ext()
    args = [ext._p(P["L"]), ext._p(P["O"]), ext._p(P["S"]), ext._p(P["E"]), ext._p(x), ext._p(out),
            ctypes.c_uint32(P["base4"]), ctypes.c_float(P["cval"]), ctypes.c_int32(P["p1"])]
    ext._launch(state["gv_fn"][1], n // 2, _GV_NTH, 0, args)
    return out



# ------------------------------------------------------------------- booth-algo decode session: qkv_gate m 129..256 GEMM
# okc_qkv256_mx.py: hand-written PTX by the booth-algo decode session (our own code). It extends fork N's tokens-as-M
# split-K 2 kernel (_n3_gen_t above: 64-token x 144-row tiles, 128 CTAs) with a mid-K exchange. Each of the two K-half
# owners of a tile accumulates the whole tile over 60 of the 128 k-blocks, stores its partner's 72-row FP32 half into the
# partner's L2 slot (the slots hold a sentinel, 0xFFBADBAD, between calls: no flag, fence or atomic), and finishes its own
# half alone over the last 8 k-blocks, so the split-K reduction hides behind the main loop. H200, cold L2, graph replay,
# raw us: 19.2-19.4, against 21.3-21.5 for fork N's n256 route and 22.9 for F.linear.
# The module is embedded verbatim as _QX_SRC (checked against its SHA-256) and runs in a private namespace dict (no
# module object, nothing registered in sys.modules). Its _helper is rebound to this file's nvPTXCompiler helper (else
# the driver JIT). BF16 weights repacked tile-major (the same values), FP32 accumulation, one BF16 rounding, plain launch
# (no PDL). The exchange partners spin on each other, so all 128 CTAs must be co-resident (one per SM, checked at
# prepare). _qx_prepare checks it against an FP64 product at m = 129, 200 and 256 and for bitwise repeats; any failure
# leaves the route out. Offered to the autotuner as route 'qx' for qkv_gate at m 129..256 (kept only where faster).
USE_QX = True
QX_SELFTEST_M = (129, 200, 256)
QX_SELFTEST_SEED = 20261029
_QX_SHA256 = "9b7752467a12fda0df41833e048f3fd67ab72aed3ad127f5dd6c82ea6b69ebd3"
_QX_SRC = r'''"""okc_qkv256_mx: qkv_gate at 128 < m <= 256 tokens on H200 (sm_90a), hand-written PTX (booth-algo, 2026-10-29).

    y[m, 2304] = x[m, 8192] @ W[2304, 8192]^T     BF16 in, FP32 accumulation, BF16 out (one rounding at the end)

Extends fork N's tokens-as-M split-K 2 kernel (muse session ptx_proj_m256 gen_t, our own code) with a mid-K exchange
that hides the split-K reduction behind the rest of the main loop:
  * Output tile = 64 tokens x 144 W rows; its two owners s = 0, 1 (two CTAs) each own one 72-row half. 128 CTAs, one
    per SM. CTA c: token tile tt = c % 4, s = (c / 4) % 2, W tile wt = c / 8; its partner is c + 4 (s = 0) / c - 4.
    The two CTAs of a TPC (c, c ^ 1) stream the same W tile (phase 1) / W half (phase 2) at the same k-block.
  * Phase 1: owner s accumulates the whole 64 x 144 tile (wgmma m64n144k16, A = x, B = W, both from shared memory,
    TMA 128B swizzle, 8-stage ring) over k-blocks [s P1, s P1 + P1).
  * Exchange: it stores the partner's half (FP32, fragment order, 18 KB) to the partner's L2 slot with st.relaxed.gpu
    and goes straight on. The slots hold a sentinel bit pattern (0xFFBADBAD, a signalling NaN that FP32 arithmetic
    never produces) between calls; the reader checks every 32-bit word, so no flag, fence or atomic is needed, and it
    writes the sentinel back after use (its partner writes the slot again only in the next call, after this kernel).
  * Phase 2: owner s continues its own 72-row half alone (m64n72k16, half the W stream) over k-blocks [2 P1, K/64);
    XD k-blocks before the end it issues the loads of the partner's partial (relaxed, L2), which land under the last
    wgmmas; after the loop it checks them (reloading until no word is the sentinel) and adds them.
  * Epilogue: BF16 tile [64 tokens][72] in shared memory (ring stage 0, every stage consumed), one TMA store (rows
    >= m clipped by the output tensor map).
  Every output = own phase 1 + own phase 2 + partner phase 1, FP32, fixed order: bitwise deterministic.

Measured on H200 (runpod1 GPU 4, cold L2, graph replay, 60 reps, raw us incl. graph cost; flush-subtracted in
parentheses): this kernel 19.3 (14.4) vs fork N's split-K 2 + post-loop reduce-scatter 21.3 (16.4) vs F.linear 22.9
(18.0); rel L2 vs an FP64 product 1.66e-3 (the BF16 output rounding), as both.

API (fork N's): packed = prepare_weights(W, m=256, out_dtypes=("bf16",)); y = gemm(x, packed, out_dtype=torch.bfloat16).
One launch per call, graph-capturable, no host sync; state across calls: the prepared weights (W repacked tile-major
[N/144][K/64][144][64], the same BF16 values) and the L2 exchange slots (sentinels between calls). Partners spin on
each other, so all 128 CTAs must be co-resident (one per SM): checked against the SM count at prepare time.
The PTX goes through the module-level _helper() (toolkit nvPTXCompiler through load_inline; an embedding file may
rebind it), else the driver JIT.
"""
import ctypes
import os
import sys
from dataclasses import dataclass

import torch

SENT = 0xFFBADBAD


@dataclass(frozen=True)
class Cfg:
    N: int = 2304
    K: int = 8192
    BW: int = 144      # W rows per output tile (phase-1 wgmma N); phase 2 runs BW / 2
    MT: int = 4        # token tiles of 64: m <= 64 MT
    NS: int = 8        # ring stages (stage = x 8 KB + W BW x 128 B)
    P1: int = 60       # phase-1 k-blocks per owner; phase 2 = K/64 - 2 P1 k-blocks
    XD: int = 4        # phase-2 k-blocks left when the partner partial's loads are issued

    @property
    def KB(self): return self.K // 64
    @property
    def L2(self): return self.KB - 2 * self.P1
    @property
    def BH(self): return self.BW // 2
    @property
    def NBH(self): return self.BH // 8
    @property
    def NT(self): return self.N // self.BW * self.MT
    @property
    def GRID(self): return 2 * self.NT
    @property
    def XT(self): return 64 * 128
    @property
    def ST(self): return self.XT + self.BW * 128
    @property
    def ST2(self): return self.XT + self.BH * 128
    @property
    def BAR(self): return self.NS * self.ST
    @property
    def SMEM(self): return self.BAR + 16 * self.NS + 64 + 1024
    @property
    def WS_FLOATS(self): return self.NT * 2 * self.BH * 64
    @property
    def name(self):
        return f"okc_qkv256_mx_n{self.N}_k{self.K}_bw{self.BW}_mt{self.MT}_s{self.NS}_p{self.P1}_x{self.XD}"

    def check(self):
        assert self.K % 64 == 0 and self.N % self.BW == 0 and self.BW % 16 == 0 and 16 <= self.BW <= 256
        assert self.MT % 2 == 0 and 1 <= self.P1 and 1 <= self.XD < self.L2
        assert self.ST % 1024 == 0 and self.ST2 % 1024 == 0 and self.SMEM <= 232448 and 64 * self.BH * 2 <= self.ST


def gen(c: Cfg) -> str:
    """PTX of one kernel: params (y, m, ws, wmap (BW-row box), hmap (BW/2-row box), xmap (64-row box), ymap)."""
    c.check()
    L, regs = [], {}

    def r(ty, *names):
        for n in names:
            regs[n] = ty

    def e(s):
        L.append("\t" + s)

    def lab(s):
        L.append(s + ":")

    NS, ST, XT, KB, P1, L2, BW, BH, NBH = c.NS, c.ST, c.XT, c.KB, c.P1, c.L2, c.BW, c.BH, c.NBH
    FULL, EMPTY = c.BAR, c.BAR + 8 * NS
    r(".b32", "%tx", "%warp", "%lane", "%wg", "%cid", "%sraw", "%sb", "%m", "%wt", "%tt", "%s", "%t", "%mt0", "%tmp")
    r(".b64", "%gy", "%gwm", "%ghm", "%gxm", "%gym", "%gws")
    r(".pred", "%pp", "%ps1")
    e("mov.u32 %tx, %tid.x;")
    e("shr.u32 %warp, %tx, 5;")
    e("and.b32 %lane, %tx, 31;")
    e("shr.u32 %wg, %tx, 7;")
    e("mov.u32 %cid, %ctaid.x;")
    e("mov.u32 %sraw, smem;")
    e("add.u32 %sb, %sraw, 1023;")
    e("and.b32 %sb, %sb, -1024;")
    for p, g in (("p_y", "%gy"), ("p_ws", "%gws")):
        e(f"ld.param.u64 {g}, [{p}];")
        e(f"cvta.to.global.u64 {g}, {g};")
    e("ld.param.u32 %m, [p_m];")
    for p, g in (("p_wmap", "%gwm"), ("p_hmap", "%ghm"), ("p_xmap", "%gxm"), ("p_ymap", "%gym")):
        e(f"mov.b64 {g}, {p};")
        e(f"cvta.param.u64 {g}, {g};")
    e(f"rem.u32 %tt, %cid, {c.MT};")
    e(f"div.u32 %s, %cid, {c.MT};")
    e("div.u32 %wt, %s, 2;")
    e("and.b32 %s, %s, 1;")
    e(f"mad.lo.u32 %t, %wt, {c.MT}, %tt;")          # output tile index (exchange slot)
    e("shl.b32 %mt0, %tt, 6;")
    e("setp.ne.u32 %ps1, %s, 0;")
    e("setp.ne.u32 %pp, %tx, 0;")
    e("@%pp bra INIT_DONE;")
    for s_ in range(NS):
        e(f"mbarrier.init.shared::cta.b64 [%sb+{FULL + 8 * s_}], 1;")
        e(f"mbarrier.init.shared::cta.b64 [%sb+{EMPTY + 8 * s_}], 128;")
    e("fence.mbarrier_init.release.cluster;")
    e("fence.proxy.async.shared::cta;")
    lab("INIT_DONE")
    e("bar.sync 0;")
    e("setp.ne.u32 %pp, %wg, 0;")
    e("@%pp bra CONSUMER;")

    # ---------------------------------------------------------------- producer: thread 0 issues every TMA load
    r(".b32", "%ps", "%pph", "%pfull", "%pdst", "%pk", "%pwr", "%pzero", "%pi")
    r(".pred", "%pwait", "%pwrap", "%plast")
    e("setp.ne.u32 %pp, %tx, 0;")
    e("@%pp bra PROD_DONE;")
    e("prefetch.tensormap [%gwm];")
    e("prefetch.tensormap [%ghm];")
    e("prefetch.tensormap [%gxm];")
    e("mov.u32 %pzero, 0;")
    e(f"mul.lo.u32 %pk, %s, {P1};")                 # phase-1 first k-block
    e(f"mad.lo.u32 %pwr, %wt, {KB}, %pk;")
    e(f"mul.lo.u32 %pwr, %pwr, {BW};")              # repacked W row of (wt, k)
    e("shl.b32 %pk, %pk, 6;")                       # x column
    e("mov.u32 %ps, 0;")
    e("mov.u32 %pph, 1;")

    def prod_loop(tag, n, nbytes, wmap):
        e("mov.u32 %pi, 0;")
        lab(f"P_LOOP{tag}")
        e("mad.lo.u32 %pfull, %ps, 8, %sb;")
        lab(f"P_WAIT{tag}")
        e(f"mbarrier.try_wait.parity.shared::cta.b64 %pwait, [%pfull+{EMPTY}], %pph;")
        e(f"@!%pwait bra P_WAIT{tag};")
        e(f"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%pfull+{FULL}], {nbytes};")
        e(f"mad.lo.u32 %pdst, %ps, {ST}, %sb;")
        e("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
          f"[%pdst], [%gxm, {{%pk, %mt0}}], [%pfull+{FULL}];")
        e(f"add.u32 %pdst, %pdst, {XT};")
        e("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
          f"[%pdst], [{wmap}, {{%pzero, %pwr}}], [%pfull+{FULL}];")
        e("add.u32 %pk, %pk, 64;")
        e(f"add.u32 %pwr, %pwr, {BW};")
        e("add.u32 %ps, %ps, 1;")
        e(f"setp.eq.u32 %pwrap, %ps, {NS};")
        e("@%pwrap mov.u32 %ps, 0;")
        e("@%pwrap xor.b32 %pph, %pph, 1;")
        e("add.u32 %pi, %pi, 1;")
        e(f"setp.lt.u32 %plast, %pi, {n};")
        e(f"@%plast bra P_LOOP{tag};")

    prod_loop("A", P1, ST, "%gwm")
    e(f"mov.u32 %pk, {2 * P1 * 64};")               # phase 2: k-blocks [2 P1, KB), W half s: row (wt KB + k) BW + s BH
    e(f"mad.lo.u32 %pwr, %wt, {KB}, {2 * P1};")
    e(f"mul.lo.u32 %pwr, %pwr, {BW};")
    e(f"mad.lo.u32 %pwr, %s, {BH}, %pwr;")
    prod_loop("B", L2, c.ST2, "%ghm")
    lab("PROD_DONE")
    e("ret;")

    # ---------------------------------------------------------------- consumers (warpgroup 1)
    lab("CONSUMER")
    for i in range(BW // 2):
        r(".f32", f"%d{i}")
        e(f"mov.f32 %d{i}, 0f00000000;")
    r(".b32", "%ci", "%cs", "%cph", "%cfull", "%ca", "%cb", "%cdh", "%cprev", "%ct")
    r(".b64", "%da", "%db", "%gp", "%gq")
    r(".pred", "%pt", "%cwait", "%cwrap", "%clast", "%cfirst")
    e("setp.eq.u32 %pt, %tx, %tx;")
    e("mov.u32 %cdh, 0x40000040;")                 # smem descriptor hi: SBO = 1024 B, 128B swizzle
    e("mov.u32 %cs, 0;")
    e("mov.u32 %cph, 0;")
    e(f"add.u32 %cprev, %sb, {EMPTY + 8 * (NS - 1)};")
    e("setp.eq.u32 %cfirst, %tx, %tx;")             # the first stage has no predecessor to release

    def cons_loop(tag, n, nacc, nbw):
        acc = "{" + ", ".join(f"%d{i}" for i in range(nacc)) + "}"
        e("mov.u32 %ci, 0;")
        lab(f"C_LOOP{tag}")
        e("mad.lo.u32 %cfull, %cs, 8, %sb;")
        lab(f"C_WAIT{tag}")
        e(f"mbarrier.try_wait.parity.shared::cta.b64 %cwait, [%cfull+{FULL}], %cph;")
        e(f"@!%cwait bra C_WAIT{tag};")
        e(f"mad.lo.u32 %ca, %cs, {ST}, %sb;")      # A = x tile (64 tokens)
        e(f"add.u32 %cb, %ca, {XT};")              # B = W tile (nbw rows)
        e("shr.u32 %ca, %ca, 4;")
        e("shr.u32 %cb, %cb, 4;")
        e("or.b32 %ca, %ca, 0x10000;")
        e("or.b32 %cb, %cb, 0x10000;")
        e("wgmma.fence.sync.aligned;")
        for kk in range(4):
            e("mov.b64 %da, {%ca, %cdh};")
            e("mov.b64 %db, {%cb, %cdh};")
            e(f"wgmma.mma_async.sync.aligned.m64n{nbw}k16.f32.bf16.bf16 {acc}, %da, %db, %pt, 1, 1, 0, 0;")
            if kk < 3:
                e("add.u32 %ca, %ca, 2;")              # +32 B along K inside the 128B-swizzled row
                e("add.u32 %cb, %cb, 2;")
        e("wgmma.commit_group.sync.aligned;")
        e("wgmma.wait_group.sync.aligned 1;")
        e("@!%cfirst mbarrier.arrive.shared::cta.b64 _, [%cprev];")
        e("setp.ne.u32 %cfirst, %tx, %tx;")
        e(f"add.u32 %cprev, %cfull, {EMPTY};")
        e("add.u32 %ci, %ci, 1;")
        e("add.u32 %cs, %cs, 1;")
        e(f"setp.eq.u32 %cwrap, %cs, {NS};")
        e("@%cwrap mov.u32 %cs, 0;")
        e("@%cwrap xor.b32 %cph, %cph, 1;")
        e(f"setp.lt.u32 %clast, %ci, {n};")
        e(f"@%clast bra C_LOOP{tag};")

    cons_loop("A", P1, BW // 2, BW)
    e("wgmma.wait_group.sync.aligned 0;")
    # send the partner's half (fragment order): ws[((t * 2 + (1 - s)) * NBH + jj) * 128 + thread] float4
    e("sub.u32 %ct, %tx, 128;")
    e("mul.lo.u32 %tmp, %t, 2;")
    e("add.u32 %tmp, %tmp, 1;")
    e("sub.u32 %tmp, %tmp, %s;")
    e(f"mul.lo.u32 %tmp, %tmp, {NBH * 128};")
    e("add.u32 %tmp, %tmp, %ct;")
    e("mul.wide.u32 %gp, %tmp, 16;")
    e("add.u64 %gp, %gws, %gp;")
    e("@%ps1 bra SEND1;")
    for jj in range(NBH):                           # s = 0 owns blocks [0, NBH): send [NBH, 2 NBH)
        j = NBH + jj
        e(f"st.relaxed.gpu.global.v4.f32 [%gp+{jj * 2048}], {{%d{4 * j}, %d{4 * j + 1}, %d{4 * j + 2}, %d{4 * j + 3}}};")
    e("bra.uni SENT;")
    lab("SEND1")
    for jj in range(NBH):                           # s = 1 owns blocks [NBH, 2 NBH): send [0, NBH)
        j = jj
        e(f"st.relaxed.gpu.global.v4.f32 [%gp+{jj * 2048}], {{%d{4 * j}, %d{4 * j + 1}, %d{4 * j + 2}, %d{4 * j + 3}}};")
    for i in range(BH // 2):                        # and move its own half into d0.. (phase 2 runs on d0..)
        e(f"mov.f32 %d{i}, %d{BH // 2 + i};")
    lab("SENT")
    cons_loop("B", L2 - c.XD, BH // 2, BH)
    # the partner's partial: issue its loads now (they land under the last XD k-blocks' wgmmas)
    e("mul.lo.u32 %tmp, %t, 2;")
    e("add.u32 %tmp, %tmp, %s;")
    e(f"mul.lo.u32 %tmp, %tmp, {NBH * 128};")
    e("add.u32 %tmp, %tmp, %ct;")
    e("mul.wide.u32 %gq, %tmp, 16;")
    e("add.u64 %gq, %gws, %gq;")
    for jj in range(NBH):
        r(".f32", f"%rw{jj}_0", f"%rw{jj}_1", f"%rw{jj}_2", f"%rw{jj}_3")
        e(f"ld.relaxed.gpu.global.v4.f32 {{%rw{jj}_0, %rw{jj}_1, %rw{jj}_2, %rw{jj}_3}}, [%gq+{jj * 2048}];")
    cons_loop("C", c.XD, BH // 2, BH)
    e("wgmma.wait_group.sync.aligned 0;")
    # every word must differ from SENT (32-bit words are single-copy atomic); else reload all and check again
    r(".b32", "%xbad", "%xb1", "%xs")
    r(".pred", "%pbad")
    lab("X_CHECK")
    e("mov.u32 %xbad, 0;")
    for jj in range(NBH):
        for q in range(4):
            e(f"mov.b32 %xb1, %rw{jj}_{q};")
            e(f"set.eq.u32.b32 %xb1, %xb1, 0x{SENT:08X};")
            e("or.b32 %xbad, %xbad, %xb1;")
    e("setp.ne.u32 %pbad, %xbad, 0;")
    e("@!%pbad bra X_OK;")
    for jj in range(NBH):
        e(f"ld.relaxed.gpu.global.v4.f32 {{%rw{jj}_0, %rw{jj}_1, %rw{jj}_2, %rw{jj}_3}}, [%gq+{jj * 2048}];")
    e("bra.uni X_CHECK;")
    lab("X_OK")
    e(f"mov.u32 %xs, 0x{SENT:08X};")               # reset this CTA's slot for the next call
    for jj in range(NBH):
        e(f"st.global.v4.b32 [%gq+{jj * 2048}], {{%xs, %xs, %xs, %xs}};")
    for jj in range(NBH):
        for q in range(4):
            e(f"add.f32 %d{4 * jj + q}, %d{4 * jj + q}, %rw{jj}_{q};")
    # epilogue: [64 tokens][BH] BF16 tile at ring stage 0, row bytes 2 BH (bank-conflict free for the fragment
    # pattern: thread (warp q, lane l) holds tokens q*16 + l/4 (+8), columns 8j + 2(l%4) (+1)), then one TMA store
    RB = 2 * BH
    r(".b32", "%oa", "%oq", "%ox0", "%ox1", "%oc0")
    r(".pred", "%po0")
    e("and.b32 %oq, %warp, 3;")
    e("shr.u32 %oa, %lane, 2;")
    e("mad.lo.u32 %oa, %oq, 16, %oa;")
    e(f"mul.lo.u32 %oa, %oa, {RB};")
    e("and.b32 %oq, %lane, 3;")
    e("mad.lo.u32 %oa, %oq, 4, %oa;")
    e("add.u32 %oa, %oa, %sb;")
    for j in range(NBH):
        e(f"cvt.rn.bf16x2.f32 %ox0, %d{4 * j + 1}, %d{4 * j};")
        e(f"cvt.rn.bf16x2.f32 %ox1, %d{4 * j + 3}, %d{4 * j + 2};")
        e(f"st.shared.b32 [%oa+{j * 16}], %ox0;")
        e(f"st.shared.b32 [%oa+{8 * RB + j * 16}], %ox1;")
    e("fence.proxy.async.shared::cta;")
    e("bar.sync 1, 128;")
    e("setp.ne.u32 %po0, %tx, 128;")
    e("@%po0 bra EPI_DONE;")
    e(f"mul.lo.u32 %oc0, %wt, {BW};")
    e(f"mad.lo.u32 %oc0, %s, {BH}, %oc0;")
    e("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%gym, {%oc0, %mt0}], [%sb];")
    e("cp.async.bulk.commit_group;")
    e("cp.async.bulk.wait_group.read 0;")
    lab("EPI_DONE")
    e("ret;")

    head = [".version 8.1", ".target sm_90a", ".address_size 64", "",
            ".extern .shared .align 1024 .b8 smem[];", "",
            f".visible .entry {c.name}(",
            "\t.param .u64 p_y, .param .u32 p_m, .param .u64 p_ws,",
            "\t.param .align 64 .b8 p_wmap[128], .param .align 64 .b8 p_hmap[128], .param .align 64 .b8 p_xmap[128],",
            "\t.param .align 64 .b8 p_ymap[128]", ")", ".maxntid 256, 1, 1", "{"]
    decl = [f"\t.reg {ty} {nm};" for nm, ty in regs.items()]
    return "\n".join(head + decl + L + ["}", ""])


# ---------------------------------------------------------------------------------------------- compile and launch
_PTXC_SRC = r"""
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <nvPTXCompiler.h>
#include <stdexcept>
#include <string>
#include <vector>
static pybind11::tuple ptx_to_cubin(const std::string& ptx, const std::vector<std::string>& options) {
  nvPTXCompilerHandle h = nullptr;
  if (nvPTXCompilerCreate(&h, ptx.size(), ptx.c_str()) != NVPTXCOMPILE_SUCCESS)
    throw std::runtime_error("nvPTXCompilerCreate failed");
  std::vector<const char*> opts;
  for (const auto& o : options) opts.push_back(o.c_str());
  if (nvPTXCompilerCompile(h, (int)opts.size(), opts.data()) != NVPTXCOMPILE_SUCCESS) {
    size_t n = 0;
    nvPTXCompilerGetErrorLogSize(h, &n);
    std::string log(n, '\0');
    if (n) nvPTXCompilerGetErrorLog(h, &log[0]);
    nvPTXCompilerDestroy(&h);
    throw std::runtime_error("nvPTXCompilerCompile failed: " + log);
  }
  size_t n = 0;
  nvPTXCompilerGetCompiledProgramSize(h, &n);
  std::string out(n, '\0');
  nvPTXCompilerGetCompiledProgram(h, &out[0]);
  nvPTXCompilerGetInfoLogSize(h, &n);
  std::string info(n, '\0');
  if (n) nvPTXCompilerGetInfoLog(h, &info[0]);
  nvPTXCompilerDestroy(&h);
  return pybind11::make_tuple(pybind11::bytes(out), info);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("ptx_to_cubin", &ptx_to_cubin); }
"""
_HELPER = None
COMPILE_LOG = {}


def _helper():
    """Toolkit nvPTXCompiler through load_inline (the same source and name as fork N's helper, so the build is shared).
    An embedding file may rebind this name to its own helper with the same ptx_to_cubin(ptx, options) interface."""
    global _HELPER
    if _HELPER is None:
        from torch.utils.cpp_extension import CUDA_HOME, load_inline
        if CUDA_HOME is None:
            raise RuntimeError("no CUDA toolkit")
        libs = [d for d in (os.path.join(CUDA_HOME, "lib64"), os.path.join(CUDA_HOME, "targets", "x86_64-linux", "lib"))
                if os.path.exists(os.path.join(d, "libnvptxcompiler_static.a"))]
        if not libs:
            raise RuntimeError("libnvptxcompiler_static.a not found under " + CUDA_HOME)
        _HELPER = load_inline(name="okc_bf16_n256_ptxc_v1", cpp_sources=_PTXC_SRC, functions=None,
                              extra_include_paths=[os.path.join(CUDA_HOME, "include")],
                              extra_ldflags=["-L" + libs[0], "-lnvptxcompiler_static", "-lpthread"], with_cuda=False,
                              no_implicit_headers=True, verbose=False)
    return _HELPER


class _Driver:
    def __init__(self):
        lib = ctypes.CDLL("libcuda.so.1")
        vp, ci, cu, u64, u32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint, ctypes.c_uint64, ctypes.c_uint32

        def fn(name, argtypes):
            f = getattr(lib, name)
            f.restype, f.argtypes = ci, argtypes
            return f
        self.cuModuleLoadData = fn("cuModuleLoadData", [ctypes.POINTER(vp), ctypes.c_char_p])
        self.cuModuleGetFunction = fn("cuModuleGetFunction", [ctypes.POINTER(vp), vp, ctypes.c_char_p])
        self.cuFuncSetAttribute = fn("cuFuncSetAttribute", [vp, ci, ci])
        self.cuFuncGetAttribute = fn("cuFuncGetAttribute", [ctypes.POINTER(ci), ci, vp])
        self.cuLaunchKernel = fn("cuLaunchKernel", [vp, cu, cu, cu, cu, cu, cu, cu, vp, ctypes.POINTER(vp),
                                                    ctypes.POINTER(vp)])
        self.cuTensorMapEncodeTiled = fn("cuTensorMapEncodeTiled", [vp, ci, cu, vp, ctypes.POINTER(u64),
                                                                    ctypes.POINTER(u64), ctypes.POINTER(u32),
                                                                    ctypes.POINTER(u32), ci, ci, ci, ci])
        self.cuGetErrorName = fn("cuGetErrorName", [ci, ctypes.POINTER(ctypes.c_char_p)])

    def check(self, r, what):
        if r:
            s = ctypes.c_char_p()
            self.cuGetErrorName(r, ctypes.byref(s))
            raise RuntimeError(f"{what}: CUDA driver error {r} ({(s.value or b'?').decode()})")


_DRV = None


def _drv():
    global _DRV
    if _DRV is None:
        torch.zeros(1, device="cuda")              # the primary context is current on this thread
        _DRV = _Driver()
    return _DRV


class _TensorMap:
    """CUtensorMap for a row-major bf16 [rows, cols] tensor: box [box_rows x box_cols], swizzle 3 = 128B / 0 = none,
    reads past the end are zero, stores past the end are clipped."""

    def __init__(self, t, box_rows, box_cols=64, swizzle=3):
        rows, cols = t.shape
        self._buf = ctypes.create_string_buffer(128 + 64)
        self.addr = (ctypes.addressof(self._buf) + 63) & ~63
        # dtype BFLOAT16 = 9, interleave none, L2 promotion 256B = 3, OOB fill none (zeros)
        _drv().check(_drv().cuTensorMapEncodeTiled(
            ctypes.c_void_p(self.addr), 9, 2, ctypes.c_void_p(t.data_ptr()), (ctypes.c_uint64 * 2)(cols, rows),
            (ctypes.c_uint64 * 1)(cols * 2), (ctypes.c_uint32 * 2)(box_cols, box_rows), (ctypes.c_uint32 * 2)(1, 1),
            0, swizzle, 3, 0), "cuTensorMapEncodeTiled")


_FUNCS = {}


def _function(c: Cfg):
    """Compile (once per config and process) and return (CUfunction, module, registers)."""
    f = _FUNCS.get(c)
    if f is not None:
        return f
    d = _drv()
    ptx = gen(c)
    try:
        major, minor = torch.cuda.get_device_capability()
        image, info = _helper().ptx_to_cubin(ptx, [f"--gpu-name=sm_{major}{minor}a", "-O3"])
        COMPILE_LOG[c.name] = ("nvPTXCompiler", info)
    except Exception as ex:   # noqa: BLE001 - no toolkit library / build failure: the driver JIT compiles the PTX
        image = ptx.encode() + b"\0"
        COMPILE_LOG[c.name] = ("driver JIT", str(ex)[:300])
    mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
    d.check(d.cuModuleLoadData(ctypes.byref(mod), image), f"cuModuleLoadData {c.name}")
    d.check(d.cuModuleGetFunction(ctypes.byref(fn), mod, c.name.encode()), f"cuModuleGetFunction {c.name}")
    d.check(d.cuFuncSetAttribute(fn, 8, c.SMEM), "max dynamic smem")        # MAX_DYNAMIC_SHARED_SIZE_BYTES
    nr = ctypes.c_int()
    d.cuFuncGetAttribute(ctypes.byref(nr), 4, fn)                            # NUM_REGS
    _FUNCS[c] = (fn, mod, nr.value)
    return _FUNCS[c]


CONFIGS = {(2304, 8192): dict(P1=60, XD=4)}       # qkv_gate, 128 < m <= 256


class Packed:
    """Prepared qkv weights: W repacked tile-major (the same BF16 values), its two TMA maps, the L2 exchange slots and
    the compiled kernel."""

    def __init__(self, w, cfg):
        self.N, self.K = w.shape
        self.cfg = c = Cfg(N=self.N, K=self.K, **cfg)
        c.check()
        nsm = torch.cuda.get_device_properties(w.device).multi_processor_count
        assert nsm >= c.GRID, f"{c.GRID} CTAs need {c.GRID} SMs (one CTA per SM), the device has {nsm}"
        self.w = (w.contiguous().view(self.N // c.BW, c.BW, self.K // 64, 64).permute(0, 2, 1, 3).contiguous()
                  .view(-1, 64))
        self.wmap = _TensorMap(self.w, c.BW)
        self.hmap = _TensorMap(self.w, c.BH)
        self.ws = torch.empty(c.WS_FLOATS, dtype=torch.float32, device=w.device)
        self.ws.view(torch.int32).fill_(SENT - (1 << 32))     # every slot starts as the sentinel
        self.fn = _function(c)


def prepare_weights(w, cfg=None, out_dtypes=("bf16",), m=256):
    """W [N, K] bf16 -> Packed (cfg: dict of Cfg fields; default CONFIGS[(N, K)], for 128 < m <= 256). BF16 output
    only."""
    assert w.dtype == torch.bfloat16 and w.dim() == 2 and w.is_cuda
    assert tuple(out_dtypes) == ("bf16",), "BF16 output only"
    if cfg is None:
        assert 128 < m <= 256, f"no config for m = {m}"
        cfg = CONFIGS.get(tuple(w.shape))
        assert cfg is not None, f"no tuned config for {tuple(w.shape)}"
    return Packed(w, cfg)


def gemm(x, p: Packed, out=None, out_dtype=torch.bfloat16):
    """y = x @ W^T for x [M, K] bf16 contiguous (M <= 256), FP32 accumulation, BF16 out; one kernel launch on the
    current stream."""
    m, k = x.shape
    c = p.cfg
    assert out_dtype == torch.bfloat16 and k == p.K and x.dtype == torch.bfloat16 and m <= 64 * c.MT
    assert x.is_contiguous()
    fn = p.fn[0]
    y = out if out is not None else torch.empty((m, p.N), dtype=torch.bfloat16, device=x.device)
    assert y.is_contiguous() and y.shape == (m, p.N) and y.dtype == torch.bfloat16
    if m == 0:
        return y
    xmap = _TensorMap(x, 64)
    ymap = _TensorMap(y, 64, c.BH, 0)
    args = [ctypes.c_uint64(y.data_ptr()), ctypes.c_uint32(m), ctypes.c_uint64(p.ws.data_ptr())]
    ptrs = (ctypes.c_void_p * 7)(*[ctypes.addressof(a) for a in args], p.wmap.addr, p.hmap.addr, xmap.addr, ymap.addr)
    _drv().check(_drv().cuLaunchKernel(fn, c.GRID, 1, 1, 256, 1, 1, c.SMEM,
                                       ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), ptrs, None),
                 "cuLaunchKernel")
    return y


def supported(n, k, m):
    return 128 < m <= 256 and (n, k) in CONFIGS


if __name__ == "__main__":   # self-check: python okc_qkv256_mx.py
    torch.manual_seed(0)
    w = (torch.randn(2304, 8192, device="cuda") / 8192 ** 0.5).to(torch.bfloat16)
    p = prepare_weights(w)
    for m in (129, 200, 256):
        x = torch.randn(m, 8192, device="cuda").to(torch.bfloat16)
        ref = x.double() @ w.double().t()
        y, y2 = gemm(x, p), gemm(x, p)
        torch.cuda.synchronize()
        err = ((y.double() - ref).norm() / ref.norm()).item()
        print(f"m={m} rel err {err:.3e} bitwise repeat {torch.equal(y, y2)}", file=sys.stderr)
        assert err < 5e-3 and torch.equal(y, y2)
'''


def _qx_prepare(weights, state):
    """Load the embedded qkv256 module in a private namespace, repack qkv_gate and check the kernel against an FP64
    product and for bitwise repeats. Any failure leaves the route out."""
    state.pop("qx", None)
    w = weights.get("qkv_gate")
    if not (USE_QX and state.get("sm90")) or w is None:
        return
    try:
        import hashlib
        if hashlib.sha256(_QX_SRC.encode()).hexdigest() != _QX_SHA256:
            raise RuntimeError("embedded module source does not match its SHA-256")
        ns = {"__name__": "okc_bf16_qx_qkv256"}
        exec(compile(_QX_SRC, "<okc_qkv256_mx.py, sha256 9b775246>", "exec"), ns)
        ns["_helper"] = _ptxc_module
        n, k = w.shape
        if not ns["supported"](n, k, 256):
            raise RuntimeError(f"no config for {tuple(w.shape)}")
        packed = ns["prepare_weights"](w, m=256)
        gemm = ns["gemm"]
        g = torch.Generator(device=w.device)
        g.manual_seed(QX_SELFTEST_SEED)
        wd = w.double()
        errs = []
        for m in QX_SELFTEST_M:
            x = torch.randn(m, k, device=w.device, generator=g).to(torch.bfloat16)
            y1 = gemm(x, packed)
            y2 = gemm(x, packed)
            ref = x.double() @ wd.T
            err = ((y1.double() - ref).norm() / ref.norm()).item()
            if not err < 5e-3:
                raise RuntimeError(f"m={m}: relative L2 {err:.3e} against FP64 >= 5e-3")
            if not torch.equal(y1, y2):
                raise RuntimeError(f"m={m}: two calls differ")
            errs.append(err)
        del wd
        state["qx"] = (gemm, packed)
        how = ns["COMPILE_LOG"].get(packed.cfg.name, ("?",))[0]
        print(f"[okc] qx qkv_gate m 129..256: {how}, {packed.fn[2]} registers; relative L2 against FP64 "
              + ", ".join(f"m={m} {e:.2e}" for m, e in zip(QX_SELFTEST_M, errs)) + "; bitwise repeats equal",
              file=sys.stderr)
    except Exception as e:   # noqa: BLE001 - qkv_gate keeps its other routes
        state.pop("qx", None)
        print(f"[okc] qx: {type(e).__name__}: {str(e)[:200]} -> route off", file=sys.stderr)


def _run_qx(x, layer, m, n, k, state):
    gemm, packed = state["qx"]
    return gemm(x, packed)




# ------------------------------------------------------------------- bf16-port: w12s, unpooler m 17..32 (12-bit, RS-wgmma)
# w12s.py: our own hand-written PTX generator (bf16-port, booth-algo, 2026-11-01; per-thread A-fragment layout of tail16's
# u12r, booth-algo). y = x @ W^T with W in a lossless 12-bit code (low byte + 4-bit sign / exponent-window code; the
# ~1e-4 weights outside the window are patched exactly into the decoded registers, so every MMA multiplies the true BF16
# weight): 64-row tiles, RS-wgmma m64n32k16 (A = decoded W, B = the x tile from TMA), two consumer warpgroups taking
# alternate ring stages, escape-balanced 8-row groups. FP32 accumulation, one BF16 rounding. H200, judge-like raw us,
# unpooler m = 32: 18.66 against 18.90-19.03 for sk2 (same run). The module is embedded verbatim as _W12S_SRC (checked
# against its SHA-256) and runs in a private namespace dict (no module object, nothing in sys.modules). _w12s_prepare
# checks it against an FP64 product at m = 17, 24 and 32 and for bitwise repeats; any failure leaves the route out.
# Offered to the autotuner as route 'w12s' (kept only where faster).
USE_W12S = True
W12S_ROUTES = {("unpooler", 32): dict(BN=32, S=1, NWGC=2, KPW=1, NS=12, ALT=1, BAL=1, EP=1, E=64)}
W12S_SELFTEST_M = (17, 24, 32)
W12S_SELFTEST_SEED = 20261101
_W12S_SHA256 = "e819044388c176ec42efe630d7d881ab41350cf1090265bb6d6234e100f6ce28"
_W12S_SRC = r'''"""w12s: lossless 12-bit BF16 GEMM for m <= 32 tokens on H200 (sm_90a), RS-wgmma. Our own hand-written PTX generator.

bf16-port (booth-algo), 2026-11-01. y[m, N] = x[m, K] @ W[N, K]^T, BF16 in, FP32 accumulation, BF16 out.

Weights: the BF16 W in a lossless 12-bit code, packed once (prepare): per weight its low byte and a 4-bit code
(sign << 3 | e71 - base) of the top seven exponent bits e71 inside an 8-value window [base, base + 7] chosen per
matrix; weights outside the window (escapes, ~1e-4) keep their exact BF16 bits in a per-tile table and are patched
into the decoded registers, so every MMA multiplies the exact BF16 weight. The per-thread fragment layout of a
64 x 64 block is the RS layout of tail16's u12r (booth-algo, 2026-11-01): thread ct = 32 w + l of the consumer
warpgroup holds, for k16 step s and slot j = 0..7, row 16 w + l / 4 + 8 ((j / 2) % 2), column
16 s + 2 (l % 4) + j % 2 + 8 (j / 4): lows A (steps 0-1) [128 thr][16 B] | lows B (steps 2-3) [128][16 B] |
codes [128][16 B] (word s; byte b: low nibble = slot b, high nibble = slot 4 + b) = 6144 B per block.

Kernel (swap-AB): CTA (tile, rank) owns 64 W rows and the k-blocks [rank * KB / S, (rank + 1) * KB / S).
  * warp 4 * NWGC, lane 0 = producer: the tile's escape table (one bulk copy), then per ring stage KS = NWGC x tiles
    (TMA 2-D boxes [64 k x BN tokens], 128B swizzle, rows >= m zero-filled) and the stage's KS weight blocks
    (one contiguous bulk copy: the stream is stage-major, so at any moment the grid reads one contiguous region).
  * NWGC consumer warpgroups; warpgroup g takes k-block g of every stage: 3 x LDS.128, decode (8 ALU + 4 PRMT per
    8 weights) into one of two A register sets, exact escape patches, 4 x wgmma.m64nBNk16 RS (B = the x tile in smem),
    commit, wait_group 1, then each warp releases the previous stage's slot (one arrive per warp).
  * end: warpgroup 1's FP32 partial goes to warpgroup 0 through smem; with S > 1 (a cluster of S CTAs) every rank's
    partial goes to rank 0 through distributed shared memory, added in rank order (deterministic); rank 0 converts to
    BF16 once and stores rows of 128 B per token.
"""
import ctypes
import struct
from dataclasses import dataclass

import torch

_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
_CU_FUNC_ATTRIBUTE_NUM_REGS = 4
_CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3
_CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION = 4
_CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, _CU_TENSOR_MAP_SWIZZLE_128B, _CU_TENSOR_MAP_L2_PROMOTION_L2_256B = 9, 3, 3
BLK = 6144   # bytes of one 64 x 64 weight block in the 12-bit code


@dataclass(frozen=True)
class W12Cfg:
    N: int            # W rows
    K: int
    BN: int = 32      # token tile = wgmma N (8, 16, 32); m <= BN
    S: int = 1        # split-K = cluster size
    NWGC: int = 2     # consumer warpgroups
    KPW: int = 2      # k-blocks per warpgroup per ring stage (stage = NWGC * KPW blocks)
    NS: int = 5       # ring stages
    E: int = 64       # escape-table capacity per tile (entries)
    ALT: int = 0      # 1: warpgroup g takes whole stages g, g + NWGC, ... (stage = KPW blocks) instead of block g of
                      # every stage: the warpgroups' decode bursts interleave instead of coinciding
    BAL: int = 1      # 1: balance escapes across row tiles (8-row groups dealt by escape count; stores through a map)
    EP: int = 1       # escape patch: 0 = every thread runs the 16-way predicated patch; 1 = owner thread only (brx.idx)
    PROBE: int = 0    # timing probes (wrong outputs): 2 = no wgmma; 3 = no decode, no wgmma; 5 = no weight LDS
    STAMP: int = 0    # diagnostics: 1 = %globaltimer per CTA (entry, first data, loop end, exit, smid) into p_dbg;
                      # 2 = also per-stage clock64 (before / after the ring wait, before the wgmma, after the release)

    @property
    def KS(self): return self.KPW if self.ALT else self.NWGC * self.KPW
    @property
    def KB(self): return self.K // 64
    @property
    def T(self): return self.N // 64
    @property
    def G(self): return self.T * self.S
    @property
    def NKB(self): return self.KB // self.S
    @property
    def NST(self): return self.NKB // self.KS
    @property
    def XTB(self): return self.BN * 128
    @property
    def ST(self): return self.KS * (self.XTB + BLK)
    @property
    def NA(self): return self.BN // 2
    @property
    def THREADS(self): return 128 * self.NWGC + 32
    @property
    def ETB(self): return ((self.E + 1) * 8 + (32 if self.BAL else 0) + 15) // 16 * 16
    @property
    def GMAP(self): return (self.E + 1) * 8                      # byte offset of the 8-group row map in the table
    @property
    def BAR(self): return self.NS * self.ST
    @property
    def ETAB(self): return self.BAR + 16 * self.NS + 16
    @property
    def MRG(self): return self.ETAB + self.ETB
    @property
    def PART(self): return 128 * self.NA * 4                  # one warpgroup's FP32 partial tile
    @property
    def MRG2(self): return self.MRG + (self.NWGC - 1) * self.PART
    @property
    def SMEM(self): return self.MRG2 + (self.S - 1) * self.PART + 1024
    @property
    def name(self):
        return (f"okc_w12s_n{self.N}_k{self.K}_bn{self.BN}_s{self.S}_w{self.NWGC}x{self.KPW}_ns{self.NS}_e{self.E}"
                + ("_alt" if self.ALT else "") + ("_b" if self.BAL else "") + (f"_ep{self.EP}" if self.EP != 1 else "")
                + (f"_p{self.PROBE}" if self.PROBE else "") + (f"_ts{self.STAMP}" if self.STAMP else ""))

    def check(self):
        assert self.BN in (8, 16, 32) and self.N % 64 == 0 and self.K % 64 == 0 and self.NWGC in (1, 2, 3, 4)
        assert self.KPW in (1, 2) and self.KB % (self.S * self.KS) == 0 and self.NST >= 1 and self.NS >= 2
        assert 1 <= self.S <= 8 and self.SMEM <= 232448 and (not self.ALT or self.NWGC <= self.NS)


def w12s_gen(c: W12Cfg) -> str:
    """PTX of one kernel: params (y, m, w, esc, base4, xmap[, dbg])."""
    c.check()
    L, regs = [], {}

    def r(ty, *names):
        for nm in names:
            regs[nm] = ty

    def e(s):
        L.append("\t" + s)

    def lab(s):
        L.append(s + ":")

    NS, ST, KS, NA, S, KPW = c.NS, c.ST, c.KS, c.NA, c.S, c.KPW
    FULL, EMPTY, EBAR = c.BAR, c.BAR + 8 * NS, c.BAR + 16 * NS
    PW = 4 * c.NWGC                                   # producer warp

    def stamp(i, pred="%pts"):
        if c.STAMP:
            e("mov.u64 %tsv, %globaltimer;")
            e(f"@{pred} st.global.u64 [%tsa+{8 * i}], %tsv;")

    r(".b32", "%tx", "%warp", "%lane", "%cid", "%tile", "%rank", "%sraw", "%sb", "%m", "%base4", "%t0", "%t1")
    r(".b64", "%gy", "%gw", "%gesc", "%gxm", "%a64")
    r(".pred", "%p0", "%p1")
    e("mov.u32 %tx, %tid.x;")
    if c.STAMP:
        r(".b64", "%tsv", "%tsa")
        r(".pred", "%pts")
        r(".b32", "%tsm")
        e("ld.param.u64 %tsa, [p_dbg];")
        e("cvta.to.global.u64 %tsa, %tsa;")
        e("mov.u32 %tsm, %ctaid.x;")
        e("mul.wide.u32 %tsv, %tsm, 64;")
        e("add.u64 %tsa, %tsa, %tsv;")
        e("setp.eq.u32 %pts, %tx, 0;")
        if c.STAMP == 2:
            r(".b64", "%tsb", "%tsq")
            e("ld.param.u64 %tsb, [p_dbg];")
            e("cvta.to.global.u64 %tsb, %tsb;")
            e(f"add.u64 %tsb, %tsb, {c.G * 64};")
            e(f"mul.wide.u32 %tsq, %tsm, {c.NST * 32};")
            e("add.u64 %tsb, %tsb, %tsq;")
        stamp(0)
        e("mov.u64 %tsv, %clock64;")
        e("@%pts st.global.u64 [%tsa+40], %tsv;")
        e("mov.u32 %tsm, %smid;")
        e("cvt.u64.u32 %tsv, %tsm;")
        e("@%pts st.global.u64 [%tsa+32], %tsv;")
    e("shr.u32 %warp, %tx, 5;")
    e("and.b32 %lane, %tx, 31;")
    e("mov.u32 %cid, %ctaid.x;")
    if S > 1:
        e(f"div.u32 %tile, %cid, {S};")
        e(f"rem.u32 %rank, %cid, {S};")
    else:
        e("mov.u32 %tile, %cid;")
        e("mov.u32 %rank, 0;")
    e("mov.u32 %sraw, smem;")
    e("add.u32 %sb, %sraw, 1023;")
    e("and.b32 %sb, %sb, -1024;")
    for g, pn in (("gy", "p_y"), ("gw", "p_w"), ("gesc", "p_esc")):
        e(f"ld.param.u64 %{g}, [{pn}];")
        e(f"cvta.to.global.u64 %{g}, %{g};")
    e("ld.param.u32 %m, [p_m];")
    e("ld.param.u32 %base4, [p_base4];")
    e("mov.b64 %gxm, p_xmap;")
    e("cvta.param.u64 %gxm, %gxm;")
    e("setp.ne.u32 %p0, %tx, 0;")
    e("@%p0 bra INIT_DONE;")
    for s_ in range(NS):
        e(f"mbarrier.init.shared::cta.b64 [%sb+{FULL + 8 * s_}], 1;")
        e(f"mbarrier.init.shared::cta.b64 [%sb+{EMPTY + 8 * s_}], {4 if c.ALT else 4 * c.NWGC};")
    e(f"mbarrier.init.shared::cta.b64 [%sb+{EBAR}], 1;")
    e("fence.mbarrier_init.release.cluster;")
    e("fence.proxy.async.shared::cta;")
    lab("INIT_DONE")
    e("bar.sync 0;")
    e(f"setp.lt.u32 %p0, %warp, {PW};")
    e("@%p0 bra CONSUMER;")

    # ------------------------------------------------------------------ producer (warp PW, lane 0)
    r(".b32", "%ps", "%pph", "%pfull", "%pdst", "%pk", "%pi")
    r(".b64", "%psrc", "%ppol")
    r(".pred", "%pw", "%pwrap", "%plast")
    e("setp.ne.u32 %p0, %lane, 0;")
    e("@%p0 bra PROD_DONE;")
    e("prefetch.tensormap [%gxm];")
    e("createpolicy.fractional.L2::evict_first.b64 %ppol, 1.0;")
    e(f"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%sb+{EBAR}], {c.ETB};")
    e(f"mul.wide.u32 %a64, %cid, {c.ETB};")                  # this CTA's own table (its rank's k-blocks)
    e("add.u64 %a64, %gesc, %a64;")
    e(f"add.u32 %t0, %sb, {c.ETAB};")
    e(f"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%t0], [%a64], {c.ETB}, [%sb+{EBAR}];")
    e(f"mul.wide.u32 %psrc, %cid, {KS * BLK};")
    e("add.u64 %psrc, %gw, %psrc;")
    e(f"mul.lo.u32 %pk, %rank, {c.NKB * 64};")
    e("mov.u32 %ps, 0;")
    e("mov.u32 %pph, 1;")
    e("mov.u32 %pi, 0;")
    lab("P_LOOP")
    e("mad.lo.u32 %pfull, %ps, 8, %sb;")
    lab("P_WAIT")
    e(f"mbarrier.try_wait.parity.shared::cta.b64 %pw, [%pfull+{EMPTY}], %pph;")
    e("@!%pw bra P_WAIT;")
    e(f"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%pfull+{FULL}], {ST};")
    e(f"mad.lo.u32 %pdst, %ps, {ST}, %sb;")
    e(f"add.u32 %t1, %pdst, {KS * c.XTB};")
    e("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      f"[%t1], [%psrc], {KS * BLK}, [%pfull+{FULL}], %ppol;")
    for i in range(KS):
        e(f"add.u32 %t0, %pk, {64 * i};")
        e(f"add.u32 %t1, %pdst, {i * c.XTB};")
        e("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
          f"[%t1], [%gxm, {{%t0, 0}}], [%pfull+{FULL}];")
    e(f"add.u32 %pk, %pk, {64 * KS};")
    e(f"add.u64 %psrc, %psrc, {c.G * KS * BLK};")
    e("add.u32 %ps, %ps, 1;")
    e(f"setp.eq.u32 %pwrap, %ps, {NS};")
    e("@%pwrap mov.u32 %ps, 0;")
    e("@%pwrap xor.b32 %pph, %pph, 1;")
    e("add.u32 %pi, %pi, 1;")
    e(f"setp.lt.u32 %plast, %pi, {c.NST};")
    e("@%plast bra P_LOOP;")
    lab("PROD_DONE")
    if S > 1:
        e("bra.uni CLUSTER_SYNC;")
    else:
        e("ret;")

    # ------------------------------------------------------------------ consumers
    lab("CONSUMER")
    for i in range(NA):
        r(".f32", f"%d{i}")
        e(f"mov.f32 %d{i}, 0f00000000;")
    NSET = 2 * KPW                                    # A register sets: KPW per stage, double-buffered
    for A in range(NSET):
        for q in range(16):
            r(".b32", f"%a{A}_{q}")
    r(".b32", "%ct", "%wg", "%cl", "%ci", "%cs", "%cph", "%cfull", "%cst", "%cb", "%cx", "%cdh", "%gkb", "%cq0",
      "%l0", "%l1", "%l2", "%l3", "%l4", "%l5", "%l6", "%l7", "%k0", "%k1", "%k2", "%k3",
      "%te", "%tt", "%he", "%to", "%ho",
      "%ecnt", "%eidx", "%ekb", "%eent", "%eval", "%ect", "%esl", "%esel", "%ereg", "%etab", "%etmp")
    r(".b64", "%db64")
    r(".pred", "%pt", "%cw", "%cwrap", "%clast", "%pe", "%pm", "%pq", "%ph", "%pl0", "%prel")
    e("and.b32 %ct, %tx, 127;")
    e("shr.u32 %wg, %tx, 7;")
    if c.PROBE in (2, 3):
        r(".b32", "%pkx")
        e("mov.u32 %pkx, 0;")
    e("setp.eq.u32 %pt, %tx, %tx;")
    e("setp.eq.u32 %pl0, %lane, 0;")
    e("mov.u32 %cdh, 0x40000040;")                   # B descriptor hi: SBO 1024 B, 128B swizzle
    e("shl.b32 %cl, %ct, 4;")
    if not c.ALT:
        e(f"mad.lo.u32 %cl, %wg, {KPW * BLK}, %cl;")     # + this warpgroup's first weight block of the stage
    e(f"add.u32 %cl, %cl, {KS * c.XTB};")
    e(f"mul.lo.u32 %gkb, %rank, {c.NKB};")
    e(f"mad.lo.u32 %gkb, %wg, {KS if c.ALT else KPW}, %gkb;")   # global k-block of this warpgroup's first block
    e(f"add.u32 %etab, %sb, {c.ETAB};")
    lab("E_WAIT0")
    e(f"mbarrier.try_wait.parity.shared::cta.b64 %pe, [%sb+{EBAR}], 0;")
    e("@!%pe bra E_WAIT0;")
    e("ld.shared.v2.u32 {%ecnt, %etmp}, [%etab];")
    e("mov.u32 %eidx, 1;")
    e("mov.u32 %ekb, 0xFFFFFFFF;")
    e("setp.eq.u32 %pe, %ecnt, 0;")
    e("@%pe bra E_INIT;")
    e("ld.shared.v2.u32 {%eent, %eval}, [%etab+8];")
    e("shr.u32 %ekb, %eent, 16;")
    lab("E_INIT")
    if c.ALT:   # stages wg, wg + NWGC, ...
        e("mov.u32 %ci, %wg;")
        e("mov.u32 %cs, %wg;")
    else:
        e("mov.u32 %ci, 0;")
        e("mov.u32 %cs, 0;")
    e("mov.u32 %cph, 0;")
    e(f"add.u32 %cq0, %sb, {EMPTY + 8 * (NS - 1)};")
    acc = "{" + ", ".join(f"%d{i}" for i in range(NA)) + "}"
    lows = ["%l0", "%l1", "%l2", "%l3", "%l4", "%l5", "%l6", "%l7"]

    def pstamp(i):
        if c.STAMP == 2:
            e("mov.u64 %tsv, %clock64;")
            e(f"mad.lo.u32 %tsm, %ci, 32, {8 * i};")
            e("cvt.u64.u32 %tsq, %tsm;")
            e("add.u64 %tsq, %tsq, %tsb;")
            e("@%pts st.global.u64 [%tsq], %tsv;")

    def block(A, j, tag):
        """LDS + decode + escape patches of this warpgroup's j-th block of the stage into A register set A."""
        a = [f"%a{A}_{q}" for q in range(16)]
        if c.PROBE == 5:
            for i, rg in enumerate(lows + ["%k0", "%k1", "%k2", "%k3"]):
                e(f"xor.b32 {rg}, %cb, {0x01010101 * (i + 1) + j};")
        else:
            e(f"ld.shared.v4.b32 {{%l0, %l1, %l2, %l3}}, [%cb+{j * BLK}];")
            e(f"ld.shared.v4.b32 {{%l4, %l5, %l6, %l7}}, [%cb+{j * BLK + 2048}];")
            e(f"ld.shared.v4.b32 {{%k0, %k1, %k2, %k3}}, [%cb+{j * BLK + 4096}];")
        for s_ in range(4 if c.PROBE != 3 else 0):
            cw = f"%k{s_}"
            e(f"and.b32 %te, {cw}, 0x07070707;")
            e("add.u32 %te, %te, %base4;")
            e(f"shl.b32 %tt, {cw}, 4;")
            e("lop3.b32 %he, %tt, 0x80808080, %te, 0xEA;")      # (tt & 0x80808080) | te
            e(f"shr.u32 %to, {cw}, 4;")
            e("and.b32 %to, %to, 0x07070707;")
            e("add.u32 %to, %to, %base4;")
            e(f"lop3.b32 %ho, {cw}, 0x80808080, %to, 0xEA;")
            e(f"prmt.b32 {a[4 * s_]}, {lows[2 * s_]}, %he, 0x5140;")
            e(f"prmt.b32 {a[4 * s_ + 1]}, {lows[2 * s_]}, %he, 0x7362;")
            e(f"prmt.b32 {a[4 * s_ + 2]}, {lows[2 * s_ + 1]}, %ho, 0x5140;")
            e(f"prmt.b32 {a[4 * s_ + 3]}, {lows[2 * s_ + 1]}, %ho, 0x7362;")
        if j:
            e("add.u32 %gkb, %gkb, 1;")
        # escapes of this block (rare): the owning thread rewrites one BF16 half of one A register
        lab(f"E_CHK{tag}")
        e("setp.lt.u32 %pe, %ekb, %gkb;")
        e(f"@%pe bra E_ADV{tag};")
        e("setp.ne.u32 %pe, %ekb, %gkb;")
        e(f"@%pe bra E_DONE{tag};")
        e("bfe.u32 %ect, %eent, 5, 7;")
        e("setp.eq.u32 %pm, %ect, %ct;")
        if c.EP == 1:
            e(f"@!%pm bra E_ADV{tag};")                 # only the owning thread patches (divergent, one lane)
        e("and.b32 %esl, %eent, 31;")
        e("shr.u32 %ereg, %esl, 1;")
        e("and.b32 %esel, %esl, 1;")
        e("setp.ne.u32 %ph, %esel, 0;")
        e("selp.b32 %esel, 0x5410, 0x3254, %ph;")
        if c.EP == 1:
            L.append(f"\tET{tag}: .branchtargets " + ", ".join(f"EL{tag}_{q}" for q in range(16)) + ";")
            e(f"brx.idx %ereg, ET{tag};")
            for q in range(16):
                lab(f"EL{tag}_{q}")
                e(f"prmt.b32 {a[q]}, {a[q]}, %eval, %esel;")
                e(f"bra.uni E_ADV{tag};")
        else:
            for q in range(16):
                e(f"setp.eq.and.u32 %pq, %ereg, {q}, %pm;")
                e(f"@%pq prmt.b32 {a[q]}, {a[q]}, %eval, %esel;")
        lab(f"E_ADV{tag}")
        e("add.u32 %eidx, %eidx, 1;")
        e("setp.gt.u32 %pe, %eidx, %ecnt;")
        e("@%pe mov.u32 %ekb, 0xFFFFFFFF;")
        e(f"@%pe bra E_DONE{tag};")
        e("shl.b32 %etmp, %eidx, 3;")
        e("add.u32 %etmp, %etmp, %etab;")
        e("ld.shared.v2.u32 {%eent, %eval}, [%etmp];")
        e("shr.u32 %ekb, %eent, 16;")
        e(f"bra.uni E_CHK{tag};")
        lab(f"E_DONE{tag}")

    def stage(P, tag):
        """One ring stage of this warpgroup: wait, KPW blocks into A sets P*KPW.., one wgmma group, release the
        previous stage's slot."""
        pstamp(0)
        e("mad.lo.u32 %cfull, %cs, 8, %sb;")
        lab(f"C_WAIT{tag}")
        e(f"mbarrier.try_wait.parity.shared::cta.b64 %cw, [%cfull+{FULL}], %cph;")
        e(f"@!%cw bra C_WAIT{tag};")
        pstamp(1)
        if c.STAMP and P == 0:
            r(".pred", "%pts1")
            e("setp.eq.u32 %pts1, %ci, 0;")
            e("and.pred %pts1, %pts1, %pts;")
            stamp(1, "%pts1")
        e(f"mad.lo.u32 %cst, %cs, {ST}, %sb;")
        e("add.u32 %cb, %cst, %cl;")
        for j in range(KPW):
            block(P * KPW + j, j, f"{tag}{j}")
        pstamp(2)
        if c.ALT:
            e("mov.u32 %cx, %cst;")
        else:
            e(f"mad.lo.u32 %cx, %wg, {KPW * c.XTB}, %cst;")   # this warpgroup's first x tile of the stage
        e("shr.u32 %cx, %cx, 4;")
        e("or.b32 %cx, %cx, 0x10000;")
        e("wgmma.fence.sync.aligned;")
        for j in range(KPW):
            a = [f"%a{P * KPW + j}_{q}" for q in range(16)]
            for s_ in range(4):
                e("mov.b64 %db64, {%cx, %cdh};")
                if c.PROBE in (2, 3):
                    if c.PROBE == 2:
                        for q in range(4):
                            e(f"xor.b32 %pkx, %pkx, {a[4 * s_ + q]};")
                else:
                    e(f"wgmma.mma_async.sync.aligned.m64n{c.BN}k16.f32.bf16.bf16 {acc}, "
                      f"{{{a[4 * s_]}, {a[4 * s_ + 1]}, {a[4 * s_ + 2]}, {a[4 * s_ + 3]}}}, %db64, %pt, 1, 1, 0;")
                if s_ < 3:
                    e("add.u32 %cx, %cx, 2;")
            if j < KPW - 1:
                e(f"add.u32 %cx, %cx, {c.XTB // 16 - 6};")    # next x tile (desc units of 16 B)
        e("wgmma.commit_group.sync.aligned;")
        e("wgmma.wait_group.sync.aligned 1;")
        # the previous stage's group is complete: its slot (x tiles and weight blocks) goes back (one arrive per warp)
        e(f"setp.ge.u32 %prel, %ci, {c.NWGC if c.ALT else 1};")
        e("and.pred %prel, %prel, %pl0;")
        e("@%prel mbarrier.arrive.shared::cta.b64 _, [%cq0];")
        e(f"add.u32 %cq0, %cfull, {EMPTY};")
        pstamp(3)
        STEP = c.NWGC if c.ALT else 1
        e(f"add.u32 %gkb, %gkb, {STEP * KS - (KPW - 1)};")
        e(f"add.u32 %ci, %ci, {STEP};")
        e(f"add.u32 %cs, %cs, {STEP};")
        e(f"setp.ge.u32 %cwrap, %cs, {NS};")
        e(f"@%cwrap sub.u32 %cs, %cs, {NS};")
        e("@%cwrap xor.b32 %cph, %cph, 1;")

    if c.ALT:   # a warpgroup with no stage of its own goes straight to the merge
        e(f"setp.ge.u32 %clast, %ci, {c.NST};")
        e("@%clast bra C_END;")
    lab("C_LOOP")
    stage(0, "A")
    e(f"setp.ge.u32 %clast, %ci, {c.NST};")
    e("@%clast bra C_END;")
    stage(1, "B")
    e(f"setp.lt.u32 %clast, %ci, {c.NST};")
    e("@%clast bra C_LOOP;")
    lab("C_END")
    e("wgmma.wait_group.sync.aligned 0;")
    if c.PROBE in (2, 3):   # keep the probe's register live: a store that never happens for real data
        e("setp.eq.u32 %p1, %pkx, 0x7F3A91C5;")
        e("@%p1 st.global.u32 [%gy], %pkx;")
    stamp(2)

    # ------------------------------------------------------------------ merge + store
    r(".b32", "%ma", "%mr")
    r(".f32", "%f0", "%f1", "%f2", "%f3")
    e(f"mul.lo.u32 %ma, %ct, {NA * 4};")
    e("add.u32 %ma, %ma, %sb;")
    if c.NWGC > 1:
        e("setp.ne.u32 %p0, %wg, 0;")
        e("@!%p0 bra MG_WAIT;")
        e("sub.u32 %t0, %wg, 1;")
        e(f"mad.lo.u32 %mr, %t0, {c.PART}, %ma;")
        for i in range(NA // 4):
            e(f"st.shared.v4.f32 [%mr+{c.MRG + 16 * i}], {{%d{4 * i}, %d{4 * i + 1}, %d{4 * i + 2}, %d{4 * i + 3}}};")
        e(f"bar.sync 1, {128 * c.NWGC};")
        e("bra.uni " + ("CLUSTER_SYNC;" if S > 1 else "DONE;"))
        lab("MG_WAIT")
        e(f"bar.sync 1, {128 * c.NWGC};")
        for g in range(1, c.NWGC):
            for i in range(NA // 4):
                e(f"ld.shared.v4.f32 {{%f0, %f1, %f2, %f3}}, [%ma+{c.MRG + (g - 1) * c.PART + 16 * i}];")
                for q in range(4):
                    e(f"add.f32 %d{4 * i + q}, %d{4 * i + q}, %f{q};")
    if S > 1:
        # ranks > 0 send their partial into rank 0's slot (distributed shared memory), then the cluster barrier
        e("setp.eq.u32 %p0, %rank, 0;")
        e("@%p0 bra CLUSTER_SYNC;")
        e(f"add.u32 %mr, %ma, {c.MRG2};")
        e("sub.u32 %t0, %rank, 1;")
        e(f"mad.lo.u32 %mr, %t0, {c.PART}, %mr;")
        e("mapa.shared::cluster.u32 %mr, %mr, 0;")
        for i in range(NA // 4):
            e(f"st.shared::cluster.v4.f32 [%mr+{16 * i}], {{%d{4 * i}, %d{4 * i + 1}, %d{4 * i + 2}, %d{4 * i + 3}}};")
        lab("CLUSTER_SYNC")
        e("barrier.cluster.arrive.release.aligned;")
        e("barrier.cluster.wait.acquire.aligned;")
        e("setp.ge.u32 %p0, %warp, 4;")                 # only rank 0's warpgroup 0 goes on
        e("setp.ne.or.u32 %p0, %rank, 0, %p0;")
        e("@%p0 bra DONE;")
        for rr in range(1, S):
            for i in range(NA // 4):
                e(f"ld.shared.v4.f32 {{%f0, %f1, %f2, %f3}}, [%ma+{c.MRG2 + (rr - 1) * c.PART + 16 * i}];")
                for q in range(4):
                    e(f"add.f32 %d{4 * i + q}, %d{4 * i + q}, %f{q};")
    # BF16 tile [BN tokens][64 rows] at the ring's start (every stage is consumed), then 16-byte stores per token row
    r(".b32", "%w4", "%g8", "%q4", "%r0", "%tk", "%oa", "%h", "%idx", "%ch", "%v0", "%v1", "%v2", "%v3")
    r(".b16", "%hb")
    e("and.b32 %w4, %warp, 3;")
    e("shr.u32 %g8, %lane, 2;")
    e("and.b32 %q4, %lane, 3;")
    e("shl.b32 %r0, %w4, 4;")
    e("add.u32 %r0, %r0, %g8;")                     # row 16 w + g (and + 8)
    for i in range(c.BN // 8):
        for q in range(4):
            tok_off = 8 * i + (q & 1)
            row_off = 8 * (q >> 1)
            e("shl.b32 %tk, %q4, 1;")
            e(f"add.u32 %tk, %tk, {tok_off};")
            e("shl.b32 %oa, %tk, 7;")
            e(f"add.u32 %h, %r0, {row_off};")
            e("shl.b32 %h, %h, 1;")
            e("add.u32 %oa, %oa, %h;")
            e("add.u32 %oa, %oa, %sb;")
            e(f"cvt.rn.bf16.f32 %hb, %d{4 * i + q};")
            e("st.shared.b16 [%oa], %hb;")
    e("bar.sync 2, 128;")
    for it in range((c.BN * 8 + 127) // 128):
        e(f"add.u32 %idx, %ct, {128 * it};")
        e(f"setp.ge.u32 %p0, %idx, {c.BN * 8};")
        e("shr.u32 %tk, %idx, 3;")
        e("setp.ge.or.u32 %p0, %tk, %m, %p0;")
        e(f"@%p0 bra ST_SKIP{it};")
        e("and.b32 %ch, %idx, 7;")
        e("shl.b32 %oa, %idx, 4;")
        e("add.u32 %oa, %oa, %sb;")
        e("ld.shared.v4.b32 {%v0, %v1, %v2, %v3}, [%oa];")
        e(f"mul.lo.u32 %t0, %tk, {c.N};")
        if c.BAL:   # chunk ch = 8 rows of original group gmap[ch]
            e("shl.b32 %t1, %ch, 2;")
            e("add.u32 %t1, %t1, %etab;")
            e(f"ld.shared.u32 %t1, [%t1+{c.GMAP}];")
            e("shl.b32 %t1, %t1, 3;")
            e("add.u32 %t0, %t0, %t1;")
        else:
            e("shl.b32 %t1, %tile, 6;")
            e("add.u32 %t0, %t0, %t1;")
            e("shl.b32 %t1, %ch, 3;")
            e("add.u32 %t0, %t0, %t1;")
        e("mul.wide.u32 %a64, %t0, 2;")
        e("add.u64 %a64, %gy, %a64;")
        e("st.global.v4.b32 [%a64], {%v0, %v1, %v2, %v3};")
        lab(f"ST_SKIP{it}")
    lab("DONE")
    stamp(3)
    if c.STAMP:
        e("mov.u64 %tsv, %clock64;")
        e("@%pts st.global.u64 [%tsa+48], %tsv;")
    e("ret;")
    head = [".version 8.1", ".target sm_90a", ".address_size 64", "",
            ".extern .shared .align 1024 .b8 smem[];", "",
            f".visible .entry {c.name}(",
            "\t.param .u64 p_y, .param .u32 p_m, .param .u64 p_w, .param .u64 p_esc, .param .u32 p_base4,",
            "\t.param .align 64 .b8 p_xmap[128]" + (", .param .u64 p_dbg" if c.STAMP else ""), ")",
            f".maxntid {c.THREADS}, 1, 1"]
    if S > 1:
        head.append(f".reqnctapercluster {S}, 1, 1")
    head.append("{")
    decl = [f"\t.reg {ty} {nm};" for nm, ty in regs.items()]
    return "\n".join(head + decl + L + ["}", ""])


# ---------------------------------------------------------------------------------------------- packing (torch)
def _maps(dev):
    ct = torch.arange(128, device=dev).view(128, 1, 1)
    s = torch.arange(4, device=dev).view(1, 4, 1)
    j = torch.arange(8, device=dev).view(1, 1, 8)
    w, l = ct // 32, ct % 32
    row = (16 * w + l // 4 + 8 * ((j // 2) % 2)).expand(128, 4, 8)
    kk = (16 * s + 2 * (l % 4) + (j % 2) + 8 * (j // 4)).expand(128, 4, 8)
    return row, kk


def w12s_pack(W, c: W12Cfg):
    """BF16 W [N, K] -> dict(stream uint8 [NST, G, KS * 6144] stage-major, esc int32 [T, E + 1, 2] (entry 0 = count),
    base4, nesc, emax) or None when the window misses more than 0.5 % of the weights or a tile has > E escapes."""
    N, K = W.shape
    assert (N, K) == (c.N, c.K) and W.dtype == torch.bfloat16
    dev = W.device
    bits = W.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi = bits >> 8
    e71 = hi & 0x7F
    hist = torch.bincount(e71.flatten(), minlength=128)
    win = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(win.argmax())
    esc = (e71 < base) | (e71 > base + 7)
    gmap = None
    if c.BAL:   # deal 8-row groups to the 64-row tiles by escape count (snake order): equal escape work per tile
        T0 = N // 64
        gcnt = esc.view(N // 8, 8, K).sum(dim=(1, 2)).cpu()
        order = torch.argsort(gcnt, descending=True, stable=True).tolist()
        tiles = [[] for _ in range(T0)]
        load = [0] * T0
        for i, gidx in enumerate(order):   # snake: tiles 0..T-1, T-1..0, ... (each takes exactly 8 groups)
            rnd, pos = divmod(i, T0)
            t = pos if rnd % 2 == 0 else T0 - 1 - pos
            tiles[t].append(gidx)
            load[t] += int(gcnt[gidx])
        gmap = torch.tensor(tiles, dtype=torch.int32, device=dev)          # [T, 8] original group ids
        rows = (gmap.view(-1, 1).long() * 8 + torch.arange(8, device=dev).view(1, 8)).view(-1)
        bits, e71, esc = bits[rows], e71[rows], esc[rows]
        hi = bits >> 8
    sign = hi >> 7
    if int(esc.sum()) > N * K // 200:
        return None
    code = (sign << 3) | (e71 - base).clamp(0, 7)
    low = bits & 0xFF
    T, KB = N // 64, K // 64
    row, kk = _maps(dev)
    cg = code.view(T, 64, KB, 64).permute(0, 2, 1, 3)[:, :, row, kk]       # [T, KB, 128, 4, 8]
    lg = low.view(T, 64, KB, 64).permute(0, 2, 1, 3)[:, :, row, kk]
    lb = lg.to(torch.uint8)                                                 # byte 8 s + j
    lowsA = lb[:, :, :, 0:2, :].reshape(T, KB, 128 * 16)
    lowsB = lb[:, :, :, 2:4, :].reshape(T, KB, 128 * 16)
    cb = (cg[..., 0:4] | (cg[..., 4:8] << 4)).to(torch.uint8).reshape(T, KB, 128 * 16)   # word s, byte b
    blk = torch.cat([lowsA, lowsB, cb], dim=-1)                             # [T, KB, 6144]
    # stage-major: chunk (st, cid = tile * S + rank) = blocks rank * NKB + st * KS + (0 .. KS - 1) of the tile
    b5 = blk.view(T, c.S, c.NST, c.KS, BLK)                                 # [tile, rank, st, i, B]
    stream = b5.permute(2, 0, 1, 3, 4).contiguous().view(c.NST, c.G, c.KS * BLK)
    # escapes -> per-tile tables sorted by (kb, thread, slot)
    idx = esc.nonzero()
    n, k = idx[:, 0], idx[:, 1]
    tile, rr0, kb, kq = n // 64, n % 64, k // 64, k % 64
    wq, rr = rr0 // 16, rr0 % 16
    lq = (rr % 8) * 4 + (kq % 8) // 2
    sq = kq // 16
    jq = (kq % 2) + 2 * (rr // 8) + 4 * ((kq % 16) // 8)
    ctq = 32 * wq + lq
    slot = 8 * sq + jq
    G = c.G
    cta = tile * c.S + kb // c.NKB                                         # the CTA that owns the block
    counts = torch.bincount(cta, minlength=G)
    emax = int(counts.max().item()) if idx.numel() else 0
    if emax > c.E:
        return None
    key = cta.long() * (1 << 40) + kb.long() * (1 << 16) + ctq.long() * 32 + slot.long()
    order = torch.argsort(key)
    cta, kb, ctq, slot = cta[order], kb[order], ctq[order], slot[order]
    val = bits[n[order], k[order]]
    start = torch.zeros(G + 1, dtype=torch.long, device=dev)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(cta.numel(), device=dev) - start[cta]
    tab = torch.zeros(G, c.ETB // 8, 2, dtype=torch.int32, device=dev)
    tab[:, 0, 0] = counts.to(torch.int32)
    if gmap is not None:
        tab.view(G, -1)[:, c.GMAP // 4:c.GMAP // 4 + 8] = gmap.repeat_interleave(c.S, dim=0)
    tab[cta, pos + 1, 0] = ((kb << 16) | (ctq << 5) | slot).to(torch.int32)
    tab[cta, pos + 1, 1] = val.to(torch.int32)
    return dict(stream=stream, esc=tab.contiguous(), base4=base * 0x01010101, nesc=int(idx.shape[0]), emax=emax,
                base=base, gmap=gmap)


def w12s_unpack(p, c: W12Cfg):
    """Decode (torch) a packed stream + escape table back to BF16 bits [N, K] (the lossless check)."""
    dev = p["stream"].device
    T, KB, base = c.T, c.KB, p["base"]
    blk = p["stream"].view(c.NST, T, c.S, c.KS, BLK).permute(1, 2, 0, 3, 4).reshape(T, KB, BLK).to(torch.int64)
    lb = torch.cat([blk[..., 0:2048].view(T, KB, 128, 2, 8), blk[..., 2048:4096].view(T, KB, 128, 2, 8)], dim=3)
    cb = blk[..., 4096:6144].view(T, KB, 128, 4, 4)
    nib = torch.cat([cb & 0xF, cb >> 4], dim=-1)                            # [.., s, j]
    hi = ((nib & 8) << 4) | (base + (nib & 7))
    val = (hi << 8) | lb
    row, kk = _maps(dev)
    out = torch.zeros(T, KB, 64, 64, dtype=torch.int64, device=dev)
    out[:, :, row, kk] = val
    bits = out.permute(0, 2, 1, 3).reshape(c.N, c.K)
    tab = p["esc"].to(torch.int64)
    for cid in range(c.G):
        t = cid // c.S
        cnt = int(tab[cid, 0, 0])
        if not cnt:
            continue
        ent = tab[cid, 1:cnt + 1]
        kb = ent[:, 0] >> 16
        ctq = (ent[:, 0] >> 5) & 127
        slot = ent[:, 0] & 31
        wq, lq = ctq // 32, ctq % 32
        sq, jq = slot // 8, slot % 8
        rowq = 16 * wq + lq // 4 + 8 * ((jq // 2) % 2)
        kq = 16 * sq + 2 * (lq % 4) + (jq % 2) + 8 * (jq // 4)
        bits[t * 64 + rowq, kb * 64 + kq] = ent[:, 1] & 0xFFFF
    if p.get("gmap") is not None:
        rows = (p["gmap"].view(-1, 1).long() * 8 + torch.arange(8, device=dev).view(1, 8)).view(-1)
        out_bits = torch.empty_like(bits)
        out_bits[rows] = bits
        bits = out_bits
    return bits


# ---------------------------------------------------------------------------------------------- driver / launch
class _LaunchAttr(ctypes.Structure):
    _fields_ = [("id", ctypes.c_int), ("pad", ctypes.c_char * 4), ("value", ctypes.c_char * 64)]


class _LaunchCfg(ctypes.Structure):
    _fields_ = [("gridDimX", ctypes.c_uint), ("gridDimY", ctypes.c_uint), ("gridDimZ", ctypes.c_uint),
                ("blockDimX", ctypes.c_uint), ("blockDimY", ctypes.c_uint), ("blockDimZ", ctypes.c_uint),
                ("sharedMemBytes", ctypes.c_uint), ("hStream", ctypes.c_void_p),
                ("attrs", ctypes.POINTER(_LaunchAttr)), ("numAttrs", ctypes.c_uint)]


class _Driver:
    def __init__(self):
        lib = ctypes.CDLL("libcuda.so.1")
        vp, ci, cu, u64, u32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint, ctypes.c_uint64, ctypes.c_uint32

        def fn(name, argtypes):
            f = getattr(lib, name)
            f.restype = ci
            f.argtypes = argtypes
            return f
        self.cuModuleLoadData = fn("cuModuleLoadData", [ctypes.POINTER(vp), ctypes.c_char_p])
        self.cuModuleGetFunction = fn("cuModuleGetFunction", [ctypes.POINTER(vp), vp, ctypes.c_char_p])
        self.cuFuncSetAttribute = fn("cuFuncSetAttribute", [vp, ci, ci])
        self.cuFuncGetAttribute = fn("cuFuncGetAttribute", [ctypes.POINTER(ci), ci, vp])
        self.cuLaunchKernelEx = fn("cuLaunchKernelEx", [ctypes.POINTER(_LaunchCfg), vp, ctypes.POINTER(vp),
                                                        ctypes.POINTER(vp)])
        self.cuTensorMapEncodeTiled = fn("cuTensorMapEncodeTiled", [vp, ci, cu, vp, ctypes.POINTER(u64),
                                                                    ctypes.POINTER(u64), ctypes.POINTER(u32),
                                                                    ctypes.POINTER(u32), ci, ci, ci, ci])
        self.cuGetErrorName = fn("cuGetErrorName", [ci, ctypes.POINTER(ctypes.c_char_p)])

    def check(self, r, what):
        if r != 0:
            s = ctypes.c_char_p()
            self.cuGetErrorName(r, ctypes.byref(s))
            raise RuntimeError(f"w12s: {what}: CUDA driver error {r} ({(s.value or b'?').decode()})")


class _TensorMap:
    def __init__(self, drv, ptr, dims, strides, box):
        self._buf = ctypes.create_string_buffer(128 + 128)
        self.addr = (ctypes.addressof(self._buf) + 127) & ~127
        rank = len(dims)
        r = drv.cuTensorMapEncodeTiled(
            ctypes.c_void_p(self.addr), _CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, rank, ctypes.c_void_p(ptr),
            (ctypes.c_uint64 * rank)(*dims), (ctypes.c_uint64 * (rank - 1))(*strides), (ctypes.c_uint32 * rank)(*box),
            (ctypes.c_uint32 * rank)(*([1] * rank)), 0, _CU_TENSOR_MAP_SWIZZLE_128B,
            _CU_TENSOR_MAP_L2_PROMOTION_L2_256B, 0)
        drv.check(r, "cuTensorMapEncodeTiled")


_DRV = None


def _drv():
    global _DRV
    if _DRV is None:
        torch.cuda.init()
        torch.zeros(1, device="cuda")
        _DRV = _Driver()
    return _DRV


class W12S:
    """One packed weight matrix + one compiled kernel (config c). __call__(x [m, K] bf16, m <= BN) -> y [m, N] bf16."""

    def __init__(self, W, c: W12Cfg, cubin_fn):
        self.c = c
        p = w12s_pack(W, c)
        if p is None:
            raise RuntimeError("w12s: weights do not fit the 12-bit code (window or escape capacity)")
        self.p = p
        self.ptx = w12s_gen(c)
        image, self.how = cubin_fn(self.ptx)
        d = _drv()
        self.mod, self.f = ctypes.c_void_p(), ctypes.c_void_p()
        d.check(d.cuModuleLoadData(ctypes.byref(self.mod), image), "cuModuleLoadData")
        d.check(d.cuModuleGetFunction(ctypes.byref(self.f), self.mod, c.name.encode()), "cuModuleGetFunction")
        d.check(d.cuFuncSetAttribute(self.f, _CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, c.SMEM), "smem")
        v = ctypes.c_int()
        d.cuFuncGetAttribute(ctypes.byref(v), _CU_FUNC_ATTRIBUTE_NUM_REGS, self.f)
        self.nregs = v.value
        d.cuFuncGetAttribute(ctypes.byref(v), _CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, self.f)
        self.local = v.value

    def __call__(self, x, out=None):
        c = self.c
        m = x.shape[0]
        assert x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape[1] == c.K and 1 <= m <= c.BN
        y = torch.empty((m, c.N), dtype=torch.bfloat16, device=x.device) if out is None else out
        d = _drv()
        xmap = _TensorMap(d, x.data_ptr(), [c.K, m], [c.K * 2], [64, c.BN])
        args = [ctypes.c_uint64(y.data_ptr()), ctypes.c_uint32(m), ctypes.c_uint64(self.p["stream"].data_ptr()),
                ctypes.c_uint64(self.p["esc"].data_ptr()), ctypes.c_uint32(self.p["base4"]), xmap]
        if c.STAMP:
            if getattr(self, "dbg", None) is None:
                self.dbg = torch.zeros(c.G * 8 + (c.G * c.NST * 4 if c.STAMP == 2 else 0), dtype=torch.int64,
                                       device=x.device)
            args.append(ctypes.c_uint64(self.dbg.data_ptr()))
        cfg = _LaunchCfg(c.G, 1, 1, c.THREADS, 1, 1, c.SMEM, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
                         None, 0)
        if c.S > 1:
            a = _LaunchAttr()
            a.id = _CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
            ctypes.memmove(ctypes.addressof(a) + _LaunchAttr.value.offset, struct.pack("III", c.S, 1, 1), 12)
            self._attr = a
            cfg.attrs = ctypes.pointer(a)
            cfg.numAttrs = 1
        ptrs = (ctypes.c_void_p * len(args))(*[a.addr if isinstance(a, _TensorMap) else ctypes.addressof(a)
                                                for a in args])
        d.check(d.cuLaunchKernelEx(ctypes.byref(cfg), self.f, ptrs, None), "cuLaunchKernelEx")
        return y
'''


def _w12s_prepare(weights, state):
    """Load the embedded w12s module in a private namespace, pack the configured layers and check each kernel against
    an FP64 product and for bitwise repeats. Any failure leaves that route out."""
    state["w12s"] = {}
    if not (USE_W12S and state.get("sm90")):
        return
    try:
        import hashlib
        if hashlib.sha256(_W12S_SRC.encode()).hexdigest() != _W12S_SHA256:
            raise RuntimeError("embedded module source does not match its SHA-256")
        ns = {"__name__": "okc_bf16_w12s"}
        exec(compile(_W12S_SRC, "<w12s.py, sha256 e8190443>", "exec"), ns)
    except Exception as e:   # noqa: BLE001
        print(f"[okc] w12s: {type(e).__name__}: {str(e)[:200]} -> route off", file=sys.stderr)
        return
    for (layer, bucket), kw in W12S_ROUTES.items():
        w = weights.get(layer)
        if w is None:
            continue
        try:
            n = UNPOOLER_SLICE_ROWS if (layer == "unpooler" and bucket <= 8) else w.shape[0]
            wl = w[:n].contiguous()
            cfg = ns["W12Cfg"](N=n, K=wl.shape[1], **kw)
            kern = ns["W12S"](wl, cfg, _toolkit_cubin)
            g = torch.Generator(device=w.device)
            g.manual_seed(W12S_SELFTEST_SEED)
            wd = wl.double()
            errs = []
            for m in W12S_SELFTEST_M:
                x = torch.randn(m, wl.shape[1], device=w.device, generator=g).to(torch.bfloat16)
                y1 = kern(x)
                y2 = kern(x)
                ref = x.double() @ wd.T
                err = ((y1.double() - ref).norm() / ref.norm()).item()
                if not err < 5e-3:
                    raise RuntimeError(f"m={m}: relative L2 {err:.3e} against FP64 >= 5e-3")
                if not torch.equal(y1, y2):
                    raise RuntimeError(f"m={m}: two calls differ")
                errs.append(err)
            del wd
            state["w12s"][(layer, bucket)] = kern
            print(f"[okc] w12s {layer} m {bucket // 2 + 1}..{bucket}: {kern.how}, {kern.nregs} registers, "
                  f"{kern.p['nesc']} escapes; relative L2 against FP64 "
                  + ", ".join(f"m={m} {e:.2e}" for m, e in zip(W12S_SELFTEST_M, errs)) + "; bitwise repeats equal",
                  file=sys.stderr)
        except Exception as e:   # noqa: BLE001 - the layer keeps its other routes
            state["w12s"].pop((layer, bucket), None)
            print(f"[okc] w12s {layer}: {type(e).__name__}: {str(e)[:200]} -> route off", file=sys.stderr)


def _w12s_bucket(m):
    return 32 if 16 < m <= 32 else 0


def _run_w12s(x, layer, m, n, k, state):
    return state["w12s"][(layer, _w12s_bucket(m))](x)


# ---------------------------------------------------------------------------------------------- CUTLASS route (m 129..256)
# CUTLASS 3.x sm90 TMA warp-specialized PINGPONG GEMM, persistent tile scheduler, swap-AB (D^T = W x^T: A = W [N, K]
# row-major, B = x [M, K] as a K x M column-major matrix, D column-major [N, M] = out [M, N] row-major), BF16 in/out,
# FP32 accumulate, tile 128 (W rows) x 64 (tokens) x 64, cluster 1x1. Headers: CUTLASS bundled with flashinfer (in the
# SGLang image). Sweep (pod/cutsweep.py, 54 configs x 8 shapes): it beats cuBLAS only for pooler m=256 (31.3 vs 34.5 us
# raw); a missing header or a failed build just leaves the route out.
CUTLASS_LAYERS = {"pooler"}   # layers that get the CUTLASS candidate (scored m=256 only)
CUTLASS_BUILD_TIMEOUT = 170   # seconds prepare waits for the CUTLASS build (main build ~25 s; prepare's limit is 300 s)
CUTLASS_SRC = r"""
/***************************************************************************************************
 * The GEMM below instantiates NVIDIA CUTLASS 3.x/4.x templates (header-only, compiled from the CUTLASS headers that
 * ship in this image's FlashInfer package; nothing prebuilt is linked). Its type composition follows CUTLASS's Hopper
 * GEMM examples (examples/48_hopper_warp_specialized_gemm, 49_hopper_gemm_with_collective_builder), so it carries
 * CUTLASS's license notice:
 *
 * Copyright (c) 2017 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 **************************************************************************************************/
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cutlass/cutlass.h>
#include <cute/tensor.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/packed_stride.hpp>
using namespace cute;
using EA = cutlass::bfloat16_t; using LA = cutlass::layout::RowMajor;
using EB = cutlass::bfloat16_t; using LB = cutlass::layout::ColumnMajor;
using EC = cutlass::bfloat16_t; using LC = cutlass::layout::ColumnMajor;
using TileShape = Shape<_128, _64, _64>;
using ClusterShape = Shape<_1, _1, _1>;
using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, TileShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto, float, float, EC, LC, 8, EC, LC, 8,
    cutlass::epilogue::TmaWarpSpecialized>::CollectiveOp;
using Main = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, EA, LA, 8, EB, LB, 8, float, TileShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecializedPingpong>::CollectiveOp;
using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Main, Epi, cutlass::gemm::PersistentScheduler>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
int64_t cut_ws(at::Tensor W, at::Tensor x, at::Tensor out) {
  const int M = W.size(0), K = W.size(1), N = x.size(0);
  auto sA = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideA{}, cute::make_shape(M, K, 1));
  auto sB = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideB{}, cute::make_shape(N, K, 1));
  auto sC = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideC{}, cute::make_shape(M, N, 1));
  typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K, 1},
      {reinterpret_cast<EA*>(W.data_ptr()), sA, reinterpret_cast<EB*>(x.data_ptr()), sB},
      {{1.f, 0.f}, reinterpret_cast<EC*>(out.data_ptr()), sC, reinterpret_cast<EC*>(out.data_ptr()), sC}};
  return (int64_t)Gemm::get_workspace_size(args);
}
void cut_gemm(at::Tensor W, at::Tensor x, at::Tensor out, at::Tensor ws) {
  const int M = W.size(0), K = W.size(1), N = x.size(0);
  auto sA = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideA{}, cute::make_shape(M, K, 1));
  auto sB = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideB{}, cute::make_shape(N, K, 1));
  auto sC = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideC{}, cute::make_shape(M, N, 1));
  typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K, 1},
      {reinterpret_cast<EA*>(W.data_ptr()), sA, reinterpret_cast<EB*>(x.data_ptr()), sB},
      {{1.f, 0.f}, reinterpret_cast<EC*>(out.data_ptr()), sC, reinterpret_cast<EC*>(out.data_ptr()), sC}};
  Gemm gemm;
  TORCH_CHECK((size_t)ws.numel() >= Gemm::get_workspace_size(args), "cut_gemm: workspace");
  auto st = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(gemm.can_implement(args) == cutlass::Status::kSuccess, "cut_gemm: cannot implement");
  TORCH_CHECK(gemm.initialize(args, ws.data_ptr(), st) == cutlass::Status::kSuccess, "cut_gemm: init");
  TORCH_CHECK(gemm.run(st) == cutlass::Status::kSuccess, "cut_gemm: run");
}
"""
_cut_ext = None
_cut_err = None


def _build_cutlass():
    """Build the CUTLASS extension (sm_90 only); on any failure record it and leave the route out."""
    global _cut_ext, _cut_err
    try:
        major, minor = torch.cuda.get_device_capability()
        spec = importlib.util.find_spec("flashinfer")
        if spec is None or not spec.submodule_search_locations:
            raise RuntimeError("flashinfer (CUTLASS headers) not installed")
        root = os.path.join(list(spec.submodule_search_locations)[0], "data", "cutlass")
        inc = [os.path.join(root, "include"), os.path.join(root, "tools", "util", "include")]
        if not all(os.path.isdir(d) for d in inc):
            raise RuntimeError("CUTLASS headers missing under " + root)
        _cut_ext = load_inline(
            name=f"okc_bf16proj_v141_cutlass_{major}{minor}a",
            cpp_sources="#include <torch/extension.h>\nint64_t cut_ws(at::Tensor W, at::Tensor x, at::Tensor out);\n"
                        "void cut_gemm(at::Tensor W, at::Tensor x, at::Tensor out, at::Tensor ws);",
            cuda_sources=CUTLASS_SRC, functions=["cut_ws", "cut_gemm"], extra_include_paths=inc,
            extra_cuda_cflags=["-O3", "-std=c++20", "--expt-relaxed-constexpr", f"-gencode=arch=compute_{major}{minor}a,code=sm_{major}{minor}a", "-DNDEBUG"],
            verbose=False)
    except Exception as e:   # noqa: BLE001 - any failure only drops this optional route
        _cut_ext, _cut_err = None, f"{type(e).__name__}: {str(e)[:200]}"


# ---------------------------------------------------------------------------
# Weight preparation (host side, runs in prepare()): fragment orders and the
# lossless 12-bit packing. The packing helpers share _exponent_window /
# _escapes; the per-kernel stream/table builders stay separate because their
# layouts and orderings differ (per-CTA streams vs k-ordered escape tables).
# ---------------------------------------------------------------------------
def _exponent_window(e71):
    """Best EXPONENT_WINDOW-wide window of BF16 exponent bits 7..1 for a matrix.

    Returns (base, offset): ``base`` is the window's lowest exponent, and
    ``offset`` is each weight's exponent clamped into [0, EXPONENT_WINDOW).
    The window is chosen to cover the most weights, so the fewest weights
    need exact correction as escapes.
    """
    hist = torch.bincount(e71.flatten(), minlength=EXPONENT_VALUES)
    win = torch.stack(
        [hist[b:b + EXPONENT_WINDOW].sum() for b in range(EXPONENT_VALUES - EXPONENT_WINDOW + 1)]
    )
    base = int(win.argmax())
    return base, (e71 - base).clamp(0, EXPONENT_WINDOW - 1)


def _escapes(e71, base):
    """Weights whose exponent falls outside [base, base + EXPONENT_WINDOW)."""
    return (e71 < base) | (e71 > base + EXPONENT_WINDOW - 1)


def pack_fragments(w: torch.Tensor) -> torch.Tensor:
    """W [N, K] bf16 -> [N/16, K/16, 32 lanes, 8] in mma.m16n8k16 A-fragment order."""
    n, k = w.shape
    t = w.view(n // 16, 2, 8, k // 16, 2, 4, 2)  # [rg, hr, g, s, hk, t, e]: row = hr*8+g, col = hk*8+2t+e
    t = t.permute(0, 3, 2, 5, 4, 1, 6)  # [rg, s, g, t, hk, hr, e]
    return t.contiguous().view(n // 16, k // 16, 32, 8)


def pack_compressed(w: torch.Tensor):
    """Lossless 12-bit packing of BF16 W [N, K].  Returns None if the matrix doesn't suit it."""
    n, k = w.shape
    if n % 16 or k % 64:
        return None
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi = bits >> 8                  # sign | exponent bits 7..1
    e71 = hi & 0x7F
    base, o = _exponent_window(e71)
    code = ((hi >> 7) << 3) | o
    dec_hi = ((hi >> 7) << 7) | (base + o)
    dec = ((dec_hi << 8) | (bits & 0xFF)).to(torch.int16).view(torch.bfloat16)
    esc = _escapes(e71, base)
    n_esc = int(esc.sum())
    if n_esc > n * k // MAX_ESCAPE_DENOMINATOR:
        return None
    rows, cols = esc.nonzero(as_tuple=True)
    wtrue = w[rows, cols].float()
    wdec = dec[rows, cols].float()
    delta = wtrue - wdec
    if not bool(((wdec + delta) == wtrue).all()):
        return None
    # fragment order for low bytes and codes: [rg, s, lane, 8]
    lo_f = pack_fragments((bits & 0xFF).to(torch.int16).view(torch.bfloat16)).view(torch.int16) & 0xFF
    cd_f = pack_fragments(code.to(torch.int16).view(torch.bfloat16)).view(torch.int16) & 0xF
    nrg, S = n // 16, k // 16
    lo_f = lo_f.view(nrg, S // 4, 4, 32, 8).to(torch.uint8)   # [rg, u, ks, lane, 8]
    cd_f = cd_f.view(nrg, S // 4, 4, 32, 8).to(torch.uint8)
    # parts 0,1: lane's low bytes for k-steps (0,1) and (2,3) -> [rg, u, 2, lane, 16]
    lo_p = lo_f.view(nrg, S // 4, 2, 2, 32, 8).permute(0, 1, 2, 4, 3, 5).reshape(nrg, S // 4, 2, 32, 16)
    # part 2: word i (k-step i): byte b = code[8i + b] | code[8i + 4 + b] << 4
    cw = (cd_f[..., 0:4] | (cd_f[..., 4:8] << 4))           # [rg, u, ks, lane, 4]
    cw = cw.permute(0, 1, 3, 2, 4).reshape(nrg, S // 4, 1, 32, 16)
    packed = torch.cat([lo_p, cw], dim=2).transpose(0, 1).contiguous()  # [u, rg, 3, lane, 16]
    order = torch.argsort(rows * k + cols)
    rows, cols, delta = rows[order], cols[order], delta[order]
    rg_idx = rows // 16
    poff = torch.zeros(nrg + 1, dtype=torch.int32, device=w.device)
    poff[1:] = torch.cumsum(torch.bincount(rg_idx, minlength=nrg), 0).to(torch.int32)
    return {
        "packed": packed,
        "base4": base * BASE4_REPLICATE,
        "poff": poff,
        "pk": cols.to(torch.int32).contiguous(),
        "pr": (rows % 16).to(torch.int32).contiguous(),
        "pd": delta.to(torch.float32).contiguous(),
        "n_esc": n_esc,
    }


def build_patch_table(c, n_cfg, k, splits, rg):
    """Per-CTA exact-correction table for a (splits, RG) decomposition over the first n_cfg rows:
    int2 [num_ctas][pmax]; entry 0 = (count, 0); entries = ((row_local << 16) | k_local, delta bits)."""
    dev = c["pk"].device
    rows_cta = rg * 16
    nrb = n_cfg // rows_cta
    nunits = k // 64
    poff = c["poff"].long()
    nrg_all = poff.numel() - 1
    rgi = torch.repeat_interleave(torch.arange(nrg_all, device=dev), poff[1:] - poff[:-1])
    rows = rgi * 16 + c["pr"].long()
    cols = c["pk"].long()
    keep = rows < n_cfg
    rows, cols, delta = rows[keep], cols[keep], c["pd"][keep]
    unit = cols // 64
    spl = ((unit + 1) * splits + nunits - 1) // nunits - 1          # split owning this 64-k unit
    k_start = (spl * nunits // splits) * 64
    cta = spl * nrb + rows // rows_cta
    ncta = nrb * splits
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max().item()) + 1 if rows.numel() else 1
    pmax += pmax % 2
    order = torch.argsort(cta, stable=True)
    cta, rows, cols, delta, k_start = cta[order], rows[order], cols[order], delta[order], k_start[order]
    start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
    start[1:] = torch.cumsum(counts, 0)
    slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, slot, 0] = (((rows % rows_cta) << 16) | (cols - k_start)).to(torch.int32)
    tab[cta, slot, 1] = delta.contiguous().view(torch.int32)
    return tab.contiguous(), pmax


def build_stream(src, comp, n_cfg, k, splits, rg, wsn, ks):
    """Per-CTA contiguous weight stream for a (splits, RG, WS, KS) decomposition of the first n_cfg rows.
    WS > 1: [cta = sp * nrb + rb][stage][warp][chunk].  WS == 1: [rb][stage over all K][warp][chunk] (independent of
    splits; a CTA reads its contiguous stage range).  src: compressed [nrg, K/64, 3, 32, 16] uint8 or uncompressed
    fragments [nrg, K/16, 32, 8] bf16."""
    dev = src.device
    nw = rg * wsn
    nrb = (n_cfg // 16) // rg
    ar = lambda n: torch.arange(n, device=dev)
    if wsn == 1:
        s_all = (k // 16) // ks
        rb = ar(nrb).view(-1, 1, 1, 1)
        st = ar(s_all).view(1, -1, 1, 1)
        w = ar(nw).view(1, 1, -1, 1)
        rg_idx = rb * rg + w
        if comp:
            u_idx = st * (ks // 4) + ar(ks // 4).view(1, 1, 1, -1)
            return src[rg_idx, u_idx].contiguous()
        s_idx = st * ks + ar(ks).view(1, 1, 1, -1)
        return src[rg_idx, s_idx].contiguous()
    kc = k // splits
    ns = kc // (16 * wsn)
    nst = ns // ks
    sp = ar(splits).view(-1, 1, 1, 1, 1)
    rb = ar(nrb).view(1, -1, 1, 1, 1)
    st = ar(nst).view(1, 1, -1, 1, 1)
    w = ar(nw).view(1, 1, 1, -1, 1)
    rg_idx = rb * rg + w % rg
    if comp:
        ku = ar(ks // 4).view(1, 1, 1, 1, -1)
        u_idx = sp * (kc // 64) + (w // rg) * (ns // 4) + st * (ks // 4) + ku
        out = src[rg_idx, u_idx]
    else:
        j = ar(ks).view(1, 1, 1, 1, -1)
        s_idx = sp * (kc // 16) + (w // rg) * ns + st * ks + j
        out = src[rg_idx, s_idx]
    return out.contiguous()


# ---------------------------------------------------------------- sk2: m <= 32, swapped operands, no cross-CTA reduction
SK2_CONFIGS = [  # (name, layer, n_rows, R rows/CTA, NT, NWR, WSK, UPW, NACC, CL); a name ending in _rNNN caps the ring at NNN KB
    ('o32h_r100', 'o', 8192, 32, 2, 2, 2, 2, 1, 1),
    ('o8h_r88', 'o', 8192, 32, 4, 1, 4, 1, 2, 1),
    ('pooler32_r144', 'pooler', 4096, 32, 2, 2, 2, 2, 1, 1),
    ('pooler8h_r72', 'pooler', 4096, 16, 1, 2, 2, 4, 1, 1),
    ('qkv32_r208', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 1, 1),
    ('router', 'router', 256, 8, 1, 1, 8, 1, 4, 3),
    ('slice8_r192', 'unpooler', UNPOOLER_SLICE_ROWS, 8, 1, 1, 8, 2, 2, 1),
    ('unpooler32_r144', 'unpooler', 8192, 64, 4, 2, 2, 2, 1, 1),
    # okc_tune (14173ac4) retimed winners, Oct 25 12:30 (search-harness ratios vs production in brackets); pair.py both
    # orders: pooler16 -0.43, unpooler16 -0.60, o16 -0.15, qkv8 -0.12, qkv16 -0.08 us (pooler32 r160 / o32 r88: no gain)
    ('pooler16t_r192', 'pooler', 4096, 32, 2, 2, 2, 4, 1, 1),      # tokr16 [0.973 vs 1.0]
    ('unpooler16t_r72', 'unpooler', 8192, 32, 2, 2, 2, 2, 1, 1),   # tokr16 [0.961 vs 0.969]
    ('qkv8t_r144', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 2, 1),         # tokr8 [0.969 vs 0.979]
    ('qkv16t_r200', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 2, 1),        # tokr16 [0.985 vs 0.994]
    ('o16t_r68', 'o', 8192, 32, 2, 2, 1, 4, 2, 1),                  # tokr16 [0.937 vs 0.957]
]
SK2_PICK = {  # (layer, tokr) -> config name
    ('o', 8): 'o8h_r88',
    ('o', 16): 'o16t_r68',
    ('o', 32): 'o32h_r100',
    ('pooler', 8): 'pooler8h_r72',
    ('pooler', 16): 'pooler16t_r192',
    ('pooler', 32): 'pooler32_r144',
    ('qkv_gate', 8): 'qkv8t_r144',
    ('qkv_gate', 16): 'qkv16t_r200',
    ('qkv_gate', 32): 'qkv32_r208',
    ('router', 8): 'router',
    ('router', 16): 'router',
    ('router', 32): 'router',
    ('unpooler', 8): 'slice8_r192',
    ('unpooler', 16): 'unpooler16t_r72',
    ('unpooler', 32): 'unpooler32_r144',
}
SK2_K = {"pooler": 8192, "unpooler": 4096, "o": 1024, "qkv_gate": 8192, "router": 8192}
USE_SK2 = True
WIDE_BF16 = False  # the wide (RS-wgmma) kernel never beats cuBLAS for BF16 m 33..256


def _sk2_name(layer, m):
    return SK2_PICK[(layer, _sk2_tokr(m))]


def _sk2_tokr(m):
    return 8 if m <= 8 else 16 if m <= 16 else 32


def _sk2_geom(cfg, tokr):
    name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
    hl = layer == "router"
    tu = 2048 if hl else 768
    ups = WSK * UPW
    wby = NWR * WSK * UPW * NT * tu
    xby = ups * tokr * 128
    sst = (xby + wby + 1023) // 1024 * 1024
    nst = -(-(SK2_K[layer] // (ups * 64)) // CL)   # (the largest rank's stages)
    mt = 2 if tokr == 32 else 1
    toks = 16 * mt
    cp = R + 1
    nesc = 4 if not hl else 1   # (3 when the ring has 3 stages; sized for 4 here)
    rp = R + ((40 - (R % 32)) % 32)
    # everything but the ring: alignment pad, barriers, corrections, peer sums, escape table (<= 64 entries), zero row
    extra = (1024 + 16 * 16 + 32 + nesc * ((toks * cp + 3) // 4 * 4) * 4 + ((CL - 1) * WSK * toks * rp * 4 if CL > 1 else 0)
             + 64 * 8 + 128)
    cap_kb = SK2_DEFAULT_RING_CAP_KB
    tail = name.rsplit("_r", 1)
    if len(tail) == 2 and tail[1].isdigit():
        cap_kb = int(tail[1])
    ring = min(cap_kb * 1024, SK2_RING_SMEM_BUDGET_BYTES - extra)
    nstage = max(SK2_MIN_STAGES, min(SK2_MAX_STAGES, nst, ring // sst))
    return hl, nstage


def _sk2_launch_key(ci, tokr, m):
    """sk2 instantiation for config ci at token tile tokr (the public _sk2_src dispatch, as a PTX entry key) and its
    launch geometry."""
    cfg = SK2_CONFIGS[ci]
    name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
    if SK2_PICK.get((layer, tokr)) != name:
        raise RuntimeError(f"sk2: config {name} is not built for tokr {tokr}")
    hl, nstage = _sk2_geom(cfg, tokr)
    mt = 2 if tokr == 32 else 1
    nacc = 1 if (mt == 2 and not hl and nstage >= 4 and NT == 4) else NACC
    pk = tokr == 8 or m < tokr
    return ("sk2", mt, tokr, NT, NWR, WSK, UPW, nstage, not hl, hl, nacc, CL, "f32" if hl else "bf16", pk)


def sk2_tileunits(w):
    """W [N, K] -> [N/8, K/64, 32 lanes, 16] in mma.m16n8k16 B-fragment order: lane (g, t) holds row g and, for each
    k-step j of the 64-k unit, k = 16j + 2t, 2t+1, 2t+8, 2t+9."""
    n, k = w.shape
    t = w.view(n // 8, 8, k // 64, 4, 2, 4, 2)          # [tile, g, unit, j, h, t, p]: k = 64u + 16j + 8h + 2t + p
    return t.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)


def sk2_compress(w):
    """Lossless 12-bit packing of BF16 W [N, K] into B-fragment tile-units [N/8, K/64, 768] (512 B low bytes, lane-major,
    then 256 B of 4-bit codes) + escapes (row, k, delta) that the kernel corrects exactly.  Returns None if unsuitable."""
    n, k = w.shape
    tu = sk2_tileunits(w)
    bits = tu.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi = bits >> 8
    low = bits & 0xFF
    e71 = hi & 0x7F
    sign = hi >> 7
    base, o = _exponent_window(e71)
    code = (sign << 3) | o
    esc = _escapes(e71, base)
    if int(esc.sum()) > n * k // MAX_ESCAPE_DENOMINATOR:
        return None
    T, U = n // 8, k // 64
    c8 = code.to(torch.uint8)
    w0 = c8[..., 0:4] | (c8[..., 4:8] << 4)
    w1 = c8[..., 8:12] | (c8[..., 12:16] << 4)
    codes = torch.cat([w0, w1], dim=-1)                  # [T, U, 32, 8]
    packed = torch.cat([low.to(torch.uint8).reshape(T, U, 512), codes.reshape(T, U, 256)], dim=-1).contiguous()
    idx = esc.nonzero()                                   # [E, 4]: tile, unit, lane, v
    dec_bits = ((((sign << 7) | (base + o)) << 8) | low)[esc]
    wdec = dec_bits.to(torch.int16).view(torch.bfloat16).float()
    wtrue = tu[esc].float()
    delta = wtrue - wdec
    if not bool(((wdec + delta) == wtrue).all()):
        return None
    lane, v = idx[:, 2], idx[:, 3]
    rows = idx[:, 0] * 8 + (lane >> 2)
    cols = idx[:, 1] * 64 + 16 * (v >> 2) + 8 * ((v >> 1) & 1) + 2 * (lane & 3) + (v & 1)
    wbits = (tu[esc].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF).contiguous()   # the original BF16 weights
    return {"packed": packed, "base4": base * BASE4_REPLICATE, "rows": rows, "cols": cols, "wbits": wbits}


CG_CONFIGS = {"qkv_gate": (2, 512), "o": (2, 64), "unpooler": (2, 128), "pooler": (2, 512)}   # ptx: qkv 2x256 -> 2x512   # layer -> (rows per CTA, threads); m = 1
# (v137: pooler m=1 cgemv 2x512 measured -0.34 us vs sk2; 2x256 ties sk2, 4/8 rows or 1 row lose)


def cg_compress(w, rows_per_cta):
    """Row-major 12-bit planes for cgemv (lossless; escapes corrected exactly from a per-CTA table)."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi, low = bits >> 8, bits & 0xFF
    e71, sign = hi & 0x7F, hi >> 7
    base, o = _exponent_window(e71)
    code = ((sign << 3) | o).to(torch.uint8)
    esc = _escapes(e71, base)
    if int(esc.sum()) > n * k // MAX_ESCAPE_DENOMINATOR:
        return None
    g = code.view(n, k // 8, 8)
    C = (g[:, :, 0:4] | (g[:, :, 4:8] << 4)).reshape(n, k // 2).contiguous()
    L = low.to(torch.uint8).contiguous()
    rows, cols = esc.nonzero(as_tuple=True)          # row-major order
    dec = ((((sign[rows, cols] << 7) | (base + o[rows, cols])) << 8) | low[rows, cols]).to(torch.int16).view(torch.bfloat16).float()
    wtrue = w[rows, cols].float()
    delta = (wtrue - dec).contiguous()
    if not bool(((dec + delta) == wtrue).all()):
        return None
    ncta = n // rows_per_cta
    cta = rows // rows_per_cta
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max()) + 1 if rows.numel() else 1
    start = torch.cumsum(counts, 0) - counts
    pos = torch.arange(rows.numel(), device=w.device) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=w.device)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, pos, 0] = (((rows - cta * rows_per_cta) << 16) | cols).to(torch.int32)
    tab[cta, pos, 1] = bits[rows, cols].to(torch.int32)   # the original BF16 weights; the kernel forms the correction
    return {"L": L, "C": C, "tab": tab.contiguous(), "pmax": pmax, "base4": base * BASE4_REPLICATE}


def sk2_stream(tub, n_cfg, R, NT, NWR, WSK, UPW):
    """Stage-major stream [stage][cta][warp][unit][tile][bytes] for the first n_cfg rows."""
    dev = tub.device
    U = tub.shape[1]
    ups = WSK * UPW
    ar = lambda v: torch.arange(v, device=dev)
    s = ar(U // ups).view(-1, 1, 1, 1, 1)
    c = ar(n_cfg // R).view(1, -1, 1, 1, 1)
    w = ar(NWR * WSK).view(1, 1, -1, 1, 1)
    uu = ar(UPW).view(1, 1, 1, -1, 1)
    nt = ar(NT).view(1, 1, 1, 1, -1)
    tile = c * (R // 8) + (w // WSK) * NT + nt
    unit = s * ups + (w % WSK) * UPW + uu
    return tub[tile, unit].contiguous()


SK2_BALANCE = True   # v135: deal 4-row groups to sk2 row blocks so every block carries ~the same number of escapes
SK2_BALANCE_LAYERS = {"qkv_gate"}   # v136: only where it measured a gain (qkv m=8/16 -0.5 us; o/unpooler m=32 lost)


def sk2_balance_perm(w, n_rows, R):
    """Row order for R-row sk2 blocks over the first n_rows rows of w: rows sorted by escape count and snake-dealt, so
    every block holds ~the same number of escapes (the escape warps' work sets the CTA tail). perm[p] = original row."""
    wl = w[:n_rows]
    bits = wl.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    e71 = (bits >> 8) & 0x7F
    base, _ = _exponent_window(e71)
    cnt = _escapes(e71, base).sum(1)
    # 4-row groups are dealt (keeps 4-column output groups contiguous: vector stores in the epilogue)
    G4 = 4
    tcnt = cnt.view(n_rows // G4, G4).sum(1)
    order = torch.argsort(tcnt, descending=True, stable=True)
    TB = R // G4                                   # groups per block
    nb = n_rows // R
    i = torch.arange(n_rows // G4, device=w.device)
    rnd, pos = i // nb, i % nb
    blk = torch.where(rnd % 2 == 0, pos, nb - 1 - pos)
    tperm = torch.empty(n_rows // G4, dtype=torch.long, device=w.device)
    tperm[blk * TB + rnd] = order
    return (tperm.view(-1, 1) * G4 + torch.arange(G4, device=w.device).view(1, G4)).reshape(-1)


def sk2_table_add_perm(tab, pmax, perm, R):
    """Append each CTA's row map (R int32 output columns) after its escapes; entry 0 .y = the map's int2 offset."""
    ncta = tab.shape[0]
    pm2 = pmax + R // 2
    pm2 += pm2 % 2
    out = torch.zeros(ncta, pm2, 2, dtype=torch.int32, device=tab.device)
    out[:, :pmax] = tab
    out[:, pmax:pmax + R // 2] = perm.to(torch.int32).view(ncta, R // 2, 2)
    out[:, 0, 1] = pmax
    return out.contiguous(), pm2


def sk2_table(comp, n_cfg, R):
    """Per-CTA escape table int2 [ncta][pmax]: entry 0 = (count, 0); entries ((row_local << 16) | k, the escaped weight's
    original BF16 bits); the kernel forms the exact correction (w - decode(w)) itself."""
    dev = comp["rows"].device
    rows, cols, delta = comp["rows"], comp["cols"], comp["wbits"]
    keep = rows < n_cfg
    rows, cols, delta = rows[keep], cols[keep], delta[keep]
    ncta = n_cfg // R
    cta = rows // R
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max().item()) + 1 if rows.numel() else 1
    pmax += pmax % 2
    order = torch.argsort(cta.long() * 65536 + cols.long())   # per CTA in k order (the kernel walks K once)
    cta, rows, cols, delta = cta[order], rows[order], cols[order], delta[order]
    start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
    start[1:] = torch.cumsum(counts, 0)
    slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, slot, 0] = (((rows % R) << 16) | cols).to(torch.int32)
    tab[cta, slot, 1] = delta.to(torch.int32)
    return tab.contiguous(), pmax


def sk2_prepare(weights, state):
    state["sk2"] = {}
    dev = weights["o"].device
    shared = {}
    for ci, cfg in enumerate(SK2_CONFIGS):
        name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
        w = weights[layer]
        if layer == "router":
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            T, U = w.shape[0] // 8, w.shape[1] // 64
            tub = torch.cat([sk2_tileunits(hi).contiguous().view(torch.uint8).reshape(T, U, 1024),
                             sk2_tileunits(lo).contiguous().view(torch.uint8).reshape(T, U, 1024)], dim=-1)
            stream = sk2_stream(tub, n_rows, R, NT, NWR, WSK, UPW)
            tab, pmax, b4 = state["dummy"], 0, 0
        else:
            perm = None
            if SK2_BALANCE and CL == 1 and layer in SK2_BALANCE_LAYERS:
                pkey = (layer, n_rows, R)
                bal = state.setdefault("sk2_bal", {})
                if pkey not in bal:
                    pr = sk2_balance_perm(w, n_rows, R)
                    bal[pkey] = (pr, sk2_compress(w[:n_rows][pr].contiguous()))
                perm, comp = bal[pkey]
                if comp is None:
                    perm = None
            if perm is None:
                comp = state.setdefault("sk2_comp", {}).get(layer)
                if comp is None:
                    comp = sk2_compress(w.contiguous())
                    state["sk2_comp"][layer] = comp
            if comp is None:
                continue
            lkey = (layer, n_rows, R, NT, NWR, WSK, UPW, perm is not None)   # configs differing only in NACC / ring depth share a stream
            if lkey not in shared:
                tab, pmax = sk2_table(comp, n_rows, R)
                if perm is not None:
                    tab, pmax = sk2_table_add_perm(tab, pmax, perm, R)
                shared[lkey] = (sk2_stream(comp["packed"], n_rows, R, NT, NWR, WSK, UPW), tab, pmax)
            stream, tab, pmax = shared[lkey]
            b4 = comp["base4"]
        state["sk2"][name] = (ci, stream, tab, pmax, b4, n_rows)
    state.pop("sk2_comp", None)
    state.pop("sk2_bal", None)


def _run_sk2(x, layer, m, n, k, state, dg=0, dbg=None):
    name = _sk2_name(layer, m)
    ci, stream, tab, pmax, b4, n_rows = state["sk2"][name]
    out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    _get_ext().sk2(stream, x, out, tab, pmax, b4, m, n, k, ci, _sk2_tokr(m), dg, state["dummy"] if dbg is None else dbg)
    return out


def _mt_key(m):
    return 0 if m == 1 else 1 if m <= 8 else 2 if m <= 16 else 4 if m <= 32 else 8


# ---------------------------------------------------------------------------
# prepare(): build every weight layout once into `state`. The CUTLASS
# extension builds on a background thread while the weights are compressed.
# ---------------------------------------------------------------------------
def _ensure_skinny_stream(state, name, src, comp, c, kk, n, dev, splits, rgc, wsn, ks, n_cfg):
    """Ensure one skinny decomposition's prepared inputs exist in ``state``:
    the per-CTA weight stream, its split-K counter, and (compressed only) its
    per-CTA escape table. Idempotent: shared decompositions are built once."""
    key = (name, 0 if wsn == 1 else splits, rgc, wsn, ks, n_cfg)
    if key not in state["streams"]:
        state["streams"][key] = build_stream(src, comp, n_cfg, kk, splits, rgc, wsn, ks)
    ckey = (name, splits, rgc, wsn, ks, n_cfg)
    if ckey not in state["cnt"]:
        state["cnt"][ckey] = torch.zeros(n // 16, dtype=torch.int32, device=dev)  # per-config counters
    if comp and (name, splits, rgc, n_cfg) not in state["tabs"]:
        state["tabs"][(name, splits, rgc, n_cfg)] = build_patch_table(c, n_cfg, kk, splits, rgc)


def prepare(weights):
    _get_ext()  # compile now, so a build failure surfaces in prepare(), not mid-run
    # the CUTLASS extension builds in the background (nvcc is a subprocess) while the weights are compressed; started
    # after the main build so the two load_inline calls never overlap
    cut_thread = None
    if CUTLASS_LAYERS and torch.cuda.get_device_capability()[0] >= 9 and _cut_ext is None and _cut_err is None:
        cut_thread = threading.Thread(target=_build_cutlass, daemon=True)
        cut_thread.start()
    dev = weights["qkv_gate"].device
    sm90_ = torch.cuda.get_device_capability()[0] >= 9
    # on sm_90 the sk2 kernels replace the older skinny kernels and the BF16 wide kernel (never faster than cuBLAS)
    old_paths = not (sm90_ and USE_SK2)
    state = {"raw": {}, "cnt": {}, "comp": {}, "mid_cnt": {}, "streams": {}, "tabs": {}, "base4": {}}
    state["dummy"] = torch.zeros(2, dtype=torch.int32, device=dev)
    # split-K partials: kernels run one at a time, so every layer shares one workspace
    ws_floats = 0
    for (lname, mtk), (splits, rgc, wsn, ks) in TMA_CONFIGS.items():
        mmax = {0: 1, 1: 8, 2: 16, 4: 32, 8: 64}[mtk]
        ws_floats = max(ws_floats, splits * mmax * WEIGHT_ROWS[lname])
    for (lname, mm), (splits, rgc, wsn, ks) in TMA_ALT.items():
        ws_floats = max(ws_floats, splits * mm * WEIGHT_ROWS[lname])
    state["ws_shared"] = torch.empty(ws_floats, dtype=torch.float32, device=dev)
    gemm_floats = 0
    for (lname, bn), (nwg, splits, stages) in GEMM_CONFIGS.items():
        gemm_floats = max(gemm_floats, (WEIGHT_ROWS[lname] // (64 * nwg)) * splits * (nwg * 128) * (bn // 2))
    for (lname, tok, nz), (nwg, splits, stages) in WIDE_CONFIGS.items():
        gemm_floats = max(gemm_floats, nz * (WEIGHT_ROWS[lname] // (64 * nwg)) * splits * (nwg * 64) * tok)
    state["mid_ws_shared"] = torch.empty(gemm_floats, dtype=torch.float32, device=dev)
    for name, w in weights.items():
        if name == "router":
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            state["router_hi_t"] = hi.t().contiguous()
            state["router_f32"] = w.float().contiguous()   # the router GEMV (m = 1) reads the FP32 weights as given
            state["router_lo_t"] = lo.t().contiguous()
            state["router_cat"] = torch.cat([hi, lo], dim=1).contiguous()   # gemm90 fallback (m 33..256), rk
            state["rk_zc"] = torch.zeros(8, dtype=torch.int32, device=w.device)   # rk: grid counters, one per token-tile count
            # hi and lo tiles of the same k-step back to back: [rg, s, 2, 32, 8]
            src = torch.stack([pack_fragments(hi), pack_fragments(lo)], dim=2).contiguous()
            comp, kk = False, w.shape[1]
            c = None
            # wide kernel stream: [rb][unit][warp][hi 4 k-steps x 512 B | lo 4 k-steps x 512 B], 64-row blocks
            nrg_r = w.shape[0] // 16
            u_all = w.shape[1] // 64
            t = src.view(nrg_r, u_all, 4, 2, 32, 8).permute(0, 1, 3, 2, 4, 5).contiguous()   # [rg, u, hl, 4, 32, 8]
            nwg_r = WIDE_CONFIGS[("router", 128, 1)][0]
            t = t.view(nrg_r // (4 * nwg_r), 4 * nwg_r, u_all, 2 * 4 * 32 * 8).permute(0, 2, 1, 3).contiguous()
            del t
            for (lname, tok, nz), (nwg, splits, stages) in WIDE_CONFIGS.items():
                if lname == "router":
                    state["cnt"][("router", "wide", tok, nz)] = torch.zeros(w.shape[0] // 16, dtype=torch.int32, device=dev)
        else:
            w = w.contiguous()
            state["raw"][name] = w
            if name in CG_CONFIGS:
                wc = w[:UNPOOLER_SLICE_ROWS] if name == "unpooler" else w   # the unpooler at m = 1 is the slice
                cg = cg_compress(wc.contiguous(), CG_CONFIGS[name][0])
                if cg is not None:
                    state.setdefault("cg", {})[name] = cg
            if name in TORCHT_LAYERS and sm90_:
                state.setdefault("rawT", {})[name] = w.t().contiguous()
            c = pack_compressed(w) if name in COMPRESSED_LAYERS else None
            if c is not None:
                src, comp = c["packed"].transpose(0, 1).contiguous(), True  # [rg, u, 3, 32, 16]
                state["base4"][name] = c["base4"]
                del c["packed"]
            else:
                src, comp = pack_fragments(w), False
            kk = w.shape[1]
        n = w.shape[0]
        state["comp"][name] = comp
        for (lname, mtk), (splits, rgc, wsn, ks) in TMA_CONFIGS.items():
            if lname != name or not old_paths:
                continue
            n_cfg = UNPOOLER_SLICE_ROWS if (name == "unpooler" and mtk <= 1) else n
            _ensure_skinny_stream(state, name, src, comp, c, kk, n, dev, splits, rgc, wsn, ks, n_cfg)
        if comp and old_paths:
            for (lname, mm), (splits, rgc, wsn, ks) in TMA_ALT.items():
                if lname != name:
                    continue
                n_cfg = UNPOOLER_SLICE_ROWS if (name == "unpooler" and mm <= 8) else n
                _ensure_skinny_stream(state, name, src, comp, c, kk, n, dev, splits, rgc, wsn, ks, n_cfg)
        for (lname, tok, nz), (nwg, splits, stages) in WIDE_CONFIGS.items():
            if lname != name or not comp or not (old_paths or WIDE_BF16):   # unused on sm_90 (cuBLAS / gq / gqx)
                continue
            rgc = 4 * nwg
            key = (name, 0, rgc, 1, 4, n)
            if key not in state["streams"]:
                state["streams"][key] = build_stream(src, comp, n, kk, splits, rgc, 1, 4)
            if (name, splits, rgc, n) not in state["tabs"]:
                state["tabs"][(name, splits, rgc, n)] = build_patch_table(c, n, kk, splits, rgc)
            state["cnt"][(name, "wide", tok, nz)] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
        del src
        state["mid_cnt"][name] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
    state["sm90"] = sm90_
    state["nsm"] = torch.cuda.get_device_properties(dev).multi_processor_count   # rk: one resident CTA per SM
    state["old_paths"] = old_paths
    sk2_prepare(weights, state)
    if cut_thread is not None:
        cut_thread.join(timeout=CUTLASS_BUILD_TIMEOUT)   # ~70-80 s on an H200 pod; never let it threaten prepare's limit
        if cut_thread.is_alive():
            print(f"[okc] CUTLASS route off: build still running after {CUTLASS_BUILD_TIMEOUT} s", file=sys.stderr)
    if _cut_ext is not None and (cut_thread is None or not cut_thread.is_alive()):
        # Persistent scheduler workspace: a few KB at most, sized with headroom.
        state["cut_ws"] = torch.zeros(1 << 20, dtype=torch.uint8, device=dev)
        state["cut_layers"] = set(CUTLASS_LAYERS) & set(state["raw"])
    elif _cut_err is not None:
        print(f"[okc] CUTLASS route off: {_cut_err}", file=sys.stderr)
    _n_prepare(weights, state)   # fork N: m = 256 PTX GEMM (validated by the selftest, picked by the autotuner)
    _ro_prepare(weights, state)   # fork S: router m 33..256 (validated by the selftest, picked by the autotuner)
    _j_prepare(weights, state)    # fork J: j12, m <= 32
    _sk2b_prepare(weights, state)   # fork J: escape-balanced pooler sk2
    _gv_prepare(weights, state)     # fork S: m = 1 GEMV on the 11-bit code (qkv_gate, pooler)
    _qx_prepare(weights, state)     # booth-algo decode session: qkv_gate m 129..256 (mid-K exchange)
    _w12s_prepare(weights, state)   # bf16-port: unpooler m 17..32 (12-bit RS-wgmma)
    _selftest(weights, state)
    _autotune(weights, state)
    torch.cuda.empty_cache()
    return state


# ---------------------------------------------------------------------------
# Routing, selftest, autotune. The static route maps (layer, m) to a family;
# _candidates adds the autotuner alternatives; _autotune times them as CUDA
# graph replays from a cold L2 and keeps the fastest per (layer, m) in
# state["choice"]. An untuned m in _nearby_choice takes its bucket's choice.
# ---------------------------------------------------------------------------
# Which implementation runs a (layer, m): "skinny" (TMA-streamed tensor-core GEMV, m <= 32),
# "gemm" (TMA + wgmma split-K GEMM, sm_90, m <= 256) or "torch" (cuBLAS, as SGLang).
ROUTE_BF16 = [(32, "skinny"), (256, "wide")]
WIDE_SM80_TEST = False  # local check of the wide kernel's sm_80 path
ROUTE_ROUTER = [(32, "skinny"), (256, "torch")]   # ptx: router wide/gemm candidates removed (rk + cuBLAS remain)


def _route(layer, m, sm90):
    for mmax, r in (ROUTE_ROUTER if layer == "router" else ROUTE_BF16):
        if m <= mmax:
            return r
    return "torch"


USE_RK = True   # v141: router m 33..256 candidate 'rk' (order-dependent FP32 adds; stress compares it by tolerance)


def _route_key(layer, m, route):
    if route == "sk2":
        return (layer, route, _sk2_name(layer, m), _sk2_tokr(m))
    if route == "skinny":
        return (layer, route, _mt_key(m))
    if route == "wide":
        return (layer, route) + _wide_key(m)
    if route == "rk":
        return (layer, route, (m + 63) // 64)
    if route == "sk2b":
        return (layer, route, _sk2_name(layer, m), _sk2_tokr(m))
    if route == "j12":
        return (layer, route, _j_bucket(m))
    return (layer, route, 64 if m <= 64 else 128 if m <= 128 else 256)


SELFTEST_M = (1, 8, 16, 32, 33, 128, 200, 256)


def _selftest(weights, state):
    """Run every custom path once on a random input against an FP64 reference; disable (-> cuBLAS) any path that
    does not match.  Guards against a kernel that misbehaves on a GPU this file was not tested on."""
    state["disabled"] = set()
    g = torch.Generator(device=weights["o"].device)
    g.manual_seed(SELFTEST_SEED)
    for layer, w in weights.items():
        n, k = w.shape
        for m in SELFTEST_M:
            nn = UNPOOLER_SLICE_ROWS if (layer == "unpooler" and m <= 8) else n
            x = torch.randn(m, k, device=w.device, generator=g).to(torch.bfloat16)
            ref = x.double() @ w[:nn].double().T
            if layer != "router":
                ref = ref.to(torch.bfloat16).double()
            tol = 2e-5 if layer == "router" else 5e-3
            for ch in _candidates(layer, m, state):
                if ch[0] == "torch":
                    continue
                key = (("skinny_alt", layer, m) if (ch[0] == "skinny" and ch[2][0] == "alt")
                       else _route_key(layer, m, ch[0]))
                try:
                    out = _run(ch, x, layer, m, nn, k, state).double()
                    torch.cuda.synchronize()
                    err = ((out - ref).norm() / ref.norm()).item()
                except RuntimeError as e:  # launch failure -> fall back
                    err = float("inf")
                    print(f"[okc] selftest {layer} m={m} {ch[0]}: {e}", file=sys.stderr)
                if not err < tol:
                    state["disabled"].add(key)
                    print(f"[okc] selftest {layer} m={m} {ch[0]}: rel err {err:.3e} -> disabled", file=sys.stderr)


# ---------------------------------------------------------------------------
# Running one projection: each _run_* allocates a fresh output and launches
# one route. Nothing is cached across calls.
# ---------------------------------------------------------------------------
def _run_skinny(x, layer, m, n, k, state, cfg, tu_key, dg=0):
    splits, rg, wsn, ks = cfg
    mtk = _mt_key(m)
    out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    stream = state["streams"][(layer, 0 if wsn == 1 else splits, rg, wsn, ks, n)]
    cnt = state["cnt"][(layer, splits, rg, wsn, ks, n)]
    fn = _get_ext().skinny_tma_a
    if state["comp"][layer]:
        tab, pmax = state["tabs"][(layer, splits, rg, n)]
        fn(stream, x, out, state["ws_shared"], cnt, tab, pmax, state["base4"][layer], m, n, k, k, splits,
           max(mtk, 1), rg, wsn, 1, WEIGHT_ROWS[layer] // 16, ks, dg)
    else:
        # Uncompressed: no escapes, so the patch table is the dummy and
        # pmax/base4 are 0 (the kernel skips exact correction).
        fn(stream, x, out, state["ws_shared"], cnt, state["dummy"], 2, 0, m, n, k, k, splits,
           max(mtk, 1), rg, wsn, 0, WEIGHT_ROWS[layer] // 16, ks, dg)
    return out


def _run_wide(x, layer, m, n, k, state):
    tok, nz = _wide_key(m)
    nwg, splits, _ = WIDE_CONFIGS[(layer, tok, nz)]
    rgc = 4 * nwg
    if layer == "router":
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        tab, pmax, b4 = state["dummy"], 0, 0
    else:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        (tab, pmax), b4 = state["tabs"][(layer, splits, rgc, n)], state["base4"][layer]
    wst = state["router_cat"] if layer == "router" else state["streams"][(layer, 0, rgc, 1, 4, n)]
    _get_ext().wide(wst, x, out, state["mid_ws_shared"],
                    state["cnt"][(layer, "wide", tok, nz)], tab, pmax, b4, m, n, k, splits, nwg, tok)
    return out


def _run_gemm(x, layer, m, n, k, state):
    bn = 64 if m <= 64 else 128 if m <= 128 else 256
    nwg, splits, _ = GEMM_CONFIGS[(layer, bn)]
    out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    w = state["router_cat"] if layer == "router" else state["raw"][layer]
    _get_ext().gemm90(w, state["dummy"], x, out, state["mid_ws_shared"], state["mid_cnt"][layer], m, n, w.shape[1], k,
                      splits, nwg, bn, 0)
    return out


def _run_torch(x, layer, m, n, k, state):
    if layer == "router":
        acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
        return acc
    return F.linear(x, state["raw"][layer][:n])   # what SGLang's bf16 dispatch runs on H200


def _run(choice, x, layer, m, n, k, state):
    kind = choice[0]
    if kind == "skinny":
        return _run_skinny(x, layer, m, n, k, state, choice[1], choice[2])
    if kind == "wide":
        return _run_wide(x, layer, m, n, k, state)
    if kind == "sk2":
        return _run_sk2(x, layer, m, n, k, state)
    if kind == "gemm":
        return _run_gemm(x, layer, m, n, k, state)
    if kind == "gq":
        return _run_gq(x, layer, m, n, k, state)
    if kind == "gqx":
        return _run_gqx(x, layer, m, n, k, state)
    if kind == "cgemv":   # m = 1: 12-bit compressed GEMV (qkv, o, unpooler slice, pooler)
        cg = state["cg"][layer]
        rows, nth = CG_CONFIGS[layer]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _get_ext().cgemv(cg["L"], cg["C"], x, cg["tab"], cg["pmax"], out, cg["base4"], rows, nth)
        return out
    if kind == "sgemv":   # unpooler slice, m = 1: BF16 weights straight from memory (4 rows per CTA)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _get_ext().sgemv(state["raw"][layer], x, out, n)
        return out
    if kind == "rgemv":   # router, m = 1: FP32 weights straight from memory (one row per CTA)
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        _get_ext().rgemv(state["router_f32"], x, out, m)
        return out
    if kind == "cutlass":   # m 129..256: CUTLASS pingpong 128x64 (see CUTLASS_SRC)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _cut_ext.cut_gemm(state["raw"][layer], x, out, state["cut_ws"])
        return out
    if kind == "n256":   # fork N: PTX GEMM, m 33..128 (pooler) and 129..256 (see _n_prepare)
        return _run_n256(x, layer, m, n, k, state)
    if kind == "ro":   # fork S: router PTX GEMM, m 33..256 (see _ro_prepare)
        return _run_ro(x, layer, m, n, k, state)
    if kind == "j12":   # fork J: 12-bit PTX kernel, m <= 32 (see _j_prepare)
        return state["j12"][(layer, _j_bucket(m))](x)
    if kind == "sk2b":   # fork J: escape-balanced pooler sk2 (see _sk2b_prepare)
        return _run_sk2b(x, layer, m, n, k, state)
    if kind == "gv":   # fork S: m = 1 GEMV on the 11-bit code (see _gv_prepare)
        return _run_gv(x, layer, m, n, k, state)
    if kind == "qx":   # booth-algo decode session: qkv_gate m 129..256 (see _qx_prepare)
        return _run_qx(x, layer, m, n, k, state)
    if kind == "w12s":   # bf16-port: unpooler m 17..32 (see _w12s_prepare)
        return _run_w12s(x, layer, m, n, k, state)
    if kind == "rk":   # router m 33..256: dedicated split-K GEMM with order-dependent FP32 adds (see RK_SRC)
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        _get_ext().rk(state["router_cat"], x, out, _rk_splits(m, state["nsm"]), state["rk_zc"])
        return out
    if kind == "torchT":   # cuBLAS on a K-major copy of W: a different (faster) kernel choice for unpooler m=128
        return torch.mm(x, state["rawT"][layer])
    return _run_torch(x, layer, m, n, k, state)


RK_SPLITS = {1: 16, 2: 12, 3: 10, 4: 8}   # token tiles of 64 -> K splits (grid 4 x ntt x S <= 128; pod/rk.py sweep)


def _rk_splits(m, nsm=132):
    """K splits for m tokens: the measured table, capped so the grid (4 x ntt x S, one CTA per SM, all resident: the
    in-kernel clear waits for every CTA) fits the GPU's SMs."""
    ntt = (m + 63) // 64
    return max(1, min(RK_SPLITS[ntt], nsm // (4 * ntt)))


def _static_choice(layer, m, state):
    route = _route(layer, m, state["sm90"])
    if not state.get("old_paths", True):
        if route == "skinny":
            route = "sk2" if (_sk2_name(layer, m) in state.get("sk2", {})
                              and _route_key(layer, m, "sk2") not in state.get("disabled", ())) else "torch"
        elif route == "wide" and layer != "router" and not WIDE_BF16:
            route = "torch"
    if route != "torch" and _route_key(layer, m, route) in state.get("disabled", ()):
        # fall back: router -> the wgmma GEMM (validated earlier) when possible, else cuBLAS
        route = "gemm" if (layer == "router" and route == "wide" and state["sm90"]
                           and _route_key(layer, m, "gemm") not in state["disabled"]) else "torch"
    if route == "skinny":
        mtk = _mt_key(m)
        return ("skinny", TMA_CONFIGS[(layer, mtk)], (layer, mtk))
    return (route,)


def _candidates(layer, m, state):
    """Implementations worth timing for (layer, m): the static choice, alternative skinny configs, cuBLAS."""
    c = [_static_choice(layer, m, state)]
    if c[0][0] == "skinny" and (layer, m) in TMA_ALT and ("skinny_alt", layer, m) not in state["disabled"]:
        c.append(("skinny", TMA_ALT[(layer, m)], ("alt", layer, m)))
    if (c[0][0] == "wide" and layer == "router" and state["sm90"]
            and _route_key(layer, m, "gemm") not in state["disabled"]):
        c.append(("gemm",))
    if (m <= 32 and c[0][0] != "sk2" and _sk2_name(layer, m) in state.get("sk2", {})
            and _route_key(layer, m, "sk2") not in state["disabled"]):
        c.insert(0, ("sk2",))
    if (USE_GQ and state["sm90"] and 32 < m <= 256 and layer != "router" and (layer, _gq_bn(m)) in GQ_CONFIGS
            and _route_key(layer, m, "gq") not in state["disabled"]):
        c.insert(0, ("gq",))
    if (USE_GQX and state["sm90"] and 32 < m <= 256 and layer != "router" and (layer, _gqx_bn(m)) in GQX_CONFIGS
            and _route_key(layer, m, "gqx") not in state["disabled"]):
        c.insert(0, ("gqx",))
    if layer == "router" and m == 1 and "router_f32" in state:
        c.insert(0, ("rgemv",))
    if (USE_RK and layer == "router" and 32 < m <= 256 and state["sm90"] and "rk_zc" in state and state.get("nsm", 0) >= 16
            and _route_key(layer, m, "rk") not in state["disabled"]):
        c.insert(0, ("rk",))
    if layer == "unpooler" and m == 1:
        c.insert(0, ("sgemv",))
    if m == 1 and layer in state.get("cg", {}) and _route_key(layer, m, "cgemv") not in state["disabled"]:
        c.insert(0, ("cgemv",))
    if layer in TORCHT_LAYERS and 32 < m <= 256 and layer in state.get("rawT", {}):
        c.append(("torchT",))
    if (128 < m <= 256 and layer in state.get("cut_layers", ()) and _cut_ext is not None
            and _route_key(layer, m, "cutlass") not in state["disabled"]):
        c.append(("cutlass",))
    if ((layer, _n256_bucket(m)) in state.get("n256", {}) and x_ok_n256(layer, m, state)
            and _route_key(layer, m, "n256") not in state["disabled"]):
        c.insert(0, ("n256",))   # fork N
    if (layer == "router" and _ro_bucket(m) in state.get("ro", {})
            and _route_key(layer, m, "ro") not in state["disabled"]):
        c.insert(0, ("ro",))   # fork S
    if (m <= 32 and (layer, _j_bucket(m)) in state.get("j12", {})
            and _route_key(layer, m, "j12") not in state["disabled"]):
        c.append(("j12",))   # fork J
    if (m <= 32 and _sk2_name(layer, m) in state.get("sk2b", {})
            and _route_key(layer, m, "sk2b") not in state["disabled"]):
        c.append(("sk2b",))   # fork J
    if m == 1 and layer in state.get("gv", {}) and _route_key(layer, m, "gv") not in state["disabled"]:
        c.append(("gv",))   # fork S
    if (layer == "qkv_gate" and 128 < m <= 256 and "qx" in state
            and _route_key(layer, m, "qx") not in state["disabled"]):
        c.append(("qx",))   # booth-algo decode session
    if ((layer, _w12s_bucket(m)) in state.get("w12s", {})
            and _route_key(layer, m, "w12s") not in state["disabled"]):
        c.append(("w12s",))   # bf16-port
    if c[-1][0] != "torch" and all(ch[0] != "torch" for ch in c):
        c.append(("torch",))
    return c


def x_ok_n256(layer, m, state):
    c = state["n256"][(layer, _n256_bucket(m))][0]
    return m <= c.MT * c.BN   # (tokens-as-M: BN = 64 tokens per tile)


AUTOTUNE = True
TUNE_M = (1, 16, 32, 8, 128, 256)   # the scored token counts


def _autotune(weights, state):
    """Time each candidate as a CUDA graph replay from a cold L2 (a read sweep larger than L2 before every replay,
    per-replay events, candidates interleaved), on synthetic activations (reads only the weights), and keep the
    fastest per (layer, m)."""
    state["choice"] = {}
    if not AUTOTUNE:
        return
    dev = weights["o"].device
    flush = torch.ones(L2_FLUSH_ROWS, 1024, dtype=torch.float32, device=dev)  # read-only sweep
    sink = torch.empty(flush.shape[1], dtype=torch.float32, device=dev)
    g = torch.Generator(device=dev)
    g.manual_seed(AUTOTUNE_SEED)
    reps = AUTOTUNE_REPS
    for m in TUNE_M:
        for layer, w in weights.items():
            n = UNPOOLER_SLICE_ROWS if (layer == "unpooler" and m <= 8) else w.shape[0]
            k = w.shape[1]
            cands = _candidates(layer, m, state)
            if len(cands) < 2:
                continue
            x = torch.randn(m, k, device=dev, generator=g).to(torch.bfloat16)
            graphs = []
            for ch in cands:
                _run(ch, x, layer, m, n, k, state)
                torch.cuda.synchronize()
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr):
                    _run(ch, x, layer, m, n, k, state)
                graphs.append(gr)
            evs = []
            for r in range(reps):
                order = range(len(cands)) if r % 2 == 0 else reversed(range(len(cands)))
                for i in order:
                    torch.sum(flush, dim=0, out=sink)
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    graphs[i].replay()
                    e1.record()
                    evs.append((i, e0, e1))
            torch.cuda.synchronize()
            per = [[] for _ in cands]
            for i, e0, e1 in evs:
                per[i].append(e0.elapsed_time(e1))
            med = [sorted(v)[len(v) // 2] for v in per]
            best = min(range(len(cands)), key=lambda i: med[i])
            state["choice"][(layer, m)] = cands[best]
            # CUTLASS is tuned for the scored m only (its partial token tiles are slow: m=129 +14 us, m=200 +4 us vs
            # cuBLAS): other m of the bucket take the best other candidate
            alt = [i for i in range(len(cands)) if cands[i][0] != "cutlass"]
            if alt:
                state.setdefault("choice_alt", {})[(layer, m)] = cands[min(alt, key=lambda i: med[i])]
            state.setdefault("tune_log", []).append((layer, m, [(c[0], round(1000 * v, 2)) for c, v in zip(cands, med)]))
            del graphs
    del flush
    torch.cuda.synchronize()
    # one line per shape in the run's log: candidate times (us, raw graph replay incl. ~4 us replay cost) and the pick
    for layer, m, tl in state.get("tune_log", []):
        ch = state["choice"][(layer, m)]
        desc = " ".join(f"{name}{'/' + 'x'.join(map(str, c[1])) if c[0] == 'skinny' else ''}={t}"
                        for (name, t), c in zip(tl, _candidates(layer, m, state)))
        pick = ch[0] + ("/" + "x".join(map(str, ch[1])) if ch[0] == "skinny" else "")
        print(f"[okc] tune {layer} m={m}: {desc} -> {pick}", file=sys.stderr)
    print(f"[okc] disabled: {sorted(state['disabled'])}", file=sys.stderr)


# Untuned m whose bucket pick is slower than SGLang's call (fork B, 2026-10-29; jtime sweep of all 5 layers x 21 untuned
# m and every autotune candidate of each bucket, evidence/proj-bf16-v5-20261029): (layer, bucket pick) -> the smallest
# untuned m of the bucket that keeps the pick; a smaller untuned m runs SGLang's call ("torch"). Only the pooler's n256
# (m 33..128 bucket) is slower there: 0.57-0.95x at m 33..110, where more than 16 rows of its 64-token tile lie past m
# (TMA out-of-bounds fills), and 1.09-1.29x from m 112 on (116 leaves a margin). Every other pick measured >= 0.99x.
NEARBY_MIN_M = {("pooler", "n256"): 116}


def _nearby_choice(layer, m, state):
    """An untuned m takes the choice tuned for the scored m of its bucket (1 | 2-8 | 9-16 | 17-32 | 33-128 |
    129-256): every implementation handles any m of its bucket."""
    tm = 1 if m <= 1 else 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else 128 if m <= 128 else 256 if m <= 256 else 0
    if not tm:
        return None
    if tm == 256 and m != 256 and layer != "router":
        # an untuned m in 129..255 runs SGLang's own call (F.linear): the m=256 picks (CUTLASS, gqx, torchT) were
        # only timed at m=256 and some lose to cuBLAS at partial tiles (pooler CUTLASS m=129 +14 us, unpooler
        # torchT m=240 +11%)
        return ("torch",)
    ch = state.get("choice", {}).get((layer, tm))
    if ch is None:
        return None
    if ch[0] == "cutlass" and m != tm:
        ch = state.get("choice_alt", {}).get((layer, tm))
        if ch is None:
            return None
    if ch[0] == "gq" and (layer, _gq_bn(m)) not in GQ_CONFIGS:
        return None
    if m != tm and m < NEARBY_MIN_M.get((layer, ch[0]), 0):
        return ("torch",)   # slower than SGLang's call at this untuned m (see NEARBY_MIN_M)
    return ch


# ---------------------------------------------------------------------------
# Entry point: the harness calls prepare(weights) once, then kernel_fn per call.
# ---------------------------------------------------------------------------
def kernel_fn(data, state):
    x = data["x"]
    cfg = data["config"]
    layer, m, n, k = cfg["layer"], cfg["m"], cfg["n"], cfg["k"]
    choice = state.get("choice", {}).get((layer, m)) or _nearby_choice(layer, m, state) or _static_choice(layer, m, state)
    out = _run(choice, x, layer, m, n, k, state)
    return out


_BFP_ENTRIES = {   # route key -> kernel (template instance) in _BFP_SRC
    ('cgemv', 2, 128, 4096): 'cgemv_kernel<2, 128, 4096>',
    ('cgemv', 2, 512, 8192): 'cgemv_kernel<2, 512, 8192>',
    ('cgemv', 2, 64, 1024): 'cgemv_kernel<2, 64, 1024>',
    ('gq', 128, 1, 8, 2): 'gq_kernel<128, 1, 8, 2>',
    ('gq', 64, 1, 10, 2): 'gq_kernel<64, 1, 10, 2>',
    ('gqx', 128, 1, 8, 3): 'gqx_kernel<128, 1, 8, 3, true>',
    ('rgemv', 1, 1): 'rgemv_kernel<1, 1>',
    ('rk',): 'rk_kernel',
    ('sgemv', 4, 512, 4096): 'sgemv_kernel<4, 512, 4096>',
    ('sk2', 1, 16, 1, 1, 8, 1, 6, False, True, 4, 3, 'f32', False): 'sk2_kernel<1, 16, 1, 1, 8, 1, 6, false, true, 4, 3, float, false>',
    ('sk2', 1, 16, 1, 1, 8, 1, 6, False, True, 4, 3, 'f32', True): 'sk2_kernel<1, 16, 1, 1, 8, 1, 6, false, true, 4, 3, float, true>',
    ('sk2', 1, 8, 1, 1, 8, 1, 6, False, True, 4, 3, 'f32', True): 'sk2_kernel<1, 8, 1, 1, 8, 1, 6, false, true, 4, 3, float, true>',
    ('sk2', 1, 8, 1, 1, 8, 2, 4, True, False, 2, 1, 'bf16', True): 'sk2_kernel<1, 8, 1, 1, 8, 2, 4, true, false, 2, 1, __nv_bfloat16, true>',
    ('sk2', 1, 8, 1, 2, 2, 4, 3, True, False, 1, 1, 'bf16', True): 'sk2_kernel<1, 8, 1, 2, 2, 4, 3, true, false, 1, 1, __nv_bfloat16, true>',
    ('sk2', 1, 8, 3, 1, 4, 2, 5, True, False, 2, 1, 'bf16', True): 'sk2_kernel<1, 8, 3, 1, 4, 2, 5, true, false, 2, 1, __nv_bfloat16, true>',
    ('sk2', 1, 8, 4, 1, 4, 1, 4, True, False, 2, 1, 'bf16', True): 'sk2_kernel<1, 8, 4, 1, 4, 1, 4, true, false, 2, 1, __nv_bfloat16, true>',
    ('sk2', 2, 32, 1, 1, 8, 1, 4, False, True, 4, 3, 'f32', False): 'sk2_kernel<2, 32, 1, 1, 8, 1, 4, false, true, 4, 3, float, false>',
    ('sk2', 2, 32, 1, 1, 8, 1, 4, False, True, 4, 3, 'f32', True): 'sk2_kernel<2, 32, 1, 1, 8, 1, 4, false, true, 4, 3, float, true>',
    ('sk2', 2, 32, 2, 2, 2, 2, 3, True, False, 1, 1, 'bf16', False): 'sk2_kernel<2, 32, 2, 2, 2, 2, 3, true, false, 1, 1, __nv_bfloat16, false>',
    ('sk2', 2, 32, 2, 2, 2, 2, 3, True, False, 1, 1, 'bf16', True): 'sk2_kernel<2, 32, 2, 2, 2, 2, 3, true, false, 1, 1, __nv_bfloat16, true>',
    ('sk2', 2, 32, 2, 2, 2, 2, 5, True, False, 1, 1, 'bf16', False): 'sk2_kernel<2, 32, 2, 2, 2, 2, 5, true, false, 1, 1, __nv_bfloat16, false>',
    ('sk2', 1, 16, 2, 2, 1, 4, 3, True, False, 2, 1, 'bf16', False): 'sk2_kernel<1, 16, 2, 2, 1, 4, 3, true, false, 2, 1, __nv_bfloat16, false>',
    ('sk2', 2, 32, 2, 2, 2, 2, 5, True, False, 1, 1, 'bf16', True): 'sk2_kernel<2, 32, 2, 2, 2, 2, 5, true, false, 1, 1, __nv_bfloat16, true>',
    ('sk2', 2, 32, 3, 1, 4, 2, 4, True, False, 1, 1, 'bf16', False): 'sk2_kernel<2, 32, 3, 1, 4, 2, 4, true, false, 1, 1, __nv_bfloat16, false>',
    ('sk2', 2, 32, 3, 1, 4, 2, 4, True, False, 1, 1, 'bf16', True): 'sk2_kernel<2, 32, 3, 1, 4, 2, 4, true, false, 1, 1, __nv_bfloat16, true>',
    ('sk2', 2, 32, 4, 2, 2, 2, 3, True, False, 1, 1, 'bf16', False): 'sk2_kernel<2, 32, 4, 2, 2, 2, 3, true, false, 1, 1, __nv_bfloat16, false>',
    ('sk2', 2, 32, 4, 2, 2, 2, 3, True, False, 1, 1, 'bf16', True): 'sk2_kernel<2, 32, 4, 2, 2, 2, 3, true, false, 1, 1, __nv_bfloat16, true>',
    ('sk2', 1, 16, 2, 2, 1, 4, 3, True, False, 2, 1, 'bf16', True): 'sk2_kernel<1, 16, 2, 2, 1, 4, 3, true, false, 2, 1, __nv_bfloat16, true>',
    ('sk2', 1, 16, 2, 2, 2, 2, 3, True, False, 1, 1, 'bf16', False): 'sk2_kernel<1, 16, 2, 2, 2, 2, 3, true, false, 1, 1, __nv_bfloat16, false>',
    ('sk2', 1, 16, 2, 2, 2, 2, 3, True, False, 1, 1, 'bf16', True): 'sk2_kernel<1, 16, 2, 2, 2, 2, 3, true, false, 1, 1, __nv_bfloat16, true>',
    ('sk2', 1, 16, 2, 2, 2, 4, 4, True, False, 1, 1, 'bf16', False): 'sk2_kernel<1, 16, 2, 2, 2, 4, 4, true, false, 1, 1, __nv_bfloat16, false>',
    ('sk2', 1, 16, 2, 2, 2, 4, 4, True, False, 1, 1, 'bf16', True): 'sk2_kernel<1, 16, 2, 2, 2, 4, 4, true, false, 1, 1, __nv_bfloat16, true>',
    ('sk2', 1, 16, 3, 1, 4, 2, 5, True, False, 2, 1, 'bf16', False): 'sk2_kernel<1, 16, 3, 1, 4, 2, 5, true, false, 2, 1, __nv_bfloat16, false>',
    ('sk2', 1, 16, 3, 1, 4, 2, 5, True, False, 2, 1, 'bf16', True): 'sk2_kernel<1, 16, 3, 1, 4, 2, 5, true, false, 2, 1, __nv_bfloat16, true>',
}

# ---- the kernels: plain CUDA text, built at first use (see the header) ----
from cuda.bindings import driver as cu



# ---------------------------------------------------------------- run-time CUDA builds (plain CUDA text in this file)
# The builder below is d1-tail's compliant/cu_builder.py splice section (d650a4b2; only its layer-only _cu_handles is
# left out), copied so the decode-layer file and
# this file share the same loader code (booth-algo workers d1-tail / moe-rw, 2026-11-03): each module's CUDA text is
# compiled during prepare() by nvcc through torch.utils.cpp_extension.load (no torch headers in the translation unit;
# NVRTC 13 as the fallback), and the kernels' CUfunction handles come from cudaGetFuncBySymbol, so the driver-API
# launchers in this file keep working. These names are the ones the builder expects.
import time as _px_time
_px_ct = ctypes
_px_cu = cu
_px_STATS = {"compile_s": {}}


def _px_ok(r, what="driver call"):
    err = r[0]
    if err != _px_cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuda: {what} failed: CUDA driver error {err}")
    return r[1] if len(r) > 1 else None


def _px_helper():
    """No toolkit PTX-compiler helper in this file: the NVRTC fallback's PTX is JIT-compiled by the driver."""
    return None


_px_CU = {}     # name -> (CUDA text, kernel expressions, nvcc device flags, the kernels' short names)
_CU_LIBS = []   # the loaded libraries (kept alive)


def _cu_add(name, cu, kernels, flags):
    """Register a CUDA module. kernels: [expr, ...] for short names k0, k1, ..., or {short name: expr}; each expr is
    a C++ kernel name (templates allowed) whose address the module's getter takes."""
    if isinstance(kernels, dict):
        short, exprs = list(kernels), list(kernels.values())
    else:
        short, exprs = [f"k{i}" for i in range(len(kernels))], list(kernels)
    _px_CU[name] = (cu, tuple(exprs), tuple(flags), tuple(short))


def _cu_getter(kernels):
    """Host function appended to a module's text: each kernel's CUfunction, so the driver-API launchers keep working."""
    out = ['#include <cuda_runtime.h>', 'extern "C" int okc_mod_fns(void** out) {', '  cudaFunction_t f;']
    for i, k in enumerate(kernels):
        out.append(f'  if (cudaGetFuncBySymbol(&f, (const void*)&{k}) != cudaSuccess) return {i + 1};')
        out.append(f'  out[{i}] = (void*)f;')
    return "\n".join(out + ['  return 0;', '}']) + "\n"


def _cu_build(name):
    """Plain CUDA source compiled at run time via torch.utils.cpp_extension.load (same mechanism as load_inline),
    without torch headers in the TU; one shared library per module. Returns the library's path."""
    import hashlib
    import torch.utils.cpp_extension as _ce
    cu, kernels, flags = _px_CU[name][:3]
    src = cu + "\n" + _cu_getter(kernels)
    full = "okc_cu_%s_%s" % (name, hashlib.sha256((src + "\0".join(flags)).encode()).hexdigest()[:16])
    bdir = _ce._get_build_directory(full, verbose=False)
    path = os.path.join(bdir, name + ".cu")
    with open(path, "w") as fh:
        fh.write(src)
    _ce.load(name=full, sources=[path], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", *flags],
             build_directory=bdir, is_python_module=False, verbose=False)
    return os.path.join(bdir, full + ".so")


# NVRTC (fallback): no C library headers; the sources need only these. LP64 types as nvcc's host headers give them.
_CU_RTC_HEADERS = {
    "stdint.h": ("#pragma once\ntypedef signed char int8_t; typedef short int16_t; typedef int int32_t; typedef long int64_t;\n"
                 "typedef unsigned char uint8_t; typedef unsigned short uint16_t; typedef unsigned int uint32_t;\n"
                 "typedef unsigned long uint64_t; typedef long intptr_t; typedef unsigned long uintptr_t;\n"),
    "type_traits": "#pragma once\n", "cuda_runtime.h": "#pragma once\n"}


def _cu_nvrtc_lib():
    import glob
    import sys
    try:
        from torch.utils.cpp_extension import CUDA_HOME
    except Exception:  # noqa: BLE001
        CUDA_HOME = None
    cands = sorted(glob.glob(os.path.join(CUDA_HOME, "lib64", "libnvrtc.so*"))) if CUDA_HOME else []
    for p in sys.path:
        cands += sorted(glob.glob(os.path.join(p, "nvidia", "cu13", "lib", "libnvrtc.so.13")))
    for p in cands:
        try:
            lib = _px_ct.CDLL(p)
        except OSError:
            continue
        ma, mi = _px_ct.c_int(), _px_ct.c_int()
        lib.nvrtcVersion(_px_ct.byref(ma), _px_ct.byref(mi))
        if ma.value != 13:
            continue
        lib.nvrtcGetErrorString.restype = _px_ct.c_char_p
        # the CUDA 13 headers: the wheel's next to its NVRTC, else the toolkit's (existence checks only)
        for d in [os.path.join(os.path.dirname(os.path.dirname(p)), "include")] + (
                [os.path.join(CUDA_HOME, "include")] if CUDA_HOME else []):
            if os.path.exists(os.path.join(d, "cuda_bf16.h")):
                return lib, d
        return lib, None
    raise RuntimeError("no NVRTC 13 library")


def _cu_nvrtc(name):
    """NVRTC 13 from the same text, then the toolkit PTX compiler (or the driver JIT). Correct, but NVRTC's code is not
    nvcc's (64-bit shared-memory addressing), so this is only the fallback when nvcc cannot build the module."""
    cu, kernels, flags = _px_CU[name][:3]
    lib, inc = _cu_nvrtc_lib()
    opts = ["-arch=sm_90a"] + [f for f in flags if f not in ("--expt-relaxed-constexpr",)]
    if "--expt-relaxed-constexpr" in flags:
        opts.append("-default-device")
    if inc:
        opts.append("-I" + inc)
    prog = _px_ct.c_void_p()
    hn = (_px_ct.c_char_p * len(_CU_RTC_HEADERS))(*[k.encode() for k in _CU_RTC_HEADERS])
    hs = (_px_ct.c_char_p * len(_CU_RTC_HEADERS))(*[v.encode() for v in _CU_RTC_HEADERS.values()])

    def ok(rc, what):
        if rc:
            n = _px_ct.c_size_t()
            lib.nvrtcGetProgramLogSize(prog, _px_ct.byref(n))
            log = _px_ct.create_string_buffer(max(1, n.value))
            lib.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(f"NVRTC {what}: {lib.nvrtcGetErrorString(rc).decode()} {log.value.decode()[-600:]}")

    ok(lib.nvrtcCreateProgram(_px_ct.byref(prog), cu.encode(), (name + ".cu").encode(), len(_CU_RTC_HEADERS), hs, hn), "create")
    try:
        for k in kernels:
            ok(lib.nvrtcAddNameExpression(prog, ("&" + k).encode()), "name " + k)
        arr = (_px_ct.c_char_p * len(opts))(*[o.encode() for o in opts])
        ok(lib.nvrtcCompileProgram(prog, len(opts), arr), "compile")
        n = _px_ct.c_size_t()
        ok(lib.nvrtcGetPTXSize(prog, _px_ct.byref(n)), "ptx size")
        buf = _px_ct.create_string_buffer(n.value)
        ok(lib.nvrtcGetPTX(prog, buf), "ptx")
        names = []
        for k in kernels:
            p = _px_ct.c_char_p()
            ok(lib.nvrtcGetLoweredName(prog, ("&" + k).encode(), _px_ct.byref(p)), "lowered " + k)
            names.append(p.value.decode())
    finally:
        lib.nvrtcDestroyProgram(_px_ct.byref(prog))
    ptx = buf.value.decode()
    h = _px_helper()
    image = h[0].ptx_to_cubin(ptx, ["--gpu-name=sm_90a", "-O3"]) if h else ptx.encode() + b"\0"
    return {"image": image, "names": names}


def _cu_compile(name):
    """Runs in the prefetch pool: build one CUDA module (nvcc; NVRTC if nvcc fails)."""
    t0 = _px_time.perf_counter()
    try:
        res = {"so": _cu_build(name), "how": "nvcc via torch.utils.cpp_extension.load"}
    except Exception as ex:  # noqa: BLE001
        try:
            res = _cu_nvrtc(name)
        except Exception as ex2:  # noqa: BLE001
            raise RuntimeError(f"{name}: nvcc build failed ({ex!r:.300}); NVRTC fallback failed ({ex2!r:.300})")
        res["how"] = "NVRTC fallback (nvcc: %s)" % repr(ex)[:160]
    _px_STATS["compile_s"][name] = _px_time.perf_counter() - t0
    return res


def _cu_load(name, res):
    """In the calling thread (device current): (module or None, kernel handles in short-name order, how)."""
    kernels = _px_CU[name][1]
    if "so" in res:
        lib = _px_ct.CDLL(res["so"])
        _CU_LIBS.append(lib)
        out = (_px_ct.c_void_p * len(kernels))()
        rc = lib.okc_mod_fns(out)
        if rc:
            raise RuntimeError(f"{name}: cudaGetFuncBySymbol failed for {kernels[rc - 1]}")
        return None, [_px_cu.CUfunction(int(x)) for x in out], res["how"]
    mod = _px_ok(_px_cu.cuModuleLoadData(res["image"]), f"cuModuleLoadData({name})")
    return mod, [_px_ok(_px_cu.cuModuleGetFunction(mod, s.encode())) for s in res["names"]], res["how"]


class _CuModule:
    """A module built from plain CUDA text at run time (see the builder above): funcs = {kernel: CUfunction};
    func(name, smem) also raises the kernel's dynamic shared-memory limit to smem."""

    def __init__(self, name, res):
        self.mod, fns, self.how = _cu_load(name, res)
        self.funcs = dict(zip(_px_CU[name][1], fns))

    def func(self, name, smem=0):
        f = self.funcs[name]
        if smem > 48 * 1024:
            _px_ok(_px_cu.cuFuncSetAttribute(f, _px_cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                             smem), "cuFuncSetAttribute")
        return f


_CU_BUILT = {}


def _cu_modules(names):
    """Build the named modules in parallel threads (nvcc runs as separate processes), then load them in this thread."""
    import concurrent.futures as _cf
    todo = [n for n in names if n not in _CU_BUILT]
    if todo:
        with _cf.ThreadPoolExecutor(max_workers=len(todo)) as ex:
            res = dict(zip(todo, ex.map(_cu_compile, todo)))
        for n in todo:
            _CU_BUILT[n] = _CuModule(n, res[n])
    return [_CU_BUILT[n] for n in names]


# fork J (booth-algo, 2026-10-29): the gqx push epilogue's PTX text for one inline-asm statement (our own generator)
def _gqx_push_asm():
    # fork J (booth-algo, 2026-10-29): the gqx push epilogue as PTX text for one inline-asm statement (our own
    # code); accumulators are operands %0..%63, out / M / N %64 / %65 / %66
    import re
    NB, CL, NTH, JM = 16, 3, 128, 6
    RING = 8 * (64 * 128 + 128 * 128)
    RBAR = RING + 16 * 8
    FRAG = RBAR + 16
    def jlo(r):
        return (r * NB) // CL
    def owner(j):
        return max(r for r in range(CL) if j >= jlo(r))
    def owned(r):
        return list(range(jlo(r), jlo(r + 1)))
    def gen_epilogue(acc, P, smem_sym):
        L = []
        e = L.append
        e("mov.u32 %jq0, %tid.x;")
        e("mov.u32 %jq1, %cluster_ctarank;")
        e(f"mov.u32 %jq2, {smem_sym};")
        e("add.s32 %jq3, %jq2, 1023;")
        e("and.b32 %jq4, %jq3, -1024;")
        e(f"add.s32 %jq5, %jq4, {RBAR};")
        e(f"add.s32 %jq6, %jq4, {FRAG};")
        e("shl.b32 %jq7, %jq0, 4;")
        e("add.s32 %jq8, %jq6, %jq7;")
        e("barrier.cluster.wait.aligned;")
        for R in range(CL):
            e(f"setp.ne.s32 %jqp{R}, %jq1, {R};")
            e(f"@%jqp{R} bra $JQ_P{R};")
            for r in range(CL):
                if r != R:
                    e(f"mapa.shared::cluster.u32 %jq{10 + r}, %jq8, {r};")
                    e(f"mapa.shared::cluster.u32 %jq{13 + r}, %jq5, {r};")
            for j in range(NB):
                r = owner(j)
                if r == R:
                    continue
                slot = R if R < r else R - 1
                off = (slot * JM + (j - jlo(r))) * NTH * 16
                a = acc[4 * j:4 * j + 4]
                e(f"st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%jq{10 + r}+{off}], "
                  f"{{{a[0]}, {a[1]}, {a[2]}, {a[3]}}}, [%jq{13 + r}];")
            e("bra.uni $JQ_PD;")
            e(f"$JQ_P{R}:")
        e("$JQ_PD:")
        e("$JQ_W:")
        e("{")
        e(".reg .pred p;")
        e("mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%jq5], 0;")
        e("selp.u32 %jq20, 1, 0, p;")
        e("}")
        e("setp.eq.s32 %jqp5, %jq20, 0;")
        e("@%jqp5 bra $JQ_W;")
        e("and.b32 %jq21, %jq0, 31;")
        e("shr.u32 %jq22, %jq0, 5;")
        e("and.b32 %jq23, %jq22, 3;")
        e("shr.u32 %jq24, %jq21, 3;")
        e("and.b32 %jq25, %jq24, 1;")
        e("and.b32 %jq26, %jq21, 7;")
        e("shl.b32 %jq27, %jq23, 1;")
        e("add.s32 %jq28, %jq27, %jq25;")
        e("xor.b32 %jq29, %jq28, %jq26;")
        e("shl.b32 %jq30, %jq29, 4;")
        e("shl.b32 %jq31, %jq26, 7;")
        e("add.s32 %jq32, %jq4, %jq31;")
        e("add.s32 %jq33, %jq32, %jq30;")
        for R in range(CL):
            e(f"setp.ne.s32 %jqp{6 + R}, %jq1, {R};")
            e(f"@%jqp{6 + R} bra $JQ_S{R};")
            for b, j in enumerate(owned(R)):
                jj = j - jlo(R)
                a = acc[4 * j:4 * j + 4]
                f = [f"%jqf{16 * b + i}" for i in range(16)]
                e(f"ld.shared.v4.f32 {{{f[0]}, {f[1]}, {f[2]}, {f[3]}}}, [%jq8+{(0 * JM + jj) * NTH * 16}];")
                e(f"ld.shared.v4.f32 {{{f[4]}, {f[5]}, {f[6]}, {f[7]}}}, [%jq8+{(1 * JM + jj) * NTH * 16}];")
                for i in range(4):
                    e(f"add.f32 {f[8 + i]}, {a[i]}, {f[i]};")
                    e(f"add.f32 {f[12 + i]}, {f[8 + i]}, {f[4 + i]};")
                e(f"cvt.rn.bf16x2.f32 %jq{40 + 2 * b}, {f[13]}, {f[12]};")
                e(f"cvt.rn.bf16x2.f32 %jq{41 + 2 * b}, {f[15]}, {f[14]};")
                e(f"stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%jq33+{jj * 1024}], {{%jq{40 + 2 * b}, %jq{41 + 2 * b}}};")
            e("bra.uni $JQ_SD;")
            e(f"$JQ_S{R}:")
        e("$JQ_SD:")
        e(f"bar.sync 1, {NTH};")
        e(f"ld.param.u64 %jqd0, [{P[2]}];")
        e("cvta.to.global.u64 %jqd1, %jqd0;")
        e(f"ld.param.u32 %jq58, [{P[3]}];")
        e(f"ld.param.u32 %jq59, [{P[4]}];")
        e("mov.u32 %jq52, %ctaid.x;")
        e("mul.hi.u32 %jq53, %jq52, 0xAAAAAAAB;")
        e("shr.u32 %jq54, %jq53, 1;")
        e("shl.b32 %jq55, %jq54, 6;")
        e(f"mul.lo.s32 %jq56, %jq1, {8 * jlo(1)};")
        e(f"setp.eq.s32 %jqp9, %jq1, {CL - 1};")
        e(f"selp.u32 %jq57, {8 * 8 * len(owned(CL - 1))}, {8 * 8 * len(owned(0))}, %jqp9;")
        assert all(jlo(r) == r * jlo(1) for r in range(CL)) and len(owned(0)) == len(owned(1))
        for p in range(3):
            q = 60 + 20 * p
            e(f"add.s32 %jq{q}, %jq0, {NTH * p};")
            e(f"setp.lt.u32 %jqp{10 + p}, %jq{q}, %jq57;")
            e(f"shr.u32 %jq{q + 1}, %jq{q}, 3;")
            e(f"and.b32 %jq{q + 2}, %jq{q}, 7;")
            e(f"and.b32 %jq{q + 3}, %jq{q + 1}, 7;")
            e(f"xor.b32 %jq{q + 4}, %jq{q + 2}, %jq{q + 3};")
            e(f"shl.b32 %jq{q + 5}, %jq{q + 1}, 7;")
            e(f"shl.b32 %jq{q + 6}, %jq{q + 4}, 4;")
            e(f"add.s32 %jq{q + 7}, %jq4, %jq{q + 5};")
            e(f"add.s32 %jq{q + 8}, %jq{q + 7}, %jq{q + 6};")
            e(f"@%jqp{10 + p} ld.shared.v4.u32 {{%jq{q + 9}, %jq{q + 10}, %jq{q + 11}, %jq{q + 12}}}, [%jq{q + 8}];")
        for p in range(3):
            q = 60 + 20 * p
            e(f"add.s32 %jq{q + 13}, %jq56, %jq{q + 1};")
            e(f"setp.lt.s32 %jqp{13 + p}, %jq{q + 13}, %jq58;")
            e(f"and.pred %jqp{16 + p}, %jqp{10 + p}, %jqp{13 + p};")
            e(f"mad.lo.s32 %jq{q + 14}, %jq{q + 13}, %jq59, %jq55;")
            e(f"shl.b32 %jq{q + 15}, %jq{q + 2}, 3;")
            e(f"add.s32 %jq{q + 16}, %jq{q + 14}, %jq{q + 15};")
            e(f"mul.wide.u32 %jqd{2 + p}, %jq{q + 16}, 2;")
            e(f"add.s64 %jqd{5 + p}, %jqd1, %jqd{2 + p};")
            e(f"@%jqp{16 + p} st.global.v4.u32 [%jqd{5 + p}], {{%jq{q + 9}, %jq{q + 10}, %jq{q + 11}, %jq{q + 12}}};")
        return L
    def asm_text():
        acc = [f"%{i}" for i in range(64)]
        P = ["P0", "P1", "P2", "P3", "P4", "P5"]
        L = gen_epilogue(acc, P, "smem_raw")
        out = []
        for l in L:
            if l == f"ld.param.u64 %jqd0, [{P[2]}];":
                l = "mov.u64 %jqd0, %64;"
            elif l == f"ld.param.u32 %jq58, [{P[3]}];":
                l = "mov.u32 %jq58, %65;"
            elif l == f"ld.param.u32 %jq59, [{P[4]}];":
                l = "mov.u32 %jq59, %66;"
            assert "ld.param" not in l, l
            out.append(l)
        decl = [".reg .b32 %jq<140>;", ".reg .b64 %jqd<10>;", ".reg .pred %jqp<20>;", ".reg .f32 %jqf<96>;"]
        text = "\n".join(["{"] + decl + out + ["}"])
        text = re.sub(r"%(\d+)", r"@@\1", text).replace("%", "%%")
        return re.sub(r"@@(\d+)", r"%\1", text)
    def cuda_string():
        return "\n".join('"' + l + '\\n"' for l in asm_text().split("\n"))
    return "\n".join("        " + l for l in cuda_string().split("\n"))


_BFP_SRC = r'''// bf16_proj public kernels, device code. Derived from github.com/vjeux/okc-2026 @ f35a41e (muse_bf16_proj.py, its
// load_inline translation unit), Copyright vjeux, licensed under the Apache License, Version 2.0:
// http://www.apache.org/licenses/LICENSE-2.0
// Changes to vjeux's code (booth-algo, 2026-11-03): the torch host code is removed (the launchers are Python, in
// the file that carries this text); the gqx kernel gains the PUSH / TRIG options (off in the public instances):
// PUSH = fork J's push epilogue (partial sums st.async'd into the owner rank and summed in vjeux's order,
// stmatrix.trans staging, unrolled stores), its PTX text filled in at import by fork J's generator (the placeholder in the kernel).
#include <cuda.h>
#include <type_traits>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}

__device__ __forceinline__ uint32_t lop3_sel(uint32_t a, uint32_t b, uint32_t c) {
  // c ? b : a, bitwise
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

// Decode 8 weights: low bytes of weights 0..3 in lw0, 4..7 in lw1, codes in nw
// (low nibble of byte b -> weight b, high nibble -> weight 4+b; code = s<<3 | o).
// Output: 4 bf16x2 registers r[0..3] = (w0,w1) (w2,w3) (w4,w5) (w6,w7).
__device__ __forceinline__ void decode8(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t base4, uint32_t* r) {
  uint32_t ha = lop3_sel(nw & 0x07070707u, nw << 4, 0x80808080u) + base4;
  uint32_t hb = lop3_sel((nw >> 4) & 0x07070707u, nw, 0x80808080u) + base4;
  r[0] = prmt(lw0, ha, 0x5140);
  r[1] = prmt(lw0, ha, 0x7362);
  r[2] = prmt(lw1, hb, 0x5140);
  r[3] = prmt(lw1, hb, 0x7362);
}

template <typename T> __device__ __forceinline__ T cvt_out(float v);
template <> __device__ __forceinline__ float cvt_out<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

// Weights, uncompressed (COMP=0): [num_rg][S][32 lanes][16 B] A fragments, S = Kp / 16.
// Weights, compressed (COMP=1): [num_rg][S/4 units][3 parts][32 lanes][16 B]: parts 0,1 = low
//   bytes of the lane's 32 weights of 4 k-steps, part 2 = their 32 codes.
// x: [M][Kx] bf16.  Weight column k uses x column (k % Kx) (router hi|lo concat).
// CTA (rb, sp): row groups rb*RG .. +RG, k range [sp*Kc, (sp+1)*Kc).
// Warp w: row group rb*RG + w / WS, k sub-range (w % WS).
// D: prefetch depth in loads of 16 B per lane (k-steps if !COMP, unit parts if COMP).

// ------------------------------------------------------------------ mbarrier / bulk copy helpers
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  while (!mbar_test(bar, parity)) {}
}
// escape correction from the stored original BF16 weight t: its 12-bit decode keeps the sign and low byte and clamps the
// exponent into [base, base + 7]; the exact difference (asserted in prepare) is formed here in FP32
__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {
  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
// wait with a suspend-time hint: the warp sleeps in hardware until the phase completes instead of re-polling
__device__ __forceinline__ void mbar_wait_sleep(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity), "r"(0x989680u) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_bar(int id, int n) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\n}\n" :: "r"(bar), "r"(bytes) : "memory");
}
// L2 policies (v132: used by the 2-D TMA boxes of the m >= 33 routes only - gq/gqx/gemm90/wide): weights evict_first,
// x evict_last
__device__ __forceinline__ uint64_t l2_pol_ef() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t l2_pol_el() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
// wait on a local mbarrier whose phase another CTA of the cluster completes (acquire at cluster scope)
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
                 " selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  } while (!ok);
}

// ---------------------------------------------------------------- wgmma helpers (sm_90a)
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

// smem matrix descriptor: K-major, 128B swizzle, SBO = 1024 B (8 rows x 128 B)
__device__ __forceinline__ uint64_t make_desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;                 // LBO (ignored for swizzled K-major)
  d |= (uint64_t)(1024 >> 4) << 32;       // SBO
  d |= (uint64_t)1 << 62;                 // 128B swizzle
  return d;
}

template <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == 8>::type
wgmma_bn(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %9, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
}

template <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == 16>::type
wgmma_bn(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
}

template <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == 32>::type
wgmma_bn(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
}

template <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == 64>::type
wgmma_bn(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
}

template <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == 128>::type
wgmma_bn(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
}
// Weights: per-warp contiguous layout, uncompressed [nrg][S][32][16B], compressed [nrg][S/4][3][32][16B].
// One stage = KS k-steps (uncompressed) or KS/4 units (compressed) for every consumer warp.
// Warps 0..NW-1 consume, warp NW produces (one elected lane issues bulk copies on sm_90;
template <int MT, int RG, int WS, int KS, int NSTAGE, bool COMP, bool HL, bool WGM, typename OutT>
__global__ void __launch_bounds__((RG * WS + 1) * 32, 1)
skinny_tma_kernel(const uint4* __restrict__ Wp, const __nv_bfloat16* __restrict__ x,
                  OutT* __restrict__ out, float* __restrict__ ws, int* __restrict__ counters,
                  const int2* __restrict__ ptab, int pmax, uint32_t base4,
                  int M, int N, int Kp, int Kx, int splits, int nrg, int dist, int dg) {
  constexpr int NW = RG * WS;
  constexpr int NC = NW * 32;                       // consumer threads
  constexpr int TOK = MT * 8;
  constexpr int TOKP = TOK + 1;  // padded red row (bank-conflict-free epilogue reads)
  // bytes per warp per stage (HL: router hi and lo tiles of the same k-step back to back)
  constexpr int CHUNK = COMP ? (KS / 4) * 1536 : KS * 512 * (HL ? 2 : 1);
  constexpr int SLOT = NW * CHUNK;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  // layout: [bars: full NSTAGE, empty NSTAGE, xbar XP (pad 256)] [ring NSTAGE*SLOT] [x rows M*XS*2 + zero row] [red]
  constexpr int XP = 4;
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t full0 = sb, empty0 = sb + NSTAGE * 8, xbar0 = sb + 2 * NSTAGE * 8;
  const uint32_t ring = sb + 256;
  const int Kc = Kp / splits;
  const int XS = Kc + 8;
  // WGM: x as 128B-swizzled K-major tiles [Kc/64][TOK rows][128 B] (wgmma B operand), 1024-aligned
  const size_t x_off = WGM ? (size_t)((((sb + 256u + (uint32_t)(NSTAGE * SLOT)) + 1023u) & ~1023u) - sb)
                           : (size_t)256 + NSTAGE * SLOT;   // WGM: absolute shared address 1024-aligned
  const size_t x_bytes = WGM ? (size_t)Kc * TOK * 2 : (((size_t)M * XS * 2 + 16 + 15) & ~(size_t)15);
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem_raw + x_off);
  float* red = reinterpret_cast<float*>(smem_raw + x_off + x_bytes);
  int2* ptab_s = reinterpret_cast<int2*>(red + NW * 16 * TOKP + ((NW * 16 * TOKP) & 1));

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int rb = blockIdx.x;
  const int sp = blockIdx.y;
  const int k0 = sp * Kc;
  const int S = Kp >> 4;
  const int NS = Kc / (16 * WS);       // k-steps per consumer warp
  const int nst = NS / KS;              // stages
  // WS == 1: stream is [rb][stage over all K][warp][chunk] (shared with the wide kernel); else [cta][stage][warp][chunk]
  const char* wsrc = reinterpret_cast<const char*>(Wp) +
      (WS == 1 ? ((size_t)blockIdx.x * (S / KS) + (size_t)blockIdx.y * nst) : (size_t)(blockIdx.y * gridDim.x + blockIdx.x) * nst) * SLOT;

  if (threadIdx.x == 0) {
    for (int i = 0; i < NSTAGE; ++i) {
      mbar_init(full0 + 8 * i, 1);
      mbar_init(empty0 + 8 * i, NW);
    }
    for (int i = 0; i < XP; ++i) mbar_init(xbar0 + 8 * i, NC);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    // first stages go out right away (no wait for the CTA barrier)
    for (int st = 0; st < NSTAGE && st < nst; ++st) {
      mbar_expect_tx(full0 + 8 * st, SLOT);
      bulk_g2s(ring + st * SLOT, wsrc + (size_t)st * SLOT, SLOT, full0 + 8 * st);
    }
  }
  if (!WGM && threadIdx.x < 4) reinterpret_cast<uint32_t*>(xs + M * XS)[threadIdx.x] = 0u;  // zero row
  __syncthreads();

  if (warp == NW) {
    // ---------------- producer: this CTA's weight stream is contiguous
    const int st0 = NSTAGE < nst ? NSTAGE : nst;   // already issued by thread 0
    for (int st = st0; st < nst; ++st) {
      const int slot = st % NSTAGE;
      if (st >= NSTAGE) mbar_wait(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
      const uint32_t dst = ring + slot * SLOT;
      const char* src = wsrc + (size_t)st * SLOT;
      if (lane == 0) {
        mbar_expect_tx(full0 + 8 * slot, SLOT);
        bulk_g2s(dst, src, SLOT, full0 + 8 * slot);
      }
    }
    return;
  }

  // ---------------- consumers
  const int rg = rb * RG + warp % RG;   // warps of a warpgroup: 4 consecutive row groups, same k range
  const int wsub = warp / RG;
  if (threadIdx.x == 0 && splits > 1) asm volatile("prefetch.global.L2 [%0];" :: "l"(counters + rb));
  if (COMP && dg < 2) {
    // this CTA's exact-correction entries -> smem (tracked by x part 0's mbarrier below)
    const int cta = blockIdx.y * gridDim.x + blockIdx.x;
    const char* src = reinterpret_cast<const char*>(ptab + (size_t)cta * pmax);
    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(ptab_s);
    for (int i = threadIdx.x; i < pmax / 2; i += NC)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst + i * 16), "l"(src + i * 16) : "memory");
  }
  // x chunk in XP parts, each completion tracked by its own mbarrier (no CTA-wide wait)
  if (dg < 2) {
    const int kx0 = k0 % Kx;
    const int pch = Kc / 8 / XP;  // 16-byte chunks per token row per part
    const uint32_t xs_s = (uint32_t)__cvta_generic_to_shared(xs);
    for (int p = 0; p < XP; ++p) {
      if constexpr (WGM) {
        for (int idx = threadIdx.x; idx < TOK * pch; idx += NC) {
          int t = idx / pch, c = p * pch + (idx - t * pch);   // c: 16-byte chunk index along k
          const uint32_t dst = xs_s + (uint32_t)((((c >> 3) * TOK + t) << 7) + ((((c & 7) ^ (t & 7))) << 4));
          const __nv_bfloat16* src = x + (size_t)(t < M ? t : 0) * Kx + kx0 + c * 8;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(t < M ? 16 : 0) : "memory");
        }
      } else {
        for (int idx = threadIdx.x; idx < M * pch; idx += NC) {
          int t = idx / pch, c = p * pch + (idx - t * pch);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                       "r"(xs_s + (uint32_t)((t * XS + c * 8) * 2)), "l"(x + (size_t)t * Kx + kx0 + c * 8) : "memory");
        }
      }
      asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(xbar0 + 8 * p) : "memory");
    }
  }
  int xp_ready = -1;
  const int kpart = Kc / XP;  // k per part

  float acc[MT][4];
#pragma unroll
  for (int j = 0; j < MT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  float wacc[WGM ? TOK / 2 : 1];
#pragma unroll
  for (int q = 0; q < (WGM ? TOK / 2 : 1); ++q) wacc[q] = 0.f;
  uint32_t afrag[2][4];

  const uint32_t xs_base = (uint32_t)__cvta_generic_to_shared(xs);
  const int lrow = lane & 7, lmat = lane >> 3;
  const int kw0 = wsub * NS * 16;
  const uint32_t zero_row = xs_base + (uint32_t)(M * XS * 2);
  uint32_t xs_row[MT];
  uint32_t xs_adv[MT];
#pragma unroll
  for (int j = 0; j < MT; ++j) {
    const int t = j * 8 + lrow;
    xs_row[j] = t < M ? xs_base + (uint32_t)((t * XS + kw0 + lmat * 8) * 2) : zero_row;
    xs_adv[j] = t < M ? 32u : 0u;   // bytes per k-step pair... per k-step: 32 B
  }

  for (int st = 0; st < nst; ++st) {
    const int slot = st % NSTAGE;
    {
      const int need = (kw0 + (st + 1) * KS * 16 - 1) / kpart;  // x part holding this stage's last k
      if (need > xp_ready && dg < 2) {
        mbar_wait(xbar0 + 8 * need, 0);
        xp_ready = need;
        if constexpr (WGM) fence_async_smem();   // cp.async (generic proxy) writes -> wgmma (async proxy) reads
      }
    }
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    // pull this warp's stage data into registers, then hand the slot back to the producer at once
    constexpr int NL = CHUNK / 512;  // 16-byte loads per lane per stage
    uint4 wr[NL];
    {
      const uint32_t src = ring + slot * SLOT + warp * CHUNK + lane * 16;
#pragma unroll
      for (int q = 0; q < NL; ++q)
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wr[q].x), "=r"(wr[q].y), "=r"(wr[q].z), "=r"(wr[q].w) : "r"(src + q * 512));
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(empty0 + 8 * slot);
    if constexpr (!COMP && HL) {
#pragma unroll
      for (int j2 = 0; j2 < KS; j2 += 2) {
        const uint4 h0 = wr[2 * j2], l0 = wr[2 * j2 + 1], h1 = wr[2 * j2 + 2], l1 = wr[2 * j2 + 3];
        const int s = st * KS + j2;
        uint32_t b[MT][4];
#pragma unroll
        for (int j = 0; j < MT; ++j)
          ldsm_x4(xs_row[j] + xs_adv[j] * (uint32_t)s, b[j][0], b[j][1], b[j][2], b[j][3]);
#pragma unroll
        for (int j = 0; j < MT; ++j) {
          mma_bf16(acc[j], h0.x, h0.y, h0.z, h0.w, b[j][0], b[j][1]);
          mma_bf16(acc[j], l0.x, l0.y, l0.z, l0.w, b[j][0], b[j][1]);
          mma_bf16(acc[j], h1.x, h1.y, h1.z, h1.w, b[j][2], b[j][3]);
          mma_bf16(acc[j], l1.x, l1.y, l1.z, l1.w, b[j][2], b[j][3]);
        }
      }
    } else if constexpr (!COMP) {
#pragma unroll
      for (int j2 = 0; j2 < KS; j2 += 2) {
        const uint4 a0 = wr[j2], a1 = wr[j2 + 1];
        const int s = st * KS + j2;
        uint32_t b[MT][4];
#pragma unroll
        for (int j = 0; j < MT; ++j)
          ldsm_x4(xs_row[j] + xs_adv[j] * (uint32_t)s, b[j][0], b[j][1], b[j][2], b[j][3]);
#pragma unroll
        for (int j = 0; j < MT; ++j) {
          mma_bf16(acc[j], a0.x, a0.y, a0.z, a0.w, b[j][0], b[j][1]);
          mma_bf16(acc[j], a1.x, a1.y, a1.z, a1.w, b[j][2], b[j][3]);
        }
      }
    } else if constexpr (WGM) {
#pragma unroll
      for (int u = 0; u < KS / 4; ++u) {
        const uint4 L0 = wr[3 * u], L1 = wr[3 * u + 1], C = wr[3 * u + 2];
        const int kl = kw0 + (st * KS + u * 4) * 16;   // local k of this unit's first k-step (multiple of 64)
        const uint32_t xt = xs_base + (uint32_t)((kl >> 6) * TOK * 128);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t* af = afrag[j & 1];
          decode8(j < 2 ? (j == 0 ? L0.x : L0.z) : (j == 2 ? L1.x : L1.z),
                  j < 2 ? (j == 0 ? L0.y : L0.w) : (j == 2 ? L1.y : L1.w),
                  j == 0 ? C.x : j == 1 ? C.y : j == 2 ? C.z : C.w, base4, af);
#pragma unroll
          for (int q = 0; q < TOK / 2; ++q) asm volatile("" : "+f"(wacc[q]) :: "memory");
          wg_fence();
          wgmma_bn<TOK>(wacc, af[0], af[1], af[2], af[3], make_desc_sw128(xt + j * 32));
          wg_commit();
          wg_wait<1>();   // the wgmma that used afrag[(j+1)&1] is done -> it can be overwritten next step
#pragma unroll
          for (int q = 0; q < 4; ++q) asm volatile("" : "+r"(afrag[0][q]), "+r"(afrag[1][q]) :: "memory");
        }
      }
    } else {
#pragma unroll
      for (int u = 0; u < KS / 4; ++u) {
        const uint4 L0 = wr[3 * u], L1 = wr[3 * u + 1], C = wr[3 * u + 2];
        uint32_t a[16];
        decode8(L0.x, L0.y, C.x, base4, a + 0);
        decode8(L0.z, L0.w, C.y, base4, a + 4);
        decode8(L1.x, L1.y, C.z, base4, a + 8);
        decode8(L1.z, L1.w, C.w, base4, a + 12);
        const int s = st * KS + u * 4;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          uint32_t b[MT][4];
#pragma unroll
          for (int j = 0; j < MT; ++j)
            ldsm_x4(xs_row[j] + xs_adv[j] * (uint32_t)(s + 2 * h), b[j][0], b[j][1], b[j][2], b[j][3]);
#pragma unroll
          for (int j = 0; j < MT; ++j) {
            const uint32_t* a0 = a + 8 * h;
            mma_bf16(acc[j], a0[0], a0[1], a0[2], a0[3], b[j][0], b[j][1]);
            mma_bf16(acc[j], a0[4], a0[5], a0[6], a0[7], b[j][2], b[j][3]);
          }
        }
      }
    }
  }
  if constexpr (WGM) {
    wg_wait<0>();
#pragma unroll
    for (int q = 0; q < TOK / 2; ++q) asm volatile("" : "+f"(wacc[q]) :: "memory");
  }

  if constexpr (WGM) {
#pragma unroll
    for (int j = 0; j < MT; ++j) { acc[j][0] = wacc[4 * j]; acc[j][1] = wacc[4 * j + 1]; acc[j][2] = wacc[4 * j + 2]; acc[j][3] = wacc[4 * j + 3]; }
  }
  // per-warp partials -> shared memory: red[w][row16][TOK]
  {
    const int g = lane >> 2, t = lane & 3;
    float* r = red + warp * 16 * TOKP;
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      r[g * TOKP + j * 8 + 2 * t] = acc[j][0];
      r[g * TOKP + j * 8 + 2 * t + 1] = acc[j][1];
      r[(g + 8) * TOKP + j * 8 + 2 * t] = acc[j][2];
      r[(g + 8) * TOKP + j * 8 + 2 * t + 1] = acc[j][3];
    }
  }
  if constexpr (COMP) {
    // all x parts and the patch table are in smem; apply exact corrections in parallel (smem atomics)
    mbar_wait(xbar0 + 8 * (XP - 1), 0);
    named_bar(1, NC);
    const int cnt = ptab_s[0].x;
    for (int p = 1 + warp; p <= cnt; p += NW) {
      const int2 e = ptab_s[p];
      const int rl = e.x >> 16, kl = e.x & 0xFFFF;
      const float d = __int_as_float(e.y);
      float* r = red + ((rl >> 4) * 16 + (rl & 15)) * TOKP;   // warp (wsub 0, row group rl/16)
      for (int t = lane; t < M; t += 32) {
        float xv;
        if constexpr (WGM) {   // swizzled K-major tiles [Kc/64][TOK][128 B]
          const int c = kl >> 3;
          xv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
              reinterpret_cast<const unsigned char*>(xs) + (((c >> 3) * TOK + t) << 7) + (((c & 7) ^ (t & 7)) << 4) + (kl & 7) * 2));
        } else {
          xv = __bfloat162float(xs[t * XS + kl]);
        }
        atomicAdd(r + t, xv * d);
      }
    }
  }
  named_bar(1, NC);
  const int rows = RG * 16;
  const int row0 = rb * rows;
  if (splits == 1) {
    for (int idx = threadIdx.x; idx < rows * M; idx += NC) {
      int t = idx / rows, rr = idx - t * rows;
      int grp = rr >> 4, r16 = rr & 15;
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < WS; ++w) v += red[((w * RG + grp) * 16 + r16) * TOKP + t];
      out[(size_t)t * N + row0 + rr] = cvt_out<OutT>(v);
    }
    return;
  }
  for (int idx = threadIdx.x; idx < rows * M; idx += NC) {
    int t = idx / rows, rr = idx - t * rows;
    int grp = rr >> 4, r16 = rr & 15;
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < WS; ++w) v += red[((w * RG + grp) * 16 + r16) * TOKP + t];
    __stcg(ws + ((size_t)sp * M + t) * N + row0 + rr, v);
  }
  __threadfence();
  named_bar(1, NC);
  // dist: all `splits` CTAs of this row block are co-resident (grid fits the GPU at once): monotonic-counter
  // barrier, then each reduces its own slice of the row block.  Otherwise the last-arriving CTA reduces all.
  // Counters only ever increase (both modes), so the modes can share them.
  __shared__ int s_last;
  if (threadIdx.x == 0) {
    const int old = atomicAdd(counters + rb, 1);
    s_last = (old % splits) == splits - 1;
    if (dist) {
      const int target = (old / splits + 1) * splits;
      while (*((volatile int*)(counters + rb)) - target < 0) __nanosleep(20);
    }
  }
  named_bar(1, NC);
  if (dist || s_last) {
  __threadfence();
  {
    const int r4n = rows / 4;
    const int nch = M * r4n;
    const int c_lo = dist ? (int)(((long long)sp * nch) / splits) : 0;
    const int c_hi = dist ? (int)(((long long)(sp + 1) * nch) / splits) : nch;
    for (int c0 = c_lo + threadIdx.x; c0 < c_hi; c0 += 2 * NC) {
      float4 acc4[2];
      int tt[2], rr[2];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int c = c0 + u * NC;
        tt[u] = c / r4n; rr[u] = (c - tt[u] * r4n) * 4;
        acc4[u] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
      for (int q = 0; q < splits; q += 4) {
        float4 v[2][4];
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int qq = 0; qq < 4; ++qq) {
            v[u][qq] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (c0 + u * NC < c_hi && q + qq < splits)
              v[u][qq] = __ldcg(reinterpret_cast<const float4*>(ws + ((size_t)(q + qq) * M + tt[u]) * N + row0 + rr[u]));
          }
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int qq = 0; qq < 4; ++qq) {
            acc4[u].x += v[u][qq].x; acc4[u].y += v[u][qq].y; acc4[u].z += v[u][qq].z; acc4[u].w += v[u][qq].w;
          }
      }
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        if (c0 + u * NC < c_hi) {
          OutT* o = out + (size_t)tt[u] * N + row0 + rr[u];
          o[0] = cvt_out<OutT>(acc4[u].x); o[1] = cvt_out<OutT>(acc4[u].y);
          o[2] = cvt_out<OutT>(acc4[u].z); o[3] = cvt_out<OutT>(acc4[u].w);
        }
      }
    }
  }
  }  // dist || s_last
}

__device__ __forceinline__ void tma_load_2d_pol(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma_load_2d_ef(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  tma_load_2d_pol(dst, map, bar, c0, c1, l2_pol_ef());
}
__device__ __forceinline__ void tma_load_2d_el(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  tma_load_2d_pol(dst, map, bar, c0, c1, l2_pol_el());
}
__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}

// x [M, K] bf16 as 3-D {64 (k in unit), M (token), K/64 (unit)}: one TMA brings `units` tiles of [rows x 128 B]

template <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == 64>::type
wgmma_ss(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(1));
}

template <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == 128>::type
wgmma_ss(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(1));
}

template <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == 256>::type
wgmma_ss(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %130, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "l"(da), "l"(db), "r"(1));
}

template <int NWG, int BN, int STAGES, bool AS, typename OutT>
__global__ void __launch_bounds__(NWG * 128 + 128, 1)
gemm90_kernel(const __grid_constant__ CUtensorMap mapA, const __grid_constant__ CUtensorMap mapB,
              const uint8_t* __restrict__ Wst,
              OutT* __restrict__ out, float* __restrict__ ws, int* __restrict__ counters,
              int M, int N, int Kp, int Kx, int splits) {
  constexpr int BM = NWG * 64;
  constexpr int A_BYTES = BM * 128;       // BM rows x 64 bf16
  constexpr int B_BYTES = BN * 128;       // BN rows x 64 bf16
  constexpr int ST_BYTES = A_BYTES + B_BYTES;
  constexpr int NACC = BN / 2;
  constexpr int NT = NWG * 128;           // consumer threads
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  const uint32_t bars = sbase + STAGES * ST_BYTES;          // full[STAGES], empty[STAGES]
  const uint32_t full0 = bars, empty0 = bars + 8 * STAGES;

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int rb = blockIdx.x, sp = blockIdx.y;
  const int nkb_all = Kp >> 6;
  const int kb0 = (int)(((long long)sp * nkb_all) / splits);
  const int kb1 = (int)(((long long)(sp + 1) * nkb_all) / splits);
  const int nkb = kb1 - kb0;

  if (tid == 0) {
    for (int i = 0; i < STAGES; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NWG); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (splits > 1) asm volatile("prefetch.global.L2 [%0];" :: "l"(counters + rb));
  }
  __syncthreads();

  if (warp >= NWG * 4) {
    // ---------------- producer warp (one lane)
    if (warp == NWG * 4 && lane == 0) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(&mapA) : "memory");
      asm volatile("prefetch.tensormap [%0];" :: "l"(&mapB) : "memory");
      for (int i = 0; i < nkb; ++i) {
        const int slot = i % STAGES;
        if (i >= STAGES) mbar_wait(empty0 + 8 * slot, ((i / STAGES) - 1) & 1);
        mbar_expect_tx(full0 + 8 * slot, ST_BYTES);
        const int kg = (kb0 + i) * 64;
          tma_load_2d_ef(sbase + slot * ST_BYTES, &mapA, full0 + 8 * slot, kg, rb * BM);
        tma_load_2d_el(sbase + slot * ST_BYTES + A_BYTES, &mapB, full0 + 8 * slot, kg % Kx, 0);
      }
    }
    return;
  }

  // ---------------- consumers
  const int wg = warp >> 2;
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;

  for (int i = 0; i < nkb; ++i) {
    const int slot = i % STAGES;
    mbar_wait(full0 + 8 * slot, (i / STAGES) & 1);
    const uint32_t a_st = sbase + slot * ST_BYTES + wg * (64 * 128);
    const uint32_t b_st = sbase + slot * ST_BYTES + A_BYTES;
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    wg_fence();
#pragma unroll
    for (int j = 0; j < 4; ++j)
      wgmma_ss<BN>(acc, make_desc_sw128(a_st + j * 32), make_desc_sw128(b_st + j * 32));
    wg_commit();
    // release the previous stage once its wgmmas are done (keep one group in flight)
    wg_wait<1>();
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    if (i > 0 && (tid & 127) == 0) mbar_arrive(empty0 + 8 * ((i - 1) % STAGES));
  }
  wg_wait<0>();
#pragma unroll
  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");

  const int g = lane >> 2, t4 = lane & 3;
  const int row_w = rb * BM + (warp & 3) * 16 + wg * 64;
  if (splits == 1) {
#pragma unroll
    for (int j = 0; j < BN / 8; ++j) {
      const int t0 = 8 * j + 2 * t4;
      if (t0 < M) {
        out[(size_t)t0 * N + row_w + g] = cvt_out<OutT>(acc[4 * j]);
        out[(size_t)t0 * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 2]);
      }
      if (t0 + 1 < M) {
        out[(size_t)(t0 + 1) * N + row_w + g] = cvt_out<OutT>(acc[4 * j + 1]);
        out[(size_t)(t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 3]);
      }
    }
    return;
  }
  {
    float4* wsp = reinterpret_cast<float4*>(ws) + (size_t)(rb * splits + sp) * (NACC / 4) * NT;
#pragma unroll
    for (int j = 0; j < NACC / 4; ++j)
      __stcg(wsp + j * NT + tid, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));
  }
  __threadfence();
  named_bar(1, NT);
  if (tid == 0) {
    int old = atomicAdd(counters + rb, 1);
    int target = (old / splits + 1) * splits;
    while (true) {
      int v = *((volatile int*)(counters + rb));
      if (v - target >= 0) break;
      __nanosleep(32);
    }
  }
  named_bar(1, NT);
  __threadfence();
  const int j0 = (int)(((long long)sp * (NACC / 4)) / splits);
  const int j1 = (int)(((long long)(sp + 1) * (NACC / 4)) / splits);
  const float4* base = reinterpret_cast<const float4*>(ws) + (size_t)rb * splits * (NACC / 4) * NT;
  for (int j = j0; j < j1; ++j) {
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    int q = 0;
    for (; q + 4 <= splits; q += 4) {
      float4 v0 = __ldcg(base + ((size_t)(q + 0) * (NACC / 4) + j) * NT + tid);
      float4 v1 = __ldcg(base + ((size_t)(q + 1) * (NACC / 4) + j) * NT + tid);
      float4 v2 = __ldcg(base + ((size_t)(q + 2) * (NACC / 4) + j) * NT + tid);
      float4 v3 = __ldcg(base + ((size_t)(q + 3) * (NACC / 4) + j) * NT + tid);
      s.x += v0.x + v1.x + v2.x + v3.x; s.y += v0.y + v1.y + v2.y + v3.y;
      s.z += v0.z + v1.z + v2.z + v3.z; s.w += v0.w + v1.w + v2.w + v3.w;
    }
    for (; q < splits; ++q) {
      float4 v = __ldcg(base + ((size_t)q * (NACC / 4) + j) * NT + tid);
      s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    const int t0 = 8 * j + 2 * t4;
    if (t0 < M) {
      out[(size_t)t0 * N + row_w + g] = cvt_out<OutT>(s.x);
      out[(size_t)t0 * N + row_w + g + 8] = cvt_out<OutT>(s.z);
    }
    if (t0 + 1 < M) {
      out[(size_t)(t0 + 1) * N + row_w + g] = cvt_out<OutT>(s.y);
      out[(size_t)(t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(s.w);
    }
  }
}

// ============================================================================ wide kernel (m 33..128)
// Weights: the per-row-block compressed stream [rb][unit][warp][1536 B] (unit = 16 rows x 64 k per warp),
// one bulk copy per stage; x: one TMA tile [TOK x 64] (128B swizzle) per stage.  Consumers decode the
// weights into registers and run RS-wgmma m64nTOKk16 (sm_90) / mma.sync on the swizzled tile (sm_80 check
// path).  Split-K over units (uneven splits allowed); escapes corrected from a per-CTA table.
template <int NWG, int TOK, int STAGES, bool HLW, typename OutT>
__global__ void __launch_bounds__(NWG * 128, 1)
wide_kernel(const __grid_constant__ CUtensorMap mapB, const __grid_constant__ CUtensorMap mapA, const uint8_t* __restrict__ Wst,
            const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out, float* __restrict__ ws,
            int* __restrict__ counters, const int2* __restrict__ ptab, int pmax, uint32_t base4,
            int M, int N, int K, int splits, int dist) {
  // No separate producer warp (17 warps would cap registers at 96 per thread: 5 warps on one SM sub-partition):
  // thread 0 issues the stage copies.
  constexpr int NWARP = NWG * 4;
  constexpr int NT = NWG * 128;
  // per warp per 64-k unit: compressed 1536 B, or (HLW, router) BF16 hi tile 2 KB + lo tile 2 KB in fragment order
  constexpr int WB = HLW ? 4096 : 1536;
  constexpr int A_BYTES = NWARP * WB;
  constexpr int B_BYTES = TOK * 128;
  constexpr int ST_BYTES = A_BYTES + B_BYTES;
  constexpr int NACC = TOK / 2;
  static_assert(ST_BYTES % 1024 == 0, "stage alignment");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  __shared__ int s_last;
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t full0 = sbase + STAGES * ST_BYTES, empty0 = full0 + 8 * STAGES;
  int2* ptab_s = reinterpret_cast<int2*>(gbase + STAGES * ST_BYTES + 16 * STAGES);
  __nv_bfloat16* xpatch = reinterpret_cast<__nv_bfloat16*>(ptab_s + pmax);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rb = blockIdx.x, sp = blockIdx.y, nrb = gridDim.x;
  const int zh = blockIdx.z;                    // token block: rows [zh*TOK, zh*TOK + Mz) of x / out
  const int t0z = zh * TOK;
  const int Mz = min(TOK, M - t0z);
  const int U = K >> 6;
  const int u0 = (int)(((long long)sp * U) / splits);
  const int u1 = (int)(((long long)(sp + 1) * U) / splits);
  const int nst = u1 - u0;
  const int cta = sp * nrb + rb;
  const uint8_t* wsrc = Wst + ((size_t)rb * U + u0) * A_BYTES;

  if (tid == 0) {
    for (int i = 0; i < STAGES; ++i) {
      mbar_init(full0 + 8 * i, 1);
      mbar_init(empty0 + 8 * i, NWG);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (splits > 1) asm volatile("prefetch.global.L2 [%0];" :: "l"(counters + zh * nrb + rb));
  }

  // stage issue (sm_90: thread 0, TMA + one bulk copy; sm_80 check path: warp 0, cp.async)
  auto issue = [&](int i) {
    const int slot = i % STAGES;
    const uint32_t st = sbase + slot * ST_BYTES;
    mbar_expect_tx(full0 + 8 * slot, ST_BYTES);
    tma_load_2d_el(st, &mapB, full0 + 8 * slot, (u0 + i) * 64, t0z);
    if constexpr (HLW) {   // router: BF16 hi and lo tiles [64 rows x 64 k] by TMA (128B swizzle) from [hi | lo]
      tma_load_2d_ef(st + B_BYTES, &mapA, full0 + 8 * slot, (u0 + i) * 64, rb * 64);
      tma_load_2d_ef(st + B_BYTES + 8192, &mapA, full0 + 8 * slot, K + (u0 + i) * 64, rb * 64);
    } else {
      bulk_g2s(st + B_BYTES, wsrc + (size_t)i * A_BYTES, A_BYTES, full0 + 8 * slot);
    }
  };
  const bool producer = tid == 0;
  if (producer) {   // thread 0: barriers are initialized (program order) -> issue before the CTA barrier
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapB) : "memory");
    if constexpr (HLW) asm volatile("prefetch.tensormap [%0];" :: "l"(&mapA) : "memory");
    for (int i = 0; i < STAGES && i < nst; ++i) issue(i);
  }
  __syncthreads();
  // escape table + the x values it needs -> shared memory (used after the main loop)
  {
    const int2* tab = ptab + (size_t)cta * pmax;
    const int cnt = pmax ? tab[0].x : 0;
    if (pmax) for (int p = tid; p <= cnt; p += NT) ptab_s[p] = tab[p];
    for (int idx = tid; idx < cnt * TOK; idx += NT) {
      const int p = idx / TOK + 1, t = idx - (p - 1) * TOK;
      const int kl = tab[p].x & 0xFFFF;
      xpatch[p * TOK + t] = t < Mz ? x[(size_t)(t0z + t) * K + u0 * 64 + kl] : __float2bfloat16(0.f);
    }
  }

  // ---------------- consumers
  const int g = lane >> 2, t4 = lane & 3;
  float acc[NACC];
#pragma unroll
  for (int q = 0; q < NACC; ++q) acc[q] = 0.f;
  uint32_t afrag[2][4];
  for (int i = 0; i < nst; ++i) {
    const int slot = i % STAGES;
    mbar_wait(full0 + 8 * slot, (i / STAGES) & 1);
    const uint32_t st = sbase + slot * ST_BYTES;
    const uint32_t wa = st + B_BYTES + warp * WB + lane * 16;
    if constexpr (HLW) {
      // router: SS-wgmma on the TMA'd hi and lo tiles (no register-sourced operands: the wgmma pipeline stays full)
#pragma unroll
      for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
      wg_fence();
#pragma unroll
      for (int j = 0; j < 4; ++j) wgmma_ss<TOK>(acc, make_desc_sw128(st + B_BYTES + j * 32), make_desc_sw128(st + j * 32));
#pragma unroll
      for (int j = 0; j < 4; ++j)
        wgmma_ss<TOK>(acc, make_desc_sw128(st + B_BYTES + 8192 + j * 32), make_desc_sw128(st + j * 32));
      wg_commit();
      wg_wait<1>();
#pragma unroll
      for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      // k-step j: low bytes = 8 B at (j/2)*512 + (j%2)*8, codes = 4 B at 1024 + 4j (per-k-step loads: low pressure)
      uint32_t lw0, lw1, cw;
      asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(lw0), "=r"(lw1) : "r"(wa + (j >> 1) * 512 + (j & 1) * 8));
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(cw) : "r"(wa + 1024 + 4 * j));
      uint32_t* af = afrag[j & 1];
      decode8(lw0, lw1, cw, base4, af);
#pragma unroll
      for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
      wg_fence();
      wgmma_bn<TOK>(acc, af[0], af[1], af[2], af[3], make_desc_sw128(st + j * 32));
      wg_commit();
      wg_wait<1>();
#pragma unroll
      for (int q = 0; q < 4; ++q) asm volatile("" : "+r"(afrag[0][q]), "+r"(afrag[1][q]) :: "memory");
    }
    }  // !HLW
    // stage i-1's wgmmas are complete (one group in flight) -> its slot can be refilled
    if (i > 0) {
      if ((tid & 127) == 0) mbar_arrive(empty0 + 8 * ((i - 1) % STAGES));
      if (producer && i - 1 + STAGES < nst) {
        mbar_wait(empty0 + 8 * ((i - 1) % STAGES), ((i - 1) / STAGES) & 1);
        issue(i - 1 + STAGES);
      }
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");

  // ---------------- exact corrections for escapes (table + x values staged at kernel start)
  named_bar(1, NT);
  {
    const int cnt = pmax ? ptab_s[0].x : 0;
    for (int p = 1; p <= cnt; ++p) {
      const int2 e = ptab_s[p];
      const int rl = e.x >> 16;
      if ((rl >> 4) != warp) continue;
      const int r16 = rl & 15;
      if (g != (r16 & 7)) continue;
      const float d = __int_as_float(e.y);
      const __nv_bfloat16* xv = xpatch + p * TOK;
      const bool hi = r16 >= 8;
#pragma unroll
      for (int jj = 0; jj < TOK / 8; ++jj) {
        const float v0 = d * __bfloat162float(xv[8 * jj + 2 * t4]);
        const float v1 = d * __bfloat162float(xv[8 * jj + 2 * t4 + 1]);
        if (hi) { acc[4 * jj + 2] += v0; acc[4 * jj + 3] += v1; }
        else { acc[4 * jj] += v0; acc[4 * jj + 1] += v1; }
      }
    }
  }

  const int row_w = rb * (NWARP * 16) + warp * 16;
  if (splits == 1) {
#pragma unroll
    for (int j = 0; j < TOK / 8; ++j) {
      const int t0 = 8 * j + 2 * t4;
      if (t0 < Mz) {
        out[(size_t)(t0z + t0) * N + row_w + g] = cvt_out<OutT>(acc[4 * j]);
        out[(size_t)(t0z + t0) * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 2]);
      }
      if (t0 + 1 < Mz) {
        out[(size_t)(t0z + t0 + 1) * N + row_w + g] = cvt_out<OutT>(acc[4 * j + 1]);
        out[(size_t)(t0z + t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 3]);
      }
    }
    return;
  }
  {
    float4* wsp = reinterpret_cast<float4*>(ws) + ((size_t)(zh * nrb + rb) * splits + sp) * (NACC / 4) * NT;
#pragma unroll
    for (int j = 0; j < NACC / 4; ++j)
      __stcg(wsp + j * NT + tid, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));
  }
  named_bar(1, NT);
  if (tid == 0) {
    // release: every thread's partial (ordered before the CTA barrier) is visible before the count; acquire on the
    // spin makes the other CTAs' partials visible to this CTA after the barrier below
    int old;
    asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(counters + zh * nrb + rb) : "memory");
    s_last = (old % splits) == splits - 1;
    if (dist) {
      const int target = (old / splits + 1) * splits;
      int v;
      do {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(counters + zh * nrb + rb) : "memory");
      } while (v - target < 0);
    } else if (s_last) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
    }
  }
  named_bar(1, NT);
  if (!dist && !s_last) return;
  const int j0 = dist ? (int)(((long long)sp * (NACC / 4)) / splits) : 0;
  const int j1 = dist ? (int)(((long long)(sp + 1) * (NACC / 4)) / splits) : NACC / 4;
  const float4* base = reinterpret_cast<const float4*>(ws) + (size_t)(zh * nrb + rb) * splits * (NACC / 4) * NT;
  for (int j = j0; j < j1; ++j) {
    float4 s4 = make_float4(0.f, 0.f, 0.f, 0.f);
    int q = 0;
    for (; q + 4 <= splits; q += 4) {
      const float4 v0 = __ldcg(base + ((size_t)(q + 0) * (NACC / 4) + j) * NT + tid);
      const float4 v1 = __ldcg(base + ((size_t)(q + 1) * (NACC / 4) + j) * NT + tid);
      const float4 v2 = __ldcg(base + ((size_t)(q + 2) * (NACC / 4) + j) * NT + tid);
      const float4 v3 = __ldcg(base + ((size_t)(q + 3) * (NACC / 4) + j) * NT + tid);
      s4.x += v0.x + v1.x + v2.x + v3.x; s4.y += v0.y + v1.y + v2.y + v3.y;
      s4.z += v0.z + v1.z + v2.z + v3.z; s4.w += v0.w + v1.w + v2.w + v3.w;
    }
    for (; q < splits; ++q) {
      const float4 v = __ldcg(base + ((size_t)q * (NACC / 4) + j) * NT + tid);
      s4.x += v.x; s4.y += v.y; s4.z += v.z; s4.w += v.w;
    }
    const int t0 = 8 * j + 2 * t4;
    if (t0 < Mz) {
      out[(size_t)(t0z + t0) * N + row_w + g] = cvt_out<OutT>(s4.x);
      out[(size_t)(t0z + t0) * N + row_w + g + 8] = cvt_out<OutT>(s4.z);
    }
    if (t0 + 1 < Mz) {
      out[(size_t)(t0z + t0 + 1) * N + row_w + g] = cvt_out<OutT>(s4.y);
      out[(size_t)(t0z + t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(s4.w);
    }
  }
}

#define SK2_WAIT(bar, par) mbar_wait_sleep((bar), (par))
#define SK2_DIAG 0
// ============================================================================ sk2 (m <= 32): swapped operands
// A = x tile (16 tokens x 16 k; ldmatrix from the TMA-loaded, 128B-swizzled tile), B = weights (8 rows x 16 k),
// decoded to registers from the 12-bit stream (BF16 hi + lo for the router).  Each CTA owns R rows over the whole
// K: no cross-CTA reduction.  Warps split the CTA's rows (NWR x NT n8 tiles) and, inside every stage, K (WSK).
// A stage = UPS 64-k units: x tiles [UPS][TOKR rows x 128 B] (TMA, rows >= M zero-filled) + this CTA's weights.
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
          bool PK>
__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1)) * 32, 1)
sk2_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,
           const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out,
           const int2* __restrict__ ptab, int pmax, uint32_t base4, int M, int N, int K, int dg,
           unsigned long long* __restrict__ dbg) {
  const int dgv = SK2_DIAG ? dg : 0;   // diagnostics (dg) compiled out of production builds
  constexpr int NW = NWR * WSK;
  constexpr int NC = NW * 32;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int XT = TOKR * 128;
  constexpr int XBY = UPS * XT;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  // partial sums [warp][token][RP] (rows fastest, padded): 64-bit stores in, 128-bit loads out
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);   // >= R, = 8 (mod 32): conflict-free 64-bit stores
  constexpr int CP = R + 1;                         // corr[token][CP]: odd stride, conflict-free per-token updates
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * SST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8, qbar = pbar + 16;
  // corrections, one copy per escape warp: [NESC][TOKS tokens][CP]; escape warps take turns on the stages
  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");
  float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);
  constexpr int CSZ = (TOKS * CP + 3) & ~3;
  float* peer = corr + NESC * CSZ;                       // [CL-1][WSK][TOKS][RP]: ranks > 0 per-warp sums
  int2* ptab_s = reinterpret_cast<int2*>(peer + (CL > 1 ? (CL - 1) * WSK * TOKS * RP : 0));   // [pmax]: escapes
  const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + pmax);   // 128 B of zeros (x rows >= M)
  // m <= 8: the x box has exactly M rows per 64-k unit (packed, M*128 B per unit; no zero rows moved)
  // PK (M < TOKR, or TOKR == 8): packed x, exactly M rows per 64-k unit (no out-of-bounds TMA rows; rows >= M
  // read zrow); else the full TOKR-row tile with compile-time addressing
  const int Mb = PK ? M : TOKR;
  const uint32_t XU = (uint32_t)Mb * 128u;
  const uint32_t XBYr = UPS * XU;
  float* red = reinterpret_cast<float*>(gbase);   // reuses the ring once every stage is consumed

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  // CL = 2: a cluster of two CTAs shares a row block; each streams one half of K, rank 1 hands its sums to rank 0
  const int cta = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;
  const int tst = K / (UPS * 64);                      // stages over all of K
  const int gs0 = (crank * tst) / CL;                  // this CTA's first stage (uneven split for CL = 3)
  const int nst = ((crank + 1) * tst) / CL - gs0;      // and its stage count
  // stage-major weight stream: [stage][row block][...] (at any moment all CTAs read one contiguous region)
  const uint8_t* wsrc = Ws + (size_t)cta * WBY;
  const size_t wstride = (size_t)(gridDim.x / CL) * WBY;

  if (tid == 0) {
    // stage 0 first of all (the first bytes' latency is the ramp of the whole kernel): the weight copy needs only
    // its barrier; the tensor map prefetch goes out before it so the x box follows right behind. In a real cluster
    // (CL > 1) a cluster-scope release issued AFTER a copy is in flight waits for it (~0.7 us): there every barrier
    // is initialized and fenced before the first copy.
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    mbar_init(full0, 1);
    if constexpr (CL > 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      if (crank == 0) mbar_expect_tx(qbar, (CL - 1) * NC * MT * NT * 16);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(full0, ((dgv & 4) ? 0 : XBYr) + WBY);
    bulk_g2s(sbase + XBY, wsrc + (size_t)gs0 * wstride, WBY, full0);
    if (!(dgv & 4)) tma_load_3d(sbase, &xmap, full0, 0, 0, gs0 * UPS);
    if (COMP) {   // this CTA's escape table
      if constexpr (CL == 1) {
        mbar_init(pbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      mbar_expect_tx(pbar, pmax * 8);
      bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
    }
    if constexpr (CL == 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      if (!COMP) mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;
  // local barriers are all this CTA needs to start streaming; the cluster barrier (rank 0's qbar initialized before
  // ranks > 0 send into it) is only arrived at here and waited on right before the remote stores
  __syncthreads();
  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // inits fenced above

  if (warp == NW) {
    // producer warp: lane 0 refills the ring
    if (lane == 0) {
      for (int st = 1; st < nst; ++st) {
        const int slot = st % NSTAGE;
        if (st >= NSTAGE) SK2_WAIT(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
        const uint32_t s0 = sbase + slot * SST;
        mbar_expect_tx(full0 + 8 * slot, ((dgv & 4) ? 0 : XBYr) + WBY);
        bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);
        if (!(dgv & 4)) tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);
      }
    }
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  if (warp >= NW + 1) {
    // NESC escape warps take turns on the stages (each has NESC stage-times per stage): exact corrections for the
    // escapes, read from the x tiles of the ring as each stage lands (the table is in k order); lane t owns token t,
    // so corr[t][row] accumulates with no atomics; each warp has its own copy
    const int ew = warp - (NW + 1);
    if (COMP) {
      float* cr = corr + ew * CSZ;
      for (int i = lane; i < TOKS * CP; i += 32) cr[i] = 0.f;
      mbar_wait_sleep(pbar, 0);
      const int cnt = ptab_s[0].x;
      constexpr int KST = UPS * 64;
      const uint32_t bq = base4 & 0xFFu;
      int pe = 1;
      for (int st = 0; st < nst; ++st) {
        const int kbeg = (gs0 + st) * KST, kend = kbeg + KST;
        const int slot = st % NSTAGE;
        // Every escape warp observes every stage, in order, works only on its own (st % NESC == ew), and hands EVERY
        // stage back (the empty barriers count NW + NESC arrivals). The producer therefore never refills a slot
        // before every escape warp has seen the stage it held, so no warp can find its slot two phases ahead (a
        // parity wait that aliases and wedges the ring: astra review 2B, reproduced with a delayed escape warp).
        SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);
        if ((st % NESC) != ew) {   // another warp's stage: skip its escapes, hand the slot back
          while (pe <= cnt && (ptab_s[pe].x & 0xFFFF) < kend) ++pe;
          __syncwarp();
          if (lane == 0) mbar_arrive(empty0 + 8 * slot);
          continue;
        }
        const unsigned char* xs = gbase + slot * SST;
        while (pe <= cnt) {
          const int2 e = ptab_s[pe];
          const int kk = e.x & 0xFFFF;
          if (kk >= kend) break;
          if (lane < M && kk >= kbeg) {
            const int kl = kk - kbeg, u = kl >> 6, kc = kl & 63;
            const __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(
                xs + u * XU + lane * 128 + (((kc >> 3) ^ ((u * Mb + lane) & 7)) << 4) + (kc & 7) * 2);
            cr[lane * CP + (e.x >> 16)] += esc_delta((uint32_t)e.y, bq) * __bfloat162float(v);
          }
          ++pe;
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
    }
    mbar_arrive(cbar);
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }

  // ---------------- consumers
  const int wr = warp / WSK, wk = warp % WSK;
  const int g = lane >> 2, t4 = lane & 3;
  const int q = lane >> 3;
  const int chi = q >> 1;
  int trow[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) trow[mt] = TOKR >= 16 ? mt * 16 + (lane & 7) + 8 * (q & 1) : (lane & 7);
  float acc[NACC][MT][NT][4];
#pragma unroll
  for (int c = 0; c < NACC; ++c)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) acc[c][mt][nt][0] = acc[c][mt][nt][1] = acc[c][mt][nt][2] = acc[c][mt][nt][3] = 0.f;

  for (int st = 0; st < nst; ++st) {
    const int slot = st % NSTAGE;
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    const uint32_t s0 = sbase + slot * SST;
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) {
      const int ui = wk * UPW + uu;
      const uint32_t xt = s0 + ui * XU;
      const uint32_t wb = s0 + XBY + (warp * UPW + uu) * NT * TU;
      // 1) every shared-memory load of this unit first (weights of all tiles, x fragments of all 4 k-steps)
      uint4 lw[NT];
      uint2 cw[NT];
      uint32_t b[NT][8];
      uint32_t bl[HL ? NT : 1][8];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        if constexpr (COMP) {
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(lw[nt].x), "=r"(lw[nt].y), "=r"(lw[nt].z), "=r"(lw[nt].w) : "r"(wb + nt * TU + lane * 16));
          asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cw[nt].x), "=r"(cw[nt].y) : "r"(wb + nt * TU + 512 + lane * 8));
        } else {
          const uint32_t a0 = wb + nt * TU + lane * 32;
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][0]), "=r"(b[nt][1]), "=r"(b[nt][2]), "=r"(b[nt][3]) : "r"(a0));
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][4]), "=r"(b[nt][5]), "=r"(b[nt][6]), "=r"(b[nt][7]) : "r"(a0 + 16));
          if constexpr (HL) {
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][0]), "=r"(bl[nt][1]), "=r"(bl[nt][2]), "=r"(bl[nt][3]) : "r"(a0 + 1024));
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][4]), "=r"(bl[nt][5]), "=r"(bl[nt][6]), "=r"(bl[nt][7]) : "r"(a0 + 1040));
          }
        }
      }
      uint32_t a[4][MT][4];
      if (dgv & 16) {
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
            ldsm_x4((PK && trow[mt] >= M) ? zrow
                        : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),
                    a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
      }
      // the stage's shared memory is in registers now: hand the slot back before decoding and multiplying
      if (UPW == 1 && uu == 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
      // 2) decode
      if constexpr (COMP) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);
          decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);
        }
      }
      // 3) tensor-core work: independent accumulators per k-step
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            constexpr int HM = HL ? 2 : 1;
            mma_bf16(acc[((uu * 4 + j) * HM) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], b[nt][2 * j], b[nt][2 * j + 1]);
            if constexpr (HL)
              mma_bf16(acc[((uu * 4 + j) * HM + 1) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], bl[nt][2 * j], bl[nt][2 * j + 1]);
          }
    }
    if (UPW > 1) {
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8 * slot);
    }
  }

  // ---------------- epilogue: K-warps reduce through shared memory (the ring is free now)
  if constexpr (COMP) mbar_wait(cbar, 0);   // the escape warp reads the ring's x tiles until it is done
  if (CL > 1 && crank > 0) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // rank 0's qbar is initialized
    // ranks > 0: every accumulator goes straight into rank 0's peer buffer (slot crank - 1) by st.async
    // (completes rank 0's qbar transaction count; no fence, no wait), escape corrections folded into k-warp 0's
    const uint32_t peer_l = (uint32_t)__cvta_generic_to_shared(peer + (crank - 1) * WSK * TOKS * RP);
    uint32_t peer_r, qbar_r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(peer_r) : "r"(peer_l));
    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(qbar_r) : "r"(qbar));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int row = (wr * NT + nt) * 8 + 2 * t4;
        const int tok = mt * 16 + g;
        float v[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          v[e] = acc[0][mt][nt][e];
#pragma unroll
          for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];
        }
        if (COMP && wk == 0) {
          v[0] += corr[tok * CP + row];
          v[1] += corr[tok * CP + row + 1];
          if (tok + 8 < 32) {
            v[2] += corr[(tok + 8) * CP + row];
            v[3] += corr[(tok + 8) * CP + row + 1];
          }
        }
        const uint32_t a0 = peer_r + (uint32_t)(((wk * TOKS + tok) * RP + row) * 4);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                     :: "r"(a0), "r"(__float_as_uint(v[0])), "r"(__float_as_uint(v[1])), "r"(qbar_r) : "memory");
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                     :: "r"(a0 + 8 * RP * 4), "r"(__float_as_uint(v[2])), "r"(__float_as_uint(v[3])), "r"(qbar_r) : "memory");
      }
    return;
  }
  named_bar(1, NC);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int row = (wr * NT + nt) * 8 + 2 * t4;
      const int tok = mt * 16 + g;
      float* r0 = red + (wk * TOKS + tok) * RP + row;
      float v[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        v[e] = acc[0][mt][nt][e];
#pragma unroll
        for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];
      }
      *reinterpret_cast<float2*>(r0) = make_float2(v[0], v[1]);
      *reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(v[2], v[3]);
    }
  named_bar(1, NC);
  if constexpr (CL > 1) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    mbar_wait_cluster(qbar, 0);
  }
  constexpr int R4 = R / 4;
  for (int idx = tid; idx < R4 * M; idx += NC) {
    const int tt = idx / R4, row = (idx - tt * R4) * 4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (COMP) {
#pragma unroll
      for (int c = 0; c < NESC; ++c) {
        v.x += corr[c * CSZ + tt * CP + row];
        v.y += corr[c * CSZ + tt * CP + row + 1];
        v.z += corr[c * CSZ + tt * CP + row + 2];
        v.w += corr[c * CSZ + tt * CP + row + 3];
      }
    }
#pragma unroll
    for (int w = 0; w < WSK; ++w) {
      const float4 p = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
      v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
#pragma unroll
      for (int c = 0; c < CL - 1; ++c) {
        const float4 q = *reinterpret_cast<const float4*>(peer + ((c * WSK + w) * TOKS + tt) * RP + row);
        v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
      }
    }
    OutT* o = out + (size_t)tt * N + cta * R + row;
    if (COMP && ptab_s[0].y != 0)   // escape-balanced row order (v135): 4-row groups moved whole, so they stay contiguous
      o = out + (size_t)tt * N + reinterpret_cast<const int*>(ptab_s + ptab_s[0].y)[row];
    if constexpr (sizeof(OutT) == 4) {
      *reinterpret_cast<float4*>(o) = v;
    } else {
      __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
      uint2 pk;
      pk.x = *reinterpret_cast<uint32_t*>(&lo);
      pk.y = *reinterpret_cast<uint32_t*>(&hi);
      *reinterpret_cast<uint2*>(o) = pk;
    }
  }
}

// ============================================================================ gq (m 33..256): BF16 weights, SS-wgmma
// One CTA = BM = NWG*64 weight rows x BN tokens: W tile [BM x 64 k] and x tile [BN x 64 k] arrive by TMA (128B
// swizzle) into a ring fed by a producer warp; warpgroup w multiplies rows [64w, 64w+64) of every stage (all share
// the x tile, so x is read from L2 once per BM rows).  CL > 1: a cluster of CL CTAs splits K; ranks > 0 hand their
// accumulators to rank 0 by st.async (completing rank 0's barrier transaction count); rank 0 adds and stores BF16.
template <int BN, int NWG, int NSTAGE, int CL>
__global__ void __launch_bounds__(NWG * 128 + 32, 1)
gq_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX,
          __nv_bfloat16* __restrict__ out, int M, int N, int K) {
  constexpr int BM = NWG * 64;
  constexpr int A_BYTES = BM * 128;
  constexpr int B_BYTES = BN * 128;
  constexpr int ST = A_BYTES + B_BYTES;
  constexpr int NACC = BN / 2;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * ST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, qbar = bars + 16 * NSTAGE;
  float* peer = reinterpret_cast<float*>(gbase + NSTAGE * ST + 16 * NSTAGE + 16);   // [CL-1][NWG][NACC][128]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rb = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;
  const int U = K >> 6;
  const int u0 = (crank * U) / CL, u1 = ((crank + 1) * U) / CL;
  const int nkb = u1 - u0;
  const int xrows = min(M, BN);   // x rows actually loaded (rows >= M of the tile only feed outputs that are dropped)

  if (tid == 0) {
    for (int i = 0; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NWG); }
    mbar_init(qbar, 1);
    if (CL == 2) mbar_expect_tx(qbar, NWG * 64 * NACC * 4);   // split epilogue: the peer's half of our rows
    else if (CL > 1 && crank == 0) mbar_expect_tx(qbar, (CL - 1) * NWG * NACC * 128 * 4);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    // the first ring of stages goes out right away (no cluster barrier in front of it: a cluster-scope release
    // issued after a copy is in flight waits for it, and the stages only need this CTA's barriers)
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < NSTAGE && i < nkb; ++i) {
      mbar_expect_tx(full0 + 8 * i, A_BYTES + xrows * 128);
      const int kg = (u0 + i) * 64;
      tma_load_2d_ef(sbase + i * ST, &mapW, full0 + 8 * i, kg, rb * BM);
      tma_load_2d_el(sbase + i * ST + A_BYTES, &mapX, full0 + 8 * i, kg, 0);
    }
  }
  __syncthreads();
  // cluster barrier: arrived here (relaxed: the barrier inits are fenced above), waited on only before remote stores
  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

  if (warp == NWG * 4) {
    if (lane == 0) {
      for (int i = NSTAGE; i < nkb; ++i) {
        const int slot = i % NSTAGE;
        if (i >= NSTAGE) mbar_wait(empty0 + 8 * slot, ((i / NSTAGE) - 1) & 1);   // busy wait
        mbar_expect_tx(full0 + 8 * slot, A_BYTES + xrows * 128);
        const int kg = (u0 + i) * 64;
        tma_load_2d_ef(sbase + slot * ST, &mapW, full0 + 8 * slot, kg, rb * BM);
        tma_load_2d_el(sbase + slot * ST + A_BYTES, &mapX, full0 + 8 * slot, kg, 0);
      }
    }
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }

  const int wg = warp >> 2, t = tid & 127;
  float acc[NACC];
#pragma unroll
  for (int q = 0; q < NACC; ++q) acc[q] = 0.f;
  for (int i = 0; i < nkb; ++i) {
    const int slot = i % NSTAGE;
    mbar_wait_sleep(full0 + 8 * slot, (i / NSTAGE) & 1);
    const uint32_t a_st = sbase + slot * ST + wg * (64 * 128);
    const uint32_t b_st = sbase + slot * ST + A_BYTES;
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    wg_fence();
#pragma unroll
    for (int j = 0; j < 4; ++j) wgmma_ss<BN>(acc, make_desc_sw128(a_st + j * 32), make_desc_sw128(b_st + j * 32));
    wg_commit();
    wg_wait<1>();   // the previous stage's group is done: hand its slot back
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    if (i > 0 && t == 0) mbar_arrive(empty0 + 8 * ((i - 1) % NSTAGE));
  }
  wg_wait<0>();
#pragma unroll
  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");

  if constexpr (CL <= 2) {
    // CL = 2: rank r finishes rows half r of every warpgroup (warps 2r, 2r+1); the other two warps hand their sums
    // to the peer by st.async (into [wg][warp][lane][NACC + 4]). The kept rows go out through a shared-memory
    // staging tile [wg][token][rows] so that each token's rows are written as contiguous 16-byte chunks.
    constexpr int RS = NACC + 4;
    constexpr int KR = CL == 2 ? 32 : 64;          // kept rows per warpgroup
    const int q = warp & 3;
    const int keep_lo = CL == 2 ? 2 * crank : 0;   // first kept warp of the warpgroup
    const bool keep = CL == 1 || (q >> 1) == crank;
    if (CL == 2 && !keep) {
      const int ql = q & 1;
      const uint32_t rl = (uint32_t)__cvta_generic_to_shared(peer + ((wg * 2 + ql) * 32 + lane) * RS);
      uint32_t rr, qb;
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // the peer's qbar is initialized
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rr) : "r"(rl), "r"(crank ^ 1));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(qb) : "r"(qbar), "r"(crank ^ 1));
#pragma unroll
      for (int i = 0; i < NACC; i += 4)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(rr + i * 4), "r"(__float_as_uint(acc[i])), "r"(__float_as_uint(acc[i + 1])),
                        "r"(__float_as_uint(acc[i + 2])), "r"(__float_as_uint(acc[i + 3])), "r"(qb) : "memory");
      return;
    }
    if constexpr (CL == 2) {
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      mbar_wait_cluster(qbar, 0);
      const float* rv = peer + ((wg * 2 + (q & 1)) * 32 + lane) * RS;
#pragma unroll
      for (int i = 0; i < NACC; i += 4) {
        const float4 p4 = *reinterpret_cast<const float4*>(rv + i);
        acc[i] += p4.x; acc[i + 1] += p4.y; acc[i + 2] += p4.z; acc[i + 3] += p4.w;
      }
    }
    // stage BF16 [wg][token][KR rows] in the idle ring (every warpgroup's ring reads are over: wg_wait<0> above;
    // the TMA writes all landed before the last full-barrier wait)
    if constexpr (NWG > 1) named_bar(1, NWG * (CL == 2 ? 64 : 128));
    __nv_bfloat16* stg = reinterpret_cast<__nv_bfloat16*>(gbase);
    {
      const int g = lane >> 2, t4 = lane & 3;
      const int rk = (q - keep_lo) * 16;   // this warp's first kept row
#pragma unroll
      for (int j = 0; j < BN / 8; ++j) {
        const int t0 = 8 * j + 2 * t4;
        __nv_bfloat16* s0 = stg + ((size_t)wg * BN + t0) * KR + rk + g;
        s0[0] = __float2bfloat16_rn(acc[4 * j]);
        s0[8] = __float2bfloat16_rn(acc[4 * j + 2]);
        s0[KR] = __float2bfloat16_rn(acc[4 * j + 1]);
        s0[KR + 8] = __float2bfloat16_rn(acc[4 * j + 3]);
      }
    }
    named_bar(2, NWG * (CL == 2 ? 64 : 128));
    {
      constexpr int CH = KR / 8;               // 16-byte chunks per token row
      const int nkt = NWG * (CL == 2 ? 64 : 128);
      const int kt = (q - keep_lo) * 32 + lane + wg * (CL == 2 ? 64 : 128);
      for (int idx = kt; idx < NWG * BN * CH; idx += nkt) {
        const int c = idx % CH, tt = (idx / CH) % BN, w2 = idx / (CH * BN);
        if (tt < M) {
          const uint4 v = *reinterpret_cast<const uint4*>(stg + ((size_t)w2 * BN + tt) * KR + c * 8);
          *reinterpret_cast<uint4*>(out + (size_t)tt * N + rb * BM + w2 * 64 + (CL == 2 ? crank * 32 : 0) + c * 8) = v;
        }
      }
    }
    return;
  }
}

// ============================================================================ gqx (m 33..256): BF16 weights, big tiles
// CTA = BM = 64 NWG weight rows x BN tokens over 1/CL of K; a cluster of CL CTAs covers all of K for one row block.
// Ring of TMA'd W [BM x 64] and x [BN x 64] tiles (128B swizzle) fed by a producer warp; warpgroup w runs SS-wgmma
// m64nBN on rows [64w, 64w + 64). Reduction: after every rank's main loop (cluster barrier: every ring is free), each
// rank owns BN/CL tokens; every thread st.async's the other ranks' token blocks of its accumulator fragment into the
// owner's ring space ([src rank][thread][4 JR floats]) and sums the CL-1 incoming copies of its own block.
template <int BN, int NWG, int NSTAGE, int CL, bool PUSH = false, bool TRIG = false>
__global__ void __launch_bounds__(NWG * 128 + 32, 1)
gqx_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX,
           __nv_bfloat16* __restrict__ out, int M, int N, int K) {
  constexpr int BM = NWG * 64;
  constexpr int A_BYTES = BM * 128;
  constexpr int B_BYTES = BN * 128;
  constexpr int ST = A_BYTES + B_BYTES;
  constexpr int NACC = BN / 2;
  constexpr int NTH = NWG * 128;
  constexpr int NB = BN / 8;                 // 8-token blocks of the tile; rank r owns blocks [r NB / CL, (r+1) NB / CL)
  constexpr int JM = (NB + CL - 1) / CL;     // most blocks a rank owns
  static_assert(CL <= NB, "gqx: every rank owns at least one token block");
  static_assert(((NB + CL - 1) / CL) * 8 * BM * 2 <= NSTAGE * ST, "gqx: the BF16 staging tile must fit in the ring");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * ST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, rbar = bars + 16 * NSTAGE;
  // CL > 1: this rank's accumulator fragments [NB][NTH] float4, outside the ring (written right after the main loop)
  float4* frag = reinterpret_cast<float4*>(gbase + NSTAGE * ST + 16 * NSTAGE + 16);
  float* recv = reinterpret_cast<float*>(gbase);   // [CL][NTH][4 JM] (the ring, once every rank is done with it)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  uint32_t crank = 0;
  if constexpr (CL > 1) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(crank));
  const int rb = blockIdx.x / CL;
  const int U = K >> 6;
  const int u0 = ((int)crank * U) / CL, u1 = (((int)crank + 1) * U) / CL;
  const int nkb = u1 - u0;
  const int xrows = min(M, BN);

  if (tid == 0) {
    for (int i = 0; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NWG); }
    mbar_init(rbar, 1);
    if constexpr (PUSH) {   // the bytes the other ranks will push into this rank (2 sources x owned blocks)
      uint32_t cr;
      asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(cr));
      mbar_expect_tx(rbar, cr == CL - 1 ? 2 * (NB - (CL - 1) * (NB / CL)) * NTH * 16 : 2 * (NB / CL) * NTH * 16);
    }

    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < NSTAGE && i < nkb; ++i) {
      mbar_expect_tx(full0 + 8 * i, A_BYTES + xrows * 128);
      const int kg = (u0 + i) * 64;
      tma_load_2d_ef(sbase + i * ST, &mapW, full0 + 8 * i, kg, rb * BM);
      tma_load_2d_el(sbase + i * ST + A_BYTES, &mapX, full0 + 8 * i, kg, 0);
    }
  }
  __syncthreads();
  if constexpr (PUSH) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

  if (warp == NWG * 4) {   // producer: refills; then joins the cluster barrier
    if (lane == 0) {
      for (int i = NSTAGE; i < nkb; ++i) {
        const int slot = i % NSTAGE;
        mbar_wait(empty0 + 8 * slot, ((i / NSTAGE) - 1) & 1);   // busy wait: a sleeping producer refills late
        mbar_expect_tx(full0 + 8 * slot, A_BYTES + xrows * 128);
        const int kg = (u0 + i) * 64;
        tma_load_2d_ef(sbase + slot * ST, &mapW, full0 + 8 * slot, kg, rb * BM);
        tma_load_2d_el(sbase + slot * ST + A_BYTES, &mapX, full0 + 8 * slot, kg, 0);
      }
    }
    __syncwarp();
    if constexpr (TRIG) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if constexpr (PUSH) {   // matches the early arrive
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    } else if constexpr (CL > 1) {   // the consumers' two cluster barriers (fragments written, reads done)
      asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
      asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    }
    return;
  }

  const int wg = warp >> 2, t = tid & 127;
  float acc[NACC];
#pragma unroll
  for (int q = 0; q < NACC; ++q) acc[q] = 0.f;
  for (int i = 0; i < nkb; ++i) {
    const int slot = i % NSTAGE;
    mbar_wait(full0 + 8 * slot, (i / NSTAGE) & 1);
    const uint32_t a_st = sbase + slot * ST + wg * (64 * 128);
    const uint32_t b_st = sbase + slot * ST + A_BYTES;
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    wg_fence();
#pragma unroll
    for (int j = 0; j < 4; ++j) wgmma_ss<BN>(acc, make_desc_sw128(a_st + j * 32), make_desc_sw128(b_st + j * 32));
    wg_commit();
    wg_wait<1>();
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    if (i > 0 && t == 0) mbar_arrive(empty0 + 8 * ((i - 1) % NSTAGE));
  }
  wg_wait<0>();
#pragma unroll
  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");

  const int g = lane >> 2, t4 = lane & 3;
  if constexpr (PUSH) {
    // push epilogue (booth-algo fork J): his PTX, one inline-asm statement; accumulators %0..%63,
    // out / M / N %64 / %65 / %66
    static_assert(BN == 128 && NWG == 1 && NSTAGE == 8 && CL == 3, "gqx push: written for the qkv_gate config");
    asm volatile(
@GQX_PUSH_ASM@
        :: "f"(acc[0]), "f"(acc[1]), "f"(acc[2]), "f"(acc[3]), "f"(acc[4]), "f"(acc[5]), "f"(acc[6]), "f"(acc[7]), "f"(acc[8]), "f"(acc[9]), "f"(acc[10]), "f"(acc[11]), "f"(acc[12]), "f"(acc[13]), "f"(acc[14]), "f"(acc[15]), "f"(acc[16]), "f"(acc[17]), "f"(acc[18]), "f"(acc[19]), "f"(acc[20]), "f"(acc[21]), "f"(acc[22]), "f"(acc[23]), "f"(acc[24]), "f"(acc[25]), "f"(acc[26]), "f"(acc[27]), "f"(acc[28]), "f"(acc[29]), "f"(acc[30]), "f"(acc[31]), "f"(acc[32]), "f"(acc[33]), "f"(acc[34]), "f"(acc[35]), "f"(acc[36]), "f"(acc[37]), "f"(acc[38]), "f"(acc[39]), "f"(acc[40]), "f"(acc[41]), "f"(acc[42]), "f"(acc[43]), "f"(acc[44]), "f"(acc[45]), "f"(acc[46]), "f"(acc[47]), "f"(acc[48]), "f"(acc[49]), "f"(acc[50]), "f"(acc[51]), "f"(acc[52]), "f"(acc[53]), "f"(acc[54]), "f"(acc[55]), "f"(acc[56]), "f"(acc[57]), "f"(acc[58]), "f"(acc[59]), "f"(acc[60]), "f"(acc[61]), "f"(acc[62]), "f"(acc[63]),
           "l"(out), "r"(M), "r"(N) : "memory");
  } else if constexpr (CL > 1) {
    // 1) fragments out right away (own area: no need to wait for the other ranks' main loops), 2) one cluster
    // barrier, 3) the owner of each token block sums the other ranks' copies over DSMEM, stages BF16 [token][64 rows]
    // in its own (free) ring and 4) writes each token's 64 rows as 128 contiguous bytes; 5) exit barrier
#pragma unroll
    for (int j = 0; j < NB; ++j) frag[j * NTH + tid] = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    const uint32_t fl = (uint32_t)__cvta_generic_to_shared(frag);
    __nv_bfloat16* stg = reinterpret_cast<__nv_bfloat16*>(gbase);   // [owned tokens][BM rows]
    const int jlo = ((int)crank * NB) / CL, jhi = (((int)crank + 1) * NB) / CL;
    const int rl = wg * 64 + (warp & 3) * 16 + g;   // this thread's first row within the tile
#pragma unroll
    for (int r = 0; r < CL; ++r) {
      if (r != (int)crank) continue;
#pragma unroll
      for (int j = 0; j < NB; ++j) {
        if (j < (r * NB) / CL || j >= ((r + 1) * NB) / CL) continue;
        float4 pv[CL];
#pragma unroll
        for (int r2 = 0; r2 < CL; ++r2) {
          if (r2 == r) continue;
          uint32_t ra;
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(fl + (uint32_t)((j * NTH + tid) * 16)), "r"(r2));
          asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];"
                       : "=f"(pv[r2].x), "=f"(pv[r2].y), "=f"(pv[r2].z), "=f"(pv[r2].w) : "r"(ra) : "memory");
        }
        float v0 = acc[4 * j], v1 = acc[4 * j + 1], v2 = acc[4 * j + 2], v3 = acc[4 * j + 3];
#pragma unroll
        for (int r2 = 0; r2 < CL; ++r2) {
          if (r2 == r) continue;
          v0 += pv[r2].x; v1 += pv[r2].y; v2 += pv[r2].z; v3 += pv[r2].w;
        }
        const int tl = 8 * (j - (r * NB) / CL) + 2 * t4;   // token within the owned slice
        stg[tl * BM + rl] = __float2bfloat16_rn(v0);
        stg[tl * BM + rl + 8] = __float2bfloat16_rn(v2);
        stg[(tl + 1) * BM + rl] = __float2bfloat16_rn(v1);
        stg[(tl + 1) * BM + rl + 8] = __float2bfloat16_rn(v3);
      }
    }
    named_bar(1, NTH);
    {
      constexpr int CH = BM / 8;                 // 16-byte chunks per token row
      const int nt = 8 * (jhi - jlo);
      for (int idx = tid; idx < nt * CH; idx += NTH) {
        const int tt = idx / CH, c = idx - tt * CH;
        const int tok = 8 * jlo + tt;
        if (tok < M)
          *reinterpret_cast<uint4*>(out + (size_t)tok * N + rb * BM + c * 8) =
              *reinterpret_cast<const uint4*>(stg + tt * BM + c * 8);
      }
    }
    // nobody leaves while another rank may still read its fragments
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  } else {
  }
}

// ============================================================================ router GEMV (m = 1): FP32 weights
// read directly (8.4 MB, no hi/lo split), ROWS rows per CTA, 256 threads; thread i owns k = 8i + 2048j (j < 4): every
// weight and x load is issued before the first FMA; warp butterfly then a fixed-order cross-warp sum (deterministic).
template <int ROWS, int MMAX>
__global__ void __launch_bounds__(256) rgemv_kernel(const float* __restrict__ W, const __nv_bfloat16* __restrict__ x,
                                                    float* __restrict__ out, int M, int N) {
  constexpr int K = 8192;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  float4 w[ROWS][8];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4* p = reinterpret_cast<const float4*>(W + (size_t)(r0 + r) * K + j * 2048 + tid * 8);
      w[r][2 * j] = __ldg(p); w[r][2 * j + 1] = __ldg(p + 1);
    }
  float acc[ROWS][MMAX];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int t = 0; t < MMAX; ++t) acc[r][t] = 0.f;
#pragma unroll
  for (int t = 0; t < MMAX; ++t) {
    if (t >= M) break;
    uint4 xv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) xv[j] = __ldg(reinterpret_cast<const uint4*>(x + (size_t)t * K + j * 2048 + tid * 8));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&xv[j]);
      float xf[8];
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(h[e]); xf[2 * e] = f.x; xf[2 * e + 1] = f.y; }
#pragma unroll
      for (int r = 0; r < ROWS; ++r) {
        const float4 a = w[r][2 * j], b = w[r][2 * j + 1];
        float v = acc[r][t];
        v = fmaf(a.x, xf[0], v); v = fmaf(a.y, xf[1], v); v = fmaf(a.z, xf[2], v); v = fmaf(a.w, xf[3], v);
        v = fmaf(b.x, xf[4], v); v = fmaf(b.y, xf[5], v); v = fmaf(b.z, xf[6], v); v = fmaf(b.w, xf[7], v);
        acc[r][t] = v;
      }
    }
  }
  __shared__ float red[ROWS][MMAX][8];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int t = 0; t < MMAX; ++t) {
      float v = acc[r][t];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][t][warp] = v;
    }
  __syncthreads();
  if (tid < ROWS * MMAX) {
    const int r = tid / MMAX, t = tid % MMAX;
    if (t < M) {
      float v = 0.f;
#pragma unroll
      for (int q = 0; q < 8; ++q) v += red[r][t][q];
      out[(size_t)t * N + r0 + r] = v;
    }
  }
}

// ============================================================================ cgemv (m = 1): 12-bit compressed GEMV
// Lossless planes, row-major: L [N][K] low bytes, C [N][K/2] 4-bit codes (sign | exponent offset from base), byte j of
// each 4-byte group g holding codes 8g + j and 8g + j + 4. Exponents outside the 8-value window decode wrong and are
// corrected exactly by a dedicated escape warp from a per-CTA table (entry 0 = count; ((row << 16) | k, delta bits)).
// Every weight and x load is issued before the first FMA; fixed-order reductions (deterministic).
__device__ __forceinline__ uint32_t cg_hib(uint32_t c, uint32_t base4) {
  return ((c & 0x07070707u) + base4) | ((c << 4) & 0x80808080u);
}
template <int ROWS, int NTH, int K>
__global__ void __launch_bounds__(NTH + 32) cgemv_kernel(const uint8_t* __restrict__ L, const uint8_t* __restrict__ C,
    const __nv_bfloat16* __restrict__ x, const int2* __restrict__ etab, int pmax,
    __nv_bfloat16* __restrict__ out, uint32_t base4) {
  constexpr int PER = K / (16 * NTH);
  constexpr int NWARP = NTH / 32;
  static_assert(PER >= 1, "cgemv: K >= 16 NTH");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  __shared__ float red[ROWS][NWARP + 1];
  if (warp == NWARP) {   // escape warp: lane i takes entries 1 + i, 33 + i, ... (entry 0 = count); x[k] * delta per row
    const int2* tb = etab + (size_t)blockIdx.x * pmax;
    int2 mine = make_int2(0, 0);
    if (lane < pmax) mine = __ldg(&tb[lane]);
    const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);
    float ec[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) ec[r] = 0.f;
    for (int i0 = 0; i0 <= cnt; i0 += 32) {
      const int i = i0 + lane;
      int2 en = mine;
      if (i0 > 0) en = (i <= cnt) ? __ldg(&tb[i]) : make_int2(0, 0);
      if (i >= 1 && i <= cnt) {
        const float c = __bfloat162float(x[en.x & 0xFFFF]) * esc_delta((uint32_t)en.y, base4 & 0xFFu);
        const int rl = en.x >> 16;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) ec[r] += (rl == r) ? c : 0.f;
      }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      float v = ec[r];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][NWARP] = v;
    }
    __syncthreads();
    return;
  }
  uint4 lw[ROWS][PER]; uint2 cw[ROWS][PER]; uint4 xv[PER][2];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const size_t e0 = (size_t)(r0 + r) * K + (size_t)j * 16 * NTH + 16 * tid;
      lw[r][j] = __ldg(reinterpret_cast<const uint4*>(L + e0));
      cw[r][j] = __ldg(reinterpret_cast<const uint2*>(C + e0 / 2));
    }
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const __nv_bfloat16* xp = x + j * 16 * NTH + 16 * tid;
    xv[j][0] = __ldg(reinterpret_cast<const uint4*>(xp));
    xv[j][1] = __ldg(reinterpret_cast<const uint4*>(xp + 8));
  }
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    float xf[16];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv[j][h]);
#pragma unroll
      for (int e = 0; e < 4; ++e) { xf[8 * h + 2 * e] = __uint_as_float(xw[e] << 16); xf[8 * h + 2 * e + 1] = __uint_as_float(xw[e] & 0xFFFF0000u); }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const uint32_t lws[4] = {lw[r][j].x, lw[r][j].y, lw[r][j].z, lw[r][j].w};
      const uint32_t cws[2] = {cw[r][j].x, cw[r][j].y};
      float v = acc[r];
#pragma unroll
      for (int g = 0; g < 2; ++g) {           // 8-element groups: low bytes lws[2g], lws[2g+1]; codes cws[g]
        const uint32_t ha = cg_hib(cws[g] & 0x0F0F0F0Fu, base4);         // hi bytes of elements 0..3
        const uint32_t hb = cg_hib((cws[g] >> 4) & 0x0F0F0F0Fu, base4);  // hi bytes of elements 4..7
        const uint32_t la = lws[2 * g], lb = lws[2 * g + 1];
        const uint32_t p01 = __byte_perm(la, ha, 0x5140), p23 = __byte_perm(la, ha, 0x7362);
        const uint32_t p45 = __byte_perm(lb, hb, 0x5140), p67 = __byte_perm(lb, hb, 0x7362);
        const float* xg = xf + 8 * g;
        v = fmaf(__uint_as_float(p01 << 16), xg[0], v); v = fmaf(__uint_as_float(p01 & 0xFFFF0000u), xg[1], v);
        v = fmaf(__uint_as_float(p23 << 16), xg[2], v); v = fmaf(__uint_as_float(p23 & 0xFFFF0000u), xg[3], v);
        v = fmaf(__uint_as_float(p45 << 16), xg[4], v); v = fmaf(__uint_as_float(p45 & 0xFFFF0000u), xg[5], v);
        v = fmaf(__uint_as_float(p67 << 16), xg[6], v); v = fmaf(__uint_as_float(p67 & 0xFFFF0000u), xg[7], v);
      }
      acc[r] = v;
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[r][warp] = v;
  }
  __syncthreads();
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q <= NWARP; ++q) v += red[tid][q];
    out[r0 + tid] = __float2bfloat16_rn(v);
  }
}

// BF16 GEMV (the unpooler slice at m = 1: W[:1024] bf16 [1024, 4096]): 4 rows per CTA, 512 threads, thread i owns
// k = 8i (one 16 B load per row and one of x), fixed-order reductions.
template <int ROWS, int NTH, int K>
__global__ void __launch_bounds__(NTH) sgemv_kernel(const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ x,
                                                    __nv_bfloat16* __restrict__ out) {
  constexpr int PER = K / NTH / 8;
  constexpr int NWARP = NTH / 32;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  uint4 w[ROWS][PER], xv[PER];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < PER; ++j) w[r][j] = __ldg(reinterpret_cast<const uint4*>(W + (size_t)(r0 + r) * K + j * (NTH * 8) + tid * 8));
#pragma unroll
  for (int j = 0; j < PER; ++j) xv[j] = __ldg(reinterpret_cast<const uint4*>(x + j * (NTH * 8) + tid * 8));
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const __nv_bfloat162* hx = reinterpret_cast<const __nv_bfloat162*>(&xv[j]);
    float xf[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(hx[e]); xf[2 * e] = f.x; xf[2 * e + 1] = f.y; }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const __nv_bfloat162* hw = reinterpret_cast<const __nv_bfloat162*>(&w[r][j]);
      float v = acc[r];
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float2 a = __bfloat1622float2(hw[e]); v = fmaf(a.x, xf[2 * e], v); v = fmaf(a.y, xf[2 * e + 1], v); }
      acc[r] = v;
    }
  }
  __shared__ float red[ROWS][NWARP];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[r][warp] = v;
  }
  __syncthreads();
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q < NWARP; ++q) v += red[tid][q];
    out[r0 + tid] = __float2bfloat16_rn(v);
  }
}

// ============================================================================ rk: router GEMM, m 33..256 (sm_90)
// out[M, 256] (FP32) = x[M, 8192] (BF16) @ (hi + lo)[256, 8192]^T on router_cat = [hi | lo] [256, 16384] (BF16).
// CTA (192 threads) = 1 consumer warpgroup (SS-wgmma m64n64k16 on the hi tile, then the lo tile, of each 64-k block)
// + 1 producer warp (TMA, RK_QS-stage ring of 24 KB: hi 8 KB | lo 8 KB | x 8 KB, 128B swizzle) + 1 helper warp.
// Tile = 64 W rows x 64 tokens; split-K over S CTAs per tile (grid 4 x ntt x S <= 128: one CTA per SM, all resident).
// Each CTA ADDS its partial tile into the FP32 output (smem-transposed, 16 B red.add.v4.f32): the reduction is
// ORDER-DEPENDENT (run-to-run differences ~1e-7 relative, inside the router tolerance; POD item 6). The output is
// cleared inside the kernel: every CTA's helper warp reads the grid counter of this grid size (generation =
// value / grid: earlier launches' counts are complete and this CTA has not counted yet), clears its slice of out,
// counts it (release), waits (acquire, 2 s limit -> trap) until every CTA has counted, and releases the consumers'
// adds through a CTA mbarrier. Monotonic counters (one per token-tile count = per grid size): no host reset.
#define RK_QS 6
__device__ __forceinline__ uint64_t rk_desc(uint32_t addr) {   // K-major tile, 128 B rows, 128B swizzle, SBO 1024
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | (1ull << 62);
}
__device__ __forceinline__ void rk_mbar_init(uint32_t bar, uint32_t cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt)); }
__device__ __forceinline__ void rk_mbar_expect(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void rk_mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
__device__ __forceinline__ void rk_mbar_wait(uint32_t bar, uint32_t ph) {
  asm volatile("{\n.reg .pred P1;\nRKW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra RKW_%=;\n}\n" :: "r"(bar), "r"(ph) : "memory");
}
__device__ __forceinline__ void rk_tma2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void rk_wgmma(float d[4][8], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0;\n"
               : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]), "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]), "+f"(d[3][6]), "+f"(d[3][7])
               : "l"(da), "l"(db));
}

__global__ void __launch_bounds__(192, 1) rk_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX,
                                                     float* __restrict__ out, int M, int S, int ntt, int* __restrict__ zcnt) {
  constexpr int BM = 64, BN = 64, NJ = 4, QS = RK_QS;
  constexpr int W_BYTES = 2 * BM * 128, ST = W_BYTES + BN * 128;
  extern __shared__ __align__(1024) unsigned char rk_smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(rk_smem);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  const uint32_t fullb = sbase + QS * ST, emptyb = fullb + 8 * QS, zbar = emptyb + 8 * QS;
  const int rt = blockIdx.x & 3, tt = (blockIdx.x >> 2) % ntt, sp = (blockIdx.x >> 2) / ntt;
  const int kb0 = (sp * 128) / S, nk = ((sp + 1) * 128) / S - kb0;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < QS; ++i) { rk_mbar_init(fullb + 8 * i, 1); rk_mbar_init(emptyb + 8 * i, 1); }
    rk_mbar_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == 5) {   // helper: clear this CTA's slice of out, count it, wait for every slice, release the adds
    int target = 0;
    if (lane == 0) {
      int v;
      asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
      target = (v / (int)gridDim.x + 1) * (int)gridDim.x;
    }
    const int n4 = M * 64;   // float4s in out
    const int per = (n4 + (int)gridDim.x - 1) / (int)gridDim.x;
    const int z0 = blockIdx.x * per, z1 = min(n4, z0 + per);
    for (int i = z0 + lane; i < z1; i += 32) reinterpret_cast<float4*>(out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncwarp();
    if (lane == 0) {
      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(zcnt) : "memory");
      unsigned long long t0, t1;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
      for (;;) {
        int v;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
        if (v - target >= 0) break;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        if (t1 - t0 > 2000000000ull) __trap();   // 2 s: a clear that never lands is a bug, never a slow node
        __nanosleep(128);
      }
      rk_mbar_arrive(zbar);
    }
    return;
  }
  if (warp == 4) {   // producer
    if (lane == 0) {
      for (int i = 0; i < nk; ++i) {
        const int s = i % QS;
        if (i >= QS) rk_mbar_wait(emptyb + 8 * s, ((i / QS) - 1) & 1);
        const uint32_t fb = fullb + 8 * s, st = sbase + s * ST;
        rk_mbar_expect(fb, ST);
        const int kb = kb0 + i;
        rk_tma2d(st, &mapW, fb, kb * 64, rt * BM);
        rk_tma2d(st + BM * 128, &mapW, fb, 8192 + kb * 64, rt * BM);
        rk_tma2d(st + W_BYTES, &mapX, fb, kb * 64, tt * BN);
      }
    }
    return;
  }
  // consumer warpgroup
  float d[NJ][8];
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) d[j][e] = 0.f;
  for (int i = 0; i < nk; ++i) {
    const int s = i % QS;
    rk_mbar_wait(fullb + 8 * s, (i / QS) & 1);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    const uint32_t a = sbase + s * ST, b = a + W_BYTES;
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      rk_wgmma(d, rk_desc(a + 32 * k16), rk_desc(b + 32 * k16));
      rk_wgmma(d, rk_desc(a + BM * 128 + 32 * k16), rk_desc(b + 32 * k16));
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    if (i > 0 && tid == 0) rk_mbar_arrive(emptyb + 8 * ((i - 1) % QS));   // stage i-1's wgmmas are done
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+f"(d[j][e]) :: "memory");
  // partial tile -> shared memory [token][row] (the ring is idle: every stage was waited for), then 16 B adds
  constexpr int TP = 68;
  float* T = reinterpret_cast<float*>(rk_smem + (sbase - sraw));
  const int rl = (tid >> 5) * 16 + ((tid & 31) >> 2);
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int cl = j * 16 + h * 8 + (tid & 3) * 2;
      T[cl * TP + rl] = d[j][4 * h]; T[cl * TP + rl + 8] = d[j][4 * h + 2];
      T[(cl + 1) * TP + rl] = d[j][4 * h + 1]; T[(cl + 1) * TP + rl + 8] = d[j][4 * h + 3];
    }
  asm volatile("bar.sync 1, 128;" ::: "memory");
  rk_mbar_wait(zbar, 0);   // every CTA's slice of out is clear (acquired by the helper warp)
  for (int idx = tid; idx < BN * 16; idx += 128) {
    const int tk = idx >> 4, qd = idx & 15;
    const int c = tt * BN + tk;
    if (c < M) {
      const float4 v = *reinterpret_cast<const float4*>(T + tk * TP + qd * 4);
      asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(out + (size_t)c * 256 + rt * BM + qd * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
  }
}

'''
_cu_add("bfp", _BFP_SRC.replace("@GQX_PUSH_ASM@", _gqx_push_asm()), ['cgemv_kernel<2, 128, 4096>', 'cgemv_kernel<2, 512, 8192>', 'cgemv_kernel<2, 64, 1024>', 'gq_kernel<128, 1, 8, 2>', 'gq_kernel<64, 1, 10, 2>', 'gqx_kernel<128, 1, 8, 3, true>', 'rgemv_kernel<1, 1>', 'rk_kernel', 'sgemv_kernel<4, 512, 4096>', 'sk2_kernel<1, 16, 1, 1, 8, 1, 6, false, true, 4, 3, float, false>', 'sk2_kernel<1, 16, 1, 1, 8, 1, 6, false, true, 4, 3, float, true>', 'sk2_kernel<1, 16, 2, 2, 1, 4, 3, true, false, 2, 1, __nv_bfloat16, false>', 'sk2_kernel<1, 16, 2, 2, 1, 4, 3, true, false, 2, 1, __nv_bfloat16, true>', 'sk2_kernel<1, 16, 2, 2, 2, 2, 3, true, false, 1, 1, __nv_bfloat16, false>', 'sk2_kernel<1, 16, 2, 2, 2, 2, 3, true, false, 1, 1, __nv_bfloat16, true>', 'sk2_kernel<1, 16, 2, 2, 2, 4, 4, true, false, 1, 1, __nv_bfloat16, false>', 'sk2_kernel<1, 16, 2, 2, 2, 4, 4, true, false, 1, 1, __nv_bfloat16, true>', 'sk2_kernel<1, 16, 3, 1, 4, 2, 5, true, false, 2, 1, __nv_bfloat16, false>', 'sk2_kernel<1, 16, 3, 1, 4, 2, 5, true, false, 2, 1, __nv_bfloat16, true>', 'sk2_kernel<1, 8, 1, 1, 8, 1, 6, false, true, 4, 3, float, true>', 'sk2_kernel<1, 8, 1, 1, 8, 2, 4, true, false, 2, 1, __nv_bfloat16, true>', 'sk2_kernel<1, 8, 1, 2, 2, 4, 3, true, false, 1, 1, __nv_bfloat16, true>', 'sk2_kernel<1, 8, 3, 1, 4, 2, 5, true, false, 2, 1, __nv_bfloat16, true>', 'sk2_kernel<1, 8, 4, 1, 4, 1, 4, true, false, 2, 1, __nv_bfloat16, true>', 'sk2_kernel<2, 32, 1, 1, 8, 1, 4, false, true, 4, 3, float, false>', 'sk2_kernel<2, 32, 1, 1, 8, 1, 4, false, true, 4, 3, float, true>', 'sk2_kernel<2, 32, 2, 2, 2, 2, 3, true, false, 1, 1, __nv_bfloat16, false>', 'sk2_kernel<2, 32, 2, 2, 2, 2, 3, true, false, 1, 1, __nv_bfloat16, true>', 'sk2_kernel<2, 32, 2, 2, 2, 2, 5, true, false, 1, 1, __nv_bfloat16, false>', 'sk2_kernel<2, 32, 2, 2, 2, 2, 5, true, false, 1, 1, __nv_bfloat16, true>', 'sk2_kernel<2, 32, 3, 1, 4, 2, 4, true, false, 1, 1, __nv_bfloat16, false>', 'sk2_kernel<2, 32, 3, 1, 4, 2, 4, true, false, 1, 1, __nv_bfloat16, true>', 'sk2_kernel<2, 32, 4, 2, 2, 2, 3, true, false, 1, 1, __nv_bfloat16, false>', 'sk2_kernel<2, 32, 4, 2, 2, 2, 3, true, false, 1, 1, __nv_bfloat16, true>'],
        ['-std=c++20', '--expt-relaxed-constexpr', '-D__CUDA_NO_HALF_OPERATORS__', '-D__CUDA_NO_HALF_CONVERSIONS__', '-D__CUDA_NO_BFLOAT16_CONVERSIONS__', '-D__CUDA_NO_HALF2_OPERATORS__'])

# fork S (booth-algo, 2026-10-29): the gv kernel (our own code, not derived from the public kernel)
_GV_SRC = r'''// Fork S (booth-algo), 2026-10-29: m = 1 GEMV on an 11-bit lossless weight code (Lever B, step B-1); the kernel the
// 'gv' route ships (development variants and measurements: gv.cu, RESULTS.md section 9).
//
// out[n] = sum_k W[n][k] x[k] for K = 8192, two rows per CTA, 512 threads, thread t owning k = 16 t .. 16 t + 15.
// W (BF16) is stored as
//   L [N][K]      u8   low byte of every weight (exponent LSB + 7 mantissa bits); 0 for an exception
//   O [N][K/16]   u32  2-bit offset of the weight's high exponent bits from the window base bq: byte b, bits
//                      2q .. 2q+1 = weight 4q + b of the 16-weight group
//   S [N/2][K/16] u32  signs of a row pair: byte b, bit 4h + q = row 2a + h, weight 4q + b
//   E [N/2][p1]   u32  per CTA: entry 0 = the CTA's two original row indices (16 bits each); then its exceptions
//                      (r << 29 | k << 16 | bf16 bits); unused entries hold cval's bits at row 0, k 0
// An exception (high exponent bits outside [bq, bq + 3]) is stored as code 0 with low byte 0, so the main loop
// multiplies it as cval = 2^(2 bq - 127); its entry adds (w - cval) * x[k] to its row (unused entries add
// (cval - cval) * x[0] = 0). Rows are permuted at prepare so every CTA carries about the same number of exceptions.
#include <cuda_bf16.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ uint4 ld_stream128(const void* p) {
  uint4 v;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t ld_stream32(const void* p) {
  uint32_t v;
  asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t byte_perm(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
  return r;
}
__device__ __forceinline__ uint32_t word(const uint4& v, int q) { return q == 0 ? v.x : q == 1 ? v.y : q == 2 ? v.z : v.w; }

}  // namespace

extern "C" __global__ void __launch_bounds__(512) fs_gv11_k8192(
    const uint8_t* __restrict__ L, const uint32_t* __restrict__ O, const uint32_t* __restrict__ S,
    const uint32_t* __restrict__ E, const uint16_t* __restrict__ x, __nv_bfloat16* __restrict__ out,
    uint32_t base4, float cval, int p1) {
  constexpr int K = 8192, KG = K / 16, NTH = 512, NWARP = NTH / 32;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int cta = blockIdx.x;
  const uint32_t pad = __float_as_uint(cval) >> 16;
  __shared__ float red[2][NWARP];

  // 1) every load first: both rows' low bytes and offsets, the row pair's signs, x, this thread's exception entry
  //    (thread 0's entry 0 is the header, so it goes out with the first loads)
  uint4 lw[2];
  uint32_t ow[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const size_t row = (size_t)cta * 2 + r;
    lw[r] = ld_stream128(L + row * K + 16 * t);
    ow[r] = ld_stream32(O + row * KG + t);
  }
  const uint32_t sw = ld_stream32(S + (size_t)cta * KG + t);
  uint4 xw[2];
  xw[0] = __ldg(reinterpret_cast<const uint4*>(x + 16 * t));
  xw[1] = __ldg(reinterpret_cast<const uint4*>(x + 16 * t + 8));
  const uint32_t ew = t < p1 ? ld_stream32(E + (size_t)cta * p1 + t) : pad;

  // 2) the exception's x[k] (L1)
  const float xe = __uint_as_float((uint32_t)__ldg(reinterpret_cast<const unsigned short*>(x) + ((ew >> 16) & 0x1FFFu)) << 16);

  // 3) decode + FMA: per quad q of the 16-weight group, high bytes = (offset + bq) | sign, paired with the low bytes
  float xf[16];
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const uint32_t w = word(xw[h], e);
      xf[8 * h + 2 * e] = __uint_as_float(w << 16);
      xf[8 * h + 2 * e + 1] = __uint_as_float(w & 0xFFFF0000u);
    }
  float acc[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint32_t off4 = (ow[r] >> (2 * q)) & 0x03030303u;
      const uint32_t sg4 = (sw << (7 - 4 * r - q)) & 0x80808080u;
      const uint32_t hi4 = (off4 + base4) | sg4;
      const uint32_t lo4 = word(lw[r], q);
      const uint32_t p01 = byte_perm(lo4, hi4, 0x5140u), p23 = byte_perm(lo4, hi4, 0x7362u);
      const float* xq = xf + 4 * q;
      v = fmaf(__uint_as_float(p01 << 16), xq[0], v);
      v = fmaf(__uint_as_float(p01 & 0xFFFF0000u), xq[1], v);
      v = fmaf(__uint_as_float(p23 << 16), xq[2], v);
      v = fmaf(__uint_as_float(p23 & 0xFFFF0000u), xq[3], v);
    }
    acc[r] = v;
  }
  {   // the exception (thread 0 holds the header instead)
    const float c = (__uint_as_float(ew << 16) - cval) * xe;
    const int r = t == 0 ? -1 : (int)(ew >> 29);
    acc[0] += r == 0 ? c : 0.f;
    acc[1] += r == 1 ? c : 0.f;
  }

  // 4) reduce: warp shuffles, then one thread per row over the warps (fixed order); rows back to their places
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[r][warp] = v;
  }
  const uint32_t hdr = __shfl_sync(0xffffffffu, ew, 0);
  __syncthreads();
  if (t < 2) {
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < NWARP; ++w) v += red[t][w];
    out[(hdr >> (16 * t)) & 0xFFFFu] = __float2bfloat16_rn(v);
  }
}
'''
_cu_add("gv", _GV_SRC, ["fs_gv11_k8192"], ["-std=c++17"])
_MODULES = ("bfp", "gv")
