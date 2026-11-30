# Router kernels extracted from jsaurabh/open-kernel-challenge's published
# candidate45 (job bacd9b83d3604b53). Source SHA256:
# 9b7e7d0f6dd6c04738094a1690e8de2ed52279c7ee18954fb2f3501cdb88f80c
# Nathen Fernandes: MIT. Lee Penkman and vjeux: Apache-2.0.
# vjeux revision f35a41ee1c13e316dabbf772830d47b23b453393.
# Changes: extraction, shared compiler runtime and serving shape dispatch.
from pathlib import Path

def _read_source(name):
    return Path(__file__).with_name(name).read_text()

import ctypes as ct
from functools import lru_cache
import hashlib
import os
import torch
import triton as tr
import triton.language as tl
from torch.utils.cpp_extension import load_inline


def weight_version(weight):
    # Inference-mode tensors intentionally have no version counter. Static
    # inference weights still bind the cache by their pointer and shape.
    try:
        return weight._version
    except RuntimeError:
        return None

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



class _RouterLaunchAttr(ct.Structure):
    _fields_ = [("id", ct.c_int), ("pad", ct.c_int), ("value", ct.c_uint64 * 8)]


class _RouterLaunchConfig(ct.Structure):
    _fields_ = [
        ("gx", ct.c_uint),
        ("gy", ct.c_uint),
        ("gz", ct.c_uint),
        ("bx", ct.c_uint),
        ("by", ct.c_uint),
        ("bz", ct.c_uint),
        ("shared", ct.c_uint),
        ("stream", ct.c_void_p),
        ("attrs", ct.POINTER(_RouterLaunchAttr)),
        ("count", ct.c_uint),
    ]


ROUTER_SOURCE = (
    _read_source('muse_official_router_0.cu')
)


class RouterTailRuntime:

    def __init__(self, source):
        P = ct.c_void_p
        I = ct.c_int
        U = ct.c_uint
        Z = ct.c_size_t
        C = ct.c_char_p
        self.driver = ct.CDLL("libcuda.so.1")
        for name in ("libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12"):
            try:
                self.nvrtc = ct.CDLL(name)
                break
            except OSError:
                continue
        else:
            raise RuntimeError("CUDA runtime compiler is unavailable")
        signatures = {
            "nvrtcCreateProgram": [ct.POINTER(P), C, C, I, ct.POINTER(C), ct.POINTER(C)],
            "nvrtcAddNameExpression": [P, C],
            "nvrtcCompileProgram": [P, I, ct.POINTER(C)],
            "nvrtcGetProgramLogSize": [P, ct.POINTER(Z)],
            "nvrtcGetProgramLog": [P, P],
            "nvrtcGetLoweredName": [P, C, ct.POINTER(C)],
            "nvrtcGetCUBINSize": [P, ct.POINTER(Z)],
            "nvrtcGetCUBIN": [P, P],
            "nvrtcDestroyProgram": [ct.POINTER(P)],
        }
        for name, args in signatures.items():
            f = getattr(self.nvrtc, name)
            f.argtypes = args
            f.restype = I
        for name, args in {
            "cuModuleLoadData": [ct.POINTER(P), P],
            "cuModuleGetFunction": [ct.POINTER(P), P, C],
            "cuLaunchKernelEx": [ct.POINTER(_RouterLaunchConfig), P, ct.POINTER(P), P],
            "cuFuncSetAttribute": [P, I, I],
        }.items():
            f = getattr(self.driver, name)
            f.argtypes = args
            f.restype = I
        program = P()
        self._check(
            self.nvrtc.nvrtcCreateProgram(ct.byref(program), source.encode(), b'exact_bf16_codec.cu', 0, None, None)
        )
        # The dispatcher sends only M9..16 here, with S4/WK16. Other
        # batch sizes use their own kernels; do not compile unused variants.
        names = {(2, 4, 16): b"routertail_small_kernel<2,4,16>"}
        try:
            for name in names.values():
                self._check(self.nvrtc.nvrtcAddNameExpression(program, name))
            options = [
                b"--std=c++17",
                b"--gpu-architecture=sm_90a",
                b"--include-path=/usr/local/cuda/include",
                b"-DNDEBUG",
            ]
            opts = (C * len(options))(*options)
            status = self.nvrtc.nvrtcCompileProgram(program, len(options), opts)
            if status:
                size = Z()
                self._check(self.nvrtc.nvrtcGetProgramLogSize(program, ct.byref(size)))
                log = ct.create_string_buffer(size.value)
                self._check(self.nvrtc.nvrtcGetProgramLog(program, log))
                raise RuntimeError('CUDA codec compilation: ' + log.value.decode(errors='replace'))
            size = Z()
            self._check(self.nvrtc.nvrtcGetCUBINSize(program, ct.byref(size)))
            cubin = ct.create_string_buffer(size.value)
            self._check(self.nvrtc.nvrtcGetCUBIN(program, cubin))
            self.module = P()
            self._check(self.driver.cuModuleLoadData(ct.byref(self.module), cubin))
            self.functions = {}
            for key, expression in names.items():
                lowered = C()
                self._check(self.nvrtc.nvrtcGetLoweredName(program, expression, ct.byref(lowered)))
                f = P()
                self._check(self.driver.cuModuleGetFunction(ct.byref(f), self.module, lowered.value))
                self.functions[key] = f
                mt, s, wk = key
                self._check(self.driver.cuFuncSetAttribute(f, 8, (s // 4 + wk) * mt * 512 + 16))
                self._check(self.driver.cuFuncSetAttribute(f, 14, 1))
        finally:
            self.nvrtc.nvrtcDestroyProgram(ct.byref(program))

    @staticmethod
    def _check(status):
        if status:
            raise RuntimeError("CUDA codec status " + str(status))

    def run(self, x, packed, s, wk):
        m = x.shape[0]
        mt = (m + 7) // 8
        out = torch.empty((m, 256), device=x.device, dtype=torch.float32)
        args = [ct.c_void_p(v.data_ptr()) for v in (packed, x, out)] + [ct.c_int(m)]
        ptrs = (ct.c_void_p * len(args))(*[ct.cast(ct.byref(a), ct.c_void_p) for a in args])
        attr = _RouterLaunchAttr()
        attr.id = 4
        cluster = ct.cast(ct.byref(attr, 8), ct.POINTER(ct.c_uint))
        cluster[0], cluster[1], cluster[2] = (s, 1, 1)
        cfg = _RouterLaunchConfig(
            16 * s,
            1,
            1,
            wk * 32,
            1,
            1,
            (s // 4 + wk) * mt * 512 + 16,
            torch.cuda.current_stream(x.device).cuda_stream,
            ct.pointer(attr),
            1,
        )
        self._check(self.driver.cuLaunchKernelEx(ct.byref(cfg), self.functions[mt, s, wk], ptrs, None))
        return out



def _pack_router_weight(weight):
    hi = weight.to(torch.bfloat16)
    lo = (weight - hi.float()).to(torch.bfloat16)
    # [output tile, K tile, hi/lo, output row, K column].
    return torch.stack([part.view(4, 64, 128, 64).permute(0, 2, 1, 3) for part in (hi, lo)], dim=2).contiguous().view(-1, 64)


def rt__pack(w, s=16, wk=8):
    import torch

    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)

    def units(v):
        v = (
            v.view(16, 2, 8, 128, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(16, 128, 32, 4, 8)
        )
        return v.permute(0, 1, 3, 2, 4)

    data = torch.cat([units(hi), units(lo)], dim=2).contiguous()
    ku = 128 // s // wk
    return data.view(16, s, wk, ku, 8, 32, 8).permute(3, 1, 0, 2, 4, 5, 6).contiguous()


rw_SOURCES = {128: _read_source('muse_official_router_4.cu'), 256: _read_source('muse_official_router_5.cu')}


def rw__prepare(weights: dict, arms: tuple) -> dict:
    w = weights.get("router")
    if (
        w is None
        or tuple(w.shape) != (256, 8192)
        or w.dtype != torch.float32
        or (not w.is_cuda)
    ):
        return {"enabled": False}
    if torch.cuda.get_device_capability(w.device) != (9, 0):
        return {"enabled": False}
    packed = _pack_router_weight(w)
    state = {"enabled": True, "weight": w, "packed": packed, "arms": {}}
    for arm in arms:
        label = "rwdl_" + str(arm)
        source = rw_SOURCES[arm]
        cpp = (
            "#include <stdint.h>\n#include <pybind11/pybind11.h>\nint "
            + label
            + "_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);"
        )
        ext = load_inline(
            "routerwide_" + hashlib.sha256(source.encode()).hexdigest()[:14],
            cpp,
            cuda_sources=source,
            functions=[label + "_launch"],
            extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=-v'],
            no_implicit_headers=True,
            with_pytorch_error_handling=False,
            verbose=False,
        )
        state["arms"][arm] = (ext, getattr(ext, label + "_launch"))
        x = torch.zeros((arm, 8192), device=w.device, dtype=torch.bfloat16)
        rw_run_routerwide_candidate(x, state, arm)
    torch.cuda.synchronize(w.device)
    return state


def rw_run_routerwide_candidate(x: torch.Tensor, state: dict, arm: int) -> torch.Tensor:
    out = torch.empty((x.shape[0], 256), device=x.device, dtype=torch.float32)
    rc = state["arms"][arm][1](
        0,
        state["packed"].data_ptr(),
        x.data_ptr(),
        out.data_ptr(),
        x.shape[0],
        torch.cuda.current_stream(x.device).cuda_stream,
        0,
    )
    if rc:
        raise RuntimeError(f"routerwide launch failed: {rc}")
    return out


_RW42_SOURCE = (
    _read_source('muse_official_router_1.cu')
)


def _rw42_prepare(weight, packed=None):
    os.environ.setdefault("MAX_JOBS", "4")
    cpp = "#include <stdint.h>\n#include <pybind11/pybind11.h>\nint64_t rw32_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);"
    ext = load_inline(
        "bf16_rw32_" + hashlib.sha256(_RW42_SOURCE.encode()).hexdigest()[:16],
        cpp,
        cuda_sources=_RW42_SOURCE,
        functions=["rw32_launch"],
        no_implicit_headers=True,
        with_pytorch_error_handling=False,
        extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=-v'],
    )
    if packed is None:
        packed = _pack_router_weight(weight)
    return dict(ext=ext, packed=packed)


def _rw42_run(x, state, index, query=0):
    y = torch.empty((len(x), 256), device=x.device, dtype=torch.float32)
    rc = state["ext"].rw32_launch(
        index,
        state["packed"].data_ptr(),
        x.data_ptr(),
        y.data_ptr(),
        len(x),
        torch.cuda.current_stream(x.device).cuda_stream,
        query,
    )
    if query:
        if rc < 0:
            raise RuntimeError("resource query " + str(rc))
        return dict(registers=rc // 10000, local_bytes=rc % 10000)
    if rc:
        raise RuntimeError("launch " + str(rc))
    return y


_RG44_SOURCE = (
    _read_source('muse_official_router_2.cu')
)






_RG_BATCH_SOURCE = _RG44_SOURCE + (
    "\n// Reuse the accepted original-FP32 template for every stock FP32 decode batch.\nint64_t public_"
    "rgemv_batch(int64_t wp,int64_t xp,int64_t yp,int64_t stream,int m,int query){\n if(m<1 || m>8)ret"
    "urn -1;\n if(query){\n  cudaFuncAttributes a;\n  auto rc=m==1?cudaFuncGetAttributes(&a,rgemv_kernel"
    "<1,1>):cudaFuncGetAttributes(&a,rgemv_kernel<1,8>);\n  if(rc)return -(1000+rc);\n  return (int64_t"
    ")a.numRegs*1000000+a.localSizeBytes;\n }\n if(m==1)rgemv_kernel<1,1><<<256,256,0,(cudaStream_t)str"
    "eam>>>((const float*)wp,(const __nv_bfloat16*)xp,(float*)yp,m,256);\n else rgemv_kernel<1,8><<<25"
    "6,256,0,(cudaStream_t)stream>>>((const float*)wp,(const __nv_bfloat16*)xp,(float*)yp,m,256);\n re"
    "turn cudaGetLastError();\n}\n"
)


def _batch_prepare(weight):
    cpp = "#include <stdint.h>\n#include <pybind11/pybind11.h>\nint64_t public_rgemv_batch(int64_t,int64_t,int64_t,int64_t,int,int);"
    ext = load_inline(
        "muse_router_fp32_"
        + hashlib.sha256(_RG_BATCH_SOURCE.encode()).hexdigest()[:16],
        cpp_sources=cpp,
        cuda_sources=_RG_BATCH_SOURCE,
        functions=["public_rgemv_batch"],
        no_implicit_headers=True,
        with_pytorch_error_handling=False,
        extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'],
    )
    return dict(ext=ext, weight=weight)


def _batch_run(x, state):
    out = torch.empty((x.shape[0], 256), device=x.device, dtype=torch.float32)
    rc = state["ext"].public_rgemv_batch(
        state["weight"].data_ptr(),
        x.data_ptr(),
        out.data_ptr(),
        torch.cuda.current_stream(x.device).cuda_stream,
        x.shape[0],
        0,
    )
    if rc:
        raise RuntimeError("FP32 router launch failed: " + str(rc))
    return out


@lru_cache(maxsize=None)
def _small_runtime(device_index):
    return RouterTailRuntime(ROUTER_SOURCE)


def prepare_router(weight):
    """Only weight-derived state. Called outside CUDA graph capture."""
    if (
        weight.shape != (256, 8192)
        or weight.dtype != torch.float32
        or not weight.is_cuda
        or not weight.is_contiguous()
        or torch.cuda.get_device_capability(weight.device) != (9, 0)
    ):
        return None
    large = rw__prepare({"router": weight}, (128, 256))
    packed = large["packed"]
    return {
        "weight": weight,
        "single": _batch_prepare(weight),
        "small_runtime": _small_runtime(weight.device.index),
        "small_weight": rt__pack(weight, 4, 16),
        "medium": _rw42_prepare(weight, packed),
        "large": large,
    }


def run_router(x, state):
    """Return None for a shape outside the accepted dispatch ranges."""
    if (
        state is None
        or x.ndim != 2
        or x.shape[1] != 8192
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or not x.is_contiguous()
        or x.data_ptr() % 16
        or x.device != state["weight"].device
    ):
        return None
    m = x.shape[0]
    if 1 <= m <= 8:
        return _batch_run(x, state["single"])
    if 9 <= m <= 16:
        return state["small_runtime"].run(x, state["small_weight"], 4, 16)
    if 17 <= m <= 32:
        return _rw42_run(x, state["medium"], 0)
    if 96 <= m <= 384:
        return rw_run_routerwide_candidate(x, state["large"], 128 if m <= 160 else 256)
    return None


# FP32-input extension of the same published GEMV. Only input loads change;
# the original FP32 weights, FMA accumulation and reduction order are retained.
_RG_FP32_INPUT_SOURCE = (
    _read_source('muse_official_router_3.cu')
)


# FP32 reduction adapted from the published decoder's _router_eight_tokens,
# source SHA b3b393a82018d7cab58d971968289b0cecd22e3403a43569740867e8ebffdc48.
# Each program shares one original FP32 weight row across up to eight inputs.
# Masking extends the published eight-token path to nearby small batches.
@tr.jit
def _router_f32_small(X, W, Y, M: tl.constexpr):
    row = tl.program_id(0)
    tokens = tl.arange(0, 8)
    columns = tl.arange(0, 1024)
    accum = tl.full((8, 1024), 0, tl.float32)
    for tile in range(8):
        k = tile * 1024 + columns
        x = tl.load(X + tokens[:, None] * 8192 + k[None, :], tokens[:, None] < M, 0).to(tl.float32)
        w = tl.load(W + row * 8192 + k)
        accum += x * w[None, :]
    tl.store(Y + tokens * 256 + row, tl.sum(accum, axis=1), tokens < M)


def prepare_router_fp32_input(weight):
    """Prepare only weight/compiler state, outside graph capture."""
    if (
        weight.shape != (256, 8192)
        or weight.dtype != torch.float32
        or not weight.is_cuda
        or not weight.is_contiguous()
        or weight.data_ptr() % 16
        or torch.cuda.get_device_capability(weight.device) != (9, 0)
    ):
        return None
    cpp = (
        "#include <stdint.h>\n#include <pybind11/pybind11.h>\n"
        "int64_t public_rgemv_fp32_input(int64_t,int64_t,int64_t,int64_t,int,int);"
    )
    ext = load_inline(
        "muse_router_fp32_input_"
        + hashlib.sha256(_RG_FP32_INPUT_SOURCE.encode()).hexdigest()[:16],
        cpp_sources=cpp,
        cuda_sources=_RG_FP32_INPUT_SOURCE,
        functions=["public_rgemv_fp32_input"],
        no_implicit_headers=True,
        with_pytorch_error_handling=False,
        extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'],
    )
    # Compile every supported mask before capture. Only weight/compiler state
    # survives preparation; the dummy inputs and outputs are discarded.
    dummy = torch.zeros((8, 8192), device=weight.device, dtype=torch.float32)
    scratch = torch.empty((8, 256), device=weight.device, dtype=torch.float32)
    for m in range(2, 9):
        _router_f32_small[(256,)](dummy, weight, scratch, m, num_warps=8)
    return dict(ext=ext, weight=weight, small_ready=True)


def run_router_fp32_input(x, state):
    """Use original FP32 inputs for small decode/verification batches."""
    if (
        state is None
        or x.ndim != 2
        or x.shape[1] != 8192
        or not 1 <= x.shape[0] <= 8
        or x.dtype != torch.float32
        or not x.is_cuda
        or not x.is_contiguous()
        or x.data_ptr() % 16
        or x.device != state["weight"].device
    ):
        return None
    out = torch.empty((x.shape[0], 256), device=x.device, dtype=torch.float32)
    if x.shape[0] >= 2 and state.get("small_ready", False):
        _router_f32_small[(256,)](x, state["weight"], out, x.shape[0], num_warps=8)
        return out
    rc = state["ext"].public_rgemv_fp32_input(
        state["weight"].data_ptr(),
        x.data_ptr(),
        out.data_ptr(),
        torch.cuda.current_stream(x.device).cuda_stream,
        x.shape[0],
        0,
    )
    if rc:
        raise RuntimeError("FP32-input router launch failed: " + str(rc))
    return out
