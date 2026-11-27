# okc: problem=muse_moe_w4a16
"""Fused NVFP4 MoE experts for H200 (sm_90a), booth-algo's routed-experts entry.

Routes by token count M: M = 1 d1m; 2 <= M <= 8 moe_bs1co (SC6); 9 <= M <= 32 mx; M >= 48 the WGS build of moe_fused
(moe_wgs6); everything else, and every M when the expert scales do not fit the 6-bit fields, moe3 (moe_main / moe_dec /
moe_gather). prepare() repacks the NVFP4 weights losslessly into the unit layouts the kernels stream and compiles every
kernel from the CUDA C++ text in this file (nvcc through torch.utils.cpp_extension, in parallel threads)."""
# Readable source only: each module below is plain CUDA text compiled at run time by the builder section (shared with
# booth-algo's decode-layer file); nothing precompiled, compressed or encoded is embedded or loaded. Each module is the
# same source and flags our earlier runs shipped as nvcc PTX; the built kernels are SASS-identical to what CUDA 13.0's
# ptxas made of that PTX.
#
# Credits and licences.
#   - moe3 (moe_main / moe_dec / moe_gather, m3x_fix.cu), moe_bs1co, the s4 dequant precode, the SC6 6-bit scale
#     fields, the unit packing and the host weight repacking are George Wu's (team GeorgeWu1204, quettaflop/muse-challenge
#     branch george/muse_moe_w4a16), with booth-algo edits listed below.
#   - Portions derive from vjeux/okc-2026 (muse_moe_w4a16.py, commit f35a41e, Copyright Christopher Chedeau), licensed
#     under the Apache License, Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0): the WGS kernel (moe_fused,
#     ported near-verbatim with our edits), the TINY skinny path that moe_bs1co ports (per-warp K split of a 16-row unit,
#     mma.sync with the weights as the A operand), and through them parts of mx and d1m. Each kernel's text carries its
#     own notice; changes from the original are described there and below.
#   - mx and d1m are booth-algo's own kernels (workers moe-rw / d1-moe), reusing the credited pieces above.
#
# Changes by booth-algo workers (each an edit of the sources named above):
#   - m3s-fix: moe3's expert output ybuf is FP32 instead of bf16, and SS_ATOMIC=2's per-pair sum of squares is a 2^24
#     fixed-point int64 instead of fp32 atomics (bitwise-reproducible launches); SGLang keeps that tensor in FP32.
#   - moe-port / debian-44 / hv-tiny: moe_bs1co's phase-B doneA poller on warp 2 and the CTA's last two phase-B
#     epilogues on warps 2 / 3 (PLE), the L2 evict_first policy on its weight-unit loads (OKC_L2HW).
#   - moe-rw: moe_bs1co's per-route sum-of-squares atomics as red.global.add.f32 (OKC_SSRED).
#   - wgs-x: for 4 <= M <= 8 a second moe_bs1co build with George's PLE off (-DOKC_WSBLK=0).
#   - WGS (mid-ncu, moe-port, wgs-x): split-unit finish by a relaxed exchange of the launch tag; W1e (the releaser warp
#     computes its stage range and issues the first x copies); FC (final-pass route rows kept in shared memory); RAB
#     (two-share phase-B units add their scaled partials, no exchange); TREL (one doneAs release per split unit).
#   - moe-rw: mx (9 <= M <= 32) and the d1m route at M = 1 (phase-A work pool, per-warp tagged hand-off slices; its
#     arithmetic is moe_bs1co's at M = 1, operation for operation).
import ctypes
import math
import os

import torch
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


_M3_SRC = r'''// Fused NVFP4 MoE experts for H200 (sm_90a), compiled with NVRTC.
//
// CHANGES (booth-algo headless worker m3s-fix, 2026-10-30), against George Wu's moe3x.cu @ 4fd28b3 (unchanged
// design, kernel and schedule; two precision edits and the host-side buffer sizes they need):
//   1. ybuf is FP32, not bf16. His epilogue rounded the expert output to bf16 before the post-expert RMSNorm and
//      the top-k combine; measured FP64 rel L2 at 22..32 tokens was 3.21e-03 against 2.54e-03 for the team base
//      (1.26x), and a torch emulation shows that rounding is the whole of the difference (inter bf16 + y fp32 =
//      2.52e-03, inter bf16 + y bf16 = 3.21e-03). SGLang keeps that tensor in FP32.
//   2. -DSS_ATOMIC=2's per-pair sum of squares is kept (the fast tail: one scalar per route for the split combine)
//      but accumulated as a fixed-point integer, so the sum is exact and order-independent instead of a
//      nondeterministic sequence of fp32 atomicAdds (M3X_SSFIX=0 restores his float atomics, for A/B only).
//
// moe_main: one persistent CTA per SM runs both expert GEMMs.
//   phase 0: h = x @ W13^T, inter = silu(gate) * up (bf16, rows in sorted pair order)
//   phase 1: y = inter @ W2^T * (1 + w) -> ybuf (fp32), per-tile partial sums of y^2 -> ssqp
// Work = (expert, 128-row tile, token block of <= 64 tokens) units of 64 K-chunks, split stream-K style: every CTA gets an
// equal share of weighted stages; units split across CTAs are summed by the last piece to finish
// (in piece order, so results are deterministic). Phase 1 of an expert starts once all of its phase 0
// tiles are done (per-expert counters), and its weights are prefetched before that.
// CTA = 2 consumer warpgroups (64 rows each; FP4 dequantized in registers -> mma.sync for blocks of <= 32
// tokens, wgmma with A from registers for 48 / 64; tokens as B from 128B-swizzled smem) + a weight TMA warp +
// an activation TMA warp + 2 epilogue warps.
// then combine: out[t] = sum_k g * y[p] * rsqrt(sum(ssqp[p]) / H + eps).

typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
typedef unsigned char u8;

#define DEV __device__ __forceinline__
#ifndef SLEEP_NS
#define SLEEP_NS 100
#endif

constexpr int HID = 4096;
constexpr int INTER = 4096;
constexpr int TOPK = 8;
constexpr int NWG = 2;                      // consumer warpgroups; CTA row tile = 64 * NWG
constexpr int TM = 64 * NWG;
constexpr int NCW = 4 * NWG;                // consumer warps
constexpr int NTHREADS = 32 * NCW + 128;    // + weight producer, activation producer, 2 epilogue warps
constexpr int NWARPS = NTHREADS / 32;
constexpr int CHUNK = 2304;                 // 64 rows x 64 K: 2048 B codes + 256 B scales
constexpr int KSTEP_BYTES = NWG * CHUNK;    // one 64-K step of a CTA tile
constexpr int KCHUNKS = 64;                 // K = 4096 = 64 chunks
// BIGBUILD: the large-M build of this file (sub_v3 compiles it twice): token blocks of up to 80 tokens (one more
// N class, wgmma n80, epilogue from registers), so experts of 65-80 tokens stream and dequantize their weights once
#ifdef BIGBUILD
#define TOKB_V 80
#define NCLS 7
#else
#define TOKB_V 64
#define NCLS 6
#endif
constexpr int TOKB = TOKB_V;                // tokens per unit at most
constexpr int MAX_E = 64;
constexpr int MAX_PAIRS = 4096;
constexpr int MAX_CT = 8;                   // tokens combined per CTA: M <= 8 G
constexpr int MAX_STAGES = 12;
constexpr int DONE0_WORDS = MAX_E + 3;
constexpr int SSQ_PARTS = HID / 64 * 4;     // per pair: 64-row tile x warp
// ---- design/mid/m3 variants (default off = moe3.cu)
#ifndef SS_ATOMIC
#define SS_ATOMIC 0  // 1: stream-K paths add each part into one fp32 per pair (A.ssqp[p], zeroed by its combining CTA after
                     // use) instead of storing SSQ_PARTS partials: the combine reads one scalar per route (reference-style)
                     // 2: same sums, double-buffered by launch generation like the reference (A.ssqp = [2][4096] fp32 +
                     // int gen at [8192]; each launch zeroes the other copy at entry, the last CTA bumps gen), and in
                     // direct mode with 4 M <= G the combine is split like the reference's final pass: CTA c combines
                     // columns [1024 (c % 4), +1024) of token c / 4 (16 KB of y per CTA instead of 64 KB)
#endif
// (m3s-fix) SS_ATOMIC=2's per-pair accumulator as a fixed-point integer instead of an fp32 float: the sum is then
// exact and independent of the arrival order, so repeated launches are bitwise identical, and it rounds once per
// part (2^-24) instead of once per add. The parts are all positive and 256 per pair, so the total stays far inside
// int64 for any plausible input (2^24 * 4096 * y_rms^2 < 2^63 up to y_rms ~ 3.6e5). 0 = his fp32 atomics (A/B only).
#ifndef M3X_SSFIX
#define M3X_SSFIX 1
#endif
#define M3X_SSSCALE 16777216.f               // 2^24
#define M3X_SSSINV 5.9604644775390625e-08f   // 2^-24
#if M3X_SSFIX
#define M3X_SSGEN 16384                      // float index of the generation word: [2][4096] int64 = 8192 floats each
#else
#define M3X_SSGEN 8192
#endif
constexpr int WS_FLOATS = 64 * TOKB;        // one warpgroup's partial accumulator
// decode mode (small M): units are 32-row slabs x all of K from a second, slab-major copy of the weights; the
// 8 consumer warps split a unit into 2 row groups x 4 K groups and the epilogue sums the K groups, so no unit is
// split across CTAs (no stream-K fixups). Each expert's token rows stay resident in smem (all of K).
constexpr int DSLAB = 32;                   // rows per decode unit
constexpr int DCH = 1152;                   // 32 rows x 64 K: 2 x 512 B codes + 2 x 64 B scales
constexpr int DSTAGE_CH = 16;               // K-chunks per decode stage (4 per K group)
constexpr int DSTAGE = DSTAGE_CH * DCH;     // 18432 B
constexpr int DSTAGES = KCHUNKS / DSTAGE_CH;  // stages per unit
constexpr int DTOK = HID * 2;               // bytes of one resident token row
DEV constexpr int dunits(int ph) { return ph == 0 ? 2 * INTER / DSLAB : HID / DSLAB; }

// ---------------------------------------------------------------- PTX helpers
#if defined(DBG_TIME) || defined(DBG_LITE)
__device__ unsigned long long g_dbg[1024][24];
__device__ unsigned long long g_ep[1024][2][8];  // DBG_LITE: last seg-0 piece per (CTA, wg) in the epilogue warp
DEV unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
#define TSTAMP(k) if (threadIdx.x == 0) g_dbg[blockIdx.x][k] = gtime();
#else
#define TSTAMP(k)
#endif
#if defined(DBG_Y) || defined(DBG_Z)  // (opt/bs32) extra stamps: [cta][16], written by consumer thread 0 / 128 and the epilogue warps
__device__ unsigned long long g_y[1024][16];
DEV unsigned long long gtimey() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
#endif
#ifdef DBG_Y
__shared__ long long s_yep[2][2];   // epilogue warp per wg: [0] busy cycles, [1] fixup flag-wait cycles
#endif
#ifdef DBG_X  // (bs32 study) sparse globaltimer stamps, [cta][16]
__device__ unsigned long long g_x[1024][24];
DEV unsigned long long gtimex() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
#define XST(k) g_x[blockIdx.x][k] = gtimex();
#define XST0(k) if (threadIdx.x == 0) g_x[blockIdx.x][k] = gtimex();
#else
#define XST(k)
#define XST0(k)
#endif
DEV u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
// epilogue slot accesses by shared-space address (the slot pointer lives in smem, so plain derefs compile to
// generic LD.E / ST.E)
DEV float4 lds128f(u32 a) { float4 v; asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a)); return v; }
DEV void sts128f(u32 a, float4 v) { asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory"); }
DEV float ldsf(u32 a) { float v; asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(a)); return v; }
// bf16 hand-off: the accumulators cross the epilogue slot (and the stream-K partial buffer) as bf16 pairs, halving
// the smem/global bytes per piece; partials are summed in fp32 and re-rounded (within the checked tolerance)
DEV u32 pack_bf16x2(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
DEV float ldsbf(u32 a) { u16 v; asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a)); return __uint_as_float((u32)v << 16); }
DEV void sts64u(u32 a, u32 x, u32 y) { asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(a), "r"(x), "r"(y) : "memory"); }
DEV uint4 lds128u(u32 a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV void sts128u(u32 a, uint4 v) { asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory"); }
DEV u32 add_bf16x2(u32 a, u32 b) {
  const float lo = __uint_as_float(a << 16) + __uint_as_float(b << 16), hi = __uint_as_float(a & 0xFFFF0000u) + __uint_as_float(b & 0xFFFF0000u);
  return pack_bf16x2(lo, hi);
}
#if SS_ATOMIC >= 2
// (m3s-fix) the per-pair sum of squares: SSFIX keeps it as a 2^24-scaled integer per pair, so repeated launches
// add the same parts to the same total in any order and the result is bitwise identical every time.
DEV void ssq_add(float* ssb, int p, float ss) {
#if M3X_SSFIX
  atomicAdd((unsigned long long*)((char*)ssb) + p, (unsigned long long)__float2ll_rn(ss * M3X_SSSCALE));
#else
  atomicAdd(ssb + p, ss);
#endif
}
DEV float ssq_get(const float* ssb, int p) {
#if M3X_SSFIX
  return (float)__ldcg((const unsigned long long*)((const char*)ssb) + p) * M3X_SSSINV;
#else
  return __ldcg(ssb + p);
#endif
}
#endif
DEV void mbar_init(u64* b, u32 cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(cnt)); }
DEV void mbar_expect_tx(u64* b, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
DEV void mbar_arrive(u64* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory"); }
DEV void mbar_wait(u64* b, u32 phase) {
  asm volatile("{\n .reg .pred p;\n W%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W%=;\n}"
               :: "r"(smem_u32(b)), "r"(phase) : "memory");
}
// Polling wait for the helper warps (producers, epilogue): sleeps between polls so the spinning does not take
// issue slots from the consumer warps.
DEV void mbar_wait_sleep(u64* b, u32 phase) {
  u32 ok;
  for (;;) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
                 : "=r"(ok) : "r"(smem_u32(b)), "r"(phase) : "memory");
    if (ok) break;
#ifndef NO_SLEEP
    __nanosleep(SLEEP_NS);
#endif
  }
}

DEV u64 policy_evict_first() {
  u64 p;
#ifdef EVICT_NORMAL
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
#else
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
#endif
  return p;
}
DEV void tma_1d(u32 dst, const void* src, u32 bytes, u64* bar, u64 policy) {
#ifdef NO_L2_HINT
  // no L2 cache hint: hinted bulk copies stream measurably slower on H200 (4.12 vs 4.31 TB/s at 680 MB)
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
  (void)policy;
  return;
#endif
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(policy) : "memory");
}
DEV void tma_3d(u32 dst, const void* tmap, int c0, int c1, int c2, u64* bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(dst), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(smem_u32(bar)) : "memory");
}
DEV void fence_proxy_async() { asm volatile("fence.proxy.async;" ::: "memory"); }
DEV void cp_async16(u32 dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory"); }
// arrives on b once all of this thread's earlier cp.async copies have landed (counted in b's arrival count)
DEV void cp_async_arrive(u64* b) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(smem_u32(b)) : "memory"); }
DEV void grid_dep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void grid_dep_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
DEV u32 ld_acquire(const u32* p) {
  u32 v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEV u32 atom_add_acq_rel(u32* p, u32 v) {
  u32 r;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(r) : "l"(p), "r"(v) : "memory");
  return r;
}
// counter += 1 after everything this thread (and, via a preceding bar/syncwarp, its group) wrote
DEV void signal_add(u32* p) {
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
  asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(p) : "memory");
}
// barrier ids are immediates: with a register id ptxas reserves all 16 hardware barriers, which keeps a
// moe_gather CTA from sharing the SM
template <int ID, int N> DEV void named_bar() { asm volatile("bar.sync %0, %1;" :: "n"(ID), "n"(N) : "memory"); }
DEV uint4 lds128(u32 a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
DEV uint2 lds64(u32 a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
  return v;
}

DEV void ldsm_x4(u32 a, u32& r0, u32& r1, u32& r2, u32& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
// d (row g / g+8, cols 2t, 2t+1) += A (16 x 16, row-major fragment) * B (16 x 8, col-major fragment)
DEV void mma16816(float* d, const u32* a, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }

// K-major B, 128B swizzle, 8-row groups 1024 B apart.
DEV u64 make_desc(u32 saddr) {
  return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}

// wgmma m64nNk16 bf16, A from registers. acc: N/2 floats per thread.
template <int N> struct Wgmma;
template <> struct Wgmma<8> {
  DEV static void run(float* d, const u32* a, u64 desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};
template <> struct Wgmma<16> {
  DEV static void run(float* d, const u32* a, u64 desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};
template <> struct Wgmma<32> {
  DEV static void run(float* d, const u32* a, u64 desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                   "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};
template <> struct Wgmma<48> {
  DEV static void run(float* d, const u32* a, u64 desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};
template <> struct Wgmma<64> {
  DEV static void run(float* d, const u32* a, u64 desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                   "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                   "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                   "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};
template <> struct Wgmma<80> {
  DEV static void run(float* d, const u32* a, u64 desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, {%40,%41,%42,%43}, %44, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};
template <> struct Wgmma<128> {
  DEV static void run(float* d, const u32* a, u64 desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
                 "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
                 "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                   "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                   "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                   "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
                   "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
                   "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
                   "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
                   "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};

template <int NA> DEV void keep_alive(const u32* a) {
#pragma unroll
  for (int i = 0; i < NA; i++) asm volatile("" :: "r"(a[i]));
}
template <int NA> DEV void fence_acc(float* d) {
#pragma unroll
  for (int i = 0; i < NA; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}

// ---------------------------------------------------------------- dequant
// One word per thread per k16 step holds the thread's 8 E2M1 codes. Each 16-bit half of the four bf16x2 A
// registers a0..a3 gets (sign, e1, e0, m) at bits 15, 8, 7, 6 (mask M), read as bf16 = value * 2^-126. The
// word is GF(2)-precoded on the host so that a_o = M & L_o(q) with L_0 = q, L_1 = q ^ q << 6,
// L_2 = q << 1 ^ q << 3, L_3 = q << 2 ^ q >> 4: one LOP3 each, the left shifts can go to the FMA pipe.
// s2 = scale bytes (custom e5m3) of rows g and g+8 as [b_lo, 0, b_hi, 0]; s * 2^116 as bf16 is
// (b << 4) + 0x7480, so products are value * s * 2^-10.
DEV u32 bmul2(u32 a, u32 b) {
  u32 r;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
// m16 = 16 in a register the compiler cannot constant-fold (derived from blockDim), so the scale bias is
// one IMAD (FMA pipe) instead of a shift and an add on the ALU pipe, which the dequant saturates.
DEV void dequant_word(u32 q, u32 s2, u32 m16, u32* a) {
  u32 sc;
  asm("mad.lo.u32 %0, %1, %2, 0x74807480;" : "=r"(sc) : "r"(s2), "r"(m16));  // [s_lo, s_hi] bf16
  u32 slo, shi;
  asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n mov.b32 %0, {l, l};\n mov.b32 %1, {h, h};}" : "=r"(slo), "=r"(shi) : "r"(sc));
  // "s4" precode (design/dequant.md): 2 rotates (INT pipe) + 2 shifts as IMAD.SHL (FMA pipe) + 4 LOP3
  u32 r2, r6;
  asm("shf.r.wrap.b32 %0, %1, %1, 2;" : "=r"(r2) : "r"(q));
  asm("shf.r.wrap.b32 %0, %1, %1, 6;" : "=r"(r6) : "r"(q));
  const u32 M = 0x81C081C0u;
  const u32 c0 = r2 & M;
  const u32 c1 = r6 & M;
  const u32 c2 = (q << 4) & M;
  const u32 c3 = (q ^ (q << 8)) & M;
  a[0] = bmul2(c0, slo);
  a[1] = bmul2(c1, shi);
  a[2] = bmul2(c2, slo);
  a[3] = bmul2(c3, shi);
}

DEV float silu(float x) { return x / (1.f + __expf(-x)); }
DEV u16 f2bf(float f) {
  u16 r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f));
  return r;
}

// ---------------------------------------------------------------- routing
struct Routing {
  int nact;                 // active local experts
  int nmax_pad;             // max tokens per unit (padded to a wgmma N)
  int nmax;                 // max tokens per unit
  int act[MAX_E];           // active expert local ids, ascending
  int off[MAX_E + 1];       // pair offset of each local expert (sorted pairs)
  int cnt[MAX_E];
  short cpos[MAX_CT][TOPK]; // sorted pair (or -1) of each slot of the tokens this CTA combines (t = cta + G k)
  float ctw[MAX_CT][TOPK];  // and its top-k weight; both from moe_gather's pos, or from rank_pairs (direct mode)
  u16 tok[MAX_PAIRS];       // direct mode: token of each sorted pair (phase-0 token rows are copied straight from x)
  int wc[NWARPS - 1][MAX_E];  // rank_pairs: pairs per (ranking warp, local expert), then each warp's rank base
};

// every token block of an expert dequantizes its weights again, so blocks are large (TOKB = 64) and padded finely
#ifdef BIGBUILD
DEV int pad_n(int n) { return n <= 8 ? 8 : n <= 16 ? 16 : n <= 24 ? 24 : n <= 32 ? 32 : n <= 48 ? 48 : n <= 64 ? 64 : 80; }
#else
DEV int pad_n(int n) { return n <= 8 ? 8 : n <= 16 ? 16 : n <= 24 ? 24 : n <= 32 ? 32 : n <= 48 ? 48 : 64; }
#endif

// Pairs routed to each local expert (counts are order-independent, so shared-memory atomics will do), their
// offsets in the expert-sorted pair order and the active experts. The order of the pairs within an expert is
// moe_gather's business: it publishes it as pos (flat index -> sorted pair).
DEV void compute_routing(Routing& R, const int* __restrict__ ids, int M, int ls, int lc, int4 v0 = make_int4(0, 0, 0, 0), bool pre = false) {
  const int tid = threadIdx.x, lane = tid % 32, NF = M * TOPK;
  for (int i = tid; i < MAX_E; i += NTHREADS) R.cnt[i] = 0;
  for (int i = tid; i < MAX_CT * TOPK; i += NTHREADS) { R.cpos[i / TOPK][i % TOPK] = -1; R.ctw[i / TOPK][i % TOPK] = 0.f; }
  __syncthreads();
  for (int f4 = tid; f4 < NF / 4; f4 += NTHREADS) {
    const int4 v = pre && f4 == tid ? v0 : ((const int4*)ids)[f4];
    const int ev[4] = {v.x - ls, v.y - ls, v.z - ls, v.w - ls};
#pragma unroll
    for (int k = 0; k < 4; k++)
      if (ev[k] >= 0 && ev[k] < lc) atomicAdd(&R.cnt[ev[k]], 1);
  }
  __syncthreads();
  if (tid < 32) {
    int base = 0, na = 0, nm = 0;
    for (int e0 = 0; e0 < lc; e0 += 32) {
      const int e = e0 + lane, c = e < lc ? R.cnt[e] : 0;
      int incl = c;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, incl, d);
        if (lane >= d) incl += v;
      }
      if (e < lc) R.off[e] = base + incl - c;
      const u32 act = __ballot_sync(0xffffffffu, c > 0);
      if (c > 0) R.act[na + __popc(act & ((1u << lane) - 1))] = e;
      na += __popc(act);
      nm = max(nm, c);
      base += __shfl_sync(0xffffffffu, incl, 31);
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) nm = max(nm, __shfl_xor_sync(0xffffffffu, nm, d));
    if (lane == 0) { R.off[lc] = base; R.nact = na; R.nmax = min(nm, TOKB); R.nmax_pad = pad_n(R.nmax); }
  }
  __syncthreads();
}

// ---------------------------------------------------------------- schedule
// Units of a phase, in order: (active expert i, row tile j, token block b), each KCHUNKS/kch stages.
// A stage of a unit with n tokens costs (64 + pad_n(n)) / 8. CTA c owns the stages whose start cost t
// has floor(t * G / W) == c.
DEV constexpr int tiles(int ph) { return ph == 0 ? 2 * INTER / TM : HID / TM; }

// relative per-stage time by padded N, fitted so that CTAs with mixed N finish together (bs128 / bs256)
#if M3X_CV == 1
#define COST_V 12, 16, 20, 24, 25, 31
#elif M3X_CV == 2
#define COST_V 12, 17, 22, 26, 27, 31
#elif M3X_CV == 3
#define COST_V 12, 17, 23, 29, 30, 31
#elif M3X_CV == 4
#define COST_V 12, 18, 25, 32, 33, 34
#elif M3X_CV == 5
#define COST_V 12, 15, 20, 26, 27, 31
#endif
#ifndef COST_V
#define COST_V 12, 15, 18, 20, 25, 31  // 24, 48, 64 interpolated
#endif
DEV u32 stage_cost(int n) {
  constexpr u32 C[6] = {COST_V};  // N = 8, 16, 24, 32, 48, 64
  const int p = pad_n(n);
#ifdef BIGBUILD
#ifndef COST80
#define COST80 37
#endif
  if (p == 80) return COST80;
#endif
  return p == 8 ? C[0] : p == 16 ? C[1] : p == 24 ? C[2] : p == 32 ? C[3] : p == 48 ? C[4] : C[5];
}

// Work is done in 4 segments: phase 0 of expert group A, phase 0 of group B, phase 1 of A, phase 1 of B (A =
// the first experts holding about half of the phase-0 cost). Each segment is split stream-K style over all
// CTAs, so group A's phase 0 is complete long before any CTA needs it for phase 1, and group B's phase 1
// comes a further half of phase 1 later: no CTA waits at the phase change.
constexpr int NSEG = 4;
DEV int seg_ph(int seg) { return seg >> 1; }

constexpr int MAX_PIECES = 128;  // per CTA: units in its segment ranges + 1 per segment
struct Piece {
  unsigned char i, b, s0, s1;   // active expert, token block, stage range [s0, s1)
  unsigned short j;             // row tile
  unsigned char seg, pad;
};
struct Sched {
  int S;                        // stages per unit
  int np;                       // pieces
  Piece pc[MAX_PIECES];         // this CTA's pieces in execution order, decoded once
  u32 W[2];                     // total cost per phase
  int igrp;                     // first active expert of group B
  u32 base[NSEG], Wseg[NSEG];   // cost range of each segment within its phase
  int nb[MAX_E];                // token blocks of active expert i
  u32 gc[MAX_E];                // cost of one row tile's units (all blocks, all stages)
  u32 cpre[2][MAX_E + 1];       // cost before active expert i
  int upre[2][MAX_E + 1];       // units before active expert i
  int first[NSEG], last[NSEG];  // this CTA's global stage range [first, last) per segment
};

// exact a / b for a, b < 2^24 (fp32 reciprocal estimate, one correction step)
DEV u32 udiv24(u32 a, u32 b) {
  u32 q = __float2uint_rz(__fdividef((float)a, (float)b));
  if (q * b > a) q--;
  else if ((q + 1) * b <= a) q++;
  return q;
}
template <int N> DEV int sel(const int (&v)[N], int k) {
  int r = v[0];
#pragma unroll
  for (int q = 1; q < N; q++) r = k == q ? v[q] : r;
  return r;
}

DEV int blk_n(const Routing& R, int i, int b) { return min(TOKB, R.cnt[R.act[i]] - b * TOKB); }

DEV void unit_decode(const Routing& R, const Sched& SC, int ph, int u, int& i, int& j, int& b);

#if defined(OPT_FRONT) && OPT_FRONT >= 3
struct MainArgs;
struct Geo;
struct Front3 { bool on; const MainArgs* A; char* ring; u64* full; const Geo* G; };
DEV int issue_first_pc(const MainArgs& A, const Routing& R, const Piece& pc, char* ring, u64* full, const Geo& G);
DEV void compute_sched(const Routing& R, Sched& SC, int kch, int cta, int G, Front3 front3 = Front3{false, nullptr, nullptr, nullptr, nullptr}) {
#else
DEV void compute_sched(const Routing& R, Sched& SC, int kch, int cta, int G) {
#endif
  if (threadIdx.x >= 32) return;
  const int lane = threadIdx.x;
#if defined(DBG_TIME) || defined(DBG_LITE)
  long long ck0 = clock64();
#endif
  const int S = KCHUNKS / kch, lgS = kch == 4 ? 4 : 5, na = R.nact;
  const u32 cfull = stage_cost(TOKB);
  // one scan gives both phases: cpre[ph][i] = tiles(ph) gpre[i], upre[ph][i] = tiles(ph) bpre[i]; g and the
  // block count are packed as (g << 8) | nb (sums stay below 2^31)
  u32 incl[2], own[2];
  u32 carry = 0;
#pragma unroll
  for (int h = 0; h < 2; h++) {
#ifdef OPT_SCHED
    // (opt/bs32) at most 32 active experts (every M <= 32 call with 32 local experts): the second half is empty
    if (h == 1 && na <= 32) { own[1] = 0; incl[1] = carry; continue; }
#endif
    const int i = h * 32 + lane;
    u32 v = 0;
    if (i < na) {
      const int c = R.cnt[R.act[i]], nb = (c + TOKB - 1) / TOKB;
      const u32 g = (u32)S * ((u32)(nb - 1) * cfull + stage_cost(c - (nb - 1) * TOKB));
      SC.nb[i] = nb; SC.gc[i] = g;
      v = (g << 8) | (u32)nb;
    }
    u32 x = v;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const u32 y = __shfl_up_sync(0xffffffffu, x, d);
      if (lane >= d) x += y;
    }
    own[h] = v;
    incl[h] = x + carry;
    carry = __shfl_sync(0xffffffffu, incl[h], 31);
  }
  const u32 tot = carry, gtot = tot >> 8;
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int i = h * 32 + lane;
    const u32 ex = incl[h] - own[h];
    if (i < na)
#pragma unroll
      for (int ph = 0; ph < 2; ph++) { SC.cpre[ph][i] = (u32)tiles(ph) * (ex >> 8); SC.upre[ph][i] = tiles(ph) * (int)(ex & 0xFF); }
  }
  if (lane == 0)  // entry na holds the totals
#pragma unroll
    for (int ph = 0; ph < 2; ph++) { SC.cpre[ph][na] = (u32)tiles(ph) * gtot; SC.upre[ph][na] = tiles(ph) * (int)(tot & 0xFF); }
  // group B starts at the first expert i >= 1 whose cost prefix reaches half of the total
  int ig = na;
#pragma unroll
  for (int h = 1; h >= 0; h--) {
    const int i = h * 32 + lane;
    const u32 m = __ballot_sync(0xffffffffu, i >= 1 && i < na && 2 * ((incl[h] - own[h]) >> 8) >= gtot);
    if (m) ig = h * 32 + __ffs(m) - 1;
  }
  if (na == 0) ig = 0;
  const u32 gig = __shfl_sync(0xffffffffu, (ig >= 32 ? incl[1] - own[1] : incl[0] - own[0]) >> 8, ig & 31);
  const u32 gpi = ig < na ? gig : gtot;  // cost prefix (per tile) at the group boundary
  if (lane == 0) {
    SC.S = S;
    SC.igrp = ig;
#pragma unroll
    for (int ph = 0; ph < 2; ph++) SC.W[ph] = (u32)tiles(ph) * gtot;
  }
#if defined(DBG_TIME) || defined(DBG_LITE)
  long long ck1 = clock64();
#endif
  // this CTA's stage range of each segment: lane 2 seg + e (e = 0: start, 1: end) locates ceil(c W / G)
  int f_or_l = 0;
  if (lane < 2 * NSEG) {
    const int seg = lane >> 1, ph = seg_ph(seg), c = cta + (lane & 1), T = tiles(ph);
    const u32 lo = (seg & 1) ? gpi : 0, hi = (seg & 1) ? gtot : gpi;
    const u32 base = (u32)T * lo, W = (u32)T * (hi - lo);
    const u32 X = base + ((u32)c * W + (u32)G - 1) / (u32)G;
    if (lane == 2 * seg) { SC.base[seg] = base; SC.Wseg[seg] = W; }
    if (X >= (u32)T * gtot || na == 0) {
      f_or_l = SC.upre[ph][na] * S;
    } else {
      int l2 = 0, h2 = na - 1;  // last i with cpre[ph][i] <= X
      while (l2 < h2) {
        const int mid = (l2 + h2 + 1) >> 1;
        if (SC.cpre[ph][mid] <= X) l2 = mid; else h2 = mid - 1;
      }
      const int i = l2, nb = SC.nb[i];
      const u32 xr = X - SC.cpre[ph][i], g = SC.gc[i], j = udiv24(xr, g);
      u32 r = xr - j * g;
      const u32 fb = (u32)S * cfull;
      const int b = nb == 1 ? 0 : min((int)udiv24(r, fb), nb - 1);
      r -= (u32)b * fb;
      const u32 cs = b == nb - 1 ? (g - (u32)(nb - 1) * fb) >> lgS : cfull;
      const int s = (int)udiv24(r + cs - 1, cs);  // may equal S: first stage of the next unit
      f_or_l = (SC.upre[ph][i] + (int)j * nb + b) * S + s;
    }
  }
  int first[NSEG], last[NSEG];
#pragma unroll
  for (int seg = 0; seg < NSEG; seg++) {
    first[seg] = __shfl_sync(0xffffffffu, f_or_l, 2 * seg);
    last[seg] = __shfl_sync(0xffffffffu, f_or_l, 2 * seg + 1);
  }
  if (lane < NSEG) { SC.first[lane] = first[lane]; SC.last[lane] = last[lane]; }
#if defined(OPT_FRONT) && OPT_FRONT >= 3
  int npre3 = 0;
  if (front3.on) asm volatile("bar.sync 4, %0;" :: "n"(NTHREADS) : "memory");  // R.tok of the other warps
  if (front3.on && last[0] > first[0]) {
    // piece 0 = the start of this CTA's segment-0 range (as the decode below makes it)
    const int u = first[0] >> lgS;
    int i0, j0, b0;
    unit_decode(R, SC, 0, u, i0, j0, b0);
    Piece p0;
    p0.i = (unsigned char)i0; p0.b = (unsigned char)b0; p0.j = (unsigned short)j0; p0.seg = 0;
    p0.s0 = (unsigned char)(first[0] - u * S); p0.s1 = (unsigned char)min(S, last[0] - u * S); p0.pad = 0;
    npre3 = issue_first_pc(*front3.A, R, p0, front3.ring, front3.full, *front3.G);
  }
#endif
#if defined(DBG_TIME) || defined(DBG_LITE)
  long long ck2 = clock64();
#endif
  // pieces of all segments decoded in one pass, one per lane
  int start[NSEG], np = 0;
#pragma unroll
  for (int seg = 0; seg < NSEG; seg++) {
    const int f = first[seg], l = last[seg];
    start[seg] = np;
    np += l > f ? ((l - 1) >> lgS) - (f >> lgS) + 1 : 0;
  }
  for (int k = lane; k < np; k += 32) {
    int seg = 0;
#pragma unroll
    for (int q = 1; q < NSEG; q++) seg += k >= start[q];
    const int ph = seg_ph(seg), f = sel(first, seg), l = sel(last, seg), kk = k - sel(start, seg);
    const int u = (f >> lgS) + kk;
    int i, j, b;
    unit_decode(R, SC, ph, u, i, j, b);
    Piece p;
    p.i = (unsigned char)i; p.b = (unsigned char)b; p.j = (unsigned short)j; p.seg = (unsigned char)seg;
    p.s0 = (unsigned char)(kk == 0 ? f - u * S : 0);
    p.s1 = (unsigned char)min(S, l - u * S);
#ifdef OPT_PC
    p.pad = (unsigned char)pad_n(blk_n(R, i, b));  // (opt/bs32) the piece's N class: no dependent smem chain at the loop top
#else
    p.pad = 0;
#endif
    SC.pc[k] = p;
  }
  if (lane == 0) SC.np = np;
#if defined(OPT_FRONT) && OPT_FRONT >= 3
  __syncwarp();
  if (lane == 0 && np > 0) SC.pc[0].pad = (unsigned char)npre3;
#endif
  if (lane == 0) { XST(2) }
#if defined(DBG_TIME) || defined(DBG_LITE)
  if (lane == 0) g_dbg[blockIdx.x][21] = ((ck1 - ck0) << 40) | ((ck2 - ck1) << 20) | (clock64() - ck2);
#endif
}

DEV void unit_decode(const Routing& R, const Sched& SC, int ph, int u, int& i, int& j, int& b) {
  int lo = 0, hi = R.nact - 1;  // last i with upre[ph][i] <= u
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (SC.upre[ph][mid] <= u) lo = mid; else hi = mid - 1;
  }
  i = lo;
  const int r = u - SC.upre[ph][i], nb = SC.nb[i];
  j = nb == 1 ? r : (int)udiv24((u32)r, (u32)nb);
  b = r - j * nb;
}

// cost at the start of unit (i, j, b)
DEV u32 unit_start_cost(const Routing& R, const Sched& SC, int ph, int i, int j, int b) {
  u32 t = SC.cpre[ph][i] + (u32)j * SC.gc[i];
  for (int bb = 0; bb < b; bb++) t += (u32)SC.S * stage_cost(blk_n(R, i, bb));
  return t;
}

DEV int owner(u32 t, u32 W, int G) { return (int)((t * (u32)G) / W); }  // t G < 2^32

// ---------------------------------------------------------------- kernel args / smem
struct __align__(64) TMap { u64 v[16]; };

struct MainArgs {
  // xs / inter as (64, row, atom) bf16 views, box (64, nrows, kch) for kch = 4, 2 and nrows = 8, 16, 24, 32,
  // 48, 64: one TMA per ring slot lands kch atoms of nrows token rows in the 128B-swizzled layout the MMAs read
  TMap tm[4 * NCLS];           // see tm_* below
  const u8* w13;               // packed weights [E][TILES0][64][NWG][CHUNK]
  const u8* w2;                // [E][TILES1][64][NWG][CHUNK]
  const float* gs13;           // per-expert global scale * 2^10
  const float* gs2;
  const float* pnw1;           // 1 + post_norm_w (fp32) [HID]
  const int* ids;              // topk_ids [M][8]
  const u16* x;                // [M][HID]
  u16* xs;                     // [M*TOPK][HID]
  u16* inter;                  // [M*TOPK][INTER]
  float* ybuf;                 // [M*TOPK][HID] fp32 (the expert output, as SGLang keeps it)
  float* ssqp;                 // [M*TOPK][SSQ_PARTS]
  const int* pos;              // [M*TOPK] flat -> sorted pair, -1 if not local (from moe_gather)
  float* ws;                   // stream-K partials [2][G][NWG][WS_FLOATS]
  u32* fixcnt;                 // [2][G][NWG] partial-ready flags, zero between calls
  u32* done0;                  // [MAX_E] phase-0 units finished per expert, [MAX_E + 1] warpgroups done with
                               // phase 1, [MAX_E + 2] CTAs done combining (the last one zeroes all three)
  const float* topw;           // [M][8]
  u16* out;                    // [M][HID] bf16
  const u8* w13d;              // slab-major copies for decode mode [E][2 INTER / 32][64][DCH]
  const u8* w2d;               // [E][HID / 32][64][DCH]
  int M, ls, lc;
  int direct;                  // 1: no moe_gather; phase-0 token rows are cp.async'd from x (small M)
  int decode;                  // 1: decode mode (implies direct; at most 16 tokens per expert)
};

// A schedule stage is 4 K-chunks. Units with N <= 32 load it as one ring slot; bigger token tiles as two slots
// of 2 chunks (pkch = 2), so a slot never holds more than 4 chunks of weights + 4 x 32 token rows: the ring keeps
// its depth when some units have 64 tokens.
DEV int pkch(int n) { return n <= 32 ? 4 : 2; }
#ifdef OPT_TB
constexpr int TB_RS = 528;  // padded token row stride: 8 rows of an ldmatrix hit 8 distinct 16-B bank groups
#endif
struct Geo {
  int kch, stage, nst;    // kch: chunks per schedule stage (4); stage: ring slot stride
};
DEV Geo make_geo(int np, int nact, int ring_bytes) {
  Geo g;
  g.kch = 4;
#ifdef OPT_TB
  // (opt/bs32) direct-mode phase-0 token rows land as [row][512 B + 16 B pad] (one bulk copy per row and stage)
  // (1024-B multiple: the phase-1 token TMA boxes are 128B-swizzled)
  g.stage = max((4 * KSTEP_BYTES + min(np, 32) * TB_RS + 1023) / 1024 * 1024, np > 32 ? 2 * KSTEP_BYTES + 2 * np * 128 : 0);
#else
  g.stage = max(4 * KSTEP_BYTES + 4 * min(np, 32) * 128, np > 32 ? 2 * KSTEP_BYTES + 2 * np * 128 : 0);
#endif
  // 4 stages in flight are enough to keep HBM busy; more only add queueing delay to everything else this SM
  // sends to memory (epilogue stores and fences, the phase-1 readiness polls)
#ifndef NST
#define NST 4
#endif
  // with very few experts the run is dominated by the phase-1 readiness latency: one stage less in flight
  g.nst = min(nact <= 4 ? NST - 1 : NST, ring_bytes / g.stage);
  return g;
}

// Direct mode (small M: no moe_gather, phase-0 tokens read from x). Sorted pair order: by local expert, then flat
// (token, slot) index (deterministic), as moe_gather orders them. Every CTA ranks all M * 8
// flat indices itself (warps 1.. of the CTA, while warp 0 computes the schedule): warp w takes a contiguous run of
// 32-index chunks, counts its pairs per expert (match_any), the counts are prefix-summed over warps, and a second
// pass assigns ranks. Results: tok (sorted pair -> token) and this CTA's combine slots cpos / ctw.
constexpr int RANK_WARPS = NWARPS - 1;
template <bool DEC> DEV void rank_pairs(Routing& R, const MainArgs& A) {
  const int rw = threadIdx.x / 32 - 1, lane = threadIdx.x % 32, NF = A.M * TOPK, nch = (NF + 31) / 32;
  const int c0 = rw * nch / RANK_WARPS, c1 = (rw + 1) * nch / RANK_WARPS;
  const u32 lt = (1u << lane) - 1;
  for (int e = lane; e < MAX_E; e += 32) R.wc[rw][e] = 0;
  __syncwarp();
  auto expert_of = [&](int f) { const int e = f < NF ? A.ids[f] - A.ls : -1; return e >= 0 && e < A.lc ? e : -1; };
  for (int c = c0; c < c1; c++) {
    const int e = expert_of(32 * c + lane);
    const u32 m = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && (m & lt) == 0) R.wc[rw][e] += __popc(m);
    __syncwarp();
  }
  named_bar<5, 32 * RANK_WARPS>();
  for (int e = threadIdx.x - 32; e < A.lc; e += 32 * RANK_WARPS) {
    int run = R.off[e];
    for (int w = 0; w < RANK_WARPS; w++) { const int v = R.wc[w][e]; R.wc[w][e] = run; run += v; }
  }
  named_bar<5, 32 * RANK_WARPS>();
  for (int c = c0; c < c1; c++) {
    const int f = 32 * c + lane, e = expert_of(f);
    const u32 m = __match_any_sync(0xffffffffu, e);
    int p = -1;
    if (e >= 0) p = R.wc[rw][e] + __popc(m & lt);
    __syncwarp();
    if (e >= 0 && (m & lt) == 0) R.wc[rw][e] += __popc(m);
    __syncwarp();
    if (p >= 0) {
      const int t = f / TOPK;
      R.tok[p] = (u16)t;
      // a token this CTA combines (decode mode: token blockIdx % M, a slice of its channels)
#if SS_ATOMIC >= 2
      const bool cs4 = !DEC && 4 * A.M <= (int)gridDim.x;  // split combine: token blockIdx / 4
      if (DEC ? t == (int)blockIdx.x % A.M : cs4 ? t == (int)blockIdx.x / 4 : t % (int)gridDim.x == (int)blockIdx.x) {
        R.cpos[(DEC || cs4) ? 0 : t / gridDim.x][f % TOPK] = (short)p;
        R.ctw[(DEC || cs4) ? 0 : t / gridDim.x][f % TOPK] = A.topw[f];
      }
#else
      if (DEC ? t == (int)blockIdx.x % A.M : t % (int)gridDim.x == (int)blockIdx.x) {
        R.cpos[DEC ? 0 : t / gridDim.x][f % TOPK] = (short)p;
        R.ctw[DEC ? 0 : t / gridDim.x][f % TOPK] = A.topw[f];
      }
#endif
    }
  }
}

#ifdef OPT_FRONT
// (opt/bs32) direct mode with M * 8 <= 32 (NWARPS - 1): the routing and the pair ranks in one pass. Thread f holds flat
// index f (its expert id and, for this CTA's combine token, its weight were loaded at kernel entry); per-warp counts by
// match_any, warp 0 sums them over warps (warp prefix = rank base) and scans the experts; then every thread places its
// pair. Same sorted order as rank_pairs (expert, then flat index). Two __syncthreads, one global load round trip.
DEV void route_rank_front(Routing& R, const MainArgs& A, int fid, float fw, bool mine) {
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, NF = A.M * TOPK, lc = A.lc;
  const u32 lt = (1u << lane) - 1;
  for (int i = tid; i < MAX_CT * TOPK; i += NTHREADS) { R.cpos[i / TOPK][i % TOPK] = -1; R.ctw[i / TOPK][i % TOPK] = 0.f; }
  if (w < NWARPS - 1)
    for (int e = lane; e < MAX_E; e += 32) R.wc[w][e] = 0;
  __syncwarp();
  int e = tid < NF ? fid - A.ls : -1;
  if (e >= lc) e = -1;
  const u32 m = __match_any_sync(0xffffffffu, e);
  const int rin = __popc(m & lt);
  if (e >= 0 && (m & lt) == 0) R.wc[w][e] = __popc(m);
  __syncthreads();
  if (tid < 32) {
    const int nw = (NF + 31) / 32;
    int base = 0, na = 0, nm = 0;
    for (int e0 = 0; e0 < MAX_E; e0 += 32) {
      const int ee = e0 + lane;
      int c = 0;
      if (ee < lc)
        for (int ww = 0; ww < nw; ww++) { const int v = R.wc[ww][ee]; R.wc[ww][ee] = c; c += v; }
      R.cnt[ee] = c;
      if (e0 >= lc) continue;
      int incl = c;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, incl, d);
        if (lane >= d) incl += v;
      }
      if (ee < lc) R.off[ee] = base + incl - c;
      const u32 act = __ballot_sync(0xffffffffu, c > 0);
      if (c > 0) R.act[na + __popc(act & lt)] = ee;
      na += __popc(act);
      nm = max(nm, c);
      base += __shfl_sync(0xffffffffu, incl, 31);
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) nm = max(nm, __shfl_xor_sync(0xffffffffu, nm, d));
    if (lane == 0) { R.off[lc] = base; R.nact = na; R.nmax = min(nm, TOKB); R.nmax_pad = pad_n(R.nmax); }
  }
  __syncthreads();
  if (e >= 0) {
    const int p = R.off[e] + R.wc[w][e] + rin, t = tid / TOPK;
    R.tok[p] = (u16)t;
    if (mine) {
#if SS_ATOMIC >= 2
      const bool cs4 = 4 * A.M <= (int)gridDim.x;
      R.cpos[cs4 ? 0 : t / gridDim.x][tid % TOPK] = (short)p;
#else
      R.cpos[t / gridDim.x][tid % TOPK] = (short)p;   // (m3s-fix) partial carries mean "token t, CTA t % G"
#endif
      R.ctw[t / gridDim.x][tid % TOPK] = fw;
    }
  }
}
#endif

// ---------------------------------------------------------------- epilogue hand-off
// A consumer warpgroup ends a piece by parking its accumulators in a smem slot; its epilogue warp then does the
// stream-K fixup, the epilogue math and stores, and the cross-CTA signals, so consumers never wait on global
// memory or a gpu-scope fence between pieces.
#ifndef EPI_SLOTS_V
#ifdef BIGBUILD
#define EPI_SLOTS_V 2
#else
#define EPI_SLOTS_V 3
#endif
#endif
constexpr int EPI_SLOTS = EPI_SLOTS_V;
constexpr int EPI_SLOTS_DEC = 2;
// a slot holds N/2 accumulators x 128 threads, layout [i / 4][tid][i % 4], for N up to this call's largest
// padded block: the slots are carved from the end of the ring, so small calls keep the deeper ring
DEV int epi_floats(int nmax_pad) { return nmax_pad / 2 * 128; }
struct __align__(16) EpiSlot {
  float* v;
  int seg, i, j, b, s0, s1;                 // the piece; s0 < 0: no more pieces
};
struct EpiQueue {
  u64 full[EPI_SLOTS];                      // 128 consumer arrivals
  u64 empty[EPI_SLOTS];                     // 1 epilogue-warp arrival
  EpiSlot s[EPI_SLOTS];
};

struct Shared {
  Routing R;
  Sched SC;
  EpiQueue eq[NWG];
  u64 xs_ready;   // completes when moe_gather's xs rows are visible
  u64 tfull[2], tempty[2];  // decode: resident token buffers (32 cp.async lanes / NCW consumer warps)
  float cr[MAX_CT][TOPK];
#if SS_ATOMIC >= 2
  float* ssb;     // this launch's per-pair sum-of-squares copy
#endif
};

template <int NT> DEV void epi_process(const MainArgs& A, const Shared& sh, int wg, EpiSlot& m, int tix);

// (opt/bs32) OPT_END: the stream-K build's counters are double-buffered by launch generation like the sum of squares
// (done0 = [2][DONE_DW] words; this launch uses copy gen & 1 and zeroes the other one at entry), so the kernel ends
// without the CTAs' final counter atomic and the last CTA's zeroing; CTA 0 bumps gen after the grid barrier.
#if defined(OPT_END) && SS_ATOMIC == 2
constexpr int DONE_DW = 72;
DEV u32* done_of(const MainArgs& A, const Shared& sh) { return A.done0 + (sh.ssb != A.ssqp ? DONE_DW : 0); }
#else
DEV u32* done_of(const MainArgs& A, const Shared&) { return A.done0; }
#endif

// ---------------------------------------------------------------- consumer
struct Ring {
  char* base;
  u64* full;
  u64* empty;
  Geo G;
#ifdef OPT_ER
  u64* empty_t;    // (opt/bs32) token part of each slot: released at stage end (empty: the weight part, released
                   // once the stage's codes and scales are in registers)
#endif
  char* tok;       // decode: resident token buffers (ntb of tokb bytes)
  int tokb, ntb;
#ifdef DBG_TIME
  long long* dc;   // [0] full-barrier wait, [1] epilogue-slot wait, [2] piece time, [3] stages, [4] first-stage waits
#endif
};
#ifdef DBG_TIME
#define DCLK(x) const long long x = clock64();
#define DADD(k, v) if (threadIdx.x == 0) rg.dc[k] += (v);
#else
#define DCLK(x)
#define DADD(k, v)
#endif

DEV u32 unit_start_cost(const Routing& R, const Sched& SC, int ph, int i, int j, int b);
DEV int owner(u32 t, u32 W, int G);
// Fixup + epilogue of a BIGBUILD block of more than 64 tokens by its consumer warpgroup, from the accumulators in
// registers (thread tid = 32 w + 4 g + t holds rows 16 w + g (+8), columns 8 K + 2 t + h at 4 K + h (+2)). Same
// partial layout and summation order as epi_process; the phase-1 sums of squares reduce over g by shuffles.
template <int N>
DEV void epi_regs(const MainArgs& A, Shared& sh, int wg, int tid, float* acc, int seg, int i, int j, int b, int s0, int s1) {
  const int G_ = gridDim.x;
  const Routing& R = sh.R;
  const Sched& SC = sh.SC;
  const int ph = seg_ph(seg), e = R.act[i], nb = blk_n(R, i, b);
  const int w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  auto wg_bar = [&]() { if (wg == 0) named_bar<1, 128>(); else named_bar<2, 128>(); };
  if (s0 != 0 || s1 != SC.S) {
    const u32 W = SC.Wseg[seg];
    const u32 t0 = unit_start_cost(R, SC, ph, i, j, b) - SC.base[seg];
    const u32 cs = stage_cost(nb);
    const int cf = owner(t0, W, G_), cl = owner(t0 + (u32)(SC.S - 1) * cs, W, G_);
    const int np = cl - cf + 1, p = blockIdx.x - cf;
    float4* wsb = (float4*)(A.ws + (size_t)seg * G_ * NWG * WS_FLOATS);
    u32* flags = A.fixcnt + (size_t)seg * G_ * NWG;
    if (p != 0) {
      float4* dst = wsb + ((size_t)blockIdx.x * NWG + wg) * (WS_FLOATS / 4);
#pragma unroll
      for (int K = 0; K < N / 8; K++) __stcg(dst + K * 128 + tid, make_float4(acc[4 * K], acc[4 * K + 1], acc[4 * K + 2], acc[4 * K + 3]));
      wg_bar();
      if (tid == 0) signal_add(flags + blockIdx.x * NWG + wg);
      return;
    }
    if (tid == 0) {
      for (int c = 1; c < np; c++) {
        u32* f = flags + (cf + c) * NWG + wg;
        while (ld_acquire(f) == 0) __nanosleep(32);
        *f = 0;  // ready for the next call
      }
    }
    wg_bar();
    for (int c = 1; c < np; c++) {
      const float4* src = wsb + ((size_t)(cf + c) * NWG + wg) * (WS_FLOATS / 4);
#pragma unroll
      for (int K = 0; K < N / 8; K++) {
        const float4 o = __ldcg(src + K * 128 + tid);
        acc[4 * K] += o.x; acc[4 * K + 1] += o.y; acc[4 * K + 2] += o.z; acc[4 * K + 3] += o.w;
      }
    }
  }
  const int pbase = R.off[e] + b * TOKB, j64 = j * NWG + wg;
  if (ph == 0) {
    // rows 16 w + g / +8: gate / up of channel 32 j64 + 8 w + g
    const float gs = A.gs13[A.ls + e];
    const int ch = 32 * j64 + 8 * w + g;
#pragma unroll
    for (int K = 0; K < N / 8; K++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int col = 8 * K + 2 * t + h;
        if (col < nb) A.inter[(size_t)(pbase + col) * INTER + ch] = f2bf(silu(acc[4 * K + h] * gs) * (acc[4 * K + 2 + h] * gs));
      }
    wg_bar();
    if (tid == 0) signal_add(A.done0 + e);
  } else {
    // rows 16 w + g / +8: channels 64 j64 + 16 w + g / +8; the warp's 16 channels of a column give one ssq part
    const float gs = A.gs2[A.ls + e];
    const int chA = 64 * j64 + 16 * w;
    const float wa = A.pnw1[chA + g] * gs, wb = A.pnw1[chA + 8 + g] * gs;
#pragma unroll
    for (int K = 0; K < N / 8; K++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int col = 8 * K + 2 * t + h;
        const float ya = acc[4 * K + h] * wa, yb = acc[4 * K + 2 + h] * wb;
        float ss = ya * ya + yb * yb;
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        ss += __shfl_xor_sync(0xffffffffu, ss, 16);
        if (col < nb) {
          float* yr = A.ybuf + (size_t)(pbase + col) * HID + chA;
          yr[g] = ya;
          yr[8 + g] = yb;
#if SS_ATOMIC == 3
          if (g == 0) { if (A.direct) ssq_add(sh.ssb, pbase + col, ss); else A.ssqp[(size_t)(pbase + col) * SSQ_PARTS + j64 * 4 + w] = ss; }
#elif SS_ATOMIC == 2
          if (g == 0) ssq_add(sh.ssb, pbase + col, ss);
#elif SS_ATOMIC
          if (g == 0) atomicAdd(A.ssqp + (pbase + col), ss);
#else
          if (g == 0) A.ssqp[(size_t)(pbase + col) * SSQ_PARTS + j64 * 4 + w] = ss;
#endif
        }
      }
  }
}

#ifndef SYNC_MAX
#define SYNC_MAX 32
#endif
template <int N, int KCH>
DEV void run_piece(const MainArgs& A, Shared& sh, const Ring& rg, int& stage, u32& phase, int& ei, int seg, int s0,
                   int s1, int i, int j, int b, bool last, bool dry = false) {
  const int tid = threadIdx.x % 128, wg = threadIdx.x / 128, warp = tid / 32, lane = tid % 32, g = lane / 4;
  const Geo& G = rg.G;
#ifdef DBG_Y
  DADD(6, clock64() - rg.dc[7])
#endif
  // mma.sync: the k16 steps of a chunk rotate over NA accumulator sets, so consecutive mmas do not wait on each
  // other's results (with N = 8, one chain of 16 dependent mmas per stage would bound the loop)
#ifndef NACC_V
#define NACC_V 4, 4, 2
#endif
  constexpr int NAV[3] = {NACC_V};
  constexpr int NA = N <= 32 ? NAV[N == 8 ? 0 : N == 16 ? 1 : 2] : 1;  // N >= 48: enough independent n8 blocks
  float accs[NA][N / 2];
#pragma unroll
  for (int x = 0; x < NA; x++)
#pragma unroll
    for (int k = 0; k < N / 2; k++) accs[x][k] = 0.f;
  float* acc = accs[0];

  // ---- main loop: per stage, KCH chunks of 64 K. Each warp dequantizes its 16 rows x 64 K of a chunk into
  // A fragments. N <= SYNC_MAX: mma.sync m16n8k16 per warp, tokens via ldmatrix. Larger N: wgmma per
  // warpgroup with tokens from smem.
  constexpr bool SYNC = N <= SYNC_MAX;
  const u32 a_off = (u32)(wg * CHUNK + (warp * 32 + lane) * 16), s_off = (u32)(wg * CHUNK + 2048 + warp * 64 + g * 8);
  // ldmatrix.x4 row addresses: lane -> token row 8 nb + lane % 8, 16-B piece (4 h + lane / 8) ^ row % 8
  const int r8 = lane & 7, q8 = lane >> 3;
  const u32 m16 = blockDim.x / (NTHREADS / 16);  // == 16
#ifdef OPT_TB
  // phase 0 in direct mode: padded rows [row][TB_RS] (chunk kk at +128 kk); otherwise the swizzled TMA box
  const bool tb_p = N <= 32 && A.direct && seg_ph(seg) == 0;
  const u32 tb_ks = tb_p ? 128u : (u32)(N * 128), tb_rb = tb_p ? (u32)(r8 * TB_RS) : (u32)(r8 * 128);
  const u32 tb_nbs = tb_p ? (u32)(8 * TB_RS) : 1024u;
  const u32 tb_o0 = tb_p ? (u32)(q8 << 4) : (u32)((q8 ^ r8) << 4), tb_o1 = tb_p ? (u32)((4 + q8) << 4) : (u32)(((4 + q8) ^ r8) << 4);
#endif
  auto dequant_chunk = [&](u32 sA, int kk, u32* cur) {
    const u32 ck = sA + kk * KSTEP_BYTES;
    const uint4 q = lds128(ck + a_off);
    const uint2 sc = lds64(ck + s_off);
    dequant_word(q.x, __byte_perm(sc.x, 0, 0x4240), m16, cur + 0);  // [b_lo(i), 0, b_hi(i), 0]
    dequant_word(q.y, __byte_perm(sc.x, 0, 0x4341), m16, cur + 4);
    dequant_word(q.z, __byte_perm(sc.y, 0, 0x4240), m16, cur + 8);
    dequant_word(q.w, __byte_perm(sc.y, 0, 0x4341), m16, cur + 12);
  };
  u32 ra0[16];
  // N > 64 (BIGBUILD): one A buffer (wait<0> per chunk): the 40 accumulators leave no room for a second one
  constexpr bool ONEBUF = N > 64;
  u32 rw[SYNC || ONEBUF ? 1 : 2][16];
  int prev_stage = -1;
  DCLK(cp0)
#pragma unroll 1
  for (int s = s0; s < s1; s++) {
#ifdef STREAM_ONLY
    mbar_wait(&rg.full[stage], phase);
    __syncwarp();
    if (lane == 0) mbar_arrive(&rg.empty[stage]);
#ifdef OPT_ER
    if (lane == 0) mbar_arrive(&rg.empty_t[stage]);
#endif
    if (++stage == G.nst) { stage = 0; phase ^= 1; }
    continue;
#endif
    DCLK(cw0)
#ifndef COMPUTE_ONLY
#if defined(OPT_DRY) && !defined(OPT_DRY_WAIT)
    if (!dry)
#endif
    mbar_wait(&rg.full[stage], phase);
#endif
    DADD(0, clock64() - cw0)
#ifdef DBG_Z
#if DBG_Z < 0
    if (threadIdx.x == 0 && s == s0 && ei < 16 && !dry) g_y[blockIdx.x][ei] = gtimey();  // first-stage land of piece ei
#else
    if (threadIdx.x == 0 && ei == DBG_Z && s - s0 < 6) g_y[blockIdx.x][2 * (s - s0)] = gtimey();
#endif
#endif
#ifdef DBG_TIME
    if (s == s0) DADD(4, clock64() - cw0)
#endif
    // wgmma reads B through the async proxy; direct-mode phase-0 token rows were written by cp.async (generic proxy)
    if constexpr (!SYNC) { if (A.direct && seg_ph(seg) == 0) asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
    const u32 sA = smem_u32(rg.base + stage * G.stage), sB = sA + KCH * KSTEP_BYTES;
    if constexpr (SYNC) {
#ifndef NO_PRELOAD
      // load the whole stage's codes and scales first: their smem latency overlaps the dequant + MMAs
      uint4 qv[KCH];
      uint2 sv[KCH];
#pragma unroll
      for (int kk = 0; kk < KCH; kk++) {
        qv[kk] = lds128(sA + kk * KSTEP_BYTES + a_off);
        sv[kk] = lds64(sA + kk * KSTEP_BYTES + s_off);
      }
#ifdef OPT_ER
      // the stage's weights are in registers: release the weight part of the slot (mbarrier.arrive is a release:
      // the loads above are performed before the weight producer can see the slot free)
      __syncwarp();
      if (lane == 0) mbar_arrive(&rg.empty[stage]);
#endif
#endif
#pragma unroll
      for (int kk = 0; kk < KCH; kk++) {
#ifndef NO_PRELOAD
        dequant_word(qv[kk].x, __byte_perm(sv[kk].x, 0, 0x4240), m16, ra0 + 0);
        dequant_word(qv[kk].y, __byte_perm(sv[kk].x, 0, 0x4341), m16, ra0 + 4);
        dequant_word(qv[kk].z, __byte_perm(sv[kk].y, 0, 0x4240), m16, ra0 + 8);
        dequant_word(qv[kk].w, __byte_perm(sv[kk].y, 0, 0x4341), m16, ra0 + 12);
#else
        dequant_chunk(sA, kk, ra0);
#endif
#ifdef OPT_TB
        const u32 bb = sB + kk * tb_ks + tb_rb;
#else
        const u32 bb = sB + kk * (N * 128) + r8 * 128;  // the token TMA box is this unit's N rows
#endif
        if constexpr (N >= 48) {
          // many tokens: B fragments per k16 step (x4 = two n8 blocks), not the whole chunk, to save registers
#pragma unroll
          for (int k = 0; k < 4; k++) {
            u32 bk[N / 8][2];
            const u32 ok = (u32)(((2 * k + (q8 & 1)) ^ r8) << 4) + (u32)(q8 >> 1) * 1024;
#pragma unroll
            for (int nb = 0; nb < N / 8; nb += 2) ldsm_x4(bb + nb * 1024 + ok, bk[nb][0], bk[nb][1], bk[nb + 1][0], bk[nb + 1][1]);
#pragma unroll
            for (int nb = 0; nb < N / 8; nb++) mma16816(accs[k % NA] + 4 * nb, ra0 + 4 * k, bk[nb][0], bk[nb][1]);
          }
          continue;
        }
#ifdef OPT_TB
        const u32 o0 = tb_o0, o1 = tb_o1;
#else
        const u32 o0 = (u32)((q8 ^ r8) << 4), o1 = (u32)(((4 + q8) ^ r8) << 4);
#endif
        u32 bfr[N / 8][8];
#ifdef NO_LDSM
#pragma unroll
        for (int nb = 0; nb < N / 8; nb++)
#pragma unroll
          for (int x = 0; x < 8; x++) bfr[nb][x] = bb + nb * 8 + x;
#else
#pragma unroll
        for (int nb = 0; nb < N / 8; nb++) {
#ifdef OPT_TB
          ldsm_x4(bb + nb * tb_nbs + o0, bfr[nb][0], bfr[nb][1], bfr[nb][2], bfr[nb][3]);
          ldsm_x4(bb + nb * tb_nbs + o1, bfr[nb][4], bfr[nb][5], bfr[nb][6], bfr[nb][7]);
#else
          ldsm_x4(bb + nb * 1024 + o0, bfr[nb][0], bfr[nb][1], bfr[nb][2], bfr[nb][3]);
          ldsm_x4(bb + nb * 1024 + o1, bfr[nb][4], bfr[nb][5], bfr[nb][6], bfr[nb][7]);
#endif
        }
#endif
#pragma unroll
        for (int k = 0; k < 4; k++)
#pragma unroll
          for (int nb = 0; nb < N / 8; nb++) mma16816(accs[k % NA] + 4 * nb, ra0 + 4 * k, bfr[nb][2 * k], bfr[nb][2 * k + 1]);
      }
      __syncwarp();
#ifdef OPT_DRY
      if (dry) break;
#endif
#if defined(DBG_Z) && DBG_Z >= 0
      if (threadIdx.x == 0 && ei == DBG_Z && s - s0 < 6) g_y[blockIdx.x][2 * (s - s0) + 1] = gtimey();
#endif
#ifdef OPT_ER
      if (lane == 0) mbar_arrive(&rg.empty_t[stage]);
#else
      if (lane == 0) mbar_arrive(&rg.empty[stage]);
#endif
    } else {
      // wgmma reads the A registers asynchronously: chunks alternate between two fragment buffers, and a
      // buffer is only rewritten after wait<1> retired the group that read it. The pair loop is not
      // unrolled: ptxas serializes the wgmmas when it sees the buffer reuse inside an unrolled body.
      auto wchunk = [&](int kk, u32* cur, const u32* other) {
        dequant_chunk(sA, kk, cur);
        u64 dk[4];
#pragma unroll
        for (int k = 0; k < 4; k++) dk[k] = make_desc(sB + kk * (N * 128) + 32 * k);  // +32 B per k16
        wg_fence();
        fence_acc<N / 2>(acc);
#pragma unroll
        for (int k = 0; k < 4; k++) Wgmma<N>::run(acc, cur + 4 * k, dk[k]);
        wg_commit();
        fence_acc<N / 2>(acc);
        if constexpr (ONEBUF) wg_wait<0>();
        else wg_wait<1>();
        keep_alive<16>(other);
        if (kk == 0 && prev_stage >= 0 && !dry) {  // all of the previous stage's groups are done
          __syncwarp();
          if (lane == 0) mbar_arrive(&rg.empty[prev_stage]);
#ifdef OPT_ER
          if (lane == 0) mbar_arrive(&rg.empty_t[prev_stage]);
#endif
        }
      };
#pragma unroll 1
      for (int kp = 0; kp < KCH; kp += 2) {
        wchunk(kp, rw[0], rw[ONEBUF ? 0 : 1]);
        wchunk(kp + 1, rw[ONEBUF ? 0 : 1], rw[0]);
      }
    }
#ifdef OPT_DRY
    if (dry) break;
#endif
    prev_stage = stage;
    if (++stage == G.nst) { stage = 0; phase ^= 1; }
  }
#ifdef OPT_DRY
  // (opt/bs32) dry pass: one stage of this piece's loop on whatever the slot holds, results dropped
  if (dry) {
    if constexpr (!SYNC) wg_wait<0>();
    return;
  }
#endif
#ifdef STREAM_ONLY
  if (false) {
#else
  if constexpr (!SYNC) {
#endif
    wg_wait<0>();
    fence_acc<N / 2>(acc);
#pragma unroll
    for (int k = 0; k < (SYNC || ONEBUF ? 1 : 2); k++) keep_alive<16>(rw[k]);
    __syncwarp();
    if (lane == 0) mbar_arrive(&rg.empty[prev_stage]);
#ifdef OPT_ER
    if (lane == 0) mbar_arrive(&rg.empty_t[prev_stage]);
#endif
  }

#pragma unroll
  for (int x = 1; x < NA; x++)
#pragma unroll
    for (int k = 0; k < N / 2; k++) acc[k] += accs[x][k];

  if constexpr (N > 64) {
    // BIGBUILD's large blocks: fixup and epilogue straight from the registers (no slot of this size)
    epi_regs<N>(A, sh, wg, tid, acc, seg, i, j, b, s0 * KCH / 4, s1 * KCH / 4);
    if (last) {  // the epilogue warp's end marker
      EpiQueue& q = sh.eq[wg];
      const int slot = ei % EPI_SLOTS;
      mbar_wait(&q.empty[slot], ((ei / EPI_SLOTS) & 1) ^ 1);
      if (tid == 0) q.s[slot].s0 = -1;
      mbar_arrive(&q.full[slot]);
      ei++;
    }
    return;
  }
  // ---- hand the accumulators to this warpgroup's epilogue warp
  EpiQueue& q = sh.eq[wg];
  const int slot = ei % EPI_SLOTS;
  DCLK(ce0)
#ifdef DBG_Y
  if (last && tid == 0) g_y[blockIdx.x][wg ? 6 : 0] = gtimey();
#endif
  mbar_wait(&q.empty[slot], ((ei / EPI_SLOTS) & 1) ^ 1);
  DADD(1, clock64() - ce0)
  const u32 va = smem_u32(q.s[slot].v);
#pragma unroll
  for (int k = 0; k < N / 2; k += 4) sts128f(va + (u32)(k * 128 + tid * 4) * 4, make_float4(acc[k], acc[k + 1], acc[k + 2], acc[k + 3]));
  if (tid == 0) {
    EpiSlot& m = q.s[slot];
    m.seg = seg; m.i = i; m.j = j; m.b = b; m.s0 = s0 * KCH / 4; m.s1 = s1 * KCH / 4;  // schedule stages
  }
  if (last) {  // process it here, then hand the epilogue warp an end marker in the same slot
    if (wg == 0) named_bar<1, 128>(); else named_bar<2, 128>();
    epi_process<128>(A, sh, wg, q.s[slot], tid);
    if (tid == 0) q.s[slot].s0 = -1;
#ifdef DBG_Y
    if (tid == 0) g_y[blockIdx.x][wg ? 7 : 1] = gtimey();
#endif
  }
  mbar_arrive(&q.full[slot]);
  ei++;
  DADD(2, clock64() - cp0) DADD(3, s1 - s0)
#ifdef DBG_Y
  if (!last) DADD(5, clock64() - ce0)
  if (threadIdx.x == 0) rg.dc[8] = clock64();
#endif
}

// (opt/bs32) OPT_LASTEPI: the CTA's last piece goes to the epilogue warp like the others (its epilogue code is warm;
// the consumer warpgroup's own copy runs once per kernel, i.e. from cold instruction memory after the L2 flush)
#ifdef OPT_LASTEPI
#define LASTK(k) false
#else
#define LASTK(k) ((k) == SC.np - 1)
#endif
// After the last piece: if there was none, hand over an end marker; then wait until the epilogue warp has drained
// the queue (it releases the end marker's slot last) and count this warpgroup's phase-1 rows as written.
DEV void epi_end(const MainArgs& A, Shared& sh, int ei, bool had_last) {
  EpiQueue& q = sh.eq[threadIdx.x / 128];
  if (!had_last) {
    const int slot = ei % EPI_SLOTS;
    mbar_wait(&q.empty[slot], ((ei / EPI_SLOTS) & 1) ^ 1);
    if (threadIdx.x % 128 == 0) q.s[slot].s0 = -1;
    mbar_arrive(&q.full[slot]);
    ei++;
  }
  const int slot = (ei - 1) % EPI_SLOTS;
  mbar_wait(&q.empty[slot], ((ei - 1) / EPI_SLOTS) & 1);
  if (threadIdx.x / 128 == 0) named_bar<1, 128>(); else named_bar<2, 128>();
  if (threadIdx.x % 128 == 0) signal_add(done_of(A, sh) + MAX_E + 1);
}

// ---------------------------------------------------------------- epilogue warp
DEV void wait_count(const u32* p, u32 need);

// Fixup + epilogue of one parked piece by NT threads (tix in [0, NT)): the epilogue warp (NT = 32) for every
// piece but a CTA's last, whose consumer warpgroup (NT = 128) handles it itself to shorten the kernel tail.
template <int NT> DEV void group_sync() {
  if constexpr (NT == 32) __syncwarp();
  else if (threadIdx.x < 128) named_bar<1, 128>();
  else named_bar<2, 128>();
}

template <int NT>
DEV void epi_process(const MainArgs& A, const Shared& sh, int wg, EpiSlot& m, int tix) {
  const int G_ = gridDim.x;
  const Routing& R = sh.R;
  const Sched& SC = sh.SC;
  const int seg = m.seg, ph = seg_ph(seg), i = m.i, j = m.j, b = m.b, s0 = m.s0, s1 = m.s1;
  const int e = R.act[i], nb = blk_n(R, i, b), N = pad_n(nb), nf4 = N / 8 * 128;  // float4s in the slot
  const u32 va = smem_u32(m.v);

  // stream-K fixup. Pieces of a split unit run on consecutive CTAs; piece 0 is the last stage range of its CTA
  // in the segment, the others are first ranges, so piece 0 finishes last: it sums all pieces in piece order
  // (deterministic). The other pieces store their partial and raise a flag.
#if defined(DBG_LITE)
  const bool epd = NT == 32 && seg == 0 && tix == 0;
  if (epd) { g_ep[blockIdx.x][wg][0] = gtime(); g_ep[blockIdx.x][wg][4] = (s0 != 0 ? 1 : 0) | (s1 != SC.S ? 2 : 0); }
#endif
  if (s0 != 0 || s1 != SC.S) {
    const u32 W = SC.Wseg[seg];
    const u32 t0 = unit_start_cost(R, SC, ph, i, j, b) - SC.base[seg];
    const u32 cs = stage_cost(nb);
    const int cf = owner(t0, W, G_), cl = owner(t0 + (u32)(SC.S - 1) * cs, W, G_);
    const int np = cl - cf + 1, p = blockIdx.x - cf;
    float4* wsb = (float4*)(A.ws + (size_t)seg * G_ * NWG * WS_FLOATS);
    u32* flags = A.fixcnt + (size_t)seg * G_ * NWG;
    if (p != 0) {
      float4* dst = wsb + ((size_t)blockIdx.x * NWG + wg) * (WS_FLOATS / 4);
#ifndef NO_EPI
      for (int x = tix; x < nf4; x += NT) __stcg(dst + x, lds128f(va + x * 16));
#endif
      group_sync<NT>();
#if defined(DBG_LITE)
      if (epd) g_ep[blockIdx.x][wg][1] = gtime();
#endif
      if (tix == 0) signal_add(flags + blockIdx.x * NWG + wg);
#if defined(DBG_LITE)
      if (epd) g_ep[blockIdx.x][wg][3] = gtime();
#endif
      return;
    }
#ifdef DBG_Y
    const long long fw0 = clock64();
#endif
    if (tix == 0) {
      for (int c = 1; c < np; c++) {
        u32* f = flags + (cf + c) * NWG + wg;
        while (ld_acquire(f) == 0) __nanosleep(32);
        *f = 0;  // ready for the next call
      }
    }
#ifdef DBG_Y
    if (NT == 32 && tix == 0) s_yep[wg][1] += clock64() - fw0;
    if (NT == 128 && tix == 0) g_y[blockIdx.x][wg ? 13 : 12] = clock64() - fw0;
#endif
#if defined(DBG_LITE)
    if (epd) g_ep[blockIdx.x][wg][1] = gtime();
#endif
    group_sync<NT>();
#ifdef NO_EPI
    if (false)
#endif
    for (int x = tix; x < nf4; x += NT) {
      float4 a = lds128f(va + x * 16);
#if defined(OPT_DIAG) && (OPT_DIAG & 1)
      if (NT == 128) continue;  // timing diagnostic only: the last piece skips its partner partials
#endif
      for (int c = 1; c < np; c++) {
        const float4 o = __ldcg(wsb + ((size_t)(cf + c) * NWG + wg) * (WS_FLOATS / 4) + x);
        a.x += o.x; a.y += o.y; a.z += o.z; a.w += o.w;
      }
      sts128f(va + x * 16, a);
    }
    group_sync<NT>();
#if defined(DBG_LITE)
    if (epd) g_ep[blockIdx.x][wg][2] = gtime();
#endif
  }

  // accumulator (thread tid = 32 w + 4 g + t, index 4 k + h (+2)) = row 16 w + g (+8), token column 8 k + 2 t + h
  const int pbase = R.off[e] + b * TOKB, j64 = j * NWG + wg;
  if (ph == 0) {
    // rows 16 w + g / +8 are the gate / up of channel 32 j64 + 8 w + g; l = 8 w + g, so 32 consecutive
    // threads store 32 consecutive channels
    const float gs = A.gs13[A.ls + e];
    const int l = tix & 31, w = l >> 3, gg = l & 7;
#ifdef NO_EPI
    if (false)
#endif
    for (int it = tix >> 5; it < N / 8 * 8; it += NT / 32) {
      const int t = it & 3, h = (it >> 2) & 1, k = it >> 3, col = 8 * k + 2 * t + h;
      if (col >= nb) continue;
      const int tid = w * 32 + gg * 4 + t;
      const float gate = ldsf(va + (k * 512 + tid * 4 + h) * 4) * gs, up = ldsf(va + (k * 512 + tid * 4 + 2 + h) * 4) * gs;
      A.inter[(size_t)(pbase + col) * INTER + 32 * j64 + l] = f2bf(silu(gate) * up);
    }
    group_sync<NT>();
#if defined(DBG_LITE)
    if (tix == 0) g_dbg[blockIdx.x][seg == 0 ? 13 : 14] = gtime();  // fixup + stores done
#endif
#if defined(DBG_LITE)
    if (epd) g_ep[blockIdx.x][wg][3] = gtime();
#endif
    if (tix == 0) signal_add(done_of(A, sh) + e);
#if defined(DBG_LITE)
    if (tix == 0) g_dbg[blockIdx.x][15] = gtime() - g_dbg[blockIdx.x][seg == 0 ? 13 : 14];  // signal (fence) time
#endif
  } else {
    // item (column, warp w): channels 64 j64 + 16 w + [0, 16), and that warp's partial sum of squares
    const float gs = A.gs2[A.ls + e];
#ifdef NO_EPI
    if (false)
#endif
    for (int it = tix; it < 4 * N; it += NT) {
      const int col = it >> 2, w = it & 3;
      if (col >= nb) continue;
      const int k = col >> 3, t = (col & 7) >> 1, h = col & 1, chA = 64 * j64 + 16 * w;
      float y[16], wn[16], ss = 0.f;
#if defined(OPT_DIAG) && (OPT_DIAG & 2)
      if (NT == 128) {  // timing diagnostic only
#pragma unroll
        for (int x = 0; x < 16; x++) wn[x] = 1.f;
      } else
#endif
#pragma unroll
      for (int x = 0; x < 4; x++) *(float4*)(wn + 4 * x) = __ldg((const float4*)(A.pnw1 + chA) + x);
#pragma unroll
      for (int gg = 0; gg < 8; gg++) {
        const int tid = w * 32 + gg * 4 + t;
        y[gg] = ldsf(va + (k * 512 + tid * 4 + h) * 4) * (wn[gg] * gs);
        y[8 + gg] = ldsf(va + (k * 512 + tid * 4 + 2 + h) * 4) * (wn[8 + gg] * gs);
      }
#pragma unroll
      for (int x = 0; x < 16; x++) ss += y[x] * y[x];
      float4* yr = (float4*)(A.ybuf + (size_t)(pbase + col) * HID + chA);
      yr[0] = make_float4(y[0], y[1], y[2], y[3]);
      yr[1] = make_float4(y[4], y[5], y[6], y[7]);
      yr[2] = make_float4(y[8], y[9], y[10], y[11]);
      yr[3] = make_float4(y[12], y[13], y[14], y[15]);
#if SS_ATOMIC == 3
      if (A.direct) ssq_add(sh.ssb, pbase + col, ss); else A.ssqp[(size_t)(pbase + col) * SSQ_PARTS + j64 * 4 + w] = ss;
#elif SS_ATOMIC == 2
      ssq_add(sh.ssb, pbase + col, ss);
#elif SS_ATOMIC
      atomicAdd(A.ssqp + (pbase + col), ss);
#else
      A.ssqp[(size_t)(pbase + col) * SSQ_PARTS + j64 * 4 + w] = ss;
#endif
    }
    group_sync<NT>();
  }
}

DEV void epilogue_loop(const MainArgs& A, Shared& sh, int wg) {
  const int lane = threadIdx.x % 32;
  EpiQueue& q = sh.eq[wg];
  for (int ei = 0;; ei++) {
    const int slot = ei % EPI_SLOTS;
    mbar_wait_sleep(&q.full[slot], (ei / EPI_SLOTS) & 1);
    EpiSlot& m = q.s[slot];
    const bool end = m.s0 < 0;
#ifdef DBG_Y
    const long long eb0 = clock64();
#endif
    if (!end) epi_process<32>(A, sh, wg, m, lane);
#ifdef DBG_Y
    if (lane == 0) s_yep[wg][0] += clock64() - eb0;
#endif
    __syncwarp();
    if (lane == 0) mbar_arrive(&q.empty[slot]);
    if (end) break;
  }
}

#if defined(OPT_FRONT) && OPT_FRONT >= 2
// (opt/bs32) warp 0, right after the schedule: the first P = min(nst, stages of piece 0) ring slots of piece 0 (weights
// by lane 0, then that stage's token rows by cp.async, same barrier protocol as the producers: 1 + 32 arrivals), so the
// first stages do not wait for the producer warps' start; P goes to the producers in pc[0].pad, they continue from slot P
DEV void issue_first(const MainArgs& A, Shared& sh, char* ring, u64* full, const Geo& G) {
  const Routing& R = sh.R;
  Sched& SC = sh.SC;
  const int lane = threadIdx.x % 32;
  if (SC.np == 0) return;
  const Piece pc = SC.pc[0];
  const int ph = seg_ph(pc.seg), i = pc.i, b = pc.b, nb = blk_n(R, i, b), np = pad_n(nb);
  if (ph != 0 || np > 32) return;
  const int P = min(G.nst, (int)pc.s1 - (int)pc.s0);
  const u8* wt = A.w13 + (size_t)(A.ls + R.act[i]) * ((size_t)tiles(0) * KCHUNKS * KSTEP_BYTES) + (size_t)pc.j * KCHUNKS * KSTEP_BYTES;
  const int e = R.act[i], pbase = R.off[e] + b * TOKB, q = lane & 7, r0 = lane >> 3;
  const u64 pol = policy_evict_first();
  for (int st = 0; st < P; st++) {
    const int s = pc.s0 + st;
    if (lane == 0) {
      mbar_expect_tx(&full[st], 4 * KSTEP_BYTES);
      tma_1d(smem_u32(ring + st * G.stage), wt + (size_t)s * 4 * KSTEP_BYTES, 4 * KSTEP_BYTES, &full[st], pol);
    }
    const u32 dst0 = smem_u32(ring + st * G.stage) + 4 * KSTEP_BYTES;
    for (int r = r0; r < nb; r += 4) {
      const u16* src = A.x + (size_t)R.tok[pbase + r] * HID + s * 256 + q * 8;
      const u32 dst = dst0 + r * 128 + ((q ^ (r & 7)) << 4);
      cp_async16(dst, src);
      cp_async16(dst + np * 128, src + 64);
      cp_async16(dst + 2 * np * 128, src + 128);
      cp_async16(dst + 3 * np * 128, src + 192);
    }
    cp_async_arrive(&full[st]);
  }
  if (lane == 0) SC.pc[0].pad = (unsigned char)P;
}
DEV int npre_of(const Sched& SC) { return SC.np > 0 ? SC.pc[0].pad : 0; }
#if defined(OPT_FRONT) && OPT_FRONT >= 3
DEV int issue_first_pc(const MainArgs& A, const Routing& R, const Piece& pc, char* ring, u64* full, const Geo& G) {
  const int lane = threadIdx.x % 32;
  const int ph = seg_ph(pc.seg), i = pc.i, b = pc.b, nb = blk_n(R, i, b), np = pad_n(nb);
  if (ph != 0 || np > 32) return 0;
  const int P = min(G.nst, (int)pc.s1 - (int)pc.s0);
  const u8* wt = A.w13 + (size_t)(A.ls + R.act[i]) * ((size_t)tiles(0) * KCHUNKS * KSTEP_BYTES) + (size_t)pc.j * KCHUNKS * KSTEP_BYTES;
  const int e = R.act[i], pbase = R.off[e] + b * TOKB, q = lane & 7, r0 = lane >> 3;
  const u64 pol = policy_evict_first();
  for (int st = 0; st < P; st++) {
    const int s = pc.s0 + st;
    if (lane == 0) {
      mbar_expect_tx(&full[st], 4 * KSTEP_BYTES);
      tma_1d(smem_u32(ring + st * G.stage), wt + (size_t)s * 4 * KSTEP_BYTES, 4 * KSTEP_BYTES, &full[st], pol);
    }
    const u32 dst0 = smem_u32(ring + st * G.stage) + 4 * KSTEP_BYTES;
    for (int r = r0; r < nb; r += 4) {
      const u16* src = A.x + (size_t)R.tok[pbase + r] * HID + s * 256 + q * 8;
      const u32 dst = dst0 + r * 128 + ((q ^ (r & 7)) << 4);
      cp_async16(dst, src);
      cp_async16(dst + np * 128, src + 64);
      cp_async16(dst + 2 * np * 128, src + 128);
      cp_async16(dst + 3 * np * 128, src + 192);
    }
    cp_async_arrive(&full[st]);
  }
  return P;
}
#endif
#else
DEV int npre_of(const Sched&) { return 0; }
#endif

// ---------------------------------------------------------------- producers
// Until the activation producer has seen xs complete, the weight producer issues at most 2 stages: a full
// ring of weight loads in flight delays the activation producer's poll of the xs counter by microseconds.
DEV void produce_weights(const MainArgs& A, Shared& sh, const Ring& rg) {
  const Routing& R = sh.R;
  const Sched& SC = sh.SC;
  const Geo& G = rg.G;
  const u64 pol = policy_evict_first();
  int stage = 0, issued = 0;
  u32 phase = 0;
  const int npre = npre_of(SC);  // slots of piece 0 already issued by warp 0 (OPT_FRONT 2)
  if (npre > 0) { stage = npre % G.nst; phase = npre / G.nst; issued = npre; }
  {
    for (int k = 0; k < SC.np; k++) {
      const Piece pc = SC.pc[k];
      const int ph = seg_ph(pc.seg), i = pc.i, j = pc.j, s0 = pc.s0, s1 = pc.s1;
      const u8* wbase = ph == 0 ? A.w13 : A.w2;
      const size_t estride = (size_t)tiles(ph) * KCHUNKS * KSTEP_BYTES;
      const u8* wt = wbase + (size_t)(A.ls + R.act[i]) * estride + (size_t)j * KCHUNKS * KSTEP_BYTES;
      const int pk = pkch(pad_n(blk_n(R, i, pc.b))), sp = G.kch / pk;  // ring slots per schedule stage
      for (int s = s0 * sp + (k == 0 ? npre : 0); s < s1 * sp; s++) {
#ifdef M3X_TFIRST
        // (bs32 study) TFIRST 1: the first stage's token loads go out before any weights; 2: after the first stage's
        // weights (the SM's request path is shared: 4 weight stages issued first delay the first token loads ~2 us)
        if (npre == 0 && issued == (M3X_TFIRST == 2 ? 1 : 0)) mbar_wait_sleep(&sh.xs_ready, 0);
#else
        if (issued == 2) mbar_wait_sleep(&sh.xs_ready, 0);
#endif
        issued++;
        mbar_wait_sleep(&rg.empty[stage], phase ^ 1);
        const u32 bytes = pk * KSTEP_BYTES;
        mbar_expect_tx(&rg.full[stage], bytes);
        tma_1d(smem_u32(rg.base + stage * G.stage), wt + (size_t)s * bytes, bytes, &rg.full[stage], pol);
#ifdef DBG_X
        if (issued == 1) { XST(4) }
#endif
        if (++stage == G.nst) { stage = 0; phase ^= 1; }
      }
    }
  }
}

// k = kch == 4 ? 0 : 1; box rows 8, 16, 24, 32, 48, 64
#ifdef BIGBUILD
DEV int n_idx(int np) { return np <= 8 ? 0 : np <= 16 ? 1 : np <= 24 ? 2 : np <= 32 ? 3 : np <= 48 ? 4 : np <= 64 ? 5 : 6; }
#else
DEV int n_idx(int np) { return np <= 8 ? 0 : np <= 16 ? 1 : np <= 24 ? 2 : np <= 32 ? 3 : np <= 48 ? 4 : 5; }
#endif
DEV int tm_xs_can(int k, int np) { return NCLS * k + n_idx(np); }              // xs (64, row, atom) box (64, np, kch)
DEV int tm_i_can(int k, int np) { return 2 * NCLS + NCLS * k + n_idx(np); }    // inter (64, row, atom) box (64, np, kch)

DEV void wait_count(const u32* p, u32 need) {
  while (ld_acquire(p) < need) __nanosleep(32);
  fence_proxy_async();  // generic-proxy writes by other CTAs -> our TMA reads
}

#ifdef OPT_ER
#define EMPTY_T rg.empty_t
#else
#define EMPTY_T rg.empty
#endif
DEV void produce_tokens(const MainArgs& A, Shared& sh, const Ring& rg) {
  const Routing& R = sh.R;
  const Sched& SC = sh.SC;
  const Geo& G = rg.G;
  const int lane = threadIdx.x % 32;
  int stage = 0;
  u32 phase = 0;
  int ready_e = -1;
#ifdef DBG_X
  int xt0 = 0;
#endif
  if (!A.direct) {
    // moe_gather's xs rows and pos are complete and visible; take this CTA's combine positions from pos
    grid_dep_wait();
#if defined(DBG_TIME) || defined(DBG_LITE)
    if (lane == 0) g_dbg[blockIdx.x][7] = gtime();
#endif
    for (int x = lane; x < MAX_CT * TOPK; x += 32) {
      const int t = blockIdx.x + gridDim.x * (x / TOPK);
      const int p = t < A.M ? A.pos[t * TOPK + x % TOPK] : -1;
      sh.R.cpos[x / TOPK][x % TOPK] = (short)p;
      sh.R.ctw[x / TOPK][x % TOPK] = p >= 0 ? A.topw[t * TOPK + x % TOPK] : 0.f;
    }
    __syncwarp();
    if (lane == 0) fence_proxy_async();
  }
  const int npre = npre_of(SC);
  if (npre > 0) { stage = npre % G.nst; phase = npre / G.nst; }
#ifdef M3X_TFIRST
  bool xsr = false;
  if (!A.direct || SC.np == 0 || seg_ph(SC.pc[0].seg) != 0 || npre > 0) { if (lane == 0) mbar_arrive(&sh.xs_ready); xsr = true; }
#else
  if (lane == 0) mbar_arrive(&sh.xs_ready);
#endif
#ifdef DBG_X
  if (lane == 0) { XST(18) }
#endif
  for (int k = 0; k < SC.np; k++) {
    const Piece pc = SC.pc[k];
    const int ph = seg_ph(pc.seg), i = pc.i, b = pc.b, s0 = pc.s0, s1 = pc.s1;
    const int e = R.act[i], pbase = R.off[e] + b * TOKB, nb = blk_n(R, i, b), np = pad_n(nb);
    const int pk = pkch(np), sp = G.kch / pk, kc = pk == 4 ? 0 : 1;
#ifdef OPT_TB
    if (ph == 0 && A.direct && np <= 32) {
      // one 512-B bulk copy (async proxy, TMA engine) per token row and stage into the padded layout: no cp.async
      // traffic through the LSU the consumers' ldmatrix use; lane 0 arms the stage's token bytes, all 32 lanes arrive
      const u16* xr = A.x + (size_t)(lane < nb ? R.tok[pbase + lane] : 0) * HID;
      for (int s = s0 + (k == 0 ? npre : 0); s < s1; s++) {
        mbar_wait_sleep(&EMPTY_T[stage], phase ^ 1);
        const u32 dst0 = smem_u32(rg.base + stage * G.stage) + 4 * KSTEP_BYTES;
#if OPT_TB != 2
        if (lane == 0) mbar_expect_tx(&rg.full[stage], (u32)nb * 512u);
        __syncwarp();
#endif
#if OPT_TB == 2
        (void)xr;
        {  // (debug) the same padded layout through cp.async
          const int q = lane & 7, r0 = lane >> 3;
          for (int r = r0; r < nb; r += 4) {
            const u16* src = A.x + (size_t)R.tok[pbase + r] * HID + s * 256 + q * 8;
            for (int kk = 0; kk < 4; kk++) cp_async16(dst0 + r * TB_RS + kk * 128 + q * 16, src + kk * 64);
          }
          cp_async_arrive(&rg.full[stage]);
        }
#else
        if (lane < nb)
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 512, [%2];"
                       :: "r"(dst0 + lane * TB_RS), "l"(xr + s * 256), "r"(smem_u32(&rg.full[stage])) : "memory");
        if (lane != 0) mbar_arrive(&rg.full[stage]);
#endif
#ifdef M3X_TFIRST
        if (!xsr) { __syncwarp(); if (lane == 0) mbar_arrive(&sh.xs_ready); xsr = true; }
#endif
        if (++stage == G.nst) { stage = 0; phase ^= 1; }
      }
      continue;
    }
#endif
    if (ph == 0 && A.direct) {
      // x rows straight into the 128B-swizzled B layout ([atom][row][128 B], 16-B piece q of row r at q ^ r % 8),
      // 16 B per cp.async, lane: piece q = lane % 8 of rows lane / 8 + 4 m; rows nb..np-1 feed no used output column
      const int q = lane & 7, r0 = lane >> 3;
#ifdef M3X_TOKREG
      // (bs32 study) this lane's x row pointers once per piece: re-reading R.tok (LDS) after the previous row's
      // cp.async issued serializes the issue loop (~2 us for the first stage at bs32)
      const u16* xr[8];
#pragma unroll
      for (int m = 0; m < 8; m++) { const int r = r0 + 4 * m; xr[m] = A.x + (size_t)(r < nb ? R.tok[pbase + r] : 0) * HID + q * 8; }
#endif
      for (int s = s0 * sp + (k == 0 ? npre : 0); s < s1 * sp; s++) {
        mbar_wait_sleep(&EMPTY_T[stage], phase ^ 1);
#ifdef DBG_X
        if (lane == 0 && !xt0) { XST(16) }
#endif
        const u32 dst0 = smem_u32(rg.base + stage * G.stage) + pk * KSTEP_BYTES;
        const int kofs = s * pk * 64 + q * 8;
#ifdef M3X_TOKREG
        if (np <= 32) {
#pragma unroll
          for (int m = 0; m < 8; m++) {
            const int r = r0 + 4 * m;
            if (r < nb) {
              const u16* src = xr[m] + s * pk * 64;
              const u32 dst = dst0 + r * 128 + ((q ^ (r & 7)) << 4);
              cp_async16(dst, src);
              cp_async16(dst + np * 128, src + 64);
              if (pk == 4) {
                cp_async16(dst + 2 * np * 128, src + 128);
                cp_async16(dst + 3 * np * 128, src + 192);
              }
            }
          }
        } else
#endif
        for (int r = r0; r < nb; r += 4) {
          const u16* src = A.x + (size_t)R.tok[pbase + r] * HID + kofs;
          const u32 dst = dst0 + r * 128 + ((q ^ (r & 7)) << 4);
#ifdef DBG_X
          if (lane == 0 && !xt0 && r == r0) { XST(19) }
#endif
          cp_async16(dst, src);
#ifdef DBG_X
          if (lane == 0 && !xt0 && r == r0) { XST(20) }
#endif
          cp_async16(dst + np * 128, src + 64);
          if (pk == 4) {
            cp_async16(dst + 2 * np * 128, src + 128);
            cp_async16(dst + 3 * np * 128, src + 192);
          }
        }
#ifdef DBG_X
        if (lane == 0 && !xt0) { XST(17) }
#endif
        cp_async_arrive(&rg.full[stage]);
#ifdef M3X_TFIRST
        if (!xsr) { __syncwarp(); if (lane == 0) mbar_arrive(&sh.xs_ready); xsr = true; }
#endif
#ifdef DBG_X
        if (lane == 0 && !xt0) { xt0 = 1; XST(5) }
#endif
        if (++stage == G.nst) { stage = 0; phase ^= 1; }
      }
      continue;
    }
    if (ph == 1 && e != ready_e) {
      if (lane == 0) wait_count(done_of(A, sh) + e, (u32)(tiles(0) * SC.nb[i] * NWG));
      __syncwarp();
      ready_e = e;
    }
    // one TMA per ring slot (box rows = the unit's padded token count; the MMAs read no further) + 31 arrivals
    const TMap* tm = &A.tm[ph == 0 ? tm_xs_can(kc, np) : tm_i_can(kc, np)];
    const u32 bytes = (u32)(np * 128 * pk);
    for (int s = s0 * sp; s < s1 * sp; s++) {
      mbar_wait_sleep(&EMPTY_T[stage], phase ^ 1);
      if (lane == 0) {
        mbar_expect_tx(&rg.full[stage], bytes);
        tma_3d(smem_u32(rg.base + stage * G.stage) + pk * KSTEP_BYTES, tm, 0, pbase, s * pk, &rg.full[stage]);
      } else {
        mbar_arrive(&rg.full[stage]);
      }
      if (++stage == G.nst) { stage = 0; phase ^= 1; }
    }
  }
}

// ---------------------------------------------------------------- decode mode
#ifdef DBG_LITE
__shared__ long long s_dd[16];  // thread 0: [0] full waits, [1] epi-slot waits, [2] token waits, [3] units, [4] switches
#define DD_ADD(k, v) if (threadIdx.x == 0) s_dd[k] += (v);
#define DD_CLK(x) const long long x = clock64();
#else
#define DD_ADD(k, v)
#define DD_CLK(x)
#endif
// Segments as in the stream-K schedule (phase 0 of groups A, B, then phase 1 of A, B), but every unit (expert i,
// 32-row slab j) is whole: CTA c takes units [c U / G, (c + 1) U / G) of each segment.
DEV void compute_sched_dec(const Routing& R, Sched& SC, int cta, int G) {
  if (threadIdx.x >= 32) return;
  const int lane = threadIdx.x, na = R.nact, ig = (na + 1) / 2;
  int u0[NSEG], cnt[NSEG], lo[NSEG], start[NSEG], np = 0;
#pragma unroll
  for (int seg = 0; seg < NSEG; seg++) {
    lo[seg] = (seg & 1) ? ig : 0;
    const int U = ((seg & 1) ? na - ig : ig) * dunits(seg_ph(seg));
    u0[seg] = cta * U / G;
    cnt[seg] = (cta + 1) * U / G - u0[seg];
    start[seg] = np;
    np += cnt[seg];
  }
  for (int k = lane; k < np; k += 32) {
    int seg = 0;
#pragma unroll
    for (int q = 1; q < NSEG; q++) seg += k >= start[q];
    const int ph = seg_ph(seg), u = sel(u0, seg) + k - sel(start, seg), lg = ph == 0 ? 8 : 7;  // log2 dunits
    Piece p;
    p.i = (unsigned char)(sel(lo, seg) + (u >> lg)); p.j = (unsigned short)(u & ((1 << lg) - 1));
    p.b = 0; p.s0 = 0; p.s1 = DSTAGES; p.seg = (unsigned char)seg; p.pad = 0;
    SC.pc[k] = p;
  }
  if (lane == 0) { SC.np = np; SC.S = DSTAGES; SC.igrp = ig; }
}

DEV void produce_weights_dec(const MainArgs& A, Shared& sh, const Ring& rg) {
  const Routing& R = sh.R;
  const Sched& SC = sh.SC;
  const u64 pol = policy_evict_first();
  int stage = 0;
  u32 phase = 0;
  for (int k = 0; k < SC.np; k++) {
    const Piece pc = SC.pc[k];
    const int ph = seg_ph(pc.seg);
    const size_t ub = (size_t)KCHUNKS * DCH;
    const u8* src = (ph == 0 ? A.w13d : A.w2d) + ((size_t)(A.ls + R.act[pc.i]) * dunits(ph) + pc.j) * ub;
    for (int s = 0; s < DSTAGES; s++) {
      mbar_wait_sleep(&rg.empty[stage], phase ^ 1);
      mbar_expect_tx(&rg.full[stage], DSTAGE);
      tma_1d(smem_u32(rg.base + stage * DSTAGE), src + (size_t)s * DSTAGE, DSTAGE, &rg.full[stage], pol);
      if (++stage == rg.G.nst) { stage = 0; phase ^= 1; }
    }
  }
}

// The token rows of the (phase, expert) of each run of units, all of K, into a resident buffer: [atom][row][128 B],
// 16-B piece q of row r at q ^ r % 8. Buffers alternate when two fit; a buffer is refilled once the consumers have
// released it. Phase-1 rows wait for the expert's phase 0.
DEV void produce_tokens_dec(const MainArgs& A, Shared& sh, const Ring& rg) {
  const Routing& R = sh.R;
  const Sched& SC = sh.SC;
  const int lane = threadIdx.x % 32, q = lane & 7;
  if (lane == 0) mbar_arrive(&sh.xs_ready);
  int nsw = 0, cur = -1;
  for (int k = 0; k < SC.np; k++) {
    const Piece pc = SC.pc[k];
    const int ph = seg_ph(pc.seg), i = pc.i, e = R.act[i], key = 2 * i + ph;
    if (key == cur) continue;
    cur = key;
    const int b = nsw % rg.ntb;
    if (nsw >= rg.ntb) mbar_wait_sleep(&sh.tempty[b], (nsw / rg.ntb - 1) & 1);
    if (ph == 1) {
      if (lane == 0) wait_count(A.done0 + e, (u32)dunits(0));
      __syncwarp();
    }
    const int nb = blk_n(R, i, 0), pbase = R.off[e];
    const u32 dst0 = smem_u32(rg.tok + b * rg.tokb);
    if (ph == 0) {
      // from the resident x rows (loaded before the ranking): 16-B pieces into the swizzled [atom][row][128 B] layout
      if (nsw == 0) asm volatile("cp.async.wait_all;" ::: "memory");
      const u32 xres = smem_u32(rg.tok + rg.ntb * rg.tokb);
      for (int r = 0; r < nb; r++) {
        const u32 src = xres + (u32)R.tok[pbase + r] * DTOK + q * 16;
        const u32 dst = dst0 + r * 128 + ((q ^ (r & 7)) << 4);
        for (int m = lane >> 3; m < KCHUNKS; m += 4) sts128u(dst + m * nb * 128, lds128u(src + m * 128));
      }
      __syncwarp();
      mbar_arrive(&sh.tfull[b]);
      nsw++;
      continue;
    }
    for (int r = 0; r < nb; r++) {
      const u16* src = (ph == 0 ? A.x + (size_t)R.tok[pbase + r] * HID : A.inter + (size_t)(pbase + r) * INTER) + q * 8;
      const u32 dst = dst0 + r * 128 + ((q ^ (r & 7)) << 4);
      for (int m = lane >> 3; m < KCHUNKS; m += 4) cp_async16(dst + m * nb * 128, src + m * 64);
    }
    cp_async_arrive(&sh.tfull[b]);
    nsw++;
  }
}

// One unit: warp (wg, w) takes row group r = w % 2 of the slab and K group kq = 2 wg + w / 2 (chunks 4 kq .. +3 of
// every stage); its 16 x N accumulators go to its warpgroup's epilogue slot.
template <int N>
DEV void run_unit_dec(Shared& sh, const Ring& rg, int& stage, u32& phase, int& ei, u32 tokaddr, int nb, int seg, int i,
                      int j) {
  const int tid = threadIdx.x % 128, wg = threadIdx.x / 128, w = tid / 32, lane = tid % 32, g = lane / 4;
  const int r = w & 1, kq = 2 * wg + (w >> 1);
  constexpr int NAV[3] = {NACC_V};
  constexpr int NA = NAV[N == 8 ? 0 : N == 16 ? 1 : 2];
  float accs[NA][N / 2];
#pragma unroll
  for (int x = 0; x < NA; x++)
#pragma unroll
    for (int k = 0; k < N / 2; k++) accs[x][k] = 0.f;
  const u32 a_off = (u32)(4 * kq * DCH + r * 512 + lane * 16), s_off = (u32)(4 * kq * DCH + 1024 + r * 64 + g * 8);
  const u32 m16 = blockDim.x / (NTHREADS / 16);
  const int r8 = lane & 7, q8 = lane >> 3;
  // ldmatrix row of each n8 block (rows past nb repeat the last one: their columns are not used)
  u32 rowa[N / 8], o0[N / 8], o1[N / 8];
#pragma unroll
  for (int nbk = 0; nbk < N / 8; nbk++) {
    const int row = min(8 * nbk + r8, nb - 1);
    rowa[nbk] = tokaddr + (u32)(4 * kq * nb + row) * 128;
    o0[nbk] = (u32)((q8 ^ (row & 7)) << 4);
    o1[nbk] = (u32)(((4 + q8) ^ (row & 7)) << 4);
  }
  u32 ra0[16];
#pragma unroll 1
  for (int s = 0; s < DSTAGES; s++) {
    DD_CLK(cw0)
#ifdef DBG_LITE
    if (s == 0 && threadIdx.x == 0 && s_dd[6]) s_dd[5] += cw0 - s_dd[6];
#endif
    mbar_wait(&rg.full[stage], phase);
    DD_ADD(0, clock64() - cw0)
    const u32 sA = smem_u32(rg.base + stage * DSTAGE);
    uint4 qv[4];
    uint2 sv[4];
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      qv[kk] = lds128(sA + kk * DCH + a_off);
      sv[kk] = lds64(sA + kk * DCH + s_off);
    }
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      dequant_word(qv[kk].x, __byte_perm(sv[kk].x, 0, 0x4240), m16, ra0 + 0);
      dequant_word(qv[kk].y, __byte_perm(sv[kk].x, 0, 0x4341), m16, ra0 + 4);
      dequant_word(qv[kk].z, __byte_perm(sv[kk].y, 0, 0x4240), m16, ra0 + 8);
      dequant_word(qv[kk].w, __byte_perm(sv[kk].y, 0, 0x4341), m16, ra0 + 12);
      const u32 ab = (u32)((s * DSTAGE_CH + kk) * nb * 128);  // atom 16 s + 4 kq + kk (4 kq is in rowa)
      u32 bfr[N / 8][8];
#pragma unroll
      for (int nbk = 0; nbk < N / 8; nbk++) {
        ldsm_x4(rowa[nbk] + ab + o0[nbk], bfr[nbk][0], bfr[nbk][1], bfr[nbk][2], bfr[nbk][3]);
        ldsm_x4(rowa[nbk] + ab + o1[nbk], bfr[nbk][4], bfr[nbk][5], bfr[nbk][6], bfr[nbk][7]);
      }
#pragma unroll
      for (int k = 0; k < 4; k++)
#pragma unroll
        for (int nbk = 0; nbk < N / 8; nbk++) mma16816(accs[k % NA] + 4 * nbk, ra0 + 4 * k, bfr[nbk][2 * k], bfr[nbk][2 * k + 1]);
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&rg.empty[stage]);
    if (++stage == rg.G.nst) { stage = 0; phase ^= 1; }
  }
#ifdef DBG_LITE
  if (threadIdx.x == 0) s_dd[6] = clock64();
#endif
  float* acc = accs[0];
#pragma unroll
  for (int x = 1; x < NA; x++)
#pragma unroll
    for (int k = 0; k < N / 2; k++) acc[k] += accs[x][k];
  EpiQueue& eq = sh.eq[wg];
  const int slot = ei % EPI_SLOTS_DEC;
  DD_CLK(ce0)
  mbar_wait(&eq.empty[slot], ((ei / EPI_SLOTS_DEC) & 1) ^ 1);
  DD_ADD(1, clock64() - ce0) DD_ADD(3, 1)
  float* v = eq.s[slot].v;
#pragma unroll
  for (int k = 0; k < N / 2; k += 4) *(float4*)(v + k * 128 + tid * 4) = make_float4(acc[k], acc[k + 1], acc[k + 2], acc[k + 3]);
  if (tid == 0) {
    EpiSlot& m = eq.s[slot];
    m.seg = seg; m.i = i; m.j = j; m.b = 0; m.s0 = 0; m.s1 = DSTAGES;
  }
  mbar_arrive(&eq.full[slot]);
  ei++;
}

// Epilogue of one unit by one warp: sum the 4 K groups (2 warps of each warpgroup's slot), then as epi_process.
DEV void epi_dec(const MainArgs& A, const Shared& sh, const EpiSlot& m, const float* v1, int lane, int nxt) {
  const Routing& R = sh.R;
  const int ph = seg_ph(m.seg), e = R.act[m.i], nb = blk_n(R, m.i, 0), pbase = R.off[e];
  const int t64 = m.j >> 1, p = m.j & 1;
  const float* v0 = m.v;
  // accumulator k of lane ln of row group r: warps r and 2 + r of both warpgroups
  auto part = [&](int r, int ln, int k) {
    const int x = (k >> 2) * 512 + ln * 4 + (k & 3) + r * 128;
    return (v0[x] + v0[x + 256]) + (v1[x] + v1[x + 256]);
  };
  if (ph == 0) {
    const float gs = A.gs13[A.ls + e];
    for (int it = lane; it < 16 * nb; it += 32) {
      const int col = it >> 4, r = (it >> 3) & 1, gg = it & 7;
      const int k = 4 * (col >> 3) + (col & 1), ln = gg * 4 + ((col & 7) >> 1);
      const float gate = part(r, ln, k) * gs, up = part(r, ln, k + 2) * gs;
      A.inter[(size_t)(pbase + col) * INTER + 32 * t64 + 8 * (2 * p + r) + gg] = f2bf(silu(gate) * up);
    }
    // count this warp's run of the expert's units once, after its last one (nxt: this warp's next unit, if any)
    int run = 1;
    for (int k = nxt - 4; k >= 0; k -= 2) {  // this warp's earlier units, back to its last flush
      const Piece& pp = sh.SC.pc[k];
      if (pp.i != m.i || seg_ph(pp.seg) != 0) break;
      run++;
    }
    const bool flush = nxt >= sh.SC.np || sh.SC.pc[nxt].i != m.i || seg_ph(sh.SC.pc[nxt].seg) != 0;
    __syncwarp();
    if (lane == 0 && flush) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"(A.done0 + e), "r"(run) : "memory");
    }
  } else {
    const float gs = A.gs2[A.ls + e];
    if (lane < 2 * nb) {
      const int col = lane >> 1, r = lane & 1, w = 2 * p + r, chA = 64 * t64 + 16 * w;
      const int k = 4 * (col >> 3) + (col & 1), t = (col & 7) >> 1;
      float y[16], wn[16], ss = 0.f;
#pragma unroll
      for (int x = 0; x < 4; x++) *(float4*)(wn + 4 * x) = __ldg((const float4*)(A.pnw1 + chA) + x);
#pragma unroll
      for (int gg = 0; gg < 8; gg++) {
        y[gg] = part(r, gg * 4 + t, k) * (wn[gg] * gs);
        y[8 + gg] = part(r, gg * 4 + t, k + 2) * (wn[8 + gg] * gs);
      }
#pragma unroll
      for (int x = 0; x < 16; x++) ss += y[x] * y[x];
      float4* yr = (float4*)(A.ybuf + (size_t)(pbase + col) * HID + chA);
      yr[0] = make_float4(y[0], y[1], y[2], y[3]);
      yr[1] = make_float4(y[4], y[5], y[6], y[7]);
      yr[2] = make_float4(y[8], y[9], y[10], y[11]);
      yr[3] = make_float4(y[12], y[13], y[14], y[15]);
      A.ssqp[(size_t)(pbase + col) * SSQ_PARTS + t64 * 4 + w] = ss;
    }
  }
}

// epilogue warp x takes units x, x + 2, ...: slot x of both warpgroups' queues
static_assert(EPI_SLOTS_DEC == 2, "decode mode: one slot per epilogue warp");
DEV void epilogue_loop_dec(const MainArgs& A, Shared& sh, int x) {
  const int lane = threadIdx.x % 32;
  for (int n = 0;; n++) {
    mbar_wait_sleep(&sh.eq[0].full[x], n & 1);
    mbar_wait_sleep(&sh.eq[1].full[x], n & 1);
    const EpiSlot& m = sh.eq[0].s[x];
    const bool end = m.s0 < 0;
    if (!end) epi_dec(A, sh, m, sh.eq[1].s[x].v, lane, 2 * n + x + 2);
    __syncwarp();
    if (lane == 0) { mbar_arrive(&sh.eq[0].empty[x]); mbar_arrive(&sh.eq[1].empty[x]); }
    if (end) break;
  }
}

// end markers for both epilogue warps, wait until both have drained, then count this warpgroup as done
DEV void epi_end_dec(const MainArgs& A, Shared& sh, int ei) {
  EpiQueue& q = sh.eq[threadIdx.x / 128];
  for (int x = 0; x < 2; x++, ei++) {
    const int slot = ei % EPI_SLOTS_DEC;
    mbar_wait(&q.empty[slot], ((ei / EPI_SLOTS_DEC) & 1) ^ 1);
    if (threadIdx.x % 128 == 0) q.s[slot].s0 = -1;
    mbar_arrive(&q.full[slot]);
  }
  for (int x = 1; x <= 2; x++) mbar_wait(&q.empty[(ei - x) % EPI_SLOTS_DEC], ((ei - x) / EPI_SLOTS_DEC) & 1);
  if (threadIdx.x / 128 == 0) named_bar<1, 128>(); else named_bar<2, 128>();
  if (threadIdx.x % 128 == 0) signal_add(A.done0 + MAX_E + 1);
}

DEV void consume_dec(const MainArgs& A, Shared& sh, const Ring& rg) {
  const Sched& SC = sh.SC;
  const Routing& R = sh.R;
  const int lane = threadIdx.x % 32;
  int stage = 0, ei = 0, nsw = 0, cur = -1, tb = 0;
  u32 phase = 0;
#ifdef DBG_LITE
  if (threadIdx.x == 0) for (int q = 0; q < 16; q++) s_dd[q] = 0;
  const long long cl0 = clock64();
#endif
  for (int k = 0; k < SC.np; k++) {
    const Piece pc = SC.pc[k];
    const int ph = seg_ph(pc.seg), i = pc.i, nb = blk_n(R, i, 0), key = 2 * i + ph;
    if (key != cur) {
      if (nsw > 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(&sh.tempty[(nsw - 1) % rg.ntb]);
      }
      tb = nsw % rg.ntb;
      DD_CLK(ct0)
      mbar_wait(&sh.tfull[tb], (nsw / rg.ntb) & 1);
      DD_ADD(2, clock64() - ct0) DD_ADD(4, 1)
#ifdef DBG_LITE
      if (threadIdx.x == 0 && nsw < 8) s_dd[8 + nsw] = clock64() - ct0;
#endif
#ifdef DBG_LITE
      if (threadIdx.x == 0 && k > 0 && SC.pc[k - 1].seg != pc.seg) g_dbg[blockIdx.x][pc.seg == 1 ? 16 : pc.seg == 2 ? 4 : 22] = gtime();
#endif
      nsw++;
      cur = key;
    }
    const u32 tokaddr = smem_u32(rg.tok + tb * rg.tokb);
    if (nb <= 8) run_unit_dec<8>(sh, rg, stage, phase, ei, tokaddr, nb, pc.seg, i, pc.j);
    else run_unit_dec<16>(sh, rg, stage, phase, ei, tokaddr, nb, pc.seg, i, pc.j);
  }
#ifdef DBG_LITE
  if (threadIdx.x == 0) {
    for (int q = 0; q < 5; q++) g_dbg[blockIdx.x][13 + q] = s_dd[q];
    g_dbg[blockIdx.x][19] = s_dd[5];
    g_dbg[blockIdx.x][20] = s_dd[8] | (s_dd[9] << 16) | (s_dd[10] << 32) | (s_dd[11] << 48);
    g_dbg[blockIdx.x][18] = clock64() - cl0;
    g_dbg[blockIdx.x][8] = gtime();
  }
#endif
  epi_end_dec(A, sh, ei);
}

// ---------------------------------------------------------------- combine (inside moe_main)
// out[t] = sum_k g * y[p] * rsqrt(sum(ssqp[p]) / H + eps), tokens split across CTAs; the 256 consumer threads
// of a CTA handle one token at a time (warp k reduces slot k's partial sums of squares).
constexpr float POST_EPS = 1e-8f;
#if SS_ATOMIC >= 2
// the reference's final-pass split: CTA c < 4 M combines columns [1024 (c % 4), +1024) of token c / 4; thread = 4
// columns; every route's y slice and norm scalar are loaded together (one L2 round trip)
DEV void combine_split4(const MainArgs& A, Shared& sh) {
  if ((int)blockIdx.x >= 4 * A.M) return;
  const int t = blockIdx.x / 4, c0 = (blockIdx.x % 4) * 1024 + threadIdx.x * 4;
  float4 y[TOPK];
  float s[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; k++) {
    const int p = sh.R.cpos[0][k];
    y[k] = p >= 0 ? __ldcg((const float4*)(A.ybuf + (size_t)p * HID + c0)) : make_float4(0.f, 0.f, 0.f, 0.f);
    s[k] = p >= 0 ? ssq_get(sh.ssb, p) : 0.f;
  }
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < TOPK; k++) {
    if (sh.R.cpos[0][k] < 0) continue;
    const float rk = sh.R.ctw[0][k] * rsqrtf(s[k] * (1.f / HID) + POST_EPS);
    acc[0] += rk * y[k].x; acc[1] += rk * y[k].y;
    acc[2] += rk * y[k].z; acc[3] += rk * y[k].w;
  }
  *(uint2*)(A.out + (size_t)t * HID + c0) =
      make_uint2((u32)f2bf(acc[0]) | ((u32)f2bf(acc[1]) << 16), (u32)f2bf(acc[2]) | ((u32)f2bf(acc[3]) << 16));
}
#endif
#ifdef OPT_CW
// (opt/bs32) the split combine as one out-of-line copy, called once early with dry = 1 (all memory accesses predicated
// off) so its instructions are fetched from HBM while the stream starts instead of after the grid barrier (the judge
// flushes L2 before every replay: code executed only at the end is cold)
__device__ __noinline__ void combine_split4_ni(const float* __restrict__ ybuf, const float* __restrict__ ssb, u16* __restrict__ out,
                                               const short* cpos, const float* ctw, int M, int dry) {
  const bool act = !dry && (int)blockIdx.x < 4 * M;
  const int t = blockIdx.x / 4, c0 = (blockIdx.x % 4) * 1024 + threadIdx.x * 4;
  float4 y[TOPK];
  float s[TOPK];
  int pp[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; k++) {
    pp[k] = act ? (int)cpos[k] : -1;
    y[k] = pp[k] >= 0 ? __ldcg((const float4*)(ybuf + (size_t)pp[k] * HID + c0)) : make_float4(0.f, 0.f, 0.f, 0.f);
    s[k] = pp[k] >= 0 ? ssq_get(ssb, pp[k]) : 0.f;
  }
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < TOPK; k++) {
    const float rk = pp[k] >= 0 ? ctw[k] * rsqrtf(s[k] * (1.f / HID) + POST_EPS) : 0.f;
    acc[0] += rk * y[k].x; acc[1] += rk * y[k].y;
    acc[2] += rk * y[k].z; acc[3] += rk * y[k].w;
  }
  if (act)
    *(uint2*)(out + (size_t)t * HID + c0) =
        make_uint2((u32)f2bf(acc[0]) | ((u32)f2bf(acc[1]) << 16), (u32)f2bf(acc[2]) | ((u32)f2bf(acc[3]) << 16));
}
#endif
DEV void combine_tokens(const MainArgs& A, Shared& sh) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, c0 = threadIdx.x * 16;
  const int ntok = (int)blockIdx.x < A.M ? (A.M - 1 - (int)blockIdx.x) / (int)gridDim.x + 1 : 0;
  // the first token's expert outputs are loaded before (and independent of) the norm factors
  float4 y[TOPK][4];
#define LOAD_Y(tk)                                                              \
  _Pragma("unroll") for (int k = 0; k < TOPK; k++) {                            \
    const int p = sh.R.cpos[tk][k];                                             \
    const float4* src = (const float4*)(A.ybuf + (size_t)max(p, 0) * HID + c0); \
    _Pragma("unroll") for (int q = 0; q < 4; q++)                               \
      y[k][q] = p >= 0 ? __ldcg(src + q) : make_float4(0.f, 0.f, 0.f, 0.f);     \
  }
  if (ntok > 0) { LOAD_Y(0) }
  // per-slot norm factors of all this CTA's tokens first: warp w reduces slots w, w + NCW, ... (loads issued together)
  for (int s0 = warp; s0 < ntok * TOPK; s0 += 2 * NCW) {
    float sum[2] = {0.f, 0.f};
    int pp[2];
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int sl = s0 + h * NCW;
      pp[h] = sl < ntok * TOPK ? sh.R.cpos[sl / TOPK][sl % TOPK] : -1;
#if SS_ATOMIC == 3
      if (A.direct) { if (pp[h] >= 0 && lane == 0) sum[h] = __ldcg(sh.ssb + pp[h]); }
      else if (pp[h] >= 0) {
        const float4* q = (const float4*)(A.ssqp + (size_t)pp[h] * SSQ_PARTS);
#pragma unroll
        for (int k = 0; k < SSQ_PARTS / 128; k++) {
          const float4 v = __ldcg(q + k * 32 + lane);
          sum[h] += (v.x + v.y) + (v.z + v.w);
        }
      }
#elif SS_ATOMIC == 2
      if (pp[h] >= 0 && lane == 0) sum[h] = ssq_get(sh.ssb, pp[h]);
#elif SS_ATOMIC
      // one scalar per route; this CTA is its only reader: zero it for the next launch (lane 0 reads and zeroes)
      if (pp[h] >= 0 && lane == 0) { sum[h] = __ldcg(A.ssqp + pp[h]); A.ssqp[pp[h]] = 0.f; }
#else
      if (pp[h] >= 0) {
        const float4* q = (const float4*)(A.ssqp + (size_t)pp[h] * SSQ_PARTS);
#pragma unroll
        for (int k = 0; k < SSQ_PARTS / 128; k++) {
          const float4 v = __ldcg(q + k * 32 + lane);
          sum[h] += (v.x + v.y) + (v.z + v.w);
        }
      }
#endif
    }
#pragma unroll
    for (int h = 0; h < 2; h++) {
      float v = sum[h];
#if !SS_ATOMIC
#pragma unroll
      for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
#elif SS_ATOMIC == 3
      if (!A.direct)
#pragma unroll
        for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
#endif
      const int sl = s0 + h * NCW;
      if (lane == 0 && sl < ntok * TOPK) {
        sh.cr[sl / TOPK][sl % TOPK] = pp[h] >= 0 ? sh.R.ctw[sl / TOPK][sl % TOPK] * rsqrtf(v * (1.f / HID) + POST_EPS) : 0.f;
      }
    }
  }
  named_bar<3, 32 * NCW>();
  for (int tk = 0; tk < ntok; tk++) {
    const int t = blockIdx.x + gridDim.x * tk;
    if (tk > 0) { LOAD_Y(tk) }
    float acc[16];
#pragma unroll
    for (int k = 0; k < 16; k++) acc[k] = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; k++) {
      if (sh.R.cpos[tk][k] < 0) continue;
      const float rk = sh.cr[tk][k];
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const float w[4] = {y[k][q].x, y[k][q].y, y[k][q].z, y[k][q].w};
#pragma unroll
        for (int x = 0; x < 4; x++) acc[4 * q + x] += rk * w[x];
      }
    }
    u32 pk[8];
#pragma unroll
    for (int k = 0; k < 8; k++) pk[k] = (u32)f2bf(acc[2 * k]) | ((u32)f2bf(acc[2 * k + 1]) << 16);
    uint4* o = (uint4*)(A.out + (size_t)t * HID + c0);
    o[0] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
    o[1] = make_uint4(pk[4], pk[5], pk[6], pk[7]);
  }
#undef LOAD_Y
}

// Decode mode (M <= 4, G a multiple of M): every CTA combines 32-channel slices of token blockIdx % M, so the
// tail is one round of loads in every CTA instead of a whole token in one. Warp k handles top-k slot k; the
// slots are summed in order through shared memory (scratch: 8 x 32 floats).
DEV void combine_dec(const MainArgs& A, const Shared& sh, float* scratch) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, M = A.M, G = gridDim.x, t = blockIdx.x % M;
  const int p = sh.R.cpos[0][warp];
  constexpr int SL = HID / 32;
  const int part0 = blockIdx.x;  // first slice: its expert outputs load before (and independent of) the norm factors
  const float y0 = p >= 0 && part0 < M * SL ? __ldcg(A.ybuf + (size_t)p * HID + (part0 / M) * 32 + lane) : 0.f;
  float f = 0.f;
  if (p >= 0) {
    const float4* q = (const float4*)(A.ssqp + (size_t)p * SSQ_PARTS);
    float v = 0.f;
#pragma unroll
    for (int k = 0; k < SSQ_PARTS / 128; k++) {
      const float4 x = __ldcg(q + k * 32 + lane);
      v += (x.x + x.y) + (x.z + x.w);
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    f = sh.R.ctw[0][warp] * rsqrtf(v * (1.f / HID) + POST_EPS);
  }
  for (int part = part0; part < M * SL; part += G) {
    const float y = part == part0 ? y0 : p >= 0 ? __ldcg(A.ybuf + (size_t)p * HID + (part / M) * 32 + lane) : 0.f;
    scratch[warp * 32 + lane] = f * y;
    named_bar<3, 32 * NCW>();
    if (warp == 0) {
      float o = 0.f;
#pragma unroll
      for (int k = 0; k < TOPK; k++) o += scratch[k * 32 + lane];
      A.out[(size_t)t * HID + (part / M) * 32 + lane] = f2bf(o);
    }
    named_bar<3, 32 * NCW>();
  }
}
static_assert(NCW == TOPK, "combine_dec: one warp per top-k slot");

// Stream-K: the schedule takes ~1.7 us after the routing. Meanwhile prefetch into L2 the first 2 stages of this
// CTA's segment-0 share as it would be with equal expert costs, so its first weight loads do not wait for HBM.
// A wrong guess (unequal token counts) only costs 37 KB of otherwise idle HBM time.
DEV void prefetch_first(const MainArgs& A, const Routing& R) {
  const int na = R.nact;
  if (na == 0) return;
  const int ig = (na + 1) / 2, S = KCHUNKS / 4;
  const u32 X = (u32)blockIdx.x * (u32)(ig * tiles(0) * S) / gridDim.x;  // first stage of the share, all nb = 1
  const int u = (int)(X / S), s = (int)(X % S), i = u / tiles(0), j = u % tiles(0);
  const u8* src = A.w13 + ((size_t)(A.ls + R.act[i]) * tiles(0) + j) * KCHUNKS * KSTEP_BYTES + (size_t)s * 4 * KSTEP_BYTES;
#ifndef PF_STAGES
#define PF_STAGES 2
#endif
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(PF_STAGES * 4 * KSTEP_BYTES) : "memory");
}

// Decode mode: the first unit of this CTA's segment-0 share is unit cta * U / G of expert act[0] (or act[1]):
// prefetch its first stages into L2 before the schedule is computed
DEV void prefetch_first_dec(const MainArgs& A, const Routing& R) {
  const int na = R.nact;
  if (na == 0) return;
  const int ig = (na + 1) / 2, U = ig * dunits(0);
  const int u0 = (int)((u32)blockIdx.x * (u32)U / gridDim.x), i = u0 / dunits(0), j = u0 % dunits(0);
  const u8* src = A.w13d + ((size_t)(A.ls + R.act[i]) * dunits(0) + j) * ((size_t)KCHUNKS * DCH);
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(PF_STAGES * DSTAGE) : "memory");
}

// ---------------------------------------------------------------- main kernel
#ifndef CTAS_PER_SM
#define CTAS_PER_SM 1
#endif
// at most 160 registers (the wgmma path for N = 48 / 64 needs ~150; capping lower spills into the mma.sync
// paths): a moe_gather CTA (128 threads x 32) still fits beside this one
#ifndef MAXNREG
#define MAXNREG 160
#endif
// DEC: decode mode (moe_dec, launched for small M: at most 8 tokens per expert); the stream-K kernel (moe_main)
// is compiled without it
#ifdef PLACEBO
DEV void placebo_block(const MainArgs& A) {
  if (A.M < 0) {  // never true
    float v = (float)threadIdx.x;
#pragma unroll
    for (int k = 0; k < PLACEBO_N; k++) v = __sinf(v) * 1.0001f + (float)k;
    A.out[threadIdx.x] = (u16)__float_as_uint(v);
  }
}
#endif
template <bool DEC> DEV void moe_body(const MainArgs& A, int ring_bytes) {
  extern __shared__ __align__(1024) char smem_raw[];
  // aligned by pointer arithmetic on the __shared__ array (not through an integer): everything derived from it
  // keeps the shared address space, so the struct accesses compile to LDS / STS / ATOMS instead of generic ops
  char* ring = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  u64* full = (u64*)(ring + ring_bytes);
  u64* empty = full + MAX_STAGES;
  Shared& sh = *(Shared*)(empty + MAX_STAGES);

  TSTAMP(0)
  XST0(0)
#if defined(PLACEBO) && PLACEBO == 1
  placebo_block(A);
#endif
#ifdef OPT_FRONT
  // (opt/bs32) direct mode, M * 8 <= 352: flat index threadIdx.x's expert id (and its weight if this CTA combines its
  // token) load first; the mbarriers are initialized before the routing (they do not depend on it), so warp 0 can
  // issue the first stages as soon as it has the schedule
  const bool fr = !DEC && A.direct && A.M * TOPK <= 32 * (NWARPS - 1) && 4 * A.M <= (int)gridDim.x;
  int fid = -1;
  float fw = 0.f;
  bool fmine = false;
  if (fr && (int)threadIdx.x < A.M * TOPK) {
    fid = __ldg(A.ids + threadIdx.x);
#if SS_ATOMIC >= 2
    fmine = (int)(threadIdx.x / TOPK) == (int)blockIdx.x / 4;
#else
    fmine = (int)(threadIdx.x / TOPK) % (int)gridDim.x == (int)blockIdx.x;  // (m3s-fix) partial carries
#endif
    if (fmine) fw = __ldg(A.topw + threadIdx.x);
  }
  if (fr && threadIdx.x == 32) {
    for (int s = 0; s < MAX_STAGES; s++) { mbar_init(&full[s], 33); mbar_init(&empty[s], NCW); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
#endif
#ifdef OPT_GEN
  // (opt/bs32) the routing's ids loads go out before the generation word's load: one cold global latency, not two
  int4 idv = make_int4(0, 0, 0, 0);
  if (!DEC && (int)threadIdx.x < A.M * TOPK / 4) idv = __ldg((const int4*)A.ids + threadIdx.x);
#endif
#if SS_ATOMIC >= 2
  if (!DEC && (SS_ATOMIC == 2 || A.direct)) {  // this launch's sum-of-squares copy; zero the other one for the next launch
#if M3X_SSFIX
    // (m3s-fix) [2][4096] int64 accumulators: 8192 floats per copy, the generation word at [16384]
    const int gen = *(volatile const int*)(A.ssqp + M3X_SSGEN);
    if (threadIdx.x == 0) sh.ssb = A.ssqp + 8192 * (gen & 1);
    char* other = (char*)(A.ssqp + 8192 * ((gen & 1) ^ 1));
    for (int i = blockIdx.x * NTHREADS + threadIdx.x; i < 8192; i += gridDim.x * NTHREADS) ((float*)other)[i] = 0.f;
#else
    const int gen = *(volatile const int*)(A.ssqp + 8192);
    if (threadIdx.x == 0) sh.ssb = A.ssqp + 4096 * (gen & 1);
    float* other = A.ssqp + 4096 * ((gen & 1) ^ 1);
    for (int i = blockIdx.x * NTHREADS + threadIdx.x; i < 4096; i += gridDim.x * NTHREADS) other[i] = 0.f;
#endif
#if defined(OPT_END) && SS_ATOMIC == 2
    if (blockIdx.x == gridDim.x - 1 && threadIdx.x < DONE0_WORDS) A.done0[DONE_DW * ((gen & 1) ^ 1) + threadIdx.x] = 0;
#endif
  }
#endif
#ifdef M3X_TLB
  // (bs32 study) the token producer's SM touches x once at entry (one load per lane over x's extent), so the
  // translation for x is warm when the first stage's cp.asyncs issue (they took ~2 us to issue cold)
  if (!DEC && A.direct && threadIdx.x / 32 == NCW + 1) {
    const char* xb = (const char*)A.x;
    const size_t span = (size_t)A.M * HID * 2;
    u32 v;
    asm volatile("ld.global.relaxed.gpu.u32 %0, [%1];" : "=r"(v) : "l"(xb + ((span * (threadIdx.x % 32)) / 32 & ~(size_t)127)) : "memory");
    (void)v;
  }
#endif
#ifdef M3X_XPF
  if (!DEC && A.direct)
    for (int li = blockIdx.x * NTHREADS + threadIdx.x; li < A.M * (HID * 2 / 128); li += gridDim.x * NTHREADS)
      asm volatile("prefetch.global.L2 [%0];" ::"l"((const char*)A.x + (size_t)li * 128));
#endif
#ifdef DBG_Y
  if (threadIdx.x < 4) s_yep[threadIdx.x / 2][threadIdx.x % 2] = 0;
#endif
#ifdef OPT_FRONT
  if (fr) route_rank_front(sh.R, A, fid, fw, fmine); else
#endif
#ifdef OPT_GEN
  if (!DEC) compute_routing(sh.R, A.ids, A.M, A.ls, A.lc, idv, true); else
#endif
  compute_routing(sh.R, A.ids, A.M, A.ls, A.lc);
  XST0(1)
#ifndef NO_PF_FIRST
  if (!DEC && A.direct && threadIdx.x == 32 * NCW) prefetch_first(A, sh.R);  // large M: hot experts, poor guess
  if (DEC && threadIdx.x == 32 * NCW) prefetch_first_dec(A, sh.R);
#endif
  TSTAMP(19)
  Ring rg;
  rg.base = ring; rg.full = full; rg.empty = empty;
  const int epi_np = min(sh.R.nmax_pad, 64);  // blocks of more than 64 tokens (BIGBUILD) do not use the slots
  constexpr int NSL = DEC ? EPI_SLOTS_DEC : EPI_SLOTS;
  const int epi_bytes = NWG * NSL * epi_floats(epi_np) * 4;
  if constexpr (DEC) {
    // [stages of DSTAGE][token buffers][epilogue slots]: two token buffers when they leave >= 4 stages
    const int avail = ring_bytes - epi_bytes;
    rg.tokb = sh.R.nmax * DTOK;
    rg.ntb = 2 * rg.tokb + 4 * DSTAGE <= avail ? 2 : 1;
    rg.G.kch = DSTAGE_CH;
    rg.G.stage = DSTAGE;
#ifndef DNST
#define DNST 5  // like the stream-K ring: deeper only queues more in front of the fences and polls
#endif
    rg.G.nst = min(DNST, (avail - rg.ntb * rg.tokb - A.M * DTOK) / DSTAGE);  // M <= 4 resident x rows after the token buffers
    rg.tok = ring + rg.G.nst * DSTAGE;
    compute_sched_dec(sh.R, sh.SC, blockIdx.x, gridDim.x);
  } else {
#ifdef OPT_ER
    rg.empty_t = (u64*)(ring + ring_bytes - epi_bytes - 128);
    rg.G = make_geo(sh.R.nmax_pad, sh.R.nact, ring_bytes - epi_bytes - 128);
#else
    rg.G = make_geo(sh.R.nmax_pad, sh.R.nact, ring_bytes - epi_bytes);
#endif
#ifdef OPT_FRONT
    // the other warps' R.tok writes (route_rank_front) are complete before warp 0 issues token loads
    if (fr && threadIdx.x >= 32) asm volatile("bar.arrive 4, %0;" :: "n"(NTHREADS) : "memory");
#endif
#if defined(OPT_FRONT) && OPT_FRONT >= 3
    compute_sched(sh.R, sh.SC, rg.G.kch, blockIdx.x, gridDim.x, Front3{fr, &A, ring, full, &rg.G});
#else
    compute_sched(sh.R, sh.SC, rg.G.kch, blockIdx.x, gridDim.x);
#endif
#if defined(OPT_FRONT) && OPT_FRONT >= 3
    // (warp 0 issued piece 0's first stages inside compute_sched)
#elif defined(OPT_FRONT) && OPT_FRONT >= 2
    if (fr && threadIdx.x < 32) {
      asm volatile("bar.sync 4, %0;" :: "n"(NTHREADS) : "memory");
      issue_first(A, sh, ring, full, rg.G);
    }
#elif defined(OPT_FRONT)
    if (fr && threadIdx.x < 32) asm volatile("bar.sync 4, %0;" :: "n"(NTHREADS) : "memory");
#endif
  }
#if defined(DBG_TIME) || defined(DBG_LITE)
  if (threadIdx.x == 0) g_dbg[blockIdx.x][20] = gtime();
#endif
  if (threadIdx.x == 32) {
    // full: the weight TMA arrival + 32 token-producer lanes (cp.async arrivals, or the token TMA + 31)
#ifdef OPT_FRONT
    if (!fr)
#endif
    for (int s = 0; s < rg.G.nst; s++) { mbar_init(&full[s], DEC ? 1 : 33); mbar_init(&empty[s], NCW); }
    for (int b = 0; b < 2; b++) { mbar_init(&sh.tfull[b], 32); mbar_init(&sh.tempty[b], NCW); }
#ifdef OPT_ER
    if (!DEC)
      for (int s = 0; s < MAX_STAGES; s++) mbar_init(&rg.empty_t[s], NCW);
#endif
    for (int w = 0; w < NWG; w++)
      for (int s = 0; s < NSL; s++) {
        mbar_init(&sh.eq[w].full[s], 128); mbar_init(&sh.eq[w].empty[s], 1);
        sh.eq[w].s[s].v = (float*)(ring + ring_bytes - epi_bytes) + (w * NSL + s) * epi_floats(epi_np);
      }
    mbar_init(&sh.xs_ready, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if constexpr (DEC) {
    // all M token rows (8 KB each) into the resident area right away: phase-0 tiles are then built from smem
    if (threadIdx.x / 32 == NCW + 1) {
      const u32 xres = smem_u32(rg.tok + rg.ntb * rg.tokb);
      const int lane = threadIdx.x % 32;
      for (int r = 0; r < A.M; r++)
        for (int pcs = lane; pcs < DTOK / 16; pcs += 32) cp_async16(xres + r * DTOK + pcs * 16, (const u8*)(A.x + (size_t)r * HID) + pcs * 16);
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
  }
#ifdef OPT_FRONT
  if (!fr)
#endif
  if (A.direct && threadIdx.x >= 32) rank_pairs<DEC>(sh.R, A);
#if defined(DBG_LITE)
  if (A.direct && threadIdx.x >= 32 && threadIdx.x % 32 == 0) atomicMax(&g_dbg[blockIdx.x][9], gtime());  // rank_pairs end (last warp)
#endif
  __syncthreads();
  TSTAMP(1)
  XST0(3)

  const int warp = threadIdx.x / 32;
#ifdef COMPUTE_ONLY
  if (warp == NCW || warp == NCW + 1) return;
#endif
  if constexpr (DEC) {
    if (warp == NCW) {
      if (threadIdx.x % 32 == 0) produce_weights_dec(A, sh, rg);
    } else if (warp == NCW + 1) {
      produce_tokens_dec(A, sh, rg);
    } else if (warp >= NCW + 2) {
      epilogue_loop_dec(A, sh, warp - NCW - 2);
    } else {
      consume_dec(A, sh, rg);
      TSTAMP(9)
      if (threadIdx.x == 0) wait_count(A.done0 + MAX_E + 1, gridDim.x * NWG);
      TSTAMP(11)
      mbar_wait(&sh.xs_ready, 0);
      named_bar<3, 32 * NCW>();
      combine_dec(A, sh, (float*)ring);
      TSTAMP(12)
      if (threadIdx.x == 0 && atomicAdd(A.done0 + MAX_E + 2, 1u) == gridDim.x - 1)
        for (int k = 0; k < DONE0_WORDS; k++) A.done0[k] = 0;
    }
  } else if (warp == NCW) {
#ifdef DBG_X
    if (threadIdx.x % 32 == 0) { XST(11) }
#endif
    if (threadIdx.x % 32 == 0) produce_weights(A, sh, rg);
  } else if (warp == NCW + 1) {
#ifdef DBG_X
    if (threadIdx.x % 32 == 0) { XST(6) }
#endif
    produce_tokens(A, sh, rg);
  } else if (warp >= NCW + 2) {
#if defined(OPT_CW) && OPT_CW == 2
    // the epilogue warps idle until the first hand-off: they warm the combine's code
    if (A.direct && 4 * A.M <= (int)gridDim.x) combine_split4_ni(A.ybuf, sh.ssb, A.out, sh.R.cpos[0], sh.R.ctw[0], A.M, 1);
#endif
    epilogue_loop(A, sh, warp - NCW - 2);
  } else {
    int stage = 0, ei = 0;
    u32 phase = 0;
    const Sched& SC = sh.SC;
#if defined(OPT_CW) && OPT_CW == 1
    if (A.direct && 4 * A.M <= (int)gridDim.x) combine_split4_ni(A.ybuf, sh.ssb, A.out, sh.R.cpos[0], sh.R.ctw[0], A.M, 1);
#endif
#ifdef DBG_TIME
    long long dcv[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    rg.dc = dcv;
    const long long cstart = clock64();
    u32 dcost[NSEG] = {0, 0, 0, 0};
    unsigned long long dseg[NSEG] = {0, 0, 0, 0};
#endif
    {
#if defined(DBG_LITE)
      int lite_n[3] = {0, 0, 0};
      unsigned long long lite_e[2] = {0, 0};
#endif
      int prev_ph = 0;
#ifdef M3X_CSLEEP
      // (bs32 study) the first stage: sleep-poll instead of spinning, so 8 spinning consumer warps do not compete
      // with the producers' first cp.async / TMA issue
      if (SC.np > 0) mbar_wait_sleep(&rg.full[0], 0);
#endif
#ifdef DBG_Y
      if (threadIdx.x == 0 && SC.np > 0) { mbar_wait(&rg.full[0], 0); g_y[blockIdx.x][5] = gtimey(); }
#endif
#if defined(OPT_PC) && OPT_PC >= 2
      Piece nxt = SC.pc[0];
#endif
#if defined(PLACEBO) && PLACEBO == 2
      placebo_block(A);
#endif
#ifdef OPT_DRY
      // (opt/bs32) k = -1: a dry pass over piece 0's first stage while its data is still in flight: the consumer loop's
      // instructions are fetched (cold after the judge's L2 flush) before the first stage lands, not after
#ifdef OPT_DRY_OFF
      for (int k = 0; k < SC.np; k++) {  // codegen control: the dry parameter exists but is never true
#else
      for (int k = SC.np > 0 ? -1 : 0; k < SC.np; k++) {
#endif
        const bool dry = k < 0;
        const Piece pc = SC.pc[dry ? 0 : k];
        const int seg = pc.seg, ph = seg_ph(seg), i = pc.i, j = pc.j, b = pc.b, s0 = pc.s0, s1 = dry ? pc.s0 + 1 : pc.s1;
#else
      for (int k = 0; k < SC.np; k++) {
        constexpr bool dry = false;
#if defined(OPT_PC) && OPT_PC >= 2
        const Piece pc = nxt;
        if (k + 1 < SC.np) nxt = SC.pc[k + 1];  // (opt/bs32) next piece's descriptor loads while this one runs
#else
        const Piece pc = SC.pc[k];
#endif
        const int seg = pc.seg, ph = seg_ph(seg), i = pc.i, j = pc.j, b = pc.b, s0 = pc.s0, s1 = pc.s1;
#endif
#ifdef OPT_PC
        const int n = pc.pad;
#else
        const int n = pad_n(blk_n(sh.R, i, b));
#endif
#if defined(DBG_LITE)
        if (threadIdx.x == 0) {
          const int nn = pad_n(blk_n(sh.R, i, b));
          lite_n[nn == 8 ? 0 : nn == 16 ? 1 : 2] += s1 - s0;
          lite_e[ph] |= 1ull << sh.R.act[i];
        }
#endif
#ifdef DBG_TIME
        if (threadIdx.x == 0) {
          dcost[seg] += (u32)(s1 - s0) * stage_cost(blk_n(sh.R, i, b));
          if (k > 0 && SC.pc[k - 1].seg != seg) dseg[SC.pc[k - 1].seg] = gtime();
        }
#endif
#if defined(DBG_LITE) && !defined(COMPUTE_ONLY)
        // segment start: when the consumers get there and when its first stage has landed
        if (threadIdx.x == 0 && (k == 0 || SC.pc[k - 1].seg != seg)) {
          const u64 t0 = gtime();
          mbar_wait(&rg.full[stage], phase);
          const u64 t1 = gtime();
          if (seg == 2) { g_dbg[blockIdx.x][4] = t0; g_dbg[blockIdx.x][5] = t1; }
          if (seg == 3) { g_dbg[blockIdx.x][22] = t0; g_dbg[blockIdx.x][23] = t1; }
          if (seg == 1) { g_dbg[blockIdx.x][16] = t0; g_dbg[blockIdx.x][17] = t1; }
        }
#endif
#ifdef DBG_X
        if (threadIdx.x == 0 && k >= 0 && (k == 0 || SC.pc[k - 1].seg != seg)) { mbar_wait(&rg.full[stage], phase); XST(12 + seg) }
#endif
        if (ph != prev_ph) {
          TSTAMP(2)
#if defined(DBG_TIME) && !defined(COMPUTE_ONLY)
          if (threadIdx.x == 0) { mbar_wait(&rg.full[stage], phase); g_dbg[blockIdx.x][18] = gtime(); }
#endif
          prev_ph = ph;
        }
#ifdef DBG_Y
        if (threadIdx.x == 0) { const long long tq = clock64(); if (k > 0) dcv[9] += tq - dcv[8]; dcv[7] = tq; }
#endif
        switch (n) {
          case 8: run_piece<8, 4>(A, sh, rg, stage, phase, ei, seg, s0, s1, i, j, b, LASTK(k), dry); break;
          case 16: run_piece<16, 4>(A, sh, rg, stage, phase, ei, seg, s0, s1, i, j, b, LASTK(k), dry); break;
          case 24: run_piece<24, 4>(A, sh, rg, stage, phase, ei, seg, s0, s1, i, j, b, LASTK(k), dry); break;
          case 32: run_piece<32, 4>(A, sh, rg, stage, phase, ei, seg, s0, s1, i, j, b, LASTK(k), dry); break;
          // two ring slots per schedule stage
          case 48: run_piece<48, 2>(A, sh, rg, stage, phase, ei, seg, 2 * s0, 2 * s1, i, j, b, LASTK(k)); break;
#ifdef BIGBUILD
          case 80: run_piece<80, 2>(A, sh, rg, stage, phase, ei, seg, 2 * s0, 2 * s1, i, j, b, k == SC.np - 1); break;
#endif
          default: run_piece<64, 2>(A, sh, rg, stage, phase, ei, seg, 2 * s0, 2 * s1, i, j, b, LASTK(k)); break;
        }
      }
      TSTAMP(8)
      XST0(7)
#ifdef DBG_TIME
      if (threadIdx.x == 0) {
        if (SC.np) dseg[SC.pc[SC.np - 1].seg] = gtime();
        g_dbg[blockIdx.x][3] = ((u64)dcost[0] << 48) | ((u64)dcost[1] << 32) | ((u64)dcost[2] << 16) | dcost[3];
        g_dbg[blockIdx.x][4] = dseg[0]; g_dbg[blockIdx.x][6] = dseg[1]; g_dbg[blockIdx.x][7] = dseg[2]; g_dbg[blockIdx.x][23] = dseg[3];
      }
#endif
    }
#ifdef DBG_TIME
    if (threadIdx.x == 0) { for (int q = 0; q < 4; q++) g_dbg[blockIdx.x][13 + q] = dcv[q]; g_dbg[blockIdx.x][17] = clock64() - cstart; g_dbg[blockIdx.x][22] = dcv[4]; }
#endif
#ifdef DBG_Y
    if (threadIdx.x == 0) { g_y[blockIdx.x][3] = SC.np | (dcv[6] << 16); g_y[blockIdx.x][4] = dcv[5] | (dcv[9] << 32); }
    if (threadIdx.x == 128) g_y[blockIdx.x][8] = gtimey();
#endif
    epi_end(A, sh, ei, LASTK(SC.np - 1) && SC.np > 0);
#ifdef DBG_Y
    if (threadIdx.x == 0) g_y[blockIdx.x][2] = gtimey();
    if (threadIdx.x == 128) g_y[blockIdx.x][9] = gtimey();
    if (threadIdx.x == 0) { g_y[blockIdx.x][10] = s_yep[0][0]; g_y[blockIdx.x][11] = s_yep[1][0]; g_y[blockIdx.x][14] = s_yep[0][1]; g_y[blockIdx.x][15] = s_yep[1][1]; }
#endif
    XST0(8)
    // combine once every warpgroup of every CTA has written its ybuf / ssqp rows
    if (threadIdx.x == 0) wait_count(done_of(A, sh) + MAX_E + 1, gridDim.x * NWG);
#if defined(OPT_END) && SS_ATOMIC == 2
    // every CTA read gen at entry before it signalled: the next launch takes the other copies
    if (threadIdx.x == 0 && blockIdx.x == 0) asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;" :: "l"((int*)(A.ssqp + M3X_SSGEN)) : "memory");
#endif
    TSTAMP(11)
    XST0(9)
    mbar_wait(&sh.xs_ready, 0);  // cpos is in place
    named_bar<3, 32 * NCW>();
#if SS_ATOMIC >= 2
#ifdef OPT_CW
    if (A.direct && 4 * A.M <= (int)gridDim.x) combine_split4_ni(A.ybuf, sh.ssb, A.out, sh.R.cpos[0], sh.R.ctw[0], A.M, 0); else
#else
    if (A.direct && 4 * A.M <= (int)gridDim.x) combine_split4(A, sh); else
#endif
#endif
    combine_tokens(A, sh);
    TSTAMP(12)
    XST0(10)
#if defined(OPT_END) && SS_ATOMIC == 2
    if (false) {
#else
    if (threadIdx.x == 0 && atomicAdd(A.done0 + MAX_E + 2, 1u) == gridDim.x - 1) {
#endif
      for (int k = 0; k < DONE0_WORDS; k++) A.done0[k] = 0;  // everyone is past every wait on these
#if SS_ATOMIC == 3
      if (A.direct) atomicAdd((int*)(A.ssqp + M3X_SSGEN), 1);
#elif SS_ATOMIC == 2
      atomicAdd((int*)(A.ssqp + M3X_SSGEN), 1);  // next launch: the other sum-of-squares copy (zeroed by this launch)
#endif
    }
#ifdef DBG_TIME
    if (threadIdx.x == 0) g_dbg[blockIdx.x][5] = ((u64)SC.S << 32) | ((u32)sh.R.nact << 16) | (u32)sh.R.nmax_pad;
#endif
  }
}

extern "C" __global__ void __maxnreg__(MAXNREG) moe_main(const __grid_constant__ MainArgs A, int ring_bytes) {
  moe_body<false>(A, ring_bytes);
}
extern "C" __global__ void __maxnreg__(MAXNREG) moe_dec(const __grid_constant__ MainArgs A, int ring_bytes) {
  moe_body<true>(A, ring_bytes);
}

// ---------------------------------------------------------------- gather (runs before moe_main)
// x rows in expert-sorted pair order (xs), so every token TMA box of moe_main is a contiguous row range. Pairs are
// ordered by expert, then flat (token, slot) index. CTA c handles a slice of <= 32 flat indices: it counts the
// pairs per local expert in all of them (expert offsets) and in the ones before its slice (rank base), ranks its
// slice with one match_any, records the sorted positions in pos and copies the x rows.
// Small (128 threads, ~5 KB smem) so it fits beside a moe_main CTA: moe_main is launched dependent on it
// (PDL); its activation producer waits for it (griddepcontrol.wait).
#ifndef GT_V
#define GT_V 128
#endif
constexpr int GT = GT_V;
extern "C" __global__ void __launch_bounds__(GT) moe_gather(const int* __restrict__ ids, const u16* __restrict__ x,
                                                             u16* __restrict__ xs, int* __restrict__ pos, int M, int ls,
                                                             int lc) {
  __shared__ int cnt[MAX_E + 1];
  __shared__ int pre[MAX_E];              // pairs per expert before this CTA's slice
  __shared__ int off[MAX_E];
  __shared__ int rp[32], rt[32];          // (sorted pair, token) of this CTA's local flat indices
  grid_dep_launch();
#if defined(DBG_TIME) || defined(DBG_LITE)
  if (threadIdx.x == 0) g_dbg[blockIdx.x][3] = gtime();
#endif
  const int tid = threadIdx.x, lane = tid % 32, NF = M * TOPK;
  const int f0 = (int)((long long)NF * blockIdx.x / gridDim.x), f1 = (int)((long long)NF * (blockIdx.x + 1) / gridDim.x);
  for (int i = tid; i <= MAX_E; i += GT) cnt[i] = 0;
  for (int i = tid; i < MAX_E; i += GT) pre[i] = 0;
  __syncthreads();
  for (int f4 = tid; f4 < NF / 4; f4 += GT) {   // independent 16-B loads
    const int4 v = ((const int4*)ids)[f4];
    const int ev[4] = {v.x - ls, v.y - ls, v.z - ls, v.w - ls};
#pragma unroll
    for (int k = 0; k < 4; k++)
      if (ev[k] >= 0 && ev[k] < lc) {
        atomicAdd(&cnt[ev[k]], 1);
        if (4 * f4 + k < f0) atomicAdd(&pre[ev[k]], 1);
      }
  }
  __syncthreads();
#if defined(DBG_TIME) || defined(DBG_LITE)
  if (threadIdx.x == 0) g_dbg[blockIdx.x][9] = gtime();
#endif
  if (tid < 32) {
    int base = 0;
    for (int e0 = 0; e0 < lc; e0 += 32) {
      const int e = e0 + lane, c = e < lc ? cnt[e] : 0;
      int incl = c;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, incl, d);
        if (lane >= d) incl += v;
      }
      if (e < lc) off[e] = base + incl - c;
      base += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (lane == 0) cnt[MAX_E] = 0;  // row counter below
  }
  __syncthreads();
  if (tid < 32) {  // f1 - f0 <= 32
    const int f = f0 + lane, e0 = f < f1 ? ids[f] - ls : -1, e = e0 >= 0 && e0 < lc ? e0 : -1;
    const u32 m = __match_any_sync(0xffffffffu, e), lt = (1u << lane) - 1;
    int p = -1;
    if (e >= 0) {
      p = off[e] + pre[e] + __popc(m & lt);
      const int r = __popc(__ballot_sync(__activemask(), true) & lt);
      rp[r] = p;
      rt[r] = f / TOPK;
    }
    const u32 any = __ballot_sync(0xffffffffu, e >= 0);
    if (lane == 0) cnt[MAX_E] = __popc(any);
    if (f < f1) pos[f] = p;
  }
  __syncthreads();
#if defined(DBG_TIME) || defined(DBG_LITE)
  if (threadIdx.x == 0) g_dbg[blockIdx.x][10] = gtime();
#endif
  // 4 independent 16-B loads in flight per thread
  const int n16 = cnt[MAX_E] * (HID / 8);
  for (int idx0 = tid; idx0 < n16; idx0 += 4 * GT) {
    uint4 v[4];
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const int idx = idx0 + u * GT;
      if (idx < n16) v[u] = ((const uint4*)(x + (size_t)rt[idx / (HID / 8)] * HID))[idx % (HID / 8)];
    }
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const int idx = idx0 + u * GT;
      if (idx < n16) ((uint4*)(xs + (size_t)rp[idx / (HID / 8)] * HID))[idx % (HID / 8)] = v[u];
    }
  }
#if defined(DBG_TIME) || defined(DBG_LITE)
  __syncthreads();
  if (threadIdx.x == 0) g_dbg[blockIdx.x][6] = gtime();
#endif
}

extern "C" __global__ void query_sizes(int* out) {
  out[0] = sizeof(Shared);
  out[1] = sizeof(MainArgs);
  out[2] = DONE0_WORDS;
}
'''
_M3_FLAGS = ["-std=c++17", "--use_fast_math"]
_cu_add("m3", _M3_SRC, ["moe_main", "moe_dec", "moe_gather", "query_sizes"], _M3_FLAGS)
_cu_add("m3b", _M3_SRC, ["moe_main", "moe_dec", "moe_gather", "query_sizes"], _M3_FLAGS + ["-DBIGBUILD"])


HID = 4096
INTER = 4096
TOPK = 8
NWG = 2
CHUNK = 2304
MAX_STAGES = 12
MAX_E = 64
TOKB = 80  # = moe3.cu TOKB of the BIGBUILD (sizes the stream-K workspace)
WS_FLOATS = 64 * TOKB
SSQ_PARTS = HID // 64 * 4
NTHREADS = 32 * 4 * NWG + 128
GATHER_CTAS = 132     # moe_gather grid (>= 128: each CTA places <= 32 of the M * 8 <= 4096 flat indices)
GATHER_THREADS = 128    # = moe3.cu GT
BIG_M = 64  # from this many tokens: the BIGBUILD kernel (token blocks of up to 80)
DIRECT_M = 32  # up to this many tokens: no moe_gather; moe_main ranks the pairs and reads phase-0 token rows from x
DECODE_M = 4  # up to this many tokens: moe_dec, decode mode (32-row slab units, no stream-K fixups); it gains
# with few active experts (bs 1: 2-5) and loses with 6+ experts of 8 tokens each (8-token verify blocks)
GS_SHIFT = 2.0 ** 10   # dequantized products carry 2^-10
SMEM_MAX = 232448


# bit positions of (m, e0, e1, s) of the value feeding A register a_o (low half; +16 for the high half)
# Each 16-bit half of a dequantized A register holds (m, e0, e1, sign) at bits 6, 7, 8, 15 (_P); the kernel
# extracts register o of a word q as M & L_o(q) with L_0 = q, L_1 = q ^ q << 6, L_2 = q << 1 ^ q << 3,
# L_3 = q ^ q << 8 (M = 0x81C081C0): the "s4" precode (design/dequant.md): L_0 = rotr(q, 2), L_1 = rotr(q, 6),
# L_2 = q << 4. The words are the GF(2) solution of that.
_P = (6, 7, 8, 15)
_DEC = [(("f", 2),), (("f", 6),), (("l", 4),), (("f", 0), ("l", 8))]  # ("f", r) = rotate right r; ("l", s) = shift left s


def _dec_inverse():
    """cols[o][p]: the q bits whose flip toggles exactly output bit p of register o (32-bit masks)."""
    rows = []
    for terms in _DEC:
        for p in [b + 16 * h for h in range(2) for b in _P]:
            m = 0
            for kind, sh in terms:
                src = (p + sh) % 32 if kind == "f" else p - sh
                if 0 <= src < 32:
                    m ^= 1 << src
            rows.append(m)
    # invert the 32x32 GF(2) matrix (rows: output bits, columns: q bits)
    a = [[(rows[i] >> j) & 1 for j in range(32)] + [int(i == k) for k in range(32)] for i in range(32)]
    for c in range(32):
        piv = next(r for r in range(c, 32) if a[r][c])
        a[c], a[piv] = a[piv], a[c]
        for r in range(32):
            if r != c and a[r][c]:
                a[r] = [x ^ y for x, y in zip(a[r], a[c])]
    inv = [row[32:] for row in a]  # q = inv . t
    return [[sum(inv[j][8 * o + k] << j for j in range(32)) for k in range(8)] for o in range(4)]


def _scale_lut(device):
    """e4m3 byte -> custom e5m3 byte (bias 10, no subnormals) with decode bits = (b << 4) + 0x7480
    giving |s| * 2^116 exactly. Zero maps to 0 (its codes are zeroed separately)."""
    vals = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().abs()
    lut = torch.zeros(256, dtype=torch.uint8)
    for i in range(256):
        v = float(vals[i])
        if v == 0 or math.isnan(v):
            continue
        ex = math.floor(math.log2(v))
        m = round((v / 2.0 ** ex - 1) * 8)
        f = ex + 10
        assert 1 <= f <= 31 and 0 <= m < 8 and (1 + m / 8) * 2.0 ** ex == v
        lut[i] = (f << 3) | m
    dec = ((lut.to(torch.int32) << 4) + 0x7480).to(torch.int16).view(torch.bfloat16).float()
    assert bool(((vals == 0) | vals.isnan() | (dec == vals * 2.0 ** 116)).all())
    return lut.to(device)


def _repack(codes, sf, lut, row_perm):
    """codes uint8 [R, K/2] (low nibble first), sf e4m3 [R, K/16] -> uint8 [R/64, K/64, 2304].
    Row r = 16w + 8hr + g of a 64-row tile, k = 16i + 8kh + 2t + pe of a 64-K chunk; thread (w, g, t)
    holds for k16 step i the word encoding registers a_o, o = hr + 2kh (see _DEC)."""
    R, K = codes.shape[0], codes.shape[1] * 2
    codes = codes[row_perm]
    sfb = sf[row_perm].view(torch.uint8)
    c = torch.stack((codes & 0xF, codes >> 4), dim=-1).view(R, K // 16, 16)
    # negative scale: flip the value signs; zero scale: zero the codes
    c = torch.where(((sfb & 0x80) != 0).unsqueeze(-1), c ^ 8, c)
    c = torch.where(((sfb & 0x7F) == 0).unsqueeze(-1), torch.zeros_like(c), c)
    T = R // 64
    c = c.view(T, 4, 2, 8, K // 64, 4, 2, 4, 2).to(torch.int64)
    #        T  w hr g   c     i kh t pe
    word = torch.zeros((T, 4, 8, K // 64, 4, 4), dtype=torch.int64, device=c.device)  # T w g c i t
    cols = _dec_inverse()
    for hr in range(2):
        for kh in range(2):
            o = hr + 2 * kh
            for pe in range(2):
                v = c[:, :, hr, :, :, :, kh, :, pe]
                for bit in range(4):
                    word ^= ((v >> bit) & 1) * cols[o][4 * pe + bit]
    word = word.permute(0, 3, 1, 2, 5, 4).contiguous()  # [T, c, w, g, t, i]
    code_bytes = word.to(torch.int32).view(torch.uint8).view(T, K // 64, 2048)
    # scales [T, w, hr, g, c, i] -> [T, c, w, g, iw, hr, i2] with i = 2 iw + i2
    s = lut[sfb.long()].view(T, 4, 2, 8, K // 64, 2, 2).permute(0, 4, 1, 3, 5, 2, 6).contiguous()
    return torch.cat((code_bytes, s.view(T, K // 64, 256)), dim=-1).contiguous()


def _w13_perm(device):
    # 64-row tile j, warp w, row r: r < 8 gate channel 32j+8w+r, else up channel 32j+8w+r-8
    j = torch.arange(128).view(128, 1, 1)
    w = torch.arange(4).view(1, 4, 1)
    r = torch.arange(16).view(1, 1, 16)
    ch = 32 * j + 8 * w + (r % 8)
    return (ch + (r >= 8) * INTER).flatten().to(device)


def _slabs(p64):
    """[R/64, K/64, CHUNK] -> [R/32, K/64, 1152]: 32-row slab (warps 2p, 2p + 1 of a 64-row tile) k-chunks,
    codes of both warps then their scales, so a decode unit's chunks are contiguous."""
    T, KC, _ = p64.shape
    codes = p64[..., :2048].reshape(T, KC, 2, 1024).permute(0, 2, 1, 3)
    scales = p64[..., 2048:].reshape(T, KC, 2, 128).permute(0, 2, 1, 3)
    return torch.cat((codes, scales), dim=-1).reshape(2 * T, KC, 1152).contiguous()


def _cta_tiles(p64):
    """[R/64, K/64, CHUNK] -> [R/(64 NWG), K/64, NWG, CHUNK]: one CTA tile's k-chunk is contiguous."""
    T, KC, C = p64.shape
    return p64.view(T // NWG, NWG, KC, C).permute(0, 2, 1, 3).contiguous()


_MODS = {}


def _module(big=False):
    """big: the -DBIGBUILD build (its moe_main takes token blocks of up to 80 tokens; for large M)."""
    if big not in _MODS:
        _MODS[big] = _cu_modules(["m3b" if big else "m3"])[0]
    return _MODS[big]


_PTRS = ("w13", "w2", "gs13", "gs2", "pnw1", "ids", "x", "xs", "inter", "ybuf", "ssqp", "pos", "ws", "fixcnt", "done0",
         "topw", "out", "w13d", "w2d")


_NS = (8, 16, 24, 32, 48, 64)        # padded token-block sizes with a tensor map (moe3.cu NCLS)
_NS_BIG = _NS + (80,)


def _args_type(ncls):
    tm_bytes = 4 * ncls * 128

    class _MainArgs(ctypes.Structure):
        _fields_ = [("tm", ctypes.c_uint64 * (tm_bytes // 8))] + \
                   [(n, ctypes.c_uint64) for n in _PTRS] + \
                   [("M", ctypes.c_int32), ("ls", ctypes.c_int32), ("lc", ctypes.c_int32), ("direct", ctypes.c_int32),
                    ("decode", ctypes.c_int32),
                    ("pad", ctypes.c_int32 * ((-(tm_bytes + 8 * len(_PTRS) + 20) % 64) // 4))]  # C struct is 64-aligned
    return _MainArgs


_MainArgs = _args_type(len(_NS))
_MainArgsBig = _args_type(len(_NS_BIG))


def _tmap(t, rows, box, row_major):
    """[rows][4096] bf16 as 3D (64, row, atom) or, row_major, (64, atom, row); box (64, box[0], box[1])."""
    u64, u32 = cu.cuuint64_t, cu.cuuint32_t
    dims, strides = ([64, HID // 64, rows], [128, HID * 2]) if row_major else ([64, rows, HID // 64], [HID * 2, 128])
    err, tm = cu.cuTensorMapEncodeTiled(
        cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, t.data_ptr(), [u64(d) for d in dims],
        [u64(s) for s in strides], [u32(64), u32(box[0]), u32(box[1])], [u32(1), u32(1), u32(1)],
        cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
        cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
    if int(err) != 0:
        raise RuntimeError(f"cuTensorMapEncodeTiled: {err}")
    return [int(v) for v in tm.opaque]


def _tmaps(xs, inter, P, ns):
    """The maps in moe3.cu's tm_* order: xs then inter; kch = 4, 2; box rows ns (_NS, or _NS_BIG for the BIGBUILD)."""
    return [v for t in (xs, inter) for kch in (4, 2) for n in ns for v in _tmap(t, P, (n, kch), False)]


def _launch(func, grid, block, params, smem, pdl, stream):
    """params: list of ctypes objects, passed by address."""
    ptrs = (ctypes.c_void_p * len(params))(*[ctypes.addressof(p) for p in params])
    cfg = cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid, 1, 1
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block, 1, 1
    cfg.sharedMemBytes = smem
    cfg.hStream = stream.cuda_stream
    attrs = []
    if pdl:
        at = cu.CUlaunchAttribute()
        at.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        at.value.programmaticStreamSerializationAllowed = 1
        attrs.append(at)
    cfg.attrs = attrs
    cfg.numAttrs = len(attrs)
    err, = cu.cuLaunchKernelEx(cfg, func, ctypes.addressof(ptrs), 0)
    if int(err) != 0:
        raise RuntimeError(f"cuLaunchKernelEx: {err}")


def _max_carveout(f):
    """Prefer the largest smem carveout, so a moe_gather CTA and a moe_main CTA can share an SM."""
    err, = cu.cuFuncSetAttribute(f, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100)
    if int(err) != 0:
        raise RuntimeError(f"cuFuncSetAttribute: {err}")
    return f


def _v3_prepare(weights):
    dev = weights["w13"].device
    lut = _scale_lut(dev)
    n_exp = weights["w13"].shape[0]
    perm13 = _w13_perm(dev)
    perm2 = torch.arange(HID, device=dev)
    w13 = torch.empty((n_exp, 2 * INTER // 128, 64, NWG, CHUNK), dtype=torch.uint8, device=dev)
    w2 = torch.empty((n_exp, HID // 128, 64, NWG, CHUNK), dtype=torch.uint8, device=dev)
    w13d = torch.empty((n_exp, 2 * INTER // 32, 64, 1152), dtype=torch.uint8, device=dev)
    w2d = torch.empty((n_exp, HID // 32, 64, 1152), dtype=torch.uint8, device=dev)
    for e in range(n_exp):
        p13 = _repack(weights["w13"][e], weights["w13_sf"][e], lut, perm13)
        p2 = _repack(weights["w2"][e], weights["w2_sf"][e], lut, perm2)
        w13[e], w2[e] = _cta_tiles(p13), _cta_tiles(p2)
        w13d[e], w2d[e] = _slabs(p13), _slabs(p2)
    m, mb = _module(), _module(True)
    sizes = torch.zeros(4, dtype=torch.int32, device=dev)
    for mod, at in ((mb, _MainArgsBig), (m, _MainArgs)):
        _launch(mod.funcs["query_sizes"], 1, 1, [ctypes.c_uint64(sizes.data_ptr())], 0, False, torch.cuda.current_stream())
        torch.cuda.synchronize()
        shared_sz, args_sz, done_words = int(sizes[0]), int(sizes[1]), int(sizes[2])
        assert args_sz == ctypes.sizeof(at), (args_sz, ctypes.sizeof(at))
    fixed = 1024 + 2 * MAX_STAGES * 8 + shared_sz
    # leave room for a moe_gather CTA (~6 KB smem + 1 KB reserved) on the same SM
    # leave room for a moe_gather CTA (~6 KB smem + 1 KB reserved) on the same SM
    ring = (SMEM_MAX - fixed - 8192) // 1024 * 1024
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    return {
        "w13": w13, "w2": w2, "w13d": w13d, "w2d": w2d,
        "gs13": (weights["w13_gs"].float() * GS_SHIFT).contiguous(),
        "gs2": (weights["w2_gs"].float() * GS_SHIFT).contiguous(),
        "pnw1": (1.0 + weights["post_norm_w"].float()).contiguous(),
        "ring": ring, "smem": fixed + ring,
        "main": _max_carveout(m.func("moe_main", fixed + ring)),
        "dec": _max_carveout(m.func("moe_dec", fixed + ring)),
        "big": _max_carveout(mb.func("moe_main", fixed + ring)),
        "gather": _max_carveout(m.func("moe_gather")),
        "nsm": nsm,
        "ws": torch.empty(4 * nsm * NWG * WS_FLOATS, dtype=torch.float32, device=dev),
        "fixcnt": torch.zeros(4 * nsm * NWG, dtype=torch.int32, device=dev),
        "done0": torch.zeros(done_words, dtype=torch.int32, device=dev),
    }


def _v3_kernel_fn(data, state):
    cfg = data["config"]
    x = data["hidden_states"].contiguous()
    M = x.shape[0]
    P = M * TOPK
    assert P <= 4096 and cfg["local_count"] <= MAX_E and M <= 8 * state["nsm"]
    ids = data["topk_ids"]
    if ids.dtype != torch.int32:
        ids = ids.to(torch.int32)
    ids = ids.contiguous()
    topw = data["topk_weights"].float().contiguous()
    dev = x.device
    inter = torch.empty((P, INTER), dtype=torch.bfloat16, device=dev)
    ybuf = torch.empty((P, HID), dtype=torch.float32, device=dev)  # g29-strict: moe3 ybuf is fp32 (m3s-fix)
    # SS_ATOMIC builds (sub_v10 for 17 <= M <= 32): one zeroed fp32 per pair, double-buffered, re-zeroed by the kernel
    ssqp = state["ssz"] if "ssz" in state else torch.empty((P, SSQ_PARTS), dtype=torch.float32, device=dev)
    pos = torch.empty((P,), dtype=torch.int32, device=dev)
    out = torch.empty((M, HID), dtype=torch.bfloat16, device=dev)
    xs = torch.empty((P, HID), dtype=torch.bfloat16, device=dev)
    big = M >= BIG_M
    a = _MainArgsBig() if big else _MainArgs()
    a.tm[:] = _tmaps(xs, inter, P, _NS_BIG if big else _NS)
    tensors = dict(w13=state["w13"], w2=state["w2"], gs13=state["gs13"], gs2=state["gs2"], pnw1=state["pnw1"], ids=ids,
                   x=x, xs=xs, inter=inter, ybuf=ybuf, ssqp=ssqp, pos=pos, ws=state["ws"], fixcnt=state["fixcnt"],
                   done0=state["done0"], topw=topw, out=out, w13d=state["w13d"], w2d=state["w2d"])
    (a.w13, a.w2, a.gs13, a.gs2, a.pnw1, a.ids, a.x, a.xs, a.inter, a.ybuf, a.ssqp, a.pos, a.ws,
     a.fixcnt, a.done0, a.topw, a.out, a.w13d, a.w2d) = (
        tensors['w13'].data_ptr(), tensors['w2'].data_ptr(), tensors['gs13'].data_ptr(),
        tensors['gs2'].data_ptr(), tensors['pnw1'].data_ptr(), tensors['ids'].data_ptr(),
        tensors['x'].data_ptr(), tensors['xs'].data_ptr(), tensors['inter'].data_ptr(),
        tensors['ybuf'].data_ptr(), tensors['ssqp'].data_ptr(), tensors['pos'].data_ptr(),
        tensors['ws'].data_ptr(), tensors['fixcnt'].data_ptr(), tensors['done0'].data_ptr(),
        tensors['topw'].data_ptr(), tensors['out'].data_ptr(), tensors['w13d'].data_ptr(),
        tensors['w2d'].data_ptr())
    a.M, a.ls, a.lc = M, cfg["local_start"], cfg["local_count"]
    a.direct = 1 if M <= DIRECT_M else 0
    a.decode = 1 if M <= min(DECODE_M, 8) and state["nsm"] % M == 0 else 0  # moe_dec's combine slices need G % M == 0
    stream = torch.cuda.current_stream()
    gparams = [ctypes.c_uint64(ids.data_ptr()), ctypes.c_uint64(x.data_ptr()), ctypes.c_uint64(xs.data_ptr()),
               ctypes.c_uint64(pos.data_ptr()),
               ctypes.c_int32(M), ctypes.c_int32(cfg["local_start"]), ctypes.c_int32(cfg["local_count"])]
    if not a.direct:
        _launch(state["gather"], GATHER_CTAS, GATHER_THREADS, gparams, 0, False, stream)
    _launch(state["dec" if a.decode else "big" if big else "main"], state["nsm"], NTHREADS, [a, ctypes.c_int32(state["ring"])], state["smem"],
            not a.direct, stream)
    return out


_B1C_SRC = r'''#ifndef OKC_SC6
#define OKC_SC6 0  // 1: 6-bit block-scale fields (design/opt/sc6s): per 16-row unit 3 KB of scales instead of 4 KB.
                   // Per lane 8 fields f = byte - base (base = per-expert min scale byte rounded down to a multiple of 8,
                   // folded exactly into the expert's global scale by the host): a word W [warp][lane] (2 KB) and a half
                   // H [warp][lane] (1 KB). Chunk c's (row g, row g+8) pair decodes to one bf16x2 register
                   // (f << 4 at bits 4-9 / 20-25) | 0x6000 per half, used through .H0_H0 / .H1_H1 operand selectors.
#endif
#ifndef OKC_L2HW
#define OKC_L2HW 0  // 1 (design/opt/sint): the weight-unit TMA loads carry an L2 evict_first policy (createpolicy
#endif              // evict_first 1.0 = 0x12F0000000000000, as moe_mid/moe_wgs6 do)
#if OKC_L2HW
#define L2HW_SFX ".L2::cache_hint"
#define L2HW_OP ", %4"
#define L2HW_ARG , "l"(0x12F0000000000000ull)
#else
#define L2HW_SFX ""
#define L2HW_OP ""
#define L2HW_ARG
#endif
// Ported from vjeux/okc-2026 muse_moe_w4a16.py (commit f35a41e, Copyright Christopher Chedeau), Apache-2.0: the TINY
// build's skinny path (OKC_NW=8 OKC_TINY=1 OKC_FAST1=2 OKC_L2H=0 OKC_NACC=4 OKC_WS=1 OKC_WSB=1 OKC_WSBL=2 OKC_WSBLK=2
// OKC_FINPF=1 OKC_DQ7=1 OKC_NS=3 [+ OKC_PRMTSC=1]), transcribed with the dead branches of that build removed.
// Changes from the original: standalone extern "C" kernel compiled with NVRTC (rtc.py), scratch sized for M <= 8.
//
// One persistent kernel (1 CTA / SM, 8 compute warps + 1 helper warp): routing, phase A (gate/up + SwiGLU -> inter),
// phase B (down * (1 + post_norm_w) -> ybuf fp32 + per-pair sum of squares), grid barrier, final weighted sum.
// no headers (NVRTC without include paths): bf16 handled as raw 16-bit values through PTX
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef unsigned short bf16_t;

#ifndef OKC_PRMTSC
#define OKC_PRMTSC 1
#endif
#ifndef OKC_NS
#define OKC_NS 3
#endif
#ifndef OKC_FAST1
#define OKC_FAST1 2
#endif
#ifndef OKC_WSBLK
#define OKC_WSBLK 2
#endif
#define OKC_WSNR 4
#ifndef OKC_XS
#define OKC_XS 0  // 1: all M token rows cp.async'd into smem at entry (after the ring); phase A's B loads come from smem
#endif
#ifndef OKC_XSKIP
#define OKC_XSKIP 0  // 1: phase A keeps the B registers across a job switch when the new job has the same token rows
#endif
#ifndef OKC_ER
#define OKC_ER 0  // 1: early slot release: each warp loads its codes + scales into registers and arrives on the slot's
                  // empty barrier (wse, count NW); thread 0 refills the slot once all warps have loaded it. Partials are
                  // handed over by per-warp arrivals on wsrf (count NW): no CTA barrier per unit.
#endif
#ifndef OKC_BPF
#define OKC_BPF 0  // 1 (with OKC_IL): phase B's rows of the next job are bulk-copied into an smem buffer (M x 8 KB) by
                   // thread 0 one unit ahead (after that job's doneA is complete); the job switch loads B from smem
#endif
#ifndef OKC_R2
#define OKC_R2 0  // 1: warp 7 (FAST1) writes eid[] from the ids it already loaded and lane 1 reads the launch generation
                  // in parallel with them: route() makes no global load and thread 0 no serial cold read
#endif
#ifndef OKC_L2PF
#define OKC_L2PF 0    // N > 0: thread 0 prefetches this CTA's phase-B units [NS, NS + N) into L2 (cp.async.bulk.prefetch.L2;
                      // the ring's cross-phase prefill already brings units [0, NS) into smem)
#endif
#ifndef OKC_L2PFAT
#define OKC_L2PFAT 0  // 0: after the CTA's last phase-A unit (DRAM idles during the A->B handoff); k > 0: at A unit nU-1-k
#endif
#ifndef OKC_HI
#define OKC_HI 0  // 1 (with OKC_ER): the helper warp, not thread 0, refills a slot once every compute warp has loaded it
#endif
#ifndef OKC_DIAG
#define OKC_DIAG 0  // timing diagnostics only (wrong results): 1 = no MMA, 2 = no dequant
#endif
#ifndef OKC_SWP
#define OKC_SWP 0  // 1: the unit's 8 code words per lane loaded into registers right after the slot wait (all LDS first)
                   //    + two words' dequant chains interleaved; 2: the interleave only
#endif
#ifndef OKC_POLL1
#define OKC_POLL1 0  // 1: only warp 0 polls doneA (ld.acquire.gpu); it publishes the job in smem (st.release.cta) and
                     // the other warps wait on that (ld.acquire.cta): 1 global poller per CTA instead of NW
#endif
#ifndef OKC_RREL
#define OKC_RREL 0  // 1: doneA credits as red.release.gpu (no separate fence), the grid-barrier arrival as atom.release.gpu,
                    // and no helper fence before the CTA join (thread 0's release after the CTA barrier covers it)
#endif
#ifndef OKC_PSLEEP
#define OKC_PSLEEP 64  // ns slept between polls of doneA / the grid barrier (0: spin)
#endif
#define POLL_SLEEP() do { if (OKC_PSLEEP > 0) __nanosleep(OKC_PSLEEP); } while (0)
#ifndef OKC_CO
#define OKC_CO 0  // 1: per-CTA order A(experts 0..n-2) | A(expert n-1) | B(experts 0..n-2) | B(expert n-1), each segment
                  // split evenly over the CTAs; doneA credited per job as soon as the helper's units of it are done
#endif
#ifndef OKC_CW
#define OKC_CW 0  // 1: a credit warp: helpers count their phase-A epilogues per job in smem (CTA-scope release); the credit
                  // warp waits for this CTA's units of each job, then does the gpu-scope fence + doneA atomic, so no
                  // helper (which also issues the ring refills under HI) stalls in a fence
#endif
#ifndef OKC_COROT
#define OKC_COROT 0  // 1 (with OKC_CO): the last expert's segments are split with the CTA index rotated by G/2, so the CTAs
                     // that drew the shorter share of the first segment draw the longer one there
#endif
#ifndef OKC_IL
#define OKC_IL 0  // 1: per-job static split (CTA c takes the same row-block range of every job, jobs in order) and a
                  // doneA credit per job, so phase B of job j has the later jobs' phase A as slack (not in the reference)
#endif

namespace okc {

constexpr int HD = 4096, ID = 4096;
#ifndef OKC_NW
#define OKC_NW 8  // compute warps: 8 (reference: 512 K per warp) or 16 (256 K per warp, 4 warps per scheduler)
#endif
constexpr int NW = OKC_NW, NT = NW * 32;
static_assert(NW == 8 || NW == 16, "the unit layout splits K into 8 x 512 (two warps share a 512-K slice at NW 16)");
#ifndef OKC_NH
#define OKC_NH 1  // helper warps (2: helper h owns units q = h (mod 2): their refill issue (HI) and epilogue)
#endif
constexpr int NH = OKC_NH;
constexpr int NTL = NT + 32 * NH + (OKC_CW ? 32 : 0);  // + helper warp(s) (+ credit warp)
static_assert(NH == 1 || (NH == 2 && OKC_HI && !OKC_IL), "two helpers need OKC_HI (no thread-0 issue) and the reference split");
static_assert(!(OKC_CO && (OKC_IL || OKC_BPF || OKC_L2PF)), "OKC_CO: own split; not with IL / BPF / L2PF");
#ifndef OKC_PR
#define OKC_PR 0  // 1 (NW 16 + ER): warp w + 8 hands its partial to warp w (named barrier 3 + w), which adds it to its
                  // own (both warps bar.sync once per unit): the helper sums 8 partials instead of 16
#endif
static_assert(!OKC_PR || (OKC_ER && OKC_NW == 16), "OKC_PR: pairwise partial reduction for NW 16 with ER");
constexpr int NPART = OKC_PR ? NW / 2 : NW;  // partial sums the helper (or the last-unit warps) add per unit
constexpr int NRB = OKC_WSNR;         // partial-sum buffers between the compute warps and the helper warp
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
constexpr int NCH = 64 / NW;          // 64-K chunks per warp in a unit
constexpr int SK_T = 8;               // tokens per job (M <= 8: every expert is one job)
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;   // 16-row blocks per expert
constexpr int RB_A_LOG = 9;
constexpr int MMAX = 8, EMAX = MMAX * 8, JMAX = 32 + EMAX / 64 + 8;
constexpr float TWO62 = 4.611686018427388e18f;
constexpr int UNIT_CODES = 32768, UNIT_SC = OKC_SC6 ? 3072 : 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;
static_assert(!OKC_SC6 || (OKC_NW == 16 && OKC_PRMTSC && OKC_ER), "OKC_SC6: the NW 16 / ER / PRMTSC builds only");
static_assert(OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");
static_assert(OKC_FAST1 <= OKC_NS, "the early copies go into ring slots 0..FAST1-1");

struct Params {
  const unsigned char* wAu; const unsigned char* wBu;   // unit-order copies (36 KB per 16-row block)
  const float* gsA; const float* gsB;
  const bf16_t* normw;                           // post_norm_w as given (bf16)
  const bf16_t* x; const int* topk_ids; const float* topk_w;
  int* ctr;        // [8]: 3 generation, 4/5 grid barrier counters
  int* doneA;      // [JMAX]
  bf16_t* inter;  // [EMAX, ID]
  float* ybuf;     // [EMAX, HD]
  float* ss;       // [EMAX] copy 0 of the per-pair sums of squares
  float* ss1;      // [EMAX] copy 1
  bf16_t* out;
  unsigned long long* dbg;
  int M, lo, nloc;
  uint32_t zero;
};

struct Smem {
  uint32_t lut[256];
  float red[NRB][NW][32][4];
  uint64_t wse[8], wsrf[8], wsre[8];
  uint64_t xfull, xempty;  // OKC_BPF: phase-B row buffer filled (TMA) / consumed by all NW warps
  int wsr[4];
  int wco[8];
  int jdone[JMAX];  // OKC_CW: phase-A epilogues completed per job in this CTA  // OKC_CO: A [a0, a1) over experts 0..n-2, [c0, c1) of expert n-1; B the same at +4
  uint64_t bars[12];
  int preissued;
  int cnt[64], off[64];
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX];
  int njS;
  int jok;  // OKC_POLL1: phase-B jobs [0, jok) of this CTA's B range are complete in global memory (warp 0 polls)
  int gen;
  float* ssp;
  signed char eid[EMAX];
  short ent[EMAX];
  short pos[EMAX];
};

__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#ifdef OKC_DEBUG
#define DBG(k) do { if (threadIdx.x == 0 && p.dbg) p.dbg[blockIdx.x * 48 + (k)] = gtimer(); } while (0)
#define DBGT(k) do { if (p.dbg) p.dbg[blockIdx.x * 48 + (k)] = gtimer(); } while (0)
#else
#define DBG(k)
#define DBGT(k)
#endif

__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
  const int p = a * c;
  int q = __float2int_rz((float)p * rG);
  if (q * G > p) --q;
  else if ((q + 1) * G <= p) ++q;
  return q;
}
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ bf16_t f2bf(float f) { bf16_t r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
__device__ __forceinline__ float bf2f(bf16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint32_t f2bf2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ void red_release(int* a, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(a), "r"(v) : "memory");
}
__device__ __forceinline__ int atom_release(int* a, int v) {
  int o;
  asm volatile("atom.release.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(o) : "l"(a), "r"(v) : "memory");
  return o;
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ float* ss_cur() { return reinterpret_cast<const Smem*>(smem_raw)->ssp; }
// booth-algo moe-rw (2026-11-02): the per-route sum of squares as a fire-and-forget red.global.add.f32. Through the
// generic ss pointer, atomicAdd compiled to a generic ATOM with a returned status plus a shared-memory CAS fallback:
// one L2 round trip per add on the helper, and the last phase-B epilogue sits on the end path of the kernel
__device__ __forceinline__ void ss_add(float* a, float v) {
#if OKC_SSRED
  asm volatile("{\n .reg .u64 ga;\n cvta.to.global.u64 ga, %0;\n red.relaxed.gpu.global.add.f32 [ga], %1;\n}" ::"l"(a), "f"(v)
               : "memory");
#else
  atomicAdd(a, v);
#endif
}

// one 32-bit word (8 E2M1 codes) -> the 4 bf16x2 A-fragment registers (values e2m1 * 2^-126), DQ7 bit layout
#ifndef OKC_S4
#define OKC_S4 0  // 1: our "s4" GF(2) precode (design/dequant.md): 2 rotates + 2 shifts (IMAD.SHL) + 4 LOP3 per word,
                  // one INT-pipe op fewer than DQ7; same bf16 values (host packs with sub_v3._dec_inverse)
#endif
// two independent words' s4 decodes in interleaved order (r0a, r0b, r1a, r1b, ...): every op has an independent
// neighbour; plus the 8 scale multiplies
__device__ __forceinline__ void dq4x2_s(uint32_t qa, uint32_t qb, uint32_t sg, uint32_t sg8, uint32_t (&a)[4], uint32_t (&b)[4]);
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
#if OKC_S4
  uint32_t q2, q6;
  asm("shf.r.wrap.b32 %0, %1, %1, 2;" : "=r"(q2) : "r"(q));
  asm("shf.r.wrap.b32 %0, %1, %1, 6;" : "=r"(q6) : "r"(q));
  r0 = q2 & M;
  r1 = q6 & M;
  r2 = (q << 4) & M;
  r3 = (q ^ (q << 8)) & M;
  return;
#endif
  r0 = q & M;
  r1 = (q * 16u) & M;
  r2 = __funnelshift_l(q, q, 10) & M;
  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
}

__device__ __forceinline__ uint32_t bmul2_(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ void dq4x2_s(uint32_t qa, uint32_t qb, uint32_t sg, uint32_t sg8, uint32_t (&a)[4], uint32_t (&b)[4]) {
  constexpr uint32_t M = 0x81C081C0u;
  uint32_t a2, b2, a6, b6;
  asm("shf.r.wrap.b32 %0, %1, %1, 2;" : "=r"(a2) : "r"(qa));
  asm("shf.r.wrap.b32 %0, %1, %1, 2;" : "=r"(b2) : "r"(qb));
  asm("shf.r.wrap.b32 %0, %1, %1, 6;" : "=r"(a6) : "r"(qa));
  asm("shf.r.wrap.b32 %0, %1, %1, 6;" : "=r"(b6) : "r"(qb));
  const uint32_t a4 = qa << 4, b4 = qb << 4, a8 = qa << 8, b8 = qb << 8;
  a[0] = bmul2_(a2 & M, sg); b[0] = bmul2_(b2 & M, sg);
  a[1] = bmul2_(a6 & M, sg8); b[1] = bmul2_(b6 & M, sg8);
  a[2] = bmul2_(a4 & M, sg); b[2] = bmul2_(b4 & M, sg);
  a[3] = bmul2_((qa ^ a8) & M, sg8); b[3] = bmul2_((qb ^ b8) & M, sg8);
}

// ---------------------------------------------------------------- routing prologue (every CTA, identical result)
__device__ void route(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
#if !OKC_R2
#pragma unroll 8
  for (int i = tid; i < E; i += NT) {
    int e = __ldg(p.topk_ids + i) - p.lo;
    S.eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);
  }
#endif
  CTA_SYNC();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  }
  CTA_SYNC();
  if (warp == 0) {
    int c[NW];
    int tot = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }
    int incl = tot;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
    int off = incl - tot;
    S.cnt[lane] = tot;
    S.off[lane] = off;
    int o2 = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }
    // jobs: one per touched expert (cnt <= 8 when M <= 8), expert order
    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
    int si = nsj;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v2 = __shfl_up_sync(0xffffffffu, si, d);
      if (lane >= d) si += v2;
    }
    const int nsTot = __shfl_sync(0xffffffffu, si, 31);
    const int sj = si - nsj;
    if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }
    if (lane == 0) S.njS = nsTot;
    __syncwarp();
  }
  CTA_SYNC();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0) {
      const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
      S.ent[q] = (short)i;
      S.pos[i] = (short)q;
    } else if (i < i1) {
      S.pos[i] = -1;
    }
    __syncwarp();
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
    __syncwarp();
  }
  CTA_SYNC();
}

// ---------------------------------------------------------------- skinny path: shared-memory weight ring
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#if OKC_PRMTSC
// e4m3 scale byte b of `word` -> bf16x2(scale * 2^64) in both halves (exact for bytes 0x08..0x7E; prepare checks)
#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)

#if OKC_SC6
#define SC6M 0x03F003F0u
// chunk c's scale pair (rows g / g+8) from the lane's word W and half H; bits: W 0-5 f00, 6-11 f10, 12-15 f20[0:4],
// 16-21 f01, 22-27 f11, 28-31 f21[0:4]; H 0-1 f20[4:6], 2-7 f30, 8-9 f21[4:6], 10-15 f31
__device__ __forceinline__ uint32_t sc6_pair(uint32_t W, uint32_t H, int c, uint32_t C) {
  if (c == 0) return ((W << 4) & SC6M) | C;
  if (c == 1) return ((W >> 2) & SC6M) | C;
  if (c == 2) return (__byte_perm(W, H, 0x5341u) & SC6M) | C;
  return ((__byte_perm(H, 0u, 0x0100u) << 2) & SC6M) | C;
}
__device__ __forceinline__ uint32_t bf2_lo(uint32_t s) {
  uint32_t r;
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {l, l};\n}" : "=r"(r) : "r"(s));
  return r;
}
__device__ __forceinline__ uint32_t bf2_hi(uint32_t s) {
  uint32_t r;
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {h, h};\n}" : "=r"(r) : "r"(s));
  return r;
}
#endif
#endif
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}

template <bool PB>
__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int j, int rb, unsigned char* slot, uint64_t* bar) {
  const int rbs = PB ? RB_B : RB_A;
  const size_t blk = (size_t)S.jE[j] * rbs + rb;
  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;  // [32 KB codes | 4 KB scales]
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2HW_SFX " [%0], [%1], %2, [%3]" L2HW_OP ";\n"
               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2HW_ARG : "memory");
}

__device__ __forceinline__ unsigned char* xs_base() {
  return smem_raw + ((sizeof(Smem) + 127) / 128) * 128 + OKC_NS * UNIT_BYTES;
}
__device__ __forceinline__ unsigned char* xb_base(const Params& p) { return xs_base() + (OKC_XS ? p.M * HD * 2 : 0); }
#if OKC_BPF
static_assert(OKC_IL, "OKC_BPF needs the per-job split (job k of phase B = the CTA's k-th B job)");
// thread 0: the rows of phase-B job j (contiguous in inter) -> smem buffer, once every CTA's phase A of j is credited
// and every warp has loaded the previous job's rows (xempty phase j-1)
__device__ __forceinline__ void bpf_issue(const Params& p, Smem& S, int j) {
  while (ld_acquire(p.doneA + j) < RB_A) POLL_SLEEP();
  asm volatile("fence.proxy.async.global;\n" ::: "memory");  // other CTAs' generic inter stores -> our bulk copy
  if (j > 0) mbar_wait(&S.xempty, (uint32_t)((j - 1) & 1));
  const uint32_t bytes = (uint32_t)S.jC[j] * ID * 2;
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(&S.xfull)), "r"(bytes) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(smem_u32(xb_base(p))), "l"(p.inter + (size_t)S.jS[j] * ID), "r"(bytes), "r"(smem_u32(&S.xfull)) : "memory");
}
#endif
template <bool PB>
__device__ __forceinline__ void load_x_regs(const Params& p, const Smem& S, int j, int lane, int warp, uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], st = S.jS[j];
  const int r = g;
  if (r < cnt) {
    const bf16_t* row;
    if (PB) row = p.inter + (size_t)(st + r) * ID;
    else row = (OKC_XS ? reinterpret_cast<const bf16_t*>(xs_base()) : p.x) + (size_t)(S.ent[st + r] >> 3) * HD;
    const uint4* src = reinterpret_cast<const uint4*>(row + warp * (64 * NCH) + 16 * t);
    if (PB && OKC_BPF) {
      const uint4* sb = reinterpret_cast<const uint4*>(xb_base(p) + (size_t)r * ID * 2 + (warp * (64 * NCH) + 16 * t) * 2);
#pragma unroll
      for (int c = 0; c < NCH; ++c) { x[2 * c] = sb[c * 8]; x[2 * c + 1] = sb[c * 8 + 1]; }
      return;
    }
    if (!PB && OKC_XS) {
#pragma unroll
      for (int c = 0; c < NCH; ++c) { x[2 * c] = src[c * 8]; x[2 * c + 1] = src[c * 8 + 1]; }
      return;
    }
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      x[2 * c] = PB ? __ldcg(src + c * 8) : __ldg(src + c * 8);
      x[2 * c + 1] = PB ? __ldcg(src + c * 8 + 1) : __ldg(src + c * 8 + 1);
    }
  } else {
#pragma unroll
    for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0, 0, 0, 0);
  }
}

// unit i of this CTA's phase PB -> (job j, 16-row block rb); S.wsr = [A range, B range]
__device__ __forceinline__ void unit_map(const Smem& S, bool PB, int i, int& j, int& rb) {
#if OKC_CO
  const int* rc = S.wco + (PB ? 4 : 0);
  const int rbc = PB ? RB_B : RB_A, n0c = rc[1] - rc[0];
  if (i < n0c) { const int vc = rc[0] + i; j = vc / rbc; rb = vc - j * rbc; }
  else { j = S.njS - 1; rb = rc[2] + (i - n0c); }
  return;
#endif
  const int r0 = PB ? S.wsr[2] : S.wsr[0];
#if OKC_IL
  const int n = (PB ? S.wsr[3] : S.wsr[1]) - r0;   // the CTA's per-job range [r0, r0 + n), same for every job
  j = i / n; rb = r0 + (i - j * n);
#else
  const int rbs = PB ? RB_B : RB_A, v = r0 + i;     // range over the concatenated jobs
  j = v / rbs; rb = v - j * rbs;
#endif
}
__device__ __forceinline__ int nunits(const Smem& S, bool PB) {
#if OKC_CO
  const int* r = S.wco + (PB ? 4 : 0);
  return (r[1] - r[0]) + (r[3] - r[2]);
#endif
  const int n = PB ? S.wsr[3] - S.wsr[2] : S.wsr[1] - S.wsr[0];
  return OKC_IL ? n * S.njS : n;
}

__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, unsigned char* ring) {
  const int sl = q % OKC_NS;
  int j, rb;
  if (q < nA) { unit_map(S, false, q, j, rb); ring_issue<false>(p, S, j, rb, ring + sl * UNIT_BYTES, S.bars + sl); }
  else { unit_map(S, true, q - nA, j, rb); ring_issue<true>(p, S, j, rb, ring + sl * UNIT_BYTES, S.bars + sl); }
}

// The NW compute warps wait for data, compute, hand their partial sums over and pass one CTA barrier per unit; thread 0
// refills the slot; the helper warp runs every epilogue except the CTA's last OKC_WSBLK phase-B units.
__device__ __forceinline__ void l2pf_issue(const Params& p, const Smem& S) {
  const int nB = nunits(S, true);
  for (int k = OKC_NS; k < OKC_NS + OKC_L2PF && k < nB; ++k) {
    int j, rb;
    unit_map(S, true, k, j, rb);
    const unsigned char* src = p.wBu + ((size_t)S.jE[j] * RB_B + rb) * (size_t)UNIT_BYTES;
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(src), "r"(UNIT_BYTES) : "memory");
  }
}
template <bool PB>
__device__ void skinny_ring_ws(const Params& p, Smem& S, unsigned char* ring, uint64_t* bars, int seq0) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)
#if OKC_SC6
  const uint32_t sc6c = 0x60006000u + p.zero;  // opaque bias in a register: (x & mask) | bias is one LOP3
#endif
  (void)k16;
  const int nU = nunits(S, PB);
  uint4 x0[2 * NCH];
  int curj = -1, pj = 0;
  float lgs = 0.f;
#ifdef OKC_DEBUG
  long long cw = 0, cc = 0, c0 = 0, cx = 0, ce = 0, cwk = 0, cs = 0;  // cwk: this warp's data -> partial stored  // thread 0 cycles: waiting for a full slot / data -> unit end /
                                                     // unit end -> next slot wait (refill issue, hand-off, loop top)
#endif
  uint32_t lnw0 = 0u, lnw1 = 0u;
  for (int i = 0; i < nU; ++i) {
    int j, rbl;
    unit_map(S, PB, i, j, rbl);
    if (PB && (unsigned)(warp - 2) < OKC_WSBLK && i == nU - 1 - (warp - 2)) {  // (booth-algo PLE) warps 2 / 3
      const int n0l = rbl * 16 + (lane >> 2);
      lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);
      lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);
    }
#if OKC_BPF
    if (PB && i == 0 && tid == 0 && S.njS < 2) bpf_issue(p, S, 0);  // (see below)
#endif
    if (j != curj) {
      curj = j;
      if (PB) {
#if OKC_BPF
        mbar_wait(&S.xfull, (uint32_t)(j & 1));
#else
#if OKC_POLL1
        if (lane == 0) {
          if (warp == 2) {  // (booth-algo PLE) the doneA poller on SMSP 2 (no helper warp there)
            while (ld_acquire(p.doneA + j) < RB_A) POLL_SLEEP();
            asm volatile("st.release.cta.shared.b32 [%0], %1;\n" ::"r"(smem_u32(&S.jok)), "r"(j + 1) : "memory");
          } else {
            int v;
            do {
              asm volatile("ld.acquire.cta.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(&S.jok)) : "memory");
              if (v > j) break;
              __nanosleep(32);
            } while (true);
          }
        }
#else
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) POLL_SLEEP(); }
#endif
        __syncwarp();
#endif
        if (i == 0) DBG(6);
      }
      bool same = false;
      if (!PB && OKC_XSKIP && i > 0) {  // previous job jp = j - 1 in IL order (any earlier job otherwise)
        const int g = lane >> 2, jp = pj;
        const bool eq = S.jC[j] == S.jC[jp] && (g >= S.jC[j] || (S.ent[S.jS[j] + g] >> 3) == (S.ent[S.jS[jp] + g] >> 3));
        same = __all_sync(0xffffffffu, eq);
      }
      if (!same) load_x_regs<PB>(p, S, j, lane, warp, x0);
#ifdef OKC_DEBUG
      if (!PB && i == 0 && tid == 0 && p.dbg) { asm volatile("" ::"r"(x0[0].x)); p.dbg[blockIdx.x * 48 + 34] = gtimer(); }
#endif
      pj = j;
#if OKC_BPF
      if (PB) { __syncwarp(); if (lane == 0) mbar_arrive1(&S.xempty); }
#endif
    }
#if OKC_BPF
    if (tid == 0) {  // one unit ahead: the next B job's rows (phase A's last unit fetches B job 0)
      const int nB = nunits(S, true), nBj = S.wsr[3] - S.wsr[2];
      // B job 0 during A's last unit when job 0's phase A is already credited here (njS >= 2: the last A unit is the
      // last job's); with one job, at the start of phase B (waiting earlier would deadlock on our own credit)
      if (!PB && i == nU - 1 && nB > 0 && S.njS >= 2) bpf_issue(p, S, 0);
      if (PB && i + 1 < nU && (i + 1) % nBj == 0) bpf_issue(p, S, (i + 1) / nBj);
    }
#endif
    if (OKC_L2PF && OKC_L2PFAT && !PB && tid == 0 && i == max(0, nU - 1 - OKC_L2PFAT)) l2pf_issue(p, S);
    const int q = seq0 + i;
    const int sl = q % OKC_NS;
#ifdef OKC_DEBUG
    const long long ta = clock64();
    if (i > 0) cx += ta - ce;
#endif
    mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1));
#ifdef OKC_DEBUG
    c0 = clock64(); cw += c0 - ta; cs = c0;
    if (!PB && i == 0 && tid == 0 && p.dbg) p.dbg[blockIdx.x * 48 + 35] = gtimer();
#endif
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if OKC_SC6
    const uint32_t scw6 = *reinterpret_cast<const uint32_t*>(slot + UNIT_CODES + (warp * 32 + lane) * 4);
    const uint32_t sch6 = *reinterpret_cast<const unsigned short*>(slot + UNIT_CODES + 2048 + (warp * 32 + lane) * 2);
#define SCW(c) 0u
#elif OKC_NW == 16
    // the 512-K slice of warp pair (2i, 2i+1): this warp's chunks are (warp & 1) * 4 + c, i.e. scale words 2 (warp & 1) + c / 2
    const uint2 sc = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
#define SCW(c) ((c) < 2 ? sc.x : sc.y)
#else
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#define SCW(c) ((c) < 4 ? ((c) < 2 ? sc.x : sc.y) : ((c) < 6 ? sc.z : sc.w))
#endif
#if OKC_ER || OKC_SWP == 1
    uint4 wv[NCH];
#pragma unroll
    for (int c = 0; c < NCH; ++c) wv[c] = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#endif
#if OKC_ER
    // (the arrive asm has a memory clobber and release semantics: the loads are ordered before the refill)
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wse + sl);
    if (!OKC_HI && tid == 0) {
      const int nA = nunits(S, false), N = nA + nunits(S, true);
      if (q + OKC_NS < N) {
        mbar_wait(S.wse + sl, (uint32_t)((q / OKC_NS) & 1));
        ws_issue(p, S, q + OKC_NS, nA, ring);
      }
    }
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
#if OKC_ER || OKC_SWP == 1
      const uint4 w = wv[c];
#else
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#endif
#if OKC_SC6
      const uint32_t sgp = sc6_pair(scw6, sch6, c, sc6c);
      const uint32_t sg = bf2_lo(sgp), sg8 = bf2_hi(sgp);
#elif OKC_PRMTSC
      const uint32_t swd = SCW(c);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#else
      const uint32_t sw = SCW(c) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
#if OKC_SWP && OKC_S4 && OKC_PRMTSC && !OKC_DIAG
#pragma unroll
      for (int st = 0; st < 4; st += 2) {
        uint32_t ra[4], rb[4];
        dq4x2_s(ww[st], ww[st + 1], sg, sg8, ra, rb);
        mma_bf16(st == 0 ? acc : acc3, ra[0], ra[1], ra[2], ra[3], b[2 * st], b[2 * st + 1]);
        mma_bf16(st == 0 ? acc2 : acc4, rb[0], rb[1], rb[2], rb[3], b[2 * st + 2], b[2 * st + 3]);
      }
      if (false)
#endif
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        uint32_t r0, r1, r2, r3;
#if OKC_DIAG == 2  // timing diagnostic (wrong results): no dequant, the raw words feed the MMA
        r0 = ww[st]; r1 = ww[st] ^ sg; r2 = ww[st] ^ sg8; r3 = ww[st] + 1u;
        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, r0, r1, r2, r3, b[2 * st], b[2 * st + 1]);
#else
        dq4(ww[st], r0, r1, r2, r3);
#if OKC_DIAG == 1  // timing diagnostic (wrong results): dequant + scale, no MMA (results folded into the accumulator)
        float* ac = st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4;
        ac[0] += __uint_as_float((bmul2(r0, sg) ^ bmul2(r1, sg8) ^ bmul2(r2, sg) ^ bmul2(r3, sg8) ^ b[2 * st] ^ b[2 * st + 1]) & 0x3F7FFFFFu);
#else
        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg),
                 bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
#endif
#endif
      }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    const int bb = q % NRB;
    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));  // the helper has consumed this buffer's previous unit
#if OKC_PR
    if (warp >= NPART) {  // hand the partial to warp - 8 (bar.arrive: release of the store to the partner's bar.sync)
      *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
      // bar.sync, not bar.arrive: a non-blocking arrive lets this warp arrive for two units before its partner syncs
      // once (2 x 32 arrivals complete the 64-thread barrier by themselves) -> desynchronised pair, deadlock
      asm volatile("bar.sync %0, 64;\n" ::"r"(3 + warp - NPART) : "memory");
    } else {
      asm volatile("bar.sync %0, 64;\n" ::"r"(3 + warp) : "memory");
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][warp + NPART][lane][0]);
      *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0] + t.x, acc[1] + t.y, acc[2] + t.z, acc[3] + t.w);
    }
#else
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
#endif
#ifdef OKC_DEBUG
    if (!PB && i == 0 && tid == 0 && p.dbg) p.dbg[blockIdx.x * 48 + 36] = gtimer();
    cwk += clock64() - cs;  // (includes the wsre wait before the store: ~0 when the helper keeps up)
#endif
#if OKC_ER
    __syncwarp();
    if (lane == 0 && warp < NPART) mbar_arrive1(S.wsrf + bb);   // every unit's partials, also the last ones (warps 0..K-1 wait on it)
#else
    CTA_SYNC();
#ifdef OKC_DEBUG
    ce = clock64(); cc += ce - c0;
#endif
    if (tid == 0) {
      const int nA = nunits(S, false), N = nA + nunits(S, true);
      if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, ring);
      if (!(PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);   // the last units stay with warps 0..K-1
    }
#endif
  }
  if (OKC_L2PF && !OKC_L2PFAT && !PB && tid == 0) l2pf_issue(p, S);
#ifdef OKC_DEBUG
  if (tid == 0 && p.dbg && nU > 0) {  // per-unit averages (cycles) of phase A (slots 8, 9) and phase B (10, 11)
    p.dbg[blockIdx.x * 48 + 8 + 2 * PB] = (unsigned long long)(cw / nU);
    p.dbg[blockIdx.x * 48 + 9 + 2 * PB] = (unsigned long long)(cc / nU);
    p.dbg[blockIdx.x * 48 + 14 + PB] = (unsigned long long)(nU > 1 ? cx / (nU - 1) : 0);
  }
  if (!PB && lane == 0 && p.dbg && nU > 0) p.dbg[blockIdx.x * 48 + 16 + (warp & 7)] = (unsigned long long)(cwk / nU);
#endif
  if (PB && (unsigned)(warp - 2) < OKC_WSBLK && warp - 2 < nU) {  // (booth-algo PLE) the CTA's last units on warps 2 / 3
    const int ul = nU - 1 - (warp - 2);
    const int q = seq0 + ul, bb = q % NRB;
    int j, rb;
    unit_map(S, true, ul, j, rb);
    const int gg = lane >> 2, tt = lane & 3;
#if OKC_ER
    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));  // all warps' partials of unit q
#endif
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NPART; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    const int cnt = S.jC[j], st = S.jS[j];
    const int n0 = rb * 16 + gg;
    const float gsc = lgs * TWO62;
    const float nw0 = 1.f + __uint_as_float(lnw0 << 16), nw1 = 1.f + __uint_as_float(lnw1 << 16);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = 2 * tt + h;
      const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
      float sq = v0f * v0f + v1f * v1f;
      if (tk < cnt) {
        p.ybuf[(size_t)(st + tk) * HD + n0] = v0f;
        p.ybuf[(size_t)(st + tk) * HD + n0 + 8] = v1f;
      }
      sq += __shfl_xor_sync(0xffffffffu, sq, 4);
      sq += __shfl_xor_sync(0xffffffffu, sq, 8);
      sq += __shfl_xor_sync(0xffffffffu, sq, 16);
      if (gg == 0 && tk < cnt) ss_add(&ss_cur()[st + tk], sq);
    }
  }
}

__device__ void credit_warp(const Params& p, Smem& S) {
  const int lane = threadIdx.x & 31;
  WS_JOIN();  // routing tables and this CTA's ranges are ready
  if (lane == 0) {
    const int nA = nunits(S, false);
    int i = 0;
    while (i < nA) {  // the CTA's phase-A units come in one contiguous group per job
      int j, rb, k = i + 1;
      unit_map(S, false, i, j, rb);
      for (; k < nA; ++k) { int jk, rk; unit_map(S, false, k, jk, rk); if (jk != j) break; }
      const int cnt = k - i;
      int v;
      while (true) {
        asm volatile("ld.acquire.cta.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(&S.jdone[j])) : "memory");
        if (v >= cnt) break;
        __nanosleep(32);
      }
      __threadfence();  // gpu scope: covers the helpers' inter stores (observed through the CTA-scope acquire)
      atomicAdd(p.doneA + j, cnt);
      DBGT(7);
      i = k;
    }
  }
  __syncwarp();
  WS_JOIN();
}

__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring, int hidx) {
  const int lane = threadIdx.x & 31;
  WS_JOIN();  // routing tables and this CTA's ranges are ready
  const int a0 = S.wsr[0], a1 = S.wsr[1];
  const int nA = nunits(S, false), nB = nunits(S, true), N = nA + nB;
  if (hidx == 0 && lane == 0)
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, ring);
  const int qlastA = nA > hidx ? hidx + ((nA - 1 - hidx) / NH) * NH : -1;  // this helper's last phase-A unit
  int cntj = 0;  // OKC_CO
  const int gg = lane >> 2, tt = lane & 3;
  const int Nh = N - min(OKC_WSBLK, nB);
  static_assert(!OKC_HI || OKC_ER, "OKC_HI needs the early-release barriers (OKC_ER)");
  static_assert(!OKC_HI || OKC_NS >= OKC_WSBLK, "the helper issues refills only while it runs epilogues");
#ifdef OKC_DEBUG
  long long hw1 = 0, hw2 = 0, hb = 0, hl = clock64();  // helper cycles: wse wait / wsrf wait / busy (per unit)
#endif
  for (int q = hidx; q < Nh; q += NH) {
#ifdef OKC_DEBUG
    long long hc = clock64(); hb += hc - hl;
#endif
    if (OKC_HI && q + OKC_NS < N) {  // every compute warp has its codes of unit q in registers: refill its slot
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));
#ifdef OKC_DEBUG
      { const long long t = clock64(); hw1 += t - hc; hc = t; }
#endif
      if (lane == 0) ws_issue(p, S, q + OKC_NS, nA, ring);
    }
    const bool PB = q >= nA;
    int j, rb;
    unit_map(S, PB, PB ? q - nA : q, j, rb);
    const int bb = q % NRB;
#ifdef OKC_DEBUG
    { const long long t = clock64(); hb += t - hc; hc = t; }
#endif
    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));
#ifdef OKC_DEBUG
    hl = clock64(); hw2 += hl - hc;
    if (q == nA - 1 && lane == 0 && p.dbg && nA > 0) {
      p.dbg[blockIdx.x * 48 + 24] = hw1 / nA; p.dbg[blockIdx.x * 48 + 25] = hw2 / nA; p.dbg[blockIdx.x * 48 + 26] = hb / nA;
    }
#endif
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NPART; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wsre + bb);  // buffer free again
    // sm: (row gg, token 2tt), (row gg, token 2tt+1), (row gg+8, token 2tt), (row gg+8, token 2tt+1)
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    if (!PB) {
      const float gsc = p.gsA[ce] * TWO62;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        if (tk < cnt) {
          const float gt = (h ? sm.y : sm.x) * gsc, up = (h ? sm.w : sm.z) * gsc;
          p.inter[(size_t)(st + tk) * ID + rb * 8 + gg] = f2bf(__fdividef(gt, 1.f + __expf(-gt)) * up);
        }
      }
#if OKC_CW
      __syncwarp();
      if (lane == 0) { __threadfence_block(); atomicAdd(&S.jdone[j], 1); }  // (fence.cta + add: CTA-scope release)
#elif OKC_IL
      if (rb == a1 - 1) {  // this CTA's last unit of job j: credit its units
        __threadfence();
        __syncwarp();
        if (lane == 0) { atomicAdd(p.doneA + j, a1 - a0); DBGT(7); }
      }
#elif OKC_CO
      ++cntj;  // this helper's units of job j so far
      int jn = -1;
      if (q + NH < nA) { int rbn; unit_map(S, false, q + NH, jn, rbn); }
      if (jn != j) {  // this helper's last unit of job j in this CTA: credit them
        if (!OKC_RREL) __threadfence();
        __syncwarp();
        if (lane == 0) { if (OKC_RREL) red_release(p.doneA + j, cntj); else atomicAdd(p.doneA + j, cntj); DBGT(7); }
        cntj = 0;
      }
#else
      if (q == qlastA) {  // this helper's phase A is done: credit its units (q = hidx mod NH) to the jobs' counters
        if (!OKC_RREL) __threadfence();
        __syncwarp();  // (RREL: orders the other lanes' inter stores before lane 0's release)
        if (lane == 0) {
          const int jf = a0 / RB_A, jl = (a1 - 1) / RB_A;
          for (int jj = jf; jj <= jl; ++jj) {
            const int a = max(a0, jj * RB_A) - a0, b = min(a1, (jj + 1) * RB_A) - a0;  // unit indices [a, b)
            const int n = NH == 1 ? b - a : (b - hidx + NH - 1) / NH - (a - hidx + NH - 1) / NH;  // (a >= 0, b > a)
            if (n > 0) { if (OKC_RREL) red_release(p.doneA + jj, n); else atomicAdd(p.doneA + jj, n); }
          }
          DBGT(7);
        }
      }
#endif
    } else {
      const float gsc = p.gsB[ce] * TWO62;
      const int n0 = rb * 16 + gg;
      const float nw0 = 1.f + bf2f(p.normw[n0]), nw1 = 1.f + bf2f(p.normw[n0 + 8]);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          p.ybuf[(size_t)(st + tk) * HD + n0] = v0f;
          p.ybuf[(size_t)(st + tk) * HD + n0 + 8] = v1f;
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) ss_add(&ss_cur()[st + tk], sq);
      }
    }
  }
  if (!OKC_RREL) __threadfence();
  WS_JOIN();  // every epilogue store of this CTA is done before the grid barrier
}

}  // namespace okc

using namespace okc;

extern "C" __global__ void __launch_bounds__(NTL, 1) moe_bs1(const __grid_constant__ Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  unsigned char* ring = smem_raw + ((sizeof(Smem) + 127) / 128) * 128;
  const int tid = threadIdx.x;
  DBG(0);
#ifdef OKC_DEBUG
  if (tid == 0 && p.dbg) p.dbg[blockIdx.x * 48 + 12] = clock64();
#endif
  if (OKC_CW && tid >= NT + 32 * NH) { credit_warp(p, S); return; }
  if (tid >= NT) { ws_helper(p, S, ring, (tid - NT) >> 5); return; }
#if OKC_XS
  if (tid >= NT - 64 && tid < NT - 32) {  // warp 6: the M token rows into smem (16 B cp.async, one group)
    const uint32_t xs = smem_u32(xs_base());
    for (int i = tid & 31; i < p.M * (HD * 2 / 16); i += 32)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(xs + i * 16), "l"(reinterpret_cast<const char*>(p.x) + (size_t)i * 16) : "memory");
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  }
#endif
  // M <= 8: every touched expert is one job, in expert order, so this CTA's first units follow from the touched-expert
  // mask alone; the last warp issues them before routing, off the cold-start critical path
  if (tid >= NT - 32) {
    const int ln = tid & 31;
    uint32_t m = 0;
    const int E8 = p.M * 8;
    const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;
#if OKC_R2
    const int gen = ln == 1 ? *reinterpret_cast<volatile const int*>(p.ctr + 3) : 0;
#endif
    if (ln == 0) {
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_ER ? NPART : 1); mbar_init(S.wsre + k, 1); }
      mbar_init(&S.xfull, 1); mbar_init(&S.xempty, NW);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (ln < E8) { const int e = ev0 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    if (ln + 32 < E8) { const int e = ev1 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    m = __reduce_or_sync(0xffffffffu, m);
    if (ln == 0) DBGT(32);
#if OKC_R2
    if (ln < E8) { const int e = ev0 - p.lo; S.eid[ln] = (signed char)((e >= 0 && e < p.nloc) ? e : -1); }
    if (ln + 32 < E8) { const int e = ev1 - p.lo; S.eid[ln + 32] = (signed char)((e >= 0 && e < p.nloc) ? e : -1); }
    if (ln == 1) { S.gen = gen; S.ssp = (gen & 1) ? p.ss1 : p.ss; }
#endif
    if (ln == 0) {
      const float rG = __fdividef(1.f, (float)gridDim.x);
#if OKC_IL
      const int r0 = muldiv_g(RB_A, blockIdx.x, gridDim.x, rG), r1 = muldiv_g(RB_A, blockIdx.x + 1, gridDim.x, rG);
      const int n = m ? min(OKC_FAST1, r1 - r0) : 0;
#elif OKC_CO
      // the first segment: A of experts 0..n-2 (or, with one expert, its own even split)
      const int ne = __popc(m), nS = ne >= 2 ? (ne - 1) * RB_A : RB_A;
      // (one expert: the first segment is the last expert's, split with the rotated CTA index under OKC_COROT)
      const int cf = (ne < 2 && OKC_COROT) ? ((int)blockIdx.x + (int)gridDim.x / 2) % (int)gridDim.x : (int)blockIdx.x;
      const int v0 = muldiv_g(nS, cf, gridDim.x, rG), v1 = muldiv_g(nS, cf + 1, gridDim.x, rG);
      const int n = ne ? min(OKC_FAST1, v1 - v0) : 0;
#else
      const int nS = __popc(m) * RB_A;
      const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
      const int n = min(OKC_FAST1, v1 - v0);
#endif
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      for (int i = 0; i < n; ++i) {
#if OKC_IL
        const int e = __ffs(m) - 1, rbi = r0 + i;
#else
        const int v = v0 + i;
        const int e = (int)__fns(m, 0, (OKC_CO && __popc(m) == 1 ? 0 : (v >> RB_A_LOG)) + 1), rbi = v & (RB_A - 1);
#endif
        const unsigned char* src = p.wAu + ((size_t)e * RB_A + rbi) * (size_t)UNIT_BYTES;
        unsigned char* slot = ring + i * UNIT_BYTES;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_BYTES) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2HW_SFX " [%0], [%1], %2, [%3]" L2HW_OP ";\n"
                     ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(S.bars + i)) L2HW_ARG : "memory");
      }
      S.preissued = n > 0 ? n : 0;
      for (int k = 0; k < JMAX; ++k) S.jdone[k] = 0;
      DBGT(33);
      S.jok = 0;
    }
  }
  // pull every token row of x into L2 now (one 128 B line per thread-iteration); the jobs read them later
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
#if !OKC_PRMTSC
  for (int i = tid; i < 256; i += NT) {  // fp8 e4m3 code -> bf16x2(value * 2^64), computed (no global load)
    const int sgn = i >> 7, ex = (i >> 3) & 15, mt = i & 7;
    uint32_t b;
    if (ex == 15 && mt == 7) {
      b = 0xFFFFu;
    } else {
      float v = ex == 0 ? (float)mt * 0x1p-9f : (1.f + (float)mt * 0.125f) * __int_as_float((ex - 7 + 127) << 23);
      v *= 0x1p64f;
      b = __float_as_uint(sgn ? -v : v) >> 16;
    }
    S.lut[i] = b | (b << 16);
  }
#endif
  if (!OKC_R2 && tid == 0) {
    // the generation can only change at this launch's grid barrier, which every CTA reaches after this point
    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
    S.gen = gen;
    S.ssp = (gen & 1) ? p.ss1 : p.ss;
  }
  route(p, S);
  DBG(1);
  {  // the previous launch's ss copy and barrier counter are the next launch's: zero them now (this CTA's share)
    float* other = (S.gen & 1) ? p.ss : p.ss1;
    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
  }
#if OKC_XS
  asm volatile("cp.async.wait_all;\n" ::: "memory");  // (only warp 6 has groups) visible to all after WS_JOIN
#endif
  if (tid == 0) {  // this CTA's unit ranges for the helper warp
    const int G = gridDim.x, c = blockIdx.x;
    const float rG = __fdividef(1.f, (float)G);
    const int nA = OKC_IL ? RB_A : S.njS * RB_A, nB = OKC_IL ? RB_B : S.njS * RB_B;
    S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);
    S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);
#if OKC_CO
    const int n1 = S.njS > 0 ? S.njS - 1 : 0, last = S.njS > 0 ? 1 : 0;
    S.wco[0] = muldiv_g(n1 * RB_A, c, G, rG); S.wco[1] = muldiv_g(n1 * RB_A, c + 1, G, rG);
    const int cr = OKC_COROT ? (c + G / 2) % G : c;
    S.wco[2] = muldiv_g(last * RB_A, cr, G, rG); S.wco[3] = muldiv_g(last * RB_A, cr + 1, G, rG);
    S.wco[4] = muldiv_g(n1 * RB_B, c, G, rG); S.wco[5] = muldiv_g(n1 * RB_B, c + 1, G, rG);
    S.wco[6] = muldiv_g(last * RB_B, cr, G, rG); S.wco[7] = muldiv_g(last * RB_B, cr + 1, G, rG);
#endif
  }
  WS_JOIN();
  {
    skinny_ring_ws<false>(p, S, ring, S.bars, 0);
    DBG(2);
    skinny_ring_ws<true>(p, S, ring, S.bars, nunits(S, false));
    DBG(3);
  }
  WS_JOIN();  // the helper's last epilogue stores are visible
#ifdef OKC_DEBUG
  if (tid == 0 && p.dbg) p.dbg[blockIdx.x * 48 + 27] = gtimer();  // helpers done (their last epilogues)
#endif
  // the CTA's first final item: its routing (pos) and route weights are inputs, so they load before the barrier
  constexpr int FSEGP = HD / (NT * 4);
  const int itp = blockIdx.x;
  const bool hasp = itp < p.M * FSEGP;
  const int tkp = hasp ? itp / FSEGP : 0;
  int qvp[8];
  float wvp[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    qvp[s] = hasp ? (int)S.pos[tkp * 8 + s] : -1;
    wvp[s] = (qvp[s] >= 0) ? __ldg(p.topk_w + tkp * 8 + s) : 0.f;
  }
  CTA_SYNC();
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    int old;
    if (OKC_RREL) old = atom_release(bc, 1);  // (after the CTA barrier: covers every thread's stores, cumulatively)
    else { __threadfence(); old = atomicAdd(bc, 1); }
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
#ifdef OKC_DEBUG
    if (p.dbg) p.dbg[blockIdx.x * 48 + 28] = gtimer();  // barrier arrival returned
#endif
    while (ld_acquire(bc) < (int)gridDim.x) POLL_SLEEP();
  }
  CTA_SYNC();
  DBG(4);
  {  // phases A and B are over everywhere: zero the per-launch flags for the next launch (this CTA's share)
    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
  }
  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]; item = (token, 1024-column segment), thread = 4 columns
  constexpr int FSEG = HD / (NT * 4);
  if (hasp) {
    const int col = (itp % FSEG) * (NT * 4) + tid * 4;
    float ssv[8];
    float4 yv[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      ssv[s] = qvp[s] >= 0 ? __ldcg(ss_cur() + qvp[s]) : 0.f;
      yv[s] = qvp[s] >= 0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)qvp[s] * HD + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (qvp[s] >= 0) {
        const float r = wvp[s] * rsqrtf(ssv[s] * (1.f / HD) + 1e-8f);
        acc.x += r * yv[s].x; acc.y += r * yv[s].y; acc.z += r * yv[s].z; acc.w += r * yv[s].w;
      }
    }
    uint2 o;
    o.x = f2bf2(acc.x, acc.y);
    o.y = f2bf2(acc.z, acc.w);
    *reinterpret_cast<uint2*>(p.out + (size_t)tkp * HD + col) = o;
  }
  for (int it = blockIdx.x + gridDim.x; it < p.M * FSEG; it += gridDim.x) {
    const int tk = it / FSEG, col = (it % FSEG) * (NT * 4) + tid * 4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
        const float4 v = __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD + col));
        acc.x += r * v.x; acc.y += r * v.y; acc.z += r * v.z; acc.w += r * v.w;
      }
    }
    uint2 o;
    o.x = f2bf2(acc.x, acc.y);
    o.y = f2bf2(acc.z, acc.w);
    *reinterpret_cast<uint2*>(p.out + (size_t)tk * HD + col) = o;
  }
  DBG(5);
#ifdef OKC_DEBUG
  if (tid == 0 && p.dbg) p.dbg[blockIdx.x * 48 + 13] = clock64();
#endif
}

extern "C" __global__ void query_smem(int* out) { out[0] = (int)sizeof(okc::Smem); }
'''
_B1C_FLAGS = ["-std=c++20", "--expt-relaxed-constexpr", "-DOKC_PRMTSC=1", "-DOKC_NS=3", "-DOKC_S4=1", "-DOKC_NW=16", "-DOKC_ER=1",
        "-DOKC_HI=1", "-DOKC_NH=2", "-DOKC_POLL1=1", "-DOKC_CW=1", "-DOKC_CO=1", "-DOKC_XSKIP=1", "-DOKC_COROT=1",
        "-DOKC_SC6=1", "-DOKC_L2HW=1", "-DOKC_SSRED=1"]
_cu_add("b1c6", _B1C_SRC, ["moe_bs1", "query_smem"], _B1C_FLAGS)
_cu_add("b1c6w0", _B1C_SRC, ["moe_bs1", "query_smem"], _B1C_FLAGS + ["-DOKC_WSBLK=0"])
_WG6_SRC = r'''// Ported from vjeux/okc-2026 muse_moe_w4a16.py (commit f35a41e, Copyright Christopher Chedeau), Apache-2.0
// (see LICENSE-vjeux-okc-2026 in the reference kit): its CUDA source near-verbatim, built as the MAIN variant
// (-DOKC_NW=16 -DOKC_FAST1=0 -DOKC_EPI4=0 -DOKC_WGS=1 -DOKC_DQ7=1 -DOKC_PRMTSC=1 -DOKC_NS=3 -DOKC_NSF=3, fixed below).
// Changes from the original: NVRTC instead of load_inline (no <type_traits>, <cuda_runtime.h>, <stdint.h>;
// std::true_type / false_type replaced by a local tag), the C++/torch launcher replaced by wgs_query (Params layout
// and shared-memory size for the Python host, design/largem/sub_wgs.py).
#define OKC_NW 16
#define OKC_FAST1 0
#define OKC_EPI4 0
#define OKC_WGS 1
#define OKC_DQ7 1
#define OKC_PRMTSC 1
#define OKC_NS 3
#define OKC_NSF 3
// ---------------------------------------------------------------- roadmap
// Compile-time knobs (the OKC_* values the host actually passes, plus
// defaults for the rest) -> Params / Smem -> small helpers (dequant,
// mma, mbarrier, L2 hints) -> route() -> skinny ring (two variants:
// dynamic-pool SKDYN / static, see below) -> fat stream (cp.async +
// mma.sync, wgmma variant) -> WS helper warp -> WGS (RS-wgmma,
// producer/consumer) -> run_phase -> moe_fused -> C++ launcher okc_run.
// v2: dead #if branches pruned for the only builds the host compiles
// (MAIN / TINY / TINY2 / MID, each with and without -DOKC_PRMTSC=1, plus
// the MAIN fallback; BW with no -D), sm_90a only; dead functions,
// defines and BW switch cases removed. Taken-path code is unchanged.
// muse_moe_w4a16 v2: one persistent kernel: routing prologue, GEMM1+SwiGLU, GEMM2+norm stats, final norm/sum.
#include <cuda_bf16.h>
#include <stdint.h>
#define OKC_DEBUG 0
#define OKC_USE_TMA 1
#ifndef OKC_NACC
#define OKC_NACC 2
#endif
#define OKC_RLOAD 1  // routing: all topk_ids loads issued before the smem stores
                     // OKC_FTSC2; the TINY builds measured -0.5%, so off by default)
#define OKC_F1EARLY 1  // tiny builds: FAST1 warp issues its topk loads before lane 0's barrier inits
#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)
#ifndef OKC_FINX
#define OKC_FINX 1  // booth-algo: the final pass as one __noinline__ function (2: two tokens per iteration)
#endif
#ifndef OKC_FINCOL
#define OKC_FINCOL 1
#endif
#define OKC_WGMIN 9
#define OKC_XPRE 1
#define FAST1_ARCH 1
#ifndef OKC_FAST1
#define OKC_FAST1 3
#endif
#define FAST1_ON (OKC_FAST1 > 0 && OKC_TINY && FAST1_ARCH && OKC_USE_TMA)
#ifndef OKC_CPFF
#define OKC_CPFF 1
#endif
#ifndef OKC_FCOSTBB
#define OKC_FCOSTBB OKC_FCOSTB
#endif
#define OKC_FCOSTSB OKC_FCOST
#define OKC_DYN 1
#ifndef OKC_DYNK
#define OKC_DYNK 4
#endif
#define OKC_TDYN 0
#define SKDYN (OKC_DYN && (!OKC_TINY || OKC_TDYN) && FAST1_ARCH && OKC_USE_TMA && OKC_SKT == 8 && !OKC_XPF && !OKC_NOLOAD)
#define OKC_FT_T 64
#ifndef OKC_SPLIT
#define OKC_SPLIT 0  // skinny-only build with experts of > SK_T tokens split into <= SK_T-token jobs (MID, Oct 26)
#endif
#ifndef OKC_TINY
#define OKC_TINY 0
#endif
#ifndef OKC_NW
#define OKC_NW 8
#endif
#ifndef OKC_EARLYN
#define OKC_EARLYN 1
#endif
#define OKC_BIGM 64
#define OKC_XPF 0
#ifndef OKC_CPF
#define OKC_CPF 1
#endif
#define OKC_FATSTATIC 1
#define OKC_FCOST 40
#ifndef OKC_FCOSTB
#define OKC_FCOSTB 40
#endif
#ifndef OKC_WS
#define OKC_WS 0  // tiny build: one extra helper warp issues the ring's TMA copies and runs every skinny epilogue
#endif
#define OKC_WGSX 0  // dev: 1 = WGS without the wgmma, 2 = WGS phases skipped
#ifndef OKC_WGS
#define OKC_WGS 0  // tiny build on RS-wgmma: 4 consumer warpgroups split K of 64-row units, plus a TMA producer warp
#endif
#define SILU_DIV(a, b) __fdividef((a), (b))
#ifndef OKC_UWARP
#define OKC_UWARP 1  // warp index through a shuffle, so ptxas can keep warp-derived values in uniform registers
#endif
#if OKC_UWARP
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
#else
#define WARP_IDX(t) ((t) >> 5)
#endif
#ifndef OKC_PRMTSC
#define OKC_PRMTSC 0
#endif
#ifndef OKC_FINPF
#define OKC_FINPF 0   // skinny builds: final item's topk_w / pos before the barrier, ss + ybuf loads batched (Oct 26, bf16)
#endif
#define OKC_WSNR 4  // partial-sum buffers between the compute warps and the helper warp
#define OKC_NOLOAD 0

template <bool V> struct okc_tag { static constexpr bool value = V; };
namespace okc {

#ifndef OKC_L2H
#define OKC_L2H 1
#endif
#if OKC_L2H
// L2 policies (CUTLASS CacheHintSm90): weights stream through once (evict first); inter and ybuf are re-read later in
// the same call (evict last). Hints only: the math and the memory traffic's results are unchanged.
#define L2H_SUFFIX ".L2::cache_hint"
#define L2H_OPERAND ", %4"
#define L2H_ARG , "l"(0x12F0000000000000ull)
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void st_keep_f32(float* a, float v) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
}
#else
#define L2H_SUFFIX ""
#define L2H_OPERAND ""
#define L2H_ARG
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) { *a = v; }
__device__ __forceinline__ void st_keep_f32(float* a, float v) { *a = v; }
#endif

constexpr int HD = 4096, ID = 4096;
constexpr int NW = OKC_NW, NT = NW * 32;
#ifndef WGS_RAB
#define WGS_RAB 0  // (wgs-x RAB) phase-B split shares red.add into zeroed ybuf rows
#endif
#ifndef IMB_BPF
#define IMB_BPF 1
#endif
#define IMB_BPF_ON (IMB_BPF != 0)
#ifndef WGS_TREL
#define WGS_TREL 0  // (wgs-x TREL) the tagged phase-A finisher's doneAs release by the releaser warp
#endif
#ifndef IMB_XR
#define IMB_XR 1
#endif
constexpr int NTL = NT + (OKC_WGS ? 64 + 32 * IMB_XR : OKC_WS ? 32 : 0);  // + helper warp (WS) | weights and x producer warps (WGS)  // launched: NT compute threads (+ helper warp | WGS producer warp + epilogue warpgroup)
constexpr int NRB = OKC_WS ? OKC_WSNR : 2;   // cross-warp partial-sum buffers
#if OKC_WS || OKC_WGS
// CTA barrier over the NT compute threads only (the helper warp syncs with them through mbarriers and barrier 2)
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
#else
#define CTA_SYNC() __syncthreads()
#endif
constexpr int NCH = 64 / NW;     // 64-K chunks per warp in a skinny unit (4096 / NW K per warp)
#define OKC_SKT 8
constexpr int SK_T = OKC_SKT;   // max tokens of a skinny job (8: 1 n-tile; 16: 2 n-tiles via smem x)
constexpr int RED_W = OKC_SKT > 8 ? 8 : 4;
static_assert(!OKC_WS || OKC_SKT == 8, "OKC_WS assumes single-tile skinny jobs");
constexpr int FT_T = OKC_FT_T;   // max tokens of a fat job (longer jobs are split into chunks)
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;   // 16-row blocks
constexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;
constexpr int RB_A_LOG = 9, RB_B_LOG = 8;
static_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");
constexpr int BFLAG = 1 << 30;  // uslot: a phase-B unit prefetched at the end of phase A
// dynamic tail: the last pool units of a phase's skinny work are claimed at run time (OKC_DYNK per CTA)
__device__ __forceinline__ int dyn_pool(int nS, int G) { const int d = G * OKC_DYNK; return SKDYN ? (d < nS ? d : nS) : 0; }
static_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");
static_assert(OKC_NSF <= 7 && OKC_NS <= 5, "barrier slots");   // 256-row blocks (fat units)
constexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;
constexpr int KS = 256;         // fat: K per x stage (4 chunks)
constexpr int XP_FT = KS + 8;   // fat x row pitch (bf16)
constexpr float TWO62 = 4.611686018427388e18f;

struct Params {
  const uint4* wA; const uint4* sA; const float* gsA;
  const uint4* wB; const uint4* sB; const float* gsB;
  const uint32_t* lut; const __nv_bfloat16* normw;  // post_norm_w as given (bf16); 1 + w is formed in FP32 here
  const unsigned char* wAf; const unsigned char* wBf;  // fat-order weight copies (36 KB per k-stage)
  const unsigned char* wAu; const unsigned char* wBu;  // unit-contiguous copies (36 KB per 16-row block)
  const unsigned char* wAn; const unsigned char* wBn;  // natural-k fat copies (wgmma path)
  const unsigned char* wAs; const unsigned char* wBs;  // WGS copies: [256-row unit][stage][warpgroup][9 KB]
  __nv_bfloat16* xA; __nv_bfloat16* xB;  // WGS: per job, per stage x / inter in wgmma B layout [stage][n8][k8][8][8]
  int* xready;                           // WGS: per job, rows of xA written
  int* doneAs;                           // WGS: per (job, phase-B stage), phase-A warpgroup epilogues done (8 = ready)
  uint32_t zero;  // always 0 (opaque to the compiler)
  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;
  int M, lo, nloc;
  int* ctr;        // [8]: 0 ctrA, 1 ctrB, 2 barrier, 3 exit
  int* doneA;      // [JMAX]
  __nv_bfloat16* inter;  // [EMAX, ID]
  float* ybuf;     // [EMAX, HD]
  float* ss;       // [EMAX] copy 0 of the per-token sums of squares (copy 1: ss1); a launch uses copy gen & 1
  float* ss1;      // [EMAX]
  __nv_bfloat16* out;
  unsigned long long* dbg;
};

struct Smem {
  uint32_t lut[256];
#if !OKC_WGS
  float red[NRB][NW][32][RED_W];  // per-unit cross-warp partial sums
#else
  float red[1][1][1][RED_W];      // (the skinny paths that use it are not run in WGS builds)
#endif
#if OKC_WS
  uint64_t wse[8], wsrf[8], wsre[8];  // WS: ring slot released by all compute warps / partials ready / buffer free
  int wsr[4];                          // WS: this CTA's phase A and phase B unit ranges
#endif
#if OKC_WGS
  uint64_t bars[24];  // WGS: 0..3 weights full, 4..7 weights empty, 8..15 x full, 16..23 x empty
  int wglast[4];      // WGS: this warpgroup completed a split unit
  int trelc[2];       // (wgs-x TREL) finisher warpgroups of this CTA's tagged phase-A shares (head, tail)
  int wcp[JMAX + 1];  // WGS: phase-A cost prefix per job
  int wcpB[JMAX + 1]; // WGS: phase-B cost prefix per job
  int jrow[JMAX + 1]; // WGS: first padded row of each job in xA / xB (rows padded to 8 per job)
  uint32_t wtot;      // WGS: phase-A total cost
  uint32_t wtotB;     // WGS: phase-B total cost
  uint32_t wtag;      // WGS (mid-ncu): bit pb: phase pb's split units are two-share (see wgs_tagok)
#else
  uint64_t bars[12];  // 0..4 skinny ring (NS <= 5), 5..11 fat ring (NSF <= 7)
#endif
#if OKC_WGS
  int wgr[4];         // WGS: this CTA's phase A and phase B unit ranges
  int x0n, x0pad;     // (booth-algo wgs-x W1d) phase A's first x stages issued by the releaser warp before WS_JOIN
  unsigned long long wpa, wpb;  // gmoe: this instance's packed per-stage cost tables (phase A, phase B)
#endif
  int seq, fseq, preissued, preissuedB;
  int pfoff;  // (opt/imb) x-ring byte offset of the prefetched finisher partials, -1: none
  int fcnt[32];     // OKC_SPLIT: FAST1 per-expert entry counts (the preissue's job -> expert map)
  void* xbuf_ptr;
  int cnt[64], off[64];
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
  int njF, njS;
  int gen;          // the grid barrier's generation at launch start (+1 per launch): picks this launch's ss copy
  float* ssp;       // this launch's ss copy
  int uslot[8];    // unit id per skinny ring slot (-1: none; BFLAG | v: phase-B unit prefetched in phase A)
  int dync[JMAX];  // phase A: pool units this CTA processed, per job (credited to doneA at the end of phase A)
  signed char eid[EMAX];
  short ent[EMAX];   // sorted entries (token*8+slot) by expert
  short pos[EMAX];   // entry -> pair position, -1 if not local
};

// floor(a * c / G) without an integer divide (per-launch code runs from a cold instruction cache, where the divide
// subroutines cost ~1 us): a * c < 2^24, rG ~ 1 / G, then an exact +-1 fix-up
__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
  const int p = a * c;
  int q = __float2int_rz((float)p * rG);
  if (q * G > p) --q;
  else if ((q + 1) * G <= p) ++q;
  return q;
}
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
// a x (b.lo, b.lo) and a x (b.hi, b.hi): the broadcast folds into the HMUL2 operand (.H0_H0 / .H1_H1)
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#define DBG(k) do { if (OKC_DEBUG && threadIdx.x == 0 && p.dbg) p.dbg[blockIdx.x * 8 + (k)] = gtimer(); } while (0)
extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ float* ss_cur();  // this launch's ss copy (defined after Smem users)
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}

// Dequantize one 32-bit word (8 E2M1 codes) into the 4 bf16x2 A-fragment registers (values e2m1 * 2^-126).
// Prepacked bit layout (see _pack_codes): r0 = q & M, r1 = rotr(q,6) & M, r2 = rotr(q,10) & M,
// r3 = (rotl(q,4) & 0x81808180) | (rotr(q,4) & 0x00400040), M = 0x81C081C0.
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  // s4 bit layout (this project's design/dequant/ring_scheme.py "s4"; packer in sub_*.py _wg_s4_col): 2 SHF + 2 IMAD.SHL
  // + 4 LOP3 per 8 weights (DQ7: 3 SHF + 2 IMAD.SHL + 5 LOP3). r3 needs an XOR: the layout is GF(2)-linear, not a permutation.
  constexpr uint32_t M = 0x81C081C0u;
  r0 = __funnelshift_r(q, q, 2) & M;
  r1 = __funnelshift_r(q, q, 6) & M;
  r2 = (q * 16u) & M;
  r3 = (q ^ (q * 256u)) & M;
}


// ---------------------------------------------------------------- routing prologue (every CTA, identical result)
__device__ void early_issue(const Params& p, Smem& S);
__device__ void route(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
#if OKC_RLOAD && OKC_WGS  // (the small builds lose 1-2% with it: their E is at most 256)
  {  // 16 B loads (E = 8 M; the launcher checks the alignment): one or two per thread, all issued before the stores
    constexpr int LPT = (EMAX / 4 + NT - 1) / NT;
    int4 ev[LPT];
    const int E4 = E >> 2;
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      ev[k] = i4 < E4 ? __ldg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);
    }
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      if (i4 < E4) {
        const int v[4] = {ev[k].x - p.lo, ev[k].y - p.lo, ev[k].z - p.lo, ev[k].w - p.lo};
        char4 c;
        c.x = (signed char)((v[0] >= 0 && v[0] < p.nloc) ? v[0] : -1);
        c.y = (signed char)((v[1] >= 0 && v[1] < p.nloc) ? v[1] : -1);
        c.z = (signed char)((v[2] >= 0 && v[2] < p.nloc) ? v[2] : -1);
        c.w = (signed char)((v[3] >= 0 && v[3] < p.nloc) ? v[3] : -1);
        *reinterpret_cast<char4*>(&S.eid[i4 * 4]) = c;
      }
    }
  }
#else
#pragma unroll 8
  for (int i = tid; i < E; i += NT) {
    int e = __ldg(p.topk_ids + i) - p.lo;
    S.eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);
  }
#endif
  CTA_SYNC();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  }
  CTA_SYNC();
  if (warp == 0) {
    int c[NW];
    int tot = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }
    int incl = tot;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
    int off = incl - tot;
    S.cnt[lane] = tot;
    S.off[lane] = off;
    int o2 = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }
    // jobs: fat (cnt > SK_T, chunks of FT_T) first, then skinny (0 < cnt <= SK_T); expert order within each
#if OKC_SPLIT
    static_assert(OKC_TINY, "OKC_SPLIT: skinny-only (tiny-style) build");
    const int nfj = 0;
    const int nsj = (tot + SK_T - 1) / SK_T;   // ceil(tot / 8) jobs of <= 8 tokens; a split expert re-streams its weights
#else
    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
#endif
    int fi = nfj, si = nsj;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);
      if (lane >= d) { fi += v1; si += v2; }
    }
    const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);
    int fj = fi - nfj, sj = nfTot + si - nsj;
    for (int q = 0; q < nfj; ++q) {
      S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);
    }
#if OKC_SPLIT
    for (int q = 0; q < nsj; ++q) { S.jE[sj + q] = lane; S.jS[sj + q] = off + q * SK_T; S.jC[sj + q] = min(SK_T, tot - q * SK_T); }
#else
    if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }
#endif
    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
    __syncwarp();
#if !OKC_WGS  // (the WGS build has no fat queue)
    // fat queue order: largest n-tile count first (LPT), stable by job index
    int pos = 0;
    for (int key = FT_T / 8; key >= 1; --key) {
      for (int f0 = 0; f0 < nfTot; f0 += 32) {
        const int f = f0 + lane;
        const bool m = f < nfTot && ((S.jC[f] + 7) >> 3) == key;
        const unsigned bal = __ballot_sync(0xffffffffu, m);
        if (m) S.forder[pos + __popc(bal & ((1u << lane) - 1u))] = f;
        pos += __popc(bal);
      }
    }
#endif
  }
  CTA_SYNC();
  early_issue(p, S);
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0) {
      const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
      S.ent[q] = (short)i;
      S.pos[i] = (short)q;
    } else if (i < i1) {
      S.pos[i] = -1;
    }
    __syncwarp();
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
    __syncwarp();
  }
  CTA_SYNC();
}

// ---------------------------------------------------------------- epilogues (one 16-row block, tokens 2t,2t+1 of n-tile)
// r[0..1] rows g (gate / out row n0), r[2..3] rows g+8 (up / out row n1), tokens tk0 = 2t, 2t+1 relative to tile
__device__ __forceinline__ float probe_q(float v) {
  return v;
}
__device__ __forceinline__ void epi_A(const Params& p, int pstart, int ntok, int tok0, int col, float gsc, const float* r) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    if (tk < ntok) {
      float gt = r[h] * gsc, up = r[2 + h] * gsc;
      float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
      st_keep_bf16(p.inter + ((size_t)(pstart + tk) * ID + col), __float2bfloat16(probe_q(v)));
    }
  }
}
// returns per-token partial sum of squares (2 values) for this lane's two tokens
__device__ __forceinline__ void epi_B(const Params& p, int pstart, int ntok, int tok0, int n0, float gsc, const float* r,
                                      float* sq) {
  const float w0 = 1.f + __bfloat162float(p.normw[n0]), w1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    float v0 = r[h] * gsc * w0, v1 = r[2 + h] * gsc * w1;
    sq[h] = v0 * v0 + v1 * v1;
    if (tk < ntok) {
      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0), v0);
      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0 + 8), v1);
    }
  }
}
__device__ __forceinline__ void ss_reduce_add(const Params& p, int pstart, int ntok, int tok0, float* sq, int g) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 4);
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 8);
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 16);
  }
  if (g == 0) {
#pragma unroll
    for (int h = 0; h < 2; ++h)
      if (tok0 + h < ntok) atomicAdd(&ss_cur()[pstart + tok0 + h], sq[h]);
  }
}



// ---------------------------------------------------------------- skinny path: shared-memory weight ring
// A unit = (job <= 16 tokens, 16-row block) x full K = 32 KB codes + 4 KB scales, contiguous in global memory.
// Units of the CTA's range stream through OKC_NS smem slots (TMA bulk copies on sm_90).
// All 8 warps work on the same unit, each on its own 512-K range, with x for that K range held in registers.
constexpr int UNIT_CODES = 32768, UNIT_SC = 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;


__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#if OKC_PRMTSC
// e4m3 scale byte b of `word` -> bf16x2(scale * 2^64) in both halves with one PRMT and one IMAD: (byte << 4) puts the
// e4m3 exponent and mantissa into the bf16 fields, + 184 << 7 rebiases the exponent. Exact for positive normal bytes
// 0x08..0x7E only; prepare() checks every scale byte and uses the LUT build otherwise.
#define SCD(word, b) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * 16u + 0x5C005C00u)
// same, with the multiplier opaque to ptxas (k16 = 16 + p.zero): an IMAD on the FMA pipe instead of a LEA on the
// ALU pipe, which the FP4 decode saturates
#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)
#endif
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}

template <bool PB>
__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
  const size_t blk = (size_t)S.jE[j] * rbs + rb;
  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;  // [32 KB codes | 4 KB scales]
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
}

template <bool PB>
__device__ __forceinline__ void ring_issue_all(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
  if (threadIdx.x == 0) ring_issue<PB>(p, S, v, slot, bar);
}

template <bool PB>
__device__ __forceinline__ void load_x_regs(const Params& p, const Smem& S, int j, int lane, int warp,
                                            uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], st = S.jS[j];
  {
    const int r = g;
    if (r < cnt) {
      const __nv_bfloat16* row;
      if (PB) row = p.inter + (size_t)(st + r) * ID;
      else row = p.x + (size_t)(S.ent[st + r] >> 3) * HD;
      const uint4* src = reinterpret_cast<const uint4*>(row + warp * (64 * NCH) + 16 * t);
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        x[2 * c] = PB ? __ldcg(src + c * 8) : __ldg(src + c * 8);
        x[2 * c + 1] = PB ? __ldcg(src + c * 8 + 1) : __ldg(src + c * 8 + 1);
      }
    } else {
#pragma unroll
      for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0, 0, 0, 0);
    }
  }
}

constexpr int X1P = 512 + 8;  // per-warp smem x rows for the 2nd n-tile (tokens 8..15), pitch in bf16
template <bool PB>
__device__ __forceinline__ void load_x1_smem(const Params& p, const Smem& S, int j, int lane, int warp,
                                             __nv_bfloat16* x1s) {
  // warp-private: rows 8..15 of the job, K range [512*warp, +512): 8 rows x 64 uint4
  const int cnt = S.jC[j], st = S.jS[j];
  for (int i = lane; i < 8 * 64; i += 32) {
    const int r = i >> 6, c = i & 63;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (8 + r < cnt) {
      const __nv_bfloat16* row = PB ? p.inter + (size_t)(st + 8 + r) * ID : p.x + (size_t)(S.ent[st + 8 + r] >> 3) * HD;
      const uint4* src = reinterpret_cast<const uint4*>(row + warp * 512) + c;
      v = PB ? __ldcg(src) : __ldg(src);
    }
    *reinterpret_cast<uint4*>(x1s + r * X1P + c * 8) = v;
  }
  __syncwarp();
}

// skinny_ring exists twice, deliberately: the SKDYN variant claims tail units
// from a run-time atomic pool, the #else variant issues a fixed static
// range. The bodies share most of their epilogue code, but the pool-claim
// logic interleaves with the ring refill in ways a merge would risk
// changing; keep them in sync by hand.
#if SKDYN
template <bool PB>
__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;  // static units [v0, v1); the run-time pool [poolBase, nSall) follows
  const int rsh = PB ? RB_B_LOG : RB_A_LOG;
  const int seq0 = seq;
  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  // cross-phase prefill: with no fat jobs, phase A's last ring refills already fetch this CTA's first B units
  int preB = 0;
  const bool cpf = OKC_CPF && !PB && cpf_ok;
  const int v0B = cB0, nB = cBn;
  const int pre = PB ? S.preissuedB : S.preissued;
  // thread 0 owns the unit source: static units first, then pool units claimed with one atomic in flight
  int snext = v0 + pre, pend = -2, jdmin = 1 << 30, jdmax = -1;
  bool exh = poolBase >= nSall;
  int* pctr = p.ctr + (PB ? 1 : 0);
  auto take = [&]() -> int {
    if (snext < v1) return snext++;
    if (exh) return -1;
    const int cl = pend >= 0 ? pend : atomicAdd(pctr, 1);
    const int v = poolBase + cl;
    if (v >= nSall) { exh = true; pend = -2; return -1; }
    pend = atomicAdd(pctr, 1);  // the next claim; its value is first needed at the next refill
    if (!PB) {
      const int jj = njF + (v >> rsh);
      S.dync[jj] += 1;
      jdmin = min(jdmin, jj); jdmax = max(jdmax, jj);
    }
    return v;
  };
  auto refill = [&](int sl) {
    const int v = take();
    if (v >= 0) { ring_issue<PB>(p, S, v, ring + sl * UNIT_BYTES, bars + sl); S.uslot[sl] = v; }
    else if (cpf && preB < nB) {
      ring_issue<true>(p, S, v0B + preB, ring + sl * UNIT_BYTES, bars + sl);
      S.uslot[sl] = BFLAG | (v0B + preB);
      ++preB;
    } else {
      S.uslot[sl] = -1;
    }
  };
  if (tid == 0)
    for (int i = pre; i < OKC_NS; ++i) {
      const int sl = (seq0 + i) % OKC_NS;
      if (i < nU) { ring_issue<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
      else refill(sl);
    }
  if (nU < OKC_NS) CTA_SYNC();  // pool slots filled by the prologue: their unit ids must be visible
  uint4 x0[2 * NCH];
  int curj = -1;
  bool two = false;
  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;
  // phase B epilogue: prefetch (1 + post_norm_w) of the next unit's rows one unit ahead
  float nwc0 = 0.f, nwc1 = 0.f;
  const int egg = (tid & 31) >> 2;
  if (PB && tid < 128) {
    const int u0 = nU > 0 ? v0 : (S.uslot[seq0 % OKC_NS] & ~BFLAG);
    const int rbq = (u0 < 0 ? 0 : u0) & (rbs - 1);
    nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
  }
  int nproc = 0;
  for (int i = 0;; ++i) {
    int v;
    if (i < nU) {
      v = v0 + i;  // static units: no slot lookup
    } else {
      v = S.uslot[(seq0 + i) % OKC_NS];
      if (v < 0 || (!PB && (v & BFLAG))) break;  // pool exhausted (or phase B's prefetched units follow)
      v &= ~BFLAG;
    }
    const int j = njF + (v >> rsh), rb = v & (rbs - 1);
    float nwn0 = 0.f, nwn1 = 0.f;
    int vn = -1;
    if (PB) vn = i + 1 < nU ? v + 1 : S.uslot[(seq0 + i + 1) % OKC_NS];
    if (PB && tid < 128 && vn >= 0) {
      const int rbq = (vn & ~BFLAG) & (rbs - 1);
      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
    }
    if (j != curj) {
      curj = j;
      two = (OKC_SKT > 8) && S.jC[j] > 8;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
    }
    const int sl = (seq0 + i) % OKC_NS;
    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);
    mbar_wait(bars + sl, par);
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if OKC_NW == 16
    // a warp covers half of an 8-warp K slice: its 4 chunks' scale bytes are 8 of the slice lane's 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
      if (!two) {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
        }
      } else {
        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);
        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);
          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);
          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);
        }
      }
    }
#undef MULG
#undef MULG8
    if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();  // slot sl fully consumed; partials visible
    if (tid == 0) {
      if (i + OKC_NS < nU) { ring_issue<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
      else refill(sl);
    }
    if (tid < (two ? 128 : 64)) {
      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int ww = 0; ww < NW; ++ww) {
        const float* q = &S.red[i & 1][ww][ln][nt * 4];
        s0 += q[h];
        s1 += q[2 + h];
      }
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = nt * 8 + 2 * tt + h;
      if (!PB) {
        if (tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = s0 * gsc, up = s1 * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
    nwc0 = nwn0; nwc1 = nwn1;
    ++nproc;
  }
  seq = seq0 + nproc;
  if (!PB) {
    __threadfence();
    CTA_SYNC();
    if (tid == 0) {
      if (nU > 0) {
        const int jf = njF + (v0 >> rsh), jl = njF + ((v1 - 1) >> rsh);
        for (int jj = jf; jj <= jl; ++jj) {
          const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);
          atomicAdd(p.doneA + jj, b - a);
        }
      }
      for (int jj = jdmin; jj <= jdmax; ++jj) {  // pool units
        const int k = S.dync[jj];
        if (k) { atomicAdd(p.doneA + jj, k); S.dync[jj] = 0; }
      }
    }
  }
  if (!PB && tid == 0) S.preissuedB = preB;
  if (PB && tid == 0) S.preissuedB = 0;
  CTA_SYNC();
}
#else  // static skinny_ring: fixed range, no run-time pool
template <bool PB>
__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  if (nU <= 0) return;
  const int seq0 = seq;
  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  // cross-phase prefill: with no fat jobs, phase A's last ring refills already fetch this CTA's first B units
  int preB = 0;
  const bool cpf = OKC_CPF && !PB && cpf_ok;
  const int v0B = cB0, nB = cBn;
  const int pre = PB ? S.preissuedB : S.preissued;
  for (int i = pre; i < OKC_NS; ++i) {
    const int sl = (seq0 + i) % OKC_NS;
    if (i < nU) ring_issue_all<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl);
    else if (cpf && i - nU < nB) { ring_issue_all<true>(p, S, v0B + (i - nU), ring + sl * UNIT_BYTES, bars + sl); ++preB; }
  }
  uint4 x0[2 * NCH];
  int curj = -1;
  bool two = false;
  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;
  // phase B epilogue: prefetch (1 + post_norm_w) of the next unit's rows one unit ahead
  float nwc0 = 0.f, nwc1 = 0.f;
  const int egg = (tid & 31) >> 2;
  if (PB && tid < 128) { const int rbq = v0 % rbs; nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8)); }
  for (int i = 0; i < nU; ++i) {
    const int v = v0 + i;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
    float nwn0 = 0.f, nwn1 = 0.f;
    if (PB && tid < 128 && i + 1 < nU) {
      const int rbq = (v + 1) % rbs;
      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
    }
    if (j != curj) {
      curj = j;
      two = (OKC_SKT > 8) && S.jC[j] > 8;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
    }
    const int sl = (seq0 + i) % OKC_NS;
    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);
    mbar_wait(bars + sl, par);
    const unsigned char* slot = ring + sl * UNIT_BYTES;
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
      if (!two) {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
        }
      } else {
        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);
        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);
          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);
          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);
        }
      }
    }
#undef MULG
#undef MULG8
    if (!two) {
#pragma unroll
      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    }
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();  // slot sl fully consumed; partials visible
    if (i + OKC_NS < nU) ring_issue_all<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl);
    else if (cpf && i + OKC_NS - nU < nB) {
      ring_issue_all<true>(p, S, v0B + (i + OKC_NS - nU), ring + sl * UNIT_BYTES, bars + sl);
      ++preB;
    }
    if (tid < (two ? 128 : 64)) {
      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int ww = 0; ww < NW; ++ww) {
        const float* q = &S.red[i & 1][ww][ln][nt * 4];
        s0 += q[h];
        s1 += q[2 + h];
      }
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = nt * 8 + 2 * tt + h;
      if (!PB) {
        if (tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = s0 * gsc, up = s1 * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
    nwc0 = nwn0; nwc1 = nwn1;
  }
  seq = seq0 + nU;
  if (!PB) {
    __threadfence();
    CTA_SYNC();
    if (tid == 0) {
      const int jf = njF + v0 / rbs, jl = njF + (v1 - 1) / rbs;
      for (int jj = jf; jj <= jl; ++jj) {
        const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);
        atomicAdd(p.doneA + jj, b - a);
      }
    }
  }
  if (!PB && tid == 0) S.preissuedB = preB;
  if (PB && tid == 0) S.preissuedB = 0;
  CTA_SYNC();
}
#endif

// ---------------------------------------------------------------- fat unit: CTA = 256 rows (warp = 2 x 16 rows) x full K, <=64 tokens
// ---------------------------------------------------------------- fat unit through the smem ring
// A fat unit is 256 rows x full K for <= 64 tokens. Its weights arrive in 16 k-stages of 36 KB (16 row blocks x
// 4 chunks + their scales, contiguous in the fat-order copy) through slots 0..2 of the ring region; the x tile
// for the stage is staged by cp.async into two buffers that live in slots 3..4.
constexpr int NSF = OKC_NSF;
template <bool PB>
__device__ __forceinline__ void fat_issue(const Params& p, int e, int ub, int ks, unsigned char* slot, uint64_t* bar, bool nat = false) {
  const int nub = PB ? UB_B : UB_A;
  const unsigned char* src = (nat ? (PB ? p.wBn : p.wAn) : (PB ? p.wBf : p.wAf)) + (((size_t)e * nub + ub) * 16 + ks) * (size_t)UNIT_BYTES;
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
  }
}

// ---------------------------------------------------------------- fat units: one continuous stream per CTA
// Units come from a dynamic queue; the next unit is claimed when the current one starts, so the ring keeps
// streaming across unit boundaries (the refills of the last k-stages already fetch the next unit's weights).
// ---------------------------------------------------------------- wgmma (sm90a): A from registers, B (x) from smem
__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {  // K-major, 128 B swizzle, 8-row groups 1 KB apart
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
template <int NTT> struct WG;
template <> struct WG<1> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<2> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<3> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<4> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<5> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<6> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<7> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<8> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};

// one 36 KB k-stage of a fat unit with wgmma: A = dequantized weights (natural k order) from registers, B = x tile from
// shared memory in the K-major no-swizzle core-matrix layout [n8][k8][8 rows][16 B] (LBO 128 B along K, SBO 4 KB along N)
template <int NTT>
__device__ __forceinline__ void fat_compute_wg(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
                                               int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4], uint32_t zero) {
  // x stage: [kb 4][64 rows][128 B], 128 B swizzle (chunk c of row n at c ^ (n & 7)); k-step st of chunk cc reads
  // k block cc at byte offset 32 st
  const int g = lane >> 2;
  const uint32_t xb = smem_u32(xs);
  uint32_t A[2][8][4];  // [chunk parity][k-step x rb][fragment]; a set stays untouched until its group retired
  uint32_t keep = 0;    // folds every fragment after its group retired, so ptxas keeps the registers live (no reuse)
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const int sb = cc & 1;
    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
    const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp * 4 + cc) * 8 + g) * 8);
    const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (((warp + 8) * 4 + cc) * 8 + g) * 8);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      // e4m3 -> bf16 without the LUT: bf16 bits (b << 4) hold value * 2^-120 (subnormal codes included), two exact
      // multiplies by 2^92 give value * 2^64 like the LUT; rows g | g+8 travel as one bf16x2
      const uint32_t K92 = 0x6D806D80u;  // bf16x2(2^92, 2^92)
      const uint32_t p0 = bmul2(bmul2((__byte_perm(sc0.x, sc0.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
      const uint32_t p1 = bmul2(bmul2((__byte_perm(sc1.x, sc1.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
      const uint32_t sg0 = __byte_perm(p0, p0, 0x1010u), sg80 = __byte_perm(p0, p0, 0x3232u);
      const uint32_t sg1 = __byte_perm(p1, p1, 0x1010u), sg81 = __byte_perm(p1, p1, 0x3232u);
#define FMG0(r) bmul2((r), sg0)
#define FMG80(r) bmul2((r), sg80)
#define FMG1(r) bmul2((r), sg1)
#define FMG81(r) bmul2((r), sg81)
      uint32_t r0, r1, r2, r3, q0, q1, q2, q3;
      dq4((&w0.x)[st], r0, r1, r2, r3);
      dq4((&w1.x)[st], q0, q1, q2, q3);
      A[sb][2 * st][0] = FMG0(r0); A[sb][2 * st][1] = FMG80(r1);
      A[sb][2 * st][2] = FMG0(r2); A[sb][2 * st][3] = FMG80(r3);
      A[sb][2 * st + 1][0] = FMG1(q0); A[sb][2 * st + 1][1] = FMG81(q1);
      A[sb][2 * st + 1][2] = FMG1(q2); A[sb][2 * st + 1][3] = FMG81(q3);
#undef FMG0
#undef FMG80
#undef FMG1
#undef FMG81
    }
    wg_fence();
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint64_t dk = wg_desc_sw128(xb + cc * 8192 + st * 32);
      WG<NTT>::mma(acc0, A[sb][2 * st][0], A[sb][2 * st][1], A[sb][2 * st][2], A[sb][2 * st][3], dk);
      WG<NTT>::mma(acc1, A[sb][2 * st + 1][0], A[sb][2 * st + 1][1], A[sb][2 * st + 1][2], A[sb][2 * st + 1][3], dk);
    }
    wg_commit();
    if (cc >= 1) {
      wg_wait<1>();  // the previous chunk's group retired: its register set may be rewritten
#pragma unroll
      for (int k = 0; k < 8; ++k) keep ^= A[sb ^ 1][k][0] ^ A[sb ^ 1][k][1] ^ A[sb ^ 1][k][2] ^ A[sb ^ 1][k][3];
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int k = 0; k < 8; ++k) keep ^= A[1][k][0] ^ A[1][k][1] ^ A[1][k][2] ^ A[1][k][3];
  acc0[0][0] += __uint_as_float(keep & zero);  // adds +0.0f
}

// one 36 KB k-stage of a fat unit: 2 row blocks per warp x NTT token tiles (exact tile count, no predicated MMAs)
template <int NTT>
__device__ __forceinline__ void fat_compute(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
                                            int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4]) {
  const int g = lane >> 2, t = lane & 3;
  const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp * 32 + lane) * 8);
#if OKC_NW == 8
  const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp + 8) * 32 + lane) * 8);
#endif
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
#if OKC_NW == 8
    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
#endif
#if OKC_PRMTSC
    const uint32_t sg0 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2), sg80 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2 + 1);
#if OKC_NW == 8
    const uint32_t sg1 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2), sg81 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2 + 1);
#endif
#else
    const int sh = (cc & 1) * 16;
    const uint32_t sw0 = (cc < 2 ? sc0.x : sc0.y) >> sh;
    const uint32_t sw1 = (cc < 2 ? sc1.x : sc1.y) >> sh;
    const uint32_t sg0 = S.lut[sw0 & 0xff], sg80 = S.lut[(sw0 >> 8) & 0xff];
    const uint32_t sg1 = S.lut[sw1 & 0xff], sg81 = S.lut[(sw1 >> 8) & 0xff];
#endif
    const __nv_bfloat16* xr = xs + g * XP_FT + cc * 64 + 16 * t;
#pragma unroll
    for (int sp = 0; sp < 2; ++sp) {
      uint32_t a0[2][4], a1[2][4];
      (void)a1;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int s2 = 2 * sp + h;
        uint32_t r0, r1, r2, r3;
        dq4((&w0.x)[s2], r0, r1, r2, r3);
        a0[h][0] = bmul2(r0, sg0); a0[h][1] = bmul2(r1, sg80); a0[h][2] = bmul2(r2, sg0); a0[h][3] = bmul2(r3, sg80);
#if OKC_NW == 8
        dq4((&w1.x)[s2], r0, r1, r2, r3);
        a1[h][0] = bmul2(r0, sg1); a1[h][1] = bmul2(r1, sg81); a1[h][2] = bmul2(r2, sg1); a1[h][3] = bmul2(r3, sg81);
#endif
      }
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) {
        const uint4 bv = *reinterpret_cast<const uint4*>(xr + nt * 8 * XP_FT + 8 * sp);
        mma_bf16(acc0[nt], a0[0][0], a0[0][1], a0[0][2], a0[0][3], bv.x, bv.y);
#if OKC_NW == 8
        mma_bf16(acc1[nt], a1[0][0], a1[0][1], a1[0][2], a1[0][3], bv.x, bv.y);
#endif
        mma_bf16(acc0[nt], a0[1][0], a0[1][1], a0[1][2], a0[1][3], bv.z, bv.w);
#if OKC_NW == 8
        mma_bf16(acc1[nt], a1[1][0], a1[1][1], a1[1][2], a1[1][3], bv.z, bv.w);
#endif
      }
    }
  }
}

template <bool PB, bool BIG>
__device__ __forceinline__ void fat_stream(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int g = lane >> 2, t = lane & 3;
  int* ctr = p.ctr + (PB ? 1 : 0);
  unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
  uint64_t* fb = S.bars + 5;
  __nv_bfloat16* xs0 = reinterpret_cast<__nv_bfloat16*>(ring + NSF * UNIT_BYTES);
  constexpr int NKS = HD / KS;  // 16
  int u = blockIdx.x;
  (void)ctr;
  if (u >= nF) return;
  constexpr int UBS = PB ? UB_B : UB_A;  // == ubs, as a constant (shift instead of a divide)
  (void)ubs;
  auto job_of = [&](int uu, int& j, int& ub) { const int jq = uu / UBS; ub = uu - jq * UBS; j = S.forder[jq]; };
  auto wait_A = [&](int j) {  // phase B: inter rows of job j complete
    if (PB) {
      if (tid == 0) { while (ld_acquire(p.doneA + j) < UB_A) __nanosleep(64); }
      CTA_SYNC();
    }
  };
  auto is_nat = [&](int j) { return BIG && OKC_WGMIN <= 8 && ((S.jC[j] + 7) >> 3) >= OKC_WGMIN; };
  auto stage_x = [&](int j, int ks, int xsl) {
    const int cnt = S.jC[j], st = S.jS[j];
    const int ntl = (cnt + 7) >> 3;
    const int nrow = ntl * 8;
    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);
    const int per = nrow * (KS / 8);
    if (is_nat(j)) {
      // 128 B swizzled K-major layout [kb 4][64 rows][128 B]: a warp copies one 512 B row (conflict-free)
      unsigned char* xsb = reinterpret_cast<unsigned char*>(xs);
      for (int i = tid; i < per; i += NT) {
        const int r = i >> 5, ch = i & 31;
        const bool v = r < cnt;
        const __nv_bfloat16* src;
        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + ch * 8;
        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + ch * 8;
        cp_async16(reinterpret_cast<__nv_bfloat16*>(xsb + (ch >> 3) * 8192 + r * 128 + (((ch & 7) ^ (r & 7)) << 4)), src, v);
      }
    } else {
      for (int i = tid; i < per; i += NT) {
        int r = i / (KS / 8), c = i - r * (KS / 8);
        bool v = r < cnt;
        const __nv_bfloat16* src;
        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + c * 8;
        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + c * 8;
        cp_async16(xs + r * XP_FT + c * 8, src, v);
      }
    }
    cp_commit();
  };
  // BIG kernel: per-thread x staging addresses computed once per unit (a stage only adds its k offset)
  const __nv_bfloat16* xsrc[8];
  uint32_t xdst[8];
  uint32_t xval = 0;
  int xn = 0;
  auto prep_x = [&](int j) {
    const int cnt = S.jC[j], st = S.jS[j];
    const int per = ((cnt + 7) >> 3) * 8 * (KS / 8);
    xval = 0;
    xn = per > tid ? min(8, (per - tid + NT - 1) / NT) : 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = tid + k * NT;
      const int r = i >> 5, c = i & 31;
      const bool v = i < per && r < cnt;
      if (PB) xsrc[k] = p.inter + (size_t)(st + (v ? r : 0)) * ID + c * 8;
      else xsrc[k] = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + c * 8;
      xdst[k] = r * XP_FT + c * 8;
      if (v) xval |= 1u << k;
    }
  };
  auto stage_xp = [&](int ks, int xsl) {
    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);
#pragma unroll
    for (int k = 0; k < 8; ++k)
      if (k < xn) cp_async16(xs + xdst[k], xsrc[k] + ks * KS, (xval >> k) & 1u);
    cp_commit();
  };
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  int f = S.fseq;  // ring position of the current unit's k-stage 0
  int xq = 0;      // x stage parity counter
  int j, ub;
  job_of(u, j, ub);
#pragma unroll
  for (int k = 0; k < NSF; ++k) fat_issue<PB>(p, S.jE[j], ub, k, ring + ((f + k) % NSF) * UNIT_BYTES, fb + (f + k) % NSF, is_nat(j));
  wait_A(j);
  if (OKC_XPRE) { prep_x(j); stage_xp(0, 0); } else stage_x(j, 0, 0);
  while (true) {
    const int un = u + gridDim.x;
    int jn = 0, ubn = 0;
    if (un < nF) job_of(un, jn, ubn);
    const int e = S.jE[j], cnt = S.jC[j], st = S.jS[j];
    const int ntile = (cnt + 7) >> 3;
    const int ntc = ntile;  // exact token-tile count (rows past cnt are zero-filled)
    const bool nat = is_nat(j);
    const int rb0 = ub * 16 + warp, rb1 = rb0 + 8;
    float acc0[FT_T / 8][4], acc1[FT_T / 8][4];
#pragma unroll
    for (int i = 0; i < FT_T / 8; ++i)
#pragma unroll
      for (int k = 0; k < 4; ++k) { acc0[i][k] = 0.f; acc1[i][k] = 0.f; }
    for (int ks = 0; ks < NKS; ++ks) {
      if (OKC_XPRE) {
        if (ks + 1 < NKS) stage_xp(ks + 1, (xq + 1) & 1);
        else if (un < nF) { wait_A(jn); prep_x(jn); stage_xp(0, (xq + 1) & 1); }
        else cp_commit();
      } else {
        if (ks + 1 < NKS) stage_x(j, ks + 1, (xq + 1) & 1);
        else if (un < nF) { wait_A(jn); stage_x(jn, 0, (xq + 1) & 1); }
        else cp_commit();
      }
      cp_wait<1>();
      const int q = f + ks, sl = q % NSF;
      mbar_wait(fb + sl, (uint32_t)((q / NSF) & 1));
      if (nat) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // cp.async x writes -> wgmma reads
      CTA_SYNC();  // x stage visible to every warp
      const unsigned char* slot = ring + sl * UNIT_BYTES;
      const __nv_bfloat16* xs = xs0 + (xq & 1) * (FT_T * XP_FT);
      if (nat) {
        switch (ntc) {
          case 1: fat_compute_wg<1>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 2: fat_compute_wg<2>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 3: fat_compute_wg<3>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 4: fat_compute_wg<4>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 5: fat_compute_wg<5>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 6: fat_compute_wg<6>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 7: fat_compute_wg<7>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          default: fat_compute_wg<8>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
        }
      } else {
        switch (ntc) {
          case 1: fat_compute<1>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 2: fat_compute<2>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 3: fat_compute<3>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 4: fat_compute<4>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 5: fat_compute<5>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 6: fat_compute<6>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 7: fat_compute<7>(S, slot, xs, warp, lane, acc0, acc1); break;
          default: fat_compute<8>(S, slot, xs, warp, lane, acc0, acc1); break;
        }
      }
      CTA_SYNC();  // slot sl and the x stage consumed
      ++xq;
      // refill: the stage NSF ahead, in this unit or the next one
      const int kn = ks + NSF;
      if (kn < NKS) fat_issue<PB>(p, e, ub, kn, ring + sl * UNIT_BYTES, fb + sl, nat);
      else if (un < nF) fat_issue<PB>(p, S.jE[jn], ubn, kn - NKS, ring + sl * UNIT_BYTES, fb + sl, is_nat(jn));
    }
    // epilogue of unit u (registers -> global)
    const float gsc = (PB ? p.gsB[e] : p.gsA[e]) * TWO62;
    if (!PB) {
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        if (nt < ntile) {
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb0 * 8 + g, gsc, acc0[nt]);
#if OKC_NW == 8
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb1 * 8 + g, gsc, acc1[nt]);
#endif
        }
      __threadfence();
      CTA_SYNC();
      if (tid == 0) atomicAdd(p.doneA + j, 1);
    } else {
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        if (nt < ntile) {
          float sq0[2], sq1[2];
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb0 * 16 + g, gsc, acc0[nt], sq0);
#if OKC_NW == 8
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb1 * 16 + g, gsc, acc1[nt], sq1);
          sq0[0] += sq1[0]; sq0[1] += sq1[1];
#else
          (void)sq1;
#endif
          ss_reduce_add(p, st, cnt, nt * 8 + 2 * t, sq0, g);
        }
    }
    f += NKS;
    if (un >= nF) break;
    u = un; j = jn; ub = ubn;
  }
  cp_wait<0>();
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if (tid == 0) S.fseq = f;
  CTA_SYNC();
}

template <bool PB>
__device__ __noinline__ void fat_stream_ni(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
  fat_stream<PB, false>(p, S, xbuf, nF, ubs);
}



// issue the phase-A skinny ring prologue as soon as the job table exists (before the positions pass)
__device__ void early_issue(const Params& p, Smem& S) {
#if FAST1_ON || OKC_WGS
  return;  // the first units were issued at kernel start (FAST1), or the WGS producer warp owns the ring
#endif
  if (OKC_FATSTATIC && S.njF > 0) {  // fat units run first and own the ring region
    if (threadIdx.x == 0) S.preissued = 0;
    return;
  }
  const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);  // static part (the pool tail is claimed at run time)
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
  unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);
  // only the first unit, issued by the last warp so warp 0 (routing) is not held up; the ring prologue in
  // skinny_ring issues the rest after routing, so every CTA's first unit is served ahead of the second ones
  const int n = min(OKC_EARLYN, v1 - v0);
  if (threadIdx.x == NT - 32) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }
    S.preissued = n > 0 ? n : 0;
  }
}

// skinny share [v0, v1) of CTA c when nF fat units go round robin first: every CTA ends at the same modeled cost
#if OKC_WS
// ---------------------------------------------------------------- warp-specialized skinny ring (tiny build)
// The NW compute warps only wait for data, compute, release the slot and hand their partial sums over; the helper
// warp (threads NT..NT+31) issues every TMA copy as soon as all compute warps released a slot and runs every unit's
// epilogue, so no CTA-wide barrier sits in the per-unit loop.
// the last WSBLK units keep their partial buffers until the compute warps' own epilogues: WSBLK > WSNR deadlocks the
// partial ring (tuner, Oct 26: every WSNR=2 / WSBLK=3 config hung)
static_assert(!OKC_WS || !OKC_WSBL || OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");
#define OKC_WSRF 0
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);
template <bool PB>
__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  const int seq0 = seq;
  uint4 x0[2 * NCH];
  int curj = -1;
  float lgs = 0.f;                             // the last phase-B unit's epilogue constants (warp 0)
  uint32_t lnw0 = 0u, lnw1 = 0u;                // (norm weights as raw bf16 bits)
  for (int i = 0; i < nU; ++i) {
    const int v = v0 + i;
    const int j = njF + v / rbs;
    if (PB && warp < OKC_WSBLK && i == nU - 1 - warp) {
      const int rbl = v - (v / RB_B) * RB_B, n0l = rbl * 16 + (lane >> 2);
      lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);
      lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);
    }
    if (j != curj) {
      curj = j;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
    }
    const int q = seq0 + i;
    const int sl = q % OKC_NS;
    mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1));
    const unsigned char* slot = ring + sl * UNIT_BYTES;
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        uint32_t r0, r1, r2, r3;
        dq4(ww[st], r0, r1, r2, r3);
        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
      }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    // WSB: the compute warps keep the base loop's CTA barrier per unit (slot consumed + partials visible), thread 0
    // refills the slot and hands the partial buffer to the helper warp, which runs every epilogue off this loop
    const int bb = q % NRB;
    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));  // the helper has consumed this buffer's previous unit
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();
    if (tid == 0) {
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);
      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);   // WSBL: the last units stay with warps 0..K-1
    }
  }
  if (PB && warp < OKC_WSBLK && warp < nU) {  // the CTA's last units: epilogues here, not behind the helper's queue
    const int ul = nU - 1 - warp;
    const int q = seq0 + ul, bb = q % NRB;
    const int v = v0 + ul, j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;
    const int gg = lane >> 2, tt = lane & 3;
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    const int n0 = rb * 16 + gg;
    const float gsc = lgs * TWO62;
    const float nw0 = 1.f + __uint_as_float(lnw0 << 16), nw1 = 1.f + __uint_as_float(lnw1 << 16);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = 2 * tt + h;
      const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
      float sq = v0f * v0f + v1f * v1f;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
      }
      sq += __shfl_xor_sync(0xffffffffu, sq, 4);
      sq += __shfl_xor_sync(0xffffffffu, sq, 8);
      sq += __shfl_xor_sync(0xffffffffu, sq, 16);
      if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
    }
  }
  seq = seq0 + nU;
}

__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {
  const int sl = q % OKC_NS;
  if (q < nA) ring_issue<false>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);
  else ring_issue<true>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);
}

__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {
  const int lane = threadIdx.x & 31;
  WS_JOIN();  // routing tables and this CTA's ranges are ready
  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
  const int nA = a1 - a0, N = nA + (b1 - b0);
  const int njF = S.njF;
  if (lane == 0)
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
  const int gg = lane >> 2, tt = lane & 3;
  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, b1 - b0) : N;
  for (int q = 0; q < Nh; ++q) {
    if (!OKC_WSRF && !OKC_WSB && lane == 0 && q + OKC_NS < N) {  // unit q + NS goes into unit q's slot once every compute warp released it
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));
      ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);
    }
    const bool PB = q >= nA;
    const int v = PB ? b0 + (q - nA) : a0 + q;
    const int rbs = PB ? RB_B : RB_A;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
    const int bb = q % NRB;
    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wsre + bb);  // buffer free again
    // sm: (row gg, token 2tt), (row gg, token 2tt+1), (row gg+8, token 2tt), (row gg+8, token 2tt+1)
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    if (!PB) {
      const float gsc = p.gsA[ce] * TWO62;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        if (tk < cnt) {
          const float gt = (h ? sm.y : sm.x) * gsc, up = (h ? sm.w : sm.z) * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      }
      if (q == nA - 1) {  // this CTA's phase A is done: credit its units to the jobs' counters
        __threadfence();
        __syncwarp();
        if (lane == 0) {
          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;
          for (int jj = jf; jj <= jl; ++jj) {
            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);
            atomicAdd(p.doneA + jj, b - a);
          }
        }
      }
    } else {
      const float gsc = p.gsB[ce] * TWO62;
      const int n0 = rb * 16 + gg;
      const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
  }
  __threadfence();
  WS_JOIN();  // every epilogue store of this CTA is done before the grid barrier
}
#endif

template <bool BIG, bool PB>
__device__ __forceinline__ void skinny_split(int nS, int nF, int G, int c, int& v0, int& v1) {
  const float rG = __fdividef(1.f, (float)G);
  const int q = muldiv_g(nF, 1, G, rG), r = nF - q * G;
  auto fcost = [](long long k) -> long long {
    // phase-specific cost of one fat unit in skinny-unit equivalents (phase B's skinny units are slower, so its ratio is lower)
    const int fc = BIG ? (PB ? OKC_FCOSTBB : OKC_FCOSTB) : (PB ? OKC_FCOSTSB : OKC_FCOST);
    return k > 0 ? (long long)fc * k : 0;
  };
  const long long T = (long long)nS + (long long)r * fcost(q + 1) + (long long)(G - r) * fcost(q);  // total cost = G x level
  long long wA = T - (long long)G * fcost(q + 1); if (wA < 0) wA = 0;
  long long wB = T - (long long)G * fcost(q); if (wB < 0) wB = 0;
  auto W = [&](int cc) -> long long { return cc <= r ? (long long)cc * wA : (long long)r * wA + (long long)(cc - r) * wB; };
  const long long WG = W(G);
  if (nF > 0 && WG > 0) {
    // split point of CTA x: floor(nS * W(x) / WG) in float (one formula for both neighbours, so the shares tile [0, nS))
    const float sc = __fdividef((float)nS, (float)WG);
    auto split = [&](int x) -> int {
      if (x >= G) return nS;
      const int v = __float2int_rz((float)W(x) * sc);
      return v < nS ? v : nS;
    };
    v0 = split(c); v1 = split(c + 1);
  } else {
    v0 = muldiv_g(nS, c, G, rG); v1 = muldiv_g(nS, c + 1, G, rG);
  }
}

#if OKC_WGS
// ---------------------------------------------------------------- WGS: RS-wgmma for every job (row split, stream-K)
// Unit = (job, 256-row block): phase A 32 per job, phase B 16, each 16 stages of 256 K. Stage = 36 KB of weights,
// for each warpgroup q its 64 rows: 8 KB codes [grp][warp][lane][4 words] (natural mma k order) + 1 KB scales
// [grp][warp][g][h][j]; the stage's x slice (the job's token rows, rounded up to 8, x 256 K as wgmma B core matrices
// [n8][32 k8][8 rows][16 B]) sits in its own ring. Warpgroup q accumulates its 64 rows over K with wgmma m64nNk16
// (A = dequantized codes in registers, N = 8 * n-tiles) and runs its own epilogue (rows g / g + 8 are gate / up).
// Work is split by cost-weighted stage ranges (stream-K): a unit cut between two CTAs adds its partial sums into a
// global buffer (indexed by the CTA boundary) and the second contributor runs the epilogue.
#define OKC_WGSNX 3                             // x ring slots
constexpr int WGS_NS = 3;                       // weight ring slots (36 KB; freed as soon as the codes are in registers)
constexpr int WGS_NX = OKC_WGSNX;               // x ring slots (freed when the stage's last wgmma retired)
constexpr int WGS_NT = FT_T / 8;                // max n-tiles of a job
#ifndef OKC_SC6
#define OKC_SC6 1  // 6-bit scale fields (byte - base per expert, base a multiple of 8): 768 B of scales per piece
#endif
#ifndef OKC_SC6LDS
#define OKC_SC6LDS 1  // group index whose iteration issues the second scale load (W4, W5)
#endif
constexpr int WGS_SCB = OKC_SC6 ? 768 : 1024;   // scale bytes per warpgroup piece
constexpr int WGS_PIECE = 8192 + WGS_SCB;       // one warpgroup's weights in a stage
constexpr int WGS_STAGE = 4 * WGS_PIECE;        // one stage (one bulk copy, 16 B multiple; ring slots stay UNIT_BYTES)
static_assert(WGS_STAGE % 16 == 0 && WGS_STAGE <= UNIT_BYTES, "WGS stage");
constexpr int WGS_XS = WGS_NT * 4096;           // an x slot: up to FT_T rows x 256 K
constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;  // barrier indices
static_assert(BX_E + WGS_NX <= 24, "WGS barriers");
constexpr int WGS_RABB = BX_E + WGS_NX + 7;  // (wgs-x RAB) 'every CTA's split rows are zero' barrier, after HF's 2
static_assert(!WGS_RAB || (WGS_RABB + 1 <= 24 && IMB_XR && !IMB_BPF_ON), "WGS RAB (needs IMB_BPF=0)");
constexpr int WGS_TRELB = BX_E + WGS_NX + 8;  // (wgs-x TREL) tagged phase-A shares done: + 0 head share, + 1 tail share
static_assert(!WGS_TREL || (WGS_TRELB + 2 <= 24 && IMB_XR), "WGS TREL barriers");
constexpr int WGS_REL = BX_E + WGS_NX;  // (opt/xu XR) 4 release barriers
static_assert(WGS_REL + 4 <= 24, "WGS barriers");
constexpr int WGS_SLOTS = 160;                  // fixup slots per phase (>= grid + 1)
constexpr int WGS_FIXW = WGS_NT * 512;          // floats per (slot, warpgroup): [n-tile][128 threads][4]
constexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16;  // + doneAs
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
  return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
}
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;
}
// per-stage cost by n-tiles (1..8), phase A and phase B (relative units, <= 255; fit on per-CTA phase times at
// bs 96..256, t_fit2.py): tuner knobs OKC_WGSA / OKC_WGSB = 8 comma-separated values each
#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207  // tuner combo_m798 on v182x (Oct 26: bs32 +0.45, bs128 +0.94, bs256 +0.17%)
#define OKC_WGSB 100, 104, 115, 123, 132, 144, 156, 174
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
  unsigned long long r = 0;
  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
  return r;
}
constexpr int WGS_CA[8] = {OKC_WGSA};
constexpr int WGS_CB[8] = {OKC_WGSB};
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);
// gmoe: moe_fused<false> (M < OKC_BIGM) streams with its own cost tables (OKC_WGSA_S / OKC_WGSB_S)
#define OKC_WGSA_S 100, 135, 150, 175, 173, 185, 200, 207
#ifndef OKC_WGSB_S
#define OKC_WGSB_S OKC_WGSB
#endif
constexpr int WGS_CA_S[8] = {OKC_WGSA_S};
constexpr int WGS_CB_S[8] = {OKC_WGSB_S};
constexpr unsigned long long WGS_PA_S = wgs_pack8(WGS_CA_S), WGS_PB_S = wgs_pack8(WGS_CB_S);
static_assert(WGS_CA_S[0] > 0 && WGS_CB_S[0] > 0, "WGS small-M cost tables: 1..255");
static_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");
__device__ __forceinline__ int wgs_cost(const Smem& S, int pb, int cnt) {
  return (int)(((pb ? S.wpb : S.wpa) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
#define OKC_WGSREORD 1  // WGS: phase A starts with the trailing partial unit (see wgs_split)
#define OKC_GATHB 8  // WGS: x rows gathered per batch (loads first, then stores); 0 = one row at a time
#define OKC_WGSPR 1  // WGS: the x producer warp computes the stage ranges while the consumers gather
#define OKC_WGSDFIN 2  // WGS: stream-K split units finished by a designated share (see wgs_flush): bit0 phase A, bit1 phase B
#define OKC_WGSFCI 3
#define OKC_WGSGS 2  // WGS: k16 steps per wgmma commit group (4 serializes the N=16..32 variants at 96 registers: C7512)
// (mid-ncu, booth-algo 2026-11-01) phase pb's split units have exactly two shares (S.wtag, set in wgs_prefix)
__device__ __forceinline__ bool wgs_tagok(const Smem& S, int pb) { return (S.wtag >> pb) & 1u; }
static_assert(OKC_WGSFCI < 4 * (4 / OKC_WGSGS), "the first stage's flush point is always reached: a tagged finisher has no pending flush");
__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {
  (void)tag;
  mbar_wait(bar, parity);
}
template <int NTT> struct WGSMMA;
template <> struct WGSMMA<1> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<2> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<3> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<4> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<5> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<6> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<7> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<8> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
// two producer warps: the weights warp streams every stage's 36 KB through the weight ring (TMA, lane 0), the x warp
// gathers every stage's x slice into the x ring (cp.async) and, in phase B, first waits for the job's phase-A units;
// so the weights run ahead by the whole ring even while x waits
// Phase A runs a CTA's trailing partial unit FIRST, then the rest of its range in order: the CTA that holds a unit's
// first stages otherwise reaches them last, finishes the unit (read back + epilogue) and pays it exposed at the phase
// end. Returns where the first sub-range starts: [sp, g1) then [g0, sp) (sp == g0: no reordering). Phase B keeps the
// order (its first stages wait for phase A's units in order).
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
  const int ue = ((g1 - 1) >> 4) << 4;  // first stage of the unit holding the range's last stage
  return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
__device__ void wgs_ranges(const Params& p, Smem& S);  // below (needs the cost tables)
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G);  // below (NVRTC: declared before use)
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
  int ws = 0, n = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;  // log2 of 256-row units per job
    const unsigned char* base = pb ? p.wBs : p.wAs;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
      uint64_t* bar = S.bars + BW_F + ws;
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)WGS_STAGE;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(WGS_STAGE) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(WGS_STAGE), "r"(smem_u32(bar)) L2H_ARG : "memory");
      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    }
  }
}
// x producer: one bulk copy per stage (lane 0): the job's x slice for the stage is contiguous in xA (phase A, written
// by every CTA's gather pass at the start) or xB (phase B, written by the phase-A epilogues), N_pad x 512 B
constexpr int WGS_XROWS = EMAX + 8 * JMAX;  // padded rows of all jobs, upper bound
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
  // the routing tables are ready (the consumers arrive on barrier 7 right after routing): this idle warp computes the
  // stage ranges while the consumers gather phase A's x
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32 + 32 * IMB_XR) : "memory");  // (wgs-x W1d: + the releaser warp)
  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);
  __syncwarp();
  if (IMB_XR) asm volatile("bar.arrive 8, 64;\n" ::: "memory");  // (wgs-x W1e) the releaser's stage ranges
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  // (booth-algo wgs-x W1d) phase A's first nf stages were issued by the releaser warp before WS_JOIN (S.x0n): start
  // at stage nf, at the ring position the loop had there
  if (IMB_XR) mbar_wait(S.bars + WGS_REL + 4, 0);  // (wgs-x W1e) the releaser's early copies are issued
  const int nf = IMB_XR ? S.x0n : 0;
  int xs = nf == WGS_NX ? 0 : nf, n = nf;
  uint32_t xph = nf == WGS_NX ? 1u : 0u;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = xsrc;
    const int i0 = pb ? 0 : nf;
#pragma unroll 1
    for (int i = i0, gs = sp + i0 < g1 ? sp + i0 : sp + i0 - g1 + g0; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl;
      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }  // every row gathered
      }
      // phase B stage st reads inter columns 256 st .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them
      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }
      uint64_t* bar = S.bars + BX_F + xs;
      const uint32_t bytes = (uint32_t)npad * 512u;
#ifndef IMB_BPF
#define IMB_BPF 1
#endif
      uint32_t pfb = 0;
      const float* pfsrc = nullptr;
      if (IMB_BPF && pb && npad <= 16 && (g1 & 15) != 0 && gs == (((g1 - 1) >> 4) << 4) && gs >= g0) {
        // first stage of the CTA's last segment, a partial unit from stage 0: this CTA finishes it (designated). If
        // the other shares are all counted already, bring their sums along with this stage's x slice
        const int* fc = wgs_cnt(p, 1) + blockIdx.x * 4;
        const int need = 16 - (g1 - gs);
        int cv[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];\n" : "=r"(cv[w]) : "l"(fc + w) : "memory");
        if (min(min(cv[0], cv[1]), min(cv[2], cv[3])) >= need) {
          asm volatile("fence.acq_rel.gpu;\n" ::: "memory");  // (relaxed reads + fence: acquire)
          asm volatile("fence.proxy.async.global;\n" ::: "memory");
          pfb = (uint32_t)npad * 256u;  // per warpgroup: n-tiles x 128 threads x 16 B = (npad / 8) * 2048
          pfsrc = wgs_fix(p, 1) + (size_t)(blockIdx.x * 4) * WGS_FIXW;
          S.pfoff = WGS_NS * UNIT_BYTES + xs * WGS_XS + (int)bytes;
        }
      }
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes + 4u * pfb) : "memory");
      if (pfb) {
#pragma unroll
        for (int w = 0; w < 4; ++w)
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                       ::"r"(smem_u32(xring + xs * WGS_XS + bytes + w * pfb)), "l"(pfsrc + (size_t)w * WGS_FIXW), "r"(pfb), "r"(smem_u32(bar)) : "memory");
      }
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
}
// (opt/xu XR) phase-A doneAs releases of whole units, off the consumer warpgroups (see mkrel.py)
// (booth-algo wgs-x W1d, 2026-11-01; our edit of George Wu's WGS) the releaser warp is idle until phase A's first
// whole unit: right after routing it computes this CTA's phase-A stage range warp-parallel (wgs_ranges' integer
// arithmetic: total cost, then the last job whose cost prefix is <= tot * c / G, and its stage), and lane 0 issues the
// x producer's first copies (xA stage blocks after their xready) before the weight burst; the first x slices no longer
// wait for the x producer's cold first iterations under the burst (ncu-ctl DD10: first copy at WS_JOIN + 3.8 us)
__device__ __forceinline__ void wgs_xearly(const Params& p, Smem& S) {
  constexpr unsigned FULL = 0xffffffffu;
  const int lane = threadIdx.x & 31, nj = S.njF + S.njS, G = gridDim.x, c = blockIdx.x;
  uint32_t tot = 0;
  for (int j0 = 0; j0 < nj; j0 += 32) {
    const int j = j0 + lane;
    tot += __reduce_add_sync(FULL, j < nj ? (uint32_t)wgs_cost(S, 0, S.jC[j]) << 9 : 0u);
  }
  const uint32_t x0 = tot * (uint32_t)c / (uint32_t)G, x1 = tot * (uint32_t)(c + 1) / (uint32_t)G;
  uint32_t carry = 0, pre0 = 0, pre1 = 0, cs0 = 1, cs1 = 1;
  int lo0 = 0, lo1 = 0;
  for (int j0 = 0; j0 < nj; j0 += 32) {
    const int j = j0 + lane;
    const uint32_t cs = j < nj ? (uint32_t)wgs_cost(S, 0, S.jC[j]) : 0u, v = cs << 9;
    uint32_t incl = v;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const uint32_t t = __shfl_up_sync(FULL, incl, d); if (lane >= d) incl += t; }
    const uint32_t ex = carry + incl - v;
    const unsigned b0 = __ballot_sync(FULL, j < nj && ex <= x0), b1 = __ballot_sync(FULL, j < nj && ex <= x1);
    if (b0) { const int k = 31 - __clz(b0); lo0 = j0 + k; pre0 = __shfl_sync(FULL, ex, k); cs0 = __shfl_sync(FULL, cs, k); }
    if (b1) { const int k = 31 - __clz(b1); lo1 = j0 + k; pre1 = __shfl_sync(FULL, ex, k); cs1 = __shfl_sync(FULL, cs, k); }
    carry += __shfl_sync(FULL, incl, 31);
  }
  const int g0 = (lo0 << 9) + (int)((x0 - pre0) / cs0);
  const int g1 = c == G - 1 ? (nj << 9) : (lo1 << 9) + (int)((x1 - pre1) / cs1);
  const int nf = min(WGS_NX, g1 - g0), sp = wgs_split(0, g0, g1);
  if (lane == 0) {
    unsigned char* xring = reinterpret_cast<unsigned char*>(S.xbuf_ptr) + WGS_NS * UNIT_BYTES;
    int nis = 0, pj = -1, jr = 0;
#pragma unroll 1
    for (int i = 0; i < nf; ++i) {
      const int gs = sp + i < g1 ? sp + i : sp + i - g1 + g0, st = gs & 15, jj = gs >> 9;
      const int npad = ((S.jC[jj] + 7) >> 3) << 3;
      if (jj != pj) {  // padded-row base of job jj (S.jrow is built by consumer warp 0 meanwhile)
        pj = jj; jr = 0;
#pragma unroll 4
        for (int k = 0; k < jj; ++k) jr += ((S.jC[k] + 7) >> 3) << 3;
      }
      while (ld_acquire(p.xready + jj) < npad) __nanosleep(32);  // every row gathered
      uint64_t* bar = S.bars + BX_F + i;
      const uint32_t bytes = (uint32_t)npad * 512u;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_u32(xring + i * WGS_XS)), "l"(p.xA + (size_t)jr * HD + (size_t)st * npad * 256), "r"(bytes),
                   "r"(smem_u32(bar)) : "memory");
      nis = i + 1;
    }
    S.x0n = nis;
    mbar_arrive1(S.bars + WGS_REL + 4);  // (wgs-x W1e) S.x0n published to the x producer
  }
  __syncwarp();
}
__device__ void wgs_releaser(const Params& p, Smem& S) {
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32 + 32 * IMB_XR) : "memory");  // (wgs-x W1d) routing tables are ready
  asm volatile("bar.arrive 2, %0;\n" ::"n"(NTL) : "memory");  // (wgs-x W1e) its WS_JOIN arrival, without waiting
  wgs_xearly(p, S);
  asm volatile("bar.sync 8, 64;\n" ::: "memory");  // (wgs-x W1e) the x producer's stage ranges are ready
#if WGS_RAB
  {  // (wgs-x RAB) the phase-B split unit this CTA holds stage 0 of (its range's last, partial unit): its ybuf rows -> 0
    const int lane = threadIdx.x & 31, b0 = S.wgr[2], b1 = S.wgr[3];
    const int ue = (b1 - 1) >> 4;  // phase-B unit holding the range's last stage
    if (b1 > b0 && (b1 & 15) != 0 && (ue << 4) >= b0) {
      const int jj = ue >> 4, cnt = S.jC[jj];
      float* y0 = p.ybuf + (size_t)S.jS[jj] * HD + (ue & 15) * 256;
#pragma unroll 1
      for (int r = 0; r < cnt; ++r) {
        float4* y = reinterpret_cast<float4*>(y0 + (size_t)r * HD);
        y[lane] = make_float4(0.f, 0.f, 0.f, 0.f);
        y[lane + 32] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    __syncwarp();
    if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(p.ctr + 6 + (S.gen & 1)) : "memory");
  }
#endif
  if ((threadIdx.x & 31) != 0) return;
  const int g0 = S.wgr[0], g1 = S.wgr[1], sp = wgs_split(0, g0, g1);
  uint32_t ph = 0;  // parity bit per REL barrier
  int carry = 0;    // a deferred += 4 for the even unit of a pair
#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
    const int a = pass ? g0 : sp, b = pass ? sp : g1;
#pragma unroll 1
    for (int gs = a; gs < b;) {
      const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (b - gs));
      gs += s1 - s0;
      if (s0 != 0 || s1 != 16) {
#if WGS_TREL
        if (wgs_tagok(S, 0) && ((S.jC[u >> 5] + 7) >> 3) <= 4) {  // (wgs-x TREL) a tagged share of this CTA
          const int k = s1 == 16 ? 1 : 0;
          mbar_wait(S.bars + WGS_TRELB + k, 0u);
          int n;
          asm volatile("ld.volatile.shared.s32 %0, [%1];\n" : "=r"(n) : "r"(smem_u32(&S.trelc[k])) : "memory");
          if (n) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + (u >> 5) * 16 + ((u & 31) >> 1)), "r"(n) : "memory");
        }
#endif
        continue;
      }
      const int r = u & 3;
      mbar_wait(S.bars + WGS_REL + r, (ph >> r) & 1u);
      ph ^= 1u << r;
      // the next segment is this job's odd partner unit, whole: one release for both
      if ((u & 1) == 0 && gs + 16 <= b) { carry = 4; continue; }
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + (u >> 5) * 16 + ((u & 31) >> 1)), "r"(carry + 4) : "memory");
      carry = 0;
    }
  }
#if WGS_RAB
  while (ld_acquire(p.ctr + 6 + (S.gen & 1)) < (int)gridDim.x) __nanosleep(64);  // (wgs-x RAB) every CTA's split rows are zero
  mbar_arrive1(S.bars + WGS_RABB);
#endif
}
// phase A's x gather (all consumer threads of every CTA, once, at the start): this CTA's share of the jobs' padded rows
// copied into xA's per-stage wgmma layout, then counted into xready (padding rows are counted, not written)
__device__ void wgs_gather(const Params& p, Smem& S) {
  const int tid = threadIdx.x, nj = S.njF + S.njS;
  const int R = S.jrow[nj];  // R * G < 2^24: exact float muldiv, no divide routine
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
  int j = 0;
  // all of a batch's row loads first, then the stores: one x row at a time was one dependent HBM round trip per row
  // (the next row's load could not move above the previous row's store: they may alias), 1.3-7 us at bs256
  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");
  constexpr int GB = OKC_GATHB;
  for (int qb = q0; qb < q1; qb += GB) {
    uint4 v[GB];
    uint4* d[GB];
#pragma unroll
    for (int k = 0; k < GB; ++k) {
      const int q = qb + k;
      d[k] = nullptr;
      if (q < q1) {
        while (S.jrow[j + 1] <= q) ++j;
        const int r = q - S.jrow[j], cnt = S.jC[j];
        if (r < cnt) {
          const int ntt = (cnt + 7) >> 3;
          d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));
          v[k] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD) + tid);
        }
      }
    }
#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (d[k]) *d[k] = v[k];
  }
  CTA_SYNC();
  if (tid == 0) {  // count this CTA's rows per job (release: the CTA's stores are ordered before by the barrier)
    int jj = 0;
    for (int q = q0; q < q1;) {
      while (S.jrow[jj + 1] <= q) ++jj;
      const int e = min(q1, S.jrow[jj + 1]);
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.xready + jj), "r"(e - q) : "memory");
      q = e;
    }
  }
}
// Work left from the previous segment, done after the next segment's first wgmma group (so the stores and atomics it
// waits for have long completed): kind 1 = release doneA for job j (phase A), kind 2 = add the stage count of a split
// unit's share and, if that completes the unit, read the summed partials back and run its epilogue.
struct WgsPend { int kind, u, slot, nst; };
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
  if (!PB) {
    // SwiGLU straight into xB (phase B's per-stage wgmma B layout) instead of row-major inter
    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
    const float gsc = p.gsA[e] * TWO62;
    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * t + h;
      if (tk < cnt) {
        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;
        const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
                     __float2bfloat16(probe_q(v)));
      }
    }
  } else {
    // y rows only: the per-route sum of squares is formed by the final pass from these rows (no shuffles / atomics)
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
    const float gsc = p.gsB[e] * TWO62;
    const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);
      }
    }
  }
}
#ifndef IMB_EP
#define IMB_EP 1
#endif
#ifndef IMB_EPPRE
#define IMB_EPPRE 7  // phase B: prefetch at the segment start up to this many n-tiles
#endif
// (opt/xu EP) wgs_epi_tile with its operands in registers: ea / eb = phase A gsA[e] * 2^62 / unused, phase B the two
// rows' (1 + w) * gsB[e] * 2^62; cnt = S.jC[j], base = phase A xB row base (S.jrow[j] * HD), phase B S.jS[j]
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile_r(const Params& p, int cnt, int base, float ea, float eb, int r16, int nt,
                                               const float* d4) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  if (!PB) {
    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
    __nv_bfloat16* xb = p.xB + (size_t)base + (col & 7);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * t + h;
      if (tk < cnt) {
        const float gt = d4[h] * ea, up = d4[2 + h] * ea;
        const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
                     __float2bfloat16(probe_q(v)));
      }
    }
  } else {
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(base + tk) * HD + n0), d4[h] * ea);
        st_keep_f32(p.ybuf + ((size_t)(base + tk) * HD + n0 + 8), d4[2 + h] * eb);
      }
    }
  }
}
template <bool PB>
__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {
  if (pd.kind == 0) return;
  const int tid = threadIdx.x, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  if (pd.kind == 1) {
    // release (cumulative over the warpgroup's epilogue stores ordered by the barrier); pairs with the producer's
    // acquire. Unit ub wrote inter columns ub*128 .. +127: half of phase B stage ub / 2
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
    pd.kind = 0;
    return;
  }
  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
  constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;  // designated finisher in this phase
  if constexpr (DF) {
  // designated finisher (kind 3): the share processed last in time by construction (phase A: the one holding the
  // unit's last stage, run early by the reorder; phase B: the one holding stage 0, at its CTA's end). The others just
  // count with a fire-and-forget release (no atomic round trip, no drain wait); the finisher waits for their counts
  if (pd.kind == 2) {
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(fc), "r"(pd.nst) : "memory");
    pd.kind = 0;
    return;
  }
  if (wt == 0) { while (ld_acquire(fc) < 16 - pd.nst) __nanosleep(32); }
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  pd.kind = 0;
  } else {
  if (wt == 0) {
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(fc), "r"(pd.nst) : "memory");
    S.wglast[wg] = old + pd.nst == 16;
  }
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  const bool last = S.wglast[wg];
  pd.kind = 0;
  if (!last) return;
  }
  // (mid-ncu) no gpu-scope fence: the count atomic's acquire (thread 0) + the warpgroup barrier order the other
  // shares' sums before every thread's loads
  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;
  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
  // two n-tiles' loads in flight before their zeroing stores and epilogues (the scout): one at a time, each load
  // waits behind the previous tile's stores (they may alias), ntt serialized L2 round trips under full HBM load
  for (int nt0 = 0; nt0 < ntt; nt0 += 2) {
    float4 v[2];
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) {
        *reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
        const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
        wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);
      }
  }
  if (wt == 0) *fc = 0;
  if (!PB) {
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
  }
}
// one segment (stages [s0, s1) of unit u) on NTT n-tiles: accumulate, then finish (whole unit) or hand off (split)
template <bool PB, int NTT>
__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
                                        int& seq, WgsPend& pd) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = WARP_IDX(tid);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const uint32_t k16c = 16u + p.zero;  // opaque 16: the scale decode's multiply stays an IMAD (FMA pipe)
#if OKC_SC6
  const uint32_t scb = 0x60006000u + p.zero;  // SC6: bias in a register, so (view & mask) | bias is one LOP3
#endif
  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
  float d[WGS_NT][4];  // written first by a scale-d = 0 wgmma (no zeroing: ptxas would serialize the wgmmas, C7513)
  // k16 steps per commit group: the whole function shares one register budget (96 at 544 threads) and ptxas
  // serializes every wgmma if any pipeline does not fit (C7512), so the wide-N variants commit 2 steps at a time
  constexpr int GS = OKC_WGSGS;
  uint32_t af[2][GS][4];
  int prev = -1;  // x slot the last committed group may still read
  // slot-0 descriptor and code pointer, once per segment: a stage adds its slot's offset (the address field cannot
  // carry: shared addresses >> 4 stay below 2^14) instead of rebuilding the descriptor (~8 uniform ops per stage)
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * WGS_PIECE;
  // (opt/xu EP) the epilogue's global operands, loaded now (used at the segment end)
  float epa = 0.f, epb = 0.f;
  auto epload = [&]() {
    const int e = S.jE[u >> UBL];
    if (!PB) {
      epa = __ldg(p.gsA + e) * TWO62;
    } else {
      const int n0 = ((u & 15) * 16 + wg * 4 + wp) * 16 + g;
      const float gsc = __ldg(p.gsB + e) * TWO62;
      epa = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc;
      epb = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;
    }
  };
  // (n64: the extra live registers spill in the stage loop: loaded at the segment end instead, once)
  if (IMB_EP && NTT <= IMB_EPPRE) epload();
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);
    const unsigned char* pc = pc0 + ws * UNIT_BYTES;
    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
    // codes and scales one 4-step group at a time (fewer live registers)
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
#if OKC_SC6
    // SC6: per lane 6 words = 16 pairs of 6-bit fields; words 0..3 in one LDS.128 ([warp][g][16 B]), 4..5 in one
    // LDS.64 ([warp][g][8 B], 512 B in); steps 0..7 decode from words 0..2, steps 8..15 from words 3..5
    const uint4 s03 = *reinterpret_cast<const uint4*>(pc + 8192 + (wp * 8 + g) * 16);
    uint2 s45 = make_uint2(0u, 0u);
#else
    uint2 scn = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 8 + g) * 8);
#endif
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
#if OKC_SC6
      if (lg == OKC_SC6LDS) s45 = *reinterpret_cast<const uint2*>(pc + 8192 + 512 + (wp * 8 + g) * 8);
      const uint32_t wa = lg < 2 ? s03.x : s03.w, wb = lg < 2 ? s03.y : s45.x, wc = lg < 2 ? s03.z : s45.y;
#else
      const uint2 scg = scn;
#endif
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
#if !OKC_SC6
        scn = *reinterpret_cast<const uint2*>(pc + 8192 + (((lg + 1) * 4 + wp) * 8 + g) * 8);
#endif
      } else if (lane == 0) {
        mbar_arrive1(S.bars + BW_E + ws);  // every code and scale of this stage is in registers: weights slot free
      }
#pragma unroll
      for (int h = 0; h < 4 / GS; ++h) {
        const int ci = lg * (4 / GS) + h;  // commit group index in the stage
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          const int js = h * GS + jj;      // k16 step within the 4-step load group
          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
          uint32_t r0, r1, r2, r3;
          dq4(q, r0, r1, r2, r3);
          // scales stored [j][h] (rows g, g+8 of step j side by side): one PRMT + one IMAD build both rows' scales in
          // one bf16x2, and the multiplies broadcast its halves (HMUL2 .H0_H0 / .H1_H1): 2 instructions per k16 fewer
#if OKC_SC6
          // SC6 tiling of 3 words (a, b, c) into 8 views whose bits 4-9 / 20-25 hold the 6-bit fields of rows g / g+8
          // (design/opt/sc6l/NOTES.md); field = byte - base, bias exponent 192: the bf16 scale is cand25's exactly
          const int pi = (lg & 1) * 4 + js;
          const uint32_t sv = pi == 0 ? wa * 16u                         // IMAD.SHL (FMA pipe)
                            : pi == 1 ? wa >> 2
                            : pi == 2 ? wb * 4u                          // IMAD.SHL
                            : pi == 3 ? wb >> 6
                            : pi == 4 ? wc >> 4
                            : pi == 5 ? __funnelshift_r(wc, wc, 10)
                            : pi == 6 ? __byte_perm(wa, wb, 0x7341u)
                            :           __byte_perm(wc, wb, 0x6250u);
          const uint32_t sgp = (sv & 0x03F003F0u) | scb;
#else
          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;
          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
#endif
          af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);
          af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);
        }
        wg_fence();
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          if (FIRST && ci == 0 && jj == 0)
            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);
          else
            WGSMMA<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],
                             xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));
        }
        wg_commit();
        wg_wait<1>();
        if (ci == 0) {
          if (prev >= 0) {  // the previous stage's last group just retired: its x slot is free
            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
            prev = -1;
          }
        }
        // the previous segment's deferred work, behind group OKC_WGSFCI of the first stage (scout: CI 3 lets this WG's
        // own red.adds / epilogue stores drain a little longer before the count / release atomics: +0.5-1%)
        if (FIRST && ci == OKC_WGSFCI && pd.kind) wgs_flush<PB>(p, S, pd);
      }
    }
    prev = xs;
    ++seq;
  };
  stage(okc_tag<true>{});
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st) stage(okc_tag<false>{});
  wg_wait<0>();
  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
  if (OKC_WGSX & 8) { if (d[0][0] == 1234.5f) S.wglast[0] = 7; return; }
#if WGS_RAB
  if constexpr (PB) {
    if (slot >= 0) {  // (wgs-x RAB) a phase-B split share: scaled partial sums added into ybuf (rows zeroed at start)
      static_assert(IMB_EP, "WGS RAB: the epilogue operands come from epload");
      const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
      if (NTT > IMB_EPPRE) epload();
      const int cnt = S.jC[j], base = S.jS[j];
      mbar_wait(S.bars + WGS_RABB, 0u);  // every CTA's split rows are zero (completed long before phase B)
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) {
        const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * (lane & 3);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          if (tok0 + h < cnt) {
            float* y = p.ybuf + (size_t)(base + tok0 + h) * HD + n0;
            asm volatile("red.global.add.f32 [%0], %1;\n" ::"l"(y), "f"(d[nt][h] * epa) : "memory");
            asm volatile("red.global.add.f32 [%0], %1;\n" ::"l"(y + 8), "f"(d[nt][2 + h] * epb) : "memory");
          }
        }
      }
      return;
    }
  }
#endif
  if (slot >= 0) {  // a share of a unit split between CTAs: add it now, count it later (deferred)
    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
    if constexpr (NTT <= 4 && !PB) {
      // (mid-ncu, booth-algo 2026-11-01) phase A unit split between exactly two CTAs (wgs_tagok), shares in REORD
      // order (either may end last): a relaxed exchange of the launch tag on the (slot, warpgroup) count word decides.
      // The first stores its partials as launch-tagged 64-bit words and leaves; the last polls them (warp-uniform
      // exit), adds them to its own (d + other = the shipped fixup total), resets the words and the count word,
      // finishes the unit and releases doneAs as the shipped last share does. No acq_rel atomic, no gpu-scope fence
      if (wgs_tagok(S, 0)) {
        const uint32_t tag = (uint32_t)S.gen | 0x80000000u;
        unsigned long long* fw = reinterpret_cast<unsigned long long*>(wgs_fix(p, 0) + (size_t)(slot * 4 + wg) * WGS_FIXW) + wt;
        int* fc = wgs_cnt(p, 0) + slot * 4 + wg;
        if (wt == 0) {
          uint32_t old;
          asm volatile("atom.relaxed.gpu.global.exch.b32 %0, [%1], %2;\n" : "=r"(old) : "l"(fc), "r"(tag) : "memory");
          S.wglast[wg] = old == tag;
        }
        asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
        if (!__all_sync(0xffffffffu, S.wglast[wg] != 0)) {
#pragma unroll
          for (int nt = 0; nt < NTT; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i)
              asm volatile("st.relaxed.gpu.global.b64 [%0], %1;\n" ::"l"(fw + (nt * 4 + i) * 128),
                           "l"(((unsigned long long)tag << 32) | (unsigned long long)__float_as_uint(d[nt][i])) : "memory");
#if WGS_TREL
          if (wt == 0) mbar_arrive1(S.bars + WGS_TRELB + (s1 == 16 ? 1 : 0));  // (wgs-x TREL) not the finisher
#endif
          return;
        }
        float v[NTT][4];
        for (;;) {  // warp-uniform exit (a per-thread exit collapses the stage loops' register allocation)
          bool ok = true;
#pragma unroll
          for (int nt = 0; nt < NTT; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              unsigned long long w;
              asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];\n" : "=l"(w) : "l"(fw + (nt * 4 + i) * 128) : "memory");
              v[nt][i] = __uint_as_float((uint32_t)w);
              ok = ok && (uint32_t)(w >> 32) == tag;
            }
          if (__all_sync(0xffffffffu, ok)) break;
          __nanosleep(32);
        }
#pragma unroll
        for (int nt = 0; nt < NTT; ++nt)
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            asm volatile("st.relaxed.gpu.global.b64 [%0], %1;\n" ::"l"(fw + (nt * 4 + i) * 128), "l"(0ull) : "memory");
            d[nt][i] += v[nt][i];
          }
        if (wt == 0) asm volatile("st.relaxed.gpu.global.s32 [%0], %1;\n" ::"l"(fc), "r"(0) : "memory");
        const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
        if (IMB_EP && NTT > IMB_EPPRE) epload();
        const int cnt = S.jC[j], base = S.jrow[j] * HD;
#pragma unroll
        for (int nt = 0; nt < NTT; ++nt) {
          const float d4[4] = {d[nt][0], d[nt][1], d[nt][2], d[nt][3]};
          if (IMB_EP) wgs_epi_tile_r<PB>(p, cnt, base, epa, epb, r16, nt, d4);
          else wgs_epi_tile<PB>(p, S, j, r16, nt, d4);
        }
        // doneAs as the shipped last share: after the warpgroup's epilogue stores (barrier), one release
        asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
#if WGS_TREL
        if (wt == 0) {  // (wgs-x TREL) the releaser warp releases doneAs (no gpu-scope fence in this warpgroup)
          atomicAdd(&S.trelc[s1 == 16 ? 1 : 0], 1);
          mbar_arrive1(S.bars + WGS_TRELB + (s1 == 16 ? 1 : 0));
        }
#else
        if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + ((u & 31) >> 1)), "r"(1) : "memory");
#endif
        return;
      }
    }
#ifndef IMB_BFIN
#define IMB_BFIN 1
#endif
#ifndef IMB_AFIN
#define IMB_AFIN 0
#endif
    if ((PB ? (IMB_BFIN && s0 == 0) : (IMB_AFIN && s1 == 16)) && ((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1)) {
      // (opt/imb) designated finisher with its own share in registers: wait for the other shares' counts, read their
      // sum (every n-tile load in flight at once), add, zero the buffer, run the epilogue
      if (pd.kind) wgs_flush<PB>(p, S, pd);  // (a one-stage segment's flush point may not have been reached)
      int* fc = wgs_cnt(p, PB) + slot * 4 + wg;
      int pfo = -1;
      if (PB && IMB_BPF && NTT <= 2) asm volatile("ld.volatile.shared.s32 %0, [%1];\n" : "=r"(pfo) : "r"(smem_u32(&S.pfoff)));
      if (pfo >= 0) {  // prefetched by the x producer (counts complete, on this segment's first x-full barrier)
        const unsigned char* src = ring + pfo + (wg * NTT * 128 + wt) * 16;
#pragma unroll
        for (int nt = 0; nt < NTT; ++nt) *reinterpret_cast<float4*>(fb + nt * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
        const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
        if (IMB_EP && NTT > IMB_EPPRE) epload();
        const int cnt = S.jC[j], base = PB ? S.jS[j] : S.jrow[j] * HD;
#pragma unroll
        for (int nt = 0; nt < NTT; ++nt) {
          const float4 v = *reinterpret_cast<const float4*>(src + nt * 2048);
          const float d4[4] = {d[nt][0] + v.x, d[nt][1] + v.y, d[nt][2] + v.z, d[nt][3] + v.w};
          if (IMB_EP) wgs_epi_tile_r<PB>(p, cnt, base, epa, epb, r16, nt, d4);
          else wgs_epi_tile<PB>(p, S, j, r16, nt, d4);
        }
        if (wt == 0) *fc = 0;
        return;
      }
      if (wt == 0) { while (ld_acquire(fc) < 16 - (s1 - s0)) __nanosleep(32); }
      // (mid-ncu) no gpu-scope fence: thread 0's acquire + the warpgroup barrier order the other shares' sums before
      // every thread's loads (causality through the barrier, as a semaphore wait); the fence waited for this SM's
      // in-flight bulk copies
      asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
      float4 v[NTT];
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) v[nt] = __ldcg(reinterpret_cast<const float4*>(fb + nt * 512));
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) *reinterpret_cast<float4*>(fb + nt * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
      const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
      if (IMB_EP && NTT > IMB_EPPRE) epload();
      const int cnt = S.jC[j], base = PB ? S.jS[j] : S.jrow[j] * HD;
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) {
        const float d4[4] = {d[nt][0] + v[nt].x, d[nt][1] + v[nt].y, d[nt][2] + v[nt].z, d[nt][3] + v[nt].w};
        if (IMB_EP) wgs_epi_tile_r<PB>(p, cnt, base, epa, epb, r16, nt, d4);
        else wgs_epi_tile<PB>(p, S, j, r16, nt, d4);
      }
      if (wt == 0) *fc = 0;
      if (!PB) pd = WgsPend{1, u, -1, 0};  // doneAs release deferred like a whole unit's
      return;
    }
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
    // kind 3: this share finishes the unit (designated finisher, OKC_WGSDFIN): phase A the share holding stage 15,
    // phase B the one holding stage 0
    pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};
    return;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
  if (IMB_EP) {
    if (NTT > IMB_EPPRE) epload();
    const int cnt = S.jC[j], base = PB ? S.jS[j] : S.jrow[j] * HD;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile_r<PB>(p, cnt, base, epa, epb, r16, nt, d[nt]);
  } else {
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
  }
  if (!PB) {
    if (IMB_XR) mbar_arrive1(S.bars + WGS_REL + (u & 3));  // (opt/xu XR) the releaser warp releases doneA
    else pd = WgsPend{1, u, -1, 0};  // the doneA release waits until the stores are done: deferred
  }
}
template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {
  // (__forceinline__: outlined by NVVM when it grows, a CALL that makes ptxas serialize every wgmma, C7510)
  constexpr int UBL = PB ? 4 : 5;
  WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {
    if (gs >= ge) {  // [sp, g1) done: then [g0, sp); the bounds come back from smem (no extra live state)
      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
      if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;
    }
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
    // a unit split between CTAs: its fixup slot is the CTA holding its first stage
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));
    const int ntt = (S.jC[u >> UBL] + 7) >> 3;
    switch (ntt) {
      case 1: wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 5: wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 6: wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 7: wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;
    }
    gs += s1 - s0;
  }
  wgs_flush<PB>(p, S, pd);
}
// cost-weighted stage ranges: per-stage cost by the job's n-tiles, a prefix per job and phase (S.wcp, S.wcpB)
// all 32-bit (tot * c < 2^32: tot <= 136 jobs x 512 stages x 255 x 132): no 64-bit divide subroutine calls, which run
// from a cold instruction cache at the start of every launch
__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {
  uint32_t acc = 0, accB = 0, cmA = 1, cmB = 1;
  for (int j = 0; j < nj; ++j) {
    S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;
    const uint32_t ca = (uint32_t)wgs_cost(S, 0, S.jC[j]), cb = (uint32_t)wgs_cost(S, 1, S.jC[j]);
    acc += ca << 9;
    accB += cb << 8;
    cmA = max(cmA, ca); cmB = max(cmB, cb);
  }
  S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;
  S.wtot = acc; S.wtotB = accB;
  // (mid-ncu) a CTA range costs >= tot / G - 1 >= 18 cm - 1, so it spans >= 17 stages: two shares per split unit
  S.wtag = (acc >= 18u * cmA * gridDim.x ? 1u : 0u) | (accB >= 18u * cmB * gridDim.x ? 2u : 0u);
}
// stage at cost position x (phase pb), the stage whose cost interval holds x
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;  // job: last j with prefix(j) <= x
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
  const uint32_t cs = (uint32_t)wgs_cost(S, pb, S.jC[lo]);
  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
}
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
}
// this CTA's stage ranges (stream-K over 256-row units x 16 stages), one thread: the producers stream the same
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
  const int nj = S.njF + S.njS;
  wgs_prefix(S, nj);
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
}
// the CTA whose range holds stage s (the fixup slot of a split unit is the CTA holding its first stage)
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 - pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(S, pb, S.jC[j]);
  // largest c with floor(tot * c / G) < xe
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
  if (c > G - 1) c = G - 1;
  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
  return c;
}
#endif

template <bool PB, bool BIG>
__device__ __forceinline__ void run_phase(const Params& p, Smem& S, __nv_bfloat16* xbuf) {
  const int njF = S.njF, njS = S.njS;
  const int ubs = PB ? UB_B : UB_A, rbs = PB ? RB_B : RB_A;
  const int nS = njS * rbs, nF = njF * ubs;
  // fat units first (round robin over CTAs), then a skinny share sized so every CTA carries the same cost
#if OKC_TINY
  if (nF > 0) __trap();  // tiny build (M <= 8): a job never has more than 8 tokens, so there are no fat units
#else
  if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }
#endif
  const int G = gridDim.x, c = blockIdx.x;
  int v0, v1;
  const int nSs = nS - dyn_pool(nS, G);  // static skinny units; [nSs, nS) is the run-time pool
  skinny_split<BIG, PB>(nSs, nF, G, c, v0, v1);
  // cross-phase prefill: a CTA without phase-B fat units starts phase B with its skinny share, so phase A's last ring
  // refills already fetch those units (same split function as phase B uses)
  int cB0 = 0, cBn = 0;
  bool cpf = false;
  if (!PB) {
    const int nFB = njF * UB_B;
    if (c >= nFB) {
      int b1;
      skinny_split<BIG, true>(njS * RB_B - dyn_pool(njS * RB_B, G), nFB, G, c, cB0, b1);
      cBn = b1 - cB0;
      cpf = OKC_CPFF || njF == 0;
    }
  }
#if OKC_WS
  (void)cpf; (void)cBn;
  skinny_ring_ws<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);
#else
  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,
                  reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + OKC_NS * UNIT_BYTES), cpf, cB0, cBn, nS, nSs);
#endif
}

// a volatile shared load at every use: hoisted, the pointer would stay live across the accumulate loops (96-register
// cap: spills)
__device__ __forceinline__ float* ss_cur() {
#if OKC_WGS
  unsigned long long v;
  asm volatile("ld.volatile.shared.u64 %0, [%1];\n" : "=l"(v) : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->ssp)));
  return reinterpret_cast<float*>(v);
#else
  return reinterpret_cast<const Smem*>(smem_raw)->ssp;  // the skinny / fat builds have registers to spare: let it hoist
#endif
}
#if OKC_WGS && OKC_WGSFINSS && OKC_FINX
__device__ __noinline__ void fin_wgs2(const float* __restrict__ ybuf, const float* __restrict__ topk_w,
                                      __nv_bfloat16* __restrict__ out, int M, const Smem& S, float* red) {
  static_assert(HD == NT * 8, "8 columns per thread");
  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = WARP_IDX(tid);
  const int G = gridDim.x;
  for (int tk = blockIdx.x; tk < M; tk += (OKC_FINX == 2 ? 2 : 1) * G) {
    constexpr int U = OKC_FINX == 2 ? 2 : 1;
    int qv[U][8];
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) qv[u][sl] = tk + u * G < M ? S.pos[(tk + u * G) * 8 + sl] : -1;
    float ps[U][8];
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int sl = 7; sl >= 0; --sl) {
        ps[u][sl] = 0.f;
        if (qv[u][sl] >= 0) {
          const float4* src = reinterpret_cast<const float4*>(ybuf + (size_t)qv[u][sl] * HD) + tid * 2;
          const float4 a = __ldg(src), b = __ldg(src + 1);
          ps[u][sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        }
      }
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[u][sl] >= 0) {  // uniform over the CTA
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) ps[u][sl] += __shfl_xor_sync(0xffffffffu, ps[u][sl], o);
        }
    if (lane == 0) {
#pragma unroll
      for (int u = 0; u < U; ++u)
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) red[warp * 8 * U + u * 8 + sl] = ps[u][sl];
    }
    CTA_SYNC();
    if (tid < 8 * U) {
      float tsum = 0.f;
      for (int w = 0; w < NW; ++w) tsum += red[w * 8 * U + tid];
      red[NW * 8 * U + tid] = tsum;
    }
    CTA_SYNC();
#pragma unroll
    for (int u = 0; u < U; ++u) {
      if (tk + u * G >= M) continue;
      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[u][sl] >= 0) {
          const float r = topk_w[(tk + u * G) * 8 + sl] * rsqrtf(red[NW * 8 * U + u * 8 + sl] * (1.f / HD) + 1e-8f);
          const float4* src = reinterpret_cast<const float4*>(ybuf + (size_t)qv[u][sl] * HD) + tid * 2;
          const float4 a = __ldg(src), b = __ldg(src + 1);
          acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;
          acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;
        }
      uint4 o;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        ow[i] = *reinterpret_cast<uint32_t*>(&v);
      }
      *reinterpret_cast<uint4*>(out + (size_t)(tk + u * G) * HD + tid * 8) = o;
    }
    CTA_SYNC();  // red is reused by the next iteration
  }
}
#endif
template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  const int tid = threadIdx.x;
  DBG(0);
  // programmatic dependent launch: everything below reads the previous kernel's outputs (routing, x) or writes
  // scratch, so wait for it here; without the launch attribute this returns at once
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#if OKC_WGS
  if (tid == 0) { S.wpa = BIG ? WGS_PA : WGS_PA_S; S.wpb = BIG ? WGS_PB : WGS_PB_S; }  // gmoe: read after route()'s barriers
#endif
#if OKC_WS
  if (tid >= NT) { ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }
#endif
#if OKC_WGS
  if (tid >= NT) {
    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else if (!IMB_XR || tid < NT + 64) wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else wgs_releaser(p, S);
    return;
  }
#endif
#if FAST1_ON
  // tiny build (M <= 8): every touched expert is one skinny job, in expert order, so this CTA's first units follow
  // from the touched-expert mask alone; the last warp issues them before routing, off the cold-start critical path
  if (tid >= NT - 32) {
    const int ln = tid & 31;
#if OKC_SPLIT
    // per-expert entry counts -> jobs per expert (ceil(c / 8)) -> inclusive prefix over experts (lane = expert)
    S.fcnt[ln] = 0;
    __syncwarp();
    for (int i0 = 0; i0 < p.M * 8; i0 += 32) {
      const int i = i0 + ln;
      int e = -1;
      if (i < p.M * 8) { e = __ldg(p.topk_ids + i) - p.lo; if (e < 0 || e >= p.nloc) e = -1; }
      const unsigned peers = __match_any_sync(0xffffffffu, e);
      if (e >= 0 && ln == __ffs(peers) - 1) atomicAdd(&S.fcnt[e], __popc(peers));
    }
    __syncwarp();
    int jincl = (S.fcnt[ln] + SK_T - 1) / SK_T;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, jincl, d); if (ln >= d) jincl += v; }
    const int njob = __shfl_sync(0xffffffffu, jincl, 31);
    const int nS1 = njob * RB_A - dyn_pool(njob * RB_A, gridDim.x);
    const float rG1 = __fdividef(1.f, (float)gridDim.x);
    const int v01 = muldiv_g(nS1, blockIdx.x, gridDim.x, rG1), v11 = muldiv_g(nS1, blockIdx.x + 1, gridDim.x, rG1);
    const int n1 = min(OKC_FAST1, v11 - v01);
    int fex[OKC_FAST1 > 0 ? OKC_FAST1 : 1];
#pragma unroll
    for (int i = 0; i < OKC_FAST1; ++i) {
      const int jj = (v01 + i) >> RB_A_LOG;   // (n1 is warp-uniform: every lane runs the same ballots)
      fex[i] = i < n1 ? __ffs(__ballot_sync(0xffffffffu, jincl > jj)) - 1 : 0;
    }
#elif OKC_F1EARLY
    // the topk loads go out first (E <= 64 in the tiny builds: two per lane at most) and lane 0 initializes the
    // barriers while they are in flight (the inits used to wait behind the cold loads)
    uint32_t m = 0;
    const int E8 = p.M * 8;
    const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;
    if (ln == 0) {
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (ln < E8) { const int e = ev0 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    if (ln + 32 < E8) { const int e = ev1 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    for (int i = ln + 64; i < E8; i += 32) {  // (never in the tiny builds: M <= 8)
      const int e = __ldg(p.topk_ids + i) - p.lo;
      if (e >= 0 && e < p.nloc) m |= 1u << e;
    }
    m = __reduce_or_sync(0xffffffffu, m);
#endif
    if (ln == 0) {
#if OKC_SPLIT || !OKC_F1EARLY
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
#if OKC_SPLIT
      const int v0 = v01, n = n1;
#else
      const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);  // static part (pool tail claimed at run time)
      const float rG = __fdividef(1.f, (float)gridDim.x);
      const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
      const int n = min(OKC_FAST1, v1 - v0);
#endif
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#if OKC_SPLIT
#pragma unroll
      for (int i = 0; i < OKC_FAST1; ++i) {
        if (i >= n) break;
        const int v = v0 + i;
        const int e = fex[i];
#else
      for (int i = 0; i < n; ++i) {
        const int v = v0 + i;
        const int e = (int)__fns(m, 0, (v >> RB_A_LOG) + 1);
#endif
        const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_BYTES;
        unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_BYTES) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                     ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(S.bars + i)) L2H_ARG : "memory");
      }
      S.preissued = n > 0 ? n : 0;
    }
  }
#endif
  // pull every token row of x into L2 now (one 128 B line per thread-iteration); the skinny jobs read them later
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  for (int i = tid; i < (OKC_PRMTSC ? 0 : 256); i += NT) {  // fp8 e4m3 code -> bf16x2(value * 2^64), computed (no global load)
    const int sgn = i >> 7, ex = (i >> 3) & 15, mt = i & 7;
    uint32_t b;
    if (ex == 15 && mt == 7) {
      b = 0xFFFFu;
    } else {
      float v = ex == 0 ? (float)mt * 0x1p-9f : (1.f + (float)mt * 0.125f) * __int_as_float((ex - 7 + 127) << 23);
      v *= 0x1p64f;
      b = __float_as_uint(sgn ? -v : v) >> 16;
    }
    S.lut[i] = b | (b << 16);
  }
  if (tid == 0) {
#if !FAST1_ON
#if OKC_WGS
    // full slots (TMA tx), empty slots (one arrival per consumer warp), partials ready (every consumer thread),
    // partial buffer free (the epilogue warpgroup)
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
    if (IMB_XR) for (int k = 0; k < 4; ++k) mbar_init(S.bars + WGS_REL + k, NT);
    if (IMB_XR) mbar_init(S.bars + WGS_REL + 4, 1);  // (wgs-x W1e) the releaser's early x copies issued
#if WGS_RAB
    mbar_init(S.bars + WGS_RABB, 1);  // (wgs-x RAB) the releaser: every CTA's split rows are zero
#if WGS_TREL
    mbar_init(S.bars + WGS_TRELB, 4);  // (wgs-x TREL) one arrival per consumer warpgroup
    mbar_init(S.bars + WGS_TRELB + 1, 4);
    S.trelc[0] = 0;
    S.trelc[1] = 0;
#endif
#endif
#else
    for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#endif
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    S.preissued = 0;
#endif
    S.seq = 0;
    S.fseq = 0;
    S.preissuedB = 0;
    S.pfoff = -1;
    S.xbuf_ptr = xbuf;
    // the generation can only change at this launch's grid barrier, which every CTA reaches after this point
    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);  // launch generation (bumped at the barrier)
    S.gen = gen;
    S.ssp = (gen & 1) ? p.ss1 : p.ss;
  }
#if SKDYN
  for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
#endif
  route(p, S);
#if OKC_WGS && OKC_WGSPR
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32 + 32 * IMB_XR) : "memory");  // the x producer computes the stage ranges (wgs-x W1d: + releaser)
#endif
  DBG(1);
  {  // the previous launch's ss copy and barrier counter are the next launch's: zero them now (this CTA's share)
    float* other = (S.gen & 1) ? p.ss : p.ss1;
    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
#if WGS_RAB
    if (blockIdx.x == 0 && tid == 0) p.ctr[6 + ((S.gen + 1) & 1)] = 0;  // (wgs-x RAB) the next launch's zeroing count
#endif
  }
#if OKC_WS
  if (tid == 0) {  // this CTA's unit ranges for the helper warp (the same exact split run_phase uses: no fat jobs)
    const int G = gridDim.x, c = blockIdx.x;
    const float rG = __fdividef(1.f, (float)G);
    const int nA = S.njS * RB_A, nB = S.njS * RB_B;
    S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);
    S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);
  }
  WS_JOIN();
#endif
#if OKC_WGS
  if (tid < 32) {  // padded-row base of every job in xA / xB (warp scan)
    const int nj = S.njF + S.njS;
    int carry = 0;
    for (int j0 = 0; j0 < nj; j0 += 32) {
      const int j = j0 + tid;
      const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;
      int incl = v;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(0xffffffffu, incl, d); if (tid >= d) incl += t; }
      if (j < nj) S.jrow[j] = carry + incl - v;
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (tid == 0) S.jrow[nj] = carry;
  }
  CTA_SYNC();
  // phase A's x into xA (this CTA's share of the rows), before the producers start: its x reads do not queue behind
  // every CTA's first weight stages
  wgs_gather(p, S);
  DBG(7);
  WS_JOIN();
  DBG(6);
  {
    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
    int seq = 0;
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
    DBG(2);
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
    DBG(3);
  }
#else
  run_phase<false, BIG>(p, S, xbuf);
  DBG(2);
  run_phase<true, BIG>(p, S, xbuf);
  DBG(3);
#endif
#if OKC_WS
  WS_JOIN();  // the helper's last epilogue stores are visible
#endif
  // programmatic dependent launch: the next kernel may start its own prologue now (its griddepcontrol.wait still
  // waits for this whole grid to finish and its writes to be visible)
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  // grid barrier on this launch's counter (two, by generation: the other one was zeroed by this launch for the next);
  // the last arriver bumps the generation, which no CTA of this launch reads again
#if OKC_FINPF && OKC_FINCOL && !OKC_WGS
  // the CTA's first final item: its routing (pos) and route weights are inputs, so they load before the barrier
  constexpr int FSEGP = HD / (NT * 4);
  const int itp = blockIdx.x;
  const bool hasp = itp < p.M * FSEGP;
  const int tkp = hasp ? itp / FSEGP : 0;
  int qvp[8];
  float wvp[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    qvp[s] = hasp ? (int)S.pos[tkp * 8 + s] : -1;
    wvp[s] = (qvp[s] >= 0) ? __ldg(p.topk_w + tkp * 8 + s) : 0.f;
  }
#endif
#ifndef OKC_CDRY
  CTA_SYNC();
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    __threadfence();
    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
    while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
  }
  CTA_SYNC();
  DBG(4);
  // phases A and B are over everywhere: zero the per-launch flags for the next launch (this CTA's share)
  {
    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
    if (i0 < 2) p.ctr[i0] = 0;  // dynamic pool counters
    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
#if OKC_WGS
    for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;
    for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
#endif
  }
#else
  // (opt/icache) the final pass runs twice from one code site: a dry pass (no global loads or stores; this CTA's
  // smem only) right after this CTA arrives at the grid barrier fetches its instructions while the barrier is pending
  CTA_SYNC();
  int* bc_ = p.ctr + 4 + (S.gen & 1);
  if (tid == 0) {
    __threadfence();
    const int old = atomicAdd(bc_, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
  }
#endif
  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]
#if OKC_WGS && OKC_WGSFINSS && OKC_FINX
  fin_wgs2(p.ybuf, p.topk_w, p.out, p.M, S, reinterpret_cast<float*>(xbuf));
#elif OKC_WGS && OKC_WGSFINSS
  // item = one token's whole row (thread = 8 columns): pass 1 sums each local route's y^2 over the row (warp
  // shuffles, then the 16 warps' partials through smem: the ring is free now), pass 2 re-reads the rows (L2 hits)
#ifndef OKC_CDRY
  {
    static_assert(HD == NT * 8, "8 columns per thread");
    float* red = reinterpret_cast<float*>(xbuf);
    const int lane = tid & 31, warp = WARP_IDX(tid);
    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
      int qv[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
      float ps[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        ps[sl] = 0.f;
        if (qv[sl] >= 0) {
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        }
      }
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {  // uniform over the CTA (one token)
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);
        }
      if (lane == 0) {
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) red[warp * 8 + sl] = ps[sl];
      }
      CTA_SYNC();
      if (tid < 8) {
        float tsum = 0.f;
        for (int w = 0; w < NW; ++w) tsum += red[w * 8 + tid];
        red[NW * 8 + tid] = tsum;
      }
      CTA_SYNC();
      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {
          const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
          acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;
          acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;
        }
      uint4 o;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        ow[i] = *reinterpret_cast<uint32_t*>(&v);
      }
      *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      CTA_SYNC();  // red is reused by the next token
    }
  }
#else
  {
    static_assert(HD == NT * 8, "8 columns per thread");
    float* red = reinterpret_cast<float*>(xbuf);
    const int lane = tid & 31, warp = WARP_IDX(tid);
#ifdef OKC_CDRY_CTL
    const int pass0 = p.zero == 0 ? 1 : 0;  // control: same code, the dry pass never runs
#else
    const int pass0 = 0;
#endif
#pragma unroll 1
    for (int pass = pass0; pass < 2; ++pass) {
    const bool real = pass != 0;
    if (real) {
      if (tid == 0) { while (ld_acquire(bc_) < (int)gridDim.x) __nanosleep(64); }
      CTA_SYNC();
      DBG(4);
      const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
      if (i0 < 2) p.ctr[i0] = 0;  // dynamic pool counters
      for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
      for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;
      for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
    }
    const int tkend = real ? p.M : min(p.M, (int)blockIdx.x + 1);
    for (int tk = blockIdx.x; tk < tkend; tk += gridDim.x) {
      int qv[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
      float ps[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        ps[sl] = 0.f;
        if (real && qv[sl] >= 0) {
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldg(src), b = __ldg(src + 1);  // (booth-algo moe-port) .nc ybuf reads in the CDRY final pass (g29-ours)
          // (booth-algo wgs-x WGS-R1 FC, 2026-11-02) the row's quads stay in shared memory (the idle ring) for the
          // weighted sum below: one ybuf load per row instead of two
          reinterpret_cast<float4*>(xbuf)[64 + (sl * 2) * NT + tid] = a;
          reinterpret_cast<float4*>(xbuf)[64 + (sl * 2 + 1) * NT + tid] = b;
          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        }
      }
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {  // uniform over the CTA (one token)
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);
        }
      if (lane == 0) {
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) red[warp * 8 + sl] = ps[sl];
      }
      CTA_SYNC();
      if (tid < 8) {
        float tsum = 0.f;
        for (int w = 0; w < NW; ++w) tsum += red[w * 8 + tid];
        red[NW * 8 + tid] = tsum;
      }
      CTA_SYNC();
      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {
          const float r = (real ? p.topk_w[tk * 8 + sl] : 0.f) * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
          // (wgs-x WGS-R1 FC) the quads parked by the sum-of-squares pass above (shared memory, same values)
          const float4 a = real ? reinterpret_cast<const float4*>(xbuf)[64 + (sl * 2) * NT + tid] : make_float4(0.f, 0.f, 0.f, 0.f);
          const float4 b = real ? reinterpret_cast<const float4*>(xbuf)[64 + (sl * 2 + 1) * NT + tid] : make_float4(0.f, 0.f, 0.f, 0.f);
          acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;
          acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;
        }
      uint4 o;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        ow[i] = *reinterpret_cast<uint32_t*>(&v);
      }
      if (real) *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      CTA_SYNC();  // red is reused by the next token
    }
    }
  }
#endif
#elif OKC_FINCOL
  // column-parallel: item = (token, 1024-column segment); thread = 4 columns
  constexpr int FSEG = HD / (NT * 4);  // column segments per token (thread = 4 columns)
  int it0 = blockIdx.x;
  if (hasp) {   // first item: weights / positions from before the barrier; all 16 loads issued before the math
    const int col = (itp % FSEG) * (NT * 4) + tid * 4;
    float ssv[8];
    float4 yv[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      ssv[s] = qvp[s] >= 0 ? __ldcg(ss_cur() + qvp[s]) : 0.f;
      yv[s] = qvp[s] >= 0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)qvp[s] * HD + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (qvp[s] >= 0) {
        const float r = wvp[s] * rsqrtf(ssv[s] * (1.f / HD) + 1e-8f);
        acc.x += r * yv[s].x; acc.y += r * yv[s].y; acc.z += r * yv[s].z; acc.w += r * yv[s].w;
      }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&o0);
    o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tkp * HD + col) = o;
  }
  it0 += gridDim.x;
  for (int it = it0; it < p.M * FSEG; it += gridDim.x) {
    const int tk = it / FSEG, col = (it % FSEG) * (NT * 4) + tid * 4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
        const float4 v = __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD + col));
        acc.x += r * v.x; acc.y += r * v.y; acc.z += r * v.z; acc.w += r * v.w;
      }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&o0);
    o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tk * HD + col) = o;
  }
#else
  for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
        const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD) + tid * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float4 v = __ldcg(src + i);
          acc[4 * i] += r * v.x; acc[4 * i + 1] += r * v.y; acc[4 * i + 2] += r * v.z; acc[4 * i + 3] += r * v.w;
        }
      }
    }
    uint4 o[2];
    uint32_t* ow = reinterpret_cast<uint32_t*>(o);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
      ow[i] = *reinterpret_cast<uint32_t*>(&v);
    }
    uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 16);
    dst[0] = o[0]; dst[1] = o[1];
  }
#endif
  DBG(5);  // nothing to reset at exit: the flags were zeroed after the barrier, ss is double buffered
}

}  // namespace okc


// ---------------------------------------------------------------- host interface (replaces the torch launcher)
#define OKC_OFF(f) (long long)((const char*)&qp.f - (const char*)&qp)
extern "C" __global__ void wgs_query(long long* o) {
  okc::Params qp;
  o[0] = sizeof(okc::Params);
  o[1] = (((sizeof(okc::Smem) + 127) / 128) * 128) + (long long)okc::WGS_NS * okc::UNIT_BYTES + (long long)okc::WGS_NX * okc::WGS_XS;
  o[2] = okc::NTL; o[3] = okc::EMAX; o[4] = okc::WGS_XROWS; o[5] = (long long)okc::WGS_FIXF; o[6] = okc::HD;
  o[7] = okc::WGS_SLOTS; o[8] = okc::WGS_FIXW; o[9] = okc::JMAX;
  long long* f = o + 16;
  f[0] = OKC_OFF(wA); f[1] = OKC_OFF(sA); f[2] = OKC_OFF(gsA); f[3] = OKC_OFF(wB); f[4] = OKC_OFF(sB); f[5] = OKC_OFF(gsB);
  f[6] = OKC_OFF(lut); f[7] = OKC_OFF(normw); f[8] = OKC_OFF(wAf); f[9] = OKC_OFF(wBf); f[10] = OKC_OFF(wAu); f[11] = OKC_OFF(wBu);
  f[12] = OKC_OFF(wAn); f[13] = OKC_OFF(wBn); f[14] = OKC_OFF(wAs); f[15] = OKC_OFF(wBs); f[16] = OKC_OFF(xA); f[17] = OKC_OFF(xB);
  f[18] = OKC_OFF(xready); f[19] = OKC_OFF(doneAs); f[20] = OKC_OFF(zero); f[21] = OKC_OFF(x); f[22] = OKC_OFF(topk_ids);
  f[23] = OKC_OFF(topk_w); f[24] = OKC_OFF(M); f[25] = OKC_OFF(lo); f[26] = OKC_OFF(nloc); f[27] = OKC_OFF(ctr);
  f[28] = OKC_OFF(doneA); f[29] = OKC_OFF(inter); f[30] = OKC_OFF(ybuf); f[31] = OKC_OFF(ss); f[32] = OKC_OFF(ss1);
  f[33] = OKC_OFF(out); f[34] = OKC_OFF(dbg);
}
template __global__ void okc::moe_fused<true>(okc::Params);
template __global__ void okc::moe_fused<false>(okc::Params);
'''
_cu_add("wgs6", _WG6_SRC, ["okc::moe_fused<true>", "wgs_query"],
        ["-std=c++20", "--expt-relaxed-constexpr", "-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__",
         "-D__CUDA_NO_BFLOAT16_CONVERSIONS__", "-D__CUDA_NO_HALF2_OPERATORS__", "-DOKC_SC6=1", "-DOKC_CDRY",
         "-DOKC_FINX=0", "-DWGS_RAB=1", "-DIMB_BPF=0", "-DWGS_TREL=1"])



_MX_SRC = r'''// mx.cu -- booth-algo OKC worker moe-rw (2026-11-02): routed-experts kernel for the small-batch board shapes.
//
// Structure (ours): one persistent CTA per SM; 16 compute warps (K slice 256 each, mma.sync m16n8k16, the job's token
// rows in registers), a producer warp (routing, schedule, weight TMA ring with early release, staging of the next
// job's token rows), two helper warps (cross-warp reduction, epilogues), a credit warp (per-job doneA publication).
// Two-wave unit order A(W1) | A(W2) | B(W1) | B(W2), every bracket split over all CTAs: phase B of a job never waits
// for its phase A. Grid barrier, then the top-k weighted sum of the normalized expert outputs.
//
// Reused with credit (teammate code): George Wu's (team GeorgeWu1204) s4 dequant precode, SC6 6-bit scale fields,
// 16-row x 4096-K unit packing and mma fragment layout (moe_bs1.cu / moe_mid.cu, ported from vjeux/okc-2026,
// Apache-2.0); this kernel reads the board file's own moe_bs1 SC6 weight copies (wAu / wBu, folded global scales).
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef unsigned short bf16_t;

#ifndef MX_STGA
#define MX_STGA 1  // 1: the stager warp (all lanes) copies the token rows with cp.async (LSU path, not queued behind
                   // the weight-unit bulk copies in the TMA engine); completion through cp.async.mbarrier.arrive
#endif
#ifndef MX_EPT
#define MX_EPT 1  // 1: trimmed helper epilogues (see helper())
#endif
#ifndef MX_ERA
#define MX_ERA 0  // k > 0: the compute warps' slot-release arrive is forced above chunk k-1's dequant (see segment())
#endif
#ifndef MX_DBG
#define MX_DBG 0
#endif
#ifndef MX_DIAG
#define MX_DIAG 0
#endif
#ifndef MX_DBGB
#define MX_DBGB 0
#endif
#ifndef MX_T2
#define MX_T2 1   // 1: jobs of up to 16 tokens (two n-tiles, both token tiles in registers; needs MX_SMR)
#endif
#ifndef MX_NRB
#define MX_NRB (MX_T2 ? 2 : 4)
#endif
#ifndef MX_SLEEP
#define MX_SLEEP 32
#endif
#ifndef MX_NPRE
#define MX_NPRE 1  // weight units issued inside plan, right after the first job's rows
#endif
#ifndef MX_SMR
#define MX_SMR 1   // 1: setmaxnreg: compute warpgroups MX_RC registers, warpgroup 4 MX_RE
#endif
#ifndef MX_RC
#define MX_RC 104
#endif
#ifndef MX_RE
#define MX_RE 64
#endif
#ifndef MX_END2
#define MX_END2 0  // 1: the two helper warps and the credit warp arrive at the grid barrier themselves (3 per CTA, no CTA bar 2)
#endif
#ifndef MX_TWS
#define MX_TWS 3  // top-k weights into shared memory (3: by the compute warps before bar.sync 1); the final pass reads them there
#endif
#ifndef MX_REL
#define MX_REL 1  // release atomics (no full fence) for the grid barrier arrival and the doneA credits
#endif
#ifndef MX_RED2
#define MX_RED2 1
#endif
#ifndef MX_NS
#define MX_NS 3
#endif
#ifndef MX_STGR
#define MX_STGR 8  // staged rows (< 8: timing only, wrong results)
#endif
#ifndef MX_STGB
#define MX_STGB 0
#endif
#ifndef MX_STG2
#define MX_STG2 1  // the credit warp stages the token rows (the producer only queues the job switches)
#endif
#ifndef MX_DIRECT0
#define MX_DIRECT0 0  // 1: no staging; the compute warps load token tile 0 from global memory too (needs MX_STG2)
#endif
#ifndef MX_PTR
#define MX_PTR 0  // 1: claims column-major over the pool (cmp4 +1.0 / +1.3 us, dropped)
#endif
#ifndef MX_DN
#define MX_DN 0  // jobs with at most this many token rows: no staging, the compute warps load the rows from L2
#endif
#ifndef MX_SLA
#define MX_SLA 1  // the stager walks the static unit list itself (stages each segment as early as the buffer allows)
#endif
#ifndef MX_EF
#define MX_EF 1  // weight-unit copies with the L2 evict_first cache hint
#endif
#ifndef MX_FAKEPRE
#define MX_FAKEPRE 0  // timing only (wrong results): the first NPRE weight copies go out at entry, before the plan
#endif
#ifndef MX_EXL
#define MX_EXL 0  // (cmp4 +0.30 / +0.10: off) the first job's x rows are loaded before the wait for the first weight unit (their latency overlaps it)
#endif
#ifndef MX_T1E
#define MX_T1E 0  // (cmp4 +0.28 / +0.45: off) phase-A two-tile segments request token tile 1 (x rows) before the staging wait
#endif
#ifndef MX_PDLY
#define MX_PDLY 0  // timing test: ns the producer waits after the plan before issuing its first units
#endif
#ifndef MX_TLATE
#define MX_TLATE 0  // 1: plan part 1 issues its first weight units after the first job's token rows (just before the release)
#endif
#ifndef MX_HNOP
#define MX_HNOP 0  // timing only (wrong results): 1 = helpers free each reduction buffer at once (no reduction, no
                   // epilogue); 2 = reduction kept, epilogue skipped
#endif
#ifndef MX_HPF
#define MX_HPF 1  // the helpers request the epilogue's scale / norm-weight values before the reduction (latency hidden)
#endif
#ifndef MX_SSACC
#define MX_SSACC 1  // the helpers accumulate each route's sum of squares in registers within a job; atomics at job switches
#endif
#ifndef MX_J2F
#define MX_J2F 1  // two-tile jobs first in the job table
#endif
#ifndef MX_POOL
#define MX_POOL 3  // dynamic tail: about this many of the last phase-B units per CTA are claimed at run time
#endif

#ifndef MX_SSP
#define MX_SSP 32  // sum-of-squares entries per route (32: one 128-B line per route, so the end-of-run atomics of
                  // different routes do not queue on one line)
#endif
#ifndef MX_SSK
#define MX_SSK 1  // copies of each route's sum (CTA parity picks the copy; the final pass adds them); <= MX_SSP
#endif
#define SSIDX(r) ((r) * MX_SSP + (MX_SSK > 1 ? (int)(blockIdx.x & (MX_SSK - 1)) : 0))

namespace mx {
constexpr int HD = 4096, ID = 4096;
constexpr int NW = 16, NT = NW * 32;
constexpr int WP = NW, WH0 = NW + 1, WC = NW + 3;
constexpr int NTL = (NW + 4) * 32;
constexpr int NS = MX_NS;
constexpr int NRB = MX_NRB;
constexpr int NCH = 4;
constexpr int RB_A = 512, RB_B = 256;
constexpr int UNIT_CODES = 32768, UNIT_BYTES = 35840;
constexpr int MMAX = 32, EMAX = MMAX * 8;
constexpr int JMAX = 64;
constexpr int UMAX = 512;
// the 24 orders of the four chunk indices, 4 bits per position (position i in bits 4i..4i+1)
constexpr uint32_t LOTC_PERM[24] = {
    0x3210u, 0x2310u, 0x3120u, 0x1320u, 0x2130u, 0x1230u, 0x3201u, 0x2301u, 0x3021u, 0x0321u, 0x2031u, 0x0231u,
    0x3102u, 0x1302u, 0x3012u, 0x0312u, 0x1032u, 0x0132u, 0x2103u, 0x1203u, 0x2013u, 0x0213u, 0x1023u, 0x0123u};
constexpr int TPJ = MX_T2 ? 16 : 8;  // tokens per job
constexpr int RW = MX_T2 ? 8 : 4;    // partial floats per lane per unit
constexpr int SROW = HD * 2 + 16;   // staging row pitch in bytes (16-B pad: conflict-free LDS.128)
constexpr int STG_BYTES = (MX_STGR > 0 ? MX_STGR : 1) * SROW;  // staging: one token tile (8 rows)
constexpr float TWO62 = 4.611686018427388e18f;

struct Params {
  const unsigned char* wAu; const unsigned char* wBu;
  const float* gsA; const float* gsB;
  const bf16_t* normw;
  const bf16_t* x; const int* ids; const float* tw;
  int* ctr;        // [8]: 3 generation, 4 / 5 grid-barrier counters
  int* doneA;      // [JMAX]
  int* pool;       // [2] dynamic-tail claim counters (by launch parity)
  bf16_t* inter;   // [EMAX][ID]
  float* ybuf;     // [EMAX][HD]
  float* ss0; float* ss1;  // [EMAX] each (by launch parity)
  bf16_t* out;
  unsigned long long* dbg;
  int M, lo, nloc, zero;
};

struct Smem {
  uint64_t full[NS], empty[NS];
  uint64_t sfull, sfree;
  uint64_t tready;     // plan part 2 (brackets 1..3, unit list, route tables) is in shared memory
  uint32_t sq[8];      // job switches queued by the producer for the stager (P << 10 | job, UEND at the end)
  int sqn;
  uint64_t rfull[NRB], rfree[NRB];
#if MX_RED2
  alignas(16) float red[NRB][RW / 4][NW][32][4];  // one plane per token tile: 16-B lane stride
#else
  alignas(16) float red[NRB][NW][32][RW];
#endif
  int gen, nU, nJ, npre, pre0, jw, p3, np;  // p3: first pool unit (bracket 3), np: pool units
  float* ssp;
  int bb0[4], bl[4];   // per bracket: this CTA's first unit (bracket-local) and unit count
  int cnt[32], off[33], run[32];
  int jE[JMAX], jS[JMAX], jN[JMAX];
  int jdone[JMAX];     // helpers' completed phase-A epilogues per job (this CTA)
  uint32_t ul[UMAX];   // this CTA's unit list: P << 31 | job << 16 | rb
  short ent[EMAX];     // route -> flat index t * 8 + s
  short pos[EMAX];     // flat index -> route (or -1)
  int ftok[TPJ];       // the first job's token rows (-1: none), loaded directly by the compute warps
  int pcl[32];         // plan part 1 -> part 2: per job lane, exclusive cost prefix
  int CT, pcw, cw, u0, u1;
  signed char evs[EMAX];  // route -> local expert (or -1)
#if MX_TWS
  float twv[EMAX];     // top-k weights by flat index t * 8 + s
#endif
};

extern __shared__ __align__(128) unsigned char smem_raw[];

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) { return (uint32_t)__cvta_generic_to_shared(ptr); }
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
#if MX_DBG == 8  // per-unit timeline of compute warps 0..3 (one per SMSP): [cta][warp][q][start, partials handed over]
#define TL8(q, k) do { if (p.dbg && lane == 0 && warp < 4 && (q) < 128) \
    p.dbg[132 * 32 + ((blockIdx.x * 4 + warp) * 128 + (q)) * 2 + (k)] = gtimer(); } while (0)
#define TLS8(sw, k) do { if (p.dbg && lane == 0 && warp < 4 && (sw) >= 0 && (sw) < 16) \
    p.dbg[132 * 32 + 132 * 4 * 256 + 132 * 128 + ((blockIdx.x * 4 + warp) * 16 + (sw)) * 4 + (k)] = gtimer(); } while (0)
#else
#define TL8(q, k) do { } while (0)
#define TLS8(sw, k) do { } while (0)
#endif
#if MX_DBG
#define DBG(k) do { if (p.dbg) p.dbg[blockIdx.x * 32 + (k)] = gtimer(); } while (0)
#else
#define DBG(k) do { } while (0)
#endif

__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ uint32_t mbar_arrive_st(uint64_t* bar) {  // arrive, returning the low state word
  unsigned long long st;
  asm volatile("mbarrier.arrive.shared::cta.b64 %0, [%1];\n" : "=l"(st) : "r"(smem_u32(bar)) : "memory");
  return (uint32_t)st;
}
__device__ __forceinline__ void mbar_expect(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void bulk_g2s_ef(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
#if MX_EF
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(0x12F0000000000000ull) : "memory");
#else
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
#endif
}
__device__ __forceinline__ void cpa16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cpa_mbar_arrive(uint64_t* bar) {  // pending count +1 now, arrive when this thread's copies land
  asm volatile("cp.async.mbarrier.arrive.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ int ld_acquire_gpu(const int* a) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ int atom_add_release_gpu(int* a, int v) {
  int old;
  asm volatile("atom.add.release.gpu.global.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(a), "r"(v) : "memory");
  return old;
}
__device__ __forceinline__ void red_add_release_gpu(int* a, int v) {
  asm volatile("red.add.release.gpu.global.s32 [%0], %1;\n" ::"l"(a), "r"(v) : "memory");
}
__device__ __forceinline__ void st_release_cta_s(int* a, int v) {
  asm volatile("st.release.cta.shared.b32 [%0], %1;\n" ::"r"(smem_u32(a)), "r"(v) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint64_t* bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
  return ok != 0;
}
__device__ __forceinline__ int ld_acquire_cta_s(const int* a) {
  int v;
  asm volatile("ld.acquire.cta.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(a)) : "memory");
  return v;
}
__device__ __forceinline__ float ss_route(const float* ss, int q) {  // a route's sum of squares (all its copies)
  float v = __ldcg(ss + q * MX_SSP);
#pragma unroll
  for (int k = 1; k < MX_SSK; ++k) v += __ldcg(ss + q * MX_SSP + k);
  return v;
}
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ bf16_t f2bf(float f) { bf16_t r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
__device__ __forceinline__ float bf2f(bf16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint32_t f2bf2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// George Wu's s4 precode (moe_bs1.cu -DOKC_S4=1): one 32-bit word -> 4 bf16x2 A-fragment registers (e2m1 * 2^-126)
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  uint32_t q2, q6;
  asm("shf.r.wrap.b32 %0, %1, %1, 2;" : "=r"(q2) : "r"(q));
  asm("shf.r.wrap.b32 %0, %1, %1, 6;" : "=r"(q6) : "r"(q));
  r0 = q2 & M;
  r1 = q6 & M;
  r2 = (q << 4) & M;
  r3 = (q ^ (q << 8)) & M;
}
// George Wu's SC6 scale pair (moe_bs1.cu -DOKC_SC6=1): chunk c's (row g, row g+8) bf16 scale pair from W / H
#define SC6M 0x03F003F0u
__device__ __forceinline__ uint32_t sc6_pair(uint32_t W, uint32_t H, int c, uint32_t C) {
  if (c == 0) return ((W << 4) & SC6M) | C;
  if (c == 1) return ((W >> 2) & SC6M) | C;
  if (c == 2) return (__byte_perm(W, H, 0x5341u) & SC6M) | C;
  return ((__byte_perm(H, 0u, 0x0100u) << 2) & SC6M) | C;
}
__device__ __forceinline__ uint32_t bf2_lo(uint32_t s) {
  uint32_t r;
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {l, l};\n}" : "=r"(r) : "r"(s));
  return r;
}
__device__ __forceinline__ uint32_t bf2_hi(uint32_t s) {
  uint32_t r;
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {h, h};\n}" : "=r"(r) : "r"(s));
  return r;
}

// unit q of this CTA -> bracket k (0 A(W1), 1 A(W2), 2 B(W1), 3 B(W2)), job j, row block rb
__device__ __forceinline__ int unit_at(const Smem& S, int q, int& j, int& rb) {
  int k = 0;
  if (q >= S.bl[0]) { q -= S.bl[0]; k = 1; if (q >= S.bl[1]) { q -= S.bl[1]; k = 2; if (q >= S.bl[2]) { q -= S.bl[2]; k = 3; } } }
  const int u = S.bb0[k] + q, sh = k < 2 ? 9 : 8;
  j = ((k & 1) ? S.jw : 0) + (u >> sh);
  rb = u & ((1 << sh) - 1);
  return k;
}

__device__ __forceinline__ int divg(int a, int G, float rG) {  // floor(a / G) for 0 <= a < 2^24, exact
  int q = __float2int_rz((float)a * rG);
  if (q * G > a) --q;
  else if ((q + 1) * G <= a) ++q;
  return q;
}

// cost-weighted range of this CTA in one bracket (all lanes): jobs [ja, jb) (<= 32), 1 << sh units per job, the bracket's
// static part ends at flat unit ncap; a unit of a two-tile job costs MX_C2, one-tile 16. Returns flat units [f0, f1).
#ifndef MX_C2
#define MX_C2 22
#endif
__device__ __forceinline__ int divgd(unsigned a, int G, double rGd) {  // floor(a / G), exact for a < 2^31
  int q = (int)((double)a * rGd);
  if ((long long)q * G > (long long)a) --q;
  else if ((long long)(q + 1) * G <= (long long)a) ++q;
  return q;
}
// one bracket's boundary lookup (all lanes; lane l = job l, nJ <= 32): jobs [ja, jb), 1 << sh units per job, static part
// ends at flat unit ncap; js = job start in the bracket's cost space, u = job units, cu = unit cost. Cost b -> flat unit
// f (rounded up) and its cost cf.
__device__ __forceinline__ void blookup(int lane, int ja, int jb, int sh, int js, int u, int cu, int b, int& f, int& cf) {
  const bool in = lane >= ja && lane < jb;
  const int idx = ja + __popc(__ballot_sync(0xffffffffu, in && js + u * cu <= b));
  const int i = idx & 31;
  const int ji = __shfl_sync(0xffffffffu, js, i), ui = __shfl_sync(0xffffffffu, u, i), ci = __shfl_sync(0xffffffffu, cu, i);
  if (idx >= jb) {  // past the last job: the bracket's end
    const int jl = jb - 1 < 0 ? 0 : (jb - 1) & 31;
    const int jlj = __shfl_sync(0xffffffffu, js, jl), ul = __shfl_sync(0xffffffffu, u, jl), cl = __shfl_sync(0xffffffffu, cu, jl);
    f = jb > ja ? ((jb - 1 - ja) << sh) + ul : 0;
    cf = jb > ja ? jlj + ul * cl : 0;
  } else {
    const int x = max(0, b - ji);
    const int k = min(ui, ci == 16 ? (x + 15) >> 4 : (x + MX_C2 - 1) / MX_C2);
    f = ((idx - ja) << sh) + k;
    cf = ji + k * ci;
  }
}

// ---------------------------------------------------------------- routing + schedule (producer warp, all lanes)
// Every CTA computes the same plan: counts -> jobs -> bracket ranges -> the first job's token rows and the first
// weight units (issued at once) -> release of the other warps -> stable route tables.
__device__ void plan1(const Params& p, Smem& S, unsigned char* ring) {
  const int lane = threadIdx.x & 31;
  const int E = p.M * 8;
#ifndef MX_LOT
#define MX_LOT 5
#endif
#ifndef MX_FPD
#define MX_FPD 0  // timing only: 1 = final pass without loads, 2 = ybuf loads only
#endif
#ifndef MX_FPW
#define MX_FPW 0  // 1: the compute warps prefetch the final pass's lines (and translations) before the grid barrier
#endif
#ifndef MX_FPL
#define MX_FPL 3  // 1: the final pass issues every route's ss / ybuf loads before using any (one L2 round trip per item)
#endif
#ifndef MX_SSLEEP
#define MX_SSLEEP MX_SLEEP  // the stager / credit warp's idle sleep (ns) between event-loop passes
#endif
#ifndef MX_ACC2
#define MX_ACC2 1  // 1: one-tile units accumulate in two MMA chains instead of four (4 FADDs per unit instead of 12)
#endif
#ifndef MX_LOTC
#define MX_LOTC 3  // 1..23: read the four slot chunks in permutation MX_LOTC (a ptxas-schedule lever, no numeric change)
#endif
#if MX_LOT
  if (p.zero == 7000 + MX_LOT) {  // never true (p.zero is 0): code-layout anchor; this ptxas 13.0 schedule measured best
#pragma unroll
    for (int k = 0; k < MX_LOT; ++k) S.jdone[k] = k * 3 + lane;
  }
#endif
  int ev[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int i = lane + 32 * k;
    const int v = i < E ? __ldg(p.ids + i) - p.lo : -1;
    ev[k] = (v >= 0 && v < p.nloc) ? v : -1;
  }
  S.cnt[lane] = 0;
  if (lane == 0) {
    for (int k = 0; k < NS; ++k) { mbar_init(S.full + k, 1); mbar_init(S.empty + k, NW); }
    mbar_init(&S.sfull, 1); mbar_init(&S.sfree, NW); mbar_init(&S.tready, 1);
    S.sqn = 0;
    for (int k = 0; k < NRB; ++k) { mbar_init(S.rfull + k, NW); mbar_init(S.rfree + k, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#if MX_FAKEPRE
    for (int i = 0; i < MX_NPRE; ++i) {
      mbar_expect(S.full + i, UNIT_BYTES);
      bulk_g2s_ef(ring + i * UNIT_BYTES, p.wAu + (size_t)((blockIdx.x * MX_NPRE + i) % 512) * UNIT_BYTES, UNIT_BYTES, S.full + i);
    }
#endif
  }
  const int gen1 = lane == 1 ? *reinterpret_cast<volatile const int*>(p.ctr + 3) : 0;
  __syncwarp();
#if MX_DBG
  if (lane == 0 && p.dbg) { asm volatile("" ::"r"(ev[0]), "r"(ev[7])); p.dbg[blockIdx.x * 32 + 21] = gtimer(); }
#endif
  // counts (shared-memory atomics), job table
#pragma unroll
  for (int k = 0; k < 8; ++k) if (ev[k] >= 0) {
    const int rk = atomicAdd(&S.cnt[ev[k]], 1);
    if (MX_DIAG == 9 && rk >= TPJ) ev[k] = -1;  // timing bound only (wrong results): an expert's tokens past 16 dropped
  }
  {  // the launch generation, consumed before the weight burst (a load issued behind the burst waits ~2 us)
    const int gen = __shfl_sync(0xffffffffu, gen1, 1);
    if (lane == 0) { S.gen = gen; S.ssp = (gen & 1) ? p.ss1 : p.ss0; }
  }
  __syncwarp();
  const int c = (lane < p.nloc) ? (MX_DIAG == 9 ? min(S.cnt[lane], TPJ) : S.cnt[lane]) : 0;
  const int nj = (c + TPJ - 1) / TPJ;
#if MX_T2 && MX_J2F
  // two-tile jobs (9..16 tokens) first, one-tile jobs after: the expensive units run early and the dynamic pool at the
  // end of bracket 3 holds one-tile units
  const int n2 = c > 0 ? (nj - 1) + ((c - TPJ * (nj - 1)) > 8 ? 1 : 0) : 0, n1 = nj - n2;
  int incl = c, i2 = n2, i1 = n1;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, d), w2 = __shfl_up_sync(0xffffffffu, i2, d);
    const int w1 = __shfl_up_sync(0xffffffffu, i1, d);
    if (lane >= d) { incl += v; i2 += w2; i1 += w1; }
  }
  const int offl = incl - c, N2t = __shfl_sync(0xffffffffu, i2, 31);
  const int b2 = i2 - n2, b1 = N2t + i1 - n1;
  const int nJ = N2t + __shfl_sync(0xffffffffu, i1, 31);
  S.off[lane] = offl;
  for (int q = 0; q < nj; ++q) {
    const int jq = q < n2 ? b2 + q : b1 + (q - n2);
    S.jE[jq] = lane; S.jS[jq] = offl + q * TPJ; S.jN[jq] = min(TPJ, c - q * TPJ);
  }
#else
  int incl = c, jinc = nj;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, d), w = __shfl_up_sync(0xffffffffu, jinc, d);
    if (lane >= d) { incl += v; jinc += w; }
  }
  const int offl = incl - c, jb = jinc - nj;
  const int nJ = __shfl_sync(0xffffffffu, jinc, 31);
  S.off[lane] = offl;
  for (int q = 0; q < nj; ++q) { S.jE[jb + q] = lane; S.jS[jb + q] = offl + q * TPJ; S.jN[jb + q] = min(TPJ, c - q * TPJ); }
#endif
  __syncwarp();
  // brackets 0 A(W1), 1 A(W2), 2 B(W1), 3 B(W2); W1 = jobs [0, jw). Bracket 0 first: this CTA's first weight units and
  // the first job's rows go out, and the other warps start, before brackets 1..3 are computed.
  const int G = gridDim.x, cta = blockIdx.x;
  const float rG = __frcp_rn((float)G);  // divg is exact below 2^28 with this reciprocal (host-checked, G 66..144)
#if MX_T2
  // cost-weighted ranges (two-tile units cost MX_C2, one-tile 16; one lane per job) only when a two-tile job exists
  const bool cw = nJ <= 32 && __any_sync(0xffffffffu, c > 8);
#else
  const bool cw = false;
#endif
  const int cl = (cw && lane < nJ) ? (S.jN[lane] > 8 ? MX_C2 : 16) : (lane < nJ ? 16 : 0);
  int pc = cl;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) { const int t2 = __shfl_up_sync(0xffffffffu, pc, d); if (lane >= d) pc += t2; }
  const int CT = __shfl_sync(0xffffffffu, pc, 31);
  pc -= cl;  // exclusive
  int jw = cw ? max(1, __popc(__ballot_sync(0xffffffffu, lane < nJ && 2 * pc < CT))) : (nJ + 1) >> 1;
  if (nJ == 0) jw = 0;
  const int pcw = !cw ? 16 * jw : (jw >= 32 ? CT : __shfl_sync(0xffffffffu, pc, jw & 31));
  const int cu = cl > 0 ? cl : 16;
  const int T0 = pcw << 9;
  int b00, b01, cf00, cf01;
  if (cw) {
#pragma unroll 1
    for (int s2 = 0; s2 < 2; ++s2) {  // rolled: less code on the cold path before the first weight units
      int f, cf;
      blookup(lane, 0, jw, 9, pc << 9, 512, cu, divg((cta + s2) * T0, G, rG), f, cf);
      if (s2) { b01 = f; cf01 = cf; } else { b00 = f; cf00 = cf; }
    }
  } else {
    const int N0 = jw << 9;
    b00 = divg(cta * N0, G, rG); b01 = divg((cta + 1) * N0, G, rG);
    cf00 = b00 << 4; cf01 = b01 << 4;
  }
  const int n0 = b01 - b00;
  // plan part 2's inputs (the credit warp computes brackets 1..3, the unit list and the route tables)
#pragma unroll
  for (int k = 0; k < 8; ++k) if (32 * k < E) S.evs[lane + 32 * k] = (signed char)ev[k];
  S.pcl[lane] = pc;
  if (lane < JMAX / 2) { S.jdone[lane] = 0; S.jdone[lane + 32] = 0; }
  if (lane == 0) {
    S.bb0[0] = b00; S.bl[0] = n0; S.jw = jw; S.nJ = nJ;
    S.CT = CT; S.pcw = pcw; S.cw = cw ? 1 : 0; S.u0 = cf00; S.u1 = cf01;
  }
#if !MX_TLATE
  int npre = 0;
  if (lane == 0) {
    npre = min(MX_NPRE, n0);
    for (int i = 0; i < npre; ++i) {
      const int u = b00 + i, j = u >> 9, rb = u & 511;
      S.ul[i] = ((uint32_t)j << 16) | (uint32_t)rb;
#if !MX_FAKEPRE
      mbar_expect(S.full + i, UNIT_BYTES);
      bulk_g2s_ef(ring + i * UNIT_BYTES, p.wAu + ((size_t)S.jE[j] * RB_A + rb) * UNIT_BYTES, UNIT_BYTES, S.full + i);
#endif
    }
    S.npre = npre;
    S.pre0 = n0 > 0;
    DBG(7);
  }
#endif
  if (n0 > 0) {  // the first job's token rows (ranks [r0, r0 + n) of its expert, one ballot per chunk): S.ftok
    const int j = b00 >> 9;
    const int ef = S.jE[j], n = S.jN[j];
    int r = S.jS[j] - S.off[ef];
    unsigned m[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) m[k] = __ballot_sync(0xffffffffu, ev[k] == ef);
    if (lane == 0) {
      int rr = 0;
      for (int k = 0; k < 8 && rr < n; ++k) {
        unsigned mk = m[k];
        while (mk && rr < n) {
          const int li = __ffs(mk) - 1;
          mk &= mk - 1;
          if (r > 0) { --r; continue; }
          S.ftok[rr++] = (32 * k + li) >> 3;
        }
      }
      for (; rr < TPJ; ++rr) S.ftok[rr] = -1;
    }
  }
#if MX_TLATE
  int npre = 0;
  if (lane == 0) {
    npre = min(MX_NPRE, n0);
    for (int i = 0; i < npre; ++i) {
      const int u = b00 + i, j = u >> 9, rb = u & 511;
      S.ul[i] = ((uint32_t)j << 16) | (uint32_t)rb;
#if !MX_FAKEPRE
      mbar_expect(S.full + i, UNIT_BYTES);
      bulk_g2s_ef(ring + i * UNIT_BYTES, p.wAu + ((size_t)S.jE[j] * RB_A + rb) * UNIT_BYTES, UNIT_BYTES, S.full + i);
#endif
    }
    S.npre = npre;
    S.pre0 = n0 > 0;
    DBG(7);
  }
#endif
  __syncwarp();
#if MX_DBG
  if (lane == 0 && p.dbg) p.dbg[blockIdx.x * 32 + 22] = gtimer();
#endif
  asm volatile("bar.arrive 1, %0;\n" ::"n"(NTL) : "memory");  // the other warps may start
}

// ---------------------------------------------------------------- plan part 2 (credit warp, all lanes)
__device__ void plan2(const Params& p, Smem& S) {
  const int lane = threadIdx.x & 31;
  const int E = p.M * 8;
  const int G = gridDim.x, cta = blockIdx.x;
  const float rG = __frcp_rn((float)G);
  const int jw = S.jw, nJ = S.nJ, CT = S.CT, pcw = S.pcw, pc = S.pcl[lane];
  const bool cw = S.cw != 0;
  const int cl = (cw && lane < nJ) ? (S.jN[lane] > 8 ? MX_C2 : 16) : (lane < nJ ? 16 : 0);
  const int cu = cl > 0 ? cl : 16;
  const int T0 = pcw << 9;
  const int b00 = S.bb0[0], b01 = S.bb0[0] + S.bl[0], cf00 = S.u0, cf01 = S.u1;
  const int offl = S.off[lane];
  // brackets 1..3; bracket 3 absorbs the unit rounding of brackets 0..2 (its boundary is the CTA's cumulative target
  // c T / G minus what brackets 0..2 gave the CTAs before it); its last NP units form the dynamic pool
  const int N3a = (nJ - jw) << 8;
  const int NP = min(MX_POOL * G, (N3a * 3) >> 2);
  const int N3 = N3a - NP;
  const int T1 = (CT - pcw) << 9, T2 = pcw << 8;
  const int u3 = (lane >= jw && lane < nJ) ? min(256, max(0, N3 - ((lane - jw) << 8))) : 0;
  int T3 = u3 * cu;
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) T3 += __shfl_xor_sync(0xffffffffu, T3, d);
  const unsigned TT = (unsigned)(T0 + T1 + T2 + T3);
  int fb0[4], fb1[4], used0 = cf00, used1 = cf01;
  fb0[0] = b00; fb1[0] = b01;
  if (cw) {
    // brackets 1 and 2 (lookups 0..3: bracket 1 + (i >> 1), CTA boundary cta + (i & 1)), then bracket 3 (lookups 4, 5:
    // cumulative target minus what brackets 0..2 gave); one rolled loop, one inlined lookup
    const bool absorb = T3 > 6 * 16 * G;
    int f10 = 0, f11 = 0, f20 = 0, f21 = 0, f30 = 0, f31 = 0;
#pragma unroll 1
    for (int i = 0; i < 6; ++i) {
      const int k = 1 + (i >> 1), c1 = cta + (i & 1);
      int ja, jbk, sh, js, uu, b;
      if (k < 3) {
        const int Tk = k == 1 ? T1 : T2;
        sh = k == 1 ? 9 : 8; ja = k == 1 ? jw : 0; jbk = k == 1 ? nJ : jw;
        js = (pc - (k == 1 ? pcw : 0)) << sh; uu = 1 << sh;
        b = divg(c1 * Tk, G, rG);
      } else {
        sh = 8; ja = jw; jbk = nJ; js = (pc - pcw) << 8; uu = u3;
        b = absorb ? divg(c1 * (int)TT, G, rG) - ((i & 1) ? used1 : used0) : divg(c1 * T3, G, rG);
        if (!(i & 1) && cta == 0) b = 0;
        if ((i & 1) && cta + 1 == G) b = T3;
      }
      int f, cf;
      blookup(lane, ja, jbk, sh, js, uu, cu, b, f, cf);
      if (k == 3) f = min(f, N3);
      else if (i & 1) used1 += cf;
      else used0 += cf;
      if (i == 0) f10 = f; else if (i == 1) f11 = f; else if (i == 2) f20 = f; else if (i == 3) f21 = f;
      else if (i == 4) f30 = f; else f31 = f;
    }
    fb0[1] = f10; fb1[1] = f11; fb0[2] = f20; fb1[2] = f21; fb0[3] = f30; fb1[3] = f31;
  } else {  // unit counts (any number of jobs)
    const int N1 = (nJ - jw) << 9, N2 = jw << 8, N = (jw << 9) + N1 + N2 + N3;
    fb0[1] = divg(cta * N1, G, rG); fb1[1] = divg((cta + 1) * N1, G, rG);
    fb0[2] = divg(cta * N2, G, rG); fb1[2] = divg((cta + 1) * N2, G, rG);
    if (N3 > 6 * G) {
      fb0[3] = divg(cta * N, G, rG) - fb0[0] - fb0[1] - fb0[2];
      fb1[3] = divg((cta + 1) * N, G, rG) - fb1[0] - fb1[1] - fb1[2];
    } else {
      fb0[3] = divg(cta * N3, G, rG); fb1[3] = divg((cta + 1) * N3, G, rG);
    }
  }
  if (lane >= 1 && lane < 4) {
    const int x0 = lane == 1 ? fb0[1] : lane == 2 ? fb0[2] : fb0[3];
    const int x1 = lane == 1 ? fb1[1] : lane == 2 ? fb1[2] : fb1[3];
    S.bb0[lane] = x0; S.bl[lane] = max(0, x1 - x0);
  }
  const int nU = fb1[0] - fb0[0] + max(0, fb1[1] - fb0[1]) + max(0, fb1[2] - fb0[2]) + max(0, fb1[3] - fb0[3]);
  if (lane == 0) { S.p3 = N3; S.np = NP; S.nU = nU; }
  __syncwarp();
#pragma unroll 1
  for (int q = fb1[0] - fb0[0] + lane; q < nU; q += 32) {  // the unit list past bracket 0 (the producer writes bracket 0)
    int j, rb;
    const int k = unit_at(S, q, j, rb);
    S.ul[q] = ((uint32_t)(k >= 2) << 31) | ((uint32_t)j << 16) | (uint32_t)rb;
  }
#if MX_DBGB
  __syncwarp();
  if (lane < 4 && p.dbg) { p.dbg[blockIdx.x * 32 + lane] = S.bb0[lane]; p.dbg[blockIdx.x * 32 + 4 + lane] = S.bl[lane]; }
  if (lane == 0 && p.dbg) { p.dbg[blockIdx.x * 32 + 8] = jw; p.dbg[blockIdx.x * 32 + 9] = nJ; p.dbg[blockIdx.x * 32 + 10] = N3; p.dbg[blockIdx.x * 32 + 11] = NP; }
#endif
  // stable route tables: per chunk, lanes with the same expert (bit ballots), rank = earlier chunks' count of the
  // expert (held by lane e) + lanes below in this chunk
  {
    const unsigned lt = (1u << lane) - 1u;
    int run = 0;
#pragma unroll 1
    for (int k = 0; 32 * k < E; ++k) {
      {
        const int e = S.evs[lane + 32 * k];
        const unsigned vb = __ballot_sync(0xffffffffu, e >= 0);
        unsigned ms = vb, ml = vb;
#pragma unroll
        for (int bit = 0; bit < 5; ++bit) {
          const unsigned bm = __ballot_sync(0xffffffffu, (e >> bit) & 1);
          ms &= ((e >> bit) & 1) ? bm : ~bm;
          ml &= ((lane >> bit) & 1) ? bm : ~bm;
        }
        const int before = __shfl_sync(0xffffffffu, run, e < 0 ? 0 : e);
        const int o = __shfl_sync(0xffffffffu, offl, e < 0 ? 0 : e);
        const int i = lane + 32 * k;
        if (e >= 0) { const int r = o + before + __popc(ms & lt); S.ent[r] = (short)i; S.pos[i] = (short)r; }
        else S.pos[i] = -1;
        run += __popc(ml);
      }
    }
  }
  __syncwarp();
  if (lane == 0) mbar_arrive(&S.tready);  // the producer may go past bracket 0
#if MX_DBG
  if (lane == 0 && p.dbg) p.dbg[blockIdx.x * 32 + 23] = gtimer();
#endif
}

// ---------------------------------------------------------------- producer (lane 0 of warp WP)
constexpr uint32_t UEND = 0xFFFFFFFFu;
__device__ void producer(const Params& p, Smem& S, unsigned char* ring, unsigned char* stg) {
  const int npre = S.npre, n0 = S.bl[0], b00 = S.bb0[0], jw = S.jw;
  int nU = n0, np = 0, p3 = 0;  // bracket 0 only until plan part 2 is in (rdy)
  bool rdy = false;
  int* pool = p.pool + (S.gen & 1);
  int sw = -1, ck = -1;  // sw: staged switches so far - 1
  if (S.pre0) ck = (int)(S.ul[0] >> 31) * 1024 + (int)((S.ul[0] >> 16) & 0x7FFF);
  int claim = -2;  // -2: not yet claimed
#if MX_PDLY
  { const unsigned long long t0 = gtimer(); while (gtimer() - t0 < MX_PDLY) __nanosleep(64); }  // timing test: hold the rest of the start burst
#endif
  for (int q = 0;; ++q) {
    const int sl = q % NS;
    if (!rdy && q >= n0) {
      mbar_wait(&S.tready, 0u);
      rdy = true; nU = S.nU; np = S.np; p3 = S.p3;
      if (np == 0) claim = 0;
    }
    uint32_t uq;
    if (q < nU) {
      if (q < npre || q >= n0) uq = S.ul[q];
      else {
        const int u = b00 + q;
        uq = ((uint32_t)(u >> 9) << 16) | (uint32_t)(u & 511);
        S.ul[q] = uq;
      }
      if (rdy && q == nU - NS && np > 0 && claim == -2) claim = atomicAdd(pool, 1);  // NS units before it is needed
    } else {
      if (claim == -2) claim = atomicAdd(pool, 1);
      if (claim >= np || q >= UMAX - 2) {  // no more work: end marker (the slot must be free first)
        S.ul[q] = UEND; S.ul[q + 1] = UEND;
        if (q >= NS) mbar_wait(S.empty + sl, (uint32_t)(((q / NS) - 1) & 1));
        mbar_arrive(S.full + sl);
#if MX_STG2
        S.sq[(sw + 1) & 7] = UEND;
        st_release_cta_s(&S.sqn, sw + 2);
#endif
        break;
      }
#if MX_PTR  // claim k -> pool position column-major over G columns: a CTA's successive claims (about G apart) stay in one job
      int pos;
      {
        const int G = gridDim.x, R = (np + G - 1) / G, L = np - (R - 1) * G, r = claim / G, c = claim - r * G;
        pos = c < L ? c * R + r : L * R + (c - L) * (R - 1) + r;
      }
      const int u = p3 + pos;
#else
      const int u = p3 + claim;
#endif
      uq = (1u << 31) | ((uint32_t)(jw + (u >> 8)) << 16) | (uint32_t)(u & 255);
      S.ul[q] = uq;
      claim = atomicAdd(pool, 1);  // the next claim, one unit ahead
    }
    if (q >= NS) mbar_wait(S.empty + sl, (uint32_t)(((q / NS) - 1) & 1));
    const int j = (int)((uq >> 16) & 0x7FFF), rb = (int)(uq & 0xFFFF);
    const int P = (int)(uq >> 31);
    const int key = P * 1024 + j;
    if (key != ck) {  // new job (or new phase of a job): stage its token rows
      ck = key;
      ++sw;
#if MX_STG2
      if (!MX_SLA || q >= nU) {
        S.sq[sw & 7] = (uint32_t)key;
        st_release_cta_s(&S.sqn, sw + 1);
      }
    }
    if (false) {
#endif
      if (sw >= 1) mbar_wait(&S.sfree, (uint32_t)((sw - 1) & 1));
      const int n = S.jN[j], st = S.jS[j];
      if (P) {
        while (ld_acquire_gpu(p.doneA + j) < RB_A) { if (MX_SLEEP) __nanosleep(MX_SLEEP); }
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
      }
      const int n1 = min(n, MX_STGR);
#if MX_STGR == 0  // timing only: no staging at all (the consumers' sfull wait passes at once)
      mbar_arrive(&S.sfull);
#elif MX_STGB  // timing only: the same copies, MX_STGB bytes each
      mbar_expect(&S.sfull, (uint32_t)(n1 * MX_STGB));
#else
      mbar_expect(&S.sfull, (uint32_t)(n1 * HD * 2));
#endif
      for (int r = 0; r < n1; ++r) {
        const bf16_t* src = P ? p.inter + (size_t)(st + r) * ID : p.x + (size_t)(S.ent[st + r] >> 3) * HD;
#if MX_STGB
        bulk_g2s(stg + r * SROW, src, MX_STGB, &S.sfull);
#else
        bulk_g2s(stg + r * SROW, src, HD * 2, &S.sfull);
#endif
      }
    }
    if (q < npre) continue;
#if MX_DIAG == 4  // timing only (wrong results): a sibling job (an expert's second job) re-reads one L2-resident unit
    const int rbx = (S.jS[j] - S.off[S.jE[j]] >= TPJ) ? 0 : rb;
#else
    const int rbx = rb;
#endif
    const unsigned char* src = (P ? p.wBu + ((size_t)S.jE[j] * RB_B + rbx) * UNIT_BYTES
                                  : p.wAu + ((size_t)S.jE[j] * RB_A + rbx) * UNIT_BYTES);
    mbar_expect(S.full + sl, UNIT_BYTES);
    bulk_g2s_ef(ring + sl * UNIT_BYTES, src, UNIT_BYTES, S.full + sl);
  }
  DBG(8);
}

// ---------------------------------------------------------------- compute warps
// One job segment (consecutive units of one job and phase) with NT token tiles: its rows into registers, then the
// units. Separate instantiations keep the 1-tile loop free of the 2-tile registers.
template <int NT>
__device__ __forceinline__ int segment(const Params& p, Smem& S, const unsigned char* ring, const unsigned char* stg,
                                       int q, uint32_t& uq, int& sw, bool direct) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const uint32_t sc6c = 0x60006000u + (uint32_t)p.zero;
#if MX_ERA
  const bool era_sel = p.zero == 0x5A5A;  // never true (p.zero is 0)
#endif
  const int j = (int)((uq >> 16) & 0x7FFF);
  const uint32_t key = uq >> 16;
  const int n = S.jN[j], st = S.jS[j];
  uint4 xr[NT][2 * NCH];
  if (direct) {  // the CTA's first job: rows straight from global memory (L2)
#pragma unroll
    for (int tl = 0; tl < NT; ++tl) {
      const int tk = S.ftok[8 * tl + g];
      if (tk >= 0) {
        const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)tk * HD + warp * 256 + 16 * t);
#pragma unroll
        for (int c = 0; c < NCH; ++c) { xr[tl][2 * c] = __ldg(src + c * 8); xr[tl][2 * c + 1] = __ldg(src + c * 8 + 1); }
      } else {
#pragma unroll
        for (int c = 0; c < 2 * NCH; ++c) xr[tl][c] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
#if MX_EXL
    mbar_wait(S.full, 0u);  // the first weight unit (the x loads above are in flight meanwhile)
#endif
  } else {
    ++sw;
    TLS8(sw, 0);
    bool t1done = false;
    if (MX_T1E && NT == 2 && !(uq >> 31) && q >= S.bl[0]) {  // x rows need no acquire (route tables: past bracket 0)
      if (8 + g < n) {
        const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[st + 8 + g] >> 3) * HD + warp * 256 + 16 * t);
#pragma unroll
        for (int c = 0; c < NCH; ++c) { xr[NT - 1][2 * c] = __ldcg(src + c * 8); xr[NT - 1][2 * c + 1] = __ldcg(src + c * 8 + 1); }
      } else {
#pragma unroll
        for (int c = 0; c < 2 * NCH; ++c) xr[NT - 1][c] = make_uint4(0u, 0u, 0u, 0u);
      }
      t1done = true;
    }
#if MX_DBG >= 2
    const long long cw0 = clock64();
#endif
    mbar_wait(&S.sfull, (uint32_t)(sw & 1));
    TLS8(sw, 1);
#if MX_DBG >= 2
    if (threadIdx.x == 0 && p.dbg) atomicAdd(p.dbg + blockIdx.x * 32 + 18, (unsigned long long)(clock64() - cw0));
#if MX_DBG == 5  // per staged segment (sw 0..3): sfull wait cycles (24..27) and its start time (12..15)
    if (threadIdx.x == 0 && p.dbg && sw < 4) { p.dbg[blockIdx.x * 32 + 24 + sw] = (unsigned long long)(clock64() - cw0); p.dbg[blockIdx.x * 32 + 12 + sw] = gtimer(); }
#endif
#endif
    if (g < n && (MX_DIRECT0 || n <= MX_DN)) {  // small job: rows straight from L2 (after the stager's acquire)
      const bf16_t* row = (uq >> 31) ? p.inter + (size_t)(st + g) * ID : p.x + (size_t)(S.ent[st + g] >> 3) * HD;
      const uint4* src = reinterpret_cast<const uint4*>(row + warp * 256 + 16 * t);
#pragma unroll
      for (int c = 0; c < NCH; ++c) { xr[0][2 * c] = __ldcg(src + c * 8); xr[0][2 * c + 1] = __ldcg(src + c * 8 + 1); }
    } else if (g < n && g < MX_STGR) {
      const uint4* src = reinterpret_cast<const uint4*>(stg + g * SROW + (warp * 256 + 16 * t) * 2);
#pragma unroll
      for (int c = 0; c < NCH; ++c) { xr[0][2 * c] = src[c * 8]; xr[0][2 * c + 1] = src[c * 8 + 1]; }
    } else {
#pragma unroll
      for (int c = 0; c < 2 * NCH; ++c) xr[0][c] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&S.sfree);
    TLS8(sw, 2);
    if (NT == 2 && !t1done) {  // the second token tile (rows 8..15) straight from global memory (x, or inter after the acquire)
      if (8 + g < n) {
        const bf16_t* row = (uq >> 31) ? p.inter + (size_t)(st + 8 + g) * ID : p.x + (size_t)(S.ent[st + 8 + g] >> 3) * HD;
        const uint4* src = reinterpret_cast<const uint4*>(row + warp * 256 + 16 * t);
#pragma unroll
        for (int c = 0; c < NCH; ++c) { xr[NT - 1][2 * c] = __ldcg(src + c * 8); xr[NT - 1][2 * c + 1] = __ldcg(src + c * 8 + 1); }
      } else {
#pragma unroll
        for (int c = 0; c < 2 * NCH; ++c) xr[NT - 1][c] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
  while (true) {
    const int sl = q % NS;
    const unsigned char* slot = ring + sl * UNIT_BYTES;
    TL8(q, 0);
#if MX_DBG == 8
    if (p.dbg && lane == 0 && warp == 0 && q < 128) p.dbg[132 * 32 + 132 * 4 * 256 + blockIdx.x * 128 + q] = uq;
#endif
#if MX_DBG == 7
    const long long cu0 = clock64();
#endif
    const uint32_t scw6 = *reinterpret_cast<const uint32_t*>(slot + UNIT_CODES + (warp * 32 + lane) * 4);
    const uint32_t sch6 = *reinterpret_cast<const unsigned short*>(slot + UNIT_CODES + 2048 + (warp * 32 + lane) * 2);
    uint4 wv[NCH];
#pragma unroll
#if MX_LOTC  // code-layout lever for the ptxas schedule of the compute loops: the slot chunks are read in another order
    for (int i = 0; i < NCH; ++i) {
      const int c = (int)((LOTC_PERM[MX_LOTC % 24] >> (4 * i)) & 3u);
      wv[c] = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
    }
#else
    for (int c = 0; c < NCH; ++c) wv[c] = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#endif
    __syncwarp();
#if MX_ERA  // early slot release: chunk MX_ERA - 1's weight word depends on the arrive's state through a never-taken
            // select, so ptxas cannot sink the arrive below that chunk's dequant
    {
      uint32_t tok = 0u;
      if (lane == 0) tok = mbar_arrive_st(S.empty + sl);
      wv[MX_ERA - 1].x = era_sel ? tok : wv[MX_ERA - 1].x;
    }
#else
    if (lane == 0) mbar_arrive(S.empty + sl);
#endif
    const int bb = q % NRB;
    if (NT == 1) {
      float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
      float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        const uint32_t sgp = sc6_pair(scw6, sch6, c, sc6c);
        const uint32_t sg = bf2_lo(sgp), sg8 = bf2_hi(sgp);
        const uint32_t ww[4] = {wv[c].x, wv[c].y, wv[c].z, wv[c].w};
        const uint32_t b[8] = {xr[0][2 * c].x, xr[0][2 * c].y, xr[0][2 * c].z, xr[0][2 * c].w,
                               xr[0][2 * c + 1].x, xr[0][2 * c + 1].y, xr[0][2 * c + 1].z, xr[0][2 * c + 1].w};
#pragma unroll
        for (int s4 = 0; s4 < 4; ++s4) {
          uint32_t r0, r1, r2, r3;
#if MX_DIAG == 2   // timing only: no dequant
          r0 = ww[s4]; r1 = ww[s4] ^ sg; r2 = ww[s4] ^ sg8; r3 = ww[s4] + 1u;
          mma_bf16(s4 == 0 ? acc : s4 == 1 ? acc2 : s4 == 2 ? acc3 : acc4, r0, r1, r2, r3, b[2 * s4], b[2 * s4 + 1]);
#elif MX_DIAG == 1  // timing only: no MMA
          dq4(ww[s4], r0, r1, r2, r3);
          float* ac = s4 == 0 ? acc : s4 == 1 ? acc2 : s4 == 2 ? acc3 : acc4;
          ac[0] += __uint_as_float((bmul2(r0, sg) ^ bmul2(r1, sg8) ^ bmul2(r2, sg) ^ bmul2(r3, sg8) ^ b[2 * s4] ^ b[2 * s4 + 1]) & 0x3F7FFFFFu);
#elif MX_DIAG == 3  // timing only: no dequant, no MMA
          float* ac = s4 == 0 ? acc : s4 == 1 ? acc2 : s4 == 2 ? acc3 : acc4;
          ac[0] += __uint_as_float((ww[s4] ^ sg ^ b[2 * s4]) & 0x3F7FFFFFu);
#else
          dq4(ww[s4], r0, r1, r2, r3);
          mma_bf16(MX_ACC2 ? ((s4 & 1) ? acc2 : acc) : s4 == 0 ? acc : s4 == 1 ? acc2 : s4 == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg),
                   bmul2(r3, sg8), b[2 * s4], b[2 * s4 + 1]);
#endif
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[i] += MX_ACC2 ? acc2[i] : acc2[i] + acc3[i] + acc4[i];
#if MX_DBG >= 2
      const long long cr0 = clock64();
#endif
      mbar_wait(S.rfree + bb, (uint32_t)(((q / NRB) & 1) ^ 1));
#if MX_DBG >= 2
      if (threadIdx.x == 0 && p.dbg) atomicAdd(p.dbg + blockIdx.x * 32 + 20, (unsigned long long)(clock64() - cr0));
#endif
#if MX_RED2
      *reinterpret_cast<float4*>(&S.red[bb][0][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
#else
      *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
#endif
    } else {
      float a0[4] = {0.f, 0.f, 0.f, 0.f}, c0[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        const uint32_t sgp = sc6_pair(scw6, sch6, c, sc6c);
        const uint32_t sg = bf2_lo(sgp), sg8 = bf2_hi(sgp);
        const uint32_t ww[4] = {wv[c].x, wv[c].y, wv[c].z, wv[c].w};
        const uint32_t b[8] = {xr[0][2 * c].x, xr[0][2 * c].y, xr[0][2 * c].z, xr[0][2 * c].w,
                               xr[0][2 * c + 1].x, xr[0][2 * c + 1].y, xr[0][2 * c + 1].z, xr[0][2 * c + 1].w};
        const uint32_t b2[8] = {xr[NT - 1][2 * c].x, xr[NT - 1][2 * c].y, xr[NT - 1][2 * c].z, xr[NT - 1][2 * c].w,
                                xr[NT - 1][2 * c + 1].x, xr[NT - 1][2 * c + 1].y, xr[NT - 1][2 * c + 1].z, xr[NT - 1][2 * c + 1].w};
#pragma unroll
        for (int s4 = 0; s4 < 4; ++s4) {
          uint32_t r0, r1, r2, r3;
#if MX_DIAG == 2   // timing only: no dequant
          r0 = ww[s4]; r1 = ww[s4] ^ sg; r2 = ww[s4] ^ sg8; r3 = ww[s4] + 1u;
          mma_bf16(a0, r0, r1, r2, r3, b[2 * s4], b[2 * s4 + 1]);
          mma_bf16(c0, r0, r1, r2, r3, b2[2 * s4], b2[2 * s4 + 1]);
#elif MX_DIAG == 1  // timing only: no MMA
          dq4(ww[s4], r0, r1, r2, r3);
          r0 = bmul2(r0, sg); r1 = bmul2(r1, sg8); r2 = bmul2(r2, sg); r3 = bmul2(r3, sg8);
          a0[0] += __uint_as_float((r0 ^ r1 ^ b[2 * s4] ^ b[2 * s4 + 1]) & 0x3F7FFFFFu);
          c0[0] += __uint_as_float((r2 ^ r3 ^ b2[2 * s4] ^ b2[2 * s4 + 1]) & 0x3F7FFFFFu);
#elif MX_DIAG == 3  // timing only: no dequant, no MMA
          a0[0] += __uint_as_float((ww[s4] ^ sg ^ b[2 * s4]) & 0x3F7FFFFFu);
          c0[0] += __uint_as_float((ww[s4] ^ sg8 ^ b2[2 * s4]) & 0x3F7FFFFFu);
#else
          dq4(ww[s4], r0, r1, r2, r3);
          r0 = bmul2(r0, sg); r1 = bmul2(r1, sg8); r2 = bmul2(r2, sg); r3 = bmul2(r3, sg8);
          mma_bf16(a0, r0, r1, r2, r3, b[2 * s4], b[2 * s4 + 1]);
          mma_bf16(c0, r0, r1, r2, r3, b2[2 * s4], b2[2 * s4 + 1]);
#endif
        }
      }
      mbar_wait(S.rfree + bb, (uint32_t)(((q / NRB) & 1) ^ 1));
#if MX_RED2
      *reinterpret_cast<float4*>(&S.red[bb][0][warp][lane][0]) = make_float4(a0[0], a0[1], a0[2], a0[3]);
      *reinterpret_cast<float4*>(&S.red[bb][RW / 4 - 1][warp][lane][0]) = make_float4(c0[0], c0[1], c0[2], c0[3]);
#else
      *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(a0[0], a0[1], a0[2], a0[3]);
      *reinterpret_cast<float4*>(&S.red[bb][warp][lane][4]) = make_float4(c0[0], c0[1], c0[2], c0[3]);
#endif
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(S.rfull + bb);
    TL8(q, 1);
#if MX_DBG == 7  // per-unit busy cycles of warp 0 (slot loads -> partials handed over), units 0..7 in slots 24..31
    if (threadIdx.x == 0 && p.dbg && q < 8) p.dbg[blockIdx.x * 32 + 24 + q] = (unsigned long long)(clock64() - cu0);
#endif
    ++q;
#if MX_DBG >= 2
    const long long cf0 = clock64();
#endif
    mbar_wait(S.full + q % NS, (uint32_t)((q / NS) & 1));
#if MX_DBG >= 2
    if (threadIdx.x == 0 && p.dbg) atomicAdd(p.dbg + blockIdx.x * 32 + 19, (unsigned long long)(clock64() - cf0));
#if MX_DBG == 5  // data wait cycles per segment (segment = staged switches so far + 1, capped at 3): 28..31
    if (threadIdx.x == 0 && p.dbg) atomicAdd(p.dbg + blockIdx.x * 32 + 28 + min(sw + 1, 3), (unsigned long long)(clock64() - cf0));
#endif
#endif
    uq = S.ul[q];
    if (uq == UEND || (uq >> 16) != key) return q;
  }
}

__device__ void compute(const Params& p, Smem& S, const unsigned char* ring, const unsigned char* stg) {
  const int lane = threadIdx.x & 31;
#if MX_DBG
  const int warp = threadIdx.x >> 5;
  const bool dw = (warp == 0 && lane == 0 && p.dbg);
#endif
  int sw = -1;
  int q = 0;
  bool direct = S.pre0 != 0;
  // S.ul[0] of a CTA with bracket-0 units is written by plan part 1 before the release: its first job's rows can be
  // requested before the first weight unit lands
  if (!MX_EXL || !direct) mbar_wait(S.full, 0u);
  uint32_t uq = S.ul[0];
#if MX_DBG
  if (dw) DBG(2);
#endif
  while (uq != UEND) {
#if MX_T2
    if (S.jN[(uq >> 16) & 0x7FFF] > 8) q = segment<2>(p, S, ring, stg, q, uq, sw, direct);
    else
#endif
      q = segment<1>(p, S, ring, stg, q, uq, sw, direct);
    direct = false;
  }
  for (int e2 = 0; e2 < 2; ++e2) {  // wake both helpers on the end marker
    const int qe = q + e2, bb = qe % NRB;
    mbar_wait(S.rfree + bb, (uint32_t)(((qe / NRB) & 1) ^ 1));
    __syncwarp();
    if (lane == 0) mbar_arrive(S.rfull + bb);
  }
#if MX_DBG
  if (dw) {
    p.dbg[blockIdx.x * 32 + 16] = q; p.dbg[blockIdx.x * 32 + 17] = sw + 1;
    DBG(3);
  }
#endif
}

// ---------------------------------------------------------------- helpers: reduction + epilogues
__device__ void helper(const Params& p, Smem& S, int hidx) {
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  float* ss = S.ssp;
#if MX_SSACC
  float sa00 = 0.f, sa01 = 0.f, sa10 = 0.f, sa11 = 0.f;  // [tile][h] partial sums of squares of the current B job
  int saj = -1, san = 0, sast = 0;
  auto ssflush = [&]() {  // the 8 lanes of a token (g = 0..7) reduced, then one atomic per (token, route)
    const int kn = san > 8 ? 4 : 2;  // the second tile only for a two-tile job
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (k >= kn) break;
      float v = k == 0 ? sa00 : k == 1 ? sa01 : k == 2 ? sa10 : sa11;
      v += __shfl_xor_sync(0xffffffffu, v, 4);
      v += __shfl_xor_sync(0xffffffffu, v, 8);
      v += __shfl_xor_sync(0xffffffffu, v, 16);
      const int tk = 8 * (k >> 1) + 2 * t + (k & 1);
      if (g == 0 && tk < san) atomicAdd(ss + SSIDX(sast + tk), v);
    }
    sa00 = sa01 = sa10 = sa11 = 0.f;
  };
#endif
  for (int q = hidx;; q += 2) {
    const int bb = q % NRB;
    mbar_wait(S.rfull + bb, (uint32_t)((q / NRB) & 1));
    const uint32_t uq = S.ul[q];
    if (uq == UEND) break;
#if MX_HNOP == 1
    __syncwarp();
    if (lane == 0) { mbar_arrive(S.rfree + bb); if (!(uq >> 31)) { __threadfence_block(); atomicAdd(&S.jdone[(uq >> 16) & 0x7FFF], 1); } }
    continue;
#endif
    const int j = (int)((uq >> 16) & 0x7FFF), rb = (int)(uq & 0xFFFF);
    const int P = (int)(uq >> 31);
    const int n = S.jN[j], st = S.jS[j], e = S.jE[j];
#if MX_HPF  // the epilogue's global inputs first: their latency overlaps the reduction below
    const float gscp = __ldg((P ? p.gsB : p.gsA) + e) * TWO62;
    float nw0p = 0.f, nw1p = 0.f;
    if (P) { nw0p = 1.f + bf2f(__ldg(p.normw + rb * 16 + g)); nw1p = 1.f + bf2f(__ldg(p.normw + rb * 16 + g + 8)); }
#endif
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
#if MX_RED2
      const float4 v = *reinterpret_cast<const float4*>(&S.red[bb][0][w][lane][0]);
#else
      const float4 v = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
#endif
      sm.x += v.x; sm.y += v.y; sm.z += v.z; sm.w += v.w;
    }
#if MX_T2
    const int ntl = n > 8 ? 2 : 1;
    float4 sm2 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (ntl == 2) {
#pragma unroll
      for (int w = 0; w < NW; ++w) {
#if MX_RED2
        const float4 v = *reinterpret_cast<const float4*>(&S.red[bb][RW / 4 - 1][w][lane][0]);
#else
        const float4 v = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][4]);
#endif
        sm2.x += v.x; sm2.y += v.y; sm2.z += v.z; sm2.w += v.w;
      }
    }
#else
    const int ntl = 1;
    const float4 sm2 = sm;
#endif
    __syncwarp();
    if (lane == 0) mbar_arrive(S.rfree + bb);
#if MX_HNOP == 2
    if (!P) { __syncwarp(); if (lane == 0) { __threadfence_block(); atomicAdd(&S.jdone[j], 1); } }
    continue;
#endif
#if MX_EPT  // trimmed epilogues: straight-line per tile count, math unpredicated, stores predicated, folded scales
#if !MX_HPF || MX_SSACC != 1
#error "MX_EPT needs MX_HPF 1 and MX_SSACC 1"
#endif
    if (!P) {
      const float gsc = gscp, c1 = gscp * -1.44269504088896341f;  // silu(g) = g / (1 + 2^(raw * c1)), g = raw * gsc
      bf16_t* ib = p.inter + (size_t)(st + 2 * t) * ID + rb * 8 + g;
      {
        const float e0 = exp2f(sm.x * c1), e1 = exp2f(sm.y * c1);
        const float o0 = __fdividef(sm.x * gsc, 1.f + e0) * (sm.z * gsc), o1 = __fdividef(sm.y * gsc, 1.f + e1) * (sm.w * gsc);
        if (2 * t < n) ib[0] = f2bf(o0);
        if (2 * t + 1 < n) ib[ID] = f2bf(o1);
      }
      if (ntl == 2) {
        const float e0 = exp2f(sm2.x * c1), e1 = exp2f(sm2.y * c1);
        const float o0 = __fdividef(sm2.x * gsc, 1.f + e0) * (sm2.z * gsc), o1 = __fdividef(sm2.y * gsc, 1.f + e1) * (sm2.w * gsc);
        if (8 + 2 * t < n) ib[8 * ID] = f2bf(o0);
        if (9 + 2 * t < n) ib[9 * ID] = f2bf(o1);
      }
      __syncwarp();
      if (lane == 0) { __threadfence_block(); atomicAdd(&S.jdone[j], 1); }
    } else {
      if (j != saj) { if (saj >= 0) ssflush(); saj = j; san = n; sast = st; }
      const float gn0 = gscp * nw0p, gn1 = gscp * nw1p;
      float* yb = p.ybuf + (size_t)(st + 2 * t) * HD + rb * 16 + g;
      {
        const float a0 = sm.x * gn0, a1 = sm.z * gn1, b0 = sm.y * gn0, b1 = sm.w * gn1;
        if (2 * t < n) { yb[0] = a0; yb[8] = a1; }
        if (2 * t + 1 < n) { yb[HD] = b0; yb[HD + 8] = b1; }
        sa00 += a0 * a0 + a1 * a1;
        sa01 += b0 * b0 + b1 * b1;
      }
      if (ntl == 2) {
        const float a0 = sm2.x * gn0, a1 = sm2.z * gn1, b0 = sm2.y * gn0, b1 = sm2.w * gn1;
        if (8 + 2 * t < n) { yb[8 * HD] = a0; yb[8 * HD + 8] = a1; }
        if (9 + 2 * t < n) { yb[9 * HD] = b0; yb[9 * HD + 8] = b1; }
        sa10 += a0 * a0 + a1 * a1;
        sa11 += b0 * b0 + b1 * b1;
      }
    }
#else
    if (!P) {
#if MX_HPF
      const float gsc = gscp;
#else
      const float gsc = __ldg(p.gsA + e) * TWO62;
#endif
      for (int tl = 0; tl < ntl; ++tl) {
        const float4 v = tl ? sm2 : sm;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int tk = 8 * tl + 2 * t + h;
          if (tk < n) {
            const float gt = (h ? v.y : v.x) * gsc, up = (h ? v.w : v.z) * gsc;
            p.inter[(size_t)(st + tk) * ID + rb * 8 + g] = f2bf(__fdividef(gt, 1.f + __expf(-gt)) * up);
          }
        }
      }
      __syncwarp();
      if (lane == 0) { __threadfence_block(); atomicAdd(&S.jdone[j], 1); }
    } else {
#if MX_SSACC
      if ((MX_SSACC == 1 || n > 8) && j != saj) { if (saj >= 0) ssflush(); saj = j; san = n; sast = st; }
#endif
      const int n0 = rb * 16 + g;
#if MX_HPF
      const float gsc = gscp, nw0 = nw0p, nw1 = nw1p;
#else
      const float gsc = __ldg(p.gsB + e) * TWO62;
      const float nw0 = 1.f + bf2f(__ldg(p.normw + n0)), nw1 = 1.f + bf2f(__ldg(p.normw + n0 + 8));
#endif
      for (int tl = 0; tl < ntl; ++tl) {
        const float4 v = tl ? sm2 : sm;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int tk = 8 * tl + 2 * t + h;
          const float v0f = (h ? v.y : v.x) * gsc * nw0, v1f = (h ? v.w : v.z) * gsc * nw1;
          float sq = v0f * v0f + v1f * v1f;
          if (tk < n) {
            p.ybuf[(size_t)(st + tk) * HD + n0] = v0f;
            p.ybuf[(size_t)(st + tk) * HD + n0 + 8] = v1f;
          }
#if MX_SSACC
          if (MX_SSACC == 1 || ntl == 2) {  // 2: accumulate two-tile jobs only (long runs of the same job)
            if (tl == 0) { if (h == 0) sa00 += sq; else sa01 += sq; } else { if (h == 0) sa10 += sq; else sa11 += sq; }
          } else {
            sq += __shfl_xor_sync(0xffffffffu, sq, 4);
            sq += __shfl_xor_sync(0xffffffffu, sq, 8);
            sq += __shfl_xor_sync(0xffffffffu, sq, 16);
            if (g == 0 && tk < n) atomicAdd(ss + SSIDX(st + tk), sq);
          }
#else
          sq += __shfl_xor_sync(0xffffffffu, sq, 4);
          sq += __shfl_xor_sync(0xffffffffu, sq, 8);
          sq += __shfl_xor_sync(0xffffffffu, sq, 16);
          if (g == 0 && tk < n) atomicAdd(ss + SSIDX(st + tk), sq);
#endif
        }
      }
    }
#endif  // MX_EPT
  }
#if MX_SSACC
  if (saj >= 0) ssflush();
#endif
  if (lane == 0) DBG(9 + hidx);
}

// ---------------------------------------------------------------- credit warp (lane 0)
#if MX_STG2
// credit warp (lane 0): one event loop over (a) this CTA's phase-A credits, in unit order, and (b) the producer's
// queued job switches: once the compute warps hold the previous job's rows (sfree) and, for phase B, every phase-A
// unit of the job is done (doneA), the job's token rows go to the staging area (sfull)
__device__ void credit_stage(const Params& p, Smem& S, unsigned char* stg) {
#if MX_STGA
  const int lane = threadIdx.x & 31;  // all lanes run the loop (uniform decisions); single-lane side effects on lane 0
#else
  constexpr int lane = 0;
#endif
  int k = 0, u = S.bb0[0], u1 = S.bb0[0] + S.bl[0];
  bool cdone = false, sdone = false;
  int sreq = 0;
#if MX_SLA
  // static switches: the key changes along this CTA's unit list [0, nU) (bracket 0 computed as the producer does, the
  // rest from S.ul); after the list, the producer's queue (pool switches only)
  const int nU = S.nU, n0 = S.bl[0], b00 = S.bb0[0];
  int wq = 0, wkey = -1;
  if (S.pre0) wkey = (int)(S.ul[0] >> 31) * 1024 + (int)((S.ul[0] >> 16) & 0x7FFF);
  bool wend = false;
#endif
  while (!cdone || !sdone) {
    bool idle = true;
    while (!cdone && u >= u1) {
      if (k == 1) { cdone = true; break; }
      k = 1; u = S.bb0[1]; u1 = S.bb0[1] + S.bl[1];
    }
    if (!cdone) {
      const int jj = u >> 9, e = min(u1, (jj + 1) << 9), n = e - u, j = (k ? S.jw : 0) + jj;
      if (ld_acquire_cta_s(&S.jdone[j]) >= n) {
        if (lane == 0) red_add_release_gpu(p.doneA + j, n);
        u = e; idle = false;
      }
    }
#if MX_SLA
    bool have = false;
    uint32_t key = 0;
    if (!sdone && !wend) {
      while (wq < nU) {
        int kq;
        if (wq < n0) kq = (b00 + wq) >> 9;
        else { const uint32_t uq = S.ul[wq]; kq = (int)(uq >> 31) * 1024 + (int)((uq >> 16) & 0x7FFF); }
        if (kq != wkey) { key = (uint32_t)kq; have = true; break; }
        ++wq;
      }
      if (!have) wend = true;
    }
    if (!sdone && !have && wend && sreq < ld_acquire_cta_s(&S.sqn)) { key = S.sq[sreq & 7]; have = true; }
    if (have) {
#else
    if (!sdone && sreq < ld_acquire_cta_s(&S.sqn)) {
      const uint32_t key = S.sq[sreq & 7];
#endif
      if (key == UEND) {
        sdone = true;
      } else if (sreq == 0 || mbar_test(&S.sfree, (uint32_t)((sreq - 1) & 1))) {
        const int P = (int)(key >> 10), j = (int)(key & 1023);
        if (!P || ld_acquire_gpu(p.doneA + j) >= RB_A) {
          const int n = S.jN[j], st = S.jS[j], n1 = min(n, MX_STGR);
          if (MX_DIRECT0 || n <= MX_DN) {
            if (lane == 0) mbar_arrive(&S.sfull);  // the compute warps load the rows themselves (after this acquire, for phase B)
          } else {
#if MX_STGA
            const uint32_t sb = smem_u32(stg) + lane * 16;
            for (int r = 0; r < n1; ++r) {
              const bf16_t* src = P ? p.inter + (size_t)(st + r) * ID : p.x + (size_t)(S.ent[st + r] >> 3) * HD;
              const unsigned char* s8 = reinterpret_cast<const unsigned char*>(src) + lane * 16;
              const uint32_t d = sb + r * SROW;
#pragma unroll
              for (int i = 0; i < 16; ++i) cpa16(d + i * 512, s8 + i * 512);
            }
            cpa_mbar_arrive(&S.sfull);
            __syncwarp();
            if (lane == 0) mbar_arrive(&S.sfull);
#else
            if (P) asm volatile("fence.proxy.async.global;\n" ::: "memory");
            mbar_expect(&S.sfull, (uint32_t)(n1 * HD * 2));
            for (int r = 0; r < n1; ++r) {
              const bf16_t* src = P ? p.inter + (size_t)(st + r) * ID : p.x + (size_t)(S.ent[st + r] >> 3) * HD;
              bulk_g2s(stg + r * SROW, src, HD * 2, &S.sfull);
            }
#endif
          }
          ++sreq; idle = false;
#if MX_SLA
          if (!wend) { wkey = (int)key; ++wq; }
#endif
        }
      }
    }
    if (idle && MX_SSLEEP) __nanosleep(MX_SSLEEP);
  }
  if (lane == 0) DBG(11);
}
#endif
__device__ void credit(const Params& p, Smem& S) {
  // this CTA's phase-A units come in brackets 0 and 1, job by job; credit each job once its epilogues are done
  for (int k = 0; k < 2; ++k) {
    const int j0 = k ? S.jw : 0;
    int u = S.bb0[k];
    const int u1 = u + S.bl[k];
    while (u < u1) {
      const int jj = u >> 9, e = min(u1, (jj + 1) << 9), n = e - u, j = j0 + jj;
      while (ld_acquire_cta_s(&S.jdone[j]) < n) { if (MX_SLEEP) __nanosleep(MX_SLEEP); }
#if MX_REL
      red_add_release_gpu(p.doneA + j, n);
#else
      __threadfence();
      atomicAdd(p.doneA + j, n);
#endif
      u = e;
    }
  }
  DBG(11);
}

}  // namespace mx

using namespace mx;

extern "C" __global__ void __launch_bounds__(NTL, 1) mx_moe(const __grid_constant__ Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  unsigned char* ring = smem_raw + ((sizeof(Smem) + 127) / 128) * 128;
  unsigned char* stg = ring + NS * UNIT_BYTES;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) DBG(0);
#if MX_DBG == 6
  if (tid == 0 && p.dbg) { p.dbg[blockIdx.x * 32 + 30] = (unsigned long long)clock64(); }
#endif
  if (warp >= NW) {  // warpgroup 4: producer (plan), helpers, credit; returns without rejoining the compute warps
#if MX_SMR
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(MX_RE));
#endif
    if (warp == WP) {
      plan1(p, S, ring);  // ends with bar.arrive 1
      if (lane == 0) producer(p, S, ring, stg);
    } else {
      asm volatile("bar.sync 1, %0;\n" ::"n"(NTL) : "memory");
      if (warp == WC) {
        plan2(p, S);
#if MX_TWS == 2
        for (int i = lane; i < p.M * 8; i += 32) S.twv[i] = __ldg(p.tw + i);
        __syncwarp();
#endif
#if MX_STG2
        if (MX_STGA || lane == 0) credit_stage(p, S, stg);
#else
        if (lane == 0) credit(p, S);
#endif
      }
      else helper(p, S, warp - WH0);
    }
    __syncwarp();
#if MX_END2
    if (warp != WP && lane == 0) {  // helpers (ybuf / ss / inter stores) and the credit warp (doneA atomics) arrive
      int* bc = p.ctr + 4 + (S.gen & 1);
      __threadfence();
      const int old = atomicAdd(bc, 1);
      if (old == 3 * (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
    }
#else
    asm volatile("bar.arrive 2, %0;\n" ::"n"(NTL) : "memory");  // this warp's stores come before the CTA's arrival
#endif
    return;
  }
#if MX_SMR
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(MX_RC));
#endif
  // pull the token rows into L2 (one 128-B line per thread-iteration), then wait for the plan
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
#if MX_TWS == 3  // the top-k weights into shared memory while the plan runs (the final pass reads them there)
  if (tid < p.M * 8) S.twv[tid] = __ldg(p.tw + tid);
#endif
  asm volatile("bar.sync 1, %0;\n" ::"n"(NTL) : "memory");
  if (tid == 0) DBG(1);
  if (warp == 0) {  // the previous launch's ss copy, barrier counter and pool counter serve the next launch: zero them
    float* other = (S.gen & 1) ? p.ss0 : p.ss1;
    for (int i = blockIdx.x * 32 + lane; i < EMAX * MX_SSP; i += gridDim.x * 32) other[i] = 0.f;
    if (blockIdx.x == 0 && lane == 0) { p.ctr[4 + ((S.gen + 1) & 1)] = 0; p.pool[(S.gen + 1) & 1] = 0; }
  }
  compute(p, S, ring, stg);
  // final: token tk, 1024-column segment per item; thread = 2 columns
  constexpr int FSEG = 4;
#if MX_FPW  // warm the final pass's address translations and lines (ybuf rows of the item's routes, the output row)
  for (int it = blockIdx.x; it < p.M * FSEG; it += gridDim.x) {
    const int tk = it / FSEG, col = (it % FSEG) * 1024 + tid * 2;
    if ((tid & 15) == 0) {
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int q = S.pos[tk * 8 + s];
        if (q >= 0) asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p.ybuf + (size_t)q * HD + col));
      }
      asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p.out + (size_t)tk * HD + col));
    }
  }
#endif
#if MX_END2
  if (tid == 0) {  // every CTA's helpers and credit warp have arrived
    const int* bc = p.ctr + 4 + (S.gen & 1);
    DBG(4);
    while (ld_acquire_gpu(bc) < 3 * (int)gridDim.x) { if (MX_SLEEP) __nanosleep(MX_SLEEP); }
    DBG(5);
  }
#else
  asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory");  // every warp of the CTA is done
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
#if MX_REL
    const int old = atom_add_release_gpu(bc, 1);
#else
    __threadfence();
    const int old = atomicAdd(bc, 1);
#endif
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
    DBG(4);
    while (ld_acquire_gpu(bc) < (int)gridDim.x) { if (MX_SLEEP) __nanosleep(MX_SLEEP); }
    DBG(5);
  }
#endif
  asm volatile("bar.sync 3, %0;\n" ::"n"(NT) : "memory");
  for (int i = blockIdx.x * NT + tid; i < JMAX; i += gridDim.x * NT) p.doneA[i] = 0;
  const float* ss = S.ssp;
  for (int it = blockIdx.x; it < p.M * FSEG; it += gridDim.x) {
    const int tk = it / FSEG, col = (it % FSEG) * 1024 + tid * 2;
    float a0 = 0.f, a1 = 0.f;
#if MX_FPD == 1  // timing only (wrong results): no loads
    if (p.zero == 1234) a0 = 1.f;
#elif MX_FPD == 2  // timing only: ybuf loads only (no ss)
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) { const float2 v = __ldcg(reinterpret_cast<const float2*>(p.ybuf + (size_t)q * HD + col)); a0 += v.x; a1 += v.y; }
    }
#elif MX_FPL && MX_TWS
    // every route's loads issued at once (a non-local route reads route 0's slot and adds nothing): one L2 round trip
    // per item instead of one per local route
    float sv[8];
    float2 yv[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
#if MX_FPL >= 2  // loads for local routes only, all issued before any use
      sv[s] = 0.f;
      yv[s] = make_float2(0.f, 0.f);
      if (q >= 0) {
        sv[s] = ss_route(ss, q);
        yv[s] = __ldcg(reinterpret_cast<const float2*>(p.ybuf + (size_t)q * HD + col));
      }
#else
      const int qq = q < 0 ? 0 : q;
      sv[s] = ss_route(ss, qq);
      yv[s] = __ldcg(reinterpret_cast<const float2*>(p.ybuf + (size_t)qq * HD + col));
#endif
    }
#if MX_FPL == 3
    asm volatile("" ::: "memory");  // keep every load above the first use (one L2 round trip)
#endif
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (S.pos[tk * 8 + s] >= 0) {
        const float r = S.twv[tk * 8 + s] * rsqrtf(sv[s] * (1.f / HD) + 1e-8f);
        a0 += r * yv[s].x; a1 += r * yv[s].y;
      }
    }
#else
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
#if MX_TWS
        const float r = S.twv[tk * 8 + s] * rsqrtf(ss_route(ss, q) * (1.f / HD) + 1e-8f);
#else
        const float r = __ldg(p.tw + tk * 8 + s) * rsqrtf(ss_route(ss, q) * (1.f / HD) + 1e-8f);
#endif
        const float2 v = __ldcg(reinterpret_cast<const float2*>(p.ybuf + (size_t)q * HD + col));
        a0 += r * v.x; a1 += r * v.y;
      }
    }
#endif
    *reinterpret_cast<uint32_t*>(p.out + (size_t)tk * HD + col) = f2bf2(a0, a1);
  }
  if (tid == 0) DBG(6);
#if MX_DBG == 6
  if (tid == 0 && p.dbg) { p.dbg[blockIdx.x * 32 + 31] = (unsigned long long)clock64(); }
#endif
}

extern "C" __global__ void mx_query(long long* q) {
  q[0] = (long long)sizeof(mx::Smem);
  q[1] = (long long)(((sizeof(mx::Smem) + 127) / 128) * 128 + mx::NS * mx::UNIT_BYTES + mx::STG_BYTES);
  q[2] = mx::NTL;
  q[3] = mx::EMAX;
  q[4] = mx::JMAX;
  q[5] = MX_SSP;  // sum-of-squares floats per route (the host sizes ss0 / ss1 by it)
}
'''
_cu_add("mx", _MX_SRC, ["mx_moe", "mx_query"], ["-std=c++17", "--use_fast_math", "-DMX_SMR=1", "-DMX_T2=1"])
BS1_MAX_M = 8  # up to this many tokens: moe_bs1 (vs moe3: M=1 0.963, 4 0.944, 8 0.931; NW=16 + 2 helpers vs NW=8: M=1 0.977, 8 0.979)
MID_MAX_M = 21  # up to this many tokens: moe_mid NW=16 (PTX A/B vs cand21: M=12 0.987, 16 0.975, 17 0.97, 18 0.936, 19 0.971, 20 0.98, 21 0.955; 22 1.033)
SS_MAX_M = 32   # moe3 -DSS_ATOMIC=2 up to this M (A/B vs plain moe3: M=20..28 0.984-0.992, 32 0.994-0.996; M >= 33 +0.7-1.3%)
WGS_M = 48     # from this many tokens: moe_wgs (cubin A/B vs moe3: M=48 0.990, 56 0.989, 63 0.959, 64 0.973, 96 0.968, 128 0.949; 40 1.010)
WG_CHUNK_TOKENS = 384   # the kernel's scratch (EMAX = 384 * 8 routes) bounds one launch
B1_NTL = 576   # 16 compute warps + 2 helper warps (-DOKC_NW=16 -DOKC_NH=2)
B1W0_MIN_M = 4  # (wgs-x) from this M to B1C_MAX_M: the moe_bs1co build with George's PLE off (SC6)
B1C_MAX_M = 8  # up to this many tokens: moe_bs1co (cross-expert order + credit warp; moe-port board A/B with PLE + L2HW: M=8 faster than moe_bs1)
B1C_NTL = 608  # + 1 credit warp (-DOKC_CW=1)
B1_NS = 3      # = moe_bs1.cu OKC_NS (36 KB bulk-copy ring stages)
B1_UNIT = 36864
B1_UNIT6 = 35840   # SC6 units: 32 KB codes + 3 KB of 6-bit scale fields (design/opt/sc6s)
B1_EMAX = 64   # = moe_bs1.cu EMAX (M <= 8)
B1_LOCAL = 32


def _wg_s4_cols():
    """s4 layout (moe_wgs dq4: r0 = rotr(q,2) & M, r1 = rotr(q,6) & M, r2 = (q << 4) & M, r3 = (q ^ q << 8) & M): the
    decode is linear over GF(2), so the packer inverts it. Returns (register, upper-half, code-bit) -> q bits (XOR mask)
    that produce exactly that output bit (design/s4wgs/s4pack.py checks the roundtrip)."""
    M = 0x81C081C0
    P = [p for p in range(32) if M >> p & 1]

    def dec(q):
        rot = lambda r: ((q >> r) | (q << (32 - r))) & 0xFFFFFFFF
        return [rot(2) & M, rot(6) & M, (q << 4) & M, (q ^ (q << 8)) & M]
    A = [sum(1 << b for b in range(32) if dec(1 << b)[R] >> p & 1) for R in range(4) for p in P]
    a = [[(A[i] >> j) & 1 for j in range(32)] + [int(i == k) for k in range(32)] for i in range(32)]
    for c in range(32):
        piv = next(r for r in range(c, 32) if a[r][c])
        a[c], a[piv] = a[piv], a[c]
        for r in range(32):
            if r != c and a[r][c]:
                a[r] = [x ^ y for x, y in zip(a[r], a[c])]
    cols = [sum(a[i][32 + j] << i for i in range(32)) for j in range(32)]
    outb = {0: 6, 1: 7, 2: 8, 3: 15}
    return {(R, up, b): cols[8 * R + P.index(outb[b] + 16 * up)] for R in range(4) for up in range(2) for b in range(4)}


_WG_S4_COL = _wg_s4_cols()


# ------------------------------------------------------------- moe_bs1 weight packing (transcribed from the reference)
_B1_REG_HJ = [(0, 0), (1, 0), (0, 2), (1, 2)]


def _b1_stored_pos():
    """(register, upper-half, code-bit) -> source bit of the packed word (DQ7 layout)."""
    pos = {}
    for R in range(4):
        for up in range(2):
            outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}
            for b, o in outb.items():
                d = (0, 28, 22, 18 if b == 2 else 26)[R]
                pos[(R, up, b)] = (o + d) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_B1_POS = _b1_stored_pos()


def _b1_pack_codes(codes, rows):
    """codes uint8 [R0, K/2] (one expert) -> int32 words [rb][w][c][g][t][s]."""
    c = codes.index_select(0, rows)
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1)
    nb = c.shape[0] // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 4, 4)  # rb, h, g, w, c, t, s, j
    n = n.permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)  # rb, w, c, g, t, s, h, j
    word = torch.zeros(n.shape[:-2], dtype=torch.int64, device=codes.device)
    for Rg, (h, j0) in enumerate(_B1_REG_HJ):
        for up in range(2):
            code = n[..., h, j0 + up]
            for b in range(4):
                word ^= ((code >> b) & 1) * _WG_S4_COL[(Rg, up, b)]  # s4 layout (moe_bs1 -DOKC_S4=1)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _b1_pack_scales(sf, rows):
    """sf fp8 [R0, K/16] -> bytes [rb][w][g][t][c][h]."""
    s = sf.view(torch.uint8).index_select(0, rows)
    nb = s.shape[0] // 16
    s = s.view(nb, 2, 8, 8, 8, 4).permute(0, 3, 2, 5, 4, 1)  # rb, w, g, t, c, h
    return s.contiguous().view(-1)


def _b1_sc6_bases(*sfs):
    """6-bit scale fields (design/opt/sc6s): per expert and tensor, base = the minimum scale byte rounded down to a
    multiple of 8 (an e4m3 exponent boundary), field = byte - base. Exact iff every byte is a positive normal e4m3
    (0x08..0x7E, as the PRMT decode already requires) and byte - base <= 63; the base then folds into the expert's
    global scale as the exact power of two 2^(base/8 - 8) (the kernel decodes (field << 4) | 0x6000 = bf16 scale * 2^(72 - base/8)).
    Returns one int64 tensor of bases per sf (shape [n]) or None when any expert does not fit (8-bit fallback)."""
    out = []
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8).reshape(sf.shape[0], -1)
        lo, hi = b.amin(1).long(), b.amax(1).long()
        base = lo & ~7
        if bool(((lo < 0x08) | (hi > 0x7E) | (hi - base > 63)).any()):
            return None
        out.append(base)
    return out


def _b1_sc6_gs(gs, base):
    """the expert's global scale times 2^(base/8 - 8), exactly (power-of-two scaling of a normal fp32), or None"""
    g = gs.float().contiguous()
    r = torch.ldexp(g, (base // 8 - 8).to(g.device).float())
    back = torch.ldexp(r, (8 - base // 8).to(g.device).float())
    tiny = torch.finfo(torch.float32).tiny
    ok = torch.isfinite(r) & (back == g) & ((r == 0) | (r.abs() >= tiny)) & ((g == 0) | (g.abs() >= tiny))
    return r if bool(ok.all()) else None


def _b1_pack_scales6(sf, rows, base):
    """sf fp8 [R0, K/16] -> per 16-row block 3072 B: words W [warp 16][lane 32] (2 KB) + halves H [warp][lane] (1 KB).
    Lane (g, t) of warp 2 w8 + cc holds the 8 fields f[c][h] of chunks c8 = 4 cc + c, rows h (byte - base):
    W = f00 | f10 << 6 | (f20 & 15) << 12 | f01 << 16 | f11 << 22 | (f21 & 15) << 28,
    H = f20 >> 4 | f30 << 2 | (f21 >> 4) << 8 | f31 << 10 (the kernel's sc6_pair decode)."""
    s = sf.view(torch.uint8).index_select(0, rows).to(torch.int64) - int(base)
    assert int(s.min()) >= 0 and int(s.max()) <= 63
    nb = s.shape[0] // 16
    f = s.view(nb, 2, 8, 8, 2, 4, 4).permute(0, 3, 4, 2, 6, 5, 1).reshape(nb, 16, 32, 4, 2)  # rb, warp, lane, c, h
    W = (f[..., 0, 0] | f[..., 1, 0] << 6 | (f[..., 2, 0] & 15) << 12 | f[..., 0, 1] << 16 | f[..., 1, 1] << 22
         | (f[..., 2, 1] & 15) << 28)
    H = (f[..., 2, 0] >> 4) | f[..., 3, 0] << 2 | (f[..., 2, 1] >> 4) << 8 | f[..., 3, 1] << 10
    W = torch.where(W >= 2**31, W - 2**32, W).to(torch.int32).contiguous().view(torch.uint8).view(nb, 2048)
    H = torch.where(H >= 2**15, H - 2**16, H).to(torch.int16).contiguous().view(torch.uint8).view(nb, 1024)
    return torch.cat([W, H], dim=1).contiguous().view(-1)


def _b1_unit_order(codes, scales):
    """Per 16-row block: its 32 KB of codes followed by its 4 KB of scales (one bulk copy per unit)."""
    nblk = codes.numel() // (8 * 8 * 32 * 4)
    c = codes.contiguous().view(torch.uint8).view(nblk, 32768)
    s = scales.contiguous().view(nblk, scales.numel() // nblk)
    return torch.cat([c, s], dim=1).contiguous().view(-1)


def _b1_prmt_exact(*sfs):
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True


class _B1Params(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint64) for n in ("wAu", "wBu", "gsA", "gsB", "normw", "x", "ids", "tw", "ctr", "doneA",
                                               "inter", "ybuf", "ss", "ss1", "out", "dbg")] + \
               [("M", ctypes.c_int32), ("lo", ctypes.c_int32), ("nloc", ctypes.c_int32), ("zero", ctypes.c_uint32)]


def _b1_prepare(weights):
    dev = weights["w13"].device
    n = min(B1_LOCAL, weights["w13"].shape[0])
    I = weights["w13"].shape[1] // 2
    rb = torch.arange(I // 8, device=dev)
    g = torch.arange(8, device=dev)
    rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
    rowsB = torch.arange(HID, device=dev)
    prmt = _b1_prmt_exact(weights["w13_sf"][:n], weights["w2_sf"][:n])
    # SC6: 6-bit scale fields when every expert's scales fit (else the 8-bit units and builds, unchanged)
    bases = _b1_sc6_bases(weights["w13_sf"][:n], weights["w2_sf"][:n]) if prmt and B1_NS == 3 else None
    gsA = weights["w13_gs"][:n].float().contiguous()
    gsB = weights["w2_gs"][:n].float().contiguous()
    if bases is not None:
        gA6, gB6 = _b1_sc6_gs(gsA, bases[0]), _b1_sc6_gs(gsB, bases[1])
        if gA6 is None or gB6 is None:
            bases = None
        else:
            gsA, gsB = gA6, gB6
    sc6 = bases is not None
    if not (prmt and sc6 and B1_NS == 3):   # only the SC6 builds are compiled: other weights run moe3 at M <= 8
        return None
    unit = B1_UNIT6 if sc6 else B1_UNIT
    wAu = torch.empty((n, 2 * I // 16, unit), dtype=torch.uint8, device=dev)
    wBu = torch.empty((n, HID // 16, unit), dtype=torch.uint8, device=dev)
    for e in range(n):
        if sc6:
            sA = _b1_pack_scales6(weights["w13_sf"][e], rowsA, int(bases[0][e]))
            sB = _b1_pack_scales6(weights["w2_sf"][e], rowsB, int(bases[1][e]))
        else:
            sA = _b1_pack_scales(weights["w13_sf"][e], rowsA)
            sB = _b1_pack_scales(weights["w2_sf"][e], rowsB)
        wAu[e] = _b1_unit_order(_b1_pack_codes(weights["w13"][e], rowsA), sA).view(-1, unit)
        wBu[e] = _b1_unit_order(_b1_pack_codes(weights["w2"][e], rowsB), sB).view(-1, unit)
    mod = _cu_modules(["b1c6"])[0]
    q = torch.zeros(4, dtype=torch.int32, device=dev)
    _launch(mod.funcs["query_smem"], 1, 1, [ctypes.c_uint64(q.data_ptr())], 0, False, torch.cuda.current_stream())
    torch.cuda.synchronize()
    smem = (int(q[0]) + 127) // 128 * 128 + B1_NS * unit
    co = None
    if mod is not None:   # the cross-expert-order build for M <= B1C_MAX_M (same weights, its own scratch)
        cm = mod
        q2 = torch.zeros(4, dtype=torch.int32, device=dev)
        _launch(cm.funcs["query_smem"], 1, 1, [ctypes.c_uint64(q2.data_ptr())], 0, False, torch.cuda.current_stream())
        torch.cuda.synchronize()
        csmem = (int(q2[0]) + 127) // 128 * 128 + B1_NS * unit
        co = {"mod": cm, "func": cm.func("moe_bs1", csmem), "smem": csmem,
              "s0": torch.zeros(8 + 1024 + B1_EMAX, dtype=torch.int32, device=dev),
              "s1": torch.zeros(B1_EMAX + B1_EMAX * HID, dtype=torch.float32, device=dev),
              "s2": torch.zeros(B1_EMAX * HID, dtype=torch.bfloat16, device=dev)}
    cw0 = None
    if co is not None and sc6:   # (wgs-x) the same cross-expert-order kernel with George's PLE off, M >= B1W0_MIN_M
        wm = _cu_modules(["b1c6w0"])[0]
        q3 = torch.zeros(4, dtype=torch.int32, device=dev)
        _launch(wm.funcs["query_smem"], 1, 1, [ctypes.c_uint64(q3.data_ptr())], 0, False, torch.cuda.current_stream())
        torch.cuda.synchronize()
        wsmem = (int(q3[0]) + 127) // 128 * 128 + B1_NS * unit
        cw0 = {"mod": wm, "func": wm.func("moe_bs1", wsmem), "smem": wsmem,
               "s0": torch.zeros(8 + 1024 + B1_EMAX, dtype=torch.int32, device=dev),
               "s1": torch.zeros(B1_EMAX + B1_EMAX * HID, dtype=torch.float32, device=dev),
               "s2": torch.zeros(B1_EMAX * HID, dtype=torch.bfloat16, device=dev)}
    return {
        "co": co, "cw0": cw0, "sc6": sc6,
        "mod": mod, "wAu": wAu, "wBu": wBu, "n": n,
        "gsA": gsA, "gsB": gsB,   # (SC6: times 2^(base/8 - 8) per expert)
        "normw": weights["post_norm_w"].contiguous(),
        "func": mod.func("moe_bs1", smem), "smem": smem,
        # scratch: [0] int32 8 counters + doneA + ss1 (EMAX); [1] fp32 ss (EMAX) + ybuf; [2] bf16 inter
        "s0": torch.zeros(8 + 1024 + B1_EMAX, dtype=torch.int32, device=dev),
        "s1": torch.zeros(B1_EMAX + B1_EMAX * HID, dtype=torch.float32, device=dev),
        "s2": torch.zeros(B1_EMAX * HID, dtype=torch.bfloat16, device=dev),
        "nsm": torch.cuda.get_device_properties(dev).multi_processor_count,
    }


def _b1_kernel_fn(data, b):
    cfg = data["config"]
    x = data["hidden_states"].contiguous()
    M = x.shape[0]
    ids = data["topk_ids"]
    if ids.dtype != torch.int32:
        ids = ids.to(torch.int32)
    ids = ids.contiguous()
    tw = data["topk_weights"].float().contiguous()
    out = torch.empty((M, HID), dtype=torch.bfloat16, device=x.device)
    k = b["co"] if M <= B1C_MAX_M and b["co"] is not None else b
    if M <= B1C_MAX_M and M >= B1W0_MIN_M and b.get("cw0") is not None:
        k = b["cw0"]
    s0, s1 = k["s0"], k["s1"]
    p = _B1Params()
    p.wAu, p.wBu = b["wAu"].data_ptr(), b["wBu"].data_ptr()
    p.gsA, p.gsB, p.normw = b["gsA"].data_ptr(), b["gsB"].data_ptr(), b["normw"].data_ptr()
    p.x, p.ids, p.tw = x.data_ptr(), ids.data_ptr(), tw.data_ptr()
    p.ctr = s0.data_ptr()
    p.doneA = s0.data_ptr() + 8 * 4
    p.ss1 = s0.data_ptr() + (8 + 1024) * 4
    p.ss = s1.data_ptr()
    p.ybuf = s1.data_ptr() + B1_EMAX * 4
    p.inter = k["s2"].data_ptr()
    p.out = out.data_ptr()
    p.dbg = 0
    p.M, p.lo, p.nloc, p.zero = M, cfg["local_start"], cfg["local_count"], 0
    _launch(k["func"], b["nsm"], B1C_NTL if k is not b else B1_NTL, [p], k["smem"], False, torch.cuda.current_stream())
    return out


# ------------------------------------------------------------- moe_wgs (transcribed from the reference)
_WG_FIELDS = ("wA", "sA", "gsA", "wB", "sB", "gsB", "lut", "normw", "wAf", "wBf", "wAu", "wBu", "wAn", "wBn", "wAs", "wBs",
           "xA", "xB", "xready", "doneAs", "zero", "x", "topk_ids", "topk_w", "M", "lo", "nloc", "ctr", "doneA",
           "inter", "ybuf", "ss", "ss1", "out", "dbg")
_WG_INT_FIELDS = ("zero", "M", "lo", "nloc")





def _wg_launch(func, grid, block, argbuf, smem, stream):
    ptrs = (ctypes.c_void_p * 1)(ctypes.addressof(argbuf))
    cfg = cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid, 1, 1
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block, 1, 1
    cfg.sharedMemBytes = smem
    cfg.hStream = stream.cuda_stream
    cfg.attrs = []
    cfg.numAttrs = 0
    err, = cu.cuLaunchKernelEx(cfg, func, ctypes.addressof(ptrs), 0)
    if int(err) != 0:
        raise RuntimeError(f"cuLaunchKernelEx: {err}")


# ------------------------------------------------------------- weight packing (transcribed from the reference)


def _wg_stored_pos():
    """(register, upper-half, code-bit) -> source bit of the packed word (DQ7 layout)."""
    pos = {}
    for R in range(4):
        for up in range(2):
            outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}
            for b, o in outb.items():
                d = (0, 28, 22, 18 if b == 2 else 26)[R]
                pos[(R, up, b)] = (o + d) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_WG_POS = _wg_stored_pos()


def _wg_split_nibbles(codes, rows):
    c = codes.index_select(0, rows)
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1)
    return nib, c.shape[0]


def _wg_scatter_code_bits(word, code, reg, up):
    for b in range(4):
        word ^= ((code >> b) & 1) * _WG_S4_COL[(reg, up, b)]
    return word


def _wg_pack_codes_nat(codes, rows):
    """word (rb, w, c, g, t, s) holds k = 64c + 16s + 8q + 2t + e of rows g (h=0) / g+8 (h=1), natural mma k order."""
    nib, R = _wg_split_nibbles(codes, rows)
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)                     # rb, h, g, w, c, s, q, t, e
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)      # rb, w, c, g, t, s, h, q, e
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            word = _wg_scatter_code_bits(word, n[..., h, q, up], Rg, up)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _wg_copy(codes, sf, rows):
    """[256-row unit][stage (16)][warpgroup q (4)][9216 B]: codes [grp][warp][lane][4 words], then scales
    [grp][warp][g][j][h]."""
    wn = _wg_pack_codes_nat(codes, rows)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4)                                    # rb16, w8, c8, g, t, s
    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)   # rb16, k16 step (w8, c8, s), lane (g, t)
    w = w.view(nub, 4, 4, 16, 4, 4, 32)                               # ub, q, warp, st, grp, j, lane
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()                   # ub, st, q, grp, warp, lane, j
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows)                    # [R, 256]
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)                             # ub, q, warp, h, g, st, grp, j
    s = s.permute(0, 5, 1, 6, 2, 4, 7, 3).contiguous().view(nub, 16, 4, 1024)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


# ---- SC6: 6-bit block scales for moe_wgs (design/opt/sc6l/NOTES.md). Per expert and tensor, base = min(0x40, min byte
# rounded down to a multiple of 8) and field = byte - base must fit in 6 bits (checked on the actual weights; otherwise
# the whole WGS dispatch keeps the cand25 8-bit build). Per lane and stage the 32 fields of its 16 k16 steps (rows g,
# g+8) fill 6 words exactly: steps 0-7 in W0..W2, 8-15 in W3..W5; the kernel takes step i's pair from one view of
# (a, b, c) (a*16, a>>2, b*4, b>>6, c>>4, rotr(c,10), prmt(a,b,0x7341), prmt(c,b,0x6250)) as (view & 0x03F003F0) |
# 0x60006000, which for base 0x40 is cand25's bf16 scale (byte << 4) + 0x5C00 bit for bit; a lower base b is exact too
# (the decoded scale is 2^(8 - b/8) times cand25's, folded into the expert's fp32 global scale, a power of two).
def _wg6_place():
    M32 = 0xFFFFFFFF

    def prmt(x, y, sel):
        by = [(x >> (8 * k)) & 255 for k in range(4)] + [(y >> (8 * k)) & 255 for k in range(4)]
        return sum(by[(sel >> (4 * k)) & 7] << (8 * k) for k in range(4))
    views = [lambda a, b, c: (a * 16) & M32, lambda a, b, c: a >> 2, lambda a, b, c: (b * 4) & M32, lambda a, b, c: b >> 6,
             lambda a, b, c: c >> 4, lambda a, b, c: ((c >> 10) | (c << 22)) & M32,
             lambda a, b, c: prmt(a, b, 0x7341), lambda a, b, c: prmt(c, b, 0x6250)]
    place = {}  # (view, row h, field bit k) -> (word, bit)
    for i, v in enumerate(views):
        for w in range(3):
            for p in range(32):
                ws = [0, 0, 0]
                ws[w] = 1 << p
                r = v(*ws) & 0x03F003F0
                for h in range(2):
                    for k in range(6):
                        if r >> (4 + 16 * h + k) & 1:
                            place[(i, h, k)] = (w, p)
    assert len(place) == 96 and len(set(place.values())) == 96, "SC6 tiling"
    return place


_WG6_PLACE = _wg6_place()


def _wg6_base(sf):
    """6-bit base of one expert's scale tensor (a multiple of 8, at most 0x40), or None if a field would not fit."""
    b = sf.contiguous().view(torch.uint8)
    lo, hi = int(b.min()), int(b.max())
    base = min(0x40, lo & ~7)
    return base if hi - base <= 63 else None


def _wg6_copy(codes, sf, rows, base):
    """As _wg_copy (same 8 KB of codes per piece), with 768 B of scales: [warp][g][W0..W3] (512 B) + [warp][g][W4, W5]."""
    wn = _wg_pack_codes_nat(codes, rows)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4)
    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
    w = w.view(nub, 4, 4, 16, 4, 4, 32)
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows).to(torch.int64) - base   # [R, 256] fields 0..63
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)                                    # ub, q, warp, h, g, st, grp, j
    f = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 4, 8, 2, 8, 2)  # ub, st, q, warp, g, half, i, h
    words = torch.zeros(f.shape[:5] + (2, 3), dtype=torch.int64, device=f.device)
    for (i, h, k), (wd, p) in _WG6_PLACE.items():
        words[..., wd] |= ((f[..., i, h] >> k) & 1) << p
    words = words.view(nub, 16, 4, 4, 8, 6)
    words = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)
    r1 = words[..., 0:4].contiguous().view(torch.uint8).view(nub, 16, 4, 512)
    r2 = words[..., 4:6].contiguous().view(torch.uint8).view(nub, 16, 4, 256)
    return torch.cat([cb, r1, r2], dim=3).contiguous().view(-1)


def _wg_prmt_exact(*sfs):
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True


# ---------------------------------------------------------------------- setup
def _wg_prepare(weights):
    dev = weights["w13"].device
    st = {}
    lo, cnt = 0, weights["w13"].shape[0] if weights["w13"].shape[0] <= 32 else 32
    I = weights["w13"].shape[1] // 2
    H = weights["w2"].shape[1]
    assert I == HID and H == HID
    # the build uses the PRMT scale decode: exact only for positive normal e4m3 scale bytes; otherwise moe3 runs every M
    if not _wg_prmt_exact(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt]):
        return None
    rb = torch.arange(I // 8, device=dev)
    g = torch.arange(8, device=dev)
    rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
    rowsB = torch.arange(H, device=dev)
    gsA, gsB = weights["w13_gs"][lo:lo + cnt].contiguous(), weights["w2_gs"][lo:lo + cnt].contiguous()
    bA = [_wg6_base(weights["w13_sf"][e]) for e in range(lo, lo + cnt)]
    bB = [_wg6_base(weights["w2_sf"][e]) for e in range(lo, lo + cnt)]
    sc6 = all(b is not None for b in bA + bB)
    if not sc6:   # only the SC6 build is compiled: other weights run moe3 from WGS_M tokens
        return None
    if sc6:   # 6-bit scales; the decoded scale is 2^(8 - base/8) x the e4m3 value: fold 2^(base/8 - 8) into the global scale
        wAs = torch.cat([_wg6_copy(weights["w13"][e], weights["w13_sf"][e], rowsA, bA[e - lo]) for e in range(lo, lo + cnt)])
        wBs = torch.cat([_wg6_copy(weights["w2"][e], weights["w2_sf"][e], rowsB, bB[e - lo]) for e in range(lo, lo + cnt)])
        fA = torch.tensor([2.0 ** (b // 8 - 8) for b in bA], dtype=torch.float32, device=dev)
        fB = torch.tensor([2.0 ** (b // 8 - 8) for b in bB], dtype=torch.float32, device=dev)
        gsA = (gsA.float() * fA.view((-1,) + (1,) * (gsA.dim() - 1))).to(gsA.dtype).contiguous()
        gsB = (gsB.float() * fB.view((-1,) + (1,) * (gsB.dim() - 1))).to(gsB.dtype).contiguous()
    m = _cu_modules(["wgs6"])[0]
    q = torch.zeros(64, dtype=torch.int64, device=dev)
    _wg_launch(m.func("wgs_query"), 1, 1, ctypes.c_uint64(q.data_ptr()), 0, torch.cuda.current_stream())
    torch.cuda.synchronize()
    q = q.cpu().tolist()
    psize, smem, ntl, emax, xrows, fixf, hd = q[:7]
    assert hd == HID and emax == WG_CHUNK_TOKENS * TOPK
    offs = dict(zip(_WG_FIELDS, q[16:16 + len(_WG_FIELDS)]))
    st.update({
        "mod": m, "lo": lo, "cnt": cnt, "wAs": wAs, "wBs": wBs, "sc6": sc6,
        "gsA": gsA, "gsB": gsB,
        "normw": weights["post_norm_w"].contiguous(),
        "lut": torch.zeros(256, dtype=torch.int32, device=dev),
        "s0": torch.zeros(8 + 1024 + emax, dtype=torch.int32, device=dev),
        "s1": torch.zeros(emax + emax * HID + fixf, dtype=torch.float32, device=dev),
        "s2": torch.zeros((emax + 2 * xrows) * HID, dtype=torch.bfloat16, device=dev),
        "psize": psize, "smem": smem, "ntl": ntl, "emax": emax, "xrows": xrows, "fixf": fixf, "offs": offs,
        "main": m.func("okc::moe_fused<true>", smem),
        "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
    })
    return st


def _wg_params(st, x, ids, tw, out, lo, nloc):
    buf = (ctypes.c_char * st["psize"])()
    o = st["offs"]
    ib = st["s0"].data_ptr()
    ss = st["s1"].data_ptr()
    emax, xrows = st["emax"], st["xrows"]
    ybuf = ss + 4 * emax
    inter = st["s2"].data_ptr()
    xA = inter + 2 * emax * HID
    xB = xA + 2 * xrows * HID
    slots, fixw = 160, 4096
    doneAs = ybuf + 4 * (emax * HID + 2 * slots * 4 * fixw) + 4 * (2 * slots * 4)
    ptr = dict(wA=st["wAs"], sA=st["wAs"], gsA=st["gsA"], wB=st["wBs"], sB=st["wBs"], gsB=st["gsB"], lut=st["lut"],
               normw=st["normw"], wAf=st["wAs"], wBf=st["wBs"], wAu=st["wAs"], wBu=st["wBs"], wAn=st["wAs"],
               wBn=st["wBs"], wAs=st["wAs"], wBs=st["wBs"], x=x, topk_ids=ids, topk_w=tw, out=out)
    vals = {k: v.data_ptr() for k, v in ptr.items()}
    vals.update(xA=xA, xB=xB, xready=ib + 4 * (8 + 512), doneAs=doneAs, ctr=ib, doneA=ib + 4 * 8, inter=inter,
                ybuf=ybuf, ss=ss, ss1=ib + 4 * (8 + 1024), dbg=0)
    for k, v in vals.items():
        ctypes.c_uint64.from_buffer(buf, o[k]).value = v
    for k, v in (("zero", 0), ("M", x.shape[0]), ("lo", lo), ("nloc", nloc)):
        ctypes.c_int32.from_buffer(buf, o[k]).value = v
    return buf


def _wg_kernel_fn(data, st, x, M):
    ids = data["topk_ids"].to(torch.int32).contiguous()
    if ids.data_ptr() & 15:
        ids = ids.clone()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    out = torch.empty((M, HID), dtype=torch.bfloat16, device=x.device)
    stream = torch.cuda.current_stream()
    for m0 in range(0, M, WG_CHUNK_TOKENS):
        m1 = min(M, m0 + WG_CHUNK_TOKENS)
        ids_c = ids[m0:m1]
        if ids_c.data_ptr() & 15:
            ids_c = ids_c.clone()
        buf = _wg_params(st, x[m0:m1], ids_c, tw[m0:m1], out[m0:m1], st["lo"], st["cnt"])
        _wg_launch(st["main"], st["grid"], st["ntl"], buf, st["smem"], stream)
    return out


# ------------------------------------------------------------------------------------- moe_mid (the reference's MID)
# ------------------------------------------------------------------------------------- mx (booth-algo moe-rw)
MX_MIN_M, MX_MAX_M = 9, 32  # these M run the mx kernel (SC6 weights; others fall back to moe3)
_MX_FIELDS = ("wAu", "wBu", "gsA", "gsB", "normw", "x", "ids", "tw", "ctr", "doneA", "pool", "inter", "ybuf", "ss0",
              "ss1", "out", "dbg")


class _MXParams(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint64) for n in _MX_FIELDS] + [(n, ctypes.c_int32) for n in ("M", "lo", "nloc", "zero")]


def _mx_prepare(weights, b1):
    """mx reads moe_bs1's SC6 unit copies (wAu / wBu, folded global scales), so SC6 weights only."""
    if b1 is None or not b1.get("sc6") or b1["n"] != B1_LOCAL or b1.get("co") is None:
        return None
    dev = weights["w13"].device
    mod = _cu_modules(["mx"])[0]
    q = torch.zeros(8, dtype=torch.int64, device=dev)
    _launch(mod.funcs["mx_query"], 1, 1, [ctypes.c_uint64(q.data_ptr())], 0, False, torch.cuda.current_stream())
    torch.cuda.synchronize()
    q = q.cpu().tolist()
    smem, ntl, emax, jmax = q[1], q[2], q[3], q[4]
    ssp = max(1, q[5])  # sum-of-squares floats per route
    return {"mod": mod, "func": mod.func("mx_moe", smem), "smem": smem, "ntl": ntl, "b1": b1, "ssp": ssp,
            "ctr": torch.zeros(8, dtype=torch.int32, device=dev),
            "doneA": torch.zeros(jmax, dtype=torch.int32, device=dev),
            "pool": torch.zeros(2, dtype=torch.int32, device=dev),
            "inter": torch.zeros(emax * HID, dtype=torch.bfloat16, device=dev),
            "ybuf": torch.zeros(emax * HID, dtype=torch.float32, device=dev),
            "ss": torch.zeros(2 * emax * ssp, dtype=torch.float32, device=dev), "emax": emax, "ssp": ssp,
            "grid": torch.cuda.get_device_properties(dev).multi_processor_count}


def _mx_kernel_fn(data, st, x, M):
    cfg = data["config"]
    ids = data["topk_ids"]
    if ids.dtype != torch.int32:
        ids = ids.to(torch.int32)
    ids = ids.contiguous()
    tw = data["topk_weights"].float().contiguous()
    out = torch.empty((M, HID), dtype=torch.bfloat16, device=x.device)
    b = st["b1"]
    p = _MXParams()
    p.wAu, p.wBu = b["wAu"].data_ptr(), b["wBu"].data_ptr()
    p.gsA, p.gsB, p.normw = b["gsA"].data_ptr(), b["gsB"].data_ptr(), b["normw"].data_ptr()
    p.x, p.ids, p.tw = x.data_ptr(), ids.data_ptr(), tw.data_ptr()
    p.ctr, p.doneA, p.pool = st["ctr"].data_ptr(), st["doneA"].data_ptr(), st["pool"].data_ptr()
    p.inter, p.ybuf = st["inter"].data_ptr(), st["ybuf"].data_ptr()
    p.ss0, p.ss1 = st["ss"].data_ptr(), st["ss"].data_ptr() + 4 * st["emax"] * st["ssp"]
    p.out, p.dbg = out.data_ptr(), 0
    p.M, p.lo, p.nloc, p.zero = M, cfg["local_start"], cfg["local_count"], 0
    _launch(st["func"], st["grid"], st["ntl"], [p], st["smem"], False, torch.cuda.current_stream())
    return out


# ---------------------------------------------------------------- d1m: the M = 1 route (booth-algo's own CUDA)
# d1m (booth-algo workers d1-moe / moe-rw, the decode layer's T = 1 expert kernel since stack6, here with the board's
# inputs: no PDL predecessor, no split tail) reads moe_bs1co's SC6 unit copies and folded global scales (b1 below) and
# replaces moe_bs1co at M = 1: a phase-A work pool claimed at run time instead of a static split, and each phase-B warp
# waits only on its own tagged 256-value slice of the SwiGLU rows (no per-expert doneA hand-off). Its arithmetic is
# moe_bs1co's at M = 1, operation for operation (see the credits at the top of the CUDA text: the unit layout, s4 decode
# and SC6 fields are George Wu's; the per-warp K split and mma.sync with the weights as the A operand derive from
# vjeux/okc-2026, Copyright Christopher Chedeau, Apache License 2.0).
_D1M_SRC = r'''// d1m v12: decode-1 routed-experts kernel for one token (M = 1), booth-algo worker d1-moe, 2026-10-31.
// moe-rw (2026-11-02): D1_QS (units land in K parts with their own barriers) and the D1_XL timing arm; all off =
// tail16's src/d1m_cb.cu (e1d63c1c).
//
// Credits. The weight-unit layout this kernel streams (per 16-row block: 32 KB of s4-precoded E2M1 codes, then 3 KB of
// 6-bit block-scale fields), the s4 code decode (dq4) and the 6-bit scale-field decode (sc6_pair) are George Wu's (team
// GeorgeWu1204), moe_bs1co.cu @ 2f54c28 (quettaflop/muse-challenge, branch george/muse_moe_w4a16); his kernel is in turn
// a port of the TINY skinny path of vjeux/okc-2026 f35a41e muse_moe_w4a16.py (Copyright Christopher Chedeau,
// Apache-2.0): the per-warp K split of a 16-row unit and mma.sync m16n8k16 with the weights as the A operand. Our code:
// the start sequence (expert ids read speculatively at CTA landing, validated after the PDL wait, a discarded pass and a
// rerun on a mismatch), the dedicated producer warp, the phase-A work pool (a claim warp takes units from one global
// counter, so CTAs that land late or stream slowly take fewer), the phase-B slice stager, fence-free tagged hand-offs,
// the deterministic per-CTA sum-of-squares slots and the barrier-free final combine.
//
// Arithmetic is George's bs1co at M = 1, operation for operation: FP32 MMA accumulation in the same four chains and the
// same chain sum, the 16 warp partials summed in warp order, SwiGLU rounded to BF16 (inter), FP32 expert outputs
// y = sum * (gs * 2^62) * (1 + post_norm_w), per-unit sums of squares in his butterfly order, the final weighted sum in
// route-slot order with one BF16 rounding. Only the cross-CTA order of the sum of squares differs (a fixed order, so
// launches are bitwise reproducible). Which CTA computes a phase-A unit does not change any value.
//
// Warps: 0..15 compute, 16 producer (ring), 17 epilogue, 18 claim (phase-A pool), 19 stager (phase-B slices).
// Unit sequence of a CTA: KS static phase-A units (c, c + G, ...), then pool units in claim order, then its phase-B
// units (jobs in order, each over the CTA's 1-2 output row blocks), then an end mark. The producer writes each unit's
// info word (uinfo) before its copy; the compute warps and the epilogue read it after their barriers.
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short bf16_t;

#ifndef D1_NS
#define D1_NS 3          // ring slots (35,840 B each)
#endif
#ifndef D1_NRB
#define D1_NRB 4         // partial-sum buffers between the compute warps and the epilogue warp
#endif
#ifndef D1_L2HW
#define D1_L2HW 1        // weight-unit TMA loads with an L2 evict_first policy (George's L2HW)
#endif
#ifndef D1_KS
#define D1_KS D1_NS      // static phase-A units per CTA (strided), before the pool
#endif
#ifndef D1_CB
#define D1_CB 2          // phase-A units per claim (one atomic)
#endif
#ifndef D1_CBEND
#define D1_CBEND 0       // tail16: > 0 = once fewer than D1_CBEND * G / 4 pool units remain after a claim, the claim warp
#endif                   //    claims ONE unit per atomic (a rerun replays the 1-unit claims as such); 0 = CB always
#ifndef D1_CBCTL
#define D1_CBCTL 0        // tail16 dev control: 1 = the threshold from gridDim.z (= 1) instead of gridDim.x: same SASS
#endif                   //    shape, the switch never fires before the last unit
#ifndef D1_CBALL
#define D1_CBALL 0        // tail16 test only (with D1_CBEND): 1 = every claim of one unit (with D1_FORCE_MISS, the
#endif                   //    rerun replays recorded 1-unit claims on every CTA)
#ifndef D1_CLEND
#define D1_CLEND 0       // tail16: with D1_CBEND, > 0 = the claim threshold CL in that tail (0 = CL)
#endif
#ifndef D1_CL
#define D1_CL 2          // the claim warp claims again once the queue holds at most this many units
#endif
#ifndef D1_SSLEEP
#define D1_SSLEEP 256    // ns between re-reads of a phase-B slice whose tags are not all this launch's yet (stager)
#endif
#ifndef D1_TRIG
#define D1_TRIG 1        // 1: epilogue after its last unit; 3: every warp once its streaming part is over (epilogue at
#endif                   //    its first phase-B unit); 5: the idle stager warp right after a PDL wait; 0: none
#ifndef D1_FORCE_MISS
#define D1_FORCE_MISS 0  // test only: a wrong speculative mask (exercises the discard-and-rerun pass)
#endif
#ifndef D1_YBUF
#define D1_YBUF 0        // test only: also store the expert outputs to ybuf (to compare them with gm_bs1's)
#endif
#ifndef D1_KPRE
#define D1_KPRE 1        // ring units issued before the compute warps request the token row
#endif
#ifndef D1_FSLEEP
#define D1_FSLEEP 128    // ns between re-reads of the sum-of-squares slots in the final combine
#endif
#ifndef D1_STAGER
#define D1_STAGER 0      // 1: a stager warp pre-loads each phase-B job's SwiGLU slice into smem, chunk by chunk (slow);
#endif                   // 2: the same with the whole slice in flight at once (cp.async), from the moment the pool is
                         //    exhausted; 0: every compute warp loads its own K slice at the job switch, as v11
#ifndef D1_PF
#define D1_PF 0          // phase-B slices requested ahead: job 0's once the producer has queued its last phase-A unit,
#endif                   //    job j + 1's at the switch to job j (0: each slice loaded at its switch)
#ifndef D1_EARLY
#define D1_EARLY 0       // ring units issued before the pooler-tag poll (use_ptag)
#endif
#ifndef D1_BSMEM
#define D1_BSMEM 1       // phase-B fragments rebuilt through the warp's own 512-B region of S.xs (one STS.128 + 8 LDS.128)
#endif                   //    instead of 32 shuffles per job switch (S.xs, the token row, is not read again in phase B)
#ifndef D1_TSLEEP
#define D1_TSLEEP 128    // ns between re-reads of a phase-B slice whose tags are not all this launch's yet (no stager)
#endif
#ifndef D1_PSLEEP2
#define D1_PSLEEP2 256   // ns between polls of c12's pooled-row tags (use_ptag)
#endif
#ifndef D1_RPTAG
#define D1_RPTAG 0       // use_ptag: 1 = a rerun (stale speculative ids) rebuilds the token row from c12's tagged pooled rows
#endif                   //    (x_from_pooled, the confirmed tag) instead of reading x: c12 may skip its own norm (DD5b L2)
#ifndef D1_SEARLY
#define D1_SEARLY 0      // use_ptag: 1 = the producer arrives at BAR_SETUP right after BAR_CLM (the compute warps' pooled-row
#endif                   //    poll and norm then overlap its EARLY issue, pooler-tag poll and KPRE issue; ncu-ctl DD5b L1);
                         //    2 = also: the compute warps read the call counter themselves and build the token row at
                         //    landing, before BAR_SETUP (the epilogue verifies their tag too)

#ifndef D1_QS
#define D1_QS 0          // moe-rw: > 0 = each weight unit lands in D1_QS K parts (2 or 4), each with its own full barrier per
#endif                   //    ring slot (part 0 also carries the unit's 3 KB of scale fields); compute warp w waits for part 0
                         //    and its own part w / (NW / D1_QS) only, so a unit's compute overlaps the unit's own landing
#ifndef D1_CSPIN
#define D1_CSPIN 0       // moe-rw: > 0 = ns the claim warp sleeps per re-read while its queue is full (0: busy re-read)
#endif
#ifndef D1_PSPIN
#define D1_PSPIN 0       // moe-rw: > 0 = ns the producer sleeps per re-read of an empty claim queue (0: busy re-read)
#endif
#ifndef D1_SPF
#define D1_SPF 0         // moe-rw: phase-B slices staged ahead in smem by cp.async (no registers held across units), checked
#endif                   //    at the job switch (stale words: the usual polled load): job 0's once the producer has queued
                         //    the CTA's last phase-A unit; job j + 1's at the switch to job j (1) or at the start of job j's
                         //    last unit (2)
#ifndef D1_RT
#define D1_RT 0          // moe-rw: 1 = partials stored row-major (row, warp; row stride 20 floats: conflict-free stores) so the
#endif                   //    epilogue reads a row's 16 warp partials with 4 LDS.128 (same summation order); 2 = also no
                         //    S.yv store in split mode (only finish() reads it)
#ifndef D1_EPAD
#define D1_EPAD 0        // moe-rw timing probe: > 0 = the epilogue warp issues this many extra dependent ALU instructions per
#endif                   //    unit (results unchanged): does SMSP 1's side load set the pace?
#ifndef D1_CPAD
#define D1_CPAD 0        // moe-rw timing probe: > 0 = each compute warp issues ~this many extra dependent ALU instructions per
#endif                   //    unit (results unchanged): the compute loop's sensitivity to its instruction count
#ifndef D1_DQW
#define D1_DQW 0         // moe-rw: 1 = dq4's two rotates as 32x32->64 multiplies by opaque 2^30 / 2^26 (IMAD.WIDE on the FMA
#endif                   //    pipe; the OR of the halves, folded into the mask LOP3) instead of SHF.R.W on the INT pipe
#ifndef D1_EXF
#define D1_EXF 0         // moe-rw: 1 = the SwiGLU exp as ex2.approx.ftz of the same product (__expf's denormal-range fix-up
#endif                   //    only changes results below 2^-126, where 1 + e rounds to 1 either way: bitwise identical h)
#ifndef D1_U3
#define D1_U3 0          // moe-rw: 1 = the compute warps' unit loop unrolled by 3 with NS = NRB = 3, so each step's ring slot,
#endif                   //    partial buffer and their addresses are constants and one parity serves both (a rerun's first
                         //    steps until q % 3 == 0 use the same body with run-time indices)
#ifndef D1_XL
#define D1_XL 0          // moe-rw timing arm (wrong results): 1 = the compute warps skip the dequant / MMA of the CTA's last
#endif                   //    phase-B unit (zero partials): the bound of any faster last-unit compute
#ifndef D1_LOTC
#define D1_LOTC 0        // draw-d1m: 1..23 = read the four slot chunks in permutation LOTC_PERM[D1_LOTC % 24] (a
#endif                   //    ptxas-schedule lever: only the order of independent operand loads changes; no numeric change)

namespace d1 {

constexpr int NS = D1_NS, NRB = D1_NRB, KS = D1_KS, CB = D1_CB, CL = D1_CL;
constexpr int CQN = 8;                          // claim queue slots (>= CL + CB)
constexpr int NW = 16, NCH = 4;                 // compute warps; 64-K chunks per warp in a unit
// the 24 orders of the four chunk indices, 4 bits per position (position i in bits 4i..4i+1); perm 0 is the identity
constexpr u32 LOTC_PERM[24] = {
    0x3210u, 0x2310u, 0x3120u, 0x1320u, 0x2130u, 0x1230u, 0x3201u, 0x2301u, 0x3021u, 0x0321u, 0x2031u, 0x0231u,
    0x3102u, 0x1302u, 0x3012u, 0x0312u, 0x1032u, 0x0132u, 0x2103u, 0x1203u, 0x2013u, 0x0213u, 0x1023u, 0x0123u};
constexpr int W_PROD = NW, W_EPI = NW + 1, W_CLM = NW + 2, W_STG = NW + 3;
constexpr int NTHR = (NW + 4) * 32;             // 640
constexpr int N_SETUP = (NW + 2) * 32;          // compute + producer + epilogue
constexpr int HD = 4096, ID = 4096, RB_A = 512, RB_B = 256;
constexpr int UNIT_CODES = 32768, UNIT_BYTES = 35840;
constexpr float TWO62 = 4.611686018427388e18f;
constexpr int CTL_GEN = 1, CTL_POOL = 2;        // ctl int32 words: [1] launch generation, [2..3] phase-A pool (u64)
constexpr int BAR_SETUP = 1, BAR_END = 2, BAR_CLM = 3, BAR_SETUP2 = 4, BAR_X = 5, BAR_NORM = 6;
constexpr u32 I_B = 1u << 20, I_END = 1u << 21; // unit info: row block (bits 0..8), job (16..18), phase B, end of pass
constexpr int CLMAX = 64;                       // recorded claims (replayed by a rerun)
constexpr int SENT = 8191;                      // queue value: the pool is exhausted
static_assert(CQN >= CL + CB, "claim queue too small");

struct Params {
  const unsigned char* wAu;   // [nloc][512][35840] unit-order w13 (gate rows 8rb..8rb+7, up rows I+8rb..)
  const unsigned char* wBu;   // [nloc][256][35840] unit-order w2
  const float* gsA;           // [nloc] global scales (SC6-folded)
  const float* gsB;
  const bf16_t* normw;        // [HD] post_norm_w
  const bf16_t* x;            // [1, HD] the token row (in the layer: c12's xm, read after the PDL wait)
  const int* ids;             // [1, 8] expert ids (in the layer: c12's local ids, lo 0 / nloc 32)
  const float* tw;            // [1, 8] route weights
  int* ctl;                   // [1] launch generation, [2..3] the phase-A pool: u64 (launch tag << 32 | units claimed)
  u64* inter;                 // [8][ID / 2] SwiGLU rows as tagged words: (generation + 1) << 32 | bf16x2 pair
  float* ybuf;                // [8][HD] (D1_YBUF test builds only)
  u64* ssp;                   // [8][gridDim] per-CTA partial sums of squares as tagged words: tag << 32 | f32 bits
  bf16_t* out;                // [1, HD]
  u64* dbg;                   // per-CTA timeline (D1_DEBUG builds), 32 words per CTA
  int lo, nloc;
  u32 zero;
  int spec_check;             // 1: x / ids are a PDL predecessor's outputs: the ids read at landing is checked after the wait
  int late;                   // (unused since v12)
  int use_ptag;               // 1: the token row is computed here from c12's tagged pooled rows (no wait for c12's norm)
  const unsigned* ptag;       // [HD] c12's pooled rows, tag << 16 | bf16
  const unsigned* pctr;       // c12's join counters (int64 [4]; word 0 = low half of join 1's: (calls) * G)
  const bf16_t* pgain;        // [HD] the pre-expert norm gain (BF16, as c12's norm uses it)
  int split;                  // 1: split tail (SPLIT_TAIL.md): FP32 rows to ybuf, FP32 ss partials to ssp, no final
                              //    combine here (the follower does it after its wait); tags from the call counter
};

struct Smem {
  u64 full[NS], empty[NS], pfull[NRB], pempty[NRB];
  u64 bsready[2], bsfree[2];  // phase-B slice buffers: stager -> compute warps, compute warps -> stager
  u64 cbar;                   // post_norm_w bulk copy
#if D1_RT
  __align__(16) float red[NRB][16][20];   // moe-rw: [buffer][row][warp] (stride 20)
#else
  float red[NRB][NW][16];
#endif
  float ssj[8];
  float yv[8][2][16];         // this CTA's expert outputs: job, row block (of its 1-2), row
  int seg[8];                 // [4], [5]: the CTA's phase-B row blocks [rb0, rb1)
  int jexp[8];                // job -> local expert
  int n, mask, maskv, total;  // jobs, expert mask, mask after the wait, phase-A units (n * 512)
  int spec;                   // 0 pending, 1 speculation confirmed, 2 mismatch (discard pass, then rerun)
  int gen, replay, nrep, ncl, qend, qrun;
  int bnear;                  // the producer has queued the CTA's last phase-A unit (phase B is at most NS units away)
  int sids[8];                // route slots' expert ids / weights, read after the PDL wait (for the final pass)
  float stw[8];
  float gsA[32], gsB[32];     // per local expert: global scale * 2^62, loaded at landing
  u32 tag;                    // this launch's tag (generation + 1; split: 0x80000000 | call counter); also the pool epoch
  u32 ctag;                   // split: the tag from the counter as read after the wait (a rerun uses it)
  u32 ptagv;                  // use_ptag: the pooled-row tag of this call (from c12's join-1 counter)
#if D1_SEARLY == 2
  u32 ptagc;                  // the tag the compute warps built the token row with (their own counter read)
#endif
  u32 uinfo[16];              // unit info by sequence number & 15
  int cq[CQN];                // claim queue: (entry + 1) << 13 | pool index (SENT: exhausted)
  int cq_c;                   // entries the producer has taken
  int ncla;                   // (debug) phase-A units this CTA took from the pool
  unsigned short clist[CLMAX];   // claimed batch bases (first pass), replayed by a rerun
  float pss[NW];
  __align__(16) bf16_t nw[HD];   // post_norm_w, loaded at landing (one 8 KB bulk copy, before any weight unit)
  __align__(16) bf16_t xs[HD];   // use_ptag: the token row computed from c12's pooled rows
  __align__(16) u32 bsl[2][ID / 2];   // phase-B slices (SwiGLU rows of one job as bf16x2 words, tags stripped)
#if D1_STAGER == 2
  __align__(16) u64 braw[ID / 2];     // stager 2: one job's tagged words as fetched (cp.async)
#endif
#if D1_QS
  u64 fq[NS][D1_QS];          // moe-rw: per ring slot, one full barrier per K part
#endif
#if D1_SPF
  __align__(16) u64 spf[NW][128];   // moe-rw: per compute warp, its K slice of the next phase-B job as fetched (tagged)
#endif
};

// D1_DEBUG timeline slots (globaltimer ns, per CTA): 27 start, 0 producer entry, 1 work list, 28 pooler done (use_ptag),
// 2 first ring units issued, 3 validated (epilogue), 25 token row ready, 4 compute start, 13 first unit landed,
// 6 first partial at the epilogue, 7 first commit, 16 last A unit landed, 14 first B unit landed, 15 last B unit
// landed, 17 pool exhausted (producer), 18 last slice staged, 10 epilogue done, 26 sum-of-squares slots polled,
// 12 output written; 29: A units of this CTA (count), 30: pool units taken (count)
#ifdef D1_DEBUG
#define DBGS(k) do { if (p.dbg) { u64 t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); p.dbg[blockIdx.x * 32 + (k)] = t_; } } while (0)
#define DBGV(k, v) do { if (p.dbg) p.dbg[blockIdx.x * 32 + (k)] = (u64)(v); } while (0)
#else
#define DBGS(k) do { } while (0)
#define DBGV(k, v) do { } while (0)
#endif
#if defined(D1_DEBUG) && defined(D1_DBG2)   // moe-rw: second bank (64 words per CTA after the 32-word bank): end chain
#define DBG2(k) do { if (p.dbg) { u64 t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); p.dbg[gridDim.x * 32 + blockIdx.x * 64 + (k)] = t_; } } while (0)
#else
#define DBG2(k) do { } while (0)
#endif
#if defined(D1_DEBUG) && defined(D1_DBG4)   // moe-rw: fourth bank (64 words per CTA after bank 3): accumulated wait cycles
#define DBG4V(k, v) do { if (p.dbg) p.dbg[gridDim.x * 160 + blockIdx.x * 64 + (k)] = (u64)(v); } while (0)
#define D4CLK(x) x = clock64()
#else
#define DBG4V(k, v) do { } while (0)
#define D4CLK(x) do { } while (0)
#endif
#if defined(D1_DEBUG) && defined(D1_DBG3)   // moe-rw: third bank (64 words per CTA after bank 2): the last job's slice load
#define DBG3(k) do { if (p.dbg) { u64 t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); p.dbg[gridDim.x * 96 + blockIdx.x * 64 + (k)] = t_; } } while (0)
#define DBG3V(k, v) do { if (p.dbg) p.dbg[gridDim.x * 96 + blockIdx.x * 64 + (k)] = (u64)(v); } while (0)
#else
#define DBG3(k) do { } while (0)
#define DBG3V(k, v) do { } while (0)
#endif

__device__ __forceinline__ u32 smem_u32(const void* ptr) { return (u32)__cvta_generic_to_shared(ptr); }
__device__ __forceinline__ void mbar_init(u64* b, int cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(b)), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mbar_inval(u64* b) {
  asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_arrive(u64* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(u64* b, u32 parity) {
  asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n"
               ::"r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ bool mbar_try(u64* b, u32 parity) {
  u32 ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(smem_u32(b)), "r"(parity) : "memory");
  return ok != 0;
}
__device__ __forceinline__ void tma_unit(unsigned char* dst, const unsigned char* src, u64* bar) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
#if D1_L2HW
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)), "l"(0x12F0000000000000ull) : "memory");
#else
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) : "memory");
#endif
}
#if D1_QS
static_assert(D1_QS == 2 || D1_QS == 4, "D1_QS: 2 or 4 parts");
__device__ __forceinline__ void tma_part(unsigned char* dst, const unsigned char* src, u32 bytes, u64* bar) {
#if D1_L2HW
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(0x12F0000000000000ull) : "memory");
#else
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
#endif
}
// one unit as D1_QS + 1 bulk copies in this order: the 3 KB of scale fields and code part 0 (barrier 0), then code part k
// (barrier k); code part k = the 32 KB / D1_QS of compute warps k * NW / D1_QS .. (each warp's 2 KB are contiguous)
__device__ __forceinline__ void tma_unit_q(unsigned char* dst, const unsigned char* src, u64* bars) {
  constexpr u32 PB = UNIT_CODES / D1_QS, SB = UNIT_BYTES - UNIT_CODES;
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bars)), "r"(PB + SB) : "memory");
  tma_part(dst + UNIT_CODES, src + UNIT_CODES, SB, bars);
  tma_part(dst, src, PB, bars);
#pragma unroll
  for (int k = 1; k < D1_QS; ++k) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bars + k)), "r"(PB) : "memory");
    tma_part(dst + k * PB, src + k * PB, PB, bars + k);
  }
}
#endif
__device__ __forceinline__ int ld_weak(const int* a) {   // one-shot reads at landing (L2)
  int v;
  asm volatile("ld.global.cg.b32 %0, [%1];\n" : "=r"(v) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ int ld_rlx(const int* a) {    // poll reads (relaxed: never folded out of a loop)
  int v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint4 ld_rlx4(const void* a) {
  uint4 v;
  asm volatile("ld.relaxed.gpu.global.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ void ld_rlx2(const u64* a, u64& x, u64& y) {
  asm volatile("ld.relaxed.gpu.global.v2.b64 {%0, %1}, [%2];\n" : "=l"(x), "=l"(y) : "l"(a) : "memory");
}
__device__ __forceinline__ int lds_volatile(const int* a) {
  int v;
  asm volatile("ld.volatile.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(a)) : "memory");
  return v;
}
#if D1_SPF
__device__ __forceinline__ void ld_shared2(const u64* a, u64& x, u64& y) {
  asm volatile("ld.shared.v2.u64 {%0, %1}, [%2];\n" : "=l"(x), "=l"(y) : "r"(smem_u32(a)) : "memory");
}
#endif
__device__ __forceinline__ void sts_volatile(int* a, int v) {
  asm volatile("st.volatile.shared.b32 [%0], %1;\n" ::"r"(smem_u32(a)), "r"(v) : "memory");
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
__device__ __forceinline__ u32 bmul2(u32 a, u32 b) {
  u32 r;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// George Wu's s4 precode decode: one 32-bit word (8 E2M1 codes) -> the 4 bf16x2 A-fragment registers (unscaled)
__device__ __forceinline__ void dq4(u32 q, u32& r0, u32& r1, u32& r2, u32& r3) {
  constexpr u32 M = 0x81C081C0u;
  u32 q2, q6;
  asm("shf.r.wrap.b32 %0, %1, %1, 2;" : "=r"(q2) : "r"(q));
  asm("shf.r.wrap.b32 %0, %1, %1, 6;" : "=r"(q6) : "r"(q));
  r0 = q2 & M;
  r1 = q6 & M;
  r2 = (q << 4) & M;
  r3 = (q ^ (q << 8)) & M;
}
#if D1_DQW
// the same four registers; rot(q, 2) = lo | hi of q * 2^30 and rot(q, 6) = lo | hi of q * 2^26 (m30 / m26 opaque, so
// ptxas keeps the multiplies: IMAD.WIDE.U32 runs on the FMA pipe, the INT pipe keeps only the four mask LOP3s)
__device__ __forceinline__ void dq4w(u32 q, u32 m30, u32 m26, u32& r0, u32& r1, u32& r2, u32& r3) {
  constexpr u32 M = 0x81C081C0u;
  u32 l2, h2, l6, h6;
  asm("{\n .reg .u64 t;\n mul.wide.u32 t, %2, %3;\n mov.b64 {%0, %1}, t;\n}" : "=r"(l2), "=r"(h2) : "r"(q), "r"(m30));
  asm("{\n .reg .u64 t;\n mul.wide.u32 t, %2, %3;\n mov.b64 {%0, %1}, t;\n}" : "=r"(l6), "=r"(h6) : "r"(q), "r"(m26));
  r0 = (l2 | h2) & M;
  r1 = (l6 | h6) & M;
  r2 = (q << 4) & M;
  r3 = (q ^ (q << 8)) & M;
}
#endif
// George Wu's 6-bit scale fields: chunk c's (row g, row g + 8) pair from the lane's word W and half H, as one bf16x2
__device__ __forceinline__ u32 sc6_pair(u32 W, u32 H, int c, u32 C) {
  constexpr u32 SC6M = 0x03F003F0u;
  if (c == 0) return ((W << 4) & SC6M) | C;
  if (c == 1) return ((W >> 2) & SC6M) | C;
  if (c == 2) return (__byte_perm(W, H, 0x5341u) & SC6M) | C;
  return ((__byte_perm(H, 0u, 0x0100u) << 2) & SC6M) | C;
}
__device__ __forceinline__ u32 bf2_lo(u32 s) {
  u32 r;
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {l, l};\n}" : "=r"(r) : "r"(s));
  return r;
}
__device__ __forceinline__ u32 bf2_hi(u32 s) {
  u32 r;
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {h, h};\n}" : "=r"(r) : "r"(s));
  return r;
}
__device__ __forceinline__ bf16_t f2bf(float f) { bf16_t r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
__device__ __forceinline__ float bf2f(bf16_t h) { return __uint_as_float((u32)h << 16); }
__device__ __forceinline__ u32 f2bf2(float lo, float hi) {
  u32 r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

extern __shared__ __align__(128) unsigned char smem_raw[];
__device__ __forceinline__ unsigned char* ring_base() { return smem_raw + ((sizeof(Smem) + 127) / 128) * 128; }

// the CTA's jobs for a local-expert mask (M = 1: job j = the j-th touched expert, in expert order); phase B: the CTA
// owns the same output row blocks [rb0, rb1) of every job (1 or 2 of 256), so its final rows need no other CTA's outputs
__device__ void make_work(Smem& S, u32 mask) {
  const int G = gridDim.x, c = blockIdx.x;
  while (__popc(mask) > 8) mask &= mask - 1u;   // (8 route slots: never more than 8 jobs)
  S.n = __popc(mask);
  S.mask = (int)mask;
  S.total = S.n * RB_A;
  S.seg[4] = (RB_B * c) / G;
  S.seg[5] = (RB_B * (c + 1)) / G;
  u32 m = mask;
  for (int j = 0; j < 8; ++j) {
    S.jexp[j] = m ? __ffs(m) - 1 : 0;
    m &= m - 1;
    S.ssj[j] = 0.f;
  }
}
// the local-expert mask from the 8 route slots (lanes 0..7 of the calling warp load one slot each)
__device__ __forceinline__ u32 load_mask(const Params& p, int lane) {
  u32 bit = 0;
  if (lane < 8) {
    const int e = ld_weak(p.ids + lane) - p.lo;
    bit = (e >= 0 && e < p.nloc) ? (1u << e) : 0u;
  }
  return __reduce_or_sync(0xffffffffu, bit);
}
__device__ __forceinline__ u32 a_info(int v) { return ((u32)(v >> 9) << 16) | (u32)(v & (RB_A - 1)); }

// ---------------------------------------------------------------- producer (lane 0)
#if defined(D1_DEBUG) && D1_CBEND
struct PState { int ph, k, r, skip; };
#else
struct PState { int ph, k, r; };
#endif
// the next unit of the CTA's sequence (blocks on the claim queue); returns its info word
__device__ __forceinline__ u32 next_unit(Smem& S, PState& ps) {
  const int G = gridDim.x, c = blockIdx.x, total = S.total, base = KS * G;
  while (true) {
    if (ps.ph == 0) {   // static units c, c + G, ..., c + (KS - 1) G
      const int v = c + ps.k * G;
      if (ps.k < KS && v < total) { ++ps.k; return a_info(v); }
      ps.ph = S.replay ? 1 : 2;
      ps.k = 0;
      continue;
    }
    if (ps.ph == 1) {   // rerun: the first pass's claimed units, under the confirmed mask
      if (ps.k < S.nrep * CB) {
#if D1_CBEND
        const int e = S.clist[ps.k / CB], o = ps.k % CB;   // bit 15 of e: a 1-unit claim (its unit o = 0 only)
        const int v = base + (e & 0x7FFF) + o;
        ++ps.k;
        if (v < total && (o == 0 || e < 0x8000)) return a_info(v);
#ifdef D1_DEBUG
        if (o != 0 && e >= 0x8000) ps.skip = ps.skip + 1;   // tail16: the rerun skipped the absent unit of a 1-unit claim
#endif
#else
        const int v = base + S.clist[ps.k / CB] + ps.k % CB;
        ++ps.k;
        if (v < total) return a_info(v);
#endif
        continue;
      }
      ps.ph = 2;
      continue;
    }
    if (ps.ph == 2) {   // pool units, as the claim warp queued them, up to its end mark
      int e;
      while (true) {
        e = lds_volatile(&S.cq[ps.r % CQN]);
        if ((e >> 13) == ps.r + 1) break;
        if (lds_volatile(&S.spec) == 2) return I_END;   // discard pass: stop here
#if D1_PSPIN
        __nanosleep(D1_PSPIN);
#endif
      }
      ++ps.r;
      sts_volatile(&S.cq_c, ps.r);
      const int v = e & SENT;
      if (v != SENT) return a_info(base + v);
      sts_volatile(&S.bnear, 1);
      ps.ph = 3;
      ps.k = 0;
      continue;
    }
    if (ps.ph == 3) {   // phase B: jobs in order, each over the CTA's 1-2 row blocks
      const int nb = S.seg[5] - S.seg[4];
      if (ps.k < S.n * nb && lds_volatile(&S.spec) != 2) {
        const int j = nb == 1 ? ps.k : ps.k >> 1;
        const int rb = S.seg[4] + (ps.k - j * nb);
        ++ps.k;
        return I_B | ((u32)j << 16) | (u32)rb;
      }
      ps.ph = 4;
    }
    return I_END;
  }
}
// unit q of the sequence into ring slot q % NS (or the end mark); false once the end mark is out
__device__ __forceinline__ bool issue_next(const Params& p, Smem& S, PState& ps, int q) {
  if (q >= NS) mbar_wait(&S.empty[q % NS], (u32)(((q / NS) - 1) & 1));
  const u32 info = next_unit(S, ps);
#if defined(D1_DEBUG) && D1_CBEND
  if (ps.skip) DBGV(24, ps.skip);   // tail16: 1-unit claims replayed by the rerun (their absent second unit skipped)
#endif
  S.uinfo[q & 15] = info;   // (ordered before the arrive below: mbarrier arrive is a release)
  if (info & I_END) {
    S.qend = q;
#if D1_QS
    for (int i = 0; i < D1_QS; ++i) mbar_arrive(&S.fq[q % NS][i]);
#else
    mbar_arrive(&S.full[q % NS]);
#endif
    return false;
  }
  const bool B = (info & I_B) != 0;
  const int j = (info >> 16) & 7, rb = info & (RB_A - 1);
  const size_t blk = (size_t)S.jexp[j] * (B ? RB_B : RB_A) + rb;
#if D1_QS
  tma_unit_q(ring_base() + (q % NS) * UNIT_BYTES, (B ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES, S.fq[q % NS]);
#else
  tma_unit(ring_base() + (q % NS) * UNIT_BYTES, (B ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES, &S.full[q % NS]);
#endif
  return true;
}

// ---------------------------------------------------------------- claim warp (lane 0)
// Claims CB consecutive pool units per atomic, one atomic at a time (the warp's later shared loads would wait behind a
// pending global RMW), claiming again once the producer has left at most CL queued units. Every claim is recorded (a
// rerun replays them under the confirmed mask). Pool index v is phase-A unit KS * G + v.
// CB pool units: one atomic on the launch-tagged pool word. The first claimer of a launch finds the previous launch's
// tag there and installs its own (the pool needs no reset between launches).
#if D1_CBEND
__device__ __forceinline__ int claim_units(u64* pool, u32 epoch, int cb) {
  u64 old = atomicAdd(reinterpret_cast<unsigned long long*>(pool), (unsigned long long)cb);
  while ((u32)(old >> 32) != epoch) {
    const u64 want = ((u64)epoch << 32) | (u64)cb;
    const u64 seen = atomicCAS(reinterpret_cast<unsigned long long*>(pool), (unsigned long long)(old + cb),
                               (unsigned long long)want);
    if (seen == old + cb) return 0;   // installed: units 0 .. cb - 1 are ours
    if ((u32)(seen >> 32) == epoch) old = atomicAdd(reinterpret_cast<unsigned long long*>(pool), (unsigned long long)cb);
    else old = seen - cb;             // still another launch's word (more adds landed on it): retry the install
  }
  return (int)(u32)old;
}
#else
__device__ __forceinline__ int claim_units(u64* pool, u32 epoch) {
  u64 old = atomicAdd(reinterpret_cast<unsigned long long*>(pool), (unsigned long long)CB);
  while ((u32)(old >> 32) != epoch) {
    const u64 want = ((u64)epoch << 32) | (u64)CB;
    const u64 seen = atomicCAS(reinterpret_cast<unsigned long long*>(pool), (unsigned long long)(old + CB),
                               (unsigned long long)want);
    if (seen == old + CB) return 0;   // installed: units 0 .. CB - 1 are ours
    if ((u32)(seen >> 32) == epoch) old = atomicAdd(reinterpret_cast<unsigned long long*>(pool), (unsigned long long)CB);
    else old = seen - CB;             // still another launch's word (more adds landed on it): retry the install
  }
  return (int)(u32)old;
}
#endif
__device__ __forceinline__ void claim_pass(const Params& p, Smem& S, bool record) {
  const int base = KS * gridDim.x, total = S.total;
  u64* pool = reinterpret_cast<u64*>(p.ctl + CTL_POOL);
  const u32 epoch = S.tag;
  int r = 0;
#if D1_CBEND
#ifdef D1_DEBUG
  int n1d = 0;
#endif
  int cb = D1_CBALL ? 1 : CB, cl = CL;   // (D1_CBALL: test only, every claim of one unit)
  const int thr = (D1_CBEND * (int)(D1_CBCTL ? gridDim.z : gridDim.x)) / 4;   // tail16: below this many remaining
                                                                               // pool units, 1-unit claims
#endif
  bool done = base >= total;
  if (done) {   // nothing to claim: the end mark only
    S.cq[0] = (1 << 13) | SENT;
    return;
  }
  while (!done) {
#if D1_CBEND
    while (r - lds_volatile(&S.cq_c) > cl) {
      if (lds_volatile(&S.spec) == 2) return;
#if D1_CSPIN
      __nanosleep(D1_CSPIN);
#endif
    }
    const int v0 = claim_units(pool, epoch, cb);
    if (record && S.ncl < CLMAX) {   // bit 15: a 1-unit claim
      S.clist[S.ncl] = (unsigned short)(cb == 1 ? (v0 | 0x8000) : v0);
      S.ncl = S.ncl + 1;
#ifdef D1_DEBUG
      if (cb == 1) ++n1d;
      DBGV(22, S.ncl);   // tail16: recorded claims (first pass)
      DBGV(23, n1d);     // tail16: recorded 1-unit claims (first pass)
#endif
    }
#else
    while (r - lds_volatile(&S.cq_c) > CL)
      if (lds_volatile(&S.spec) == 2) return;
    const int v0 = claim_units(pool, epoch);
    if (record && S.ncl < CLMAX) { S.clist[S.ncl] = (unsigned short)v0; S.ncl = S.ncl + 1; }
#endif
    if (lds_volatile(&S.spec) == 2) return;
#pragma unroll
    for (int b = 0; b < CB; ++b) {
#if D1_CBEND
      if (!done && b < cb) {
#else
      if (!done) {
#endif
        const bool last = base + v0 + b >= total;
        sts_volatile(&S.cq[r % CQN], ((r + 1) << 13) | (last ? SENT : v0 + b));
        ++r;
        done = last;
        if (!last) S.ncla = S.ncla + 1;
      }
    }
#ifdef D1_DEBUG
    if (record) { if (done) DBGS(8); else DBGS(5); }   // tail16: last non-final claim / pool exhausted (first pass)
#endif
#if D1_CBEND
    if (total - (base + v0 + cb) < thr) {   // tail16: the pool's last units one per claim
      cb = 1;
      cl = D1_CLEND > 0 ? D1_CLEND : CL;
    }
#endif
  }
}

// ---------------------------------------------------------------- stager warp
// Job j's SwiGLU rows (2048 tagged words) into slice buffer j & 1 once every word carries this launch's tag (chunk 3,
// whose units are claimed last, first); relaxed loads, re-read until valid. The compute warps release a buffer after
// copying their fragments out of it.
__device__ __forceinline__ void stage_pass(const Params& p, Smem& S, int lane) {
  const int n = S.n;
  const u32 tag = S.tag;
  for (int j = 0; j < n; ++j) {
    const int b = j & 1;
    if (j >= 2)
      while (!mbar_try(&S.bsfree[b], (u32)(((j >> 1) - 1) & 1)))
        if (lds_volatile(&S.spec) == 2) return;
    const u64* src = p.inter + (size_t)j * (ID / 2);
    for (int cc = 0; cc < 4; ++cc) {
      const int ch = (cc + 3) & 3;
      const u64* s0 = src + ch * 512 + lane * 16;
      u64 w[16];
      while (true) {
#pragma unroll
        for (int i = 0; i < 8; ++i) ld_rlx2(s0 + 2 * i, w[2 * i], w[2 * i + 1]);
        bool ok = true;
#pragma unroll
        for (int i = 0; i < 16; ++i) ok &= (u32)(w[i] >> 32) == tag;
        if (__all_sync(0xffffffffu, ok)) break;
        if (lds_volatile(&S.spec) == 2) return;
        __nanosleep(D1_SSLEEP);
      }
      uint4* dst = reinterpret_cast<uint4*>(&S.bsl[b][ch * 512 + lane * 16]);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        dst[i] = make_uint4((u32)w[4 * i], (u32)w[4 * i + 1], (u32)w[4 * i + 2], (u32)w[4 * i + 3]);
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&S.bsready[b]);
  }
#ifdef D1_DEBUG
  if (lane == 0 && n > 0) DBGS(18);
#endif
}
#if D1_STAGER == 2
// Stager 2: from the moment this CTA's producer has popped the pool's end mark (phase B is <= NS units away), job j's
// 2048 tagged words are fetched into smem with all 64 per lane in flight at once (cp.async, 32 x 16 B per lane,
// coalesced), checked there, and the lanes with stale words fetch theirs again (one L2 round trip per attempt, not
// one per chunk); then compacted to bf16x2 words in slice buffer j & 1. The compute warps wait on smem only.
__device__ __forceinline__ void stage2_pass(const Params& p, Smem& S, int lane) {
  while (!lds_volatile(&S.bnear)) {
    if (lds_volatile(&S.spec) == 2) return;
    __nanosleep(256);
  }
  const int n = S.n;
  const u32 tag = S.tag;
  for (int j = 0; j < n; ++j) {
    const int b = j & 1;
    if (j >= 2)
      while (!mbar_try(&S.bsfree[b], (u32)(((j >> 1) - 1) & 1)))
        if (lds_volatile(&S.spec) == 2) return;
    const u64* src = p.inter + (size_t)j * (ID / 2);
    if (j == n - 1) {   // the last job completes with the slowest CTA's last units: poll a 32-word sample first (the
      while (true) {    // first word of units 511, 495, ..., 15: the pool hands units out in order, the tail last)
        u64 w;
        asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];\n" : "=l"(w) : "l"(src + (511 - 16 * lane) * 4) : "memory");
        if (__all_sync(0xffffffffu, (u32)(w >> 32) == tag)) break;
        if (lds_volatile(&S.spec) == 2) return;
        __nanosleep(D1_SSLEEP);
      }
    }
    bool mine = false;
    while (true) {
      if (!mine) {   // words 2 (32 i + lane) .. + 1 for i = 0..31
#pragma unroll
        for (int i = 0; i < 32; ++i) {
          const int w = 2 * (32 * i + lane);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(&S.braw[w])), "l"(src + w) : "memory");
        }
        asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
        bool ok = true;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
          const int w = 2 * (32 * i + lane);
          u64 v0, v1;
          asm volatile("ld.shared.v2.u64 {%0, %1}, [%2];\n" : "=l"(v0), "=l"(v1) : "r"(smem_u32(&S.braw[w])) : "memory");
          ok &= (u32)(v0 >> 32) == tag && (u32)(v1 >> 32) == tag;
        }
        mine = ok;
      }
      if (__all_sync(0xffffffffu, mine)) break;
      if (lds_volatile(&S.spec) == 2) return;
      __nanosleep(D1_SSLEEP);
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int w = 2 * (32 * i + lane);
      u64 v0, v1;
      asm volatile("ld.shared.v2.u64 {%0, %1}, [%2];\n" : "=l"(v0), "=l"(v1) : "r"(smem_u32(&S.braw[w])) : "memory");
      *reinterpret_cast<uint2*>(&S.bsl[b][w]) = make_uint2((u32)v0, (u32)v1);
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&S.bsready[b]);
  }
#ifdef D1_DEBUG
  if (lane == 0 && n > 0) DBGS(18);
#endif
}
#endif

// ---------------------------------------------------------------- compute warps
// use_ptag: the pre-expert RMSNorm of c12's pooled rows (its arithmetic: FP32 sum of squares, rsqrt(ss / HD + 1e-5),
// BF16(v * rstd * gain)), every word checked against this call's tag; thread t of the 512 owns elements 8 t .. 8 t + 7
template <bool TAGARG>
__device__ __forceinline__ void x_from_pooled_impl(const Params& p, Smem& S, const uint4& gv, int warp, int lane, u32 tag_in) {
  const int t = warp * 32 + lane;
  const u32 tag = TAGARG ? tag_in : S.ptagv;
  uint4 a, b;
  while (true) {
    a = ld_rlx4(p.ptag + 8 * t);
    b = ld_rlx4(p.ptag + 8 * t + 4);
    const bool ok = (a.x >> 16) == tag && (a.y >> 16) == tag && (a.z >> 16) == tag && (a.w >> 16) == tag &&
                    (b.x >> 16) == tag && (b.y >> 16) == tag && (b.z >> 16) == tag && (b.w >> 16) == tag;
    if (__all_sync(0xffffffffu, ok)) break;
    __nanosleep(D1_PSLEEP2);
  }
  const u32 w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  float v[8], ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) { v[i] = __uint_as_float(w[i] << 16); ss += v[i] * v[i]; }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) S.pss[warp] = ss;
  asm volatile("bar.sync %0, %1;\n" ::"n"(BAR_NORM), "n"(NW * 32) : "memory");
  float tot = 0.f;
#pragma unroll
  for (int k = 0; k < NW; ++k) tot += S.pss[k];
  const float rstd = rsqrtf(tot * (1.f / HD) + 1e-5f);
  const u32 g[8] = {gv.x & 0xFFFFu, gv.x >> 16, gv.y & 0xFFFFu, gv.y >> 16, gv.z & 0xFFFFu, gv.z >> 16, gv.w & 0xFFFFu, gv.w >> 16};
  u32 o[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    o[i] = f2bf2(v[2 * i] * rstd * __uint_as_float(g[2 * i] << 16), v[2 * i + 1] * rstd * __uint_as_float(g[2 * i + 1] << 16));
  *reinterpret_cast<uint4*>(&S.xs[8 * t]) = make_uint4(o[0], o[1], o[2], o[3]);
  asm volatile("bar.sync %0, %1;\n" ::"n"(BAR_NORM), "n"(NW * 32) : "memory");
}
// x0: this warp's B fragments (M = 1: only lanes 0..3, the token-0 column, carry data) from a 4096-wide BF16 row in smem
__device__ __forceinline__ void frag_smem(const void* row, uint4 (&x0)[2 * NCH], int warp, int lane) {
  const int g = lane >> 2, t = lane & 3;
  if (g == 0) {
    const uint4* src = reinterpret_cast<const uint4*>(reinterpret_cast<const bf16_t*>(row) + warp * (64 * NCH) + 16 * t);
#pragma unroll
    for (int k = 0; k < NCH; ++k) { x0[2 * k] = src[k * 8]; x0[2 * k + 1] = src[k * 8 + 1]; }
  } else {
#pragma unroll
    for (int k = 0; k < 2 * NCH; ++k) x0[k] = make_uint4(0u, 0u, 0u, 0u);
  }
}
__device__ __forceinline__ void load_x(const Params& p, uint4 (&x0)[2 * NCH], int warp, int lane) {
  const int g = lane >> 2, t = lane & 3;
  if (g == 0) {
    const uint4* src = reinterpret_cast<const uint4*>(p.x + warp * (64 * NCH) + 16 * t);
#pragma unroll
    for (int k = 0; k < NCH; ++k) { x0[2 * k] = __ldcg(src + k * 8); x0[2 * k + 1] = __ldcg(src + k * 8 + 1); }
  } else {
#pragma unroll
    for (int k = 0; k < 2 * NCH; ++k) x0[k] = make_uint4(0u, 0u, 0u, 0u);
  }
}
// this warp's K slice of job j (128 tagged words, 4 per lane, two weak 16-byte loads: a pending weak load does not hold
// up the warp's later shared loads, so a request made ahead costs nothing until it is used)
__device__ __forceinline__ void slice_issue(const Params& p, int j, int warp, int lane, u64 (&pf)[4]) {
  const u64* src = p.inter + (size_t)j * (ID / 2) + warp * 128 + lane * 4;
  asm volatile("ld.global.cg.v2.u64 {%0, %1}, [%2];\n" : "=l"(pf[0]), "=l"(pf[1]) : "l"(src) : "memory");
  asm volatile("ld.global.cg.v2.u64 {%0, %1}, [%2];\n" : "=l"(pf[2]), "=l"(pf[3]) : "l"(src + 2) : "memory");
}
#if D1_SPF
// moe-rw: this warp's K slice of job j (128 tagged words) into its own 1 KB of S.spf (cp.async: nothing held in registers)
__device__ __forceinline__ void spf_issue(const Params& p, Smem& S, int j, int warp, int lane) {
  const u64* src = p.inter + (size_t)j * (ID / 2) + warp * 128 + lane * 4;
  const u32 dst = smem_u32(&S.spf[warp][lane * 4]);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst + 16), "l"(src + 2) : "memory");
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
// the words staged by spf_issue (each lane reads back its own copies once they have landed); slice_load checks the tags
__device__ __forceinline__ void spf_take(Smem& S, int warp, int lane, u64 (&pf)[4]) {
  asm volatile("cp.async.wait_all;\n" ::: "memory");
  ld_shared2(&S.spf[warp][lane * 4], pf[0], pf[1]);
  ld_shared2(&S.spf[warp][lane * 4 + 2], pf[2], pf[3]);
}
#endif
// phase-B job j's fragments, loaded by the warp itself (pf: its words if requested ahead, have = pf holds job j's
// request), re-read until every word carries this launch's tag (a discarded pass does not wait)
__device__ __forceinline__ void slice_load(const Params& p, Smem& S, int j, uint4 (&x0)[2 * NCH], int warp, int lane,
                                           u64 (&pf)[4], bool have) {
  const int g = lane >> 2, t = lane & 3;
  const u32 tag = S.tag;
#if defined(D1_DEBUG) && defined(D1_DBG3)   // bank 3: w = entry, 16 + w = tags valid, 32 + w = rounds (job j = n - 1);
  const bool dlast = j == S.n - 1;          //   48 + w = entry at job 0
  int rounds = 1;
  if (lane == 0 && dlast) DBG3(warp);
  if (lane == 0 && j == 0) DBG3(48 + warp);
#endif
  if (!have) slice_issue(p, j, warp, lane, pf);
  while (true) {
    const bool ok = (u32)(pf[0] >> 32) == tag && (u32)(pf[1] >> 32) == tag && (u32)(pf[2] >> 32) == tag &&
                    (u32)(pf[3] >> 32) == tag;
    if (__all_sync(0xffffffffu, ok) || lds_volatile(&S.spec) == 2) break;
    __nanosleep(D1_TSLEEP);
    slice_issue(p, j, warp, lane, pf);
#if defined(D1_DEBUG) && defined(D1_DBG3)
    ++rounds;
#endif
  }
#if defined(D1_DEBUG) && defined(D1_DBG3)
  if (lane == 0 && dlast) { DBG3(16 + warp); DBG3V(32 + warp, rounds); }
#endif
  const u32 w0 = (u32)pf[0], w1 = (u32)pf[1], w2 = (u32)pf[2], w3 = (u32)pf[3];
#if D1_BSMEM
  // through smem: the warp's 128 words (values warp * 256 ..) into its own 512-B region of S.xs, then the fragments
  *reinterpret_cast<uint4*>(&S.xs[(warp * 128 + 4 * lane) * 2]) = make_uint4(w0, w1, w2, w3);
  __syncwarp();
  frag_smem(S.xs, x0, warp, lane);
  __syncwarp();   // (read before this warp's next slice overwrites the region)
  (void)g;
  (void)t;
#else
  // lane t (g == 0) of chunk k needs values 64 k + 16 t .. + 15 = words 32 k + 8 t .. + 7: lanes 8 k + 2 t, + 1
#pragma unroll
  for (int k = 0; k < NCH; ++k) {
    const int sa = 8 * k + 2 * t;
    uint4 lo, hi;
    lo.x = __shfl_sync(0xffffffffu, w0, sa); lo.y = __shfl_sync(0xffffffffu, w1, sa);
    lo.z = __shfl_sync(0xffffffffu, w2, sa); lo.w = __shfl_sync(0xffffffffu, w3, sa);
    hi.x = __shfl_sync(0xffffffffu, w0, sa + 1); hi.y = __shfl_sync(0xffffffffu, w1, sa + 1);
    hi.z = __shfl_sync(0xffffffffu, w2, sa + 1); hi.w = __shfl_sync(0xffffffffu, w3, sa + 1);
    x0[2 * k] = g == 0 ? lo : make_uint4(0u, 0u, 0u, 0u);
    x0[2 * k + 1] = g == 0 ? hi : make_uint4(0u, 0u, 0u, 0u);
  }
#endif
}
// phase-B job j's fragments from the stager's buffer (a discarded pass does not wait for it)
__device__ __forceinline__ void slice_take(Smem& S, int j, uint4 (&x0)[2 * NCH], int warp, int lane) {
  const int b = j & 1;
  while (!mbar_try(&S.bsready[b], (u32)((j >> 1) & 1))) {
    if (lds_volatile(&S.spec) == 2) {
#pragma unroll
      for (int k = 0; k < 2 * NCH; ++k) x0[k] = make_uint4(0u, 0u, 0u, 0u);
      return;
    }
  }
  frag_smem(S.bsl[b], x0, warp, lane);
  __syncwarp();
  if (lane == 0) mbar_arrive(&S.bsfree[b]);
}
// one pass over the CTA's unit sequence from unit q; returns the sequence number after the end mark
#if D1_U3
static_assert(NS == 3 && NRB == 3, "D1_U3: build with -DD1_NS=3 -DD1_NRB=3");
static_assert(!D1_QS && !D1_SPF && !D1_PF && !D1_STAGER && !D1_XL && !D1_CPAD && !D1_DQW && !D1_RT, "D1_U3: plain path only");
// one pass over the CTA's unit sequence from unit q (the loop of the #else branch, unrolled by 3); returns the sequence
// number after the end mark
__device__ __forceinline__ int compute_pass(const Params& p, Smem& S, int q, uint4 (&x0)[2 * NCH], int warp, int lane) {
  const int g = lane >> 2, t = lane & 3;
  const u32 sc6c = 0x60006000u + p.zero;   // opaque bias: (x & mask) | bias is one LOP3
  unsigned char* ring = ring_base();
  int curj = -1, pfj = -1;   // pfj: the job whose slice pf holds a request for
  u64 pf[4] = {0ull, 0ull, 0ull, 0ull};
#ifdef D1_DEBUG
  bool firstA = true, firstB = true;
#endif
  // unit qq in ring slot / partial buffer s (= qq % 3), phase parity ph (= (qq / 3) & 1); true: it was the end mark
  auto step = [&](const int qq, const int s, const u32 ph) -> bool {
    mbar_wait(&S.full[s], ph);
    const u32 info = S.uinfo[qq & 15];
    if (info & I_END) {   // pass the end mark on: slot released, partial buffer handed to the epilogue
      __syncwarp();
      if (lane == 0) mbar_arrive(&S.empty[s]);
      mbar_wait(&S.pempty[s], ph ^ 1u);
      __syncwarp();
      if (lane == 0) mbar_arrive(&S.pfull[s]);
      return true;
    }
    if (info & I_B) {
      const int j = (info >> 16) & 7;
      if (j != curj) {
        curj = j;
        slice_load(p, S, j, x0, warp, lane, pf, pfj == j);
        pfj = -1;
      }
    }
#ifdef D1_DEBUG
    if (warp == 0 && lane == 0) {
      if (!(info & I_B)) { if (firstA) DBGS(13); firstA = false; DBGS(16); }
      else { if (firstB) DBGS(14); firstB = false; DBGS(15); }
    }
#endif
    const unsigned char* slot = ring + s * UNIT_BYTES;
    const u32 scw = *reinterpret_cast<const u32*>(slot + UNIT_CODES + (warp * 32 + lane) * 4);
    const u32 sch = *reinterpret_cast<const unsigned short*>(slot + UNIT_CODES + 2048 + (warp * 32 + lane) * 2);
    uint4 wv[NCH];
#pragma unroll
#if D1_LOTC  // draw-d1m: the four slot chunks are read in another order (ptxas-schedule lever; same registers, same MMAs)
    for (int i = 0; i < NCH; ++i) {
      const int c = (int)((LOTC_PERM[D1_LOTC % 24] >> (4 * i)) & 3u);
      wv[c] = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
    }
#else
    for (int c = 0; c < NCH; ++c) wv[c] = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#endif
    __syncwarp();
    if (lane == 0) mbar_arrive(&S.empty[s]);   // the codes are in registers: the producer may refill the slot
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = wv[c];
      const u32 sgp = sc6_pair(scw, sch, c, sc6c);
      const u32 sg = bf2_lo(sgp), sg8 = bf2_hi(sgp);
      const u32 ww[4] = {w.x, w.y, w.z, w.w};
      const u32 b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                        x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        u32 r0, r1, r2, r3;
        dq4(ww[st], r0, r1, r2, r3);
        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg),
                 bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
      }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    mbar_wait(&S.pempty[s], ph ^ 1u);
    if (t == 0) { S.red[s][warp][g] = acc[0]; S.red[s][warp][g + 8] = acc[2]; }   // token 0: rows g, g + 8
    __syncwarp();
    if (lane == 0) mbar_arrive(&S.pfull[s]);
    return false;
  };
  while (q % 3 != 0) {   // (only a rerun starts mid-cycle)
    if (step(q, q % 3, (u32)((q / 3) & 1))) return q + 1;
    ++q;
  }
  for (u32 ph = (u32)((q / 3) & 1);; ph ^= 1u) {
    if (step(q, 0, ph)) return q + 1;
    if (step(q + 1, 1, ph)) return q + 2;
    if (step(q + 2, 2, ph)) return q + 3;
    q += 3;
  }
}
#else
__device__ __forceinline__ int compute_pass(const Params& p, Smem& S, int q, uint4 (&x0)[2 * NCH], int warp, int lane) {
  const int g = lane >> 2, t = lane & 3;
  const u32 sc6c = 0x60006000u + p.zero;   // opaque bias: (x & mask) | bias is one LOP3
#if D1_DQW
  const u32 m30 = (1u << 30) + p.zero, m26 = (1u << 26) + p.zero;   // opaque powers of two (see dq4w)
#endif
  unsigned char* ring = ring_base();
  int curj = -1, pfj = -1;   // pfj: the job whose slice pf holds a request for
#if D1_SPF
  asm volatile("cp.async.wait_all;\n" ::: "memory");   // (a rerun: no copy of the discarded pass still in flight)
#endif
  u64 pf[4] = {0ull, 0ull, 0ull, 0ull};
#ifdef D1_DEBUG
  bool firstA = true, firstB = true;
#endif
#if defined(D1_DEBUG) && defined(D1_DBG2)
  bool firstB2 = true;
#endif
#if defined(D1_DEBUG) && defined(D1_DBG4)
  long long t4a = 0, t4b = 0, w4full = 0, w4pe = 0, t4start = clock64();
#endif
  for (;; ++q) {
    const int s = q % NS;
#if defined(D1_DEBUG) && defined(D1_DBG4)
    D4CLK(t4a);
#endif
#if D1_QS
    mbar_wait(&S.fq[s][0], (u32)((q / NS) & 1));
#else
    mbar_wait(&S.full[s], (u32)((q / NS) & 1));
#endif
#if defined(D1_DEBUG) && defined(D1_DBG4)
    D4CLK(t4b);
    w4full += t4b - t4a;
#endif
    const u32 info = S.uinfo[q & 15];
    if (info & I_END) {   // pass the end mark on: slot released, partial buffer handed to the epilogue
#if defined(D1_DEBUG) && defined(D1_DBG4)
      if (lane == 0) { DBG4V(warp, w4pe); DBG4V(16 + warp, w4full); DBG4V(32 + warp, clock64() - t4start); }
#endif
      __syncwarp();
      if (lane == 0) mbar_arrive(&S.empty[s]);
      const int bb = q % NRB;
      mbar_wait(&S.pempty[bb], (u32)(((q / NRB) & 1) ^ 1));
      __syncwarp();
      if (lane == 0) mbar_arrive(&S.pfull[bb]);
      return q + 1;
    }
    if (info & I_B) {
      const int j = (info >> 16) & 7;
      if (j != curj) {
        curj = j;
#if D1_STAGER
        slice_take(S, j, x0, warp, lane);
#else
#if D1_SPF
        if (pfj == j) spf_take(S, warp, lane, pf);
#endif
        slice_load(p, S, j, x0, warp, lane, pf, pfj == j);
        pfj = -1;
#if D1_PF
        if (j + 1 < S.n) { slice_issue(p, j + 1, warp, lane, pf); pfj = j + 1; }   // the next job's, nb units ahead
#endif
#if D1_SPF == 1
        if (j + 1 < S.n) { spf_issue(p, S, j + 1, warp, lane); pfj = j + 1; }   // the next job's, nb units ahead
#endif
#endif
      }
#if D1_SPF == 2
      if (pfj < 0 && j + 1 < S.n && (int)(info & (RB_A - 1)) == S.seg[5] - 1) {   // job j's last unit: the next job's
        spf_issue(p, S, j + 1, warp, lane);
        pfj = j + 1;
      }
#endif
    }
#if D1_PF && !D1_STAGER
    else if (pfj < 0 && curj < 0 && lds_volatile(&S.bnear)) {   // phase B is near: job 0's slice (done long ago)
      slice_issue(p, 0, warp, lane, pf);
      pfj = 0;
    }
#endif
#if D1_SPF && !D1_STAGER
    else if (pfj < 0 && curj < 0 && lds_volatile(&S.bnear)) {   // phase B is near: job 0's slice (done long ago)
      spf_issue(p, S, 0, warp, lane);
      pfj = 0;
    }
#endif
#ifdef D1_DEBUG
    if (warp == 0 && lane == 0) {
      if (!(info & I_B)) { if (firstA) DBGS(13); firstA = false; DBGS(16); }
      else { if (firstB) DBGS(14); firstB = false; DBGS(15); }
    }
#endif
#if defined(D1_DEBUG) && defined(D1_DBG2)   // bank 2: 16 + w = warp w starts the CTA's last unit, w = its partials are out
    const bool lastu = (info & I_B) && (int)((info >> 16) & 7) == S.n - 1 && (int)(info & (RB_A - 1)) == S.seg[5] - 1;
    if (lastu && lane == 0) DBG2(16 + warp);
    if ((info & I_B) && firstB2 && lane == 0) DBG2(35 + warp);   // 35 + w: warp w starts its first phase-B unit
    if (info & I_B) firstB2 = false;
#endif
#if D1_XL   // timing arm: the CTA's last phase-B unit costs no dequant / MMA (zero partials)
    if ((info & I_B) && (int)((info >> 16) & 7) == S.n - 1 && (int)(info & (RB_A - 1)) == S.seg[5] - 1) {
      __syncwarp();
      if (lane == 0) mbar_arrive(&S.empty[s]);
      const int bx = q % NRB;
      mbar_wait(&S.pempty[bx], (u32)(((q / NRB) & 1) ^ 1));
#if D1_RT
      if (t == 0) { S.red[bx][g][warp] = 0.f; S.red[bx][g + 8][warp] = 0.f; }
#else
      if (t == 0) { S.red[bx][warp][g] = 0.f; S.red[bx][warp][g + 8] = 0.f; }
#endif
      __syncwarp();
      if (lane == 0) mbar_arrive(&S.pfull[bx]);
      continue;
    }
#endif
    const unsigned char* slot = ring + s * UNIT_BYTES;
    const u32 scw = *reinterpret_cast<const u32*>(slot + UNIT_CODES + (warp * 32 + lane) * 4);
    const u32 sch = *reinterpret_cast<const unsigned short*>(slot + UNIT_CODES + 2048 + (warp * 32 + lane) * 2);
#if D1_QS
    if (warp >= NW / D1_QS) mbar_wait(&S.fq[s][warp / (NW / D1_QS)], (u32)((q / NS) & 1));
#endif
    uint4 wv[NCH];
#pragma unroll
#if D1_LOTC  // draw-d1m: the four slot chunks are read in another order (ptxas-schedule lever; same registers, same MMAs)
    for (int i = 0; i < NCH; ++i) {
      const int c = (int)((LOTC_PERM[D1_LOTC % 24] >> (4 * i)) & 3u);
      wv[c] = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
    }
#else
    for (int c = 0; c < NCH; ++c) wv[c] = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#endif
    __syncwarp();
    if (lane == 0) mbar_arrive(&S.empty[s]);   // the codes are in registers: the producer may refill the slot
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = wv[c];
      const u32 sgp = sc6_pair(scw, sch, c, sc6c);
      const u32 sg = bf2_lo(sgp), sg8 = bf2_hi(sgp);
      const u32 ww[4] = {w.x, w.y, w.z, w.w};
      const u32 b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                        x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        u32 r0, r1, r2, r3;
#if D1_DQW
        dq4w(ww[st], m30, m26, r0, r1, r2, r3);
#else
        dq4(ww[st], r0, r1, r2, r3);
#endif
        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg),
                 bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
      }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
#if D1_CPAD
    {
      u32 pad = scw ^ (u32)q;
#pragma unroll
      for (int i = 0; i < D1_CPAD / 3; ++i) { pad ^= pad >> 13; pad *= 0x9E3779B1u; }   // (3 ops per step, not foldable)
      if (pad == 0x7F4A7C15u) sts_volatile(&S.cq_c, (int)pad);   // (never true in practice; keeps the chain alive)
    }
#endif
    const int bb = q % NRB;
#if defined(D1_DEBUG) && defined(D1_DBG4)
    D4CLK(t4a);
#endif
    mbar_wait(&S.pempty[bb], (u32)(((q / NRB) & 1) ^ 1));
#if defined(D1_DEBUG) && defined(D1_DBG4)
    D4CLK(t4b);
    w4pe += t4b - t4a;
#endif
#if D1_RT
    if (t == 0) { S.red[bb][g][warp] = acc[0]; S.red[bb][g + 8][warp] = acc[2]; }   // token 0: rows g, g + 8
#else
    if (t == 0) { S.red[bb][warp][g] = acc[0]; S.red[bb][warp][g + 8] = acc[2]; }   // token 0: rows g, g + 8
#endif
    __syncwarp();
    if (lane == 0) mbar_arrive(&S.pfull[bb]);
#if defined(D1_DEBUG) && defined(D1_DBG2)
    if (lastu && lane == 0) DBG2(warp);
#endif
  }
}
#endif

// ---------------------------------------------------------------- epilogue warp
// this CTA's sum of squares of job j's rows, published as a self-validating word (no fence)
__device__ __forceinline__ void ss_publish(const Params& p, int j, u32 tag, float ss) {
  if (p.split) {   // plain FP32 slot [j][c]: read by the follower after its PDL wait
    reinterpret_cast<float*>(p.ssp)[(size_t)j * gridDim.x + blockIdx.x] = ss;
    return;
  }
  const u64 w = ((u64)tag << 32) | __float_as_uint(ss);
  asm volatile("st.relaxed.gpu.global.u64 [%0], %1;\n" ::"l"(p.ssp + (size_t)j * gridDim.x + blockIdx.x), "l"(w) : "memory");
}
// sums the 16 warp partials of every unit in warp order and runs the unit's epilogue; discard: nothing global written
__device__ __forceinline__ int epilogue_pass(const Params& p, Smem& S, int q, int lane, bool discard) {
  const u32 tag = S.tag;
  const int rb0 = S.seg[4], rlast = S.seg[5] - 1;
  float ssacc = 0.f;
  bool nwok = false, firstB = true;
#ifdef D1_DEBUG
  bool first = true;
#endif
#if defined(D1_DEBUG) && defined(D1_DBG4)
  long long e4a = 0, e4b = 0, e4w = 0, e4start = clock64();
  int e4n = 0;
#endif
  for (;; ++q) {
    const int bb = q % NRB;
#if defined(D1_DEBUG) && defined(D1_DBG4)
    D4CLK(e4a);
#endif
    mbar_wait(&S.pfull[bb], (u32)((q / NRB) & 1));
#if defined(D1_DEBUG) && defined(D1_DBG4)
    D4CLK(e4b);
    e4w += e4b - e4a;
    ++e4n;
#endif
    const u32 info = S.uinfo[q & 15];
    if (info & I_END) {
#if defined(D1_DEBUG) && defined(D1_DBG4)
      if (lane == 0) { DBG4V(48, e4w); DBG4V(49, clock64() - e4start); DBG4V(50, e4n); }
#endif
      __syncwarp();
      if (lane == 0) mbar_arrive(&S.pempty[bb]);
      if (lane == 0) DBG2(34);   // bank 2: 34 = the epilogue has the end mark
      return q + 1;
    }
    const int j = (info >> 16) & 7, rb = info & (RB_A - 1);
    const bool B = (info & I_B) != 0;
#if defined(D1_DEBUG) && defined(D1_DBG2)   // bank 2: 32 = the epilogue has the last unit's partials, 33 = its epilogue done
    const bool lastu = B && j == S.n - 1 && rb == rlast;
    if (lastu && lane == 0) DBG2(32);
#endif
    if (B && !nwok) { mbar_wait(&S.cbar, 0u); nwok = true; }   // post_norm_w landed (long ago)
    float nw = 0.f;
    if (B && lane < 16) nw = 1.f + bf2f(S.nw[rb * 16 + lane]);
#if D1_EPAD
    {
      u32 pad = (u32)q ^ S.tag;
#pragma unroll
      for (int i = 0; i < D1_EPAD / 3; ++i) { pad ^= pad >> 13; pad *= 0x9E3779B1u; }   // (3 ops per step, not foldable)
      if (pad == 0x7F4A7C15u) S.ncla = (int)pad;                            // (never true in practice; keeps the chain)
    }
#endif
    float sm = 0.f;
    if (lane < 16) {
#if D1_RT   // the row's 16 warp partials in 4 vector loads, summed in warp order as before
      const float4* rr = reinterpret_cast<const float4*>(&S.red[bb][lane][0]);
      const float4 r0 = rr[0], r1 = rr[1], r2 = rr[2], r3 = rr[3];
      sm += r0.x; sm += r0.y; sm += r0.z; sm += r0.w; sm += r1.x; sm += r1.y; sm += r1.z; sm += r1.w;
      sm += r2.x; sm += r2.y; sm += r2.z; sm += r2.w; sm += r3.x; sm += r3.y; sm += r3.z; sm += r3.w;
#else
#pragma unroll
      for (int w = 0; w < NW; ++w) sm += S.red[bb][w][lane];
#endif
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&S.pempty[bb]);
#ifdef D1_DEBUG
    if (lane == 0 && first) DBGS(6);
#endif
    if (!B) {
      const float gsc = S.gsA[S.jexp[j]];
      const float upv = __shfl_down_sync(0xffffffffu, sm, 8);
      const float gt = sm * gsc, up = upv * gsc;
#if D1_EXF
      float ex;
      asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ex) : "f"(gt * -1.4426950216293334961f));
      const u32 h = (u32)f2bf(__fdividef(gt, 1.f + ex) * up);
#else
      const u32 h = (u32)f2bf(__fdividef(gt, 1.f + __expf(-gt)) * up);
#endif
      const u32 h1 = __shfl_down_sync(0xffffffffu, h, 1);
      const u32 pr = h | (h1 << 16);   // lanes 0, 2, 4, 6: (row 2k, row 2k + 1)
      const u32 w1 = __shfl_sync(0xffffffffu, pr, 2), w2 = __shfl_sync(0xffffffffu, pr, 4);
      const u32 w3 = __shfl_sync(0xffffffffu, pr, 6);
      if (lane == 0 && !discard) {   // rows rb * 8 .. + 7 = words rb * 4 .. + 3, each self-validating (no fence)
        u64* dst = p.inter + (size_t)j * (ID / 2) + rb * 4;
        const u64 T = (u64)tag << 32;
        asm volatile("st.relaxed.gpu.global.v2.b64 [%0], {%1, %2};\n" ::"l"(dst), "l"(T | pr), "l"(T | w1) : "memory");
        asm volatile("st.relaxed.gpu.global.v2.b64 [%0], {%1, %2};\n" ::"l"(dst + 2), "l"(T | w2), "l"(T | w3) : "memory");
      }
#ifdef D1_DEBUG
      if (lane == 0 && first) DBGS(7);
#endif
    } else {
#if D1_TRIG == 3
      if (firstB) pdl_trigger();
#endif
      firstB = false;
      const float v = sm * S.gsB[S.jexp[j]] * nw;
#if D1_RT >= 2
      if (!p.split && lane < 16) S.yv[j][rb - rb0][lane] = v;
#else
      if (lane < 16) S.yv[j][rb - rb0][lane] = v;
#endif
      if ((D1_YBUF || p.split) && lane < 16 && !discard) p.ybuf[(size_t)j * HD + rb * 16 + lane] = v;
      const float v8 = __shfl_down_sync(0xffffffffu, v, 8);
      float sq = v * v + v8 * v8;
      sq += __shfl_xor_sync(0xffffffffu, sq, 1);
      sq += __shfl_xor_sync(0xffffffffu, sq, 2);
      sq += __shfl_xor_sync(0xffffffffu, sq, 4);
      ssacc += sq;   // (lanes 0..7 hold the unit's sum; lane 0's copy is used)
      if (rb == rlast) {   // the CTA's last row block of job j: its sum of squares is complete
        if (lane == 0 && !discard) ss_publish(p, j, tag, ssacc);
        ssacc = 0.f;
      }
    }
#if defined(D1_DEBUG) && defined(D1_DBG2)
    if (lastu && lane == 0) DBG2(33);
#endif
#ifdef D1_DEBUG
    first = false;
#endif
  }
}
// the CTA's final combine (epilogue warp): every CTA's per-job sums of squares (relaxed loads of tagged words, re-read
// until all carry this launch's tag), summed in a fixed order, then this CTA's own output rows from its smem outputs
__device__ __forceinline__ void finish(const Params& p, Smem& S, int lane) {
  const int G = gridDim.x, n = S.n;
  const u32 tag = S.tag;
  for (int j0 = 0; j0 < n; j0 += 3) {   // up to 3 jobs per load round (5 words per job per lane: G <= 160)
    while (true) {
      u64 w[3][5];
      bool ok = true;
#pragma unroll
      for (int jj = 0; jj < 3; ++jj)
#pragma unroll
        for (int k = 0; k < 5; ++k) {
          const int j = j0 + jj, cc = lane + 32 * k;
          w[jj][k] = (u64)tag << 32;   // (absent CTAs / jobs: a valid zero)
          if (j < n && cc < G)
            asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];\n" : "=l"(w[jj][k]) : "l"(p.ssp + (size_t)j * G + cc) : "memory");
        }
#pragma unroll
      for (int jj = 0; jj < 3; ++jj)
#pragma unroll
        for (int k = 0; k < 5; ++k) ok &= (u32)(w[jj][k] >> 32) == tag;
      if (__all_sync(0xffffffffu, ok)) {
#pragma unroll
        for (int jj = 0; jj < 3; ++jj) {
          float part = 0.f;
#pragma unroll
          for (int k = 0; k < 5; ++k) part += __uint_as_float((u32)w[jj][k]);
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) part += __shfl_xor_sync(0xffffffffu, part, o);
          if (lane == 0 && j0 + jj < n) S.ssj[j0 + jj] = part;
        }
        break;
      }
      if (D1_FSLEEP > 0) __nanosleep(D1_FSLEEP);
    }
  }
  __syncwarp();
  if (lane == 0) DBGS(26);
  // r per route slot (route-slot order, as the final pass of gm_bs1), then this CTA's 16-32 output rows
  const int mask = S.mask;
  int js = -1;
  float r = 0.f;
  if (lane < 8) {
    const int e = S.sids[lane] - p.lo;
    if (e >= 0 && e < p.nloc && ((mask >> e) & 1)) {
      js = __popc((u32)mask & ((1u << e) - 1u));
      r = S.stw[lane] * rsqrtf(S.ssj[js] * (1.f / HD) + 1e-8f);
    }
  }
  const int nrow = (S.seg[5] - S.seg[4]) * 16;
  float acc = 0.f;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int j = __shfl_sync(0xffffffffu, js, s);
    const float rs = __shfl_sync(0xffffffffu, r, s);
    if (j >= 0 && lane < nrow) acc += rs * S.yv[j][lane >> 4][lane & 15];
  }
  if (lane < nrow) p.out[S.seg[4] * 16 + lane] = f2bf(acc);
  if (blockIdx.x == 0 && lane == 0) {   // every CTA has finished its units (so has read the generation): the next one
    asm volatile("st.relaxed.gpu.global.b32 [%0], %1;\n" ::"l"(p.ctl + CTL_GEN), "r"((int)tag) : "memory");
  }
  if (lane == 0) DBGS(12);
}

}  // namespace d1

using namespace d1;

extern "C" __global__ void __launch_bounds__(NTHR, 1) d1m_kernel(const __grid_constant__ Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  uint4 x0[2 * NCH];

  if (warp == W_PROD) {
    // ---------------- producer: mbarriers, speculative expert ids, the work list, the first ring units
#if D1_LOT
    if (p.zero == 7000u + D1_LOT) {  // moe-rw draw knob (never true: p.zero is 0): a code-layout anchor only
#pragma unroll
      for (int k = 0; k < (D1_LOT < CQN ? D1_LOT : CQN); ++k) S.cq[k] = k * 3 + lane;
    }
#endif
    if (lane == 0) {
      DBGS(27);
#ifdef D1_DEBUG
      u32 sm_;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_));
      DBGV(31, sm_);   // tail16: the SM this CTA runs on
#endif
    }
    const int gen = lane == 0 ? ld_weak(p.ctl + CTL_GEN) : 0;   // requested first: the inits overlap the loads
    const u32 c0 = (p.use_ptag || p.split) && lane == 0 ? (u32)ld_weak(reinterpret_cast<const int*>(p.pctr)) : 0u;
    u32 ms = load_mask(p, lane);
    if (lane == 0) {
      DBGS(0);
      for (int k = 0; k < NS; ++k) { mbar_init(&S.full[k], 1); mbar_init(&S.empty[k], NW); }
#if D1_QS
      for (int k = 0; k < NS; ++k)
        for (int i = 0; i < D1_QS; ++i) mbar_init(&S.fq[k][i], 1);
#endif
      for (int k = 0; k < NRB; ++k) { mbar_init(&S.pfull[k], NW); mbar_init(&S.pempty[k], 1); }
      for (int k = 0; k < 2; ++k) { mbar_init(&S.bsready[k], 1); mbar_init(&S.bsfree[k], NW); }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      S.spec = p.spec_check ? 0 : 1;   // no PDL predecessor: the ids read here is the real one
      S.replay = 0; S.nrep = 0; S.ncl = 0; S.ncla = 0; S.cq_c = 0; S.bnear = 0;
      for (int k = 0; k < CQN; ++k) S.cq[k] = 0;
    }
#if D1_FORCE_MISS   // (test) a wrong but possible speculative mask: one expert dropped (or one added to an empty mask)
    ms = ms ? (ms & (ms - 1u)) : 1u;
#endif
    if (lane == 0) {
      make_work(S, ms);
      S.gen = gen;
      S.tag = p.split ? (0x80000000u | (c0 / (u32)gridDim.x)) : (u32)gen + 1u;
      S.ptagv = (c0 / (u32)gridDim.x) & 0xFFFFu;
      DBGS(1);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    __syncwarp();
    asm volatile("bar.arrive %0, %1;\n" ::"n"(BAR_CLM), "n"(3 * 32) : "memory");   // claim warp + stager may start
#if D1_SEARLY   // the compute warps need only S.ptagv and the mbarrier inits (both above) for x_from_pooled
    if (p.use_ptag) asm volatile("bar.arrive %0, %1;\n" ::"n"(BAR_SETUP), "n"(N_SETUP) : "memory");
#endif
    PState ps = {0, 0, 0};
    bool more = true;
    int q = 0;
#if D1_EARLY   // (option) the first D1_EARLY units go out before the pooler-tag poll: they land as the pooler ends
    if (lane == 0)
      while (more && q < D1_EARLY && q < NS) { more = issue_next(p, S, ps, q); ++q; }
#endif
    if (p.use_ptag) {   // c12's pooler stream must be over before ours starts: its second tiles (132..) all tagged
      const u32 tg = __shfl_sync(0xffffffffu, (c0 / (u32)gridDim.x) & 0xFFFFu, 0);
      while (true) {
        int v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int tile = 132 + lane + 32 * k;
          v[k] = tile < HD / 16 ? ld_rlx(reinterpret_cast<const int*>(p.ptag) + 16 * tile) : (int)(tg << 16);
        }
        bool ok = true;
#pragma unroll
        for (int k = 0; k < 4; ++k) ok &= ((u32)v[k] >> 16) == tg;
        if (__all_sync(0xffffffffu, ok)) break;
        __nanosleep(D1_PSLEEP2);
      }
      if (lane == 0) DBGS(28);
    }
    if (lane == 0) {
      while (more && q < D1_KPRE && q < NS) { more = issue_next(p, S, ps, q); ++q; }
      DBGS(2);
    }
    __syncwarp();
#if D1_SEARLY
    if (!p.use_ptag)
#endif
    asm volatile("bar.arrive %0, %1;\n" ::"n"(BAR_SETUP), "n"(N_SETUP) : "memory");
    // the compute warps read their token-row inputs first (those small loads must not queue behind these copies)
    asm volatile("bar.sync %0, %1;\n" ::"n"(BAR_X), "n"(NW * 32 + 32) : "memory");
    if (lane == 0) {
      while (more) { more = issue_next(p, S, ps, q); ++q; }
      DBGS(17);
    }
    __syncwarp();
#if D1_TRIG == 3
    pdl_trigger();
#endif
  } else if (warp == W_CLM) {
    asm volatile("bar.sync %0, %1;\n" ::"n"(BAR_CLM), "n"(3 * 32) : "memory");
    if (lane == 0) {
      claim_pass(p, S, true);
      DBGV(30, S.ncla);
    }
    __syncwarp();
#if D1_TRIG == 3
    pdl_trigger();
#endif
  } else if (warp == W_STG) {
#if D1_TRIG == 5
    // the stager warp is the side warp: launch_dependents only after its PDL wait (c12's writes ordered before any
    // dependent's pre-wait reads); no other warp of the CTA triggers before it
    pdl_wait();
    pdl_trigger();
#endif
    asm volatile("bar.sync %0, %1;\n" ::"n"(BAR_CLM), "n"(3 * 32) : "memory");
#if D1_STAGER == 1
    stage_pass(p, S, lane);
#elif D1_STAGER == 2
    stage2_pass(p, S, lane);
#endif
    if (lane == 0) DBGS(11);   // tail16: stager done (first pass)
#if D1_TRIG == 3
    pdl_trigger();
#endif
  } else if (warp == W_EPI) {
    // landing: post_norm_w (one bulk copy) and the global scales, ahead of every weight unit
    if (lane == 0) {
      mbar_init(&S.cbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(&S.cbar)), "r"(HD * 2) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_u32(S.nw)), "l"(p.normw), "r"(HD * 2), "r"(smem_u32(&S.cbar)) : "memory");
    }
    if (lane < p.nloc) { S.gsA[lane] = __ldg(p.gsA + lane) * TWO62; S.gsB[lane] = __ldg(p.gsB + lane) * TWO62; }
    asm volatile("bar.sync %0, %1;\n" ::"n"(BAR_SETUP), "n"(N_SETUP) : "memory");
    pdl_wait();
    // after the wait: the route slots (for the final pass) and the check of the speculative mask / pooled-row tag
    const int sid = lane < 8 ? __ldcg(p.ids + lane) : 0;
    const float stw = lane < 8 ? __ldcg(p.tw + lane) : 0.f;
    const u32 c1 = (p.use_ptag || p.split) && lane == 0 ? (u32)ld_weak(reinterpret_cast<const int*>(p.pctr)) : 0u;
    if (lane < 8) { S.sids[lane] = sid; S.stw[lane] = stw; }
    if (p.spec_check) {
      const int e = sid - p.lo;
      const u32 mv = __reduce_or_sync(0xffffffffu, (lane < 8 && e >= 0 && e < p.nloc) ? (1u << e) : 0u);
      if (lane == 0) {
        S.maskv = (int)mv;
        S.ctag = 0x80000000u | (c1 / (u32)gridDim.x);
#if D1_SEARLY == 2
        const u32 pt = (c1 / (u32)gridDim.x) & 0xFFFFu;
        const bool ok = (int)mv == S.mask && (!p.use_ptag || (pt == S.ptagv && pt == S.ptagc));
#else
        const bool ok = (int)mv == S.mask && (!p.use_ptag || ((c1 / (u32)gridDim.x) & 0xFFFFu) == S.ptagv);
#endif
        sts_volatile(&S.spec, ok ? 1 : 2);
        DBGS(3);
      }
    }
    __syncwarp();
    const bool discard = lds_volatile(&S.spec) == 2;
    epilogue_pass(p, S, 0, lane, discard);
    if (lane == 0) DBGS(10);
    if (!discard) {
#if D1_TRIG == 1
      pdl_trigger();
#endif
      if (!p.split) finish(p, S, lane);
    }
    if (lane == 0) DBGS(21);   // tail16: epilogue warp done (first pass)
  } else {
    // ---------------- compute warps: the token row (after the PDL wait, or from c12's pooled rows), then the stream
    uint4 gv = make_uint4(0u, 0u, 0u, 0u);
    if (p.use_ptag) {
      gv = __ldg(reinterpret_cast<const uint4*>(p.pgain) + warp * 32 + lane);   // (an input: before anything else)
#if D1_SEARLY == 2
      const u32 cw = lane == 0 ? (u32)ld_weak(reinterpret_cast<const int*>(p.pctr)) : 0u;
      const u32 tg = (__shfl_sync(0xffffffffu, cw, 0) / (u32)gridDim.x) & 0xFFFFu;
      if (warp == 0 && lane == 0) S.ptagc = tg;   // (the epilogue reads it after BAR_SETUP)
      x_from_pooled_impl<true>(p, S, gv, warp, lane, tg);
      asm volatile("bar.arrive %0, %1;\n" ::"n"(BAR_X), "n"(NW * 32 + 32) : "memory");
#endif
    } else {
      pdl_wait();
      load_x(p, x0, warp, lane);
      asm volatile("bar.arrive %0, %1;\n" ::"n"(BAR_X), "n"(NW * 32 + 32) : "memory");
    }
    asm volatile("bar.sync %0, %1;\n" ::"n"(BAR_SETUP), "n"(N_SETUP) : "memory");
    if (p.use_ptag) {
#if D1_SEARLY != 2
      x_from_pooled_impl<false>(p, S, gv, warp, lane, 0u);
      asm volatile("bar.arrive %0, %1;\n" ::"n"(BAR_X), "n"(NW * 32 + 32) : "memory");
#endif
      frag_smem(S.xs, x0, warp, lane);
      if (warp == 0 && lane == 0) DBGS(25);
    }
    if (warp == 0 && lane == 0) DBGS(4);
    compute_pass(p, S, 0, x0, warp, lane);
    if (lane == 0 && warp == 0) DBGS(19);        // tail16: compute warp 0 done (first pass)
    if (lane == 0 && warp == NW - 1) DBGS(20);   // tail16: the last compute warp done (first pass)
#if D1_TRIG == 3
    pdl_trigger();
#endif
  }

  // ---------------- the pass is over in this warp. Common case: done. Every warp waits for the verdict (a warp that
  // left early would leave the rerun's barriers short).
  int verdict;
  while ((verdict = lds_volatile(&S.spec)) == 0) __nanosleep(64);
  if (verdict != 2) return;
  // the speculative ids were stale: the pass above computed the wrong experts and was discarded; run again on the
  // confirmed mask: the same static units, the first pass's claims (replayed), then the pool, then phase B
  asm volatile("bar.sync %0, %1;\n" ::"n"(BAR_END), "n"(NTHR) : "memory");
  if (tid == 0) {
    make_work(S, (u32)S.maskv);
    S.replay = 1;
    S.bnear = 0;
    S.nrep = S.ncl;
    S.cq_c = 0;
    for (int k = 0; k < CQN; ++k) S.cq[k] = 0;
    S.qrun = S.qend + 1;
    for (int k = 0; k < 2; ++k) {
      mbar_inval(&S.bsready[k]);
      mbar_inval(&S.bsfree[k]);
      mbar_init(&S.bsready[k], 1);
      mbar_init(&S.bsfree[k], NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (p.split) S.tag = S.ctag;
#if D1_RPTAG
    if (p.use_ptag && p.spec_check) S.ptagv = S.ctag & 0xFFFFu;   // the pooled-row tag as confirmed after the wait
#endif
    S.spec = 1;
  }
  asm volatile("bar.sync %0, %1;\n" ::"n"(BAR_SETUP2), "n"(NTHR) : "memory");
  const int q0 = S.qrun;
  if (warp == W_PROD) {
    if (lane == 0) {
      PState ps = {0, 0, 0};
      for (int q = q0; issue_next(p, S, ps, q); ++q) { }
    }
    __syncwarp();
  } else if (warp == W_CLM) {
    if (lane == 0) claim_pass(p, S, false);
    __syncwarp();
  } else if (warp == W_STG) {
#if D1_STAGER == 1
    stage_pass(p, S, lane);
#elif D1_STAGER == 2
    stage2_pass(p, S, lane);
#endif
  } else if (warp == W_EPI) {
    epilogue_pass(p, S, q0, lane, false);
#if D1_TRIG != 0
    pdl_trigger();
#endif
    if (!p.split) finish(p, S, lane);
  } else {
#if D1_RPTAG
    if (p.use_ptag) {
      const uint4 gv = __ldg(reinterpret_cast<const uint4*>(p.pgain) + warp * 32 + lane);
      x_from_pooled_impl<false>(p, S, gv, warp, lane, 0u);
      frag_smem(S.xs, x0, warp, lane);
    } else
#endif
    load_x(p, x0, warp, lane);
    compute_pass(p, S, q0, x0, warp, lane);
  }
}

// Split tail, the combine of SPLIT_TAIL.md section 3 (the formula of finish() above, operation for operation): a
// stand-in for the follower and its reference. Grid 8 x 512 threads, PDL wait first.
extern "C" __global__ void __launch_bounds__(512, 1) d1m_combine(const float* y, const float* ssf, const int* lids,
                                                                const float* wts, bf16_t* out, int G) {
  __shared__ float SSj[8], rsl[8];
  __shared__ int jsl[8];
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int e = lane < 8 ? __ldcg(lids + lane) : -1;
  const u32 bit = (lane < 8 && e >= 0 && e < 32) ? (1u << e) : 0u;
  const u32 mask = __reduce_or_sync(0xffffffffu, bit);
  const int n = __popc(mask);
  if (warp < n) {
    float part = 0.f;
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      const int c = lane + 32 * k;
      part += c < G ? __ldcg(ssf + (size_t)warp * G + c) : 0.f;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) part += __shfl_xor_sync(0xffffffffu, part, o);
    if (lane == 0) SSj[warp] = part;
  }
  __syncthreads();
  if (warp == 0 && lane < 8) {
    int js = -1;
    float r = 0.f;
    if (bit) {
      js = __popc(mask & ((1u << e) - 1u));
      r = __ldcg(wts + lane) * rsqrtf(SSj[js] * (1.f / HD) + 1e-8f);
    }
    jsl[lane] = js;
    rsl[lane] = r;
  }
  __syncthreads();
  for (int col = blockIdx.x * 512 + tid; col < HD; col += gridDim.x * 512) {
    float acc = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int j = jsl[s];
      if (j >= 0) acc += rsl[s] * __ldcg(y + (size_t)j * HD + col);
    }
    out[col] = f2bf(acc);
  }
}

extern "C" __global__ void d1m_smem(int* out) { out[0] = (int)sizeof(d1::Smem); }
'''
_cu_add("d1m", _D1M_SRC, ["d1m_kernel", "d1m_smem"],
        ["-std=c++17", "--expt-relaxed-constexpr", "-DD1_NS=3", "-DD1_TRIG=5", "-DD1_KPRE=2", "-DD1_EARLY=1",
         "-DD1_SEARLY=1", "-DD1_CBEND=24", "-DD1_CLEND=1", "-DD1_RPTAG=1", "-DD1_LOTC=16"])
D1M_NTHR = 640   # 16 compute warps + producer, epilogue, claim and stager warps
D1M_NS = 3       # = -DD1_NS: ring slots of one SC6 unit each


class _D1MParams(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint64) for n in ("wAu", "wBu", "gsA", "gsB", "normw", "x", "ids", "tw", "ctl", "inter",
                                               "ybuf", "ssp", "out", "dbg")] + \
               [(n, ctypes.c_int32) for n in ("lo", "nloc")] + [("zero", ctypes.c_uint32)] + \
               [(n, ctypes.c_int32) for n in ("spec_check", "late", "use_ptag")] + \
               [(n, ctypes.c_uint64) for n in ("ptag", "pctr", "pgain")] + [("split", ctypes.c_int32)]


def _d1m_run(d, x, ids, tw, out, lo, nloc):
    b = d["b1"]
    p = _D1MParams()
    p.wAu, p.wBu = b["wAu"].data_ptr(), b["wBu"].data_ptr()
    p.gsA, p.gsB, p.normw = b["gsA"].data_ptr(), b["gsB"].data_ptr(), b["normw"].data_ptr()
    p.x, p.ids, p.tw = x.data_ptr(), ids.data_ptr(), tw.data_ptr()
    p.ctl, p.inter, p.ybuf, p.ssp = d["ctl"].data_ptr(), d["inter"].data_ptr(), d["ybuf"].data_ptr(), d["ssp"].data_ptr()
    p.out, p.dbg = out.data_ptr(), 0
    p.lo, p.nloc, p.zero = lo, nloc, 0
    p.spec_check, p.late, p.use_ptag = 1, 0, 0
    p.ptag, p.pctr, p.pgain, p.split = 0, 0, 0, 0
    _launch(d["func"], d["nsm"], D1M_NTHR, [p], d["smem"], False, torch.cuda.current_stream())


def _d1m_kernel_fn(data, d):
    cfg = data["config"]
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"]
    if ids.dtype != torch.int32:
        ids = ids.to(torch.int32)
    ids = ids.contiguous()
    tw = data["topk_weights"].float().contiguous()
    out = torch.empty((1, HID), dtype=torch.bfloat16, device=x.device)
    _d1m_run(d, x, ids, tw, out, cfg["local_start"], cfg["local_count"])
    return out


def _d1m_prepare(weights, b1):
    """Builds d1m and checks it against moe_bs1co at M = 1 on synthetic routings (0 to 8 local experts, twice each:
    finite, rel L2 <= 1e-2, the two runs bitwise equal); any failure keeps moe_bs1co on M = 1."""
    if b1 is None or not b1.get("sc6") or b1.get("co") is None or b1["n"] != B1_LOCAL:
        return None
    dev = weights["w13"].device
    try:
        (m,) = _cu_modules(["d1m"])
        q = torch.zeros(4, dtype=torch.int32, device=dev)
        _launch(m.funcs["d1m_smem"], 1, 1, [ctypes.c_uint64(q.data_ptr())], 0, False, torch.cuda.current_stream())
        torch.cuda.synchronize()
        smem = (int(q[0]) + 127) // 128 * 128 + D1M_NS * B1_UNIT6
        nsm = torch.cuda.get_device_properties(dev).multi_processor_count
        d = {"func": m.func("d1m_kernel", smem), "smem": smem, "nsm": nsm, "b1": b1, "n": b1["n"],
             "ctl": torch.zeros(16, dtype=torch.int32, device=dev),
             "inter": torch.zeros(8 * INTER // 2, dtype=torch.int64, device=dev),
             "ybuf": torch.zeros(8 * HID, dtype=torch.float32, device=dev),
             "ssp": torch.zeros(8 * nsm, dtype=torch.int64, device=dev)}
        g = torch.Generator(device=dev).manual_seed(20261103)
        for k in range(9):
            x = torch.randn((1, HID), generator=g, device=dev).to(torch.bfloat16)
            loc = torch.randperm(B1_LOCAL, generator=g, device=dev)[:k]
            far = torch.randperm(256 - B1_LOCAL, generator=g, device=dev)[:8 - k] + B1_LOCAL
            ids = torch.cat([loc, far]).to(torch.int32).view(1, 8)
            ids = ids[:, torch.randperm(8, generator=g, device=dev)].contiguous()
            tw = (torch.rand((1, 8), generator=g, device=dev) * 0.25 + 0.01).contiguous()
            data = {"config": {"local_start": 0, "local_count": B1_LOCAL}, "hidden_states": x, "topk_ids": ids,
                    "topk_weights": tw}
            ref = _b1_kernel_fn(data, b1).double()
            o1, o2 = _d1m_kernel_fn(data, d), _d1m_kernel_fn(data, d)
            torch.cuda.synchronize()
            if not bool(torch.isfinite(o1).all()) or not torch.equal(o1, o2):
                raise RuntimeError(f"d1m selftest {k}: non-finite or not reproducible")
            rel = float((o1.double() - ref).norm() / ref.norm().clamp_min(1e-30))
            if not rel <= 1e-2:
                raise RuntimeError(f"d1m selftest {k}: rel L2 {rel:.3g} vs moe_bs1co")
        d["ctl"].zero_()
        d["inter"].zero_()
        d["ssp"].zero_()
        torch.cuda.synchronize()
        return d
    except Exception as ex:  # noqa: BLE001  (moe_bs1co keeps M = 1)
        print(f"d1m route: OFF ({ex!r:.200})", flush=True)
        return None


def prepare(weights):
    # every module of this file, compiled from its CUDA text above in parallel threads (nvcc), then the weight copies
    _cu_modules(["m3", "m3b", "b1c6", "b1c6w0", "mx", "wgs6", "d1m"])
    st = {"v3": _v3_prepare(weights), "bs1": _b1_prepare(weights), "wgs": _wg_prepare(weights)}
    st["mx"] = _mx_prepare(weights, st["bs1"])
    st["d1m"] = _d1m_prepare(weights, st["bs1"])
    return st


def kernel_fn(data, state):
    cfg = data["config"]
    x = data["hidden_states"]
    M = x.shape[0]
    b1, wg, d1 = state["bs1"], state["wgs"], state["d1m"]
    if M == 1 and d1 is not None and cfg["local_start"] == 0 and cfg["local_count"] == d1["n"]:
        return _d1m_kernel_fn(data, d1)
    if b1 is not None and M <= BS1_MAX_M and cfg["local_start"] == 0 and cfg["local_count"] <= b1["n"]:
        return _b1_kernel_fn(data, b1)
    mx = state["mx"]
    if MX_MIN_M <= M <= MX_MAX_M and mx is not None and cfg["local_start"] == 0 and cfg["local_count"] == B1_LOCAL:
        return _mx_kernel_fn(data, mx, x.contiguous(), M)
    if M >= WGS_M and wg is not None and cfg["local_start"] == wg["lo"] and cfg["local_count"] == wg["cnt"]:
        return _wg_kernel_fn(data, wg, x.contiguous(), M)
    return _v3_kernel_fn(data, state["v3"])
