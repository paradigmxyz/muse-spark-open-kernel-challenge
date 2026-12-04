"""Native-layout BF16 GEMM for small-M TP-local Muse projections.

An eight-slot TMA ring feeds the compute warps. Each warp uses m16n8k16 BF16
MMAs with FP32 accumulators; split-K cluster peers reduce through distributed
shared memory. Weights are read directly from their released [N, K] layout.
"""
from __future__ import annotations
import ctypes
import os
import torch
_SRC = r"""
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;
struct __align__(64) TMap { u64 d[16]; };
#define N_ __N__
#define K_ __K__
#define CPG __CPG__
#define CW __CW__
#define KS __KS__
#define MT __MT__
static constexpr int NC = K_ / 64;
static constexpr int NG = NC / CPG;
static constexpr int NGL = NG / KS;
static constexpr int NST = NGL < __ST__ ? NGL : __ST__;
static constexpr int WCB = 2048;
static constexpr int WGB = CPG * WCB;
static constexpr int XCB = 1024 * MT;
static constexpr int XGB = CPG * XCB;

__device__ __forceinline__ u32 smem_u32(const void* p) {
return (u32)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void mbar_wait(u32 bar, u32 parity) {
asm volatile(
"{\n\t.reg .pred P1;\n"
"OKC_WAIT:\n\t"
"mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
"@P1 bra OKC_DONE;\n"
"bra OKC_WAIT;\n"
"OKC_DONE:\n\t}" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma3d(
u32 dst, const TMap* tm, int c0, int c1, int c2, u32 bar) {
asm volatile(
"cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
" [%0], [%1, {%2, %3, %4}], [%5];"
:: "r"(dst), "l"((u64)tm), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
__device__ __forceinline__ void ldsm_x4(u32* r, u32 addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x2(u32* r, u32 addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
: "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* c, const u32* a, u32 b0, u32 b1) {
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
" {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ u16 f2bf(float v) {
u16 r;
asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v));
return r;
}

extern "C" __global__ void __launch_bounds__((CW + 1) * 32, 1) __CLUSTER_ATTR__
__KNAME__(const __grid_constant__ TMap wm, const __grid_constant__ TMap xm,
void* __restrict__ outp, int M) {
extern __shared__ __align__(1024) unsigned char sm[];
const u32 s0 = smem_u32(sm);
const u32 base = (s0 + 1023u) & ~1023u;
const u32 wb = base, xb = base + NST * WGB, bars = xb + NST * XGB;
float4* red = (float4*)(sm + (bars + 2 * NST * 8 - s0));
float4* rx = red + CW * MT * 32;
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
const int n0 = (blockIdx.x / KS) * 16;
const int rank = blockIdx.x % KS;
const int gb = rank * NGL;
if (threadIdx.x == CW * 32) {
for (int g = 0; g < 2 * NST; ++g)
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bars + 8 * g) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__syncthreads();
if (warp == CW) {
if (lane == 0) for (int g = 0; g < NGL; ++g) {
const int slot = g % NST;
const u32 bar = bars + 8 * slot;
if (g >= NST) mbar_wait(bars + 8 * (NST + slot), ((g / NST) - 1) & 1);
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
:: "r"(bar), "r"(WGB + XGB) : "memory");
tma3d(wb + slot * WGB, &wm, 0, n0, (gb + g) * CPG, bar);
tma3d(xb + slot * XGB, &xm, 0, 0, (gb + g) * CPG, bar);
}
} else {
float acc[MT][4];
#pragma unroll
for (int j = 0; j < MT; ++j) {
acc[j][0] = 0.f; acc[j][1] = 0.f; acc[j][2] = 0.f; acc[j][3] = 0.f;
}
const int ra = lane & 15, ha = lane >> 4;
const int rb = lane & 7, hb = (lane >> 3) & 1;
for (int g = warp; g < NGL; g += CW) {
mbar_wait(bars + 8 * (g % NST), (g / NST) & 1);
#pragma unroll
for (int c = 0; c < CPG; ++c) {
const u32 wc = wb + (g % NST) * WGB + c * WCB;
const u32 xc = xb + (g % NST) * XGB + c * XCB;
#pragma unroll
for (int kk = 0; kk < 4; ++kk) {
u32 a[4];
ldsm_x4(a, wc + ra * 128 + (((2 * kk + ha) ^ (ra & 7)) << 4));
#pragma unroll
for (int j = 0; j < MT; ++j) {
u32 b[2];
ldsm_x2(b, xc + (j * 8 + rb) * 128 + (((2 * kk + hb) ^ rb) << 4));
mma16816(acc[j], a, b[0], b[1]);
}
}
}
if (lane == 0)
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
:: "r"(bars + 8 * (NST + g % NST)) : "memory");
}
#pragma unroll
for (int j = 0; j < MT; ++j)
red[(warp * MT + j) * 32 + lane] =
make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
}
__syncthreads();
const int j = warp;
float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
if (j < MT) {
v = red[j * 32 + lane];
#pragma unroll
for (int w = 1; w < CW; ++w) {
const float4 u = red[(w * MT + j) * 32 + lane];
v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
}
if (rank) {
const u32 la = smem_u32(rx + ((rank - 1) * MT + j) * 32 + lane);
u32 ra2;
asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(ra2) : "r"(la));
asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};"
:: "r"(ra2), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
}
asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;"
::: "memory");
if (rank) return;
if (j < MT) {
for (int q = 0; q < KS - 1; ++q) {
const float4 u = rx[(q * MT + j) * 32 + lane];
v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
}
const int r = n0 + (lane >> 2), t = j * 8 + (lane & 3) * 2;
u16* out = (u16*)outp;
if (t < M) { out[t * N_ + r] = f2bf(v.x); out[t * N_ + r + 8] = f2bf(v.z); }
if (t + 1 < M) {
out[(t + 1) * N_ + r] = f2bf(v.y); out[(t + 1) * N_ + r + 8] = f2bf(v.w);
}
}
}
"""
# (8, 1024, 4096) is intentionally absent: the sm90 warp-split-K dispatcher
# beats tg2 there (h75 probe D: 4.59us vs 4.93us cold-L2); gemm_local falls
# through to bf16_gemm_dispatch for that shape.
_CONFIGS = {
    (8, 512, 8192): (2, 4, 8, 8),
    (16, 512, 8192): (2, 4, 4, 8),
    (16, 1024, 4096): (2, 4, 4, 8),
    (24, 512, 8192): (2, 4, 4, 8),
    (24, 1024, 4096): (2, 4, 2, 8),
    (32, 512, 8192): (2, 4, 4, 8),
    (32, 1024, 4096): (2, 4, 2, 8),
    (40, 1024, 4096): (2, 8, 2, 8),
    (64, 1024, 4096): (2, 8, 2, 8),
}
_KERNELS = {}
_CELLS = {}
_XMAPS = {}
def _map3(ptr, rows, k, box_rows, cpg):
    raw = ctypes.create_string_buffer(256)
    base = (ctypes.addressof(raw) + 63) // 64 * 64
    dims = (ctypes.c_uint64 * 3)(64, rows, k // 64)
    strides = (ctypes.c_uint64 * 2)(k * 2, 128)
    box = (ctypes.c_uint32 * 3)(64, box_rows, cpg)
    es = (ctypes.c_uint32 * 3)(1, 1, 1)
    lib = torch.cuda._utils._get_gpu_runtime_library()
    res = lib.cuTensorMapEncodeTiled(
        ctypes.c_void_p(base),
        ctypes.c_int(1),
        ctypes.c_uint32(3),
        ctypes.c_void_p(ptr),
        dims,
        strides,
        box,
        es,
        ctypes.c_int(0),
        ctypes.c_int(3),
        ctypes.c_int(2),
        ctypes.c_int(0),
    )
    if res != 0:
        raise RuntimeError(f"cuTensorMapEncodeTiled failed: {res}")
    return raw, base
def _build(weight, m, cfg):
    cpg, cw, ks, st = cfg
    n, k = weight.shape
    mt = (m + 7) // 8
    ngl = k // 64 // cpg // ks
    nst = min(st, ngl)
    smem = (
        1024
        + nst * cpg * (2048 + 1024 * mt)
        + nst * 16
        + (cw + ks - 1) * mt * 512
    )
    key = (n, k, cpg, cw, ks, mt, st)
    kern = _KERNELS.get(key)
    if kern is None:
        src = _SRC
        name = "okc_tg2_%d_%d_%d_%d_%d_%d_%d" % key
        replacements = dict(
            __N__=n,
            __K__=k,
            __CPG__=cpg,
            __CW__=cw,
            __KS__=ks,
            __MT__=mt,
            __ST__=st,
            __KNAME__=name,
            __CLUSTER_ATTR__=f"__cluster_dims__({ks}, 1, 1)",
        )
        for old, new in replacements.items():
            src = src.replace(old, str(new))
        kern = torch.cuda._compile_kernel(src, name, nvcc_options=["--std=c++17"])
        kern.set_shared_memory_config(smem)
        _KERNELS[key] = kern
    wmap = _map3(weight.data_ptr(), n, k, 16, cpg)
    return {
        "weight": weight,
        "wmap": wmap,
        "kern": kern,
        "grid": n // 16 * ks,
        "threads": (cw + 1) * 32,
        "smem": smem,
        "cpg": cpg,
        "mt": mt,
    }
def _launch(cell, x, out):
    m, k = x.shape
    rows = 8 * cell["mt"]
    key = (x.data_ptr(), m, k, cell["cpg"], rows)
    xmap = _XMAPS.get(key)
    if xmap is None:
        if len(_XMAPS) > 4096:
            _XMAPS.clear()
        xmap = _XMAPS[key] = _map3(x.data_ptr(), m, k, rows, cell["cpg"])
    a_out = ctypes.c_void_p(out.data_ptr())
    a_m = ctypes.c_int(m)
    params = (ctypes.c_void_p * 4)(
        ctypes.c_void_p(cell["wmap"][1]),
        ctypes.c_void_p(xmap[1]),
        ctypes.cast(ctypes.byref(a_out), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(a_m), ctypes.c_void_p),
    )
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    res = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(
        cell["kern"].func,
        cell["grid"],
        1,
        1,
        cell["threads"],
        1,
        1,
        cell["smem"],
        stream,
        params,
        None,
    )
    if res != 0:
        raise RuntimeError(f"cuLaunchKernel failed: {res}")
def tg2_local(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    cfg = _CONFIGS.get((x.shape[0], weight.shape[0], weight.shape[1]))
    if (
        cfg is None
        or os.environ.get("SGLANG_OKC_LOCAL_TG2", "1") == "0"
        or torch.cuda.get_device_capability(x.device) != (9, 0)
    ):
        return None
    key = (weight.data_ptr(), x.shape[0], weight.shape[0], weight.shape[1])
    cell = _CELLS.get(key)
    if cell is None:
        cell = _CELLS[key] = _build(weight, x.shape[0], cfg)
    out = torch.empty(
        (x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device
    )
    _launch(cell, x, out)
    return out
