# okc: problem=muse_bf16_proj

import concurrent.futures
from typing import TypedDict

import torch

class Weights(TypedDict):
    qkv_gate: torch.Tensor
    o: torch.Tensor
    pooler: torch.Tensor
    unpooler: torch.Tensor
    router: torch.Tensor

def _make_router():

    import os

    import torch
    from torch.utils.cpp_extension import load_inline

    os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
    RT13_MIN_M = 2
    RT13_RD = 4

    _CUDA_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define NROWS 256
#define KDIM 8192
#ifndef CL
#define CL 16
#endif
#ifndef RM
#define RM 2
#endif
#define R (16 * RM)
#define RG (NROWS / R)
#define KS (KDIM / CL)
#define NW 8
#define KPW (KS / 32 / NW)

__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
uint4 v;
asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
__device__ __forceinline__ uint4 ldg_x(const uint4* p) {
uint4 v;
asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_arrive_release() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ uint32_t cl_ctarank() {
uint32_t r;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
return r;
}
__device__ __forceinline__ float* cl_map_rank(float* p, uint32_t rank) {
unsigned long long r;
asm volatile("mapa.u64 %0, %1, %2;" : "=l"(r) : "l"(p), "r"(rank));
return reinterpret_cast<float*>(r);
}
__device__ __forceinline__ float ns_fma(float a, float b, float c) {
float d;
asm volatile("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
return d;
}

template <int NT>
__global__ void __cluster_dims__(CL, 1, 1) __launch_bounds__(256, 1)
router_kernel(const uint4* __restrict__ Wp, const uint4* __restrict__ xg, float* __restrict__ out, int m) {
constexpr int TOKB = 8 * NT;
constexpr int RP = R + 4;
constexpr int SLOTS = (TOKB + CL - 1) / CL;
__shared__ __align__(16) float red[NW][TOKB][RP];
__shared__ __align__(16) float recv[CL][SLOTS][R];

const int rank = (int)cl_ctarank();
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int g = lane >> 2, t = lane & 3;
const int rg = blockIdx.x / CL, ks = blockIdx.x % CL;
const int tok0 = blockIdx.y * TOKB;

cl_arrive_relaxed();

const uint4* wbase = Wp + (size_t)(rg * CL + ks) * (NW * KPW * RM * 4 * 32) + warp * (KPW * RM * 4 * 32) + lane;
uint4 A[KPW][RM][4];
uint4 B[KPW][NT];
const int kcol0 = ks * KS + warp * KPW * 32;

#pragma unroll
for (int q = 0; q < KPW; ++q) {
#pragma unroll
for (int j = 0; j < NT; ++j) {
const int tok = tok0 + 8 * j + g;
if (tok < m) {
B[q][j] = ldg_x(xg + (size_t)tok * (KDIM / 8) + (kcol0 + q * 32) / 8 + t);
} else {
B[q][j] = make_uint4(0u, 0u, 0u, 0u);
}
}
}
#pragma unroll
for (int q = 0; q < KPW; ++q)
#pragma unroll
for (int i = 0; i < RM; ++i)
#pragma unroll
for (int p = 0; p < 4; ++p) A[q][i][p] = ldg_stream(wbase + ((q * RM + i) * 4 + p) * 32);

float acc[RM][NT][4];
#pragma unroll
for (int i = 0; i < RM; ++i)
#pragma unroll
for (int j = 0; j < NT; ++j) {
acc[i][j][0] = 0.f; acc[i][j][1] = 0.f; acc[i][j][2] = 0.f; acc[i][j][3] = 0.f;
}

#pragma unroll
for (int q = 0; q < KPW; ++q)
#pragma unroll
for (int i = 0; i < RM; ++i)
#pragma unroll
for (int j = 0; j < NT; ++j) {

mma16816(acc[i][j], A[q][i][0].x, A[q][i][0].y, A[q][i][0].z, A[q][i][0].w, B[q][j].x, B[q][j].y);
mma16816(acc[i][j], A[q][i][2].x, A[q][i][2].y, A[q][i][2].z, A[q][i][2].w, B[q][j].x, B[q][j].y);
mma16816(acc[i][j], A[q][i][1].x, A[q][i][1].y, A[q][i][1].z, A[q][i][1].w, B[q][j].z, B[q][j].w);
mma16816(acc[i][j], A[q][i][3].x, A[q][i][3].y, A[q][i][3].z, A[q][i][3].w, B[q][j].z, B[q][j].w);
}

#pragma unroll
for (int i = 0; i < RM; ++i)
#pragma unroll
for (int j = 0; j < NT; ++j) {
const int row = 16 * i + g, tk = 8 * j + 2 * t;
red[warp][tk][row] = acc[i][j][0];
red[warp][tk + 1][row] = acc[i][j][1];
red[warp][tk][row + 8] = acc[i][j][2];
red[warp][tk + 1][row + 8] = acc[i][j][3];
}
__syncthreads();

cl_wait();

constexpr int NG = TOKB * (R / 4);
for (int idx = tid; idx < NG; idx += 256) {
const int tk = idx / (R / 4), rq = idx % (R / 4);
if (tok0 + tk < m) {
float4 s = *reinterpret_cast<const float4*>(&red[0][tk][rq * 4]);
#pragma unroll
for (int w = 1; w < NW; ++w) {
const float4 v = *reinterpret_cast<const float4*>(&red[w][tk][rq * 4]);
s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
}
float* dst = cl_map_rank(&recv[rank][tk / CL][rq * 4], (uint32_t)(tk % CL));
*reinterpret_cast<float4*>(dst) = s;
}
}
cl_arrive_release();
cl_wait();

for (int idx = tid; idx < SLOTS * R; idx += 256) {
const int slot = idx / R, r = idx % R;
const int tk = rank + CL * slot;
if (tk < TOKB && tok0 + tk < m) {
float s = 0.f;
#pragma unroll
for (int src = 0; src < CL; ++src) s += recv[src][slot][r];
out[(size_t)(tok0 + tk) * NROWS + rg * R + r] = s;
}
}
}

template <int NT>
static void launch(const uint4* W, const uint4* x, float* out, int m, cudaStream_t s) {
static bool init = false;
if (!init) {
cudaFuncSetAttribute((const void*)router_kernel<NT>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
init = true;
}
constexpr int TOKB = 8 * NT;
dim3 grid(RG * CL, (m + TOKB - 1) / TOKB);
router_kernel<NT><<<grid, 256, 0, s>>>(W, x, out, m);
}

void router_forward(torch::Tensor Wp, torch::Tensor x, torch::Tensor out) {
const int m = (int)x.size(0);
cudaStream_t s = at::cuda::getCurrentCUDAStream();
const uint4* W = reinterpret_cast<const uint4*>(Wp.data_ptr());
const uint4* xp = reinterpret_cast<const uint4*>(x.data_ptr());
float* o = reinterpret_cast<float*>(out.data_ptr());
if (m <= 8) launch<1>(W, xp, o, m, s);
else if (m <= 16) launch<2>(W, xp, o, m, s);
else if (m <= 24) launch<3>(W, xp, o, m, s);
else launch<4>(W, xp, o, m, s);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__device__ __forceinline__ float4 ns_ldg_w(const float4* p) {
float4 v;
asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];"
: "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
return v;
}
__device__ __forceinline__ uint2 ns_ldg_x2(const void* p) {
uint2 v;
asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
return v;
}
__device__ __forceinline__ float ns_bf_lo(unsigned v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float ns_bf_hi(unsigned v) { return __uint_as_float(v & 0xffff0000u); }

__global__ void __launch_bounds__(256, 1)
ns1_kernel(const float* __restrict__ W, const uint16_t* __restrict__ x, float* __restrict__ out) {
constexpr int NI = KDIM / 4 / 256;
__shared__ float red[2][256];
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const float4* wb = reinterpret_cast<const float4*>(W) + (size_t)(2 * blockIdx.x) * (KDIM / 4) + tid;
uint2 xv[NI];
float4 w0[NI], w1[NI];
#pragma unroll
for (int i = 0; i < NI; ++i) xv[i] = ns_ldg_x2(x + (i * 256 + tid) * 4);
#pragma unroll
for (int i = 0; i < NI; ++i) w0[i] = ns_ldg_w(wb + i * 256);
#pragma unroll
for (int i = 0; i < NI; ++i) w1[i] = ns_ldg_w(wb + (KDIM / 4) + i * 256);
float a0 = 0.f, a1 = 0.f;
#pragma unroll
for (int i = 0; i < NI; ++i) {
const float x0 = ns_bf_lo(xv[i].x), x1 = ns_bf_hi(xv[i].x), x2 = ns_bf_lo(xv[i].y), x3 = ns_bf_hi(xv[i].y);
a0 = ns_fma(w0[i].x, x0, a0); a0 = ns_fma(w0[i].y, x1, a0); a0 = ns_fma(w0[i].z, x2, a0); a0 = ns_fma(w0[i].w, x3, a0);
a1 = ns_fma(w1[i].x, x0, a1); a1 = ns_fma(w1[i].y, x1, a1); a1 = ns_fma(w1[i].z, x2, a1); a1 = ns_fma(w1[i].w, x3, a1);
}
red[0][tid] = a0;
red[1][tid] = a1;
__syncthreads();
if (warp < 2) {
float v = 0.f;
#pragma unroll
for (int q = 0; q < 8; ++q) v += red[warp][lane + 32 * q];
#pragma unroll
for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
if (lane == 0) out[2 * blockIdx.x + warp] = v;
}
}

template <int THR, int ROWS, int ORD, int TW>
__global__ void __launch_bounds__(THR, 1)
ns1v_kernel(const float* __restrict__ W, const uint16_t* __restrict__ x, float* __restrict__ out) {
constexpr int NI = KDIM / 4 / THR;
constexpr int NWP = THR / 32;
__shared__ float red[ROWS][THR];
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const float4* wb = reinterpret_cast<const float4*>(W) + (size_t)(ROWS * blockIdx.x) * (KDIM / 4) + tid;
uint2 xv[NI];
float4 w[ROWS][NI];
if (ORD == 0) {
#pragma unroll
for (int i = 0; i < NI; ++i) xv[i] = ns_ldg_x2(x + (i * THR + tid) * 4);
}
#pragma unroll
for (int r = 0; r < ROWS; ++r)
#pragma unroll
for (int i = 0; i < NI; ++i) w[r][i] = ns_ldg_w(wb + (size_t)r * (KDIM / 4) + i * THR);
if (ORD != 0) {
#pragma unroll
for (int i = 0; i < NI; ++i) xv[i] = ns_ldg_x2(x + (i * THR + tid) * 4);
}
float a[ROWS];
#pragma unroll
for (int r = 0; r < ROWS; ++r) a[r] = 0.f;
#pragma unroll
for (int i = 0; i < NI; ++i) {
const float x0 = ns_bf_lo(xv[i].x), x1 = ns_bf_hi(xv[i].x), x2 = ns_bf_lo(xv[i].y), x3 = ns_bf_hi(xv[i].y);
#pragma unroll
for (int r = 0; r < ROWS; ++r) {
a[r] = ns_fma(w[r][i].x, x0, a[r]); a[r] = ns_fma(w[r][i].y, x1, a[r]); a[r] = ns_fma(w[r][i].z, x2, a[r]); a[r] = ns_fma(w[r][i].w, x3, a[r]);
}
}
#pragma unroll
for (int r = 0; r < ROWS; ++r) red[r][tid] = a[r];
__syncthreads();
if (warp < ROWS) {
float v = 0.f;
#pragma unroll
for (int q = 0; q < NWP; ++q) v += red[warp][lane + 32 * q];
#pragma unroll
for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
if (lane == 0) out[ROWS * blockIdx.x + warp] = v;
}
}

void router_forward_ns(torch::Tensor W, torch::Tensor x, torch::Tensor out) {
TORCH_CHECK(x.dim() == 2 && x.size(0) == 1 && x.size(1) == KDIM && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), "router_forward_ns: x");
TORCH_CHECK(W.is_contiguous() && W.scalar_type() == torch::kFloat32 && W.numel() == (long long)NROWS * KDIM, "router_forward_ns: W");
TORCH_CHECK(out.is_contiguous() && out.scalar_type() == torch::kFloat32 && out.numel() == NROWS, "router_forward_ns: out");
cudaStream_t s = at::cuda::getCurrentCUDAStream();
const float* wp_ = W.data_ptr<float>();
const uint16_t* xp_ = reinterpret_cast<const uint16_t*>(x.data_ptr());
float* op_ = out.data_ptr<float>();
ns1v_kernel<512, 1, 0, 0><<<NROWS, 512, 0, s>>>(wp_, xp_, op_);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#ifndef RT13_SHIP_FEAT1
#define RT13_SHIP_FEAT1 128
#endif
#ifndef RT13_SHIP_FEAT2
#define RT13_SHIP_FEAT2 32903
#endif

#define RT13_FENCE(k) \
if ((FEAT >> k) & 1) __syncwarp();

__device__ __forceinline__ uint32_t rt13_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t rt13_mapa(uint32_t addr, uint32_t rank) {
uint32_t r;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
return r;
}
__device__ __forceinline__ void rt13_st_async_v4(uint32_t dst, uint32_t rb, float a, float b, float c, float d) {
asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(dst), "r"(__float_as_uint(a)), "r"(__float_as_uint(b)), "r"(__float_as_uint(c)), "r"(__float_as_uint(d)), "r"(rb)
: "memory");
}
__device__ __forceinline__ void rt13_mbar_wait(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n"
".reg .pred P1;\n"
"RT13_WAIT:\n"
"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n"
"@!P1 bra RT13_WAIT;\n"
"}\n" :: "r"(bar), "r"(parity) : "memory");
}

template <int MT, int RD, int XF, int FEAT>
__global__ void __cluster_dims__(16, 1, 1) __launch_bounds__(256, 1)
rt13_kernel(const uint4* __restrict__ Wp, const uint4* __restrict__ xg, float* __restrict__ out, int m) {
constexpr int TOKB = 16 * MT;
constexpr int ROWS_MAX = 40;
constexpr int GPT = ROWS_MAX / 4;
constexpr int RP = ROWS_MAX + 4;
extern __shared__ __align__(16) float rt13_sm[];
float (*red)[TOKB][RP] = reinterpret_cast<float (*)[TOKB][RP]>(rt13_sm);
float (*recv)[MT][ROWS_MAX] = reinterpret_cast<float (*)[MT][ROWS_MAX]>(rt13_sm + 8 * TOKB * RP);
__shared__ __align__(8) unsigned long long rbar;

const int rank = (int)cl_ctarank();
const int cl = blockIdx.x >> 4;
const int ntile = (cl < 4) ? 5 : 4;
const int tstart = (cl < 4) ? 5 * cl : 20 + 4 * (cl - 4);
const size_t base = (cl < 4) ? (size_t)(16 * cl + rank) * 5120
: (size_t)64 * 5120 + (size_t)(16 * (cl - 4) + rank) * 4096;
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int g = lane >> 2, t = lane & 3;
int owned = 0;
#pragma unroll
for (int sl = 0; sl < MT; ++sl) owned += (rank + 16 * sl < m) ? 1 : 0;


uint4 Wv[2][5][2];
uint4 Xv[2][MT][2];
const int kb0 = rank * 512 + warp * 64 + 8 * t;
if (XF) {
#pragma unroll
for (int q = 0; q < 2; ++q)
#pragma unroll
for (int mt = 0; mt < MT; ++mt)
#pragma unroll
for (int h = 0; h < 2; ++h) {
const int tok = 16 * mt + g + 8 * h;
Xv[q][mt][h] = (tok < m) ? ldg_x(xg + ((size_t)tok * KDIM + kb0 + q * 32) / 8) : make_uint4(0u, 0u, 0u, 0u);
}
}
#pragma unroll
for (int q = 0; q < 2; ++q)
#pragma unroll
for (int tl = 0; tl < 5; ++tl)
if (tl < ntile) {
#pragma unroll
for (int p = 0; p < 2; ++p)
Wv[q][tl][p] = ldg_stream(Wp + base + ((size_t)((warp * 2 + q) * ntile + tl) * 2 + p) * 32 + lane);
}
if (!XF) {
#pragma unroll
for (int q = 0; q < 2; ++q)
#pragma unroll
for (int mt = 0; mt < MT; ++mt)
#pragma unroll
for (int h = 0; h < 2; ++h) {
const int tok = 16 * mt + g + 8 * h;
Xv[q][mt][h] = (tok < m) ? ldg_x(xg + ((size_t)tok * KDIM + kb0 + q * 32) / 8) : make_uint4(0u, 0u, 0u, 0u);
}
}
if (RD == 2) {
if (tid == 0) {
const uint32_t bar = rt13_smem_u32(&rbar);
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
const uint32_t bytes = (uint32_t)owned * 16u * (uint32_t)(8 * ntile) * 4u;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
if ((FEAT >> 7) & 1) cl_arrive_relaxed();
else cl_arrive_release();
} else {
cl_arrive_relaxed();
}
RT13_FENCE(0)
RT13_FENCE(1)

float acc[5][MT][4];
#pragma unroll
for (int tl = 0; tl < 5; ++tl)
#pragma unroll
for (int mt = 0; mt < MT; ++mt) {
acc[tl][mt][0] = 0.f; acc[tl][mt][1] = 0.f; acc[tl][mt][2] = 0.f; acc[tl][mt][3] = 0.f;
}
if (MT == 2) {

#pragma unroll
for (int q = 0; q < 2; ++q)
#pragma unroll
for (int s4 = 0; s4 < 4; ++s4)
#pragma unroll
for (int tl = 0; tl < 5; ++tl)
if (tl < ntile) {
#pragma unroll
for (int mt = 0; mt < MT; ++mt) {
const uint4 x0 = Xv[q][mt][0], x1 = Xv[q][mt][1];
const uint4 hi = Wv[q][tl][0], lo = Wv[q][tl][1];
if (s4 == 0) mma16816(acc[tl][mt], x0.x, x1.x, x0.y, x1.y, hi.x, hi.y);
else if (s4 == 1) mma16816(acc[tl][mt], x0.x, x1.x, x0.y, x1.y, lo.x, lo.y);
else if (s4 == 2) mma16816(acc[tl][mt], x0.z, x1.z, x0.w, x1.w, hi.z, hi.w);
else mma16816(acc[tl][mt], x0.z, x1.z, x0.w, x1.w, lo.z, lo.w);
}
}
} else {
#pragma unroll
for (int q = 0; q < 2; ++q)
#pragma unroll
for (int tl = 0; tl < 5; ++tl)
if (tl < ntile) {
#pragma unroll
for (int mt = 0; mt < MT; ++mt) {
const uint4 x0 = Xv[q][mt][0], x1 = Xv[q][mt][1];
const uint4 hi = Wv[q][tl][0], lo = Wv[q][tl][1];
mma16816(acc[tl][mt], x0.x, x1.x, x0.y, x1.y, hi.x, hi.y);
mma16816(acc[tl][mt], x0.x, x1.x, x0.y, x1.y, lo.x, lo.y);
mma16816(acc[tl][mt], x0.z, x1.z, x0.w, x1.w, hi.z, hi.w);
mma16816(acc[tl][mt], x0.z, x1.z, x0.w, x1.w, lo.z, lo.w);
}
}
}

RT13_FENCE(15)

#pragma unroll
for (int tl = 0; tl < 5; ++tl)
if (tl < ntile) {
#pragma unroll
for (int mt = 0; mt < MT; ++mt) {
*reinterpret_cast<float2*>(&red[warp][16 * mt + g][8 * tl + 2 * t]) = make_float2(acc[tl][mt][0], acc[tl][mt][1]);
*reinterpret_cast<float2*>(&red[warp][16 * mt + g + 8][8 * tl + 2 * t]) = make_float2(acc[tl][mt][2], acc[tl][mt][3]);
}
}
__syncthreads();
RT13_FENCE(2)

cl_wait();
RT13_FENCE(3)

const int rows = 8 * ntile;
const int gpt = rows >> 2;
#pragma unroll
for (int it = 0; it < (TOKB * GPT + 255) / 256; ++it) {
const int idx = tid + 256 * it;
const int tk = idx / GPT, rq = idx - tk * GPT;
if (idx < TOKB * GPT && tk < m && rq < gpt) {
float4 s = *reinterpret_cast<const float4*>(&red[0][tk][rq * 4]);
#pragma unroll
for (int w = 1; w < 8; ++w) {
const float4 v = *reinterpret_cast<const float4*>(&red[w][tk][rq * 4]);
s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
}
if (RD != 2) {
float* dst = cl_map_rank(&recv[rank][tk >> 4][rq * 4], (uint32_t)(tk & 15));
*reinterpret_cast<float4*>(dst) = s;
} else {
const uint32_t owner = (uint32_t)(tk & 15);
rt13_st_async_v4(rt13_mapa(rt13_smem_u32(&recv[rank][tk >> 4][rq * 4]), owner), rt13_mapa(rt13_smem_u32(&rbar), owner),
s.x, s.y, s.z, s.w);
}
}
}
RT13_FENCE(4)
if (RD != 2) {
cl_arrive_release();
cl_wait();
} else {
if (owned > 0) rt13_mbar_wait(rt13_smem_u32(&rbar), 0);
}
RT13_FENCE(5)

#pragma unroll
for (int it = 0; it < (MT * ROWS_MAX + 255) / 256; ++it) {
const int idx = tid + 256 * it;
const int slot = idx / ROWS_MAX, r = idx - slot * ROWS_MAX;
const int tk = rank + 16 * slot;
if (idx < MT * ROWS_MAX && tk < m && r < rows) {
float s = 0.f;
#pragma unroll
for (int src = 0; src < 16; ++src) s += recv[src][slot][r];
out[(size_t)tk * NROWS + 8 * tstart + r] = s;
}
}
if ((FEAT >> 6) & 1) __syncthreads();
}

template <int MT, int RD, int XF, int FEAT>
static void launch_rt13(const uint4* W, const uint4* x, float* out, int m, cudaStream_t s) {
constexpr int TOKB = 16 * MT;
constexpr int SMEM = (8 * TOKB * 44 + 16 * MT * 40) * 4;
static bool init = false;
if (!init) {
cudaFuncSetAttribute((const void*)rt13_kernel<MT, RD, XF, FEAT>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
cudaFuncSetAttribute((const void*)rt13_kernel<MT, RD, XF, FEAT>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
init = true;
}
rt13_kernel<MT, RD, XF, FEAT><<<112, 256, SMEM, s>>>(W, x, out, m);
}

void router_forward_13(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, int rd) {
const int m = (int)x.size(0);
TORCH_CHECK(m >= 1 && m <= 32 && x.dim() == 2 && x.size(1) == KDIM && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), "router_forward_13: x");
TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "router_forward_13: x must be 16-byte aligned");
TORCH_CHECK(Wp.scalar_type() == torch::kBFloat16 && Wp.numel() == (long long)NROWS * KDIM * 2 && Wp.is_contiguous(), "router_forward_13: Wp");
TORCH_CHECK(out.is_contiguous() && out.scalar_type() == torch::kFloat32 && out.size(0) == m && out.size(1) == NROWS, "router_forward_13: out");
cudaStream_t s = at::cuda::getCurrentCUDAStream();
const uint4* W = reinterpret_cast<const uint4*>(Wp.data_ptr());
const uint4* xp = reinterpret_cast<const uint4*>(x.data_ptr());
float* o = reinterpret_cast<float*>(out.data_ptr());

bool done = false;
if (rd == 4) {
done = true;
if (m <= 16) launch_rt13<1, 2, 1, RT13_SHIP_FEAT1>(W, xp, o, m, s);
else launch_rt13<2, 2, 0, RT13_SHIP_FEAT2>(W, xp, o, m, s);
}
TORCH_CHECK(done, "router_forward_13: mode");
C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------------------------------------------------------- rtn: non-cluster router, m=2..32 (iteration 5, router)
__device__ __forceinline__ unsigned rtn_atom_inc15(unsigned* p) {
unsigned o;
asm volatile("atom.relaxed.gpu.global.inc.u32 %0, [%1], 15;" : "=r"(o) : "l"(p) : "memory");
return o;
}
__device__ __forceinline__ unsigned rtn_atom_add(unsigned* p, unsigned v) {
unsigned o;
asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory");
return o;
}
__device__ __forceinline__ unsigned rtn_ld_acq(const unsigned* p) {
unsigned v;
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
return v;
}
__device__ __forceinline__ void rtn_st_rel(unsigned* p, unsigned v) {
asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void rtn_red_v4(float* p, float4 v) {
asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

// 128 CTAs = 8 row groups (32 rows) x 16 K slices (512).  Warp 8 takes the group ticket at entry; the first CTA of a group zero-fills the group's
// [m x 32] output block and releases the flag (16); every CTA of the group waits for it (before the first partial is added) and decrements it.
// The ticket counter (atom.inc wrap 15) and the flag are back at 0 after every call.  cnt: 8 groups x 16 words (ticket word 0, flag word 8).
template <int MT, int XF>
__global__ void __launch_bounds__(288, 1)
rtn_kernel(const uint4* __restrict__ Wp, const uint4* __restrict__ xg, float* __restrict__ out, int m, unsigned* __restrict__ cnt) {
constexpr int TOKB = 16 * MT;
constexpr int RP = 44;
__shared__ __align__(16) float red[8][TOKB][RP];
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int rg = blockIdx.x >> 4, rank = blockIdx.x & 15;
if (warp == 8) {
unsigned tk = 0;
unsigned* tc = cnt + rg * 16;
unsigned* flag = tc + 8;
if (lane == 0) tk = rtn_atom_inc15(tc);
tk = __shfl_sync(0xffffffffu, tk, 0);
if (tk == 0) {
for (int idx = lane; idx < m * 8; idx += 32)
*reinterpret_cast<float4*>(out + (size_t)(idx >> 3) * NROWS + rg * 32 + (idx & 7) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
__threadfence();
__syncwarp();
if (lane == 0) rtn_st_rel(flag, 16u);
}
if (lane == 0) {
const long long t0 = clock64();
while (rtn_ld_acq(flag) == 0u) {
if (clock64() - t0 > 40000000ll) __trap();
}
rtn_atom_add(flag, 0xffffffffu);
}
} else {
const int g = lane >> 2, t = lane & 3;
uint4 Wv[2][4][2];
uint4 Xv[2][MT][2];
const uint4* wb = Wp + (size_t)blockIdx.x * 4096;
const int kb0 = rank * 512 + warp * 64 + 8 * t;
if (XF) {
#pragma unroll
for (int q = 0; q < 2; ++q)
#pragma unroll
for (int mt = 0; mt < MT; ++mt)
#pragma unroll
for (int h = 0; h < 2; ++h) {
const int tok = 16 * mt + g + 8 * h;
Xv[q][mt][h] = (tok < m) ? ldg_x(xg + ((size_t)tok * KDIM + kb0 + q * 32) / 8) : make_uint4(0u, 0u, 0u, 0u);
}
}
#pragma unroll
for (int q = 0; q < 2; ++q)
#pragma unroll
for (int tl = 0; tl < 4; ++tl)
#pragma unroll
for (int p = 0; p < 2; ++p)
Wv[q][tl][p] = ldg_stream(wb + ((size_t)((warp * 2 + q) * 4 + tl) * 2 + p) * 32 + lane);
if (!XF) {
#pragma unroll
for (int q = 0; q < 2; ++q)
#pragma unroll
for (int mt = 0; mt < MT; ++mt)
#pragma unroll
for (int h = 0; h < 2; ++h) {
const int tok = 16 * mt + g + 8 * h;
Xv[q][mt][h] = (tok < m) ? ldg_x(xg + ((size_t)tok * KDIM + kb0 + q * 32) / 8) : make_uint4(0u, 0u, 0u, 0u);
}
}
float acc[4][MT][4];
#pragma unroll
for (int tl = 0; tl < 4; ++tl)
#pragma unroll
for (int mt = 0; mt < MT; ++mt) {
acc[tl][mt][0] = 0.f; acc[tl][mt][1] = 0.f; acc[tl][mt][2] = 0.f; acc[tl][mt][3] = 0.f;
}
if (MT == 2) {
#pragma unroll
for (int q = 0; q < 2; ++q)
#pragma unroll
for (int s4 = 0; s4 < 4; ++s4)
#pragma unroll
for (int tl = 0; tl < 4; ++tl)
#pragma unroll
for (int mt = 0; mt < MT; ++mt) {
const uint4 x0 = Xv[q][mt][0], x1 = Xv[q][mt][1];
const uint4 hi = Wv[q][tl][0], lo = Wv[q][tl][1];
if (s4 == 0) mma16816(acc[tl][mt], x0.x, x1.x, x0.y, x1.y, hi.x, hi.y);
else if (s4 == 1) mma16816(acc[tl][mt], x0.x, x1.x, x0.y, x1.y, lo.x, lo.y);
else if (s4 == 2) mma16816(acc[tl][mt], x0.z, x1.z, x0.w, x1.w, hi.z, hi.w);
else mma16816(acc[tl][mt], x0.z, x1.z, x0.w, x1.w, lo.z, lo.w);
}
} else {
#pragma unroll
for (int q = 0; q < 2; ++q)
#pragma unroll
for (int tl = 0; tl < 4; ++tl)
#pragma unroll
for (int mt = 0; mt < MT; ++mt) {
const uint4 x0 = Xv[q][mt][0], x1 = Xv[q][mt][1];
const uint4 hi = Wv[q][tl][0], lo = Wv[q][tl][1];
mma16816(acc[tl][mt], x0.x, x1.x, x0.y, x1.y, hi.x, hi.y);
mma16816(acc[tl][mt], x0.x, x1.x, x0.y, x1.y, lo.x, lo.y);
mma16816(acc[tl][mt], x0.z, x1.z, x0.w, x1.w, hi.z, hi.w);
mma16816(acc[tl][mt], x0.z, x1.z, x0.w, x1.w, lo.z, lo.w);
}
}
#pragma unroll
for (int tl = 0; tl < 4; ++tl)
#pragma unroll
for (int mt = 0; mt < MT; ++mt) {
*reinterpret_cast<float2*>(&red[warp][16 * mt + g][8 * tl + 2 * t]) = make_float2(acc[tl][mt][0], acc[tl][mt][1]);
*reinterpret_cast<float2*>(&red[warp][16 * mt + g + 8][8 * tl + 2 * t]) = make_float2(acc[tl][mt][2], acc[tl][mt][3]);
}
}
__syncthreads();
if (warp < 8) {
const int tk = tid >> 3, rq = tid & 7;
if (tk < TOKB && tk < m) {
float4 s = *reinterpret_cast<const float4*>(&red[0][tk][rq * 4]);
#pragma unroll
for (int w = 1; w < 8; ++w) {
const float4 v = *reinterpret_cast<const float4*>(&red[w][tk][rq * 4]);
s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
}
rtn_red_v4(out + (size_t)tk * NROWS + rg * 32 + rq * 4, s);
}
}
}

void router_forward_n(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor cnt) {
const int m = (int)x.size(0);
TORCH_CHECK(m >= 1 && m <= 32 && x.dim() == 2 && x.size(1) == KDIM && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), "router_forward_n: x");
TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "router_forward_n: x must be 16-byte aligned");
TORCH_CHECK(Wp.scalar_type() == torch::kBFloat16 && Wp.numel() == (long long)NROWS * KDIM * 2 && Wp.is_contiguous(), "router_forward_n: Wp");
TORCH_CHECK(out.is_contiguous() && out.scalar_type() == torch::kFloat32 && out.size(0) == m && out.size(1) == NROWS && reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0, "router_forward_n: out");
TORCH_CHECK(cnt.scalar_type() == torch::kInt32 && cnt.numel() >= 128 && cnt.is_contiguous(), "router_forward_n: cnt");
cudaStream_t s = at::cuda::getCurrentCUDAStream();
const uint4* W = reinterpret_cast<const uint4*>(Wp.data_ptr());
const uint4* xp = reinterpret_cast<const uint4*>(x.data_ptr());
float* o = reinterpret_cast<float*>(out.data_ptr());
unsigned* c = reinterpret_cast<unsigned*>(cnt.data_ptr());
if (m <= 16) rtn_kernel<1, 1><<<128, 288, 0, s>>>(W, xp, o, m, c);
else rtn_kernel<2, 0><<<128, 288, 0, s>>>(W, xp, o, m, c);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int rt13_max_clusters() {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(112, 1, 1);
cfg.blockDim = dim3(256, 1, 1);
cfg.dynamicSmemBytes = (8 * 32 * 44 + 16 * 2 * 40) * 4;
cudaLaunchAttribute attr;
attr.id = cudaLaunchAttributeClusterDimension;
attr.val.clusterDim.x = 16;
attr.val.clusterDim.y = 1;
attr.val.clusterDim.z = 1;
cfg.attrs = &attr;
cfg.numAttrs = 1;
int n = -1;
cudaFuncSetAttribute((const void*)rt13_kernel<2, 2, 0, RT13_SHIP_FEAT2>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
cudaFuncSetAttribute((const void*)rt13_kernel<2, 2, 0, RT13_SHIP_FEAT2>, cudaFuncAttributeMaxDynamicSharedMemorySize, cfg.dynamicSmemBytes);
cudaError_t e = cudaOccupancyMaxActiveClusters(&n, (const void*)rt13_kernel<2, 2, 0, RT13_SHIP_FEAT2>, &cfg);
if (e != cudaSuccess) { cudaGetLastError(); return -2; }
return n;
}

#include <vector>
std::vector<int64_t> rt13_info() {
std::vector<int64_t> v;
cudaFuncAttributes fa;
cudaFuncGetAttributes(&fa, (const void*)rt13_kernel<1, 2, 1, RT13_SHIP_FEAT1>);
v.push_back((int64_t)fa.numRegs * 100000 + (int64_t)fa.localSizeBytes);
cudaFuncGetAttributes(&fa, (const void*)rt13_kernel<2, 2, 0, RT13_SHIP_FEAT2>);
v.push_back((int64_t)fa.numRegs * 100000 + (int64_t)fa.localSizeBytes);
return v;
}

int router_max_clusters() {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(RG * CL, 1, 1);
cfg.blockDim = dim3(256, 1, 1);
cfg.dynamicSmemBytes = 0;
cudaLaunchAttribute attr;
attr.id = cudaLaunchAttributeClusterDimension;
attr.val.clusterDim.x = CL;
attr.val.clusterDim.y = 1;
attr.val.clusterDim.z = 1;
cfg.attrs = &attr;
cfg.numAttrs = 1;
int n = -1;
cudaFuncSetAttribute((const void*)router_kernel<4>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
cudaError_t e = cudaOccupancyMaxActiveClusters(&n, (const void*)router_kernel<4>, &cfg);
if (e != cudaSuccess) { cudaGetLastError(); return -2; }
return n;
}
"""

    _CPP_SRC = """
void router_forward(torch::Tensor Wp, torch::Tensor x, torch::Tensor out);
int router_max_clusters();
void router_forward_ns(torch::Tensor W, torch::Tensor x, torch::Tensor out);
void router_forward_13(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, int rd);
int rt13_max_clusters();
std::vector<int64_t> rt13_info();
void router_forward_n(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor cnt);
"""

    CL = 16
    RM = 2
    NW = 8
    R = 16 * RM
    RG = 256 // R
    KS = 8192 // CL
    KPW = KS // 32 // NW
    KDIM = 8192

    _mod = None

    def _get_mod():
        nonlocal _mod
        if _mod is None:
            _mod = load_inline(
                name="router_v16d_mv1_rd%d_cl%d_rm%d_rtn1" % (RT13_RD, CL, RM),
                cpp_sources=_CPP_SRC,
                cuda_sources=_CUDA_SRC,
                functions=["router_forward", "router_max_clusters", "router_forward_ns", "router_forward_13", "rt13_max_clusters", "rt13_info", "router_forward_n"],
                extra_cuda_cflags=["-O3", "-DCL=%d" % CL, "-DRM=%d" % RM],
                verbose=False,
            )
        return _mod

    def _pack_router(W):
        dev = W.device
        hi = W.to(torch.bfloat16)
        lo = (W - hi.float()).to(torch.bfloat16)
        S = torch.stack([hi, lo])

        def ar(n, shape):
            return torch.arange(n, device=dev).view(shape)

        rg = ar(RG, (RG, 1, 1, 1, 1, 1, 1, 1))
        ks = ar(CL, (1, CL, 1, 1, 1, 1, 1, 1))
        w = ar(NW, (1, 1, NW, 1, 1, 1, 1, 1))
        q = ar(KPW, (1, 1, 1, KPW, 1, 1, 1, 1))
        i = ar(RM, (1, 1, 1, 1, RM, 1, 1, 1))
        part = ar(4, (1, 1, 1, 1, 1, 4, 1, 1))
        lane = ar(32, (1, 1, 1, 1, 1, 1, 32, 1))
        e8 = ar(8, (1, 1, 1, 1, 1, 1, 1, 8))
        g = lane // 4
        t = lane % 4
        h = part % 2
        islo = part // 2
        r = e8 // 2
        e = e8 % 2
        n = rg * R + i * 16 + g + 8 * (r % 2)
        k = ks * KS + (w * KPW + q) * 32 + 8 * t + 4 * h + 2 * (r // 2) + e
        P = S[islo, n, k]
        return P.contiguous()

    def _pack_13(W):
        dev = W.device
        hi = W.to(torch.bfloat16)
        lo = (W - hi.float()).to(torch.bfloat16)
        S2 = torch.stack([hi, lo])

        def ar(n, shape):
            return torch.arange(n, device=dev).view(shape)

        parts = []
        tile0 = 0
        for c in range(7):
            nt = 5 if c < 4 else 4
            r = ar(16, (16, 1, 1, 1, 1, 1, 1))
            w = ar(8, (1, 8, 1, 1, 1, 1, 1))
            q = ar(2, (1, 1, 2, 1, 1, 1, 1))
            tl = ar(nt, (1, 1, 1, nt, 1, 1, 1))
            p = ar(2, (1, 1, 1, 1, 2, 1, 1))
            lane = ar(32, (1, 1, 1, 1, 1, 32, 1))
            e = ar(8, (1, 1, 1, 1, 1, 1, 8))
            row = 8 * (tile0 + tl) + lane // 4
            k = 512 * r + 32 * (2 * w + q) + 8 * (lane % 4) + e
            parts.append(S2[p, row, k].reshape(-1))
            tile0 += nt
        out = torch.cat(parts).contiguous()
        assert out.numel() == 256 * 8192 * 2
        return out

    def _pack_n(W):
        dev = W.device
        hi = W.to(torch.bfloat16)
        lo = (W - hi.float()).to(torch.bfloat16)
        S2 = torch.stack([hi, lo])

        def ar(n, shape):
            return torch.arange(n, device=dev).view(shape)

        parts = []
        for c in range(8):
            nt = 4
            r = ar(16, (16, 1, 1, 1, 1, 1, 1))
            w = ar(8, (1, 8, 1, 1, 1, 1, 1))
            q = ar(2, (1, 1, 2, 1, 1, 1, 1))
            tl = ar(nt, (1, 1, 1, nt, 1, 1, 1))
            p = ar(2, (1, 1, 1, 1, 2, 1, 1))
            lane = ar(32, (1, 1, 1, 1, 1, 32, 1))
            e = ar(8, (1, 1, 1, 1, 1, 1, 8))
            row = 8 * (4 * c + tl) + lane // 4
            k = 512 * r + 32 * (2 * w + q) + 8 * (lane % 4) + e
            parts.append(S2[p, row, k].reshape(-1))
        out = torch.cat(parts).contiguous()
        assert out.numel() == 256 * 8192 * 2
        return out

    def _x16(x):
        if (not x.is_contiguous()) or (x.data_ptr() % 16) != 0:
            x = x.clone(memory_format=torch.contiguous_format)
        return x

    def prepare(weights):
        state = dict(weights)
        Wr = weights["router"]
        mod = _get_mod()
        state["rt13_ok"] = int(mod.rt13_max_clusters()) >= 7
        state["router_w"] = Wr.contiguous()
        state["router_pk13"] = _pack_n(Wr)
        state["router_cnt_n"] = torch.zeros(128, dtype=torch.int32, device=Wr.device)
        state["router_packed"] = _pack_router(Wr)
        hi = Wr.to(torch.bfloat16)
        lo = (Wr - hi.float()).to(torch.bfloat16)
        state["router_hi_t"] = hi.t().contiguous()
        state["router_lo_t"] = lo.t().contiguous()
        print("[prepare] router: m=1 -> custom ns kernel; m=2..32 -> %s; m=33..256 -> component rw (custom); m>256 -> library (torch.mm hi/lo bf16 pair, fp32 accumulate)"
              % ("custom rt13 cluster kernel" if state["rt13_ok"] else "custom v11 cluster kernel (rt13: 7 x cluster-16 not co-resident on this chip)"), flush=True)
        return state

    def kernel_fn(data, state):
        x = data["x"]
        cfg = data["config"]
        layer = cfg["layer"]
        if layer != "router":
            return x @ state[layer][: cfg["n"]].T
        m = x.shape[0]
        if m <= 256:
            x = _x16(x)
        if m == 1:
            out = torch.empty((1, 256), dtype=torch.float32, device=x.device)
            _get_mod().router_forward_ns(state["router_w"], x, out)
            return out
        if RT13_MIN_M <= m <= 32:
            out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
            _get_mod().router_forward_n(state["router_pk13"], x, out, state["router_cnt_n"])
            return out
        if m <= 32:
            out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
            _get_mod().router_forward(state["router_packed"], x, out)
            return out
        acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
        return acc
    return {"prepare": prepare, "kernel_fn": kernel_fn, "_get_mod": _get_mod}

def _make_sa():

    import os

    import torch
    from torch.utils.cpp_extension import load_inline

    QKV = [(5, 4, 4, 2, 2, 1, 30, 1), (6, 2, 4, 4, 2, 1, 24, 1)]
    QKV_R2 = [(5, 4, 4, 2, 2, 1, 30, 1, 1), (6, 2, 4, 4, 2, 1, 24, 1)]
    CONFIG = {
        (0, 1): QKV_R2, (0, 8): QKV, (0, 16): QKV,
    }

    CPP_SRC = r"""
#include <torch/extension.h>
torch::Tensor skinny_run(torch::Tensor x, torch::Tensor wp, torch::Tensor out, int64_t sel, int64_t N, int64_t K,
                         torch::Tensor exk, torch::Tensor exw, torch::Tensor exn, int64_t ebase);
int64_t max_clusters(int64_t sel, int64_t N, int64_t K);
torch::Tensor slice8_run(torch::Tensor x, torch::Tensor wp, torch::Tensor out);
torch::Tensor swapab_run(torch::Tensor x, torch::Tensor wp, torch::Tensor out, int64_t sel);
torch::Tensor slice16_run(torch::Tensor x, torch::Tensor wp, torch::Tensor out);
"""

    CUDA_HEAD = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <string>

__device__ __forceinline__ uint4 ldg_w(const uint4* p) {
uint4 r;
asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
return r;
}

__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
uint32_t b0, uint32_t b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {

asm volatile(
"{\n"
".reg .pred P1;\n"
".reg .u32 cnt;\n"
"mov.u32 cnt, 0;\n"
"LAB_WAIT:\n"
"mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
"@P1 bra DONE;\n"
"add.u32 cnt, cnt, 1;\n"
"setp.gt.u32 P1, cnt, 3000000;\n"
"@P1 trap;\n"
"bra LAB_WAIT;\n"
"DONE:\n"
"}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ uint32_t cluster_ctarank() {
uint32_t r;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
return r;
}
__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.aligned;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
__device__ __forceinline__ uint32_t mapa(uint32_t addr, uint32_t rank) {
uint32_t r;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
return r;
}
__device__ __forceinline__ void st_cluster_f32(uint32_t addr, float v) {
asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(addr), "f"(v) : "memory");
}
__device__ __forceinline__ void st_cluster_v2f32(uint32_t addr, float a, float b) {
asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};" :: "r"(addr), "f"(a), "f"(b) : "memory");
}

__device__ __forceinline__ void st_async_v2f32(uint32_t addr, float a, float b, uint32_t mbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
:: "r"(addr), "f"(a), "f"(b), "r"(mbar) : "memory");
}

__device__ __forceinline__ uint4 dec8lh(uint32_t S0, uint32_t S1, uint32_t X, uint32_t HK) {
const uint32_t H0 = (X & 0x87878787u) | HK;
const uint32_t H1 = (__funnelshift_r(X, X, 4) & 0x87878787u) | HK;
uint4 r;
r.x = __byte_perm(S0, H0, 0x5140u);
r.y = __byte_perm(S0, H0, 0x7362u);
r.z = __byte_perm(S1, H1, 0x5140u);
r.w = __byte_perm(S1, H1, 0x7362u);
return r;
}
__device__ __forceinline__ uint4 dec8(uint32_t S0, uint32_t S1, uint32_t Nw) {
uint4 r;
r.x = (__byte_perm(S0, 0, 0x1100) & 0x807F807Fu) | ((Nw << 7) & 0x07800780u) | 0x20002000u;
r.y = (__byte_perm(S0, 0, 0x3322) & 0x807F807Fu) | ((Nw << 3) & 0x07800780u) | 0x20002000u;
r.z = (__byte_perm(S1, 0, 0x1100) & 0x807F807Fu) | ((Nw >> 1) & 0x07800780u) | 0x20002000u;
r.w = (__byte_perm(S1, 0, 0x3322) & 0x807F807Fu) | ((Nw >> 5) & 0x07800780u) | 0x20002000u;
return r;
}

constexpr int EXC_CAP = 128;

template <int NT, int RW, int KW, int S, int G, int COMP>
struct Lay {
static constexpr int H = RW * 16;
static constexpr int MT = NT * 8;
static constexpr int HS = H / S;
static constexpr int Hs = H + 4;
static __host__ __device__ size_t x_pitch(int K) { return (size_t)(K / S) * 2 + 64; }
static __host__ __device__ size_t x_bytes(int K) { return (size_t)MT * x_pitch(K); }
static __host__ __device__ size_t off_bar(int K) { return (x_bytes(K) + 127) & ~(size_t)127; }
static __host__ __device__ size_t off_red(int K) { return off_bar(K) + 128; }
static __host__ __device__ size_t red_bytes() { return (size_t)KW * MT * Hs * 4; }
static __host__ __device__ size_t off_recv(int K) { return (off_red(K) + red_bytes() + 127) & ~(size_t)127; }
static __host__ __device__ size_t recv_bytes() { return S > 1 ? (size_t)S * KW * MT * HS * 4 : 0; }
static __host__ __device__ size_t off_ex(int K) { return (off_recv(K) + recv_bytes() + 127) & ~(size_t)127; }
static __host__ __device__ size_t ex_bytes() { return COMP ? (size_t)2 * MT * H * 4 : 0; }
static __host__ __device__ size_t off_et(int K) { return off_ex(K) + ex_bytes(); }
static __host__ __device__ size_t total(int K) { return off_et(K) + (COMP ? (size_t)2 * EXC_CAP * 4 : 0); }
};

template <int NT, int RW, int KW, int S, int DEPTH, int G, int EPI, int COMP, int RED2 = 0>
__global__ void __launch_bounds__(RW * KW * 32 + (COMP ? 32 : 0), 1)
skinny_kernel(const __nv_bfloat16* __restrict__ x, const uint4* __restrict__ wp,
__nv_bfloat16* __restrict__ out, int m, int N, int K,
const int* __restrict__ exk, const float* __restrict__ exw, const int* __restrict__ exn, int ebase, unsigned hk)
{
using L = Lay<NT, RW, KW, S, G, COMP>;
static_assert(!COMP || S == 1 || EPI == 1, "compressed path needs the CTA-local reduction");
constexpr int H = L::H;
constexpr int NTHR = RW * KW * 32 + (COMP ? 32 : 0);
constexpr int MT = L::MT;
constexpr int HS = L::HS;
constexpr int Hs = L::Hs;
extern __shared__ __align__(1024) unsigned char smem[];

const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int rw = warp % RW, kw = warp / RW;
const int cl = blockIdx.x / S, split = blockIdx.x % S;
const int NR = N / 16, Cn = gridDim.x / S, NC = K / 32;
const int rt_lo = (cl * NR) / Cn, RT = ((cl + 1) * NR) / Cn - rt_lo;
const bool active = rw < RT && warp < RW * KW;
constexpr int UC = COMP ? 2 : 1;
constexpr int BLK = COMP ? 96 : 64;
constexpr int NW = COMP ? 3 : 2;
const int KR = K / S;
const int nc = KR / 32;
const int nu = nc / UC;
const int cpw = nu / KW;
const int gi = cpw / G;
const uint32_t xs_u32 = smem_u32(smem);
const uint32_t bar_u32 = smem_u32(smem + L::off_bar(K));
const uint32_t pitch = (uint32_t)L::x_pitch(K);
float* red = reinterpret_cast<float*>(smem + L::off_red(K));

float* exs = reinterpret_cast<float*>(smem + L::off_ex(K));
float* exwv = exs + MT * H;
if constexpr (COMP) {
for (int i = tid; i < 2 * MT * H; i += NTHR) exs[i] = 0.f;
}
if (tid == 0) {
#pragma unroll
for (int gg = 0; gg < G; ++gg) mbar_init(bar_u32 + 8 * gg, 1);
if constexpr (RED2) mbar_init(bar_u32 + 64, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
if constexpr (RED2) mbar_expect_tx(bar_u32 + 64, (uint32_t)(S * m * ((RT * 16) / S) * 4));
}
__syncthreads();
if constexpr (S > 1) cluster_arrive_relaxed();

if (warp == 0) {
const uint32_t grp_bytes = (uint32_t)gi * KW * UC * 64;
if (lane == 0) {
#pragma unroll
for (int gg = 0; gg < G; ++gg) mbar_expect_tx(bar_u32 + 8 * gg, (uint32_t)m * grp_bytes);
}
__syncwarp();
if (lane < m) {
const __nv_bfloat16* src = x + (size_t)lane * K + (size_t)split * KR;
#pragma unroll
for (int gg = 0; gg < G; ++gg)
bulk_g2s(xs_u32 + lane * pitch + gg * grp_bytes, src + (size_t)gg * (grp_bytes / 2), grp_bytes,
bar_u32 + 8 * gg);
}
}

const uint4* wbase = wp + ((size_t)rt_lo * (NC / UC) + (size_t)split * nu * RT + (size_t)kw * RT + rw) * BLK + lane;
const int wstep = KW * RT * BLK;
uint4 wr[DEPTH][NW];
#pragma unroll
for (int d = 0; d < DEPTH; ++d) {
if (active && d < cpw) {
#pragma unroll
for (int q = 0; q < NW; ++q) wr[d][q] = ldg_w(wbase + (size_t)d * wstep + 32 * q);
}
}
if constexpr (COMP) {

if (warp == RW * KW) {
int* ekeys = reinterpret_cast<int*>(smem + L::off_et(K));
float* ewv = reinterpret_cast<float*>(ekeys + EXC_CAP);
const int nexc = exn[blockIdx.x];
for (int e = lane; e < nexc; e += 32) { ekeys[e] = exk[blockIdx.x * EXC_CAP + e]; ewv[e] = exw[blockIdx.x * EXC_CAP + e]; }
__syncwarp();
#pragma unroll 1
for (int gg = 0; gg < G; ++gg) mbar_wait(bar_u32 + 8 * gg, 0);
if (lane < m) {
for (int e = 0; e < nexc; ++e) {
const int key = ekeys[e];
const int erow = key >> 16, ek = key & 0xFFFF;
const float xv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(smem + (size_t)lane * pitch + 2 * ek));
exs[lane * H + erow] += xv;
exwv[lane * H + erow] += ewv[e] * xv;
}
}
}
}

if constexpr (RED2) { __syncwarp(); cluster_wait(); }
float acc[NT][4];
#pragma unroll
for (int nt = 0; nt < NT; ++nt) { acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f; }

const int g = lane >> 2, t = lane & 3;
const unsigned char* xlane = smem + (size_t)g * pitch + t * 16;
for (int gidx = 0; gidx < (active ? G : 0); ++gidx) {
mbar_wait(bar_u32 + 8 * gidx, 0);
for (int ib = gidx * gi; ib < (gidx + 1) * gi; ib += DEPTH) {
#pragma unroll
for (int d = 0; d < DEPTH; ++d) {
const int i = ib + d;
if constexpr (!COMP) {
const uint4 a = wr[d][0];
const uint4 b = wr[d][1];
uint4 xb[NT];
const int lc = i * KW + kw;
#pragma unroll
for (int nt = 0; nt < NT; ++nt)
xb[nt] = *reinterpret_cast<const uint4*>(xlane + (size_t)nt * 8 * pitch + lc * 64);
if (i + DEPTH < cpw) {
wr[d][0] = ldg_w(wbase + (size_t)(i + DEPTH) * wstep);
wr[d][1] = ldg_w(wbase + (size_t)(i + DEPTH) * wstep + 32);
}
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
mma16816(acc[nt], a.x, b.x, a.y, b.y, xb[nt].x, xb[nt].y);
mma16816(acc[nt], a.z, b.z, a.w, b.w, xb[nt].z, xb[nt].w);
}
} else {
const uint4 w0 = wr[d][0], w1 = wr[d][1], w2 = wr[d][2];
uint4 xb0[NT], xb1[NT];
const int lc0 = (i * KW + kw) * 2;
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
xb0[nt] = *reinterpret_cast<const uint4*>(xlane + (size_t)nt * 8 * pitch + lc0 * 64);
xb1[nt] = *reinterpret_cast<const uint4*>(xlane + (size_t)nt * 8 * pitch + (lc0 + 1) * 64);
}
if (i + DEPTH < cpw) {
#pragma unroll
for (int q = 0; q < 3; ++q) wr[d][q] = ldg_w(wbase + (size_t)(i + DEPTH) * wstep + 32 * q);
}
const uint4 a0 = dec8lh(w0.x, w0.y, w2.x, hk), b0 = dec8lh(w0.z, w0.w, w2.y, hk);
const uint4 a1 = dec8lh(w1.x, w1.y, w2.z, hk), b1 = dec8lh(w1.z, w1.w, w2.w, hk);
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
mma16816(acc[nt], a0.x, b0.x, a0.y, b0.y, xb0[nt].x, xb0[nt].y);
mma16816(acc[nt], a0.z, b0.z, a0.w, b0.w, xb0[nt].z, xb0[nt].w);
mma16816(acc[nt], a1.x, b1.x, a1.y, b1.y, xb1[nt].x, xb1[nt].y);
mma16816(acc[nt], a1.z, b1.z, a1.w, b1.w, xb1[nt].z, xb1[nt].w);
}
}
}
}
}

const float sc = __int_as_float((ebase + 63) << 23);
const float wdec = __int_as_float(ebase << 23);

if constexpr (S == 1 || EPI == 1) {
if (active) {
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
for (int e = 0; e < 4; ++e) {
const int row = rw * 16 + g + ((e >> 1) << 3);
const int tok = nt * 8 + 2 * t + (e & 1);
red[(size_t)(kw * MT + tok) * Hs + row] = acc[nt][e];
}
}
}
__syncthreads();
}
const int NP = RT * 8;
const int HSr = (RT * 16) / S;
const int Hrow0 = rt_lo * 16;
if constexpr (S == 1) {
const float2* red2 = reinterpret_cast<const float2*>(red);
for (int idx = tid; idx < m * NP; idx += NTHR) {
const int tok = idx / NP, p = idx - tok * NP;
float2 v = red2[((0 * MT + tok) * Hs) / 2 + p];
#pragma unroll
for (int j = 1; j < KW; ++j) {
float2 u = red2[((j * MT + tok) * Hs) / 2 + p];
v.x += u.x; v.y += u.y;
}
if constexpr (COMP) {
v.x = (v.x * sc - wdec * exs[tok * H + 2 * p]) + exwv[tok * H + 2 * p];
v.y = (v.y * sc - wdec * exs[tok * H + 2 * p + 1]) + exwv[tok * H + 2 * p + 1];
}
*reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * N + Hrow0 + 2 * p) = __floats2bfloat162_rn(v.x, v.y);
}
} else {
const uint32_t rank = cluster_ctarank();
float* recv = reinterpret_cast<float*>(smem + L::off_recv(K));
const uint32_t recv_addr = smem_u32(recv);
if constexpr (!RED2) cluster_wait();
if constexpr (EPI == 1) {
const float2* red2 = reinterpret_cast<const float2*>(red);
for (int idx = tid; idx < m * NP; idx += NTHR) {
const int tok = idx / NP, p = idx - tok * NP;
float2 v = red2[((0 * MT + tok) * Hs) / 2 + p];
#pragma unroll
for (int j = 1; j < KW; ++j) {
float2 u = red2[((j * MT + tok) * Hs) / 2 + p];
v.x += u.x; v.y += u.y;
}
if constexpr (COMP) {
v.x = (v.x * sc - wdec * exs[tok * H + 2 * p]) + exwv[tok * H + 2 * p];
v.y = (v.y * sc - wdec * exs[tok * H + 2 * p + 1]) + exwv[tok * H + 2 * p + 1];
}
const int row = 2 * p;
int q = 0;
#pragma unroll
for (int s2 = 1; s2 < S; ++s2) q += (row >= s2 * HSr);
const int lr = row - q * HSr;
if constexpr (RED2) st_async_v2f32(mapa(recv_addr + (uint32_t)(((split * MT + tok) * HS + lr) * 4), (uint32_t)q), v.x, v.y, mapa(bar_u32 + 64, (uint32_t)q));
else st_cluster_v2f32(mapa(recv_addr + (uint32_t)(((split * MT + tok) * HS + lr) * 4), (uint32_t)q), v.x, v.y);
}
} else if (active) {
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
for (int e = 0; e < 4; ++e) {
const int row = rw * 16 + g + ((e >> 1) << 3);
const int tok = nt * 8 + 2 * t + (e & 1);
int q = 0;
#pragma unroll
for (int s2 = 1; s2 < S; ++s2) q += (row >= s2 * HSr);
const int lr = row - q * HSr;

st_cluster_f32(mapa(recv_addr + (uint32_t)((((split * KW + kw) * MT + tok) * HS + lr) * 4), (uint32_t)q),
acc[nt][e]);
}
}
}
if constexpr (RED2) { mbar_wait(bar_u32 + 64, 0); }
else { cluster_arrive(); cluster_wait(); }
constexpr int NS = EPI == 1 ? S : S * KW;
const int row0 = (int)rank * HSr;
const int hp = HSr / 2;
for (int idx = tid; idx < m * hp; idx += NTHR) {
const int tok = idx / hp, lp = idx - tok * hp;
float2 sum = make_float2(0.f, 0.f);
#pragma unroll
for (int sl = 0; sl < NS; ++sl) {
const float2 u = *reinterpret_cast<const float2*>(recv + (size_t)(sl * MT + tok) * HS + 2 * lp);
sum.x += u.x; sum.y += u.y;
}
*reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * N + Hrow0 + row0 + 2 * lp) =
__floats2bfloat162_rn(sum.x, sum.y);
}
}
}

template <int NT, int RW, int KW, int S, int DEPTH, int G, int EPI, int CN, int COMP, int RED2 = 0>
static void run_cfg(const __nv_bfloat16* x, const uint4* wp, __nv_bfloat16* out, int m, int N, int K, cudaStream_t st,
const int* exk, const float* exw, const int* exn, int ebase)
{
constexpr int H = RW * 16;
using L = Lay<NT, RW, KW, S, G, COMP>;
TORCH_CHECK(N % 16 == 0, "N not a multiple of 16");
TORCH_CHECK(((N / 16) + CN - 1) / CN <= RW && (N / 16) / CN >= 1, "row tiles per cluster out of range");
TORCH_CHECK(K % (32 * S * KW * G * DEPTH * (COMP ? 2 : 1)) == 0, "K not divisible by pipeline step");
TORCH_CHECK((((N / 16) / CN) * 16) % (2 * S) == 0, "tile height not divisible by split");
TORCH_CHECK((K / S / 32) % 2 == 0, "pitch rule");
const size_t smem = L::total(K);
auto kern = skinny_kernel<NT, RW, KW, S, DEPTH, G, EPI, COMP, RED2>;
static bool attr_done = false;
if (!attr_done) {
TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) == cudaSuccess,
"cudaFuncSetAttribute failed");
attr_done = true;
}
cudaLaunchConfig_t lc = {};
lc.gridDim = dim3(CN * S, 1, 1);
lc.blockDim = dim3(RW * KW * 32 + (COMP ? 32 : 0), 1, 1);
lc.dynamicSmemBytes = smem;
lc.stream = st;
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = S;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
lc.attrs = attr;
lc.numAttrs = (S > 1) ? 1 : 0;
cudaError_t e = cudaLaunchKernelEx(&lc, kern, x, wp, out, m, N, K, exk, exw, exn, ebase, 0x20202020u);
TORCH_CHECK(e == cudaSuccess, "skinny launch failed: ", cudaGetErrorString(e));
}

constexpr int SWARP = 16;

__device__ __forceinline__ uint4 ldg_w8(const uint4* p) {
uint4 r;
asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
return r;
}
__device__ __forceinline__ uint4 ldg_x8(const uint4* p) {
uint4 r;
asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
return r;
}

__global__ void __launch_bounds__(SWARP * 32, 1)
slice8_kernel(const __nv_bfloat16* __restrict__ x, const uint4* __restrict__ wp, __nv_bfloat16* __restrict__ out, int m)
{
constexpr int KDIM = 4096, NCH = KDIM / 32 / SWARP;
__shared__ float red[SWARP][8][8];
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int g = lane >> 2, t = lane & 3;
const uint4* wbase = wp + ((size_t)(blockIdx.x * SWARP + warp) * NCH) * 32 + lane;
uint4 wv[NCH];
#pragma unroll
for (int c = 0; c < NCH; ++c) wv[c] = ldg_w8(wbase + c * 32);
uint4 xv[NCH];
if (g < m) {
const uint4* xb = reinterpret_cast<const uint4*>(x + (size_t)g * KDIM + warp * (NCH * 32) + 8 * t);
#pragma unroll
for (int c = 0; c < NCH; ++c) xv[c] = ldg_x8(xb + c * 4);
} else {
#pragma unroll
for (int c = 0; c < NCH; ++c) xv[c] = make_uint4(0, 0, 0, 0);
}
float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int c = 0; c < NCH; ++c) {
mma16816(acc, xv[c].x, 0u, xv[c].y, 0u, wv[c].x, wv[c].y);
mma16816(acc, xv[c].z, 0u, xv[c].w, 0u, wv[c].z, wv[c].w);
}

*reinterpret_cast<float2*>(&red[warp][g][2 * t]) = make_float2(acc[0], acc[1]);
__syncthreads();
if (tid < m * 4) {
const int tok = tid >> 2, rp = tid & 3;
float2 s = make_float2(0.f, 0.f);
#pragma unroll
for (int w = 0; w < SWARP; ++w) {
const float2 u = *reinterpret_cast<const float2*>(&red[w][tok][2 * rp]);
s.x += u.x; s.y += u.y;
}
*reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * 1024 + blockIdx.x * 8 + 2 * rp) = __floats2bfloat162_rn(s.x, s.y);
}
}

template <int R8, int NCH, int TM, int D, int N>
__global__ void __launch_bounds__(SWARP * 32, 1)
swapab_kernel(const __nv_bfloat16* __restrict__ x, const uint4* __restrict__ wp, __nv_bfloat16* __restrict__ out, int m)
{
constexpr int K = SWARP * NCH * 32;
constexpr int U = R8 * NCH;
constexpr int ROWS = R8 * 8;
__shared__ __align__(16) float red[SWARP * TM * 8 * ROWS];
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int g = lane >> 2, t = lane & 3;
const uint4* wbase = wp + ((size_t)(blockIdx.x * SWARP + warp) * U) * 32 + lane;
uint4 wv[D];
#pragma unroll
for (int i = 0; i < D; ++i) wv[i] = ldg_w8(wbase + (size_t)i * 32);
uint4 xv[NCH][TM];
#pragma unroll
for (int h = 0; h < TM; ++h) {
const int tok = g + 8 * h;
if (tok < m) {
const uint4* xb = reinterpret_cast<const uint4*>(x + (size_t)tok * K + warp * (NCH * 32) + 8 * t);
#pragma unroll
for (int c = 0; c < NCH; ++c) xv[c][h] = ldg_x8(xb + c * 4);
} else {
#pragma unroll
for (int c = 0; c < NCH; ++c) xv[c][h] = make_uint4(0, 0, 0, 0);
}
}
float acc[R8][4];
#pragma unroll
for (int r = 0; r < R8; ++r) { acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f; }
#pragma unroll
for (int idx = 0; idx < U; ++idx) {
const int c = idx / R8, r8 = idx % R8;
const uint4 w = wv[idx % D];
if (idx + D < U) wv[idx % D] = ldg_w8(wbase + (size_t)(idx + D) * 32);
const uint4 x0 = xv[c][0];
const uint4 x1 = TM > 1 ? xv[c][TM > 1 ? 1 : 0] : make_uint4(0, 0, 0, 0);
mma16816(acc[r8], x0.x, x1.x, x0.y, x1.y, w.x, w.y);
mma16816(acc[r8], x0.z, x1.z, x0.w, x1.w, w.z, w.w);
}
#pragma unroll
for (int r = 0; r < R8; ++r) {
*reinterpret_cast<float2*>(&red[(warp * TM * 8 + g) * ROWS + r * 8 + 2 * t]) = make_float2(acc[r][0], acc[r][1]);
if (TM > 1)
*reinterpret_cast<float2*>(&red[(warp * TM * 8 + g + 8) * ROWS + r * 8 + 2 * t]) = make_float2(acc[r][2], acc[r][3]);
}
__syncthreads();
const float2* red2 = reinterpret_cast<const float2*>(red);
for (int idx = tid; idx < m * (ROWS / 2); idx += SWARP * 32) {
const int tok = idx / (ROWS / 2), p = idx - tok * (ROWS / 2);
float2 s = make_float2(0.f, 0.f);
#pragma unroll
for (int w = 0; w < SWARP; ++w) {
const float2 u = red2[((w * TM * 8 + tok) * ROWS) / 2 + p];
s.x += u.x; s.y += u.y;
}
*reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * N + blockIdx.x * ROWS + 2 * p) = __floats2bfloat162_rn(s.x, s.y);
}
}

template <int NT, int RW, int KW, int S, int DEPTH, int G, int EPI, int CN, int COMP, int RED2 = 0>
static int max_clusters_cfg(int N, int K) {
using L = Lay<NT, RW, KW, S, G, COMP>;
const size_t smem = L::total(K);
auto kern = skinny_kernel<NT, RW, KW, S, DEPTH, G, EPI, COMP, RED2>;
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
cudaLaunchConfig_t lc = {};
lc.gridDim = dim3(CN * S, 1, 1);
lc.blockDim = dim3(RW * KW * 32 + (COMP ? 32 : 0), 1, 1);
lc.dynamicSmemBytes = smem;
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = S;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
lc.attrs = attr;
lc.numAttrs = (S > 1) ? 1 : 0;
int nc = 1 << 20;
if (S > 1 && cudaOccupancyMaxActiveClusters(&nc, (void*)kern, &lc) != cudaSuccess) nc = 0;
return nc;
}
"""

    CUDA_TAIL = r"""
torch::Tensor skinny_run(torch::Tensor x, torch::Tensor wp, torch::Tensor out, int64_t sel, int64_t N, int64_t K,
                         torch::Tensor exk, torch::Tensor exw, torch::Tensor exn, int64_t ebase)
{
    const int m = (int)x.size(0);
    TORCH_CHECK(m >= 1 && m <= 32, "m out of range");
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    const uint4* wpp = reinterpret_cast<const uint4*>(wp.data_ptr());
    const int* ekp = exk.data_ptr<int>();
    const float* ewp = exw.data_ptr<float>();
    const int* enp = exn.data_ptr<int>();
    const int eb = (int)ebase;
    __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    switch (sel) {
@@CASES@@
        default: TORCH_CHECK(false, "unsupported config");
    }
    return out;
}


torch::Tensor slice8_run(torch::Tensor x, torch::Tensor wp, torch::Tensor out)
{
    const int m = (int)x.size(0);
    TORCH_CHECK(m >= 1 && m <= 8 && x.size(1) == 4096, "slice8: bad shape");
    slice8_kernel<<<128, SWARP * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()), reinterpret_cast<const uint4*>(wp.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), m);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "slice8 launch failed");
    return out;
}

// unpooler slice at m <= 8 on 64 CTAs x 16 rows (half the x re-reads of slice8_run, all 16 weight loads per lane in flight at once)
torch::Tensor slice16_run(torch::Tensor x, torch::Tensor wp, torch::Tensor out)
{
    const int m = (int)x.size(0);
    TORCH_CHECK(m >= 1 && m <= 8 && x.size(1) == 4096 && out.size(1) == 1024, "slice16: bad shape");
    swapab_kernel<2, 8, 1, 16, 1024><<<64, SWARP * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()), reinterpret_cast<const uint4*>(wp.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), m);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "slice16 launch failed");
    return out;
}

torch::Tensor swapab_run(torch::Tensor x, torch::Tensor wp, torch::Tensor out, int64_t sel)
{
    const int m = (int)x.size(0);
    TORCH_CHECK(m >= 1 && m <= 8 && x.size(1) == 1024 && out.size(1) == 8192, "swapab: bad shape");
    switch (sel) {
        case 0:
            swapab_kernel<8, 2, 1, 8, 8192><<<8192 / 64, SWARP * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()), reinterpret_cast<const uint4*>(wp.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), m);
            break;
        default: TORCH_CHECK(false, "unsupported config");
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "swapab launch failed");
    return out;
}

int64_t max_clusters(int64_t sel, int64_t N, int64_t K)
{
    switch (sel) {
@@OCC@@
        default: TORCH_CHECK(false, "unsupported config");
    }
    return 0;
}
"""

    _NT_IDX = {1: 0, 8: 1, 16: 2, 32: 3}
    _SHAPES = {0: (2304, 8192), 1: (8192, 1024), 2: (4096, 8192), 3: (8192, 4096), 4: (1024, 4096)}

    _CANDS = [(cell, mb, cfg) for (cell, mb), cfgs in sorted(CONFIG.items()) for cfg in cfgs]

    def _build_src():
        cases, occs = [], []
        for cid, (cell, mb, cfg) in enumerate(_CANDS):
            rw, kw, s, depth, g, epi, cn, comp = cfg[:8]
            ntc = max(1, mb // 8)
            args = f"{ntc}, {rw}, {kw}, {s}, {depth}, {g}, {epi}, {cn}, {comp}"
            if len(cfg) > 8:
                args += f", {cfg[8]}"
            cases.append(f"        case {cid}: run_cfg<{args}>(xp, wpp, op, m, (int)N, (int)K, st, ekp, ewp, enp, eb); break;")
            occs.append(f"        case {cid}: return max_clusters_cfg<{args}>((int)N, (int)K);")
        tail = CUDA_TAIL.replace("@@CASES@@", "\n".join(cases)).replace("@@OCC@@", "\n".join(occs))
        return CUDA_HEAD + tail

    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    _ext = load_inline(
        name="skinny_a_lh_" + format(abs(hash(tuple((c, m, tuple(g)) for c, m, g in _CANDS))) % (1 << 32), "08x"),
        cpp_sources=CPP_SRC,
        cuda_sources=_build_src(),
        functions=["skinny_run", "max_clusters", "slice8_run", "swapab_run", "slice16_run"],
        extra_cuda_cflags=["-O3", "-std=c++20"],
        verbose=False,
    )

    _LAYER_CELL = {"qkv_gate": 0, "o": 1, "pooler": 2, "unpooler": 3}
    _CELL_LAYER = {0: "qkv_gate", 1: "o", 2: "pooler", 3: "unpooler", 4: "unpooler"}

    EXC_CAP = 128

    def _repack(w, s, cn):
        n, k = w.shape
        nr, nc = n // 16, k // 32 // s
        parts = []
        for c in range(cn):
            lo, hi = c * nr // cn, (c + 1) * nr // cn
            v = w[lo * 16:hi * 16].reshape(hi - lo, 2, 8, s, nc, 4, 8)
            parts.append(v.permute(3, 4, 0, 1, 2, 5, 6).reshape(-1))
        return torch.cat(parts).view(n, k)

    def _wrap32(v):
        return ((v + (1 << 31)) % (1 << 32)) - (1 << 31)

    def _pack_comp(w, s, cn):
        n, k = w.shape
        nr, nct = n // 16, k // 32
        w16 = w.view(torch.int16).to(torch.int32) & 0xFFFF
        E = (w16 >> 7) & 0xFF
        hist = torch.bincount(E.reshape(-1), minlength=256)
        csum = hist.cumsum(0)
        ebase = int((csum[16:256] - csum[1:241]).argmax()) + 1
        c = E - ebase
        esc = (c < 1) | (c > 15) | (E == 0) | (E == 255)
        cc = torch.where(esc, torch.zeros_like(c), c).to(torch.int64)
        sg = torch.where(esc, torch.zeros_like(c), (w16 >> 15) & 1).to(torch.int64)
        lb = torch.where(esc, torch.zeros_like(c), ((cc & 1) << 7) | (w16 & 0x7F)).to(torch.int64)
        lbg = lb.reshape(nr, 2, 8, nct, 4, 8)
        sgg = sg.reshape(nr, 2, 8, nct, 4, 8)
        ccg = cc.reshape(nr, 2, 8, nct, 4, 8)
        S0 = _wrap32(lbg[..., 0] | (lbg[..., 1] << 8) | (lbg[..., 2] << 16) | (lbg[..., 3] << 24))
        S1 = _wrap32(lbg[..., 4] | (lbg[..., 5] << 8) | (lbg[..., 6] << 16) | (lbg[..., 7] << 24))
        Nw = torch.zeros_like(S0)
        for e in range(8):
            el = e & 3
            c321 = ccg[..., e] >> 1
            if e < 4:
                Nw = Nw | (sgg[..., e] << (8 * el + 7)) | (c321 << (8 * el))
            else:
                Nw = Nw | (c321 << (8 * el + 4)) | (sgg[..., e] << ((8 * el + 11) & 31))
        Nw = _wrap32(Nw)
        S0p, S1p, Np = (a.permute(0, 3, 2, 4, 1) for a in (S0, S1, Nw))
        X = torch.stack([S0p[..., 0], S1p[..., 0], S0p[..., 1], S1p[..., 1]], -1)
        seg0, seg1 = X[:, 0::2], X[:, 1::2]
        seg2 = torch.cat([Np[:, 0::2], Np[:, 1::2]], -1)
        T = torch.stack([seg0, seg1, seg2], 2).reshape(nr, nct // 2, 3, 32, 4).to(torch.int32)
        npair = nct // 2 // s
        parts = []
        for cl in range(cn):
            lo, hi = cl * nr // cn, (cl + 1) * nr // cn
            v = T[lo:hi].reshape(hi - lo, s, npair, 3, 32, 4)
            parts.append(v.permute(1, 2, 0, 3, 4, 5).reshape(-1))
        packed = torch.cat(parts)
        idx = esc.nonzero()
        rows, ks = idx[:, 0], idx[:, 1]
        rt = rows // 16
        cl = ((rt + 1) * cn - 1) // nr
        lo = (cl * nr) // cn
        kr = k // s
        sp = ks // kr
        cta = cl * s + sp
        key = ((rows - lo * 16) << 16) | (ks - sp * kr)
        wv = w.float()[rows, ks]
        order = torch.sort(cta, stable=True).indices
        cta_s, key_s, w_s = cta[order], key[order], wv[order]
        counts = torch.bincount(cta, minlength=cn * s)
        starts = counts.cumsum(0) - counts
        pos = torch.arange(cta_s.numel(), device=w.device) - starts[cta_s]
        ok = int(counts.max()) <= EXC_CAP and ebase <= 191
        exk = torch.zeros(cn * s * EXC_CAP, dtype=torch.int32, device=w.device)
        exw = torch.zeros(cn * s * EXC_CAP, dtype=torch.float32, device=w.device)
        if ok:
            exk[cta_s * EXC_CAP + pos] = key_s.to(torch.int32)
            exw[cta_s * EXC_CAP + pos] = w_s
        exn = counts.to(torch.int32)
        if ok:
            _check_comp(w16, E, packed, ebase, s, cn, nr, nct)
        return packed, ebase, exk, exw, exn, ok

    def _check_comp(w16, E, packed, ebase, s, cn, nr, nct):
        dev = w16.device
        gen = torch.Generator(device=dev).manual_seed(1234)
        ns = 20000
        nu = nct // 2
        nu_s = nu // s
        cl = torch.randint(0, cn, (ns,), generator=gen, device=dev)
        lo = (cl * nr) // cn
        rtn = ((cl + 1) * nr) // cn - lo
        sp = torch.randint(0, s, (ns,), generator=gen, device=dev)
        pi = torch.randint(0, nu_s, (ns,), generator=gen, device=dev)
        rw = (torch.rand(ns, generator=gen, device=dev) * rtn).long()
        lane = torch.randint(0, 32, (ns,), generator=gen, device=dev)
        cq = torch.randint(0, 2, (ns,), generator=gen, device=dev)
        h = torch.randint(0, 2, (ns,), generator=gen, device=dev)
        block = lo * nu + sp * nu_s * rtn + (pi * rtn + rw)
        base = block * 384
        o1 = base + cq * 128 + lane * 4 + 2 * h
        S0 = packed[o1].long() & 0xFFFFFFFF
        S1 = packed[o1 + 1].long() & 0xFFFFFFFF
        Nv = packed[base + 256 + lane * 4 + 2 * cq + h].long() & 0xFFFFFFFF
        g, t = lane >> 2, lane & 3
        row = (lo + rw) * 16 + h * 8 + g
        chunk = sp * (nct // s) + 2 * pi + cq
        bad = 0
        for e in range(8):
            lbb = ((S0 if e < 4 else S1) >> (8 * (e % 4))) & 0xFF
            el = e % 4
            if e < 4:
                sgb, c321 = (Nv >> (8 * el + 7)) & 1, (Nv >> (8 * el)) & 7
            else:
                sgb, c321 = (Nv >> ((8 * el + 11) & 31)) & 1, (Nv >> (8 * el + 4)) & 7
            code = (c321 << 1) | (lbb >> 7)
            got = (sgb << 15) | (lbb & 0x7F) | ((code + 64) << 7)
            kk = chunk * 32 + 8 * t + e
            wb = w16[row, kk].long()
            Eb = (wb >> 7) & 0xFF
            escb = ((Eb - ebase) < 1) | ((Eb - ebase) > 15)
            want = torch.where(escb, torch.full_like(wb, 0x2000), (wb & 0x807F) | ((Eb - ebase + 64) << 7))
            bad += int((got != want).sum())
        if bad:
            raise RuntimeError(f"compressed layout check failed: {bad} mismatching samples")

    def prepare(weights):
        state = dict(weights)
        wps = {}
        sel = {}
        dummy = (torch.zeros(1, dtype=torch.int32, device="cuda"), torch.zeros(1, dtype=torch.float32, device="cuda"),
                 torch.zeros(1, dtype=torch.int32, device="cuda"))
        cid = 0
        for (cell, mb), cfgs in sorted(CONFIG.items()):
            layer = _CELL_LAYER[cell]
            n, k = _SHAPES[cell]
            chosen = None
            for cfg in cfgs:
                this = cid
                cid += 1
                rw, kw, s, depth, g, epi, cn, comp = cfg[:8]
                if chosen is not None:
                    continue
                if s > 1 and _ext.max_clusters(this, n, k) < cn:
                    continue
                key = (layer, n, s, cn, comp)
                if key not in wps:
                    w = weights[layer][:n].contiguous()
                    if comp:
                        packed, ebase, exk, exw, exn, ok = _pack_comp(w, s, cn)
                        wps[key] = (packed, exk, exw, exn, ebase) if ok else None
                    else:
                        wps[key] = (_repack(w, s, cn),) + dummy + (0,)
                if wps[key] is not None:
                    chosen = (this, wps[key])
            if chosen is not None:
                sel[(cell, mb)] = chosen
        state["sel"] = sel
        w = weights["unpooler"][:1024].contiguous()
        state["wp_slice"] = w.reshape(128, 8, 16, 8, 4, 8).permute(0, 2, 3, 1, 4, 5).contiguous().reshape(1024, 4096)
        state["wp_slice16"] = w.reshape(64, 2, 8, 16, 8, 4, 8).permute(0, 3, 4, 1, 2, 5, 6).contiguous().reshape(1024, 4096)
        wo = weights["o"].contiguous()
        state["wp_o"] = wo.reshape(128, 8, 8, 16, 2, 4, 8).permute(0, 3, 4, 1, 2, 5, 6).contiguous().reshape(8192, 1024)
        return state

    def _cell(layer, n, m):
        if layer == "unpooler":
            if n == 1024 and m <= 8:
                return 4
            if n == 8192:
                return 3
            return -1
        return _LAYER_CELL[layer]

    def kernel_fn(data, state):
        x, cfg = data["x"], data["config"]
        layer, n = cfg["layer"], cfg["n"]
        m = x.shape[0]
        if not x.is_contiguous() or x.data_ptr() % 16 != 0:
            x = x.clone(memory_format=torch.contiguous_format)
        if layer == "router":
            return x.float() @ state["router"][:n].T
        if m <= 8 and layer == "unpooler" and n == 1024:
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            if m >= 2:
                return _ext.slice16_run(x, state["wp_slice16"], out)
            return _ext.slice8_run(x, state["wp_slice"], out)
        if m <= 8 and layer == "o":
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            return _ext.swapab_run(x, state["wp_o"], out, 0)
        cell = _cell(layer, n, m) if m <= 32 else -1
        mb = 1 if m == 1 else (8 if m <= 8 else (16 if m <= 16 else 32))
        ent = state["sel"].get((cell, mb)) if cell >= 0 else None
        if ent is None:
            return x @ state[layer][:n].T
        cid, (wp, exk, exw, exn, ebase) = ent
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        return _ext.skinny_run(x, wp, out, cid, n, cfg["k"], exk, exw, exn, ebase)
    return {"prepare": prepare, "kernel_fn": kernel_fn}

def _make_sb():

    import os
    from typing import TypedDict

    import torch
    import torch.nn.functional as F
    from torch.utils.cpp_extension import load_inline


    class Weights(TypedDict):
        qkv_gate: torch.Tensor
        o: torch.Tensor
        pooler: torch.Tensor
        unpooler: torch.Tensor
        router: torch.Tensor

    class Config(TypedDict):
        m: int
        n: int
        k: int
        layer: str

    class Inputs(TypedDict):
        x: torch.Tensor
        config: Config

    _CPP = r"""
void run(int64_t vid, at::Tensor x, at::Tensor w, at::Tensor out, int64_t m, at::Tensor scratch, at::Tensor counters, at::Tensor dbg, double scale);
void pack_c(at::Tensor w, at::Tensor out, int64_t K, int64_t S, int64_t NIT, int64_t KBS, int64_t ebase, int64_t G, int64_t RT, int64_t ilv, int64_t lh, int64_t rot);
void pack_s(at::Tensor w, at::Tensor out, int64_t K, int64_t NIT, int64_t KBS, int64_t NTL, int64_t RV, int64_t ebase, int64_t G, int64_t ilv);
std::vector<std::string> variants();
void init_all();
void noop(int64_t n);
"""

    _CUDA = r"""#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <dlfcn.h>
#include <cstdint>
#include <string>
#include <vector>

namespace {

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void fence_mbar_init() {
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n"
".reg .pred P1;\n"
".reg .u32 cnt;\n"
"mov.u32 cnt, 0;\n"
"LAB_WAIT:\n"
"mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
"@P1 bra DONE;\n"
"add.u32 cnt, cnt, 1;\n"
"setp.gt.u32 P1, cnt, 3000000;\n"
"@P1 trap;\n"
"bra LAB_WAIT;\n"
"DONE:\n"
"}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_wait_spin(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n"
".reg .pred P1;\n"
".reg .u32 cnt;\n"
"mov.u32 cnt, 0;\n"
"LAB_SPIN:\n"
"mbarrier.test_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
"@P1 bra DONE_SPIN;\n"
"add.u32 cnt, cnt, 1;\n"
"setp.gt.u32 P1, cnt, 30000000;\n"
"@P1 trap;\n"
"bra LAB_SPIN;\n"
"DONE_SPIN:\n"
"}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
asm volatile(
"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void bulk_prefetch_l2(const void* src, uint32_t bytes) {
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint32_t bar) {
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void lds128(uint32_t addr, uint32_t (&r)[4]) {
asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void lds64(uint32_t addr, uint32_t (&r)[2]) {
asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t (&r)[4]) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ uint32_t lds32(uint32_t addr) {
uint32_t v;
asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(addr) : "memory");
return v;
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
uint32_t b0, uint32_t b1) {
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t cluster_ctarank() {
uint32_t r;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
return r;
}
__device__ __forceinline__ void cluster_arrive_relaxed() {
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}
__device__ __forceinline__ void cluster_arrive() {
asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");
}
__device__ __forceinline__ void cluster_wait() {
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
}
__device__ __forceinline__ uint32_t mapa(uint32_t addr, uint32_t rank) {
uint32_t r;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
return r;
}
__device__ __forceinline__ void st_cluster_f32(uint32_t addr, float v) {
asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(addr), "f"(v) : "memory");
}
__device__ __forceinline__ uint32_t ld_acquire(const unsigned* p) {
uint32_t v;
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
return v;
}

template <int MT_, int N_, int K_, int R16_, int NWR_, int WK_, int S_, int KQ_, int NSTAGE_, int MODE_,
int DBG_ = 0, int ILV_ = 0>
struct Cfg {
static constexpr int MT = MT_, N = N_, K = K_, R16 = R16_, NWR = NWR_, WK = WK_, S = S_, KQ = KQ_,
NSTAGE = NSTAGE_, MODE = MODE_, DBG = DBG_, ILV = ILV_;
static constexpr int R = R16 * 16;
static constexpr int G = N / R;
static constexpr int KC = K / S;
static constexpr int NIT = KC / (KQ * 32);
static constexpr int RTW = R16 / NWR;
static constexpr int NWC = NWR * WK;
static constexpr int NT = (NWC + 1) * 32;
static constexpr int RO = R / S;
static constexpr int SW = S * WK;
static constexpr int TOKP = MT * 8;
static constexpr int WST = R16 * KQ * 1024;
static constexpr int XST = KQ * TOKP * 64;
static constexpr int RED = (MODE == 1) ? SW * TOKP * RO * 4 : 0;
static constexpr int OFF_X = NSTAGE * WST;
static constexpr int OFF_RED = OFF_X + NSTAGE * XST;
static constexpr int OFF_BAR = OFF_RED + RED;
static constexpr int SMEM = OFF_BAR + 2 * NSTAGE * 8;
static constexpr int NCTA = G * S;
static constexpr int MINB = (NCTA > 132) ? 2 : 1;
static constexpr long SCRATCH = (MODE == 2) ? (long)G * S * SW * TOKP * RO * 4 : 0;
static_assert(N % R == 0, "N");
static_assert(K % (S * KQ * 32) == 0, "K");
static_assert(R16 % NWR == 0, "rows");
static_assert(KQ % WK == 0, "kq");
static_assert(R % S == 0, "ro");
static_assert(SMEM <= 232448, "smem");
static_assert(NCTA <= 132 || SMEM <= 113 * 1024, "co-residency");
static_assert(MODE != 0 || (S == 1 && WK == 1), "mode0");
static_assert(MODE == 0 || S > 1, "mode>0");
static_assert(S <= 8, "S");
};

template <class C>
__global__ void __launch_bounds__(C::NT, C::MINB)
proj_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
__nv_bfloat16* __restrict__ out, int m, float* __restrict__ scratch,
unsigned* __restrict__ counters, unsigned long long* __restrict__ dbg) {
extern __shared__ __align__(128) uint8_t smem_raw[];
const uint32_t sbase = smem_u32(smem_raw);
const int tid = threadIdx.x;
const int warp = tid >> 5, lane = tid & 31;
const int g = lane >> 2, c = lane & 3;
uint32_t rank = 0;
if constexpr (C::MODE == 1) rank = cluster_ctarank();
else if constexpr (C::S > 1) rank = blockIdx.x % C::S;
const int gr = blockIdx.x / C::S;
const uint32_t bar_full = sbase + C::OFF_BAR;
const uint32_t bar_empty = bar_full + C::NSTAGE * 8;

const size_t region = (size_t)gr * C::S + rank;
const int kbase = (int)rank * C::KC;
const __nv_bfloat16* wsrc;
size_t wstride;
if constexpr (C::ILV) { wsrc = w + region * (size_t)(C::WST / 2); wstride = (size_t)C::NCTA * (C::WST / 2); }
else { wsrc = w + region * ((size_t)C::R * C::KC); wstride = (size_t)(C::WST / 2); }

if (warp == C::NWC) {
if (lane == 0) {
#pragma unroll
for (int s = 0; s < C::NSTAGE; ++s) {
mbar_init(bar_full + 8 * s, 1 + 32);
mbar_init(bar_empty + 8 * s, C::NWC);
}
fence_mbar_init();
}
__syncwarp();
const int nitems = m * (C::KQ * 4);
for (int it = 0; it < (C::NIT < C::NSTAGE ? C::NIT : C::NSTAGE); ++it) {
const uint32_t fb = bar_full + 8 * it;
if (lane == 0) {
mbar_expect_tx(fb, C::WST);
bulk_g2s(sbase + it * C::WST, wsrc + (size_t)it * wstride, C::WST, fb);
}
const uint32_t xs = sbase + C::OFF_X + it * C::XST;
const __nv_bfloat16* xg = x + kbase + it * (C::KQ * 32);
for (int i = lane; i < nitems; i += 32) {
const int tok = i / (C::KQ * 4);
const int j = i % (C::KQ * 4);
const int kq = j >> 2, ch = j & 3;
cp_async16(xs + kq * (C::TOKP * 64) + tok * 64 + ch * 16,
xg + (size_t)tok * C::K + kq * 32 + ch * 8);
}
cp_async_mbar_arrive(fb);
}
}
__syncthreads();
if constexpr (C::DBG == 1) return;
if constexpr (C::MODE == 1) cluster_arrive_relaxed();

const int wr = warp / C::WK;
const int wk = warp % C::WK;
float acc[C::RTW][C::MT][4];
#pragma unroll
for (int a = 0; a < C::RTW; ++a)
#pragma unroll
for (int b = 0; b < C::MT; ++b)
#pragma unroll
for (int e = 0; e < 4; ++e) acc[a][b][e] = 0.f;

if (warp == C::NWC) {

int slot = 0;
uint32_t ph = 1;
const int nitems = m * (C::KQ * 4);
for (int it = C::NSTAGE; it < C::NIT; ++it) {
mbar_wait(bar_empty + 8 * slot, ph ^ 1);
const uint32_t fb = bar_full + 8 * slot;
if (lane == 0) {
mbar_expect_tx(fb, C::WST);
bulk_g2s(sbase + slot * C::WST, wsrc + (size_t)it * wstride, C::WST, fb);
}
const uint32_t xs = sbase + C::OFF_X + slot * C::XST;
const __nv_bfloat16* xg = x + kbase + it * (C::KQ * 32);
for (int i = lane; i < nitems; i += 32) {
const int tok = i / (C::KQ * 4);
const int j = i % (C::KQ * 4);
const int kq = j >> 2, ch = j & 3;
cp_async16(xs + kq * (C::TOKP * 64) + tok * 64 + ch * 16,
xg + (size_t)tok * C::K + kq * 32 + ch * 8);
}
cp_async_mbar_arrive(fb);
if (++slot == C::NSTAGE) { slot = 0; ph ^= 1; }
}
} else {

int slot = 0;
uint32_t ph = 0;
for (int it = 0; it < C::NIT; ++it) {
mbar_wait(bar_full + 8 * slot, ph);
if constexpr (C::DBG != 2) {
const uint32_t wbase = sbase + slot * C::WST;
const uint32_t xbase = sbase + C::OFF_X + slot * C::XST;
#pragma unroll
for (int q = 0; q < C::KQ / C::WK; ++q) {
const int kq = q * C::WK + wk;
uint32_t bf[C::MT][4];
#pragma unroll
for (int nt = 0; nt < C::MT; ++nt)
lds128(xbase + kq * (C::TOKP * 64) + nt * 512 + lane * 16, bf[nt]);
#pragma unroll
for (int rt = 0; rt < C::RTW; ++rt) {
const int unit = (wr * C::RTW + rt) * C::KQ + kq;
uint32_t a0[4], a1[4];
lds128(wbase + unit * 1024 + lane * 16, a0);
lds128(wbase + unit * 1024 + 512 + lane * 16, a1);
#pragma unroll
for (int nt = 0; nt < C::MT; ++nt) {
mma_bf16(acc[rt][nt], a0[0], a1[0], a0[1], a1[1], bf[nt][0], bf[nt][1]);
mma_bf16(acc[rt][nt], a0[2], a1[2], a0[3], a1[3], bf[nt][2], bf[nt][3]);
}
}
}
__syncwarp();
}
if (lane == 0) mbar_arrive(bar_empty + 8 * slot);
if (++slot == C::NSTAGE) { slot = 0; ph ^= 1; }
}
}
if constexpr (C::DBG == 2 || C::DBG == 3) return;

if constexpr (C::MODE == 0) {
if (warp < C::NWC) {
#pragma unroll
for (int rt = 0; rt < C::RTW; ++rt)
#pragma unroll
for (int hh = 0; hh < 2; ++hh)
#pragma unroll
for (int nt = 0; nt < C::MT; ++nt)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int rr = (wr * C::RTW + rt) * 16 + g + hh * 8;
const int tok = nt * 8 + 2 * c + e;
if (tok < m)
out[(size_t)tok * C::N + (size_t)gr * C::R + rr] = __float2bfloat16_rn(acc[rt][nt][hh * 2 + e]);
}
}
} else {
if constexpr (C::MODE == 1) cluster_wait();
const uint32_t red_base = sbase + C::OFF_RED;
if (warp < C::NWC) {
const int slotid = (int)rank * C::WK + wk;
#pragma unroll
for (int rt = 0; rt < C::RTW; ++rt)
#pragma unroll
for (int hh = 0; hh < 2; ++hh) {
const int rr = (wr * C::RTW + rt) * 16 + g + hh * 8;
const int q = rr / C::RO;
const int lr = rr - q * C::RO;
#pragma unroll
for (int nt = 0; nt < C::MT; ++nt)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int tok = nt * 8 + 2 * c + e;
const float v = acc[rt][nt][hh * 2 + e];
if (tok < m) {
if constexpr (C::MODE == 1) {
st_cluster_f32(mapa(red_base + (uint32_t)(((slotid * C::TOKP + tok) * C::RO + lr) * 4),
(uint32_t)q), v);
} else {
__stcg(scratch + ((((size_t)gr * C::S + q) * C::SW + slotid) * C::TOKP + tok) * C::RO + lr, v);
}
}
}
}
}
if constexpr (C::MODE == 1) {
cluster_arrive();
cluster_wait();
} else {
__syncthreads();
if (tid == 0) {
__threadfence();
const unsigned old = atomicAdd(counters + gr * 32, 1u);
const unsigned target = (old | (C::S - 1)) + 1u;
uint32_t spins = 0;
while ((int)(ld_acquire(counters + gr * 32) - target) < 0) {
if (++spins > (1u << 26)) __trap();
}
}
__syncthreads();
}
const float* red = reinterpret_cast<const float*>(smem_raw + C::OFF_RED);
for (int idx = tid; idx < C::RO * m; idx += C::NT) {
const int tok = idx / C::RO;
const int lr = idx - tok * C::RO;
float vals[C::SW];
#pragma unroll
for (int s = 0; s < C::SW; ++s) {
if constexpr (C::MODE == 1) vals[s] = red[(s * C::TOKP + tok) * C::RO + lr];
else vals[s] = __ldcg(scratch + ((((size_t)gr * C::S + rank) * C::SW + s) * C::TOKP + tok) * C::RO + lr);
}
float sum = 0.f;
#pragma unroll
for (int s = 0; s < C::SW; ++s) sum += vals[s];
out[(size_t)tok * C::N + (size_t)gr * C::R + rank * C::RO + lr] = __float2bfloat16_rn(sum);
}
}
}

template <class C>
void launch(const at::Tensor& x, const at::Tensor& w, at::Tensor& out, int m, float* scratch,
unsigned* counters, unsigned long long* dbg, float  ) {
TORCH_CHECK(m >= 1 && m <= C::TOKP, "m out of range for this variant");
TORCH_CHECK(x.size(0) == m && x.size(1) == C::K, "bad x shape");
TORCH_CHECK(((uintptr_t)x.data_ptr() & 15) == 0 && ((uintptr_t)w.data_ptr() & 15) == 0, "alignment");
cudaLaunchConfig_t lc = {};
lc.gridDim = dim3(C::NCTA, 1, 1);
lc.blockDim = dim3(C::NT, 1, 1);
lc.dynamicSmemBytes = C::SMEM;
lc.stream = c10::cuda::getCurrentCUDAStream().stream();
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = C::S;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
lc.attrs = attr;
lc.numAttrs = (C::MODE == 1) ? 1 : 0;
auto e = cudaLaunchKernelEx(&lc, proj_kernel<C>, (const __nv_bfloat16*)x.data_ptr(),
(const __nv_bfloat16*)w.data_ptr(), (__nv_bfloat16*)out.data_ptr(), m, scratch,
counters, dbg);
TORCH_CHECK(e == cudaSuccess, "cudaLaunchKernelEx failed: ", cudaGetErrorString(e));
}

using RunFn = void (*)(const at::Tensor&, const at::Tensor&, at::Tensor&, int, float*, unsigned*,
unsigned long long*, float);
using InitFn = void (*)();

struct Variant {
std::string name;
int N, K, G, R16, S, KQ, NIT, MODE, MT, SMEM, NCTA;
long scratch;
RunFn run;
InitFn init;
int kind = 0;
int ilv = 0;
};

std::vector<Variant>& table() {
static std::vector<Variant> t;
return t;
}

template <class C>
void init_attr() {
auto e = cudaFuncSetAttribute(proj_kernel<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute failed");
}

template <class C>
void reg(const std::string& name) {
table().push_back(Variant{name + "_mt" + std::to_string(C::MT), C::N, C::K, C::G, C::R16, C::S, C::KQ, C::NIT,
C::MODE, C::MT, C::SMEM, C::NCTA, C::SCRATCH, &launch<C>, &init_attr<C>, 0, C::ILV});
}

__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
asm volatile(
"cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
:: "r"(dst), "l"((uint64_t)map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void prefetch_tmap(const CUtensorMap* map) {
asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)map) : "memory");
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int NN> __device__ __forceinline__ void wgmma_wait() {
asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(NN) : "memory");
}
__device__ __forceinline__ uint64_t make_desc(uint32_t addr) {
uint64_t d = 0;
d |= (uint64_t)((addr & 0x3FFFF) >> 4);
d |= (uint64_t)1 << 16;
d |= (uint64_t)64 << 32;
d |= (uint64_t)1 << 62;
return d;
}
template <int NN> struct WG;
//WGMMA//

template <int TOKP_, int N_, int K_, int MB_, int S_, int KBS_, int NSTAGE_, int MODE_, int DBG_ = 0,
int ILV_ = 0, int TL_ = 0>
struct WCfg {
static constexpr int TOKP = TOKP_, N = N_, K = K_, MB = MB_, S = S_, KBS = KBS_, NSTAGE = NSTAGE_,
MODE = MODE_, DBG = DBG_, ILV = ILV_, TL = TL_;
static constexpr int R = 64 * MB;
static constexpr int G = N / R;
static constexpr int KC = K / S;
static constexpr int NIT = KC / (KBS * 64);
static constexpr int NT = 160;
static constexpr int RO = R / S;
static constexpr int WST = MB * KBS * 8192;
static constexpr int XST = KBS * TOKP * 128;
static constexpr int ACC = MB * (TOKP / 2);
static constexpr int RED = (MODE == 1) ? S * TOKP * RO * 4 : 0;
static constexpr int OFF_X = NSTAGE * WST;
static constexpr int OFF_RED = OFF_X + NSTAGE * XST;
static constexpr int OFF_BAR = OFF_RED + RED;
static constexpr int SMEM = OFF_BAR + 2 * NSTAGE * 8 + 1024;
static constexpr int NCTA = G * S;
static constexpr int MINB = (NCTA > 132) ? 2 : 1;
static constexpr long SCRATCH = (MODE == 2) ? (long)G * S * S * TOKP * RO * 4 : 0;
static_assert(N % R == 0, "N");
static_assert(K % (S * KBS * 64) == 0, "K");
static_assert(R % S == 0, "ro");
static_assert(SMEM <= 232448, "smem");
static_assert(NCTA <= 132 || SMEM <= 113 * 1024, "co-residency");
static_assert(MODE != 0 || S == 1, "mode0");
static_assert(MODE == 0 || S > 1, "mode>0");
static_assert(S <= 8, "S");
static_assert(TOKP == 8 || TOKP == 16 || TOKP == 32, "tokp");
};

template <class C>
__global__ void __launch_bounds__(C::NT, C::MINB)
wg_kernel(const __grid_constant__ CUtensorMap tmx, const __nv_bfloat16* __restrict__ w,
__nv_bfloat16* __restrict__ out, int m, float* __restrict__ scratch,
unsigned* __restrict__ counters, unsigned long long* __restrict__ dbg) {
extern __shared__ __align__(1024) uint8_t smem_raw[];
const uint32_t sraw = smem_u32(smem_raw);
const uint32_t sbase = (sraw + 1023u) & ~1023u;
uint8_t* smem_al = smem_raw + (sbase - sraw);
const int tid = threadIdx.x;
const int warp = tid >> 5, lane = tid & 31;
const int g = lane >> 2, c = lane & 3;
uint32_t rank = 0;
if constexpr (C::MODE == 1) rank = cluster_ctarank();
else if constexpr (C::S > 1) rank = blockIdx.x % C::S;
const int gr = blockIdx.x / C::S;
const uint32_t bar_full = sbase + C::OFF_BAR;
const uint32_t bar_empty = bar_full + C::NSTAGE * 8;

const size_t region = (size_t)gr * C::S + rank;
const int kbase = (int)rank * C::KC;
const __nv_bfloat16* wsrc;
size_t wstride;
if constexpr (C::ILV) { wsrc = w + region * (size_t)(C::WST / 2); wstride = (size_t)C::NCTA * (C::WST / 2); }
else { wsrc = w + region * ((size_t)C::R * C::KC); wstride = (size_t)(C::WST / 2); }


if (tid == 128) {
prefetch_tmap(&tmx);
#pragma unroll
for (int s = 0; s < C::NSTAGE; ++s) {
mbar_init(bar_full + 8 * s, 1);
mbar_init(bar_empty + 8 * s, 4);
}
fence_mbar_init();
for (int it = 0; it < (C::NIT < C::NSTAGE ? C::NIT : C::NSTAGE); ++it) {
const uint32_t fb = bar_full + 8 * it;
mbar_expect_tx(fb, C::WST + (uint32_t)(C::KBS * 128) * (uint32_t)m);
bulk_g2s(sbase + it * C::WST, wsrc + (size_t)it * wstride, C::WST, fb);
#pragma unroll
for (int kb = 0; kb < C::KBS; ++kb)
tma_load_2d(sbase + C::OFF_X + it * C::XST + kb * (C::TOKP * 128), &tmx, fb,
kbase + it * (C::KBS * 64) + kb * 64, 0);
}
}
__syncthreads();
if constexpr (C::DBG == 1) return;
if constexpr (C::MODE == 1) cluster_arrive_relaxed();

float acc[C::ACC];
#pragma unroll
for (int i = 0; i < C::ACC; ++i) acc[i] = 0.f;

if (warp == 4) {
if (lane == 0) {
int slot = 0;
uint32_t ph = 1;
for (int it = C::NSTAGE; it < C::NIT; ++it) {
mbar_wait(bar_empty + 8 * slot, ph ^ 1);
const uint32_t fb = bar_full + 8 * slot;
mbar_expect_tx(fb, C::WST + (uint32_t)(C::KBS * 128) * (uint32_t)m);
bulk_g2s(sbase + slot * C::WST, wsrc + (size_t)it * wstride, C::WST, fb);
#pragma unroll
for (int kb = 0; kb < C::KBS; ++kb)
tma_load_2d(sbase + C::OFF_X + slot * C::XST + kb * (C::TOKP * 128), &tmx, fb,
kbase + it * (C::KBS * 64) + kb * 64, 0);
if (++slot == C::NSTAGE) { slot = 0; ph ^= 1; }
}
}
__syncwarp();
} else {
int slot = 0, prev = 0;
uint32_t ph = 0;
for (int it = 0; it < C::NIT; ++it) {
mbar_wait(bar_full + 8 * slot, ph);
#pragma unroll
for (int i = 0; i < C::ACC; ++i) asm volatile("" : "+f"(acc[i]) :: "memory");
wgmma_fence();
const uint32_t sa = sbase + slot * C::WST;
const uint32_t sb = sbase + C::OFF_X + slot * C::XST;
#pragma unroll
for (int kb = 0; kb < C::KBS; ++kb) {
#pragma unroll
for (int kk = 0; kk < 4; ++kk) {
const uint64_t db = make_desc(sb + kb * (C::TOKP * 128) + kk * 32);
#pragma unroll
for (int mb = 0; mb < C::MB; ++mb) {
const uint64_t da = make_desc(sa + (kb * C::MB + mb) * 8192 + kk * 32);
WG<C::TOKP>::go(&acc[mb * (C::TOKP / 2)], da, db);
}
}
}
wgmma_commit();
wgmma_wait<1>();
if (it > 0 && (it - 1 + C::NSTAGE < C::NIT)) {
if (lane == 0) mbar_arrive(bar_empty + 8 * prev);
}
prev = slot;
if (++slot == C::NSTAGE) { slot = 0; ph ^= 1; }
}
wgmma_wait<0>();
#pragma unroll
for (int i = 0; i < C::ACC; ++i) asm volatile("" : "+f"(acc[i]) :: "memory");
}
__syncwarp();
if constexpr (C::DBG == 2 || C::DBG == 3) return;

if constexpr (C::MODE == 0) {
if (warp < 4) {
#pragma unroll
for (int mb = 0; mb < C::MB; ++mb)
#pragma unroll
for (int nt = 0; nt < C::TOKP / 8; ++nt)
#pragma unroll
for (int hh = 0; hh < 2; ++hh)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int rr = mb * 64 + warp * 16 + g + hh * 8;
const int tok = nt * 8 + 2 * c + e;
if (tok < m)
out[(size_t)tok * C::N + (size_t)gr * C::R + rr] =
__float2bfloat16_rn(acc[mb * (C::TOKP / 2) + nt * 4 + hh * 2 + e]);
}
}
} else {
if constexpr (C::MODE == 1) cluster_wait();
const uint32_t red_base = sbase + C::OFF_RED;
if (warp < 4) {
#pragma unroll
for (int mb = 0; mb < C::MB; ++mb)
#pragma unroll
for (int hh = 0; hh < 2; ++hh) {
const int rr = mb * 64 + warp * 16 + g + hh * 8;
const int q = rr / C::RO;
const int lr = rr - q * C::RO;
#pragma unroll
for (int nt = 0; nt < C::TOKP / 8; ++nt)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int tok = nt * 8 + 2 * c + e;
const float v = acc[mb * (C::TOKP / 2) + nt * 4 + hh * 2 + e];
if (tok < m) {
if constexpr (C::MODE == 1) {
st_cluster_f32(mapa(red_base + (uint32_t)(((rank * C::TOKP + tok) * C::RO + lr) * 4),
(uint32_t)q), v);
} else {
__stcg(scratch + ((((size_t)gr * C::S + q) * C::S + rank) * C::TOKP + tok) * C::RO + lr, v);
}
}
}
}
}
if constexpr (C::MODE == 1) {
cluster_arrive();
cluster_wait();
} else {
__syncthreads();
if (tid == 0) {
__threadfence();
const unsigned old = atomicAdd(counters + gr * 32, 1u);
const unsigned target = (old | (C::S - 1)) + 1u;
uint32_t spins = 0;
while ((int)(ld_acquire(counters + gr * 32) - target) < 0) {
if (++spins > (1u << 26)) __trap();
}
}
__syncthreads();
}
const float* red = reinterpret_cast<const float*>(smem_al + C::OFF_RED);
for (int idx = tid; idx < C::RO * m; idx += C::NT) {
const int tok = idx / C::RO;
const int lr = idx - tok * C::RO;
float vals[C::S];
#pragma unroll
for (int s = 0; s < C::S; ++s) {
if constexpr (C::MODE == 1) vals[s] = red[(s * C::TOKP + tok) * C::RO + lr];
else vals[s] = __ldcg(scratch + ((((size_t)gr * C::S + rank) * C::S + s) * C::TOKP + tok) * C::RO + lr);
}
float sum = 0.f;
#pragma unroll
for (int s = 0; s < C::S; ++s) sum += vals[s];
out[(size_t)tok * C::N + (size_t)gr * C::R + rank * C::RO + lr] = __float2bfloat16_rn(sum);
}
}
}

typedef CUresult (*EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

EncodeFn get_encode() {
static EncodeFn fn = nullptr;
if (!fn) {
void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
if (!h) h = dlopen("libcuda.so.1", RTLD_LAZY);
TORCH_CHECK(h != nullptr, "cannot dlopen libcuda.so.1");
fn = (EncodeFn)dlsym(h, "cuTensorMapEncodeTiled");
TORCH_CHECK(fn != nullptr, "cannot find cuTensorMapEncodeTiled");
}
return fn;
}

void make_map(CUtensorMap* map, const void* ptr, uint64_t rows, uint64_t K, uint32_t box_rows) {
cuuint64_t dims[2] = {K, rows};
cuuint64_t strides[1] = {K * 2};
cuuint32_t box[2] = {64, box_rows};
cuuint32_t es[2] = {1, 1};
CUresult r = get_encode()(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
}

template <class C>
void launch_wg(const at::Tensor& x, const at::Tensor& w, at::Tensor& out, int m, float* scratch,
unsigned* counters, unsigned long long* dbg, float  ) {
TORCH_CHECK(m >= 1 && m <= C::TOKP, "m out of range for this variant");
TORCH_CHECK(x.size(0) == m && x.size(1) == C::K, "bad x shape");
TORCH_CHECK(((uintptr_t)x.data_ptr() & 15) == 0 && ((uintptr_t)w.data_ptr() & 15) == 0, "alignment");
CUtensorMap tmx;
make_map(&tmx, x.data_ptr(), (uint64_t)m, (uint64_t)C::K, (uint32_t)m);
cudaLaunchConfig_t lc = {};
lc.gridDim = dim3(C::NCTA, 1, 1);
lc.blockDim = dim3(C::NT, 1, 1);
lc.dynamicSmemBytes = C::SMEM;
lc.stream = c10::cuda::getCurrentCUDAStream().stream();
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = C::S;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
lc.attrs = attr;
lc.numAttrs = (C::MODE == 1) ? 1 : 0;
const __nv_bfloat16* wp = (const __nv_bfloat16*)w.data_ptr();
__nv_bfloat16* op = (__nv_bfloat16*)out.data_ptr();
void* args[] = {&tmx, &wp, &op, (void*)&m, &scratch, &counters, &dbg};
auto e = cudaLaunchKernelExC(&lc, (const void*)wg_kernel<C>, args);
TORCH_CHECK(e == cudaSuccess, "cudaLaunchKernelExC failed: ", cudaGetErrorString(e));
}

template <class C>
void init_attr_wg() {
auto e = cudaFuncSetAttribute(wg_kernel<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute failed");
}

template <class C>
void reg_wg(const std::string& name) {
table().push_back(Variant{name + "_mt" + std::to_string(C::TOKP / 8), C::N, C::K, C::G, C::MB * 4, C::S,
C::KBS * 2, C::NIT, C::MODE, C::TOKP / 8, C::SMEM, C::NCTA, C::SCRATCH,
&launch_wg<C>, &init_attr_wg<C>, 1, C::ILV});
}

__device__ __forceinline__ void dec_lh(uint32_t SLa, uint32_t SLb, uint32_t X, uint32_t HK, uint32_t (&o)[4]) {
const uint32_t H0 = (X & 0x87878787u) | HK;
const uint32_t H1 = (__funnelshift_r(X, X, 4) & 0x87878787u) | HK;
o[0] = __byte_perm(SLa, H0, 0x5140u);
o[2] = __byte_perm(SLa, H0, 0x7362u);
o[1] = __byte_perm(SLb, H1, 0x5140u);
o[3] = __byte_perm(SLb, H1, 0x7362u);
}
template <int P>
__device__ __forceinline__ uint32_t dec_pair(uint32_t src, uint32_t nw) {
constexpr uint32_t SEL = (P & 1) ? 0x3322u : 0x1100u;
const uint32_t u = __byte_perm(src, 0u, SEL);
const uint32_t y = (P == 0) ? (nw << 7) : (P == 1) ? (nw << 3) : (P == 2) ? (nw >> 1) : (nw >> 5);
return (u & 0x807F807Fu) | (y & 0x07800780u) | 0x20002000u;
}

__global__ void pack_c_kernel(const uint16_t* __restrict__ W, uint8_t* __restrict__ out, int K, int S, int NIT,
int KBS, int ebase, int RT, long long total, int ilv, int rot) {
const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
if (gid >= total) return;
const int lane = (int)(gid & 31);
long long rest = gid >> 5;
const int w = (int)(rest % RT);
rest /= RT;
const int kb = (int)(rest % KBS);
rest /= KBS;
const int it = (int)(rest % NIT);
rest /= NIT;
const int region = (int)rest;
const int gr = region / S, ks = region % S;
const int g = lane >> 2, c = lane & 3;
const int KC = K / S;
uint32_t aw[4][2];
uint32_t nw[4];
#pragma unroll
for (int s = 0; s < 4; ++s) {
uint32_t nwv = 0;
#pragma unroll
for (int h = 0; h < 2; ++h) {
const long long row = (long long)gr * (16 * RT) + w * 16 + h * 8 + g;
const int k0 = ks * KC + ((it + region * rot) % NIT) * (KBS * 64) + kb * 64 + 8 * (2 * c + (s >> 1)) + 4 * (s & 1);
uint32_t word = 0;
#pragma unroll
for (int e = 0; e < 4; ++e) {
const int k = k0 + e;
const uint32_t bits = W[row * K + k];
const int E = (int)((bits >> 7) & 0xFFu);
const bool esc = (E < ebase) || (E > ebase + 15) || E == 0 || E == 255 || (E == ebase && (bits & 0x807Fu) == 0u);
const uint32_t sm = esc ? 0u : (((bits >> 8) & 0x80u) | (bits & 0x7Fu));
const uint32_t cc = esc ? 0u : (uint32_t)(E - ebase);
word |= sm << (8 * e);
nwv |= cc << (4 * (h * 2 + (e >> 1) + 4 * (e & 1)));
}
aw[s][h] = word;
}
nw[s] = nwv;
}
const size_t PAY = (size_t)KBS * RT * 1536;
const size_t WSTG = PAY + 128;
const size_t nreg = (size_t)(total / (32LL * RT * KBS * NIT));
uint8_t* base = out + (ilv ? ((size_t)it * nreg + region) : ((size_t)region * NIT + it)) * WSTG + ((size_t)kb * RT + w) * 1536;
*reinterpret_cast<uint4*>(base + lane * 16) = make_uint4(aw[0][0], aw[0][1], aw[1][0], aw[1][1]);
*reinterpret_cast<uint4*>(base + 512 + lane * 16) = make_uint4(aw[2][0], aw[2][1], aw[3][0], aw[3][1]);
*reinterpret_cast<uint4*>(base + 1024 + lane * 16) = make_uint4(nw[0], nw[1], nw[2], nw[3]);
}

__global__ void pack_cl_kernel(const uint16_t* __restrict__ W, uint8_t* __restrict__ out, int K, int S, int NIT,
int KBS, int ebase, int RT, long long total, int ilv, int rot) {
const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
if (gid >= total) return;
const int lane = (int)(gid & 31);
long long rest = gid >> 5;
const int w = (int)(rest % RT);
rest /= RT;
const int kb = (int)(rest % KBS);
rest /= KBS;
const int it = (int)(rest % NIT);
rest /= NIT;
const int region = (int)rest;
const int gr = region / S, ks = region % S;
const int g = lane >> 2, c = lane & 3;
const int KC = K / S;
uint32_t s0[2][2], s1[2][2], nwd[2][2];
#pragma unroll
for (int P = 0; P < 2; ++P)
#pragma unroll
for (int h = 0; h < 2; ++h) {
const long long row = (long long)gr * (16 * RT) + w * 16 + h * 8 + g;
const int k0 = ks * KC + ((it + region * rot) % NIT) * (KBS * 64) + kb * 64 + 8 * (2 * c + P);
uint32_t a0 = 0, a1 = 0, nw = 0;
#pragma unroll
for (int e = 0; e < 8; ++e) {
const uint32_t bits = W[row * K + k0 + e];
const int E = (int)((bits >> 7) & 0xFFu);
const bool esc = (E < ebase) || (E > ebase + 15) || E == 0 || E == 255 || (E == ebase && (bits & 0x807Fu) == 0u);
const uint32_t cc = esc ? 0u : (uint32_t)(E - ebase);
const uint32_t sg = esc ? 0u : ((bits >> 15) & 1u);
const uint32_t lb = esc ? 0u : (((cc & 1u) << 7) | (bits & 0x7Fu));
const uint32_t c321 = cc >> 1;
const int eh = e >> 2, el = e & 3;
if (eh == 0) a0 |= lb << (8 * el); else a1 |= lb << (8 * el);
if (eh == 0) nw |= (sg << (8 * el + 7)) | (c321 << (8 * el));
else         nw |= (c321 << (8 * el + 4)) | (sg << ((8 * el + 11) & 31));
}
s0[P][h] = a0; s1[P][h] = a1; nwd[P][h] = nw;
}
const size_t PAY = (size_t)KBS * RT * 1536;
const size_t WSTG = PAY + 128;
const size_t nreg = (size_t)(total / (32LL * RT * KBS * NIT));
uint8_t* base = out + (ilv ? ((size_t)it * nreg + region) : ((size_t)region * NIT + it)) * WSTG + ((size_t)kb * RT + w) * 1536;
*reinterpret_cast<uint4*>(base + lane * 16) = make_uint4(s0[0][0], s1[0][0], s0[0][1], s1[0][1]);
*reinterpret_cast<uint4*>(base + 512 + lane * 16) = make_uint4(s0[1][0], s1[1][0], s0[1][1], s1[1][1]);
*reinterpret_cast<uint4*>(base + 1024 + lane * 16) = make_uint4(nwd[0][0], nwd[0][1], nwd[1][0], nwd[1][1]);
}

__global__ void pack_cw_kernel(const uint16_t* __restrict__ W, uint8_t* __restrict__ out, int K, int S, int NIT,
int KBS, int ebase, int RT, long long total, int ilv, int rot) {
const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
if (gid >= total) return;
const int lane = (int)(gid & 31);
long long rest = gid >> 5;
const int w = (int)(rest % RT);
rest /= RT;
const int kb = (int)(rest % KBS);
rest /= KBS;
const int it = (int)(rest % NIT);
rest /= NIT;
const int region = (int)rest;
const int gr = region / S, ks = region % S;
const int g = lane >> 2, c = lane & 3;
const int KC = K / S;
uint32_t s0[2][2], s1[2][2], nwd[2][2];
#pragma unroll
for (int P = 0; P < 2; ++P)
#pragma unroll
for (int h = 0; h < 2; ++h) {
const long long row = (long long)gr * (16 * RT) + w * 16 + h * 8 + g;
const int kbase = ks * KC + ((it + region * rot) % NIT) * (KBS * 64) + kb * 64;
uint32_t a0 = 0, a1 = 0, nw = 0;
#pragma unroll
for (int e = 0; e < 8; ++e) {
const int koff = 32 * P + 16 * (e >> 2) + 8 * ((e >> 1) & 1) + 2 * c + (e & 1);
const uint32_t bits = W[row * K + kbase + koff];
const int E = (int)((bits >> 7) & 0xFFu);
const bool esc = (E < ebase) || (E > ebase + 15) || E == 0 || E == 255 || (E == ebase && (bits & 0x807Fu) == 0u);
const uint32_t cc = esc ? 0u : (uint32_t)(E - ebase);
const uint32_t sg = esc ? 0u : ((bits >> 15) & 1u);
const uint32_t lb = esc ? 0u : (((cc & 1u) << 7) | (bits & 0x7Fu));
const uint32_t c321 = cc >> 1;
const int eh = e >> 2, el = e & 3;
if (eh == 0) a0 |= lb << (8 * el); else a1 |= lb << (8 * el);
if (eh == 0) nw |= (sg << (8 * el + 7)) | (c321 << (8 * el));
else         nw |= (c321 << (8 * el + 4)) | (sg << ((8 * el + 11) & 31));
}
s0[P][h] = a0; s1[P][h] = a1; nwd[P][h] = nw;
}
const size_t PAY = (size_t)KBS * RT * 1536;
const size_t WSTG = PAY + 128;
const size_t nreg = (size_t)(total / (32LL * RT * KBS * NIT));
uint8_t* base = out + (ilv ? ((size_t)it * nreg + region) : ((size_t)region * NIT + it)) * WSTG + ((size_t)kb * RT + w) * 1536;
*reinterpret_cast<uint4*>(base + lane * 16) = make_uint4(s0[0][0], s1[0][0], s0[0][1], s1[0][1]);
*reinterpret_cast<uint4*>(base + 512 + lane * 16) = make_uint4(s0[1][0], s1[1][0], s0[1][1], s1[1][1]);
*reinterpret_cast<uint4*>(base + 1024 + lane * 16) = make_uint4(nwd[0][0], nwd[0][1], nwd[1][0], nwd[1][1]);
}

template <int TOKP_, int N_, int K_, int S_, int KBS_, int NSTAGE_, int MODE_, int DBG_ = 0, int NOEXC_ = 0, int COMPONLY_ = 0, int NODEC_ = 0, int NOWG_ = 0, int PF_ = 0, int NWG_ = 2, int RT_ = 4, int ILV_ = 0, int TL_ = 0>
struct CCfg {
static constexpr int TOKP = TOKP_, N = N_, K = K_, S = S_, KBS = KBS_, NSTAGE = NSTAGE_, MODE = MODE_,
DBG = DBG_, NOEXC = NOEXC_, COMPONLY = COMPONLY_, NODEC = NODEC_, NOWG = NOWG_, PF = PF_, TL = TL_;
static constexpr int MB = 1;
static constexpr int ILV = ILV_;
static constexpr int RT = RT_;
static constexpr int R = 16 * RT_;
static constexpr int G = N / R;
static constexpr int KC = K / S;
static constexpr int NIT = KC / (KBS * 64);
static constexpr int NWG = NWG_;
static constexpr int NCW = RT_ * NWG;
static constexpr int PWARP = NCW;
static constexpr int KG = KBS / NWG;
static constexpr int NT = 32 * (NCW + 2);
static constexpr int RO = R / S;
static constexpr int PAY = KBS * RT_ * 1536;
static constexpr int WSTG = PAY + 128;
static constexpr int WSTS = ((WSTG + 1023) / 1024) * 1024;
static constexpr int XST = KBS * TOKP * 128;
static constexpr int ACC = TOKP / 2;
static constexpr int MT = TOKP / 8;
static constexpr int RED = (MODE == 1) ? S * TOKP * RO * 4 : 0;
static constexpr int CSTR = TOKP + 1;
static constexpr int CORR = 2 * R * CSTR * 4;
static constexpr int OFF_X = NSTAGE * WSTS;
static constexpr int OFF_CORR = OFF_X + NSTAGE * XST;
static constexpr int OFF_RED = OFF_CORR + CORR;
static constexpr int OFF_BAR = OFF_RED + RED;
static constexpr int SMEM = OFF_BAR + 2 * NSTAGE * 8 + 1024;
static constexpr int NCTA = G * S;
static constexpr int MINB = (NCTA > 132) ? 2 : 1;
static constexpr long SCRATCH = (MODE == 2) ? (long)G * S * S * TOKP * RO * 4 : 0;
static_assert(N % R == 0, "N");
static_assert(K % (S * KBS * 64) == 0, "K");
static_assert(R % S == 0, "ro");
static_assert(SMEM <= 232448, "smem");
static_assert(NCTA <= 132 || SMEM <= 113 * 1024, "co-residency");
static_assert(MODE != 0 || S == 1, "mode0");
static_assert(MODE == 0 || S > 1, "mode>0");
static_assert(S <= 8, "S");
static_assert(TOKP == 8 || TOKP == 16 || TOKP == 24 || TOKP == 32, "tokp");
static_assert(NIT % 2 == 0, "nit even");
static_assert(KBS % NWG == 0 && KBS >= NWG, "kbs");
static_assert((NWG - 1) * R * CSTR * 4 <= NSTAGE * WSTS, "part alias");
};

template <class C, int P>
__device__ __forceinline__ void wc_mma_pair(float (&acc)[C::MT][2][4], const uint32_t (&AW)[4], const uint32_t (&EE)[4],
uint32_t xaddr, int g, int c) {
uint32_t bf[C::MT][4];
#pragma unroll
for (int nt = 0; nt < C::MT; ++nt) lds128(xaddr + nt * 1024 + g * 128 + (((2 * c + P) ^ g) << 4), bf[nt]);
uint32_t a0[4], a1[4];
a0[0] = dec_pair<0>(AW[0], EE[2 * P]);     a0[1] = dec_pair<2>(AW[1], EE[2 * P]);
a0[2] = dec_pair<1>(AW[0], EE[2 * P]);     a0[3] = dec_pair<3>(AW[1], EE[2 * P]);
a1[0] = dec_pair<0>(AW[2], EE[2 * P + 1]); a1[1] = dec_pair<2>(AW[3], EE[2 * P + 1]);
a1[2] = dec_pair<1>(AW[2], EE[2 * P + 1]); a1[3] = dec_pair<3>(AW[3], EE[2 * P + 1]);
#pragma unroll
for (int nt = 0; nt < C::MT; ++nt) {
mma_bf16(acc[nt][0], a0[0], a0[1], a0[2], a0[3], bf[nt][0], bf[nt][1]);
mma_bf16(acc[nt][1], a1[0], a1[1], a1[2], a1[3], bf[nt][2], bf[nt][3]);
}
}

template <class C>
__global__ void __launch_bounds__(C::NT, C::MINB)
wc_kernel(const __grid_constant__ CUtensorMap tmx, const uint8_t* __restrict__ w, __nv_bfloat16* __restrict__ out,
int m, float* __restrict__ scratch, unsigned* __restrict__ counters,
unsigned long long* __restrict__ dbg, float scale) {
extern __shared__ __align__(1024) uint8_t smem_raw[];
const uint32_t sraw = smem_u32(smem_raw);
const uint32_t sbase = (sraw + 1023u) & ~1023u;
uint8_t* smem_al = smem_raw + (sbase - sraw);
const int tid = threadIdx.x;
const int warp = tid >> 5, lane = tid & 31;
const int g = lane >> 2, c = lane & 3;
const int wg = warp / C::RT, wi = warp % C::RT;
uint32_t rank = 0;
if constexpr (C::MODE == 1) rank = cluster_ctarank();
else if constexpr (C::S > 1) rank = blockIdx.x % C::S;
const int gr = blockIdx.x / C::S;
const uint32_t bar_full = sbase + C::OFF_BAR;
const uint32_t bar_empty = bar_full + C::NSTAGE * 8;

const size_t region = (size_t)gr * C::S + rank;
const int kbase = (int)rank * C::KC;
const uint8_t* wsrc = C::ILV ? (w + region * (size_t)C::WSTG) : (w + region * ((size_t)C::NIT * C::WSTG));
constexpr size_t wst = C::ILV ? (size_t)C::NCTA * C::WSTG : (size_t)C::WSTG;

float* corr = reinterpret_cast<float*>(smem_al + C::OFF_CORR);
float* corr2 = corr + C::R * C::CSTR;
const float dummy = scale * 1.0842021724855044e-19f;
for (int i = tid; i < 2 * C::R * C::CSTR; i += C::NT) corr[i] = 0.f;

if (tid == 32 * C::PWARP) {
prefetch_tmap(&tmx);
#pragma unroll
for (int s = 0; s < C::NSTAGE; ++s) {
mbar_init(bar_full + 8 * s, 1);
mbar_init(bar_empty + 8 * s, C::NCW + 1);
}
fence_mbar_init();
for (int it = 0; it < (C::NIT < C::NSTAGE ? C::NIT : C::NSTAGE); ++it) {
const uint32_t fb = bar_full + 8 * it;
mbar_expect_tx(fb, C::WSTG + (uint32_t)(C::KBS * 128) * (uint32_t)m);
bulk_g2s(sbase + it * C::WSTS, wsrc + (size_t)it * wst, C::WSTG, fb);
#pragma unroll
for (int kb = 0; kb < C::KBS; ++kb)
tma_load_2d(sbase + C::OFF_X + it * C::XST + kb * (C::TOKP * 128), &tmx, fb,
kbase + it * (C::KBS * 64) + kb * 64, 0);
}
if constexpr (C::PF > 0) {
for (int it = C::NSTAGE; it < (C::NIT < C::NSTAGE + C::PF ? C::NIT : C::NSTAGE + C::PF); ++it)
bulk_prefetch_l2(wsrc + (size_t)it * wst, C::WSTG);
}
}
__syncthreads();
if constexpr (C::DBG == 1) return;
if constexpr (C::MODE == 1) cluster_arrive_relaxed();

float acc[C::MT][2][4];
#pragma unroll
for (int nt = 0; nt < C::MT; ++nt)
#pragma unroll
for (int st = 0; st < 2; ++st)
#pragma unroll
for (int i = 0; i < 4; ++i) acc[nt][st][i] = 0.f;

if (warp == C::PWARP + 1) {

int slot = 0;
uint32_t ph = 0;
for (int it = 0; it < (C::COMPONLY ? 0 : C::NIT); ++it) {
mbar_wait(bar_full + 8 * slot, ph);
if constexpr (C::DBG < 5 && !C::NOEXC) {
const uint8_t* hp = smem_al + slot * C::WSTS + C::PAY;
const int cnt = *reinterpret_cast<const int*>(hp);
if (lane < m) {
const int r = lane & 7;
const uint8_t* xs = smem_al + C::OFF_X + slot * C::XST + (lane >> 3) * 1024 + r * 128;
for (int e = 0; e < cnt; ++e) {
const uint2 ev = *reinterpret_cast<const uint2*>(hp + 8 + e * 8);
const int kk = (int)(ev.x & 0xFFFFu);
const int kbx = kk >> 6, kc = kk & 63;
const uint16_t xb = *reinterpret_cast<const uint16_t*>(
xs + kbx * (C::TOKP * 128) + (((kc >> 3) ^ r) << 4) + ((kc & 7) << 1));
const float xv = __uint_as_float(((uint32_t)xb) << 16);
const int ci = (int)(ev.x >> 16) * C::CSTR + lane;
corr[ci] = fmaf(__uint_as_float(ev.y), xv, corr[ci]);
corr2[ci] += xv;
}
}
}
__syncwarp();
if (lane == 0 && (it + C::NSTAGE < C::NIT)) mbar_arrive(bar_empty + 8 * slot);
if (++slot == C::NSTAGE) { slot = 0; ph ^= 1; }
}
} else if (warp == C::PWARP) {
if (lane == 0) {
int slot = 0;
uint32_t ph = 1;
for (int it = C::NSTAGE; it < (C::COMPONLY ? 0 : C::NIT); ++it) {
mbar_wait(bar_empty + 8 * slot, ph ^ 1);
const uint32_t fb = bar_full + 8 * slot;
mbar_expect_tx(fb, C::WSTG + (uint32_t)(C::KBS * 128) * (uint32_t)m);
bulk_g2s(sbase + slot * C::WSTS, wsrc + (size_t)it * wst, C::WSTG, fb);
if constexpr (C::PF > 0) {
if (it + C::PF < C::NIT) bulk_prefetch_l2(wsrc + (size_t)(it + C::PF) * wst, C::WSTG);
}
#pragma unroll
for (int kb = 0; kb < C::KBS; ++kb)
tma_load_2d(sbase + C::OFF_X + slot * C::XST + kb * (C::TOKP * 128), &tmx, fb,
kbase + it * (C::KBS * 64) + kb * 64, 0);
if (++slot == C::NSTAGE) { slot = 0; ph ^= 1; }
}
}
__syncwarp();
} else {
int slot = 0;
uint32_t ph = 0;
for (int it = 0; it < C::NIT; ++it) {
if (!C::COMPONLY || it == 0) mbar_wait(bar_full + 8 * slot, ph);
const uint32_t sa = sbase + slot * C::WSTS;
const uint32_t xb = sbase + C::OFF_X + slot * C::XST;
#pragma unroll
for (int j = 0; j < C::KG; ++j) {
const int kb = wg + C::NWG * j;
uint32_t A0[4], A1[4], EE[4];
const uint32_t pb = sa + (kb * C::RT + wi) * 1536;
lds128(pb + lane * 16, A0);
lds128(pb + 512 + lane * 16, A1);
lds128(pb + 1024 + lane * 16, EE);
wc_mma_pair<C, 0>(acc, A0, EE, xb + kb * (C::TOKP * 128), g, c);
wc_mma_pair<C, 1>(acc, A1, EE, xb + kb * (C::TOKP * 128), g, c);
}
__syncwarp();
if (!C::COMPONLY && lane == 0 && (it + C::NSTAGE < C::NIT)) mbar_arrive(bar_empty + 8 * slot);
if (++slot == C::NSTAGE) { slot = 0; ph ^= 1; }
}
}
__syncwarp();
if constexpr (C::DBG == 2 || C::DBG == 3 || C::DBG >= 5) return;
__syncthreads();

float accs[C::ACC];
#pragma unroll
for (int nt = 0; nt < C::MT; ++nt)
#pragma unroll
for (int i = 0; i < 4; ++i) accs[nt * 4 + i] = acc[nt][0][i] + acc[nt][1][i];

float* part = reinterpret_cast<float*>(smem_al);
if (wg >= 1 && warp < C::NCW) {
#pragma unroll
for (int nt = 0; nt < C::TOKP / 8; ++nt)
#pragma unroll
for (int hh = 0; hh < 2; ++hh)
#pragma unroll
for (int e = 0; e < 2; ++e)
part[((wg - 1) * C::R + wi * 16 + g + hh * 8) * C::CSTR + nt * 8 + 2 * c + e] = accs[nt * 4 + hh * 2 + e];
}
__syncthreads();
if (warp < C::RT) {
#pragma unroll
for (int q = 1; q < C::NWG; ++q)
#pragma unroll
for (int nt = 0; nt < C::TOKP / 8; ++nt)
#pragma unroll
for (int hh = 0; hh < 2; ++hh)
#pragma unroll
for (int e = 0; e < 2; ++e)
accs[nt * 4 + hh * 2 + e] += part[((q - 1) * C::R + wi * 16 + g + hh * 8) * C::CSTR + nt * 8 + 2 * c + e];
}

if constexpr (C::MODE == 0) {
if (warp < C::RT) {
#pragma unroll
for (int nt = 0; nt < C::TOKP / 8; ++nt)
#pragma unroll
for (int hh = 0; hh < 2; ++hh)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int rr = wi * 16 + g + hh * 8;
const int tok = nt * 8 + 2 * c + e;
if (tok < m)
out[(size_t)tok * C::N + (size_t)gr * C::R + rr] =
__float2bfloat16_rn(fmaf(accs[nt * 4 + hh * 2 + e], scale, -dummy * corr2[rr * C::CSTR + tok]) + corr[rr * C::CSTR + tok]);
}
}
} else {
if constexpr (C::MODE == 1) cluster_wait();
const uint32_t red_base = sbase + C::OFF_RED;
if (warp < C::RT) {
#pragma unroll
for (int hh = 0; hh < 2; ++hh) {
const int rr = wi * 16 + g + hh * 8;
const int q = rr / C::RO;
const int lr = rr - q * C::RO;
#pragma unroll
for (int nt = 0; nt < C::TOKP / 8; ++nt)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int tok = nt * 8 + 2 * c + e;
const float v = fmaf(accs[nt * 4 + hh * 2 + e], scale, -dummy * corr2[rr * C::CSTR + tok]) + corr[rr * C::CSTR + tok];
if (tok < m) {
if constexpr (C::MODE == 1) {
st_cluster_f32(mapa(red_base + (uint32_t)(((rank * C::TOKP + tok) * C::RO + lr) * 4),
(uint32_t)q), v);
} else {
__stcg(scratch + ((((size_t)gr * C::S + q) * C::S + rank) * C::TOKP + tok) * C::RO + lr, v);
}
}
}
}
}
if constexpr (C::MODE == 1) {
cluster_arrive();
cluster_wait();
} else {
__syncthreads();
if (tid == 0) {
__threadfence();
const unsigned old = atomicAdd(counters + gr * 32, 1u);
const unsigned target = (old | (C::S - 1)) + 1u;
uint32_t spins = 0;
while ((int)(ld_acquire(counters + gr * 32) - target) < 0) {
if (++spins > (1u << 26)) __trap();
}
}
__syncthreads();
}
const float* red = reinterpret_cast<const float*>(smem_al + C::OFF_RED);
for (int idx = tid; idx < C::RO * m; idx += C::NT) {
const int tok = idx / C::RO;
const int lr = idx - tok * C::RO;
float vals[C::S];
#pragma unroll
for (int s = 0; s < C::S; ++s) {
if constexpr (C::MODE == 1) vals[s] = red[(s * C::TOKP + tok) * C::RO + lr];
else vals[s] = __ldcg(scratch + ((((size_t)gr * C::S + rank) * C::S + s) * C::TOKP + tok) * C::RO + lr);
}
float sum = 0.f;
#pragma unroll
for (int s = 0; s < C::S; ++s) sum += vals[s];
out[(size_t)tok * C::N + (size_t)gr * C::R + rank * C::RO + lr] = __float2bfloat16_rn(sum);
}
}
}

__global__ void pack_s_kernel(const uint16_t* __restrict__ W, uint8_t* __restrict__ out, int K, int NIT, int KBS,
int NTL, int RV, int ebase, long long total, int ilv) {
const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
if (gid >= total) return;
const int lane = (int)(gid & 31);
long long rest = gid >> 5;
const int kb = (int)(rest % KBS);
rest /= KBS;
const int it = (int)(rest % NIT);
rest /= NIT;
const int gr = (int)rest;
const int g = lane >> 2, c = lane & 3;
const int HASP = (RV != 8) ? 1 : 0;
const int NTLF = NTL - HASP;
const int R = 8 * NTLF + (HASP ? RV : 0);
const size_t KBLK = (size_t)768 * NTLF + (HASP ? (size_t)RV * 96 : 0);
const size_t WSTG = (size_t)KBS * KBLK + 128;
const long long Gn = total / ((long long)NIT * KBS * 32);
const int il_ = ilv & 1, lm_ = (ilv >> 1) & 1;
uint8_t* base = out + (il_ ? ((size_t)it * (size_t)Gn + gr) : ((size_t)gr * NIT + it)) * WSTG + (size_t)kb * KBLK;
for (int gi = 0; gi < 2 * NTLF + (HASP ? 2 : 0); ++gi) {
const bool part = gi >= 2 * NTLF;
const int p = part ? gi - 2 * NTLF : gi / NTLF;
const int t = part ? NTLF : gi % NTLF;
if (part && g >= RV) continue;
const long long row = (long long)gr * R + 8 * t + g;
const int k0 = it * (KBS * 64) + kb * 64 + 8 * (2 * c + p);
const int kq0 = it * (KBS * 64) + kb * 64 + 32 * p + 2 * c;
uint32_t s0 = 0, s1 = 0, nw = 0;
for (int e = 0; e < 8; ++e) {
const int kk_ = lm_ ? (kq0 + 16 * (e >> 2) + 8 * ((e >> 1) & 1) + (e & 1)) : (k0 + e);
const uint32_t bits = W[row * K + kk_];
const int E = (int)((bits >> 7) & 0xFFu);
const bool esc = (E < ebase) || (E > ebase + 15) || E == 0 || E == 255 || (E == ebase && (bits & 0x807Fu) == 0u);
const uint32_t cc = esc ? 0u : (uint32_t)(E - ebase);
const uint32_t sg = esc ? 0u : ((bits >> 15) & 1u);
const uint32_t lb = esc ? 0u : (((cc & 1u) << 7) | (bits & 0x7Fu));
const uint32_t c321 = cc >> 1;
const int eh = e >> 2, el = e & 3;
if (eh == 0) s0 |= lb << (8 * el); else s1 |= lb << (8 * el);
if (eh == 0) nw |= (sg << (8 * el + 7)) | (c321 << (8 * el));
else         nw |= (c321 << (8 * el + 4)) | (sg << ((8 * el + 11) & 31));
}
if (!part) {
*reinterpret_cast<uint2*>(base + gi * 256 + lane * 8) = make_uint2(s0, s1);
*reinterpret_cast<uint32_t*>(base + (size_t)2 * NTLF * 256 + gi * 128 + lane * 4) = nw;
} else {
const int sl = g * 4 + c;
*reinterpret_cast<uint2*>(base + (size_t)768 * NTLF + sl * 16 + p * 8) = make_uint2(s0, s1);
*reinterpret_cast<uint32_t*>(base + (size_t)768 * NTLF + RV * 64 + sl * 8 + p * 4) = nw;
}
}
}

template <int TOKP_, int N_, int K_, int NTL_, int KBS_, int NSTAGE_, int NCW_, int RV_ = 8, int TL_ = 0>
struct SCfg {
static constexpr int TOKP = TOKP_, N = N_, K = K_, NTL = NTL_, KBS = KBS_, NSTAGE = NSTAGE_, NCW = NCW_, RV = RV_, TL = TL_;
static constexpr int HASP = (RV_ != 8) ? 1 : 0;
static constexpr int NTLF = NTL_ - HASP;
static constexpr int R = 8 * NTLF + (HASP ? RV_ : 0);
static constexpr int G = N / R;
static constexpr int NIT = K / (KBS * 64);
static constexpr int KG = KBS / NCW;
static constexpr int M16 = (TOKP + 15) / 16;
static constexpr int PWARP = NCW;
static constexpr int NT = 32 * (NCW + 2);
static constexpr int KBLK = 768 * NTLF + (HASP ? RV_ * 96 : 0);
static constexpr int PAY = KBS * KBLK;
static constexpr int WSTG = PAY + 128;
static constexpr int WSTS = ((WSTG + 1023) / 1024) * 1024;
static constexpr int XST = KBS * TOKP * 128;
static constexpr int CSTR = TOKP + 1;
static constexpr int CORR = 2 * R * CSTR * 4;
static constexpr int PR = 8 * NTL + 2;
static constexpr int PARTB = NCW * TOKP * PR * 4;
static constexpr int OFF_X = NSTAGE * WSTS;
static constexpr int OFF_CORR = OFF_X + NSTAGE * XST;
static constexpr int OFF_BAR = OFF_CORR + CORR;
static constexpr int SMEM = OFF_BAR + 2 * NSTAGE * 8 + 1024;
static constexpr int NCTA = G;
static constexpr int MINB = (NCTA > 132) ? 2 : 1;
static constexpr int S = 1, MODE = 0;
static constexpr long SCRATCH = 0;
static_assert(N % R == 0, "N");
static_assert(K % (KBS * 64) == 0, "K");
static_assert(KBS % NCW == 0, "kbs");
static_assert(SMEM <= 232448, "smem");
static_assert(NCTA <= 132 || SMEM <= 113 * 1024, "co-residency");
static_assert(PARTB <= NSTAGE * WSTS, "part alias");
static_assert(TOKP == 8 || TOKP == 16 || TOKP == 32, "tokp");
};

template <class C>
__global__ void __launch_bounds__(C::NT, C::MINB)
ws_kernel(const __grid_constant__ CUtensorMap tmx, const uint8_t* __restrict__ w, __nv_bfloat16* __restrict__ out,
int m, float scale, unsigned hk, unsigned long long* __restrict__ dbg) {
extern __shared__ __align__(1024) uint8_t smem_raw[];
const uint32_t sraw = smem_u32(smem_raw);
const uint32_t sbase = (sraw + 1023u) & ~1023u;
uint8_t* smem_al = smem_raw + (sbase - sraw);
const int tid = threadIdx.x;
const int warp = tid >> 5, lane = tid & 31;
const int g = lane >> 2, c = lane & 3;
const int gr = blockIdx.x;
const uint32_t bar_full = sbase + C::OFF_BAR;
const uint32_t bar_empty = bar_full + C::NSTAGE * 8;
const uint8_t* wsrc = w + (size_t)gr * C::NIT * C::WSTG;

float* corr = reinterpret_cast<float*>(smem_al + C::OFF_CORR);
float* corr2 = corr + C::R * C::CSTR;
const float dummy = scale * 1.0842021724855044e-19f;
for (int i = tid; i < 2 * C::R * C::CSTR; i += C::NT) corr[i] = 0.f;

if (tid == 32 * C::PWARP) {
prefetch_tmap(&tmx);
#pragma unroll
for (int s = 0; s < C::NSTAGE; ++s) {
mbar_init(bar_full + 8 * s, 1);
mbar_init(bar_empty + 8 * s, C::NCW + 1);
}
fence_mbar_init();
for (int it = 0; it < (C::NIT < C::NSTAGE ? C::NIT : C::NSTAGE); ++it) {
const uint32_t fb = bar_full + 8 * it;
mbar_expect_tx(fb, C::WSTG + (uint32_t)(C::KBS * 128) * (uint32_t)m);
bulk_g2s(sbase + it * C::WSTS, wsrc + (size_t)it * C::WSTG, C::WSTG, fb);
#pragma unroll
for (int kb = 0; kb < C::KBS; ++kb)
tma_load_2d(sbase + C::OFF_X + it * C::XST + kb * (C::TOKP * 128), &tmx, fb,
it * (C::KBS * 64) + kb * 64, 0);
}
}
__syncthreads();

float acc[C::M16][C::NTL][2][4];
#pragma unroll
for (int q = 0; q < C::M16; ++q)
#pragma unroll
for (int t = 0; t < C::NTL; ++t)
#pragma unroll
for (int st = 0; st < 2; ++st)
#pragma unroll
for (int i = 0; i < 4; ++i) acc[q][t][st][i] = 0.f;

if (warp == C::PWARP + 1) {

int slot = 0;
uint32_t ph = 0;
for (int it = 0; it < C::NIT; ++it) {
mbar_wait(bar_full + 8 * slot, ph);
{
const uint8_t* hp = smem_al + slot * C::WSTS + C::PAY;
const int cnt = *reinterpret_cast<const int*>(hp);
if (lane < m) {
const int r = lane & 7;
const uint8_t* xs = smem_al + C::OFF_X + slot * C::XST + (lane >> 3) * 1024 + r * 128;
for (int e = 0; e < cnt; ++e) {
const uint2 ev = *reinterpret_cast<const uint2*>(hp + 8 + e * 8);
const int kk = (int)(ev.x & 0xFFFFu);
const int kbx = kk >> 6, kc = kk & 63;
const uint16_t xb = *reinterpret_cast<const uint16_t*>(
xs + kbx * (C::TOKP * 128) + (((kc >> 3) ^ r) << 4) + ((kc & 7) << 1));
const float xv = __uint_as_float(((uint32_t)xb) << 16);
const int ci = (int)(ev.x >> 16) * C::CSTR + lane;
corr[ci] = fmaf(__uint_as_float(ev.y), xv, corr[ci]);
corr2[ci] += xv;
}
}
}
__syncwarp();
if (lane == 0 && (it + C::NSTAGE < C::NIT)) mbar_arrive(bar_empty + 8 * slot);
if (++slot == C::NSTAGE) { slot = 0; ph ^= 1; }
}
} else if (warp == C::PWARP) {
if (lane == 0) {
int slot = 0;
uint32_t ph = 1;
for (int it = C::NSTAGE; it < C::NIT; ++it) {
mbar_wait(bar_empty + 8 * slot, ph ^ 1);
const uint32_t fb = bar_full + 8 * slot;
mbar_expect_tx(fb, C::WSTG + (uint32_t)(C::KBS * 128) * (uint32_t)m);
bulk_g2s(sbase + slot * C::WSTS, wsrc + (size_t)it * C::WSTG, C::WSTG, fb);
#pragma unroll
for (int kb = 0; kb < C::KBS; ++kb)
tma_load_2d(sbase + C::OFF_X + slot * C::XST + kb * (C::TOKP * 128), &tmx, fb,
it * (C::KBS * 64) + kb * 64, 0);
if (++slot == C::NSTAGE) { slot = 0; ph ^= 1; }
}
}
__syncwarp();
} else {
int slot = 0;
uint32_t ph = 0;
for (int it = 0; it < C::NIT; ++it) {
mbar_wait(bar_full + 8 * slot, ph);
const uint32_t sa = sbase + slot * C::WSTS;
const uint32_t xb = sbase + C::OFF_X + slot * C::XST;
#pragma unroll
for (int j = 0; j < C::KG; ++j) {
const int kb = warp + C::NCW * j;
const uint32_t pb = sa + kb * C::KBLK;
uint32_t S01[2 * C::NTLF][2], NW[2 * C::NTLF];
#pragma unroll
for (int gi = 0; gi < 2 * C::NTLF; ++gi) {
lds64(pb + gi * 256 + lane * 8, S01[gi]);
NW[gi] = lds32(pb + 2 * C::NTLF * 256 + gi * 128 + lane * 4);
}
uint32_t PS[4] = {0u, 0u, 0u, 0u}, PN[2] = {0u, 0u};
if (C::HASP && g < C::RV) {
const int sl = g * 4 + c;
lds128(pb + 768 * C::NTLF + sl * 16, PS);
lds64(pb + 768 * C::NTLF + C::RV * 64 + sl * 8, PN);
}
#pragma unroll
for (int p = 0; p < 2; ++p) {
uint32_t af[C::M16][2][4];
#pragma unroll
for (int q = 0; q < C::M16; ++q) {
const uint32_t xa = xb + kb * (C::TOKP * 128) + (16 * q + g) * 128 + (((2 * c + p) ^ g) << 4);
lds128(xa, af[q][0]);
if (C::TOKP >= 16) lds128(xa + 8 * 128, af[q][1]);
else { af[q][1][0] = af[q][1][1] = af[q][1][2] = af[q][1][3] = 0u; }
}
#pragma unroll
for (int t = 0; t < C::NTLF; ++t) {
const int gi = p * C::NTLF + t;
uint32_t dq[4];
dec_lh(S01[gi][0], S01[gi][1], NW[gi], hk, dq);
const uint32_t bA0 = dq[0], bA1 = dq[2], bB0 = dq[1], bB1 = dq[3];
#pragma unroll
for (int q = 0; q < C::M16; ++q) {
mma_bf16(acc[q][t][0], af[q][0][0], af[q][1][0], af[q][0][1], af[q][1][1], bA0, bA1);
mma_bf16(acc[q][t][1], af[q][0][2], af[q][1][2], af[q][0][3], af[q][1][3], bB0, bB1);
}
}
if constexpr (C::HASP) {
const uint32_t s0w = p ? PS[2] : PS[0], s1w = p ? PS[3] : PS[1], nww = PN[p];
uint32_t dp[4];
dec_lh(s0w, s1w, nww, hk, dp);
const uint32_t pA0 = dp[0], pA1 = dp[2], pB0 = dp[1], pB1 = dp[3];
const bool vr = g < C::RV;
#pragma unroll
for (int q = 0; q < C::M16; ++q) {
mma_bf16(acc[q][C::NTL - 1][0], af[q][0][0], af[q][1][0], af[q][0][1], af[q][1][1], vr ? pA0 : 0u, vr ? pA1 : 0u);
mma_bf16(acc[q][C::NTL - 1][1], af[q][0][2], af[q][1][2], af[q][0][3], af[q][1][3], vr ? pB0 : 0u, vr ? pB1 : 0u);
}
}
}
}
__syncwarp();
if (lane == 0 && (it + C::NSTAGE < C::NIT)) mbar_arrive(bar_empty + 8 * slot);
if (++slot == C::NSTAGE) { slot = 0; ph ^= 1; }
}
}
__syncwarp();
__syncthreads();

float* part = reinterpret_cast<float*>(smem_al);
if (warp < C::NCW) {
#pragma unroll
for (int q = 0; q < C::M16; ++q)
#pragma unroll
for (int t = 0; t < C::NTL; ++t) {
const float v0 = acc[q][t][0][0] + acc[q][t][1][0];
const float v1 = acc[q][t][0][1] + acc[q][t][1][1];
const int tok0 = 16 * q + g, row0 = 8 * t + 2 * c;
*reinterpret_cast<float2*>(part + ((warp * C::TOKP + tok0) * C::PR + row0)) = make_float2(v0, v1);
if (C::TOKP >= 16) {
const float v2 = acc[q][t][0][2] + acc[q][t][1][2];
const float v3 = acc[q][t][0][3] + acc[q][t][1][3];
*reinterpret_cast<float2*>(part + ((warp * C::TOKP + tok0 + 8) * C::PR + row0)) = make_float2(v2, v3);
}
}
}
__syncthreads();
for (int idx = tid; idx < C::R * m; idx += C::NT) {
const int tok = idx / C::R;
const int row = idx - tok * C::R;
float sum = 0.f;
#pragma unroll
for (int wi = 0; wi < C::NCW; ++wi) sum += part[(wi * C::TOKP + tok) * C::PR + row];
out[(size_t)tok * C::N + (size_t)gr * C::R + row] = __float2bfloat16_rn(fmaf(sum, scale, -dummy * corr2[row * C::CSTR + tok]) + corr[row * C::CSTR + tok]);
}
}

template <class C>
void launch_wc(const at::Tensor& x, const at::Tensor& w, at::Tensor& out, int m, float* scratch,
unsigned* counters, unsigned long long* dbg, float scale) {
TORCH_CHECK(m >= 1 && m <= C::TOKP, "m out of range for this variant");
TORCH_CHECK(x.size(0) == m && x.size(1) == C::K, "bad x shape");
TORCH_CHECK(((uintptr_t)x.data_ptr() & 15) == 0 && ((uintptr_t)w.data_ptr() & 15) == 0, "alignment");
CUtensorMap tmx;
make_map(&tmx, x.data_ptr(), (uint64_t)m, (uint64_t)C::K, (uint32_t)m);
cudaLaunchConfig_t lc = {};
lc.gridDim = dim3(C::NCTA, 1, 1);
lc.blockDim = dim3(C::NT, 1, 1);
lc.dynamicSmemBytes = C::SMEM;
lc.stream = c10::cuda::getCurrentCUDAStream().stream();
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = C::S;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
lc.attrs = attr;
lc.numAttrs = (C::MODE == 1) ? 1 : 0;
const uint8_t* wp = (const uint8_t*)w.data_ptr();
__nv_bfloat16* op = (__nv_bfloat16*)out.data_ptr();
void* args[] = {&tmx, &wp, &op, (void*)&m, &scratch, &counters, &dbg, &scale};
auto e = cudaLaunchKernelExC(&lc, (const void*)wc_kernel<C>, args);
TORCH_CHECK(e == cudaSuccess, "cudaLaunchKernelExC failed: ", cudaGetErrorString(e));
}

template <class C>
void init_attr_wc() {
auto e = cudaFuncSetAttribute(wc_kernel<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute failed");
}

template <class C>
void reg_wc(const std::string& name) {
table().push_back(Variant{name + "_mt" + std::to_string(C::TOKP / 8), C::N, C::K, C::G, C::RT, C::S, C::KBS * 2,
C::NIT, C::MODE, C::TOKP / 8, C::SMEM, C::NCTA, C::SCRATCH,
&launch_wc<C>, &init_attr_wc<C>, 2, C::ILV});
}

template <class C>
void launch_ws(const at::Tensor& x, const at::Tensor& w, at::Tensor& out, int m, float* scratch,
unsigned* counters, unsigned long long* dbg, float scale) {
TORCH_CHECK(m >= 1 && m <= C::TOKP, "m out of range for this variant");
TORCH_CHECK(x.size(0) == m && x.size(1) == C::K, "bad x shape");
TORCH_CHECK(((uintptr_t)x.data_ptr() & 15) == 0 && ((uintptr_t)w.data_ptr() & 15) == 0, "alignment");
CUtensorMap tmx;
make_map(&tmx, x.data_ptr(), (uint64_t)m, (uint64_t)C::K, (uint32_t)m);
cudaLaunchConfig_t lc = {};
lc.gridDim = dim3(C::NCTA, 1, 1);
lc.blockDim = dim3(C::NT, 1, 1);
lc.dynamicSmemBytes = C::SMEM;
lc.stream = c10::cuda::getCurrentCUDAStream().stream();
lc.numAttrs = 0;
const uint8_t* wp = (const uint8_t*)w.data_ptr();
__nv_bfloat16* op = (__nv_bfloat16*)out.data_ptr();
unsigned hk = 0x20202020u;
void* args[] = {&tmx, &wp, &op, (void*)&m, &scale, &hk, &dbg};
auto e = cudaLaunchKernelExC(&lc, (const void*)ws_kernel<C>, args);
TORCH_CHECK(e == cudaSuccess, "cudaLaunchKernelExC failed: ", cudaGetErrorString(e));
}

template <class C>
void init_attr_ws() {
auto e = cudaFuncSetAttribute(ws_kernel<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute failed");
}

template <class C>
void reg_ws(const std::string& name) {
table().push_back(Variant{name + "_mt" + std::to_string(C::TOKP / 8), C::N, C::K, C::G, C::NTL, 1, C::KBS * 2,
C::NIT, 0, C::TOKP / 8, C::SMEM, C::NCTA, 0, &launch_ws<C>, &init_attr_ws<C>, 3, C::RV});
}

__device__ __forceinline__ void bar_sync_named(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive_named(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ uint32_t lds16(uint32_t addr) {
uint32_t v;
asm volatile("{\n.reg .u16 t;\nld.shared.u16 t, [%1];\ncvt.u32.u16 %0, t;\n}\n" : "=r"(v) : "r"(addr) : "memory");
return v;
}

template <int TOKP_, int N_, int K_, int KBS_, int NSTAGE_, int NWG_, int RT_, int RTW_, int ILV_ = 1, int ABL_ = 0, int TL_ = 0,
int EPI_ = 0, int NSUBL_ = 1, int EXE_ = 0, int LH_ = 0, int ROT_ = 0, int WF_ = 0, int PI_ = 0>
struct RCfg {
static constexpr int TOKP = TOKP_, N = N_, K = K_, KBS = KBS_, NSTAGE = NSTAGE_, NWG = NWG_, RT = RT_, RTW = RTW_,
ILV = ILV_, ABL = ABL_, TL = TL_, EPI = EPI_, NSUBL = NSUBL_, EXE = EXE_, LH = LH_, ROT = ROT_, WF = WF_, PI = PI_;
static constexpr int S = 1, MODE = 0, MB = 1;
static constexpr int R = 16 * RT_;
static constexpr int G = N / R;
static constexpr int NIT = K / (KBS * 64);
static constexpr int WPR = RT / RTW;
static constexpr int NCW = WPR * NWG;
static constexpr int PWARP = NCW;
static constexpr int KG = KBS / NWG;
static constexpr int NT = 32 * (NCW + 2);
static constexpr int MT = TOKP / 8;
static constexpr int PAY = KBS * RT * 1536;
static constexpr int WSTG = PAY + 128;
static constexpr int WSTS = ((WSTG + 1023) / 1024) * 1024;
static constexpr int XST = KBS * TOKP * 128;
static constexpr int STR = TOKP + 4;
static constexpr int PARTB = NWG * R * STR * 4;
static constexpr int CORR = 2 * R * STR * 4;
static constexpr int KPS = KBS / NSUBL;
static constexpr int OFF_X = NSTAGE * WSTS;
static constexpr int OFF_CORR = OFF_X + NSTAGE * XST;
static constexpr int OFF_PART = OFF_CORR + CORR;
static constexpr int OFF_BAR = OFF_PART + (EPI_ ? PARTB : 0);
static constexpr int SMEM = OFF_BAR + 2 * NSTAGE * 8 + 8 * NSUBL_ + 1024;
static constexpr int NCTA = G;
static constexpr long SCRATCH = 0;
static_assert(N % R == 0, "N");
static_assert(K % (KBS * 64) == 0, "K");
static_assert(RT % RTW == 0, "rtw");
static_assert(KBS % NWG == 0 && KBS >= NWG, "kbs");
static_assert(NIT % 2 == 0, "nit even");
static_assert(SMEM <= 232448, "smem");
static_assert(NCTA <= 132, "one wave");
static_assert(EPI_ || PARTB <= NSTAGE * WSTS, "part alias");
static_assert(TOKP == 8 || TOKP == 16 || TOKP == 24 || TOKP == 32, "tokp");
static_assert(R % 32 == 0, "R");
static_assert(KBS % NSUBL_ == 0, "nsubl");
static_assert(NSUBL_ == 1 || NIT > NSTAGE, "last stage issued by the producer loop");
};

template <class C>
__device__ __forceinline__ void rc_mma(float (&acc)[C::MT][2][4], const uint32_t (&AW)[4], uint32_t e0, uint32_t e1,
const uint32_t (&bf)[C::MT][4]) {
uint32_t a0[4], a1[4];
if constexpr (C::ABL & 4) {
a0[0] = AW[0]; a0[1] = AW[1]; a0[2] = AW[2]; a0[3] = AW[3] ^ e0;
a1[0] = AW[0] ^ e1; a1[1] = AW[1]; a1[2] = AW[2]; a1[3] = AW[3];
} else {
a0[0] = dec_pair<0>(AW[0], e0); a0[1] = dec_pair<2>(AW[1], e0);
a0[2] = dec_pair<1>(AW[0], e0); a0[3] = dec_pair<3>(AW[1], e0);
a1[0] = dec_pair<0>(AW[2], e1); a1[1] = dec_pair<2>(AW[3], e1);
a1[2] = dec_pair<1>(AW[2], e1); a1[3] = dec_pair<3>(AW[3], e1);
}
if constexpr (!(C::ABL & 8)) {
#pragma unroll
for (int nt = 0; nt < C::MT; ++nt) {
mma_bf16(acc[nt][0], a0[0], a0[1], a0[2], a0[3], bf[nt][0], bf[nt][1]);
mma_bf16(acc[nt][1], a1[0], a1[1], a1[2], a1[3], bf[nt][2], bf[nt][3]);
}
} else {
acc[0][0][0] += __uint_as_float(a0[0] ^ a0[1] ^ a0[2] ^ a0[3] ^ a1[0] ^ a1[1] ^ a1[2] ^ a1[3] ^ bf[0][0] ^ bf[0][3]);
}
}

template <class C>
__device__ __forceinline__ void rc_mma_lh(float (&acc)[C::MT][2][4], const uint32_t (&AW)[4], uint32_t xg, uint32_t xh, uint32_t hk,
const uint32_t (&bf)[C::MT][4]) {
uint32_t og[4], oh[4];
if constexpr (C::ABL & 4) {
og[0] = AW[0]; og[1] = AW[1]; og[2] = AW[2] ^ xg; og[3] = AW[3];
oh[0] = AW[2]; oh[1] = AW[3] ^ xh; oh[2] = AW[0]; oh[3] = AW[1];
} else {
dec_lh(AW[0], AW[1], xg, hk, og);
dec_lh(AW[2], AW[3], xh, hk, oh);
}
if constexpr (!(C::ABL & 8)) {
#pragma unroll
for (int nt = 0; nt < C::MT; ++nt) {
mma_bf16(acc[nt][0], og[0], oh[0], og[2], oh[2], bf[nt][0], bf[nt][1]);
mma_bf16(acc[nt][1], og[1], oh[1], og[3], oh[3], bf[nt][2], bf[nt][3]);
}
} else {
acc[0][0][0] += __uint_as_float(og[0] ^ og[1] ^ og[2] ^ og[3] ^ oh[0] ^ oh[1] ^ oh[2] ^ oh[3] ^ bf[0][0] ^ bf[0][3]);
}
}

template <class C>
__global__ void __launch_bounds__(C::NT, 1)
rc_kernel(const __grid_constant__ CUtensorMap tmx, const uint8_t* __restrict__ w, __nv_bfloat16* __restrict__ out,
int m, float scale, unsigned long long* __restrict__ dbg, unsigned hk) {
extern __shared__ __align__(1024) uint8_t smem_raw[];
const uint32_t sraw = smem_u32(smem_raw);
const uint32_t sbase = (sraw + 1023u) & ~1023u;
uint8_t* smem_al = smem_raw + (sbase - sraw);
const int tid = threadIdx.x;
const int warp = tid >> 5, lane = tid & 31;
const int g = lane >> 2, c = lane & 3;
const int wg = warp / C::WPR, wr = warp % C::WPR;
const int gr = blockIdx.x;
const uint32_t bar_full = sbase + C::OFF_BAR;
const uint32_t bar_empty = bar_full + C::NSTAGE * 8;
const uint32_t bar_sub = bar_empty + C::NSTAGE * 8;

const uint8_t* wsrc = C::ILV ? (w + (size_t)gr * C::WSTG) : (w + (size_t)gr * ((size_t)C::NIT * C::WSTG));
constexpr size_t wst = C::ILV ? (size_t)C::NCTA * C::WSTG : (size_t)C::WSTG;

float* corr = reinterpret_cast<float*>(smem_al + C::OFF_CORR);
float* corr2 = corr + C::R * C::STR;
const float dummy = scale * (C::LH ? __uint_as_float((hk & 0xffu) << 24) : 1.0842021724855044e-19f);
if constexpr (!C::PI) {
if (tid == 32 * C::PWARP) {
#pragma unroll
for (int s_ = 0; s_ < C::NSTAGE; ++s_) {
mbar_init(bar_full + 8 * s_, 1);
mbar_init(bar_empty + 8 * s_, C::NCW + 1);
}
#pragma unroll
for (int h = 0; h < C::NSUBL; ++h) mbar_init(bar_sub + 8 * h, 1);
fence_mbar_init();
for (int it = 0; it < (C::NIT < C::NSTAGE ? C::NIT : C::NSTAGE); ++it) {
const uint32_t fb = bar_full + 8 * it;
mbar_expect_tx(fb, C::WSTG + (uint32_t)(C::KBS * 128) * (uint32_t)m);
bulk_g2s(sbase + it * C::WSTS, wsrc + (size_t)it * wst, C::WSTG, fb);
if (it == 0) prefetch_tmap(&tmx);
#pragma unroll
for (int kb = 0; kb < C::KBS; ++kb)
tma_load_2d(sbase + C::OFF_X + it * C::XST + kb * (C::TOKP * 128), &tmx, fb,
((it + gr * C::ROT) % C::NIT) * (C::KBS * 64) + kb * 64, 0);
}
}
}
for (int i = tid; i < 2 * C::R * C::STR; i += C::NT) corr[i] = 0.f;

if (C::PI && warp == C::PWARP) {
if (lane == 0) {
prefetch_tmap(&tmx);
#pragma unroll
for (int s = 0; s < C::NSTAGE; ++s) {
mbar_init(bar_full + 8 * s, 1);
mbar_init(bar_empty + 8 * s, C::NCW + 1);
}
#pragma unroll
for (int h = 0; h < C::NSUBL; ++h) mbar_init(bar_sub + 8 * h, 1);
fence_mbar_init();
}
if constexpr (C::PI) __syncwarp();
for (int it = 0; it < (C::NIT < C::NSTAGE ? C::NIT : C::NSTAGE); ++it) {
const uint32_t fb = bar_full + 8 * it;
if constexpr (C::PI) {
if (lane == 0) {
mbar_expect_tx(fb, C::WSTG + (uint32_t)(C::KBS * 128) * (uint32_t)m);
bulk_g2s(sbase + it * C::WSTS, wsrc + (size_t)it * wst, C::WSTG, fb);
}
if (lane < C::KBS)
tma_load_2d(sbase + C::OFF_X + it * C::XST + lane * (C::TOKP * 128), &tmx, fb,
((it + gr * C::ROT) % C::NIT) * (C::KBS * 64) + lane * 64, 0);
} else {
mbar_expect_tx(fb, C::WSTG + (uint32_t)(C::KBS * 128) * (uint32_t)m);
bulk_g2s(sbase + it * C::WSTS, wsrc + (size_t)it * wst, C::WSTG, fb);
#pragma unroll
for (int kb = 0; kb < C::KBS; ++kb)
tma_load_2d(sbase + C::OFF_X + it * C::XST + kb * (C::TOKP * 128), &tmx, fb,
((it + gr * C::ROT) % C::NIT) * (C::KBS * 64) + kb * 64, 0);
}
}
}
__syncthreads();

float acc[C::RTW][C::MT][2][4];
#pragma unroll
for (int r = 0; r < C::RTW; ++r)
#pragma unroll
for (int nt = 0; nt < C::MT; ++nt)
#pragma unroll
for (int st = 0; st < 2; ++st)
#pragma unroll
for (int i = 0; i < 4; ++i) acc[r][nt][st][i] = 0.f;

if (warp == C::PWARP + 1) {

int slot = 0;
uint32_t ph = 0;
for (int it = 0; it < ((C::ABL & 2048) ? 0 : C::NIT); ++it) {
if (C::NSUBL > 1 && it == C::NIT - 1) {
#pragma unroll
for (int h = 0; h < C::NSUBL; ++h) mbar_wait(bar_sub + 8 * h, 0);
} else {
mbar_wait(bar_full + 8 * slot, ph);
}
const uint32_t hpa = sbase + slot * C::WSTS + C::PAY;
if constexpr (!C::EXE) {
if constexpr (!(C::ABL & (32 | 64))) {
const uint8_t* hp = smem_al + slot * C::WSTS + C::PAY;
const int cnt = *reinterpret_cast<const int*>(hp);
if (lane < m) {
const int r = lane & 7;
const uint8_t* xs = smem_al + C::OFF_X + slot * C::XST + (lane >> 3) * 1024 + r * 128;
for (int e = 0; e < cnt; ++e) {
const uint2 ev = *reinterpret_cast<const uint2*>(hp + 8 + e * 8);
const int kk = (int)(ev.x & 0xFFFFu);
const int kbx = kk >> 6, kc = kk & 63;
const uint16_t xb = *reinterpret_cast<const uint16_t*>(
xs + kbx * (C::TOKP * 128) + (((kc >> 3) ^ r) << 4) + ((kc & 7) << 1));
const float xv = __uint_as_float(((uint32_t)xb) << 16);
const int ci = (int)(ev.x >> 16) * C::STR + lane;
corr[ci] = fmaf(__uint_as_float(ev.y), xv, corr[ci]);
corr2[ci] += xv;
}
}
}
__syncwarp();
if (lane == 0 && (it + C::NSTAGE < C::NIT)) mbar_arrive(bar_empty + 8 * slot);
} else {

constexpr int EMAX = 15;
const int cnt = (C::ABL & (32 | 64)) ? 0 : (int)lds32(hpa);
uint32_t evx[EMAX], evy[EMAX], xbv[EMAX];
const uint32_t xsa = sbase + C::OFF_X + slot * C::XST + (lane >> 3) * 1024 + (lane & 7) * 128;
if (cnt > 0) {
#pragma unroll
for (int e = 0; e < EMAX; ++e) {
uint32_t t[2];
lds64(hpa + 8 + e * 8, t);
evx[e] = t[0]; evy[e] = t[1];
}
#pragma unroll
for (int e = 0; e < EMAX; ++e) {
const int kk = (int)(evx[e] & 0xFFFFu);
const int kbx = kk >> 6, kc = kk & 63;
xbv[e] = lds16(xsa + kbx * (C::TOKP * 128) + (((kc >> 3) ^ (lane & 7)) << 4) + ((kc & 7) << 1));
}
}
__syncwarp();
if (lane == 0 && (it + C::NSTAGE < C::NIT)) mbar_arrive(bar_empty + 8 * slot);
if (cnt > 0 && lane < m) {
#pragma unroll
for (int e = 0; e < EMAX; ++e) {
if (e < cnt) {
const float xv = __uint_as_float(xbv[e] << 16);
const int ci = (int)(evx[e] >> 16) * C::STR + lane;
corr[ci] = fmaf(__uint_as_float(evy[e]), xv, corr[ci]);
corr2[ci] += xv;
}
}
}
}
if (++slot == C::NSTAGE) { slot = 0; ph ^= 1; }
}
if constexpr (C::EPI) { bar_arrive_named(1, (C::NCW + 1) * 32); }
} else if (warp == C::PWARP && C::PI && C::NSUBL == 1) {
int slot = 0;
uint32_t ph = 1;
for (int it = C::NSTAGE; it < ((C::ABL & 2048) ? C::NSTAGE : C::NIT); ++it) {
mbar_wait(bar_empty + 8 * slot, ph ^ 1);
const uint32_t fb = bar_full + 8 * slot;
if (lane == 0) {
mbar_expect_tx(fb, C::WSTG + (uint32_t)(C::KBS * 128) * (uint32_t)m);
bulk_g2s(sbase + slot * C::WSTS, wsrc + (size_t)it * wst, C::WSTG, fb);
}
if (lane < C::KBS)
tma_load_2d(sbase + C::OFF_X + slot * C::XST + lane * (C::TOKP * 128), &tmx, fb,
((it + gr * C::ROT) % C::NIT) * (C::KBS * 64) + lane * 64, 0);
if (++slot == C::NSTAGE) { slot = 0; ph ^= 1; }
}
} else if (warp == C::PWARP) {
if (lane == 0) {
int slot = 0;
uint32_t ph = 1;
for (int it = C::NSTAGE; it < ((C::ABL & 2048) ? C::NSTAGE : C::NIT); ++it) {
mbar_wait(bar_empty + 8 * slot, ph ^ 1);
if (C::NSUBL > 1 && it == C::NIT - 1) {
#pragma unroll
for (int h = 0; h < C::NSUBL; ++h) {
const uint32_t fb = bar_sub + 8 * h;
constexpr uint32_t PB = (uint32_t)(C::PAY / C::NSUBL);
mbar_expect_tx(fb, PB + (h == C::NSUBL - 1 ? 128u : 0u) + (uint32_t)(C::KPS * 128) * (uint32_t)m);
bulk_g2s(sbase + slot * C::WSTS + h * PB, wsrc + (size_t)it * wst + (size_t)h * PB, PB + (h == C::NSUBL - 1 ? 128u : 0u), fb);
#pragma unroll
for (int kk = 0; kk < C::KPS; ++kk) {
const int kb = h * C::KPS + kk;
tma_load_2d(sbase + C::OFF_X + slot * C::XST + kb * (C::TOKP * 128), &tmx, fb,
((it + gr * C::ROT) % C::NIT) * (C::KBS * 64) + kb * 64, 0);
}
}
} else {
const uint32_t fb = bar_full + 8 * slot;
mbar_expect_tx(fb, C::WSTG + (uint32_t)(C::KBS * 128) * (uint32_t)m);
bulk_g2s(sbase + slot * C::WSTS, wsrc + (size_t)it * wst, C::WSTG, fb);
#pragma unroll
for (int kb = 0; kb < C::KBS; ++kb)
tma_load_2d(sbase + C::OFF_X + slot * C::XST + kb * (C::TOKP * 128), &tmx, fb,
((it + gr * C::ROT) % C::NIT) * (C::KBS * 64) + kb * 64, 0);
}
if (++slot == C::NSTAGE) { slot = 0; ph ^= 1; }
}
}
__syncwarp();
} else {
int slot = 0;
uint32_t ph = 0;
for (int it = 0; it < C::NIT; ++it) {
const bool last = (it == C::NIT - 1);
if (!(C::NSUBL > 1 && last) && (!(C::ABL & 2048) || it < C::NSTAGE)) {
if constexpr (C::ABL & 4096) mbar_wait_spin(bar_full + 8 * slot, ph); else mbar_wait(bar_full + 8 * slot, ph);
}
if constexpr (!(C::ABL & 32)) {
const uint32_t sa = sbase + slot * C::WSTS;
const uint32_t xb = sbase + C::OFF_X + slot * C::XST;
if constexpr (C::WF) {

uint32_t A0[C::KG][C::RTW][4], A1[C::KG][C::RTW][4], EE[C::KG][C::RTW][4];
#pragma unroll
for (int j = 0; j < C::KG; ++j)
#pragma unroll
for (int r = 0; r < C::RTW; ++r) {
const uint32_t pb = sa + ((wg + C::NWG * j) * C::RT + wr * C::RTW + r) * 1536;
lds128(pb + lane * 16, A0[j][r]);
lds128(pb + 512 + lane * 16, A1[j][r]);
lds128(pb + 1024 + lane * 16, EE[j][r]);
}
#pragma unroll
for (int j = 0; j < C::KG; ++j) {
const uint32_t xk = xb + (wg + C::NWG * j) * (C::TOKP * 128);
uint32_t bf[2][C::MT][4];
#pragma unroll
for (int P = 0; P < 2; ++P)
#pragma unroll
for (int nt = 0; nt < C::MT; ++nt)
lds128(xk + nt * 1024 + g * 128 + (((2 * c + P) ^ g) << 4), bf[P][nt]);
#pragma unroll
for (int r = 0; r < C::RTW; ++r) {
rc_mma<C>(acc[r], A0[j][r], EE[j][r][0], EE[j][r][1], bf[0]);
rc_mma<C>(acc[r], A1[j][r], EE[j][r][2], EE[j][r][3], bf[1]);
}
}
} else {
#pragma unroll
for (int j = 0; j < C::KG; ++j) {
if constexpr ((C::ABL & 512) != 0) { if (it == C::NIT - 1) continue; }
if constexpr ((C::ABL & 256) != 0) { if (it == C::NIT - 1 && j > 0) continue; }
const int kb = wg + C::NWG * j;
if (C::NSUBL > 1 && last) {
mbar_wait(bar_sub + 8 * (kb / C::KPS), 0);
}
const uint32_t xk = xb + kb * (C::TOKP * 128);
uint32_t bf[2][C::MT][4];
#pragma unroll
for (int P = 0; P < 2; ++P)
#pragma unroll
for (int nt = 0; nt < C::MT; ++nt) {
if constexpr ((C::ABL & 1)) {
#pragma unroll
for (int i = 0; i < 4; ++i) bf[P][nt][i] = 0x3c003c00u + (uint32_t)(lane + nt + i + P);
} else if constexpr ((C::ABL & 16)) {
if (wr == 0) lds128(xk + nt * 1024 + g * 128 + (((2 * c + P) ^ g) << 4), bf[P][nt]);
else {
#pragma unroll
for (int i = 0; i < 4; ++i) bf[P][nt][i] = 0x3c003c00u + (uint32_t)(lane + nt + i + P);
}
} else {
lds128(xk + nt * 1024 + g * 128 + (((2 * c + P) ^ g) << 4), bf[P][nt]);
}
}
#pragma unroll
for (int r = 0; r < C::RTW; ++r) {
const uint32_t pb = sa + (kb * C::RT + wr * C::RTW + r) * 1536;
uint32_t A0[4], A1[4], EE[4];
if constexpr (C::ABL & 2) {
#pragma unroll
for (int i = 0; i < 4; ++i) { A0[i] = 0x01010101u * (uint32_t)(lane + i); A1[i] = A0[i] + 7u; EE[i] = A0[i] ^ 0x1234u; }
} else {
lds128(pb + lane * 16, A0);
lds128(pb + 512 + lane * 16, A1);
lds128(pb + 1024 + lane * 16, EE);
}
if constexpr (C::LH) {
rc_mma_lh<C>(acc[r], A0, EE[0], EE[1], hk, bf[0]);
rc_mma_lh<C>(acc[r], A1, EE[2], EE[3], hk, bf[1]);
} else {
rc_mma<C>(acc[r], A0, EE[0], EE[1], bf[0]);
rc_mma<C>(acc[r], A1, EE[2], EE[3], bf[1]);
}
}
}
}
__syncwarp();
}
if (!(C::ABL & 2048) && lane == 0 && (it + C::NSTAGE < C::NIT)) mbar_arrive(bar_empty + 8 * slot);
if (++slot == C::NSTAGE) { slot = 0; ph ^= 1; }
}

if constexpr (C::EPI) {

if constexpr (C::ABL & 128) return;
float* part = reinterpret_cast<float*>(smem_al + C::OFF_PART);
#pragma unroll
for (int r = 0; r < C::RTW; ++r)
#pragma unroll
for (int hh = 0; hh < 2; ++hh) {
const int row = (wr * C::RTW + r) * 16 + g + hh * 8;
float* dst = part + (wg * C::R + row) * C::STR + 2 * c;
#pragma unroll
for (int nt = 0; nt < C::MT; ++nt)
*reinterpret_cast<float2*>(dst + nt * 8) =
make_float2(acc[r][nt][0][hh * 2] + acc[r][nt][1][hh * 2], acc[r][nt][0][hh * 2 + 1] + acc[r][nt][1][hh * 2 + 1]);
}
bar_sync_named(1, (C::NCW + 1) * 32);
if constexpr (!(C::ABL & 1024)) {
constexpr int NQ = C::TOKP / 4;
constexpr int NTC = C::NCW * 32;
if constexpr (C::ABL & 16384) {
constexpr int NTASK = (C::R * NQ + NTC - 1) / NTC;
__nv_bfloat16* stg = reinterpret_cast<__nv_bfloat16*>(smem_al) + warp * (NTASK * 4 * 32);
float4 s4v[NTASK], k1v[NTASK], k2v[NTASK];
#pragma unroll
for (int i = 0; i < NTASK; ++i) {
const int task = tid + i * NTC;
const bool okt = task < C::R * NQ;
const int row = okt ? (task % C::R) : 0;
const int t0 = okt ? ((task / C::R) * 4) : 0;
float4 s4 = *reinterpret_cast<const float4*>(part + row * C::STR + t0);
#pragma unroll
for (int q = 1; q < C::NWG; ++q) {
const float4 p4 = *reinterpret_cast<const float4*>(part + (q * C::R + row) * C::STR + t0);
s4.x += p4.x; s4.y += p4.y; s4.z += p4.z; s4.w += p4.w;
}
s4v[i] = s4;
k1v[i] = *reinterpret_cast<const float4*>(corr + row * C::STR + t0);
k2v[i] = *reinterpret_cast<const float4*>(corr2 + row * C::STR + t0);
}
#pragma unroll
for (int i = 0; i < NTASK; ++i) {
stg[(i * 4 + 0) * 32 + lane] = __float2bfloat16_rn(fmaf(s4v[i].x, scale, -dummy * k2v[i].x) + k1v[i].x);
stg[(i * 4 + 1) * 32 + lane] = __float2bfloat16_rn(fmaf(s4v[i].y, scale, -dummy * k2v[i].y) + k1v[i].y);
stg[(i * 4 + 2) * 32 + lane] = __float2bfloat16_rn(fmaf(s4v[i].z, scale, -dummy * k2v[i].z) + k1v[i].z);
stg[(i * 4 + 3) * 32 + lane] = __float2bfloat16_rn(fmaf(s4v[i].w, scale, -dummy * k2v[i].w) + k1v[i].w);
}
__syncwarp();
#pragma unroll
for (int p0 = 0; p0 < NTASK * 16; p0 += 32) {
const int p = p0 + lane;
const int i = p >> 4, k = (p >> 2) & 3, seg = p & 3;
const int task0 = warp * 32 + i * NTC;
const int t = (task0 / C::R) * 4 + k;
if (p < NTASK * 16 && task0 < C::R * NQ && t < m)
*reinterpret_cast<uint4*>(out + (size_t)t * C::N + (size_t)gr * C::R + (task0 % C::R) + seg * 8) =
*reinterpret_cast<const uint4*>(stg + (i * 4 + k) * 32 + seg * 8);
}
}
if constexpr (!(C::ABL & 16384))
for (int task = tid; task < C::R * NQ; task += NTC) {
const int row = task % C::R;
const int t0 = (task / C::R) * 4;
if (t0 < m) {
float4 s4 = *reinterpret_cast<const float4*>(part + row * C::STR + t0);
#pragma unroll
for (int q = 1; q < C::NWG; ++q) {
const float4 p4 = *reinterpret_cast<const float4*>(part + (q * C::R + row) * C::STR + t0);
s4.x += p4.x; s4.y += p4.y; s4.z += p4.z; s4.w += p4.w;
}
const float4 k1 = *reinterpret_cast<const float4*>(corr + row * C::STR + t0);
const float4 k2 = *reinterpret_cast<const float4*>(corr2 + row * C::STR + t0);
__nv_bfloat16* op = out + (size_t)t0 * C::N + (size_t)gr * C::R + row;
op[0] = __float2bfloat16_rn(fmaf(s4.x, scale, -dummy * k2.x) + k1.x);
if (t0 + 1 < m) op[C::N] = __float2bfloat16_rn(fmaf(s4.y, scale, -dummy * k2.y) + k1.y);
if (t0 + 2 < m) op[2 * (size_t)C::N] = __float2bfloat16_rn(fmaf(s4.z, scale, -dummy * k2.z) + k1.z);
if (t0 + 3 < m) op[3 * (size_t)C::N] = __float2bfloat16_rn(fmaf(s4.w, scale, -dummy * k2.w) + k1.w);
}
}
}
}
}
if constexpr (!C::EPI) {
__syncwarp();
__syncthreads();
if constexpr (C::ABL & 128) return;

float* part = reinterpret_cast<float*>(smem_al);
if (warp < C::NCW) {
#pragma unroll
for (int r = 0; r < C::RTW; ++r)
#pragma unroll
for (int hh = 0; hh < 2; ++hh) {
const int row = (wr * C::RTW + r) * 16 + g + hh * 8;
float* dst = part + (wg * C::R + row) * C::STR + 2 * c;
#pragma unroll
for (int nt = 0; nt < C::MT; ++nt)
*reinterpret_cast<float2*>(dst + nt * 8) =
make_float2(acc[r][nt][0][hh * 2] + acc[r][nt][1][hh * 2], acc[r][nt][0][hh * 2 + 1] + acc[r][nt][1][hh * 2 + 1]);
}
}
__syncthreads();
constexpr int NQ = C::TOKP / 4;
for (int task = tid; task < C::R * NQ; task += C::NT) {
const int row = task % C::R;
const int t0 = (task / C::R) * 4;
if (t0 < m) {
float4 s4 = *reinterpret_cast<const float4*>(part + row * C::STR + t0);
#pragma unroll
for (int q = 1; q < C::NWG; ++q) {
const float4 p4 = *reinterpret_cast<const float4*>(part + (q * C::R + row) * C::STR + t0);
s4.x += p4.x; s4.y += p4.y; s4.z += p4.z; s4.w += p4.w;
}
const float4 k1 = *reinterpret_cast<const float4*>(corr + row * C::STR + t0);
const float4 k2 = *reinterpret_cast<const float4*>(corr2 + row * C::STR + t0);
__nv_bfloat16* op = out + (size_t)t0 * C::N + (size_t)gr * C::R + row;
op[0] = __float2bfloat16_rn(fmaf(s4.x, scale, -dummy * k2.x) + k1.x);
if (t0 + 1 < m) op[C::N] = __float2bfloat16_rn(fmaf(s4.y, scale, -dummy * k2.y) + k1.y);
if (t0 + 2 < m) op[2 * (size_t)C::N] = __float2bfloat16_rn(fmaf(s4.z, scale, -dummy * k2.z) + k1.z);
if (t0 + 3 < m) op[3 * (size_t)C::N] = __float2bfloat16_rn(fmaf(s4.w, scale, -dummy * k2.w) + k1.w);
}
}
}
}

// Decode-window re-centering (exact power-of-two bookkeeping, no extra device ops): the host passes scale = 2^(ebase-64) (unchanged).
// The 4-bit exponent code cc = E-ebase is now decoded as E' = 16*A + cc (A = ebase>>4, hk byte = 8*A) instead of 64 + cc, so decoded
// weights are w * 2^-r with r = ebase-16*A in [0,15] (was 2^-(ebase-64), ~2^-44): fp32 MMA products/accumulators stay far from the fp32
// denormal range for tiny |x|. scale becomes 2^r; an escaped slot decodes to 2^(16*A-127) (device: __uint_as_float((hk & 0xff) << 24)).
static inline void lh_params(float& scale, unsigned& hk) {
unsigned sbits; memcpy(&sbits, &scale, 4);
const int eb = (int)((sbits >> 23) & 0xFFu) - 127 + 64;
int A = eb >> 4;
if (A < 1) A = 1;
hk = 0x01010101u * (unsigned)(8 * A);
const unsigned rb = (unsigned)(127 + eb - 16 * A) << 23;
memcpy(&scale, &rb, 4);
}

template <class C>
void launch_rc(const at::Tensor& x, const at::Tensor& w, at::Tensor& out, int m, float* scratch,
unsigned* counters, unsigned long long* dbg, float scale) {
TORCH_CHECK(m >= 1 && m <= C::TOKP, "m out of range for this variant");
TORCH_CHECK(x.size(0) == m && x.size(1) == C::K, "bad x shape");
TORCH_CHECK(((uintptr_t)x.data_ptr() & 15) == 0 && ((uintptr_t)w.data_ptr() & 15) == 0, "alignment");
CUtensorMap tmx;
make_map(&tmx, x.data_ptr(), (uint64_t)m, (uint64_t)C::K, (uint32_t)m);
cudaLaunchConfig_t lc = {};
lc.gridDim = dim3(C::NCTA, 1, 1);
lc.blockDim = dim3(C::NT, 1, 1);
lc.dynamicSmemBytes = C::SMEM;
lc.stream = c10::cuda::getCurrentCUDAStream().stream();
lc.numAttrs = 0;
const uint8_t* wp = (const uint8_t*)w.data_ptr();
__nv_bfloat16* op = (__nv_bfloat16*)out.data_ptr();
unsigned hk = 0x20202020u;
if constexpr (C::LH) lh_params(scale, hk);
void* args[] = {&tmx, &wp, &op, (void*)&m, &scale, &dbg, &hk};
auto e = cudaLaunchKernelExC(&lc, (const void*)rc_kernel<C>, args);
TORCH_CHECK(e == cudaSuccess, "cudaLaunchKernelExC failed: ", cudaGetErrorString(e));
}

template <class C>
void init_attr_rc() {
auto e = cudaFuncSetAttribute(rc_kernel<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute failed");
}

template <class C>
void reg_rc(const std::string& name) {
table().push_back(Variant{name + "_mt" + std::to_string(C::TOKP / 8), C::N, C::K, C::G, C::RT, 1, C::KBS * 2,
C::NIT, 0, C::TOKP / 8, C::SMEM, C::NCTA, C::SCRATCH,
&launch_rc<C>, &init_attr_rc<C>, 2, C::ILV | (C::LH << 2) | (C::ROT << 4)});
}

template <int TOKP_, int N_, int K_, int NTL_, int KBS_, int NSTAGE_, int NCW_, int ABL_ = 0, int TL_ = 0, int ILV_ = 0, int EPI_ = 0, int PSPLIT_ = 0, int XF_ = 0, int PI_ = 0, int LM_ = 0, int EI_ = 0>
struct RSCfg {
static constexpr int TOKP = TOKP_, N = N_, K = K_, NTL = NTL_, KBS = KBS_, NSTAGE = NSTAGE_, NCW = NCW_, RV = 8,
ABL = ABL_, TL = TL_, ILV = ILV_, EPI = EPI_, PSPLIT = PSPLIT_, XF = XF_, PI = PI_, LM = LM_, EI = EI_;
static constexpr int R = 8 * NTL;
static constexpr int G = N / R;
static constexpr int NIT = K / (KBS * 64);
static constexpr int KG = PSPLIT_ ? 1 : KBS / NCW;
static constexpr int M16 = (TOKP + 15) / 16;
static constexpr int PWARP = NCW;
static constexpr int NT = 32 * (NCW + 2);
static constexpr int KBLK = 768 * NTL;
static constexpr int PAY = KBS * KBLK;
static constexpr int WSTG = PAY + 128;
static constexpr int WSTS = ((WSTG + 1023) / 1024) * 1024;
static constexpr int XST = KBS * TOKP * 128;
static constexpr int CSTR = EPI_ ? (R + 4) : (TOKP + 1);
static constexpr int CORR = 2 * (EPI_ ? TOKP : R) * CSTR * 4;
static constexpr int PS = (((R + 31) / 32) * 32) + 8;
static constexpr int PR = 8 * NTL + 2;
static constexpr int PARTB = EPI_ ? NCW * TOKP * PS * 4 : NCW * TOKP * PR * 4;
static constexpr int OFF_X = NSTAGE * WSTS;
static constexpr int OFF_CORR = OFF_X + NSTAGE * XST;
static constexpr int OFF_BAR = OFF_CORR + CORR;
static constexpr int SMEM = OFF_BAR + 2 * NSTAGE * 8 + 1024;
static constexpr int NCTA = G;
static constexpr int S = 1, MODE = 0;
static constexpr long SCRATCH = 0;
static_assert(N % R == 0, "N");
static_assert(K % (KBS * 64) == 0, "K");
static_assert(PSPLIT_ ? (NCW == 2 * KBS) : (KBS % NCW == 0), "kbs");
static_assert(SMEM <= 232448, "smem");
static_assert(NCTA <= 132, "one wave");
static_assert(PARTB <= NSTAGE * WSTS + NSTAGE * XST, "part alias");
static_assert(TOKP == 8 || TOKP == 16 || TOKP == 32, "tokp");
static_assert(R % 4 == 0, "R");
};

template <class C>
__global__ void __launch_bounds__(C::NT, 1)
rs_kernel(const __grid_constant__ CUtensorMap tmx, const uint8_t* __restrict__ w, __nv_bfloat16* __restrict__ out,
int m, float scale, unsigned hk, unsigned long long* __restrict__ dbg) {
extern __shared__ __align__(1024) uint8_t smem_raw[];
const uint32_t sraw = smem_u32(smem_raw);
const uint32_t sbase = (sraw + 1023u) & ~1023u;
uint8_t* smem_al = smem_raw + (sbase - sraw);
const int tid = threadIdx.x;
const int warp = tid >> 5, lane = tid & 31;
const int g = lane >> 2, c = lane & 3;
const int gr = blockIdx.x;
const uint32_t bar_full = sbase + C::OFF_BAR;
const uint32_t bar_empty = bar_full + C::NSTAGE * 8;
const uint8_t* wsrc = C::ILV ? (w + (size_t)gr * C::WSTG) : (w + (size_t)gr * C::NIT * C::WSTG);
constexpr size_t wst = C::ILV ? (size_t)C::G * C::WSTG : (size_t)C::WSTG;

float* corr = reinterpret_cast<float*>(smem_al + C::OFF_CORR);
float* corr2 = corr + (C::EPI ? C::TOKP : C::R) * C::CSTR;
const float dummy = scale * __uint_as_float((hk & 0xffu) << 24);
if constexpr (!C::PI) {
if (tid == 32 * C::PWARP) {
if constexpr (C::EI == 2) {
// lean start: first barrier + fence, first W copy and x boxes go out immediately; the other barrier inits come after
constexpr int NPRE = (C::NIT < C::NSTAGE ? C::NIT : C::NSTAGE);
mbar_init(bar_full, 1);
fence_mbar_init();
{
const uint32_t fb = bar_full;
mbar_expect_tx(fb, C::WSTG + (uint32_t)(C::KBS * 128) * (uint32_t)m);
bulk_g2s(sbase, wsrc, C::WSTG, fb);
prefetch_tmap(&tmx);
#pragma unroll
for (int kb = 0; kb < C::KBS; ++kb)
tma_load_2d(sbase + C::OFF_X + kb * (C::TOKP * 128), &tmx, fb, kb * 64, 0);
}
#pragma unroll
for (int s_ = 1; s_ < C::NSTAGE; ++s_) mbar_init(bar_full + 8 * s_, 1);
fence_mbar_init();
for (int it = 1; it < NPRE; ++it) {
const uint32_t fb = bar_full + 8 * it;
mbar_expect_tx(fb, C::WSTG + (uint32_t)(C::KBS * 128) * (uint32_t)m);
bulk_g2s(sbase + it * C::WSTS, wsrc + (size_t)it * wst, C::WSTG, fb);
#pragma unroll
for (int kb = 0; kb < C::KBS; ++kb)
tma_load_2d(sbase + C::OFF_X + it * C::XST + kb * (C::TOKP * 128), &tmx, fb,
it * (C::KBS * 64) + kb * 64, 0);
}
#pragma unroll
for (int s_ = 0; s_ < C::NSTAGE; ++s_) mbar_init(bar_empty + 8 * s_, C::NCW + 1);
fence_mbar_init();
} else {
#pragma unroll
for (int s_ = 0; s_ < C::NSTAGE; ++s_) {
mbar_init(bar_full + 8 * s_, 1);
mbar_init(bar_empty + 8 * s_, C::NCW + 1);
}
fence_mbar_init();
for (int it = 0; it < (C::NIT < C::NSTAGE ? C::NIT : C::NSTAGE); ++it) {
const uint32_t fb = bar_full + 8 * it;
mbar_expect_tx(fb, C::WSTG + (uint32_t)(C::KBS * 128) * (uint32_t)m);
bulk_g2s(sbase + it * C::WSTS, wsrc + (size_t)it * wst, C::WSTG, fb);
if (it == 0) prefetch_tmap(&tmx);
#pragma unroll
for (int kb = 0; kb < C::KBS; ++kb)
tma_load_2d(sbase + C::OFF_X + it * C::XST + kb * (C::TOKP * 128), &tmx, fb,
it * (C::KBS * 64) + kb * 64, 0);
}
}
}
}
for (int i = tid; i < 2 * (C::EPI ? C::TOKP : C::R) * C::CSTR; i += C::NT) corr[i] = 0.f;

if (C::PI && warp == C::PWARP) {
if (lane == 0) {
prefetch_tmap(&tmx);
#pragma unroll
for (int s = 0; s < C::NSTAGE; ++s) {
mbar_init(bar_full + 8 * s, 1);
mbar_init(bar_empty + 8 * s, C::NCW + 1);
}
fence_mbar_init();
}
if constexpr (C::PI) __syncwarp();
for (int it = 0; it < (C::NIT < C::NSTAGE ? C::NIT : C::NSTAGE); ++it) {
const uint32_t fb = bar_full + 8 * it;
if constexpr (C::PI) {
if (lane == 0) {
mbar_expect_tx(fb, C::WSTG + (uint32_t)(C::KBS * 128) * (uint32_t)m);
bulk_g2s(sbase + it * C::WSTS, wsrc + (size_t)it * wst, C::WSTG, fb);
}
if (lane < C::KBS)
tma_load_2d(sbase + C::OFF_X + it * C::XST + lane * (C::TOKP * 128), &tmx, fb, it * (C::KBS * 64) + lane * 64, 0);
} else {
mbar_expect_tx(fb, C::WSTG + (uint32_t)(C::KBS * 128) * (uint32_t)m);
bulk_g2s(sbase + it * C::WSTS, wsrc + (size_t)it * wst, C::WSTG, fb);
#pragma unroll
for (int kb = 0; kb < C::KBS; ++kb)
tma_load_2d(sbase + C::OFF_X + it * C::XST + kb * (C::TOKP * 128), &tmx, fb,
it * (C::KBS * 64) + kb * 64, 0);
}
}
}
__syncthreads();

float acc[C::M16][C::NTL][2][4];
#pragma unroll
for (int q = 0; q < C::M16; ++q)
#pragma unroll
for (int t = 0; t < C::NTL; ++t)
#pragma unroll
for (int st = 0; st < 2; ++st)
#pragma unroll
for (int i = 0; i < 4; ++i) acc[q][t][st][i] = 0.f;

if (warp == C::PWARP + 1) {

int slot = 0;
uint32_t ph = 0;
for (int it = 0; it < ((C::ABL & 2048) ? 0 : C::NIT); ++it) {
mbar_wait(bar_full + 8 * slot, ph);
if constexpr (!(C::ABL & (32 | 64))) {
const uint8_t* hp = smem_al + slot * C::WSTS + C::PAY;
const int cnt = *reinterpret_cast<const int*>(hp);
if (lane < m) {
const int r = lane & 7;
const uint8_t* xs = smem_al + C::OFF_X + slot * C::XST + (lane >> 3) * 1024 + r * 128;
for (int e = 0; e < cnt; ++e) {
const uint2 ev = *reinterpret_cast<const uint2*>(hp + 8 + e * 8);
const int kk = (int)(ev.x & 0xFFFFu);
const int kbx = kk >> 6, kc = kk & 63;
const uint16_t xb = *reinterpret_cast<const uint16_t*>(
xs + kbx * (C::TOKP * 128) + (((kc >> 3) ^ r) << 4) + ((kc & 7) << 1));
const float xv = __uint_as_float(((uint32_t)xb) << 16);
const int row = (int)(ev.x >> 16);
const int ci = C::EPI ? (lane * C::CSTR + row) : (row * C::CSTR + lane);
corr[ci] = fmaf(__uint_as_float(ev.y), xv, corr[ci]);
corr2[ci] += xv;
}
}
}
__syncwarp();
if (lane == 0 && (it + C::NSTAGE < C::NIT)) mbar_arrive(bar_empty + 8 * slot);
if (++slot == C::NSTAGE) { slot = 0; ph ^= 1; }
}
if constexpr (C::EPI) { bar_arrive_named(2, (C::NCW + 1) * 32); }
} else if (warp == C::PWARP && C::PI) {
int slot = 0;
uint32_t ph = 1;
for (int it = C::NSTAGE; it < ((C::ABL & 2048) ? C::NSTAGE : C::NIT); ++it) {
mbar_wait(bar_empty + 8 * slot, ph ^ 1);
const uint32_t fb = bar_full + 8 * slot;
if (lane == 0) {
mbar_expect_tx(fb, C::WSTG + (uint32_t)(C::KBS * 128) * (uint32_t)m);
bulk_g2s(sbase + slot * C::WSTS, wsrc + (size_t)it * wst, C::WSTG, fb);
}
if (lane < C::KBS)
tma_load_2d(sbase + C::OFF_X + slot * C::XST + lane * (C::TOKP * 128), &tmx, fb, it * (C::KBS * 64) + lane * 64, 0);
if (++slot == C::NSTAGE) { slot = 0; ph ^= 1; }
}
} else if (warp == C::PWARP) {
if (lane == 0) {
int slot = 0;
uint32_t ph = 1;
for (int it = C::NSTAGE; it < ((C::ABL & 2048) ? C::NSTAGE : C::NIT); ++it) {
mbar_wait(bar_empty + 8 * slot, ph ^ 1);
const uint32_t fb = bar_full + 8 * slot;
mbar_expect_tx(fb, C::WSTG + (uint32_t)(C::KBS * 128) * (uint32_t)m);
bulk_g2s(sbase + slot * C::WSTS, wsrc + (size_t)it * wst, C::WSTG, fb);
#pragma unroll
for (int kb = 0; kb < C::KBS; ++kb)
tma_load_2d(sbase + C::OFF_X + slot * C::XST + kb * (C::TOKP * 128), &tmx, fb,
it * (C::KBS * 64) + kb * 64, 0);
if (++slot == C::NSTAGE) { slot = 0; ph ^= 1; }
}
}
__syncwarp();
} else {
int slot = 0;
uint32_t ph = 0;
for (int it = 0; it < C::NIT; ++it) {
if (!(C::ABL & 2048) || it < C::NSTAGE) mbar_wait(bar_full + 8 * slot, ph);
if constexpr (!(C::ABL & 32)) {
const uint32_t sa = sbase + slot * C::WSTS;
const uint32_t xb = sbase + C::OFF_X + slot * C::XST;
if constexpr (C::PSPLIT) {

const int kb = warp % C::KBS, p = warp / C::KBS;
const uint32_t pb = sa + kb * C::KBLK;
uint32_t S01[C::NTL][2], NW[C::NTL];
#pragma unroll
for (int t = 0; t < C::NTL; ++t) {
lds64(pb + (p * C::NTL + t) * 256 + lane * 8, S01[t]);
NW[t] = lds32(pb + 2 * C::NTL * 256 + (p * C::NTL + t) * 128 + lane * 4);
}
uint32_t af[C::M16][2][4];
#pragma unroll
for (int q = 0; q < C::M16; ++q) {
const uint32_t xa = xb + kb * (C::TOKP * 128) + (16 * q + g) * 128 + (((2 * c + p) ^ g) << 4);
lds128(xa, af[q][0]);
if (C::TOKP >= 16) lds128(xa + 8 * 128, af[q][1]);
else { af[q][1][0] = af[q][1][1] = af[q][1][2] = af[q][1][3] = 0u; }
}
#pragma unroll
for (int t = 0; t < C::NTL; ++t) {
uint32_t dq[4];
dec_lh(S01[t][0], S01[t][1], NW[t], hk, dq);
const uint32_t bA0 = dq[0], bA1 = dq[2], bB0 = dq[1], bB1 = dq[3];
#pragma unroll
for (int q = 0; q < C::M16; ++q) {
mma_bf16(acc[q][t][0], af[q][0][0], af[q][1][0], af[q][0][1], af[q][1][1], bA0, bA1);
mma_bf16(acc[q][t][1], af[q][0][2], af[q][1][2], af[q][0][3], af[q][1][3], bB0, bB1);
}
}
} else if constexpr (C::LM) {
const uint32_t lrow = (C::TOKP >= 16) ? ((lane & 7) + (((lane >> 3) & 1) << 3)) : (lane & 7);
const uint32_t lhi = (uint32_t)(lane >> 4);
const uint32_t lsw = (uint32_t)(lane & 7);
#pragma unroll
for (int j = 0; j < C::KG; ++j) {
const int kb = warp + C::NCW * j;
const uint32_t pb = sa + kb * C::KBLK;
uint32_t S01[2 * C::NTL][2], NW[2 * C::NTL];
#pragma unroll
for (int gi = 0; gi < 2 * C::NTL; ++gi) {
lds64(pb + gi * 256 + lane * 8, S01[gi]);
NW[gi] = lds32(pb + 2 * C::NTL * 256 + gi * 128 + lane * 4);
}
const uint32_t xrow = xb + kb * (C::TOKP * 128) + lrow * 128;
#pragma unroll
for (int p = 0; p < 2; ++p) {
uint32_t ax[C::M16][2][4];
#pragma unroll
for (int q = 0; q < C::M16; ++q)
#pragma unroll
for (int st = 0; st < 2; ++st)
ldsm4(xrow + q * 2048 + (((uint32_t)(4 * p + 2 * st) | lhi) ^ lsw) * 16, ax[q][st]);
#pragma unroll
for (int t = 0; t < C::NTL; ++t) {
const int gi = p * C::NTL + t;
uint32_t dq[4];
dec_lh(S01[gi][0], S01[gi][1], NW[gi], hk, dq);
const uint32_t bA0 = dq[0], bA1 = dq[2], bB0 = dq[1], bB1 = dq[3];
#pragma unroll
for (int q = 0; q < C::M16; ++q) {
mma_bf16(acc[q][t][0], ax[q][0][0], ax[q][0][1], ax[q][0][2], ax[q][0][3], bA0, bA1);
mma_bf16(acc[q][t][1], ax[q][1][0], ax[q][1][1], ax[q][1][2], ax[q][1][3], bB0, bB1);
}
}
}
}
} else {
#pragma unroll
for (int j = 0; j < C::KG; ++j) {
const int kb = warp + C::NCW * j;
const uint32_t pb = sa + kb * C::KBLK;
uint32_t S01[2 * C::NTL][2], NW[2 * C::NTL];
#pragma unroll
for (int gi = 0; gi < 2 * C::NTL; ++gi) {
if constexpr (C::ABL & 2) {
S01[gi][0] = 0x01010101u * (uint32_t)(lane + gi); S01[gi][1] = S01[gi][0] + 5u; NW[gi] = S01[gi][0] ^ 0x1234u;
} else {
lds64(pb + gi * 256 + lane * 8, S01[gi]);
NW[gi] = lds32(pb + 2 * C::NTL * 256 + gi * 128 + lane * 4);
}
}
uint32_t afx[2][C::M16][2][4];
if constexpr (C::XF) {
#pragma unroll
for (int p = 0; p < 2; ++p)
#pragma unroll
for (int q = 0; q < C::M16; ++q) {
const uint32_t xa = xb + kb * (C::TOKP * 128) + (16 * q + g) * 128 + (((2 * c + p) ^ g) << 4);
lds128(xa, afx[p][q][0]);
if (C::TOKP >= 16) lds128(xa + 8 * 128, afx[p][q][1]);
else { afx[p][q][1][0] = afx[p][q][1][1] = afx[p][q][1][2] = afx[p][q][1][3] = 0u; }
}
}
#pragma unroll
for (int p = 0; p < 2; ++p) {
uint32_t af[C::M16][2][4];
#pragma unroll
for (int q = 0; q < C::M16; ++q) {
if constexpr (C::XF) {
#pragma unroll
for (int i = 0; i < 4; ++i) { af[q][0][i] = afx[p][q][0][i]; af[q][1][i] = afx[p][q][1][i]; }
} else if constexpr (C::ABL & 1) {
#pragma unroll
for (int i = 0; i < 4; ++i) { af[q][0][i] = 0x3c003c00u + (uint32_t)(lane + i + q + p); af[q][1][i] = af[q][0][i] + 3u; }
} else {
const uint32_t xa = xb + kb * (C::TOKP * 128) + (16 * q + g) * 128 + (((2 * c + p) ^ g) << 4);
lds128(xa, af[q][0]);
if (C::TOKP >= 16) lds128(xa + 8 * 128, af[q][1]);
else { af[q][1][0] = af[q][1][1] = af[q][1][2] = af[q][1][3] = 0u; }
}
}
#pragma unroll
for (int t = 0; t < C::NTL; ++t) {
const int gi = p * C::NTL + t;
uint32_t dq[4];
if constexpr (C::ABL & 4) {
dq[0] = S01[gi][0]; dq[1] = S01[gi][1]; dq[2] = NW[gi]; dq[3] = S01[gi][0] ^ NW[gi];
} else {
dec_lh(S01[gi][0], S01[gi][1], NW[gi], hk, dq);
}
const uint32_t bA0 = dq[0], bA1 = dq[2], bB0 = dq[1], bB1 = dq[3];
if constexpr (!(C::ABL & 8)) {
#pragma unroll
for (int q = 0; q < C::M16; ++q) {
mma_bf16(acc[q][t][0], af[q][0][0], af[q][1][0], af[q][0][1], af[q][1][1], bA0, bA1);
mma_bf16(acc[q][t][1], af[q][0][2], af[q][1][2], af[q][0][3], af[q][1][3], bB0, bB1);
}
} else {
acc[0][t][0][0] += __uint_as_float(bA0 ^ bA1 ^ bB0 ^ bB1 ^ af[0][0][0] ^ af[0][1][3]);
}
}
}
}
}
__syncwarp();
}
if (!(C::ABL & 2048) && lane == 0 && (it + C::NSTAGE < C::NIT)) mbar_arrive(bar_empty + 8 * slot);
if (++slot == C::NSTAGE) { slot = 0; ph ^= 1; }
}

if constexpr (C::EPI) {
if constexpr (C::ABL & 128) return;

bar_sync_named(2, (C::NCW + 1) * 32);
float* part = reinterpret_cast<float*>(smem_al);
#pragma unroll
for (int q = 0; q < C::M16; ++q)
#pragma unroll
for (int t = 0; t < C::NTL; ++t) {
const float v0 = acc[q][t][0][0] + acc[q][t][1][0];
const float v1 = acc[q][t][0][1] + acc[q][t][1][1];
const int tok0 = 16 * q + g, row0 = 8 * t + 2 * c;
*reinterpret_cast<float2*>(part + ((warp * C::TOKP + tok0) * C::PS + row0)) = make_float2(v0, v1);
if (C::TOKP >= 16) {
const float v2 = acc[q][t][0][2] + acc[q][t][1][2];
const float v3 = acc[q][t][0][3] + acc[q][t][1][3];
*reinterpret_cast<float2*>(part + ((warp * C::TOKP + tok0 + 8) * C::PS + row0)) = make_float2(v2, v3);
}
}
bar_sync_named(3, C::NCW * 32);
if constexpr (!(C::ABL & 1024)) {
constexpr int NRQ = C::R / 4;
constexpr int NTC = C::NCW * 32;
for (int task = tid; task < NRQ * m; task += NTC) {
const int rq = task % NRQ;
const int tok = task / NRQ;
float4 s4 = *reinterpret_cast<const float4*>(part + (0 * C::TOKP + tok) * C::PS + 4 * rq);
#pragma unroll
for (int wi = 1; wi < C::NCW; ++wi) {
const float4 p4 = *reinterpret_cast<const float4*>(part + (wi * C::TOKP + tok) * C::PS + 4 * rq);
s4.x += p4.x; s4.y += p4.y; s4.z += p4.z; s4.w += p4.w;
}
const float4 k1 = *reinterpret_cast<const float4*>(corr + tok * C::CSTR + 4 * rq);
const float4 k2 = *reinterpret_cast<const float4*>(corr2 + tok * C::CSTR + 4 * rq);
const __nv_bfloat162 b01 = __floats2bfloat162_rn(fmaf(s4.x, scale, -dummy * k2.x) + k1.x, fmaf(s4.y, scale, -dummy * k2.y) + k1.y);
const __nv_bfloat162 b23 = __floats2bfloat162_rn(fmaf(s4.z, scale, -dummy * k2.z) + k1.z, fmaf(s4.w, scale, -dummy * k2.w) + k1.w);
uint2 pk;
pk.x = *reinterpret_cast<const uint32_t*>(&b01);
pk.y = *reinterpret_cast<const uint32_t*>(&b23);
*reinterpret_cast<uint2*>(out + (size_t)tok * C::N + (size_t)gr * C::R + 4 * rq) = pk;
}
}
}
}
if constexpr (!C::EPI) {
__syncwarp();
__syncthreads();
if constexpr (C::ABL & 128) return;

float* part = reinterpret_cast<float*>(smem_al);
if (warp < C::NCW) {
#pragma unroll
for (int q = 0; q < C::M16; ++q)
#pragma unroll
for (int t = 0; t < C::NTL; ++t) {
const float v0 = acc[q][t][0][0] + acc[q][t][1][0];
const float v1 = acc[q][t][0][1] + acc[q][t][1][1];
const int tok0 = 16 * q + g, row0 = 8 * t + 2 * c;
*reinterpret_cast<float2*>(part + ((warp * C::TOKP + tok0) * C::PR + row0)) = make_float2(v0, v1);
if (C::TOKP >= 16) {
const float v2 = acc[q][t][0][2] + acc[q][t][1][2];
const float v3 = acc[q][t][0][3] + acc[q][t][1][3];
*reinterpret_cast<float2*>(part + ((warp * C::TOKP + tok0 + 8) * C::PR + row0)) = make_float2(v2, v3);
}
}
}
__syncthreads();
for (int idx = tid; idx < C::R * m; idx += C::NT) {
const int tok = idx / C::R;
const int row = idx - tok * C::R;
float sum = 0.f;
#pragma unroll
for (int wi = 0; wi < C::NCW; ++wi) sum += part[(wi * C::TOKP + tok) * C::PR + row];
out[(size_t)tok * C::N + (size_t)gr * C::R + row] = __float2bfloat16_rn(fmaf(sum, scale, -dummy * corr2[row * C::CSTR + tok]) + corr[row * C::CSTR + tok]);
}
}
}

template <class C>
void launch_rs(const at::Tensor& x, const at::Tensor& w, at::Tensor& out, int m, float* scratch,
unsigned* counters, unsigned long long* dbg, float scale) {
TORCH_CHECK(m >= 1 && m <= C::TOKP, "m out of range for this variant");
TORCH_CHECK(x.size(0) == m && x.size(1) == C::K, "bad x shape");
TORCH_CHECK(((uintptr_t)x.data_ptr() & 15) == 0 && ((uintptr_t)w.data_ptr() & 15) == 0, "alignment");
CUtensorMap tmx;
make_map(&tmx, x.data_ptr(), (uint64_t)m, (uint64_t)C::K, (uint32_t)m);
cudaLaunchConfig_t lc = {};
lc.gridDim = dim3(C::NCTA, 1, 1);
lc.blockDim = dim3(C::NT, 1, 1);
lc.dynamicSmemBytes = C::SMEM;
lc.stream = c10::cuda::getCurrentCUDAStream().stream();
lc.numAttrs = 0;
const uint8_t* wp = (const uint8_t*)w.data_ptr();
__nv_bfloat16* op = (__nv_bfloat16*)out.data_ptr();
unsigned hk = 0x20202020u;
lh_params(scale, hk);
void* args[] = {&tmx, &wp, &op, (void*)&m, &scale, &hk, &dbg};
auto e = cudaLaunchKernelExC(&lc, (const void*)rs_kernel<C>, args);
TORCH_CHECK(e == cudaSuccess, "cudaLaunchKernelExC failed: ", cudaGetErrorString(e));
}

template <class C>
void init_attr_rs() {
auto e = cudaFuncSetAttribute(rs_kernel<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute failed");
}

template <class C>
void reg_rs(const std::string& name) {
table().push_back(Variant{name + "_mt" + std::to_string(C::TOKP / 8), C::N, C::K, C::G, C::NTL, 1, C::KBS * 2,
C::NIT, 0, C::TOKP / 8, C::SMEM, C::NCTA, 0, &launch_rs<C>, &init_attr_rs<C>, 3, 8 | (C::ILV << 8) | (C::LM << 9)});
}

template <int TOKP_, int N_, int K_, int KBS_, int NSTAGE_, int ILV_ = 1, int ABL_ = 0, int TL_ = 0>
struct RWCfg {
static constexpr int TOKP = TOKP_, N = N_, K = K_, KBS = KBS_, NSTAGE = NSTAGE_, ILV = ILV_, ABL = ABL_, TL = TL_;
static constexpr int S = 1, MODE = 0, MB = 1, RT = 4, NWG = 1;
static constexpr int R = 64;
static constexpr int G = N / R;
static constexpr int NIT = K / (KBS * 64);
static constexpr int NCW = 4;
static constexpr int PWARP = 4, EWARP = 5;
static constexpr int NT = 192;
static constexpr int PAY = KBS * RT * 1536;
static constexpr int WSTG = PAY + 128;
static constexpr int WSTS = ((WSTG + 1023) / 1024) * 1024;
static constexpr int XST = KBS * TOKP * 128;
static constexpr int ACC = TOKP / 2;
static constexpr int STR = TOKP + 8;
static constexpr int CORR = R * STR * 4;
static constexpr int OTB = 4 * TOKP * 16 * 2;
static constexpr int OFF_X = NSTAGE * WSTS;
static constexpr int OFF_CORR = OFF_X + NSTAGE * XST;
static constexpr int OFF_OT = OFF_CORR + CORR;
static constexpr int OFF_BAR = OFF_OT + OTB;
static constexpr int SMEM = OFF_BAR + 2 * NSTAGE * 8 + 1024;
static constexpr int NCTA = G;
static constexpr long SCRATCH = 0;
static_assert(N % R == 0, "N");
static_assert(K % (KBS * 64) == 0, "K");
static_assert(KBS % 2 == 0, "kbs even (register double buffer)");
static_assert(SMEM <= 232448, "smem");
static_assert(NCTA <= 132, "one wave");
static_assert(TOKP == 8 || TOKP == 16 || TOKP == 24 || TOKP == 32, "tokp");
};

template <int NN> struct WGR;
//WGMMARS//

__device__ __forceinline__ void rw_decode(const uint32_t (&P0)[4], const uint32_t (&P1)[4], const uint32_t (&EE)[4], uint32_t hk, uint32_t (&A)[16]) {
uint32_t og[4], oh[4];
dec_lh(P0[0], P0[1], EE[0], hk, og);
dec_lh(P0[2], P0[3], EE[1], hk, oh);
A[0] = og[0]; A[1] = oh[0]; A[2] = og[2]; A[3] = oh[2];
A[4] = og[1]; A[5] = oh[1]; A[6] = og[3]; A[7] = oh[3];
dec_lh(P1[0], P1[1], EE[2], hk, og);
dec_lh(P1[2], P1[3], EE[3], hk, oh);
A[8] = og[0]; A[9] = oh[0]; A[10] = og[2]; A[11] = oh[2];
A[12] = og[1]; A[13] = oh[1]; A[14] = og[3]; A[15] = oh[3];
}

template <class C>
__global__ void __launch_bounds__(C::NT, 1)
rw_kernel(const __grid_constant__ CUtensorMap tmx, const uint8_t* __restrict__ w, __nv_bfloat16* __restrict__ out,
int m, float scale, unsigned long long* __restrict__ dbg, unsigned hk) {
extern __shared__ __align__(1024) uint8_t smem_raw[];
const uint32_t sraw = smem_u32(smem_raw);
const uint32_t sbase = (sraw + 1023u) & ~1023u;
uint8_t* smem_al = smem_raw + (sbase - sraw);
const int tid = threadIdx.x;
const int warp = tid >> 5, lane = tid & 31;
const int g = lane >> 2, c = lane & 3;
const int gr = blockIdx.x;
const uint32_t bar_full = sbase + C::OFF_BAR;
const uint32_t bar_empty = bar_full + C::NSTAGE * 8;

const uint8_t* wsrc = C::ILV ? (w + (size_t)gr * C::WSTG) : (w + (size_t)gr * ((size_t)C::NIT * C::WSTG));
constexpr size_t wst = C::ILV ? (size_t)C::NCTA * C::WSTG : (size_t)C::WSTG;

float* corr = reinterpret_cast<float*>(smem_al + C::OFF_CORR);
const float dummy = scale * 1.0842021724855044e-19f;
for (int i = tid; i < C::R * C::STR; i += C::NT) corr[i] = 0.f;

if (tid == 32 * C::PWARP) {
prefetch_tmap(&tmx);
#pragma unroll
for (int s = 0; s < C::NSTAGE; ++s) {
mbar_init(bar_full + 8 * s, 1);
mbar_init(bar_empty + 8 * s, C::NCW + 1);
}
fence_mbar_init();
for (int it = 0; it < (C::NIT < C::NSTAGE ? C::NIT : C::NSTAGE); ++it) {
const uint32_t fb = bar_full + 8 * it;
mbar_expect_tx(fb, C::WSTG + (uint32_t)(C::KBS * 128) * (uint32_t)m);
bulk_g2s(sbase + it * C::WSTS, wsrc + (size_t)it * wst, C::WSTG, fb);
#pragma unroll
for (int kb = 0; kb < C::KBS; ++kb)
tma_load_2d(sbase + C::OFF_X + it * C::XST + kb * (C::TOKP * 128), &tmx, fb,
it * (C::KBS * 64) + kb * 64, 0);
}
}
__syncthreads();

if (warp == C::EWARP) {

int slot = 0;
uint32_t ph = 0;
for (int it = 0; it < C::NIT; ++it) {
mbar_wait(bar_full + 8 * slot, ph);
if constexpr (!(C::ABL & 64)) {
const uint8_t* hp = smem_al + slot * C::WSTS + C::PAY;
const int cnt = *reinterpret_cast<const int*>(hp);
if (lane < m) {
const int r = lane & 7;
const uint8_t* xs = smem_al + C::OFF_X + slot * C::XST + (lane >> 3) * 1024 + r * 128;
for (int e = 0; e < cnt; ++e) {
const uint2 ev = *reinterpret_cast<const uint2*>(hp + 8 + e * 8);
const int kk = (int)(ev.x & 0xFFFFu);
const int kbx = kk >> 6, kc = kk & 63;
const uint16_t xb = *reinterpret_cast<const uint16_t*>(
xs + kbx * (C::TOKP * 128) + (((kc >> 3) ^ r) << 4) + ((kc & 7) << 1));
const float xv = __uint_as_float(((uint32_t)xb) << 16);
const int ci = (int)(ev.x >> 16) * C::STR + lane;
corr[ci] = fmaf(__uint_as_float(ev.y) - dummy, xv, corr[ci]);
}
}
}
__syncwarp();
if (lane == 0 && (it + C::NSTAGE < C::NIT)) mbar_arrive(bar_empty + 8 * slot);
if (++slot == C::NSTAGE) { slot = 0; ph ^= 1; }
}
bar_arrive_named(1, (C::NCW + 1) * 32);
} else if (warp == C::PWARP) {
if (lane == 0) {
int slot = 0;
uint32_t ph = 1;
for (int it = C::NSTAGE; it < C::NIT; ++it) {
mbar_wait(bar_empty + 8 * slot, ph ^ 1);
const uint32_t fb = bar_full + 8 * slot;
mbar_expect_tx(fb, C::WSTG + (uint32_t)(C::KBS * 128) * (uint32_t)m);
bulk_g2s(sbase + slot * C::WSTS, wsrc + (size_t)it * wst, C::WSTG, fb);
#pragma unroll
for (int kb = 0; kb < C::KBS; ++kb)
tma_load_2d(sbase + C::OFF_X + slot * C::XST + kb * (C::TOKP * 128), &tmx, fb,
it * (C::KBS * 64) + kb * 64, 0);
if (++slot == C::NSTAGE) { slot = 0; ph ^= 1; }
}
}
__syncwarp();
} else {

float acc[C::ACC];
#pragma unroll
for (int i = 0; i < C::ACC; ++i) acc[i] = 0.f;
int slot = 0;
uint32_t ph = 0;
for (int it = 0; it < C::NIT; ++it) {
mbar_wait(bar_full + 8 * slot, ph);
const uint32_t sa = sbase + slot * C::WSTS;
const uint32_t xbs = sbase + C::OFF_X + slot * C::XST;
if constexpr (C::ABL & 32) {
if (lane == 0) mbar_arrive(bar_empty + 8 * slot);
if (++slot == C::NSTAGE) { slot = 0; ph ^= 1; }
continue;
}
uint32_t P0[4], P1[4], EE[4];
uint32_t A[2][16];
{
const uint32_t pb = sa + warp * 1536;
lds128(pb + lane * 16, P0);
lds128(pb + 512 + lane * 16, P1);
lds128(pb + 1024 + lane * 16, EE);
}
#pragma unroll
for (int kb = 0; kb < C::KBS; ++kb) {
const int cur = kb & 1;
rw_decode(P0, P1, EE, hk, A[cur]);
if (kb + 1 < C::KBS) {
const uint32_t pb = sa + ((kb + 1) * C::RT + warp) * 1536;
lds128(pb + lane * 16, P0);
lds128(pb + 512 + lane * 16, P1);
lds128(pb + 1024 + lane * 16, EE);
}
#pragma unroll
for (int i = 0; i < C::ACC; ++i) asm volatile("" : "+f"(acc[i]) :: "memory");
#pragma unroll
for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(A[cur][i]) :: "memory");
wgmma_fence();
const uint32_t xk = xbs + kb * (C::TOKP * 128);
#pragma unroll
for (int s4 = 0; s4 < 4; ++s4)
WGR<C::TOKP>::go(acc, A[cur][4 * s4], A[cur][4 * s4 + 1], A[cur][4 * s4 + 2], A[cur][4 * s4 + 3], make_desc(xk + s4 * 32));
wgmma_commit();
wgmma_wait<1>();
if (kb >= 1) {
#pragma unroll
for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(A[cur ^ 1][i]) :: "memory");
}
}
wgmma_wait<0>();
#pragma unroll
for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(A[(C::KBS - 1) & 1][i]) :: "memory");
#pragma unroll
for (int i = 0; i < C::ACC; ++i) asm volatile("" : "+f"(acc[i]) :: "memory");
if (lane == 0) mbar_arrive(bar_empty + 8 * slot);
if (++slot == C::NSTAGE) { slot = 0; ph ^= 1; }
}
if constexpr (C::ABL & 128) return;
bar_sync_named(1, (C::NCW + 1) * 32);
if constexpr (!(C::ABL & 1024)) {
__nv_bfloat16* ot = reinterpret_cast<__nv_bfloat16*>(smem_al + C::OFF_OT) + warp * (C::TOKP * 16);
#pragma unroll
for (int nt = 0; nt < C::TOKP / 8; ++nt)
#pragma unroll
for (int hh = 0; hh < 2; ++hh)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int rl = g + hh * 8;
const int tok = nt * 8 + 2 * c + e;
ot[tok * 16 + rl] = __float2bfloat16_rn(fmaf(acc[nt * 4 + hh * 2 + e], scale, corr[(warp * 16 + rl) * C::STR + tok]));
}
__syncwarp();
#pragma unroll
for (int i = 0; i < (C::TOKP * 2 + 31) / 32; ++i) {
const int task = lane + 32 * i;
const int tok = task >> 1, hf = task & 1;
if (task < C::TOKP * 2 && tok < m) {
const uint4 v = *reinterpret_cast<const uint4*>(ot + tok * 16 + hf * 8);
*reinterpret_cast<uint4*>(out + (size_t)tok * C::N + (size_t)gr * C::R + warp * 16 + hf * 8) = v;
}
}
}
}
}

template <class C>
void launch_rw(const at::Tensor& x, const at::Tensor& w, at::Tensor& out, int m, float* scratch,
unsigned* counters, unsigned long long* dbg, float scale) {
TORCH_CHECK(m >= 1 && m <= C::TOKP, "m out of range for this variant");
TORCH_CHECK(x.size(0) == m && x.size(1) == C::K, "bad x shape");
TORCH_CHECK(((uintptr_t)x.data_ptr() & 15) == 0 && ((uintptr_t)w.data_ptr() & 15) == 0, "alignment");
CUtensorMap tmx;
make_map(&tmx, x.data_ptr(), (uint64_t)m, (uint64_t)C::K, (uint32_t)m);
cudaLaunchConfig_t lc = {};
lc.gridDim = dim3(C::NCTA, 1, 1);
lc.blockDim = dim3(C::NT, 1, 1);
lc.dynamicSmemBytes = C::SMEM;
lc.stream = c10::cuda::getCurrentCUDAStream().stream();
lc.numAttrs = 0;
const uint8_t* wp = (const uint8_t*)w.data_ptr();
__nv_bfloat16* op = (__nv_bfloat16*)out.data_ptr();
unsigned hk = 0x20202020u;
void* args[] = {&tmx, &wp, &op, (void*)&m, &scale, &dbg, &hk};
auto e = cudaLaunchKernelExC(&lc, (const void*)rw_kernel<C>, args);
TORCH_CHECK(e == cudaSuccess, "cudaLaunchKernelExC failed: ", cudaGetErrorString(e));
}

template <class C>
void init_attr_rw() {
auto e = cudaFuncSetAttribute(rw_kernel<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute failed");
}

template <class C>
void reg_rw(const std::string& name) {
table().push_back(Variant{name + "_mt" + std::to_string(C::TOKP / 8), C::N, C::K, C::G, C::RT, 1, C::KBS * 2,
C::NIT, 0, C::TOKP / 8, C::SMEM, C::NCTA, C::SCRATCH,
&launch_rw<C>, &init_attr_rw<C>, 2, C::ILV | (2 << 2)});
}

template <int MT, int D = 0, int I = 0> using Q1  = Cfg<MT, 2304, 8192, 9, 9, 1, 8, 2, 6, 2, D, I>;
template <int MT, int D = 0, int I = 0> using O3  = Cfg<MT, 8192, 1024, 4, 2, 1, 1, 4, 8, 0, D, I>;
template <int MT, int D = 0, int I = 0> using V1  = Cfg<MT, 1024, 4096, 1, 1, 8, 2, 8, 8, 1, D, I>;

template <int T, int D = 0, int I = 0> using PW1 = WCfg<T, 4096, 8192, 1, 2, 2, 6, 1, D, I>;
template <int T, int D = 0, int I = 0> using PW4 = WCfg<T, 4096, 8192, 1, 2, 4, 4, 1, D, I>;
template <int T, int D = 0, int I = 0> using PW5 = WCfg<T, 4096, 8192, 1, 1, 2, 6, 0, D, I>;
template <int T, int D = 0, int I = 0> using UW1 = WCfg<T, 8192, 4096, 1, 1, 2, 6, 0, D, I>;
template <int T, int D = 0, int I = 0> using UW1b = WCfg<T, 8192, 4096, 1, 1, 1, 10, 0, D, I>;
template <int T, int D = 0, int I = 0> using OW1 = WCfg<T, 8192, 1024, 1, 1, 2, (T == 8 ? 6 : 5), 0, D, I>;
template <int T, int D = 0, int I = 0> using QW3 = WCfg<T, 2304, 8192, 1, 4, 1, 6, 2, D, I>;
template <int T, int D = 0, int I = 0> using QW4 = WCfg<T, 2304, 8192, 1, 2, 2, (T == 32 ? 8 : 6), 1, D, I>;
template <int T, int D = 0, int I = 0> using QW5 = WCfg<T, 2304, 8192, 2, 4, 1, 6, 1, D, I>;

template <int T, int D = 0> using CP1a = CCfg<T, 4096, 8192, 2, 2, 8, 1, D>;
template <int T, int D = 0> using CP1b = CCfg<T, 4096, 8192, 2, 4, 5, 1, D>;
template <int T, int D = 0> using CU1a = CCfg<T, 8192, 4096, 1, 2, 8, 0, D>;
template <int T, int D = 0> using CU1b = CCfg<T, 8192, 4096, 1, 4, 5, 0, D>;
template <int T, int D = 0> using CQ4a = CCfg<T, 2304, 8192, 2, 2, 8, 1, D>;
template <int T, int D = 0> using CQ4b = CCfg<T, 2304, 8192, 2, 4, 5, 1, D>;
template <int T, int D = 0> using CO1a = CCfg<T, 8192, 1024, 1, 2, 8, 0, D>;
template <int T, int D = 0> using CO1b = CCfg<T, 8192, 1024, 1, 4, 4, 0, D>;
#define REGC(NAME, T) reg_wc<T<8>>(NAME); reg_wc<T<16>>(NAME); reg_wc<T<32>>(NAME);
#define REG3(NAME, T) reg<T<1>>(NAME); reg<T<2>>(NAME); reg<T<4>>(NAME);
#define REG3I(NAME, T) reg<T<1, 0, 1>>(NAME); reg<T<2, 0, 1>>(NAME); reg<T<4, 0, 1>>(NAME);
#define REGW(NAME, T) reg_wg<T<8>>(NAME); reg_wg<T<16>>(NAME); reg_wg<T<32>>(NAME);
#define REGWI(NAME, T) reg_wg<T<8, 0, 1>>(NAME); reg_wg<T<16, 0, 1>>(NAME); reg_wg<T<32, 0, 1>>(NAME);

template <int T, int N, int K, int RT, int S, int KBS, int NS, int MODE, int NW = 2, int IL = 0>
using CX = CCfg<T, N, K, S, KBS, NS, MODE, 0, 0, 0, 0, 0, 0, NW, RT, IL>;
void build() {
static bool built = false;
if (built) return;
built = true;
REGW("qw4", QW4) REGW("ow1", OW1) REGW("pw1", PW1)
reg_wg<UW1<16>>("uw1"); reg_wg<UW1<32>>("uw1");
reg<V1<1>>("v1");
reg_wc<CX<8, 4096, 8192, 2, 1, 8, 3, 0, 4, 1>>("p3");
reg_wc<CX<16, 4096, 8192, 2, 1, 8, 3, 0, 4, 1>>("p3");
reg_wc<CX<32, 4096, 8192, 2, 1, 8, 3, 0, 4, 1>>("p3");
reg_wc<CX<24, 4096, 8192, 2, 1, 8, 3, 0, 4, 1>>("p3");
reg_ws<SCfg<8, 2304, 8192, 3, 8, 5, 8, 8>>("sq8"); reg_ws<SCfg<16, 2304, 8192, 3, 8, 5, 8, 8>>("sq8");
reg_ws<SCfg<32, 2304, 8192, 3, 8, 4, 8, 8>>("sq8");
reg_wc<CX<16, 8192, 4096, 4, 1, 4, 3, 0, 2, 1>>("cu1b"); reg_wc<CX<32, 8192, 4096, 4, 1, 4, 4, 0, 2, 1>>("cu1b");
reg_wc<CX<24, 8192, 4096, 4, 1, 4, 4, 0, 2, 1>>("cu1b");

reg_rc<RCfg<8, 4096, 8192, 8, 3, 4, 2, 2, 1, 0, 0, 1, 1, 0, 1>>("rp"); reg_rc<RCfg<16, 4096, 8192, 8, 3, 4, 2, 2, 1, 0, 0, 1, 1, 0, 1>>("rp"); reg_rc<RCfg<24, 4096, 8192, 8, 3, 2, 2, 1, 1, 0, 0, 1, 1, 0, 1>>("rp");
reg_rc<RCfg<32, 4096, 8192, 8, 3, 4, 2, 2, 1, 0, 0, 1, 1, 0, 1>>("rp");
reg_rc<RCfg<16, 8192, 4096, 4, 3, 1, 4, 1, 1, 16384, 0, 1, 1, 0, 1>>("ru"); reg_rc<RCfg<24, 8192, 4096, 4, 3, 1, 4, 1, 1, 16384, 0, 1, 1, 0, 1>>("ru");
reg_rc<RCfg<32, 8192, 4096, 4, 3, 1, 4, 1, 1, 16384, 0, 1, 1, 0, 1>>("ru");
reg_rc<RCfg<16, 8192, 1024, 4, 3, 1, 4, 1, 1, 16384, 0, 1, 1, 0, 1>>("ro");
reg_rc<RCfg<16, 4096, 8192, 8, 3, 4, 2, 1, 1, 0, 0, 1>>("rp0"); reg_rc<RCfg<24, 4096, 8192, 8, 3, 4, 2, 1, 1, 0, 0, 1>>("rp0");
reg_rc<RCfg<32, 4096, 8192, 8, 3, 4, 2, 1, 1, 0, 0, 1>>("rp0");
reg_rc<RCfg<16, 8192, 4096, 4, 3, 2, 4, 1, 1, 0, 0, 1>>("ru0"); reg_rc<RCfg<24, 8192, 4096, 4, 4, 2, 4, 1, 1, 0, 0, 1>>("ru0");
reg_rc<RCfg<32, 8192, 1024, 4, 3, 2, 4, 2, 1, 16384, 0, 1, 1, 0, 1>>("ro");
reg_rs<RSCfg<8, 2304, 8192, 3, 8, 6, 4, 0, 0, 1, 1, 0, 0, 0, 1, 2>>("rq"); reg_rs<RSCfg<16, 2304, 8192, 3, 8, 6, 4, 0, 0, 1, 1, 0, 0, 0, 1, 2>>("rq");
reg_rs<RSCfg<32, 2304, 8192, 3, 8, 4, 4, 0, 0, 1, 1, 0, 0, 0, 1>>("rq");
#ifdef WSB_DEV

reg_rc<RCfg<16, 4096, 8192, 8, 2, 2, 2, 1, 1, 0, 0, 1, 1, 0, 1>>("rpw2l_n2");
reg_rc<RCfg<16, 8192, 4096, 4, 2, 1, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("ruw1l_n2");
reg_rc<RCfg<16, 8192, 1024, 4, 2, 1, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("rok4w1l_n2");
reg_rc<RCfg<16, 8192, 1024, 2, 4, 1, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("rok2w1l_n4");
reg_rc<RCfg<16, 4096, 8192, 8, 3, 2, 2, 1, 1, 0, 0, 1, 1, 0, 1>>("rpw2l_n3");
reg_rc<RCfg<16, 8192, 4096, 4, 3, 1, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("ruw1l_n3");
reg_rc<RCfg<16, 8192, 1024, 4, 3, 1, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("rok4w1l_n3");
reg_rc<RCfg<16, 8192, 1024, 2, 5, 1, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("rok2w1l_n5");
reg_rc<RCfg<16, 4096, 8192, 8, 4, 2, 2, 1, 1, 0, 0, 1, 1, 0, 1>>("rpw2l_n4");
reg_rc<RCfg<16, 8192, 4096, 4, 4, 1, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("ruw1l_n4");
reg_rc<RCfg<16, 8192, 1024, 4, 4, 1, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("rok4w1l_n4");
reg_rc<RCfg<16, 8192, 1024, 2, 6, 1, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("rok2w1l_n6");
reg_rc<RCfg<16, 4096, 8192, 8, 5, 2, 2, 1, 1, 0, 0, 1, 1, 0, 1>>("rpw2l_n5");
reg_rc<RCfg<16, 8192, 4096, 4, 5, 1, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("ruw1l_n5");
reg_rc<RCfg<16, 8192, 1024, 4, 5, 1, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("rok4w1l_n5");
reg_rc<RCfg<16, 8192, 1024, 2, 7, 1, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("rok2w1l_n7");
reg_rc<RCfg<32, 4096, 8192, 8, 2, 2, 2, 1, 1, 0, 0, 1, 1, 0, 1>>("rpw2l_n2");
reg_rc<RCfg<32, 8192, 4096, 4, 2, 1, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("ruw1l_n2");
reg_rc<RCfg<32, 8192, 1024, 4, 2, 1, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("rok4w1l_n2");
reg_rc<RCfg<32, 8192, 1024, 2, 4, 1, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("rok2w1l_n4");
reg_rc<RCfg<32, 4096, 8192, 8, 3, 2, 2, 1, 1, 0, 0, 1, 1, 0, 1>>("rpw2l_n3");
reg_rc<RCfg<32, 8192, 4096, 4, 3, 1, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("ruw1l_n3");
reg_rc<RCfg<32, 8192, 1024, 4, 3, 1, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("rok4w1l_n3");
reg_rc<RCfg<32, 8192, 1024, 2, 5, 1, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("rok2w1l_n5");
reg_rc<RCfg<32, 8192, 4096, 4, 4, 1, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("ruw1l_n4");
reg_rc<RCfg<32, 8192, 1024, 4, 4, 1, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("rok4w1l_n4");
reg_rc<RCfg<32, 8192, 1024, 2, 6, 1, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("rok2w1l_n6");
reg_rc<RCfg<32, 8192, 1024, 2, 7, 1, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("rok2w1l_n7");

reg_rc<RCfg<16, 4096, 8192, 8, 3, 2, 2, 1, 1, 0, 0, 1>>("rpw2"); reg_rc<RCfg<16, 4096, 8192, 8, 3, 2, 2, 1, 1, 0, 0, 1, 1, 0, 1>>("rpw2l");
reg_rc<RCfg<16, 8192, 4096, 4, 3, 1, 4, 1, 1, 0, 0, 1>>("ruw1"); reg_rc<RCfg<16, 8192, 4096, 4, 3, 1, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("ruw1l");
reg_rc<RCfg<16, 8192, 1024, 2, 5, 1, 4, 1, 1, 0, 0, 1>>("row1"); reg_rc<RCfg<16, 8192, 1024, 2, 5, 1, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("row1l");
reg_rc<RCfg<16, 8192, 1024, 4, 3, 1, 4, 1, 1, 0, 0, 1>>("rok4w1"); reg_rc<RCfg<16, 8192, 1024, 4, 3, 1, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("rok4w1l");
reg_rc<RCfg<32, 4096, 8192, 8, 3, 2, 2, 1, 1, 0, 0, 1>>("rpw2"); reg_rc<RCfg<32, 4096, 8192, 8, 3, 2, 2, 1, 1, 0, 0, 1, 1, 0, 1>>("rpw2l");
reg_rc<RCfg<32, 8192, 4096, 4, 4, 1, 4, 1, 1, 0, 0, 1>>("ruw1"); reg_rc<RCfg<32, 8192, 4096, 4, 4, 1, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("ruw1l");
reg_rc<RCfg<32, 8192, 1024, 2, 5, 1, 4, 1, 1, 0, 0, 1>>("row1"); reg_rc<RCfg<32, 8192, 1024, 2, 5, 1, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("row1l");
reg_rc<RCfg<32, 8192, 1024, 4, 3, 1, 4, 1, 1, 0, 0, 1>>("rok4w1"); reg_rc<RCfg<32, 8192, 1024, 4, 3, 1, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("rok4w1l");

reg_rc<RCfg<16, 8192, 1024, 2, 5, 2, 4, 1, 1, 0, 0, 1>>("roa");
reg_rc<RCfg<16, 8192, 1024, 2, 5, 2, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("roal");
reg_rc<RCfg<32, 8192, 1024, 2, 5, 2, 4, 1, 1, 0, 0, 1>>("roa");
reg_rc<RCfg<32, 8192, 1024, 2, 5, 2, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("roal");
reg_rc<RCfg<16, 8192, 1024, 4, 4, 2, 4, 1, 1, 0, 0, 1>>("rob");
reg_rc<RCfg<16, 8192, 1024, 4, 4, 2, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("robl");
reg_rc<RCfg<32, 8192, 1024, 4, 4, 2, 4, 1, 1, 0, 0, 1>>("rob");
reg_rc<RCfg<32, 8192, 1024, 4, 4, 2, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("robl");
reg_rc<RCfg<16, 8192, 1024, 4, 4, 4, 4, 1, 1, 0, 0, 1>>("roc");
reg_rc<RCfg<16, 8192, 1024, 4, 4, 4, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("rocl");
reg_rc<RCfg<32, 8192, 1024, 4, 4, 4, 4, 1, 1, 0, 0, 1>>("roc");
reg_rc<RCfg<32, 8192, 1024, 4, 4, 4, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("rocl");
reg_rc<RCfg<16, 8192, 1024, 8, 2, 4, 4, 1, 1, 0, 0, 1>>("rod");
reg_rc<RCfg<16, 8192, 1024, 8, 2, 4, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("rodl");
reg_rc<RCfg<32, 8192, 1024, 8, 2, 4, 4, 1, 1, 0, 0, 1>>("rod");
reg_rc<RCfg<32, 8192, 1024, 8, 2, 4, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("rodl");
reg_rc<RCfg<16, 8192, 1024, 2, 8, 2, 4, 1, 1, 0, 0, 1>>("rof");
reg_rc<RCfg<16, 8192, 1024, 2, 8, 2, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("rofl");
reg_rc<RCfg<32, 8192, 1024, 2, 8, 2, 4, 1, 1, 0, 0, 1>>("rof");
reg_rc<RCfg<32, 8192, 1024, 2, 8, 2, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("rofl");
reg_rc<RCfg<16, 8192, 1024, 4, 3, 2, 4, 1, 1, 0, 0, 1>>("rog");
reg_rc<RCfg<16, 8192, 1024, 4, 3, 2, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("rogl");
reg_rc<RCfg<32, 8192, 1024, 4, 3, 2, 4, 1, 1, 0, 0, 1>>("rog");
reg_rc<RCfg<32, 8192, 1024, 4, 3, 2, 4, 1, 1, 0, 0, 1, 1, 0, 1>>("rogl");

reg_wg<WCfg<16, 8192, 1024, 1, 1, 2, 6, 0>>("ow_n6"); reg_wg<WCfg<32, 8192, 1024, 1, 1, 2, 6, 0>>("ow_n6");
reg_wg<WCfg<16, 8192, 1024, 1, 1, 2, 8, 0>>("ow_n8"); reg_wg<WCfg<32, 8192, 1024, 1, 1, 2, 8, 0>>("ow_n8");
reg_wg<WCfg<16, 8192, 1024, 1, 1, 4, 3, 0>>("ow_k4n3"); reg_wg<WCfg<32, 8192, 1024, 1, 1, 4, 3, 0>>("ow_k4n3");
reg_wg<WCfg<16, 8192, 1024, 1, 1, 4, 4, 0>>("ow_k4n4"); reg_wg<WCfg<32, 8192, 1024, 1, 1, 4, 4, 0>>("ow_k4n4");
reg_wg<WCfg<16, 8192, 1024, 1, 1, 2, 4, 0>>("ow_n4"); reg_wg<WCfg<32, 8192, 1024, 1, 1, 2, 4, 0>>("ow_n4");
reg_wg<WCfg<16, 8192, 1024, 1, 1, 8, 2, 0>>("ow_k8n2"); reg_wg<WCfg<32, 8192, 1024, 1, 1, 8, 2, 0>>("ow_k8n2");

reg_rc<RCfg<16, 4096, 8192, 8, 4, 4, 2, 1, 1, 0, 0, 1>>("rpa_n4"); reg_rc<RCfg<16, 4096, 8192, 8, 2, 4, 2, 1, 1, 0, 0, 1>>("rpa_n2");
reg_rc<RCfg<32, 4096, 8192, 8, 2, 4, 2, 1, 1, 0, 0, 1>>("rpa_n2");
reg_rc<RCfg<16, 8192, 4096, 4, 2, 2, 4, 1, 1, 0, 0, 1>>("rua_n2"); reg_rc<RCfg<16, 8192, 4096, 4, 4, 2, 4, 1, 1, 0, 0, 1>>("rua_n4");
reg_rc<RCfg<32, 8192, 4096, 4, 3, 2, 4, 1, 1, 0, 0, 1>>("rua_n3");
reg_rs<RSCfg<16, 2304, 8192, 3, 8, 4, 8, 0, 0, 1, 1>>("rq_n4"); reg_rs<RSCfg<16, 2304, 8192, 3, 8, 6, 8, 0, 0, 1, 1>>("rq_n6");
reg_rs<RSCfg<32, 2304, 8192, 3, 8, 3, 8, 0, 0, 1, 1>>("rq_n3");
reg_rc<RCfg<16, 4096, 8192, 8, 3, 4, 2, 1, 1, 4096, 0, 1>>("rpaqs"); reg_rc<RCfg<32, 4096, 8192, 8, 3, 4, 2, 1, 1, 4096, 0, 1>>("rpaqs");
reg_rc<RCfg<16, 8192, 4096, 4, 3, 2, 4, 1, 1, 4096, 0, 1>>("ruaqs"); reg_rc<RCfg<32, 8192, 4096, 4, 4, 2, 4, 1, 1, 4096, 0, 1>>("ruaqs");
reg_rc<RCfg<16, 4096, 8192, 8, 3, 4, 2, 1, 1, 0, 1, 1, 1, 1>>("trpaqe"); reg_rc<RCfg<32, 4096, 8192, 8, 3, 4, 2, 1, 1, 0, 1, 1, 1, 1>>("trpaqe");
#define RPI(T, N, K, KBS, NS, NWG, RT, TAG) \
reg_rc<RCfg<T, N, K, KBS, NS, NWG, RT, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1>>("r" TAG "i"); \
reg_rc<RCfg<T, N, K, KBS, NS, NWG, RT, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 1>>("tr" TAG "i");
RPI(16, 4096, 8192, 8, 3, 4, 2, "pa") RPI(32, 4096, 8192, 8, 3, 4, 2, "pa")
RPI(16, 8192, 4096, 4, 3, 2, 4, "ua") RPI(32, 8192, 4096, 4, 4, 2, 4, "ua")
reg_rs<RSCfg<16, 2304, 8192, 3, 8, 5, 8, 0, 0, 1, 1, 0, 0, 1>>("rqi"); reg_rs<RSCfg<32, 2304, 8192, 3, 8, 4, 8, 0, 0, 1, 1, 0, 0, 1>>("rqi");
reg_rs<RSCfg<16, 2304, 8192, 3, 8, 5, 8, 0, 1, 1, 1, 0, 0, 1>>("trqi"); reg_rs<RSCfg<32, 2304, 8192, 3, 8, 4, 8, 0, 1, 1, 1, 0, 0, 1>>("trqi");

reg_rw<RWCfg<16, 6912, 2816, 4, 4, 0>>("xrwq"); reg_rw<RWCfg<32, 6912, 2816, 4, 3, 0>>("xrwq");
reg_rw<RWCfg<16, 6912, 2816, 4, 5, 0>>("xrwq5"); reg_rw<RWCfg<32, 6912, 2816, 4, 4, 0>>("xrwq4");
reg_rw<RWCfg<16, 6912, 2816, 4, 4, 0, 32 + 64>>("xrwqz"); reg_rw<RWCfg<32, 6912, 2816, 4, 3, 0, 32 + 64>>("xrwqz");

reg_rw<RWCfg<16, 8192, 4096, 4, 3>>("rw"); reg_rw<RWCfg<32, 8192, 4096, 4, 4>>("rw");
reg_rw<RWCfg<16, 8192, 4096, 4, 3, 1, 0, 1>>("trw"); reg_rw<RWCfg<32, 8192, 4096, 4, 4, 1, 0, 1>>("trw");
reg_rw<RWCfg<16, 8192, 4096, 4, 4>>("rw4"); reg_rw<RWCfg<32, 8192, 4096, 4, 3>>("rw3");
reg_rw<RWCfg<16, 8192, 4096, 2, 6>>("rw2s"); reg_rw<RWCfg<32, 8192, 4096, 2, 7>>("rw2s");
reg_rw<RWCfg<16, 8192, 1024, 2, 5>>("rwo"); reg_rw<RWCfg<32, 8192, 1024, 2, 5>>("rwo");
reg_rw<RWCfg<16, 8192, 4096, 4, 3, 1, 32 + 64 + 128>>("xrwy"); reg_rw<RWCfg<32, 8192, 4096, 4, 4, 1, 32 + 64 + 128>>("xrwy");
reg_rw<RWCfg<16, 8192, 4096, 4, 3, 1, 32 + 64 + 1024>>("xrwx"); reg_rw<RWCfg<32, 8192, 4096, 4, 4, 1, 32 + 64 + 1024>>("xrwx");
reg_rw<RWCfg<16, 8192, 4096, 4, 3, 1, 32 + 64>>("xrwz"); reg_rw<RWCfg<32, 8192, 4096, 4, 4, 1, 32 + 64>>("xrwz");
reg_rw<RWCfg<16, 8192, 1024, 2, 5, 1, 32 + 64>>("xrwoz"); reg_rw<RWCfg<32, 8192, 1024, 2, 5, 1, 32 + 64>>("xrwoz");
reg_rw<RWCfg<16, 8192, 1024, 2, 5, 1, 0, 1>>("trwo"); reg_rw<RWCfg<32, 8192, 1024, 2, 5, 1, 0, 1>>("trwo");
#define RWF(T, N, K, KBS, NS, NWG, RT, TAG) \
reg_rc<RCfg<T, N, K, KBS, NS, NWG, RT, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1>>("r" TAG "w"); \
reg_rc<RCfg<T, N, K, KBS, NS, NWG, RT, 1, 1, 2048, 0, 1, 1, 0, 0, 0, 1>>("x" TAG "wc2048"); \
reg_rc<RCfg<T, N, K, KBS, NS, NWG, RT, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1>>("tr" TAG "w");
RWF(16, 4096, 8192, 8, 3, 4, 2, "pa") RWF(32, 4096, 8192, 8, 3, 4, 2, "pa")
RWF(16, 8192, 4096, 4, 3, 2, 4, "ua") RWF(32, 8192, 4096, 4, 4, 2, 4, "ua")
RWF(16, 8192, 1024, 2, 5, 2, 4, "oa") RWF(32, 8192, 1024, 2, 5, 2, 4, "oa")
reg_rs<RSCfg<16, 2304, 8192, 3, 8, 5, 8, 0, 0, 1, 1, 0, 1>>("rqx"); reg_rs<RSCfg<32, 2304, 8192, 3, 8, 4, 8, 0, 0, 1, 1, 0, 1>>("rqx");
reg_rs<RSCfg<16, 2304, 8192, 3, 8, 5, 8, 2048, 0, 1, 1, 0, 1>>("xrqxc2048"); reg_rs<RSCfg<32, 2304, 8192, 3, 8, 4, 8, 2048, 0, 1, 1, 0, 1>>("xrqxc2048");
#define RCONS(T, N, K, KBS, NS, NWG, RT, TAG) \
reg_rc<RCfg<T, N, K, KBS, NS, NWG, RT, 1, 1, 2049, 0, 1, 1, 0>>("x" TAG "k1"); \
reg_rc<RCfg<T, N, K, KBS, NS, NWG, RT, 1, 1, 2050, 0, 1, 1, 0>>("x" TAG "k2"); \
reg_rc<RCfg<T, N, K, KBS, NS, NWG, RT, 1, 1, 2052, 0, 1, 1, 0>>("x" TAG "k4"); \
reg_rc<RCfg<T, N, K, KBS, NS, NWG, RT, 1, 1, 2056, 0, 1, 1, 0>>("x" TAG "k8"); \
reg_rc<RCfg<T, N, K, KBS, NS, NWG, RT, 1, 1, 2055, 0, 1, 1, 0>>("x" TAG "k7"); \
reg_rc<RCfg<T, N, K, KBS, NS, NWG, RT, 1, 1, 2054, 0, 1, 1, 0>>("x" TAG "k6"); \
reg_rc<RCfg<T, N, K, KBS, NS, NWG, RT, 1, 1, 2062, 0, 1, 1, 0>>("x" TAG "k14"); \
reg_rc<RCfg<T, N, K, KBS, NS, NWG, RT, 1, 1, 2061, 0, 1, 1, 0>>("x" TAG "k13"); \
reg_rc<RCfg<T, N, K, KBS, NS, NWG, RT, 1, 1, 2059, 0, 1, 1, 0>>("x" TAG "k11"); \
reg_rc<RCfg<T, N, K, KBS, NS, NWG, RT, 1, 1, 2063, 0, 1, 1, 0>>("x" TAG "k15");
#define RSCONS(T, NS) \
reg_rs<RSCfg<T, 2304, 8192, 3, 8, NS, 8, 2049, 0, 1, 1>>("xrk1"); \
reg_rs<RSCfg<T, 2304, 8192, 3, 8, NS, 8, 2050, 0, 1, 1>>("xrk2"); \
reg_rs<RSCfg<T, 2304, 8192, 3, 8, NS, 8, 2052, 0, 1, 1>>("xrk4"); \
reg_rs<RSCfg<T, 2304, 8192, 3, 8, NS, 8, 2056, 0, 1, 1>>("xrk8"); \
reg_rs<RSCfg<T, 2304, 8192, 3, 8, NS, 8, 2055, 0, 1, 1>>("xrk7"); \
reg_rs<RSCfg<T, 2304, 8192, 3, 8, NS, 8, 2054, 0, 1, 1>>("xrk6"); \
reg_rs<RSCfg<T, 2304, 8192, 3, 8, NS, 8, 2062, 0, 1, 1>>("xrk14"); \
reg_rs<RSCfg<T, 2304, 8192, 3, 8, NS, 8, 2061, 0, 1, 1>>("xrk13"); \
reg_rs<RSCfg<T, 2304, 8192, 3, 8, NS, 8, 2059, 0, 1, 1>>("xrk11"); \
reg_rs<RSCfg<T, 2304, 8192, 3, 8, NS, 8, 2063, 0, 1, 1>>("xrk15");
RCONS(16, 4096, 8192, 8, 3, 4, 2, "pa") RCONS(32, 4096, 8192, 8, 3, 4, 2, "pa")
RCONS(16, 8192, 4096, 4, 3, 2, 4, "ua") RCONS(32, 8192, 4096, 4, 4, 2, 4, "ua")
RSCONS(16, 5) RSCONS(32, 4)
reg_rs<RSCfg<16, 2304, 8192, 3, 8, 5, 16, 0, 0, 1, 1, 1>>("rqp"); reg_rs<RSCfg<32, 2304, 8192, 3, 8, 4, 16, 0, 0, 1, 1, 1>>("rqp");
reg_rs<RSCfg<16, 2304, 8192, 3, 8, 5, 16, 0, 1, 1, 1, 1>>("trqp"); reg_rs<RSCfg<32, 2304, 8192, 3, 8, 4, 16, 0, 1, 1, 1, 1>>("trqp");
reg_rs<RSCfg<16, 2304, 8192, 3, 8, 5, 16, 2048, 0, 1, 1, 1>>("xrqpc2048"); reg_rs<RSCfg<32, 2304, 8192, 3, 8, 4, 16, 2048, 0, 1, 1, 1>>("xrqpc2048");
reg_rs<RSCfg<16, 2304, 8192, 3, 8, 5, 16, 224, 0, 1, 1, 1>>("xrqpz224"); reg_rs<RSCfg<32, 2304, 8192, 3, 8, 4, 16, 224, 0, 1, 1, 1>>("xrqpz224");
reg_rs<RSCfg<16, 2304, 8192, 3, 8, 6, 16, 0, 0, 1, 1, 1>>("rqp6");

reg_rs<RSCfg<16, 4608, 4096, 6, 8, 4, 8, 0, 0, 1, 1>>("xrkq"); reg_rs<RSCfg<32, 4608, 4096, 6, 8, 3, 8, 0, 0, 1, 1>>("xrkq");
reg_rs<RSCfg<16, 4608, 4096, 6, 8, 4, 8, 0, 1, 1, 1>>("txrkq"); reg_rs<RSCfg<32, 4608, 4096, 6, 8, 3, 8, 0, 1, 1, 1>>("txrkq");
reg_rs<RSCfg<16, 4608, 4096, 6, 8, 3, 8, 0, 0, 1, 1>>("xrkq3"); reg_rs<RSCfg<32, 4608, 4096, 6, 8, 2, 8, 0, 0, 1, 1>>("xrkq2");
reg_rs<RSCfg<16, 4608, 4096, 6, 8, 4, 8, 224, 0, 1, 1>>("xrkz224"); reg_rs<RSCfg<32, 4608, 4096, 6, 8, 3, 8, 224, 0, 1, 1>>("xrkz224");

reg_wc<CCfg<16, 4096, 8192, 1, 8, 3, 0, 0, 0, 0, 0, 0, 0, 4, 2, 1, 1>>("tp3"); reg_wc<CCfg<32, 4096, 8192, 1, 8, 3, 0, 0, 0, 0, 0, 0, 0, 4, 2, 1, 1>>("tp3");
reg_wc<CCfg<16, 8192, 4096, 1, 4, 3, 0, 0, 0, 0, 0, 0, 0, 2, 4, 1, 1>>("tcu"); reg_wc<CCfg<32, 8192, 4096, 1, 4, 4, 0, 0, 0, 0, 0, 0, 0, 2, 4, 1, 1>>("tcu");
reg_ws<SCfg<16, 2304, 8192, 3, 8, 5, 8, 8, 1>>("tsq"); reg_ws<SCfg<32, 2304, 8192, 3, 8, 4, 8, 8, 1>>("tsq");
reg_wg<WCfg<16, 8192, 1024, 1, 1, 2, 5, 0, 0, 0, 1>>("tow"); reg_wg<WCfg<32, 8192, 1024, 1, 1, 2, 5, 0, 0, 0, 1>>("tow");
#define RVAR(T, N, K, KBS, NS, NWG, RT, TAG, SB) \
reg_rc<RCfg<T, N, K, KBS, NS, NWG, RT, 1, 1, 0, 0, 1, 1, 0>>("r" TAG "q"); \
reg_rc<RCfg<T, N, K, KBS, NS, NWG, RT, 1, 1, 0, 1, 1, 1, 0>>("tr" TAG "q"); \
reg_rc<RCfg<T, N, K, KBS, NS, NWG, RT, 1, 1, 0, 1, 1, SB, 0>>("tr" TAG "s4"); \
reg_rc<RCfg<T, N, K, KBS, NS, NWG, RT, 1, 1, 0, 0, 1, SB, 0>>("r" TAG "s4"); \
reg_rc<RCfg<T, N, K, KBS, NS, NWG, RT, 1, 1, 2048, 0, 1, 1, 0>>("x" TAG "c2048"); \
reg_rc<RCfg<T, N, K, KBS, NS, NWG, RT, 1, 1, 2048 + 64, 0, 1, 1, 0>>("x" TAG "c2112"); \
reg_rc<RCfg<T, N, K, KBS, NS, NWG, RT, 1, 1, 0, 0, 1, 1, 0, 1>>("r" TAG "ql"); \
reg_rc<RCfg<T, N, K, KBS, NS, NWG, RT, 1, 1, 0, 1, 1, 1, 0, 1>>("tr" TAG "ql"); \
reg_rc<RCfg<T, N, K, KBS, NS, NWG, RT, 1, 1, 2048, 0, 1, 1, 0, 1>>("x" TAG "c2048l"); \
reg_rc<RCfg<T, N, K, KBS, NS, NWG, RT, 1, 1, 0, 0, 1, 1, 0, 0, 1>>("r" TAG "r1"); \
reg_rc<RCfg<T, N, K, KBS, NS, NWG, RT, 1, 1, 0, 0, 1, 1, 0, 0, 3>>("r" TAG "r3"); \
reg_rc<RCfg<T, N, K, KBS, NS, NWG, RT, 1, 1, 0, 0, 1, 1, 0, 0, 7>>("r" TAG "r7"); \
reg_rc<RCfg<T, N, K, KBS, NS, NWG, RT, 1, 1, 224, 0, 1, 1, 0>>("x" TAG "z224");

RVAR(16, 4096, 8192, 8, 3, 4, 2, "pa", 4) RVAR(32, 4096, 8192, 8, 3, 4, 2, "pa", 4)
RVAR(16, 8192, 4096, 4, 3, 2, 4, "ua", 4) RVAR(32, 8192, 4096, 4, 4, 2, 4, "ua", 4)
RVAR(16, 8192, 1024, 2, 5, 2, 4, "oa", 2) RVAR(32, 8192, 1024, 2, 5, 2, 4, "oa", 2)
reg_wg<WCfg<16, 8192, 1024, 1, 1, 2, 5, 0, 0, 1>>("ow1i"); reg_wg<WCfg<32, 8192, 1024, 1, 1, 2, 5, 0, 0, 1>>("ow1i");

#define RSV(T, NS) \
reg_rs<RSCfg<T, 2304, 8192, 3, 8, NS, 8, 0, 0, 0, 0>>("ra"); \
reg_rs<RSCfg<T, 2304, 8192, 3, 8, NS, 8, 0, 0, 1, 0>>("rai"); \
reg_rs<RSCfg<T, 2304, 8192, 3, 8, NS, 8, 0, 0, 0, 1>>("raq"); \
reg_rs<RSCfg<T, 2304, 8192, 3, 8, NS, 8, 0, 0, 1, 1>>("raqi"); \
reg_rs<RSCfg<T, 2304, 8192, 3, 8, NS, 8, 0, 1, 0, 0>>("tra"); \
reg_rs<RSCfg<T, 2304, 8192, 3, 8, NS, 8, 0, 1, 0, 1>>("traq"); \
reg_rs<RSCfg<T, 2304, 8192, 3, 8, NS, 8, 0, 1, 1, 1>>("traqi"); \
reg_rs<RSCfg<T, 2304, 8192, 3, 8, NS, 8, 224, 0, 1, 1>>("xraqi224"); \
reg_rs<RSCfg<T, 2304, 8192, 3, 8, NS, 8, 224, 1, 1, 1>>("txraqi224"); \
reg_rs<RSCfg<T, 2304, 8192, 3, 8, NS, 8, 96, 0, 1, 1>>("xraqi96"); \
reg_rs<RSCfg<T, 2304, 8192, 3, 8, NS, 8, 128, 0, 1, 1>>("xraqi128"); \
reg_rs<RSCfg<T, 2304, 8192, 3, 8, NS, 8, 192, 0, 1, 1>>("xraqi192"); \
reg_rs<RSCfg<T, 2304, 8192, 3, 8, NS, 8, 64, 0, 1, 1>>("xraqi64"); \
reg_rs<RSCfg<T, 2304, 8192, 3, 8, NS, 8, 8, 0, 1, 1>>("xraqi8"); \
reg_rs<RSCfg<T, 2304, 8192, 3, 8, NS, 8, 4, 0, 1, 1>>("xraqi4"); \
reg_rs<RSCfg<T, 2304, 8192, 3, 8, NS, 8, 2, 0, 1, 1>>("xraqi2"); \
reg_rs<RSCfg<T, 2304, 8192, 3, 8, NS, 8, 1, 0, 1, 1>>("xraqi1"); \
reg_rs<RSCfg<T, 2304, 8192, 3, 8, NS, 8, 2048, 0, 1, 1>>("xraqic2048"); \
reg_rs<RSCfg<T, 2304, 8192, 3, 8, NS, 8, 2048 + 128, 0, 1, 1>>("xraqic2176");
RSV(16, 5) RSV(32, 4)

reg_rc<RCfg<16, 4096, 8192, 8, 4, 4, 2, 1, 1, 0, 0, 1>>("rpaq_n4"); reg_rc<RCfg<16, 4096, 8192, 8, 5, 4, 2, 1, 1, 0, 0, 1>>("rpaq_n5");
reg_rc<RCfg<16, 8192, 4096, 4, 4, 2, 4, 1, 1, 0, 0, 1>>("ruaq_n4"); reg_rc<RCfg<16, 8192, 4096, 4, 5, 2, 4, 1, 1, 0, 0, 1>>("ruaq_n5");
reg_rc<RCfg<16, 8192, 4096, 4, 6, 2, 4, 1, 1, 0, 0, 1>>("ruaq_n6");
reg_rc<RCfg<32, 4096, 8192, 8, 2, 4, 2, 1, 1, 0, 0, 1>>("rpaq_n2");
reg_rc<RCfg<32, 8192, 4096, 4, 3, 2, 4, 1, 1, 0, 0, 1>>("ruaq_n3");
reg_rc<RCfg<16, 8192, 1024, 2, 6, 2, 4, 1, 1, 0, 0, 1>>("roaq_n6"); reg_rc<RCfg<16, 8192, 1024, 2, 8, 2, 4, 1, 1, 0, 0, 1>>("roaq_n8");
reg_rc<RCfg<32, 8192, 1024, 2, 6, 2, 4, 1, 1, 0, 0, 1>>("roaq_n6");
reg_rs<RSCfg<16, 2304, 8192, 3, 8, 4, 8, 0, 0, 1, 1>>("raqi4"); reg_rs<RSCfg<16, 2304, 8192, 3, 8, 6, 8, 0, 0, 1, 1>>("raqi6");
reg_rs<RSCfg<32, 2304, 8192, 3, 8, 3, 8, 0, 0, 1, 1>>("raqi3");
#endif
}

}

void run(int64_t vid, at::Tensor x, at::Tensor w, at::Tensor out, int64_t m, at::Tensor scratch,
at::Tensor counters, at::Tensor dbg, double scale) {
build();
TORCH_CHECK(vid >= 0 && vid < (int64_t)table().size(), "bad variant");
const Variant& v = table()[vid];
TORCH_CHECK(scratch.numel() * 4 >= v.scratch, "scratch too small");
float* sp = (float*)scratch.data_ptr();
unsigned* cp = (unsigned*)counters.data_ptr() + vid * 256 * 32;
v.run(x, w, out, (int)m, sp, cp, (unsigned long long*)dbg.data_ptr(), (float)scale);
}

void pack_s(at::Tensor w, at::Tensor out, int64_t K, int64_t NIT, int64_t KBS, int64_t NTL, int64_t RV, int64_t ebase, int64_t G, int64_t ilv) {
const long long total = (long long)G * NIT * KBS * 32;
const int threads = 128;
const long long blocks = (total + threads - 1) / threads;
pack_s_kernel<<<(unsigned)blocks, threads, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
(const uint16_t*)w.data_ptr(), (uint8_t*)out.data_ptr(), (int)K, (int)NIT, (int)KBS, (int)NTL, (int)RV, (int)ebase, total, (int)ilv);
auto e = cudaGetLastError();
TORCH_CHECK(e == cudaSuccess, "pack_s launch failed: ", cudaGetErrorString(e));
}

void pack_c(at::Tensor w, at::Tensor out, int64_t K, int64_t S, int64_t NIT, int64_t KBS, int64_t ebase, int64_t G, int64_t RT, int64_t ilv, int64_t lh, int64_t rot) {
const long long total = (long long)G * S * NIT * KBS * RT * 32;
const int threads = 256;
const long long blocks = (total + threads - 1) / threads;
if (lh == 2) {
pack_cw_kernel<<<(unsigned)blocks, threads, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
(const uint16_t*)w.data_ptr(), (uint8_t*)out.data_ptr(), (int)K, (int)S, (int)NIT, (int)KBS, (int)ebase, (int)RT, total, (int)ilv, (int)rot);
} else if (lh) {
pack_cl_kernel<<<(unsigned)blocks, threads, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
(const uint16_t*)w.data_ptr(), (uint8_t*)out.data_ptr(), (int)K, (int)S, (int)NIT, (int)KBS, (int)ebase, (int)RT, total, (int)ilv, (int)rot);
} else {
pack_c_kernel<<<(unsigned)blocks, threads, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
(const uint16_t*)w.data_ptr(), (uint8_t*)out.data_ptr(), (int)K, (int)S, (int)NIT, (int)KBS, (int)ebase, (int)RT, total, (int)ilv, (int)rot);
}
auto e = cudaGetLastError();
TORCH_CHECK(e == cudaSuccess, "pack_c launch failed: ", cudaGetErrorString(e));
}

std::vector<std::string> variants() {
build();
std::vector<std::string> r;
int i = 0;
for (auto& v : table()) {
r.push_back(std::to_string(i++) + " " + v.name + " " + std::to_string(v.N) + " " + std::to_string(v.K) + " " +
std::to_string(v.G) + " " + std::to_string(v.R16) + " " + std::to_string(v.S) + " " +
std::to_string(v.KQ) + " " + std::to_string(v.NIT) + " " + std::to_string(v.MODE) + " " +
std::to_string(v.MT) + " " + std::to_string(v.SMEM) + " " + std::to_string(v.NCTA) + " " +
std::to_string(v.scratch) + " " + std::to_string(v.kind) + " " + std::to_string(v.ilv));
}
return r;
}

void init_all() {
build();
for (auto& v : table()) v.init();
}

__global__ void noop_kernel() {}
void noop(int64_t n) {
for (int64_t i = 0; i < n; ++i) noop_kernel<<<1, 32, 0, c10::cuda::getCurrentCUDAStream().stream()>>>();
}
"""

    os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
    def _gen_wgmma(n):
        nreg = n // 2
        regs = ",".join("%%%d" % i for i in range(nreg))
        outs = ", ".join('"+f"(d[%d])' % i for i in range(nreg))
        return (
            "template <> struct WG<%d> {\n"
            "  static __device__ __forceinline__ void go(float* d, uint64_t da, uint64_t db) {\n"
            '    asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\n"\n'
            '      "wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, %%%d, %%%d, p, 1, 1, 0, 0;\\n}\\n"\n'
            "      : %s\n"
            '      : "l"(da), "l"(db), "r"(1));\n'
            "  }\n};\n"
        ) % (n, nreg + 2, n, regs, nreg, nreg + 1, outs)

    def _gen_wgmma_rs(n):
        nreg = n // 2
        regs = ",".join("%%%d" % i for i in range(nreg))
        outs = ", ".join('"+f"(d[%d])' % i for i in range(nreg))
        return (
            "template <> struct WGR<%d> {\n"
            "  static __device__ __forceinline__ void go(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n"
            '    asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\n"\n'
            '      "wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, {%%%d, %%%d, %%%d, %%%d}, %%%d, p, 1, 1, 0;\\n}\\n"\n'
            "      : %s\n"
            '      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));\n  }\n};\n'
        ) % (n, nreg + 5, n, regs, nreg, nreg + 1, nreg + 2, nreg + 3, nreg + 4, outs)

    _CUDA = _CUDA.replace("//WGMMA//", "\n".join(_gen_wgmma(n) for n in (8, 16, 32)))
    _CUDA = _CUDA.replace("//WGMMARS//", "\n".join(_gen_wgmma_rs(n) for n in (8, 16, 24, 32)))

    _ext = load_inline(
        name="skinny_b_wsb1_stlm_h1i",
        cpp_sources=_CPP,
        cuda_sources=_CUDA,
        functions=["run", "variants", "init_all", "pack_c", "pack_s", "noop"],
        extra_cuda_cflags=["-O3", "--maxrregcount=255", "-Xcicc", "--Xopt", "-Xcicc", "-disable-InstructionCombiningPass", "-Xcicc", "--Xllc", "-Xcicc", "-disable-InstructionCombiningPass", "-Xcicc", "--Xopt", "-Xcicc", "-disable-CFGSimplificationPass", "-Xcicc", "--Xllc", "-Xcicc", "-disable-CFGSimplificationPass"],
        verbose=False,
    )

    ROUTER_FP32_MAX_TOKENS = 8
    MAX_M = 32

    _COMP = {("o", 2): "ro", ("o", 4): "ro", ("qkv_gate", 1): "rq", ("qkv_gate", 2): "rq", ("qkv_gate", 4): "rq",
             ("pooler", 1): "rp", ("pooler", 2): "rp", ("pooler", 4): "rp", ("pooler", 3): "rp",
             ("unpooler", 2): "ru", ("unpooler", 4): "ru", ("unpooler", 3): "ru"}
    _UNC = {("qkv_gate", 1): "qw4", ("qkv_gate", 2): "qw4", ("qkv_gate", 4): "qw4",
            ("o", 1): "ow1", ("o", 2): "ow1", ("o", 4): "ow1",
            ("pooler", 1): "pw1", ("pooler", 2): "pw1", ("pooler", 4): "pw1",
            ("unpooler", 2): "uw1", ("unpooler", 4): "uw1",
            ("unpooler_slice", 1): "v1"}

    def _parse_variants():
        out = []
        for line in _ext.variants():
            f = line.split()
            d = dict(vid=int(f[0]), name=f[1], N=int(f[2]), K=int(f[3]), G=int(f[4]), R16=int(f[5]), S=int(f[6]),
                     KQ=int(f[7]), NIT=int(f[8]), MODE=int(f[9]), MT=int(f[10]), SMEM=int(f[11]), NCTA=int(f[12]),
                     scratch=int(f[13]), kind=int(f[14]), ilv=int(f[15]))
            out.append(d)
        return out

    def _repack_wg(w, v):
        G, S, NIT = v["G"], v["S"], v["NIT"]
        MB, KBS = v["R16"] // 4, v["KQ"] // 2
        assert w.shape == (v["N"], v["K"]), (tuple(w.shape), v)
        t = w.view(G, MB, 64, S, NIT, KBS, 8, 8).permute(0, 3, 4, 5, 1, 2, 6, 7).contiguous()
        r = torch.arange(64, device=w.device)
        idx = torch.arange(8, device=w.device)[None, :] ^ (r[:, None] % 8)
        idx = idx.view(1, 1, 1, 1, 1, 64, 8, 1).expand(G, S, NIT, KBS, MB, 64, 8, 8)
        t = torch.gather(t, 6, idx)
        if v["ilv"]:
            t = t.permute(2, 0, 1, 3, 4, 5, 6, 7)
        return t.contiguous().view(-1)

    def _pack_c(w, v):
        N, K = w.shape
        G, S, NIT, KBS = v["G"], v["S"], v["NIT"], v["KQ"] // 2
        RT = v["R16"]
        swap = v["kind"] == 3
        exp = (not swap) and bool(v["ilv"] & 2)
        EXPM = 96
        RV = (v["ilv"] & 255) if swap else 8
        R = (8 * (RT - (1 if RV != 8 else 0)) + (RV if RV != 8 else 0)) if swap else 16 * RT
        dev = w.device
        bits = w.view(torch.int16).to(torch.int32) & 0xFFFF
        E = (bits >> 7) & 0xFF
        hist = torch.bincount(E.view(-1), minlength=256 + 16)
        hist[0] = 0
        hist[255] = 0
        csum = torch.cumsum(hist, 0)
        lo_idx = torch.arange(1, 256 - 15, device=dev)
        cov = csum[lo_idx + 15] - csum[lo_idx - 1]
        lo = int(lo_idx[torch.argmax(cov)])
        ebase = lo
        if ebase > 190:
            return None
        emax = int(E.max())
        esc = (E < ebase) | (E > ebase + 15) | (E == 0) | (E == 255) | ((E == ebase) & ((bits & 0x807F) == 0))
        del bits
        NTLF = RT - (1 if RV != 8 else 0)
        pay = KBS * (768 * NTLF + (RV * 96 if RV != 8 else 0)) if swap else KBS * 1536 * RT
        wstg = pay + 128
        nst = G * S * NIT
        buf = torch.empty(nst * wstg + (G * (EXPM + 1) * 8 if exp else 0), dtype=torch.uint8, device=dev)
        if swap:
            _ext.pack_s(w.view(torch.int16), buf, K, NIT, KBS, RT, RV, ebase, G, v["ilv"] >> 8)
        else:
            _ext.pack_c(w.view(torch.int16), buf, K, S, NIT, KBS, ebase, G, RT, v["ilv"] & 1, (v["ilv"] >> 2) & 3, (v["ilv"] >> 4) & 15)
        rows, cols = torch.nonzero(esc, as_tuple=True)
        nexc = int(rows.numel())
        hdr_i = torch.zeros(nst, 32, dtype=torch.int32, device=dev)
        if exp:
            tab = torch.zeros(G, EXPM + 1, 2, dtype=torch.int32, device=dev)
            if nexc:
                cta = rows // R
                counts = torch.bincount(cta, minlength=G)
                if int(counts.max()) > EXPM:
                    return None
                starts = torch.cumsum(counts, 0) - counts
                rank_in = torch.arange(nexc, device=dev) - starts[cta]
                tab[:, 0, 0] = counts.to(torch.int32)
                tab[cta, 1 + rank_in, 0] = (((rows % R) << 16) | cols).to(torch.int32)
                tab[cta, 1 + rank_in, 1] = w[rows, cols].float().view(torch.int32)
            buf[nst * wstg:].copy_(tab.view(torch.uint8).view(-1))
        elif nexc:
            KC = K // S
            rot = (v["ilv"] >> 4) & 15 if not swap else 0
            reg_ = (rows // R) * S + cols // KC
            sidx = reg_ * NIT + ((cols % KC) // (KBS * 64) - reg_ * rot) % NIT
            order = torch.argsort(sidx, stable=True)
            rows, cols, sidx = rows[order], cols[order], sidx[order]
            counts = torch.bincount(sidx, minlength=nst)
            if int(counts.max()) > 15:
                return None
            starts = torch.cumsum(counts, 0) - counts
            rank_in = torch.arange(nexc, device=dev) - starts[sidx]
            wtrue = w[rows, cols].float()
            meta = ((rows % R) << 16) | ((cols % KC) % (KBS * 64))
            hdr_i[:, 0] = counts.to(torch.int32)
            hdr_i[sidx, 2 + 2 * rank_in] = meta.to(torch.int32)
            hdr_i[sidx, 3 + 2 * rank_in] = wtrue.view(torch.int32)
        if ((v["ilv"] & 1) and not swap) or (swap and ((v["ilv"] >> 8) & 1)):
            hdr_i = hdr_i.view(G * S, NIT, 32).permute(1, 0, 2).reshape(nst, 32).contiguous()
        buf[: nst * wstg].view(nst, wstg)[:, pay:pay + 128].copy_(hdr_i.view(torch.uint8).view(nst, 128))
        return buf, float(2.0 ** (ebase - 64)), nexc

    def _repack(w, v):
        if v["kind"] in (2, 3):
            r = _pack_c(w, v)
            if r is None:
                return None
            return r[0], r[1]
        if v["kind"] == 1:
            return _repack_wg(w, v), 1.0
        assert w.shape == (v["N"], v["K"]), (tuple(w.shape), v)
        t = w.view(v["G"], v["R16"], 16, v["S"], v["NIT"], v["KQ"], 32)
        t = t.permute(4, 0, 3, 1, 5, 2, 6) if v["ilv"] else t.permute(0, 3, 4, 1, 5, 2, 6)
        return t.contiguous().view(-1), 1.0

    def _layer_of(v):
        n, k = v["N"], v["K"]
        if (n, k) == (2304, 8192):
            return "qkv_gate", 2304
        if (n, k) == (8192, 1024):
            return "o", 8192
        if (n, k) == (4096, 8192):
            return "pooler", 4096
        if (n, k) == (8192, 4096):
            return "unpooler", 8192
        if (n, k) == (1024, 4096):
            return "unpooler", 1024
        raise ValueError(v)

    def prepare(weights):
        state = {name: w.contiguous() for name, w in weights.items()}
        dev = weights["router"].device
        _ext.init_all()
        vs = _parse_variants()
        state["scratch"] = torch.zeros(max(max(v["scratch"] for v in vs), 16) // 4, dtype=torch.float32, device=dev)
        state["counters"] = torch.zeros(len(vs) * 256 * 32, dtype=torch.int32, device=dev)
        state["dbg"] = torch.zeros(256 * 16, dtype=torch.int64, device=dev)
        state["vid"] = {v["name"]: v["vid"] for v in vs}
        vinfo = {v["name"]: v for v in vs}
        rep = {}

        def build(base, mt, layer, n):
            key = (base, layer, n)
            if key not in rep:
                rep[key] = _repack(weights[layer][:n], vinfo[f"{base}_mt{mt}"])
            return rep[key]

        use_comp = {}
        for (layer, mt), base in _COMP.items():
            n = {"qkv_gate": 2304, "o": 8192, "pooler": 4096, "unpooler": 8192}[layer]
            use_comp[(layer, mt)] = build(base, mt, layer, n) is not None
        state["use_comp"] = use_comp
        for (layer, mt), base in _UNC.items():
            if layer in ("qkv_gate", "o", "pooler", "unpooler") and use_comp.get((layer, mt), False):
                continue
            n = {"qkv_gate": 2304, "o": 8192, "pooler": 4096, "unpooler": 8192, "unpooler_slice": 1024}[layer]
            build(base, mt, "unpooler" if layer == "unpooler_slice" else layer, n)
        state["rep"] = rep
        router = weights["router"]
        hi = router.to(torch.bfloat16)
        lo = (router - hi.float()).to(torch.bfloat16)
        state["router_hi_t"] = hi.t().contiguous()
        state["router_lo_t"] = lo.t().contiguous()
        print("[prepare] sb: " + "; ".join("%s mt%d: %s" % (_l, _mt, "custom compressed 12-bit ring" if _u else "custom UNcompressed ring (compression unavailable for this layer)")
                                      for (_l, _mt), _u in sorted(use_comp.items())) + "; o and unpooler slice: custom uncompressed ring", flush=True)
        return state

    def _router(x, state):
        if x.shape[0] <= ROUTER_FP32_MAX_TOKENS:
            return F.linear(x.float(), state["router"])
        acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
        return acc

    def kernel_fn(data, state):
        x, cfg = data["x"], data["config"]
        layer, n = cfg["layer"], cfg["n"]
        m = x.shape[0]
        if layer == "router":
            return _router(x, state)
        if m > MAX_M:
            return x @ state[layer][:n].T
        mt = 1 if m <= 8 else (2 if m <= 16 else 4)
        key_layer = "unpooler_slice" if (layer == "unpooler" and m <= 8) else layer
        if mt == 4 and m <= 24 and key_layer in ("pooler", "unpooler") and state["use_comp"].get((key_layer, 3), False):
            mt = 3
        base = _COMP.get((key_layer, mt))
        if base is None or not state["use_comp"][(key_layer, mt)]:
            base = _UNC[(key_layer, mt)]
        wr, scale = state["rep"][(base, layer, n)]
        if not x.is_contiguous() or x.data_ptr() % 16 != 0:
            x = x.clone(memory_format=torch.contiguous_format)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _ext.run(state["vid"][f"{base}_mt{mt}"], x, wr, out, m, state["scratch"], state["counters"],
                 state["dbg"], scale)
        return out
    return {"prepare": prepare, "kernel_fn": kernel_fn, "ext": _ext, "parse_variants": _parse_variants, "repack": _repack}

def _make_cmp():
    import torch
    import torch.nn.functional as F
    from torch.utils.cpp_extension import load_inline

    KERNEL_SRC = r'''#include <stdint.h>

#define DEV __device__ __forceinline__

DEV float bf2f(uint16_t v) { return __uint_as_float(((uint32_t)v) << 16); }
DEV uint16_t f2bf(float f) {
uint32_t u = __float_as_uint(f);
u += 0x7FFFu + ((u >> 16) & 1u);
return (uint16_t)(u >> 16);
}

DEV void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#ifdef CPU_EMUL
emul_mma(c, a0, a1, a2, a3, b0, b1);
#else
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

DEV void dec_lh(uint32_t SLa, uint32_t SLb, uint32_t X, uint32_t HK, uint32_t (&o)[4]) {
const uint32_t H0 = (X & 0x87878787u) | HK;
const uint32_t H1 = (__funnelshift_r(X, X, 4) & 0x87878787u) | HK;
o[0] = __byte_perm(SLa, H0, 0x5140u);
o[2] = __byte_perm(SLa, H0, 0x7362u);
o[1] = __byte_perm(SLb, H1, 0x5140u);
o[3] = __byte_perm(SLb, H1, 0x7362u);
}
template <int P>
DEV uint32_t dec_pair(uint32_t src, uint32_t nw) {
constexpr uint32_t SEL = (P & 1) ? 0x3322u : 0x1100u;
const uint32_t u = __byte_perm(src, 0u, SEL);
const uint32_t y = (P == 0) ? (nw << 7) : (P == 1) ? (nw << 3) : (P == 2) ? (nw >> 1) : (nw >> 5);
return (u & 0x807F807Fu) | (y & 0x07800780u) | 0x20002000u;
}

__global__ void pack_kernel(const uint16_t* __restrict__ W, uint4* __restrict__ planes, int N, int K, int NWARP,
int ebase) {
const int KW = K / NWARP, NB = KW / 32;
const long long total = (long long)(N / 32) * NWARP * NB * 32;
const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
if (gid >= total) return;
const int lane = (int)(gid & 31);
long long rest = gid >> 5;
const int blk = (int)(rest % NB);
rest /= NB;
const int warp = (int)(rest % NWARP);
const int cta = (int)(rest / NWARP);
const int g = lane >> 2, t = lane & 3;
uint32_t wa[2][4];
uint32_t nbw[4];
for (int rt = 0; rt < 2; ++rt) {
for (int h = 0; h < 2; ++h) {
const long long row = (long long)cta * 32 + rt * 16 + h * 8 + g;
const int k0 = warp * KW + blk * 32 + 8 * t;
const uint4 v = *reinterpret_cast<const uint4*>(W + row * K + k0);
const uint32_t words[4] = {v.x, v.y, v.z, v.w};
uint32_t b_lo = 0, b_hi = 0, nw = 0;
for (int e = 0; e < 8; ++e) {
const uint32_t bits = (words[e >> 1] >> (16 * (e & 1))) & 0xFFFFu;
const int E = (int)((bits >> 7) & 0xFFu);
const bool esc = (E < ebase + 1) || (E > ebase + 15);
const uint32_t c = esc ? 0u : (uint32_t)(E - ebase);
const uint32_t sg = esc ? 0u : ((bits >> 15) & 1u);
const uint32_t lb = esc ? 0u : (((c & 1u) << 7) | (bits & 0x7Fu));
const uint32_t c321 = c >> 1;
const int el = e & 3;
if (e < 4) b_lo |= lb << (8 * el); else b_hi |= lb << (8 * el);
if (e < 4) nw |= (sg << (8 * el + 7)) | (c321 << (8 * el));
else       nw |= (c321 << (8 * el + 4)) | (sg << ((8 * el + 11) & 31));
}
wa[rt][h * 2 + 0] = b_lo;
wa[rt][h * 2 + 1] = b_hi;
nbw[rt * 2 + h] = nw;
}
}
const long long base = ((long long)(cta * NWARP + warp) * NB + blk) * 96 + lane;
uint4 o0, o1, o2;
o0.x = wa[0][0]; o0.y = wa[0][1]; o0.z = wa[0][2]; o0.w = wa[0][3];
o1.x = wa[1][0]; o1.y = wa[1][1]; o1.z = wa[1][2]; o1.w = wa[1][3];
o2.x = nbw[0]; o2.y = nbw[1]; o2.z = nbw[2]; o2.w = nbw[3];
planes[base] = o0;
planes[base + 32] = o1;
planes[base + 64] = o2;
}

__global__ void verify_kernel(const uint16_t* __restrict__ W, const uint4* __restrict__ planes, int N, int K,
int NWARP, int ebase, int* counters) {
const int KW = K / NWARP, NB = KW / 32;
const long long total = (long long)(N / 32) * NWARP * NB * 32;
const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
if (gid >= total) return;
const int lane = (int)(gid & 31);
long long rest = gid >> 5;
const int blk = (int)(rest % NB);
rest /= NB;
const int warp = (int)(rest % NWARP);
const int cta = (int)(rest / NWARP);
const int g = lane >> 2, t = lane & 3;
const long long base = ((long long)(cta * NWARP + warp) * NB + blk) * 96 + lane;
const uint4 a[2] = {planes[base], planes[base + 32]};
const uint4 bb = planes[base + 64];
int bad = 0, nesc = 0;
for (int rt = 0; rt < 2; ++rt) {
for (int h = 0; h < 2; ++h) {
const uint32_t lo = h ? a[rt].z : a[rt].x;
const uint32_t hi = h ? a[rt].w : a[rt].y;
const uint32_t nw = (rt == 0) ? (h ? bb.y : bb.x) : (h ? bb.w : bb.z);
uint32_t dq[4];
dec_lh(lo, hi, nw, 0x20202020u, dq);
const uint32_t pr[4] = {dq[0], dq[2], dq[1], dq[3]};
const long long row = (long long)cta * 32 + rt * 16 + h * 8 + g;
const int k0 = warp * KW + blk * 32 + 8 * t;
for (int e = 0; e < 8; ++e) {
const uint32_t d = (pr[e >> 1] >> (16 * (e & 1))) & 0xFFFFu;
const int c = (int)((d >> 7) & 0xFFu) - 64;
const uint32_t orig = W[row * K + k0 + e];
if (c == 0) {
const int E = (int)((orig >> 7) & 0xFFu);
if (!((E < ebase + 1) || (E > ebase + 15))) ++bad;
++nesc;
} else {
const uint32_t rec = (d & 0x807Fu) | ((uint32_t)(ebase + c) << 7);
if (rec != orig) ++bad;
}
}
}
}
if (bad) atomicAdd(&counters[0], bad);
if (nesc) atomicAdd(&counters[1], nesc);
}

template <int NT>
struct Stage {
uint4 a0, a1, bb;
uint4 xv[NT];
};

template <int NT>
DEV void load_stage(Stage<NT>& st, const uint4* wp, const uint16_t* xg, const int* xoff, int b) {
st.a0 = __ldcs(wp + b * 96);
st.a1 = __ldcs(wp + b * 96 + 32);
st.bb = __ldcs(wp + b * 96 + 64);
#pragma unroll
for (int j = 0; j < NT; ++j) st.xv[j] = __ldg(reinterpret_cast<const uint4*>(xg + xoff[j] + b * 32));
}

template <int NT>
DEV void compute_stage(float (&acc)[2][NT][4], const Stage<NT>& st, uint32_t hk) {
#pragma unroll
for (int rt = 0; rt < 2; ++rt) {
const uint4 wa = rt ? st.a1 : st.a0;
const uint32_t nw0 = rt ? st.bb.z : st.bb.x;
const uint32_t nw1 = rt ? st.bb.w : st.bb.y;
uint32_t d0[4], d1[4];
dec_lh(wa.x, wa.y, nw0, hk, d0);
dec_lh(wa.z, wa.w, nw1, hk, d1);
#pragma unroll
for (int s = 0; s < 2; ++s) {
const uint32_t r0 = d0[s], r2 = d0[2 + s], r1 = d1[s], r3 = d1[2 + s];
#pragma unroll
for (int j = 0; j < NT; ++j) {
const uint32_t b0 = s ? st.xv[j].z : st.xv[j].x;
const uint32_t b1 = s ? st.xv[j].w : st.xv[j].y;
mma_bf16(acc[rt][j], r0, r1, r2, r3, b0, b1);
}
}
}
}

template <int NT, int NWARP, int K>
__global__ void __launch_bounds__(NWARP * 32, (NWARP == 16) ? 1 : 2)
cgemm_kernel(const uint16_t* __restrict__ xg, const uint4* __restrict__ planes, const int* __restrict__ exc_off,
const int* __restrict__ exc_k, const float* __restrict__ exc_w, uint16_t* __restrict__ outg, int m,
int N, float sc, float wdec, unsigned hk) {
constexpr int KW = K / NWARP;
constexpr int NB = KW / 32;
constexpr int NTHR = NWARP * 32;
constexpr int OPT = (NT * 8 * 32 + NTHR - 1) / NTHR;
static_assert(NB >= 2 && (NB % 2) == 0, "NB must be even and >= 2");
extern __shared__ __align__(16) unsigned char smem_raw[];
float* red = reinterpret_cast<float*>(smem_raw);

const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
const int g = lane >> 2, t = lane & 3;
const int cta = blockIdx.x;
const uint4* wp = planes + (size_t)(cta * NWARP + warp) * NB * 96 + lane;
int xoff[NT];
#pragma unroll
for (int j = 0; j < NT; ++j) {
const int tk = (8 * j + g < m) ? (8 * j + g) : (m - 1);
xoff[j] = tk * K + warp * KW + 8 * t;
}

float acc[2][NT][4];
#pragma unroll
for (int rt = 0; rt < 2; ++rt)
#pragma unroll
for (int j = 0; j < NT; ++j)
#pragma unroll
for (int q = 0; q < 4; ++q) acc[rt][j][q] = 0.f;

Stage<NT> sA, sB;
load_stage<NT>(sA, wp, xg, xoff, 0);
load_stage<NT>(sB, wp, xg, xoff, 1);

float exs[OPT], exw[OPT];
#pragma unroll
for (int i = 0; i < OPT; ++i) {
exs[i] = 0.f;
exw[i] = 0.f;
const int o = threadIdx.x + i * NTHR;
if (o < m * 32) {
const int tok = o >> 5, row = o & 31;
const int r = cta * 32 + row;
const int e0 = exc_off[r], e1 = exc_off[r + 1];
for (int e = e0; e < e1; ++e) {
const float xv = bf2f(xg[tok * K + exc_k[e]]);
exs[i] += xv;
exw[i] = fmaf(exc_w[e], xv, exw[i]);
}
}
}

#pragma unroll 1
for (int b = 0; b < NB; b += 2) {
compute_stage<NT>(acc, sA, hk);
if (b + 2 < NB) load_stage<NT>(sA, wp, xg, xoff, b + 2);
compute_stage<NT>(acc, sB, hk);
if (b + 3 < NB) load_stage<NT>(sB, wp, xg, xoff, b + 3);
}

float* rw = red + warp * (NT * 8 * 33);
#pragma unroll
for (int rt = 0; rt < 2; ++rt) {
#pragma unroll
for (int j = 0; j < NT; ++j) {
const int row0 = rt * 16 + g;
const int tok0 = 8 * j + 2 * t;
rw[tok0 * 33 + row0] = acc[rt][j][0];
rw[(tok0 + 1) * 33 + row0] = acc[rt][j][1];
rw[tok0 * 33 + row0 + 8] = acc[rt][j][2];
rw[(tok0 + 1) * 33 + row0 + 8] = acc[rt][j][3];
}
}
__syncthreads();
#pragma unroll
for (int i = 0; i < OPT; ++i) {
const int o = threadIdx.x + i * NTHR;
if (o < m * 32) {
const int tok = o >> 5, row = o & 31;
float sum = 0.f;
#pragma unroll
for (int w = 0; w < NWARP; ++w) sum += red[(w * NT * 8 + tok) * 33 + row];
const float r = (sum * sc - wdec * exs[i]) + exw[i];
outg[(size_t)tok * N + cta * 32 + row] = f2bf(r);
}
}
}

template <int NWARP, int K, int PD, int CAP, int MINB>
__global__ void __launch_bounds__((NWARP + 1) * 32, MINB)
cgemm2_kernel(const uint16_t* __restrict__ xg, const uint4* __restrict__ planes, const int* __restrict__ ck,
const float* __restrict__ cw, const int* __restrict__ cn, uint16_t* __restrict__ outg, int m, int N,
float sc, float wdec, unsigned hk) {
constexpr int NT = 1;
constexpr int KW = K / NWARP;
constexpr int NB = KW / 32;
static_assert(NB % PD == 0 && NB >= PD, "NB % PD");
static_assert(CAP % 32 == 0, "CAP");
extern __shared__ __align__(16) unsigned char smem_raw[];
float* red = reinterpret_cast<float*>(smem_raw);
float* exs = red + NWARP * NT * 8 * 33;
float* exw = exs + 8 * 32;
float* sxv = exw + 8 * 32;
int* skey = reinterpret_cast<int*>(sxv + CAP * 8);
float* swv = reinterpret_cast<float*>(skey + CAP);

const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
const int cta = blockIdx.x;
if (warp < NWARP) {
const int g = lane >> 2, t = lane & 3;
const uint4* wp = planes + (size_t)(cta * NWARP + warp) * NB * 96 + lane;
const int tk = (g < m) ? g : (m - 1);
int xoff[1] = {tk * K + warp * KW + 8 * t};
float acc[2][NT][4];
#pragma unroll
for (int rt = 0; rt < 2; ++rt)
#pragma unroll
for (int j = 0; j < NT; ++j)
#pragma unroll
for (int q = 0; q < 4; ++q) acc[rt][j][q] = 0.f;
Stage<NT> st[PD];
#pragma unroll
for (int p = 0; p < PD; ++p) load_stage<NT>(st[p], wp, xg, xoff, p);
#pragma unroll 1
for (int b0 = 0; b0 < NB; b0 += PD) {
#pragma unroll
for (int p = 0; p < PD; ++p) {
compute_stage<NT>(acc, st[p], hk);
if (b0 + p + PD < NB) load_stage<NT>(st[p], wp, xg, xoff, b0 + p + PD);
}
}
float* rw = red + warp * (NT * 8 * 33);
#pragma unroll
for (int rt = 0; rt < 2; ++rt) {
const int row0 = rt * 16 + g;
const int tok0 = 2 * t;
rw[tok0 * 33 + row0] = acc[rt][0][0];
rw[(tok0 + 1) * 33 + row0] = acc[rt][0][1];
rw[tok0 * 33 + row0 + 8] = acc[rt][0][2];
rw[(tok0 + 1) * 33 + row0 + 8] = acc[rt][0][3];
}
} else {
for (int i = lane; i < 2 * 8 * 32; i += 32) exs[i] = 0.f;
const int n = cn[cta];
int key[CAP / 32];
float wv[CAP / 32];
#pragma unroll
for (int h = 0; h < CAP / 32; ++h) { key[h] = ck[cta * CAP + h * 32 + lane]; wv[h] = cw[cta * CAP + h * 32 + lane]; }
#pragma unroll
for (int h = 0; h < CAP / 32; ++h) {
const int kk = key[h] & 0xFFFF;
float xv[8];
#pragma unroll
for (int tt = 0; tt < 8; ++tt) xv[tt] = bf2f(__ldg(xg + (size_t)(tt < m ? tt : m - 1) * K + kk));
skey[h * 32 + lane] = key[h];
swv[h * 32 + lane] = wv[h];
#pragma unroll
for (int tt = 0; tt < 8; ++tt) sxv[(h * 32 + lane) * 8 + tt] = xv[tt];
}
__syncwarp();
if (lane < 8) {
for (int e = 0; e < n; ++e) {
const int row = skey[e] >> 16;
const float x = sxv[e * 8 + lane];
exs[lane * 32 + row] += x;
exw[lane * 32 + row] = fmaf(swv[e], x, exw[lane * 32 + row]);
}
}
}
__syncthreads();
if (warp < NWARP) {
const int o = threadIdx.x;
if (o < m * 32) {
const int tok = o >> 5, row = o & 31;
float sum = 0.f;
#pragma unroll
for (int w = 0; w < NWARP; ++w) sum += red[(w * NT * 8 + tok) * 33 + row];
const float r = (sum * sc - wdec * exs[tok * 32 + row]) + exw[tok * 32 + row];
outg[(size_t)tok * N + cta * 32 + row] = f2bf(r);
}
}
}
'''

    GLUE_SRC = r'''#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

// Decode-window re-centering (exact power-of-two bookkeeping, no extra device ops): the host passes scale = 2^(ebase-64) (unchanged).
// The 4-bit exponent code cc = E-ebase is now decoded as E' = 16*A + cc (A = ebase>>4, hk byte = 8*A) instead of 64 + cc, so decoded
// weights are w * 2^-r with r = ebase-16*A in [0,15] (was 2^-(ebase-64), ~2^-44): fp32 MMA products/accumulators stay far from the fp32
// denormal range for tiny |x|. scale becomes 2^r; an escaped slot decodes to 2^(16*A-127) (device: __uint_as_float((hk & 0xff) << 24)).
static inline void lh_params(float& scale, unsigned& hk) {
unsigned sbits; memcpy(&sbits, &scale, 4);
const int eb = (int)((sbits >> 23) & 0xFFu) - 127 + 64;
int A = eb >> 4;
if (A < 1) A = 1;
hk = 0x01010101u * (unsigned)(8 * A);
const unsigned rb = (unsigned)(127 + eb - 16 * A) << 23;
memcpy(&scale, &rb, 4);
}

template <int NT, int NWARP, int K>
static void launch_c(const torch::Tensor& x, const torch::Tensor& planes, const torch::Tensor& eoff,
const torch::Tensor& ek, const torch::Tensor& ew, torch::Tensor& out, int m, int N, float sc,
float wdec) {
constexpr size_t smem = (size_t)NWARP * NT * 8 * 33 * sizeof(float);
unsigned hk; lh_params(sc, hk);
cgemm_kernel<NT, NWARP, K><<<N / 32, NWARP * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
reinterpret_cast<const uint16_t*>(x.data_ptr()), reinterpret_cast<const uint4*>(planes.data_ptr()),
eoff.data_ptr<int>(), ek.data_ptr<int>(), ew.data_ptr<float>(), reinterpret_cast<uint16_t*>(out.data_ptr()), m,
N, sc, wdec, hk);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int NWARP, int K>
static void dispatch_nt(const torch::Tensor& x, const torch::Tensor& planes, const torch::Tensor& eoff,
const torch::Tensor& ek, const torch::Tensor& ew, torch::Tensor& out, int m, int N, float sc,
float wdec) {
if (m <= 8) launch_c<1, NWARP, K>(x, planes, eoff, ek, ew, out, m, N, sc, wdec);
else if (m <= 16) launch_c<2, NWARP, K>(x, planes, eoff, ek, ew, out, m, N, sc, wdec);
else launch_c<4, NWARP, K>(x, planes, eoff, ek, ew, out, m, N, sc, wdec);
}

void cgemm(torch::Tensor x, torch::Tensor planes, torch::Tensor eoff, torch::Tensor ek, torch::Tensor ew,
torch::Tensor out, int64_t K, int64_t N, double sc, double wdec) {
const int m = (int)x.size(0);
TORCH_CHECK(m >= 1 && m <= 32, "cgemm: m must be in 1..32");
const float scf = (float)sc, wdf = (float)wdec;
if (K == 8192) dispatch_nt<16, 8192>(x, planes, eoff, ek, ew, out, m, (int)N, scf, wdf);
else if (K == 4096) dispatch_nt<8, 4096>(x, planes, eoff, ek, ew, out, m, (int)N, scf, wdf);
else if (K == 1024) dispatch_nt<8, 1024>(x, planes, eoff, ek, ew, out, m, (int)N, scf, wdf);
else TORCH_CHECK(false, "cgemm: unsupported K");
}

template <int NT, int NWARP, int K>
static void set_attr() {
constexpr size_t smem = (size_t)NWARP * NT * 8 * 33 * sizeof(float);
cudaFuncSetAttribute(cgemm_kernel<NT, NWARP, K>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
}

void init_attrs() {
set_attr<1, 16, 8192>(); set_attr<2, 16, 8192>(); set_attr<4, 16, 8192>();
set_attr<1, 8, 4096>(); set_attr<2, 8, 4096>(); set_attr<4, 8, 4096>();
set_attr<1, 8, 1024>(); set_attr<2, 8, 1024>(); set_attr<4, 8, 1024>();
}

void pack_c(torch::Tensor W, torch::Tensor planes, int64_t N, int64_t K, int64_t nwarp, int64_t ebase) {
const long long total = (long long)N * K / 32;
const int blocks = (int)((total + 255) / 256);
pack_kernel<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
reinterpret_cast<const uint16_t*>(W.data_ptr()), reinterpret_cast<uint4*>(planes.data_ptr()), (int)N, (int)K,
(int)nwarp, (int)ebase);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void verify_c(torch::Tensor W, torch::Tensor planes, torch::Tensor counters, int64_t N, int64_t K, int64_t nwarp,
int64_t ebase) {
const long long total = (long long)N * K / 32;
const int blocks = (int)((total + 255) / 256);
verify_kernel<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
reinterpret_cast<const uint16_t*>(W.data_ptr()), reinterpret_cast<const uint4*>(planes.data_ptr()), (int)N,
(int)K, (int)nwarp, (int)ebase, counters.data_ptr<int>());
C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int NWARP, int K, int PD, int CAP, int MINB>
static void launch_c2(const torch::Tensor& x, const torch::Tensor& planes, const torch::Tensor& ck,
const torch::Tensor& cw, const torch::Tensor& cn, torch::Tensor& out, int m, int N, float sc,
float wdec) {
constexpr size_t smem = (size_t)NWARP * 8 * 33 * 4 + 2 * 8 * 32 * 4 + CAP * 8 * 4 + CAP * 4 + CAP * 4;
unsigned hk; lh_params(sc, hk);
cgemm2_kernel<NWARP, K, PD, CAP, MINB><<<N / 32, (NWARP + 1) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
reinterpret_cast<const uint16_t*>(x.data_ptr()), reinterpret_cast<const uint4*>(planes.data_ptr()),
ck.data_ptr<int>(), cw.data_ptr<float>(), cn.data_ptr<int>(), reinterpret_cast<uint16_t*>(out.data_ptr()), m, N,
sc, wdec, hk);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cgemm2(torch::Tensor x, torch::Tensor planes, torch::Tensor ck, torch::Tensor cw, torch::Tensor cn,
torch::Tensor out, int64_t N, double sc, double wdec, int64_t cfg) {
const int m = (int)x.size(0);
const int K = (int)x.size(1);
TORCH_CHECK(m >= 1 && m <= 8, "cgemm2: m must be in 1..8");
const float scf = (float)sc, wdf = (float)wdec;
switch (cfg) {
case 0: TORCH_CHECK(K == 1024); launch_c2<8, 1024, 2, 32, 1>(x, planes, ck, cw, cn, out, m, (int)N, scf, wdf); break;
case 1: TORCH_CHECK(K == 8192); launch_c2<16, 8192, 4, 96, 1>(x, planes, ck, cw, cn, out, m, (int)N, scf, wdf); break;
case 2: TORCH_CHECK(K == 8192); launch_c2<16, 8192, 2, 96, 1>(x, planes, ck, cw, cn, out, m, (int)N, scf, wdf); break;
case 3: TORCH_CHECK(K == 8192); launch_c2<8, 8192, 8, 96, 1>(x, planes, ck, cw, cn, out, m, (int)N, scf, wdf); break;
case 4: TORCH_CHECK(K == 8192); launch_c2<8, 8192, 4, 96, 1>(x, planes, ck, cw, cn, out, m, (int)N, scf, wdf); break;
case 5: TORCH_CHECK(K == 1024); launch_c2<8, 1024, 4, 32, 2>(x, planes, ck, cw, cn, out, m, (int)N, scf, wdf); break;
default: TORCH_CHECK(false, "cgemm2: unsupported config");
}
}
'''

    CPP_SRC = r'''
void cgemm(torch::Tensor x, torch::Tensor planes, torch::Tensor eoff, torch::Tensor ek, torch::Tensor ew,
           torch::Tensor out, int64_t K, int64_t N, double sc, double wdec);
void cgemm2(torch::Tensor x, torch::Tensor planes, torch::Tensor ck, torch::Tensor cw, torch::Tensor cn,
            torch::Tensor out, int64_t N, double sc, double wdec, int64_t pd);
void init_attrs();
void pack_c(torch::Tensor W, torch::Tensor planes, int64_t N, int64_t K, int64_t nwarp, int64_t ebase);
void verify_c(torch::Tensor W, torch::Tensor planes, torch::Tensor counters, int64_t N, int64_t K, int64_t nwarp,
              int64_t ebase);
'''

    _ext = load_inline(
        name="cmp_lh",
        cpp_sources=[CPP_SRC],
        cuda_sources=[KERNEL_SRC + GLUE_SRC],
        functions=["cgemm", "cgemm2", "init_attrs", "pack_c", "verify_c"],
        extra_cuda_cflags=["-O3", "-Xptxas", "-v"],
        verbose=True,
    )

    _NWARP = {"pooler": 16, "o": 8}
    _COMPRESSED = ("pooler", "o")
    _CAP = {"pooler": 96, "o": 32}
    _CFG2 = {"pooler": 2, "o": 0}
    _ROUTER_FP32_MAX_TOKENS = 8

    def _compress(w, nwarp):
        w = w.contiguous()
        N, K = w.shape
        dev = w.device
        e = (w.view(torch.int16) >> 7) & 0xFF
        hist = torch.bincount(e.reshape(-1).long(), minlength=256)
        cs = torch.cat([torch.zeros(1, dtype=hist.dtype, device=dev), torch.cumsum(hist, 0)])
        ebs = torch.arange(1, 241, device=dev)
        win = cs[ebs + 16] - cs[ebs + 1]
        ebase = int(ebs[torch.argmax(win)])
        if ebase > 190:
            return None
        planes = torch.empty(N * K * 3 // 2, dtype=torch.uint8, device=dev)
        _ext.pack_c(w, planes, N, K, nwarp, ebase)
        esc = (e < ebase + 1) | (e > ebase + 15)
        idx = torch.nonzero(esc.reshape(-1)).squeeze(1)
        nexc = int(idx.numel())
        rows = idx // K
        counts = torch.bincount(rows, minlength=N)
        eoff = torch.zeros(N + 1, dtype=torch.int32, device=dev)
        eoff[1:] = torch.cumsum(counts, 0).to(torch.int32)
        ek = torch.zeros(max(nexc, 1), dtype=torch.int32, device=dev)
        ew = torch.zeros(max(nexc, 1), dtype=torch.float32, device=dev)
        if nexc:
            ek[:nexc] = (idx % K).to(torch.int32)
            ew[:nexc] = w.reshape(-1)[idx].float()
        counters = torch.zeros(2, dtype=torch.int32, device=dev)
        _ext.verify_c(w, planes, counters, N, K, nwarp, ebase)
        c = [int(counters[0]), int(counters[1])]
        assert c[0] == 0 and c[1] == nexc, f"lossless repack check failed: {c} vs {nexc} exceptions"
        return {"planes": planes, "eoff": eoff, "ek": ek, "ew": ew, "N": N, "K": K,
                "sc": float(2.0 ** (ebase - 64)), "wdec": float(2.0 ** (ebase - 127)), "ebase": ebase, "nexc": nexc}

    def _cta_lists(comp, CAP2=32):
        N = comp["N"]
        ncta = N // 32
        dev = comp["planes"].device
        nexc = comp["nexc"]
        ck = torch.zeros(ncta * CAP2, dtype=torch.int32, device=dev)
        cw = torch.zeros(ncta * CAP2, dtype=torch.float32, device=dev)
        cn = torch.zeros(ncta, dtype=torch.int32, device=dev)
        ok = True
        if nexc:
            eoff = comp["eoff"].long()
            rows = torch.repeat_interleave(torch.arange(N, device=dev), eoff[1:] - eoff[:-1])
            cta = rows // 32
            cnt = torch.bincount(cta, minlength=ncta)
            ok = int(cnt.max()) <= CAP2
            if ok:
                start = cnt.cumsum(0) - cnt
                pos = torch.arange(nexc, device=dev) - start[cta]
                ck[cta * CAP2 + pos] = (((rows % 32) << 16) | comp["ek"][:nexc].long()).to(torch.int32)
                cw[cta * CAP2 + pos] = comp["ew"][:nexc]
                cn = cnt.to(torch.int32)
        comp["ck"], comp["cw"], comp["cn"], comp["lists_ok"], comp["cap"] = ck, cw, cn, ok, CAP2

    def prepare(weights):
        state = {name: w.contiguous() for name, w in weights.items()}
        router = weights["router"]
        hi = router.to(torch.bfloat16)
        lo = (router - hi.float()).to(torch.bfloat16)
        state["router_hi_t"] = hi.t().contiguous()
        state["router_lo_t"] = lo.t().contiguous()
        _ext.init_attrs()
        for name in _COMPRESSED:
            state["c_" + name] = _compress(weights[name], _NWARP[name])
        for name in _COMPRESSED:
            if state["c_" + name] is not None:
                _cta_lists(state["c_" + name], _CAP[name])
        return state

    def _use_compressed(layer, m):
        if layer == "pooler":
            return m <= 32
        if layer == "unpooler":
            return m <= 16
        if layer == "o":
            return m <= 8
        return False

    def kernel_fn(data, state):
        x, cfg = data["x"], data["config"]
        layer, n = cfg["layer"], cfg["n"]
        m = x.shape[0]
        if layer == "router":
            if m <= _ROUTER_FP32_MAX_TOKENS:
                return F.linear(x.float(), state["router"])
            acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
            acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
            return acc
        comp = state.get("c_" + layer)
        if comp is not None and n == comp["N"] and _use_compressed(layer, m):
            if not x.is_contiguous() or x.data_ptr() % 16 != 0:
                x = x.clone(memory_format=torch.contiguous_format)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            if m <= 8 and comp["lists_ok"]:
                _ext.cgemm2(x, comp["planes"], comp["ck"], comp["cw"], comp["cn"], out, comp["N"], comp["sc"], comp["wdec"], _CFG2[layer])
                return out
            _ext.cgemm(x, comp["planes"], comp["eoff"], comp["ek"], comp["ew"], out, comp["K"], comp["N"],
                       comp["sc"], comp["wdec"])
            return out
        return x @ state[layer][:n].T
    return {"prepare": prepare, "kernel_fn": kernel_fn}

def _make_rw():

    import os

    import torch
    from torch.utils.cpp_extension import load_inline

    os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
    KDIM = 8192

    _CUDA_SRC = r'''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <stdint.h>
#include <algorithm>

#define NROWS 256
#define KDIM 8192

__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(unsigned long long* b, unsigned cnt) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(cnt) : "memory");
}
__device__ __forceinline__ void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void mbar_expect_tx(unsigned long long* b, unsigned bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(unsigned long long* b, unsigned parity) {
asm volatile(
"{\n.reg .pred P1;\n.reg .u32 cnt;\nmov.u32 cnt, 0;\n"
"WAIT_LOOP:\n"
"mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
"@P1 bra WAIT_DONE;\n"
"add.u32 cnt, cnt, 1;\n"
"setp.gt.u32 P1, cnt, 4000000;\n"
"@P1 trap;\n"
"bra WAIT_LOOP;\n"
"WAIT_DONE:\n}\n" :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_load(unsigned dst, const CUtensorMap* map, unsigned long long* bar, int c0, int c1) {
asm volatile(
"cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
:: "r"(dst), "l"((unsigned long long)map), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void bulk_g2s(unsigned dst, const void* src, unsigned bytes, unsigned long long* bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(dst), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void prefetch_tmap(const CUtensorMap* map) {
asm volatile("prefetch.tensormap [%0];" :: "l"((unsigned long long)map) : "memory");
}
__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {
unsigned v;
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
return v;
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ unsigned long long make_desc(unsigned smem_addr) {
unsigned long long d = 0;
d |= (unsigned long long)((smem_addr & 0x3FFFFu) >> 4);
d |= (unsigned long long)1 << 16;
d |= (unsigned long long)(1024 >> 4) << 32;
d |= (unsigned long long)1 << 62;
return d;
}
template <int N> struct WgOp;
template <> struct WgOp<32> {
static __device__ __forceinline__ void run(float* d, uint4 a, unsigned long long desc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1));
}
};

template <> struct WgOp<64> {
static __device__ __forceinline__ void run(float* d, uint4 a, unsigned long long desc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1));
}
};

template <> struct WgOp<128> {
static __device__ __forceinline__ void run(float* d, uint4 a, unsigned long long desc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1));
}
};

template <> struct WgOp<256> {
static __device__ __forceinline__ void run(float* d, uint4 a, unsigned long long desc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
"wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1));
}
};

__device__ __forceinline__ void mbar_arrive(unsigned long long* b) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void red_release_add(unsigned* p, unsigned v) {
asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned ld_relaxed(const unsigned* p) {
unsigned v;
asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
return v;
}

template <int TB, int KSZ>
__global__ void __launch_bounds__(256, 1)
router_tma(const __grid_constant__ CUtensorMap tmX, const uint4* __restrict__ Wp2, float* __restrict__ out,
float* __restrict__ scratch, unsigned* __restrict__ cnt, int cnt_off, int m) {
constexpr int S = KDIM / KSZ;
constexpr int KWK = KSZ / 2;
constexpr int NST = KWK / 64;
constexpr int R = NST < 3 ? NST : 3;
constexpr int NT8 = TB / 8;
constexpr int Nt = 64;
constexpr int RQ = S / NT8;
constexpr int PR = Nt / RQ;
constexpr int XB = TB * 128;
constexpr int W_STAGE = 32768;
constexpr int X_STAGE = 2 * XB;
static_assert(RQ * NT8 == S, "owner mapping");
extern __shared__ unsigned char smem_raw[];

const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int g = lane >> 2, t = lane & 3;
const int rt = warp & 3, kq = warp >> 2;
const int tn = blockIdx.x / S, slice = blockIdx.x % S, ty = blockIdx.y;
const int tok0 = ty * TB;
const int tile = tn * gridDim.y + ty;

const unsigned smem_base = ((unsigned)__cvta_generic_to_shared(smem_raw) + 1023u) & ~1023u;
unsigned char* smem = smem_raw + (smem_base - (unsigned)__cvta_generic_to_shared(smem_raw));
unsigned long long* full = reinterpret_cast<unsigned long long*>(smem + R * (W_STAGE + X_STAGE));
unsigned long long* empty = full + R;

unsigned arrive_target = 0;
if (tid == 32) prefetch_tmap(&tmX);
if (tid == 0) {
#pragma unroll
for (int s = 0; s < R; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 8); }
fence_barrier_init();
}
__syncthreads();
const uint4* wsrc = Wp2 + (size_t)(tn * S + slice) * NST * (W_STAGE / 16);
if (tid == 0) {
#pragma unroll
for (int s = 0; s < R; ++s) {
mbar_expect_tx(&full[s], W_STAGE + X_STAGE);
#pragma unroll
for (int q = 0; q < 2; ++q)
tma_load(smem_base + R * W_STAGE + s * X_STAGE + q * XB, &tmX, &full[s], slice * KSZ + q * KWK + s * 64, tok0);
bulk_g2s(smem_base + s * W_STAGE, wsrc + (size_t)s * (W_STAGE / 16), W_STAGE, &full[s]);
}

const unsigned base = ld_relaxed(&cnt[cnt_off + tile]);
arrive_target = (base / S + 1u) * S;
}

float acc[NT8 * 4];
#pragma unroll
for (int i = 0; i < NT8 * 4; ++i) acc[i] = 0.f;

#pragma unroll
for (int p = 0; p < NST; ++p) {
const int s = p % R;
mbar_wait(&full[s], (p / R) & 1);
uint4 A[4][2];
const unsigned char* wsm = smem + s * W_STAGE + (kq * 4 + rt) * 4096 + lane * 16;
#pragma unroll
for (int step = 0; step < 4; ++step)
#pragma unroll
for (int pp = 0; pp < 2; ++pp) A[step][pp] = *reinterpret_cast<const uint4*>(wsm + (step * 2 + pp) * 512);
wg_fence();
const unsigned long long desc0 = make_desc(smem_base + R * W_STAGE + s * X_STAGE + kq * XB);
#pragma unroll
for (int step = 0; step < 4; ++step) {
const unsigned long long desc = desc0 + 2ull * step;
WgOp<TB>::run(acc, A[step][0], desc);
WgOp<TB>::run(acc, A[step][1], desc);
}
wg_commit();
if (p + R < NST) {
wg_wait<0>();
if (lane == 0) mbar_arrive(&empty[s]);
if (tid == 0) {

mbar_wait(&empty[s], (p / R) & 1);
const int pn = p + R;
mbar_expect_tx(&full[s], W_STAGE + X_STAGE);
bulk_g2s(smem_base + s * W_STAGE, wsrc + (size_t)pn * (W_STAGE / 16), W_STAGE, &full[s]);
#pragma unroll
for (int q = 0; q < 2; ++q)
tma_load(smem_base + R * W_STAGE + s * X_STAGE + q * XB, &tmX, &full[s], slice * KSZ + q * KWK + pn * 64, tok0);
}
}
}
wg_wait<0>();
#pragma unroll
for (int i = 0; i < NT8 * 4; ++i) asm volatile("" : "+f"(acc[i]) :: "memory");

__syncthreads();
constexpr int HJ = NT8 / 2;
float4* E = reinterpret_cast<float4*>(smem);
if (kq == 0) {
#pragma unroll
for (int jj = 0; jj < HJ; ++jj) {
const int j = HJ + jj;
E[((0 * 4 + rt) * HJ + jj) * 32 + lane] = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
}
} else {
#pragma unroll
for (int jj = 0; jj < HJ; ++jj) {
const int j = jj;
E[((1 * 4 + rt) * HJ + jj) * 32 + lane] = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
}
}
__syncthreads();
{
float kept[HJ][4];
if (kq == 0) {
#pragma unroll
for (int jj = 0; jj < HJ; ++jj) {
const float4 v = E[((1 * 4 + rt) * HJ + jj) * 32 + lane];
kept[jj][0] = acc[4 * jj] + v.x; kept[jj][1] = acc[4 * jj + 1] + v.y;
kept[jj][2] = acc[4 * jj + 2] + v.z; kept[jj][3] = acc[4 * jj + 3] + v.w;
}
} else {
#pragma unroll
for (int jj = 0; jj < HJ; ++jj) {
const float4 v = E[((0 * 4 + rt) * HJ + jj) * 32 + lane];
const int j = HJ + jj;
kept[jj][0] = acc[4 * j] + v.x; kept[jj][1] = acc[4 * j + 1] + v.y;
kept[jj][2] = acc[4 * j + 2] + v.z; kept[jj][3] = acc[4 * j + 3] + v.w;
}
}
const int row = rt * 16 + g;
const int rq = row / PR, rin = row % PR;
#pragma unroll
for (int jj = 0; jj < HJ; ++jj) {
const int j = kq * HJ + jj;
float* dst = scratch + ((((size_t)tile * NT8 + j) * RQ + rq) * S + slice) * (PR * 8) + rin * 8 + 2 * t;
*reinterpret_cast<float2*>(dst) = make_float2(kept[jj][0], kept[jj][1]);
*reinterpret_cast<float2*>(dst + 64) = make_float2(kept[jj][2], kept[jj][3]);
}
}
__syncthreads();
if (tid == 0) {
red_release_add(&cnt[cnt_off + tile], 1u);
unsigned spins = 0;
while (ld_acquire(&cnt[cnt_off + tile]) < arrive_target) {
if (++spins > (1u << 26)) __trap();
}
}
__syncthreads();

{
constexpr int FQ = PR * 2;
constexpr int GH = 256 / FQ;
const int jo = slice / RQ, rqo = slice % RQ;
const int f = tid % FQ, hh = tid / FQ;
const float* pbase = scratch + ((((size_t)tile * NT8 + jo) * RQ + rqo) * S) * (PR * 8) + f * 4;
float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
float4 v[S / GH];
#pragma unroll
for (int i = 0; i < S / GH; ++i) v[i] = __ldcg(reinterpret_cast<const float4*>(pbase + (size_t)(hh + GH * i) * (PR * 8)));
#pragma unroll
for (int i = 0; i < S / GH; ++i) { sum.x += v[i].x; sum.y += v[i].y; sum.z += v[i].z; sum.w += v[i].w; }
float4* sm = reinterpret_cast<float4*>(smem);
sm[hh * FQ + f] = sum;
__syncthreads();
if (hh == 0) {
#pragma unroll
for (int q = 1; q < GH; ++q) {
const float4 w4 = sm[q * FQ + f];
sum.x += w4.x; sum.y += w4.y; sum.z += w4.z; sum.w += w4.w;
}
const int row = f >> 1, tk4 = (f & 1) * 4;
const int nb = tn * Nt + rqo * PR + row;
const float vals[4] = {sum.x, sum.y, sum.z, sum.w};
#pragma unroll
for (int c = 0; c < 4; ++c) {
const int tok = tok0 + jo * 8 + tk4 + c;
if (tok < m) out[(size_t)tok * NROWS + nb] = vals[c];
}
}
}
}

typedef CUresult (*EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncodeFn get_encode() {
static EncodeFn fn = nullptr;
if (!fn) {
void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
if (!h) h = dlopen("libcuda.so.1", RTLD_LAZY);
TORCH_CHECK(h != nullptr, "cannot dlopen libcuda.so.1");
fn = (EncodeFn)dlsym(h, "cuTensorMapEncodeTiled");
TORCH_CHECK(fn != nullptr, "cannot find cuTensorMapEncodeTiled");
}
return fn;
}

template <int TB, int KSZ>
static void launch_tma(const at::Tensor& Wp2, const at::Tensor& x, at::Tensor& out, at::Tensor& scratch, at::Tensor& cnt,
int cnt_off) {
constexpr int S = KDIM / KSZ, NST = KSZ / 128, R = NST < 3 ? NST : 3;
constexpr int SMEM = R * (32768 + 2 * TB * 128) + 1024 + 64;
const int m = (int)x.size(0);
const int ntb = (m + TB - 1) / TB;
TORCH_CHECK(scratch.numel() >= 4LL * ntb * TB * S * 64, "router scratch too small");
TORCH_CHECK(cnt.numel() >= cnt_off + 8, "router counters too small");
CUtensorMap tm;
cuuint64_t dims[2] = {(cuuint64_t)KDIM, (cuuint64_t)m};
cuuint64_t strides[1] = {(cuuint64_t)KDIM * 2};
cuuint32_t box[2] = {64, (cuuint32_t)TB};
cuuint32_t es[2] = {1, 1};
CUresult r = get_encode()(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, es,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
static bool init = false;
if (!init) {
cudaFuncSetAttribute((const void*)router_tma<TB, KSZ>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
init = true;
}
dim3 grid(4 * S, ntb);
TORCH_CHECK(grid.x * grid.y == 128, "router grid must have 128 co-resident CTAs");
router_tma<TB, KSZ><<<grid, 256, SMEM, at::cuda::getCurrentCUDAStream()>>>(
tm, reinterpret_cast<const uint4*>(Wp2.data_ptr()), reinterpret_cast<float*>(out.data_ptr()),
reinterpret_cast<float*>(scratch.data_ptr()), reinterpret_cast<unsigned*>(cnt.data_ptr()), cnt_off, m);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void router_big(torch::Tensor Wp256, torch::Tensor Wp512, torch::Tensor x, torch::Tensor out, torch::Tensor scratch,
torch::Tensor cnt, int64_t cfg) {
const int m = (int)x.size(0);
TORCH_CHECK(m >= 1 && m <= 256, "router_big: m must be in 1..256");
if (cfg < 0) cfg = (m <= 64) ? 0 : (m <= 128) ? 3 : 2;

if (cfg == 0) launch_tma<64, 256>(Wp256, x, out, scratch, cnt, 0);
else if (cfg == 2) launch_tma<128, 512>(Wp512, x, out, scratch, cnt, 16);
else if (cfg == 3) launch_tma<64, 512>(Wp512, x, out, scratch, cnt, 24);
else TORCH_CHECK(false, "router_big: unsupported config");
}

template <int TB, int KSZ>
static int tma_blocks_per_sm() {
constexpr int NST = KSZ / 128, R = NST < 3 ? NST : 3;
constexpr int SMEM = R * (32768 + 2 * TB * 128) + 1024 + 64;
cudaFuncSetAttribute((const void*)router_tma<TB, KSZ>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
int nb = 0;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)router_tma<TB, KSZ>, 256, SMEM);
return nb;
}
int64_t rw_capacity() {
int dev = 0, nsm = 0;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
int nb = tma_blocks_per_sm<64, 256>();
nb = std::min(nb, tma_blocks_per_sm<64, 512>());
nb = std::min(nb, tma_blocks_per_sm<128, 512>());
return (int64_t)nsm * nb;
}
'''

    _CPP_SRC = """
void router_big(torch::Tensor Wp256, torch::Tensor Wp512, torch::Tensor x, torch::Tensor out, torch::Tensor scratch, torch::Tensor cnt, int64_t cfg);
int64_t rw_capacity();
"""

    _mod = load_inline(
        name="router2c_tma_ext_v2",
        cpp_sources=_CPP_SRC,
        cuda_sources=_CUDA_SRC,
        functions=["router_big", "rw_capacity"],
        extra_cuda_cflags=["-O3", "-std=c++20"],
        verbose=False,
    )

    def _pack_wg2(W, KSZ):
        dev = W.device
        KWK = KSZ // 2
        NP = KWK // 64
        SL = 8192 // KSZ
        hi = W.to(torch.bfloat16)
        lo = (W - hi.float()).to(torch.bfloat16)
        S2 = torch.stack([hi, lo])

        def ar(n, shape):
            return torch.arange(n, device=dev).view(shape)

        tn = ar(4, (4, 1, 1, 1, 1, 1, 1, 1, 1))
        sl = ar(SL, (1, SL, 1, 1, 1, 1, 1, 1, 1))
        s = ar(NP, (1, 1, NP, 1, 1, 1, 1, 1, 1))
        kq = ar(2, (1, 1, 1, 2, 1, 1, 1, 1, 1))
        rt = ar(4, (1, 1, 1, 1, 4, 1, 1, 1, 1))
        step = ar(4, (1, 1, 1, 1, 1, 4, 1, 1, 1))
        part = ar(2, (1, 1, 1, 1, 1, 1, 2, 1, 1))
        lane = ar(32, (1, 1, 1, 1, 1, 1, 1, 32, 1))
        e8 = ar(8, (1, 1, 1, 1, 1, 1, 1, 1, 8))
        g = lane // 4
        t = lane % 4
        r = e8 // 2
        e = e8 % 2
        n = tn * 64 + rt * 16 + g + 8 * (r % 2)
        k = sl * KSZ + kq * KWK + (s * 4 + step) * 16 + 2 * t + e + 8 * (r // 2)
        return S2[part, n, k].contiguous()

    def prepare(weights):
        state = dict(weights)
        Wr = weights["router"]
        cap = int(_mod.rw_capacity())
        if cap < 128:
            raise RuntimeError("router rw kernel needs 128 co-resident CTAs (1 CTA/SM), this GPU holds %d" % cap)
        state["router_w"] = Wr
        state["router_pk256"] = _pack_wg2(Wr, 256)
        state["router_pk512"] = _pack_wg2(Wr, 512)
        state["router_scratch"] = torch.zeros(1 << 20, dtype=torch.float32, device=Wr.device)
        state["router_cnt"] = torch.zeros(64, dtype=torch.int32, device=Wr.device)
        hi = Wr.to(torch.bfloat16)
        lo = (Wr - hi.float()).to(torch.bfloat16)
        state["router_hi_t"] = hi.t().contiguous()
        state["router_lo_t"] = lo.t().contiguous()
        print("[prepare] rw: router m=33..256 -> custom wgmma kernel (no data-dependent route); m>256 -> library (torch.mm hi/lo bf16 pair, fp32 accumulate)", flush=True)
        return state

    def kernel_fn(data, state):
        x = data["x"]
        cfg = data["config"]
        layer = cfg["layer"]
        if layer != "router":
            return x @ state[layer][: cfg["n"]].T
        m = x.shape[0]
        if not x.is_contiguous() or x.data_ptr() % 16 != 0:
            x = x.clone(memory_format=torch.contiguous_format)
        if m <= 256 and x.is_contiguous():
            out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
            _mod.router_big(state["router_pk256"], state["router_pk512"], x, out, state["router_scratch"], state["router_cnt"], -1)
            return out
        acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
        return acc
    return {"prepare": prepare, "kernel_fn": kernel_fn}

def _make_router_big():

    import os

    import torch
    from torch.utils.cpp_extension import load_inline

    os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"

    _CUDA_SRC = r'''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <stdint.h>

#define KDIM 8192
#define TB 128
#define NT8 (TB / 16)
#define NS 6
#define SLOT 32768
#define XB (TB * 128)
#define WH 16384
#define LA 3

__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(unsigned long long* b, unsigned cnt) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(cnt) : "memory");
}
__device__ __forceinline__ void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void mbar_expect_tx(unsigned long long* b, unsigned bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(unsigned long long* b, unsigned parity) {
asm volatile(
"{\n.reg .pred P1;\n.reg .u32 cnt;\nmov.u32 cnt, 0;\n"
"WAIT_LOOP:\n"
"mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
"@P1 bra WAIT_DONE;\n"
"add.u32 cnt, cnt, 1;\n"
"setp.gt.u32 P1, cnt, 4000000;\n"
"@P1 trap;\n"
"bra WAIT_LOOP;\n"
"WAIT_DONE:\n}\n" :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive(unsigned long long* b) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void tma_load(unsigned dst, const CUtensorMap* map, unsigned long long* bar, int c0, int c1) {
asm volatile(
"cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
:: "r"(dst), "l"((unsigned long long)map), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void bulk_g2s(unsigned dst, const void* src, unsigned bytes, unsigned long long* bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(dst), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void prefetch_tmap(const CUtensorMap* map) {
asm volatile("prefetch.tensormap [%0];" :: "l"((unsigned long long)map) : "memory");
}
__device__ __forceinline__ unsigned ld_relaxed(const unsigned* p) {
unsigned v;
asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
return v;
}
__device__ __forceinline__ unsigned atom_add_relaxed(unsigned* p, unsigned v) {
unsigned old;
asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
return old;
}
__device__ __forceinline__ void st_release(unsigned* p, unsigned v) {
asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void red_v4(float* p, float4 v) { asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ unsigned long long make_desc(unsigned smem_addr) {
unsigned long long d = 0;
d |= (unsigned long long)((smem_addr & 0x3FFFFu) >> 4);
d |= (unsigned long long)1 << 16;
d |= (unsigned long long)(1024 >> 4) << 32;
d |= (unsigned long long)1 << 62;
return d;
}
template <int N> struct WgOp;
template <> struct WgOp<64> {
static __device__ __forceinline__ void run(float* d, uint4 a, unsigned long long desc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1));
}
};

__device__ __forceinline__ void bulk_prefetch(const void* src, unsigned bytes) {
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(bytes) : "memory");
}
template <> struct WgOp<128> {
static __device__ __forceinline__ void run(float* d, uint4 a, unsigned long long desc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1));
}
};

#define RB2_TBN 64
#define RB2_NBLK 8
#define RB2_WBLK 16384
#define RB2_XBLK (RB2_TBN * 128)
#define RB2_SLOT 24576
#define RB2_NSLOT 8
#define RB2_HS 16
#define RB2_NZCTA 4
#define RB4_TBN 128
#define RB4_NBLK 8
#define RB4_WBLK 16384
#define RB4_XBLK (RB4_TBN * 128)
#define RB4_SLOT 32768
#define RB4_NSLOT 6
#define RB4_HS 16
#define RB4_NZCTA 4
typedef CUresult (*EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncodeFn get_encode() {
static EncodeFn fn = nullptr;
if (!fn) {
void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
if (!h) h = dlopen("libcuda.so.1", RTLD_LAZY);
TORCH_CHECK(h != nullptr, "cannot dlopen libcuda.so.1");
fn = (EncodeFn)dlsym(h, "cuTensorMapEncodeTiled");
TORCH_CHECK(fn != nullptr, "cannot find cuTensorMapEncodeTiled");
}
return fn;
}

static const int RB2_SMEM_BYTES = RB2_NSLOT * RB2_SLOT + 1024 + 256;

static const int RB4_SMEM_BYTES = RB4_NSLOT * RB4_SLOT + 32768 + 1024 + 512;




// ======================================================================================================
// rbl: router_big kernels rb2v (m=128) and rb4v (m=256).  (The older rb2 / rb4 kernels they were derived from were removed from this file.)
// Differences to rb2 / rb4 (the math, the MMA loop, the K-interleave exchange and the tile layout are the same):
//  (1) warp 9 (zero-fill ticket / flag / TMA-reduce issuer) issues its ticket atomic at CTA entry, before the CTA start barrier, and uses the result after it;
//  (2) the leader (ticket % 16 == 0) releases the flag with ONE st.release after its zero stores (no extra fence.acq_rel.gpu);
//  (2b) fenceaudit (rb2v only): the followers poll the flag with ld.acquire.gpu (instead of ld.relaxed + fence.acq_rel.gpu, which waits for every TMA load in flight on the SM) and
//      order the generic-proxy zero-fill before the TMA reduce with fence.proxy.async.global (instead of the all-space fence.proxy.async);
//  (3) the two consumer warpgroups do not wait for the flag: after staging their half of the tile they arrive on a per-WG mbarrier
//      and warp 9 (which already saw the flag and executed fence.acq_rel.gpu + fence.proxy.async) issues the four TMA reduce-adds;
//  (4) the counters of a tile sit in their own 32-byte sector of the 64-int scratch (word 8*tile = ticket counter, 8*tile+1 = flag);
//  (5) rb2v only: rb4-style lean prologue (barrier init + issue of the first two blocks by the producer thread before the CTA barrier),
//      W bulk copy issued before the x TMA.
// SR = 0: same counter semantics as rb2 / rb4 (monotonic ticket counter, flag value = group base + 1, never reset).
// SR = 1: self-resetting: the ticket counter is atom.inc with wrap 15 (returns to 0 after every group of 16), the leader sets the flag to 16,
//         every CTA decrements it after it has seen it, so tcnt and flag are back at 0 when the call ends.
// ======================================================================================================
__device__ __forceinline__ unsigned rbv_atom_inc15(unsigned* p) {
unsigned o;
asm volatile("atom.relaxed.gpu.global.inc.u32 %0, [%1], 15;" : "=r"(o) : "l"(p) : "memory");
return o;
}
__device__ __forceinline__ void rbv_red_dec(unsigned* p) {
asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(0xFFFFFFFFu) : "memory");
}
// non-aligned CTA barrier for the epilogue handshake of the two consumer warpgroups (two different call sites, one per warpgroup)
__device__ __forceinline__ void rbv_bar_sync_na(int id, int n) { asm volatile("barrier.cta.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

__device__ __forceinline__ unsigned rbv_ld_acquire(const unsigned* p) {
unsigned v;
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
return v;
}

__device__ __forceinline__ void rbw_delay(long long t0, int cyc) {
if (cyc > 40000) cyc = 40000;
while ((int)(clock64() - t0) < cyc) { }
}

template <int SR>
__global__ void __launch_bounds__(320, 1)
rb2v_kernel(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmO, const uint4* __restrict__ Wp,
float* __restrict__ out, unsigned* __restrict__ cnt, int wv, int dly) {
extern __shared__ unsigned char smem_raw[];
const long long t_entry = clock64();
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int g = lane >> 2, t = lane & 3;
const int rt = warp & 3, kq = (warp >> 2) & 1;
const int bid = blockIdx.x;
const int th = bid & 1;
const int tn = (bid >> 1) & 3;
const int slice = bid >> 3;
const int wave = (slice * wv) >> 4;
const int tok0 = th * RB2_TBN;
const uint4* wsrc2 = Wp + (size_t)(tn * 128 + slice * RB2_NBLK) * (RB2_WBLK / 16);
const unsigned smem_base = ((unsigned)__cvta_generic_to_shared(smem_raw) + 1023u) & ~1023u;
unsigned char* smem = smem_raw + (smem_base - (unsigned)__cvta_generic_to_shared(smem_raw));
unsigned long long* full = reinterpret_cast<unsigned long long*>(smem + RB2_NSLOT * RB2_SLOT);
unsigned long long* tready = full + RB2_NSLOT;
auto issue2 = [&](const int b) {
mbar_expect_tx(&full[b], RB2_WBLK + RB2_XBLK);
bulk_g2s(smem_base + b * RB2_SLOT, wsrc2 + (size_t)b * (RB2_WBLK / 16), RB2_WBLK, &full[b]);
tma_load(smem_base + b * RB2_SLOT + RB2_WBLK, &tmX, &full[b], slice * (RB2_NBLK * 64) + b * 64, tok0);
};

unsigned ticket_reg = 0;
if (warp == 9 && lane == 0) ticket_reg = SR ? rbv_atom_inc15(cnt + (th * 4 + tn) * 8) : atom_add_relaxed(cnt + (th * 4 + tn) * 8, 1u);
if (tid == 32) { prefetch_tmap(&tmX); prefetch_tmap(&tmO); }
if (tid == 256) {
mbar_init(&full[0], 1);
mbar_init(&full[1], 1);
fence_barrier_init();
if (wave == 0) { issue2(0); issue2(1); }
}
if (tid == 0) {
#pragma unroll
for (int s = 2; s < RB2_NSLOT; ++s) mbar_init(&full[s], 1);
mbar_init(tready, 4);
mbar_init(tready + 1, 4);
fence_barrier_init();
}
__syncthreads();
if (warp == 9) {
const int htile = th * 4 + tn;
unsigned* tcnt = cnt + htile * 8;
unsigned* tflag = cnt + htile * 8 + 1;
unsigned ticket = 0;
ticket = __shfl_sync(0xffffffffu, ticket_reg, 0);
const unsigned base = SR ? 0u : (ticket - ticket % (unsigned)RB2_HS);
if (ticket == base) {
for (int idx = lane; idx < RB2_TBN * 16; idx += 32) {
const int row = tok0 + idx / 16;
*reinterpret_cast<float4*>(out + (size_t)row * 256 + tn * 64 + (idx % 16) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
}
__syncwarp();
if (lane == 0) st_release(tflag, SR ? (unsigned)RB2_HS : base + 1u);
}
if (lane != 0) return;
if (lane == 0) {
unsigned spins = 0;
if (SR) {
while (rbv_ld_acquire(tflag) == 0u) {
__nanosleep(64);
if (++spins > (1u << 26)) __trap();
}
} else {
while ((int)(ld_relaxed(tflag) - (base + 1u)) < 0) {
__nanosleep(64);
if (++spins > (1u << 26)) __trap();
}
asm volatile("fence.acq_rel.gpu;" ::: "memory");
}
if (SR) rbv_red_dec(tflag);
asm volatile("fence.proxy.async.global;" ::: "memory");
}
if (lane == 0) {
#pragma unroll
for (int kq2 = 0; kq2 < 2; ++kq2) {
mbar_wait(tready + kq2, 0);
#pragma unroll
for (int h = 0; h < 2; ++h)
asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
:: "l"((unsigned long long)&tmO), "r"(tn * 64 + h * 32), "r"(tok0 + 32 * kq2), "r"(smem_u32(smem + (2 + kq2) * RB2_SLOT) + h * (32 * 128)) : "memory");
}
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}
return;
}

if (warp == 8) {
if (lane == 0) {
if (wave > 0) { rbw_delay(t_entry, wave * dly); issue2(0); issue2(1); }
#pragma unroll 1
for (int b = 2; b < RB2_NBLK; ++b) {
if (b >= 5) mbar_wait(&full[b - 5], 0);
issue2(b);
}
}
return;
}

float acc[32];
#pragma unroll
for (int i = 0; i < 32; ++i) acc[i] = 0.f;
uint4 A0[4][2], A1[4][2];
auto do_block = [&](const int j, uint4 (&A)[4][2]) {
const int b = kq + 2 * j;
mbar_wait(&full[b], 0);
if (j >= 2) wg_wait<1>();
const unsigned char* wsm = smem + b * RB2_SLOT + rt * 4096 + lane * 16;
#pragma unroll
for (int step = 0; step < 4; ++step)
#pragma unroll
for (int pp = 0; pp < 2; ++pp) A[step][pp] = *reinterpret_cast<const uint4*>(wsm + (step * 2 + pp) * 512);
wg_fence();
const unsigned long long desc0 = make_desc(smem_base + b * RB2_SLOT + RB2_WBLK);
#pragma unroll
for (int step = 0; step < 4; ++step) {
const unsigned long long desc = desc0 + 2ull * step;
WgOp<64>::run(acc, A[step][0], desc);
WgOp<64>::run(acc, A[step][1], desc);
}
wg_commit();
};
do_block(0, A0);
do_block(1, A1);
do_block(2, A0);
do_block(3, A1);
wg_wait<0>();

auto epilogue = [&](auto KQC) {
constexpr int KQ = decltype(KQC)::value;
{
const int tw = tid & 127;
float4* dump = reinterpret_cast<float4*>(smem + KQ * RB2_SLOT);
#pragma unroll
for (int jj = 0; jj < 4; ++jj) {
const int j = 4 * (1 - KQ) + jj;
dump[jj * 128 + tw] = make_float4(acc[4 * j + 0], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
}
rbv_bar_sync_na(2, 256);
const float4* peer = reinterpret_cast<const float4*>(smem + (1 - KQ) * RB2_SLOT);
#pragma unroll
for (int jj = 0; jj < 4; ++jj) {
const int j = 4 * KQ + jj;
const float4 v = peer[jj * 128 + tw];
acc[4 * j + 0] += v.x; acc[4 * j + 1] += v.y; acc[4 * j + 2] += v.z; acc[4 * j + 3] += v.w;
}
}
unsigned char* tile = smem + (KQ + 2) * RB2_SLOT;
#pragma unroll
for (int jj = 0; jj < 4; ++jj) {
const int j = 4 * KQ + jj;
#pragma unroll
for (int c0 = 0; c0 < 2; ++c0)
#pragma unroll
for (int h = 0; h < 2; ++h) {
const int tok = 8 * jj + 2 * t + c0;
const int n = 16 * rt + g + 8 * h;
const int half = n >> 5, nn = n & 31;
const int off = half * (32 * 128) + tok * 128 + ((((nn >> 2) ^ (tok & 7))) << 4) + ((nn & 3) << 2);
*reinterpret_cast<float*>(tile + off) = acc[4 * j + c0 + 2 * h];
}
}
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncwarp();
if (lane == 0) mbar_arrive(tready + KQ);
};
if (kq == 0) epilogue(std::integral_constant<int, 0>()); else epilogue(std::integral_constant<int, 1>());
}

template <int SR>
__global__ void __launch_bounds__(320, 1)
rb4v_kernel(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmO, const uint4* __restrict__ Wp,
float* __restrict__ out, unsigned* __restrict__ cnt, int wv, int dly) {
extern __shared__ unsigned char smem_raw[];
const long long t_entry = clock64();
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int g = lane >> 2, t = lane & 3;
const int rt = warp & 3, kq = (warp >> 2) & 1;
const int bid = blockIdx.x;
const int th = bid & 1;
const int tn = (bid >> 1) & 3;
const int slice = bid >> 3;
const int wave = (slice * wv) >> 4;
const int tok0 = th * RB4_TBN;
const unsigned smem_base = ((unsigned)__cvta_generic_to_shared(smem_raw) + 1023u) & ~1023u;
unsigned char* smem = smem_raw + (smem_base - (unsigned)__cvta_generic_to_shared(smem_raw));
unsigned char* dbuf = smem + RB4_NSLOT * RB4_SLOT;
unsigned long long* full = reinterpret_cast<unsigned long long*>(smem + RB4_NSLOT * RB4_SLOT + 32768);
unsigned long long* empty = full + RB4_NSLOT;
unsigned long long* tready = empty + RB4_NSLOT;
const uint4* wblk0 = Wp + (size_t)(tn * 128 + slice * RB4_NBLK) * (RB4_WBLK / 16);

unsigned ticket_reg = 0;
if (warp == 9 && lane == 0) ticket_reg = SR ? rbv_atom_inc15(cnt + (th * 4 + tn) * 8) : atom_add_relaxed(cnt + (th * 4 + tn) * 8, 1u);
if (tid == 256 && wave == 0) {
bulk_prefetch(wblk0, RB4_WBLK);
}
if (tid == 32) { prefetch_tmap(&tmX); prefetch_tmap(&tmO); }
if (tid == 256) {
#pragma unroll
for (int s = 0; s < 2; ++s) mbar_init(&full[s], 1);
fence_barrier_init();
if (wave == 0) {
#pragma unroll
for (int b = 0; b < 2; ++b) {
mbar_expect_tx(&full[b], RB4_WBLK + RB4_XBLK);
tma_load(smem_base + b * RB4_SLOT + RB4_WBLK, &tmX, &full[b], slice * (RB4_NBLK * 64) + b * 64, tok0);
bulk_g2s(smem_base + b * RB4_SLOT, wblk0 + (size_t)b * (RB4_WBLK / 16), RB4_WBLK, &full[b]);
}
}
}
if (tid == 0) {
#pragma unroll
for (int s = 2; s < RB4_NSLOT; ++s) mbar_init(&full[s], 1);
#pragma unroll
for (int s = 0; s < RB4_NSLOT; ++s) mbar_init(&empty[s], 8);
mbar_init(tready, 4);
mbar_init(tready + 1, 4);
fence_barrier_init();
}
__syncthreads();
if (warp == 9) {
const int htile = th * 4 + tn;
unsigned* tcnt = cnt + htile * 8;
unsigned* tflag = cnt + htile * 8 + 1;
unsigned ticket = 0;
ticket = __shfl_sync(0xffffffffu, ticket_reg, 0);
const unsigned base = SR ? 0u : (ticket - ticket % (unsigned)RB4_HS);
if (ticket == base) {
for (int idx = lane; idx < RB4_TBN * 16; idx += 32) {
const int row = tok0 + idx / 16;
*reinterpret_cast<float4*>(out + (size_t)row * 256 + tn * 64 + (idx % 16) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
}
__syncwarp();
if (lane == 0) st_release(tflag, SR ? (unsigned)RB4_HS : base + 1u);
}
if (lane != 0) return;
if (lane == 0) {
unsigned spins = 0;
if (SR) {
while (ld_relaxed(tflag) == 0u) {
__nanosleep(64);
if (++spins > (1u << 26)) __trap();
}
} else {
while ((int)(ld_relaxed(tflag) - (base + 1u)) < 0) {
__nanosleep(64);
if (++spins > (1u << 26)) __trap();
}
}
asm volatile("fence.acq_rel.gpu;" ::: "memory");
if (SR) rbv_red_dec(tflag);
asm volatile("fence.proxy.async;" ::: "memory");
}
if (lane == 0) {
#pragma unroll
for (int kq2 = 0; kq2 < 2; ++kq2) {
mbar_wait(tready + kq2, 0);
#pragma unroll
for (int h = 0; h < 2; ++h)
asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
:: "l"((unsigned long long)&tmO), "r"(tn * 64 + h * 32), "r"(tok0 + 64 * kq2), "r"(smem_u32(smem + kq2 * RB4_SLOT) + h * (64 * 128)) : "memory");
}
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}
return;
}

if (warp == 8) {
if (lane == 0) {
if (wave > 0) {
rbw_delay(t_entry, wave * dly);
bulk_prefetch(wblk0, RB4_WBLK);
#pragma unroll
for (int b = 0; b < 2; ++b) {
mbar_expect_tx(&full[b], RB4_WBLK + RB4_XBLK);
tma_load(smem_base + b * RB4_SLOT + RB4_WBLK, &tmX, &full[b], slice * (RB4_NBLK * 64) + b * 64, tok0);
bulk_g2s(smem_base + b * RB4_SLOT, wblk0 + (size_t)b * (RB4_WBLK / 16), RB4_WBLK, &full[b]);
}
}
#pragma unroll 1
for (int b = 2; b < RB4_NBLK; ++b) {
const int slot = b % RB4_NSLOT;
if (b >= RB4_NSLOT) mbar_wait(&empty[slot], ((b - RB4_NSLOT) / RB4_NSLOT) & 1);
if (b >= 4) mbar_wait(&full[(b - 4) % RB4_NSLOT], ((b - 4) / RB4_NSLOT) & 1);
mbar_expect_tx(&full[slot], RB4_WBLK + RB4_XBLK);
tma_load(smem_base + slot * RB4_SLOT + RB4_WBLK, &tmX, &full[slot], slice * (RB4_NBLK * 64) + b * 64, tok0);
bulk_g2s(smem_base + slot * RB4_SLOT, wblk0 + (size_t)b * (RB4_WBLK / 16), RB4_WBLK, &full[slot]);
}
}
return;
}

float acc[64];
#pragma unroll
for (int i = 0; i < 64; ++i) acc[i] = 0.f;
uint4 A0[4], A1[4];
auto do_block = [&](const int b, uint4 (&A)[4]) {
const int slot = b % RB4_NSLOT;
mbar_wait(&full[slot], (b / RB4_NSLOT) & 1);
const unsigned char* wsm = smem + slot * RB4_SLOT + rt * 4096 + lane * 16;
#pragma unroll
for (int q = 0; q < 4; ++q) A[q] = *reinterpret_cast<const uint4*>(wsm + ((2 * kq + (q >> 1)) * 2 + (q & 1)) * 512);
wg_fence();
const unsigned long long desc0 = make_desc(smem_base + slot * RB4_SLOT + RB4_WBLK);
#pragma unroll
for (int st = 0; st < 2; ++st) {
const unsigned long long desc = desc0 + 2ull * (2 * kq + st);
WgOp<128>::run(acc, A[st * 2 + 0], desc);
WgOp<128>::run(acc, A[st * 2 + 1], desc);
}
wg_commit();
if (b >= 1) {
wg_wait<1>();
if (lane == 0) mbar_arrive(&empty[(b - 1) % RB4_NSLOT]);
}
};
do_block(0, A0);
do_block(1, A1);
do_block(2, A0);
do_block(3, A1);
do_block(4, A0);
do_block(5, A1);
do_block(6, A0);
do_block(7, A1);
wg_wait<0>();

auto epilogue = [&](auto KQC) {
constexpr int KQ = decltype(KQC)::value;
const int tw = tid & 127;
float4* dump = reinterpret_cast<float4*>(dbuf + KQ * 16384);
#pragma unroll
for (int jj = 0; jj < 8; ++jj) {
const int j = 8 * (1 - KQ) + jj;
dump[jj * 128 + tw] = make_float4(acc[4 * j + 0], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
}
rbv_bar_sync_na(2, 256);
const float4* peer = reinterpret_cast<const float4*>(dbuf + (1 - KQ) * 16384);
#pragma unroll
for (int jj = 0; jj < 8; ++jj) {
const int j = 8 * KQ + jj;
const float4 v = peer[jj * 128 + tw];
acc[4 * j + 0] += v.x; acc[4 * j + 1] += v.y; acc[4 * j + 2] += v.z; acc[4 * j + 3] += v.w;
}
unsigned char* tile = smem + KQ * RB4_SLOT;
#pragma unroll
for (int jj = 0; jj < 8; ++jj) {
const int j = 8 * KQ + jj;
#pragma unroll
for (int c0 = 0; c0 < 2; ++c0)
#pragma unroll
for (int h = 0; h < 2; ++h) {
const int tok = 8 * jj + 2 * t + c0;
const int n = 16 * rt + g + 8 * h;
const int half = n >> 5, nn = n & 31;
const int off = half * (64 * 128) + tok * 128 + ((((nn >> 2) ^ (tok & 7))) << 4) + ((nn & 3) << 2);
*reinterpret_cast<float*>(tile + off) = acc[4 * j + c0 + 2 * h];
}
}
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncwarp();
if (lane == 0) mbar_arrive(tready + KQ);
};
if (kq == 0) epilogue(std::integral_constant<int, 0>()); else epilogue(std::integral_constant<int, 1>());
}

template <int SR>
static void launch2v(const CUtensorMap& tmx, const CUtensorMap& tmo, torch::Tensor& Wp, torch::Tensor& out, torch::Tensor& cnt, int wv, int dly) {
static bool init = false;
if (!init) { cudaFuncSetAttribute((const void*)rb2v_kernel<SR>, cudaFuncAttributeMaxDynamicSharedMemorySize, RB2_SMEM_BYTES); init = true; }
rb2v_kernel<SR><<<128, 320, RB2_SMEM_BYTES, at::cuda::getCurrentCUDAStream()>>>(
tmx, tmo, reinterpret_cast<const uint4*>(Wp.data_ptr()), reinterpret_cast<float*>(out.data_ptr()), reinterpret_cast<unsigned*>(cnt.data_ptr()), wv, dly);
}
template <int SR>
static void launch4v(const CUtensorMap& tmx, const CUtensorMap& tmo, torch::Tensor& Wp, torch::Tensor& out, torch::Tensor& cnt, int wv, int dly) {
static bool init = false;
if (!init) { cudaFuncSetAttribute((const void*)rb4v_kernel<SR>, cudaFuncAttributeMaxDynamicSharedMemorySize, RB4_SMEM_BYTES); init = true; }
rb4v_kernel<SR><<<128, 320, RB4_SMEM_BYTES, at::cuda::getCurrentCUDAStream()>>>(
tmx, tmo, reinterpret_cast<const uint4*>(Wp.data_ptr()), reinterpret_cast<float*>(out.data_ptr()), reinterpret_cast<unsigned*>(cnt.data_ptr()), wv, dly);
}

static void rbv_maps(CUtensorMap* tmx, CUtensorMap* tmo, torch::Tensor& x, torch::Tensor& out, int xbox_rows, int obox_rows) {
const int m = (int)x.size(0);
{
cuuint64_t dims[2] = {(cuuint64_t)KDIM, (cuuint64_t)m};
cuuint64_t strides[1] = {(cuuint64_t)KDIM * 2};
cuuint32_t box[2] = {64, (cuuint32_t)xbox_rows};
cuuint32_t es[2] = {1, 1};
CUresult r = get_encode()(tmx, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, es,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled(x) failed: ", (int)r);
}
{
cuuint64_t dims[2] = {256, (cuuint64_t)m};
cuuint64_t strides[1] = {256 * 4};
cuuint32_t box[2] = {32, (cuuint32_t)obox_rows};
cuuint32_t es[2] = {1, 1};
CUresult r = get_encode()(tmo, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, out.data_ptr(), dims, strides, box, es,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled(out) failed: ", (int)r);
}
}

// variant: 0 = same counter semantics as rb2/rb4 (monotonic ticket), 1 = self-resetting counters
void rb2v_run(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor cnt, int64_t variant, int64_t wv, int64_t dly) {
TORCH_CHECK((int)x.size(0) == 128, "rb2v: m must be 128");
CUtensorMap tmx, tmo;
rbv_maps(&tmx, &tmo, x, out, RB2_TBN, 32);
if (variant == 0) launch2v<0>(tmx, tmo, Wp, out, cnt, (int)wv, (int)dly);
else launch2v<1>(tmx, tmo, Wp, out, cnt, (int)wv, (int)dly);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void rb4v_run(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor cnt, int64_t variant, int64_t wv, int64_t dly) {
TORCH_CHECK((int)x.size(0) == 256, "rb4v: m must be 256");
CUtensorMap tmx, tmo;
rbv_maps(&tmx, &tmo, x, out, RB4_TBN, 64);
if (variant == 0) launch4v<0>(tmx, tmo, Wp, out, cnt, (int)wv, (int)dly);
else launch4v<1>(tmx, tmo, Wp, out, cnt, (int)wv, (int)dly);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// number of CTAs of the production kernels that can be co-resident (both kernels need all 128 CTAs resident: the CTAs of a tile group wait for each other)
int64_t rb_capacity() {
int dev = 0, nsm = 0;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
cudaFuncSetAttribute((const void*)rb2v_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, RB2_SMEM_BYTES);
cudaFuncSetAttribute((const void*)rb4v_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, RB4_SMEM_BYTES);
int nb2 = 0, nb4 = 0;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb2, (const void*)rb2v_kernel<1>, 320, RB2_SMEM_BYTES);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb4, (const void*)rb4v_kernel<1>, 320, RB4_SMEM_BYTES);
return (int64_t)nsm * (nb2 < nb4 ? nb2 : nb4);
}

'''

    _CPP_SRC = """
int64_t rb_capacity();
void rb2v_run(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor cnt, int64_t variant, int64_t wv, int64_t dly);
void rb4v_run(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor cnt, int64_t variant, int64_t wv, int64_t dly);
"""

    _mod = load_inline(
        name="router_big_ext_f8wa_w3d_h1i_rbw1",
        cpp_sources=_CPP_SRC,
        cuda_sources=_CUDA_SRC,
        functions=["rb_capacity", "rb2v_run", "rb4v_run"],
        extra_cuda_cflags=["-O3", "-std=c++20"],
        verbose=False,
    )

    def _pack_blocks(W):
        dev = W.device
        hi = W.to(torch.bfloat16)
        lo = (W - hi.float()).to(torch.bfloat16)
        S2 = torch.stack([hi, lo])

        def ar(n, shape):
            return torch.arange(n, device=dev).view(shape)

        tn = ar(4, (4, 1, 1, 1, 1, 1, 1, 1))
        kb = ar(64, (1, 64, 1, 1, 1, 1, 1, 1))
        kq = ar(2, (1, 1, 2, 1, 1, 1, 1, 1))
        rt = ar(4, (1, 1, 1, 4, 1, 1, 1, 1))
        step = ar(4, (1, 1, 1, 1, 4, 1, 1, 1))
        part = ar(2, (1, 1, 1, 1, 1, 2, 1, 1))
        lane = ar(32, (1, 1, 1, 1, 1, 1, 32, 1))
        e8 = ar(8, (1, 1, 1, 1, 1, 1, 1, 8))
        g = lane // 4
        t = lane % 4
        r = e8 // 2
        e = e8 % 2
        n = tn * 64 + rt * 16 + g + 8 * (r % 2)
        k = kb * 128 + kq * 64 + step * 16 + 2 * t + e + 8 * (r // 2)
        return S2[part, n, k].contiguous()

    def _rbw_lab(state):
        import statistics as st, random
        dev = state["rb_pk"].device
        Wr = state["router"]
        flush = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.int32, device=dev)
        flush.fill_(1)
        torch.cuda.synchronize()
        gen = torch.Generator(device=dev)
        gen.manual_seed(777)
        CFG = [(1, 0), (1, 0), (2, 300), (2, 600), (2, 1000), (2, 1600), (4, 150), (4, 300), (4, 500), (4, 800), (8, 100), (8, 200), (8, 350), (16, 60), (16, 120), (16, 200)]
        ROUNDS, REPS = 14, 50
        rnd = random.Random(12345)
        for m in (128, 256):
            x = torch.randn(m, 8192, device=dev, dtype=torch.float32, generator=gen).to(torch.bfloat16).contiguous()
            out = torch.empty((m, 256), dtype=torch.float32, device=dev)
            cnt = state["rb2_cnt"] if m == 128 else state["rb4_cnt"]
            fn = _mod.rb2v_run if m == 128 else _mod.rb4v_run
            graphs = []
            ref = x.float() @ Wr.float().t()
            for (wv, dly) in CFG:
                fn(state["rb_pk"], x, out, cnt, 1, wv, dly)
                torch.cuda.synchronize()
                err = float((out - ref).abs().max() / ref.abs().max())
                if err > 1e-4:
                    print("[RBW] m=%d wv=%d dly=%d WRONG err=%.3e" % (m, wv, dly, err), flush=True)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    fn(state["rb_pk"], x, out, cnt, 1, wv, dly)
                graphs.append(g)
            res = [[] for _ in CFG]
            for r in range(ROUNDS):
                order = list(range(len(CFG)))
                rnd.shuffle(order)
                for ci in order:
                    evs = []
                    for rep_i in range(REPS):
                        flush.view(torch.int32).sum()
                        e0 = torch.cuda.Event(enable_timing=True)
                        e1 = torch.cuda.Event(enable_timing=True)
                        e0.record()
                        graphs[ci].replay()
                        e1.record()
                        evs.append((e0, e1))
                    torch.cuda.synchronize()
                    ts = sorted(a.elapsed_time(b) * 1000.0 for a, b in evs)
                    res[ci].append(ts[len(ts) // 2])
            ctl = [(res[0][r] + res[1][r]) / 2 for r in range(ROUNDS)]
            print("[RBW] m=%d control twin diff mean %+.3f us (se %.3f) ctl %.3f us" % (m, st.mean(res[1][r] - res[0][r] for r in range(ROUNDS)), st.stdev(res[1][r] - res[0][r] for r in range(ROUNDS)) / ROUNDS ** 0.5, st.mean(ctl)), flush=True)
            for ci, (wv, dly) in enumerate(CFG):
                if ci < 2:
                    continue
                d = [res[ci][r] - ctl[r] for r in range(ROUNDS)]
                print("[RBW] m=%d wv=%2d dly=%4d d=%+.3f us se %.3f us=%.3f" % (m, wv, dly, st.mean(d), st.stdev(d) / ROUNDS ** 0.5, st.mean(res[ci])), flush=True)
        print("[RBW] done", flush=True)


    def prepare(weights):
        state = dict(weights)
        Wr = weights["router"]
        cap = int(_mod.rb_capacity())
        if cap < 128:
            raise RuntimeError("router_big: the kernels need 128 co-resident CTAs on this GPU (smem), found %d" % cap)
        state["rb_pk"] = _pack_blocks(Wr)
        state["rb2_cnt"] = torch.zeros(64, dtype=torch.int32, device=Wr.device)
        state["rb4_cnt"] = torch.zeros(64, dtype=torch.int32, device=Wr.device)
        print("[prepare] router_big: router m=128 -> rb2v (rbl: early-ticket handshake + issuer warp), m=256 -> rb4v", flush=True)
        _rbw_lab(state)
        return state

    def kernel_fn(data, state):
        x = data["x"]
        m = x.shape[0]
        if not x.is_contiguous() or x.data_ptr() % 16 != 0:
            x = x.clone(memory_format=torch.contiguous_format)
        out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
        if m == 128:
            _mod.rb2v_run(state["rb_pk"], x, out, state["rb2_cnt"], 1, 1, 0)
        elif m == 256:
            _mod.rb4v_run(state["rb_pk"], x, out, state["rb4_cnt"], 1, 1, 0)
        else:
            raise RuntimeError("router_big serves m=128 and m=256 only")
        return out
    return {"prepare": prepare, "kernel_fn": kernel_fn}

def _make_us():
    import os

    import torch
    from torch.utils.cpp_extension import load_inline

    CUDA_SRC = r'''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ uint4 ldg_w16(const uint4* p) {
uint4 r;
asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
return r;
}
__device__ __forceinline__ uint2 ldg_w8(const uint2* p) {
uint2 r;
asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
return r;
}
__device__ __forceinline__ uint4 ldg_x8(const uint4* p) {
uint4 r;
asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
return r;
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void dec_lh(uint32_t SLa, uint32_t SLb, uint32_t X, uint32_t HK, uint32_t (&o)[4]) {
const uint32_t H0 = (X & 0x87878787u) | HK;
const uint32_t H1 = (__funnelshift_r(X, X, 4) & 0x87878787u) | HK;
o[0] = __byte_perm(SLa, H0, 0x5140u);
o[2] = __byte_perm(SLa, H0, 0x7362u);
o[1] = __byte_perm(SLb, H1, 0x5140u);
o[3] = __byte_perm(SLb, H1, 0x7362u);
}

// Decode-window re-centering (exact power-of-two bookkeeping, no extra device ops): the host passes scale = 2^(ebase-64) (unchanged).
// The 4-bit exponent code cc = E-ebase is now decoded as E' = 16*A + cc (A = ebase>>4, hk byte = 8*A) instead of 64 + cc, so decoded
// weights are w * 2^-r with r = ebase-16*A in [0,15] (was 2^-(ebase-64), ~2^-44): fp32 MMA products/accumulators stay far from the fp32
// denormal range for tiny |x|. scale becomes 2^r; an escaped slot decodes to 2^(16*A-127) (device: __uint_as_float((hk & 0xff) << 24)).
static inline void lh_params(float& scale, unsigned& hk) {
unsigned sbits; memcpy(&sbits, &scale, 4);
const int eb = (int)((sbits >> 23) & 0xFFu) - 127 + 64;
int A = eb >> 4;
if (A < 1) A = 1;
hk = 0x01010101u * (unsigned)(8 * A);
const unsigned rb = (unsigned)(127 + eb - 16 * A) << 23;
memcpy(&scale, &rb, 4);
}

constexpr int US_NW = 32, US_UPW = 2, US_CELL_BYTES = 32 + 2 * 768, US_CTA_BYTES = 32 * US_CELL_BYTES;

__global__ void __launch_bounds__(US_NW * 32, 1)
us1_kernel(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ wp, __nv_bfloat16* __restrict__ out,
float sc, float isc, unsigned hk)
{
__shared__ float red[US_NW][8];
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int g = lane >> 2, t = lane & 3;
const uint8_t* cell = wp + (size_t)blockIdx.x * US_CTA_BYTES + (size_t)warp * US_CELL_BYTES;
uint4 h0, h1;
h0 = ldg_w16(reinterpret_cast<const uint4*>(cell));
h1 = ldg_w16(reinterpret_cast<const uint4*>(cell) + 1);
const uint8_t* cb = cell + 32;
uint4 sv[US_UPW];
uint2 xv_[US_UPW];
#pragma unroll
for (int u = 0; u < US_UPW; ++u) sv[u] = ldg_w16(reinterpret_cast<const uint4*>(cb + (size_t)u * 768) + lane);
#pragma unroll
for (int u = 0; u < US_UPW; ++u) xv_[u] = ldg_w8(reinterpret_cast<const uint2*>(cb + (size_t)u * 768 + 512) + lane);
uint4 xa[US_UPW][2];
#pragma unroll
for (int u = 0; u < US_UPW; ++u) {
const uint4* xb = reinterpret_cast<const uint4*>(x + (size_t)(warp * US_UPW + u) * 64 + 8 * t);
xa[u][0] = ldg_x8(xb);
xa[u][1] = ldg_x8(xb + 4);
}
float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int u = 0; u < US_UPW; ++u) {
#pragma unroll
for (int c = 0; c < 2; ++c) {
uint32_t o[4];
dec_lh(c ? sv[u].z : sv[u].x, c ? sv[u].w : sv[u].y, c ? xv_[u].y : xv_[u].x, hk, o);
mma16816(acc, xa[u][c].x, 0u, xa[u][c].y, 0u, o[0], o[2]);
mma16816(acc, xa[u][c].z, 0u, xa[u][c].w, 0u, o[1], o[3]);
}
}
{
const unsigned pk[4] = {h0.x, h0.z, h1.x, h1.z};
const unsigned pw[4] = {h0.y, h0.w, h1.y, h1.w};
if ((int)(pk[0] & pk[1] & pk[2] & pk[3]) >= 0) {
#pragma unroll
for (int i = 0; i < 4; ++i) {
const unsigned key = pk[i];
if ((int)key < 0) break;
const unsigned kl = key & 0x7Fu, row = key >> 16;
const unsigned u = kl >> 6, c = (kl >> 5) & 1u, tt = (kl & 31u) >> 3, e8 = kl & 7u;
const uint4 xq = u ? (c ? xa[1][1] : xa[1][0]) : (c ? xa[0][1] : xa[0][0]);
const uint32_t word = (e8 >> 1) == 0 ? xq.x : ((e8 >> 1) == 1 ? xq.y : ((e8 >> 1) == 2 ? xq.z : xq.w));
const float xf = __uint_as_float((e8 & 1u) ? (word & 0xFFFF0000u) : (word << 16));
const float delta = xf * fmaf(__uint_as_float(pw[i]), isc, -__uint_as_float((hk & 0xffu) << 24));
const float d = __shfl_sync(0xffffffffu, delta, (int)(row * 4 + tt));
if (g == 0 && (unsigned)t == (row >> 1)) { if (row & 1u) acc[1] += d; else acc[0] += d; }
}
}
}
if (g == 0) *reinterpret_cast<float2*>(&red[warp][2 * t]) = make_float2(acc[0], acc[1]);
__syncthreads();
if (tid < 4) {
float2 s = make_float2(0.f, 0.f);
#pragma unroll
for (int w = 0; w < US_NW; ++w) { const float2 u2 = *reinterpret_cast<const float2*>(&red[w][2 * tid]); s.x += u2.x; s.y += u2.y; }
*reinterpret_cast<__nv_bfloat162*>(out + blockIdx.x * 8 + 2 * tid) = __floats2bfloat162_rn(s.x * sc, s.y * sc);
}
}

torch::Tensor us1_run(torch::Tensor x, torch::Tensor wp, torch::Tensor out, double sc, double isc)
{
TORCH_CHECK(x.size(0) == 1 && x.size(1) == 4096 && out.size(0) == 1 && out.size(1) == 1024, "us1: bad shape");
TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0 && (reinterpret_cast<uintptr_t>(wp.data_ptr()) & 15) == 0, "us1: alignment");
float scf = (float)sc; unsigned hk; lh_params(scf, hk);
const float iscf = 1.0f / scf;
us1_kernel<<<128, US_NW * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()), reinterpret_cast<const uint8_t*>(wp.data_ptr()),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), scf, iscf, hk);
TORCH_CHECK(cudaGetLastError() == cudaSuccess, "us1 launch failed");
return out;
}
'''
    CPP_SRC = "torch::Tensor us1_run(torch::Tensor x, torch::Tensor wp, torch::Tensor out, double sc, double isc);"
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    _ext = load_inline(name="us1_a", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["us1_run"],
                       extra_cuda_cflags=["-O3"], verbose=False)

    ENT_CAP = 4

    def _wrap32(v):
        return ((v + (1 << 31)) % (1 << 32)) - (1 << 31)

    def _pack(w):
        dev = w.device
        w16 = w.view(torch.int16).to(torch.int32) & 0xFFFF
        E = (w16 >> 7) & 0xFF
        hist = torch.bincount(E.reshape(-1), minlength=256)
        csum = hist.cumsum(0)
        ebase = int((csum[16:256] - csum[1:241]).argmax()) + 1
        if ebase > 190:
            return None
        c = E - ebase
        esc = (c < 1) | (c > 15) | (E == 0) | (E == 255)
        nesc = int(esc.sum())
        cc = torch.where(esc, torch.zeros_like(c), c).to(torch.int64)
        sg = torch.where(esc, torch.zeros_like(c), (w16 >> 15) & 1).to(torch.int64)
        lb = torch.where(esc, torch.zeros_like(c), ((cc & 1) << 7) | (w16 & 0x7F)).to(torch.int64)
        rows, ks = esc.nonzero(as_tuple=True)
        cell = (rows // 8) * 32 + ks // 128
        counts = torch.bincount(cell, minlength=128 * 32)
        if nesc and int(counts.max()) > ENT_CAP:
            return None
        hdr = torch.zeros(128 * 32, ENT_CAP, 2, dtype=torch.int32, device=dev)
        hdr[:, :, 0] = -1
        if nesc:
            order = torch.argsort(cell, stable=True)
            rows, ks, cell = rows[order], ks[order], cell[order]
            starts = counts.cumsum(0) - counts
            pos = torch.arange(nesc, device=dev) - starts[cell]
            hdr[cell, pos, 0] = (((rows % 8) << 16) | (ks % 128)).to(torch.int32)
            hdr[cell, pos, 1] = w.float()[rows, ks].contiguous().view(torch.int32)
        shp = (128, 8, 64, 2, 4, 8)
        lbg, sgg, ccg = lb.reshape(shp), sg.reshape(shp), cc.reshape(shp)
        S0 = lbg[..., 0] | (lbg[..., 1] << 8) | (lbg[..., 2] << 16) | (lbg[..., 3] << 24)
        S1 = lbg[..., 4] | (lbg[..., 5] << 8) | (lbg[..., 6] << 16) | (lbg[..., 7] << 24)
        Nw = torch.zeros_like(S0)
        for e in range(8):
            el = e & 3
            c321 = ccg[..., e] >> 1
            if e < 4:
                Nw = Nw | (sgg[..., e] << (8 * el + 7)) | (c321 << (8 * el))
            else:
                Nw = Nw | (c321 << (8 * el + 4)) | (sgg[..., e] << ((8 * el + 11) & 31))
        S0, S1, Nw = (_wrap32(a).to(torch.int32) for a in (S0, S1, Nw))
        S0p, S1p, Np = (a.permute(0, 2, 1, 4, 3) for a in (S0, S1, Nw))
        p16 = torch.stack([S0p[..., 0], S1p[..., 0], S0p[..., 1], S1p[..., 1]], -1).reshape(128, 64, 128)
        x2 = torch.stack([Np[..., 0], Np[..., 1]], -1).reshape(128, 64, 64)
        units = torch.cat([p16, x2], -1).reshape(128, 32, 2 * 192)
        buf = torch.cat([hdr.reshape(128, 32, 2 * ENT_CAP), units], 2).reshape(128, 32 * 392).contiguous()
        kex = int(ks[0]) if nesc else -1
        return buf, ebase, kex

    def prepare(weights):
        st = {"ok": False}
        w = weights["unpooler"][:1024].contiguous()
        r = _pack(w)
        if r is None:
            print("[muse_bf16_proj routes] unpooler slice m=1: sa swap-AB (12-bit lists do not fit)", flush=True)
            return st
        buf, ebase, kex = r
        st["wp"] = buf
        st["sc"] = float(2.0 ** (ebase - 64))
        st["isc"] = float(2.0 ** (64 - ebase))
        gen = torch.Generator(device=w.device).manual_seed(4321)
        ok = True
        for kind in (0, 1, 2):
            xt = torch.randn((1, 4096), generator=gen, device=w.device)
            if kind >= 1:
                kpos = torch.randint(0, 4096, (1,), generator=gen, device=w.device)
                if kind == 2:
                    if kex < 0:
                        continue
                    kpos = torch.full((1,), kex, dtype=torch.int64, device=w.device)
                xt = torch.zeros_like(xt)
                xt[0, kpos] = 64.0
            xt = xt.to(torch.bfloat16)
            o = torch.empty((1, 1024), dtype=torch.bfloat16, device=w.device)
            _ext.us1_run(xt, buf, o, st["sc"], st["isc"])
            ref = xt.double() @ w.double().T
            err = float((o.double() - ref).norm() / ref.norm().clamp(min=1e-30))
            ok = ok and bool(torch.isfinite(o).all()) and err < (4e-3 if kind == 0 else 1e-3)
        st["ok"] = ok
        print("[muse_bf16_proj routes] unpooler slice m=1: %s" % ("us 12-bit planes (exact escapes)" if ok else "sa swap-AB (12-bit self-check failed)"), flush=True)
        return st

    def kernel_fn(data, state):
        x = data["x"]
        if not x.is_contiguous() or x.data_ptr() % 16 != 0:
            x = x.clone(memory_format=torch.contiguous_format)
        out = torch.empty((1, 1024), dtype=torch.bfloat16, device=x.device)
        return _ext.us1_run(x, state["wp"], out, state["sc"], state["isc"])
    return {"prepare": prepare, "kernel_fn": kernel_fn, "ext": _ext, "pack": _pack}

_SCORED_CELLS = frozenset((l, m) for l in ("qkv_gate", "o", "pooler", "unpooler", "router") for m in (1, 8, 16, 32, 128, 256))

def _plain(data, state):
    # UNTIMED correctness fallback for shapes outside the scored cells (the 9 tests m=33/130/512/1000, nearby shapes): plain torch glue.
    # Every scored (layer, m) of the 30 cells is routed to a hand-written kernel; reaching this function with one of them is a routing bug: fail loudly.
    if (data["config"]["layer"], data["x"].shape[0]) in _SCORED_CELLS:
        raise RuntimeError("scored cell %s m=%d reached the torch fallback" % (data["config"]["layer"], data["x"].shape[0]))
    x = data["x"]
    cfg = data["config"]
    w = state["w"][cfg["layer"]][: cfg["n"]]
    if w.dtype == torch.float32:
        return x.float() @ w.T
    return x @ w.T

# ======== hp module hp_o256 (from work/hp_o256/hp_o256_mod_v3.py) ========
HP_NAME = "hp_o256"
HP_CELLS = [("o", 256), ("unpooler", 256)]
HP_FACTORY = "_make_hp_o256"


def _make_hp_o256():
    # Hand-written TMA + wgmma kernel for o m=256 (N=8192, K=1024) and unpooler m=256 (N=8192, K=4096), CUDA C++ with inline PTX only.
    # CTA tile 128 tokens x 128 W rows; cluster of 2 CTAs along the token dimension share each W tile by TMA multicast;
    # 6-stage ring (x 16 KB + W 16 KB), 1 producer thread, 2 consumer warpgroups (SS wgmma m64n128k16, fp32 accumulation);
    # bf16 epilogue: each warpgroup stages its tile in a dedicated 128B-swizzled smem tile and stores it with cp.async.bulk.tensor.
    import os

    import torch
    from torch.utils.cpp_extension import load_inline

    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    CUDA_SRC = r'''#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <cstdint>

// Hand-written TMA + wgmma kernel for o m=256 (N=8192, K=1024) and unpooler m=256 (N=8192, K=4096):
//   out[256, 8192] (bf16) = x[256, K] (bf16) @ W[8192, K]^T, fp32 accumulation, bf16 output only.
//   grid (2, 64) = 128 CTAs, cluster (2,1,1) along the token dimension: CTA tile 128 tokens x 128 W rows; the two CTAs of a cluster share each W tile
//   (each loads one 64-row half with TMA .multicast::cluster).  6-stage smem ring (x tile 16 KB + W tile 16 KB per stage), full/empty mbarriers,
//   1 producer thread (warp 8), 2 consumer warpgroups (SS wgmma m64n128k16, 64 tokens each).  The first 4 stages are loaded without multicast
//   before the cluster barrier.  Epilogue: every warpgroup stages its 64 x 128 bf16 tile in a dedicated smem tile (two 64-column halves,
//   128B-swizzled) and stores it with two cp.async.bulk.tensor stores (no CTA-wide barrier).
#define BKT 64
#define A_BYTES 16384
#define B_BYTES 16384          // W tile: 128 rows x 64 k x 2 B
#define STG_BYTES (A_BYTES + B_BYTES)
#define NST 6                  // ring stages
#define EARLY 4                // stages loaded non-multicast before the cluster barrier
#define TILE_BYTES 32768       // dedicated epilogue tile: 128 x 128 bf16

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\n.reg .u32 cnt;\nmov.u32 cnt, 0;\nLAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra DONE;\nadd.u32 cnt, cnt, 1;\nsetp.gt.u32 P1, cnt, 4000000;\n@P1 trap;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(parity) : "memory");
}
// arrive on the barrier at the same smem offset of CTA `rank` of the cluster
__device__ __forceinline__ void mbar_arrive_cluster(uint32_t bar, uint32_t rank) {
  asm volatile("{\n.reg .b32 ra;\nmapa.shared::cluster.u32 ra, %0, %1;\nmbarrier.arrive.shared::cluster.b64 _, [ra];\n}\n" :: "r"(bar), "r"(rank) : "memory");
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const void* tmap, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)tmap), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_load_2d_mc(uint32_t dst, const void* tmap, int c0, int c1, uint32_t bar, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"((uint64_t)tmap), "r"(c0), "r"(c1), "r"(bar), "h"(mask) : "memory");
}
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
// SWIZZLE_128B K-major smem matrix descriptor (LBO ignored, SBO = 1024 B)
__device__ __forceinline__ uint64_t make_desc(uint32_t a) {
  uint64_t d = 0;
  d |= (uint64_t)((a & 0x3FFFFu) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
__device__ __forceinline__ uint32_t pk(float a, float b) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a)); return r; }
struct WG128 {
  static __device__ __forceinline__ void go(float* d, uint64_t da, uint64_t db, int scale_d) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(scale_d));
  }
};


template <int KT>
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
hp_kernel(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmW, const __grid_constant__ CUtensorMap tmO) {
  extern __shared__ unsigned char smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t base = (raw + 1023u) & ~1023u;
  const uint32_t sA = base;
  const uint32_t sB = base + NST * A_BYTES;
  const uint32_t stg = sB + NST * B_BYTES;
  const uint32_t fullb = stg + TILE_BYTES;
  const uint32_t emptyb = fullb + 2 * NST * 8;      // (an unused gap of NST * 8 bytes is kept between the two barrier arrays)
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);   // warp-uniform by construction (keeps ptxas from treating the role branches as divergent)
  const int m_blk = blockIdx.x, n_blk = blockIdx.y;
  uint32_t crank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(crank));
  const bool is_prod = (tid == 256);
  if (is_prod) {
    for (int s = 0; s < EARLY; ++s) mbar_init(fullb + 8 * s, 1);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmX) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmW) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmO) : "memory");
    // early stages: non-multicast loads of the whole W tile into this CTA's own smem (no dependence on the peer's barrier init)
#pragma unroll
    for (int kt = 0; kt < EARLY; ++kt) {
      const uint32_t fb = fullb + 8 * kt;
      mbar_expect_tx(fb, STG_BYTES);
      tma_load_2d(sA + kt * A_BYTES, &tmX, kt * BKT, m_blk * 128, fb);
      tma_load_2d(sB + kt * B_BYTES, &tmW, 0, (n_blk * KT + kt) * 128, fb);
      tma_load_2d(sB + kt * B_BYTES + 64 * 128, &tmW, 0, (n_blk * KT + kt) * 128 + 64, fb);
    }
    for (int s = EARLY; s < NST; ++s) mbar_init(fullb + 8 * s, 1);
    for (int s = 0; s < NST; ++s) mbar_init(emptyb + 8 * s, 16);   // 8 consumer warps of this CTA + 8 of the peer
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed;\nbarrier.cluster.wait.acquire;" ::: "memory");

  if (warp == 8) {
    if (is_prod) {
      int ps = EARLY % NST;
      for (int kt = EARLY; kt < KT; ++kt) {
        const int s = ps;
        if (kt >= NST) mbar_wait(emptyb + 8 * s, ((kt / NST) - 1) & 1);
        const uint32_t fb = fullb + 8 * s;
        mbar_expect_tx(fb, STG_BYTES);
        tma_load_2d(sA + s * A_BYTES, &tmX, kt * BKT, m_blk * 128, fb);
        tma_load_2d_mc(sB + s * B_BYTES + crank * (64 * 128), &tmW, 0, (n_blk * KT + kt) * 128 + crank * 64, fb, (uint16_t)3);
        if (++ps == NST) ps = 0;
      }
      // tail: wait until every stage's last use has been released by all consumers of the cluster (no remote arrive / multicast pending)
      for (int kt = (KT > NST ? KT - NST : 0); kt < KT; ++kt) mbar_wait(emptyb + 8 * (kt % NST), (kt / NST) & 1);
    }
    __syncwarp();
    return;
  }
  if (warp > 8) return;

  // ------------------------------- consumers: warps 0..7 -------------------------------
  const int wg = warp >> 2;
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) acc[i] = 0.f;
  {
    mbar_wait(fullb, 0);
    const uint64_t dA = make_desc(sA + wg * 8192), dB = make_desc(sB);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) WG128::go(acc, dA + 2 * kk, dB + 2 * kk, kk > 0 ? 1 : 0);
    wg_commit();
  }
  const uint64_t dA0 = make_desc(sA + wg * 8192), dB0 = make_desc(sB);
  uint64_t dAc = dA0 + (A_BYTES >> 4), dBc = dB0 + (B_BYTES >> 4);
  uint32_t fbc = fullb + 8;
  int cs = 1 % NST;
  uint32_t cph = 0;                // parity of the full phase of stage cs
  uint32_t ebc = emptyb;           // barrier of the stage released next (kt-1)
  for (int kt = 1; kt < KT; ++kt) {
    mbar_wait(fbc, cph);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) WG128::go(acc, dAc + 2 * kk, dBc + 2 * kk, 1);
    wg_commit();
    if (++cs == NST) { cs = 0; cph ^= 1; dAc = dA0; dBc = dB0; fbc = fullb; } else { dAc += (A_BYTES >> 4); dBc += (B_BYTES >> 4); fbc += 8; }
    wg_wait<1>();
    if (lane < 2) mbar_arrive_cluster(ebc, (uint32_t)lane);   // lane 0 releases the stage in this CTA, lane 1 in the peer CTA
    ebc += 8; if (ebc == emptyb + 8 * NST) ebc = emptyb;
  }
  wg_wait<0>();
  if (lane < 2) mbar_arrive_cluster(ebc, (uint32_t)lane);

  // ------------------------------- epilogue -------------------------------
  const int row0 = wg * 64 + (warp & 3) * 16 + (lane >> 2);
  const int q4 = lane & 3;
  const long long m_base = (long long)m_blk * 128;
  const long long n_base = (long long)n_blk * 128;
  const int wtid = tid & 127;
#pragma unroll
  for (int sidx = 0; sidx < 16; ++sidx) {
    const uint32_t w0 = pk(acc[4 * sidx + 0], acc[4 * sidx + 1]);
    const uint32_t w1 = pk(acc[4 * sidx + 2], acc[4 * sidx + 3]);
    const int ra = row0, rb = row0 + 8;
    const uint32_t hb = stg + (sidx >> 3) * 16384;
    asm volatile("st.shared.b32 [%0], %1;" :: "r"(hb + ra * 128 + (((sidx & 7) ^ (ra & 7)) << 4) + q4 * 4), "r"(w0) : "memory");
    asm volatile("st.shared.b32 [%0], %1;" :: "r"(hb + rb * 128 + (((sidx & 7) ^ (rb & 7)) << 4) + q4 * 4), "r"(w1) : "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  bar_sync(1 + wg, 128);
  if (wtid == 0) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%2, %3}], [%1];" :: "l"((uint64_t)&tmO), "r"(stg + wg * 8192), "r"((int)n_base), "r"((int)m_base + wg * 64) : "memory");
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%2, %3}], [%1];" :: "l"((uint64_t)&tmO), "r"(stg + 16384 + wg * 8192), "r"((int)n_base + 64), "r"((int)m_base + wg * 64) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  }
}

typedef CUresult (*EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
                             CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncodeFn get_encode() {
  static EncodeFn fn = nullptr;
  if (!fn) {
    void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
    if (!h) h = dlopen("libcuda.so.1", RTLD_LAZY);
    TORCH_CHECK(h != nullptr, "cannot dlopen libcuda.so.1");
    fn = (EncodeFn)dlsym(h, "cuTensorMapEncodeTiled");
    TORCH_CHECK(fn != nullptr, "cannot find cuTensorMapEncodeTiled");
  }
  return fn;
}

template <int KT>
static void launch_cfg(const CUtensorMap& tmx, const CUtensorMap& tmw, const CUtensorMap& tmo, cudaStream_t s) {
  constexpr int SMEM = NST * STG_BYTES + TILE_BYTES + 3 * NST * 8 + 1024 + 128;
  static_assert(SMEM <= 232448, "smem");
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute((const void*)hp_kernel<KT>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    init = true;
  }
  hp_kernel<KT><<<dim3(2, 64), 384, SMEM, s>>>(tmx, tmw, tmo);
}

static void encode_2d(CUtensorMap* tm, void* ptr, uint64_t cols, uint64_t rows, uint64_t pitch_bytes, uint32_t box_cols, uint32_t box_rows, CUtensorMapL2promotion promo, const char* what) {
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)pitch_bytes};
  cuuint32_t box[2] = {box_cols, box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = get_encode()(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                            CU_TENSOR_MAP_SWIZZLE_128B, promo, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled(", what, ") failed: ", (int)r);
}

// x [256, K] bf16, wp = W packed [64 * (K/64) * 128, 64] bf16 (row = (n_blk * (K/64) + k_tile) * 128 + w_row), out [256, 8192] bf16
void hp_run(at::Tensor x, at::Tensor wp, at::Tensor out) {
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)out.size(1);
  TORCH_CHECK(M == 256 && N == 8192 && (K == 1024 || K == 4096), "unsupported shape");
  TORCH_CHECK(((uintptr_t)x.data_ptr() & 15) == 0 && ((uintptr_t)wp.data_ptr() & 15) == 0 && ((uintptr_t)out.data_ptr() & 15) == 0, "alignment");
  CUtensorMap tmx, tmw, tmo;
  encode_2d(&tmx, x.data_ptr(), K, M, (uint64_t)K * 2, 64, 128, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, "x");
  encode_2d(&tmw, wp.data_ptr(), 64, wp.size(0), 128, 64, 64, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, "w");
  encode_2d(&tmo, out.data_ptr(), N, M, (uint64_t)N * 2, 64, 64, CU_TENSOR_MAP_L2_PROMOTION_NONE, "out");
  cudaStream_t s = c10::cuda::getCurrentCUDAStream();
  if (K == 1024) launch_cfg<16>(tmx, tmw, tmo, s);
  else launch_cfg<64>(tmx, tmw, tmo, s);
}
'''
    CPP_SRC = "void hp_run(at::Tensor x, at::Tensor wp, at::Tensor out);"
    _ext = load_inline(name="hp_o256_60b1ed12", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["hp_run"],
                       extra_cuda_cflags=["-O3"], verbose=False)
    _CELLS = {"o": (8192, 1024), "unpooler": (8192, 4096)}

    def _pack(w, tile_n=128, k_tile=64):
        N, K = w.shape
        return w.view(N // tile_n, tile_n, K // k_tile, k_tile).permute(0, 2, 1, 3).contiguous().view((N // tile_n) * (K // k_tile) * tile_n, k_tile)

    def prepare(weights):
        state = {}
        for layer, (N, K) in _CELLS.items():
            w = weights[layer]
            assert tuple(w.shape) == (N, K) and w.dtype == torch.bfloat16
            state[layer] = _pack(w.contiguous())
        # warm both kernel instances (sets the max dynamic smem attribute outside any graph capture)
        for layer, (N, K) in _CELLS.items():
            x0 = torch.zeros((256, K), dtype=torch.bfloat16, device="cuda")
            o0 = torch.empty((256, N), dtype=torch.bfloat16, device="cuda")
            _ext.hp_run(x0, state[layer], o0)
        torch.cuda.current_stream().synchronize()
        return state

    def kernel_fn(data, state):
        x = data["x"]
        cfg = data["config"]
        layer = cfg["layer"]
        if not x.is_contiguous() or x.data_ptr() % 16 != 0:
            x = x.clone(memory_format=torch.contiguous_format)
        out = torch.empty((256, cfg["n"]), dtype=torch.bfloat16, device=x.device)
        _ext.hp_run(x, state[layer], out)
        return out

    return {"prepare": prepare, "kernel_fn": kernel_fn}


# ======== hp module hp_pooler256 (from work/p256r/hp_pooler256_Af.py) ========
HP_NAME = "hp_pooler256"
HP_CELLS = [("pooler", 256)]
HP_FACTORY = "_make_hp_pooler256"


def _make_hp_pooler256():
    # Hand-written pooler m=256 kernel (N=4096, K=8192): 128 CTAs of 64 tokens x 128 W rows (bid = n_blk * 4 + m_blk), K in 128 stages of 64,
    # TMA bulk-tensor loads (2-D, SWIZZLE_128B) into an 8-stage mbarrier ring, ONE consumer warpgroup issuing SS wgmma m64n128k16 (bf16 -> fp32),
    # per-warp staged bf16 epilogue with 16-byte st.global rows.  W is repacked in prepare to [(n_blk, k_tile)][128][64] (contiguous 16 KB tiles).
    import os

    import torch
    from torch.utils.cpp_extension import load_inline

    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    CUDA_SRC = r'''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <stdint.h>

// ======================================================================================================
// Pooler m = 256 (x [256, 8192] bf16, W [4096, 8192] bf16 -> out [256, 4096] bf16), hand-written TMA + wgmma kernel.
// 128 CTAs (one per SM, no cluster): CTA (mblk, nblk) = 64 tokens x 128 W rows with bid = nblk * 4 + mblk, so the 4 CTAs that share a W tile are
// adjacent; K = 8192 = 128 stages of 64.  Stage = x box 64 k x 64 rows (8 KB) + W box 64 k x 128 rows (16 KB), both TMA 2-D with SWIZZLE_128B into an
// 8-stage smem ring guarded by one full + one empty mbarrier per stage.  Warps 0-3 = ONE consumer warpgroup issuing 4 x wgmma.mma_async m64n128k16
// (SS operands, bf16 -> fp32) per stage; warp 4 lane 0 = TMA producer.  W is repacked in prepare to [(nblk, k_tile)][128 rows][64 k] so that one W
// stage is one contiguous 16 KB box.  Epilogue per warp: cvt.rn.bf16x2, XOR-swizzled st.shared of its 16 x 128 tile, ld.shared.v4 + st.global.v4 of
// full 256-byte rows (no CTA-wide barrier).
// ======================================================================================================
#define KDIM 8192
#define NDIM 4096
#define KT 128
#define STAGES 8
#define EARLY 4
#define A_BYTES 8192
#define B_BYTES 16384
#define STG_BYTES 24576
#define SMEM_BYTES (1024 + STAGES * STG_BYTES + 16384 + 256)

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt) : "memory");
}
__device__ __forceinline__ void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\n.reg .u32 cnt;\nmov.u32 cnt, 0;\n"
      "WAIT_LOOP:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@P1 bra WAIT_DONE;\n"
      "add.u32 cnt, cnt, 1;\n"
      "setp.gt.u32 P1, cnt, 20000000;\n"
      "@P1 trap;\n"
      "bra WAIT_LOOP;\n"
      "WAIT_DONE:\n}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
      :: "r"(dst), "l"((uint64_t)map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void prefetch_tmap(const CUtensorMap* map) {
  asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)map) : "memory");
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
// K-major SWIZZLE_128B shared-memory matrix descriptor: start address >> 4 in bits 0-13, LBO (unused) = 1, SBO = 1024 B, swizzle mode 1 at bit 62
__device__ __forceinline__ uint64_t make_desc(uint32_t smem_addr) {
  uint64_t d = 0;
  d |= (uint64_t)((smem_addr & 0x3FFFFu) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}
__device__ __forceinline__ void sts32(uint32_t a, uint32_t v) { asm volatile("st.shared.b32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ void stg128(void* p, uint4 v) {
  asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void wg128(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "l"(da), "l"(db), "r"(1));
}


__global__ void __launch_bounds__(160, 1)
pooler256a_kernel(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmW, unsigned short* out) {
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t base = (raw + 1023u) & ~1023u;
  const uint32_t sA = base;                          // 8 x 8 KB x tiles
  const uint32_t sB = sA + STAGES * A_BYTES;         // 8 x 16 KB W tiles
  const uint32_t sStg = sB + STAGES * B_BYTES;       // 4 x 4 KB per-warp output staging
  const uint32_t full0 = sStg + 16384;               // full[s]  (count 1 + tx bytes)
  const uint32_t empty0 = full0 + 8 * STAGES;        // empty[s] (count 4 consumer warps)
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);   // warp-uniform by construction (keeps ptxas on the uniform datapath)
  const int mblk = blockIdx.x & 3, nblk = blockIdx.x >> 2;

  if (warp == 4 && lane == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(full0 + 8 * s, 1);
      mbar_init(empty0 + 8 * s, 4);
    }
    fence_barrier_init();
    prefetch_tmap(&tmX);
    prefetch_tmap(&tmW);
#pragma unroll
    for (int kt = 0; kt < EARLY; ++kt) {             // first stages are issued before the CTA barrier
      const uint32_t fb = full0 + 8 * kt;
      mbar_expect_tx(fb, STG_BYTES);
      tma2d(sB + kt * B_BYTES, &tmW, fb, 0, (nblk * KT + kt) * 128);
      tma2d(sA + kt * A_BYTES, &tmX, fb, kt * 64, mblk * 64);
    }
  }
  __syncwarp();
  __syncthreads();

  if (warp >= 4) {
    if (warp == 4 && lane == 0) {
      for (int kt = EARLY; kt < KT; ++kt) {
        const int s = kt % STAGES;
        if (kt >= STAGES) mbar_wait(empty0 + 8 * s, ((kt / STAGES) - 1) & 1);
        const uint32_t fb = full0 + 8 * s;
        mbar_expect_tx(fb, STG_BYTES);
        tma2d(sB + s * B_BYTES, &tmW, fb, 0, (nblk * KT + kt) * 128);
        tma2d(sA + s * A_BYTES, &tmX, fb, kt * 64, mblk * 64);
      }
    }
    return;
  }

  // ------------------------------------ consumer warpgroup (warps 0-3) ------------------------------------
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) acc[i] = 0.f;
  const uint64_t dA0 = make_desc(sA), dB0 = make_desc(sB);
  int s = 0;
  uint32_t ph = 0;
  for (int kt = 0; kt < KT; ++kt) {
    mbar_wait(full0 + 8 * s, ph);
    const uint64_t da = dA0 + (uint64_t)(uint32_t)(s * (A_BYTES >> 4));
    const uint64_t db = dB0 + (uint64_t)(uint32_t)(s * (B_BYTES >> 4));
    wg_fence();
    wg128(acc, da, db);
    wg128(acc, da + 2, db + 2);
    wg128(acc, da + 4, db + 4);
    wg128(acc, da + 6, db + 6);
    wg_commit();
    wg_wait<1>();                                     // previous stage's MMAs are done -> release it
    if (kt >= 1 && kt <= KT - STAGES) {
      const int sp = (s == 0) ? (STAGES - 1) : (s - 1);
      if (lane == 0) mbar_arrive(empty0 + 8 * sp);
    }
    ++s;
    if (s == STAGES) { s = 0; ph ^= 1u; }
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < 64; ++i) asm volatile("" : "+f"(acc[i]) :: "memory");

  // epilogue: per warp 16 rows x 128 cols (fragment: d[4j+2h+e] = row g+8h, col 8j+2q+e with g = lane/4, q = lane%4); 256 B rows, 16 B chunks
  // XOR-swizzled with row & 7
  const int row0 = mblk * 64 + warp * 16;
  const int g = lane >> 2, q = lane & 3;
  const uint32_t stg = sStg + warp * 4096;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const uint32_t p0 = pack_bf16(acc[4 * j + 0], acc[4 * j + 1]);
    const uint32_t p1 = pack_bf16(acc[4 * j + 2], acc[4 * j + 3]);
    sts32(stg + g * 256 + ((j ^ g) << 4) + q * 4, p0);
    sts32(stg + (g + 8) * 256 + ((j ^ g) << 4) + q * 4, p1);
  }
  __syncwarp();
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int r = it * 2 + (lane >> 4), c = lane & 15;
    const uint4 v = lds128(stg + r * 256 + ((c ^ (r & 7)) << 4));
    stg128(out + (size_t)(row0 + r) * NDIM + nblk * 128 + c * 8, v);
  }
}

typedef CUresult (*EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                             const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                             CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncodeFn get_encode() {
  static EncodeFn fn = nullptr;
  if (!fn) {
    void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
    if (!h) h = dlopen("libcuda.so.1", RTLD_LAZY);
    TORCH_CHECK(h != nullptr, "cannot dlopen libcuda.so.1");
    fn = (EncodeFn)dlsym(h, "cuTensorMapEncodeTiled");
    TORCH_CHECK(fn != nullptr, "cannot find cuTensorMapEncodeTiled");
  }
  return fn;
}
static void make_map2d(CUtensorMap* tm, void* ptr, uint64_t inner, uint64_t outer, uint64_t row_bytes, uint32_t box_inner, uint32_t box_outer) {
  cuuint64_t dims[2] = {(cuuint64_t)inner, (cuuint64_t)outer};
  cuuint64_t strides[1] = {(cuuint64_t)row_bytes};
  cuuint32_t box[2] = {box_inner, box_outer};
  cuuint32_t es[2] = {1, 1};
  CUresult r = get_encode()(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
}

// x [256, 8192] bf16 contiguous (16-byte aligned), wp = W packed [(4096/128) * 128 * 128, 64] bf16 (tile (nblk, kt) = 128 contiguous rows of 64 k),
// out [256, 4096] bf16
void pooler256a_run(torch::Tensor x, torch::Tensor wp, torch::Tensor out) {
  TORCH_CHECK(x.size(0) == 256 && x.size(1) == KDIM, "pooler256a: x must be [256, 8192]");
  TORCH_CHECK(x.is_contiguous() && ((uintptr_t)x.data_ptr() % 16) == 0, "pooler256a: x must be contiguous and 16-byte aligned");
  TORCH_CHECK(out.size(0) == 256 && out.size(1) == NDIM && out.is_contiguous(), "pooler256a: out must be [256, 4096]");
  TORCH_CHECK(wp.size(0) == (NDIM / 128) * KT * 128 && wp.size(1) == 64, "pooler256a: wp must be [524288, 64]");
  static bool inited = false;
  if (!inited) {
    cudaError_t e = cudaFuncSetAttribute((const void*)pooler256a_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute failed: ", cudaGetErrorString(e));
    inited = true;
  }
  CUtensorMap tx, tw;
  make_map2d(&tx, x.data_ptr(), KDIM, 256, (uint64_t)KDIM * 2, 64, 64);
  make_map2d(&tw, wp.data_ptr(), 64, (uint64_t)wp.size(0), 128, 64, 128);
  pooler256a_kernel<<<128, 160, SMEM_BYTES, at::cuda::getCurrentCUDAStream()>>>(tx, tw, (unsigned short*)out.data_ptr());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
'''
    CPP_SRC = """#include <torch/extension.h>
void pooler256a_run(torch::Tensor x, torch::Tensor wp, torch::Tensor out);"""
    _ext = load_inline(name="hp_pooler256_Af", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["pooler256a_run"],
                       extra_cuda_cflags=["-O3", "-std=c++20"], verbose=False)

    def prepare(weights):
        w = weights["pooler"].contiguous()
        nt = w.shape[0] // 128
        kt = w.shape[1] // 64
        return {"wp": w.view(nt, 128, kt, 64).permute(0, 2, 1, 3).contiguous().view(nt * kt * 128, 64)}

    def kernel_fn(data, state):
        x = data["x"]
        if not x.is_contiguous() or x.data_ptr() % 16 != 0:
            x = x.clone(memory_format=torch.contiguous_format)
        out = torch.empty((256, 4096), dtype=torch.bfloat16, device=x.device)
        _ext.pooler256a_run(x, state["wp"], out)
        return out

    return {"prepare": prepare, "kernel_fn": kernel_fn}


# ======== hp module hp_pu128 (from work/sweep128/hp_pu128s_mod.py) ========
HP_NAME = "hp_pu128"
HP_CELLS = [("pooler", 128), ("unpooler", 128)]
HP_FACTORY = "_make_hp_pu128"

_HP_PU128_CUDA = r'''#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <cstdint>
#include <cstring>
#include <type_traits>

// Hand-written TMA + wgmma kernel for the m=128 pooler (N=4096, K=8192) and unpooler (N=8192, K=4096):
//   out[128, N] (bf16) = x[128, K] (bf16) @ W[N, K]^T, fp32 accumulation, W repacked in prepare() as 64-column k-tiles of TN rows.
//   CTA tile: 64 tokens x TN W rows, full K; grid (2, N/TN) (blockIdx.x = token tile, blockIdx.y = W row tile); no cluster, no multicast:
//   every CTA loads its own x tile (64 tokens x k64, 8 KB) and its own full W tile (TN rows x k64) per stage with plain 2-D tensor TMA
//   (128 B swizzle) into a STAGES-deep smem ring. Per-stage full barrier (producer arrive.expect_tx(A+B bytes), completed by the two TMA ops)
//   and empty barrier (4 arrivals = the 4 consumer warps). Warp 4 / 5 = producers (lane 0 issues the TMA ops, stage kt handled by warp kt%2,
//   first EARLY stages issued by warp 4 straight after it initialises their barriers), warps 0-3 = ONE consumer warpgroup issuing SS wgmma
//   m64nTNk16 (bf16 in, fp32 accumulate), two accumulator chains (k16 slices alternate), whole k loop unrolled over the ring slots.
//   Epilogue: acc -> bf16x2 -> smem staging -> 16 B st.global rows (full TN*2 B row segments).
//   Per cell: DUAL = two accumulator chains (pooler) or one (unpooler); NPROD = producer warps (pooler 2, unpooler 1; stage kt handled by warp kt % NPROD).
//   KMAJ: W tile order in global memory is [k_tile][n_tile][TN][64] (k-major) instead of [n_tile][k_tile][TN][64].

#define A_BYTES 8192   // 64 tokens x 64 k x 2 B

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
// blocking wait with a deadlock guard (traps after ~4M polls instead of hanging)
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\n.reg .u32 cnt;\nmov.u32 cnt, 0;\nLAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra DONE;\nadd.u32 cnt, cnt, 1;\nsetp.gt.u32 P1, cnt, 4000000;\n@P1 trap;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ uint32_t mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n.reg .pred P1;\nmbarrier.test_wait.parity.shared::cta.b64 P1, [%1], %2;\nselp.u32 %0, 1, 0, P1;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok;
}
__device__ __forceinline__ void mbar_arrive_local_rlx(uint32_t bar) { asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const void* tmap, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)tmap), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
// wgmma shared-memory matrix descriptor: 128 B swizzle, 8-row core-matrix groups 1024 B apart (SBO 1024), K-major
__device__ __forceinline__ uint64_t make_desc(uint32_t a) {
  uint64_t d = 0;
  d |= (uint64_t)((a & 0x3FFFFu) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
__device__ __forceinline__ uint32_t pk(float a, float b) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a)); return r; }
template <int N>
__device__ __forceinline__ void fence_acc(float* d) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
//WGMMA//
template <int I, int N, class F>
__device__ __forceinline__ void static_for(F&& f) {
  if constexpr (I < N) { f(std::integral_constant<int, I>{}); static_for<I + 1, N>(f); }
}

// TN: W rows per CTA (64 or 128). STAGES: ring depth. NKT: k64 tiles (K/64). WFIRST: issue the W op before the x op.
// EARLY: number of leading stages the producer issues right after initialising their barriers. EPI: 0 = staging aliases the ring (CTA-wide
// barriers), 1 = dedicated per-warp staging. KMAJ: k-major W tile order.
template <int TN, int STAGES, int NKT, bool WFIRST, int EARLY, int EPI, bool KMAJ, bool DUAL, int NPROD>
__global__ void __launch_bounds__(128 + 32 * NPROD, 1)
pu_kernel(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmW, uint8_t* __restrict__ out, int N) {
  constexpr int LAG = 2;                 // wgmma groups left in flight when a stage is released
  constexpr int B_BYTES = TN * 128;
  constexpr int NACC = TN / 2;           // fp32 accumulators per thread per chain (64 x TN / 128 threads)
  constexpr int NS = TN / 8;             // 16 B chunks per staged row
  constexpr int PW = (NS * 4) % 8 == 4 ? NS * 4 : NS * 4 + 4;   // staging pitch in 32-bit words (== 4 mod 8: conflict-free fragment stores)
  extern __shared__ unsigned char smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t base = (raw + 1023u) & ~1023u;
  const uint32_t sA = base;
  const uint32_t sB = base + STAGES * A_BYTES;
  const uint32_t fullb = sB + STAGES * B_BYTES;
  const uint32_t emptyb = fullb + STAGES * 8;
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = tid >> 5;
  const int m_blk = blockIdx.x, n_blk = blockIdx.y;
  const int nt_tiles = (int)gridDim.y;
  auto wrow = [&](int kt) { return KMAJ ? (kt * nt_tiles + n_blk) * TN : (n_blk * NKT + kt) * TN; };

  // Warp 4 / lane 0 (producer): prefetch the tensor maps, initialise the first EARLY full barriers and issue their loads immediately, then
  // initialise the remaining barriers. Everybody joins at the __syncthreads below.
  if (warp == 4 && lane == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmX) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmW) : "memory");
#pragma unroll
    for (int kt = 0; kt < EARLY; ++kt) mbar_init(fullb + 8 * kt, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#pragma unroll
    for (int kt = 0; kt < EARLY; ++kt) {
      const uint32_t fb = fullb + 8 * kt;
      mbar_expect_tx(fb, A_BYTES + B_BYTES);
      if (WFIRST) tma_load_2d(sB + kt * B_BYTES, &tmW, 0, wrow(kt), fb);
      tma_load_2d(sA + kt * A_BYTES, &tmX, kt * 64, m_blk * 64, fb);
      if (!WFIRST) tma_load_2d(sB + kt * B_BYTES, &tmW, 0, wrow(kt), fb);
    }
    for (int s = EARLY; s < STAGES; ++s) mbar_init(fullb + 8 * s, 1);
    for (int s = 0; s < STAGES; ++s) mbar_init(emptyb + 8 * s, 4);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncwarp();
  __syncthreads();

  if (warp >= 4) {
    // ------------------------------- producers: warps 4, 5 (lane 0 issues) -------------------------------
    if (lane == 0 && warp - 4 < NPROD) {
      const int pw = warp - 4;
      for (int kt = EARLY + ((pw - EARLY % NPROD + NPROD) % NPROD); kt < NKT; kt += NPROD) {
        const int s = kt % STAGES;
        if (kt >= STAGES) mbar_wait(emptyb + 8 * s, ((kt / STAGES) - 1) & 1);
        const uint32_t fb = fullb + 8 * s;
        mbar_expect_tx(fb, A_BYTES + B_BYTES);
        if (WFIRST) tma_load_2d(sB + s * B_BYTES, &tmW, 0, wrow(kt), fb);
        tma_load_2d(sA + s * A_BYTES, &tmX, kt * 64, m_blk * 64, fb);
        if (!WFIRST) tma_load_2d(sB + s * B_BYTES, &tmW, 0, wrow(kt), fb);
      }
    }
    return;
  }

  // ------------------------------- consumers: warps 0..3 (one warpgroup) -------------------------------
  float acc0[NACC], acc1[DUAL ? NACC : 1];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc0[i] = 0.f;
  if constexpr (DUAL) {
#pragma unroll
    for (int i = 0; i < NACC; ++i) acc1[i] = 0.f;
  }
  const uint64_t dA0 = make_desc(sA), dB0 = make_desc(sB);
  uint32_t ph = 0;
  bool ready = false;   // result of the look-ahead test of the CURRENT stage's full barrier
  auto do_stage = [&](auto IC, int kt) {
    constexpr int I = decltype(IC)::value;          // ring slot of this stage (compile-time)
    constexpr int INEXT = (I + 1) % STAGES;
    if (!ready) mbar_wait(fullb + 8 * I, ph);
    const uint32_t phn = (I + 1 == STAGES) ? (ph ^ 1u) : ph;
    ready = (kt + 1 < NKT) ? (mbar_test(fullb + 8 * INEXT, phn) != 0u) : true;   // look-ahead: is the next stage already here?
    const uint64_t dA = dA0 + (uint64_t)((I * A_BYTES) >> 4);
    const uint64_t dB = dB0 + (uint64_t)((I * B_BYTES) >> 4);
    fence_acc<NACC>(acc0); if constexpr (DUAL) fence_acc<NACC>(acc1);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      if (DUAL && (kk & 1)) WG<TN>::go(acc1, dA + 2 * kk, dB + 2 * kk);
      else WG<TN>::go(acc0, dA + 2 * kk, dB + 2 * kk);
    }
    wg_commit();
    wg_wait<LAG>();
    fence_acc<NACC>(acc0); if constexpr (DUAL) fence_acc<NACC>(acc1);
    if (kt >= LAG && (kt - LAG) + STAGES < NKT) {
      // the slot of stage kt-LAG is fully consumed by this warp's wgmma: release it (only slots that will be refilled)
      constexpr int SR = ((I - LAG) % STAGES + STAGES) % STAGES;
      if (lane == 0) mbar_arrive_local_rlx(emptyb + 8 * SR);
      __syncwarp();
    }
  };
  for (int rd = 0; rd < NKT / STAGES; ++rd) {
    static_for<0, STAGES>([&](auto ic) { do_stage(ic, rd * STAGES + decltype(ic)::value); });
    ph ^= 1u;
  }
  static_for<0, NKT % STAGES>([&](auto ic) { do_stage(ic, (NKT / STAGES) * STAGES + decltype(ic)::value); });
  wg_wait<0>();
  fence_acc<NACC>(acc0);
  if constexpr (DUAL) {
    fence_acc<NACC>(acc1);
#pragma unroll
    for (int i = 0; i < NACC; ++i) acc0[i] += acc1[i];
  }

  // ------------------------------- epilogue -------------------------------
  const int row0 = warp * 16 + (lane >> 2);
  const int q4 = lane & 3;
  const long long m_base = (long long)m_blk * 64;
  const long long n_base = (long long)n_blk * TN;
  if constexpr (EPI == 0) {
    bar_sync(2, 128);                    // every consumer warp is done reading the ring
    const uint32_t stage_s = base;       // staging tile aliases the ring
#pragma unroll
    for (int sidx = 0; sidx < NS; ++sidx) {
      const uint32_t w0 = pk(acc0[4 * sidx + 0], acc0[4 * sidx + 1]);
      const uint32_t w1 = pk(acc0[4 * sidx + 2], acc0[4 * sidx + 3]);
      asm volatile("st.shared.b32 [%0], %1;" :: "r"(stage_s + ((row0 * PW + sidx * 4 + q4) << 2)), "r"(w0) : "memory");
      asm volatile("st.shared.b32 [%0], %1;" :: "r"(stage_s + (((row0 + 8) * PW + sidx * 4 + q4) << 2)), "r"(w1) : "memory");
    }
    bar_sync(1, 128);
#pragma unroll
    for (int it = 0; it < (64 * NS) / 128; ++it) {
      const int idx = it * 128 + tid;
      const int crow = idx / NS, cslot = idx % NS;
      uint32_t a, b, c, d;
      asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(stage_s + ((crow * PW + cslot * 4) << 2)));
      uint8_t* gp = out + ((m_base + crow) * (long long)N + n_base + cslot * 8) * 2;
      asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(gp), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
    }
  } else {
    // dedicated staging buffer (not aliasing the ring); every warp stages and stores its own 16 rows: only __syncwarp
    const uint32_t stage_s = (emptyb + STAGES * 8 + 15u) & ~15u;
#pragma unroll
    for (int sidx = 0; sidx < NS; ++sidx) {
      const uint32_t w0 = pk(acc0[4 * sidx + 0], acc0[4 * sidx + 1]);
      const uint32_t w1 = pk(acc0[4 * sidx + 2], acc0[4 * sidx + 3]);
      asm volatile("st.shared.b32 [%0], %1;" :: "r"(stage_s + ((row0 * PW + sidx * 4 + q4) << 2)), "r"(w0) : "memory");
      asm volatile("st.shared.b32 [%0], %1;" :: "r"(stage_s + (((row0 + 8) * PW + sidx * 4 + q4) << 2)), "r"(w1) : "memory");
    }
    __syncwarp();
#pragma unroll
    for (int it = 0; it < (16 * NS) / 32; ++it) {
      const int idx = it * 32 + lane;
      const int crow = warp * 16 + idx / NS, cslot = idx % NS;
      uint32_t a, b, c, d;
      asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(stage_s + ((crow * PW + cslot * 4) << 2)));
      uint8_t* gp = out + ((m_base + crow) * (long long)N + n_base + cslot * 8) * 2;
      asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(gp), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
    }
  }
}

typedef CUresult (*EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
                             CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncodeFn get_encode() {
  static EncodeFn fn = nullptr;
  if (!fn) {
    void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
    if (!h) h = dlopen("libcuda.so.1", RTLD_LAZY);
    TORCH_CHECK(h != nullptr, "cannot dlopen libcuda.so.1");
    fn = (EncodeFn)dlsym(h, "cuTensorMapEncodeTiled");
    TORCH_CHECK(fn != nullptr, "cannot find cuTensorMapEncodeTiled");
  }
  return fn;
}

template <int TN, int STAGES, int NKT, bool WFIRST, int EARLY, int EPI, bool KMAJ, bool DUAL, int NPROD>
static void launch_cfg(const CUtensorMap& tmx, const CUtensorMap& tmw, uint8_t* out, int N, cudaStream_t s) {
  constexpr int PWw = ((TN / 8) * 4) % 8 == 4 ? (TN / 8) * 4 : (TN / 8) * 4 + 4;
  constexpr int smem = 1024 + STAGES * (A_BYTES + TN * 128) + 2 * STAGES * 8 + 128 + (EPI == 1 ? 64 * 4 * PWw : 0);
  static_assert(smem <= 232448, "smem");
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute((const void*)pu_kernel<TN, STAGES, NKT, WFIRST, EARLY, EPI, KMAJ, DUAL, NPROD>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    init = true;
  }
  dim3 grid(2, N / TN);
  pu_kernel<TN, STAGES, NKT, WFIRST, EARLY, EPI, KMAJ, DUAL, NPROD><<<grid, 128 + 32 * NPROD, smem, s>>>(tmx, tmw, out, N);
}

// x [128, K] bf16 row-major, wp = packed W (see KMAJ), out [128, N] bf16. pooler: K = 8192, N = 4096 (TN = 64); unpooler: K = 4096, N = 8192 (TN = 128).
void pu_run(at::Tensor x, at::Tensor wp, at::Tensor out) {
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)out.size(1);
  TORCH_CHECK(M == 128, "m must be 128");
  TORCH_CHECK(((uintptr_t)x.data_ptr() & 15) == 0 && ((uintptr_t)wp.data_ptr() & 15) == 0 && ((uintptr_t)out.data_ptr() & 15) == 0, "alignment");
  const bool pooler = (K == 8192 && N == 4096);
  const bool unpooler = (K == 4096 && N == 8192);
  TORCH_CHECK(pooler || unpooler, "unsupported shape");
  const int TN = pooler ? 64 : 128;
  TORCH_CHECK((int64_t)wp.size(0) == (int64_t)N * (K / 64) && wp.size(1) == 64, "bad packed W shape");
  CUtensorMap tmx, tmw;
  {
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)M};
    cuuint64_t strides[1] = {(cuuint64_t)K * 2};
    cuuint32_t box[2] = {64, 64};
    cuuint32_t es[2] = {1, 1};
    CUresult r = get_encode()(&tmx, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                              CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "encode x failed ", (int)r);
  }
  {
    // packed W as a [rows, 64] bf16 matrix (128 B rows); one stage = TN consecutive rows
    cuuint64_t dims[2] = {64, (cuuint64_t)wp.size(0)};
    cuuint64_t strides[1] = {128};
    cuuint32_t box[2] = {64, (cuuint32_t)TN};
    cuuint32_t es[2] = {1, 1};
    CUresult r = get_encode()(&tmw, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, wp.data_ptr(), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                              CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "encode w failed ", (int)r);
  }
  cudaStream_t s = c10::cuda::getCurrentCUDAStream();
  uint8_t* o = (uint8_t*)out.data_ptr();
  if (pooler) launch_cfg<64, 12, 128, true, 4, 0, true, true, 2>(tmx, tmw, o, N, s);
  else launch_cfg<128, 9, 64, false, 4, 0, false, false, 1>(tmx, tmw, o, N, s);
}
'''


def _hp_pu128_gen_wgmma(ns):
    out = ["template <int N> struct WG;\n"]
    for n in ns:
        nr = n // 2
        regs = ", ".join("%%%d" % i for i in range(nr))
        outs = ", ".join('"+f"(d[%d])' % i for i in range(nr))
        out.append(
            "template <> struct WG<%d> {\n"
            "  static __device__ __forceinline__ void go(float* d, uint64_t da, uint64_t db) {\n"
            '    asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\n"\n'
            '      "wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, %%%d, %%%d, p, 1, 1, 0, 0;\\n}\\n"\n'
            "      : %s\n"
            '      : "l"(da), "l"(db), "r"(1));\n'
            "  }\n};\n" % (n, nr + 2, n, regs, nr, nr + 1, outs))
    return "".join(out)


def _make_hp_pu128():
    # Hand-written TMA + wgmma PTX kernels for the m=128 pooler (N=4096, K=8192) and unpooler (N=8192, K=4096): CTA tile 64 tokens x TN W rows
    # (TN = 64 / 128), full K, no cluster / multicast: each CTA streams its own W tile and x tile with 2-D tensor TMA through a STAGES-deep
    # mbarrier ring (producer warps issue cp.async.bulk.tensor), one consumer warpgroup issues SS wgmma m64nTNk16 (fp32 accumulate),
    # bf16 epilogue through smem + 16 B st.global rows. W is repacked in prepare() into 64-column k-tiles of TN rows
    # (pooler: k-major tile order [k_tile][n_tile]; unpooler: [n_tile][k_tile]).
    import os

    import torch
    from torch.utils.cpp_extension import load_inline

    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    cpp = "void pu_run(at::Tensor x, at::Tensor wp, at::Tensor out);"
    src = _HP_PU128_CUDA.replace("//WGMMA//", _hp_pu128_gen_wgmma((64, 128)))
    _ext = load_inline(name="hp_pu128s_v1", cpp_sources=cpp, cuda_sources=src, functions=["pu_run"],
                       extra_cuda_cflags=["-O3", "-std=c++20"], verbose=False)
    _CELLS = {"pooler": (4096, 8192, 64), "unpooler": (8192, 4096, 128)}

    def _pack(w, tile_n, k_major, k_tile=64):
        N, K = w.shape
        nt = N // tile_n
        kt = K // k_tile
        v = w.view(nt, tile_n, kt, k_tile)
        v = v.permute(2, 0, 1, 3) if k_major else v.permute(0, 2, 1, 3)
        return v.contiguous().view(nt * kt * tile_n, k_tile)

    def prepare(weights):
        st = {}
        for layer, (N, K, TN) in _CELLS.items():
            w = weights[layer]
            assert tuple(w.shape) == (N, K) and w.dtype == torch.bfloat16
            st[layer] = _pack(w.contiguous(), TN, layer == "pooler")
        for layer, (N, K, TN) in _CELLS.items():      # warm: set the smem attributes once
            x0 = torch.zeros((128, K), dtype=torch.bfloat16, device="cuda")
            o0 = torch.empty((128, N), dtype=torch.bfloat16, device="cuda")
            _ext.pu_run(x0, st[layer], o0)
        torch.cuda.current_stream().synchronize()
        return st

    def kernel_fn(data, state):
        x = data["x"]
        layer = data["config"]["layer"]
        if not x.is_contiguous() or x.data_ptr() % 16 != 0:
            x = x.clone(memory_format=torch.contiguous_format)
        N = _CELLS[layer][0]
        out = torch.empty((128, N), dtype=torch.bfloat16, device=x.device)
        _ext.pu_run(x, state[layer], out)
        return out

    return {"prepare": prepare, "kernel_fn": kernel_fn}


# ======== hp module hp_qkv256 (from work/sweep128/hp_qkv256_r4c_k.py) ========
HP_NAME = "hp_qkv256"
HP_CELLS = [("qkv_gate", 256)]
HP_FACTORY = "_make_hp_qkv256"


def _make_hp_qkv256():
    # qkv_gate m=256 (N=2304, K=8192): hand-written TMA + wgmma kernel (CUDA C++ with inline PTX only).
    # CTA tile 128 tokens x 80 features; the K range is split in two halves between the two CTAs of a cluster pair (DSMEM st.async exchange of the
    # fp32 partial tiles, mbarrier complete_tx; no global scratch, no state between launches); the W tile is multicast between the two token tiles
    # (cluster (2,1,2), grid (2,29,2) = 116 CTAs); 8-stage ring of 26 KB (x tile 16 KB + W tile 10 KB); warp 8 = TMA producer;
    # 2 consumer warpgroups issue SS wgmma m64n80k16 (bf16 inputs, fp32 accumulate); one rounding to bf16 at the output store.
    import os

    import torch
    from torch.utils.cpp_extension import load_inline

    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    CUDA_SRC = r'''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <stdint.h>

// hp_qkv256: qkv_gate m=256 (N=2304, K=8192), hand-written TMA + wgmma kernel (CUDA C++ with inline PTX only).
// CTA tile 128 tokens x 80 features; the K range is split in two halves between the two CTAs of a cluster pair (z); the W tile is multicast between
// the two token tiles (x); cluster (2,1,2), grid (2,29,2) = 116 CTAs; 384 threads: WG0/WG1 = consumers (64 tokens each, SS wgmma m64n80k16,
// bf16 inputs, fp32 accumulate), warp 8 = TMA producer. 8-stage ring of 26 KB (x tile 16 KB + W tile 10 KB).
// Epilogue: every warp sends the 5 column groups owned by the K-peer as fp32 (st.async.v4 + mbarrier complete_tx into the peer's shared memory),
// waits for its own 2560 B slice, adds, rounds once to bf16 (cvt.rn.bf16x2.f32) and stores its 16 rows x 80 B itself.
// The fp32 receive slices and the staging rows live in the A tiles of ring slots 0 and 1 (A region bytes 0..20479): their last use is tile 56/57,
// the peer is told by a remote mbarrier arrive (bar_rbf) before it may write into them. No global scratch, no counters, no state between launches.
#define HQ_N 2304
#define HQ_K 8192
#define BN 80
#define NTILE 29
#define KTH 64
#define KT 128
#define STG 8
#define EARLY 4
#define A_B 16384
#define W_B 10240
#define OFF_A 0
#define OFF_W (STG * A_B)
#define OFF_BAR (OFF_W + STG * W_B)
#define SMEM_ALLOC (OFF_BAR + 256 + 1024)
#define PW 20
#define WAIT_HINT 100000
// W tile row of K-step kk of this CTA in the repacked W: [n-tile][k-tile][80][64]
#define WROW(kk) ((((kh * KTH + (kk)) * NTILE) + nblk) * 80)   // K-major tile order [k_tile][n_tile][80][64]

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t b, uint32_t cnt) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(cnt) : "memory");
}
__device__ __forceinline__ void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t b, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(bytes) : "memory");
}
// Bounded waits: try_wait with a suspend-time hint; after 200000 failed tries the CTA traps (a hung pipeline fails loudly instead of hanging).
__device__ __forceinline__ void mbar_wait(uint32_t b, uint32_t parity) {
asm volatile(
"{\n.reg .pred P1;\n.reg .u32 cnt;\n.reg .u32 hint;\nmov.u32 cnt, 0;\nmov.u32 hint, %2;\n"
"HQ_WAIT_LOOP:\n"
"mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, hint;\n"
"@P1 bra HQ_WAIT_DONE;\n"
"add.u32 cnt, cnt, 1;\n"
"setp.gt.u32 P1, cnt, 200000;\n"
"@P1 trap;\n"
"bra HQ_WAIT_LOOP;\n"
"HQ_WAIT_DONE:\n}\n" :: "r"(b), "r"(parity), "n"(WAIT_HINT) : "memory");
}
__device__ __forceinline__ void mbar_wait_acqcl(uint32_t b, uint32_t parity) {
asm volatile(
"{\n.reg .pred P1;\n.reg .u32 cnt;\n.reg .u32 hint;\nmov.u32 cnt, 0;\nmov.u32 hint, %2;\n"
"HQ_WAITC_LOOP:\n"
"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1, hint;\n"
"@P1 bra HQ_WAITC_DONE;\n"
"add.u32 cnt, cnt, 1;\n"
"setp.gt.u32 P1, cnt, 200000;\n"
"@P1 trap;\n"
"bra HQ_WAITC_LOOP;\n"
"HQ_WAITC_DONE:\n}\n" :: "r"(b), "r"(parity), "n"(WAIT_HINT) : "memory");
}
__device__ __forceinline__ void mbar_arrive_cluster(uint32_t bar, uint32_t rank) {
asm volatile("{\n.reg .b32 ra;\nmapa.shared::cluster.u32 ra, %0, %1;\nmbarrier.arrive.shared::cluster.b64 _, [ra];\n}\n" :: "r"(bar), "r"(rank) : "memory");
}
__device__ __forceinline__ void mbar_arrive_rel_cl(uint32_t remote_bar) {
asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(remote_bar) : "memory");
}
__device__ __forceinline__ uint32_t mapa(uint32_t addr, uint32_t rank) {
uint32_t r;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
return r;
}
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
__device__ __forceinline__ void tma_load_x(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
asm volatile(
"cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
:: "r"(dst), "l"((uint64_t)map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void tma_load_mc(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, uint16_t mask) {
asm volatile(
"cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%3, %4}], [%2], %5;"
:: "r"(dst), "l"((uint64_t)map), "r"(bar), "r"(c0), "r"(c1), "h"(mask) : "memory");
}
__device__ __forceinline__ void prefetch_tmap(const CUtensorMap* map) {
asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)map) : "memory");
}
__device__ __forceinline__ void st_async_v4(uint32_t dst, uint32_t rbar, float a, float b, float c, float d) {
asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(dst), "r"(__float_as_uint(a)), "r"(__float_as_uint(b)), "r"(__float_as_uint(c)), "r"(__float_as_uint(d)), "r"(rbar) : "memory");
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
uint32_t r;
asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
return r;
}
// SS wgmma m64n80k16 (bf16 x bf16 -> fp32): descriptors built from the 32-bit start-address fields with the constant high word 0x40000040
// (leading-dim byte offset field 64 = 1024 B, 128 B swizzle).
__device__ __forceinline__ void wgmma80(float (&d)[40], uint32_t alo, uint32_t blo) {
  asm volatile("{\n.reg .pred p;\n.reg .b32 hi;\n.reg .b64 da, db;\nmov.b32 hi, 0x40000040;\nmov.b64 da, {%40, hi};\nmov.b64 db, {%41, hi};\nsetp.ne.b32 p, %42, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, da, db, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
    : "r"(alo), "r"(blo), "r"(1));
}

// ---- per-warp epilogue helpers: receive slices of 2560 B per warp (5 chunks of 512 B), staging rows of the warp at the start of its slice
template <int KH>
__device__ __forceinline__ void epi_store_w(const uint32_t* stage_w, uint16_t* out, int rbase, int lane, int mblk, int nblk) {
#pragma unroll
for (int it = 0; it < 3; ++it) {
const int idx = it * 32 + lane;
if (idx < 80) {
const int lr = idx / 5, cslot = idx - lr * 5;
const int gcol = nblk * BN + (KH * 5 + cslot) * 8;
if (gcol < HQ_N) {
const uint4 v = *reinterpret_cast<const uint4*>(stage_w + lr * PW + cslot * 4);
*reinterpret_cast<uint4*>(out + (size_t)(mblk * 128 + rbase + lr) * HQ_N + gcol) = v;
}
}
}
}

template <int KH>
__device__ __forceinline__ void epi_send_w(const float (&acc)[40], uint32_t rb_w_remote, uint32_t xb_remote, int lane) {
#pragma unroll
for (int k = 0; k < 5; ++k) {
const int g = (1 - KH) * 5 + k;
st_async_v4(rb_w_remote + (uint32_t)(k * 512 + lane * 16), xb_remote, acc[4 * g + 0], acc[4 * g + 1], acc[4 * g + 2], acc[4 * g + 3]);
}
}
template <int KH>
__device__ __forceinline__ void epi_reduce_w(const float (&acc)[40], const uint8_t* rbw, uint32_t* stage_w, int lane) {
float4 p[5];
#pragma unroll
for (int k = 0; k < 5; ++k) p[k] = *reinterpret_cast<const float4*>(rbw + k * 512 + lane * 16);
__syncwarp();   // all lanes of this warp hold their words in registers: the staging rows overwrite this warp's slice
const int lr = lane >> 2, q4 = lane & 3;
#pragma unroll
for (int k = 0; k < 5; ++k) {
const int g = KH * 5 + k;
const float v0 = acc[4 * g + 0] + p[k].x, v1 = acc[4 * g + 1] + p[k].y, v2 = acc[4 * g + 2] + p[k].z, v3 = acc[4 * g + 3] + p[k].w;
stage_w[lr * PW + k * 4 + q4] = pack_bf16(v0, v1);
stage_w[(lr + 8) * PW + k * 4 + q4] = pack_bf16(v2, v3);
}
}

// Parameter 3 (unused_wp) is not read by the kernel; it is kept so that the kernel parameter layout is identical to the judged r4 build.
__global__ void __cluster_dims__(2, 1, 2) __launch_bounds__(384, 1)
hpq_kernel(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmW80, const __grid_constant__ CUtensorMap tmW40, const uint8_t* __restrict__ unused_wp, uint16_t* __restrict__ out) {
extern __shared__ uint8_t smem_raw[];
const uint32_t sraw = smem_u32(smem_raw);
const uint32_t sbase = (sraw + 1023u) & ~1023u;
uint8_t* smem = smem_raw + (sbase - sraw);
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int mblk = blockIdx.x, nblk = blockIdx.y, kh = blockIdx.z;
const uint32_t rank = (uint32_t)(mblk + 2 * kh);
const uint32_t bar_full = sbase + OFF_BAR;
const uint32_t bar_empty = bar_full + 8 * STG;
const uint32_t bar_x = bar_empty + 8 * STG;

// Prologue: the producer thread initialises only the barriers of the early stages and issues the early loads (not multicast) immediately;
// thread 0 initialises the rest in parallel; one CTA barrier + the relaxed cluster barrier close the prologue.
if (warp == 8 && lane == 0) {
prefetch_tmap(&tmX); prefetch_tmap(&tmW80); prefetch_tmap(&tmW40);
#pragma unroll
for (int s = 0; s < EARLY; ++s) mbar_init(bar_full + 8 * s, 1);
fence_barrier_init();
#pragma unroll
for (int k = 0; k < EARLY; ++k) {
mbar_expect_tx(bar_full + 8 * k, A_B + W_B);
tma_load_x(sbase + OFF_W + k * W_B, &tmW80, bar_full + 8 * k, 0, WROW(k));
tma_load_x(sbase + OFF_A + k * A_B, &tmX, bar_full + 8 * k, (kh * KTH + k) * 64, mblk * 128);
}
} else if (tid == 0) {
#pragma unroll
for (int s = EARLY; s < STG; ++s) mbar_init(bar_full + 8 * s, 1);
#pragma unroll
for (int s = 0; s < STG; ++s) mbar_init(bar_empty + 8 * s, 16);
#pragma unroll
for (int w = 0; w < 8; ++w) { mbar_init(bar_x + 8 * w, 1); mbar_expect_tx(bar_x + 8 * w, 2560); }
mbar_init(bar_x + 64, 8);
fence_barrier_init();
}
__syncthreads();
cl_arrive_relaxed();
cl_wait();

if (warp == 8) {
if (lane == 0) {
// producer: stages EARLY.. of this CTA's K half; x tile by tensor TMA, W tile half (40 of 80 rows) by tensor TMA multicast to both token tiles
const uint16_t mask = (uint16_t)(3u << (2 * kh));
int s = EARLY % STG;
uint32_t ph = (EARLY >= STG) ? 1u : 0u;   // round parity of the stage the loop starts at
for (int k = EARLY; k < KTH; ++k) {
mbar_wait(bar_empty + 8 * s, ph ^ 1u);
mbar_expect_tx(bar_full + 8 * s, A_B + W_B);
tma_load_mc(sbase + OFF_W + s * W_B + mblk * (W_B / 2), &tmW40, bar_full + 8 * s, 0, WROW(k) + mblk * 40, mask);
tma_load_x(sbase + OFF_A + s * A_B, &tmX, bar_full + 8 * s, (kh * KTH + k) * 64, mblk * 128);
if (++s == STG) { s = 0; ph ^= 1u; }
}
}
__syncwarp();
cl_arrive_relaxed();
cl_wait();
} else if (warp < 8) {
const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
const uint32_t peer_m = rank ^ 1u;
const uint32_t peer_k = rank ^ 2u;
// rem_empty (the M-peer's empty-barrier base) is not used by this configuration; the declaration is kept on purpose so that ptxas assigns the same
// uniform registers as in the judged r4 build (SASS byte-identical, checked with cuobjdump).
const uint32_t rem_empty = mapa(bar_empty, peer_m); (void)rem_empty;
const uint32_t rbf_remote = mapa(bar_x + 64, peer_k);
const uint32_t dA0 = (((sbase + OFF_A + wg * 8192) & 0x3FFFFu) >> 4) | 0x10000u;
const uint32_t dB0 = (((sbase + OFF_W) & 0x3FFFFu) >> 4) | 0x10000u;
float acc[40];
#pragma unroll
for (int i = 0; i < 40; ++i) acc[i] = 0.f;
// consumer loop, unrolled over the 8 stages of the ring: stage index, barrier addresses and descriptor offsets are compile-time constants
const uint32_t rel_rank = (rank & ~1u) | (uint32_t)(lane ^ (int)(rank & 1u));
uint32_t phl = 0;
#pragma unroll 1
for (int kb = 0; kb < KTH; kb += STG) {
#pragma unroll
for (int j = 0; j < STG; ++j) {
const int k = kb + j;
if (k < KTH) {
mbar_wait(bar_full + 8 * j, phl);
wg_fence();
const uint32_t dA = dA0 + (uint32_t)(j * (A_B >> 4));
const uint32_t dB = dB0 + (uint32_t)(j * (W_B >> 4));
#pragma unroll
for (int q = 0; q < 4; ++q) wgmma80(acc, dA + 2 * q, dB + 2 * q);
wg_commit();
wg_wait<1>();
if (k >= 1 && k - 1 < KTH - STG) {
if (lane < 2) mbar_arrive_cluster(bar_empty + 8 * ((j + STG - 1) % STG), rel_rank);
}
if (k == 59 && lane == 0) mbar_arrive_rel_cl(rbf_remote);   // tiles 56/57 (ring slots 0/1 = the receive buffer) are consumed by this warp
}
}
phl ^= 1u;
}
mbar_wait_acqcl(bar_x + 64, 0);   // the partner has consumed ring slots 0/1: our st.async into them is allowed (overlaps with the last tile's MMAs)
wg_wait<0>();
#pragma unroll
for (int i = 0; i < 40; ++i) asm volatile("" : "+f"(acc[i]) :: "memory");
// ---- exchange the partial tile with the K-half peer (DSMEM, fp32), reduce, round once to bf16, store: per warp, no CTA-wide barrier ----
const int cw = __shfl_sync(0xffffffffu, tid >> 5, 0);
const uint32_t rb_w_remote = mapa(sbase + OFF_A + cw * 2560, peer_k);
const uint32_t xb_remote = mapa(bar_x + 8 * cw, peer_k);
if (kh == 0) epi_send_w<0>(acc, rb_w_remote, xb_remote, lane); else epi_send_w<1>(acc, rb_w_remote, xb_remote, lane);
mbar_wait(bar_x + 8 * cw, 0);
cl_arrive_relaxed();
uint32_t* stage_w = reinterpret_cast<uint32_t*>(smem + OFF_A + cw * 2560);
if (kh == 0) epi_reduce_w<0>(acc, smem + OFF_A + cw * 2560, stage_w, lane); else epi_reduce_w<1>(acc, smem + OFF_A + cw * 2560, stage_w, lane);
__syncwarp();
if (kh == 0) epi_store_w<0>(stage_w, out, wg * 64 + (cw & 3) * 16, lane, mblk, nblk); else epi_store_w<1>(stage_w, out, wg * 64 + (cw & 3) * 16, lane, mblk, nblk);
cl_wait();
} else {
__syncwarp();
cl_arrive_relaxed();
cl_wait();
}
}

typedef CUresult (*EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncodeFn get_encode() {
static EncodeFn fn = nullptr;
if (!fn) {
void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
if (!h) h = dlopen("libcuda.so.1", RTLD_LAZY);
TORCH_CHECK(h != nullptr, "cannot dlopen libcuda.so.1");
fn = (EncodeFn)dlsym(h, "cuTensorMapEncodeTiled");
TORCH_CHECK(fn != nullptr, "cannot find cuTensorMapEncodeTiled");
}
return fn;
}

static CUtensorMap make_tmx(torch::Tensor& x) {
CUtensorMap tmx;
cuuint64_t dims[2] = {(cuuint64_t)HQ_K, (cuuint64_t)256};
cuuint64_t strides[1] = {(cuuint64_t)HQ_K * 2};
cuuint32_t box[2] = {64, 128};
cuuint32_t es[2] = {1, 1};
CUresult r = get_encode()(&tmx, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, es,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled(x) failed: ", (int)r);
return tmx;
}

static CUtensorMap make_tmw(torch::Tensor& w2, int rows) {
CUtensorMap tm;
cuuint64_t dims[2] = {64, (cuuint64_t)w2.size(0)};
cuuint64_t strides[1] = {128};
cuuint32_t box[2] = {64, (cuuint32_t)rows};
cuuint32_t es[2] = {1, 1};
CUresult r = get_encode()(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, w2.data_ptr(), dims, strides, box, es,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled(w) failed: ", (int)r);
return tm;
}

// x [256, 8192] bf16 (16-byte aligned), w2 = W repacked [29][128][80][64] bf16, out [256, 2304] bf16
void hpq_run(torch::Tensor x, torch::Tensor w2, torch::Tensor out) {
TORCH_CHECK(x.size(0) == 256 && x.size(1) == HQ_K, "hpq: x must be [256, 8192]");
CUtensorMap tmx = make_tmx(x);
CUtensorMap tmw80 = make_tmw(w2, 80);
CUtensorMap tmw40 = make_tmw(w2, 40);
static bool init = false;
if (!init) {
cudaError_t e = cudaFuncSetAttribute((const void*)hpq_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_ALLOC);
TORCH_CHECK(e == cudaSuccess, "hpq: cudaFuncSetAttribute failed");
init = true;
}
hpq_kernel<<<dim3(2, NTILE, 2), 384, SMEM_ALLOC, at::cuda::getCurrentCUDAStream()>>>(
tmx, tmw80, tmw40, reinterpret_cast<const uint8_t*>(w2.data_ptr()), reinterpret_cast<uint16_t*>(out.data_ptr()));
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
'''
    CPP_SRC = "void hpq_run(torch::Tensor x, torch::Tensor w2, torch::Tensor out);"
    _ext = load_inline(name="hp_qkv256_vcb561d45f_k", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["hpq_run"],
                       extra_cuda_cflags=["-O3", "-std=c++20"], verbose=False)

    def prepare(weights):
        W = weights["qkv_gate"]
        N, K = W.shape
        assert N == 2304 and K == 8192 and W.dtype == torch.bfloat16
        Wpad = torch.zeros((29 * 80, K), dtype=W.dtype, device=W.device)
        Wpad[:N] = W
        # tile-major repack: [n-tile 29][k-tile 128][80 rows][64] (lossless, zero rows beyond N), read by TMA boxes of 40/80 rows with SWIZZLE_128B
        w2 = Wpad.view(29, 80, K // 64, 64).permute(2, 0, 1, 3).contiguous().view(29 * (K // 64) * 80, 64)
        return {"w2": w2}

    def kernel_fn(data, state):
        x = data["x"]
        if not x.is_contiguous() or x.data_ptr() % 16 != 0:
            x = x.clone(memory_format=torch.contiguous_format)
        out = torch.empty((x.shape[0], 2304), dtype=torch.bfloat16, device=x.device)
        _ext.hpq_run(x, state["w2"], out)
        return out

    return {"prepare": prepare, "kernel_fn": kernel_fn}


# ======== hp module hp_qo128 (from work/hp_qo128/hp_qo128_mod_final.py) ========
HP_NAME = "hp_qo128"
HP_CELLS = [("qkv_gate", 128), ("o", 128)]
HP_FACTORY = "_make_hp_qo128"

_HPQ_CUDA = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <dlfcn.h>
#include <cstdint>
#include <cstring>

// hp_qo128: hand-written PTX (inline asm in CUDA C++) TMA + wgmma kernels for the m=128 cells
//   qkv_gate (N=2304, K=8192): 64-token x 80-row tile, K-split 2 over a cluster pair, W multicast over the token pair, DSMEM exchange,
//                              staged 16-byte st.global rows
//   o        (N=8192, K=1024): 64-token x 128-row tile, W multicast over the token pair, TMA bulk-store epilogue
// Block = 128 consumer threads (one warpgroup, SS wgmma m64nTNk16) + 2 producer warps (lane 0 issues TMA, stage k handled by warp k%2).
// Cluster = (2, 1, CS): x = token tile (W multicast pair), z = K rank.

static constexpr int kNProd = 2;          // producer warps
static constexpr int kHint = 100000;      // try_wait suspend-time hint
static constexpr int kSpinLimit = 3000000;  // watchdog: trap instead of hanging

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt) : "memory");
}
__device__ __forceinline__ void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
// warp-wide release: lane 0 arrives on the barrier of its own CTA, lane 1 on the barrier of the pair partner (one convergent instruction)
__device__ __forceinline__ void mbar_release(uint32_t bar, uint32_t dst_rank, uint32_t lane) {
  asm volatile("{\n.reg .pred p;\n.reg .b32 ra;\nsetp.lt.u32 p, %2, 2;\nmapa.shared::cluster.u32 ra, %0, %1;\n@p mbarrier.arrive.shared::cluster.b64 _, [ra];\n}\n"
               :: "r"(bar), "r"(dst_rank), "r"(lane) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\n.reg .u32 cnt;\n.reg .u32 hint;\nmov.u32 cnt, 0;\nmov.u32 hint, %2;\n"
      "HP_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, hint;\n"
      "@P1 bra HP_DONE;\n"
      "add.u32 cnt, cnt, 1;\n"
      "setp.gt.u32 P1, cnt, %3;\n"
      "@P1 trap;\n"
      "bra HP_WAIT;\n"
      "HP_DONE:\n}\n" :: "r"(bar), "r"(parity), "n"(kHint), "n"(kSpinLimit) : "memory");
}
__device__ __forceinline__ void mbar_wait_cl(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\n.reg .u32 cnt;\n.reg .u32 hint;\nmov.u32 cnt, 0;\nmov.u32 hint, %2;\n"
      "HPC_WAIT:\n"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1, hint;\n"
      "@P1 bra HPC_DONE;\n"
      "add.u32 cnt, cnt, 1;\n"
      "setp.gt.u32 P1, cnt, %3;\n"
      "@P1 trap;\n"
      "bra HPC_WAIT;\n"
      "HPC_DONE:\n}\n" :: "r"(bar), "r"(parity), "n"(kHint), "n"(kSpinLimit) : "memory");
}
__device__ __forceinline__ void prefetch_tmap(const CUtensorMap* map) {
  asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)map) : "memory");
}
__device__ __forceinline__ void tma_load(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"((uint64_t)map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void tma_load_mc(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%4, %5}], [%2], %3;"
               :: "r"(dst), "l"((uint64_t)map), "r"(bar), "h"(mask), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void tma_store(const CUtensorMap* map, uint32_t smem, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%2, %3}], [%1];"
               :: "l"((uint64_t)map), "r"(smem), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_wait_acq() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ void bar_sync(int id, int nthreads) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(nthreads) : "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint64_t make_desc(uint32_t addr) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFFu) >> 4);
  d |= (uint64_t)1 << 16;      // LBO (unused for swizzled K-major)
  d |= (uint64_t)64 << 32;     // SBO = 1024 B
  d |= (uint64_t)1 << 62;      // 128 B swizzle
  return d;
}
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r;
  asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ void st_shared_b32(uint32_t addr, uint32_t v) {
  asm volatile("st.shared.b32 [%0], %1;" :: "r"(addr), "r"(v) : "memory");
}
__device__ __forceinline__ void ld_shared_v4(uint32_t addr, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr) : "memory");
}
__device__ __forceinline__ void ld_shared_v4f(uint32_t addr, float& a, float& b, float& c, float& d) {
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(a), "=f"(b), "=f"(c), "=f"(d) : "r"(addr) : "memory");
}
__device__ __forceinline__ void st_global_v4(void* p, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"((uint64_t)p), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
__device__ __forceinline__ void st_async_v4(uint32_t dst, uint32_t rbar, float a, float b, float c, float d) {
  asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(dst), "r"(__float_as_uint(a)), "r"(__float_as_uint(b)), "r"(__float_as_uint(c)), "r"(__float_as_uint(d)), "r"(rbar)
               : "memory");
}

template <int N> struct WG;
//WGMMA//

template <int TN, int CS, int NST, int EARLY, int DUAL, int KT>
struct Cfg {
  static constexpr int G = TN / 8;
  static constexpr int NS = KT / CS;                  // pipeline stages (64-K k-tiles) per CTA
  static constexpr int WB = TN * 128;                 // bytes of one W k-tile
  static constexpr int XB = 8192;                     // bytes of one x k-tile (64 tokens x 64 K)
  static constexpr int STG = XB + WB;
  static constexpr int OWN = G / CS;
  static constexpr int NACC = TN / 2;
  static constexpr int PW = ((4 * OWN) % 8 == 4) ? (4 * OWN) : (4 * OWN + 4);
  static constexpr int OFF_RBUF = NST * STG;
  static constexpr int RBUF = (CS - 1) * OWN * 128 * 16;
  static constexpr int OFF_STG = OFF_RBUF + RBUF;
  static constexpr int STGB = (64 * PW * 4 > 64 * OWN * 16) ? (64 * PW * 4) : (64 * OWN * 16);
  static constexpr int OFF_BAR = (OFF_STG + STGB + 127) / 128 * 128;
  static constexpr int SMEM = OFF_BAR + (2 * NST + 1) * 8 + 1024;
  static_assert(G % CS == 0, "G % CS");
  static_assert(KT % CS == 0, "KT");
  static_assert(EARLY <= NST && EARLY <= NS, "EARLY");
  static_assert(NST % kNProd == 0, "NST % producers");
  static_assert(SMEM <= 232448, "smem");
  static_assert(CS <= 2, "CS");
};

// K-split exchange (CS == 2) + reduce + bf16 pack + epilogue store.
//   o (OWN == 16, 128 columns): two 64-column halves staged with 128 B swizzle, ONE thread issues the TMA bulk stores
//   qkv (OWN == 5, 40 columns): dense rows of 80 B staged in smem, 16-byte st.global rows (columns >= N skipped)
template <class C, int RANK>
__device__ __forceinline__ void epilogue_tile(float (&acc)[C::NACC], uint32_t sbase, uint32_t crank, uint32_t xmb, int tid, int warp,
                                              int lane, int mblk, int nblk, int N, __nv_bfloat16* __restrict__ out, const CUtensorMap* tmo) {
  constexpr int OWN = C::OWN;
  constexpr int PW = C::PW;
  constexpr bool EXCH = (C::RBUF > 0);
  constexpr bool TMA_STORE = (OWN == 16);
  const uint32_t rb = sbase + C::OFF_RBUF;
  const uint32_t stg = sbase + C::OFF_STG;
  if constexpr (EXCH) {
    const uint32_t partner = crank ^ 2u;
    const uint32_t pxmb = mapa(xmb, partner);
#pragma unroll
    for (int k = 0; k < OWN; ++k) {
      const int g = (1 - RANK) * OWN + k;
      st_async_v4(mapa(rb + (uint32_t)((k * 128 + tid) * 16), partner), pxmb, acc[4 * g + 0], acc[4 * g + 1], acc[4 * g + 2], acc[4 * g + 3]);
    }
    mbar_wait_cl(xmb, 0);
  }
  const int row0 = warp * 16 + (lane >> 2);
  const int q4 = lane & 3;
#pragma unroll
  for (int k = 0; k < OWN; ++k) {
    const int g = RANK * OWN + k;
    float v0 = acc[4 * g + 0], v1 = acc[4 * g + 1], v2 = acc[4 * g + 2], v3 = acc[4 * g + 3];
    if constexpr (EXCH) {
      float p0, p1, p2, p3;
      ld_shared_v4f(rb + (uint32_t)((k * 128 + tid) * 16), p0, p1, p2, p3);
      v0 += p0; v1 += p1; v2 += p2; v3 += p3;
    }
    if constexpr (TMA_STORE) {
      const int half = k >> 3, chunk = k & 7;
      const uint32_t a0 = stg + (uint32_t)(half * 8192 + row0 * 128 + ((chunk ^ (row0 & 7)) << 4) + q4 * 4);
      const uint32_t a1 = stg + (uint32_t)(half * 8192 + (row0 + 8) * 128 + ((chunk ^ ((row0 + 8) & 7)) << 4) + q4 * 4);
      st_shared_b32(a0, pack_bf16x2(v0, v1));
      st_shared_b32(a1, pack_bf16x2(v2, v3));
    } else {
      st_shared_b32(stg + (uint32_t)((row0 * PW + k * 4 + q4) * 4), pack_bf16x2(v0, v1));
      st_shared_b32(stg + (uint32_t)(((row0 + 8) * PW + k * 4 + q4) * 4), pack_bf16x2(v2, v3));
    }
  }
  if constexpr (TMA_STORE) {
    fence_proxy_async();
    bar_sync(1, 128);
    if (tid == 0) {
      tma_store(tmo, stg, nblk * (C::G * 8), mblk * 64);
      tma_store(tmo, stg + 8192, nblk * (C::G * 8) + 64, mblk * 64);
      bulk_commit();
      bulk_wait_read0();
    }
  } else {
    bar_sync(1, 128);
    constexpr int NCH = 64 * OWN;
#pragma unroll
    for (int it = 0; it < (NCH + 127) / 128; ++it) {
      const int idx = it * 128 + tid;
      if (idx < NCH) {
        const int crow = idx / OWN;
        const int cslot = idx - crow * OWN;
        const int gcol = nblk * (C::G * 8) + (RANK * OWN + cslot) * 8;
        if (gcol < N) {
          uint32_t a, b, c, d;
          ld_shared_v4(stg + (uint32_t)((crow * PW + cslot * 4) * 4), a, b, c, d);
          st_global_v4(out + (size_t)(mblk * 64 + crow) * N + gcol, a, b, c, d);
        }
      }
    }
  }
}

template <int TN, int CS, int NST, int EARLY, int DUAL, int KT>
__global__ void __launch_bounds__(128 + 32 * kNProd, 1)
hp_kernel(const __grid_constant__ CUtensorMap tmx, const __grid_constant__ CUtensorMap tmw_h, const __grid_constant__ CUtensorMap tmw_f,
          const __grid_constant__ CUtensorMap tmo, __nv_bfloat16* __restrict__ out, int N) {
  using C = Cfg<TN, CS, NST, EARLY, DUAL, KT>;
  constexpr int NS = C::NS;
  extern __shared__ uint8_t smem_raw[];
  const uint32_t sraw = smem_u32(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);   // warp-uniform for ptxas (otherwise wgmma gets serialized, C7520)
  uint32_t crank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(crank));
  const int mblk = blockIdx.x, nblk = blockIdx.y, zr = blockIdx.z;
  const int kbase = zr * NS;                                // first k-tile of this CTA
  const uint32_t bars = sbase + C::OFF_BAR;                 // full[NST], empty[NST], xmb
  const uint32_t xmb = bars + 16u * NST;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) {
      mbar_init(bars + 8u * s, 1);
      mbar_init(bars + 8u * (NST + s), 8);   // empty: 4 own consumer warps + 4 peer warps
    }
    mbar_init(xmb, 1);
    fence_mbar_init();
  }
  if (tid == 128) {
    prefetch_tmap(&tmx);
    prefetch_tmap(&tmw_h);
    prefetch_tmap(&tmw_f);
  }
  __syncthreads();
  if constexpr (CS > 1) {
    if (tid == 0) mbar_expect_tx(xmb, (uint32_t)(C::RBUF));
  }
  if (tid == 128) {
    // early stages: whole stage loaded by this CTA alone (no dependence on the peer's barrier init), before the cluster barrier
#pragma unroll
    for (int s = 0; s < EARLY; ++s) {
      const int kk = kbase + s;
      const uint32_t fb = bars + 8u * s;
      mbar_expect_tx(fb, (uint32_t)C::STG);
      tma_load(sbase + s * C::STG + C::XB, &tmw_f, fb, 0, (nblk * KT + kk) * TN);
      tma_load(sbase + s * C::STG, &tmx, fb, kk * 64, mblk * 64);
    }
  }
  __syncwarp();
  cl_arrive_relaxed();
  cl_wait_acq();

  if (warp >= 4) {
    if (lane == 0) {
      const int pw = warp - 4;
      const uint16_t mask = (uint16_t)(3u << (crank & ~1u));
#pragma unroll 1
      for (int kb = 0; kb < NS; kb += NST) {
        const uint32_t pe = (uint32_t)(((kb / NST) & 1) ^ 1);
#pragma unroll
        for (int j = 0; j < NST; ++j) {
          const int k = kb + j;
          if ((j % kNProd) == pw && k >= EARLY && k < NS) {
            mbar_wait(bars + 8u * (NST + j), pe);
            const uint32_t fb = bars + 8u * j;
            const int kk = kbase + k;
            mbar_expect_tx(fb, (uint32_t)C::STG);
            const uint32_t wslot = sbase + j * C::STG + C::XB;
            tma_load_mc(wslot + (uint32_t)(mblk * (C::WB / 2)), &tmw_h, fb, 0, (nblk * KT + kk) * TN + mblk * (TN / 2), mask);
            tma_load(sbase + j * C::STG, &tmx, fb, kk * 64, mblk * 64);
          }
        }
      }
      if constexpr (CS == 1) {
        // exit protocol: wait until both CTAs' consumers have released the last use of every stage (remote arrivals target this CTA)
        if (pw == 0) {
#pragma unroll 1
          for (int k = (NS > NST ? NS - NST : 0); k < NS; ++k) mbar_wait(bars + 8u * (NST + (k % NST)), (uint32_t)((k / NST) & 1));
        }
      }
    }
  } else {
    float accs[DUAL][C::NACC];
#pragma unroll
    for (int d = 0; d < DUAL; ++d)
#pragma unroll
      for (int i = 0; i < C::NACC; ++i) accs[d][i] = 0.f;
    const uint32_t rel_dst = (lane == 0) ? crank : (crank ^ 1u);
    const uint64_t d0 = make_desc(sbase);
    uint32_t phl = 0;
#pragma unroll 1
    for (int kb = 0; kb < NS; kb += NST) {
#pragma unroll
      for (int j = 0; j < NST; ++j) {
        const int k = kb + j;
        if (k < NS) {
          mbar_wait(bars + 8u * j, phl);
          wg_fence();
          const uint64_t dstg = d0 + (uint64_t)(j * (C::STG >> 4));
#pragma unroll
          for (int j2 = 0; j2 < 4; ++j2)
            WG<TN>::go(accs[j2 % DUAL], dstg + (uint64_t)(2 * j2), dstg + (uint64_t)((C::XB >> 4) + 2 * j2), 1);
          wg_commit();
          wg_wait<1>();
          if (k >= 1) {
            if constexpr (CS == 1) mbar_release(bars + 8u * (NST + ((j + NST - 1) % NST)), rel_dst, (uint32_t)lane);
            else { if (k - 1 + NST < NS) mbar_release(bars + 8u * (NST + ((j + NST - 1) % NST)), rel_dst, (uint32_t)lane); }
          }
        }
      }
      phl ^= 1u;
    }
    wg_wait<0>();
    if constexpr (CS == 1) mbar_release(bars + 8u * (NST + ((NS - 1) % NST)), rel_dst, (uint32_t)lane);
#pragma unroll
    for (int d = 1; d < DUAL; ++d)
#pragma unroll
      for (int i = 0; i < C::NACC; ++i) accs[0][i] += accs[d][i];
    float (&acc)[C::NACC] = accs[0];
    if constexpr (CS == 2) {
      if (zr == 0) epilogue_tile<C, 0>(acc, sbase, crank, xmb, tid, warp, lane, mblk, nblk, N, out, &tmo);
      else epilogue_tile<C, 1>(acc, sbase, crank, xmb, tid, warp, lane, mblk, nblk, N, out, &tmo);
    } else {
      epilogue_tile<C, 0>(acc, sbase, crank, xmb, tid, warp, lane, mblk, nblk, N, out, &tmo);
    }
  }
  __syncwarp();
  if constexpr (CS == 2) {
    cl_arrive_relaxed();
    cl_wait_acq();
  }
}

// ---------------------------------------------------------------------------------------------------------------------------------
typedef CUresult (*EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                             const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                             CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncodeFn get_encode() {
  static EncodeFn fn = nullptr;
  if (!fn) {
    void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
    if (!h) h = dlopen("libcuda.so.1", RTLD_LAZY);
    TORCH_CHECK(h != nullptr, "cannot dlopen libcuda.so.1");
    fn = (EncodeFn)dlsym(h, "cuTensorMapEncodeTiled");
    TORCH_CHECK(fn != nullptr, "cannot find cuTensorMapEncodeTiled");
  }
  return fn;
}
// 2-D bf16 map: dims {inner, rows}, box {box_inner, box_rows}
static void make_map_gen(CUtensorMap* map, const void* ptr, uint64_t inner, uint64_t rows, uint32_t box_inner, uint32_t box_rows,
                         CUtensorMapL2promotion promo) {
  cuuint64_t dims[2] = {inner, rows};
  cuuint64_t strides[1] = {inner * 2};
  cuuint32_t box[2] = {box_inner, box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = get_encode()(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, promo, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
}

template <int TN, int CS, int NST, int EARLY, int DUAL, int KT>
static void launch_hp(const at::Tensor& x, const at::Tensor& wp, at::Tensor& out) {
  using C = Cfg<TN, CS, NST, EARLY, DUAL, KT>;
  const int N = (int)out.size(1);
  const int NT = (N + TN - 1) / TN;
  TORCH_CHECK(x.size(0) == 128 && x.size(1) == KT * 64, "bad x shape");
  TORCH_CHECK(((uintptr_t)x.data_ptr() & 15) == 0 && ((uintptr_t)wp.data_ptr() & 127) == 0 && ((uintptr_t)out.data_ptr() & 15) == 0, "alignment");
  TORCH_CHECK((int64_t)wp.size(0) == (int64_t)NT * KT * TN, "bad packed W shape");
  CUtensorMap tmx, tmh, tmf, tmo;
  const CUtensorMapL2promotion l2 = CU_TENSOR_MAP_L2_PROMOTION_L2_64B;
  make_map_gen(&tmx, x.data_ptr(), (uint64_t)KT * 64, 128, 64, 64, l2);
  make_map_gen(&tmh, wp.data_ptr(), 64, (uint64_t)NT * KT * TN, 64, TN / 2, l2);
  make_map_gen(&tmf, wp.data_ptr(), 64, (uint64_t)NT * KT * TN, 64, TN, l2);
  if (C::OWN == 16) make_map_gen(&tmo, out.data_ptr(), (uint64_t)N, 128, 64, 64, CU_TENSOR_MAP_L2_PROMOTION_NONE);   // o: TMA store of the output tile
  else tmo = tmx;                                                                                                       // qkv: st.global epilogue, map unused (uniform kernel signature)
  static bool attr_done = false;
  if (!attr_done) {
    auto e0 = cudaFuncSetAttribute(hp_kernel<TN, CS, NST, EARLY, DUAL, KT>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
    TORCH_CHECK(e0 == cudaSuccess, "cudaFuncSetAttribute failed: ", cudaGetErrorString(e0));
    attr_done = true;
  }
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(2, NT, CS);
  lc.blockDim = dim3(128 + 32 * kNProd, 1, 1);
  lc.dynamicSmemBytes = C::SMEM;
  lc.stream = c10::cuda::getCurrentCUDAStream().stream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 2;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = CS;
  lc.attrs = attr;
  lc.numAttrs = 1;
  __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  auto e = cudaLaunchKernelEx(&lc, hp_kernel<TN, CS, NST, EARLY, DUAL, KT>, tmx, tmh, tmf, tmo, op, N);
  TORCH_CHECK(e == cudaSuccess, "cudaLaunchKernelEx failed: ", cudaGetErrorString(e));
}

//                              TN   CS NST EARLY DUAL KT
void hp_qkv128(at::Tensor x, at::Tensor wp, at::Tensor out) { launch_hp<80, 2, 10, 6, 2, 128>(x, wp, out); }
void hp_o128(at::Tensor x, at::Tensor wp, at::Tensor out) { launch_hp<128, 1, 8, 6, 2, 16>(x, wp, out); }
"""


def _hpq_gen_wgmma(n):
    nr = n // 2
    regs = ", ".join("%%%d" % i for i in range(nr))
    outs = ", ".join('"+f"(d[%d])' % i for i in range(nr))
    return (
        "template <> struct WG<%d> {\n"
        "  static __device__ __forceinline__ void go(float* d, uint64_t da, uint64_t db, int scale_d) {\n"
        '    asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\n"\n'
        '      "wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, %%%d, %%%d, p, 1, 1, 0, 0;\\n}\\n"\n'
        "      : %s\n"
        '      : "l"(da), "l"(db), "r"(scale_d));\n'
        "  }\n};\n"
    ) % (n, nr + 2, n, regs, nr, nr + 1, outs)


def _make_hp_qo128():
    # runs in a worker thread at the start of prepare(): JIT compile only, no GPU state
    import os
    import hashlib

    import torch
    from torch.utils.cpp_extension import load_inline

    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    src = _HPQ_CUDA.replace("//WGMMA//", "\n".join(_hpq_gen_wgmma(n) for n in (80, 128)))
    cpp = "void hp_qkv128(at::Tensor x, at::Tensor wp, at::Tensor out);\nvoid hp_o128(at::Tensor x, at::Tensor wp, at::Tensor out);\n"
    flags = ["-O3"]
    nm = "hp_qo128_" + hashlib.md5((src + repr(flags)).encode()).hexdigest()[:10]
    ext = load_inline(name=nm, cpp_sources=cpp, cuda_sources=src, functions=["hp_qkv128", "hp_o128"], extra_cuda_cflags=flags, verbose=False)

    def _pack(w, tn, k_tile=64):
        n, k = w.shape
        nt = -(-n // tn)
        if nt * tn != n:
            w = torch.cat([w, torch.zeros((nt * tn - n, k), dtype=w.dtype, device=w.device)], 0)
        kt = k // k_tile
        return w.view(nt, tn, kt, k_tile).permute(0, 2, 1, 3).contiguous().view(nt * kt * tn, k_tile)

    def prepare(weights):
        # untimed, once: tile-major repack of W (bf16, values unchanged): qkv_gate in 80-row tiles, o in 128-row tiles
        return {"qkv_wp": _pack(weights["qkv_gate"], 80), "o_wp": _pack(weights["o"], 128)}

    def kernel_fn(data, state):
        x = data["x"]
        cfg = data["config"]
        if not x.is_contiguous() or x.data_ptr() % 16 != 0:
            x = x.clone(memory_format=torch.contiguous_format)
        out = torch.empty((128, cfg["n"]), dtype=torch.bfloat16, device=x.device)
        if cfg["layer"] == "qkv_gate":
            ext.hp_qkv128(x, state["qkv_wp"], out)
        else:
            ext.hp_o128(x, state["o_wp"], out)
        return out

    return {"prepare": prepare, "kernel_fn": kernel_fn}


def _make_zr():
    import os

    import torch
    from torch.utils.cpp_extension import load_inline

    os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"

    _CPP = r"""
void zp_run(at::Tensor x, at::Tensor w, at::Tensor out, double scale);
void zp_init();
int64_t zp_wstg();
int64_t zp_listb();
int64_t zp_gapb();
int64_t zp_rcap();
void pack_z(at::Tensor w, at::Tensor out, int64_t K, int64_t NIT, int64_t KBS, int64_t ebase, int64_t G, int64_t ilv, int64_t wstg);
"""

    _CUDA = r'''#define ZR_XP 0
#define ZR_PAD 0
#define ZQ_PAD 0
#define ZP_PAD 0
#define ZQ_R3 1
#define ZP_R3 1
#define ZP_LEAN 0
#define ZQ_NOZ 0
#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <dlfcn.h>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void fence_mbar_init() {
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n"
".reg .pred P1;\n"
".reg .u32 cnt;\n"
"mov.u32 cnt, 0;\n"
"LAB_WAIT:\n"
"mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
"@P1 bra DONE;\n"
"add.u32 cnt, cnt, 1;\n"
"setp.gt.u32 P1, cnt, 3000000;\n"
"@P1 trap;\n"
"bra LAB_WAIT;\n"
"DONE:\n"
"}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
asm volatile(
"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void lds128(uint32_t addr, uint32_t (&r)[4]) {
asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ uint32_t lds32(uint32_t addr) {
uint32_t v;
asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(addr) : "memory");
return v;
}
__device__ __forceinline__ uint32_t lds16(uint32_t addr) {
uint32_t v;
asm volatile("{\n.reg .u16 t;\nld.shared.u16 t, [%1];\ncvt.u32.u16 %0, t;\n}\n" : "=r"(v) : "r"(addr) : "memory");
return v;
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
uint32_t b0, uint32_t b1) {
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
asm volatile(
"cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
:: "r"(dst), "l"((uint64_t)map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void prefetch_tmap(const CUtensorMap* map) {
asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)map) : "memory");
}
__device__ __forceinline__ void bar_sync_named(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive_named(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }

typedef CUresult (*EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

EncodeFn get_encode() {
static EncodeFn fn = nullptr;
if (!fn) {
void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
if (!h) h = dlopen("libcuda.so.1", RTLD_LAZY);
TORCH_CHECK(h != nullptr, "cannot dlopen libcuda.so.1");
fn = (EncodeFn)dlsym(h, "cuTensorMapEncodeTiled");
TORCH_CHECK(fn != nullptr, "cannot find cuTensorMapEncodeTiled");
}
return fn;
}

void make_map(CUtensorMap* map, const void* ptr, uint64_t rows, uint64_t K, uint32_t box_rows) {
cuuint64_t dims[2] = {K, rows};
cuuint64_t strides[1] = {K * 2};
cuuint32_t box[2] = {64, box_rows};
cuuint32_t es[2] = {1, 1};
CUresult r = get_encode()(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
}

__device__ __forceinline__ void dec_lh(uint32_t SLa, uint32_t SLb, uint32_t X, uint32_t HK, uint32_t (&o)[4]) {
const uint32_t H0 = (X & 0x87878787u) | HK;
const uint32_t H1 = (__funnelshift_r(X, X, 4) & 0x87878787u) | HK;
o[0] = __byte_perm(SLa, H0, 0x5140u);
o[2] = __byte_perm(SLa, H0, 0x7362u);
o[1] = __byte_perm(SLb, H1, 0x5140u);
o[3] = __byte_perm(SLb, H1, 0x7362u);
}
__device__ __forceinline__ void dec_lh_z(uint32_t SLa, uint32_t SLb, uint32_t X, uint32_t HK, uint32_t (&o)[4]) {
const uint32_t H0 = (X & 0x83838383u) | HK;
const uint32_t H1 = (__funnelshift_r(X, X, 4) & 0x83838383u) | HK;
o[0] = __byte_perm(SLa, H0, 0x5140u);
o[2] = __byte_perm(SLa, H0, 0x7362u);
o[1] = __byte_perm(SLb, H1, 0x5140u);
o[3] = __byte_perm(SLb, H1, 0x7362u);
}
__device__ __forceinline__ uint32_t mux32(uint32_t sel, uint32_t a, uint32_t b) { return (a & sel) | (b & ~sel); }
__device__ __forceinline__ void zx_unpack(uint32_t Z0, uint32_t Z1, uint32_t Z2, uint32_t (&X)[4]) {
X[0] = Z0;
X[1] = mux32(0x11111111u, Z0 >> 2, Z1);
X[2] = mux32(0x88888888u, Z2, mux32(0x22222222u, Z1 >> 1, Z1));
X[3] = mux32(0x88888888u, Z2 << 1, Z2);
}
__global__ void pack_z_kernel(const uint16_t* __restrict__ W, uint8_t* __restrict__ out, int K, int NIT, int KBS, int ebase,
int G, long long total, int ilv, int wstg) {
const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
if (gid >= total) return;
const int lane = (int)(gid & 31);
long long rest = gid >> 5;
const int wgw = (int)(rest & 3);
rest >>= 2;
const int it = (int)(rest % NIT);
const int gr = (int)(rest / NIT);
const int g = lane >> 2, c = lane & 3;
uint8_t* wbase = out + (ilv ? ((size_t)it * G + gr) : ((size_t)gr * NIT + it)) * (size_t)wstg + (size_t)wgw * 5632;
uint32_t Zw[12];
#pragma unroll
for (int u = 0; u < 4; ++u) {
const int j = u >> 1, r = u & 1;
const int kb = wgw + 4 * j;
uint32_t s0[2][2], s1[2][2], nwd[2][2];
#pragma unroll
for (int P = 0; P < 2; ++P)
#pragma unroll
for (int h = 0; h < 2; ++h) {
const long long row = (long long)gr * 32 + r * 16 + h * 8 + g;
const int k0 = it * (KBS * 64) + kb * 64 + 8 * (2 * c + P);
uint32_t a0 = 0, a1 = 0, nw = 0;
#pragma unroll
for (int e = 0; e < 8; ++e) {
const uint32_t bits = W[row * K + k0 + e];
const int E = (int)((bits >> 7) & 0xFFu);
const bool esc = (E < ebase) || (E > ebase + 7) || E == 0 || E == 255;
const uint32_t cc = esc ? 0u : (uint32_t)(E - ebase);
const uint32_t sg = esc ? 0u : ((bits >> 15) & 1u);
const uint32_t lb = esc ? 0u : (((cc & 1u) << 7) | (bits & 0x7Fu));
const uint32_t c321 = cc >> 1;
const int eh = e >> 2, el = e & 3;
if (eh == 0) a0 |= lb << (8 * el); else a1 |= lb << (8 * el);
if (eh == 0) nw |= (sg << (8 * el + 7)) | (c321 << (8 * el));
else         nw |= (c321 << (8 * el + 4)) | (sg << ((8 * el + 11) & 31));
}
s0[P][h] = a0; s1[P][h] = a1; nwd[P][h] = nw;
}
*reinterpret_cast<uint4*>(wbase + u * 1024 + lane * 16) = make_uint4(s0[0][0], s1[0][0], s0[0][1], s1[0][1]);
*reinterpret_cast<uint4*>(wbase + u * 1024 + 512 + lane * 16) = make_uint4(s0[1][0], s1[1][0], s0[1][1], s1[1][1]);
const uint32_t X0 = nwd[0][0], X1 = nwd[0][1], X2 = nwd[1][0], X3 = nwd[1][1];
Zw[3 * u + 0] = X0 | ((X1 & 0x11111111u) << 2);
Zw[3 * u + 1] = (X1 & 0xAAAAAAAAu) | (X2 & 0x11111111u) | ((X2 & 0x22222222u) << 1);
Zw[3 * u + 2] = (X2 & 0x88888888u) | (X3 & 0x33333333u) | ((X3 & 0x88888888u) >> 1);
}
#pragma unroll
for (int q = 0; q < 3; ++q)
*reinterpret_cast<uint4*>(wbase + 4096 + q * 512 + lane * 16) = make_uint4(Zw[4 * q], Zw[4 * q + 1], Zw[4 * q + 2], Zw[4 * q + 3]);
}


// ---- decoupled exception walk: one lane = one row, resident list + dense x. R3 = 0: 4-byte records (bf16 << 16 | 2k) at lba + 128;
// ---- R3 = 1: 3 bytes per record = gap byte (255 = filler: skip 255 positions, no contribution; else p += gap + 1) + bf16 (uint16) in two arrays.
__device__ __forceinline__ uint32_t lds8(uint32_t addr) {
uint32_t v;
asm volatile("{\n.reg .u16 t;\nld.shared.u8 t, [%1];\ncvt.u32.u16 %0, t;\n}\n" : "=r"(v) : "r"(addr) : "memory");
return v;
}
template <int R3>
__device__ __forceinline__ void exc_walk(uint32_t lba, uint32_t xda, uint32_t pa, uint32_t pe, uint32_t gapb, float& fa1, float& fa2) {
if constexpr (R3 == 0) {
for (uint32_t e = pa; e < pe; e += 16) {
uint32_t rec[16], xr[16];
#pragma unroll
for (int i = 0; i < 16; ++i) rec[i] = lds32(lba + 128 + 4 * (e + (uint32_t)i));
#pragma unroll
for (int i = 0; i < 16; ++i) xr[i] = lds16(xda + (rec[i] & 0x3FFFu));
float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, l0 = 0.f, l1 = 0.f, l2 = 0.f, l3 = 0.f;
#pragma unroll
for (int i = 0; i < 16; i += 4) {
const float x0 = ((e + (uint32_t)i) < pe) ? __uint_as_float(xr[i] << 16) : 0.f;
const float x1 = ((e + (uint32_t)i + 1u) < pe) ? __uint_as_float(xr[i + 1] << 16) : 0.f;
const float x2 = ((e + (uint32_t)i + 2u) < pe) ? __uint_as_float(xr[i + 2] << 16) : 0.f;
const float x3 = ((e + (uint32_t)i + 3u) < pe) ? __uint_as_float(xr[i + 3] << 16) : 0.f;
s0 = fmaf(__uint_as_float(rec[i] & 0xFFFF0000u), x0, s0);
s1 = fmaf(__uint_as_float(rec[i + 1] & 0xFFFF0000u), x1, s1);
s2 = fmaf(__uint_as_float(rec[i + 2] & 0xFFFF0000u), x2, s2);
s3 = fmaf(__uint_as_float(rec[i + 3] & 0xFFFF0000u), x3, s3);
l0 += x0; l1 += x1; l2 += x2; l3 += x3;
}
fa1 += (s0 + s1) + (s2 + s3);
fa2 += (l0 + l1) + (l2 + l3);
}
} else {
const uint32_t gba = lba + 128;
const uint32_t bba = lba + 128 + gapb;
int32_t p = -1;
for (uint32_t e = pa; e < pe; e += 16) {
uint32_t gv[16], bv[16], xr[16], xo[16], okm[16];
#pragma unroll
for (int i = 0; i < 16; ++i) gv[i] = lds8(gba + e + (uint32_t)i);
#pragma unroll
for (int i = 0; i < 16; ++i) bv[i] = lds16(bba + 2 * (e + (uint32_t)i));
// branch-free position chain: inm = all-ones while the record belongs to this row; fill = 1 for the 255 filler (skip 255, no contribution)
#pragma unroll
for (int i = 0; i < 16; ++i) {
const uint32_t inm = (uint32_t)(((int32_t)(e + (uint32_t)i) - (int32_t)pe) >> 31);
const uint32_t fill = (gv[i] + 1u) >> 8;
p += (int32_t)((gv[i] + 1u - fill) & inm);
okm[i] = inm & (fill - 1u);
xo[i] = ((uint32_t)p << 1) & 0x3FFEu;
}
#pragma unroll
for (int i = 0; i < 16; ++i) xr[i] = lds16(xda + xo[i]);
float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, l0 = 0.f, l1 = 0.f, l2 = 0.f, l3 = 0.f;
#pragma unroll
for (int i = 0; i < 16; i += 4) {
const float x0 = __uint_as_float((xr[i] << 16) & okm[i]);
const float x1 = __uint_as_float((xr[i + 1] << 16) & okm[i + 1]);
const float x2 = __uint_as_float((xr[i + 2] << 16) & okm[i + 2]);
const float x3 = __uint_as_float((xr[i + 3] << 16) & okm[i + 3]);
s0 = fmaf(__uint_as_float(bv[i] << 16), x0, s0);
s1 = fmaf(__uint_as_float(bv[i + 1] << 16), x1, s1);
s2 = fmaf(__uint_as_float(bv[i + 2] << 16), x2, s2);
s3 = fmaf(__uint_as_float(bv[i + 3] << 16), x3, s3);
l0 += x0; l1 += x1; l2 += x2; l3 += x3;
}
fa1 += (s0 + s1) + (s2 + s3);
fa2 += (l0 + l1) + (l2 + l3);
}
}
}

// ---- F11-Z ring for the pooler at m=1 (token 0 only): the S1 kernel of builder_small (rc_kernel FM=2 of compB' 6819be1d) specialised
// ---- and moved into its own module. Config: TOKP 8, N 4096, K 8192, KBS 8, NSTAGE 3, NWG 4, RT 2, RTW 2, EPI, LH, FM=2.
template <int XP_ = 0, int PAD_ = 0>
struct ZC {
static constexpr int XP = XP_, PAD = PAD_;
static constexpr int TOKP = 8, N = 4096, K = 8192, KBS = 8, NSTAGE = 3, NWG = 4, RT = 2, RTW = 2;
static constexpr int R = 16 * RT;
static constexpr int G = N / R;
static constexpr int NIT = K / (KBS * 64);
static constexpr int NCW = NWG;
static constexpr int PWARP = NCW;
static constexpr int KG = KBS / NWG;
static constexpr int NT = 32 * (NCW + 2);
static constexpr int MT = TOKP / 8;
static constexpr int UPW = KG * RTW;
static constexpr int PAY = NCW * (UPW * 1024 + (UPW / 4) * 1536);
static constexpr int WSTG = PAY + PAD;
static constexpr int WSTS = ((WSTG + 1023) / 1024) * 1024;
static constexpr int XRES = NIT * KBS * TOKP * 128;
static constexpr int LISTB = 16640;
static constexpr int STR = TOKP + 4;
static constexpr int PARTB = NWG * R * STR * 4;
static constexpr int CORR = 2 * R * STR * 4;
static constexpr int OFF_X = NSTAGE * WSTS;
static constexpr int OFF_CORR = OFF_X + XRES;
static constexpr int OFF_PART = OFF_CORR + CORR;
static constexpr int OFF_LIST = OFF_PART + PARTB;
static constexpr int OFF_BAR = OFF_LIST + LISTB;
static constexpr int SMEM = OFF_BAR + 2 * NSTAGE * 8 + 8 + (NIT * 8 + 8) + 1024;
static constexpr int NCTA = G;
static_assert(SMEM <= 232448, "smem");
static_assert(NCTA <= 132, "one wave");
static_assert(NIT % 2 == 0, "nit even");
};

template <class C>
__device__ __forceinline__ void rc_mma_lh_z(float (&acc)[C::MT][2][4], const uint32_t (&AW)[4], uint32_t xg, uint32_t xh, uint32_t hk,
const uint32_t (&bf)[C::MT][4]) {
uint32_t og[4], oh[4];
dec_lh_z(AW[0], AW[1], xg, hk, og);
dec_lh_z(AW[2], AW[3], xh, hk, oh);
#pragma unroll
for (int nt = 0; nt < C::MT; ++nt) {
mma_bf16(acc[nt][0], og[0], oh[0], og[2], oh[2], bf[nt][0], bf[nt][1]);
mma_bf16(acc[nt][1], og[1], oh[1], og[3], oh[3], bf[nt][2], bf[nt][3]);
}
}

// Decode-window re-centering (exact power-of-two bookkeeping): host scale = 2^(ebase-64); A = max(ebase>>3, 1); hk byte = 4A;
// decoded weights are w * 2^-(ebase-8A); an escaped slot decodes to the dummy 2^(8A-127)*...: device dummy = scale * float((hk & 0xff) << 24).
static inline void lh_params_z(float& scale, unsigned& hk) {
unsigned sbits; memcpy(&sbits, &scale, 4);
const int eb = (int)((sbits >> 23) & 0xFFu) - 127 + 64;
int A = eb >> 3;
if (A < 1) A = 1;
hk = 0x01010101u * (unsigned)(4 * A);
const unsigned rb = (unsigned)(127 + eb - 8 * A) << 23;
memcpy(&scale, &rb, 4);
}


// ---- zp: the pooler m=1 F11-Z ring with the DECOUPLED exception warp of zq (dense x + resident row-sorted list, one walk per row),
// ---- and the shipped ring's x handling (x boxes ride on the stage's full barrier into per-slot tiles). Planes are the S1 planes (pack_z_kernel).
template <int PAD_ = 0, int R3_ = 0, int LEAN_ = 0>
struct ZP {
static constexpr int PAD = PAD_;
static constexpr int R3 = R3_;
static constexpr int LEAN = LEAN_;
static constexpr int TOKP = 8, N = 4096, K = 8192, KBS = 8, NSTAGE = 3, NWG = 4, RT = 2, RTW = 2;
static constexpr int R = 16 * RT;
static constexpr int G = N / R;
static constexpr int NIT = K / (KBS * 64);
static constexpr int NCW = NWG;
static constexpr int PWARP = NCW;
static constexpr int KG = KBS / NWG;
static constexpr int NT = 32 * (NCW + 2);
static constexpr int MT = TOKP / 8;
static constexpr int UPW = KG * RTW;
static constexpr int PAYZ = NCW * (UPW * 1024 + (UPW / 4) * 1536);
static constexpr int WSTG = PAYZ + PAD;
static constexpr int WSTS = ((WSTG + 1023) / 1024) * 1024;
static constexpr int XST = KBS * TOKP * 128;
static constexpr int XDB = K * 2;
static constexpr int LCAP = 3857;
static constexpr int RCAP = R3_ ? 4010 : (LCAP + 16);
static constexpr int GAPB = ((RCAP + 15) / 16) * 16;
static constexpr int LISTB = R3_ ? ((128 + GAPB + 2 * RCAP + 127) / 128 * 128) : (((128 + 4 * (LCAP + 16)) + 127) / 128 * 128);
static constexpr int STR = TOKP + 4;
static constexpr int PARTB = NWG * R * STR * 4;
static constexpr int CORR = 2 * R * STR * 4;
static constexpr int OFF_X = NSTAGE * WSTS;
static constexpr int OFF_XD = OFF_X + NSTAGE * XST;
static constexpr int OFF_LIST = OFF_XD + XDB;
static constexpr int OFF_CORR = OFF_LIST + LISTB;
static constexpr int OFF_PART = OFF_CORR + CORR;
static constexpr int OFF_BAR = OFF_PART + PARTB;
static constexpr int SMEM = OFF_BAR + 2 * NSTAGE * 8 + 8 + 1024;
static constexpr int NCTA = G;
static_assert(SMEM <= 232448, "smem");
static_assert(NCTA <= 132, "one wave");
};

template <class C>
__global__ void __launch_bounds__(C::NT, 1)
zp_kernel(const __grid_constant__ CUtensorMap tmx, const uint8_t* __restrict__ w, const uint8_t* __restrict__ xg,
__nv_bfloat16* __restrict__ out, int m, float scale, unsigned hk) {
extern __shared__ __align__(1024) uint8_t smem_raw[];
const uint32_t sraw = smem_u32(smem_raw);
const uint32_t sbase = (sraw + 1023u) & ~1023u;
uint8_t* smem_al = smem_raw + (sbase - sraw);
const int tid = threadIdx.x;
const int warp = tid >> 5, lane = tid & 31;
const int g = lane >> 2, c = lane & 3;
const int wg = warp;
const int gr = blockIdx.x;
const uint32_t bar_full = sbase + C::OFF_BAR;
const uint32_t bar_empty = bar_full + C::NSTAGE * 8;
const uint32_t bar_aux = bar_empty + C::NSTAGE * 8;
const uint8_t* wsrc = w + (size_t)gr * C::WSTG;
constexpr size_t wst = (size_t)C::NCTA * C::WSTG;

float* corr = reinterpret_cast<float*>(smem_al + C::OFF_CORR);
float* corr2 = corr + C::R * C::STR;
const float dummy = scale * __uint_as_float((hk & 0xffu) << 24);
if (tid == 32 * C::PWARP) {
if constexpr (C::LEAN) {
// lean start (as rs EI=2): barrier 0 + fence, stage 0 goes out first, the remaining barrier inits follow
constexpr int NPRE = (C::NIT < C::NSTAGE ? C::NIT : C::NSTAGE);
mbar_init(bar_full, 1);
fence_mbar_init();
{
const uint32_t fb = bar_full;
mbar_expect_tx(fb, C::WSTG + (uint32_t)(C::KBS * 128) * (uint32_t)m);
bulk_g2s(sbase, wsrc, C::WSTG, fb);
prefetch_tmap(&tmx);
#pragma unroll
for (int kb = 0; kb < C::KBS; ++kb)
tma_load_2d(sbase + C::OFF_X + kb * (C::TOKP * 128), &tmx, fb, kb * 64, 0);
}
#pragma unroll
for (int s_ = 1; s_ < C::NSTAGE; ++s_) mbar_init(bar_full + 8 * s_, 1);
mbar_init(bar_aux, 1);
fence_mbar_init();
for (int it = 1; it < NPRE; ++it) {
const uint32_t fb = bar_full + 8 * it;
mbar_expect_tx(fb, C::WSTG + (uint32_t)(C::KBS * 128) * (uint32_t)m);
bulk_g2s(sbase + it * C::WSTS, wsrc + (size_t)it * wst, C::WSTG, fb);
#pragma unroll
for (int kb = 0; kb < C::KBS; ++kb)
tma_load_2d(sbase + C::OFF_X + it * C::XST + kb * (C::TOKP * 128), &tmx, fb, it * (C::KBS * 64) + kb * 64, 0);
}
#pragma unroll
for (int s_ = 0; s_ < C::NSTAGE; ++s_) mbar_init(bar_empty + 8 * s_, C::NCW);
fence_mbar_init();
} else {
#pragma unroll
for (int s_ = 0; s_ < C::NSTAGE; ++s_) {
mbar_init(bar_full + 8 * s_, 1);
mbar_init(bar_empty + 8 * s_, C::NCW);
}
mbar_init(bar_aux, 1);
fence_mbar_init();
for (int it = 0; it < (C::NIT < C::NSTAGE ? C::NIT : C::NSTAGE); ++it) {
const uint32_t fb = bar_full + 8 * it;
mbar_expect_tx(fb, C::WSTG + (uint32_t)(C::KBS * 128) * (uint32_t)m);
bulk_g2s(sbase + it * C::WSTS, wsrc + (size_t)it * wst, C::WSTG, fb);
if (it == 0) prefetch_tmap(&tmx);
#pragma unroll
for (int kb = 0; kb < C::KBS; ++kb)
tma_load_2d(sbase + C::OFF_X + it * C::XST + kb * (C::TOKP * 128), &tmx, fb, it * (C::KBS * 64) + kb * 64, 0);
}
}
mbar_expect_tx(bar_aux, (uint32_t)(C::XDB + C::LISTB));
bulk_g2s(sbase + C::OFF_XD, xg, C::XDB, bar_aux);
bulk_g2s(sbase + C::OFF_LIST, w + (size_t)C::NIT * C::NCTA * C::WSTG + (size_t)gr * C::LISTB, C::LISTB, bar_aux);
}
for (int i = tid; i < 2 * C::R * C::STR; i += C::NT) corr[i] = 0.f;
__syncthreads();

float acc[C::RTW][C::MT][2][4];
#pragma unroll
for (int r = 0; r < C::RTW; ++r)
#pragma unroll
for (int nt = 0; nt < C::MT; ++nt)
#pragma unroll
for (int st = 0; st < 2; ++st)
#pragma unroll
for (int i = 0; i < 4; ++i) acc[r][nt][st][i] = 0.f;

if (warp == C::PWARP + 1) {
float fa1 = 0.f, fa2 = 0.f;
mbar_wait(bar_aux, 0);
const uint32_t lba = sbase + C::OFF_LIST;
const uint32_t xda = sbase + C::OFF_XD;
const uint32_t pa = lds16(lba + 2 * lane);
const uint32_t pe = lds16(lba + 2 * lane + 2);
exc_walk<C::R3>(lba, xda, pa, pe, C::GAPB, fa1, fa2);
__syncwarp();
corr[lane * C::STR + 0] = fa1;
corr2[lane * C::STR + 0] = fa2;
bar_arrive_named(1, (C::NCW + 1) * 32);
} else if (warp == C::PWARP) {
if (lane == 0) {
int slot = 0;
uint32_t ph = 1;
for (int it = C::NSTAGE; it < C::NIT; ++it) {
mbar_wait(bar_empty + 8 * slot, ph ^ 1);
const uint32_t fb = bar_full + 8 * slot;
mbar_expect_tx(fb, C::WSTG + (uint32_t)(C::KBS * 128) * (uint32_t)m);
bulk_g2s(sbase + slot * C::WSTS, wsrc + (size_t)it * wst, C::WSTG, fb);
#pragma unroll
for (int kb = 0; kb < C::KBS; ++kb)
tma_load_2d(sbase + C::OFF_X + slot * C::XST + kb * (C::TOKP * 128), &tmx, fb, it * (C::KBS * 64) + kb * 64, 0);
if (++slot == C::NSTAGE) { slot = 0; ph ^= 1; }
}
}
__syncwarp();
} else {
int slot = 0;
uint32_t ph = 0;
for (int it = 0; it < C::NIT; ++it) {
mbar_wait(bar_full + 8 * slot, ph);
const uint32_t sa = sbase + slot * C::WSTS;
const uint32_t xb = sbase + C::OFF_X + slot * C::XST;
const uint32_t wb = sa + wg * (C::UPW * 1024 + (C::UPW / 4) * 1536);
uint32_t Zq[3][4];
#pragma unroll
for (int q = 0; q < 3; ++q) lds128(wb + C::UPW * 1024 + q * 512 + lane * 16, Zq[q]);
#pragma unroll
for (int j = 0; j < C::KG; ++j) {
const uint32_t xk = xb + (wg + C::NWG * j) * (C::TOKP * 128);
uint32_t bf[2][C::MT][4];
#pragma unroll
for (int P = 0; P < 2; ++P)
#pragma unroll
for (int nt = 0; nt < C::MT; ++nt)
lds128(xk + nt * 1024 + g * 128 + (((2 * c + P) ^ g) << 4), bf[P][nt]);
#pragma unroll
for (int r = 0; r < C::RTW; ++r) {
const int u = j * C::RTW + r;
uint32_t A0[4], A1[4];
lds128(wb + u * 1024 + lane * 16, A0);
lds128(wb + u * 1024 + 512 + lane * 16, A1);
uint32_t EE[4];
zx_unpack(Zq[(3 * u) >> 2][(3 * u) & 3], Zq[(3 * u + 1) >> 2][(3 * u + 1) & 3], Zq[(3 * u + 2) >> 2][(3 * u + 2) & 3], EE);
rc_mma_lh_z<ZC<0, 0>>(acc[r], A0, EE[0], EE[1], hk, bf[0]);
rc_mma_lh_z<ZC<0, 0>>(acc[r], A1, EE[2], EE[3], hk, bf[1]);
}
}
__syncwarp();
if (lane == 0 && (it + C::NSTAGE < C::NIT)) mbar_arrive(bar_empty + 8 * slot);
if (++slot == C::NSTAGE) { slot = 0; ph ^= 1; }
}

float* part = reinterpret_cast<float*>(smem_al + C::OFF_PART);
#pragma unroll
for (int r = 0; r < C::RTW; ++r)
#pragma unroll
for (int hh = 0; hh < 2; ++hh) {
const int row = r * 16 + g + hh * 8;
float* dst = part + (wg * C::R + row) * C::STR + 2 * c;
#pragma unroll
for (int nt = 0; nt < C::MT; ++nt)
*reinterpret_cast<float2*>(dst + nt * 8) =
make_float2(acc[r][nt][0][hh * 2] + acc[r][nt][1][hh * 2], acc[r][nt][0][hh * 2 + 1] + acc[r][nt][1][hh * 2 + 1]);
}
bar_sync_named(1, (C::NCW + 1) * 32);
constexpr int NQ = C::TOKP / 4;
constexpr int NTC = C::NCW * 32;
for (int task = tid; task < C::R * NQ; task += NTC) {
const int row = task % C::R;
const int t0 = (task / C::R) * 4;
if (t0 < m) {
float4 s4 = *reinterpret_cast<const float4*>(part + row * C::STR + t0);
#pragma unroll
for (int q = 1; q < C::NWG; ++q) {
const float4 p4 = *reinterpret_cast<const float4*>(part + (q * C::R + row) * C::STR + t0);
s4.x += p4.x; s4.y += p4.y; s4.z += p4.z; s4.w += p4.w;
}
const float4 k1 = *reinterpret_cast<const float4*>(corr + row * C::STR + t0);
const float4 k2 = *reinterpret_cast<const float4*>(corr2 + row * C::STR + t0);
__nv_bfloat16* op = out + (size_t)t0 * C::N + (size_t)gr * C::R + row;
op[0] = __float2bfloat16_rn(fmaf(s4.x, scale, -dummy * k2.x) + k1.x);
}
}
}
}

template <class C>
void zp_launch(const at::Tensor& x, const at::Tensor& w, at::Tensor& out, float scale) {
const int m = 1;
TORCH_CHECK(x.size(0) == m && x.size(1) == C::K, "zp: bad x shape");
TORCH_CHECK(((uintptr_t)x.data_ptr() & 15) == 0 && ((uintptr_t)w.data_ptr() & 15) == 0, "zp: alignment");
CUtensorMap tmx;
make_map(&tmx, x.data_ptr(), (uint64_t)m, (uint64_t)C::K, (uint32_t)m);
cudaLaunchConfig_t lc = {};
lc.gridDim = dim3(C::NCTA, 1, 1);
lc.blockDim = dim3(C::NT, 1, 1);
lc.dynamicSmemBytes = C::SMEM;
lc.stream = c10::cuda::getCurrentCUDAStream().stream();
lc.numAttrs = 0;
const uint8_t* wp = (const uint8_t*)w.data_ptr();
const uint8_t* xp = (const uint8_t*)x.data_ptr();
__nv_bfloat16* op = (__nv_bfloat16*)out.data_ptr();
unsigned hk = 0x20202020u;
lh_params_z(scale, hk);
int mm = m;
void* args[] = {&tmx, &wp, &xp, &op, (void*)&mm, &scale, &hk};
auto e = cudaLaunchKernelExC(&lc, (const void*)zp_kernel<C>, args);
TORCH_CHECK(e == cudaSuccess, "zp: cudaLaunchKernelExC failed: ", cudaGetErrorString(e));
}

template <class C>
void zp_attr() {
auto e = cudaFuncSetAttribute(zp_kernel<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
TORCH_CHECK(e == cudaSuccess, "zp: cudaFuncSetAttribute failed");
}

}  // namespace

void zp_run(at::Tensor x, at::Tensor w, at::Tensor out, double scale) { zp_launch<ZP<ZP_PAD, ZP_R3, ZP_LEAN>>(x, w, out, (float)scale); }
void zp_init() { zp_attr<ZP<ZP_PAD, ZP_R3, ZP_LEAN>>(); }
int64_t zp_wstg() { return ZP<ZP_PAD, ZP_R3, ZP_LEAN>::WSTG; }
int64_t zp_gapb() { return ZP<ZP_PAD, ZP_R3, ZP_LEAN>::GAPB; }
int64_t zp_rcap() { return ZP<ZP_PAD, ZP_R3, ZP_LEAN>::RCAP; }
int64_t zp_listb() { return ZP<ZP_PAD, ZP_R3, ZP_LEAN>::LISTB; }
void pack_z(at::Tensor w, at::Tensor out, int64_t K, int64_t NIT, int64_t KBS, int64_t ebase, int64_t G, int64_t ilv, int64_t wstg) {
const long long total = (long long)G * NIT * 4 * 32;
const int threads = 128;
const long long blocks = (total + threads - 1) / threads;
pack_z_kernel<<<(unsigned)blocks, threads, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
(const uint16_t*)w.data_ptr(), (uint8_t*)out.data_ptr(), (int)K, (int)NIT, (int)KBS, (int)ebase, (int)G, total, (int)ilv, (int)wstg);
auto e = cudaGetLastError();
TORCH_CHECK(e == cudaSuccess, "pack_z launch failed: ", cudaGetErrorString(e));
}
'''

    _ext = load_inline(
        name="zr_z2",
        cpp_sources=_CPP,
        cuda_sources=_CUDA,
        functions=['zp_run', 'zp_init', 'zp_wstg', 'zp_listb', 'zp_gapb', 'zp_rcap', 'pack_z'],
        extra_cuda_cflags=["-O3", "--maxrregcount=255", "-Xcicc", "--Xopt", "-Xcicc", "-disable-InstructionCombiningPass", "-Xcicc", "--Xllc", "-Xcicc", "-disable-InstructionCombiningPass", "-Xcicc", "--Xopt", "-Xcicc", "-disable-CFGSimplificationPass", "-Xcicc", "--Xllc", "-Xcicc", "-disable-CFGSimplificationPass"],
        verbose=False,
    )

    def _alloc_outside_torch(nbytes, dev):
        # persistent pack outside the torch caching allocator (D42): cuMemAlloc through libcuda, never freed
        import ctypes
        cu = ctypes.CDLL("libcuda.so.1")
        dp = ctypes.c_uint64(0)
        if cu.cuMemAlloc_v2(ctypes.byref(dp), ctypes.c_size_t(nbytes)) != 0:
            return None, None

        class _Hold(object):
            pass
        h = _Hold()
        h.__cuda_array_interface__ = {"shape": (nbytes,), "typestr": "|u1", "data": (int(dp.value), False), "version": 2}
        return torch.as_tensor(h, device=dev), h

    def _window(w16, dev):
        # best contiguous 8-exponent window over the matrix (E=0 and E=255 excluded); None if an inf/nan exists or ebase is out of range
        hist = torch.zeros(256, dtype=torch.int64, device=dev)
        for r0 in range(0, w16.shape[0], 512):
            E = (w16[r0:r0 + 512].to(torch.int32) >> 7) & 0xFF
            hist += torch.bincount(E.view(-1), minlength=256)
        if int(hist[255]) != 0:
            return None
        hist[0] = 0
        csum = torch.cumsum(hist, 0)
        lo_idx = torch.arange(8, 256 - 7, device=dev)
        cov = csum[lo_idx + 7] - csum[lo_idx - 1]
        ebase = int(lo_idx[torch.argmax(cov)])
        if ebase > 190 or ebase < 8:
            return None
        return ebase

    def _escapes(w16, ebase, cap_total):
        # escapes in row-major order (sorted by (row, k)); None as soon as the total exceeds what the CTA lists could ever hold
        rl_, cl_ = [], []
        tot = 0
        for r0 in range(0, w16.shape[0], 512):
            E = (w16[r0:r0 + 512].to(torch.int32) >> 7) & 0xFF
            esc = (E < ebase) | (E > ebase + 7) | (E == 0) | (E == 255)
            tot += int(esc.sum())
            if tot > cap_total:
                return None
            rr, cc = torch.nonzero(esc, as_tuple=True)
            rl_.append(rr + r0)
            cl_.append(cc)
        return torch.cat(rl_), torch.cat(cl_)

    def _list_image3(rows, cols, w16, R, G, GAPB, RCAP, LISTB, dev):
        # 3-byte records: gap byte (255 = filler, skip 255 positions) + uint16 bf16, row-sorted, T[R+1] record index table (fillers counted).
        N = G * R
        nexc = int(rows.numel())
        lst8 = torch.zeros(G, LISTB, dtype=torch.uint8, device=dev)
        lst16 = lst8.view(torch.int16)
        if nexc:
            first = torch.ones(nexc, dtype=torch.bool, device=dev)
            first[1:] = rows[1:] != rows[:-1]
            prev = torch.where(first, torch.full_like(cols, -1), torch.roll(cols, 1))
            d = cols - prev - 1
            f = d // 255
            rem = d - 255 * f
            per = f + 1
            out_real = torch.cumsum(per, 0) - 1
            total = int(per.sum())
            gaps = torch.full((total,), 255, dtype=torch.uint8, device=dev)
            gaps[out_real] = rem.to(torch.uint8)
            bits = torch.zeros(total, dtype=torch.int16, device=dev)
            bits[out_real] = w16[rows, cols]
            row_of = torch.repeat_interleave(rows, per)
            cta_of = row_of // R
            cnt_cta = torch.bincount(cta_of, minlength=G)
            if int(cnt_cta.max()) > RCAP - 16:
                return None
            starts = torch.cumsum(cnt_cta, 0) - cnt_cta
            rank_in = torch.arange(total, device=dev) - starts[cta_of]
            cr = torch.bincount(row_of, minlength=N).view(G, R)
            rowstart = torch.cumsum(cr, 1) - cr
            lst16[:, :R] = rowstart.to(torch.int16)
            lst16[:, R] = cnt_cta.to(torch.int16)
            lst8[cta_of, 128 + rank_in] = gaps
            lst16[cta_of, (128 + GAPB) // 2 + rank_in] = bits
        return lst8.view(-1)

    def _pack_zp(w):
        # pooler [4096, 8192] bf16, planes of pack_z_kernel + decoupled list
        N, K = w.shape
        G, NIT, KBS, R = 128, 16, 8, 32
        if not (N == 4096 and K == 8192 and w.is_contiguous() and w.dtype == torch.bfloat16):
            return None
        WSTG = int(_ext.zp_wstg())
        LISTB = int(_ext.zp_listb())
        dev = w.device
        w16 = w.view(torch.int16)
        ebase = _window(w16, dev)
        if ebase is None:
            return None
        esc_ = _escapes(w16, ebase, 128 * 4000)
        if esc_ is None:
            return None
        rows, cols = esc_
        if True:
            img = _list_image3(rows, cols, w16, R, G, int(_ext.zp_gapb()), int(_ext.zp_rcap()), LISTB, dev)
        else:
            img = _list_image(rows, cols, w16, R, G, LISTB, 3857, dev)
        if img is None:
            return None
        nst = G * NIT
        buf, holder = _alloc_outside_torch(nst * WSTG + G * LISTB + 0, dev)
        if buf is None:
            return None
        _ext.pack_z(w16, buf, K, NIT, KBS, ebase, G, 1, WSTG)
        buf[nst * WSTG:nst * WSTG + G * LISTB].copy_(img)
        return buf, holder, float(2.0 ** (ebase - 64)), int(rows.numel())

    def _zcheck(W, buf, scale, dev, run):
        gen = torch.Generator(device=dev).manual_seed(7)
        x = torch.randn((1, 8192), generator=gen, device=dev).to(torch.bfloat16)
        out = torch.empty((1, 4096), dtype=torch.bfloat16, device=dev)
        run(x, buf, out, scale)
        # dense sanity reference in fp32 over 256-row chunks (no full-W transient, no cuBLAS)
        xf = x.float()
        num = 0.0
        den = 0.0
        for r0 in range(0, 4096, 256):
            ref = (W[r0:r0 + 256].float() * xf).sum(dim=1).double()
            dlt = out[0, r0:r0 + 256].double() - ref
            num += float((dlt * dlt).sum())
            den += float((ref * ref).sum())
        err = (num / den) ** 0.5 if den > 0.0 else (0.0 if num == 0.0 else float("inf"))
        # exhaustive exact check: a one-hot x (x_c = 1.0) makes out[n] = bf16(W[n, c]) bit for bit; all 8192 columns in 256-column chunks
        x1 = torch.zeros((1, 8192), dtype=torch.bfloat16, device=dev)
        cols = torch.empty((256, 4096), dtype=torch.bfloat16, device=dev)
        exact = True
        for c0 in range(0, 8192, 256):
            for j in range(256):
                x1[0, c0 + j] = 1.0
                run(x1, buf, out, scale)
                cols[j].copy_(out[0])
                x1[0, c0 + j] = 0.0
            wchunk = W[:, c0:c0 + 256].t()
            if not torch.equal(cols, wchunk):
                exact = False
                bad = (cols != wchunk).nonzero()
                print("[zr] exact check FAILED in columns %d..%d: %d mismatching elements, first (c=%d, n=%d)" % (
                    c0, c0 + 255, int(bad.shape[0]), c0 + int(bad[0, 0]), int(bad[0, 1])), flush=True)
                break
        print("[zr] pooler m=1 Z ring self-check: dense relL2 %.3e, exhaustive one-hot over 8192 columns: %s" % (
            err, "bit-identical" if exact else "MISMATCH"), flush=True)
        return err < 3e-3 and exact

    def prepare(weights):
        st = {"ok": False, "okq": False}
        st = _prepare_body(weights, st)
        torch.cuda.empty_cache()   # hand the cached prepare transients back to the driver (allocation-history variant)
        return st

    def _prepare_body(weights, st):
        W = weights["pooler"]
        dev = W.device
        try:
            _ext.zp_init()
            r = _pack_zp(W[:4096])
            if r is not None:
                buf, holder, scale, nexc = r
                st["wp"], st["holder"], st["scale"], st["nexc"] = buf, holder, scale, nexc
                st["ok"] = bool(_zcheck(W[:4096], buf, scale, dev, _ext.zp_run))
        except Exception as e:
            print("[zr] pooler pack failed: %r" % (e,), flush=True)
            st["ok"] = False
        print("[zr] pooler m=1: %s" % ("F11-Z ring (exact escapes), %d escapes" % st.get("nexc", -1) if st["ok"] else "shipped 12-bit ring (Z pack refused / self-check failed)"), flush=True)
        return st

    def kernel_fn(data, state):
        x = data["x"]
        if not x.is_contiguous() or x.data_ptr() % 16 != 0:
            x = x.clone(memory_format=torch.contiguous_format)
        out = torch.empty((1, 4096), dtype=torch.bfloat16, device=x.device)
        _ext.zp_run(x, state["wp"], out, state["scale"])
        return out

    return {"prepare": prepare, "kernel_fn": kernel_fn}


_NS = {}
_HP_ROUTE = {}
_ORDER = ['router', 'sa', 'sb', 'cmp', 'rw', 'router_big', 'us']
_FACTORIES = {"router": _make_router, "sa": _make_sa, "sb": _make_sb, "cmp": _make_cmp, "rw": _make_rw, "router_big": _make_router_big, "us": _make_us}
_WARM = {'router': ['_get_mod'], 'sa': [], 'sb': [], 'cmp': [], 'rw': [], 'router_big': [], 'us': []}
_PARALLEL = True
_ORDER.append('hp_o256'); _FACTORIES['hp_o256'] = _make_hp_o256; _WARM['hp_o256'] = []
_HP_ROUTE[('o', 256)] = 'hp_o256'
_HP_ROUTE[('unpooler', 256)] = 'hp_o256'
_ORDER.append('hp_pooler256'); _FACTORIES['hp_pooler256'] = _make_hp_pooler256; _WARM['hp_pooler256'] = []
_HP_ROUTE[('pooler', 256)] = 'hp_pooler256'
_ORDER.append('hp_pu128'); _FACTORIES['hp_pu128'] = _make_hp_pu128; _WARM['hp_pu128'] = []
_HP_ROUTE[('pooler', 128)] = 'hp_pu128'
_HP_ROUTE[('unpooler', 128)] = 'hp_pu128'
_ORDER.append('hp_qkv256'); _FACTORIES['hp_qkv256'] = _make_hp_qkv256; _WARM['hp_qkv256'] = []
_HP_ROUTE[('qkv_gate', 256)] = 'hp_qkv256'
_ORDER.append('hp_qo128'); _FACTORIES['hp_qo128'] = _make_hp_qo128; _WARM['hp_qo128'] = []
_ORDER.insert(0, 'zr'); _FACTORIES['zr'] = _make_zr; _WARM['zr'] = []
_HP_ROUTE[('qkv_gate', 128)] = 'hp_qo128'
_HP_ROUTE[('o', 128)] = 'hp_qo128'

def _build_component(name):
    ns = _FACTORIES[name]()
    for fn_name in _WARM[name]:
        ns[fn_name]()
    return ns

def prepare(weights):
    if _PARALLEL and len(_ORDER) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(_ORDER)) as pool:
            futs = {n: pool.submit(_build_component, n) for n in _ORDER}
            for n in _ORDER:
                _NS[n] = futs[n].result()
    else:
        for n in _ORDER:
            _NS[n] = _build_component(n)
    state = {"w": dict(weights)}
    for n in _ORDER:
        state[n] = _NS[n]["prepare"](weights)
    state["cmp_ok"] = {name: (state["cmp"].get("c_" + name) is not None and state["cmp"]["c_" + name]["lists_ok"])
                       for name in ("pooler", "o")}
    print("[muse_bf16_proj routes] qkv m<=8: %s | pooler m=1: %s | o m<=8: %s | unpooler slice m<=8: sa swap-AB (uncompressed)" % (
        "sb 12-bit ring" if state["sb"]["use_comp"].get(("qkv_gate", 1), False) else "sb uncompressed ring (exception lists did not fit)",
        "sb ring",
        "cmp cgemm2" if state["cmp_ok"]["o"] else "sb ring",
    ), flush=True)
    return state

def kernel_fn(data, state):
    x = data["x"]
    layer = data["config"]["layer"]
    m = x.shape[0]
    _hp = _HP_ROUTE.get((layer, m))
    if _hp is not None:
        return _NS[_hp]["kernel_fn"](data, state[_hp])
    if layer == "router" and (m == 128 or m == 256):
        return _NS["router_big"]["kernel_fn"](data, state["router_big"])
    if layer == "router" and m >= 33 and m <= 256:
        return _NS["rw"]["kernel_fn"](data, state["rw"])
    if layer == "router":
        return _NS["router"]["kernel_fn"](data, state["router"])
    if layer == "unpooler" and m == 1 and data["config"]["n"] == 1024 and state["us"]["ok"]:
        return _NS["us"]["kernel_fn"](data, state["us"])
    if layer == "unpooler" and m <= 8:
        return _NS["sa"]["kernel_fn"](data, state["sa"])
    if layer == "qkv_gate" and m <= 32:
        return _NS["sb"]["kernel_fn"](data, state["sb"])
    if layer == "o" and m <= 8 and state["cmp_ok"]["o"]:
        return _NS["cmp"]["kernel_fn"](data, state["cmp"])
    if layer == "o" and m <= 4 and state["cmp_ok"]["o"]:
        return _NS["cmp"]["kernel_fn"](data, state["cmp"])
    if layer == "o" and m <= 32:
        return _NS["sb"]["kernel_fn"](data, state["sb"])
    if layer == "pooler" and m == 1 and state["zr"]["ok"]:
        return _NS["zr"]["kernel_fn"](data, state["zr"])
    if layer == "pooler" and m <= 32:
        return _NS["sb"]["kernel_fn"](data, state["sb"])
    if layer == "unpooler" and m >= 9 and m <= 32:
        return _NS["sb"]["kernel_fn"](data, state["sb"])
    return _plain(data, state)
