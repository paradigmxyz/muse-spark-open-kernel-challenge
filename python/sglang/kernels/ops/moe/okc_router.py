# Copyright 2026 team keell0renz (Bohdan Agarkov), https://github.com/keell0renz/muse-open-kernel-challenge;
# modified by AshishKumar4 (https://github.com/AshishKumar4/open-kernel-challenge, kernels/bf16_proj.py).
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
# Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0.
# Modified for SGLang serving: the two router kernels (rr and rsk) and the gnc load helper are copied unchanged from
# that file; the launchers and the Python API below them are new.
"""Muse Spark MoE router GEMM on sm_90: logits[m, N] (fp32) = x[m, K] (bf16) @ W[N, K]^T (fp32 weight).

SGLang's MuseSpark1xRouter runs F.linear in FP32 up to 8 tokens (a CUTLASS SIMT GEMM on a handful of CTAs) and,
above 8 tokens, two BF16 GEMMs on a hi / lo split of the weight with FP32 accumulation. At speculative-verify sizes
(8 to 256 tokens) both read 8 MB per layer on too few SMs. These two kernels keep the same arithmetic:

* rr (m <= 8): FP32 weights and FP32 FMAs. One CTA owns R full output rows and splits K over 512 threads, so there
  is no cross-CTA reduction; the weight is read once.
* rsk (m > 8): the BF16 hi / lo split of the FP32 weight, both products accumulated in FP32 by mma.sync m16n8k16,
  as SGLang's split path does. CTA = (64 output rows, a 256-wide K slice, 128 tokens); the K slices are summed with
  red.global.add into an output zeroed beforehand (a memset node when captured in a CUDA graph).

SGLANG_OKC_ROUTER=0 restores SGLang's router on every step.
"""
import os
from typing import Optional
import torch
MAX_TOKENS = 256
RR_MAX_TOKENS = 8
RR_ROWS = 2
N_EXPERTS = 256
HIDDEN = 8192
CPP_SRC = """
int64_t okc_router_rr(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t rows);
int64_t okc_router_rsk(torch::Tensor x, torch::Tensor hi, torch::Tensor lo, torch::Tensor out);
"""
CUDA_SRC = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ uint4 gnc(const void* p) {
uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}

template <int M, int R, int NT = 512>
__global__ void __launch_bounds__(NT) rr(const float4* W, const __nv_bfloat16* x, float* out, int m, int N, int K) {
__shared__ float red[NT / 32][R * M];
const int t = threadIdx.x, lane = t & 31, w = t >> 5, K4 = K >> 2, row0 = blockIdx.x * R;
constexpr int NI = 2048 / NT;
float4 wv[R][NI];
#pragma unroll
for (int r = 0; r < R; r++)
#pragma unroll
for (int i = 0; i < NI; i++) { const uint4 u = gnc(W + (size_t)(row0 + r) * K4 + t + i * NT); wv[r][i] = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w)); }
float acc[R][M];
#pragma unroll
for (int r = 0; r < R; r++)
#pragma unroll
for (int q = 0; q < M; q++) acc[r][q] = 0.f;
#pragma unroll
for (int i = 0; i < NI; i++)
#pragma unroll
for (int q = 0; q < M; q++) {
if (q < m) {
const uint2 xv = __ldg((const uint2*)(x + (size_t)q * K) + t + i * NT);
const float2 a = __bfloat1622float2(*(const __nv_bfloat162*)&xv.x), b = __bfloat1622float2(*(const __nv_bfloat162*)&xv.y);
#pragma unroll
for (int r = 0; r < R; r++) acc[r][q] = fmaf(wv[r][i].w, b.y, fmaf(wv[r][i].z, b.x, fmaf(wv[r][i].y, a.y, fmaf(wv[r][i].x, a.x, acc[r][q]))));
}
}
#pragma unroll
for (int r = 0; r < R; r++)
#pragma unroll
for (int q = 0; q < M; q++) {
float v = acc[r][q];
#pragma unroll
for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
if (lane == 0) red[w][r * M + q] = v;
}
__syncthreads();
if (t < R * M && t % M < m) {
float v = 0.f;
#pragma unroll
for (int i = 0; i < NT / 32; i++) v += red[i][t];
out[(size_t)(t % M) * N + row0 + t / M] = v;
}
}

__device__ __forceinline__ void rs_cpa(uint32_t dst, const void* src, uint32_t sz) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void rs_ldm4(uint32_t a, uint32_t* r) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void rs_red2(float* a, float x, float y) {
asm volatile("red.global.add.v2.f32 [%0], {%1, %2};\n" :: "l"(a), "f"(x), "f"(y) : "memory");
}
template <int BN, int KR, int RED>
__global__ void __launch_bounds__(256, 1) rsk(const __nv_bfloat16* x, const __nv_bfloat16* hi, const __nv_bfloat16* lo, float* out,
float4* ws, int* cnt, int m, int N, int K) {
constexpr int TOK = 128, CH = KR / 8, WN = BN / 2, NT8 = WN / 8, RB = KR * 2;
extern __shared__ __align__(128) uint8_t smem[];
const uint32_t sx = (uint32_t)__cvta_generic_to_shared(smem), sh = sx + TOK * RB, sl = sh + BN * RB;
const int nt = blockIdx.x, ks = blockIdx.y, tb = blockIdx.z, NTL = gridDim.x, KS = gridDim.y;
const int n0 = nt * BN, k0 = ks * KR, t0 = tb * TOK;
const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
for (int i = tid; i < TOK * CH; i += 256) {
const int r = i / CH, c = i - r * CH, tok = t0 + r;
rs_cpa(sx + r * RB + ((c ^ (r & 7)) << 4), x + (size_t)min(tok, m - 1) * K + k0 + c * 8, tok < m ? 16u : 0u);
}
for (int i = tid; i < BN * CH; i += 256) {
const int r = i / CH, c = i - r * CH;
const size_t o = (size_t)(n0 + r) * K + k0 + c * 8;
const uint32_t d = r * RB + ((c ^ (r & 7)) << 4);
rs_cpa(sh + d, hi + o, 16u); rs_cpa(sl + d, lo + o, 16u);
}
asm volatile("cp.async.commit_group;\ncp.async.wait_all;\n" ::: "memory");
__syncthreads();
const int wt = w & 3, wn = w >> 2;
float acc[2][NT8][4];
#pragma unroll
for (int i = 0; i < 2; i++)
#pragma unroll
for (int j = 0; j < NT8; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
const int ar = lane & 15, ac = lane >> 4;
const int bj = lane >> 3, br = (bj >> 1) * 8 + (lane & 7), bc = bj & 1;
#pragma unroll 4
for (int q = 0; q < KR / 16; q++) {
uint32_t a[2][4];
#pragma unroll
for (int mi = 0; mi < 2; mi++) {
const int r = wt * 32 + mi * 16 + ar, c = 2 * q + ac;
rs_ldm4(sx + r * RB + ((c ^ (r & 7)) << 4), a[mi]);
}
#pragma unroll
for (int h = 0; h < 2; h++)
#pragma unroll
for (int nb = 0; nb < NT8 / 2; nb++) {
const int r = wn * WN + nb * 16 + br, c = 2 * q + bc;
uint32_t b[4];
rs_ldm4((h ? sl : sh) + r * RB + ((c ^ (r & 7)) << 4), b);
#pragma unroll
for (int mi = 0; mi < 2; mi++) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(acc[mi][2 * nb][0]), "+f"(acc[mi][2 * nb][1]), "+f"(acc[mi][2 * nb][2]), "+f"(acc[mi][2 * nb][3])
: "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(b[0]), "r"(b[1]));
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(acc[mi][2 * nb + 1][0]), "+f"(acc[mi][2 * nb + 1][1]), "+f"(acc[mi][2 * nb + 1][2]), "+f"(acc[mi][2 * nb + 1][3])
: "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(b[2]), "r"(b[3]));
}
}
}
if constexpr (RED == 0) {
#pragma unroll
for (int mi = 0; mi < 2; mi++)
#pragma unroll
for (int j = 0; j < NT8; j++) {
const int tok = t0 + wt * 32 + mi * 16 + g, n = n0 + wn * WN + j * 8 + 2 * t;
if (tok < m) rs_red2(out + (size_t)tok * N + n, acc[mi][j][0], acc[mi][j][1]);
if (tok + 8 < m) rs_red2(out + (size_t)(tok + 8) * N + n, acc[mi][j][2], acc[mi][j][3]);
}
} else {
constexpr int NF = 2 * NT8 * 32 * 8;
float4* slot = ws + ((size_t)(tb * NTL + nt) * KS + ks) * NF;
#pragma unroll
for (int mi = 0; mi < 2; mi++)
#pragma unroll
for (int j = 0; j < NT8; j++) __stcg(slot + ((w * 2 + mi) * NT8 + j) * 32 + lane, make_float4(acc[mi][j][0], acc[mi][j][1], acc[mi][j][2], acc[mi][j][3]));
__threadfence();
__syncthreads();
__shared__ int last;
if (tid == 0) last = atomicAdd(cnt + tb * NTL + nt, 1) == KS - 1;
__syncthreads();
if (!last) return;
__threadfence();
const float4* base = ws + (size_t)(tb * NTL + nt) * KS * NF;
for (int i = tid; i < NF; i += 256) {
float4 v = __ldcg(base + i);
for (int k2 = 1; k2 < KS; k2++) { const float4 u = __ldcg(base + (size_t)k2 * NF + i); v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
const int l = i & 31, f = i >> 5, j = f % NT8, mi = (f / NT8) & 1, ww = f / NT8 / 2;
const int tok = t0 + (ww & 3) * 32 + mi * 16 + (l >> 2), n = n0 + (ww >> 2) * WN + j * 8 + 2 * (l & 3);
if (tok < m) { out[(size_t)tok * N + n] = v.x; out[(size_t)tok * N + n + 1] = v.y; }
if (tok + 8 < m) { out[(size_t)(tok + 8) * N + n] = v.z; out[(size_t)(tok + 8) * N + n + 1] = v.w; }
}
if (tid == 0) cnt[tb * NTL + nt] = 0;
}
}

int64_t okc_router_rr(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t rows) {
const int m = x.size(0), K = x.size(1), N = out.size(1);
if (K != 8192 || m < 1 || m > 8 || w.size(0) != N || w.size(1) != K || out.size(0) != m || N % 4) return -1;
auto st = at::cuda::getCurrentCUDAStream();
const float4* wp = (const float4*)w.data_ptr();
const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr();
float* o = out.data_ptr<float>();
switch (rows) {
case 2: rr<8, 2><<<N / 2, 512, 0, st>>>(wp, xp, o, m, N, K); break;
case 4: rr<8, 4><<<N / 4, 512, 0, st>>>(wp, xp, o, m, N, K); break;
default: return -2;
}
return (int64_t)cudaGetLastError();
}
int64_t okc_router_rsk(torch::Tensor x, torch::Tensor hi, torch::Tensor lo, torch::Tensor out) {
constexpr int BN = 64, KR = 256, SM = (128 + 2 * BN) * KR * 2;
const int m = x.size(0), K = x.size(1), N = out.size(1);
if (m < 1 || N % BN || K % KR || hi.size(0) != N || hi.size(1) != K || lo.size(0) != N || lo.size(1) != K) return -4;
if (out.size(0) != m) return -4;
static bool once = false;
if (!once) {
if (cudaFuncSetAttribute(rsk<BN, KR, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM) != cudaSuccess) {
cudaGetLastError();
return -6;
}
once = true;
}
rsk<BN, KR, 0><<<dim3(N / BN, K / KR, (m + 127) / 128), 256, SM, at::cuda::getCurrentCUDAStream()>>>(
(const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)hi.data_ptr(), (const __nv_bfloat16*)lo.data_ptr(),
out.data_ptr<float>(), nullptr, nullptr, m, N, K);
return (int64_t)cudaGetLastError();
}
'''
_MOD = None
def enabled() -> bool:
    return os.environ.get("SGLANG_OKC_ROUTER", "1") != "0"
def _module():
    global _MOD
    if _MOD is None:
        from torch.utils.cpp_extension import load_inline
        _MOD = load_inline(
            name="okc_router_v1_90a",
            cpp_sources=CPP_SRC,
            cuda_sources=CUDA_SRC,
            functions=["okc_router_rr", "okc_router_rsk"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
            verbose=False,
        )
    return _MOD
def supported(weight: torch.Tensor) -> bool:
    return (
        enabled()
        and weight.is_cuda
        and weight.dtype == torch.float32
        and tuple(weight.shape) == (N_EXPERTS, HIDDEN)
        and torch.cuda.get_device_capability(weight.device)[0] == 9
    )
def split_hi_lo(weight: torch.Tensor):
    hi = weight.to(torch.bfloat16)
    lo = (weight - hi.to(torch.float32)).to(torch.bfloat16)
    return hi.contiguous(), lo.contiguous()
def warm_up() -> None:
    _module()
def router_logits(x: torch.Tensor, weight: torch.Tensor, hi: torch.Tensor, lo: torch.Tensor) -> Optional[torch.Tensor]:
    m = x.shape[0]
    if x.dtype != torch.bfloat16 or x.dim() != 2 or x.shape[1] != HIDDEN or not 1 <= m <= MAX_TOKENS:
        return None
    if torch.cuda.is_current_stream_capturing() and _MOD is None:
        return None
    mod = _module()
    x = x.contiguous()
    if m <= RR_MAX_TOKENS:
        out = torch.empty((m, N_EXPERTS), dtype=torch.float32, device=x.device)
        rc = mod.okc_router_rr(weight, x, out, RR_ROWS)
    else:
        out = torch.zeros((m, N_EXPERTS), dtype=torch.float32, device=x.device)
        rc = mod.okc_router_rsk(x, hi, lo, out)
    return out if rc == 0 else None
