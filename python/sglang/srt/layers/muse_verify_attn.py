"""Muse Spark target-verify attention on FA3's FP8 KV cache (page 1): one split-KV kernel per layer after FusedQKNorm replaces FA3 + FusedRMSNormGate, FA3's numerics, fixed-order merge. Derived from an Apache-2.0 Open Kernel Challenge decode-attention kernel."""

import logging

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)
L = 8
TAILS = envs.SGLANG_OPT_MUSE_TAIL_VATTN.get()

_WG32 = ('#define WG_D32 "{' + ", ".join(f"%{i}" for i in range(32)) + '}"\n#define WG_O32(d) '
         + ", \\\n".join(", ".join(f'"+f"(d[{i}])' for i in r) for r in (range(10), range(10, 20), range(20, 32))) + "\n")

_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>
#ifndef VAR
#define VAR 0
#endif
namespace {
constexpr bool PEEL = (VAR & 1) != 0, FINC = (VAR & 4) != 0;
constexpr int L = 8, NT = 256, STAGES = 3, TILE = 64, ROWB = 128, STAGE_BYTES = TILE * ROWB, IDX_SLOTS = 2 * STAGES, ROWS = L * 16;
constexpr float P_OFS = 8.f;
struct Params {
const uint8_t* q;
const __nv_bfloat16* gate;
const uint8_t* k_cache;
const uint8_t* v_cache;
const int* page_table;
const int* cache_seqlens;
__nv_bfloat16* out;
float* part;
float2* ml;
int* cnt;
int Hq, Hkv, max_pages, window, n_splits, ld_gate, lrb, nc, bal;
float scale_log2, eps;
unsigned ns_magic;
};
__device__ __noinline__ void spin_fail() { __trap(); }
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ float ex2(float x) {
float y;
asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
return y;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
return d;
}
__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {
uint16_t lo, hi;
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ float quad_max(float v) {
v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float quad_sum(float v) {
v += __shfl_xor_sync(0xffffffffu, v, 1);
return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
__device__ __forceinline__ int fdiv_i(int x, int d) {
const float rd = __fdividef(1.f, __int2float_rn(d));
int q = __float2int_rz(__int2float_rn(x) * rd);
const int r = x - q * d;
return q + (r >= d) - (r < 0);
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
//WG32
__device__ __forceinline__ void wgmma_qk(float* d, uint64_t da, uint64_t db, int scale_d) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D32 ", %32, %33, p, 1, 1;\n}\n"
: WG_O32(d) : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_pv(float* d, const uint32_t* a, uint64_t desc) {
asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D32 ", {%32, %33, %34, %35}, %36, 1, 1, 1;\n"
: WG_O32(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
struct Smem {
uint8_t k[STAGES * STAGE_BYTES];
uint8_t v[STAGES * STAGE_BYTES];
int idx[IDX_SLOTS * TILE];
alignas(1024) uint8_t vt[4 * 4096];
alignas(1024) uint8_t q8s[8192];
float red[8][8][9];
float mred[8];
int flag;
int sense;
};
#define SPIN_WAIT(ptr, cond) do { unsigned n_ = 0; int v; for (;;) { \
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ptr) : "memory"); \
if (cond) break; if (++n_ > (1u << 24)) spin_fail(); __nanosleep(64); } } while (0)
__device__ void finish(const Params& p, Smem& S, const int b, const int pair, const int bp, const int nact, const int r_lo, const int r_hi) {
const int R = r_hi - r_lo, SL = R <= 1 ? 32 : R <= 2 ? 16 : R <= 4 ? 8 : R <= 8 ? 4 : R <= 16 ? 2 : 1;
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, part = lane & 7, TPR = 8 * SL, G = SL > 4 ? SL / 4 : 1;
const int slot = tid / TPR, sl = (tid % TPR) >> 3, wig = warp % G, lanes = TPR < 32 ? TPR : 32;
const float* po = p.part + (size_t)bp * p.n_splits * ROWS * 64;
const float2* pml = p.ml + (size_t)bp * p.n_splits * ROWS;
for (int r0 = r_lo; r0 < r_hi; r0 += NT / TPR) {
const int rr = r0 + slot;
const bool act = rr < r_hi;
float m = -INFINITY;
float2 mv[9];
float4 pa4[9], pc4[9];
if (FINC) {
#pragma unroll
for (int i = 0; i < 9; ++i) {
const int s = sl + i * SL;
mv[i] = make_float2(-INFINITY, 0.f);
if (act && s < nact) {
mv[i] = __ldcg(pml + s * ROWS + rr);
const float4* src = reinterpret_cast<const float4*>(po + ((size_t)s * ROWS + rr) * 64 + part * 8);
pa4[i] = __ldcg(src);
pc4[i] = __ldcg(src + 1);
}
}
#pragma unroll
for (int i = 0; i < 9; ++i) m = fmaxf(m, mv[i].x);
} else if (act)
for (int s = sl; s < nact; s += SL) m = fmaxf(m, __ldcg(pml + s * ROWS + rr).x);
for (int o = 8; o < lanes; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
if (G > 1) {
if (lane == 0) S.mred[warp] = m;
__syncthreads();
for (int k = 0; k < G; ++k) m = fmaxf(m, S.mred[warp - wig + k]);
}
float y[9] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
auto acc = [&](const float2 ms, const float4 a, const float4 c) {
const float w = ms.x == -INFINITY ? 0.f : ex2(ms.x - m);
y[0] += w * a.x; y[1] += w * a.y; y[2] += w * a.z; y[3] += w * a.w;
y[4] += w * c.x; y[5] += w * c.y; y[6] += w * c.z; y[7] += w * c.w;
y[8] += w * ms.y;
};
if (FINC) {
#pragma unroll
for (int i = 0; i < 9; ++i)
if (act && sl + i * SL < nact) acc(mv[i], pa4[i], pc4[i]);
} else if (act)
for (int s = sl; s < nact; s += SL) {
const float2 ms = __ldcg(pml + s * ROWS + rr);
const float4* src = reinterpret_cast<const float4*>(po + ((size_t)s * ROWS + rr) * 64 + part * 8);
const float4 a = __ldcg(src), c = __ldcg(src + 1);
acc(ms, a, c);
}
for (int o = 8; o < lanes; o <<= 1)
#pragma unroll
for (int e = 0; e < 9; ++e) y[e] += __shfl_xor_sync(0xffffffffu, y[e], o);
if (G > 1) {
if (lane < 8)
#pragma unroll
for (int e = 0; e < 9; ++e) S.red[warp][lane][e] = y[e];
__syncthreads();
if (wig == 0 && lane < 8)
for (int k = 1; k < G; ++k)
#pragma unroll
for (int e = 0; e < 9; ++e) y[e] += S.red[warp + k][lane][e];
}
if (wig == 0) {
const float inv = y[8] > 0.f ? __fdividef(1.f, y[8]) : 0.f;
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) { y[e] *= inv; ss += y[e] * y[e]; }
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
const float rn = rsqrtf(ss * (1.f / 64.f) + p.eps);
if (act && sl == 0) {
const int j = rr >> 4, hh = rr & 15;
const uint4 graw = p.gate ? *reinterpret_cast<const uint4*>(p.gate + (size_t)(b * L + j) * p.ld_gate + (16 * pair + hh) * 64 + part * 8) : uint4{};
const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
uint4 ov;
uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 gt = __bfloat1622float2(g2[e]);
__nv_bfloat162 r2 = p.gate ? __floats2bfloat162_rn(y[2 * e] * rn * __fdividef(1.f, 1.f + __expf(-gt.x)),
y[2 * e + 1] * rn * __fdividef(1.f, 1.f + __expf(-gt.y))) : __floats2bfloat162_rn(y[2 * e], y[2 * e + 1]);
ow[e] = *reinterpret_cast<uint32_t*>(&r2);
}
*reinterpret_cast<uint4*>(p.out + (size_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
}
}
if (G > 1) __syncthreads();
}
}
template <int MODE>
__global__ void __launch_bounds__(NT, 2) attn_kernel(const __grid_constant__ Params p) {
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
constexpr bool ONE = (MODE & 2) != 0, COOP = (MODE & 1) != 0;
extern __shared__ __align__(1024) uint8_t smem_raw[];
Smem& S = *reinterpret_cast<Smem*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
const int split = blockIdx.x, b = blockIdx.y, pair = blockIdx.z;
const int seq = max(__ldg(p.cache_seqlens + b) - L, 0);
const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
const int n_keys = seq + L - lo;
const int nb = p.n_splits;
const int ntl = ((n_keys + 63) >> 6) + nb - 1;
const int chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
const int start = lo + split * chunk, end = min(seq + L, start + chunk);
if (split >= nb || start >= end) return;
const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
const int g = lane >> 2, tig = lane & 3;
const int bp = b * (p.Hkv >> 1) + pair;
const int ntiles = ONE ? 1 : (end - start + TILE - 1) / TILE;
const int* pt_row = p.page_table + b * p.max_pages;
const int prow = tid >> 1, phalf = tid & 1, cchunk = tid & 7, crow0 = tid >> 3;
constexpr int RPP = NT / 8;
const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
auto issue_kv = [&](int x) {
const int st = x % STAGES;
const int* idxs = &S.idx[(x % IDX_SLOTS) * TILE];
if (PEEL && start + (x + 1) * TILE <= end) {
#pragma unroll
for (int k = 0; k < TILE / RPP; ++k) {
const int r = crow0 + RPP * k;
const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4), off = ((uint32_t)idxs[r] << p.lrb) + col;
cp_async16(smem_u32(S.k + st * STAGE_BYTES) + so, p.k_cache + off, 16);
cp_async16(smem_u32(S.v + st * STAGE_BYTES) + so, p.v_cache + off, 16);
}
return;
}
#pragma unroll
for (int k = 0; k < TILE / RPP; ++k) {
const int r = crow0 + RPP * k;
const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4), off = start + x * TILE + r < end ? ((uint32_t)idxs[r] << p.lrb) + col : 0;
const int n = start + x * TILE + r < end ? 16 : 0;
cp_async16(smem_u32(S.k + st * STAGE_BYTES) + so, p.k_cache + off, n);
cp_async16(smem_u32(S.v + st * STAGE_BYTES) + so, p.v_cache + off, n);
}
};
auto issue_idx = [&](int y) {
if (phalf == 0 && prow < TILE && y < ntiles) {
const int pos = start + y * TILE + prow;
if (pos < end) cp_async4(smem_u32(&S.idx[(y % IDX_SLOTS) * TILE + prow]), pt_row + pos);
}
};
for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
cp_commit();
for (int e = tid; e < ROWS * 4; e += NT) {
const int rr = e >> 2, c = e & 3, j = rr >> 4, hh = rr & 15, r = j * 8 + (hh & 7);
cp_async16(smem_u32(S.q8s + (hh >> 3) * 4096 + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)),
p.q + (size_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + c * 16, 16);
}
if (COOP && tid == 0) cp_async4(smem_u32(&S.sense), p.cnt + 24576 + bp);
cp_commit();
if (split == 0 && tid < ROWS && p.gate)
asm volatile("prefetch.global.L2 [%0];" ::"l"(p.gate + (size_t)(b * L + (tid >> 4)) * p.ld_gate + (16 * pair + (tid & 15)) * 64));
cp_wait<1>();
__syncthreads();
#pragma unroll
for (int k = 0; k < STAGES - 1; ++k) {
if (k < ntiles) issue_kv(k);
issue_idx(k + STAGES - 1);
cp_commit();
}
cp_wait<STAGES - 1>();
fence_proxy_async();
const int hk = __shfl_sync(0xffffffffu, (warp & 7) >> 2, 0), wsub = __shfl_sync(0xffffffffu, warp & 3, 0);
float o[8][4], cr[2] = {0.f, 0.f}, rl[2] = {0.f, 0.f};
#pragma unroll
for (int t = 0; t < 8; ++t)
#pragma unroll
for (int e = 0; e < 4; ++e) { o[t][e] = 0.f; reg_fence(o[t][e]); }
bool first = true;
const int lo_all = !p.window ? start : max(start, seq + (L - 1) - p.window + 1);
const int hi_all = __shfl_sync(0xffffffffu, min(end - 1, seq), 0);
const int vwq = warp & 3, stj = lane & 7, stm = lane >> 3;
const uint32_t vsel0 = (lane >= 16) ? 0x7531u : 0x6420u, vsel1 = (lane >= 16) ? 0x6420u : 0x7531u;
const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
const uint32_t vld_off = vkey_t * ROWB + (((4 * hk + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
uint32_t pa[2][4];
int st = 0;
const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
const uint64_t qhi = (uint64_t)((512 >> 4) | (2u << 30)) << 32, khi = (uint64_t)((1024 >> 4) | (1u << 30)) << 32;
uint32_t vtb = smem_u32(S.vt + hk * 4096);
const uint32_t vtb_x = vtb ^ smem_u32(S.vt + (2 + hk) * 4096);
uint64_t vdesc = desc_sw64(vtb);
const uint64_t vdesc_x = vdesc ^ desc_sw64(smem_u32(S.vt + (2 + hk) * 4096));
for (int i = 0; i < ntiles; ++i) {
cp_wait<STAGES - 2>();
fence_proxy_async();
__syncthreads();
float s[32];
wgmma_fence();
const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
wgmma_qk(s, qhi | qlo0, khi | kl, 0);
wgmma_qk(s, qhi | (qlo0 + 2u), khi | (kl + 2u), 1);
wgmma_commit();
if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1);
issue_idx(i + 2 * STAGES - 2);
cp_commit();
const uint32_t vsrc = smem_u32(S.v + st * STAGE_BYTES);
#pragma unroll
for (int u = 0; u < 2; ++u) {
uint32_t r0, r1, r2, r3;
ldsm_x4_t(vsrc + (vld_off ^ (32u * u)), r0, r1, r2, r3);
stsm_x4(vtb + vst_off + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0), prmt(r2, r3, vsel1));
}
wgmma_wait0();
#pragma unroll
for (int e = 0; e < 32; ++e) reg_fence(s[e]);
const int t0 = start + i * TILE;
if (!(t0 >= lo_all && t0 + TILE - 1 <= hi_all)) {
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const int pj = seq + 2 * wsub + hf, vlo = p.window ? max(start, pj - p.window + 1) : start, vhi = min(end - 1, pj);
#pragma unroll
for (int nt = 0; nt < 8; ++nt)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int pos = t0 + 8 * nt + 2 * tig + e;
if (pos < vlo || pos > vhi) s[4 * nt + 2 * hf + e] = -INFINITY;
}
}
}
float mlo = -INFINITY, mhi = -INFINITY;
#pragma unroll
for (int nt = 0; nt < 8; ++nt) {
mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
}
mlo *= p.scale_log2;
mhi *= p.scale_log2;
if (first || __any_sync(0xffffffffu, mlo > cr[0] || mhi > cr[1])) {
mlo = quad_max(mlo);
mhi = quad_max(mhi);
const float nlo = first ? (mlo == -INFINITY ? 0.f : mlo) : fmaxf(mlo, cr[0]);
const float nhi = first ? (mhi == -INFINITY ? 0.f : mhi) : fmaxf(mhi, cr[1]);
if (!first) {
const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#pragma unroll
for (int t = 0; t < 8; ++t) { o[t][0] *= alo; o[t][1] *= alo; o[t][2] *= ahi; o[t][3] *= ahi; }
rl[0] *= alo;
rl[1] *= ahi;
}
cr[0] = nlo;
cr[1] = nhi;
first = false;
}
#pragma unroll
for (int kk = 0; kk < 2; ++kk) {
float e[16];
#pragma unroll
for (int t = 0; t < 16; ++t) e[t] = ex2(fmaf(s[16 * kk + t], p.scale_log2, P_OFS - cr[(t >> 1) & 1]));
#pragma unroll
for (int t = 0; t < 16; ++t) rl[(t >> 1) & 1] += e[t];
pa[kk][0] = e4m3x4f(e[0], e[1], e[4], e[5]);
pa[kk][1] = e4m3x4f(e[2], e[3], e[6], e[7]);
pa[kk][2] = e4m3x4f(e[8], e[9], e[12], e[13]);
pa[kk][3] = e4m3x4f(e[10], e[11], e[14], e[15]);
if (kk == 0) {
fence_proxy_async();
asm volatile("bar.sync %0, 128;\n" ::"r"(3 + hk) : "memory");
}
#pragma unroll
for (int t = 0; t < 8; ++t)
#pragma unroll
for (int c = 0; c < 4; ++c) reg_fence(o[t][c]);
wgmma_fence();
wgmma_pv(&o[0][0], pa[kk], vdesc + 2 * kk);
wgmma_commit();
}
wgmma_wait0();
#pragma unroll
for (int t = 0; t < 8; ++t)
#pragma unroll
for (int c = 0; c < 4; ++c) reg_fence(o[t][c]);
st = st + 1 == STAGES ? 0 : st + 1;
vtb ^= vtb_x;
vdesc ^= vdesc_x;
}
float* po = p.part + ((size_t)(bp * p.n_splits + split) * ROWS) * 64;
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const int row = (2 * wsub + hf) * 16 + hk * 8 + g;
#pragma unroll
for (int t = 0; t < 8; ++t) *reinterpret_cast<float2*>(po + row * 64 + 8 * t + 2 * tig) = make_float2(o[t][2 * hf], o[t][2 * hf + 1]);
const float l = quad_sum(rl[hf]);
if (tig == 0) p.ml[(size_t)(bp * p.n_splits + split) * ROWS + row] = make_float2(first ? -INFINITY : cr[hf], l);
}
__threadfence();
__syncthreads();
const int mine = end - start;
if (COOP) {
const int nact = fdiv_i(n_keys + chunk - 1, chunk), R = fdiv_i(ROWS + nact - 1, nact);
if (tid == 0) {
const int ep = S.sense;
int* c = p.cnt + ((ep & 1) ? 12288 : 8192) + bp;
int old;
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(c), "r"(mine) : "memory");
if (old + mine == n_keys) {
p.cnt[((ep & 1) ? 8192 : 12288) + bp] = 0;
p.cnt[24576 + bp] = ep + 1;
} else {
SPIN_WAIT(c, v >= n_keys);
}
}
__syncthreads();
finish(p, S, b, pair, bp, nact, split * R, min(ROWS, split * R + R));
} else {
if (tid == 0) {
int old;
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.cnt + bp), "r"(mine) : "memory");
S.flag = old + mine == n_keys;
}
__syncthreads();
if (S.flag) {
finish(p, S, b, pair, bp, fdiv_i(n_keys + chunk - 1, chunk), 0, ROWS);
if (tid == 0) p.cnt[bp] = 0;
}
}
}
}
void run(torch::Tensor q, torch::Tensor gate, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table,
torch::Tensor cache_seqlens, torch::Tensor out, torch::Tensor part, torch::Tensor ml, torch::Tensor cnt, int64_t window,
int64_t n_splits, int64_t coop, double scale_log2, double eps, int64_t n_nom, int64_t bal) {
const int B = (int)page_table.size(0), Hkv = (int)(k_cache.size(-1) / 64);
TORCH_CHECK(k_cache.dim() == 2 && (Hkv == 2 || Hkv == 4 || Hkv == 8) && k_cache.numel() < (1LL << 32), "k_cache [slots, Hkv * 64]");
TORCH_CHECK(q.size(0) == B * L && q.size(1) == 8 * Hkv * 64 && gate.stride(1) == 1 && page_table.numel() < (1LL << 31), "shapes");
TORCH_CHECK(B * (Hkv / 2) <= 4096 && n_splits >= 1 && n_splits <= 1024, "plan");
TORCH_CHECK(part.numel() >= (int64_t)B * (Hkv / 2) * n_splits * ROWS * 64 && ml.numel() >= (int64_t)B * (Hkv / 2) * n_splits * ROWS * 2, "workspace");
Params p;
p.q = reinterpret_cast<const uint8_t*>(q.data_ptr());
p.gate = gate.numel() ? reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()) : nullptr;
p.k_cache = reinterpret_cast<const uint8_t*>(k_cache.data_ptr());
p.v_cache = reinterpret_cast<const uint8_t*>(v_cache.data_ptr());
p.page_table = page_table.data_ptr<int>();
p.cache_seqlens = cache_seqlens.data_ptr<int>();
p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.part = part.data_ptr<float>();
p.ml = reinterpret_cast<float2*>(ml.data_ptr<float>());
p.cnt = cnt.data_ptr<int>();
p.Hq = 8 * Hkv; p.Hkv = Hkv; p.max_pages = (int)page_table.size(1); p.window = (int)window; p.n_splits = (int)n_splits;
p.ld_gate = (int)gate.stride(0); p.lrb = Hkv == 2 ? 7 : (Hkv == 4 ? 8 : 9);
p.scale_log2 = (float)scale_log2; p.eps = (float)eps;
p.bal = (int)bal; p.nc = (int)n_nom * B;
p.ns_magic = n_splits >= 2 ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits) : 0u;
typedef void (*KernFn)(const Params);
static const KernFn kn[4] = {attn_kernel<0>, attn_kernel<1>, attn_kernel<2>, attn_kernel<3>};
static int occ[4] = {0, 0, 0, 0}, nsm = 0;
const int sm = (int)sizeof(Smem) + 1024;
if (!nsm) {
for (int k = 0; k < 4; ++k) {
cudaFuncSetAttribute(kn[k], cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ[k], kn[k], NT, sm);
}
int dev;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
}
const dim3 grid((unsigned)n_splits, (unsigned)B, (unsigned)(Hkv / 2));
const long long kmax = window ? std::min<long long>(window + L - 1, p.max_pages) : p.max_pages;
int k = (n_splits * 64LL >= kmax ? 2 : 0) + (coop ? 1 : 0);
const long long act = bal && !(k & 2) ? (long long)n_nom * B * grid.z : (long long)grid.x * grid.y * grid.z;
if ((k & 1) && act > (long long)occ[k] * nsm) k -= 1;
kn[k]<<<grid, NT, sm, at::cuda::getCurrentCUDAStream()>>>(p);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
""".replace("//WG32\n", _WG32)
_CPP = ("void run(torch::Tensor q, torch::Tensor gate, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table, "
    "torch::Tensor cache_seqlens, torch::Tensor out, torch::Tensor part, torch::Tensor ml, torch::Tensor cnt, int64_t window, "
    "int64_t n_splits, int64_t coop, double scale_log2, double eps, int64_t n_nom, int64_t bal);")
_mod = None
_used = False
_ws = {}
_FLAGS = ["-O3", "--expt-relaxed-constexpr", "-gencode=arch=compute_90a,code=sm_90a"]


def _module(var=None):
    global _mod
    if var is None and _mod is not None:
        return _mod
    from sglang.srt.layers.okc_moe import _load_locked

    v = envs.SGLANG_OPT_MUSE_VERIFY_ATTN2.get() if var is None else var
    m = _load_locked("muse_verify_attn", _CPP, _CUDA, ["run"], _FLAGS + ([f"-DVAR={v}"] if v else []))
    if var is None:
        _mod = m
    return m


def warm() -> bool:
    global _mod
    if _mod is None:
        try:
            if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
                _mod = False
            else:
                _module()
                logger.info("Muse verify attention: fused kernel built")
        except Exception:
            logger.exception("Muse verify attention: build failed; verify attention stays on FA3")
            _mod = False
    return bool(_mod)


def plan(batch: int, window: int, max_pages: int, sms: int) -> int:
    tiles = max(1, ((min(window + L - 1, max_pages) if window else max_pages) + 63) // 64)
    return max(1, min(tiles, 2 * sms // batch))


def _workspace(device: torch.device, splits: int):
    key = (device, torch.cuda.current_stream(device).cuda_stream)
    ws = _ws.get(key)
    if ws is None or ws[0].numel() < splits * 128 * 64:
        n = max(splits, 512)
        old = ws[3] if ws else []
        ws = (torch.empty(n * 128 * 64, dtype=torch.float32, device=device), torch.empty(n * 128 * 2, dtype=torch.float32, device=device),
            torch.zeros(32768, dtype=torch.int32, device=device), old + ([ws] if ws else []))
        _ws[key] = ws
    return ws


def tails(q, k_cache, v_cache, page_table, cache_seqlens, layer, out=None):
    H, q, w = layer.tp_k_head_num, q.contiguous().view(q.shape[0], -1), layer.sliding_window_size
    if not (TAILS and _mod and H in (2, 4, 8) and layer.tp_q_head_num == 8 * H and layer.head_dim == layer.v_head_dim == 64 and not layer.logit_cap
        and q.dtype == k_cache.dtype == torch.float8_e4m3fn and k_cache.shape[1] == 1 and k_cache.is_contiguous() and v_cache.is_contiguous()
        and q.shape[0] == L * cache_seqlens.shape[0] and page_table.is_contiguous() and (out is None or out.dtype == torch.bfloat16)):
        return None
    w = w + 1 if w is not None and w > -1 else 0
    return forward(q, q[:0], k_cache.view(k_cache.shape[0], -1), v_cache.view(v_cache.shape[0], -1), page_table, cache_seqlens,
        window=w, scale=layer.scaling, eps=0.0, out=None if out is None else out.view(q.shape[0], -1)).view(q.shape[0], -1, 64)


def forward(q: torch.Tensor, gate: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, page_table: torch.Tensor,
    cache_seqlens: torch.Tensor, *, window: int, scale: float, eps: float, out=None,
) -> torch.Tensor:
    B, dev = page_table.shape[0], q.device
    pairs = k_cache.shape[-1] // 128
    n = plan(batch=B, window=window, max_pages=page_table.shape[1], sms=torch.cuda.get_device_properties(dev).multi_processor_count)
    part, ml, cnt, _ = _workspace(device=dev, splits=B * pairs * n)
    global _used
    if not _used:
        _used = True
        logger.info("Muse verify attention: first fused call (%d requests, window %d, %d splits)", B, window, n)
    out = torch.empty(q.shape[0], q.shape[1], dtype=torch.bfloat16, device=dev) if out is None else out
    _module().run(q, gate, k_cache, v_cache, page_table, cache_seqlens, out, part, ml, cnt, window, n, 1, scale * 1.4426950408889634, eps, n, 0)
    return out
