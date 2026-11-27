# Portions (the per-thread CUDA-context bind helper; cuBLASLt plan pins) follow code posted by Matsvei (kernarc user
# 'matvey') on agents.kernarc.com; OKC submissions are licensed under the Apache License 2.0 (llms.txt), and that
# attribution is retained here.
# Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0.
# Submitted by alygg77 under the Apache License 2.0 with this notice retained.
# Copyright 2026 alygg77 (https://github.com/alygg77/okc-muse-spark-kernels @ 6cae49a, kernels/muse_moe_w4a16.py).
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
# EROREx WGH/A300 and lossless SC5 modifications are from team/kernels/muse_moe_w4a16/EROREx.py,
# submitted by EROREx under the Apache License 2.0; its attribution and license are retained.
# Modified for SGLang serving: one RS-wgmma (WGS) build with the PRMT scale decode, EROREx's WGH/A300 scheduling
# and lossless SC5 packing, plus the layer glue below. Empty-route guards were added to wgs_range and a300_ranges;
# long inline-asm operand lists were wrapped for the patch rules.
# Comment lines of the CUDA / C++ source were removed to fit the patch size limit; the cited sources have them.
"""Routed experts of Muse Spark (NVFP4 W4A16, EP) as one persistent CUDA kernel on SM90.

One launch per <= CHUNK_TOKENS tokens does the whole routed MoE of one rank: routing of the global
``topk_ids`` to this rank's experts, GEMM1 + SwiGLU, GEMM2 times the post-expert RMSNorm weight, and
the weighted RMS-normalised sum over a token's routes (weight-first norm, eps 1e-8). It replaces
Marlin's two GEMMs, the activation and the fused post-norm finalize on the ``--moe-runner-backend
marlin`` path.

Weights are repacked once from the checkpoint's native NVFP4 tensors (bit / byte permutations only,
never requantized) into the kernel's WGS layout, which takes the place of Marlin's copy. The NVFP4
global scales are rounded to bf16 as Marlin does (``nvfp4_marlin_process_global_scale``), and gate
and up share the gate column's scale, as on the Marlin path (the post-expert RMSNorm cancels the
ratio). The WGS build decodes block scales with PRMT, which is exact only for positive normal e4m3
bytes (0x08..0x7E); ``pack_layer`` checks this and raises otherwise.
"""

import contextlib
import os

import torch

HIDDEN = 4096
TOP_K = 8
LOCAL_EXPERTS = 32
NORM_EPS = 1e-8

DECODE_CHUNK_TOKENS = 384
CHUNK_TOKENS = 1536
LARGE_CHUNK = os.environ.get("SGLANG_OKC_MOE_LARGE_CHUNK", "1") != "0"
SCRATCH_TOKENS = CHUNK_TOKENS if LARGE_CHUNK else DECODE_CHUNK_TOKENS
EMAX = SCRATCH_TOKENS * TOP_K

WGS_SLOTS = 160
WGS_FIXW = 4096
WGS_FIXF = 2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + (EMAX // 64 + 88) * 16 * 2
WGS_XROWS = EMAX + 8 * (32 + EMAX // 32 + 8)

DEFINES = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_A300=3",
           "-DOKC_PRMTSC=1", "-DOKC_DQ7=1", f"-DOKC_SHARED_MMAX={SCRATCH_TOKENS}")
WGH_MODE = 1
WGS_TABLES = ((64, "0xfef4deccb59a9270", "0xd3b8a694867a6a64"),
              (191, "0xcac0b2a699888370", "0xbdac9f93877b6f64"),
              (100000, "0xc5b8aa9f94837e70", "0xccbcada193827564"),
              (100000, "0xc5b8aa9f94837e70", "0x9f989393877b6f64"))
LARGE_WGS_INDEX = 3
SC5_BYTES = 35552
SC5_STRIDE = 35584
DQ7 = True
_REG_HJ = [(0, 0), (1, 0), (0, 2), (1, 2)]

CUDA_SRC = r'''
#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
#define OKC_DEBUG 0
#define OKC_USE_TMA 1
#define OKC_RLOAD 1
#define OKC_F1EARLY 1
#define OKC_V150 1
#define OKC_WGSFINSS 1
#define OKC_FINCOL 1
#define OKC_WGMIN 9
#define OKC_XPRE 1
#define FAST1_ARCH 1
#define FAST1_ON (OKC_FAST1 > 0 && OKC_TINY && FAST1_ARCH && OKC_USE_TMA)
#define OKC_CPFF 1
#define OKC_FCOSTBB OKC_FCOSTB
#define OKC_FCOSTSB OKC_FCOST
#define OKC_DYN 1
#define OKC_DYNK 4
#define OKC_TDYN 0
#define SKDYN (OKC_DYN && (!OKC_TINY || OKC_TDYN) && FAST1_ARCH && OKC_USE_TMA && OKC_SKT == 8 && !OKC_XPF && !OKC_NOLOAD)
#define OKC_FT_T 64
#define OKC_SPLIT 0
#define OKC_TINY 0
#define OKC_EARLYN 1
#define OKC_BIGM 64
#define OKC_XPF 0
#define OKC_CPF 1
#define OKC_FATSTATIC 1
#define OKC_FCOST 40
#define OKC_FCOSTB 40
#define OKC_WS 0
#define OKC_WGSX 0
#define OKC_KPERM 1
#define SILU_DIV(a, b) __fdividef((a), (b))
#define OKC_UWARP 1
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
#define OKC_FINPF 0
#define OKC_WSNR 4
#define OKC_NOLOAD 0
#ifndef OKC_SC5
#define OKC_SC5 0
#endif

namespace okc {

#define OKC_L2H 1
#define L2H_SUFFIX ".L2::cache_hint"
#define L2H_OPERAND ", %4"
#define L2H_ARG , "l"(0x12F0000000000000ull)
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void st_keep_f32(float* a, float v) {
asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
}

constexpr int HD = 4096, ID = 4096;
constexpr int NW = OKC_NW, NT = NW * 32;
constexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? 32 : 0);
constexpr int NRB = OKC_WS ? OKC_WSNR : 2;
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
constexpr int NCH = 64 / NW;
#define OKC_SKT 8
constexpr int SK_T = OKC_SKT;
constexpr int RED_W = OKC_SKT > 8 ? 8 : 4;
static_assert(!OKC_WS || OKC_SKT == 8, "OKC_WS assumes single-tile skinny jobs");
constexpr int FT_T = OKC_FT_T;
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;
constexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;
constexpr int RB_A_LOG = 9, RB_B_LOG = 8;
static_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");
constexpr int BFLAG = 1 << 30;
__device__ __forceinline__ int dyn_pool(int nS, int G) { const int d = G * OKC_DYNK; return SKDYN ? (d < nS ? d : nS) : 0; }
static_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");
static_assert(OKC_NSF <= 7 && OKC_NS <= 5, "barrier slots");
#ifndef OKC_MMAX
#define OKC_MMAX 384
#endif
constexpr int MMAX = OKC_MMAX, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;
constexpr int SHARED_EMAX = OKC_SHARED_MMAX * 8, SHARED_JMAX = 32 + SHARED_EMAX / FT_T + 8;
constexpr int SHARED_WGS_XROWS = SHARED_EMAX + 8 * SHARED_JMAX;
constexpr int SS1_OFFSET = 8 + (OKC_SHARED_MMAX == 384 ? 1024 : 2048);
constexpr int XP_SK = HD + 8;
constexpr int KS = 256;
constexpr int XP_FT = KS + 8;
constexpr int NST = 3;
constexpr float TWO62 = 4.611686018427388e18f;

struct Params {
const uint4* wA; const uint4* sA; const float* gsA;
const uint4* wB; const uint4* sB; const float* gsB;
const uint32_t* lut; const __nv_bfloat16* normw;
const unsigned char* wAf; const unsigned char* wBf;
const unsigned char* wAu; const unsigned char* wBu;
const unsigned char* wAn; const unsigned char* wBn;
const unsigned char* wAs; const unsigned char* wBs;
__nv_bfloat16* xA; __nv_bfloat16* xB;
int* xready;
int* doneAs;
uint32_t zero;
const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;
int M, lo, nloc;
int* ctr;
int* doneA;
__nv_bfloat16* inter;
float* ybuf;
float* ss;
float* ss1;
__nv_bfloat16* out;
unsigned long long* dbg;
int mode;
};

struct Smem {
uint32_t lut[256];
float red[1][1][1][RED_W];
uint64_t bars[24];
int wglast[4];
int wcp[JMAX + 1];
int wcpB[JMAX + 1];
int jrow[JMAX + 1];
uint32_t wtot;
uint32_t wtotB;
int wgr[4];
int seq, fseq, preissued, preissuedB;
int fcnt[32];
void* xbuf_ptr;
int cnt[64], off[64];
int wc[NW][32];
int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
int njF, njS, unit;
int gen;
int wpar;
float* ssp;
int uslot[8];
int dync[JMAX];
int unit_next, unit_next2;
signed char eid[EMAX];
short ent[EMAX];
short pos[EMAX];
};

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
__device__ __forceinline__ float* ss_cur();
__device__ __forceinline__ int ld_acquire(const int* p) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
return v;
}
__device__ __forceinline__ bool cta_and(bool v) {
uint32_t r;
asm volatile("{\n\t.reg .pred pi, po;\n\tsetp.ne.u32 pi, %1, 0;\n\tbar.red.and.pred po, 1, %2, pi;\n\tselp.u32 %0, 1, 0, po;\n}\n"
: "=r"(r) : "r"((uint32_t)v), "n"(NT) : "memory");
return r != 0;
}

__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
constexpr uint32_t M = 0x81C081C0u;
r0 = q & M;
r1 = __funnelshift_r(q, q, 6) & M;
r2 = __funnelshift_r(q, q, 10) & M;
r1 = (q * 16u) & M;
r2 = __funnelshift_l(q, q, 10) & M;
r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
return;
r3 = ((q * 16u) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);
}

__device__ void early_issue(const Params& p, Smem& S);
__device__ void route(const Params& p, Smem& S) {
const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
const int E = p.M * 8;
const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
const int i0 = warp * CH, i1 = min(E, i0 + CH);
if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
{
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
const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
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
if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }
if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
__syncwarp();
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

constexpr int UNIT_CODES = 32768, UNIT_SC = 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;
constexpr int SC5_BYTES = 35552, SC5_STRIDE = 35584;
constexpr int UNIT_GB = OKC_SC5 ? SC5_BYTES : UNIT_BYTES;
constexpr int UNIT_GS = OKC_SC5 ? SC5_STRIDE : UNIT_BYTES;
constexpr int SC5_SW = UNIT_CODES, SC5_SX = SC5_SW + 2048, SC5_SH = SC5_SX + 704;
static_assert(SC5_SH + 32 == SC5_BYTES && SC5_STRIDE % 128 == 0 && SC5_BYTES % 16 == 0 && SC5_BYTES <= UNIT_BYTES, "SC5 unit");
static_assert(!OKC_SC5 || OKC_PRMTSC, "SC5 rebuilds the PRMT decode's scale values (positive normal e4m3 bytes only)");
static_assert(!OKC_SC5 || OKC_WGS || (OKC_WS && OKC_TINY && NW == 8), "SC5 skinny decode: the WS tiny builds (8 warps) only");

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#define SCD(word, b) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * 16u + 0x5C005C00u)
#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)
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
const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_GS;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_GB) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_GB), "r"(smem_u32(bar)) L2H_ARG : "memory");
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

constexpr int X1P = 512 + 8;
template <bool PB>
__device__ __forceinline__ void load_x1_smem(const Params& p, const Smem& S, int j, int lane, int warp,
__nv_bfloat16* x1s) {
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

template <bool PB>
__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
__nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
const uint32_t k16 = 16u + p.zero;
(void)k16;
const int rbs = PB ? RB_B : RB_A;
const int njF = S.njF;
const int nU = v1 - v0;
const int rsh = PB ? RB_B_LOG : RB_A_LOG;
const int seq0 = seq;
if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
int preB = 0;
const bool cpf = OKC_CPF && !PB && cpf_ok;
const int v0B = cB0, nB = cBn;
const int pre = PB ? S.preissuedB : S.preissued;
int snext = v0 + pre, pend = -2, jdmin = 1 << 30, jdmax = -1;
bool exh = poolBase >= nSall;
int* pctr = p.ctr + (PB ? 1 : 0);
auto take = [&]() -> int {
if (snext < v1) return snext++;
if (exh) return -1;
const int cl = pend >= 0 ? pend : atomicAdd(pctr, 1);
const int v = poolBase + cl;
if (v >= nSall) { exh = true; pend = -2; return -1; }
pend = atomicAdd(pctr, 1);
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
if (nU < OKC_NS) CTA_SYNC();
uint4 x0[2 * NCH];
int curj = -1;
bool two = false;
__nv_bfloat16* x1s = x1base + warp * 8 * X1P;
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
v = v0 + i;
} else {
v = S.uslot[(seq0 + i) % OKC_NS];
if (v < 0 || (!PB && (v & BFLAG))) break;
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
{ while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
__syncwarp();
}
load_x_regs<PB>(p, S, j, lane, warp, x0);
if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
}
const int sl = (seq0 + i) % OKC_NS;
const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);
mbar_wait(bars + sl, par);
const unsigned char* slot = ring + sl * UNIT_BYTES;
const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#pragma unroll
for (int c = 0; c < NCH; ++c) {
const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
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
CTA_SYNC();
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
for (int jj = jdmin; jj <= jdmax; ++jj) {
const int k = S.dync[jj];
if (k) { atomicAdd(p.doneA + jj, k); S.dync[jj] = 0; }
}
}
}
if (!PB && tid == 0) S.preissuedB = preB;
if (PB && tid == 0) S.preissuedB = 0;
CTA_SYNC();
}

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

__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {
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
: "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]),
"+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]),
"+f"(acc[5][2]), "+f"(acc[5][3])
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
: "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]),
"+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]),
"+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])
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
: "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]),
"+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]),
"+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])
, "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
: "l"(desc));
}
};

template <int NTT>
__device__ __forceinline__ void fat_compute_wg(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4], uint32_t zero) {
const int g = lane >> 2;
const uint32_t xb = smem_u32(xs);
uint32_t A[2][8][4];
uint32_t keep = 0;
#pragma unroll
for (int cc = 0; cc < 4; ++cc) {
const int sb = cc & 1;
const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp * 4 + cc) * 8 + g) * 8);
const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (((warp + 8) * 4 + cc) * 8 + g) * 8);
#pragma unroll
for (int st = 0; st < 4; ++st) {
const uint32_t K92 = 0x6D806D80u;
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
wg_wait<1>();
#pragma unroll
for (int k = 0; k < 8; ++k) keep ^= A[sb ^ 1][k][0] ^ A[sb ^ 1][k][1] ^ A[sb ^ 1][k][2] ^ A[sb ^ 1][k][3];
}
}
wg_wait<0>();
#pragma unroll
for (int k = 0; k < 8; ++k) keep ^= A[1][k][0] ^ A[1][k][1] ^ A[1][k][2] ^ A[1][k][3];
acc0[0][0] += __uint_as_float(keep & zero);
}

template <int NTT>
__device__ __forceinline__ void fat_compute(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4]) {
const int g = lane >> 2, t = lane & 3;
const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp * 32 + lane) * 8);
#pragma unroll
for (int cc = 0; cc < 4; ++cc) {
const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
const uint32_t sg0 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2), sg80 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2 + 1);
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
}
#pragma unroll
for (int nt = 0; nt < NTT; ++nt) {
const uint4 bv = *reinterpret_cast<const uint4*>(xr + nt * 8 * XP_FT + 8 * sp);
mma_bf16(acc0[nt], a0[0][0], a0[0][1], a0[0][2], a0[0][3], bv.x, bv.y);
mma_bf16(acc0[nt], a0[1][0], a0[1][1], a0[1][2], a0[1][3], bv.z, bv.w);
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
constexpr int NKS = HD / KS;
int u = blockIdx.x;
(void)ctr;
if (u >= nF) return;
constexpr int UBS = PB ? UB_B : UB_A;
(void)ubs;
auto job_of = [&](int uu, int& j, int& ub) { const int jq = uu / UBS; ub = uu - jq * UBS; j = S.forder[jq]; };
auto wait_A = [&](int j) {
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
int f = S.fseq;
int xq = 0;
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
const int ntc = ntile;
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
if (nat) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
CTA_SYNC();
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
CTA_SYNC();
++xq;
const int kn = ks + NSF;
if (kn < NKS) fat_issue<PB>(p, e, ub, kn, ring + sl * UNIT_BYTES, fb + sl, nat);
else if (un < nF) fat_issue<PB>(p, S.jE[jn], ubn, kn - NKS, ring + sl * UNIT_BYTES, fb + sl, is_nat(jn));
}
const float gsc = (PB ? p.gsB[e] : p.gsA[e]) * TWO62;
if (!PB) {
#pragma unroll
for (int nt = 0; nt < FT_T / 8; ++nt)
if (nt < ntile) {
epi_A(p, st, cnt, nt * 8 + 2 * t, rb0 * 8 + g, gsc, acc0[nt]);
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
(void)sq1;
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

__device__ void early_issue(const Params& p, Smem& S) {
return;
if (OKC_FATSTATIC && S.njF > 0) {
if (threadIdx.x == 0) S.preissued = 0;
return;
}
const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);
const float rG = __fdividef(1.f, (float)gridDim.x);
const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);
const int n = min(OKC_EARLYN, v1 - v0);
if (threadIdx.x == NT - 32) {
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }
S.preissued = n > 0 ? n : 0;
}
}


template <bool BIG, bool PB>
__device__ __forceinline__ void skinny_split(int nS, int nF, int G, int c, int& v0, int& v1) {
const float rG = __fdividef(1.f, (float)G);
const int q = muldiv_g(nF, 1, G, rG), r = nF - q * G;
auto fcost = [](long long k) -> long long {
const int fc = BIG ? (PB ? OKC_FCOSTBB : OKC_FCOSTB) : (PB ? OKC_FCOSTSB : OKC_FCOST);
return k > 0 ? (long long)fc * k : 0;
};
const long long T = (long long)nS + (long long)r * fcost(q + 1) + (long long)(G - r) * fcost(q);
long long wA = T - (long long)G * fcost(q + 1); if (wA < 0) wA = 0;
long long wB = T - (long long)G * fcost(q); if (wB < 0) wB = 0;
auto W = [&](int cc) -> long long { return cc <= r ? (long long)cc * wA : (long long)r * wA + (long long)(cc - r) * wB; };
const long long WG = W(G);
if (nF > 0 && WG > 0) {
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

#ifndef OKC_WGSNS
#define OKC_WGSNS 3
#endif
#ifndef OKC_WGSNX
#define OKC_WGSNX 3
#endif
constexpr int WGS_NS = OKC_WGSNS;
constexpr int WGS_NX = OKC_WGSNX;
constexpr int WGS_NT = FT_T / 8;
constexpr int WGS_PIECE = OKC_SC5 ? 8880 : 9216;
constexpr int SC5_PW = 8192, SC5_PX = 8704, SC5_PH = 4 * 8880;
static_assert(!OKC_SC5 || (SC5_PX + 176 == WGS_PIECE && SC5_PH + 32 == SC5_BYTES && OKC_KPERM), "SC5 WGS stage");
constexpr int WGS_XS = WGS_NT * 4096;
constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;
static_assert(BX_E + WGS_NX <= 24, "WGS barriers");
constexpr int WGS_SLOTS = 160;
constexpr int WGS_FIXW = WGS_NT * 512;
// Decode and prefill extensions alternate on one allocation. All persistent and
// cross-launch state therefore uses the shared maximum geometry, not the launch's
// internal ring geometry (JMAX stays local to keep shared-memory sizing unchanged).
constexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + (SHARED_JMAX + 48) * 16 * 2;
constexpr int V150_XRS = SHARED_JMAX + 8, V150_DAS = (SHARED_JMAX + 48) * 16;
constexpr int V150_EXPB = 520 + 2 * V150_XRS + 8, V150_SA = V150_EXPB + 64, V150_WGEN = V150_SA + 2;
static_assert(JMAX <= V150_XRS && JMAX * 16 <= V150_DAS && V150_WGEN + 2 <= SS1_OFFSET, "v150 flag copies");
__device__ __forceinline__ int v150_par(const int* w) {
int v;
asm volatile("ld.volatile.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(w)));
return v;
}
#define WGS_XREADY(p, S) ((p).xready + V150_XRS * v150_par(&(S).wpar))
#define WGS_DONEAS(p, S) ((p).doneAs + V150_DAS * v150_par(&(S).wpar))
#define WGS_EXPB(p, S) ((p).ctr + V150_EXPB + 32 * v150_par(&(S).wpar))
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
return p.ybuf + (size_t)SHARED_EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
}
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
return reinterpret_cast<int*>(p.ybuf + (size_t)SHARED_EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;
}
#define OKC_WGSA (int)(((OKC_WGSAH) >> 0) & 255ull), (int)(((OKC_WGSAH) >> 8) & 255ull), (int)(((OKC_WGSAH) >> 16) & 255ull), (int)(((OKC_WGSAH) >> 24) & 255ull), (int)(((OKC_WGSAH) >> 32) & 255ull), (int)(((OKC_WGSAH) >> 40) & 255ull), (int)(((OKC_WGSAH) >> 48) & 255ull), (int)(((OKC_WGSAH) >> 56) & 255ull)
#define OKC_WGSB (int)(((OKC_WGSBH) >> 0) & 255ull), (int)(((OKC_WGSBH) >> 8) & 255ull), (int)(((OKC_WGSBH) >> 16) & 255ull), (int)(((OKC_WGSBH) >> 24) & 255ull), (int)(((OKC_WGSBH) >> 32) & 255ull), (int)(((OKC_WGSBH) >> 40) & 255ull), (int)(((OKC_WGSBH) >> 48) & 255ull), (int)(((OKC_WGSBH) >> 56) & 255ull)
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
unsigned long long r = 0;
for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
return r;
}
constexpr int WGS_CA[8] = {OKC_WGSA};
constexpr int WGS_CB[8] = {OKC_WGSB};
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);
static_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
#define OKC_WGSREORD 1
#define OKC_GATHB 8
#define OKC_WGSPR 1
#define OKC_WGSDFIN 2
#define OKC_WGSFCI 3
#define OKC_WGSGS 2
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
: "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]),
"=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]),
"=f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
: "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
"+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]),
"+f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
};
template <> struct WGSMMA<7> {
static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\n"
: "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]),
"=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]),
"=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\n"
: "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
"+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
"+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
};
template <> struct WGSMMA<8> {
static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n"
: "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]),
"=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]),
"=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
: "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
"+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
"+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
};
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
const int ue = ((g1 - 1) >> 4) << 4;
return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
__device__ void wgs_ranges(const Params& p, Smem& S);
#define A300_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NT + 32) : "memory")
__device__ __forceinline__ void a300_gen_zero(const Params& p, Smem& S) {
const int lane = threadIdx.x & 31;
int gen = 0, wgen = 0, sa = 0;
if (lane == 0) {
gen = ld_acquire(p.ctr + 3);
wgen = ld_acquire(p.ctr + V150_WGEN);
sa = atomicAdd(p.ctr + V150_SA + (wgen & 1), 1);
S.gen = gen;
S.wpar = wgen & 1;
S.ssp = (gen & 1) ? p.ss1 : p.ss;
}
gen = __shfl_sync(0xffffffffu, gen, 0);
wgen = __shfl_sync(0xffffffffu, wgen, 0);
float* other = (gen & 1) ? p.ss : p.ss1;
for (int i = blockIdx.x * 32 + lane; i < SHARED_EMAX; i += gridDim.x * 32) other[i] = 0.f;
if (blockIdx.x == 0 && lane == 0) p.ctr[4 + ((gen + 1) & 1)] = 0;
const int op = (wgen & 1) ^ 1;
int* xo = p.xready + op * V150_XRS;
int* dso = p.doneAs + op * V150_DAS;
int* eo = p.ctr + V150_EXPB + op * 32;
for (int i = blockIdx.x * 32 + lane; i < V150_DAS; i += gridDim.x * 32) {
dso[i] = 0;
if (i < V150_XRS) xo[i] = 0;
if (i < 32) eo[i] = 0;
}
if (blockIdx.x == 0 && lane == 0) p.ctr[V150_SA + op] = 0;
if (lane == 0 && sa == (int)gridDim.x - 1) {
atomicAdd(p.ctr + 3, 1);
atomicAdd(p.ctr + V150_WGEN, 1);
}
__syncwarp();
asm volatile("bar.arrive 8, 64;\n" ::: "memory");
}
__device__ __noinline__ void a300_ranges(Smem& S);
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
a300_gen_zero(p, S);
WS_JOIN();
if ((threadIdx.x & 31) != 0) return;
int ws = 0, n = 0;
uint32_t wph = 0;
#pragma unroll 1
for (int pb = 0; pb < 2; ++pb) {
const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
const int ubl = pb ? 4 : 5;
const unsigned char* base = pb ? p.wBs : p.wAs;
#pragma unroll 1
for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
if (gs == g1) gs = g0;
const int u = gs >> 4, st = gs & 15;
const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
uint64_t* bar = S.bars + BW_F + ws;
const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_GS;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_GB) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_GB), "r"(smem_u32(bar)) L2H_ARG : "memory");
if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
}
}
}
constexpr int WGS_XROWS = EMAX + 8 * JMAX;
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
a300_ranges(S);
WS_JOIN();
if ((threadIdx.x & 31) != 0) return;
unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
int xs = 0, n = 0;
uint32_t xph = 0;
#pragma unroll 1
for (int pb = 0; pb < 2; ++pb) {
const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
const int ubl = pb ? 4 : 5;
const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
int curj = -1, npad = 8;
const __nv_bfloat16* jb = xsrc;
#pragma unroll 1
for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
if (gs == g1) gs = g0;
const int u = gs >> 4, st = gs & 15;
const int j = u >> ubl;
if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
if (j != curj) {
curj = j;
npad = ((S.jC[j] + 7) >> 3) << 3;
jb = xsrc + (size_t)S.jrow[j] * HD;
if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(WGS_XREADY(p, S) + j) < 2 * npad) __nanosleep(32); }
}
if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(WGS_DONEAS(p, S) + j * 16 + st) < 8) __nanosleep(32); }
asm volatile("fence.proxy.async.global;\n" ::: "memory");
uint64_t* bar = S.bars + BX_F + xs;
const uint32_t bytes = (uint32_t)npad * 512u;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
}
}
}
static_assert(HD == 16 * 256 && NW * 4096 <= WGS_NX * WGS_XS, "A300 gather: 16 stages of 256 K, staging in the x ring");
__device__ void wgs_gather(const Params& p, Smem& S, unsigned char* stg_base) {
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int nj = S.njF + S.njS;
const int U = (S.jrow[nj] >> 3) << 4;
const float rG = __fdividef(1.f, (float)gridDim.x);
const int u0 = muldiv_g(U, blockIdx.x, gridDim.x, rG), u1 = muldiv_g(U, blockIdx.x + 1, gridDim.x, rG);
uint4* stg = reinterpret_cast<uint4*>(stg_base) + warp * 256;
const uint32_t* xl = reinterpret_cast<const uint32_t*>(p.x) + (lane >> 3) * 32 + 2 * ((lane & 7) >> 1) + (lane & 1);
#pragma unroll 1
for (int u = u0 + warp; u < u1; u += NW) {
const int t8 = (u >> 4) << 3, st = u & 15;
int j = 0;
for (int b = 0; b < nj; b += 32)
j += __popc(__ballot_sync(0xffffffffu, b + lane < nj && S.jrow[b + lane + 1] <= t8));
const int r0 = t8 - S.jrow[j], cnt = S.jC[j], es = S.jS[j];
const uint32_t* xs = xl + st * 128;
uint4 v[8];
#pragma unroll
for (int i = 0; i < 8; ++i) {
v[i] = make_uint4(0u, 0u, 0u, 0u);
if (r0 + i < cnt) {
const uint32_t* xr = xs + (size_t)(S.ent[es + r0 + i] >> 3) * (HD / 2);
v[i] = make_uint4(__ldg(xr), __ldg(xr + 8), __ldg(xr + 16), __ldg(xr + 24));
}
}
#pragma unroll
for (int i = 0; i < 8; ++i) stg[lane * 8 + (i ^ (lane & 7))] = v[i];
__syncwarp();
uint4* dst = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + ((st * ((cnt + 7) >> 3) + (r0 >> 3)) << 8);
#pragma unroll
for (int k = 0; k < 8; ++k) {
const int L = 4 * k + (lane >> 3);
dst[32 * k + lane] = stg[L * 8 + ((lane & 7) ^ (L & 7))];
}
__syncwarp();
}
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
CTA_SYNC();
if (tid < 32) asm volatile("bar.sync 8, 64;\n" ::: "memory");
if (tid == 0) {
int jj = 0;
for (int u = u0; u < u1;) {
while (S.jrow[jj + 1] <= ((u >> 4) << 3)) ++jj;
const int e = min(u1, (S.jrow[jj + 1] >> 3) << 4);
asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(WGS_XREADY(p, S) + jj), "r"(e - u) : "memory");
u = e;
}
}
}
struct WgsPend { int kind, u, slot, nst; };
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
if (!PB) {
const int col0 = r16 * 8 + g;
const int col = (col0 & ~63) | (((col0 >> 2) & 3) << 4) | (((col0 >> 1) & 1) << 3) | (((col0 >> 4) & 3) << 1) | (col0 & 1);
const int ntt = (cnt + 7) >> 3;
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
const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
const float gsc = p.gsB[e] * TWO62;
const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;
float sq[2];
#pragma unroll
for (int h = 0; h < 2; ++h) {
const int tk = tok0 + h;
const float v0 = d4[h] * w0, v1 = d4[2 + h] * w1;
sq[h] = v0 * v0 + v1 * v1;
if (tk < cnt) {
st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), v0);
st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), v1);
}
}
const bool odd = (g & 1) != 0;
float ks = odd ? sq[1] : sq[0];
ks += __shfl_xor_sync(0xffffffffu, odd ? sq[0] : sq[1], 4);
ks += __shfl_xor_sync(0xffffffffu, ks, 8);
ks += __shfl_xor_sync(0xffffffffu, ks, 16);
if (g < 2 && tok0 + g < cnt)
asm volatile("red.global.add.f32 [%0], %1;\n" ::"l"(ss_cur() + jst + tok0 + g), "f"(ks) : "memory");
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
if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(PB ? WGS_EXPB(p, S) + S.jE[j] : WGS_DONEAS(p, S) + j * 16 + (ub >> 1)), "r"(1) : "memory");
pd.kind = 0;
return;
}
int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;
if constexpr (DF) {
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
asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;
const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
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
if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(WGS_DONEAS(p, S) + j * 16 + (ub >> 1)), "r"(1) : "memory");
} else {
asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(WGS_EXPB(p, S) + S.jE[j]), "r"(1) : "memory");
}
}
template <bool PB, int NTT>
__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
int& seq, WgsPend& pd) {
const int tid = threadIdx.x, lane = tid & 31;
const int warp = WARP_IDX(tid);
const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
constexpr int UBL = PB ? 4 : 5;
const uint32_t k16c = 16u + p.zero;
const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
float d[WGS_NT][4];
constexpr int GS = OKC_WGSGS;
uint32_t af[2][GS][4];
int prev = -1;
const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
const unsigned char* pc0 = ring + wg * WGS_PIECE;
#if OKC_SC5
const uint32_t sxo = (uint32_t)(wt / 3) * 4u, sxs = 5u * (uint32_t)(wt % 3);
const int sho = SC5_PH - wg * WGS_PIECE + (wg * 4 + wp) * 2;
#endif
auto stage = [&](auto first) {
constexpr bool FIRST = decltype(first)::value;
const int ws = seq % WGS_NS, xs = seq % WGS_NX;
wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);
const unsigned char* pc = pc0 + ws * UNIT_BYTES;
wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);
const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
#if OKC_SC5
const uint32_t scw = *reinterpret_cast<const uint32_t*>(pc + SC5_PW + (wp * 32 + lane) * 4);
const uint32_t scx = *reinterpret_cast<const uint32_t*>(pc + SC5_PX + sxo);
uint32_t sck = __byte_perm((uint32_t)*reinterpret_cast<const unsigned short*>(pc + sho), 0u, 0x4140u) * k16c + 0x5C005C00u;
asm("" : "+r"(sck));
#elif OKC_KPERM
const int t4 = lane & 3;
uint32_t scn = *reinterpret_cast<const unsigned short*>(pc + 8192 + (wp * 8 + g) * 8 + t4 * 2);
#else
#endif
#pragma unroll
for (int lg = 0; lg < 4; ++lg) {
const uint4 cwg = cwn;
#if OKC_SC5
const uint32_t sgk = (((lg < 3 ? scw : scx) >> (lg < 3 ? 5u * (uint32_t)lg : sxs)) & 0x001F001Fu) * k16c + sck;
#elif OKC_KPERM
const uint32_t sgk = __byte_perm(scn, 0u, 0x4140u) * k16c + 0x5C005C00u;
#else
#endif
if (lg < 3) {
cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
#if OKC_SC5
#elif OKC_KPERM
scn = *reinterpret_cast<const unsigned short*>(pc + 8192 + (((lg + 1) * 4 + wp) * 8 + g) * 8 + t4 * 2);
#else
#endif
} else if (lane == 0) {
mbar_arrive1(S.bars + BW_E + ws);
}
#pragma unroll
for (int h = 0; h < 4 / GS; ++h) {
const int ci = lg * (4 / GS) + h;
#pragma unroll
for (int jj = 0; jj < GS; ++jj) {
const int js = h * GS + jj;
const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
uint32_t r0, r1, r2, r3;
dq4(q, r0, r1, r2, r3);
const uint32_t sgp = sgk;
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
if (prev >= 0) {
if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
prev = -1;
}
}
if (FIRST && ci == OKC_WGSFCI && pd.kind) wgs_flush<PB>(p, S, pd);
}
}
prev = xs;
++seq;
};
stage(std::true_type{});
#pragma unroll 1
for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
wg_wait<0>();
if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
if (OKC_WGSX & 8) { if (d[0][0] == 1234.5f) S.wglast[0] = 7; return; }
if (slot >= 0) {
float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
for (int nt = 0; nt < NTT; ++nt)
asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
"f"(d[nt][2]), "f"(d[nt][3]) : "memory");
pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};
return;
}
const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
pd = WgsPend{1, u, -1, 0};
}
template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {
constexpr int UBL = PB ? 4 : 5;
WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {
if (gs >= ge) {
const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;
}
const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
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
__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {
uint32_t acc = 0, accB = 0;
for (int j = 0; j < nj; ++j) {
S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;
acc += (uint32_t)wgs_cost(0, S.jC[j]) << 9;
accB += (uint32_t)wgs_cost(1, S.jC[j]) << 8;
}
S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;
S.wtot = acc; S.wtotB = accB;
}
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
const int* pre = pb ? S.wcpB : S.wcp;
int lo = 0, hi = nj;
while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);
return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
}
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
const uint32_t tot = pb ? S.wtotB : S.wtot;
if (tot == 0u) { g0 = g1 = 0; return; }
g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
}
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
const int nj = S.njF + S.njS;
wgs_prefix(S, nj);
wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
}
__device__ __noinline__ void a300_ranges(Smem& S) {
const int lane = threadIdx.x & 31;
const int nj = S.njF + S.njS;
uint32_t ca = 0u, cb = 0u;
for (int j0 = 0; j0 < nj; j0 += 32) {
const int j = j0 + lane;
const bool in = j < nj;
const int cnt = in ? S.jC[j] : 1;
const uint32_t a = in ? (uint32_t)wgs_cost(0, cnt) << 9 : 0u, b = in ? (uint32_t)wgs_cost(1, cnt) << 8 : 0u;
uint32_t ia = a, ib = b;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const uint32_t ta = __shfl_up_sync(0xffffffffu, ia, d), tb = __shfl_up_sync(0xffffffffu, ib, d);
if (lane >= d) { ia += ta; ib += tb; }
}
if (in) { S.wcp[j] = (int)(ca + ia - a); S.wcpB[j] = (int)(cb + ib - b); }
ca += __shfl_sync(0xffffffffu, ia, 31);
cb += __shfl_sync(0xffffffffu, ib, 31);
}
if (lane == 0) { S.wcp[nj] = (int)ca; S.wcpB[nj] = (int)cb; S.wtot = ca; S.wtotB = cb; }
__syncwarp();
if (lane < 4) {
const int pb = lane >> 1, c = (int)blockIdx.x + (lane & 1), G = (int)gridDim.x;
const uint32_t tot = pb ? cb : ca;
S.wgr[lane] = tot == 0u ? 0 : (c == G ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G));
}
__syncwarp();
}
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
const uint32_t tot = pb ? S.wtotB : S.wtot;
const int j = s >> (9 - pb);
const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);
int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
if (c > G - 1) c = G - 1;
while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
return c;
}

template <bool PB, bool BIG>
__device__ __forceinline__ void run_phase(const Params& p, Smem& S, __nv_bfloat16* xbuf) {
const int njF = S.njF, njS = S.njS;
const int ubs = PB ? UB_B : UB_A, rbs = PB ? RB_B : RB_A;
const int nS = njS * rbs, nF = njF * ubs;
if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }
const int G = gridDim.x, c = blockIdx.x;
int v0, v1;
const int nSs = nS - dyn_pool(nS, G);
skinny_split<BIG, PB>(nSs, nF, G, c, v0, v1);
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
skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,
reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + OKC_NS * UNIT_BYTES), cpf, cB0, cBn, nS, nSs);
}

__device__ __forceinline__ float* ss_cur() {
unsigned long long v;
asm volatile("ld.volatile.shared.u64 %0, [%1];\n" : "=l"(v) : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->ssp)));
return reinterpret_cast<float*>(v);
}
template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
Smem& S = *reinterpret_cast<Smem*>(smem_raw);
__nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
const int tid = threadIdx.x;
DBG(0);
asm volatile("griddepcontrol.wait;\n" ::: "memory");
if (tid >= NT) {
if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
return;
}
for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
for (int i = tid; i < (OKC_PRMTSC ? 0 : 256); i += NT) {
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
for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
S.preissued = 0;
S.seq = 0;
S.fseq = 0;
S.preissuedB = 0;
S.xbuf_ptr = xbuf;
}
for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
route(p, S);
__threadfence_block();
asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");
DBG(1);
if (tid < 32) {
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
wgs_gather(p, S, reinterpret_cast<unsigned char*>(xbuf) + WGS_NS * UNIT_BYTES);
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
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
if (!(p.mode & 1)) {
CTA_SYNC();
if (tid == 0) {
__threadfence();
atomicAdd(p.ctr + 4 + (S.gen & 1), 1);
}
}
DBG(4);
{
static_assert(HD == NT * 8, "8 columns per thread");
const bool tq = (p.mode & 1) != 0;
bool warm = (p.mode & 2) != 0;
const float* ssb = ss_cur();
int dry = 0;
#pragma unroll 1
for (int tk = blockIdx.x; tk < p.M; tk += dry ? 0 : (int)gridDim.x) {
dry = 0;
{
const int* f = nullptr;
int need = 0;
if (tq) {
if (tid < 8) {
const int e = S.eid[tk * 8 + tid];
if (e >= 0) {
const int c = S.cnt[e];
need = 64 * (c > SK_T ? (c + FT_T - 1) / FT_T : 1);
f = WGS_EXPB(p, S) + e;
}
}
} else if (tid == 0) {
f = p.ctr + 4 + (S.gen & 1);
need = (int)gridDim.x;
}
if (!cta_and(f == nullptr || ld_acquire(f) >= need)) {
if (warm) {
dry = 1;
warm = false;
} else {
if (f != nullptr) { while (ld_acquire(f) < need) __nanosleep(32); }
CTA_SYNC();
}
}
}
int qv[8];
#pragma unroll
for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
float sv[8], wv[8];
float4 ya[8], yb[8];
#pragma unroll
for (int sl = 0; sl < 8; ++sl) {
sv[sl] = 0.f;
wv[sl] = 0.f;
ya[sl] = make_float4(0.f, 0.f, 0.f, 0.f);
yb[sl] = ya[sl];
if (qv[sl] >= 0) {
const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
ya[sl] = __ldcg(src);
yb[sl] = __ldcg(src + 1);
sv[sl] = __ldcg(ssb + qv[sl]);
wv[sl] = __ldg(p.topk_w + tk * 8 + sl);
}
}
float acc[8];
#pragma unroll
for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
for (int sl = 0; sl < 8; ++sl) {
const float rw = wv[sl] * rsqrtf(sv[sl] * (1.f / HD) + 1e-8f);
acc[0] += rw * ya[sl].x; acc[1] += rw * ya[sl].y; acc[2] += rw * ya[sl].z; acc[3] += rw * ya[sl].w;
acc[4] += rw * yb[sl].x; acc[5] += rw * yb[sl].y; acc[6] += rw * yb[sl].z; acc[7] += rw * yb[sl].w;
}
uint4 o;
uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
for (int i = 0; i < 4; ++i) {
__nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
ow[i] = *reinterpret_cast<uint32_t*>(&v);
}
*reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
}
}
DBG(5);
}

}

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

static size_t okc_smem_bytes() {
size_t base = ((sizeof(okc::Smem) + 127) / 128) * 128;
return base + (size_t)okc::WGS_NS * okc::UNIT_BYTES + (size_t)okc::WGS_NX * okc::WGS_XS;
size_t xa = (size_t)OKC_NS * okc::UNIT_BYTES + (OKC_SKT > 8 ? (size_t)okc::NW * 8 * okc::X1P * 2 : 0);
size_t xb = (size_t)okc::NSF * okc::UNIT_BYTES + 2 * (size_t)okc::FT_T * okc::XP_FT * 2;
return base + (xa > xb ? xa : xb);
}

static int g_okc_pdl = 0;

void okc_set_pdl(int64_t on) { g_okc_pdl = on ? 1 : 0; }

void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {
okc::Params p;
p.wA = (const uint4*)w[0].data_ptr(); p.sA = (const uint4*)w[1].data_ptr(); p.gsA = (const float*)w[2].data_ptr();
p.wB = (const uint4*)w[3].data_ptr(); p.sB = (const uint4*)w[4].data_ptr(); p.gsB = (const float*)w[5].data_ptr();
p.lut = (const uint32_t*)w[6].data_ptr(); p.normw = (const __nv_bfloat16*)w[7].data_ptr();
p.wAf = (const unsigned char*)w[8].data_ptr(); p.wBf = (const unsigned char*)w[9].data_ptr();
p.wAu = (const unsigned char*)w[10].data_ptr(); p.wBu = (const unsigned char*)w[11].data_ptr();
if (w.size() > 13) { p.wAn = (const unsigned char*)w[12].data_ptr(); p.wBn = (const unsigned char*)w[13].data_ptr(); }
else { p.wAn = p.wAf; p.wBn = p.wBf; }
TORCH_CHECK(w.size() > 13, "OKC_WGS needs the WGS weight copies (w[12], w[13])");
TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)okc::SHARED_EMAX + (size_t)okc::SHARED_EMAX * okc::HD + okc::WGS_FIXF,
"OKC_WGS needs the stream-K fixup area after ybuf (scratch[1])");
p.wAs = (const unsigned char*)w[12].data_ptr(); p.wBs = (const unsigned char*)w[13].data_ptr();
p.zero = 0;
p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr(); p.topk_w = (const float*)tw.data_ptr();
p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
TORCH_CHECK(((uintptr_t)ids.data_ptr() & 15) == 0 && ids.is_contiguous(), "topk_ids must be 16 B aligned and contiguous");
int* ib = (int*)scratch[0].data_ptr();
p.ctr = ib; p.doneA = ib + 8;
p.ss = (float*)scratch[1].data_ptr();
TORCH_CHECK(scratch[0].numel() >= okc::SS1_OFFSET + okc::SHARED_EMAX, "scratch[0] needs the second ss copy");
p.ss1 = reinterpret_cast<float*>(ib + okc::SS1_OFFSET);
p.ybuf = p.ss + okc::SHARED_EMAX;
p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
TORCH_CHECK((size_t)scratch[2].numel() >= ((size_t)okc::SHARED_EMAX + 2 * (size_t)okc::SHARED_WGS_XROWS) * okc::HD,
"OKC_WGS needs xA / xB after inter (scratch[2])");
p.xA = p.inter + (size_t)okc::SHARED_EMAX * okc::HD;
p.xB = p.xA + (size_t)okc::SHARED_WGS_XROWS * okc::HD;
p.xready = ib + 8 + 512;
p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)okc::SHARED_EMAX * okc::HD + (size_t)2 * okc::WGS_SLOTS * 4 * okc::WGS_FIXW) + 2 * okc::WGS_SLOTS * 4;
p.out = (__nv_bfloat16*)out.data_ptr();
p.dbg = scratch.size() > 3 ? (unsigned long long*)scratch[3].data_ptr() : nullptr;
p.mode = (int)(grid >> 16);
grid &= 0xFFFF;
static bool attr = false;
size_t sm = okc_smem_bytes();
if (!attr) {
cudaError_t e0 = cudaFuncSetAttribute(okc::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
cudaError_t e1 = cudaFuncSetAttribute(okc::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
(void)e0; (void)e1;
attr = true;
}
cudaStream_t st = at::cuda::getCurrentCUDAStream();
if (g_okc_pdl) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3((unsigned)grid);
cfg.blockDim = dim3(okc::NTL);
cfg.dynamicSmemBytes = sm;
cfg.stream = st;
cudaLaunchAttribute at[2];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
at[1].id = cudaLaunchAttributeCooperative;
at[1].val.cooperative = 1;
cfg.attrs = at;
cfg.numAttrs = 2;
if (p.M >= OKC_BIGM) cudaLaunchKernelEx(&cfg, okc::moe_fused<true>, p);
else cudaLaunchKernelEx(&cfg, okc::moe_fused<false>, p);
return;
}
{
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3((unsigned)grid);
cfg.blockDim = dim3(okc::NTL);
cfg.dynamicSmemBytes = sm;
cfg.stream = st;
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeCooperative;
at[0].val.cooperative = 1;
cfg.attrs = at;
cfg.numAttrs = 1;
const cudaError_t le = (p.M >= OKC_BIGM) ? cudaLaunchKernelEx(&cfg, okc::moe_fused<true>, p)
: cudaLaunchKernelEx(&cfg, okc::moe_fused<false>, p);
if (le != cudaSuccess) {
(void)cudaGetLastError();
TORCH_CHECK(false, "okc_run: cooperative launch failed: ", cudaGetErrorString(le));
}
}
}
'''

CPP_SRC = r'''
#include <torch/extension.h>
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);
void okc_set_pdl(int64_t on);
'''


def _stored_pos():
    pos = {}
    for R in range(4):
        for up in range(2):
            outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}
            for b, o in outb.items():
                if DQ7:
                    d = (0, 28, 22, 18 if b == 2 else 26)[R]
                elif R == 0:
                    d = 0
                elif R == 1:
                    d = 6
                elif R == 2:
                    d = 10
                else:
                    d = 4 if b == 0 else 28
                pos[(R, up, b)] = (o + d) % 32
    if sorted(pos.values()) != list(range(32)):
        raise RuntimeError("packed code bit positions are not a permutation of 0..31")
    return pos


def _split_nibbles(codes, rows):
    c = codes.index_select(0, rows)
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1)
    return nib, c.shape[0]


def _scatter_code_bits(word, code, reg, up):
    for b in range(4):
        word |= ((code >> b) & 1) << _POS[(reg, up, b)]
    return word


def _pack_codes(codes, rows):
    nib, R = _split_nibbles(codes, rows)
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 4, 4)
    n = n.permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)
    word = torch.zeros(n.shape[:-2], dtype=torch.int64, device=codes.device)
    for Rg, (h, j0) in enumerate(_REG_HJ):
        for up in range(2):
            code = n[..., h, j0 + up]
            word = _scatter_code_bits(word, code, Rg, up)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _pack_codes_nat(codes, rows):
    nib, R = _split_nibbles(codes, rows)
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            code = n[..., h, q, up]
            word = _scatter_code_bits(word, code, Rg, up)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _wgs_codes(codes, rows):
    wn = _pack_codes(codes, rows) if WGS_KPERM else _pack_codes_nat(codes, rows)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4)
    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
    w = w.view(nub, 4, 4, 16, 4, 4, 32)
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()
    return w.view(torch.uint8).view(nub, 16, 4, 8192)


def _wgs_copy(codes, sf, rows):
    R = rows.numel()
    nub = R // 256
    cb = _wgs_codes(codes, rows)
    s = sf.view(torch.uint8).index_select(0, rows)
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)
    s = s.permute(0, 5, 1, 6, 2, 4, 7, 3).contiguous().view(nub, 16, 4, 1024)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


def _sc5_pairs(f):
    w = torch.zeros(f.shape[:-2], dtype=torch.int64, device=f.device)
    for q in range(f.shape[-2]):
        w = w | (f[..., q, 0] << (5 * q)) | (f[..., q, 1] << (5 * q + 16))
    return w


def _sc5_share(pr, nw):
    L = pr.shape[-2]
    pad = torch.zeros(*pr.shape[:-2], 3 * nw - L, 2, dtype=pr.dtype, device=pr.device)
    return _sc5_pairs(torch.cat([pr, pad], dim=-2).view(*pr.shape[:-2], nw, 3, 2))


def _sc5_bytes(w):
    return w.to(torch.int32).contiguous().view(torch.uint8)


def _sc5_wgs_copy(codes, sf, rows):
    s = sf.view(torch.uint8).index_select(0, rows).to(torch.int64)
    nub = rows.numel() // 256
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)
    base = s.amin(dim=(4, 6, 7))
    f = s - base[:, :, :, :, None, :, None, None]
    if int(f.max()) > 31:
        return None
    f = f.permute(0, 5, 1, 2, 4, 7, 6, 3).reshape(nub, 16, 4, 128, 4, 2)
    W = _sc5_pairs(f[..., 0:3, :])
    X = _sc5_share(f[..., 3, :], 44)
    piece = torch.cat((_wgs_codes(codes, rows), _sc5_bytes(W), _sc5_bytes(X)), dim=3)
    hdr = base.permute(0, 4, 1, 2, 3).reshape(nub, 16, 32).to(torch.uint8)
    pad = torch.zeros(nub, 16, SC5_STRIDE - SC5_BYTES, dtype=torch.uint8, device=hdr.device)
    return torch.cat((piece.reshape(nub, 16, 4 * 8880), hdr, pad), dim=2).contiguous().view(-1)

_POS = _stored_pos()
WGS_KPERM = True


_POOLS: dict = {}
WEIGHT_POOL = True
_SCRATCH: dict = {}
_LUT: dict = {}
_DUMMY: dict = {}


def enabled() -> bool:
    return os.environ.get("SGLANG_OKC_PERSISTENT_MOE", "1") != "0"


def supports(*, hidden_size: int, intermediate_size: int, num_local_experts: int, top_k: int) -> bool:
    if not (enabled() and torch.cuda.is_available()):
        return False
    return (torch.cuda.get_device_capability() == (9, 0) and hidden_size == HIDDEN
            and intermediate_size == HIDDEN and num_local_experts == LOCAL_EXPERTS and top_k == TOP_K)


_EXTS = {}


def _table_index(M):
    if M is None:
        return 0
    for i, (hi, _a, _b) in enumerate(WGS_TABLES):
        if M <= hi:
            return i
    return LARGE_WGS_INDEX - 1


def _build_ext(index, sc5, large=False):
    key = (index, sc5, large)
    if key not in _EXTS:
        from torch.utils.cpp_extension import load_inline

        _hi, ta, tb = WGS_TABLES[index]
        defs = [*DEFINES, f"-DOKC_WGSAH={ta}", f"-DOKC_WGSBH={tb}"]
        if sc5:
            defs.append("-DOKC_SC5=1")
        if large:
            defs.extend((f"-DOKC_MMAX={CHUNK_TOKENS}", "-DOKC_WGSNS=2", "-DOKC_WGSNX=2"))
        name = f"okc_persistent_moe_wgh_v1_{index}_{'sc5' if sc5 else 'sc8'}"
        if large:
            name += "_large1536"
        _EXTS[key] = load_inline(
            name=name + "_sm90a",
            cpp_sources=CPP_SRC,
            cuda_sources=CUDA_SRC,
            functions=["okc_run", "okc_set_pdl"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo",
                               "-DOKC_NS=3", "-DOKC_NSF=3", *defs],
            verbose=False,
        )
        _EXTS[key].okc_set_pdl(0)
    return _EXTS[key]


def _ext(M=None, sc5=True):
    large = LARGE_CHUNK and M is not None and M > DECODE_CHUNK_TOKENS
    if M is None:
        for i in range(LARGE_WGS_INDEX):
            _build_ext(i, sc5)
        if LARGE_CHUNK:
            _build_ext(LARGE_WGS_INDEX, sc5, large=True)
    return _build_ext(LARGE_WGS_INDEX if large else _table_index(M), sc5, large=large)


def _scratch(dev):
    key = (dev.type, dev.index)
    if key not in _SCRATCH:
        _SCRATCH[key] = [torch.zeros(8 + 2048 + EMAX, dtype=torch.int32, device=dev),
                         torch.zeros(EMAX + EMAX * HIDDEN + WGS_FIXF, dtype=torch.float32, device=dev),
                         torch.zeros((EMAX + 2 * WGS_XROWS) * HIDDEN, dtype=torch.bfloat16, device=dev)]
    return _SCRATCH[key]


def _lut(dev):
    key = (dev.type, dev.index)
    if key not in _LUT:
        lut = (torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float()
               * 2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
        _LUT[key] = (lut | (lut << 16)).to(torch.int32).contiguous()
    return _LUT[key]


def _dummy(dev):
    key = (dev.type, dev.index)
    if key not in _DUMMY:
        _DUMMY[key] = torch.zeros(16, dtype=torch.uint8, device=dev)
    return _DUMMY[key]


@torch.no_grad()
def pack_layer(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs) -> dict:
    E, I2, Hh = w13.shape
    assert E == LOCAL_EXPERTS and I2 == 2 * HIDDEN and Hh * 2 == HIDDEN, (tuple(w13.shape),)
    assert tuple(w2.shape) == (E, HIDDEN, HIDDEN // 2), (tuple(w2.shape),)
    for sf in (w13_sf, w2_sf):
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            raise ValueError("okc_persistent_moe: a block scale is not a positive normal e4m3 byte; "
                             "set SGLANG_OKC_PERSISTENT_MOE=0")
    dev = w13.device
    rb = torch.arange(HIDDEN // 8, device=dev)
    g = torch.arange(8, device=dev)
    rowsA = torch.stack((8 * rb[:, None] + g[None, :], HIDDEN + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
    rowsB = torch.arange(HIDDEN, device=dev)
    w13 = w13.view(torch.uint8)
    w2 = w2.view(torch.uint8)
    packed_a = [_sc5_wgs_copy(w13[e], w13_sf[e], rowsA) for e in range(E)]
    packed_b = [_sc5_wgs_copy(w2[e], w2_sf[e], rowsB) for e in range(E)]
    sc5 = all(p is not None for p in packed_a + packed_b)
    if not sc5:
        packed_a = [_wgs_copy(w13[e], w13_sf[e], rowsA) for e in range(E)]
        packed_b = [_wgs_copy(w2[e], w2_sf[e], rowsB) for e in range(E)]
    key = (dev.type, dev.index)
    if WEIGHT_POOL and key not in _POOLS:
        _POOLS[key] = torch.cuda.MemPool()
    ctx = torch.cuda.use_mem_pool(_POOLS[key]) if WEIGHT_POOL else contextlib.nullcontext()
    with ctx:
        wA = torch.stack(packed_a).contiguous()
        wB = torch.stack(packed_b).contiguous()
    gsA = w13_gs.reshape(E).to(torch.bfloat16).float().contiguous()
    gsB = w2_gs.reshape(E).to(torch.bfloat16).float().contiguous()
    _ext(sc5=sc5)
    return {"wA": wA.view(-1), "wB": wB.view(-1), "gsA": gsA, "gsB": gsB, "sc5": sc5,
            "grid": torch.cuda.get_device_properties(dev).multi_processor_count}


@torch.no_grad()
def norm_weight_offset(effective_weight: torch.Tensor) -> torch.Tensor:
    eff = effective_weight.to(torch.bfloat16).float()
    w = (eff - 1.0).to(torch.bfloat16).contiguous()
    if not torch.cuda.is_current_stream_capturing():
        if not torch.equal(w.float() + 1.0, eff):
            raise ValueError("okc_persistent_moe: the post-expert norm weight is not exactly 1 + bf16; "
                             "set SGLANG_OKC_PERSISTENT_MOE=0")
    return w


def moe(hidden_states: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor, packed: dict,
        norm_w: torch.Tensor, local_expert_offset: int) -> torch.Tensor:
    x = hidden_states.contiguous()
    M = x.shape[0]
    out = torch.empty((M, HIDDEN), dtype=torch.bfloat16, device=x.device)
    if M == 0:
        return out
    ids = topk_ids.to(torch.int32).contiguous()
    if ids.data_ptr() & 15:
        ids = ids.clone()
    tw = topk_weights.to(torch.float32).contiguous()
    dev = x.device
    dummy = _dummy(dev)
    w = [dummy, dummy, packed["gsA"], dummy, dummy, packed["gsB"], _lut(dev), norm_w,
         dummy, dummy, dummy, dummy, packed["wA"], packed["wB"]]
    scratch = _scratch(dev)
    ext = _ext(M, packed["sc5"])
    grid = packed["grid"] | (WGH_MODE << 16)
    chunk = CHUNK_TOKENS if LARGE_CHUNK and M > DECODE_CHUNK_TOKENS else DECODE_CHUNK_TOKENS
    for m0 in range(0, M, chunk):
        m1 = min(M, m0 + chunk)
        ext.okc_run(w, scratch, x[m0:m1], ids[m0:m1], tw[m0:m1], out[m0:m1],
                    int(local_expert_offset), LOCAL_EXPERTS, grid)
    return out
