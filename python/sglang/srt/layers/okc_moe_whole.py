"""OKC MoE whole-expert kernel (SGLANG_OPT_MUSE_MOE_WHOLE_ROWS="lo,hi"): later-turn calls of lo..hi rows, one job per expert (<= 128 routes), its stage image streamed and dequantized once a call; the decode kernel's arithmetic."""

from __future__ import annotations

import logging
import types

import torch

from sglang.srt.environ import envs
from sglang.srt.layers import okc_moe_src as src

HD = 4096
MAX_ROWS = 2048
logger = logging.getLogger(__name__)
_T = r"""
constexpr int MID_OVL = @O@, MID_JT = 128, MID_NT = MID_JT / 8, MID_NB = 1, MID_WS = 2 + (MID_OVL >> 2), MID_XS = 3 + (MID_OVL & 1), MID_WSP = 2, MID_XSL = MID_JT * 256;
constexpr int MID_CWG = 2, MID_UP = 4, MID_CW = MID_CWG * 4, MID_THREADS = (MID_CWG + 1) * 128;
constexpr int MID_GS = 2, MID_WD = 1, MID_AFB = 2, MID_XP = 1, MID_QM = 0, MID_ORD = 1, MID_EREL = 1;
constexpr int MID_ST = MID_UP * WGS_PIECE, MID_UPG = 4 / MID_UP, MID_U1 = 32 * MID_UPG, MID_U2 = 16 * MID_UPG, MID_G1N = MID_U1 * MID_CWG;
constexpr int MID_FT = MID_CWG == 3 ? 256 : 128 * MID_CWG, MID_FH = 512 / MID_FT;
static_assert(MID_UP * 2 % MID_WSP == 0 || MID_UP % MID_WSP == 0, "weight chunks");
constexpr int MID_NJ = 32 + OKC_MIDROWS * 8 / MID_JT, MID_C1 = 64;
struct MidP {
const unsigned char *wA, *wB; const float *gsA, *gsB; const __nv_bfloat16 *normw, *x; const int* ids; const float* topk_w;
__nv_bfloat16 *out, *xa, *xb; float* ybuf; int *ctl, *pos; long long M, lo, zero;
};
struct MidS {
uint64_t wf[MID_WS * MID_WSP], we[MID_WS], xf[MID_XS], xe[MID_XS], qf[2], qe[2];
int qi[2], nj, cnt[32], ej[32], je[MID_NJ], jc[MID_NJ], jx[MID_NJ], jo[MID_NJ];
};
template <int NTT> struct MIDMMA;
@MMA@
__device__ __forceinline__ void mid_sync(int* b) {
__syncthreads();
if (threadIdx.x == 0) {
const int g = ld_acquire(b + 1);
__threadfence();
if (atomicAdd(b, 1) == (int)gridDim.x - 1) { b[0] = 0; asm volatile("st.release.gpu.global.b32 [%0], %1;\n" ::"l"(b + 1), "r"(g + 1u) : "memory"); }
else for (int n = 0; ld_acquire(b + 1) == g; ++n) { if (n >= OKC_SPIN_CAP) __trap(); __nanosleep(64); }
}
__syncthreads();
}
__device__ __forceinline__ void mid_load(unsigned char* dst, const unsigned char* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%3], %2;\ncp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
" [%0], [%1], %2, [%3], %4;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
__device__ __forceinline__ bool mid_unit(const MidS& S, int it, int& pb, int& j, int& u) {
const int n1 = S.nj * MID_U1;
if ((unsigned)it >= S.nj * (unsigned)(MID_U1 + MID_U2)) return false;
pb = it >= n1;
j = S.jo[pb ? (it - n1) / MID_U2 : it / MID_U1];
u = pb ? (it - n1) % MID_U2 : it % MID_U1;
return true;
}
__device__ __forceinline__ void mid_xstage(const MidP& p, MidS& S, unsigned char* ring, int pb, int j, int st, uint32_t& xn) {
if (pb && !st) {
for (int n = 0; ld_acquire(p.ctl + MID_C1 + j) < MID_G1N; ++n) { if (n >= OKC_SPIN_CAP) __trap(); __nanosleep(64); }
asm volatile("fence.proxy.async.global;\n" ::: "memory");
}
const uint32_t xb = ((S.jc[j] + 7) >> 3) * 2048, wh = MID_OVL & 2 && S.jc[j] <= 64;
const unsigned char* xs = reinterpret_cast<const unsigned char*>((pb ? p.xb : p.xa) + (size_t)S.jx[j] * HD);
for (uint32_t h = 0; h < 2 - wh; ++h, ++xn) {
if (xn >= MID_XS) mbar_wait(S.xe + xn % MID_XS, (xn / MID_XS - 1) & 1u);
mid_load(ring + MID_WS * MID_ST + xn % MID_XS * MID_XSL, xs + (size_t)(st * 2 + h) * xb, xb << wh, S.xf + xn % MID_XS, 0x14F0000000000000ull);
}
}
__device__ __forceinline__ void mid_wprod(const MidP& p, MidS& S, unsigned char* ring) {
uint32_t wn = 0, xn = 0;
asm volatile("fence.proxy.async.global;\n" ::: "memory");
#pragma unroll 1
for (int qn = 0;; ++qn) {
int it = MID_QM ? (int)(blockIdx.x + qn * gridDim.x) : atomicAdd(p.ctl + 32, 1), pb, j, u;
if (qn > 1) mbar_wait(S.qe + (qn & 1), (qn / 2 - 1) & 1);
S.qi[qn & 1] = it = mid_unit(S, it, pb, j, u) ? it : -1;
mbar_arrive1(S.qf + (qn & 1));
if (it < 0) return;
const unsigned char* ws = (pb ? p.wB : p.wA) + (size_t)((S.je[j] * (pb ? 16 : 32) + u / MID_UPG) * 16) * WGS_STG + (u % MID_UPG) * MID_ST;
#pragma unroll 1
for (int st = 0; st < 16; ++st, ++wn) {
if (wn >= MID_WS) mbar_wait(S.we + wn % MID_WS, (wn / MID_WS - 1) & 1u);
for (int c = 0; c < MID_WSP; ++c)
mid_load(ring + wn % MID_WS * MID_ST + c * (MID_ST / MID_WSP), ws + (size_t)st * WGS_STG + c * (MID_ST / MID_WSP), MID_ST / MID_WSP, S.wf + wn % MID_WS * MID_WSP + c, 0x12F0000000000000ull);
if (!MID_XP) mid_xstage(p, S, ring, pb, j, st, xn);
}
}
}
__device__ __forceinline__ void mid_xprod(const MidP& p, MidS& S, unsigned char* ring) {
uint32_t xn = 0;
asm volatile("fence.proxy.async.global;\n" ::: "memory");
#pragma unroll 1
for (int qn = 0;; ++qn) {
mbar_wait(S.qf + (qn & 1), (qn / 2) & 1);
const int it = S.qi[qn & 1];
mbar_arrive1(S.qe + (qn & 1));
int pb, j, u;
if (!mid_unit(S, it, pb, j, u)) return;
#pragma unroll 1
for (int st = 0; st < 16; ++st) mid_xstage(p, S, ring, pb, j, st, xn);
}
}
template <int NTT>
__device__ __forceinline__ void mid_item2(const MidP& p, MidS& S, unsigned char* ring, int pb, int j, int u, uint32_t& wn, uint32_t& xn, int pbase) {
const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, g = lane >> 2, t = lane & 3;
constexpr int GS = MID_GS, PP = 2;
const uint32_t k16c = (OKC_SC6W ? 4u : 16u) + p.zero, xr0 = smem_u32(ring + MID_WS * MID_ST), xh = MID_OVL & 2 && S.jc[j] <= 64 ? (S.jc[j] + 7) / 8 * 128 : 0;
float d[PP][MID_NT][4];
uint32_t af0[MID_AFB][GS][4];uint32_t af1[MID_AFB][GS][4];
uint64_t xd = 0;
int prev = -1;
auto stage = [&](auto first) {
constexpr bool FIRST = decltype(first)::value;
const int ws = wn % MID_WS;
for (int c = pbase * MID_WSP / MID_UP; c <= (pbase + PP - 1) * MID_WSP / MID_UP; ++c) mbar_wait(S.wf + ws * MID_WSP + c, (wn / MID_WS) & 1u);
const unsigned char* pc0 = ring + ws * MID_ST + (pbase + 0) * WGS_PIECE;const unsigned char* pc1 = ring + ws * MID_ST + (pbase + 1) * WGS_PIECE;
@SC@
uint4 cwn0 = *reinterpret_cast<const uint4*>(pc0 + (wp * 32 + lane) * 16);uint4 cwn1 = *reinterpret_cast<const uint4*>(pc1 + (wp * 32 + lane) * 16);
#pragma unroll
for (int lg = 0; lg < 4; ++lg) {
if (!(lg & 1) && !(lg == 2 && xh)) { mbar_wait(S.xf + xn % MID_XS, (xn / MID_XS) & 1u); xd = wg_desc(xr0 + xn % MID_XS * MID_XSL, 128, 2048); }
else if (lg == 2) xd += xh;
const uint4 cwg0 = cwn0;const uint4 cwg1 = cwn1;
#if !OKC_SC6W
const uint2 scg0 = scs0;const uint2 scg1 = scs1;
#endif
if (lg < 3) {
const int co = (((lg + 1) * 4 + wp) * 32 + lane) * 16;
cwn0 = *reinterpret_cast<const uint4*>(pc0 + co);cwn1 = *reinterpret_cast<const uint4*>(pc1 + co);
}
if (MID_EREL && lg == 2) { __syncwarp(); if (lane == 0) mbar_arrive1(S.we + ws); }
#pragma unroll
for (int h = 0; h < 4 / GS; ++h) {
const int ci = lg * (4 / GS) + h;
@DQ@
if (!MID_EREL && lg == 3 && h == 4 / GS - 1 && lane == 0) mbar_arrive1(S.we + ws);
wg_fence();
#pragma unroll
for (int jj = 0; jj < GS; ++jj) {
const uint64_t b = xd + (uint64_t)(((lg & 1) * 4 + h * GS + jj) * 16);
if (FIRST && ci == 0 && jj == 0) { MIDMMA<NTT>::mma0(d[0], af0[0][0][0], af0[0][0][1], af0[0][0][2], af0[0][0][3], b);MIDMMA<NTT>::mma0(d[1], af1[0][0][0], af1[0][0][1], af1[0][0][2], af1[0][0][3], b); }
else { MIDMMA<NTT>::mma(d[0], af0[ci % MID_AFB][jj][0], af0[ci % MID_AFB][jj][1], af0[ci % MID_AFB][jj][2], af0[ci % MID_AFB][jj][3], b);MIDMMA<NTT>::mma(d[1], af1[ci % MID_AFB][jj][0], af1[ci % MID_AFB][jj][1], af1[ci % MID_AFB][jj][2], af1[ci % MID_AFB][jj][3], b); }
}
wg_commit();
wg_wait<MID_WD>();
if (h == (MID_WD ? MID_WD - 1 : 0) && prev >= 0) { if (lane == 0) mbar_arrive1(S.xe + prev); prev = -1; }
}
if (lg == 3 || (lg == 1 && !xh)) { prev = xn % MID_XS; ++xn; }
}
++wn;
};
stage(std::true_type{});
#pragma unroll 1
for (int st = 1; st < 16; ++st) stage(std::false_type{});
wg_wait<0>();
if (lane == 0) mbar_arrive1(S.xe + prev);
const int e = S.je[j], cnt = S.jc[j], n8 = (cnt + 7) >> 3, u256 = u / MID_UPG, half = u % MID_UPG;
const float gsc = (pb ? p.gsB[e] : p.gsA[e]) * TWO62;
#pragma unroll
for (int qq = 0; qq < PP; ++qq) {
const int r16 = u256 * 16 + (half * MID_UP + pbase + qq) * 4 + wp, col = r16 * 8 + g, kc = (col & 255) >> 3, n0 = r16 * 16 + g;
const float w0 = pb ? (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc : 0.f, w1 = pb ? (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc : 0.f;
__nv_bfloat16* o = pb ? p.xa + (size_t)S.jx[j] * HD + n0 : p.xb + (size_t)S.jx[j] * HD + (((col >> 8) * 2 + (kc >> 4)) * n8 * 16 + (kc & 15)) * 64 + (col & 7);
#pragma unroll
for (int nt = 0; nt < NTT; ++nt)
#pragma unroll
for (int h = 0; h < 2; ++h) {
const int tk = nt * 8 + 2 * t + h;
if (tk >= cnt) continue;
if (pb) {
st_keep_bf16(o + (size_t)tk * HD, __float2bfloat16(d[qq][nt][h] * w0));
st_keep_bf16(o + (size_t)tk * HD + 8, __float2bfloat16(d[qq][nt][2 + h] * w1));
} else {
const float gt = d[qq][nt][h] * gsc, up = d[qq][nt][2 + h] * gsc;
st_keep_bf16(o + nt * 1024 + (tk & 7) * 8, __float2bfloat16(SILU_DIV(gt, 1.f + __expf(-gt)) * up));
}
}
}
if (pb) return;
asm volatile("bar.sync %0, 128;\n" ::"r"(2 + wg) : "memory");
if ((tid & 127) == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.ctl + MID_C1 + j), "r"(1) : "memory");
}
__global__ void __launch_bounds__(MID_THREADS, 1) moe_vs(const MidP p) {
MidS& S = *reinterpret_cast<MidS*>(smem_raw);
unsigned char* ring = smem_raw + (sizeof(MidS) + 127) / 128 * 128;
const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
if (tid < 32) S.cnt[tid] = 0;
if (tid == 0) {
for (int k = 0; k < MID_WS * MID_WSP; ++k) mbar_init(S.wf + k, 1);
for (int k = 0; k < MID_WS; ++k) mbar_init(S.we + k, MID_CW);
for (int k = 0; k < MID_XS; ++k) { mbar_init(S.xf + k, 1); mbar_init(S.xe + k, MID_CW); }
for (int k = 0; k < 2; ++k) { mbar_init(S.qf + k, 1); mbar_init(S.qe + k, MID_CW + MID_XP); }
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__syncthreads();
for (int i = tid; i < p.M * 8; i += MID_THREADS) { const int e = __ldg(p.ids + i) - p.lo; if (e >= 0 && e < 32) atomicAdd(S.cnt + e, 1); }
__syncthreads();
if (tid == 0) {
int n = 0, X = 0;
for (int e = 0; e < 32; ++e) {
S.ej[e] = n;
for (int c = S.cnt[e]; c > 0; c -= MID_JT, ++n) { S.je[n] = e; S.jc[n] = min(c, MID_JT); S.jx[n] = X; X += (S.jc[n] + 7) & ~7; }
}
S.nj = n;
}
__syncthreads();
if (warp == 0)
for (int i = lane; i < S.nj; i += 32) {
int r = 0;
for (int k = 0; k < S.nj; ++k) r += S.jc[k] > S.jc[i] || (S.jc[k] == S.jc[i] && k < i);
S.jo[MID_ORD == 3 ? i : MID_ORD == 2 ? S.nj - 1 - r : MID_ORD == 1 ? (r < (S.nj + 1) / 2 ? 2 * r : 2 * (S.nj - 1 - r) + 1) : r] = i;
}
for (int tk = blockIdx.x * (MID_THREADS / 32) + warp; tk < p.M; tk += gridDim.x * (MID_THREADS / 32))
#pragma unroll 1
for (int sl = 0; sl < 8; ++sl) {
const int i = tk * 8 + sl, e = __ldg(p.ids + i) - p.lo;
int row = -1;
if (e >= 0 && e < 32) {
int q = 0;
if (lane == 0) q = atomicAdd(p.ctl + e, 1);
q = __shfl_sync(0xffffffffu, q, 0);
const int j = S.ej[e] + q / MID_JT, r = q % MID_JT, n8 = (S.jc[j] + 7) >> 3;
row = S.jx[j] + r;
const unsigned* xs = reinterpret_cast<const unsigned*>(p.x + (size_t)tk * HD) + 8 * ((lane >> 1) & 3) + 2 * (lane >> 3) + (lane & 1);
uint4* xd = reinterpret_cast<uint4*>(p.xa + (size_t)S.jx[j] * HD) + ((lane >> 4) * n8 + (r >> 3)) * 128 + (lane & 15) * 8 + (r & 7);
#pragma unroll 4
for (int st = 0; st < 16; ++st, xs += 128) xd[st * n8 * 256] = make_uint4(__ldg(xs), __ldg(xs + 32), __ldg(xs + 64), __ldg(xs + 96));
}
if (lane == 0) p.pos[i] = row;
}
mid_sync(p.ctl + 33);
if (blockIdx.x == 0 && tid < 32) p.ctl[tid] = 0;
if (warp >= MID_CW) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
if (tid == MID_CW * 32) mid_wprod(p, S, ring);
else if (MID_XP && tid == MID_CW * 32 + 32) mid_xprod(p, S, ring);
__syncwarp();
mid_sync(p.ctl + 33);
return;
}
const int wg = warp >> 2;
asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
uint32_t wn = 0, xn = 0;
int pb, j, u;
#pragma unroll 1
for (int qn = 0;; ++qn) {
mbar_wait(S.qf + (qn & 1), qn / 2 & 1);
const int it = S.qi[qn & 1];
__syncwarp();
if (lane == 0) mbar_arrive1(S.qe + (qn & 1));
if (!mid_unit(S, it, pb, j, u)) break;
switch (((S.jc[j] + 7) / 8 + MID_NB - 1) / MID_NB * MID_NB) {
#define MC(n) case n: mid_item2<n>(p, S, ring, pb, j, u, wn, xn, wg * 2); break;
MC(1) MC(2) MC(3) MC(4) MC(5) MC(6) MC(7) MC(8) MC(9) MC(10) MC(11) MC(12) MC(13) MC(14) MC(15) MC(16)
#undef MC
}
}
mid_sync(p.ctl + 33);
if (blockIdx.x == 0) for (int i = tid; i <= S.nj; i += MID_CW * 32) p.ctl[i ? MID_C1 + i - 1 : 32] = 0;
if (tid >= MID_FT) return;
float* red = reinterpret_cast<float*>(ring);
for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
int qv[8];
float wv[8];
uint4 yk[MID_FH][8];
#pragma unroll
for (int sl = 0; sl < 8; ++sl) { qv[sl] = __ldcg(p.pos + tk * 8 + sl); wv[sl] = qv[sl] >= 0 ? __ldg(p.topk_w + tk * 8 + sl) : 0.f; }
#pragma unroll
for (int vh = 0; vh < MID_FH; ++vh) {
const int vt = threadIdx.x + MID_FT * vh, vw = vt >> 5;
@F1@
}
asm volatile("bar.sync 1, 256;\n" ::: "memory");
@F2@
asm volatile("bar.sync 1, 256;\n" ::: "memory");
#pragma unroll
for (int vh = 0; vh < MID_FH; ++vh) {
const int vt = threadIdx.x + MID_FT * vh;
@F3@
}
asm volatile("bar.sync 1, 256;\n" ::: "memory");
}
}
}
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
void okc_vs_run(std::vector<int64_t> a, int64_t grid) {
okc::MidP p;
TORCH_CHECK(a.size() * 8 == sizeof(p), "okc_vs args");
memcpy(&p, a.data(), sizeof(p));
const int sm = (int)((sizeof(okc::MidS) + 127) / 128 * 128 + okc::MID_WS * okc::MID_ST + okc::MID_XS * okc::MID_XSL);
static bool attr = false;
if (!attr) attr = cudaFuncSetAttribute(okc::moe_vs, cudaFuncAttributeMaxDynamicSharedMemorySize, sm) == cudaSuccess;
TORCH_CHECK(attr, "okc_vs shared memory");
okc::moe_vs<<<(int)grid, okc::MID_THREADS, sm, at::cuda::getCurrentCUDAStream()>>>(p);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""
_CPP = "#include <torch/extension.h>\nvoid okc_vs_run(std::vector<int64_t> a, int64_t grid);\n"


def rows() -> tuple:
    r = tuple(int(v) for v in envs.SGLANG_OPT_MUSE_MOE_WHOLE_ROWS.get())
    return (r[0], min(r[1], MAX_ROWS)) if len(r) == 2 and 0 < r[0] <= r[1] else ()


def _cut(t, a, b):
    return t[t.index(a): t.index(b, t.index(a)) + len(b)]


def _piece(t, q):
    return (t.replace("pc + ", f"pc{q} + ").replace("sgs", f"sgs{q}").replace("scs", f"scs{q}").replace("cwg", f"cwg{q}")
            .replace("scg", f"scg{q}").replace("af[", f"af{q}[").replace("ci & 1", "ci % MID_AFB"))


def source() -> str:
    s = src.MOE_CUDA_SRC
    sc = _cut(s, "#if OKC_SC6W\nuint32_t sgs[4];", "#endif\n")
    dq = _cut(s, "#pragma unroll\nfor (int jj = 0; jj < GS; ++jj) {\nconst int js", "bmul2h(r3, sgp);\n}\n")
    fin = _cut(next(n for _, n in src.MOE_BUILD_HUNKS["main"] if "uint4 yk[8];" in n), "uint4 yk[8];", "= o;\n").replace("yk[sl]", "yk[vh][sl]")
    f1, f2, f3 = fin.replace("uint4 yk[8];\n", "").split("CTA_SYNC();\n")
    t = _T.replace("@O@", str(envs.SGLANG_OPT_MUSE_MOE_WHOLE_OVL.get()))
    for k, v in (("@MMA@\n", "".join(src._wgsmma(n) for n in range(1, 17)).replace("WGSMMA", "MIDMMA").replace("WGS_NT", "MID_NT")),
                 ("@SC@\n", _piece(sc, 0) + _piece(sc, 1)), ("@DQ@\n", _piece(dq, 0) + _piece(dq, 1)),
                 ("@F1@\n", f1.replace("+ tid);", "+ vt);").replace("red[warp * 8", "red[vw * 8")), ("@F2@\n", f2), ("@F3@\n", f3.replace("tid * 8", "vt * 8"))):
        t = t.replace(k, v)
    return s[: s.index("__device__ __forceinline__ int wgs_split")] + t


def compile(sc6: bool, hi: int):
    from sglang.srt.layers import okc_moe

    flags = okc_moe._FLAGS + list(okc_moe._defines("main_base", sc6)) + [f"-DOKC_MIDROWS={hi}"]
    return okc_moe._load_locked("okc_moe_whole", _CPP, source(), ["okc_vs_run"], flags)


def _launch(wh, x, ids, w, out, lo, nsm):
    mod, wp, sp = wh[2:]
    mod.okc_vs_run(wp + [x.data_ptr(), ids.data_ptr(), w.data_ptr(), out.data_ptr()] + sp + [x.shape[0], lo, 0], nsm)
    return out


def make(st: dict, mod, ref, sc6: bool):
    from sglang.srt.layers import okc_moe

    lo, hi = rows()
    dev, nj = st["w"][12].device, 32 + hi * 8 // 128
    n = hi * 8 + 7 * nj
    try:
        key = (str(dev), "whole", hi)
        if key not in okc_moe._scratch:
            okc_moe._scratch[key] = [torch.zeros(64 + nj + hi * 8, dtype=torch.int32, device=dev), torch.empty(2 * n * HD, dtype=torch.bfloat16, device=dev)]
        c, xa = (t.data_ptr() for t in okc_moe._scratch[key])
        wh = (lo, hi, mod, [st["w"][i].data_ptr() for i in (12, 13, 2, 5, 7)], [xa, xa + n * HD * 2, xa, c, c + 4 * (64 + nj)])
        run = lambda w, sc, x, ids, tw, o, lo_, nloc, nsm: _launch(wh, x, ids, tw, o, lo_, nsm)
        err = okc_moe._twin_err(st, types.SimpleNamespace(okc_run=run), ref, tuple(sorted({min(max(768, lo), hi), hi})), [0])
        if err <= src.MOE_TWIN_TOL:
            return wh
        logger.warning("OKC MoE: whole-expert kernel differs from the decode kernel by %.3g on this layer; off", err)
    except Exception:
        logger.exception("OKC MoE: whole-expert kernel unusable on this layer")
    return None


def run(x, ids, w, st: dict, out=None):
    if out is None:
        out = torch.empty((x.shape[0], HD), dtype=torch.bfloat16, device=x.device)
    elif out.shape != (x.shape[0], HD) or out.dtype != torch.bfloat16 or not out.is_contiguous():
        raise ValueError(f"out must be contiguous bf16 {(x.shape[0], HD)}, got {out.dtype} {tuple(out.shape)}")
    return _launch(st["whole"], x, ids, w, out, st["lo"], st["nsm"])
