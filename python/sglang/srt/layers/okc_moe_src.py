# OKC MoE kernel source (the one-copy WGS builds). Origin: the MoE kernel of alygg77/okc-muse-spark-kernels
# kernels/muse_decode_layer.py (commit 6cae49a), with our changes. Apache License 2.0, attribution retained.
# ruff: noqa
import torch

def _wgsmma(n):
    head = "static __device__ __forceinline__ void {}(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {{\n"
    regs = ", ".join(f"%{i}" for i in range(4 * n)) + "}, {" + ", ".join(f"%{i}" for i in range(4 * n, 4 * n + 4))
    out = f"template <> struct WGSMMA<{n}> {{\n"
    for name, scale, io in (("mma0", 0, "="), ("mma", 1, "+")):
        toks = [f'"{io}f"(d[{i // 4}][{i % 4}])' for i in range(4 * n)] + ['"r"(a0)', '"r"(a1)', '"r"(a2)', '"r"(a3)', '"l"(desc)']
        line, lines = ": " + toks[0], []
        for i, t in enumerate(toks[1:], 1):
            sep = " : " if i == 4 * n else ", "
            if n >= 6 and sep == ", " and len(line) + len(sep) + len(t) + 1 > 200:
                lines.append(line + ",")
                line = "  " + t
            else:
                line += sep + t
        lines.append(line + ");")
        out += head.format(name) + f'asm volatile("wgmma.mma_async.sync.aligned.m64n{8 * n}k16.f32.bf16.bf16 {{{regs}}}, %{4 * n + 4}, {scale}, 1, 1, 0;\\n"\n'
        out += "\n".join(lines) + "\n}\n"
    return out + "};\n"


_WGSMMA = "template <int NTT> struct WGSMMA;\n" + "".join(_wgsmma(n) for n in range(1, 9))


MOE_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
#define OKC_WGSFINSS 1
#define OKC_MFIN 1
#define OKC_MFP 15
#define OKC_MFS 0
#ifndef OKC_SPIN_CAP  // a producer flag never seen after this many polls: trap rather than read unready data
#define OKC_SPIN_CAP 4000000
#endif
#define OKC_MFQ 47
#ifndef OKC_B4FIN
#define OKC_B4FIN 0
#endif
#define OKC_FT_T 64
#define OKC_BIGM 64
#define OKC_WS 0
#define SILU_DIV(a, b) __fdividef((a), (b))
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)

namespace okc {
#define L2H_SUFFIX ".L2::cache_hint"
#define L2H_OPERAND ", %4"
#define L2H_ARG , "l"(0x12F0000000000000ull)
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
}
constexpr int HD = 4096, ID = 4096;
constexpr int NW = OKC_NW, NT = NW * 32;
constexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? 32 : 0);
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
#define OKC_SKT 8
constexpr int SK_T = OKC_SKT;
constexpr int RED_W = OKC_SKT > 8 ? 8 : 4;
static_assert(!OKC_WS || OKC_SKT == 8, "OKC_WS assumes single-tile skinny jobs");
constexpr int FT_T = OKC_FT_T;
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;
constexpr int RB_A_LOG = 9, RB_B_LOG = 8;
static_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");
static_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");
constexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;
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
int* mfl;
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
float* sspart;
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
int xfirst;
int fcnt[32];
void* xbuf_ptr;
int cnt[64], off[64];
int wc[NW][32];
int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
int njF, njS, unit;
int gen;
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
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
__nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
__nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
return *reinterpret_cast<uint32_t*>(&r);
}
extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ int ld_acquire(const int* p) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
return v;
}
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
constexpr uint32_t M = 0x81C081C0u;
const uint32_t x = __funnelshift_l(q, q, 10);
r0 = (q ^ (q * 256u)) & M;
r1 = (q * 16u) & M;
r2 = x & M;
r3 = (x * 16u) & M;
}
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
#define OKC_SC6S 0
#ifndef OKC_SC6W
#define OKC_SC6W 0
#endif
constexpr int UNIT_CODES = 32768, UNIT_SC = OKC_SC6S ? 3072 : 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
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
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
#define OKC_WGSNX 3
constexpr int WGS_NS = 3;
constexpr int WGS_NX = OKC_WGSNX;
constexpr int WGS_NT = FT_T / 8;
constexpr int WGS_PIECE = OKC_SC6W ? 8960 : 9216;
constexpr int WGS_STG = OKC_SC6W ? 35840 : 36864;
constexpr int WGS_XS = WGS_NT * 4096;
constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;
static_assert(BX_E + WGS_NX <= 24, "WGS barriers");
constexpr int WGS_SLOTS = 160;
constexpr int WGS_FIXW = WGS_NT * 512;
constexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16;
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
}
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;
}
constexpr int MF_CE = 0, MF_EXIT = 64, MF_XR = 128, MF_XRS = 96, MF_DA = 384, MF_INTS = 4096;
static_assert(JMAX <= MF_XRS && MF_DA + 2 * JMAX * 16 <= MF_INTS, "MFIN flag region");
__device__ __forceinline__ int mf_gen(const Smem& S) {
int v;
asm volatile("ld.volatile.shared.s32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(&S.gen)));
return v;
}
__device__ __forceinline__ int* mf_xr(const Params& p, const Smem& S) { return p.xready + ((OKC_MFIN && (OKC_MFQ & 2)) ? mf_gen(S) * MF_XRS : 0); }
__device__ __forceinline__ int* mf_da(const Params& p, const Smem& S) { return p.doneAs + ((OKC_MFIN && (OKC_MFQ & 1)) ? mf_gen(S) * (JMAX * 16) : 0); }
#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207
#define OKC_WGSB 100, 104, 115, 123, 132, 144, 156, 174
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
#define OKC_WGSDFIN 2
#define OKC_WGSFCI 4
#define OKC_WGSGS 2
__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity) {
mbar_wait(bar, parity);
}
""" + _WGSMMA + r"""__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
const int uend = ((g1 - 1) >> 4) << 4;
return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && uend > g0) ? uend : g0;
}
__device__ void wgs_ranges(const Params& p, Smem& S, int dry);
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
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
if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1);
if (n >= 2 && p.M <= 64) { const int pn = n - 2; wgs_wait(S.bars + BW_F + pn % WGS_NS, (uint32_t)(pn / WGS_NS) & 1u); }
if (n == 1) { uint32_t f; do { asm volatile("ld.volatile.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(smem_u32(&S.xfirst)) : "memory"); if (f == 0u) __nanosleep(20); } while (f == 0u); }
uint64_t* bar = S.bars + BW_F + ws;
const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)WGS_STG;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(WGS_STG) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(WGS_STG), "r"(smem_u32(bar)) L2H_ARG : "memory");
if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
}
}
}
constexpr int WGS_XROWS = EMAX + 8 * JMAX;
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
wgs_ranges(p, S, 0);
__syncwarp();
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
if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1);
if (j != curj) {
curj = j;
npad = ((S.jC[j] + 7) >> 3) << 3;
jb = xsrc + (size_t)S.jrow[j] * HD;
if (!pb) { while (ld_acquire(mf_xr(p, S) + j) < npad) __nanosleep(32); }
}
if (pb) { while (ld_acquire(mf_da(p, S) + j * 16 + st) < 8) __nanosleep(32); }
uint64_t* bar = S.bars + BX_F + xs;
const uint32_t bytes = (uint32_t)npad * 512u;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
if (n == 0) asm volatile("st.volatile.shared.u32 [%0], %1;\n" ::"r"(smem_u32(&S.xfirst)), "r"(1u) : "memory");
if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
}
}
}
__device__ void wgs_gather(const Params& p, Smem& S) {
const int tid = threadIdx.x, nj = S.njF + S.njS;
const int R = S.jrow[nj];
const float rG = __fdividef(1.f, (float)gridDim.x);
const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
int j = 0;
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
{
const int G = tid & 31;
const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + (tid >> 5) * 256)
+ (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));
v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));
}
}
}
}
#pragma unroll
for (int k = 0; k < GB; ++k)
if (d[k]) *d[k] = v[k];
}
CTA_SYNC();
if (tid == 0) {
int jj = 0;
for (int q = q0; q < q1;) {
while (S.jrow[jj + 1] <= q) ++jj;
const int e = min(q1, S.jrow[jj + 1]);
asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(mf_xr(p, S) + jj), "r"(e - q) : "memory");
q = e;
}
}
}
struct WgsPend { int kind, u, slot, nst; };
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
if (!PB) {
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
__float2bfloat16(v));
}
}
} else {
const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
const float gsc = p.gsB[e] * TWO62;
const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;
#pragma unroll
for (int h = 0; h < 2; ++h) {
const int tk = tok0 + h;
if (tk < cnt) {
st_keep_bf16(reinterpret_cast<__nv_bfloat16*>(p.ybuf) + ((size_t)(jst + tk) * HD + n0), __float2bfloat16(d4[h] * w0));
st_keep_bf16(reinterpret_cast<__nv_bfloat16*>(p.ybuf) + ((size_t)(jst + tk) * HD + n0 + 8), __float2bfloat16(d4[2 + h] * w1));
}
}
#if OKC_B4FIN
{
float q0 = 0.f, q1 = 0.f;
if (tok0 < cnt) { const float a = d4[0] * w0, b = d4[2] * w1; q0 = a * a + b * b; }
if (tok0 + 1 < cnt) { const float a = d4[1] * w0, b = d4[3] * w1; q1 = a * a + b * b; }
#pragma unroll
for (int o = 4; o < 32; o <<= 1) {
q0 += __shfl_xor_sync(0xffffffffu, q0, o);
q1 += __shfl_xor_sync(0xffffffffu, q1, o);
}
if (g == 0) {
if (tok0 < cnt) p.sspart[(size_t)(jst + tok0) * 256 + r16] = q0;
if (tok0 + 1 < cnt) p.sspart[(size_t)(jst + tok0 + 1) * 256 + r16] = q1;
}
}
#endif
}
}
template <bool PB>
__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {
if (pd.kind == 0) return;
const int tid = threadIdx.x, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
constexpr int UBL = PB ? 4 : 5;
const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
if (pd.kind == 4) {
if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.mfl + MF_CE + ((OKC_MFP & 8) ? pd.slot : (int)(mf_gen(S) * 32 + S.jE[j]))), "r"(1) : "memory");
pd.kind = 0;
return;
}
if (pd.kind == 1) {
if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(mf_da(p, S) + j * 16 + (ub >> 1)), "r"(1) : "memory");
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
float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;   // FP32 partials (the slot was sized for floats)
const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
for (int nt = 0; nt < ntt; ++nt) {   // one float4 live (= the bf16 version's two uint2): this runs inside a stage
const float4 v = __ldcg(reinterpret_cast<const float4*>(fb + nt * 512));
*reinterpret_cast<float4*>(fb + nt * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
const float d4[4] = {v.x, v.y, v.z, v.w};
wgs_epi_tile<PB>(p, S, j, r16, nt, d4);
}
if (wt == 0) *fc = 0;
if (PB) {
asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.mfl + MF_CE + mf_gen(S) * 32 + S.jE[j]), "r"(1) : "memory");
}
if (!PB) {
asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(mf_da(p, S) + j * 16 + (ub >> 1)), "r"(1) : "memory");
}
}
template <bool PB, int NTT>
__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
int& seq, WgsPend& pd) {
const int tid = threadIdx.x, lane = tid & 31;
const int warp = WARP_IDX(tid);
const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
constexpr int UBL = PB ? 4 : 5;
const uint32_t k16c = (OKC_SC6W ? 4u : 16u) + p.zero;
const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
float d[WGS_NT][4];
constexpr int GS = OKC_WGSGS;
uint32_t af[2][GS][4];
int prev = -1;
const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
const unsigned char* pc0 = ring + wg * WGS_PIECE;
auto stage = [&](auto first) {
constexpr bool FIRST = decltype(first)::value;
const int ws = seq % WGS_NS, xs = seq % WGS_NX;
wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u);
const unsigned char* pc = pc0 + ws * UNIT_BYTES;
wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u);
const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
#if OKC_SC6W
uint32_t sgs[4];
{
const int tt = wp * 32 + lane;
const uint32_t W = *reinterpret_cast<const uint32_t*>(pc + 8192 + tt * 4);
const uint32_t H = static_cast<uint32_t>(*reinterpret_cast<const unsigned short*>(pc + 8192 + 512 + tt * 2));
const uint32_t X = W & 0xFCFCFCFCu, Hm = H & 0xFCFCu;
const uint32_t p6 = (W & 0x00030303u) * 0x04104000u;
const uint32_t p7 = ((H & 0x0303u) | (W & 0x03000000u)) * 0x10400004u;
sgs[0] = __byte_perm(X, 0u, 0x4140u) * k16c + 0x60006000u;
sgs[1] = __byte_perm(X, 0u, 0x4342u) * k16c + 0x60006000u;
sgs[2] = __byte_perm(Hm, 0u, 0x4140u) * k16c + 0x60006000u;
sgs[3] = __byte_perm(p6, p7, 0x0703u) * k16c + 0x60006000u;
}
#else
const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);
#endif
#pragma unroll
for (int lg = 0; lg < 4; ++lg) {
const uint4 cwg = cwn;
#if !OKC_SC6W
const uint2 scg = scs;
#endif
if (lg < 3) {
cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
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
#if OKC_SC6W
const uint32_t sgp = sgs[js];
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
if (slot >= 0) {
float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
if (PB && ((OKC_WGSDFIN >> 1) & 1) && s0 == 0) {
int* fc = wgs_cnt(p, PB) + slot * 4 + wg;
while (ld_acquire(fc) < 16 - (s1 - s0)) __nanosleep(32);
const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
for (int n0 = 0; n0 < NTT; n0 += 4) {   // float4 groups of 4: the bf16 version's 16 live registers, not more
float4 v[4];
#pragma unroll
for (int k = 0; k < 4; ++k) if (n0 + k < NTT) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (n0 + k) * 512));
#pragma unroll
for (int k = 0; k < 4; ++k)
if (n0 + k < NTT) {
const int nt = n0 + k;
*reinterpret_cast<float4*>(fb + nt * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
const float d4[4] = {v[k].x + d[nt][0], v[k].y + d[nt][1], v[k].z + d[nt][2], v[k].w + d[nt][3]};
wgs_epi_tile<PB>(p, S, j, r16, nt, d4);
}
}
asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
if (wt == 0) {
*fc = 0;
asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.mfl + MF_CE + mf_gen(S) * 32 + S.jE[j]), "r"(1) : "memory");
}
return;
}
#pragma unroll
for (int nt = 0; nt < NTT; ++nt)
asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]), "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};
return;
}
const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
if (!PB) pd = WgsPend{1, u, -1, 0};
else pd = WgsPend{4, u, (OKC_MFP & 8) ? (int)(mf_gen(S) * 32 + S.jE[j]) : -1, 0};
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
#define OKC_WGSU 160
#define OKC_WGSUB 140
__device__ __forceinline__ int wgs_unitc(int pb) { return pb ? OKC_WGSUB : OKC_WGSU; }
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x, const int* jC) {
const int* pre = pb ? S.wcpB : S.wcp;
int lo = 0, hi = nj;
while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
const uint32_t cs = (uint32_t)wgs_cost(pb, jC[lo]), U = (uint32_t)wgs_unitc(pb), cu = 16u * cs + U;
const uint32_t r = x - (uint32_t)pre[lo], un = r / cu, rem = r - un * cu;
const uint32_t st = rem < U ? 0u : min(15u, (rem - U) / cs);
return (lo << (9 - pb)) + (int)(un * 16u + st);
}
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S, int dry) {
const int lane = threadIdx.x & 31;
const int nj = dry ? 1 : S.njF + S.njS;
const int* jC = dry ? S.fcnt : S.jC;
const int G = gridDim.x, c = blockIdx.x;
uint32_t carryA = 0, carryB = 0;
for (int j0 = 0; j0 < nj; j0 += 32) {
const int j = j0 + lane;
uint32_t ia = 0, ib = 0;
if (j < nj) {
ia = ((uint32_t)wgs_cost(0, jC[j]) * 16u + OKC_WGSU) << 5;
ib = ((uint32_t)wgs_cost(1, jC[j]) * 16u + OKC_WGSUB) << 4;
}
uint32_t sa = ia, sb = ib;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const uint32_t va = __shfl_up_sync(0xffffffffu, sa, d), vb = __shfl_up_sync(0xffffffffu, sb, d);
if (lane >= d) { sa += va; sb += vb; }
}
if (j < nj) { S.wcp[j] = (int)(carryA + sa - ia); S.wcpB[j] = (int)(carryB + sb - ib); }
carryA += __shfl_sync(0xffffffffu, sa, 31);
carryB += __shfl_sync(0xffffffffu, sb, 31);
}
if (lane == 0) { S.wcp[nj] = (int)carryA; S.wcpB[nj] = (int)carryB; S.wtot = carryA; S.wtotB = carryB; }
__syncwarp();
const int l4 = lane & 3, pbl = l4 >> 1, kk = l4 & 1;
const uint32_t tot = pbl ? carryB : carryA;
int res;
if (kk == 1 && c == G - 1) res = nj << (9 - pbl);
else res = wgs_stage_at(S, nj, pbl, tot * (uint32_t)(c + kk) / (uint32_t)G, jC);
if (lane < 4) S.wgr[lane] = res;
__syncwarp();
}
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
const uint32_t tot = pb ? S.wtotB : S.wtot;
const int j = s >> (9 - pb);
const uint32_t sj = (uint32_t)(s & ((1 << (9 - pb)) - 1)), cs = (uint32_t)wgs_cost(pb, S.jC[j]), U = (uint32_t)wgs_unitc(pb);
const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (sj >> 4) * (16u * cs + U) + U + ((sj & 15u) + 1u) * cs;
int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
if (c > G - 1) c = G - 1;
while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
return c;
}
template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
Smem& S = *reinterpret_cast<Smem*>(smem_raw);
__nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
const int tid = threadIdx.x;
if (tid >= NT + 32) { if ((tid & 31) == 0) S.fcnt[0] = 8; __syncwarp(); wgs_ranges(p, S, 1); __syncwarp(); }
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
unsigned genr = 0;
if (tid == 0) {
for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
S.preissued = 0;
S.seq = 0;
S.fseq = 0;
S.preissuedB = 0;
S.xfirst = 0;
S.xbuf_ptr = xbuf;
genr = atomicInc(reinterpret_cast<unsigned*>(p.mfl + MF_EXIT), 2u * gridDim.x - 1u);
}
for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
route(p, S);
__threadfence_block();
asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");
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
if (tid == 0) { const int gen = genr >= gridDim.x ? 1 : 0; S.gen = gen; S.ssp = (gen & 1) ? p.ss1 : p.ss; }
CTA_SYNC();
{
const int o = 1 - S.gen;
for (int i = blockIdx.x * NT + tid; i < 32 + MF_XRS + JMAX * 16; i += gridDim.x * NT) {
if (i < 32) p.mfl[MF_CE + o * 32 + i] = 0;
else if (i < 32 + MF_XRS) p.mfl[MF_XR + o * MF_XRS + (i - 32)] = 0;
else p.mfl[MF_DA + o * (JMAX * 16) + (i - 32 - MF_XRS)] = 0;
}
}
wgs_gather(p, S);
WS_JOIN();
{
unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
int seq = 0;
wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
}
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#if OKC_WGS && OKC_B4FIN
{
static_assert(NT == 512 && NW == 16, "B4FIN: 16 warps = 8 routes x 2 halves, 512 threads x 2 columns");
float* red = reinterpret_cast<float*>(xbuf);
const int lane = tid & 31, warp = WARP_IDX(tid);
constexpr int SEG = 1024, NSEG = HD / SEG;
for (int it = blockIdx.x; it < p.M * NSEG; it += gridDim.x) {
const int tk = it / NSEG, col = (it % NSEG) * SEG + tid * 2;
if (tid < 8) {
if (S.pos[tk * 8 + tid] >= 0) {
const int e = S.eid[tk * 8 + tid], tot = S.cnt[e];
const int target = 64 * (tot > SK_T ? (tot + FT_T - 1) / FT_T : 1);
const int* cp = p.mfl + MF_CE + S.gen * 32 + e;
for (int n = 0; ld_acquire(cp) < target; ++n) { if (n >= OKC_SPIN_CAP) __trap(); if (OKC_MFS) __nanosleep(OKC_MFS); }
}
}
CTA_SYNC();
float2 yv[8];
#pragma unroll
for (int sl = 0; sl < 8; ++sl) {
const int q = S.pos[tk * 8 + sl];
yv[sl] = q >= 0 ? __bfloat1622float2(__ldcg(reinterpret_cast<const __nv_bfloat162*>(reinterpret_cast<const __nv_bfloat16*>(p.ybuf) + (size_t)q * HD + col))) : make_float2(0.f, 0.f);
}
{
const int sl = warp >> 1, hh = warp & 1;
const int q = S.pos[tk * 8 + sl];
float v = 0.f;
if (q >= 0) {
const float4 a = __ldcg(reinterpret_cast<const float4*>(p.sspart + (size_t)q * 256 + hh * 128 + lane * 4));
v = (a.x + a.y) + (a.z + a.w);
}
#pragma unroll
for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
if (lane == 0) red[warp] = v;
}
CTA_SYNC();
float2 acc = make_float2(0.f, 0.f);
#pragma unroll
for (int sl = 0; sl < 8; ++sl) {
const int q = S.pos[tk * 8 + sl];
if (q >= 0) {
const float r = p.topk_w[tk * 8 + sl] * rsqrtf((red[2 * sl] + red[2 * sl + 1]) * (1.f / HD) + 1e-8f);
const float2 v = yv[sl];
acc.x += r * v.x; acc.y += r * v.y;
}
}
*reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)tk * HD + col) = __floats2bfloat162_rn(acc.x, acc.y);
CTA_SYNC();
}
}
#elif OKC_WGS && OKC_WGSFINSS

{
static_assert(HD == NT * 8, "8 columns per thread");
float* red = reinterpret_cast<float*>(xbuf);
const int lane = tid & 31, warp = WARP_IDX(tid);
for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
if (tid < 8) {
if (S.pos[tk * 8 + tid] >= 0) {
const int e = S.eid[tk * 8 + tid], tot = S.cnt[e];
const int target = 64 * (tot > SK_T ? (tot + FT_T - 1) / FT_T : 1);
const int* cp = p.mfl + MF_CE + S.gen * 32 + e;
for (int n = 0; ld_acquire(cp) < target; ++n) { if (n >= OKC_SPIN_CAP) __trap(); if (OKC_MFS) __nanosleep(OKC_MFS); }
}
}
CTA_SYNC();
int qv[8];
#pragma unroll
for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
float ps[8];
#pragma unroll
for (int sl = 0; sl < 8; ++sl) {
ps[sl] = 0.f;
if (qv[sl] >= 0) {
const uint4 yr = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.ybuf) + (size_t)qv[sl] * HD) + tid);
const float2 y0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.x)), y1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.y));
const float2 y2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.z)), y3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.w));
const float4 a = make_float4(y0.x, y0.y, y1.x, y1.y), b = make_float4(y2.x, y2.y, y3.x, y3.y);
ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
}
}
#pragma unroll
for (int sl = 0; sl < 8; ++sl)
if (qv[sl] >= 0) {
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
const uint4 yr = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.ybuf) + (size_t)qv[sl] * HD) + tid);
const float2 y0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.x)), y1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.y));
const float2 y2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.z)), y3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.w));
const float4 a = make_float4(y0.x, y0.y, y1.x, y1.y), b = make_float4(y2.x, y2.y, y3.x, y3.y);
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
CTA_SYNC();
}
}
#endif
}
}
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
static size_t okc_smem_bytes() {
size_t base = ((sizeof(okc::Smem) + 127) / 128) * 128;
return base + (size_t)okc::WGS_NS * okc::UNIT_BYTES + (size_t)okc::WGS_NX * okc::WGS_XS;
}
static int g_okc_pdl = 0;
void okc_set_pdl(int64_t on) { g_okc_pdl = on ? 1 : 0; }
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {
okc::Params p{};
p.wA = (const uint4*)w[0].data_ptr(); p.sA = (const uint4*)w[1].data_ptr(); p.gsA = (const float*)w[2].data_ptr();
p.wB = (const uint4*)w[3].data_ptr(); p.sB = (const uint4*)w[4].data_ptr(); p.gsB = (const float*)w[5].data_ptr();
p.lut = (const uint32_t*)w[6].data_ptr(); p.normw = (const __nv_bfloat16*)w[7].data_ptr();
p.wAf = (const unsigned char*)w[8].data_ptr(); p.wBf = (const unsigned char*)w[9].data_ptr();
p.wAu = (const unsigned char*)w[10].data_ptr(); p.wBu = (const unsigned char*)w[11].data_ptr();
if (w.size() > 13) { p.wAn = (const unsigned char*)w[12].data_ptr(); p.wBn = (const unsigned char*)w[13].data_ptr(); }
else { p.wAn = p.wAf; p.wBn = p.wBf; }
TORCH_CHECK(w.size() > 13, "OKC_WGS needs the WGS weight copies (w[12], w[13])");
TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)okc::EMAX + (size_t)okc::EMAX * okc::HD + okc::WGS_FIXF,
"OKC_WGS needs the stream-K fixup area after ybuf (scratch[1])");
p.wAs = (const unsigned char*)w[12].data_ptr(); p.wBs = (const unsigned char*)w[13].data_ptr();
p.zero = 0;
p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr(); p.topk_w = (const float*)tw.data_ptr();
p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
TORCH_CHECK(p.M >= 0 && p.M <= okc::MMAX, "M exceeds MMAX");
TORCH_CHECK(p.nloc > 0 && p.nloc <= 32 && p.lo >= 0 && p.lo + p.nloc <= 256, "local expert range");
TORCH_CHECK(ids.scalar_type() == torch::kInt32 && ids.numel() == (int64_t)p.M * 8 && tw.numel() == ids.numel(), "topk shapes");
TORCH_CHECK(((uintptr_t)ids.data_ptr() & 15) == 0 && ids.is_contiguous(), "topk_ids must be 16 B aligned and contiguous");
int* ib = (int*)scratch[0].data_ptr();
p.ctr = ib; p.doneA = ib + 8;
p.ss = (float*)scratch[1].data_ptr();
TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + okc::EMAX, "scratch[0] needs the second ss copy");
p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
p.mfl = ib + 8 + 1024 + okc::EMAX;
p.ybuf = p.ss + okc::EMAX;
#if OKC_WGS && OKC_B4FIN
TORCH_CHECK(x.size(0) <= 32 && x.size(0) * 8 <= okc::EMAX - 64, "B4FIN build is for M <= 32");
p.sspart = p.ybuf + (size_t)(okc::EMAX - 64) * okc::HD;
#else
p.sspart = nullptr;
#endif
  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
TORCH_CHECK((size_t)scratch[2].numel() >= ((size_t)okc::EMAX + 2 * (size_t)okc::WGS_XROWS) * okc::HD,
"OKC_WGS needs xA / xB after inter (scratch[2])");
p.xA = p.inter + (size_t)okc::EMAX * okc::HD;
p.xB = p.xA + (size_t)okc::WGS_XROWS * okc::HD;
p.xready = p.mfl + okc::MF_XR;
p.doneAs = p.mfl + okc::MF_DA;
TORCH_CHECK((size_t)scratch[0].numel() >= (size_t)(8 + 1024 + okc::EMAX + okc::MF_INTS), "MFIN needs the flag region in scratch[0]");
p.out = (__nv_bfloat16*)out.data_ptr();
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
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = at;
cfg.numAttrs = 1;
if (p.M >= OKC_BIGM) cudaLaunchKernelEx(&cfg, okc::moe_fused<true>, p);
else cudaLaunchKernelEx(&cfg, okc::moe_fused<false>, p);
return;
}
if (p.M >= OKC_BIGM) okc::moe_fused<true><<<(int)grid, okc::NTL, sm, st>>>(p);
else okc::moe_fused<false><<<(int)grid, okc::NTL, sm, st>>>(p);
}
"""

MOE_CPP_SRC = r"""
#include <torch/extension.h>
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);
void okc_set_pdl(int64_t on);
"""

MOE_WGS_DEFINES = ("-DOKC_NW=16", "-DOKC_WGS=1")

MOE_PRMT_DEFINES = ("-DOKC_PRMTSC=1",)

MOE_SC6_DEFINES = ("-DOKC_SC6W=1",)

MOE_MAIN_EXTRA = ("-DOKC_FINX=1", "-DOKC_GX=1")

MOE_TWIN_TOL = 1e-2

_MA_MMAX = 384

_MA_EMAX = _MA_MMAX * 8

WGS_FIXF = 2 * 160 * 4 * 4096 + 2 * 160 * 4 + 136 * 16

WGS_XROWS = _MA_EMAX + 8 * (32 + _MA_EMAX // 32 + 8)

MOE_BUILD_HUNKS = {
    "b4": [
        ("#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207\n", "#define OKC_WGSA 112, 137, 137, 162, 173, 185, 200, 207\n"),
        ("#define OKC_WGSB 100, 104, 115, 123, 132, 144, 156, 174\n", "#define OKC_WGSB 100, 108, 108, 144, 150, 156, 165, 174\n"),
        ("#define OKC_WGSU 160\n", "#define OKC_WGSU 92\n"),
        ("#define OKC_WGSUB 140\n", "#define OKC_WGSUB 393\n"),
    ],
    "main": [
        ("#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207\n", "#define OKC_WGSA 112, 129, 133, 150, 166, 178, 200, 204\n"),
        ("#define OKC_WGSB 100, 104, 115, 123, 132, 144, 156, 174\n", "#define OKC_WGSB 100, 114, 128, 145, 162, 172, 181, 192\n"),
        ("#define OKC_WGSU 160\n", "#define OKC_WGSU 55\n"),
        ("#define OKC_WGSUB 140\n", "#define OKC_WGSUB 350\n"),
        (r"""#define OKC_WGSFINSS 1
""",
         r"""#define OKC_WGSFINSS 1
#ifndef OKC_FINX
#define OKC_FINX 0
#endif
#ifndef OKC_GX
#define OKC_GX 0
#endif
"""),
        ("if (!pb) { while (ld_acquire(mf_xr(p, S) + j) < npad) __nanosleep(32); }\n",
         "if (!pb) { while (ld_acquire(mf_xr(p, S) + j) < (OKC_GX ? 2 * npad : npad)) __nanosleep(32); }\n"),
        (r"""}
struct WgsPend { int kind, u, slot, nst; };
""",
         r"""}
#if OKC_GX
__device__ void wgs_gather_gx(const Params& p, Smem& S) {
const int tid = threadIdx.x, nj = S.njF + S.njS;
const int NB = S.jrow[nj] * 2;
const float rG = __fdividef(1.f, (float)gridDim.x);
const int b0 = muldiv_g(NB, blockIdx.x, gridDim.x, rG), b1 = muldiv_g(NB, blockIdx.x + 1, gridDim.x, rG);
const int half = tid >> 8, tl = tid & 255, G = tl >> 3, rr = tl & 7;
const int koff = 8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1);
constexpr int GBB = 4;
int j = 0;
for (int bb = b0; bb < b1; bb += 2 * GBB) {
uint4 v[GBB];
uint4* d[GBB];
#pragma unroll
for (int k = 0; k < GBB; ++k) {
const int b = bb + 2 * k + half;
d[k] = nullptr;
v[k] = make_uint4(0u, 0u, 0u, 0u);
if (b < b1) {
while (S.jrow[j + 1] * 2 <= b) ++j;
const int cnt = S.jC[j], ntt = (cnt + 7) >> 3, lb = b - S.jrow[j] * 2, st = lb / ntt, r = (lb - st * ntt) * 8 + rr;
d[k] = reinterpret_cast<uint4*>(p.xA) + (size_t)b * 256 + tl;
if (r < cnt) {
const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + st * 256) + koff;
v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));
}
}
}
#pragma unroll
for (int k = 0; k < GBB; ++k)
if (d[k]) *d[k] = v[k];
}
CTA_SYNC();
if (tid == 0) {
int jj = 0;
for (int b = b0; b < b1;) {
while (S.jrow[jj + 1] * 2 <= b) ++jj;
const int e = min(b1, S.jrow[jj + 1] * 2);
asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(mf_xr(p, S) + jj), "r"(e - b) : "memory");
b = e;
}
}
}
#endif
struct WgsPend { int kind, u, slot, nst; };
"""),
        (r"""wgs_gather(p, S);
""",
         r"""#if OKC_GX
wgs_gather_gx(p, S);
#else
wgs_gather(p, S);
#endif
"""),
        (r"""*reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)tk * HD + col) = __floats2bfloat162_rn(acc.x, acc.y);
CTA_SYNC();
""",
         r"""*reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)tk * HD + col) = __floats2bfloat162_rn(acc.x, acc.y);
CTA_SYNC();
}
}
#elif OKC_WGS && OKC_WGSFINSS && OKC_FINX
{
static_assert(HD == NT * 8, "8 columns per thread");
float* red = reinterpret_cast<float*>(xbuf);
const int lane = tid & 31, warp = WARP_IDX(tid);
for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
int qv[8];
float wv[8];
#pragma unroll
for (int sl = 0; sl < 8; ++sl) {
qv[sl] = S.pos[tk * 8 + sl];
wv[sl] = qv[sl] >= 0 ? __ldg(p.topk_w + tk * 8 + sl) : 0.f;
}
if (tid < 8) {
if (S.pos[tk * 8 + tid] >= 0) {
const int e = S.eid[tk * 8 + tid], tot = S.cnt[e];
const int target = 64 * (tot > SK_T ? (tot + FT_T - 1) / FT_T : 1);
const int* cp = p.mfl + MF_CE + S.gen * 32 + e;
for (int n = 0; ld_acquire(cp) < target; ++n) { if (n >= OKC_SPIN_CAP) __trap(); if (OKC_MFS) __nanosleep(OKC_MFS); }
}
}
CTA_SYNC();
uint4 yk[8];
float ps[8];
#pragma unroll
for (int sl = 0; sl < 8; ++sl) {
ps[sl] = 0.f;
yk[sl] = make_uint4(0u, 0u, 0u, 0u);
if (qv[sl] >= 0) yk[sl] = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.ybuf) + (size_t)qv[sl] * HD) + tid);
}
#pragma unroll
for (int sl = 0; sl < 8; ++sl) {
if (qv[sl] >= 0) {
const float2 y0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yk[sl].x)), y1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yk[sl].y));
const float2 y2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yk[sl].z)), y3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yk[sl].w));
ps[sl] = y0.x * y0.x + y0.y * y0.y + y1.x * y1.x + y1.y * y1.y + y2.x * y2.x + y2.y * y2.y + y3.x * y3.x + y3.y * y3.y;
}
}
#pragma unroll
for (int sl = 0; sl < 8; ++sl)
if (qv[sl] >= 0) {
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
const float r = wv[sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
const float2 y0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yk[sl].x)), y1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yk[sl].y));
const float2 y2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yk[sl].z)), y3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yk[sl].w));
acc[0] += r * y0.x; acc[1] += r * y0.y; acc[2] += r * y1.x; acc[3] += r * y1.y;
acc[4] += r * y2.x; acc[5] += r * y2.y; acc[6] += r * y3.x; acc[7] += r * y3.y;
}
uint4 o;
uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
for (int i = 0; i < 4; ++i) {
__nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
ow[i] = *reinterpret_cast<uint32_t*>(&v);
}
*reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
CTA_SYNC();
"""),
        ("#define OKC_WGSREORD 1\n", "#define OKC_WGSREORD 0\n"),
    ],
}

MOE_BUILD_HUNKS["gx"] = MOE_BUILD_HUNKS["main"][4:8]


def _hunk(s, old, new, n=1):
    if s.count(old) != n:
        raise RuntimeError("moe source anchor x%d (want %d): %r" % (s.count(old), n, old[:60]))
    return s.replace(old, new)


def _moe_gx(c):
    if "wgs_gather_gx" in c:
        return c
    for old, new in MOE_BUILD_HUNKS["gx"]:
        c = _hunk(c, old, new)
    return _hunk(c, "#ifndef OKC_GX\n#define OKC_GX 0\n#endif\n", "#ifndef OKC_GX\n#define OKC_GX 1\n#endif\n")


def _stored_pos():
    pos = {}
    for R in range(4):
        for up in range(2):
            outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}
            for b, o in outb.items():
                d = (0, 28, 22, 18 if b == 2 else 26)[R]
                pos[(R, up, b)] = (o + d) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_POS = _stored_pos()

_GF8_E = (0x1010000, 0x2000000, 0x4, 0x8, 0x10, 0x20, 0x40, 0x80808080, 0x1, 0x2, 0x400, 0x800, 0x1000, 0x2000, 0x404000,
    0x80808000, 0x101, 0x200, 0x40000, 0x80000, 0x100000, 0x200000, 0x400000, 0x80800000, 0x10000, 0x20000, 0x4000000,
    0x8000000, 0x10000000, 0x20000000, 0x40000000, 0x80000000)


def _gf8_words(word):
    out = torch.zeros_like(word)
    for j, e in enumerate(_GF8_E):
        out ^= ((word >> j) & 1) * e
    return out


def _ma_scales_prmt_exact(*sfs):
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True


def _sc6_ok(*sfs):
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x40) | (b > 0x7F)).any()):
            return False
    return True


def _sc6_wgs(s):
    lead = s.shape[:-1]
    v = s.view(*lead, 128, 8).to(torch.int32) - 0x40
    assert int(v.min()) >= 0 and int(v.max()) <= 63
    v6, v7 = v[..., 6], v[..., 7]
    piece = [(v6 >> 0) & 3, (v6 >> 2) & 3, (v6 >> 4) & 3, v7 & 3, (v7 >> 2) & 3, (v7 >> 4) & 3]
    wb = torch.stack([(v[..., n] << 2) | piece[n] for n in range(4)], -1).to(torch.uint8)
    hb = torch.stack([(v[..., 4 + n] << 2) | piece[4 + n] for n in range(2)], -1).to(torch.uint8)
    return torch.cat([wb.reshape(*lead, 512), hb.reshape(*lead, 256)], -1).contiguous()


def _pack_codes_nat(codes, rows):
    c = codes.index_select(0, rows)
    R = c.shape[0]
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(R, -1)
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            code = n[..., h, q, up]
            for b in range(4):
                word |= ((code >> b) & 1) << _POS[(Rg, up, b)]
    word = _gf8_words(word)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _kperm_src():
    p = torch.arange(256)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    k = 16 * (4 * t + j) + 4 * lg + i
    assert sorted(k.tolist()) == list(range(256))
    return k


def _kperm_codes(codes):
    R, K = codes.shape[0], codes.shape[1] * 2
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(R, K // 256, 256)
    nib = nib.index_select(2, _kperm_src().to(codes.device)).reshape(R, K // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()


def _kperm_rows(rowsA):
    r = rowsA.view(-1, 2, 8)
    gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
    P = torch.arange(gate.numel(), device=rowsA.device)
    cm = (P >> 8) * 256 + _kperm_src().to(rowsA.device)[P & 255]
    return torch.stack((gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1).reshape(-1)


def _wgs_copy(codes, sf, rows, sc6=False):
    wn = _pack_codes_nat(_kperm_codes(codes), rows)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4)
    w = (w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32))
    w = w.view(nub, 4, 4, 16, 4, 4, 32)
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows)
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)
    s = (s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024))
    if sc6:
        s = _sc6_wgs(s)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


def _df_inter(inter):
    inter[128 * 4096 : 256 * 4096].view(torch.int16).fill_(-1)
    return inter


def _ma_make_scratch(dev):
    return [
        torch.zeros(
            8 + 1024 + _MA_EMAX + 4096, dtype=torch.int32, device=dev
        ),
        torch.zeros(
            _MA_EMAX + _MA_EMAX * 4096 + WGS_FIXF, dtype=torch.float32, device=dev
        ),
        _df_inter(
            torch.zeros(
                (_MA_EMAX + 2 * WGS_XROWS) * 4096, dtype=torch.bfloat16, device=dev
            )
        ),
    ]


def _mf_gen_input(bs, seed, dev):
    gen = torch.Generator(device=dev).manual_seed(seed)
    f32 = torch.float32
    x = torch.randn((bs, 4096), generator=gen, device=dev, dtype=f32).to(torch.bfloat16)
    scores = torch.rand((bs, 256), generator=gen, device=dev, dtype=f32)
    z = torch.randn((256,), generator=gen, device=dev, dtype=f32)
    u = torch.rand((256,), generator=gen, device=dev, dtype=f32).clamp(min=1e-12)
    scores = scores + 0.03 * z / (-u.log()).sqrt()
    routed = scores.topk(8, dim=-1)
    ids = routed.indices
    pairs = torch.bincount((ids // 32).flatten(), minlength=8)
    ids = (ids - 32 * pairs.argmax()) % 256
    return (x, ids.to(torch.int32).contiguous(), (routed.values / routed.values.sum(-1, keepdim=True)).float().contiguous())
