// Muse Spark routed experts (NVFP4 W4A16), one persistent RS-wgmma kernel for SM90 (serving copy).
// Derived from https://github.com/vjeux/okc-2026 muse_moe_w4a16.py @ f35a41ee1c13e316dabbf772830d47b23b453393,
// Apache License 2.0, Copyright the original author(s); includes the KPERM3 hunks from
// https://github.com/alygg77/okc-muse-spark-kernels (Copyright 2026 alygg77, Apache License 2.0). These notices are
// retained. The upstream CUDA source is kept verbatim except for the serving edits below.
// Only w[2], w[5], w[7], w[12], w[13] are read; the other
// weight slots are 16-byte placeholders. Serving edits: 1. MSM_POST_EPS, the post-expert RMSNorm eps, is a define.
// 2. MSM_NW_ONE = 0: the host passes SGLang's bf16(1 + w). 3. Cooperative launch (grid barrier). 4. asm lines over
// 400 characters are wrapped. 5. MSM_PF = 1 (prefill, M > 384): per-ENTRY tables in per-CTA global tables, per-ROUTE
// structures at the MAIN size EMAX = 3072, a fixed launch count, each launch's token range read from a device plan.
//     With MSM_PF = 0 (the MAIN build) every edit below is preprocessed away.
//  6. MSM_PF2: the PF kernel in the layout of SGLang's nvfp4_w4a16_sm90 (sgl-project/sglang PR 50800, Copyright the SGLang Team, Apache License 2.0; notice retained).
//  7. PF build only: width-sized accumulators, transposed (movmatrix / stmatrix) epilogue stores,
//     one x slot per two k128 steps on tiles of <= 64 tokens. Same values, same order: bitwise to 6.
//     Mechanisms of sgl-project/sglang PRs 50799-50802 (Apache License 2.0; width-sized accumulators, fewer stage
//     handshakes, copy-out staging); own code. Also x copies on a second
//     producer thread; batched doneAs acquires (relaxed polls + one fence.acq_rel) and one proxy fence per acquire.
// Numerics (both builds). Weights are read as stored (NVFP4). Every expert GEMM accumulates in FP32 (wgmma / mma
// f32 accumulators). The gate / up activations and the expert output y are rounded to BF16 before use (bf16a,
// bf16y; MSM_STRICT_ACT and MSM_STRICT_Y are fixed at 1), the values SGLang's own expert path holds at those two
// points. The post-expert RMS norm scale is rsqrtf of the FP32 mean square. No accumulator or partial sum is
// narrower than FP32 and no activation narrower than BF16. The MAIN and PF builds compute the same products; they
// tile tokens and K differently, so FP32 partial sums can be added in a different order.
#if !((defined(MSM_DQ7) && MSM_DQ7 == 1 && defined(MSM_EPI4) && MSM_EPI4 == 0 && defined(MSM_FAST1) && MSM_FAST1 == 0 && defined(MSM_NS) && MSM_NS == 3 && \
defined(MSM_NSF) && MSM_NSF == 3 && defined(MSM_NW) && MSM_NW == 16 && defined(MSM_NW_ONE) && !defined(MSM_PF) && !defined(MSM_PF_TOKENS) && \
defined(MSM_POST_EPS) && defined(MSM_PRMTSC) && MSM_PRMTSC == 1 && defined(MSM_WGS) && MSM_WGS == 1) || \
(defined(MSM_DQ7) && MSM_DQ7 == 1 && defined(MSM_EPI4) && MSM_EPI4 == 0 && defined(MSM_FAST1) && MSM_FAST1 == 0 && defined(MSM_NS) && MSM_NS == 3 && \
defined(MSM_NSF) && MSM_NSF == 3 && defined(MSM_NW) && MSM_NW == 8 && defined(MSM_NW_ONE) && defined(MSM_PF) && MSM_PF == 1 && \
MSM_PF2 == 1 && MSM_PF_TOKENS == 16384 && defined(MSM_PF_EMAX) && defined(MSM_POST_EPS) && defined(MSM_PRMTSC) && MSM_PRMTSC == 1 && defined(MSM_WGS) && MSM_WGS == 1))
#error "muse_spark_wgs_moe.cuh supports its two host builds only (see muse_spark_wgs_moe.py)"
#endif
#if defined(MSM_CPF) || defined(MSM_CPFF) || defined(MSM_DYNK) || defined(MSM_EARLYN) || defined(MSM_FCOSTB) || defined(MSM_FCOSTBB) || defined(MSM_FINCOL) || \
defined(MSM_FINPF) || defined(MSM_FWARMK) || defined(MSM_GENPRE) || defined(MSM_L2H) || defined(MSM_NACC) || defined(MSM_SPLIT) || defined(MSM_STRICT_ACT) || \
defined(MSM_STRICT_Y) || defined(MSM_TINY) || defined(MSM_UWARP) || defined(MSM_WS)
#error "this knob is fixed at its default in muse_spark_wgs_moe.cuh"
#endif
#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
#define MSM_DEBUG 0
#define MSM_USE_TMA 1
#define MSM_RLOAD 1
#define MSM_WGSFINSS 1
#define MSM_WGMIN 9
#define MSM_XPRE 1
#define FAST1_ARCH 1
#define MSM_CPFF 1
#define MSM_FCOSTBB MSM_FCOSTB
#define MSM_FCOSTSB MSM_FCOST
#define MSM_DYN 1
#define MSM_DYNK 4
#define MSM_TDYN 0
#define SKDYN (MSM_DYN && (!MSM_TINY || MSM_TDYN) && FAST1_ARCH && MSM_USE_TMA && MSM_SKT == 8 && !MSM_XPF && !MSM_NOLOAD)
#define MSM_FT_T 64
#define MSM_SPLIT 0
#define MSM_TINY 0
#define MSM_EARLYN 1
#define MSM_BIGM 64
#define MSM_XPF 0
#define MSM_CPF 1
#define MSM_FATSTATIC 1
#define MSM_FCOST 40
#define MSM_FCOSTB 40
#define MSM_WS 0
#define MSM_WGSX 0
#define SILU_DIV(a, b) __fdividef((a), (b))
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
#define MSM_WSNR 4
#define MSM_NOLOAD 0
namespace wgs {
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
constexpr int NW = MSM_NW, NT = NW * 32;
#if MSM_PF2
constexpr int NTL = NT + 128;
#else
constexpr int NTL = NT + (MSM_WGS ? 64 : MSM_WS ? 32 : 0);
#endif
constexpr int NRB = MSM_WS ? MSM_WSNR : 2;
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
constexpr int NCH = 64 / NW;
#define MSM_SKT 8
constexpr int SK_T = MSM_SKT;
constexpr int RED_W = MSM_SKT > 8 ? 8 : 4;
static_assert(!MSM_WS || MSM_SKT == 8, "MSM_WS assumes single-tile skinny jobs");
constexpr int FT_T = MSM_FT_T;
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;
constexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;
constexpr int RB_A_LOG = 9, RB_B_LOG = 8;
static_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");
constexpr int BFLAG = 1 << 30;
__device__ __forceinline__ int dyn_pool(int nS, int G) { const int d = G * MSM_DYNK; return SKDYN ? (d < nS ? d : nS) : 0; }
static_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");
static_assert(MSM_NSF <= 7 && MSM_NS <= 5, "barrier slots");
#ifndef MSM_PF
#define MSM_PF 0
#endif
#ifndef MSM_PF2
#define MSM_PF2 0
#endif
#if MSM_PF2
constexpr int SK_NE = 64, SK_NSLOT = 32, SK_NB = 64;
constexpr int MMAX = 384, EMAX = MSM_PF_EMAX, JMAX = 32 + SK_NSLOT + EMAX / 128 + 8;
#else
constexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;
#endif
#if MSM_PF
constexpr int PF_TOK = MSM_PF_TOKENS, PF_ENT = PF_TOK * 8;
static_assert(MSM_PF2 || PF_ENT <= 32768, "ent holds token * 8 + slot in a short");
static_assert(MSM_WGS && MSM_WGSFINSS && !MSM_TINY && !MSM_SPLIT, "MSM_PF: the WGS MAIN build only (its final pass reads pos)");
static_assert(MSM_BIGM <= MMAX, "MSM_PF launches moe_fused<true> (the host only sees M > MMAX)");
#endif
constexpr int KS = 256;
constexpr int XP_FT = KS + 8;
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
#if MSM_PF
short* posg;
const int* plan;
int k;
#endif
#if MSM_PF2
float* fix;
int* fixf;
#endif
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
int njF, njS;
int gen;
float* ssp;
int uslot[8];
int dync[JMAX];
#if !MSM_PF
signed char eid[EMAX];
#endif
#if !MSM_PF2
short ent[EMAX];
#endif
#if MSM_PF2
short ent[8];
int pj[SK_NE + 1];
int4 tq[8];
#endif
#if !MSM_PF
short pos[EMAX];
#endif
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
#define DBG(k) do { if (MSM_DEBUG && threadIdx.x == 0 && p.dbg) p.dbg[blockIdx.x * 8 + (k)] = gtimer(); } while (0)
extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ float* ss_cur();
__device__ __forceinline__ int ld_acquire(const int* p) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
return v;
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
#if MSM_PF
__device__ __forceinline__ int pf_eid(const Params& p, int i) {
const int e = __ldg(p.topk_ids + i) - p.lo;
return (e >= 0 && e < p.nloc) ? e : -1;
}
__device__ __forceinline__ short* pf_pos(const Params& p) { return p.posg + (size_t)blockIdx.x * PF_ENT; }
#endif
__device__ void early_issue(const Params& p, Smem& S);
__device__ void route(const Params& p, Smem& S, int gen_pre = 0) {
const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
const int E = p.M * 8;
const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
#if MSM_PF2
const int i0 = 0, i1 = 0;
#else
const int i0 = warp * CH, i1 = min(E, i0 + CH);
#endif
if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
#if MSM_PF
#elif MSM_RLOAD && MSM_WGS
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
#endif
CTA_SYNC();
for (int base = i0; base < i1; base += 32) {
const int i = base + lane;
#if MSM_PF
const int e = (i < i1) ? pf_eid(p, i) : -1;
#else
const int e = (i < i1) ? (int)S.eid[i] : -1;
#endif
const unsigned peers = __match_any_sync(0xffffffffu, e);
if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
}
CTA_SYNC();
#if MSM_PF2
if (warp == 0) {
int tot[2], off[2], nf[2], tz[2], rk[2], fj[2] = {0, 0}, ca = 0, nT = 0;
#pragma unroll
for (int h = 0; h < 2; ++h) {
const int e = h * 32 + lane, t = p.doneA[e];
int a = t;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, a, d); if (lane >= d) a += v; }
off[h] = ca + a - t; ca += __shfl_sync(0xffffffffu, a, 31);
const int n0 = (t + 127) >> 7;
tz[h] = n0 ? ((t + n0 - 1) / n0 + 7) & ~7 : 8; nf[h] = (t + tz[h] - 1) / tz[h]; tot[h] = t;
S.cnt[e] = t; S.off[e] = off[h];
}
if (ca > EMAX) __trap();
#pragma unroll
for (int h = 0; h < 2; ++h) {
int r = 0;
#pragma unroll
for (int g = 0; g < 2; ++g)
for (int l = 0; l < 32; ++l) {
const int tl = __shfl_sync(0xffffffffu, tot[g], l);
r += tl > tot[h] || (tl == tot[h] && g * 32 + l < h * 32 + lane);
}
rk[h] = r;
}
#pragma unroll
for (int g = 0; g < 2; ++g)
for (int l = 0; l < 32; ++l) {
const int rl = __shfl_sync(0xffffffffu, rk[g], l), nl = __shfl_sync(0xffffffffu, nf[g], l);
fj[0] += rl < rk[0] ? nl : 0; fj[1] += rl < rk[1] ? nl : 0; nT += nl;
}
#pragma unroll
for (int h = 0; h < 2; ++h) {
for (int q = 0; q < nf[h]; ++q) {
S.jE[fj[h] + q] = h * 32 + lane; S.jS[fj[h] + q] = off[h] + q * tz[h]; S.jC[fj[h] + q] = min(tz[h], tot[h] - q * tz[h]);
}
S.pj[rk[h]] = fj[h];
}
if (lane == 0) { S.pj[SK_NE] = nT; S.njF = nT; }
__syncwarp();
}
#else
if (warp == 0) {
int c[NW];
int tot = 0;
#pragma unroll
for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }
int incl = tot;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
int off = incl - tot;
#if MSM_PF
if (__shfl_sync(0xffffffffu, incl, 31) > EMAX) __trap();
#endif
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
#endif
CTA_SYNC();
early_issue(p, S);
for (int base = i0; base < i1; base += 32) {
const int i = base + lane;
#if MSM_PF
const int e = (i < i1) ? pf_eid(p, i) : -1;
#else
const int e = (i < i1) ? (int)S.eid[i] : -1;
#endif
const unsigned peers = __match_any_sync(0xffffffffu, e);
if (e >= 0) {
const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
#if MSM_PF2
(p.posg + (size_t)gridDim.x * PF_ENT + (size_t)blockIdx.x * EMAX)[q] = (short)(i >> 3);
#else
S.ent[q] = (short)i;
#endif
#if MSM_PF
pf_pos(p)[i] = (short)q;
} else if (i < i1) {
pf_pos(p)[i] = -1;
}
#else
S.pos[i] = (short)q;
} else if (i < i1) {
S.pos[i] = -1;
}
#endif
__syncwarp();
if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
__syncwarp();
}
CTA_SYNC();
}
__device__ __forceinline__ float probe_q(float v) {
return v;
}
__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
#define MSM_STRICT_ACT 1
#define MSM_STRICT_Y 1
__device__ __forceinline__ float bf16a(float v) { return MSM_STRICT_ACT ? bf16r(v) : v; }
__device__ __forceinline__ float bf16y(float v) { return MSM_STRICT_Y ? bf16r(v) : v; }
__device__ __forceinline__ void epi_A(const Params& p, int pstart, int ntok, int tok0, int col, float gsc, const float* r) {
#pragma unroll
for (int h = 0; h < 2; ++h) {
int tk = tok0 + h;
if (tk < ntok) {
float gt = bf16a(r[h] * gsc), up = bf16a(r[2 + h] * gsc);
float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
st_keep_bf16(p.inter + ((size_t)(pstart + tk) * ID + col), __float2bfloat16(probe_q(v)));
}
}
}
__device__ __forceinline__ void epi_B(const Params& p, int pstart, int ntok, int tok0, int n0, float gsc, const float* r,
float* sq) {
const float w0 = bf16r(MSM_NW_ONE + __bfloat162float(p.normw[n0])), w1 = bf16r(MSM_NW_ONE + __bfloat162float(p.normw[n0 + 8]));
#pragma unroll
for (int h = 0; h < 2; ++h) {
int tk = tok0 + h;
float v0 = bf16y(r[h] * gsc) * w0, v1 = bf16y(r[2 + h] * gsc) * w1;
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
const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;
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
const bool cpf = MSM_CPF && !PB && cpf_ok;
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
for (int i = pre; i < MSM_NS; ++i) {
const int sl = (seq0 + i) % MSM_NS;
if (i < nU) { ring_issue<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
else refill(sl);
}
if (nU < MSM_NS) CTA_SYNC();
uint4 x0[2 * NCH];
int curj = -1;
bool two = false;
__nv_bfloat16* x1s = x1base + warp * 8 * X1P;
float nwc0 = 0.f, nwc1 = 0.f;
const int egg = (tid & 31) >> 2;
if (PB && tid < 128) {
const int u0 = nU > 0 ? v0 : (S.uslot[seq0 % MSM_NS] & ~BFLAG);
const int rbq = (u0 < 0 ? 0 : u0) & (rbs - 1);
nwc0 = bf16r(MSM_NW_ONE + __bfloat162float(__ldg(p.normw + rbq * 16 + egg))); nwc1 = bf16r(MSM_NW_ONE + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8)));
}
int nproc = 0;
for (int i = 0;; ++i) {
int v;
if (i < nU) {
v = v0 + i;
} else {
v = S.uslot[(seq0 + i) % MSM_NS];
if (v < 0 || (!PB && (v & BFLAG))) break;
v &= ~BFLAG;
}
const int j = njF + (v >> rsh), rb = v & (rbs - 1);
float nwn0 = 0.f, nwn1 = 0.f;
int vn = -1;
if (PB) vn = i + 1 < nU ? v + 1 : S.uslot[(seq0 + i + 1) % MSM_NS];
if (PB && tid < 128 && vn >= 0) {
const int rbq = (vn & ~BFLAG) & (rbs - 1);
nwn0 = bf16r(MSM_NW_ONE + __bfloat162float(__ldg(p.normw + rbq * 16 + egg))); nwn1 = bf16r(MSM_NW_ONE + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8)));
}
if (j != curj) {
curj = j;
two = (MSM_SKT > 8) && S.jC[j] > 8;
if (PB) {
if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
__syncwarp();
}
load_x_regs<PB>(p, S, j, lane, warp, x0);
if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
}
const int sl = (seq0 + i) % MSM_NS;
const uint32_t par = (uint32_t)(((seq0 + i) / MSM_NS) & 1);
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
if (i + MSM_NS < nU) { ring_issue<PB>(p, S, v + MSM_NS, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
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
const float gt = bf16a(s0 * gsc), up = bf16a(s1 * gsc);
st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
}
} else {
const float gsc = p.gsB[ce] * TWO62;
const int n0 = rb * 16 + gg;
const float v0f = bf16y(s0 * gsc) * nwc0, v1f = bf16y(s1 * gsc) * nwc1;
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
constexpr int NSF = MSM_NSF;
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
#define MSM_F1(c, a) c(a[0][0]), c(a[0][1]), c(a[0][2]), c(a[0][3])
#define MSM_FI(c, a, i) c(a[i][0]), c(a[i][1]), c(a[i][2]), c(a[i][3])
#define MSM_F2(c, a) MSM_F1(c, a), MSM_FI(c, a, 1)
#define MSM_F3(c, a) MSM_F2(c, a), MSM_FI(c, a, 2)
#define MSM_F4(c, a) MSM_F3(c, a), MSM_FI(c, a, 3)
#define MSM_F5(c, a) MSM_F4(c, a), MSM_FI(c, a, 4)
#define MSM_F6(c, a) MSM_F5(c, a), MSM_FI(c, a, 5)
#define MSM_F7(c, a) MSM_F6(c, a), MSM_FI(c, a, 6)
#define MSM_F8(c, a) MSM_F7(c, a), MSM_FI(c, a, 7)
#define MSM_R1 "%0, %1, %2, %3"
#define MSM_R2 MSM_R1 ", %4, %5, %6, %7"
#define MSM_R3 MSM_R2 ", %8, %9, %10, %11"
#define MSM_R4 MSM_R3 ", %12, %13, %14, %15"
#define MSM_R5 MSM_R4 ", %16, %17, %18, %19"
#define MSM_R6 MSM_R5 ", %20, %21, %22, %23"
#define MSM_R7 MSM_R6 ", %24, %25, %26, %27"
#define MSM_R8 MSM_R7 ", %28, %29, %30, %31"
// wgmma m64n(8N)k16, N accumulator quads; w x y z = the A register operands, s = the descriptor
#define MSM_MMA(N, n, w, x, y, z, s) "wgmma.mma_async.sync.aligned.m64n" #n "k16.f32.bf16.bf16 {" MSM_R##N "}, {%" #w ", %" #x ", %" #y ", %" #z "}, %" #s
#define MSM_WG(N, n, w, x, y, z, s) template <> struct WG<N> { \
static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) { \
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n" MSM_MMA(N, n, w, x, y, z, s) ", p, 1, 1, 0;\n}\n" \
: MSM_F##N("+f", acc), "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3) : "l"(desc)); } };
template <int NTT> struct WG;
MSM_WG(1, 8, 4, 5, 6, 7, 8)
MSM_WG(2, 16, 8, 9, 10, 11, 12)
MSM_WG(3, 24, 12, 13, 14, 15, 16)
MSM_WG(4, 32, 16, 17, 18, 19, 20)
MSM_WG(5, 40, 20, 21, 22, 23, 24)
MSM_WG(6, 48, 24, 25, 26, 27, 28)
MSM_WG(7, 56, 28, 29, 30, 31, 32)
MSM_WG(8, 64, 32, 33, 34, 35, 36)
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
auto is_nat = [&](int j) { return BIG && MSM_WGMIN <= 8 && ((S.jC[j] + 7) >> 3) >= MSM_WGMIN; };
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
if (MSM_XPRE) { prep_x(j); stage_xp(0, 0); } else stage_x(j, 0, 0);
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
if (MSM_XPRE) {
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
if (MSM_FATSTATIC && S.njF > 0) {
if (threadIdx.x == 0) S.preissued = 0;
return;
}
const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);
const float rG = __fdividef(1.f, (float)gridDim.x);
const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);
const int n = min(MSM_EARLYN, v1 - v0);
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
const int fc = BIG ? (PB ? MSM_FCOSTBB : MSM_FCOSTB) : (PB ? MSM_FCOSTSB : MSM_FCOST);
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
#define MSM_WGSNX 3
constexpr int WGS_NS = 3;
constexpr int WGS_NX = MSM_WGSNX;
constexpr int WGS_NT = FT_T / 8;
constexpr int WGS_PIECE = 9216;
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
#define MSM_WGSA 112, 135, 140, 158, 173, 185, 200, 207
#define MSM_WGSB 100, 104, 115, 123, 132, 144, 156, 174
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
unsigned long long r = 0;
for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
return r;
}
constexpr int WGS_CA[8] = {MSM_WGSA};
constexpr int WGS_CB[8] = {MSM_WGSB};
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);
static_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
#define MSM_WGSREORD 1
#define MSM_GATHB 8
#define MSM_WGSDFIN 2
#define MSM_WGSFCI 3
#define MSM_WGSGS 2
__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {
(void)tag;
mbar_wait(bar, parity);
}
#define MSM_WGSM(N, n, w, x, y, z, s) template <> struct WGSMMA<N> { \
static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) { \
asm volatile(MSM_MMA(N, n, w, x, y, z, s) ", 0, 1, 1, 0;\n" : MSM_F##N("=f", d) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)); } \
static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) { \
asm volatile(MSM_MMA(N, n, w, x, y, z, s) ", 1, 1, 1, 0;\n" : MSM_F##N("+f", d) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)); } };
template <int NTT> struct WGSMMA;
MSM_WGSM(1, 8, 4, 5, 6, 7, 8)
MSM_WGSM(2, 16, 8, 9, 10, 11, 12)
MSM_WGSM(3, 24, 12, 13, 14, 15, 16)
MSM_WGSM(4, 32, 16, 17, 18, 19, 20)
MSM_WGSM(5, 40, 20, 21, 22, 23, 24)
MSM_WGSM(6, 48, 24, 25, 26, 27, 28)
MSM_WGSM(7, 56, 28, 29, 30, 31, 32)
MSM_WGSM(8, 64, 32, 33, 34, 35, 36)
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
const int ue = ((g1 - 1) >> 4) << 4;
return (MSM_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
__device__ void wgs_ranges(const Params& p, Smem& S);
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
if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
uint64_t* bar = S.bars + BW_F + ws;
const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
}
}
}
constexpr int WGS_XROWS = EMAX + 8 * JMAX;
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);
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
if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
if (j != curj) {
curj = j;
npad = ((S.jC[j] + 7) >> 3) << 3;
jb = xsrc + (size_t)S.jrow[j] * HD;
if (!pb && !(MSM_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }
}
if (pb && !(MSM_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }
uint64_t* bar = S.bars + BX_F + xs;
const uint32_t bytes = (uint32_t)npad * 512u;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
}
}
}
#if !MSM_PF2
__device__ void wgs_gather(const Params& p, Smem& S) {
const int tid = threadIdx.x, nj = S.njF + S.njS;
const int R = S.jrow[nj];
const float rG = __fdividef(1.f, (float)gridDim.x);
const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
int j = 0;
static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");
constexpr int GB = MSM_GATHB;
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
asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.xready + jj), "r"(e - q) : "memory");
q = e;
}
}
}
#endif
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
const float gt = bf16a(d4[h] * gsc), up = bf16a(d4[2 + h] * gsc);
const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
#if MSM_PF2
st_keep_bf16(xb + (size_t)((((col >> 7) * ntt + (tk >> 3)) * 16 + ((col >> 3) & 15)) * 64 + (tk & 7) * 8),
#else
st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
#endif
__float2bfloat16(probe_q(v)));
}
}
} else {
const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
const float gsc = p.gsB[e] * TWO62;
const float w0 = bf16r(MSM_NW_ONE + __bfloat162float(__ldg(p.normw + n0))), w1 = bf16r(MSM_NW_ONE + __bfloat162float(__ldg(p.normw + n0 + 8)));
#pragma unroll
for (int h = 0; h < 2; ++h) {
const int tk = tok0 + h;
if (tk < cnt) {
st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), bf16y(d4[h] * gsc) * w0);
st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), bf16y(d4[2 + h] * gsc) * w1);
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
if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
pd.kind = 0;
return;
}
int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
constexpr bool DF = (MSM_WGSDFIN >> (PB ? 1 : 0)) & 1;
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
if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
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
constexpr int GS = MSM_WGSGS;
uint32_t af[2][GS][4];
int prev = -1;
const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
const unsigned char* pc0 = ring + wg * WGS_PIECE;
auto stage = [&](auto first) {
constexpr bool FIRST = decltype(first)::value;
const int ws = seq % WGS_NS, xs = seq % WGS_NX;
wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);
const unsigned char* pc = pc0 + ws * UNIT_BYTES;
wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);
const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);
#pragma unroll
for (int lg = 0; lg < 4; ++lg) {
const uint4 cwg = cwn;
const uint2 scg = scs;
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
const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;
const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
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
if (FIRST && ci == MSM_WGSFCI && pd.kind) wgs_flush<PB>(p, S, pd);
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
if (MSM_WGSX & 8) { if (d[0][0] == 1234.5f) S.wglast[0] = 7; return; }
if (slot >= 0) {
float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
for (int nt = 0; nt < NTT; ++nt)
asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
"f"(d[nt][2]), "f"(d[nt][3]) : "memory");
pd = WgsPend{(((MSM_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};
return;
}
const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
if (!PB) pd = WgsPend{1, u, -1, 0};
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
if (nj == 0) { g0 = g1 = 0; return; }
const uint32_t tot = pb ? S.wtotB : S.wtot;
g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
}
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
const int nj = S.njF + S.njS;
wgs_prefix(S, nj);
wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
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
cpf = MSM_CPFF || njF == 0;
}
}
skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,
reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + MSM_NS * UNIT_BYTES), cpf, cB0, cBn, nS, nSs);
}
__device__ __forceinline__ float* ss_cur() {
unsigned long long v;
asm volatile("ld.volatile.shared.u64 %0, [%1];\n" : "=l"(v) : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->ssp)));
return reinterpret_cast<float*>(v);
}
#if MSM_PF
#define MSM_FWARMK 120
#else
#define MSM_FWARMK 40
#endif
#if MSM_PF2
constexpr int P2_KH = 32;
constexpr int P2_NX = 4;
constexpr int P2_NS = 2, P2_XO = P2_NS * UNIT_BYTES, P2_SB = UNIT_BYTES + P2_NX * 16384, P2_GCH = 64;
constexpr int P2_BX = 2 * P2_NS + 8;
constexpr int P2_GJ = 4;
constexpr int P2_NG = 8 / P2_GJ;
constexpr int P2_FGM = 3;
constexpr int P2_FW = 32;
constexpr int P5_STG = NW * 1024;
static_assert(NW == 8 && NTL == 384 && (PF_TOK == 8192 || PF_TOK == 16384) && JMAX <= 512 && EMAX <= 32767, "PF3 build");
static_assert(((sizeof(Smem) + 127) / 128) * 128 + (size_t)P2_NS * P2_SB + P5_STG <= 232448, "P5 shared memory");
__device__ __forceinline__ const short* p2_ent(const Params& p) { return p.posg + PF_ENT; }
static_assert(P2_KH % 2 == 0 && WGS_PIECE * 4 == UNIT_BYTES && P2_BX + 2 * P2_NX <= 24, "PF2 delivery ring");
#define P2Q(a, b, c, d) ",%" #a ",%" #b ",%" #c ",%" #d
#define P2L8 "%0,%1,%2,%3"
#define P2L16 P2L8 P2Q(4, 5, 6, 7)
#define P2L24 P2L16 P2Q(8, 9, 10, 11)
#define P2L32 P2L24 P2Q(12, 13, 14, 15)
#define P2L40 P2L32 P2Q(16, 17, 18, 19)
#define P2L48 P2L40 P2Q(20, 21, 22, 23)
#define P2L56 P2L48 P2Q(24, 25, 26, 27)
#define P2L64 P2L56 P2Q(28, 29, 30, 31)
#define P2L72 P2L64 P2Q(32, 33, 34, 35)
#define P2L80 P2L72 P2Q(36, 37, 38, 39)
#define P2L88 P2L80 P2Q(40, 41, 42, 43)
#define P2L96 P2L88 P2Q(44, 45, 46, 47)
#define P2L104 P2L96 P2Q(48, 49, 50, 51)
#define P2L112 P2L104 P2Q(52, 53, 54, 55)
#define P2L120 P2L112 P2Q(56, 57, 58, 59)
#define P2L128 P2L120 P2Q(60, 61, 62, 63)
#define P2C4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define P2C16(i) P2C4(i), P2C4(i + 4), P2C4(i + 8), P2C4(i + 12)
template <int W>
__device__ __forceinline__ void p2mma(float (&d)[64], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc);
#define P2MMA(W)                                                                                                       \
template <>                                                                                                          \
__device__ __forceinline__ void p2mma<W>(float (&d)[64], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,        \
uint64_t desc) {                                                            \
asm volatile("wgmma.mma_async.sync.aligned.m64n" #W "k16.f32.bf16.bf16 {" P2L##W "}, {%64, %65, %66, %67}, %68, 1, 1, 1, 0;\n" \
: P2C16(0), P2C16(16), P2C16(32), P2C16(48) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));    \
}
P2MMA(8) P2MMA(16) P2MMA(24) P2MMA(32) P2MMA(40) P2MMA(48) P2MMA(56) P2MMA(64)
P2MMA(72) P2MMA(80) P2MMA(88) P2MMA(96) P2MMA(104) P2MMA(112) P2MMA(120) P2MMA(128)
#define P5C8 P2C4(0)
#define P5C16 P5C8, P2C4(4)
#define P5C24 P5C16, P2C4(8)
#define P5C32 P5C24, P2C4(12)
#define P5C40 P5C32, P2C4(16)
#define P5C48 P5C40, P2C4(20)
#define P5C56 P5C48, P2C4(24)
#define P5C64 P5C56, P2C4(28)
#define P5C72 P5C64, P2C4(32)
#define P5C80 P5C72, P2C4(36)
#define P5C88 P5C80, P2C4(40)
#define P5C96 P5C88, P2C4(44)
#define P5C104 P5C96, P2C4(48)
#define P5C112 P5C104, P2C4(52)
#define P5C120 P5C112, P2C4(56)
#define P5C128 P5C120, P2C4(60)
template <int W>
__device__ __forceinline__ void p5mma(float (&d)[W / 2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc);
#define P5MMA(W, A, B, C, D, E)                                                                                \
template <>                                                                                              \
__device__ __forceinline__ void p5mma<W>(float (&d)[W / 2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, \
uint64_t desc) {                                                \
asm volatile("wgmma.mma_async.sync.aligned.m64n" #W "k16.f32.bf16.bf16 {" P2L##W "}, {%" #A ", %" #B ", %" #C ", %" #D "}, %" #E ", 1, 1, 1, 0;\n" \
: P5C##W : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));                        \
}
P5MMA(8, 4, 5, 6, 7, 8) P5MMA(16, 8, 9, 10, 11, 12) P5MMA(24, 12, 13, 14, 15, 16) P5MMA(32, 16, 17, 18, 19, 20)
P5MMA(40, 20, 21, 22, 23, 24) P5MMA(48, 24, 25, 26, 27, 28) P5MMA(56, 28, 29, 30, 31, 32) P5MMA(64, 32, 33, 34, 35, 36)
P5MMA(72, 36, 37, 38, 39, 40) P5MMA(80, 40, 41, 42, 43, 44) P5MMA(88, 44, 45, 46, 47, 48) P5MMA(96, 48, 49, 50, 51, 52)
P5MMA(104, 52, 53, 54, 55, 56) P5MMA(112, 56, 57, 58, 59, 60) P5MMA(120, 60, 61, 62, 63, 64) P5MMA(128, 64, 65, 66, 67, 68)
__device__ __forceinline__ void p2_rows(const Params& p, Smem& S, const int q0, const int q1) {
const int tid = threadIdx.x;
constexpr int GB = MSM_GATHB;
#pragma unroll 1
for (int cc = tid; cc < HD / 8; cc += NT) {
const int st = cc >> 5, G = cc & 31;
int j = 0;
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
d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) +
(((2 * st + (G >> 4)) * ((cnt + 7) >> 3) + (r >> 3)) * 128 + (G & 15) * 8 + (r & 7));
const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x + (size_t)p2_ent(p)[S.jS[j] + r] * HD + st * 256) +
(8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));
v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));
}
}
}
#pragma unroll
for (int k = 0; k < GB; ++k)
if (d[k]) *d[k] = v[k];
}
}
asm volatile("fence.proxy.async.global;\n" ::: "memory");
CTA_SYNC();
if (tid == 0) {
int jj = 0;
for (int q = q0; q < q1;) {
while (S.jrow[jj + 1] <= q) ++jj;
const int e = min(q1, S.jrow[jj + 1]);
asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.xready + jj), "r"(e - q) : "memory");
q = e;
}
}
}
__device__ __forceinline__ void p2_gather(const Params& p, Smem& S) {
const int R = S.jrow[S.njF];
#pragma unroll 1
for (;;) {
if (threadIdx.x == 0) S.fseq = atomicAdd(p.ctr + 1, 1);
CTA_SYNC();
const int c = S.fseq * P2_GCH;
if (c >= R) break;
p2_rows(p, S, c, min(R, c + P2_GCH));
}
}
__device__ __forceinline__ void p2_cp(uint32_t dst, const void* src, uint32_t by, uint64_t* bar, bool hint) {
if (hint)
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
::"r"(dst), "l"(src), "r"(by), "r"(smem_u32(bar)) L2H_ARG : "memory");
else
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
::"r"(dst), "l"(src), "r"(by), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void p2_dl_wait(Smem& S, const uint32_t n) {
if (!(n & 1u)) mbar_wait(S.bars + (n >> 1) % P2_NS, (n / (2 * P2_NS)) & 1u);
mbar_wait(S.bars + P2_BX + n % P2_NX, (n / P2_NX) & 1u);
}
__device__ __forceinline__ void p2_dl_rel(Smem& S, const uint32_t n) {
mbar_arrive1(S.bars + P2_BX + P2_NX + (n - 1) % P2_NX);
if (!(n & 1u)) mbar_arrive1(S.bars + P2_NS + ((n - 1) >> 1) % P2_NS);
}
__device__ __forceinline__ void p5_dl_wait(Smem& S, const uint32_t n, const uint32_t nx, const bool xw) {
if (!(n & 1u)) mbar_wait(S.bars + (n >> 1) % P2_NS, (n / (2 * P2_NS)) & 1u);
if (xw) mbar_wait(S.bars + P2_BX + nx % P2_NX, (nx / P2_NX) & 1u);
}
__device__ __forceinline__ void p5_dl_rel(Smem& S, const uint32_t n, const uint32_t nx, const bool xr) {
if (xr) mbar_arrive1(S.bars + P2_BX + P2_NX + (nx - 1) % P2_NX);
if (!(n & 1u)) mbar_arrive1(S.bars + P2_NS + ((n - 1) >> 1) % P2_NS);
}
__device__ __forceinline__ uint32_t p5_ld4_ready(const int* a) {
int v0, v1, v2, v3;
asm volatile("ld.relaxed.gpu.global.b32 %0, [%4];\n ld.relaxed.gpu.global.b32 %1, [%4+4];\n"
" ld.relaxed.gpu.global.b32 %2, [%4+8];\n ld.relaxed.gpu.global.b32 %3, [%4+12];\n"
: "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3) : "l"(a) : "memory");
return (uint32_t)(v0 >= NW) | (uint32_t)(v1 >= NW) << 1 | (uint32_t)(v2 >= NW) << 2 | (uint32_t)(v3 >= NW) << 3;
}
__device__ __forceinline__ void p5_w_step(Smem& S, const uint32_t rs, const unsigned char* ws, const int q, const uint32_t n) {
if (!(n & 1u)) {
const uint32_t m = n >> 1, u = m % P2_NS;
if (m >= P2_NS) mbar_wait(S.bars + P2_NS + u, ((m / P2_NS) - 1) & 1);
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.bars + u)), "r"(UNIT_BYTES) : "memory");
p2_cp(rs + u * UNIT_BYTES, ws + (size_t)(q >> 1) * UNIT_BYTES, UNIT_BYTES, S.bars + u, true);
}
}
__device__ __forceinline__ void p5_x_begin(const Params& p, const int pb, const int j, const int npad, const int q0, int& wm) {
if (!pb) {
while (ld_acquire(p.xready + j) < npad) __nanosleep(32);
asm volatile("fence.proxy.async.global;\n" ::: "memory");
}
wm = q0;
}
__device__ __forceinline__ void p5_x_step(const Params& p, Smem& S, const uint32_t rs, const unsigned char* xs, const int pb,
const int j, const int npad, const int q, uint32_t& nx, int& wm) {
const int xb = npad * 256;
const bool np2 = npad <= 64;
if (np2 && (q & 1)) return;
const uint32_t xn = np2 ? 2u : 1u, s = nx % P2_NX;
uint64_t* bar = S.bars + P2_BX + s;
if (nx >= P2_NX) mbar_wait(bar + P2_NX, ((nx / P2_NX) - 1) & 1);
if (pb && q + (int)xn > wm) {
const int qa = q < 28 ? q : 28, o = q - qa;
const int* c = p.doneAs + j * 32 + qa;
int r;
#pragma unroll 1
for (;;) {
const uint32_t m = p5_ld4_ready(c);
r = __ffs(~(m >> o)) - 1;
if (r >= (int)xn) break;
__nanosleep(32);
}
wm = q + r;
asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
asm volatile("fence.proxy.async.global;\n" ::: "memory");
}
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(xb * xn) : "memory");
p2_cp(rs + P2_XO + s * 32768, xs + (size_t)q * xb, xb * xn, bar, false);
++nx;
}
__device__ __forceinline__ const unsigned char* p5_xsrc(const Params& p, const Smem& S, const int pb, const int j) {
return reinterpret_cast<const unsigned char*>((pb ? p.xB : p.xA) + (size_t)S.jrow[j] * HD);
}
__device__ __forceinline__ void p2_producer(const Params& p, Smem& S, uint32_t rs) {
const int nj = S.njF, T1 = nj << 5;
uint32_t n = 0;
#pragma unroll 1
for (int k = 0;; ++k) {
const int t = atomicAdd(p.ctr, 1);
int kh = -1, pb = 0, j = 0, ub = 0;
if (t < 48 * nj) {
kh = 0;
const int tt = t;
pb = tt >= T1;
const int u = pb ? tt - T1 : tt, sh = pb ? 4 : 5;
int lo = 0, hi = SK_NE;
while (hi - lo > 1) { const int m = (lo + hi) >> 1; if ((S.pj[m] << sh) <= u) lo = m; else hi = m; }
const int j0 = S.pj[lo], ntt = S.pj[lo + 1] - j0, lt = u - (j0 << sh);
ub = lt / ntt;
j = j0 + lt - ub * ntt;
}
S.tq[k & 7] = make_int4(kh, pb, j, ub);
mbar_arrive1(S.bars + 2 * P2_NS + (k & 7));
if (kh < 0) return;
const int je = S.jE[j], jx = je >= 32;  // SKEW-STEAL: a stolen expert's units sit in the arena (w[8] / w[9]) at slot je - 32
const unsigned char* ws = (jx ? (pb ? p.wBf : p.wAf) : (pb ? p.wBs : p.wAs)) + (size_t)((((je - 32 * jx) << (pb ? 4 : 5)) + ub) * 16) * UNIT_BYTES;
#pragma unroll 1
for (int q = kh * P2_KH; q < (kh + 1) * P2_KH; ++q, ++n) {
p5_w_step(S, rs, ws, q, n);
}
}
}
__device__ __forceinline__ void p5_xproducer(const Params& p, Smem& S, uint32_t rs) {
uint32_t nx = 0;
int wm = 0;
#pragma unroll 1
for (int k = 0;; ++k) {
mbar_wait(S.bars + 2 * P2_NS + (k & 7), (uint32_t)(k >> 3) & 1u);
const int4 tl = S.tq[k & 7];
if (tl.x < 0) return;
const int pb = tl.y, j = tl.z, npad = (S.jC[j] + 7) & ~7;
const unsigned char* xs = p5_xsrc(p, S, pb, j);
p5_x_begin(p, pb, j, npad, tl.x * P2_KH, wm);
#pragma unroll 1
for (int q = tl.x * P2_KH; q < (tl.x + 1) * P2_KH; ++q) p5_x_step(p, S, rs, xs, pb, j, npad, q, nx, wm);
}
}
__device__ __forceinline__ uint32_t p2_sgp(const uint2 sc, const int js, const uint32_t k16c) {
const uint32_t sw = js < 2 ? sc.x : sc.y, sb = (uint32_t)(js & 1) * 2u;
return __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
}
__device__ __forceinline__ void p2_dq(uint32_t (&R)[4 * P2_GJ], const uint32_t (&cw)[P2_GJ], const uint32_t (&sg)[P2_GJ]) {
#pragma unroll
for (int i = 0; i < P2_GJ; ++i) {
uint32_t r0, r1, r2, r3;
dq4(cw[i], r0, r1, r2, r3);
R[4 * i] = bmul2l(r0, sg[i]); R[4 * i + 1] = bmul2h(r1, sg[i]);
R[4 * i + 2] = bmul2l(r2, sg[i]); R[4 * i + 3] = bmul2h(r3, sg[i]);
}
}
__device__ __forceinline__ uint32_t p2_fold(uint32_t ka, const uint32_t (&R)[4 * P2_GJ]) {
#pragma unroll
for (int i = 0; i < 4 * P2_GJ; ++i) ka ^= R[i];
return ka;
}
#if !MSM_STRICT_Y
#error "PF build: the BF16 ybuf is bitwise only while bf16y rounds (MSM_STRICT_Y 1)"
#endif
__device__ __forceinline__ void p2_epi_y(__nv_bfloat16* yrow, const int cnt, const float gsc, const int r16, const int nt,
const int lane, const float* d4) {
const int n0 = r16 * 16 + (lane >> 2), tok0 = nt * 8 + 2 * (lane & 3);
#pragma unroll
for (int h = 0; h < 2; ++h) {
const int tk = tok0 + h;
if (tk < cnt) {
st_keep_bf16(yrow + ((size_t)tk * HD + n0), __float2bfloat16_rn(d4[h] * gsc));
st_keep_bf16(yrow + ((size_t)tk * HD + n0 + 8), __float2bfloat16_rn(d4[2 + h] * gsc));
}
}
}
__device__ __forceinline__ uint32_t p5_movt(uint32_t a) {
uint32_t d;
asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(d) : "r"(a));
return d;
}
__device__ __forceinline__ uint32_t p5_bf2(float lo, float hi) {
__nv_bfloat162 v;
v.x = __float2bfloat16_rn(lo);
v.y = __float2bfloat16_rn(hi);
return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ void p5_st32(void* a, uint32_t v, bool on) {
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %2, 0;\n @p st.global.L2::cache_hint.b32 [%0], %1, %3;\n}\n"
::"l"(a), "r"(v), "r"((int)on), "l"(0x14F0000000000000ull) : "memory");
}
template <int W>
__device__ __forceinline__ void p5_epi_x(const Params& p, const Smem& S, const int j, const int ub, const int wg, const int wp,
const int lane, const float (&acc)[2][W / 2]) {
const int cnt = S.jC[j], ntt = (cnt + 7) >> 3;
const float gsc = p.gsA[S.jE[j]] * TWO62;
__nv_bfloat16* const xb = p.xB + (size_t)S.jrow[j] * HD;
#pragma unroll
for (int b = 0; b < 2; ++b) {
const int r16 = ub * 16 + (2 * wg + b) * 4 + wp;
#pragma unroll
for (int nt = 0; nt < W / 8; ++nt) {
const float* d4 = acc[b] + 4 * nt;
float v[2];
#pragma unroll
for (int h = 0; h < 2; ++h) {
const float gt = bf16a(d4[h] * gsc), up = bf16a(d4[2 + h] * gsc);
v[h] = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
}
__nv_bfloat162 pr;
pr.x = __float2bfloat16(probe_q(v[0]));
pr.y = __float2bfloat16(probe_q(v[1]));
const uint32_t t = p5_movt(*reinterpret_cast<uint32_t*>(&pr));
p5_st32(xb + (size_t)((((r16 >> 4) * ntt + nt) * 16 + (r16 & 15)) * 64 + 2 * lane), t, nt * 8 + (lane >> 2) < cnt);
}
}
}
template <int W>
__device__ __forceinline__ void p5_epi_y(__nv_bfloat16* yrow, const int cnt, const float gsc, const int ub, const int wg,
const int wp, const int lane, const float (&acc)[2][W / 2],
const uint32_t stg) {
#pragma unroll
for (int b = 0; b < 2; ++b) {
__nv_bfloat16* const yb = yrow + (ub * 16 + (2 * wg + b) * 4 + wp) * 16;
#pragma unroll
for (int c0 = 0; c0 < W / 8; c0 += 4) {
#pragma unroll
for (int s = 0; s < 2; ++s) {
const int n0 = c0 + 2 * s;
if (n0 < W / 8) {
const int i = lane >> 3, row = (2 * s + (i >> 1)) * 8 + (lane & 7);
const uint32_t ad = stg + row * 32 + (((i & 1) ^ ((row >> 2) & 1)) << 4);
const float* d4 = acc[b] + 4 * n0;
const uint32_t r0 = p5_bf2(d4[0] * gsc, d4[1] * gsc), r1 = p5_bf2(d4[2] * gsc, d4[3] * gsc);
if (n0 + 1 < W / 8) {
const uint32_t r2 = p5_bf2(d4[4] * gsc, d4[5] * gsc), r3 = p5_bf2(d4[6] * gsc, d4[7] * gsc);
asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
::"r"(ad), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
} else {
asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};\n" ::"r"(ad), "r"(r0), "r"(r1) : "memory");
}
}
}
__syncwarp();
#pragma unroll
for (int ps = 0; ps < 2; ++ps) {
const int row = ps * 16 + (lane >> 1), hf = lane & 1, tk = c0 * 8 + row;
if (row < (W / 8 - c0 < 4 ? W / 8 - c0 : 4) * 8 && tk < cnt) {
uint4 v;
asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
: "r"(stg + row * 32 + ((hf ^ ((row >> 2) & 1)) << 4)) : "memory");
asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1, %2, %3, %4}, %5;\n" ::"l"(yb + (size_t)tk * HD + hf * 8),
"r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(0x14F0000000000000ull) : "memory");
}
}
__syncwarp();
}
}
}
template <int W>
__device__ __forceinline__ void p2_tile(const Params& p, Smem& S, const unsigned char* ring, uint32_t rs, uint32_t& seq,
uint32_t& sx, int kh, int pb, int j, int ub, int wg, int wp, int lane) {
constexpr bool NP2 = W <= 64;
float acc[2][W / 2];
#pragma unroll
for (int b = 0; b < 2; ++b)
#pragma unroll
for (int i = 0; i < W / 2; ++i) acc[b][i] = 0.f;
constexpr int P2_NB = 2;
uint32_t fa[2][P2_NB][4 * P2_GJ];
uint32_t ka = 0u;
#pragma unroll
for (int u = 0; u < 2; ++u)
#pragma unroll
for (int b = 0; b < P2_NB; ++b)
#pragma unroll
for (int i = 0; i < 4 * P2_GJ; ++i) fa[u][b][i] = 0u;
const uint32_t k16c = 16u + p.zero;
const int q0 = kh * P2_KH;
#pragma unroll 1
for (int q = q0; q < q0 + P2_KH; ++q, ++seq) {
const bool xfirst = !NP2 || !(q & 1);
if (xfirst) ++sx;
p5_dl_wait(S, seq, sx - 1u, xfirst);
const unsigned char* sp = ring + ((seq >> 1) % P2_NS) * UNIT_BYTES + (seq & 1u) * 4096;
const uint64_t xd = wg_desc(rs + P2_XO + ((sx - 1u) % P2_NX) * 32768 + (NP2 && (q & 1) ? (uint32_t)(((S.jC[j] + 7) & ~7) * 256) : 0u), 128, 2048);
uint2 sc[2];
#pragma unroll
for (int b = 0; b < 2; ++b)
sc[b] = *reinterpret_cast<const uint2*>(sp + 8192 - (seq & 1u) * 4096 + (2 * wg + b) * WGS_PIECE + (wp * 32 + lane) * 8);
#pragma unroll
for (int g = 0; g < P2_NG; ++g) {
const int h = (g * P2_GJ) >> 2, j0 = (g * P2_GJ) & 3;
#pragma unroll
for (int c = 0; c < 2 / P2_NB; ++c) {
uint32_t (&R)[P2_NB][4 * P2_GJ] = fa[P2_NB == 1 ? c : (g & 1)];
#pragma unroll
for (int bb = 0; bb < P2_NB; ++bb) {
const int b = P2_NB == 1 ? c : bb;
uint32_t cw[P2_GJ], sg[P2_GJ];
const unsigned char* cp = sp + (2 * wg + b) * WGS_PIECE + ((h * 4 + wp) * 32 + lane) * 16;
{ const uint4 v = *reinterpret_cast<const uint4*>(cp); cw[0] = v.x; cw[1] = v.y; cw[2] = v.z; cw[3] = v.w; }
#pragma unroll
for (int i = 0; i < P2_GJ; ++i) sg[i] = p2_sgp(sc[b], j0 + i, k16c);
p2_dq(R[bb], cw, sg);
}
wg_fence();
#pragma unroll
for (int i = 0; i < P2_GJ; ++i)
#pragma unroll
for (int bb = 0; bb < P2_NB; ++bb)
p5mma<W>(acc[P2_NB == 1 ? c : bb], R[bb][4 * i], R[bb][4 * i + 1], R[bb][4 * i + 2], R[bb][4 * i + 3],
xd + (uint64_t)((g * P2_GJ + i) * 16));
wg_commit();
wg_wait<1>();
#pragma unroll
for (int bb = 0; bb < P2_NB; ++bb) ka = p2_fold(ka, fa[P2_NB == 1 ? (c ^ 1) : ((g & 1) ^ 1)][bb]);
if (g == 0 && c == 0 && q > q0) {
__syncwarp();
if (lane == 0) p5_dl_rel(S, seq, sx - 1u, xfirst);
}
}
}
}
if (p.zero == 0x2B0F4A11u) *reinterpret_cast<volatile uint32_t*>(p.ctr) = ka;
wg_wait<0>();
__syncwarp();
if (lane == 0) p5_dl_rel(S, seq, sx, true);
__nv_bfloat16* const yrow = reinterpret_cast<__nv_bfloat16*>(p.ybuf) + (size_t)S.jS[j] * HD;
const int ycnt = S.jC[j];
const float ygs = p.gsB[S.jE[j]] * TWO62;
const uint32_t stg = rs + P2_NS * P2_SB + (wg * 4 + wp) * 1024;
if (pb) p5_epi_y<W>(yrow, ycnt, ygs, ub, wg, wp, lane, acc, stg);
else p5_epi_x<W>(p, S, j, ub, wg, wp, lane, acc);
if (!pb) {
asm volatile("fence.proxy.async.global;\n" ::: "memory");
__threadfence();
__syncwarp();
if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 32 + ub), "r"(1) : "memory");
}
}
__device__ __forceinline__ void p2_consumer(const Params& p, Smem& S, const unsigned char* ring, uint32_t rs) {
const int lane = threadIdx.x & 31, warp = WARP_IDX(threadIdx.x), wg = warp >> 2, wp = warp & 3;
uint32_t seq = 0;
uint32_t sx = 0;
#pragma unroll 1
for (int k = 0;; ++k) {
mbar_wait(S.bars + 2 * P2_NS + (k & 7), (uint32_t)(k >> 3) & 1u);
const int4 tl = S.tq[k & 7];
if (tl.x < 0) return;
const int n = (S.jC[tl.z] + 7) >> 3;
#define P2T(N_) p2_tile<N_>(p, S, ring, rs, seq, sx, tl.x, tl.y, tl.z, tl.w, wg, wp, lane)
const int b = n - 1;
if (b & 8) {
if (b & 4) { if (b & 2) { if (b & 1) P2T(128); else P2T(120); } else { if (b & 1) P2T(112); else P2T(104); } }
else { if (b & 2) { if (b & 1) P2T(96); else P2T(88); } else { if (b & 1) P2T(80); else P2T(72); } }
} else {
if (b & 4) { if (b & 2) { if (b & 1) P2T(64); else P2T(56); } else { if (b & 1) P2T(48); else P2T(40); } }
else { if (b & 2) { if (b & 1) P2T(32); else P2T(24); } else { if (b & 1) P2T(16); else P2T(8); } }
}
#undef P2T
}
}
constexpr int P2_YL = 2;
__device__ __forceinline__ void p2_ld8(const float* ybuf, const float* wt, const int q, const int ci, float (&v)[8]) {
const float4 u = __ldcg(reinterpret_cast<const float4*>(reinterpret_cast<const __nv_bfloat16*>(ybuf) + (size_t)q * HD) + ci);
const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&u);
const float4 w0 = *reinterpret_cast<const float4*>(wt + ci * 8), w1 = *reinterpret_cast<const float4*>(wt + ci * 8 + 4);
v[0] = __bfloat162float(h[0]) * w0.x; v[1] = __bfloat162float(h[1]) * w0.y;
v[2] = __bfloat162float(h[2]) * w0.z; v[3] = __bfloat162float(h[3]) * w0.w;
v[4] = __bfloat162float(h[4]) * w1.x; v[5] = __bfloat162float(h[5]) * w1.y;
v[6] = __bfloat162float(h[6]) * w1.z; v[7] = __bfloat162float(h[7]) * w1.w;
}
__device__ __forceinline__ void p2_final_w(const int M, __nv_bfloat16* __restrict__ out, const float* __restrict__ topk_w,
const float* ybuf, const short* pos, unsigned char* xb, const int dry,
const __nv_bfloat16* normw) {
const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid), G = gridDim.x * NW;
const float* wt = reinterpret_cast<const float*>(xb);
for (int n = tid; n < HD; n += NT) reinterpret_cast<float*>(xb)[n] = bf16r(MSM_NW_ONE + __bfloat162float(__ldg(normw + n)));
CTA_SYNC();
#pragma unroll 1
for (int tk = blockIdx.x + gridDim.x * warp; tk < M; tk += G) {
int qv[8];
float r[8];
#pragma unroll
for (int sl = 0; sl < 8; ++sl) { qv[sl] = pos[tk * 8 + sl]; r[sl] = 0.f; }
if (tk + G < M) {
#pragma unroll
for (int sl = 0; sl < 8; ++sl) {
const int qn = pos[(tk + G) * 8 + sl];
if (qn >= 0) {
const char* yl = reinterpret_cast<const char*>(ybuf) + (size_t)qn * (P2_YL * 4096) + lane * 128;
#pragma unroll
for (int l = 0; l < P2_YL; ++l) asm volatile("prefetch.global.L2 [%0];\n" ::"l"(yl + l * 4096));
}
}
}
#pragma unroll 1
for (int i = 0; i < HD / 256; ++i) {
#pragma unroll
for (int sl = 0; sl < 8; ++sl)
if (qv[sl] >= 0) {
float v[8];
p2_ld8(ybuf, wt, qv[sl], i * 32 + lane, v);
float ps = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3] + v[4] * v[4] + v[5] * v[5] + v[6] * v[6] + v[7] * v[7];
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o);
r[sl] += ps;
}
}
#pragma unroll
for (int sl = 0; sl < 8; ++sl)
if (qv[sl] >= 0) r[sl] = topk_w[tk * 8 + sl] * rsqrtf(r[sl] * (1.f / HD) + MSM_POST_EPS);
#pragma unroll 1
for (int i = 0; i < HD / 256; ++i) {
float acc[8];
#pragma unroll
for (int k = 0; k < 8; ++k) acc[k] = 0.f;
#pragma unroll
for (int sl = 0; sl < 8; ++sl)
if (qv[sl] >= 0) {
float v[8];
p2_ld8(ybuf, wt, qv[sl], i * 32 + lane, v);
#pragma unroll
for (int k = 0; k < 8; ++k) acc[k] += r[sl] * v[k];
}
uint4 o;
uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
for (int k = 0; k < 4; ++k) {
__nv_bfloat162 v2 = __floats2bfloat162_rn(acc[2 * k], acc[2 * k + 1]);
ow[k] = *reinterpret_cast<uint32_t*>(&v2);
}
if (!dry) *reinterpret_cast<uint4*>(out + (size_t)tk * HD + (i * 32 + lane) * 8) = o;
}
}
}
__device__ __forceinline__ void p2_reset(const Params& p, const int i0, const int G) {
if (i0 < 2) p.ctr[i0] = 0;
for (int i = i0; i < JMAX; i += G) p.xready[i] = 0;
for (int i = i0; i < JMAX * 32; i += G) p.doneAs[i] = 0;
}
__device__ __forceinline__ bool p2_range(Params& p) {
const int m0 = __ldg(p.plan + p.k), m1 = __ldg(p.plan + p.k + 1);
if (m1 <= m0) return false;
if (m1 - m0 > PF_TOK) __trap();
p.x += (size_t)m0 * HD; p.topk_ids += (size_t)m0 * 8; p.topk_w += (size_t)m0 * 8; p.out += (size_t)m0 * HD;
p.M = m1 - m0;
return true;
}
__global__ void __launch_bounds__(P2_FW * 32, 1) moe_front(Params p) {
asm volatile("griddepcontrol.wait;\n" ::: "memory");
if (!p2_range(p)) return;
int (*wc)[SK_NE] = reinterpret_cast<int (*)[SK_NE]>(smem_raw);
const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
const int E = p.M * 8, CH = ((E + P2_FW * 32 - 1) / (P2_FW * 32)) * 32, i0 = warp * CH, i1 = min(E, i0 + CH);
short* const ent = p.posg + PF_ENT;
__shared__ int s_tot;
wc[warp][lane] = 0;
wc[warp][lane + 32] = 0;
__syncwarp();
for (int base = i0; base < i1; base += 32) {
const int i = base + lane;
const int e = (i < i1) ? pf_eid(p, i) : -1;
const unsigned peers = __match_any_sync(0xffffffffu, e);
if (e >= 0 && lane == __ffs(peers) - 1) wc[warp][e] += __popc(peers);
__syncwarp();
}
__syncthreads();
if (warp == 0) {
int ca = 0;
#pragma unroll
for (int h = 0; h < 2; ++h) {
const int e = h * 32 + lane;
int tot = 0;
for (int w = 0; w < P2_FW; ++w) tot += wc[w][e];
int incl = tot;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
int o2 = ca + incl - tot;
ca += __shfl_sync(0xffffffffu, incl, 31);
if (ca > EMAX) __trap();
p.doneA[e] = tot;
for (int w = 0; w < P2_FW; ++w) { const int c = wc[w][e]; wc[w][e] = o2; o2 += c; }
}
if (lane == 31) s_tot = ca;
__syncwarp();
}
__syncthreads();
if (s_tot == 0) return;  // Z1: no local route; nothing reads pos / ent (READSET.md)
for (int base = i0; base < i1; base += 32) {
const int i = base + lane;
const int e = (i < i1) ? pf_eid(p, i) : -1;
const unsigned peers = __match_any_sync(0xffffffffu, e);
if (e >= 0) {
const int q = wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
ent[q] = (short)(i >> 3);
p.posg[i] = (short)q;
} else if (i < i1) {
p.posg[i] = -1;
}
__syncwarp();
if (e >= 0 && lane == __ffs(peers) - 1) wc[warp][e] += __popc(peers);
__syncwarp();
}
}
constexpr int PFT_MULTI_M = 0, PFT_CH = P2_FW * 32, PFT_MAXB = PF_ENT / PFT_CH;
static_assert(PFT_MAXB * PFT_CH == PF_ENT && EMAX % 8 == 0, "PFT: one 1,024-slot chunk per CTA covers a range");
__device__ __forceinline__ int* pft_cnt(const Params& p) { return reinterpret_cast<int*>(p.posg + PF_ENT + EMAX); }
__device__ __forceinline__ bool pft_none(const Params& p) {
return !__syncthreads_or(threadIdx.x < SK_NE && reinterpret_cast<volatile const int*>(p.doneA)[threadIdx.x] != 0);
}
__global__ void __launch_bounds__(P2_FW * 32, 1) moe_front_cnt(Params p) {
asm volatile("griddepcontrol.wait;\n" ::: "memory");
if (!p2_range(p)) return;
__shared__ int wc[P2_FW][SK_NE];
const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid), E = p.M * 8, i = blockIdx.x * PFT_CH + tid;
if (E > (int)gridDim.x * PFT_CH) __trap();
wc[warp][lane] = 0;
wc[warp][lane + 32] = 0;
__syncwarp();
const int e = (i < E) ? pf_eid(p, i) : -1;
const unsigned peers = __match_any_sync(0xffffffffu, e);
if (e >= 0 && lane == __ffs(peers) - 1) wc[warp][e] = __popc(peers);
__syncthreads();
if (warp == 0) {
for (int h = 0; h < 2; ++h) {
int c = 0;
for (int w = 0; w < P2_FW; ++w) c += wc[w][h * 32 + lane];
pft_cnt(p)[blockIdx.x * SK_NE + h * 32 + lane] = c;
}
}
}
__global__ void __launch_bounds__(P2_FW * 32, 1) moe_front_sc(Params p) {
asm volatile("griddepcontrol.wait;\n" ::: "memory");
if (!p2_range(p)) return;
__shared__ int wc[P2_FW][SK_NE], pt[P2_FW][SK_NE], pb[P2_FW][SK_NE];
__shared__ int s_tot;
const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid), E = p.M * 8, b = blockIdx.x;
const int i = b * PFT_CH + tid;
{
const int* cnt = pft_cnt(p);
for (int h = 0; h < 2; ++h) {
const int x = h * 32 + lane;
int t = 0, bf = 0;
for (int bb = warp; bb < (int)gridDim.x; bb += P2_FW) { const int c = cnt[bb * SK_NE + x]; t += c; bf += bb < b ? c : 0; }
pt[warp][x] = t;
pb[warp][x] = bf;
}
}
wc[warp][lane] = 0;
wc[warp][lane + 32] = 0;
__syncwarp();
const int e = (i < E) ? pf_eid(p, i) : -1;
const unsigned peers = __match_any_sync(0xffffffffu, e);
if (e >= 0 && lane == __ffs(peers) - 1) wc[warp][e] = __popc(peers);
__syncthreads();
if (warp == 0) {
int ca = 0;
for (int h = 0; h < 2; ++h) {
const int x = h * 32 + lane;
int tot = 0, bef = 0;
for (int w = 0; w < P2_FW; ++w) { tot += pt[w][x]; bef += pb[w][x]; }
int incl = tot;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
int o2 = ca + incl - tot + bef;
ca += __shfl_sync(0xffffffffu, incl, 31);
if (ca > EMAX) __trap();
if (b == 0) p.doneA[x] = tot;
for (int w = 0; w < P2_FW; ++w) { const int c = wc[w][x]; wc[w][x] = o2; o2 += c; }
}
if (lane == 31) s_tot = ca;
__syncwarp();
}
__syncthreads();
if (s_tot == 0 || i >= E) return;
if (e >= 0) {
const int q = wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
(p.posg + PF_ENT)[q] = (short)(i >> 3);
p.posg[i] = (short)q;
} else {
p.posg[i] = -1;
}
}
__device__ __forceinline__ void pft_zero_out(const int M, __nv_bfloat16* __restrict__ out) {
uint4* o = reinterpret_cast<uint4*>(out);
const size_t n = (size_t)M * (HD / 8), G = (size_t)gridDim.x * blockDim.x;
for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += G) o[i] = make_uint4(0u, 0u, 0u, 0u);
}
template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
Smem& S = *reinterpret_cast<Smem*>(smem_raw);
unsigned char* ring = smem_raw + ((sizeof(Smem) + 127) / 128) * 128;
const uint32_t rs = smem_u32(ring);
const int tid = threadIdx.x;
if (!p2_range(p)) return;
asm volatile("griddepcontrol.wait;\n" ::: "memory");
if (pft_none(p)) return;  // Z2: no job; B's body only bumps ctr[0..1], which moe_final resets
if (tid < NT) {
if (tid == 0) {
for (int k = 0; k < 2 * P2_NS + 8; ++k) mbar_init(S.bars + k, k >= P2_NS && k < 2 * P2_NS ? NW : 1);
for (int k = 0; k < 2 * P2_NX; ++k) mbar_init(S.bars + P2_BX + k, k < P2_NX ? 1 : NW);
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
S.gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
}
route(p, S);
if (tid < 32) {
const int nj = S.njF;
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
p2_gather(p, S);
}
WS_JOIN();
if (tid >= NT) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
if (tid == NT) p2_producer(p, S, rs);
else if (tid == NT + 32) p5_xproducer(p, S, rs);
return;
}
asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
p2_consumer(p, S, ring, rs);
}
__global__ void __launch_bounds__(NT, 1) moe_final(Params p) {
if (!p2_range(p)) return;
asm volatile("griddepcontrol.wait;\n" ::: "memory");
p2_reset(p, blockIdx.x * NT + threadIdx.x, gridDim.x * NT);
if (pft_none(p)) { pft_zero_out(p.M, p.out); return; }  // Z3: every row bf16(0.f) = 0x0000, as B writes it
p2_final_w(p.M, p.out, p.topk_w, p.ybuf, p.posg, smem_raw, 0, p.normw);
}
#else
__device__ __noinline__ void wgs_final(const int M, __nv_bfloat16* __restrict__ out, const float* __restrict__ topk_w,
const float* ybuf, const short* pos, __nv_bfloat16* xbuf, const int dry) {
const int tid = threadIdx.x;
{
static_assert(HD == NT * 8, "8 columns per thread");
float* red = reinterpret_cast<float*>(xbuf);
const int lane = tid & 31, warp = WARP_IDX(tid);
static_assert(1024 + 8 * 2 * NT * 16 <= WGS_NS * UNIT_BYTES + WGS_NX * WGS_XS, "keep area fits the ring");
float4* keep = reinterpret_cast<float4*>(reinterpret_cast<unsigned char*>(xbuf) + 1024);
for (int tk = blockIdx.x; tk < M; tk += gridDim.x) {
int qv[8];
#pragma unroll
for (int sl = 0; sl < 8; ++sl) qv[sl] = pos[tk * 8 + sl];
float ps[8];
#pragma unroll
for (int sl = 0; sl < 8; ++sl) {
ps[sl] = 0.f;
if (qv[sl] >= 0) {
const float4* src = reinterpret_cast<const float4*>(ybuf + (size_t)qv[sl] * HD) + tid * 2;
const float4 a = __ldcg(src), b = __ldcg(src + 1);
keep[(sl * 2) * NT + tid] = a; keep[(sl * 2 + 1) * NT + tid] = b;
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
const float r = topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + MSM_POST_EPS);
const float4 a = keep[(sl * 2) * NT + tid], b = keep[(sl * 2 + 1) * NT + tid];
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
if (!dry) *reinterpret_cast<uint4*>(out + (size_t)tk * HD + tid * 8) = o;
CTA_SYNC();
}
}
}
template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
Smem& S = *reinterpret_cast<Smem*>(smem_raw);
__nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
const int tid = threadIdx.x;
#if MSM_PF
{
const int m0 = __ldg(p.plan + p.k), m1 = __ldg(p.plan + p.k + 1);
if (m1 <= m0) return;
if (m1 - m0 > PF_TOK) __trap();
p.x += (size_t)m0 * HD; p.topk_ids += (size_t)m0 * 8; p.topk_w += (size_t)m0 * 8; p.out += (size_t)m0 * HD;
p.M = m1 - m0;
}
#endif
DBG(0);
asm volatile("griddepcontrol.wait;\n" ::: "memory");
if (tid >= NT) {
if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
return;
}
for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
for (int i = tid; i < (MSM_PRMTSC ? 0 : 256); i += NT) {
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
const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
S.gen = gen;
S.ssp = (gen & 1) ? p.ss1 : p.ss;
}
for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
route(p, S);
__threadfence_block();
asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");
DBG(1);
{
float* other = (S.gen & 1) ? p.ss : p.ss1;
for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
}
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
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
CTA_SYNC();
{
int* bc = p.ctr + 4 + (S.gen & 1);
volatile int* fwf = reinterpret_cast<volatile int*>(reinterpret_cast<unsigned char*>(xbuf) + 1020);
if (tid == 0) {
__threadfence();
const int old = atomicAdd(bc, 1);
if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
*fwf = old < (int)gridDim.x - 1 - MSM_FWARMK;
}
CTA_SYNC();
const bool warm = *fwf != 0;
CTA_SYNC();
#if MSM_PF
if (warm) wgs_final(p.M, p.out, p.topk_w, p.ybuf, pf_pos(p), xbuf, 1);
#else
if (warm) wgs_final(p.M, p.out, p.topk_w, p.ybuf, S.pos, xbuf, 1);
#endif
if (tid == 0) { while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64); }
}
CTA_SYNC();
DBG(4);
{
const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
if (i0 < 2) p.ctr[i0] = 0;
for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;
for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
}
#if MSM_PF
wgs_final(p.M, p.out, p.topk_w, p.ybuf, pf_pos(p), xbuf, 0);
#else
wgs_final(p.M, p.out, p.topk_w, p.ybuf, S.pos, xbuf, 0);
#endif
DBG(5);
}
#endif
#if MSM_PF2
constexpr int SK_THETA = 960, SK_PULLC = 440, SK_MINMV = 64, SK_MAXIT = 64, SK_MAXMV = 64, SK_NRES = 30, SK_NTPRE = 7;
constexpr int SK_NL = 64, SK_FITN = 1, SK_SLOT = SK_NB * 256 + 1, SK_PM = SK_SLOT + 256, SK_CODE = SK_PM + 8;
constexpr int SK_WK = SK_CODE + 128 * SK_NB, SK_SEEN = 2, SK_CNT = SK_SEEN + SK_NL, SK_FIT = SK_CNT + SK_NL * 256;
constexpr int SK_LD = SK_FIT + 256, SK_PST = SK_LD + 256;
__device__ int sk_fit(int* ps, const short* oa, int nl, int* Lm) {
int* cnt = ps + SK_CNT;
int* fk = ps + SK_FIT;
int used[8] = {0, 0, 0, 0, 0, 0, 0, 0}, n = 0;
unsigned long long done = 0;
for (int l = 0; l < nl; ++l) {
for (int r = 0; r < 8; ++r) Lm[l * 8 + r] = 0;
for (int g = 0; g < 256; ++g) Lm[l * 8 + (oa[l * 256 + g] >> 5)] += cnt[l * 256 + g];
}
for (int it = 0; it < 8 * SK_NRES + SK_NL && n < 8 * SK_NRES; ++it) {
int l = -1, h = 0, bx = 0;
for (int q = 0; q < nl; ++q) {
if ((done >> q) & 1) continue;
int t = 0, m = 0;
for (int r = 0; r < 8; ++r) { t += Lm[q * 8 + r]; if (Lm[q * 8 + r] > Lm[q * 8 + m]) m = r; }
if (Lm[q * 8 + m] - t / 8 > bx) { bx = Lm[q * 8 + m] - t / 8; l = q; h = m; }
}
if (l < 0 || bx < SK_MINMV) break;
int e = -1, er = 0, r = -1;
for (int g = 0; g < 256; ++g) if ((oa[l * 256 + g] >> 5) == h && cnt[l * 256 + g] > er) { er = cnt[l * 256 + g]; e = g; }
for (int q = 0; q < 8; ++q) {
if (q == h || used[q] >= SK_NRES) continue;
bool has = false;
for (int k = 0; k < used[q]; ++k) has |= fk[q * 32 + k] == l * 256 + e + 1;
if (!has && (r < 0 || Lm[l * 8 + q] < Lm[l * 8 + r])) r = q;
}
const int amt = r < 0 ? 0 : min(er, (Lm[l * 8 + h] - Lm[l * 8 + r]) / 2);
if (e < 0 || amt < SK_MINMV) { done |= 1ull << l; continue; }
fk[r * 32 + used[r]++] = l * 256 + e + 1;
++n;
cnt[l * 256 + e] -= amt; Lm[l * 8 + h] -= amt; Lm[l * 8 + r] += amt;
}
return n;
}
__device__ int sk_greedy(const unsigned short* suf, const short* rl, int* L, unsigned char* cut, short* slot, int* mv, int T,
int tlo) {
int dead = 0, n = 0;
for (int it = 0; it < SK_MAXIT && n < SK_MAXMV; ++it) {
int h = 0;
for (int r = 1; r < 8; ++r) if (L[r] > L[h]) h = r;
const int need = L[h] - T;
if (need < SK_MINMV) break;
int g = -1, gr = 0;
for (int i = 0; i < 32; ++i) {
const int e = rl[h * 32 + i], v = suf[e * (SK_NB + 1)] - suf[e * (SK_NB + 1) + cut[e]];
if (v > gr) { gr = v; g = e; }
}
if (gr < SK_MINMV) break;
int s = -1, k = -1;
for (int r = 0; r < 8; ++r)
if (r != h && !((dead >> r) & 1))
for (int q = 0; q < 32; ++q) if (slot[r * 32 + q] == g && (s < 0 || L[r] < L[s])) { s = r; k = q; }
if (s < 0 || T - L[s] < SK_MINMV) {
s = -1; k = -1;
for (int r = 0; r < 8; ++r) if (r != h && !((dead >> r) & 1) && (s < 0 || L[r] < L[s])) s = r;
if (s < 0) break;
for (int q = 0; q < 32 && k < 0; ++q) if (slot[s * 32 + q] == g) k = q;
for (int q = tlo; q < 32 && k < 0; ++q) if (slot[s * 32 + q] == -1) k = q;
}
const int pc = (k >= 0 && slot[s * 32 + k] == g) ? 0 : SK_PULLC, cap = T - L[s] - pc;
if (k < 0 || cap < SK_MINMV) { dead |= 1 << s; continue; }
const int want = min(need, min(gr, cap));
const unsigned short* sg = suf + g * (SK_NB + 1);
const int base = sg[cut[g]];
int lo = 0, hi = cut[g];
while (lo < hi) { const int md = (lo + hi) >> 1; if (sg[md] - base <= want) hi = md; else lo = md + 1; }
const int amt = sg[lo] - base;
if (amt < SK_MINMV) { dead |= 1 << s; continue; }
mv[4 * n] = g; mv[4 * n + 1] = lo; mv[4 * n + 2] = cut[g]; mv[4 * n + 3] = s * 32 + k; ++n;
if (pc) slot[s * 32 + k] = (short)g;
L[h] -= amt; L[s] += amt + pc; cut[g] = (unsigned char)lo;
}
return n;
}
__global__ void __launch_bounds__(256) sk_count(const int* __restrict__ gids, const short* __restrict__ oa, int M, int* wk,
int* ps, int li, int nl) {
extern __shared__ unsigned short suf[];
__shared__ int hist[256], L[8], pm[8], mv[4 * SK_MAXMV], Lm[SK_NL * 8], last, nmv, fitted, T;
__shared__ short rl[256], slot[256];
__shared__ unsigned char cut[256];
const int tid = threadIdx.x, tb = (M + SK_NB - 1) / SK_NB, i1 = min(M, (int)(blockIdx.x + 1) * tb) * 8;
const short* own = oa + li * 256;
hist[tid] = 0;
__syncthreads();
for (int i = blockIdx.x * tb * 8 + tid; i < i1; i += 256) if ((unsigned)gids[i] < 256u) atomicAdd(hist + gids[i], 1);
__syncthreads();
wk[blockIdx.x * 256 + tid] = hist[tid];
__threadfence();
__syncthreads();
if (tid == 0) last = atomicAdd(wk + SK_NB * 256, 1) == SK_NB - 1;
__syncthreads();
if (!last) return;
__threadfence();
if (tid < 8) L[tid] = pm[tid] = 0;
if (tid == 0) {
if (ps[0] == 0 && ps[SK_SEEN + li] >= SK_FITN) { sk_fit(ps, oa, nl, Lm); ps[0] = 1; }
fitted = ps[0];
}
__syncthreads();
unsigned short* sg = suf + tid * (SK_NB + 1);
int s = 0;
sg[SK_NB] = 0;
for (int b = SK_NB - 1; b >= 0; --b) { s += __ldcg(wk + b * 256 + tid); sg[b] = (unsigned short)s; }
if (ps[SK_SEEN + li] < SK_FITN) ps[SK_CNT + li * 256 + tid] += s;
const int o = own[tid], tlo = fitted ? SK_NRES : 32 - SK_NTPRE, key = ps[SK_FIT + tid];
rl[o] = (short)tid;
cut[tid] = SK_NB;
atomicAdd(L + (o >> 5), s);
short v = (tid & 31) < tlo ? -2 : -1;
if (fitted && (tid & 31) < SK_NRES && key > 0 && (key - 1) >> 8 == li) v = (short)((key - 1) & 255);
slot[tid] = v;
__syncthreads();
if (tid == 0) {
int t = 0;
for (int r = 0; r < 8; ++r) t += L[r];
T = t / 8 + SK_THETA;
ps[SK_SEEN + li] += 1;
}
__syncthreads();
if (v >= 0 && !ps[SK_LD + tid]) { atomicOr(pm + (tid >> 5), 1 << (tid & 31)); atomicAdd(L + (tid >> 5), SK_PULLC); ps[SK_LD + tid] = 1; }
__syncthreads();
if (tid == 0) { nmv = sk_greedy(suf, rl, L, cut, slot, mv, T, tlo); wk[SK_NB * 256] = 0; }
__syncthreads();
short* code = reinterpret_cast<short*>(wk + SK_CODE) + tid * SK_NB;
for (int b = 0; b < SK_NB; ++b) code[b] = -1;
for (int m = 0; m < nmv; ++m)
if (mv[4 * m] == tid) for (int b = mv[4 * m + 1]; b < mv[4 * m + 2]; ++b) code[b] = (short)mv[4 * m + 3];
wk[SK_SLOT + tid] = slot[tid];
if (slot[tid] >= 0 && (tid & 31) >= tlo) atomicOr(pm + (tid >> 5), 1 << (tid & 31));
__syncthreads();
if (tid < 8) wk[SK_PM + tid] = pm[tid];
}
__global__ void __launch_bounds__(512) sk_apply(const int* __restrict__ gids, const short* __restrict__ oa, int li, int M,
const int* wk, int* lids, const long long* ptr, int me, uint4* r13,
uint4* r2, float* g13, float* g2) {
constexpr size_t P13 = (size_t)UB_A * 16 * UNIT_BYTES / 16, P2 = (size_t)UB_B * 16 * UNIT_BYTES / 16;
const short* own = oa + li * 256;
const int* slot = wk + SK_SLOT + me * 32;
const unsigned pm = (unsigned)wk[SK_PM + me];
const short* code = reinterpret_cast<const short*>(wk + SK_CODE);
const int tb = (M + SK_NB - 1) / SK_NB, t0 = blockIdx.x * blockDim.x + threadIdx.x, G = gridDim.x * blockDim.x;
for (int i = t0; i < M * 8; i += G) {
const int g = gids[i];
if ((unsigned)g >= 256u) { lids[i] = -1; continue; }
const int c = code[g * SK_NB + (i >> 3) / tb], o = own[g];
lids[i] = c < 0 ? ((o >> 5) == me ? (o & 31) : -1) : ((c >> 5) == me ? 32 + (c & 31) : -1);
}
if (t0 < 32 + SK_NSLOT) {
const int e = t0 < 32 ? -1 : slot[t0 - 32], oo = t0 < 32 ? me * 32 + t0 : e >= 0 ? own[e] : 0;
const bool ok = t0 < 32 || e >= 0;
g13[t0] = ok ? reinterpret_cast<const float*>(ptr[(oo >> 5) * 4 + 2])[oo & 31] : 0.f;
g2[t0] = ok ? reinterpret_cast<const float*>(ptr[(oo >> 5) * 4 + 3])[oo & 31] : 0.f;
}
for (int k = 0; k < SK_NSLOT; ++k) {
if (!((pm >> k) & 1)) continue;
const int oo = own[slot[k]];
const uint4* a = reinterpret_cast<const uint4*>(ptr[(oo >> 5) * 4]) + (oo & 31) * P13;
const uint4* b = reinterpret_cast<const uint4*>(ptr[(oo >> 5) * 4 + 1]) + (oo & 31) * P2;
#pragma unroll 4
for (size_t i = t0; i < P13; i += G) r13[k * P13 + i] = a[i];
#pragma unroll 4
for (size_t i = t0; i < P2; i += G) r2[k * P2 + i] = b[i];
}
}
#endif
}
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
static size_t wgs_smem_bytes() {
size_t base = ((sizeof(wgs::Smem) + 127) / 128) * 128;
#if MSM_PF2
return base + (size_t)wgs::P2_NS * wgs::P2_SB + (size_t)wgs::P5_STG;
#endif
return base + (size_t)wgs::WGS_NS * wgs::UNIT_BYTES + (size_t)wgs::WGS_NX * wgs::WGS_XS;
size_t xa = (size_t)MSM_NS * wgs::UNIT_BYTES + (MSM_SKT > 8 ? (size_t)wgs::NW * 8 * wgs::X1P * 2 : 0);
size_t xb = (size_t)wgs::NSF * wgs::UNIT_BYTES + 2 * (size_t)wgs::FT_T * wgs::XP_FT * 2;
return base + (xa > xb ? xa : xb);
}
#if MSM_PF2
void wgs_skew(torch::Tensor gids, torch::Tensor oa, torch::Tensor ptr, torch::Tensor wk, torch::Tensor ps, torch::Tensor lids,
std::vector<torch::Tensor> ring, int64_t me, int64_t li, int64_t nl, int64_t grid) {
const int M = (int)gids.size(0);
TORCH_CHECK(gids.scalar_type() == at::kInt && gids.is_contiguous() && gids.size(1) == 8 && M > wgs::MMAX && M <= 65535 &&
lids.scalar_type() == at::kInt && lids.is_contiguous() && lids.numel() == gids.numel(),
"SKEW-STEAL: gids / lids = int32 [M, 8], 384 < M <= 65535");
TORCH_CHECK(oa.scalar_type() == at::kShort && oa.numel() == wgs::SK_NL * 256 && ptr.scalar_type() == at::kLong &&
ptr.numel() == 32 && wk.scalar_type() == at::kInt && wk.numel() >= wgs::SK_WK && ps.scalar_type() == at::kInt &&
ps.numel() >= wgs::SK_PST && me >= 0 && me < 8 && li >= 0 && li < nl && nl <= wgs::SK_NL,
"SKEW-STEAL: own int16 [64, 256], ptr int64 [8, 4], wk / ps int32, 0 <= layer < nl <= 64");
TORCH_CHECK(ring.size() == 4 && ring[0].numel() >= (int64_t)wgs::SK_NSLOT * wgs::UB_A * 16 * wgs::UNIT_BYTES &&
ring[1].numel() >= (int64_t)wgs::SK_NSLOT * wgs::UB_B * 16 * wgs::UNIT_BYTES &&
ring[2].numel() >= 32 + wgs::SK_NSLOT && ring[3].numel() >= 32 + wgs::SK_NSLOT, "SKEW-STEAL: arena sizes");
cudaStream_t st = at::cuda::getCurrentCUDAStream();
wgs::sk_count<<<wgs::SK_NB, 256, 256 * (wgs::SK_NB + 1) * 2, st>>>((const int*)gids.data_ptr(), (const short*)oa.data_ptr(),
M, (int*)wk.data_ptr(), (int*)ps.data_ptr(), (int)li,
(int)nl);
wgs::sk_apply<<<(unsigned)grid, 512, 0, st>>>((const int*)gids.data_ptr(), (const short*)oa.data_ptr(), (int)li, M,
(const int*)wk.data_ptr(), (int*)lids.data_ptr(),
(const long long*)ptr.data_ptr(), (int)me, (uint4*)ring[0].data_ptr(),
(uint4*)ring[1].data_ptr(), (float*)ring[2].data_ptr(),
(float*)ring[3].data_ptr());
TORCH_CHECK(cudaGetLastError() == cudaSuccess, "SKEW-STEAL: launch failed");
}
#endif
static int g_wgs_pdl = 0;
void wgs_moe_set_pdl(int64_t on) { g_wgs_pdl = on ? 1 : 0; }
#if MSM_PF2
static void wgs_pf_final(const wgs::Params& p, int64_t grid, cudaStream_t st) {
static bool attr = false;
const size_t sm = (size_t)4 * wgs::HD;
if (!attr) {
const cudaError_t ea = cudaFuncSetAttribute(wgs::moe_final, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
TORCH_CHECK(ea == cudaSuccess, "muse_spark_wgs_moe PF: the final pass cannot take ", sm, " B of shared memory: ",
cudaGetErrorString(ea));
attr = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3((unsigned)(grid * wgs::P2_FGM));
cfg.blockDim = dim3(wgs::NT);
cfg.dynamicSmemBytes = sm;
cfg.stream = st;
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = at;
cfg.numAttrs = g_wgs_pdl;
const cudaError_t e = cudaLaunchKernelEx(&cfg, wgs::moe_final, p);
TORCH_CHECK(e == cudaSuccess, "muse_spark_wgs_moe PF: final launch failed: ", cudaGetErrorString(e));
}
#endif
#if MSM_PF
void wgs_moe_run_pf(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
torch::Tensor tw, torch::Tensor out, torch::Tensor plan, int64_t k, int64_t lo, int64_t nloc,
int64_t grid) {
#else
void wgs_moe_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {
#endif
wgs::Params p;
p.wA = (const uint4*)w[0].data_ptr(); p.sA = (const uint4*)w[1].data_ptr(); p.gsA = (const float*)w[2].data_ptr();
p.wB = (const uint4*)w[3].data_ptr(); p.sB = (const uint4*)w[4].data_ptr(); p.gsB = (const float*)w[5].data_ptr();
p.lut = (const uint32_t*)w[6].data_ptr(); p.normw = (const __nv_bfloat16*)w[7].data_ptr();
p.wAf = (const unsigned char*)w[8].data_ptr(); p.wBf = (const unsigned char*)w[9].data_ptr();
p.wAu = (const unsigned char*)w[10].data_ptr(); p.wBu = (const unsigned char*)w[11].data_ptr();
if (w.size() > 13) { p.wAn = (const unsigned char*)w[12].data_ptr(); p.wBn = (const unsigned char*)w[13].data_ptr(); }
else { p.wAn = p.wAf; p.wBn = p.wBf; }
TORCH_CHECK(w.size() > 13, "MSM_WGS needs the WGS weight copies (w[12], w[13])");
#if MSM_PF2
TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)wgs::EMAX + (size_t)wgs::EMAX * wgs::HD / 2 + wgs::JMAX * 32,
"PF3 scratch[1] (ss, BF16 ybuf, doneAs)");
#else
TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)wgs::EMAX + (size_t)wgs::EMAX * wgs::HD + wgs::WGS_FIXF,
"MSM_WGS needs the stream-K fixup area after ybuf (scratch[1])");
#endif
p.wAs = (const unsigned char*)w[12].data_ptr(); p.wBs = (const unsigned char*)w[13].data_ptr();
p.zero = 0;
p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr(); p.topk_w = (const float*)tw.data_ptr();
p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
TORCH_CHECK(((uintptr_t)ids.data_ptr() & 15) == 0 && ids.is_contiguous(), "topk_ids must be 16 B aligned and contiguous");
int* ib = (int*)scratch[0].data_ptr();
p.ctr = ib; p.doneA = ib + 8;
p.ss = (float*)scratch[1].data_ptr();
TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + wgs::EMAX, "scratch[0] needs the second ss copy");
p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
p.ybuf = p.ss + wgs::EMAX;
p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
#if MSM_PF2
TORCH_CHECK((size_t)scratch[2].numel() >= 2 * (size_t)wgs::WGS_XROWS * wgs::HD, "PF2 scratch[2]");
p.xA = p.inter;
#else
TORCH_CHECK((size_t)scratch[2].numel() >= ((size_t)wgs::EMAX + 2 * (size_t)wgs::WGS_XROWS) * wgs::HD,
"MSM_WGS needs xA / xB after inter (scratch[2])");
p.xA = p.inter + (size_t)wgs::EMAX * wgs::HD;
#endif
p.xB = p.xA + (size_t)wgs::WGS_XROWS * wgs::HD;
p.xready = ib + 8 + 512;
#if MSM_PF2
p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)wgs::EMAX * wgs::HD / 2);
#else
p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)wgs::EMAX * wgs::HD + (size_t)2 * wgs::WGS_SLOTS * 4 * wgs::WGS_FIXW) + 2 * wgs::WGS_SLOTS * 4;
#endif
p.out = (__nv_bfloat16*)out.data_ptr();
#if MSM_PF
TORCH_CHECK(p.M > wgs::MMAX, "muse_spark_wgs_moe PF: the whole call (M > ", wgs::MMAX, "), got ", p.M);
TORCH_CHECK(plan.is_cuda() && plan.scalar_type() == at::kInt && plan.is_contiguous() && k >= 0 && k + 1 < plan.numel(),
"muse_spark_wgs_moe PF: plan = int32 [n + 1] on the device, 0 <= k < n");
p.plan = (const int*)plan.data_ptr();
p.k = (int)k;
TORCH_CHECK(scratch.size() > 3 && scratch[3].scalar_type() == at::kShort &&
(size_t)scratch[3].numel() >= (size_t)grid * wgs::PF_ENT, "muse_spark_wgs_moe PF: scratch[3] = int16 [grid * PF_ENT]");
p.posg = (short*)scratch[3].data_ptr();
#if MSM_PF2
TORCH_CHECK((size_t)scratch[3].numel() >= (size_t)grid * (wgs::PF_ENT + wgs::EMAX),
"PF3: scratch[3] = int16 [grid * (PF_ENT + EMAX)] (the pos tables, then the ent tables)");
p.fix = nullptr;
p.fixf = nullptr;
TORCH_CHECK((size_t)scratch[3].numel() >= (size_t)wgs::PF_ENT + wgs::EMAX + 2 * wgs::PFT_MAXB * wgs::SK_NE,
"PFT: scratch[3] holds the front's count table after the ent table");
#endif
p.dbg = nullptr;
#else
p.dbg = scratch.size() > 3 ? (unsigned long long*)scratch[3].data_ptr() : nullptr;
#endif
static bool attr = false;
size_t sm = wgs_smem_bytes();
if (!attr) {
cudaError_t e0 = cudaFuncSetAttribute(wgs::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
cudaError_t e1 = cudaFuncSetAttribute(wgs::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
#if MSM_PF2
TORCH_CHECK(e0 == cudaSuccess && e1 == cudaSuccess, "muse_spark_wgs_moe PF: the kernel cannot take ", sm,
" B of shared memory: ", cudaGetErrorString(e0 != cudaSuccess ? e0 : e1));
#endif
(void)e0; (void)e1;
attr = true;
}
cudaStream_t st = at::cuda::getCurrentCUDAStream();
#if MSM_PF2
if (p.M >= wgs::PFT_MULTI_M) {  // F1: count, then (PDL) prefix + scatter, one 1,024-slot chunk per CTA
const int nb = (int)std::min<int64_t>(wgs::PFT_MAXB, (8 * (int64_t)p.M + wgs::PFT_CH - 1) / wgs::PFT_CH);
cudaLaunchConfig_t fc = {};
fc.gridDim = dim3((unsigned)nb); fc.blockDim = dim3(wgs::PFT_CH); fc.stream = st;
const cudaError_t ec = cudaLaunchKernelEx(&fc, wgs::moe_front_cnt, p);
TORCH_CHECK(ec == cudaSuccess, "PFT: front count launch failed: ", cudaGetErrorString(ec));
cudaLaunchAttribute fa[1];
fa[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
fa[0].val.programmaticStreamSerializationAllowed = 1;
fc.attrs = fa; fc.numAttrs = g_wgs_pdl;
const cudaError_t es = cudaLaunchKernelEx(&fc, wgs::moe_front_sc, p);
TORCH_CHECK(es == cudaSuccess, "PFT: front scatter launch failed: ", cudaGetErrorString(es));
} else {
cudaLaunchConfig_t fc = {};
fc.gridDim = dim3(1); fc.blockDim = dim3(wgs::P2_FW * 32); fc.dynamicSmemBytes = wgs::P2_FW * wgs::SK_NE * 4; fc.stream = st;
const cudaError_t ef = cudaLaunchKernelEx(&fc, wgs::moe_front, p);
TORCH_CHECK(ef == cudaSuccess, "PF4: front launch failed: ", cudaGetErrorString(ef));
}
#endif
if (g_wgs_pdl) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3((unsigned)grid);
cfg.blockDim = dim3(wgs::NTL);
cfg.dynamicSmemBytes = sm;
cfg.stream = st;
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = at;
cfg.numAttrs = 1;
#if MSM_PF2
{
const cudaError_t el = p.M >= MSM_BIGM ? cudaLaunchKernelEx(&cfg, wgs::moe_fused<true>, p)
: cudaLaunchKernelEx(&cfg, wgs::moe_fused<false>, p);
TORCH_CHECK(el == cudaSuccess, "muse_spark_wgs_moe PF: launch failed: ", cudaGetErrorString(el), " (grid ", grid,
", smem ", sm, " B)");
}
#else
if (p.M >= MSM_BIGM) cudaLaunchKernelEx(&cfg, wgs::moe_fused<true>, p);
else cudaLaunchKernelEx(&cfg, wgs::moe_fused<false>, p);
#endif
#if MSM_PF2
wgs_pf_final(p, grid, st);
#endif
return;
}
{
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3((unsigned)grid);
cfg.blockDim = dim3(wgs::NTL);
cfg.dynamicSmemBytes = sm;
cfg.stream = st;
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeCooperative;
at[0].val.cooperative = 1;
cfg.attrs = at;
cfg.numAttrs = 1;
cudaError_t e = p.M >= MSM_BIGM ? cudaLaunchKernelEx(&cfg, wgs::moe_fused<true>, p)
: cudaLaunchKernelEx(&cfg, wgs::moe_fused<false>, p);
TORCH_CHECK(e == cudaSuccess, "muse_spark_wgs_moe: cooperative launch failed: ", cudaGetErrorString(e),
" (grid ", grid, ", smem ", sm, " B)");
#if MSM_PF2
wgs_pf_final(p, grid, st);
#endif
}
}
