// SGLang integration (Open Kernel Challenge 2026, team AkshitPareek): this is rewrite/sb_moe.cu of our
// kernel-track decode-layer submission (ag_kp_moe.cu + the bit-identical OKC_NOFENCE / OKC_BMFR switches), code
// unchanged; only the longest asm operand lines are re-wrapped.
// Built at runtime by python/sglang/kernels/ops/muse_spark_okc/moe_fused.py (torch load_inline, sm_90a).
// Third-party code: this file is vjeux's MoE kernel (okc::moe_fused) from https://github.com/vjeux/okc-2026,
// muse_moe_w4a16.py (v216x). Copyright (c) vjeux. Licensed under the Apache License, Version 2.0
// (http://www.apache.org/licenses/LICENSE-2.0); used here under that license, with attribution.
// Modifications by team AkshitPareek: Params.lo_ptr (the first local expert is read on the device from the
// decode layer's local_start tensor instead of a host integer) and okc_run taking that tensor.
// More modifications by team AkshitPareek (rewrite/mo_patch.py, marked (mo)): OKC_DQ8, an 8-op E2M1 decode
// after lee101/openkernels (Apache-2.0, https://github.com/lee101/openkernels), with its host repack table.
// (bf) team AkshitPareek, rewrite/bf_patch.py: OKC_BF / OKC_BFTRIG, the final pass without the grid barrier
// (per-job arrival counters, launch-alternating flag copies), after the structure of FlashInfer's MonoMoE
// (Apache-2.0, https://github.com/flashinfer-ai/flashinfer csrc/fused_moe/monomoe). Off by default.
// More modifications by team AkshitPareek (rewrite/s5_patch.py, marked (s5)): OKC_S5, lossless 5-bit
// block-scale codes (base + offset per lane group) in the skinny-unit and WGS copies.
// (sx) team AkshitPareek, rewrite/sx_patch.py: OKC_SXEW / SXDX / SXREL, the WGS build's start-up (producers
// start after the stage ranges, the first x stages straight from x, the gather's release off the consumers'
// path). Off by default.
// (m1) team AkshitPareek, rewrite/m1_patch.py: OKC_WSH0 (WS helper = hardware warp 0) and OKC_M1EPI (phase-B
// epilogue statement order), re-implemented after Madhavan113/kerneloptimizer (Apache-2.0). Off by default.
// (hx) team AkshitPareek, rewrite/hx_patch.py apply_tab: OKC_HXTAB selects alternative compiled WGS cost tables
// (the 17..32-token build uses table 1, fit on per-CTA timelines at T=32). Default 0 = the original tables.
// (dk) team AkshitPareek, rewrite/dk_patch.py: OKC_DK1 (32-bit WGS x-descriptor advance), OKC_DK2 (relaxed flag
// polls + one acquire load), OKC_DK3 (WGS scale decode from a nibble-aligned 6-bit scale layout). Off by default.
// (m23) team AkshitPareek, rewrite/m23_patch.py: + dk's OKC_DK1/2/3 switches (all off by default; DK3=2 used on
// the WGS main build). An OKC_FT_T=32 build changes JMAX and the scratch layout: give it its own scratch (NOTES_m23.md).
// (sv6) team AkshitPareek: OKC_MMAX, tokens per launch (default 384). Above 384 the routing tables (eid / ent / pos,
// 5 B per route) move from shared memory to per-CTA global scratch, the stage-range products go 64-bit and doneAs
// grows with JMAX; serving runs a 2048-token WGS build for prefill extends. Off (384) the device code is unchanged.
// muse_moe_w4a16 v2: one persistent kernel: routing prologue, GEMM1+SwiGLU, GEMM2+norm stats, final norm/sum.
#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
#ifndef OKC_DEBUG
#define OKC_DEBUG 0
#endif
#ifndef OKC_NS
#define OKC_NS 4
#endif
#ifndef OKC_FNST
#define OKC_FNST 4
#endif
#ifndef OKC_USE_TMA
#define OKC_USE_TMA 1
#endif
#ifndef OKC_TWOACC
#define OKC_TWOACC 1
#endif
#ifndef OKC_NACC
#define OKC_NACC 2
#endif
#ifndef OKC_BEPI
#define OKC_BEPI 0
#endif
#ifndef OKC_FPF
#define OKC_FPF 4
#endif
#ifndef OKC_RLOAD
#define OKC_RLOAD 1
#endif
#ifndef OKC_SKSC2
#define OKC_SKSC2 0
#endif
#ifndef OKC_FTSC2
#define OKC_FTSC2 0
#endif
#ifndef OKC_F1EARLY
#define OKC_F1EARLY 1
#endif
#ifndef OKC_WGSFINSS
#define OKC_WGSFINSS 1
#endif
#ifndef OKC_DK1
#define OKC_DK1 0
#endif
#ifndef OKC_DK2
#define OKC_DK2 0
#endif
#ifndef OKC_DK3
#define OKC_DK3 0
#endif
#ifndef OKC_KPERM
#define OKC_KPERM 0
// after alygg77/okc-muse-spark-kernels, Apache-2.0; host: ag_kp_host.py; needs DK3 or WGSSC2, GATHB)
#endif
#ifndef OKC_WGSDESC0
#define OKC_WGSDESC0 1
#endif
#ifndef OKC_WGSSC2
#define OKC_WGSSC2 1
#endif
#ifndef OKC_FINCOL
#define OKC_FINCOL 1
#endif
#ifndef OKC_WGMIN
#define OKC_WGMIN 9
#endif
#ifndef OKC_WGALU
#define OKC_WGALU 1
#endif
#ifndef OKC_XPRE
#define OKC_XPRE 1
#endif
#ifndef OKC_PROBE
#define OKC_PROBE 0
#endif
#ifndef OKC_EPI4
#define OKC_EPI4 1
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define FAST1_ARCH 1
#else
#define FAST1_ARCH 0
#endif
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
#ifndef OKC_FCOSTSB
#define OKC_FCOSTSB OKC_FCOST
#endif
#ifndef OKC_DYN
#define OKC_DYN 1
#endif
#ifndef OKC_DYNK
#define OKC_DYNK 4
#endif
#ifndef OKC_TDYN
#define OKC_TDYN 0
#endif
#define SKDYN (OKC_DYN && (!OKC_TINY || OKC_TDYN) && FAST1_ARCH && OKC_USE_TMA && OKC_SKT == 8 && !OKC_XPF && !OKC_NOLOAD)
#ifndef OKC_FT_T
#define OKC_FT_T 64
#endif
#ifndef OKC_MMAX
#define OKC_MMAX 384
#endif
#define OKC_RTG (OKC_MMAX > 384)
#ifndef OKC_SPLIT
#define OKC_SPLIT 0
#endif
#ifndef OKC_DQ8
#define OKC_DQ8 0
#endif
#ifndef OKC_S5
#define OKC_S5 0
#endif
#ifndef OKC_S5B0
#define OKC_S5B0 0x50
#endif
#ifndef OKC_S5SH
#define OKC_S5SH 1
#endif
#ifndef OKC_S5HI
#define OKC_S5HI 0
#endif
#ifndef OKC_S5LD
#define OKC_S5LD 0
#endif
#ifndef OKC_BF
#define OKC_BF 0
#endif
#ifndef OKC_BFLA
#define OKC_BFLA 1
#endif
#ifndef OKC_BFTRIG
#define OKC_BFTRIG 0
#endif
#ifndef OKC_BFWD
#define OKC_BFWD (1 << 22)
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
#ifndef OKC_BIGM
#define OKC_BIGM 64
#endif
#ifndef OKC_XPF2
#define OKC_XPF2 1
#endif
#ifndef OKC_XPF
#define OKC_XPF 0
#endif
#ifndef OKC_CPF
#define OKC_CPF 1
#endif
#ifndef OKC_FATSTATIC
#define OKC_FATSTATIC 1
#endif
#ifndef OKC_FCOST
#define OKC_FCOST 40
#endif
#ifndef OKC_FCOST2
#define OKC_FCOST2 OKC_FCOST
#endif
#ifndef OKC_FCOSTB
#define OKC_FCOSTB 40
#endif
#ifndef OKC_FCOSTB2
#define OKC_FCOSTB2 OKC_FCOSTB
#endif
#ifndef OKC_WS
#define OKC_WS 0
#endif
#ifndef OKC_LAUNCHCHK
#define OKC_LAUNCHCHK 0
#endif
#ifndef OKC_WGSX
#define OKC_WGSX 0
#endif
#ifndef OKC_WGSREL32
#define OKC_WGSREL32 0
#endif
#ifndef OKC_WGS
#define OKC_WGS 0
#endif
#if OKC_BF && !((OKC_WS && OKC_TINY && !OKC_WGS && OKC_FINCOL && OKC_USE_TMA) || (OKC_WGS && OKC_WGSFINSS))
#error "OKC_BF: the WS tiny builds (TINY / TINY2 / MID) and the WGS build with WGSFINSS only"
#endif
#if OKC_WGS && !(OKC_NW == 16 && !OKC_FAST1 && OKC_PRMTSC && !OKC_WS && OKC_FINCOL)
#error "OKC_WGS: 16 warps, PRMT scales, column final pass, no FAST1 / WS"
#endif
#ifndef OKC_FDIV
#define OKC_FDIV 1
#endif
#if OKC_FDIV
#define SILU_DIV(a, b) __fdividef((a), (b))
#else
#define SILU_DIV(a, b) ((a) / (b))
#endif
#ifndef OKC_UWARP
#define OKC_UWARP 1
#endif
#if OKC_UWARP
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
#else
#define WARP_IDX(t) ((t) >> 5)
#endif
#ifndef OKC_BMFR
#define OKC_BMFR 0
#endif
#ifndef OKC_NOFENCE
#define OKC_NOFENCE 0
#endif
#ifndef OKC_DQ7
#define OKC_DQ7 0
#endif
#ifndef OKC_DQIMAD
#define OKC_DQIMAD 1
#endif
#ifndef OKC_PRMTSC
#define OKC_PRMTSC 0
#endif
#ifndef OKC_FINPF
#define OKC_FINPF 0
#endif
#ifndef OKC_XNOLUT
#define OKC_XNOLUT 0
#endif
#ifndef OKC_XNODQ
#define OKC_XNODQ 0
#endif
#ifndef OKC_XNOMMA
#define OKC_XNOMMA 0
#endif
#ifndef OKC_WSNR
#define OKC_WSNR 4
#endif
#if OKC_WS && !(OKC_TINY && OKC_FAST1 && OKC_USE_TMA && OKC_FATSTATIC)
#error "OKC_WS: tiny TMA build with FAST1 only"
#endif
#ifndef OKC_NOLOAD
#define OKC_NOLOAD 0
#endif
#ifndef OKC_NOCOMPUTE
#define OKC_NOCOMPUTE 0
#endif
namespace okc {
#ifndef OKC_L2H
#define OKC_L2H 1
#endif
#if OKC_L2H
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
constexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? 32 : 0);
constexpr int NRB = OKC_WS ? OKC_WSNR : 2;
#ifndef OKC_WSH0
#define OKC_WSH0 0
#endif
#ifndef OKC_M1EPI
#define OKC_M1EPI OKC_WSH0
#endif
#if OKC_WSH0 && !OKC_WS
#error "(m1) OKC_WSH0 needs the WS helper warp"
#endif
#if OKC_WSH0
#define TIDX ((threadIdx.x + NT) % NTL)
#else
#define TIDX threadIdx.x
#endif
#if OKC_WS || OKC_WGS
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
#else
#define CTA_SYNC() __syncthreads()
#endif
constexpr int NCH = 64 / NW;
#ifndef OKC_SKT
#define OKC_SKT 8
#endif
#if OKC_SKT > 8 && OKC_EPI4
#error "OKC_EPI4 assumes single-tile skinny jobs"
#endif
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
constexpr int MMAX = OKC_MMAX, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;
static_assert(EMAX <= 32768, "ent / pos are 16-bit route indices");
static_assert(JMAX <= 512, "doneA [JMAX] and xready [JMAX] sit 512 ints apart in scratch[0]");
static_assert(!OKC_RTG || OKC_WGS, "(sv6) OKC_MMAX > 384 is a WGS-only build");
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
const int* lo_ptr;
int* ctr;
int* doneA;
__nv_bfloat16* inter;
float* ybuf;
float* ss;
float* ss1;
__nv_bfloat16* out;
unsigned long long* dbg;
#if OKC_RTG
unsigned char* rtab;
#endif
};
struct Smem {
uint32_t lut[256];
#if !OKC_WGS
float red[NRB][NW][32][RED_W];
#else
float red[1][1][1][RED_W];
#endif
#if OKC_WS
uint64_t wse[8], wsrf[8], wsre[8];
int wsr[4];
#endif
#if OKC_WGS
uint64_t bars[24];
int wglast[4];
int wcp[JMAX + 1];
int wcpB[JMAX + 1];
int jrow[JMAX + 1];
uint32_t wtot;
uint32_t wtotB;
#else
uint64_t bars[12];
#endif
#if OKC_WGS
int wgr[4];
#endif
int seq, fseq, preissued, preissuedB;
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
int bfl;
#if !OKC_RTG
signed char eid[EMAX];
short ent[EMAX];
short pos[EMAX];
#endif
};
#if OKC_RTG
constexpr size_t RT_STRIDE = (size_t)EMAX * 5;
__device__ __forceinline__ unsigned char* rt_base(unsigned char* rt) { return rt + (size_t)blockIdx.x * RT_STRIDE; }
#define SENT(i) (reinterpret_cast<short*>(rt_base(p.rtab))[i])
#define SPOS(i) (reinterpret_cast<short*>(rt_base(p.rtab) + 2 * (size_t)EMAX)[i])
#define SEID(i) (reinterpret_cast<signed char*>(rt_base(p.rtab) + 4 * (size_t)EMAX)[i])
#else
#define SENT(i) S.ent[i]
#define SPOS(i) S.pos[i]
#define SEID(i) S.eid[i]
#endif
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
__device__ __forceinline__ uint32_t dq_hi(uint32_t q) { return (q & 0x80008000u) | ((q & 0x70007000u) >> 6); }
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
uint32_t b1) {
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
uint4 r;
asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
return r;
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
#define DBG(k) do { if (OKC_DEBUG && TIDX == 0 && p.dbg) p.dbg[blockIdx.x * 8 + (k)] = gtimer(); } while (0)
extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ float* ss_cur();
__device__ __forceinline__ int ld_acquire(const int* p) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
return v;
}
__device__ __forceinline__ bool dk_lt(const int* p, int t) {
#if OKC_DK2 == 2
int v;
asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
if (v < t) return true;
asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
return false;
#elif OKC_DK2
int v;
asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
return v < t || ld_acquire(p) < t;
#else
return ld_acquire(p) < t;
#endif
}
constexpr int BF_GEN = 0, BF_CNT = 4, BF_ERR = 8, BF_DB = 16, BF_SS = ((BF_DB + 2 * JMAX + 3) / 4) * 4;
constexpr int BF_INTS = BF_SS + 2 * EMAX;
__device__ __forceinline__ int* bf_base(const Params& p) { return reinterpret_cast<int*>(p.ss1) + EMAX; }
__device__ __forceinline__ void bf_fail(const Params& p, int code) {
asm volatile("st.relaxed.gpu.global.s32 [%0], %1;\n" ::"l"(bf_base(p) + BF_ERR), "r"(code) : "memory");
asm volatile("membar.gl;\n" ::: "memory");
__trap();
}
__device__ __forceinline__ void bf_wait_ge(const Params& p, const int* c, int target, int code) {
int n = 0;
while (dk_lt(c, target)) {
if (++n > OKC_BFWD) bf_fail(p, code);
__nanosleep(32);
}
}
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
constexpr uint32_t M = 0x81C081C0u;
r0 = q & M;
r1 = __funnelshift_r(q, q, 6) & M;
r2 = __funnelshift_r(q, q, 10) & M;
#if OKC_DQ8
// (mo) DQ8 layout, after lee101/openkernels (Apache-2.0): 7 ALU + 1 IMAD per 8 weights; the masked
r1 = __funnelshift_l(q, q, 10) & M;
r2 = __funnelshift_l(q, q, 13) & M;
r3 = ((q & 0x001B001Bu) * 0x1084u) & M;
return;
#endif
#if OKC_DQ7
r1 = (q * 16u) & M;
r2 = __funnelshift_l(q, q, 10) & M;
r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
return;
#endif
#if OKC_DQIMAD
r3 = ((q * 16u) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);
#else
r3 = (__funnelshift_l(q, q, 4) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);
#endif
}
__device__ __forceinline__ void chunk_mma(uint4 w, uint32_t sg, uint32_t sg8, const uint32_t* b, float* acc) {
const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
for (int st = 0; st < 4; ++st) {
uint32_t r0, r1, r2, r3;
dq4(ww[st], r0, r1, r2, r3);
mma_bf16(acc, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
}
}
__device__ void early_issue(const Params& p, Smem& S);
__device__ void route(const Params& p, Smem& S) {
const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
const int E = p.M * 8;
const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
const int i0 = warp * CH, i1 = min(E, i0 + CH);
if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
#if OKC_RLOAD && OKC_WGS && !OKC_RTG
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
const int v[4] = {ev[k].x - __ldg(p.lo_ptr), ev[k].y - __ldg(p.lo_ptr), ev[k].z - __ldg(p.lo_ptr), ev[k].w - __ldg(p.lo_ptr)};
char4 c;
c.x = (signed char)((v[0] >= 0 && v[0] < p.nloc) ? v[0] : -1);
c.y = (signed char)((v[1] >= 0 && v[1] < p.nloc) ? v[1] : -1);
c.z = (signed char)((v[2] >= 0 && v[2] < p.nloc) ? v[2] : -1);
c.w = (signed char)((v[3] >= 0 && v[3] < p.nloc) ? v[3] : -1);
*reinterpret_cast<char4*>(&SEID(i4 * 4)) = c;
}
}
}
#else
#pragma unroll 8
for (int i = tid; i < E; i += NT) {
int e = __ldg(p.topk_ids + i) - __ldg(p.lo_ptr);
SEID(i) = (signed char)((e >= 0 && e < p.nloc) ? e : -1);
}
#endif
CTA_SYNC();
for (int base = i0; base < i1; base += 32) {
const int i = base + lane;
const int e = (i < i1) ? (int)SEID(i) : -1;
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
#if OKC_SPLIT
static_assert(OKC_TINY, "OKC_SPLIT: skinny-only (tiny-style) build");
const int nfj = 0;
const int nsj = (tot + SK_T - 1) / SK_T;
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
#if !OKC_WGS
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
const int e = (i < i1) ? (int)SEID(i) : -1;
const unsigned peers = __match_any_sync(0xffffffffu, e);
if (e >= 0) {
const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
SENT(q) = (short)i;
SPOS(i) = (short)q;
} else if (i < i1) {
SPOS(i) = -1;
}
__syncwarp();
if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
__syncwarp();
}
CTA_SYNC();
}
template <bool PB>
__device__ __forceinline__ void sk_load_w(const Params& p, int e, int rb, int lane, int warp, uint4 (&w)[NCH], uint4& s) {
const int rbs = PB ? RB_B : RB_A;
const uint4* wb = (PB ? p.wB : p.wA) + ((size_t)(e * rbs + rb) * NW + warp) * (NCH * 32) + lane;
const uint4* sb = (PB ? p.sB : p.sA) + ((size_t)(e * rbs + rb) * NW + warp) * 32 + lane;
#pragma unroll
for (int c = 0; c < NCH; ++c) w[c] = ldg_stream(wb + c * 32);
s = ldg_stream(sb);
}
template <bool PB>
__device__ __forceinline__ void sk_stage_x(const Params& p, const Smem& S, int j, __nv_bfloat16* xs, int nrows) {
const int tid = TIDX;
const int cnt = S.jC[j], st = S.jS[j];
const int tot = nrows * (HD / 8);
#pragma unroll 4
for (int i = tid; i < tot; i += NT) {
int r = i >> 9, c = i & 511;
bool v = r < cnt;
const __nv_bfloat16* src;
if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + c * 8;
else src = p.x + (size_t)(v ? (SENT(st + r) >> 3) : 0) * HD + c * 8;
cp_async16(xs + r * XP_SK + c * 8, src, v);
}
cp_commit();
}
__device__ __forceinline__ float probe_q(float v) {
#if OKC_PROBE
uint32_t b = __float_as_uint(v);
b += 0x7FFFFu + ((b >> 20) & 1u);
return __uint_as_float(b & 0xFFF00000u);
#else
return v;
#endif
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
__device__ __forceinline__ int fat_cost(int cnt) {
int nt = (cnt + 7) >> 3;
int c = 22 + 8 * nt;
return c < 32 ? 32 : c;
}
struct UnitIter {
int j, nj, njF, ubs, rbs, ul, uh;
long long Jc, lo, hi;
__device__ int cost(const Smem& S, int jj) const { return jj < njF ? fat_cost(S.jC[jj]) : 4; }
__device__ int count(int jj) const { return jj < njF ? ubs : rbs; }
__device__ bool seek(const Smem& S) {
while (j < nj && Jc < hi) {
int c = cost(S, j), n = count(j);
long long a = lo - Jc, b = hi - Jc;
int l = a <= 0 ? 0 : (int)min((long long)n, (a + c - 1) / c);
int h = b <= 0 ? 0 : (int)min((long long)n, (b + c - 1) / c);
if (l < h) { ul = l; uh = h; return true; }
Jc += (long long)c * n;
++j;
}
j = nj;
return false;
}
__device__ bool next(const Smem& S, int u, int& jn, int& un) {
if (u + 1 < uh) { jn = j; un = u + 1; return true; }
Jc += (long long)cost(S, j) * count(j);
++j;
if (seek(S)) { jn = j; un = ul; return true; }
return false;
}
};
constexpr int UNIT_CODES = 32768, UNIT_SC = 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;
constexpr int UNIT_G = OKC_S5 ? UNIT_CODES + 3072 : UNIT_BYTES;
#if OKC_S5
#if !OKC_PRMTSC
#error "OKC_S5: needs the PRMT scale range (codes 0x08..0x7E)"
#endif
#if !(OKC_WGS || (OKC_WS && OKC_NW == 8))
#error "OKC_S5: the WS skinny builds (8 warps) or the WGS build only"
#endif
#if defined(OKC_WSDYN) && defined(OKC_WGSDYN) && defined(OKC_WGSMMAN)
#if OKC_WSDYN || OKC_WGSDYN || OKC_WGSMMAN
#error "OKC_S5: not with the board copy's dynamic / mma.sync variants"
#endif
#endif
__device__ __forceinline__ uint32_t s5pair(uint32_t w, int k, uint32_t k16, uint32_t K) {
uint32_t r;
if (k == 0) {
r = (w & 0x001F001Fu) * k16 + K;
} else {
#if OKC_S5SH
r = (k == 1 ? (w & 0x03E003E0u) >> 1 : (w & 0x7C007C00u) >> 6) + K;
#elif OKC_S5HI
unsigned long long r64;
const unsigned long long kk = ((unsigned long long)K << 32) | K;
if (k == 1) asm("mad.wide.u32 %0, %1, %2, %3;\n" : "=l"(r64) : "r"(w & 0x03E003E0u), "n"(0x80000001u), "l"(kk));
else asm("mad.wide.u32 %0, %1, %2, %3;\n" : "=l"(r64) : "r"(w & 0x7C007C00u), "n"(0x04000001u), "l"(kk));
r = (uint32_t)(r64 >> 32);
#else
if (k == 1) asm("mad.hi.u32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(w & 0x03E003E0u), "n"(0x80000001u), "r"(K));
else asm("mad.hi.u32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(w & 0x7C007C00u), "n"(0x04000001u), "r"(K));
#endif
}
return r;
}
constexpr uint32_t S5_K0 = 0x5C005C00u + (uint32_t)OKC_S5B0 * 0x00100010u;
#endif
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#if OKC_PRMTSC
#define SCD(word, b) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * 16u + 0x5C005C00u)
#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)
#endif
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile(
"{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
::"r"(smem_u32(bar)), "r"(parity) : "memory");
#else
asm volatile(
"{\n .reg .pred p;\n WAIT_%=:\n mbarrier.test_wait.parity.shared.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
::"r"(smem_u32(bar)), "r"(parity) : "memory");
#endif
}
template <bool PB>
__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
const int rbs = PB ? RB_B : RB_A;
const int njF = S.njF;
const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
const size_t blk = (size_t)S.jE[j] * rbs + rb;
const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_G;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_G) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_G), "r"(smem_u32(bar)) L2H_ARG : "memory");
#else
for (int i = TIDX; i < UNIT_G / 16; i += NT)
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(slot + i * 16)), "l"(src + i * 16));
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}
template <bool PB>
__device__ __forceinline__ void ring_issue_all(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
if (TIDX == 0) ring_issue<PB>(p, S, v, slot, bar);
#else
ring_issue<PB>(p, S, v, slot, bar);
#endif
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
else row = p.x + (size_t)(SENT(st + r) >> 3) * HD;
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
const __nv_bfloat16* row = PB ? p.inter + (size_t)(st + 8 + r) * ID : p.x + (size_t)(SENT(st + 8 + r) >> 3) * HD;
const uint4* src = reinterpret_cast<const uint4*>(row + warp * 512) + c;
v = PB ? __ldcg(src) : __ldg(src);
}
*reinterpret_cast<uint4*>(x1s + r * X1P + c * 8) = v;
}
__syncwarp();
}
#if SKDYN
template <bool PB>
__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
__nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
const uint32_t k16 = 16u + p.zero;
(void)k16;
const int rbs = PB ? RB_B : RB_A;
const int njF = S.njF;
const int nU = v1 - v0;
const int rsh = PB ? RB_B_LOG : RB_A_LOG;
const int seq0 = seq;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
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
#if OKC_EPI4
const int egg = ((tid >> 5) & 1) * 4 + ((tid & 15) >> 2);
#else
const int egg = (tid & 31) >> 2;
#endif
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
#if OKC_XPF
if (!PB) {
const int va = v + OKC_NS;
if (i + OKC_NS < nU && va / rbs != v / rbs) {
const int ja = njF + va / rbs;
const int ga = lane >> 2, ta = lane & 3;
if (ga < S.jC[ja]) {
const char* row = reinterpret_cast<const char*>(p.x + (size_t)(SENT(S.jS[ja] + ga) >> 3) * HD + warp * 512) + 256 * ta;
asm volatile("prefetch.global.L2 [%0];\n" ::"l"(row));
asm volatile("prefetch.global.L2 [%0];\n" ::"l"(row + 128));
}
}
}
#endif
if (j != curj) {
curj = j;
two = (OKC_SKT > 8) && S.jC[j] > 8;
if (PB) {
if (lane == 0) { while (dk_lt(p.doneA + j, RB_A)) __nanosleep(64); }
__syncwarp();
}
load_x_regs<PB>(p, S, j, lane, warp, x0);
if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
}
const int sl = (seq0 + i) % OKC_NS;
const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);
#if !OKC_NOLOAD
mbar_wait(bars + sl, par);
#else
if (i < OKC_NS) mbar_wait(bars + sl, par);
#endif
const unsigned char* slot = ring + sl * UNIT_BYTES;
#if OKC_NW == 16
const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
#if OKC_NACC == 4
float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#endif
const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#if !OKC_NOCOMPUTE
#pragma unroll
for (int c = 0; c < NCH; ++c) {
const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
#if OKC_SKSC2
const uint32_t sgp = __byte_perm(swd, 0u, (c & 1) ? 0x4342u : 0x4140u) * k16 + 0x5C005C00u;
#define MULG(r) bmul2l((r), sgp)
#define MULG8(r) bmul2h((r), sgp)
#else
const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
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
#if OKC_NACC == 4
mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#elif OKC_TWOACC
mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#else
mma_bf16(acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#endif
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
#endif
#undef MULG
#undef MULG8
#if OKC_NACC == 4
if (!two) {
#pragma unroll
for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
}
#elif OKC_TWOACC
if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }
#endif
float* rd = &S.red[i & 1][warp][lane][0];
*reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
#if OKC_SKT > 8
if (two) *reinterpret_cast<float4*>(rd + 4) = make_float4(acc2[0], acc2[1], acc2[2], acc2[3]);
#endif
CTA_SYNC();
if (tid == 0) {
if (i + OKC_NS < nU) { ring_issue<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
else refill(sl);
}
#if OKC_BEPI
{
const int hw = tid >> 5, h = hw >> 2, tt = hw & 3, gg = (tid >> 2) & 7, q = tid & 3;
const int ln = gg * 4 + tt;
const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
const int ntiles = two ? 2 : 1;
for (int nt = 0; nt < ntiles; ++nt) {
const int kk = nt * 4 + h + ((q & 2) ? 2 : 0);
const int w0 = (q & 1) * 4;
float v = S.red[i & 1][w0][ln][kk] + S.red[i & 1][w0 + 1][ln][kk] + S.red[i & 1][w0 + 2][ln][kk] +
S.red[i & 1][w0 + 3][ln][kk];
v += __shfl_xor_sync(0xffffffffu, v, 1);
const float s1 = __shfl_xor_sync(0xffffffffu, v, 2);
const float s0 = v;
const int tk = nt * 8 + 2 * tt + h;
if (!PB) {
if (q == 0 && tk < cnt) {
const float gsc = p.gsA[ce] * TWO62;
const float gt = s0 * gsc, up = s1 * gsc;
st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
}
} else {
const float gsc = p.gsB[ce] * TWO62;
const int n0 = rb * 16 + gg;
const float v0f = s0 * gsc * (1.f + __bfloat162float(p.normw[n0])), v1f = s1 * gsc * (1.f + __bfloat162float(p.normw[n0 + 8]));
float sq = v0f * v0f + v1f * v1f;
if (q == 0 && tk < cnt) {
st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
}
sq += __shfl_xor_sync(0xffffffffu, sq, 4);
sq += __shfl_xor_sync(0xffffffffu, sq, 8);
sq += __shfl_xor_sync(0xffffffffu, sq, 16);
if (q == 0 && gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
}
}
}
#elif OKC_EPI4
if (tid < 128) {
const int half = (tid >> 4) & 1;
const int o = (tid >> 5) * 16 + (tid & 15);
const int h = o >> 5, ln = o & 31;
const int gg = ln >> 2, tt = ln & 3;
float s0 = 0.f, s1 = 0.f;
#pragma unroll
for (int k = 0; k < NW / 2; ++k) {
const float* q = &S.red[i & 1][half * (NW / 2) + k][ln][0];
s0 += q[h];
s1 += q[2 + h];
}
s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
const int tk = 2 * tt + h;
if (!PB) {
if (half == 0 && tk < cnt) {
const float gsc = p.gsA[ce] * TWO62;
const float gt = s0 * gsc, up = s1 * gsc;
st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
}
} else {
const float gsc = p.gsB[ce] * TWO62;
const int n0 = rb * 16 + gg;
const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
float sq = v0f * v0f + v1f * v1f;
if (half == 0 && tk < cnt) {
st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
}
sq += __shfl_xor_sync(0xffffffffu, sq, 4);
sq += __shfl_xor_sync(0xffffffffu, sq, 8);
if (half == 0 && (tid & 12) == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
}
}
#else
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
#endif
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
#else
template <bool PB>
__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
__nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
const uint32_t k16 = 16u + p.zero;
(void)k16;
const int rbs = PB ? RB_B : RB_A;
const int njF = S.njF;
const int nU = v1 - v0;
if (nU <= 0) return;
const int seq0 = seq;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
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
float nwc0 = 0.f, nwc1 = 0.f;
#if OKC_EPI4
const int egg = ((tid >> 5) & 1) * 4 + ((tid & 15) >> 2);
#else
const int egg = (tid & 31) >> 2;
#endif
if (PB && tid < 128) { const int rbq = v0 % rbs; nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8)); }
for (int i = 0; i < nU; ++i) {
const int v = v0 + i;
const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
float nwn0 = 0.f, nwn1 = 0.f;
if (PB && tid < 128 && i + 1 < nU) {
const int rbq = (v + 1) % rbs;
nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
}
#if OKC_XPF
if (!PB) {
const int va = v + OKC_NS;
if (i + OKC_NS < nU && va / rbs != v / rbs) {
const int ja = njF + va / rbs;
const int ga = lane >> 2, ta = lane & 3;
if (ga < S.jC[ja]) {
const char* row = reinterpret_cast<const char*>(p.x + (size_t)(SENT(S.jS[ja] + ga) >> 3) * HD + warp * 512) + 256 * ta;
asm volatile("prefetch.global.L2 [%0];\n" ::"l"(row));
asm volatile("prefetch.global.L2 [%0];\n" ::"l"(row + 128));
}
}
}
#endif
if (j != curj) {
curj = j;
two = (OKC_SKT > 8) && S.jC[j] > 8;
if (PB) {
if (lane == 0) { while (dk_lt(p.doneA + j, RB_A)) __nanosleep(64); }
__syncwarp();
}
load_x_regs<PB>(p, S, j, lane, warp, x0);
if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
}
const int sl = (seq0 + i) % OKC_NS;
const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);
#if !OKC_NOLOAD
mbar_wait(bars + sl, par);
#else
if (i < OKC_NS) mbar_wait(bars + sl, par);
#endif
const unsigned char* slot = ring + sl * UNIT_BYTES;
#if OKC_NW == 16
const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
#if OKC_NACC == 4
float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#endif
const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#if !OKC_NOCOMPUTE
#pragma unroll
for (int c = 0; c < NCH; ++c) {
const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
#if OKC_SKSC2
const uint32_t sgp = __byte_perm(swd, 0u, (c & 1) ? 0x4342u : 0x4140u) * k16 + 0x5C005C00u;
#define MULG(r) bmul2l((r), sgp)
#define MULG8(r) bmul2h((r), sgp)
#else
const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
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
#if OKC_NACC == 4
mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#elif OKC_TWOACC
mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#else
mma_bf16(acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#endif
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
#endif
#undef MULG
#undef MULG8
#if OKC_NACC == 4
if (!two) {
#pragma unroll
for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
}
#elif OKC_TWOACC
if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }
#endif
float* rd = &S.red[i & 1][warp][lane][0];
*reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
#if OKC_SKT > 8
if (two) *reinterpret_cast<float4*>(rd + 4) = make_float4(acc2[0], acc2[1], acc2[2], acc2[3]);
#endif
CTA_SYNC();
#if !OKC_NOLOAD
if (i + OKC_NS < nU) ring_issue_all<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl);
else if (cpf && i + OKC_NS - nU < nB) {
ring_issue_all<true>(p, S, v0B + (i + OKC_NS - nU), ring + sl * UNIT_BYTES, bars + sl);
++preB;
}
#endif
#if OKC_BEPI
{
const int hw = tid >> 5, h = hw >> 2, tt = hw & 3, gg = (tid >> 2) & 7, q = tid & 3;
const int ln = gg * 4 + tt;
const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
const int ntiles = two ? 2 : 1;
for (int nt = 0; nt < ntiles; ++nt) {
const int kk = nt * 4 + h + ((q & 2) ? 2 : 0);
const int w0 = (q & 1) * 4;
float v = S.red[i & 1][w0][ln][kk] + S.red[i & 1][w0 + 1][ln][kk] + S.red[i & 1][w0 + 2][ln][kk] +
S.red[i & 1][w0 + 3][ln][kk];
v += __shfl_xor_sync(0xffffffffu, v, 1);
const float s1 = __shfl_xor_sync(0xffffffffu, v, 2);
const float s0 = v;
const int tk = nt * 8 + 2 * tt + h;
if (!PB) {
if (q == 0 && tk < cnt) {
const float gsc = p.gsA[ce] * TWO62;
const float gt = s0 * gsc, up = s1 * gsc;
st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
}
} else {
const float gsc = p.gsB[ce] * TWO62;
const int n0 = rb * 16 + gg;
const float v0f = s0 * gsc * (1.f + __bfloat162float(p.normw[n0])), v1f = s1 * gsc * (1.f + __bfloat162float(p.normw[n0 + 8]));
float sq = v0f * v0f + v1f * v1f;
if (q == 0 && tk < cnt) {
st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
}
sq += __shfl_xor_sync(0xffffffffu, sq, 4);
sq += __shfl_xor_sync(0xffffffffu, sq, 8);
sq += __shfl_xor_sync(0xffffffffu, sq, 16);
if (q == 0 && gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
}
}
}
#elif OKC_EPI4
if (tid < 128) {
const int half = (tid >> 4) & 1;
const int o = (tid >> 5) * 16 + (tid & 15);
const int h = o >> 5, ln = o & 31;
const int gg = ln >> 2, tt = ln & 3;
float s0 = 0.f, s1 = 0.f;
#pragma unroll
for (int k = 0; k < NW / 2; ++k) {
const float* q = &S.red[i & 1][half * (NW / 2) + k][ln][0];
s0 += q[h];
s1 += q[2 + h];
}
s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
const int tk = 2 * tt + h;
if (!PB) {
if (half == 0 && tk < cnt) {
const float gsc = p.gsA[ce] * TWO62;
const float gt = s0 * gsc, up = s1 * gsc;
st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
}
} else {
const float gsc = p.gsB[ce] * TWO62;
const int n0 = rb * 16 + gg;
const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
float sq = v0f * v0f + v1f * v1f;
if (half == 0 && tk < cnt) {
st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
}
sq += __shfl_xor_sync(0xffffffffu, sq, 4);
sq += __shfl_xor_sync(0xffffffffu, sq, 8);
if (half == 0 && (tid & 12) == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
}
}
#else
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
#endif
nwc0 = nwn0; nwc1 = nwn1;
}
#if OKC_NOLOAD
seq = seq0 + min(nU, OKC_NS);
#else
seq = seq0 + nU;
#endif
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
#ifndef OKC_NSF
#define OKC_NSF 3
#endif
constexpr int NSF = OKC_NSF;
template <bool PB>
__device__ __forceinline__ void fat_issue(const Params& p, int e, int ub, int ks, unsigned char* slot, uint64_t* bar, bool nat = false) {
const int nub = PB ? UB_B : UB_A;
const unsigned char* src = (nat ? (PB ? p.wBn : p.wAn) : (PB ? p.wBf : p.wAf)) + (((size_t)e * nub + ub) * 16 + ks) * (size_t)UNIT_BYTES;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
if (TIDX == 0) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
}
#else
for (int i = TIDX; i < UNIT_BYTES / 16; i += NT)
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(slot + i * 16)), "l"(src + i * 16));
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}
__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {
return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
__device__ __forceinline__ void wg_pin(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
asm volatile("" : "+r"(a), "+r"(b), "+r"(c), "+r"(d));
}
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ uint64_t dk_lo_add(uint64_t d, uint32_t o) {
uint64_t r;
asm("{\n.reg .b32 lo, hi;\nmov.b64 {lo, hi}, %1;\nadd.u32 lo, lo, %2;\nmov.b64 %0, {lo, hi};\n}\n" : "=l"(r) : "l"(d), "r"(o));
return r;
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
template <int NTT> struct WG;
template <> struct WG<1> {
static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
"{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
: "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
, "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
: "l"(desc));
#endif
}
};
template <> struct WG<2> {
static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
"{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
: "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
, "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
: "l"(desc));
#endif
}
};
template <> struct WG<3> {
static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
: "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])
, "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
: "l"(desc));
#endif
}
};
template <> struct WG<4> {
static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
: "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])
, "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
: "l"(desc));
#endif
}
};
template <> struct WG<5> {
static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
: "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])
, "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
: "l"(desc));
#endif
}
};
template <> struct WG<6> {
static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
: "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]),
"+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]),
"+f"(acc[5][2]), "+f"(acc[5][3])
, "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
: "l"(desc));
#endif
}
};
template <> struct WG<7> {
static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
: "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]),
"+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]),
"+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])
, "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
: "l"(desc));
#endif
}
};
template <> struct WG<8> {
static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
: "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]),
"+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]),
"+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])
, "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
: "l"(desc));
#endif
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
#if OKC_WGALU
const uint32_t K92 = 0x6D806D80u;
const uint32_t p0 = bmul2(bmul2((__byte_perm(sc0.x, sc0.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
const uint32_t p1 = bmul2(bmul2((__byte_perm(sc1.x, sc1.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
#if OKC_FTSC2
#define FMG0(r) bmul2l((r), p0)
#define FMG80(r) bmul2h((r), p0)
#define FMG1(r) bmul2l((r), p1)
#define FMG81(r) bmul2h((r), p1)
#else
const uint32_t sg0 = __byte_perm(p0, p0, 0x1010u), sg80 = __byte_perm(p0, p0, 0x3232u);
const uint32_t sg1 = __byte_perm(p1, p1, 0x1010u), sg81 = __byte_perm(p1, p1, 0x3232u);
#define FMG0(r) bmul2((r), sg0)
#define FMG80(r) bmul2((r), sg80)
#define FMG1(r) bmul2((r), sg1)
#define FMG81(r) bmul2((r), sg81)
#endif
#else
const uint32_t sg0 = S.lut[(sc0.x >> (8 * st)) & 0xff], sg80 = S.lut[(sc0.y >> (8 * st)) & 0xff];
const uint32_t sg1 = S.lut[(sc1.x >> (8 * st)) & 0xff], sg81 = S.lut[(sc1.y >> (8 * st)) & 0xff];
#define FMG0(r) bmul2((r), sg0)
#define FMG80(r) bmul2((r), sg80)
#define FMG1(r) bmul2((r), sg1)
#define FMG81(r) bmul2((r), sg81)
#endif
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
#if OKC_NW == 8
const uint32_t sw1 = (cc < 2 ? sc1.x : sc1.y) >> sh;
#endif
const uint32_t sg0 = S.lut[sw0 & 0xff], sg80 = S.lut[(sw0 >> 8) & 0xff];
#if OKC_NW == 8
const uint32_t sg1 = S.lut[sw1 & 0xff], sg81 = S.lut[(sw1 >> 8) & 0xff];
#endif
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
const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
const int g = lane >> 2, t = lane & 3;
int* ctr = p.ctr + (PB ? 1 : 0);
unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
uint64_t* fb = S.bars + 5;
__nv_bfloat16* xs0 = reinterpret_cast<__nv_bfloat16*>(ring + NSF * UNIT_BYTES);
constexpr int NKS = HD / KS;
#if OKC_FATSTATIC
int u = blockIdx.x;
(void)ctr;
#else
if (tid == 0) S.unit = atomicAdd(ctr, 1);
CTA_SYNC();
int u = S.unit;
CTA_SYNC();
#endif
if (u >= nF) return;
constexpr int UBS = PB ? UB_B : UB_A;
(void)ubs;
auto job_of = [&](int uu, int& j, int& ub) { const int jq = uu / UBS; ub = uu - jq * UBS; j = S.forder[jq]; };
auto wait_A = [&](int j) {
if (PB) {
if (tid == 0) { while (dk_lt(p.doneA + j, UB_A)) __nanosleep(64); }
CTA_SYNC();
}
};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
auto is_nat = [&](int j) { return BIG && OKC_WGMIN <= 8 && ((S.jC[j] + 7) >> 3) >= OKC_WGMIN; };
#else
auto is_nat = [&](int j) { (void)j; return false; };
#endif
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
else src = p.x + (size_t)(v ? (SENT(st + r) >> 3) : 0) * HD + ks * KS + ch * 8;
cp_async16(reinterpret_cast<__nv_bfloat16*>(xsb + (ch >> 3) * 8192 + r * 128 + (((ch & 7) ^ (r & 7)) << 4)), src, v);
}
} else {
for (int i = tid; i < per; i += NT) {
int r = i / (KS / 8), c = i - r * (KS / 8);
bool v = r < cnt;
const __nv_bfloat16* src;
if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + c * 8;
else src = p.x + (size_t)(v ? (SENT(st + r) >> 3) : 0) * HD + ks * KS + c * 8;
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
else xsrc[k] = p.x + (size_t)(v ? (SENT(st + r) >> 3) : 0) * HD + c * 8;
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
int f = S.fseq;
int xq = 0;
int j, ub;
job_of(u, j, ub);
#pragma unroll
for (int k = 0; k < NSF; ++k) fat_issue<PB>(p, S.jE[j], ub, k, ring + ((f + k) % NSF) * UNIT_BYTES, fb + (f + k) % NSF, is_nat(j));
wait_A(j);
if (OKC_XPRE) { prep_x(j); stage_xp(0, 0); } else stage_x(j, 0, 0);
while (true) {
#if OKC_FATSTATIC
const int un = u + gridDim.x;
#else
if (tid == 0) S.unit_next = atomicAdd(ctr, 1);
CTA_SYNC();
const int un = S.unit_next;
#endif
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
if (nat) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
if (tid == 0) S.fseq = f;
CTA_SYNC();
}
template <bool PB>
__device__ __noinline__ void fat_stream_ni(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
fat_stream<PB, false>(p, S, xbuf, nF, ubs);
}
__device__ void early_issue(const Params& p, Smem& S) {
#if FAST1_ON || OKC_WGS
return;
#endif
if (OKC_FATSTATIC && S.njF > 0) {
if (TIDX == 0) S.preissued = 0;
return;
}
const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);
const float rG = __fdividef(1.f, (float)gridDim.x);
const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
const int n = min(OKC_EARLYN, v1 - v0);
if (TIDX == NT - 32) {
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }
S.preissued = n > 0 ? n : 0;
}
#else
const int n = min(OKC_NS, v1 - v0);
for (int i = 0; i < n; ++i) ring_issue_all<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i);
if (TIDX == 0) S.preissued = n > 0 ? n : 0;
#endif
}
#if OKC_WS
#ifndef OKC_WSBL
#define OKC_WSBL 0
#endif
#ifndef OKC_WSBLK
#define OKC_WSBLK 1
#endif
static_assert(!OKC_WS || !OKC_WSBL || OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");
#ifndef OKC_WSB
#define OKC_WSB 0
#endif
#ifndef OKC_WSRF
#define OKC_WSRF 0
#endif
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);
template <bool PB>
__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {
const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
const uint32_t k16 = 16u + p.zero;
(void)k16;
const int rbs = PB ? RB_B : RB_A;
const int njF = S.njF;
const int nU = v1 - v0;
const int seq0 = seq;
uint4 x0[2 * NCH];
int curj = -1;
#if OKC_WSB && OKC_WSBL
float lgs = 0.f;
uint32_t lnw0 = 0u, lnw1 = 0u;
#endif
for (int i = 0; i < nU; ++i) {
const int v = v0 + i;
const int j = njF + v / rbs;
#if OKC_WSB && OKC_WSBL == 2
if (PB && warp < OKC_WSBLK && i == nU - 1 - warp) {
const int rbl = v - (v / RB_B) * RB_B, n0l = rbl * 16 + (lane >> 2);
lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);
lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);
}
#endif
if (j != curj) {
curj = j;
if (PB) {
if (lane == 0) { while (dk_lt(p.doneA + j, RB_A)) __nanosleep(64); }
__syncwarp();
}
load_x_regs<PB>(p, S, j, lane, warp, x0);
}
const int q = seq0 + i;
const int sl = q % OKC_NS;
#if OKC_NOLOAD
if (q < OKC_NS)
#endif
mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1));
const unsigned char* slot = ring + sl * UNIT_BYTES;
#if OKC_S5
const uint2 s5a = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + warp * 384 + lane * 8);
const uint32_t s5c = *reinterpret_cast<const uint32_t*>(slot + UNIT_CODES + warp * 384 + 256 + lane * 4);
const uint32_t s5K = s5pair(s5c, 2, k16, S5_K0);
#elif OKC_NW == 16
const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
#if OKC_NACC == 4
float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#endif
#pragma unroll
for (int c = 0; c < NCH; ++c) {
const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_S5
const uint32_t sgp = s5pair(c < 3 ? s5a.x : c < 6 ? s5a.y : s5c, c % 3, k16, s5K);
#define S5MG(r) bmul2l((r), sgp)
#define S5MG8(r) bmul2h((r), sgp)
#elif OKC_PRMTSC
const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#else
const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
#if OKC_XNOLUT
const uint32_t sg = 0x3F803F80u ^ (sw & 1), sg8 = 0x3F803F80u ^ (sw & 2);
#else
const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#endif
#endif
#if !OKC_S5
#define S5MG(r) bmul2((r), sg)
#define S5MG8(r) bmul2((r), sg8)
#endif
const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
#pragma unroll
for (int st = 0; st < 4; ++st) {
uint32_t r0, r1, r2, r3;
#if OKC_XNODQ
r0 = ww[st]; r1 = ww[st] >> 1; r2 = ww[st] >> 2; r3 = ww[st] >> 3;
#else
dq4(ww[st], r0, r1, r2, r3);
#endif
#if OKC_XNOMMA
float* aa = (st & 1) ? acc2 : acc;
aa[0] += __uint_as_float(S5MG(r0) ^ b[2 * st]); aa[1] += __uint_as_float(S5MG8(r1) ^ b[2 * st + 1]);
aa[2] += __uint_as_float(S5MG(r2)); aa[3] += __uint_as_float(S5MG8(r3));
#elif OKC_NACC == 4
mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, S5MG(r0), S5MG8(r1), S5MG(r2), S5MG8(r3), b[2 * st], b[2 * st + 1]);
#else
mma_bf16((st & 1) ? acc2 : acc, S5MG(r0), S5MG8(r1), S5MG(r2), S5MG8(r3), b[2 * st], b[2 * st + 1]);
#endif
}
}
#undef S5MG
#undef S5MG8
#if OKC_NACC == 4 && !OKC_XNOMMA
#pragma unroll
for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
#else
acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3];
#endif
#if OKC_WSB
const int bb = q % NRB;
mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));
*reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
CTA_SYNC();
if (tid == 0) {
const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);
if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);
}
#else
__syncwarp();
if (lane == 0) mbar_arrive1(S.wse + sl);
#if OKC_WSRF
if (warp == 0 && lane == 0) {
const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
if (q + OKC_NS < N) { mbar_wait(S.wse + sl, (uint32_t)((q / OKC_NS) & 1)); ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring); }
}
#endif
const int bb = q % NRB;
mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));
*reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
__syncwarp();
if (lane == 0) mbar_arrive1(S.wsrf + bb);
#endif
}
#if OKC_WSB && OKC_WSBL
if (PB && warp < OKC_WSBLK && warp < nU) {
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
#if OKC_WSBL == 2
const float gsc = lgs * TWO62;
const float nw0 = 1.f + __uint_as_float(lnw0 << 16), nw1 = 1.f + __uint_as_float(lnw1 << 16);
#else
(void)lgs; (void)lnw0; (void)lnw1;
const float gsc = p.gsB[ce] * TWO62;
const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#endif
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
#endif
seq = seq0 + nU;
}
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {
const int sl = q % OKC_NS;
if (q < nA) ring_issue<false>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);
else ring_issue<true>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);
}
__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {
const int lane = TIDX & 31;
WS_JOIN();
const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
const int nA = a1 - a0, N = nA + (b1 - b0);
const int njF = S.njF;
if (lane == 0)
for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
const int gg = lane >> 2, tt = lane & 3;
const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, b1 - b0) : N;
for (int q = 0; q < Nh; ++q) {
#if !OKC_NOLOAD
if (!OKC_WSRF && !OKC_WSB && lane == 0 && q + OKC_NS < N) {
mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));
ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);
}
#endif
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
if (lane == 0) mbar_arrive1(S.wsre + bb);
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
if (q == nA - 1) {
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
#if OKC_M1EPI
const int n0 = rb * 16 + gg;
const float gsc = p.gsB[ce] * TWO62;
#else
const float gsc = p.gsB[ce] * TWO62;
const int n0 = rb * 16 + gg;
#endif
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
WS_JOIN();
}
#endif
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
#if OKC_WGS
#ifndef OKC_WGSNX
#define OKC_WGSNX 3
#endif
constexpr int WGS_NS = 3;
constexpr int WGS_NX = OKC_WGSNX;
constexpr int WGS_NT = FT_T / 8;
constexpr int WGS_PIECE = 9216;
constexpr int WGS_PIECE_G = OKC_S5 ? 8192 + 768 : WGS_PIECE;
constexpr int WGS_XS = WGS_NT * 4096;
constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;
static_assert(BX_E + WGS_NX <= 24, "WGS barriers");
constexpr int WGS_SLOTS = 160;
constexpr int WGS_FIXW = WGS_NT * 512;
constexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + (JMAX > 136 ? JMAX : 136) * 16;
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
}
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;
}
#ifndef OKC_HXTAB
#define OKC_HXTAB 0
#endif
#if OKC_HXTAB == 1 && !defined(OKC_WGSA)
#define OKC_WGSA 111, 142, 142, 186, 186, 186, 200, 207
#define OKC_WGSB 98, 117, 128, 154, 154, 154, 156, 174
#endif
#ifndef OKC_WGSA
#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207
#endif
#ifndef OKC_WGSB
#define OKC_WGSB 100, 104, 115, 123, 132, 144, 156, 174
#endif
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
#ifndef OKC_WGSPROF
#define OKC_WGSPROF 0
#endif
#ifndef OKC_WGSREORD
#define OKC_WGSREORD 1
#endif
#ifndef OKC_GATHB
#define OKC_GATHB 8
#endif
#ifndef OKC_WGSPR
#define OKC_WGSPR 1
#endif
#ifndef OKC_WGSDFIN
#define OKC_WGSDFIN 2
#endif
#ifndef OKC_WGSFCI
#define OKC_WGSFCI 3
#endif
#ifndef OKC_WGSGS
#define OKC_WGSGS 2
#endif
#ifndef OKC_WGSFIT
#define OKC_WGSFIT 0
#endif
#ifndef OKC_HZ0
#define OKC_HZ0 0
#endif
#ifndef OKC_WGSDBG
#define OKC_WGSDBG 0
#endif
__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {
#if OKC_WGSDBG
uint32_t ok = 0;
for (long long it = 0; it < (1ll << 22); ++it) {
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
if (ok) return;
}
printf("WGS hang: block %d thread %d tag %d parity %u\n", (int)blockIdx.x, (int)TIDX, tag, parity);
__trap();
#else
(void)tag;
mbar_wait(bar, parity);
#endif
}
template <int NTT> struct WGSMMA;
template <> struct WGSMMA<1> {
static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\n"
: "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
}
static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n"
: "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
}
};
template <> struct WGSMMA<2> {
static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\n"
: "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
}
static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n"
: "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
}
};
template <> struct WGSMMA<3> {
static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\n"
: "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
}
static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\n"
: "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
}
};
template <> struct WGSMMA<4> {
static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\n"
: "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
}
static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
: "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
}
};
template <> struct WGSMMA<5> {
static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\n"
: "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
}
static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\n"
: "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
}
};
template <> struct WGSMMA<6> {
static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\n"
: "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]),
"=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]),
"=f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
}
static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
: "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
"+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]),
"+f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
}
};
template <> struct WGSMMA<7> {
static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\n"
: "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]),
"=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]),
"=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
}
static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\n"
: "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
"+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
"+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
}
};
template <> struct WGSMMA<8> {
static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n"
: "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]),
"=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]),
"=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
}
static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
: "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
"+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
"+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
}
};
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
const int ue = ((g1 - 1) >> 4) << 4;
return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
__device__ void wgs_ranges(const Params& p, Smem& S);
#ifndef OKC_SXEW
#define OKC_SXEW 0
#endif
#ifndef OKC_SXDX
#define OKC_SXDX 0
#endif
#ifndef OKC_SXREL
#define OKC_SXREL 0
#endif
#ifndef OKC_SXDBG
#define OKC_SXDBG 0
#endif
#ifndef OKC_SXWR
#define OKC_SXWR 0
#endif
#ifndef OKC_SXEWK
#define OKC_SXEWK 3
#endif
#ifndef OKC_SXGJ
#define OKC_SXGJ 0
#endif
#ifndef OKC_SXW0F
#define OKC_SXW0F 0
#endif
#ifndef OKC_SXPF
#define OKC_SXPF 0
#endif
#ifndef OKC_SXWARM
#define OKC_SXWARM 0
#endif
#if OKC_SXWR && !(OKC_WGS && OKC_WGSPR)
#error "(sx) OKC_SXWR needs the WGS build with OKC_WGSPR"
#endif
#define SXT2(k) do { if (OKC_DEBUG && OKC_SXDBG && p.dbg) p.dbg[(2 * gridDim.x + blockIdx.x) * 8 + (k)] = gtimer(); } while (0)
__device__ void sx_ranges_warp(Smem& S);
#if (OKC_SXEW && !(OKC_WGS && OKC_WGSPR)) || ((OKC_SXDX || OKC_SXREL) && !OKC_SXEW) || OKC_SXDX < 0 || OKC_SXDX > 3
#error "(sx) OKC_SXEW needs the WGS build with OKC_WGSPR; OKC_SXDX (0..3) / OKC_SXREL need OKC_SXEW"
#endif
#define SXT(k) do { if (OKC_DEBUG && OKC_SXDBG && p.dbg) p.dbg[(gridDim.x + blockIdx.x) * 8 + (k)] = gtimer(); } while (0)
#if OKC_SXEW
__device__ __forceinline__ int sx_direct(const Params& p, Smem& S, unsigned char* xring) {
#if OKC_SXDX
const int lane = TIDX & 31;
const int g0 = S.wgr[0], g1 = S.wgr[1], sp = wgs_split(0, g0, g1);
const int nd = (int)gridDim.x * OKC_SXDX < 512 ? min(OKC_SXDX, g1 - g0) : 0;
#pragma unroll 1
for (int i = 0, gs = sp; i < nd; ++i, ++gs) {
if (gs == g1) gs = g0;
const int j = gs >> 9, st = gs & 15;
const int cnt = S.jC[j], jst = S.jS[j];
const uint32_t slot = smem_u32(xring + i * WGS_XS) + (uint32_t)lane * 128u;
const __nv_bfloat16* src = p.x + st * 256 + lane * 8;
#pragma unroll 4
for (int r = 0; r < cnt; ++r) {
const int tok = SENT(jst + r) >> 3;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
::"r"(slot + (uint32_t)(((r >> 3) * 32 * 8 + (r & 7)) * 16)), "l"(src + (size_t)tok * HD) : "memory");
}
}
asm volatile("cp.async.wait_all;\n" ::: "memory");
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
__syncwarp();
if (lane == 0) {
for (int i = 0; i < nd; ++i) mbar_arrive1(S.bars + BX_F + i);
SXT(2);
}
return nd;
#else
(void)p; (void)S; (void)xring;
return 0;
#endif
}
#endif
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
#if OKC_SXEW
asm volatile("bar.sync 9, 64;\n" ::: "memory");
#else
WS_JOIN();
#endif
#if OKC_SXEW && OKC_SXEWK < 3
bool gated = false;
#else
if ((TIDX & 31) != 0) return;
#endif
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
#if OKC_SXEW && OKC_SXEWK < 3
if (n == OKC_SXEWK && !gated) {
__syncwarp();
asm volatile("bar.sync 12, %0;\n" ::"n"(NT + 32) : "memory");
gated = true;
}
if ((TIDX & 31) != 0) continue;
#endif
#if OKC_SXW0F
if (n == OKC_SXW0F) mbar_wait(S.bars + BW_F, 0);
#endif
if (n >= WGS_NS) {
wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
if (n == WGS_NS) SXT(5);
}
uint64_t* bar = S.bars + BW_F + ws;
const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_G;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_G) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_G), "r"(smem_u32(bar)) L2H_ARG : "memory");
if (n == 0) SXT(4);
if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
}
}
#if OKC_SXEW && OKC_SXEWK < 3
if (!gated) {
__syncwarp();
asm volatile("bar.sync 12, %0;\n" ::"n"(NT + 32) : "memory");
}
#endif
}
constexpr int WGS_XROWS = EMAX + 8 * JMAX;
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
#if OKC_WGSPR
#if OKC_SXWARM
{
Smem& F = *reinterpret_cast<Smem*>(ring + 32768);
if ((TIDX & 31) == 0) { F.njF = 0; F.njS = 1; F.jC[0] = 64; }
__syncwarp();
}
#pragma unroll 1
for (int pass = 0; pass < 2; ++pass) {
if (pass) {
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
asm volatile("griddepcontrol.wait;\n" ::: "memory");
asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
}
Smem& T = pass ? S : *reinterpret_cast<Smem*>(ring + 32768);
#if OKC_SXWR
sx_ranges_warp(T);
#else
if ((TIDX & 31) == 0) wgs_ranges(p, T);
__syncwarp();
#endif
}
if ((TIDX & 31) == 0) SXT2(3);
#else
asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
if ((TIDX & 31) == 0) SXT2(2);
#if OKC_SXWR
sx_ranges_warp(S);
#else
if ((TIDX & 31) == 0) wgs_ranges(p, S);
__syncwarp();
#endif
if ((TIDX & 31) == 0) SXT2(3);
#endif
#endif
#if OKC_SXPF
if ((TIDX & 31) < OKC_SXPF) {
const int g0 = S.wgr[0], g1 = S.wgr[1], i = TIDX & 31;
if (i < g1 - g0) {
int gs = wgs_split(0, g0, g1) + i;
if (gs >= g1) gs = g0 + (gs - g1);
const int u = gs >> 4, j = u >> 5;
const unsigned char* src = p.wAs + ((size_t)(((S.jE[j] << 5) + (u & 31)) * 16 + (gs & 15))) * (size_t)UNIT_G;
asm volatile("prefetch.global.L2 [%0];\n" ::"l"(src));
}
}
__syncwarp();
#endif
#if OKC_SXEW
if ((TIDX & 31) == 0) SXT(1);
asm volatile("bar.arrive 9, 64;\n" ::: "memory");
asm volatile("bar.arrive 10, %0;\n" ::"n"(NT + 32) : "memory");
unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
const int nd = sx_direct(p, S, xring);
asm volatile("bar.sync 11, %0;\n" ::"n"(NT + 32) : "memory");
if ((TIDX & 31) != 0) return;
#if OKC_SXREL
{
const int nj = S.njF + S.njS, R = S.jrow[nj];
const float rG = __fdividef(1.f, (float)gridDim.x);
const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
int jj = 0;
for (int q = q0; q < q1;) {
while (S.jrow[jj + 1] <= q) ++jj;
const int e = min(q1, S.jrow[jj + 1]);
asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.xready + jj), "r"(e - q) : "memory");
q = e;
}
}
#endif
#else
WS_JOIN();
if ((TIDX & 31) != 0) return;
unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
constexpr int nd = 0;
#endif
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
if (!pb && i < nd) {
if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
continue;
}
if (n >= WGS_NX) {
wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
if (n == WGS_NX) SXT(6);
}
if (j != curj) {
curj = j;
npad = ((S.jC[j] + 7) >> 3) << 3;
jb = xsrc + (size_t)S.jrow[j] * HD;
if (!pb && !(OKC_WGSX & 8)) { while (dk_lt(p.xready + j, npad)) __nanosleep(32); }
}
if (!pb && i == nd) SXT(3);
if (pb && !(OKC_WGSX & 8)) { while (dk_lt(p.doneAs + j * 16 + st, 8)) __nanosleep(32); }
uint64_t* bar = S.bars + BX_F + xs;
const uint32_t bytes = (uint32_t)npad * 512u;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
}
}
}
__device__ void wgs_gather(const Params& p, Smem& S) {
const int tid = TIDX, nj = S.njF + S.njS;
const int R = S.jrow[nj];
const float rG = __fdividef(1.f, (float)gridDim.x);
const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
int j = 0;
#if OKC_SXGJ
{
int lo = 0, hi = nj;
while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if (S.jrow[mid] <= q0) lo = mid; else hi = mid; }
j = lo;
}
#endif
#if OKC_GATHB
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
#if OKC_KPERM
{
const int G = tid & 31;
const unsigned* xs = reinterpret_cast<const unsigned*>(p.x + (size_t)(SENT(S.jS[j] + r) >> 3) * HD + (tid >> 5) * 256)
+ (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));
v[k] = make_uint4(__ldg(xs), __ldg(xs + 32), __ldg(xs + 64), __ldg(xs + 96));
}
#else
v[k] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(SENT(S.jS[j] + r) >> 3) * HD) + tid);
#endif
}
}
}
#pragma unroll
for (int k = 0; k < GB; ++k)
if (d[k]) *d[k] = v[k];
}
if (tid == 0) SXT(7);
#else
static_assert(!OKC_KPERM, "OKC_KPERM: the permuted x gather is in the OKC_GATHB path only");
for (int q = q0; q < q1; ++q) {
while (S.jrow[j + 1] <= q) ++j;
const int r = q - S.jrow[j], cnt = S.jC[j];
if (r < cnt) {
const int ntt = (cnt + 7) >> 3;
const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)(SENT(S.jS[j] + r) >> 3) * HD);
uint4* dst = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD);
for (int kc = tid; kc < HD / 8; kc += NT) {
const uint4 v = __ldg(src + kc);
dst[(((kc >> 5) * ntt + (r >> 3)) * 32 + (kc & 31)) * 8 + (r & 7)] = v;
}
}
}
#endif
#if OKC_SXREL
asm volatile("bar.arrive 11, %0;\n" ::"n"(NT + 32) : "memory");
return;
#endif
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
struct WgsPend { int kind, u, slot, nst; };
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
const int lane = TIDX & 31, g = lane >> 2, t = lane & 3;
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
__float2bfloat16(probe_q(v)));
}
}
} else {
#if OKC_WGSFINSS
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
#else
float sq[2];
epi_B(p, jst, cnt, nt * 8 + 2 * t, r16 * 16 + g, p.gsB[e] * TWO62, d4, sq);
ss_reduce_add(p, jst, cnt, nt * 8 + 2 * t, sq, g);
#endif
}
}
template <bool PB>
__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {
if (pd.kind == 0) return;
const int tid = TIDX, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
constexpr int UBL = PB ? 4 : 5;
const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
if (pd.kind == 1) {
if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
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
if (wt == 0) { while (dk_lt(fc, 16 - pd.nst)) __nanosleep(32); }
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
#if !OKC_NOFENCE  // (ag2) NOFENCE after alygg77/okc-muse-spark-kernels (Apache-2.0, Copyright 2026 alygg77, docs/NEGATIVE_RESULTS.md
asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#endif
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
const int tid = TIDX, lane = tid & 31;
const int warp = WARP_IDX(tid);
const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
constexpr int UBL = PB ? 4 : 5;
const uint32_t k16c = 16u + p.zero;
#if OKC_DK3
static_assert(OKC_WGSSC2 && !OKC_S5, "OKC_DK3: WGSSC2 8-bit scales");
const uint32_t dkC = 0x60006000u + p.zero;
#endif
const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
float d[WGS_NT][4];
constexpr int GS = OKC_WGSGS;
uint32_t af[2][GS][4];
int prev = -1;
#if OKC_WGSDESC0
const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
const unsigned char* pc0 = ring + wg * WGS_PIECE_G;
#endif
auto stage = [&](auto first) {
constexpr bool FIRST = decltype(first)::value;
const int ws = seq % WGS_NS, xs = seq % WGS_NX;
wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);
#if OKC_WGSDESC0
const unsigned char* pc = pc0 + ws * UNIT_BYTES;
#else
const unsigned char* pc = ring + ws * UNIT_BYTES + wg * WGS_PIECE_G;
#endif
wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);
#if OKC_WGSDESC0
const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
#else
const uint64_t xd = wg_desc(xring_s + xs * WGS_XS, 128, 4096);
#endif
#if OKC_DK1
static_assert(OKC_WGSDESC0, "OKC_DK1 needs OKC_WGSDESC0");
#define DK_XD(o) dk_lo_add(xd, (uint32_t)(o))
#else
#define DK_XD(o) (xd + (uint64_t)(o))
#endif
uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
#if OKC_S5
#define S5P(o) (*reinterpret_cast<const uint2*>(pc + 8192 + (wp * 8 + g) * 24 + (o)))
const uint2 s5w01 = S5P(0);
uint2 s5w23 = OKC_S5LD == 1 ? S5P(8) : make_uint2(0u, 0u), s5w45 = OKC_S5LD == 1 ? S5P(16) : make_uint2(0u, 0u);
const uint32_t s5K = s5pair(s5w01.x, 0, k16c, S5_K0);
#elif OKC_KPERM
static_assert(OKC_WGSSC2 && !OKC_S5, "OKC_KPERM: 8-bit [j][h] scales");
const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);
#else
uint2 scn = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 8 + g) * 8);
#endif
#pragma unroll
for (int lg = 0; lg < 4; ++lg) {
const uint4 cwg = cwn;
#if OKC_S5
if (OKC_S5LD != 1 && lg == (OKC_S5LD == 2 ? 1 : 0)) s5w23 = S5P(8);
if (OKC_S5LD != 1 && lg == 2) s5w45 = S5P(16);
#elif OKC_KPERM
const uint2 scg = scs;
#else
const uint2 scg = scn;
#endif
if (lg < 3) {
cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
#if !OKC_S5 && !OKC_KPERM
scn = *reinterpret_cast<const uint2*>(pc + 8192 + (((lg + 1) * 4 + wp) * 8 + g) * 8);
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
#if OKC_S5
{
constexpr int s5s = 1;
const int sl5 = s5s + lg * 4 + js, wi = sl5 / 3;
const uint32_t s5w = wi == 0 ? s5w01.x : wi == 1 ? s5w01.y : wi == 2 ? s5w23.x : wi == 3 ? s5w23.y : wi == 4 ? s5w45.x : s5w45.y;
const uint32_t sgp = s5pair(s5w, sl5 % 3, k16c, s5K);
af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);
af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);
}
#elif OKC_WGSSC2
#if OKC_DK3
const uint32_t sw = js < 2 ? scg.x : scg.y;
uint32_t s6 = sw;
if (js & 1) {
#if OKC_DK3 == 2
s6 = sw >> 6;
#else
asm("mul.hi.u32 %0, %1, 67108864;" : "=r"(s6) : "r"(sw));
#endif
}
const uint32_t sgp = (s6 & 0x03F003F0u) | dkC;
#else
const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;
const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
#endif
af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);
af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);
#else
const uint32_t sg = SCDK(scg.x, js, k16c), s8 = SCDK(scg.y, js, k16c);
af[ci & 1][jj][0] = bmul2(r0, sg); af[ci & 1][jj][1] = bmul2(r1, s8);
af[ci & 1][jj][2] = bmul2(r2, sg); af[ci & 1][jj][3] = bmul2(r3, s8);
#endif
}
wg_fence();
#pragma unroll
for (int jj = 0; jj < GS; ++jj) {
if (FIRST && ci == 0 && jj == 0)
WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], DK_XD(0));
else
WGSMMA<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],
DK_XD((lg * 4 + h * GS + jj) * 16));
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
#undef DK_XD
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
#if OKC_FT_T > 8
case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;
case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd); break;
case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd); break;
#endif
#if OKC_FT_T > 32
case 5: wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd); break;
case 6: wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd); break;
case 7: wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd); break;
default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;
#endif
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
#if OKC_HZ0
if (nj == 0) return 0;
#endif
const int* pre = pb ? S.wcpB : S.wcp;
int lo = 0, hi = nj;
while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);
return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
}
__device__ __forceinline__ uint32_t wgs_part(uint32_t tot, int c, int G) {
#if OKC_RTG
const uint32_t q = tot / (uint32_t)G, r = tot - q * (uint32_t)G;
return q * (uint32_t)c + r * (uint32_t)c / (uint32_t)G;
#else
return tot * (uint32_t)c / (uint32_t)G;
#endif
}
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
const uint32_t tot = pb ? S.wtotB : S.wtot;
g0 = wgs_stage_at(S, nj, pb, wgs_part(tot, c, G));
g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, wgs_part(tot, c + 1, G));
}
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
const int nj = S.njF + S.njS;
wgs_prefix(S, nj);
wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
#if OKC_DEBUG && OKC_WGSFIT
if (p.dbg) {
for (int pb = 0; pb < 2; ++pb) {
unsigned long long pk = 0;
for (int gs = S.wgr[2 * pb]; gs < S.wgr[2 * pb + 1]; ++gs) {
const int nt = (S.jC[gs >> (9 - pb)] + 7) >> 3;
pk += 1ull << (8 * (nt - 1));
}
p.dbg[blockIdx.x * 8 + 6 + pb] = pk;
}
}
#endif
}
__device__ __noinline__ void sx_ranges_warp(Smem& S) {
const int lane = TIDX & 31, nj = S.njF + S.njS;
uint32_t ca = 0, cb = 0;
for (int j0 = 0; j0 < nj; j0 += 32) {
const int j = j0 + lane;
const int cnt = j < nj ? S.jC[j] : 1;
const uint32_t a = j < nj ? (uint32_t)wgs_cost(0, cnt) << 9 : 0u, b = j < nj ? (uint32_t)wgs_cost(1, cnt) << 8 : 0u;
uint32_t ia = a, ib = b;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const uint32_t ta = __shfl_up_sync(0xffffffffu, ia, d), tb = __shfl_up_sync(0xffffffffu, ib, d);
if (lane >= d) { ia += ta; ib += tb; }
}
if (j < nj) { S.wcp[j] = (int)(ca + ia - a); S.wcpB[j] = (int)(cb + ib - b); }
ca += __shfl_sync(0xffffffffu, ia, 31);
cb += __shfl_sync(0xffffffffu, ib, 31);
}
if (lane == 0) { S.wcp[nj] = (int)ca; S.wcpB[nj] = (int)cb; S.wtot = ca; S.wtotB = cb; }
__syncwarp();
if (lane < 4) {
const int pb = lane >> 1, c = (int)blockIdx.x + (lane & 1), G = gridDim.x;
const uint32_t tot = pb ? cb : ca;
S.wgr[lane] = (lane & 1) && c == G ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, wgs_part(tot, c, G));
}
__syncwarp();
}
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
const uint32_t tot = pb ? S.wtotB : S.wtot;
const int j = s >> (9 - pb);
const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);
int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
if (c > G - 1) c = G - 1;
while (c + 1 < G && wgs_part(tot, c + 1, G) < xe) ++c;
while (c > 0 && wgs_part(tot, c, G) >= xe) --c;
return c;
}
#endif
template <bool PB, bool BIG>
__device__ __forceinline__ void run_phase(const Params& p, Smem& S, __nv_bfloat16* xbuf) {
const int njF = S.njF, njS = S.njS;
const int ubs = PB ? UB_B : UB_A, rbs = PB ? RB_B : RB_A;
const int nS = njS * rbs, nF = njF * ubs;
#if OKC_FATSTATIC
#if OKC_TINY
if (nF > 0) __trap();
#else
if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }
#endif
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
#if OKC_WS
(void)cpf; (void)cBn;
skinny_ring_ws<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);
#else
skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,
reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + OKC_NS * UNIT_BYTES), cpf, cB0, cBn, nS, nSs);
#endif
#else
const int v0 = (int)((long long)nS * blockIdx.x / gridDim.x), v1 = (int)((long long)nS * (blockIdx.x + 1) / gridDim.x);
skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,
reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + OKC_NS * UNIT_BYTES), false, 0, 0, nS, nS);
#if OKC_TINY
if (nF > 0) __trap();
#else
if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }
#endif
#endif
}
__device__ __forceinline__ float* ss_cur() {
#if OKC_WGS
unsigned long long v;
asm volatile("ld.volatile.shared.u64 %0, [%1];\n" : "=l"(v) : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->ssp)));
return reinterpret_cast<float*>(v);
#else
return reinterpret_cast<const Smem*>(smem_raw)->ssp;
#endif
}
#if OKC_BF
__device__ __forceinline__ int bf_credit(const Params& p, Smem& S, int b0, int b1, int nSB, bool la) {
const int tid = TIDX, G = gridDim.x;
int* bb = bf_base(p);
const int par = S.gen & 1;
int* dB = bb + BF_DB + par * JMAX;
int old = 0;
if (!la && b1 > b0) {
const int jf = b0 >> RB_B_LOG, jl = (b1 - 1) >> RB_B_LOG;
for (int jj = jf + tid; jj <= jl; jj += 32) {
const int k = min(b1, (jj + 1) * RB_B) - max(b0, jj * RB_B);
asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(dB + jj), "r"(k) : "memory");
}
}
if (tid == 0) {
if (G > 255) bf_fail(p, 1);
const int add = ((b1 - b0) << 8) + 1;
asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(bb + BF_CNT + par), "r"(add) : "memory");
if (la) S.bfl = (old + add == (nSB << 8) + G) ? 1 : 0;
}
return old;
}
__device__ __forceinline__ void bf_bump(const Params& p, const Smem& S, int old) {
if (TIDX == 0 && (old & 255) == (int)gridDim.x - 1)
asm volatile("st.relaxed.gpu.global.s32 [%0], %1;\n" ::"l"(bf_base(p) + BF_GEN), "r"(S.gen + 1) : "memory");
}
__device__ __forceinline__ void bf_wait_token(const Params& p, const Smem& S, int tk) {
const int tid = TIDX, lane = tid & 31, warp = tid >> 5;
if (warp < 8) {
const int q = SPOS(tk * 8 + warp);
if (q >= 0) {
const int nj = S.njF + S.njS;
int j = -1;
for (int j0 = 0; j0 < nj; j0 += 32) {
const int jj = j0 + lane;
const unsigned b = __ballot_sync(0xffffffffu, jj < nj && S.jS[jj] <= q && q < S.jS[jj] + S.jC[jj]);
if (b) { j = j0 + __ffs(b) - 1; break; }
}
if (j < 0) bf_fail(p, 3);
if (lane == 0) bf_wait_ge(p, bf_base(p) + BF_DB + (S.gen & 1) * JMAX + j, RB_B, 2);
__syncwarp();
#if OKC_WGS
if (lane < 16) p.doneAs[j * 16 + lane] = 0;
if (lane == 0) p.xready[j] = 0;
#else
if (lane == 0) p.doneA[j] = 0;
#endif
}
}
}
#endif
#if OKC_BF && !OKC_WGS
__device__ __forceinline__ void bf_item(const Params& p, const Smem& S, int tk, int col, const float* wv) {
float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
float ssv[8];
float4 yv[8];
#pragma unroll
for (int s = 0; s < 8; ++s) {
const int q = SPOS(tk * 8 + s);
ssv[s] = q >= 0 ? __ldcg(ss_cur() + q) : 0.f;
yv[s] = q >= 0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
}
#pragma unroll
for (int s = 0; s < 8; ++s) {
if (SPOS(tk * 8 + s) >= 0) {
const float r = wv[s] * rsqrtf(ssv[s] * (1.f / HD) + 1e-8f);
acc.x += r * yv[s].x; acc.y += r * yv[s].y; acc.z += r * yv[s].z; acc.w += r * yv[s].w;
}
}
__nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
uint2 o;
o.x = *reinterpret_cast<uint32_t*>(&o0);
o.y = *reinterpret_cast<uint32_t*>(&o1);
*reinterpret_cast<uint2*>(p.out + (size_t)tk * HD + col) = o;
}
__device__ __forceinline__ void bf_tail(const Params& p, Smem& S) {
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
const int tid = TIDX, G = gridDim.x;
constexpr int FSEG = HD / (NT * 4);
static_assert(FSEG * NT * 4 == HD, "column final pass");
const int nItems = p.M * FSEG;
const bool la = OKC_BF == 2 && p.M <= OKC_BFLA;
const int it0 = la ? 0 : (int)blockIdx.x;
const int tk0 = it0 < nItems ? it0 / FSEG : 0;
float wv[8];
#pragma unroll
for (int s = 0; s < 8; ++s) wv[s] = (it0 < nItems && SPOS(tk0 * 8 + s) >= 0) ? __ldg(p.topk_w + tk0 * 8 + s) : 0.f;
int old = 0;
if (tid < 32) old = bf_credit(p, S, S.wsr[2], S.wsr[3], S.njS * RB_B, la);
if (la) {
CTA_SYNC();
DBG(4);
if (S.bfl) {
for (int j = tid; j < S.njS; j += NT) p.doneA[j] = 0;
for (int tk = 0; tk < p.M; ++tk) {
int qa[8], nv = 0;
float wa[8];
#pragma unroll
for (int s = 0; s < 8; ++s) { qa[s] = -1; wa[s] = 0.f; }
#pragma unroll
for (int s = 0; s < 8; ++s) {
const int q = SPOS(tk * 8 + s);
if (q >= 0) {
const float w = tk == tk0 ? wv[s] : __ldg(p.topk_w + tk * 8 + s);
#pragma unroll
for (int k = 0; k < 8; ++k) if (k == nv) { qa[k] = q; wa[k] = w; }
++nv;
}
}
float4 acc[FSEG];
#pragma unroll
for (int f = 0; f < FSEG; ++f) acc[f] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int c0 = 0; c0 < 8; c0 += 4) {
if (c0 >= nv) break;
float ssv[4];
float4 yv[4][FSEG];
#pragma unroll
for (int k = 0; k < 4; ++k) {
const int q = qa[c0 + k];
ssv[k] = q >= 0 ? __ldcg(ss_cur() + q) : 0.f;
#pragma unroll
for (int f = 0; f < FSEG; ++f)
yv[k][f] = q >= 0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD + f * (NT * 4) + tid * 4))
: make_float4(0.f, 0.f, 0.f, 0.f);
}
#pragma unroll
for (int k = 0; k < 4; ++k)
if (qa[c0 + k] >= 0) {
const float r = wa[c0 + k] * rsqrtf(ssv[k] * (1.f / HD) + 1e-8f);
#pragma unroll
for (int f = 0; f < FSEG; ++f) {
acc[f].x += r * yv[k][f].x; acc[f].y += r * yv[k][f].y; acc[f].z += r * yv[k][f].z; acc[f].w += r * yv[k][f].w;
}
}
}
#pragma unroll
for (int f = 0; f < FSEG; ++f) {
__nv_bfloat162 o0 = __floats2bfloat162_rn(acc[f].x, acc[f].y), o1 = __floats2bfloat162_rn(acc[f].z, acc[f].w);
uint2 o;
o.x = *reinterpret_cast<uint32_t*>(&o0);
o.y = *reinterpret_cast<uint32_t*>(&o1);
*reinterpret_cast<uint2*>(p.out + (size_t)tk * HD + f * (NT * 4) + tid * 4) = o;
}
}
DBG(5);
}
bf_bump(p, S, old);
return;
}
for (int it = blockIdx.x; it < nItems; it += G) {
const int tk = it / FSEG;
bf_wait_token(p, S, tk);
CTA_SYNC();
DBG(4);
float w2[8];
#pragma unroll
for (int s = 0; s < 8; ++s) w2[s] = tk == tk0 ? wv[s] : (SPOS(tk * 8 + s) >= 0 ? __ldg(p.topk_w + tk * 8 + s) : 0.f);
bf_item(p, S, tk, (it % FSEG) * (NT * 4) + tid * 4, w2);
DBG(5);
}
bf_bump(p, S, old);
}
#endif
template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
Smem& S = *reinterpret_cast<Smem*>(smem_raw);
__nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
const int tid = TIDX;
DBG(0);
#if OKC_WGS && OKC_SXWARM
static_assert(sizeof(Smem) <= 32768, "(sx) the warm-up's scratch Smem in the x ring");
#endif
#if OKC_WGS && OKC_SXWARM
if (tid < NT + 32)
#endif
asm volatile("griddepcontrol.wait;\n" ::: "memory");
#if OKC_WGS
if (tid == 0) SXT(0);
#endif
#if OKC_BFTRIG
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
#if OKC_WS
if (tid >= NT) { ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }
#endif
#if OKC_WGS
if (tid >= NT) {
if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
return;
}
#endif
#if FAST1_ON
if (tid >= NT - 32) {
const int ln = tid & 31;
#if OKC_SPLIT
S.fcnt[ln] = 0;
__syncwarp();
for (int i0 = 0; i0 < p.M * 8; i0 += 32) {
const int i = i0 + ln;
int e = -1;
if (i < p.M * 8) { e = __ldg(p.topk_ids + i) - __ldg(p.lo_ptr); if (e < 0 || e >= p.nloc) e = -1; }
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
const int jj = (v01 + i) >> RB_A_LOG;
fex[i] = i < n1 ? __ffs(__ballot_sync(0xffffffffu, jincl > jj)) - 1 : 0;
}
#elif OKC_F1EARLY
uint32_t m = 0;
const int E8 = p.M * 8;
const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;
if (ln == 0) {
for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#if OKC_WS
for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }
#endif
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
if (ln < E8) { const int e = ev0 - __ldg(p.lo_ptr); if (e >= 0 && e < p.nloc) m |= 1u << e; }
if (ln + 32 < E8) { const int e = ev1 - __ldg(p.lo_ptr); if (e >= 0 && e < p.nloc) m |= 1u << e; }
for (int i = ln + 64; i < E8; i += 32) {
const int e = __ldg(p.topk_ids + i) - __ldg(p.lo_ptr);
if (e >= 0 && e < p.nloc) m |= 1u << e;
}
m = __reduce_or_sync(0xffffffffu, m);
#else
uint32_t m = 0;
for (int i = ln; i < p.M * 8; i += 32) {
const int e = __ldg(p.topk_ids + i) - __ldg(p.lo_ptr);
if (e >= 0 && e < p.nloc) m |= 1u << e;
}
m = __reduce_or_sync(0xffffffffu, m);
#endif
if (ln == 0) {
#if OKC_SPLIT || !OKC_F1EARLY
for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#if OKC_WS
for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }
#endif
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
#if OKC_SPLIT
const int v0 = v01, n = n1;
#else
const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);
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
const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_G;
unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_G) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_G), "r"(smem_u32(S.bars + i)) L2H_ARG : "memory");
}
S.preissued = n > 0 ? n : 0;
}
}
#endif
#if OKC_XPF2
for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
#endif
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
#if !FAST1_ON
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
#if OKC_WGS
for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
#else
for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#endif
#else
for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, NT);
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
S.preissued = 0;
#endif
S.seq = 0;
S.fseq = 0;
S.preissuedB = 0;
S.xbuf_ptr = xbuf;
#if OKC_BF
const int gen = ld_acquire(bf_base(p) + BF_GEN);
S.gen = gen;
S.ssp = reinterpret_cast<float*>(bf_base(p) + BF_SS) + (gen & 1) * EMAX;
#else
const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
S.gen = gen;
S.ssp = (gen & 1) ? p.ss1 : p.ss;
#endif
}
#if SKDYN
for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
#endif
route(p, S);
#if OKC_WGS && OKC_WGSPR
__threadfence_block();
asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");
#endif
DBG(1);
{
#if OKC_BF
{
const int o = (S.gen + 1) & 1;
int* bb = bf_base(p);
float* oss = reinterpret_cast<float*>(bb + BF_SS) + o * EMAX;
for (int i = blockIdx.x * NT + tid; i < EMAX + JMAX + 1; i += gridDim.x * NT) {
if (i < EMAX) oss[i] = 0.f;
else if (i < EMAX + JMAX) bb[BF_DB + o * JMAX + (i - EMAX)] = 0;
else bb[BF_CNT + o] = 0;
}
}
#else
float* other = (S.gen & 1) ? p.ss : p.ss1;
for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
#endif
}
#if OKC_WS
if (tid == 0) {
const int G = gridDim.x, c = blockIdx.x;
const float rG = __fdividef(1.f, (float)G);
const int nA = S.njS * RB_A, nB = S.njS * RB_B;
S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);
S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);
}
WS_JOIN();
#endif
#if OKC_WGS
if (tid == 0) SXT2(0);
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
if (tid == 0) SXT2(1);
#if OKC_SXEW && !OKC_SXREL
asm volatile("bar.arrive 11, %0;\n" ::"n"(NT + 32) : "memory");
#endif
wgs_gather(p, S);
#if !OKC_WGSFIT
DBG(7);
#endif
#if OKC_SXEW && OKC_SXEWK < 3
asm volatile("bar.arrive 12, %0;\n" ::"n"(NT + 32) : "memory");
#endif
#if !OKC_WGSPR
if (tid == 0) wgs_ranges(p, S);
#endif
#if OKC_SXEW
asm volatile("bar.sync 10, %0;\n" ::"n"(NT + 32) : "memory");
#else
WS_JOIN();
#endif
#if !OKC_WGSFIT
DBG(6);
#endif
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
WS_JOIN();
#endif
#if OKC_BF && !OKC_WGS
bf_tail(p, S);
return;
#endif
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#if OKC_FINPF && OKC_FINCOL && !OKC_WGS
constexpr int FSEGP = HD / (NT * 4);
const int itp = blockIdx.x;
const bool hasp = itp < p.M * FSEGP;
const int tkp = hasp ? itp / FSEGP : 0;
int qvp[8];
float wvp[8];
#pragma unroll
for (int s = 0; s < 8; ++s) {
qvp[s] = hasp ? (int)SPOS(tkp * 8 + s) : -1;
wvp[s] = (qvp[s] >= 0) ? __ldg(p.topk_w + tkp * 8 + s) : 0.f;
}
#endif
CTA_SYNC();
#if OKC_BF && OKC_WGS
if (tid < 32) bf_bump(p, S, bf_credit(p, S, S.wgr[2], S.wgr[3], 0, false));
#else
if (tid == 0) {
int* bc = p.ctr + 4 + (S.gen & 1);
__threadfence();
const int old = atomicAdd(bc, 1);
if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
while (dk_lt(bc, (int)gridDim.x)) __nanosleep(64);
}
CTA_SYNC();
#endif
DBG(4);
#if !(OKC_BF && OKC_WGS)
{
const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
if (i0 < 2) p.ctr[i0] = 0;
for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
#if OKC_WGS
for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;
for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
#endif
}
#endif
#if OKC_WGS && OKC_WGSFINSS
{
static_assert(HD == NT * 8, "8 columns per thread");
float* red = reinterpret_cast<float*>(xbuf);
const int lane = tid & 31, warp = WARP_IDX(tid);
for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
#if OKC_BMFR
float twv[8];
#pragma unroll
for (int sl = 0; sl < 8; ++sl) twv[sl] = SPOS(tk * 8 + sl) >= 0 ? __ldg(p.topk_w + tk * 8 + sl) : 0.f;
#endif
#if OKC_BF
bf_wait_token(p, S, tk);
CTA_SYNC();
#endif
int qv[8];
#pragma unroll
for (int sl = 0; sl < 8; ++sl) qv[sl] = SPOS(tk * 8 + sl);
float ps[8];
#if OKC_BMFR
float4 ya[8], yb[8];
#endif
#pragma unroll
for (int sl = 0; sl < 8; ++sl) {
ps[sl] = 0.f;
#if OKC_BMFR
ya[sl] = make_float4(0.f, 0.f, 0.f, 0.f);
yb[sl] = make_float4(0.f, 0.f, 0.f, 0.f);
#endif
if (qv[sl] >= 0) {
const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
const float4 a = __ldcg(src), b = __ldcg(src + 1);
ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
#if OKC_BMFR
ya[sl] = a;
yb[sl] = b;
#endif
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
#if OKC_BMFR
const float r = twv[sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
const float4 a = ya[sl], b = yb[sl];
#else
const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
const float4 a = __ldcg(src), b = __ldcg(src + 1);
#endif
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
#elif OKC_FINCOL
constexpr int FSEG = HD / (NT * 4);
int it0 = blockIdx.x;
#if OKC_FINPF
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
__nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
uint2 o;
o.x = *reinterpret_cast<uint32_t*>(&o0);
o.y = *reinterpret_cast<uint32_t*>(&o1);
*reinterpret_cast<uint2*>(p.out + (size_t)tkp * HD + col) = o;
}
it0 += gridDim.x;
#endif
for (int it = it0; it < p.M * FSEG; it += gridDim.x) {
const int tk = it / FSEG, col = (it % FSEG) * (NT * 4) + tid * 4;
float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int s = 0; s < 8; ++s) {
const int q = SPOS(tk * 8 + s);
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
const int q = SPOS(tk * 8 + s);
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
DBG(5);
}
}
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
static size_t okc_smem_bytes() {
size_t base = ((sizeof(okc::Smem) + 127) / 128) * 128;
#if OKC_WGS
return base + (size_t)okc::WGS_NS * okc::UNIT_BYTES + (size_t)okc::WGS_NX * okc::WGS_XS;
#endif
size_t xa = (size_t)OKC_NS * okc::UNIT_BYTES + (OKC_SKT > 8 ? (size_t)okc::NW * 8 * okc::X1P * 2 : 0);
size_t xb = (size_t)okc::NSF * okc::UNIT_BYTES + 2 * (size_t)okc::FT_T * okc::XP_FT * 2;
return base + (xa > xb ? xa : xb);
}
static int g_okc_pdl = 0;
void okc_set_pdl(int64_t on) { g_okc_pdl = on ? 1 : 0; }
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
torch::Tensor tw, torch::Tensor out, torch::Tensor lot, int64_t nloc, int64_t grid) {
okc::Params p;
p.wA = (const uint4*)w[0].data_ptr(); p.sA = (const uint4*)w[1].data_ptr(); p.gsA = (const float*)w[2].data_ptr();
p.wB = (const uint4*)w[3].data_ptr(); p.sB = (const uint4*)w[4].data_ptr(); p.gsB = (const float*)w[5].data_ptr();
p.lut = (const uint32_t*)w[6].data_ptr(); p.normw = (const __nv_bfloat16*)w[7].data_ptr();
p.wAf = (const unsigned char*)w[8].data_ptr(); p.wBf = (const unsigned char*)w[9].data_ptr();
p.wAu = (const unsigned char*)w[10].data_ptr(); p.wBu = (const unsigned char*)w[11].data_ptr();
if (w.size() > 13) { p.wAn = (const unsigned char*)w[12].data_ptr(); p.wBn = (const unsigned char*)w[13].data_ptr(); }
else { p.wAn = p.wAf; p.wBn = p.wBf; }
#if OKC_WGS
TORCH_CHECK(w.size() > 13, "OKC_WGS needs the WGS weight copies (w[12], w[13])");
TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)okc::EMAX + (size_t)okc::EMAX * okc::HD + okc::WGS_FIXF,
"OKC_WGS needs the stream-K fixup area after ybuf (scratch[1])");
p.wAs = (const unsigned char*)w[12].data_ptr(); p.wBs = (const unsigned char*)w[13].data_ptr();
#else
p.wAs = nullptr; p.wBs = nullptr;
#endif
p.zero = 0;
p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr(); p.topk_w = (const float*)tw.data_ptr();
p.M = (int)x.size(0); p.lo = 0; p.lo_ptr = (const int*)lot.data_ptr(); p.nloc = (int)nloc;
#if OKC_WGS && OKC_RLOAD
TORCH_CHECK(((uintptr_t)ids.data_ptr() & 15) == 0 && ids.is_contiguous(), "topk_ids must be 16 B aligned and contiguous");
#endif
int* ib = (int*)scratch[0].data_ptr();
p.ctr = ib; p.doneA = ib + 8;
p.ss = (float*)scratch[1].data_ptr();
TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + okc::EMAX, "scratch[0] needs the second ss copy");
#if OKC_BF
TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + okc::EMAX + okc::BF_INTS, "(bf) scratch[0] needs the bf area");
#endif
p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
p.ybuf = p.ss + okc::EMAX;
p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
#if OKC_WGS
TORCH_CHECK((size_t)scratch[2].numel() >= ((size_t)okc::EMAX + 2 * (size_t)okc::WGS_XROWS) * okc::HD,
"OKC_WGS needs xA / xB after inter (scratch[2])");
p.xA = p.inter + (size_t)okc::EMAX * okc::HD;
p.xB = p.xA + (size_t)okc::WGS_XROWS * okc::HD;
p.xready = ib + 8 + 512;
p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)okc::EMAX * okc::HD + (size_t)2 * okc::WGS_SLOTS * 4 * okc::WGS_FIXW) + 2 * okc::WGS_SLOTS * 4;
#else
p.xA = p.xB = nullptr;
p.xready = nullptr;
p.doneAs = nullptr;
#endif
p.out = (__nv_bfloat16*)out.data_ptr();
p.dbg = scratch.size() > 3 ? (unsigned long long*)scratch[3].data_ptr() : nullptr;
#if OKC_RTG
{
TORCH_CHECK(p.M <= okc::MMAX, "at most ", okc::MMAX, " tokens per launch");
const size_t rt_off = ((size_t)8 + 1024 + okc::EMAX + okc::BF_INTS + 3) / 4 * 4;
TORCH_CHECK((size_t)scratch[0].numel() >= rt_off + (size_t)grid * okc::RT_STRIDE / 4, "(sv6) scratch[0] needs the routing tables");
p.rtab = reinterpret_cast<unsigned char*>(ib + rt_off);
}
#endif
static bool attr = false;
size_t sm = okc_smem_bytes();
if (!attr) {
cudaError_t e0 = cudaFuncSetAttribute(okc::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
cudaError_t e1 = cudaFuncSetAttribute(okc::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
#if OKC_LAUNCHCHK
TORCH_CHECK(e0 == cudaSuccess && e1 == cudaSuccess, "smem attribute ", (int)sm, ": ", cudaGetErrorString(e0 != cudaSuccess ? e0 : e1));
#else
(void)e0; (void)e1;
#endif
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
#if OKC_LAUNCHCHK
{
cudaError_t e = cudaGetLastError();
TORCH_CHECK(e == cudaSuccess, "launch (smem ", (int)sm, ", threads ", okc::NTL, "): ", cudaGetErrorString(e));
e = cudaStreamSynchronize(st);
TORCH_CHECK(e == cudaSuccess, "kernel (smem ", (int)sm, ", threads ", okc::NTL, "): ", cudaGetErrorString(e));
}
#endif
}
