# okc: problem=muse_moe_w4a16
# okc-strip: tools/okc_strip.py from submission_f5.py (sha256 0b7fdc240cb0)
import hashlib
from typing import TypedDict
import torch
from torch.utils.cpp_extension import load_inline
class Weights(TypedDict):
    w13: torch.Tensor
    w13_sf: torch.Tensor
    w13_gs: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    w2_gs: torch.Tensor
    post_norm_w: torch.Tensor
class Config(TypedDict):
    bs: int
    d_hidden: int
    d_expert: int
    n_experts: int
    local_start: int
    local_count: int
    top_k: int
    sharding: str
class Inputs(TypedDict):
    hidden_states: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    config: Config
HIDDEN = 4096
TOP_K = 8
N_EXPERTS_TOTAL = 256
LOCAL_START = 0
LOCAL_EXPERTS = 32
SHARDING = "ep8"
CHUNK_TOKENS = 384
EMAX = CHUNK_TOKENS * TOP_K
JMAX = 32 + EMAX // 64 + 8
WGS_SLOTS = 160
WGS_FIXW = 4096
WGS_FIXF = 2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16
WGS_XROWS = EMAX + 8 * (32 + EMAX // 32 + 8)
DF_ROWS = 256
MAIN_DEFINES = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_MFIN=1", "-DOKC_INLR=1", "-DOKC_INLF=1")
TINY_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_EPI4=0", "-DOKC_FAST1=2",
                "-DOKC_L2H=0", "-DOKC_NACC=4", "-DOKC_UWARP=0", "-DOKC_WS=1",
                "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=2", "-DOKC_FINPF=1")
TINY_MAX_M = 4
TINY2_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_CPF=0", "-DOKC_EPI4=0",
                 "-DOKC_FAST1=2", "-DOKC_NACC=4", "-DOKC_UWARP=0", "-DOKC_WS=1",
                 "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=2", "-DOKC_FINPF=1",
                 "-DOKC_DF=1", "-DOKC_WSPW=2")
TINY2_MAX_M = 8
MID_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_SPLIT=1", "-DOKC_CPF=0",
               "-DOKC_EPI4=0", "-DOKC_FAST1=2", "-DOKC_NACC=4", "-DOKC_UWARP=0",
               "-DOKC_WS=1", "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=1",
               "-DOKC_FINPF=1", "-DOKC_WSPW=2")
MID_MAX_M = 31
MAIN_NS = 3
MAIN_FALLBACK_DEFINES = ("-DOKC_CPF=0", "-DOKC_CPFF=0", "-DOKC_DYNK=7",
                         "-DOKC_EARLYN=2", "-DOKC_EPI4=0", "-DOKC_FCOSTB=35",
                         "-DOKC_FCOSTBB=36", "-DOKC_FINCOL=0")
PDL = False
PRMT_SCALES = True
DQ7 = True
DIAG = False
DIAG_VARIANTS = {}
DIAG_BW = False
DIAG_BW_MODES = (5, 8, 12, 16) + tuple(range(17, 25))
ALT_SRCS = {}
_REG_HJ = [(0, 0), (1, 0), (0, 2), (1, 2)]
CUDA_SRC = r'''#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
#ifndef OKC_DEBUG
#define OKC_DEBUG 0
#endif
#ifndef OKC_USE_TMA
#define OKC_USE_TMA 1
#endif
#ifndef OKC_NACC
#define OKC_NACC 2
#endif
#ifndef OKC_RLOAD
#define OKC_RLOAD 1
#endif
#ifndef OKC_F1EARLY
#define OKC_F1EARLY 1
#endif
#ifndef OKC_WGSFINSS
#define OKC_WGSFINSS 1
#endif
#ifndef OKC_FINCOL
#define OKC_FINCOL 1
#endif
#ifndef OKC_WGMIN
#define OKC_WGMIN 9
#endif
#ifndef OKC_XPRE
#define OKC_XPRE 1
#endif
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
#ifndef OKC_SPLIT
#define OKC_SPLIT 0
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
#ifndef OKC_FCOSTB
#define OKC_FCOSTB 40
#endif
#ifndef OKC_WS
#define OKC_WS 0
#endif
#ifndef OKC_EJ
#define OKC_EJ 0
#endif
#ifndef OKC_FAR
#define OKC_FAR 0
#endif
#if OKC_FAR
#define REL_FENCE() asm volatile("fence.acq_rel.gpu;\n" ::: "memory")
#define REL_SYNCWARP() do { __syncwarp(); if ((threadIdx.x & 31) == 0) REL_FENCE(); } while (0)
#else
#define REL_FENCE() __threadfence()
#define REL_SYNCWARP() do { __threadfence(); __syncwarp(); } while (0)
#endif
#ifndef OKC_WSP1
#define OKC_WSP1 0
#endif
#ifndef OKC_NOWB
#define OKC_NOWB 0
#endif
#ifndef OKC_WSPW
#define OKC_WSPW 0
#endif
#ifndef OKC_WSX2
#define OKC_WSX2 0
#endif
#ifndef OKC_WS2
#define OKC_WS2 0
#endif
#ifndef OKC_WSDRY
#define OKC_WSDRY 0
#endif
#ifndef OKC_EJPF
#define OKC_EJPF 0
#endif
#ifndef OKC_EJG
#define OKC_EJG 0
#endif
#ifndef OKC_WGSX
#define OKC_WGSX 0
#endif
#ifndef OKC_WGSEARLY
#define OKC_WGSEARLY 0
#endif
#ifndef OKC_SKEL
#define OKC_SKEL 0
#endif
#ifndef OKC_WGS
#define OKC_WGS 0
#endif
#define SILU_DIV(a, b) __fdividef((a), (b))
#ifndef OKC_UWARP
#define OKC_UWARP 1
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
#define OKC_FINPF 0
#endif
#ifndef OKC_WGSDYN
#define OKC_WGSDYN 0
#endif
#ifndef OKC_WGSDC
#define OKC_WGSDC 4
#endif
#ifndef OKC_FIN1R
#define OKC_FIN1R 1
#endif
#ifndef OKC_YB16
#define OKC_YB16 0
#endif
#ifndef OKC_NOXPF2
#define OKC_NOXPF2 0
#endif
#ifndef OKC_INLF
#define OKC_INLF 0
#endif
#ifndef OKC_INLR
#define OKC_INLR 0
#endif
#ifndef OKC_INLW
#define OKC_INLW 0
#endif
#ifndef OKC_DFNS
#define OKC_DFNS 32
#endif
#ifndef OKC_DF
#define OKC_DF 0
#endif
#ifndef OKC_WGSMIX
#define OKC_WGSMIX 0
#endif
#ifndef OKC_MFIN
#define OKC_MFIN 0
#endif
#ifndef OKC_MFTK
#define OKC_MFTK 0
#endif
#ifndef OKC_MFWARM
#define OKC_MFWARM 1
#endif
#ifndef OKC_WGSWARM
#define OKC_WGSWARM 1
#endif
#ifndef OKC_WGSWNO
#define OKC_WGSWNO 0
#endif
#ifndef OKC_BD
#define OKC_BD 0
#endif
#ifndef OKC_WSNR
#define OKC_WSNR 4
#endif
#ifndef OKC_NOLOAD
#define OKC_NOLOAD 0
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
constexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? (OKC_WSPW ? 64 : 32) : 0);
constexpr int NRB = OKC_WS ? OKC_WSNR : 2;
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
constexpr int DF_ROWS = 256;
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
};
#ifndef OKC_WSNB
#define OKC_WSNB 0
#endif
#ifndef OKC_WSER
#define OKC_WSER 0
#endif
struct Smem {
  uint32_t lut[256];
#if !OKC_WGS
  float red[NRB][NW][32][RED_W];
#else
  float red[1][1][1][RED_W];
#endif
#if OKC_WS
  uint64_t wse[8], wsrf[8], wsre[8];
  int wsr[OKC_EJ ? 8 : 4];
#if OKC_EJ
  int ejf;
#endif
#endif
#if OKC_WGS
  uint64_t bars[24];
  int wglast[4];
  int wcp[JMAX + 1];
  int wcpB[JMAX + 1];
  int jrow[JMAX + 1];
  uint32_t wtot;
  uint32_t wtotB;
#if OKC_WGSDYN
  int wdq0, wdqn, wendB;
  uint32_t dq[8];
#endif
#else
  uint64_t bars[12];
#endif
#if OKC_WGS
  int wgr[4];
#if OKC_WGSLO
  int wlo;
#endif
#endif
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
#if OKC_WGS && OKC_WGSWARM
  int warm;
#endif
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
#if OKC_EJ
__device__ __forceinline__ int ej_jobs(int nj) { return nj < 2 ? nj : min(nj - 1, max(1, (nj * OKC_EJ + 4) >> 3)); }
__device__ __forceinline__ int ws_unit(const int* r, int i) { const int nE = r[1] - r[0]; return i < nE ? r[0] + i : r[2] + (i - nE); }
#endif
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
#if OKC_SKEL & 1
  (void)c; (void)a0; (void)a1; (void)a2; (void)a3;
  asm volatile("" ::"r"(b0), "r"(b1));
#else
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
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
#define DBGX(k, v) do { if (OKC_DEBUG && p.dbg) p.dbg[gridDim.x * 8 + blockIdx.x * 16 + (k)] += (unsigned long long)(v); } while (0)
#define DBGXS(k, v) do { if (OKC_DEBUG && p.dbg) p.dbg[gridDim.x * 8 + blockIdx.x * 16 + (k)] = (unsigned long long)(v); } while (0)
#if OKC_DEBUG
#define DWAIT(k, cond, stmt) do { const long long dw0_ = clock64(); stmt; if (cond) DBGX(k, clock64() - dw0_); } while (0)
#else
#define DWAIT(k, cond, stmt) do { stmt; } while (0)
#endif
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
__device__ void early_issue(const Params& p, Smem& S);
__device__ void route(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
#if OKC_RLOAD && OKC_WGS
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
#if OKC_WGSMIX
    const int mix_n = min(nfTot, nsTot);
    fj = fj < mix_n ? 2 * fj : fj + mix_n;
#endif
    for (int q = 0; q < nfj; ++q) {
#if OKC_WGSMIX
      const int f = fi - nfj + q, fq = f < mix_n ? 2 * f : f + mix_n;
#else
      const int fq = fj + q;
#endif
      S.jE[fq] = lane; S.jS[fq] = off + q * FT_T; S.jC[fq] = min(FT_T, tot - q * FT_T);
    }
#if OKC_SPLIT
    for (int q = 0; q < nsj; ++q) { S.jE[sj + q] = lane; S.jS[sj + q] = off + q * SK_T; S.jC[sj + q] = min(SK_T, tot - q * SK_T); }
#elif OKC_WGSMIX
    if (nsj) {
      const int si0 = si - nsj, sq = si0 < mix_n ? 2 * si0 + 1 : si0 + mix_n;
      S.jE[sq] = lane; S.jS[sq] = off; S.jC[sq] = tot;
    }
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
#if OKC_SKEL & 2
  (void)src; (void)slot;
  mbar_arrive1(bar);
#else
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
#endif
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
#if OKC_DF
__device__ __forceinline__ uint32_t df_unwritten(const uint4& v) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  uint32_t r = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) r |= (uint32_t)((w[i] & 0xFFFFu) == 0xFFFFu) | (uint32_t)((w[i] >> 16) == 0xFFFFu);
  return r;
}
__device__ __forceinline__ void load_x_polled(const Params& p, const Smem& S, int j, int lane, int warp,
                                              uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
  const bool used = g < S.jC[j];
  const uint4* src = reinterpret_cast<const uint4*>(p.inter + (size_t)(S.jS[j] + (used ? g : 0)) * ID + warp * (64 * NCH) + 16 * t);
  for (int spin = 0; spin < (1 << 18); ++spin) {
    uint32_t unwritten = 0;
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      x[2 * c] = used ? __ldcg(src + c * 8) : make_uint4(0, 0, 0, 0);
      x[2 * c + 1] = used ? __ldcg(src + c * 8 + 1) : make_uint4(0, 0, 0, 0);
      unwritten |= df_unwritten(x[2 * c]) | df_unwritten(x[2 * c + 1]);
    }
    if (!__any_sync(0xffffffffu, unwritten != 0)) break;
    if (OKC_DFNS) __nanosleep(OKC_DFNS);
  }
}
#endif
#if OKC_BD
template <bool PB>
__device__ __forceinline__ void load_x_bd(const Params& p, const Smem& S, int j, int lane, int warp,
                                          uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
  const bool lo = g == t, hi = g == t + 4;
  if (lo || hi) {
    const int st = S.jS[j];
    const __nv_bfloat16* row = PB ? p.inter + (size_t)st * ID : p.x + (size_t)(S.ent[st] >> 3) * HD;
    const uint4* src = reinterpret_cast<const uint4*>(row + warp * (64 * NCH) + 16 * t);
    constexpr uint32_t P64 = 0x5F805F80u;
#pragma unroll
    for (int c = 0; c < 2 * NCH; ++c) {
      const uint4 v = PB ? __ldcg(src + (c >> 1) * 8 + (c & 1)) : __ldg(src + (c >> 1) * 8 + (c & 1));
      x[c] = lo ? make_uint4(bmul2(v.x, P64), 0u, bmul2(v.z, P64), 0u) : make_uint4(0u, bmul2(v.y, P64), 0u, bmul2(v.w, P64));
    }
  } else {
#pragma unroll
    for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0u, 0u, 0u, 0u);
  }
}
__device__ __forceinline__ float bd_scale(uint32_t w, int b) {
  return __uint_as_float(__byte_perm(w, 0u, 0x4440u | (uint32_t)b) * (1u << 20) + 0x3C000000u);
}
__device__ __forceinline__ void bd_unit(const unsigned char* slot, uint4 sc, const uint4 (&x0)[2 * NCH], int warp,
                                        int lane, float (&acc)[4]) {
  const int t = lane & 3, base = lane & ~3;
  const int la = base | ((2 * t) & 3), lb = base | ((2 * t + 1) & 3);
  uint4 sa, sb;
  sa.x = __shfl_sync(0xffffffffu, sc.x, la); sa.y = __shfl_sync(0xffffffffu, sc.y, la);
  sa.z = __shfl_sync(0xffffffffu, sc.z, la); sa.w = __shfl_sync(0xffffffffu, sc.w, la);
  sb.x = __shfl_sync(0xffffffffu, sc.x, lb); sb.y = __shfl_sync(0xffffffffu, sc.y, lb);
  sb.z = __shfl_sync(0xffffffffu, sc.z, lb); sb.w = __shfl_sync(0xffffffffu, sc.w, lb);
  float tot[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int c = 0; c < NCH; ++c) {
    const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
    const uint32_t wa = c < 4 ? (c < 2 ? sa.x : sa.y) : (c < 6 ? sa.z : sa.w);
    const uint32_t wb = c < 4 ? (c < 2 ? sb.x : sb.y) : (c < 6 ? sb.z : sb.w);
    const int h = (c & 1) * 2;
    const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
    const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                           x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
    float cc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      uint32_t r0, r1, r2, r3;
      dq4(ww[st], r0, r1, r2, r3);
      mma_bf16(cc, r0, r1, r2, r3, b[2 * st], b[2 * st + 1]);
    }
    tot[0] = fmaf(cc[0], bd_scale(wa, h), tot[0]);
    tot[1] = fmaf(cc[1], bd_scale(wb, h), tot[1]);
    tot[2] = fmaf(cc[2], bd_scale(wa, h + 1), tot[2]);
    tot[3] = fmaf(cc[3], bd_scale(wb, h + 1), tot[3]);
  }
  float vg = tot[0] + tot[1], vg8 = tot[2] + tot[3];
  vg += __shfl_xor_sync(0xffffffffu, vg, 1);
  vg += __shfl_xor_sync(0xffffffffu, vg, 2);
  vg8 += __shfl_xor_sync(0xffffffffu, vg8, 1);
  vg8 += __shfl_xor_sync(0xffffffffu, vg8, 2);
  acc[0] = vg; acc[1] = 0.f; acc[2] = vg8; acc[3] = 0.f;
}
#endif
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
#if SKDYN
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
#else
template <bool PB>
__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  if (nU <= 0) return;
  const int seq0 = seq;
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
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
    CTA_SYNC();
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
#if OKC_INLF
__device__ __forceinline__
#else
__device__ __noinline__
#endif
void fat_stream_ni(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
  fat_stream<PB, false>(p, S, xbuf, nF, ubs);
}
__device__ void early_issue(const Params& p, Smem& S) {
#if FAST1_ON || OKC_WGS
  return;
#endif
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
#if OKC_WS
static_assert(!OKC_WS || !OKC_WSBL || OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");
static_assert(!OKC_EJ || (OKC_WS && !SKDYN), "OKC_EJ: the warp-specialized ring, static shares only");
static_assert(!OKC_WSP1 || OKC_WS, "OKC_WSP1: the warp-specialized ring");
#ifndef OKC_WSRF
#define OKC_WSRF 0
#endif
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);
#if OKC_WSER
__device__ __forceinline__ void ws_release(const Params& p, Smem& S, int q, int sl, unsigned char* ring) {
  uint64_t st;
  uint32_t pend;
  asm volatile("mbarrier.arrive.shared::cta.b64 %0, [%1];\n" : "=l"(st) : "r"(smem_u32(S.wse + sl)) : "memory");
  asm volatile("mbarrier.pending_count.b64 %0, %1;\n" : "=r"(pend) : "l"(st));
  if (pend == 1) {
    const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
    if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);
  }
}
#endif
template <bool PB>
__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
#if OKC_EJ
  static_assert(!OKC_WSER, "OKC_EJ: the refill runs in thread 0's per-unit block");
  const int e0 = S.wsr[4 * PB], nE = S.wsr[4 * PB + 1] - e0, l0 = S.wsr[4 * PB + 2];
  const int nU = nE + (S.wsr[4 * PB + 3] - l0);
  auto unit_at = [&](int i) { return i < nE ? e0 + i : l0 + (i - nE); };
  (void)v1;
  if (OKC_EJG && PB && nE <= OKC_EJG && S.wsr[1] - S.wsr[0] + S.wsr[3] - S.wsr[2] > 0) {
    if (lane == 0) while (*reinterpret_cast<volatile const int*>(&S.ejf) == 0) __nanosleep(32);
    __syncwarp();
  }
#else
  const int nU = v1 - v0;
  auto unit_at = [&](int i) { return v0 + i; };
#endif
  const int seq0 = seq;
  uint4 x0[2 * NCH];
#if OKC_WSDRY
#pragma unroll
  for (int c = 0; c < 2 * NCH; ++c) x0[c] = make_uint4(0u, 0u, 0u, 0u);
#endif
  int curj = -1;
  bool bdj = OKC_BD == 3;
  float lgs = 0.f;
  uint32_t lnw0 = 0u, lnw1 = 0u;
  const int ist = ((OKC_WSDRY >> PB) & 1) && nU > 0 ? -1 : 0;
  static_assert(!OKC_WS2 || (OKC_NS >= 4 && OKC_NW == 8 && !OKC_WSER && !OKC_WSNB && !OKC_BD && !OKC_EJ && !OKC_WSX2 && NRB >= 4),
                "OKC_WS2: NS >= 4, NW 8, NRB >= 4; no WSER / WSNB / BD / EJ / WSX2");
  int nb = 1;
  for (int i = ist; i < nU; i += nb) {
    const bool dry = i < 0;
    const int v = unit_at(dry ? 0 : i);
    const int j = njF + v / rbs;
    nb = (OKC_WS2 && !dry && i + 1 < nU && njF + unit_at(i + 1) / rbs == j) ? 2 : 1;
#if OKC_EJ
    if (OKC_EJPF && !PB && !dry && i == nE - 1 && i + 1 < nU) {
      const int jn = njF + l0 / rbs, g = lane >> 2;
      if ((lane & 3) == 0 && g < S.jC[jn]) {
        const char* row = reinterpret_cast<const char*>(p.x + (size_t)(S.ent[S.jS[jn] + g] >> 3) * HD + warp * (64 * NCH));
#pragma unroll
        for (int c = 0; c < NCH; ++c) asm volatile("prefetch.global.L1 [%0];\n" ::"l"(row + c * 128));
      }
    }
#endif
#if OKC_WS2
    if (PB && !dry && warp < OKC_WSBLK && (i == nU - 1 - warp || (nb == 2 && i + 1 == nU - 1 - warp))) {
      const int vl = unit_at(nU - 1 - warp);
      const int rbl = vl - (vl / RB_B) * RB_B, n0l = rbl * 16 + (lane >> 2);
#else
    if (PB && !dry && warp < OKC_WSBLK && i == nU - 1 - warp) {
      const int rbl = v - (v / RB_B) * RB_B, n0l = rbl * 16 + (lane >> 2);
#endif
      lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);
      lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);
    }
    if (!dry && j != curj) {
      curj = j;
      if (!OKC_DF && PB) {
#if OKC_WSP1
        if (warp == 0 && lane == 0) { DWAIT(2, true, while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64)); }
        CTA_SYNC();
#else
        if (!OKC_NOWB && lane == 0) { DWAIT(2, warp == 0, while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64)); }
        __syncwarp();
#endif
      }
#if OKC_BD
      static_assert(OKC_PRMTSC && !OKC_WSER, "OKC_BD: positive normal E4M3 scales (PRMT), WSER 0");
      bdj = OKC_BD == 3 || (S.jC[j] == 1 && (OKC_BD == 1 || p.zero != 0u));
      if (OKC_BD == 3 && S.jC[j] != 1) __trap();
      if (bdj) load_x_bd<PB>(p, S, j, lane, warp, x0);
      else
#endif
#if OKC_DF
      static_assert(OKC_WS && !OKC_WSP1 && !OKC_BD && !OKC_EJ && !OKC_WS2 && !OKC_WSDRY, "OKC_DF: the base WS loop");
      if (PB) DWAIT(2, warp == 0, load_x_polled(p, S, j, lane, warp, x0));
      else load_x_regs<false>(p, S, j, lane, warp, x0);
#else
      load_x_regs<PB>(p, S, j, lane, warp, x0);
#endif
    }
    const int q = seq0 + (dry ? 0 : i);
    const int sl = q % OKC_NS;
#if OKC_WS2
    const int sl2 = (q + 1) % OKC_NS;
    if (OKC_WS2 == 2 && !PB && i == 0 && tid == 0)
      for (int qq = S.preissued; qq < nb; ++qq) ws_issue(p, S, qq, S.wsr[1] - S.wsr[0], S.wsr[0], S.wsr[2], ring);
#endif
    if (!dry) DWAIT(0, tid == 0, mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1)));
#if OKC_WS2
    if (nb == 2) DWAIT(0, tid == 0, mbar_wait(bars + sl2, (uint32_t)(((q + 1) / OKC_NS) & 1)));
    if (OKC_WS2 == 2 && !PB && i == 0 && tid == 0) {
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      for (int qq = max(S.preissued, nb); qq < OKC_NS && qq < N; ++qq) ws_issue(p, S, qq, nA, S.wsr[0], S.wsr[2], ring);
    }
#endif
    if (OKC_DEBUG && i == 0 && tid == 0) DBGXS(PB ? 6 : 12, gtimer());
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if OKC_NW == 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
#if OKC_WSER == 1
    uint4 wv[NCH];
#pragma unroll
    for (int c = 0; c < NCH; ++c) wv[c] = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
    __syncwarp();
    if (lane == 0) ws_release(p, S, q, sl, ring);
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#if OKC_BD
    if (bdj) {
      bd_unit(slot, sc, x0, warp, lane, acc);
    } else
#endif
#if OKC_WS2
    if (nb == 2) {
      const unsigned char* slot2 = ring + sl2 * UNIT_BYTES;
      const uint4 scb = *reinterpret_cast<const uint4*>(slot2 + UNIT_CODES + warp * 512 + lane * 16);
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
        const uint4 wb = *reinterpret_cast<const uint4*>(slot2 + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
        const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
        const uint32_t swdb = c < 4 ? (c < 2 ? scb.x : scb.y) : (c < 6 ? scb.z : scb.w);
        const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
        const uint32_t sgb = SCDK(swdb, (c & 1) * 2, k16), sg8b = SCDK(swdb, (c & 1) * 2 + 1, k16);
#else
        const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
        const uint32_t swb = (c < 4 ? (c < 2 ? scb.x : scb.y) : (c < 6 ? scb.z : scb.w)) >> ((c & 1) * 16);
        const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
        const uint32_t sgb = S.lut[swb & 0xff], sg8b = S.lut[(swb >> 8) & 0xff];
#endif
        const uint32_t ww[4] = {w.x, w.y, w.z, w.w}, wwb[4] = {wb.x, wb.y, wb.z, wb.w};
        const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                               x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          mma_bf16((st & 1) ? acc2 : acc, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
          dq4(wwb[st], r0, r1, r2, r3);
          mma_bf16((st & 1) ? acc4 : acc3, bmul2(r0, sgb), bmul2(r1, sg8b), bmul2(r2, sgb), bmul2(r3, sg8b), b[2 * st], b[2 * st + 1]);
        }
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) { acc[k] += acc2[k]; acc3[k] += acc4[k]; }
    } else
#endif
    {
#pragma unroll
    for (int rep = 0; rep < (OKC_WSX2 ? 2 : 1); ++rep) {
    static_assert(!OKC_WSX2 || (OKC_NW == 8 && OKC_WSER != 1), "OKC_WSX2: NW 8, WSER != 1");
    const unsigned char* sp = rep ? ring + ((sl + 1) % OKC_NS) * UNIT_BYTES : slot;
    const uint4 scr = rep ? *reinterpret_cast<const uint4*>(sp + UNIT_CODES + warp * 512 + lane * 16) : sc;
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
#if OKC_WSER == 1
      const uint4 w = wv[c];
#else
      const uint4 w = *reinterpret_cast<const uint4*>(sp + (warp * NCH + c) * 512 + lane * 16);
#endif
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? scr.x : scr.y) : (c < 6 ? scr.z : scr.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? scr.x : scr.y) : (c < 6 ? scr.z : scr.w)) >> ((c & 1) * 16);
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
    }
#if OKC_WSPW == 2
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wse + sl);
#endif
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    }
#if OKC_WSDRY
    if (dry) {
      asm volatile("" ::"f"(acc[0]), "f"(acc[1]), "f"(acc[2]), "f"(acc[3]));
      continue;
    }
#endif
#if OKC_WSER == 2
    __syncwarp();
    if (lane == 0) ws_release(p, S, q, sl, ring);
#elif OKC_WSER == 3
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wse + sl);
#endif
    const int bb = q % NRB;
    DWAIT(1, tid == 0, mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1)));
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
#if OKC_WS2
    const int bb2 = (q + 1) % NRB;
    if (nb == 2) {
      DWAIT(1, tid == 0, mbar_wait(S.wsre + bb2, (uint32_t)((((q + 1) / NRB) & 1) ^ 1)));
      *reinterpret_cast<float4*>(&S.red[bb2][warp][lane][0]) = make_float4(acc3[0], acc3[1], acc3[2], acc3[3]);
    }
#endif
#if OKC_WSNB
    static_assert(OKC_WSB && OKC_WSER, "OKC_WSNB needs OKC_WSB and OKC_WSER");
    if (OKC_WSBL && PB && i >= nU - OKC_WSBLK) {
      CTA_SYNC();
    } else {
      __syncwarp();
      if (lane == 0) mbar_arrive1(S.wsrf + bb);
    }
#else
    CTA_SYNC();
    if (tid == 0) {
#if OKC_EJ
      const int nA = S.wsr[1] - S.wsr[0] + S.wsr[3] - S.wsr[2], N = nA + S.wsr[5] - S.wsr[4] + S.wsr[7] - S.wsr[6];
      if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, 0, 0, ring);
#else
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (OKC_WSPW == 1) { if (q + OKC_NS < N) mbar_arrive1(S.wse + sl); }
      else if (!OKC_WSPW && !OKC_WSER && q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);
#endif
      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);
#if OKC_WS2
      if (nb == 2) {
        if (q + 1 + OKC_NS < N) ws_issue(p, S, q + 1 + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);
        if (!(OKC_WSBL && PB && i + 1 >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb2);
      }
#endif
    }
#endif
  }
  if (PB && warp < OKC_WSBLK && warp < nU) {
    const int ul = nU - 1 - warp;
    const int q = seq0 + ul, bb = q % NRB;
    const int v = unit_at(ul), j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;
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
  if (OKC_DEBUG && tid == 0) DBGX(PB ? 8 : 7, nU);
  seq = seq0 + nU;
}
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {
  const int sl = q % OKC_NS;
#if OKC_EJ
  (void)a0; (void)b0;
  if (q < nA) ring_issue<false>(p, S, ws_unit(S.wsr, q), ring + sl * UNIT_BYTES, S.bars + sl);
  else ring_issue<true>(p, S, ws_unit(S.wsr + 4, q - nA), ring + sl * UNIT_BYTES, S.bars + sl);
#else
  if (q < nA) ring_issue<false>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);
  else ring_issue<true>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);
#endif
}
__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {
  const int lane = threadIdx.x & 31;
  WS_JOIN();
#if OKC_EJ
  const int a0 = 0, b0 = 0;
  const int nA = S.wsr[1] - S.wsr[0] + S.wsr[3] - S.wsr[2], nB = S.wsr[5] - S.wsr[4] + S.wsr[7] - S.wsr[6];
  const int N = nA + nB, nEA = S.wsr[1] - S.wsr[0];
#else
  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
  const int nA = a1 - a0, N = nA + (b1 - b0), nB = b1 - b0;
#endif
  const int njF = S.njF;
  if (lane == 0 && !(OKC_WS2 == 2 && nA > 0) && !OKC_WSPW)
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
  const int gg = lane >> 2, tt = lane & 3;
  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, nB) : N;
  for (int q = 0; q < Nh; ++q) {
    if (!OKC_WSRF && (!OKC_WSB || OKC_WSER == 3) && lane == 0 && q + OKC_NS < N) {
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));
      ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);
    }
    const bool PB = q >= nA;
#if OKC_EJ
    const int v = PB ? ws_unit(S.wsr + 4, q - nA) : ws_unit(S.wsr, q);
#else
    const int v = PB ? b0 + (q - nA) : a0 + q;
#endif
    const int rbs = PB ? RB_B : RB_A;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
    const int bb = q % NRB;
    DWAIT(3, lane == 0, mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1)));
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
#if OKC_EJ
      if (q == nEA - 1 || q == nA - 1) {
        REL_SYNCWARP();
        if (lane == 0)
          for (int pc = q == nEA - 1 ? 0 : 1; pc <= (q == nA - 1 ? 1 : 0); ++pc) {
            const int c0 = S.wsr[2 * pc], c1 = S.wsr[2 * pc + 1];
            if (c1 <= c0) continue;
            for (int jj = njF + c0 / RB_A, jl = njF + (c1 - 1) / RB_A; jj <= jl; ++jj) {
              const int a = max(c0, (jj - njF) * RB_A), b = min(c1, (jj - njF + 1) * RB_A);
#if OKC_DEBUG
              if (atomicAdd(p.doneA + jj, b - a) + (b - a) == RB_A && p.dbg) p.dbg[gridDim.x * 24 + jj] = gtimer();
#else
              atomicAdd(p.doneA + jj, b - a);
#endif
            }
          }
        if (OKC_EJG && lane == 0 && q == nA - 1) *reinterpret_cast<volatile int*>(&S.ejf) = 1;
      }
#else
      if (!OKC_DF && q == nA - 1) {
        REL_SYNCWARP();
        if (lane == 0) {
          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;
          for (int jj = jf; jj <= jl; ++jj) {
            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);
#if OKC_DEBUG
            if (atomicAdd(p.doneA + jj, b - a) + (b - a) == RB_A && p.dbg) p.dbg[gridDim.x * 24 + jj] = gtimer();
#else
            atomicAdd(p.doneA + jj, b - a);
#endif
          }
        }
      }
#endif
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
#if !OKC_FAR
  __threadfence();
#endif
  WS_JOIN();
}
#if OKC_WSPW
__device__ void ws_producer(const Params& p, Smem& S, unsigned char* ring) {
  static_assert(OKC_WS && !OKC_WSER && !OKC_EJ && !OKC_WS2 && !OKC_WSRF, "OKC_WSPW: the base WS loop");
  const int lane = threadIdx.x & 31;
  WS_JOIN();
  const int a0 = S.wsr[0], b0 = S.wsr[2], nA = S.wsr[1] - a0, N = nA + (S.wsr[3] - b0);
  if (lane == 0) {
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
    for (int q = 0; q + OKC_NS < N; ++q) {
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));
      ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);
    }
  }
  __syncwarp();
  WS_JOIN();
}
#endif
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
#ifndef OKC_WGSNS
#define OKC_WGSNS 3
#endif
constexpr int WGS_NS = OKC_WGSNS;
constexpr int WGS_NX = OKC_WGSNX;
constexpr int WGS_NT = FT_T / 8;
constexpr int WGS_PIECE = 9216;
constexpr int WGS_XS = WGS_NT * 4096;
constexpr int BW_F = 0, BW_E = WGS_NS, BX_F = 2 * WGS_NS, BX_E = 2 * WGS_NS + WGS_NX;
static_assert(BX_E + WGS_NX <= 24, "WGS barriers");
constexpr int WGS_SLOTS = OKC_WGSDYN ? 320 : 160;
constexpr int WGS_FIXW = WGS_NT * 512;
constexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16;
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
  return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
}
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;
}
constexpr int MF_CE = 0, MF_ARR = 64, MF_EXIT = 66, MF_TK = 68, MF_XR = 128, MF_XRS = 96, MF_DA = 384, MF_INTS = 4096;
static_assert(JMAX <= MF_XRS && MF_DA + 2 * JMAX * 16 <= MF_INTS, "OKC_MFIN flag region");
__device__ __forceinline__ int mf_gen(const Smem& S) {
  int v;
  asm volatile("ld.volatile.shared.s32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(&S.gen)));
  return v;
}
__device__ __forceinline__ int* wgs_xready(const Params& p, const Smem& S) { return p.xready + (OKC_MFIN ? mf_gen(S) * MF_XRS : 0); }
__device__ __forceinline__ int* wgs_doneas(const Params& p, const Smem& S) { return p.doneAs + (OKC_MFIN ? mf_gen(S) * (JMAX * 16) : 0); }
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
#ifdef OKC_WGSAP
constexpr unsigned long long WGS_PA = OKC_WGSAP;
#else
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA);
#endif
#ifdef OKC_WGSBP
constexpr unsigned long long WGS_PB = OKC_WGSBP;
#else
constexpr unsigned long long WGS_PB = wgs_pack8(WGS_CB);
#endif
static_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
#ifndef OKC_WGSLO
#define OKC_WGSLO 0
#endif
#if OKC_WGSLO
constexpr unsigned long long WGS_LPA = OKC_WGSLAP, WGS_LPB = OKC_WGSLBP;
#define WGS_COST(S, pb, cnt) ((int)((((pb) ? ((S).wlo ? WGS_LPB : WGS_PB) : ((S).wlo ? WGS_LPA : WGS_PA)) >> (8 * ((((cnt) + 7) >> 3) - 1))) & 255ull))
#else
#define WGS_COST(S, pb, cnt) wgs_cost((pb), (cnt))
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
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
  const int ue = ((g1 - 1) >> 4) << 4;
  return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
#if OKC_INLR
__device__ __forceinline__ void wgs_ranges(const Params& p, Smem& S);
#else
__device__ void wgs_ranges(const Params& p, Smem& S);
#endif
#if OKC_WGSDYN
__device__ __forceinline__ void wgs_dq_put(Smem& S, int m, uint32_t k) {
  asm volatile("st.volatile.shared.u32 [%0], %1;\n" ::"r"(smem_u32(&S.dq[m & 7])), "r"(((uint32_t)(m + 1) << 16) | k) : "memory");
}
__device__ __forceinline__ int wgs_dq_get(const Smem& S, int m) {
  uint32_t v;
  do {
    asm volatile("ld.volatile.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(&S.dq[m & 7])) : "memory");
  } while ((v >> 16) != ((uint32_t)(m + 1) & 0xFFFFu));
  return (v & 0xFFFFu) == 0xFFFFu ? -1 : (int)(v & 0xFFFFu);
}
__device__ __forceinline__ int wgs_dq_stage(const Smem& S, int k) {
  return ((S.wdq0 + k / (16 / OKC_WGSDC)) << 4) + (k % (16 / OKC_WGSDC)) * OKC_WGSDC;
}
#endif
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
#if OKC_WGSEARLY
  asm volatile("bar.sync 8, 64;\n" ::: "memory");
  asm volatile("bar.arrive 2, %0;\n" ::"n"(NTL) : "memory");
#else
  WS_JOIN();
#endif
  if ((threadIdx.x & 31) != 0) return;
  int ws = 0, n = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const unsigned char* base = pb ? p.wBs : p.wAs;
    auto issue = [&](int gs) {
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      if (n >= WGS_NS) DWAIT(4, true, wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs));
      uint64_t* bar = S.bars + BW_F + ws;
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;
#if OKC_SKEL & 2
      (void)src;
      mbar_arrive1(bar);
#else
      if ((OKC_WGSX & 8192) && j > 0 && S.jE[j - 1] == S.jE[j]) { mbar_arrive1(bar); if (++ws == WGS_NS) { ws = 0; wph ^= 1; } return; }
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
#endif
      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    };
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;
      issue(gs);
    }
#if OKC_WGSDYN
    if (pb) {
#pragma unroll 1
      for (int m = 0;; ++m) {
        int k = atomicAdd(p.ctr + 1, 1);
        if (k >= S.wdqn) k = 0xFFFF;
        wgs_dq_put(S, m, (uint32_t)k);
        if (k == 0xFFFF) break;
        const int s0 = wgs_dq_stage(S, k);
#pragma unroll 1
        for (int st = 0; st < OKC_WGSDC; ++st, ++n) issue(s0 + st);
      }
    }
#endif
  }
}
constexpr int WGS_XROWS = EMAX + 8 * JMAX;
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);
  __syncwarp();
#if OKC_WGSEARLY
  __threadfence_block();
  asm volatile("bar.arrive 8, 64;\n" ::: "memory");
#endif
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
    auto stage = [&](int gs) {
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl;
      if (n >= WGS_NX) DWAIT(5, true, wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs));
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb && !(OKC_WGSX & (8 | 64))) { DWAIT(2, true, while (ld_acquire(wgs_xready(p, S) + j) < npad) __nanosleep(32)); }
      }
      if (pb && !(OKC_WGSX & (8 | 64))) { DWAIT(2, true, while (ld_acquire(wgs_doneas(p, S) + j * 16 + st) < 8) __nanosleep(32)); }
      uint64_t* bar = S.bars + BX_F + xs;
      const uint32_t bytes = (uint32_t)npad * 512u;
      if (OKC_WGSX & 16) {
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
      } else {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                     ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
      }
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    };
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;
      stage(gs);
    }
#if OKC_WGSDYN
    if (pb) {
#pragma unroll 1
      for (int m = 0;; ++m) {
        const int k = wgs_dq_get(S, m);
        if (k < 0) break;
        const int s0 = wgs_dq_stage(S, k);
#pragma unroll 1
        for (int st = 0; st < OKC_WGSDC; ++st, ++n) stage(s0 + st);
      }
    }
#endif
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
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(wgs_xready(p, S) + jj), "r"(e - q) : "memory");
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
        if (!(OKC_WGSX & 2048))
          st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
                       __float2bfloat16(probe_q(v)));
      }
    }
  } else {
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
    const float gsc = p.gsB[e] * TWO62;
#if OKC_YB16
    __nv_bfloat16* y16 = reinterpret_cast<__nv_bfloat16*>(p.ybuf);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      if (tk < cnt && !(OKC_WGSX & 1024)) {
        st_keep_bf16(y16 + ((size_t)(jst + tk) * HD + n0), __float2bfloat16(d4[h] * gsc));
        st_keep_bf16(y16 + ((size_t)(jst + tk) * HD + n0 + 8), __float2bfloat16(d4[2 + h] * gsc));
      }
    }
#else
    const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      if (tk < cnt && !(OKC_WGSX & 1024)) {
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);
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
#if OKC_MFIN
  if (pd.kind == 5) {
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.mfl + MF_CE + pd.slot), "r"(1) : "memory");
    pd.kind = 0;
    return;
  }
#endif
  if (pd.kind == 1) {
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(wgs_doneas(p, S) + j * 16 + (ub >> 1)), "r"(1) : "memory");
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
  }
  if (DF && !(OKC_WGSDYN && pd.kind == 4)) {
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
  for (int nt0 = 0; nt0 < ntt && !(OKC_WGSX & 4096); nt0 += 2) {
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
#if OKC_MFIN
  if (PB) {
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.mfl + MF_CE + mf_gen(S) * 32 + S.jE[j]), "r"(1) : "memory");
  }
#endif
  if (!PB) {
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(wgs_doneas(p, S) + j * 16 + (ub >> 1)), "r"(1) : "memory");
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
#if OKC_SKEL & 1
#pragma unroll
  for (int nt = 0; nt < WGS_NT; ++nt) d[nt][0] = d[nt][1] = d[nt][2] = d[nt][3] = 0.f;
#endif
  constexpr int GS = OKC_WGSGS;
  uint32_t af[2][GS][4];
  int prev = -1;
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * WGS_PIECE;
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    DWAIT(0, threadIdx.x == 0, wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq));
    const unsigned char* pc = pc0 + ws * UNIT_BYTES;
    DWAIT(1, threadIdx.x == 0, wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq));
    if (OKC_DEBUG && threadIdx.x == 0 && p.dbg) {
      unsigned long long* c = p.dbg + gridDim.x * 8 + blockIdx.x * 16;
      if (seq == 0) c[12] = gtimer();
      if (PB && !c[6]) c[6] = gtimer();
    }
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
        for (int jj = 0; jj < GS && !(OKC_SKEL & 1); ++jj) {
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
    for (int nt = 0; nt < NTT && !(OKC_WGSX & 512); ++nt)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
    pd = WgsPend{(PB && OKC_WGSDYN && slot > (int)gridDim.x) ? 4
                 : (((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};
    return;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
  if (!PB) pd = WgsPend{1, u, -1, 0};
#if OKC_MFIN
  else pd = WgsPend{5, u, mf_gen(S) * 32 + S.jE[j], 0};
#endif
}
template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {
  constexpr int UBL = PB ? 4 : 5;
  WgsPend pd{0, 0, 0, 0};
#if OKC_WGSDYN
  int m = 0;
#endif
#pragma unroll 1
  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {
    if (gs >= ge) {
      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
      if (ge == a1 && sp > a0) { gs = a0; ge = sp; }
#if OKC_WGSDYN
      else if (PB) {
        const int k = wgs_dq_get(S, m++);
        if (k < 0) break;
        gs = wgs_dq_stage(S, k);
        ge = gs + OKC_WGSDC;
      }
#endif
      else break;
    }
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
    int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));
#if OKC_WGSDYN
    if (PB && OKC_WGSDC < 16 && u >= S.wdq0) slot = (int)gridDim.x + 1 + (u - S.wdq0);
#endif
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
    acc += (uint32_t)WGS_COST(S, 0, S.jC[j]) << 9;
    accB += (uint32_t)WGS_COST(S, 1, S.jC[j]) << 8;
  }
  S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;
  S.wtot = acc; S.wtotB = accB;
}
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
  const uint32_t cs = (uint32_t)WGS_COST(S, pb, S.jC[lo]);
  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
}
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
#if OKC_WGSDYN
  g1 = c == G - 1 ? (pb ? S.wendB : nj << 9) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
#else
  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
#endif
}
#if OKC_INLR
__device__ __forceinline__
#else
__device__ __noinline__
#endif
void wgs_ranges(const Params& p, Smem& S) {
  const int nj = S.njF + S.njS;
#if OKC_WGSLO
  S.wlo = p.M < OKC_WGSLO;
#endif
  wgs_prefix(S, nj);
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
#if OKC_WGSDYN
  {
    const int G = gridDim.x, nu = nj << 4;
    const int P = min(min(nu, (OKC_WGSDYN * G + 15) >> 4), WGS_SLOTS - G - 1);
    const int sE = (nu - P) << 4, je = sE >> 8;
    if (je < nj) S.wtotB = (uint32_t)S.wcpB[je] + (uint32_t)(sE & 255) * (uint32_t)WGS_COST(S, 1, S.jC[je]);
    S.wdq0 = nu - P;
    S.wdqn = P * (16 / OKC_WGSDC);
    S.wendB = sE;
  }
#endif
  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
}
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 - pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)WGS_COST(S, pb, S.jC[j]);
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
#if OKC_WGS && OKC_WGSFINSS
#if OKC_YB16
#define YB16_NW(...) , __VA_ARGS__
__device__ __forceinline__ void yb16_cols(const uint4& y, const float* nw, float* v) {
  const __nv_bfloat162* y2 = reinterpret_cast<const __nv_bfloat162*>(&y);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(y2[i]);
    v[2 * i] = f.x * nw[2 * i]; v[2 * i + 1] = f.y * nw[2 * i + 1];
  }
}
#else
#define YB16_NW(...)
#endif
#if OKC_MFIN
#define MF_NW(...) , __VA_ARGS__
#else
#define MF_NW(...)
#endif
#if OKC_WGSWARM && !OKC_INLW
__device__ __noinline__
#else
__device__ __forceinline__
#endif
void wgs_final(const float* ybuf, const float* topk_w, __nv_bfloat16* out, const short* pos, float* red, int tk0,
               int tk1, bool dry YB16_NW(const __nv_bfloat16* normw) MF_NW(const Smem& S, const int* ce, int* tkc)) {
  static_assert(HD == NT * 8, "8 columns per thread");
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
#if OKC_YB16
  static_assert(OKC_FIN1R && !(OKC_WGSX & 32), "OKC_YB16 keeps the BF16 rows of the sum-of-squares pass");
  float nw[8];
  {
    const uint4 w = __ldg(reinterpret_cast<const uint4*>(normw) + tid);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(w2[i]);
      nw[2 * i] = 1.f + f.x; nw[2 * i + 1] = 1.f + f.y;
    }
  }
#endif
#if OKC_MFTK
  int itk = 0;
  for (int tk = tk0;; ) {
    if (dry) {
      if (tk > tk0) break;
    } else {
      if (tk1 >= OKC_MFTK) {
        if (tid == 0) *reinterpret_cast<int*>(red + NW * 8 + 8) = atomicAdd(tkc, 1);
        CTA_SYNC();
        tk = *reinterpret_cast<volatile const int*>(red + NW * 8 + 8);
      } else {
        if (itk++ > 0) tk += gridDim.x;
      }
      if (tk >= tk1) break;
    }
#else
  for (int tk = tk0; tk < tk1; tk += gridDim.x) {
#endif
#if OKC_MFIN
    if (!dry) {
      if (tid < 8 && pos[tk * 8 + tid] >= 0) {
        const int e = S.eid[tk * 8 + tid], tot = S.cnt[e], target = 64 * (tot > SK_T ? (tot + FT_T - 1) / FT_T : 1);
        DWAIT(11, tid == 0, for (int n = 0; ld_acquire(ce + e) < target && n < (1 << 22); ++n) {});
      }
      CTA_SYNC();
    }
#endif
    int qv[8];
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) qv[sl] = pos[tk * 8 + sl];
    float ps[8];
#if OKC_YB16
    uint4 yr[8];
#elif OKC_FIN1R
    float4 ya[8], yb[8];
#endif
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
      ps[sl] = 0.f;
#if OKC_YB16
      if (qv[sl] >= 0) {
        yr[sl] = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(ybuf) + (size_t)qv[sl] * HD) + tid);
        float v[8];
        yb16_cols(yr[sl], nw, v);
        ps[sl] = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3] + v[4] * v[4] + v[5] * v[5] + v[6] * v[6] + v[7] * v[7];
      }
#else
      if (qv[sl] >= 0 && !(OKC_WGSX & 32)) {
        const float4* src = reinterpret_cast<const float4*>(ybuf + (size_t)qv[sl] * HD) + tid * 2;
        const float4 a = __ldcg(src), b = __ldcg(src + 1);
#if OKC_FIN1R
        ya[sl] = a; yb[sl] = b;
#endif
        ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
      }
#endif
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
        const float r = topk_w[tk * 8 + sl] * rsqrtf((OKC_WGSX & 32 ? 1.f : red[NW * 8 + sl]) * (1.f / HD) + 1e-8f);
#if OKC_YB16
        float v[8];
        yb16_cols(yr[sl], nw, v);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] += r * v[i];
#else
#if OKC_FIN1R
        static_assert(!(OKC_WGSX & 32), "OKC_FIN1R keeps the rows of the sum-of-squares pass");
        const float4 a = ya[sl], b = yb[sl];
#else
        const float4* src = reinterpret_cast<const float4*>(ybuf + (size_t)qv[sl] * HD) + tid * 2;
        const float4 a = __ldcg(src), b = __ldcg(src + 1);
#endif
        acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;
        acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;
#endif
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
#if OKC_MFTK
    if (dry) ++tk;
#endif
  }
}
#endif
template <bool BIG>
#ifndef OKC_MINB
#define OKC_MINB 1
#endif
#ifndef OKC_CPS
#define OKC_CPS 1
#endif
__global__ void __launch_bounds__(NTL, OKC_MINB) moe_fused(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  const int tid = threadIdx.x;
  DBG(0);
  if (OKC_DEBUG && tid == 0) DBGXS(9, clock64());
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#if OKC_WS
  if (tid >= NT) {
#if OKC_WSPW
    if (tid >= NT + 32) { ws_producer(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }
#endif
    ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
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
      if (i < p.M * 8) { e = __ldg(p.topk_ids + i) - p.lo; if (e < 0 || e >= p.nloc) e = -1; }
      const unsigned peers = __match_any_sync(0xffffffffu, e);
      if (e >= 0 && ln == __ffs(peers) - 1) atomicAdd(&S.fcnt[e], __popc(peers));
    }
    __syncwarp();
    int jincl = (S.fcnt[ln] + SK_T - 1) / SK_T;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, jincl, d); if (ln >= d) jincl += v; }
    const int njob = __shfl_sync(0xffffffffu, jincl, 31);
#if OKC_EJ
    const int nS1 = ej_jobs(njob) * RB_A;
#else
    const int nS1 = njob * RB_A - dyn_pool(njob * RB_A, gridDim.x);
#endif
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
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, OKC_WSPW == 1 ? 1 : NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, (OKC_WSB && !OKC_WSNB) ? 1 : NW); mbar_init(S.wsre + k, 1); }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (ln < E8) { const int e = ev0 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    if (ln + 32 < E8) { const int e = ev1 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    for (int i = ln + 64; i < E8; i += 32) {
      const int e = __ldg(p.topk_ids + i) - p.lo;
      if (e >= 0 && e < p.nloc) m |= 1u << e;
    }
    m = __reduce_or_sync(0xffffffffu, m);
#endif
    if (ln == 0) {
#if OKC_SPLIT || !OKC_F1EARLY
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, OKC_WSPW == 1 ? 1 : NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, (OKC_WSB && !OKC_WSNB) ? 1 : NW); mbar_init(S.wsre + k, 1); }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
#if OKC_SPLIT
      const int v0 = v01, n = n1;
#else
#if OKC_EJ
      const int nS = ej_jobs(__popc(m)) * RB_A;
#else
      const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);
#endif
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
#if OKC_SKEL & 2
        (void)src; (void)slot;
        mbar_arrive1(S.bars + i);
#else
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_BYTES) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                     ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(S.bars + i)) L2H_ARG : "memory");
#endif
      }
      S.preissued = n > 0 ? n : 0;
    }
  }
#endif
  for (int li = blockIdx.x * NT + tid; !OKC_NOXPF2 && li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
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
#if !FAST1_ON
#if OKC_WGS
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
#else
    for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#endif
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    S.preissued = 0;
#endif
    S.seq = 0;
    S.fseq = 0;
    S.preissuedB = 0;
    S.xbuf_ptr = xbuf;
#if OKC_WGSDYN
    for (int i = 0; i < 8; ++i) S.dq[i] = 0u;
#endif
#if OKC_MFIN
    const int gen = atomicInc(reinterpret_cast<unsigned*>(p.mfl + MF_EXIT), 2u * gridDim.x - 1u) >= gridDim.x ? 1 : 0;
#else
    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
#endif
    S.gen = gen;
    S.ssp = (gen & 1) ? p.ss1 : p.ss;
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
#if OKC_MFIN
  {
    const int o = 1 - S.gen;
    for (int i = blockIdx.x * NT + tid; i < 34 + MF_XRS + JMAX * 16; i += gridDim.x * NT) {
      if (i < 32) p.mfl[MF_CE + o * 32 + i] = 0;
      else if (i < 34) { if (i == 32 + o) { p.mfl[MF_ARR + o] = 0; p.mfl[MF_TK + o] = 0; } }
      else if (i < 34 + MF_XRS) p.mfl[MF_XR + o * MF_XRS + (i - 34)] = 0;
      else p.mfl[MF_DA + o * (JMAX * 16) + (i - 34 - MF_XRS)] = 0;
    }
  }
#else
  {
    float* other = (S.gen & 1) ? p.ss : p.ss1;
    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
  }
#endif
#if OKC_WS
  if (tid == 0) {
    const int G = gridDim.x, c = blockIdx.x;
    const float rG = __fdividef(1.f, (float)G);
    const int nA = S.njS * RB_A, nB = S.njS * RB_B;
#if OKC_EJ
    const int je = ej_jobs(S.njS), eA = je * RB_A, eB = je * RB_B;
    S.wsr[0] = muldiv_g(eA, c, G, rG); S.wsr[1] = muldiv_g(eA, c + 1, G, rG);
    S.wsr[2] = eA + muldiv_g(nA - eA, c, G, rG); S.wsr[3] = eA + muldiv_g(nA - eA, c + 1, G, rG);
    S.wsr[4] = muldiv_g(eB, c, G, rG); S.wsr[5] = muldiv_g(eB, c + 1, G, rG);
    S.wsr[6] = eB + muldiv_g(nB - eB, c, G, rG); S.wsr[7] = eB + muldiv_g(nB - eB, c + 1, G, rG);
    S.ejf = 0;
#else
    S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);
    S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);
#endif
  }
  WS_JOIN();
#endif
#if OKC_WGS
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
  if (OKC_DEBUG && tid == 0) { DBGXS(7, S.wgr[1] - S.wgr[0]); DBGXS(8, S.wgr[3] - S.wgr[2]); }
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
    qvp[s] = hasp ? (int)S.pos[tkp * 8 + s] : -1;
    wvp[s] = (qvp[s] >= 0) ? __ldg(p.topk_w + tkp * 8 + s) : 0.f;
  }
#endif
#if OKC_MFIN
  static_assert(OKC_WGS && OKC_WGSFINSS && !OKC_WGSDYN && !OKC_YB16, "OKC_MFIN: MAIN's final pass, no pool");
#if OKC_MFWARM && OKC_WGSWARM
  CTA_SYNC();
  if (tid == 0) S.warm = atomicAdd(p.mfl + MF_ARR + S.gen, 1) < OKC_WGSWARM;
  CTA_SYNC();
  if (S.warm && p.M > 0) wgs_final(p.ybuf, p.topk_w, p.out, S.pos, reinterpret_cast<float*>(xbuf), 0, 1, true, S, p.mfl + MF_CE + S.gen * 32, p.mfl + MF_TK + S.gen);
#endif
  CTA_SYNC();
  DBG(4);
#else
  CTA_SYNC();
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    REL_FENCE();
    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
#if OKC_WGS && OKC_WGSFINSS && OKC_WGSWARM
    S.warm = old < OKC_WGSWARM && old < (int)gridDim.x - 1;
  }
  CTA_SYNC();
  if (!OKC_WGSWNO && S.warm && p.M > 0) wgs_final(p.ybuf, p.topk_w, p.out, S.pos, reinterpret_cast<float*>(xbuf), 0, 1, true YB16_NW(p.normw));
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
#endif
    DWAIT(11, true, while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64));
  }
  CTA_SYNC();
  DBG(4);
  {
    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
    if (i0 < 2) p.ctr[i0] = 0;
    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
#if OKC_WGS
    for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;
    for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
#endif
#if OKC_DF
    const int nj = S.njF + S.njS, rows = nj > 0 ? S.jS[nj - 1] + S.jC[nj - 1] : 0;
    for (int i = i0; i < rows * (ID / 8); i += G * NT)
      reinterpret_cast<uint4*>(p.inter)[i] = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
#endif
  }
#endif
  if (OKC_WGSX & 256) return;
#if OKC_WGS && OKC_WGSFINSS
  wgs_final(p.ybuf, p.topk_w, p.out, S.pos, reinterpret_cast<float*>(xbuf), blockIdx.x, p.M, false YB16_NW(p.normw) MF_NW(S, p.mfl + MF_CE + S.gen * 32, p.mfl + MF_TK + S.gen));
#elif OKC_FINCOL
  constexpr int FSEG = HD / (NT * 4);
  int it0 = blockIdx.x;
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
  if (OKC_DEBUG && tid == 0) DBGXS(10, clock64());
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
#if OKC_TINY && OKC_CPS > 1
  return base + xa;
#endif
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
  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
#if OKC_WGS && OKC_RLOAD
  TORCH_CHECK(((uintptr_t)ids.data_ptr() & 15) == 0 && ids.is_contiguous(), "topk_ids must be 16 B aligned and contiguous");
#endif
  int* ib = (int*)scratch[0].data_ptr();
  p.ctr = ib; p.doneA = ib + 8;
  p.ss = (float*)scratch[1].data_ptr();
  TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + okc::EMAX, "scratch[0] needs the second ss copy");
  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
  p.ybuf = p.ss + okc::EMAX;
  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
#if OKC_DF
  TORCH_CHECK(p.M * 8 <= okc::DF_ROWS, "OKC_DF: more entries than marked rows");
  p.inter += (size_t)scratch[2].numel() - (size_t)okc::DF_ROWS * okc::HD;
#endif
#if OKC_WGS
  TORCH_CHECK((size_t)scratch[2].numel() >= ((size_t)okc::EMAX + 2 * (size_t)okc::WGS_XROWS) * okc::HD,
              "OKC_WGS needs xA / xB after inter (scratch[2])");
  p.xA = p.inter + (size_t)okc::EMAX * okc::HD;
  p.xB = p.xA + (size_t)okc::WGS_XROWS * okc::HD;
  p.xready = ib + 8 + 512;
  p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)okc::EMAX * okc::HD + (size_t)2 * okc::WGS_SLOTS * 4 * okc::WGS_FIXW) + 2 * okc::WGS_SLOTS * 4;
#if OKC_MFIN
  TORCH_CHECK((size_t)scratch[0].numel() >= (size_t)(8 + 1024 + okc::EMAX + okc::MF_INTS), "OKC_MFIN: scratch[0] needs the flag region");
  p.mfl = ib + 8 + 1024 + okc::EMAX;
  p.xready = p.mfl + okc::MF_XR;
  p.doneAs = p.mfl + okc::MF_DA;
#endif
#else
  p.xA = p.xB = nullptr;
  p.xready = nullptr;
  p.doneAs = nullptr;
#endif
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.dbg = scratch.size() > 3 ? (unsigned long long*)scratch[3].data_ptr() : nullptr;
  static bool attr = false;
  size_t sm = okc_smem_bytes();
  if (!attr) {
    cudaError_t e0 = cudaFuncSetAttribute(okc::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    cudaError_t e1 = cudaFuncSetAttribute(okc::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    (void)e0; (void)e1;
#if OKC_CPS > 1
    cudaFuncSetAttribute(okc::moe_fused<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(okc::moe_fused<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
#endif
    attr = true;
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (g_okc_pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)(grid * OKC_CPS));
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
'''
BW_SRC = r'''#include <cuda_runtime.h>
#include <stdint.h>
namespace bw {
template <int NS>
__global__ void __launch_bounds__(256, 1) tma_kernel(const uint4* __restrict__ src, size_t n16, unsigned* out) {
  extern __shared__ __align__(128) uint4 sm[];
  __shared__ __align__(8) uint64_t full[NS];
  const int tid = threadIdx.x;
  constexpr int ST16 = 1024;
  const size_t stages = n16 / ST16;
  const size_t per = (stages + gridDim.x - 1) / gridDim.x;
  const size_t s0 = blockIdx.x * per, s1 = s0 + per < stages ? s0 + per : stages;
  if (tid == 0) {
    for (int k = 0; k < NS; ++k) {
      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[k]);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(b));
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::);
  }
  __syncthreads();
  auto issue = [&](size_t s, int slot) {
    if (s < s1) {
      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);
      uint32_t d = (uint32_t)__cvta_generic_to_shared(sm + slot * ST16);
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(b), "r"(16384));
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(d), "l"(src + s * ST16), "r"(16384), "r"(b) : "memory");
    }
  };
  if (tid == 0)
    for (int k = 0; k < NS; ++k) issue(s0 + k, k);
  unsigned acc = 0;
  for (size_t s = s0; s < s1; ++s) {
    const int slot = (int)((s - s0) % NS);
    const uint32_t phase = (uint32_t)(((s - s0) / NS) & 1);
    uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);
    asm volatile(
        "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
        ::"r"(b), "r"(phase));
    const uint4* st = sm + slot * ST16;
#pragma unroll
    for (int k = 0; k < 4; ++k) { uint4 v = st[k * 256 + tid]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    __syncthreads();
    if (tid == 0) issue(s + NS, slot);
  }
  if (acc == 0x12345678u) out[0] = acc;
}
template <int SB, int NS, int P, bool MIX>
__global__ void __launch_bounds__(256) tma2_kernel(const uint4* __restrict__ src, size_t n16, unsigned* out) {
  extern __shared__ __align__(128) uint4 sm[];
  __shared__ __align__(8) uint64_t full[NS];
  const int tid = threadIdx.x;
  constexpr int ST16 = SB / 16;
  const size_t stages = n16 / ST16;
  const size_t per = (stages + gridDim.x - 1) / gridDim.x;
  const size_t s0 = blockIdx.x * per, s1 = s0 + per < stages ? s0 + per : stages;
  if (tid == 0) {
    for (int k = 0; k < NS; ++k) {
      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[k]);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(b), "r"(MIX ? 257 : 1));
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::);
  }
  __syncthreads();
  auto issue = [&](size_t s, int slot) {
    if (s < s1) {
      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);
      constexpr int TB = MIX ? SB / 2 : SB;
      if (tid == 0) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(b), "r"(TB));
        for (int k = 0; k < P; ++k) {
          uint32_t d = (uint32_t)__cvta_generic_to_shared(sm + slot * ST16 + k * (TB / 16 / P));
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                       ::"r"(d), "l"(src + s * ST16 + k * (TB / 16 / P)), "r"(TB / P), "r"(b) : "memory");
        }
      }
      if (MIX) {
        for (int i = tid; i < (SB - TB) / 16; i += 256) {
          uint32_t d = (uint32_t)__cvta_generic_to_shared(sm + slot * ST16 + TB / 16 + i);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src + s * ST16 + TB / 16 + i));
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(b) : "memory");
      }
    } else if (MIX) {
      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);
      (void)b;
    }
  };
  for (int k = 0; k < NS; ++k) issue(s0 + k, k);
  unsigned acc = 0;
  for (size_t s = s0; s < s1; ++s) {
    const int slot = (int)((s - s0) % NS);
    const uint32_t phase = (uint32_t)(((s - s0) / NS) & 1);
    uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);
    asm volatile(
        "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
        ::"r"(b), "r"(phase));
    const uint4* st = sm + slot * ST16;
    for (int k = tid; k < ST16; k += 256) { uint4 v = st[k]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    __syncthreads();
    issue(s + NS, slot);
  }
  if (acc == 0x12345678u) out[0] = acc;
}
}
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
void bw_run(torch::Tensor src, torch::Tensor out, int64_t mode, int64_t grid) {
  const uint4* p = (const uint4*)src.data_ptr();
  size_t n16 = src.numel() * src.element_size() / 16;
  unsigned* o = (unsigned*)out.data_ptr();
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  switch (mode) {
    case 5: {
      size_t sm = 6 * 16384;
      cudaFuncSetAttribute(bw::tma_kernel<6>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma_kernel<6><<<(int)grid, 256, sm, st>>>(p, n16, o); break;
    }
    case 8: { constexpr int SB = 32768, NS = 4; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 12: { constexpr int SB = 16384, NS = 4; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid * 2, 256, sm, st>>>(p, n16, o); break; }
    case 16: { constexpr int SB = 36864, NS = 5; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 17: { constexpr int SB = 36864, NS = 4; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 18: { constexpr int SB = 36864, NS = 4; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 2, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 2, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 19: { constexpr int SB = 36864, NS = 3; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 20: { constexpr int SB = 32768, NS = 5; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 21: { constexpr int SB = 16384, NS = 8; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 22: { constexpr int SB = 16384, NS = 4; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 23: { constexpr int SB = 16384, NS = 6; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 24: { constexpr int SB = 36864, NS = 2; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid * 2, 256, sm, st>>>(p, n16, o); break; }
  }
}
'''
CPP_SRC = r'''#include <torch/extension.h>
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);
void okc_set_pdl(int64_t on);
'''
_EXTS = {}
def _key(defines=None):
    defines = tuple(MAIN_DEFINES if defines is None else defines)
    if DQ7 and "-DOKC_DQ7=1" not in defines:
        defines = defines + ("-DOKC_DQ7=1",)
    return defines
def _spec(defines, cap):
    src = CUDA_SRC
    defs = [d for d in defines if not d.startswith("@")]
    if cap[0] < 9:
        defs = [d for d in defs if not d.startswith("-DOKC_NS=") and not d.startswith("-DOKC_NSF=")]
    for d in defines:
        if d.startswith("@"):
            src = ALT_SRCS[d[1:]]
    major, minor = cap
    arch = f"{major}{minor}" + ("a" if major == 9 else "")
    tag = "_".join(d.replace("=", "").replace("-D", "").replace("@", "src").lower() for d in defines) or "main"
    h = hashlib.sha256(src.encode()).hexdigest()[:10]
    flags = ["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-lineinfo",
             *([] if any(d.startswith("-DOKC_NS=") for d in defs) else [f"-DOKC_NS={MAIN_NS if major >= 9 else 1}"]),
             *([] if any(d.startswith("-DOKC_NSF=") for d in defs) else [f"-DOKC_NSF={3 if major >= 9 else 1}"]), *defs]
    name = f"okc_moe_w4a16_{h}_{tag}_sm{arch}"
    if len(name) > 190:
        name = f"okc_moe_w4a16_{h}_{hashlib.sha256(tag.encode()).hexdigest()[:12]}_sm{arch}"
    return name, src, flags
def _ext(defines=None):
    defines = _key(defines)
    if defines not in _EXTS:
        name, src, flags = _spec(defines, torch.cuda.get_device_capability())
        _EXTS[defines] = load_inline(
            name=name,
            cpp_sources=CPP_SRC,
            cuda_sources=src,
            functions=["okc_run", "okc_set_pdl"],
            extra_cuda_cflags=flags,
            verbose=False,
        )
        _EXTS[defines].okc_set_pdl(1 if PDL else 0)
    return _EXTS[defines]
def _scales_prmt_exact(*sfs):
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True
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
    assert sorted(pos.values()) == list(range(32))
    return pos
_POS = _stored_pos()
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
def _pack_scales(sf, rows):
    s = sf.view(torch.uint8).index_select(0, rows)
    R = s.shape[0]
    nb = R // 16
    s = s.view(nb, 2, 8, 8, 8, 4)
    s = s.permute(0, 3, 2, 5, 4, 1)
    return s.contiguous().view(-1)
def _fat_order(codes, scales):
    nub = codes.numel() // (16 * 8 * 8 * 32 * 4)
    c = codes.view(nub, 16, 8, 2, 4, 32, 4).permute(0, 2, 3, 1, 4, 5, 6).contiguous()
    c = c.view(torch.uint8).view(nub, 16, 32768)
    s = scales.view(nub, 16, 8, 32, 2, 4, 2).permute(0, 2, 4, 1, 3, 5, 6).contiguous().view(nub, 16, 4096)
    return torch.cat([c, s], dim=2).contiguous().view(-1)
def _unit_order(codes, scales):
    nblk = codes.numel() // (8 * 8 * 32 * 4)
    c = codes.contiguous().view(torch.uint8).view(nblk, 32768)
    s = scales.contiguous().view(nblk, 4096)
    return torch.cat([c, s], dim=1).contiguous().view(-1)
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
def _wgs_copy(codes, sf, rows):
    wn = _pack_codes_nat(_kperm_codes(codes), rows)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4)
    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
    w = w.view(nub, 4, 4, 16, 4, 4, 32)
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows)
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)
    s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)
def _main_defines(sfx):
    if not sfx and "-DOKC_WGS=1" in tuple(MAIN_DEFINES):
        return MAIN_FALLBACK_DEFINES
    return MAIN_DEFINES
def _wgs_on():
    return any("-DOKC_WGS=1" in tuple(d) for d in (MAIN_DEFINES, TINY_DEFINES, TINY2_DEFINES, MID_DEFINES))
def prepare(weights):
    dev = weights["w13"].device
    lo, cnt = LOCAL_START, LOCAL_EXPERTS
    I = weights["w13"].shape[1] // 2
    H = weights["w2"].shape[1]
    assert I == HIDDEN and H == HIDDEN
    assert weights["post_norm_w"].dtype == torch.bfloat16
    assert weights["w13_gs"].dtype == torch.float32 and weights["w2_gs"].dtype == torch.float32
    rb = torch.arange(I // 8, device=dev)
    g = torch.arange(8, device=dev)
    rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
    rowsB = torch.arange(H, device=dev)
    wA, sA, wB, sB = [], [], [], []
    for e in range(lo, lo + cnt):
        wA.append(_pack_codes(weights["w13"][e], rowsA))
        sA.append(_pack_scales(weights["w13_sf"][e], rowsA))
        wB.append(_pack_codes(weights["w2"][e], rowsB))
        sB.append(_pack_scales(weights["w2_sf"][e], rowsB))
    lut = (torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float()
           * 2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    lut = (lut | (lut << 16)).to(torch.int32)
    state = {
        "w": [torch.cat(wA), torch.cat(sA), weights["w13_gs"][lo:lo + cnt].contiguous(),
              torch.cat(wB), torch.cat(sB), weights["w2_gs"][lo:lo + cnt].contiguous(),
              lut.contiguous(), weights["post_norm_w"].contiguous(),
              torch.cat([_fat_order(a, b) for a, b in zip(wA, sA)]), torch.cat([_fat_order(a, b) for a, b in zip(wB, sB)]),
              torch.cat([_unit_order(a, b) for a, b in zip(wA, sA)]), torch.cat([_unit_order(a, b) for a, b in zip(wB, sB)])],
        "lo": lo, "cnt": cnt, "scratch": _make_scratch(dev),
        "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
    }
    if _wgs_on():
        state["w"].append(torch.cat([_wgs_copy(weights["w13"][e], weights["w13_sf"][e], _kperm_rows(rowsA)) for e in range(lo, lo + cnt)]))
        state["w"].append(torch.cat([_wgs_copy(weights["w2"][e], weights["w2_sf"][e], rowsB) for e in range(lo, lo + cnt)]))
    prmt = PRMT_SCALES and _scales_prmt_exact(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
    state["sfx"] = ("-DOKC_PRMTSC=1",) if prmt else ()
    mods = [tuple(_main_defines(state["sfx"])) + state["sfx"]]
    for d in (TINY_DEFINES, TINY2_DEFINES, MID_DEFINES):
        if d and (state["sfx"] or "-DOKC_WGS=1" not in tuple(d)):
            mods.append(tuple(d) + state["sfx"])
    for d in mods:
        _ext(d)
    torch.cuda.synchronize()
    if DIAG:
        _diag(state, weights)
    return state
def _marked_inter(dev):
    n = EMAX + 2 * WGS_XROWS
    inter = torch.zeros((n + DF_ROWS) * HIDDEN, dtype=torch.bfloat16, device=dev)
    inter[n * HIDDEN:].view(torch.int16).fill_(-1)
    return inter
def _make_scratch(dev):
    return [torch.zeros(8 + 1024 + EMAX + 4096, dtype=torch.int32, device=dev),
            torch.zeros(EMAX + EMAX * HIDDEN + WGS_FIXF, dtype=torch.float32, device=dev),
            _marked_inter(dev)]
def kernel_fn(data, state):
    cfg = data["config"]
    x = data["hidden_states"].contiguous()
    M = x.shape[0]
    assert cfg["local_start"] == state["lo"] and cfg["local_count"] == state["cnt"]
    ids = data["topk_ids"].to(torch.int32).contiguous()
    if ids.data_ptr() & 15:
        ids = ids.clone()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    out = torch.empty((M, HIDDEN), dtype=torch.bfloat16, device=x.device)
    sfx = state.get("sfx", ())
    if TINY_DEFINES and M <= TINY_MAX_M:
        ext = _ext(tuple(TINY_DEFINES) + sfx)
    elif TINY2_DEFINES and M <= TINY2_MAX_M and (sfx or "-DOKC_WGS=1" not in tuple(TINY2_DEFINES)):
        ext = _ext(tuple(TINY2_DEFINES) + sfx)
    elif MID_DEFINES and M <= MID_MAX_M:
        ext = _ext(tuple(MID_DEFINES) + sfx)
    else:
        ext = _ext(tuple(_main_defines(sfx)) + sfx)
    for m0 in range(0, M, CHUNK_TOKENS):
        m1 = min(M, m0 + CHUNK_TOKENS)
        ext.okc_run(state["w"], state["scratch"], x[m0:m1], ids[m0:m1], tw[m0:m1], out[m0:m1],
                    state["lo"], state["cnt"], state["grid"])
    return out
def _gen_input(bs, seed, dev):
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((bs, HIDDEN), generator=gen, device=dev).to(torch.bfloat16)
    scores = torch.rand((bs, N_EXPERTS_TOTAL), generator=gen, device=dev)
    z = torch.randn((N_EXPERTS_TOTAL,), generator=gen, device=dev)
    u = torch.rand((N_EXPERTS_TOTAL,), generator=gen, device=dev).clamp(min=1e-12)
    scores = scores + 0.03 * z / (-u.log()).sqrt()
    routed = scores.topk(TOP_K, dim=-1)
    ids = routed.indices
    pairs = torch.bincount((ids // LOCAL_EXPERTS).flatten(), minlength=TOP_K)
    ids = (ids - LOCAL_EXPERTS * pairs.argmax()) % N_EXPERTS_TOTAL
    return {"hidden_states": x, "topk_ids": ids.to(torch.int32),
            "topk_weights": (routed.values / routed.values.sum(-1, keepdim=True)).float(),
            "config": {"bs": bs, "d_hidden": HIDDEN, "d_expert": HIDDEN, "n_experts": N_EXPERTS_TOTAL, "local_start": LOCAL_START,
                       "local_count": LOCAL_EXPERTS, "top_k": TOP_K, "sharding": SHARDING}}
def _time_graph(fn, reps=40):
    dev = torch.device("cuda")
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device=dev)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ts = []
    for _ in range(reps):
        flush.add_(1)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000.0)
    ts.sort()
    del g
    return ts[len(ts) // 2], ts[0]
def _diag_bw(state):
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major == 9 else "")
    ext = load_inline(name=f"okc_bw_v216x_sm{arch}", cpp_sources="#include <torch/extension.h>\nvoid bw_run(torch::Tensor src, torch::Tensor out, int64_t mode, int64_t grid);",
                      cuda_sources=BW_SRC, functions=["bw_run"],
                      extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"], verbose=False)
    src = state["w"][0]
    nbytes = src.numel() * src.element_size()
    out = torch.zeros(4, dtype=torch.int32, device=src.device)
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device=src.device)
    names = {5: "tma 6x16KB", 8: "tma 4x32KB", 12: "tma 4x16KB 2cta/sm", 16: "tma 5x36KB",
             17: "tma 4x36KB", 18: "tma 4x36KB as 2x18KB", 19: "tma 3x36KB", 20: "tma 5x32KB", 21: "tma2 8x16KB",
             22: "tma2 4x16KB", 23: "tma2 6x16KB", 24: "tma 2x36KB 2cta/sm"}
    for mode in DIAG_BW_MODES:
        if mode >= 5 and mode != 7 and major < 9:
            continue
        ts = []
        for _ in range(5):
            flush.add_(1)
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            ext.bw_run(src, out, mode, state["grid"])
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1) * 1000.0)
        ts.sort()
        print(f"[diag-bw] {names[mode]:18s}: {ts[2]:8.1f} us  {nbytes / ts[2] / 1e6:6.2f} TB/s", flush=True)
def _diag(state, weights):
    import time
    dev = weights["w13"].device
    t0 = time.time()
    if DIAG_BW:
        try:
            _diag_bw(state)
        except Exception as ex:
            print(f"[diag-bw] failed: {ex}", flush=True)
    shapes = [1, 16, 32, 8, 128, 256]
    variants = {"main": tuple(MAIN_DEFINES)}
    variants.update(DIAG_VARIANTS)
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_ext, [d for d in variants.values() if tuple(d) not in _EXTS]))
    print(f"[diag] compiled {len(variants)} variants in {time.time() - t0:.0f}s", flush=True)
    lines = []
    for bs in shapes:
        d = _gen_input(bs, 1234 + bs, dev)
        ids = d["topk_ids"]
        touched = int(torch.unique(ids[(ids >= 0) & (ids < LOCAL_EXPERTS)]).numel())
        row = [f"bs={bs:3d} touched={touched:2d}"]
        for name, defs in variants.items():
            ext = _ext(defs)
            x = d["hidden_states"]
            idt = ids.to(torch.int32).contiguous()
            tw = d["topk_weights"].float().contiguous()
            out = torch.empty((bs, HIDDEN), dtype=torch.bfloat16, device=dev)
            def fn():
                ext.okc_run(state["w"], state["scratch"], x, idt, tw, out, LOCAL_START, LOCAL_EXPERTS, state["grid"])
            med, mn = _time_graph(fn)
            row.append(f"{name}: {med:7.1f}us ({touched * 28.31 / med:4.2f} TB/s)")
        lines.append("  ".join(row))
        print("[diag] " + lines[-1], flush=True)
    for dbgname in [k for k, v in variants.items() if "-DOKC_DEBUG=1" in v]:
        ext = _ext(variants[dbgname])
        G = state["grid"]
        dbg = torch.zeros(G * 8 + G * 8 * 4, dtype=torch.int64, device=dev)
        sc = list(state["scratch"]) + [dbg]
        names = ["start", "routed", "A done", "B done", "barrier", "final"]
        for bs in shapes:
            d = _gen_input(bs, 1234 + bs, dev)
            x = d["hidden_states"]
            idt = d["topk_ids"].to(torch.int32).contiguous()
            tw = d["topk_weights"].float().contiguous()
            out = torch.empty((bs, HIDDEN), dtype=torch.bfloat16, device=dev)
            flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device=dev)
            for _ in range(3):
                flush.add_(1)
                dbg.zero_()
                torch.cuda.synchronize()
                ext.okc_run(state["w"], sc, x, idt, tw, out, LOCAL_START, LOCAL_EXPERTS, G)
                torch.cuda.synchronize()
            tt = dbg[:G * 8].view(G, 8).cpu().double()
            t00 = tt[:, 0][tt[:, 0] > 0].min()
            parts = []
            for k, n in enumerate(names):
                col = tt[:, k][tt[:, k] > 0]
                if col.numel():
                    parts.append(f"{n} {(col.min() - t00) / 1000:.1f}-{(col.max() - t00) / 1000:.1f}")
            print(f"[diag] timeline {dbgname} bs={bs}: " + "  ".join(parts), flush=True)
    print(f"[diag] total {time.time() - t0:.0f}s", flush=True)
ALT_SRCS["helper0"] = r'''#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
#ifndef OKC_DEBUG
#define OKC_DEBUG 0
#endif
#ifndef OKC_USE_TMA
#define OKC_USE_TMA 1
#endif
#ifndef OKC_NACC
#define OKC_NACC 2
#endif
#ifndef OKC_RLOAD
#define OKC_RLOAD 1
#endif
#ifndef OKC_F1EARLY
#define OKC_F1EARLY 1
#endif
#ifndef OKC_WGSFINSS
#define OKC_WGSFINSS 1
#endif
#ifndef OKC_FINCOL
#define OKC_FINCOL 1
#endif
#ifndef OKC_WGMIN
#define OKC_WGMIN 9
#endif
#ifndef OKC_XPRE
#define OKC_XPRE 1
#endif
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
#ifndef OKC_SPLIT
#define OKC_SPLIT 0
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
#ifndef OKC_FCOSTB
#define OKC_FCOSTB 40
#endif
#ifndef OKC_WS
#define OKC_WS 0
#endif
#ifndef OKC_EJ
#define OKC_EJ 0
#endif
#ifndef OKC_NOXPF2
#define OKC_NOXPF2 0
#endif
#ifndef OKC_DFNS
#define OKC_DFNS 32
#endif
#ifndef OKC_DF
#define OKC_DF 0
#endif
#ifndef OKC_FAR
#define OKC_FAR 0
#endif
#if OKC_FAR
#define REL_FENCE() asm volatile("fence.acq_rel.gpu;\n" ::: "memory")
#define REL_SYNCWARP() do { __syncwarp(); if ((threadIdx.x & 31) == 0) REL_FENCE(); } while (0)
#else
#define REL_FENCE() __threadfence()
#define REL_SYNCWARP() do { __threadfence(); __syncwarp(); } while (0)
#endif
#ifndef OKC_WSP1
#define OKC_WSP1 0
#endif
#ifndef OKC_NOWB
#define OKC_NOWB 0
#endif
#ifndef OKC_WSPW
#define OKC_WSPW 0
#endif
#ifndef OKC_WSX2
#define OKC_WSX2 0
#endif
#ifndef OKC_WS2
#define OKC_WS2 0
#endif
#ifndef OKC_WSDRY
#define OKC_WSDRY 0
#endif
#ifndef OKC_EJPF
#define OKC_EJPF 0
#endif
#ifndef OKC_EJG
#define OKC_EJG 0
#endif
#ifndef OKC_WGSX
#define OKC_WGSX 0
#endif
#ifndef OKC_SKEL
#define OKC_SKEL 0
#endif
#ifndef OKC_WGS
#define OKC_WGS 0
#endif
#define SILU_DIV(a, b) __fdividef((a), (b))
#ifndef OKC_UWARP
#define OKC_UWARP 1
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
#define OKC_FINPF 0
#endif
#ifndef OKC_BD
#define OKC_BD 0
#endif
#ifndef OKC_WSNR
#define OKC_WSNR 4
#endif
#ifndef OKC_NOLOAD
#define OKC_NOLOAD 0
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
constexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? (OKC_WSPW ? 64 : 32) : 0);
#ifndef OKC_WSH0
#define OKC_WSH0 0
#endif
#if OKC_WSH0
#define TIDX ((int)((threadIdx.x + NT) % NTL))
#else
#define TIDX ((int)threadIdx.x)
#endif
constexpr int NRB = OKC_WS ? OKC_WSNR : 2;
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
constexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;
constexpr int DF_ROWS = 256;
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
};
#ifndef OKC_WSNB
#define OKC_WSNB 0
#endif
#ifndef OKC_WSER
#define OKC_WSER 0
#endif
struct Smem {
  uint32_t lut[256];
#if !OKC_WGS
  float red[NRB][NW][32][RED_W];
#else
  float red[1][1][1][RED_W];
#endif
#if OKC_WS
  uint64_t wse[8], wsrf[8], wsre[8];
  int wsr[OKC_EJ ? 8 : 4];
#if OKC_EJ
  int ejf;
#endif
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
  int njF, njS;
  int gen;
  float* ssp;
  int uslot[8];
  int dync[JMAX];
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
#if OKC_EJ
__device__ __forceinline__ int ej_jobs(int nj) { return nj < 2 ? nj : min(nj - 1, max(1, (nj * OKC_EJ + 4) >> 3)); }
__device__ __forceinline__ int ws_unit(const int* r, int i) { const int nE = r[1] - r[0]; return i < nE ? r[0] + i : r[2] + (i - nE); }
#endif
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
#if OKC_SKEL & 1
  (void)c; (void)a0; (void)a1; (void)a2; (void)a3;
  asm volatile("" ::"r"(b0), "r"(b1));
#else
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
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
#define DBGX(k, v) do { if (OKC_DEBUG && p.dbg) p.dbg[gridDim.x * 8 + blockIdx.x * 16 + (k)] += (unsigned long long)(v); } while (0)
#define DBGXS(k, v) do { if (OKC_DEBUG && p.dbg) p.dbg[gridDim.x * 8 + blockIdx.x * 16 + (k)] = (unsigned long long)(v); } while (0)
#if OKC_DEBUG
#define DWAIT(k, cond, stmt) do { const long long dw0_ = clock64(); stmt; if (cond) DBGX(k, clock64() - dw0_); } while (0)
#else
#define DWAIT(k, cond, stmt) do { stmt; } while (0)
#endif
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
__device__ void early_issue(const Params& p, Smem& S);
__device__ void route(const Params& p, Smem& S) {
  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
#if OKC_RLOAD && OKC_WGS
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
#if OKC_SKEL & 2
  (void)src; (void)slot;
  mbar_arrive1(bar);
#else
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
#endif
}
template <bool PB>
__device__ __forceinline__ void ring_issue_all(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
  if (TIDX == 0) ring_issue<PB>(p, S, v, slot, bar);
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
#if OKC_DF
__device__ __forceinline__ uint32_t df_unwritten(const uint4& v) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  uint32_t r = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) r |= (uint32_t)((w[i] & 0xFFFFu) == 0xFFFFu) | (uint32_t)((w[i] >> 16) == 0xFFFFu);
  return r;
}
__device__ __forceinline__ void load_x_polled(const Params& p, const Smem& S, int j, int lane, int warp,
                                              uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
  const bool used = g < S.jC[j];
  const uint4* src = reinterpret_cast<const uint4*>(p.inter + (size_t)(S.jS[j] + (used ? g : 0)) * ID + warp * (64 * NCH) + 16 * t);
  for (int spin = 0; spin < (1 << 18); ++spin) {
    uint32_t unwritten = 0;
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      x[2 * c] = used ? __ldcg(src + c * 8) : make_uint4(0, 0, 0, 0);
      x[2 * c + 1] = used ? __ldcg(src + c * 8 + 1) : make_uint4(0, 0, 0, 0);
      unwritten |= df_unwritten(x[2 * c]) | df_unwritten(x[2 * c + 1]);
    }
    if (!__any_sync(0xffffffffu, unwritten != 0)) break;
    if (OKC_DFNS) __nanosleep(OKC_DFNS);
  }
}
#endif
#if OKC_BD
template <bool PB>
__device__ __forceinline__ void load_x_bd(const Params& p, const Smem& S, int j, int lane, int warp,
                                          uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
  const bool lo = g == t, hi = g == t + 4;
  if (lo || hi) {
    const int st = S.jS[j];
    const __nv_bfloat16* row = PB ? p.inter + (size_t)st * ID : p.x + (size_t)(S.ent[st] >> 3) * HD;
    const uint4* src = reinterpret_cast<const uint4*>(row + warp * (64 * NCH) + 16 * t);
    constexpr uint32_t P64 = 0x5F805F80u;
#pragma unroll
    for (int c = 0; c < 2 * NCH; ++c) {
      const uint4 v = PB ? __ldcg(src + (c >> 1) * 8 + (c & 1)) : __ldg(src + (c >> 1) * 8 + (c & 1));
      x[c] = lo ? make_uint4(bmul2(v.x, P64), 0u, bmul2(v.z, P64), 0u) : make_uint4(0u, bmul2(v.y, P64), 0u, bmul2(v.w, P64));
    }
  } else {
#pragma unroll
    for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0u, 0u, 0u, 0u);
  }
}
__device__ __forceinline__ float bd_scale(uint32_t w, int b) {
  return __uint_as_float(__byte_perm(w, 0u, 0x4440u | (uint32_t)b) * (1u << 20) + 0x3C000000u);
}
__device__ __forceinline__ void bd_unit(const unsigned char* slot, uint4 sc, const uint4 (&x0)[2 * NCH], int warp,
                                        int lane, float (&acc)[4]) {
  const int t = lane & 3, base = lane & ~3;
  const int la = base | ((2 * t) & 3), lb = base | ((2 * t + 1) & 3);
  uint4 sa, sb;
  sa.x = __shfl_sync(0xffffffffu, sc.x, la); sa.y = __shfl_sync(0xffffffffu, sc.y, la);
  sa.z = __shfl_sync(0xffffffffu, sc.z, la); sa.w = __shfl_sync(0xffffffffu, sc.w, la);
  sb.x = __shfl_sync(0xffffffffu, sc.x, lb); sb.y = __shfl_sync(0xffffffffu, sc.y, lb);
  sb.z = __shfl_sync(0xffffffffu, sc.z, lb); sb.w = __shfl_sync(0xffffffffu, sc.w, lb);
  float tot[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int c = 0; c < NCH; ++c) {
    const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
    const uint32_t wa = c < 4 ? (c < 2 ? sa.x : sa.y) : (c < 6 ? sa.z : sa.w);
    const uint32_t wb = c < 4 ? (c < 2 ? sb.x : sb.y) : (c < 6 ? sb.z : sb.w);
    const int h = (c & 1) * 2;
    const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
    const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                           x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
    float cc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      uint32_t r0, r1, r2, r3;
      dq4(ww[st], r0, r1, r2, r3);
      mma_bf16(cc, r0, r1, r2, r3, b[2 * st], b[2 * st + 1]);
    }
    tot[0] = fmaf(cc[0], bd_scale(wa, h), tot[0]);
    tot[1] = fmaf(cc[1], bd_scale(wb, h), tot[1]);
    tot[2] = fmaf(cc[2], bd_scale(wa, h + 1), tot[2]);
    tot[3] = fmaf(cc[3], bd_scale(wb, h + 1), tot[3]);
  }
  float vg = tot[0] + tot[1], vg8 = tot[2] + tot[3];
  vg += __shfl_xor_sync(0xffffffffu, vg, 1);
  vg += __shfl_xor_sync(0xffffffffu, vg, 2);
  vg8 += __shfl_xor_sync(0xffffffffu, vg8, 1);
  vg8 += __shfl_xor_sync(0xffffffffu, vg8, 2);
  acc[0] = vg; acc[1] = 0.f; acc[2] = vg8; acc[3] = 0.f;
}
#endif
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
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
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
    CTA_SYNC();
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
constexpr int NSF = OKC_NSF;
template <bool PB>
__device__ __forceinline__ void fat_issue(const Params& p, int e, int ub, int ks, unsigned char* slot, uint64_t* bar, bool nat = false) {
  const int nub = PB ? UB_B : UB_A;
  const unsigned char* src = (nat ? (PB ? p.wBn : p.wAn) : (PB ? p.wBf : p.wAf)) + (((size_t)e * nub + ub) * 16 + ks) * (size_t)UNIT_BYTES;
  if (TIDX == 0) {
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
  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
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
  const int n = min(OKC_EARLYN, v1 - v0);
  if (TIDX == NT - 32) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }
    S.preissued = n > 0 ? n : 0;
  }
}
#if OKC_WS
static_assert(!OKC_WS || !OKC_WSBL || OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");
static_assert(!OKC_EJ || (OKC_WS && !SKDYN), "OKC_EJ: the warp-specialized ring, static shares only");
static_assert(!OKC_WSP1 || OKC_WS, "OKC_WSP1: the warp-specialized ring");
#ifndef OKC_WSRF
#define OKC_WSRF 0
#endif
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);
#if OKC_WSER
__device__ __forceinline__ void ws_release(const Params& p, Smem& S, int q, int sl, unsigned char* ring) {
  uint64_t st;
  uint32_t pend;
  asm volatile("mbarrier.arrive.shared::cta.b64 %0, [%1];\n" : "=l"(st) : "r"(smem_u32(S.wse + sl)) : "memory");
  asm volatile("mbarrier.pending_count.b64 %0, %1;\n" : "=r"(pend) : "l"(st));
  if (pend == 1) {
    const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
    if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);
  }
}
#endif
template <bool PB>
__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {
  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
#if OKC_EJ
  static_assert(!OKC_WSER, "OKC_EJ: the refill runs in thread 0's per-unit block");
  const int e0 = S.wsr[4 * PB], nE = S.wsr[4 * PB + 1] - e0, l0 = S.wsr[4 * PB + 2];
  const int nU = nE + (S.wsr[4 * PB + 3] - l0);
  auto unit_at = [&](int i) { return i < nE ? e0 + i : l0 + (i - nE); };
  (void)v1;
  if (OKC_EJG && PB && nE <= OKC_EJG && S.wsr[1] - S.wsr[0] + S.wsr[3] - S.wsr[2] > 0) {
    if (lane == 0) while (*reinterpret_cast<volatile const int*>(&S.ejf) == 0) __nanosleep(32);
    __syncwarp();
  }
#else
  const int nU = v1 - v0;
  auto unit_at = [&](int i) { return v0 + i; };
#endif
  const int seq0 = seq;
  uint4 x0[2 * NCH];
#if OKC_WSDRY
#pragma unroll
  for (int c = 0; c < 2 * NCH; ++c) x0[c] = make_uint4(0u, 0u, 0u, 0u);
#endif
  int curj = -1;
  bool bdj = false;
  float lgs = 0.f;
  uint32_t lnw0 = 0u, lnw1 = 0u;
  const int ist = ((OKC_WSDRY >> PB) & 1) && nU > 0 ? -1 : 0;
  static_assert(!OKC_WS2 || (OKC_NS >= 4 && OKC_NW == 8 && !OKC_WSER && !OKC_WSNB && !OKC_BD && !OKC_EJ && !OKC_WSX2 && NRB >= 4),
                "OKC_WS2: NS >= 4, NW 8, NRB >= 4; no WSER / WSNB / BD / EJ / WSX2");
  int nb = 1;
  for (int i = ist; i < nU; i += nb) {
    const bool dry = i < 0;
    const int v = unit_at(dry ? 0 : i);
    const int j = njF + v / rbs;
    nb = (OKC_WS2 && !dry && i + 1 < nU && njF + unit_at(i + 1) / rbs == j) ? 2 : 1;
#if OKC_EJ
    if (OKC_EJPF && !PB && !dry && i == nE - 1 && i + 1 < nU) {
      const int jn = njF + l0 / rbs, g = lane >> 2;
      if ((lane & 3) == 0 && g < S.jC[jn]) {
        const char* row = reinterpret_cast<const char*>(p.x + (size_t)(S.ent[S.jS[jn] + g] >> 3) * HD + warp * (64 * NCH));
#pragma unroll
        for (int c = 0; c < NCH; ++c) asm volatile("prefetch.global.L1 [%0];\n" ::"l"(row + c * 128));
      }
    }
#endif
#if OKC_WS2
    if (PB && !dry && warp < OKC_WSBLK && (i == nU - 1 - warp || (nb == 2 && i + 1 == nU - 1 - warp))) {
      const int vl = unit_at(nU - 1 - warp);
      const int rbl = vl - (vl / RB_B) * RB_B, n0l = rbl * 16 + (lane >> 2);
#else
    if (PB && !dry && warp < OKC_WSBLK && i == nU - 1 - warp) {
      const int rbl = v - (v / RB_B) * RB_B, n0l = rbl * 16 + (lane >> 2);
#endif
      lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);
      lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);
    }
    if (!dry && j != curj) {
      curj = j;
#if OKC_DF
      static_assert(OKC_WS && !OKC_WSP1 && !OKC_BD && !OKC_EJ && !OKC_WS2, "OKC_DF: the base WS loop");
      if (PB) DWAIT(2, warp == 0, load_x_polled(p, S, j, lane, warp, x0));
      else load_x_regs<false>(p, S, j, lane, warp, x0);
#else
      if (PB) {
#if OKC_WSP1
        if (warp == 0 && lane == 0) { DWAIT(2, true, while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64)); }
        CTA_SYNC();
#else
        if (!OKC_NOWB && lane == 0) { DWAIT(2, warp == 0, while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64)); }
        __syncwarp();
#endif
      }
#if OKC_BD
      static_assert(OKC_PRMTSC && !OKC_WSER, "OKC_BD: positive normal E4M3 scales (PRMT), WSER 0");
      bdj = S.jC[j] == 1 && (OKC_BD == 1 || p.zero != 0u);
      if (bdj) load_x_bd<PB>(p, S, j, lane, warp, x0);
      else
#endif
      load_x_regs<PB>(p, S, j, lane, warp, x0);
#endif
    }
    const int q = seq0 + (dry ? 0 : i);
    const int sl = q % OKC_NS;
#if OKC_WS2
    const int sl2 = (q + 1) % OKC_NS;
    if (OKC_WS2 == 2 && !PB && i == 0 && tid == 0)
      for (int qq = S.preissued; qq < nb; ++qq) ws_issue(p, S, qq, S.wsr[1] - S.wsr[0], S.wsr[0], S.wsr[2], ring);
#endif
    if (!dry) DWAIT(0, tid == 0, mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1)));
#if OKC_WS2
    if (nb == 2) DWAIT(0, tid == 0, mbar_wait(bars + sl2, (uint32_t)(((q + 1) / OKC_NS) & 1)));
    if (OKC_WS2 == 2 && !PB && i == 0 && tid == 0) {
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      for (int qq = max(S.preissued, nb); qq < OKC_NS && qq < N; ++qq) ws_issue(p, S, qq, nA, S.wsr[0], S.wsr[2], ring);
    }
#endif
    if (OKC_DEBUG && i == 0 && tid == 0) DBGXS(PB ? 6 : 12, gtimer());
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if OKC_NW == 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
#if OKC_WSER == 1
    uint4 wv[NCH];
#pragma unroll
    for (int c = 0; c < NCH; ++c) wv[c] = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
    __syncwarp();
    if (lane == 0) ws_release(p, S, q, sl, ring);
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#if OKC_BD
    if (bdj) {
      bd_unit(slot, sc, x0, warp, lane, acc);
    } else
#endif
#if OKC_WS2
    if (nb == 2) {
      const unsigned char* slot2 = ring + sl2 * UNIT_BYTES;
      const uint4 scb = *reinterpret_cast<const uint4*>(slot2 + UNIT_CODES + warp * 512 + lane * 16);
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
        const uint4 wb = *reinterpret_cast<const uint4*>(slot2 + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
        const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
        const uint32_t swdb = c < 4 ? (c < 2 ? scb.x : scb.y) : (c < 6 ? scb.z : scb.w);
        const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
        const uint32_t sgb = SCDK(swdb, (c & 1) * 2, k16), sg8b = SCDK(swdb, (c & 1) * 2 + 1, k16);
#else
        const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
        const uint32_t swb = (c < 4 ? (c < 2 ? scb.x : scb.y) : (c < 6 ? scb.z : scb.w)) >> ((c & 1) * 16);
        const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
        const uint32_t sgb = S.lut[swb & 0xff], sg8b = S.lut[(swb >> 8) & 0xff];
#endif
        const uint32_t ww[4] = {w.x, w.y, w.z, w.w}, wwb[4] = {wb.x, wb.y, wb.z, wb.w};
        const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                               x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          mma_bf16((st & 1) ? acc2 : acc, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
          dq4(wwb[st], r0, r1, r2, r3);
          mma_bf16((st & 1) ? acc4 : acc3, bmul2(r0, sgb), bmul2(r1, sg8b), bmul2(r2, sgb), bmul2(r3, sg8b), b[2 * st], b[2 * st + 1]);
        }
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) { acc[k] += acc2[k]; acc3[k] += acc4[k]; }
    } else
#endif
    {
#pragma unroll
    for (int rep = 0; rep < (OKC_WSX2 ? 2 : 1); ++rep) {
    static_assert(!OKC_WSX2 || (OKC_NW == 8 && OKC_WSER != 1), "OKC_WSX2: NW 8, WSER != 1");
    const unsigned char* sp = rep ? ring + ((sl + 1) % OKC_NS) * UNIT_BYTES : slot;
    const uint4 scr = rep ? *reinterpret_cast<const uint4*>(sp + UNIT_CODES + warp * 512 + lane * 16) : sc;
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
#if OKC_WSER == 1
      const uint4 w = wv[c];
#else
      const uint4 w = *reinterpret_cast<const uint4*>(sp + (warp * NCH + c) * 512 + lane * 16);
#endif
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? scr.x : scr.y) : (c < 6 ? scr.z : scr.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? scr.x : scr.y) : (c < 6 ? scr.z : scr.w)) >> ((c & 1) * 16);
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
    }
#if OKC_WSPW == 2
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wse + sl);
#endif
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    }
#if OKC_WSDRY
    if (dry) {
      asm volatile("" ::"f"(acc[0]), "f"(acc[1]), "f"(acc[2]), "f"(acc[3]));
      continue;
    }
#endif
#if OKC_WSER == 2
    __syncwarp();
    if (lane == 0) ws_release(p, S, q, sl, ring);
#elif OKC_WSER == 3
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wse + sl);
#endif
    const int bb = q % NRB;
    DWAIT(1, tid == 0, mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1)));
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
#if OKC_WS2
    const int bb2 = (q + 1) % NRB;
    if (nb == 2) {
      DWAIT(1, tid == 0, mbar_wait(S.wsre + bb2, (uint32_t)((((q + 1) / NRB) & 1) ^ 1)));
      *reinterpret_cast<float4*>(&S.red[bb2][warp][lane][0]) = make_float4(acc3[0], acc3[1], acc3[2], acc3[3]);
    }
#endif
#if OKC_WSNB
    static_assert(OKC_WSB && OKC_WSER, "OKC_WSNB needs OKC_WSB and OKC_WSER");
    if (OKC_WSBL && PB && i >= nU - OKC_WSBLK) {
      CTA_SYNC();
    } else {
      __syncwarp();
      if (lane == 0) mbar_arrive1(S.wsrf + bb);
    }
#else
    CTA_SYNC();
    if (tid == 0) {
#if OKC_EJ
      const int nA = S.wsr[1] - S.wsr[0] + S.wsr[3] - S.wsr[2], N = nA + S.wsr[5] - S.wsr[4] + S.wsr[7] - S.wsr[6];
      if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, 0, 0, ring);
#else
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (OKC_WSPW == 1) { if (q + OKC_NS < N) mbar_arrive1(S.wse + sl); }
      else if (!OKC_WSPW && !OKC_WSER && q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);
#endif
      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);
#if OKC_WS2
      if (nb == 2) {
        if (q + 1 + OKC_NS < N) ws_issue(p, S, q + 1 + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);
        if (!(OKC_WSBL && PB && i + 1 >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb2);
      }
#endif
    }
#endif
  }
  if (PB && warp < OKC_WSBLK && warp < nU) {
    const int ul = nU - 1 - warp;
    const int q = seq0 + ul, bb = q % NRB;
    const int v = unit_at(ul), j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;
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
  if (OKC_DEBUG && tid == 0) DBGX(PB ? 8 : 7, nU);
  seq = seq0 + nU;
}
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {
  const int sl = q % OKC_NS;
#if OKC_EJ
  (void)a0; (void)b0;
  if (q < nA) ring_issue<false>(p, S, ws_unit(S.wsr, q), ring + sl * UNIT_BYTES, S.bars + sl);
  else ring_issue<true>(p, S, ws_unit(S.wsr + 4, q - nA), ring + sl * UNIT_BYTES, S.bars + sl);
#else
  if (q < nA) ring_issue<false>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);
  else ring_issue<true>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);
#endif
}
__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {
  const int lane = TIDX & 31;
  WS_JOIN();
#if OKC_EJ
  const int a0 = 0, b0 = 0;
  const int nA = S.wsr[1] - S.wsr[0] + S.wsr[3] - S.wsr[2], nB = S.wsr[5] - S.wsr[4] + S.wsr[7] - S.wsr[6];
  const int N = nA + nB, nEA = S.wsr[1] - S.wsr[0];
#else
  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
  const int nA = a1 - a0, N = nA + (b1 - b0), nB = b1 - b0;
#endif
  const int njF = S.njF;
  if (lane == 0 && !(OKC_WS2 == 2 && nA > 0) && !OKC_WSPW)
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
  const int gg = lane >> 2, tt = lane & 3;
  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, nB) : N;
  for (int q = 0; q < Nh; ++q) {
    if (!OKC_WSRF && (!OKC_WSB || OKC_WSER == 3) && lane == 0 && q + OKC_NS < N) {
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));
      ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);
    }
    const bool PB = q >= nA;
#if OKC_EJ
    const int v = PB ? ws_unit(S.wsr + 4, q - nA) : ws_unit(S.wsr, q);
#else
    const int v = PB ? b0 + (q - nA) : a0 + q;
#endif
    const int rbs = PB ? RB_B : RB_A;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
    const int bb = q % NRB;
    DWAIT(3, lane == 0, mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1)));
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
#if OKC_EJ
      if (q == nEA - 1 || q == nA - 1) {
        REL_SYNCWARP();
        if (lane == 0)
          for (int pc = q == nEA - 1 ? 0 : 1; pc <= (q == nA - 1 ? 1 : 0); ++pc) {
            const int c0 = S.wsr[2 * pc], c1 = S.wsr[2 * pc + 1];
            if (c1 <= c0) continue;
            for (int jj = njF + c0 / RB_A, jl = njF + (c1 - 1) / RB_A; jj <= jl; ++jj) {
              const int a = max(c0, (jj - njF) * RB_A), b = min(c1, (jj - njF + 1) * RB_A);
#if OKC_DEBUG
              if (atomicAdd(p.doneA + jj, b - a) + (b - a) == RB_A && p.dbg) p.dbg[gridDim.x * 24 + jj] = gtimer();
#else
              atomicAdd(p.doneA + jj, b - a);
#endif
            }
          }
        if (OKC_EJG && lane == 0 && q == nA - 1) *reinterpret_cast<volatile int*>(&S.ejf) = 1;
      }
#else
      if (!OKC_DF && q == nA - 1) {
        REL_SYNCWARP();
        if (lane == 0) {
          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;
          for (int jj = jf; jj <= jl; ++jj) {
            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);
#if OKC_DEBUG
            if (atomicAdd(p.doneA + jj, b - a) + (b - a) == RB_A && p.dbg) p.dbg[gridDim.x * 24 + jj] = gtimer();
#else
            atomicAdd(p.doneA + jj, b - a);
#endif
          }
        }
      }
#endif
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
#if !OKC_FAR
  __threadfence();
#endif
  WS_JOIN();
}
#if OKC_WSPW
__device__ void ws_producer(const Params& p, Smem& S, unsigned char* ring) {
  static_assert(OKC_WS && !OKC_WSER && !OKC_EJ && !OKC_WS2 && !OKC_WSRF, "OKC_WSPW: the base WS loop");
  const int lane = threadIdx.x & 31;
  WS_JOIN();
  const int a0 = S.wsr[0], b0 = S.wsr[2], nA = S.wsr[1] - a0, N = nA + (S.wsr[3] - b0);
  if (lane == 0) {
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
    for (int q = 0; q + OKC_NS < N; ++q) {
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));
      ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);
    }
  }
  __syncwarp();
  WS_JOIN();
}
#endif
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
#ifdef OKC_WGSAP
constexpr unsigned long long WGS_PA = OKC_WGSAP;
#else
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA);
#endif
#ifdef OKC_WGSBP
constexpr unsigned long long WGS_PB = OKC_WGSBP;
#else
constexpr unsigned long long WGS_PB = wgs_pack8(WGS_CB);
#endif
static_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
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
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
  const int ue = ((g1 - 1) >> 4) << 4;
  return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
__device__ void wgs_ranges(const Params& p, Smem& S);
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  WS_JOIN();
  if ((TIDX & 31) != 0) return;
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
      if (n >= WGS_NS) DWAIT(4, true, wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs));
      uint64_t* bar = S.bars + BW_F + ws;
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;
#if OKC_SKEL & 2
      (void)src;
      mbar_arrive1(bar);
#else
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
#endif
      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    }
  }
}
constexpr int WGS_XROWS = EMAX + 8 * JMAX;
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  if ((TIDX & 31) == 0) wgs_ranges(p, S);
  __syncwarp();
  WS_JOIN();
  if ((TIDX & 31) != 0) return;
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
      if (n >= WGS_NX) DWAIT(5, true, wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs));
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb && !(OKC_WGSX & 8)) { DWAIT(2, true, while (ld_acquire(p.xready + j) < npad) __nanosleep(32)); }
      }
      if (pb && !(OKC_WGSX & 8)) { DWAIT(2, true, while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32)); }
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
  const int tid = TIDX, lane = tid & 31;
  const int warp = WARP_IDX(tid);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const uint32_t k16c = 16u + p.zero;
  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
  float d[WGS_NT][4];
#if OKC_SKEL & 1
#pragma unroll
  for (int nt = 0; nt < WGS_NT; ++nt) d[nt][0] = d[nt][1] = d[nt][2] = d[nt][3] = 0.f;
#endif
  constexpr int GS = OKC_WGSGS;
  uint32_t af[2][GS][4];
  int prev = -1;
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * WGS_PIECE;
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    DWAIT(0, threadIdx.x == 0, wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq));
    const unsigned char* pc = pc0 + ws * UNIT_BYTES;
    DWAIT(1, threadIdx.x == 0, wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq));
    if (OKC_DEBUG && threadIdx.x == 0 && p.dbg) {
      unsigned long long* c = p.dbg + gridDim.x * 8 + blockIdx.x * 16;
      if (seq == 0) c[12] = gtimer();
      if (PB && !c[6]) c[6] = gtimer();
    }
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
    uint2 scn = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 8 + g) * 8);
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
      const uint2 scg = scn;
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
        scn = *reinterpret_cast<const uint2*>(pc + 8192 + (((lg + 1) * 4 + wp) * 8 + g) * 8);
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
        for (int jj = 0; jj < GS && !(OKC_SKEL & 1); ++jj) {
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
#endif
template <bool PB, bool BIG>
__device__ __forceinline__ void run_phase(const Params& p, Smem& S, __nv_bfloat16* xbuf) {
  const int njF = S.njF, njS = S.njS;
  const int ubs = PB ? UB_B : UB_A, rbs = PB ? RB_B : RB_A;
  const int nS = njS * rbs, nF = njF * ubs;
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
template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  const int tid = TIDX;
  DBG(0);
  if (OKC_DEBUG && tid == 0) DBGXS(9, clock64());
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#if OKC_WS
  if (tid >= NT) {
#if OKC_WSPW
    if (tid >= NT + 32) { ws_producer(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }
#endif
    ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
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
      if (i < p.M * 8) { e = __ldg(p.topk_ids + i) - p.lo; if (e < 0 || e >= p.nloc) e = -1; }
      const unsigned peers = __match_any_sync(0xffffffffu, e);
      if (e >= 0 && ln == __ffs(peers) - 1) atomicAdd(&S.fcnt[e], __popc(peers));
    }
    __syncwarp();
    int jincl = (S.fcnt[ln] + SK_T - 1) / SK_T;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, jincl, d); if (ln >= d) jincl += v; }
    const int njob = __shfl_sync(0xffffffffu, jincl, 31);
#if OKC_EJ
    const int nS1 = ej_jobs(njob) * RB_A;
#else
    const int nS1 = njob * RB_A - dyn_pool(njob * RB_A, gridDim.x);
#endif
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
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, OKC_WSPW == 1 ? 1 : NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, (OKC_WSB && !OKC_WSNB) ? 1 : NW); mbar_init(S.wsre + k, 1); }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (ln < E8) { const int e = ev0 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    if (ln + 32 < E8) { const int e = ev1 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    for (int i = ln + 64; i < E8; i += 32) {
      const int e = __ldg(p.topk_ids + i) - p.lo;
      if (e >= 0 && e < p.nloc) m |= 1u << e;
    }
    m = __reduce_or_sync(0xffffffffu, m);
#endif
    if (ln == 0) {
#if OKC_SPLIT || !OKC_F1EARLY
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, OKC_WSPW == 1 ? 1 : NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, (OKC_WSB && !OKC_WSNB) ? 1 : NW); mbar_init(S.wsre + k, 1); }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
#if OKC_SPLIT
      const int v0 = v01, n = n1;
#else
#if OKC_EJ
      const int nS = ej_jobs(__popc(m)) * RB_A;
#else
      const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);
#endif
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
#if OKC_SKEL & 2
        (void)src; (void)slot;
        mbar_arrive1(S.bars + i);
#else
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_BYTES) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                     ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(S.bars + i)) L2H_ARG : "memory");
#endif
      }
      S.preissued = n > 0 ? n : 0;
    }
  }
#endif
  for (int li = blockIdx.x * NT + tid; !OKC_NOXPF2 && li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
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
#if !FAST1_ON
#if OKC_WGS
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
#else
    for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#endif
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    S.preissued = 0;
#endif
    S.seq = 0;
    S.fseq = 0;
    S.preissuedB = 0;
    S.xbuf_ptr = xbuf;
    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
    S.gen = gen;
    S.ssp = (gen & 1) ? p.ss1 : p.ss;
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
    float* other = (S.gen & 1) ? p.ss : p.ss1;
    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
  }
#if OKC_WS
  if (tid == 0) {
    const int G = gridDim.x, c = blockIdx.x;
    const float rG = __fdividef(1.f, (float)G);
    const int nA = S.njS * RB_A, nB = S.njS * RB_B;
#if OKC_EJ
    const int je = ej_jobs(S.njS), eA = je * RB_A, eB = je * RB_B;
    S.wsr[0] = muldiv_g(eA, c, G, rG); S.wsr[1] = muldiv_g(eA, c + 1, G, rG);
    S.wsr[2] = eA + muldiv_g(nA - eA, c, G, rG); S.wsr[3] = eA + muldiv_g(nA - eA, c + 1, G, rG);
    S.wsr[4] = muldiv_g(eB, c, G, rG); S.wsr[5] = muldiv_g(eB, c + 1, G, rG);
    S.wsr[6] = eB + muldiv_g(nB - eB, c, G, rG); S.wsr[7] = eB + muldiv_g(nB - eB, c + 1, G, rG);
    S.ejf = 0;
#else
    S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);
    S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);
#endif
  }
  WS_JOIN();
#endif
#if OKC_WGS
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
  if (OKC_DEBUG && tid == 0) { DBGXS(7, S.wgr[1] - S.wgr[0]); DBGXS(8, S.wgr[3] - S.wgr[2]); }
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
    qvp[s] = hasp ? (int)S.pos[tkp * 8 + s] : -1;
    wvp[s] = (qvp[s] >= 0) ? __ldg(p.topk_w + tkp * 8 + s) : 0.f;
  }
#endif
  CTA_SYNC();
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    REL_FENCE();
    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
    DWAIT(11, true, while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64));
  }
  CTA_SYNC();
  DBG(4);
  {
    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
    if (i0 < 2) p.ctr[i0] = 0;
    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
#if OKC_WGS
    for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;
    for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
#endif
#if OKC_DF
    const int nj = S.njF + S.njS, rows = nj > 0 ? S.jS[nj - 1] + S.jC[nj - 1] : 0;
    for (int i = i0; i < rows * (ID / 8); i += G * NT)
      reinterpret_cast<uint4*>(p.inter)[i] = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
#endif
  }
#if OKC_WGS && OKC_WGSFINSS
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
      CTA_SYNC();
    }
  }
#elif OKC_FINCOL
  constexpr int FSEG = HD / (NT * 4);
  int it0 = blockIdx.x;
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
  if (OKC_DEBUG && tid == 0) DBGXS(10, clock64());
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
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {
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
  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
#if OKC_WGS && OKC_RLOAD
  TORCH_CHECK(((uintptr_t)ids.data_ptr() & 15) == 0 && ids.is_contiguous(), "topk_ids must be 16 B aligned and contiguous");
#endif
  int* ib = (int*)scratch[0].data_ptr();
  p.ctr = ib; p.doneA = ib + 8;
  p.ss = (float*)scratch[1].data_ptr();
  TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + okc::EMAX, "scratch[0] needs the second ss copy");
  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
  p.ybuf = p.ss + okc::EMAX;
  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
#if OKC_DF
  TORCH_CHECK(p.M * 8 <= okc::DF_ROWS, "OKC_DF: more entries than marked rows");
  p.inter += (size_t)scratch[2].numel() - (size_t)okc::DF_ROWS * okc::HD;
#endif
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
'''
MID_DEFINES += ("-DOKC_WSH0=1", "-DOKC_DF=1", "@helper0")
import ctypes as _C
import threading as _ContextThreading
_CONTEXT_TLS = _ContextThreading.local()
_CONTEXT_API = None
def _context_api():
    global _CONTEXT_API
    if _CONTEXT_API is None:
        api = _C.CDLL("libcuda.so.1")
        for name, args in (
            ("cuCtxGetCurrent", [_C.POINTER(_C.c_void_p)]),
            ("cuCtxGetDevice", [_C.POINTER(_C.c_int)]),
            ("cuDeviceGet", [_C.POINTER(_C.c_int), _C.c_int]),
            ("cuDevicePrimaryCtxRetain", [_C.POINTER(_C.c_void_p), _C.c_int]),
            ("cuCtxSetCurrent", [_C.c_void_p]),
        ):
            function = getattr(api, name)
            function.argtypes, function.restype = args, _C.c_int
        _CONTEXT_API = api
    return _CONTEXT_API
def _context_check(status, operation):
    if status:
        raise RuntimeError(f"{operation} failed with CUDA driver status {status}")
def _bind_context(x):
    index = x.device.index if x.device.index is not None else 0
    if getattr(_CONTEXT_TLS, "device", None) == index:
        return
    api = _context_api()
    context = _C.c_void_p()
    _context_check(api.cuCtxGetCurrent(_C.byref(context)), "cuCtxGetCurrent")
    current_device = _C.c_int(-1)
    if context.value:
        _context_check(api.cuCtxGetDevice(_C.byref(current_device)), "cuCtxGetDevice")
    if not context.value or current_device.value != index:
        device, primary = _C.c_int(), _C.c_void_p()
        _context_check(api.cuDeviceGet(_C.byref(device), index), "cuDeviceGet")
        _context_check(api.cuDevicePrimaryCtxRetain(_C.byref(primary), device), "cuDevicePrimaryCtxRetain")
        _context_check(api.cuCtxSetCurrent(primary), "cuCtxSetCurrent")
    _CONTEXT_TLS.device = index
_context_parent_kernel = kernel_fn
def kernel_fn(data, state):
    _bind_context(data["hidden_states"])
    return _context_parent_kernel(data, state)
import concurrent.futures as _cf
import types as _types
MRG = 1
MRG_T = ((1, 1), (21, 48))
_TSWC_SRC = r'''# okc: problem=muse_moe_w4a16
import os
from typing import TypedDict
import torch
import triton
import triton.language as tl
class Weights(TypedDict):
    w13: torch.Tensor
    w13_sf: torch.Tensor
    w13_gs: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    w2_gs: torch.Tensor
    post_norm_w: torch.Tensor
class Config(TypedDict):
    bs: int
    d_hidden: int
    d_expert: int
    n_experts: int
    local_start: int
    local_count: int
    top_k: int
    sharding: str
class Inputs(TypedDict):
    hidden_states: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    config: Config
POST_NORM_EPS = 1e-8
TILE_CONFIGS = [(8, 1, 4, 2, 3, 134285056), (8, 1, 4, 2, 4, 134286848), (8, 2, 2, 2, 4, 135335686), (8, 1, 4, 2, 3, 134286854),
                (8, 2, 2, 2, 4, 135334662), (8, 1, 4, 2, 3, 134285830), (8, 2, 2, 2, 3, 134285830),
                (8, 4, 1, 2, 3, 672205574), (8, 8, 1, 2, 3, 672205574), (8, 4, 1, 2, 3, 671156998),
                (16, 4, 1, 2, 3, 135340806), (16, 4, 1, 2, 3, 134294022), (32, 8, 1, 2, 4, 405906182),
                (32, 8, 1, 2, 3, 404793862)]
BDIAG = 1
_M1 = ((8, 1, 4, 2, 3, 134285056), (8, 1, 4, 2, 4, 134286848))
BDX = 8192
M1_CAP = 4
_M1BD = ((8, 1, 4, 2, 4, 134285056 | BDIAG | BDX | 1048576), (8, 1, 4, 2, 5, 134286848 | BDIAG | BDX))
BD_M1 = 3
TILE_CONFIGS += [c for i, c in enumerate(_M1BD) if BD_M1 >> i & 1]
BDRES = 67108864
BD_RES_ALL = 1
BD_RES = 1
TILE_CONFIGS += [c[:5] + (c[5] | BDRES,) for i, c in enumerate(_M1BD) if (BD_M1 & BD_RES_ALL) >> i & 1]
def _bd(c):
    v = c[5]
    return bool(v & BDIAG and v & 1024 and not v & (2 | 8388608))
BD_MT = 2
def _bdm(c):
    v = c[5]
    return bool(v & BDIAG and c[0] == 8 and v & 2 and not v & 4194304)
def _mt(c1, c2):
    return tuple(c[:5] + (c[5] | (BDIAG if BD_MT >> i & 1 else 0),) for i, c in enumerate((c1, c2)))
SK_CONFIGS = [(4, 2, 4, 0)]
SK_MAX_M = 0
def _sk_tiles(m):
    if m > SK_MAX_M:
        return None
    return (4, 2, 4, 0), (4, 2, 4, 0)
G2F = 4
G2F_STRIDE = 32
MAXSH = 536870912
ROW_LOOP = 1048576
ROW_CAPS = (0, 8, 10, 12, 13, 15, 16, 16, 17, 17, 18, 19, 19, 19, 20, 21, 21, 22, 22, 22,
            22, 22, 23, 23, 24, 25, 25, 25, 25, 25, 26, 26, 26, 27, 27, 28, 28, 28, 28, 28,
            29, 29, 30, 30, 30, 31, 31)
BT16_MAX = 200
DR_MAX, W8_MIN, A24_MAX, RL_MAX, BT16_MIN = 7, 13, 28, 47, 55
VERIFY_CAPS16_LO = (27, 29, 30)
VERIFY_CAPS16 = (31, 33, 33, 34, 35, 36, 37, 40, 40, 42, 43, 44, 46, 48, 49, 49, 51, 54, 54, 54, 56, 57, 58, 59)
VERIFY_CAPS32 = (34, 36, 36, 36, 37, 38, 38, 38, 39, 39, 40, 41, 41, 42, 42, 43, 43, 44, 45, 45, 46, 48, 48, 48,
                 48, 50, 50, 50, 50, 53, 53, 53, 56, 58, 58, 58, 58, 59, 59, 59, 59, 59, 60, 61, 61)
def _row_cap(m, lc):
    if lc == 32 and m == 1:
        return M1_CAP
    if lc == 32 and BT16_MIN <= m <= 64:
        return VERIFY_CAPS16_LO[(m - 41) // 8]
    if lc == 32 and 64 < m <= BT16_MAX:
        return VERIFY_CAPS16[(m - 65) // 8]
    if lc == 32 and BT16_MAX < m <= 512:
        return VERIFY_CAPS32[(m - 153) // 8]
    return ROW_CAPS[m - 1] if lc == 32 and 1 <= m <= len(ROW_CAPS) else 0
def _row_loop(c):
    v = c[5]
    return bool(v & ROW_LOOP and (v & 2 or (v & 1024 and not v & 8388608)) and not v & 4194304)
def _tiles0(m):
    if m <= 1:
        return tuple((_M1BD[i][:5] + (_M1BD[i][5] | (BDRES if (BD_RES & BD_RES_ALL) >> i & 1 else 0),))
                     if BD_M1 >> i & 1 else c for i, c in enumerate(_M1))
    if m <= DR_MAX:
        return _mt((8, 2, 2, 2, 4, 134287110 | ROW_LOOP), (8, 1, 4, 2, 3, 134286854))
    if m <= A24_MAX:
        return _mt((8, 8 if m >= W8_MIN else 4, 1, 2, 3, 134286086 | ROW_LOOP | MAXSH), (8, 1, 4, 2, 3, 134285830))
    if m <= RL_MAX:
        return _mt((8, 4, 1, 2, 3, 134286086 | ROW_LOOP | MAXSH), (8, 2, 2, 2, 3, 134285830))
    if m < BT16_MIN:
        return _mt((8, 4, 1, 2, 3, 134286086 | MAXSH), (8, 2, 2, 2, 3, 134285830))
    if m <= BT16_MAX:
        return (16, 4, 1, 2, 3, 134292230 | ROW_LOOP), (16, 4, 1, 2, 3, 134294022)
    return (32, 8, 1, 2, 4, 404857606 | ROW_LOOP), (32, 8, 1, 2, 3, 404793862)
WSB = 16
BULK_ALL = 0x3c00
BULK_T = BULK_ALL
_TIER_M = (1, DR_MAX, A24_MAX, RL_MAX, BT16_MIN - 1, BT16_MAX)
def _tier(m):
    return next((t for t, hi in enumerate(_TIER_M) if m <= hi), len(_TIER_M))
XB = 67108864
RX = 268435456
CG = 8388608
ACQ_ALL = 0x3e
ACQ_T = ACQ_ALL
OPB_ALL = 0x7c
OPB_T = OPB_ALL
RX_ALL = 0x3fc
RX_T = RX_ALL
CG_ALL = 0
CG_T = CG_ALL
XB_ONLY = 1
def _xbits(m, g, c, a, o, r, d):
    t, v = _tier(m), 0
    if c[5] & 2 and (o, a)[g] >> t & 1:
        v |= XB
    if c[0] == 8 and r >> (2 * t + g) & 1:
        v |= RX
    if g == 1 and c[5] & 2 and c[5] & 4 and d >> t & 1:
        v |= CG
    return v
def _tiles(m):
    t = _tier(m)
    msk = (ACQ_T & ACQ_ALL, OPB_T & OPB_ALL, RX_T & RX_ALL, CG_T & CG_ALL)
    return tuple(c[:5] + (c[5] | (WSB if (BULK_T & BULK_ALL) >> (2 * t + g) & 1 else 0) | _xbits(m, g, c, *msk),)
                 for g, c in enumerate(_tiles0(m)))
TILE_CONFIGS += [c for c in dict.fromkeys(c for m in range(2, 65) for c in _tiles0(m))
                 if _bdm(c) and c not in TILE_CONFIGS]
HOT = 4096
HOT_MIN_M = 65
HOT_T16 = 32
HOT_T32 = 32
HOT_LPT = 1
def _sm90a():
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
def _hot_t(m):
    if m < HOT_MIN_M or m <= 64 or not _sm90a():
        return 0
    return HOT_T32 if _tiles(m)[0][0] == 32 else HOT_T16
KHALF = 1048576
K2_B16 = 4
K2_B32 = 4
K2_CNT_OFF = 1 << 19
K2_PART = 1 << 22
K2_B8 = 2
K2_B8_LO, K2_B8_HI = 29, 38
K2_NP = 65536
def _k2(m):
    if m < BT16_MIN:
        return K2_B8 if K2_B8_LO <= m <= K2_B8_HI else 0
    return K2_B32 if _tiles(m)[1][0] == 32 else K2_B16
def _tails(m):
    return None
def _lpt(m):
    return m >= BT16_MIN or (LPT_25_40 and A24_MAX < m <= RL_MAX)
LPT_25_40 = 1
SIGNAL = 16777216
SELF_ROUTE = 4194304
SELF_PMAX = 512
TILE_CONFIGS += [c[:5] + (c[5] & ~SELF_ROUTE,) for c in TILE_CONFIGS if c[5] & SELF_ROUTE]
DIRECT_ROUTE = 1024
def _undirect(c):
    return c[:5] + (c[5] & ~DIRECT_ROUTE & ~(0 if c[5] & 2 else ROW_LOOP) & ~(BDIAG if _bd(c) else 0),)
TILE_CONFIGS += [c for c in (_undirect(c) for c in TILE_CONFIGS if c[5] & DIRECT_ROUTE and not _bd(c))
                 if c not in TILE_CONFIGS]
_VERIFY_CFGS = [(16, 4, 1, 2, 3, 135340806), (16, 4, 1, 2, 3, 134294022), (32, 8, 1, 2, 4, 405906182),
                (32, 8, 1, 2, 3, 404793862)]
TILE_CONFIGS += [c[:5] + (c[5] | HOT,) for c in _VERIFY_CFGS]
_K2_CFGS = [c[:5] + (c[5] | KHALF,) for c in _VERIFY_CFGS[1::2]]
TILE_CONFIGS += _K2_CFGS + [c[:5] + (c[5] | HOT,) for c in _K2_CFGS]
_WS_CFGS = {(g, c) for m in range(1, 513) for g, c in enumerate(_tiles0(m)) if BULK_ALL >> (2 * _tier(m) + g) & 1}
TILE_CONFIGS += [c[:5] + (c[5] | WSB,) for c in dict.fromkeys(TILE_CONFIGS)
                 if any(c[:5] + (c[5] & ~x,) == b for _, b in _WS_CFGS for x in (HOT, HOT | KHALF))]
def _xstrip(c):
    c = _undirect(c) if c[5] & DIRECT_ROUTE and not _bd(c) else c
    return c[:5] + (c[5] & ~(HOT | KHALF | WSB | BDIAG),)
_XB_BASE = {}
for _m in range(2, 513):
    for _g, _c in enumerate(_tiles0(_m)):
        _XB_BASE.setdefault(_xstrip(_c), set()).add(_xbits(_m, _g, _c, ACQ_ALL, OPB_ALL, RX_ALL, CG_ALL))
def _xsets(c):
    b = _XB_BASE.get(_xstrip(c), {0})
    if XB_ONLY:
        return sorted(b)
    v = x = 0
    for y in b:
        v |= y
    out = []
    while True:
        x = (x - 1) & v
        out.append(x)
        if not x:
            return out
TILE_CONFIGS = list(dict.fromkeys(c[:5] + (c[5] | x,) for c in TILE_CONFIGS for x in _xsets(c)))
NPART = 1048576
NPART_MODE = 3
NPART_MAXM = 64
NPART_CT, NPART_T = 8, 64
_NPART_CFGS = frozenset(c[:5] + (c[5] | NPART,) for m in range(1, NPART_MAXM + 1) for c in (
    _tiles(m)[1], _undirect(_tiles(m)[1])) if c[0] == 8 and c[5] & 2048 and (c[5] & 2 or c[5] & 1024))
_NPART_CFGS |= frozenset(c[:5] + (c[5] ^ BDRES,) for c in _NPART_CFGS
                         if _bd(c) and c[:5] + ((c[5] & ~NPART) ^ BDRES,) in TILE_CONFIGS)
TILE_CONFIGS += sorted(_NPART_CFGS)
MAX_PARTS = 4
MAX_TOKENS = 1 << 16
def _parts(m):
    return 1
CUDA_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
namespace {
__device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
__device__ __forceinline__ uint32_t bf16x2_fma0(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
  return d;
}
__device__ __forceinline__ void place6(uint32_t q, uint32_t (&a)[4]) {
  constexpr uint32_t M = 0x81C081C0u;
  const uint32_t d = __funnelshift_r(q, q, 6);
  a[0] = q & M;
  a[1] = (q << 4) & M;
  a[2] = d & M;
  a[3] = lop3_or_and((q << 6) & 0x00400040u, d << 4, 0x81808180u);
}
__device__ __forceinline__ void dequant(uint32_t q, uint32_t sg, uint32_t sg8, uint32_t (&a)[4]) {
  uint32_t p[4];
  place6(q, p);
  a[0] = bf16x2_fma0(p[0], sg);
  a[1] = bf16x2_fma0(p[1], sg8);
  a[2] = bf16x2_fma0(p[2], sg);
  a[3] = bf16x2_fma0(p[3], sg8);
}
__device__ __forceinline__ uint32_t bf16x2_mul_lo(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n\t.reg .b16 l, h;\n\t.reg .b32 b;\n\tmov.b32 {l, h}, %2;\n\tmov.b32 b, {l, l};\n\t"
      "fma.rn.bf16x2 %0, %1, b, %3;\n\t}" : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));
  return d;
}
__device__ __forceinline__ uint32_t bf16x2_mul_hi(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n\t.reg .b16 l, h;\n\t.reg .b32 b;\n\tmov.b32 {l, h}, %2;\n\tmov.b32 b, {h, h};\n\t"
      "fma.rn.bf16x2 %0, %1, b, %3;\n\t}" : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));
  return d;
}
__device__ __forceinline__ void dequant_sp(uint32_t q, uint32_t s, uint32_t (&a)[4]) {
  uint32_t p[4];
  place6(q, p);
  a[0] = bf16x2_mul_lo(p[0], s);
  a[1] = bf16x2_mul_hi(p[1], s);
  a[2] = bf16x2_mul_lo(p[2], s);
  a[3] = bf16x2_mul_hi(p[3], s);
}
template <bool FAST>
__device__ __forceinline__ uint32_t scale2(uint32_t s, int kt) {
  if (FAST) {
    uint32_t t = __byte_perm(s, 0, 0x4040 | (kt << 8) | kt);
    return t * 16u + 0x77807780u;
  } else {
    uint32_t b = (s >> (8 * kt)) & 0xFF;
    __nv_fp8_e4m3 f;
    f.__x = (__nv_fp8_storage_t)b;
    float v = float(f) * 6.646139978924579e+35f;
    __nv_bfloat16 h = __float2bfloat16_rn(v);
    uint32_t u = *reinterpret_cast<uint16_t*>(&h);
    return u | (u << 16);
  }
}
template <bool FAST>
__device__ __forceinline__ uint32_t scale_pair(uint32_t sg, uint32_t sg8, int kt) {
  if (FAST) {
    uint32_t t;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(t) : "r"(sg), "r"(sg8), "r"(kt | (8 | kt) << 4 | (4 + kt) << 8 | (12 + kt) << 12));
    return t * 16u + 0x77807780u;
  } else {
    return (scale2<false>(sg, kt) & 0xFFFFu) | (scale2<false>(sg8, kt) & 0xFFFF0000u);
  }
}
__device__ __forceinline__ void dequant_r9(uint32_t q, uint32_t s, uint32_t (&a)[4]) {
  constexpr uint32_t M = 0x81C081C0u;
  a[0] = bf16x2_mul_lo((q & 0x81808180u) | __umulhi(q & 0x40004000u, 1u << 24), s);
  a[1] = bf16x2_mul_hi((q << 6) & M, s);
  a[2] = bf16x2_mul_lo((q << 2) & M, s);
  a[3] = bf16x2_mul_hi(__funnelshift_r(q, q, 4) & M, s);
}
constexpr float R9_UNSCALE = 4194304.f;
__device__ __forceinline__ uint32_t e4m3_bf16_p104(uint32_t b) {
  __nv_fp8_e4m3 f;
  f.__x = (__nv_fp8_storage_t)b;
  __nv_bfloat16 h = __float2bfloat16_rn(float(f) * 2.028240960365167e+31f);
  return *reinterpret_cast<uint16_t*>(&h);
}
template <bool FAST>
__device__ __forceinline__ uint32_t scale_r9(uint2 s, int kt) {
  const uint32_t w = kt < 2 ? s.x : s.y;
  const uint32_t t = (kt & 1) ? __byte_perm(w, w, 0x2103) : w;
  if (FAST) {
    return (t & 0x0FF00FF0u) | 0x70007000u;
  } else {
    return e4m3_bf16_p104((t >> 4) & 0xFF) | e4m3_bf16_p104((t >> 20) & 0xFF) << 16;
  }
}
template <bool FAST, bool R9>
__device__ __forceinline__ uint32_t scale_kp(uint32_t sw, int i) {
  if (FAST) {
    const uint32_t t = __byte_perm(sw, 0, (2 * i) | 4 << 4 | (2 * i + 1) << 8 | 4 << 12);
    return t * 16u + (R9 ? 0x70007000u : 0x77807780u);
  } else {
    const uint32_t lo = (sw >> (16 * i)) & 0xFF, hi = (sw >> (16 * i + 8)) & 0xFF;
    if (R9) return e4m3_bf16_p104(lo) | e4m3_bf16_p104(hi) << 16;
    return (scale2<false>(lo, 0) & 0xFFFFu) | (scale2<false>(hi, 0) & 0xFFFF0000u);
  }
}
__device__ __forceinline__ void bd_scales(uint32_t w, uint32_t c, float (&f)[4]) {
  constexpr uint32_t M = 0x07F00000u;
  f[0] = __uint_as_float(lop3_or_and(c, w, M));
  f[1] = __uint_as_float(lop3_or_and(c, w << 7, M));
  f[2] = __uint_as_float(lop3_or_and(c, w << 14, M));
  f[3] = __uint_as_float(lop3_or_and(c, __funnelshift_r(w, w, 7), M));
}
constexpr uint32_t BD_PRE = 0x5F805F80u;
constexpr float BD_UNSCALE = 1.1805916207174113e21f;
template <bool GATED, bool FAST, int VAR>
__host__ __device__ constexpr bool bd_compact_x() {
  return (VAR & 1) && (VAR & 1024) && !(VAR & (2 | 8388608)) && (GATED || (VAR & 2048)) && FAST && (VAR & 8192);
}
constexpr int BD_XSTAGE = 448;
template <bool GATED, bool FAST, int VAR>
__host__ __device__ constexpr bool bd_resident() {
  return bd_compact_x<GATED, FAST, VAR>() && (VAR & 67108864);
}
constexpr int BDR_CH = 8, BDR_REC = 608;
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_z(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%10,%10,%10,%10};"
      : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(0.f));
}
__device__ __forceinline__ float bf16_round(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}
}
namespace {
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const int n = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(s), "l"(gmem), "r"(n));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
__device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int atom_add_acq_rel(int* p, int v) {
  int old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
  return old;
}
__device__ __forceinline__ int ld_relaxed(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void wait_at_least(const int* p, int target) {
  if (ld_acquire(p) >= target) return;
  for (uint32_t n = 0; ld_relaxed(p) < target; ++n) {
    if (n > (1u << 24)) __trap();
    __nanosleep(128);
  }
  ld_acquire(p);
}
__device__ __forceinline__ void fence_acquire_gpu() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
  asm volatile("fence.acquire.gpu;" ::: "memory");
#else
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
#endif
}
__device__ __forceinline__ void wait_relaxed(const int* p, int target) {
  for (uint32_t n = 0; ld_relaxed(p) < target; ++n) {
    if (n > (1u << 24)) __trap();
    __nanosleep(128);
  }
  fence_acquire_gpu();
}
constexpr int G2F_STRIDE = 32;
constexpr int K2_CNT_OFF = 1 << 19;
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ void group_sync(int id, int threads) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory");
}
template <int KS, int THREADS>
__device__ __forceinline__ void slice_sync(int ks) {
  static_assert(KS >= 1 && KS <= 8, "1-8 K slices");
  if (KS == 1 || ks == 0) asm volatile("bar.sync 1, %0;" ::"n"(THREADS) : "memory");
  else if (KS == 2 || ks == 1) asm volatile("bar.sync 2, %0;" ::"n"(THREADS) : "memory");
  else if (KS <= 4) {
    if (ks == 2) asm volatile("bar.sync 3, %0;" ::"n"(THREADS) : "memory");
    else asm volatile("bar.sync 4, %0;" ::"n"(THREADS) : "memory");
  } else {
    if (ks == 2) asm volatile("bar.sync 3, %0;" ::"n"(THREADS) : "memory");
    else if (ks == 3) asm volatile("bar.sync 4, %0;" ::"n"(THREADS) : "memory");
    else if (ks == 4) asm volatile("bar.sync 5, %0;" ::"n"(THREADS) : "memory");
    else if (ks == 5) asm volatile("bar.sync 6, %0;" ::"n"(THREADS) : "memory");
    else if (ks == 6) asm volatile("bar.sync 7, %0;" ::"n"(THREADS) : "memory");
    else asm volatile("bar.sync 8, %0;" ::"n"(THREADS) : "memory");
  }
}
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void prefetch_l2(const void* p, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
#endif
}
constexpr int PF_D = 8;
constexpr int PF_G = 4;
constexpr int SELF_PMAX = 512;
constexpr int SMEM_ALIGN = 128;
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
#endif
}
__device__ __forceinline__ void mbar_fence_init() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("fence.mbarrier_init.release.cluster;\n\tfence.proxy.async.shared::cta;" ::: "memory");
#endif
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%3], %2;\n\t"
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
      ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
#endif
}
__device__ __forceinline__ void bulk_load_tx(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%3], %2;\n\t"
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
      ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
#endif
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t done = 0;
  for (uint32_t n = 0;; ++n) {
    asm volatile(
        "{\n\t.reg .pred p;\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\t"
        "selp.u32 %0, 1, 0, p;\n\t}"
        : "=r"(done) : "r"(bar), "r"(parity) : "memory");
    if (done) break;
    if (n > (1u << 26)) __trap();
  }
#endif
}
__device__ __forceinline__ void mbar_init_cta(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_inval_cta(uint32_t bar) {
  asm volatile("mbarrier.inval.shared.b64 [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("{\n\t.reg .b64 st;\n\tmbarrier.arrive.shared.b64 st, [%0];\n\t}" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void cp_async_arrive(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait_cta(uint32_t bar, uint32_t parity) {
  for (uint32_t n = 0;; ++n) {
    uint32_t done;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}"
        : "=r"(done) : "r"(bar), "r"(parity) : "memory");
#else
    asm volatile("{\n\t.reg .pred p;\n\tmbarrier.test_wait.parity.shared.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}"
                 : "=r"(done) : "r"(bar), "r"(parity) : "memory");
#endif
    if (done) break;
    if (n > (1u << 26)) __trap();
  }
}
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}
bool pdl_supported() {
  static int major = -1;
  if (major < 0) {
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  }
  return major >= 9;
}
template <typename... Params, typename... Args>
void launch_k(bool pdl, void (*kern)(Params...), dim3 grid, dim3 block, size_t smem, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl && pdl_supported() ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, static_cast<Params>(args)...));
}
template <typename... Params, typename... Args>
void launch_pdl(void (*kern)(Params...), dim3 grid, dim3 block, size_t smem, Args... args) {
  launch_k(true, kern, grid, block, smem, args...);
}
}
constexpr int NORM_H_DEV = 4096;
struct NormArgs {
  const int* ids;
  const float* tw;
  const float* nw;
  __nv_bfloat16* out;
  float* ssp;
  int* cnt;
  int M;
  float eps;
  int tail;
};
template <bool GATED, int VAR>
constexpr bool row_loop() {
  return GATED && (VAR & 1048576) && ((VAR & 2) || ((VAR & 1024) && !(VAR & 8388608))) && !(VAR & 4194304);
}
constexpr int HOTF = 1 << 30;
constexpr int HOT_REC = 1152;
constexpr int HOT_MAXT = (1 << 14) - 1;
#ifndef HOT_ILV64
#define HOT_ILV64 true
#endif
#ifndef HOT_ILV128
#define HOT_ILV128 true
#endif
#ifndef HOT_ILV16
#define HOT_ILV16 true
#endif
#ifndef HOT_NA64
#define HOT_NA64 2
#endif
#ifndef HOT_NA128
#define HOT_NA128 2
#endif
#ifndef HOT_NA16
#define HOT_NA16 2
#endif
#ifndef HOT_KU16
#define HOT_KU16 1
#endif
#ifndef HOT_S16
#define HOT_S16 4
#endif
#ifndef HOT_G2S
#define HOT_G2S 4
#endif
#ifndef HOT_G2NA
#define HOT_G2NA 2
#endif
#ifndef HOT_FNC
#define HOT_FNC 0
#endif
#ifndef HOT_NODENSE
#define HOT_NODENSE 0
#endif
#ifndef SASW_W5
#define SASW_W5 1
#endif
#ifndef SASW_DD
#define SASW_DD 1
#endif
#ifndef SASW_DU
#define SASW_DU 1
#endif
#ifndef SASW_XQ
#define SASW_XQ 1
#endif
#ifndef SASW_OPA16
#define SASW_OPA16 1
#endif
#ifndef BDR_FULL
#define BDR_FULL 0
#endif
#ifndef BDR_SPLIT
#define BDR_SPLIT 0
#endif
#ifndef ROLL_ST
#define ROLL_ST 0
#endif
#ifndef HOT_MINB16
#define HOT_MINB16 1
#endif
template <int NTILE, int N, int KU, int S>
struct HotCfg {
  static constexpr int RPC = NTILE / 2, NTH = NTILE * 32;
  static constexpr int BSUB = N * 128, BST = KU * BSUB, WK = RPC * HOT_REC, WST = KU * WK, ST = BST + WST;
  static constexpr int SMEM = S * ST + 16 * S + 1024;
};
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ uint64_t hot_desc(uint32_t addr) {
  return uint64_t((addr >> 4) & 0x3fffu) | (uint64_t(1) << 16) | (uint64_t(1024 >> 4) << 32) | (uint64_t(1) << 62);
}
__device__ __forceinline__ uint64_t hot_desc_lo(uint32_t lo) {
  return uint64_t(lo) | (uint64_t(1024 >> 4) << 32) | (uint64_t(1) << 62);
}
template <int R>
__device__ __forceinline__ void hot_fence_acc(float (&d)[R]) {
#pragma unroll
  for (int i = 0; i < R; ++i) asm volatile("" : "+f"(d[i])::"memory");
}
#define HOT_R8(b) "+f"(d[b]), "+f"(d[b + 1]), "+f"(d[b + 2]), "+f"(d[b + 3]), "+f"(d[b + 4]), "+f"(d[b + 5]), \
                  "+f"(d[b + 6]), "+f"(d[b + 7])
#define HOT_R32(b) HOT_R8(b), HOT_R8(b + 8), HOT_R8(b + 16), HOT_R8(b + 24)
template <int N>
__device__ __forceinline__ void hot_wgmma(float (&d)[N / 2], const uint32_t (&a)[4], uint64_t db) {
  static_assert(N == 64 || N == 128, "n64 / n128 token tiles");
  if constexpr (N == 64) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,"
                 "%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}"
                 : HOT_R32(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
  } else {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,"
                 "%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,"
                 "%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p, 1, 1, 0;\n}"
                 : HOT_R32(0), HOT_R32(32) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
  }
}
#undef HOT_R8
#undef HOT_R32
#endif
template <bool GATED, bool FAST, int NTILE, int N, int KU, int S, bool ILV, int NA>
__device__ __forceinline__ void moe_dense_cta(const __nv_bfloat16* __restrict__ act, const char* __restrict__ Wp,
                                              const float* __restrict__ gscale, __nv_bfloat16* __restrict__ out,
                                              const int* __restrict__ sorted, int* __restrict__ tcnt, int e, int slot0,
                                              int nvalid, int local_start, int NC, int K, int c, uint32_t smem_s) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using C = HotCfg<NTILE, N, KU, S>;
  constexpr int RPC = C::RPC, NTH = C::NTH, ND = N / 2, NJ = N / 8;
  constexpr int XP = N * 8 * KU / NTH;
  constexpr int WPC = KU * RPC * (HOT_REC / 16);
  constexpr int WP = (WPC + NTH - 1) / NTH;
  static_assert(NTILE % 4 == 0 && XP * NTH == N * 8 * KU && S >= NA + 1 && (NA == 1 || NA == 2),
                "warpgroups of 4 warps, whole token pieces, a stage to refill");
  const int nch = K / (64 * KU);
  const int eg = e + local_start, kc64 = K / 64;
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0), g = lane >> 2;
  const int ti = GATED ? warp / RPC : warp & 1, rr = GATED ? warp % RPC : warp >> 1;
  const uint32_t b_s = (smem_s + 1023u) & ~1023u;
  const uint32_t w_s = b_s + S * C::BST;
  const uint32_t full_s = w_s + S * C::WST, empty_s = full_s + 8 * S;
  if (tid == 0) {
#pragma unroll
    for (int st = 0; st < S; ++st) {
      mbar_init_cta(full_s + 8 * st, NTH);
      mbar_init_cta(empty_s + 8 * st, NTILE);
    }
  }
  constexpr int RS8 = NTH / 8, NR = N / RS8;
  static_assert(NR * RS8 == N && RS8 % 8 == 0 && XP == NR * KU, "token rows per thread");
  const char* const xbase = reinterpret_cast<const char*>(act) + (tid & 7) * 16;
  const uint32_t xd0 = (tid >> 3) * 128 + (((tid & 7) ^ ((tid >> 3) & 7)) << 4);
  uint32_t xo[NR], xm = 0;
#pragma unroll
  for (int i = 0; i < NR; ++i) {
    const int n = (tid >> 3) + i * RS8;
    const bool v = n < nvalid;
    const int row = !v ? 0 : GATED ? sorted[slot0 + n] / 8 : slot0 + n;
    xo[i] = (uint32_t)row * (uint32_t)(K * 2);
    xm |= (v ? 1u : 0u) << i;
  }
  const int tpe = NC / (GATED ? 16 : 32);
  const char* const wsrc = Wp + (size_t)(eg * tpe + c * RPC) * kc64 * HOT_REC;
  uint32_t wso[WP], wdo[WP];
#pragma unroll
  for (int i = 0; i < WP; ++i) {
    const int v = tid + i * NTH, h = v / (RPC * 72), r = (v / 72) % RPC, p = v % 72;
    wso[i] = (uint32_t)((r * kc64 + h) * HOT_REC + p * 16);
    wdo[i] = v < WPC ? (uint32_t)(h * C::WK + r * HOT_REC + p * 16) : 0xffffffffu;
  }
  const char* xq[NR];
  const char* wq[WP];
#pragma unroll
  for (int i = 0; i < NR; ++i) {
    xq[i] = xbase + xo[i];
    if constexpr (SASW_XQ) asm("" : "+l"(xq[i]));
  }
#pragma unroll
  for (int i = 0; i < WP; ++i) {
    wq[i] = wsrc + wso[i];
    if constexpr (SASW_XQ) asm("" : "+l"(wq[i]));
  }
  auto load_x = [&](int s, int st) {
#ifdef OKC_G0_NOX
    return;
#endif
    const char* const src = xbase + (size_t)s * KU * 128;
#pragma unroll
    for (int h = 0; h < KU; ++h)
#pragma unroll
      for (int i = 0; i < NR; ++i)
        if (xm >> i & 1)
          asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
                       ::"r"(b_s + st * C::BST + h * C::BSUB + i * RS8 * 128 + xd0),
                       "l"(SASW_XQ ? xq[i] + ((size_t)s * KU * 128 + h * 128) : src + xo[i] + h * 128));
  };
  auto load_w = [&](int s, int st) {
#pragma unroll
    for (int i = 0; i < WP; ++i)
      if (WPC % NTH == 0 || wdo[i] != 0xffffffffu)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(w_s + st * C::WST + wdo[i]),
                     "l"(SASW_XQ ? wq[i] + (size_t)s * KU * HOT_REC : wsrc + wso[i] + (size_t)s * KU * HOT_REC));
  };
  __syncthreads();
  if (!GATED) {
#pragma unroll
    for (int st = 0; st < S - NA; ++st) load_w(st, st);
    if (tid == 0) wait_at_least(tcnt, K / 16);
    __syncthreads();
  }
#pragma unroll
  for (int st = 0; st < S - NA; ++st) {
    load_x(st, st);
    if (GATED) load_w(st, st);
    cp_async_arrive(full_s + 8 * st);
  }
  float d[ND];
#pragma unroll
  for (int i = 0; i < ND; ++i) d[i] = 0.f;
  uint32_t a0[4 * KU][4], a1[NA == 2 ? 4 * KU : 1][4];
  const uint32_t r_codes = rr * HOT_REC + ti * 512 + lane * 16, r_sc = rr * HOT_REC + 1024 + ti * 64 + g * 8;
  const uint32_t dlo_b = SASW_DD ? (uint32_t)hot_desc(b_s) : 0u;
  auto stepc = [&](int st, int ns, int rs, bool rf, bool we, uint32_t pe, uint32_t pf, bool ar, int as,
                   uint32_t (&a)[4 * KU][4]) {
    auto refill = [&]() {
      if (rf) {
        if (we) mbar_wait_cta(empty_s + 8 * rs, pe);
        load_x(ns, rs);
        load_w(ns, rs);
        cp_async_arrive(full_s + 8 * rs);
      }
    };
    if (!HOT_FNC) refill();
    mbar_wait_cta(full_s + 8 * st, pf);
    uint4 q[KU];
    uint2 sv[KU];
    const uint32_t wa = w_s + st * C::WST;
#pragma unroll
    for (int h = 0; h < KU; ++h) {
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q[h].x), "=r"(q[h].y), "=r"(q[h].z), "=r"(q[h].w)
                   : "r"(wa + h * C::WK + r_codes));
      asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(sv[h].x), "=r"(sv[h].y) : "r"(wa + h * C::WK + r_sc));
    }
    if (!ILV) {
#pragma unroll
      for (int kt = 0; kt < 4 * KU; ++kt)
        dequant_sp((&q[kt / 4].x)[kt % 4], scale_pair<FAST>(sv[kt / 4].x, sv[kt / 4].y, kt % 4), a[kt]);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if (HOT_FNC) refill();
    hot_fence_acc(d);
    if (!ILV) asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    const uint32_t bd = b_s + st * C::BST;
    const uint32_t dlo = dlo_b + st * (C::BST / 16);
#pragma unroll
    for (int kt = 0; kt < 4 * KU; ++kt) {
      if (ILV) {
        dequant_sp((&q[kt / 4].x)[kt % 4], scale_pair<FAST>(sv[kt / 4].x, sv[kt / 4].y, kt % 4), a[kt]);
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      }
      const uint32_t off = (kt / 4) * C::BSUB + (kt % 4) * 32;
      hot_wgmma<N>(d, a[kt], SASW_DD ? hot_desc_lo(dlo + off / 16) : hot_desc(bd + off));
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    if (NA == 2) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    hot_fence_acc(d);
    if (ar) {
      __syncwarp();
      if (lane == 0) mbar_arrive(empty_s + 8 * as);
    }
  };
  auto step = [&](int s, uint32_t (&a)[4 * KU][4]) {
    const int st = s % S;
    auto refill = [&]() {
      const int ns = s + S - NA, rs = ns % S;
      if (ns < nch) {
        if (ns >= S) mbar_wait_cta(empty_s + 8 * rs, ((ns / S) - 1) & 1);
        load_x(ns, rs);
        load_w(ns, rs);
        cp_async_arrive(full_s + 8 * rs);
      }
    };
    if (!HOT_FNC) refill();
    mbar_wait_cta(full_s + 8 * st, (s / S) & 1);
    uint4 q[KU];
    uint2 sv[KU];
    const uint32_t wa = w_s + st * C::WST;
#pragma unroll
    for (int h = 0; h < KU; ++h) {
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q[h].x), "=r"(q[h].y), "=r"(q[h].z), "=r"(q[h].w)
                   : "r"(wa + h * C::WK + r_codes));
      asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(sv[h].x), "=r"(sv[h].y) : "r"(wa + h * C::WK + r_sc));
    }
    if (!ILV) {
#pragma unroll
      for (int kt = 0; kt < 4 * KU; ++kt)
        dequant_sp((&q[kt / 4].x)[kt % 4], scale_pair<FAST>(sv[kt / 4].x, sv[kt / 4].y, kt % 4), a[kt]);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if (HOT_FNC) refill();
    hot_fence_acc(d);
    if (!ILV) asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    const uint32_t bd = b_s + st * C::BST;
#pragma unroll
    for (int kt = 0; kt < 4 * KU; ++kt) {
      if (ILV) {
        dequant_sp((&q[kt / 4].x)[kt % 4], scale_pair<FAST>(sv[kt / 4].x, sv[kt / 4].y, kt % 4), a[kt]);
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      }
      const uint32_t off = (kt / 4) * C::BSUB + (kt % 4) * 32;
      hot_wgmma<N>(d, a[kt], SASW_DD ? hot_desc_lo(dlo_b + (st * C::BST + off) / 16) : hot_desc(bd + off));
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    if (NA == 2) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    hot_fence_acc(d);
    if (s >= NA - 1) {
      __syncwarp();
      if (lane == 0) mbar_arrive(empty_s + 8 * ((s + S - NA + 1) % S));
    }
  };
  int s = 0;
  if constexpr (SASW_DU && NA == 2 && S == 4) {
    uint32_t ph = 0;
    do {
      const bool more = s + S < nch, nf = s > 0;
      stepc(0, s + 2, 2, true, nf, ph ^ 1, ph, nf, 3, a0);
      stepc(1, s + 3, 3, true, nf, ph ^ 1, ph, true, 0, a1);
      stepc(2, s + 4, 0, more, true, ph, ph, true, 1, a0);
      stepc(3, s + 5, 1, more, true, ph, ph, true, 2, a1);
      ph ^= 1u;
      s += S;
    } while (s < nch);
  } else if constexpr (NA == 2) {
    do {
      step(s, a0);
      step(s + 1, a1);
      s += 2;
    } while (s < nch);
  } else {
    do {
      step(s, a0);
    } while (++s < nch);
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  hot_fence_acc(d);
  if (!GATED) pdl_trigger();
  const float gs = gscale[eg] * 128.f;
  constexpr int COLS = GATED ? NTILE * 8 : NTILE * 16;
  constexpr int ES = GATED ? COLS * 4 + 16 : COLS * 2 + 16;
  static_assert(N * ES <= S * C::BST, "the exchange fits the token stages");
  __syncthreads();
  const int wi = warp & 3, t = lane & 3;
  const int col = GATED ? rr * 16 + g : (warp >> 2) * 64 + wi * 16 + g;
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
      const int n = 8 * j + 2 * t + cc;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const unsigned short v = __bfloat16_as_ushort(__float2bfloat16_rn(d[4 * j + 2 * h + cc] * gs));
        const uint32_t a = GATED ? b_s + n * ES + (col + 8 * h) * 4 + ti * 2 : b_s + n * ES + (col + 8 * h) * 2;
        asm volatile("st.shared.u16 [%0], %1;" ::"r"(a), "h"(v) : "memory");
      }
    }
  __syncthreads();
  constexpr int PR = COLS / 8;
  for (int v = tid; v < nvalid * PR; v += NTH) {
    const int n = v / PR, qq = v % PR;
    uint4 o;
    if (GATED) {
      uint32_t e8[8];
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(e8[0]), "=r"(e8[1]), "=r"(e8[2]), "=r"(e8[3])
                   : "r"(b_s + n * ES + qq * 32));
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(e8[4]), "=r"(e8[5]), "=r"(e8[6]), "=r"(e8[7])
                   : "r"(b_s + n * ES + qq * 32 + 16));
      uint32_t ow[4];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float gt = __uint_as_float(e8[i] << 16), up = __uint_as_float(e8[i] & 0xFFFF0000u);
        const uint32_t ob = __bfloat16_as_ushort(__float2bfloat16_rn(gt / (1.f + __expf(-gt)) * up));
        ow[i / 2] = i & 1 ? ow[i / 2] | ob << 16 : ob;
      }
      o = make_uint4(ow[0], ow[1], ow[2], ow[3]);
      *reinterpret_cast<uint4*>(out + (size_t)(slot0 + n) * NC + c * COLS + qq * 8) = o;
    } else {
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(o.x), "=r"(o.y), "=r"(o.z), "=r"(o.w)
                   : "r"(b_s + n * ES + qq * 16));
      *reinterpret_cast<uint4*>(out + (size_t)sorted[slot0 + n] * NC + c * COLS + qq * 8) = o;
    }
  }
  if (GATED) {
    __syncthreads();
    if (tid == 0) red_release_add(tcnt, COLS / 16);
  }
#else
  __trap();
#endif
}
template <bool GATED, bool FAST, int BT, int NTILE, int KSPLIT, int KU, int STAGES, int VAR>
__device__ __forceinline__ bool moe_gemm_row(
    const __nv_bfloat16* __restrict__ act, const uint4* __restrict__ W, const uint2* __restrict__ S,
    const float* __restrict__ gscale, __nv_bfloat16* __restrict__ out, const int* __restrict__ sorted,
    const int* __restrict__ bexp, int local_start, int LC, int N, int K, int part, int nparts, int maxb,
    NormArgs na, int row) {
  constexpr int NT = GATED || (VAR & 2048) ? 2 : 1;
  constexpr int NJ = BT / 8;
  constexpr int KC = 64 * KU;
  constexpr int LDX = KC + 8;
  constexpr int NW = NTILE * KSPLIT;
  constexpr int GT = NTILE * 32;
  constexpr bool XONE = (VAR & 32768) && (VAR & 1024);
  constexpr int XR = XONE ? 1 : BT;
  constexpr bool BDX = bd_compact_x<GATED, FAST, VAR>();
  constexpr int X_STAGE = BDX ? BD_XSTAGE : XR * LDX;
  constexpr int ZR = XONE ? STAGES * X_STAGE * 2 : 0;
  constexpr int REC = NT * 576;
  constexpr int W_STAGE = KU * REC;
  constexpr int NCP = W_STAGE / 16;
  constexpr bool NFIRST = VAR & 2, EARLY = VAR & 8, WFIRST = VAR & 128, TRIG0 = VAR & 256;
  constexpr bool SPAIR = VAR & 512, DIRECT = VAR & 1024, PAIR = !GATED && (VAR & 2048);
  static_assert(!DIRECT || BT == 8, "at most 8 tokens: one block of 8 slots per expert");
  constexpr bool XPIPE = (VAR & 32768) && !(VAR & 1024);
  constexpr bool WSL = VAR & 16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
  constexpr bool BULK = false;
#else
  constexpr bool BULK = WSL;
#endif
  constexpr bool BLKX = BULK && XPIPE, BLKE = BULK && !XPIPE && KSPLIT > 1, BLKS = BULK && !XPIPE && KSPLIT == 1;
  constexpr bool NO_MATH = VAR & 32, NO_REFILL = VAR & 64;
  constexpr bool LOOK = false;
  constexpr bool ROLL = ROLL_ST >> (BT == 8 ? 0 : BT == 16 ? 1 : 2) & 1;
  constexpr bool HOT = VAR & 4096;
  static_assert(!HOT || ((VAR & 2) && (VAR & 4) && KSPLIT == 1 && (BT == 16 || BT == 32) && NTILE == BT / 4 &&
                         !(VAR & (1 | 1024 | 4194304 | 524288))),
                "dense tiles: N-first block rows with G2F, one K slice, 4 warps at BT16, 8 at BT32");
  static_assert(!XPIPE || (KSPLIT == 1 && STAGES >= 2 && !LOOK && !EARLY && !NO_REFILL && !(VAR & 33554432)),
                "x pipeline: one K slice, the plain refill order");
  static_assert(!WSL || (!LOOK && !EARLY && !NO_REFILL && !WFIRST), "bulk weights: the plain refill order, the "
                "weights issued after the routing");
  constexpr bool GDISP = (VAR & 8192) && NJ > 1;
  constexpr bool R9 = VAR & 16384;
  constexpr bool KPERM = VAR & 65536;
  static_assert(!KPERM || R9 || SPAIR, "K-permuted lanes use the scale-pair dequant forms");
  constexpr bool XB = (VAR & 67108864) && NFIRST;
  constexpr bool OPB = XB && GATED;
  constexpr bool OPA = (!GATED && BT == 8 && (NTILE == 2 || (NTILE == 1 && STAGES == 4) || ((VAR & 1) && NFIRST))) || OPB ||
                       (SASW_OPA16 && !GATED && BT == 16 && (VAR & 4096) && (VAR & 4) && (VAR & 2048) && NFIRST);
  constexpr bool NO_DEQ = VAR & 131072, NO_MMA = VAR & 262144;
  constexpr bool NO_X = VAR & 33554432;
#ifdef OKC_G0_NOW
  constexpr bool G0_NOW = true;
#else
  constexpr bool G0_NOW = false;
#endif
#ifdef OKC_G0_NOX
  constexpr bool G0_NOX = true;
#else
  constexpr bool G0_NOX = false;
#endif
  constexpr bool XCA = VAR & 134217728;
  constexpr bool GD2 = (VAR & 268435456) && GDISP && NJ > 2;
  constexpr bool GD3 = (VAR & 536870912) && GD2 && NJ > 3;
  constexpr bool EX2 = GD2 || (GDISP && NJ == 2);
  constexpr bool TIMELINE = VAR & 1073741824;
  unsigned long long tl_entry = 0, tl_route = 0;
  if (TIMELINE) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tl_entry));
  constexpr bool FNORM = VAR & 524288;
  constexpr bool NOZF = VAR & 2097152;
  constexpr bool SELF = (VAR & 4194304) && !DIRECT;
  constexpr bool TSA = (VAR & 1048576) && !DIRECT && !SELF && !NFIRST;
  constexpr bool TSB = (VAR & 67108864) && !DIRECT && !SELF && !NFIRST;
  constexpr bool COMPACT = (VAR & 8388608) && !DIRECT && !SELF && !NFIRST;
  constexpr bool DMULTI = DIRECT && ((VAR & 8388608) || NFIRST);
  constexpr bool DCOMPACT = DMULTI && !NFIRST;
  constexpr bool BD = (VAR & 1) && DIRECT && !DMULTI && NT == 2 && FAST;
  static_assert(!BD || (KPERM && KU == 2 && BT == 8 && NTILE == 1 && !XONE && !XPIPE && !LOOK && !EARLY &&
                        !NOZF && !(VAR & (131072 | 262144))),
                "BD: KP with k128 stages, one warp per K slice, the zero-once x rows");
  static_assert(BDX == (BD && (VAR & 8192)), "BD's compact x stages");
  constexpr bool BDR = bd_resident<GATED, FAST, VAR>();
  constexpr bool BDRF = BDR && (BDR_FULL >> (GATED ? 0 : 1) & 1);
  constexpr int BDR_PRE = BDR && (BDR_SPLIT >> (GATED ? 0 : 1) & 1) ? STAGES - 1 : BDR_CH;
  constexpr int XSL = BDR ? BDR_CH * BDR_REC : STAGES * X_STAGE * 2;
  static_assert(XSL % SMEM_ALIGN == 0 || !BDR, "BDR: the weight stages stay aligned");
  constexpr bool BDM_CFG = (VAR & 1) && BT == 8 && NFIRST && !SELF && (DMULTI || !DIRECT);
  constexpr bool BDM = BDM_CFG && NT == 2 && FAST;
  static_assert(!BDM || (KPERM && KU == 2 && !XONE && !XPIPE && !WSL && !LOOK && !EARLY && !NOZF && !WFIRST &&
                         !GDISP && !(VAR & (131072 | 262144 | 4096))),
                "BDM: KP with k128 stages, the zero-once x rows, the weights issued after the routing");
  constexpr bool GRP = (VAR & 1) && NFIRST && !DIRECT && !SELF && !BDM_CFG;
  static_assert(!((COMPACT || GRP) && FNORM), "the fused norm indexes N tiles by blockIdx");
  constexpr bool SIGNAL = (VAR & 16777216) && !GATED && !FNORM;
  constexpr bool G2F = (VAR & 4) && !TSA && !TSB;
  static_assert(!(G2F && (SIGNAL || FNORM)), "na.cnt holds either the block counters or the token counters");
  constexpr bool EACQ = XB && !GATED && G2F;
  static_assert(!EACQ || !(GRP || COMPACT || TSA || TSB || SELF), "EACQ reads the block's counter before the routing");
  constexpr int ACQ_TID = (NW - 1) * 32;
  constexpr bool CG = (VAR & 8388608) && NFIRST && !GATED && G2F;
  constexpr bool RX = (VAR & 268435456) && BT == 8;
  static_assert(!RX || !(SELF || XONE || XPIPE || BULK || BDX || FNORM),
                "RX: no other user of the rows' barrier (SELF's prs, XONE's zero rows, the mbarrier inits, BDX's row 0)");
  constexpr bool RLOOP = row_loop<GATED, VAR>();
  static_assert(!RLOOP || !(GRP || FNORM), "the row loop walks plain block rows");
  constexpr bool KHALF = (VAR & 1048576) && !GATED && NFIRST && PAIR && G2F && (BT >= 16 || (BT == 8 && NTILE == 2 && KSPLIT == 2 && !TIMELINE)) && !FNORM && !SIGNAL && !GRP &&
                         !SELF && !DIRECT && (!WSL || KSPLIT == 1);
  constexpr bool NPART = (VAR & 1048576) && !GATED && BT == 8 && PAIR && (DIRECT || NFIRST) && !FNORM && !SIGNAL &&
                         !SELF && !TIMELINE;
  const bool g2f = G2F && na.cnt != nullptr;
  if (!GATED && g2f && blockIdx.x == gridDim.x - 1 && blockIdx.y == gridDim.y - 1) pdl_wait();
  extern __shared__ __align__(16) unsigned char smem_raw[];
  unsigned char* const smem =
      smem_raw + ((SMEM_ALIGN - (static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)) & (SMEM_ALIGN - 1))) &
                  (SMEM_ALIGN - 1));
  __shared__ int rows[BT];
  __shared__ int prs[SELF ? BT : 1];
  __shared__ int rcnt[SELF ? 32 : 1], rsel[SELF ? 3 : 1], rchk[SELF ? SELF_PMAX / 32 : 1];
  if (FNORM && GATED && part == 0) {
    const int nc = gridDim.x * gridDim.y;
    for (int T = blockIdx.y * gridDim.x + blockIdx.x; T < na.M; T += nc) {
      bool any = false;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int e = na.ids[T * 8 + k] - local_start;
        any |= e >= 0 && e < LC;
      }
      if (!any)
        for (int i = threadIdx.x; i < K / 8; i += blockDim.x)
          reinterpret_cast<uint4*>(na.out + (size_t)T * K)[i] = make_uint4(0, 0, 0, 0);
    }
  }
  if (GATED && !DIRECT && !SELF && !TSB) pdl_wait();
  const int rb = RLOOP ? row * (int)(NFIRST ? gridDim.y : gridDim.x) : 0;
  int blk = ((NFIRST ? blockIdx.y : blockIdx.x) + rb) * nparts + part;
  int ntb = NFIRST ? blockIdx.x : blockIdx.y;
  if (TSB) {
    const int used = bexp[maxb], i = blockIdx.y * gridDim.x + blockIdx.x;
    const int L = used * (int)(gridDim.y / 2), T = (na.tail < L / 2 ? na.tail : L / 2) / used * used;
    if (i >= 2 * T) {
      if (i == 0) pdl_wait();
      return false;
    }
    const int t = L - T + i / 2;
    blk = t % used;
    ntb = 2 * (t / used) + (i & 1);
  } else if (GRP) {
    const int gx = gridDim.x, i = blockIdx.y * gx + blockIdx.x, b = i / gx;
    const int eb = b < maxb ? bexp[b] : -1;
    if (eb >= 0) {
      int b0 = b, b1 = b + 1;
      while (b0 > 0 && bexp[b0 - 1] == eb) --b0;
      while (b1 < maxb && bexp[b1] == eb) ++b1;
      const int r = i - b0 * gx;
      blk = b0 + r % (b1 - b0);
      ntb = r / (b1 - b0);
    }
  } else if (COMPACT || TSA) {
    const int used = bexp[maxb], i = blockIdx.y * gridDim.x + blockIdx.x;
    const int L = used * (int)gridDim.y, T = !TSA ? 0 : (na.tail < L / 2 ? na.tail : L / 2) / used * used;
    if (i >= L - T) return false;
    blk = i % used;
    ntb = i / used;
  }
  int kj = -1;
  if (KHALF && na.tail > 0 && (BT != 8 || (int)blockIdx.y >= 10)) {
    const int used = CG ? __ldcg(bexp + maxb) : bexp[maxb], gx = gridDim.x;
    if ((int)blockIdx.y >= used - na.tail) {
      const int l = threadIdx.x & 31, nmax = min(min(na.tail, 31), min(used, maxb - used));
      bool ok = false;
      if (l < nmax) {
        const int b = used - 1 - l, eb = CG ? __ldcg(bexp + b) : bexp[b];
        ok = !(eb & HOTF) && (b == 0 || (CG ? __ldcg(bexp + b - 1) : bexp[b - 1]) != eb) &&
             (b + 1 == used || (CG ? __ldcg(bexp + b + 1) : bexp[b + 1]) != eb);
      }
      const int s0 = __ffs(~__ballot_sync(0xffffffffu, ok)) - 1, b0 = BT == 8 ? max(used - s0, 10) : used - s0, s = used - b0;
      if ((int)blockIdx.y >= b0) {
        const int j = ((int)blockIdx.y - b0) * gx + (int)blockIdx.x;
        if (j >= 2 * s * gx) return false;
        kj = j;
        blk = b0 + (j >> 1) / gx;
        ntb = (j >> 1) % gx;
      }
    }
  }
  int e;
  bool solo = true;
  int nused = 0;
  int pb = 0;
  unsigned pm0 = 0, pm1 = 0;
  if (DIRECT && !DMULTI) {
    const int l = threadIdx.x & 31;
    const int id = l < 8 ? sorted[l] : -1;
    const unsigned loc = __ballot_sync(0xffffffffu, l < 8 && id >= local_start && id < local_start + LC);
    if (RLOOP) nused = __popc(loc);
    if (blk >= __popc(loc)) return false;
    pb = __fns(loc, 0, blk + 1);
    e = __shfl_sync(0xffffffffu, id, pb) - local_start;
  } else if (DIRECT) {
    const int l = threadIdx.x & 31, P = na.M * 8;
    const int i0 = l < P ? (CG ? __ldcg(sorted + l) : sorted[l]) - local_start : -1;
    const int i1 = l + 32 < P ? (CG ? __ldcg(sorted + l + 32) : sorted[l + 32]) - local_start : -1;
    const bool v0 = i0 >= 0 && i0 < LC, v1 = i1 >= 0 && i1 < LC;
    const unsigned em = __reduce_or_sync(0xffffffffu, (v0 ? 1u << i0 : 0u) | (v1 ? 1u << i1 : 0u));
    const int used = __popc(em);
    if (RLOOP) nused = used;
    if (DCOMPACT) {
      const int i = blockIdx.y * gridDim.x + blockIdx.x;
      if (i >= used * (int)gridDim.y) return false;
      blk = i % used;
      ntb = i / used;
    } else if (blk >= used) {
      return false;
    }
    e = __fns(em, 0, blk + 1);
    pm0 = __ballot_sync(0xffffffffu, v0 && i0 == e);
    pm1 = __ballot_sync(0xffffffffu, v1 && i1 == e);
  } else if (SELF) {
    constexpr int MAXCK = (SELF_PMAX / 32 + NW - 1) / NW;
    const int l = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int P = na.M * 8, nck = (P + 31) / 32;
    if (blk >= maxb) return false;
    int pe[MAXCK];
    if (threadIdx.x < 32) rcnt[threadIdx.x] = 0;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < MAXCK; ++i) {
      const int c = w + i * NW, p = c * 32 + l;
      const int ex = p < P ? na.ids[p] - local_start : -1;
      pe[i] = ex >= 0 && ex < LC ? ex : -1;
      if (c < nck) {
        const unsigned m = __match_any_sync(0xffffffffu, pe[i]);
        if (pe[i] >= 0 && l == __ffs(m) - 1) atomicAdd(&rcnt[pe[i]], __popc(m));
      }
    }
    __syncthreads();
    if (threadIdx.x < 32) {
      const int n = l < LC ? rcnt[l] : 0, nb = (n + BT - 1) / BT;
      int sc = nb;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, sc, d);
        if (l >= d) sc += a;
      }
      const bool mine = blk >= sc - nb && blk < sc;
      if (mine) rsel[0] = l, rsel[1] = (blk - (sc - nb)) * BT, rsel[2] = n;
      if (!__ballot_sync(0xffffffffu, mine) && l == 0) rsel[0] = -1;
    }
    __syncthreads();
    e = rsel[0];
    if (e < 0) return false;
    const int r0 = rsel[1];
    unsigned bal[MAXCK];
#pragma unroll
    for (int i = 0; i < MAXCK; ++i) {
      const int c = w + i * NW;
      bal[i] = __ballot_sync(0xffffffffu, pe[i] == e);
      if (c < nck && l == 0) rchk[c] = __popc(bal[i]);
    }
    if (threadIdx.x < BT) prs[threadIdx.x] = -1;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < MAXCK; ++i) {
      const int c = w + i * NW;
      if (c < nck && pe[i] == e) {
        int rk = __popc(bal[i] & ((1u << l) - 1));
        for (int cc = 0; cc < c; ++cc) rk += rchk[cc];
        if (rk >= r0 && rk < r0 + BT) prs[rk - r0] = c * 32 + l;
      }
    }
    __syncthreads();
  } else {
    if (blk >= maxb) return false;
    if (RLOOP) nused = bexp[maxb];
    e = CG ? __ldcg(bexp + blk) : bexp[blk];
    if (BDM) solo = blk == 0 || (CG ? __ldcg(bexp + blk - 1) : bexp[blk - 1]) != e;
    if (e < 0) return false;
  }
  const bool more = RLOOP && blk + (int)(NFIRST ? gridDim.y : gridDim.x) * nparts < nused;
  auto dpair = [&](int r) -> int {
    if (!DMULTI) return r == 0 ? pb : -1;
    const int n0 = __popc(pm0);
    if (r < n0) return __fns(pm0, 0, r + 1);
    return r - n0 < __popc(pm1) ? 32 + __fns(pm1, 0, r - n0 + 1) : -1;
  };
  if (TRIG0 && (!RLOOP || row == 0)) pdl_trigger();
  if constexpr (HOT) {
    if (!HOT_NODENSE && (e & HOTF)) {
      constexpr int NTOK = BT == 32 ? 128 : 64;
      const int pairs = (e >> 16) & HOT_MAXT, off = (e >> 6) & 1023, ex = e & 63;
      const int cpt = N / (GATED ? NTILE * 8 : NTILE * 16);
      const int q = off * (int)gridDim.x + (int)blockIdx.x, tl = q / cpt, c = q % cpt;
      if (tl * NTOK >= pairs) return false;
      const int nv = min(NTOK, pairs - tl * NTOK), b0 = blk - off, slot0 = b0 * BT + tl * NTOK;
      int* const tc = na.cnt + (b0 + tl * (NTOK / BT)) * G2F_STRIDE;
      const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
      const char* const wp = reinterpret_cast<const char*>(S);
      if constexpr (BT == 32) {
        if (nv <= 64)
          moe_dense_cta<GATED, FAST, 8, 64, 2, GATED ? 4 : HOT_G2S, HOT_ILV64, GATED ? HOT_NA64 : HOT_G2NA>(
              act, wp, gscale, out, sorted, tc, ex, slot0, nv, local_start, N, K, c, sm);
        else
          moe_dense_cta<GATED, FAST, 8, 128, 1, GATED ? 4 : HOT_G2S, HOT_ILV128, GATED ? HOT_NA128 : HOT_G2NA>(
              act, wp, gscale, out, sorted, tc, ex, slot0, nv, local_start, N, K, c, sm);
      } else {
        moe_dense_cta<GATED, FAST, 4, 64, HOT_KU16, HOT_S16, HOT_ILV16, HOT_NA16>(act, wp, gscale, out, sorted, tc, ex,
                                                                                slot0, nv, local_start, N, K, c, sm);
      }
      return false;
    }
  }
  int g2v = 0;
  if (EACQ && g2f && threadIdx.x == ACQ_TID) g2v = ld_relaxed(na.cnt + blk * G2F_STRIDE);
  if (TIMELINE) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tl_route));
  const int eg = e + local_start;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int ks = warp / NTILE, wi = warp % NTILE;
  const int gtid = tid - ks * GT;
  const int nt = ntb * NTILE + wi;
  const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  uint32_t xs_s = smem_base + ks * XSL;
  if (OPA) asm("" : "+r"(xs_s));
  const uint32_t zr_s = smem_base + KSPLIT * XSL;
  constexpr int WSS = BULK ? NW * W_STAGE : W_STAGE;
  const uint32_t ws0_s = zr_s + ZR;
  const uint32_t ws_s = ws0_s + warp * (BULK ? W_STAGE : STAGES * W_STAGE);
  const int kc64 = K / 64;
  const int krange = (KHALF && kj >= 0 ? K / 2 : K) / KSPLIT;
  const int nch = krange / KC;
  const int kbase = (KHALF && kj >= 0 && (kj & 1) ? K / 2 : 0) + ks * krange;
  const int tpe = N / (PAIR ? 32 : 16);
  const char* wcta = reinterpret_cast<const char*>(W) + (size_t)(eg * tpe + ntb * NTILE) * kc64 * REC +
                     (size_t)(KHALF && kj >= 0 && (kj & 1) ? K / 2 / KC : 0) * (NW * W_STAGE);
  constexpr int WCH = WSL ? NW * W_STAGE : W_STAGE;
  const char* wsrc = WSL ? wcta + warp * W_STAGE
                         : reinterpret_cast<const char*>(W) + ((size_t)(eg * tpe + nt) * kc64 + kbase / 64) * REC;
  auto cp16 = [](uint32_t dst, const void* src, int n) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(n));
  };
  uint32_t bd_wd = ws_s + lane * 16;
  if constexpr (BDX || OPB) asm("" : "+r"(bd_wd));
  constexpr bool W5 = SASW_W5 && !BULK && NCP % 32 != 0;
  const uint32_t w5_o = W5 ? (NCP / 32 * 32 + lane % (NCP % 32 == 0 ? 32 : NCP % 32)) * 16 : 0;
  uint32_t w5_d = ws_s + w5_o;
  const char* w5_src = wsrc + w5_o;
  if constexpr (W5) {
    asm("" : "+r"(w5_d));
    asm("" : "+l"(w5_src));
  }
  const uint32_t xbar_s = ws0_s + NW * STAGES * W_STAGE, wbar_s = xbar_s;
  auto load_w = [&](int c, int st) {
    if (BULK) {
      if (tid == 0) {
        if (BLKX)
          bulk_load_tx(ws0_s + st * WSS, wcta + (size_t)c * (NW * W_STAGE), NW * W_STAGE, xbar_s + st * 8);
        else
          bulk_load(ws0_s + st * WSS, wcta + (size_t)c * (NW * W_STAGE), NW * W_STAGE, wbar_s + st * 8);
      }
      return;
    }
#pragma unroll
    for (int r = 0; r < (NCP + 31) / 32; ++r) {
      const int v = lane + r * 32;
      if (W5 && r == NCP / 32) {
        cp16(w5_d + st * WSS, w5_src + (size_t)c * WCH, 16);
      } else if (NCP % 32 == 0 || v < NCP) {
        if constexpr (BDX || OPB)
          cp16(bd_wd + st * WSS + r * 512, wsrc + (size_t)c * WCH + v * 16, 16);
        else
          cp16(ws_s + st * WSS + v * 16, wsrc + (size_t)c * WCH + v * 16, 16);
      }
    }
  };
  constexpr int PRO = BDRF ? STAGES : STAGES - 1;
  auto load_w_prologue = [&]() {
#pragma unroll
    for (int st = 0; st < PRO; ++st)
      if (st < nch) load_w(st, st);
  };
  if (WFIRST) load_w_prologue();
  if (XPIPE && tid == 0) {
#pragma unroll
    for (int st = 0; st < STAGES; ++st) {
      if (RLOOP && row > 0) {
        mbar_inval_cta(xbar_s + st * 8);
        mbar_inval_cta(xbar_s + (STAGES + st) * 8);
      }
      mbar_init_cta(xbar_s + st * 8, GT);
      mbar_init_cta(xbar_s + (STAGES + st) * 8, NTILE);
    }
    if (BULK) mbar_fence_init();
  }
  if ((BLKS || BLKE) && tid == 0) {
#pragma unroll
    for (int st = 0; st < STAGES; ++st) {
      if (RLOOP && row > 0) {
        mbar_inval_cta(wbar_s + st * 8);
        if (BLKE) mbar_inval_cta(wbar_s + (STAGES + st) * 8);
      }
      mbar_init(wbar_s + st * 8, 1);
      if (BLKE) mbar_init(wbar_s + (STAGES + st) * 8, NW);
    }
    mbar_fence_init();
  }
  int rxv = -1;
  if (RX) {
    const int p = lane >= BT ? -1 : DIRECT ? dpair(lane) : CG ? __ldcg(sorted + blk * BT + lane) : sorted[blk * BT + lane];
    rxv = p < 0 ? -1 : (GATED ? p / 8 : blk * BT + lane);
  } else {
    for (int r = tid; r < BT; r += NW * 32) {
      const int p = DIRECT ? dpair(r) : SELF ? prs[r] : CG ? __ldcg(sorted + blk * BT + r) : sorted[blk * BT + r];
      rows[r] = p < 0 ? -1 : (GATED ? p / 8 : blk * BT + r);
    }
  }
  if (XONE)
    for (int i = tid; i < ZR / 16; i += NW * 32)
      reinterpret_cast<uint4*>(smem + KSPLIT * STAGES * X_STAGE * 2)[i] = make_uint4(0, 0, 0, 0);
  if (!RX) __syncthreads();
  int nvalid = 0;
  if (RX) {
    nvalid = __popc(__ballot_sync(0xffffffffu, rxv >= 0));
  } else {
#pragma unroll
    for (int r = 0; r < BT; ++r) nvalid += rows[r] >= 0;
  }
  const bool bdb = BDM && nvalid == 1 && solo && static_cast<const void*>(S) != static_cast<const void*>(W);
  if (BDM && bdb) {
    wsrc = reinterpret_cast<const char*>(S) + (wsrc - reinterpret_cast<const char*>(W));
    w5_src = wsrc + w5_o;
    if constexpr (W5) asm("" : "+l"(w5_src));
  }
  constexpr int XPT = (XR * KC / 8 + GT - 1) / GT;
  const char* xsrc[XPT];
  uint32_t xdst[XPT];
  int xsize[XPT];
#pragma unroll
  for (int i = 0; i < XPT; ++i) {
    const int v = gtid + i * GT;
    const int r = v / (KC / 8), col = (v % (KC / 8)) * 8;
    const bool in = v < XR * KC / 8;
    int rxr = 0;
    if (RX) rxr = __shfl_sync(0xffffffffu, rxv, r & (BT - 1));
    const int row = in ? (RX ? rxr : rows[r]) : -1;
    xsrc[i] = reinterpret_cast<const char*>(act + (size_t)(row < 0 ? 0 : row) * K + kbase + col);
    xdst[i] = in ? (r * LDX + col) * 2 : 0;
    xsize[i] = !in ? -1 : row >= 0 ? 16 : NOZF ? -1 : 0;
  }
  if (!NOZF && !NO_X && !BDX) {
#pragma unroll
    for (int i = 0; i < XPT; ++i)
      if (xsize[i] == 0) {
#pragma unroll
        for (int st = 0; st < STAGES; ++st)
          asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" ::"r"(xs_s + st * X_STAGE * 2 + xdst[i]), "r"(0)
                       : "memory");
        xsize[i] = -1;
      }
  }
  constexpr int BD_B = BDR ? 0 : LDX * 2, BD_Z = 544, BD_BYTES = BD_Z + 64;
  if constexpr (BDR) {
    static_assert(BD_BYTES == BDR_REC && BDR_CH * 4 <= 32, "BDR: one record per interleaved B, one zero piece a lane");
    if (lane < BDR_CH * 4)
      asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" ::"r"(xs_s + (lane >> 2) * BDR_REC + BD_Z +
                                                                      (lane & 3) * 16), "r"(0) : "memory");
  } else if constexpr (BD || BDM) {
    static_assert(BD_B + BD_BYTES <= X_STAGE * 2, "the interleaved B fits the zero rows");
    if (BD || bdb) {
#pragma unroll
      for (int st = 0; st < STAGES; ++st) {
        const uint32_t z = xs_s + st * X_STAGE * 2 + BD_B;
        asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" ::"r"(z + lane * 16), "r"(0) : "memory");
        if (lane < BD_BYTES / 16 - 32)
          asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" ::"r"(z + (lane + 32) * 16), "r"(0) : "memory");
      }
    }
  }
  const char* const bdx_src = reinterpret_cast<const char*>(act + (size_t)(rows[0] < 0 ? 0 : rows[0]) * K + kbase) +
                              lane * 8;
  uint32_t bdx_dst = xs_s + lane * 8;
  if constexpr (BDX) asm("" : "+r"(bdx_dst));
  auto load_x = [&](int c, int st) {
    if (NO_X || BDR) return;
    if constexpr (BDX) {
      asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(bdx_dst + st * X_STAGE * 2),
                   "l"(bdx_src + (size_t)c * KC * 2));
      return;
    }
#pragma unroll
    for (int i = 0; i < XPT; ++i)
      if (xsize[i] >= 0) {
        if (XCA)
          asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(xs_s + st * X_STAGE * 2 + xdst[i]),
                       "l"(xsrc[i] + (size_t)c * KC * 2));
        else
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(xs_s + st * X_STAGE * 2 + xdst[i]),
                       "l"(xsrc[i] + (size_t)c * KC * 2));
      }
  };
  auto load_stage = [&](int c, int st) {
    if (!G0_NOX) load_x(c, st);
    if (!BULK && !G0_NOW) load_w(c, st);
  };
  float acc[NT][NJ][4];
#pragma unroll
  for (int i = 0; i < NT; ++i)
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
      for (int r = 0; r < 4; ++r) acc[i][j][r] = 0.f;
  const uint32_t xlane = XONE ? ((lane & 7) || (lane >> 4) ? zr_s - xs_s : 0u) + ((lane >> 3) & 1) * 16
                              : ((((lane >> 4) & 1) * 8 + (lane & 7)) * LDX + ((lane >> 3) & 1) * 8) * 2;
  uint32_t wlane = ws_s + lane * 16, slane = ws_s + NT * 512 + lane * 2 * NT;
  if (OPA) {
    asm("" : "+r"(wlane));
    asm("" : "+r"(slane));
  }
  auto ld_rec = [&](int st, int u, uint4 (&w)[NT], uint2 (&s)[NT]) {
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const uint32_t wa = OPA ? wlane + st * WSS + u * REC + i * 512
                              : ws_s + st * WSS + u * REC + i * 512 + lane * 16;
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(w[i].x), "=r"(w[i].y), "=r"(w[i].z), "=r"(w[i].w) : "r"(wa));
      if (!KPERM) {
        const uint32_t sa = ws_s + st * WSS + u * REC + NT * 512 + i * 64 + g * 8;
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(s[i].x), "=r"(s[i].y) : "r"(sa));
      }
    }
    if (KPERM) {
      const uint32_t sa = OPA ? slane + st * WSS + u * REC
                              : ws_s + st * WSS + u * REC + NT * 512 + lane * 2 * NT;
      if (NT == 2) {
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(s[0].x) : "r"(sa));
      } else {
        uint16_t h;
        asm volatile("ld.shared.u16 %0, [%1];" : "=h"(h) : "r"(sa));
        s[0].x = h;
      }
    }
  };
  const uint32_t xlk = (XONE ? (g ? zr_s - xs_s : 0u) : (uint32_t)(g * LDX * 2)) + t * 32;
  uint32_t sink = 0;
  auto mma_or_keep = [&](float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    if (NO_MMA)
      sink ^= a[0] ^ a[1] ^ a[2] ^ a[3] ^ b0 ^ b1;
    else
      mma(c, a, b0, b1);
  };
  uint32_t bd_w = ws_s + lane * 16, bd_s = ws_s + 2048 + lane * 8, bd_x = xs_s + lane * 8;
  uint32_t bd_p = xs_s + BD_B + 4 * (16 * (lane >> 2) + 4 * (lane & 3) + (lane >= 16));
  uint32_t bd_b = xs_s + BD_B + (g == t ? 64 * t : g == t + 4 ? 64 * g : BD_Z);
  uint32_t bd_c = 0x38000000u;
  if constexpr (BD) {
    asm("" : "+r"(bd_w));
    asm("" : "+r"(bd_s));
    if constexpr (!BDR) {
      asm("" : "+r"(bd_x));
      asm("" : "+r"(bd_p));
    }
    asm("" : "+r"(bd_b));
    asm("" : "+r"(bd_c));
  }
  auto bd_stage = [&](int st, int c) {
    if constexpr (BD || BDM) {
      const uint32_t ws = st * WSS, xs = BDR ? c * BDR_REC : st * X_STAGE * 2;
      uint4 w[2][2];
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(w[i][h].x), "=r"(w[i][h].y), "=r"(w[i][h].z), "=r"(w[i][h].w)
                       : "r"(bd_w + ws + i * 1024 + h * 512));
      uint2 sw;
      asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(sw.x), "=r"(sw.y) : "r"(bd_s + ws));
      if constexpr (!BDR) {
        uint2 v;
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(bd_x + xs));
        asm volatile("st.shared.u32 [%0], %1;" ::"r"(bd_p + xs), "r"(bf16x2_fma0(v.x, BD_PRE)) : "memory");
        asm volatile("st.shared.u32 [%0], %1;" ::"r"(bd_p + xs + 8), "r"(bf16x2_fma0(v.y, BD_PRE)) : "memory");
        __syncwarp();
      }
      uint4 bq[4];
#pragma unroll
      for (int h = 0; h < 4; ++h)
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bq[h].x), "=r"(bq[h].y), "=r"(bq[h].z), "=r"(bq[h].w)
                     : "r"(bd_b + xs + h * 16));
      float d[2][4];
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          uint32_t a[4];
          place6((&w[i][j >> 2].x)[j & 3], a);
          const uint32_t b0 = (&bq[j >> 1].x)[(j & 1) * 2], b1 = (&bq[j >> 1].x)[(j & 1) * 2 + 1];
          if (j == 0)
            mma_z(d[i], a, b0, b1);
          else
            mma(d[i], a, b0, b1);
        }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        float f[4];
        bd_scales(i ? sw.y : sw.x, bd_c, f);
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[i][0][r] = fmaf(d[i][r], f[r], acc[i][0][r]);
      }
    }
  };
  auto compute = [&](int NJV, int st, const uint4 (&w0)[NT], const uint2 (&s0)[NT]) {
    if constexpr (BD) {
      bd_stage(st, 0);
      return;
    }
    const uint32_t xb = xs_s + st * X_STAGE * 2 + xlane;
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      uint4 w[NT];
      uint2 s[NT];
      if (LOOK && u == 0) {
#pragma unroll
        for (int i = 0; i < NT; ++i) w[i] = w0[i], s[i] = s0[i];
      } else {
        ld_rec(st, u, w, s);
      }
      if (KPERM) {
        uint32_t sp[NT];
#pragma unroll
        for (int i = 0; i < NT; ++i) sp[i] = scale_kp<FAST, R9>(s[0].x, i);
        uint4 bq[NJ][2];
#pragma unroll
        for (int j = 0; j < NJV; ++j) {
          if (NJV > 1 && !((EX2 && NJV == 2) || (GD3 && NJV == 3)) && j > 0 && j * 8 >= nvalid) break;
          const uint32_t a = xs_s + st * X_STAGE * 2 + xlk + (j * 8 * LDX + u * 64) * 2;
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(bq[j][0].x), "=r"(bq[j][0].y), "=r"(bq[j][0].z), "=r"(bq[j][0].w) : "r"(a));
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(bq[j][1].x), "=r"(bq[j][1].y), "=r"(bq[j][1].z), "=r"(bq[j][1].w) : "r"(a + 16));
        }
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            uint32_t a[4];
            if (NO_DEQ)
              a[0] = a[1] = a[2] = a[3] = (&w[i].x)[kt];
            else if (R9)
              dequant_r9((&w[i].x)[kt], sp[i], a);
            else
              dequant_sp((&w[i].x)[kt], sp[i], a);
#pragma unroll
            for (int j = 0; j < NJV; ++j)
              if (NJV == 1 || ((EX2 && NJV == 2) || (GD3 && NJV == 3)) || j == 0 || j * 8 < nvalid)
                mma_or_keep(acc[i][j], a, (&bq[j][kt >> 1].x)[(kt & 1) * 2], (&bq[j][kt >> 1].x)[(kt & 1) * 2 + 1]);
          }
        }
        continue;
      }
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        const int k0 = u * 64 + kt * 16;
        uint32_t b[NJ][2];
#pragma unroll
        for (int j = 0; j < NJV; j += 2) {
          if (NJV > 1 && !((EX2 && NJV == 2) || (GD3 && NJV == 3)) && j > 0 && j * 8 >= nvalid) break;
          const uint32_t a = xb + (j * 8 * LDX + k0) * 2;
          if (j + 1 < NJV) {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(b[j][0]), "=r"(b[j][1]), "=r"(b[j + 1 < NJ ? j + 1 : j][0]),
                           "=r"(b[j + 1 < NJ ? j + 1 : j][1])
                         : "r"(a));
          } else {
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                         : "=r"(b[j][0]), "=r"(b[j][1]) : "r"(a));
          }
        }
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          uint32_t a[4];
          if (NO_DEQ)
            a[0] = a[1] = a[2] = a[3] = (&w[i].x)[kt];
          else if (R9)
            dequant_r9((&w[i].x)[kt], scale_r9<FAST>(s[i], kt), a);
          else if (SPAIR)
            dequant_sp((&w[i].x)[kt], scale_pair<FAST>(s[i].x, s[i].y, kt), a);
          else
            dequant((&w[i].x)[kt], scale2<FAST>(s[i].x, kt), scale2<FAST>(s[i].y, kt), a);
#pragma unroll
          for (int j = 0; j < NJV; ++j)
            if (NJV == 1 || ((EX2 && NJV == 2) || (GD3 && NJV == 3)) || j == 0 || j * 8 < nvalid) mma_or_keep(acc[i][j], a, b[j][0], b[j][1]);
        }
      }
    }
  };
  if (!WFIRST && !GATED) load_w_prologue();
  if (EACQ && g2f) {
    if (tid == ACQ_TID) {
      if (g2v >= K / 16)
        fence_acquire_gpu();
      else
        wait_relaxed(na.cnt + blk * G2F_STRIDE, K / 16);
    }
    __syncthreads();
  } else if (!GATED && g2f) {
    if (tid == 0) wait_at_least(na.cnt + blk * G2F_STRIDE, K / 16);
    __syncthreads();
  } else if (!GATED && !TSB) {
    pdl_wait();
  }
  if (!GATED && TSA) pdl_trigger();
  uint2 bdr_x[BDR ? BDR_CH : 1];
  if constexpr (BDR) {
#pragma unroll
    for (int c = 0; c < BDR_CH; ++c)
      if (c < nch)
        asm volatile("ld.global.ca.v2.u32 {%0,%1}, [%2];" : "=r"(bdr_x[c].x), "=r"(bdr_x[c].y)
                     : "l"(bdx_src + (size_t)c * KC * 2));
  }
#pragma unroll
  for (int st = 0; st < PRO; ++st) {
    if (st < nch) {
      if (GATED && BULK) load_w(st, st);
      if (XPIPE) {
        load_x(st, st);
        cp_async_arrive(xbar_s + st * 8);
      }
      if (GATED && !WFIRST && !BULK) load_w(st, st);
      if (!XPIPE) load_x(st, st);
    }
    if (!BLKX) cp_commit();
  }
  auto bdr_pass = [&](int c0, int c1) {
    const bool hi = lane >= 16;
#pragma unroll
    for (int c = c0; c < c1; ++c)
      if (c < nch) {
        const uint32_t p0 = bf16x2_fma0(bdr_x[c].x, BD_PRE), p1 = bf16x2_fma0(bdr_x[c].y, BD_PRE);
        asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(xs_s + c * BDR_REC + lane * 16),
                     "r"(hi ? 0u : p0), "r"(hi ? p0 : 0u), "r"(hi ? 0u : p1), "r"(hi ? p1 : 0u) : "memory");
      }
  };
  if constexpr (BDR) {
    bdr_pass(0, BDR_PRE);
    __syncwarp();
  }
  auto main_loop = [&](auto njv) {
    uint32_t ph = 0;
    uint4 wl[NT];
    uint2 sl[NT];
    int st_r = 0;
    auto roll_next = [&]() -> uint32_t {
      if (++st_r < STAGES) return 0u;
      st_r = 0;
      return 1u;
    };
    for (int c0 = 0; c0 < nch; c0 += ROLL ? 1 : STAGES, ph ^= ROLL ? roll_next() : 1u) {
#pragma unroll
      for (int s0 = 0; s0 < (ROLL ? 1 : STAGES); ++s0) {
        const int st = ROLL ? st_r : s0;
        const int c = c0 + s0;
        if (c < nch) {
          if (BDRF && c == 0) cp_wait<STAGES - 1>();
          else if (!BLKX) cp_wait<LOOK ? STAGES - 3 : STAGES - 2>();
          if (XPIPE) mbar_wait_cta(xbar_s + st * 8, ph);
          else if (NTILE == 1) __syncwarp();
          else slice_sync<KSPLIT, GT>(ks);
          const int nc = NO_REFILL ? nch : c + STAGES - 1;
          const int rs = st == 0 ? STAGES - 1 : st - 1;
          if (BLKS && nc < nch) load_w(nc, rs);
          if (EARLY) {
            if (nc < nch) load_stage(nc, rs);
            cp_commit();
          }
          if ((BLKS || BLKE) && (!NO_REFILL || c < STAGES - 1)) mbar_wait(wbar_s + st * 8, ph);
          uint4 wn[NT];
          uint2 sn[NT];
          if (LOOK) {
            if (c == 0) ld_rec(st, 0, wl, sl);
            if (c + 1 < nch) ld_rec(st == STAGES - 1 ? 0 : st + 1, 0, wn, sn);
          }
          if (!NO_MATH) {
            if constexpr (BDR || decltype(njv)::value == 0)
              bd_stage(st, c);
            else
              compute(decltype(njv)::value, st, wl, sl);
          }
          if (LOOK) {
#pragma unroll
            for (int i = 0; i < NT; ++i) wl[i] = wn[i], sl[i] = sn[i];
          }
          if (XPIPE) {
            __syncwarp();
            if (lane == 0) mbar_arrive(xbar_s + (STAGES + st) * 8);
            if (nc < nch) {
              if (c > 0) mbar_wait_cta(xbar_s + (STAGES + rs) * 8, st == 0 ? ph ^ 1 : ph);
              if (BLKX) load_w(nc, rs);
              if (!G0_NOX) load_x(nc, rs);
              cp_async_arrive(xbar_s + rs * 8);
              if (!BLKX && !G0_NOW) load_w(nc, rs);
            }
            if (!BLKX) cp_commit();
          } else if (!EARLY) {
            if (BLKE) {
              __syncwarp();
              if (lane == 0) mbar_arrive(wbar_s + (STAGES + st) * 8);
              if (tid == 0 && nc < nch) {
                if (c > 0) mbar_wait(wbar_s + (STAGES + rs) * 8, st == 0 ? ph ^ 1 : ph);
                load_w(nc, rs);
              }
            }
            if (!(BDRF && c == 0)) {
              if (nc < nch) load_stage(nc, rs);
              cp_commit();
            }
          }
          if (BDR_PRE < BDR_CH && c == 0) bdr_pass(BDR_PRE, BDR_CH);
        }
      }
    }
  };
  float npw[NPART ? NT : 1][2];
  if constexpr (NPART) {
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) npw[i][h] = __ldg(na.nw + nt * 32 + g + i * 16 + h * 8);
  }
  if (BDM && bdb) {
    asm("" : "+r"(bd_w));
    asm("" : "+r"(bd_s));
    asm("" : "+r"(bd_x));
    asm("" : "+r"(bd_p));
    asm("" : "+r"(bd_b));
    asm("" : "+r"(bd_c));
    main_loop(std::integral_constant<int, 0>{});
  } else if (GDISP && nvalid <= 8)
    main_loop(std::integral_constant<int, 1>{});
  else if (GD2 && nvalid <= 16)
    main_loop(std::integral_constant<int, GD2 ? 2 : NJ>{});
  else if (GD3 && nvalid <= 24)
    main_loop(std::integral_constant<int, GD3 ? 3 : NJ>{});
  else
    main_loop(std::integral_constant<int, NJ>{});
  if (!TRIG0 && (!RLOOP || row == 0)) pdl_trigger();
  if (NO_MMA && sink == 0x9E3779B9u) acc[0][0][0] = 1.f;
  if (KSPLIT > 1) {
    constexpr int R = NT * NJ * 4;
    cp_wait<0>();
    __syncthreads();
    float* red = reinterpret_cast<float*>(smem);
    if (ks > 0) {
      float* dst = red + ((ks - 1) * NTILE + wi) * R * 32;
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
          for (int r = 0; r < 4; ++r) dst[((i * NJ + j) * 4 + r) * 32 + lane] = acc[i][j][r];
    }
    __syncthreads();
    if (ks > 0 && !(FNORM && !GATED)) return more;
#pragma unroll
    for (int kk = 1; kk < (ks == 0 ? KSPLIT : 1); ++kk) {
      const float* src = red + ((kk - 1) * NTILE + wi) * R * 32;
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
          for (int r = 0; r < 4; ++r) acc[i][j][r] += src[((i * NJ + j) * 4 + r) * 32 + lane];
    }
  }
  if constexpr (KHALF) {
    if (kj >= 0) {
      __shared__ int khs;
      const int kt = kj >> 1, kp = kj & 1;
      int* const kc = na.cnt + K2_CNT_OFF + kt;
      float4* const part = reinterpret_cast<float4*>(na.ssp) + (BT == 8 ? 16384 : 0) + (size_t)kt * 2 * NT * NJ * GT + gtid;
      if (tid == 0) khs = ld_acquire(kc);
      slice_sync<1, GT>(0);
      if (khs == 0) {
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
          for (int j = 0; j < NJ; ++j)
            part[(size_t)((kp * NT + i) * NJ + j) * GT] = make_float4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
        slice_sync<1, GT>(0);
        if (tid == 0) khs = atom_add_acq_rel(kc, 1);
        slice_sync<1, GT>(0);
        if (khs == 0) return more;
      }
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
          const float4 o = __ldcg(part + (size_t)(((1 - kp) * NT + i) * NJ + j) * GT);
          acc[i][j][0] += o.x;
          acc[i][j][1] += o.y;
          acc[i][j][2] += o.z;
          acc[i][j][3] += o.w;
        }
      if (tid == 0) *kc = 0;
    }
  }
  if constexpr (BD || BDM) {
    if (BD || bdb) {
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        float r0 = acc[i][0][0] + acc[i][0][1], r1 = acc[i][0][2] + acc[i][0][3];
        r0 += __shfl_xor_sync(0xffffffffu, r0, 1);
        r1 += __shfl_xor_sync(0xffffffffu, r1, 1);
        r0 += __shfl_xor_sync(0xffffffffu, r0, 2);
        r1 += __shfl_xor_sync(0xffffffffu, r1, 2);
        acc[i][0][0] = r0;
        acc[i][0][2] = r1;
      }
    }
  }
  const float gs = gscale[eg] * (BD || (BDM && bdb) ? BD_UNSCALE : R9 ? R9_UNSCALE : 128.f);
  const int n0 = nt * (PAIR ? 32 : 16) + g;
  constexpr bool FN = FNORM && !GATED;
  float nwv[NT][2], sq[NJ][2];
  int sqp[NPART ? NJ : 1][2];
  if (FN) {
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) nwv[i][h] = na.nw[n0 + i * 16 + h * 8];
  }
  if constexpr (NPART) {
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) nwv[i][h] = npw[i][h];
  }
  if (ks == 0) {
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
#pragma unroll
      for (int cc = 0; cc < 2; ++cc) {
        sq[j][cc] = 0.f;
        const int slot = blk * BT + j * 8 + 2 * t + cc;
        const int p = DIRECT ? dpair(slot - blk * BT) : SELF ? prs[slot - blk * BT] : sorted[slot];
        if constexpr (NPART) sqp[j][cc] = p;
        if (p < 0) continue;
        const size_t orow = GATED ? (size_t)slot : (size_t)p;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          if (GATED) {
            const float gt = bf16_round(acc[0][j][h * 2 + cc] * gs);
            const float up = bf16_round(acc[1][j][h * 2 + cc] * gs);
            out[orow * N + n0 + h * 8] = __float2bfloat16_rn(gt / (1.f + __expf(-gt)) * up);
          } else {
#pragma unroll
            for (int i = 0; i < NT; ++i) {
              const __nv_bfloat16 yb = __float2bfloat16_rn(acc[i][j][h * 2 + cc] * gs);
              out[orow * N + n0 + i * 16 + h * 8] = yb;
              if (FN || NPART) {
                const float v = __bfloat162float(yb) * nwv[i][h];
                sq[j][cc] += v * v;
              }
            }
          }
        }
      }
    }
  }
  if constexpr (NPART) {
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
      for (int cc = 0; cc < 2; ++cc) {
        sq[j][cc] += __shfl_xor_sync(0xffffffffu, sq[j][cc], 4);
        sq[j][cc] += __shfl_xor_sync(0xffffffffu, sq[j][cc], 8);
        sq[j][cc] += __shfl_xor_sync(0xffffffffu, sq[j][cc], 16);
      }
    if (g == 0)
#pragma unroll
      for (int j = 0; j < NJ; ++j)
#pragma unroll
        for (int cc = 0; cc < 2; ++cc)
          if (sqp[j][cc] >= 0) na.ssp[(size_t)sqp[j][cc] * (N / 32) + nt] = sq[j][cc];
  }
  if (GATED && g2f) {
    slice_sync<1, GT>(0);
    if (tid == 0) red_release_add(na.cnt + blk * G2F_STRIDE, NTILE);
  }
  if (TSB) pdl_wait();
  if constexpr (TIMELINE) {
    if (tid == 0) {
      unsigned long long t1;
      unsigned smid;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
      asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
      unsigned long long* d = reinterpret_cast<unsigned long long*>(na.ssp) + 4 * (blockIdx.y * gridDim.x + blockIdx.x);
      d[0] = tl_entry;
      d[1] = tl_route;
      d[2] = t1;
      d[3] = ((unsigned long long)smid << 16) | (unsigned)blk;
    }
  }
  if constexpr (SIGNAL) {
    slice_sync<1, GT>(0);
    if (tid < BT) {
      const int p = DIRECT ? dpair(tid) : SELF ? prs[tid] : sorted[blk * BT + tid];
      if (p >= 0) red_release_add(na.cnt + p / 8, 1);
    }
  }
  if constexpr (FN) {
    constexpr int NTH = NW * 32, H = NORM_H_DEV;
    __shared__ float fred[NTILE][BT];
    __shared__ int fin[BT];
    __shared__ float fsc[8];
    if (ks == 0) {
#pragma unroll
      for (int j = 0; j < NJ; ++j)
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          float v = sq[j][cc];
          v += __shfl_xor_sync(0xffffffffu, v, 4);
          v += __shfl_xor_sync(0xffffffffu, v, 8);
          v += __shfl_xor_sync(0xffffffffu, v, 16);
          if (g == 0) fred[wi][j * 8 + 2 * t + cc] = v;
        }
    }
    __threadfence();
    __syncthreads();
    const int nnt = N / ((PAIR ? 32 : 16) * NTILE);
    const int ntb = NFIRST ? blockIdx.x : blockIdx.y;
    if (tid < BT) {
      const int p = DIRECT ? dpair(tid) : sorted[blk * BT + tid];
      int f = -1;
      if (p >= 0) {
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < NTILE; ++w) tot += fred[w][tid];
        na.ssp[(size_t)p * nnt + ntb] = tot;
        const int T = p / 8;
        int nl = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int e = na.ids[T * 8 + k] - local_start;
          nl += e >= 0 && e < LC;
        }
        __threadfence();
        if (atomicAdd(&na.cnt[T], 1) == nl * nnt - 1) f = T;
      }
      fin[tid] = f;
    }
    __syncthreads();
    for (int r = 0; r < BT; ++r) {
      const int T = fin[r];
      if (T < 0) continue;
      __threadfence();
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int e = na.ids[T * 8 + k] - local_start;
        if (!(e >= 0 && e < LC)) continue;
        float v = 0.f;
        for (int i = tid; i < nnt; i += NTH) v += __ldcg(na.ssp + (size_t)(T * 8 + k) * nnt + i);
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
        float* wred = &fred[0][0];
        if (lane == 0) wred[warp] = v;
        __syncthreads();
        if (tid == 0) {
          float tot = 0.f;
          for (int w = 0; w < NW; ++w) tot += wred[w];
          fsc[k] = na.tw[T * 8 + k] * rsqrtf(tot / H + na.eps);
        }
        __syncthreads();
      }
      for (int c = tid * 8; c < H; c += NTH * 8) {
        float o[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = 0.f;
        const float4 wa = *reinterpret_cast<const float4*>(na.nw + c);
        const float4 wb = *reinterpret_cast<const float4*>(na.nw + c + 4);
        const float wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int e = na.ids[T * 8 + k] - local_start;
          if (!(e >= 0 && e < LC)) continue;
          const uint4 raw = __ldcg(reinterpret_cast<const uint4*>(out + (size_t)(T * 8 + k) * H + c));
          const __nv_bfloat16* hv = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
          for (int i = 0; i < 8; ++i) o[i] += fsc[k] * (__bfloat162float(hv[i]) * wv[i]);
        }
        uint4 ov;
        __nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
        for (int i = 0; i < 8; ++i) oh[i] = __float2bfloat16_rn(o[i]);
        *reinterpret_cast<uint4*>(na.out + (size_t)T * H + c) = ov;
      }
      if (tid == 0) na.cnt[T] = 0;
      __syncthreads();
    }
  }
  return more;
}
template <bool GATED, bool FAST, int BT, int NTILE, int KSPLIT, int KU, int STAGES, int VAR>
__device__ __noinline__ void moe_gemm_more_rows(
    const __nv_bfloat16* __restrict__ act, const uint4* __restrict__ W, const uint2* __restrict__ S,
    const float* __restrict__ gscale, __nv_bfloat16* __restrict__ out, const int* __restrict__ sorted,
    const int* __restrict__ bexp, int local_start, int LC, int N, int K, int part, int nparts, int maxb,
    NormArgs na) {
  for (int row = 1;; ++row) {
    __syncthreads();
    if (!moe_gemm_row<GATED, FAST, BT, NTILE, KSPLIT, KU, STAGES, VAR>(act, W, S, gscale, out, sorted, bexp,
                                                                       local_start, LC, N, K, part, nparts, maxb, na,
                                                                       row))
      return;
  }
}
template <bool GATED, bool FAST, int BT, int NTILE, int KSPLIT, int KU, int STAGES, int VAR>
__device__ __forceinline__ void moe_gemm_more_rows_inl(
    const __nv_bfloat16* __restrict__ act, const uint4* __restrict__ W, const uint2* __restrict__ S,
    const float* __restrict__ gscale, __nv_bfloat16* __restrict__ out, const int* __restrict__ sorted,
    const int* __restrict__ bexp, int local_start, int LC, int N, int K, int part, int nparts, int maxb,
    NormArgs na) {
  for (int row = 1;; ++row) {
    __syncthreads();
    if (!moe_gemm_row<GATED, FAST, BT, NTILE, KSPLIT, KU, STAGES, VAR>(act, W, S, gscale, out, sorted, bexp,
                                                                       local_start, LC, N, K, part, nparts, maxb, na,
                                                                       row))
      return;
  }
}
template <bool GATED, bool FAST, int BT, int NTILE, int KSPLIT, int KU, int STAGES, int VAR>
__global__ void __launch_bounds__(NTILE * KSPLIT * 32) moe_gemm_kernel(
    const __nv_bfloat16* __restrict__ act, const uint4* __restrict__ W, const uint2* __restrict__ S,
    const float* __restrict__ gscale, __nv_bfloat16* __restrict__ out, const int* __restrict__ sorted,
    const int* __restrict__ bexp, int local_start, int LC, int N, int K, int part, int nparts, int maxb,
    NormArgs na) {
  if constexpr (!row_loop<GATED, VAR>()) {
    moe_gemm_row<GATED, FAST, BT, NTILE, KSPLIT, KU, STAGES, VAR>(act, W, S, gscale, out, sorted, bexp, local_start,
                                                                  LC, N, K, part, nparts, maxb, na, 0);
  } else if (moe_gemm_row<GATED, FAST, BT, NTILE, KSPLIT, KU, STAGES, VAR>(act, W, S, gscale, out, sorted, bexp,
                                                                           local_start, LC, N, K, part, nparts, maxb,
                                                                           na, 0)) {
    if constexpr (VAR & 1024)
      moe_gemm_more_rows_inl<GATED, FAST, BT, NTILE, KSPLIT, KU, STAGES, VAR>(act, W, S, gscale, out, sorted, bexp,
                                                                              local_start, LC, N, K, part, nparts, maxb, na);
    else
      moe_gemm_more_rows<GATED, FAST, BT, NTILE, KSPLIT, KU, STAGES, VAR>(act, W, S, gscale, out, sorted, bexp,
                                                                          local_start, LC, N, K, part, nparts, maxb, na);
  }
}
template <bool GATED, bool FAST, int BT, int NTILE, int KSPLIT, int KU, int STAGES, int VAR>
__global__ void __launch_bounds__(NTILE * KSPLIT * 32, BT == 16 ? HOT_MINB16 : 2) moe_gemm_hot_kernel(
    const __nv_bfloat16* __restrict__ act, const uint4* __restrict__ W, const uint2* __restrict__ S,
    const float* __restrict__ gscale, __nv_bfloat16* __restrict__ out, const int* __restrict__ sorted,
    const int* __restrict__ bexp, int local_start, int LC, int N, int K, int part, int nparts, int maxb,
    NormArgs na) {
  if constexpr (!row_loop<GATED, VAR>()) {
    moe_gemm_row<GATED, FAST, BT, NTILE, KSPLIT, KU, STAGES, VAR>(act, W, S, gscale, out, sorted, bexp, local_start,
                                                                  LC, N, K, part, nparts, maxb, na, 0);
  } else if (moe_gemm_row<GATED, FAST, BT, NTILE, KSPLIT, KU, STAGES, VAR>(act, W, S, gscale, out, sorted, bexp,
                                                                           local_start, LC, N, K, part, nparts, maxb,
                                                                           na, 0)) {
    moe_gemm_more_rows<GATED, FAST, BT, NTILE, KSPLIT, KU, STAGES, (VAR & ~4096)>(
        act, W, S, gscale, out, sorted, bexp, local_start, LC, N, K, part, nparts, maxb, na);
  }
}
template <bool GATED, bool FAST, int BT, int NTILE, int KSPLIT, int KU, int STAGES, int VAR>
void launch_tiled(const torch::Tensor& act, const torch::Tensor& W, const torch::Tensor& S, const torch::Tensor& gscale,
                  torch::Tensor& out, const torch::Tensor& sorted, const torch::Tensor& bexp, int local_start, int LC,
                  int N, int K, int part, int nparts, const NormArgs& na) {
  constexpr int NT = GATED || (VAR & 2048) ? 2 : 1;
  constexpr int NW = NTILE * KSPLIT;
  constexpr int KC = 64 * KU;
  constexpr int XR = (VAR & 32768) && (VAR & 1024) ? 1 : BT;
  constexpr bool XPIPE = (VAR & 32768) && !(VAR & 1024);
  constexpr int XST = bd_compact_x<GATED, FAST, VAR>() ? BD_XSTAGE : XR * (KC + 8);
  constexpr int WBARS = (VAR & 16) && !XPIPE ? (KSPLIT > 1 ? 2 : 1) * STAGES : 0;
  constexpr bool BDR = bd_resident<GATED, FAST, VAR>();
  if constexpr (BDR) TORCH_CHECK(K <= KSPLIT * KC * BDR_CH, "resident B: at most BDR_CH chunks per K slice");
  int smem_bytes = KSPLIT * (BDR ? BDR_CH * BDR_REC : STAGES * XST * 2) +
                   (XR == 1 && BT > 1 ? STAGES * (KC + 8) * 2 : 0) +
                   NW * STAGES * NT * KU * (32 * 16 + 8 * 8) + (XPIPE ? 2 * STAGES * 8 : 0) + WBARS * 8 + SMEM_ALIGN;
  if constexpr ((VAR & 4096) != 0) {
    constexpr int S32 = GATED ? 4 : HOT_G2S;
    constexpr int hs = BT == 32 ? std::max(HotCfg<8, 64, 2, S32>::SMEM, HotCfg<8, 128, 1, S32>::SMEM)
                                : HotCfg<4, 64, HOT_KU16, HOT_S16>::SMEM;
    smem_bytes = std::max(smem_bytes, hs + SMEM_ALIGN);
    TORCH_CHECK(K % (SASW_DU ? 512 : 256) == 0 && N % (NTILE * 16) == 0,
                "dense tiles: K a multiple of 256 (DU: 512, whole trips of S stages)");
  }
  constexpr bool NFIRST = VAR & 2;
  constexpr int TW = !GATED && (VAR & 2048) ? 32 : 16;
  decltype(&moe_gemm_kernel<GATED, FAST, BT, NTILE, KSPLIT, KU, STAGES, VAR>) kern;
  if constexpr ((VAR & 4096) != 0) kern = moe_gemm_hot_kernel<GATED, FAST, BT, NTILE, KSPLIT, KU, STAGES, VAR>;
  else kern = moe_gemm_kernel<GATED, FAST, BT, NTILE, KSPLIT, KU, STAGES, VAR>;
  TORCH_CHECK(K % (KSPLIT * KC) == 0 && N % (TW * NTILE) == 0, "shape does not fit the tile config");
  if constexpr (!GATED && NFIRST && (BT >= 16 || (BT == 8 && NTILE == 2 && KSPLIT == 2)) && (VAR & 1048576) && (VAR & 2048) && (VAR & 4) && !(VAR & 1024))
    TORCH_CHECK(K % (2 * KSPLIT * KC) == 0 && nparts == 1 && na.tail <= 31 &&
                    (na.tail <= 0 || (na.cnt != nullptr && na.ssp != nullptr)),
                "K halves: K a multiple of two slices' chunks, one partition, counters and partials");
  if constexpr (!GATED && BT == 8 && (VAR & 1048576) && (VAR & 2048) && (VAR & (2 | 1024)) &&
                !(VAR & (524288 | 16777216 | 4194304 | 1073741824)))
    TORCH_CHECK(na.ssp != nullptr && na.nw != nullptr && N % 32 == 0, "NPART: partials and (1 + w)");
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
  if constexpr (GATED && BT < 32 && (VAR & 536870912))
    cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
  const int maxb = bexp.size(0) - 1;
  int nb = (maxb - part + nparts - 1) / nparts;
  if (row_loop<GATED, VAR>() && na.tail > 0) nb = std::min(nb, (na.tail - part + nparts - 1) / nparts);
  if (nb <= 0) return;
  const dim3 grid = NFIRST ? dim3(N / (TW * NTILE), nb) : dim3(nb, N / (TW * NTILE));
  NormArgs nk = na;
  if (VAR & 1024) nk.M = (int)(sorted.numel() / 8);
  launch_k(!(GATED && (VAR & (1024 | 4194304))), kern, grid, dim3(NW * 32), smem_bytes,
           (const __nv_bfloat16*)act.data_ptr(), (const uint4*)W.data_ptr(), (const uint2*)S.data_ptr(),
           gscale.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), sorted.data_ptr<int>(),
           bexp.data_ptr<int>(), local_start, LC, N, K, part, nparts, maxb, nk);
}
template <bool GATED, bool FAST, int BT, int NTILE, int KSPLIT, int KU, int STAGES, int VAR>
void launch(const torch::Tensor& act, const torch::Tensor& W, const torch::Tensor& S, const torch::Tensor& gscale,
            torch::Tensor& out, const torch::Tensor& sorted, const torch::Tensor& bexp, int local_start, int LC,
            int N, int K, int part, int nparts, const NormArgs& na) {
  constexpr bool BDBIT = (VAR & 1) && (VAR & 1024) && !(VAR & (2 | 8388608));
  constexpr bool BDMBIT = (VAR & 1) && BT == 8 && (VAR & 2) && !(VAR & 4194304);
  if constexpr ((BDBIT || BDMBIT) && !(FAST && (GATED || (VAR & 2048)))) {
    TORCH_CHECK(false, "a BD / BDM config (VAR 1) needs fast scales and two n16 tiles per warp");
  } else {
    launch_tiled<GATED, FAST, BT, NTILE, KSPLIT, KU, STAGES, VAR>(act, W, S, gscale, out, sorted, bexp, local_start,
                                                                 LC, N, K, part, nparts, na);
  }
}
constexpr int NORM_H = 4096, NORM_THREADS = 512;
__global__ void __launch_bounds__(NORM_THREADS) norm_sum_kernel(
    const __nv_bfloat16* __restrict__ y, const int* __restrict__ ids, const float* __restrict__ tw,
    const float* __restrict__ nw, __nv_bfloat16* __restrict__ out, int local_start, int LC, float eps,
    int* __restrict__ cnt, int nnt, int nzero) {
  constexpr int NWARP = NORM_THREADS / 32;
  __shared__ float red[8][NWARP];
  if (nnt < 0) {
    pdl_wait();
    return;
  }
  const int t = blockIdx.x, tid = threadIdx.x;
  const int c0 = tid * 8;
  float w[8];
  {
    const float4 a = *reinterpret_cast<const float4*>(nw + c0);
    const float4 b = *reinterpret_cast<const float4*>(nw + c0 + 4);
    w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
  }
  bool loc[8];
  float twk[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int e = ids[t * 8 + k] - local_start;
    loc[k] = e >= 0 && e < LC;
    twk[k] = tw[t * 8 + k];
  }
  if (nnt > 0) {
    if (tid == 0) {
      int nl = 0;
#pragma unroll
      for (int k = 0; k < 8; ++k) nl += loc[k];
      if (nl) {
        while (ld_acquire(cnt + t) < nl * nnt) __nanosleep(32);
        cnt[t] = 0;
      }
    }
    __syncthreads();
  } else {
    pdl_wait();
    if (t == 0)
      for (int b = tid; b < nzero; b += NORM_THREADS) cnt[b * G2F_STRIDE] = 0;
  }
  float v[8][8], ss[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    ss[k] = 0.f;
    if (loc[k]) {
      const uint4 raw = __ldcg(reinterpret_cast<const uint4*>(y + (size_t)(t * 8 + k) * NORM_H + c0));
      const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        v[k][i] = __bfloat162float(h[i]) * w[i];
        ss[k] += v[k][i] * v[k][i];
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (!loc[k]) continue;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], d);
    if ((tid & 31) == 0) red[k][tid >> 5] = ss[k];
  }
  __syncthreads();
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (!loc[k]) continue;
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < NWARP; ++i) tot += red[k][i];
    const float sc = twk[k] * rsqrtf(tot / NORM_H + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] += sc * v[k][i];
  }
  uint4 o;
  __nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
  for (int i = 0; i < 8; ++i) oh[i] = __float2bfloat16_rn(acc[i]);
  *reinterpret_cast<uint4*>(out + (size_t)t * NORM_H + c0) = o;
}
constexpr int NORM_LEAN_MIN = 8;
__global__ void __launch_bounds__(NORM_THREADS, 2) norm_lean_kernel(
    const __nv_bfloat16* __restrict__ y, const int* __restrict__ ids, const float* __restrict__ tw,
    const float* __restrict__ nw, __nv_bfloat16* __restrict__ out, int local_start, int LC, float eps,
    int* __restrict__ cnt, int nnt, int nzero) {
  constexpr int NWARP = NORM_THREADS / 32;
  __shared__ float red[8][NWARP];
  if (nnt < 0) {
    pdl_wait();
    return;
  }
  const int t = blockIdx.x, tid = threadIdx.x;
  const int c0 = tid * 8;
  auto weights = [&](float (&w)[8]) {
    const float4 a = __ldg(reinterpret_cast<const float4*>(nw + c0));
    const float4 b = __ldg(reinterpret_cast<const float4*>(nw + c0 + 4));
    w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
  };
  __shared__ float s_tw[8];
  __shared__ unsigned s_loc;
  if (tid < 32) {
    const int e = tid < 8 ? ids[t * 8 + tid] - local_start : -1;
    const unsigned m = __ballot_sync(0xffffffffu, e >= 0 && e < LC);
    if (tid < 8) s_tw[tid] = tw[t * 8 + tid];
    if (tid == 0) s_loc = m;
  }
  __syncthreads();
  const unsigned locm = s_loc;
  if (nnt > 0) {
    if (tid == 0 && locm) {
      while (ld_acquire(cnt + t) < __popc(locm) * nnt) __nanosleep(32);
      cnt[t] = 0;
    }
    __syncthreads();
  } else {
    pdl_wait();
    if (t == 0)
      for (int b = tid; b < nzero; b += NORM_THREADS) cnt[b * G2F_STRIDE] = 0;
  }
  auto bf = [](const uint4& r, int i) {
    const uint32_t x = i < 2 ? r.x : i < 4 ? r.y : i < 6 ? r.z : r.w;
    return __uint_as_float(i & 1 ? x & 0xFFFF0000u : x << 16);
  };
  uint4 raw[8];
#pragma unroll
  for (int k = 0; k < 8; ++k)
    if (locm >> k & 1) raw[k] = __ldcg(reinterpret_cast<const uint4*>(y + (size_t)(t * 8 + k) * NORM_H + c0));
  float w[8];
  weights(w);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (!(locm >> k & 1)) continue;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float v = bf(raw[k], i) * w[i];
      ss += v * v;
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
    if ((tid & 31) == 0) red[k][tid >> 5] = ss;
  }
  __syncthreads();
  weights(w);
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (!(locm >> k & 1)) continue;
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < NWARP; ++i) tot += red[k][i];
    const float sc = s_tw[k] * rsqrtf(tot / NORM_H + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] += sc * (bf(raw[k], i) * w[i]);
  }
  uint4 o;
  __nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
  for (int i = 0; i < 8; ++i) oh[i] = __float2bfloat16_rn(acc[i]);
  *reinterpret_cast<uint4*>(out + (size_t)t * NORM_H + c0) = o;
}
constexpr int NPART_SL = NORM_H / 32;
constexpr int NPART_NC = 4;
template <int CT> struct NPartY { using V = uint4; };
template <> struct NPartY<4> { using V = uint2; };
template <int CT, int T>
__global__ void __launch_bounds__(T, 1) norm_part_kernel(
    const __nv_bfloat16* __restrict__ y, const float* __restrict__ part, const int* __restrict__ ids,
    const float* __restrict__ tw, const float* __restrict__ nw, __nv_bfloat16* __restrict__ out, int local_start,
    int LC, float eps, int* __restrict__ cnt, int nzero) {
  static_assert((CT == 4 || CT == 8) && T % 32 == 0 && NORM_H % (CT * T) == 0 && NPART_SL == 128,
                "4 or 8 channels per thread, whole warps, a float4 of partials per lane");
  constexpr int NV = CT / 2;
  using YV = typename NPartY<CT>::V;
  const int t = blockIdx.y, tid = threadIdx.x, lane = tid & 31;
  const int c0 = (blockIdx.x * T + tid) * CT;
  float w[CT];
#pragma unroll
  for (int i = 0; i < CT; i += 2) {
    const float2 a = __ldg(reinterpret_cast<const float2*>(nw + c0 + i));
    w[i] = a.x;
    w[i + 1] = a.y;
  }
  const int e = lane < 8 ? ids[t * 8 + lane] - local_start : -1;
  const float twl = lane < 8 ? tw[t * 8 + lane] : 0.f;
  __nv_bfloat16* dst = out + (size_t)t * NORM_H + c0;
  if (nzero < 0) {
    float s = twl + (float)e;
#pragma unroll
    for (int i = 0; i < CT; ++i) s += w[i];
    *dst = __float2bfloat16_rn(s);
    return;
  }
  pdl_wait();
  const unsigned locm = __ballot_sync(0xffffffffu, e >= 0 && e < LC);
  float acc[CT];
#pragma unroll
  for (int i = 0; i < CT; ++i) acc[i] = 0.f;
  if (locm != 0) {
    const int nl = __popc(locm), s0 = __ffs(locm) - 1;
    const __nv_bfloat16* yt = y + (size_t)t * 8 * NORM_H + c0;
    const float* pt = part + (size_t)t * 8 * NPART_SL + 4 * lane;
    auto sum = [&](const YV& r, float sc) {
      const uint32_t* x = reinterpret_cast<const uint32_t*>(&r);
#pragma unroll
      for (int i = 0; i < CT; ++i)
        acc[i] += sc * (__uint_as_float(i & 1 ? x[i / 2] & 0xFFFF0000u : x[i / 2] << 16) * w[i]);
    };
    auto scale = [&](const float4& p, int s) {
      float ss = (p.x + p.y) + (p.z + p.w);
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
      return __shfl_sync(0xffffffffu, twl, s) * rsqrtf(ss / NORM_H + eps);
    };
    unsigned m = locm;
    int sj[NPART_NC];
#pragma unroll
    for (int j = 0; j < NPART_NC; ++j) {
      sj[j] = m ? __ffs(m) - 1 : s0;
      m &= m - 1;
    }
    YV r[NPART_NC];
    float4 p[NPART_NC];
#pragma unroll
    for (int j = 0; j < NPART_NC; ++j) {
      r[j] = __ldcg(reinterpret_cast<const YV*>(yt + sj[j] * NORM_H));
      p[j] = __ldcg(reinterpret_cast<const float4*>(pt + sj[j] * NPART_SL));
    }
    float sc[NPART_NC];
#pragma unroll
    for (int j = 0; j < NPART_NC; ++j) sc[j] = scale(p[j], sj[j]);
#pragma unroll
    for (int j = 0; j < NPART_NC; ++j) sum(r[j], j < nl ? sc[j] : 0.f);
    for (; m; m &= m - 1) {
      const int s = __ffs(m) - 1;
      const YV rs = __ldcg(reinterpret_cast<const YV*>(yt + s * NORM_H));
      sum(rs, scale(__ldcg(reinterpret_cast<const float4*>(pt + s * NPART_SL)), s));
    }
  }
  uint32_t o[NV];
#pragma unroll
  for (int i = 0; i < NV; ++i) {
    const __nv_bfloat162 b = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
    o[i] = *reinterpret_cast<const uint32_t*>(&b);
  }
  if constexpr (CT == 8)
    *reinterpret_cast<uint4*>(dst) = make_uint4(o[0], o[1], o[2], o[3]);
  else
    *reinterpret_cast<uint2*>(dst) = make_uint2(o[0], o[1]);
  if (t == 0)
    for (int b = blockIdx.x * T + tid; b < nzero; b += gridDim.x * T) cnt[b * G2F_STRIDE] = 0;
}
void moe_norm_sum(torch::Tensor y, torch::Tensor ids, torch::Tensor tw, torch::Tensor nw, torch::Tensor out,
                  int64_t local_start, int64_t local_count, double eps, torch::Tensor cnt, int64_t nnt,
                  int64_t nzero) {
  TORCH_CHECK(y.size(1) == NORM_H && ids.size(1) == 8, "norm_sum expects H = 4096, top_k = 8");
  TORCH_CHECK(!(nnt > 0 && nzero > 0) && nzero * G2F_STRIDE <= cnt.numel(), "norm_sum: bad counter arguments");
  const auto kern = out.size(0) > NORM_LEAN_MIN ? norm_lean_kernel : norm_sum_kernel;
  launch_pdl(kern, dim3(out.size(0)), dim3(NORM_THREADS), 0,
             (const __nv_bfloat16*)y.data_ptr(), ids.data_ptr<int>(), tw.data_ptr<float>(), nw.data_ptr<float>(),
             (__nv_bfloat16*)out.data_ptr(), (int)local_start, (int)local_count, (float)eps,
             nnt > 0 || nzero > 0 ? cnt.data_ptr<int>() : nullptr, (int)nnt, (int)nzero);
}
void moe_norm_part(torch::Tensor y, torch::Tensor part, torch::Tensor ids, torch::Tensor tw, torch::Tensor nw,
                   torch::Tensor out, int64_t local_start, int64_t local_count, double eps, torch::Tensor cnt,
                   int64_t nzero, int64_t ct, int64_t threads) {
  TORCH_CHECK(y.size(1) == NORM_H && ids.size(1) == 8 && part.numel() >= y.size(0) * NPART_SL,
              "norm_part expects H = 4096, top_k = 8 and [pairs, H / 32] partials");
  TORCH_CHECK(nzero * G2F_STRIDE <= cnt.numel(), "norm_part: bad counter arguments");
  decltype(&norm_part_kernel<8, 64>) kern = nullptr;
#define NPART_CASE(C, TH) \
  if (ct == C && threads == TH) kern = norm_part_kernel<C, TH>;
  NPART_CASE(8, 128) NPART_CASE(8, 64) NPART_CASE(8, 32) NPART_CASE(4, 128) NPART_CASE(4, 64) NPART_CASE(4, 32)
#undef NPART_CASE
  TORCH_CHECK(kern != nullptr, "norm_part: no kernel for ", ct, " channels x ", threads, " threads");
  launch_pdl(kern, dim3(NORM_H / (ct * threads), out.size(0)), dim3(threads), 0, (const __nv_bfloat16*)y.data_ptr(),
             part.data_ptr<float>(), ids.data_ptr<int>(), tw.data_ptr<float>(), nw.data_ptr<float>(),
             (__nv_bfloat16*)out.data_ptr(), (int)local_start, (int)local_count, (float)eps,
             nzero > 0 ? cnt.data_ptr<int>() : nullptr, (int)nzero);
}
template <bool GATED, bool FAST, int BT, int NTILE, int KSPLIT, int KU, int STAGES>
__global__ void __launch_bounds__(NTILE * KSPLIT * 32) moe_gemm_pers_kernel(
    const __nv_bfloat16* __restrict__ act, const uint4* __restrict__ W, const uint2* __restrict__ S,
    const float* __restrict__ gscale, __nv_bfloat16* __restrict__ out, const int* __restrict__ sorted,
    const int* __restrict__ bexp, int maxb, int local_start, int N, int K) {
  constexpr int NT = GATED ? 2 : 1;
  constexpr int NJ = BT / 8;
  constexpr int KC = 64 * KU;
  constexpr int LDX = KC + 8;
  constexpr int NW = NTILE * KSPLIT;
  constexpr int GT = NTILE * 32;
  constexpr int X_STAGE = BT * LDX;
  constexpr int W_STAGE = NT * KU * 32;
  constexpr int S_STAGE = NT * KU * 8;
  constexpr int R = NT * NJ * 4;
  static_assert(NT * KU * 4 <= 32, "one lane per 16 bytes of scales");
  extern __shared__ __align__(16) unsigned char smem[];
  if (GATED) pdl_wait();
  const int nb = bexp[maxb];
  const int ntn = N / (16 * NTILE);
  const int ntiles = nb * ntn;
  const int G = gridDim.x;
  const int my = blockIdx.x < ntiles ? (ntiles - blockIdx.x + G - 1) / G : 0;
  if (my == 0) return;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t4 = lane & 3;
  const int ks = warp / NTILE, wi = warp % NTILE;
  const int gtid = tid - ks * GT;
  const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const uint32_t xs_s = smem_base + ks * STAGES * X_STAGE * 2;
  const uint32_t ws_s = smem_base + KSPLIT * STAGES * X_STAGE * 2 + warp * STAGES * W_STAGE * 16;
  const uint32_t ss_s = smem_base + KSPLIT * STAGES * X_STAGE * 2 + NW * STAGES * W_STAGE * 16 +
                        warp * STAGES * S_STAGE * 8;
  float* red = reinterpret_cast<float*>(smem + KSPLIT * STAGES * X_STAGE * 2 + NW * STAGES * W_STAGE * 16 +
                                        NW * STAGES * S_STAGE * 8);
  const int kc64 = K / 64;
  const int krange = K / KSPLIT;
  const int nch = krange / KC;
  const int kbase = ks * krange;
  constexpr int XPT = (BT * KC / 8 + GT - 1) / GT;
  uint32_t xdst[XPT];
  int xr[XPT];
#pragma unroll
  for (int i = 0; i < XPT; ++i) {
    const int v = gtid + i * GT;
    const bool in = v < BT * KC / 8;
    xr[i] = in ? v / (KC / 8) : -1;
    xdst[i] = in ? (xr[i] * LDX + (v % (KC / 8)) * 8) * 2 : 0;
  }
  const int scol = (gtid % (KC / 8)) * 8;
  int su = -1, spart = 0, si = 0;
  uint32_t sdst = 0;
  if (lane < NT * KU * 4) {
    si = lane / (KU * 4);
    su = (lane / 4) % KU;
    spart = lane % 4;
    sdst = ((si * KU + su) * 8) * 8 + spart * 16;
  }
  const char* xsrc[XPT];
  int xsize[XPT];
  const char* wsrc[NT];
  const char* ssrc = nullptr;
  int nx_e = 0, nx_p[XPT];
  const char* pf_w = nullptr;
  const char* pf_s = nullptr;
  auto prefetch_w = [&](int c0, int c1) {
    c1 = c1 < nch ? c1 : nch;
    if (pf_w == nullptr || c0 >= c1) return;
    prefetch_l2(pf_w + (size_t)c0 * KU * 512, (c1 - c0) * KU * 512);
    prefetch_l2(pf_s + (size_t)c0 * KU * 64, (c1 - c0) * KU * 64);
  };
  auto fetch_meta = [&](int j) {
    if (j >= my) return;
    const int tt = blockIdx.x + j * G;
    const int blk = tt / ntn;
    nx_e = bexp[blk];
#pragma unroll
    for (int i = 0; i < XPT; ++i) nx_p[i] = xr[i] >= 0 ? sorted[blk * BT + xr[i]] : -1;
  };
  auto set_plan = [&](int j) {
    const int tt = blockIdx.x + j * G;
    const int blk = tt / ntn;
    const int nt = (tt % ntn) * NTILE + wi;
    const int eg = nx_e + local_start;
#pragma unroll
    for (int i = 0; i < XPT; ++i) {
      const int p = nx_p[i];
      const int row = p < 0 ? 0 : (GATED ? p / 8 : blk * BT + xr[i]);
      xsrc[i] = reinterpret_cast<const char*>(act + (size_t)row * K + kbase + scol);
      xsize[i] = xr[i] < 0 ? -1 : (p >= 0 ? 16 : 0);
    }
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const size_t tile = (size_t)eg * (N / 16 * NT) + nt + i * (N / 16);
      wsrc[i] = reinterpret_cast<const char*>(W + tile * kc64 * 32 + (kbase / 64) * 32 + lane);
      if (su >= 0 && si == i)
        ssrc = reinterpret_cast<const char*>(S + tile * kc64 * 8 + (kbase / 64 + su) * 8) + spart * 16;
      if (lane == i) {
        pf_w = reinterpret_cast<const char*>(W + tile * kc64 * 32 + (kbase / 64) * 32);
        pf_s = reinterpret_cast<const char*>(S + tile * kc64 * 8 + (kbase / 64) * 8);
      }
    }
    prefetch_w(0, PF_D);
  };
  auto cp16 = [](uint32_t dst, const void* src, int n) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(n));
  };
  auto load_x = [&](int c, int st) {
#pragma unroll
    for (int i = 0; i < XPT; ++i)
      if (xsize[i] >= 0) cp16(xs_s + st * X_STAGE * 2 + xdst[i], xsrc[i] + (size_t)c * KC * 2, xsize[i]);
  };
  auto load_w = [&](int c, int st) {
    if (c % PF_G == 0) prefetch_w(c + PF_D, c + PF_D + PF_G);
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int u = 0; u < KU; ++u)
        cp16(ws_s + st * W_STAGE * 16 + ((i * KU + u) * 32 + lane) * 16,
             wsrc[i] + ((size_t)c * KU + u) * 32 * 16, 16);
    if (ssrc != nullptr) cp16(ss_s + st * S_STAGE * 8 + sdst, ssrc + (size_t)c * KU * 64, 16);
  };
  float acc[NT][NJ][4];
#pragma unroll
  for (int i = 0; i < NT; ++i)
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
      for (int r = 0; r < 4; ++r) acc[i][j][r] = 0.f;
  const uint32_t xlane = ((((lane >> 4) & 1) * 8 + (lane & 7)) * LDX + ((lane >> 3) & 1) * 8) * 2;
  auto compute = [&](int st) {
    const uint32_t xb = xs_s + st * X_STAGE * 2 + xlane;
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      uint4 w[NT];
      uint2 s[NT];
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const uint32_t wa = ws_s + st * W_STAGE * 16 + ((i * KU + u) * 32 + lane) * 16;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(w[i].x), "=r"(w[i].y), "=r"(w[i].z), "=r"(w[i].w) : "r"(wa));
        const uint32_t sa = ss_s + st * S_STAGE * 8 + ((i * KU + u) * 8 + g) * 8;
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(s[i].x), "=r"(s[i].y) : "r"(sa));
      }
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        const int k0 = u * 64 + kt * 16;
        uint32_t b[NJ][2];
#pragma unroll
        for (int j = 0; j < NJ; j += 2) {
          const uint32_t a = xb + (j * 8 * LDX + k0) * 2;
          if (j + 1 < NJ) {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(b[j][0]), "=r"(b[j][1]), "=r"(b[j + 1 < NJ ? j + 1 : j][0]),
                           "=r"(b[j + 1 < NJ ? j + 1 : j][1])
                         : "r"(a));
          } else {
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                         : "=r"(b[j][0]), "=r"(b[j][1]) : "r"(a));
          }
        }
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          uint32_t a[4];
          dequant((&w[i].x)[kt], scale2<FAST>(s[i].x, kt), scale2<FAST>(s[i].y, kt), a);
#pragma unroll
          for (int j = 0; j < NJ; ++j) mma(acc[i][j], a, b[j][0], b[j][1]);
        }
      }
    }
  };
  fetch_meta(0);
  set_plan(0);
  fetch_meta(1);
  int lj = 0;
#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) load_w(st, st);
  if (!GATED) pdl_wait();
#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    load_x(st, st);
    cp_commit();
  }
  for (int j = 0; j < my; ++j) {
    for (int c0 = 0; c0 < nch; c0 += STAGES) {
#pragma unroll
      for (int st = 0; st < STAGES; ++st) {
        cp_wait<STAGES - 2>();
        group_sync(1 + ks, GT);
        int nc = c0 + st + STAGES - 1, nj = j;
        if (nc >= nch) { nc -= nch; ++nj; }
        if (nj < my) {
          if (nj != lj) {
            set_plan(nj);
            fetch_meta(nj + 1);
            lj = nj;
          }
          load_x(nc, (st + STAGES - 1) % STAGES);
          load_w(nc, (st + STAGES - 1) % STAGES);
        }
        cp_commit();
        compute(st);
      }
    }
    if (j == my - 1) pdl_trigger();
    const int tt = blockIdx.x + j * G;
    const int blk = tt / ntn;
    const int nt = (tt % ntn) * NTILE + wi;
    bool write = true;
    if (KSPLIT > 1) {
      float* buf = red + (j & 1) * (KSPLIT - 1) * NTILE * R * 32;
      if (ks > 0) {
        float* dst = buf + ((ks - 1) * NTILE + wi) * R * 32;
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
          for (int jj = 0; jj < NJ; ++jj)
#pragma unroll
            for (int r = 0; r < 4; ++r) dst[((i * NJ + jj) * 4 + r) * 32 + lane] = acc[i][jj][r];
      }
      __syncthreads();
      if (ks > 0) {
        write = false;
      } else {
#pragma unroll
        for (int kk = 1; kk < KSPLIT; ++kk) {
          const float* src = buf + ((kk - 1) * NTILE + wi) * R * 32;
#pragma unroll
          for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int jj = 0; jj < NJ; ++jj)
#pragma unroll
              for (int r = 0; r < 4; ++r) acc[i][jj][r] += src[((i * NJ + jj) * 4 + r) * 32 + lane];
        }
      }
    }
    if (write) {
      const int eg = bexp[blk] + local_start;
      const float gs = gscale[eg] * 128.f;
      const int n0 = nt * 16 + g;
#pragma unroll
      for (int jj = 0; jj < NJ; ++jj) {
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          const int slot = blk * BT + jj * 8 + 2 * t4 + cc;
          const int p = sorted[slot];
          if (p < 0) continue;
          const size_t orow = GATED ? (size_t)slot : (size_t)p;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            float v;
            if (GATED) {
              const float gt = bf16_round(acc[0][jj][h * 2 + cc] * gs);
              const float up = bf16_round(acc[1][jj][h * 2 + cc] * gs);
              v = gt / (1.f + __expf(-gt)) * up;
            } else {
              v = acc[0][jj][h * 2 + cc] * gs;
            }
            out[orow * N + n0 + h * 8] = __float2bfloat16_rn(v);
          }
        }
      }
    }
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int jj = 0; jj < NJ; ++jj)
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[i][jj][r] = 0.f;
  }
}
template <bool GATED, bool FAST, int BT, int NTILE, int KSPLIT, int KU, int STAGES>
void launch_pers(const torch::Tensor& act, const torch::Tensor& W, const torch::Tensor& S,
                 const torch::Tensor& gscale, torch::Tensor& out, const torch::Tensor& sorted,
                 const torch::Tensor& bexp, int local_start, int N, int K) {
  constexpr int NT = GATED ? 2 : 1;
  constexpr int NW = NTILE * KSPLIT;
  constexpr int KC = 64 * KU;
  constexpr int NJ = BT / 8;
  const int smem_bytes = KSPLIT * STAGES * BT * (KC + 8) * 2 + NW * STAGES * NT * KU * (32 * 16 + 8 * 8) +
                         (KSPLIT > 1 ? 2 * (KSPLIT - 1) * NTILE * NT * NJ * 4 * 32 * 4 : 0);
  auto kern = moe_gemm_pers_kernel<GATED, FAST, BT, NTILE, KSPLIT, KU, STAGES>;
  const int nch = K / (KSPLIT * KC);
  TORCH_CHECK(K % (KSPLIT * KC) == 0 && N % (16 * NTILE) == 0 && nch % STAGES == 0 && nch >= STAGES,
              "shape does not fit the persistent tile config");
  static int grid = 0;
  if (grid == 0) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    int occ = 0, dev = 0, sms = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, NW * 32, smem_bytes);
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    grid = (occ > 0 ? occ : 1) * sms;
  }
  const int maxb = bexp.size(0) - 1;
  const int g = std::min(grid, maxb * (N / (16 * NTILE)));
  launch_pdl(kern, dim3(g), dim3(NW * 32), smem_bytes, (const __nv_bfloat16*)act.data_ptr(),
             (const uint4*)W.data_ptr(), (const uint2*)S.data_ptr(), gscale.data_ptr<float>(),
             (__nv_bfloat16*)out.data_ptr(), sorted.data_ptr<int>(), bexp.data_ptr<int>(), maxb, local_start,
             N, K);
}
constexpr int SK_PMAX = 512;
constexpr int SK_LC = 32;
constexpr int SK_MAXB = SK_PMAX / 8 + SK_LC;
constexpr int SK_MINPER = 8;
template <int NWARP>
__device__ __forceinline__ int sk_route(const int* __restrict__ ids, int P, int ls, int LC, short* srt,
                                        signed char* bx, int* cc, int* boff_s, int* used_s) {
  constexpr int MAXCK = (SK_PMAX / 32 + NWARP - 1) / NWARP;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int nck = (P + 31) / 32;
  int pe[MAXCK], pr[MAXCK];
#pragma unroll
  for (int i = 0; i < MAXCK; ++i) {
    const int p = (warp + i * NWARP) * 32 + lane;
    pe[i] = p < P ? ids[p] - ls : -1;
  }
  for (int i = tid; i < SK_PMAX; i += NWARP * 32) cc[i] = 0;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < MAXCK; ++i) {
    const int c = warp + i * NWARP;
    const int e = pe[i] >= 0 && pe[i] < LC ? pe[i] : -1;
    pe[i] = e;
    if (c < nck) {
      const unsigned m = __match_any_sync(0xffffffffu, e);
      pr[i] = __popc(m & ((1u << lane) - 1));
      if (e >= 0 && pr[i] == 0) cc[c * 32 + e] = __popc(m);
    }
  }
  __syncthreads();
  if (warp == 0) {
    int run = 0;
    if (lane < LC)
      for (int c = 0; c < nck; ++c) {
        const int v = cc[c * 32 + lane];
        cc[c * 32 + lane] = run;
        run += v;
      }
    const int nb = (run + 7) >> 3;
    int s = nb;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, s, d);
      if (lane >= d) s += a;
    }
    const int boff = s - nb;
    boff_s[lane] = boff;
    if (lane == 31) *used_s = s;
    for (int b = 0; b < nb; ++b) bx[boff + b] = lane;
    for (int r = run; r < nb * 8; ++r) srt[boff * 8 + r] = -1;
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < MAXCK; ++i) {
    const int c = warp + i * NWARP;
    if (c < nck && pe[i] >= 0) srt[boff_s[pe[i]] * 8 + cc[c * 32 + pe[i]] + pr[i]] = c * 32 + lane;
  }
  __syncthreads();
  return *used_s;
}
template <bool GATED, bool FAST, int WPC, int KU, int STAGES, int VAR>
__global__ void __launch_bounds__(WPC * 32) moe_sk_kernel(
    const __nv_bfloat16* __restrict__ act, const char* __restrict__ W, const float* __restrict__ gscale,
    __nv_bfloat16* __restrict__ out, float* __restrict__ part, int* __restrict__ cnt, const int* __restrict__ ids,
    int P, int local_start, int LC, int N, int K) {
  constexpr int NT = GATED ? 2 : 1;
  constexpr int BT = 8;
  constexpr int KC = 64 * KU;
  constexpr int LDX = KC + 8;
  constexpr int X_STAGE = BT * LDX * 2;
  constexpr int REC = NT * 576;
  constexpr int W_STAGE = KU * REC;
  constexpr int STAGE = X_STAGE + W_STAGE;
  constexpr int XPL = BT * KC / 8 / 32;
  constexpr int NCP = W_STAGE / 16;
  static_assert(XPL >= 1 && X_STAGE % 16 == 0, "tile shape");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
  constexpr bool BULK = false;
#else
  constexpr bool BULK = VAR & 16;
#endif
  constexpr bool SPAIR = VAR & 512;
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ short srt[SK_MAXB * 8];
  __shared__ signed char bx[SK_MAXB];
  __shared__ int boff_s[32], used_s;
  __shared__ __align__(8) uint64_t wbar[BULK ? WPC * STAGES : 1];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int used = sk_route<WPC>(ids, P, local_start, LC, srt, bx, reinterpret_cast<int*>(smem), boff_s, &used_s);
  const int ntl = N / 16, kc64 = K / 64, cpt = kc64 / KU, cpb = ntl * cpt;
  const int Q = used * cpb;
  const int gw = blockIdx.x * WPC + warp;
  int per = (Q + gridDim.x * WPC - 1) / (gridDim.x * WPC);
  per = per < SK_MINPER ? SK_MINPER : per;
  const int q0 = gw * per;
  const int n = (Q - q0 < per ? Q - q0 : per);
  pdl_trigger();
  if (n <= 0) return;
  const uint32_t ring = static_cast<uint32_t>(__cvta_generic_to_shared(smem)) + warp * STAGES * STAGE;
  const uint32_t wbar_s = static_cast<uint32_t>(__cvta_generic_to_shared(wbar)) + warp * STAGES * 8;
  if (BULK && lane == 0) {
#pragma unroll
    for (int st = 0; st < STAGES; ++st) mbar_init(wbar_s + st * 8, 1);
    mbar_fence_init();
  }
  __syncwarp();
  auto cp16 = [](uint32_t dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes));
  };
  auto load_w = [&](int q, int st) {
    const int blk = q / cpb, rem = q - blk * cpb, tile = rem / cpt, kq = rem - tile * cpt;
    const char* src = W + (((size_t)(bx[blk] + local_start) * ntl + tile) * kc64 + kq * KU) * REC;
    const uint32_t dst = ring + st * STAGE + X_STAGE;
    if (BULK) {
      if (lane == 0) bulk_load(dst, src, W_STAGE, wbar_s + st * 8);
    } else {
#pragma unroll
      for (int r = 0; r < (NCP + 31) / 32; ++r) {
        const int v = lane + r * 32;
        if (NCP % 32 == 0 || v < NCP) cp16(dst + v * 16, src + v * 16, 16);
      }
    }
  };
  auto load_x = [&](int q, int st) {
    const int blk = q / cpb, rem = q - blk * cpb, kq = rem % cpt;
    const uint32_t dst = ring + st * STAGE;
#pragma unroll
    for (int i = 0; i < XPL; ++i) {
      const int v = lane + i * 32;
      const int r = v / (KC / 8), col = (v % (KC / 8)) * 8;
      const int p = srt[blk * BT + r];
      if (p >= 0) {
        const size_t row = GATED ? (size_t)(p >> 3) : (size_t)(blk * BT + r);
        cp16(dst + (r * LDX + col) * 2, act + row * K + kq * KC + col, 16);
      }
    }
  };
  float acc[NT][4];
#pragma unroll
  for (int i = 0; i < NT; ++i)
#pragma unroll
    for (int r = 0; r < 4; ++r) acc[i][r] = 0.f;
  const uint32_t xlane = ((lane & 7) * LDX + ((lane >> 3) & 1) * 8) * 2;
  auto compute = [&](int st) {
    const uint32_t xb = ring + st * STAGE + xlane;
    const uint32_t wb = ring + st * STAGE + X_STAGE;
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      uint4 w[NT];
      uint2 s[NT];
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(w[i].x), "=r"(w[i].y), "=r"(w[i].z), "=r"(w[i].w) : "r"(wb + u * REC + i * 512 + lane * 16));
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];"
                     : "=r"(s[i].x), "=r"(s[i].y) : "r"(wb + u * REC + NT * 512 + i * 64 + g * 8));
      }
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        uint32_t b0, b1;
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(b0), "=r"(b1) : "r"(xb + (u * 64 + kt * 16) * 2));
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          uint32_t a[4];
          if (SPAIR)
            dequant_sp((&w[i].x)[kt], scale_pair<FAST>(s[i].x, s[i].y, kt), a);
          else
            dequant((&w[i].x)[kt], scale2<FAST>(s[i].x, kt), scale2<FAST>(s[i].y, kt), a);
          mma(acc[i], a, b0, b1);
        }
      }
    }
  };
  auto epilogue = [&](int blk, int tile, const float (&v)[NT][4]) {
    const int eg = bx[blk] + local_start;
    const float gs = gscale[eg] * 128.f;
    const int n0 = tile * 16 + g;
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
      const int slot = blk * BT + 2 * t + cc;
      const int p = srt[slot];
      if (p < 0) continue;
      const size_t orow = GATED ? (size_t)slot : (size_t)p;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float o;
        if (GATED) {
          const float gt = bf16_round(v[0][h * 2 + cc] * gs);
          const float up = bf16_round(v[1][h * 2 + cc] * gs);
          o = gt / (1.f + __expf(-gt)) * up;
        } else {
          o = v[0][h * 2 + cc] * gs;
        }
        out[orow * N + n0 + h * 8] = __float2bfloat16_rn(o);
      }
    }
  };
  auto finish_tile = [&](int q) {
    const int blk = q / cpb, rem = q - blk * cpb, tile = rem / cpt, kq = rem - tile * cpt;
    const int qf = q - kq, ql = qf + cpt - 1;
    if (qf >= q0 && ql < q0 + n) {
      epilogue(blk, tile, acc);
    } else {
      const int wf = qf / per, wl = ql / per;
      const int slot = qf <= q0 ? 0 : 1;
      float* my = part + (size_t)(gw * 2 + slot) * 256;
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int r = 0; r < 4; ++r) __stcg(my + (i * 4 + r) * 32 + lane, acc[i][r]);
      __threadfence();
      __syncwarp();
      int old = 0;
      int* c = cnt + blk * ntl + tile;
      if (lane == 0) old = atomicAdd(c, 1);
      old = __shfl_sync(0xffffffffu, old, 0);
      if (old == wl - wf) {
        __threadfence();
        if (lane == 0) *c = 0;
        float v[NT][4];
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
          for (int r = 0; r < 4; ++r) v[i][r] = 0.f;
        for (int w = wf; w <= wl; ++w) {
          const float* src = part + (size_t)(w * 2 + (qf <= w * per ? 0 : 1)) * 256;
#pragma unroll
          for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int r = 0; r < 4; ++r) v[i][r] += __ldcg(src + (i * 4 + r) * 32 + lane);
        }
        epilogue(blk, tile, v);
      }
    }
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int r = 0; r < 4; ++r) acc[i][r] = 0.f;
  };
  if (!GATED) {
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st)
      if (st < n) load_w(q0 + st, st);
    pdl_wait();
  }
#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    if (st < n) {
      if (GATED) load_w(q0 + st, st);
      load_x(q0 + st, st);
    }
    cp_commit();
  }
  uint32_t ph = 0;
  for (int i0 = 0; i0 < n; i0 += STAGES, ph ^= 1) {
#pragma unroll
    for (int st = 0; st < STAGES; ++st) {
      const int i = i0 + st;
      if (i < n) {
        cp_wait<STAGES - 2>();
        __syncwarp();
        const int ni = i + STAGES - 1, rs = (st + STAGES - 1) % STAGES;
        if (ni < n) {
          load_w(q0 + ni, rs);
          load_x(q0 + ni, rs);
        }
        cp_commit();
        if (BULK) mbar_wait(wbar_s + st * 8, ph);
        compute(st);
        const int q = q0 + i;
        if (i == n - 1 || (q % cpt) == cpt - 1) finish_tile(q);
      }
    }
  }
}
template <bool GATED, bool FAST, int WPC, int KU, int STAGES, int VAR>
void launch_sk(const torch::Tensor& act, const torch::Tensor& W, const torch::Tensor& gscale, torch::Tensor& out,
               torch::Tensor& part, torch::Tensor& cnt, const torch::Tensor& ids, int local_start, int LC, int N, int K) {
  constexpr int NT = GATED ? 2 : 1;
  constexpr int KC = 64 * KU;
  const int smem_bytes = WPC * STAGES * (8 * (KC + 8) * 2 + KU * NT * 576);
  auto kern = moe_sk_kernel<GATED, FAST, WPC, KU, STAGES, VAR>;
  const int P = ids.numel();
  TORCH_CHECK(P <= SK_PMAX && LC <= SK_LC && smem_bytes >= SK_PMAX * 4, "stream-K: too many pairs or experts");
  TORCH_CHECK((K / 64) % KU == 0 && N % 16 == 0, "shape does not fit the stream-K config");
  static int grid = 0;
  if (grid == 0) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    int dev, sms, per_sm;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, WPC * 32, smem_bytes);
    grid = sms * (per_sm > 0 ? per_sm : 1);
  }
  TORCH_CHECK(part.numel() >= (int64_t)grid * WPC * 2 * 256 && cnt.numel() >= (int64_t)SK_MAXB * (N / 16),
              "stream-K scratch too small");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(WPC * 32);
  cfg.dynamicSmemBytes = smem_bytes;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = (!GATED && pdl_supported()) ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)act.data_ptr(), (const char*)W.data_ptr(),
                                    gscale.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), part.data_ptr<float>(),
                                    cnt.data_ptr<int>(), ids.data_ptr<int>(), P, local_start, LC, N, K));
}
std::vector<int64_t> moe_sk_scratch() {
  int dev, sms;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  return {(int64_t)sms * 32 * 2 * 256, (int64_t)SK_MAXB * 256};
}
#define SK_ARGS act, W, gscale, out, part, cnt, ids, (int)local_start, (int)local_count, (int)N, (int)K
void moe_gemm_sk(torch::Tensor act, torch::Tensor W, torch::Tensor gscale, torch::Tensor out, torch::Tensor part,
                 torch::Tensor cnt, torch::Tensor ids, int64_t local_start, int64_t local_count, int64_t N, int64_t K,
                 bool gated, bool fast, int64_t wpc, int64_t ku, int64_t stages, int64_t var) {
#ifdef OKC_ONLY_FAST
#define SK_CASE(WPC, KU, STAGES, VAR)                                           \
  if (wpc == WPC && ku == KU && stages == STAGES && var == VAR) {              \
    TORCH_CHECK(fast, "built without the general scale path");                 \
    if (gated) return launch_sk<true, true, WPC, KU, STAGES, VAR>(SK_ARGS);   \
    return launch_sk<false, true, WPC, KU, STAGES, VAR>(SK_ARGS);             \
  }
#else
#define SK_CASE(WPC, KU, STAGES, VAR)                                                    \
  if (wpc == WPC && ku == KU && stages == STAGES && var == VAR) {                       \
    if (gated && fast) return launch_sk<true, true, WPC, KU, STAGES, VAR>(SK_ARGS);    \
    if (gated) return launch_sk<true, false, WPC, KU, STAGES, VAR>(SK_ARGS);           \
    if (fast) return launch_sk<false, true, WPC, KU, STAGES, VAR>(SK_ARGS);            \
    return launch_sk<false, false, WPC, KU, STAGES, VAR>(SK_ARGS);                     \
  }
#endif
  SK_CONFIGS
  TORCH_CHECK(false, "no stream-K kernel for this config");
}
template <bool HOT>
__global__ void align_kernel(const int* __restrict__ ids, int P, int local_start, int LC, int BT, int maxb,
                             int* __restrict__ sorted, int* __restrict__ bexp, int lpt, int hot_t) {
  __shared__ int cnt[64], nblk[64], boff[64], fill[64], order[64];
  const int tid = threadIdx.x;
  pdl_trigger();
  constexpr int ALIGN_PPT = 4;
  int ev[ALIGN_PPT];
#pragma unroll
  for (int i = 0; i < ALIGN_PPT; ++i) {
    const int p = tid + i * blockDim.x;
    const int e = p < P ? ids[p] - local_start : -1;
    ev[i] = e >= 0 && e < LC ? e : -1;
  }
  if (tid < 64) { cnt[tid] = 0; fill[tid] = 0; }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < ALIGN_PPT; ++i)
    if (ev[i] >= 0) atomicAdd(&cnt[ev[i]], 1);
  for (int p = tid + ALIGN_PPT * blockDim.x; p < P; p += blockDim.x) {
    const int e = ids[p] - local_start;
    if (e >= 0 && e < LC) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (tid < 64) {
    int r = tid;
    if (lpt && tid < LC) {
      r = 0;
      for (int e = 0; e < LC; ++e) r += cnt[e] > cnt[tid] || (cnt[e] == cnt[tid] && e < tid);
    }
    order[r] = tid;
  }
  __syncthreads();
  if (tid < 32) {
    const int e0 = order[tid], e1 = order[tid + 32];
    int nb0 = e0 < LC ? (cnt[e0] + BT - 1) / BT : 0;
    int nb1 = e1 < LC ? (cnt[e1] + BT - 1) / BT : 0;
    int s0 = nb0, s1 = nb1;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, s0, d), b = __shfl_up_sync(0xffffffffu, s1, d);
      if (tid >= d) { s0 += a; s1 += b; }
    }
    const int tot0 = __shfl_sync(0xffffffffu, s0, 31), tot1 = __shfl_sync(0xffffffffu, s1, 31);
    nblk[e0] = nb0; boff[e0] = s0 - nb0;
    nblk[e1] = nb1; boff[e1] = tot0 + s1 - nb1;
    if (tid == 0) bexp[maxb] = tot0 + tot1;
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < ALIGN_PPT; ++i)
    if (ev[i] >= 0) sorted[boff[ev[i]] * BT + atomicAdd(&fill[ev[i]], 1)] = tid + i * blockDim.x;
  for (int p = tid + ALIGN_PPT * blockDim.x; p < P; p += blockDim.x) {
    const int e = ids[p] - local_start;
    if (e >= 0 && e < LC) sorted[boff[e] * BT + atomicAdd(&fill[e], 1)] = p;
  }
  if (tid < LC) {
    const int b0 = boff[tid], nb = nblk[tid];
    const bool hot = HOT && cnt[tid] > (hot_t & 0xffff) && cnt[tid] <= HOT_MAXT &&
                     ((hot_t >> 16) <= 0 || boff[order[LC - 1]] + nblk[order[LC - 1]] <= (hot_t >> 16));
    for (int b = b0; b < b0 + nb; ++b) bexp[b] = hot ? HOTF | cnt[tid] << 16 | (b - b0) << 6 | tid : tid;
    for (int s = b0 * BT + cnt[tid]; s < (b0 + nb) * BT; ++s) sorted[s] = -1;
  }
  const int used = boff[order[LC - 1]] + nblk[order[LC - 1]];
  for (int b = used + tid; b < maxb; b += blockDim.x) bexp[b] = -1;
}
void moe_align_hot(torch::Tensor ids, int64_t local_start, int64_t local_count, int64_t bt, torch::Tensor sorted,
                   torch::Tensor bexp, bool lpt, int64_t hot_t) {
  TORCH_CHECK(local_count <= 64, "at most 64 local experts");
  TORCH_CHECK(hot_t <= 0 || ((hot_t & 0xffff) >= bt && bexp.size(0) - 1 <= 1024),
              "dense tiles: threshold >= BT, <= 1024 blocks");
  const auto kern = hot_t > 0 ? align_kernel<true> : align_kernel<false>;
  kern<<<1, 1024, 0, at::cuda::getCurrentCUDAStream()>>>(
      ids.data_ptr<int>(), ids.numel(), local_start, local_count, bt, bexp.size(0) - 1, sorted.data_ptr<int>(),
      bexp.data_ptr<int>(), lpt ? 1 : 0, (int)hot_t);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void moe_align(torch::Tensor ids, int64_t local_start, int64_t local_count, int64_t bt, torch::Tensor sorted,
               torch::Tensor bexp, bool lpt) {
  moe_align_hot(ids, local_start, local_count, bt, sorted, bexp, lpt, 0);
}
template <int P, bool GATED, bool FAST, int BT, int NTILE, int KSPLIT, int KU, int STAGES>
void launch_sel(const torch::Tensor& act, const torch::Tensor& W, const torch::Tensor& S, const torch::Tensor& gscale,
                torch::Tensor& out, const torch::Tensor& sorted, const torch::Tensor& bexp, int local_start, int LC,
                int N, int K, int part, int nparts, const NormArgs& na) {
  if constexpr (P == 1)
    launch_pers<GATED, FAST, BT, NTILE, KSPLIT, KU, STAGES>(act, W, S, gscale, out, sorted, bexp, local_start, N, K);
  else
    launch<GATED, FAST, BT, NTILE, KSPLIT, KU, STAGES, P>(act, W, S, gscale, out, sorted, bexp, local_start, LC, N, K,
                                                         part, nparts, na);
}
#define LAUNCH_ARGS act, W, S, gscale, out, sorted, bexp, local_start, local_count, N, K, part, nparts, na
void moe_gemm(torch::Tensor act, torch::Tensor W, torch::Tensor S, torch::Tensor gscale, torch::Tensor out,
              torch::Tensor sorted, torch::Tensor bexp, int64_t local_start, int64_t local_count, int64_t N, int64_t K,
              bool gated, bool fast, int64_t bt, int64_t ntile, int64_t ksplit, int64_t ku, int64_t stages, int64_t pers,
              int64_t part, int64_t nparts, torch::Tensor nids, torch::Tensor ntw, torch::Tensor nnw, torch::Tensor nout,
              torch::Tensor nssp, torch::Tensor ncnt, double eps, int64_t tail) {
  const NormArgs na{nids.numel() ? nids.data_ptr<int>() : nullptr, ntw.numel() ? ntw.data_ptr<float>() : nullptr,
                    nnw.numel() ? nnw.data_ptr<float>() : nullptr,
                    nout.numel() ? (__nv_bfloat16*)nout.data_ptr() : nullptr,
                    nssp.numel() ? nssp.data_ptr<float>() : nullptr, ncnt.numel() ? ncnt.data_ptr<int>() : nullptr,
                    (int)nout.size(0), (float)eps, (int)tail};
#ifdef OKC_ONLY_FAST
#define CASES(BT, NTILE, KSPLIT, KU, STAGES, P)                                                   \
  if (bt == BT && ntile == NTILE && ksplit == KSPLIT && ku == KU && stages == STAGES && pers == P) { \
    TORCH_CHECK(fast, "built without the general scale path");                                  \
    if (gated) return launch_sel<P, true, true, BT, NTILE, KSPLIT, KU, STAGES>(LAUNCH_ARGS);    \
    return launch_sel<P, false, true, BT, NTILE, KSPLIT, KU, STAGES>(LAUNCH_ARGS);              \
  }
#else
#define CASES(BT, NTILE, KSPLIT, KU, STAGES, P)                                                   \
  if (bt == BT && ntile == NTILE && ksplit == KSPLIT && ku == KU && stages == STAGES && pers == P) { \
    if (gated && fast) return launch_sel<P, true, true, BT, NTILE, KSPLIT, KU, STAGES>(LAUNCH_ARGS); \
    if (gated) return launch_sel<P, true, false, BT, NTILE, KSPLIT, KU, STAGES>(LAUNCH_ARGS);   \
    if (fast) return launch_sel<P, false, true, BT, NTILE, KSPLIT, KU, STAGES>(LAUNCH_ARGS);    \
    return launch_sel<P, false, false, BT, NTILE, KSPLIT, KU, STAGES>(LAUNCH_ARGS);             \
  }
#endif
  TILE_CONFIGS
  TORCH_CHECK(false, "no kernel for this tile config");
}
"""
_ext = None
def _build():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        cases = "\n".join("  CASES({}, {}, {}, {}, {}, {})".format(*c) for c in TILE_CONFIGS)
        sk_cases = "\n".join("  SK_CASE({}, {}, {}, {})".format(*c) for c in SK_CONFIGS)
        src = CUDA_SRC.replace("TILE_CONFIGS", cases).replace("SK_CONFIGS", sk_cases)
        arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
        if _sm90a():
            os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        try:
            _ext = _load(load_inline, src)
        finally:
            if arch is None:
                os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
            else:
                os.environ["TORCH_CUDA_ARCH_LIST"] = arch
    return _ext
def _load(load_inline, src):
    return load_inline(
            "okc_moe_w4a16_tsw_p414kr", cpp_sources=(
                "void moe_gemm(torch::Tensor act, torch::Tensor W, torch::Tensor S, torch::Tensor gscale, "
                "torch::Tensor out, torch::Tensor sorted, torch::Tensor bexp, int64_t local_start, int64_t local_count, int64_t N, "
                "int64_t K, bool gated, bool fast, int64_t bt, int64_t ntile, int64_t ksplit, int64_t ku, "
                "int64_t stages, int64_t pers, int64_t part, int64_t nparts, torch::Tensor nids, torch::Tensor ntw, "
                "torch::Tensor nnw, torch::Tensor nout, torch::Tensor nssp, torch::Tensor ncnt, double eps, int64_t tail);\n"
                "void moe_align(torch::Tensor ids, int64_t local_start, int64_t local_count, int64_t bt, "
                "torch::Tensor sorted, torch::Tensor bexp, bool lpt);\n"
                "void moe_align_hot(torch::Tensor ids, int64_t local_start, int64_t local_count, int64_t bt, "
                "torch::Tensor sorted, torch::Tensor bexp, bool lpt, int64_t hot_t);\n"
                "void moe_norm_sum(torch::Tensor y, torch::Tensor ids, torch::Tensor tw, torch::Tensor nw, "
                "torch::Tensor out, int64_t local_start, int64_t local_count, double eps, torch::Tensor cnt, int64_t nnt, "
                "int64_t nzero);\n"
                "void moe_norm_part(torch::Tensor y, torch::Tensor part, torch::Tensor ids, torch::Tensor tw, "
                "torch::Tensor nw, torch::Tensor out, int64_t local_start, int64_t local_count, double eps, "
                "torch::Tensor cnt, int64_t nzero, int64_t ct, int64_t threads);\n"
                "void moe_gemm_sk(torch::Tensor act, torch::Tensor W, torch::Tensor gscale, torch::Tensor out, "
                "torch::Tensor part, torch::Tensor cnt, torch::Tensor ids, int64_t local_start, int64_t local_count, "
                "int64_t N, int64_t K, bool gated, bool fast, int64_t wpc, int64_t ku, int64_t stages, int64_t var);\n"
                "std::vector<int64_t> moe_sk_scratch();"),
            cuda_sources=src, functions=["moe_gemm", "moe_align", "moe_align_hot", "moe_norm_sum", "moe_norm_part",
                                         "moe_gemm_sk", "moe_sk_scratch"], extra_cuda_cflags=["-O3", "-lineinfo"],
            verbose=False)
_R9_POS = [[(14, 7, 8, 15), (30, 23, 24, 31)], [(0, 1, 2, 9), (16, 17, 18, 25)],
           [(4, 5, 6, 13), (20, 21, 22, 29)], [(10, 11, 12, 19), (26, 27, 28, 3)]]
_BD_POS = [[[sl if r == 0 else sl - 4 if r == 1 else (sl + 6) % 32 if r == 2 else sl - 6 if sl in (6, 22) else (sl + 2) % 32
             for sl in (6 + 16 * h, 7 + 16 * h, 8 + 16 * h, 15 + 16 * h)] for h in range(2)] for r in range(4)]
def _repack(w, sf, gated, paired=False, r9=False, kp=False):
    e_count, n, kh = w.shape
    k = kh * 2
    dev = w.device
    nt, kc = n // 16, k // 64
    out = torch.empty((e_count, n * kh + n * k // 16), dtype=torch.uint8, device=dev)
    pos = torch.tensor(_BD_POS, dtype=torch.int32, device=dev)
    r9_pos = torch.tensor(_R9_POS, dtype=torch.int64, device=dev)
    cbit = torch.arange(4, dtype=torch.int64, device=dev)
    for e in range(e_count):
        b = w[e]
        codes = torch.stack((b & 0xF, b >> 4), dim=-1)
        if kp:
            codes = codes.view(nt, 2, 8, kc, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
        else:
            codes = codes.view(nt, 2, 8, kc, 4, 2, 4, 2).permute(0, 3, 2, 6, 4, 5, 1, 7)
        codes = codes.reshape(nt, kc, 32, 4, 4, 2).to(torch.int32)
        if r9:
            bits = ((codes.unsqueeze(-1).long() >> cbit) & 1) << r9_pos
            word = bits.sum(dim=(-3, -2, -1)).to(torch.int32)
        else:
            word = torch.zeros(codes.shape[:-2], dtype=torch.int64, device=dev)
            for cb in range(4):
                word += (((codes >> cb) & 1) << pos[:, :, cb]).sum(dim=(-2, -1), dtype=torch.int64)
            word = word.to(torch.int32)
        cw = word.view(torch.uint8).reshape(nt, kc, 512)
        s = sf[e].view(torch.uint8).view(nt, 2, 8, kc, 4).permute(0, 3, 2, 1, 4)
        if kp:
            s = s.permute(0, 1, 2, 4, 3).reshape(nt, kc, 32, 2)
            if gated:
                h = nt // 2
                rec = torch.cat((cw[:h], cw[h:], torch.stack((s[:h], s[h:]), dim=-2).reshape(h, kc, 128)), dim=-1)
            elif paired:
                rec = torch.cat((cw[0::2], cw[1::2], torch.stack((s[0::2], s[1::2]), dim=-2).reshape(nt // 2, kc, 128)),
                                dim=-1)
            else:
                rec = torch.cat((cw, s.reshape(nt, kc, 64)), dim=-1)
            out[e] = rec.reshape(-1)
            continue
        if r9:
            s = s.long()
            words = []
            for ke in (0, 2):
                a, b, c, d = s[..., 0, ke], s[..., 1, ke], s[..., 0, ke + 1], s[..., 1, ke + 1]
                words.append((a << 4) | (b << 20) | ((c & 15) << 28) | (c >> 4) | ((d & 15) << 12) | ((d >> 4) << 16))
            s = torch.stack(words, dim=-1).to(torch.int32).contiguous().view(torch.uint8)
        s = s.reshape(nt, kc, 64)
        if gated:
            h = nt // 2
            rec = torch.cat((cw[:h], cw[h:], s[:h], s[h:]), dim=-1)
        elif paired:
            rec = torch.cat((cw[0::2], cw[1::2], s[0::2], s[1::2]), dim=-1)
        else:
            rec = torch.cat((cw, s), dim=-1)
        out[e] = rec.reshape(-1)
    return out
def _repack_bd(w, sf, gated, paired=False):
    e_count, n, kh = w.shape
    k = kh * 2
    dev = w.device
    nt, kq = n // 16, k // 128
    out = torch.empty((e_count, n * kh + n * k // 16), dtype=torch.uint8, device=dev)
    pos = torch.tensor(_BD_POS, dtype=torch.int32, device=dev)
    for e in range(e_count):
        b = w[e]
        codes = torch.stack((b & 0xF, b >> 4), dim=-1).to(torch.int32)
        codes = codes.view(nt, 2, 8, kq, 2, 4, 2, 4, 2).permute(0, 3, 6, 2, 5, 7, 4, 1, 8)
        codes = codes.reshape(nt, kq, 2, 32, 4, 4, 2)
        word = torch.zeros(codes.shape[:-2], dtype=torch.int64, device=dev)
        for cb in range(4):
            word += (((codes >> cb) & 1) << pos[:, :, cb]).sum(dim=(-2, -1), dtype=torch.int64)
        cw = word.to(torch.int32).contiguous().view(torch.uint8).reshape(nt, kq, 1024)
        sc = (sf[e].view(torch.uint8).view(nt, 2, 8, kq, 4, 2).permute(0, 3, 2, 4, 1, 5) & 0x7F).to(torch.int64)
        v0, v1, v2, v3 = sc[..., 0, 0], sc[..., 0, 1], sc[..., 1, 0], sc[..., 1, 1]
        sw = (v0 << 20) | (v1 << 13) | (v2 << 6) | ((v3 & 31) << 27) | (v3 >> 5)
        sw = sw.reshape(nt, kq, 32).to(torch.int32)
        if gated:
            h = nt // 2
            t0, t1 = slice(0, h), slice(h, nt)
        else:
            assert paired, "BD: two n16 tiles per record"
            t0, t1 = slice(0, nt, 2), slice(1, nt, 2)
        swb = torch.stack((sw[t0], sw[t1]), dim=-1).contiguous().view(torch.uint8).reshape(nt // 2, kq, 256)
        out[e] = torch.cat((cw[t0], cw[t1], swb), dim=-1).reshape(-1)
    return out
def _repack_ws(rec, cfg, tpe, kc64):
    _, ntile, ksplit, ku, _, _ = cfg
    e = rec.shape[0]
    nch = kc64 // (ksplit * ku)
    v = rec.view(e, tpe // ntile, ntile, ksplit, nch, rec.shape[1] // (tpe * ksplit * nch))
    return v.permute(0, 1, 4, 3, 2, 5).contiguous().view(e, -1)
def _fast_scales(sf):
    b = sf.view(torch.uint8)
    exp = (b >> 3) & 0xF
    return bool(((b & 0x80) == 0).all() and (exp > 0).all() and (b != 0x7F).all())
def prepare(weights: Weights):
    _build()
    vars_ = {c[5] for c in TILE_CONFIGS if not _bd(c)}
    lay = {(bool(v & 2048), bool(v & 16384), bool(v & 65536)) for v in vars_}
    if any(v & HOT for v in vars_):
        lay |= {(True, False, False)}
    w = {}
    for r, k in sorted({(r, k) for _, r, k in lay}):
        w[_wkey(True, False, r, k)] = _repack(weights["w13"], weights["w13_sf"], True, r9=r, kp=k)
    for p, r, k in sorted(lay):
        w[_wkey(False, p, r, k)] = _repack(weights["w2"], weights["w2_sf"], False, paired=p, r9=r, kp=k)
    fast = _fast_scales(weights["w13_sf"]) and _fast_scales(weights["w2_sf"])
    if fast:
        bdm = any(_bdm(c) for c in TILE_CONFIGS)
        if any(_bd(c) and not c[5] & 2048 for c in TILE_CONFIGS) or (bdm and BD_MT & 1):
            w[_wkey(True, False, False, False, True)] = _repack_bd(weights["w13"], weights["w13_sf"], True)
        if any(_bd(c) and c[5] & 2048 for c in TILE_CONFIGS) or (bdm and BD_MT & 2):
            w[_wkey(False, True, False, False, True)] = _repack_bd(weights["w2"], weights["w2_sf"], False, paired=True)
    for g, c in sorted(_WS_CFGS):
        key = _wkey(g == 0, g == 1 and bool(c[5] & 2048), bool(c[5] & 16384), bool(c[5] & 65536), _bd(c))
        src = weights["w13" if g == 0 else "w2"]
        if key in w and _wskey(key, c) not in w:
            w[_wskey(key, c)] = _repack_ws(w[key], c, src.shape[1] // 32, src.shape[2] * 2 // 64)
    n_part, n_cnt = _build().moe_sk_scratch()
    dev = weights["w13"].device
    sk = {f"sk_part{i}": torch.empty(n_part, dtype=torch.float32, device=dev) for i in (1, 2)}
    sk.update({f"sk_cnt{i}": torch.zeros(n_cnt, dtype=torch.int32, device=dev) for i in (1, 2)})
    lo, hi = torch.cuda.Stream.priority_range()
    streams = [torch.cuda.Stream(device=dev, priority=max(hi, lo - (MAX_PARTS - 1 - i))) for i in range(MAX_PARTS)]
    torch.cuda.synchronize()
    norm = {"ncnt": torch.zeros(max(MAX_TOKENS, 32768 * G2F_STRIDE), dtype=torch.int32, device=dev),
            "empty_i": torch.empty(0, dtype=torch.int32, device=dev),
            "empty_f": torch.empty(0, dtype=torch.float32, device=dev),
            "empty_b": torch.empty(0, dtype=torch.bfloat16, device=dev)}
    return {**sk, **w, **norm, "streams": streams,
        "w13_gs": weights["w13_gs"].float().contiguous(), "w2_gs": weights["w2_gs"].float().contiguous(),
        "fast": fast, "norm_w": weights["post_norm_w"].float() + 1.0,
        "k2part": torch.empty(K2_PART, dtype=torch.float32, device=dev),
    }
def _wkey(gated, paired, r9, kp=False, bd=False):
    if bd:
        return "w13bd" if gated else "w2pbd"
    return ("w13" if gated else "w2p" if paired else "w2") + ("r9" if r9 else "") + ("kp" if kp else "")
def _wskey(key, cfg):
    return f"{key}ws{cfg[1]}.{cfg[2]}.{cfg[3]}"
def _wfor(state, cfg, gated):
    key = _wkey(gated, not gated and bool(cfg[5] & 2048), bool(cfg[5] & 16384), bool(cfg[5] & 65536), _bd(cfg))
    return state[_wskey(key, cfg) if cfg[5] & WSB else key]
def _ws_ok(c, gated, state):
    if not c[5] & WSB:
        return c
    key = _wkey(gated, not gated and bool(c[5] & 2048), bool(c[5] & 16384), bool(c[5] & 65536), _bd(c))
    return c if c in TILE_CONFIGS and _wskey(key, c) in state else c[:5] + (c[5] & ~WSB,)
def kernel_fn(data: Inputs, state) -> torch.Tensor:
    ext = _build()
    cfg = data["config"]
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].contiguous()
    tw = data["topk_weights"].float().contiguous()
    m, h = x.shape
    top_k = cfg["top_k"]
    inter_n = cfg["d_expert"]
    ls, lc = cfg["local_start"], cfg["local_count"]
    p = m * top_k
    dev = x.device
    sk = _sk_tiles(m) if p <= 512 and lc <= 32 else None
    if sk is not None:
        maxb = min(triton.cdiv(p, 8) + lc, p)
        inter = torch.empty((maxb * 8, inter_n), dtype=torch.bfloat16, device=dev)
        ext.moe_gemm_sk(x, state["w13"], state["w13_gs"], inter, state["sk_part1"], state["sk_cnt1"], ids, ls, lc,
                        inter_n, h, True, state["fast"], *sk[0])
        y = torch.empty((p, h), dtype=torch.bfloat16, device=dev)
        ext.moe_gemm_sk(inter, state["w2"], state["w2_gs"], y, state["sk_part2"], state["sk_cnt2"], ids, ls, lc,
                        h, inter_n, False, state["fast"], *sk[1])
        out = torch.empty((m, h), dtype=torch.bfloat16, device=dev)
        ext.moe_norm_sum(y, ids, tw, state["norm_w"], out, ls, lc, POST_NORM_EPS, state["empty_i"], 0, 0)
        return out
    cfg1, cfg2 = _tiles(m)
    if not state["fast"]:
        cfg1, cfg2 = _M1 if m <= 1 else (c[:5] + (c[5] & ~BDIAG,) if _bd(c) or _bdm(c) else c for c in (cfg1, cfg2))
    hot_t = _hot_t(m) if lc <= 64 else 0
    if hot_t:
        cfg1, cfg2 = (c[:5] + (c[5] | HOT,) for c in (cfg1, cfg2))
    if cfg1[5] & SELF_ROUTE and (p > SELF_PMAX or lc > 32):
        cfg1, cfg2 = (c[:5] + (c[5] & ~SELF_ROUTE,) for c in (cfg1, cfg2))
    self_route = bool(cfg1[5] & SELF_ROUTE)
    assert self_route == bool(cfg2[5] & SELF_ROUTE)
    bt = cfg1[0]
    assert cfg2[0] == bt
    maxb = min(triton.cdiv(p, bt) + lc, p)
    if cfg1[5] & DIRECT_ROUTE and (m > 8 or (m > 1 and lc > 32)):
        cfg1, cfg2 = _undirect(cfg1), _undirect(cfg2)
    if cfg1[5] & DIRECT_ROUTE:
        assert cfg2[5] & DIRECT_ROUTE and (m == 1 or all(c[5] & 8388610 and not c[5] & 32768 for c in (cfg1, cfg2)))
        sorted_ids = ids
        bexp = torch.empty(maxb + 1, dtype=torch.int32, device=dev)
    elif self_route:
        sorted_ids = state["empty_i"]
        bexp = torch.empty(maxb + 1, dtype=torch.int32, device=dev)
    else:
        sorted_ids = torch.empty(maxb * bt, dtype=torch.int32, device=dev)
        bexp = torch.empty(maxb + 1, dtype=torch.int32, device=dev)
        rcap = _row_cap(m, lc) if _row_loop(cfg1) else 0
        ext.moe_align_hot(ids, ls, lc, bt, sorted_ids, bexp, _lpt(m), hot_t | rcap << 16 if hot_t else 0)
    inter = torch.empty((maxb * bt, inter_n), dtype=torch.bfloat16, device=dev)
    y = torch.empty((p, h), dtype=torch.bfloat16, device=dev)
    cfg1, cfg2 = _ws_ok(cfg1, True, state), _ws_ok(cfg2, False, state)
    w1, w2 = _wfor(state, cfg1, True), _wfor(state, cfg2, False)
    s1, s2 = (state[_wkey(True, False, False)], state[_wkey(False, True, False)]) if hot_t else (w1, w2)
    if _bdm(cfg1):
        s1 = state[_wkey(True, False, False, False, True)]
    if _bdm(cfg2):
        s2 = state[_wkey(False, True, False, False, True)]
    nparts = min(_parts(m), MAX_PARTS, maxb)
    out = torch.empty((m, h), dtype=torch.bfloat16, device=dev)
    fused = bool(cfg2[5] & 524288)
    g2f = bool(cfg1[5] & G2F)
    assert g2f or not cfg2[5] & G2F, "gemm2 waits for counts that only gemm1 with G2F writes"
    assert not g2f or (maxb * G2F_STRIDE <= state["ncnt"].numel() and not fused and not cfg2[5] & SIGNAL
                       and not self_route)
    if g2f:
        nargs = (state["empty_i"], state["empty_f"], state["empty_f"], state["empty_b"], state["empty_f"],
                 state["ncnt"], POST_NORM_EPS)
    elif fused:
        assert cfg1[5] & 524288 and m <= MAX_TOKENS
        nnt = h // ((32 if cfg2[5] & 2048 else 16) * cfg2[1])
        ssp = torch.empty(p * nnt, dtype=torch.float32, device=dev)
        nargs = (ids, tw, state["norm_w"], out, ssp, state["ncnt"], POST_NORM_EPS)
    elif cfg2[5] & SIGNAL:
        assert m <= MAX_TOKENS
        nargs = (state["empty_i"], state["empty_f"], state["empty_f"], state["empty_b"], state["empty_f"],
                 state["ncnt"], POST_NORM_EPS)
    elif self_route:
        nargs = (ids, state["empty_f"], state["empty_f"], out, state["empty_f"], state["empty_i"], POST_NORM_EPS)
    else:
        nargs = (state["empty_i"], state["empty_f"], state["empty_f"], state["empty_b"], state["empty_f"],
                 state["empty_i"], POST_NORM_EPS)
    assert not ((cfg1[5] | cfg2[5]) & 1) or nparts == 1, "variant 1 maps CTAs for one partition"
    tails = _tails(m)
    nt = tails[2] if tails else 0
    nt1 = _row_cap(m, lc) if _row_loop(cfg1) else nt
    k2 = _k2(m) if g2f and nparts == 1 and cfg2[5] & 2 and not tails and not self_route else 0
    nargs2, nt2 = nargs, nt
    if k2:
        cfg2 = cfg2[:5] + (cfg2[5] | KHALF,)
        gx = h // (32 * cfg2[1])
        assert k2 <= 16 and cfg2[5] & 2048 and k2 * gx * 2 * cfg2[0] * cfg2[1] * 32 <= state["k2part"].numel()
        assert maxb * G2F_STRIDE <= K2_CNT_OFF and K2_CNT_OFF + k2 * gx <= state["ncnt"].numel()
        nargs2 = nargs[:4] + (state["k2part"],) + nargs[5:]
        nt2 = k2
    npm = NPART_MODE if (m <= NPART_MAXM and nparts == 1 and not fused and not cfg2[5] & SIGNAL and (not k2 or cfg2[0] == 8) and
                         cfg2[:5] + (cfg2[5] | NPART,) in _NPART_CFGS) else 0
    if npm:
        part = torch.empty((K2_NP + k2 * (h // (32 * cfg2[1])) * 2 * cfg2[0] * cfg2[1] * 32) if k2 else p * (h // 32), dtype=torch.float32, device=dev)
        if npm & 1:
            cfg2 = cfg2[:5] + (cfg2[5] | NPART,)
            nargs2 = nargs2[:2] + (state["norm_w"],) + nargs2[3:4] + (part,) + nargs2[5:]
    def gemms(part):
        ext.moe_gemm(x, w1, s1, state["w13_gs"], inter, sorted_ids, bexp, ls, lc,
                     inter_n, h, True, state["fast"], *cfg1, part, nparts, *nargs, nt1)
        if tails and tails[0]:
            ext.moe_gemm(x, w1, w1, state["w13_gs"], inter, sorted_ids, bexp, ls, lc,
                         inter_n, h, True, state["fast"], *tails[0], part, nparts, *nargs, nt)
        ext.moe_gemm(inter, w2, s2, state["w2_gs"], y, sorted_ids, bexp, ls, lc,
                     h, inter_n, False, state["fast"], *cfg2, part, nparts, *nargs2, nt2)
        if tails and tails[1]:
            ext.moe_gemm(inter, w2, w2, state["w2_gs"], y, sorted_ids, bexp, ls, lc,
                         h, inter_n, False, state["fast"], *tails[1], part, nparts, *nargs, nt)
    if nparts == 1:
        gemms(0)
    else:
        main = torch.cuda.current_stream()
        for i in range(nparts):
            s = state["streams"][i]
            s.wait_stream(main)
            with torch.cuda.stream(s):
                gemms(i)
        for i in range(nparts):
            main.wait_stream(state["streams"][i])
    if npm & 2:
        ext.moe_norm_part(y, part, ids, tw, state["norm_w"], out, ls, lc, POST_NORM_EPS,
                          state["ncnt"] if g2f else state["empty_i"], maxb if g2f else 0, NPART_CT, NPART_T)
    elif not fused:
        sig = bool(cfg2[5] & SIGNAL)
        nnt = h // ((32 if cfg2[5] & 2048 else 16) * cfg2[1]) if sig else 0
        ext.moe_norm_sum(y, ids, tw, state["norm_w"], out, ls, lc, POST_NORM_EPS,
                         state["ncnt"] if sig or g2f else state["empty_i"], nnt, maxb if g2f else 0)
    return out
'''
_tswc = _types.ModuleType("okc_moe_tswc")
exec(compile(_TSWC_SRC, "okc_moe_tswc.py", "exec"), _tswc.__dict__)
_default_prepare = prepare
_default_kernel_fn = kernel_fn
def _mrg_precompile(weights):
    lo, cnt = LOCAL_START, LOCAL_EXPERTS
    prmt = PRMT_SCALES and _scales_prmt_exact(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
    sfx = ("-DOKC_PRMTSC=1",) if prmt else ()
    mods = [tuple(_main_defines(sfx)) + sfx]
    mods += [tuple(d) + sfx for d in (TINY_DEFINES, TINY2_DEFINES, MID_DEFINES)
             if d and (sfx or "-DOKC_WGS=1" not in tuple(d))]
    with _cf.ThreadPoolExecutor(max_workers=len(mods) + 1) as ex:
        for f in [ex.submit(_tswc._build)] + [ex.submit(_ext, d) for d in mods]:
            f.result()
def prepare(weights):
    if MRG_T or MRG == 2:
        _mrg_precompile(weights)
    state = _default_prepare(weights)
    if MRG_T or MRG == 2:
        state["_tswc"] = _tswc.prepare(weights)
    return state
def kernel_fn(data, state):
    t = data["hidden_states"].shape[0]
    ts = state.get("_tswc")
    if ts is not None and (MRG == 2 or (MRG == 1 and any(lo <= t <= hi for lo, hi in MRG_T))):
        _bind_context(data["hidden_states"])
        return _tswc.kernel_fn(data, ts)
    return _default_kernel_fn(data, state)
