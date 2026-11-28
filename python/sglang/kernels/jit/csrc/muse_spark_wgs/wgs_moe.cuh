// Adapted from keell0renz/muse-open-kernel-challenge@890809c kernels/muse_decode_layer.py (MOE_CUDA_SRC;
// Apache-2.0, Copyright 2026 team keell0renz (Bohdan Agarkov)), as extended by team solumos in its
// decoder claude_decoder_kl1zm_d64 (KL1X / KL1ZG / KL1ZZ / KL1ZCD / KL1ZL / KL1ZF2 levers, Apache-2.0).
// Change note (Apache-2.0 section 4(b)), team solumos, 2026-11-08: kept only the three WGS builds that decoder dispatches
// by token count (MUSE_WGS_K 0: b4, T <= 32; 1: main, T 33..128; 2: port, T 129..384), compile-time options resolved,
// unreached paths and debug hooks removed; wgmma wrappers through one macro (same PTX); Marlin's epilogue rounding
// for h and y and SGLang's BF16 norm weight; a TVM-FFI entry point. New: the checkpoint -> WGS layout move
// (MUSE_WGS_XCODE) and the port build's wide-table variant (MUSE_WGS_MMAX 768, 2026-11-17).
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

#ifndef MUSE_WGS_XCODE
#define SILU_DIV(a, b) __fdividef((a), (b))
#define MUSE_WGS_BR(x) __bfloat162float(__float2bfloat16(x))
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
namespace muse_wgs {
__device__ __forceinline__ void st_keep_f32(float* a, float v) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
}
constexpr int HD = 4096, ID = 4096;
constexpr int NW = 16, NT = NW * 32;
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
#if MUSE_WGS_K == 0
constexpr int NTL = NT + 64;
#else
constexpr int NTL = NT + 128;
constexpr int MXR_P = 32, MXR_C = 112;
static_assert(NT * MXR_C + 128 * MXR_P <= NTL * 96, "MXR: register pool");
#endif
constexpr int SK_T = 8, RED_W = 4, FT_T = 64;
#ifndef MUSE_WGS_MMAX
#define MUSE_WGS_MMAX 384
#endif
#define MUSE_WGS_WIDE (MUSE_WGS_MMAX > 384)
static_assert(!MUSE_WGS_WIDE || MUSE_WGS_K == 2, "wide routing tables: port build only");
constexpr int MMAX = MUSE_WGS_MMAX, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;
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
  short* entg;
  const int* remap;
  int* hits;
  int nexp;
  const int* nrows;
};
struct Smem {
  uint32_t lut[2 * JMAX > 256 ? 2 * JMAX : 256];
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
  float* ssp;
  int uslot[8];
  int dync[JMAX];
  int unit_next, unit_next2;
#if !MUSE_WGS_WIDE
  signed char eid[EMAX];
  short ent[EMAX];
#endif
  short pos[EMAX];
  unsigned hitm[8];
};
__device__ __forceinline__ int slot_id(const Params& p, int g) {
  return p.remap ? ((unsigned)g < (unsigned)p.nexp ? __ldg(p.remap + g) : -1) : g;
}
__device__ __forceinline__ int real_routes(const Params& p) { return 8 * (p.nrows ? min(p.M, __ldg(p.nrows)) : p.M); }
__device__ __forceinline__ int local_eid(const Params& p, const Smem& S, int i) {
#if MUSE_WGS_WIDE
  if (i >= real_routes(p)) return -1;
  const int v = slot_id(p, __ldg(p.topk_ids + i)) - p.lo;
  return (v >= 0 && v < p.nloc) ? v : -1;
#else
  return S.eid[i];
#endif
}
__device__ __forceinline__ short* ent_tab(const Params& p, Smem& S) {
#if MUSE_WGS_WIDE
  return p.entg + (size_t)blockIdx.x * EMAX;
#else
  return S.ent;
#endif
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
__device__ __forceinline__ void dq4w(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = __funnelshift_l(q, q, 10) & M;
  r2 = __funnelshift_l(q, q, 13) & M;
  r3 = ((q & 0x001B001Bu) * 0x1084u) & M;
}
__device__ void route(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int E = p.M * 8, ER = real_routes(p);
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
  {
#if !MUSE_WGS_WIDE
    constexpr int LPT = (EMAX / 4 + NT - 1) / NT;
    int4 ev[LPT];
    const int E4 = E >> 2;
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      ev[k] = i4 < E4 ? __ldg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);
      if (p.remap && i4 < E4)
        ev[k] = make_int4(slot_id(p, ev[k].x), slot_id(p, ev[k].y), slot_id(p, ev[k].z), slot_id(p, ev[k].w));
      if (i4 * 4 >= ER) ev[k] = make_int4(-1, -1, -1, -1);
    }
#endif
#if MUSE_WGS_K != 0
    unsigned rq_g = 0u;
    if (tid == 0) rq_g = atomicInc(reinterpret_cast<unsigned*>(p.mfl + 64), 2u * gridDim.x - 1u);
#endif
#if !MUSE_WGS_WIDE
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
#endif
#if MUSE_WGS_K != 0
    if (tid == 0) {
      const int gen = rq_g >= gridDim.x ? 1 : 0;
      S.gen = gen;
      S.ssp = (gen & 1) ? p.ss1 : p.ss;
    }
#endif
  }
  CTA_SYNC();
  if (p.hits && blockIdx.x == 0)
    for (int i = tid; i < ER; i += NT) {
      const unsigned g = (unsigned)__ldg(p.topk_ids + i);
      if (g < (unsigned)p.nexp) atomicOr(&S.hitm[g >> 5], 1u << (g & 31));
    }
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? local_eid(p, S, i) : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
#if MUSE_WGS_K == 0
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
#else
    const int ld = __ffs(peers) - 1;
    int rk = 0;
    if (e >= 0 && lane == ld) { rk = S.wc[warp][e]; S.wc[warp][e] = rk + __popc(peers); }
    rk = __shfl_sync(0xffffffffu, rk, ld);
    if (i < i1) S.pos[i] = (short)(e >= 0 ? rk + __popc(peers & ((1u << lane) - 1u)) : -1);
    __syncwarp();
#endif
  }
  CTA_SYNC();
  if (p.hits && blockIdx.x == 0 && tid < p.nexp && ((S.hitm[tid >> 5] >> (tid & 31)) & 1u)) atomicAdd(p.hits + tid, 1);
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
#if MUSE_WGS_K != 2
    for (int q = 0; q < nfj; ++q) {
      S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);
#else
    const int fq = nfj ? (((tot + nfj - 1) / nfj + 8 - 1) / 8) * 8 : FT_T;
    for (int q = 0; q < nfj; ++q) {
      S.jE[fj + q] = lane; S.jS[fj + q] = off + q * fq; S.jC[fj + q] = min(fq, tot - q * fq);
#endif
    }
    if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }
    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
    __syncwarp();
  }
  CTA_SYNC();
#if MUSE_WGS_K == 0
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
#else
  short* ent = ent_tab(p, S);
  for (int i = i0 + lane; i < i1; i += 32) {
    const int e = local_eid(p, S, i);
    if (e >= 0) {
      const int q = S.wc[warp][e] + S.pos[i];
      ent[q] = (short)i;
      S.pos[i] = (short)q;
    }
#endif
  }
  CTA_SYNC();
}
constexpr int UNIT_CODES = 32768, UNIT_SC = 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;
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
constexpr int WGS_NS = 3, WGS_NX = 3;
constexpr int WGS_NT = FT_T / 8;
constexpr int WGS_PIECE = 9216, WGS_STG = 36864;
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
constexpr int MF_CE = 0, MF_EXIT = 64, MF_XR = 128, MF_XRS = MUSE_WGS_WIDE ? JMAX : 96;
constexpr int MF_DA = MUSE_WGS_WIDE ? MF_XR + 2 * MF_XRS : 384, MF_INTS = MUSE_WGS_WIDE ? 4864 : 4096;
#if MUSE_WGS_K != 0
static_assert(MF_EXIT == 64, "RTQ: route() bumps p.mfl + 64 (MF_EXIT)");
#endif
static_assert(JMAX <= MF_XRS && MF_DA + 2 * JMAX * 16 <= MF_INTS, "MFIN flag region");
__device__ __forceinline__ int mf_gen(const Smem& S) {
  int v;
  asm volatile("ld.volatile.shared.s32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(&S.gen)));
  return v;
}
__device__ __forceinline__ int* mf_xr(const Params& p, const Smem& S) { return p.xready + mf_gen(S) * MF_XRS; }
__device__ __forceinline__ int* mf_da(const Params& p, const Smem& S) { return p.doneAs + mf_gen(S) * (JMAX * 16); }
#if MUSE_WGS_K == 0
#define MUSE_WGS_WGSA 112, 135, 138, 157, 170, 181, 198, 206
#define MUSE_WGS_WGSB 100, 107, 122, 131, 143, 153, 167, 182
#endif
#if MUSE_WGS_K == 1
#define MUSE_WGS_WGSA 112, 132, 136, 154, 170, 181, 196, 204
#define MUSE_WGS_WGSB 100, 110, 120, 130, 140, 150, 164, 180
#endif
#if MUSE_WGS_K == 2
#define MUSE_WGS_WGSA 112, 132, 136, 156, 169, 180, 198, 206
#define MUSE_WGS_WGSB 100, 109, 119, 128, 140, 150, 164, 178
#endif
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
  unsigned long long r = 0;
  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
  return r;
}
constexpr int WGS_CA[8] = {MUSE_WGS_WGSA};
constexpr int WGS_CB[8] = {MUSE_WGS_WGSB};
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);
static_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
template <int NTT> struct WGSMMA;
#define WGF4(m, i) m(d[i][0]), m(d[i][1]), m(d[i][2]), m(d[i][3])
#define WGOUT(x) "=f"(x)
#define WGACC(x) "+f"(x)
#define WGD1(m) WGF4(m, 0)
#define WGD2(m) WGD1(m), WGF4(m, 1)
#define WGD3(m) WGD2(m), WGF4(m, 2)
#define WGD4(m) WGD3(m), WGF4(m, 3)
#define WGD5(m) WGD4(m), WGF4(m, 4)
#define WGD6(m) WGD5(m), WGF4(m, 5)
#define WGD7(m) WGD6(m), WGF4(m, 6)
#define WGD8(m) WGD7(m), WGF4(m, 7)
#define WGSMMA_N(NTT, N, D, A, DESC) \
template <> struct WGSMMA<NTT> { \
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) { \
    asm volatile("wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" D "}, {" A "}, " DESC ", 0, 1, 1, 0;\n" \
                 : WGD##NTT(WGOUT) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)); \
  } \
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) { \
    asm volatile("wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" D "}, {" A "}, " DESC ", 1, 1, 1, 0;\n" \
                 : WGD##NTT(WGACC) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)); \
  } \
};
WGSMMA_N(1, 8, "%0, %1, %2, %3", "%4, %5, %6, %7", "%8")
WGSMMA_N(2, 16, "%0, %1, %2, %3, %4, %5, %6, %7", "%8, %9, %10, %11", "%12")
WGSMMA_N(3, 24, "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11", "%12, %13, %14, %15", "%16")
WGSMMA_N(4, 32, "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15", "%16, %17, %18, %19", "%20")
WGSMMA_N(5, 40, "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19", "%20, %21, %22, %23", "%24")
WGSMMA_N(6, 48, "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23", "%24, %25, %26, %27", "%28")
WGSMMA_N(7, 56, "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27", "%28, %29, %30, %31", "%32")
WGSMMA_N(8, 64, "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31", "%32, %33, %34, %35", "%36")
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
  const int ue = ((g1 - 1) >> 4) << 4;
  return (pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
__device__ void wgs_ranges(const Params& p, Smem& S);
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
#if MUSE_WGS_K == 0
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
#if MUSE_WGS_K == 0
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      if (n >= WGS_NS) mbar_wait(S.bars + BW_E + ws, wph ^ 1);
      if (n >= 2 && p.M <= 64) { const int pn = n - 2; mbar_wait(S.bars + BW_F + pn % WGS_NS, (uint32_t)(pn / WGS_NS) & 1u); }
      uint64_t* bar = S.bars + BW_F + ws;
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)WGS_STG;
#else
    const int jm = (16 << ubl) - 1;
    const unsigned char* src = base;
    int nxt = sp;
#endif
#if MUSE_WGS_K == 2
    bool hd = false, hh = false;
    const unsigned char* hb = base;
#endif
#if MUSE_WGS_K != 0
    bool wr = false;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == nxt) {
        if (gs == g1 && !wr) { gs = g0; wr = true; }
        const int u = gs >> 4, st = gs & 15;
        const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
        src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)WGS_STG;
#endif
#if MUSE_WGS_K == 2
        hd = j > 0 && S.jE[j - 1] == S.jE[j];
        hh = hd || (j + 1 < S.njF && S.jE[j + 1] == S.jE[j]);
        hb = base + (size_t)(S.jE[j] << ubl) * 16 * (size_t)WGS_STG;
#endif
#if MUSE_WGS_K != 0
        nxt = min((gs | jm) + 1, wr ? sp : g1);
      } else {
        src += WGS_STG;
      }
      uint64_t* bar = S.bars + BW_F + ws;
      if (n >= WGS_NS) mbar_wait(S.bars + BW_E + ws, wph ^ 1);
      if (n >= 2 && p.M <= 64) { const int pn = n - 2; mbar_wait(S.bars + BW_F + pn % WGS_NS, (uint32_t)(pn / WGS_NS) & 1u); }
#endif
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(WGS_STG) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
#if MUSE_WGS_K != 2
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(WGS_STG), "r"(smem_u32(bar)), "l"(0x12F0000000000000ull) : "memory");
#else
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(WGS_STG), "r"(smem_u32(bar)), "l"(hh ? 0x1000000000000000ull : 0x12F0000000000000ull) : "memory");
#endif
      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    }
  }
}
constexpr int WGS_XROWS = EMAX + 8 * JMAX;
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  wgs_ranges(p, S);
  {
    float* jg = reinterpret_cast<float*>(S.lut);
    const int nj = S.njF + S.njS;
    for (int jj = threadIdx.x & 31; jj < nj; jj += 32) { jg[jj] = p.gsA[S.jE[jj]] * TWO62; jg[JMAX + jj] = p.gsB[S.jE[jj]] * TWO62; }
  }
  __syncwarp();
#if MUSE_WGS_K == 0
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
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl;
#if MUSE_WGS_K == 0
      if (n >= WGS_NX) mbar_wait(S.bars + BX_E + xs, xph ^ 1);
#endif
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb) { while (ld_acquire(mf_xr(p, S) + j) < 2 * npad) __nanosleep(32); }
      }
      if (pb) { while (ld_acquire(mf_da(p, S) + j * 16 + st) < 8) __nanosleep(32); }
#if MUSE_WGS_K == 0
      uint64_t* bar = S.bars + BX_F + xs;
      const uint32_t bytes = (uint32_t)npad * 512u;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
#else
      const uint32_t bytes = (uint32_t)npad * 512u;
      const __nv_bfloat16* xsp = jb + (size_t)st * npad * 256;
      if (n >= WGS_NX) mbar_wait(S.bars + BX_E + xs, xph ^ 1);
#endif
#if MUSE_WGS_K == 1
      uint64_t* bar = S.bars + BX_F + xs;
#endif
#if MUSE_WGS_K == 2
      uint64_t* bar = S.bars + BW_F + xs;
#endif
#if MUSE_WGS_K != 0
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(xsp), "r"(bytes), "r"(smem_u32(bar)) : "memory");
#endif
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
}
__device__ void wgs_gather(const Params& p, Smem& S) {
  const int lane = threadIdx.x & 31, nj = S.njF + S.njS;
  const int nit = (S.jrow[nj] >> 3) * 16;
  int j = 0;
  for (int it = WARP_IDX(threadIdx.x) * (int)gridDim.x + (int)blockIdx.x; it < nit; it += NW * (int)gridDim.x) {
    const int q8 = (it >> 4) << 3, w = it & 15;
    while (S.jrow[j + 1] <= q8) ++j;
    const int r = q8 - S.jrow[j] + (lane & 7), cnt = S.jC[j], ntt = (cnt + 7) >> 3;
    const bool live = r < cnt;
    const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x + (size_t)(live ? (ent_tab(p, S)[S.jS[j] + r] >> 3) : 0) * HD + w * 256);
    uint4 v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int G = (lane >> 3) + 4 * i, o = 8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1);
      v[i] = live ? make_uint4(__ldg(xs32 + o), __ldg(xs32 + o + 32), __ldg(xs32 + o + 64), __ldg(xs32 + o + 96))
                  : make_uint4(0u, 0u, 0u, 0u);
    }
    uint4* d = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + ((w * ntt + ((q8 - S.jrow[j]) >> 3)) * 32) * 8 + lane;
#pragma unroll
    for (int i = 0; i < 8; ++i) d[32 * i] = v[i];
    __syncwarp();
    if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(mf_xr(p, S) + j), "r"(1) : "memory");
  }
}
#if MUSE_WGS_K != 2
struct WgsPend { int kind, u, slot, nst; };
#elif MUSE_WGS_WIDE
struct WgsPend { int kind : 4, u : 15, slot : 9, nst : 6; };
static_assert(JMAX * 32 <= 16384 && WGS_SLOTS <= 256 && MF_EXIT <= 256, "PK: WgsPend bit-field widths");
#else
struct WgsPend { int kind : 4, u : 13, slot : 9, nst : 6; };
static_assert(JMAX * 32 <= 4096 && WGS_SLOTS <= 256 && MF_EXIT <= 256, "PK: WgsPend bit-field widths");
#endif
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4,
                                             bool hn = false, uint32_t nwp = 0u) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
  if (!PB) {
    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
    const float gsc = reinterpret_cast<const float*>(S.lut)[j];
    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
    float v[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float gt = MUSE_WGS_BR(MUSE_WGS_BR(d4[h] * TWO62) * (gsc / TWO62)), up = MUSE_WGS_BR(MUSE_WGS_BR(d4[2 + h] * TWO62) * (gsc / TWO62));
      v[h] = SILU_DIV(MUSE_WGS_BR(gt), 1.f + __expf(-MUSE_WGS_BR(gt))) * MUSE_WGS_BR(up);
    }
    __nv_bfloat162 b = __floats2bfloat162_rn(v[0], v[1]);
    const uint32_t q = reinterpret_cast<uint32_t&>(b), rv = __shfl_xor_sync(0xffffffffu, q, 4);
    const int od = g & 1, tk = nt * 8 + 2 * t + od;
    if (tk < cnt)
      st_keep_f32(reinterpret_cast<float*>(xb - od + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8)),
                  __uint_as_float(od ? __byte_perm(rv, q, 0x7632) : __byte_perm(q, rv, 0x5410)));
  } else {
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
    const float gsc = reinterpret_cast<const float*>(S.lut)[JMAX + j];
    const float w0 = (hn ? __uint_as_float(nwp << 16) : __bfloat162float(__ldg(p.normw + n0))) * gsc,
                w1 = (hn ? __uint_as_float(nwp & 0xFFFF0000u) : __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), MUSE_WGS_BR(MUSE_WGS_BR(d4[h] * TWO62) * (gsc / TWO62)) * (w0 / gsc));
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), MUSE_WGS_BR(MUSE_WGS_BR(d4[2 + h] * TWO62) * (gsc / TWO62)) * (w1 / gsc));
#if MUSE_WGS_K == 0
      }
    }
    {
      float q0 = 0.f, q1 = 0.f;
      if (tok0 < cnt) { const float a = MUSE_WGS_BR(MUSE_WGS_BR(d4[0] * TWO62) * (gsc / TWO62)) * (w0 / gsc), b = MUSE_WGS_BR(MUSE_WGS_BR(d4[2] * TWO62) * (gsc / TWO62)) * (w1 / gsc); q0 = a * a + b * b; }
      if (tok0 + 1 < cnt) { const float a = MUSE_WGS_BR(MUSE_WGS_BR(d4[1] * TWO62) * (gsc / TWO62)) * (w0 / gsc), b = MUSE_WGS_BR(MUSE_WGS_BR(d4[3] * TWO62) * (gsc / TWO62)) * (w1 / gsc); q1 = a * a + b * b; }
#pragma unroll
      for (int o = 4; o < 32; o <<= 1) {
        q0 += __shfl_xor_sync(0xffffffffu, q0, o);
        q1 += __shfl_xor_sync(0xffffffffu, q1, o);
      }
      if (g == 0) {
        if (tok0 < cnt) p.sspart[(size_t)(jst + tok0) * 256 + r16] = q0;
        if (tok0 + 1 < cnt) p.sspart[(size_t)(jst + tok0 + 1) * 256 + r16] = q1;
#endif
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
  if (pd.kind == 4) {
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.mfl + MF_CE + pd.slot), "r"(1) : "memory");
    pd.kind = 0;
    return;
  }
  if (pd.kind == 1) {
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(mf_da(p, S) + j * 16 + (ub >> 1)), "r"(1) : "memory");
    pd.kind = 0;
    return;
  }
  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
  if constexpr (PB) {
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
  const uint32_t k16c = 16u + p.zero;
  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
  float d[WGS_NT][4];
  constexpr int GS = 2, FCI = 4;
  uint32_t af[2][GS][4];
  int prev = -1;
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * WGS_PIECE;
#if MUSE_WGS_K == 2
  static_assert(WGS_NS == WGS_NX, "MBAR1: one full barrier per slot for both rings (ws == xs)");
#endif
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    mbar_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u);
    const unsigned char* pc = pc0 + ws * UNIT_BYTES;
#if MUSE_WGS_K != 2
    mbar_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u);
#else
    (void)0   ;
#endif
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
          dq4w(q, r0, r1, r2, r3);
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
#if MUSE_WGS_K != 2
          if (prev >= 0) {
            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
            prev = -1;
          }
        }
        if (FIRST && ci == FCI && pd.kind) wgs_flush<PB>(p, S, pd);
#else
          if (!FIRST) {
            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
          }
        }
        if (FIRST && ci == FCI) {
          if (pd.kind) wgs_flush<PB>(p, S, pd);
          pd = WgsPend{0, 0, 0, 0};
        }
#endif
      }
    }
    prev = xs;
    ++seq;
  };
#define MUSE_WGS_EPFN 7
  uint32_t nwp = 0u;
  if constexpr (PB && NTT <= MUSE_WGS_EPFN) {
    if (slot < 0) {
      const int n0 = ((u & 15) * 16 + wg * 4 + wp) * 16 + g;
      nwp = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0)
            | ((uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0 + 8) << 16);
    }
  }
  stage(std::true_type{});
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
  wg_wait<0>();
  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
  if (slot >= 0) {
    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
    pd = WgsPend{(PB && s0 == 0) ? 3 : 2, u, slot, s1 - s0};
    return;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt], PB && NTT <= MUSE_WGS_EPFN, nwp);
  if (!PB) pd = WgsPend{1, u, -1, 0};
  else pd = WgsPend{4, u, (int)(mf_gen(S) * 32 + S.jE[j]), 0};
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
#define MUSE_WGS_WGSU 80
#define MUSE_WGS_WGSUB 140
__device__ __forceinline__ int wgs_unitc(int pb) { return pb ? MUSE_WGS_WGSUB : MUSE_WGS_WGSU; }
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]), U = (uint32_t)wgs_unitc(pb), cu = 16u * cs + U;
  const uint32_t r = x - (uint32_t)pre[lo], un = r / cu, rem = r - un * cu;
  const uint32_t st = rem < U ? 0u : min(15u, (rem - U) / cs);
  return (lo << (9 - pb)) + (int)(un * 16u + st);
}
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
  const int lane = threadIdx.x & 31;
  const int nj = S.njF + S.njS;
  const int G = gridDim.x, c = blockIdx.x;
  uint32_t carryA = 0, carryB = 0;
  for (int j0 = 0; j0 < nj; j0 += 32) {
    const int j = j0 + lane;
    uint32_t ia = 0, ib = 0;
    if (j < nj) {
      ia = ((uint32_t)wgs_cost(0, S.jC[j]) * 16u + MUSE_WGS_WGSU) << 5;
      ib = ((uint32_t)wgs_cost(1, S.jC[j]) * 16u + MUSE_WGS_WGSUB) << 4;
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
  else res = wgs_stage_at(S, nj, pbl, tot * (uint32_t)(c + kk) / (uint32_t)G);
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
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  const int tid = threadIdx.x;
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (tid >= NT) {
#if MUSE_WGS_K == 0
    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
#else
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(MXR_P));
    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else if (tid < NT + 64) wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else WS_JOIN();
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(MXR_C));
#endif
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  if (tid == 0) {
#if MUSE_WGS_K != 2
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
#else
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 2 : k < BX_F ? NW : k < BX_E ? 1 : NW);
#endif
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    S.preissued = 0;
    S.seq = 0;
    S.fseq = 0;
    S.preissuedB = 0;
    S.xbuf_ptr = xbuf;
#if MUSE_WGS_K == 0
    const int gen = atomicInc(reinterpret_cast<unsigned*>(p.mfl + MF_EXIT), 2u * gridDim.x - 1u) >= gridDim.x ? 1 : 0;
    S.gen = gen;
    S.ssp = (gen & 1) ? p.ss1 : p.ss;
#endif
  }
  for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
  if (tid < 8) S.hitm[tid] = 0;
  route(p, S);
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");
  {
    const int o = 1 - S.gen;
    for (int i = blockIdx.x * NT + tid; i < 32 + MF_XRS + JMAX * 16; i += gridDim.x * NT) {
      if (i < 32) p.mfl[MF_CE + o * 32 + i] = 0;
      else if (i < 32 + MF_XRS) p.mfl[MF_XR + o * MF_XRS + (i - 32)] = 0;
      else p.mfl[MF_DA + o * (JMAX * 16) + (i - 32 - MF_XRS)] = 0;
    }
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
  WS_JOIN();
  {
    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
    int seq = 0;
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
  }
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  {
#if MUSE_WGS_K == 0
    static_assert(NT == 512 && NW == 16, "B4FIN: 16 warps = 8 routes x 2 halves, 512 threads x 2 columns");
    float* red = reinterpret_cast<float*>(xbuf);
    const int lane = tid & 31, warp = WARP_IDX(tid);
    constexpr int SEG = 1024, NSEG = HD / SEG;
    for (int it = blockIdx.x; it < p.M * NSEG; it += gridDim.x) {
      const int tk = it / NSEG, col = (it % NSEG) * SEG + tid * 2;
#else
    static_assert(HD == NT * 8, "8 columns per thread");
    float* red = reinterpret_cast<float*>(xbuf);
    const int lane = tid & 31, warp = WARP_IDX(tid);
    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
#endif
      if (tid < 8) {
        if (S.pos[tk * 8 + tid] >= 0) {
          const int e = local_eid(p, S, tk * 8 + tid), tot = S.cnt[e];
          const int target = 64 * (tot > SK_T ? (tot + FT_T - 1) / FT_T : 1);
          const int* cp = p.mfl + MF_CE + S.gen * 32 + e;
          for (int n = 0; ld_acquire(cp) < target; ++n) {
            if (n == 4000000) __trap();
          }
        }
      }
      CTA_SYNC();
#if MUSE_WGS_K == 0
      float2 yv[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        const int q = S.pos[tk * 8 + sl];
        yv[sl] = q >= 0 ? __ldcg(reinterpret_cast<const float2*>(p.ybuf + (size_t)q * HD + col)) : make_float2(0.f, 0.f);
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
#else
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
#endif
      CTA_SYNC();
    }
  }
}
}

namespace sglang {
void wgs_moe_run(tvm::ffi::TensorView x, tvm::ffi::TensorView ids, tvm::ffi::TensorView tw, tvm::ffi::TensorView out,
                 tvm::ffi::TensorView wa, tvm::ffi::TensorView wb, tvm::ffi::TensorView gsa, tvm::ffi::TensorView gsb,
                 tvm::ffi::TensorView normw, tvm::ffi::TensorView si, tvm::ffi::TensorView sf, tvm::ffi::TensorView sx,
                 int64_t lo, int64_t nloc, int64_t grid, tvm::ffi::TensorView remap, tvm::ffi::TensorView hits,
                 tvm::ffi::TensorView rows) {
  using namespace muse_wgs;
  Params p = {};
  p.M = int(x.size(0)); p.lo = int(lo); p.nloc = int(nloc);
  host::RuntimeCheck(p.M >= 1 && p.M <= (MUSE_WGS_K == 0 ? 32 : MMAX), "wgs_moe: token count ", p.M);
  host::RuntimeCheck((reinterpret_cast<uintptr_t>(ids.data_ptr()) & 15) == 0, "wgs_moe: topk_ids must be 16 B aligned");
  p.wAs = static_cast<const unsigned char*>(wa.data_ptr()); p.wBs = static_cast<const unsigned char*>(wb.data_ptr());
  p.gsA = static_cast<const float*>(gsa.data_ptr()); p.gsB = static_cast<const float*>(gsb.data_ptr());
  p.normw = static_cast<const __nv_bfloat16*>(normw.data_ptr());
  p.x = static_cast<const __nv_bfloat16*>(x.data_ptr()); p.topk_ids = static_cast<const int*>(ids.data_ptr());
  p.topk_w = static_cast<const float*>(tw.data_ptr()); p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  int* ib = static_cast<int*>(si.data_ptr());
  p.ctr = ib; p.doneA = ib + 8; p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024); p.mfl = ib + 8 + 1024 + EMAX;
  p.xready = p.mfl + MF_XR; p.doneAs = p.mfl + MF_DA;
  p.ss = static_cast<float*>(sf.data_ptr()); p.ybuf = p.ss + EMAX;
  p.sspart = MUSE_WGS_K == 0 ? p.ybuf + (size_t)(EMAX - 64) * HD : nullptr;
  p.entg = MUSE_WGS_WIDE ? reinterpret_cast<short*>(p.mfl + MF_INTS) : nullptr;
  p.nexp = int(remap.size(0));
  host::RuntimeCheck(p.nexp <= 256 && hits.size(0) == remap.size(0), "wgs_moe: remap / hits of up to 256 experts");
  p.remap = p.nexp ? static_cast<const int*>(remap.data_ptr()) : nullptr;
  p.hits = p.nexp ? static_cast<int*>(hits.data_ptr()) : nullptr;
  p.nrows = rows.size(0) ? static_cast<const int*>(rows.data_ptr()) : nullptr;
  host::RuntimeCheck(si.size(0) >= 8 + 1024 + EMAX + MF_INTS + (MUSE_WGS_WIDE ? grid * EMAX / 2 : 0) &&
                         sf.size(0) >= (int64_t)EMAX + (int64_t)EMAX * HD + (int64_t)WGS_FIXF &&
                         sx.size(0) >= 2 * (int64_t)WGS_XROWS * HD,
                     "wgs_moe: scratch too small for ", MMAX, " tokens");
  p.xA = static_cast<__nv_bfloat16*>(sx.data_ptr()); p.xB = p.xA + (size_t)WGS_XROWS * HD; p.inter = p.xA;
  const size_t sm = ((sizeof(Smem) + 127) / 128) * 128 + (size_t)WGS_NS * UNIT_BYTES + (size_t)WGS_NX * WGS_XS;
  static bool attr = false;
  if (!attr) {
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(moe_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sm)));
    attr = true;
  }
  moe_fused<<<unsigned(grid), NTL, sm, host::LaunchKernel::resolve_device(x.device())>>>(p);
  host::RuntimeDeviceCheck(cudaGetLastError());
}
}

#else
namespace wgsx {

constexpr int PIECE = 9216, CODES = 8192, THREADS = 512;

__device__ __forceinline__ int kpinv(int k) {
  const int t = k >> 6, j = (k >> 4) & 3, lg = (k >> 2) & 3, i = k & 3;
  return 16 * (4 * lg + j) + ((i & 1) | (t << 1) | ((i >> 1) << 3));
}

template <bool A>
__device__ __forceinline__ void wgs_row(int n, int& rb, int& h, int& g) {
  if (A) {
    const int m = n & 4095, x = (m & ~255) | kpinv(m & 255);
    h = n >> 12; rb = x >> 3; g = x & 7;
  } else {
    rb = n >> 4; h = (n >> 3) & 1; g = n & 7;
  }
}

__device__ __forceinline__ int code_at(int rb, int h, int g, int k, int& R) {
  const int P = kpinv(k & 255);
  R = h + 2 * ((P >> 3) & 1);
  const int piece = (rb >> 4) * 4 + ((rb >> 2) & 3);
  const int word = ((((P >> 6) & 3) * 4 + (rb & 3)) * 32 + 4 * g + ((P >> 1) & 3)) * 4 + ((P >> 4) & 3);
  return piece * PIECE + word * 4;
}

__device__ __forceinline__ int scale_at(int rb, int h, int g, int G) {
  const int piece = (rb >> 4) * 4 + ((rb >> 2) & 3);
  return piece * PIECE + CODES + (rb & 3) * 256 + g * 32 + ((G >> 2) & 3) * 8 + (G & 3) * 2 + h;
}

__device__ __forceinline__ uint32_t place(uint32_t b, int R) {
  const uint32_t r = ((b & 7) << 6) | ((b & 8) << 12) | ((b & 0x70) << 18) | ((b & 0x80) << 24);
  if (R == 0) return r;
  if (R == 1) return __funnelshift_r(r, r, 10);
  if (R == 2) return __funnelshift_r(r, r, 13);
  return ((r >> 2) & 0x00100010u) | ((r >> 7) & 0x00030003u) | ((r >> 12) & 0x00080008u);
}

template <bool A>
struct Tile {
  static constexpr int ROWS = A ? 512 : 256, NUB = A ? 2 : 1, N = A ? 8192 : 4096;
  static constexpr int BYTES = NUB * 4 * PIECE;
  int e, b, S;
  __device__ Tile() : e(blockIdx.x >> 8), b((blockIdx.x >> 4) & 15), S(blockIdx.x & 15) {}
  __device__ int row(int i) const { return A ? (i >> 8) * 4096 + b * 256 + (i & 255) : b * 256 + i; }
  __device__ size_t wgs(int nub) const {
    return (size_t)e * (A ? 32 : 16) * 16 * 4 * PIECE + ((size_t)((NUB * b + nub) * 16 + S) * 4) * PIECE;
  }
};

template <bool A>
__global__ void __launch_bounds__(THREADS) pack(const uint8_t* codes, const uint8_t* scales, uint8_t* wgs) {
  extern __shared__ __align__(16) unsigned char sm[];
  const Tile<A> T;
  uint32_t* w = reinterpret_cast<uint32_t*>(sm);
  for (int i = threadIdx.x; i < T.BYTES / 4; i += THREADS) w[i] = 0;
  __syncthreads();
  for (int i = threadIdx.x; i < T.ROWS * 128; i += THREADS) {
    const int r = i >> 7, kb = i & 127, n = T.row(r);
    int rb, h, g, R;
    wgs_row<A>(n, rb, h, g);
    const int off = code_at(rb & (A ? 31 : 15), h, g, 2 * kb, R);
    const uint32_t b = codes[((size_t)T.e * T.N + n) * 2048 + T.S * 128 + kb];
    atomicOr(w + off / 4, place(b, R));
  }
  for (int i = threadIdx.x; i < T.ROWS * 16; i += THREADS) {
    const int r = i >> 4, G = i & 15, n = T.row(r);
    int rb, h, g;
    wgs_row<A>(n, rb, h, g);
    sm[scale_at(rb & (A ? 31 : 15), h, g, G)] = scales[((size_t)T.e * T.N + n) * 256 + T.S * 16 + G];
  }
  __syncthreads();
  for (int u = 0; u < T.NUB; ++u) {
    uint4* dst = reinterpret_cast<uint4*>(wgs + T.wgs(u));
    const uint4* src = reinterpret_cast<const uint4*>(sm + u * 4 * PIECE);
    for (int i = threadIdx.x; i < 4 * PIECE / 16; i += THREADS) dst[i] = src[i];
  }
}

}

namespace sglang {
void wgs_pack(tvm::ffi::TensorView codes, tvm::ffi::TensorView scales, tvm::ffi::TensorView out, int64_t a) {
  const auto c = static_cast<const uint8_t*>(codes.data_ptr());
  const auto s = static_cast<const uint8_t*>(scales.data_ptr());
  const auto o = static_cast<uint8_t*>(out.data_ptr());
  const auto st = host::LaunchKernel::resolve_device(codes.device());
  const int bytes = a ? wgsx::Tile<true>::BYTES : wgsx::Tile<false>::BYTES;
  const auto k = a ? wgsx::pack<true> : wgsx::pack<false>;
  host::RuntimeDeviceCheck(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  k<<<32 * 256, wgsx::THREADS, bytes, st>>>(c, s, o);
  host::RuntimeDeviceCheck(cudaGetLastError());
}
}

#endif
