#pragma once
#include "moe_common.cuh"
#ifndef MOE_WGK
#define MOE_WGK 0
#endif
#ifndef MOE_STAMP
#define MOE_STAMP 0
#endif
#ifndef MOE_WGPP
#define MOE_WGPP 0
#endif
#ifndef MOE_GMAJOR
#define MOE_GMAJOR 0
#endif
#ifndef MOE_M3
#define MOE_M3 0
#endif
#ifndef MOE_XCM
#define MOE_XCM 0
#endif
#if MOE_XCM && (!MOE_GMAJOR || MOE_M3 || MOE_UNI || MOE_X2PF || MOE_TW || MOE_STAMP || !MOE_DSS)
#error "MOE_XCM builds take MOE_GMAJOR and MOE_DSS and none of MOE_M3 / MOE_UNI / MOE_X2PF / MOE_TW / MOE_STAMP"
#endif
#ifndef MOE_BM
#define MOE_BM 0
#endif
#if MOE_BM && (!MOE_GMAJOR || MOE_XCM || MOE_M3 || MOE_UNI || MOE_X2PF || MOE_TW || MOE_STAMP || !MOE_DSS)
#error "MOE_BM builds take MOE_GMAJOR (its smem image) and MOE_DSS and none of MOE_XCM / M3 / UNI / X2PF / TW / STAMP"
#endif
#ifndef MOE_DYN
#define MOE_DYN 0
#endif
#if MOE_DYN && (!MOE_BM || MOE_M3 || MOE_UNI || MOE_X2PF || MOE_STAMP)
#error "MOE_DYN needs MOE_BM and none of MOE_M3 / MOE_UNI / MOE_X2PF / MOE_STAMP"
#endif
#ifndef MOE_EPF
#define MOE_EPF 0
#endif
#if MOE_UNI && (MOE_M3 || MOE_STAMP)
#error "MOE_UNI M2 builds: no MOE_M3 (fused kernel) and no MOE_STAMP (stamps are indexed by the GEMM template)"
#endif
#if MOE_M3 && !(MOE_WGK && MOE_WGPP)
#error "MOE_M3 requires MOE_WGK and MOE_WGPP"
#endif
#ifndef MOE_DIAG_LINKFAIL
#define MOE_DIAG_LINKFAIL 0
#endif
#if MOE_DIAG_LINKFAIL
extern "C" int okx_diag_dup_symbol() { return 1; }
#endif
namespace okx {
using namespace okc;
constexpr int XNCONS = 8;
constexpr int XNTHREADS = 32 * (XNCONS + 1);
constexpr int XNW = XNTHREADS / 32;
constexpr int DQN = 16;
#ifndef MOE_WGMIN
#define MOE_WGMIN 4
#endif
constexpr int WG_MIN = MOE_WGMIN;
constexpr long long GX_BYTES = 41943040LL * ((MCAP + 511) / 512);
constexpr int STAMP_CTAS = 32, STAMP_STAGES = 512, STAMP_WORDS = 6;
constexpr int WG_GSTRIDE = MOE_GMAJOR ? XNCONS * GRP : GRP;
__host__ __device__ constexpr int wwarp_stride(int kg) { return MOE_GMAJOR ? GRP : kg * GRP; }
__host__ __device__ constexpr bool xcm_stage(int nt) { return MOE_XCM != 0 && nt == 1; }
__host__ __device__ constexpr int wg_gstride_nt(int nt) { return xcm_stage(nt) ? GRP : WG_GSTRIDE; }
__host__ __device__ constexpr int wwarp_stride_nt(int nt, int kg) { return xcm_stage(nt) ? kg * GRP : wwarp_stride(kg); }
enum : int { ERR_GXWAIT = 6, ERR_GRIDBAR = 7, ERR_REGION = 8, ERR_G1BAR = 9 };
constexpr int BAR_CONS = 1, BAR_KS = 6;
constexpr int KS_SLOTS = 4;
__host__ __device__ constexpr int ntx_of(int tp) { return (tp + 7) >> 3; }
__host__ __device__ constexpr int kcx_of(int nt) { return nt == 1 ? 512 : nt <= 6 ? 256 : 128; }
__host__ __device__ constexpr bool wg_layout(int nt) { return MOE_WGK != 0 && nt >= WG_MIN; }
#ifndef MOE_NSX
#define MOE_NSX 0
#endif
__host__ __device__ constexpr int nsets_x(int nt) {
  if (MOE_NSX == 1) return nt == 1 ? 8 : nt == 2 ? 4 : nt == 3 ? 2 : 1;
  return nt >= 3 ? 1 : 4 / nt;
}
__host__ __device__ constexpr long long chunk_bytes(int tp) {
  return wg_layout(ntx_of(tp)) ? (long long)kcx_of(ntx_of(tp)) * 16 * ntx_of(tp)
                               : (long long)tp * (2 * kcx_of(ntx_of(tp)) + 16);
}
__host__ __device__ constexpr long long pass_bytes(int tp) { return chunk_bytes(tp) * (HID / kcx_of(ntx_of(tp))); }
__host__ __device__ constexpr long long region_bytes(int T) {
  return (long long)(T >> 7) * pass_bytes(PASS_CAP) + ((T & (PASS_CAP - 1)) ? pass_bytes(T & (PASS_CAP - 1)) : 0);
}
__host__ __device__ constexpr int stage_bytes_x(int nt) {
  return XNCONS * (kcx_of(nt) / 64) * GRP + (int)chunk_bytes(8 * nt);
}
__host__ __device__ constexpr bool stages_fit() {
  for (int nt = 1; nt <= 16; ++nt)
    if (stage_bytes_x(nt) > SLOT_BYTES) return false;
  return true;
}
static_assert(stages_fit(), "ring stage too large");
static_assert(PASS_CAP == 128, "pass bookkeeping assumes 128-token passes");
struct ParamsX {
  const __nv_bfloat16* x;
  const int* ids;
  const float* tw;
  __nv_bfloat16* out;
  const uint8_t* w13p;
  const uint8_t* w2p;
  const float* gs13;
  const float* gs2;
  const __nv_bfloat16* normw;
  uint8_t* xg;
  uint8_t* ig;
  float* z;
  float* ss;
  int* err;
  int* sync;
  unsigned* stamps;
  int M, local_start, local_count;
  int gmin;
  int ffin;
  int pf;
  unsigned short cost[16];
  int ks;
  int pplo, pphi;
  int gorder;
#if MOE_X2PF
  int x2pf;
#endif
#if MOE_ST1
  int pa;
#endif
#if MOE_TW
  int twarm;
#endif
#if MOE_TMW
  int tmw;
#endif
#if MOE_UNI
  int gemm;
#endif
#if MOE_XCM
  const uint8_t* w13c;
  const uint8_t* w2c;
#endif
};
struct __align__(128) SmemX {
  uint8_t ring[NST][SLOT_BYTES];
#if MOE_M3
  float red[XNCONS][KS_SLOTS][128];
#endif
  uint8_t lid[SLOTCAP];
  uint16_t lists[SLOTCAP];
  float stg[XNCONS][128];
  uint64_t full[NST];
  uint64_t empty[NST];
  long long rbase[MAXE];
  long long t0;
  Seg seg[MAXE];
#if MOE_M3
  Seg seg2[MAXE];
  int nseg2;
  int gen1;
#endif
#if MOE_EPF
  float esc[MAXE];
  __nv_bfloat16 enw[HID];
#endif
  int cnt[MAXE];
  int list_off[MAXE];
  int cost[17];
  int wrun[XNW][MAXE];
  int nseg;
  int nlocal;
  int need_gx;
  int abort_flag;
#if MOE_DYN
  int dq[DQN];
  int dn;
  int dtotal;
  int dord[MAXE];
  int dcum[MAXE];
#endif
#if MOE_X2PF
  Seg segp[MAXE];
  int nsegp;
#endif
};
static_assert(sizeof(SmemX) <= 227 * 1024, "shared memory budget");
template <int GEMM>
DEVI bool is_gemm2_x(const ParamsX& p) {
  (void)p;
#if MOE_UNI
  if constexpr (GEMM == 2) return p.gemm != 0;
  else
#endif
  return GEMM == 1;
}
DEVI uint32_t ld_acquire_gpu(const int* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEVI void fence_proxy_async_all() { asm volatile("fence.proxy.async;" ::: "memory"); }
DEVI void named_bar_sync(int id, int nthreads) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(nthreads) : "memory"); }
DEVI void named_bar_arrive(int id, int nthreads) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(nthreads) : "memory"); }
DEVI bool wait_counter(const int* cnt, int target, int* abort_s, int* err) {
  if ((int)ld_acquire_gpu(cnt) >= target) return true;
  const uint64_t t0 = global_ns();
  for (uint32_t n = 0;; ++n) {
    if ((int)ld_acquire_gpu(cnt) >= target) return true;
    if (is_aborted(abort_s)) return false;
    if ((long long)(global_ns() - t0) > WATCHDOG_NS || n > WATCHDOG_ITERS) { flag_error(abort_s, err, ERR_GXWAIT); return false; }
    __nanosleep(64);
  }
}
DEVI bool grid_barrier(int* cnt, int* gen, int* abort_s, int* err) {
  const int g0 = (int)ld_acquire_gpu(gen);
  __threadfence();
  if (atomicAdd(cnt, 1) == (int)gridDim.x - 1) {
    atomicExch(cnt, 0);
    __threadfence();
    atomicExch(gen, g0 + 1);
    return true;
  }
  const uint64_t t0 = global_ns();
  for (uint32_t n = 0;; ++n) {
    if ((int)ld_acquire_gpu(gen) != g0) return true;
    if ((long long)(global_ns() - t0) > WATCHDOG_NS || n > WATCHDOG_ITERS) { flag_error(abort_s, err, ERR_GRIDBAR); return false; }
    __nanosleep(64);
  }
}
#if MOE_M3
DEVI void split_arrive(int* cnt, int* gen, int g0) {
  __threadfence();
  if (atomicAdd(cnt, 1) == (int)gridDim.x - 1) {
    atomicExch(cnt, 0);
    __threadfence();
    atomicExch(gen, g0 + 1);
  }
}
DEVI bool split_wait(const int* gen, int g0, int* abort_s, int* err) {
  if ((int)ld_acquire_gpu(gen) != g0) return true;
  const uint64_t t0 = global_ns();
  for (uint32_t n = 0;; ++n) {
    if ((int)ld_acquire_gpu(gen) != g0) return true;
    if (is_aborted(abort_s)) return false;
    if ((long long)(global_ns() - t0) > WATCHDOG_NS || n > WATCHDOG_ITERS) { flag_error(abort_s, err, ERR_G1BAR); return false; }
    __nanosleep(64);
  }
}
#endif
#if MOE_STAMP
#define XSTAMP(cond, gemm, it, word, val)                                                                        \
  do {                                                                                                           \
    if ((cond) && p.stamps != nullptr && blockIdx.x < (unsigned)STAMP_CTAS && (it) < (uint32_t)STAMP_STAGES)     \
      p.stamps[(((size_t)(gemm) * STAMP_CTAS + blockIdx.x) * STAMP_STAGES + (it)) * STAMP_WORDS + (word)] = (val); \
  } while (0)
#define XNOW() ((unsigned)(clock64() - s.t0))
#else
#define XSTAMP(cond, gemm, it, word, val) do { } while (0)
#define XNOW() 0u
#endif
#if MOE_WGK
DEVI uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)(lbo >> 4) << 16) | ((uint64_t)(sbo >> 4) << 32);
}
DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
DEVI void wgmma_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
template <int NT>
DEVI void wg_fence_acc(float (&d)[NT][4]) {
#pragma unroll
  for (int j = 0; j < NT; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) asm volatile("" : "+f"(d[j][i]) :: "memory");
}
template <int KG>
DEVI void wg_fence_a(uint32_t (&a)[KG][4][4]) {
#pragma unroll
  for (int g = 0; g < KG; ++g)
#pragma unroll
    for (int w = 0; w < 4; ++w)
#pragma unroll
      for (int i = 0; i < 4; ++i) asm volatile("" : "+r"(a[g][w][i]) :: "memory");
}
template <int N>
DEVI void wgmma_tile(float (&d)[N / 8][4], const uint32_t (&a)[4], uint64_t desc);
template <>
DEVI void wgmma_tile<16>(float (&d)[2][4], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
template <>
DEVI void wgmma_tile<24>(float (&d)[3][4], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %17, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
template <>
DEVI void wgmma_tile<32>(float (&d)[4][4], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
template <>
DEVI void wgmma_tile<40>(float (&d)[5][4], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %25, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
template <>
DEVI void wgmma_tile<48>(float (&d)[6][4], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %29, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
template <>
DEVI void wgmma_tile<56>(float (&d)[7][4], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %33, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
        "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
template <>
DEVI void wgmma_tile<64>(float (&d)[8][4], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
        "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
template <>
DEVI void wgmma_tile<72>(float (&d)[9][4], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1, 0;\n}\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
        "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
template <>
DEVI void wgmma_tile<80>(float (&d)[10][4], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %45, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, {%40, %41, %42, %43}, %44, p, 1, 1, 0;\n}\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
        "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
template <>
DEVI void wgmma_tile<88>(float (&d)[11][4], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %49, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43}, {%44, %45, %46, %47}, %48, p, 1, 1, 0;\n}\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
        "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]),
        "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
template <>
DEVI void wgmma_tile<96>(float (&d)[12][4], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
        "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]),
        "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
template <>
DEVI void wgmma_tile<104>(float (&d)[13][4], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %57, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n104k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51}, {%52, %53, %54, %55}, %56, p, 1, 1, 0;\n}\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
        "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]),
        "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]), "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
template <>
DEVI void wgmma_tile<112>(float (&d)[14][4], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %61, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55}, {%56, %57, %58, %59}, %60, p, 1, 1, 0;\n}\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
        "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]),
        "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]), "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]), "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
template <>
DEVI void wgmma_tile<120>(float (&d)[15][4], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %65, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n120k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59}, {%60, %61, %62, %63}, %64, p, 1, 1, 0;\n}\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
        "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]),
        "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]), "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]), "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]), "+f"(d[14][0]), "+f"(d[14][1]), "+f"(d[14][2]),
        "+f"(d[14][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
template <>
DEVI void wgmma_tile<128>(float (&d)[16][4], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, "
        "%50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
      : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
        "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]),
        "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]), "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]), "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]), "+f"(d[14][0]), "+f"(d[14][1]), "+f"(d[14][2]),
        "+f"(d[14][3]), "+f"(d[15][0]), "+f"(d[15][1]), "+f"(d[15][2]), "+f"(d[15][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
#endif
DEVI long long tile_cost_x(int T, const SmemX& s) {
  long long c = 0;
  for (int p0 = 0; p0 < T; p0 += PASS_CAP) c += s.cost[ntx_of((T - p0) < PASS_CAP ? (T - p0) : PASS_CAP)];
  return c;
}
DEVI void compute_segments_x(SmemX& s, const ParamsX& p, int tiles, Seg* seg, int* nseg) {
  const int lane = threadIdx.x & 31;
#if MOE_BM
  const long long c = lane < p.local_count ? (long long)XNCONS * tile_cost_x(s.cnt[lane], s) : 0;
  const int units = tiles / XNCONS;
#else
  const long long c = lane < p.local_count ? tile_cost_x(s.cnt[lane], s) : 0;
  const int units = tiles;
#endif
  const long long mine = c * units;
  long long incl = mine;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const long long v = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += v;
  }
  const long long total = __shfl_sync(0xffffffffu, incl, 31), pre = incl - mine;
  const long long lo = total * (long long)blockIdx.x / (long long)gridDim.x;
  const long long hi = total * (long long)(blockIdx.x + 1) / (long long)gridDim.x;
#if MOE_BM
  const int i0 = XNCONS * first_tile_at_or_after(lo, pre, c, units), i1 = XNCONS * first_tile_at_or_after(hi, pre, c, units);
#else
  const int i0 = first_tile_at_or_after(lo, pre, c, tiles), i1 = first_tile_at_or_after(hi, pre, c, tiles);
#endif
  const bool has = c > 0 && i1 > i0;
  const unsigned m = __ballot_sync(0xffffffffu, has);
  if (has) seg[__popc(m & ((1u << lane) - 1u))] = Seg{lane, i0, i1};
  if (lane == 0) *nseg = __popc(m);
}
#if MOE_DYN
DEVI void compute_dyn_x(SmemX& s, const ParamsX& p, int tiles) {
  const int lane = threadIdx.x & 31;
  const long long c = lane < p.local_count ? tile_cost_x(s.cnt[lane], s) : 0;
  int rank = 0;
  for (int i = 0; i < 32; ++i) {
    const long long ci = __shfl_sync(0xffffffffu, c, i);
    rank += (ci > c || (ci == c && i < lane)) ? 1 : 0;
  }
  s.dord[rank] = lane;
  __syncwarp();
  const int e = s.dord[lane];
  const int blocks = (e < p.local_count && s.cnt[e] > 0) ? tiles / XNCONS : 0;
  int incl = blocks;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += v;
  }
  s.dcum[lane] = incl;
  if (lane == 31) s.dtotal = incl;
}
#endif
template <int GEMM>
DEVI void routing_x(SmemX& s, const ParamsX& p) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid < 16) s.cost[tid + 1] = p.cost[tid];
  for (int i = tid; i < XNW * MAXE; i += XNTHREADS) (&s.wrun[0][0])[i] = 0;
  if (tid == 0) {
    s.abort_flag = 0;
    s.nseg = 0;
#if MOE_DYN
    s.dn = 0;
    s.dtotal = 0;
#endif
    for (int i = 0; i < NST; ++i) { mbar_init(&s.full[i], 1u); mbar_init(&s.empty[i], (uint32_t)XNCONS); }
    fence_barrier_init();
    fence_proxy_async_smem();
  }
#if MOE_EPF
  for (int i = tid; i < MAXE; i += XNTHREADS) s.esc[i] = i < p.local_count ? __ldg((GEMM == 0 ? p.gs13 : p.gs2) + p.local_start + i) * 128.0f : 0.0f;
  if constexpr (GEMM == 1) {
    for (int i = tid; i < HID; i += XNTHREADS) s.enw[i] = p.normw[i];
  }
#endif
  const int n = p.M * 8;
  for (int i = tid; i < n; i += XNTHREADS) {
    const unsigned e = (unsigned)(__ldg(p.ids + i) - p.local_start);
    s.lid[i] = e < (unsigned)p.local_count ? (uint8_t)e : (uint8_t)0xFF;
  }
#if !MOE_DSS
  if constexpr (GEMM == 0) {
    for (int i = (int)blockIdx.x * XNTHREADS + tid; i < n; i += (int)gridDim.x * XNTHREADS) p.ss[i] = 0.0f;
  }
#endif
  __syncthreads();
  const int nch = (n + 31) >> 5, c_lo = warp * nch / XNW, c_hi = (warp + 1) * nch / XNW;
  int* run = s.wrun[warp];
  for (int c = c_lo; c < c_hi; ++c) {
    const int i = c * 32 + lane;
    const int v = i < n ? (int)s.lid[i] : 0xFF;
    const unsigned peers = __match_any_sync(0xffffffffu, v);
    if (v != 0xFF && lane == __ffs((int)peers) - 1) run[v] += __popc(peers);
    __syncwarp();
  }
  __syncthreads();
  if (tid < 32) {
    int tot = 0;
    for (int w = 0; w < XNW; ++w) {
      const int c = s.wrun[w][lane];
      s.wrun[w][lane] = tot;
      tot += c;
    }
    s.cnt[lane] = tot;
#if MOE_TW
    if (p.twarm) {
      constexpr size_t EB = (size_t)(GEMM == 0 ? 512 : 256) * GROUPS * GRP;
      if (lane < p.local_count && tot > 0)
        touch_pages((GEMM == 0 ? p.w13p : p.w2p) + (size_t)(p.local_start + lane) * EB, EB);
      if (GEMM == 0 && lane == 0) touch_pages(reinterpret_cast<const uint8_t*>(p.x), (size_t)p.M * HID * 2);
    }
#endif
    int incl = tot;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    s.list_off[lane] = incl - tot;
    if (lane == 31) s.nlocal = incl;
    const long long rb = region_bytes(tot);
    long long rinc = rb;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const long long v = __shfl_up_sync(0xffffffffu, rinc, o);
      if (lane >= o) rinc += v;
    }
    s.rbase[lane] = rinc - rb;
#if MOE_CHECK
    if (lane == 31 && rinc > GX_BYTES) flag_error(&s.abort_flag, p.err, ERR_REGION);
#endif
    const int first_tp = tot < PASS_CAP ? tot : PASS_CAP;
    const unsigned need = __ballot_sync(0xffffffffu, tot > 0 && first_tp >= p.gmin);
    if (lane == 0) s.need_gx = need != 0u ? 1 : 0;
    __syncwarp();
#if MOE_DYN
    compute_dyn_x(s, p, is_gemm2_x<GEMM>(p) ? 256 : 512);
#else
    compute_segments_x(s, p, is_gemm2_x<GEMM>(p) ? 256 : 512, s.seg, &s.nseg);
#endif
  }
  __syncthreads();
  for (int c = c_lo; c < c_hi; ++c) {
    const int i = c * 32 + lane;
    const int v = i < n ? (int)s.lid[i] : 0xFF;
    const unsigned peers = __match_any_sync(0xffffffffu, v);
    const int r = v != 0xFF ? run[v] + __popc(peers & ((1u << lane) - 1u)) : 0;
    __syncwarp();
    if (v != 0xFF) {
      s.lists[s.list_off[v] + r] = (uint16_t)i;
      if (lane == __ffs((int)peers) - 1) run[v] += __popc(peers);
    }
    __syncwarp();
  }
  __syncthreads();
}
template <class F>
DEVI void for_each_unit_x(const SmemX& s, const Seg* segs, int nseg, int lastg, F&& f) {
  for (int ph = 0; ph < (lastg > 0 ? 2 : 1); ++ph) {
    for (int si = 0; si < nseg; ++si) {
      const Seg sg = segs[si];
      const int T = s.cnt[sg.e], n = sg.i1 - sg.i0, nb = (n + XNCONS - 1) / XNCONS;
      if (lastg > 0 && ((T < PASS_CAP ? T : PASS_CAP) >= lastg) != (ph == 1)) continue;
      for (int b = 0; b < nb; ++b) {
        const int t0 = sg.i0 + (n * b) / nb, t1 = sg.i0 + (n * (b + 1)) / nb;
        for (int p0 = 0; p0 < T; p0 += PASS_CAP) {
          const int tp = (T - p0) < PASS_CAP ? (T - p0) : PASS_CAP;
          const Unit u{sg.e, t0, t1 - t0, p0, tp, (p0 + PASS_CAP >= T) ? 1 : 0};
          if (!f(u)) return;
        }
      }
    }
  }
}
#if MOE_DYN
DEVI int ld_vol(const int* q) { return *reinterpret_cast<const volatile int*>(q); }
DEVI void dyn_decode(const SmemX& s, int blk, int& e, int& j) {
  int r = 0;
  while (r < 31 && s.dcum[r] <= blk) ++r;
  e = s.dord[r];
  j = blk - (r ? s.dcum[r - 1] : 0);
}
template <class F>
DEVI bool dyn_block_units(const SmemX& s, int blk, F&& f) {
  int e, j;
  dyn_decode(s, blk, e, j);
  const int T = s.cnt[e];
  for (int p0 = 0; p0 < T; p0 += PASS_CAP) {
    const int tp = (T - p0) < PASS_CAP ? (T - p0) : PASS_CAP;
    const Unit u{e, XNCONS * j, XNCONS, p0, tp, (p0 + PASS_CAP >= T) ? 1 : 0};
    if (!f(u)) return false;
  }
  return true;
}
template <int GEMM, class F>
DEVI void for_each_unit_dyn_prod(SmemX& s, const ParamsX& p, int lane, F&& f) {
  for (int k = 0;; ++k) {
    int blk;
    if (k < ld_vol(&s.dn)) {
      blk = ld_vol(&s.dq[k & (DQN - 1)]);
    } else {
      int mine = 0;
      if (lane == 0) {
        const int idx = k == 0 ? (int)blockIdx.x : (int)gridDim.x + atomicAdd(p.sync + 5 + GEMM, 1);
        mine = idx < s.dtotal ? idx : -1;
        s.dq[k & (DQN - 1)] = mine;
        __threadfence_block();
        *reinterpret_cast<volatile int*>(&s.dn) = k + 1;
      }
      blk = __shfl_sync(0xffffffffu, mine, 0);
    }
    if (blk < 0) return;
    if (!dyn_block_units(s, blk, f)) return;
  }
}
template <int GEMM, class F>
DEVI void for_each_unit_dyn_cons(SmemX& s, const ParamsX& p, F&& f) {
  for (int k = 0;; ++k) {
    if (ld_vol(&s.dn) <= k) {
      const uint64_t t0 = global_ns();
      while (ld_vol(&s.dn) <= k) {
        if (is_aborted(&s.abort_flag)) return;
        if ((long long)(global_ns() - t0) > WATCHDOG_NS) { flag_error(&s.abort_flag, p.err, ERR_EMPTY); return; }
        __nanosleep(32);
      }
    }
    __threadfence_block();
    const int blk = ld_vol(&s.dq[k & (DQN - 1)]);
    if (blk < 0) return;
    if (!dyn_block_units(s, blk, f)) return;
  }
}
#endif
template <int GEMM, class F>
DEVI void run_units_p(SmemX& s, const ParamsX& p, int lane, const Seg* segs, int nseg, int lastg, F&& f) {
#if MOE_DYN
  (void)segs; (void)nseg; (void)lastg;
  for_each_unit_dyn_prod<GEMM>(s, p, lane, f);
#else
  (void)p; (void)lane;
  for_each_unit_x(s, segs, nseg, lastg, f);
#endif
}
template <int GEMM, class F>
DEVI void run_units_c(SmemX& s, const ParamsX& p, const Seg* segs, int nseg, int lastg, F&& f) {
#if MOE_DYN
  (void)segs; (void)nseg; (void)lastg;
  for_each_unit_dyn_cons<GEMM>(s, p, f);
#else
  (void)p;
  for_each_unit_x(s, segs, nseg, lastg, f);
#endif
}
template <int GEMM>
DEVI int unit_lastg(const ParamsX& p) {
#if MOE_M3
  return GEMM == 0 && p.gorder ? p.gmin : 0;
#else
  (void)p;
  return 0;
#endif
}
DEVI long long pass_base(const SmemX& s, int e, int p0) { return s.rbase[e] + (long long)(p0 >> 7) * pass_bytes(PASS_CAP); }
DEVI void store_wg_group(uint8_t* cb, int gl, int N, int n, const uint4 (&v)[8]) {
  uint32_t w[32];
#pragma unroll
  for (int i = 0; i < 8; ++i) { w[4 * i] = v[i].x; w[4 * i + 1] = v[i].y; w[4 * i + 2] = v[i].z; w[4 * i + 3] = v[i].w; }
#pragma unroll
  for (int s4 = 0; s4 < 4; ++s4)
#pragma unroll
    for (int c = 0; c < 2; ++c)
      *reinterpret_cast<uint4*>(cb + (long long)((gl * 4 + s4) * 2 + c) * 16 * N + n * 16) =
          make_uint4(w[2 * s4 + c], w[8 + 2 * s4 + c], w[16 + 2 * s4 + c], w[24 + 2 * s4 + c]);
}
DEVI void gather_share(const SmemX& s, const ParamsX& p, int ctid) {
  const int L = s.nlocal;
  const int q0 = (int)((long long)L * blockIdx.x / gridDim.x), q1 = (int)((long long)L * (blockIdx.x + 1) / gridDim.x);
  for (int item = q0 * 64 + ctid; item < q1 * 64; item += 32 * XNCONS) {
    const int q = item >> 6, G = item & 63;
    const int slot = s.lists[q], e = s.lid[slot];
    const int r = q - s.list_off[e], p0 = r & ~(PASS_CAP - 1), n = r & (PASS_CAP - 1);
    const int T = s.cnt[e], tp = (T - p0) < PASS_CAP ? (T - p0) : PASS_CAP;
    if (tp < p.gmin) continue;
    const int nt = ntx_of(tp), kc = kcx_of(nt);
    const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)(slot >> 3) * HID + 64 * G);
    uint4 v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = __ldg(src + i);
    uint8_t* cb = p.xg + pass_base(s, e, p0) + (long long)((64 * G) / kc) * chunk_bytes(tp);
    const int gl = ((64 * G) % kc) >> 6;
    if (wg_layout(nt)) {
      store_wg_group(cb, gl, 8 * nt, n, v);
    } else {
      uint4* dst = reinterpret_cast<uint4*>(cb + (long long)n * (2 * kc + 16) + gl * 128);
#pragma unroll
      for (int i = 0; i < 8; ++i) dst[i] = v[i];
    }
  }
}
template <int GEMM, int DEP>
DEVI bool produce_x(SmemX& s, const ParamsX& p, int lane, const Seg* segs, int nseg, uint32_t& it_io, uint32_t& issued) {
  const bool g2 = is_gemm2_x<GEMM>(p);
  const int TILES_E = g2 ? 256 : 512;
  const uint8_t* __restrict__ wbase = g2 ? p.w2p : p.w13p;
  const uint8_t* __restrict__ gbuf = g2 ? p.ig : p.xg;
  const int lastg = unit_lastg<GEMM>(p);
  auto gathered = [&](const Unit& u) { return g2 || u.tp >= p.gmin; };
  auto issue_w = [&](const Unit& u, int k0, int slot, uint32_t it) {
    const int nt = ntx_of(u.tp), kc = kcx_of(nt), wbytes = (kc / 64) * GRP;
    const int bbytes = gathered(u) ? (int)chunk_bytes(u.tp) : u.tp * kc * 2;
#if MOE_CHECK
    if (lane == 0 && !(u.nt >= 1 && u.nt <= XNCONS && u.t0 >= 0 && u.t0 + u.nt <= TILES_E))
      flag_error(&s.abort_flag, p.err, ERR_TILE);
#if MOE_BM
    if (lane == 0 && (u.nt != XNCONS || (u.t0 % XNCONS) != 0)) flag_error(&s.abort_flag, p.err, ERR_TILE);
#endif
#endif
    if (lane == 0) mbar_expect_tx(&s.full[slot], (uint32_t)(u.nt * wbytes + bbytes));
    __syncwarp();
#if MOE_BM
    if (lane == 0) {
      const size_t blk = (size_t)(p.local_start + u.e) * (size_t)(TILES_E / XNCONS) + (size_t)(u.t0 / XNCONS);
      const uint8_t* src = wbase + ((blk * GROUPS + (size_t)(k0 / 64)) * XNCONS) * GRP;
      if (u.last_pass) bulk_g2s(s.ring[slot], src, (uint32_t)(u.nt * wbytes), &s.full[slot], EVICT_FIRST);
      else bulk_g2s_normal(s.ring[slot], src, (uint32_t)(u.nt * wbytes), &s.full[slot]);
    }
#else
#if MOE_XCM
    if (xcm_stage(nt)) {
      if (lane == 0) {
        const size_t chunk = (size_t)(p.local_start + u.e) * (HID / 512) + (size_t)(k0 >> 9);
        const uint8_t* src = (g2 ? p.w2c : p.w13c) + (chunk * (size_t)TILES_E + (size_t)u.t0) * 8 * GRP;
        if (u.last_pass) bulk_g2s(s.ring[slot], src, (uint32_t)(u.nt * wbytes), &s.full[slot], EVICT_FIRST);
        else bulk_g2s_normal(s.ring[slot], src, (uint32_t)(u.nt * wbytes), &s.full[slot]);
      }
    } else
#endif
#if MOE_GMAJOR
    if (lane < kc / 64) {
      const size_t grp = (size_t)(p.local_start + u.e) * GROUPS + (size_t)(k0 / 64 + lane);
      const uint8_t* src = wbase + (grp * TILES_E + (size_t)u.t0) * GRP;
      uint8_t* dst = s.ring[slot] + lane * XNCONS * GRP;
      if (u.last_pass) bulk_g2s(dst, src, (uint32_t)(u.nt * GRP), &s.full[slot], EVICT_FIRST);
      else bulk_g2s_normal(dst, src, (uint32_t)(u.nt * GRP), &s.full[slot]);
    }
    (void)wbytes;
#else
    if (lane < u.nt) {
      const int tl = (u.t0 + lane) < TILES_E ? (u.t0 + lane) : (TILES_E - 1);
      const size_t tile = (size_t)(p.local_start + u.e) * TILES_E + (size_t)tl;
      uint8_t* dst = s.ring[slot] + lane * wbytes;
      const uint8_t* src = wbase + (tile * GROUPS + (size_t)(k0 / 64)) * GRP;
      if (u.last_pass) bulk_g2s(dst, src, (uint32_t)wbytes, &s.full[slot], EVICT_FIRST);
      else bulk_g2s_normal(dst, src, (uint32_t)wbytes, &s.full[slot]);
      if (p.pf > 0 && kc < 512) {
        const int ns = HID / kc, j = k0 / kc, kg = kc / 64;
        if ((j & 3) == 0) {
          const int a0 = j + p.pf, a1 = (a0 + 4) < ns ? (a0 + 4) : ns;
          if (a0 < a1)
            prefetch_l2_bulk(wbase + (tile * GROUPS + (size_t)(a0 * kg)) * GRP, (uint32_t)((a1 - a0) * kg * GRP));
        }
        if (j == 0) {
          const int c1 = p.pf < ns ? p.pf : ns;
          if (NST < c1)
            prefetch_l2_bulk(wbase + (tile * GROUPS + (size_t)(NST * kg)) * GRP, (uint32_t)((c1 - NST) * kg * GRP));
        }
      }
    }
#endif
#endif
    XSTAMP(lane == 0, GEMM, it, 0, XNOW());
    XSTAMP(lane == 0, GEMM, it, 5, (unsigned)(nt | (gathered(u) ? 32 : 0) | (wg_layout(nt) ? 64 : 0)));
  };
  bool b_ready = false;
  auto wait_dep = [&]() -> bool {
    if constexpr (DEP == 1) {
      griddep_wait();
      return true;
    } else {
      if (DEP == 3 && g2) {
        griddep_wait();
        return true;
      }
      int ok = 1;
#if MOE_M3
      if constexpr (DEP == 2) {
        if (lane == 0) ok = split_wait(p.sync + 4, s.gen1, &s.abort_flag, p.err) ? 1 : 0;
      } else
#endif
      {
        if (lane == 0) ok = wait_counter(p.sync, (int)gridDim.x, &s.abort_flag, p.err) ? 1 : 0;
      }
      ok = __shfl_sync(0xffffffffu, ok, 0);
      fence_proxy_async_all();
      return ok != 0;
    }
  };
  auto issue_b = [&](const Unit& u, int k0, int slot, uint32_t it) -> bool {
    const int nt = ntx_of(u.tp), kc = kcx_of(nt), kg = kc / 64;
    uint8_t* bt = s.ring[slot] + XNCONS * kg * GRP;
    if (gathered(u)) {
      if (!b_ready) {
        if (!wait_dep()) return false;
        b_ready = true;
      }
      const long long cb = chunk_bytes(u.tp);
      const long long off = pass_base(s, u.e, u.p0) + (long long)(k0 / kc) * cb;
#if MOE_CHECK
      if (lane == 0 && !(off >= 0 && off + cb <= GX_BYTES)) flag_error(&s.abort_flag, p.err, ERR_REGION);
#endif
      if (lane == 0) bulk_g2s_normal(bt, gbuf + off, (uint32_t)cb, &s.full[slot]);
    } else if (lane < u.tp) {
      const int slot_id = s.lists[s.list_off[u.e] + u.p0 + lane];
      bulk_g2s_normal(bt + lane * (2 * kc + 16), p.x + (size_t)(slot_id >> 3) * HID + k0, (uint32_t)(kc * 2), &s.full[slot]);
    }
    XSTAMP(lane == 0, GEMM, it, 1, XNOW());
    return true;
  };
  auto wait_slot = [&](uint32_t it) -> bool {
    const uint32_t par = ((it / NST) & 1u) ^ 1u;
    return __all_sync(0xffffffffu, wait_bounded(&s.empty[it % NST], par, &s.abort_flag, p.err, ERR_EMPTY));
  };
  const uint32_t it0 = it_io;
  uint32_t it = it0;
  bool ok = true;
#if MOE_ST1
  const uint32_t PA = (p.pa > 0 && p.pa < NST) ? (uint32_t)p.pa : (uint32_t)NST;
#else
  constexpr uint32_t PA = (uint32_t)NST;
#endif
  auto unitsA = [&](const Unit& u) -> bool {
    const int kc = kcx_of(ntx_of(u.tp));
    for (int k0 = 0; k0 < HID && it < it0 + PA; k0 += kc, ++it) {
      if (it >= (uint32_t)NST && !wait_slot(it)) { ok = false; return false; }
      issue_w(u, k0, (int)(it % NST), it);
      if (!gathered(u)) issue_b(u, k0, (int)(it % NST), it);
    }
    return it < it0 + PA;
  };
  run_units_p<GEMM>(s, p, lane, segs, nseg, lastg, unitsA);
  issued = it;
  if (!ok) { it_io = it; return false; }
  it = it0;
  auto unitsB = [&](const Unit& u) -> bool {
    const int kc = kcx_of(ntx_of(u.tp));
    for (int k0 = 0; k0 < HID; k0 += kc, ++it) {
      const int slot = (int)(it % NST);
      if (it >= it0 + (uint32_t)NST) {
        if (!wait_slot(it)) { ok = false; return false; }
        issue_w(u, k0, slot, it);
        issued = it + 1;
        if (!issue_b(u, k0, slot, it)) { ok = false; return false; }
      } else if (it >= it0 + PA) {
        if (it >= (uint32_t)NST && !wait_slot(it)) { ok = false; return false; }
        issue_w(u, k0, slot, it);
        issued = it + 1;
        if (!issue_b(u, k0, slot, it)) { ok = false; return false; }
      } else if (gathered(u)) {
        if (!issue_b(u, k0, slot, it)) { ok = false; return false; }
      }
    }
    return true;
  };
  run_units_p<GEMM>(s, p, lane, segs, nseg, lastg, unitsB);
  it_io = it;
  return ok;
}
#if MOE_X2PF
DEVI void x2_prefetch(SmemX& s, const ParamsX& p, int lane) {
  compute_segments_x(s, p, 256, s.segp, &s.nsegp);
  __syncwarp();
  int left = p.x2pf;
  for_each_unit_x(s, s.segp, s.nsegp, 0, [&](const Unit& u) -> bool {
    const int nt = ntx_of(u.tp), kc = kcx_of(nt), kg = kc / 64, ns = HID / kc;
    if (u.p0 == 0) {
      const int st_n = left < ns ? left : ns;
#if MOE_GMAJOR
      for (int g = lane; g < st_n * kg; g += 32) {
        const size_t grp = (size_t)(p.local_start + u.e) * GROUPS + (size_t)g;
        prefetch_l2_bulk(p.w2p + (grp * 256 + (size_t)u.t0) * GRP, (uint32_t)(u.nt * GRP));
      }
#else
      if (lane < u.nt) {
        const size_t tile = (size_t)(p.local_start + u.e) * 256 + (size_t)(u.t0 + lane);
        prefetch_l2_bulk(p.w2p + tile * GROUPS * GRP, (uint32_t)(st_n * kg * GRP));
      }
#endif
    }
    left -= ns;
    return left > 0;
  });
}
#endif
template <int GEMM>
DEVI void producer_x(SmemX& s, const ParamsX& p, int lane) {
  uint32_t it = 0, issued = 0;
  const bool ok = produce_x<GEMM, GEMM == 0 ? 0 : GEMM == 1 ? 1 : 3>(s, p, lane, s.seg, s.nseg, it, issued);
#if MOE_X2PF
  if constexpr (GEMM == 0) {
    if (ok && p.x2pf > 0 && !is_aborted(&s.abort_flag)) x2_prefetch(s, p, lane);
  }
#else
  (void)ok;
#endif
  drain_issued(s.full, issued > it ? issued : it);
}
template <int NT, int KG>
DEVI void consume_stage_x(const uint8_t* __restrict__ wst, const uint8_t* __restrict__ bst,
                          float (&acc)[nsets_x(NT) * NT][4], int lane) {
  constexpr int NS = nsets_x(NT);
  constexpr int JB = NT < 4 ? NT : 4;
  constexpr int STRIDE = KG * 128 + 16;
  const int g = lane >> 2, t = lane & 3;
  const uint8_t* bthr = bst + g * STRIDE + t * 32;
#if defined(MOE_UNRN) && MOE_UNRN == 8
#pragma unroll 8
#elif defined(MOE_UNRN) && MOE_UNRN == 2
#pragma unroll 2
#elif defined(MOE_UNRN) && MOE_UNRN == 1
#pragma unroll 1
#elif MOE_UNR4
#pragma unroll 4
#else
#pragma unroll 2
#endif
  for (int gg = 0; gg < KG; ++gg) {
    const uint8_t* wg = wst + gg * wg_gstride_nt(NT);
    const uint4 q = *reinterpret_cast<const uint4*>(wg + lane * 16);
    const uint32_t sc = *reinterpret_cast<const uint16_t*>(wg + 512 + t * 16 + g * 2);
    const uint32_t s_g = scale_bcast(sc, 0x4040u), s_g8 = scale_bcast(sc, 0x4141u);
    uint32_t a[4][4];
    decode_group<false>(q, s_g, s_g8, a);
#pragma unroll
    for (int j0 = 0; j0 < NT; j0 += JB) {
      uint4 b[JB][2];
#pragma unroll
      for (int jj = 0; jj < JB; ++jj) {
        if (j0 + jj < NT) {
          const uint8_t* br = bthr + (j0 + jj) * 8 * STRIDE + gg * 128;
          b[jj][0] = *reinterpret_cast<const uint4*>(br);
          b[jj][1] = *reinterpret_cast<const uint4*>(br + 16);
        }
      }
#pragma unroll
      for (int w = 0; w < 4; ++w) {
#pragma unroll
        for (int jj = 0; jj < JB; ++jj) {
          if (j0 + jj < NT) {
            const uint4& bb = b[jj][w >> 1];
            mma16816(acc[((w + 4 * gg) % NS) * NT + j0 + jj], a[w], (w & 1) ? bb.z : bb.x, (w & 1) ? bb.w : bb.y);
          }
        }
      }
    }
  }
}
template <int NT>
DEVI void epi_gemm1_x(SmemX& s, const ParamsX& p, const float (&acc)[NT][4], int tile, float sc, const Unit& u,
                      int warp, int lane) {
  constexpr int KC = kcx_of(NT), N = 8 * NT;
  const int g = lane >> 2, t = lane & 3;
  __nv_bfloat16* stg = reinterpret_cast<__nv_bfloat16*>(s.stg[warp]);
  const int col = 8 * tile, kin = col % KC;
  uint8_t* cb = p.ig + pass_base(s, u.e, u.p0) + (long long)(col / KC) * chunk_bytes(u.tp);
#pragma unroll
  for (int j = 0; j < NT; ++j) {
    if (8 * j >= u.tp) break;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float gt = acc[j][h] * sc, up = acc[j][2 + h] * sc;
      stg[(2 * t + h) * 8 + g] = __float2bfloat16_rn(gt / (1.0f + expf(-gt)) * up);
    }
    __syncwarp();
    const int n = 8 * j + lane;
    if (lane < 8 && n < u.tp) {
      const uint4 v = *reinterpret_cast<const uint4*>(stg + lane * 8);
      if constexpr (wg_layout(NT)) {
        const int kg = kin & 63, gl = kin >> 6, tq = kg >> 4, s0 = (kg >> 2) & 2;
        uint8_t* rowb = cb + (long long)n * 16 + tq * 4;
        *reinterpret_cast<uint32_t*>(rowb + (long long)((gl * 4 + s0) * 2 + 0) * 16 * N) = v.x;
        *reinterpret_cast<uint32_t*>(rowb + (long long)((gl * 4 + s0) * 2 + 1) * 16 * N) = v.y;
        *reinterpret_cast<uint32_t*>(rowb + (long long)((gl * 4 + s0 + 1) * 2 + 0) * 16 * N) = v.z;
        *reinterpret_cast<uint32_t*>(rowb + (long long)((gl * 4 + s0 + 1) * 2 + 1) * 16 * N) = v.w;
      } else {
        *reinterpret_cast<uint4*>(cb + (long long)n * (2 * KC + 16) + kin * 2) = v;
      }
    }
    __syncwarp();
  }
}
template <int NT>
DEVI void epi_gemm2_x(SmemX& s, const ParamsX& p, const float (&acc)[NT][4], int tile, float sc, const uint16_t* lst,
                      int tp, int warp, int lane) {
  const int g = lane >> 2, t = lane & 3;
  float* stg = s.stg[warp];
  const int c0 = 16 * tile + g;
#if MOE_EPF
  const float w0 = 1.0f + __bfloat162float(s.enw[c0]), w1 = 1.0f + __bfloat162float(s.enw[c0 + 8]);
#else
  const float w0 = 1.0f + __bfloat162float(p.normw[c0]), w1 = 1.0f + __bfloat162float(p.normw[c0 + 8]);
#endif
#pragma unroll
  for (int j = 0; j < NT; ++j) {
    if (8 * j >= tp) break;
    float part[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float z0 = acc[j][h] * sc * w0, z1 = acc[j][2 + h] * sc * w1;
      part[h] = z0 * z0 + z1 * z1;
      stg[(2 * t + h) * 16 + g] = z0;
      stg[(2 * t + h) * 16 + 8 + g] = z1;
    }
    __syncwarp();
    {
      const int nn = lane >> 2, q = lane & 3;
      if (8 * j + nn < tp) {
        const int slot = lst[8 * j + nn];
        *reinterpret_cast<float4*>(p.z + (size_t)slot * HID + 16 * tile + 4 * q) = *reinterpret_cast<const float4*>(stg + nn * 16 + 4 * q);
      }
    }
    __syncwarp();
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float v = part[h];
      v += __shfl_xor_sync(0xffffffffu, v, 4);
      v += __shfl_xor_sync(0xffffffffu, v, 8);
      v += __shfl_xor_sync(0xffffffffu, v, 16);
      const int nn = 8 * j + 2 * t + h;
#if MOE_DSS
      if (g == 0 && nn < tp) p.ss[(size_t)lst[nn] * SSP_W + tile] = v;
#else
      if (g == 0 && nn < tp) atomicAdd(p.ss + lst[nn], v);
#endif
    }
  }
}
DEVI float epi_scale_x(const SmemX& s, const float* g, int eg, int e) {
#if MOE_EPF
  (void)g; (void)eg;
  return s.esc[e];
#else
  (void)s; (void)e;
  return __ldg(g + eg) * 128.0f;
#endif
}
template <int GEMM, int NT>
DEVI void epilogue_x(SmemX& s, const ParamsX& p, const float (&acc)[NT][4], const Unit& u, int warp, int lane) {
  const int eg = p.local_start + u.e, tile = u.t0 + warp;
  if (!is_gemm2_x<GEMM>(p)) epi_gemm1_x<NT>(s, p, acc, tile, epi_scale_x(s, p.gs13, eg, u.e), u, warp, lane);
  else epi_gemm2_x<NT>(s, p, acc, tile, epi_scale_x(s, p.gs2, eg, u.e), s.lists + s.list_off[u.e] + u.p0, u.tp, warp, lane);
}
template <int GEMM, int NT>
DEVI bool consume_unit_mma(SmemX& s, const ParamsX& p, const Unit& u, uint32_t& it, int warp, int lane) {
  constexpr int KC = kcx_of(NT), KG = KC / 64, NS = nsets_x(NT);
  float acc[NS * NT][4];
#pragma unroll
  for (int j = 0; j < NS * NT; ++j) { acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f; }
  const bool active = warp < u.nt;
  for (int k0 = 0; k0 < HID; k0 += KC, ++it) {
    const int slot = (int)(it % NST);
    const uint32_t par = (it / NST) & 1u;
    XSTAMP(warp == 0 && lane == 0, GEMM, it, 2, XNOW());
    if (!__all_sync(0xffffffffu, wait_bounded(&s.full[slot], par, &s.abort_flag, p.err, ERR_FULL))) return false;
    XSTAMP(warp == 0 && lane == 0, GEMM, it, 3, XNOW());
    if (active) consume_stage_x<NT, KG>(s.ring[slot] + warp * wwarp_stride_nt(NT, KG), s.ring[slot] + XNCONS * KG * GRP, acc, lane);
    __syncwarp();
    XSTAMP(warp == 0 && lane == 0, GEMM, it, 4, XNOW());
    if (lane == 0) mbar_arrive(&s.empty[slot]);
  }
  if (active) {
    float red[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float v = acc[j][i];
#pragma unroll
        for (int q = 1; q < NS; ++q) v += acc[q * NT + j][i];
        red[j][i] = v;
      }
    }
    epilogue_x<GEMM, NT>(s, p, red, u, warp, lane);
  }
  return true;
}
#if MOE_M3
template <int NT, int KG, int TPW, int N>
DEVI void consume_stage_ks(const uint8_t* __restrict__ stage, float (&acc)[TPW][NT][4], int tlo, int gq, int lane) {
  constexpr int STRIDE = KG * 128 + 16;
  constexpr int IG = NT == 1 ? 4 : 2;
  const int g = lane >> 2, t = lane & 3;
  const uint8_t* bthr = stage + XNCONS * KG * GRP + g * STRIDE + gq * 128 + t * 32;
  uint4 b[NT][2];
#pragma unroll
  for (int j = 0; j < NT; ++j) {
    b[j][0] = *reinterpret_cast<const uint4*>(bthr + j * 8 * STRIDE);
    b[j][1] = *reinterpret_cast<const uint4*>(bthr + j * 8 * STRIDE + 16);
  }
  const uint8_t* wgrp = stage + gq * WG_GSTRIDE + tlo * wwarp_stride(KG);
#pragma unroll
  for (int i0 = 0; i0 < N; i0 += IG) {
    uint32_t a[IG][4][4];
#pragma unroll
    for (int ii = 0; ii < IG; ++ii) {
      if (i0 + ii < N) {
        const uint8_t* wg = wgrp + (i0 + ii) * wwarp_stride(KG);
        const uint4 q = *reinterpret_cast<const uint4*>(wg + lane * 16);
        const uint32_t sc = *reinterpret_cast<const uint16_t*>(wg + 512 + t * 16 + g * 2);
        decode_group<false>(q, scale_bcast(sc, 0x4040u), scale_bcast(sc, 0x4141u), a[ii]);
      }
    }
#pragma unroll
    for (int w = 0; w < 4; ++w)
#pragma unroll
      for (int ii = 0; ii < IG; ++ii)
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          if (i0 + ii < N) {
            const uint4& bb = b[j][w >> 1];
            mma16816(acc[i0 + ii][j], a[ii][w], (w & 1) ? bb.z : bb.x, (w & 1) ? bb.w : bb.y);
          }
        }
  }
}
template <int NT, int KG, int TPW, int N = TPW>
DEVI void consume_stage_ks_n(int ntl, const uint8_t* stage, float (&acc)[TPW][NT][4], int tlo, int gq, int lane) {
  if constexpr (N >= 1) {
    if (ntl == N) consume_stage_ks<NT, KG, TPW, N>(stage, acc, tlo, gq, lane);
    else consume_stage_ks_n<NT, KG, TPW, N - 1>(ntl, stage, acc, tlo, gq, lane);
  }
}
template <int GEMM, int NT>
DEVI bool consume_unit_ks(SmemX& s, const ParamsX& p, const Unit& u, uint32_t& it, int warp, int lane) {
  constexpr int KC = kcx_of(NT), KG = KC / 64, WPG = XNCONS / KG, TPW = XNCONS / WPG;
  static_assert(NT <= 3 && KG * WPG == XNCONS, "k-split mapping");
  static_assert(!wg_layout(NT), "k-split units read the row-layout B chunk");
  const int gq = warp % KG, part = warp / KG;
  const int per = (u.nt + WPG - 1) / WPG;
  const int tlo = part * per;
  const int ntl = u.nt - tlo < per ? (u.nt - tlo > 0 ? u.nt - tlo : 0) : per;
  float acc[TPW][NT][4];
#pragma unroll
  for (int i = 0; i < TPW; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) { acc[i][j][0] = 0.0f; acc[i][j][1] = 0.0f; acc[i][j][2] = 0.0f; acc[i][j][3] = 0.0f; }
  bool bad = false;
  for (int k0 = 0; k0 < HID; k0 += KC, ++it) {
    const int slot = (int)(it % NST);
    const uint32_t par = (it / NST) & 1u;
    XSTAMP(warp == 0 && lane == 0, GEMM, it, 2, XNOW());
    if (!bad) bad = !__all_sync(0xffffffffu, wait_bounded(&s.full[slot], par, &s.abort_flag, p.err, ERR_FULL));
    XSTAMP(warp == 0 && lane == 0, GEMM, it, 3, XNOW());
    if (!bad) consume_stage_ks_n<NT, KG, TPW>(ntl, s.ring[slot], acc, tlo, gq, lane);
    __syncwarp();
    XSTAMP(warp == 0 && lane == 0, GEMM, it, 4, XNOW());
    if (lane == 0 && !bad) mbar_arrive(&s.empty[slot]);
  }
  constexpr int NF = TPW * NT, NR = (NF + KS_SLOTS - 1) / KS_SLOTS;
  const int nr = (per * NT + KS_SLOTS - 1) / KS_SLOTS;
  const bool owner = warp < u.nt;
  const int opart = owner ? warp / per : 0, oi = owner ? warp - opart * per : 0;
  float tot[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) { tot[j][0] = 0.0f; tot[j][1] = 0.0f; tot[j][2] = 0.0f; tot[j][3] = 0.0f; }
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    if (r >= nr) break;
#pragma unroll
    for (int i = 0; i < TPW; ++i)
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        const int f = i * NT + j - r * KS_SLOTS;
        if (f >= 0 && f < KS_SLOTS && i < ntl)
          *reinterpret_cast<float4*>(&s.red[warp][f][lane * 4]) =
              make_float4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
      }
    named_bar_sync(BAR_KS, 32 * XNCONS);
    if (owner) {
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        const int f = oi * NT + j - r * KS_SLOTS;
        if (f >= 0 && f < KS_SLOTS) {
          for (int w2 = opart * KG; w2 < opart * KG + KG; ++w2) {
            const float4 v = *reinterpret_cast<const float4*>(&s.red[w2][f][lane * 4]);
            tot[j][0] += v.x; tot[j][1] += v.y; tot[j][2] += v.z; tot[j][3] += v.w;
          }
        }
      }
    }
    named_bar_sync(BAR_KS, 32 * XNCONS);
  }
  if (owner && !bad && !is_aborted(&s.abort_flag)) epilogue_x<GEMM, NT>(s, p, tot, u, warp, lane);
  return !bad;
}
#endif
#if MOE_WGK
template <int GEMM, int NT>
DEVI bool consume_unit_wg(SmemX& s, const ParamsX& p, const Unit& u, uint32_t& it, int warp, int lane) {
  constexpr int N = 8 * NT, KC = kcx_of(NT), KG = KC / 64;
  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) { acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f; }
  const bool on = warp < 4 || u.nt > 4;
#if MOE_M3
  const bool pp = MOE_WGPP != 0 && u.nt > 4 && NT >= p.pplo && NT <= p.pphi;
#else
  const bool pp = MOE_WGPP != 0 && u.nt > 4;
#endif
  (void)pp;
  const int g = lane >> 2, t = lane & 3;
  bool bad = false;
  for (int k0 = 0; k0 < HID; k0 += KC, ++it) {
    const int slot = (int)(it % NST);
    const uint32_t par = (it / NST) & 1u;
    XSTAMP(warp == 0 && lane == 0, GEMM, it, 2, XNOW());
    if (!bad) bad = !__all_sync(0xffffffffu, wait_bounded(&s.full[slot], par, &s.abort_flag, p.err, ERR_FULL));
    XSTAMP(warp == 0 && lane == 0, GEMM, it, 3, XNOW());
    if (on) {
      const uint8_t* wst = s.ring[slot] + warp * wwarp_stride(KG);
      uint32_t a[KG][4][4];
      wg_fence_acc<NT>(acc);
#pragma unroll
      for (int gg = 0; gg < KG; ++gg) {
        const uint8_t* wgp = wst + gg * WG_GSTRIDE;
        const uint4 q = *reinterpret_cast<const uint4*>(wgp + lane * 16);
        const uint32_t sc = *reinterpret_cast<const uint16_t*>(wgp + 512 + t * 16 + g * 2);
        decode_group<false>(q, scale_bcast(sc, 0x4040u), scale_bcast(sc, 0x4141u), a[gg]);
      }
      const uint32_t b0 = smem_u32(s.ring[slot] + XNCONS * KG * GRP);
#if MOE_WGPP
      if (pp) named_bar_sync(4 + (warp >> 2), 256);
#endif
      wgmma_fence();
#pragma unroll
      for (int gg = 0; gg < KG; ++gg)
#pragma unroll
        for (int w = 0; w < 4; ++w)
          wgmma_tile<N>(acc, a[gg][w], wg_desc(b0 + (uint32_t)((gg * 4 + w) * 32 * N), 16u * N, 128u));
      wgmma_commit();
      wgmma_wait0();
      wg_fence_acc<NT>(acc);
      wg_fence_a<KG>(a);
#if MOE_WGPP
      if (pp) named_bar_arrive(5 - (warp >> 2), 256);
#endif
    }
    __syncwarp();
    XSTAMP(warp == 0 && lane == 0, GEMM, it, 4, XNOW());
    if (lane == 0 && !bad) mbar_arrive(&s.empty[slot]);
  }
  if (!bad && warp < u.nt) epilogue_x<GEMM, NT>(s, p, acc, u, warp, lane);
  return !bad;
}
DEVI bool wg_all(bool ok, int warp) {
  uint32_t r;
  __syncwarp();
#if MOE_WGPP
  asm volatile("{\n .reg .pred q, p;\n setp.ne.u32 q, %1, 0;\n bar.red.and.pred p, 2, 256, q;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r) : "r"(ok ? 1u : 0u) : "memory");
  (void)warp;
#else
  asm volatile("{\n .reg .pred q, p;\n setp.ne.u32 q, %1, 0;\n bar.red.and.pred p, %2, 128, q;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r) : "r"(ok ? 1u : 0u), "r"(2 + (warp >> 2)) : "memory");
#endif
  return r != 0;
}
#endif
template <int GEMM, int NT>
DEVI bool consume_unit_x(SmemX& s, const ParamsX& p, const Unit& u, uint32_t& it, int warp, int lane) {
#if MOE_M3
  if constexpr (NT <= 3 && !wg_layout(NT)) {
    if (u.nt <= p.ks) {
#if MOE_WGK
      return wg_all(consume_unit_ks<GEMM, NT>(s, p, u, it, warp, lane), warp);
#else
      return consume_unit_ks<GEMM, NT>(s, p, u, it, warp, lane);
#endif
    }
  }
#endif
#if MOE_WGK
  if constexpr (NT >= WG_MIN) {
    return wg_all(consume_unit_wg<GEMM, NT>(s, p, u, it, warp, lane), warp);
  } else {
    return wg_all(consume_unit_mma<GEMM, NT>(s, p, u, it, warp, lane), warp);
  }
#else
  return consume_unit_mma<GEMM, NT>(s, p, u, it, warp, lane);
#endif
}
template <int GEMM>
DEVI void consume_all_x(SmemX& s, const ParamsX& p, int warp, int lane, const Seg* segs, int nseg, uint32_t& it) {
#if MOE_WGK && MOE_WGPP
  if (warp >= 4) named_bar_arrive(4, 256);
#endif
  auto unitsC = [&](const Unit& u) -> bool {
    switch (ntx_of(u.tp)) {
      case 1: return consume_unit_x<GEMM, 1>(s, p, u, it, warp, lane);
      case 2: return consume_unit_x<GEMM, 2>(s, p, u, it, warp, lane);
      case 3: return consume_unit_x<GEMM, 3>(s, p, u, it, warp, lane);
      case 4: return consume_unit_x<GEMM, 4>(s, p, u, it, warp, lane);
      case 5: return consume_unit_x<GEMM, 5>(s, p, u, it, warp, lane);
      case 6: return consume_unit_x<GEMM, 6>(s, p, u, it, warp, lane);
      case 7: return consume_unit_x<GEMM, 7>(s, p, u, it, warp, lane);
      case 8: return consume_unit_x<GEMM, 8>(s, p, u, it, warp, lane);
      case 9: return consume_unit_x<GEMM, 9>(s, p, u, it, warp, lane);
      case 10: return consume_unit_x<GEMM, 10>(s, p, u, it, warp, lane);
      case 11: return consume_unit_x<GEMM, 11>(s, p, u, it, warp, lane);
      case 12: return consume_unit_x<GEMM, 12>(s, p, u, it, warp, lane);
      case 13: return consume_unit_x<GEMM, 13>(s, p, u, it, warp, lane);
      case 14: return consume_unit_x<GEMM, 14>(s, p, u, it, warp, lane);
      case 15: return consume_unit_x<GEMM, 15>(s, p, u, it, warp, lane);
      default: return consume_unit_x<GEMM, 16>(s, p, u, it, warp, lane);
    }
  };
  run_units_c<GEMM>(s, p, segs, nseg, unit_lastg<GEMM>(p), unitsC);
#if MOE_WGK && MOE_WGPP
  if (warp < 4) named_bar_sync(4, 256);
#endif
}
DEVI void gather_publish(SmemX& s, const ParamsX& p, int warp, int lane) {
  gather_share(s, p, warp * 32 + lane);
  fence_proxy_async_all();
  named_bar_sync(BAR_CONS, 32 * XNCONS);
  if (warp == 0 && lane == 0) {
    __threadfence();
    atomicAdd(p.sync, 1);
  }
}
template <int GEMM>
DEVI void consumers_x(SmemX& s, const ParamsX& p, int warp, int lane) {
  if (is_gemm2_x<GEMM>(p)) {
    griddep_wait();
    if (blockIdx.x == 0 && warp == 0 && lane == 0) p.sync[0] = 0;
  } else if (s.need_gx) {
    gather_publish(s, p, warp, lane);
  }
  uint32_t it = 0;
  consume_all_x<GEMM>(s, p, warp, lane, s.seg, s.nseg, it);
}
template <bool CTA_SS>
DEVI void fin_item_x(const ParamsX& p, int item, int lane, float* ssq) {
  const int t = item >> 4, c0 = (item & 15) * 256 + lane * 8;
  float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#if MOE_DSS
  int idv[8];
  float twv[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    idv[k] = __ldg(p.ids + t * 8 + k);
    twv[k] = __ldg(p.tw + t * 8 + k);
  }
  bool loc[8];
  float4 za[8], zb[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    loc[k] = (unsigned)(idv[k] - p.local_start) < (unsigned)p.local_count;
    za[k] = make_float4(0.f, 0.f, 0.f, 0.f);
    zb[k] = za[k];
    if (loc[k]) {
      const float4* zr = reinterpret_cast<const float4*>(p.z + (size_t)(t * 8 + k) * HID + c0);
      za[k] = __ldcg(zr);
      zb[k] = __ldcg(zr + 1);
    }
  }
  if constexpr (CTA_SS) {
    const int w = (int)(threadIdx.x >> 5), slot = t * 8 + w;
    float sq = 0.0f;
    if ((unsigned)(__ldg(p.ids + slot) - p.local_start) < (unsigned)p.local_count)
      sq = slot_norm_stat(p.ss, (size_t)slot, lane);
    if (lane == 0) ssq[w] = sq;
    __syncthreads();
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (!loc[k]) continue;
    float sq;
    if constexpr (CTA_SS) sq = ssq[k];
    else sq = slot_norm_stat(p.ss, (size_t)(t * 8 + k), lane);
    const float coef = twv[k] * rsqrtf(sq * (1.0f / 4096.0f) + 1e-8f);
    const float4 a = za[k], b = zb[k];
    o[0] += coef * a.x; o[1] += coef * a.y; o[2] += coef * a.z; o[3] += coef * a.w;
    o[4] += coef * b.x; o[5] += coef * b.y; o[6] += coef * b.z; o[7] += coef * b.w;
  }
#elif MOE_FIN2
  int idv[8];
  float twv[8], ssv[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    idv[k] = __ldg(p.ids + t * 8 + k);
    twv[k] = __ldg(p.tw + t * 8 + k);
    ssv[k] = __ldcg(p.ss + t * 8 + k);
  }
  bool loc[8];
  float4 za[8], zb[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    loc[k] = (unsigned)(idv[k] - p.local_start) < (unsigned)p.local_count;
    za[k] = make_float4(0.f, 0.f, 0.f, 0.f);
    zb[k] = za[k];
    if (loc[k]) {
      const float4* zr = reinterpret_cast<const float4*>(p.z + (size_t)(t * 8 + k) * HID + c0);
      za[k] = __ldcg(zr);
      zb[k] = __ldcg(zr + 1);
    }
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (!loc[k]) continue;
    const float coef = twv[k] * rsqrtf(ssv[k] * (1.0f / 4096.0f) + 1e-8f);
    const float4 a = za[k], b = zb[k];
    o[0] += coef * a.x; o[1] += coef * a.y; o[2] += coef * a.z; o[3] += coef * a.w;
    o[4] += coef * b.x; o[5] += coef * b.y; o[6] += coef * b.z; o[7] += coef * b.w;
  }
#else
#pragma unroll 1
  for (int k = 0; k < 8; ++k) {
    const int slot = t * 8 + k;
    const unsigned e = (unsigned)(__ldg(p.ids + slot) - p.local_start);
    if (e >= (unsigned)p.local_count) continue;
    const float coef = __ldg(p.tw + slot) * rsqrtf(__ldcg(p.ss + slot) * (1.0f / 4096.0f) + 1e-8f);
    const float4* zr = reinterpret_cast<const float4*>(p.z + (size_t)slot * HID + c0);
    const float4 a = __ldcg(zr), b = __ldcg(zr + 1);
    o[0] += coef * a.x; o[1] += coef * a.y; o[2] += coef * a.z; o[3] += coef * a.w;
    o[4] += coef * b.x; o[5] += coef * b.y; o[6] += coef * b.z; o[7] += coef * b.w;
  }
#endif
  uint32_t r[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    __nv_bfloat162 v = __floats2bfloat162_rn(o[2 * i], o[2 * i + 1]);
    r[i] = *reinterpret_cast<uint32_t*>(&v);
  }
  *reinterpret_cast<uint4*>(p.out + (size_t)t * HID + c0) = make_uint4(r[0], r[1], r[2], r[3]);
}
DEVI void fin_after_barrier(SmemX& s, const ParamsX& p) {
  __syncthreads();
  if (threadIdx.x == 0) grid_barrier(p.sync + 1, p.sync + 2, &s.abort_flag, p.err);
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int item = (int)blockIdx.x * XNW + warp; item < p.M * 16; item += (int)gridDim.x * XNW)
    fin_item_x<false>(p, item, lane, nullptr);
}
template <int GEMM>
DEVI void gemm_body_x(SmemX& s, const ParamsX& p) {
#if MOE_STAMP
  if (threadIdx.x == 0) s.t0 = clock64();
#endif
#if MOE_TMW
  if (p.tmw && threadIdx.x == XNCONS * 32) prefetch_l2_bulk(p.ids, 16);
#endif
  routing_x<GEMM>(s, p);
  griddep_launch_dependents();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (warp == XNCONS) producer_x<GEMM>(s, p, lane);
  else consumers_x<GEMM>(s, p, warp, lane);
  if (is_gemm2_x<GEMM>(p) && p.ffin) fin_after_barrier(s, p);
}
#if MOE_M3
DEVI void fused_body_x(SmemX& s, const ParamsX& p) {
#if MOE_STAMP
  if (threadIdx.x == 0) s.t0 = clock64();
#endif
  routing_x<0>(s, p);
  if (threadIdx.x < 32) {
    compute_segments_x(s, p, 256, s.seg2, &s.nseg2);
    if (threadIdx.x == 0) s.gen1 = (int)ld_acquire_gpu(p.sync + 4);
  }
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (warp == XNCONS) {
    uint32_t it = 0, issued = 0;
    if (produce_x<0, 0>(s, p, lane, s.seg, s.nseg, it, issued)) {
      uint32_t issued2 = issued;
      produce_x<1, 2>(s, p, lane, s.seg2, s.nseg2, it, issued2);
      issued = issued2 > issued ? issued2 : issued;
    }
    drain_issued(s.full, issued > it ? issued : it);
  } else {
    if (s.need_gx) gather_publish(s, p, warp, lane);
    uint32_t it = 0;
    consume_all_x<0>(s, p, warp, lane, s.seg, s.nseg, it);
    fence_proxy_async_all();
    named_bar_sync(BAR_CONS, 32 * XNCONS);
    if (warp == 0 && lane == 0) {
      split_arrive(p.sync + 3, p.sync + 4, s.gen1);
      split_wait(p.sync + 4, s.gen1, &s.abort_flag, p.err);
    }
    named_bar_sync(BAR_CONS, 32 * XNCONS);
    consume_all_x<1>(s, p, warp, lane, s.seg2, s.nseg2, it);
  }
  fin_after_barrier(s, p);
  if (blockIdx.x == 0 && threadIdx.x == 0) p.sync[0] = 0;
}
#endif
}
