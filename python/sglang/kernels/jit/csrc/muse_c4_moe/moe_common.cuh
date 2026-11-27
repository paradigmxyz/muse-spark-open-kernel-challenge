#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#ifndef MOE_CHECK
#define MOE_CHECK 0
#endif
#define DEVI __device__ __forceinline__
#ifndef MOE_KS1
#define MOE_KS1 0
#endif
#ifndef MOE_UNR4
#define MOE_UNR4 0
#endif
#ifndef MOE_TL
#define MOE_TL 0
#endif
#ifndef MOE_X2PF
#define MOE_X2PF 0
#endif
#ifndef MOE_FIN2
#define MOE_FIN2 0
#endif
#ifndef MOE_ST1
#define MOE_ST1 0
#endif
#ifndef MOE_ARC
#define MOE_ARC 0
#endif
#ifndef MOE_TW
#define MOE_TW 0
#endif
#ifndef MOE_TMW
#define MOE_TMW 0
#endif
#ifndef MOE_DSS
#define MOE_DSS 0
#endif
#ifndef MOE_UNI
#define MOE_UNI 0
#endif
#if MOE_UNI && (MOE_KS1 || MOE_TL || MOE_X2PF || MOE_TW || MOE_TMW || MOE_ARC || !MOE_DSS)
#error "MOE_UNI builds take MOE_DSS and none of MOE_KS1 / MOE_TL / MOE_X2PF / MOE_TW / MOE_TMW / MOE_ARC"
#endif
#ifndef MOE_CM
#define MOE_CM 0
#endif
#if MOE_CM && (MOE_UNI || MOE_KS1 || MOE_X2PF || MOE_TW || MOE_TL || !MOE_DSS)
#error "MOE_CM builds take MOE_DSS and none of MOE_UNI (it has cm already) / MOE_KS1 / MOE_X2PF / MOE_TW / MOE_TL"
#endif
namespace okc {
constexpr int HID = 4096;
constexpr int NCONS = 8;
constexpr int NPROD = 3;
constexpr int NTHREADS = 32 * (NCONS + NPROD);
constexpr int NPT = 32 * NPROD;
constexpr int NST = 4;
constexpr int GRP = 576;
constexpr int GROUPS = HID / 64;
constexpr int SLOT_BYTES = 45312;
#ifndef MOE_MCAP
#define MOE_MCAP 512
#endif
constexpr int MCAP = MOE_MCAP;
constexpr int SLOTCAP = 8 * MCAP;
constexpr int MAXE = 32;
constexpr int PASS_CAP = 128;
constexpr long long WATCHDOG_NS = 100000000ll;
constexpr uint32_t WATCHDOG_ITERS = 1u << 24;
constexpr long long DRAIN_NS = 1000000ll;
constexpr uint64_t EVICT_FIRST = 0x12F0000000000000ull;
constexpr int SSP_W = 256;
constexpr int BAR_LISTS = 3;
enum : int { ERR_FULL = 1, ERR_EMPTY = 2, ERR_TILE = 3, ERR_LIST = 4, ERR_SLOT = 5 };
__host__ __device__ constexpr int kc_of_nt(int nt) { return nt == 1 ? 512 : nt == 2 ? 256 : nt == 16 ? 64 : 128; }
__host__ __device__ constexpr int stage_bytes(int nt) {
  return NCONS * (kc_of_nt(nt) / 64) * GRP + nt * 8 * (kc_of_nt(nt) * 2 + 16);
}
static_assert(stage_bytes(1) <= SLOT_BYTES && stage_bytes(2) <= SLOT_BYTES && stage_bytes(4) <= SLOT_BYTES &&
              stage_bytes(8) <= SLOT_BYTES && stage_bytes(16) <= SLOT_BYTES, "ring stage too large");
static_assert(SLOT_BYTES % 128 == 0, "ring stage alignment");
DEVI int nt_of(int tp) { return tp <= 8 ? 1 : tp <= 16 ? 2 : tp <= 32 ? 4 : tp <= 64 ? 8 : 16; }
struct Params {
  const __nv_bfloat16* x;
  const int* ids;
  const float* tw;
  __nv_bfloat16* out;
  const uint8_t* w13p;
  const uint8_t* w2p;
  const float* gs13;
  const float* gs2;
  const __nv_bfloat16* normw;
  __nv_bfloat16* inter;
  float* z;
  float* ss;
  int* err;
  int M, local_start, local_count;
  int cost_nt1, cost_nt2, cost_nt4, cost_nt8, cost_nt16;
  int k2pf;
#if MOE_KS1
  int ks1, ks2;
#endif
#if MOE_X2PF
  int x2pf;
#endif
#if MOE_ST1
  int pa;
  int sd;
  int bf;
#endif
#if MOE_TW
  int twarm;
#endif
#if MOE_TMW
  int tmw;
#endif
#if MOE_UNI
  int gemm;
  int cm;
  int ew;
#elif MOE_CM
  int cm;
#endif
};
struct Seg { int e, i0, i1; };
struct Unit { int e, t0, nt, p0, tp, last_pass; };
struct __align__(128) Smem {
  uint8_t ring[NST][SLOT_BYTES];
  uint8_t lid[SLOTCAP];
  uint16_t lists[SLOTCAP];
  float stg[NCONS][128];
#if MOE_KS1
  float red[NCONS][4][128];
#endif
#if MOE_X2PF
  Seg segp[MAXE];
  int nsegp;
#endif
  uint64_t full[NST];
  uint64_t empty[NST];
  Seg seg[MAXE];
  int cnt[MAXE];
  int fill[MAXE];
  int list_off[MAXE];
  int mine[MAXE];
  int nseg;
  int abort_flag;
};
static_assert(sizeof(Smem) <= 227 * 1024, "shared memory budget");
template <int GEMM>
DEVI bool is_gemm2(const Params& p) {
  (void)p;
#if MOE_UNI
  if constexpr (GEMM == 2) return p.gemm != 0;
  else
#endif
  return GEMM == 1;
}
DEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEVI void bar_sync_named(int id, int nthreads) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(nthreads) : "memory"); }
DEVI void mbar_init(uint64_t* b, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count) : "memory");
}
DEVI void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
DEVI void fence_proxy_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEVI uint64_t global_ns() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
DEVI void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
#if MOE_ARC
DEVI void mbar_arrive_cnt(uint64_t* b, uint32_t cnt) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(cnt) : "memory");
}
#endif
DEVI bool mbar_try_wait(uint64_t* b, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(smem_u32(b)), "r"(parity) : "memory");
  return ok != 0;
}
DEVI void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t policy) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(policy) : "memory");
}
DEVI void bulk_g2s_normal(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
#if MOE_TW
DEVI void touch_pages(const uint8_t* base, size_t bytes) {
  for (size_t off = 0; off < bytes; off += (size_t)2 << 20)
    asm volatile("prefetch.global.L2 [%0];" :: "l"(base + off) : "memory");
  asm volatile("prefetch.global.L2 [%0];" :: "l"(base + bytes - 1) : "memory");
}
#endif
DEVI void prefetch_l2_bulk(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(bytes) : "memory");
}
DEVI void cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_u32(dst)), "l"(src) : "memory");
}
DEVI void cp_async_arrive_noinc(uint64_t* b) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(smem_u32(b)) : "memory");
}
DEVI void cp_async_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }
DEVI void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEVI void griddep_launch_dependents() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
DEVI void flag_error(int* abort_s, int* err, int code) {
  atomicCAS(err, 0, code | ((int)blockIdx.x << 8) | ((int)(threadIdx.x >> 5) << 24));
  *reinterpret_cast<volatile int*>(abort_s) = 1;
}
DEVI bool is_aborted(const int* abort_s) { return *reinterpret_cast<const volatile int*>(abort_s) != 0; }
DEVI bool wait_bounded(uint64_t* bar, uint32_t parity, int* abort_s, int* err, int code) {
  if (mbar_try_wait(bar, parity)) return true;
  const uint64_t t0 = global_ns();
  for (uint32_t n = 0;; ++n) {
    if (mbar_try_wait(bar, parity)) return true;
    if (is_aborted(abort_s)) return false;
    if ((long long)(global_ns() - t0) > WATCHDOG_NS || n > WATCHDOG_ITERS) { flag_error(abort_s, err, code); return false; }
  }
}
DEVI void drain_issued(uint64_t* full, uint32_t it_end) {
  cp_async_wait_all();
  for (uint32_t j = it_end > (uint32_t)NST ? it_end - (uint32_t)NST : 0u; j < it_end; ++j) {
    const uint64_t t0 = global_ns();
    while (!mbar_try_wait(&full[j % NST], (j / NST) & 1u) && (long long)(global_ns() - t0) <= DRAIN_NS) {}
  }
}
inline long long rc_clear(cudaError_t e) {
  if (e != cudaSuccess) (void)cudaGetLastError();
  return (long long)e;
}
#if MOE_TL
constexpr int TL_CTAS = 132, TL_W = 32;
DEVI void tl_mark(const int* err, int kern, int idx) {
  if (blockIdx.x < (unsigned)TL_CTAS) {
    unsigned long long* tl = reinterpret_cast<unsigned long long*>(const_cast<int*>(err) + 16);
    tl[((size_t)kern * TL_CTAS + blockIdx.x) * TL_W + idx] = global_ns();
  }
}
#define TLM(cond, kern, idx) do { if (cond) ::okc::tl_mark(p.err, (kern), (idx)); } while (0)
#else
#define TLM(cond, kern, idx) do { } while (0)
#endif
DEVI uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
  return d;
}
DEVI uint32_t scale_bcast(uint32_t two_bytes, uint32_t sel) { return __byte_perm(two_bytes, 0u, sel) * 16u + 0x77807780u; }
DEVI void decode_word(uint32_t w, uint32_t s_g, uint32_t s_g8, uint32_t (&a)[4]) {
  constexpr uint32_t M = 0x81C081C0u;
  const uint32_t r10 = __funnelshift_l(w, w, 10);
  const uint32_t r2 = w >> 2;
  const uint32_t l4 = w * 16u;
  const uint32_t l6 = w * 64u;
  a[0] = bmul2(w & M, s_g);
  a[1] = bmul2(r10 & M, s_g8);
  a[2] = bmul2(l4 & M, s_g);
  a[3] = bmul2((r2 ^ l6) & M, s_g8);
}
DEVI void decode_word_plain(uint32_t q, uint32_t s_g, uint32_t s_g8, uint32_t (&a)[4]) {
  const uint32_t q1 = q >> 8, q4 = q << 4, q14 = q1 << 4;
  a[0] = bmul2((q & 0x80008000u) | ((q & 0x70007000u) >> 6), s_g);
  a[1] = bmul2((q4 & 0x80008000u) | ((q4 & 0x70007000u) >> 6), s_g8);
  a[2] = bmul2((q1 & 0x80008000u) | ((q1 & 0x70007000u) >> 6), s_g);
  a[3] = bmul2((q14 & 0x80008000u) | ((q14 & 0x70007000u) >> 6), s_g8);
}
template <bool PLAIN>
DEVI void decode_group(const uint4& q, uint32_t s_g, uint32_t s_g8, uint32_t (&a)[4][4]) {
  if constexpr (PLAIN) {
    decode_word_plain(q.x, s_g, s_g8, a[0]); decode_word_plain(q.y, s_g, s_g8, a[1]);
    decode_word_plain(q.z, s_g, s_g8, a[2]); decode_word_plain(q.w, s_g, s_g8, a[3]);
  } else {
    decode_word(q.x, s_g, s_g8, a[0]); decode_word(q.y, s_g, s_g8, a[1]);
    decode_word(q.z, s_g, s_g8, a[2]); decode_word(q.w, s_g, s_g8, a[3]);
  }
}
DEVI void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__host__ __device__ constexpr int nsets_of(int nt) { return nt >= 4 ? 1 : 4 / nt; }
template <int NT, int KG, bool PLAIN = false>
DEVI void consume_stage(const uint8_t* __restrict__ wst, const uint8_t* __restrict__ bst,
                        float (&acc)[nsets_of(NT) * NT][4], int lane) {
  constexpr int NS = nsets_of(NT);
  constexpr int JB = NT < 4 ? NT : 4;
  constexpr int STRIDE = KG * 128 + 16;
  const int g = lane >> 2, t = lane & 3;
  const uint8_t* bthr = bst + g * STRIDE + t * 32;
#if MOE_UNR4
#pragma unroll 4
#else
#pragma unroll 2
#endif
  for (int gg = 0; gg < KG; ++gg) {
    const uint8_t* wg = wst + gg * GRP;
    const uint4 q = *reinterpret_cast<const uint4*>(wg + lane * 16);
    const uint32_t sc = *reinterpret_cast<const uint16_t*>(wg + 512 + t * 16 + g * 2);
    const uint32_t s_g = scale_bcast(sc, 0x4040u), s_g8 = scale_bcast(sc, 0x4141u);
    uint32_t a[4][4];
    decode_group<PLAIN>(q, s_g, s_g8, a);
#pragma unroll
    for (int j0 = 0; j0 < NT; j0 += JB) {
      uint4 b[JB][2];
#pragma unroll
      for (int jj = 0; jj < JB; ++jj) {
        const uint8_t* br = bthr + (j0 + jj) * 8 * STRIDE + gg * 128;
        b[jj][0] = *reinterpret_cast<const uint4*>(br);
        b[jj][1] = *reinterpret_cast<const uint4*>(br + 16);
      }
#pragma unroll
      for (int w = 0; w < 4; ++w) {
#pragma unroll
        for (int jj = 0; jj < JB; ++jj) {
          const uint4& bb = b[jj][w >> 1];
          mma16816(acc[(w % NS) * NT + j0 + jj], a[w], (w & 1) ? bb.z : bb.x, (w & 1) ? bb.w : bb.y);
        }
      }
    }
  }
}
template <int NT>
DEVI void epi_gemm1(Smem& s, const Params& p, const float (&acc)[NT][4], int tile, float sc, const uint16_t* lst,
                    int tp, int warp, int lane) {
  const int g = lane >> 2, t = lane & 3;
  __nv_bfloat16* stg = reinterpret_cast<__nv_bfloat16*>(s.stg[warp]);
#pragma unroll
  for (int j = 0; j < NT; ++j) {
    if (8 * j >= tp) break;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float gt = acc[j][h] * sc, up = acc[j][2 + h] * sc;
      stg[(2 * t + h) * 8 + g] = __float2bfloat16_rn(gt / (1.0f + expf(-gt)) * up);
    }
    __syncwarp();
    if (lane < 8 && 8 * j + lane < tp) {
      const int slot = lst[8 * j + lane];
      bool ok = true;
#if MOE_CHECK
      if (slot < 0 || slot >= 8 * p.M) { flag_error(&s.abort_flag, p.err, ERR_SLOT); ok = false; }
#endif
      if (ok) *reinterpret_cast<uint4*>(p.inter + (size_t)slot * HID + 8 * tile) = *reinterpret_cast<const uint4*>(stg + lane * 8);
    }
    __syncwarp();
  }
}
DEVI float slot_norm_stat(const float* ss, size_t slot, int lane) {
  const float4* sp = reinterpret_cast<const float4*>(ss + slot * SSP_W + lane * 8);
  const float4 a = __ldcg(sp), b = __ldcg(sp + 1);
  float sq = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
#pragma unroll
  for (int o2 = 16; o2 > 0; o2 >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o2);
  return sq;
}
template <int NT>
DEVI void epi_gemm2(Smem& s, const Params& p, const float (&acc)[NT][4], int tile, float sc, const uint16_t* lst,
                    int tp, int warp, int lane) {
  const int g = lane >> 2, t = lane & 3;
  float* stg = s.stg[warp];
  const int c0 = 16 * tile + g;
  const float w0 = 1.0f + __bfloat162float(p.normw[c0]), w1 = 1.0f + __bfloat162float(p.normw[c0 + 8]);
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
      const int n = lane >> 2, q = lane & 3;
      if (8 * j + n < tp) {
        const int slot = lst[8 * j + n];
        bool ok = true;
#if MOE_CHECK
        if (slot < 0 || slot >= 8 * p.M) { flag_error(&s.abort_flag, p.err, ERR_SLOT); ok = false; }
#endif
        if (ok) *reinterpret_cast<float4*>(p.z + (size_t)slot * HID + 16 * tile + 4 * q) = *reinterpret_cast<const float4*>(stg + n * 16 + 4 * q);
      }
    }
    __syncwarp();
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float v = part[h];
      v += __shfl_xor_sync(0xffffffffu, v, 4);
      v += __shfl_xor_sync(0xffffffffu, v, 8);
      v += __shfl_xor_sync(0xffffffffu, v, 16);
      const int n = 8 * j + 2 * t + h;
      if (g == 0 && n < tp) {
        const int slot = lst[n];
        bool ok = true;
#if MOE_CHECK
        if (slot < 0 || slot >= 8 * p.M) { flag_error(&s.abort_flag, p.err, ERR_SLOT); ok = false; }
#endif
#if MOE_DSS
        if (ok) p.ss[(size_t)slot * SSP_W + tile] = v;
#else
        if (ok) atomicAdd(p.ss + slot, v);
#endif
      }
    }
  }
}
DEVI long long tile_cost(int T, const Params& p) {
  long long c = 0;
  for (int p0 = 0; p0 < T; p0 += PASS_CAP) {
    const int tp = (T - p0) < PASS_CAP ? (T - p0) : PASS_CAP;
    const int nt = nt_of(tp);
    c += nt == 1 ? p.cost_nt1 : nt == 2 ? p.cost_nt2 : nt == 4 ? p.cost_nt4 : nt == 8 ? p.cost_nt8 : p.cost_nt16;
  }
  return c;
}
DEVI int first_tile_at_or_after(long long b, long long pre, long long c, int tiles) {
  if (c == 0) return 0;
  const long long d = b - pre;
  if (d <= 0) return 0;
  const long long i = (d + c - 1) / c;
  return i < tiles ? (int)i : tiles;
}
DEVI void compute_segments(Smem& s, const Params& p, int tiles) {
  const int lane = threadIdx.x & 31;
  const long long c = lane < p.local_count ? tile_cost(s.cnt[lane], p) : 0;
  const long long mine = c * tiles;
  long long incl = mine;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const long long v = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += v;
  }
  const long long total = __shfl_sync(0xffffffffu, incl, 31), pre = incl - mine;
  const long long lo = total * (long long)blockIdx.x / (long long)gridDim.x;
  const long long hi = total * (long long)(blockIdx.x + 1) / (long long)gridDim.x;
  const int i0 = first_tile_at_or_after(lo, pre, c, tiles), i1 = first_tile_at_or_after(hi, pre, c, tiles);
  const bool has = c > 0 && i1 > i0;
  const unsigned m = __ballot_sync(0xffffffffu, has);
  if (has) s.seg[__popc(m & ((1u << lane) - 1u))] = Seg{lane, i0, i1};
  s.mine[lane] = has ? 1 : 0;
  if (lane == 0) s.nseg = __popc(m);
}
#if MOE_X2PF
DEVI void compute_segments_to(const Smem& s, const Params& p, int tiles, Seg* seg, int* nseg) {
  const int lane = threadIdx.x & 31;
  const long long c = lane < p.local_count ? tile_cost(s.cnt[lane], p) : 0;
  const long long mine = c * tiles;
  long long incl = mine;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const long long v = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += v;
  }
  const long long total = __shfl_sync(0xffffffffu, incl, 31), pre = incl - mine;
  const long long lo = total * (long long)blockIdx.x / (long long)gridDim.x;
  const long long hi = total * (long long)(blockIdx.x + 1) / (long long)gridDim.x;
  const int i0 = first_tile_at_or_after(lo, pre, c, tiles), i1 = first_tile_at_or_after(hi, pre, c, tiles);
  const bool has = c > 0 && i1 > i0;
  const unsigned m = __ballot_sync(0xffffffffu, has);
  if (has) seg[__popc(m & ((1u << lane) - 1u))] = Seg{lane, i0, i1};
  if (lane == 0) *nseg = __popc(m);
  __syncwarp();
}
#endif
template <int GEMM>
DEVI void routing_counts(Smem& s, const Params& p) {
  const int tid = threadIdx.x;
  if (tid < MAXE) { s.cnt[tid] = 0; s.fill[tid] = 0; }
  if (tid == 0) {
    s.abort_flag = 0;
    s.nseg = 0;
    for (int i = 0; i < NST; ++i) { mbar_init(&s.full[i], 1u + NPT); mbar_init(&s.empty[i], (uint32_t)NCONS); }
    fence_barrier_init();
    fence_proxy_async_smem();
  }
  __syncthreads();
  const int n = p.M * 8;
  for (int i = tid; i < n; i += NTHREADS) {
    const unsigned e = (unsigned)(__ldg(p.ids + i) - p.local_start);
    const bool loc = e < (unsigned)p.local_count;
    s.lid[i] = loc ? (uint8_t)e : (uint8_t)0xFF;
    if (loc) atomicAdd(&s.cnt[e], 1);
  }
#if !MOE_DSS
  if constexpr (GEMM == 0) {
    for (int i = (int)blockIdx.x * NTHREADS + tid; i < n; i += (int)gridDim.x * NTHREADS) p.ss[i] = 0.0f;
  }
#endif
  __syncthreads();
  if (tid < 32) {
#if MOE_TW
    if (p.twarm) {
      const int lane = tid;
      constexpr size_t EB = (size_t)(GEMM == 0 ? 512 : 256) * GROUPS * GRP;
      if (lane < p.local_count && s.cnt[lane] > 0)
        touch_pages((GEMM == 0 ? p.w13p : p.w2p) + (size_t)(p.local_start + lane) * EB, EB);
      if (GEMM == 0 && lane == 0)
        touch_pages(reinterpret_cast<const uint8_t*>(p.x), (size_t)p.M * HID * 2);
    }
#endif
    compute_segments(s, p, is_gemm2<GEMM>(p) ? 256 : 512);
    __syncwarp();
    const int c = s.mine[tid] ? s.cnt[tid] : 0;
    int incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (tid >= o) incl += v;
    }
    s.list_off[tid] = incl - c;
  }
  __syncthreads();
}
DEVI void build_lists(Smem& s, const Params& p, int tid, int nthr) {
  const int n = p.M * 8;
  for (int i = tid; i < n; i += nthr) {
    const int e = s.lid[i];
    if (e != 0xFF && s.mine[e]) {
      const int q = atomicAdd(&s.fill[e], 1);
      s.lists[s.list_off[e] + q] = (uint16_t)i;
    }
  }
}
template <int GEMM>
DEVI void routing_prologue(Smem& s, const Params& p) {
  routing_counts<GEMM>(s, p);
  build_lists(s, p, (int)threadIdx.x, NTHREADS);
  __syncthreads();
}
template <class F>
DEVI void for_each_unit(const Smem& s, F&& f) {
  for (int si = 0; si < s.nseg; ++si) {
    const Seg sg = s.seg[si];
    const int T = s.cnt[sg.e], n = sg.i1 - sg.i0, nb = (n + NCONS - 1) / NCONS;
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
template <int GEMM>
DEVI void producer(Smem& s, const Params& p, int pw, int lane) {
  const int pt = pw * 32 + lane;
  const bool g2 = is_gemm2<GEMM>(p);
  const int TILES_E = g2 ? 256 : 512;
  const uint8_t* __restrict__ wbase = g2 ? p.w2p : p.w13p;
  uint32_t it = 0;
  auto issue_w = [&](const Unit& u, int k0, int slot) {
    if (pw != 0) return;
    const int kc = kc_of_nt(nt_of(u.tp)), wbytes = (kc / 64) * GRP;
#if MOE_CHECK
    if (lane == 0 && !(u.nt >= 1 && u.nt <= NCONS && u.t0 >= 0 && u.t0 + u.nt <= TILES_E))
      flag_error(&s.abort_flag, p.err, ERR_TILE);
#endif
    if (lane == 0) mbar_expect_tx(&s.full[slot], (uint32_t)(u.nt * wbytes));
    __syncwarp();
#if MOE_UNI || MOE_CM
    if (p.cm) {
      const size_t chunk = (size_t)(p.local_start + u.e) * (HID / 512) + (size_t)(k0 >> 9);
      const bool one = kc == 512;
      if (one ? lane == 0 : lane < u.nt) {
        const int tl0 = one ? u.t0 : u.t0 + lane;
        const int tl = tl0 < TILES_E ? tl0 : (TILES_E - 1);
        uint8_t* dst = s.ring[slot] + (one ? 0 : lane * wbytes);
        const uint8_t* src = wbase + ((chunk * (size_t)TILES_E + (size_t)tl) * 8 + (size_t)((k0 & 511) >> 6)) * GRP;
        const uint32_t bytes = (uint32_t)(one ? u.nt * wbytes : wbytes);
        if (u.last_pass) bulk_g2s(dst, src, bytes, &s.full[slot], EVICT_FIRST);
        else bulk_g2s_normal(dst, src, bytes, &s.full[slot]);
      }
      return;
    }
#endif
    if (lane < u.nt) {
      const int tl = (u.t0 + lane) < TILES_E ? (u.t0 + lane) : (TILES_E - 1);
      const size_t tile = (size_t)(p.local_start + u.e) * TILES_E + (size_t)tl;
      uint8_t* dst = s.ring[slot] + lane * wbytes;
      const uint8_t* src = wbase + (tile * GROUPS + (size_t)(k0 / 64)) * GRP;
      if (u.last_pass) bulk_g2s(dst, src, (uint32_t)wbytes, &s.full[slot], EVICT_FIRST);
      else bulk_g2s_normal(dst, src, (uint32_t)wbytes, &s.full[slot]);
    }
  };
  auto issue_b = [&](const Unit& u, int k0, int slot) {
    const int nt = nt_of(u.tp);
    const int kc = kc_of_nt(nt), kg = kc / 64, stride = kc * 2 + 16;
    uint8_t* bt = s.ring[slot] + NCONS * kg * GRP;
    const int lbase = s.list_off[u.e] + u.p0;
#if MOE_CHECK
    if (lane == 0 && !(lbase >= 0 && lbase + u.tp <= SLOTCAP)) flag_error(&s.abort_flag, p.err, ERR_LIST);
#endif
    const uint16_t* lst = s.lists + lbase;
    auto row_of = [&](int r) -> const __nv_bfloat16* {
      int slot_id = lst[r];
#if MOE_CHECK
      if (slot_id >= 8 * p.M) { flag_error(&s.abort_flag, p.err, ERR_SLOT); slot_id = 0; }
#endif
      if (!g2) return p.x + (size_t)(slot_id >> 3) * HID;
      return p.inter + (size_t)slot_id * HID;
    };
    if (nt == 1) {
#if MOE_ARC
      if (pw == 0) {
        if (lane == 0) mbar_expect_tx(&s.full[slot], (uint32_t)(u.tp * kc * 2));
        __syncwarp();
        if (lane < u.tp) bulk_g2s_normal(bt + lane * stride, row_of(lane) + k0, (uint32_t)(kc * 2), &s.full[slot]);
        if (lane == 0) mbar_arrive_cnt(&s.full[slot], (uint32_t)(NPT - 1));
      }
#else
      if (pt == 0) mbar_expect_tx(&s.full[slot], (uint32_t)(u.tp * kc * 2));
      __syncwarp();
      if (pw == 0 && lane < u.tp)
        bulk_g2s_normal(bt + lane * stride, row_of(lane) + k0, (uint32_t)(kc * 2), &s.full[slot]);
      if (pt != 0) mbar_arrive(&s.full[slot]);
#endif
    } else {
      const int cshift = kc == 256 ? 5 : kc == 128 ? 4 : 3;
      const int nchunk = u.tp << cshift;
      for (int q = pt; q < nchunk; q += NPT) {
        const int r = q >> cshift, cc = q & ((1 << cshift) - 1);
        cp_async16(bt + r * stride + cc * 16, row_of(r) + k0 + cc * 8);
      }
      cp_async_arrive_noinc(&s.full[slot]);
    }
  };
  uint32_t slot_kg = 0;
  auto layout_fence = [&](int slot, int kg) {
    const uint32_t prev = (slot_kg >> (8 * slot)) & 0xFFu;
    if (prev != 0u && prev != (uint32_t)kg) fence_proxy_async_smem();
    slot_kg = (slot_kg & ~(0xFFu << (8 * slot))) | ((uint32_t)kg << (8 * slot));
  };
  TLM(pw == 0 && lane == 0, GEMM, 28);
  if constexpr (GEMM == 0) {
    for_each_unit(s, [&](const Unit& u) -> bool {
      const int kc = kc_of_nt(nt_of(u.tp));
      for (int k0 = 0; k0 < HID; k0 += kc, ++it) {
        const int slot = (int)(it % NST);
        const uint32_t par = ((it / NST) & 1u) ^ 1u;
        if (!__all_sync(0xffffffffu, wait_bounded(&s.empty[slot], par, &s.abort_flag, p.err, ERR_EMPTY))) return false;
#if MOE_ST1
        if (it == 1 && p.sd > 0) {
          const uint64_t t1 = global_ns();
          while ((long long)(global_ns() - t1) < (long long)p.sd) {}
        }
#endif
        layout_fence(slot, kc / 64);
#if MOE_ST1
        if (p.bf) {
          issue_b(u, k0, slot);
          TLM(pw == 0 && lane == 0 && it == 0u, GEMM, 27);
          issue_w(u, k0, slot);
          TLM(pw == 0 && lane == 0 && it == 0u, GEMM, 26);
        } else
#endif
        {
          issue_w(u, k0, slot);
          TLM(pw == 0 && lane == 0 && it == 0u, GEMM, 26);
          issue_b(u, k0, slot);
          TLM(pw == 0 && lane == 0 && it == 0u, GEMM, 27);
        }
        TLM(pw == 0 && lane == 0 && it < 6u, GEMM, 8 + (int)it);
      }
      return true;
    });
  } else {
#if MOE_ST1
    const uint32_t PA = p.pa == 7 ? 0u : (p.pa > 0 && p.pa < NST) ? (uint32_t)p.pa : (uint32_t)NST;
    const bool bfirst = p.bf != 0;
#else
    constexpr uint32_t PA = (uint32_t)NST;
    constexpr bool bfirst = false;
#endif
#if MOE_UNI
    const bool early = p.ew != 0;
    if (!early) bar_sync_named(BAR_LISTS, NTHREADS);
#endif
    for_each_unit(s, [&](const Unit& u) -> bool {
      const int kc = kc_of_nt(nt_of(u.tp));
      for (int k0 = 0; k0 < HID && it < PA; k0 += kc, ++it) {
        layout_fence((int)it, kc / 64);
        issue_w(u, k0, (int)it);
        TLM(pw == 0 && lane == 0 && it < 6u, GEMM, 8 + (int)it);
      }
      return it < PA;
    });
    if (p.k2pf > 0 && pw == 0) {
      uint32_t j = 0;
      const uint32_t jend = (uint32_t)NST + (uint32_t)p.k2pf;
      for_each_unit(s, [&](const Unit& u) -> bool {
        const int kc = kc_of_nt(nt_of(u.tp)), ns = HID / kc;
        const uint32_t a = j > (uint32_t)NST ? j : (uint32_t)NST;
        const uint32_t b = (j + (uint32_t)ns) < jend ? (j + (uint32_t)ns) : jend;
        if (b > a && lane < u.nt) {
          const int tl = (u.t0 + lane) < TILES_E ? (u.t0 + lane) : (TILES_E - 1);
          const size_t tile = (size_t)(p.local_start + u.e) * TILES_E + (size_t)tl;
          const size_t g0 = (size_t)(a - j) * (size_t)(kc / 64);
          prefetch_l2_bulk(wbase + (tile * GROUPS + g0) * GRP, (uint32_t)((b - a) * (uint32_t)(kc / 64) * GRP));
        }
        j += (uint32_t)ns;
        return j < jend;
      });
    }
#if MOE_UNI
    if (early) bar_sync_named(BAR_LISTS, NTHREADS);
#endif
    if (g2) griddep_wait();
    TLM(pw == 0 && lane == 0, GEMM, 6);
    it = 0;
    for_each_unit(s, [&](const Unit& u) -> bool {
      const int kc = kc_of_nt(nt_of(u.tp));
      for (int k0 = 0; k0 < HID; k0 += kc, ++it) {
        const int slot = (int)(it % NST);
        bool need_w = false;
        if (it >= (uint32_t)NST) {
          const uint32_t par = ((it / NST) & 1u) ^ 1u;
          if (!__all_sync(0xffffffffu, wait_bounded(&s.empty[slot], par, &s.abort_flag, p.err, ERR_EMPTY))) return false;
          layout_fence(slot, kc / 64);
          need_w = true;
        } else if (it >= PA) {
          layout_fence(slot, kc / 64);
          need_w = true;
        }
        if (need_w && !bfirst) {
          issue_w(u, k0, slot);
          TLM(pw == 0 && lane == 0 && it < 6u, GEMM, 8 + (int)it);
        }
        issue_b(u, k0, slot);
        TLM(pw == 0 && lane == 0 && it < 6u, GEMM, 14 + (int)it);
        if (need_w && bfirst) {
          issue_w(u, k0, slot);
          TLM(pw == 0 && lane == 0 && it < 6u, GEMM, 8 + (int)it);
        }
      }
      return true;
    });
  }
  TLM(pw == 0 && lane == 0, GEMM, 2);
#if MOE_X2PF
  if constexpr (GEMM == 0) {
    if (p.x2pf > 0 && pw == 0 && !is_aborted(&s.abort_flag)) {
      compute_segments_to(s, p, 256, s.segp, &s.nsegp);
      int left = p.x2pf;
      for (int si = 0; si < s.nsegp && left > 0; ++si) {
        const Seg sg = s.segp[si];
        const int T = s.cnt[sg.e], n = sg.i1 - sg.i0, nb = (n + NCONS - 1) / NCONS;
        const int npass = (T + PASS_CAP - 1) / PASS_CAP;
        for (int b = 0; b < nb && left > 0; ++b) {
          const int t0 = sg.i0 + (n * b) / nb, t1 = sg.i0 + (n * (b + 1)) / nb;
          const int kc = kc_of_nt(nt_of(T < PASS_CAP ? T : PASS_CAP)), ns = HID / kc;
          const int st_n = left < ns ? left : ns;
          if (lane < t1 - t0) {
            const size_t tile = (size_t)(p.local_start + sg.e) * 256 + (size_t)(t0 + lane);
            prefetch_l2_bulk(p.w2p + tile * GROUPS * GRP, (uint32_t)(st_n * (kc / 64) * GRP));
          }
          left -= ns * npass;
        }
      }
    }
  }
#endif
  drain_issued(s.full, it);
}
template <int GEMM, int NT>
DEVI bool consume_unit(Smem& s, const Params& p, const Unit& u, uint32_t& it, int warp, int lane) {
  constexpr int KC = kc_of_nt(NT), KG = KC / 64, NS = nsets_of(NT);
  float acc[NS * NT][4];
#pragma unroll
  for (int j = 0; j < NS * NT; ++j) { acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f; }
  const bool active = warp < u.nt;
  for (int k0 = 0; k0 < HID; k0 += KC, ++it) {
    const int slot = (int)(it % NST);
    const uint32_t par = (it / NST) & 1u;
    if (!__all_sync(0xffffffffu, wait_bounded(&s.full[slot], par, &s.abort_flag, p.err, ERR_FULL))) return false;
    TLM(it == 0 && warp == 0 && lane == 0, GEMM, 3);
    TLM(it < 6u && warp == 0 && lane == 0, GEMM, 20 + (int)it);
    if (active) consume_stage<NT, KG>(s.ring[slot] + warp * KG * GRP, s.ring[slot] + NCONS * KG * GRP, acc, lane);
    __syncwarp();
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
    const int eg = p.local_start + u.e, tile = u.t0 + warp;
    const uint16_t* lst = s.lists + s.list_off[u.e] + u.p0;
    if (!is_gemm2<GEMM>(p)) epi_gemm1<NT>(s, p, red, tile, __ldg(p.gs13 + eg) * 128.0f, lst, u.tp, warp, lane);
    else epi_gemm2<NT>(s, p, red, tile, __ldg(p.gs2 + eg) * 128.0f, lst, u.tp, warp, lane);
  }
  return true;
}
#if MOE_KS1
constexpr int KS_SLOTS = 4;
constexpr int BAR_KS = 1;
constexpr int BAR_UNIT = 2;
DEVI void named_bar_sync(int id, int nthreads) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(nthreads) : "memory"); }
DEVI bool cons_all(bool ok) {
  uint32_t r;
  __syncwarp();
  asm volatile("{\n .reg .pred q, p;\n setp.ne.u32 q, %1, 0;\n bar.red.and.pred p, 2, 256, q;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r) : "r"(ok ? 1u : 0u) : "memory");
  return r != 0;
}
template <int NT, int KG, int TPW, int N>
DEVI void consume_stage_ks(const uint8_t* __restrict__ stage, float (&acc)[TPW][NT][4], int tlo, int gq, int lane) {
  constexpr int STRIDE = KG * 128 + 16;
  constexpr int IG = NT == 1 ? 4 : 2;
  const int g = lane >> 2, t = lane & 3;
  const uint8_t* bthr = stage + NCONS * KG * GRP + g * STRIDE + gq * 128 + t * 32;
  uint4 b[NT][2];
#pragma unroll
  for (int j = 0; j < NT; ++j) {
    b[j][0] = *reinterpret_cast<const uint4*>(bthr + j * 8 * STRIDE);
    b[j][1] = *reinterpret_cast<const uint4*>(bthr + j * 8 * STRIDE + 16);
  }
  const uint8_t* wgrp = stage + (tlo * KG + gq) * GRP;
#pragma unroll
  for (int i0 = 0; i0 < N; i0 += IG) {
    uint32_t a[IG][4][4];
#pragma unroll
    for (int ii = 0; ii < IG; ++ii) {
      if (i0 + ii < N) {
        const uint8_t* wg = wgrp + (i0 + ii) * KG * GRP;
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
DEVI bool consume_unit_ks(Smem& s, const Params& p, const Unit& u, uint32_t& it, int warp, int lane) {
  constexpr int KC = kc_of_nt(NT), KG = KC / 64, WPG = NCONS / KG, TPW = NCONS / WPG;
  static_assert(NT <= 2 && KG * WPG == NCONS, "k-split mapping");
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
    if (!bad) bad = !__all_sync(0xffffffffu, wait_bounded(&s.full[slot], par, &s.abort_flag, p.err, ERR_FULL));
    TLM(it == 0 && warp == 0 && lane == 0, GEMM, 3);
    TLM(it < 6u && warp == 0 && lane == 0, GEMM, 20 + (int)it);
    if (!bad) consume_stage_ks_n<NT, KG, TPW>(ntl, s.ring[slot], acc, tlo, gq, lane);
    __syncwarp();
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
    named_bar_sync(BAR_KS, 32 * NCONS);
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
    named_bar_sync(BAR_KS, 32 * NCONS);
  }
  if (owner && !bad && !is_aborted(&s.abort_flag)) {
    const int eg = p.local_start + u.e, tile = u.t0 + warp;
    const uint16_t* lst = s.lists + s.list_off[u.e] + u.p0;
    if constexpr (GEMM == 0) epi_gemm1<NT>(s, p, tot, tile, __ldg(p.gs13 + eg) * 128.0f, lst, u.tp, warp, lane);
    else epi_gemm2<NT>(s, p, tot, tile, __ldg(p.gs2 + eg) * 128.0f, lst, u.tp, warp, lane);
  }
  return !bad;
}
#endif
template <int GEMM>
DEVI void consumers(Smem& s, const Params& p, int warp, int lane) {
  if (is_gemm2<GEMM>(p)) griddep_wait();
  TLM(GEMM == 1 && warp == 0 && lane == 0, GEMM, 5);
  uint32_t it = 0;
#if MOE_KS1
  const int ks = GEMM == 0 ? p.ks1 : p.ks2;
  for_each_unit(s, [&](const Unit& u) -> bool {
    bool ok;
    switch (nt_of(u.tp)) {
      case 1: ok = u.nt <= ks ? consume_unit_ks<GEMM, 1>(s, p, u, it, warp, lane)
                              : consume_unit<GEMM, 1>(s, p, u, it, warp, lane); break;
      case 2: ok = u.nt <= ks ? consume_unit_ks<GEMM, 2>(s, p, u, it, warp, lane)
                              : consume_unit<GEMM, 2>(s, p, u, it, warp, lane); break;
      case 4: ok = consume_unit<GEMM, 4>(s, p, u, it, warp, lane); break;
      case 8: ok = consume_unit<GEMM, 8>(s, p, u, it, warp, lane); break;
      default: ok = consume_unit<GEMM, 16>(s, p, u, it, warp, lane); break;
    }
    return cons_all(ok);
  });
#else
  for_each_unit(s, [&](const Unit& u) -> bool {
    switch (nt_of(u.tp)) {
      case 1: return consume_unit<GEMM, 1>(s, p, u, it, warp, lane);
      case 2: return consume_unit<GEMM, 2>(s, p, u, it, warp, lane);
      case 4: return consume_unit<GEMM, 4>(s, p, u, it, warp, lane);
      case 8: return consume_unit<GEMM, 8>(s, p, u, it, warp, lane);
      default: return consume_unit<GEMM, 16>(s, p, u, it, warp, lane);
    }
  });
#endif
  TLM(warp == 0 && lane == 0, GEMM, 4);
}
template <int GEMM>
DEVI void gemm_body(Smem& s, const Params& p) {
  TLM(threadIdx.x == 0, GEMM, 0);
#if MOE_TMW
  if (p.tmw && threadIdx.x == NCONS * 32) prefetch_l2_bulk(p.ids, 16);
#endif
  routing_prologue<GEMM>(s, p);
  TLM(threadIdx.x == 0, GEMM, 1);
  griddep_launch_dependents();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (warp >= NCONS) producer<GEMM>(s, p, warp - NCONS, lane);
  else consumers<GEMM>(s, p, warp, lane);
}
#if MOE_UNI
DEVI void gemm_body_uni(Smem& s, const Params& p) {
  routing_counts<2>(s, p);
  griddep_launch_dependents();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (warp >= NCONS) {
    producer<2>(s, p, warp - NCONS, lane);
  } else {
    build_lists(s, p, (int)threadIdx.x, 32 * NCONS);
    bar_sync_named(BAR_LISTS, NTHREADS);
    consumers<2>(s, p, warp, lane);
  }
}
#endif
inline long long pick_attr(const cudaFuncAttributes& a, long long which) {
  switch (which) {
    case 0: return a.numRegs;
    case 1: return (long long)a.localSizeBytes;
    case 2: return a.maxThreadsPerBlock;
    case 3: return (long long)a.sharedSizeBytes;
    case 4: return a.binaryVersion;
    case 5: return a.maxDynamicSharedSizeBytes;
    default: return -1;
  }
}
}
