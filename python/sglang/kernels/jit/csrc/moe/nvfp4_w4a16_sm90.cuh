#pragma once
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <cudaTypedefs.h>
#include "marlin_stage_read.h"
namespace sglang::nvfp4_w4a16_sm90 {
using tvm::ffi::TensorView;
inline CUtensorMap make_map(void* base, CUtensorMapDataType dtype, std::initializer_list<cuuint64_t> dims,
  std::initializer_list<cuuint64_t> strides, std::initializer_list<cuuint32_t> box,
  CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_NONE,
  CUtensorMapL2promotion l2_promotion = CU_TENSOR_MAP_L2_PROMOTION_NONE) {
  static constexpr cuuint32_t kUnitStrides[5] = {1, 1, 1, 1, 1};
  CUtensorMap map{};
  void* sym = nullptr;
  cudaDriverEntryPointQueryResult status;
  cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &status);
  reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(sym)(&map, dtype, dims.size(), base, dims.begin(),
    strides.begin(), box.begin(), kUnitStrides, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, l2_promotion,
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return map;
}
#define GDC_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
constexpr int NW = 8, WQ = 8192, WB2 = WQ + WQ / 8, MX_SB = 37888, MX_NS = 4, MX_PAIR = 18432, XOFF = 16384, ST = 264;
constexpr uint32_t PAIR_W1 = 8192 + WB2, PAIR_X1 = 28672;
constexpr int SMEM = 1024 + MX_NS * MX_SB + 128 * ST * 2, TOKMAX = 128, INFO_NTT_BITS = 24;
constexpr int WTOK = 256, XOFF2 = WTOK * 128, ST2 = 136, SMEM_WIDE = 1024 + MX_NS * MX_SB + WTOK * ST2 * 2;
static_assert(SMEM_WIDE >= SMEM && XOFF2 + WB2 / 2 <= MX_SB);
SGL_DEVICE uint64_t global_timer_ns() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
#define M_OFF(NAME, MUL, ADD) \
  SGL_DEVICE int m_##NAME(int E) { return MUL * E + ADD; }
M_OFF(start, 1, 0)
M_OFF(toff1, 2, 0)
M_OFF(toff2, 3, 1)
M_OFF(ctr, 4, 2)
M_OFF(nlcur, 4, 3)
M_OFF(cur, 4, 4)
M_OFF(perm, 5, 4)
M_OFF(info, 6, 4)
M_OFF(jt0, 7, 4)
M_OFF(cnt1, 8, 4)
struct Shape {
  int E, RB1, RB2, C1, C2, I, H;
  const int* lean = nullptr;
};
struct Maps {
  CUtensorMap x64[2], x128[2], xn[2][3], w[2], s[2];
};
struct PairMaps : Maps {
  CUtensorMap x256[2], wh[2], sh[2];
};
SGL_DEVICE void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
SGL_DEVICE void mbar_expect(uint32_t bar, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
SGL_DEVICE void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
SGL_DEVICE void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
    "{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}" ::"r"(bar),
    "r"(parity)
    : "memory");
}
SGL_DEVICE bool elect_one() {
  uint32_t p;
  asm volatile("{\n .reg .pred P;\n elect.sync _|P, 0xffffffff;\n selp.u32 %0, 1, 0, P;\n}" : "=r"(p));
  return p != 0;
}
SGL_DEVICE void stsm4t(uint32_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(a), "r"(b),
               "r"(c), "r"(d)
               : "memory");
}
SGL_DEVICE uint32_t pkbf(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}
SGL_DEVICE void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile(
    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
      dst),
    "l"(map), "r"(c0), "r"(c1), "r"(bar)
    : "memory");
}
SGL_DEVICE void tma_2d_mc(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint16_t mask) {
  asm volatile(
    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, "
    "%3}], [%4], %5;" ::"r"(dst),
    "l"(map), "r"(c0), "r"(c1), "r"(bar), "h"(mask)
    : "memory");
}
SGL_DEVICE uint64_t pol_evict_first() {
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
SGL_DEVICE uint32_t cluster_map(uint32_t a, uint32_t r) {
  uint32_t o;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(o) : "r"(a), "r"(r));
  return o;
}
SGL_DEVICE void mbar_arrive_cluster(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" ::"r"(a) : "memory");
}
SGL_DEVICE void mbar_arrive_release_cluster(uint32_t a) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(a) : "memory");
}
SGL_DEVICE void mbar_wait_acquire_cluster(uint32_t bar, uint32_t parity) {
  asm volatile(
    "{\n .reg .pred p;\n W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}" ::
      "r"(bar),
    "r"(parity)
    : "memory");
}
SGL_DEVICE void st_shared_cluster(uint32_t a, int v) {
  asm volatile("st.shared::cluster.u32 [%0], %1;" ::"r"(a), "r"(v) : "memory");
}
SGL_DEVICE void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release;\nbarrier.cluster.wait.acquire;" ::: "memory");
}
SGL_DEVICE uint64_t wg_desc(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
SGL_DEVICE int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
SGL_DEVICE void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
SGL_DEVICE void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K_>
SGL_DEVICE void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(K_) : "memory");
}
template <int N, int FULL>
SGL_DEVICE void wgmma(float (&d)[FULL / 2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc);
#define WG_R(i) ",%" #i
#define WG_D(i) , "+f"(d[i])
#define WG_L4(F) F(1) F(2) F(3)
#define WG_L8(F) WG_L4(F) F(4) F(5) F(6) F(7)
#define WG_L12(F) WG_L8(F) F(8) F(9) F(10) F(11)
#define WG_L16(F) WG_L12(F) F(12) F(13) F(14) F(15)
#define WG_L20(F) WG_L16(F) F(16) F(17) F(18) F(19)
#define WG_L24(F) WG_L20(F) F(20) F(21) F(22) F(23)
#define WG_L28(F) WG_L24(F) F(24) F(25) F(26) F(27)
#define WG_L32(F) WG_L28(F) F(28) F(29) F(30) F(31)
#define WG_L36(F) WG_L32(F) F(32) F(33) F(34) F(35)
#define WG_L40(F) WG_L36(F) F(36) F(37) F(38) F(39)
#define WG_L44(F) WG_L40(F) F(40) F(41) F(42) F(43)
#define WG_L48(F) WG_L44(F) F(44) F(45) F(46) F(47)
#define WG_L52(F) WG_L48(F) F(48) F(49) F(50) F(51)
#define WG_L56(F) WG_L52(F) F(52) F(53) F(54) F(55)
#define WG_L60(F) WG_L56(F) F(56) F(57) F(58) F(59)
#define WG_L64(F) WG_L60(F) F(60) F(61) F(62) F(63)
#define WG_MMA(N, FULL, K, A1, A2, A3, DESC, ONE) \
  template <> \
  SGL_DEVICE void wgmma<N, FULL>( \
    float(&d)[FULL / 2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) { \
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %" #ONE \
                 ", 0;\n" \
                 "wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {%0" WG_L##K( \
                   WG_R) "}, {%" #K ",%" #A1 ",%" #A2 ",%" #A3 "}, %" #DESC ", p, 1, 1, 0;\n}\n" \
                 : "+f"(d[0])WG_L##K(WG_D) \
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1)); \
  }
WG_MMA(32, 32, 16, 17, 18, 19, 20, 21)
WG_MMA(64, 64, 32, 33, 34, 35, 36, 37)
WG_MMA(128, 128, 64, 65, 66, 67, 68, 69)
WG_MMA(72, 128, 36, 37, 38, 39, 40, 41)
WG_MMA(80, 128, 40, 41, 42, 43, 44, 45)
WG_MMA(88, 128, 44, 45, 46, 47, 48, 49)
WG_MMA(96, 128, 48, 49, 50, 51, 52, 53)
WG_MMA(104, 128, 52, 53, 54, 55, 56, 57)
WG_MMA(112, 128, 56, 57, 58, 59, 60, 61)
WG_MMA(120, 128, 60, 61, 62, 63, 64, 65)
WG_MMA(16, 128, 8, 9, 10, 11, 12, 13)
WG_MMA(32, 128, 16, 17, 18, 19, 20, 21)
WG_MMA(48, 128, 24, 25, 26, 27, 28, 29)
WG_MMA(64, 128, 32, 33, 34, 35, 36, 37)
WG_MMA(24, 32, 12, 13, 14, 15, 16, 17)
WG_MMA(40, 64, 20, 21, 22, 23, 24, 25)
WG_MMA(48, 64, 24, 25, 26, 27, 28, 29)
WG_MMA(56, 64, 28, 29, 30, 31, 32, 33)
SGL_DEVICE void mma16816(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
SGL_DEVICE void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}
template <class P, bool L>
SGL_DEVICE void frag(const uint8_t* wb, const typename P::Units& u, int b, int kk, int group, int lane, uint32_t* a) {
  if constexpr (L) P::template fragment<true>(wb, u, b, kk, group, lane, a);
  else P::fragment(wb, u, b, kk, group, lane, a);
}
template <class P, int W, int TN>
SGL_DEVICE void chunk_mma(float (&acc)[2][TN / 2], uint32_t (&r)[2][16], const uint8_t* wb, const typename P::Units& u,
  int group, int lane, uint32_t xa) {
  const uint64_t d0 = wg_desc(xa);
  auto mma = [&](int b, int kk) {
    wgmma<W, TN>(acc[b], r[b][4 * kk], r[b][4 * kk + 1], r[b][4 * kk + 2], r[b][4 * kk + 3], d0 + 2 * kk);
  };
#pragma unroll
  for (int kk = 0; kk < 4; kk++)
#pragma unroll
    for (int b = 0; b < 2; b++) P::fragment(wb, u, b, kk, group, lane, &r[b][4 * kk]);
  wg_fence();
#pragma unroll
  for (int kk = 0; kk < 4; kk++)
#pragma unroll
    for (int b = 0; b < 2; b++) mma(b, kk);
}
template <class P, int W>
SGL_DEVICE void chunk_mma_wide(float (&acc)[2][TOKMAX / 2], uint32_t (&r)[16], const uint8_t* wb,
  const typename P::WideUnit& u, int group, int lane, uint32_t xa) {
  const uint64_t d0 = wg_desc(xa);
#pragma unroll
  for (int kk = 0; kk < 4; kk++) P::wide_fragment(wb, u, kk, group, lane, &r[4 * kk]);
  wg_fence();
#pragma unroll
  for (int kk = 0; kk < 4; kk++)
#pragma unroll
    for (int h = 0; h < 2; h++)
      wgmma<W, TOKMAX>(acc[h], r[4 * kk], r[4 * kk + 1], r[4 * kk + 2], r[4 * kk + 3], d0 + 2 * kk + 8 * W * h);
}
template <int V>
using IC = std::integral_constant<int, V>;
SGL_DEVICE int mx_w(int nv) { return nv <= 16 ? (nv + 7) / 8 * 8 : nv <= 32 ? 32 : nv <= 64 ? 64 : 128; }
struct TileInfo {
  int t, mode, e, rb, row0, nv, jt;
};
template <int G = 0>
__device__ __forceinline__ TileInfo locate_warp(
  const int* __restrict__ meta, const Shape& S, int t, int crank, int* wide = nullptr) {
  const int E = S.E, lane = threadIdx.x & 31;
  const int total1 = __ldg(meta + m_toff1(E) + E);
  TileInfo o;
  o.t = t;
  o.mode = t < total1 ? 1 : 2;
  const int tq = o.mode == 1 ? t : t - total1;
  const int* to = meta + (o.mode == 1 ? m_toff1(E) : m_toff2(E));
  int cnt = 0;
  for (int b = 0; b < E; b += 32) {
    const int i = b + lane;
    cnt += __popc(__ballot_sync(0xffffffffu, i < E && __ldg(to + i) <= tq));
  }
  const int pos = cnt - 1, lt = tq - __ldg(to + pos);
  o.e = __ldg(meta + m_perm(E) + pos);
  const int inf = __ldg(meta + m_info(E) + pos), ntt = inf & ((1 << INFO_NTT_BITS) - 1);
  const int tsz = (inf >> INFO_NTT_BITS) * 32;
  int tt;
  if constexpr (G > 0) {
    const int u = crank < 0 ? lt : lt >> 1;
    int rbu;
    const int gt = G >> (tsz > TOKMAX);
    if (ntt > gt) {
      const int R = ((o.mode == 1 ? S.RB1 : S.RB2) << (tsz > TOKMAX)) >> (crank < 0 ? 0 : 1);
      const int ng = (ntt + gt - 1) / gt, gs = (ntt + ng - 1) / ng;
      const int g = u / (gs * R), r = u - g * gs * R;
      const int gz = g == ng - 1 ? ntt - g * gs : gs;
      rbu = r / gz;
      tt = g * gs + (r - rbu * gz);
    } else {
      rbu = u / ntt;
      tt = u - rbu * ntt;
    }
    o.rb = crank < 0 ? rbu : 2 * rbu + crank;
    *wide = tsz > TOKMAX;
  } else if (crank < 0) {
    o.rb = lt / ntt;
    tt = lt - o.rb * ntt;
  } else {
    const int qr = (lt >> 1) / ntt;
    o.rb = 2 * qr + crank;
    tt = (lt >> 1) - qr * ntt;
  }
  o.row0 = __ldg(meta + m_start(E) + o.e) + tt * tsz;
  o.nv = min(tsz, __ldg(meta + o.e) - tt * tsz);
  o.jt = __ldg(meta + m_jt0(E) + pos) + tt;
  return o;
}
SGL_DEVICE int4 tl_pack(const TileInfo& o, int W) {
  return make_int4(o.e, o.rb | o.mode << 16 | W << 20, o.row0, o.nv);
}
template <class P>
SGL_DEVICE void copy_out(const int4 tl, int jt, int ct, int* zs, const __nv_bfloat16* obuf, __nv_bfloat16* out1,
  __nv_bfloat16* out2, const int64_t* slot_of, int* cnt1, const Shape& S, bool wide) {
  constexpr int NC = NW * 32;
  const int rb = tl.y & 0xFFFF, mode = (tl.y >> 16) & 15, row0 = tl.z, nv = tl.w;
  auto put = [](__nv_bfloat16* row, int c8, const uint4& v) {
    if constexpr (P::kRotate) {
      const uint32_t* w = reinterpret_cast<const uint32_t*>(&v);
#pragma unroll
      for (int q = 0; q < 4; q++) *reinterpret_cast<uint32_t*>(row + P::column(c8 + 2 * q)) = w[q];
    } else {
      *reinterpret_cast<uint4*>(row + c8) = v;
    }
  };
  if (mode == 2) {
    for (int i = ct; i < nv; i += 96) zs[i] = P::slot(slot_of, row0 + i);
    asm volatile("bar.sync 4, 96;" ::: "memory");
  }
  asm volatile("bar.sync 2, %0;" ::"n"(NC + 96) : "memory");
  if (wide && mode == 1) {
    for (int i = ct; i < nv * 8; i += 96) {
      const int tok = i >> 3, c8 = (i & 7) * 8;
      const uint4 gq = *reinterpret_cast<const uint4*>(obuf + tok * ST2 + c8);
      const uint4 uq = *reinterpret_cast<const uint4*>(obuf + tok * ST2 + 64 + c8);
      const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&gq);
      const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(&uq);
      __align__(16) __nv_bfloat16 o[8];
#pragma unroll
      for (int x = 0; x < 8; x++) o[x] = __float2bfloat16(P::silu_mul(gp[x], up[x]));
      put(out1 + (size_t)(row0 + tok) * S.I + rb * 64, c8, *reinterpret_cast<const uint4*>(o));
    }
    asm volatile("fence.proxy.async.global;" ::: "memory");
    __threadfence();
    asm volatile("bar.sync 4, 96;" ::: "memory");
    if (ct == 0) atomicAdd(&cnt1[jt], 1);
  } else if (wide) {
    for (int i = ct; i < nv * 16; i += 96) {
      const int tok = i >> 4, c8 = (i & 15) * 8;
      put(out2 + (size_t)zs[tok] * S.H + rb * 128, c8, *reinterpret_cast<const uint4*>(obuf + tok * ST2 + c8));
    }
  } else if (mode == 1) {
    for (int i = ct; i < nv * 16; i += 96) {
      const int tok = i >> 4, c8 = (i & 15) * 8;
      const uint4 gq = *reinterpret_cast<const uint4*>(obuf + tok * ST + c8);
      const uint4 uq = *reinterpret_cast<const uint4*>(obuf + tok * ST + 128 + c8);
      const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&gq);
      const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(&uq);
      __align__(16) __nv_bfloat16 o[8];
#pragma unroll
      for (int x = 0; x < 8; x++) o[x] = __float2bfloat16(P::silu_mul(gp[x], up[x]));
      put(out1 + (size_t)(row0 + tok) * S.I + rb * 128, c8, *reinterpret_cast<const uint4*>(o));
    }
    asm volatile("fence.proxy.async.global;" ::: "memory");
    __threadfence();
    asm volatile("bar.sync 4, 96;" ::: "memory");
    if (ct == 0) atomicAdd(&cnt1[jt], 1);
  } else {
    for (int i = ct; i < nv * 32; i += 96) {
      const int tok = i >> 5, c8 = (i & 31) * 8;
      put(out2 + (size_t)zs[tok] * S.H + rb * 256, c8, *reinterpret_cast<const uint4*>(obuf + tok * ST + c8));
    }
  }
  asm volatile("bar.arrive 3, %0;" ::"n"(NC + 96) : "memory");
}
template <class P, int AW, bool WIDE = false>
SGL_DEVICE void stage_tile(
  const float (&acc)[2][AW / 2], float sc, int k, int mode, int warp, int lane, __nv_bfloat16* obuf, int hw = 0) {
  constexpr int NC = NW * 32, STW = WIDE ? ST2 : ST;
  if (k > 0) asm volatile("bar.sync 3, %0;" ::"n"(NC + 96) : "memory");
  const int i4 = lane >> 3, t8 = lane & 7;
  const uint32_t ob = (uint32_t)__cvta_generic_to_shared(obuf);
#pragma unroll
  for (int b = 0; b < 2; b++) {
    const int cb = (WIDE ? (warp / 4) * 64 : mode == 1 ? 128 * b + (warp / 4) * 64 : 64 * b + (warp / 4) * 128) +
      (warp % 4) * 16 + 8 * (i4 & 1);
    const uint32_t base = ob + ((b * hw + 8 * (i4 >> 1) + t8) * STW + cb) * 2;
#pragma unroll
    for (int j = 0; j < AW / 8; j += 2)
      stsm4t(base + j * 8 * STW * 2, P::pack(acc[b][4 * j], acc[b][4 * j + 1], sc),
        P::pack(acc[b][4 * j + 2], acc[b][4 * j + 3], sc), P::pack(acc[b][4 * j + 4], acc[b][4 * j + 5], sc),
        P::pack(acc[b][4 * j + 6], acc[b][4 * j + 7], sc));
  }
  asm volatile("bar.arrive 2, %0;" ::"n"(NC + 96) : "memory");
}
template <class P, bool PAIR = false>
__global__ void __launch_bounds__((NW + 4) * 32, 1)
  grouped_k(const __grid_constant__ std::conditional_t<PAIR, PairMaps, Maps> mp, int* __restrict__ meta,
    const __nv_bfloat16* __restrict__ gs1, const __nv_bfloat16* __restrict__ gs2, __nv_bfloat16* __restrict__ out1,
    __nv_bfloat16* __restrict__ out2, const int64_t* __restrict__ slot_of, const Shape S) {
  constexpr int NC = NW * 32, SB = MX_SB, NS = MX_NS;
  if constexpr (PAIR)
    if (S.lean && (*S.lean != 0) != P::kLeanAll) return;
  const int E = S.E;
  int* const counter = meta + m_ctr(E);
  int* const cnt1 = meta + m_cnt1(E);
  extern __shared__ uint8_t mraw[];
  __shared__ __align__(8) uint64_t bars[2 * NS];
  __shared__ int s_tq[8];
  __shared__ int4 s_tl[8];
  __shared__ int s_tj[8];
  __shared__ __align__(8) uint64_t tbars[8];
  __shared__ __align__(8) uint64_t sbars[8];
  __shared__ __align__(8) uint64_t gbars[8];
  __shared__ int z0_slot[2][PAIR ? WTOK : TOKMAX];
  __shared__ int s_claim[8];
  __shared__ __align__(8) uint64_t cbars[8];
  __shared__ int s_lean;
  uint32_t crank = 0;
  if constexpr (PAIR) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(crank));
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const uint32_t raw = (uint32_t)__cvta_generic_to_shared(mraw);
  const uint32_t sb = (raw + 1023) & ~1023u;
  uint8_t* const sp0 = mraw + (sb - raw);
  __nv_bfloat16* const obuf = reinterpret_cast<__nv_bfloat16*>(sp0 + NS * SB);
  const uint32_t bfull = (uint32_t)__cvta_generic_to_shared(bars), bempty = bfull + 8 * NS;
  if (tid == 0) {
    for (int s = 0; s < NS; s++) {
      mbar_init(bfull + 8 * s, 1);
      mbar_init(bempty + 8 * s, PAIR ? 2 * NW : NW);
    }
    for (int s = 0; s < 8; s++) mbar_init((uint32_t)__cvta_generic_to_shared(&tbars[s]), 1);
    if constexpr (PAIR) {
      for (int i = 0; i < 8; i++) mbar_init((uint32_t)__cvta_generic_to_shared(&cbars[i]), 1);
    } else {
      for (int s = 0; s < 8; s++) mbar_init((uint32_t)__cvta_generic_to_shared(&sbars[s]), 1);
      for (int s = 0; s < 8; s++) mbar_init((uint32_t)__cvta_generic_to_shared(&gbars[s]), 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid >= NC && tid < NC + (int)(sizeof(mp) / sizeof(CUtensorMap))) {
    const CUtensorMap* pm = reinterpret_cast<const CUtensorMap*>(&mp) + (tid - NC);
    asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(pm)) : "memory");
  }
  if (!PAIR && P::kLean && tid == 0) s_lean = S.lean && *S.lean;
  __syncthreads();
  int total = 0;
  uint32_t peer_empty = 0;
  if constexpr (PAIR) {
    cluster_sync();
    GDC_WAIT();
    peer_empty = cluster_map(bempty, crank ^ 1u);
    total = __ldg(meta + m_toff1(E) + E) + __ldg(meta + m_toff2(E) + E);
  }
  constexpr int W1 = PAIR ? (int)PAIR_W1 : MX_PAIR + 8192, X1 = PAIR ? (int)PAIR_X1 : MX_PAIR;
  const uint32_t btq = (uint32_t)__cvta_generic_to_shared(tbars);
  const uint32_t bsl = (uint32_t)__cvta_generic_to_shared(sbars);
  const uint32_t bgo = (uint32_t)__cvta_generic_to_shared(gbars);
  if (warp >= NW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(PAIR ? 56 : 40));
    if constexpr (!PAIR) {
      GDC_WAIT();
      total = __ldg(meta + m_toff1(E) + E) + __ldg(meta + m_toff2(E) + E);
    }
    if (warp == NW) {
      uint32_t gch = 0;
      if constexpr (PAIR) {
        const uint32_t pclaim = cluster_map((uint32_t)__cvta_generic_to_shared(s_claim), crank ^ 1u);
        const uint32_t pcbar = cluster_map((uint32_t)__cvta_generic_to_shared(cbars), crank ^ 1u);
        const uint32_t lcbar = (uint32_t)__cvta_generic_to_shared(cbars);
        int next_pair = -1;
        for (int k = 0;; k++) {
          int pair;
          if (crank == 0) {
            auto claim = [&](int kk) {
              int p = 0;
              if (lane == 0) {
                p = atomicAdd(counter, 1);
                if (2 * p >= total) p = -1;
                st_shared_cluster(pclaim + 4 * (kk & 7), p);
                mbar_arrive_release_cluster(pcbar + 8 * (kk & 7));
              }
              return __shfl_sync(0xffffffffu, p, 0);
            };
            if (k == 0) next_pair = claim(0);
            pair = next_pair;
            if (pair >= 0) next_pair = claim(k + 1);
          } else {
            mbar_wait_acquire_cluster(lcbar + 8 * (k & 7), (k >> 3) & 1);
            pair = *reinterpret_cast<volatile int*>(&s_claim[k & 7]);
          }
          TileInfo o{-1, 0, 0, 0, 0, 0, 0};
          int wide = 0;
          if (pair >= 0) o = locate_warp<P::kTileGroup>(meta, S, 2 * pair, (int)crank, &wide);
          const int W = o.t < 0 ? 0 : wide ? WTOK : mx_w(o.nv);
          if (lane == 0) {
            s_tq[k & 7] = o.t;
            s_tl[k & 7] = tl_pack(o, W);
            s_tj[k & 7] = o.jt;
            mbar_arrive(btq + 8 * (k & 7));
          }
          __syncwarp();
          if (o.t < 0) break;
          const int mode = o.mode, C = mode == 1 ? S.C1 : S.C2;
          const auto load_w = P::template loader<false>(mp, S, mode, o.e, o.rb, 0);
          if (mode == 2) {
            P::wait_rows(cnt1, o.jt, S, wide);
            asm volatile("fence.proxy.async.global;" ::: "memory");
          }
          if (W == WTOK) {
            const int tb = o.nv <= TOKMAX ? TOKMAX : WTOK;
            const CUtensorMap* bm = o.nv <= TOKMAX ? &mp.x128[mode - 1] : &mp.x256[mode - 1];
            for (int c = 0; c < C; c++, gch++) {
              const int s = gch % NS;
              if (gch >= NS) mbar_wait(bempty + 8 * s, ((gch / NS) - 1) & 1);
              if (elect_one()) {
                mbar_expect(bfull + 8 * s, tb * 128 + WB2 / 2);
                P::wide_load(mp, S, sb + s * SB + XOFF2, mode, o.e, o.rb, c, bfull + 8 * s);
                if (crank == 0) tma_2d_mc(sb + s * SB, bm, c * 64, o.row0, bfull + 8 * s, (uint16_t)3);
              }
            }
          } else if (W <= 64) {
            const CUtensorMap* bm = W <= 32 ? &mp.xn[mode - 1][W == 8 ? 0 : W == 16 ? 1 : 2] : &mp.x64[mode - 1];
            const int ex = 2 * (W * 128 + WB2);
            for (int c = 0; c < C; c += 2, gch++) {
              const int s = gch % NS;
              if (gch >= NS) mbar_wait(bempty + 8 * s, ((gch / NS) - 1) & 1);
              if (elect_one()) {
                mbar_expect(bfull + 8 * s, ex);
                tma_2d_mc(
                  sb + s * SB + (crank ? PAIR_X1 : 0u), bm, (c + (int)crank) * 64, o.row0, bfull + 8 * s, (uint16_t)3);
                load_w(mp, S, sb + s * SB + 8192, c, bfull + 8 * s);
                load_w(mp, S, sb + s * SB + PAIR_W1, c + 1, bfull + 8 * s);
              }
            }
          } else {
            for (int c = 0; c < C; c++, gch++) {
              const int s = gch % NS;
              if (gch >= NS) mbar_wait(bempty + 8 * s, ((gch / NS) - 1) & 1);
              if (elect_one()) {
                mbar_expect(bfull + 8 * s, 128 * 128 + WB2);
                load_w(mp, S, sb + s * SB + XOFF, c, bfull + 8 * s);
                if (crank == 0) tma_2d_mc(sb + s * SB, &mp.x128[mode - 1], c * 64, o.row0, bfull + 8 * s, (uint16_t)3);
              }
            }
          }
        }
      } else {
        const uint64_t pol = pol_evict_first();
        for (int k = 0;; k++) {
          int t, mode, e, rb, row0, nv, jt, W;
          if (k == 0) {
            TileInfo o{-1, 0, 0, 0, 0, 0, 0};
            int t0 = 0;
            if (lane == 0) t0 = atomicAdd(counter, 1);
            t0 = __shfl_sync(0xffffffffu, t0, 0);
            if (t0 < total) o = locate_warp(meta, S, t0, -1);
            t = o.t;
            mode = o.mode;
            e = o.e;
            rb = o.rb;
            row0 = o.row0;
            nv = o.nv;
            jt = o.jt;
            W = t >= 0 ? mx_w(nv) : 0;
            if (lane == 0) {
              s_tq[0] = t;
              s_tl[0] = tl_pack(o, W);
              s_tj[0] = jt;
            }
          } else {
            mbar_wait(bsl + 8 * (k & 7), ((k >> 3) - ((k & 7) == 0 ? 1 : 0)) & 1);
            t = s_tq[k & 7];
            const int4 tl0 = s_tl[k & 7];
            e = tl0.x;
            rb = tl0.y & 0xFFFF;
            mode = (tl0.y >> 16) & 15;
            W = tl0.y >> 20;
            row0 = tl0.z;
            nv = tl0.w;
            jt = s_tj[k & 7];
          }
          __syncwarp();
          if (lane == 0) mbar_arrive(btq + 8 * (k & 7));
          if (t < 0) break;
          const int C = mode == 1 ? S.C1 : S.C2;
          const auto load_w = P::loader(mp, S, mode, e, rb, pol);
          if (mode == 2) {
            P::wait_rows(cnt1, jt, S);
            asm volatile("fence.proxy.async.global;" ::: "memory");
          }
          if (W <= 64) {
            const CUtensorMap* bm = W <= 32 ? &mp.xn[mode - 1][W == 8 ? 0 : W == 16 ? 1 : 2] : &mp.x64[mode - 1];
            const int ex = 2 * (W * 128 + WB2);
            const int cgo = C >= 8 ? C - 8 : 0;
            for (int c = 0; c < C; c += 2, gch++) {
              const int s = gch % NS;
              if (gch >= NS) mbar_wait(bempty + 8 * s, ((gch / NS) - 1) & 1);
              if (elect_one()) {
                mbar_expect(bfull + 8 * s, ex);
#pragma unroll
                for (int j = 0; j < 2; j++) {
                  load_w(mp, S, sb + s * SB + j * MX_PAIR + 8192, c + j, bfull + 8 * s);
                  tma_2d(sb + s * SB + j * MX_PAIR, bm, (c + j) * 64, row0, bfull + 8 * s);
                }
                if (c == cgo) mbar_arrive(bgo + 8 * (k & 7));
              }
            }
          } else {
            const CUtensorMap* bmw = &mp.x128[mode - 1];
            const int ex = 128 * 128 + WB2;
            if ((gch % NS) == 0 && (C % NS) == 0) {
              for (int c = 0; c < C; c += NS, gch += NS) {
                const uint32_t par = ((gch / NS) - 1) & 1;
#pragma unroll
                for (int s = 0; s < NS; s++) {
                  if (gch >= NS) mbar_wait(bempty + 8 * s, par);
                  if (elect_one()) {
                    mbar_expect(bfull + 8 * s, ex);
                    load_w(mp, S, sb + s * SB + XOFF, c + s, bfull + 8 * s);
                    tma_2d(sb + s * SB, bmw, (c + s) * 64, row0, bfull + 8 * s);
                    if (s == 0 && c == C - NS) mbar_arrive(bgo + 8 * (k & 7));
                  }
                }
              }
            } else {
              const int cgo = C >= 4 ? C - 4 : 0;
              for (int c = 0; c < C; c++, gch++) {
                const int s = gch % NS;
                if (gch >= NS) mbar_wait(bempty + 8 * s, ((gch / NS) - 1) & 1);
                if (elect_one()) {
                  mbar_expect(bfull + 8 * s, ex);
                  load_w(mp, S, sb + s * SB + XOFF, c, bfull + 8 * s);
                  tma_2d(sb + s * SB, bmw, c * 64, row0, bfull + 8 * s);
                  if (c == cgo) mbar_arrive(bgo + 8 * (k & 7));
                }
              }
            }
          }
        }
      }
    } else {
      const int ct = tid - (NC + 32);
      for (int k = 0;; k++) {
        mbar_wait(btq + 8 * (k & 7), (k >> 3) & 1);
        const int t = s_tq[k & 7];
        if (t < 0) break;
        if constexpr (!PAIR) {
          if (warp == NW + 1) {
            const int kk = k + 1;
            mbar_wait(bgo + 8 * (k & 7), (k >> 3) & 1);
            int t_ = 0;
            if (lane == 0) t_ = atomicAdd(counter, 1);
            t_ = __shfl_sync(0xffffffffu, t_, 0);
            TileInfo o{-1, 0, 0, 0, 0, 0, 0};
            if (t_ < total) o = locate_warp(meta, S, t_, -1);
            if (lane == 0) {
              s_tq[kk & 7] = o.t;
              s_tl[kk & 7] = tl_pack(o, o.t >= 0 ? mx_w(o.nv) : 0);
              s_tj[kk & 7] = o.jt;
              mbar_arrive(bsl + 8 * (kk & 7));
            }
            __syncwarp();
          }
        }
        copy_out<P>(s_tl[k & 7], s_tj[k & 7], ct, z0_slot[k & 1], obuf, out1, out2, slot_of, cnt1, S,
          PAIR && s_tl[k & 7].y >> 20 == WTOK);
      }
    }
    if constexpr (PAIR) cluster_sync();
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(PAIR ? 224 : 232));
  if constexpr (!PAIR) GDC_WAIT();
  uint32_t gch = 0;
  for (int k = 0;; k++) {
    mbar_wait(btq + 8 * (k & 7), (k >> 3) & 1);
    const int t = s_tq[k & 7];
    if (t < 0) break;
    const int4 tl = s_tl[k & 7];
    const int e = tl.x, mode = (tl.y >> 16) & 15, wv = tl.y >> 20, ntok = tl.w;
    const int C = mode == 1 ? S.C1 : S.C2;
    auto release = [&](int s) {
      if (lane == 0) {
        mbar_arrive(bempty + 8 * s);
        if constexpr (PAIR) mbar_arrive_cluster(peer_empty + 8 * s);
      }
    };
    auto tile = [&](auto Wc, auto... Lc) {
      constexpr bool LN = (decltype(Lc)::value || ... || false);
      constexpr int W = decltype(Wc)::value, MB = 2;
      const typename P::Units ua = P::units(mode, warp);
      const int grp = P::group(warp, lane);
      constexpr int AW = (W + 15) / 16 * 16;
      float acc[MB][AW / 2];
      uint32_t ra[MB][16], rb_[MB][16];
#pragma unroll
      for (int b = 0; b < MB; b++)
#pragma unroll
        for (int i = 0; i < AW / 2; i++) acc[b][i] = 0.f;
      auto step = [&](auto NWc, int c, uint32_t(&r)[MB][16]) {
        constexpr int NWv = decltype(NWc)::value;
        const int s = gch % NS;
        mbar_wait(bfull + 8 * s, (gch / NS) & 1);
        chunk_mma<P, NWv, 128>(acc, r, sp0 + s * SB + XOFF, ua, grp, lane, sb + s * SB);
        wg_commit();
        if constexpr (NWv == W) {
          wg_wait<1>();
          if (c > 0) {
            __syncwarp();
            release((gch - 1) % NS);
          }
        } else {
          wg_wait<0>();
          __syncwarp();
          release(s);
        }
        gch++;
      };
      auto pairs = [&](auto NWc) {
        constexpr int NWv = decltype(NWc)::value;
        for (int c = 0; c < C; c += 2, gch++) {
          const int s = gch % NS;
          mbar_wait(bfull + 8 * s, (gch / NS) & 1);
          chunk_mma<P, NWv, W>(acc, ra, sp0 + s * SB + 8192, ua, grp, lane, sb + s * SB);
          wg_commit();
          chunk_mma<P, NWv, W>(acc, rb_, sp0 + s * SB + W1, ua, grp, lane, sb + s * SB + X1);
          wg_commit();
          wg_wait<0>();
          __syncwarp();
          release(s);
        }
      };
      if constexpr (W < 32) {
        constexpr int NT = W / 8;
        const int lrow = lane & 7, lblk = lane >> 3;
        for (int c = 0; c < C; c += 2, gch++) {
          const int s = gch % NS;
          mbar_wait(bfull + 8 * s, (gch / NS) & 1);
#pragma unroll
          for (int j = 0; j < 2; j++) {
            const uint32_t xr = sb + s * SB + j * X1 + lrow * 128;
            uint32_t bf[NT][8];
#pragma unroll
            for (int n = 0; n < NT; n++) {
              const uint32_t xn = xr + n * 1024;
              ldsm4(xn + ((lblk ^ lrow) << 4), bf[n][0], bf[n][1], bf[n][2], bf[n][3]);
              ldsm4(xn + (((lblk + 4) ^ lrow) << 4), bf[n][4], bf[n][5], bf[n][6], bf[n][7]);
            }
            const uint8_t* wb = sp0 + s * SB + j * (W1 - 8192) + 8192;
#pragma unroll
            for (int b = 0; b < 2; b++) {
#pragma unroll
              for (int kk = 0; kk < 4; kk++) {
                uint32_t o[4];
                frag<P, LN>(wb, ua, b, kk, grp, lane, o);
#pragma unroll
                for (int n = 0; n < NT; n++)
                  mma16816(&acc[b][4 * n], o[0], o[1], o[2], o[3], bf[n][2 * kk], bf[n][2 * kk + 1]);
              }
            }
          }
          __syncwarp();
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          release(s);
        }
      } else if constexpr (W == 64) {
        if (ntok <= 40) pairs(IC<40>{});
        else if (ntok <= 48) pairs(IC<48>{});
        else if (ntok <= 56) pairs(IC<56>{});
        else pairs(IC<64>{});
      } else if constexpr (W == 32) {
        if (ntok <= 24) pairs(IC<24>{});
        else pairs(IC<32>{});
      } else {
        const int nw = PAIR ? (ntok <= 80     ? 80 :
                                  ntok <= 96  ? 96 :
                                  ntok <= 112 ? 112 :
                                                128) :
                              (ntok <= 72     ? 72 :
                                  ntok <= 80  ? 80 :
                                  ntok <= 88  ? 88 :
                                  ntok <= 96  ? 96 :
                                  ntok <= 104 ? 104 :
                                  ntok <= 112 ? 112 :
                                  ntok <= 120 ? 120 :
                                                128);
        auto chunks = [&](auto NWc) {
          for (int c = 0; c < C; c += 2) {
            step(NWc, c, ra);
            step(NWc, c + 1, rb_);
          }
        };
        if (nw == 80) {
          chunks(IC<80>{});
        } else if (nw == 96) {
          chunks(IC<96>{});
        } else if (nw == 112) {
          chunks(IC<112>{});
        } else if (!PAIR && nw == 72) {
          chunks(IC<72>{});
        } else if (!PAIR && nw == 88) {
          chunks(IC<88>{});
        } else if (!PAIR && nw == 104) {
          chunks(IC<104>{});
        } else if (!PAIR && nw == 120) {
          chunks(IC<120>{});
        } else {
          chunks(IC<128>{});
          wg_wait<0>();
          __syncwarp();
          release((gch - 1) % NS);
        }
      }
      wg_wait<0>();
      __syncwarp();
      stage_tile<P, AW>(acc, P::global_scale((mode == 1 ? gs1 : gs2)[e]), k, mode, warp, lane, obuf);
    };
    if constexpr (PAIR) {
      auto wide_tile = [&]() {
        const typename P::WideUnit ua = P::wide_unit(mode, warp);
        const int grp = warp % 4;
        const int hw = min(TOKMAX, ((ntok + 1) / 2 + 15) / 16 * 16);
        float acc[2][TOKMAX / 2];
        uint32_t ra[16], rb_[16];
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
          for (int i = 0; i < TOKMAX / 2; i++) acc[h][i] = 0.f;
        auto step = [&](auto NWc, uint32_t(&r)[16]) {
          const int s = gch % NS;
          mbar_wait(bfull + 8 * s, (gch / NS) & 1);
          chunk_mma_wide<P, decltype(NWc)::value>(acc, r, sp0 + s * SB + XOFF2, ua, grp, lane, sb + s * SB);
          wg_commit();
          wg_wait<0>();
          __syncwarp();
          release(s);
          gch++;
        };
        auto chunks = [&](auto NWc) {
          for (int c = 0; c < C; c += 2) {
            step(NWc, ra);
            step(NWc, rb_);
          }
        };
        if (hw == 16) chunks(IC<16>{});
        else if (hw == 32) chunks(IC<32>{});
        else if (hw == 48) chunks(IC<48>{});
        else if (hw == 64) chunks(IC<64>{});
        else if (hw == 80) chunks(IC<80>{});
        else if (hw == 96) chunks(IC<96>{});
        else if (hw == 112) chunks(IC<112>{});
        else chunks(IC<TOKMAX>{});
        wg_wait<0>();
        __syncwarp();
        stage_tile<P, TOKMAX, true>(acc, P::global_scale((mode == 1 ? gs1 : gs2)[e]), k, mode, warp, lane, obuf, hw);
      };
      if (wv == WTOK) {
        wide_tile();
        continue;
      }
    }
    if (!PAIR && P::kLean && wv < 32 && s_lean) {
      if (wv == 8) tile(IC<8>{}, IC<P::kLean>{});
      else tile(IC<16>{}, IC<P::kLean>{});
      continue;
    }
    if (wv == 8) tile(IC<8>{});
    else if (wv == 16) tile(IC<16>{});
    else if (wv == 32) tile(IC<32>{});
    else if (wv == 64) tile(IC<64>{});
    else tile(IC<128>{});
  }
  if constexpr (PAIR) cluster_sync();
}
__global__ void __launch_bounds__(1024) count_k(const int* __restrict__ ids, int R, int E, int* __restrict__ meta) {
  extern __shared__ int c[];
  const int tid = threadIdx.x, lane = tid % 32;
  for (int i = tid; i < E; i += blockDim.x) c[i] = 0;
  __syncthreads();
  for (int base = blockIdx.x * blockDim.x; base < R; base += gridDim.x * blockDim.x) {
    const int i = base + tid;
    const int e = i < R ? ids[i] : -1;
    const bool loc = e >= 0 && e < E;
    const unsigned m = __match_any_sync(0xffffffffu, loc ? e : -1);
    if (loc && lane == __ffs(m) - 1) atomicAdd(&c[e], __popc(m));
  }
  __syncthreads();
  for (int i = tid; i < E; i += blockDim.x)
    if (c[i]) atomicAdd(&meta[i], c[i]);
}
SGL_DEVICE int blk_excl_scan(int v, int* sw, int& total) {
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
  int x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  if (lane == 31) sw[wid] = x;
  __syncthreads();
  if (wid == 0) {
    int w = lane < nw ? sw[lane] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, w, o);
      if (lane >= o) w += y;
    }
    if (lane < nw) sw[lane] = w;
  }
  __syncthreads();
  const int pre = wid ? sw[wid - 1] : 0;
  total = sw[nw - 1];
  __syncthreads();
  return pre + x - v;
}
SGL_DEVICE void plan_blk(int* __restrict__ meta, int* sh, int E, int rb1, int rb2, int cap, bool wide = false) {
  int* const scnt = sh;
  int* const sperm = sh + E;
  int* const sw = sh + 2 * E;
  const int e = threadIdx.x;
  const bool act = e < E;
  const int n = act ? scnt[e] : 0;
  if (act) {
    int pos = 0;
    for (int j = 0; j < E; j++) {
      const int cj = scnt[j];
      pos += cj > n || (cj == n && j < e);
    }
    sperm[pos] = e;
    meta[m_perm(E) + pos] = e;
  }
  int tot;
  const int st = blk_excl_scan(n, sw, tot);
  if (act) {
    meta[m_start(E) + e] = st;
    meta[m_cur(E) + e] = st;
  }
  int pn = 0, info = 0, rbm = 1;
  if (act) {
    const int pc = scnt[sperm[e]];
    if (pc > 0) {
      const int tmax = wide && pc > TOKMAX ? WTOK : TOKMAX;
      pn = (pc + tmax - 1) / tmax;
      const int tsz = tmax == WTOK ? WTOK : ((pc + pn - 1) / pn + 31) / 32 * 32;
      rbm = tmax == WTOK ? 2 : 1;
      info = pn | tsz / 32 << INFO_NTT_BITS;
    }
  }
  int tot1, tot2, totj;
  const int t1 = blk_excl_scan(pn * rb1 * rbm, sw, tot1);
  const int t2 = blk_excl_scan(pn * rb2 * rbm, sw, tot2);
  const int j0 = blk_excl_scan(pn, sw, totj);
  if (act) {
    meta[m_toff1(E) + e] = t1;
    meta[m_toff2(E) + e] = t2;
    meta[m_info(E) + e] = info;
    meta[m_jt0(E) + e] = j0;
  }
  if (e == 0) {
    meta[m_toff1(E) + E] = tot1;
    meta[m_toff2(E) + E] = tot2;
    meta[m_ctr(E)] = 0;
    if (tot > cap) asm volatile("trap;" ::: "memory");
    meta[m_nlcur(E)] = tot;
  }
}
template <bool POS>
SGL_DEVICE void scatter_routes(const int* __restrict__ ids, int R, int E, int64_t* __restrict__ order,
  int* __restrict__ meta, int* pos, int pos_base) {
  const int lane = threadIdx.x % 32;
  for (int base = blockIdx.x * blockDim.x; base < R; base += gridDim.x * blockDim.x) {
    const int i = base + threadIdx.x;
    const int e = i < R ? ids[i] : -1;
    const bool loc = e >= 0 && e < E;
    const int key = loc ? e : i < R ? -1 : -2;
    const unsigned m = __match_any_sync(0xffffffffu, key);
    const int leader = __ffs(m) - 1;
    int p = 0;
    if (key != -2 && lane == leader) p = atomicAdd(&meta[loc ? m_cur(E) + e : m_nlcur(E)], __popc(m));
    p = __shfl_sync(0xffffffffu, p, leader);
    if constexpr (POS) {
      p += __popc(m & ((1u << lane) - 1));
      if (key != -2) order[p] = i;
      if (loc && pos != nullptr) pos[i] = pos_base + p;
    } else {
      if (key != -2) order[p + __popc(m & ((1u << lane) - 1))] = i;
    }
  }
}
inline CUtensorMap row_map(void* base, int64_t cols, int64_t rows, uint32_t box_rows) {
  return make_map(base, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, {(cuuint64_t)cols, (cuuint64_t)rows}, {(cuuint64_t)cols * 2},
    {64, box_rows}, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
}
inline Shape grouped_shape(Maps& mp, TensorView a, TensorView inter, int E) {
  const int64_t h = a.size(1), i = inter.size(1);
  for (int k = 0; k < 2; k++) {
    void* b = k ? inter.data_ptr() : a.data_ptr();
    const int64_t cols = k ? i : h;
    mp.x64[k] = row_map(b, cols, a.size(0), 64);
    mp.x128[k] = row_map(b, cols, a.size(0), 128);
    for (int j = 0; j < 3; j++) mp.xn[k][j] = row_map(b, cols, a.size(0), 8u << j);
  }
  return {E, (int)(i / 128), (int)(h / 256), (int)(h / 64), (int)(i / 64), (int)i, (int)h};
}
namespace decode {
using namespace sglang::nvfp4_marlin_sm90;
constexpr int NU = 4;
SGL_DEVICE MarlinStage stage_at(const uint8_t* wb) {
  return {reinterpret_cast<const uint32_t*>(wb), wb + WQ, 128 * NU, 64 * NU};
}
SGL_DEVICE uint32_t bf2_bits(nv_bfloat162 v) { return *reinterpret_cast<const uint32_t*>(&v); }
SGL_DEVICE void tma_3d_h(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, uint32_t bar, uint64_t pol) {
  asm volatile(
    "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, "
    "%3, %4}], [%5], %6;" ::"r"(dst),
    "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(bar), "l"(pol)
    : "memory");
}
struct Policy {
  static constexpr bool kRotate = true;
  static constexpr bool kLean = false;
  static SGL_DEVICE int group(int warp, int lane) { return (warp + lane / 8) % 4; }
  static SGL_DEVICE int column(int c) { return (c & ~63) + (((c >> 4) + ((c & 7) >> 1)) & 3) * 16 + (c & 15); }
  struct Units {
    int us[2];
  };
  static SGL_DEVICE Units units(int mode, int warp) {
    return {{marlin_stage_slot(mode, warp, 0), marlin_stage_slot(mode, warp, 1)}};
  }
  static SGL_DEVICE void fragment(const uint8_t* wb, const Units& u, int b, int kk, int group, int lane, uint32_t* r) {
    nv_bfloat162 a[4];
    marlin_a_fragment(stage_at(wb), kk, u.us[b], group, lane, a);
#pragma unroll
    for (int i = 0; i < 4; i++) r[i] = bf2_bits(a[i]);
  }
  static SGL_DEVICE auto loader(const Maps& mp, const Shape& S, int mode, int e, int rb, uint64_t pol) {
    const CUtensorMap *wm = &mp.w[mode - 1], *sm = &mp.s[mode - 1];
    const MarlinBox bx = marlin_box(mode, rb);
    const int kr0 = e * 4 * (mode == 1 ? S.C1 : S.C2);
    return [=](const Maps&, const Shape&, uint32_t dst, int c, uint32_t bar) {
      tma_3d_h(dst, wm, 128 * bx.unit0, bx.c1, kr0 + 4 * c, bar, pol);
      tma_3d_h(dst + WQ, sm, 64 * bx.unit0, bx.c1, kr0 + 4 * c, bar, pol);
    };
  }
  static SGL_DEVICE void wait_rows(const int* cnt1, int jt, const Shape& S) {
    const uint64_t t0 = global_timer_ns();
    while (ld_acquire(&cnt1[jt]) < S.RB1) {
      __nanosleep(128);
      if (global_timer_ns() - t0 > 10000000000ull) asm volatile("trap;");
    }
  }
  static SGL_DEVICE float silu_mul(__nv_bfloat16 gate, __nv_bfloat16 up) {
    const float gv = __bfloat162float(gate);
    return __fdividef(gv, 1.f + __expf(-gv)) * __bfloat162float(up);
  }
  static SGL_DEVICE int slot(const int64_t* slot_of, int row) { return (int)slot_of[row]; }
  static SGL_DEVICE float global_scale(__nv_bfloat16 gs) { return __bfloat162float(gs); }
  static SGL_DEVICE uint32_t pack(float lo, float hi, float sc) { return pkbf(lo * sc, hi * sc); }
};
__global__ void plan_k(int* __restrict__ meta, int E, int rb1, int rb2) {
  extern __shared__ int sh[];
  if (threadIdx.x < E) sh[threadIdx.x] = meta[threadIdx.x];
  __syncthreads();
  plan_blk(meta, sh, E, rb1, rb2, 0x7FFFFFFF);
}
__global__ void __launch_bounds__(1024)
  scatter_k(const int* __restrict__ ids, int R, int E, int64_t* __restrict__ order, int* __restrict__ meta) {
  scatter_routes<false>(ids, R, E, order, meta, nullptr, 0);
}
__global__ void __launch_bounds__(1024) front_small_k(const int* __restrict__ ids, int R, int E, int rb1, int rb2,
  int64_t* __restrict__ order, int* __restrict__ meta, int meta_words) {
  extern __shared__ int sh[];
  for (int i = threadIdx.x; i < meta_words; i += blockDim.x) meta[i] = 0;
  for (int i = threadIdx.x; i < E; i += blockDim.x) sh[i] = 0;
  __syncthreads();
  for (int i = threadIdx.x; i < R; i += blockDim.x) {
    const int e = ids[i];
    if (e >= 0 && e < E) atomicAdd(&sh[e], 1);
  }
  __syncthreads();
  if (threadIdx.x < E) meta[threadIdx.x] = sh[threadIdx.x];
  plan_blk(meta, sh, E, rb1, rb2, 0x7FFFFFFF);
  __syncthreads();
  scatter_routes<false>(ids, R, E, order, meta, nullptr, 0);
}
// replica_pick_align's pick (same counts, pass rule and plan order), then front_small_k's count, plan and scatter
__global__ void __launch_bounds__(1024) pick_front_k(const int* __restrict__ ids, int R, int E, int rb1, int rb2,
  int64_t* __restrict__ order, int* __restrict__ meta, int meta_words, const int* __restrict__ slot,
  const int* __restrict__ local, const int* __restrict__ plan, int NE, int nloc, int ranks, int copies, int rank, int bs,
  int* __restrict__ lids) {
  extern __shared__ int sh[];
  int* const rows = sh + 2 * E + 32;
  int* const slot_of = rows + NE;
  int* const passes = slot_of + NE;
  int* const active = passes + ranks;
  int* const lsh = active + ranks;
  GDC_WAIT();
  for (int i = threadIdx.x; i < meta_words; i += blockDim.x) meta[i] = 0;
  for (int i = threadIdx.x; i < E; i += blockDim.x) sh[i] = 0;
  for (int i = threadIdx.x; i < NE; i += blockDim.x) rows[i] = 0;
  for (int i = threadIdx.x; i < 2 * ranks; i += blockDim.x) passes[i] = 0;
  __syncthreads();
  for (int i = threadIdx.x; i < R; i += blockDim.x)
    if (ids[i] >= 0) atomicAdd(&rows[ids[i]], 1);
  __syncthreads();
  for (int e = threadIdx.x; e < NE; e += blockDim.x) {
    const int home = slot[e] / nloc;
    slot_of[e] = local[e];
    atomicAdd(&passes[home], (rows[e] + bs - 1) / bs);
    atomicAdd(&active[home], rows[e] > 0);
  }
  __syncthreads();
  if (threadIdx.x == 0)
    for (int s = 0; s < ranks * copies; s++) {
      const int e = plan[2 * s], holder = s / copies;
      if (e < 0 || e >= NE) continue;
      const int n = (rows[e] + bs - 1) / bs, owner = slot[e] / nloc;
      if (n > 0 && passes[holder] - passes[owner] + n < 0 && active[holder] - active[owner] < 0) {
        passes[holder] += n, passes[owner] -= n, active[holder]++, active[owner]--;
        slot_of[e] = holder == rank ? nloc + s % copies : -1;
      }
    }
  __syncthreads();
  for (int i = threadIdx.x; i < R; i += blockDim.x) {
    const int l = ids[i] >= 0 ? slot_of[ids[i]] : -1;
    lids[i] = lsh[i] = l;
    if (l >= 0) atomicAdd(&sh[l], 1);
  }
  __syncthreads();
  if (threadIdx.x < E) meta[threadIdx.x] = sh[threadIdx.x];
  plan_blk(meta, sh, E, rb1, rb2, 0x7FFFFFFF);
  __syncthreads();
  scatter_routes<false>(lsh, R, E, order, meta, nullptr, 0);
}
__global__ void __launch_bounds__(256) gather_k(const uint4* __restrict__ x, const int64_t* __restrict__ order,
  const int* __restrict__ meta, int E, int R, uint4* __restrict__ a, uint4* __restrict__ y, int H, int topk) {
  GDC_WAIT();
  const int n = meta[m_start(E) + E - 1] + meta[E - 1];
  const int H8 = H / 8;
  const int rows = y != nullptr ? R : n;
  for (int r = blockIdx.x; r < rows; r += gridDim.x) {
    if (r < n) {
      const uint4* in = x + order[r] / topk * H8;
      for (int c = threadIdx.x; c < H8; c += blockDim.x) a[(int64_t)r * H8 + c] = __ldg(in + c);
    } else {
      uint4* const yr = y + order[r] * H8;
      for (int c = threadIdx.x; c < H8; c += blockDim.x) yr[c] = make_uint4(0, 0, 0, 0);
    }
  }
}
inline CUtensorMap marlin_map(
  void* base, CUtensorMapDataType type, cuuint32_t unit, cuuint64_t elem, MarlinView v, int64_t rows) {
  const cuuint64_t d0 = (cuuint64_t)v.units0 * unit;
  return make_map(base, type, {d0, (cuuint64_t)v.dim1, (cuuint64_t)rows}, {d0 * elem, d0 * elem * (cuuint64_t)v.dim1},
    {2 * unit, 2, 4});
}
inline void run(TensorView x, TensorView topk_ids, TensorView w13, TensorView w13_scale, TensorView gs13,
  TensorView w2, TensorView w2_scale, TensorView gs2, TensorView meta, TensorView order, TensorView a,
  TensorView inter, TensorView y, int64_t zero_nonlocal, TensorView slot, TensorView local, TensorView plan,
  TensorView lids, int64_t rank, int64_t bs) {
  using namespace host;
  const int64_t h = x.size(1), topk = topk_ids.size(1), r = x.size(0) * topk, i = inter.size(1);
  const DLDevice dev = x.device();
  const int sms = runtime::get_sm_count(dev.device_id);
  int* m = static_cast<int*>(meta.data_ptr());
  const int* ids = static_cast<const int*>(topk_ids.data_ptr());
  auto* ord = static_cast<int64_t*>(order.data_ptr());
  const int E = w13.size(0), R = r, RB1 = i / 128, RB2 = h / 256;
  const int pb = (E + 31) / 32 * 32;
  const size_t plan_smem = (2 * E + 32) * sizeof(int);
  if (plan.numel() > 0) {
    const int NE = slot.size(0), ranks = plan.size(0);
    LaunchKernel(1, r <= 1024 ? std::max(pb, 256) : 1024, dev, plan_smem + (2 * NE + 2 * ranks + R) * sizeof(int))
      .enable_pdl(true)(pick_front_k, ids, R, E, RB1, RB2, ord, m, meta.size(0), static_cast<const int*>(slot.data_ptr()),
        static_cast<const int*>(local.data_ptr()), static_cast<const int*>(plan.data_ptr()), NE, NE / ranks, ranks,
        (int)plan.size(1), (int)rank, (int)bs, static_cast<int*>(lids.data_ptr()));
  } else if (r <= 2048) {
    LaunchKernel(1, std::max(pb, r > 1024 ? 1024 : 256), dev, plan_smem)(
      front_small_k, ids, R, E, RB1, RB2, ord, m, meta.size(0));
  } else {
    const int g = std::min<int64_t>(2L * sms, (r + 1023) / 1024);
    CHECK_CUDA(cudaMemsetAsync(m, 0, meta.size(0) * sizeof(int), LaunchKernel::resolve_device(dev)));
    LaunchKernel(g, 1024, dev, E * sizeof(int))(count_k, ids, R, E, m);
    LaunchKernel(1, pb, dev, plan_smem)(plan_k, m, E, RB1, RB2);
    LaunchKernel(g, 1024, dev)(scatter_k, ids, R, E, ord, m);
  }
  LaunchKernel(std::min<int64_t>(2048, r), 256, dev)
    .enable_pdl(true)(gather_k, static_cast<const uint4*>(x.data_ptr()), ord, m, E, R,
      static_cast<uint4*>(a.data_ptr()), zero_nonlocal ? static_cast<uint4*>(y.data_ptr()) : nullptr, h, topk);
  Maps mp;
  for (int k = 0; k < 2; k++) {
    const MarlinView v = marlin_view(k + 1, k ? h : 2 * i);
    const int64_t rows = E * (k ? i : h) / 16;
    mp.w[k] = marlin_map((k ? w2 : w13).data_ptr(), CU_TENSOR_MAP_DATA_TYPE_INT32, 128, 4, v, rows);
    mp.s[k] = marlin_map((k ? w2_scale : w13_scale).data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 64, 1, v, rows);
  }
  const Shape S = grouped_shape(mp, a, inter, E);
  runtime::set_max_dynamic_smem_per_device<grouped_k<Policy>>(dev, SMEM);
  LaunchKernel(sms, (NW + 4) * 32, dev, SMEM)
    .enable_pdl(true)(grouped_k<Policy>, mp, m, static_cast<const __nv_bfloat16*>(gs13.data_ptr()),
      static_cast<const __nv_bfloat16*>(gs2.data_ptr()), static_cast<__nv_bfloat16*>(inter.data_ptr()),
      static_cast<__nv_bfloat16*>(y.data_ptr()), ord, S);
}
}
namespace prefill {
SGL_DEVICE uint32_t bmulh(uint32_t a, uint32_t s, int h) {
  const __nv_bfloat162 sv = *reinterpret_cast<__nv_bfloat162*>(&s);
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), h ? __high2bfloat162(sv) : __low2bfloat162(sv));
  return *reinterpret_cast<uint32_t*>(&r);
}
constexpr float kSumScale = 0x1p103f;
template <bool L>
SGL_DEVICE void marlin_a(const uint8_t* wu, const uint8_t* su, int group, int lane, uint32_t* a) {
  const uint32_t F = 0x81C081C0u;
  const uint32_t w = *reinterpret_cast<const uint32_t*>(wu + 16 * lane + 4 * group);
  const uint32_t sw = *reinterpret_cast<const uint32_t*>(su + 8 * (lane >> 2) + 4 * (group >> 1));
  const uint32_t v = ((sw >> (8 * (group & 1))) & 0x00FF00FFu) << 4;
  const uint32_t h = L ? (__funnelshift_l(sw, sw, 4 + 24 * (group & 1)) & 0x0FF00FF0u) | 0x40004000u
                       : v | (((v + 0x7FF07FF0u) >> 1) & 0x40004000u);
  const uint32_t f0 = w & F, f1 = (w << 6) & F, f2 = ((w << 10) | (w >> 22)) & F, f3 = ((w << 4) ^ (w >> 4)) & F;
  a[0] = bmulh(f0, h, 0);
  a[1] = bmulh(f2, h, 1);
  a[2] = bmulh(f1, h, 0);
  a[3] = bmulh(f3, h, 1);
}
SGL_DEVICE void tma_2d_h(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint64_t pol) {
  asm volatile(
    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, "
    "%3}], [%4], %5;" ::"r"(dst),
    "l"(map), "r"(c0), "r"(c1), "r"(bar), "l"(pol)
    : "memory");
}
struct Policy {
  static constexpr int kTileGroup = 16;
  static constexpr bool kRotate = false;
  static constexpr bool kLean = true, kLeanAll = false;
  static SGL_DEVICE int group(int warp, int) { return warp % 4; }
  struct Units {
    int o[2], st;
  };
  static SGL_DEVICE Units units(int mode, int warp) {
    const int wg = warp / 4;
    return mode == 1 ? Units{{wg * 512, WQ / 2 + wg * 512}, 1024} : Units{{wg * 1024, wg * 1024 + 512}, 2048};
  }
  template <bool L = false>
  static SGL_DEVICE void fragment(const uint8_t* wb, const Units& u, int b, int kk, int group, int lane, uint32_t* a) {
    const int o = u.o[b] + kk * u.st;
    marlin_a<L>(wb + o, wb + WQ + o / 8, group, lane, a);
  }
  template <bool HINT = true>
  static SGL_DEVICE auto loader(const Maps&, const Shape&, int mode, int e, int rb, uint64_t pol) {
    return [=](const Maps& mp, const Shape& S, uint32_t dst, int c, uint32_t bar) {
      auto words = [&](uint32_t d, const CUtensorMap* m, int x, int y) {
        if constexpr (HINT) tma_2d_h(d, m, x, y, bar, pol);
        else tma_2d(d, m, x, y, bar);
      };
      const int y = 4 * (e * (mode == 1 ? S.C1 : S.C2) + c);
      if (mode == 1) {
        words(dst, &mp.w[0], 128 * rb, y);
        words(dst + WQ / 2, &mp.w[0], S.I + 128 * rb, y);
        tma_2d(dst + WQ, &mp.s[0], 128 * rb, y, bar);
        tma_2d(dst + WQ + WQ / 16, &mp.s[0], S.I + 128 * rb, y, bar);
      } else {
        words(dst, &mp.w[1], 256 * rb, y);
        tma_2d(dst + WQ, &mp.s[1], 256 * rb, y, bar);
      }
    };
  }
  struct WideUnit {
    int o, st;
  };
  static SGL_DEVICE WideUnit wide_unit(int mode, int warp) {
    const int wg = warp / 4;
    return mode == 1 ? WideUnit{wg * (WQ / 4), 512} : WideUnit{wg * 512, 1024};
  }
  template <bool L = false>
  static SGL_DEVICE void wide_fragment(
    const uint8_t* wb, const WideUnit& u, int kk, int group, int lane, uint32_t* a) {
    const int o = u.o + kk * u.st;
    marlin_a<L>(wb + o, wb + WQ / 2 + o / 8, group, lane, a);
  }
  static SGL_DEVICE void wide_load(
    const PairMaps& mp, const Shape& S, uint32_t dst, int mode, int e, int rb, int c, uint32_t bar) {
    const int y = 4 * (e * (mode == 1 ? S.C1 : S.C2) + c);
    if (mode == 1) {
      tma_2d(dst, &mp.wh[0], 64 * rb, y, bar);
      tma_2d(dst + WQ / 4, &mp.wh[0], S.I + 64 * rb, y, bar);
      tma_2d(dst + WQ / 2, &mp.sh[0], 64 * rb, y, bar);
      tma_2d(dst + WQ / 2 + WQ / 32, &mp.sh[0], S.I + 64 * rb, y, bar);
    } else {
      tma_2d(dst, &mp.wh[1], 128 * rb, y, bar);
      tma_2d(dst + WQ / 2, &mp.sh[1], 128 * rb, y, bar);
    }
  }
  static SGL_DEVICE void wait_rows(const int* cnt1, int jt, const Shape& S, int wide = 0) {
    const int* const cnt = &cnt1[jt];
    const int need = S.RB1 << wide;
    for (int n = 0; ld_acquire(cnt) < need; n++) {
      if (n == 1 << 24) asm volatile("trap;" ::: "memory");
      __nanosleep(128);
    }
  }
  static SGL_DEVICE float silu_mul(__nv_bfloat16 gate, __nv_bfloat16 up) {
    const float g = __bfloat162float(gate), u = __bfloat162float(up);
    float y;
    asm(
      "{\n.reg .f32 t;\nmul.f32 t, %1, 0fBFB8AA3B;\nex2.approx.f32 t, t;\nadd.f32 t, t, 0f3F800000;\n"
      "div.full.f32 t, %1, t;\nmul.f32 %0, t, %2;\n}"
      : "=f"(y)
      : "f"(g), "f"(u));
    return y;
  }
  static SGL_DEVICE int slot(const int64_t* slot_of, int row) { return slot_of != nullptr ? (int)slot_of[row] : row; }
  static SGL_DEVICE float global_scale(__nv_bfloat16 gs) { return __bfloat162float(gs) * 0x1p-119f * kSumScale; }
  static SGL_DEVICE uint32_t pack(float lo, float hi, float sc) { return pkbf(lo * sc, hi * sc); }
};
struct LeanPolicy : Policy {
  static constexpr bool kLean = false, kLeanAll = true;
  static SGL_DEVICE void fragment(const uint8_t* wb, const Units& u, int b, int kk, int group, int lane, uint32_t* a) {
    Policy::fragment<true>(wb, u, b, kk, group, lane, a);
  }
  static SGL_DEVICE void wide_fragment(
    const uint8_t* wb, const WideUnit& u, int kk, int group, int lane, uint32_t* a) {
    Policy::wide_fragment<true>(wb, u, kk, group, lane, a);
  }
};
__global__ void plan_k(int* __restrict__ meta, int E, int rb1, int rb2, int cap, int wide) {
  extern __shared__ int sh[];
  if (threadIdx.x < E) sh[threadIdx.x] = meta[threadIdx.x];
  __syncthreads();
  plan_blk(meta, sh, E, rb1, rb2, cap, wide != 0);
}
__global__ void __launch_bounds__(1024) scatter_k(const int* __restrict__ ids, int R, int E,
  int64_t* __restrict__ order, int* __restrict__ meta, int* pos, int pos_base) {
  scatter_routes<true>(ids, R, E, order, meta, pos, pos_base);
}
__global__ void __launch_bounds__(256) gather_k(const uint4* __restrict__ x, const int64_t* __restrict__ order,
  const int* __restrict__ meta, int E, uint4* __restrict__ a, int H, int topk) {
  GDC_WAIT();
  const int n = meta[m_start(E) + E - 1] + meta[E - 1];
  const int H8 = H / 8;
  for (int r = blockIdx.x; r < n; r += gridDim.x) {
    const uint4* in = x + order[r] / topk * H8;
    for (int c = threadIdx.x; c < H8; c += blockDim.x) a[(int64_t)r * H8 + c] = __ldg(in + c);
  }
}
inline constexpr int64_t kPairMinRoutes = 16384;
inline CUtensorMap marlin_map(TensorView t, int elem, uint32_t box) {
  const cuuint64_t row_bytes = t.size(2) * (elem == 8 ? 4 : 1);
  return make_map(t.data_ptr(), elem == 8 ? CU_TENSOR_MAP_DATA_TYPE_UINT64 : CU_TENSOR_MAP_DATA_TYPE_UINT8,
    {row_bytes / elem, (cuuint64_t)(t.size(0) * t.size(1))}, {row_bytes}, {box, 4});
}
inline void run(TensorView x, TensorView topk_ids, TensorView w13, TensorView s13, TensorView w2, TensorView s2,
  TensorView gs13, TensorView gs2, TensorView meta, TensorView order, TensorView a, TensorView inter, TensorView pos,
  int64_t pos_base, tvm::ffi::Optional<TensorView> lean) {
  using namespace host;
  const int64_t topk = topk_ids.size(1), r = x.size(0) * topk, i = inter.size(1);
  const DLDevice dev = x.device();
  int* m = static_cast<int*>(meta.data_ptr());
  const int* ids = static_cast<const int*>(topk_ids.data_ptr());
  auto* ord = static_cast<int64_t*>(order.data_ptr());
  const int Ei = w13.size(0), R = r, RB1 = i / 128, RB2 = x.size(1) / 256, sms = runtime::get_sm_count(dev.device_id),
    cap = std::min(a.size(0), r), g = std::min<int64_t>(2L * sms, (r + 1023) / 1024);
  const bool pair = r >= kPairMinRoutes && RB1 % 2 == 0 && RB2 % 2 == 0 && sms >= 2;
  const bool wide = pair;
  LaunchKernel(g, 1024, dev, Ei * sizeof(int))(count_k, ids, R, Ei, m);
  LaunchKernel(1, (Ei + 31) / 32 * 32, dev, (2 * Ei + 32) * sizeof(int))(plan_k, m, Ei, RB1, RB2, (int)cap, (int)wide);
  LaunchKernel(g, 1024, dev)(scatter_k, ids, R, Ei, ord, m, static_cast<int*>(pos.data_ptr()), pos_base);
  LaunchKernel(std::min<int64_t>(2048, r), 256, dev)
    .enable_pdl(true)(gather_k, static_cast<const uint4*>(x.data_ptr()), ord, m, Ei, static_cast<uint4*>(a.data_ptr()),
      x.size(1), topk);
  PairMaps mp;
  mp.w[0] = marlin_map(w13, 8, 128);
  mp.s[0] = marlin_map(s13, 1, 128);
  mp.w[1] = marlin_map(w2, 8, 256);
  mp.s[1] = marlin_map(s2, 1, 256);
  for (int k = 0; k < 2; k++) {
    mp.x256[k] = row_map(k ? inter.data_ptr() : a.data_ptr(), k ? i : a.size(1), a.size(0), 256);
    mp.wh[k] = marlin_map(k ? w2 : w13, 8, 64 << k);
    mp.sh[k] = marlin_map(k ? s2 : s13, 1, 64 << k);
  }
  Shape S = grouped_shape(mp, a, inter, Ei);
  if (lean.has_value()) S.lean = static_cast<const int*>(lean.value().data_ptr());
  const auto* g1 = static_cast<const __nv_bfloat16*>(gs13.data_ptr());
  const auto* g2 = static_cast<const __nv_bfloat16*>(gs2.data_ptr());
  auto* o1 = static_cast<__nv_bfloat16*>(inter.data_ptr());
  auto* o2 = static_cast<__nv_bfloat16*>(a.data_ptr());
  const int64_t* slot_of = nullptr;
  if (pair) {
    runtime::set_max_dynamic_smem_per_device<grouped_k<Policy, true>>(dev, SMEM_WIDE);
    LaunchKernel(sms & ~1, (NW + 4) * 32, dev, SMEM_WIDE)
        .enable_cluster(dim3{2, 1, 1})(grouped_k<Policy, true>, mp, m, g1, g2, o1, o2, slot_of, S);
    if (lean.has_value()) {
      runtime::set_max_dynamic_smem_per_device<grouped_k<LeanPolicy, true>>(dev, SMEM_WIDE);
      LaunchKernel(sms & ~1, (NW + 4) * 32, dev, SMEM_WIDE)
          .enable_cluster(dim3{2, 1, 1})(grouped_k<LeanPolicy, true>, mp, m, g1, g2, o1, o2, slot_of, S);
    }
  } else {
    runtime::set_max_dynamic_smem_per_device<grouped_k<Policy>>(dev, SMEM);
    LaunchKernel(sms, (NW + 4) * 32, dev, SMEM).enable_pdl(true)(grouped_k<Policy>, mp, m, g1, g2, o1, o2, slot_of, S);
  }
}
}
}
