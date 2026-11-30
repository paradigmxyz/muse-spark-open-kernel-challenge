# NOTICE: gauravjain14 / OKC kernel-contest team, Apache-2.0.
# SPDX-SnippetBegin
# SPDX-SnippetCopyrightText: 2026 gauravjain14 / OKC kernel-contest team
# SPDX-License-Identifier: Apache-2.0
# Source: 10_b1_latency_trims_stack/build.py, SRC/_XD_SRC/XE_SRC.
# Changes: stock numerics, shared gather, default variants and operand lists.
SOURCE=r"""


#define WGMMA_OUT4(T,D,I) T(D[I]),T(D[I+1]),T(D[I+2]),T(D[I+3])
#define WGMMA_OUT16(T,D) WGMMA_OUT4(T,D,0),WGMMA_OUT4(T,D,4),WGMMA_OUT4(T,D,8),WGMMA_OUT4(T,D,12)
#define WGMMA_OUT32(T,D) WGMMA_OUT16(T,D),WGMMA_OUT4(T,D,16),WGMMA_OUT4(T,D,20),WGMMA_OUT4(T,D,24),WGMMA_OUT4(T,D,28)
#define WGMMA_OUT36(T,D) WGMMA_OUT32(T,D),WGMMA_OUT4(T,D,32)
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
typedef long long i64;
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(u32 dst, const void* src, int bytes) {
 asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ u32 e4m3x2(float lo, float hi) {
 u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return (u32)r;
}
__device__ __forceinline__ u32 e4m3x4(float a, float b, float c, float d) { return e4m3x2(a, b) | (e4m3x2(c, d) << 16); }
__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ u16 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) { u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void reg_fence(float (&r)[N]) {
#pragma unroll
 for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
__device__ __forceinline__ u64 gdesc(u32 addr, u32 lbo, u32 sbo, u32 mode) {
 return (u64)((addr & 0x3FFFFu) >> 4) | ((u64)(lbo >> 4) << 16) | ((u64)(sbo >> 4) << 32) | ((u64)mode << 62);
}
#define WG_N64_OPERANDS(OUTPUT,PREDICATE) \
 asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, " PREDICATE ", 0;\n" \
  "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " \
  "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n" \
  : WGMMA_OUT32(OUTPUT,d) \
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
template <int ACC> __device__ __forceinline__ void wg_n64(float (&d)[32], const u32 (&a)[4], u64 desc) {
 if constexpr(ACC) WG_N64_OPERANDS("+f","1")
  else WG_N64_OPERANDS("=f","0")
}
#undef WG_N64_OPERANDS
#define WG_N72_OPERANDS(OUTPUT,PREDICATE) \
 asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, " PREDICATE ", 0;\n" \
  "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 " \
  "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n" \
  : WGMMA_OUT36(OUTPUT,d) \
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
template <int ACC> __device__ __forceinline__ void wg_n72(float (&d)[36], const u32 (&a)[4], u64 desc) {
 if constexpr(ACC) WG_N72_OPERANDS("+f","1")
  else WG_N72_OPERANDS("=f","0")
}
#undef WG_N72_OPERANDS
__device__ __forceinline__ void ldsm4t(u32 addr, u32& a, u32& b, u32& c, u32& d) {
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
  : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr) : "memory");
}
__device__ __forceinline__ void stsm4(u32 addr, u32 a, u32 b, u32 c, u32 d) {
 asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
namespace XD {
#define WGH_N64_OPERANDS(OUTPUT,PREDICATE) \
 asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, " PREDICATE ", 0;\n" \
  "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 " \
  "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1;\n}\n" \
  : WGMMA_OUT16(OUTPUT,d) \
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
template <int ACC> __device__ __forceinline__ void wgh_n64(u32 (&d)[16], const u32 (&a)[4], u64 desc) {
 if constexpr(ACC) WGH_N64_OPERANDS("+r","1")
  else WGH_N64_OPERANDS("=r","0")
}
#undef WGH_N64_OPERANDS
__device__ __forceinline__ u32 wh_cvt(float hi, float lo) { u32 d; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo)); return d; }
__device__ __forceinline__ u32 wh_max(u32 a, u32 b) { u32 d; asm("max.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ u32 wh_fma(u32 a, u32 b, u32 c) { u32 d; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
__device__ __forceinline__ float wh_lo(u32 h) {
 float f; asm("{\n.reg .f16 t0, t1;\nmov.b32 {t0, t1}, %1;\ncvt.f32.f16 %0, t0;\n}" : "=f"(f) : "r"(h)); return f;
}
__device__ __forceinline__ float wh_hi(u32 h) {
 float f; asm("{\n.reg .f16 t0, t1;\nmov.b32 {t0, t1}, %1;\ncvt.f32.f16 %0, t1;\n}" : "=f"(f) : "r"(h)); return f;
}
struct WGS { float o[36]; float m[2]; };
struct WGC { u64 kd; u64 vd; u32 ldsm; u32 stsm; };
__device__ __forceinline__ void wg_setup(WGS& w, WGC& c, u32 rb, u32 vb, int h, int wgw, int lane) {
#pragma unroll
 for (int i = 0; i < 36; ++i) w.o[i] = 0.f;
 w.m[0] = w.m[1] = __int_as_float(0xff800000);
 const int k = lane >> 3, r = lane & 7;
 c.kd = gdesc(rb + h * 64, 16, 1024, 1);
 c.vd = gdesc(vb, 128, 256, 0);
 c.ldsm = rb + 8192 + (8 * k + r) * 128 + (((h * 4 + wgw) ^ r) << 4);
 c.stsm = vb + (2 * wgw + (k & 1)) * 256 + (k >> 1) * 128 + r * 16;
}
__device__ __forceinline__ void wg_ones(u8* vt, int tw, int nblk = 2) {
 for (int i = tw; i < nblk * 16; i += 128) {
  const int blk = i >> 4, part = i & 15;
  *(uint4*)(vt + blk * 2304 + 2048 + part * 16) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
 }
}
struct XNop { __device__ __forceinline__ void operator()() const {} };
template <class PRE = XNop, class PVF = XNop, int VAR = 0>
__device__ __forceinline__ void xd_tile(WGS& w, const WGC& c, const u32 (&qa)[2][4], u32 st, int q, int barid,
 bool need_mask, const int (&lo)[2], const int (&hi)[2], float sc,
 PRE pre = PRE(), PVF pvf = PVF()) {
 constexpr int NW = 16;
 constexpr bool B16 = VAR == 5 || VAR == 6 || VAR == 7;
 u32 sh[NW];
 float s[B16 ? 1 : 32];
 const u64 dk = c.kd + (st >> 4);
 wg_fence();
 wg_n64<0>(*(float(*)[32])s, qa[0], dk);
 wg_n64<1>(*(float(*)[32])s, qa[1], dk + 2);
 wg_commit();
 {
  u32 x[2][4];
#pragma unroll
  for (int nb = 0; nb < 2; ++nb) ldsm4t(c.ldsm + st + nb * 4096, x[nb][0], x[nb][1], x[nb][2], x[nb][3]);
#pragma unroll
  for (int nb = 0; nb < 2; ++nb)
   stsm4(c.stsm + nb * 2304, prmt(x[nb][0], x[nb][1], 0x6420), prmt(x[nb][0], x[nb][1], 0x7531),
    prmt(x[nb][2], x[nb][3], 0x6420), prmt(x[nb][2], x[nb][3], 0x7531));
 }
 wg_wait<0>();
 reg_fence(s);
 float alpha[2];
 u32 pa[2][4];
 if (need_mask) {
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
   for (int rh = 0; rh < 2; ++rh)
#pragma unroll
    for (int e = 0; e < 2; ++e) {
     const int tt = 8 * i + 2 * q + e;
     if (tt < lo[rh] || tt >= hi[rh]) s[4 * i + 2 * rh + e] = __int_as_float(0xff800000);
    }
 }
#pragma unroll
 for (int j = 0; j < NW; ++j) sh[j] = wh_cvt(s[2 * j + 1], s[2 * j]);
 u32 m0[4], m1[4];
#pragma unroll
 for (int j = 0; j < 4; ++j) { m0[j] = wh_max(sh[4 * j], sh[4 * j + 2]); m1[j] = wh_max(sh[4 * j + 1], sh[4 * j + 3]); }
 m0[0] = wh_max(wh_max(m0[0], m0[1]), wh_max(m0[2], m0[3]));
 m1[0] = wh_max(wh_max(m1[0], m1[1]), wh_max(m1[2], m1[3]));
 u32 mm = wh_max(prmt(m0[0], m1[0], 0x5410), prmt(m0[0], m1[0], 0x7632));
 mm = wh_max(mm, __shfl_xor_sync(0xffffffffu, mm, 1));
 mm = wh_max(mm, __shfl_xor_sync(0xffffffffu, mm, 2));
 const float mt[2] = {wh_lo(mm), wh_hi(mm)};
 u32 bias[2];
#pragma unroll
 for (int rh = 0; rh < 2; ++rh) {
  const float mnew = fmaxf(w.m[rh], ceilf(mt[rh] * sc * 8.f) * 0.125f);
  const float ms = mnew == __int_as_float(0xff800000) ? 0.f : mnew;
  alpha[rh] = ex2(w.m[rh] - ms);
  w.m[rh] = mnew;
  bias[rh] = wh_cvt(1144.f - 8.f * ms, 1144.f - 8.f * ms);
 }
 const u32 sc8 = wh_cvt(8.f * sc, 8.f * sc);
 u32 yb[NW];
#pragma unroll
 for (int j = 0; j < NW; ++j) yb[j] = wh_max(wh_fma(sh[j], sc8, bias[j & 1]), 0x64006400u);
#pragma unroll
 for (int nb = 0; nb < 2; ++nb) {
  pa[nb][0] = prmt(yb[8 * nb + 0], yb[8 * nb + 2], 0x6420);
  pa[nb][1] = prmt(yb[8 * nb + 1], yb[8 * nb + 3], 0x6420);
  pa[nb][2] = prmt(yb[8 * nb + 4], yb[8 * nb + 6], 0x6420);
  pa[nb][3] = prmt(yb[8 * nb + 5], yb[8 * nb + 7], 0x6420);
 }
 fence_async();
 bar_sync(barid, 128);
 pre();
 float t[36];
 wg_fence();
 wg_n72<0>(t, pa[0], c.vd);
 wg_n72<1>(t, pa[1], c.vd + (2304 >> 4));
 wg_commit();
 pvf();
 wg_wait<0>();
 reg_fence(t);
#pragma unroll
 for (int i = 0; i < 36; ++i) w.o[i] = fmaf(w.o[i], alpha[(i >> 1) & 1], t[i]);
}
template <int QV,bool SW=false>
__device__ __forceinline__ void xd_tile2(WGS& w, const WGC& c, const u32 (&qa)[2][4], u32 st0, u32 st1, int q, int barid,
 bool need_mask, int hi0, int hi1, float sc,int low0=0,int low1=0) {
 u32 sh[32];
 const u64 dk0 = c.kd + (st0 >> 4), dk1 = c.kd + (st1 >> 4);
 auto vt = [&](u32 st, int blk) {
  u32 x[2][4];
#pragma unroll
  for (int nb = 0; nb < 2; ++nb) ldsm4t(c.ldsm + st + nb * 4096, x[nb][0], x[nb][1], x[nb][2], x[nb][3]);
#pragma unroll
  for (int nb = 0; nb < 2; ++nb)
   stsm4(c.stsm + (blk + nb) * 2304, prmt(x[nb][0], x[nb][1], 0x6420), prmt(x[nb][0], x[nb][1], 0x7531),
    prmt(x[nb][2], x[nb][3], 0x6420), prmt(x[nb][2], x[nb][3], 0x7531));
 };
 wg_fence();
 wgh_n64<0>(*(u32(*)[16])&sh[0], qa[0], dk0);
 wgh_n64<1>(*(u32(*)[16])&sh[0], qa[1], dk0 + 2);
 wgh_n64<0>(*(u32(*)[16])&sh[16], qa[0], dk1);
 wgh_n64<1>(*(u32(*)[16])&sh[16], qa[1], dk1 + 2);
 wg_commit();
 vt(st0, 0);
 vt(st1, 2);
 wg_wait<0>();
#pragma unroll
 for (int j = 0; j < 32; ++j) asm volatile("" : "+r"(sh[j]) :: "memory");
 if (need_mask) {
#pragma unroll
  for (int i = 0; i < 16; ++i)
#pragma unroll
   for (int rh = 0; rh < 2; ++rh) {
    const int tt = 8 * (i & 7) + 2 * q, hv = i < 8 ? hi0 : hi1;
    u32 v = sh[2 * i + rh];
    const int lv=(i<8?low0:low1)+2*((threadIdx.x>>5)&3)+rh;
    if (tt >= hv || (SW && tt<lv)) v = (v & 0xffff0000u) | 0xfc00u;
    if (tt + 1 >= hv || (SW && tt+1<lv)) v = (v & 0x0000ffffu) | 0xfc000000u;
    sh[2 * i + rh] = v;
   }
 }
 u32 m0 = wh_max(wh_max(sh[0], sh[2]), wh_max(sh[4], sh[6])), m1 = wh_max(wh_max(sh[1], sh[3]), wh_max(sh[5], sh[7]));
#pragma unroll
 for (int j = 8; j < 32; j += 8) {
  m0 = wh_max(m0, wh_max(wh_max(sh[j], sh[j + 2]), wh_max(sh[j + 4], sh[j + 6])));
  m1 = wh_max(m1, wh_max(wh_max(sh[j + 1], sh[j + 3]), wh_max(sh[j + 5], sh[j + 7])));
 }
 u32 mm = wh_max(prmt(m0, m1, 0x5410), prmt(m0, m1, 0x7632));
 mm = wh_max(mm, __shfl_xor_sync(0xffffffffu, mm, 1));
 mm = wh_max(mm, __shfl_xor_sync(0xffffffffu, mm, 2));
 const float mt[2] = {wh_lo(mm), wh_hi(mm)};
 float alpha[2];
 u32 bias[2];
#pragma unroll
 for (int rh = 0; rh < 2; ++rh) {
  const float mnew = fmaxf(w.m[rh], ceilf(mt[rh] * sc * 8.f) * 0.125f);
  const float ms = mnew == __int_as_float(0xff800000) ? 0.f : mnew;
  alpha[rh] = ex2(w.m[rh] - ms);
  w.m[rh] = mnew;
  bias[rh] = wh_cvt(1144.f - 8.f * ms, 1144.f - 8.f * ms);
 }
 const u32 sc8 = wh_cvt(8.f * sc, 8.f * sc);
#pragma unroll
 for (int j = 0; j < 32; ++j) sh[j] = wh_max(wh_fma(sh[j], sc8, bias[j & 1]), 0x64006400u);
 u32 pa[4][4];
#pragma unroll
 for (int nb = 0; nb < 4; ++nb) {
  pa[nb][0] = prmt(sh[8 * nb + 0], sh[8 * nb + 2], 0x6420);
  pa[nb][1] = prmt(sh[8 * nb + 1], sh[8 * nb + 3], 0x6420);
  pa[nb][2] = prmt(sh[8 * nb + 4], sh[8 * nb + 6], 0x6420);
  pa[nb][3] = prmt(sh[8 * nb + 5], sh[8 * nb + 7], 0x6420);
 }
 fence_async();
 bar_sync(barid, 128);
 float t[36];
 wg_fence();
 wg_n72<0>(t, pa[0], c.vd);
 wg_n72<1>(t, pa[1], c.vd + (2304 >> 4));
 wg_n72<1>(t, pa[2], c.vd + (2 * 2304 >> 4));
 wg_n72<1>(t, pa[3], c.vd + (3 * 2304 >> 4));
 wg_commit();
 wg_wait<0>();
 reg_fence(t);
#pragma unroll
 for (int i = 0; i < 36; ++i) w.o[i] = fmaf(w.o[i], alpha[(i >> 1) & 1], t[i]);
}
template <bool B_> struct W2B { static constexpr bool v = B_; };
struct XP {
 const u16* qkv; const i64* cache_loc; const int* seq_lens;
 u8* k_cache; u8* v_cache; const float* k_scale; const float* v_scale;
 const int* page_table; u16* out; float* ws; int* counters;
 i64 B, max_pages, hkv, qkv_stride, G, ptn;
 float sm_scale_log2; int comb_bytes; int hq; int pad;
 u64* tr;
 double inv_g;
 i64 nu32;
 int* srtws; i64 srtmax;
};
__device__ __forceinline__ int xd_atom_relaxed(int* p, int v) {
 int old; asm volatile("atom.add.relaxed.gpu.global.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory"); return old;
}
__device__ __forceinline__ void xd_fence_acqrel() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
__device__ __forceinline__ int xd_ld_acquire(const int* p) {
 int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ i64 xd_fdiv(i64 a, i64 d) { return (i64)((double)a / (double)d); }
__device__ __forceinline__ void xd_prefetch_l2_last(const void* a) {
 asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(a));
}
__device__ __forceinline__ void cp16zp(u32 dst, const void* src, bool v, u64 pol) {
 asm volatile("{\n.reg .pred q;\nsetp.eq.b32 q, %2, 0;\ncp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, q, %3;\n}\n"
  :: "r"(dst), "l"(src), "r"((int)v), "l"(pol) : "memory");
}
__device__ __forceinline__ u64 w11_pol() {
 u64 p_; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p_)); return p_;
}
template<int L>
__device__ __forceinline__ uint2 xd_gate(const XP& p, int hp, int b, int r, int c4) {
 const int j = r >> 4, hl = r & 15;
 return __ldg((const uint2*)(p.qkv + ((i64)b * L + (L==1 ? 0 : j)) * p.qkv_stride + (i64)(p.hq + 2 * p.hkv) * 64
   + (i64)(hp * 16 + hl) * 64 + c4 * 4));
}
__device__ __forceinline__ float xc_tanh(float x) { float y; asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float xc_sig(float x) { return fmaf(0.5f, xc_tanh(0.5f * x), 0.5f); }
template<int L>
__device__ __forceinline__ void xc_epi16(const XP& p, int hp, int b, int r, int c4, float4 acc, float inv, uint2 gr,
 bool store = true) {
 const float a0 = bf2f(f2bf(acc.x * inv)), a1 = bf2f(f2bf(acc.y * inv)), a2 = bf2f(f2bf(acc.z * inv)), a3 = bf2f(f2bf(acc.w * inv));
 float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
#pragma unroll
 for (int off = 1; off < 16; off <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
 if (!store || (L==1 && r>=16)) return;
 const float rs = rsqrtf(ss * (1.0f / 64) + 1e-5f);
 const float y0 = a0 * rs * xc_sig(bf2f(gr.x & 0xffff)), y1 = a1 * rs * xc_sig(bf2f(gr.x >> 16));
 const float y2 = a2 * rs * xc_sig(bf2f(gr.y & 0xffff)), y3 = a3 * rs * xc_sig(bf2f(gr.y >> 16));
 const int j = r >> 4, hl = r & 15;
 if(L==8 || j==0) *(uint2*)(p.out + ((i64)b * L + (L==1 ? 0 : j)) * (p.hq * 64) + (i64)(hp * 16 + hl) * 64 + c4 * 4) =
  make_uint2((u32)f2bf(y0) | ((u32)f2bf(y1) << 16), (u32)f2bf(y2) | ((u32)f2bf(y3) << 16));
}
__device__ __forceinline__ void xd_b1_combine(const XP& p,float* red,int P,int r,float vsc) {
 const int tid=threadIdx.x,c4=tid&15,warp=tid>>5;
 float mx=__int_as_float(0xff800000),ls=0.f;
 float4 a=make_float4(0,0,0,0);
 for(int pp=tid>>4;pp<P;pp+=32) {
  const u8* w=(const u8*)(p.ws+(i64)pp*128*34);
  const float* ml=(const float*)(w+16384);
  float m=__ldcg(ml+r),l=__ldcg(ml+128+r),mn=fmaxf(mx,m);
  float ms=mn==__int_as_float(0xff800000)?0.f:mn;
  float old=ex2(mx-ms),wt=l*ex2(m-ms);
  uint2 x=__ldcg((const uint2*)(w+r*128+c4*8));
  a.x=a.x*old+wh_lo(x.x)*wt;a.y=a.y*old+wh_hi(x.x)*wt;
  a.z=a.z*old+wh_lo(x.y)*wt;a.w=a.w*old+wh_hi(x.y)*wt;
  ls=ls*old+wt;mx=mn;
 }
 float m=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,16));
 if(!(tid&31)) red[1280+warp]=m;
 __syncthreads();
 m=red[1280+c4];
#pragma unroll
 for(int off=1;off<16;off<<=1) m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,off));
 float wt=ex2(mx-(m==__int_as_float(0xff800000)?0.f:m));
 a.x*=wt;a.y*=wt;a.z*=wt;a.w*=wt;ls*=wt;
 a.x+=__shfl_xor_sync(0xffffffffu,a.x,16);a.y+=__shfl_xor_sync(0xffffffffu,a.y,16);
 a.z+=__shfl_xor_sync(0xffffffffu,a.z,16);a.w+=__shfl_xor_sync(0xffffffffu,a.w,16);
 ls+=__shfl_xor_sync(0xffffffffu,ls,16);
 float4* sums=(float4*)red;
 if(!(tid&16)) { sums[warp*16+c4]=a;red[1024+warp*16+c4]=ls; }
 __syncthreads();
 if(tid<32) {
  a=sums[c4];ls=red[1024+c4];
#pragma unroll 4
  for(int w=1;w<16;++w) {
   float4 x=sums[w*16+c4];a.x+=x.x;a.y+=x.y;a.z+=x.z;a.w+=x.w;
   ls+=red[1024+w*16+c4];
  }
  xc_epi16<8>(p,0,0,r,c4,a,ls>0?vsc/ls:0.f,xd_gate<8>(p,0,0,r,c4),tid<16);
 }
 __syncthreads();
}
__device__ __forceinline__ u32 b1_stock_k(const u16* raw,const float* rot=nullptr,int col=0,int bm=0) {
 float x[4],a[4];
#pragma unroll
 for(int i=0;i<4;++i) { x[i]=bf2f(raw[i]);a[i]=__fmul_rn(x[i],x[i]); }
 float sum;
 if(bm) {
  float v=__fmaf_rn(x[0],x[0],__fmul_rn(x[1],x[1]));
  float w=__fmaf_rn(x[2],x[2],__fmul_rn(x[3],x[3]));
  if(bm==8) v=__fadd_rn(v,w);
#pragma unroll
  for(int d=8;d;d>>=1) {
   v=__fadd_rn(v,__shfl_xor_sync(0xffffffffu,v,d,16));
   w=__fadd_rn(w,__shfl_xor_sync(0xffffffffu,w,d,16));
  }
  sum=bm==8?v:__fadd_rn(v,w);
 } else {
#pragma unroll
  for(int d=4;d;d>>=1)
#pragma unroll
   for(int i=0;i<4;++i) a[i]=__fadd_rn(a[i],__shfl_xor_sync(0xffffffffu,a[i],d,16));
  sum=__fadd_rn(__fadd_rn(a[0],a[2]),__fadd_rn(a[1],a[3]));
  sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffffu,sum,8,16));
 }
 const float var=__fmaf_rn(sum,1.f/64.f,1e-5f);
 float rs;asm("rsqrt.approx.ftz.f32 %0,%1;":"=f"(rs):"f"(var));
#pragma unroll
 for(int i=0;i<4;++i) x[i]=bf2f(f2bf(__fmul_rn(x[i],rs)));
 if(rot) {
#pragma unroll
  for(int i=0;i<4;i+=2) {
   float c=__ldg(rot+(col+i)/2),s=__ldg(rot+32+(col+i)/2),a=x[i],b=x[i+1];
   x[i]=bf2f(f2bf(__fmaf_rn(a,c,-__fmul_rn(b,s))));
   x[i+1]=bf2f(f2bf(__fmaf_rn(b,c,__fmul_rn(a,s))));
  }
 }
 return e4m3x4(x[0],x[1],x[2],x[3]);
}
template <int L,int DST,bool B1=false,bool SW=false,bool SMALL=false>
__device__ __forceinline__ void xd_v8f(const XP& p) {
 constexpr int R = 128, TT = 64, STG = 16384, PFS = 8, PTW = 80, NVB = 4;
 constexpr int NEWW = (B1||SW) ? 256 : 512, OVH = (B1||SW) ? 0 : 1024, PD = DST;
 constexpr int SLOT = 128 * ((B1||SW) ? 34 : 66), NSLOT = (B1||SW) ? 1 : 2;
 static_assert(DST >= 4 && PFS >= PD + 2, "ring / page-table ring");
 extern __shared__ __align__(1024) u8 smx[];
 const u32 rb = (smem_u32(smx) + 1023u) & ~1023u;
 u8* ring = smx + (rb - smem_u32(smx));
 u8* vtb = ring + 2 * DST * STG;
 int* ptq = (int*)(vtb + 4 * NVB * 2304);
 u8* newraw = (u8*)(ptq + 2 * PFS * PTW);
 float* red8 = (float*)(newraw + 2048);
 i64* pre = (i64*)(red8 + 512);
 int* sq = (int*)(pre + 257);
 int* misc = sq + 256;
 const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
 const int li = warp >> 3, wl = warp & 7, h = wl >> 2, mt = wl & 3;
 const int wg = li * 2 + h;
 const int hp = blockIdx.y, c = blockIdx.x;
 const int B = B1 ? 1 : (int)p.B, G = (int)p.G, hq = p.hq;
 const int rowbytes = (int)p.hkv * 64;
 const int qh = hp * 16 + h * 8 + g;
 const u32 lring = rb + li * DST * STG;
 const u32 vt0 = smem_u32(vtb) + wg * NVB * 2304;;
 wg_ones(vtb + wg * NVB * 2304, tid & 127, NVB);
 fence_async();
 if (warp == 1) {
  const u64 rbt = (u64)p.hkv * 64;
  u64 rb_[5], re_[5];
  rb_[0] = (u64)p.k_cache; re_[0] = rb_[0] + (u64)(u32)p.pad * rbt;
  rb_[1] = (u64)p.v_cache; re_[1] = rb_[1] + (u64)(u32)p.pad * rbt;
  rb_[2] = (u64)p.page_table; re_[2] = rb_[2] + (u64)p.ptn * 4ull;
  rb_[3] = (u64)p.qkv; re_[3] = rb_[3] + (u64)p.B * L * p.qkv_stride * 2ull;
  rb_[4] = (u64)p.out; re_[4] = rb_[4] + (u64)p.B * L * p.hq * 64 * 2ull;
  int i_ = (int)blockIdx.x + (int)p.G * lane;
  u64 a_ = 0ull;
  bool on_ = false;
#pragma unroll
  for (int r_ = 0; r_ < (1 == 2 ? 2 : 5); ++r_) {
   const u64 lo_ = rb_[r_] & ~0x1fffffull;
   const int n_ = re_[r_] > rb_[r_] ? (int)((re_[r_] - lo_ + 0x1fffffull) >> 21) : 0;
   const bool h_ = !on_ && i_ >= 0 && i_ < n_;
   u64 x_ = lo_ + ((u64)(i_ > 0 ? i_ : 0) << 21);
   x_ = x_ < rb_[r_] ? rb_[r_] : x_;
   a_ = h_ ? x_ : a_;
   on_ = on_ || h_;
   i_ -= n_;
  }
  asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %1, 0;\n @q prefetch.global.L2 [%0];\n}\n" :: "l"(a_), "r"((unsigned)on_));
 }
 const float ksc = __ldg(p.k_scale), vsc = __ldg(p.v_scale);
 if (warp == 0) {
  i64 run_ = 0;
  for (int b0 = 0; b0 < B; b0 += 32) {
   const int b = b0 + lane;
   i64 u = 0;
   if (b < B) {
    const int s = max(0, __ldg(p.seq_lens + b) - L);
    sq[b] = SW ? min(s,2047) : s;
    if(SW) sq[128+b]=max(0,s-2047);
    u = (i64)sq[b] + NEWW + OVH;
   }
   i64 x = u;
#pragma unroll
   for (int o = 1; o < 32; o <<= 1) { const i64 y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
   if (b < B) pre[b] = run_ + x - u;
   run_ += __shfl_sync(0xffffffffu, x, 31);
  }
  if (lane == 0) pre[B] = run_;;
 }
 __syncthreads();
 const i64 NU = pre[B];
 constexpr bool vfast = false;
 const uint4 vg = make_uint4(0u, 0u, 0u, 0u);
 i64 c0, c1;
 if (vfast) { c0 = (i64)vg.x; c1 = (i64)vg.y; }
 else if (NU <= (i64)p.nu32) {
  c0 = (i64)(((u32)c * (u32)NU) / (u32)G); c1 = (i64)(((u32)(c + 1) * (u32)NU) / (u32)G);
 } else { c0 = (i64)c * NU / G; c1 = (i64)(c + 1) * NU / G; };
 // SW owns one request/CTA: compact slot zero, even for padded requests.
 const u32 swP=SW?(u32)G/(u32)B:1,swB=SW?(u32)c/swP:0;
 if(SW) {
  const u32 n=(u32)sq[swB]+NEWW;
  c0=pre[swB]+n*(c%swP)/swP;c1=pre[swB]+n*(c%swP+1)/swP;
 }
 int b_begin = 0;
 if (vfast) b_begin = (int)vg.z;
 else if (c0 < c1) {
  for (int b0 = 1; b0 < B; b0 += 32) {
   const int bb = b0 + lane;
   b_begin += __popc(__ballot_sync(0xffffffffu, bb < B && pre[bb] <= c0));
  }
 } else b_begin = B;
 if(SW) b_begin=swB;
 const int cch = lane & 7, cisv = (lane >> 3) & 1, tsel = lane >> 4;
 const int tq0 = wl + 8 * tsel;
 const u64 csrc = (u64)(cisv ? p.v_cache : p.k_cache) + hp * 128 + cch * 16;
 const u32 cdst0 = lring + cisv * (TT * 128) + tq0 * 128 + ((cch ^ wl) << 4);
 const u32 ptq_l = smem_u32(ptq + li * PFS * PTW);
 const u64 w11p = w11_pol();
 int partial_cnt = 0, first_seg = 1;
 int pb[2] = {-1, -1};
 const float sc = p.sm_scale_log2 * ksc;
 for (int b = b_begin; b < (SW?b_begin+1:B); ++b) {
  if (pre[b] >= c1) break;
  const i64 P0 = pre[b];
  const int seq = sq[b];
  const i64 NUb = (i64)seq + NEWW;
  const i64 u0 = max(max(c0, P0) - P0 - OVH, 0LL), u1 = min(c1, P0 + OVH + NUb) - P0 - OVH;
  const int npast = (int)max(0LL, min(u1, (i64)seq) - u0);
  const bool has_new = u1 == NUb;
  const bool complete = !SW && max(c0, P0) == P0 && has_new;
  const int ntp = (npast + TT - 1) / TT;
  const int my_n = ntp > li ? (ntp - li + 1) >> 1 : 0;;
  const i64 eb = (i64)b * p.max_pages + u0 + (SW?sq[128+b]:0);
  const int shift = (int)(eb & 3);
  const int* ptA = p.page_table + (eb - shift);
  const i64 ptlim = p.ptn - (eb - shift);
  const u32 ptrd0 = ptq_l + (shift + tq0) * 4;
  auto pt_issue = [&](int t) {
   if (t < my_n && wl == (t & 7) && lane < 17) {
    const i64 off = (i64)(li + 2 * t) * TT + 4 * lane;
    const bool ok = off + 4 <= ptlim;
    cp16(ptq_l + ((t & (PFS - 1)) * PTW + 4 * lane) * 4, ok ? (const void*)(ptA + off) : (const void*)p.page_table, ok ? 16 : 0);
   }
  };
  auto issue_kv = [&](int t, int sl) {
   if (t < my_n) {
    const u32 rd = ptrd0 + (t & (PFS - 1)) * (PTW * 4);
    int e[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) asm volatile("ld.shared.b32 %0, [%1];" : "=r"(e[k]) : "r"(rd + 64 * k) : "memory");
    const u32 d = cdst0 + sl * STG;
    const int lim = npast - (li + 2 * t) * TT - tq0;
#pragma unroll
    for (int k = 0; k < 4; ++k)
     cp16zp(d + 2048 * k, (const void*)(csrc + (u64)(u32)e[k] * (u32)rowbytes), 16 * k < lim, w11p);
   }
  };
  int prow[DST - 2][4];
#pragma unroll
  for (int t = 0; t < DST - 2; ++t)
#pragma unroll
   for (int k = 0; k < 4; ++k) {
    const int x = (li + 2 * t) * TT + tq0 + 16 * k;
    prow[t][k] = (t < my_n && x < npast) ? __ldg(p.page_table + eb + x) : 0;
   };
  auto kv_prologue = [&]() {;;
#pragma unroll
   for (int t = 0; t < DST - 2; ++t) {
    if (t < my_n) {
     const u32 d = cdst0 + t * STG;
     const int lim = npast - (li + 2 * t) * TT - tq0;
#pragma unroll
     for (int k = 0; k < 4; ++k)
      cp16zp(d + 2048 * k, (const void*)(csrc + (u64)(u32)prow[t][k] * (u32)rowbytes), 16 * k < lim, w11p);
    };
    if (t == 0) { for (int t2 = 0; t2 < PD; ++t2) pt_issue(t2); }
    pt_issue(t + PD);
    cp_commit();
   };
  };
  uint2 qx[2][4];
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
   const uint2* src = (const uint2*)(p.qkv + ((i64)b * L + (L==1 ? 0 : 2 * mt + rh)) * p.qkv_stride + (i64)qh * 64);
#pragma unroll
   for (int cg = 0; cg < 4; ++cg) qx[rh][cg] = __ldg(src + 4 * cg + tig);
  }
  const int ntid = tid - 256 * (ntp & 1);
  const bool nown = ntid >= 0 && ntid < 256;
  const int ni = (ntid >> 5) & 7, nhh = (ntid >> 4) & 1, nq4 = ntid & 15;
  uint2 kraw = make_uint2(0, 0), vraw = make_uint2(0, 0);
  i64 crow = 0;
  if (has_new && nown) {
   const u16* row = p.qkv + ((i64)b * L + (L==1 ? 0 : ni)) * p.qkv_stride;
   const int kvg = hp * 2 + nhh;
   kraw = __ldg((const uint2*)(row + (i64)(hq + kvg) * 64 + nq4 * 4));
   vraw = __ldg((const uint2*)(row + (i64)(hq + p.hkv + kvg) * 64 + nq4 * 4));
   crow = __ldg(p.cache_loc + (i64)b * L + (L==1 ? 0 : ni));
  }
  if (tid < 128) {
   const int j = tid >> 4, ln = tid & 15;
   xd_prefetch_l2_last(p.qkv + ((i64)b * L + (L==1 ? 0 : j)) * p.qkv_stride + (i64)(hq + 2 * p.hkv) * 64 + (i64)hp * 16 * 64 + ln * 64);
  }
  if (has_new && nown) {
   const int kvg = hp * 2 + nhh;
   u32 kq=0;
   if(ni<L && crow) {
    if((B1 && p.srtmax==-2) || (SW && p.srtmax==-3) || (SMALL && p.srtmax==-4)) {
     const i64 token=(i64)b*L+ni;
     const float* rot=SW?(const float*)p.tr+64*__ldg((const i64*)p.srtws+token):nullptr;
     kq=b1_stock_k(p.qkv+token*p.qkv_stride+1024+kvg*64+nq4*4,rot,nq4*4,p.B<8?4:8);
     *(u32*)(p.k_cache+crow*rowbytes+kvg*64+nq4*4)=kq;
    } else kq=__ldg((const u32*)(p.k_cache+crow*rowbytes+kvg*64+nq4*4));
   }
   u32 vq;
   if(p.srtmax<0) {
    vq=(ni<L && crow) ? e4m3x4(bf2f(vraw.x&0xffff),bf2f(vraw.x>>16),bf2f(vraw.y&0xffff),bf2f(vraw.y>>16)) : 0;
    if(ni<L && crow) *(u32*)(p.v_cache+crow*rowbytes+kvg*64+nq4*4)=vq;
   } else vq=(ni<L && crow) ? __ldg((const u32*)(p.v_cache+crow*rowbytes+kvg*64+nq4*4)) : 0;
   const int ch=nhh*4+(nq4>>2),wi=(nq4&3)*4;
   *(u32*)(newraw+ni*128+((ch^ni)<<4)+wi)=kq;
   *(u32*)(newraw+1024+ni*128+((ch^ni)<<4)+wi)=vq;
  }
  u32 qa[2][4];
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
   float f[16];
#pragma unroll
   for (int cg = 0; cg < 4; ++cg) {
    const uint2 x = qx[rh][cg];
    f[4 * cg] = bf2f(x.x & 0xffff); f[4 * cg + 1] = bf2f(x.x >> 16);
    f[4 * cg + 2] = bf2f(x.y & 0xffff); f[4 * cg + 3] = bf2f(x.y >> 16);
   }
   float ss = 0.f;
#pragma unroll
   for (int e = 0; e < 16; ++e) ss += f[e] * f[e];
   __syncwarp();
   red8[tid] = ss;
   __syncwarp();
   const float4 x4 = *(const float4*)(red8 + (tid & ~3));
   ss = (x4.x + x4.y) + (x4.z + x4.w);
   const float rs = rsqrtf(ss * (1.0f / 64) + 1e-5f);
   if(SW) {
    const i64 pos=__ldg((const i64*)p.srtws+(i64)b*L+2*mt+rh);
#pragma unroll
    for(int e=0;e<16;e+=2) {
     int freq=8*(e/4)+2*tig+(e%4)/2;
     float c=__ldg((const float*)p.tr+pos*64+freq),s=__ldg((const float*)p.tr+pos*64+32+freq);
     float a=bf2f(f2bf(f[e]*rs)),bb=bf2f(f2bf(f[e+1]*rs));
     f[e]=bf2f(f2bf(__fmaf_rn(a,c,-__fmul_rn(bb,s))));
     f[e+1]=bf2f(f2bf(__fmaf_rn(bb,c,__fmul_rn(a,s))));
    }
   }
   u32 w[4];
#pragma unroll
   for (int e = 0; e < 4; ++e) w[e] = SW?e4m3x4(f[4*e],f[4*e+1],f[4*e+2],f[4*e+3]):e4m3x4(bf2f(f2bf(f[4 * e] * rs)), bf2f(f2bf(f[4 * e + 1] * rs)), bf2f(f2bf(f[4 * e + 2] * rs)), bf2f(f2bf(f[4 * e + 3] * rs)));
   qa[0][rh] = w[0]; qa[0][2 + rh] = w[1];
   qa[1][rh] = w[2]; qa[1][2 + rh] = w[3];
  }
  kv_prologue();
  if (tid == 256 && !complete) {
   const int q = partial_cnt;
   const i64 cfl = SW?b*swP:xd_fdiv((pre[b] + 1) * G - 1, NU);
   const int P = SW?swP:(int)(xd_fdiv(pre[b + 1] * G - 1, NU) - cfl) + 1;
   misc[16 + 4 * q] = P;
   misc[17 + 4 * q] = (int)cfl;
   misc[18 + 4 * q] = !SW && xd_fdiv(cfl * NU, G) < pre[b] ? 1 : 0;
   // B1 is a cooperative grid: all producers can remain resident while
   // up to 128 CTAs combine distinct rows, instead of only the last five.
   misc[19 + 4 * q] = B1 ? (R + P - 1) / P :
   max(max(max(1, min(R, p.comb_bytes / (P * 64 * 4))), (R + P - 1) / P), (R + 5 - 1) / 5);
  }
  WGS ws;
  WGC wc;
  wg_setup(ws, wc, rb, vt0, h, mt, lane);
  int scur = 0, siss = DST - 2;
  const int npair = (my_n + 1) >> 1;
  auto pair_body = [&](int pp, auto mk) {
   cp_wait<DST - 4>();
   fence_async();
   bar_sync(1 + li, 256);
#pragma unroll
   for (int x = 0; x < 2; ++x) {
    const int t = 2 * pp + DST - 2 + x;
    issue_kv(t, siss);
    pt_issue(t + PD);
    cp_commit();
    siss = siss == DST - 1 ? 0 : siss + 1;
   }
   const u32 st0 = (u32)((li * DST + scur) * STG);
   scur = scur == DST - 1 ? 0 : scur + 1;
   const bool two = 2 * pp + 1 < my_n;
   const u32 st1 = two ? (u32)((li * DST + scur) * STG) : st0;
   scur = scur == DST - 1 ? 0 : scur + 1;
   const int hi0 = npast - (li + 4 * pp) * TT;
   const int hi1 = two ? hi0 - 2 * TT : 0;
   const int low=SW?seq-2047-(int)u0-(li+4*pp)*TT:0;
   xd_tile2<2,SW>(ws, wc, qa, st0, st1, tig, 3 + wg, (decltype(mk)::v && hi1 < TT)||(SW && low>-8), hi0, hi1, sc,low,low-2*TT);
  };
#pragma unroll 1
  for (int pp = 0; pp < npair - (SW?0:1); ++pp) {
   if(SW && 2*pp+1>=my_n) break;
   pair_body(pp,W2B<SW || !(0 ? (3 & 2) : (3 & 1))>());
  }
  if (npair > 0 && (!SW || (my_n&1))) {
   const int pp = npair - 1;
   if(SW) cp_wait<0>(); else if (2 * pp + 1 < my_n) cp_wait<2>(); else cp_wait<0>();
   fence_async();
   bar_sync(1 + li, 256);
   const u32 st0 = (u32)((li * DST + scur) * STG);
   scur = scur == DST - 1 ? 0 : scur + 1;
   const bool two = !SW && 2 * pp + 1 < my_n;
   const u32 st1 = two ? (u32)((li * DST + scur) * STG) : st0;
   scur = scur == DST - 1 ? 0 : scur + 1;
   const int hi0 = npast - (li + 4 * pp) * TT;
   const int hi1 = two ? hi0 - 2 * TT : 0;
#pragma unroll 1
   for (int k2 = 0; k2 < (two ? 2 : 1); ++k2) {
    if (k2) { cp_wait<0>(); fence_async(); bar_sync(1 + li, 256); }
    const int hk = k2 ? hi1 : hi0;
    const int low=SW?seq-2047-(int)u0-(li+4*pp+2*k2)*TT:0;
    const int lo2[2] = {SW?max(0,low+2*mt):0,SW?max(0,low+2*mt+1):0}, hi2[2] = {hk, hk};
    xd_tile(ws, wc, qa, k2 ? st1 : st0, tig, 3 + wg, hk < TT||(SW && lo2[1]>0), lo2, hi2, sc);
   }
  }
  cp_wait<0>();
  if (has_new && li == (ntp & 1)) {
   bar_sync(1 + li, 256);
   const int tl = tid & 255;
   if (tl < 128) {
    const uint4 v = ((const uint4*)newraw)[tl];
    *(uint4*)(ring + li * DST * STG + (tl >> 6) * (TT * 128) + (tl & 63) * 16) = v;
   }
   for (int i = tl; i < 56 * 8; i += 256)
    *(uint4*)(ring + li * DST * STG + TT * 128 + 1024 + i * 16) = make_uint4(0, 0, 0, 0);
   fence_async();
   bar_sync(1 + li, 256);
   int lo[2] = {0, 0}, hi[2];
#pragma unroll
   for (int rh = 0; rh < 2; ++rh) hi[rh] = 2 * mt + rh + 1;
   xd_tile(ws, wc, qa, (u32)(li * DST * STG), tig, 3 + wg, true, lo, hi, sc);
  }
  __syncthreads();
  float4* xch = (float4*)ring;
  const int tt = tid & 255;
  if (li == 1) {
#pragma unroll
   for (int k = 0; k < 8; ++k) xch[k * 256 + tt] = make_float4(ws.o[4 * k], ws.o[4 * k + 1], ws.o[4 * k + 2], ws.o[4 * k + 3]);
   xch[8 * 256 + tt] = make_float4(ws.m[0], ws.m[1], ws.o[32], ws.o[34]);
  }
  __syncthreads();
  if (li == 0) {
   const float4 ml = xch[8 * 256 + tt];
   const float m1[2] = {ml.x, ml.y}, l1[2] = {ml.z, ml.w};
   float a0[2], a1[2], M[2], Ls[2];
#pragma unroll
   for (int rh = 0; rh < 2; ++rh) {
    M[rh] = fmaxf(ws.m[rh], m1[rh]);
    const float ms = M[rh] == __int_as_float(0xff800000) ? 0.f : M[rh];
    a0[rh] = ex2(ws.m[rh] - ms); a1[rh] = ex2(m1[rh] - ms);
    Ls[rh] = ws.o[32 + 2 * rh] * a0[rh] + l1[rh] * a1[rh];
   }
#pragma unroll
   for (int k = 0; k < 8; ++k) {
    const float4 x = xch[k * 256 + tt];
    ws.o[4 * k] = ws.o[4 * k] * a0[0] + x.x * a1[0];
    ws.o[4 * k + 1] = ws.o[4 * k + 1] * a0[0] + x.y * a1[0];
    ws.o[4 * k + 2] = ws.o[4 * k + 2] * a0[1] + x.z * a1[1];
    ws.o[4 * k + 3] = ws.o[4 * k + 3] * a0[1] + x.w * a1[1];
   }
   if (complete) {
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
     const int r = (2 * mt + rh) * 16 + h * 8 + g;
     const float inv = __fdividef(vsc, Ls[rh]);
     float v[16], ss = 0.f;
#pragma unroll
     for (int m = 0; m < 4; ++m) {
      v[4 * m] = ws.o[8 * m + 2 * rh] * inv; v[4 * m + 1] = ws.o[8 * m + 4 + 2 * rh] * inv;
      v[4 * m + 2] = ws.o[8 * m + 2 * rh + 1] * inv; v[4 * m + 3] = ws.o[8 * m + 4 + 2 * rh + 1] * inv;
     }
#pragma unroll
     for (int e = 0; e < 16; ++e) { v[e] = bf2f(f2bf(v[e])); ss += v[e] * v[e]; }
     __syncwarp();
     red8[tid] = ss;
     __syncwarp();
     const float4 x4 = *(const float4*)(red8 + (tid & ~3));
     const float rs = rsqrtf(((x4.x + x4.y) + (x4.z + x4.w)) * (1.0f / 64) + 1e-5f);
#pragma unroll
     for (int m = 0; m < 4; ++m) {
      const int c4 = 4 * m + tig;
      const uint2 gr = xd_gate<L>(p, hp, b, r, c4);
      const float y0 = __fdividef(v[4 * m] * rs, 1.f + __expf(-bf2f(gr.x & 0xffff)));
      const float y1 = __fdividef(v[4 * m + 1] * rs, 1.f + __expf(-bf2f(gr.x >> 16)));
      const float y2 = __fdividef(v[4 * m + 2] * rs, 1.f + __expf(-bf2f(gr.y & 0xffff)));
      const float y3 = __fdividef(v[4 * m + 3] * rs, 1.f + __expf(-bf2f(gr.y >> 16)));
      const int j = r >> 4, hl = r & 15;
      if(L==8 || j==0) *(uint2*)(p.out + ((i64)b * L + (L==1 ? 0 : j)) * (hq * 64) + (i64)(hp * 16 + hl) * 64 + c4 * 4) =
       make_uint2((u32)f2bf(y0) | ((u32)f2bf(y1) << 16), (u32)f2bf(y2) | ((u32)f2bf(y3) << 16));
     }
    }
   } else {
    const int slot = first_seg ? 0 : 1;
    u8* dst = (u8*)(p.ws + (((i64)hp * G + c) * NSLOT + slot) * SLOT);
    float* dml = (float*)(dst + R * 64 * 2);
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
     const int r = (2 * mt + rh) * 16 + h * 8 + g;
     const float inv = Ls[rh] > 0.f ? 1.f / Ls[rh] : 0.f;
#pragma unroll
     for (int m = 0; m < 4; ++m)
      *(uint2*)(dst + (r * 64 + 16 * m + 4 * tig) * 2) =
      make_uint2(wh_cvt(ws.o[8 * m + 4 + 2 * rh] * inv, ws.o[8 * m + 2 * rh] * inv),
       wh_cvt(ws.o[8 * m + 4 + 2 * rh + 1] * inv, ws.o[8 * m + 2 * rh + 1] * inv));
     if (tig == 0) { dml[r] = M[rh]; dml[R + r] = Ls[rh]; }
    }
   }
  }
  if (!complete) { if (tid == 0) misc[24 + partial_cnt] = b; ++partial_cnt; }
  first_seg = 0;
  __syncthreads();
 }
 if (partial_cnt == 0) return;
 int* cnt = p.counters + hp * 2048;
 if (tid == 0) {
  xd_fence_acqrel();
  int old[2];
#pragma unroll
  for (int q = 0; q < 2; ++q) old[q] = q < partial_cnt ? xd_atom_relaxed(cnt + misc[24 + q], 1) : 0;
  xd_fence_acqrel();
#pragma unroll
  for (int q = 0; q < 2; ++q)
   if (q < partial_cnt) {
    const int P = misc[16 + 4 * q], rpc = misc[19 + 4 * q], K = (R + rpc - 1) / rpc;
    misc[3 * q] = old[q] >= P - K ? old[q] - (P - K) : -1;
    misc[3 * q + 2] = old[q] == P - 1;
   }
 }
 __syncthreads();
 const int qfirst = (partial_cnt == 2 && !misc[2] && misc[5]) ? 1 : 0;;
 float* red = (float*)ring;
#pragma unroll 1
 for (int qi = 0; qi < partial_cnt; ++qi) {
  const int q = qi ^ qfirst;
  const int ci = misc[3 * q];
  if (ci < 0) continue;
  const int bb = misc[24 + q];
  const int P = misc[16 + 4 * q], cf = misc[17 + 4 * q], sl0 = misc[18 + 4 * q], rpc = misc[19 + 4 * q];
  const int K = (R + rpc - 1) / rpc;
  if (tid == 0 && !misc[3 * q + 2] && !(0 && misc[26 + q])) { while (xd_ld_acquire(cnt + bb) < P) __nanosleep(20); }
  __syncthreads();
  const int r0 = ci * rpc, r1 = min(R, r0 + rpc);
  const int items = (0 == 2 && misc[3 * q + 2] && P > K) ? 0 : (r1 - r0) * 16;
#pragma unroll 1
  for (int i0 = 0; i0 < items; i0 += blockDim.x) {
   const int nitem = min((int)blockDim.x, items - i0);
   const int pg_n = max(1, (int)blockDim.x / nitem);
   const int it_ = tid % nitem, pg = tid / nitem;
   const int r = r0 + ((i0 + it_) >> 4), c4 = (i0 + it_) & 15;
   float mx = __int_as_float(0xff800000), ls = 0.f;
   float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
   if(B1) { xd_b1_combine(p,red,P,r,vsc);continue; }
   const uint2 gr = tid < nitem ? xd_gate<L>(p, hp, bb, r, c4) : make_uint2(0, 0);
   {
    float wsum = 0.f, Mx = __int_as_float(0xff800000);
    float4 a4 = make_float4(0.f, 0.f, 0.f, 0.f);
    const bool act = tid < nitem;
    const int lr = lane & 16;
    if (tid < ((nitem + 31) & ~31)) {
#pragma unroll 1
     for (int q0 = 0; q0 < P; q0 += 16) {
      const int pu = q0 + c4;
      float mu = __int_as_float(0xff800000), lu = 0.f;
      if (act && pu < P) {
       const float* wml = (const float*)((const u8*)(p.ws + (((i64)hp * G + cf + pu) * NSLOT + (pu == 0 ? sl0 : 0)) * SLOT) + R * 64 * 2);
       mu = __ldcg(wml + r); lu = __ldcg(wml + R + r);
      }
      uint2 o16[16];
#pragma unroll
      for (int u = 0; u < 16; ++u) {
       const int pq = q0 + u;
       o16[u] = make_uint2(0, 0);
       if (act && pq < P)
        o16[u] = __ldcg((const uint2*)((const u8*)(p.ws + (((i64)hp * G + cf + pq) * NSLOT + (pq == 0 ? sl0 : 0)) * SLOT) + (r * 64 + c4 * 4) * 2));
      }
      float mx = mu;
#pragma unroll
      for (int off = 1; off < 16; off <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
      const float Mn = fmaxf(Mx, mx);
      const float ms = Mn == __int_as_float(0xff800000) ? 0.f : Mn;
      const float sc0 = ex2(Mx - ms);
      const float wt = lu * ex2(mu - ms);
      float wsl = wt;
#pragma unroll
      for (int off = 1; off < 16; off <<= 1) wsl += __shfl_xor_sync(0xffffffffu, wsl, off);
      wsum = wsum * sc0 + wsl;
      a4.x *= sc0; a4.y *= sc0; a4.z *= sc0; a4.w *= sc0;
#pragma unroll
      for (int u = 0; u < 16; ++u) {
       const float w = __shfl_sync(0xffffffffu, wt, lr + u);
       a4.x += w * wh_lo(o16[u].x); a4.y += w * wh_hi(o16[u].x); a4.z += w * wh_lo(o16[u].y); a4.w += w * wh_hi(o16[u].y);
      }
      Mx = Mn;
     }
     xc_epi16<L>(p, hp, bb, r, c4, a4, act ? vsc / wsum : 0.f, gr, act);
    }
    __syncthreads();
    continue;
   }
  };
  if (tid == 0) {
   if (K == 1) { cnt[bb] = 0; }
   else {
    const int d = atomicAdd(cnt + 1024 + bb, 1);
    if (d == K - 1) { cnt[bb] = 0; cnt[1024 + bb] = 0; }
   }
  }
 }
}
extern "C" __global__ void __launch_bounds__(512, 1) attn_xd_v8f(const XP p) { xd_v8f<8,5>(p); }
static_assert(sizeof(XP)==192,"XD parameter ABI");
extern "C" __global__ __launch_bounds__(512,1) void attn_xd_b1f(const XP p) { xd_v8f<8,5,true>(p); }
extern "C" __global__ __launch_bounds__(512,1) void attn_xd_d1f(const XP p) { xd_v8f<1,5>(p); }
extern "C" __global__ __launch_bounds__(512,1) void attn_xd_s8(const XP p) { xd_v8f<8,5,false,true>(p); }
extern "C" __global__ __launch_bounds__(512,1) void attn_xd_f24(const XP p) { xd_v8f<8,5,false,false,true>(p); }
}

typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
__device__ __forceinline__ u64 xq_desc(u32 addr) { return gdesc(addr,128,256,0); }
__device__ __forceinline__ void xq_rs16(float (&d)[8], uint4 a, u64 b) {
 asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
  "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1;\n}\n"
  : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
  : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(b));
}
namespace xer2 {
struct XP {
 const int* pt; const int* seq; const u8* kc; const u8* vc;
 i64 glo; int gn; int gseq;
 const u16* qkv; const float* ifr;
 u16* out; const float* ksc; const float* vsc; const i64* cloc; u8* kcw; u8* vcw;
 i64 rows; int window; int qs;
 float c; float qk;
 u64* tr;
};
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory"); }
__device__ __forceinline__ u32 mapa(u32 a, u32 rank) { u32 d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank)); return d; }
__device__ __forceinline__ void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void mb_init(u32 mb, u32 n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(mb), "r"(n) : "memory"); }
__device__ __forceinline__ void fence_mbinit() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void mb_expect_tx(u32 mb, u32 bytes) {
 asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(mb), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_wait0(u32 mb) {
 asm volatile("{\n.reg .pred P1;\nXE_W0:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], 0;\n@!P1 bra XE_W0;\n}\n"
  :: "r"(mb) : "memory");
}
__device__ __forceinline__ void st_async4(u32 dst, float4 v, u32 mb) {
 asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%2,%3,%4,%5}, [%1];"
  :: "r"(dst), "r"(mb), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ int ldp_s32(const int* a, bool pr) { int v; do { v = 0; asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q ld.global.nc." "s32" " %0, [%1];\n}\n" : "+" "r"(v) : "l"(a), "r"((u32)pr) : "memory"); } while (0);
 return v; }
__device__ __forceinline__ u32 ldp_u32(const void* a, bool pr) { u32 v; do { v = 0u; asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q ld.global.nc." "u32" " %0, [%1];\n}\n" : "+" "r"(v) : "l"(a), "r"((u32)pr) : "memory"); } while
  (0); return v; }
__device__ __forceinline__ float ldp_f32(const float* a, bool pr) { float v; do { v = 0.f; asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q ld.global.nc." "f32" " %0, [%1];\n}\n" : "+" "f"(v) : "l"(a), "r"((u32)pr) : "memory"); }
 while (0); return v; }
__device__ __forceinline__ i64 ldp_s64(const i64* a, bool pr) { i64 v; do { v = 0LL; asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q ld.global.nc." "s64" " %0, [%1];\n}\n" : "+" "l"(v) : "l"(a), "r"((u32)pr) :
   "memory"); } while (0); return v; }
__device__ __forceinline__ uint4 ldp_v4(const void* a, bool pr) {
 uint4 v = make_uint4(0, 0, 0, 0);
 asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %4, 0;\n @q ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%5];\n}\n"
  : "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w) : "r"((u32)pr), "l"(a) : "memory");
 return v;
}

__device__ __forceinline__ float w9_rsq(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ void e2h(u32 w, u32& lo, u32& hi) {
 asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(lo), "=r"(hi) : "r"(w));
}
__device__ __forceinline__ float2 e2f(u32 w16) {
 u32 h; asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %1;\ncvt.rn.f16x2.e4m3x2 %0, a;\n}\n" : "=r"(h) : "r"(w16));
 float2 f; asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.f32.f16 %0, a;\ncvt.f32.f16 %1, b;\n}\n" : "=f"(f.x), "=f"(f.y) : "r"(h));
 return f;
}
__device__ __forceinline__ u32 h2(float lo,float hi) { return XD::wh_cvt(hi,lo); }
__device__ __forceinline__ float bfr(float x) { return ::bf2f(::f2bf(x)); }
__device__ __forceinline__ u32 bf2x(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
__device__ __forceinline__ u32 movt(u32 x) { u32 r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x)); return r; }
__device__ __forceinline__ void hmma(float (&d)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
 asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cpx16(u32 dst,const void* src,bool v) { ::cp16(dst,src,v?16:0); }
template <int L, int CL = 16> struct XC {
 static constexpr int NT = L == 1 ? 1 : (CL == 16 ? 4 : (CL == 6 ? 1 : 2));
 static constexpr int NROW = 8 * NT;
 static constexpr int NOW = L == 1 ? 1 : 2;
 static constexpr int NP = L == 1 ? 1 : 4;
 static constexpr int NKS = (L == 1 && 0) ? 8 : (CL == 16 ? 4 : 8);
 static constexpr int NBW = ((2048 + CL - 1) / CL + 16 * NKS - 1) / (16 * NKS);
 static constexpr int NRH = (L == 8 && 0 && CL == 16) ? 2 : 1;
 static constexpr int NCW = NKS * NRH;
 static constexpr int NTW = NT / NRH;
 static constexpr int NCT = 32 * NCW;
 static constexpr int NTH = NCT + 32 * NP;
 static constexpr int NB3 = NTH;
 static constexpr int NB4 = 32 * NP;
};
template <int L, int CL = 16> struct XS {
 float2 rt[L][32];
 float2 rtq[XC<L, CL>::NP][32];
 uint4 qf[XC<L, CL>::NT][2][32];
 __align__(128) u32 q8[XC<L, CL>::NT][4][8][4];
 u32 kn[L][16], vn[L][16];
 float ref[XC<L, CL>::NROW];
 float xm[XC<L, CL>::NKS][XC<L, CL>::NROW], xl[XC<L, CL>::NKS][XC<L, CL>::NROW];
 float4 xo[0 ? 1 : XC<L, CL>::NKS][XC<L, CL>::NT][4][32];
 uint4 xh[0 ? XC<L, CL>::NKS : 1][XC<L, CL>::NT][2][32];
 float4 recv[CL][XC<L, CL>::NOW][17];
 uint4 stash[XC<L, CL>::NOW][32];
 float cks;
 __align__(16) float nrm[2][32];
 u64 mbar;
 __align__(16) u8 sk[1 ? XC<L, CL>::NCW : 1][1 ? 16 * XC<L, CL>::NBW : 1][64];
 __align__(16) u8 sv[1 ? XC<L, CL>::NCW : 1][1 ? 16 * XC<L, CL>::NBW : 1][80];
};
template <int N> struct XT2 {
 static constexpr int H = (N + 1) / 2;
 static __device__ __forceinline__ float sum(const float (&a)[N]) {
  float b[H];
#pragma unroll
  for (int i = 0; i < H; ++i) b[i] = i + H < N ? a[i] + a[i + H] : a[i];
  return XT2<H>::sum(b);
 }
 static __device__ __forceinline__ float max(const float (&a)[N]) {
  float b[H];
#pragma unroll
  for (int i = 0; i < H; ++i) b[i] = i + H < N ? fmaxf(a[i], a[i + H]) : a[i];
  return XT2<H>::max(b);
 }
};
template <> struct XT2<1> {
 static __device__ __forceinline__ float sum(const float (&a)[1]) { return a[0]; }
 static __device__ __forceinline__ float max(const float (&a)[1]) { return a[0]; }
};
template <int L, int CL>
__device__ __forceinline__ void xe_b1s(const XP& p) {
 constexpr int NT = XC<L, CL>::NT, NOW = XC<L, CL>::NOW, NB3 = XC<L, CL>::NB3, NB4 = XC<L, CL>::NB4;
 constexpr bool QGX_ = (L == 8 && CL == 6);
 constexpr int NCW = XC<L, CL>::NCW, NTW = XC<L, CL>::NTW, NCT = XC<L, CL>::NCT, NKS = XC<L, CL>::NKS, NBW = XC<L, CL>::NBW, KPW = 16 * NBW;
 extern __shared__ __align__(16) u8 xe_smem[];
 XS<L, CL>& sm = *reinterpret_cast<XS<L, CL>*>(xe_smem);
 const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
 const int rank = blockIdx.x;
 const int h = blockIdx.y & 1, rg = blockIdx.y >> 1;
 const u32 mb = ::smem_u32(&sm.mbar);
 ;
 if (w >= NCW) {
  const int pw = w - NCW;
  const bool own = pw < NOW && (L == 8 ? (CL == 6 ? 2 * rank + pw < 8 * NT : true) : rank < 8);
  const int rho = L == 1 ? rank : 2 * rank + pw;
  const int jl = rho >> 3, hd = rho & 7, jo = L == 1 ? 0 : NT * rg + jl, hq_ = 8 * h + hd;
  if (own && pw == 0) {
   if (lane == 0) { mb_init(mb, 1); fence_mbinit(); mb_expect_tx(mb, (u32)(NOW * CL * 17 * 16)); }
   __syncwarp();
  }
  cl_arrive();
  const int s = max(0,ldp_s32(p.seq,true)-L);
  const int jq = L == 1 ? 0 : NT * rg + (pw < NT ? pw : 0);
  const u16* qp = p.qkv + (i64)jq * p.qs + (8 * h + g) * 64 + 16 * q;
  const uint4 qa = ldp_v4(qp, pw < NT), qc = ldp_v4(qp + 8, pw < NT);
  const int ki = L == 1 ? 0 : pw + 4 * (lane >> 4), nq = lane & 15;
  const bool nkp = 0 || 0 || L == 8 || rank < 8;
  const i64 crow = ldp_s64(p.cloc+ki,true);
  const float ksc = ldp_f32(p.ksc, true), vsc = ldp_f32(p.vsc, true);
  const u32 gt2 = ldp_u32(p.qkv + (i64)jo * p.qs + 1280 + hq_ * 64 + 2 * lane, own);
  if (L == 8 && CL != 16 && pw < NT) {
   const i64 pos=__ldg((const i64*)p.tr+jq);
   sm.rtq[pw][lane]=make_float2(__ldg(p.ifr+pos*64+lane),__ldg(p.ifr+pos*64+32+lane));
  }
  __syncwarp();
  ;
  u32 u[8];
  if (pw < NT) {
   float f[16];
   const u32 wq[8] = {qa.x, qa.y, qa.z, qa.w, qc.x, qc.y, qc.z, qc.w};
#pragma unroll
   for (int e = 0; e < 8; ++e) { f[2 * e] = ::bf2f(wq[e] & 0xffff); f[2 * e + 1] = ::bf2f(wq[e] >> 16); }
   float a4[4];
#pragma unroll
   for (int e = 0; e < 4; ++e) a4[e] = f[4 * e] * f[4 * e] + f[4 * e + 1] * f[4 * e + 1] + f[4 * e + 2] * f[4 * e + 2] + f[4 * e + 3] * f[4 * e + 3];
   float ss = XT2<4>::sum(a4);
   ss += __shfl_xor_sync(0xffffffffu, ss, 1);
   ss += __shfl_xor_sync(0xffffffffu, ss, 2);
   const float rs = rsqrtf(ss * (1.0f / 64) + 1e-5f);
   const float2* rt = (L == 8 && CL != 16) ? sm.rtq[pw] : sm.rt[jq];
   float qe[16];
#pragma unroll
   for (int e = 0; e < 8; ++e) {
    const float2 t = rt[8 * q + e];
    const float x=bfr(f[2*e]*rs),y=bfr(f[2*e+1]*rs);
    float e0=bfr(x*t.x-y*t.y),e1=bfr(x*t.y+y*t.x);
    qe[2 * e] = e0; qe[2 * e + 1] = e1;
   }
   u32 w8[4];
#pragma unroll
   for (int j = 0; j < 4; ++j) w8[j] = ::e4m3x4(qe[4 * j], qe[4 * j + 1], qe[4 * j + 2], qe[4 * j + 3]);
#pragma unroll
   for (int j = 0; j < 4; ++j) { sm.q8[pw][(j & 1) * 2 + (j >> 1)][g][q] = w8[j]; e2h(w8[j], u[2 * j], u[2 * j + 1]); }
   sm.qf[pw][0][lane] = make_uint4(u[0], u[1], u[2], u[3]);
   sm.qf[pw][1][lane] = make_uint4(u[4], u[5], u[6], u[7]);
  }
  const float c = p.c * ksc;
  if (pw == 0 && lane == 0) sm.cks = c;
  if (QGX_ && pw < NT) ::fence_async();
  bar_arrive(3, NB3);
  ;
  if (nkp) {
   const u32 kq=ldp_u32(p.kc+crow*128+h*64+4*nq,crow!=0);
   const u32 vq=ldp_u32(p.vc+crow*128+h*64+4*nq,crow!=0);
   sm.kn[ki][nq]=kq;sm.vn[ki][nq]=vq;
  }
  __syncwarp();
  ;
  if (!own) {
   bar_arrive(4, NB4);
   return;
  }
  sm.stash[pw][lane] = make_uint4(gt2, __float_as_uint(ksc), __float_as_uint(vsc), 0u);
  ::bar_sync(4, NB4);
  const uint4 st4 = sm.stash[pw][lane];
  const float vs2 = __uint_as_float(st4.z);
  const float co = p.c * __uint_as_float(st4.y);
  const uint4 qv = sm.qf[jl][(lane & 7) >> 2][4 * hd + (lane >> 3)];
  const u32 qh = (lane & 3) == 0 ? qv.x : (lane & 3) == 1 ? qv.y : (lane & 3) == 2 ? qv.z : qv.w;
  float f0, f1;
  asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.f32.f16 %0, a;\ncvt.f32.f16 %1, b;\n}\n" : "=f"(f0), "=f"(f1) : "r"(qh));
  float sc[L];
#pragma unroll
  for (int i = 0; i < L; ++i) {
   const float2 k = e2f(((const u16*)sm.kn[i])[lane]);
   sc[i] = f0 * k.x + f1 * k.y;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
#pragma unroll
   for (int i = 0; i < L; ++i) sc[i] += __shfl_xor_sync(0xffffffffu, sc[i], o);
  float mn = sc[0] * co;
#pragma unroll
  for (int i = 1; i < L; ++i) if (i <= jo) mn = fmaxf(mn, sc[i] * co);
  const float REF = 0 ? sm.ref[rho] : 0.f;
  const bool fastn = 0 && mn <= REF + 64.f;
  const float Rn = fastn ? REF : mn;
  float ln = 0.f, on0 = 0.f, on1 = 0.f;
#pragma unroll
  for (int i = 0; i < L; ++i) {
   if (i <= jo) {
    const float pi = ::ex2(fmaf(sc[i], co, -Rn));
    const float2 v = e2f(((const u16*)sm.vn[i])[lane]);
    ln += pi; on0 = fmaf(pi, v.x, on0); on1 = fmaf(pi, v.y, on1);
   }
  }
  const float sg0 = __fdividef(1.f, 1.f + __expf(-::bf2f(st4.x & 0xffff)));
  const float sg1 = __fdividef(1.f, 1.f + __expf(-::bf2f(st4.x >> 16)));
  const float ev=1e-5f;
  ;
#pragma unroll 1
  for (int dp = (1 == 2 || (1 == 1 && L == 1)) ? 0 : 1; dp < 2; ++dp) {
   if (dp) {
    mb_wait0(mb);
    ;
   }
   float Rs[CL], ls[CL], o0[CL], o1[CL];
#pragma unroll
   for (int src = 0; src < CL; ++src) {
    const float2 ml = *(const float2*)&sm.recv[src][pw][16];
    Rs[src] = ml.x; ls[src] = ml.y;
    const float2 o = ((const float2*)&sm.recv[src][pw][0])[lane];
    o0[src] = o.x; o1[src] = o.y;
   }
   bool allref = fastn;
#pragma unroll
   for (int src = 0; src < CL; ++src) allref = allref && Rs[src] == REF;
   float Ls, y0, y1;
   const float Mx = fmaxf(XT2<CL>::max(Rs), Rn);
   const float wn = ::ex2(Rn - Mx);
#pragma unroll
   for (int src = 0; src < CL; ++src) {
    const float ww = ::ex2(Rs[src] - Mx);
    ls[src] *= ww; o0[src] *= ww; o1[src] *= ww;
   }
   Ls = fmaf(wn, ln, XT2<CL>::sum(ls)); y0 = fmaf(wn, on0, XT2<CL>::sum(o0)); y1 = fmaf(wn, on1, XT2<CL>::sum(o1));
   ;
   const float il=Ls>0.f ? vs2/Ls : 0.f;
   const float a0=bfr(y0*il),a1=bfr(y1*il);
   float s2 = a0 * a0 + a1 * a1;
   {
    float* nb = &sm.nrm[pw][0];
    nb[lane] = s2;
    __syncwarp();
    const float4* n4 = (const float4*)nb;
    float t8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { const float4 v = n4[i]; t8[i] = (v.x + v.y) + (v.z + v.w); }
    s2 = XT2<8>::sum(t8);
    __syncwarp();
   }
   const float rs=w9_rsq(fmaf(s2,1.0f/64,ev));
   if (dp) *(u32*)(p.out + (i64)jo * 1024 + hq_ * 64 + 2 * lane) = bf2x(a0 * rs * sg0, a1 * rs * sg1);
  };
  return;
 }
 const int ks4 = (int)((unsigned)w % NKS), rh = (int)((unsigned)w / NKS);
 cl_arrive();
 const int s = max(0,ldp_s32(p.seq,true)-L);
 // Captured table capacity is not the live context length.
 int lo=max(0,s-p.window+1),n=s-lo;
 int C = (int)(((unsigned)n + CL - 1) / CL), base = rank * C, cnt = min(C, max(0, n - base));
 const int kw0 = KPW * ks4;
 int rK[NBW][2], rV[NBW][4], r = 0, rx = 0;
 auto ptld = [&]() {
  r = ldp_s32(p.pt + lo + base + kw0 + lane, lane < KPW && kw0 + lane < cnt);
  rx = ldp_s32(p.pt + lo + base + kw0 + 32 + lane, 32 + lane < KPW && kw0 + 32 + lane < cnt);
 };
 ptld();
 ;
 uint4 K[NBW][2];
 uint2 V[NBW][4];
 const u8* kb = p.kc + 64 * h + 16 * q;
 const u8* vb = p.vc + 64 * h + 8 * g;
 const unsigned rows32 = (unsigned)min(p.rows, 0x7fffffffLL);
 auto issue_cpa = [&]() {
  const int kq = lane >> 2, c4 = lane & 3;
  const u8* kbase = p.kc + 64 * h + 16 * c4;
  const u8* vbase = p.vc + 64 * h + 16 * c4;
  const u32 skb = ::smem_u32(&sm.sk[w][kq][16 * c4]);
  const u32 svb = ::smem_u32(&sm.sv[w][kq][16 * c4]);
  unsigned rrs[KPW / 8];
  bool vs[KPW / 8];
#pragma unroll
  for (int j = 0; j < KPW / 8; ++j) {
   const int t = 8 * j + kq;
   const unsigned rr = (unsigned)((KPW > 32 && 8 * j >= 32) ? __shfl_sync(0xffffffffu, rx, t - 32) : __shfl_sync(0xffffffffu, r, t));
   vs[j] = kw0 + t < cnt && rr < rows32;
   rrs[j] = vs[j] ? rr : 0u;
   cpx16(skb + j * 8 * 64, kbase + (u64)rrs[j] * 128, vs[j]);
  }
  ::cp_commit();
#pragma unroll
  for (int j = 0; j < KPW / 8; ++j) cpx16(svb + j * 8 * 80, vbase + (u64)rrs[j] * 128, vs[j]);
  ::cp_commit();
 };
 issue_cpa();
 cl_wait();
 ::bar_sync(3, NB3);
 ;
 ::cp_wait<1>();
 __syncwarp();
#pragma unroll
 for (int b = 0; b < NBW; ++b)
#pragma unroll
  for (int i = 0; i < 2; ++i) K[b][i] = *(const uint4*)&sm.sk[w][16 * b + g + 8 * i][16 * q];
 const float c = sm.cks;
 float S[NBW][NTW][4];
 const u64 qd = xq_desc(::smem_u32(&sm.q8[0][0][0][0]));
 float D[NBW][2][8];
 ::wg_fence();
#pragma unroll
 for (int b = 0; b < NBW; ++b) {
  xq_rs16(D[b][0], K[b][0], qd);
  xq_rs16(D[b][1], K[b][1], qd);
 }
 ::wg_commit();
 ::wg_wait<0>();
#pragma unroll
 for (int b = 0; b < NBW; ++b) {
  ::reg_fence(D[b][0]); ::reg_fence(D[b][1]);
  S[b][0][0] = D[b][0][0] + D[b][0][6]; S[b][0][1] = D[b][0][1] + D[b][0][7];
  S[b][0][2] = D[b][1][0] + D[b][1][6]; S[b][0][3] = D[b][1][1] + D[b][1][7];
 };
 const int kw_first = kw0;
 const bool edge = kw_first + KPW > cnt || (L == 8 && lo + base + kw_first < s + 7 - p.window + 1);
 if (edge) {
#pragma unroll
  for (int b = 0; b < NBW; ++b)
#pragma unroll
   for (int nt = 0; nt < NTW; ++nt)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
     const int t = kw_first + 16 * b + g + 8 * (e >> 1);
     const int thr = s + (L == 1 ? 0 : NT * rg + rh * NTW + nt) - p.window + 1;
     if (t >= cnt || (L == 8 && lo + base + t < thr)) S[b][nt][e] = (-__int_as_float(0x7f800000));
    }
 }
 float m[NTW][2];
 u32 pb[NBW][NTW][2];
#pragma unroll
 for (int nt = 0; nt < NTW; ++nt) {
#pragma unroll
  for (int e = 0; e < 2; ++e) {
   float mx = fmaxf(S[0][nt][e], S[0][nt][e + 2]);
#pragma unroll
   for (int b = 1; b < NBW; ++b) mx = fmaxf(mx, fmaxf(S[b][nt][e], S[b][nt][e + 2]));
   mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
   mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
   mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
   m[nt][e] = mx * c;
  }
  const float n0 = m[nt][0] == (-__int_as_float(0x7f800000)) ? 0.f : -m[nt][0];
  const float n1 = m[nt][1] == (-__int_as_float(0x7f800000)) ? 0.f : -m[nt][1];
#pragma unroll
  for (int b = 0; b < NBW; ++b) {
   const float p0 = ::ex2(fmaf(S[b][nt][0], c, n0)), p1 = ::ex2(fmaf(S[b][nt][1], c, n1));
   const float p2 = ::ex2(fmaf(S[b][nt][2], c, n0)), p3 = ::ex2(fmaf(S[b][nt][3], c, n1));
   pb[b][nt][0] = movt(h2(p0, p1));
   pb[b][nt][1] = movt(h2(p2, p3));
  }
 };
 float O[4][NTW][4], Lt[NTW][4];
#pragma unroll
 for (int mt = 0; mt < 4; ++mt)
#pragma unroll
  for (int nt = 0; nt < NTW; ++nt)
#pragma unroll
   for (int e = 0; e < 4; ++e) O[mt][nt][e] = 0.f;
#pragma unroll
 for (int nt = 0; nt < NTW; ++nt)
#pragma unroll
  for (int e = 0; e < 4; ++e) Lt[nt][e] = 0.f;
 const u32 one = 0x3c003c00u;
 ::cp_wait<0>();
 __syncwarp();
#pragma unroll
 for (int b = 0; b < NBW; ++b)
#pragma unroll
  for (int i = 0; i < 4; ++i) V[b][i] = *(const uint2*)&sm.sv[w][16 * b + 2 * q + (i & 1) + 8 * (i >> 1)][8 * g];
#pragma unroll
 for (int b = 0; b < NBW; ++b) {
  u32 va[4][4];
#pragma unroll
  for (int kp = 0; kp < 2; ++kp) {
   const uint2 x = V[b][2 * kp], y = V[b][2 * kp + 1];
   u32 l0, h0, l1, h1;
   e2h(::prmt(x.x, y.x, 0x5140), l0, h0);
   e2h(::prmt(x.x, y.x, 0x7362), l1, h1);
   va[0][2 * kp] = l0; va[1][2 * kp] = h0; va[2][2 * kp] = l1; va[3][2 * kp] = h1;
   e2h(::prmt(x.y, y.y, 0x5140), l0, h0);
   e2h(::prmt(x.y, y.y, 0x7362), l1, h1);
   va[0][2 * kp + 1] = l0; va[1][2 * kp + 1] = h0; va[2][2 * kp + 1] = l1; va[3][2 * kp + 1] = h1;
  }
#pragma unroll
  for (int nt = 0; nt < NTW; ++nt) {
#pragma unroll
   for (int mt = 0; mt < 4; ++mt) hmma(O[mt][nt], va[mt][0], va[mt][1], va[mt][2], va[mt][3], pb[b][nt][0], pb[b][nt][1]);
   hmma(Lt[nt], one, one, one, one, pb[b][nt][0], pb[b][nt][1]);
  }
 };
 ;
 float Rw[NTW][2];
#pragma unroll
 for (int nt = 0; nt < NTW; ++nt) { Rw[nt][0] = m[nt][0]; Rw[nt][1] = m[nt][1]; }
 if (g == 0) {
#pragma unroll
  for (int nt = 0; nt < NTW; ++nt) {
   *(float2*)&sm.xm[ks4][8 * (rh * NTW + nt) + 2 * q] = make_float2(Rw[nt][0], Rw[nt][1]);
   *(float2*)&sm.xl[ks4][8 * (rh * NTW + nt) + 2 * q] = make_float2(Lt[nt][0], Lt[nt][1]);
  }
 }
#pragma unroll
 for (int nt = 0; nt < NTW && !0; ++nt) {
  const int ng = rh * NTW + nt;
  sm.xo[ks4][ng][0][lane] = make_float4(O[0][nt][0], O[1][nt][0], O[2][nt][0], O[3][nt][0]);
  sm.xo[ks4][ng][1][lane] = make_float4(O[0][nt][2], O[1][nt][2], O[2][nt][2], O[3][nt][2]);
  sm.xo[ks4][ng][2][lane] = make_float4(O[0][nt][1], O[1][nt][1], O[2][nt][1], O[3][nt][1]);
  sm.xo[ks4][ng][3][lane] = make_float4(O[0][nt][3], O[1][nt][3], O[2][nt][3], O[3][nt][3]);
 }
 ::bar_sync(1, NCT);
 ;
 {
#pragma unroll
  for (int kk = 0; kk < (128 * NT + NCT - 1) / NCT; ++kk) {
   const int sl = tid + kk * NCT;
   if (NCT > 128 * NT && sl >= 128 * NT) break;
   const int k = sl >> 7, jx = (sl >> 5) & 3, hd = 2 * q + (jx >> 1), ch = 2 * g + (jx & 1), rho = 8 * k + hd;
   float Rv[NKS], lw[NKS];
   float4 x4[NKS];
#pragma unroll
   for (int ww = 0; ww < NKS; ++ww) { Rv[ww] = sm.xm[ww][rho]; lw[ww] = sm.xl[ww][rho]; x4[ww] = sm.xo[ww][k][jx][lane]; }
   const float M = XT2<NKS>::max(Rv);
   float4 y;
   float lsum;
   bool same = true;
#pragma unroll
   for (int ww = 0; ww < NKS; ++ww) same = same && Rv[ww] == M;
   const float Mz = M == (-__int_as_float(0x7f800000)) ? 0.f : M;
   float tx[NKS], ty[NKS], tz[NKS], tw[NKS];
#pragma unroll
   for (int ww = 0; ww < NKS; ++ww) {
    const float a = ::ex2(Rv[ww] - Mz);
    tx[ww] = a * x4[ww].x; ty[ww] = a * x4[ww].y; tz[ww] = a * x4[ww].z; tw[ww] = a * x4[ww].w; lw[ww] *= a;
   }
   y = make_float4(XT2<NKS>::sum(tx), XT2<NKS>::sum(ty), XT2<NKS>::sum(tz), XT2<NKS>::sum(tw));
   lsum = XT2<NKS>::sum(lw);

   const int ow = L == 1 ? rho : rho >> 1, rsl = L == 1 ? 0 : rho & 1;
   const u32 mbo = mapa(mb, (u32)ow);
   st_async4(mapa(::smem_u32(&sm.recv[rank][rsl][ch]), (u32)ow), y, mbo);
   if (ch == 0) st_async4(mapa(::smem_u32(&sm.recv[rank][rsl][16]), (u32)ow), make_float4(M, lsum, 0.f, 0.f), mbo);
  }
 };
}
extern "C" __global__ void __cluster_dims__(6, 1, 1) __launch_bounds__(XC<8, 6>::NTH, 1) xe_b1s_8c6(const XP p) { xe_b1s<8, 6>(p); }
static_assert(sizeof(XS<8,6>)<=98304,"XE shared bound");
}
"""
# SPDX-SnippetEnd
