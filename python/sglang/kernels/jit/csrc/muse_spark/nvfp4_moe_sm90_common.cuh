#pragma once
#ifndef SGL_DEVICE
#define SGL_DEVICE __forceinline__ __device__
#endif

namespace sglang {
using u8 = unsigned char;
using u16 = unsigned short;
using u32 = unsigned int;
using u64 = unsigned long long;
using cip = const int* __restrict__;
using ip = int* __restrict__;
using cu16p = const u16* __restrict__;
using u16p = u16* __restrict__;
using cfp = const float* __restrict__;
using fp = float* __restrict__;
using cu8p = const u8* __restrict__;
using cu4p = const uint4* __restrict__;
using u4p = uint4* __restrict__;
using ci4p = const int4* __restrict__;
using i4p = int4* __restrict__;
constexpr u32 kAll = 0xffffffffu;

// clang-format off
SGL_DEVICE u32 e4m3_bf16x2(u32 sp) {
  u32 h;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"((u16)sp));
  return ((h >> 3) & 0x0FFF0FFFu) + 0x6F006F00u;
}
SGL_DEVICE u32 lop3_ea(u32 a, u32 m, u32 b) {
  u32 d;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(m), "r"(b));
  return d;
}
#define _MUL_BF16(FN, H) SGL_DEVICE u32 FN(u32 a, u32 s) { u32 d; \
  asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {" #H ", " #H "};\n mul.rn.bf16x2 %0, %1, t;\n}" : "=r"(d) : "r"(a), "r"(s)); return d; }
_MUL_BF16(mul_bf16_lo, l)
_MUL_BF16(mul_bf16_hi, h)
#undef _MUL_BF16
SGL_DEVICE void mbar_init(u32 b, u32 c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(c)); }
SGL_DEVICE void mbar_arrive(u32 b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(b) : "memory"); }
SGL_DEVICE void mbar_expect_tx(u32 b, u32 n) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(n) : "memory");
}
SGL_DEVICE void mbar_wait(u32 b, u32 p) {
  asm volatile("{\n.reg .pred p;\nW:\nmbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}" ::"r"(b), "r"(p) : "memory");
}
SGL_DEVICE u32 lds_u16(u32 a) { u16 r; asm volatile("ld.shared.u16 %0, [%1];" : "=h"(r) : "r"(a)); return (u32)r; }
SGL_DEVICE uint4 lds_v4(u32 a) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
}
SGL_DEVICE void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
SGL_DEVICE void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> SGL_DEVICE void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
// clang-format on

SGL_DEVICE void deq_e2m1(u32 q, u32 s, u32 (&a)[4]) {
  a[0] = mul_bf16_lo(q & 0x81C081C0u, s);
  a[1] = mul_bf16_hi((q << 4) & 0x81C081C0u, s);
  a[2] = mul_bf16_lo(__funnelshift_l(q, q, 10) & 0x81C081C0u, s);
  a[3] = mul_bf16_hi(lop3_ea(q << 6, 0x80C080C0u, __funnelshift_l(q, q, 14) & 0x01000100u), s);
}
SGL_DEVICE u16 float_to_bf16(float f) {
  u32 b = __float_as_uint(f);
  return (u16)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}
SGL_DEVICE float round_to_bf16(float f) {
  return __uint_as_float(((u32)float_to_bf16(f)) << 16);
}
SGL_DEVICE u32 pack_bf16x2(float lo, float hi) {
  return (u32)float_to_bf16(lo) | ((u32)float_to_bf16(hi) << 16);
}
SGL_DEVICE float swiglu(float gate_acc, float up_acc, float gscale) {
  const float gate = round_to_bf16(round_to_bf16(gate_acc) * gscale);
  const float up = round_to_bf16(round_to_bf16(up_acc) * gscale);
  return gate / (1.f + expf(-gate)) * up;
}
SGL_DEVICE int warp_scan(int v, int lane) {
  for (int d = 1; d < 32; d <<= 1) {
    const int u = __shfl_up_sync(kAll, v, d);
    if (lane >= d) v += u;
  }
  return v;
}
template <int M, int N>
SGL_DEVICE void zero_fill(float (&x)[M][N]) {
  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++)
      x[i][j] = 0.f;
}
SGL_DEVICE int permute_k(int k) {
  int q = k & 63, c = q >> 4, j = (q >> 2) & 3, i = q & 3;
  return (k & ~63) + 16 * j + 2 * c + (i < 2 ? i : 6 + i);
}
SGL_DEVICE u64 smem_desc(u32 s) {
  return (u64)((s & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
// clang-format off
#define _WD4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define _WD8(i) _WD4(i), _WD4(i + 4)
#define _WD16(i) _WD8(i), _WD8(i + 8)
#define _WD32(i) _WD16(i), _WD16(i + 16)
#define _WA "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc)
#define _W09 "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9"
#define _W10(t) ",%" #t "0,%" #t "1,%" #t "2,%" #t "3,%" #t "4,%" #t "5,%" #t "6,%" #t "7,%" #t "8,%" #t "9"
#define _WP "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n"
template <int N> struct Wgmma;
#define _WG(N, OPS, ...) template <> struct Wgmma<N> { static SGL_DEVICE void run(float* d, const u32* a, u64 desc) { \
  asm volatile(_WP #N "k16.f32.bf16.bf16 " OPS ", p, 1, 1, 0;\n}\n" : __VA_ARGS__ : _WA); } };
#define _W19 "{" _W09 _W10(1)
#define _W59 _W19 _W10(2) _W10(3) _W10(4) _W10(5)
#define _W89 _W59 _W10(6) _W10(7) _W10(8)
_WG(8, "{%0,%1,%2,%3}, {%4,%5,%6,%7}, %8", _WD4(0))
_WG(16, "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12", _WD8(0))
_WG(24, "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16", _WD8(0), _WD4(8))
_WG(32, "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20", _WD16(0))
_WG(40, _W19 "}, {%20,%21,%22,%23}, %24", _WD16(0), _WD4(16))
_WG(48, _W19 ",%20,%21,%22,%23}, {%24,%25,%26,%27}, %28", _WD16(0), _WD8(16))
_WG(56, _W19 ",%20,%21,%22,%23,%24,%25,%26,%27}, {%28,%29,%30,%31}, %32", _WD16(0), _WD8(16), _WD4(24))
_WG(64, _W19 _W10(2) ",%30,%31}, {%32,%33,%34,%35}, %36", _WD32(0))
_WG(128, _W59 ",%60,%61,%62,%63}, {%64,%65,%66,%67}, %68", _WD32(0), _WD32(32))
_WG(192, _W89 ",%90,%91,%92,%93,%94,%95}, {%96,%97,%98,%99}, %100", _WD32(0), _WD32(32), _WD32(64))
_WG(256, _W89 _W10(9) _W10(10) _W10(11) ",%120,%121,%122,%123,%124,%125,%126,%127}, {%128,%129,%130,%131}, %132",
    _WD32(0), _WD32(32), _WD32(64), _WD32(96))
// clang-format on
}  // namespace sglang
