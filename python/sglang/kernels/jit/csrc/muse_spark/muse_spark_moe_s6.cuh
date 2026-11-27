// Adapted from the muse_moe_w4a16 kernel of https://github.com/gauravjain14/muse-okc-submissions
// (Copyright 2026 gauravjain14, Apache License 2.0); modified: S6 weight layout, up to 1280 tokens, SGLang JIT.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {
namespace muse_spark_moe {

typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;
struct __align__(16) StageInfo {
 int item, phase, tile, rb, ks, st, last, n, p0, e, pad0, pad1;
};
SGL_DEVICE u32 smem_addr(const void* p) {
 u32 r;
 asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p));
 return r;
}
SGL_DEVICE float u2f(u32 x) {
 float f;
 asm("mov.b32 %0, %1;" : "=f"(f) : "r"(x));
 return f;
}
SGL_DEVICE void mbar_init(u32 bar, u32 count) {
 asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
SGL_DEVICE void mbar_arrive_tx(u32 bar, u32 bytes) {
 asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
SGL_DEVICE void mbar_arrive(u32 bar) {
 asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
SGL_DEVICE void mbar_arrive_n(u32 bar, u32 n) {
 asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(n) : "memory");
}
SGL_DEVICE bool mbar_test(u32 bar, u32 parity) {
 u32 ok;
 asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
       : "=r"(ok)
       : "r"(bar), "r"(parity)
       : "memory");
 return ok != 0;
}
SGL_DEVICE bool mbar_try(u32 bar, u32 parity) {
 u32 ok;
 asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
       : "=r"(ok)
       : "r"(bar), "r"(parity)
       : "memory");
 return ok != 0;
}
SGL_DEVICE bool mbar_try_s(u32 bar, u32 parity) {
 u32 ok;
 asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3; selp.u32 %0, 1, 0, p; }"
       : "=r"(ok)
       : "r"(bar), "r"(parity), "n"(1000000)
       : "memory");
 return ok != 0;
}
SGL_DEVICE void mbar_wait(u32 bar, u32 parity) {
 while (!mbar_try(bar, parity)) {
 }
}
SGL_DEVICE void mbar_sleep(u32 bar, u32 parity) {
 while (!mbar_try_s(bar, parity)) {
 }
}
template <int HINT>
SGL_DEVICE void mbar_sleep_h(u32 bar, u32 parity) {
 u32 ok = 0;
 while (!ok)
  asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3; selp.u32 %0, 1, 0, p; }"
        : "=r"(ok)
        : "r"(bar), "r"(parity), "n"(HINT)
        : "memory");
}
SGL_DEVICE void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar, u64 pol) {
 asm volatile(
   "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::
     "r"(dst),
   "l"(src),
   "r"(bytes),
   "r"(bar),
   "l"(pol)
   : "memory");
}
SGL_DEVICE u64 policy_evict_first() {
 u64 p;
 asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
 return p;
}
SGL_DEVICE u64 policy_evict_last() {
 u64 p;
 asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
 return p;
}
SGL_DEVICE int ld_acquire(const int* p) {
 int v;
 asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
 return v;
}
SGL_DEVICE int ld_relaxed(const int* p) {
 int v;
 asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
 return v;
}
SGL_DEVICE void red_add_v4(float* p, float4 v) {
 asm volatile(
   "red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
   : "memory");
}
SGL_DEVICE void red_release_add(int* p, int v) {
 asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
SGL_DEVICE void wait_geq(const int* p, int v) {
 unsigned polls = 0;
 while (ld_acquire(p) < v) {
  if (++polls > (1u << 22)) __trap();
 }
}
SGL_DEVICE void wait_geq_relaxed(const int* p, int v) {
 unsigned polls = 0;
 while (ld_relaxed(p) < v) {
  if (++polls > (1u << 22)) __trap();
 }
 (void)ld_acquire(p);
}
SGL_DEVICE void nb_arrive(int id, int n) {
 asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory");
}
SGL_DEVICE void nb_sync(int id, int n) {
 asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}
SGL_DEVICE bool elect_one() {
 u32 p;
 asm volatile("{ .reg .pred e; elect.sync _|e, 0xffffffff; selp.u32 %0, 1, 0, e; }" : "=r"(p));
 return p != 0;
}
SGL_DEVICE void consumer_sync() {
 asm volatile("bar.sync 1, 256;" ::: "memory");
}
SGL_DEVICE void group_sync(int id, int n) {
 asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}
SGL_DEVICE u16 f2bf(float f) {
 u16 r;
 asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f));
 return r;
}
template <int B0, int NT>
SGL_DEVICE void zero_acc(float (&acc)[2][NT][4]) {
#pragma unroll
 for (int a = 0; a < 2; ++a)
#pragma unroll
  for (int b = B0; b < NT; ++b)
#pragma unroll
   for (int c = 0; c < 4; ++c)
    acc[a][b][c] = 0.f;
}
SGL_DEVICE u32 swiglu_bf16x2(float g0, float g1, float u0, float u1, float gsc) {
 g0 *= gsc;
 g1 *= gsc;
 u0 *= gsc;
 u1 *= gsc;
 return (u32)f2bf(__fdividef(g0, 1.f + __expf(-g0)) * u0) | ((u32)f2bf(__fdividef(g1, 1.f + __expf(-g1)) * u1) << 16);
}
SGL_DEVICE void mma16816(float* c, const u32 (&a)[4], u32 b0, u32 b1) {
 asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
   : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
SGL_DEVICE u32 rotl(u32 x, u32 r) {
 u32 d;
 asm("shf.l.wrap.b32 %0, %1, %1, %2;" : "=r"(d) : "r"(x), "r"(r));
 return d;
}
__constant__ u32 c_shl[2] = {16u, 64u};
template <int H>
SGL_DEVICE u32 bmul2s(u32 a, u32 b) {
 u32 d;
 if constexpr (H == 0)
  asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.bf16x2 %0, %1, t; }"
    : "=r"(d)
    : "r"(a), "r"(b));
 else
  asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.bf16x2 %0, %1, t; }"
    : "=r"(d)
    : "r"(a), "r"(b));
 return d;
}
SGL_DEVICE u64 wg_desc(u32 saddr) {
 return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
SGL_DEVICE void wg_fence() {
 asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
SGL_DEVICE void wg_commit() {
 asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
template <int N>
SGL_DEVICE void wg_wait() {
 asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
template <int N>
struct IntConst {
 static constexpr int value = N;
};
// clang-format off
#define S6_ACC4(i) "+f"(acc[i][0]), "+f"(acc[i][1]), "+f"(acc[i][2]), "+f"(acc[i][3])
template <int NT> SGL_DEVICE void wgmma_n24(float (&acc)[NT][4], const u32* a, u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0; }"
               : S6_ACC4(0), S6_ACC4(1), S6_ACC4(2)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> SGL_DEVICE void wgmma_n32(float (&acc)[NT][4], const u32* a, u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0; }"
               : S6_ACC4(0), S6_ACC4(1), S6_ACC4(2), S6_ACC4(3)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> SGL_DEVICE void wgmma_n40(float (&acc)[NT][4], const u32* a, u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, p,"
               " 1, 1, 0; }"
               : S6_ACC4(0), S6_ACC4(1), S6_ACC4(2), S6_ACC4(3), S6_ACC4(4)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> SGL_DEVICE void wgmma_n48(float (&acc)[NT][4], const u32* a, u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,"
               "%26,%27}, %28, p, 1, 1, 0; }"
               : S6_ACC4(0), S6_ACC4(1), S6_ACC4(2), S6_ACC4(3), S6_ACC4(4), S6_ACC4(5)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> SGL_DEVICE void wgmma_n56(float (&acc)[NT][4], const u32* a, u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,"
               "%27}, {%28,%29,%30,%31}, %32, p, 1, 1, 0; }"
               : S6_ACC4(0), S6_ACC4(1), S6_ACC4(2), S6_ACC4(3), S6_ACC4(4), S6_ACC4(5), S6_ACC4(6)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> SGL_DEVICE void wgmma_n64(float (&acc)[NT][4], const u32* a, u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,"
               "%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0; }"
               : S6_ACC4(0), S6_ACC4(1), S6_ACC4(2), S6_ACC4(3), S6_ACC4(4), S6_ACC4(5), S6_ACC4(6), S6_ACC4(7)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
#undef S6_ACC4
// clang-format on
__constant__ u32 c_s6o[7] = {16u, 256u, 64u, 8u, 128u, 2048u, 512u};
__constant__ u32 c_s6oc[2] = {0x78007800u, 0x40004000u};
SGL_DEVICE void s6o_bf(u32 w0, u32 w1, u32 w2, u32 (&R)[8]) {
 constexpr u32 M6 = 0x03F003F0u, NB = 0x00F000F0u;
 const u32 C = c_s6oc[0];
 R[0] = (w0 & M6) | C;
 R[4] = ((w0 >> 6) & M6) | C;
 R[1] = (w1 & M6) | C;
 R[5] = ((w1 >> 6) & M6) | C;
 R[2] = (w2 & M6) | C;
 R[6] = ((w2 >> 6) & M6) | C;
 const u32 vg = ((w0 * c_s6o[0]) & NB) | ((w2 * c_s6o[1]) & ~NB);
 R[3] = (vg & M6) | C;
 const u32 vh = ((w1 * c_s6o[0]) & NB) | ((w2 * c_s6o[2]) & ~NB);
 R[7] = (vh & M6) | C;
}
SGL_DEVICE void dequant_o(u32 q, u32 R, u32 (&a)[4]) {
 const u32 o0 = q & 0x81C081C0u;
 const u32 o1 = (q * c_shl[0]) & 0x81C081C0u;
 const u32 o2 = rotl(q, 10) & 0x81C081C0u;
 const u32 o3 = ((q * c_shl[1]) & 0x80C080C0u) | (rotl(q, 14) & 0x01000100u);
 a[0] = bmul2s<0>(o0, R);
 a[1] = bmul2s<1>(o1, R);
 a[2] = bmul2s<0>(o2, R);
 a[3] = bmul2s<1>(o3, R);
}
SGL_DEVICE void load_stage_weights(const u8* wbase, const u8* sclb, uint4 (&qw)[2][4], u32 (&R6)[8]) {
#pragma unroll
 for (int kk = 0; kk < 4; ++kk) {
  qw[0][kk] = *reinterpret_cast<const uint4*>(wbase + kk * 512);
  qw[1][kk] = *reinterpret_cast<const uint4*>(wbase + 2048 + kk * 512);
 }
 const u32 s6w0 = *reinterpret_cast<const u32*>(sclb);
 const u32 s6w1 = *reinterpret_cast<const u32*>(sclb + 4);
 const u32 s6w2 = *reinterpret_cast<const u32*>(sclb + 8);
 s6o_bf(s6w0, s6w1, s6w2, R6);
}
template <int NT>
SGL_DEVICE void pin_acc(float (&acc)[2][NT][4]) {
#pragma unroll
 for (int a = 0; a < 2; ++a)
#pragma unroll
  for (int b = 0; b < NT; ++b)
#pragma unroll
   for (int c = 0; c < 4; ++c)
    asm volatile("" : "+f"(acc[a][b][c])::"memory");
}
template <int NT, int NTL>
SGL_DEVICE void stage_compute_wg(float (&acc)[2][NT][4], const u8* wbase, const u8* sclb, u32 xaddr, int T) {
 uint4 qw[2][4];
 u32 R6[8];
 load_stage_weights(wbase, sclb, qw, R6);
 u32 A[2][2][4][4];
#pragma unroll
 for (int kk = 0; kk < 4; ++kk) {
  const uint4 q0 = qw[0][kk], q1 = qw[1][kk];
  const u32 sg0 = R6[kk], sg1 = R6[4 + kk];
  u32(&Ab)[2][4][4] = A[kk & 1];
  dequant_o(q0.x, sg0, Ab[0][0]);
  dequant_o(q0.y, sg0, Ab[0][1]);
  dequant_o(q0.z, sg0, Ab[0][2]);
  dequant_o(q0.w, sg0, Ab[0][3]);
  dequant_o(q1.x, sg1, Ab[1][0]);
  dequant_o(q1.y, sg1, Ab[1][1]);
  dequant_o(q1.z, sg1, Ab[1][2]);
  dequant_o(q1.w, sg1, Ab[1][3]);
  wg_fence();
  const u64 d0 = wg_desc(xaddr + kk * T * 128);
#pragma unroll
  for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
   for (int r = 0; r < 2; ++r) {
    if constexpr (NTL == 3)
     wgmma_n24<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
    else if constexpr (NTL == 4)
     wgmma_n32<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
    else if constexpr (NTL == 5)
     wgmma_n40<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
    else if constexpr (NTL == 6)
     wgmma_n48<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
    else if constexpr (NTL == 7)
     wgmma_n56<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
    else
     wgmma_n64<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
   }
  }
  wg_commit();
  wg_wait<1>();
 }
 wg_wait<0>();
 pin_acc<NT>(acc);
}
template <int NT, int NTL>
SGL_DEVICE void stage_compute(float (&acc)[2][NT][4], const u8* wbase, const u8* sclb, const u8* xbase, int XP) {
 uint4 qw[2][4];
 u32 R6[8];
 load_stage_weights(wbase, sclb, qw, R6);
 uint4 bx[2][NTL][2];
#pragma unroll
 for (int nt = 0; nt < NTL; ++nt) {
  const u8* xp = xbase + nt * 8 * XP;
  bx[0][nt][0] = *reinterpret_cast<const uint4*>(xp);
  bx[0][nt][1] = *reinterpret_cast<const uint4*>(xp + 16);
 }
#pragma unroll
 for (int kk = 0; kk < 4; ++kk) {
  if (kk < 3) {
#pragma unroll
   for (int nt = 0; nt < NTL; ++nt) {
    const u8* xp = (xbase + nt * 8 * XP) + (kk + 1) * 128;
    bx[(kk + 1) & 1][nt][0] = *reinterpret_cast<const uint4*>(xp);
    bx[(kk + 1) & 1][nt][1] = *reinterpret_cast<const uint4*>(xp + 16);
   }
  }
  const uint4 q0 = qw[0][kk], q1 = qw[1][kk];
  const u32 sg0 = R6[kk], sg1 = R6[4 + kk];
  u32 A[2][4][4];
  dequant_o(q0.x, sg0, A[0][0]);
  dequant_o(q0.y, sg0, A[0][1]);
  dequant_o(q0.z, sg0, A[0][2]);
  dequant_o(q0.w, sg0, A[0][3]);
  dequant_o(q1.x, sg1, A[1][0]);
  dequant_o(q1.y, sg1, A[1][1]);
  dequant_o(q1.z, sg1, A[1][2]);
  dequant_o(q1.w, sg1, A[1][3]);
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
   const uint4 b0 = bx[kk & 1][nt][0], b1 = bx[kk & 1][nt][1];
   const u32 B[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
   for (int jj = 0; jj < 4; ++jj)
#pragma unroll
    for (int r = 0; r < 2; ++r)
     mma16816(acc[r][nt], A[r][jj], B[2 * jj], B[2 * jj + 1]);
  }
 }
}
SGL_DEVICE u32 ds_wd(const uint4& q, int j) {
 return j == 0 ? q.x : (j == 1 ? q.y : (j == 2 ? q.z : q.w));
}
template <int NTL>
struct DsCarry {
 u32 A[2][4][4];
 uint4 b[NTL][2];
};
template <int NTL>
SGL_DEVICE void ds_czero(DsCarry<NTL>& c) {
#pragma unroll
 for (int r = 0; r < 2; ++r)
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
   for (int e = 0; e < 4; ++e)
    c.A[r][j][e] = 0u;
#pragma unroll
 for (int n = 0; n < NTL; ++n) {
  c.b[n][0] = make_uint4(0u, 0u, 0u, 0u);
  c.b[n][1] = make_uint4(0u, 0u, 0u, 0u);
 }
}
template <bool SPLIT, int NT, int NTL>
SGL_DEVICE void ds_cmma(float (&acc)[2][NT][4], float (&acc2)[2][NT][4], const DsCarry<NTL>& c) {
 auto m1 = [&](int r, int jj, int nt) {
  const uint4 b0 = c.b[nt][0], b1 = c.b[nt][1];
  const u32 B[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
  if (SPLIT && (jj & 1))
   mma16816(acc2[r][nt], c.A[r][jj], B[2 * jj], B[2 * jj + 1]);
  else
   mma16816(acc[r][nt], c.A[r][jj], B[2 * jj], B[2 * jj + 1]);
 };
#pragma unroll
 for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
  for (int jj = 2; jj < 4; ++jj)
#pragma unroll
   for (int r = 0; r < 2; ++r)
    m1(r, jj, nt);
}
template <bool SPLIT, int NT, int NTL>
SGL_DEVICE void stage_ds(
  float (&acc)[2][NT][4],
  float (&acc2)[2][NT][4],
  const u8* wbase,
  const u8* sclb,
  const u8* xbase,
  int XP,
  DsCarry<NTL>& cr) {
 uint4 qw[2][4];
 u32 R6[8];
 load_stage_weights(wbase, sclb, qw, R6);
 uint4 bx[4][NTL][2];
#pragma unroll
 for (int nt = 0; nt < NTL; ++nt) {
  bx[0][nt][0] = *reinterpret_cast<const uint4*>(xbase + nt * 8 * XP);
  bx[0][nt][1] = *reinterpret_cast<const uint4*>(xbase + nt * 8 * XP + 16);
 }
 ds_cmma<SPLIT, NT, NTL>(acc, acc2, cr);
 u32 A[4][2][4][4];
 auto rsel = [&](int kk, int rg) -> u32 { return R6[rg * 4 + kk]; };
 auto mma1 = [&](int kk, int rg, int jj, int nt) {
  if (kk == 3 && jj >= 2) return;
  const uint4 b0 = bx[kk][nt][0], b1 = bx[kk][nt][1];
  const u32 B[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
  if (SPLIT && (jj & 1))
   mma16816(acc2[rg][nt], A[kk][rg][jj], B[2 * jj], B[2 * jj + 1]);
  else
   mma16816(acc[rg][nt], A[kk][rg][jj], B[2 * jj], B[2 * jj + 1]);
 };
 auto mmas = [&](int kk) {
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
   for (int jj = 0; jj < 4; ++jj)
#pragma unroll
    for (int r = 0; r < 2; ++r)
     mma1(kk, r, jj, nt);
 };
 auto dec = [&](int kk, int rg, int jj) { dequant_o(ds_wd(qw[rg][kk], jj), rsel(kk, rg), A[kk][rg][jj]); };
 auto decall = [&](int kk) {
#pragma unroll
  for (int r = 0; r < 2; ++r)
#pragma unroll
   for (int jj = 0; jj < 4; ++jj)
    dec(kk, r, jj);
 };
 auto pre = [&](int kk) {
  const int xn = kk + 1;
  if (xn < 4) {
#pragma unroll
   for (int nt = 0; nt < NTL; ++nt) {
    bx[xn][nt][0] = *reinterpret_cast<const uint4*>(xbase + nt * 8 * XP + xn * 128);
    bx[xn][nt][1] = *reinterpret_cast<const uint4*>(xbase + nt * 8 * XP + xn * 128 + 16);
   }
  }
 };
#pragma unroll
 for (int kk = 0; kk < 4; ++kk) {
  pre(kk);
  decall(kk);
  mmas(kk);
 }
#pragma unroll
 for (int r = 0; r < 2; ++r)
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
   for (int e = 0; e < 4; ++e)
    cr.A[r][j][e] = A[3][r][j][e];
#pragma unroll
 for (int n = 0; n < NTL; ++n) {
  cr.b[n][0] = bx[3][n][0];
  cr.b[n][1] = bx[3][n][1];
 }
}
__host__ __device__ constexpr int ds_mode(int nt, int k, int mw) {
 if ((nt != 4 && nt != 8) || (mw == 1 && nt != 4)) return 0;
 return k == 2 ? 2 : (k == 1 && mw != 1 ? 1 : 0);
}
template <bool SPLIT, int NT, int NTL>
SGL_DEVICE void ds_flush(float (&acc)[2][NT][4], float (&acc2)[2][NT][4], const DsCarry<NTL>& cr) {
 ds_cmma<SPLIT, NT, NTL>(acc, acc2, cr);
 if constexpr (SPLIT) {
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
   for (int b = 0; b < NTL; ++b)
#pragma unroll
    for (int c = 0; c < 4; ++c) {
     acc[a][b][c] += acc2[a][b][c];
     acc2[a][b][c] = 0.f;
    }
 }
}
SGL_DEVICE void decode_item2(
  int item,
  int ntiles,
  int tsplit,
  int NRB1,
  int NRB2,
  int KS2,
  int KSX,
  int& phase,
  int& tile,
  int& rb,
  int& ks,
  int& kss) {
 const int n1 = ntiles * NRB1;
 if (item < n1) {
  phase = 1;
  tile = item / NRB1;
  rb = item - tile * NRB1;
  ks = 0;
  kss = 1;
  return;
 }
 phase = 2;
 int j = item - n1;
 const int na = tsplit * NRB2 * KS2;
 if (j < na) {
  kss = KS2;
  tile = j / (NRB2 * KS2);
  j -= tile * NRB2 * KS2;
  rb = j / KS2;
  ks = j - rb * KS2;
 } else {
  kss = KSX;
  j -= na;
  const int t2 = j / (NRB2 * KSX);
  j -= t2 * NRB2 * KSX;
  tile = tsplit + t2;
  rb = j / KSX;
  ks = j - rb * KSX;
 }
}
struct Params {
 const u16* x;
 const int* ids;
 const float* topk_w;
 int M;
 int local_start;
 const float* gs13;
 const float* gs2;
 const float* nw1;
 u16* inter;
 float* ypart;
 u16* out;
 int* ctr;
 u16* xs;
 u16* yh;
 const u8* wc13;
 const u8* wc2;
 const u32* wpa;
 u8* rtg;
};
struct CopyParams {
 const int* ctab;
 const u8* bk13;
 const u8* bk2;
 const float* bkgs;
 int* hits;
};
SGL_DEVICE const u8* copy_block(const u8* w, int e, size_t off, const u8* bank, int fr) {
 return e == fr ? bank + off : w;
}
SGL_DEVICE void st_bf4(u16* p, float4 v) {
 const u32 lo = (u32)f2bf(v.x) | ((u32)f2bf(v.y) << 16), hi = (u32)f2bf(v.z) | ((u32)f2bf(v.w) << 16);
 *reinterpret_cast<uint2*>(p) = make_uint2(lo, hi);
}
SGL_DEVICE float4 ld_bf4(const u16* p) {
 const uint2 u = __ldcg(reinterpret_cast<const uint2*>(p));
 return make_float4(u2f(u.x << 16), u2f(u.x & 0xFFFF0000u), u2f(u.y << 16), u2f(u.y & 0xFFFF0000u));
}
SGL_DEVICE float4 scale4(float4 v, float s) {
 v.x *= s;
 v.y *= s;
 v.z *= s;
 v.w *= s;
 return v;
}
template <class... Copy>
__device__ __noinline__ void wp32_fst(
  const u32* bm,
  const u8* wc,
  const u16* x,
  int M,
  u8* info,
  u32 st0,
  u32 b0,
  int item,
  int nrb1,
  int ns,
  int stage,
  int wb,
  int sb,
  int xp,
  int cmax,
  Copy... copy) {
 const int lane = threadIdx.x & 31;
 const u32 bml = bm[lane];
 const int c = __popc(bml);
 const int tile0 = item / nrb1, rb0 = item - tile0 * nrb1;
 int key = c > 0 ? (c << 5) | (31 - lane) : -1;
 int p0 = 0, mx = -1;
#pragma unroll 1
 for (int k = 0; k <= tile0; ++k) {
  mx = __reduce_max_sync(0xffffffffu, key);
  if (mx < 0) break;
  if (k < tile0) {
   p0 += mx >> 5;
   if (lane == 31 - (mx & 31)) key = -1;
  }
 }
 if (mx < 0 || (mx >> 5) > cmax) return;
 const int e0 = 31 - (mx & 31);
 const u32 bme = __shfl_sync(0xffffffffu, bml, e0);
 const int n = __popc(bme);
 const int r = (lane < M && ((bme >> lane) & 1u)) ? __popc(bme & ((1u << lane) - 1u)) : -1;
 const u32 xbytes = n * 512;
 const u64 polw = policy_evict_first(), polx = policy_evict_last();
 const u8* wsrc = wc + ((size_t)e0 * 16 * 32 + rb0) * (size_t)(wb + sb);
 if constexpr (sizeof...(Copy) > 0) wsrc = copy_block(wsrc, e0, (size_t)rb0 * (wb + sb), copy...);
#pragma unroll 1
 for (int st = 0; st < ns; ++st) {
  const u32 full = b0 + st * 8;
  if (lane == 0) {
   int4* fi = reinterpret_cast<int4*>(info + st * 48);
   fi[0] = make_int4(item, 1, tile0, rb0);
   fi[1] = make_int4(0, st, 0, n);
   fi[2] = make_int4(p0, e0, 0, 0);
   mbar_arrive_tx(full, wb + sb + xbytes);
   bulk_g2s(st0 + st * stage, wsrc + (size_t)st * 32 * (wb + sb), wb + sb, full, polw);
  }
  __syncwarp();
  if (r >= 0) bulk_g2s(st0 + st * stage + wb + sb + r * xp, x + (size_t)lane * 4096 + st * 256, 512, full, polx);
 }
 __syncwarp();
}
SGL_DEVICE int route_copies(
  const Params& P, const CopyParams& C, int4 v0, int4 v1, int4 ct0, int4 ct1, signed char* lid, u32* bm) {
 const int lane = threadIdx.x & 31, me = P.local_start >> 5;
 const bool row = lane < P.M;
 const int ev[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
 const int ct[8] = {ct0.x, ct0.y, ct0.z, ct0.w, ct1.x, ct1.y, ct1.z, ct1.w};
 u32 hw[8], mine = 0u;
 u64 d = 0ull;
#pragma unroll
 for (int r = 0; r < 8; ++r) {
  u32 m = 0u;
#pragma unroll
  for (int j = 0; j < 8; ++j)
   m |= row && (ev[j] >> 5) == r ? 1u << (ev[j] & 31) : 0u;
  hw[r] = __reduce_or_sync(0xffffffffu, m);
  d |= (u64)__popc(hw[r]) << (8 * r);
  mine = r == me ? hw[r] : mine;
 }
 u32 gone = 0u;
 int xin = -1, fr = -1;
#pragma unroll
 for (int k = 0; k < 8; ++k) {
  const int x = ct[k] & 255, h = x >> 5, q = (ct[k] >> 8) & 7;
  u32 hh = 0u, hq = 0u;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
   hh = r == h ? hw[r] : hh;
   hq = r == q ? hw[r] : hq;
  }
  const int dh = (int)(d >> (8 * h)) & 255, dq = (int)(d >> (8 * q)) & 255;
  if (ct[k] >= 0 && ((hh >> (x & 31)) & 1u) && dh >= dq + 2 && ~hq != 0u) {
   d = d - (1ull << (8 * h)) + (1ull << (8 * q));
   if (h == me) gone |= 1u << (x & 31);
   if (q == me) {
    xin = x;
    fr = __ffs(~mine) - 1;
   }
  }
 }
 u32 em = 0u;
 if (row) {
#pragma unroll
  for (int j = 0; j < 8; ++j) {
   int e = ev[j] - P.local_start;
   bool loc = (unsigned)e < 32u && !((gone >> (e & 31)) & 1u);
   if (xin >= 0 && ev[j] == xin) {
    loc = true;
    e = fr;
   }
   lid[lane * 8 + j] = loc ? (signed char)e : (signed char)-1;
   em |= loc ? 1u << e : 0u;
  }
 }
 u32 bml = 0u;
#pragma unroll
 for (int e = 0; e < 32; ++e) {
  const u32 b = __ballot_sync(0xffffffffu, (em >> e) & 1u);
  if (lane == e) bml = b;
 }
 bm[lane] = bml;
 if (blockIdx.x == 0) {
#pragma unroll
  for (int r = 0; r < 8; ++r)
   if ((hw[r] >> lane) & 1u) atomicAdd(C.hits + r * 32 + lane, 1);
 }
 return fr;
}
SGL_DEVICE int plan_copies(const int* n, int4 a, int4 b, int me, u32& gone, int& xin) {
 const int ct[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
 int t[8], fr = -1;
 u32 z[8], u = 0u;
#pragma unroll
 for (int r = 0; r < 8; ++r) {
  const int c = n[r * 32 + (threadIdx.x & 31)];
  t[r] = __reduce_add_sync(~0u, c + 36 * ((c + 63) >> 6));
  z[r] = __ballot_sync(~0u, !c);
 }
#pragma unroll
 for (int k = 0; k < 8; ++k) {
  const int x = ct[k] & 255, h = x >> 5, q = ct[k] >> 8 & 7, c = n[x], w = c + 36 * ((c + 63) >> 6);
  int th = 0, tq = w, mo = 0;
  u32 zq = 0u;
  bool ok = ct[k] >= 0 && c && q != h && !(u >> q & 1);
#pragma unroll
  for (int i = 0; i < k; ++i)
   ok &= !(u >> (8 + i) & 1) || (ct[i] & 255) != x;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
   th = r == h ? t[r] : th;
   tq += r == q ? t[r] : 0;
   zq = r == q ? z[r] : zq;
   mo = r != h ? max(mo, t[r]) : mo;
  }
  if (ok && zq && th > mo && tq < th) {
#pragma unroll
   for (int r = 0; r < 8; ++r)
    t[r] += r == h ? -w : (r == q ? w : 0);
   u |= 1u << q | 256u << k;
   if (h == me) gone |= 1u << (x & 31);
   if (q == me) {
    xin = x;
    fr = __ffs(zq) - 1;
   }
  }
 }
 return fr;
}
#define S6_CLAIM_NEXT() \
 asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.inc.u32 %0, [%2], 0x7fffffff; }" \
       : "=r"(next) : "r"(lane), "l"(head) : "memory")
template <int NT, int NS, int MW, bool CP = false>
SGL_DEVICE void moe_body(const Params& P, const CopyParams* C = nullptr) {
 asm volatile("griddepcontrol.wait;" ::: "memory");
 constexpr int RB = 256;
 constexpr int RGS = RB / 16;
 constexpr int KST = 256;
 constexpr int T = 8 * NT;
 constexpr int XP = KST * 2 + 16;
 constexpr int WB = RGS * 2048;
 constexpr int SRG = 192;
 constexpr int SB = RGS * SRG;
 constexpr int XB = T * XP;
 constexpr int NRB1 = 8192 / RB, NRB2 = 4096 / RB;
 constexpr int ST1 = 16;
 constexpr int MAXP = MW * 32 * 8;
 constexpr int MAXT = 32 + MAXP / T;
 constexpr int NSIG = 4;
 static_assert(NT >= 4, "tiles hold at least 32 tokens");
 constexpr int WG_MIN = 3;
 constexpr int STAGE = (WB + SB + XB + 1023) / 1024 * 1024;
 // Phase 2 splits k in two for ceil(SPLIT_SHARE * CTAs / NRB2) tiles.
 constexpr float SPLIT_SHARE = NT >= 8 ? 0.6f : 1.0f;
 constexpr bool NAMED_BAR = !(NT == 4 && MW == 1);
 constexpr bool EARLY_CLAIM = NAMED_BAR && MW >= 4;
 constexpr bool PREFETCH_FIRST = NT == 4 && MW == 1;
 static_assert(!CP || PREFETCH_FIRST || MW >= 24, "decode expert copies: MW 1 or >= 24");
 constexpr bool CPW = CP && !PREFETCH_FIRST;
 constexpr bool GS_SCALE_LATE = PREFETCH_FIRST;
 constexpr bool TINY_TILE_STG = PREFETCH_FIRST;
 constexpr int TINY_TILE_OFF = WB + SB + 8 * XP;
 constexpr bool SMALL_TILE_STG = NT == 8 && MW <= 8;
 constexpr int SMALL_TILE_OFF = WB + SB + 16 * XP;
 constexpr bool SAME_WIDTH_LOOP = SMALL_TILE_STG && MW == 8;
 constexpr int EPI_BUF_BYTES = NT == 4 ? (MW == 1 ? 16384 : (MW == 2 ? 15360 : (MW <= 4 ? 13312 : 0)))
                    : (NT == 8 && MW <= 8 ? 13312 : 0);
 constexpr int EPI_BUF_TOKENS = (EPI_BUF_BYTES - 16) / ((RB + 4) * 4);
 constexpr bool EPI_SPILL = MW >= 4;
 constexpr bool EPI_FIXED_LOOPS = NT == 8 && MW == 8;
 constexpr bool ACC_SCALE_IN_EPI = (NT == 8 || MW == 1) && MW <= 8 && EPI_BUF_BYTES > 0;
 constexpr bool WARMUP = NT >= (MW < 8 ? 9 : 5);
 constexpr bool GATHER_BY_PRODUCER = NT >= 8;
 constexpr bool X_RELEASE_BY_WARP9 = NT == 4;
 constexpr bool WAIT_X_RELEASE = X_RELEASE_BY_WARP9 && MW > 1;
 constexpr bool DIRECT_FIRST_X = NT == 4 && MW <= 16;
 constexpr int RB_PER_K512 = 512 / RB;
 extern __shared__ __align__(128) u8 smem[];
 u64* bars = reinterpret_cast<u64*>(smem);
 u64* epi = reinterpret_cast<u64*>(smem + 64);
 u64* sfree = reinterpret_cast<u64*>(smem + 96);
 StageInfo* info = reinterpret_cast<StageInfo*>(smem + 128);
 int2* sinfo = reinterpret_cast<int2*>(smem + 320);
 int* scal = reinterpret_cast<int*>(smem + 352);
 int* ftile = reinterpret_cast<int*>(smem + 416);
 int* off = reinterpret_cast<int*>(smem + 544);
 u64* rdy = reinterpret_cast<u64*>(smem + 672);
 u64* rtd = reinterpret_cast<u64*>(smem + 688);
 u64* plr = reinterpret_cast<u64*>(smem + 752);
 u64* eis = reinterpret_cast<u64*>(smem + 696);
 float* gsm = reinterpret_cast<float*>(smem + 768);
 u64* aq_full = reinterpret_cast<u64*>(smem + 704);
 int* aq_slot = reinterpret_cast<int*>(smem + 736);
 u32* bm = reinterpret_cast<u32*>(smem + 1024);
 int* wpre = reinterpret_cast<int*>(bm + 32 * MW);
 int4* tiles = reinterpret_cast<int4*>(wpre + 32 * MW);
 constexpr bool RTG = MW > 16;
 u16* pair_tok =
   RTG ? reinterpret_cast<u16*>(P.rtg + (size_t)blockIdx.x * (MAXP * 3)) : reinterpret_cast<u16*>(tiles + MAXT);
 signed char* lid = reinterpret_cast<signed char*>(pair_tok + MAXP);
 constexpr int ROUTE_BYTES = (32 * MW * 8 + MAXT * 16 + (RTG ? 0 : MAXP * 3) + 127) / 128 * 128;
 u8* stages = smem + (1024 + ROUTE_BYTES + 1023) / 1024 * 1024;
 const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
 const int M = P.M;
 constexpr int PAR_OFF = 65536, PAR_WORD = 65536 + 16384;
 int par_r = 0;
 if (tid == 0) par_r = __ldcg(P.ctr + PAR_WORD);
 int* CB = P.ctr;
 int4 hv0 = make_int4(0, 0, 0, 0), hv1 = hv0;
 {
  const int t = warp * 32 + lane;
  if (t < M) {
   hv0 = reinterpret_cast<const int4*>(P.ids)[t * 2];
   hv1 = reinterpret_cast<const int4*>(P.ids)[t * 2 + 1];
  }
 }
 const float hgs = tid < 64 ? (tid < 32 ? P.gs13[tid] : P.gs2[tid - 32]) * (GS_SCALE_LATE ? 1.f : 256.f) : 0.f;
 int4 ct0, ct1;
 float cg13, cg2;
 if constexpr (CP) {
  ct0 = reinterpret_cast<const int4*>(C->ctab)[0];
  ct1 = reinterpret_cast<const int4*>(C->ctab)[1];
  cg13 = C->bkgs[0];
  cg2 = C->bkgs[1];
 }
 for (int i = tid; i < (CPW ? 64 : 32) * MW; i += blockDim.x)
  bm[i] = 0u;
 if (tid == 352) {
  for (int s = 0; s < NS; ++s) {
   mbar_init(smem_addr(&bars[s]), 1);
   mbar_init(smem_addr(&bars[NS + s]), 8);
  }
  for (int s = 0; s < NSIG; ++s) {
   mbar_init(smem_addr(&epi[s]), 8);
   mbar_init(smem_addr(&sfree[s]), 1);
  }
  for (int s = 0; s < NS; ++s)
   mbar_init(smem_addr(&aq_full[s]), 8);
  if constexpr (EPI_BUF_BYTES > 0) mbar_init(smem_addr(stages + NS * STAGE + EPI_BUF_BYTES - 16), 1);
  mbar_init(smem_addr(rdy), 1);
  mbar_init(smem_addr(rtd), 1);
  mbar_init(smem_addr(eis), 1);
  mbar_init(smem_addr(plr), 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
 }
 __syncthreads();
 u32 cgone = 0u;
 int cxin = -1, cfr0 = -1;
 if constexpr (CPW) {
  for (int i = tid; i < M * 2; i += blockDim.x) {
   const int4 v = reinterpret_cast<const int4*>(P.ids)[i];
   const int ev[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
   for (int k = 0; k < 4; ++k)
    if ((unsigned)ev[k] < 256u) atomicAdd(wpre + ev[k], 1);
  }
  __syncthreads();
  cfr0 = plan_copies(wpre, ct0, ct1, P.local_start >> 5, cgone, cxin);
  if (tid == 0) scal[15] = cfr0;
 }
 if constexpr (CP && PREFETCH_FIRST) {
  if (warp == 0) {
   const int fr = route_copies(P, *C, hv0, hv1, ct0, ct1, lid, bm);
   if (lane == 0) scal[15] = fr;
  }
 } else
 for (int t0 = warp * 32; t0 < MW * 32; t0 += 12 * 32) {
  const int t = t0 + lane;
  u32 em = 0;
  if (t < M) {
   int4 v0 = hv0, v1 = hv1;
   if (t0 != warp * 32) {
    v0 = reinterpret_cast<const int4*>(P.ids)[t * 2];
    v1 = reinterpret_cast<const int4*>(P.ids)[t * 2 + 1];
   }
   const int ev[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
   for (int j = 0; j < 8; ++j) {
    int e = ev[j] - P.local_start;
    bool loc = (unsigned)e < 32u;
    if constexpr (CPW) {
     const bool in = cxin >= 0 && ev[j] == cxin;
     loc = in || (loc && !((cgone >> e) & 1u));
     e = in ? cfr0 : e;
    }
    lid[t * 8 + j] = loc ? (signed char)e : (signed char)-1;
    em |= loc ? 1u << e : 0u;
   }
  }
  u32 mine = 0;
#pragma unroll
  for (int e = 0; e < 32; ++e) {
   const u32 b = __ballot_sync(0xffffffffu, (em >> e) & 1u);
   if (lane == e) mine = b;
  }
  bm[lane * MW + (t0 >> 5)] = mine;
 }
 if (tid < 64) gsm[tid] = GS_SCALE_LATE ? hgs * 256.f : hgs;
 if (tid == 0) scal[14] = par_r;
 __syncthreads();
 int cfr = -1;
 if constexpr (CP) cfr = scal[15];
 {
  const int par = scal[14];
  CB = P.ctr + par * PAR_OFF;
  int* OB = P.ctr + (1 - par) * PAR_OFF;
  for (int i = blockIdx.x * (int)blockDim.x + tid; i < 8192 + 256; i += (int)gridDim.x * (int)blockDim.x)
   OB[i] = 0;
  if (warp == 9 && lane == 0) {
   if (atomicAdd(CB + 6, 1) == (int)gridDim.x - 1) atomicExch(P.ctr + PAR_WORD, 1 - par);
  }
 }
 if constexpr (PREFETCH_FIRST) {
  if (warp == 8) {
   asm volatile("bar.arrive 2, 384;" ::: "memory");
   auto first = [&](auto... copy) {
    wp32_fst(
     bm,
     P.wc13,
     P.x,
     M,
     reinterpret_cast<u8*>(info),
     smem_addr(stages),
     smem_addr(bars),
     (int)blockIdx.x,
     NRB1,
     NS,
     STAGE,
     WB,
     SB,
     XP,
     8 * (WG_MIN - 1),
     copy...);
   };
   if constexpr (CP)
    first(C->bk13, cfr);
   else
    first();
  }
 }
 if (warp == 0) {
  if constexpr (CP) {
   if (lane == 0 && cfr >= 0) {
    gsm[cfr] = cg13 * 256.f;
    gsm[32 + cfr] = cg2 * 256.f;
   }
  }
  int c = 0;
  for (int w = 0; w < MW; ++w) {
   wpre[lane * MW + w] = c;
   c += __popc(bm[lane * MW + w]);
  }
  const int nt = (c + T - 1) / T;
  int rank = lane;
  {
   u32 gtm = 0u, eqm = 0xffffffffu;
#pragma unroll
   for (int b = MW * 32 > 1023 ? 10 : 9; b >= 0; --b) {
    const bool one = (c >> b) & 1;
    const u32 B = __ballot_sync(0xffffffffu, one);
    if (one)
     eqm &= B;
    else {
     gtm |= eqm & B;
     eqm &= ~B;
    }
   }
   rank = __popc(gtm) + __popc(eqm & ((1u << lane) - 1u));
  }
  if constexpr (NT >= 8 && MW <= 8) {
   const int nz = __popc(__ballot_sync(0xffffffffu, c > 0));
   {
    const int m = nz - min(5, nz);
    if (rank < m) rank = rank < (m + 1) / 2 ? 2 * rank : 2 * (m - 1 - rank) + 1;
   }
  }
  int2* rk = reinterpret_cast<int2*>(tiles);
  rk[rank] = make_int2(c, nt);
  __syncwarp();
  const int2 mine = rk[lane];
  int sc = mine.x, st = mine.y;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
   const int a = __shfl_up_sync(0xffffffffu, sc, d), b = __shfl_up_sync(0xffffffffu, st, d);
   if (lane >= d) {
    sc += a;
    st += b;
   }
  }
  __syncwarp();
  rk[lane] = make_int2(sc - mine.x, st - mine.y);
  __syncwarp();
  const int2 ex = rk[rank];
  const int o = ex.x, to = ex.y;
  __syncwarp();
  ftile[lane] = to;
  off[lane] = o;
  for (int k = 0; k < nt; ++k)
   tiles[to + k] = make_int4(lane, o + k * T, min(T, c - k * T), 0);
  int tot_t = nt, tot_p = c;
  for (int s = 16; s > 0; s >>= 1) {
   tot_t += __shfl_xor_sync(0xffffffffu, tot_t, s);
   tot_p += __shfl_xor_sync(0xffffffffu, tot_p, s);
  }
  __syncwarp();
  if (lane == 0) {
   const int nspl = min(tot_t, (int)ceilf(SPLIT_SHARE * gridDim.x / NRB2));
   const int tsplit = tot_t - nspl;
   scal[0] = tot_t;
   scal[2] = NRB1 * tot_t + NRB2 * tsplit + NRB2 * 2 * nspl;
   scal[3] = tot_p;
   scal[4] = tsplit;
   scal[5] = nspl > 0 ? tiles[tsplit].y : tot_p;
  }
 }
 if constexpr (PREFETCH_FIRST) {
  if (warp != 8) asm volatile("bar.sync 2, 384;" ::: "memory");
 } else
  __syncthreads();
 if (tid == 0) mbar_arrive(smem_addr(rtd));
 if (warp < 8) {
#pragma unroll 1
  for (int i0 = tid; i0 < M * 8; i0 += 1024) {
   int ev[4], pv[4];
#pragma unroll
   for (int u = 0; u < 4; ++u)
    ev[u] = i0 + 256 * u < M * 8 ? (int)lid[i0 + 256 * u] : -1;
#pragma unroll
   for (int u = 0; u < 4; ++u) {
    const int t = (i0 + 256 * u) >> 3;
    pv[u] = 0;
    if (ev[u] >= 0) {
     const u32 word = bm[ev[u] * MW + (t >> 5)];
     pv[u] = off[ev[u]] + wpre[ev[u] * MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));
    }
   }
#pragma unroll
   for (int u = 0; u < 4; ++u)
    if (ev[u] >= 0) pair_tok[pv[u]] = (u16)((i0 + 256 * u) >> 3);
  }
  consumer_sync();
  if constexpr (GATHER_BY_PRODUCER) {
   if (tid == 0) mbar_arrive(smem_addr(plr));
  } else {
   if (tid == 0) mbar_arrive(smem_addr(plr));
   {
    const int nz = (scal[3] - scal[5]) * 1024;
    const int zb = nz * (int)blockIdx.x / (int)gridDim.x, ze = nz * ((int)blockIdx.x + 1) / (int)gridDim.x;
    float4* yz = reinterpret_cast<float4*>(P.ypart + (size_t)scal[5] * 4096);
    for (int i = zb + tid; i < ze; i += 256)
     yz[i] = make_float4(0.f, 0.f, 0.f, 0.f);
   }
   const int np_all = scal[3];
   const int pb = np_all * (int)blockIdx.x / (int)gridDim.x;
   const int pe = np_all * ((int)blockIdx.x + 1) / (int)gridDim.x;
   int tile = 0;
   for (int pg = pb; pg < pe; pg += 4) {
    uint4 val[4][2];
    int tl[4], ri[4];
    bool wg[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
     const int p = pg + r;
     tl[r] = 0;
     ri[r] = 0;
     wg[r] = false;
     if (p < pe) {
      while (tile + 1 < scal[0] && tiles[tile + 1].y <= p)
       ++tile;
      tl[r] = tile;
      ri[r] = p - tiles[tile].y;
      wg[r] = (tiles[tile].z + 7) / 8 >= WG_MIN;
      const u16* srow = P.x + (size_t)pair_tok[p] * 4096;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
       const int ch = tid + 256 * h;
       if (wg[r]) {
        const int c64 = ch >> 3, pc = ch & 7, lc = pc ^ (ri[r] & 7);
        u32 v[4];
#pragma unroll
        for (int e2 = 0; e2 < 4; ++e2) {
         const int qp = lc * 8 + e2 * 2;
         const int jj = qp >> 4, pp = qp & 15;
         const int k = c64 * 64 + 16 * ((pp & 7) >> 1) + 4 * jj + ((pp >> 3) << 1);
         v[e2] = __ldg(reinterpret_cast<const unsigned int*>(srow + k));
        }
        val[r][h] = make_uint4(v[0], v[1], v[2], v[3]);
       } else {
        val[r][h] = __ldg(reinterpret_cast<const uint4*>(srow) + ch);
       }
      }
     }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
     if (pg + r < pe) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
       const int ch = tid + 256 * h;
       if (wg[r]) {
        const int c64 = ch >> 3, pc = ch & 7;
        u16* dtile = P.xs + (size_t)tl[r] * 16 * T * XP / 2;
        uint4 vv = val[r][h];
        *reinterpret_cast<uint4*>(dtile + ((size_t)c64 * T + ri[r]) * 64 + pc * 8) = vv;
       } else {
        u8* dst = reinterpret_cast<u8*>(P.xs) + ((size_t)tl[r] * 16 * T + ri[r]) * XP;
        const int st = ch / (KST / 8), w = ch - st * (KST / 8);
        uint4 vv = val[r][h];
        *reinterpret_cast<uint4*>(dst + (size_t)st * T * XP + w * 16) = vv;
       }
      }
     }
    }
   }
   consumer_sync();
  }
  if (tid == 0) mbar_arrive(smem_addr(rdy));
 }
 int ntiles = 0, total = 0, tsplit = 0, psplit = 0;
 if constexpr (PREFETCH_FIRST) {
  if (warp == 8) {
   if (lane == 0) mbar_sleep(smem_addr(rtd), 0);
   __syncwarp();
  }
 }
 ntiles = scal[0];
 total = scal[2];
 tsplit = scal[4];
 psplit = scal[5];
 int* head = CB;
 int* cnt1 = CB + 8;
 int* cnt2 = CB + 8192;
 if (warp >= 8) {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 72;" ::: "memory");
  if constexpr (GATHER_BY_PRODUCER) {
   if (warp >= 9) {
    constexpr int RPS = XB / 8192, CAP = RPS * (NS - 1);
    const int gt = tid - 288;
    if (lane == 0) mbar_sleep(smem_addr(plr), 0);
    __syncwarp();
    const int np_all = scal[3];
    const int pb = np_all * (int)blockIdx.x / (int)gridDim.x;
    const int pe = np_all * ((int)blockIdx.x + 1) / (int)gridDim.x;
    const int ntl_all = scal[0];
    int tile = 0;
    for (int q0 = pb; q0 < pe; q0 += CAP) {
     const int nr = min(CAP, pe - q0);
     for (int i = gt; i < nr * 512; i += 96) {
      const int r = i >> 9, ch = i & 511;
      const u32 dst = smem_addr(stages + (1 + r / RPS) * STAGE + WB + SB + (r % RPS) * 8192 + ch * 16);
      const u16* src = P.x + (size_t)pair_tok[q0 + r] * 4096 + ch * 8;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
     }
     asm volatile("cp.async.commit_group;" ::: "memory");
     asm volatile("cp.async.wait_group 0;" ::: "memory");
     group_sync(3, 96);
     for (int r = 0; r < nr; ++r) {
      const int p = q0 + r;
      while (tile + 1 < ntl_all && tiles[tile + 1].y <= p)
       ++tile;
      const int ri = p - tiles[tile].y;
      const bool wg = (tiles[tile].z + 7) / 8 >= WG_MIN;
      const u8* srow = stages + (1 + r / RPS) * STAGE + WB + SB + (r % RPS) * 8192;
      for (int ch = gt; ch < 512; ch += 96) {
       if (wg) {
        const int c64 = ch >> 3, pc = ch & 7, lc = pc ^ (ri & 7);
        u32 v[4];
#pragma unroll
        for (int e2 = 0; e2 < 4; ++e2) {
         const int qp = lc * 8 + e2 * 2;
         const int jj = qp >> 4, pp = qp & 15;
         const int k = c64 * 64 + 16 * ((pp & 7) >> 1) + 4 * jj + ((pp >> 3) << 1);
         v[e2] = *reinterpret_cast<const u32*>(srow + k * 2);
        }
        u16* dtile = P.xs + (size_t)tile * 16 * T * XP / 2;
        *reinterpret_cast<uint4*>(dtile + ((size_t)c64 * T + ri) * 64 + pc * 8) =
          make_uint4(v[0], v[1], v[2], v[3]);
       } else {
        u8* dst = reinterpret_cast<u8*>(P.xs) + ((size_t)tile * 16 * T + ri) * XP;
        const int st = ch / (KST / 8), w = ch - st * (KST / 8);
        uint4 vv = *reinterpret_cast<const uint4*>(srow + ch * 16);
        *reinterpret_cast<uint4*>(dst + (size_t)st * T * XP + w * 16) = vv;
       }
      }
     }
     group_sync(3, 96);
    }
    {
     const int nz = (scal[3] - scal[5]) * 1024;
     const int zb = nz * (int)blockIdx.x / (int)gridDim.x, ze = nz * ((int)blockIdx.x + 1) / (int)gridDim.x;
     float4* yz = reinterpret_cast<float4*>(P.ypart + (size_t)scal[5] * 4096);
     for (int i = zb + gt; i < ze; i += 96)
      yz[i] = make_float4(0.f, 0.f, 0.f, 0.f);
     group_sync(3, 96);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if (gt == 0) red_release_add(CB + 3, 1);
   }
  }
  if (warp >= 10) {
   {
    const int et = tid - 320;
    auto epi_stores = [&](const StageInfo& f, const float* stg, int t0, int nthr) {
     constexpr int SP = RB + 4;
     const int ntl = (f.n + 7) >> 3;
     const int nn = f.n;
     if (f.phase == 1) {
      const float gsc = gsm[f.e];
      auto swiglu2 = [&](int tok, int row) -> u32 {
       const float* r = stg + tok * SP + row;
       const float2 gv = *reinterpret_cast<const float2*>(r), uv = *reinterpret_cast<const float2*>(r + 8);
       return swiglu_bf16x2(gv.x, gv.y, uv.x, uv.y, gsc);
      };
      if (ntl >= WG_MIN) {
       u16* dt = P.inter + (size_t)f.tile * 16 * T * XP / 2;
       const int nr = nn;
       const int pc = t0 & 7, rst = nthr >> 3;
       int c64l = (t0 >> 3) / nr, tok = (t0 >> 3) - ((t0 >> 3) / nr) * nr;
       for (; c64l < RB / 128; tok += rst, c64l += tok >= nr ? 1 : 0, tok -= tok >= nr ? nr : 0) {
        const int lc = pc ^ (tok & 7);
        u32 h[4] = {0u, 0u, 0u, 0u};
#pragma unroll
        for (int e2 = 0; e2 < 4; ++e2) {
         const int il = 64 * c64l + 16 * e2 + 4 * (lc >> 1) + 2 * (lc & 1);
         h[e2] = swiglu2(tok, 16 * (il >> 3) + (il & 7));
        }
        const int c64g = (RB / 128) * f.rb + c64l;
        *reinterpret_cast<uint4*>(dt + ((size_t)c64g * T + tok) * 64 + pc * 8) =
          make_uint4(h[0], h[1], h[2], h[3]);
       }
      } else {
       for (int o = t0; o < nn * (RB / 16); o += nthr) {
        const int tok = o / (RB / 16), j8 = o - tok * (RB / 16);
        u32 h[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
         h[q] = swiglu2(tok, 16 * j8 + 2 * q);
        const int ig = (RB / 2) * f.rb + 8 * j8;
        *reinterpret_cast<uint4*>(
          reinterpret_cast<u8*>(P.inter) + (((size_t)f.tile * 16 + ig / KST) * T + tok) * XP +
          (ig % KST) * 2) = make_uint4(h[0], h[1], h[2], h[3]);
       }
      }
     } else {
      const float gsc = gsm[32 + f.e];
      auto down_rows = [&](int tok, int r4) { return *reinterpret_cast<const float4*>(stg + tok * SP + 4 * r4); };
      const bool full_k = f.tile < tsplit;
      if (full_k) {
       for (int o = t0; o < nn * (RB / 4); o += nthr) {
        const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
        float4 v = down_rows(tok, r4);
        v = scale4(v, gsc);
        st_bf4(P.yh + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4, v);
       }
      } else
       for (int o = t0; o < nn * (RB / 4); o += nthr) {
        const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
        float4 v = down_rows(tok, r4);
        v = scale4(v, gsc);
        red_add_v4(P.ypart + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4, v);
       }
     }
    };
    int q_sig = 0;
    u32 tmc_ph = 0u;
    for (int qe = 0;; ++qe) {
     mbar_sleep(smem_addr(&aq_full[qe % NS]), (qe / NS) & 1);
     const int sl = aq_slot[qe % NS];
     const int j = q_sig % NSIG;
     if (sl >= 0) {
      const StageInfo f = info[sl];
      if constexpr (EPI_BUF_BYTES > 0) {
       u8* const wbuf = stages + NS * STAGE;
       constexpr int SP = RB + 4;
       const float* const stg = reinterpret_cast<const float*>(
         stages + sl * STAGE + (SMALL_TILE_STG && f.n <= 16 ? SMALL_TILE_OFF : 0) +
         (TINY_TILE_STG && f.n <= 8 ? TINY_TILE_OFF : 0));
       auto wpa_g1 = [&](const StageInfo& f, const float* src, int tlo, int thi) {
        const int nn = f.n, ntl = (nn + 7) >> 3;
        if constexpr (EPI_FIXED_LOOPS) {
         const float gsc = gsm[f.e] * 64.f;
         auto sw2 = [&](const float* rr) -> u32 {
          const float2 gv = *reinterpret_cast<const float2*>(rr),
                uv = *reinterpret_cast<const float2*>(rr + 8);
          const float g0 = gv.x, g1 = gv.y, u0 = uv.x, u1 = uv.y;
          return swiglu_bf16x2(g0, g1, u0, u1, gsc);
         };
         if (ntl >= WG_MIN) {
          u16* dt = P.inter + (size_t)f.tile * 16 * T * XP / 2;
          const int nr = nn;
          const int th = min(thi, nr);
          const int pc = et & 7, tk0 = tlo + (et >> 3);
          const int lc = pc ^ (tk0 & 7);
          const int rb0 = 16 * (lc >> 2) + ((2 * lc) & 7);
#pragma unroll 1
          for (int c64l = 0; c64l < 2; ++c64l) {
           const float* s = src + tk0 * SP + 128 * c64l + rb0;
           uint4* d =
             reinterpret_cast<uint4*>(dt + ((size_t)((RB / 128) * f.rb + c64l) * T + tk0) * 64 + pc * 8);
           for (int tok = tk0; tok < th; tok += 8, s += 8 * SP, d += 64) {
            u32 h[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (int e2 = 0; e2 < 4; ++e2)
             h[e2] = sw2(s + 32 * e2);
            *d = make_uint4(h[0], h[1], h[2], h[3]);
           }
          }
         } else {
          const int te = min(thi, nn);
          const int j8 = et & 15, tk0 = tlo + (et >> 4);
          const int ig = (RB / 2) * f.rb + 8 * j8;
          const float* s = src + tk0 * SP + 16 * j8;
          u8* d = reinterpret_cast<u8*>(P.inter) + (((size_t)f.tile * 16 + ig / KST) * T + tk0) * XP +
              (ig % KST) * 2;
          for (int tok = tk0; tok < te; tok += 4, s += 4 * SP, d += 4 * XP) {
           u32 h[4];
#pragma unroll
           for (int q = 0; q < 4; ++q)
            h[q] = sw2(s + 2 * q);
           *reinterpret_cast<uint4*>(d) = make_uint4(h[0], h[1], h[2], h[3]);
          }
         }
         return;
        }
        const float gsc = gsm[f.e] * (ACC_SCALE_IN_EPI ? 64.f : 1.f);
        auto ld2 = [&](int tok, int row) -> u32 {
         const float* rr = src + tok * SP + row;
         const float2 gv = *reinterpret_cast<const float2*>(rr), uv = *reinterpret_cast<const float2*>(rr + 8);
         const float g0 = gv.x, g1 = gv.y, u0 = uv.x, u1 = uv.y;
         return swiglu_bf16x2(g0, g1, u0, u1, gsc);
        };
        if (ntl >= WG_MIN) {
         u16* dt = P.inter + (size_t)f.tile * 16 * T * XP / 2;
         const int nr = nn;
         const int len = min(thi, nr) - tlo;
         const int pc = et & 7;
         for (int o = et; o < len * (RB / 16); o += 64) {
          const int rest = o >> 3, c64l = rest >= len ? 1 : 0, tok = tlo + rest - (c64l ? len : 0);
          const int lc = pc ^ (tok & 7);
          u32 h[4] = {0u, 0u, 0u, 0u};
#pragma unroll
          for (int e2 = 0; e2 < 4; ++e2) {
           const int il = 64 * c64l + 16 * e2 + 4 * (lc >> 1) + 2 * (lc & 1);
           h[e2] = ld2(tok, 16 * (il >> 3) + (il & 7));
          }
          const int c64g = (RB / 128) * f.rb + c64l;
          *reinterpret_cast<uint4*>(dt + ((size_t)c64g * T + tok) * 64 + pc * 8) =
            make_uint4(h[0], h[1], h[2], h[3]);
         }
        } else {
         const int te = min(thi, nn);
         for (int o = et + tlo * (RB / 16); o < te * (RB / 16); o += 64) {
          const int tok = o / (RB / 16), j8 = o - tok * (RB / 16);
          u32 h[4];
#pragma unroll
          for (int q = 0; q < 4; ++q)
           h[q] = ld2(tok, 16 * j8 + 2 * q);
          const int ig = (RB / 2) * f.rb + 8 * j8;
          *reinterpret_cast<uint4*>(
            reinterpret_cast<u8*>(P.inter) + (((size_t)f.tile * 16 + ig / KST) * T + tok) * XP +
            (ig % KST) * 2) = make_uint4(h[0], h[1], h[2], h[3]);
         }
        }
       };
       auto wpa_g2 = [&](const StageInfo& f, const float* src, int tlo, int thi) {
        const float gsc = gsm[32 + f.e] * (ACC_SCALE_IN_EPI ? 64.f : 1.f);
        const bool full_k = f.tile < tsplit;
        const int te = min(thi, f.n);
        if constexpr (EPI_FIXED_LOOPS) {
         const float* s = src + tlo * SP + 4 * et;
         if (full_k) {
          u16* d = P.yh + (size_t)(f.p0 + tlo) * 4096 + f.rb * RB + 4 * et;
          for (int tok = tlo; tok < te; ++tok, s += SP, d += 4096) {
           float4 v = *reinterpret_cast<const float4*>(s);
           v = scale4(v, gsc);
           const u32 lo = (u32)f2bf(v.x) | ((u32)f2bf(v.y) << 16),
                hi = (u32)f2bf(v.z) | ((u32)f2bf(v.w) << 16);
           asm volatile("st.global.v2.b32 [%0], {%1, %2};" ::"l"(d), "r"(lo), "r"(hi) : "memory");
          }
         } else {
          float* yr = P.ypart + (size_t)(f.p0 + tlo) * 4096 + f.rb * RB + 4 * et;
          for (int tok = tlo; tok < te; ++tok, s += SP, yr += 4096) {
           float4 v = *reinterpret_cast<const float4*>(s);
           v = scale4(v, gsc);
           red_add_v4(yr, v);
          }
         }
         return;
        }
        if (full_k) {
         for (int o = et + tlo * (RB / 4); o < te * (RB / 4); o += 64) {
          const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
          float4 v = *reinterpret_cast<const float4*>(src + tok * SP + 4 * r4);
          v = scale4(v, gsc);
          st_bf4(P.yh + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4, v);
         }
        } else
         for (int o = et + tlo * (RB / 4); o < te * (RB / 4); o += 64) {
          const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
          float4 v = *reinterpret_cast<const float4*>(src + tok * SP + 4 * r4);
          v = scale4(v, gsc);
          red_add_v4(P.ypart + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4, v);
         }
       };
       int nn = f.n;
       const int nb = min(nn, EPI_BUF_TOKENS);
       const u32 bytes = (u32)(nb * (SP * 4));
       const u32 cb = smem_addr(wbuf + EPI_BUF_BYTES - 16);
       group_sync(15, 64);
       [[maybe_unused]] float* gscr =
         reinterpret_cast<float*>(const_cast<u32*>(P.wpa)) + (size_t)blockIdx.x * ((64 * 1040) / 4);
       if (et == 0) {
        mbar_arrive_tx(cb, bytes);
        asm volatile(
          "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::
            "r"(smem_addr(wbuf)),
          "r"(smem_addr(stg)),
          "r"(bytes),
          "r"(cb)
          : "memory");
        if (EPI_SPILL && nn > nb) {
         for (int t0 = nb; t0 < nn; t0 += nb) {
          const u32 cbytes = (u32)(min(nb, nn - t0) * (SP * 4));
          asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(
                  gscr + (size_t)(t0 - nb) * SP),
                "r"(smem_addr(stg + t0 * SP)),
                "r"(cbytes)
                : "memory");
         }
         asm volatile("cp.async.bulk.commit_group;" ::: "memory");
         asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
        }
       }
       if constexpr (EPI_SPILL) {
        if (nn > nb) group_sync(15, 64);
       } else {
        if (nn > nb) {
         if (f.phase == 1)
          wpa_g1(f, stg, nb, 1 << 20);
         else
          wpa_g2(f, stg, nb, 1 << 20);
        }
       }
       mbar_wait(cb, tmc_ph);
       tmc_ph ^= 1u;
       __syncwarp();
       if constexpr (NAMED_BAR)
        nb_arrive(4 + sl, 96);
       else if (lane == 0)
        mbar_arrive_n(smem_addr(&bars[NS + sl]), 4);
       const float* cpy = reinterpret_cast<const float*>(wbuf);
       if (f.phase == 1)
        wpa_g1(f, cpy, 0, nb);
       else
        wpa_g2(f, cpy, 0, nb);
       if constexpr (EPI_SPILL)
        if (nn > nb) {
         if (et == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
         for (int t0 = nb; t0 < nn; t0 += nb) {
          const u32 cbytes = (u32)(min(nb, nn - t0) * (SP * 4));
          group_sync(15, 64);
          if (et == 0) {
           mbar_arrive_tx(cb, cbytes);
           asm volatile(
             "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::
               "r"(smem_addr(wbuf)),
             "l"(gscr + (size_t)(t0 - nb) * SP),
             "r"(cbytes),
             "r"(cb)
             : "memory");
          }
          mbar_sleep(cb, tmc_ph);
          tmc_ph ^= 1u;
          const float* ck = cpy - (size_t)t0 * SP;
          if (f.phase == 1)
           wpa_g1(f, ck, t0, t0 + nb);
          else
           wpa_g2(f, ck, t0, t0 + nb);
         }
        }
      } else {
       epi_stores(f, reinterpret_cast<const float*>(stages + sl * STAGE), et, 64);
       __syncwarp();
       if constexpr (NAMED_BAR)
        nb_arrive(4 + sl, 96);
       else if (lane == 0)
        mbar_arrive_n(smem_addr(&bars[NS + sl]), 4);
      }
      if (et == 0) {
       mbar_sleep(smem_addr(&sfree[j]), ((q_sig / NSIG) & 1) ^ 1);
       sinfo[j] = make_int2(f.phase, f.phase == 1 ? f.tile * 16 + f.rb * RB / 512 : f.tile);
      }
     } else if (et == 0) {
      mbar_sleep(smem_addr(&sfree[j]), ((q_sig / NSIG) & 1) ^ 1);
      sinfo[j] = make_int2(-1, 0);
     }
     __syncwarp();
     if (lane == 0) mbar_arrive_n(smem_addr(&epi[j]), 4);
     ++q_sig;
     if (sl < 0) break;
    }
   }
   return;
  }
  if (warp == 8) {
   const u64 pol_w = policy_evict_first();
   const u64 pol_x = policy_evict_last();
   const u32 stage0 = smem_addr(stages), bars0 = smem_addr(bars);
   int it = 0;
   int item = blockIdx.x;
   bool gathered = false;
   int early = 0;
   int nb_le = -1000;
   if constexpr (WARMUP) {
    if (item < total && early == 0) {
     int ph2, tl2, rb2, ks2, kss2;
     decode_item2(item, ntiles, tsplit, NRB1, NRB2, 1, 2, ph2, tl2, rb2, ks2, kss2);
     if (lane == 0) {
      int4* fi = reinterpret_cast<int4*>(&info[0]);
      fi[0] = make_int4(-2, 1, tl2, 0);
      fi[1] = make_int4(0, 0, 1, tiles[tl2].z);
      fi[2] = make_int4(0, 0, 0, 0);
      mbar_arrive(smem_addr(&bars[0]));
     }
     __syncwarp();
     it = 1;
    }
   }
   for (;;) {
    if (item >= total) {
     const int s = it % NS;
     const u32 ph = (it / NS) & 1;
     if constexpr (NAMED_BAR) {
      if (it >= NS) nb_sync(4 + s, (it - NS == nb_le) ? 96 : 288);
     }
     if (lane == 0) {
      if constexpr (!NAMED_BAR) mbar_sleep(smem_addr(&bars[NS + s]), ph ^ 1);
      info[s].item = -1;
      mbar_arrive(smem_addr(&bars[s]));
     }
     break;
    }
    int next;
    if constexpr (!EARLY_CLAIM) {
     asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.add.u32 %0, [%2], 1; }"
            : "=r"(next)
            : "r"(lane), "l"(head)
            : "memory");
    }
    int phase, tile, rb, ks, kss;
    decode_item2(item, ntiles, tsplit, NRB1, NRB2, 1, 2, phase, tile, rb, ks, kss);
    const int nst = phase == 1 ? ST1 : (kss == 2 ? 8 : 16);
    int ccl = EARLY_CLAIM && nst >= 8 ? nst - 1 - 3 : 0;
    if constexpr (EARLY_CLAIM) {
     if (ccl <= 0) {
      S6_CLAIM_NEXT();
      ccl = 1 << 20;
     }
    }
    const int4 tl = tiles[tile];
    const int e = tl.x, p0 = tl.y, n = tl.z;
    const int kc_item = phase == 1 ? 0 : ks * (kss == 2 ? 8 : 16);
    const u16* xrow0 = nullptr;
    u32 rmask = 0;
    u32 lrdy = 0;
    const bool xdir = DIRECT_FIRST_X && item == (int)blockIdx.x && phase == 1 && (n + 7) / 8 < WG_MIN;
    if (xdir) {
     if (lane == 0) mbar_sleep(smem_addr(plr), 0);
     __syncwarp();
     if (lane < n) xrow0 = P.x + (size_t)pair_tok[p0 + lane] * 4096;
    }
    if constexpr (NAMED_BAR) lrdy = phase == 1 && gathered && !xdir ? 0xffffffffu : 0u;
    int st_first = 0;
    if (PREFETCH_FIRST && DIRECT_FIRST_X && item == (int)blockIdx.x && phase == 1) {
     if (xdir) {
      st_first = NS;
      it += NS;
     }
    }
    for (int st = st_first; st < nst; ++st, ++it) {
     if constexpr (EARLY_CLAIM) {
      if (st >= ccl) {
       S6_CLAIM_NEXT();
       ccl = 1 << 20;
      }
     }
     u32 nb_was = 0;
     if constexpr (NAMED_BAR && NAMED_BAR) {
      nb_was = it - NS == nb_le;
      if (st == nst - 1) nb_le = it;
     }
     if (it < early) {
      if (!gathered) {
       if (lane == 0) {
        wait_geq(CB + 3, (int)gridDim.x);
        asm volatile("fence.proxy.async.global;" ::: "memory");
       }
       __syncwarp();
       gathered = true;
      }
      const int se = it % NS;
      const u32 fulle = bars0 + se * 8, sbe = stage0 + se * STAGE;
      const u8* xre = reinterpret_cast<const u8*>(P.xs) + (size_t)tile * 16 * T * XP;
      if ((n + 7) / 8 >= WG_MIN) {
       if (lane < 4)
        bulk_g2s(
          sbe + WB + SB + lane * T * 128,
          xre + ((size_t)(st * 4 + lane) * T) * 128,
          ((n + 7) & ~7) * 128,
          fulle,
          pol_x);
      } else if (lane == 0) {
       bulk_g2s(sbe + WB + SB, xre + (size_t)st * T * XP, n * XP, fulle, pol_x);
      }
      continue;
     }
     const int s = it % NS;
     const u32 ph = (it / NS) & 1;
     u8* sbase = stages + s * STAGE;
     const u32 full = bars0 + s * 8;
     const int kc0 = kc_item + st;
     if constexpr (NAMED_BAR) {
      const u32 lrest3 = ((1u << (nst - st)) - 1u) << kc0;
      if ((lrdy & lrest3) == lrest3) {
       const bool wgl = (n + 7) / 8 >= WG_MIN;
       const int nrx = phase == 1 ? 32 : 16;
       const u8* wq = (phase == 1 ? P.wc13 : P.wc2) + ((size_t)(e * 16 + kc0) * nrx + rb) * (WB + SB);
       if constexpr (CP)
        wq = copy_block(wq, e, (size_t)(kc0 * nrx + rb) * (WB + SB), phase == 1 ? C->bk13 : C->bk2, cfr);
       const u32 wqs = nrx * (WB + SB);
       const u8* xbq =
         reinterpret_cast<const u8*>(phase == 2 ? P.inter : P.xs) + (size_t)tile * 16 * T * XP;
       const u8* xq = wgl ? xbq + ((size_t)(kc0 * 4) * T) * 128 : xbq + (size_t)kc0 * T * XP;
       const u32 xqs = wgl ? 4 * T * 128 : T * XP;
       const u32 xqb = wgl ? ((n + 7) & ~7) * 128 : n * XP;
       const u32 ltx3 = WB + SB + (wgl ? 4 * xqb : xqb);
       int sl = s, stl = st;
       u32 fl = full;
       for (;;) {
        const int l4e = MW >= 4 && ccl < nst - 1 ? ccl : nst - 1;
        if (NT >= 8 && stl >= NS && stl < l4e) {
         for (;;) {
          asm volatile("bar.sync %0, 288;" ::"r"(4 + sl) : "memory");
          if (elect_one()) {
           mbar_arrive_tx(fl, ltx3);
           const u32 sd = stage0 + sl * STAGE;
           bulk_g2s(sd, wq, WB + SB, fl, pol_w);
           if (wgl) {
#pragma unroll
            for (int c = 0; c < 4; ++c)
             bulk_g2s(sd + WB + SB + c * T * 128, xq + c * T * 128, xqb, fl, pol_x);
           } else {
            bulk_g2s(sd + WB + SB, xq, xqb, fl, pol_x);
           }
          }
          __syncwarp();
          wq += wqs;
          xq += xqs;
          ++it;
          ++stl;
          if (++sl == NS) sl = 0;
          fl = bars0 + sl * 8;
          if (stl == l4e) break;
         }
         nb_was = 0;
         nb_le = it;
        }
        if constexpr (MW >= 4) {
         if (stl >= ccl) {
          S6_CLAIM_NEXT();
          ccl = 1 << 20;
         }
        }
        if (it >= NS) nb_sync(4 + sl, nb_was ? 96 : 288);
        if (elect_one()) {
         if (stl == 0 || stl == nst - 1) {
          int4* fi = reinterpret_cast<int4*>(&info[sl]);
          fi[0] = make_int4(item, phase, tile, rb);
          fi[1] = make_int4(ks, stl, stl == nst - 1, n);
          fi[2] = make_int4(p0, e, 0, 0);
         }
         mbar_arrive_tx(fl, ltx3);
         const u32 sd = stage0 + sl * STAGE;
         bulk_g2s(sd, wq, WB + SB, fl, pol_w);
         if (wgl) {
#pragma unroll
          for (int c = 0; c < 4; ++c)
           bulk_g2s(sd + WB + SB + c * T * 128, xq + c * T * 128, xqb, fl, pol_x);
         } else {
          bulk_g2s(sd + WB + SB, xq, xqb, fl, pol_x);
         }
        }
        __syncwarp();
        wq += wqs;
        xq += xqs;
        ++it;
        if (++stl == nst) break;
        if (++sl == NS) sl = 0;
        fl = bars0 + sl * 8;
        nb_was = it - NS == nb_le;
        if (stl == nst - 1) nb_le = it;
       }
       st = nst - 1;
       --it;
       continue;
      }
     }
     if constexpr (NAMED_BAR) {
      if (it >= NS) nb_sync(4 + s, nb_was ? 96 : 288);
     }
     if (lane == 0) {
      if constexpr (!NAMED_BAR) mbar_sleep(smem_addr(&bars[NS + s]), ph ^ 1);
      if (WAIT_X_RELEASE && it == 0) mbar_sleep(smem_addr(eis), 0);
      {
       int4* fi = reinterpret_cast<int4*>(&info[s]);
       fi[0] = make_int4(item, phase, tile, rb);
       fi[1] = make_int4(ks, st, st == nst - 1, n);
       fi[2] = make_int4(p0, e, 0, 0);
      }
      const bool wgt = (n + 7) / 8 >= WG_MIN;
      mbar_arrive_tx(
        full,
        WB + SB +
          (wgt ? 4 * ((n + 7) & ~7) * 128 : (phase == 2 || !xdir ? n * XP : n * KST * 2)));
     }
     __syncwarp();
     if (lane == 0) {
      const u32 dst = stage0 + s * STAGE;
      const u8* wsrc = phase == 1 ? P.wc13 + ((size_t)(e * 16 + kc0) * 32 + rb) * (WB + SB)
                    : P.wc2 + ((size_t)(e * 16 + kc0) * 16 + rb) * (WB + SB);
      if constexpr (CP)
       wsrc = copy_block(
         wsrc, e, (size_t)(kc0 * (phase == 1 ? 32 : 16) + rb) * (WB + SB), phase == 1 ? C->bk13 : C->bk2, cfr);
      bulk_g2s(dst, wsrc, WB + SB, full, pol_w);
     }
     if (phase == 2) {
      const u32 need = 1u << kc0;
      if ((rmask & need) != need) {
       const bool ok = lane < 16 && ld_acquire(&cnt1[tile * 16 + lane]) >= RB_PER_K512;
       rmask = __ballot_sync(0xffffffffu, ok);
       if constexpr (NAMED_BAR) lrdy = rmask;
       if (lane == 0) asm volatile("fence.proxy.async.global;" ::: "memory");
      }
      if (lane == 0 && (rmask & need) != need) {
       wait_geq(&cnt1[tile * 16 + kc0], RB_PER_K512);
       asm volatile("fence.proxy.async.global;" ::: "memory");
      }
      __syncwarp();
     }
     if (xdir) {
      if (xrow0) bulk_g2s(smem_addr(sbase + WB + SB + lane * XP), xrow0 + kc0 * 256, KST * 2, full, pol_x);
     } else {
      if (phase == 1 && !gathered) {
       if (lane == 0) {
        wait_geq(CB + 3, (int)gridDim.x);
        asm volatile("fence.proxy.async.global;" ::: "memory");
       }
       __syncwarp();
       gathered = true;
       if constexpr (NAMED_BAR) lrdy = 0xffffffffu;
      }
      const u8* xreg =
        reinterpret_cast<const u8*>(phase == 2 ? P.inter : P.xs) + (size_t)tile * 16 * T * XP;
      if ((n + 7) / 8 >= WG_MIN) {
       if (lane < 4)
        bulk_g2s(
          smem_addr(sbase + WB + SB + lane * T * 128),
          xreg + ((size_t)(kc0 * 4 + lane) * T) * 128,
          ((n + 7) & ~7) * 128,
          full,
          pol_x);
      } else if (lane == 0) {
       bulk_g2s(smem_addr(sbase + WB + SB), xreg + (size_t)kc0 * T * XP, n * XP, full, pol_x);
      }
     }
    }
    if constexpr (EARLY_CLAIM) {
     if (ccl < (1 << 20))
      S6_CLAIM_NEXT();
    }
    item = (int)gridDim.x + __shfl_sync(0xffffffffu, next, 0);
   }
   return;
  }
  if (warp == 9) {
   if constexpr (X_RELEASE_BY_WARP9) {
    if (lane == 0) {
     mbar_sleep(smem_addr(rdy), 0);
     red_release_add(CB + 3, 1);
     if (WAIT_X_RELEASE) mbar_arrive(smem_addr(eis));
    }
   }
   if (lane == 0) {
    for (int q = 0;; ++q) {
     const int j = q % NSIG;
     mbar_sleep_h<200>(smem_addr(&epi[j]), (q / NSIG) & 1);
     const int2 si = sinfo[j];
     mbar_arrive(smem_addr(&sfree[j]));
     if (si.x < 0) break;
     red_release_add(si.x == 1 ? &cnt1[si.y] : (&cnt2[si.y]), 1);
    }
   }
   return;
  }
  return;
 }
 asm volatile("setmaxnreg.inc.sync.aligned.u32 216;" ::: "memory");
 const int kw = 0, rw = warp;
 int q_epi = 0;
 const int g = lane >> 2, tig = lane & 3;
 float acc[2][NT][4], acc2[2][NT][4];
 zero_acc<0>(acc);
 zero_acc<0>(acc2);
 int it = 0;
 if constexpr (SAME_WIDTH_LOOP) {
  int s = 0, qm = 0;
  u32 ph = 0;
  StageInfo f;
  mbar_wait(smem_addr(&bars[0]), 0);
  f = info[0];
  int nst = (f.item == -2) ? 1 : (f.phase == 1 ? ST1 : (f.tile >= tsplit ? 8 : 16));
  for (;;) {
   const bool warm = f.item == -2;
   if (f.item < 0 && !warm) {
    __syncwarp();
    if (warp == 0 && lane == 0) aq_slot[qm] = -1;
    if (lane == 0) mbar_arrive(smem_addr(&aq_full[qm]));
    break;
   }
   if (warm) nb_arrive(4 + s, 288);
   const int ntl = (f.n + 7) >> 3;
   auto il_path = [&](auto k) {
    constexpr int KN = decltype(k)::value;
    constexpr bool WG = KN >= WG_MIN;
    bool wm = warm;
    for (;;) {
     [[maybe_unused]] DsCarry<WG ? 1 : KN> ds_cr;
     if constexpr (!WG) ds_czero(ds_cr);
     for (int st = 0; st < nst; ++st) {
      if (st > 0) {
       nb_arrive(4 + s, 288);
       if (++s == NS) {
        s = 0;
        ph ^= 1;
       }
       mbar_wait(smem_addr(&bars[s]), ph);
      }
      const u8* sbase = stages + s * STAGE;
      const u8* wbase = sbase + ((kw * RGS + rw * 2) * 2048 + lane * 16);
      const u8* sclb = sbase + (WB + (kw * RGS + rw * 2) * SRG + lane * 12);
      if constexpr (WG)
       stage_compute_wg<NT, KN>(acc, wbase, sclb, smem_addr(sbase + WB + SB), T);
      else
       stage_ds<ds_mode(NT, KN, MW) == 2, NT, KN>(
         acc, acc2, wbase, sclb, sbase + (WB + SB + g * XP + kw * 512 + tig * 32), XP, ds_cr);
      __syncwarp();
     }
     if constexpr (!WG) ds_flush<ds_mode(NT, KN, MW) == 2, NT, KN>(acc, acc2, ds_cr);
     if (wm) {
      zero_acc<0>(acc);
      zero_acc<0>(acc2);
      __syncwarp();
      if (++s == NS) {
       s = 0;
       ph ^= 1;
      }
      mbar_wait(smem_addr(&bars[s]), ph);
      f = info[s];
     } else {
      int sn = s + 1;
      u32 phn = ph;
      if (sn == NS) {
       sn = 0;
       phn ^= 1;
      }
      StageInfo fn;
      const bool rd = mbar_test(smem_addr(&bars[sn]), phn);
      if (rd) fn = info[sn];
      {
       constexpr int SP = RB + 4;
       float* stg = reinterpret_cast<float*>(stages + s * STAGE + (WG ? 0 : SMALL_TILE_OFF));
       if constexpr (WG) consumer_sync();
#pragma unroll
       for (int b = 0; b < KN; ++b)
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
         for (int c = 0; c < 4; ++c)
          stg[(kw * T + b * 8 + 2 * tig + (c & 1)) * SP + 16 * (2 * rw + a) + g + 8 * (c >> 1)] =
            acc[a][b][c];
       asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
       __syncwarp();
       if (warp == 0 && lane == 0) aq_slot[qm] = s;
       if (lane == 0) mbar_arrive(smem_addr(&aq_full[qm]));
       if (++qm == NS) qm = 0;
      }
      zero_acc<0>(acc);
      if (!rd) {
       mbar_wait(smem_addr(&bars[sn]), phn);
       fn = info[sn];
      }
      s = sn;
      ph = phn;
      f = fn;
     }
     wm = false;
     {
      nst = f.phase == 1 ? ST1 : (f.tile >= tsplit ? 8 : 16);
      const bool stay = f.item >= 0 && ((f.n + 7) >> 3) == KN;
      if (!stay) break;
     }
    }
   };
   if (ntl >= WG_MIN) {
    switch (ntl) {
     case 3:
      il_path(IntConst<3>{});
      break;
     case 4:
      il_path(IntConst<4>{});
      break;
     case 5:
      il_path(IntConst<5>{});
      break;
     case 6:
      il_path(IntConst<6>{});
      break;
     case 7:
      il_path(IntConst<7>{});
      break;
     default:
      il_path(IntConst<8>{});
      break;
    }
   } else {
    switch (ntl) {
     case 1:
      il_path(IntConst<1>{});
      break;
     default:
      il_path(IntConst<2>{});
      break;
    }
   }
  }
 } else
  for (;;) {
   int s, ntl;
   u32 ph;
   StageInfo f;
   {
    s = it % NS;
    ph = (it / NS) & 1;
    mbar_wait(smem_addr(&bars[s]), ph);
    f = info[s];
    const bool warm = WARMUP && f.item == -2;
    if (f.item < 0 && !warm) {
     __syncwarp();
     if (warp == 0 && lane == 0) aq_slot[q_epi % NS] = -1;
     if (lane == 0) mbar_arrive(smem_addr(&aq_full[q_epi % NS]));
     break;
    }
    if constexpr (NAMED_BAR) {
     if (warm) nb_arrive(4 + s, 288);
    }
    ntl = (f.n + 7) >> 3;
    const int nst = warm ? 1 : (f.phase == 1 ? ST1 : (f.tile >= tsplit ? 8 : 16));
    auto item_path = [&](auto k) {
     constexpr int KN = decltype(k)::value;
     constexpr bool WG = KN >= WG_MIN;
     constexpr int DS = ds_mode(NT, KN, MW);
     if constexpr (NT >= KN) {
      [[maybe_unused]] DsCarry<WG ? 1 : KN> ds_cr;
      if constexpr (!WG && DS != 0) ds_czero(ds_cr);
      for (int st = 0; st < nst; ++st) {
       if (st > 0) {
        if constexpr (NAMED_BAR)
         nb_arrive(4 + s, 288);
        else if (lane == 0)
         mbar_arrive(smem_addr(&bars[NS + s]));
        if (++s == NS) {
         s = 0;
         ph ^= 1;
        }
        mbar_wait(smem_addr(&bars[s]), ph);
       }
       const u8* sbase = stages + s * STAGE;
       const u8* wbase = sbase + ((kw * RGS + rw * 2) * 2048 + lane * 16);
       const u8* sclb = sbase + (WB + (kw * RGS + rw * 2) * SRG + lane * 12);
       const u8* xb = sbase + (WB + SB + g * XP + kw * 512 + tig * 32);
       if constexpr (WG)
        stage_compute_wg<NT, KN>(acc, wbase, sclb, smem_addr(sbase + WB + SB), T);
       else if constexpr (DS != 0)
        stage_ds<DS == 2, NT, KN>(acc, acc2, wbase, sclb, xb, XP, ds_cr);
       else
        stage_compute<NT, KN>(acc, wbase, sclb, xb, XP);
       __syncwarp();
      }
      if constexpr (!WG && DS != 0) ds_flush<DS == 2, NT, KN>(acc, acc2, ds_cr);
      if constexpr (!WG && KN < NT) {
       zero_acc<KN>(acc);
       zero_acc<KN>(acc2);
      }
     }
    };
    if (ntl >= WG_MIN) {
     switch (ntl) {
      case 2:
       break;
      case 3:
       item_path(IntConst<3>{});
       break;
      case 4:
       item_path(IntConst<4>{});
       break;
      case 5:
       item_path(IntConst<5>{});
       break;
      case 6:
       item_path(IntConst<6>{});
       break;
      case 7:
       item_path(IntConst<7>{});
       break;
      default:
       item_path(IntConst<8>{});
       break;
     }
    } else {
     switch (ntl) {
      case 1:
       item_path(IntConst<1>{});
       break;
      case 2:
       item_path(IntConst<2>{});
       break;
     }
    }
    it += nst;
    if constexpr (!ACC_SCALE_IN_EPI) {
#pragma unroll
     for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int b = 0; b < NT; ++b)
#pragma unroll
       for (int c = 0; c < 4; ++c)
        acc[a][b][c] *= 64.f;
    }
    if (warm) {
     for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int b = 0; b < NT; ++b)
#pragma unroll
       for (int c = 0; c < 4; ++c) {
        acc[a][b][c] = 0.f;
        acc2[a][b][c] = 0.f;
       }
     __syncwarp();
     continue;
    }
   }
   {
    constexpr int SP = RB + 4;
    const bool itxs = SMALL_TILE_STG && ntl <= 2;
    const bool it2xs = TINY_TILE_STG && ntl == 1;
    float* stg =
      reinterpret_cast<float*>(stages + s * STAGE + (itxs ? SMALL_TILE_OFF : 0) + (it2xs ? TINY_TILE_OFF : 0));
    if (!(itxs || it2xs)) consumer_sync();
    if constexpr (SMALL_TILE_STG || TINY_TILE_STG) {
     constexpr int XG = SMALL_TILE_STG ? 2 : 1;
#pragma unroll
     for (int b = 0; b < XG; ++b)
      if (b < ntl)
#pragma unroll
       for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int c = 0; c < 4; ++c)
         stg[(kw * T + b * 8 + 2 * tig + (c & 1)) * SP + 16 * (2 * rw + a) + g + 8 * (c >> 1)] = acc[a][b][c];
     if (!(itxs || it2xs)) {
#pragma unroll
      for (int b = XG; b < NT; ++b)
       if (b < ntl)
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
         for (int c = 0; c < 4; ++c)
          stg[(kw * T + b * 8 + 2 * tig + (c & 1)) * SP + 16 * (2 * rw + a) + g + 8 * (c >> 1)] =
            acc[a][b][c];
     }
    } else
     for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int b = 0; b < NT; ++b)
       if (b < ntl)
#pragma unroll
        for (int c = 0; c < 4; ++c)
         stg[(kw * T + b * 8 + 2 * tig + (c & 1)) * SP + 16 * (2 * rw + a) + g + 8 * (c >> 1)] = acc[a][b][c];
    if constexpr (EPI_BUF_BYTES > 0) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (warp == 0 && lane == 0) aq_slot[q_epi % NS] = s;
    if (lane == 0) mbar_arrive(smem_addr(&aq_full[q_epi % NS]));
    ++q_epi;
   }
   for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int b = 0; b < NT; ++b)
#pragma unroll
     for (int c = 0; c < 4; ++c)
      acc[a][b][c] = 0.f;
  }
 asm volatile("griddepcontrol.launch_dependents;");
 {
  float* rbuf =
    reinterpret_cast<float*>(stages + (NS - 1) * STAGE + (T * (RB + 4) * 4 + 127) / 128 * 128);
  auto claim = [&](int* ctr_word) -> int {
   if (tid == 0) scal[8] = atomicAdd(ctr_word, 1);
   consumer_sync();
   const int v = scal[8];
   consumer_sync();
   return v;
  };
  float4 w4s[4];
#pragma unroll
  for (int k = 0; k < 4; ++k)
   w4s[k] = *reinterpret_cast<const float4*>(P.nw1 + (tid + 256 * k) * 4);
  int* cbl = CB;
  int* const cnt2l = cbl + 8192;
  int ci = claim(cbl + 4);
  for (int epar = 0; ci < M; epar ^= 1) {
   const int t = ci;
   int np, pl = 0, tlq = -1;
   float wq = 0.f;
   {
    const int e = lane < 8 ? (int)lid[t * 8 + lane] : -1;
    const u32 vm = __ballot_sync(0xffffffffu, e >= 0);
    np = __popc(vm);
    int pv = 0, tv = -1;
    float wv = 0.f;
    if (e >= 0) {
     const u32 word = bm[e * MW + (t >> 5)];
     const int pr = wpre[e * MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));
     pv = off[e] + pr;
     wv = P.topk_w[t * 8 + lane];
     tv = ftile[e] + pr / T;
    }
    const int src = lane < np ? (int)__fns(vm, 0, lane + 1) : 0;
    pl = __shfl_sync(0xffffffffu, pv, src);
    wq = __shfl_sync(0xffffffffu, wv, src);
    tlq = __shfl_sync(0xffffffffu, tv, src);
    if (lane >= np) tlq = -1;
   }
   if (warp == 0 && tlq >= 0) {
    const int want = NRB2 * (tlq >= tsplit ? 2 : 1);
    wait_geq_relaxed(&cnt2l[tlq], want);
   }
   consumer_sync();
   int enxt = M;
   if (tid == 0) enxt = atomicAdd(cbl + 4, 1);
   float accv[16];
   for (int k = 0; k < 16; ++k)
    accv[k] = 0.f;
   {
    constexpr int CG = 2;
    int rnd = 0;
    for (int q0 = 0; q0 < np; q0 += 2, ++rnd) {
     float v[CG][16];
     float ss[CG];
     int tidn = tid;
#pragma unroll
     for (int gq = 0; gq < 2; ++gq) {
      ss[gq] = 0.f;
      const int p = __shfl_sync(0xffffffffu, pl, (q0 + gq) & 31);
      const bool live = q0 + gq < np;
      const int kp = p >= psplit ? 2 : 1;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
       const int n = (tidn + 256 * k) * 4;
       float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
       if (live && kp == 1) y = ld_bf4(P.yh + (size_t)p * 4096 + n);
       if (live && kp > 1) {
        const float4 u = __ldcg(reinterpret_cast<const float4*>(P.ypart + (size_t)p * 4096 + n));
        y.x += u.x;
        y.y += u.y;
        y.z += u.z;
        y.w += u.w;
       }
       const float4 w = w4s[k];
       v[gq][4 * k + 0] = y.x * w.x;
       v[gq][4 * k + 1] = y.y * w.y;
       v[gq][4 * k + 2] = y.z * w.z;
       v[gq][4 * k + 3] = y.w * w.w;
       ss[gq] += v[gq][4 * k] * v[gq][4 * k] + v[gq][4 * k + 1] * v[gq][4 * k + 1] +
            v[gq][4 * k + 2] * v[gq][4 * k + 2] + v[gq][4 * k + 3] * v[gq][4 * k + 3];
      }
     }
#pragma unroll
     for (int s2 = 16; s2 > 0; s2 >>= 1)
#pragma unroll
      for (int gq = 0; gq < 2; ++gq)
       ss[gq] += __shfl_xor_sync(0xffffffffu, ss[gq], s2);
     if (lane == 0)
#pragma unroll
      for (int gq = 0; gq < 2; ++gq)
       rbuf[(rnd & 1) * 32 + gq * 8 + warp] = ss[gq];
     consumer_sync();
#pragma unroll
     for (int gq = 0; gq < 2; ++gq) {
      if (q0 + gq < np) {
       float tot = 0.f;
#pragma unroll
       for (int w = 0; w < 8; ++w)
        tot += rbuf[(rnd & 1) * 32 + gq * 8 + w];
       const float gw = __shfl_sync(0xffffffffu, wq, (q0 + gq) & 31);
       float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * gw;
#pragma unroll
       for (int k = 0; k < 16; ++k)
        accv[k] += r * v[gq][k];
      }
     }
    }
   }
#pragma unroll
   for (int k = 0; k < 4; ++k) {
    const int n = (tid + 256 * k) * 4;
    const u32 lo = (u32)f2bf(accv[4 * k]) | ((u32)f2bf(accv[4 * k + 1]) << 16);
    const u32 hi = (u32)f2bf(accv[4 * k + 2]) | ((u32)f2bf(accv[4 * k + 3]) << 16);
    *reinterpret_cast<uint2*>(P.out + (size_t)t * 4096 + n) = make_uint2(lo, hi);
   }
   if (tid == 0) scal[12 + epar] = enxt;
   consumer_sync();
   ci = scal[12 + epar];
  }
 }
}

#undef S6_CLAIM_NEXT
template <int NT, int NS, int MW>
__global__ void __launch_bounds__(384, 1) __cluster_dims__(1, 1, 1) moe_s6_cluster_kernel(Params p) {
 moe_body<NT, NS, MW>(p);
}
template <int NT, int NS, int MW>
__global__ void __launch_bounds__(384, 1) __cluster_dims__(1, 1, 1) moe_s6_copies_kernel(Params p, CopyParams c) {
 moe_body<NT, NS, MW, true>(p, &c);
}

}

template <int NT, int NS, int MW>
struct MuseSparkMoeS6 {
 static constexpr int smem_bytes() {
  constexpr int t = 8 * NT, maxp = MW * 256, maxt = 32 + maxp / t;
  constexpr int wb = 16 * 2048, sb = 16 * 192, xb = t * (256 * 2 + 16);
  constexpr int stage = (wb + sb + xb + 1023) / 1024 * 1024;
  constexpr int route = (32 * MW * 8 + maxt * 16 + (MW > 16 ? 0 : maxp * 3) + 127) / 128 * 128;
  constexpr int wpa = NT == 4 ? (MW == 1 ? 16384 : MW == 2 ? 15360 : MW <= 4 ? 13312 : 0) : (MW <= 8 ? 13312 : 0);
  return (1024 + route + 1023) / 1024 * 1024 + NS * stage + wpa;
 }
 static constexpr int kSmemBytes = smem_bytes();
 static_assert(kSmemBytes <= 232448, "exceeds the sm_90 shared memory per block");

 static void
 run(tvm::ffi::TensorView x,
   tvm::ffi::TensorView topk_ids,
   tvm::ffi::TensorView topk_weights,
   tvm::ffi::TensorView out,
   tvm::ffi::TensorView w13,
   tvm::ffi::TensorView w2,
   tvm::ffi::TensorView gs13,
   tvm::ffi::TensorView gs2,
   tvm::ffi::TensorView norm_weight,
   tvm::ffi::TensorView inter,
   tvm::ffi::TensorView xs,
   tvm::ffi::TensorView ypart,
   tvm::ffi::TensorView yh,
   tvm::ffi::TensorView ctr,
   tvm::ffi::TensorView wpa,
   tvm::ffi::TensorView rtg,
   tvm::ffi::TensorView table,
   tvm::ffi::TensorView bank,
   int64_t local_start,
   int64_t grid) {
  using namespace host;
  SymbolicSize T{"num_tokens"}, NI{"inter"}, NX{"xs"}, NP{"ypart"}, NY{"yh"}, NC{"ctr"},
    NW{"wpa"}, NR{"rtg"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({T, 4096}).with_dtype<bf16_t>().with_device(device_).verify(x).verify(out);
  TensorMatcher({T, 8}).with_dtype<int32_t>().with_device(device_).verify(topk_ids);
  TensorMatcher({T, 8}).with_dtype<fp32_t>().with_device(device_).verify(topk_weights);
  TensorMatcher({32, 16 * 32 * 35840}).with_dtype<uint8_t>().with_device(device_).verify(w13);
  TensorMatcher({32, 16 * 16 * 35840}).with_dtype<uint8_t>().with_device(device_).verify(w2);
  TensorMatcher({32}).with_dtype<fp32_t>().with_device(device_).verify(gs13).verify(gs2);
  TensorMatcher({4096}).with_dtype<fp32_t>().with_device(device_).verify(norm_weight);
  TensorMatcher({NI}).with_dtype<bf16_t>().with_device(device_).verify(inter);
  TensorMatcher({NX}).with_dtype<bf16_t>().with_device(device_).verify(xs);
  TensorMatcher({NP}).with_dtype<fp32_t>().with_device(device_).verify(ypart);
  TensorMatcher({NY}).with_dtype<bf16_t>().with_device(device_).verify(yh);
  TensorMatcher({NC}).with_dtype<int32_t>().with_device(device_).verify(ctr);
  TensorMatcher({NW}).with_dtype<int32_t>().with_device(device_).verify(wpa);
  TensorMatcher({NR}).with_dtype<uint8_t>().with_device(device_).verify(rtg);
  const int num_tokens = static_cast<int>(T.unwrap());
  RuntimeCheck(num_tokens >= 1 && num_tokens <= 32 * MW, "num_tokens ", num_tokens, " outside [1, ", 32 * MW, "]");
  RuntimeCheck(reinterpret_cast<uintptr_t>(topk_ids.data_ptr()) % 16 == 0, "topk_ids must be 16-byte aligned");

  using muse_spark_moe::u16;
  using muse_spark_moe::u32;
  const muse_spark_moe::Params params{
    .x = static_cast<const u16*>(x.data_ptr()),
    .ids = static_cast<const int*>(topk_ids.data_ptr()),
    .topk_w = static_cast<const float*>(topk_weights.data_ptr()),
    .M = num_tokens,
    .local_start = static_cast<int>(local_start),
    .gs13 = static_cast<const float*>(gs13.data_ptr()),
    .gs2 = static_cast<const float*>(gs2.data_ptr()),
    .nw1 = static_cast<const float*>(norm_weight.data_ptr()),
    .inter = static_cast<u16*>(inter.data_ptr()),
    .ypart = static_cast<float*>(ypart.data_ptr()),
    .out = static_cast<u16*>(out.data_ptr()),
    .ctr = static_cast<int*>(ctr.data_ptr()),
    .xs = static_cast<u16*>(xs.data_ptr()),
    .yh = static_cast<u16*>(yh.data_ptr()),
    .wc13 = static_cast<const unsigned char*>(w13.data_ptr()),
    .wc2 = static_cast<const unsigned char*>(w2.data_ptr()),
    .wpa = static_cast<const u32*>(wpa.data_ptr()),
    .rtg = static_cast<unsigned char*>(rtg.data_ptr()),
  };
  constexpr auto kernel = muse_spark_moe::moe_s6_cluster_kernel<NT, NS, MW>;
  const DLDevice device = device_.unwrap();
  if constexpr ((NT == 4 && NS == 4 && MW == 1) || MW >= 24) {
   if (table.numel() > 0) {
    TensorMatcher({8 + 256}).with_dtype<int32_t>().with_device(device_).verify(table);
    TensorMatcher({16 * 48 * 35840 + 8}).with_dtype<uint8_t>().with_device(device_).verify(bank);
    RuntimeCheck(reinterpret_cast<uintptr_t>(table.data_ptr()) % 16 == 0, "table must be 16-byte aligned");
    const auto* b = static_cast<const unsigned char*>(bank.data_ptr());
    const muse_spark_moe::CopyParams copies{
      .ctab = static_cast<const int*>(table.data_ptr()),
      .bk13 = b,
      .bk2 = b + 16 * 32 * 35840,
      .bkgs = reinterpret_cast<const float*>(b + 16 * 48 * 35840),
      .hits = static_cast<int*>(table.data_ptr()) + 8,
    };
    constexpr auto kernel_cp = muse_spark_moe::moe_s6_copies_kernel<NT, NS, MW>;
    runtime::set_max_dynamic_smem_per_device<kernel_cp>(device, kSmemBytes);
    LaunchKernel(static_cast<unsigned>(grid), 384, device, kSmemBytes)(kernel_cp, params, copies);
    return;
   }
  }
  RuntimeCheck(table.numel() == 0, "decode expert copies need the 32-token config");
  runtime::set_max_dynamic_smem_per_device<kernel>(device, kSmemBytes);
  LaunchKernel(static_cast<unsigned>(grid), 384, device, kSmemBytes)(kernel, params);
 }
};

}
