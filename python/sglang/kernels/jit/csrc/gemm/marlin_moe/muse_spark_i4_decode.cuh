// SPDX-License-Identifier: Apache-2.0
// SPDX-SnippetBegin: gauravjain14/muse-okc-submissions muse_moe_w4a16 11 ("i4"), Copyright gauravjain14, Apache-2.0.
// i4's persistent NVFP4 MoE kernel: the subset of its source that its one-k-warp configs (RW 8, KS2 1; NT 4 / 8)
// compile in the 6-bit (-DI4N_S6) and 8-bit scale builds. Changes: switches set for losslessness (no k-split red.add,
// k-ordered pieces, no ready-order combine; Marlin / silu_and_mul / finalize rounding points), one "wc" weight copy
// (muse_spark_i4n_repack.cuh) for every size, switches and constants resolved, code these configs never run removed.
// SPDX-SnippetEnd
#define MOE_GATHER_MIN0 (MW<8?9:5)
#define MOE_L2_CLD 3
#define MOE_SPLW8 0.6f
#define MOE_GCP_NT 8
#define MOE_WPS_SSUS 200
#define MOE_PREG 72
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;
#define DEVI __device__ __forceinline__
#define IT2K (NT == 4 && MW == 1)
#define IT2X IT2K
#define IT2XOFF (WB + SB + 8 * XP)
#define ITE ((ITK || IT2K) && MW <= 8 && MOE_WPA_BUFB > 0 && S6)
struct __align__(16) StageInfo { int item, phase, tile, rb, ks, st, last, n, p0, e, pad0, pad1; };
DEVI u32 smem_addr(const void* p) {
  u32 r;
  asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p));
  return r;
}
DEVI float u2f(u32 x) { float f; asm("mov.b32 %0, %1;" : "=f"(f) : "r"(x)); return f; }
DEVI void mbar_init(u32 bar, u32 count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
DEVI void mbar_arrive_tx(u32 bar, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(u32 bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEVI void mbar_arrive_n(u32 bar, u32 n) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(n) : "memory"); }
DEVI bool mbar_try(u32 bar, u32 parity) {
  u32 ok;
  asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
#define MOE_SUSPEND 1000000
DEVI bool mbar_try_s(u32 bar, u32 parity) {
  u32 ok;
  asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3; selp.u32 %0, 1, 0, p; }"
               : "=r"(ok) : "r"(bar), "r"(parity), "n"(MOE_SUSPEND) : "memory");
  return ok != 0;
}
DEVI void mbar_wait(u32 bar, u32 parity) { while (!mbar_try(bar, parity)) {} }
DEVI void mbar_sleep(u32 bar, u32 parity) {
  while (!mbar_try_s(bar, parity)) {}
}
template <int HINT> DEVI void mbar_sleep_h(u32 bar, u32 parity) {
  u32 ok = 0;
  while (!ok)
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3; selp.u32 %0, 1, 0, p; }"
                 : "=r"(ok) : "r"(bar), "r"(parity), "n"(HINT) : "memory");
}
DEVI void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar, u64 pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI u64 policy_evict_first() { u64 p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
DEVI u64 policy_evict_last() { u64 p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p; }
DEVI int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
DEVI int ld_relaxed(const int* p) {
  int v; asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
DEVI void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
#define MOE_WPN_NBID 4
DEVI void nb_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEVI void nb_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEVI bool elect_one() {
  u32 p;
  asm volatile("{ .reg .pred e; elect.sync _|e, 0xffffffff; selp.u32 %0, 1, 0, e; }" : "=r"(p));
  return p != 0;
}
DEVI void consumer_sync() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
DEVI void group_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEVI u32 bmul2(u32 a, u32 b) { u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEVI u16 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
#define MOE_WPA_BUFB (NT == 4 ? (MW == 1 ? 16384 : 15360) : (MW <= 8 ? 13312 : 0))
#define MOE_F32T ((MOE_WPA_BUFB - 16) / ((RB + 4) * 4))
#define MOE_WPA_EB 15
#define MOE_WPA_GSCR (64 * 1040)
#define MOE_TMGV (MW >= 4)
DEVI void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__constant__ u32 c_s16 = 16u;
template <int K, bool IM = false> DEVI u32 scale_of(u32 w) {
  u32 x;
  asm("prmt.b32 %0, %1, 0, %2;" : "=r"(x) : "r"(w), "n"(0x4040 | (K << 8) | K));
  return x * (IM ? c_s16 : 16u) + 0x77007700u;
}
#define M_BF 0x81C081C0u
DEVI u32 rotl(u32 x, u32 r) { u32 d; asm("shf.l.wrap.b32 %0, %1, %1, %2;" : "=r"(d) : "r"(x), "r"(r)); return d; }
__constant__ u32 c_shl[2] = {16u, 64u};
DEVI void dequant(u32 q, u32 sg, u32 sg8, u32& a0, u32& a1, u32& a2, u32& a3) {
  u32 o0 = q & M_BF;
  u32 o1 = (q * c_shl[0]) & M_BF;
  u32 o2 = rotl(q, 10) & M_BF;
  u32 o3 = ((q * c_shl[1]) & 0x80C080C0u) | (rotl(q, 14) & 0x01000100u);
  a0 = bmul2(o0, sg);
  a1 = bmul2(o1, sg8);
  a2 = bmul2(o2, sg);
  a3 = bmul2(o3, sg8);
}
template <int H> DEVI u32 bmul2s(u32 a, u32 b) {
  u32 d;
  if constexpr (H == 0) asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.bf16x2 %0, %1, t; }" : "=r"(d) : "r"(a), "r"(b));
  else asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.bf16x2 %0, %1, t; }" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
#define MOE_DQO(...) do { if constexpr (S6V) dequant_o4(__VA_ARGS__); else dequant(__VA_ARGS__); } while (0)
DEVI u64 wg_desc(u32 saddr) {
  return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int NT> DEVI void wgmma_n24(float (&acc)[NT][4], const u32* a, u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0; }"
               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgmma_n32(float (&acc)[NT][4], const u32* a, u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0; }"
               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgmma_n40(float (&acc)[NT][4], const u32* a, u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, p, 1, 1, 0; }"
               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgmma_n48(float (&acc)[NT][4], const u32* a, u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 0; }"
               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]),
                 "+f"(acc[5][2]), "+f"(acc[5][3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgmma_n56(float (&acc)[NT][4], const u32* a, u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%28,%29,%30,%31}, %32, p, 1, 1, 0; }"
               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]),
                 "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgmma_n64(float (&acc)[NT][4], const u32* a, u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0; }"
               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]),
                 "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__constant__ u32 c_s6o[7] = {16u, 256u, 64u, 8u, 128u, 2048u, 512u};
__constant__ u32 c_s6oc[2] = {0x78007800u, 0x40004000u};
DEVI void s6o_bf(u32 w0, u32 w1, u32 w2, u32 (&R)[8]) {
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
DEVI void dequant_o(u32 q, u32 R, u32& a0, u32& a1, u32& a2, u32& a3) {
  const u32 o0 = q & M_BF;
  const u32 o1 = (q * c_shl[0]) & M_BF;
  const u32 o2 = rotl(q, 10) & M_BF;
  const u32 o3 = ((q * c_shl[1]) & 0x80C080C0u) | (rotl(q, 14) & 0x01000100u);
  a0 = bmul2s<0>(o0, R); a1 = bmul2s<1>(o1, R); a2 = bmul2s<0>(o2, R); a3 = bmul2s<1>(o3, R);
}
DEVI void dequant_o4(u32 q, u32 R, u32, u32& a0, u32& a1, u32& a2, u32& a3) { dequant_o(q, R, a0, a1, a2, a3); }
template <int NT> DEVI void pin_acc(float (&acc)[2][NT][4]) {
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int b = 0; b < NT; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c) asm volatile("" : "+f"(acc[a][b][c]) :: "memory");
}
template <int NT, int NTL, bool S6V>
DEVI void stage_compute_wg(float (&acc)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb,
                           u32 xaddr, int T) {
  uint4 qw[2][4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    qw[0][kk] = *reinterpret_cast<const uint4*>(wbase + kk * 512);
    qw[1][kk] = *reinterpret_cast<const uint4*>(wbase + 2048 + kk * 512);
  }
  uint2 sv0, sv1;
  u32 s6w0 = 0, s6w1 = 0, s6w2 = 0;
  if constexpr (S6V) {
    s6w0 = *reinterpret_cast<const u32*>(sclb); s6w1 = *reinterpret_cast<const u32*>(sclb + 4); s6w2 = *reinterpret_cast<const u32*>(sclb + 8);
  } else {
    sv0 = *reinterpret_cast<const uint2*>(sclb);
    sv1 = *reinterpret_cast<const uint2*>(sclb + 256);
  }
  u32 R6[8];
  if constexpr (S6V) s6o_bf(s6w0, s6w1, s6w2, R6);
  u32 A[2][2][4][4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const uint4 q0 = qw[0][kk], q1 = qw[1][kk];
    constexpr bool SIM = NTL == 1;
    u32 sg0, sg80, sg1, sg81;
    if constexpr (S6V) {
      sg0 = sg80 = R6[kk]; sg1 = sg81 = R6[4 + kk];
    } else {
    const u32 sw0 = kk < 2 ? sv0.x : sv0.y, sw1 = kk < 2 ? sv1.x : sv1.y;
    sg0 = (kk & 1) ? scale_of<2, SIM>(sw0) : scale_of<0, SIM>(sw0);
    sg80 = (kk & 1) ? scale_of<3, SIM>(sw0) : scale_of<1, SIM>(sw0);
    sg1 = (kk & 1) ? scale_of<2, SIM>(sw1) : scale_of<0, SIM>(sw1);
    sg81 = (kk & 1) ? scale_of<3, SIM>(sw1) : scale_of<1, SIM>(sw1);
    }
    u32 (&Ab)[2][4][4] = A[kk & 1];
    MOE_DQO(q0.x, sg0, sg80, Ab[0][0][0], Ab[0][0][1], Ab[0][0][2], Ab[0][0][3]);
    MOE_DQO(q0.y, sg0, sg80, Ab[0][1][0], Ab[0][1][1], Ab[0][1][2], Ab[0][1][3]);
    MOE_DQO(q0.z, sg0, sg80, Ab[0][2][0], Ab[0][2][1], Ab[0][2][2], Ab[0][2][3]);
    MOE_DQO(q0.w, sg0, sg80, Ab[0][3][0], Ab[0][3][1], Ab[0][3][2], Ab[0][3][3]);
    MOE_DQO(q1.x, sg1, sg81, Ab[1][0][0], Ab[1][0][1], Ab[1][0][2], Ab[1][0][3]);
    MOE_DQO(q1.y, sg1, sg81, Ab[1][1][0], Ab[1][1][1], Ab[1][1][2], Ab[1][1][3]);
    MOE_DQO(q1.z, sg1, sg81, Ab[1][2][0], Ab[1][2][1], Ab[1][2][2], Ab[1][2][3]);
    MOE_DQO(q1.w, sg1, sg81, Ab[1][3][0], Ab[1][3][1], Ab[1][3][2], Ab[1][3][3]);
    wg_fence();
    const u64 d0 = wg_desc(xaddr + kk * T * 128);
#define MOE_WGDJ (d0 + 2 * jj)
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        if constexpr (NTL == 1) {}
        else if constexpr (NTL == 2) {}
        else if constexpr (NTL == 3) wgmma_n24<NT>(acc[r], Ab[r][jj], MOE_WGDJ);
        else if constexpr (NTL == 4) wgmma_n32<NT>(acc[r], Ab[r][jj], MOE_WGDJ);
        else if constexpr (NTL == 5) wgmma_n40<NT>(acc[r], Ab[r][jj], MOE_WGDJ);
        else if constexpr (NTL == 6) wgmma_n48<NT>(acc[r], Ab[r][jj], MOE_WGDJ);
        else if constexpr (NTL == 7) wgmma_n56<NT>(acc[r], Ab[r][jj], MOE_WGDJ);
        else wgmma_n64<NT>(acc[r], Ab[r][jj], MOE_WGDJ);
      }
    }
    wg_commit();
    wg_wait<1>();
  }
  wg_wait<0>();
  pin_acc<NT>(acc);
}
template <int NT, int NTL, bool S6V>
DEVI void stage_compute(float (&acc)[2][NT][4], float (&acc2)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb,
                        const unsigned char* xbase, int XP) {
  uint4 qw[2][4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    qw[0][kk] = *reinterpret_cast<const uint4*>(wbase + kk * 512);
    qw[1][kk] = *reinterpret_cast<const uint4*>(wbase + 2048 + kk * 512);
  }
  uint2 sv0, sv1;
  u32 s6w0 = 0, s6w1 = 0, s6w2 = 0;
  if constexpr (S6V) {
    s6w0 = *reinterpret_cast<const u32*>(sclb); s6w1 = *reinterpret_cast<const u32*>(sclb + 4); s6w2 = *reinterpret_cast<const u32*>(sclb + 8);
  } else {
    sv0 = *reinterpret_cast<const uint2*>(sclb);
    sv1 = *reinterpret_cast<const uint2*>(sclb + 256);
  }
  u32 R6[8];
  if constexpr (S6V) s6o_bf(s6w0, s6w1, s6w2, R6);
  uint4 bx[2][NTL][2];
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
    const unsigned char* xp = xbase + nt * 8 * XP;
    bx[0][nt][0] = *reinterpret_cast<const uint4*>(xp);
    bx[0][nt][1] = *reinterpret_cast<const uint4*>(xp + 16);
  }
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    if (kk < 3) {
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt) {
        const unsigned char* xp = xbase + nt * 8 * XP + (kk + 1) * 128;
        bx[(kk + 1) & 1][nt][0] = *reinterpret_cast<const uint4*>(xp);
        bx[(kk + 1) & 1][nt][1] = *reinterpret_cast<const uint4*>(xp + 16);
      }
    }
    const uint4 q0 = qw[0][kk], q1 = qw[1][kk];
    constexpr bool SIM = NTL == 1;
    u32 sg0, sg80, sg1, sg81;
    if constexpr (S6V) {
      sg0 = sg80 = R6[kk]; sg1 = sg81 = R6[4 + kk];
    } else {
    const u32 sw0 = kk < 2 ? sv0.x : sv0.y, sw1 = kk < 2 ? sv1.x : sv1.y;
    sg0 = (kk & 1) ? scale_of<2, SIM>(sw0) : scale_of<0, SIM>(sw0);
    sg80 = (kk & 1) ? scale_of<3, SIM>(sw0) : scale_of<1, SIM>(sw0);
    sg1 = (kk & 1) ? scale_of<2, SIM>(sw1) : scale_of<0, SIM>(sw1);
    sg81 = (kk & 1) ? scale_of<3, SIM>(sw1) : scale_of<1, SIM>(sw1);
    }
    u32 A[2][4][4];
#define MOE_DQB(...) do { if constexpr (S6V) dequant_o4(__VA_ARGS__); else dequant(__VA_ARGS__); } while (0)
    MOE_DQB(q0.x, sg0, sg80, A[0][0][0], A[0][0][1], A[0][0][2], A[0][0][3]);
    MOE_DQB(q0.y, sg0, sg80, A[0][1][0], A[0][1][1], A[0][1][2], A[0][1][3]);
    MOE_DQB(q0.z, sg0, sg80, A[0][2][0], A[0][2][1], A[0][2][2], A[0][2][3]);
    MOE_DQB(q0.w, sg0, sg80, A[0][3][0], A[0][3][1], A[0][3][2], A[0][3][3]);
    MOE_DQB(q1.x, sg1, sg81, A[1][0][0], A[1][0][1], A[1][0][2], A[1][0][3]);
    MOE_DQB(q1.y, sg1, sg81, A[1][1][0], A[1][1][1], A[1][1][2], A[1][1][3]);
    MOE_DQB(q1.z, sg1, sg81, A[1][2][0], A[1][2][1], A[1][2][2], A[1][2][3]);
    MOE_DQB(q1.w, sg1, sg81, A[1][3][0], A[1][3][1], A[1][3][2], A[1][3][3]);
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt) {
      const uint4 b0 = bx[kk & 1][nt][0], b1 = bx[kk & 1][nt][1];
      const u32 B[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
      for (int jj = 0; jj < 4; ++jj)
#pragma unroll
        for (int r = 0; r < 2; ++r)
          mma16816(acc[r][nt], A[r][jj][0], A[r][jj][1], A[r][jj][2], A[r][jj][3], B[2 * jj], B[2 * jj + 1]);
    }
  }
}
DEVI u32 ds_wd(const uint4& q, int j) { return j == 0 ? q.x : (j == 1 ? q.y : (j == 2 ? q.z : q.w)); }
DEVI void ds_dec(u32 q, u32 R, u32* a) { dequant_o(q, R, a[0], a[1], a[2], a[3]); }
template <int NTL> struct DsCarry { u32 A[2][4][4]; uint4 b[NTL][2]; };
template <int NTL> DEVI void ds_czero(DsCarry<NTL>& c) {
#pragma unroll
  for (int r = 0; r < 2; ++r)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) c.A[r][j][e] = 0u;
#pragma unroll
  for (int n = 0; n < NTL; ++n) { c.b[n][0] = make_uint4(0u, 0u, 0u, 0u); c.b[n][1] = make_uint4(0u, 0u, 0u, 0u); }
}
// The MMAs a stage defers (k step 3, j 2..3), issued at the start of the next one. SPL: odd j into acc2.
template <bool SPL, int NT, int NTL>
DEVI void ds_cmma(float (&acc)[2][NT][4], float (&acc2)[2][NT][4], const DsCarry<NTL>& c) {
  auto m1 = [&](int r, int jj, int nt) {
    const uint4 b0 = c.b[nt][0], b1 = c.b[nt][1];
    const u32 B[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
    if (SPL && (jj & 1)) mma16816(acc2[r][nt], c.A[r][jj][0], c.A[r][jj][1], c.A[r][jj][2], c.A[r][jj][3], B[2 * jj], B[2 * jj + 1]);
    else mma16816(acc[r][nt], c.A[r][jj][0], c.A[r][jj][1], c.A[r][jj][2], c.A[r][jj][3], B[2 * jj], B[2 * jj + 1]);
  };
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
    for (int jj = 2; jj < 4; ++jj)
#pragma unroll
      for (int r = 0; r < 2; ++r) m1(r, jj, nt);
}
// One 6-bit-scale stage of 1-2 n-tiles on mma.sync, its last MMAs deferred to the next stage (DsCarry).
template <bool SPL, int NT, int NTL>
DEVI void stage_ds(float (&acc)[2][NT][4], float (&acc2)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb,
                   const unsigned char* xbase, int XP, DsCarry<NTL>& cr) {
  uint4 qw[2][4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    qw[0][kk] = *reinterpret_cast<const uint4*>(wbase + kk * 512);
    qw[1][kk] = *reinterpret_cast<const uint4*>(wbase + 2048 + kk * 512);
  }
  u32 R6[8];
  s6o_bf(*reinterpret_cast<const u32*>(sclb), *reinterpret_cast<const u32*>(sclb + 4), *reinterpret_cast<const u32*>(sclb + 8), R6);
  uint4 bx[4][NTL][2];
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
    bx[0][nt][0] = *reinterpret_cast<const uint4*>(xbase + nt * 8 * XP);
    bx[0][nt][1] = *reinterpret_cast<const uint4*>(xbase + nt * 8 * XP + 16);
  }
  ds_cmma<SPL, NT, NTL>(acc, acc2, cr);
  u32 A[4][2][4][4];
  auto rsel = [&](int kk, int rg) -> u32 { return R6[rg * 4 + kk]; };
  auto mma1 = [&](int kk, int rg, int jj, int nt) {
    if (kk == 3 && jj >= 2) return;
    const uint4 b0 = bx[kk][nt][0], b1 = bx[kk][nt][1];
    const u32 B[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
    if (SPL && (jj & 1)) mma16816(acc2[rg][nt], A[kk][rg][jj][0], A[kk][rg][jj][1], A[kk][rg][jj][2], A[kk][rg][jj][3], B[2 * jj], B[2 * jj + 1]);
    else mma16816(acc[rg][nt], A[kk][rg][jj][0], A[kk][rg][jj][1], A[kk][rg][jj][2], A[kk][rg][jj][3], B[2 * jj], B[2 * jj + 1]);
  };
  auto mmas = [&](int kk) {
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
      for (int jj = 0; jj < 4; ++jj)
#pragma unroll
        for (int r = 0; r < 2; ++r) mma1(kk, r, jj, nt);
  };
  auto dec = [&](int kk, int rg, int jj) { ds_dec(ds_wd(qw[rg][kk], jj), rsel(kk, rg), A[kk][rg][jj]); };
  auto decall = [&](int kk) {
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) dec(kk, r, jj);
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
      for (int e = 0; e < 4; ++e) cr.A[r][j][e] = A[3][r][j][e];
#pragma unroll
  for (int n = 0; n < NTL; ++n) { cr.b[n][0] = bx[3][n][0]; cr.b[n][1] = bx[3][n][1]; }
}
template <bool SPL, int NT, int NTL>
DEVI void ds_flush(float (&acc)[2][NT][4], float (&acc2)[2][NT][4], const DsCarry<NTL>& cr) {
  ds_cmma<SPL, NT, NTL>(acc, acc2, cr);
  if constexpr (SPL) {
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int b = 0; b < NTL; ++b)
#pragma unroll
        for (int c = 0; c < 4; ++c) { acc[a][b][c] += acc2[a][b][c]; acc2[a][b][c] = 0.f; }
  }
}
DEVI void decode_item2(int item, int ntiles, int tsplit, int NRB1, int NRB2, int KS2, int KSX,
                       int& phase, int& tile, int& rb, int& ks, int& kss) {
  const int n1 = ntiles * NRB1;
  if (item < n1) { phase = 1; tile = item / NRB1; rb = item - tile * NRB1; ks = 0; kss = 1; return; }
  phase = 2;
  int j = item - n1;
  const int na = tsplit * NRB2 * KS2;
  if (j < na) { kss = KS2; tile = j / (NRB2 * KS2); j -= tile * NRB2 * KS2; rb = j / KS2; ks = j - rb * KS2; }
  else { kss = KSX; j -= na; const int t2 = j / (NRB2 * KSX); j -= t2 * NRB2 * KSX; tile = tsplit + t2; rb = j / KSX; ks = j - rb * KSX; }
}
struct Params {
  const u16* x; const int* ids; const float* topk_w; int M; int local_start;
  const u32* w13; const unsigned char* s13; const float* gs13;
  const u32* w2; const unsigned char* s2; const float* gs2; const float* nw1;
  u16* inter; float* ypart; u16* out; int* ctr; int pmax;
  u16* xs;
  float* ssq;
  const unsigned char* tmap;
  u16* yh;
  const unsigned char* wc13; const unsigned char* wc2;
  const unsigned char* wc13h; const unsigned char* wc2h;
  const u32* w13h; const u32* w2h;
  const unsigned char* wb13; const unsigned char* wb2;
};
DEVI void st_bf4(u16* p, float4 v) {
  const u32 lo = (u32)f2bf(v.x) | ((u32)f2bf(v.y) << 16), hi = (u32)f2bf(v.z) | ((u32)f2bf(v.w) << 16);
  *reinterpret_cast<uint2*>(p) = make_uint2(lo, hi);
}
DEVI float4 ld_bf4(const u16* p) {
  const uint2 u = __ldcg(reinterpret_cast<const uint2*>(p));
  return make_float4(u2f(u.x << 16), u2f(u.x & 0xFFFF0000u), u2f(u.y << 16), u2f(u.y & 0xFFFF0000u));
}
DEVI float i4n_bf(float x) { return u2f((u32)f2bf(x) << 16); }
DEVI float i4n_y(float a, float gpw, float gsb) { return i4n_bf(i4n_bf(a * gpw) * gsb); }
DEVI u32 i4n_sw2(float g0, float g1, float u0, float u1, float gpw, float gsb) {
  g0 = i4n_y(g0, gpw, gsb); g1 = i4n_y(g1, gpw, gsb); u0 = i4n_y(u0, gpw, gsb); u1 = i4n_y(u1, gpw, gsb);
  return (u32)f2bf(__fdividef(g0, 1.f + __expf(-g0)) * u0) | ((u32)f2bf(__fdividef(g1, 1.f + __expf(-g1)) * u1) << 16);
}
#define I4N_V4(v, fk) do { if (fk) { v.x = i4n_y(v.x, gpw, gsb); v.y = i4n_y(v.y, gpw, gsb); v.z = i4n_y(v.z, gpw, gsb); \
    v.w = i4n_y(v.w, gpw, gsb); } else { v.x *= gpw; v.y *= gpw; v.z *= gpw; v.w *= gpw; } } while (0)
#define I4N_R4(y, g) do { y.x = i4n_bf(i4n_bf(y.x) * (g)); y.y = i4n_bf(i4n_bf(y.y) * (g)); y.z = i4n_bf(i4n_bf(y.z) * (g)); \
    y.w = i4n_bf(i4n_bf(y.w) * (g)); } while (0)
#define MOE_CREG 216
#define MOE_STR2(x) #x
#define MOE_STR(x) MOE_STR2(x)
#define MOE_WGMIN 3
__device__ __noinline__ void wp32_fst(const u32* bm, const u32* w13, const unsigned char* s13, const u16* x, int M,
                                      unsigned char* info, u32 st0, u32 b0, int item, int nrb1, int ns, int stage,
                                      int wb, int sb, int srg, int rgs, int xp, int cmax, int dry
                                      ) {
  const int lane = threadIdx.x & 31;
  const bool live = dry == 0;
  const u32 bml = bm[lane];
  const int c = __popc(bml);
  const int tile0 = item / nrb1, rb0 = item - tile0 * nrb1;
  int key = c > 0 ? (c << 5) | (31 - lane) : -1;
  int p0 = 0, mx = -1;
#pragma unroll 1
  for (int k = 0; k <= tile0; ++k) {
    mx = __reduce_max_sync(0xffffffffu, key);
    if (mx < 0) break;
    if (k < tile0) { p0 += mx >> 5; if (lane == 31 - (mx & 31)) key = -1; }
  }
  if (live && (mx < 0 || (mx >> 5) > cmax)) return;
  const int e0 = 31 - (mx & 31);
  const u32 bme = __shfl_sync(0xffffffffu, bml, e0);
  const int n = __popc(bme);
  const int r = (live && lane < M && ((bme >> lane) & 1u)) ? __popc(bme & ((1u << lane) - 1u)) : -1;
  const u32 xbytes = n * 512;
  const u64 polw = policy_evict_first(), polx = policy_evict_last();
  const unsigned char* wsrc = reinterpret_cast<const unsigned char*>(w13) + ((size_t)e0 * 16 * 32 + rb0) * (wb + sb);
  const unsigned char* ssrc = wsrc + wb;
  (void)s13;
#pragma unroll 1
  for (int st = 0; st < ns; ++st) {
    const u32 full = b0 + st * 8;
    if (lane == 0 && live) {
      int4* fi = reinterpret_cast<int4*>(info + st * 48);
      fi[0] = make_int4(item, 1, tile0, rb0);
      fi[1] = make_int4(0, st, 0, n);
      fi[2] = make_int4(p0, e0, 0, 0);
      mbar_arrive_tx(full, wb + sb + xbytes);
      bulk_g2s(st0 + st * stage, wsrc + (size_t)st * 32 * (wb + sb), rgs * 2048, full, polw);
      bulk_g2s(st0 + st * stage + wb, ssrc + (size_t)st * 32 * (wb + sb), rgs * srg, full, polw);
    }
    __syncwarp();
    if (r >= 0) bulk_g2s(st0 + st * stage + wb + sb + r * xp, x + (size_t)lane * 4096 + st * 256, 512, full, polx);
  }
  __syncwarp();
}
template <int RW, int NT, int KS2, int NS, int MW>
__device__ __forceinline__ void moe_body(const Params& P) {
  static_assert(RW == 8 && KS2 == 1 && (NT == 4 || NT == 8) && NS <= 4, "one k-warp configs only");
  constexpr bool WARM = NT >= MOE_GATHER_MIN0;
  constexpr bool ITK = NT == 8;
  constexpr int RB = 32 * RW;
  constexpr int RGS = RB / 16;
  constexpr int KST = 256;
  constexpr int T = 8 * NT;
  constexpr int XP = KST * 2 + 16;
  constexpr int WB = RGS * 2048;
  constexpr int WGMIN = MOE_WGMIN;
#ifdef I4N_S6
  constexpr bool S6 = true;
#else
  constexpr bool S6 = false;
#endif
  constexpr int SRG = S6 ? 192 : 256;
  constexpr int SB = RGS * SRG;
  constexpr int XB = T * XP;
  constexpr int STAGE = (WB + SB + XB + 1023) / 1024 * 1024;
  constexpr bool ITX = ITK && MW <= 8;
  constexpr int ITXOFF = WB + SB + 16 * XP;
  constexpr int NRB1 = 8192 / RB, NRB2 = 4096 / RB;
  constexpr int ST1 = 16;
  constexpr int MAXP = MW * 32 * 8;
  constexpr int MAXT = 32 + MAXP / T;
#define MOE_WP32_DEPN (512 / RB)
  constexpr int KSX = 4;
#define NBC (NS <= 4 && !(NT == 4 && MW == 1))
#define MOE_L2_CLMIN 8
#define MOE_L2_CLDV (MW >= 4)
  constexpr int NSIG = 4;
  extern __shared__ __align__(128) unsigned char smem[];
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
  u16* pair_tok = reinterpret_cast<u16*>(tiles + MAXT);
  signed char* lid = reinterpret_cast<signed char*>(pair_tok + MAXP);
  constexpr int ROUTE_BYTES = (32 * MW * 8 + MAXT * 16 + MAXP * 3 + 127) / 128 * 128;
  unsigned char* stages = smem + (1024 + ROUTE_BYTES + 1023) / 1024 * 1024;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int M = P.M;
#define HKMV (NT == 8 && MW == 8)
  constexpr int PAR_OFF = 65536, PAR_WORD = PAR_OFF + 16384;
  int par_r = 0;
  if (tid == 0) par_r = __ldcg(P.ctr + PAR_WORD);
  int* CB = P.ctr;
  int4 hv0 = make_int4(0, 0, 0, 0), hv1 = hv0;
  {
    const int t = warp * 32 + lane;
    if (t < M) { hv0 = reinterpret_cast<const int4*>(P.ids)[t * 2]; hv1 = reinterpret_cast<const int4*>(P.ids)[t * 2 + 1]; }
  }
  constexpr bool FT_GSDV = NT == 4 && MW == 1;
  const float hgs = tid < 64 ? (tid < 32 ? P.gs13[tid] : P.gs2[tid - 32]) * (FT_GSDV ? 1.f : 256.f) : 0.f;
  for (int i = tid; i < 32 * MW; i += blockDim.x) bm[i] = 0u;
  if (tid == 352) {
    for (int s = 0; s < NS; ++s) {
      mbar_init(smem_addr(&bars[s]), 1);
      mbar_init(smem_addr(&bars[NS + s]), 8);
    }
    for (int s = 0; s < NSIG; ++s) {
      mbar_init(smem_addr(&epi[s]), 8);
      mbar_init(smem_addr(&sfree[s]), 1);
    }
    for (int s = 0; s < NS; ++s) mbar_init(smem_addr(&aq_full[s]), 8);
    if constexpr (MOE_WPA_BUFB > 0) mbar_init(smem_addr(stages + NS * STAGE + MOE_WPA_BUFB - 16), 1);
    mbar_init(smem_addr(rdy), 1);
    mbar_init(smem_addr(rtd), 1);
    mbar_init(smem_addr(eis), 1);
    mbar_init(smem_addr(plr), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();
  {
  for (int t0 = warp * 32; t0 < MW * 32; t0 += 12 * 32) {
    const int t = t0 + lane;
    u32 em = 0;
    if (t < M) {
      int4 v0 = hv0, v1 = hv1;
      if (t0 != warp * 32) { v0 = reinterpret_cast<const int4*>(P.ids)[t * 2]; v1 = reinterpret_cast<const int4*>(P.ids)[t * 2 + 1]; }
      const int ev[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int e = ev[j] - P.local_start;
        const bool loc = (unsigned)e < 32u;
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
  if (tid < 64) gsm[tid] = FT_GSDV ? hgs * 256.f : hgs;
  if (tid == 0) scal[14] = par_r;
  __syncthreads();
  {
    const int par = scal[14];
    CB = P.ctr + par * PAR_OFF;
    int* OB = P.ctr + (1 - par) * PAR_OFF;
    for (int i = blockIdx.x * (int)blockDim.x + tid; i < 8192 + 256; i += (int)gridDim.x * (int)blockDim.x) OB[i] = 0;
    if (warp == 9 && lane == 0) {
      if (atomicAdd(CB + 6, 1) == (int)gridDim.x - 1) atomicExch(P.ctr + PAR_WORD, 1 - par);
    }
  }
#define MOE_FSTV (NT == 4 && MW == 1)
  if constexpr (MOE_FSTV) {
    if (warp == 8) {
      asm volatile("bar.arrive 2, 384;" ::: "memory");
      wp32_fst(bm, reinterpret_cast<const u32*>(P.wc13), P.s13, P.x, M, reinterpret_cast<unsigned char*>(info), smem_addr(stages), smem_addr(bars),
               (int)blockIdx.x, NRB1, NS, STAGE, WB, SB, SRG, RGS, XP, 8 * (WGMIN - 1),
               0
               );
    }
  }
  if (warp == 0) {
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
      for (int b = 9; b >= 0; --b) {
        const bool one = (c >> b) & 1;
        const u32 B = __ballot_sync(0xffffffffu, one);
        if (one) eqm &= B; else { gtm |= eqm & B; eqm &= ~B; }
      }
      rank = __popc(gtm) + __popc(eqm & ((1u << lane) - 1u));
    }
#define MOE_WPMIX_K 5
    if constexpr (NT == 8 && MW <= 8) {
      const int nz = __popc(__ballot_sync(0xffffffffu, c > 0));
      const int m = nz - min((int)(MOE_WPMIX_K), nz);
      if (rank < m) rank = rank < (m + 1) / 2 ? 2 * rank : 2 * (m - 1 - rank) + 1;
    }
    int2* rk = reinterpret_cast<int2*>(tiles);
    rk[rank] = make_int2(c, nt);
    __syncwarp();
    const int2 mine = rk[lane];
    int sc = mine.x, st = mine.y;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, sc, d), b = __shfl_up_sync(0xffffffffu, st, d);
      if (lane >= d) { sc += a; st += b; }
    }
    __syncwarp();
    rk[lane] = make_int2(sc - mine.x, st - mine.y);
    __syncwarp();
    const int2 ex = rk[rank];
    const int o = ex.x, to = ex.y;
    __syncwarp();
    ftile[lane] = to;
    off[lane] = o;
    for (int k = 0; k < nt; ++k) tiles[to + k] = make_int4(lane, o + k * T, min(T, c - k * T), 0);
    int tot_t = nt, tot_p = c;
    for (int s = 16; s > 0; s >>= 1) {
      tot_t += __shfl_xor_sync(0xffffffffu, tot_t, s);
      tot_p += __shfl_xor_sync(0xffffffffu, tot_p, s);
    }
    __syncwarp();
    if (lane == 0) {
      const int nspl = min(tot_t, (int)ceilf((NT >= 8 ? MOE_SPLW8 : 1.0f) * gridDim.x / (NRB2 * KS2)));
      const int tsplit = tot_t - nspl;
      scal[0] = tot_t;
      scal[1] = NRB1 * tot_t;
      scal[2] = NRB1 * tot_t + NRB2 * KS2 * tsplit + NRB2 * KSX * nspl;
      scal[3] = tot_p;
      scal[4] = tsplit;
      scal[5] = nspl > 0 ? tiles[tsplit].y : tot_p;
    }
  }
  if constexpr (MOE_FSTV) { if (warp != 8) asm volatile("bar.sync 2, 384;" ::: "memory"); } else
  __syncthreads();
  if (tid == 0) mbar_arrive(smem_addr(rtd));
  }
#define MOE_XDIRV (NT == 4)
#define MOE_RT_WRELV (NT == 4 && MW > 1)
  constexpr bool GCP = NT >= MOE_GCP_NT;
  if (warp < 8) {
#pragma unroll 1
    for (int i0 = tid; i0 < M * 8; i0 += 1024) {
      int ev[4], pv[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) ev[u] = i0 + 256 * u < M * 8 ? (int)lid[i0 + 256 * u] : -1;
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
    if constexpr (GCP) {
      if (tid == 0) mbar_arrive(smem_addr(plr));
    } else {
      if (MOE_XDIRV && tid == 0) mbar_arrive(smem_addr(plr));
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
          tl[r] = 0; ri[r] = 0; wg[r] = false;
          if (p < pe) {
            while (tile + 1 < scal[0] && tiles[tile + 1].y <= p) ++tile;
            tl[r] = tile; ri[r] = p - tiles[tile].y;
            wg[r] = (tiles[tile].z + 7) / 8 >= WGMIN;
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
                unsigned char* dst = reinterpret_cast<unsigned char*>(P.xs) + ((size_t)tl[r] * 16 * T + ri[r]) * XP;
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
  if constexpr (MOE_FSTV) { if (warp == 8) { if (lane == 0) mbar_sleep(smem_addr(rtd), 0); __syncwarp(); } }
  ntiles = scal[0]; total = scal[2]; tsplit = scal[4]; psplit = scal[5];
  int* head = CB;
  int* cnt1 = CB + 8;
  int* cnt2 = CB + 8192;
  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 " MOE_STR(MOE_PREG) ";" ::: "memory");
    if constexpr (GCP) {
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
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
          }
          asm volatile("cp.async.commit_group;" ::: "memory");
          asm volatile("cp.async.wait_group 0;" ::: "memory");
          group_sync(3, 96);
          for (int r = 0; r < nr; ++r) {
            const int p = q0 + r;
            while (tile + 1 < ntl_all && tiles[tile + 1].y <= p) ++tile;
            const int ri = p - tiles[tile].y;
            const bool wg = (tiles[tile].z + 7) / 8 >= WGMIN;
            const unsigned char* srow = stages + (1 + r / RPS) * STAGE + WB + SB + (r % RPS) * 8192;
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
                *reinterpret_cast<uint4*>(dtile + ((size_t)c64 * T + ri) * 64 + pc * 8) = make_uint4(v[0], v[1], v[2], v[3]);
              } else {
                unsigned char* dst = reinterpret_cast<unsigned char*>(P.xs) + ((size_t)tile * 16 * T + ri) * XP;
                const int st = ch / (KST / 8), w = ch - st * (KST / 8);
                uint4 vv = *reinterpret_cast<const uint4*>(srow + ch * 16);
                *reinterpret_cast<uint4*>(dst + (size_t)st * T * XP + w * 16) = vv;
              }
            }
          }
          group_sync(3, 96);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        if (gt == 0) {
          red_release_add(CB + 3, 1);
        }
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
                const float gsc = gsm[f.e]; const float gpw = 256.f, gsb = gsc * (1.f / gpw);
                auto swiglu2 = [&](int tok, int row) -> u32 {
                  const float* rr = stg + tok * SP + row;
                  const float2 gv = *reinterpret_cast<const float2*>(rr), uv = *reinterpret_cast<const float2*>(rr + 8);
                  return i4n_sw2(gv.x, gv.y, uv.x, uv.y, gpw, gsb);
                };
                if (ntl >= WGMIN) {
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
                    *reinterpret_cast<uint4*>(dt + ((size_t)c64g * T + tok) * 64 + pc * 8) = make_uint4(h[0], h[1], h[2], h[3]);
                  }
                } else {
                  for (int o = t0; o < nn * (RB / 16); o += nthr) {
                    const int tok = o / (RB / 16), j8 = o - tok * (RB / 16);
                    u32 h[4];
#pragma unroll
                    for (int q = 0; q < 4; ++q) h[q] = swiglu2(tok, 16 * j8 + 2 * q);
                    const int ig = (RB / 2) * f.rb + 8 * j8;
                    *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(P.inter) +
                        (((size_t)f.tile * 16 + ig / KST) * T + tok) * XP + (ig % KST) * 2) = make_uint4(h[0], h[1], h[2], h[3]);
                  }
                }
              } else {
                const float gsc = gsm[32 + f.e]; const float gpw = 256.f, gsb = gsc * (1.f / gpw);
                float* yb = P.ypart + (size_t)f.ks * P.pmax * 4096 + (size_t)f.p0 * 4096 + f.rb * RB;
                const bool full_k = (f.tile >= tsplit ? KSX : KS2) == 1;
                if (full_k) {
                  for (int o = t0; o < nn * (RB / 4); o += nthr) {
                    const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
                    float4 v = *reinterpret_cast<const float4*>(stg + tok * SP + 4 * r4);
                    I4N_V4(v, full_k);
                    st_bf4(P.yh + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4, v);
                  }
                } else
                for (int o = t0; o < nn * (RB / 4); o += nthr) {
                  const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
                  float4 v = *reinterpret_cast<const float4*>(stg + tok * SP + 4 * r4);
                  I4N_V4(v, full_k);
                  if (full_k) st_bf4(P.yh + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4, v);
                  else *reinterpret_cast<float4*>(yb + (size_t)tok * 4096 + 4 * r4) = v;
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
            if constexpr (MOE_WPA_BUFB > 0) {
              unsigned char* const wbuf = stages + NS * STAGE;
              constexpr int SP = RB + 4;
              const float* const stg = reinterpret_cast<const float*>(stages + sl * STAGE + (ITX && f.n <= 16 ? ITXOFF : 0) + (IT2X && f.n <= 8 ? IT2XOFF : 0));
              auto wpa_g1 = [&](const StageInfo& f, const float* src, int tlo, int thi) {
                const int nn = f.n, ntl = (nn + 7) >> 3;
                if constexpr (HKMV) {
                  const float gsc = gsm[f.e] * (ITE ? 64.f : 1.f); const float gpw = 256.f * (ITE ? 64.f : 1.f), gsb = gsc * (1.f / gpw);
                  auto sw2 = [&](const float* rr) -> u32 {
                    const float2 gv = *reinterpret_cast<const float2*>(rr), uv = *reinterpret_cast<const float2*>(rr + 8);
                    return i4n_sw2(gv.x, gv.y, uv.x, uv.y, gpw, gsb);
                  };
                  if (ntl >= WGMIN) {
                    u16* dt = P.inter + (size_t)f.tile * 16 * T * XP / 2;
                    const int th = min(thi, nn);
                    const int pc = et & 7, tk0 = tlo + (et >> 3);
                    const int lc = pc ^ (tk0 & 7);
                    const int rb0 = 16 * (lc >> 2) + ((2 * lc) & 7);
#pragma unroll 1
                    for (int c64l = 0; c64l < 2; ++c64l) {
                      const float* s = src + tk0 * SP + 128 * c64l + rb0;
                      uint4* d = reinterpret_cast<uint4*>(dt + ((size_t)((RB / 128) * f.rb + c64l) * T + tk0) * 64 + pc * 8);
                      for (int tok = tk0; tok < th; tok += 8, s += 8 * SP, d += 64) {
                        u32 h[4];
#pragma unroll
                        for (int e2 = 0; e2 < 4; ++e2) h[e2] = sw2(s + 32 * e2);
                        *d = make_uint4(h[0], h[1], h[2], h[3]);
                      }
                    }
                  } else {
                    const int te = min(thi, nn);
                    const int j8 = et & 15, tk0 = tlo + (et >> 4);
                    const int ig = (RB / 2) * f.rb + 8 * j8;
                    const float* s = src + tk0 * SP + 16 * j8;
                    unsigned char* d = reinterpret_cast<unsigned char*>(P.inter) + (((size_t)f.tile * 16 + ig / KST) * T + tk0) * XP + (ig % KST) * 2;
                    for (int tok = tk0; tok < te; tok += 4, s += 4 * SP, d += 4 * XP) {
                      u32 h[4];
#pragma unroll
                      for (int q = 0; q < 4; ++q) h[q] = sw2(s + 2 * q);
                      *reinterpret_cast<uint4*>(d) = make_uint4(h[0], h[1], h[2], h[3]);
                    }
                  }
                  return;
                }
                const float gsc = gsm[f.e] * (ITE ? 64.f : 1.f); const float gpw = 256.f * (ITE ? 64.f : 1.f), gsb = gsc * (1.f / gpw);
                auto ld2 = [&](int tok, int row) -> u32 {
                  const float* rr = src + tok * SP + row;
                  const float2 gv = *reinterpret_cast<const float2*>(rr), uv = *reinterpret_cast<const float2*>(rr + 8);
                  return i4n_sw2(gv.x, gv.y, uv.x, uv.y, gpw, gsb);
                };
                if (ntl >= WGMIN) {
                  u16* dt = P.inter + (size_t)f.tile * 16 * T * XP / 2;
                  const int len = min(thi, nn) - tlo;
                  const int pc = et & 7;
                  for (int o = et; o < len * (RB / 16); o += 64) {
                    const int rest = o >> 3, c64l = rest >= len ? 1 : 0, tok = tlo + rest - (c64l ? len : 0);
                    const int lc = pc ^ (tok & 7);
                    u32 h[4];
#pragma unroll
                    for (int e2 = 0; e2 < 4; ++e2) {
                      const int il = 64 * c64l + 16 * e2 + 4 * (lc >> 1) + 2 * (lc & 1);
                      h[e2] = ld2(tok, 16 * (il >> 3) + (il & 7));
                    }
                    const int c64g = (RB / 128) * f.rb + c64l;
                    *reinterpret_cast<uint4*>(dt + ((size_t)c64g * T + tok) * 64 + pc * 8) = make_uint4(h[0], h[1], h[2], h[3]);
                  }
                } else {
                  const int te = min(thi, nn);
                  for (int o = et + tlo * (RB / 16); o < te * (RB / 16); o += 64) {
                    const int tok = o / (RB / 16), j8 = o - tok * (RB / 16);
                    u32 h[4];
#pragma unroll
                    for (int q = 0; q < 4; ++q) h[q] = ld2(tok, 16 * j8 + 2 * q);
                    const int ig = (RB / 2) * f.rb + 8 * j8;
                    *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(P.inter) +
                        (((size_t)f.tile * 16 + ig / KST) * T + tok) * XP + (ig % KST) * 2) = make_uint4(h[0], h[1], h[2], h[3]);
                  }
                }
              };
              auto wpa_g2 = [&](const StageInfo& f, const float* src, int tlo, int thi) {
                const float gsc = gsm[32 + f.e] * (ITE ? 64.f : 1.f); const float gpw = 256.f * (ITE ? 64.f : 1.f), gsb = gsc * (1.f / gpw);
                const bool full_k = (f.tile >= tsplit ? KSX : KS2) == 1;
                float* yb = P.ypart + (size_t)f.ks * P.pmax * 4096 + (size_t)f.p0 * 4096 + f.rb * RB;
                const int te = min(thi, f.n);
                if constexpr (HKMV) {
                  const float* s = src + tlo * SP + 4 * et;
                  if (full_k) {
                    u16* d = P.yh + (size_t)(f.p0 + tlo) * 4096 + f.rb * RB + 4 * et;
                    for (int tok = tlo; tok < te; ++tok, s += SP, d += 4096) {
                      float4 v = *reinterpret_cast<const float4*>(s);
                      I4N_V4(v, full_k);
                      const u32 lo = (u32)f2bf(v.x) | ((u32)f2bf(v.y) << 16), hi = (u32)f2bf(v.z) | ((u32)f2bf(v.w) << 16);
                      asm volatile("st.global.v2.b32 [%0], {%1, %2};" :: "l"(d), "r"(lo), "r"(hi) : "memory");
                    }
                  } else {
                    float* yr = yb + (size_t)tlo * 4096 + 4 * et;
                    for (int tok = tlo; tok < te; ++tok, s += SP, yr += 4096) {
                      float4 v = *reinterpret_cast<const float4*>(s);
                      I4N_V4(v, full_k);
                      *reinterpret_cast<float4*>(yr) = v;
                    }
                  }
                  return;
                }
                if (full_k) {
                  for (int o = et + tlo * (RB / 4); o < te * (RB / 4); o += 64) {
                    const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
                    float4 v = *reinterpret_cast<const float4*>(src + tok * SP + 4 * r4);
                    I4N_V4(v, full_k);
                    st_bf4(P.yh + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4, v);
                  }
                } else
                for (int o = et + tlo * (RB / 4); o < te * (RB / 4); o += 64) {
                  const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
                  float4 v = *reinterpret_cast<const float4*>(src + tok * SP + 4 * r4);
                  I4N_V4(v, full_k);
                  *reinterpret_cast<float4*>(yb + (size_t)tok * 4096 + 4 * r4) = v;
                }
              };
              int nn = f.n;
              const int nb = min(nn, (int)(MOE_F32T));
              const u32 bytes = (u32)(nb * (SP * 4));
              const u32 cb = smem_addr(wbuf + MOE_WPA_BUFB - 16);
              group_sync(MOE_WPA_EB, 64);
              float* gscr = reinterpret_cast<float*>(const_cast<u32*>(P.w2h)) + (size_t)blockIdx.x * (MOE_WPA_GSCR / 4);
              if (et == 0) {
                mbar_arrive_tx(cb, bytes);
                asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                             :: "r"(smem_addr(wbuf)), "r"(smem_addr(stg)), "r"(bytes), "r"(cb) : "memory");
                if (MOE_TMGV && nn > nb) {
                  for (int t0 = nb; t0 < nn; t0 += nb) {
                    const u32 cbytes = (u32)(min(nb, nn - t0) * (SP * 4));
                    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                                 :: "l"(gscr + (size_t)(t0 - nb) * SP), "r"(smem_addr(stg + t0 * SP)), "r"(cbytes) : "memory");
                  }
                  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
                  asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                }
              }
              if constexpr (MOE_TMGV) {
                if (nn > nb) group_sync(MOE_WPA_EB, 64);
              } else {
              if (nn > nb) {
                if (f.phase == 1) wpa_g1(f, stg, nb, 1 << 20);
                else wpa_g2(f, stg, nb, 1 << 20);
              }
              }
              mbar_wait(cb, tmc_ph);
              tmc_ph ^= 1u;
              __syncwarp();
              if constexpr (NBC) nb_arrive(MOE_WPN_NBID + sl, 96);
              else if (lane == 0) mbar_arrive_n(smem_addr(&bars[NS + sl]), 4);
              const float* cpy = reinterpret_cast<const float*>(wbuf);
              if (f.phase == 1) wpa_g1(f, cpy, 0, nb);
              else wpa_g2(f, cpy, 0, nb);
              if constexpr (MOE_TMGV)
              if (nn > nb) {
                if (et == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
                for (int t0 = nb; t0 < nn; t0 += nb) {
                  const u32 cbytes = (u32)(min(nb, nn - t0) * (SP * 4));
                  group_sync(MOE_WPA_EB, 64);
                  if (et == 0) {
                    mbar_arrive_tx(cb, cbytes);
                    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                                 :: "r"(smem_addr(wbuf)), "l"(gscr + (size_t)(t0 - nb) * SP), "r"(cbytes), "r"(cb) : "memory");
                  }
                  mbar_sleep(cb, tmc_ph);
                  tmc_ph ^= 1u;
                  const float* ck = cpy - (size_t)t0 * SP;
                  if (f.phase == 1) wpa_g1(f, ck, t0, t0 + nb);
                  else wpa_g2(f, ck, t0, t0 + nb);
                }
              }
            } else {
            epi_stores(f, reinterpret_cast<const float*>(stages + sl * STAGE), et, 64);
            __syncwarp();
            if constexpr (NBC) nb_arrive(MOE_WPN_NBID + sl, 96);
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
    int nb_le = -1000;
    if constexpr (WARM) {
      if (item < total) {
        int ph2, tl2, rb2, ks2, kss2;
        decode_item2(item, ntiles, tsplit, NRB1, NRB2, KS2, KSX, ph2, tl2, rb2, ks2, kss2);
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
        if constexpr (NBC) {
          if (it >= NS) nb_sync(MOE_WPN_NBID + s, it - NS == nb_le ? 96 : 288);
        }
        if (lane == 0) {
          if constexpr (!NBC) mbar_sleep(smem_addr(&bars[NS + s]), ph ^ 1);
          info[s].item = -1;
          mbar_arrive(smem_addr(&bars[s]));
        }
        break;
      }
      int next;
#define MOE_L2_CLAIM() asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.inc.u32 %0, [%2], 0x7fffffff; }" \
                   : "=r"(next) : "r"(lane), "l"(head) : "memory")
      if constexpr (!MOE_L2_CLDV) {
        asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.add.u32 %0, [%2], 1; }"
                     : "=r"(next) : "r"(lane), "l"(head) : "memory");
      }
      int phase, tile, rb, ks, kss;
      decode_item2(item, ntiles, tsplit, NRB1, NRB2, KS2, KSX, phase, tile, rb, ks, kss);
      const int nst = phase == 1 ? ST1 : (kss == KSX ? 16 / KSX : 16 / KS2);
      int ccl = MOE_L2_CLDV && nst >= MOE_L2_CLMIN ? nst - 1 - (MOE_L2_CLD) : 0;
      if constexpr (MOE_L2_CLDV) { if (ccl <= 0) { MOE_L2_CLAIM(); ccl = 1 << 20; } }
      const int4 tl = tiles[tile];
      const int e = tl.x, p0 = tl.y, n = tl.z;
      const int kc_item = phase == 1 ? 0 : ks * (kss == KSX ? 16 / KSX : 16 / KS2);
      const u16* xrow0 = nullptr;
      u32 rmask = 0;
      u32 lrdy = 0;
      const bool xdir = MOE_XDIRV && item == (int)blockIdx.x && phase == 1 && (n + 7) / 8 < WGMIN;
      if (xdir) {
        if (lane == 0) mbar_sleep(smem_addr(plr), 0);
        __syncwarp();
        if (lane < n) xrow0 = P.x + (size_t)pair_tok[p0 + lane] * 4096;
      }
      lrdy = phase == 1 && gathered && !xdir ? 0xffffffffu : 0u;
      int st_first = 0;
      if (MOE_FSTV && xdir) { st_first = NS; it += NS; }
      for (int st = st_first; st < nst; ++st, ++it) {
        if constexpr (MOE_L2_CLDV) { if (st >= ccl) { MOE_L2_CLAIM(); ccl = 1 << 20; } }
        u32 nb_was = 0;
        if constexpr (NBC) {
          nb_was = it - NS == nb_le;
          if (st == nst - 1) nb_le = it;
        }
        const int s = it % NS;
        const u32 ph = (it / NS) & 1;
        unsigned char* sbase = stages + s * STAGE;
        const u32 full = bars0 + s * 8;
        const int kc0 = kc_item + st;
        {
          const u32 lrest3 = ((1u << (nst - st)) - 1u) << kc0;
          if ((lrdy & lrest3) == lrest3) {
            const bool wgl = (n + 7) / 8 >= WGMIN;
            const int nrx = phase == 1 ? 32 : 16;
            const unsigned char* wq = (phase == 1 ? P.wc13 : P.wc2) + ((size_t)(e * 16 + kc0) * nrx + rb) * (WB + SB);
            const u32 wqs = nrx * (WB + SB);
            const unsigned char* xbq = reinterpret_cast<const unsigned char*>(phase == 2 ? P.inter : P.xs) + (size_t)tile * 16 * T * XP;
            const unsigned char* xq = wgl ? xbq + ((size_t)(kc0 * 4) * T) * 128 : xbq + (size_t)kc0 * T * XP;
            const u32 xqs = wgl ? 4 * T * 128 : T * XP;
            const u32 xqb = wgl ? ((n + 7) & ~7) * 128 : n * XP;
            const u32 ltx3 = WB + SB + (wgl ? 4 * xqb : xqb);
            int sl = s, stl = st;
            u32 fl = full;
            u32 ph3 = ph;
            for (;;) {
              const int l4e = MOE_L2_CLDV && ccl < nst - 1 ? ccl : nst - 1;
              if (NT >= 8 && stl >= NS && stl < l4e) {
                for (;;) {
                  asm volatile("bar.sync %0, 288;" :: "r"(MOE_WPN_NBID + sl) : "memory");
                  if (elect_one()) {
                    mbar_arrive_tx(fl, ltx3);
                    const u32 sd = stage0 + sl * STAGE;
                    bulk_g2s(sd, wq, WB + SB, fl, pol_w);
                    if (wgl) {
#pragma unroll
                      for (int c = 0; c < 4; ++c) bulk_g2s(sd + WB + SB + c * T * 128, xq + c * T * 128, xqb, fl, pol_x);
                    } else {
                      bulk_g2s(sd + WB + SB, xq, xqb, fl, pol_x);
                    }
                  }
                  __syncwarp();
                  wq += wqs; xq += xqs;
                  ++it; ++stl;
                  if (++sl == NS) sl = 0;
                  fl = bars0 + sl * 8;
                  if (stl == l4e) break;
                }
                nb_was = 0;
                nb_le = it;
              }
              if constexpr (MOE_L2_CLDV) { if (stl >= ccl) { MOE_L2_CLAIM(); ccl = 1 << 20; } }
              if constexpr (NBC) { if (it >= NS) nb_sync(MOE_WPN_NBID + sl, nb_was ? 96 : 288); }
              else { if (lane == 0) mbar_sleep(bars0 + (NS + sl) * 8, ph3 ^ 1); __syncwarp(); }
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
                  for (int c = 0; c < 4; ++c) bulk_g2s(sd + WB + SB + c * T * 128, xq + c * T * 128, xqb, fl, pol_x);
                } else {
                  bulk_g2s(sd + WB + SB, xq, xqb, fl, pol_x);
                }
              }
              __syncwarp();
              wq += wqs; xq += xqs;
              ++it;
              if (++stl == nst) break;
              if (++sl == NS) { sl = 0; ph3 ^= 1; }
              fl = bars0 + sl * 8;
              nb_was = it - NS == nb_le;
              if (stl == nst - 1) nb_le = it;
            }
            st = nst - 1; --it;
            continue;
          }
        }
        if constexpr (NBC) {
          if (it >= NS) nb_sync(MOE_WPN_NBID + s, nb_was ? 96 : 288);
        }
        if (lane == 0) {
          if constexpr (!NBC) mbar_sleep(smem_addr(&bars[NS + s]), ph ^ 1);
          if (MOE_RT_WRELV && it == 0) mbar_sleep(smem_addr(eis), 0);
          int4* fi = reinterpret_cast<int4*>(&info[s]);
          fi[0] = make_int4(item, phase, tile, rb);
          fi[1] = make_int4(ks, st, st == nst - 1, n);
          fi[2] = make_int4(p0, e, 0, 0);
          const bool wgt = (n + 7) / 8 >= WGMIN;
          mbar_arrive_tx(full, WB + SB + (wgt ? 4 * ((n + 7) & ~7) * 128 : (phase == 2 || !xdir ? n * XP : n * KST * 2)));
        }
        __syncwarp();
        if (lane == 0)
          bulk_g2s(stage0 + s * STAGE, (phase == 1 ? P.wc13 + ((size_t)(e * 16 + kc0) * 32 + rb) * (WB + SB)
                                                   : P.wc2 + ((size_t)(e * 16 + kc0) * 16 + rb) * (WB + SB)), WB + SB, full, pol_w);
        if (phase == 2) {
          u32 need = 1u << kc0;
          if ((rmask & need) != need) {
            const bool ok = lane < 16 && ld_acquire(&cnt1[tile * 16 + lane]) >= MOE_WP32_DEPN;
            rmask = __ballot_sync(0xffffffffu, ok);
            lrdy = rmask;
            if (lane == 0) asm volatile("fence.proxy.async.global;" ::: "memory");
          }
          if (lane == 0 && (rmask & need) != need) {
            while (ld_acquire(&cnt1[tile * 16 + kc0]) < MOE_WP32_DEPN) {}
            asm volatile("fence.proxy.async.global;" ::: "memory");
          }
          __syncwarp();
        }
        if (xdir) {
          if (xrow0) bulk_g2s(smem_addr(sbase + WB + SB + lane * XP), xrow0 + kc0 * 256, KST * 2, full, pol_x);
        } else {
          if (phase == 1 && !gathered) {
            if (lane == 0) {
              while (ld_acquire(CB + 3) < (int)gridDim.x) {}
              asm volatile("fence.proxy.async.global;" ::: "memory");
            }
            __syncwarp();
            gathered = true;
            lrdy = 0xffffffffu;
          }
          const unsigned char* xreg = reinterpret_cast<const unsigned char*>(phase == 2 ? P.inter : P.xs) +
                                      (size_t)tile * 16 * T * XP;
          if ((n + 7) / 8 >= WGMIN) {
            if (lane < 4)
              bulk_g2s(smem_addr(sbase + WB + SB + lane * T * 128), xreg + ((size_t)(kc0 * 4 + lane) * T) * 128,
                       ((n + 7) & ~7) * 128, full, pol_x);
          } else if (lane == 0) {
            bulk_g2s(smem_addr(sbase + WB + SB), xreg + (size_t)kc0 * T * XP, n * XP, full, pol_x);
          }
        }
      }
      if constexpr (MOE_L2_CLDV) { if (ccl < (1 << 20)) MOE_L2_CLAIM(); }
      item = (int)gridDim.x + __shfl_sync(0xffffffffu, next, 0);
    }
    return;
  }
  if (warp == 9) {
    if constexpr (NT == 4) {
      if (lane == 0) { mbar_sleep(smem_addr(rdy), 0); red_release_add(CB + 3, 1);
        if (MOE_RT_WRELV) mbar_arrive(smem_addr(eis));
      }
    }
    if (lane == 0) {
      for (int q = 0;; ++q) {
        const int j = q % NSIG;
        mbar_sleep_h<MOE_WPS_SSUS>(smem_addr(&epi[j]), (q / NSIG) & 1);
        const int2 si = sinfo[j];
        mbar_arrive(smem_addr(&sfree[j]));
        if (si.x < 0) break;
        red_release_add(si.x == 1 ? &cnt1[si.y] : &cnt2[si.y], 1);
      }
    }
    return;
  }
  return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 " MOE_STR(MOE_CREG) ";" ::: "memory");
  const int kw = 0, rw = warp;
  int q_epi = 0;
  const int g = lane >> 2, tig = lane & 3;
#define MOE_WOFF ((kw * RGS + rw * 2) * 2048 + lane * 16)
#define MOE_SOFF (WB + (kw * RGS + rw * 2) * SRG + lane * (S6 ? 12 : 8))
#define MOE_XOFF (WB + SB + g * XP + kw * 512 + tig * 32)
  float acc[2][NT][4], acc2[2][NT][4];
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int b = 0; b < NT; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c) { acc[a][b][c] = 0.f; acc2[a][b][c] = 0.f; }
  int it = 0;
  for (;;) {
    int s, ntl;
    u32 ph;
    StageInfo f;
    {
    s = it % NS;
    ph = (it / NS) & 1;
    mbar_wait(smem_addr(&bars[s]), ph);
    f = info[s];
    const bool warm = WARM && f.item == -2;
    if (f.item < 0 && !warm) {
      __syncwarp();
      if (warp == 0 && lane == 0) aq_slot[q_epi % NS] = -1;
      if (lane == 0) mbar_arrive(smem_addr(&aq_full[q_epi % NS]));
      break;
    }
    if constexpr (NBC) { if (warm) nb_arrive(MOE_WPN_NBID + s, 288); }
    ntl = (f.n + 7) >> 3;
    const int nst = warm ? 1 : (f.phase == 1 ? ST1 : (f.tile >= tsplit ? 16 / KSX : 16 / KS2));
// The ds pipeline (S6 only) serves items of one or two n-tiles, but NT 4 / MW 1 runs one n-tile on stage_compute.
#define MOE_DSKV(K) (S6 && ((K) == 2 || ((K) == 1 && !(NT == 4 && MW == 1))))
#define MOE_RUN_ITEM(K) { \
    DsCarry<((K) >= 1 && (K) <= 4) ? (K) : 1> ds_cr; \
    if constexpr (MOE_DSKV(K)) ds_czero(ds_cr); \
    for (int st = 0; st < nst; ++st) { \
      if (st > 0) { \
        if constexpr (NBC) nb_arrive(MOE_WPN_NBID + s, 288); \
        else if (lane == 0) mbar_arrive(smem_addr(&bars[NS + s])); \
        if (++s == NS) { s = 0; ph ^= 1; } \
        mbar_wait(smem_addr(&bars[s]), ph); \
      } \
      const unsigned char* sbase = stages + s * STAGE; \
      const unsigned char* wbase = sbase + MOE_WOFF; \
      const unsigned char* sclb = sbase + MOE_SOFF; \
      if constexpr ((K) >= 100) { \
        stage_compute_wg<NT, (K) - 100, S6>(acc, wbase, sclb, smem_addr(sbase + WB + SB), T); \
      } else if constexpr (MOE_DSKV(K)) { \
        stage_ds<(K) == 2, NT, (K)>(acc, acc2, wbase, sclb, sbase + MOE_XOFF, XP, ds_cr); \
      } else { \
        stage_compute<NT, (K), S6>(acc, acc2, wbase, sclb, sbase + MOE_XOFF, XP); \
      } \
      __syncwarp(); \
    } \
    if constexpr (MOE_DSKV(K)) ds_flush<(K) == 2, NT, ((K) >= 1 && (K) <= 4) ? (K) : 1>(acc, acc2, ds_cr); }
    if (ntl >= WGMIN) {
      switch (ntl) {
        case 3: MOE_RUN_ITEM(103) break;
        case 4: MOE_RUN_ITEM(104) break;
        case 5: if constexpr (NT >= 5) { MOE_RUN_ITEM(105) } break;
        case 6: if constexpr (NT >= 6) { MOE_RUN_ITEM(106) } break;
        case 7: if constexpr (NT >= 7) { MOE_RUN_ITEM(107) } break;
        default: if constexpr (NT >= 8) { MOE_RUN_ITEM(108) } break;
      }
    } else {
#define MOE_DEAD_ABOVE(K) \
      if constexpr ((K) < NT) { \
        _Pragma("unroll") for (int a = 0; a < 2; ++a) \
          _Pragma("unroll") for (int b = (K); b < NT; ++b) \
            _Pragma("unroll") for (int c = 0; c < 4; ++c) { acc[a][b][c] = 0.f; acc2[a][b][c] = 0.f; } \
      }
      switch (ntl) {
        case 1: MOE_RUN_ITEM(1) MOE_DEAD_ABOVE(1) break;
        case 2: MOE_RUN_ITEM(2) MOE_DEAD_ABOVE(2) break;
      }
    }
    it += nst;
    if constexpr (S6 && !ITE) {
#pragma unroll
      for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < NT; ++b)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[a][b][c] *= 64.f;
    }
    if (warm) {
#pragma unroll
      for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < NT; ++b)
#pragma unroll
          for (int c = 0; c < 4; ++c) { acc[a][b][c] = 0.f; acc2[a][b][c] = 0.f; }
      __syncwarp();
      continue;
    }
    }
    {
      constexpr int SP = RB + 4;
      const bool itxs = ITX && ntl <= 2;
      const bool it2xs = IT2X && ntl == 1;
      float* stg = reinterpret_cast<float*>(stages + s * STAGE + (itxs ? ITXOFF : 0) + (it2xs ? IT2XOFF : 0));
      if (!(itxs || it2xs)) consumer_sync();
      if constexpr (ITX || IT2X) {
        constexpr int XG = ITX ? 2 : 1;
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
                stg[(kw * T + b * 8 + 2 * tig + (c & 1)) * SP + 16 * (2 * rw + a) + g + 8 * (c >> 1)] = acc[a][b][c];
        }
      } else
#pragma unroll
      for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < NT; ++b)
          if (b < ntl)
#pragma unroll
          for (int c = 0; c < 4; ++c)
            stg[(kw * T + b * 8 + 2 * tig + (c & 1)) * SP + 16 * (2 * rw + a) + g + 8 * (c >> 1)] = acc[a][b][c];
      if constexpr (MOE_WPA_BUFB > 0) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      if (warp == 0 && lane == 0) aq_slot[q_epi % NS] = s;
      if (lane == 0) mbar_arrive(smem_addr(&aq_full[q_epi % NS]));
      ++q_epi;
    }
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int b = 0; b < NT; ++b)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
  }
  {
  float* rbuf = reinterpret_cast<float*>(stages + (NS - 1) * STAGE + (T * (RB + 4) * 4 + 127) / 128 * 128);
  float4 w4s[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) w4s[k] = *reinterpret_cast<const float4*>(P.nw1 + (tid + 256 * k) * 4);
  int* const cnt2l = CB + 8192;
  if (tid == 0) scal[8] = atomicAdd(CB + 4, 1);
  consumer_sync();
  int ci = scal[8];
  consumer_sync();
  for (int epar = 0; ci < M; epar ^= 1) {
    const int t = ci;
    int np, pl = 0, tlq = -1;
    float wq = 0.f, gsq = 0.f;
    {
      const int e = lane < 8 ? (int)lid[t * 8 + lane] : -1;
      const u32 vm = __ballot_sync(0xffffffffu, e >= 0);
      np = __popc(vm);
      int pv = 0, tv = -1;
      float wv = 0.f, gv2 = 0.f;
      if (e >= 0) {
        const u32 word = bm[e * MW + (t >> 5)];
        const int pr = wpre[e * MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));
        pv = off[e] + pr;
        wv = P.topk_w[t * 8 + lane];
        tv = ftile[e] + pr / T;
        gv2 = gsm[32 + e] * (1.f / 256.f);
      }
      const int src = lane < np ? (int)__fns(vm, 0, lane + 1) : 0;
      pl = __shfl_sync(0xffffffffu, pv, src);
      wq = __shfl_sync(0xffffffffu, wv, src);
      gsq = __shfl_sync(0xffffffffu, gv2, src);
      tlq = __shfl_sync(0xffffffffu, tv, src);
      if (lane >= np) tlq = -1;
    }
    if (warp == 0 && tlq >= 0) {
      const int want = NRB2 * (tlq >= tsplit ? KSX : KS2);
      while (ld_relaxed(&cnt2l[tlq]) < want) {}
      (void)ld_acquire(&cnt2l[tlq]);
    }
    consumer_sync();
    int enxt = M;
    if (tid == 0) enxt = atomicAdd(CB + 4, 1);
    float accv[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) accv[k] = 0.f;
    {
    constexpr int CG = 2;
    int rnd = 0;
    for (int q0 = 0; q0 < np; q0 += CG, ++rnd) {
      float v[CG][16];
      float ss[CG];
      int tidn = tid;
#pragma unroll
      for (int gq = 0; gq < CG; ++gq) {
        ss[gq] = 0.f;
        const int p = __shfl_sync(0xffffffffu, pl, (q0 + gq) & 31);
        const bool live = q0 + gq < np;
        const int kp = p >= psplit ? KSX : KS2;
        const float gp = __shfl_sync(0xffffffffu, gsq, (q0 + gq) & 31);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int n = (tidn + 256 * k) * 4;
          float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
          if (live && kp == 1) y = ld_bf4(P.yh + (size_t)p * 4096 + n);
#pragma unroll
          for (int k2 = 0; k2 < KSX; ++k2)
            if (live && kp > 1 && k2 < kp) {
              const float4 u = __ldcg(reinterpret_cast<const float4*>(P.ypart + ((size_t)k2 * P.pmax + p) * 4096 + n));
              y.x += u.x; y.y += u.y; y.z += u.z; y.w += u.w;
            }
            if (live && kp > 1) I4N_R4(y, gp);
          const float4 w = w4s[k];
          v[gq][4 * k + 0] = y.x * w.x; v[gq][4 * k + 1] = y.y * w.y; v[gq][4 * k + 2] = y.z * w.z; v[gq][4 * k + 3] = y.w * w.w;
          ss[gq] += v[gq][4 * k] * v[gq][4 * k] + v[gq][4 * k + 1] * v[gq][4 * k + 1] +
                    v[gq][4 * k + 2] * v[gq][4 * k + 2] + v[gq][4 * k + 3] * v[gq][4 * k + 3];
        }
      }
#pragma unroll
      for (int s2 = 16; s2 > 0; s2 >>= 1)
#pragma unroll
        for (int gq = 0; gq < CG; ++gq) ss[gq] += __shfl_xor_sync(0xffffffffu, ss[gq], s2);
      if (lane == 0)
#pragma unroll
        for (int gq = 0; gq < CG; ++gq) rbuf[(rnd & 1) * 32 + gq * 8 + warp] = ss[gq];
      consumer_sync();
#pragma unroll
      for (int gq = 0; gq < CG; ++gq) {
        if (q0 + gq < np) {
          float tot = 0.f;
#pragma unroll
          for (int w = 0; w < 8; ++w) tot += rbuf[(rnd & 1) * 32 + gq * 8 + w];
          const float gw = __shfl_sync(0xffffffffu, wq, (q0 + gq) & 31);
          float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f);
#pragma unroll
          for (int k = 0; k < 16; ++k) accv[k] += (v[gq][k] * r) * gw;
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
#define MOE_CLU_8 __cluster_dims__(1, 1, 1)
#define INST(RW, NT, KS2, NS, MW) \
  extern "C" __global__ void __launch_bounds__(384, 1) MOE_CLU_##RW moe_##RW##_##NT##_##KS2##_##NS##_##MW(Params p) { \
    moe_body<RW, NT, KS2, NS, MW>(p); \
  }
