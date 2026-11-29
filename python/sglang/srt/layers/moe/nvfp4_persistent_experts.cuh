// SPDX-License-Identifier: Apache-2.0
// Adapted from https://github.com/gauravjain14/muse-okc-submissions,
// commit 30a2bcf, muse_moe_w4a16/11_cold_start_end_chain_item_loop/build.py.
// Original code is Apache-2.0. The persistent producer/consumer schedule and
// lossless E2M1 fragment packing are retained. One-token, diagnostic,
// compressed scale and duplicate weight-layout paths are omitted for serving.
//
// These SM90 kernels require BF16, top-8 routing, 32 local experts, hidden and
// local intermediate widths of 4096, 16 weights per scale, and weight-first
// post-expert RMSNorm (eps 1e-8). Marlin handles other layouts.
// Each CTA builds its routing table for 2 to 2,048 rows. A producer warp feeds
// eight consumer warps via a shared-memory ring for BF16 MMA with FP32 sums.
// Epilogue warps publish SwiGLU and down results. Consumers normalize, weight
// and sum local routes. Barriers, MMA and tile staging precede moe_body and
// its entry points.

#define MOE_L2_CLD 3

typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;
#define DEVI __device__ __forceinline__

struct __align__(16) StageInfo {
  int item, phase, tile, rb, ks, st, last, n, p0, e, pad0, pad1;
};

DEVI u32 smem_addr(const void *p) {
  u32 r;
  // clang-format off
  asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p));
  // clang-format on
  return r;
}

DEVI float u2f(u32 x) {
  float f;
  asm("mov.b32 %0, %1;" : "=f"(f) : "r"(x));
  return f;
}
DEVI void mbar_init(u32 bar, u32 count) {
  // clang-format off
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
  // clang-format on
}
DEVI void mbar_arrive_tx(u32 bar, u32 bytes) {
  // clang-format off
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes)
               : "memory");
  // clang-format on
}
DEVI void mbar_arrive(u32 bar) {
  // clang-format off
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
  // clang-format on
}
DEVI void mbar_arrive_n(u32 bar, u32 n) {
  // clang-format off
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(n) : "memory");
  // clang-format on
}
DEVI void mbar_wait(u32 bar, u32 parity) {
  u32 ok = 0;
  while (!ok)
    // clang-format off
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                 : "=r"(ok)
                 : "r"(bar), "r"(parity)
                 : "memory");
  // clang-format on
}

// Each try_wait may suspend the thread for up to HINT ns.
template <int HINT = 1000000> DEVI void mbar_sleep(u32 bar, u32 parity) {
  u32 ok = 0;
  while (!ok)
    // clang-format off
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3; "
                 "selp.u32 %0, 1, 0, p; }"
                 : "=r"(ok)
                 : "r"(bar), "r"(parity), "n"(HINT)
                 : "memory");
  // clang-format on
}
DEVI void bulk_g2s(u32 dst, const void *src, u32 bytes, u32 bar, u64 pol) {
  // clang-format off
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
               "[%0], [%1], %2, [%3], %4;" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(bar), "l"(pol)
               : "memory");
  // clang-format on
}

DEVI u64 policy_evict_first() {
  u64 p;
  // clang-format off
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  // clang-format on
  return p;
}
DEVI u64 policy_evict_last() {
  u64 p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI int ld_acquire(const int *p) {
  int v;
  // clang-format off
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  // clang-format on
  return v;
}
DEVI int ld_relaxed(const int *p) {
  int v;
  // clang-format off
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  // clang-format on
  return v;
}
// Scratch and counters are per call. One CTA per SM keeps every CTA waited on
// resident. moe_medium reads x directly, so it can reach split-K red.add before
// every CTA zeroed P.ypart: acquire CB + 3, released after the zeroing, first.
DEVI bool split_k_setup_seen(const int *p, bool &ready) {
  if (!ready) {
    while (ld_acquire(p) < (int)gridDim.x) {
    }
    ready = true;
  }
  return true;
}
// Only lane 0 claims an item and returns a valid index.
DEVI int claim_item(int lane, int *head) {
  int next;
  // clang-format off
  asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.add.u32 %0, [%2], 1; }"
               : "=r"(next) : "r"(lane), "l"(head) : "memory");
  // clang-format on
  return next;
}
DEVI void red_release_add(int *p, int v) {
  // clang-format off
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
  // clang-format on
}

#define MOE_WPN_NBID 4
DEVI void nb_arrive(int id, int n) {
  asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory");
}
DEVI void nb_sync(int id, int n) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}
template <bool B, class T, class F> struct wpn_cond {
  using type = T;
};
template <class T, class F> struct wpn_cond<false, T, F> {
  using type = F;
};
DEVI void consumer_sync() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
// Proxy fences order generic shared or global accesses against bulk copies
// and WGMMA in either direction.
DEVI void fence_async_smem() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
DEVI void fence_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
DEVI void group_sync(int id, int n) {
  fence_async_smem();
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}
DEVI u32 bmul2(u32 a, u32 b) {
  u32 d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
DEVI u16 f2bf(float f) {
  u16 r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f));
  return r;
}

// Match activation.cuh's fast-math silu_and_mul, g / (1 + expf(-g)) * u,
// without --use_fast_math here. The five FP32 .ftz instructions use ex2.approx
// on -g * log2(e) and div.approx. Explicit .rn prevents multiply-add fusion.
DEVI float silu_mul_stock(float g, float u) {
  float t, e, d, s, o;
  asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g));
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
  asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
  asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(s) : "f"(g), "f"(d));
  asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(o) : "f"(s), "f"(u));
  return o;
}

#define MOE_WPA_BUFB (NT == 4 ? 16384 : ((NT == 8 && MW <= 8) ? 13312 : 0))
#define MOE_WPA_EB 15
#define MOE_WPA_GSCR (64 * 1040)
#define MOE_TMGV (MW >= 4)
DEVI void mma16816(float *c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  // clang-format off
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  // clang-format on
}

// _repack_all uses one byte per E4M3 block scale across its full range.
DEVI u32 scale_pair(u32 b) {
  u32 r = b * 16u + 0x7000u;
  return r | (r << 16);
}
DEVI u32 packed_scale_pair(u32 c) {
  u32 p;
  asm("prmt.b32 %0, %1, 0, 0x4140;" : "=r"(p) : "r"(c));
  return p * 16u + 0x70007000u;
}

#define M_BF 0x81C081C0u
DEVI u32 rotl(u32 x, u32 r) {
  u32 d;
  asm("shf.l.wrap.b32 %0, %1, %1, %2;" : "=r"(d) : "r"(x), "r"(r));
  return d;
}

__constant__ u32 c_shl[3] = {16u, 64u, 0x1084u};
DEVI void unpack_e2m1(u32 q, u32 &o0, u32 &o1, u32 &o2, u32 &o3) {
  o0 = q & M_BF;
  o1 = rotl(q, 13) & M_BF;
  o2 = rotl(q, 10) & M_BF;
  o3 = ((q & 0x001B001Bu) * c_shl[2]) & M_BF;
}
DEVI void dequant(u32 q, u32 sg, u32 sg8, u32 &a0, u32 &a1, u32 &a2, u32 &a3) {
  u32 o0, o1, o2, o3;
  unpack_e2m1(q, o0, o1, o2, o3);
  a0 = bmul2(o0, sg);
  a1 = bmul2(o1, sg8);
  a2 = bmul2(o2, sg);
  a3 = bmul2(o3, sg8);
}

template <int H> DEVI u32 bmul2s(u32 a, u32 b) {
  u32 d;
  if constexpr (H == 0)
    // clang-format off
    asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.bf16x2 %0, "
        "%1, t; }"
        : "=r"(d)
        : "r"(a), "r"(b));
  // clang-format on
  else
    // clang-format off
    asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.bf16x2 %0, "
        "%1, t; }"
        : "=r"(d)
        : "r"(a), "r"(b));
  // clang-format on
  return d;
}

DEVI u64 wg_desc(u32 saddr) {
  return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) |
         ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}

DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
template <int N> DEVI void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
// BF16 WGMMA m64nNk16 adds to N/2 FP32 accumulators per thread, four per
// eight tokens. MOE_WG_MMA(n) opens the PTX. MOE_WG_R<i> names accumulators
// %i through %i+15. MOE_WG_D4(i) and MOE_WG_D16(i) bind 4 and 16 entries
// from d[i]. MOE_WG_IN binds four A registers and B's shared-memory descriptor.
// clang-format off
#define MOE_WG_MMA(n) "{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n" #n "k16.f32.bf16.bf16 {"
// clang-format on
#define MOE_WG_R0 "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15"
// clang-format off
#define MOE_WG_R16 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31"
#define MOE_WG_R32 "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47"
#define MOE_WG_R48 "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63"
#define MOE_WG_R64 "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79"
#define MOE_WG_R80 "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95"
#define MOE_WG_R96 "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111"
#define MOE_WG_R112 "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127"
// clang-format on
#define MOE_WG_IN "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc)
#define MOE_WG_D4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
// clang-format off
#define MOE_WG_D16(i) MOE_WG_D4(i), MOE_WG_D4(i + 4), MOE_WG_D4(i + 8), MOE_WG_D4(i + 12)
// clang-format on
template <int N> DEVI void wgmma(float *d, const u32 *a, u64 desc);
template <> DEVI void wgmma<8>(float *d, const u32 *a, u64 desc) {
  // clang-format off
  asm volatile(MOE_WG_MMA(8) "%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0; }" : MOE_WG_D4(0) : MOE_WG_IN);
  // clang-format on
}
template <> DEVI void wgmma<16>(float *d, const u32 *a, u64 desc) {
  // clang-format off
  asm volatile(MOE_WG_MMA(16) "%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0; }"
               : MOE_WG_D4(0), MOE_WG_D4(4)
               : MOE_WG_IN);
  // clang-format on
}
template <> DEVI void wgmma<24>(float *d, const u32 *a, u64 desc) {
  // clang-format off
  asm volatile(MOE_WG_MMA(24) "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0; }"
               : MOE_WG_D4(0), MOE_WG_D4(4), MOE_WG_D4(8)
               : MOE_WG_IN);
  // clang-format on
}
template <> DEVI void wgmma<32>(float *d, const u32 *a, u64 desc) {
  // clang-format off
  asm volatile(MOE_WG_MMA(32) MOE_WG_R0 "}, {%16,%17,%18,%19}, %20, p, 1, 1, 0; }" : MOE_WG_D16(0) : MOE_WG_IN);
  // clang-format on
}
template <> DEVI void wgmma<40>(float *d, const u32 *a, u64 desc) {
  // clang-format off
  asm volatile(MOE_WG_MMA(40) MOE_WG_R0 ",%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, p, 1, 1, 0; }"
               : MOE_WG_D16(0), MOE_WG_D4(16)
               : MOE_WG_IN);
  // clang-format on
}
template <> DEVI void wgmma<48>(float *d, const u32 *a, u64 desc) {
  // clang-format off
  asm volatile(MOE_WG_MMA(48) MOE_WG_R0 ",%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 0; }"
               : MOE_WG_D16(0), MOE_WG_D4(16), MOE_WG_D4(20)
               : MOE_WG_IN);
  // clang-format on
}
template <> DEVI void wgmma<56>(float *d, const u32 *a, u64 desc) {
  // clang-format off
  asm volatile(MOE_WG_MMA(56) MOE_WG_R0 ",%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%28,%29,%30,%31}, %32, p, 1, 1, 0; }"
               : MOE_WG_D16(0), MOE_WG_D4(16), MOE_WG_D4(20), MOE_WG_D4(24)
               : MOE_WG_IN);
  // clang-format on
}
template <> DEVI void wgmma<64>(float *d, const u32 *a, u64 desc) {
  // clang-format off
  asm volatile(MOE_WG_MMA(64) MOE_WG_R0 "," MOE_WG_R16 "}, {%32,%33,%34,%35}, %36, p, 1, 1, 0; }"
               : MOE_WG_D16(0), MOE_WG_D16(16)
               : MOE_WG_IN);
  // clang-format on
}
template <> DEVI void wgmma<96>(float *d, const u32 *a, u64 desc) {
  // clang-format off
  asm volatile(MOE_WG_MMA(96) MOE_WG_R0 "," MOE_WG_R16 "," MOE_WG_R32 "}, {%48,%49,%50,%51}, %52, p, 1, 1, 0; }"
               : MOE_WG_D16(0), MOE_WG_D16(16), MOE_WG_D16(32)
               : MOE_WG_IN);
  // clang-format on
}
template <> DEVI void wgmma<128>(float *d, const u32 *a, u64 desc) {
  // clang-format off
  asm volatile(MOE_WG_MMA(128) MOE_WG_R0 "," MOE_WG_R16 "," MOE_WG_R32 "," MOE_WG_R48
               "}, {%64,%65,%66,%67}, %68, p, 1, 1, 0; }"
               : MOE_WG_D16(0), MOE_WG_D16(16), MOE_WG_D16(32), MOE_WG_D16(48)
               : MOE_WG_IN);
  // clang-format on
}
template <> DEVI void wgmma<192>(float *d, const u32 *a, u64 desc) {
  // clang-format off
  asm volatile(MOE_WG_MMA(192) MOE_WG_R0 "," MOE_WG_R16 "," MOE_WG_R32 "," MOE_WG_R48 "," MOE_WG_R64 "," MOE_WG_R80
               "}, {%96,%97,%98,%99}, %100, p, 1, 1, 0; }"
               : MOE_WG_D16(0), MOE_WG_D16(16), MOE_WG_D16(32), MOE_WG_D16(48), MOE_WG_D16(64), MOE_WG_D16(80)
               : MOE_WG_IN);
  // clang-format on
}
template <> DEVI void wgmma<256>(float *d, const u32 *a, u64 desc) {
  // clang-format off
  asm volatile(MOE_WG_MMA(256) MOE_WG_R0 "," MOE_WG_R16 "," MOE_WG_R32 "," MOE_WG_R48 "," MOE_WG_R64 "," MOE_WG_R80
               "," MOE_WG_R96 "," MOE_WG_R112 "}, {%128,%129,%130,%131}, %132, p, 1, 1, 0; }"
               : MOE_WG_D16(0), MOE_WG_D16(16), MOE_WG_D16(32), MOE_WG_D16(48), MOE_WG_D16(64), MOE_WG_D16(80),
                 MOE_WG_D16(96), MOE_WG_D16(112)
               : MOE_WG_IN);
  // clang-format on
}
// Chunk-wide prefill reserves 128 accumulators per thread.
template <int N>
DEVI void pf_wgmma(float (&d)[128], const u32 (&a)[4], u64 desc) {
  wgmma<N>(d, a, desc);
}

DEVI void dequant_o(u32 q, u32 R, u32 (&a)[4]) {
  u32 o0, o1, o2, o3;
  unpack_e2m1(q, o0, o1, o2, o3);
  a[0] = bmul2s<0>(o0, R);
  a[1] = bmul2s<1>(o1, R);
  a[2] = bmul2s<0>(o2, R);
  a[3] = bmul2s<1>(o3, R);
}

// Decode K step kk's E2M1 words and scales into BF16 fragments A[group][j].
DEVI void stage_operands(const uint4 (&qw)[2][4], uint2 sv0, uint2 sv1, int kk,
                         u32 (&A)[2][4][4]) {
  const uint4 q0 = qw[0][kk], q1 = qw[1][kk];
  const u32 sw0 = kk < 2 ? sv0.x : sv0.y, sw1 = kk < 2 ? sv1.x : sv1.y;
  const u32 sg0 = packed_scale_pair(sw0 >> ((kk & 1) * 16)),
            sg1 = packed_scale_pair(sw1 >> ((kk & 1) * 16));
  dequant_o(q0.x, sg0, A[0][0]);
  dequant_o(q0.y, sg0, A[0][1]);
  dequant_o(q0.z, sg0, A[0][2]);
  dequant_o(q0.w, sg0, A[0][3]);
  dequant_o(q1.x, sg1, A[1][0]);
  dequant_o(q1.y, sg1, A[1][1]);
  dequant_o(q1.z, sg1, A[1][2]);
  dequant_o(q1.w, sg1, A[1][3]);
}

// qw[16-row group][K step] holds a warp's words; sv0 and sv1 its scales.
DEVI void stage_words(const unsigned char *wbase, const unsigned char *sclb,
                      uint4 (&qw)[2][4], uint2 &sv0, uint2 &sv1) {
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    qw[0][kk] = *reinterpret_cast<const uint4 *>(wbase + kk * 512);
    qw[1][kk] = *reinterpret_cast<const uint4 *>(wbase + 2048 + kk * 512);
  }
  sv0 = *reinterpret_cast<const uint2 *>(sclb);
  sv1 = *reinterpret_cast<const uint2 *>(sclb + 256);
}
template <int NT> DEVI void zero_acc(float (&acc)[2][NT][4]) {
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int b = 0; b < NT; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c)
        acc[a][b][c] = 0.f;
}
template <int NT> DEVI void pin_acc(float (&acc)[2][NT][4]) {
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int b = 0; b < NT; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c)
        asm volatile("" : "+f"(acc[a][b][c])::"memory");
}

template <int NT, int NTL>
DEVI void stage_compute_wg(float (&acc)[2][NT][4], const unsigned char *wbase,
                           const unsigned char *sclb, u32 xaddr, int T) {
  uint4 qw[2][4];
  uint2 sv0, sv1;
  stage_words(wbase, sclb, qw, sv0, sv1);
  u32 A[2][2][4][4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    u32(&Ab)[2][4][4] = A[kk & 1];
    stage_operands(qw, sv0, sv1, kk, Ab);
    wg_fence();
    const u64 d0 = wg_desc(xaddr + kk * T * 128);
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
      for (int r = 0; r < 2; ++r)
        wgmma<8 * NTL>(&acc[r][0][0], Ab[r][jj], d0 + 2 * jj);
    }
    wg_commit();
    wg_wait<1>();
  }
  wg_wait<0>();
  pin_acc<NT>(acc);
}

template <int NT, int NTL>
DEVI void stage_compute(float (&acc)[2][NT][4], const unsigned char *wbase,
                        const unsigned char *sclb, const unsigned char *xbase,
                        int XP) {
  uint4 qw[2][4];
  uint2 sv0, sv1;
  stage_words(wbase, sclb, qw, sv0, sv1);
  uint4 bx[2][NTL][2];
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
    const unsigned char *xp = xbase + nt * 8 * XP;
    bx[0][nt][0] = *reinterpret_cast<const uint4 *>(xp);
    bx[0][nt][1] = *reinterpret_cast<const uint4 *>(xp + 16);
  }
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    if (kk < 3) {
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt) {
        const unsigned char *xp = xbase + nt * 8 * XP + (kk + 1) * 128;
        bx[(kk + 1) & 1][nt][0] = *reinterpret_cast<const uint4 *>(xp);
        bx[(kk + 1) & 1][nt][1] = *reinterpret_cast<const uint4 *>(xp + 16);
      }
    }
    u32 A[2][4][4];
    stage_operands(qw, sv0, sv1, kk, A);
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt) {
      const uint4 b0 = bx[kk & 1][nt][0], b1 = bx[kk & 1][nt][1];
      const u32 B[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
      for (int jj = 0; jj < 4; ++jj)
#pragma unroll
        for (int r = 0; r < 2; ++r)
          mma16816(acc[r][nt], A[r][jj][0], A[r][jj][1], A[r][jj][2],
                   A[r][jj][3], B[2 * jj], B[2 * jj + 1]);
    }
  }
}

// Gate/up tiles (NRB1 row blocks) precede down tiles (NRB2). ks indexes each
// down tile's kss splits along K (one before tsplit, KSX otherwise).
DEVI void decode_item2(int item, int ntiles, int tsplit, int NRB1, int NRB2,
                       int KSX, int &phase, int &tile, int &rb, int &ks,
                       int &kss) {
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
  const int na = tsplit * NRB2;
  if (j < na) {
    kss = 1;
    tile = j / NRB2;
    rb = j - tile * NRB2;
    ks = 0;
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

// In WGMMA's B layout, ri & 7 swizzles eight 16-byte chunks per 64 columns.
// Return the source column of BF16 pair e2 in chunk ch of row ri.
DEVI int wg_col(int ch, int ri, int e2) {
  const int qp = ((ch & 7) ^ (ri & 7)) * 8 + e2 * 2, jj = qp >> 4, pp = qp & 15;
  return (ch >> 3) * 64 + 16 * ((pp & 7) >> 1) + 4 * jj + ((pp >> 3) << 1);
}

struct Params {
  const u16 *x;
  const int *ids;
  const float *topk_w;
  int M;
  int local_start;
  const u32 *w13;
  const unsigned char *s13;
  const float *gs13;
  const u32 *w2;
  const unsigned char *s2;
  const float *gs2;
  const float *nw1;
  u16 *inter;
  float *ypart;
  u16 *out;
  int *ctr;
  int pmax;
  u16 *xs;
  float *ssq;

  const unsigned char *tmap;
  u16 *yh;

  const unsigned char *wc13;
  const unsigned char *wc2;
  const unsigned char *wc13h;
  const unsigned char *wc2h;
  const u32 *w13h;
  const u32 *w2h;
  const unsigned char *wb13;
  const unsigned char *wb2;
};

DEVI void st_bf4(u16 *p, float4 v) {
  const u32 lo = (u32)f2bf(v.x) | ((u32)f2bf(v.y) << 16),
            hi = (u32)f2bf(v.z) | ((u32)f2bf(v.w) << 16);
  *reinterpret_cast<uint2 *>(p) = make_uint2(lo, hi);
}
// g is the global scale for gate rr[0..1] and up rr[8..9]. Round each SwiGLU
// result once to BF16.
DEVI u32 swiglu_pair(const float *rr, float g) {
  const float2 gv = *reinterpret_cast<const float2 *>(rr),
               uv = *reinterpret_cast<const float2 *>(rr + 8);
  const float g0 = gv.x, g1 = gv.y, u0 = uv.x, u1 = uv.y;
  return (u32)f2bf(silu_mul_stock(g0 * g, u0 * g)) |
         ((u32)f2bf(silu_mul_stock(g1 * g, u1 * g)) << 16);
}
DEVI float4 scaled4(float4 v, float s) {
  v.x *= s;
  v.y *= s;
  v.z *= s;
  v.w *= s;
  return v;
}
DEVI void cta_share(int n, int &b, int &e) {
  b = n * (int)blockIdx.x / (int)gridDim.x;
  e = n * ((int)blockIdx.x + 1) / (int)gridDim.x;
}
// Clear this CTA's share of the FP32 split-K rows [p0, p1).
DEVI void zero_split_rows(float *ypart, int p0, int p1, int t, int n) {
  int zb, ze;
  cta_share((p1 - p0) * 1024, zb, ze);
  float4 *yz = reinterpret_cast<float4 *>(ypart + (size_t)p0 * 4096);
  for (int i = zb + t; i < ze; i += n)
    yz[i] = make_float4(0.f, 0.f, 0.f, 0.f);
}
DEVI void red_add4(float *p, float4 v) {
  // clang-format off
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(v.x), "f"(v.y),
               "f"(v.z), "f"(v.w) : "memory");
  // clang-format on
}
DEVI float4 ld_bf4(const u16 *p) {
  const uint2 u = __ldcg(reinterpret_cast<const uint2 *>(p));
  return make_float4(u2f(u.x << 16), u2f(u.x & 0xFFFF0000u), u2f(u.y << 16),
                     u2f(u.y & 0xFFFF0000u));
}

// Stage the first gate/up item (1..cmax routes) while warp 0 builds the table.
__device__ __noinline__ void wp32_fst(const u32 *bm, const u32 *w13,
                                      const unsigned char *s13, const u16 *x,
                                      int M, unsigned char *info, u32 st0,
                                      u32 b0, int item, int nrb1, int ns,
                                      int stage, int wb, int sb, int srg,
                                      int rgs, int xp, int cmax) {
  const int lane = threadIdx.x & 31;
  const u32 bml = bm[lane];
  const int c = __popc(bml);
  const int tile0 = item / nrb1, rb0 = item - tile0 * nrb1;

  int key = c > 0 ? (c << 5) | (31 - lane) : -1;
  int p0 = 0, mx = -1;
#pragma unroll 1
  for (int k = 0; k <= tile0; ++k) {
    mx = __reduce_max_sync(0xffffffffu, key);
    if (mx < 0)
      break;
    if (k < tile0) {
      p0 += mx >> 5;
      if (lane == 31 - (mx & 31))
        key = -1;
    }
  }
  if (mx < 0 || (mx >> 5) > cmax)
    return;
  const int e0 = 31 - (mx & 31);
  const u32 bme = __shfl_sync(0xffffffffu, bml, e0);
  const int n = __popc(bme);
  const int r = (lane < M && ((bme >> lane) & 1u))
                    ? __popc(bme & ((1u << lane) - 1u))
                    : -1;
  const u32 xbytes = n * 512;
  const u64 polw = policy_evict_first(), polx = policy_evict_last();
  const unsigned char *wsrc =
      reinterpret_cast<const unsigned char *>(w13 + (size_t)e0 * (8192 * 512)) +
      (size_t)rb0 * rgs * 2048;
  const unsigned char *ssrc =
      s13 + (size_t)e0 * (8192 * srg) + (size_t)rb0 * rgs * srg;

#pragma unroll 1
  for (int st = 0; st < ns; ++st) {
    const u32 full = b0 + st * 8;
    if (lane == 0) {
      int4 *fi = reinterpret_cast<int4 *>(info + st * 48);
      fi[0] = make_int4(item, 1, tile0, rb0);
      fi[1] = make_int4(0, st, 0, n);
      fi[2] = make_int4(p0, e0, 0, 0);
      mbar_arrive_tx(full, wb + sb + xbytes);
      bulk_g2s(st0 + st * stage, wsrc + (size_t)st * 512 * 2048, rgs * 2048,
               full, polw);
      bulk_g2s(st0 + st * stage + wb, ssrc + (size_t)st * 512 * srg, rgs * srg,
               full, polw);
    }
    __syncwarp();
    if (r >= 0)
      bulk_g2s(st0 + st * stage + wb + sb + r * xp,
               x + (size_t)lane * 4096 + st * 256, 512, full, polx);
  }
  __syncwarp();
}
