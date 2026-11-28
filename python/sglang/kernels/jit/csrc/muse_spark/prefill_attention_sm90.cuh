#pragma once
// Muse Spark prefill attention (sm_90a) on the FP8 e4m3 paged KV cache.

#include <sgl_kernel/runtime.cuh>

#include "sm90_common.cuh"

namespace sglang {
using tvm::ffi::TensorView;
using Scores = float[64];
using Acc = float[36];

#define DEV __device__ __forceinline__
// Head dim, Q / KV heads, Q per KV head, keys per tile, consumer warpgroups, stages.
constexpr int D = 64, HQ = 16, HKV = 2, GQ = 8, BN = 128, NWG = 3, NST = 6;
// Tokens / Q rows per m-block, K and K + V^T tile bytes, descriptor step per stage.
constexpr int TOK = 8 * NWG, ROWS = 64 * NWG, KT = BN * D, TILE = 2 * KT, KSTEP = KT >> 4;
// Max m-blocks, max grid, units per tile, floats / float4s per partial.
constexpr int MAXM = 4096, MAXG = 160, W_TILE = 2, PART_F = 36, PART_V = 9;
constexpr float NEG_INF = -INFINITY;

struct Params {
  const u8 *q, *kc, *vc;
  const int *page_table, *seqlen_k, *cu_q;
  const float* v_scale;
  bf16_t* o;
  u8* tiles;
  float* part;
  int* counter;
  int batch, pt_stride, window, ws_blocks, n_qblocks, w_mb;
  float scale_log2;
};

struct __align__(1024) Smem {
  u8 k[NST][KT], vt[NST][KT], q[2][ROWS * D];
  u64 full[NST], kempty[NST], vempty[NST], qfull[2], qempty[2];
  int task[2], claimed[2], wsum[16], flag[NWG], starts[MAXG + 1], prefix[MAXM + 1];
};

template <class T> DEV T uni(T x) { return __reduce_max_sync(~0u, x); }
DEV void bulk_g2s(const void* dst, const void* src, u32 bytes, const void* bar) {
  asm("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
      ::"r"(saddr(dst)), "l"(src), "r"(bytes), "r"(saddr(bar)) : "memory");
}
DEV void bar_sync(int id) { asm("bar.sync %0, 128;" ::"r"(id) : "memory"); }
DEV u32 lds32(u32 addr) {
  u32 v;
  asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(addr) : "memory");
  return v;
}
DEV void sts32(u32 addr, u32 v) { asm("st.shared.b32 [%0], %1;" ::"r"(addr), "r"(v) : "memory"); }
DEV float ex2(float x) {
  float y;
  asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
DEV u32 pack4(float a, float b, float c, float d) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
  return lo | u32(hi) << 16;
}
template <int N> DEV void zero(float (&x)[N]) {
  for (int i = 0; i < N; ++i) x[i] = 0;
}
__device__ __noinline__ void never_called(int* p) { p[0] = 1; }
DEV void wgmma_qk(Scores& d, u64 da, u64 db, u32 acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {"
    R10() R10(1) R10(2) R10(3) R10(4) R10(5) "%60, %61, %62, %63}, %64, %65, p, 1, 1;\n}\n"
    : D16(0), D16(16), D16(32), D16(48) : "l"(da), "l"(db), "r"(acc));
}
DEV void wgmma_pv64(float* d, u32* a, u64 db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {"
    R10() R10(1) R10(2) "%30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
    : D16(0), D16(16) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
DEV u32 chunk_offset(int r, int c) { return r * 64 + ((c ^ ((r >> 1) & 3)) << 4); }
DEV int base_block(const Params& p, int L, int qlen) { return p.window > 0 ? max(0, L - qlen - p.window + 1) / BN : 0; }

// Block per (request, KV head, tile): gathers 128 keys into a swizzled K tile and a V^T tile.
__global__ void __launch_bounds__(128) prep_kernel(const __grid_constant__ Params p) {
  __shared__ __align__(1024) u8 scratch[TILE];
  int tid = threadIdx.x, i = blockIdx.x % p.ws_blocks, bh = blockIdx.x / p.ws_blocks, h = bh % HKV, b = bh / HKV;
  int L = __ldg(p.seqlen_k + b), blk = base_block(p, L, __ldg(p.cu_q + b + 1) - __ldg(p.cu_q + b)) + i;
  device::PDLTriggerSecondary<true>();
  if (blk * BN >= L) return;
  auto dst = p.tiles + (int64_t(bh) * p.ws_blocks + i) * TILE;
  u32 stg = saddr(scratch), vt = stg + KT;
  int c = tid & 3;
  uint4 kr[4] = {}, vr[4] = {};
  for (int k = 0; k < 4; ++k) {
    int kp = blk * BN + (tid >> 2) + 32 * k;
    if (kp < L) {
      int64_t off = int64_t(__ldg(p.page_table + int64_t(b) * p.pt_stride + kp)) * (HKV * D) + h * D + c * 16;
      kr[k] = __ldg((uint4*)(p.kc + off));
      vr[k] = __ldg((uint4*)(p.vc + off));
    }
  }
  for (int k = 0; k < 4; ++k) {
    u32 at = chunk_offset((tid >> 2) + 32 * k, c);
    *(uint4*)(dst + at) = kr[k];
    *(uint4*)(scratch + at) = vr[k];
  }
  __syncthreads();
  // Transpose the V tile at stg into vt.
  int w = tid >> 5, t = tid & 3, u0 = (tid >> 2) & 1, u1 = (tid >> 3) & 1, u2 = (tid >> 4) & 1;
  u32 rbase = stg + (16 * u2 + 2 * t) * 64 + ((w ^ t) << 4) + 8 * u1 + 4 * u0;
  u32 rd_even = rbase + 64 * u2, rd_odd = rbase + 64 * (1 - u2);
  int rot = 2 * u2 + u1;
  u32 wbase = vt + 2048 * w + 1024 * u1 + 128 * u2 + 64 * u0 + 4 * t;
  int f0 = rot, f1 = (rot + 1) & 3, f2 = (rot + 2) & 3, f3 = (rot + 3) & 3;
  u32 wr0 = wbase + 16 * f0, wr1 = wbase + 16 * f1, wr2 = wbase + 16 * f2, wr3 = wbase + 16 * f3;
  u32 o0 = u2 ? 4 : 0, o1 = u2 ? 0 : 4, sel0 = (o0 + f0) | ((o1 + f0) << 4) | ((o0 + f1) << 8) | ((o1 + f1) << 12);
  u32 sel1 = (o0 + f2) | ((o1 + f2) << 4) | ((o0 + f3) << 8) | ((o1 + f3) << 12);
  for (int kb = 0; kb < 4; ++kb) {
    u32 w0 = lds32(rd_even + 2048 * kb), w1 = lds32(rd_odd + 2048 * kb);
    u32 w2 = lds32(rd_even + 2048 * kb + 512), w3 = lds32(rd_odd + 2048 * kb + 512);
    u32 x0 = __byte_perm(w0, w1, sel0), x1 = __byte_perm(w0, w1, sel1);
    u32 y0 = __byte_perm(w2, w3, sel0), y1 = __byte_perm(w2, w3, sel1);
    sts32(wr0 + 256 * kb, __byte_perm(x0, y0, 0x5410));
    sts32(wr1 + 256 * kb, __byte_perm(x0, y0, 0x7632));
    sts32(wr2 + 256 * kb, __byte_perm(x1, y1, 0x5410));
    sts32(wr3 + 256 * kb, __byte_perm(x1, y1, 0x7632));
  }
  __syncthreads();
  for (int i2 = 0; i2 < 4; ++i2) {
    int o = tid * 16 + 2048 * i2;
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(vt + o) : "memory");
    *(uint4*)(dst + KT + o) = v;
  }
}
struct MBlock {
  int b, kvh, q0, t0, ntok, qmin, lo, hi, base;
};
// M-block: TOK tokens of a (request, KV head); key tiles [lo, hi), newest first.
DEV MBlock decode_mblock(const Params& p, int b, int kvh, int qb) {
  MBlock m;
  m.b = b;
  m.kvh = kvh;
  m.q0 = __ldg(p.cu_q + b);
  int qlen = __ldg(p.cu_q + b + 1) - m.q0, L = __ldg(p.seqlen_k + b);
  m.t0 = qb * TOK;
  m.ntok = min(max(qlen - m.t0, 0), TOK);
  m.qmin = L - qlen + m.t0;
  m.base = base_block(p, L, qlen);
  m.hi = m.lo = 0;
  if (m.ntok > 0) {
    m.hi = (m.qmin + m.ntok - 1) / BN + 1;
    m.lo = base_block(p, m.qmin + 1, 1);
  }
  return m;
}
// Online-softmax state of a thread's two rows: running maxima, rescale factors, any-rescale flag.
struct RowState {
  float mA = NEG_INF, mB = NEG_INF, alA = 1, alB = 1;
  bool resc = false;
};
struct Limits {
  int qA, loA, causal_from, window_to;
};
// Keeps keys in [loA, qA] for row A; row B (the next token) has one more.
DEV void mask_tile(Scores& s, int nb, Limits lim) {
  u32 spanA = lim.qA - lim.loA;
  for (int j = 0; j < 16; ++j) {
    int k0 = nb * BN + 2 * (threadIdx.x & 3) + 8 * j;
    if (u32(k0 - lim.loA) > spanA) s[4 * j] = NEG_INF;
    if (u32(k0 + 1 - lim.loA) > spanA) s[4 * j + 1] = NEG_INF;
    if (u32(k0 - lim.loA - 1) > spanA) s[4 * j + 2] = NEG_INF;
    if (u32(k0 - lim.loA) > spanA) s[4 * j + 3] = NEG_INF;
  }
}
// New row maxima over this tile (GUARD: masked keys excluded).
template <bool GUARD>
DEV void row_max(Scores& s, RowState st, float c, float& nA, float& nB, float& oA, float& oB) {
  float m[8];
  memcpy(m, s, sizeof(m));
  for (int i = 8; i < 64; ++i) m[i & 7] = fmaxf(m[i & 7], s[i]);
  float mA = fmaxf(fmaxf(m[0], m[1]), fmaxf(m[4], m[5])), mB = fmaxf(fmaxf(m[2], m[3]), fmaxf(m[6], m[7]));
  for (int d = 1; d < 4; d *= 2) {
    mA = fmaxf(mA, __shfl_xor_sync(~0u, mA, d));
    mB = fmaxf(mB, __shfl_xor_sync(~0u, mB, d));
  }
  nA = fmaxf(st.mA, mA);
  nB = fmaxf(st.mB, mB);
  oA = 8 - nA * c;
  oB = 8 - nB * c;
  if (GUARD && nA == NEG_INF) oA = 0;
  if (GUARD && nB == NEG_INF) oB = 0;
}
// Rescale factors 2^(c * (old - new max)); skips the O rescale if no row's max moved.
template <bool GUARD>
DEV void row_alpha(RowState& st, float c, float nA, float nB) {
  st.resc = __any_sync(~0u, nA != st.mA || nB != st.mB);
  if (st.resc) {
    st.alA = GUARD && nA == st.mA ? 1.f : ex2((st.mA - nA) * c);
    st.alB = GUARD && nB == st.mB ? 1.f : ex2((st.mB - nB) * c);
  }
  st.mA = nA;
  st.mB = nB;
}
template <bool GUARD>
// p = 2^(c * (s - row max) + 8); the 2^8 bias cancels in the final divide.
DEV void softmax_tile(Scores& s, float (&r)[4], RowState& st, float c) {
  float nA, nB, oA, oB;
  row_max<GUARD>(s, st, c, nA, nB, oA, oB);
  row_alpha<GUARD>(st, c, nA, nB);
  float off[2] = {oA, oB};
  for (int i = 0; i < 64; ++i) s[i] = ex2(fmaf(s[i], c, off[(i >> 1) & 1]));
  for (int i = 0; i < 4 && st.resc; ++i) r[i] *= i < 2 ? st.alA : st.alB;
  for (int i = 0; i < 64; ++i) r[i & 3] += s[i];
}
DEV void pack_tile(Scores& s, u32 (&P)[16]) {
  for (int i = 0; i < 16; ++i) {
    int x = 8 * (i >> 1) + 2 * (i & 1);
    P[i] = pack4(s[x], s[x + 1], s[x + 4], s[x + 5]);
  }
}
constexpr u32 HI_SW64 = (512 >> 4) | (2 << 30), HI_PLAIN = 1024 >> 4;
DEV u64 desc64(u32 lo, u32 hi) { return (u64(hi) << 32) | lo; }
DEV u32 desc_lo(u32 addr, int mode) { return ((addr & 0x3FFFF) >> 4) | (mode << 16); }
DEV void issue_qk(Scores& s, u32 qlo, u32 klo) {
  wgmma_qk(s, desc64(qlo, HI_SW64), desc64(klo, HI_SW64), 0);
  wgmma_qk(s, desc64(qlo + 2, HI_SW64), desc64(klo + 2, HI_SW64), 1);
}
DEV void issue_pv(Acc& o, u32 (&P)[16], u32 vlo) {
  for (int kb = 0; kb < 4; ++kb) wgmma_pv64(o, P + 4 * kb, desc64(vlo + 16 * kb, HI_PLAIN));
}
DEV void rescale_o(Acc& o, RowState st) {
  for (int i = 0; i < 32 && st.resc; ++i) o[i] *= i & 2 ? st.alB : st.alA;
}
DEV void final_rowsum(Acc& o, float (&r)[4]) {
  for (int i = 0; i < 2; ++i) {
    float l = r[2 * i] + r[2 * i + 1];
    for (int d = 1; d < 4; d *= 2) l += __shfl_xor_sync(~0u, l, d);
    o[32 + 2 * i] = l;
  }
}
// Consumer cursor over the NST K / V stages (stage index, mbarrier phase).
struct Ring {
  int stage = 0;
  u32 phase = 0;
  DEV void advance() {
    if (++stage == NST) {
      stage = 0;
      phase ^= 1;
    }
  }
};
DEV int prev_stage(int stage) { return (stage ? stage : NST) - 1; }
// Each step: tile j's QK with tile j - 1's PV, then mask, exp and pack tile j.
#define STEPS(UD, MASK, END) \
  for (; j < END; ++j) { \
    int nb = m.hi - 1 - j, ks = ring.stage, vs = prev_stage(ks), lane = threadIdx.x & 31; \
    u32 klo = UD ? kd : klo0 + ks * KSTEP, vlo = UD ? vd : vlo0 + vs * KSTEP; \
    if (UD) { \
      kd = kd == klo0 + (NST - 1) * KSTEP ? klo0 : kd + KSTEP; \
      vd = vd == vlo0 + (NST - 1) * KSTEP ? vlo0 : vd + KSTEP; \
    } \
    mbar_wait(&sm.full[ks], ring.phase); \
    ring.advance(); \
    wg_fence(); \
    issue_qk(s, qlo, klo); \
    wg_commit(); \
    issue_pv(o, P, vlo); \
    wg_commit(); \
    wg_wait<1>(); \
    if (lane == 0) mbar_arrive(&sm.kempty[ks]); \
    if (MASK) mask_tile(s, nb, lim); \
    softmax_tile<MASK>(s, r, st, c); \
    if (__float_as_uint(c) == 0) never_called(p.counter); \
    wg_wait<0>(); \
    fence_regs(o); \
    for (u32& x : P) asm volatile("" : "+r"(x)::"memory"); \
    if (lane == 0) mbar_arrive(&sm.vempty[vs]); \
    rescale_o(o, st); \
    pack_tile(s, P); \
  }
// Masked causal edge, unmasked interior, masked window edge.
#define RUN_LOOP(UD) \
  int e1 = __reduce_min_sync(~0u, min(j1, m.hi - lim.causal_from)); \
  int e2 = __reduce_min_sync(~0u, min(j1, m.hi - 1 - lim.window_to)), j = j0 + 1; \
  STEPS(UD, true, e1) \
  STEPS(UD, false, e2) \
  STEPS(UD, true, j1)
DEV void run_loop(Smem& sm, Params p, MBlock m, int j0, int j1, Ring& ring, u32 qlo, u32 klo0, u32 vlo0, float c,
                  Scores& s, Acc& o, float (&r)[4], u32 (&P)[16], RowState& st, Limits lim) {
  u32 kd, vd;
  RUN_LOOP(false)
}
DEV MBlock uniform_mblock(MBlock m) {
  m.qmin = uni(m.qmin);
  m.ntok = uni(m.ntok);
  m.hi = uni(m.hi);
  return m;
}
// Warp-uniform state, then wait for the first K tile.
#define FIRST_TILE \
  ring.stage = uni(ring.stage); \
  qaddr = uni(qaddr); \
  ring.phase = uni(ring.phase); \
  int qA = m.qmin + tokA, win = p.window > 0, wend = m.qmin + m.ntok - p.window; \
  Limits lim{qA, win ? qA - p.window + 1 : -(1 << 30), (m.qmin + 1) / BN, win && wend > 0 ? (wend - 1) / BN : -1}; \
  Scores s; \
  u32 qlo = desc_lo(qaddr, 1), klo0 = uni(desc_lo(saddr(sm.k[0]), 1)), vlo0 = uni(desc_lo(saddr(sm.vt[0]), 8)); \
  int nb = m.hi - 1 - j0, ks = ring.stage; \
  mbar_wait(&sm.full[ks], ring.phase); \
  ring.advance();
// The first tile's QK alone, then its mask and softmax.
#define FIRST_QK \
  wg_fence(); \
  issue_qk(s, qlo, klo0 + ks * KSTEP); \
  wg_commit(); \
  wg_wait<0>(); \
  fence_regs(s); \
  if (lane == 0) mbar_arrive(&sm.kempty[ks]);
#define FIRST_SOFTMAX \
  if (nb >= lim.causal_from || nb <= lim.window_to) mask_tile(s, nb, lim); \
  softmax_tile<true>(s, r, st, c);
// Drain the last tile's PV, release its V stage.
DEV void last_pv(Smem& sm, Acc& o, u32 (&P)[16], float (&r)[4], u32 vlo, int stage) {
  wg_fence();
  issue_pv(o, P, vlo);
  wg_commit();
  wg_wait<0>();
  final_rowsum(o, r);
  if (threadIdx.x % 32 == 0) mbar_arrive(&sm.vempty[stage]);
}
DEV void run_blocks(Smem& sm, const Params& p, MBlock m0, int j0, int j1, Ring& ring, u32 qaddr, float c, Acc& o,
                    RowState& st, int tokA) {
  u32 P[16], lane = threadIdx.x & 31;
  MBlock m = uniform_mblock(m0);
  j0 = uni(j0);
  j1 = uni(j1);
  float r[4] = {};
  FIRST_TILE
  FIRST_QK
  FIRST_SOFTMAX
  rescale_o(o, st);
  pack_tile(s, P);
  u32 kd = klo0 + ring.stage * KSTEP, vd = vlo0 + prev_stage(ring.stage) * KSTEP;
  RUN_LOOP(true)
  last_pv(sm, o, P, r, vd, prev_stage(ring.stage));
}
// Consumer loop over an m-block's key tiles, newest first: QK^T wgmma, online softmax, P V wgmma; Epi
// writes or hands off the normalized output. Returns the next m-block's ring position.
template <class Epi>
DEV int run_blocks_q(Smem& sm, const Params& p, const MBlock& m0, Ring& ring, u32 qaddr, float c, Acc& o,
                     u32 (&P)[16], float (&r)[4], RowState& st, int tokA, bool pend, int vlast, Epi epi) {
  int lane = threadIdx.x & 31, j0 = 0, j1 = uni(m0.hi - m0.lo);
  MBlock m = uniform_mblock(m0);
  FIRST_TILE
  // The previous m-block's last PV overlaps this first QK.
  if (pend) {
    wg_fence();
    issue_qk(s, qlo, klo0 + ks * KSTEP);
    wg_commit();
    issue_pv(o, P, vlo0 + vlast * KSTEP);
    wg_commit();
    wg_wait<0>();
    if (lane == 0) {
      mbar_arrive(&sm.kempty[ks]);
      mbar_arrive(&sm.vempty[vlast]);
    }
    final_rowsum(o, r);
    epi();
    zero(o);
  } else {
    FIRST_QK
  }
  zero(r);
  FIRST_SOFTMAX
  pack_tile(s, P);
  run_loop(sm, p, m, j0, j1, ring, qlo, klo0, vlo0, c, s, o, r, P, st, lim);
  return prev_stage(ring.stage);
}
// Divides by the row sum, applies v_scale, stores BF16 for tokens tokA, tokA + 1.
DEV void write_rows(Params p, MBlock m, int tokA, Acc& o, float vs) {
  int g = (threadIdx.x & 31) >> 2, t4 = threadIdx.x & 3;
  for (int half = 0; half < 2; ++half) {
    int tok = tokA + half;
    if (tok >= m.ntok) continue;
    float inv = o[32 + 2 * half] > 0 ? __fdividef(vs, o[32 + 2 * half]) : 0;
    auto dst = p.o + (int64_t(m.q0 + m.t0 + tok) * HQ + m.kvh * GQ + g) * D + 2 * t4;
    for (int j = 0; j < 8; ++j)
      *(bf16x2_t*)(dst + 8 * j) = __floats2bfloat162_rn(o[4 * j + 2 * half] * inv, o[4 * j + 2 * half + 1] * inv);
  }
}
// Empty barriers: an arrival per consumer warp. qfull: 128 cp.async + thread 0.
DEV Smem& smem_init() {
  extern __shared__ __align__(1024) u8 smem_raw[];
  Smem& sm = *(Smem*)smem_raw;
  if (threadIdx.x == 0) {
    for (int s = 0; s < NST; ++s) {
      mbar_init(&sm.full[s], 1);
      mbar_init(&sm.kempty[s], 4 * NWG);
      mbar_init(&sm.vempty[s], 4 * NWG);
    }
    for (int s = 0; s < 2; ++s) {
      mbar_init(&sm.qfull[s], 129);
      mbar_init(&sm.qempty[s], 4 * NWG);
    }
    ASM("fence.mbarrier_init.release.cluster;");
  }
  ASM("fence.proxy.async.shared::cta;");
  return sm;
}
// Producer warps cp.async Q (zeros past ntok); thread 0 bulk-copies tiles [j0, j1).
DEV void produce_piece(Params p, Smem& sm, MBlock m, int j0, int j1, Ring& ring, u32& npiece, int task_tag) {
  int tid = threadIdx.x & 127, slot = npiece & 1;
  mbar_wait(saddr(&sm.qempty[slot]), ((npiece >> 1) & 1) ^ 1);
  ++npiece;
  u32 qs = saddr(sm.q[slot]);
#pragma unroll 1
  for (int i = 0; i < ROWS * 4 / 128; ++i) {
    int c = tid + 128 * i, r = c >> 2, ch = c & 3, tok = r >> 3, h = r & 7, ok = tok < m.ntok;
    auto src = p.q + (int64_t(m.q0 + m.t0 + (ok ? tok : 0)) * HQ + m.kvh * GQ + h) * D + ch * 16;
    asm("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(qs + chunk_offset(r, ch)), "l"(src), "r"(ok ? 16 : 0) : "memory");
  }
  asm("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(saddr(&sm.qfull[slot])) : "memory");
  if (tid == 0) {
    sm.task[slot] = task_tag;
    mbar_arrive(&sm.qfull[slot]);
    auto tiles = p.tiles + int64_t(m.b * HKV + m.kvh) * p.ws_blocks * TILE;
    for (int j = j0; j < j1; ++j) {
      auto src = tiles + int64_t(m.hi - 1 - j - m.base) * TILE;
      int s = ring.stage;
      mbar_wait(&sm.kempty[s], ring.phase ^ 1);
      mbar_wait(&sm.vempty[s], ring.phase ^ 1);
      mbar_expect_tx(&sm.full[s], TILE);
      bulk_g2s(sm.k[s], src, KT, &sm.full[s]);
      bulk_g2s(sm.vt[s], src + KT, KT, &sm.full[s]);
      ring.advance();
    }
  }
}
DEV MBlock decode_task(const Params& p, int task) {
  return decode_mblock(p, (task / HKV) % p.batch, task % HKV, p.n_qblocks - 1 - task / (HKV * p.batch));
}

// Warps 0-3 claim m-blocks off a global counter and load Q and tiles; 3 warpgroups consume.
__global__ void __launch_bounds__(512, 1) attn_queue_kernel(const __grid_constant__ Params p, int num_tasks) {
  Smem& sm = smem_init();
  __syncthreads();
  device::PDLWaitPrimary<true>();
  int warp = threadIdx.x >> 5;
  if (warp < 4) {
    ASM("setmaxnreg.dec.sync.aligned.u32 32;");
    int tid = threadIdx.x;
    u32 npiece = 0;
    Ring ring;
    for (int k = 0;; ++k) {
      if (tid == 0) sm.claimed[k & 1] = atomicAdd(p.counter, 1);
      bar_sync(9);
      int task = sm.claimed[k & 1];
      if (task >= num_tasks) break;
      MBlock m = decode_task(p, task);
      if (m.hi > m.lo) produce_piece(p, sm, m, 0, m.hi - m.lo, ring, npiece, task);
    }
    int slot = npiece & 1;
    mbar_wait(&sm.qempty[slot], ((npiece >> 1) & 1) ^ 1);
    if (tid == 0) sm.task[slot] = -1;
    mbar_arrive(&sm.qfull[slot]);
    if (tid) return;
    mbar_arrive(&sm.qfull[slot]);
    if (atomicAdd(p.counter + 1, 1) == gridDim.x - 1) {
      p.counter[0] = 0;
      p.counter[1] = 0;
    }
    return;
  }
  ASM("setmaxnreg.inc.sync.aligned.u32 160;");
  int wg = warp / 4 - 1, lane = threadIdx.x & 31, tokA = 8 * wg + 2 * (warp & 3);
  float vsc = __ldg(p.v_scale);
  u32 npiece = 0, P[16];
  Ring ring;
  Acc o = {};
  float r[4];
  bool pend = false;
  MBlock mp{};
  int slotp = 0, vlast = 0;
  auto epi = [&] {
    write_rows(p, mp, tokA, o, vsc);
    __syncwarp();
    if (lane == 0) mbar_arrive(&sm.qempty[slotp]);
  };
  while (true) {
    int slot = npiece & 1;
    mbar_wait(&sm.qfull[slot], (npiece++ >> 1) & 1);
    int task = sm.task[slot];
    if (task < 0) break;
    MBlock m = decode_task(p, task);
    RowState st;
    vlast = run_blocks_q(sm, p, m, ring, saddr(sm.q[slot]) + 4096 * wg, p.scale_log2, o, P, r, st, tokA, pend, vlast,
                         epi);
    pend = true;
    mp = m;
    slotp = slot;
  }
  if (pend) {
    last_pv(sm, o, P, r, uni(desc_lo(saddr(sm.vt[0]), 8)) + vlast * KSTEP, vlast);
    epi();
  }
}
DEV int mblock_tiles(const Params& p, int mb, MBlock& m) {
  int qb = mb % p.n_qblocks, bh = mb / p.n_qblocks;
  m = decode_mblock(p, bh / HKV, bh % HKV, qb);
  return m.hi - m.lo;
}
DEV int units_of(int tiles, int w_mb) { return tiles > 0 ? w_mb + W_TILE * tiles : 0; }
// Inclusive prefix sum of x over lanes [0, n).
DEV int scan(int x, int n) {
  for (int d = 1; d < n; d <<= 1) {
    int y = __shfl_up_sync(~0u, x, d);
    if ((threadIdx.x & 31) >= d) x += y;
  }
  return x;
}
// prefix[mb]: units before m-block mb; starts[c]: first unit of block c.
DEV void build_prefix(const Params& p, Smem& sm, int M) {
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, per = (M + blockDim.x - 1) / blockDim.x;
  int lo = min(M, tid * per), hi = min(M, lo + per), sum = 0;
  MBlock m;
  for (int mb = lo; mb < hi; ++mb) sum += units_of(mblock_tiles(p, mb, m), p.w_mb);
  int x = scan(sum, 32);
  if (lane == 31) sm.wsum[warp] = x;
  __syncthreads();
  if (warp == 0) {
    int w = scan(lane < 16 ? sm.wsum[lane] : 0, 16);
    if (lane < 16) sm.wsum[lane] = w;
  }
  __syncthreads();
  int excl = (warp > 0 ? sm.wsum[warp - 1] : 0) + x - sum;
  for (int mb = lo; mb < hi; ++mb) {
    sm.prefix[mb] = excl;
    excl += units_of(mblock_tiles(p, mb, m), p.w_mb);
  }
  if (tid == 0) sm.prefix[M] = sm.wsum[15];
  __syncthreads();
  int64_t n = sm.prefix[M];
  for (int c = tid; c <= int(gridDim.x); c += blockDim.x) sm.starts[c] = int(n * c / gridDim.x);
}
// The last i in [0, n) with a[i] <= u, for ascending a.
DEV int last_le(int* a, int n, int u) {
  int lo = 0, hi = n;
  while (hi - lo > 1) {
    int mid = (lo + hi) >> 1;
    (a[mid] <= u ? lo : hi) = mid;
  }
  return lo;
}
// Stream-K split: units [starts[c], starts[c + 1]) belong to CTA c.
struct Range {
  int* starts;
  int g, w_mb;
  DEV int cta_of(int u) { return last_le(starts, g, u); }
  DEV void piece(int c, int a, int t, int& j0, int& j1) {
    j0 = max(0, (starts[c] - a - w_mb + 1) >> 1);
    j1 = min(t, (starts[c + 1] - a - w_mb + 1) >> 1);
  }
};
// This CTA's tiles [j0, j1) of m-block mb (t tiles, starting at unit a).
#define PIECE \
  int a = sm.prefix[mb]; \
  MBlock m; \
  int t = mblock_tiles(p, mb, m), j0, j1; \
  rg.piece(blockIdx.x, a, t, j0, j1);
DEV float4* part_ptr(Params p, int cta, int slotp, int wg) {
  return (float4*)(p.part + (int64_t(cta * 2 + slotp) * NWG + wg) * 128 * PART_F) + (threadIdx.x & 127);
}
DEV void merge_pieces(Params p, Range rg, int a, int t, int wg, float c, Acc& o) {
  int cur = rg.cta_of(a + rg.w_mb), c_last = rg.cta_of(a + rg.w_mb + W_TILE * (t - 1)), j0, j1;
  float MA = NEG_INF, MB = NEG_INF, lA = 0, lB = 0;
  zero(o);
  float4 nxt[PART_V];
  rg.piece(cur, a, t, j0, j1);
  auto load_piece = [&] {
    auto src = part_ptr(p, cur, j0 > 0 ? 0 : 1, wg);
    for (int i = 0; i < PART_V; ++i) nxt[i] = __ldcg(src + 128 * i);
  };
  load_piece();
  while (cur <= c_last) {
    float4 v[PART_V];
    memcpy(v, nxt, sizeof(v));
    while (++cur <= c_last) {
      rg.piece(cur, a, t, j0, j1);
      if (j0 >= j1) continue;
      load_piece();
      break;
    }
    float pl_A = v[8].x, pl_B = v[8].y, pm_A = v[8].z, pm_B = v[8].w, nA = fmaxf(MA, pm_A), nB = fmaxf(MB, pm_B);
    float aOld = MA == NEG_INF ? 0 : ex2((MA - nA) * c), bOld = MB == NEG_INF ? 0 : ex2((MB - nB) * c);
    float aNew = pm_A == NEG_INF ? 0 : ex2((pm_A - nA) * c) * pl_A;
    float bNew = pm_B == NEG_INF ? 0 : ex2((pm_B - nB) * c) * pl_B;
    for (int i = 0; i < 32; ++i) o[i] = fmaf(((float*)v)[i], i & 2 ? bNew : aNew, o[i] * (i & 2 ? bOld : aOld));
    lA = fmaf(lA, aOld, aNew);
    lB = fmaf(lB, bOld, bNew);
    MA = nA;
    MB = nB;
  }
  o[32] = lA;
  o[34] = lB;
}
// Stores this piece; true in the last piece to finish (it merges).
DEV bool finish_partial(Params p, Smem& sm, Range rg, int mb, int a, int t, int j0, int wg, Acc& o,
                        RowState st) {
  auto dst = part_ptr(p, blockIdx.x, j0 > 0 ? 0 : 1, wg);
  float4 v[PART_V];
  float inv[2] = {o[32] > 0 ? __fdividef(1, o[32]) : 0, o[34] > 0 ? __fdividef(1, o[34]) : 0};
  for (int i = 0; i < 32; ++i) ((float*)v)[i] = o[i] * inv[(i >> 1) & 1];
  v[8] = make_float4(o[32], o[34], st.mA, st.mB);
  for (int i = 0; i < PART_V; ++i) dst[128 * i] = v[i];
  bar_sync(1 + wg);
  if ((threadIdx.x & 127) == 0) {
    int c_first = rg.cta_of(a + rg.w_mb), c_last = rg.cta_of(a + rg.w_mb + W_TILE * (t - 1)), pieces = 0;
    for (int x0, x1; c_first <= c_last; ++c_first) {
      rg.piece(c_first, a, t, x0, x1);
      pieces += x0 < x1;
    }
    int* cnt = p.counter + mb * NWG + wg, old;
    asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt) : "memory");
    bool last = old == pieces - 1;
    if (last) *cnt = 0;
    sm.flag[wg] = last;
  }
  bar_sync(1 + wg);
  return sm.flag[wg];
}
DEV void piece_epilogue(const Params& p, Smem& sm, int mb, int wg, int tokA, Acc& o, RowState st) {
  Range rg{sm.starts, gridDim.x, p.w_mb};
  PIECE
  if (j0 == 0 && j1 == t) {
    write_rows(p, m, tokA, o, __ldg(p.v_scale));
  } else if (finish_partial(p, sm, rg, mb, a, t, j0, wg, o, st)) {
    merge_pieces(p, rg, a, t, wg, p.scale_log2, o);
    write_rows(p, m, tokA, o, __ldg(p.v_scale));
  }
}

// Stream-K: each block runs an equal span of cost units; m-blocks cut by a boundary are merged.
__global__ void __launch_bounds__(512, 1) attn_sk_kernel(const __grid_constant__ Params p, int M) {
  Smem& sm = smem_init();
  build_prefix(p, sm, M);
  __syncthreads();
  device::PDLWaitPrimary<true>();
  Range rg{sm.starts, gridDim.x, p.w_mb};
  int s1 = sm.starts[blockIdx.x + 1], mb_first = last_le(sm.prefix, M, sm.starts[blockIdx.x]), warp = threadIdx.x >> 5;
  if (warp < 4) {
    ASM("setmaxnreg.dec.sync.aligned.u32 32;");
    u32 npiece = 0;
    Ring ring;
    for (int mb = mb_first; mb < M && sm.prefix[mb] < s1; ++mb) {
      PIECE
      if (j0 < j1) produce_piece(p, sm, m, j0, j1, ring, npiece, mb);
    }
    return;
  }
  ASM("setmaxnreg.inc.sync.aligned.u32 160;");
  int wg = warp / 4 - 1, lane = threadIdx.x & 31, tokA = 8 * wg + 2 * (warp & 3);
  u32 npiece = 0;
  Ring ring;
  for (int mb = mb_first; mb < M && sm.prefix[mb] < s1; ++mb) {
    PIECE
    if (j0 >= j1) continue;
    int slot = npiece & 1;
    mbar_wait(&sm.qfull[slot], (npiece++ >> 1) & 1);
    Acc o = {};
    RowState st;
    run_blocks(sm, p, m, j0, j1, ring, saddr(sm.q[slot]) + 4096 * wg, p.scale_log2, o, st, tokA);
    piece_epilogue(p, sm, mb, wg, tokA, o, st);
    __syncwarp();
    if (lane == 0) mbar_arrive(&sm.qempty[slot]);
  }
}
struct Ptr {
  TensorView t;
  template <class T> operator T*() { return (T*)t.data_ptr(); }
};

#undef DEV

inline void muse_spark_prefill_attention_sm90(
    TensorView q, TensorView k_cache, TensorView v_cache, TensorView page_table, TensorView cache_seqlens,
    TensorView cu_seqlens_q, TensorView v_scale, TensorView out, TensorView tiles, TensorView part,
    TensorView counter, int64_t window, int64_t ws_blocks, int64_t n_qblocks, double scale_log2, int64_t grid,
    bool stream_k) {
  // The Python wrapper passes contiguous q / KV views and sizes tiles, part, counter.
  host::RuntimeCheck(out.stride(0) == HQ * D && page_table.stride(1) == 1, "prefill attention: unsupported layout");
  int B = cache_seqlens.size(0);
  Params p(
      Ptr{q}, Ptr{k_cache}, Ptr{v_cache}, Ptr{page_table}, Ptr{cache_seqlens}, Ptr{cu_seqlens_q},
      Ptr{v_scale}, Ptr{out}, Ptr{tiles}, Ptr{part}, Ptr{counter},
      B, page_table.stride(0), window, ws_blocks, n_qblocks, 16, scale_log2);
  host::LaunchKernel(B * HKV * p.ws_blocks, 128, q.device())(prep_kernel, p);
  auto kernel = stream_k ? attn_sk_kernel : attn_queue_kernel;
  host::runtime::set_max_dynamic_smem(kernel, sizeof(Smem));
  host::LaunchKernel(grid, 512, q.device(), sizeof(Smem)).enable_pdl()(kernel, p, B * HKV * p.n_qblocks);
}

}
