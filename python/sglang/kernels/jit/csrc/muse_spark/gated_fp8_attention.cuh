// SM90 Muse Spark verify gated attention over paged FP8 KV.
// Softmax formulation adapted from FlashAttention-3 (Copyright (c) 2024, Tri Dao; BSD-3-Clause,
// https://github.com/Dao-AILab/flash-attention).

namespace sglang {

enum : int { kQHeads = GATED_ATTN_Q_HEADS, kKVHeads = GATED_ATTN_KV_HEADS, kGroup = GATED_ATTN_GROUP };
enum : int { kQLen = GATED_ATTN_Q_LEN, kMTiles = GATED_ATTN_M_TILES, kBlockN = GATED_ATTN_BLOCK_N };
enum : int { kPage = GATED_ATTN_PAGE_SIZE, kWindow = GATED_ATTN_WINDOW, kWarps = GATED_ATTN_WARPS };
enum : int { kHeads = GATED_ATTN_HEADS_PER_CTA, kStages = GATED_ATTN_STAGES, kRope = GATED_ATTN_ROPE };
enum : int { kMergeUnroll = GATED_ATTN_MERGE_UNROLL };
#ifndef GATED_ATTN_CS_MAX
#define GATED_ATTN_CS_MAX 0
#endif
#ifndef GATED_ATTN_HEAD_SPLIT
#define GATED_ATTN_HEAD_SPLIT 1
#endif
#ifndef GATED_ATTN_RAGGED
#define GATED_ATTN_RAGGED 0
#endif
#define KV_OF(hg) ((hg) / GATED_ATTN_HEAD_SPLIT)

#if GATED_ATTN_PERSISTENT
#define GATED_ATTN_KERNEL gated_fp8_attention_persistent_kernel
#define GATED_ATTN_THREADS 384
#define NTHR 256
#define MSYNC() asm volatile("bar.sync 1, 256;\n" ::: "memory")
#else
#define GATED_ATTN_KERNEL gated_fp8_attention_split_kernel
#define GATED_ATTN_THREADS NTHR
#endif

#define D 64
// clang-format off
#if GATED_ATTN_TREE
#define PREFIX_LEN(n) (n)
#define TOKEN_DEPTH(tr, j) (__ldg((tr) + (j)) >> 16)
#define ROW_DEPTH(w, e, jr) ((void)(jr), (e) < 2 ? (w).d0 : (w).d1)
#define ROW_SEES(w, e, jr, col) ((void)(jr), ((((e) < 2 ? (w).am0 : (w).am1) >> (col)) & 1) != 0)
#else
#define PREFIX_LEN(n) ((n) - kQLen)
#define TOKEN_DEPTH(tr, j) (j)
#define ROW_DEPTH(w, e, jr) (jr)
#define ROW_SEES(w, e, jr, col) ((col) <= (jr))
#endif
#ifndef NTHR
#define NTHR (kWarps * 32)
#endif
#ifndef MSYNC
#define MSYNC() __syncthreads()
#endif
#define C (kHeads * D)
#define NCH (C / 16)
#define GL (kGroup * kQLen)
static_assert(GL == 64 && kMTiles == 4 && kBlockN == 64, "fixed tiling");
#define UNITS (kHeads * kMTiles)
#define TG (kWarps / UNITS)
#if !GATED_ATTN_PERSISTENT
static_assert(kQLen <= kBlockN && TG <= 2, "window edge");
#endif
#define RALL (kHeads * GL)
#define ROWE ((2 * kQHeads + 2 * kKVHeads) * D)
#define KVROW (kKVHeads * D)
#define DEVI __device__ __forceinline__
#define GWS kMTiles
#define NG (kWarps / GWS)
#define GT (GWS * 32)
#define GBYTES0 (kStages * kBlockN * 64 * 2 + kBlockN * 128 + 2 * kStages * kBlockN * 4)
#define GBYTES ((GBYTES0 + 1023) / 1024 * 1024)
#define NEG_INF __int_as_float(0xff800000)
#define POFF 8.0f
#define MOFF(m) (POFF - (m))

typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
typedef unsigned long long u64;

DEVI u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
DEVI int swz_k(int t, int ch) { return ch ^ ((t / (128 / C)) % NCH); }
DEVI int swz_v(int t, int ch) { return ch ^ (t & 7); }
DEVI void cp_async16(u32 dst, const void* src, int bytes) {
#if GATED_ATTN_KV_POLICY == 128
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes));
#elif GATED_ATTN_KV_POLICY == 1
  asm volatile("{\n.reg .b64 p;\ncreatepolicy.fractional.L2::evict_first.b64 p,1.0;\n"
               "cp.async.cg.shared.global.L2::cache_hint [%0],[%1],16,%2,p;\n}\n" ::"r"(dst), "l"(src), "r"(bytes));
#else
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes));
#endif
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
DEVI void ldsm_x4(u32 a, u32& r0, u32& r1, u32& r2, u32& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
DEVI void ldsm_x4_t(u32 a, u32& r0, u32& r1, u32& r2, u32& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
#define MMA_Q "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
#define MMA_A "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
DEVI void mma_fp8(float* d, const u32* a, u32 b0, u32 b1) { asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 " MMA_Q : MMA_A); }
DEVI void mma_f16(float* d, const u32* a, u32 b0, u32 b1) { asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 " MMA_Q : MMA_A); }
DEVI u32 pack_f16(float lo, float hi) { u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
DEVI u32 pack_bf16(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
DEVI u16 pack_fp8(float lo, float hi) { u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r; }
DEVI u32 fp8x2_to_f16x2(u16 v) { u32 r; asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(v)); return r; }
DEVI float bf_lo(u32 v) { return __uint_as_float(v << 16); }
DEVI float bf_hi(u32 v) { return __uint_as_float(v & 0xffff0000u); }
DEVI float bfr(float f) { return bf_lo(pack_bf16(f, 0.f)); }
DEVI float sigm(float g) { return __fdividef(1.0f, 1.0f + __expf(-g)); }
// clang-format on
DEVI float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

DEVI void norm_rope(float& x0, float& x1, int pos, const float* cos_sin, int lane, float eps) {
  float inv = rsqrtf(warp_sum(__fadd_rn(__fmul_rn(x0, x0), __fmul_rn(x1, x1))) * (1.0f / D) + eps);
  x0 = bfr(x0 * inv), x1 = bfr(x1 * inv);
  if (kRope) {
    const float *cs = cos_sin + (size_t)min(max(pos, 0), GATED_ATTN_CS_MAX) * D + lane, c = __ldg(cs),
                s = __ldg(cs + D / 2);
    float y0 = __fmaf_rn(x0, c, -__fmul_rn(x1, s)), y1 = __fmaf_rn(x1, c, __fmul_rn(x0, s));
    x0 = bfr(y0), x1 = bfr(y1);
  }
}

struct Warp {
  int head, mtile, tg, lane, j0, j1, d0, d1, am0, am1;
  bool ok0, ok1;
  u32 qa[2][4];
  float m[2], l[2], acc[8][4];
};

DEVI void tree_rows(Warp& w, const int* tr) {
#if GATED_ATTN_TREE
  const int t0 = __ldg(tr + w.j0), t1 = __ldg(tr + w.j1);
  w.d0 = t0 >> 16, w.d1 = t1 >> 16, w.am0 = t0 & 0xffff, w.am1 = t1 & 0xffff;
#endif
}

// clang-format off
DEVI float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
DEVI float quad_max(float v) { v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1)); return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2)); }
DEVI float quad_sum(float v) { v += __shfl_xor_sync(0xffffffffu, v, 1); return v + __shfl_xor_sync(0xffffffffu, v, 2); }
// clang-format on

DEVI void warp_rows(Warp& w, int head, int mtile, int lane) {
  const int r0 = mtile * 16 + (lane >> 2), r1 = r0 + 8;
  w.head = head, w.mtile = mtile, w.lane = lane, w.ok0 = r0 < GL, w.ok1 = r1 < GL, w.j0 = r0 / kGroup,
  w.j1 = r1 / kGroup;
}
DEVI void warp_start(Warp& w, const u8* qrow) {
  for (int kk = 0; kk < 2; ++kk) {
    w.qa[kk][0] = *(const u32*)(qrow + kk * 32), w.qa[kk][1] = *(const u32*)(qrow + 8 * 64 + kk * 32);
    w.qa[kk][2] = *(const u32*)(qrow + kk * 32 + 16), w.qa[kk][3] = *(const u32*)(qrow + 8 * 64 + kk * 32 + 16);
  }
  w.m[0] = w.m[1] = -1e30f, w.l[0] = w.l[1] = 0.f;
  for (int dn = 0; dn < 8; ++dn)
    w.acc[dn][0] = w.acc[dn][1] = w.acc[dn][2] = w.acc[dn][3] = 0.f;
}
DEVI void scale_acc(Warp& w, float a0, float a1) {
  for (int dn = 0; dn < 8; ++dn)
    w.acc[dn][0] *= a0, w.acc[dn][1] *= a0, w.acc[dn][2] *= a1, w.acc[dn][3] *= a1;
}
DEVI void store_partial(const Warp& w, float2* ml, float* acc, size_t pbase, float l0, float l1, bool guard) {
  const int r0 = w.mtile * 16 + (w.lane >> 2), r1 = r0 + 8;
  const bool ok0 = !guard || w.ok0, ok1 = !guard || w.ok1;
  if ((w.lane & 3) == 0) {
    if (ok0) ml[pbase + r0] = make_float2(w.m[0], l0);
    if (ok1) ml[pbase + r1] = make_float2(w.m[1], l1);
  }
  for (int dn = 0; dn < 8; ++dn) {
    int d = dn * 8 + 2 * (w.lane & 3);
    if (ok0) *(float2*)(acc + (pbase + r0) * D + d) = make_float2(w.acc[dn][0], w.acc[dn][1]);
    if (ok1) *(float2*)(acc + (pbase + r1) * D + d) = make_float2(w.acc[dn][2], w.acc[dn][3]);
  }
}

template <int NT>
DEVI void mask_tile(const Warp& w, float (&s)[NT][4], int pos0, int end, int seq, bool block) {
  for (int nt = 0; nt < NT; ++nt) {
    for (int e = 0; e < 4; ++e) {
      int col = nt * 8 + 2 * (w.lane & 3) + (e & 1), pos = pos0 + col, jr = e < 2 ? w.j0 : w.j1;
      bool ok = pos < end;
      if (kWindow > 0) ok = ok && (pos > seq + ROW_DEPTH(w, e, jr) - kWindow);
      if (block) ok = ok && ROW_SEES(w, e, jr, col);
      s[nt][e] = ok ? s[nt][e] : NEG_INF;
    }
  }
}
template <int NT>
DEVI void exp_rows(float (&s)[NT][4], float scale, float o0, float o1, float& ps0, float& ps1) {
  ps0 = ps1 = 0.f;
  for (int nt = 0; nt < NT; ++nt) {
    s[nt][0] = ex2(fmaf(s[nt][0], scale, o0)), s[nt][1] = ex2(fmaf(s[nt][1], scale, o0));
    s[nt][2] = ex2(fmaf(s[nt][2], scale, o1)), s[nt][3] = ex2(fmaf(s[nt][3], scale, o1));
    ps0 += s[nt][0] + s[nt][1], ps1 += s[nt][2] + s[nt][3];
  }
}
template <int NT>
DEVI void softmax_update(Warp& w, float (&s)[NT][4], float scale, float& al0, float& al1) {
  float mx0 = NEG_INF, mx1 = NEG_INF, ps0, ps1;
  for (int nt = 0; nt < NT; ++nt)
    mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1])), mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
  float mn0 = fmaxf(w.m[0], quad_max(mx0) * scale), mn1 = fmaxf(w.m[1], quad_max(mx1) * scale);
  al0 = ex2(w.m[0] - mn0), al1 = ex2(w.m[1] - mn1), w.m[0] = mn0, w.m[1] = mn1;
  exp_rows(s, scale, MOFF(mn0), MOFF(mn1), ps0, ps1);
  w.l[0] = w.l[0] * al0 + ps0, w.l[1] = w.l[1] * al1 + ps1;
}

template <int NT>
DEVI void pack_p(const float (&s)[NT][4], u32 (&p)[NT / 2][4]) {
  for (int kk = 0; kk < NT / 2; ++kk) {
    p[kk][0] = pack_f16(s[2 * kk][0], s[2 * kk][1]), p[kk][1] = pack_f16(s[2 * kk][2], s[2 * kk][3]);
    p[kk][2] = pack_f16(s[2 * kk + 1][0], s[2 * kk + 1][1]), p[kk][3] = pack_f16(s[2 * kk + 1][2], s[2 * kk + 1][3]);
  }
}
DEVI void tile_math(Warp& w, const u8* ks, const u8* vh, int koff, int voff, int seq, float scale, int tail_n = kQLen) {
  float s[2][4], al0, al1;
  for (int nt = 0; nt < 2; ++nt) {
    s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
    u32 b0, b1, b2, b3;
    ldsm_x4(smem_u32(ks + nt * 8 * C + koff), b0, b1, b2, b3);
    mma_fp8(s[nt], w.qa[0], b0, b1);
    mma_fp8(s[nt], w.qa[1], b2, b3);
  }
  mask_tile(w, s, seq, seq + tail_n, seq, true);
  softmax_update(w, s, scale, al0, al1);
  if (__any_sync(0xffffffffu, al0 != 1.f || al1 != 1.f)) scale_acc(w, al0, al1);
  u32 pa[1][4];
  pack_p(s, pa);
  for (int dp = 0; dp < 4; ++dp) {
    u32 b0, b1, b2, b3;
    ldsm_x4_t(smem_u32(vh + (voff ^ (dp * 32))), b0, b1, b2, b3);
    mma_f16(w.acc[2 * dp], pa[0], b0, b1);
    mma_f16(w.acc[2 * dp + 1], pa[0], b2, b3);
  }
}

DEVI u64 gmma_desc(u32 saddr, int swz_mode, u32 sb) {
  u64 st = (sb >> 4) & 0x3FFF;
  return (u64)((saddr >> 4) & 0x3FFF) | (st << 16) | (st << 32) | ((u64)swz_mode << 62);
}
// clang-format off
DEVI u32 desc_lo(u32 saddr) { return (u32)(gmma_desc(saddr, 1, 1024) & 0xffffffffu); }
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
DEVI void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
DEVI void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
#define WG_D32(c) c(d[0]), c(d[1]), c(d[2]), c(d[3]), c(d[4]), c(d[5]), c(d[6]), c(d[7]), c(d[8]), c(d[9]), \
  c(d[10]), c(d[11]), c(d[12]), c(d[13]), c(d[14]), c(d[15]), c(d[16]), c(d[17]), c(d[18]), c(d[19]), c(d[20]), \
  c(d[21]), c(d[22]), c(d[23]), c(d[24]), c(d[25]), c(d[26]), c(d[27]), c(d[28]), c(d[29]), c(d[30]), c(d[31])
#define WG_R32 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
#define WG_PRED(x) "{\n.reg .pred p;\nsetp.ne.b32 p, " #x ", 0;\nwgmma.mma_async.sync.aligned.m64n"
#define WG_A "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db)
DEVI void wg_qk_n64(float* d, const u32* a, u64 db) { asm volatile(WG_PRED(1) "64k32.f32.e4m3.e4m3 " WG_R32 ", {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n" : WG_D32("+f") : WG_A); }
DEVI void wg_qk_n64z(float* d, const u32* a, u64 db) { asm volatile(WG_PRED(0) "64k32.f32.e4m3.e4m3 " WG_R32 ", {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n" : WG_D32("=f") : WG_A); }
DEVI void wg_qk_n16(float* d, const u32* a, u64 db) {
  asm volatile(WG_PRED(1) "16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : WG_A);
}
DEVI void wg_pv_n64(float* d, const u32* a, u64 db) { asm volatile(WG_PRED(1) "64k16.f32.f16.f16 " WG_R32 ", {%32,%33,%34,%35}, %36, p, 1, 1, 1;\n}\n" : WG_D32("+f") : WG_A); }
// clang-format on

DEVI uint4 f8x8_f16(u32 a, u32 b) {
  return make_uint4(fp8x2_to_f16x2(a), fp8x2_to_f16x2(a >> 16), fp8x2_to_f16x2(b), fp8x2_to_f16x2(b >> 16));
}
DEVI void v_chunk_f16(const u8* src, u8* dst0, u8* dst1) {
  const uint4 x = *(const uint4*)src;
  *(uint4*)dst0 = f8x8_f16(x.x, x.y), *(uint4*)dst1 = f8x8_f16(x.z, x.w);
}
template <int NTOK>
DEVI void tile_qk_wg(const Warp& w, const u8* ks, float (&s)[NTOK / 8][4]) {
  u32 kb = smem_u32(ks);
  wg_fence();
  wg_qk_n64z(&s[0][0], w.qa[0], gmma_desc(kb, 2, 512));
  wg_qk_n64(&s[0][0], w.qa[1], gmma_desc(kb + 32, 2, 512));
  wg_commit();
}
template <int NTOK>
DEVI void
tile_math_wg2(Warp& w, float (&s)[NTOK / 8][4], const u8* vh, int pos0, int end, int seq, float scale, bool mask) {
  constexpr int NT = NTOK / 8;
  wg_wait0();
  if (mask) mask_tile(w, s, pos0, end, seq, false);
  float al0, al1;
  softmax_update(w, s, scale, al0, al1);
  scale_acc(w, al0, al1);
  u32 pf[NT / 2][4], vb = smem_u32(vh);
  pack_p(s, pf);
  wg_fence();
  for (int kk = 0; kk < NT / 2; ++kk)
    wg_pv_n64(&w.acc[0][0], pf[kk], gmma_desc(vb + kk * 2048, 1, 1024));
  wg_commit();
  wg_wait0();
}

// clang-format off
DEVI int swz64(int t, int ch) { return ch ^ ((t >> 1) & 3); }
DEVI void fence_acqrel() { asm volatile("fence.acq_rel.gpu;\n" ::: "memory"); }
DEVI int ld_acquire(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __noinline__ void slice_merge(const float2* __restrict__ ml, const float* __restrict__ acc, int n, int sl,
    int ks, float* xs, const u8* gsm, u16* out, int tok0, int hg, float v_scale, float eps, int tid, int q_lim = GL) {
  auto fin = [&](float o0, float o1, float o2, float o3, int r, int c4, bool wr) {
    // clang-format on
    o0 = bfr(o0), o1 = bfr(o1), o2 = bfr(o2), o3 = bfr(o3);
    float ss = quad_sum(o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    int h = r / GL, rr = r % GL, j = rr / kGroup, g = rr % kGroup;
    if (!wr || rr >= q_lim) return;
    float inv = rsqrtf(ss * (1.0f / D) + eps);
    uint2 gv = *(const uint2*)(gsm + r * 128 + c4 * 8);
    float y0 = o0 * inv * sigm(bf_lo(gv.x)), y1 = o1 * inv * sigm(bf_hi(gv.x));
    float y2 = o2 * inv * sigm(bf_lo(gv.y)), y3 = o3 * inv * sigm(bf_hi(gv.y));
    *(uint2*)(out + (size_t)(tok0 + j) * kQHeads * D + ((hg * kHeads + h) * kGroup + g) * D + c4 * 4) =
        make_uint2(pack_bf16(y0, y1), pack_bf16(y2, y3));
  };
  const int rs = RALL / ks, r0 = sl * rs, is = rs * 16, pp = is >= NTHR ? 1 : NTHR / is;
  for (int base = 0; base < is * pp; base += NTHR) {
    const int idx = base + tid, pg = idx / is, it = idx % is, r = r0 + it / 16, c4 = it & 15;
    float M = -1e30f, Ls = 0.f, o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
    if (pg < pp) {
      for (int p0 = pg; p0 < n; p0 += kMergeUnroll * pp) {
        float2 mlp[kMergeUnroll];
        float4 ap[kMergeUnroll];
        float Mn = M;
        for (int q = 0; q < kMergeUnroll; ++q) {
          int p = p0 + q * pp;
          mlp[q] = p < n ? __ldcg(ml + (size_t)p * RALL + r) : make_float2(-1e30f, 0.f);
          ap[q] = p < n ? __ldcg((const float4*)(acc + ((size_t)p * RALL + r) * D + c4 * 4)) : float4{};
          Mn = fmaxf(Mn, mlp[q].x);
        }
        float a = ex2(M - Mn);
        Ls *= a, o0 *= a, o1 *= a, o2 *= a, o3 *= a;
        for (int q = 0; q < kMergeUnroll; ++q) {
          float e = ex2(mlp[q].x - Mn);
          Ls += e * mlp[q].y, o0 += e * ap[q].x, o1 += e * ap[q].y, o2 += e * ap[q].z, o3 += e * ap[q].w;
        }
        M = Mn;
      }
    }
    if (pp == 1) {
      float sc = v_scale / Ls;
      fin(o0 * sc, o1 * sc, o2 * sc, o3 * sc, r, c4, true);
    } else if (pg < pp) {
      float2* x2 = (float2*)(xs + (size_t)(pg * is + it) * 6);
      x2[0] = make_float2(M, Ls), x2[1] = make_float2(o0, o1), x2[2] = make_float2(o2, o3);
    }
  }
  if (pp == 1) return;
  MSYNC();
  for (int t = tid, isr = (is + 31) & ~31; t < isr; t += NTHR) {
    const int it = t < is ? t : t - 16;
    constexpr int PPM = NTHR / 16;
    float mg[PPM], M = -1e30f, Ls = 0.f, o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
    for (int pg = 0; pg < PPM; ++pg)
      M = fmaxf(M, mg[pg] = xs[(min(pg, pp - 1) * is + it) * 6]);
    for (int pg = 0; pg < PPM; ++pg) {
      const float *x = xs + (min(pg, pp - 1) * is + it) * 6, e = pg < pp ? ex2(mg[pg] - M) : 0.f;
      const float2 lo = *(const float2*)(x + 2), hi = *(const float2*)(x + 4);
      Ls += e * x[1], o0 += e * lo.x, o1 += e * lo.y, o2 += e * hi.x, o3 += e * hi.y;
    }
    float sc = v_scale / Ls;
    fin(o0 * sc, o1 * sc, o2 * sc, o3 * sc, r0 + it / 16, it & 15, t < is);
  }
}

DEVI int tail_ks(int n) {
  int ks = min(GATED_ATTN_MERGE_CTAS, n);
  while (RALL % ks)
    --ks;
  return ks;
}

DEVI int tail_ticket(int* cg, int n, int ks, int* flag, int tid) {
  MSYNC();
  if (tid == 0) {
    fence_acqrel();
    unsigned t = atomicAdd((unsigned*)cg, 1u), e = t / (unsigned)n, r = t - e * (unsigned)n;
    flag[0] = (int)r - (n - ks), flag[1] = (int)((e + 1) * (unsigned)n);
  }
  MSYNC();
  return flag[0];
}
DEVI void tail_wait(int* cg, const int* flag, int tid) {
  if (tid == 0)
    while (ld_acquire(cg) - flag[1] < 0)
      __nanosleep(32);
  MSYNC();
}
DEVI uint4 load_gate_chunk(const u32* __restrict__ qkv, int tok0, int hg, int r, int c8) {
  int h = r / GL, rr = r % GL, qh = (hg * kHeads + h) * kGroup + rr % kGroup;
  return *(const uint4*)(qkv +
                         ((size_t)(tok0 + rr / kGroup) * ROWE + (kQHeads + 2 * kKVHeads) * D + qh * D + c8 * 8) / 2);
}

#if GATED_ATTN_PERSISTENT
#if GATED_ATTN_WINDOW > 0 || GATED_ATTN_HEAD_SPLIT != 1 || (GATED_ATTN_RAGGED && 2 * GATED_ATTN_Q_LEN < 16)
#error "gated_fp8_attention_persistent_kernel unsupported config"
#endif
enum : int {
  kBatch = GATED_ATTN_BATCH,
  kSegCap = GATED_ATTN_RAGGED ? 2 * GATED_ATTN_BATCH : GATED_ATTN_BATCH,
  kVSlots = GATED_ATTN_V_SLOTS,
  kPrefetch = GATED_ATTN_PREFETCH
};
static_assert(kSegCap < 1024, "seg_id bitpack");
#define TPW (kBlockN / 2)
#define NTW (kBlockN / 8)

// clang-format off
DEVI void mbar_init(u64* bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count) : "memory"); }
DEVI void mbar_arrive(u64* bar) { asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" ::"r"(smem_u32(bar)) : "memory"); }
DEVI void mbar_wait(u64* bar, int parity) {
  asm volatile("{\n.reg .pred P1;\nL:\nmbarrier.try_wait.parity.shared::cta.b64 P1,[%0],%1,1000000;\n@!P1 bra L;\n}\n" ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
DEVI void cp_mbar_arrive(u64* bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory"); }
DEVI u64 mkdesc(u32 lo, u32 hi) { u64 d; asm("mov.b64 %0, {%1, %2};" : "=l"(d) : "r"(lo), "r"(hi)); return d; }
DEVI void load_gate(const u32* __restrict__ qkv, u8* gsm, int tok0, int hg, int ctid, int q_lim = GL) {
  for (int it = ctid; it < RALL * 8; it += 256)
    *(uint4*)(gsm + (it >> 3) * 128 + (it & 7) * 16) =
        (!GATED_ATTN_RAGGED || ((it >> 3) % GL) < q_lim) ? load_gate_chunk(qkv, tok0, hg, it >> 3, it & 7) : uint4{};
}
DEVI int unit_owner(int t, int T, int NC) { return (int)(((long long)(t + 1) * NC - 1) / T); }
// clang-format on
DEVI int owner_span(const int* P, int b, int T, int NC, int& f, int& ne) {
  f = unit_owner(P[b], T, NC);
  int l = unit_owner(P[b + 1] - 1, T, NC), n = l - f + 1;
  ne = n == 1 ? 1 : n - ((int)(((long long)T * (l + 1)) / NC) > P[b + 1] ? 1 : 0);
  return n;
}
DEVI void seg_tiles(const int* P, int b, int t0, int t1, int& k0, int& k1) {
  const int pa = P[b] + 1, pb = P[b + 1];
  k0 = max(t0, pa) - pa, k1 = max(min(t1, pb) - pa, k0);
}
#endif

// clang-format off
extern "C" __global__ void __launch_bounds__(GATED_ATTN_THREADS, GATED_ATTN_MIN_BLOCKS) GATED_ATTN_KERNEL(
    const u32* __restrict__ qkv, u8* __restrict__ kc, u8* __restrict__ vc, const int* __restrict__ pt,
    const int* __restrict__ cache_seqlens, const long long* __restrict__ cache_loc, const float* __restrict__ cos_sin,
    const float* __restrict__ ksp, const float* __restrict__ vsp, float* __restrict__ ws_acc, float2* __restrict__ ws_ml,
    int* __restrict__ cnt, u16* __restrict__ out, const int* __restrict__ tree,
#if GATED_ATTN_RAGGED
    const int* __restrict__ cu_q, int cnt_stride, int total_rows,
#endif
    int pt_stride, float qk_mult, float eps, int chunk, int ptlen) {
#if GATED_ATTN_PERSISTENT
  extern __shared__ __align__(1024) u8 sm_raw[];
  // clang-format on
  if (smem_u32(sm_raw) & 1023) __trap();
  u8 *sm = sm_raw, *kst = sm, *vst = kst + kStages * kBlockN * 128, *v16 = vst + kStages * kBlockN * 128;
  u8 *qs = v16 + kVSlots * kHeads * kBlockN * 128, *nk = qs + kHeads * 64 * 64, *nv = nk + 16 * C, *gsm = sm + 16384;
  u64 *kfull = (u64*)(nv + 16 * 2 * C), *kempty = kfull + kStages, *vfull = kempty + kStages, *vempty = vfull + kVSlots;
  int *P = (int*)(vempty + kVSlots), *SQ = P + kSegCap + 1, *TK = SQ + kSegCap, *SGK = TK + kSegCap,
      *SGN = SGK + kSegCap;
#if GATED_ATTN_RAGGED
  int* UB = SGN + kSegCap + 1;
#endif
  const int c = blockIdx.x, hg = blockIdx.y, NCG = gridDim.x, ngroups = gridDim.y, tid = threadIdx.x, lane = tid & 31,
            warp = tid >> 5;
#if GATED_ATTN_RAGGED
  const int raw_bs = cu_q[0], rlim = min(max(raw_bs, 0), (int)kBatch), total_q = raw_bs > 0 ? cu_q[raw_bs + 1] : 0;
  if ((c | hg) == 0 && total_q < total_rows) {
    for (size_t idx = (size_t)total_q * (kQHeads * D / 4) + tid, n4 = (size_t)total_rows * (kQHeads * D / 4); idx < n4;
         idx += GATED_ATTN_THREADS)
      ((uint2*)out)[idx] = uint2{};
  }
  if (warp == 0) {
    int ns = 0, run = 0;
    if (lane == 0) P[0] = 0;
    for (int i0 = 0; i0 < rlim; i0 += 32) {
      const int rb = i0 + lane, act = rb < rlim ? cu_q[rb + 2] - cu_q[rb + 1] : 0;
      const int sq = act > 0 ? max(PREFIX_LEN(cache_seqlens[rb]), 0) : 0, xt = 1 + (sq + kBlockN - 1) / kBlockN;
      for (int s = 0; s < 32 && i0 + s < rlim; ++s) {
        const int a = __shfl_sync(0xffffffffu, act, s), q = __shfl_sync(0xffffffffu, sq, s),
                  x = __shfl_sync(0xffffffffu, xt, s);
        if (lane == 0 && a > 0) {
          UB[ns] = (i0 + s) << 1, SQ[ns] = q, P[++ns] = (run += x);
          if (a > kQLen) UB[ns] = ((i0 + s) << 1) | 1, SQ[ns] = q, P[++ns] = (run += x);
        }
      }
    }
    if (lane == 0) UB[kSegCap] = ns;
  }
#else
  if (warp == 0) {
    for (int i0 = 0, run = 0; i0 < kBatch; i0 += 32) {
      const int i = i0 + lane, sq = i < kBatch ? max(PREFIX_LEN(cache_seqlens[i]), 0) : 0;
      int x = i < kBatch ? 1 + (sq + kBlockN - 1) / kBlockN : 0;
      for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
      }
      if (i < kBatch) P[i + 1] = run + x, SQ[i] = sq;
      run += __shfl_sync(0xffffffffu, x, 31);
    }
    if (lane == 0) P[0] = 0;
  }
#endif
  if (tid == 32) {
    for (int s = 0; s < kStages; ++s)
      mbar_init(&kfull[s], 64), mbar_init(&kempty[s], 8 + 64);
    for (int s = 0; s < kVSlots; ++s)
      mbar_init(&vfull[s], 64), mbar_init(&vempty[s], 8);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
#if GATED_ATTN_RAGGED
  const int nseg = UB[kSegCap];
  if (nseg <= 0) return;
#else
  const int nseg = kBatch;
#endif
  const int T = P[nseg], NC = min(NCG, T);
  if (c >= NC) return;
  const int t0 = (int)(((long long)T * c) / NC), t1 = (int)(((long long)T * (c + 1)) / NC);
  auto find = [&](int t) {
    int lo = 0, hi = nseg - 1;
    while (lo < hi) {
      const int mid = (lo + hi + 1) >> 1;
      P[mid] <= t ? (lo = mid) : (hi = mid - 1);
    }
    return lo;
  };
  const int b0 = find(t0), b1 = find(t1 - 1), ntiles = (t1 - t0) - (b1 - (P[b0] >= t0 ? b0 : b0 + 1) + 1);
  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(GATED_ATTN_PRODUCER_REGS));
    if (warp < 2 && ntiles > 0) {
      const u8 *kb = kc + (size_t)hg * kHeads * D, *vb = vc + (size_t)hg * kHeads * D;
      const int pw = warp, myk = (warp & 1) * TPW + (lane % TPW);
      if (warp == 0) {
        int base = 0;
        for (int b = b0 + lane; b - lane <= b1; b += 32) {
          int k0 = 0, k1 = 0;
          if (b <= b1) seg_tiles(P, b, t0, t1, k0, k1);
          const unsigned m = __ballot_sync(0xffffffffu, k1 > k0);
          const int idx = base + __popc(m & ((1u << lane) - 1u));
          if (k1 > k0) SGK[idx] = k0, SGN[idx] = (b << 20) | (k1 - k0);
          base += __popc(m);
        }
        if (lane == 0) SGN[kSegCap] = base;
      }
      asm volatile("bar.sync 2, 64;\n" ::: "memory");
      int si = 0, ck = SGK[0], rr[kPrefetch];
#if GATED_ATTN_RAGGED
#define SEG_RB(u_) (UB[u_] >> 1)
#else
#define SEG_RB(u_) (u_)
#endif
#define NEXT_ROW(dst)                                                                                 \
  do {                                                                                                \
    const int cb_ = SGN[si] >> 20, pos_ = ck * kBlockN + myk;                                         \
    const int pg_ = pos_ < SQ[cb_] ? __ldg(pt + (size_t)SEG_RB(cb_) * pt_stride + pos_ / kPage) : -1; \
    (dst) = kPage == 1 ? pg_ : (pos_ < SQ[cb_] ? pg_ * kPage + pos_ % kPage : -1);                    \
    if (++ck == SGK[si] + (SGN[si] & 0xFFFFF) && si + 1 < SGN[kSegCap]) ck = SGK[++si];               \
  } while (0)
      for (int j = 0; j < kPrefetch; ++j) {
        rr[j] = -1;
        if (j < ntiles) NEXT_ROW(rr[j]);
      }
      for (int t0_ = 0; t0_ < ntiles; t0_ += kPrefetch) {
        for (int j = 0; j < kPrefetch; ++j) {
          const int t = t0_ + j;
          if (t < ntiles) {
            const int slot = t % kStages, cur = rr[j];
            if (t >= kStages) mbar_wait(&kempty[slot], ((t / kStages) - 1) & 1);
            rr[j] = -1;
            if (t + kPrefetch < ntiles) NEXT_ROW(rr[j]);
            u8 *kd = kst + slot * kBlockN * 128, *vd = vst + slot * kBlockN * 128;
            for (int i = 0; i < TPW / 4; ++i) {
              int tk = 4 * i + (lane >> 3), tl = pw * TPW + tk, c8 = lane & 7, row = __shfl_sync(0xffffffffu, cur, tk);
              int so = tl * 128 + ((c8 ^ (tl & 7)) << 4);
              size_t go = (size_t)max(row, 0) * KVROW + c8 * 16;
              cp_async16(smem_u32(kd + so), kb + go, row >= 0 ? 16 : 0);
              cp_async16(smem_u32(vd + so), vb + go, row >= 0 ? 16 : 0);
            }
            cp_mbar_arrive(&kfull[slot]);
          }
        }
      }
    } else {
      for (int u = 0, ct = tid - 64; u < ntiles; ++u) {
        const int slot = u % kStages, vs = u % kVSlots;
        mbar_wait(&kfull[slot], (u / kStages) & 1);
        mbar_wait(&vempty[vs], (u / kVSlots) & 1);
        const u8* src = vst + slot * kBlockN * 128;
        u8* dst = v16 + vs * kHeads * kBlockN * 128;
        for (int it = ct; it < kBlockN * 8; it += 64) {
          const int k = it >> 3, c8 = it & 7, c = 2 * (c8 & 3);
          u8* row = dst + (c8 >> 2) * kBlockN * 128 + k * 128;
          v_chunk_f16(
              src + k * 128 + ((c8 ^ (k & 7)) << 4), row + ((c ^ (k & 7)) << 4), row + (((c + 1) ^ (k & 7)) << 4));
        }
        fence_async_smem();
        mbar_arrive(&vfull[vs]);
        mbar_arrive(&kempty[slot]);
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(GATED_ATTN_CONSUMER_REGS));
  const int ctid = tid - 128, cw = warp - 4;
  const float k_scale = *ksp, v_scale = *vsp, scale = qk_mult * k_scale, rks = __frcp_rn(k_scale),
              rvs = __frcp_rn(v_scale);
  __syncwarp();
  if (lane == 0) {
    for (int v = 0; v < kVSlots; ++v)
      mbar_arrive(&vempty[v]);
  }
  Warp w;
  warp_rows(w, cw / 4, cw % 4, lane);
  constexpr int RPW = kHeads * 64 / 8, NR = (16 * kHeads + 7) / 8;
  const u32 dk_hi = (u32)(gmma_desc(smem_u32(kst), 1, 1024) >> 32), dk_base = desc_lo(smem_u32(kst)),
            dv_base = desc_lo(smem_u32(v16));
  float2* ml1 = ws_ml + (size_t)hg * (NCG + kSegCap) * RALL;
  float* acc1 = ws_acc + (size_t)hg * (NCG + kSegCap) * RALL * D;
  int u = 0;
  for (int b = b0; b <= b1; ++b) {
    int k0, k1, cwo, seq = SQ[b];
    seg_tiles(P, b, t0, t1, k0, k1);
    const bool blk = P[b] >= t0;
#if GATED_ATTN_RAGGED
    const int rb = UB[b] >> 1, q_blk = UB[b] & 1, j_base = q_blk * kQLen, q_start = cu_q[rb + 1];
    const int tail_n = cu_q[rb + 2] - q_start, q_lim = min(tail_n - j_base, (int)kQLen) * kGroup,
              tok0 = q_start + j_base;
    const int *tr = tree + rb * 16, *tr_q = tr + j_base;
#else
    const int q_blk = 0, q_start = b * kQLen, tail_n = kQLen, q_lim = GL, tok0 = q_start;
    const int *tr = tree + b * kQLen, *tr_q = tr;
#endif
    tree_rows(w, tr_q);
    asm volatile("mov.b32 %0, %1;" : "=r"(cwo) : "r"(cw));
    MSYNC();
#pragma unroll
    for (int k = 0; k < RPW; ++k) {
      int i = cwo + 8 * k, h = i / 64, r = i % 64, j = r / kGroup, g = r % kGroup;
      u16 q8 = 0;
      if (!GATED_ATTN_RAGGED || r < q_lim) {
        u32 xq = qkv[((size_t)(tok0 + j) * ROWE + ((hg * kHeads + h) * kGroup + g) * D) / 2 + lane];
        float x0 = bf_lo(xq), x1 = bf_hi(xq);
        norm_rope(x0, x1, seq + TOKEN_DEPTH(tr_q, j), cos_sin, lane, eps);
        q8 = pack_fp8(x0, x1);
      }
      *(u16*)(qs + i * 64 + 2 * lane) = q8;
    }
    if (blk) {
#pragma unroll
      for (int k = 0; k < NR; ++k) {
        int i = cwo + 8 * k;
        if (i < 16 * kHeads) {
          int j = i / kHeads, h = i % kHeads, kvh = hg * kHeads + h, byte = h * D + 2 * lane, hb = 4 * lane;
          u16 k8 = 0;
          u32 vf = 0u;
          if (j < tail_n) {
            const u32 *src = qkv + ((size_t)(q_start + j) * ROWE + (kQHeads + kvh) * D) / 2, xk = src[lane],
                      xv = src[kKVHeads * D / 2 + lane];
            float x0 = bf_lo(xk), x1 = bf_hi(xk);
            norm_rope(x0, x1, seq + TOKEN_DEPTH(tr, j), cos_sin, lane, eps);
            k8 = pack_fp8(x0 * rks, x1 * rks);
            u16 v8 = pack_fp8(bf_lo(xv) * rvs, bf_hi(xv) * rvs);
            vf = fp8x2_to_f16x2(v8);
            if (q_blk == 0) {
              size_t dst = (size_t)cache_loc[q_start + j] * KVROW + kvh * D + 2 * lane;
              *(u16*)(kc + dst) = k8, *(u16*)(vc + dst) = v8;
            }
          }
          *(u16*)(nk + j * C + swz_k(j, byte / 16) * 16 + byte % 16) = k8;
          *(u32*)(nv + h * 2048 + j * 128 + (((hb >> 4) ^ (j & 7)) << 4) + (hb & 15)) = vf;
        }
      }
      fence_async_smem();
    }
    MSYNC();
    warp_start(w, qs + (w.head * 64 + w.mtile * 16 + (lane >> 2)) * 64 + (lane & 3) * 4);
    if (blk) {
      float s[2][4], al0, al1;
      for (int nt = 0; nt < 2; ++nt)
        s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
      u32 bklo = desc_lo(smem_u32(nk) + w.head * 64), bvlo = desc_lo(smem_u32(nv) + w.head * 2048), pb[1][4];
      wg_fence();
      wg_qk_n16(&s[0][0], w.qa[0], mkdesc(bklo, dk_hi));
      wg_qk_n16(&s[0][0], w.qa[1], mkdesc(bklo + 2, dk_hi));
      wg_commit();
      wg_wait0();
      mask_tile(w, s, 0, tail_n, 0, true);
      softmax_update(w, s, scale, al0, al1);
      pack_p(s, pb);
      wg_fence();
      wg_pv_n64(&w.acc[0][0], pb[0], mkdesc(bvlo, dk_hi));
      wg_commit();
      wg_wait0();
    }
    for (int kt = k0, last = (seq + kBlockN - 1) / kBlockN - 1; kt < k1; ++kt, ++u) {
      const int slot = u % kStages, vs = u % kVSlots;
      mbar_wait(&kfull[slot], (u / kStages) & 1);
      fence_async_smem();
      u32 tid_, pf[NTW / 2][4];
      asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid_));
      const u32 hoff_ = (tid_ >> 7) - 1u, klo = dk_base + hoff_ * 4u + slot * (kBlockN * 8),
                vlo = dv_base + (hoff_ + vs * kHeads) * (kBlockN * 8);
      float s[NTW][4], ps0, ps1;
      for (int nt = 0; nt < NTW; ++nt)
        s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
      wg_fence();
      wg_qk_n64(&s[0][0], w.qa[0], mkdesc(klo, dk_hi));
      wg_qk_n64(&s[0][0], w.qa[1], mkdesc(klo + 2, dk_hi));
      wg_commit();
      wg_wait0();
      if (kt == last) mask_tile(w, s, kt * kBlockN, seq, seq, false);
      float m0 = fmaxf(s[0][0], s[0][1]), m1 = fmaxf(s[0][2], s[0][3]);
      for (int nt = 1; nt < NTW; ++nt)
        m0 = fmaxf(m0, fmaxf(s[nt][0], s[nt][1])), m1 = fmaxf(m1, fmaxf(s[nt][2], s[nt][3]));
      if (__any_sync(0xffffffffu, !(m0 * scale <= w.m[0]) || !(m1 * scale <= w.m[1]))) {
        float mn0 = fmaxf(w.m[0], quad_max(m0) * scale), mn1 = fmaxf(w.m[1], quad_max(m1) * scale);
        float al0 = ex2(w.m[0] - mn0), al1 = ex2(w.m[1] - mn1);
        w.m[0] = mn0, w.m[1] = mn1, w.l[0] *= al0, w.l[1] *= al1;
        scale_acc(w, al0, al1);
      }
      exp_rows(s, scale, MOFF(w.m[0]), MOFF(w.m[1]), ps0, ps1);
      w.l[0] += ps0, w.l[1] += ps1;
      pack_p(s, pf);
      __syncwarp();
      if (lane == 0) mbar_arrive(&kempty[slot]);
      mbar_wait(&vfull[vs], (u / kVSlots) & 1);
      wg_fence();
      for (int kk = 0; kk < NTW / 2; ++kk)
        wg_pv_n64(&w.acc[0][0], pf[kk], mkdesc(vlo + kk * 128, dk_hi));
      wg_commit();
      wg_wait0();
      __syncwarp();
      if (lane == 0) mbar_arrive(&vempty[vs]);
    }
    store_partial(w, ml1, acc1, (size_t)(c + b) * RALL + w.head * GL, quad_sum(w.l[0]), quad_sum(w.l[1]), false);
  }
  MSYNC();
  if (ctid == 0) {
    for (int b = b0; b <= b1; ++b) {
      int f, ne, n = owner_span(P, b, T, NC, f, ne);
      TK[b - b0] = (b == b1 || n == 1) ? atomicAdd(cnt + (b * ngroups + hg) * 32 + 2, 1) - (ne - tail_ks(ne)) : -1;
    }
    fence_acqrel();
    for (int b = b0; b <= b1; ++b)
      atomicAdd(cnt + (b * ngroups + hg) * 32, 1);
  }
  MSYNC();
  for (int b = b0; b <= b1; ++b) {
    const int sl = TK[b - b0];
    if (sl < 0) continue;
    int f, ne, n = owner_span(P, b, T, NC, f, ne), ks = tail_ks(ne), *cg = cnt + (b * ngroups + hg) * 32;
#if GATED_ATTN_RAGGED
    const int rb = UB[b] >> 1, j_base = (UB[b] & 1) * kQLen, q_start = cu_q[rb + 1];
    const int q_lim = min(cu_q[rb + 2] - q_start - j_base, (int)kQLen) * kGroup, tok0 = q_start + j_base;
#else
    const int q_lim = GL, tok0 = b * kQLen;
#endif
    load_gate(qkv, gsm, tok0, hg, ctid, q_lim);
    if (ctid == 0) {
      while (ld_acquire(cg) < n)
        __nanosleep(32);
    }
    MSYNC();
    const size_t p0 = (size_t)(f + b) * RALL;
    slice_merge(ml1 + p0, acc1 + p0 * D, n, sl, ks, (float*)sm, gsm, out, tok0, hg, v_scale, eps, ctid, q_lim);
    MSYNC();
    if (ctid == 0) {
      fence_acqrel();
      const int d = atomicAdd(cg + 1, 1);
      fence_acqrel();
      if (d == ks - 1) atomicExch(cg, 0), atomicExch(cg + 1, 0), atomicExch(cg + 2, 0);
    }
  }
#else
  extern __shared__ __align__(16) u8 sm_raw[];
  u8 *sm = sm_raw + ((1024 - (smem_u32(sm_raw) & 1023)) & 1023), *qs = sm + NG * GBYTES;
  u8 *nk = qs + kHeads * kMTiles * 16 * 64, *nv = nk + 16 * C, *gsm = nv + 16 * 2 * C;
  int* flag = (int*)(gsm + RALL * 128);

#if GATED_ATTN_RAGGED
  const int raw_bs = cu_q[0], total_q = raw_bs > 0 ? cu_q[raw_bs + 1] : 0;
  if ((blockIdx.x | blockIdx.y | blockIdx.z) == 0 && total_q < total_rows) {
    for (size_t idx = (size_t)total_q * (kQHeads * D / 4) + threadIdx.x, n4 = (size_t)total_rows * (kQHeads * D / 4);
         idx < n4;
         idx += NTHR)
      ((uint2*)out)[idx] = uint2{};
  }
  if (raw_bs <= 0) return;
  constexpr int kBG = kKVHeads * GATED_ATTN_HEAD_SPLIT;
  const int ngroups = gridDim.y, hg = blockIdx.y;
  int nsplit = gridDim.x, split = blockIdx.x, b = blockIdx.z;
  if (gridDim.z == 1) {
    int bs_p2 = raw_bs <= 1 ? 1 : (1 << (32 - __clz(raw_bs - 1)));
    nsplit = min((int)gridDim.x / bs_p2, kWindow > 0 ? (1 << (31 - __clz(max(1, (kWindow + 127) / 128)))) : 256);
    b = (int)blockIdx.x / nsplit, split = (int)blockIdx.x % nsplit;
  }
  if (b >= raw_bs) return;
  const int q_blk = hg / kBG, q_hg = hg % kBG, j_base = q_blk * kQLen;
  const int q_start = cu_q[b + 1], tail_n = cu_q[b + 2] - q_start, n_q = min(tail_n - j_base, kQLen);
  if (n_q <= 0) return;
  const int q_lim = n_q * kGroup, tok0 = q_start + j_base, *tr = tree + b * 16, *tr_q = tr + j_base;
#else
  const int split = blockIdx.x, hg = blockIdx.y, b = blockIdx.z, nsplit = gridDim.x, ngroups = gridDim.y;
  const int q_blk = 0, q_hg = hg, q_start = b * kQLen, tok0 = q_start, q_lim = GL, tail_n = kQLen,
            *tr = tree + b * kQLen, *tr_q = tr;
#endif
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  constexpr int RPW = kHeads * kMTiles * 16 / kWarps, GI = (RALL * 8 + NTHR - 1) / NTHR,
                NR = ((GATED_ATTN_RAGGED ? 16 : kQLen) * kHeads + kWarps - 1) / kWarps;
  constexpr bool SAMEJ = kRope && (kGroup % RPW == 0);
#define QROW(w_, k_) (SAMEJ ? (w_) * RPW + (k_) : (w_) + kWarps * (k_))
  const float k_scale = *ksp, v_scale = *vsp, scale = qk_mult * k_scale;
  u32 xq[RPW], xk[NR], xv[NR];
  long long locs[NR];
  uint4 gvv[GI];
  for (int k = 0; k < RPW; ++k) {
    int i = QROW(warp, k), h = i / (kMTiles * 16), r = i % (kMTiles * 16), j = r / kGroup, g = r % kGroup;
    xq[k] = r < q_lim ? qkv[((size_t)(tok0 + j) * ROWE + ((q_hg * kHeads + h) * kGroup + g) * D) / 2 + lane] : 0u;
  }
  for (int k = 0; k < GI; ++k) {
    int it = tid + NTHR * k;
    if (it < RALL * 8)
      gvv[k] = (!GATED_ATTN_RAGGED || ((it >> 3) % GL) < q_lim) ? load_gate_chunk(qkv, tok0, q_hg, it >> 3, it & 7)
                                                                : uint4{};
  }
  if (split == 0) {
    for (int k = 0; k < NR; ++k) {
      int i = warp + kWarps * k;
      if (i < tail_n * kHeads) {
        int j = i / kHeads, kvh = KV_OF(q_hg) * kHeads + i % kHeads;
        const u32* src = qkv + ((size_t)(q_start + j) * ROWE + (kQHeads + kvh) * D) / 2;
        xk[k] = src[lane], xv[k] = src[kKVHeads * D / 2 + lane], locs[k] = cache_loc[q_start + j];
      }
    }
  }
  const int seq = PREFIX_LEN(cache_seqlens[b]);
  int lo = kWindow > 0 ? max(seq - kWindow + 1, 0) : 0;
#if GATED_ATTN_RAGGED
  chunk = (((max(seq - lo, 1) + nsplit - 1) / nsplit) + 2 * kBlockN - 1) & ~(2 * kBlockN - 1);
#endif
  const int s_lo = lo + split * chunk;
  const int s_hi = min(seq, s_lo + chunk), gi = warp / GWS, gt = tid % GT, gh = gi % kHeads, sub = gi / kHeads;
  const int sublen = chunk / TG;
  const int g_lo = s_lo + sub * sublen;
  const int g_hi = min(s_hi, g_lo + sublen), ntiles = g_hi > g_lo ? (g_hi - g_lo + kBlockN - 1) / kBlockN : 0;
  const int* ptb = pt + (size_t)b * pt_stride;
  u8 *gb = sm + gi * GBYTES, *kst = gb, *vst = kst + kStages * kBlockN * 64, *vh = vst + kStages * kBlockN * 64;
  int* iring = (int*)(vh + kBlockN * 128);
  auto gbar = [&]() { asm volatile("bar.sync %0, %1;\n" ::"r"(1 + gi), "r"(GT)); };

  constexpr int NKI = (kBlockN + GT - 1) / GT;
  int pidr[NKI][2 * kStages - 1];
  for (int kk = 0; kk < NKI; ++kk) {
    const int k = gt + kk * GT;
    for (int T = 0; T < 2 * kStages - 1; ++T) {
      int t = g_lo + T * kBlockN + k;
      pidr[kk][T] = (k < kBlockN && t < g_hi && (kWindow > 0 || (t < g_lo + sublen && t / kPage < ptlen)))
                        ? __ldg(ptb + t / kPage)
                        : -1;
    }
  }
  auto prep = [&]() {
    if (SAMEJ) {
      float c = 1.f, sn = 0.f, x0[RPW], x1[RPW], ss[RPW];
      if (kRope) {
        int r0 = QROW(warp, 0) % (kMTiles * 16),
            pos = min(max(seq + TOKEN_DEPTH(tr_q, min(r0, GL - 1) / kGroup), 0), GATED_ATTN_CS_MAX);
        const float* cs = cos_sin + (size_t)pos * D + lane;
        c = __ldg(cs), sn = __ldg(cs + D / 2);
      }
      for (int k = 0; k < RPW; ++k)
        x0[k] = bf_lo(xq[k]), x1[k] = bf_hi(xq[k]), ss[k] = __fadd_rn(__fmul_rn(x0[k], x0[k]), __fmul_rn(x1[k], x1[k]));
      for (int o = 16; o > 0; o >>= 1)
        for (int k = 0; k < RPW; ++k)
          ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], o);
      for (int k = 0; k < RPW; ++k) {
        int i = QROW(warp, k), r = i % (kMTiles * 16);
        float inv = rsqrtf(ss[k] * (1.0f / D) + eps), a0 = bfr(x0[k] * inv), a1 = bfr(x1[k] * inv);
        float y0 = kRope ? bfr(__fmaf_rn(a0, c, -__fmul_rn(a1, sn))) : a0;
        float y1 = kRope ? bfr(__fmaf_rn(a1, c, __fmul_rn(a0, sn))) : a1;
        u16 q8 = r < q_lim ? pack_fp8(y0, y1) : (u16)0;
        *(u16*)(qs + i * 64 + 2 * lane) = q8;
      }
    } else {
#pragma unroll
      for (int k = 0; k < RPW; ++k) {
        int i = QROW(warp, k), r = i % (kMTiles * 16);
        u16 q8 = 0;
        if (r < q_lim) {
          float x0 = bf_lo(xq[k]), x1 = bf_hi(xq[k]);
          norm_rope(x0, x1, seq + TOKEN_DEPTH(tr_q, r / kGroup), cos_sin, lane, eps);
          q8 = pack_fp8(x0, x1);
        }
        *(u16*)(qs + i * 64 + 2 * lane) = q8;
      }
    }
    for (int k = 0; k < GI; ++k) {
      int it = tid + NTHR * k;
      if (it < RALL * 8) *(uint4*)(gsm + (it >> 3) * 128 + (it & 7) * 16) = gvv[k];
    }
  };
  if (GATED_ATTN_PREP_FIRST) prep();
  for (int kk = 0; kk < NKI; ++kk) {
    const int k = gt + kk * GT;
    if (k < kBlockN)
      for (int T = 0; T < 2 * kStages - 1; ++T)
        iring[(T % (2 * kStages)) * kBlockN + k] = pidr[kk][T];
  }
  auto issue_idx = [&](int T) {
    for (int k = gt; k < kBlockN; k += GT) {
      int t = g_lo + T * kBlockN + k, *dst = iring + (T % (2 * kStages)) * kBlockN + k;
      if (t < g_hi)
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_u32(dst)), "l"(ptb + t / kPage));
      else
        *dst = -1;
    }
  };
  const size_t kvh_off = (size_t)(KV_OF(q_hg) * kHeads + gh) * D;
  const u8 *kbase = kc + kvh_off, *vbase = vc + kvh_off;
  auto issue = [&](int T) {
    int slot = T % kStages, *ids = iring + (T % (2 * kStages)) * kBlockN;
    for (int i = 0; i < (kBlockN * 4 + GT - 1) / GT; ++i) {
      int it = gt + GT * i, tok = it >> 2, ch = it & 3, pg = ids[tok],
          so = slot * kBlockN * 64 + tok * 64 + swz64(tok, ch) * 16;
      size_t go = (pg >= 0 ? (size_t)pg * kPage + (g_lo + T * kBlockN + tok) % kPage : 0) * KVROW + ch * 16;
      cp_async16(smem_u32(kst + so), kbase + go, pg >= 0 ? 16 : 0);
      cp_async16(smem_u32(vst + so), vbase + go, pg >= 0 ? 16 : 0);
    }
  };
  gbar();
  for (int T = 0; T < kStages - 1; ++T) {
    if (T < ntiles) issue(T);
    cp_commit();
  }
  if (!GATED_ATTN_PREP_FIRST) prep();
  if (split == 0) {
#pragma unroll
    for (int k = 0; k < NR; ++k) {
      int i = warp + kWarps * k;
      if (i < tail_n * kHeads) {
        int j = i / kHeads, h = i % kHeads, kvh = KV_OF(q_hg) * kHeads + h, byte = h * D + 2 * lane, hb = 2 * byte;
        float x0 = bf_lo(xk[k]), x1 = bf_hi(xk[k]);
        norm_rope(x0, x1, seq + TOKEN_DEPTH(tr, j), cos_sin, lane, eps);
        u16 k8 = pack_fp8(x0 / k_scale, x1 / k_scale), v8 = pack_fp8(bf_lo(xv[k]) / v_scale, bf_hi(xv[k]) / v_scale);
        if (q_blk == 0 && q_hg % GATED_ATTN_HEAD_SPLIT == 0) {
          size_t dst = (size_t)locs[k] * KVROW + kvh * D + 2 * lane;
          *(u16*)(kc + dst) = k8, *(u16*)(vc + dst) = v8;
        }
        *(u16*)(nk + j * C + swz_k(j, byte / 16) * 16 + byte % 16) = k8;
        *(u32*)(nv + j * 2 * C + swz_v(j, hb / 16) * 16 + hb % 16) = fp8x2_to_f16x2(v8);
      }
    }
    for (int it = tid; it < (16 - tail_n) * C / 16; it += NTHR) {
      int j = tail_n + it / (C / 16), c16 = it % (C / 16);
      *(uint4*)(nk + j * C + c16 * 16) = uint4{};
      *(uint4*)(nv + j * 2 * C + c16 * 32) = *(uint4*)(nv + j * 2 * C + c16 * 32 + 16) = uint4{};
    }
  }
  __syncthreads();

  Warp w;
  w.tg = sub;
  warp_rows(w, gh, warp % GWS, lane);
  tree_rows(w, tr_q);
  warp_start(w, qs + (w.head * kMTiles * 16 + w.mtile * 16 + (lane >> 2)) * 64 + (lane & 3) * 4);
  if (split == 0 && sub == 0) {
    const int mi = lane >> 3, tl7 = lane & 7, tv = tl7 + 8 * (mi & 1);
    int koff = tl7 * C + swz_k(tl7, w.head * 4 + mi) * 16, voff = tv * (2 * C) + swz_v(tv, w.head * 8 + (mi >> 1)) * 16;
    tile_math(w, nk, nv, koff, voff, seq, scale, tail_n);
  }

  for (int i = 0; i < ntiles; ++i) {
    cp_wait<kStages - 2>();
    gbar();
    if (i + kStages - 1 < ntiles) issue(i + kStages - 1);
    issue_idx(i + 2 * kStages - 1);
    cp_commit();
    int slot = i % kStages;
    float sq[kBlockN / 8][4];
    tile_qk_wg<kBlockN>(w, kst + slot * kBlockN * 64, sq);
#pragma unroll
    for (int it = gt; it < kBlockN * 4; it += GT) {
      const int k = it >> 2, c = 2 * (it & 3);
      v_chunk_f16(
          vst + slot * kBlockN * 64 + k * 64 + swz64(k, it & 3) * 16,
          vh + k * 128 + ((c ^ (k & 7)) << 4),
          vh + k * 128 + (((c + 1) ^ (k & 7)) << 4));
    }
    fence_async_smem();
    gbar();
    bool edge = i == ntiles - 1 || (kWindow > 0 && split == 0 && sub == 0 && i == 0);
    tile_math_wg2<kBlockN>(w, sq, vh, g_lo + i * kBlockN, g_hi, seq, scale, edge);
  }
  cp_wait<0>();
  __syncthreads();

  if (TG > 1) {
    float* xs = (float*)sm;
    if (w.tg > 0) {
      float* x = xs + (((warp % UNITS) * (TG - 1) + w.tg - 1) * 32 + lane) * 36;
      for (int dn = 0; dn < 8; ++dn)
        *(float4*)(x + 4 * dn) = make_float4(w.acc[dn][0], w.acc[dn][1], w.acc[dn][2], w.acc[dn][3]);
      *(float4*)(x + 32) = make_float4(w.m[0], w.m[1], w.l[0], w.l[1]);
    }
    __syncthreads();
    if (w.tg == 0) {
      const float* xb = xs + ((warp % UNITS) * (TG - 1) * 32 + lane) * 36;
      float M0 = w.m[0], M1 = w.m[1];
      for (int t = 1; t < TG; ++t) {
        const float2 m = *(const float2*)(xb + (t - 1) * 32 * 36 + 32);
        M0 = fmaxf(M0, m.x), M1 = fmaxf(M1, m.y);
      }
      const float a0 = ex2(w.m[0] - M0), a1 = ex2(w.m[1] - M1);
      w.l[0] *= a0, w.l[1] *= a1;
      scale_acc(w, a0, a1);
      for (int t = 1; t < TG; ++t) {
        const float* x = xb + (t - 1) * 32 * 36;
        const float4 ml = *(const float4*)(x + 32);
        const float b0 = ex2(ml.x - M0), b1 = ex2(ml.y - M1);
        w.l[0] += ml.z * b0, w.l[1] += ml.w * b1;
        for (int dn = 0; dn < 8; ++dn) {
          float4 o = *(const float4*)(x + 4 * dn);
          w.acc[dn][0] += o.x * b0, w.acc[dn][1] += o.y * b0, w.acc[dn][2] += o.z * b1, w.acc[dn][3] += o.w * b1;
        }
      }
      w.m[0] = M0, w.m[1] = M1;
    }
  }
  const int grp = b * ngroups + hg, ks = tail_ks(nsplit);
  float2* ml1 = ws_ml + (size_t)grp * nsplit * RALL;
  float* acc1 = ws_acc + (size_t)grp * nsplit * RALL * D;
  if (w.tg == 0)
    store_partial(w, ml1, acc1, (size_t)split * RALL + w.head * GL, quad_sum(w.l[0]), quad_sum(w.l[1]), true);
#if GATED_ATTN_RAGGED
  int* cg = cnt + ((size_t)(31 - __clz(nsplit)) * cnt_stride + grp * 32);
#else
  int* cg = cnt + grp * 32;
#endif
  const int sl = tail_ticket(cg, nsplit, ks, flag, tid);
  if (sl < 0) return;
  tail_wait(cg, flag, tid);
  slice_merge(ml1, acc1, nsplit, sl, ks, (float*)sm, gsm, out, tok0, q_hg, v_scale, eps, tid, q_lim);
#endif
}

}  // namespace sglang
