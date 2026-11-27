// Muse Spark target-verify attention (q_len 8) over the paged FP8 E4M3 KV cache, for SM90.
// One launch (plus a PDL combine kernel for split layouts) fuses q / k RMSNorm (+ RoPE on sliding layers), the FP8 store
// of the 8 new K / V rows, the E4M3 query cast, causal attention and RMSNorm(out) * sigmoid(gate).
// Kernels (chosen in muse_spark_verify_attn.py):
//   vattn     one KV head per CTA, split-KV, 4 CTAs / SM          sliding B 1..32, full B 1
//   attnv     both KV heads per CTA, producer warpgroup           full B 2..32
// Numerics follow FA3's FP8 forward (FP32 scores, max offset 8, P rounded to E4M3 for the PV wgmma, FP32 accumulation
// and split partials). Pre / post-processing match SGLang's FusedQKNorm and norm_gate roundings,
// so the cache entries written are the ones SGLang writes.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define UNROLL _Pragma("unroll")

namespace muse_spark_verify_attn {
using sglang::bf16_t;
using sglang::bf16x2_t;
using u32 = uint32_t;
using u64 = uint64_t;

// Passed by value; page_table, seq_lens, max_pages first (first constant-cache line).
struct Params {
  const int* page_table;    // [B][max_pages] (entries < 0 read row 0)
  const int* seq_lens;      // [B]: cache lengths incl. the 8-token block
  int max_pages;            // page-table width
  const bf16_t* qkv; // [B * L][(2 Hq + 2 Hkv) * 64]: q heads, k heads, v heads, gate heads
  uint8_t* k_cache;         // FP8 E4M3 [pool rows][Hkv][64]
  uint8_t* v_cache;
  const float* k_scale;
  const float* v_scale;
  const int64_t* cache_loc; // [B * L]: cache rows of the new tokens
  bf16_t* out;       // [B * L][Hq * 64]
  float* ws_o;              // split partials: O rows (FP32)
  float* ws_lse;            // split partials: log2-sum-exp per row
  int B, Hq, Hkv, window, S, mode;   // S: KV splits; mode: split combine (see plan() in Python)
  int cap;                  // attnv: max splits per request (vsplit); 0: S per request
  float rope_theta, sm_scale;   // rope_theta > 0: RoPE on; sm_scale: log2(e) x softmax scale, rounded as FA3 does
  const float* cos_sin;     // RoPE table [max_pos][cos 32 | sin 32] (sliding layers)
  const int* tree;          // [B][8]: depth | ancestor bits << 8 of each block token (a chain: j | (2 << j) - 1 << 8)
};
// block token j of request b may see block token k (tree verify); key positions outside the block: false
SGL_DEVICE bool tree_sees(const Params& p, int b, int j, int k) {
  return (unsigned)k < 8u && (__ldg(p.tree + b * 8 + j) >> (8 + k) & 1);
}

// PTX wrappers
SGL_DEVICE void cp_async16(u32 saddr, const void* g, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(saddr), "l"(g), "r"(src_bytes));
}
// + L2 prefetch of the 128-byte line (the other KV head's CTA reads the other half)
SGL_DEVICE void cp_async16_l2(u32 saddr, const void* g, int src_bytes) {
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;" :: "r"(saddr), "l"(g), "r"(src_bytes));
}
SGL_DEVICE void cp_async16_l2f(u32 saddr, const void* g) {
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" :: "r"(saddr), "l"(g));
}
// L2 evict-first (streamed KV rows)
SGL_DEVICE void cp_async16_ef(u32 saddr, const void* g, u64 pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(saddr), "l"(g), "l"(pol));
}
SGL_DEVICE u64 policy_evict_first() {
  u64 pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol)); return pol;
}
SGL_DEVICE void cp_commit() { asm volatile("cp.async.commit_group;" ::); }
template <int N> SGL_DEVICE void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
SGL_DEVICE void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
SGL_DEVICE void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }
SGL_DEVICE void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
SGL_DEVICE u64 make_desc(u32 saddr) {  // 128B-swizzled, SBO = 1024 B
  u64 d = 0;
  d |= (u64)((saddr & 0x3FFFF) >> 4);
  d |= (u64)1 << 16;
  d |= (u64)(1024 >> 4) << 32;
  d |= (u64)1 << 62;
  return d;
}
// low descriptor word of a 64B-swizzled K-major operand (8-row atoms of 512 B)
SGL_DEVICE u32 desc64_lo(u32 saddr) { return (saddr & 0x3FFFF) >> 4 | (1u << 16); }
#define D32(d) "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
// m64n64k32 E4M3, FP32 accumulator in %0..%31 (D32)
#define WG_FP8 "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
SGL_DEVICE void stsm4t(u32 a, u32 r0, u32 r1, u32 r2, u32 r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
SGL_DEVICE uint4 lds128(u32 a) { uint4 v; asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
// row (64 floats) of rows g / g+8 (h) whose dims 16t..16t+15 sit in o[nd][2h + e] (dim 16t + 2nd + e), scaled by inv
SGL_DEVICE void st_row64(float* row, const float (*o)[4], int h, float inv, int t) {
  float f[16];
  UNROLL for (int nd = 0; nd < 8; ++nd) { f[2 * nd] = o[nd][2 * h] * inv; f[2 * nd + 1] = o[nd][2 * h + 1] * inv; }
  const bool odd = t & 1;
  float r[8];
  UNROLL for (int i = 0; i < 4; ++i) {
    r[i] = __shfl_xor_sync(~0u, odd ? f[i] : f[4 + i], 1);
    r[4 + i] = __shfl_xor_sync(~0u, odd ? f[8 + i] : f[12 + i], 1);
  }
  float* d = row + 32 * (t >> 1) + (odd ? 4 : 0);
  *reinterpret_cast<float4*>(d) = odd ? make_float4(r[0], r[1], r[2], r[3]) : make_float4(f[0], f[1], f[2], f[3]);
  *reinterpret_cast<float4*>(d + 8) = odd ? make_float4(r[4], r[5], r[6], r[7]) : make_float4(f[8], f[9], f[10], f[11]);
  *reinterpret_cast<float4*>(d + 16) = odd ? make_float4(f[4], f[5], f[6], f[7]) : make_float4(r[0], r[1], r[2], r[3]);
  *reinterpret_cast<float4*>(d + 24) = odd ? make_float4(f[12], f[13], f[14], f[15]) : make_float4(r[4], r[5], r[6], r[7]);
}
SGL_DEVICE void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
SGL_DEVICE void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> SGL_DEVICE void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
SGL_DEVICE u32 prmt(u32 a, u32 b, u32 sel) {
  u32 d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}

template <int N> struct ICst { static constexpr int value = N; };
// q / k preprocessing as FusedQKNorm: x * rstd rounded to bf16, interleaved RoPE with SGLang's fp32 table, bf16 again
SGL_DEVICE float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
// (cos, sin) of position pos, pair i
SGL_DEVICE void rope_cs(const Params& p, int pos, int i, float* sp, float* cp) {
  const float* row = p.cos_sin + (size_t)pos * 64;
  *cp = __ldg(row + i);
  *sp = __ldg(row + 32 + i);
}
// (x0, x1) <- (x0 c - x1 s, x0 s + x1 c), contracted into an FMA as Triton does
SGL_DEVICE void rope2(float& x0, float& x1, float c, float s) {
  const float y0 = bf16r(__fmaf_rn(x0, c, -__fmul_rn(x1, s)));
  x1 = bf16r(__fmaf_rn(x0, s, __fmul_rn(x1, c)));
  x0 = y0;
}
// as norm_gate.cuh
SGL_DEVICE float sigmoid_gate(float g) { return __fdividef(1.0f, 1.0f + __expf(-g)); }
SGL_DEVICE uint16_t f2_to_e4m3x2(float lo, float hi) {
  return (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
}
// 8 lanes per 64-dim row: bf16x8 -> fp32, row sum of squares, x * mul -> E4M3
SGL_DEVICE void bf16x8(uint4 raw, float* x) {
  const u32 w[4] = {raw.x, raw.y, raw.z, raw.w};
  UNROLL for (int u = 0; u < 4; ++u) { x[2 * u] = __uint_as_float(w[u] << 16); x[2 * u + 1] = __uint_as_float(w[u] & 0xffff0000u); }
}
SGL_DEVICE float ssq8(const float* x) {
  float ss = 0.f;
  UNROLL for (int u = 0; u < 8; ++u) ss += x[u] * x[u];
  ss += __shfl_xor_sync(~0u, ss, 1);
  ss += __shfl_xor_sync(~0u, ss, 2);
  return ss + __shfl_xor_sync(~0u, ss, 4);
}
SGL_DEVICE uint2 e4m3x8(const float* x, float mul) {
  uint2 q8;
  q8.x = (u32)f2_to_e4m3x2(x[0] * mul, x[1] * mul) | ((u32)f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
  q8.y = (u32)f2_to_e4m3x2(x[4] * mul, x[5] * mul) | ((u32)f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
  return q8;
}
SGL_DEVICE float warp_sum(float v) {
  UNROLL for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  return v;
}
// rstd of a 64-dim row (eps 1e-5); norm8: x * rstd rounded to bf16
SGL_DEVICE float rstd64(float ss) { return rsqrtf(ss * (1.f / 64.f) + 1e-5f); }
SGL_DEVICE void norm8(float* x, float ss) {
  const float rs = rstd64(ss);
  UNROLL for (int u = 0; u < 8; ++u) x[u] = bf16r(x[u] * rs);
}
// attnv splits: request j gets s_j = min(cap, 1 + (S B - B) tiles_j / sum tiles), partials at s_0 + .. + s_(j-1); its first
// ceil(s_j / 2) splits sit in the grid's first half. Warp-wide; b < 0: find the request / split of CTA i (b = -1: idle).
SGL_DEVICE void vsplit(const Params& p, int i, int& b, int& S, int& off, int& split) {
  const int ln = threadIdx.x & 31, nt = ln < p.B ? (max(p.seq_lens[ln], 0) + 63) >> 6 : 0;
  const int tot = max(1, (int)warp_sum((float)nt)), n = p.S * p.B - p.B;
  const int s = ln < p.B ? min(p.cap, 1 + (int)((long long)n * nt / tot)) : 0, h = (s + 1) >> 1;
  int inc = s, ih = h;
  UNROLL for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(~0u, inc, o), w = __shfl_up_sync(~0u, ih, o);
    if (ln >= o) { inc += v; ih += w; }
  }
  const int H = __shfl_sync(~0u, ih, 31), i2 = i - H - (inc - s) + ih;   // CTA i's split if request ln's (2nd half)
  if (b < 0) b = __ffs(__ballot_sync(~0u, i < H ? i >= ih - h && i < ih : i2 >= h && i2 < s)) - 1;
  S = __shfl_sync(~0u, s, max(b, 0));
  off = __shfl_sync(~0u, inc - s, max(b, 0));
  split = __shfl_sync(~0u, i < H ? i - ih + h : i2, max(b, 0));
}

SGL_DEVICE void wg_qk64_f(float* d, u32 la, u32 lb, int acc) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 da, db;\nsetp.ne.b32 p, %34, 0;\nmov.b64 da, {%32, %35};\nmov.b64 db, {%33, %35};"
    WG_FP8 ", da, db, p, 1, 1;\n}\n"
    : D32(d) : "r"(la), "r"(lb), "r"(acc), "n"(0x80000020));
}

// FA3 FP8 softmax (Max_offset = 8): m_r = max_scaled = max(s) sc - 8 (-inf until the row has a key); P = 2^(s sc - m_r) in
// FP32 (<= 256); a new max rescales O and the row sum by 2^(m_old - m_new); the row sum adds FP32 P (per thread, quad_l
// reduces); P is rounded to E4M3 (RN, satfinite) only as the PV wgmma A operand.
// wgmma m64n64 f32 layout: s[4 nb + 2 q + e] = row g + 8 q, column 8 nb + 2 t + e; o[nd][2 q + e] = O, o[8][2 q] = the row sum.
SGL_DEVICE void fa3_rescale(float* m_r, float (*o)[4], int q, float bn) {
  const float alpha = m_r[q] == bn ? 1.f : exp2f(m_r[q] - bn);   // 0 while m_r = -inf
  m_r[q] = bn;
  UNROLL for (int nd = 0; nd < 8; ++nd) { o[nd][2 * q] *= alpha; o[nd][2 * q + 1] *= alpha; }
  o[8][2 * q] *= alpha;
}
// quad-reduced max of row q
SGL_DEVICE float fa3_rowmax(const float* s, int q) {
  float mx = fmaxf(s[2 * q], s[2 * q + 1]);
  UNROLL for (int nb = 1; nb < 8; ++nb) mx = fmaxf(mx, fmaxf(s[4 * nb + 2 * q], s[4 * nb + 2 * q + 1]));
  mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 1));
  return fmaxf(mx, __shfl_xor_sync(~0u, mx, 2));
}
// P against -max_scaled nm0 / nm1 -> E4M3 PV fragments; FP32 row sums added to ls0 / ls1
SGL_DEVICE void fa3_pn(const float* s, float sc, float nm0, float nm1, u32 (*pa)[4], float& ls0, float& ls1) {
  u32 e[8][2];
  UNROLL for (int nb = 0; nb < 8; ++nb) {
    const float p0 = exp2f(fmaf(s[4 * nb + 0], sc, nm0)), p1 = exp2f(fmaf(s[4 * nb + 1], sc, nm0));
    const float p2 = exp2f(fmaf(s[4 * nb + 2], sc, nm1)), p3 = exp2f(fmaf(s[4 * nb + 3], sc, nm1));
    ls0 += p0; ls0 += p1; ls1 += p2; ls1 += p3;
    e[nb][0] = f2_to_e4m3x2(p0, p1);
    e[nb][1] = f2_to_e4m3x2(p2, p3);
    asm volatile("" : "+f"(ls0), "+f"(ls1));   // keep the sums in step (else ptxas holds all 32 P live)
  }
  UNROLL for (int ks = 0; ks < 2; ++ks) {
    pa[ks][0] = e[4 * ks][0] | (e[4 * ks + 1][0] << 16);
    pa[ks][1] = e[4 * ks][1] | (e[4 * ks + 1][1] << 16);
    pa[ks][2] = e[4 * ks + 2][0] | (e[4 * ks + 3][0] << 16);
    pa[ks][3] = e[4 * ks + 2][1] | (e[4 * ks + 3][1] << 16);
  }
}
// sm_f32 (vattn): one online-softmax step per tile; the warp rescales if any row has a new max (others: alpha = 1)
SGL_DEVICE void sm_f32(const float* s, float* m_r, float (*o)[4], float sc, u32 (*pa)[4]) {
  const float bn0 = fmaf(fa3_rowmax(s, 0), sc, -8.f), bn1 = fmaf(fa3_rowmax(s, 1), sc, -8.f);   // FA3: max * scale - Max_offset
  if (__any_sync(~0u, bn0 > m_r[0] || bn1 > m_r[1])) {
    fa3_rescale(m_r, o, 0, fmaxf(m_r[0], bn0));
    fa3_rescale(m_r, o, 1, fmaxf(m_r[1], bn1));
  }
  float ls0 = 0.f, ls1 = 0.f;
  fa3_pn(s, sc, -(m_r[0] == -INFINITY ? 0.f : m_r[0]), -(m_r[1] == -INFINITY ? 0.f : m_r[1]), pa, ls0, ls1);
  o[8][0] += ls0; o[8][2] += ls1;
}
SGL_DEVICE float fa3_lmax(const float* s, int q) {   // this thread's max of row q (no shuffles)
  float a[8];
  UNROLL for (int nb = 0; nb < 8; ++nb) a[nb] = fmaxf(s[4 * nb + 2 * q], s[4 * nb + 2 * q + 1]);
  return fmaxf(fmaxf(fmaxf(a[0], a[1]), fmaxf(a[2], a[3])), fmaxf(fmaxf(a[4], a[5]), fmaxf(a[6], a[7])));
}
SGL_DEVICE float quad_max(float x) {
  x = fmaxf(x, __shfl_xor_sync(~0u, x, 1));
  return fmaxf(x, __shfl_xor_sync(~0u, x, 2));
}
// sm_f32n (attnv): votes on thread-local maxima before the quad shuffles (exact: fmaf(., sc, -8) is monotone), one vote
// per row, -max_scaled cached in nmu, row sums accumulated into o[8]
SGL_DEVICE void sm_f32n(const float* s, float* m_r, float* nmu, float (*o)[4], float sc, u32 (*pa)[4]) {
  const float b0 = fmaf(fa3_lmax(s, 0), sc, -8.f), b1 = fmaf(fa3_lmax(s, 1), sc, -8.f);
  if (__any_sync(~0u, b0 > m_r[0] || b1 > m_r[1])) {
  if (__any_sync(~0u, b0 > m_r[0])) {
    fa3_rescale(m_r, o, 0, fmaxf(m_r[0], quad_max(b0)));
    nmu[0] = m_r[0] == -INFINITY ? 0.f : -m_r[0];
  }
  if (__any_sync(~0u, b1 > m_r[1])) {
    fa3_rescale(m_r, o, 1, fmaxf(m_r[1], quad_max(b1)));
    nmu[1] = m_r[1] == -INFINITY ? 0.f : -m_r[1];
  }
  }
  fa3_pn(s, sc, nmu[0], nmu[1], pa, o[8][0], o[8][2]);
}
// row-sum reduction over the quad (disjoint columns)
SGL_DEVICE void quad_l(float (*o)[4]) {
  UNROLL for (int q = 0; q < 4; q += 2) {
    o[8][q] += __shfl_xor_sync(~0u, o[8][q], 1);
    o[8][q] += __shfl_xor_sync(~0u, o[8][q], 2);
  }
}
SGL_DEVICE void wg_qk_rsd(float* d, const u32* a, u64 db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;"
    WG_FP8 ", {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
    : D32(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
SGL_DEVICE void wg_pv64d(float* d, const u32* a, u64 db) {
  asm volatile(WG_FP8 ", {%32,%33,%34,%35}, %36, 1, 1, 1;\n"
    : D32(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
// O (+)= P V: m64n64k32, A = P (E4M3, registers), B = V^T (E4M3, smem SW64 K-major), FP32 accumulator d[0..31] = o[0..7]
SGL_DEVICE void wg_pv64x(float* d, const u32* a, u32 lb) {
  asm volatile("{\n.reg .b64 db;\nmov.b64 db, {%36, %37};"
    WG_FP8 ", {%32,%33,%34,%35}, db, 1, 1, 1;\n}\n"
    : D32(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lb), "n"(0x80000020));
}
// out = rmsnorm(a * v_scale) * sigmoid(gate), row r = token * 16 + head in the KV pair
template <int L>
SGL_DEVICE void finalize(const Params& p, int b, int kvp, int r, int lane, float a0, float a1, float vscale,
                         bf16x2_t g2) {
  int j = r >> 4, head = kvp * 16 + (r & 15);
  a0 = bf16r(a0 * vscale); a1 = bf16r(a1 * vscale);   // the attention output is bf16 in SGLang
  float ss = warp_sum(a0 * a0 + a1 * a1);
  float rs = rstd64(ss);
  size_t tok = (size_t)(b * L + j);
  float y0 = (a0 * rs) * sigmoid_gate(__bfloat162float(g2.x)), y1 = (a1 * rs) * sigmoid_gate(__bfloat162float(g2.y));
  reinterpret_cast<bf16x2_t*>(p.out + tok * p.Hq * 64 + head * 64)[lane] = __floats2bfloat162_rn(y0, y1);
}
// finalize with sigmoid(gate) precomputed
template <int L>
SGL_DEVICE void finalize_sg(const Params& p, int b, int kvp, int r, int lane, float a0, float a1, float vscale, float sg0, float sg1) {
  const int j = r >> 4, head = kvp * 16 + (r & 15);
  a0 = bf16r(a0 * vscale); a1 = bf16r(a1 * vscale);
  const float rs = rstd64(warp_sum(a0 * a0 + a1 * a1));
  const size_t tok = (size_t)(b * L + j);
  reinterpret_cast<bf16x2_t*>(p.out + tok * p.Hq * 64 + head * 64)[lane] = __floats2bfloat162_rn((a0 * rs) * sg0, (a1 * rs) * sg1);
}

// attnv (full layers): both KV heads per CTA, grid (S, Hkv / 2, B), 2 CTAs / SM, one wave; the first grid half takes the
// first ceil(S/2) splits of every request. Each CTA norms / quantizes its q / new k / new v rows; split 0 stores the new
// K/V rows and tiles holding new tokens are patched in smem (no grid-wide sync). Producer warpgroup 2 gathers tiles;
// consumer warpgroup h (KV head h, 8 tokens x 8 heads) runs QK^T, sm_f32n and PV on FP8 wgmma (V^T transposed in smem).
// FP32 partials -> combine2c / combine_rows (PDL).
template <int L>
struct Cfg {
  static_assert(L == 8, "verify blocks only");
  static constexpr int NW = 12;                 // 2 consumer warpgroups + 1 producer warpgroup
  static constexpr int NPW = 4;                 // producer warps issuing cp.async (the 4 warps of warpgroup 2)
  static constexpr int PREG = 32, CREG = 104;   // setmaxnreg for producer / consumer warpgroups
  static constexpr int STAGGER_NS = 300;        // head start of consumer warpgroup 0
  static constexpr int NT = NW * 32;
  static constexpr int TILE = 64;
  static constexpr int STAGES = 3;
  static constexpr int RING = 2 * STAGES;
  static constexpr int STAGE_BYTES = TILE * 256;
  static constexpr int R = L * 16;            // query rows per CTA (L tokens x 16 heads)
  // shared memory: [stages][fp8 V^T tiles | fp8 Q tile][page-table ring][new K / V rows]
  static constexpr size_t OFF_VH = (size_t)STAGES * STAGE_BYTES;
  static constexpr size_t VH_BYTES = 20480;  // V^T (head h at 8192 h); prologue: staged qkv rows
  static constexpr size_t OFF_QS = OFF_VH + VH_BYTES;
  static constexpr size_t QS_BYTES = 64 * 128;
  static constexpr size_t OFF_RING = OFF_QS + QS_BYTES;
  static constexpr size_t MAIN_END = OFF_RING + (size_t)RING * TILE * 4;   // page-table ring
  static constexpr size_t IN_BYTES = (size_t)(R + 4 * L) * 128;      // staged qkv rows
  static constexpr size_t OFF_TAIL = MAIN_END + (size_t)L * 256;
  // staged rows use the idle V^T buffers so the KV gathers can go out first
  static constexpr size_t OFF_IN = OFF_VH;
  static_assert(IN_BYTES <= VH_BYTES, "verify stages the qkv rows in the idle V^T buffers");
  static constexpr size_t SMEM = 1024 + OFF_TAIL;
  static_assert(SMEM <= 115712, "2 CTAs / SM");
};

template <int L>
__global__ void __launch_bounds__(Cfg<L>::NT, 2) attnv_kernel(Params p) {
  using C = Cfg<L>;
  constexpr int NT = C::NT, R = C::R, TILE = C::TILE, STAGES = C::STAGES, RING = C::RING;
  constexpr int STAGE_BYTES = C::STAGE_BYTES;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - ((u32)__cvta_generic_to_shared(smem_raw) & 1023)) & 1023);
  uint8_t* s_tiles = smem;                                           // STAGES x (K tile | V tile), fp8
  int* s_idx = reinterpret_cast<int*>(smem + C::OFF_RING);           // RING x TILE page-table entries
  uint8_t* s_knew = smem + C::MAIN_END;                              // [L][128] fp8
  uint8_t* s_vnew = s_knew + L * 128;                                // [L][128] fp8
  bf16_t* s_in = reinterpret_cast<bf16_t*>(smem + C::OFF_IN);  // [R + 4L][64] qkv rows (prologue only)

  int b = -1, pS, ws_off, split;
  vsplit(p, blockIdx.x + p.S * blockIdx.z, b, pS, ws_off, split);
  if (b < 0) return;
  const int seq = p.seq_lens[b] - 8;
  const int kvp = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  constexpr int Hq = 16, Hkv = 2;   // tp8 heads (host-checked)
  const int row_len = (2 * Hq + 2 * Hkv) * 64;
  if (split == 0 && tid < R) {   // gate rows for the combine -> L2
    const int j = tid >> 4, head = kvp * 16 + (tid & 15);
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p.qkv + (size_t)(b * L + j) * row_len + (Hq + 2 * Hkv) * 64 + head * 64));
  }
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const int cache_stride = Hkv * 64;  // bytes per cached token
  int lim_t1 = 0, lim_hi = 0, lo = 0, hi = 0, n_tiles = 0, t0 = 0, t1 = 0, nt = 0;

  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  const u32 s_base = (u32)__cvta_generic_to_shared(s_tiles);
  const u32 s_idx_base = (u32)__cvta_generic_to_shared(s_idx);
  // producer warp pw (8 .. 8 + NPW - 1) loads tokens PT*pw .. PT*pw+PT-1; page-table entries -> ring via cp.async
  const int wt = tid & 127;   // thread in the consumer warpgroup
  const int pw = warp - 8;
  constexpr int NPW = C::NPW, PT = 64 / NPW;
  auto p_idx_issue = [&](int tile) {
    if (lane < PT) {
      int e = lane + PT * pw;
      int a = lo + tile * TILE;
      int pg = a + e;
      int lp = min(a + TILE, lim_hi) - 1;
      bool ok = tile < lim_t1 && pg <= lp;
      const int* src = ptab + (ok ? pg : 0);
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                   ::"r"(s_idx_base + ((tile % RING) * TILE + e) * 4), "l"(src), "r"(ok ? 4 : 0));
    }
  };
  // fast path (whole tile): lane copies chunk lane & 7 of tokens PT pw + 16 i + 4 (lane >> 3) + j (entries: one 16-byte load)
  u32 pdst[PT / 16][4];
  UNROLL for (int i = 0; i < PT / 16; ++i)
    UNROLL for (int j = 0; j < 4; ++j) {
      const int tok = PT * pw + 16 * i + 4 * (lane >> 3) + j;
      pdst[i][j] = s_base + tok * 128 + (((lane & 7) ^ (tok & 7)) << 4);
    }
  auto p_data_issue = [&](int tile) {
    if (tile >= t1) return;
    const int stage = tile % STAGES;
    const int* idx = s_idx + (tile % RING) * TILE;
    const int a = lo + tile * TILE;
    const int c = lane & 7;
    if (a + TILE <= hi) {
      const uint8_t* kb = p.k_cache + kvp * 128 + c * 16;
      const uint8_t* vb = p.v_cache + kvp * 128 + c * 16;
      const u32 so = stage * STAGE_BYTES;
      const u64 pol = policy_evict_first();
      UNROLL for (int i = 0; i < PT / 16; ++i) {
        const int4 r4 = *reinterpret_cast<const int4*>(idx + PT * pw + 16 * i + 4 * (lane >> 3));
        const int rr[4] = {r4.x, r4.y, r4.z, r4.w};
        UNROLL for (int j = 0; j < 4; ++j) {
          const size_t off = (size_t)(u32)max(rr[j], 0) * (u32)cache_stride;
          cp_async16_ef(pdst[i][j] + so, kb + off, pol);
          cp_async16_ef(pdst[i][j] + so + TILE * 128, vb + off, pol);
        }
      }
      return;
    }
#pragma unroll 1
    for (int k = (PT / 4) * pw; k < (PT / 4) * (pw + 1); ++k) {
      int tok = (lane >> 3) + 4 * k;
      int pos = a + tok;
      bool ok = pos < hi;
      size_t off = 0;
      if (ok) off = (size_t)(long long)max(idx[tok], 0) * cache_stride;
      u32 sk = s_base + stage * STAGE_BYTES + tok * 128 + ((c ^ (tok & 7)) << 4);
      cp_async16(sk, p.k_cache + kvp * 128 + c * 16 + off, ok ? 16 : 0);
      cp_async16(sk + TILE * 128, p.v_cache + kvp * 128 + c * 16 + off, ok ? 16 : 0);
    }
  };
  auto idx_issue = [&](int tile) { if (warp >= 8 && warp < 8 + NPW) p_idx_issue(tile); };
  auto data_issue = [&](int tile) { if (warp >= 8 && warp < 8 + NPW) p_data_issue(tile); };

  // prologue: stage this CTA's qkv rows
  constexpr int NROWS = R + 4 * L;  // query heads of this KV pair, then new keys, then new values
  {
    const u32 s_in_base = (u32)__cvta_generic_to_shared(s_in);
#pragma unroll 1
    for (int i = tid; i < NROWS * 8; i += NT) {
      int r = i >> 3, c = i & 7;
      int j, col;
      if (r < R) { j = r >> 4; col = kvp * 16 + (r & 15); }
      else if (r < R + 2 * L) { int rr = r - R; j = rr >> 1; col = Hq + kvp * 2 + (rr & 1); }
      else { int rr = r - R - 2 * L; j = rr >> 1; col = Hq + Hkv + kvp * 2 + (rr & 1); }
      cp_async16(s_in_base + r * 128 + c * 16, p.qkv + (size_t)(b * L + j) * row_len + col * 64 + c * 8, 16);
    }
  }

  hi = seq + L;
  n_tiles = (hi - lo + TILE - 1) / TILE;
  {   // first-half splits get FW / 256 shares of the tiles, the second-half ones 256 - FW
    const int h = (pS + 1) >> 1;
    const unsigned FW = p.S > 32 ? 128u : h >= 8 ? 148u : 144u, den = h * FW + (pS - h) * (256u - FW);
    auto bnd = [&](int j) -> int {
      const unsigned w = j <= h ? (unsigned)j * FW : h * FW + (unsigned)(j - h) * (256u - FW);
      return (int)((unsigned long long)w * (unsigned)n_tiles / den);
    };
    t0 = bnd(split); t1 = bnd(split + 1);
  }
  nt = max(0, t1 - t0);
  lim_t1 = t1; lim_hi = hi;
#pragma unroll 1
  for (int s = 0; s < STAGES - 1; ++s) idx_issue(t0 + s);
  cp_commit();
  cp_wait<0>();
  __syncthreads();  // page-table entries and the qkv rows have landed

  // prime the data pipeline: the KV round trip overlaps the q/k/v normalization
#pragma unroll 1
  for (int s = 0; s < STAGES - 1; ++s) {
    data_issue(t0 + s);
    idx_issue(t0 + s + STAGES - 1);
    if constexpr (L == 8) {   // the first 16-byte page-table batch
      if (s == STAGES - 2) {
        const int tb = (t0 + 2) / 3 * 3;
        for (int tl = t0 + 2 * (STAGES - 1); tl < tb + 2 * (STAGES - 1); ++tl) idx_issue(tl);
      }
    }
    cp_commit();
  }

  __syncwarp();
  // 8 lanes per row, 4 rows per warp per pass (full layers: no RoPE)
  const int sl = lane & 7, rsub = lane >> 3;
  constexpr int RPI = C::NW * 4;  // rows per iteration
  // new K/V rows: only split 0 (cache store) and the CTA holding the new tokens
  const int nrows = (split == 0 || lo + t1 * TILE > seq) ? NROWS : R;
#pragma unroll 1
  for (int r0 = 0; r0 < nrows; r0 += RPI) {
    if (r0 + warp * 4 >= nrows) continue;   // warp-uniform (nrows is a multiple of 4)
    const int r = r0 + warp * 4 + rsub;
    float x[8];
    bf16x8(*reinterpret_cast<const uint4*>(s_in + r * 64 + sl * 8), x);
    int j, kind;  // 0: query row, 1: new key row, 2: new value row
    if (r < R) { j = r >> 4; kind = 0; }
    else if (r < R + 2 * L) { j = (r - R) >> 1; kind = 1; }
    else { j = (r - R - 2 * L) >> 1; kind = 2; }
    const float ss = ssq8(x);
    float mul;
    if (kind < 2) {
      norm8(x, ss);
      mul = kind == 0 ? 1.f : 1.f / kscale;
    } else {
      mul = 1.f / vscale;
    }
    const uint2 q8 = e4m3x8(x, mul);
    uint8_t* dst;
    if (kind == 0) {   // wgmma A tile: row m = j*8 + head-in-group, bytes (KV head)*64 + dim, 128B-swizzled
      const int hl = r & 15, m = j * 8 + (hl & 7), byte = (hl >> 3) * 64 + 8 * sl;
      dst = smem + C::OFF_QS + m * 128 + (((byte >> 4) ^ (m & 7)) << 4) + (byte & 15);
    } else {
      const int h = kind == 1 ? ((r - R) & 1) : ((r - R - 2 * L) & 1);
      dst = (kind == 1 ? s_knew : s_vnew) + j * 128 + h * 64 + sl * 8;
    }
    *reinterpret_cast<uint2*>(dst) = q8;
  }
  fence_async();
  __syncthreads();  // Q, s_knew, s_vnew ready

  static_assert(L * 16 <= NT, "one row chunk per thread");
  if (split == 0 && tid < L * 16) {
    {
      const int i = tid;
      int j = i >> 4, c = i & 15;
      int64_t row = p.cache_loc[b * L + j];
      uint8_t* dst = (c < 8 ? p.k_cache : p.v_cache) + (size_t)row * cache_stride + kvp * 128 + (c & 7) * 16;
      const uint8_t* src = (c < 8 ? s_knew : s_vnew) + j * 128 + (c & 7) * 16;
      *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
    }
  }

  const float sc = p.sm_scale * kscale;
  constexpr int NQ = 4;  // softmax rows (m-tile, g / g+8)
  float m_r[NQ], l_r[NQ];
  float nmu[2] = {0.f, 0.f};   // verify: -max_scaled (0 while the row has no key)
  UNROLL for (int q = 0; q < NQ; ++q) { m_r[q] = -INFINITY; l_r[q] = 0.f; }

  const int vh = warp >> 2;   // the consumer warpgroup's KV head
  // accumulators: O [dim block nd][4]: c0,c1 = row 16 wl + g, dims (2t)*8 + nd, (2t+1)*8 + nd; c2,c3 = row + 8;
  // o[8][0] / o[8][2] = the FP32 row sums of P (FA3's row_sum)
  constexpr int NO = 9;
  float o[NO][4];
  UNROLL for (int x = 0; x < NO; ++x) o[x][0] = o[x][1] = o[x][2] = o[x][3] = 0.f;
  // verify: warpgroup vh owns KV head vh's 64 query rows m = 16*wl + g (+8) <-> token 2wl (+1), head g
  const int wl = warp & 3;
  const u32 qs_addr = (u32)__cvta_generic_to_shared(smem + C::OFF_QS) + vh * 64;

  {
    // warp-specialized: producers gather and patch tiles, consumers (one warpgroup per KV head) compute; FULL / EMPTY named barriers
    constexpr int NB = 256 + 32 * NPW;        // threads taking part in every EMPTY barrier
    // FULL: one per (stage, consumer warpgroup) so the two run out of phase; EMPTY: one per stage
    auto FULL = [](int tile, int w) { return 1 + 2 * (tile % STAGES) + w; };
    auto EMPTY = [](int tile) { return 1 + 2 * STAGES + tile % STAGES; };
    constexpr int NF = 32 * NPW + 128;
    if (warp >= 8) {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(C::PREG));
      // producers: each warp waits for its own copies, patches its new tokens, arrives on FULL
      int r_iss = (t0 + STAGES - 1) % RING;
      const uint8_t* kpl = p.k_cache + kvp * 128 + (lane & 7) * 16;
      const uint8_t* vpl = p.v_cache + kvp * 128 + (lane & 7) * 16;
      const u64 pol = policy_evict_first();
      const int* idxl = s_idx + PT * pw + 4 * (lane >> 3);
      const int tfast = min(t1, hi >= lo ? (hi - lo) / TILE : 0);   // tl < tfast <=> tl < t1 && lo + (tl + 1) TILE <= hi
      // 16-byte page-table batches: at tile 3m, tiles 3m + 4 .. 3m + 6 (ring slots alternate between two values)
      const int tb_v = (t0 + 2) / 3 * 3, pg_v = lo + (tb_v + 4 + (lane >> 2)) * TILE + PT * pw + 4 * (lane & 3);
      const int* pp_v = ptab + pg_v;
      int rem_v = (lim_hi - pg_v) * 4;
      u32 sd_v = s_idx_base + (((tb_v + 4 + (lane >> 2)) % RING) * TILE + PT * pw + 4 * (lane & 3)) * 4;
      const u32 sd_x = sd_v ^ (s_idx_base + (((tb_v + 7 + (lane >> 2)) % RING) * TILE + PT * pw + 4 * (lane & 3)) * 4);
      auto pbody = [&](const int it, auto stc) {
        constexpr int SC_ = decltype(stc)::value, SI_ = (SC_ + STAGES - 1) % STAGES;
        const int tile = t0 + it;
        cp_wait<STAGES - 2>();
        const int tstart = lo + tile * TILE;
        uint8_t* sK = s_tiles + SC_ * STAGE_BYTES;
        if (tstart + TILE > seq) {
          for (int i = lane; i < L * 16; i += 32) {
            int j = i >> 4, c = i & 15;
            int tok = seq + j - tstart;
            if (tok >= 0 && tok < TILE && tok / PT == pw) {
              const uint8_t* src = (c < 8 ? s_knew : s_vnew) + j * 128 + (c & 7) * 16;
              uint8_t* dst = sK + (c < 8 ? 0 : TILE * 128) + tok * 128 + (((c & 7) ^ (tok & 7)) << 4);
              *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
            }
          }
          __syncwarp();
        }
        fence_async();
        bar_arrive(1 + 2 * SC_, NF);
        bar_arrive(2 + 2 * SC_, NF);
        if (it >= 1) bar_sync(1 + 2 * STAGES + SI_, NB);   // consumers done with tile-1's stage (= tile+2's)
        {
          const int tl = tile + STAGES - 1;
          if (tl < tfast) {
            const int4 r4 = *reinterpret_cast<const int4*>(idxl + r_iss * TILE);
            const u32 so = SI_ * STAGE_BYTES;
            const int rr[4] = {r4.x, r4.y, r4.z, r4.w};
            UNROLL for (int j = 0; j < 4; ++j) {
              const u32 off = (u32)max(rr[j], 0) * (u32)cache_stride;
              cp_async16_ef(pdst[0][j] + so, kpl + off, pol);
              cp_async16_ef(pdst[0][j] + so + TILE * 128, vpl + off, pol);
            }
          } else {
            p_data_issue(tl);
          }
        }
        if constexpr (SC_ == 0) {
          if (lane < 12) {
            const int bytes = min(16, max(0, rem_v));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::"r"(sd_v), "l"(bytes > 0 ? pp_v : ptab), "r"(bytes));
          }
          rem_v -= 3 * TILE * 4; pp_v += 3 * TILE; sd_v ^= sd_x;
        }
        cp_commit();
        r_iss = r_iss == RING - 1 ? 0 : r_iss + 1;
            };
      if (nt > 0) {
        int it = 0;
        switch (t0 % STAGES) {
          for (;;) {
            case 0: pbody(it, ICst<0>()); if (++it >= nt) break;
            case 1: pbody(it, ICst<1>()); if (++it >= nt) break;
            default: pbody(it, ICst<2>()); if (++it >= nt) break;
          }
        }
      }
      if (nt > 0) bar_sync(EMPTY(t0 + nt - 1), NB);
      cp_wait<0>();
      return;   // the consumer warpgroups do the epilogue
    } else {
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(C::CREG));
      u32 dq0 = __shfl_sync(~0u, (u32)make_desc(qs_addr), 0);
      u32 dk0 = __shfl_sync(~0u, (u32)make_desc(s_base + vh * 64), 0);
      // this head's V^T (fp8, SW64 K-major, 64 rows = dims) at OFF_VH + 8 KB * vh
      uint8_t* vtp = smem + C::OFF_VH + vh * 8192;
      u32 dv0 = __shfl_sync(~0u, ((u32)__cvta_generic_to_shared(vtp) & 0x3FFFF) >> 4 | (1u << 16), 0);
      const u64 hK = (u64)(__shfl_sync(~0u, 0x40000040u, 0)) << 32, hV = (u64)(__shfl_sync(~0u, 0x80000020u | ((u32)seq >> 31), 0)) << 32;
      u64 dKs[3][2], dVs[2];
      UNROLL for (int s = 0; s < 3; ++s)
        UNROLL for (int k = 0; k < 2; ++k) dKs[s][k] = hK | (u64)(dk0 + (u32)((s * STAGE_BYTES) >> 4) + 2 * k);
      dVs[0] = hV | dv0; dVs[1] = hV | (dv0 + 2);
      fence_async();
      // V^T: thread (c = lane >> 2, j = lane & 3) loads dims 16j..16j+15 of tokens T0 = 16 wl + 2 (c >> 1) + 8 (c & 1)
      // and T0 + 1 (k-slots 2c, 2c+1 of this warp's 16-key chunk wl, matching the P fragment order), pairs bytes and
      // stores 8 transposed 8x8 b16 matrices (V^T rows 8G..8G+7, G = 2 i + h <-> dims 16 j' + 4 i + 2 h + e)
      const int smc = (wt & 31) >> 2, smj = wt & 3;
      const int T0 = 16 * wl + 2 * (smc >> 1) + 8 * (smc & 1);
      const u32 vsA = (u32)__cvta_generic_to_shared(s_tiles) + TILE * 128 + T0 * 128 + (((4 * vh + smj) ^ (T0 & 7)) << 4);
      const u32 vsB = (u32)__cvta_generic_to_shared(s_tiles) + TILE * 128 + (T0 + 1) * 128 + (((4 * vh + smj) ^ ((T0 + 1) & 7)) << 4);
      const int sL = wt & 31, sr = sL & 7;
      const u32 vtA = (u32)__cvta_generic_to_shared(vtp) + 512 * (sL >> 3) + 64 * sr + ((wl ^ ((sr >> 1) & 3)) << 4);
      // this warp's Q fragments (loop-invariant): rows m = 16 wl + g (+8), bytes vh*64 + 32 kk + 16 hk + 4t
      u32 qa[2][4];
      UNROLL for (int kk = 0; kk < 2; ++kk)
        UNROLL for (int x = 0; x < 4; ++x) {
          const int m = 16 * wl + g + 8 * (x & 1), byte = vh * 64 + 32 * kk + 16 * (x >> 1) + 4 * t;
          qa[kk][x] = *reinterpret_cast<const u32*>(smem + C::OFF_QS + m * 128 + (((byte >> 4) ^ (m & 7)) << 4) + (byte & 15));
        }
      if (vh == 1) __nanosleep(C::STAGGER_NS);   // run the two consumer warpgroups out of phase
      u32 vsAx = vsA, vsBx = vsB, vtAx = vtA;
      static_assert(STAGES == 3, "u3: three bodies");
      const int it_m = (seq + 1 - lo) / TILE - t0;   // first iteration whose tile reaches the block's own tokens (lo <= seq)
      int fbar = __shfl_sync(~0u, 1 + vh, 0), vbar = __shfl_sync(~0u, 1 + 3 * STAGES + vh, 0);
      auto body = [&](const int it, auto stc) {
        constexpr int stage = decltype(stc)::value;
        const int tile = t0 + it;
        const int tstart = lo + tile * TILE;
          asm volatile("" : "+r"(vsAx), "+r"(vsBx), "+r"(vtAx), "+r"(fbar), "+r"(vbar));
        bar_sync(fbar + 2 * stage, NF);
        float sacc[32];
        asm volatile("" : "+r"(qa[0][0]), "+r"(qa[0][1]), "+r"(qa[0][2]), "+r"(qa[0][3]), "+r"(qa[1][0]), "+r"(qa[1][1]), "+r"(qa[1][2]), "+r"(qa[1][3]));
        wg_fence();
        wg_qk_rsd(sacc, qa[0], dKs[stage][0], 0);
        wg_qk_rsd(sacc, qa[1], dKs[stage][1], 1);
        wg_commit();
        {
          const uint4 a = lds128(vsAx + stage * STAGE_BYTES), b = lds128(vsBx + stage * STAGE_BYTES);
          stsm4t(vtAx, prmt(a.x, b.x, 0x5140), prmt(a.x, b.x, 0x7362), prmt(a.y, b.y, 0x5140), prmt(a.y, b.y, 0x7362));
          stsm4t(vtAx + 2048, prmt(a.z, b.z, 0x5140), prmt(a.z, b.z, 0x7362), prmt(a.w, b.w, 0x5140), prmt(a.w, b.w, 0x7362));
        }
        wg_wait<0>();
        bar_arrive(1 + 2 * STAGES + stage, NB);
        if (it >= it_m) {   // causal mask of the block's own tokens (tstart + TILE > seq + 1)
          UNROLL for (int nb = 0; nb < 8; ++nb)
            UNROLL for (int c = 0; c < 4; ++c) {
              const int pos = tstart + nb * 8 + 2 * t + (c & 1);
              const bool ok = pos < seq || tree_sees(p, b, 2 * wl + (c >> 1), pos - seq);
              if (!ok) sacc[nb * 4 + c] = -INFINITY;
            }
        }
        u32 pa[2][4];
        sm_f32n(sacc, m_r, nmu, o, sc, pa);
        fence_async();
        bar_sync(vbar, 128);   // this head's V^T tile is complete
        wg_fence();
        wg_pv64d(&o[0][0], pa[0], dVs[0]);
        wg_pv64d(&o[0][0], pa[1], dVs[1]);
        wg_commit();
        wg_wait<0>();
      };
      if (nt > 0) {
        int it = 0;
        switch (t0 % STAGES) {
          for (;;) {
            case 0: body(it, ICst<0>()); if (++it >= nt) break;
            case 1: body(it, ICst<1>()); if (++it >= nt) break;
            default: body(it, ICst<2>()); if (++it >= nt) break;
          }
        }
      }
      quad_l(o);
      l_r[0] = o[8][0]; l_r[1] = o[8][2];
    }
  }
  asm volatile("griddepcontrol.launch_dependents;" ::);   // PDL: let the combine kernel start
  // split partials straight from registers (consumer warps; the producers have returned)
  const size_t ws_base = (size_t)ws_off * R;   // Hkv / 2 = 1 KV-head pair
  UNROLL for (int h = 0; h < 2; ++h) {
    const int r = (2 * wl) * 16 + vh * 8 + g + 16 * h;
    const float lsum = l_r[h], M = m_r[h];
    const float inv = lsum > 0.f ? 1.f / lsum : 0.f;
    const size_t idx = ws_base + (size_t)split * R + r;
    st_row64(p.ws_o + idx * 64, o, h, inv, t);
    if (t == 0) p.ws_lse[idx] = (lsum > 0.f && M != -INFINITY) ? M + log2f(lsum) : -INFINITY;
  }

}
SGL_DEVICE float max_rx(float m) {   // warp max via ordered-int REDUX (exact for non-NaN)
  const u32 ub = __float_as_uint(m), key = (ub & 0x80000000u) ? ~ub : (ub | 0x80000000u);
  const u32 km = __reduce_max_sync(~0u, key);
  return __uint_as_float((km & 0x80000000u) ? (km & 0x7fffffffu) : ~km);
}
// mode 2 (S > 32): one CTA per row
template <int L, int NP>
__global__ void __launch_bounds__(256) combine2c_kernel(Params p) {
  constexpr int R = L * 16;
  __shared__ float s_w[256];
  __shared__ __align__(16) float s_red[16][64];
  const int r = blockIdx.x, kvp = blockIdx.y, b = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, q = tid & 15, sg = tid >> 4;
  int S = p.S, bb = b, off = (b * (p.Hkv / 2) + kvp) * S;
  if (p.cap) vsplit(p, 0, bb, S, off, bb);   // attnv's length-balanced splits
  const size_t ws_base = (size_t)off * R;
  const float4* wo = reinterpret_cast<const float4*>(p.ws_o + (ws_base + r) * 64) + q;
  float gs0, gs1;
  {
    const int row_len = (2 * p.Hq + 2 * p.Hkv) * 64, gate_off = (p.Hq + 2 * p.Hkv) * 64;
    const int j = r >> 4, head = kvp * 16 + (r & 15);
    const bf16x2_t g2 = reinterpret_cast<const bf16x2_t*>(p.qkv + (size_t)(b * L + j) * row_len + gate_off + head * 64)[lane];
    gs0 = sigmoid_gate(__bfloat162float(g2.x));
    gs1 = sigmoid_gate(__bfloat162float(g2.y));
  }
  const float vscale = *p.v_scale;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  float4 v[NP];
  UNROLL for (int u = 0; u < NP; ++u) {
    const int sp = sg + 16 * u;
    v[u] = sp < S ? __ldcg(wo + (size_t)sp * R * 16) : make_float4(0.f, 0.f, 0.f, 0.f);
  }
  s_w[tid] = tid < S ? __ldcg(p.ws_lse + ws_base + (size_t)tid * R + r) : -INFINITY;
  __syncthreads();
  float l = 0.f;
  if (warp == 0) {
    float x[8], M = -INFINITY;
    UNROLL for (int i = 0; i < 8; ++i) { x[i] = s_w[lane + 32 * i]; M = fmaxf(M, x[i]); }
    UNROLL for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(~0u, M, o));
    const float Ms = M == -INFINITY ? 0.f : M;
    UNROLL for (int i = 0; i < 8; ++i) { const float w = exp2f(x[i] - Ms); s_w[lane + 32 * i] = w; l += w; }
  }
  __syncthreads();
  l = warp_sum(l);   // every warp (0 outside warp 0)
  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
  UNROLL for (int u = 0; u < NP; ++u) {
    const float w = s_w[(sg + 16 * u) & 255];
    a.x += w * v[u].x; a.y += w * v[u].y; a.z += w * v[u].z; a.w += w * v[u].w;
  }
  *reinterpret_cast<float4*>(&s_red[sg][4 * q]) = a;
  __syncthreads();
  if (warp == 0) {
    float x0 = 0.f, x1 = 0.f;
    UNROLL for (int g = 0; g < 16; ++g) { const float2 t2 = *reinterpret_cast<const float2*>(&s_red[g][2 * lane]); x0 += t2.x; x1 += t2.y; }
    const float inv = l > 0.f ? 1.f / l : 0.f;
    finalize_sg<L>(p, b, kvp, r, lane, x0 * inv, x1 * inv, vscale, gs0, gs1);
  }
}
// mode 3 (S <= 32): one CTA per 16 rows, 2 rows per warp. PRE (S <= 16): REDUX lse max, sigmoids before the wait
template <int L, int NB, bool PRE>
__global__ void __launch_bounds__(256) combine_rows_kernel(Params p) {
  constexpr int R = L * 16;
  const int kvp = blockIdx.y, b = blockIdx.z;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r0 = blockIdx.x * 16 + warp * 2;
  bf16x2_t g2[2];
  float gs[2][2];
  {
    const int row_len = (2 * p.Hq + 2 * p.Hkv) * 64, gate_off = (p.Hq + 2 * p.Hkv) * 64;
    UNROLL for (int i = 0; i < 2; ++i) {
      int r = r0 + i, j = r >> 4, head = kvp * 16 + (r & 15);
      g2[i] = reinterpret_cast<const bf16x2_t*>(p.qkv + (size_t)(b * L + j) * row_len + gate_off + head * 64)[lane];
      if constexpr (PRE) {
        gs[i][0] = sigmoid_gate(__bfloat162float(g2[i].x));
        gs[i][1] = sigmoid_gate(__bfloat162float(g2[i].y));
      }
    }
  }
  const float vscale = *p.v_scale;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  int S = p.S, bb = b, off = (b * (p.Hkv / 2) + kvp) * S;
  if (p.cap) vsplit(p, 0, bb, S, off, bb);   // attnv's length-balanced splits
  const size_t ws_base = (size_t)off * R;
  float2 v[2][8];
  auto load_batch = [&](int s0) {
    UNROLL for (int u = 0; u < 8; ++u)
      UNROLL for (int i = 0; i < 2; ++i)
        v[i][u] = s0 + u < S ? __ldcg(reinterpret_cast<const float2*>(p.ws_o + (ws_base + (size_t)(s0 + u) * R + r0 + i) * 64) + lane)
                             : make_float2(0.f, 0.f);
  };
  load_batch(0);
  float lse[2];
  UNROLL for (int i = 0; i < 2; ++i) lse[i] = lane < S ? __ldcg(p.ws_lse + ws_base + (size_t)lane * R + r0 + i) : -INFINITY;
  float w[2], inv[2], a0[2] = {0.f, 0.f}, a1[2] = {0.f, 0.f};
  UNROLL for (int i = 0; i < 2; ++i) {
    float M = lse[i];
    if constexpr (PRE) {
      M = max_rx(M);
    } else {
      UNROLL for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(~0u, M, o));
    }
    w[i] = lane < S ? exp2f(lse[i] - (M == -INFINITY ? 0.f : M)) : 0.f;
    inv[i] = 1.f / warp_sum(w[i]);
  }
  auto acc_batch = [&](int s0) {
    UNROLL for (int u = 0; u < 8; ++u)
      UNROLL for (int i = 0; i < 2; ++i) {
        float wu = __shfl_sync(~0u, w[i], (s0 + u) & 31);
        a0[i] += wu * v[i][u].x; a1[i] += wu * v[i][u].y;
      }
  };
  acc_batch(0);
  UNROLL for (int nb = 1; nb < NB; ++nb) {
    if (nb * 8 < S) { load_batch(nb * 8); acc_batch(nb * 8); }
  }
  UNROLL for (int i = 0; i < 2; ++i) {
    if constexpr (PRE) finalize_sg<L>(p, b, kvp, r0 + i, lane, a0[i] * inv[i], a1[i] * inv[i], vscale, gs[i][0], gs[i][1]);
    else finalize<L>(p, b, kvp, r0 + i, lane, a0[i] * inv[i], a1[i] * inv[i], vscale, g2[i]);
  }
}
// vattn: one KV head per CTA, grid (S, Hkv, B), 4 CTAs / SM. Warps 0-3 consume (8 tokens x 8 heads, as attnv with sm_f32);
// warp 4 produces. smem: 3 stages x [K (SW64) | V], V^T (+ 2 KB spare), Q (SW64), page-table ring, new K/V rows.
struct V1C {
  static constexpr int L = 8, TILE = 64, STAGES = 3, RING = 2 * STAGES, NT = 160;
  static constexpr int KB = TILE * 64;
  static constexpr int STAGE_BYTES = 2 * KB;
  static constexpr int OFF_VH = STAGES * STAGE_BYTES;
  static constexpr int OFF_VSP = OFF_VH + TILE * 128;   // 2 KB past the V^T region (staging only)
  static constexpr int OFF_QS = OFF_VSP + 2048;
  static constexpr int OFF_RING = OFF_QS + 4096;
  static constexpr int OFF_KNEW = OFF_RING + RING * TILE * 4;
  static constexpr int OFF_VNEW = OFF_KNEW + L * 64;
  static constexpr int END = OFF_VNEW + L * 64;
  static constexpr int NROWS = 64 + 2 * L;                 // staged rows: 64 query, 8 new key, 8 new value
  static constexpr int OFF_IN = OFF_VH;   // idle V^T region
  static constexpr int SMEM = END + 7 * 2048 + 1024;
  static_assert(OFF_IN + NROWS * 128 <= OFF_QS, "staged rows fit in the V^T region");
};
__global__ void __launch_bounds__(V1C::NT, 4) vattn_kernel(Params p) {
  const int pS = p.S, pwin = p.window;
  using C = V1C;
  constexpr int L = C::L, TILE = C::TILE, STAGES = C::STAGES, RING = C::RING, R = L * 16;
  constexpr int STAGE_BYTES = C::STAGE_BYTES, NROWS = C::NROWS;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - ((u32)__cvta_generic_to_shared(smem_raw) & 1023)) & 1023);
  uint8_t* s_tiles = smem;
  int* s_idx = reinterpret_cast<int*>(smem + C::OFF_RING);
  uint8_t* s_knew = smem + C::OFF_KNEW;
  uint8_t* s_vnew = smem + C::OFF_VNEW;
  bf16_t* s_in = reinterpret_cast<bf16_t*>(smem + C::OFF_IN);

  if (p.mode == 2) asm volatile("griddepcontrol.launch_dependents;" ::);
  const int split = blockIdx.x, kvh = blockIdx.y, b = blockIdx.z;
  const int kvp = kvh >> 1, hl = kvh & 1;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int Hq = p.Hq, Hkv = p.Hkv;
  const int row_len = (2 * Hq + 2 * Hkv) * 64;
  const int seq = p.seq_lens[b] - 8;
  if (split == 0 && tid < 64) {   // gate rows for the combine kernel -> L2
    const int j = tid >> 3, head = kvp * 16 + hl * 8 + (tid & 7);
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p.qkv + (size_t)(b * L + j) * row_len + (Hq + 2 * Hkv) * 64 + head * 64));
  }
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  {
    const u32 base = (u32)__cvta_generic_to_shared(s_in);
    for (int i = tid; i < NROWS * 8; i += 128) {   // consumer warps only (the producer waits for page-table entries)
      if (tid >= 128) break;
      const int r = i >> 3, c = i & 7;
      int j, col;
      if (r < 64) { j = r >> 3; col = kvh * 8 + (r & 7); }
      else if (r < 64 + L) { j = r - 64; col = Hq + kvh; }
      else { j = r - 64 - L; col = Hq + Hkv + kvh; }
      cp_async16(base + r * 128 + c * 16, p.qkv + (size_t)(b * L + j) * row_len + col * 64 + c * 8, 16);
    }
  }
  const int cache_stride = Hkv * 64;
  int lim_t1 = 0, lim_hi = 0, lo = 0, hi = 0, n_tiles = 0, t0 = 0, t1 = 0, nt = 0;
  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  const u32 s_base = (u32)__cvta_generic_to_shared(s_tiles);
  const u32 s_idx_base = (u32)__cvta_generic_to_shared(s_idx);
  auto idx_issue = [&](int tile) {
    if (warp != 4) return;
    UNROLL for (int h2 = 0; h2 < 2; ++h2) {
      const int e = lane + 32 * h2;
      const int a = lo + tile * TILE;
      const int pg = a + e;
      const int lp = min(a + TILE, lim_hi) - 1;
      const bool ok = tile < lim_t1 && pg <= lp;
      const int* src = ptab + (ok ? pg : 0);
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                   ::"r"(s_idx_base + ((tile % RING) * TILE + e) * 4), "l"(src), "r"(ok ? 4 : 0));
    }
  };
  // producer lane: chunk c = lane & 3 of tokens (lane >> 2) + 8k
  const int pc = lane & 3, ptok = lane >> 2;
  u64 kb64v = (u64)(p.k_cache + kvh * 64 + pc * 16), vb64v = (u64)(p.v_cache + kvh * 64 + pc * 16);
  auto data_issue = [&](int tile, int stage_in = -1) {
    if (warp != 4 || tile >= t1) return;
    const int stage = stage_in >= 0 ? stage_in : tile % STAGES;
    const int* idx = s_idx + (tile % RING) * TILE;
    const int a = lo + tile * TILE;
    const uint8_t* kb = p.k_cache + kvh * 64 + pc * 16;
    const uint8_t* vb = p.v_cache + kvh * 64 + pc * 16;
    const u32 sk = s_base + stage * STAGE_BYTES;
    const bool whole = a + TILE <= hi;
    if (whole) {   // fast path: lane copies chunk pc of tokens 8 ptok .. 8 ptok + 7 (entries: two 16-byte loads)
      const int4 ra = *reinterpret_cast<const int4*>(idx + 8 * ptok), rb = *reinterpret_cast<const int4*>(idx + 8 * ptok + 4);
      const int rr[8] = {ra.x, ra.y, ra.z, ra.w, rb.x, rb.y, rb.z, rb.w};
      const u32 kd = sk + 512 * ptok, vd = sk + C::KB + 512 * ptok + pc * 16;
      UNROLL for (int k = 0; k < 8; ++k) {
        u64 off;
        asm("mul.wide.u32 %0, %1, %2;" : "=l"(off) : "r"(max(rr[k], 0)), "r"(cache_stride));
        cp_async16_l2f(kd + k * 64 + ((pc ^ ((k >> 1) & 3)) << 4), (const void*)(kb64v + off));
        cp_async16_l2f(vd + (k ^ ((k >> 1) & 1)) * 64, (const void*)(vb64v + off));
      }
      return;
    }
    UNROLL for (int k = 0; k < 8; ++k) {
      const int tok = ptok + 8 * k;
      const int pos = a + tok;
      const bool ok = pos < hi;
      size_t off = 0;
      if (ok) {
        const long long row = max(idx[tok], 0);
        off = (size_t)row * cache_stride;
      }
      cp_async16_l2(sk + tok * 64 + ((pc ^ ((tok >> 1) & 3)) << 4), kb + off, ok ? 16 : 0);
      cp_async16_l2(sk + C::KB + (tok ^ ((tok >> 1) & 1)) * 64 + pc * 16, vb + off, ok ? 16 : 0);
    }
  };
  // the splits divide the request's actual span (SGLang's page table is as wide as the context limit)
  if (pwin) lo = max(0, seq - pwin + 1);
  hi = seq + L;
  n_tiles = (hi - lo + TILE - 1) / TILE;
  t0 = (int)((unsigned)(split * n_tiles) / (unsigned)pS);
  t1 = (int)((unsigned)((split + 1) * n_tiles) / (unsigned)pS);
  nt = max(0, t1 - t0);
  lim_t1 = t1; lim_hi = hi;
#pragma unroll 1
  for (int s = 0; s < STAGES - 1; ++s) idx_issue(t0 + s);
  cp_commit();
  float2* s_cs = reinterpret_cast<float2*>(smem + C::END);   // RoPE (cos, sin) [8 tokens][32 pairs]
  if (p.rope_theta > 0.f && tid < 128) {
    UNROLL for (int u = 0; u < 2; ++u) {
      const int e = tid + 128 * u, jj = e >> 5, pi = e & 31;
      float sn, cs;
      rope_cs(p, seq + (__ldg(p.tree + b * 8 + jj) & 255), pi, &sn, &cs);
      s_cs[e] = make_float2(cs, sn);
    }
  }
  cp_wait<0>();
  if (warp == 4) __syncwarp(); else bar_sync(2 + 2 * STAGES, 128);   // producer: its page-table entries; consumers: the q/k/v rows
#pragma unroll 1
  for (int s = 0; s < STAGES - 1; ++s) {
    data_issue(t0 + s);
    idx_issue(t0 + s + STAGES - 1);
    cp_commit();
  }
  // q / k / v rows: RMSNorm (+ RoPE), FP8
  {
    const bool rope = p.rope_theta > 0.f;
    const int sl = lane & 7, rsub = lane >> 3;
    const int nrows = (split == 0 || lo + t1 * TILE > seq) ? NROWS : 64;
    // 4 query passes, then the new K/V rows (warps 0-1: k, 2-3: v)
    auto row = [&](const int r, const int j, const int kind, const bool st) {
      float x[8];
      bf16x8(*reinterpret_cast<const uint4*>(s_in + r * 64 + sl * 8), x);
      const float ss = ssq8(x);
      float mul;
      if (kind < 2) {
        norm8(x, ss);
        if (rope) {
          UNROLL for (int u = 0; u < 4; ++u) {
            const float2 cs2 = s_cs[j * 32 + 4 * sl + u];
            const float sn = cs2.y, cs = cs2.x;
            rope2(x[2 * u], x[2 * u + 1], cs, sn);
          }
        }
        mul = kind == 0 ? 1.f : 1.f / kscale;
      } else {
        mul = 1.f / vscale;
      }
      const uint2 q8 = e4m3x8(x, mul);
      uint8_t* dst;
      if (kind == 0) dst = smem + C::OFF_QS + r * 64 + (((sl >> 1) ^ ((r >> 1) & 3)) << 4) + (sl & 1) * 8;   // row m = r (= token*8 + head)
      else dst = (kind == 1 ? s_knew : s_vnew) + j * 64 + sl * 8;
      if (st) *reinterpret_cast<uint2*>(dst) = q8;
    };
    if (warp != 4) {
      UNROLL for (int k = 0; k < 4; ++k) { const int r = 16 * k + warp * 4 + rsub; row(r, r >> 3, 0, true); }
      const int rr = warp * 4 + rsub;   // new rows: 0-7 keys, 8-15 values
      row(64 + rr, rr & 7, rr < 8 ? 1 : 2, nrows > 64);
    }
  }
  fence_async();
  __syncthreads();
  if (split == 0) {
    for (int i = tid; i < L * 8; i += C::NT) {
      const int j = i >> 3, c = i & 7;
      const int64_t row = p.cache_loc[b * L + j];
      uint8_t* dst = (c < 4 ? p.k_cache : p.v_cache) + (size_t)row * cache_stride + kvh * 64 + (c & 3) * 16;
      const uint8_t* src = (c < 4 ? s_knew : s_vnew) + j * 64 + (c & 3) * 16;
      *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
    }
  }
  const float sc = p.sm_scale * kscale;
  auto FULL = [](int tile) { return 1 + tile % STAGES; };
  auto EMPTY = [](int tile) { return 1 + STAGES + tile % STAGES; };
  constexpr int VHB = 1 + 2 * STAGES;

  if (warp == 4) {
    static_assert(STAGES == 3, "vp");
    auto vbody = [&](const int it, auto stc) {
      constexpr int SC_ = decltype(stc)::value, SI_ = (SC_ + STAGES - 1) % STAGES;
      const int tile = t0 + it;
      asm volatile("" : "+l"(kb64v), "+l"(vb64v));
      cp_wait<STAGES - 2>();
      const int tstart = lo + tile * TILE;
      uint8_t* sK = s_tiles + SC_ * STAGE_BYTES;
      if (tstart + TILE > seq) {
        for (int i = lane; i < L * 8; i += 32) {
          const int j = i >> 3, c = i & 7, tok = seq + j - tstart;
          if (tok >= 0 && tok < TILE) {
            if (c < 4) *reinterpret_cast<uint4*>(sK + tok * 64 + ((c ^ ((tok >> 1) & 3)) << 4)) = *reinterpret_cast<const uint4*>(s_knew + j * 64 + c * 16);
            else *reinterpret_cast<uint4*>(sK + C::KB + (tok ^ ((tok >> 1) & 1)) * 64 + (c - 4) * 16) = *reinterpret_cast<const uint4*>(s_vnew + j * 64 + (c - 4) * 16);
          }
        }
        __syncwarp();
      }
      fence_async();
      bar_arrive(1 + SC_, 160);
      if (it >= 1) bar_sync(1 + STAGES + SI_, 160);
      data_issue(tile + STAGES - 1, SI_);
      idx_issue(tile + 2 * (STAGES - 1));
      cp_commit();
    };
    if (nt > 0) {
      int it = 0;
      switch (t0 % STAGES) {
        for (;;) {
          case 0: vbody(it, ICst<0>()); if (++it >= nt) break;
          case 1: vbody(it, ICst<1>()); if (++it >= nt) break;
          default: vbody(it, ICst<2>()); if (++it >= nt) break;
        }
      }
    }
    if (nt > 0) bar_sync(EMPTY(t0 + nt - 1), 160);
    cp_wait<0>();
    return;
  }
  const int wl = warp;
  float m_r[2] = {-INFINITY, -INFINITY}, l_r[2] = {0.f, 0.f};
  float o[9][4];
  UNROLL for (int x = 0; x < 9; ++x) o[x][0] = o[x][1] = o[x][2] = o[x][3] = 0.f;
  u32 dq0 = desc64_lo((u32)__cvta_generic_to_shared(smem + C::OFF_QS));
  u32 dk0 = desc64_lo(s_base);
  // V^T (fp8, SW64 K-major, 64 rows = dims)
  const u32 vaddr = (u32)__cvta_generic_to_shared(smem + C::OFF_VH);
  u32 dv0 = desc64_lo(vaddr);
  fence_async();
  bar_sync(VHB, 128);
  // transpose: thread (16-token group G, t, 8-dim block db) moves tokens 16G + {2t, 2t+1, 2t+8, 2t+9} (P k index
  // 4t..4t+3 of its 16-block) x dims 8db .. 8db+7
  const int tdb = tid & 7, ttq = (tid >> 3) & 3, tG = tid >> 5;
  int vsrc = C::KB + (16 * tG + 2 * ttq + (ttq & 1)) * 64 + 8 * tdb;   // token 2ttq's physical row
  int vsrc2 = vsrc + ((ttq & 1) ? -64 : 64);                            // token 2ttq+1's
  const int kap = 32 * (tG >> 1) + 16 * (tG & 1) + 4 * ttq, kch = kap >> 4;
  int vdst = 8 * tdb * 64 + (kap & 15);
  uint8_t* vtp = smem + C::OFF_VH;
  u32 rsel0 = 0, rsel1 = 0;
  UNROLL for (int k = 0; k < 4; ++k) { rsel0 |= (u32)((tdb + k) & 7) << (4 * k); rsel1 |= (u32)((tdb + 4 + k) & 7) << (4 * k); }
  u32 sta[8];   // V^T store addresses (loop-invariant, kept in registers)
  UNROLL for (int w = 0; w < 2; ++w)
    UNROLL for (int r = 0; r < 4; ++r) {
      const int i = (4 * w + r + tdb) & 7;
      sta[4 * w + r] = (u32)__cvta_generic_to_shared(vtp + vdst + i * 64 + ((kch ^ ((i >> 1) & 3)) << 4));
    }
  for (int it = 0; it < nt; ++it) {
    const int tile = t0 + it;
    const int tstart = lo + tile * TILE;
    const int stage = tile % STAGES;
    asm volatile("" : "+r"(vsrc), "+r"(vsrc2));
    asm volatile("" : "+r"(rsel0), "+r"(rsel1));
    asm volatile("" : "+r"(sta[0]), "+r"(sta[1]), "+r"(sta[2]), "+r"(sta[3]), "+r"(sta[4]), "+r"(sta[5]), "+r"(sta[6]), "+r"(sta[7]));
    asm volatile("" : "+r"(dq0), "+r"(dk0), "+r"(dv0));
    bar_sync(FULL(tile), 160);
    float sacc[32];
    const u32 dk = dk0 + (u32)((stage * STAGE_BYTES) >> 4);
    wg_fence();
    wg_qk64_f(sacc, dq0, dk, 0);
    wg_qk64_f(sacc, dq0 + 2, dk + 2, 1);
    wg_commit();
    {
      const uint8_t* sK = s_tiles + stage * STAGE_BYTES + vsrc;
      const uint8_t* sK2 = s_tiles + stage * STAGE_BYTES + vsrc2;
      uint2 tv[4] = {*reinterpret_cast<const uint2*>(sK), *reinterpret_cast<const uint2*>(sK2),
                     *reinterpret_cast<const uint2*>(sK + 512), *reinterpret_cast<const uint2*>(sK2 + 512)};
      // rotate each token's 8 dims by tdb bytes so the stores below are bank-conflict free
      UNROLL for (int j = 0; j < 4; ++j) {
        const u32 x = tv[j].x, y = tv[j].y;
        tv[j].x = prmt(x, y, rsel0);
        tv[j].y = prmt(x, y, rsel1);
      }
      UNROLL for (int w = 0; w < 2; ++w) {
        const u32 A = w ? tv[0].y : tv[0].x, B = w ? tv[1].y : tv[1].x, Cc = w ? tv[2].y : tv[2].x, D = w ? tv[3].y : tv[3].x;
        const u32 ab01 = prmt(A, B, 0x5140), ab23 = prmt(A, B, 0x7362);
        const u32 cd01 = prmt(Cc, D, 0x5140), cd23 = prmt(Cc, D, 0x7362);
        const u32 ow[4] = {prmt(ab01, cd01, 0x5410), prmt(ab01, cd01, 0x7632), prmt(ab23, cd23, 0x5410), prmt(ab23, cd23, 0x7632)};
        UNROLL for (int r = 0; r < 4; ++r) asm volatile("st.shared.b32 [%0], %1;" :: "r"(sta[4 * w + r]), "r"(ow[r]) : "memory");
      }
    }
    wg_wait<0>();
    bar_arrive(EMPTY(tile), 160);
    const bool full = tstart + TILE <= seq + 1 && (pwin == 0 || tstart >= seq + L - pwin);
    if (!full) {
      UNROLL for (int nb = 0; nb < 8; ++nb)
        UNROLL for (int c = 0; c < 4; ++c) {
          const int pos = tstart + nb * 8 + 2 * t + (c & 1);
          const int j = 2 * wl + (c >> 1), pq = seq + (__ldg(p.tree + b * 8 + j) & 255);   // row 16wl + g (+8): token 2wl (+1)
          const bool ok = pos < seq ? pwin == 0 || pos > pq - pwin : tree_sees(p, b, j, pos - seq);
          if (!ok) sacc[nb * 4 + c] = -INFINITY;
        }
    }
    u32 pa[2][4];
    sm_f32(sacc, m_r, o, sc, pa);
    fence_async();
    bar_sync(VHB, 128);
    wg_fence();
    wg_pv64x(&o[0][0], pa[0], dv0);
    wg_pv64x(&o[0][0], pa[1], dv0 + 2);
    wg_commit();
    wg_wait<0>();
  }
  quad_l(o);
  l_r[0] = o[8][0]; l_r[1] = o[8][2];
  if (p.mode != 2) asm volatile("griddepcontrol.launch_dependents;" ::);
  // epilogue: normalized O and lse of rows 16wl + g (+8) -> workspace
  const size_t ws_base = ((size_t)(b * (Hkv / 2) + kvp) * pS) * R;
  UNROLL for (int h = 0; h < 2; ++h) {
    const int m = 16 * wl + g + 8 * h;
    const float lsum = l_r[h], M = m_r[h];
    const float inv = lsum > 0.f ? 1.f / lsum : 0.f;
    const int j = m >> 3, r = j * 16 + hl * 8 + (m & 7);
    const size_t idx = ws_base + (size_t)split * R + r;
    float* dst = p.ws_o + idx * 64 + 2 * t;
    UNROLL for (int nd = 0; nd < 8; ++nd) *reinterpret_cast<float2*>(dst + nd * 8) = make_float2(o[nd][2 * h] * inv, o[nd][2 * h + 1] * inv);
    if (t == 0) p.ws_lse[idx] = (lsum > 0.f && M != -INFINITY) ? M + log2f(lsum) : -INFINITY;
  }
}
void launch_vattn(Params& p, cudaStream_t st) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(vattn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, V1C::SMEM);
    attr = true;
  }
  vattn_kernel<<<dim3(p.S, p.Hkv, p.B), V1C::NT, V1C::SMEM, st>>>(p);
}
void launch_attnv(Params& p, cudaStream_t st) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(attnv_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Cfg<8>::SMEM);
    attr = true;
  }
  attnv_kernel<8><<<dim3(p.S, p.Hkv / 2, p.B), Cfg<8>::NT, Cfg<8>::SMEM, st>>>(p);
}
// split combine (PDL): mode 2 combine2c, mode 3 combine_rows
void launch_combine8(Params& p, cudaStream_t st) {
  constexpr int L = 8, R = L * 16;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = p.mode == 2 ? dim3(R, p.Hkv / 2, p.B) : dim3(R / 16, p.Hkv / 2, p.B);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  const int S = p.cap ? p.cap : p.S;   // attnv: the most splits a request can get
  if (p.mode == 2) {          // S > 32
    if (S <= 64) cudaLaunchKernelEx(&cfg, combine2c_kernel<L, 4>, p);
    else cudaLaunchKernelEx(&cfg, combine2c_kernel<L, 9>, p);
  } else if (S <= 8) {      // mode 3: NB = ceil(S / 8) batches of 8 splits (S <= 32)
    cudaLaunchKernelEx(&cfg, combine_rows_kernel<L, 1, true>, p);
  } else if (S <= 16) {
    cudaLaunchKernelEx(&cfg, combine_rows_kernel<L, 2, true>, p);
  } else {
    cudaLaunchKernelEx(&cfg, combine_rows_kernel<L, 4, false>, p);
  }
}
enum Kernel { K_ATTNV = 0, K_VATTN = 1 };
// The caller (Python plan) only routes the tp8 verify layout here: page 1, Hq 16 / Hkv 2, q_len 8.
inline void launch(Params p, int kernel, cudaStream_t st) {
  if (kernel == K_ATTNV) {   // length-balanced splits
    p.cap = p.S <= 16 ? 32 : 144;
    p.mode = p.cap > 32 ? 2 : 3;
    launch_attnv(p, st);
  }
  else launch_vattn(p, st);
  if (p.mode == 2 || p.mode == 3) launch_combine8(p, st);
}

}  // namespace muse_spark_verify_attn

namespace muse_spark_verify_attn_host {

using tvm::ffi::TensorView;
using namespace muse_spark_verify_attn;

// qkv [B * 8, 2304] bf16 (q | k | v | gate per token); cache_loc [B * 8] int64; cache_seqlens [B] int32 (lengths
// including the block); page_table [B, W] int32 rows (page size 1); k_cache / v_cache [N, 2, 64] FP8; kv_scale [1] fp32 (1.0);
// cos_sin [max_pos, 64] fp32; out [B * 8, 1024] bf16; ws_o / ws_lse: split workspace.
inline void run(TensorView qkv, TensorView cache_loc, TensorView cache_seqlens, TensorView page_table, TensorView k_cache,
                TensorView v_cache, TensorView kv_scale, TensorView cos_sin, TensorView out, TensorView ws_o,
                TensorView ws_lse, TensorView tree, int64_t kernel, int64_t window, int64_t S,
                int64_t mode, double scale_log2) {
  Params p = {};
  p.page_table = static_cast<const int*>(page_table.data_ptr());
  p.seq_lens = static_cast<const int*>(cache_seqlens.data_ptr());
  p.max_pages = (int)page_table.stride(0);
  p.qkv = static_cast<const bf16_t*>(qkv.data_ptr());
  p.k_cache = static_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = static_cast<uint8_t*>(v_cache.data_ptr());
  p.k_scale = p.v_scale = static_cast<const float*>(kv_scale.data_ptr());
  p.cache_loc = static_cast<const int64_t*>(cache_loc.data_ptr());
  p.out = static_cast<bf16_t*>(out.data_ptr());
  p.ws_o = static_cast<float*>(ws_o.data_ptr());
  p.ws_lse = static_cast<float*>(ws_lse.data_ptr());
  p.B = (int)cache_seqlens.size(0);
  p.Hq = 16;
  p.Hkv = 2;
  p.window = (int)window;
  p.S = (int)S;
  p.mode = (int)mode;
  p.rope_theta = window ? 1.f : 0.f;   // RoPE on sliding layers (angles from cos_sin)
  p.sm_scale = (float)scale_log2;
  p.cos_sin = static_cast<const float*>(cos_sin.data_ptr());
  p.tree = static_cast<const int*>(tree.data_ptr());
  launch(p, (int)kernel, sglang::host::LaunchKernel::resolve_device(qkv.device()));
  sglang::host::RuntimeDeviceCheck(cudaGetLastError());
}

}  // namespace muse_spark_verify_attn_host
