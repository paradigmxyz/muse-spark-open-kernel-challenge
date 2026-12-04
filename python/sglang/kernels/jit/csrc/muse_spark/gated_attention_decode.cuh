/**
 * \brief Fused gated attention for Muse Spark Open decode and uniform verify blocks (sm_90a, FP8 E4M3 paged KV cache).
 *
 * One launch replaces, for B requests of L tokens each (L = 1 or 8), the chain
 *   FusedQKNorm (+ RoPE) -> KV-cache store -> FA3 (paged, causal, optional window) -> RMSNorm * sigmoid(gate)
 * and reads the fused projection output [q | k | v | gate] directly:
 *   - q, k: per-head RMSNorm (+ interleaved RoPE); q and the new k / v are rounded to E4M3, the new rows are stored
 *     at cache_loc and attended from shared memory (the block's own L x L causal part);
 *   - split-KV attention over the cached keys on FP8 tensor cores (L = 1: mma.sync with f16 queries; L = 8: wgmma
 *     with E4M3 P and V^T), FP32 accumulation, every key of the window / context attended;
 *   - the splits are combined in a thread-block cluster through DSMEM (cluster kernel, one CTA per KV-head pair,
 *     request and split; a second level across clusters when a request needs more than one) or, for batches of
 *     full-attention layers, by a stream-K schedule that cuts the concatenated sequences into one equal share per
 *     co-resident CTA (stream-K kernel);
 *   - the epilogue applies the per-head RMSNorm * sigmoid(gate) and writes BF16.
 * Each CTA reads both KV heads of a token (one 128-byte row), so a page-size-1 gather moves whole cache lines.
 *
 * Preconditions (checked by the caller): head_dim 64, 2 * k KV heads with 8 query heads each, uniform q_len L,
 * cache rows of Hkv * 64 contiguous bytes. `counters` must be zeroed once and is reset by the kernels themselves;
 * launches sharing `ws` / `counters` must be stream-ordered.
 */
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace sglang {

namespace gated_attn {

constexpr int D = 64;             // head dim
constexpr int TT = 64;            // tokens per pipeline tile
constexpr int ROWB = 128;         // bytes per token row in a smem tile (2 kv heads x 64 fp8)
constexpr int TILEB = TT * ROWB;  // bytes of one K (or V) tile
constexpr int PSTR = 68;          // floats per row of a partial: 64 O, m, l, pad

struct Params {
  const __nv_bfloat16* qkv;   // [tokens][qkv_stride]: q | k | v | gate
  const int* cache_seqlens;   // [batch]: cached tokens + L
  const int64_t* positions;   // [tokens]: RoPE position (only the first token of each block is read)
  const int* page_table;      // [batch][pt_stride]: page of each logical page
  const long long* cache_loc;  // [tokens]: cache row written by each token
  uint8_t* k_cache;
  uint8_t* v_cache;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;  // [32]: RoPE frequencies
  __nv_bfloat16* out;     // [tokens][Hq * 64]
  float* ws;              // level-2 partials
  int* counters;
  int Hq, Hkv, qkv_stride, pt_stride, page_size, window, chunk, n_super_max, rope, batch;
  int sk_cw;  // stream-K: cost of starting a sequence, in tokens (a tile multiple), charged before each
  float sl2, eps;
};

// Cached tokens of request b: the block starts at this position.
template <int L>
__device__ __forceinline__ int cached_len(const Params& p, const int b) {
  return max(__ldg(p.cache_seqlens + b) - L, 0);
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async8(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void fence_acq_rel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void cluster_arrive() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cluster_wait() {
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
__device__ __forceinline__ uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
__device__ __forceinline__ float4 ld_dsmem_f4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr));
  return v;
}
__device__ __forceinline__ float2 ld_dsmem_f2(uint32_t addr) {
  float2 v;
  asm volatile("ld.shared::cluster.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(addr));
  return v;
}

__device__ __forceinline__ void mma_f16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 8x8 b16 transpose across the warp: in, thread (g, t) holds row g, cols 2t, 2t+1; out, the same of the transpose
__device__ __forceinline__ uint32_t movm_trans(uint32_t a) {
  uint32_t d;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(d) : "r"(a));
  return d;
}

// two e4m3 (bytes 0, 1 of the low / high half of w) -> f16x2 (byte 0 in the low half); exact
__device__ __forceinline__ void mma_e4m3(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t e4m3x2_lo(uint32_t w) {
  uint32_t r;
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.rn.f16x2.e4m3x2 %0, l;\n}" : "=r"(r) : "r"(w));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x2_hi(uint32_t w) {
  uint32_t r;
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.rn.f16x2.e4m3x2 %0, h;\n}" : "=r"(r) : "r"(w));
  return r;
}
__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}

__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  // K-major operand, 128-byte swizzle, 8-row atoms (SBO = 1024 B)
  uint64_t d = static_cast<uint64_t>((addr & 0x3FFFF) >> 4);
  d |= static_cast<uint64_t>(1) << 16;
  d |= static_cast<uint64_t>(1024 >> 4) << 32;
  d |= static_cast<uint64_t>(1) << 62;
  return d;
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
template <int ID, int NT>
__device__ __forceinline__ void named_bar_sync() {
  asm volatile("bar.sync %0, %1;\n" ::"n"(ID), "n"(NT) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void reg_fence(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i])::"memory");
}
template <int N>
__device__ __forceinline__ void reg_fence_u(uint32_t (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(d[i])::"memory");
}
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
  // K-major operand, 64-byte swizzle, 8-row atoms (SBO = 512 B)
  uint64_t d = static_cast<uint64_t>((addr & 0x3FFFF) >> 4);
  d |= static_cast<uint64_t>(1) << 16;
  d |= static_cast<uint64_t>(512 >> 4) << 32;
  d |= static_cast<uint64_t>(2) << 62;
  return d;
}
// S[64x64] (+)= Q[64x32] . K^T with FP32 accumulators (as FA3): d[4n + 2rh + c] = (row gid + 8 rh, col 8n + 2tig + c)
__device__ __forceinline__ void wgmma_e4m3_ss_f32(float (&d)[32], uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,"
      "%29,%30,%31}, %32, %33, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(scale_d));
}
template <int OFF>
__device__ __forceinline__ uint32_t lds_u32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1+%2];" : "=r"(v) : "r"(a), "n"(OFF));
  return v;
}
template <int OFF>
__device__ __forceinline__ void sts_u32(uint32_t a, uint32_t v) {
  asm volatile("st.shared.u32 [%0+%1], %2;" ::"r"(a), "n"(OFF), "r"(v));
}

// O[64x72] (+)= P[64x32] (e4m3 registers) . V^T (e4m3 K-major smem descriptor; column 64 is all ones -> row sums)
__device__ __forceinline__ void wgmma_e4m3_rs_n72(float (&d)[36], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%"
      "29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]),
        "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
}

__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ uint16_t pack_fp8x2(float a, float b) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(a), "f"(b));
  return r;
}

// 4x4 byte transpose: c_d byte i = r_i byte d
__device__ __forceinline__ void transpose4x4(uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3, uint32_t& c0,
                                             uint32_t& c1, uint32_t& c2, uint32_t& c3) {
  const uint32_t t0 = __byte_perm(r0, r1, 0x5140);
  const uint32_t t1 = __byte_perm(r0, r1, 0x7362);
  const uint32_t t2 = __byte_perm(r2, r3, 0x5140);
  const uint32_t t3 = __byte_perm(r2, r3, 0x7362);
  c0 = __byte_perm(t0, t2, 0x5410);
  c1 = __byte_perm(t0, t2, 0x7632);
  c2 = __byte_perm(t1, t3, 0x5410);
  c3 = __byte_perm(t1, t3, 0x7632);
}

// XOR swizzle of the 16-byte chunk index inside a 128-byte smem row, chosen so that the
// K fragment loads (LDS.128) and the V fragment loads (LDS.64) are both conflict-free.
__device__ __forceinline__ int swz(int r) {
  r &= 7;
  return ((((r >> 1) & 3) ^ ((r & 1) << 1)) << 1);
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
  return x;
}

template <int L>
struct Cfg {
  static constexpr int QR = 8 * L;               // query rows per kv head (token-major: j * 8 + head)
  static constexpr int QRP = QR < 16 ? 16 : QR;  // padded to the mma M tile
  static constexpr int R = 2 * QR;               // query rows per CTA (2 kv heads)
  static constexpr int NWARPS = L == 1 ? 4 : 8;  // L=8: two warpgroups, one per kv head
  static constexpr int NTHR = NWARPS * 32;
};

constexpr int VT_ROWS = 72;  // 64 dims + a row of ones (row sums on the tensor core) + 7 zero rows

template <int STAGES, int L>
struct Smem {
  static constexpr int kv = 0;
  static constexpr int kvbytes = STAGES * 2 * TILEB;
  // L=8: transposed e4m3 V tiles [2 heads][72][64 tok] (64-byte swizzle) and the e4m3 Q tile [64 rows][2 x 64]
  // (128-byte swizzle); L=1: f16 Q [2][16][64]
  static constexpr int vt = kvbytes;
  static constexpr int vtbuf = 2 * VT_ROWS * 64;  // one V^T buffer (both heads); L=8 double-buffers it
  static constexpr int q = L == 1 ? kvbytes : (vt + 2 * vtbuf + 1023) / 1024 * 1024;
  static constexpr int qbytes = L == 1 ? 2 * Cfg<L>::QRP * D * 2 : 64 * 128;
  static constexpr int newk = q + qbytes;
  static constexpr int newv = newk + 8 * ROWB;
  static constexpr int misc = newv + 8 * ROWB;
  static constexpr int rows = misc + 128;
  // after the main loop the KV stages are reused: L=1 merge scratch at 0, the CTA partial at part
  static constexpr int part = L == 1 ? 16384 : 0;
  static_assert(part + Cfg<L>::R * PSTR * 4 <= kvbytes, "partial does not fit the stage buffers");
  // page-table rows: the whole split (cluster kernel) or, for the stream-K kernel's long ranges, a ring of RR tiles
  // prefetched RR - 1 tiles ahead (RR >= 2 STAGES - 1 keeps the cp.async group that brings a tile's rows complete
  // before that tile's KV loads are issued)
  static constexpr int RR = 2 * STAGES;
  static size_t bytes(int chunk, bool ring) {
    return rows + static_cast<size_t>(ring ? RR * TT : chunk + TT) * 4 + (L == 8 ? 1024 : 0);
  }
};

// swizzle of the e4m3 V tile rows (L=8), chosen for the transpose reads
__device__ __forceinline__ int vsw(int r) { return ((r >> 1) & 3) | (((r >> 4) & 1) << 2); }

// f16 V fragments (B operand of P.V, m16n8k16) for the 16 tokens starting at row rb of the tile:
// n-tile j <-> dim 8*gid + j; b01[j] = tokens (2tig, 2tig+1), b23[j] = tokens (2tig+8, 2tig+9)
__device__ __forceinline__ void load_v16(const uint8_t* vb, int rb, int h, int gid, int tig, uint32_t (&b01)[8],
                                         uint32_t (&b23)[8]) {
  uint2 w[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = rb + 2 * tig + (i & 1) + 8 * (i >> 1);
    w[i] = *reinterpret_cast<const uint2*>(vb + r * ROWB + (((h * 4 + (gid >> 1)) ^ swz(r)) << 4) + ((gid & 1) << 3));
  }
#pragma unroll
  for (int pr = 0; pr < 2; ++pr) {
    const uint2 x = w[2 * pr], y = w[2 * pr + 1];
    const uint32_t p0 = __byte_perm(x.x, y.x, 0x5140), p1 = __byte_perm(x.x, y.x, 0x7362);
    const uint32_t p2 = __byte_perm(x.y, y.y, 0x5140), p3 = __byte_perm(x.y, y.y, 0x7362);
    uint32_t(&d)[8] = pr == 0 ? b01 : b23;
    d[0] = e4m3x2_lo(p0);
    d[1] = e4m3x2_hi(p0);
    d[2] = e4m3x2_lo(p1);
    d[3] = e4m3x2_hi(p1);
    d[4] = e4m3x2_lo(p2);
    d[5] = e4m3x2_hi(p2);
    d[6] = e4m3x2_lo(p3);
    d[7] = e4m3x2_hi(p3);
  }
}

// Merge (m, l, O[4]) partials: running state update with another partial.
struct Acc4 {
  float m, l, o0, o1, o2, o3;
};

__device__ __forceinline__ __nv_bfloat162 as_bf2(uint32_t u) {
  __nv_bfloat162 r;
  memcpy(&r, &u, 4);
  return r;
}

// The block's queries and new keys/values (+ the new tokens' cache rows): none depends on seq, so the loads are
// issued at kernel start and overlap the seq -> page table -> KV latency chain.
// L=1: warp w holds query rows w + 4 i and new rows w (< 2), two dims per lane.
// L=8: eight lanes per row, eight dims (16 bytes) per lane: query rows 32 i + tid / 8 in xv[4 i .. 4 i + 3]; new
// row (tid % 128) / 8 = token * 2 + kv head of the keys (tid < 128) or values (tid >= 128) in kx[0..1], vx[0..1].
template <int L>
__device__ __forceinline__ void load_inputs(const Params& p, const int b, const int g, const bool want_rows,
                                            __nv_bfloat162 (&xv)[16 * L / Cfg<L>::NWARPS],
                                            __nv_bfloat162 (&kx)[(2 * L + Cfg<L>::NWARPS - 1) / Cfg<L>::NWARPS],
                                            __nv_bfloat162 (&vx)[(2 * L + Cfg<L>::NWARPS - 1) / Cfg<L>::NWARPS],
                                            long long (&nrow)[(2 * L + Cfg<L>::NWARPS - 1) / Cfg<L>::NWARPS]) {
  using C = Cfg<L>;
  constexpr int NR = 16 * L / C::NWARPS;
  constexpr int NKV = (2 * L + C::NWARPS - 1) / C::NWARPS;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const __nv_bfloat16* qkv_b = p.qkv + static_cast<int64_t>(b) * L * p.qkv_stride;
  if constexpr (L == 8) {
    static_assert(NR == 16 && NKV == 2 && C::NTHR == 256, "L=8 input layout");
    const int l8 = tid & 7;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int rr = 32 * i + (tid >> 3), j = rr >> 4, hq = rr & 15;
      const uint4 u = __ldg(reinterpret_cast<const uint4*>(qkv_b + static_cast<int64_t>(j) * p.qkv_stride +
                                                           (g * 16 + hq) * D + 8 * l8));
      xv[4 * i] = as_bf2(u.x);
      xv[4 * i + 1] = as_bf2(u.y);
      xv[4 * i + 2] = as_bf2(u.z);
      xv[4 * i + 3] = as_bf2(u.w);
    }
    const int kvsel = tid >> 7, rr = (tid & 127) >> 3, j = rr >> 1, h = rr & 1;
    const uint4 u = __ldg(reinterpret_cast<const uint4*>(qkv_b + static_cast<int64_t>(j) * p.qkv_stride +
                                                         (p.Hq + kvsel * p.Hkv + 2 * g + h) * D + 8 * l8));
    kx[0] = as_bf2(u.x);
    kx[1] = as_bf2(u.y);
    vx[0] = as_bf2(u.z);
    vx[1] = as_bf2(u.w);
    nrow[0] = want_rows ? __ldg(p.cache_loc + b * L + j) : 0;
    nrow[1] = 0;
  } else {
#pragma unroll
    for (int i = 0; i < NR; ++i) {
      const int r = warp + C::NWARPS * i;
      const int j = r >> 4, hql = r & 15;
      xv[i] = *reinterpret_cast<const __nv_bfloat162*>(qkv_b + static_cast<int64_t>(j) * p.qkv_stride +
                                                         (g * 16 + hql) * D + 2 * lane);
    }
#pragma unroll
    for (int i = 0; i < NKV; ++i) {
      const int r = warp + C::NWARPS * i;
      if (r < 2 * L) {
        const int j = r >> 1, h = r & 1;
        const __nv_bfloat16* src = qkv_b + static_cast<int64_t>(j) * p.qkv_stride + (p.Hq + 2 * g + h) * D;
        kx[i] = *reinterpret_cast<const __nv_bfloat162*>(src + 2 * lane);
        vx[i] = *reinterpret_cast<const __nv_bfloat162*>(src + p.Hkv * D + 2 * lane);
      }
      nrow[i] = want_rows && r < 2 * L ? __ldg(p.cache_loc + b * L + (r >> 1)) : 0;
    }
  }
}

__device__ __forceinline__ uint2 pack_fp8x8(const float (&x)[8]) {
  return make_uint2(static_cast<uint32_t>(pack_fp8x2(x[0], x[1])) | (static_cast<uint32_t>(pack_fp8x2(x[2], x[3])) << 16),
                    static_cast<uint32_t>(pack_fp8x2(x[4], x[5])) | (static_cast<uint32_t>(pack_fp8x2(x[6], x[7])) << 16));
}

// One split of a sequence: tokens [chunk_lo, chunk_hi) of sequence b (the last split also holds the L new
// tokens: their K/V are normalized, roped, stored to the cache and attended). Leaves the split's partial
// (O unnormalized, m, l per row) in s_part. xv / kx / vx are this block's raw queries and new keys/values;
// pos0 is the position of the block's first token.
template <int L, int STAGES, bool RING>
__device__ __forceinline__ void split_body(const Params& p, uint8_t* smem, const int b, const int g, const int seq,
                                           const int pos0, const int chunk_lo, const int chunk_hi, const bool last, const float sl2,
                                           const float ksc, const float vsc,
                                           const __nv_bfloat162 (&xv)[16 * L / Cfg<L>::NWARPS],
                                           const __nv_bfloat162 (&kx)[(2 * L + Cfg<L>::NWARPS - 1) / Cfg<L>::NWARPS],
                                           const __nv_bfloat162 (&vx)[(2 * L + Cfg<L>::NWARPS - 1) / Cfg<L>::NWARPS],
                                           const float fq,
                                           const long long (&nrow)[(2 * L + Cfg<L>::NWARPS - 1) / Cfg<L>::NWARPS]) {
  using C = Cfg<L>;
  using S = Smem<STAGES, L>;
  constexpr int NTHR = C::NTHR;
  constexpr int NR = 16 * L / C::NWARPS;
  constexpr int NKV = (2 * L + C::NWARPS - 1) / C::NWARPS;
  uint8_t* s_kv = smem + S::kv;
  uint8_t* s_q = smem + S::q;
  uint8_t* s_newk = smem + S::newk;
  uint8_t* s_newv = smem + S::newv;
  int* s_rows = reinterpret_cast<int*>(smem + S::rows);
  float* s_part = reinterpret_cast<float*>(smem + S::part);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gid = lane >> 2, tig = lane & 3;
  const __nv_bfloat16* qkv_b = p.qkv + static_cast<int64_t>(b) * L * p.qkv_stride;
  {
    const int cached_hi = min(chunk_hi, seq);
    const int n_cached = cached_hi - chunk_lo;
    // L=8, last chunk with cached keys: the block's own L x L causal part is computed apart (mma.sync, into the
    // initial state) and the tiles cover the cached keys only; kv_hi = end of the tiles' key range
    const bool sep = L == 8 && last && n_cached > 0;
    const int kv_hi = sep ? cached_hi : chunk_hi;

    // ---- 1) physical cache rows of the cached positions -> smem (RING: ring slot t % RR per tile t, the first
    // RR - 1 tiles now and one more per loop iteration)
    const int n_tiles = (kv_hi - chunk_lo + TT - 1) / TT;
    const int* pt = p.page_table + static_cast<int64_t>(b) * p.pt_stride;
    constexpr int RR = S::RR;
    auto rows_at = [&](int k) -> const int* { return s_rows + (RING ? (k % RR) : k) * TT; };
    auto load_rows = [&](int t) {  // RING only
      int* dst = s_rows + (t % RR) * TT;
      for (int i = tid; i < TT; i += NTHR) {
        const int ip = t * TT + i;
        if (ip < n_cached) {
          if (p.page_size == 1) {
            cp_async4(smem_u32(dst + i), pt + chunk_lo + ip);
          } else {
            const int pos = chunk_lo + ip;
            dst[i] = __ldg(pt + pos / p.page_size) * p.page_size + pos % p.page_size;
          }
        }
      }
    };
    if constexpr (RING) {
#pragma unroll 1
      for (int t = 0; t < RR - 1 && t < n_tiles; ++t) load_rows(t);
    } else if (p.page_size == 1) {
      for (int i = tid; i < n_cached; i += NTHR) cp_async4(smem_u32(s_rows + i), pt + chunk_lo + i);
    } else {
      for (int i = tid; i < n_cached; i += NTHR) {
        const int pos = chunk_lo + i;
        s_rows[i] = __ldg(pt + pos / p.page_size) * p.page_size + pos % p.page_size;
      }
    }
    cp_commit();
    if constexpr (L == 8) {
      // RoPE table [token][frequency] = (cos, sin), one sincosf per thread, in V^T buffer 0 (first written by the
      // main loop's first transpose, after the prologue's last barrier; the partial buffer aliases the KV stages)
      if (p.rope) {
        float sn, cs;
        sincosf(static_cast<float>(pos0 + (tid >> 5)) * fq, &sn, &cs);
        reinterpret_cast<float2*>(smem + S::vt)[tid] = make_float2(cs, sn);
      }
    }

    cp_wait<0>();
    __syncthreads();  // cache rows (and the RoPE table) ready

    // ---- 5) KV pipeline
    // cache rows: 32-bit offsets (the host routes caches of 4 GB or more elsewhere), one wide multiply-add each
    const uint32_t rowbytes = static_cast<uint32_t>(p.Hkv) * D;
    const uint8_t* kbase = p.k_cache + g * ROWB;
    const uint8_t* vbase = p.v_cache + g * ROWB;

    // per-thread load slots: rows lr0 + (NTHR / 8) i of the tile, 16-byte chunk lq (row swizzles repeat every 16 rows)
    const int lr0 = tid >> 3, lq = tid & 7;
    const int koff0 = lr0 * ROWB + ((lq ^ (L == 1 ? swz(lr0) : (lr0 & 7))) << 4);
    const int voff0 = L == 1 ? koff0 : lr0 * ROWB + ((lq ^ vsw(lr0)) << 4);
    const uint8_t* kq = kbase + lq * 16;
    const uint8_t* vq = vbase + lq * 16;
    // tail = false (prologue loads): rows past the cached part (new tokens / zero padding) are left for the
    // fill below, because the new keys/values are not in smem yet
    auto load_tile = [&](int k, int buf, bool tail) {
      const int tile_lo = chunk_lo + k * TT;
      uint8_t* kb = s_kv + buf * 2 * TILEB;
      uint8_t* vb = kb + TILEB;
      constexpr int RSTEP = NTHR / 8;
      if (tile_lo + TT <= cached_hi) {
#pragma unroll
        for (int i = 0; i < TT / RSTEP; ++i) {
          const uint32_t row = static_cast<uint32_t>(rows_at(k)[lr0 + RSTEP * i]);
          cp_async16(smem_u32(kb + koff0 + RSTEP * ROWB * i), kq + static_cast<uint64_t>(row) * rowbytes);
          cp_async16(smem_u32(vb + voff0 + RSTEP * ROWB * i), vq + static_cast<uint64_t>(row) * rowbytes);
        }
      } else {
#pragma unroll
        for (int i = 0; i < TT / RSTEP; ++i) {
          const int r = lr0 + RSTEP * i;
          const int pos = tile_lo + r;
          const int off = koff0 + RSTEP * ROWB * i, voff = voff0 + RSTEP * ROWB * i;
          if (pos < cached_hi) {
            const uint32_t row = static_cast<uint32_t>(rows_at(k)[r]);
            cp_async16(smem_u32(kb + off), kq + static_cast<uint64_t>(row) * rowbytes);
            cp_async16(smem_u32(vb + voff), vq + static_cast<uint64_t>(row) * rowbytes);
          } else if (tail) {
            uint4 zk = make_uint4(0u, 0u, 0u, 0u), zv = zk;
            if (pos < kv_hi) {
              const int j = pos - seq;
              zk = *reinterpret_cast<const uint4*>(s_newk + j * ROWB + lq * 16);
              zv = *reinterpret_cast<const uint4*>(s_newv + j * ROWB + lq * 16);
            }
            *reinterpret_cast<uint4*>(kb + off) = zk;
            *reinterpret_cast<uint4*>(vb + voff) = zv;
          }
        }
      }
    };

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
      if (s < n_tiles) load_tile(s, s, false);
      cp_commit();
    }

    // ---- 2) warm L2 with this head group's gate rows (read in the epilogue)
    if (tid < 16 * L) {
      const int j = tid >> 4, line = tid & 15;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(qkv_b + static_cast<int64_t>(j) * p.qkv_stride +
                                                     (p.Hq + 2 * p.Hkv) * D + g * 16 * D + line * 64));
    }

    float rc[L], rsn[L];
    if (L == 1 && p.rope) {
#pragma unroll
      for (int j = 0; j < L; ++j) sincosf(static_cast<float>(pos0 + j) * fq, &rsn[j], &rc[j]);
    }
    const float2* s_cs = reinterpret_cast<const float2*>(smem + S::vt);  // L=8 RoPE table
    const int l8 = tid & 7;

    // ---- 3) Q: RMSNorm (+RoPE), e4m3 (unit RMS; the 5.47 factor lives in the softmax scale)
    if constexpr (L == 8) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int rr = 32 * i + (tid >> 3), j = rr >> 4, hq = rr & 15;
        float x[8];
        float ss = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          x[2 * c] = __low2float(xv[4 * i + c]);
          x[2 * c + 1] = __high2float(xv[4 * i + c]);
          ss = fmaf(x[2 * c], x[2 * c], ss);
          ss = fmaf(x[2 * c + 1], x[2 * c + 1], ss);
        }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        const float rs = rsqrtf(ss * (1.f / D) + p.eps);
#pragma unroll
        for (int c = 0; c < 8; ++c) x[c] *= rs;
        if (p.rope) {
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const float2 cs = s_cs[j * 32 + 4 * l8 + c];
            const float y0 = x[2 * c] * cs.x - x[2 * c + 1] * cs.y;
            const float y1 = x[2 * c] * cs.y + x[2 * c + 1] * cs.x;
            x[2 * c] = y0;
            x[2 * c + 1] = y1;
          }
        }
        const int h = hq >> 3, row = j * 8 + (hq & 7);
        *reinterpret_cast<uint2*>(s_q + row * 128 + (((4 * h + (l8 >> 1)) ^ (row & 7)) << 4) + 8 * (l8 & 1)) =
            pack_fp8x8(x);
      }
    } else {
#pragma unroll
      for (int i = 0; i < NR; ++i) {
        const int r = warp + C::NWARPS * i;
        const int j = r >> 4, hql = r & 15;
        float x0 = __low2float(xv[i]), x1 = __high2float(xv[i]);
        const float rs = rsqrtf(warp_sum(x0 * x0 + x1 * x1) * (1.f / D) + p.eps);
        x0 *= rs;
        x1 *= rs;
        if (p.rope) {
          const float y0 = x0 * rc[j] - x1 * rsn[j];
          const float y1 = x0 * rsn[j] + x1 * rc[j];
          x0 = y0;
          x1 = y1;
        }
        const int h = hql >> 3, row = j * 8 + (hql & 7);
        *reinterpret_cast<uint32_t*>(s_q + ((h * C::QRP + row) * D + 2 * lane) * 2) = pack_f16x2(x0, x1);
      }
    }

    // ---- 4) the block's new keys/values: only the last chunk needs (and stores) them
    if (L == 8 && last) {
      const int kvsel = tid >> 7, rr = (tid & 127) >> 3, j = rr >> 1, h = rr & 1;  // kvsel: warp-uniform
      float x[8] = {__low2float(kx[0]), __high2float(kx[0]), __low2float(kx[1]), __high2float(kx[1]),
                    __low2float(vx[0]), __high2float(vx[0]), __low2float(vx[1]), __high2float(vx[1])};
      if (kvsel == 0) {
        float ss = 0.f;
#pragma unroll
        for (int c = 0; c < 8; ++c) ss = fmaf(x[c], x[c], ss);
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        const float rs = rsqrtf(ss * (1.f / D) + p.eps);
#pragma unroll
        for (int c = 0; c < 8; ++c) x[c] *= rs;
        if (p.rope) {
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const float2 cs = s_cs[j * 32 + 4 * l8 + c];
            const float y0 = x[2 * c] * cs.x - x[2 * c + 1] * cs.y;
            const float y1 = x[2 * c] * cs.y + x[2 * c + 1] * cs.x;
            x[2 * c] = y0;
            x[2 * c + 1] = y1;
          }
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) x[c] = x[c] / ksc;
      } else {
#pragma unroll
        for (int c = 0; c < 8; ++c) x[c] = x[c] / vsc;
      }
      const uint2 w = pack_fp8x8(x);
      *reinterpret_cast<uint2*>((kvsel ? s_newv : s_newk) + j * ROWB + h * D + 8 * l8) = w;
      const int64_t off = static_cast<int64_t>(nrow[0]) * (p.Hkv * D) + (2 * g + h) * D + 8 * l8;
      *reinterpret_cast<uint2*>((kvsel ? p.v_cache : p.k_cache) + off) = w;
    } else if (last) {
#pragma unroll
      for (int i = 0; i < NKV; ++i) {
        const int r = warp + C::NWARPS * i;
        if (r >= 2 * L) break;
        const int j = r >> 1, h = r & 1;
        float x0 = __low2float(kx[i]), x1 = __high2float(kx[i]);
        const float rs = rsqrtf(warp_sum(x0 * x0 + x1 * x1) * (1.f / D) + p.eps);
        x0 *= rs;
        x1 *= rs;
        if (p.rope) {
          const float y0 = x0 * rc[j] - x1 * rsn[j];
          const float y1 = x0 * rsn[j] + x1 * rc[j];
          x0 = y0;
          x1 = y1;
        }
        const uint16_t k8 = pack_fp8x2(x0 / ksc, x1 / ksc);
        const uint16_t v8 = pack_fp8x2(__low2float(vx[i]) / vsc, __high2float(vx[i]) / vsc);
        *reinterpret_cast<uint16_t*>(s_newk + j * ROWB + h * D + 2 * lane) = k8;
        *reinterpret_cast<uint16_t*>(s_newv + j * ROWB + h * D + 2 * lane) = v8;
        const int64_t off = static_cast<int64_t>(nrow[i]) * (p.Hkv * D) + (2 * g + h) * D + 2 * lane;
        *reinterpret_cast<uint16_t*>(p.k_cache + off) = k8;
        *reinterpret_cast<uint16_t*>(p.v_cache + off) = v8;
      }
    }


    // the prologue tiles' rows past the cached part: new keys/values (last chunk) or zeros
    __syncthreads();  // s_newk / s_newv complete
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
      const int tile_lo = chunk_lo + st * TT;
      if (st < n_tiles && tile_lo + TT > cached_hi) {
        uint8_t* kb = s_kv + st * 2 * TILEB;
        uint8_t* vb = kb + TILEB;
        constexpr int RSTEP = NTHR / 8;
#pragma unroll
        for (int i = 0; i < TT / RSTEP; ++i) {
          const int pos = tile_lo + lr0 + RSTEP * i;
          if (pos >= cached_hi) {
            uint4 zk = make_uint4(0u, 0u, 0u, 0u), zv = zk;
            if (pos < kv_hi) {
              const int j = pos - seq;
              zk = *reinterpret_cast<const uint4*>(s_newk + j * ROWB + lq * 16);
              zv = *reinterpret_cast<const uint4*>(s_newv + j * ROWB + lq * 16);
            }
            *reinterpret_cast<uint4*>(kb + koff0 + RSTEP * ROWB * i) = zk;
            *reinterpret_cast<uint4*>(vb + voff0 + RSTEP * ROWB * i) = zv;
          }
        }
      }
    }

    if constexpr (L == 1) {
      // Warp (h, half): kv head h, tokens rb .. rb + 31 of each tile, as two 16-token m-tiles. The score tile is
      // computed transposed, S^T = K Q^T (A = K rows straight from smem, B = the queries, loop-invariant), so no
      // M padding: thread (gid, tig) holds tokens gid / gid + 8 of each m-tile for q heads 2tig, 2tig + 1.
      // P^T goes back to the tensor core through movmatrix as the B operand of O^T = V^T P^T, whose A fragments
      // are exactly load_v16's output (V^T row 2m / 2m + 1 of m-tile m = dim 8 gid + 2m / + 1).
      const int h = warp & 1, half = warp >> 1;
      // Q^T B fragments (f16): k-step ks uses q[2ks] (dims 16tig+4ks, +1) and q[2ks+1] (+2, +3) of q head gid;
      // the K fragments use the same k order (16-byte chunk tig of the head's 64 bytes)
      uint32_t q[8];
      {
        const uint4* qp = reinterpret_cast<const uint4*>(s_q + ((h * C::QRP + gid) * D + 16 * tig) * 2);
        const uint4 q0 = qp[0], q1 = qp[1];
        q[0] = q0.x; q[1] = q0.y; q[2] = q0.z; q[3] = q0.w;
        q[4] = q1.x; q[5] = q1.y; q[6] = q1.z; q[7] = q1.w;
      }
      // per q head 2tig + j: running max, row sum (partial over this thread's tokens), exponent offset
      float m_run[2] = {-INFINITY, -INFINITY}, l_run[2] = {0.f, 0.f}, nb[2] = {-8.f, -8.f};
      float o[4][4];  // O^T m-tile m: (dim 8gid + 2m, heads 2tig / 2tig+1), (dim 8gid + 2m + 1, ...)
#pragma unroll
      for (int m = 0; m < 4; ++m) o[m][0] = o[m][1] = o[m][2] = o[m][3] = 0.f;

      for (int k = 0; k < n_tiles; ++k) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        {
          const int kn = k + STAGES - 1;
          if (kn < n_tiles) load_tile(kn, kn % STAGES, true);
          if constexpr (RING) {
            if (k + RR - 1 < n_tiles) load_rows(k + RR - 1);
          }
          cp_commit();
        }
        const uint8_t* kb = s_kv + (k % STAGES) * 2 * TILEB;
        const uint8_t* vb = kb + TILEB;
        const int tile_lo = chunk_lo + k * TT;
        const int rb = half * 32;
        float s[2][4];  // S^T m-tile mt: (token gid, heads 2tig, 2tig+1), (token gid + 8, ...)
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          const int r0 = rb + 16 * mt + gid, r1 = r0 + 8;
          const uint4 k0 = *reinterpret_cast<const uint4*>(kb + r0 * ROWB + (((h * 4 + tig) ^ swz(r0)) << 4));
          const uint4 k1 = *reinterpret_cast<const uint4*>(kb + r1 * ROWB + (((h * 4 + tig) ^ swz(r1)) << 4));
          const uint32_t w0[4] = {k0.x, k0.y, k0.z, k0.w}, w1[4] = {k1.x, k1.y, k1.z, k1.w};
          s[mt][0] = s[mt][1] = s[mt][2] = s[mt][3] = 0.f;
#pragma unroll
          for (int ks = 0; ks < 4; ++ks)
            mma_f16(s[mt], e4m3x2_lo(w0[ks]), e4m3x2_lo(w1[ks]), e4m3x2_hi(w0[ks]), e4m3x2_hi(w1[ks]), q[2 * ks],
                    q[2 * ks + 1]);
        }
        if (tile_lo + rb + 31 > seq) {
#pragma unroll
          for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int hf = 0; hf < 2; ++hf)
              if (tile_lo + rb + 16 * mt + 8 * hf + gid > seq) s[mt][2 * hf] = s[mt][2 * hf + 1] = -INFINITY;
        }
        // per-head maxima over the warp's 32 tokens (this thread's 4, then the 8 lanes sharing tig)
        float mx[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          float v = fmaxf(fmaxf(s[0][j], s[0][2 + j]), fmaxf(s[1][j], s[1][2 + j]));
          v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
          v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
          mx[j] = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
        }
        // lazy rescaling: the offsets move only when a head's max grew by more than TAU (log2 units); P = 2^(S sl2 -
        // nb) stays <= 2^(8 + TAU), inside f16
        constexpr float TAU = 6.f;
        if (__any_sync(0xffffffffu, (mx[0] - m_run[0]) * sl2 > TAU || (mx[1] - m_run[1]) * sl2 > TAU)) {
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const float m_new = fmaxf(m_run[j], mx[j]);
            const float m_use = (m_new == -INFINITY) ? 0.f : m_new;
            const float alpha = ex2((m_run[j] - m_use) * sl2);
            l_run[j] *= alpha;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
              o[m][j] *= alpha;
              o[m][2 + j] *= alpha;
            }
            m_run[j] = m_new;
            nb[j] = m_use * sl2 - 8.f;
          }
        }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            s[mt][e] = ex2(fmaf(s[mt][e], sl2, -nb[e & 1]));
            l_run[e & 1] += s[mt][e];
          }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          // P^T B fragments of k-step mt: (tokens 2tig, 2tig+1 | 8 + 2tig, 9 + 2tig; q head gid)
          const uint32_t pb0 = movm_trans(pack_f16x2(s[mt][0], s[mt][1]));
          const uint32_t pb1 = movm_trans(pack_f16x2(s[mt][2], s[mt][3]));
          uint32_t b01[8], b23[8];
          load_v16(vb, rb + 16 * mt, h, gid, tig, b01, b23);
#pragma unroll
          for (int m = 0; m < 4; ++m) mma_f16(o[m], b01[2 * m], b01[2 * m + 1], b23[2 * m], b23[2 * m + 1], pb0, pb1);
        }
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        l_run[j] += __shfl_xor_sync(0xffffffffu, l_run[j], 4);
        l_run[j] += __shfl_xor_sync(0xffffffffu, l_run[j], 8);
        l_run[j] += __shfl_xor_sync(0xffffffffu, l_run[j], 16);
      }

      // merge the two token halves of each head through smem into the CTA partial
      cp_wait<0>();
      __syncthreads();
      float* red = reinterpret_cast<float*>(s_kv);  // [4 warps][8 rows][PSTR]
      {
#pragma unroll
        for (int m = 0; m < 4; ++m)
#pragma unroll
          for (int e = 0; e < 4; ++e)
            red[(warp * 8 + 2 * tig + (e & 1)) * PSTR + 8 * gid + 2 * m + (e >> 1)] = o[m][e];
        if (gid == 0) {
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            red[(warp * 8 + 2 * tig + j) * PSTR + 64] = m_run[j];
            red[(warp * 8 + 2 * tig + j) * PSTR + 65] = l_run[j];
          }
        }
      }
      __syncthreads();
      {
        const int row = tid >> 3, d0 = (tid & 7) * 8;  // row = h * 8 + head
        const int hh = row >> 3, hq = row & 7;
        const float* A = red + (hh * 8 + hq) * PSTR;
        const float* Bq = red + ((hh + 2) * 8 + hq) * PSTR;
        const float mA = A[64], lA = A[65], mB = Bq[64], lB = Bq[65];
        const float M = fmaxf(mA, mB);
        const float Mu = (M == -INFINITY) ? 0.f : M;
        const float wA = ex2((mA - Mu) * sl2), wB = ex2((mB - Mu) * sl2);
        float* dst = s_part + row * PSTR;
#pragma unroll
        for (int i = 0; i < 8; ++i) dst[d0 + i] = A[d0 + i] * wA + Bq[d0 + i] * wB;
        if ((tid & 7) == 0) {
          dst[64] = M;
          dst[65] = lA * wA + lB * wB;
        }
      }
    } else {
      static_assert(L == 8, "L must be 1 or 8");
      // warpgroup h = kv head h; warp w = warp & 3 holds rows 16w + gid (token 2w) and 16w + gid + 8 (token 2w+1)
      const int h = warp >> 2, w = warp & 3;
      uint8_t* vt_all = smem + S::vt;
      // constant rows of both V^T buffers: row 64 = ones (row sums), rows 65..71 = 0 (made visible to the async
      // proxy by the first fence + barrier of the loop)
      for (int i = tid; i < 2 * 2 * 8 * 16; i += NTHR) {
        const int bh = i >> 7, rr = 64 + ((i >> 4) & 7), wd = i & 15;
        *reinterpret_cast<uint32_t*>(vt_all + (bh * VT_ROWS + rr) * 64 + wd * 4) = rr == 64 ? 0x38383838u : 0u;
      }
      // V -> V^T byte transpose. Warp `warp` owns the 16-byte chunk `warp` of the V rows (head h, dims
      // 16 w + 4 wd + d); pass kh covers tokens 32 kh + 16 cgl + 2 tq + {0, 1, 8, 9}, which land at bytes
      // 4 tq + {0..3} of the 16-byte chunk cg = 2 kh + cgl of the V^T rows: the k order of the P fragments.
      // Dim 16 w + 4 wd + d is stored in V^T row 16 w + {0,1,4,5}[wd] + {0,2,8,10}[d], which makes both the reads
      // and the writes bank-conflict free with plain base + immediate addressing; the partial store undoes it.
      const int wd = lane & 3, tq = (lane >> 2) & 3, cgl = lane >> 4;
      const int rd0 = (16 * cgl + 2 * tq) * ROWB + ((warp ^ tq ^ (cgl << 2)) << 4) + 4 * wd;
      const int vrow0 = 16 * w + (wd & 1) + 4 * (wd >> 1);
      const int c0 = cgl ^ (2 * (wd >> 1));  // 64-byte swizzle: physical chunk = cg ^ ((row >> 1) & 3)
      const int wa_e = (h * VT_ROWS + vrow0) * 64 + (c0 << 4) + 4 * tq;            // d = 0 (d = 2: + 512)
      const int wa_o = (h * VT_ROWS + vrow0 + 2) * 64 + ((c0 ^ 1) << 4) + 4 * tq;  // d = 1 (d = 3: + 512)
      // loop-invariant shared-window addresses of this thread's V-transpose reads / writes, made opaque so the
      // compiler keeps them in registers instead of recomputing them from the thread index every tile
      uint32_t a_rd = smem_u32(s_kv + TILEB + rd0), a_we = smem_u32(vt_all + wa_e), a_wo = smem_u32(vt_all + wa_o);
      asm volatile("" : "+r"(a_rd), "+r"(a_we), "+r"(a_wo));
      const uint64_t dq = desc_sw128(smem_u32(s_q) + 64 * h);
      const uint64_t dk0 = desc_sw128(smem_u32(s_kv) + 64 * h);
      const uint64_t dv0 = desc_sw64(smem_u32(vt_all + h * VT_ROWS * 64));

      // softmax in FP32 as in FA3 (S accumulates in FP32 on the tensor core): P = 2^(S sl2 - nb) with nb = m sl2 - 6
      // kept per row, rounded to e4m3 for P V; the partial's m is (nb + 6) / sl2
      float m_run[2] = {-INFINITY, -INFINITY};
      float nbf[2] = {-6.f, -6.f};
      float o[36];
#pragma unroll
      for (int i = 0; i < 36; ++i) o[i] = 0.f;
      {
        // sep: S of this warp's rows (gid: token 2w, gid + 8: token 2w + 1) against the L new keys (columns 2 tig,
        // +1) on mma.sync e4m3; causal mask; the offsets from the row maxima (finite: new key 0 is in every row's
        // range); P V on mma.sync f16 straight into the accumulators, in their V^T column order (column 64: row
        // sums). Branch-free (selects; for !sep everything is masked and the state stays the empty one): defining
        // the accumulators under a branch makes ptxas serialize the loop's wgmma pipeline (C7515).
        float c[4] = {0.f, 0.f, 0.f, 0.f};
        const int r0 = 16 * w + gid, r1 = r0 + 8;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int ch = 4 * h + 2 * ks;
          const uint8_t* q0 = s_q + r0 * 128 + 4 * tig;
          const uint8_t* q1 = s_q + r1 * 128 + 4 * tig;
          const uint8_t* kr = s_newk + gid * ROWB + h * D + 32 * ks + 4 * tig;
          mma_e4m3(c, *reinterpret_cast<const uint32_t*>(q0 + ((ch ^ (r0 & 7)) << 4)),
                   *reinterpret_cast<const uint32_t*>(q1 + ((ch ^ (r1 & 7)) << 4)),
                   *reinterpret_cast<const uint32_t*>(q0 + (((ch + 1) ^ (r0 & 7)) << 4)),
                   *reinterpret_cast<const uint32_t*>(q1 + (((ch + 1) ^ (r1 & 7)) << 4)),
                   *reinterpret_cast<const uint32_t*>(kr), *reinterpret_cast<const uint32_t*>(kr + 16));
        }
        const int j0 = 2 * w;
        const float sv[4] = {sep && 2 * tig <= j0 ? c[0] : -INFINITY, sep && 2 * tig + 1 <= j0 ? c[1] : -INFINITY,
                             sep && 2 * tig <= j0 + 1 ? c[2] : -INFINITY, sep && 2 * tig + 1 <= j0 + 1 ? c[3] : -INFINITY};
#pragma unroll
        for (int e2 = 0; e2 < 2; ++e2) {
          float mx = fmaxf(sv[2 * e2], sv[2 * e2 + 1]);
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
          m_run[e2] = mx;
          nbf[e2] = sep ? mx * sl2 - 6.f : -6.f;
        }
        float pv[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) pv[e] = ex2(sv[e] * sl2 - nbf[e >> 1]);
        float ls[2] = {pv[0] + pv[1], pv[2] + pv[3]};
#pragma unroll
        for (int e2 = 0; e2 < 2; ++e2) {
          ls[e2] += __shfl_xor_sync(0xffffffffu, ls[e2], 1);
          ls[e2] += __shfl_xor_sync(0xffffffffu, ls[e2], 2);
        }
        const uint32_t pa0 = pack_f16x2(pv[0], pv[1]), pa1 = pack_f16x2(pv[2], pv[3]);
        const uint8_t* vr0 = s_newv + (2 * tig) * ROWB + h * D;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          const int np = 8 * n + gid, r = np & 15;  // V^T row (accumulator column) -> dim, as in the partial store
          const int dim = (np & ~15) + 4 * ((r & 1) | (((r >> 2) & 1) << 1)) + (((r >> 1) & 1) | (((r >> 3) & 1) << 1));
          const uint32_t vb = sep ? static_cast<uint32_t>(vr0[dim]) | (static_cast<uint32_t>(vr0[ROWB + dim]) << 8) : 0u;
          float d4[4] = {0.f, 0.f, 0.f, 0.f};
          mma_f16(d4, pa0, pa1, 0u, 0u, e4m3x2_lo(vb), 0u);
          o[4 * n] = d4[0];
          o[4 * n + 1] = d4[1];
          o[4 * n + 2] = d4[2];
          o[4 * n + 3] = d4[3];
        }
        // row sums: column 64 is tig 0's o[32] / o[34]; the other lanes' o[32 .. 35] are columns 66 .. 71 (zero V^T
        // rows, never read), so every lane takes them (a tig select would be a predicated write: C7514)
        o[32] = ls[0];
        o[34] = ls[1];
      }
      uint32_t pa[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) pa[i] = 0u;
      const int lo_max = p.window > 0 ? max(0, seq + (L - 1) - p.window + 1) : 0;

      int stage = 0, vbuf = 0, k = 0;
      do {  // n_tiles >= 1 for an active split; no zero-trip path (its accumulator zeroing would sit, in program
            // order, between the last P V and its wait and make ptxas serialize the wgmma pipeline)
        cp_wait<STAGES - 2>();
        fence_proxy_async();
        __syncthreads();
        {
          const int kn = k + STAGES - 1;
          if (kn < n_tiles) load_tile(kn, stage == 0 ? STAGES - 1 : stage - 1, true);
          if constexpr (RING) {
            if (k + RR - 1 < n_tiles) load_rows(k + RR - 1);
          }
          cp_commit();
        }
        // ---- S = Q K^T (e4m3 x e4m3 -> f32), asynchronous (behind the previous tile's P V) while V is transposed
        float sacc[32];
        wg_fence();
        {
          const uint64_t dks = dk0 + static_cast<uint64_t>(stage * (2 * TILEB >> 4));
          wgmma_e4m3_ss_f32(sacc, dq, dks, 0);
          wgmma_e4m3_ss_f32(sacc, dq + 2, dks + 2, 1);
        }
        wg_commit();
        {
          const uint32_t rs = a_rd + stage * (2 * TILEB);
          const uint32_t vofs = vbuf * S::vtbuf;  // keeps bit 5 clear: (a + vofs) ^ 32 == a ^ 32 + vofs
          uint32_t x[8];
          x[0] = lds_u32<0>(rs);
          x[1] = lds_u32<128>(rs);
          x[2] = lds_u32<1024>(rs);
          x[3] = lds_u32<1152>(rs);
          x[4] = lds_u32<4096>(rs);
          x[5] = lds_u32<4096 + 128>(rs);
          x[6] = lds_u32<4096 + 1024>(rs);
          x[7] = lds_u32<4096 + 1152>(rs);
#pragma unroll
          for (int kh = 0; kh < 2; ++kh) {
            const uint32_t x0 = x[4 * kh], x1 = x[4 * kh + 1], x2 = x[4 * kh + 2], x3 = x[4 * kh + 3];
            const uint32_t t01l = __byte_perm(x0, x1, 0x5140), t01h = __byte_perm(x0, x1, 0x7362);
            const uint32_t t23l = __byte_perm(x2, x3, 0x5140), t23h = __byte_perm(x2, x3, 0x7362);
            const uint32_t ve = (a_we + vofs) ^ (32 * kh), vo = (a_wo + vofs) ^ (32 * kh);
            sts_u32<0>(ve, __byte_perm(t01l, t23l, 0x5410));
            sts_u32<0>(vo, __byte_perm(t01l, t23l, 0x7632));
            sts_u32<512>(ve, __byte_perm(t01h, t23h, 0x5410));
            sts_u32<512>(vo, __byte_perm(t01h, t23h, 0x7632));
          }
        }
        wg_wait0();  // this tile's S and the previous tile's P V
        reg_fence(sacc);
        reg_fence(o);
        reg_fence_u(pa);

        // The scores are read from the accumulators, masked on the fly, and never written back: writing the wgmma
        // accumulators here would make ptxas serialize the in-flight P V behind the next S (C7515).
        const int tile_lo = chunk_lo + k * TT;
        const bool masked = (tile_lo < lo_max) || (tile_lo + TT - 1 > (sep ? seq - 1 : seq));
        int lo_j[2], hi_j[2];
#pragma unroll
        for (int e2 = 0; e2 < 2; ++e2) {
          const int j = 2 * w + e2;
          lo_j[e2] = p.window > 0 ? max(0, seq + j - p.window + 1) : 0;
          hi_j[e2] = sep ? seq - 1 : seq + j;
        }
        // score of row gid + 8 rh, column 8 n + 2 tig + c; -inf outside the row's window / causal range
        auto score = [&](const int rh, const int n, const int c) -> float {
          const float v = sacc[4 * n + 2 * rh + c];
          const int pos = tile_lo + 8 * n + 2 * tig + c;
          return masked && (pos < lo_j[rh] || pos > hi_j[rh]) ? -INFINITY : v;
        };
        {
          float mx[2];
#pragma unroll
          for (int rh = 0; rh < 2; ++rh) {
            float m = -INFINITY;
#pragma unroll
            for (int n = 0; n < 8; ++n) m = fmaxf(m, fmaxf(score(rh, n, 0), score(rh, n, 1)));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            mx[rh] = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
          }
          // Lazy rescaling: the offsets move (and O is rescaled) only when a row's P would exceed 2^(6 + TAU),
          // TAU = 2.5, which keeps P inside e4m3 (448 = 2^8.8); a row's first finite max always moves them.
          bool move = false;
#pragma unroll
          for (int rh = 0; rh < 2; ++rh)
            move |= mx[rh] != -INFINITY && (m_run[rh] == -INFINITY || mx[rh] * sl2 - nbf[rh] > 8.5f);
          if (__any_sync(0xffffffffu, move)) {
#pragma unroll
            for (int e2 = 0; e2 < 2; ++e2) {
              const float m_new = fmaxf(m_run[e2], mx[e2]);
              const float nb_new = (m_new == -INFINITY ? 0.f : m_new) * sl2 - 6.f;
              const float alpha = ex2(nbf[e2] - nb_new);
#pragma unroll
              for (int n = 0; n < 9; ++n) {
                o[4 * n + 2 * e2] *= alpha;
                o[4 * n + 2 * e2 + 1] *= alpha;
              }
              m_run[e2] = m_new;
              nbf[e2] = nb_new;
            }
          }
        }
        // P = 2^(S sl2 - nb) in FP32, rounded to e4m3 fragments for the two 32-token k-steps; register 4kk + j: rows
        // gid (+8 if j odd), tokens 32kk + 16 (j >> 1) + {2tig, 2tig+1, 8+2tig, 9+2tig}
#pragma unroll
        for (int kk = 0; kk < 2; ++kk)
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int n = 4 * kk + 2 * (j >> 1), rh = j & 1;
            const float nb = nbf[rh];
            const float p0 = ex2(fmaf(score(rh, n, 0), sl2, -nb)), p1 = ex2(fmaf(score(rh, n, 1), sl2, -nb));
            const float p2 = ex2(fmaf(score(rh, n + 1, 0), sl2, -nb)), p3 = ex2(fmaf(score(rh, n + 1, 1), sl2, -nb));
            pa[4 * kk + j] = static_cast<uint32_t>(pack_fp8x2(p0, p1)) | (static_cast<uint32_t>(pack_fp8x2(p2, p3)) << 16);
          }
        fence_proxy_async();  // this thread's V^T writes -> async proxy
        if (h == 0) named_bar_sync<1, 128>();  // this warpgroup's V^T tile is complete
        else named_bar_sync<2, 128>();
        // ---- O += P V (and the row sums in column 64); completes behind the next tile's S
        reg_fence(o);
        reg_fence_u(pa);
        wg_fence();
        {
          const uint64_t dvb = dv0 + static_cast<uint64_t>(vbuf * (S::vtbuf >> 4));
          wgmma_e4m3_rs_n72(o, pa[0], pa[1], pa[2], pa[3], dvb);
          wgmma_e4m3_rs_n72(o, pa[4], pa[5], pa[6], pa[7], dvb + 2);
        }
        wg_commit();
        stage = stage == STAGES - 1 ? 0 : stage + 1;
        vbuf ^= 1;
      } while (++k < n_tiles);
      wg_wait0();
      reg_fence(o);
      reg_fence_u(pa);
      cp_wait<0>();
      __syncthreads();  // all warps done with the stage buffers before the partial overwrites them
#pragma unroll
      for (int e2 = 0; e2 < 2; ++e2) {
        const float l = __shfl_sync(0xffffffffu, o[32 + 2 * e2], lane & ~3);
        const int row = h * C::QR + 16 * w + gid + 8 * e2;
        float* dst = s_part + row * PSTR;
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int np = 8 * n + 2 * tig + e, r = np & 15;  // V^T row -> dim
            const int dim = (np & ~15) + 4 * ((r & 1) | (((r >> 2) & 1) << 1)) + (((r >> 1) & 1) | (((r >> 3) & 1) << 1));
            dst[dim] = o[4 * n + 2 * e2 + e];
          }
        if (tig == 0) {
          dst[64] = m_run[e2] == -INFINITY ? -INFINITY : (nbf[e2] + 6.f) / sl2;
          dst[65] = l;
        }
      }
    }
  }
}

// RMSNorm over the head's 64 dims (16 lanes x 4 dims) x sigmoid(gate) -> bf16 for row crow (= kv head * QR +
// token * 8 + q head) of block (b, g). Called by whole warps (the shuffles span 16 lanes); `store` masks the write.
template <int L>
__device__ __forceinline__ uint2 load_gate(const Params& p, const int b, const int g, const int crow, const int cd0) {
  using C = Cfg<L>;
  const int hh = crow / C::QR, r = crow % C::QR;
  const int qh = g * 16 + hh * 8 + (r & 7);
  const int64_t tok = static_cast<int64_t>(b) * L + (r >> 3);
  return *reinterpret_cast<const uint2*>(p.qkv + tok * p.qkv_stride + (p.Hq + 2 * p.Hkv) * D + qh * D + cd0);
}
// cp.async the gate rows of block (b, g) into smem: row crow (= kv head * QR + token * 8 + q head) at dst + 128 crow
template <int L>
__device__ __forceinline__ void stage_gates(const Params& p, const int b, const int g, uint8_t* dst) {
  using C = Cfg<L>;
  for (int i = threadIdx.x; i < C::R * 8; i += C::NTHR) {
    const int crow = i >> 3, c = i & 7;
    const int hh = crow / C::QR, r = crow % C::QR;
    const int qh = g * 16 + hh * 8 + (r & 7);
    const int64_t tok = static_cast<int64_t>(b) * L + (r >> 3);
    cp_async16(smem_u32(dst + crow * 128 + c * 16), p.qkv + tok * p.qkv_stride + (p.Hq + 2 * p.Hkv) * D + qh * D + c * 8);
  }
}
// graw: the row's gate values (load_gate), loaded ahead so several rows' DRAM round trips overlap
template <int L>
__device__ __forceinline__ void finalize_row(const Params& p, const int b, const int g, const int crow, const int cd0,
                                             const Acc4& acc, const float vsc, const bool store, const uint2 graw) {
  using C = Cfg<L>;
  const float inv = vsc / acc.l;
  float x[4] = {acc.o0 * inv, acc.o1 * inv, acc.o2 * inv, acc.o3 * inv};
  float ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  ss += __shfl_xor_sync(0xffffffffu, ss, 8);
  const float rs = rsqrtf(ss * (1.f / D) + p.eps);
  const int hh = crow / C::QR, r = crow % C::QR;
  const int qh = g * 16 + hh * 8 + (r & 7);
  const int64_t tok = static_cast<int64_t>(b) * L + (r >> 3);
  const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
  uint2 oraw;
  __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&oraw);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const float2 gf = __bfloat1622float2(g2[i]);
    const float s0 = __fdividef(1.f, 1.f + __expf(-gf.x));
    const float s1 = __fdividef(1.f, 1.f + __expf(-gf.y));
    o2[i] = __floats2bfloat162_rn(x[2 * i] * rs * s0, x[2 * i + 1] * rs * s1);
  }
  if (store) *reinterpret_cast<uint2*>(p.out + (tok * p.Hq + qh) * D + cd0) = oraw;
}

template <int L, int STAGES, int CL>
__global__ void __launch_bounds__(Cfg<L>::NTHR, L == 1 ? 3 : 2) attn_kernel(const __grid_constant__ Params p) {
  using C = Cfg<L>;
  using S = Smem<STAGES, L>;
  constexpr int NTHR = C::NTHR;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = L == 8 ? smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023) : smem_raw;
  uint8_t* s_kv = smem + S::kv;
  uint8_t* s_q = smem + S::q;
  uint8_t* s_newk = smem + S::newk;
  uint8_t* s_newv = smem + S::newv;
  int* s_misc = reinterpret_cast<int*>(smem + S::misc);
  int* s_rows = reinterpret_cast<int*>(smem + S::rows);
  float* s_part = reinterpret_cast<float*>(smem + S::part);

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gid = lane >> 2, tig = lane & 3;
  const int rank = static_cast<int>(cluster_rank());
  const int sc = blockIdx.x / CL;  // super-chunk (cluster) index
  const int b = blockIdx.y, g = blockIdx.z;
  const int bg = b * gridDim.z + g;

  const int seq = cached_len<L>(p, b);
  const int pos0 = p.rope ? static_cast<int>(__ldg(p.positions + b * L)) : 0;
  constexpr int NR = 16 * L / C::NWARPS;
  constexpr int NKV = (2 * L + C::NWARPS - 1) / C::NWARPS;
  __nv_bfloat162 xv[NR], kx[NKV], vx[NKV];
  long long nrow[NKV];
  load_inputs<L>(p, b, g, true, xv, kx, vx, nrow);
  const float fq = p.rope ? __ldg(p.inv_freq + lane) : 0.f;  // RoPE frequency of this lane
  // This CTA's split of a sequence of length sq: n_super * CL splits of the cached range [lo, sq) at tile-aligned,
  // proportional boundaries (every split gets cached / NC tokens +- one tile: an empty split would idle its cluster
  // slot through the combine wait); the last split also takes the L new tokens.
  struct Split {
    int lo, n_super, c_lo, c_hi;
    bool last, active;
  };
  auto split_of = [&](const int sq) -> Split {
    Split r;
    r.lo = p.window > 0 ? max(0, sq - p.window + 1) : 0;
    const int cached = sq - r.lo;
    r.n_super = max(1, (cached + CL * p.chunk - 1) / (CL * p.chunk));
    const int NC = r.n_super * CL, c = sc * CL + rank;
    auto bound = [&](int i) -> int {
      return i >= NC ? cached
                     : min(cached, static_cast<int>((static_cast<int64_t>(i) * cached / NC + TT / 2) / TT * TT));
    };
    r.c_lo = bound(c);
    r.c_hi = bound(c + 1);
    r.last = c == NC - 1;
    r.active = r.last || r.c_hi > r.c_lo;
    return r;
  };
  const Split sa = split_of(seq);
  if (sc >= sa.n_super) return;  // uniform over the cluster
  const int lo = sa.lo, n_super = sa.n_super, c_lo = sa.c_lo, c_hi = sa.c_hi;
  const bool last = sa.last, active = sa.active;
  const float ksc = __ldg(p.k_scale), vsc = __ldg(p.v_scale);
  const float sl2 = p.sl2 * ksc;

  if (active) {
    split_body<L, STAGES, false>(p, smem, b, g, seq, pos0, lo + c_lo, last ? seq + L : lo + c_hi, last, sl2, ksc, vsc, xv,
                                 kx, vx, fq, nrow);
  } else {
    // an empty split inside a partially used cluster
    for (int i = tid; i < C::R * PSTR; i += NTHR) {
      const int d = i % PSTR;
      s_part[i] = d == 64 ? -INFINITY : 0.f;
    }
  }

  // ---- 6) level-1 combine across the cluster through DSMEM: this CTA owns R / CL rows
  constexpr int RPC = C::R / CL;  // rows per CTA
  static_assert(RPC * 16 <= NTHR, "not enough threads for the combine");
  const bool cthr = tid < RPC * 16;
  const int crow = cthr ? rank * RPC + (tid >> 4) : 0;
  const int cd0 = (tid & 15) * 4;
  // the epilogue's gate values, loaded now so the round trip hides behind the cluster barrier and the combine
  const uint2 graw = load_gate<L>(p, b, g, crow, cd0);
  cluster_arrive();
  cluster_wait();
  Acc4 acc{-INFINITY, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (cthr) {
    const uint32_t base = smem_u32(s_part + crow * PSTR);
    float2 ml[CL];
    float4 ov[CL];
#pragma unroll
    for (int k = 0; k < CL; ++k) {
      const uint32_t ra = mapa(base, k);
      ml[k] = ld_dsmem_f2(ra + 64 * 4);
      ov[k] = ld_dsmem_f4(ra + cd0 * 4);
    }
    float M = -INFINITY;
#pragma unroll
    for (int k = 0; k < CL; ++k) M = fmaxf(M, ml[k].x);
#pragma unroll
    for (int k = 0; k < CL; ++k) {
      const float w = ex2((ml[k].x - M) * sl2);
      acc.l = fmaf(w, ml[k].y, acc.l);
      acc.o0 = fmaf(w, ov[k].x, acc.o0);
      acc.o1 = fmaf(w, ov[k].y, acc.o1);
      acc.o2 = fmaf(w, ov[k].z, acc.o2);
      acc.o3 = fmaf(w, ov[k].w, acc.o3);
    }
    acc.m = M;
  }
  cluster_arrive();  // our DSMEM reads are done; peers may exit once everyone arrived

  bool finalize = (n_super == 1);
  if (!finalize) {
    // ---- 7) level 2: partial of this cluster for our rows -> global; the last cluster combines
    float* wsp = p.ws + (static_cast<int64_t>(bg) * p.n_super_max + sc) * C::R * PSTR;
    if (cthr) {
      *reinterpret_cast<float4*>(wsp + crow * PSTR + cd0) = make_float4(acc.o0, acc.o1, acc.o2, acc.o3);
      if (cd0 == 0) *reinterpret_cast<float2*>(wsp + crow * PSTR + 64) = make_float2(acc.m, acc.l);
    }
    // release / acquire by thread 0 around the barriers (the partial's stores are ordered before thread 0's fence
    // by the barrier; the other clusters' partials are visible to every thread after the second barrier)
    __syncthreads();
    if (tid == 0) {
      fence_acq_rel_gpu();
      const int prev = atomicAdd(p.counters + bg * CL + rank, 1);
      const bool lastc = prev == n_super - 1;
      if (lastc) fence_acq_rel_gpu();
      s_misc[0] = lastc;
    }
    __syncthreads();
    finalize = s_misc[0] != 0;
    if (finalize) {
      // weights against a reference max (group 0: this cluster's own, else the first non-empty partial), rebased
      // only on a > 20 log2-unit jump. Up to 8 partials: the combine threads alone, one batch with all loads in
      // flight; more: every thread, ng groups of GT threads, group q taking partials q, q + ng, ... (still a single
      // round trip for up to 8 ng partials), the groups' results meeting in smem
      constexpr int GT = RPC * 16, NG = NTHR / GT;
      static_assert(NTHR % GT == 0, "merge groups");
      const int ng = n_super > 8 ? NG : 1;  // CTA-uniform
      const int q = tid / GT;
      const int crow_q = rank * RPC + ((tid % GT) >> 4);
      const float* w0 = p.ws + static_cast<int64_t>(bg) * p.n_super_max * C::R * PSTR + crow_q * PSTR;
      float mref = (q == 0 && acc.l > 0.f) ? acc.m : -INFINITY;
      Acc4 a2{0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
      for (int k0 = q < ng ? q : n_super; k0 < n_super; k0 += 8 * ng) {
        float2 ml[8];
        float4 ov[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float* wk = w0 + static_cast<int64_t>(min(k0 + i * ng, n_super - 1)) * C::R * PSTR;
          ml[i] = __ldcg(reinterpret_cast<const float2*>(wk + 64));
          ov[i] = __ldcg(reinterpret_cast<const float4*>(wk + cd0));
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          if (k0 + i * ng >= n_super || !(ml[i].y > 0.f)) continue;
          float d = (ml[i].x - mref) * sl2;
          if (d > 20.f) {
            const float a = ex2(-d);
            a2.l *= a;
            a2.o0 *= a; a2.o1 *= a; a2.o2 *= a; a2.o3 *= a;
            mref = ml[i].x;
            d = 0.f;
          }
          const float w = ex2(d);
          a2.l = fmaf(w, ml[i].y, a2.l);
          a2.o0 = fmaf(w, ov[i].x, a2.o0);
          a2.o1 = fmaf(w, ov[i].y, a2.o1);
          a2.o2 = fmaf(w, ov[i].z, a2.o2);
          a2.o3 = fmaf(w, ov[i].w, a2.o3);
        }
      }
      if (NG > 1 && ng > 1) {
        // scratch past this CTA's partial (peers may still be reading the partial over DSMEM)
        float* scr = reinterpret_cast<float*>(smem + (L == 1 ? 0 : C::R * PSTR * 4));
        if (q > 0 && q < ng) {
          float* e = scr + ((q - 1) * GT + tid % GT) * 6;
          e[0] = mref; e[1] = a2.l; e[2] = a2.o0; e[3] = a2.o1; e[4] = a2.o2; e[5] = a2.o3;
        }
        __syncthreads();
        if (q == 0) {
#pragma unroll
          for (int qq = 1; qq < NG; ++qq) {
            if (qq >= ng) break;
            const float* e = scr + ((qq - 1) * GT + tid) * 6;
            const float m2 = e[0], l2 = e[1];
            if (!(l2 > 0.f)) continue;
            const float M = fmaxf(mref, m2);
            const float wa = a2.l > 0.f ? ex2((mref - M) * sl2) : 0.f, wb = ex2((m2 - M) * sl2);
            a2.l = a2.l * wa + l2 * wb;
            a2.o0 = a2.o0 * wa + e[2] * wb;
            a2.o1 = a2.o1 * wa + e[3] * wb;
            a2.o2 = a2.o2 * wa + e[4] * wb;
            a2.o3 = a2.o3 * wa + e[5] * wb;
            mref = M;
          }
        }
      }
      if (cthr) {
        a2.m = mref;
        acc = a2;
      }
      if (tid == 0) p.counters[bg * CL + rank] = 0;
    }
  }
  if (finalize) finalize_row<L>(p, b, g, crow, cd0, acc, vsc, cthr, graw);  // CTA-uniform
  cluster_wait();
}

// Stream-K over a batch of full-attention sequences: each sequence's token range (new tokens included, padded to
// whole tiles) is concatenated and the result cut into gridDim.x equal, tile-aligned shares, one per CTA. The grid
// is the number of co-resident CTAs, so there is a single wave and no tail. A sequence inside one share is finalized
// directly; otherwise every share holding part of it writes a partial and the last one to finish merges them.
template <int L, int STAGES>
__global__ void __launch_bounds__(Cfg<L>::NTHR, L == 1 ? 3 : 2) attn_sk_kernel(const __grid_constant__ Params p) {
  using C = Cfg<L>;
  using S = Smem<STAGES, L>;
  constexpr int NTHR = C::NTHR;
  constexpr int R = C::R;
  constexpr int SKPB = R * (64 * 4 + 8);  // bytes of a stream-K partial (16-byte multiple)
  constexpr int NR = 16 * L / C::NWARPS;
  constexpr int NKV = (2 * L + C::NWARPS - 1) / C::NWARPS;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = L == 8 ? smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023) : smem_raw;
  int* s_misc = reinterpret_cast<int*>(smem + S::misc);
  float* s_part = reinterpret_cast<float*>(smem + S::part);
  int* s_pre = reinterpret_cast<int*>(smem + S::rows + S::RR * TT * 4);  // batch + 1 prefix sums
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = blockIdx.z, k = blockIdx.x, nk = gridDim.x, G = gridDim.z;
  const int B = p.batch;
  const float ksc = __ldg(p.k_scale), vsc = __ldg(p.v_scale);
  const float sl2 = p.sl2 * ksc;

  if (warp == 0) {
    int carry = 0;
    for (int base = 0; base < B; base += 32) {
      const int bb = base + lane;
      // cost of a sequence: its attended cached keys (the window's, on sliding layers) + the new tokens, padded
      int v = 0;
      if (bb < B) {
        const int sq = cached_len<L>(p, bb);
        v = ((p.window > 0 ? min(sq, p.window - 1) : sq) + L + TT - 1) / TT * TT + p.sk_cw;
      }
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += t;
      }
      if (bb < B) s_pre[bb + 1] = carry + v;
      carry += __shfl_sync(0xffffffffu, v, 31);
    }
    if (lane == 0) s_pre[0] = 0;
  }
  __syncthreads();
  const int total = s_pre[B];
  // Tile-aligned share boundaries s_bnd[0..nk], computed once: nk equal shares of the concatenated cost space.
  int* s_bnd = s_pre + (B + 1 + 3) / 4 * 4;
  const float tps = static_cast<float>(total) / (static_cast<float>(TT) * static_cast<float>(nk));  // tiles per share
  // Shares under a tile would let the rounding put empty shares between the non-empty shares of a sequence, which
  // never arrive at its merge (a deadlock): with that little work, one tile per share, the empty ones at the end.
  const bool tiny = tps < 1.f;
  for (int kk = tid; kk <= nk; kk += NTHR) {
    s_bnd[kk] = kk >= nk ? total : tiny ? min(total, kk * TT) : min(total, static_cast<int>(rintf(tps * static_cast<float>(kk))) * TT);
  }
  __syncthreads();
  auto share_of = [&](int x) -> int {  // the (non-empty) share holding token x: s_bnd[kk] <= x < s_bnd[kk + 1]
    if (tiny) return min(x / TT, nk - 1);
    int kk = static_cast<int>(static_cast<float>(x) / (tps * TT));
    kk = min(max(kk, 0), nk - 1);
    while (kk > 0 && s_bnd[kk] > x) --kk;
    while (kk < nk - 1 && s_bnd[kk + 1] <= x) ++kk;
    return kk;
  };
  const int r_lo = s_bnd[k], r_hi = s_bnd[k + 1];
  int b0 = 0;
  while (b0 < B && s_pre[b0 + 1] <= r_lo) ++b0;

  // Sequence b occupies [s_pre[b], s_pre[b + 1]) of the cost space: sk_cw of start-up cost (no tokens; it makes a
  // share that has to switch sequences take fewer tokens), then its tokens, padded to whole tiles.
  int n_done = 0;  // sequences processed so far by this share
  const float fq = p.rope ? __ldg(p.inv_freq + lane) : 0.f;
  for (int b = b0; b < B && s_pre[b] < r_hi; ++b) {
    const int seq = cached_len<L>(p, b);
    const int pos0 = p.rope ? static_cast<int>(__ldg(p.positions + b * L)) : 0;
    // the sequence's attended range is [lo_b, seq + L): cached keys lo_b .. seq - 1 (the window's on sliding layers)
    const int lo_b = p.window > 0 ? max(0, seq - p.window + 1) : 0, cached_b = seq - lo_b;
    const int pb = s_pre[b] + p.sk_cw;  // the sequence's first key, in cost space
    const int s0 = max(r_lo, pb) - pb, e0 = min(r_hi, s_pre[b + 1]) - pb;
    // nothing but start-up cost, or only the new tokens' tile tail (taken by the share holding the first new token)
    if (e0 <= s0 || s0 > cached_b) continue;
    const bool last = e0 > cached_b;
    const bool whole = s0 == 0 && last;

    __nv_bfloat162 xv[NR], kx[NKV], vx[NKV];
    long long nrow[NKV];
    load_inputs<L>(p, b, g, last, xv, kx, vx, nrow);
    split_body<L, STAGES, true>(p, smem, b, g, seq, pos0, lo_b + s0, last ? seq + L : lo_b + e0, last, sl2, ksc, vsc, xv,
                                kx, vx, fq, nrow);
    __syncthreads();  // the partial in s_part is complete

    if (whole) {
      // the gates of all rows in one round trip (into smem past the partial), then the epilogue
      uint8_t* s_gate = smem + S::part + R * PSTR * 4;
      stage_gates<L>(p, b, g, s_gate);
      cp_commit();
      cp_wait<0>();
      __syncthreads();
      const int cd0 = (tid & 15) * 4;
#pragma unroll 1
      for (int rb = 0; rb < R; rb += NTHR / 16) {
        const int crow = rb + (tid >> 4);
        const float* src = s_part + crow * PSTR;
        const float4 ov = *reinterpret_cast<const float4*>(src + cd0);
        const Acc4 acc{src[64], src[65], ov.x, ov.y, ov.z, ov.w};
        finalize_row<L>(p, b, g, crow, cd0, acc, vsc, true,
                        *reinterpret_cast<const uint2*>(s_gate + crow * 128 + cd0 * 2));
      }
    } else {
      const int kf = share_of(pb), kl = share_of(pb + cached_b);  // shares holding this sequence (kl: its new tokens)
      const int slot = n_done == 0 ? 0 : 1;                // a share's first / last sequence
      // stream-K partial, SKPB bytes: O / l as FP32 [R][64] (FP32 like FA3's split accumulators), then (m, l) as
      // float2 [R]
      {
        uint8_t* wsp = reinterpret_cast<uint8_t*>(p.ws) + ((static_cast<int64_t>(g) * nk + k) * 2 + slot) * SKPB;
        for (int i = tid; i < R * 16; i += NTHR) {  // row i >> 4, dims 4 (i & 15) ..
          const int row = i >> 4, d0 = (i & 15) * 4;
          const float* src = s_part + row * PSTR;
          const float4 ov = *reinterpret_cast<const float4*>(src + d0);
          const float l = src[65], inv = l > 0.f ? 1.f / l : 0.f;
          *reinterpret_cast<float4*>(wsp + row * 256 + d0 * 4) = make_float4(ov.x * inv, ov.y * inv, ov.z * inv, ov.w * inv);
          if (d0 == 0) *reinterpret_cast<float2*>(wsp + R * 256 + row * 8) = make_float2(src[64], l);
        }
      }
      // the share holding the sequence's first token records which of its slots it used (all later shares use 0)
      if (k == kf && tid == 0) p.counters[(B + b) * G + g] = slot;
      // Distributed merge. The participants are the shares that end inside this sequence (nothing after it: shares
      // kf .. kl - 1, and kl if the next sequence starts in a later share); share kf + i merges rows [i rpp, (i+1)
      // rpp) of all np partials once every share has arrived. The grid is one wave of co-resident CTAs and a share
      // only ever waits at its last sequence, after its own arrival, so the waits cannot deadlock.
      const int np = kl - kf + 1;
      const int P = (kl - kf) + (s_bnd[kl + 1] <= s_pre[b + 1] ? 1 : 0);
      const bool participant = r_hi <= s_pre[b + 1];
      __syncthreads();
      if (tid == 0) {
        fence_acq_rel_gpu();  // release the CTA's partial (ordered before by the barrier)
        atomicAdd(p.counters + b * G + g, 1);
        if (participant)
          while (ld_acquire(p.counters + b * G + g) < np) __nanosleep(32);
      }
      __syncthreads();
      if (participant) {
        const int rpp = ((R + P - 1) / P + 1) & ~1;  // rows per participant (even: 16-byte o slices)
        const int rlo = min(R, (k - kf) * rpp), rhi = min(R, rlo + rpp);
        const int slot_kf = __ldcg(p.counters + (B + b) * G + g);
        constexpr int RP = NTHR / 16;  // rows per pass (16 threads x 4 dims per row)
        const int cd0 = (tid & 15) * 4;
#pragma unroll 1
        for (int rb = rlo; rb < rhi; rb += RP) {
          const int nr = min(RP, rhi - rb);
          const int row = rb + (tid >> 4);
          const bool act = (tid >> 4) < nr;
          const uint2 graw = load_gate<L>(p, b, g, act ? row : rb, cd0);
          // weights relative to a reference max of the row: w_k = l_k 2^((m_k - ref) sl2); the first non-empty partial
          // sets the reference (d = +inf rebases), later ones move it only if they exceed it by > 20 log2 units
          // (rare: the shares' maxima are maxima over thousands of keys)
          float mref = -INFINITY;
          float Lx = 0.f, Ox[4] = {0.f, 0.f, 0.f, 0.f};
          __syncthreads();  // s_part (smem from 0) is free: everyone is past the partial write
          const int sb = nr * 264;  // smem bytes of one partial's slice: o rows (256 B) then (m, l) (8 B)
          const int cap = S::q / sb;
#pragma unroll 1
          for (int c0 = 0; c0 < np; c0 += cap) {
            const int nc = min(cap, np - c0);
            for (int i = tid; i < nc * nr * 17; i += NTHR) {
              const int kc = i / (nr * 17), rem = i - kc * (nr * 17), r = rem / 17, c = rem - r * 17;
              const int kk = kf + c0 + kc;
              const int sl = kk == kf ? slot_kf : 0;
              const uint8_t* src = reinterpret_cast<const uint8_t*>(p.ws) + ((static_cast<int64_t>(g) * nk + kk) * 2 + sl) * SKPB;
              uint8_t* dst = smem + kc * sb;
              if (c < 16) cp_async16(smem_u32(dst + r * 256 + c * 16), src + (rb + r) * 256 + c * 16);
              else cp_async8(smem_u32(dst + nr * 256 + r * 8), src + R * 256 + (rb + r) * 8);
            }
            cp_commit();
            cp_wait<0>();
            __syncthreads();
            if (act) {
#pragma unroll 4
              for (int kc = 0; kc < nc; ++kc) {
                const uint8_t* sp = smem + kc * sb;
                const float2 ml = *reinterpret_cast<const float2*>(sp + nr * 256 + (tid >> 4) * 8);
                const float4 ov = *reinterpret_cast<const float4*>(sp + (tid >> 4) * 256 + cd0 * 4);
                if (!(ml.y > 0.f)) continue;  // no key of this row in that share
                float d = (ml.x - mref) * sl2;
                if (d > 20.f) {  // rebase this row
                  const float a = ex2(-d);
                  Lx *= a;
                  Ox[0] *= a; Ox[1] *= a; Ox[2] *= a; Ox[3] *= a;
                  mref = ml.x;
                  d = 0.f;
                }
                const float w = ml.y * ex2(d);
                Lx += w;
                Ox[0] = fmaf(w, ov.x, Ox[0]);
                Ox[1] = fmaf(w, ov.y, Ox[1]);
                Ox[2] = fmaf(w, ov.z, Ox[2]);
                Ox[3] = fmaf(w, ov.w, Ox[3]);
              }
            }
            __syncthreads();  // the slices are consumed
          }
          const Acc4 a{mref, act ? Lx : 1.f, Ox[0], Ox[1], Ox[2], Ox[3]};
          finalize_row<L>(p, b, g, act ? row : rb, cd0, a, vsc, act, graw);  // whole warps (16-lane shuffles)
        }
        // the last participant out (every participant has read the slot by now) resets the sequence's counters, so the
        // next launch, of any shape, starts from zeros
        __syncthreads();
        if (tid == 0 && atomicAdd(p.counters + (2 * B + b) * G + g, 1) == P - 1) {
          p.counters[b * G + g] = 0;
          p.counters[(B + b) * G + g] = 0;
          p.counters[(2 * B + b) * G + g] = 0;
        }
      }
    }
    ++n_done;
    __syncthreads();  // smem is reused by the next sequence of this share
  }
}

/// \brief The tensors one launch reads and writes, as passed from Python (all device tensors).
struct Operands {
  tvm::ffi::TensorView qkv;            // bf16 [tokens, (2 Hq + 2 Hkv) * 64], row stride arbitrary
  tvm::ffi::TensorView cache_seqlens;  // int32 [batch]
  tvm::ffi::TensorView positions;      // int64 [tokens]
  tvm::ffi::TensorView page_table;     // int32 [batch, width], row stride arbitrary
  tvm::ffi::TensorView cache_loc;      // int64 [tokens]
  tvm::ffi::TensorView k_cache;        // e4m3 [rows, Hkv, 64], contiguous, written in place
  tvm::ffi::TensorView v_cache;        // e4m3 [rows, Hkv, 64], contiguous, written in place
  tvm::ffi::TensorView k_scale;        // float32 [1]
  tvm::ffi::TensorView v_scale;        // float32 [1]
  tvm::ffi::TensorView inv_freq;       // float32 [32]
  tvm::ffi::TensorView out;            // bf16 [tokens, Hq * 64]
  tvm::ffi::TensorView ws;             // float32, level-2 partials
  tvm::ffi::TensorView counters;       // int32, zero between launches
};

/// \brief Validate the operands for q_len L and fill the kernel parameters (the launch fields are set by the caller).
template <int L>
inline Params make_params(const Operands& t, int64_t page_size, int64_t window, double sl2, double eps, bool rope) {
  using namespace host;
  auto B = SymbolicSize{"batch"}, T = SymbolicSize{"tokens"}, QW = SymbolicSize{"qkv_width"};
  auto QS = SymbolicSize{"qkv_stride"}, PW = SymbolicSize{"page_table_width"}, PS = SymbolicSize{"page_table_stride"};
  auto Rows = SymbolicSize{"cache_rows"}, Hkv = SymbolicSize{"kv_heads"}, OW = SymbolicSize{"out_width"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({T, QW}).with_strides({QS, 1}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(
      t.qkv);
  TensorMatcher({B}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(t.cache_seqlens);
  TensorMatcher({T}).with_dtype<int64_t>().with_device<kDLCUDA>(device).verify(t.positions).verify(t.cache_loc);
  TensorMatcher({B, PW}).with_strides({PS, 1}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(t.page_table);
  TensorMatcher({Rows, Hkv, D}).with_dtype<fp8_e4m3_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(t.k_cache).verify(
      t.v_cache);
  TensorMatcher({1}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(t.k_scale).verify(t.v_scale);
  TensorMatcher({32}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(t.inv_freq);
  TensorMatcher({T, OW}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(t.out);
  const int64_t kv_heads = Hkv.unwrap(), q_heads = OW.unwrap() / D;
  CHECK_HOST(OW.unwrap() % D == 0 && kv_heads % 2 == 0 && q_heads == 8 * kv_heads)
      << "gated attention: need 8 query heads per KV head and an even number of KV heads";
  CHECK_HOST(QW.unwrap() == (2 * q_heads + 2 * kv_heads) * D) << "gated attention: unexpected qkv width " << QW.unwrap();
  CHECK_HOST(T.unwrap() == B.unwrap() * L) << "gated attention: " << T.unwrap() << " tokens for batch " << B.unwrap();
  CHECK_HOST(Rows.unwrap() < (int64_t(1) << 31)) << "gated attention: the cache has too many rows";
  CHECK_HOST(page_size >= 1 && window >= 0) << "gated attention: bad page size or window";
  Params p{};
  p.qkv = static_cast<const __nv_bfloat16*>(t.qkv.data_ptr());
  p.cache_seqlens = static_cast<const int*>(t.cache_seqlens.data_ptr());
  p.positions = static_cast<const int64_t*>(t.positions.data_ptr());
  p.page_table = static_cast<const int*>(t.page_table.data_ptr());
  p.cache_loc = static_cast<const long long*>(t.cache_loc.data_ptr());
  p.k_cache = static_cast<uint8_t*>(t.k_cache.data_ptr());
  p.v_cache = static_cast<uint8_t*>(t.v_cache.data_ptr());
  p.k_scale = static_cast<const float*>(t.k_scale.data_ptr());
  p.v_scale = static_cast<const float*>(t.v_scale.data_ptr());
  p.inv_freq = static_cast<const float*>(t.inv_freq.data_ptr());
  p.out = static_cast<__nv_bfloat16*>(t.out.data_ptr());
  p.ws = static_cast<float*>(t.ws.data_ptr());
  p.counters = static_cast<int*>(t.counters.data_ptr());
  p.Hq = static_cast<int>(q_heads);
  p.Hkv = static_cast<int>(kv_heads);
  p.qkv_stride = static_cast<int>(QS.unwrap());
  p.pt_stride = static_cast<int>(PS.unwrap());
  p.page_size = static_cast<int>(page_size);
  p.window = static_cast<int>(window);
  p.rope = rope ? 1 : 0;
  p.batch = static_cast<int>(B.unwrap());
  p.sl2 = static_cast<float>(sl2);
  p.eps = static_cast<float>(eps);
  return p;
}

template <typename Kernel>
inline void allow_max_smem(Kernel kernel, bool non_portable_cluster) {
  host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024));
  host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  if (non_portable_cluster)
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
}

}  // namespace gated_attn

/**
 * \brief Cluster launcher: every request is split over `n_super_max` clusters of kCluster CTAs per KV-head pair.
 * \tparam L        Tokens per request (1 or 8).
 * \tparam kStages  cp.async / TMA-free KV pipeline depth.
 * \tparam kCluster CTAs per cluster (the first-level combine width).
 * \param chunk     Target cached tokens per CTA.
 * \param n_super_max Clusters along the sequence; requests shorter than n_super_max * kCluster * chunk leave the rest idle.
 * \param ws / counters Level-2 partials (used when n_super_max > 1) and the arrival counters.
 */
template <int L, int kStages, int kCluster>
struct MuseSparkGatedAttentionCluster {
  static void
  run(tvm::ffi::TensorView qkv,
      tvm::ffi::TensorView cache_seqlens,
      tvm::ffi::TensorView positions,
      tvm::ffi::TensorView page_table,
      tvm::ffi::TensorView cache_loc,
      tvm::ffi::TensorView k_cache,
      tvm::ffi::TensorView v_cache,
      tvm::ffi::TensorView k_scale,
      tvm::ffi::TensorView v_scale,
      tvm::ffi::TensorView inv_freq,
      tvm::ffi::TensorView out,
      tvm::ffi::TensorView ws,
      tvm::ffi::TensorView counters,
      int64_t page_size,
      int64_t window,
      int64_t chunk,
      int64_t n_super_max,
      double sl2,
      double eps,
      bool rope) {
    using namespace gated_attn;
    const Operands t{qkv, cache_seqlens, positions, page_table, cache_loc, k_cache, v_cache, k_scale, v_scale, inv_freq,
                     out, ws, counters};
    Params p = make_params<L>(t, page_size, window, sl2, eps, rope);
    p.chunk = static_cast<int>(chunk);
    p.n_super_max = static_cast<int>(n_super_max);
    const int64_t groups = p.Hkv / 2;
    CHECK_HOST(chunk > 0 && n_super_max > 0 && chunk % TT == 0) << "gated attention: bad split plan";
    CHECK_HOST(counters.numel() >= p.batch * groups * kCluster) << "gated attention: counters too small";
    CHECK_HOST(n_super_max == 1 || ws.numel() >= p.batch * groups * n_super_max * Cfg<L>::R * PSTR)
        << "gated attention: workspace too small";
    auto kernel = attn_kernel<L, kStages, kCluster>;
    static const bool configured = (allow_max_smem(kernel, kCluster > 8), true);
    (void)configured;
    const size_t smem = Smem<kStages, L>::bytes(static_cast<int>(chunk), false);
    host::LaunchKernel(
        dim3(static_cast<unsigned>(n_super_max * kCluster), static_cast<unsigned>(p.batch), static_cast<unsigned>(groups)),
        dim3(Cfg<L>::NTHR),
        qkv.device(),
        smem)
        .enable_cluster(dim3(kCluster, 1, 1))(kernel, p);
  }
};

/**
 * \brief Stream-K launcher for batches: `num_ctas` co-resident CTAs per KV-head pair, each taking an equal share of the
 *        concatenated (tile-padded) sequences.
 * \param sequence_cost Tokens charged for starting a sequence in a share (a multiple of 64): a share that switches
 *                      sequences pays a second prologue and a partial write.
 */
template <int L, int kStages>
struct MuseSparkGatedAttentionStreamK {
  static void
  run(tvm::ffi::TensorView qkv,
      tvm::ffi::TensorView cache_seqlens,
      tvm::ffi::TensorView positions,
      tvm::ffi::TensorView page_table,
      tvm::ffi::TensorView cache_loc,
      tvm::ffi::TensorView k_cache,
      tvm::ffi::TensorView v_cache,
      tvm::ffi::TensorView k_scale,
      tvm::ffi::TensorView v_scale,
      tvm::ffi::TensorView inv_freq,
      tvm::ffi::TensorView out,
      tvm::ffi::TensorView ws,
      tvm::ffi::TensorView counters,
      int64_t page_size,
      int64_t window,
      int64_t num_ctas,
      int64_t sequence_cost,
      double sl2,
      double eps,
      bool rope) {
    using namespace gated_attn;
    const Operands t{qkv, cache_seqlens, positions, page_table, cache_loc, k_cache, v_cache, k_scale, v_scale, inv_freq,
                     out, ws, counters};
    Params p = make_params<L>(t, page_size, window, sl2, eps, rope);
    p.n_super_max = static_cast<int>(num_ctas);
    p.sk_cw = static_cast<int>(sequence_cost);
    const int64_t groups = p.Hkv / 2;
    CHECK_HOST(num_ctas > 0 && sequence_cost % TT == 0) << "gated attention: bad stream-K plan";
    CHECK_HOST(counters.numel() >= 3 * p.batch * groups) << "gated attention: counters too small";
    CHECK_HOST(ws.numel() * 4 >= groups * num_ctas * 2 * Cfg<L>::R * (64 * 2 + 8)) << "gated attention: workspace too small";
    auto kernel = attn_sk_kernel<L, kStages>;
    static const bool configured = (allow_max_smem(kernel, false), true);
    (void)configured;
    // dynamic smem: the pipeline, then the prefix sums of the batch and the share boundaries
    const size_t smem = Smem<kStages, L>::bytes(0, true) + (static_cast<size_t>(p.batch) + 1 + 3) / 4 * 16 +
                        (static_cast<size_t>(num_ctas) + 1 + 3) / 4 * 16;
    host::LaunchKernel(dim3(static_cast<unsigned>(num_ctas), 1, static_cast<unsigned>(groups)), dim3(Cfg<L>::NTHR), qkv.device(), smem)(
        kernel, p);
  }
};

}  // namespace sglang
