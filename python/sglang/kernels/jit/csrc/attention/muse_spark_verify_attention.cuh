// Muse Spark's whole TARGET_VERIFY attention block on SM90 as one cooperative kernel: what
// MuseSpark1xAttention.gated_attention runs between the QKV and output projections with the FA3 backend, an FP8 E4M3
// KV cache (no k/v scales), page size 1 and 8 draft tokens per request (DFLASH):
//   per-head RMS norm of q and k (and interleaved RoPE on sliding layers), the block's K/V written to the cache,
//   q cast to FP8, FA3's paged attention, then the weightless output RMS norm times sigmoid(gate).
// Stock launches 8-9 kernels per layer for this; at verify sizes the launches and their round trips through memory
// cost about as much as the attention itself.
//
// Rounding follows stock wherever stock's bytes can be reproduced:
//  - q and k as the Triton FusedQKNorm: fp32 sum of squares in its reduction tree (BLOCK_M 4 or 8, qk_tree), rsqrt,
//    x * rstd rounded to bf16, RoPE on the bf16 values from rotary_emb.cos_sin_cache with Triton's FMA association,
//    bf16 again, then e4m3 (RN, saturating). The softmax scale is not folded into q. So q bytes and the K/V bytes
//    written to the cache equal stock's (store_cache skips the reserved slot 0, and so does this kernel).
//  - softmax as FA3 does it for FP8: fp32 S accumulators (wgmma e4m3 x e4m3), a running row max updated every tile,
//    p = 2^(S * scale_log2 - (max * scale_log2 - 8)) rounded to e4m3 for the PV, accumulators rescaled when the max
//    moves, row sums in fp32 from the unrounded p.
//  - a = O / l rounded to bf16 (FA3 returns bf16), then norm_gate.cuh's arithmetic in its reduction order for this
//    number of tokens (gate_vec: 4 or 8 elements per lane).
// The attention output a cannot be bit-identical to FA3's: FA3 rounds P relative to its split-local running max and
// picks its split plan per call. The differences are of the kind and size FA3 shows against itself under another
// split count or batch composition.
//
// Work split. A CTA is 2 consumer warpgroups (one KV head each: 8 query heads x 8 tokens = 64 rows) and a producer
// warpgroup that streams 64-key tiles (K and V rows of both heads, 16 KB) through a 2-slot ring with cp.async, from
// page-table words fetched one tile ahead. The grid is static: (splits, 1, batch). Split 0 of a request takes its
// first few tiles and the block's own 8 tokens (normalized in registers, written to the cache at write_loc and kept
// in shared memory, so nothing is read back through the cache); the other splits take the remaining tiles in turn.
// Only cache_seqlens - 8 (the cached keys) and the window bound which page-table entries are read: the tail of a
// row may hold anything, and the row stride is a run-time value. Each split adds its partial O and l, scaled to a
// fixed 2^0 reference, into one of ncc fp32 copies per request (red.add); after a grid barrier every CTA finalizes
// some (request, row, 8-dim) items: the sum over the copies, a = O / l, the norm and the gate. The fp32 adds make the
// result depend on their order in rare last-bit cases (up to ~3e-4 of the bf16 outputs differ between runs);
// everything else is fixed by the batch size. A fixed-order merge (one slot per split, summed in order) is fully
// deterministic but was measured 5-13% slower on sliding layers up to 16 requests and 23% on full layers at one.
// A faster "flat" full-layer grid (claims and stealing across requests, 5-12% less time at 4-32 requests) exists in
// the lab version; it is left out because its partition, hence its e4m3 roundings, change from run to run.
//
// The launch is cooperative: the grid barrier needs every CTA resident. Sliding layers run one CTA per SM (the
// consumers get 208 registers), full layers two (104).
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>

#include <cstdint>

namespace sglang {

namespace muse_spark_verify {

using u8 = unsigned char;
using u16 = unsigned short;
using u32 = unsigned int;
using u64 = unsigned long long;
using i64 = long long;

constexpr int kL = 8;                                        // tokens per request (the verify block)
constexpr int kHq = 16, kHkv = 2, kHeadDim = 64;             // per GPU
constexpr int kRows = kHkv * kL * (kHq / kHkv);              // 128 rows per request: 2 KV heads x 8 tokens x 8 heads
constexpr int kQkvStride = (2 * kHq + 2 * kHkv) * kHeadDim;  // 2304: q | k | v | gate
constexpr int kRowBytes = kHkv * kHeadDim;                   // one cache row, both KV heads
constexpr int kOwf = 2;                                      // tiles split 0 gives up for the block's own tile
constexpr int kPollNs = 40;
constexpr int kIdxLS = 10;                                   // page-table words: 2 slots of 1 KB
constexpr int kStages = 2, kNvb = 2;                         // K/V ring slots, V^T buffers
constexpr int kCopyFloats = kRows * 65;                      // per merge copy: O [128][64] + l [128]
constexpr int kMaxCopies = 32;                               // batch x copies
// shared memory (bytes)
constexpr int kTileBytes = 16384;  // 64 keys x (128 B K + 128 B V): K per head [2][64][64 B], then V [64][128 B]
constexpr int kVtHead = 4608;      // V^T per head: [72 rows][64 keys] e4m3, 64B swizzle
constexpr int kVtBytes = 2 * kVtHead;
constexpr int kOffVt = kStages * kTileBytes;
constexpr int kOffQs = kOffVt + kNvb * kVtBytes;  // [2 heads][64 rows][64 B] e4m3, 64B swizzle
constexpr int kOffNewKv = kOffQs + 8192;          // [2 heads][8 tokens][K 64 | V 64]
constexpr int kOffIdx = kOffNewKv + 2048;         // [2 slots][16 rows][4] int: a producer thread's 4 rows of a tile
constexpr int kOffBar = kOffIdx + 2048;           // mbarriers: full @0, empty @32, page-table words @64, @72
constexpr int kOffMeta = kOffBar + 128;           // [slot] keys of the slot (-1: end of the stream), [12] grid epoch
constexpr int kOffCos = kOffMeta + 640;           // sliding: cos/sin [8 tokens][32][2] fp32
constexpr int kOffLv = kOffCos + 2048;            // full: the V^T lane constants, 16 B per consumer thread
constexpr u32 kDescHi = 0x80000020u;              // wgmma descriptor bits 32-63: stride 512, 64B swizzle

// Devices whose dynamic shared memory limit is raised, per kernel ([kSliding]). Internal linkage: a function-local
// static of the host template would be one symbol shared with any other loaded module holding these templates.
namespace {
uint64_t g_smem_attr_devices[2] = {0, 0};
}  // namespace

template <bool kSliding>
struct Cfg {
  static constexpr int kMinBlocks = kSliding ? 1 : 2;   // CTAs per SM
  static constexpr int kPregs = kSliding ? 64 : 32;     // producer registers (setmaxnreg)
  static constexpr int kCregs = kSliding ? 208 : 104;   // consumer registers
  // full layers keep the V^T lane constants in shared memory: under 104 registers they would spill
  static constexpr bool kLaneTable = !kSliding;
  static constexpr int kSmem = kOffLv + (kLaneTable ? 4096 : 0) + 1024;  // + 1 KB for the alignment
};

struct Params {
  const u16* qkv;      // [T][2304] bf16
  const i64* pos;      // [T] RoPE positions (sliding)
  const i64* loc;      // [T] cache rows to write (out_cache_loc / swa_out_cache_loc); row 0 is never written
  const int* cseq;     // [B] cache_seqlens: cached tokens + 8
  const int* table;    // [B][tstride] page table (full pool or SWA sub-pool)
  u8* kc;              // [slots][2][64] e4m3, this layer
  u8* vc;
  const float* cos_sin;  // [max_pos][64] cos | sin (sliding)
  u16* out;            // [T][1024] bf16
  int* cnt1;           // [2] grid-barrier counters (parity)
  int* cnt2;           // [1] grid-barrier epoch
  float* acc;          // [B * ncc][kCopyFloats] merge copies, zero between launches
  u8* qdbg;            // optional [T][16][64]: the e4m3 query bytes
  u16* adbg;           // optional [T][1024]: a, as FA3 returns it
  int B, ncc, ipc, tstride, window, qtree, ngv;
  float scale_log2, eps;
};

// ---------------------------------------------------------------- helpers
__device__ __forceinline__ float neg_inf() { return -__int_as_float(0x7f800000); }
template <typename T>
__device__ __forceinline__ T unif(T x) { return __shfl_sync(0xffffffffu, x, 0); }
// the same value, opaque: ptxas keeps it in a register instead of recomputing it inside a loop
template <typename T>
__device__ __forceinline__ T opq(T x) { return __shfl_xor_sync(0xffffffffu, x, 0); }
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(u32 dst, const void* src, int n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_async4(u32 dst, const void* src, int n) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ uint4 lds128(u32 a) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ void sts128(u32 a, uint4 v) {
  asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ u32 lds32(u32 a) {
  u32 v;
  asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ void ldsm_x4_trans(u32 addr, u32& r0, u32& r1, u32& r2, u32& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr)
               : "memory");
}
__device__ __forceinline__ void stsm_x4(u32 addr, u32 a, u32 b, u32 c, u32 d) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(addr), "r"(a), "r"(b), "r"(c), "r"(d)
               : "memory");
}
__device__ __forceinline__ u32 prmt2(u32 a, u32 b, u32 sel) {
  u32 d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float shfl_xor(float v, int m) { return __shfl_xor_sync(0xffffffffu, v, m); }
// 4 fp32 -> 4 e4m3 bytes (p0 lowest), RN, saturating; full-width intermediates (a half-register merge here once let
// ptxas CSE identical halves into a stale merge source)
__device__ __forceinline__ u32 pack4_e4m3(float p0, float p1, float p2, float p3) {
  u32 d;
  asm("{\n .reg .b16 h0, h1;\n .reg .b32 w0, w1;\n cvt.rn.satfinite.e4m3x2.f32 h0, %2, %1;\n"
      " cvt.rn.satfinite.e4m3x2.f32 h1, %4, %3;\n mov.b32 w0, {h0, h0};\n mov.b32 w1, {h1, h1};\n"
      " prmt.b32 %0, w0, w1, 0x5410;\n}"
      : "=r"(d)
      : "f"(p0), "f"(p1), "f"(p2), "f"(p3));
  return d;
}
__device__ __forceinline__ float bf16_to_f32(u32 h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ u32 f32_to_bf16(float f) {
  u16 h;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(f));
  return h;
}
__device__ __forceinline__ float bf16r(float f) { return bf16_to_f32(f32_to_bf16(f)); }  // RN to bf16, as fp32
__device__ __forceinline__ u64 make_desc(u32 saddr, u32 lbo, u32 sbo, u32 swz) {
  u64 d = 0;
  d |= (u64)((saddr & 0x3FFFFu) >> 4);
  d |= (u64)((lbo >> 4) & 0x3FFFu) << 16;
  d |= (u64)((sbo >> 4) & 0x3FFFu) << 32;
  d |= (u64)swz << 62;
  return d;
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
// operand fences: pin accumulator / fragment registers here (reads cannot move above, writes cannot move below)
__device__ __forceinline__ void fence4(float* d) {
  asm volatile("" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])::"memory");
}
template <int N>
__device__ __forceinline__ void fence_acc(float (*d)[4]) {
#pragma unroll
  for (int n = 0; n < N; ++n) fence4(d[n]);
}
__device__ __forceinline__ void fence_regs(u32* a) {
  asm volatile("" : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])::"memory");
}
// generic-proxy smem writes (st.shared, cp.async) -> visible to the async proxy (wgmma operand reads)
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
// S[64x64] (+)= Q . K^T over 64 keys at once, e4m3, both K-major smem descriptors, fp32 accumulators
__device__ __forceinline__ void wg_qk64(float* d, u64 da, u64 db, int scale_d) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,"
      "%30,%31}, %32, %33, p, 1, 1;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(scale_d));
}
// O[64x64] += P (e4m3 registers) . V^T (K-major e4m3 from smem), fp32 accumulators
__device__ __forceinline__ void wg_pv64(float* d, u32* a, u64 db) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,"
      "%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1;"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+r"(a[0]),
        "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
      : "l"(db));
}
__device__ __forceinline__ int ld_acquire(const int* a) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ int atom_add_acqrel(int* a, int v) {
  int old;
  asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], %2;" : "=r"(old) : "l"(a), "r"(v) : "memory");
  return old;
}
__device__ __forceinline__ void red_add(float* a, float v) {
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(v) : "memory");
}
__device__ __forceinline__ void red_add4(float* a, float x, float y, float z, float w) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
// mbarriers (producer / consumer hand-off)
__device__ __forceinline__ void mbar_init(u32 bar, u32 count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void mbar_arrive(u32 bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
// one arrival once all of this thread's earlier cp.async copies have landed (the count was set at init: noinc)
__device__ __forceinline__ void mbar_cp_arrive(u32 bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(u32 bar, u32 parity) {
  asm volatile(
      "{\n.reg .pred q;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra W_%=;\n}" ::"r"(bar),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void csync() { asm volatile("bar.sync 1, 256;" ::: "memory"); }  // the consumers only

// ---- q / k RMS as the Triton FusedQKNorm (_qk_rms_norm_fwd_kernel) computes it: pair sums fma(x0, x0, x1 * x1), then
// its butterfly over the 32 pair sums. tree 0 (BLOCK_M 4: 32 lanes x 2 elements): masks 16, 8, 4, 2, 1; tree 1
// (BLOCK_M 8: 16 lanes x 4 elements): the lane's two pairs first, then masks 8, 4, 2, 1. rsqrt(sum / 64 + eps).
__device__ __forceinline__ float qk_rstd(const uint4* raw, int tree, float eps) {
  float pp[32];
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    const u32 w[4] = {raw[c].x, raw[c].y, raw[c].z, raw[c].w};
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      const float a = bf16_to_f32(w[d] & 0xffff), b = bf16_to_f32(w[d] >> 16);
      pp[4 * c + d] = fmaf(a, a, b * b);
    }
  }
  float ss;
  if (tree == 0) {
#pragma unroll
    for (int k = 0; k < 16; ++k) pp[k] = pp[k] + pp[k + 16];
#pragma unroll
    for (int k = 0; k < 8; ++k) pp[k] = pp[k] + pp[k + 8];
#pragma unroll
    for (int k = 0; k < 4; ++k) pp[k] = pp[k] + pp[k + 4];
#pragma unroll
    for (int k = 0; k < 2; ++k) pp[k] = pp[k] + pp[k + 2];
    ss = pp[0] + pp[1];
  } else {
#pragma unroll
    for (int v = 0; v < 16; ++v) pp[v] = pp[2 * v] + pp[2 * v + 1];
#pragma unroll
    for (int v = 0; v < 8; ++v) pp[v] = pp[v] + pp[v + 8];
#pragma unroll
    for (int v = 0; v < 4; ++v) pp[v] = pp[v] + pp[v + 4];
#pragma unroll
    for (int v = 0; v < 2; ++v) pp[v] = pp[v] + pp[v + 2];
    ss = pp[0] + pp[1];
  }
  return rsqrtf(ss * (1.f / 64.f) + eps);
}
// 8 dims (4 pairs) of a normalized row: x * rstd -> bf16; kRope: the interleaved rotation of the bf16 values with the
// pair's cos / sin, as Triton contracts it (even: fma(xe, c, -(xo s)), odd: fma(xo, c, xe s)), -> bf16; then e4m3
template <bool kRope>
__device__ __forceinline__ uint2 qk_chunk8(uint4 raw, float rstd, const float* cs) {
  const u32 w[4] = {raw.x, raw.y, raw.z, raw.w};
  float y[8];
#pragma unroll
  for (int d = 0; d < 4; ++d) {
    const float xe = bf16r(rstd * bf16_to_f32(w[d] & 0xffff)), xo = bf16r(rstd * bf16_to_f32(w[d] >> 16));
    if constexpr (kRope) {
      const float c = cs[2 * d], sn = cs[2 * d + 1];
      y[2 * d] = bf16r(fmaf(xe, c, -(xo * sn)));
      y[2 * d + 1] = bf16r(fmaf(xo, c, xe * sn));
    } else {
      y[2 * d] = xe;
      y[2 * d + 1] = xo;
    }
  }
  return make_uint2(pack4_e4m3(y[0], y[1], y[2], y[3]), pack4_e4m3(y[4], y[5], y[6], y[7]));
}

// ---- cooperative finalize: CTA s owns items [s * ipc, (s + 1) * ipc) of the B x 1024 (request, row, 8-dim chunk)
// items: the sum over the kNcc copies, a = O / l rounded to bf16, then rms_norm_gate (norm_gate.cuh) on it in its
// order: per-lane fmaf sums over its ngv consecutive elements, butterfly with masks from the top,
// rsqrt(ss / 64 + eps), (x * rstd) * sigmoid(gate), sigmoid = __fdividef(1, 1 + __expf(-g))
template <int kNcc>
__device__ __forceinline__ void finalize(const Params& p, u8* smem, int s, int tid, int lane) {
  constexpr int CH = 256 / kNcc;
  const int ipc = p.ipc, items = p.B * kRows * 8;
  const int j = tid / kNcc, c = tid % kNcc;
  const int item0 = s * ipc;
  float* stg = (float*)smem;
  for (int base = 0; base < ipc; base += CH) {
    const int it = item0 + base + j;
    const bool ld = (base + j < ipc) && (it < items);
    float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0;
    float lc = 0.f;
    float* cb = nullptr;
    int row = 0, l8 = 0;
    if (ld) {
      const int bi = it >> 10;
      row = (it >> 3) & 127;
      l8 = it & 7;
      cb = p.acc + ((i64)bi * kNcc + c) * kCopyFloats;
      const float* a = cb + row * 64 + l8 * 8;
      v0 = __ldcg((const float4*)a);
      v1 = __ldcg((const float4*)(a + 4));
      if (l8 == 0) lc = __ldcg(cb + kRows * 64 + row);
    }
    const int it2 = item0 + base + tid;
    const bool ok = (tid < CH) && (base + tid < ipc) && (it2 < items);
    const int bi2 = ok ? it2 >> 10 : 0, row2 = ok ? (it2 >> 3) & 127 : 0, l82 = ok ? it2 & 7 : 0;
    const int hh2 = row2 >> 6, r6 = row2 & 63, tok = r6 >> 3, qh = hh2 * 8 + (r6 & 7);
    const uint4 graw =
        ok ? *(const uint4*)(p.qkv + ((i64)bi2 * kL + tok) * kQkvStride + (kHq + 2 * kHkv) * 64 + qh * 64 + l82 * 8)
           : make_uint4(0, 0, 0, 0);
    float lf1 = 0.f;
    if constexpr (kNcc == 1) {
      lf1 = __shfl_sync(0xffffffffu, lc, lane & ~7);  // the row sum from the row's l8 == 0 lane
    } else {
      float* st = stg + (c * CH + j) * 9;
      st[0] = v0.x; st[1] = v0.y; st[2] = v0.z; st[3] = v0.w;
      st[4] = v1.x; st[5] = v1.y; st[6] = v1.z; st[7] = v1.w;
      st[8] = lc;
    }
    if (ld) {  // clear for the next launch (stream order separates launches)
      float* a = cb + row * 64 + l8 * 8;
      *(float4*)a = make_float4(0.f, 0.f, 0.f, 0.f);
      *(float4*)(a + 4) = make_float4(0.f, 0.f, 0.f, 0.f);
      if (l8 == 0) cb[kRows * 64 + row] = 0.f;
    }
    if constexpr (kNcc > 1) csync();
    if (tid < (CH > 32 ? CH : 32)) {
      float lf = ok ? 0.f : 1.f, o[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      if constexpr (kNcc == 1) {
        if (ok) {
          o[0] = v0.x; o[1] = v0.y; o[2] = v0.z; o[3] = v0.w;
          o[4] = v1.x; o[5] = v1.y; o[6] = v1.z; o[7] = v1.w;
          lf = lf1;
        }
      } else if (ok) {
#pragma unroll
        for (int cc = 0; cc < kNcc; ++cc) {
          const float* q = stg + (cc * CH + tid) * 9;
#pragma unroll
          for (int d = 0; d < 8; ++d) o[d] += q[d];
          lf += q[8 - 9 * l82];  // the l of the row's l8 == 0 item
        }
      }
      const float inv = lf > 0.f ? 1.f / lf : 0.f;
      u32 aw[4];
      float x[8];
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        aw[d] = f32_to_bf16(o[2 * d] * inv) | (f32_to_bf16(o[2 * d + 1] * inv) << 16);
        x[2 * d] = bf16_to_f32(aw[d] & 0xffff);
        x[2 * d + 1] = bf16_to_f32(aw[d] >> 16);
      }
      float ss;
      if (p.ngv == 4) {  // 16 lanes x 4 elements per row
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          s0 = fmaf(x[d], x[d], s0);
          s1 = fmaf(x[4 + d], x[4 + d], s1);
        }
        s0 += shfl_xor(s0, 4); s0 += shfl_xor(s0, 2); s0 += shfl_xor(s0, 1);
        s1 += shfl_xor(s1, 4); s1 += shfl_xor(s1, 2); s1 += shfl_xor(s1, 1);
        ss = s0 + s1;
      } else {  // 8 lanes x 8 elements per row
        float s0 = 0.f;
#pragma unroll
        for (int d = 0; d < 8; ++d) s0 = fmaf(x[d], x[d], s0);
        s0 += shfl_xor(s0, 4); s0 += shfl_xor(s0, 2); s0 += shfl_xor(s0, 1);
        ss = s0;
      }
      const float rstd = rsqrtf(ss / 64.f + p.eps);
      const u32 gw[4] = {graw.x, graw.y, graw.z, graw.w};
      u32 ow[4];
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        const float g0 = bf16_to_f32(gw[d] & 0xffff), g1 = bf16_to_f32(gw[d] >> 16);
        float y0 = x[2 * d] * rstd, y1 = x[2 * d + 1] * rstd;
        y0 *= __fdividef(1.0f, 1.0f + __expf(-g0));
        y1 *= __fdividef(1.0f, 1.0f + __expf(-g1));
        ow[d] = f32_to_bf16(y0) | (f32_to_bf16(y1) << 16);
      }
      if (ok) {
        const i64 oo = ((i64)bi2 * kL + tok) * (kHq * 64) + qh * 64 + l82 * 8;
        *(uint4*)(p.out + oo) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        if (p.adbg != nullptr) *(uint4*)(p.adbg + oo) = make_uint4(aw[0], aw[1], aw[2], aw[3]);
      }
    }
    if constexpr (kNcc > 1) {
      if (base + CH < ipc) csync();
    }
  }
}

template <bool kSliding>
__global__ void __launch_bounds__(384, Cfg<kSliding>::kMinBlocks) verify_attention_kernel(const Params p) {
  using C = Cfg<kSliding>;
  extern __shared__ __align__(1024) u8 smem_raw[];
  u8* smem = smem_raw + ((0u - (u32)__cvta_generic_to_shared(smem_raw)) & 1023u);  // swizzle atoms need 1 KB alignment
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const bool producer = tid >= 256;
  const int s = blockIdx.z * gridDim.x + blockIdx.x, sq = blockIdx.x;  // CTA of the grid, split of the request
  const int b = blockIdx.z;
  u8* Qs = smem + kOffQs;
  u8* newkv = smem + kOffNewKv;
  const u32 tiles = smem_u32(smem), vt0 = smem_u32(smem + kOffVt), bar0 = smem_u32(smem + kOffBar);
  auto full_bar = [&](int st) { return bar0 + 8 * st; };
  auto empty_bar = [&](int st) { return bar0 + 32 + 8 * st; };
  int* meta = (int*)(smem + kOffMeta);
  const int* tab = p.table + (i64)b * p.tstride;
  // seq: cached keys; first: the window's first key; origin: position of the request's tile 0 (seq - origin is a
  // multiple of 64, so every tile is whole and the last one ends at seq)
  int seq, first, origin;

  if (tid == 0) {
    for (int st = 0; st < kStages; ++st) {
      mbar_init(full_bar(st), 128);
      mbar_init(empty_bar(st), 256);
      meta[st] = 64;
    }
    mbar_init(bar0 + 64, 128);
    mbar_init(bar0 + 72, 128);
    mbar_fence_init();
  }
  __syncthreads();
  if (tid == 0) {  // the grid barrier's epoch
    cp_async4(smem_u32(meta + 12), p.cnt2, 4);
    cp_commit();
  }

  if (producer) {
    // =============================== producer warpgroup ===============================
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(C::kPregs));
    // thread pt: 16 B chunk cch (0..7) of the K row (128 B, both heads) and of the V row of rows prow + 16k, k = 0..3
    const int pt = tid - 256, prow = pt >> 3, cch = pt & 7;
    const u32 kso = opq((u32)((cch >> 2) * 4096 + prow * 64 + (((cch & 3) ^ ((prow >> 1) & 3)) << 4)));
    const u32 vso = opq((u32)(8192 + prow * 128 + ((cch ^ (prow & 7)) << 4)));
    const u8* const kbc0 = p.kc + cch * 16;
    const u8* const vbc0 = p.vc + cch * 16;
    const u64 kbc = ((u64)opq((u32)((u64)kbc0 >> 32)) << 32) | opq((u32)(u64)kbc0);
    const u64 vbc = ((u64)opq((u32)((u64)vbc0 >> 32)) << 32) | opq((u32)(u64)vbc0);
    const u32 idx0 = smem_u32(smem + kOffIdx);
    const u32 idxl = opq(idx0 + (u32)prow * 16u);  // this thread's 4 rows of a tile: + slot * 1024
    const u32 idxd = opq(idx0 + (u32)(pt & 15) * 16u + (u32)((pt >> 4) & 3) * 4u);  // where its index copy lands
    seq = unif(p.cseq[b]) - kL;
    first = kSliding ? max(seq - p.window + 1, 0) : 0;
    origin = first - (64 - (seq - first) % 64) % 64;
    // static tiles of the request, planned from its real length (never from the page-table width): split 0 (it also
    // packs the block's own tile) takes wo tiles, the other splits share the rest in turn
    const int nsp = gridDim.x;
    const int wo = nsp > 1 ? max((seq - origin) / 64 / nsp - kOwf, 1) : (1 << 28);
    auto tile_k = [&](int i) -> int {
      if (sq == 0) return i < wo ? origin + i * 64 : (1 << 30);
      return origin + (wo + (sq - 1) + i * (nsp - 1)) * 64;
    };
    // the page-table words of tile kn, async, landed long before the tile starts; only those in [first, seq)
    auto start_idx = [&](int kn, u32 cn) {
      if (kn + 64 > seq) return;
      if (pt < 64) {
        const bool ok = kn + pt >= first;
        cp_async4(idxd + ((cn & 1u) << kIdxLS), ok ? (const void*)(tab + (kn + pt)) : (const void*)tab, ok ? 4 : 0);
      }
      mbar_cp_arrive(bar0 + 64 + 8 * (cn & 1u));
      cp_commit();
    };
    u32 X = 0, Cn = 0;
    int Cy = 1;
    auto slot_wait = [&](u32 st) { mbar_wait(empty_bar(st), ~(X >> 1) & 1u); };  // first round: passes at once
    int knx = tile_k(0);
    start_idx(knx, 0u);
    for (;;) {
      const int k0 = knx;
      if (k0 >= seq) break;
      const u32 sl = Cn & 1u;
      mbar_wait(bar0 + 64 + 8 * sl, (Cn >> 1) & 1u);
      ++Cn;
      const uint4 ids = lds128(idxl + (sl << kIdxLS));
      knx = tile_k(Cy++);
      start_idx(knx, Cn);  // the next tile's words are on their way
      const u32 st = X & 1u;
      slot_wait(st);
      const u32 stb = tiles + st * kTileBytes;
      const u32 dk = stb + kso, dv = stb + vso;
      const u32 r4[4] = {ids.x, ids.y, ids.z, ids.w};
      if (k0 < first) {  // the window's first tile: rows before the first key are zero-filled (no read)
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const bool ok = k0 + prow + 16 * k >= first;
          const i64 r64 = ok ? (i64)r4[k] : 0;
          cp_async16(dk + k * 1024, (const u8*)kbc + r64 * kRowBytes, ok ? 16 : 0);
          cp_async16(dv + k * 2048, (const u8*)vbc + r64 * kRowBytes, ok ? 16 : 0);
        }
      } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const u64 r64 = r4[k];
          cp_async16(dk + k * 1024, (const u8*)kbc + r64 * kRowBytes, 16);
          cp_async16(dv + k * 2048, (const u8*)vbc + r64 * kRowBytes, 16);
        }
      }
      mbar_cp_arrive(full_bar(st));
      cp_commit();
      ++X;
    }
    {  // end of the stream
      const u32 st = X & 1u;
      slot_wait(st);
      if (pt == 0) meta[st] = -1;
      mbar_cp_arrive(full_bar(st));
      cp_commit();
      cp_wait_all();
    }
    return;  // (the consumers use their own barrier from here on)
  }

  // =============================== consumer warpgroups ===============================
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(C::kCregs));
  const int hh = unif(warp >> 2), mt = unif(warp & 3);
  seq = unif(p.cseq[b]) - kL;
  first = kSliding ? max(seq - p.window + 1, 0) : 0;
  origin = first - (64 - (seq - first) % 64) % 64;
  const bool owns_new = sq == 0;  // the request's first split: the block's own tokens, the cache write

  // ---- Q / new-KV loads: this thread's query row (whole: the RMS needs Triton's tree), the new key row and value chunk
  const int q_hh2 = tid >> 7, q_r = (tid >> 1) & 63, q_hf = tid & 1;
  uint4 qraw[8];
  const u16* qp = p.qkv + ((i64)b * kL + (q_r >> 3)) * kQkvStride + (q_hh2 * 8 + (q_r & 7)) * 64;
#pragma unroll
  for (int c = 0; c < 8; ++c) qraw[c] = *(const uint4*)(qp + c * 8);
  const float* cs = nullptr;
  if constexpr (kSliding) {  // cos / sin of the block's positions, from SGLang's table
    float* csw = (float*)(smem + kOffCos);
    const int j = tid >> 5, f = tid & 31;
    const float* row = p.cos_sin + p.pos[(i64)b * kL + j] * 64;
    csw[tid * 2] = row[f];
    csw[tid * 2 + 1] = row[32 + f];
    cs = csw;
    csync();
  }
  {  // queries: this thread packs half of its row
    const int hh2 = q_hh2, r = q_r, tok = r >> 3;
    const float rstd = qk_rstd(qraw, p.qtree, p.eps);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int l8 = q_hf * 4 + c;
      // (reloaded: a run-time index into qraw would put it on the stack)
      const uint2 w = qk_chunk8<kSliding>(*(const uint4*)(qp + l8 * 8), rstd, cs + (tok * 32 + l8 * 4) * 2);
      *(uint2*)(Qs + hh2 * 4096 + r * 64 + (((l8 >> 1) ^ ((r >> 1) & 3)) << 4) + (l8 & 1) * 8) = w;
      if (p.qdbg != nullptr && owns_new)
        *(uint2*)(p.qdbg + (((i64)b * kL + tok) * kHq + hh2 * 8 + (r & 7)) * 64 + l8 * 8) = w;
    }
  }
  if (owns_new && tid < 128) {  // new keys/values: 128 items (hh2, j, l8), 4 whole warps
    const int hh2 = tid >> 6, j = (tid >> 3) & 7, l8 = tid & 7;
    const u16* base = p.qkv + ((i64)b * kL + j) * kQkvStride;
    uint4 kraw[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) kraw[c] = *(const uint4*)(base + (kHq + hh2) * 64 + c * 8);
    const uint4 vraw = *(const uint4*)(base + (kHq + kHkv + hh2) * 64 + l8 * 8);
    const i64 row = p.loc[(i64)b * kL + j];
    const float rstd = qk_rstd(kraw, p.qtree, p.eps);
    const uint2 nk =
        qk_chunk8<kSliding>(*(const uint4*)(base + (kHq + hh2) * 64 + l8 * 8), rstd, cs + (j * 32 + l8 * 4) * 2);
    const uint2 nv = make_uint2(pack4_e4m3(bf16_to_f32(vraw.x & 0xffff), bf16_to_f32(vraw.x >> 16),
                                           bf16_to_f32(vraw.y & 0xffff), bf16_to_f32(vraw.y >> 16)),
                                pack4_e4m3(bf16_to_f32(vraw.z & 0xffff), bf16_to_f32(vraw.z >> 16),
                                           bf16_to_f32(vraw.w & 0xffff), bf16_to_f32(vraw.w >> 16)));
    *(uint2*)(newkv + (hh2 * 8 + j) * 128 + l8 * 8) = nk;
    *(uint2*)(newkv + (hh2 * 8 + j) * 128 + 64 + l8 * 8) = nv;
    if (row != 0) {  // slot 0 is the reserved padding slot: store_cache skips it
      *(uint2*)(p.kc + row * kRowBytes + hh2 * 64 + l8 * 8) = nk;
      *(uint2*)(p.vc + row * kRowBytes + hh2 * 64 + l8 * 8) = nv;
    }
  }
  fence_proxy_async();  // Qs (and later the new rows) -> async proxy
  csync();

  // ---- V^T of this head for ring slot `slot` -> buffer vb2. Warp mt takes keys 16 mt .. 16 mt + 15; keys go to the
  // P-register order (k = 4q + 2h + b for key = 8h + 2q + b within a 16-key block), rows d and d + 1 of a dim pair
  // swapped for vw >= 4 (bank spread); stmatrix stores 8 rows x 16 keys. The lane constants: (byte selectors,
  // ldmatrix offset, stmatrix offset).
  const int vw = lane >> 2;
  const int vkey = 16 * mt + 8 * ((lane >> 3) & 1) + (lane & 7);
  const int stj = lane & 7, stm = lane >> 3;
  const uint4 lconst = make_uint4(
      (vw >= 4) ? 0x7531u : 0x6420u, (vw >= 4) ? 0x6420u : 0x7531u,
      (u32)(vkey * 128 + (((4 * hh + (lane >> 4)) ^ (lane & 7)) << 4)),
      (u32)(1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((mt ^ (stj & 3)) << 4)));
  u32 lv0 = 0;
  uint4 lreg = make_uint4(0, 0, 0, 0);
  if constexpr (C::kLaneTable) {
    lv0 = unif(smem_u32(smem + kOffLv));
    sts128(lv0 + (u32)tid * 16u, lconst);
  } else {
    lreg = make_uint4(opq(lconst.x), opq(lconst.y), opq(lconst.z), opq(lconst.w));
  }
  const u32 vsrc0 = unif(tiles + 8192u), vtb0 = unif(vt0 + (u32)hh * kVtHead);
  auto build_vt = [&](int slot, int vb2) {
    const u32 vsrc = vsrc0 + ((u32)slot << 14), vtb = vtb0 + (u32)vb2 * kVtBytes;
    uint4 lc = lreg;
    if constexpr (C::kLaneTable) {
      u32 tidv;
      asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidv));
      lc = lds128(lv0 + tidv * 16u);
    }
    u32 r0, r1, r2, r3;
    ldsm_x4_trans(vsrc + lc.z, r0, r1, r2, r3);
    stsm_x4(vtb + lc.w, prmt2(r0, r1, lc.x), prmt2(r0, r1, lc.y), prmt2(r2, r3, lc.x), prmt2(r2, r3, lc.y));
    ldsm_x4_trans(vsrc + (lc.z ^ 32u), r0, r1, r2, r3);
    stsm_x4(vtb + lc.w + 2048, prmt2(r0, r1, lc.x), prmt2(r0, r1, lc.y), prmt2(r2, r3, lc.x), prmt2(r2, r3, lc.y));
  };

  // ---- per-warp state: rows mt * 16 + g (token tok0) and + 8 (token tok1) of head hh
  const int tok0 = 2 * mt, tok1 = 2 * mt + 1;
  const int lo0 = kSliding ? max(seq + tok0 - p.window + 1, 0) : 0;
  const int lo1 = kSliding ? max(seq + tok1 - p.window + 1, 0) : 0;
  const u32 dq_lo = unif((u32)make_desc(smem_u32(Qs) + hh * 4096, 16, 512, 2));  // Q: K-major, 64B swizzle
  const u32 dk_lo = unif((u32)make_desc(tiles + hh * 4096, 16, 512, 2));         // K of ring slot 0
  const u32 dv_lo = unif((u32)make_desc(vt0 + hh * kVtHead, 16, 512, 2));        // V^T buffer 0 of this head
  const u64 dq0 = ((u64)kDescHi << 32) | dq_lo, dq1 = ((u64)kDescHi << 32) | unif(dq_lo + 2u);
  // softmax as FA3 (FP8): p = 2^(S scale_log2 - ms), ms = running max * scale_log2 - 8, the max updated every tile (the
  // key that sets it gets p = 256 exactly); e4m3 (RN) p for the PV, row sums l in fp32 from the unrounded p;
  // accumulators rescaled by 2^((old - new) scale_log2) when the max moves
  const float kl2 = p.scale_log2;
  float m0 = neg_inf(), m1 = neg_inf(), l0 = 0.f, l1 = 0.f;
  float oacc[8][4];
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    oacc[n][0] = 0.f; oacc[n][1] = 0.f; oacc[n][2] = 0.f; oacc[n][3] = 0.f;
  }
  u32 pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};  // P (e4m3), read asynchronously by the PV

  // one tile: S = Q K^T (64 keys), p e4m3, PV. slot: ring slot with K; vbuf: V^T buffer; is_new: the block's own
  // tokens (causal mask against tok0 / tok1); win0: the request's first tile (keys before the window or position 0)
  auto compute_tile = [&](int slot, int vbuf, bool is_new, bool win0) {
    float sacc[2][4][4];
    fence_acc<8>(oacc);
    wg_fence();
    {
      const u32 kl = dk_lo + ((u32)slot << 10);
      wg_qk64(&sacc[0][0][0], dq0, ((u64)kDescHi << 32) | kl, 0);
      wg_qk64(&sacc[0][0][0], dq1, ((u64)kDescHi << 32) | (kl + 2u), 1);
    }
    wg_commit();
    build_vt(slot, vbuf);  // under the QK; PV(X-1) reads the other buffer
    wg_wait0();            // QK(X) and PV(X-1) done
    fence_acc<4>(sacc[0]);
    fence_acc<4>(sacc[1]);
    fence_acc<8>(oacc);
    fence_regs(pa[0]);
    fence_regs(pa[1]);
    mbar_arrive(empty_bar(slot));  // K and V rows consumed
    if (is_new || win0) {          // masks
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float(*sa)[4] = sacc[h];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int k = 8 * nt + 2 * t + e;
            bool ok0, ok1;
            if (is_new) {
              const int kk = 32 * h + k;
              ok0 = kk <= tok0;
              ok1 = kk <= tok1;
            } else {
              const int pos = origin + 32 * h + k;
              ok0 = pos >= lo0;
              ok1 = pos >= lo1;
            }
            sa[nt][e] = ok0 ? sa[nt][e] : neg_inf();
            sa[nt][2 + e] = ok1 ? sa[nt][2 + e] : neg_inf();
          }
        }
      }
    }
    {  // the running max, every tile; every PV has retired, so rescale in place (a balanced tree: it is on the
       // critical path of every tile)
      float r0[8], r1[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float* v = sacc[i >> 2][i & 3];
        r0[i] = fmaxf(v[0], v[1]);
        r1[i] = fmaxf(v[2], v[3]);
      }
#pragma unroll
      for (int w = 4; w >= 1; w >>= 1) {
#pragma unroll
        for (int i = 0; i < w; ++i) {
          r0[i] = fmaxf(r0[i], r0[i + w]);
          r1[i] = fmaxf(r1[i], r1[i + w]);
        }
      }
      float mx0 = fmaxf(r0[0], shfl_xor(r0[0], 1)), mx1 = fmaxf(r1[0], shfl_xor(r1[0], 1));
      mx0 = fmaxf(mx0, shfl_xor(mx0, 2));
      mx1 = fmaxf(mx1, shfl_xor(mx1, 2));
      const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
      if (__any_sync(0xffffffffu, n0 != m0 || n1 != m1)) {
        const float a0 = n0 == m0 ? 1.f : ex2((m0 - n0) * kl2), a1 = n1 == m1 ? 1.f : ex2((m1 - n1) * kl2);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          oacc[n][0] *= a0; oacc[n][1] *= a0; oacc[n][2] *= a1; oacc[n][3] *= a1;
        }
        l0 *= a0;
        l1 *= a1;
      }
      m0 = n0;
      m1 = n1;
    }
    const float ms0 = m0 == neg_inf() ? 0.f : fmaf(m0, kl2, -8.f), ms1 = m1 == neg_inf() ? 0.f : fmaf(m1, kl2, -8.f);
    // p of one half of the keys -> e4m3 into pa[h]; the half's row sums of the unrounded p
    auto exp_half = [&](int h, float& s0, float& s1) {
      float(*sa)[4] = sacc[h];
      u32* ph = pa[h];
      s0 = 0.f;
      s1 = 0.f;
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        const int n0 = 2 * np, n1 = 2 * np + 1;
        const float a0 = ex2(fmaf(sa[n0][0], kl2, -ms0)), a1 = ex2(fmaf(sa[n0][1], kl2, -ms0));
        const float a2 = ex2(fmaf(sa[n0][2], kl2, -ms1)), a3 = ex2(fmaf(sa[n0][3], kl2, -ms1));
        const float b0 = ex2(fmaf(sa[n1][0], kl2, -ms0)), b1 = ex2(fmaf(sa[n1][1], kl2, -ms0));
        const float b2 = ex2(fmaf(sa[n1][2], kl2, -ms1)), b3 = ex2(fmaf(sa[n1][3], kl2, -ms1));
        // keys (8 n0 + 2t, +1, 8 n1 + 2t, +1) of rows g and g + 8: the A-fragment byte order
        ph[2 * np] = pack4_e4m3(a0, a1, b0, b1);
        ph[2 * np + 1] = pack4_e4m3(a2, a3, b2, b3);
        s0 += (a0 + a1) + (b0 + b1);
        s1 += (a2 + a3) + (b2 + b3);
      }
    };
    const u32 vl = dv_lo + ((u32)vbuf * kVtBytes >> 4);
    {  // half 0: nothing of this tile is in flight
      float s0, s1;
      exp_half(0, s0, s1);
      l0 += s0;
      l1 += s1;
      fence_proxy_async();  // V^T writes -> async proxy
      fence_acc<8>(oacc);
      fence_regs(pa[0]);
      wg_fence();
      wg_pv64(&oacc[0][0], pa[0], ((u64)kDescHi << 32) | vl);
      wg_commit();
    }
    {  // half 1, under half 0's PV; that PV has retired before the accumulators may change
      float s0, s1;
      exp_half(1, s0, s1);
      wg_wait0();
      fence_acc<8>(oacc);
      fence_regs(pa[0]);
      fence_regs(pa[1]);
      l0 += s0;
      l1 += s1;
      fence_acc<8>(oacc);
      fence_regs(pa[1]);
      wg_fence();
      wg_pv64(&oacc[0][0], pa[1], ((u64)kDescHi << 32) | (vl + 2u));
      wg_commit();
    }
  };

  // ---- stream; at its end the block's own 8 tokens are one more tile on the request's first split
  int Xc = 0;
  for (;;) {
    const int st = Xc & 1;
    mbar_wait(full_bar(st), (u32)Xc >> 1 & 1u);
    const bool is_new = unif(meta[st]) < 0;
    if (is_new) {
      if (blockIdx.x != 0) break;
      u8* stp = smem + st * kTileBytes;
#pragma unroll
      for (int i = 0; i < 4; ++i) ((uint4*)stp)[tid + 256 * i] = make_uint4(0, 0, 0, 0);
      csync();
      if (tid < 128) {  // rows 0..7 = tokens, K then V of both heads
        const int h2 = tid >> 6, j = (tid >> 3) & 7, l8 = tid & 7;
        const uint2 nk = *(const uint2*)(newkv + (h2 * 8 + j) * 128 + l8 * 8);
        const uint2 nv = *(const uint2*)(newkv + (h2 * 8 + j) * 128 + 64 + l8 * 8);
        *(uint2*)(stp + h2 * 4096 + j * 64 + (((l8 >> 1) ^ ((j >> 1) & 3)) << 4) + (l8 & 1) * 8) = nk;
        *(uint2*)(stp + 8192 + j * 128 + (((h2 * 4 + (l8 >> 1)) ^ j) << 4) + (l8 & 1) * 8) = nv;
      }
      fence_proxy_async();  // the new rows (K via the QK descriptor) -> async proxy
      csync();
    }
    compute_tile(st, Xc & 1, is_new, sq == 0 && Xc == 0);
    ++Xc;
    if (is_new) break;
  }
  wg_wait0();  // the last PV
  fence_acc<8>(oacc);
  fence_regs(pa[0]);
  fence_regs(pa[1]);

  // ---- add-merge into this request's copy (sq % ncc) at the fixed reference 2^0: the partial carries 2^-ms, so it
  // is scaled by 2^ms. With QK-norm |S scale_log2| stays below ~72, far inside the fp32 range. Lane pairs (t, t ^ 1)
  // swap halves so each lane holds 4 consecutive dims: v4 reductions, 8 whole lines per instruction
  if (unif(Xc) > 0 || blockIdx.x == 0) {
    l0 += shfl_xor(l0, 1);
    l0 += shfl_xor(l0, 2);
    l1 += shfl_xor(l1, 1);
    l1 += shfl_xor(l1, 2);
    const float fac0 = m0 == neg_inf() ? 0.f : ex2(fmaf(m0, kl2, -8.f));
    const float fac1 = m1 == neg_inf() ? 0.f : ex2(fmaf(m1, kl2, -8.f));
    u32 tidr;  // row hh * 64 + mt * 16 + g, from a fresh thread index (kept across the stream, hh spills at 104 regs)
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidr));
    const int row0 = (int)((tidr >> 7) * 64u + ((tidr >> 5) & 3u) * 16u + ((tidr & 31u) >> 2));
    float* abase = p.acc + ((i64)b * p.ncc + (sq & (p.ncc - 1))) * kCopyFloats;
    const bool odd = t & 1;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const float f = r ? fac1 : fac0;
      float* acc = abase + (row0 + 8 * r) * 64;
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        const float a0 = oacc[nt][2 * r] * f, a1 = oacc[nt][2 * r + 1] * f;
        const float b0 = oacc[nt + 1][2 * r] * f, b1 = oacc[nt + 1][2 * r + 1] * f;
        const float r0 = __shfl_xor_sync(0xffffffffu, odd ? a0 : b0, 1), r1 = __shfl_xor_sync(0xffffffffu, odd ? a1 : b1, 1);
        red_add4(acc + 8 * (nt + (odd ? 1 : 0)) + 4 * (t >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0,
                 odd ? b1 : r1);
      }
    }
    if (t == 0) red_add(abase + kRows * 64 + row0, l0 * fac0);
    if (t == 1) red_add(abase + kRows * 64 + row0 + 8, l1 * fac1);
  }
  csync();
  if (tid == 0) {  // grid barrier (every CTA is resident: cooperative launch)
    cp_wait_all();
    // grid-wide parity counters: no departure atomic (the epoch moves only after every CTA has arrived)
    const int epoch = (int)lds32(smem_u32(meta + 12));
    int* cnt = p.cnt1 + (epoch & 1);
    const int old = atom_add_acqrel(cnt, 1), G = gridDim.x * gridDim.z;
    if (old == G - 1) {
      p.cnt1[(epoch + 1) & 1] = 0;
      p.cnt2[0] = epoch + 1;
    } else {
      int spins = 0;
      while (ld_acquire(cnt) < G && ++spins < (1 << 22)) __nanosleep(kPollNs);
    }
  }
  csync();
  // merge copies per request: a run-time count, one finalize each (as template parameters they move full layers about
  // 1% one way and sliding layers about 1% the other)
  switch (p.ncc) {
    case 8: finalize<8>(p, smem, s, tid, lane); break;
    case 4: finalize<4>(p, smem, s, tid, lane); break;
    case 2: finalize<2>(p, smem, s, tid, lane); break;
    default: finalize<1>(p, smem, s, tid, lane); break;
  }
}

}  // namespace muse_spark_verify

// Host entry. kSliding: a sliding-window layer (RoPE, window), else a full-attention layer (no RoPE). The plan (splits
// per request, merge copies, finalize items per CTA, the Triton q/k-norm tree, the norm-gate vector width) comes from
// Python; it depends on the batch size and the SM count only.
template <bool kSliding>
void muse_spark_verify_attention(
    tvm::ffi::TensorView qkv,                                // [T, 2304] bf16: q | k | v | gate, T = 8 B
    tvm::ffi::Optional<tvm::ffi::TensorView> positions,      // sliding: [>= T] int64 RoPE positions
    tvm::ffi::TensorView k_cache,                            // [slots, 2, 64] fp8 e4m3 (or uint8), rows of 128 B
    tvm::ffi::TensorView v_cache,                            // [slots, 2, 64]
    tvm::ffi::TensorView page_table,                         // [B, W] int32, row stride >= W
    tvm::ffi::TensorView cache_seqlens,                      // [B] int32: cached tokens + 8
    tvm::ffi::TensorView write_loc,                          // [>= T] int64 cache rows of the block's tokens
    tvm::ffi::Optional<tvm::ffi::TensorView> cos_sin_cache,  // sliding: [max_pos, 64] fp32, cos | sin
    tvm::ffi::TensorView out,                                // [T, 1024] bf16
    tvm::ffi::TensorView acc,                                // workspace: [32 * 128 * 65] fp32, zero
    tvm::ffi::TensorView counters,                           // workspace: [4] int32, zero
    tvm::ffi::Optional<tvm::ffi::TensorView> q_fp8_out,      // optional [T, 16, 64] e4m3 (or uint8): q bytes
    tvm::ffi::Optional<tvm::ffi::TensorView> attn_out,       // optional [T, 1024] bf16: a, before the norm-gate
    int64_t splits,
    int64_t ncc,
    int64_t ipc,
    int64_t qk_tree,
    int64_t gate_vec,
    int64_t window,
    double softmax_scale,
    double eps) {
  using namespace host;
  namespace va = muse_spark_verify;
  using C = va::Cfg<kSliding>;

  SymbolicSize T{"num_tokens"}, B{"batch"}, S{"num_slots"}, W{"table_width"}, TS{"table_stride"};
  SymbolicSize NL{"num_write_locs"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({T, va::kQkvStride}).with_dtype<bf16_t>().with_device(device_).verify(qkv);
  TensorMatcher({S, va::kHkv, va::kHeadDim})
      .with_strides({va::kRowBytes, va::kHeadDim, 1})
      .with_dtype<fp8_e4m3_t, uint8_t>()
      .with_device(device_)
      .verify(k_cache)
      .verify(v_cache);
  TensorMatcher({B, W}).with_strides({TS, 1}).with_dtype<int32_t>().with_device(device_).verify(page_table);
  TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(cache_seqlens);
  TensorMatcher({NL}).with_dtype<int64_t>().with_device(device_).verify(write_loc);
  TensorMatcher({T, va::kHq * va::kHeadDim}).with_dtype<bf16_t>().with_device(device_).verify(out);
  TensorMatcher({va::kMaxCopies * va::kCopyFloats}).with_dtype<fp32_t>().with_device(device_).verify(acc);
  TensorMatcher({4}).with_dtype<int32_t>().with_device(device_).verify(counters);
  const int64_t tokens = T.unwrap(), batch = B.unwrap();
  RuntimeCheck(batch >= 1 && tokens == va::kL * batch, "muse_spark_verify_attention: T must be 8 x batch, got ", tokens);
  RuntimeCheck(NL.unwrap() >= tokens, "muse_spark_verify_attention: fewer write locations than tokens");
  RuntimeCheck(ncc == 1 || ncc == 2 || ncc == 4 || ncc == 8, "muse_spark_verify_attention: copies must be 1, 2, 4 or 8");
  RuntimeCheck(batch * ncc <= va::kMaxCopies, "muse_spark_verify_attention: batch x copies over ", va::kMaxCopies);
  RuntimeCheck(splits >= 1 && ipc >= 8 && ipc % 8 == 0 && splits * batch * ipc >= batch * va::kRows * 8,
               "muse_spark_verify_attention: bad plan");
  RuntimeCheck((qk_tree == 0 || qk_tree == 1) && (gate_vec == 4 || gate_vec == 8), "muse_spark_verify_attention: bad plan");
  RuntimeCheck(TS.unwrap() <= INT32_MAX, "muse_spark_verify_attention: page-table stride over int32");

  const void* pos_ptr = nullptr;
  const void* cs_ptr = nullptr;
  RuntimeCheck(positions.has_value() == kSliding && cos_sin_cache.has_value() == kSliding,
               "muse_spark_verify_attention: positions and cos_sin_cache go with sliding layers only");
  if constexpr (kSliding) {
    SymbolicSize NP{"num_positions"}, P{"max_positions"};
    TensorMatcher({NP}).with_dtype<int64_t>().with_device(device_).verify(positions.value());
    TensorMatcher({P, va::kHeadDim}).with_dtype<fp32_t>().with_device(device_).verify(cos_sin_cache.value());
    RuntimeCheck(NP.unwrap() >= tokens, "muse_spark_verify_attention: fewer positions than tokens");
    RuntimeCheck(window > 0, "muse_spark_verify_attention: a sliding layer needs its window");
    pos_ptr = positions.value().data_ptr();
    cs_ptr = cos_sin_cache.value().data_ptr();
  }
  void* qdbg = nullptr;
  void* adbg = nullptr;
  if (q_fp8_out.has_value()) {
    TensorMatcher({T, va::kHq, va::kHeadDim}).with_dtype<fp8_e4m3_t, uint8_t>().with_device(device_).verify(q_fp8_out.value());
    qdbg = q_fp8_out.value().data_ptr();
  }
  if (attn_out.has_value()) {
    TensorMatcher({T, va::kHq * va::kHeadDim}).with_dtype<bf16_t>().with_device(device_).verify(attn_out.value());
    adbg = attn_out.value().data_ptr();
  }
  const DLDevice device = device_.unwrap();
  int32_t* cnt = static_cast<int32_t*>(counters.data_ptr());
  const va::Params params{
      .qkv = static_cast<const va::u16*>(qkv.data_ptr()),
      .pos = static_cast<const va::i64*>(pos_ptr),
      .loc = static_cast<const va::i64*>(write_loc.data_ptr()),
      .cseq = static_cast<const int*>(cache_seqlens.data_ptr()),
      .table = static_cast<const int*>(page_table.data_ptr()),
      .kc = static_cast<va::u8*>(k_cache.data_ptr()),
      .vc = static_cast<va::u8*>(v_cache.data_ptr()),
      .cos_sin = static_cast<const float*>(cs_ptr),
      .out = static_cast<va::u16*>(out.data_ptr()),
      .cnt1 = cnt,
      .cnt2 = cnt + 2,
      .acc = static_cast<float*>(acc.data_ptr()),
      .qdbg = static_cast<va::u8*>(qdbg),
      .adbg = static_cast<va::u16*>(adbg),
      .B = static_cast<int>(batch),
      .ncc = static_cast<int>(ncc),
      .ipc = static_cast<int>(ipc),
      .tstride = static_cast<int>(TS.unwrap()),
      .window = static_cast<int>(window),
      .qtree = static_cast<int>(qk_tree),
      .ngv = static_cast<int>(gate_vec),
      .scale_log2 = static_cast<float>(softmax_scale * 1.4426950408889634),
      .eps = static_cast<float>(eps),
  };

  auto kernel = va::verify_attention_kernel<kSliding>;
  uint64_t& attr_devices = va::g_smem_attr_devices[kSliding ? 1 : 0];
  RuntimeCheck(device.device_id >= 0 && device.device_id < 64, "muse_spark_verify_attention: device id over 63");
  if (!(attr_devices >> device.device_id & 1)) {
    RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, C::kSmem));
    attr_devices |= 1ull << device.device_id;
  }
  // Launched cooperatively: the grid barrier needs every CTA resident (and a CTA that cannot be made resident makes
  // the launch fail instead of stalling behind other streams' work).
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(static_cast<unsigned>(splits), 1, static_cast<unsigned>(batch));
  config.blockDim = dim3(384);
  config.dynamicSmemBytes = C::kSmem;
  config.stream = LaunchKernel::resolve_device(device);
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeCooperative;
  attrs[0].val.cooperative = 1;
  config.attrs = attrs;
  config.numAttrs = 1;
  RuntimeDeviceCheck(cudaLaunchKernelEx(&config, kernel, params));
}

}  // namespace sglang
