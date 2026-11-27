#pragma once

// Speculative-verify attention over a page-size-1 FP8 E4M3 KV cache (sm_90a): a CTA owns (KV split, request,
// KV-head pair), one warpgroup a head; row r of a head's 64 is token r / 8, head r % 8. FP8 wgmma, FP32 softmax and
// accumulators, P rounded to E4M3 as FA3's FP8 path does; splits write FP32 partials for a PDL combine.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <climits>
#include <cstdint>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include "hopper_fp8_attention.cuh"

namespace sglang {

namespace device::fp8_verify_attention {

using namespace device::hopper_fp8_attention;

constexpr int kHeadDim = 64;
constexpr int kQueryLen = 8;                      // draft tokens verified per request
constexpr int kGroup = 8;                         // query heads per KV head
constexpr int kRows = kQueryLen * kGroup;         // query rows per KV head: one wgmma M tile
constexpr int kTileTokens = 64;                   // keys per tile
constexpr int kRowBytes = 2 * kHeadDim;           // one token of a KV-head pair, E4M3
constexpr int kTileBytes = kTileTokens * kRowBytes;
constexpr int kStages = 4;                        // cp.async ring depth
constexpr int kStageBytes = 2 * kTileBytes;       // K tile, then V tile
constexpr int kVtStepBytes = kHeadDim * 32;       // V^T of one head and one 32-token k-step
constexpr int kVtBufBytes = 2 * 2 * kVtStepBytes; // two heads x two k-steps
constexpr int kVtOffset = kStages * kStageBytes;
constexpr int kQOffset = kVtOffset + 2 * kVtBufBytes;  // two V^T buffers, by tile parity
constexpr int kSmemAlign = 1024;                  // 128 B-swizzled wgmma operands need 1024 B alignment
constexpr int kSmemBytes = kQOffset + 2 * kRows * kHeadDim + kSmemAlign;
constexpr int kThreads = 256;                     // two warpgroups
constexpr int kRowsPerThread = kTileTokens * (kRowBytes / 16) / kThreads;
// P is 2^kPOffset * exp2(s - max) before E4M3 rounding, keeping small probabilities normal; the sums carry it too.
constexpr float kPOffset = 8.f;
constexpr int kCombineThreads = 256;              // 16 groups of 16 lanes, 4 dims a lane

static_assert(kRowsPerThread * kThreads == kTileTokens * (kRowBytes / 16));
static_assert(kSmemBytes <= 113 * 1024, "two CTAs must fit on an SM");

struct VerifyParams {
  const bf16_t* q;           // [num_requests * kQueryLen, num_q_heads, kHeadDim]
  const uint8_t* k_cache;    // [slots, num_kv_heads, kHeadDim] E4M3
  const uint8_t* v_cache;
  const int32_t* page_table; // [num_requests, page_table_stride]: the slot of each position
  const int32_t* seq_lens;   // [num_requests]: keys per request, the draft tokens included
  float* part_o;             // [num_requests, num_splits, kQueryLen, num_q_heads, kHeadDim]
  float2* part_ml;           // [num_requests, num_splits, kQueryLen, num_q_heads]: running max (log2), sum
  bf16_t* out;               // [num_requests * kQueryLen, num_q_heads, kHeadDim]
  int64_t q_stride;          // elements between two query tokens
  int64_t kv_stride;         // bytes between two cache slots
  int64_t page_table_stride;
  int32_t num_q_heads;
  int32_t window_left;       // keys a query sees before its own position; -1: unbounded
  float scale_log2;          // softmax scale * log2(e)
  // page_table and seq_lens predate the previous kernel, which writes only the draft block's cache rows.
  bool early_gather;
};

struct CombineParams {
  const float* part_o;
  const float2* part_ml;
  bf16_t* out;
  int32_t num_rows;     // num_requests * kQueryLen * num_q_heads
  int32_t num_q_heads;
  int32_t num_splits;
  int32_t groups;       // lane groups per row (a power of two <= 16); 16 / groups rows per CTA
};

SGL_DEVICE void cp_async16(void* smem, const void* gmem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(gmem));
}
SGL_DEVICE void cp_commit() {
  asm volatile("cp.async.commit_group;");
}
template <int N>
SGL_DEVICE void cp_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

SGL_DEVICE uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}

SGL_DEVICE void ldsm_x4_trans(const void* smem, uint32_t (&r)[4]) {
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}

SGL_DEVICE void stsm_x4(void* smem, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(a),
               "r"(r0), "r"(r1), "r"(r2), "r"(r3)
               : "memory");
}

/// Byte offset of 16 B chunk `chunk` of tile row `row`: the canonical 128 B swizzle.
SGL_DEVICE int tile_offset(int row, int chunk) {
  return row * kRowBytes + ((chunk ^ (row & 7)) << 4);
}

SGL_DEVICE void fence_proxy_async() {
#if SGL_FP8_ATTENTION_SM90
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
}

/// wgmma shared-memory descriptor; layout 1 is the 128 B swizzle.
SGL_DEVICE uint64_t smem_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo, uint32_t layout) {
  return static_cast<uint64_t>((saddr >> 4) & 0x3fff) | (static_cast<uint64_t>((lbo >> 4) & 0x3fff) << 16) |
         (static_cast<uint64_t>((sbo >> 4) & 0x3fff) << 32) | (static_cast<uint64_t>(layout) << 62);
}

/// d (64 x 64 FP32) = (accumulate ? d : 0) + A (descriptor, E4M3) x B (descriptor, E4M3).
SGL_DEVICE void wgmma_ss(float (&d)[32], uint64_t a, uint64_t b, int accumulate) {
#if SGL_FP8_ATTENTION_SM90
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "%32, %33, p, 1, 1;\n}"
      : SGL_FP8_ATTENTION_ACC32(d, 0)
      : "l"(a), "l"(b), "r"(accumulate));
#endif
}

/// d (64 x 64 FP32) += A (registers, E4M3) x B (descriptor, E4M3).
SGL_DEVICE void wgmma_rs(float (&d)[32], const uint32_t (&a)[4], uint64_t b) {
#if SGL_FP8_ATTENTION_SM90
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, %36, 1, 1, 1;\n"
      : SGL_FP8_ATTENTION_ACC32(d, 0)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
#endif
}

SGL_DEVICE float bf16_lo(uint32_t w) {
  return __uint_as_float(w << 16);
}
SGL_DEVICE float bf16_hi(uint32_t w) {
  return __uint_as_float(w & 0xffff0000u);
}

__global__ void __launch_bounds__(kThreads, 2) verify_attention_kernel(const VerifyParams p) {
  extern __shared__ uint8_t smem_raw[];
  uint8_t* sm =
      smem_raw +
      ((kSmemAlign - (static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)) & (kSmemAlign - 1))) &
       (kSmemAlign - 1));
  uint8_t* vt = sm + kVtOffset;
  uint8_t* q_s = sm + kQOffset;

  // The warp index through a shuffle is provably warp-uniform, so the descriptors live in uniform registers.
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, c = lane & 3;
  const int head = warp >> 2;  // the KV head of the pair this warpgroup serves
  const int mt = warp & 3;     // rows 16 mt + g and 16 mt + g + 8: query tokens 2 mt and 2 mt + 1
  const int split = blockIdx.x, b = blockIdx.y, pair = blockIdx.z;
  const int num_splits = gridDim.x;
  const int hq = p.num_q_heads;
  PDLTriggerSecondary<true>();
  if (!p.early_gather) PDLWaitPrimary<true>();

  // Keys [lo, hi) are what some query row of the block may see; this split takes [c_lo, c_hi).
  const int hi = p.seq_lens[b];
  const int lo = p.window_left >= 0 ? max(0, hi - kQueryLen - p.window_left) : 0;
  const int span = max(hi - lo, 0);
  const int chunk = ((span + num_splits - 1) / num_splits + kTileTokens - 1) / kTileTokens * kTileTokens;
  const int c_lo = lo + split * chunk;
  const int c_hi = min(hi, c_lo + chunk);
  const int num_tiles = c_lo < c_hi ? (c_hi - c_lo + kTileTokens - 1) / kTileTokens : 0;
  // A split of keys before the draft block issues its first gathers ahead of the PDL wait.
  const bool gather_early = p.early_gather && num_tiles > 0 && c_hi <= hi - kQueryLen;
  if (p.early_gather && !gather_early) PDLWaitPrimary<true>();

  const int q_head = (pair * 2 + head) * kGroup + g;
  auto part_index = [&](int j) {
    return ((static_cast<int64_t>(b) * num_splits + split) * kQueryLen + j) * hq + q_head;
  };

  if (num_tiles == 0) {  // nothing to attend to: max -inf, sum 0, O 0 (or a zero output)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int j = 2 * mt + h;
      if (num_splits == 1) {
        uint2* dst = reinterpret_cast<uint2*>(p.out + ((static_cast<int64_t>(b) * kQueryLen + j) * hq + q_head) *
                                                          kHeadDim + 4 * c);
#pragma unroll
        for (int q = 0; q < 4; ++q) dst[4 * q] = make_uint2(0, 0);
      } else {
        const int64_t pi = part_index(j);
        if (c == 0) p.part_ml[pi] = make_float2(-INFINITY, 0.f);
        float4* dst = reinterpret_cast<float4*>(p.part_o + pi * kHeadDim + 4 * c);
#pragma unroll
        for (int q = 0; q < 4; ++q) dst[4 * q] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    return;
  }

  // ---- gathers: this thread copies 16 B chunk `ch` of tile rows rbase + 32 i, for K and for V
  const int ch = tid & 7, rbase = tid >> 3;
  const int32_t* pt = p.page_table + static_cast<int64_t>(b) * p.page_table_stride;
  const uint8_t* kc = p.k_cache + pair * kRowBytes + ch * 16;
  const uint8_t* vc = p.v_cache + pair * kRowBytes + ch * 16;
  int soff[kRowsPerThread];
#pragma unroll
  for (int i = 0; i < kRowsPerThread; ++i) soff[i] = tile_offset(rbase + 32 * i, ch);
  auto load_slots = [&](int t, int (&slot)[kRowsPerThread]) {
#pragma unroll
    for (int i = 0; i < kRowsPerThread; ++i) {
      const int pos = c_lo + t * kTileTokens + rbase + 32 * i;
      slot[i] = t < num_tiles && pos < c_hi ? __ldg(pt + pos) : -1;
    }
  };
  auto issue = [&](int t, const int (&slot)[kRowsPerThread]) {
    if (t >= num_tiles) return;
    uint8_t* kst = sm + (t % kStages) * kStageBytes;
    uint8_t* vst = kst + kTileBytes;
#pragma unroll
    for (int i = 0; i < kRowsPerThread; ++i) {
      if (slot[i] >= 0) {
        cp_async16(kst + soff[i], kc + slot[i] * p.kv_stride);
        cp_async16(vst + soff[i], vc + slot[i] * p.kv_stride);
      } else {  // past the split's end: zeros, so the masked P (0) never meets a NaN pattern in V
        *reinterpret_cast<uint4*>(kst + soff[i]) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(vst + soff[i]) = make_uint4(0, 0, 0, 0);
      }
    }
  };

  // Slots and gathers of the first tiles; slots of the next two are kept in registers.
  int slot_a[kRowsPerThread], slot_b[kRowsPerThread];
  {
    int slot0[kStages - 1][kRowsPerThread];
#pragma unroll
    for (int t = 0; t < kStages - 1; ++t) load_slots(t, slot0[t]);
    load_slots(kStages - 1, slot_a);
    load_slots(kStages, slot_b);
#pragma unroll
    for (int t = 0; t < kStages - 1; ++t) {
      issue(t, slot0[t]);
      cp_commit();
    }
  }
  if (gather_early) PDLWaitPrimary<true>();

  // ---- queries to E4M3 (as FlashAttention-3's FP8 path rounds them), in the canonical K-major layout without
  // swizzle: 8-row x 16 B core matrices, 128 B apart along K and 512 B apart along M.
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int u = tid + k * kThreads;  // unit: a quarter row (16 dims) of one of the 128 rows
    const int row = u >> 2, qq = u & 3;
    const int hd = row >> 6, r = row & (kRows - 1), j = r >> 3;
    const int qh = (pair * 2 + hd) * kGroup + (r & 7);
    const uint4* src = reinterpret_cast<const uint4*>(
        p.q + (static_cast<int64_t>(b) * kQueryLen + j) * p.q_stride + qh * kHeadDim + qq * 16);
    const uint4 x0 = __ldg(src), x1 = __ldg(src + 1);
    uint4 w;
    w.x = e4m3x4(bf16_lo(x0.x), bf16_hi(x0.x), bf16_lo(x0.y), bf16_hi(x0.y));
    w.y = e4m3x4(bf16_lo(x0.z), bf16_hi(x0.z), bf16_lo(x0.w), bf16_hi(x0.w));
    w.z = e4m3x4(bf16_lo(x1.x), bf16_hi(x1.x), bf16_lo(x1.y), bf16_hi(x1.y));
    w.w = e4m3x4(bf16_lo(x1.z), bf16_hi(x1.z), bf16_lo(x1.w), bf16_hi(x1.w));
    *reinterpret_cast<uint4*>(q_s + hd * kRows * kHeadDim + (r >> 3) * 512 + (r & 7) * 16 + qq * 128) = w;
  }

  // ---- main loop. Warpgroup `head`: S (64 x 64 keys) = Q K^T (this head's 64 B of each swizzled row); O (64 x 64)
  // += P (registers, E4M3) V, V transposed per tile to K-major. Accumulator element 4 i + e: row g (e < 2) or g + 8,
  // column 8 i + 2 c + (e & 1).
  const uint32_t qbase = static_cast<uint32_t>(__cvta_generic_to_shared(q_s + head * kRows * kHeadDim));
  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
  const uint32_t vtbase = static_cast<uint32_t>(__cvta_generic_to_shared(vt));
  // V^T: warp mt transposes keys 16 mt .. 16 mt + 15 of its head (ldmatrix.trans + prmt + stmatrix). Row n' = 8 m + g'
  // holds dim 16 (m / 2) + 2 g' + (m & 1); virtual key 4 c + e of a 16-key half is key {2c, 2c + 1, 2c + 8, 2c + 9}[e],
  // the P fragments' order.
  const int lrow = lane & 7, lmat = lane >> 3;
  const uint64_t qd0 = smem_desc(qbase, 128, 512, 0), qd1 = smem_desc(qbase + 256, 128, 512, 0);
  const uint64_t kd = smem_desc(sbase + 64 * head, 16, 1024, 1);
  const uint64_t vd0 = smem_desc(vtbase + (head * 2 + 0) * kVtStepBytes, 128, 256, 0);
  const uint64_t vd1 = smem_desc(vtbase + (head * 2 + 1) * kVtStepBytes, 128, 256, 0);
  int lds_off[2];
#pragma unroll
  for (int cbp = 0; cbp < 2; ++cbp)
    lds_off[cbp] = kTileBytes + tile_offset(16 * mt + 8 * (lmat & 1) + lrow, head * 4 + 2 * cbp + (lmat >> 1));
  uint8_t* const vt_dst = vt + (head * 2 + (mt >> 1)) * kVtStepBytes + (mt & 1) * 128 + lrow * 16 + lmat * 256;

  const float sl2 = p.scale_log2;
  const bool windowed = p.window_left >= 0;
  float row_max[2] = {-INFINITY, -INFINITY}, row_sum[2] = {0.f, 0.f}, acc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) acc[i] = 0.f;

  if (num_tiles <= 0) __builtin_unreachable();  // a stated trip count keeps ptxas from serializing the wgmma
  for (int t = 0; t < num_tiles; ++t) {
    cp_wait<kStages - 2>();
    fence_proxy_async();  // cp.async and zero-fill writes -> visible to the wgmma (async) proxy
    __syncthreads();
    issue(t + kStages - 1, slot_a);
    cp_commit();
#pragma unroll
    for (int i = 0; i < kRowsPerThread; ++i) slot_a[i] = slot_b[i];
    load_slots(t + kStages + 1, slot_b);
    const int stage = t % kStages, vbuf = t & 1;
    const uint8_t* st = sm + stage * kStageBytes;
    const int tile_lo = c_lo + t * kTileTokens;

    float s[32];
    wgmma_fence();
    {
      const uint64_t kb = kd + static_cast<uint64_t>(stage * (kStageBytes >> 4));
      wgmma_ss(s, qd0, kb, 0);
      wgmma_ss(s, qd1, kb + 2, 1);  // + 32 B: dims 32 .. 63
    }
    wgmma_commit();
#pragma unroll
    for (int cbp = 0; cbp < 2; ++cbp) {  // V^T of this tile while the QK product runs
      uint32_t r[4];
      ldsm_x4_trans(st + lds_off[cbp], r);
      stsm_x4(vt_dst + vbuf * kVtBufBytes + cbp * 1024, prmt(r[0], r[1], 0x6420), prmt(r[0], r[1], 0x7531),
              prmt(r[2], r[3], 0x6420), prmt(r[2], r[3], 0x7531));
    }
    fence_proxy_async();
    if (head == 0) {
      asm volatile("bar.sync 1, 128;" ::: "memory");
    } else {
      asm volatile("bar.sync 2, 128;" ::: "memory");
    }
    wgmma_wait<0>();  // QK(t), and PV(t - 1)
    reg_fence(s);
    reg_fence(acc);

    // Masks: past the split's end, causal inside the draft block, the window's start.
    const bool need_mask =
        tile_lo + kTileTokens > min(c_hi, hi - kQueryLen + 1) || (windowed && tile_lo < hi - 1 - p.window_left);
    if (need_mask) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int last = hi - kQueryLen + 2 * mt + h;  // the last key query token 2 mt + h sees
        const int first = windowed ? last - p.window_left : INT_MIN;
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int pos = tile_lo + 8 * i + 2 * c + e;
            if (pos >= c_hi || pos > last || pos < first) s[4 * i + 2 * h + e] = -INFINITY;
          }
      }
    }
    // Online softmax in log2 units, FP32 row sums of the unrounded P (as FlashAttention-3 keeps them).
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float m8[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) m8[i] = fmaxf(s[4 * i + 2 * h], s[4 * i + 2 * h + 1]);
#pragma unroll
      for (int w = 4; w >= 1; w >>= 1)
#pragma unroll
        for (int i = 0; i < w; ++i) m8[i] = fmaxf(m8[i], m8[i + w]);
      float mx = m8[0];
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float m_new = fmaxf(row_max[h], mx * sl2);
      const float base = m_new == -INFINITY ? 0.f : m_new;
      const float alpha = ex2(row_max[h] - base);
      const float pbase = base - kPOffset;
      row_max[h] = m_new;
      float sum = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float pv = ex2(fmaf(s[4 * i + 2 * h + e], sl2, -pbase));
          s[4 * i + 2 * h + e] = pv;
          sum += pv;
        }
      row_sum[h] = row_sum[h] * alpha + sum;
      if (__any_sync(0xffffffffu, alpha != 1.f)) {  // the max moved for some row of this warp
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[4 * i + 2 * h] *= alpha;
          acc[4 * i + 2 * h + 1] *= alpha;
        }
      }
    }
    // P A-fragments of the two 32-key k-steps: virtual key 4 c + e = column block e / 2, column 2 c + e % 2.
    uint32_t pa[2][4];
#pragma unroll
    for (int kq = 0; kq < 2; ++kq) {
      const float* s0 = s + 16 * kq;
      pa[kq][0] = e4m3x4(s0[0], s0[1], s0[4], s0[5]);
      pa[kq][1] = e4m3x4(s0[2], s0[3], s0[6], s0[7]);
      pa[kq][2] = e4m3x4(s0[8], s0[9], s0[12], s0[13]);
      pa[kq][3] = e4m3x4(s0[10], s0[11], s0[14], s0[15]);
    }
    // PV(t), waited at tile t + 1 (after its QK issue and its V^T into the other buffer) or after the loop.
    const uint64_t vbo = static_cast<uint64_t>(vbuf * (kVtBufBytes >> 4));
    reg_fence(acc);
    wgmma_fence();
    wgmma_rs(acc, pa[0], vd0 + vbo);
    wgmma_rs(acc, pa[1], vd1 + vbo);
    wgmma_commit();
    reg_fence(acc);
    reg_fence(pa[0]);
    reg_fence(pa[1]);
  }
  wgmma_wait<0>();
  reg_fence(acc);
  cp_wait<0>();

  // Column 8 i + 2 c + e' of the accumulator is dim 16 (i / 2) + 4 c + 2 e' + (i & 1).
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float l = row_sum[h];
    l += __shfl_xor_sync(0xffffffffu, l, 1);
    l += __shfl_xor_sync(0xffffffffu, l, 2);
    const int j = 2 * mt + h;
    if (num_splits == 1) {
      const float inv = l > 0.f ? 1.f / l : 0.f;
      uint2* dst = reinterpret_cast<uint2*>(p.out + ((static_cast<int64_t>(b) * kQueryLen + j) * hq + q_head) *
                                                        kHeadDim + 4 * c);
#pragma unroll
      for (int q = 0; q < 4; ++q)
        dst[4 * q] = make_uint2(pack_bf16x2(acc[8 * q + 2 * h] * inv, acc[8 * q + 4 + 2 * h] * inv),
                                pack_bf16x2(acc[8 * q + 2 * h + 1] * inv, acc[8 * q + 4 + 2 * h + 1] * inv));
    } else {
      const int64_t pi = part_index(j);
      if (c == 0) p.part_ml[pi] = make_float2(row_max[h], l);
      float4* dst = reinterpret_cast<float4*>(p.part_o + pi * kHeadDim + 4 * c);
#pragma unroll
      for (int q = 0; q < 4; ++q)
        dst[4 * q] =
            make_float4(acc[8 * q + 2 * h], acc[8 * q + 4 + 2 * h], acc[8 * q + 2 * h + 1], acc[8 * q + 4 + 2 * h + 1]);
    }
  }
}

/// Merges each row's split partials: `groups` groups of 16 lanes take every groups-th split (4 dims a lane), then
/// the first group merges the groups, normalizes and stores BF16.
__global__ void __launch_bounds__(kCombineThreads) verify_combine_kernel(const CombineParams p) {
  __shared__ float red[16][2 + kHeadDim];
  const int tid = threadIdx.x, grp = tid >> 4, dp = tid & 15;
  const int groups = p.groups, rows_per_cta = 16 / groups;
  const int row = blockIdx.x * rows_per_cta + grp / groups, sub = grp % groups;
  const bool valid = row < p.num_rows;
  const int ns = p.num_splits, hq = p.num_q_heads;
  // Row (b, j, head): partial s sits at ((b * ns + s) * kQueryLen + j) * hq + head.
  const int b = row / (kQueryLen * hq), jh = row % (kQueryLen * hq);
  const int64_t first = static_cast<int64_t>(b) * ns * kQueryLen * hq + jh;
  const int64_t stride = static_cast<int64_t>(kQueryLen) * hq;
  PDLTriggerSecondary<true>();
  PDLWaitPrimary<true>();

  float m = -INFINITY, l = 0.f, a[4] = {0.f, 0.f, 0.f, 0.f};
  if (valid) {
    for (int s = sub; s < ns; s += groups) m = fmaxf(m, __ldcg(p.part_ml + first + s * stride).x);
    if (m != -INFINITY) {
#pragma unroll 4
      for (int s = sub; s < ns; s += groups) {
        const int64_t pi = first + s * stride;
        const float2 ml = __ldcg(p.part_ml + pi);
        const float4 o = __ldcg(reinterpret_cast<const float4*>(p.part_o + pi * kHeadDim) + dp);
        const float w = ex2(ml.x - m);  // 0 for an empty split, whose O is 0
        a[0] = fmaf(o.x, w, a[0]);
        a[1] = fmaf(o.y, w, a[1]);
        a[2] = fmaf(o.z, w, a[2]);
        a[3] = fmaf(o.w, w, a[3]);
        l = fmaf(ml.y, w, l);
      }
    }
  }
  float* rd = red[grp];
  if (dp == 0) {
    rd[0] = m;
    rd[1] = l;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) rd[2 + 4 * dp + i] = a[i];
  __syncthreads();
  if (!valid || sub != 0) return;
  float mf = -INFINITY;
  for (int q = 0; q < groups; ++q) mf = fmaxf(mf, red[grp + q][0]);
  float lf = 0.f, af[4] = {0.f, 0.f, 0.f, 0.f};
  if (mf != -INFINITY) {
    for (int q = 0; q < groups; ++q) {
      const float w = ex2(red[grp + q][0] - mf);
      lf = fmaf(red[grp + q][1], w, lf);
#pragma unroll
      for (int i = 0; i < 4; ++i) af[i] = fmaf(red[grp + q][2 + 4 * dp + i], w, af[i]);
    }
  }
  const float inv = lf > 0.f ? 1.f / lf : 0.f;
  *reinterpret_cast<uint2*>(p.out + static_cast<int64_t>(row) * kHeadDim + 4 * dp) =
      make_uint2(pack_bf16x2(af[0] * inv, af[1] * inv), pack_bf16x2(af[2] * inv, af[3] * inv));
}

}  // namespace device::fp8_verify_attention

/**
 * \brief Causal attention of `kQueryLen`-token verify blocks over a page-size-1 FP8 E4M3 KV cache (sm_90a): what
 * `flash_attn_with_kvcache` computes with unit descales. Shapes: ops/attention/hopper_fp8_attention.py.
 */
struct HopperFp8VerifyAttention {
  static void
  run(const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView k_cache,
      const tvm::ffi::TensorView v_cache,
      const tvm::ffi::TensorView page_table,
      const tvm::ffi::TensorView seq_lens,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView part_o,
      const tvm::ffi::TensorView part_ml,
      int64_t window_left,
      double softmax_scale,
      int64_t combine_groups,
      bool early_gather) {
    using namespace host;
    using namespace device::fp8_verify_attention;

    auto T_ = SymbolicSize{"num_tokens"};
    auto Hq_ = SymbolicSize{"num_q_heads"};
    auto Hkv_ = SymbolicSize{"num_kv_heads"};
    auto B_ = SymbolicSize{"num_requests"};
    auto S_ = SymbolicSize{"num_splits"};
    auto P_ = SymbolicSize{"page_table_stride"};
    auto Q_ = SymbolicSize{"q_stride"};
    auto C_ = SymbolicSize{"slot_stride"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({T_, Hq_, kHeadDim})
        .with_strides({Q_, kHeadDim, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(q);
    TensorMatcher({-1, Hkv_, kHeadDim})
        .with_strides({C_, kHeadDim, 1})
        .with_dtype<fp8_e4m3_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(k_cache)
        .verify(v_cache);
    TensorMatcher({B_, -1}).with_strides({P_, 1}).with_dtype<int32_t>().with_device(device).verify(page_table);
    TensorMatcher({B_}).with_dtype<int32_t>().with_device(device).verify(seq_lens);
    TensorMatcher({T_, Hq_, kHeadDim}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(out);
    TensorMatcher({B_, S_, kQueryLen, Hq_, kHeadDim})
        .with_dtype<fp32_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(part_o);
    TensorMatcher({B_, S_, kQueryLen, Hq_, 2}).with_dtype<fp32_t>().with_device(device).verify(part_ml);

    const int64_t num_requests = B_.unwrap(), num_splits = S_.unwrap();
    const int64_t num_q_heads = Hq_.unwrap(), num_kv_heads = Hkv_.unwrap();
    CHECK_HOST(T_.unwrap() == num_requests * kQueryLen) << "q must hold " << kQueryLen << " tokens per request";
    CHECK_HOST(num_q_heads == kGroup * num_kv_heads && num_kv_heads % 2 == 0)
        << "needs " << kGroup << " query heads per KV head and an even number of KV heads";
    CHECK_HOST(num_splits >= 1 && num_splits <= 65535 && num_requests <= 65535) << "grid too large";
    CHECK_HOST(combine_groups >= 1 && combine_groups <= 16 && (combine_groups & (combine_groups - 1)) == 0)
        << "combine_groups must be a power of two <= 16";
    CHECK_HOST(C_.unwrap() % 16 == 0) << "cache slots must be 16 B aligned";
    if (num_requests == 0) return;

    const auto params = VerifyParams{
        .q = static_cast<const bf16_t*>(q.data_ptr()),
        .k_cache = static_cast<const uint8_t*>(k_cache.data_ptr()),
        .v_cache = static_cast<const uint8_t*>(v_cache.data_ptr()),
        .page_table = static_cast<const int32_t*>(page_table.data_ptr()),
        .seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr()),
        .part_o = static_cast<float*>(part_o.data_ptr()),
        .part_ml = static_cast<float2*>(part_ml.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .q_stride = Q_.unwrap(),
        .kv_stride = C_.unwrap(),
        .page_table_stride = P_.unwrap(),
        .num_q_heads = static_cast<int32_t>(num_q_heads),
        .window_left = static_cast<int32_t>(window_left < 0 ? -1 : window_left),
        .scale_log2 = static_cast<float>(softmax_scale * 1.4426950408889634),
        .early_gather = early_gather,
    };
    const DLDevice dl_device = device.unwrap();
    CHECK_CUDA(cudaFuncSetAttribute(verify_attention_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
    const dim3 grid(static_cast<uint32_t>(num_splits), static_cast<uint32_t>(num_requests),
                    static_cast<uint32_t>(num_kv_heads / 2));
    LaunchKernel(grid, kThreads, dl_device, kSmemBytes).enable_pdl(true)(verify_attention_kernel, params);
    if (num_splits == 1) return;

    const int64_t rows = num_requests * kQueryLen * num_q_heads;
    const int64_t rows_per_cta = 16 / combine_groups;
    const auto combine = CombineParams{
        .part_o = static_cast<const float*>(part_o.data_ptr()),
        .part_ml = static_cast<const float2*>(part_ml.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .num_rows = static_cast<int32_t>(rows),
        .num_q_heads = static_cast<int32_t>(num_q_heads),
        .num_splits = static_cast<int32_t>(num_splits),
        .groups = static_cast<int32_t>(combine_groups),
    };
    LaunchKernel(static_cast<uint32_t>(div_ceil(rows, rows_per_cta)), kCombineThreads, dl_device)
        .enable_pdl(true)(verify_combine_kernel, combine);
  }
};

}  // namespace sglang
