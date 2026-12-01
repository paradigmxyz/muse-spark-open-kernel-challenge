/**
 * \brief Speculative-verify attention on Hopper: q_len 8 per request, GQA with 8 query heads per KV head,
 *        head_dim 64, FP8 E4M3 queries and paged KV cache, BF16 output.
 *
 * One CTA = one warpgroup = one KV head of one request: its 8 query tokens x 8 query heads are the 64 rows of
 * the wgmma M dimension (row = token * 8 + head), so QK^T and P.V are single m64 wgmmas per 64-key block.
 *
 *  - Sliding-window layers (`sliding_kernel`): one cluster of kSplit CTAs per (request, KV head) splits the
 *    keys before the block; the 8 block keys are attended in the merge. Partials meet through distributed
 *    shared memory, so the whole layer is one launch.
 *  - Full layers (`full_kernel` + `combine_kernel`): the keys of all requests are cut into equal chunks over a
 *    fixed number of split slots (planned on the device from `cache_seqlens`, so it is CUDA-graph safe for any
 *    context length); the two KV heads of a request run as a 2-CTA cluster that issues its page-table gathers
 *    in lockstep, so both 64-byte halves of each 128-byte cache row are fetched together.
 *
 * Numerics follow FlashAttention-3's FP8 forward: FP32 accumulation of QK^T and P.V on the tensor cores,
 * softmax in FP32 with exp2 (ex2.approx) of s * scale - running max, P stored as E4M3 at a 2^8 offset (FA3's
 * Max_offset, so the largest P of a row is exactly 256) with the row sum taken in FP32 from the unrounded P,
 * FP32 split partials and LSE. Rescaling is skipped only when no row of a warp has a new maximum (exact).
 * Every key in the window or context is attended; there are no atomics, so results are deterministic.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <type_traits>

namespace sglang::verify_attention {

constexpr int kQLen = 8;       // query tokens per request
constexpr int kGroup = 8;      // query heads per KV head
constexpr int kHeadDim = 64;
constexpr int kBlockN = 64;    // keys per block
constexpr float kPOffset = 8.f;           // log2 of the P scale (FA3 FP8: Max_offset = 8)

// ------------------------------------------------------------------------------------------------ helpers
SGL_DEVICE uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
SGL_DEVICE void cp_async16(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0));
}
SGL_DEVICE void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
SGL_DEVICE void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
SGL_DEVICE void cluster_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::); }
SGL_DEVICE void cluster_wait() { asm volatile("barrier.cluster.wait.aligned;\n" ::); }
SGL_DEVICE void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
SGL_DEVICE void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
SGL_DEVICE void ldsm_x4_t(uint32_t addr, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
SGL_DEVICE void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1),
               "r"(r2), "r"(r3)
               : "memory");
}
SGL_DEVICE float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
// four floats -> four E4M3 bytes (low to high: a, b, c, d), round to nearest, saturating
SGL_DEVICE uint32_t f32x4_e4m3(float a, float b, float c, float d) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(b), "f"(a));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(d), "f"(c));
  return (static_cast<uint32_t>(hi) << 16) | static_cast<uint32_t>(lo);
}
SGL_DEVICE float2 e4m3x2_f2(uint16_t x) {
  return __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(x), __NV_E4M3)));
}
SGL_DEVICE void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
SGL_DEVICE void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
SGL_DEVICE void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
SGL_DEVICE void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }

#define VA_D32(d)                                                                                                 \
  "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),      \
      "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),       \
      "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),      \
      "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
#define VA_DREGS \
  "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"

// D[64x64] (+)= A[64x32] (registers, E4M3) * B[32x64] (shared memory descriptor, E4M3), FP32 accumulators.
SGL_DEVICE void wgmma_e4m3(float* d, const uint32_t* a, uint64_t desc, int accumulate) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " VA_DREGS ", {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
      : VA_D32(d)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(accumulate));
}
// Keeps the compiler from moving accumulator / fragment registers across an asynchronous wgmma.
SGL_DEVICE void pin(float* o, uint32_t (*pa)[4]) {
#pragma unroll
  for (int e = 0; e < 32; ++e) asm volatile("" : "+f"(o[e])::"memory");
#pragma unroll
  for (int k = 0; k < 2; ++k) asm volatile("" : "+r"(pa[k][0]), "+r"(pa[k][1]), "+r"(pa[k][2]), "+r"(pa[k][3])::"memory");
}

// wgmma shared-memory descriptors (K-major): 128-byte swizzle with 1 KB 8-row groups, and 64-byte swizzle
// with 512-byte groups.
SGL_DEVICE uint64_t desc_sw128(uint32_t saddr) {
  return (static_cast<uint64_t>(0x40000040u) << 32) | static_cast<uint64_t>(((saddr & 0x3FFFF) >> 4) | (1u << 16));
}
SGL_DEVICE uint64_t desc_sw64(uint32_t saddr) {
  return (static_cast<uint64_t>(2) << 62) | (static_cast<uint64_t>(512 >> 4) << 32) | (1ull << 16) |
         static_cast<uint64_t>((saddr & 0x3FFFF) >> 4);
}

// Online-softmax state of the two accumulator rows a thread owns (rows 2 * warp + hf, query head g).
struct RowState {
  float base[2];  // kPOffset - (reference max in log2 units): P = 2^(s * scale + base)
  float sum[2];   // this thread's FP32 partial row sums of the unrounded P
};

/// \brief Softmax of one 64-key block for the S accumulator `s` (already masked to -inf), P -> E4M3 A fragments.
/// Rescales `o` and the row sums when a row's maximum grows.
SGL_DEVICE void softmax_block(float* s, float* o, RowState& st, float scale, uint32_t (*pa)[4]) {
  float mx[2];
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    float a[8];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) a[nt] = fmaxf(s[4 * nt + 2 * hf], s[4 * nt + 2 * hf + 1]);
#pragma unroll
    for (int w = 4; w >= 1; w >>= 1)
#pragma unroll
      for (int x = 0; x < w; ++x) a[x] = fmaxf(a[x], a[x + w]);
    mx[hf] = a[0];
    mx[hf] = fmaxf(mx[hf], __shfl_xor_sync(0xffffffffu, mx[hf], 1));
    mx[hf] = fmaxf(mx[hf], __shfl_xor_sync(0xffffffffu, mx[hf], 2));
  }
  const bool grow0 = fmaf(mx[0], scale, st.base[0]) > kPOffset;
  const bool grow1 = fmaf(mx[1], scale, st.base[1]) > kPOffset;
  if (__any_sync(0xffffffffu, grow0 | grow1)) {
    float alpha[2];
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const bool gr = hf ? grow1 : grow0;
      const float m_old = kPOffset - st.base[hf];
      const float m_new = gr ? fmaxf(m_old, mx[hf] * scale) : m_old;
      alpha[hf] = exp2f(m_old - m_new);
      if (gr) st.base[hf] = kPOffset - m_new;
      st.sum[hf] *= alpha[hf];
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      o[4 * nt] *= alpha[0];
      o[4 * nt + 1] *= alpha[0];
      o[4 * nt + 2] *= alpha[1];
      o[4 * nt + 3] *= alpha[1];
    }
  }
#pragma unroll
  for (int hf = 0; hf < 2; ++hf)
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const float p = ex2(fmaf(s[4 * nt + 2 * hf + e], scale, st.base[hf]));
        st.sum[hf] += p;
        s[4 * nt + 2 * hf + e] = p;
      }
  // P[nt][hf][e] = s[4 nt + 2 hf + e]: with V^T position p = 4c + 2a + e <-> key 8a + 2c + e inside each
  // 16-key group, the accumulator fragment is the A fragment of the P.V wgmma as is.
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    pa[k][0] = f32x4_e4m3(s[16 * k + 0], s[16 * k + 1], s[16 * k + 4], s[16 * k + 5]);
    pa[k][1] = f32x4_e4m3(s[16 * k + 2], s[16 * k + 3], s[16 * k + 6], s[16 * k + 7]);
    pa[k][2] = f32x4_e4m3(s[16 * k + 8], s[16 * k + 9], s[16 * k + 12], s[16 * k + 13]);
    pa[k][3] = f32x4_e4m3(s[16 * k + 10], s[16 * k + 11], s[16 * k + 14], s[16 * k + 15]);
  }
}

/// \brief Final row sum (quad reduce) and log2-sum-exp of a row state.
SGL_DEVICE float finish_row(const RowState& st, int hf, float& lse) {
  float l = st.sum[hf];
  l += __shfl_xor_sync(0xffffffffu, l, 1);
  l += __shfl_xor_sync(0xffffffffu, l, 2);
  lse = l > 0.f ? __log2f(l) - st.base[hf] : -INFINITY;
  return l;
}

// Query fragments: rows (token 2w | 2w + 1, head g), k32 step m2: dims 32 m2 + 4c (+16).
SGL_DEVICE void load_q(const uint8_t* q, int token0, int num_q_heads, int head, int w, int c, uint32_t (*qa)[4]) {
  const uint8_t* r0 = q + (static_cast<size_t>(token0 + 2 * w) * num_q_heads + head) * kHeadDim;
  const uint8_t* r1 = r0 + static_cast<size_t>(num_q_heads) * kHeadDim;
#pragma unroll
  for (int m2 = 0; m2 < 2; ++m2) {
    const int d = 32 * m2 + 4 * c;
    qa[m2][0] = *reinterpret_cast<const uint32_t*>(r0 + d);
    qa[m2][1] = *reinterpret_cast<const uint32_t*>(r1 + d);
    qa[m2][2] = *reinterpret_cast<const uint32_t*>(r0 + d + 16);
    qa[m2][3] = *reinterpret_cast<const uint32_t*>(r1 + d + 16);
  }
}

struct Params {
  const uint8_t* q;              // [T, HQ, 64] E4M3, T = B * 8
  const uint8_t* k_cache;        // cache slot r at k_cache + r * row_bytes (+ kv_head * 64)
  const uint8_t* v_cache;
  const int32_t* page_table;     // [B, pt_stride]: page of each logical page of a request
  const int32_t* cache_seqlens;  // [B]: keys of each request including its 8 block tokens
  __nv_bfloat16* out;            // [T, HQ, 64]
  float* o_part;                 // full layers: [slots, HKV, 64 rows, 64] normalized partials
  float* lse_part;               // full layers: [slots, HKV, 64 rows] log2-sum-exp
  int32_t* req_slots;            // full layers: [B] first slot << 16 | number of slots of each request
  int64_t row_bytes;             // cache bytes per slot (HKV * 64)
  int pt_stride;
  int batch;
  int num_q_heads;
  int num_kv_heads;
  int page_shift;                // log2(page size)
  int window;                    // sliding layers: a query at p sees keys [p - window, p]
  int min_chunk;                 // full layers: smallest split (keys)
  float scale_log2;              // softmax scale * k_scale * log2(e)
  float v_scale;
};

// ------------------------------------------------------------------------------------------------ split plan
struct Split {
  int b, start, end;  // b < 0: idle slot
};

/// \brief Splits every request's keys into chunks of one common size over `slots` slots, from `cache_seqlens`
/// only (computed redundantly by every warp that needs it: no extra launch, no host sync). The chunk is the
/// smallest multiple of 64 keys (and >= min_chunk) whose split count fits the slots; chunk = ceil(total /
/// (slots - batch)) always fits, since sum_b ceil(len_b / chunk) <= total / chunk + batch.
/// Returns the chunk, and in `split` the (request, key range) of slot `want_slot`.
SGL_DEVICE int plan(const Params& p, int slots, int want_slot, Split& split) {
  const int lane = threadIdx.x & 31;
  auto warp_sum = [](int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
  };
  auto num_splits = [&](int chunk) {
    int n = 0;
    for (int b = lane; b < p.batch; b += 32) n += (p.cache_seqlens[b] + chunk - 1) / chunk;
    return warp_sum(n);
  };
  int total = 0;
  for (int b = lane; b < p.batch; b += 32) total += p.cache_seqlens[b];
  total = warp_sum(total);
  const int min_units = (p.min_chunk + kBlockN - 1) / kBlockN;
  int lo = max((total + slots * kBlockN - 1) / (slots * kBlockN), min_units);
  int hi = max(((total + slots - p.batch - 1) / (slots - p.batch) + kBlockN - 1) / kBlockN, min_units);
  while (lo < hi) {  // in units of 64 keys; hi always fits
    const int mid = (lo + hi) / 2;
    if (num_splits(mid * kBlockN) <= slots) hi = mid;
    else lo = mid + 1;
  }
  const int chunk = hi * kBlockN;
  int base = 0;
  split.b = -1;
  for (int b0 = 0; b0 < p.batch; b0 += 32) {
    const int b = b0 + lane;
    const int len = b < p.batch ? p.cache_seqlens[b] : 0;
    const int ns = (len + chunk - 1) / chunk;
    int incl = ns;  // inclusive prefix sum over the lanes
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    const int s0 = base + incl - ns;
    if (want_slot >= s0 && want_slot < s0 + ns)
      split = Split{b, (want_slot - s0) * chunk, min((want_slot - s0 + 1) * chunk, len)};
    base += __shfl_sync(0xffffffffu, incl, 31);
  }
  const unsigned found = __ballot_sync(0xffffffffu, split.b >= 0);
  const int src = found ? __ffs(found) - 1 : 0;
  split.b = found ? __shfl_sync(0xffffffffu, split.b, src) : -1;
  split.start = __shfl_sync(0xffffffffu, split.start, src);
  split.end = __shfl_sync(0xffffffffu, split.end, src);
  return chunk;
}

// ------------------------------------------------------------------------------------------------ full layers
// Shared memory: 2 stages x (K tile, V tile) of 64 keys x 128-byte rows (64 bytes used, 128-byte swizzle),
// then two V^T buffers (64 dims x 128-byte rows) alternating by block parity.
constexpr int kFullStage = 2 * kBlockN * 128;
constexpr int kFullVt = kHeadDim * 128;
constexpr int kFullSmem = 2 * kFullStage + 2 * kFullVt + 1024;

/// grid (HKV, slots); with kLockstep, clusters of 2 along x: both KV heads of a split, whose cp.async issues
/// rendezvous every block so the two halves of each 128-byte cache row reach L2 together.
template <bool kLockstep, bool kPaged>
__global__ void __launch_bounds__(128, 4) full_kernel(const __grid_constant__ Params p) {
  const int hg = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int g = lane >> 2, c = lane & 3;

  pdl_wait();
  Split sp;
  const int chunk = plan(p, gridDim.y, blockIdx.y, sp);
  if (sp.b < 0) return;  // head-independent: both CTAs of a cluster return
  const int b = sp.b, start = sp.start, end = sp.end;
  const int seq = p.cache_seqlens[b] - kQLen;  // position of the first query
  if (start == 0 && hg == 0 && tid == 0) p.req_slots[b] = (static_cast<int>(blockIdx.y) << 16) | ((seq + kQLen + chunk - 1) / chunk);
  const int nblk = (end - start + kBlockN - 1) / kBlockN;

  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  const uint32_t sbase = smem_u32(smem);
  const float scale = p.scale_log2;

  uint32_t qa[2][4];
  load_q(p.q, b * kQLen, p.num_q_heads, hg * kGroup + g, w, c, qa);

  RowState st = {{1e30f, 1e30f}, {0.f, 0.f}};
  float o[32];
#pragma unroll
  for (int e = 0; e < 32; ++e) o[e] = 0.f;
  uint32_t pa[2][4] = {};  // E4M3 P of the block whose P.V wgmma may still be in flight

  // V transpose: warp w handles keys 16w .. 16w + 15 of a block (ldmatrix.trans from the V tile, stmatrix to V^T)
  const int tr_tok = 16 * w + 8 * ((lane >> 3) & 1) + (lane & 7);
  const int tr_dim = 16 * (lane >> 4) + 2 * (lane & 7) + ((lane >> 3) & 1);
  // Loader: thread (ltok, lch) gathers 16-byte chunk lch of keys ltok and ltok + 32 of each block.
  // The identity shuffles keep these per-thread offsets in registers (no per-block rematerialization).
  const int ltok = tid >> 2, lch = tid & 3;
#define VA_OPAQUE(x) __shfl_sync(0xffffffffu, (x), lane)
  const uint32_t ld_dst = VA_OPAQUE(sbase + ltok * 128 + ((lch ^ (ltok & 7)) * 16));
  uint32_t ldsm_a[2];
#pragma unroll
  for (int j = 0; j < 2; ++j)
    ldsm_a[j] = VA_OPAQUE(sbase + kBlockN * 128 + tr_tok * 128 + (((2 * j + (lane >> 4)) ^ (tr_tok & 7)) * 16));
  const uint32_t stsm_a = VA_OPAQUE(sbase + 2 * kFullStage + tr_dim * 128 + ((w ^ (tr_dim & 7)) * 16));
  const uint8_t* kb = reinterpret_cast<const uint8_t*>(
      VA_OPAQUE(reinterpret_cast<unsigned long long>(p.k_cache + hg * kHeadDim + lch * 16)));
  const uint8_t* vb = reinterpret_cast<const uint8_t*>(
      VA_OPAQUE(reinterpret_cast<unsigned long long>(p.v_cache + hg * kHeadDim + lch * 16)));
#undef VA_OPAQUE
  const int32_t* ptb = p.page_table + static_cast<size_t>(b) * p.pt_stride;
  const int pmask = (1 << p.page_shift) - 1;
  // running page-table position relative to the loop's base block (advanced by 2 blocks per iteration):
  // key start + ltok + 64 i + k exists iff k < prem
  const int32_t* ptp = ptb + start + ltok;
  int prem = end - start - ltok;
  auto load_rows = [&](int d, int* rows) {  // cache slots of block (base + d); -1: past the range
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int k = d * kBlockN + 32 * j;
      int r = -1;
      if (k < prem) {
        if constexpr (kPaged) {
          const int t = end - prem + k;
          r = (ptb[t >> p.page_shift] << p.page_shift) + (t & pmask);
        } else {
          r = ptp[k];
        }
      }
      rows[j] = r;
    }
  };
  auto issue = [&](int stage, const int* rows) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int r = rows[j];
      const size_t off = static_cast<size_t>(static_cast<unsigned>(max(r, 0))) * static_cast<size_t>(p.row_bytes);
      const uint32_t dst = ld_dst + stage * kFullStage + j * 4096;
      // r < 0: zero fill (ignore-src)
      asm volatile(
          "{\n.reg .pred p;\nsetp.lt.s32 p, %4, 0;\n"
          "cp.async.cg.shared.global [%0], [%1], 16, p;\ncp.async.cg.shared.global [%2], [%3], 16, p;\n}\n" ::"r"(dst),
          "l"(kb + off), "r"(dst + kBlockN * 128), "l"(vb + off), "r"(r));
    }
  };
  // block [bstart, bstart + 64) needs no mask iff it ends before the range end and before the first query
  const int fhi = min(end - kBlockN, seq - (kBlockN - 1));

  auto compute = [&](int i_blk, int par) {
    const uint32_t soff = par * kFullStage;
    const int bstart = start + i_blk * kBlockN;
    uint32_t tv[2][4];
#pragma unroll
    for (int j = 0; j < 2; ++j) ldsm_x4_t(ldsm_a[j] + soff, tv[j]);
    float s[32];
    wg_fence();
#pragma unroll
    for (int m2 = 0; m2 < 2; ++m2) wgmma_e4m3(s, qa[m2], desc_sw128(sbase + soff + 32 * m2), m2);
    wg_commit();
#pragma unroll
    for (int j = 0; j < 2; ++j)
      stsm_x4(stsm_a + par * kFullVt + j * 4096, __byte_perm(tv[j][0], tv[j][1], 0x6420),
              __byte_perm(tv[j][0], tv[j][1], 0x7531), __byte_perm(tv[j][2], tv[j][3], 0x6420),
              __byte_perm(tv[j][2], tv[j][3], 0x7531));
    // QK of this block and P.V of the previous one complete before the barrier, so once any thread passes it
    // the next block's cp.async may overwrite this stage.
    wg_wait0();
    pin(o, pa);
    fence_async_smem();
    __syncthreads();
    if (bstart > fhi) {
      // key t = bstart + 2c + 8 nt + e is visible to query qpos iff t < end and t <= qpos
      const int tb = bstart + 2 * c;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int h = min(end - 1, seq + 2 * w + hf) - tb;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e)
            if (8 * nt + e > h) s[4 * nt + 2 * hf + e] = -INFINITY;
      }
    }
    softmax_block(s, o, st, scale, pa);
    wg_fence();
#pragma unroll
    for (int k = 0; k < 2; ++k)
      wgmma_e4m3(o, pa[k], desc_sw128(sbase + 2 * kFullStage + par * kFullVt + 32 * k), 1);
    wg_commit();  // waited for at the next block's QK wait (or after the loop)
  };

  int rows0[2], rowsA[2], rowsB[2];
  load_rows(0, rows0);
  load_rows(1, rowsA);
  load_rows(2, rowsB);
  issue(0, rows0);
  cp_commit();
  // Lockstep: arrive after each block's cp.async issue, wait right after that block's cp.async wait.
  for (int i = 0; i < nblk; i += 2) {
    issue(1, rowsA);  // blocks past nblk have all rows -1: zero fill into the free stage
    cp_commit();
    if constexpr (kLockstep) cluster_arrive();
    load_rows(3, rowsA);
    cp_wait<1>();
    if constexpr (kLockstep) cluster_wait();
    fence_async_smem();
    __syncthreads();
    compute(i, 0);
    if (i + 1 < nblk) {
      issue(0, rowsB);
      cp_commit();
      if constexpr (kLockstep) cluster_arrive();
      load_rows(4, rowsB);
      cp_wait<1>();
      if constexpr (kLockstep) cluster_wait();
      fence_async_smem();
      __syncthreads();
      compute(i + 1, 1);
    }
    ptp += 2 * kBlockN;
    prem -= 2 * kBlockN;
  }
  cp_wait<0>();
  wg_wait0();
  pin(o, pa);
  pdl_trigger();
  const int slot = blockIdx.y;
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    float lse;
    const float l = finish_row(st, hf, lse);
    const int row = (2 * w + hf) * kGroup + g;
    const size_t r = (static_cast<size_t>(slot) * p.num_kv_heads + hg) * 64 + row;
    const float inv = l > 0.f ? p.v_scale / l : 0.f;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
      *reinterpret_cast<float2*>(p.o_part + r * 64 + 8 * nt + 2 * c) =
          make_float2(o[4 * nt + 2 * hf] * inv, o[4 * nt + 2 * hf + 1] * inv);
    if (c == 0) p.lse_part[r] = lse;
  }
}

constexpr int kCombineMaxGroups = 32;  // 16-lane groups per combine CTA (64 dims as 16 x float4)

/// grid (T, HQ), 16 x groups threads: one output row (token, query head). Group i merges slots i, i + groups,
/// ... online (four loads in flight per lane), then the group results are merged in a fixed order.
__global__ void __launch_bounds__(kCombineMaxGroups * 16) combine_kernel(const __grid_constant__ Params p) {
  __shared__ float s_max[kCombineMaxGroups], s_den[kCombineMaxGroups];
  __shared__ float4 s_acc[kCombineMaxGroups][16];
  const int t = blockIdx.x, head = blockIdx.y;
  const int groups = blockDim.x / 16, grp = threadIdx.x >> 4, l16 = threadIdx.x & 15;
  const int hg = head / kGroup, row = (t % kQLen) * kGroup + head % kGroup;
  pdl_wait();
  const int entry = p.req_slots[t / kQLen];
  const int first = entry >> 16, count = entry & 0xffff;
  float m = -INFINITY, den = 0.f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int s0 = grp; s0 < count; s0 += 4 * groups) {
    float lse[4];
    float4 x[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int s = s0 + k * groups;
      lse[k] = -INFINITY;
      if (s < count) {
        const size_t r = (static_cast<size_t>(first + s) * p.num_kv_heads + hg) * 64 + row;
        lse[k] = p.lse_part[r];
        x[k] = reinterpret_cast<const float4*>(p.o_part + r * 64)[l16];
      }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (lse[k] == -INFINITY) continue;  // past the count, or a split none of this row's keys are visible in
      if (lse[k] > m) {
        const float a = exp2f(m - lse[k]);  // 0 for m = -inf
        den *= a;
        acc = make_float4(acc.x * a, acc.y * a, acc.z * a, acc.w * a);
        m = lse[k];
      }
      const float wt = exp2f(lse[k] - m);
      den += wt;
      acc = make_float4(fmaf(wt, x[k].x, acc.x), fmaf(wt, x[k].y, acc.y), fmaf(wt, x[k].z, acc.z), fmaf(wt, x[k].w, acc.w));
    }
  }
  if (l16 == 0) {
    s_max[grp] = m;
    s_den[grp] = den;
  }
  s_acc[grp][l16] = acc;
  __syncthreads();
  pdl_trigger();
  if (threadIdx.x >= 16) return;
  float mm = -INFINITY;
  for (int i = 0; i < groups; ++i) mm = fmaxf(mm, s_max[i]);
  float tot = 0.f;
  float4 val = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int i = 0; i < groups; ++i) {
    const float a = s_max[i] == -INFINITY ? 0.f : exp2f(s_max[i] - mm);
    const float4 v = s_acc[i][l16];
    tot = fmaf(a, s_den[i], tot);
    val = make_float4(fmaf(a, v.x, val.x), fmaf(a, v.y, val.y), fmaf(a, v.z, val.z), fmaf(a, v.w, val.w));
  }
  const float inv = tot > 0.f ? 1.f / tot : 0.f;
  __nv_bfloat162 o2[2] = {__floats2bfloat162_rn(val.x * inv, val.y * inv), __floats2bfloat162_rn(val.z * inv, val.w * inv)};
  *reinterpret_cast<uint2*>(p.out + (static_cast<size_t>(t) * p.num_q_heads + head) * kHeadDim + 4 * l16) =
      *reinterpret_cast<uint2*>(o2);
}

// ------------------------------------------------------------------------------------------------ sliding layers
// Shared memory: kStages x (K tile, V tile) of 64 keys x 64-byte rows (64-byte swizzle), two V^T buffers
// (64 dims x 64 bytes), the merge receive buffer, the E4M3 queries and block keys / values, one mbarrier.
constexpr int kSlideStage = 2 * kBlockN * 64;
constexpr int kSlideVt = kHeadDim * 64;
constexpr int kMergeRow = 68;  // floats per pushed row: 64 o, lse, 3 pad (16-byte multiple)
constexpr int kMergeBytes = 64 * kMergeRow * 4;
template <int kStages>
constexpr int slide_smem() {
  return kStages * kSlideStage + 2 * kSlideVt + kMergeBytes + 64 * 64 + 2 * kQLen * 64 + 16 + 1024;
}
SGL_DEVICE int sw64(int r, int ch) { return r * 64 + ((ch ^ ((r >> 1) & 3)) << 4); }

/// grid (kSplit, HKV, B), clusters of kSplit along x. CTA rank r attends the keys before the block,
/// [lo + r * chunk, min(lo + (r + 1) * chunk, seq)), lo = max(seq - window, 0); the 8 block keys are attended
/// in the merge. Every CTA pushes its 64 normalized partial rows (o, lse) to the CTAs that merge them:
/// rank r merges rows rho = q * kSplit + r.
template <int kSplit, int kStages, bool kPaged>
__global__ void __launch_bounds__(128, 4) sliding_kernel(const __grid_constant__ Params p) {
  constexpr int kRowsPerCta = 64 / kSplit;
  constexpr int kRowsPerWarp = kRowsPerCta / 4;
  const int r = static_cast<int>(blockIdx.x);  // == rank in the cluster (cluster spans x)
  const int hg = blockIdx.y, b = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int g = lane >> 2, c = lane & 3;
  const int token0 = b * kQLen;

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  uint8_t* vt_base = smem + kStages * kSlideStage;
  float* rx = reinterpret_cast<float*>(vt_base + 2 * kSlideVt);   // [source rank][row q][kMergeRow]
  uint8_t* q8s = reinterpret_cast<uint8_t*>(rx + 64 * kMergeRow);  // [64 rows][64] E4M3 queries
  uint8_t* kn8s = q8s + 64 * 64;                                   // [8 block keys][64] E4M3
  uint8_t* vn8s = kn8s + kQLen * 64;
  uint64_t* rx_bar = reinterpret_cast<uint64_t*>(vn8s + kQLen * 64);
  const uint32_t bar = smem_u32(rx_bar);
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(kMergeBytes) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  cluster_arrive();

  pdl_wait();
  pdl_trigger();
  const int seq = p.cache_seqlens[b] - kQLen;
  uint32_t qa[2][4];
  load_q(p.q, token0, p.num_q_heads, hg * kGroup + g, w, c, qa);
  const int32_t* ptb = p.page_table + static_cast<size_t>(b) * p.pt_stride;
  const int pmask = (1 << p.page_shift) - 1;
  auto slot_of = [&](int t) { return (ptb[t >> p.page_shift] << p.page_shift) + (t & pmask); };
  // the 8 block keys / values of this KV head (8 bytes per thread)
  uint2 kv_new;
  {
    const int k = (tid & 63) >> 3, ch = tid & 7;
    const uint8_t* src = (tid < 64 ? p.k_cache : p.v_cache) + static_cast<size_t>(slot_of(seq + k)) * p.row_bytes +
                         hg * kHeadDim + ch * 8;
    kv_new = *reinterpret_cast<const uint2*>(src);
  }

  const int lo = max(seq - p.window, 0);
  const int nold = max(seq - lo, 1);
  const int chunk = ((nold + kSplit - 1) / kSplit + kBlockN - 1) / kBlockN * kBlockN;
  const int start = lo + r * chunk;
  const int end = min(start + chunk, seq);
  const int nblk = start < end ? (end - start + kBlockN - 1) / kBlockN : 0;

  const int ltok = tid >> 2, lch = tid & 3;
  const uint8_t* kbase = p.k_cache + hg * kHeadDim + lch * 16;
  const uint8_t* vbase = p.v_cache + hg * kHeadDim + lch * 16;
  // page-table entries come from a clamped (always valid) index, unconditionally; the gather / zero-fill
  // decision is made at issue time (a load consumed inside a branch serializes the warp on it)
  const int tlast = max(seq - 1, 0);
  auto load_rows = [&](int blk, int* raw) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int t = min(start + blk * kBlockN + ltok + 32 * j, tlast);
      raw[j] = kPaged ? __ldg(ptb + (t >> p.page_shift)) : __ldg(ptb + t);
    }
  };
  auto issue = [&](int blk, const int* raw) {
    uint8_t* sk = smem + (blk % kStages) * kSlideStage;
    uint8_t* sv = sk + kBlockN * 64;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int tok = ltok + 32 * j;
      const int t = start + blk * kBlockN + tok;
      const int rr = t < end ? (kPaged ? (raw[j] << p.page_shift) + (t & pmask) : raw[j]) : -1;
      const size_t off = static_cast<size_t>(rr < 0 ? 0 : rr) * static_cast<size_t>(p.row_bytes);
      cp_async16(smem_u32(sk + sw64(tok, lch)), kbase + off, rr >= 0);
      cp_async16(smem_u32(sv + sw64(tok, lch)), vbase + off, rr >= 0);
    }
  };
  int rowsP[kStages - 1][2], rowsA[2], rowsB[2];
#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) load_rows(s, rowsP[s]);
  load_rows(kStages - 1, rowsA);
  load_rows(kStages, rowsB);
#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (s < nblk) issue(s, rowsP[s]);
    cp_commit();
  }
  // stash the E4M3 queries (row = token * 8 + head) and the block's keys / values for the merge
#pragma unroll
  for (int u = 0; u < 2; ++u)
#pragma unroll
    for (int m2 = 0; m2 < 2; ++m2)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh)
        *reinterpret_cast<uint32_t*>(q8s + ((2 * w + u) * 8 + g) * 64 + 32 * m2 + 16 * hh + 4 * c) = qa[m2][u + 2 * hh];
  *reinterpret_cast<uint2*>(kn8s + (tid >> 3) * 64 + (tid & 7) * 8) = kv_new;  // tid >= 64 lands in vn8s

  const float scale = p.scale_log2;
  RowState st = {{1e30f, 1e30f}, {0.f, 0.f}};
  float o[32];
#pragma unroll
  for (int e = 0; e < 32; ++e) o[e] = 0.f;
  uint32_t pa[2][4] = {};
  const int tr_tok = 16 * w + 8 * ((lane >> 3) & 1) + (lane & 7);
  const int tr_dim = 16 * (lane >> 4) + 2 * (lane & 7) + ((lane >> 3) & 1);

  auto compute = [&](int i_blk) {
    const uint8_t* sk = smem + (i_blk % kStages) * kSlideStage;
    const uint8_t* sv = sk + kBlockN * 64;
    const int bstart = start + i_blk * kBlockN;
    uint8_t* vt = vt_base + (i_blk & 1) * kSlideVt;
    uint32_t tv[2][4];
#pragma unroll
    for (int j = 0; j < 2; ++j) ldsm_x4_t(smem_u32(sv + sw64(tr_tok, 2 * j + (lane >> 4))), tv[j]);
    float s[32];
    wg_fence();
#pragma unroll
    for (int m2 = 0; m2 < 2; ++m2) wgmma_e4m3(s, qa[m2], desc_sw64(smem_u32(sk) + 32 * m2), m2);
    wg_commit();
#pragma unroll
    for (int j = 0; j < 2; ++j)
      stsm_x4(smem_u32(vt + sw64(32 * j + tr_dim, w)), __byte_perm(tv[j][0], tv[j][1], 0x6420),
              __byte_perm(tv[j][0], tv[j][1], 0x7531), __byte_perm(tv[j][2], tv[j][3], 0x6420),
              __byte_perm(tv[j][2], tv[j][3], 0x7531));
    fence_async_smem();
    __syncthreads();
    wg_wait0();  // QK of this block and P.V of the previous one
    pin(o, pa);
    // old key t (< seq <= every query position) is visible to query qpos = seq + j iff t < end and
    // t >= qpos - window
    const bool full_blk = bstart + kBlockN <= end && bstart >= seq + kQLen - 1 - p.window;
    if (!full_blk) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int qpos = seq + 2 * w + hf;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int t = bstart + nt * 8 + 2 * c + e;
            if (!(t < end && t >= qpos - p.window)) s[4 * nt + 2 * hf + e] = -INFINITY;
          }
      }
    }
    softmax_block(s, o, st, scale, pa);
    wg_fence();
#pragma unroll
    for (int k = 0; k < 2; ++k) wgmma_e4m3(o, pa[k], desc_sw64(smem_u32(vt) + 32 * k), 1);
    wg_commit();
  };

  for (int i = 0; i < nblk; i += 2) {
    {
      const int nb = i + kStages - 1;
      if (nb < nblk) issue(nb, rowsA);
      cp_commit();
      load_rows(i + kStages + 1, rowsA);
      cp_wait<kStages - 1>();
      fence_async_smem();
      __syncthreads();
      compute(i);
      __syncthreads();
    }
    if (i + 1 < nblk) {
      const int nb = i + kStages;
      if (nb < nblk) issue(nb, rowsB);
      cp_commit();
      load_rows(i + kStages + 2, rowsB);
      cp_wait<kStages - 1>();
      fence_async_smem();
      __syncthreads();
      compute(i + 1);
      __syncthreads();
    }
  }
  cp_wait<0>();
  wg_wait0();
  pin(o, pa);
  __syncthreads();  // every warp's last P.V (reads V^T, which the staging below overlaps) has completed

  // stage the partials in the idle ring as [destination rank][row q][kMergeRow] (row rho = q * kSplit + dst)
  static_assert(kStages * kSlideStage + 2 * kSlideVt >= kMergeBytes, "staging must fit in the ring + V^T");
  float* st_o = reinterpret_cast<float*>(smem);
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    float lse;
    const float l = finish_row(st, hf, lse);
    const int rho = 16 * w + 8 * hf + g;
    const int dst = rho % kSplit, q = rho / kSplit;
    const float inv = l > 0.f ? p.v_scale / l : 0.f;
    float* ro = st_o + (dst * kRowsPerCta + q) * kMergeRow + 2 * c;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
      *reinterpret_cast<float2*>(ro + 8 * nt) = make_float2(o[4 * nt + 2 * hf] * inv, o[4 * nt + 2 * hf + 1] * inv);
    if (c == 0) st_o[(dst * kRowsPerCta + q) * kMergeRow + 64] = lse;
  }
  fence_async_smem();  // generic smem writes -> visible to the bulk copy (async proxy)
  __syncthreads();
  cluster_wait();  // every CTA's mbarrier is initialized
  // one bulk DSMEM copy per destination rank; lane 0 of warp w serves ranks w, w + 4, ... (a bulk copy takes
  // uniform operands, so lanes of one warp would serialize)
  if (lane == 0) {
#pragma unroll
    for (int d = w; d < kSplit; d += 4) {
      uint32_t rbar, d_o;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rbar) : "r"(bar), "r"(d));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n"
                   : "=r"(d_o)
                   : "r"(smem_u32(rx) + static_cast<uint32_t>(r * kRowsPerCta * kMergeRow * 4)), "r"(d));
      asm volatile(
          "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(d_o),
          "r"(smem_u32(st_o + d * kRowsPerCta * kMergeRow)), "r"(static_cast<uint32_t>(kRowsPerCta * kMergeRow * 4)),
          "r"(rbar)
          : "memory");
    }
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
  }

  // the block keys' partial of this CTA's merge rows, in FP32 from the stash (overlaps the incoming copies)
  float lse_n[kRowsPerWarp], on0[kRowsPerWarp], on1[kRowsPerWarp];
  {
    const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
    const int kk = (b4 ? 4 : 0) + (b3 ? 2 : 0) + (b2 ? 1 : 0);  // the key whose full dot product this lane ends with
#pragma unroll
    for (int it = 0; it < kRowsPerWarp; ++it) {
      const int rho = (it * 4 + w) * kSplit + r;
      const int jt = rho >> 3;  // query token of this row: sees block keys 0 .. jt
      const float2 qf = e4m3x2_f2(*reinterpret_cast<const uint16_t*>(q8s + rho * 64 + 2 * lane));
      float sk[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float2 kf = e4m3x2_f2(*reinterpret_cast<const uint16_t*>(kn8s + k * 64 + 2 * lane));
        sk[k] = qf.x * kf.x + qf.y * kf.y;
      }
      // transposed butterfly: 9 shuffles leave each lane with the 32-lane sum for key kk
      float t4[4], t2[2], t1;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float snd = b4 ? sk[i] : sk[i + 4], kp = b4 ? sk[i + 4] : sk[i];
        t4[i] = kp + __shfl_xor_sync(0xffffffffu, snd, 16);
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const float snd = b3 ? t4[i] : t4[i + 2], kp = b3 ? t4[i + 2] : t4[i];
        t2[i] = kp + __shfl_xor_sync(0xffffffffu, snd, 8);
      }
      {
        const float snd = b2 ? t2[0] : t2[1], kp = b2 ? t2[1] : t2[0];
        t1 = kp + __shfl_xor_sync(0xffffffffu, snd, 4);
      }
      t1 += __shfl_xor_sync(0xffffffffu, t1, 2);
      t1 += __shfl_xor_sync(0xffffffffu, t1, 1);
      const bool vis = kk <= jt;
      float mn = vis ? t1 * scale : -INFINITY;
      mn = fmaxf(mn, __shfl_xor_sync(0xffffffffu, mn, 4));
      mn = fmaxf(mn, __shfl_xor_sync(0xffffffffu, mn, 8));
      mn = fmaxf(mn, __shfl_xor_sync(0xffffffffu, mn, 16));
      const float pk = vis ? ex2(t1 * scale - mn) : 0.f;
      float ln = pk;
      ln += __shfl_xor_sync(0xffffffffu, ln, 4);
      ln += __shfl_xor_sync(0xffffffffu, ln, 8);
      ln += __shfl_xor_sync(0xffffffffu, ln, 16);
      float a0 = 0.f, a1 = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float pkk = __shfl_sync(0xffffffffu, pk, ((k >> 2) & 1) * 16 + ((k >> 1) & 1) * 8 + (k & 1) * 4);
        const float2 vf = e4m3x2_f2(*reinterpret_cast<const uint16_t*>(vn8s + k * 64 + 2 * lane));
        a0 = fmaf(pkk, vf.x, a0);
        a1 = fmaf(pkk, vf.y, a1);
      }
      const float iln = p.v_scale / ln;  // ln >= 1: block key 0 is visible to every query
      on0[it] = a0 * iln;
      on1[it] = a1 * iln;
      lse_n[it] = mn + __log2f(ln);
    }
  }
  asm volatile(
      "{\n.reg .pred p;\nVA_WAIT_%=:\n"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
      "@!p bra VA_WAIT_%=;\n}\n" ::"r"(bar)
      : "memory");

  // merge this CTA's rows: kSplit pushed partials + the block keys' partial (lane s holds source s's lse)
#pragma unroll
  for (int it = 0; it < kRowsPerWarp; ++it) {
    const int q = it * 4 + w;
    const int rho = q * kSplit + r;
    const float lse = lane < kSplit ? rx[(lane * kRowsPerCta + q) * kMergeRow + 64] : -INFINITY;
    float m = lse;
#pragma unroll
    for (int x = 16; x > 0; x >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, x));
    m = fmaxf(m, lse_n[it]);
    const float wt = lse == -INFINITY ? 0.f : exp2f(lse - m);
    const float wn = exp2f(lse_n[it] - m);
    float den = wn, a0 = wn * on0[it], a1 = wn * on1[it];
#pragma unroll
    for (int s = 0; s < kSplit; ++s) {
      const float ws = __shfl_sync(0xffffffffu, wt, s);
      const float2 v = *reinterpret_cast<const float2*>(rx + (s * kRowsPerCta + q) * kMergeRow + 2 * lane);
      den += ws;
      a0 = fmaf(ws, v.x, a0);
      a1 = fmaf(ws, v.y, a1);
    }
    const float inv = 1.f / den;
    const int t = token0 + (rho >> 3), head = hg * kGroup + (rho & 7);
    *reinterpret_cast<__nv_bfloat162*>(p.out + (static_cast<size_t>(t) * p.num_q_heads + head) * kHeadDim + 2 * lane) =
        __floats2bfloat162_rn(a0 * inv, a1 * inv);
  }
  if (lane == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");  // staging reads done
}

// ------------------------------------------------------------------------------------------------ host side
template <typename Kernel>
inline void set_smem(Kernel kernel, int smem, bool large_cluster) {
  // Called once per kernel and device: plain attribute calls, so also safe while a CUDA graph is captured.
  host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  if (large_cluster)
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
}

template <typename Kernel>
inline int max_clusters(Kernel kernel, int cluster, int smem) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(cluster, 1, 64);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = cluster;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, kernel, &cfg) != cudaSuccess) {
    (void)cudaGetLastError();
    n = 0;
  }
  return n;
}

template <bool kUsePDL>
struct VerifyAttentionKernel {
  template <int kSplit, int kStages, bool kPaged>
  static void launch_sliding(const Params& prm, DLDevice dev) {
    constexpr int smem = slide_smem<kStages>();
    auto kernel = sliding_kernel<kSplit, kStages, kPaged>;
    static const bool attr_set = (set_smem(kernel, smem, kSplit > 8), true);
    (void)attr_set;
    host::LaunchKernel(dim3(kSplit, prm.num_kv_heads, prm.batch), dim3(128), dev, smem)
        .enable_pdl(kUsePDL)
        .enable_cluster(dim3(kSplit, 1, 1))(kernel, prm);
  }

  /// Largest number of co-resident clusters of the sliding kernel for split 16 / 8 / 4 (device property).
  static int64_t sliding_max_clusters(int64_t split) {
    if (split == 16) {
      auto k = sliding_kernel<16, 3, false>;
      set_smem(k, slide_smem<3>(), true);
      return max_clusters(k, 16, slide_smem<3>());
    }
    auto k = split == 8 ? sliding_kernel<8, 2, false> : sliding_kernel<4, 2, false>;
    set_smem(k, slide_smem<2>(), false);
    return max_clusters(k, static_cast<int>(split), slide_smem<2>());
  }

  static void run(
      const tvm::ffi::TensorView q,             // [T, HQ, 64] E4M3
      const tvm::ffi::TensorView k_cache,       // [slots, HKV * 64] E4M3
      const tvm::ffi::TensorView v_cache,       // [slots, HKV * 64] E4M3
      const tvm::ffi::TensorView page_table,    // [B, W] int32
      const tvm::ffi::TensorView cache_seqlens, // [B] int32
      const tvm::ffi::TensorView out,           // [T, HQ, 64] bf16
      const tvm::ffi::TensorView o_part,        // [slots, HKV, 64, 64] fp32
      const tvm::ffi::TensorView lse_part,      // [slots, HKV, 64] fp32
      const tvm::ffi::TensorView req_slots,     // [>= B] int32
      int64_t page_size,
      int64_t window,     // < 0: full attention; else a query at p sees keys [p - window, p]
      int64_t split,      // sliding: cluster size 16 / 8 / 4; full: number of split slots
      int64_t min_chunk,
      double softmax_scale_log2,
      double v_scale) {
    using namespace host;
    auto T = SymbolicSize{"num_tokens"};
    auto HQ = SymbolicSize{"num_q_heads"};
    auto D = SymbolicSize{"head_dim"};
    auto S = SymbolicSize{"num_slots"};
    auto DKV = SymbolicSize{"kv_row"};
    auto SK = SymbolicSize{"k_stride"};
    auto SV = SymbolicSize{"v_stride"};
    auto B = SymbolicSize{"batch"};
    auto W = SymbolicSize{"pt_width"};
    auto SP = SymbolicSize{"pt_stride"};
    auto Y = SymbolicSize{"part_slots"};
    auto HKVs = SymbolicSize{"num_kv_heads"};
    auto R = SymbolicSize{"rows"};
    auto device = SymbolicDevice{};
    D.set_value(kHeadDim);
    R.set_value(64);
    device.set_options<kDLCUDA>();
    TensorMatcher({T, HQ, D}).with_dtype<fp8_e4m3_t>().with_device(device).verify(q);
    TensorMatcher({T, HQ, D}).with_dtype<bf16_t>().with_device(device).verify(out);
    TensorMatcher({S, DKV}).with_strides({SK, 1}).with_dtype<fp8_e4m3_t>().with_device(device).verify(k_cache);
    TensorMatcher({S, DKV}).with_strides({SV, 1}).with_dtype<fp8_e4m3_t>().with_device(device).verify(v_cache);
    TensorMatcher({B, W}).with_strides({SP, 1}).with_dtype<int32_t>().with_device(device).verify(page_table);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(cache_seqlens);
    TensorMatcher({Y, HKVs, R, D}).with_dtype<fp32_t>().with_device(device).verify(o_part);
    TensorMatcher({Y, HKVs, R}).with_dtype<fp32_t>().with_device(device).verify(lse_part);
    auto NB = SymbolicSize{"max_batch"};
    TensorMatcher({NB}).with_dtype<int32_t>().with_device(device).verify(req_slots);

    const int batch = static_cast<int>(B.unwrap());
    const int num_q_heads = static_cast<int>(HQ.unwrap());
    const int num_kv_heads = static_cast<int>(HKVs.unwrap());
    RuntimeCheck(num_q_heads == kGroup * num_kv_heads, "verify attention: needs 8 query heads per KV head");
    RuntimeCheck(T.unwrap() == batch * kQLen, "verify attention: needs 8 query tokens per request");
    RuntimeCheck(DKV.unwrap() == num_kv_heads * kHeadDim && SK.unwrap() == SV.unwrap(), "verify attention: cache rows");
    RuntimeCheck(page_size > 0 && (page_size & (page_size - 1)) == 0, "verify attention: page size not a power of 2");
    if (batch == 0) return;
    int page_shift = 0;
    while ((int64_t{1} << page_shift) < page_size) ++page_shift;

    const auto dev = device.unwrap();
    Params prm{};
    prm.q = static_cast<const uint8_t*>(q.data_ptr());
    prm.k_cache = static_cast<const uint8_t*>(k_cache.data_ptr());
    prm.v_cache = static_cast<const uint8_t*>(v_cache.data_ptr());
    prm.page_table = static_cast<const int32_t*>(page_table.data_ptr());
    prm.cache_seqlens = static_cast<const int32_t*>(cache_seqlens.data_ptr());
    prm.out = static_cast<__nv_bfloat16*>(out.data_ptr());
    prm.o_part = static_cast<float*>(o_part.data_ptr());
    prm.lse_part = static_cast<float*>(lse_part.data_ptr());
    prm.req_slots = static_cast<int32_t*>(req_slots.data_ptr());
    prm.row_bytes = SK.unwrap();
    prm.pt_stride = static_cast<int>(SP.unwrap());
    prm.batch = batch;
    prm.num_q_heads = num_q_heads;
    prm.num_kv_heads = num_kv_heads;
    prm.page_shift = page_shift;
    prm.window = static_cast<int>(window);
    prm.min_chunk = static_cast<int>(min_chunk);
    prm.scale_log2 = static_cast<float>(softmax_scale_log2);
    prm.v_scale = static_cast<float>(v_scale);
    const bool paged = page_shift > 0;

    if (window >= 0) {
      RuntimeCheck(split == 16 || split == 8 || split == 4, "verify attention: sliding split must be 16, 8 or 4");
      auto go = [&](auto paged_c) {
        constexpr bool kP = decltype(paged_c)::value;
        if (split == 16) launch_sliding<16, 3, kP>(prm, dev);
        else if (split == 8) launch_sliding<8, 2, kP>(prm, dev);
        else launch_sliding<4, 2, kP>(prm, dev);
      };
      paged ? go(std::true_type{}) : go(std::false_type{});
      return;
    }
    const int slots = static_cast<int>(split);
    RuntimeCheck(slots > batch && slots <= Y.unwrap() && slots < 65536 && batch <= NB.unwrap(),
                 "verify attention: split slots must exceed the batch");
    const bool lockstep = num_kv_heads % 2 == 0;
    auto go = [&](auto lock_c, auto paged_c) {
      auto kernel = full_kernel<decltype(lock_c)::value, decltype(paged_c)::value>;
      static const bool attr_set = (set_smem(kernel, kFullSmem, false), true);
      (void)attr_set;
      LaunchKernel launch(dim3(num_kv_heads, slots), dim3(128), dev, kFullSmem);
      launch.enable_pdl(kUsePDL);
      if (decltype(lock_c)::value) launch.enable_cluster(dim3(2, 1, 1));
      launch(kernel, prm);
    };
    if (lockstep) paged ? go(std::true_type{}, std::true_type{}) : go(std::true_type{}, std::false_type{});
    else paged ? go(std::false_type{}, std::true_type{}) : go(std::false_type{}, std::false_type{});
    // combine: about slots / batch splits per request; four in flight per 16-lane group
    int groups = 2;
    while (groups < kCombineMaxGroups && 4 * groups < (slots + batch - 1) / batch) groups *= 2;
    LaunchKernel(dim3(batch * kQLen, num_q_heads), dim3(16 * groups), dev).enable_pdl(kUsePDL)(combine_kernel, prm);
  }
};

}  // namespace sglang::verify_attention
