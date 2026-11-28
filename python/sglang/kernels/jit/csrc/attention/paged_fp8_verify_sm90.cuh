#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace sglang {

// Paged FP8 attention for speculative verify / decode blocks on Hopper (sm_90a): q_len <= 64 / kGroup
// query tokens per request, causal (bottom-right aligned), head_dim 64, FP8 E4M3 KV with unit scales.
// A CTA owns a pair of KV heads (one 128-byte K row and V row per key), one persistent CTA per SM.
//
// Arithmetic equals or exceeds FA3's FP8 path: S = Q.K in e4m3 with fp32 accumulation, fp32 softmax
// (ex2.approx), O += P(f16) . V(f16) with fp32 accumulation (V e4m3 -> f16 is exact; FA3 rounds P to
// e4m3); split partials (unnormalized O, rowmax, l) are merged in fp32 by a second kernel.
//
// Warpgroup 0 is the producer (page-table lookups, cp.async K/V gathers into a kStages ring);
// warpgroups 1-4 are consumers, one per (KV head of the pair, tile parity), 64 query rows each.
//
// The keys of all requests are concatenated and cut into gridDim.x equal chunks (multiples of 64);
// a chunk may span several requests. A consumer's partial of a segment goes to slot
// (chunk + request, parity), unique because segments are ordered as chunks are.

namespace paged_fp8_verify {

constexpr int kHeadDim = 64;
constexpr int kTile = 64;  // keys per pipeline stage
constexpr int kStages = 8;
constexpr int kParities = 2;  // consumer warpgroups per KV head, taking alternate tiles
constexpr int kConsumers = 2 * kParities;
constexpr int kThreads = 128 * (1 + kConsumers);
// Register split: the launch gives every thread 65536 / kThreads (rounded down to 8); the producer
// needs few, so the consumer warpgroups take the rest.
constexpr int kProducerRegs = 24;
constexpr int kConsumerRegs = ((65536 / kThreads / 8 * 8) * kThreads - 128 * kProducerRegs) / (128 * kConsumers) / 8 * 8;
constexpr int kRows = 128;  // query rows per CTA: 2 KV heads x 64
constexpr int kMaxBatch = 1024;
constexpr float kLog2e = 1.4426950408889634f;

// Shared memory layout (byte offsets from a 1024-aligned base).
constexpr int kOffQ = 0;  // per parity: [64 rows][128 B] e4m3, both heads of the pair, SW128
constexpr int kOffVh = kOffQ + 8192 * kParities;  // per consumer, 2 buffers: [64 keys][64 dims] f16, SW128
constexpr int kOffStage = kOffVh + 16384 * kConsumers;
constexpr int kStK = 0;  // [64 keys][128 B] e4m3, SW128 K-major
constexpr int kStVr = 8192;  // [64 keys][128 B] e4m3, same swizzle
constexpr int kStageBytes = 16384;
constexpr int kOffCu = kOffStage + kStages * kStageBytes;
// Page indices are fetched kIdxAhead tiles before their gathers; kIdxRing > kIdxAhead tiles are live.
constexpr int kIdxAhead = kStages - 1;
constexpr int kIdxRing = 8;
static_assert(kIdxRing > kIdxAhead, "page-index ring too small");
constexpr int kOffIdx = kOffCu + 2 * (kMaxBatch + 1) * 4 + 8;  // after cu and cu_q, 16-byte aligned
constexpr int kOffXml = kOffIdx + kIdxRing * kTile * 4;  // per consumer: [64 rows] float2 of a partial
constexpr int kOffBar = kOffXml + kConsumers * 64 * 8;
constexpr int kSmemUsed = kOffBar + 2 * kStages * 8;
constexpr int kSmemBytes = kSmemUsed + 1024;  // slack for the manual 1024 B alignment

struct Params {
  const uint8_t* __restrict__ q;  // [num_tokens, num_q_heads, 64] e4m3
  const uint8_t* __restrict__ k_cache;  // [num_slots, num_kv_heads, 64] e4m3
  const uint8_t* __restrict__ v_cache;
  const int32_t* __restrict__ page_table;  // [batch, page_table_stride]
  const int32_t* __restrict__ cache_seqlens;  // [batch]
  const int32_t* __restrict__ cu_seqlens_q;  // [batch + 1]
  bf16_t* __restrict__ out;  // [num_tokens, num_q_heads, 64]
  float* __restrict__ part_o;  // [(grid + batch) * 2 * num_pairs, 128, 64]
  float2* __restrict__ part_ml;  // [(grid + batch) * 2 * num_pairs, 128]: (rowmax * scale_log2, l)
  int64_t page_table_stride;
  int64_t q_token_stride;  // bytes
  int64_t kv_token_stride;  // bytes
  int32_t batch;
  int32_t num_q_heads;
  int32_t num_pairs;
  int32_t page_shift;  // log2(page_size)
  float scale_log2;  // softmax_scale * log2(e)
};

// ------------------------------------------------------------------ PTX helpers
SGL_DEVICE uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
SGL_DEVICE void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
// 16-byte copy, or 16 zero bytes when `fill_zero` (no global read).
SGL_DEVICE void cp_async16_zfill(uint32_t dst, const void* src, bool fill_zero) {
  const uint32_t src_size = fill_zero ? 0 : 16;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_size) : "memory");
}
SGL_DEVICE void bulk_store(void* dst, uint32_t src, uint32_t bytes) {
  asm volatile(
      "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n"
      "cp.async.bulk.commit_group;\n" ::"l"(dst),
      "r"(src),
      "r"(bytes)
      : "memory");
}
// Arrive on the mbarrier once all of this thread's earlier cp.async copies have landed.
SGL_DEVICE void cp_async_mbar_arrive(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory");
}
SGL_DEVICE void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src) : "memory");
}
template <int N>
SGL_DEVICE void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
SGL_DEVICE void mbar_init(uint32_t a, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(a), "r"(cnt) : "memory");
}
SGL_DEVICE void mbar_arrive(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(a) : "memory");
}
SGL_DEVICE void mbar_wait(uint32_t a, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@P1 bra DONE_%=;\n"
      "bra WAIT_%=;\n"
      "DONE_%=:\n"
      "}\n" ::"r"(a),
      "r"(parity)
      : "memory");
}
SGL_DEVICE void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
SGL_DEVICE void named_bar(int id, int n) {
  asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}
template <int N>
SGL_DEVICE void setmaxnreg_inc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(N));
}
template <int N>
SGL_DEVICE void setmaxnreg_dec() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(N));
}
SGL_DEVICE uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
SGL_DEVICE void sts128(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

// Two e4m3 (low byte -> low half) to f16x2; exact.
SGL_DEVICE uint32_t e4m3x2_to_f16x2(uint32_t v) {
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(static_cast<unsigned short>(v & 0xFFFFu)));
  return r;
}
SGL_DEVICE uint4 cvt16_lo(uint4 x) {  // bytes 0..7 -> 8 f16
  return make_uint4(e4m3x2_to_f16x2(x.x), e4m3x2_to_f16x2(x.x >> 16), e4m3x2_to_f16x2(x.y), e4m3x2_to_f16x2(x.y >> 16));
}
SGL_DEVICE uint4 cvt16_hi(uint4 x) {  // bytes 8..15 -> 8 f16
  return make_uint4(e4m3x2_to_f16x2(x.z), e4m3x2_to_f16x2(x.z >> 16), e4m3x2_to_f16x2(x.w), e4m3x2_to_f16x2(x.w >> 16));
}
SGL_DEVICE uint32_t pack_f16x2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}

// wgmma shared-memory descriptor: 128B swizzle, SBO = 1024 B (8 rows x 128 B).
SGL_DEVICE uint64_t make_desc(uint32_t saddr) {
  uint64_t d = 0;
  d |= static_cast<uint64_t>((saddr & 0x3FFFFu) >> 4);
  d |= static_cast<uint64_t>(1) << 16;
  d |= static_cast<uint64_t>(1024 >> 4) << 32;
  d |= static_cast<uint64_t>(1) << 62;
  return d;
}
SGL_DEVICE void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
SGL_DEVICE void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N>
SGL_DEVICE void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
template <int N>
SGL_DEVICE void reg_fence(float (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i)
    asm volatile("" : "+f"(r[i])::"memory");
}

// D[64x64] (+)= A[64x32] e4m3 (smem, K-major) * B[32x64] e4m3 (smem, K-major), fp32 accumulation.
SGL_DEVICE void wgmma_qk(float (&d)[32], uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(scale_d));
}

// D[64x64] += A[64x16] f16 (registers) * B[16x64] f16 (smem, MN-major), fp32 accumulation.
SGL_DEVICE void wgmma_pv(float (&d)[32], const uint32_t* a, uint64_t db) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1, 1;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}

// ------------------------------------------------------------------ work split
/// \brief Inclusive prefix sums of the KV lengths into `cu[0..batch]` (cu[0] = 0); run by one warp.
SGL_DEVICE void scan_lengths(const int32_t* __restrict__ lens, int32_t batch, int32_t* cu, int lane) {
  int32_t carry = 0;
  if (lane == 0) cu[0] = 0;
  for (int32_t base = 0; base < batch; base += 32) {
    const int32_t i = base + lane;
    int32_t x = i < batch ? max(lens[i], 0) : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int32_t y = __shfl_up_sync(0xffffffffu, x, o);
      if (lane >= o) x += y;
    }
    if (i < batch) cu[i + 1] = carry + x;
    carry += __shfl_sync(0xffffffffu, x, 31);
  }
}

/// \brief Keys per chunk: an even share of all keys, rounded up to whole tiles.
SGL_DEVICE int32_t chunk_size(int32_t total, int32_t num_chunks) {
  const int32_t per = (total + num_chunks - 1) / num_chunks;
  return (per + kTile - 1) / kTile * kTile;
}

/// Walks the tiles of one chunk: request `b`, keys [kb, kb + 64) clipped to [.., end) (request-local).
struct TileCursor {
  int32_t b, kb, end;
  int32_t f1;  // flat end of the chunk

  SGL_DEVICE void init(const int32_t* cu, int32_t batch, int32_t f0, int32_t f1_) {
    f1 = f1_;
    b = 0;
    while (b < batch && cu[b + 1] <= f0)
      ++b;
    if (b < batch && f0 < f1) {
      kb = f0 - cu[b];
      end = min(f1, cu[b + 1]) - cu[b];
    } else {
      b = batch;
    }
  }
  SGL_DEVICE bool valid(int32_t batch) const {
    return b < batch;
  }
  SGL_DEVICE bool last_of_segment() const {
    return kb + kTile >= end;
  }
  SGL_DEVICE void advance(const int32_t* cu, int32_t batch) {
    kb += kTile;
    if (kb < end) return;
    ++b;
    while (b < batch && cu[b + 1] == cu[b])
      ++b;
    if (b < batch && cu[b] < f1) {
      kb = 0;
      end = min(f1, cu[b + 1]) - cu[b];
    } else {
      b = batch;
    }
  }
};

// ------------------------------------------------------------------ split kernel
template <int kGroup, bool kUsePDL>
__global__ void __launch_bounds__(kThreads, 1) paged_fp8_verify_split_kernel(const Params p) {
  static_assert(kGroup >= 1 && kGroup <= 64 && (64 % kGroup) == 0, "64 query rows per KV head");
  constexpr int kMaxQ = 64 / kGroup;
  extern __shared__ uint8_t smem_raw[];
  // Offsetting smem_raw (not a cast through uintptr_t) keeps shared-memory loads off the generic path.
  uint8_t* sm = smem_raw + (-smem_u32(smem_raw) & 1023u);
  const uint32_t sbase = smem_u32(sm);
  const uint32_t full_bar = sbase + kOffBar;
  const uint32_t empty_bar = sbase + kOffBar + kStages * 8;
  int32_t* cu = reinterpret_cast<int32_t*>(sm + kOffCu);
  int32_t* cu_q = cu + kMaxBatch + 1;

  // The merge kernel may become resident early; it waits for this grid's completion.
  device::PDLTriggerSecondary<kUsePDL>();
  const int tid = threadIdx.x;
  const int wg = tid >> 7;
  const int pair = blockIdx.y;
  const int32_t chunk_id = blockIdx.x;
  const int32_t batch = p.batch;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
      mbar_init(full_bar + s * 8, 128);  // one cp.async arrival per producer thread
      mbar_init(empty_bar + s * 8, 8);  // lane 0 of each warp of the tile's two consumer warpgroups
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  device::PDLWaitPrimary<kUsePDL>();
  if (tid < 32) scan_lengths(p.cache_seqlens, batch, cu, tid);
  for (int i = tid; i <= batch; i += kThreads)
    cu_q[i] = p.cu_seqlens_q[i];
  __syncthreads();

  const int32_t total = cu[batch];
  if (total == 0) return;
  const int32_t chunk = chunk_size(total, gridDim.x);
  const int32_t f0 = min(chunk_id * chunk, total);
  const int32_t f1 = min(f0 + chunk, total);
  if (f0 >= f1) return;

  if (wg == 0) {
    // ============================== producer ==============================
    setmaxnreg_dec<kProducerRegs>();
    // Gathers K and V rows with cp.async; their completion arrives on the stage's full barrier.
    const int t = tid;
    const int c = t & 7, rg = t >> 3;  // 16-byte column, row group (16 rows per pass)
    const int32_t page_mask = (1 << p.page_shift) - 1;
    const uint8_t* kbase = p.k_cache + pair * 128 + c * 16;
    const uint8_t* vbase = p.v_cache + pair * 128 + c * 16;
    int32_t* idx_ring = reinterpret_cast<int32_t*>(sm + kOffIdx);

    auto fetch_idx = [&](int m, const TileCursor& ci) {
      const int32_t n = ci.kb + t;
      if (t < kTile && n < ci.end) {
        cp_async4(smem_u32(idx_ring + (m % kIdxRing) * kTile + t),
                  p.page_table + ci.b * p.page_table_stride + (n >> p.page_shift));
      }
    };
    auto issue = [&](int i, const TileCursor& cur) {
      const uint32_t stg = sbase + kOffStage + (i % kStages) * kStageBytes;
      const int32_t* idx = idx_ring + (i % kIdxRing) * kTile;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int key = rg + 16 * it;
        const int32_t n = cur.kb + key;
        const uint32_t off = key * 128 + ((c ^ (key & 7)) << 4);
        // Rows past the segment are zero-filled, so they add exactly 0 to O.
        const bool in = n < cur.end;
        const int64_t slot = in ? (static_cast<int64_t>(idx[key]) << p.page_shift) + (n & page_mask) : 0;
        cp_async16_zfill(stg + kStK + off, kbase + slot * p.kv_token_stride, !in);
        cp_async16_zfill(stg + kStVr + off, vbase + slot * p.kv_token_stride, !in);
      }
    };

    TileCursor cur, ci;  // next tile to gather, next tile whose page indices to fetch
    cur.init(cu, batch, f0, f1);
    ci = cur;
    int fetched = 0;
    for (; fetched < kIdxAhead && ci.valid(batch); ++fetched) {
      fetch_idx(fetched, ci);
      ci.advance(cu, batch);
    }
    cp_async_commit();
    // wait_group below only bounds the newest groups; the first tiles' indices need a full wait.
    cp_async_wait<0>();
#pragma unroll 1
    for (int i = 0; cur.valid(batch); ++i) {
      const int s = i % kStages;
      if (i >= kStages) mbar_wait(empty_bar + s * 8, ((i / kStages) - 1) & 1);
      // Tile i >= kIdxAhead got its page indices in the cp.async group of tile i - kIdxAhead.
      cp_async_wait<kIdxAhead - 1>();
      named_bar(1, 128);
      issue(i, cur);
      cur.advance(cu, batch);
      if (ci.valid(batch)) {
        fetch_idx(fetched++, ci);
        ci.advance(cu, batch);
      }
      cp_async_commit();
      cp_async_mbar_arrive(full_bar + s * 8);
    }
    cp_async_wait<0>();
  } else {
    // ============================== consumers ==============================
    setmaxnreg_inc<kConsumerRegs>();
    const int h = (wg - 1) & 1;  // KV head within the pair
    const int par = (wg - 1) >> 1;  // this warpgroup computes the tiles t with t % kParities == par
    const int bar_id = 2 + (wg - 1);
    const int lt = tid & 127;
    const int w = lt >> 5, ln = lt & 31;
    const int kv_head = pair * 2 + h;

    // Rows of the two accumulator rows this thread holds: r0 = 16 w + ln / 4, r1 = r0 + 8.
    const int r0 = w * 16 + (ln >> 2), r1 = r0 + 8;
    const int j0 = r0 / kGroup, j1 = r1 / kGroup;
    const uint32_t q_smem = sbase + kOffQ + par * 8192;
    const uint32_t vh_smem = sbase + kOffVh + (wg - 1) * 16384;

    // Under load a global access here waits behind the producer's gathers, so Q comes by cp.async
    // (the caller waits) and the next segment's Q is prefetched during this one.
    int32_t q_b = -1;
    auto load_q = [&](int32_t b) {
      const int32_t q0 = cu_q[b], n = min(cu_q[b + 1] - q0, kMaxQ);
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int id = lt + 128 * it;
        const int r = id >> 2, part = id & 3;
        const int j = r / kGroup, g = r % kGroup;
        cp_async16_zfill(
            q_smem + r * 128 + (((h * 4 + part) ^ (r & 7)) << 4),
            p.q + (j < n ? q0 + j : 0) * p.q_token_stride + (kv_head * kGroup + g) * kHeadDim + part * 16,
            j >= n);
      }
      cp_async_commit();
      q_b = b;
    };
    // V of this head, e4m3 -> f16 (exact) into the MN-major tile the PV wgmma reads.
    const int ck = lt >> 1, chalf = lt & 1, csw = ck & 7;
    auto convert_v = [&](uint32_t stg, uint32_t vh) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int q = chalf * 2 + qq;
        const uint4 x = lds128(stg + kStVr + ck * 128 + (((h * 4 + q) ^ csw) << 4));
        sts128(vh + ck * 128 + (((2 * q) ^ csw) << 4), cvt16_lo(x));
        sts128(vh + ck * 128 + (((2 * q + 1) ^ csw) << 4), cvt16_hi(x));
      }
    };

    TileCursor cur;
    cur.init(cu, batch, f0, f1);
    int32_t len = 0, qlen = 0;
    auto start_segment = [&]() {
      len = cu[cur.b + 1] - cu[cur.b];
      qlen = min(cu_q[cur.b + 1] - cu_q[cur.b], kMaxQ);
      if (q_b != cur.b) load_q(cur.b);
      cp_async_wait<0>();
      fence_proxy_async();
      // The previous partial's bulk copies have read the V buffers that the next tile overwrites.
      if (lt == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      named_bar(bar_id, 128);
    };
    start_segment();

    float o[32];
#pragma unroll
    for (int i = 0; i < 32; ++i)
      o[i] = 0.f;
    float sc[32];
#pragma unroll
    for (int i = 0; i < 32; ++i)
      sc[i] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    const float C = p.scale_log2;
    const uint64_t dq0 = make_desc(q_smem + h * 64), dq1 = make_desc(q_smem + h * 64 + 32);

#pragma unroll 1
    for (int t = 0, mine = 0; cur.valid(batch); ++t) {
      if (t % kParities == par) {
        const int s = t % kStages;
        const uint32_t stg = sbase + kOffStage + s * kStageBytes;
        const uint32_t vh = vh_smem + (mine & 1) * 8192;
        ++mine;
        mbar_wait(full_bar + s * 8, (t / kStages) & 1);

        reg_fence(sc);
        wg_fence();
        wgmma_qk(sc, dq0, make_desc(stg + kStK + h * 64), 0);
        wgmma_qk(sc, dq1, make_desc(stg + kStK + h * 64 + 32), 1);
        wg_commit();
        convert_v(stg, vh);
        fence_proxy_async();
        wg_wait<0>();
        reg_fence(sc);
        named_bar(bar_id, 128);  // V converted by the whole warpgroup; K, raw V and Q no longer read
        if (ln == 0) mbar_arrive(empty_bar + s * 8);

        // Mask keys past the segment and, causally, keys after each row's own position.
        const int32_t kb = cur.kb;
        const int32_t qpos0 = len - qlen;  // position of the block's first token
        if (kb + kTile > cur.end || kb + kTile - 1 > qpos0) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int32_t n = kb + i * 8 + (ln & 3) * 2 + e;
              const bool in = n < cur.end;
              if (!(in && n <= qpos0 + j0)) sc[i * 4 + e] = -INFINITY;
              if (!(in && n <= qpos0 + j1)) sc[i * 4 + 2 + e] = -INFINITY;
            }
          }
        }

        float mx0 = fmaxf(sc[0], sc[1]), mx1 = fmaxf(sc[2], sc[3]);
#pragma unroll
        for (int i = 1; i < 8; ++i) {
          mx0 = fmaxf(mx0, fmaxf(sc[i * 4], sc[i * 4 + 1]));
          mx1 = fmaxf(mx1, fmaxf(sc[i * 4 + 2], sc[i * 4 + 3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float ms0 = (mn0 == -INFINITY) ? 0.f : mn0 * C;
        const float ms1 = (mn1 == -INFINITY) ? 0.f : mn1 * C;
        const float a0 = exp2f(fmaf(m0, C, -ms0));
        const float a1 = exp2f(fmaf(m1, C, -ms1));
        m0 = mn0;
        m1 = mn1;

        uint32_t pa[16];
        float rs0 = 0.f, rs1 = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float p0 = exp2f(fmaf(sc[i * 4 + 0], C, -ms0));
          const float p1 = exp2f(fmaf(sc[i * 4 + 1], C, -ms0));
          const float p2 = exp2f(fmaf(sc[i * 4 + 2], C, -ms1));
          const float p3 = exp2f(fmaf(sc[i * 4 + 3], C, -ms1));
          rs0 += p0 + p1;
          rs1 += p2 + p3;
          pa[(i >> 1) * 4 + (i & 1) * 2 + 0] = pack_f16x2(p0, p1);
          pa[(i >> 1) * 4 + (i & 1) * 2 + 1] = pack_f16x2(p2, p3);
        }
        l0 = fmaf(l0, a0, rs0);
        l1 = fmaf(l1, a1, rs1);
        // a0 == a1 == 1 exactly when no row max moved; skipping the multiply then changes nothing.
        if (__any_sync(0xffffffffu, a0 != 1.f || a1 != 1.f)) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            o[i * 4 + 0] *= a0;
            o[i * 4 + 1] *= a0;
            o[i * 4 + 2] *= a1;
            o[i * 4 + 3] *= a1;
          }
        }

        reg_fence(o);
        wg_fence();
#pragma unroll
        for (int k = 0; k < 4; ++k)
          wgmma_pv(o, pa + 4 * k, make_desc(vh + k * 2048));
        wg_commit();
        wg_wait<0>();
        reg_fence(o);
        if (cur.kb + kParities * kTile >= cur.end) {  // this warpgroup's last tile of the segment
          TileCursor next = cur;
          next.kb = next.end;
          next.advance(cu, batch);
          if (next.valid(batch)) load_q(next.b);
        }
      }

      if (cur.last_of_segment()) {
        // Partial of this (chunk, request): unnormalized O, (rowmax * scale_log2, l).
        float s0 = l0 + __shfl_xor_sync(0xffffffffu, l0, 1);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
        float s1 = l1 + __shfl_xor_sync(0xffffffffu, l1, 1);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        const int64_t row =
            ((static_cast<int64_t>(chunk_id + cur.b) * kParities + par) * p.num_pairs + pair) * kRows + h * 64;
        // Staged in this warpgroup's V buffers and stored by bulk copies: per-thread global stores would
        // queue behind the producer's gathers and stall the other warpgroups' shuffles.
        float* xo = reinterpret_cast<float*>(sm + kOffVh + (wg - 1) * 16384);
        float2* xml = reinterpret_cast<float2*>(sm + kOffXml) + (wg - 1) * 64;
        named_bar(bar_id, 128);  // no wgmma reads the V buffers any more
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int col = i * 8 + (ln & 3) * 2;
          *reinterpret_cast<float2*>(xo + r0 * kHeadDim + col) = make_float2(o[i * 4 + 0], o[i * 4 + 1]);
          *reinterpret_cast<float2*>(xo + r1 * kHeadDim + col) = make_float2(o[i * 4 + 2], o[i * 4 + 3]);
        }
        if ((ln & 3) == 0) {
          xml[r0] = make_float2(m0 == -INFINITY ? -INFINITY : m0 * C, s0);
          xml[r1] = make_float2(m1 == -INFINITY ? -INFINITY : m1 * C, s1);
        }
        fence_proxy_async();
        named_bar(bar_id, 128);
        if (lt == 0) {
          bulk_store(p.part_o + row * kHeadDim, smem_u32(xo), 64 * kHeadDim * 4);
          bulk_store(p.part_ml + row, smem_u32(xml), 64 * 8);
        }
#pragma unroll
        for (int i = 0; i < 32; ++i)
          o[i] = 0.f;
        m0 = m1 = -INFINITY;
        l0 = l1 = 0.f;
      }
      if (cur.last_of_segment()) {
        cur.advance(cu, batch);
        if (cur.valid(batch)) start_segment();
      } else {
        cur.advance(cu, batch);
      }
    }
    if (lt == 0) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
  }
}

// ------------------------------------------------------------------ merge kernel
constexpr int kMergeThreads = 256;

/// \brief Merges each row's split partials in fp32, in a fixed order, and writes the bf16 output if the
/// row is a real query token. One CTA per (request, KV head pair, kMergeRows query rows).
template <int kGroup, int kMergeRows, bool kUsePDL>
__global__ void __launch_bounds__(kMergeThreads) paged_fp8_verify_merge_kernel(const Params p, int32_t num_chunks) {
  constexpr int kMaxQ = 64 / kGroup;
  constexpr int kMergeGroups = kMergeThreads / 16 / kMergeRows;
  static_assert(kMergeGroups >= 2 && kMergeRows * kMergeGroups * 16 == kMergeThreads, "bad merge shape");
  __shared__ int32_t cu[kMaxBatch + 1];
  __shared__ float red_max[kMergeRows][kMergeGroups * 16 / 32];
  __shared__ float4 red_o[kMergeRows][kMergeGroups][16];
  __shared__ float red_l[kMergeRows][kMergeGroups];
  const int tid = threadIdx.x;
  const int rr = tid / (kMergeGroups * 16);  // row within the CTA
  const int rt = tid % (kMergeGroups * 16);  // thread within the row
  const int sg = rt >> 4, d4 = rt & 15;
  const int32_t b = blockIdx.x;
  const int pair = blockIdx.y;
  const int R = blockIdx.z * kMergeRows + rr;  // 0..127: KV head R / 64, row R % 64
  const int j = (R & 63) / kGroup, g = (R & 63) % kGroup;

  const int32_t q0 = p.cu_seqlens_q[b];
  const int32_t qlen = min(p.cu_seqlens_q[b + 1] - q0, kMaxQ);
  if (blockIdx.z * kMergeRows / 64 == (blockIdx.z * kMergeRows + kMergeRows - 1) / 64 &&
      ((blockIdx.z * kMergeRows) & 63) / kGroup >= qlen) {
    return;  // padding rows only
  }
  if (tid < 32) scan_lengths(p.cache_seqlens, p.batch, cu, tid);
  __syncthreads();
  const int32_t start = cu[b], len = cu[b + 1] - cu[b];
  int32_t first = 0, count = 0;  // partial slots first .. first + count - 1
  if (len > 0) {
    const int32_t chunk = chunk_size(cu[p.batch], num_chunks);
    const int32_t c_first = start / chunk, c_last = (start + len - 1) / chunk;
    first = (c_first + b) * kParities;
    count = (c_last - c_first + 1) * kParities;
  }
  auto ml_at = [&](int32_t k) -> const float2* {
    return p.part_ml + (static_cast<int64_t>(first + k) * p.num_pairs + pair) * kRows + R;
  };
  device::PDLWaitPrimary<kUsePDL>();

  float M = -INFINITY;
  for (int32_t k = rt; k < count; k += kMergeGroups * 16)
    M = fmaxf(M, __ldcg(ml_at(k)).x);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
  if ((rt & 31) == 0) red_max[rr][rt >> 5] = M;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < kMergeGroups * 16 / 32; ++w)
    M = fmaxf(M, red_max[rr][w]);

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  float L = 0.f;
  if (M != -INFINITY) {
#pragma unroll 4
    for (int32_t k = sg; k < count; k += kMergeGroups) {
      const float2 ml = __ldcg(ml_at(k));
      const int64_t row = (static_cast<int64_t>(first + k) * p.num_pairs + pair) * kRows + R;
      const float4 v = __ldcg(reinterpret_cast<const float4*>(p.part_o + row * kHeadDim) + d4);
      const float wgt = exp2f(ml.x - M);
      L = fmaf(wgt, ml.y, L);
      acc.x = fmaf(wgt, v.x, acc.x);
      acc.y = fmaf(wgt, v.y, acc.y);
      acc.z = fmaf(wgt, v.z, acc.z);
      acc.w = fmaf(wgt, v.w, acc.w);
    }
  }
  red_o[rr][sg][d4] = acc;
  if (d4 == 0) red_l[rr][sg] = L;
  __syncthreads();
  if (sg != 0 || j >= qlen) return;
  acc = red_o[rr][0][d4];
  L = red_l[rr][0];
#pragma unroll
  for (int k = 1; k < kMergeGroups; ++k) {
    const float4 v = red_o[rr][k][d4];
    acc.x += v.x;
    acc.y += v.y;
    acc.z += v.z;
    acc.w += v.w;
    L += red_l[rr][k];
  }
  // Rows that see no key (empty requests) are zero, as in FA3.
  const float inv = L > 0.f ? 1.f / L : 0.f;
  __nv_bfloat162 lo = __floats2bfloat162_rn(acc.x * inv, acc.y * inv);
  __nv_bfloat162 hi = __floats2bfloat162_rn(acc.z * inv, acc.w * inv);
  uint2 packed;
  packed.x = *reinterpret_cast<uint32_t*>(&lo);
  packed.y = *reinterpret_cast<uint32_t*>(&hi);
  const int head = (pair * 2 + (R >> 6)) * kGroup + g;
  *reinterpret_cast<uint2*>(p.out + (static_cast<int64_t>(q0 + j) * p.num_q_heads + head) * kHeadDim + d4 * 4) =
      packed;
}

}  // namespace paged_fp8_verify

/**
 * \brief Paged FP8 attention of short causal query blocks over a page-table KV cache (SM90).
 *
 * \tparam kGroup   query heads per KV head
 * \tparam kMergeRows  query rows per merge CTA (fewer when each row has many split partials)
 * \tparam kUsePDL  launch with programmatic dependent launch
 * \param q              [num_tokens, num_q_heads, 64] float8_e4m3fn
 * \param k_cache        [num_slots, num_kv_heads, 64] float8_e4m3fn (num_slots = pages x page_size)
 * \param v_cache        same as k_cache
 * \param page_table     [batch, max_pages] int32
 * \param cache_seqlens  [batch] int32, KV length of each request including its query block
 * \param cu_seqlens_q   [batch + 1] int32
 * \param out            [num_tokens, num_q_heads, 64] bfloat16
 * \param workspace      uint8, at least workspace_bytes(grid, batch, num_kv_heads / 2)
 * \param page_shift     log2(page_size)
 * \param softmax_scale  scale of q.k
 * \param num_chunks     split CTAs per KV head pair (normally the SM count)
 */
template <int kGroup, int kMergeRows, bool kUsePDL>
struct PagedFp8VerifyAttention {
  static void
  run(tvm::ffi::TensorView q,
      tvm::ffi::TensorView k_cache,
      tvm::ffi::TensorView v_cache,
      tvm::ffi::TensorView page_table,
      tvm::ffi::TensorView cache_seqlens,
      tvm::ffi::TensorView cu_seqlens_q,
      tvm::ffi::TensorView out,
      tvm::ffi::TensorView workspace,
      int64_t page_shift,
      double softmax_scale,
      int64_t num_chunks) {
    using namespace host;
    using namespace paged_fp8_verify;
    auto T = SymbolicSize{"num_tokens"};
    auto HQ = SymbolicSize{"num_q_heads"};
    auto HKV = SymbolicSize{"num_kv_heads"};
    auto S = SymbolicSize{"num_slots"};
    auto B = SymbolicSize{"batch"};
    auto B1 = SymbolicSize{"batch_plus_one"};
    auto P = SymbolicSize{"max_pages"};
    auto PS = SymbolicSize{"page_table_stride"};
    auto KS = SymbolicSize{"kv_token_stride"};
    auto W = SymbolicSize{"workspace_bytes"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({T, HQ, kHeadDim}).with_dtype<fp8_e4m3_t>().with_device<kDLCUDA>(device).verify(q);
    TensorMatcher({S, HKV, kHeadDim})
        .with_strides({KS, kHeadDim, 1})
        .with_dtype<fp8_e4m3_t>()
        .with_device<kDLCUDA>(device)
        .ensure_alignment(16)
        .verify(k_cache)
        .verify(v_cache);
    TensorMatcher({B, P}).with_strides({PS, 1}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(page_table);
    TensorMatcher({B}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(cache_seqlens);
    TensorMatcher({B1}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(cu_seqlens_q);
    TensorMatcher({T, HQ, kHeadDim}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(out);
    TensorMatcher({W}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(workspace);

    const int64_t batch = B.unwrap();
    const int64_t hq = HQ.unwrap(), hkv = HKV.unwrap();
    CHECK_HOST(B1.unwrap() == batch + 1) << "cu_seqlens_q must have batch + 1 entries";
    CHECK_HOST(batch >= 1 && batch <= kMaxBatch) << "batch must be in [1, " << kMaxBatch << "], got " << batch;
    CHECK_HOST(hkv % 2 == 0) << "num_kv_heads must be even, got " << hkv;
    CHECK_HOST(hq == hkv * kGroup) << "num_q_heads must be " << kGroup << " x num_kv_heads";
    CHECK_HOST(page_shift >= 0 && page_shift < 16) << "bad page_shift " << page_shift;
    CHECK_HOST(num_chunks >= 1) << "num_chunks must be positive";
    const int64_t num_pairs = hkv / 2;
    const int64_t slots = (num_chunks + batch) * kParities * num_pairs * kRows;
    const int64_t need = slots * kHeadDim * 4 + slots * 8;
    CHECK_HOST(W.unwrap() >= need) << "workspace too small: " << W.unwrap() << " < " << need;

    Params params{};
    params.q = static_cast<const uint8_t*>(q.data_ptr());
    params.k_cache = static_cast<const uint8_t*>(k_cache.data_ptr());
    params.v_cache = static_cast<const uint8_t*>(v_cache.data_ptr());
    params.page_table = static_cast<const int32_t*>(page_table.data_ptr());
    params.cache_seqlens = static_cast<const int32_t*>(cache_seqlens.data_ptr());
    params.cu_seqlens_q = static_cast<const int32_t*>(cu_seqlens_q.data_ptr());
    params.out = static_cast<bf16_t*>(out.data_ptr());
    params.part_o = static_cast<float*>(workspace.data_ptr());
    params.part_ml = reinterpret_cast<float2*>(static_cast<uint8_t*>(workspace.data_ptr()) + slots * kHeadDim * 4);
    params.page_table_stride = PS.unwrap();
    params.q_token_stride = hq * kHeadDim;
    params.kv_token_stride = KS.unwrap();
    params.batch = static_cast<int32_t>(batch);
    params.num_q_heads = static_cast<int32_t>(hq);
    params.num_pairs = static_cast<int32_t>(num_pairs);
    params.page_shift = static_cast<int32_t>(page_shift);
    params.scale_log2 = static_cast<float>(softmax_scale) * kLog2e;

    const DLDevice dev = device.unwrap();
    constexpr auto split = paged_fp8_verify_split_kernel<kGroup, kUsePDL>;
    static const bool attr_set = [] {
      host::RuntimeDeviceCheck(cudaFuncSetAttribute(split, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
      return true;
    }();
    (void)attr_set;
    const dim3 grid(static_cast<uint32_t>(num_chunks), static_cast<uint32_t>(num_pairs));
    LaunchKernel(grid, kThreads, dev, kSmemBytes).enable_pdl(kUsePDL)(split, params);
    const dim3 mgrid(static_cast<uint32_t>(batch), static_cast<uint32_t>(num_pairs), kRows / kMergeRows);
    LaunchKernel(mgrid, kMergeThreads, dev)
        .enable_pdl(kUsePDL)(
            paged_fp8_verify_merge_kernel<kGroup, kMergeRows, kUsePDL>, params, static_cast<int32_t>(num_chunks));
  }
};

}  // namespace sglang
