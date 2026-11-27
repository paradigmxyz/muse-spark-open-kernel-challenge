// Grouped-query attention of a speculative verify block over the paged FP8 KV cache as one flat kernel: 16 query and
// 2 KV heads of 64 on this GPU, 8 tokens per request, page size 1. Each CTA takes a share of the keys, equal over all
// requests on a full layer, per request on a sliding one, and streams it in 64-key tiles: a producer warpgroup issues
// every K / V row copy, one consumer warpgroup per KV head runs QK^T and PV on the tensor cores, and partial results
// are merged with FP32 atomics against a fixed reference. The new K / V rows are already in the cache when this runs,
// stored as for FlashAttention. No CTA waits on another CTA.
//
// Operand types: QK^T on the E4M3 queries and keys, FP32 accumulate; the softmax in FP32 through exp2f; PV on FP16
// operands, FP32 accumulate (P converted FP32 -> FP16, the tile's V converted from its E4M3 bytes to FP16); BF16
// output. FlashAttention 3's forward for an FP8 cache (sgl-attn hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp) runs the
// same steps with P converted to its element type, E4M3, for PV (make_tensor_like<Element>, convert_type_out).
//
// A row's FP32 partial sums from several CTAs are added in FP32 (red.global.add) in arrival order.
//
// Derived from muse_attention_decode.py of https://github.com/vjeux/okc-2026, commit f35a41e.
// Copyright vjeux. Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in
// compliance with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
// Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
// an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
// specific language governing permissions and limitations under the License.
// Modified for SGLang, from an earlier SGLang port of this kernel: only the q_len 8 flat producer build is kept,
// ported to tvm-ffi and load_jit; the QK norm, RoPE, KV store and output norm and gate stay in SGLang's own kernels;
// queries arrive in E4M3 as FlashAttention takes them; the finalize is a second kernel instead of a grid barrier; a
// sliding layer's grid is (splits, requests); a minimum share keeps short jobs on few CTAs; P's offset leaves
// headroom for keys far below the best one. PV on FP16 operands (a widened V tile read as a transposed wgmma B
// operand, row sums from an MMA against ones) follows the OKC_PVW build of an earlier revision of the same file, as
// kept in https://github.com/rohanarun/Auto-research-agent (commit 018b7a1, MIT License, Copyright (c) 2026 Rohan
// Arun).

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <cmath>

namespace sglang {

namespace device::verify_attention {

#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
#define SX(v, o) __shfl_xor_sync(0xffffffffu, v, o)
#define UNROLL _Pragma("unroll")
#define FENCE_ACC(od) _Pragma("unroll") for (int e = 0; e < 32; ++e) reg_fence(od[e]); _Pragma("unroll") for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#define FENCE_P() _Pragma("unroll") for (int e = 0; e < kPRegs; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));

inline constexpr int kBlockTokens = 8,
    kQueryHeads = 16,
    kHeadDim = 64,
    kTile = 64,
    kStages = 4,
    kRowBytes = 128,  // 2 KV heads x 64
    kStageBytes = kTile * kRowBytes,
    kConsumers = 256,
    kProducers = 128,
    kThreads = kConsumers + kProducers,
    kProducerRows = kProducers / 8,  // rows per producer pass
    kProducerPasses = kTile / kProducerRows,
    kWarpLanes = 32,
    kMaxBatch = kWarpLanes,  // warp 0 lays the requests' key ranges end to end, a request per lane
// setmaxnreg split of a CTA's registers: 65536 / (2 CTAs per SM x 384 threads) rounded down to 80 per thread.
    kProducerRegs = 32,
    kConsumerRegs = 104,
// A request boundary costs the CTA that crosses it a new query staging and pipeline refill, worth about this many keys.
    kBoundaryKeys = 600,
    kFinalizeRowsPerCta = kConsumers / 8;
// The best key of a share's first tile gets P = 2^3: keys down to 2^-17 of it are normal FP16 values, and P can grow
// to 2^12 before the offset moves.
inline constexpr float kOffsetHeadroomLog2 = 3.f;
// P's registers per thread and tile (32 FP16 values, two a register), and one KV head's V tile in FP16.
inline constexpr int kPRegs = 16, kVtBytes = 8192;
// Added to every packed P, the probe sets a value's top bit when P has outgrown its offset: an FP16 exponent of 2^12
// or more. P >= 0, so nothing carries between values.
inline constexpr uint32_t kOverflowProbe = 0x14001400u, kOverflowMask = 0x80008000u;

struct Params {
  const uint8_t* q_e4m3;  // [B * 8, 16, 64] e4m3
  const uint8_t* k_e4m3;
  const uint8_t* v_e4m3;
  const int* page_table;
  const int* cache_seqlens;
  float* ws_acc;
  float* ws_sum;
  int batch;
  int max_pages;
  int window;
  int min_share;
  float scale_log2;
};

struct FinalizeParams {
  float* ws_acc;
  float* ws_sum;
  __nv_bfloat16* out;
  int rows;
};

struct Smem {
  uint8_t k[kStages * kStageBytes];
  uint8_t v[kStages * kStageBytes];
  uint64_t full[kStages];   // stage landed: one arrival per producer thread
  uint64_t empty[kStages];  // stage consumed: one arrival per consumer thread
  int cum[kMaxBatch + 1];
  int seq[kMaxBatch];
  int seg[kMaxBatch][4];  // request, first key, end key, cached keys before the block
  int nseg;
  // Per KV head, PV's B operand: the tile's V in FP16 as 64 keys x 64 dims in key order, rows of 128 B with 128 B
  // swizzle, read transposed. PV is over before the next tile's V is widened into it.
  alignas(1024) uint8_t vt[2 * kVtBytes];
  // The block's queries per KV head, 64 rows (8 tokens x 8 heads) x 64 dims, K-major with 64 B swizzle.
  alignas(1024) uint8_t q8s[8192];
};

SGL_DEVICE uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
SGL_DEVICE void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
// 16 zero bytes through the same copy path, no global read.
SGL_DEVICE void cp_async16_zero(uint32_t dst, const void* any_src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
}
SGL_DEVICE void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
SGL_DEVICE void cp_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }
SGL_DEVICE void mbar_fence_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
SGL_DEVICE void mbar_init_n(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
SGL_DEVICE void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
SGL_DEVICE void mbar_wait_full(uint64_t* bar, int parity) {
  asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n"
               ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
// One arrival when all of this thread's earlier copies have landed.
SGL_DEVICE void cp_async_mbar_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
SGL_DEVICE void wgsync(int wg) { asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory"); }
SGL_DEVICE void consumers_sync() { asm volatile("bar.sync 1, %0;\n" ::"n"(kConsumers) : "memory"); }

// Two floats to an FP16 pair, x0 in the low half, round to nearest.
SGL_DEVICE uint32_t fp16x2f(float x0, float x1) {
  const fp16x2_t h = __floats2half2_rn(x0, x1);
  return *reinterpret_cast<const uint32_t*>(&h);
}
// Two E4M3 bytes (the low 16 bits of x) converted to an FP16 pair (cvt.rn.f16x2.e4m3x2), low byte to low half.
SGL_DEVICE uint32_t fp16x2_from_e4m3x2(uint32_t x) {
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(x), __NV_E4M3);
  return static_cast<uint32_t>(h.x) | (static_cast<uint32_t>(h.y) << 16);
}
SGL_DEVICE void red_f32(float* a, float x) {
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(x) : "memory");
}
SGL_DEVICE void red_v4(float* a, float x, float y, float z, float w) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
SGL_DEVICE void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
SGL_DEVICE void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
SGL_DEVICE void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
SGL_DEVICE void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
SGL_DEVICE void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }
// Rows of 128 B with 128 B swizzle (8-row atoms of 1024 bytes).
SGL_DEVICE uint64_t desc_sw128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
#define R32 "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
#define ACC8(d, i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3]), "+f"(d[i + 4]), "+f"(d[i + 5]), "+f"(d[i + 6]), "+f"(d[i + 7])
#define ACC32(d) ACC8(d, 0), ACC8(d, 8), ACC8(d, 16), ACC8(d, 24)
// D[64x64] (+)= A[64x32] * B[64x32]^T, both e4m3 in shared memory.
SGL_DEVICE void wgmma_qk(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      R32 "}, "
      "%32, %33, p, 1, 1;\n}\n"
      : ACC32(d)
      : "l"(da), "l"(db), "r"(scale_d));
}
// D[64x64] += A[64x16] (registers) * B[16x64] (shared memory, 16 key rows of 64 dims: transposed B), both FP16.
SGL_DEVICE void wgmma_pv_fp16(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      R32 "}, "
      "{%32, %33, %34, %35}, %36, 1, 1, 1, 1;\n}\n"
      : ACC32(d)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
// c[16x8] += A[16x16] (this warp's rows of P) * ones, both FP16: every column is the rows' sum over the 16 keys.
SGL_DEVICE void mma_row_sums_fp16(float* c, const uint32_t* a) {
  constexpr uint32_t kOnes = 0x3C003C00u;
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %8}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(kOnes));
}
SGL_DEVICE float quad_max(float v) {
  v = fmaxf(v, SX(v, 1));
  v = fmaxf(v, SX(v, 2));
  return v;
}
SGL_DEVICE float quad_sum(float v) {
  v += SX(v, 1);
  v += SX(v, 2);
  return v;
}

// Copies every K / V row of [start, end) into the stage ring. Rows past the range are zeroed: masked out of the scores,
// but V must stay finite.
SGL_DEVICE void produce_segment(const Params& p, Smem& S, const int b, const int start, const int end) {
  const int tid = threadIdx.x, q = tid - kConsumers;
  const int ch = q & 7, r0 = q >> 3;
  const int ntiles = (end - start + kTile - 1) / kTile;
  const int* ptr = p.page_table + b * p.max_pages;
  const uint32_t pcol = (uint32_t)(ch * 16);
  const uint32_t pso = r0 * kRowBytes + ((ch ^ (r0 & 7)) << 4);
  auto load_pages = [&](int x, int* dst) {
    UNROLL for (int k = 0; k < kProducerPasses; ++k) {
      const int pos = start + x * kTile + r0 + kProducerRows * k;
      // A padding row's table entries can be unmapped (-1): keep its reads inside the cache.
      dst[k] = (x < ntiles && pos < end) ? max(__ldg(ptr + pos), 0) : 0;
    }
  };
  int pg[kProducerPasses];
  load_pages(0, pg);
  for (int x = 0; x < ntiles; ++x) {
    const int st = x % kStages;
    int pgn[kProducerPasses];
    load_pages(x + 1, pgn);  // in flight while this tile's copies issue
    if (x >= kStages) mbar_wait_full(&S.empty[st], ((x / kStages) - 1) & 1);
    const uint32_t kb = smem_u32(S.k + st * kStageBytes), vb = smem_u32(S.v + st * kStageBytes);
    if (start + x * kTile + kTile <= end) {
      UNROLL for (int k = 0; k < kProducerPasses; ++k) {
        const uint32_t off = ((uint32_t)pg[k] * kRowBytes) + pcol;
        cp_async16(kb + pso + k * (kProducerRows * kRowBytes), p.k_e4m3 + off, 16);
        cp_async16(vb + pso + k * (kProducerRows * kRowBytes), p.v_e4m3 + off, 16);
      }
    } else {
      UNROLL for (int k = 0; k < kProducerPasses; ++k) {
        const int r = r0 + kProducerRows * k;
        const int pos = start + x * kTile + r;
        const uint32_t so = r * kRowBytes + ((ch ^ (r & 7)) << 4);
        if (pos < end) {
          const uint32_t off = ((uint32_t)pg[k] * kRowBytes) + pcol;
          cp_async16(kb + so, p.k_e4m3 + off, 16);
          cp_async16(vb + so, p.v_e4m3 + off, 16);
        } else {
          cp_async16_zero(kb + so, p.k_e4m3);
          cp_async16_zero(vb + so, p.v_e4m3);
        }
      }
    }
    cp_async_mbar_arrive(&S.full[st]);
    UNROLL for (int k = 0; k < kProducerPasses; ++k) pg[k] = pgn[k];
  }
  cp_wait_all();
  __syncthreads();  // matches the consumers' end-of-segment barrier
}

// A warpgroup per KV head; a warp holds tokens 2 * wsub, 2 * wsub + 1, a lane (g, tig) query head g of the group and key
// columns 2 * tig, 2 * tig + 1 of each of its 8 n-tiles.
SGL_DEVICE void consume_segment(
    const Params& p, Smem& S, const int b_, const int start_, const int end_, const int seq_) {
  // Lane-0 broadcasts, so ptxas keeps the address math derived from them in uniform registers.
  const int b = UNI(b_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
  const int tid = threadIdx.x, lane = tid & 31, warp = UNI(tid >> 5);
  const int g = lane >> 2, tig = lane & 3;
  const int ntiles = (end - start + kTile - 1) / kTile;

  // The queries, 16 B at a time into the swizzled tile, while the first K / V stages load.
  UNROLL for (int pass = 0; pass < 2; ++pass) {
    const int e = tid + pass * kConsumers;
    const int qh = e >> 8, r = (e >> 2) & 63, c = e & 3;
    cp_async16(smem_u32(S.q8s + qh * 4096 + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)),
               p.q_e4m3 + (b * kBlockTokens + (r >> 3)) * (kQueryHeads * kHeadDim) + (qh * 8 + (r & 7)) * kHeadDim + c * 16, 16);
  }
  cp_commit();
  cp_wait_all();
  fence_proxy_async();

  const int hk = UNI((warp & 7) >> 2);
  const int wsub = UNI(warp & 3);
  float o[8][4];
  UNROLL for (int t = 0; t < 8; ++t)
    UNROLL for (int e = 0; e < 4; ++e) o[t][e] = 0.f;
  float lacc[4] = {0.f, 0.f, 0.f, 0.f};
  // Keys in these bounds are visible to every token of the block: such tiles need no per-element mask.
  const int lo_all = !p.window ? start : max(start, seq + (kBlockTokens - 1) - p.window + 1);
  const int hi_all = UNI(min(end - 1, seq));
  float cr[2] = {0.f, 0.f};  // per-row offsets in log2 units, rows g and g + 8
  const float ssc = p.scale_log2;
  bool first = true;
  float* oz = &o[0][0];
  UNROLL for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
  UNROLL for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);

  // The V tile is widened by its consumers: thread wt of the head's warpgroup takes key wt / 2 and 32 of its 64 dims.
  const int v16_key = (tid & 127) >> 1, v16_half = tid & 1;
  uint32_t pa[kPRegs / 4][4] = {};
  int st_c = 0;
  uint32_t ph_c = 0;
  // Descriptor low words broadcast from lane 0 stay in uniform registers; +st*512 / +2 never carry out of them.
  const uint32_t qlo0 = UNI((uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u);
  const uint32_t klo0 = UNI((uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u);
  const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
  uint8_t* const vtb = S.vt + hk * kVtBytes;
  const uint64_t vdesc = desc_sw128(smem_u32(vtb));
  // The common tiles, no mask, are i in [r_lo, r_lo + r_span], found once: the per-tile test is then one compare.
  uint32_t r_lo = 0x7fffffffu, r_span = 0u;
  {
    const int hi2 = min(end - 1, seq - 1);
    const int a = (lo_all - start + kTile - 1) / kTile;
    const int z = hi2 - (kTile - 1) - start;
    const int bz = z >= 0 ? z / kTile : -1;
    r_lo = UNI(bz >= a ? (uint32_t)a : 0x7fffffffu);
    r_span = UNI(bz >= a ? (uint32_t)(bz - a) : 0u);
  }

#pragma unroll 2
  for (int i = 0; i < ntiles; ++i) {
    // Tile i landed. The two warpgroups meet only at tile 0.
    mbar_wait_full(&S.full[st_c], ph_c);
    if (i == 0) consumers_sync();
    const int st = st_c;

    float s[32];
    wgmma_fence();
    const uint32_t kl = klo0 + (uint32_t)(st * (kStageBytes >> 4));
    const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
    const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
    const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
    wgmma_qk(s, qdesc0, kd, 0);
    wgmma_qk(s, qd2, kd2, 1);
    wgmma_commit();
    // Keeps the P registers and accumulators settled across the widening below.
    wgmma_wait<1>();
    FENCE_P()
    float* od0 = &o[0][0];
    FENCE_ACC(od0)

    // 16 E4M3 bytes of the cached V row at a time to 16 FP16 values; the row keeps the stage's swizzle.
    const uint8_t* src = S.v + st * kStageBytes + v16_key * kRowBytes;
    uint8_t* dst = vtb + v16_key * 128;
    UNROLL for (int u = 0; u < 2; ++u) {
      const int c = 2 * v16_half + u;
      const uint4 e8 = *reinterpret_cast<const uint4*>(src + (((4 * hk + c) ^ (v16_key & 7)) << 4));
      *reinterpret_cast<uint4*>(dst + (((2 * c) ^ (v16_key & 7)) << 4)) = make_uint4(
          fp16x2_from_e4m3x2(e8.x), fp16x2_from_e4m3x2(e8.x >> 16), fp16x2_from_e4m3x2(e8.y),
          fp16x2_from_e4m3x2(e8.y >> 16));
      *reinterpret_cast<uint4*>(dst + (((2 * c + 1) ^ (v16_key & 7)) << 4)) = make_uint4(
          fp16x2_from_e4m3x2(e8.z), fp16x2_from_e4m3x2(e8.z >> 16), fp16x2_from_e4m3x2(e8.w),
          fp16x2_from_e4m3x2(e8.w >> 16));
    }
    wgmma_wait<0>();
    UNROLL for (int e = 0; e < 32; ++e) reg_fence(s[e]);
    FENCE_P()
    mbar_arrive(&S.empty[st]);  // K and V of the stage are consumed

    const bool common_t = ((uint32_t)i - r_lo <= r_span);
    const int t0 = start + i * kTile;
    if (!common_t && !((t0 >= lo_all) && (t0 + kTile - 1 <= hi_all))) {
      UNROLL for (int hf = 0; hf < 2; ++hf) {
        const int pj = seq + 2 * wsub + hf;
        const int vlo = p.window ? max(start, pj - p.window + 1) : start;
        const int vhi = min(end - 1, pj);
        UNROLL for (int nt = 0; nt < 8; ++nt)
          UNROLL for (int e = 0; e < 2; ++e) {
            const int pos = t0 + 8 * nt + 2 * tig + e;
            if (pos < vlo || pos > vhi) s[4 * nt + 2 * hf + e] = -INFINITY;
          }
      }
    }
    // After a segment's first tile the offset test runs on the packed P instead of on row maxima (kOverflowProbe).
    const bool chk = !first;
    float dlo, dhi;
    if (first) {
      float mlo = -INFINITY, mhi = -INFINITY;
      UNROLL for (int nt = 0; nt < 8; ++nt) {
        mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
        mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
      }
      mlo = quad_max(mlo * ssc);
      mhi = quad_max(mhi * ssc);
      dlo = (mlo == -INFINITY) ? 0.f : mlo - kOffsetHeadroomLog2;
      dhi = (mhi == -INFINITY) ? 0.f : mhi - kOffsetHeadroomLog2;
      cr[0] = dlo;
      cr[1] = dhi;
      first = false;
    } else {
      dlo = cr[0];
      dhi = cr[1];
    }
    auto pack2 = [&]() {  // P from the scores (32 independent chains), in the PV operand's register order
#define PK(i, d) exp2f(fmaf(sv[i], ssc, -d))
      // The accumulator order is the FP16 operand's: register r of step j holds two neighbouring keys of a row.
      UNROLL for (int j = 0; j < 4; ++j) {
        const float* sv = s + 8 * j;
        pa[j][0] = fp16x2f(PK(0, dlo), PK(1, dlo));
        pa[j][1] = fp16x2f(PK(2, dhi), PK(3, dhi));
        pa[j][2] = fp16x2f(PK(4, dlo), PK(5, dlo));
        pa[j][3] = fp16x2f(PK(6, dhi), PK(7, dhi));
      }
#undef PK
    };
    pack2();
    if (chk) {
      uint32_t ov = 0u;
      UNROLL for (int e = 0; e < kPRegs; ++e) ov |= pa[e >> 2][e & 3] + kOverflowProbe;
      if (__any_sync(0xffffffffu, (ov & kOverflowMask) != 0u)) {
        // Rare: offsets up to the tile's row maxima less the headroom, state rescaled, both halves repacked.
        float hlo = -INFINITY, hhi = -INFINITY;
        UNROLL for (int nt = 0; nt < 8; ++nt) {
          hlo = fmaxf(hlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
          hhi = fmaxf(hhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
        }
        hlo = quad_max(hlo) * ssc;
        hhi = quad_max(hhi) * ssc;
        const float nlo = fmaxf(hlo - kOffsetHeadroomLog2, cr[0]), nhi = fmaxf(hhi - kOffsetHeadroomLog2, cr[1]);
        const float alo = exp2f(cr[0] - nlo), ahi = exp2f(cr[1] - nhi);
        UNROLL for (int t = 0; t < 8; ++t) {
          o[t][0] *= alo;
          o[t][1] *= alo;
          o[t][2] *= ahi;
          o[t][3] *= ahi;
        }
        lacc[0] *= alo;
        lacc[1] *= alo;
        lacc[2] *= ahi;
        lacc[3] *= ahi;
        cr[0] = nlo;
        cr[1] = nhi;
        dlo = nlo;
        dhi = nhi;
        pack2();
      }
    }
    float* odk = &o[0][0];
    FENCE_ACC(odk)
    FENCE_P()
    fence_proxy_async();  // every warp's FP16 V of this tile written and visible to the tensor cores
    wgsync(hk);
    wgmma_fence();
    // 16 keys a step: 16 rows of 128 B.
    UNROLL for (int j = 0; j < 4; ++j) wgmma_pv_fp16(odk, pa[j], vdesc + j * (16 * 128 / 16));
    wgmma_commit();
    wgmma_wait<0>();
    FENCE_ACC(odk)
    FENCE_P()
    // The row sums of the same rounded P.
    UNROLL for (int j = 0; j < 4; ++j) mma_row_sums_fp16(lacc, pa[j]);

    if (++st_c == kStages) {
      st_c = 0;
      ph_c ^= 1u;
    }
  }

  // Rescale to the fixed reference 2^0 and accumulate with FP32 atomics. Every lane of a quad holds its row's full sum.
  const float m_r[2] = {first ? -INFINITY : cr[0], first ? -INFINITY : cr[1]};
  const float l_r[2] = {0.25f * lacc[0], 0.25f * lacc[2]};
  UNROLL for (int hf = 0; hf < 2; ++hf) {
    const int row = (b * kBlockTokens + 2 * wsub + hf) * kQueryHeads + hk * 8 + g;
    const float lsum = quad_sum(l_r[hf]);
    const float f = (m_r[hf] == -INFINITY) ? 0.f : exp2f(fminf(m_r[hf], 126.f));
    float* acc = p.ws_acc + row * kHeadDim;
    // Lane pairs (tig, tig ^ 1) swap halves so each lane holds 4 consecutive dims: half the atomics of 8-byte ones.
    const bool odd = tig & 1;
    UNROLL for (int t = 0; t < 8; t += 2) {
      const float a0 = o[t][2 * hf] * f, a1 = o[t][2 * hf + 1] * f;
      const float b0 = o[t + 1][2 * hf] * f, b1 = o[t + 1][2 * hf + 1] * f;
      const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
      const float r0 = SX(s0, 1), r1 = SX(s1, 1);
      red_v4(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1);
    }
    if (tig == 0) red_f32(p.ws_sum + row, lsum * f);
  }
  consumers_sync();
  __syncthreads();  // shared memory is reused by the next segment
}

__global__ void __launch_bounds__(kThreads, 2) verify_attention_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  // A 1024-byte aligned base: the 128 B swizzled tiles must start on swizzle-pattern boundaries.
  Smem& S = *reinterpret_cast<Smem*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  const int tid = threadIdx.x;
  const bool sliding = p.window != 0;
  // A sliding layer's share comes from this CTA's place in the grid (splits, requests), no shared state needed.
  const int window_seq = sliding ? __ldg(p.cache_seqlens + blockIdx.y) - kBlockTokens : 0;
  const int window_start = max(0, window_seq + 1 - p.window) + (int)blockIdx.x * p.min_share;
  const int window_end = min(window_seq + kBlockTokens, window_start + p.min_share);
  if (!sliding) {
    if (tid < 32) {
      // Warp 0: one request per lane. Keys attended by each request, laid end to end.
      int n = 0, seq = 0;
      if (tid < p.batch) {
        seq = __ldg(p.cache_seqlens + tid) - kBlockTokens;
        n = seq < 0 ? 0 : seq + kBlockTokens;
        S.seq[tid] = seq;
      }
      int incl = n;
      UNROLL for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, incl, o);
        if (tid >= o) incl += t;
      }
      if (tid < p.batch) S.cum[tid + 1] = incl;
      if (tid == 0) S.cum[0] = 0;
      __syncwarp();
      if (tid == 0) {
        // Shares are cut in a key space with kBoundaryKeys inserted before each request after the first, and at least
        // min_share keys long, so a short job stays on few CTAs and the other CTAs leave at once.
        const int total = S.cum[p.batch] + (p.batch - 1) * kBoundaryKeys;
        const int share = max(p.min_share, (total + (int)gridDim.x - 1) / (int)gridDim.x);
        const int vs = (int)blockIdx.x * share, ve = min(total, vs + share);
        int nseg = 0;
        if (vs < total) {
          for (int r = 0; r < p.batch; ++r) {
            const int vr = S.cum[r] + r * kBoundaryKeys;
            const int from = max(vs, vr) - vr, to = min(ve, vr + S.cum[r + 1] - S.cum[r]) - vr;
            if (from < to) {
              S.seg[nseg][0] = r;
              S.seg[nseg][1] = from;
              S.seg[nseg][2] = to;
              S.seg[nseg][3] = S.seq[r];
              ++nseg;
            }
          }
        }
        S.nseg = nseg;
      }
    }
    __syncthreads();
  }
  const int nseg = sliding ? ((window_seq >= 0 && window_start < window_end) ? 1 : 0) : S.nseg;
  if (nseg == 0) return;
  // Separate code for the two roles, so the producers can hand their registers to the consumers.
  if (tid >= kConsumers) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(kProducerRegs));
#pragma unroll 1
    for (int k = 0; k < nseg; ++k) {
      __syncthreads();
      produce_segment(p, S, sliding ? (int)blockIdx.y : S.seg[k][0], sliding ? window_start : S.seg[k][1],
                      sliding ? window_end : S.seg[k][2]);
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(kConsumerRegs));
#pragma unroll 1
    for (int k = 0; k < nseg; ++k) {
      if (tid == 0) {  // fresh phases: the previous segment ended with every stage consumed
        UNROLL for (int st = 0; st < kStages; ++st) {
          mbar_init_n(&S.full[st], kProducers);
          mbar_init_n(&S.empty[st], kConsumers);
        }
        mbar_fence_init();
      }
      __syncthreads();
      consume_segment(p, S, sliding ? (int)blockIdx.y : S.seg[k][0], sliding ? window_start : S.seg[k][1],
                      sliding ? window_end : S.seg[k][2], sliding ? window_seq : S.seg[k][3]);
    }
  }
}

// out[row] = accumulated P V / accumulated P, in BF16 like FlashAttention's output, and the workspace back to zero.
__global__ void __launch_bounds__(kConsumers) verify_attention_finalize_kernel(const __grid_constant__ FinalizeParams p) {
  const int tid = threadIdx.x, part = tid & 7;
  const int row = (int)blockIdx.x * kFinalizeRowsPerCta + (tid >> 3);
  if (row >= p.rows) return;
  float* acc = p.ws_acc + row * kHeadDim + part * 8;
  const float4 xa = __ldcg(reinterpret_cast<const float4*>(acc));
  const float4 xb = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
  const float sum = __ldcg(p.ws_sum + row);
  const float inv = sum > 0.f ? 1.f / sum : 0.f;
  *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
  *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
  if (part == 0) p.ws_sum[row] = 0.f;
  __nv_bfloat162 words[4] = {__floats2bfloat162_rn(xa.x * inv, xa.y * inv), __floats2bfloat162_rn(xa.z * inv, xa.w * inv),
                             __floats2bfloat162_rn(xb.x * inv, xb.y * inv), __floats2bfloat162_rn(xb.z * inv, xb.w * inv)};
  *reinterpret_cast<uint4*>(p.out + row * kHeadDim + part * 8) = *reinterpret_cast<const uint4*>(words);
}

}  // namespace device::verify_attention

/**
 * \brief One target-verify attention call: out[t, h] = softmax(q K^T * softmax_scale) V, causal inside each 8-token
 * block.
 *
 * \param q              [B * 8, 16, 64] E4M3, 16 B aligned
 * \param k_cache        [slots, 128] E4M3 (2 KV heads of 64), 16 B aligned, the block's rows already stored
 * \param v_cache        [slots, 128] E4M3, 16 B aligned, the block's rows already stored
 * \param page_table     [B, max_pages] int32 slot of each logical position
 * \param cache_seqlens  [B] int32 keys of each request, the block included
 * \param out            [B * 8, 1024] BF16, 16 B aligned
 * \param ws_acc         [B * 8 * 16 * 64] FP32 workspace, zero between calls
 * \param ws_sum         [B * 8 * 16] FP32 workspace, zero between calls
 * \param window         keys visible behind and including a token's own position, 0 for all
 * \param softmax_scale  as passed to FlashAttention
 * \param min_share      keys per CTA on a sliding layer, the fewest on a full one
 */
using TV = tvm::ffi::TensorView;

void muse_spark_verify_attention(
    TV q,
    TV k_cache,
    TV v_cache,
    TV page_table,
    TV cache_seqlens,
    TV out,
    TV ws_acc,
    TV ws_sum,
    int64_t window,
    double softmax_scale,
    int64_t min_share) {
  using namespace host;
  using namespace device::verify_attention;

  auto T = SymbolicSize{"num_tokens"};
  auto B = SymbolicSize{"batch"};
  auto Slots = SymbolicSize{"cache_slots"};
  auto Pages = SymbolicSize{"max_pages"};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();
  TensorMatcher({T, int64_t{kQueryHeads}, int64_t{kHeadDim}})
      .with_dtype<fp8_e4m3_t>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(q);
  TensorMatcher({Slots, int64_t{kRowBytes}})
      .with_dtype<fp8_e4m3_t>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(k_cache)
      .verify(v_cache);
  TensorMatcher({T, int64_t{kQueryHeads * kHeadDim}})
      .with_dtype<bf16_t>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(out);
  TensorMatcher({B, Pages}).with_dtype<int32_t>().with_device(device_).verify(page_table);
  TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(cache_seqlens);
  const int64_t num_tokens = T.unwrap();
  const int64_t batch = B.unwrap();
  const int64_t rows = num_tokens * kQueryHeads;
  CHECK_HOST(batch >= 1 && batch <= kMaxBatch) << "unsupported batch " << batch;
  CHECK_HOST(num_tokens == batch * kBlockTokens) << "a verify block is " << kBlockTokens << " tokens per request";
  CHECK_HOST(window >= 0 && min_share >= kTile) << "unsupported window or share";
  CHECK_HOST(ws_acc.size(0) >= rows * kHeadDim && ws_sum.size(0) >= rows) << "workspace too small";

  Params p{};
  p.q_e4m3 = static_cast<const uint8_t*>(q.data_ptr());
  p.k_e4m3 = static_cast<const uint8_t*>(k_cache.data_ptr());
  p.v_e4m3 = static_cast<const uint8_t*>(v_cache.data_ptr());
  p.page_table = static_cast<const int*>(page_table.data_ptr());
  p.cache_seqlens = static_cast<const int*>(cache_seqlens.data_ptr());
  p.ws_acc = static_cast<float*>(ws_acc.data_ptr());
  p.ws_sum = static_cast<float*>(ws_sum.data_ptr());
  p.batch = static_cast<int>(batch);
  p.max_pages = static_cast<int>(page_table.stride(0));
  p.window = static_cast<int>(window);
  p.min_share = static_cast<int>(min_share);
  p.scale_log2 = static_cast<float>(softmax_scale * 1.4426950408889634);

  const DLDevice device = device_.unwrap();
  constexpr std::size_t kSmem = sizeof(Smem) + 1024;
  RuntimeDeviceCheck(cudaFuncSetAttribute(
      verify_attention_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem)));
  // Flat over two CTAs per SM, or a sliding layer's (splits, requests): its job is bounded at capture.
  const dim3 grid =
      window > 0 ? dim3(
                       static_cast<unsigned int>((window + kBlockTokens - 1 + min_share - 1) / min_share),
                       static_cast<unsigned int>(batch))
                 : dim3(2 * runtime::get_sm_count(device.device_id));
  LaunchKernel(grid, dim3(kThreads), device, kSmem)(verify_attention_kernel, p);

  FinalizeParams f{};
  f.ws_acc = p.ws_acc;
  f.ws_sum = p.ws_sum;
  f.out = static_cast<bf16_t*>(out.data_ptr());
  f.rows = static_cast<int>(rows);
  const unsigned int finalize_grid = static_cast<unsigned int>((rows + kFinalizeRowsPerCta - 1) / kFinalizeRowsPerCta);
  LaunchKernel(finalize_grid, static_cast<unsigned int>(kConsumers), device)(verify_attention_finalize_kernel, f);
}

}  // namespace sglang
