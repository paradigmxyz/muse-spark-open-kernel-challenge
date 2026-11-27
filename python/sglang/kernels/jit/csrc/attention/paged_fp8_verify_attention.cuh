/**
 * \brief Split-KV attention for short query blocks (speculative verify) over a page-size-1 FP8 E4M3 KV cache,
 *        SM90. Matches FlashAttention-3's FP8 path operation by operation.
 *
 * One CTA covers one key range of one (request, KV-head pair): both heads of the pair share every 128-byte cache row,
 * so each row is gathered once (FA3 reads each head's 64-byte half separately). Per tile of 64 keys and per head
 * (8 query heads x up to 8 tokens = 64 rows, one consumer warpgroup each):
 *   S = Q K^T     E4M3 x E4M3 wgmma, FP32 accumulate
 *   P = exp2(S * scale_log2 - (rowmax * scale_log2 - 8))  (ex2.approx, the +8 offset of FA3's FP8 path), running max
 *   l += P        FP32, from P before rounding
 *   O += P V      P rounded to E4M3 (RN, satfinite), E4M3 wgmma, FP32 accumulate; O and l rescaled when the max moves
 * Each CTA writes its FP32 partial (O, rowmax, l); a combine kernel merges a request's partials in FP32 and writes
 * BF16. Splits per request are derived on the device from the sequence lengths, so a CUDA graph replays with any
 * lengths.
 *
 * The wgmma descriptor helpers, the per-head offset inside a 128-byte swizzled row and the P-register key order of the
 * E4M3 P.V operand follow vjeux's and alygg77's Apache-2.0 Open Kernel Challenge attention kernels
 * (github.com/vjeux/okc-2026 @ f35a41e).
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace sglang::verify_attn {

constexpr int kHeadDim = 64;
constexpr int kGroup = 8;       // query heads per KV head
constexpr int kTile = 64;       // keys per tile
constexpr int kRows = 64;       // query rows per head: token * kGroup + query head, up to 8 tokens
constexpr int kStages = 4;      // K/V ring depth; measured on an H100 (6 and 8 were slower), re-tune per GPU
constexpr int kRowBytes = 128;  // one cache row of a KV-head pair: 2 heads x 64 E4M3
constexpr int kStageBytes = kTile * kRowBytes;
constexpr int kConsumerGroups = 4;  // 2 per head of the pair, taking alternate tiles
constexpr int kProducerWarps = 4;   // 16 key rows of each tile per warp: more gathers in flight
constexpr int kIndexRings = 3;      // page-table entries are loaded this many rings of kStages tiles ahead
constexpr int kThreads = kConsumerGroups * 128 + kProducerWarps * 32;  // consumer warpgroups, then the producer warps
constexpr int kSmemBytes =
    2 * kStages * kStageBytes + 2 * 4096 + kConsumerGroups * 2 * 4096 + kStages * kTile * 4 + 2 * kStages * 8 + 1024;
// The end-of-consumer merge of both heads' states reuses the contiguous K and V rings.
static_assert(
    2 * (kRows * kHeadDim + kRows * 2) * 4 <= 2 * kStages * kStageBytes, "merge buffers exceed the K/V rings");

struct Params {
  const uint8_t* q;           // [T, num_q_heads, 64] E4M3, T = batch * q_len, token-major per request
  const uint8_t* k_cache;     // [slots, num_kv_heads * 64] E4M3
  const uint8_t* v_cache;     // [slots, num_kv_heads * 64] E4M3
  const int32_t* page_table;  // [batch, page_table_stride] cache slot of each key position
  const int32_t* seqlens;     // [batch] keys in the cache, the block's own tokens included
  float* ws_o;                // [max_parts, 2, kRows, 64] FP32 partials (unnormalized), one per CTA
  float* ws_ml;               // [max_parts, 2, kRows, 2] FP32 partial row max (unscaled) and row sum
  __nv_bfloat16* out;         // [T, num_q_heads, 64]
  int64_t kv_row_bytes;
  int64_t page_table_stride;
  int batch;
  int q_len;
  int num_pairs;
  int num_q_heads;
  int window_left;   // keys at positions >= query position - window_left; < 0: no window
  int target_parts;  // CTAs the plan aims for: one wave (the SM count)
  float scale_log2;  // softmax scale * log2(e)
  // Optional epilogue on the BF16 output: per-head RMS norm (x optional weight) x sigmoid(gate), computed as the JIT
  // norm_gate kernel does (muse_spark/norm_gate.cuh); gate == nullptr writes the plain output.
  const __nv_bfloat16* gate;         // [T, groups, heads_per_group * 64], innermost dim contiguous
  const __nv_bfloat16* norm_weight;  // [64] or nullptr
  int64_t gate_stride_token;
  int64_t gate_stride_group;
  int heads_per_group;
  float norm_eps;
};

// ---------------------------------------------------------------------------------------------- PTX helpers

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ float ex2(float x) {  // FA3's exp2f under --use_fast_math
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float sigmoid_gate(float x) {  // as norm_gate.cuh
  return __fdividef(1.0f, 1.0f + __expf(-x));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
// four floats -> four E4M3 bytes, x0 in the low byte (round to nearest, saturate to finite: FA3's P conversion)
__device__ __forceinline__ uint32_t e4m3x4(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}
// 16-byte global -> shared copy; zero-filled when !valid (no global read)
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_async_arrive(uint64_t* bar) {  // arrives once this thread's copies have landed
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() {  // generic-proxy smem writes -> wgmma reads
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
// Programmatic dependent launch: wait for the previous grid's writes / let the next grid launch early.
__device__ __forceinline__ void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ void named_bar_sync(int id, int threads) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory");
}
__device__ __forceinline__ void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
// CUTLASS's warpgroup_fence_operand: pins accumulator registers in place across a wgmma's asynchronous window, so
// ptxas does not see non-wgmma definitions inside the pipeline (which would serialize every wgmma, warning C7515)
template <int N>
__device__ __forceinline__ void fence_regs(float* r) {
#pragma unroll
  for (int i = 0; i < N; ++i)
    asm volatile("" : "+f"(r[i])::"memory");
}
__device__ __forceinline__ void fence_regs(uint32_t* r, int n) {
#pragma unroll
  for (int i = 0; i < n; ++i)
    asm volatile("" : "+r"(r[i])::"memory");
}
template <int N>
__device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
// K-major shared-memory operand descriptors: 128-byte rows with the 128B swizzle (8-row atoms of 1024 bytes), or
// 64-byte rows with the 64B swizzle (atoms of 512 bytes). The start address may sit inside an atom row (k offset).
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return static_cast<uint64_t>((addr & 0x3FFFF) >> 4) | (1ull << 16) | (static_cast<uint64_t>(1024 >> 4) << 32) |
         (1ull << 62);
}
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
  return static_cast<uint64_t>((addr & 0x3FFFF) >> 4) | (1ull << 16) | (static_cast<uint64_t>(512 >> 4) << 32) |
         (2ull << 62);
}
#define SGL_VA_ACC32(d)                                                                                       \
  "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), \
      "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),  \
      "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), \
      "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
// D[64x64] (+)= A[64x32] * B[64x32]^T, both E4M3 from shared memory
__device__ __forceinline__ void wgmma_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : SGL_VA_ACC32(d)
      : "l"(da), "l"(db), "r"(scale_d));
}
// D[64x64] = A[64x32] * B[64x32]^T with write-only accumulators: the previous tile's scores, overwritten by non-wgmma
// instructions, then do not feed the pipeline (otherwise ptxas serializes every wgmma, warning C7515)
__device__ __forceinline__ void wgmma_ss_first(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, 0, 1, 1;\n"
      : "=f"(d[0]),
        "=f"(d[1]),
        "=f"(d[2]),
        "=f"(d[3]),
        "=f"(d[4]),
        "=f"(d[5]),
        "=f"(d[6]),
        "=f"(d[7]),
        "=f"(d[8]),
        "=f"(d[9]),
        "=f"(d[10]),
        "=f"(d[11]),
        "=f"(d[12]),
        "=f"(d[13]),
        "=f"(d[14]),
        "=f"(d[15]),
        "=f"(d[16]),
        "=f"(d[17]),
        "=f"(d[18]),
        "=f"(d[19]),
        "=f"(d[20]),
        "=f"(d[21]),
        "=f"(d[22]),
        "=f"(d[23]),
        "=f"(d[24]),
        "=f"(d[25]),
        "=f"(d[26]),
        "=f"(d[27]),
        "=f"(d[28]),
        "=f"(d[29]),
        "=f"(d[30]),
        "=f"(d[31])
      : "l"(da), "l"(db));
}
// D[64x64] += A[64x32] (E4M3, registers) * B[64x32]^T (E4M3, shared memory)
__device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t db) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, 1, 1, 1;\n"
      : SGL_VA_ACC32(d)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
#undef SGL_VA_ACC32

// ---------------------------------------------------------------------------------------------- work plan

// Keys a request's block attends: all of them, or the union of its queries' windows.
__device__ __forceinline__ int keys_needed(int seqlen, int q_len, int window_left) {
  if (seqlen <= 0) return 0;
  return window_left < 0 ? seqlen : min(seqlen, window_left + q_len);
}

struct Work {
  int request, pair, part, nparts, seqlen, key_start, tile_begin, tile_end;
};

// Tiles per partial. Each (request, pair) gets ceil(tiles / tpp) partials, at most tiles / tpp + 1, so
// tpp >= total / (target - units) keeps every partial in one wave of target_parts CTAs; with more units than that, one
// partial per unit. Every warp of both kernels computes the plan from the same device-side lengths.
__device__ __forceinline__ int tiles_per_part(const Params& p, int lane) {
  int total = 0, most = 1;
  for (int b0 = 0; b0 < p.batch; b0 += 32) {
    const int b = b0 + lane;
    int t = b < p.batch ? (keys_needed(p.seqlens[b], p.q_len, p.window_left) + kTile - 1) / kTile : 0;
    int m = t;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      t += __shfl_xor_sync(0xffffffffu, t, o);
      m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
    }
    total += t;
    most = max(most, m);
  }
  const int units = p.batch * p.num_pairs;
  if (units >= p.target_parts) return most;
  return max(1, (total * p.num_pairs + (p.target_parts - units) - 1) / (p.target_parts - units));
}

// Partial `index` in request-major, pair-minor order: false when the batch has fewer partials.
__device__ __forceinline__ bool find_part(const Params& p, int lane, int tpp, int index, Work& w) {
  int base = 0;
  for (int b0 = 0; b0 < p.batch; b0 += 32) {
    const int b = b0 + lane;
    const int seqlen = b < p.batch ? p.seqlens[b] : 0;
    const int nkeys = keys_needed(seqlen, p.q_len, p.window_left);
    const int ntiles = (nkeys + kTile - 1) / kTile;
    const int splits = (ntiles + tpp - 1) / tpp;  // per pair
    const int count = splits * p.num_pairs;
    int incl = count;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    const int chunk = __shfl_sync(0xffffffffu, incl, 31);
    if (index < base + chunk) {
      const int src = __ffs(__ballot_sync(0xffffffffu, index < base + incl)) - 1;
      const int excl = base + __shfl_sync(0xffffffffu, incl - count, src);
      w.request = b0 + src;
      w.seqlen = __shfl_sync(0xffffffffu, seqlen, src);
      const int nk = __shfl_sync(0xffffffffu, nkeys, src);
      const int nt = __shfl_sync(0xffffffffu, ntiles, src);
      w.nparts = __shfl_sync(0xffffffffu, splits, src);
      const int r = index - excl;
      w.pair = r / w.nparts;
      w.part = r - w.pair * w.nparts;
      w.key_start = w.seqlen - nk;
      w.tile_begin = w.part * nt / w.nparts;
      w.tile_end = (w.part + 1) * nt / w.nparts;
      return true;
    }
    base += chunk;
  }
  return false;
}

// First partial and partial count of one (request, pair).
__device__ __forceinline__ void
unit_parts(const Params& p, int lane, int tpp, int request, int pair, int& first, int& count) {
  int base = 0;
  for (int b0 = 0; b0 <= request; b0 += 32) {
    const int b = b0 + lane;
    const int seqlen = b < p.batch ? p.seqlens[b] : 0;
    const int ntiles = (keys_needed(seqlen, p.q_len, p.window_left) + kTile - 1) / kTile;
    const int splits = (ntiles + tpp - 1) / tpp;
    int incl = splits * p.num_pairs;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    if (request < b0 + 32) {
      const int src = request - b0;
      count = __shfl_sync(0xffffffffu, splits, src);
      first = base + __shfl_sync(0xffffffffu, incl - splits * p.num_pairs, src) + pair * count;
      return;
    }
    base += __shfl_sync(0xffffffffu, incl, 31);
  }
}

// ---------------------------------------------------------------------------------------------- attention kernel

__device__ __forceinline__ void ldsm_x4_trans(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

// One head's V tile (keys x dims, inside the 128-byte rows of the stage) -> V^T (dims x keys, 64B swizzle), with the
// keys in the order of the P registers: slot 16a + 4q + 2b + c of each 32-key k-step holds key 16a + 8b + 2q + c.
// Warp a takes keys 16a .. 16a + 15. ldmatrix.trans on b16 (dim pairs) gives lane (p, q) = (lane / 4, lane % 4)
// the bytes [key 2q: dims 2p, 2p + 1 | key 2q + 1: dims 2p, 2p + 1] of each 8 x 16-byte matrix; two such registers
// (keys 0-7 and 8-15 of the block) permute into one 4-slot word per dim.
__device__ __forceinline__ void transpose_v(const uint8_t* sv, uint8_t* vt, int head, int t) {
  const int a = t >> 5, lane = t & 31;
  const int mat = lane >> 3;
  const int key = 16 * a + (mat & 1) * 8 + (lane & 7);  // this lane's ldmatrix row
  const int p = lane >> 2, q = lane & 3;
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int chunk = 4 * head + 2 * u + (mat >> 1);
    uint32_t r[4];
    ldsm_x4_trans(smem_u32(sv + key * kRowBytes + ((chunk ^ (key & 7)) << 4)), r[0], r[1], r[2], r[3]);
#pragma unroll
    for (int gg = 0; gg < 2; ++gg) {
      const int n0 = 16 * (2 * u + gg) + 2 * p;  // dims n0 and n0 + 1
      const uint32_t w0 = prmt(r[2 * gg], r[2 * gg + 1], 0x6420), w1 = prmt(r[2 * gg], r[2 * gg + 1], 0x7531);
#pragma unroll
      for (int d = 0; d < 2; ++d) {
        const int n = n0 + d;
        *reinterpret_cast<uint32_t*>(vt + (n >> 3) * 512 + (n & 7) * 64 + (((a ^ ((n & 7) >> 1)) << 4) | (4 * q))) =
            d ? w1 : w0;
      }
    }
  }
}

// kProducerWarps warps, warp pw gathers key rows 16 pw .. 16 pw + 15 of every tile. Page-table entries are loaded
// kIndexRings x kStages tiles ahead into registers and staged through shared memory; each cp.async instruction
// covers 4 whole 128-byte rows (8 lanes per row).
__device__ __forceinline__ void producer(
    const Params& p,
    const Work& w,
    uint8_t* sK,
    uint8_t* sV,
    int32_t* sIdx,
    uint64_t* full,
    uint64_t* empty,
    int pw,
    int lane) {
  constexpr int kRowsPerWarp = kTile / kProducerWarps;
  const int32_t* pt = p.page_table + static_cast<int64_t>(w.request) * p.page_table_stride;
  const int64_t pair_off = static_cast<int64_t>(w.pair) * kRowBytes;
  const int ntiles = w.tile_end - w.tile_begin;
  const int my_row = pw * kRowsPerWarp + (lane & (kRowsPerWarp - 1));
  // slot of this lane's row of tile i; -1 past the end (zero-filled and masked)
  auto slot_of = [&](int i) -> int {
    const int key = w.key_start + (w.tile_begin + i) * kTile + my_row;
    return (i < ntiles && key < w.seqlen) ? pt[key] : -1;
  };
  // ring[r][st]: this lane's slot of tile i + r * kStages while tile i (stage st) is copied; the page-table load
  // latency then overlaps kIndexRings - 1 rings of copies
  int ring[kIndexRings][kStages];
#pragma unroll
  for (int r = 0; r < kIndexRings; ++r) {
#pragma unroll
    for (int st = 0; st < kStages; ++st)
      ring[r][st] = slot_of(r * kStages + st);
  }
  pdl_wait();  // the previous kernel writes the block's own K/V rows
  const int chunk = lane & 7, sub = lane >> 3;
  for (int i0 = 0; i0 < ntiles; i0 += kStages) {
#pragma unroll
    for (int st = 0; st < kStages; ++st) {
      const int i = i0 + st;
      if (i < ntiles) {
        if (i >= kStages) device::ptx::mbar_wait_parity(&empty[st], ((i / kStages) - 1) & 1);
        int32_t* idx = sIdx + st * kTile;
        if (lane < kRowsPerWarp) idx[my_row] = ring[0][st];
        __syncwarp();
        const uint32_t kst = smem_u32(sK + st * kStageBytes);
        const uint32_t vst = smem_u32(sV + st * kStageBytes);
#pragma unroll
        for (int j = 0; j < kRowsPerWarp / 4; ++j) {
          const int r = pw * kRowsPerWarp + 4 * j + sub;
          const int slot = idx[r];
          const bool valid = slot >= 0;
          const int64_t off = static_cast<int64_t>(valid ? slot : 0) * p.kv_row_bytes + pair_off + chunk * 16;
          const uint32_t sw = static_cast<uint32_t>(r * kRowBytes + ((chunk ^ (r & 7)) << 4));
          cp_async16(kst + sw, p.k_cache + off, valid);
          cp_async16(vst + sw, p.v_cache + off, valid);
        }
        cp_async_arrive(&full[st]);
#pragma unroll
        for (int r = 0; r + 1 < kIndexRings; ++r)
          ring[r][st] = ring[r + 1][st];
        ring[kIndexRings - 1][st] = slot_of(i + kIndexRings * kStages);
      }
    }
  }
}

// Q of both heads: row = token * 8 + query head, 64B swizzle; rows past q_len stay zero (and are masked).
__device__ __forceinline__ void load_q(const Params& p, const Work& w, uint8_t* sQ, int t, int nthreads) {
  for (int e = t; e < 2 * kRows * 4; e += nthreads) {
    const int head = e / (kRows * 4), row = (e >> 2) & (kRows - 1), c = e & 3, tok = row >> 3, g = row & 7;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (tok < p.q_len) {
      const int64_t qrow = static_cast<int64_t>(w.request) * p.q_len + tok;
      const int qh = w.pair * 2 * kGroup + head * kGroup + g;
      v = *reinterpret_cast<const uint4*>(p.q + (qrow * p.num_q_heads + qh) * kHeadDim + c * 16);
    }
    *reinterpret_cast<uint4*>(sQ + head * 4096 + (row >> 3) * 512 + (row & 7) * 64 + ((c ^ ((row & 7) >> 1)) << 4)) = v;
  }
  fence_proxy_async();
}

// One warpgroup: one head of the pair, tiles sub, sub + 2, ... of the CTA's range. The two warpgroups of a head merge
// their states through shared memory (the K and V rings, free once every tile is consumed) and sub 0 writes the CTA's
// partial.
__device__ __forceinline__ void consumer(
    const Params& p,
    const Work& w,
    uint8_t* sK,
    uint8_t* sV,
    uint8_t* sQ,
    uint8_t* sVt,
    uint64_t* full,
    uint64_t* empty,
    int head,
    int sub,
    int t) {
  const int warp = t >> 5, lane = t & 31, quad = lane & 3;
  const int group = sub * 2 + head;
  uint8_t* q_s = sQ + head * 4096;

  // this thread's two rows: r0 = 16 warp + lane / 4 (token 2 warp), r1 = r0 + 8 (token 2 warp + 1)
  const int tok0 = 2 * warp, tok1 = tok0 + 1;
  const int pos0 = w.seqlen - p.q_len + tok0, pos1 = pos0 + 1;
  const bool live0 = tok0 < p.q_len, live1 = tok1 < p.q_len;
  const bool windowed = p.window_left >= 0;
  const int lo0 = pos0 - p.window_left, lo1 = pos1 - p.window_left;
  // tiles needing no mask: every key in every live row's window
  const int all_lo = windowed ? w.seqlen - 1 - p.window_left : -1;
  const int all_hi = w.seqlen - p.q_len;  // position of token 0
  const bool rows_full = live0 && live1;

  float o[32];
#pragma unroll
  for (int i = 0; i < 32; ++i)
    o[i] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  const float sl2 = p.scale_log2;
  const uint32_t q_addr = smem_u32(q_s);
  const int ntiles = w.tile_end - w.tile_begin;

  for (int i = sub, it = 0; i < ntiles; i += 2, ++it) {
    const int st = i % kStages;
    device::ptx::mbar_wait_parity(&full[st], (i / kStages) & 1);
    fence_proxy_async();  // the cp.async (generic-proxy) K rows -> the QK wgmma's async-proxy reads
    const uint32_t k_addr = smem_u32(sK + st * kStageBytes) + head * kHeadDim;
    float s[32];
    wgmma_fence();
    wgmma_ss_first(s, desc_sw64(q_addr), desc_sw128(k_addr));
    wgmma_ss(s, desc_sw64(q_addr + 32), desc_sw128(k_addr + 32), 1);
    wgmma_commit();
    fence_regs<32>(s);
    uint8_t* vt = sVt + (group * 2 + (it & 1)) * 4096;
    transpose_v(sV + st * kStageBytes, vt, head, t);
    fence_proxy_async();
    wgmma_wait<0>();  // this tile's S and the previous tile's P.V
    fence_regs<32>(s);
    fence_regs<32>(o);
    device::ptx::mbar_arrive(&empty[st]);

    const int key0 = w.key_start + (w.tile_begin + i) * kTile;
    if (!(rows_full && key0 >= all_lo && key0 + kTile - 1 <= all_hi)) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int key = key0 + 8 * j + 2 * quad + c;
          if (!(live0 && key <= pos0 && (!windowed || key >= lo0))) s[4 * j + c] = -INFINITY;
          if (!(live1 && key <= pos1 && (!windowed || key >= lo1))) s[4 * j + 2 + c] = -INFINITY;
        }
      }
    }
    float mx0 = m0, mx1 = m1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      mx0 = fmaxf(mx0, fmaxf(s[4 * j], s[4 * j + 1]));
      mx1 = fmaxf(mx1, fmaxf(s[4 * j + 2], s[4 * j + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    // FA3's online softmax with Check_inf: an all-masked row keeps scale 0 terms instead of inf - inf. When no row max
    // of the warp moved, every scale is exp2(0) = 1 and the rescale is skipped (bitwise the same).
    if (!__all_sync(0xffffffffu, mx0 == m0 && mx1 == m1)) {
      const float sc0 = ex2((m0 - (mx0 == -INFINITY ? 0.f : mx0)) * sl2);
      const float sc1 = ex2((m1 - (mx1 == -INFINITY ? 0.f : mx1)) * sl2);
      l0 *= sc0;
      l1 *= sc1;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        o[4 * j] *= sc0;
        o[4 * j + 1] *= sc0;
        o[4 * j + 2] *= sc1;
        o[4 * j + 3] *= sc1;
      }
    }
    m0 = mx0;
    m1 = mx1;
    const float ms0 = mx0 == -INFINITY ? 0.f : mx0 * sl2 - 8.f;
    const float ms1 = mx1 == -INFINITY ? 0.f : mx1 * sl2 - 8.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      s[4 * j] = ex2(fmaf(s[4 * j], sl2, -ms0));
      s[4 * j + 1] = ex2(fmaf(s[4 * j + 1], sl2, -ms0));
      s[4 * j + 2] = ex2(fmaf(s[4 * j + 2], sl2, -ms1));
      s[4 * j + 3] = ex2(fmaf(s[4 * j + 3], sl2, -ms1));
      l0 += s[4 * j] + s[4 * j + 1];
      l1 += s[4 * j + 2] + s[4 * j + 3];
    }
    // P as the A operand of two k32 steps (keys 32 ks .. 32 ks + 31 in the slot order of transpose_v)
    uint32_t pa[8];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const float* a = s + 16 * ks;
      pa[4 * ks + 0] = e4m3x4(a[0], a[1], a[4], a[5]);
      pa[4 * ks + 1] = e4m3x4(a[2], a[3], a[6], a[7]);
      pa[4 * ks + 2] = e4m3x4(a[8], a[9], a[12], a[13]);
      pa[4 * ks + 3] = e4m3x4(a[10], a[11], a[14], a[15]);
    }
    named_bar_sync(1 + group, 128);  // V^T complete
    const uint32_t vt_addr = smem_u32(vt);
    fence_regs<32>(o);
    fence_regs(pa, 8);
    wgmma_fence();
    wgmma_rs(o, pa, desc_sw64(vt_addr));
    wgmma_rs(o, pa + 4, desc_sw64(vt_addr + 32));
    wgmma_commit();
    fence_regs<32>(o);
  }
  wgmma_wait<0>();
  fence_regs<32>(o);

  // partial: FP32 O (unnormalized), the unscaled row max, and the row sum reduced over the quad
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const int r0 = 16 * warp + (lane >> 2), r1 = r0 + 8;
  // merge with the other warpgroup of this head (same fragment positions, so each thread reads its partner's values)
  float* mo = reinterpret_cast<float*>(sK) + head * (kRows * kHeadDim + kRows * 2);
  float* mml = mo + kRows * kHeadDim;
  named_bar_sync(5, kConsumerGroups * 128);  // every tile consumed: the K and V rings are free
  if (sub == 1) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = 8 * j + 2 * quad;
      *reinterpret_cast<float2*>(mo + r0 * kHeadDim + col) = make_float2(o[4 * j], o[4 * j + 1]);
      *reinterpret_cast<float2*>(mo + r1 * kHeadDim + col) = make_float2(o[4 * j + 2], o[4 * j + 3]);
    }
    if (quad == 0) {
      *reinterpret_cast<float2*>(mml + r0 * 2) = make_float2(m0, l0);
      *reinterpret_cast<float2*>(mml + r1 * 2) = make_float2(m1, l1);
    }
  }
  named_bar_sync(6 + head, 256);
  if (sub == 1) return;
  {
    const float2 ml0 = *reinterpret_cast<const float2*>(mml + r0 * 2);
    const float2 ml1 = *reinterpret_cast<const float2*>(mml + r1 * 2);
    const float mx0 = fmaxf(m0, ml0.x), mx1 = fmaxf(m1, ml1.x);
    const float wa0 = m0 == -INFINITY ? 0.f : ex2((m0 - mx0) * sl2),
                wb0 = ml0.x == -INFINITY ? 0.f : ex2((ml0.x - mx0) * sl2);
    const float wa1 = m1 == -INFINITY ? 0.f : ex2((m1 - mx1) * sl2),
                wb1 = ml1.x == -INFINITY ? 0.f : ex2((ml1.x - mx1) * sl2);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = 8 * j + 2 * quad;
      const float2 b0 = *reinterpret_cast<const float2*>(mo + r0 * kHeadDim + col);
      const float2 b1 = *reinterpret_cast<const float2*>(mo + r1 * kHeadDim + col);
      o[4 * j] = fmaf(wb0, b0.x, wa0 * o[4 * j]);
      o[4 * j + 1] = fmaf(wb0, b0.y, wa0 * o[4 * j + 1]);
      o[4 * j + 2] = fmaf(wb1, b1.x, wa1 * o[4 * j + 2]);
      o[4 * j + 3] = fmaf(wb1, b1.y, wa1 * o[4 * j + 3]);
    }
    l0 = fmaf(wb0, ml0.y, wa0 * l0);
    l1 = fmaf(wb1, ml1.y, wa1 * l1);
    m0 = mx0;
    m1 = mx1;
  }
  const int slot = blockIdx.x;
  float* po = p.ws_o + (static_cast<int64_t>(slot) * 2 + head) * kRows * kHeadDim;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int col = 8 * j + 2 * quad;
    *reinterpret_cast<float2*>(po + r0 * kHeadDim + col) = make_float2(o[4 * j], o[4 * j + 1]);
    *reinterpret_cast<float2*>(po + r1 * kHeadDim + col) = make_float2(o[4 * j + 2], o[4 * j + 3]);
  }
  if (quad == 0) {
    float* pml = p.ws_ml + (static_cast<int64_t>(slot) * 2 + head) * kRows * 2;
    *reinterpret_cast<float2*>(pml + r0 * 2) = make_float2(m0, l0);
    *reinterpret_cast<float2*>(pml + r1 * 2) = make_float2(m1, l1);
  }
}

__global__ void __launch_bounds__(kThreads, 1) verify_attn_kernel(const __grid_constant__ Params p) {
  extern __shared__ uint8_t smem_raw[];
  // swizzle atoms need 1024-byte aligned bases
  uint8_t* smem = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
  uint8_t* sK = smem;
  uint8_t* sV = sK + kStages * kStageBytes;
  uint8_t* sQ = sV + kStages * kStageBytes;
  uint8_t* sVt = sQ + 2 * 4096;
  int32_t* sIdx = reinterpret_cast<int32_t*>(sVt + kConsumerGroups * 2 * 4096);
  uint64_t* full = reinterpret_cast<uint64_t*>(sIdx + kStages * kTile);
  uint64_t* empty = full + kStages;

  const int lane = threadIdx.x & 31;
  Work w;
  const int tpp = tiles_per_part(p, lane);
  if (!find_part(p, lane, tpp, blockIdx.x, w)) return;  // uniform over the CTA
  if (threadIdx.x == 0) {
    for (int s = 0; s < kStages; ++s) {
      device::ptx::mbar_init(&full[s], kProducerWarps * 32);
      device::ptx::mbar_init(&empty[s], 256);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  pdl_launch_dependents();  // the combine kernel launches now and waits for this grid's partials
  if (threadIdx.x >= kConsumerGroups * 128) {
    producer(p, w, sK, sV, sIdx, full, empty, (threadIdx.x >> 5) - kConsumerGroups * 4, threadIdx.x & 31);
  } else {
    pdl_wait();  // the previous kernel writes the query
    load_q(p, w, sQ, threadIdx.x, kConsumerGroups * 128);
    named_bar_sync(5, kConsumerGroups * 128);
    const int group = threadIdx.x >> 7;
    consumer(p, w, sK, sV, sQ, sVt, full, empty, group & 1, group >> 1, threadIdx.x & 127);
  }
}

// ---------------------------------------------------------------------------------------------- combine kernel

// Merges a row's partials: weights exp2((m_s - M) * scale_log2) against the row max M, FP32 sums, BF16 out.
// Rows are (token, KV head, query head). With kWarpsPerRow = 8 a CTA's 8 warps share one row's partials (few requests,
// many partials each); with kWarpsPerRow = 1 they take the 8 query heads of one token and KV head.
template <int kWarpsPerRow>
__global__ void __launch_bounds__(256) verify_attn_combine_kernel(const __grid_constant__ Params p) {
  constexpr int kRowsPerCta = 8 / kWarpsPerRow;
  constexpr int kBlocksPerHead = kGroup / kRowsPerCta;
  __shared__ float red[8][kHeadDim + 1];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int gblock = blockIdx.x % kBlocksPerHead;
  const int head = (blockIdx.x / kBlocksPerHead) & 1, ut = blockIdx.x / kBlocksPerHead >> 1;
  const int unit = ut / p.q_len, tok = ut - unit * p.q_len;
  const int request = unit / p.num_pairs, pair = unit - request * p.num_pairs;
  const int tpp = tiles_per_part(p, lane);
  int first = 0, count = 0;
  unit_parts(p, lane, tpp, request, pair, first, count);
  pdl_wait();
  const float sl2 = p.scale_log2;
  const int sub = warp % kWarpsPerRow;  // this warp's share of the partials
  {
    const int g = gblock * kRowsPerCta + warp / kWarpsPerRow;
    const int row = tok * kGroup + g;
    auto base_of = [&](int s) { return (static_cast<int64_t>(first + s) * 2 + head) * kRows + row; };
    float mmax = -INFINITY;
    for (int s = lane; s < count; s += 32)
      mmax = fmaxf(mmax, p.ws_ml[base_of(s) * 2]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      mmax = fmaxf(mmax, __shfl_xor_sync(0xffffffffu, mmax, o));
    float lsum = 0.f, a0 = 0.f, a1 = 0.f;
    if (mmax != -INFINITY) {
#pragma unroll 4
      for (int s = sub; s < count; s += kWarpsPerRow) {
        const float2 ml = *reinterpret_cast<const float2*>(p.ws_ml + base_of(s) * 2);
        const float2 ov = *reinterpret_cast<const float2*>(p.ws_o + base_of(s) * kHeadDim + 2 * lane);
        const float wgt = ml.x == -INFINITY ? 0.f : ex2((ml.x - mmax) * sl2);
        lsum = fmaf(wgt, ml.y, lsum);
        a0 = fmaf(wgt, ov.x, a0);
        a1 = fmaf(wgt, ov.y, a1);
      }
    }
    if constexpr (kWarpsPerRow > 1) {
      red[warp][2 * lane] = a0;
      red[warp][2 * lane + 1] = a1;
      if (lane == 0) red[warp][kHeadDim] = lsum;
      __syncthreads();
      if (warp == 0) {
        a0 = a1 = lsum = 0.f;
        for (int w = 0; w < kWarpsPerRow; ++w) {
          a0 += red[w][2 * lane];
          a1 += red[w][2 * lane + 1];
          lsum += red[w][kHeadDim];
        }
      }
    }
    if (warp % kWarpsPerRow == 0) {
      const float inv = (lsum == 0.f || lsum != lsum) ? 0.f : 1.f / lsum;
      const int qh = pair * 2 * kGroup + head * kGroup + g;
      const int64_t token = static_cast<int64_t>(request) * p.q_len + tok;
      __nv_bfloat162* dst =
          reinterpret_cast<__nv_bfloat162*>(p.out + (token * p.num_q_heads + qh) * kHeadDim + 2 * lane);
      const __nv_bfloat162 o = __floats2bfloat162_rn(a0 * inv, a1 * inv);
      if (p.gate == nullptr) {
        *dst = o;
      } else {
        // The norm and gate read the rounded BF16 output, as the separate kernel would; lane holds dims 2l, 2l + 1.
        const float2 x = __bfloat1622float2(o);
        float ss = fmaf(x.x, x.x, 0.f);
        ss = fmaf(x.y, x.y, ss);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
          ss += __shfl_xor_sync(0xffffffffu, ss, off);
        const float rstd = rsqrtf(ss / static_cast<float>(kHeadDim) + p.norm_eps);
        float y0 = x.x * rstd, y1 = x.y * rstd;
        if (p.norm_weight != nullptr) {
          const float2 w = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p.norm_weight + 2 * lane));
          y0 *= w.x;
          y1 *= w.y;
        }
        const int grp = qh / p.heads_per_group;
        const float2 gt = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
            p.gate + token * p.gate_stride_token + grp * p.gate_stride_group +
            (qh - grp * p.heads_per_group) * kHeadDim + 2 * lane));
        y0 *= sigmoid_gate(gt.x);
        y1 *= sigmoid_gate(gt.y);
        *dst = __floats2bfloat162_rn(y0, y1);
      }
    }
  }
}

}  // namespace sglang::verify_attn

namespace sglang {

/// \brief Attention of a short query block per request over a page-size-1 FP8 E4M3 KV cache (SM90).
/// \param q             [batch * q_len, num_q_heads, 64] E4M3
/// \param k_cache       [slots, num_kv_heads * 64] E4M3 (num_kv_heads even, num_q_heads = 8 * num_kv_heads)
/// \param v_cache       [slots, num_kv_heads * 64] E4M3
/// \param page_table    [batch, stride] int32 cache slot of each key position
/// \param seqlens       [batch] int32 keys in the cache including the block's q_len tokens
/// \param ws_o          [max_parts, 2, 64, 64] FP32 workspace
/// \param ws_ml         [max_parts, 2, 64, 2] FP32 workspace
/// \param out           [batch * q_len, num_q_heads, 64] BF16
/// \param window_left   sliding window: keys at positions >= query position - window_left; -1 for none
/// \param scale_log2    softmax scale * log2(e)
/// \param target_parts  about this many partials over the batch (e.g. the SM count)
/// \param gate          optional [num_tokens, groups, heads_per_group * 64] BF16: write
///                      rms_norm(out) x weight x sigmoid(gate) per head instead of out
/// \param norm_weight   optional [64] BF16 weight of that norm
/// \param norm_eps      that norm's epsilon
void paged_fp8_verify_attention(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView k_cache,
    tvm::ffi::TensorView v_cache,
    tvm::ffi::TensorView page_table,
    tvm::ffi::TensorView seqlens,
    tvm::ffi::TensorView ws_o,
    tvm::ffi::TensorView ws_ml,
    tvm::ffi::TensorView out,
    int64_t window_left,
    double scale_log2,
    int64_t target_parts,
    tvm::ffi::Optional<tvm::ffi::TensorView> gate,
    tvm::ffi::Optional<tvm::ffi::TensorView> norm_weight,
    double norm_eps) {
  using namespace host;
  using namespace verify_attn;
  SymbolicSize T{"num_tokens"}, HQ{"num_q_heads"}, N{"num_slots"}, KVW{"kv_width"}, B{"batch"}, S{"pt_stride"},
      P{"max_parts"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({T, HQ, kHeadDim}).with_dtype<uint8_t>().with_device(device_).verify(q);
  TensorMatcher({N, KVW}).with_strides({KVW, 1}).with_dtype<uint8_t>().with_device(device_).verify(k_cache).verify(
      v_cache);
  TensorMatcher({B, S}).with_strides({S, 1}).with_dtype<int32_t>().with_device(device_).verify(page_table);
  TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(seqlens);
  TensorMatcher({P, 2, kRows, kHeadDim}).with_dtype<fp32_t>().with_device(device_).verify(ws_o);
  TensorMatcher({P, 2, kRows, 2}).with_dtype<fp32_t>().with_device(device_).verify(ws_ml);
  TensorMatcher({T, HQ, kHeadDim}).with_dtype<bf16_t>().with_device(device_).verify(out);

  const int64_t batch = B.unwrap(), tokens = T.unwrap(), num_q_heads = HQ.unwrap(), kv_width = KVW.unwrap();
  const int64_t max_parts = P.unwrap();
  RuntimeCheck(batch >= 1 && tokens % batch == 0, "tokens must be a multiple of the batch");
  const int64_t q_len = tokens / batch;
  RuntimeCheck(q_len >= 1 && q_len * kGroup <= kRows, "q_len must be 1..8, got ", q_len);
  RuntimeCheck(kv_width % (2 * kHeadDim) == 0, "an even number of KV heads of 64");
  const int64_t num_pairs = kv_width / (2 * kHeadDim);
  RuntimeCheck(num_q_heads == num_pairs * 2 * kGroup, "8 query heads per KV head");
  RuntimeCheck(
      target_parts >= 1 && max_parts >= std::max<int64_t>(target_parts, batch * num_pairs), "workspace too small");

  Params p{};
  p.q = static_cast<const uint8_t*>(q.data_ptr());
  p.k_cache = static_cast<const uint8_t*>(k_cache.data_ptr());
  p.v_cache = static_cast<const uint8_t*>(v_cache.data_ptr());
  p.page_table = static_cast<const int32_t*>(page_table.data_ptr());
  p.seqlens = static_cast<const int32_t*>(seqlens.data_ptr());
  p.ws_o = static_cast<float*>(ws_o.data_ptr());
  p.ws_ml = static_cast<float*>(ws_ml.data_ptr());
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  p.kv_row_bytes = kv_width;
  p.page_table_stride = S.unwrap();
  p.batch = static_cast<int>(batch);
  p.q_len = static_cast<int>(q_len);
  p.num_pairs = static_cast<int>(num_pairs);
  p.num_q_heads = static_cast<int>(num_q_heads);
  p.window_left = static_cast<int>(window_left);
  p.target_parts = static_cast<int>(target_parts);
  p.scale_log2 = static_cast<float>(scale_log2);
  if (gate.has_value()) {
    SymbolicSize G{"gate_groups"}, W{"gate_width"}, S0{"gate_stride_token"}, S1{"gate_stride_group"};
    TensorMatcher({T, G, W}).with_strides({S0, S1, 1}).with_dtype<bf16_t>().with_device(device_).verify(gate.value());
    const int64_t width = W.unwrap();
    RuntimeCheck(width % kHeadDim == 0 && G.unwrap() * width == num_q_heads * kHeadDim, "gate must cover every head");
    p.gate = static_cast<const __nv_bfloat16*>(gate.value().data_ptr());
    p.gate_stride_token = S0.unwrap();
    p.gate_stride_group = S1.unwrap();
    p.heads_per_group = static_cast<int>(width / kHeadDim);
    p.norm_eps = static_cast<float>(norm_eps);
    if (norm_weight.has_value()) {
      TensorMatcher({kHeadDim}).with_strides({1}).with_dtype<bf16_t>().with_device(device_).verify(norm_weight.value());
      p.norm_weight = static_cast<const __nv_bfloat16*>(norm_weight.value().data_ptr());
    }
  }

  static bool smem_set = false;
  if (!smem_set) {
    RuntimeDeviceCheck(
        cudaFuncSetAttribute(verify_attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
    smem_set = true;
  }
  const DLDevice device = device_.unwrap();
  // at most max(target_parts, units) partials (see tiles_per_part); CTAs past the plan return at once
  const int64_t units = batch * num_pairs;
  LaunchKernel(dim3(static_cast<unsigned>(std::max<int64_t>(target_parts, units))), kThreads, device, kSmemBytes)
      .enable_pdl(true)(verify_attn_kernel, p);
  // few output rows: 8 warps per row so that the many partials of each row are read in parallel
  const int64_t rows = units * q_len * 2 * kGroup;
  if (rows < 1024) {
    LaunchKernel(dim3(static_cast<unsigned>(rows)), 256, device).enable_pdl(true)(verify_attn_combine_kernel<8>, p);
  } else {
    LaunchKernel(dim3(static_cast<unsigned>(rows / kGroup)), 256, device)
        .enable_pdl(true)(verify_attn_combine_kernel<1>, p);
  }
}

}  // namespace sglang
