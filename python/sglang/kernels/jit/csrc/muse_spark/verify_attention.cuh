// Causal attention of 8-token verify blocks over an FP8 E4M3 KV cache of page size 1 (16 query /
// 2 KV heads of 64) on SM90, in two launches (main + merge), with the operand precision of FA3's
// FP8 path: e4m3 q, K, V and softmax weights (offset 2^8); FP32 scores, max and accumulators.
// As in FA3, a split attends a row's keys last to first, rounds the weights against its running
// max, accumulates O in the wgmma and sums the FP32 weights in registers. Unlike FA3, the splits
// are equal shares of the batch's 64-key tiles: a row's rounding depends on its batch mates, as
// with FA3's split count; the output is accumulator x IEEE 1 / sum.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>

namespace sglang {

using TensorView = tvm::ffi::TensorView;

struct VerifyAttnParams {
  const uint8_t* q;        // [rows * 8, 16 * 64], e4m3
  const uint8_t* k_cache;  // [slots, 2 * 64], e4m3
  const uint8_t* v_cache;
  const int32_t* page_table;      // [rows, pt_stride]: cache slot of each key
  const int32_t* seq_lens;        // [rows]: keys of a row, its 8 new ones included
  float* partials;                // [grid + rows, 2, 64, 68]: O, weight sum, score max
  bf16_t* out;                    // [rows * 8, 16 * 64]
  int32_t pt_stride, rows, grid;  // grid: blocks of the main kernel
  float scale;                    // softmax scale * log2(e)
};

namespace verify_attn {

// Shapes the layout is for: a warpgroup per KV head multiplies its 64 query rows (tokens x query
// heads); a key's K or V row is 128 bytes, copied 16 at a time.
constexpr int kTokens = 8, kQHeads = 16, kKvHeads = 2, kHeadDim = 64;
constexpr int kQRow = kQHeads * kHeadDim, kKvRow = kKvHeads * kHeadDim;
static_assert(kKvHeads == 2 && kTokens * kQHeads == 64 * kKvHeads && kKvRow == 128);

// Shared memory of a block (bytes).
constexpr int kAhead = 4;          // tiles in flight
constexpr uint32_t kTile = 16384;  // 64 keys: K rows, then V rows, 128B-swizzled
constexpr uint32_t kRing = (kAhead + 1) * kTile;
constexpr uint32_t kVt = 2304;            // V^T of 32 keys: 64 value rows + 8 rows of ones (unused)
constexpr uint32_t kQ = kRing + 4 * kVt;  // a row's queries: per head 64 rows x 32 bytes, twice
constexpr uint32_t kStaged = kQ + 8192;   // slots of the keys of 8 tiles
constexpr uint32_t kSmem = kStaged + 8 * 256;
constexpr int kPartial = 68;  // floats per query row of a partial
constexpr float kNegInf = -INFINITY;

// The hardware 2^x, the instruction nvcc emits for exp2f under --use_fast_math. Outputs against
// FP64 on H200 (278 cases, 3-32 rows, 8 to 120K keys, synthetic scores from flat to peaked, a few
// strong keys among 100K diffuse ones, and 56 batches of captured verify calls): rms and mean
// error at or below FA3's in all, max above in 18 (by at most 15%).
SGL_DEVICE float ex2(float x) {
  asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(x));
  return x;
}

SGL_DEVICE uint64_t smem_desc(uint32_t addr, uint64_t lead, uint64_t stride, uint64_t swizzle) {
  return addr >> 4 | lead << 12 | stride << 28 | swizzle << 62;
}

#define SGL_VA_D4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define SGL_VA_D12(i) SGL_VA_D4(i), SGL_VA_D4(i + 4), SGL_VA_D4(i + 8)
// d (64 x 72, FP32) = [d +] a * b^T over 32 e4m3 columns; `operands`: a and b from %37 on.
#define SGL_VA_WGMMA(operands, ...)                                                                          \
  asm volatile(                                                                                              \
      "wgmma.fence.sync.aligned;\n{\n.reg .pred p;\nsetp.ne.b32 p, %36, 0;\n"                                \
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13," \
      "%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, " operands  \
      ", p, 1, 1;\n}"                                                                                        \
      : SGL_VA_D12(0), SGL_VA_D12(12), SGL_VA_D12(24)                                                        \
      : "r"(accumulate), __VA_ARGS__)

// a (64 rows) and b (72 rows) by shared-memory descriptor.
SGL_DEVICE void wgmma(float* d, uint64_t a, uint64_t b, int accumulate) {
  SGL_VA_WGMMA("%37, %38", "l"(a), "l"(b));
}

// a in registers (4 x 4 e4m3 per thread), added to d.
SGL_DEVICE void wgmma(float* d, const uint32_t* a, uint64_t b) {
  const int accumulate = 1;
  SGL_VA_WGMMA("{%37,%38,%39,%40}, %41", "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}

#undef SGL_VA_D4
#undef SGL_VA_D12
#undef SGL_VA_WGMMA

// Ends the wgmma group: d is readable from here on.
SGL_DEVICE void wgmma_wait(float* d) {
  asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;" ::: "memory");
  for (int i = 0; i < 36; ++i)
    asm volatile("" : "+f"(d[i])::"memory");
}

// A warp moves 32 keys x 16 values of V to V^T. Byte 4c + i of the row of value 2r + e is key
// 2c + (i & 1) + 8 * (i >> 1) [+ 16]: the order in which a thread packs its weights.
SGL_DEVICE void transpose_v(uint32_t src, uint32_t dst) {
  uint32_t x[4];
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3])
               : "r"(src)
               : "memory");
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(dst),
               "r"(__byte_perm(x[0], x[1], 0x6420)),
               "r"(__byte_perm(x[0], x[1], 0x7531)),
               "r"(__byte_perm(x[2], x[3], 0x6420)),
               "r"(__byte_perm(x[2], x[3], 0x7531))
               : "memory");
}

SGL_DEVICE int tiles_of(int len) {
  return (max(len, 0) + 63) >> 6;
}

SGL_DEVICE int tiles_before(const VerifyAttnParams& p, int row) {
  int tiles = 0;
  for (int b = 0; b < row; ++b)
    tiles += tiles_of(p.seq_lens[b]);
  return tiles;
}

// The row that holds tile `u` of the batch's tiles; `u` only grows.
struct Cursor {
  int row = -1, first = 0, tiles = 0, len = 0;
  SGL_DEVICE void seek(const int32_t* seq_lens, int u) {
    for (; u >= first + tiles; tiles = tiles_of(len))
      first += tiles, len = seq_lens[++row];
  }
};

template <typename T>
T* data(TensorView view) {
  return static_cast<T*>(view.data_ptr());
}

}  // namespace verify_attn

// Two warpgroups, one per KV head. Block c attends the 64-key tiles [total * c / grid,
// total * (c + 1) / grid) and writes one partial per row it touched to slot c + row.
__global__ void verify_attn_kernel(const __grid_constant__ VerifyAttnParams p) {
  using namespace verify_attn;
  using namespace device;
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, head = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
  const uint32_t base = __cvta_generic_to_shared(smem);
  const int total = tiles_before(p, p.rows), grid = min(p.grid, total), block = blockIdx.x;
  if (block >= grid) return;  // every block in use has a tile
  const int u0 = total * block / grid, u1 = total * (block + 1) / grid;

  // Gather role: `chunk` (16 bytes) of the K (head 0) or V (head 1) rows of keys key16 + 16 * i;
  // a warp copies whole 128-byte rows.
  const int chunk = tid & 7, key16 = (tid >> 3) & 15;
  const uint8_t* kv_src = (head ? p.v_cache : p.k_cache) + chunk * 16;
  uint32_t kv_dst = base + head * 8192 + key16 * 128 + ((chunk ^ (key16 & 7)) << 4);
  uint32_t ring = 0, fill = 0;  // offsets of the tile to attend and of the tile to gather
  Cursor far, at;
  // Step u: the copies of step u - 1 become a cp.async group, so tile u (gathered kAhead steps ago
  // through slots staged kAhead steps earlier) has landed; then later tiles are staged and gathered.
  auto step = [&](int u) {
    asm volatile("cp.async.commit_group;\ncp.async.wait_group %0;\nfence.proxy.async.shared::cta;" ::"n"(kAhead - 1)
                 : "memory");
    __syncthreads();
    fill = ring;
    ring = (ring + kTile) % kRing;
    const int last = u + 2 * kAhead;
    if (last < u1 && tid < 64) {
      // Slot of key tid at [tid & 15][tid >> 4]: a gathering thread reads its four at once.
      // Past the row's end the last key repeats (masked).
      far.seek(p.seq_lens, last);
      const int tile = max(u0, far.first) + min(u1, far.first + far.tiles) - 1 - last - far.first;
      const int key = min(tile * 64 + tid, far.len - 1);
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(
                       base + kStaged + (last & 7) * 256 + (tid & 15) * 16 + (tid >> 4) * 4),
                   "l"(p.page_table + far.row * p.pt_stride + key)
                   : "memory");
    }
    if (u + kAhead >= u0 && u + kAhead < u1) {
      const int4 staged = load_as<int4>(smem + kStaged, ((u + kAhead) & 7) * 16 + key16);
      const int64_t slots[4] = {staged.x, staged.y, staged.z, staged.w};
      for (int i = 0; i < 4; ++i) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(kv_dst + fill + i * 2048),
                     "l"(kv_src + slots[i] * 128)
                     : "memory");
      }
    }
  };

  // Attention role: query rows token + 8 * (2 * warp + {0, 1}), keys 8 * i + 2 * col + {0, 1}.
  const int token = lane >> 2, col = lane & 3, vt = kRing + head * 2 * kVt;
  const uint64_t k_desc = smem_desc(base + head * 64, 16, 1024, 1), v_desc = smem_desc(base + vt, 128, 256, 0);
  const uint64_t q_desc = smem_desc(base + kQ + head * 4096, 128, 256, 0);
  uint32_t v_row = base + 8192 + lane * 128 + (((head * 4 + warp) ^ (lane & 7)) << 4);
  uint32_t vt_row = base + vt + (2 * warp + ((lane >> 3) & 1)) * 256 + (lane >> 4) * 128 + (lane & 7) * 16;
  // Pinned to registers: the compiler otherwise recomputes them in every tile.
  asm volatile("" : "+r"(kv_dst), "+r"(v_row), "+r"(vt_row));
  if (warp == 0) {  // e4m3 ones
    const uint32_t ones = 0x38383838;
    store_as<uint4>(smem + vt + (lane >> 4) * kVt + 2048 + (lane & 15) * 16, make_uint4(ones, ones, ones, ones));
  }
  for (int u = u0 - 2 * kAhead; u < u0; ++u)
    step(u);
  for (int u = u0; u < u1;) {
    at.seek(p.seq_lens, u);
    // Step u attends the row's tile mirror - u: the block's share of a row, last tile first.
    const int end = min(at.first + at.tiles, u1), mirror = u + end - 1 - at.first;
    // The row's queries for wgmma: 16 bytes at k of token m & 7, head m >> 3.
    for (int x = tid & 127; x < 256; x += 128) {
      const int m = x >> 2, k = x & 3;
      const int to = kQ + head * 4096 + (k >> 1) * 2048 + (m >> 3) * 256 + (k & 1) * 128 + (m & 7) * 16;
      const uint8_t* from = p.q + ((at.row * 8 + (m & 7)) * 16 + head * 8 + (m >> 3)) * 64 + k * 16;
      store_as<uint4>(smem + to, load_as<uint4>(from));
    }
    // s: scores of 72 keys; the last 8 read past the tile's K rows and are dropped.
    float o[36] = {}, s[36] = {}, top[2] = {kNegInf, kNegInf}, sum[2] = {};
    for (; u < end; ++u) {
      step(u);
      wgmma(s, q_desc, k_desc + (ring >> 4), 0);
      wgmma(s, q_desc + 128, k_desc + (ring >> 4) + 2, 1);
      transpose_v(v_row + ring, vt_row);
      transpose_v(v_row + ring + 4096, vt_row + kVt);
      wgmma_wait(s);

      // Causal: a token sees the keys below len - 7 + token; only a row's last tiles mask.
      const int seen = at.len - 7 + token - (mirror - u) * 64;
      if (seen - token < 64) [[unlikely]] {
        for (int i = 0; i < 32; ++i) {
          if (8 * (i >> 2) + 2 * col + (i & 1) >= seen) s[i] = kNegInf;
        }
      }
      // Weights in registers, queries not: ptxas 13.0 gave two register operands of wgmma the
      // same registers (wrong from the second tile on); recheck before moving the queries there.
      uint32_t pa[8];
      for (int r = 0; r < 2; ++r) {
        float best = top[r];
        for (int i = 0; i < 16; ++i)
          best = fmaxf(best, s[4 * (i >> 1) + 2 * r + (i & 1)]);
        best = fmaxf(best, __shfl_xor_sync(~0u, best, 1));
        best = fmaxf(best, __shfl_xor_sync(~0u, best, 2));
        const float ref = best == kNegInf ? 0.0f : best;  // a row with every key masked so far
        if (best != top[r]) [[unlikely]] {
          const float decay = ex2((top[r] - ref) * p.scale);
          for (int i = 0; i < 16; ++i)
            o[4 * (i >> 1) + 2 * r + (i & 1)] *= decay;
          sum[r] *= decay;
          top[r] = best;
        }
        const float bias = 8.0f - ref * p.scale;
        for (int i = 0; i < 4; ++i) {  // FA3's weights: e4m3 of 2^8 * exp(score - max)
          uint16_t w[2];
          for (int j = 0; j < 2; ++j) {
            const float* x = s + 8 * i + 4 * j + 2 * r;
            const float hi = ex2(fmaf(x[1], p.scale, bias)), lo = ex2(fmaf(x[0], p.scale, bias));
            sum[r] += lo + hi;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(w[j]) : "f"(hi), "f"(lo));
          }
          pa[2 * i + r] = w[0] | uint32_t{w[1]} << 16;
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\nbar.sync %0, 128;" ::"r"(head + 1) : "memory");
      // wgmma's register operand is fenced before and after the products, as CUTLASS / FA3 do.
      for (int i = 0; i < 8; ++i)
        asm volatile("" : "+r"(pa[i])::"memory");
      wgmma(o, pa, v_desc);
      wgmma(o, pa + 4, v_desc + kVt / 16);
      wgmma_wait(o);
      for (int i = 0; i < 8; ++i)
        asm volatile("" : "+r"(pa[i])::"memory");
    }
    // o[8 * g + 4 * (d & 1) + 2 * r + (d >> 1)] is value 16 * g + 4 * col + d of query row r.
    float* part = p.partials + (((block + at.row) * 2 + head) * 64 + 16 * warp + token) * kPartial;
    for (int r = 0; r < 2; ++r, part += 8 * kPartial) {
      sum[r] += __shfl_xor_sync(~0u, sum[r], 1);  // a row's 4 threads hold 16 keys each
      sum[r] += __shfl_xor_sync(~0u, sum[r], 2);
      for (int g = 0; g < 4; ++g) {
        const float* x = o + 8 * g + 2 * r;
        store_as<float4>(part + 16 * g + 4 * col, make_float4(x[0], x[4], x[1], x[5]));
      }
      if (col == 0) store_as<float2>(part + 64, make_float2(sum[r], top[r]));
    }
  }
}

// One warp per two query rows of a (row, KV head): merges the partials of the blocks that attended
// the row, 16 at a time, to bf16.
__global__ void verify_attn_merge_kernel(const __grid_constant__ VerifyAttnParams p) {
  using namespace verify_attn;
  using namespace device;
  const int row = blockIdx.x >> 6, head = (blockIdx.x >> 5) & 1, d = (threadIdx.x & 15) * 4;
  const int query = (blockIdx.x & 31) * 2 + (threadIdx.x >> 4);
  const int total = tiles_before(p, p.rows), first = tiles_before(p, row), tiles = tiles_of(p.seq_lens[row]);
  float acc[4] = {}, sum = 0.0f, top = kNegInf;
  if (tiles > 0) {
    const int grid = min(p.grid, total);
    const int c0 = ((first + 1) * grid - 1) / total, c1 = ((first + tiles) * grid - 1) / total;
    const float* part = p.partials + ((row * 2 + head) * 64 + query) * kPartial;
    for (int c = c0; c <= c1; c += 16) {
      float4 x[16];
      float2 sum_top[16];
      float best = top;
      for (int i = 0; i < 16; ++i) {
        const float* src = part + min(c + i, c1) * (128 * kPartial);
        x[i] = load_as<float4>(src + d);
        sum_top[i] = load_as<float2>(src + 64);
        if (c + i > c1) sum_top[i].y = kNegInf;
        best = fmaxf(best, sum_top[i].y);
      }
      const float ref = best == kNegInf ? 0.0f : best;
      float w = ex2((top - ref) * p.scale);
      for (int j = 0; j < 4; ++j)
        acc[j] *= w;
      sum *= w;
      top = best;
      for (int i = 0; i < 16; ++i) {
        w = ex2((sum_top[i].y - ref) * p.scale);
        const float y[4] = {x[i].x, x[i].y, x[i].z, x[i].w};
        for (int j = 0; j < 4; ++j)
          acc[j] = fmaf(y[j], w, acc[j]);
        sum = fmaf(sum_top[i].x, w, sum);
      }
    }
  }
  const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;  // a row without keys gives zeros
  auto* dst = reinterpret_cast<bf16x2_t*>(p.out + (head * 8 + (query >> 3) + (row * 8 + (query & 7)) * 16) * 64 + d);
  dst[0] = __floats2bfloat162_rn(acc[0] * inv, acc[1] * inv);
  dst[1] = __floats2bfloat162_rn(acc[2] * inv, acc[3] * inv);
}

/// \brief Runs both kernels; tensors as in VerifyAttnParams.
/// \param partials scratch of (2 * SMs + rows) * 8704 floats
void verify_attention(
    TensorView q,
    TensorView k_cache,
    TensorView v_cache,
    TensorView page_table,
    TensorView seq_lens,
    TensorView partials,
    TensorView out,
    double scale) {
  using namespace host;
  using namespace verify_attn;
  auto T = SymbolicSize{"tokens"}, S = SymbolicSize{"slots"}, B = SymbolicSize{"rows"}, P = SymbolicSize{"pt_stride"};
  auto D = SymbolicDevice{};
  D.set_options<kDLCUDA>();
  // 16-byte alignment: queries are loaded and K / V rows copied 16 bytes at a time.
  TensorMatcher({T, kQRow}).with_dtype<uint8_t>().with_device(D).ensure_alignment(16).verify(q);
  TensorMatcher({S, kKvRow}).with_dtype<uint8_t>().with_device(D).ensure_alignment(16).verify(k_cache).verify(v_cache);
  TensorMatcher({B, P}).with_dtype<int32_t>().with_device(D).verify(page_table);
  TensorMatcher({B}).with_dtype<int32_t>().with_device(D).verify(seq_lens);
  TensorMatcher({T, kQRow}).with_dtype<bf16_t>().with_device(D).verify(out);
  // Two blocks per SM: each takes half of the SM's registers and shared memory.
  const int rows = B.unwrap(), grid = 2 * runtime::get_sm_count(D.unwrap().device_id);
  RuntimeCheck(T.unwrap() == kTokens * rows && partials.numel() >= (grid + rows) * 128 * kPartial);
  const VerifyAttnParams params{
      data<uint8_t>(q),
      data<uint8_t>(k_cache),
      data<uint8_t>(v_cache),
      data<int32_t>(page_table),
      data<int32_t>(seq_lens),
      data<float>(partials),
      data<bf16_t>(out),
      static_cast<int32_t>(P.unwrap()),
      rows,
      grid,
      static_cast<float>(scale * M_LOG2E),
  };
  runtime::set_max_dynamic_smem_per_device<verify_attn_kernel>(D.unwrap(), kSmem);
  LaunchKernel(grid, 256, D.unwrap(), kSmem)(verify_attn_kernel, params);
  LaunchKernel(rows * 64, 32, D.unwrap())(verify_attn_merge_kernel, params);
}

}  // namespace sglang
