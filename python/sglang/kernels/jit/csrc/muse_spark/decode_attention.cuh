#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
namespace sglang {
namespace device::ptx {
SGL_DEVICE void cp_async_16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" ::"r"(dst), "l"(src));
}
SGL_DEVICE void cp_async_4(uint32_t dst, const void* src, bool valid) {
  const uint32_t src_bytes = valid ? 4 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(dst), "l"(src), "r"(src_bytes));
}
SGL_DEVICE void cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int kPending>
SGL_DEVICE void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(kPending) : "memory");
}
SGL_DEVICE void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
template <int kPending>
SGL_DEVICE void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(kPending) : "memory");
}
template <int kCount>
SGL_DEVICE void fence_registers(float* regs) {
#pragma unroll
  for (int i = 0; i < kCount; ++i)
    asm volatile("" : "+f"(regs[i])::"memory");
}
template <int kCount>
SGL_DEVICE void fence_registers(uint32_t* regs) {
#pragma unroll
  for (int i = 0; i < kCount; ++i)
    asm volatile("" : "+r"(regs[i])::"memory");
}
SGL_DEVICE uint64_t wgmma_desc_64b(uint32_t smem_addr) {
  constexpr uint64_t kLeadingOffset = 16 >> 4, kStrideOffset = 512 >> 4, kSwizzle64B = 2;
  return static_cast<uint64_t>((smem_addr & 0x3FFFFu) >> 4) | (kLeadingOffset << 16) | (kStrideOffset << 32) |
         (kSwizzle64B << 62);
}
// clang-format off
#define DECODE_ATTN_ACC32 \
  "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), \
  "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), \
  "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), \
  "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
#define DECODE_ATTN_REGS32 \
  "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15," \
  "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31"
// clang-format on
SGL_DEVICE void wgmma_m64n64k64_e4m3_ss(float* d, uint32_t a_addr, uint32_t b_addr) {
  const uint64_t a0 = wgmma_desc_64b(a_addr), a1 = wgmma_desc_64b(a_addr + 32);
  const uint64_t b0 = wgmma_desc_64b(b_addr), b1 = wgmma_desc_64b(b_addr + 32);
  asm volatile(
      "{\n"
      "wgmma.fence.sync.aligned;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{" DECODE_ATTN_REGS32 "}, %32, %33, 0, 1, 1;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{" DECODE_ATTN_REGS32 "}, %34, %35, 1, 1, 1;\n"
      "wgmma.commit_group.sync.aligned;\n"
      "}\n"
      : DECODE_ATTN_ACC32
      : "l"(a0), "l"(b0), "l"(a1), "l"(b1)
      : "memory");
}
SGL_DEVICE void wgmma_m64n72k64_e4m3_rs(float* d, const uint32_t (*a)[4], uint32_t b_addr) {
  const uint64_t b0 = wgmma_desc_64b(b_addr), b1 = wgmma_desc_64b(b_addr + 32);
  asm volatile(
      "{\n"
      "wgmma.fence.sync.aligned;\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{" DECODE_ATTN_REGS32 ",%32,%33,%34,%35}, {%36,%37,%38,%39}, %44, 0, 1, 1;\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{" DECODE_ATTN_REGS32 ",%32,%33,%34,%35}, {%40,%41,%42,%43}, %45, 1, 1, 1;\n"
      "wgmma.commit_group.sync.aligned;\n"
      "}\n"
      // clang-format off
      : DECODE_ATTN_ACC32,
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]), "r"(a[1][3]),
        "l"(b0), "l"(b1)
      // clang-format on
      : "memory");
}
#undef DECODE_ATTN_ACC32
#undef DECODE_ATTN_REGS32
SGL_DEVICE void ldmatrix_x4_trans(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
SGL_DEVICE uint32_t byte_permute(uint32_t a, uint32_t b, uint32_t selector) {
  uint32_t result;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(result) : "r"(a), "r"(b), "r"(selector));
  return result;
}
SGL_DEVICE uint32_t pack_e4m3x4(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(x1), "f"(x0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(x3), "f"(x2));
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}
SGL_DEVICE float exp2_approx(float x) {
  float result;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(x));
  return result;
}
SGL_DEVICE float rsqrt_approx(float x) {
  float result;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(x));
  return result;
}
SGL_DEVICE float div_full(float x, float y) {
  float result;
  asm("div.full.f32 %0, %1, %2;" : "=f"(result) : "f"(x), "f"(y));
  return result;
}
}
inline constexpr int32_t kDecodeAttnHeadDim = 64;
inline constexpr int32_t kDecodeAttnTileKeys = 64;
inline constexpr int32_t kDecodeAttnMaxRows = 64;
inline constexpr int32_t kDecodeAttnThreads = 128;
inline constexpr int32_t kDecodeAttnTileBytes = kDecodeAttnTileKeys * kDecodeAttnHeadDim;
inline constexpr int32_t kDecodeAttnVtRows = kDecodeAttnHeadDim + 8;
inline constexpr int32_t kDecodeAttnVtBytes = kDecodeAttnVtRows * kDecodeAttnTileKeys;
inline constexpr float kDecodeAttnProbOffset = 8.0f;
struct DecodeAttnParams {
  const bf16_t* __restrict__ qkv;
  const int64_t* __restrict__ positions;
  const float* __restrict__ cos_sin;
  const void* __restrict__ cache_loc;
  const int32_t* __restrict__ cache_seqlens;
  const int32_t* __restrict__ page_table;
  uint8_t* __restrict__ k_cache;
  uint8_t* __restrict__ v_cache;
  bf16_t* __restrict__ out;
  float* __restrict__ partial_out;
  float* __restrict__ partial_lse;
  int64_t qkv_stride;
  int64_t page_table_stride;
  int64_t cache_row_bytes;
  int32_t batch;
  int32_t num_q_heads;
  int32_t num_kv_heads;
  int32_t group;
  int32_t q_len;
  int32_t page_shift;
  int32_t max_pages;
  int32_t window;
  int32_t num_splits;
  int32_t norm_leaf;
  bool loc_is_int32;
  bool balanced;
  int32_t* split_info;
  float norm_eps;
  float softmax_scale_log2;
};
struct DecodeAttnSpan {
  int32_t req, split, count, first;
};
SGL_DEVICE DecodeAttnSpan decode_attn_balanced_span(const DecodeAttnParams& p, int32_t cta) {
  const int32_t lane = threadIdx.x & 31, ctas = p.batch * p.num_splits;
  const auto tiles_of = [&](int32_t r) {
    return r < p.batch ? (max(p.cache_seqlens[r], 0) + kDecodeAttnTileKeys - 1) / kDecodeAttnTileKeys : 0;
  };
  const int32_t own = tiles_of(lane);
  const auto lane_sum = [&](auto f) {
    int32_t v = lane < p.batch ? f(own) : 0;
    for (int32_t r = lane + 32; r < p.batch; r += 32)
      v += f(tiles_of(r));
#pragma unroll
    for (int32_t m = 16; m > 0; m >>= 1)
      v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
  };
  int32_t longest = own;
  for (int32_t r = lane + 32; r < p.batch; r += 32)
    longest = max(longest, tiles_of(r));
#pragma unroll
  for (int32_t m = 16; m > 0; m >>= 1)
    longest = max(longest, __shfl_xor_sync(0xffffffffu, longest, m));
  const int32_t total = lane_sum([](int32_t t) { return t; });
  int32_t lo = max(1, (total + ctas - 1) / ctas), hi = max(lo, longest);
  if (ctas > p.batch) hi = max(lo, min(hi, (total + ctas - p.batch - 1) / (ctas - p.batch)));
  while (lo < hi) {
    const int32_t mid = (lo + hi) / 2;
    if (lane_sum([mid](int32_t t) { return max(1, (t + mid - 1) / mid); }) <= ctas) hi = mid;
    else lo = mid + 1;
  }
  for (int32_t r0 = 0, base = 0; r0 < p.batch; r0 += 32) {
    const int32_t n = r0 + lane < p.batch ? max(1, (tiles_of(r0 + lane) + lo - 1) / lo) : 0;
    int32_t incl = n;
#pragma unroll
    for (int32_t m = 1; m < 32; m *= 2) {
      const int32_t v = __shfl_up_sync(0xffffffffu, incl, m);
      if (lane >= m) incl += v;
    }
    const int32_t k = __popc(__ballot_sync(0xffffffffu, base + incl <= cta));
    if (k < 32) {
      const int32_t count = __shfl_sync(0xffffffffu, n, k), end = base + __shfl_sync(0xffffffffu, incl, k);
      if (r0 + k < p.batch) return {r0 + k, cta - (end - count), count, end - count};
      break;
    }
    base += __shfl_sync(0xffffffffu, incl, 31);
  }
  return {p.batch, 0, 0, 0};
}
SGL_DEVICE uint32_t decode_attn_swizzle(int32_t row, int32_t chunk) {
  return static_cast<uint32_t>(row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4));
}
SGL_DEVICE float decode_attn_sigmoid(float x) {
  return __fdividef(1.0f, 1.0f + __expf(-x));
}
SGL_DEVICE float decode_attn_bf16_to_float(uint32_t pair, int32_t high) {
  return __uint_as_float(high ? (pair & 0xffff0000u) : (pair << 16));
}
SGL_DEVICE float decode_attn_round_to_bf16(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}
SGL_DEVICE float decode_attn_sum_squares(const float* x, int32_t leaf, uint32_t mask) {
  float pair[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    pair[i] = fmaf(x[2 * i], x[2 * i], __fmul_rn(x[2 * i + 1], x[2 * i + 1]));
  const auto fold_lanes = [mask](float value) {
    value = __fadd_rn(value, __shfl_xor_sync(mask, value, 4));
    value = __fadd_rn(value, __shfl_xor_sync(mask, value, 2));
    return __fadd_rn(value, __shfl_xor_sync(mask, value, 1));
  };
  if (leaf == 0) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      pair[i] = fold_lanes(pair[i]);
    return __fadd_rn(__fadd_rn(pair[0], pair[2]), __fadd_rn(pair[1], pair[3]));
  }
  const float low = __fadd_rn(pair[0], pair[1]), high = __fadd_rn(pair[2], pair[3]);
  if (leaf == 1) return __fadd_rn(fold_lanes(low), fold_lanes(high));
  return fold_lanes(__fadd_rn(low, high));
}
template <typename T>
SGL_DEVICE const T* after_pdl_wait(const T* ptr) {
  asm volatile("" : "+l"(ptr) : : "memory");
  return ptr;
}
SGL_DEVICE void decode_attn_prologue(const DecodeAttnParams& p, const bf16_t* qkv, int32_t req, int32_t head,
    bool with_kv, bool store, uint8_t* q_s, uint8_t* k_new_s, uint8_t* v_new_s) {
  using namespace device;
  constexpr int32_t kD = kDecodeAttnHeadDim;
  constexpr int32_t kRound = 6, kRowsPerPass = kDecodeAttnThreads / 8;
  const int32_t tid = threadIdx.x;
  const int32_t sub = tid & 7;
  const uint32_t row_mask = 0xFFu << ((tid & 31) & ~7);
  const int32_t num_rows = p.q_len * p.group;
  const int32_t num_tasks = num_rows + (with_kv ? 2 * p.q_len : 0);
  const bool has_rope = p.cos_sin != nullptr;
  struct Task {
    int32_t token, column;
    bool is_q, is_k;
  };
  const auto task_of = [&](int32_t task) {
    Task t;
    t.is_q = task < num_rows;
    t.is_k = !t.is_q && task < num_rows + p.q_len;
    if (t.is_q) {
      t.token = task / p.group;
      t.column = (head * p.group + task % p.group) * kD;
    } else if (t.is_k) {
      t.token = task - num_rows;
      t.column = (p.num_q_heads + head) * kD;
    } else {
      t.token = task - num_rows - p.q_len;
      t.column = (p.num_q_heads + p.num_kv_heads + head) * kD;
    }
    return t;
  };
#pragma unroll 1
  for (int32_t first = tid >> 3; first < num_tasks; first += kRound * kRowsPerPass) {
    uint4 raw[kRound];
    int64_t position[kRound], slot[kRound];
    float4 cos4[kRound], sin4[kRound];
#pragma unroll
    for (int32_t i = 0; i < kRound; ++i) {
      const int32_t task = first + i * kRowsPerPass;
      raw[i] = {};
      position[i] = slot[i] = 0;
      if (task >= num_tasks) continue;
      const Task t = task_of(task);
      const int64_t token_row = static_cast<int64_t>(req) * p.q_len + t.token;
      raw[i] = *reinterpret_cast<const uint4*>(qkv + token_row * p.qkv_stride + t.column + sub * 8);
      if (has_rope && (t.is_q || t.is_k)) position[i] = p.positions[token_row];
      if (store && !t.is_q) {
        slot[i] = p.loc_is_int32 ? static_cast<const int32_t*>(p.cache_loc)[token_row]
                                 : static_cast<const int64_t*>(p.cache_loc)[token_row];
      }
    }
    if (has_rope) {
#pragma unroll
      for (int32_t i = 0; i < kRound; ++i) {
        const float* table = p.cos_sin + position[i] * kD + sub * 4;
        cos4[i] = *reinterpret_cast<const float4*>(table);
        sin4[i] = *reinterpret_cast<const float4*>(table + kD / 2);
      }
    }
#pragma unroll
    for (int32_t i = 0; i < kRound; ++i) {
      const int32_t task = first + i * kRowsPerPass;
      if (task >= num_tasks) continue;
      const Task t = task_of(task);
      float x[8];
      const uint32_t words[4] = {raw[i].x, raw[i].y, raw[i].z, raw[i].w};
#pragma unroll
      for (int k = 0; k < 8; ++k)
        x[k] = decode_attn_bf16_to_float(words[k / 2], k & 1);
      if (t.is_q || t.is_k) {
        const float sum = decode_attn_sum_squares(x, p.norm_leaf, row_mask);
        const float rstd = ptx::rsqrt_approx(__fadd_rn(p.norm_eps, ptx::div_full(sum, static_cast<float>(kD))));
#pragma unroll
        for (int k = 0; k < 8; ++k)
          x[k] = decode_attn_round_to_bf16(__fmul_rn(rstd, x[k]));
        if (has_rope) {
          const float cos_v[4] = {cos4[i].x, cos4[i].y, cos4[i].z, cos4[i].w};
          const float sin_v[4] = {sin4[i].x, sin4[i].y, sin4[i].z, sin4[i].w};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float even = x[2 * k], odd = x[2 * k + 1];
            x[2 * k] = decode_attn_round_to_bf16(fmaf(even, cos_v[k], -__fmul_rn(odd, sin_v[k])));
            x[2 * k + 1] = decode_attn_round_to_bf16(fmaf(odd, cos_v[k], __fmul_rn(even, sin_v[k])));
          }
        }
      }
      const uint2 packed = {ptx::pack_e4m3x4(x[0], x[1], x[2], x[3]), ptx::pack_e4m3x4(x[4], x[5], x[6], x[7])};
      if (t.is_q) {
        *reinterpret_cast<uint2*>(q_s + decode_attn_swizzle(task, sub >> 1) + (sub & 1) * 8) = packed;
        continue;
      }
      *reinterpret_cast<uint2*>((t.is_k ? k_new_s : v_new_s) + t.token * kD + sub * 8) = packed;
      if (store && slot[i] != 0) {
        uint8_t* cache = t.is_k ? p.k_cache : p.v_cache;
        *reinterpret_cast<uint2*>(cache + slot[i] * p.cache_row_bytes + head * kD + sub * 8) = packed;
      }
    }
  }
}
SGL_DEVICE void decode_attn_store_pair(float2 g, bf16_t* out, float2 value, float rstd) {
  *reinterpret_cast<bf16x2_t*>(out) =
      __floats2bfloat162_rn(value.x * rstd * decode_attn_sigmoid(g.x), value.y * rstd * decode_attn_sigmoid(g.y));
}
SGL_DEVICE void decode_attn_store_pair(const bf16_t* gate, bf16_t* out, float2 value, float rstd) {
  decode_attn_store_pair(__bfloat1622float2(*reinterpret_cast<const bf16x2_t*>(gate)), out, value, rstd);
}
template <int32_t kStages, bool kSplit, bool kUsePDL>
__global__
__launch_bounds__(kDecodeAttnThreads, 3) void decode_attention_kernel(const __grid_constant__ DecodeAttnParams p) {
  using namespace device;
  static_assert(kStages >= 3);
  constexpr int32_t kD = kDecodeAttnHeadDim, kTileKeys = kDecodeAttnTileKeys, kTileBytes = kDecodeAttnTileBytes;
  constexpr int32_t kPageSlots = 2 * kStages;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* const tile_s = smem;
  uint8_t* const vt_s = tile_s + kStages * 2 * kTileBytes;
  uint8_t* const q_s = vt_s + 3 * kDecodeAttnVtBytes;
  uint8_t* const k_new_s = q_s + kTileBytes;
  uint8_t* const v_new_s = k_new_s + kDecodeAttnMaxRows * kD;
  int32_t* const page_s = reinterpret_cast<int32_t*>(v_new_s + kDecodeAttnMaxRows * kD);
  const int32_t head = blockIdx.y, cta = blockIdx.z * p.num_splits + blockIdx.x;
  const DecodeAttnSpan span = p.balanced ? decode_attn_balanced_span(p, cta)
                                         : DecodeAttnSpan{int32_t(blockIdx.z), int32_t(blockIdx.x), p.num_splits, cta - int32_t(blockIdx.x)};
  if (span.req >= p.batch) return;
  const int32_t split = span.split, req = span.req;
  const int32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int32_t g = lane >> 2, t = lane & 3;
  const int32_t num_rows = p.q_len * p.group;
  const int32_t num_keys = p.cache_seqlens[req];
  const int32_t first_new = num_keys - p.q_len;
  const int32_t first_key = p.window > 0 ? max(first_new - p.window + 1, 0) : 0;
  const int32_t num_tiles = (max(num_keys - first_key, 0) + kTileKeys - 1) / kTileKeys;
  const int32_t tile_begin = static_cast<int32_t>(static_cast<int64_t>(num_tiles) * split / span.count);
  const int32_t tile_end = static_cast<int32_t>(static_cast<int64_t>(num_tiles) * (split + 1) / span.count);
  const int32_t tiles = tile_end - tile_begin;
  const int32_t* page_row = p.page_table + static_cast<int64_t>(req) * p.page_table_stride;
  const uint8_t* k_src = p.k_cache + head * kD;
  const uint8_t* v_src = p.v_cache + head * kD;
  const int32_t page_mask = (1 << p.page_shift) - 1;
  const auto tile_first_key = [&](int32_t i) { return first_key + (tile_begin + i) * kTileKeys; };
  const auto issue_pages = [&](int32_t i) {
    if (i < tiles && tid < kTileKeys) {
      const int32_t pos = tile_first_key(i) + tid;
      const int32_t page = pos >> p.page_shift;
      const bool cached = pos < first_new && page < p.max_pages;
      ptx::cp_async_4(
          ptx::to_shared(page_s + (i % kPageSlots) * kTileKeys + tid), page_row + (cached ? page : 0), cached);
    }
  };
  const auto issue_tile = [&](int32_t i) {
    if (i >= tiles) return;
    const int32_t first = tile_first_key(i);
    uint8_t* k_tile = tile_s + (i % kStages) * 2 * kTileBytes;
    uint8_t* v_tile = k_tile + kTileBytes;
    const int32_t* pages = page_s + (i % kPageSlots) * kTileKeys;
    if (first + kTileKeys <= first_new) {
#pragma unroll
      for (int32_t r = 0; r < kTileBytes / 16 / kDecodeAttnThreads; ++r) {
        const int32_t key = (tid >> 2) + r * (kDecodeAttnThreads / 4), chunk = tid & 3;
        const uint32_t slot = (static_cast<uint32_t>(pages[key]) << p.page_shift) + ((first + key) & page_mask);
        const uint64_t at = static_cast<uint64_t>(slot) * static_cast<uint32_t>(p.cache_row_bytes) + chunk * 16;
        ptx::cp_async_16(ptx::to_shared(k_tile + decode_attn_swizzle(key, chunk)), k_src + at);
        ptx::cp_async_16(ptx::to_shared(v_tile + decode_attn_swizzle(key, chunk)), v_src + at);
      }
      return;
    }
#pragma unroll
    for (int32_t r = 0; r < kTileBytes / 16 / kDecodeAttnThreads; ++r) {
      const int32_t item = tid + kDecodeAttnThreads * r;
      const int32_t key = item >> 2, chunk = item & 3;
      const int32_t pos = first + key;
      const uint32_t offset = decode_attn_swizzle(key, chunk);
      if (pos < first_new) {
        const int64_t slot = (static_cast<int64_t>(pages[key]) << p.page_shift) + (pos & page_mask);
        ptx::cp_async_16(ptx::to_shared(k_tile + offset), k_src + slot * p.cache_row_bytes + chunk * 16);
        ptx::cp_async_16(ptx::to_shared(v_tile + offset), v_src + slot * p.cache_row_bytes + chunk * 16);
      } else {
        uint4 k_chunk = {}, v_chunk = {};
        if (pos < num_keys) {
          k_chunk = *reinterpret_cast<const uint4*>(k_new_s + (pos - first_new) * kD + chunk * 16);
          v_chunk = *reinterpret_cast<const uint4*>(v_new_s + (pos - first_new) * kD + chunk * 16);
        }
        *reinterpret_cast<uint4*>(k_tile + offset) = k_chunk;
        *reinterpret_cast<uint4*>(v_tile + offset) = v_chunk;
      }
    }
  };
#pragma unroll 1
  for (int32_t i = 0; i < kStages - 1; ++i) {
    issue_pages(i);
    ptx::cp_async_commit();
  }
  for (int32_t i = num_rows * 4 + tid; i < kTileBytes / 16; i += kDecodeAttnThreads) {
    reinterpret_cast<uint4*>(q_s)[i] = {};
  }
  if (tid < 3 * 8 * kTileKeys / 16) {
    const uint32_t ones = 0x38383838u;
    uint8_t* row = vt_s + (tid >> 5) * kDecodeAttnVtBytes + kTileBytes + (tid & 31) * 16;
    *reinterpret_cast<uint4*>(row) = {ones, ones, ones, ones};
  }
  PDLWaitPrimary<kUsePDL>();
  const bool reads_new = first_key + tile_end * kTileKeys > first_new;
  decode_attn_prologue(p, after_pdl_wait(p.qkv), req, head, split == 0 || reads_new, split == 0, q_s, k_new_s, v_new_s);
  ptx::cp_async_wait<0>();
  __syncthreads();
#pragma unroll 1
  for (int32_t i = 0; i < kStages - 1; ++i) {
    issue_pages(i + kStages - 1);
    issue_tile(i);
    ptx::cp_async_commit();
  }
  const int32_t row_a = 16 * warp + g, row_b = row_a + 8;
  const int32_t qpos_a = first_new + row_a / p.group, qpos_b = first_new + row_b / p.group;
  const float scale = p.softmax_scale_log2;
  float max_a = -INFINITY, max_b = -INFINITY;
  float acc_s[32];
  float acc_pv[36] = {};
  float acc_o[36] = {};
  float weight_a = 0.0f, weight_b = 0.0f;
  uint32_t p_frag[2][4] = {};
  const auto fold_tile = [&] {
#pragma unroll
    for (int32_t j = 0; j < 36; ++j)
      acc_o[j] = fmaf(acc_pv[j], j & 2 ? weight_b : weight_a, acc_o[j]);
  };
  const auto transpose_v = [&](int32_t i, int32_t buffer) {
    const uint8_t* v_tile = tile_s + (i % kStages) * 2 * kTileBytes + kTileBytes;
    uint8_t* vt = vt_s + buffer * kDecodeAttnVtBytes;
#pragma unroll
    for (int32_t step = 0; step < 2; ++step) {
      const int32_t key = 32 * step + lane;
      uint32_t r[4];
      ptx::ldmatrix_x4_trans(ptx::to_shared(v_tile + decode_attn_swizzle(key, warp)), r[0], r[1], r[2], r[3]);
      const int32_t dim = 16 * warp + 2 * g;
#pragma unroll
      for (int32_t h = 0; h < 2; ++h) {
        uint8_t* even_row = vt + decode_attn_swizzle(dim, 2 * step + h) + 4 * t;
        uint8_t* odd_row = vt + decode_attn_swizzle(dim + 1, 2 * step + h) + 4 * t;
        *reinterpret_cast<uint32_t*>(even_row) = ptx::byte_permute(r[2 * h], r[2 * h + 1], 0x6420);
        *reinterpret_cast<uint32_t*>(odd_row) = ptx::byte_permute(r[2 * h], r[2 * h + 1], 0x7531);
      }
    }
  };
  ptx::cp_async_wait<kStages - 2>();
  __syncthreads();
  transpose_v(0, 0);
#pragma unroll 1
  for (int32_t i = 0, vt_buffer = 0; i < tiles; ++i, vt_buffer = vt_buffer == 2 ? 0 : vt_buffer + 1) {
    ptx::cp_async_wait<kStages - 3>();
    ptx::fence_proxy_async();
    __syncthreads();
    const uint8_t* k_tile = tile_s + (i % kStages) * 2 * kTileBytes;
    const int32_t first = tile_first_key(i);
    ptx::wgmma_m64n64k64_e4m3_ss(acc_s, ptx::to_shared(q_s), ptx::to_shared(k_tile));
    issue_pages(i + 2 * kStages - 2);
    issue_tile(i + kStages - 1);
    ptx::cp_async_commit();
    transpose_v(i + 1, vt_buffer == 2 ? 0 : vt_buffer + 1);
    ptx::wgmma_wait<0>();
    ptx::fence_registers<32>(acc_s);
    ptx::fence_registers<36>(acc_pv);
    ptx::fence_registers<8>(&p_frag[0][0]);
    fold_tile();
    const bool all_visible =
        first + kTileKeys - 1 <= first_new && (p.window == 0 || first >= first_new + p.q_len - p.window);
    if (!all_visible) {
      const int32_t last_a = min(qpos_a, num_keys - 1) - first, last_b = min(qpos_b, num_keys - 1) - first;
      const int32_t start_a = p.window > 0 ? qpos_a - p.window + 1 - first : 0;
      const int32_t start_b = p.window > 0 ? qpos_b - p.window + 1 - first : 0;
#pragma unroll
      for (int32_t j = 0; j < 32; ++j) {
        const int32_t key = 8 * (j >> 2) + 2 * t + (j & 1);
        if (key < (j & 2 ? start_b : start_a) || key > (j & 2 ? last_b : last_a)) acc_s[j] = -INFINITY;
      }
    }
    float max_of_a[8], max_of_b[8];
#pragma unroll
    for (int32_t j = 0; j < 8; ++j) {
      max_of_a[j] = fmaxf(acc_s[4 * j], acc_s[4 * j + 1]);
      max_of_b[j] = fmaxf(acc_s[4 * j + 2], acc_s[4 * j + 3]);
    }
#pragma unroll
    for (int32_t width = 4; width > 0; width /= 2) {
#pragma unroll
      for (int32_t j = 0; j < width; ++j) {
        max_of_a[j] = fmaxf(max_of_a[j], max_of_a[j + width]);
        max_of_b[j] = fmaxf(max_of_b[j], max_of_b[j + width]);
      }
    }
#pragma unroll
    for (int32_t m = 1; m < 4; m *= 2) {
      max_of_a[0] = fmaxf(max_of_a[0], __shfl_xor_sync(0xffffffffu, max_of_a[0], m));
      max_of_b[0] = fmaxf(max_of_b[0], __shfl_xor_sync(0xffffffffu, max_of_b[0], m));
    }
    float tile_max_a = max_of_a[0] * scale, tile_max_b = max_of_b[0] * scale;
    if (__any_sync(0xffffffffu, tile_max_a > max_a || tile_max_b > max_b)) {
      const float new_a = fmaxf(max_a, tile_max_a), new_b = fmaxf(max_b, tile_max_b);
      const float rescale_a = max_a == -INFINITY ? 0.0f : ptx::exp2_approx(max_a - new_a);
      const float rescale_b = max_b == -INFINITY ? 0.0f : ptx::exp2_approx(max_b - new_b);
      max_a = new_a;
      max_b = new_b;
#pragma unroll
      for (int32_t j = 0; j < 36; ++j)
        acc_o[j] *= j & 2 ? rescale_b : rescale_a;
    }
    weight_a = tile_max_a == -INFINITY ? 0.0f : ptx::exp2_approx(tile_max_a - max_a);
    weight_b = tile_max_b == -INFINITY ? 0.0f : ptx::exp2_approx(tile_max_b - max_b);
    const float bias_a = kDecodeAttnProbOffset - (tile_max_a == -INFINITY ? 0.0f : tile_max_a);
    const float bias_b = kDecodeAttnProbOffset - (tile_max_b == -INFINITY ? 0.0f : tile_max_b);
#pragma unroll
    for (int32_t j = 0; j < 32; ++j)
      acc_s[j] = ptx::exp2_approx(fmaf(acc_s[j], scale, j & 2 ? bias_b : bias_a));
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const float* s = acc_s + 8 * (i >> 1) + 2 * (i & 1);
      p_frag[i >> 2][i & 3] = ptx::pack_e4m3x4(s[0], s[1], s[4], s[5]);
    }
    ptx::wgmma_m64n72k64_e4m3_rs(acc_pv, p_frag, ptx::to_shared(vt_s + vt_buffer * kDecodeAttnVtBytes));
  }
  ptx::wgmma_wait<0>();
  ptx::fence_registers<36>(acc_pv);
  ptx::fence_registers<8>(&p_frag[0][0]);
  fold_tile();
  PDLTriggerSecondary<kUsePDL>();
  const float sum_a = acc_o[32], sum_b = acc_o[34];
  const float inv_a = sum_a > 0.0f ? 1.0f / sum_a : 0.0f, inv_b = sum_b > 0.0f ? 1.0f / sum_b : 0.0f;
  float2 value_a[8], value_b[8];
  float squares_a = 0.0f, squares_b = 0.0f;
#pragma unroll
  for (int32_t j = 0; j < 8; ++j) {
    value_a[j] = make_float2(acc_o[4 * j] * inv_a, acc_o[4 * j + 1] * inv_a);
    value_b[j] = make_float2(acc_o[4 * j + 2] * inv_b, acc_o[4 * j + 3] * inv_b);
    squares_a = fmaf(value_a[j].x, value_a[j].x, fmaf(value_a[j].y, value_a[j].y, squares_a));
    squares_b = fmaf(value_b[j].x, value_b[j].x, fmaf(value_b[j].y, value_b[j].y, squares_b));
  }
  if constexpr (kSplit) {
    const int64_t partial = static_cast<int64_t>(head) * p.batch * p.num_splits + cta;
    float* out_rows = p.partial_out + partial * (kDecodeAttnMaxRows * kD);
    float* lse_rows = p.partial_lse + partial * kDecodeAttnMaxRows;
    if (p.balanced && split == 0 && head == 0 && tid < 2) p.split_info[2 * req + tid] = tid ? span.count : span.first;
#pragma unroll
    for (int32_t j = 0; j < 8; ++j) {
      if (row_a < num_rows) *reinterpret_cast<float2*>(out_rows + row_a * kD + 8 * j + 2 * t) = value_a[j];
      if (row_b < num_rows) *reinterpret_cast<float2*>(out_rows + row_b * kD + 8 * j + 2 * t) = value_b[j];
    }
    if (t == 0) {
      if (row_a < num_rows) lse_rows[row_a] = sum_a > 0.0f ? max_a + __log2f(sum_a) : -INFINITY;
      if (row_b < num_rows) lse_rows[row_b] = sum_b > 0.0f ? max_b + __log2f(sum_b) : -INFINITY;
    }
  } else {
#pragma unroll
    for (int32_t m = 1; m < 4; m *= 2) {
      squares_a += __shfl_xor_sync(0xffffffffu, squares_a, m);
      squares_b += __shfl_xor_sync(0xffffffffu, squares_b, m);
    }
    const float rstd_a = rsqrtf(squares_a / static_cast<float>(kD) + p.norm_eps);
    const float rstd_b = rsqrtf(squares_b / static_cast<float>(kD) + p.norm_eps);
    const int32_t gate_column = (p.num_q_heads + 2 * p.num_kv_heads) * kD;
#pragma unroll
    for (int32_t r = 0; r < 2; ++r) {
      const int32_t row = r == 0 ? row_a : row_b;
      if (row >= num_rows) continue;
      const int64_t token_row = static_cast<int64_t>(req) * p.q_len + row / p.group;
      const int32_t column = (head * p.group + row % p.group) * kD + 2 * t;
      const bf16_t* gate = p.qkv + token_row * p.qkv_stride + gate_column + column;
      bf16_t* out = p.out + token_row * (p.num_q_heads * kD) + column;
#pragma unroll
      for (int32_t j = 0; j < 8; ++j)
        decode_attn_store_pair(gate + 8 * j, out + 8 * j, r == 0 ? value_a[j] : value_b[j], r == 0 ? rstd_a : rstd_b);
    }
  }
}
template <bool kUsePDL>
__global__ void decode_attention_combine_kernel(const __grid_constant__ DecodeAttnParams p) {
  using namespace device;
  constexpr int32_t kD = kDecodeAttnHeadDim;
  PDLWaitPrimary<kUsePDL>();
  const int32_t rows_per_unit = p.q_len * p.group;
  const int64_t row_id = static_cast<int64_t>(blockIdx.x) * (blockDim.x / kWarpThreads) + threadIdx.x / kWarpThreads;
  if (row_id >= static_cast<int64_t>(p.batch) * p.num_kv_heads * rows_per_unit) return;
  const int32_t lane = threadIdx.x % kWarpThreads;
  const int64_t unit = row_id / rows_per_unit;
  const int32_t row = static_cast<int32_t>(row_id % rows_per_unit);
  const int32_t req = static_cast<int32_t>(unit / p.num_kv_heads), head = static_cast<int32_t>(unit % p.num_kv_heads);
  const int64_t token_row = static_cast<int64_t>(req) * p.q_len + row / p.group;
  const int32_t column = (head * p.group + row % p.group) * kD + 2 * lane;
  const float2 gate = __bfloat1622float2(*reinterpret_cast<const bf16x2_t*>(
      after_pdl_wait(p.qkv) + token_row * p.qkv_stride + (p.num_q_heads + 2 * p.num_kv_heads) * kD + column));
  int32_t first = req * p.num_splits, count = p.num_splits;
  if (p.balanced) {
    const int32_t* info = after_pdl_wait(p.split_info) + 2 * req;
    first = info[0];
    count = info[1];
  }
  const int64_t slot = static_cast<int64_t>(head) * p.batch * p.num_splits + first;
  const float* out_rows = after_pdl_wait(p.partial_out) + slot * (kDecodeAttnMaxRows * kD) + row * kD + 2 * lane;
  const float* lse_rows = after_pdl_wait(p.partial_lse) + slot * kDecodeAttnMaxRows + row;
  float max_lse = -INFINITY, weight_sum = 0.0f;
  float2 acc = {};
  const auto merge = [&](float lse, float2 value) {
    if (lse > max_lse) {
      const float rescale = max_lse == -INFINITY ? 0.0f : ptx::exp2_approx(max_lse - lse);
      weight_sum *= rescale;
      acc.x *= rescale;
      acc.y *= rescale;
      max_lse = lse;
    }
    const float weight = lse == -INFINITY ? 0.0f : ptx::exp2_approx(lse - max_lse);
    weight_sum += weight;
    acc.x = fmaf(weight, value.x, acc.x);
    acc.y = fmaf(weight, value.y, acc.y);
  };
  const auto partial = [&](int32_t split) {
    return *reinterpret_cast<const float2*>(out_rows + split * (kDecodeAttnMaxRows * kD));
  };
  constexpr int32_t kBatch = 8;
  int32_t split = 0;
  for (; split + kBatch <= count; split += kBatch) {
    float lses[kBatch];
    float2 values[kBatch];
#pragma unroll
    for (int32_t k = 0; k < kBatch; ++k) {
      lses[k] = lse_rows[(split + k) * kDecodeAttnMaxRows];
      values[k] = partial(split + k);
    }
#pragma unroll
    for (int32_t k = 0; k < kBatch; ++k)
      merge(lses[k], values[k]);
  }
#pragma unroll 4
  for (; split < count; ++split)
    merge(lse_rows[split * kDecodeAttnMaxRows], partial(split));
  const float inv = weight_sum > 0.0f ? 1.0f / weight_sum : 0.0f;
  acc.x *= inv;
  acc.y *= inv;
  float squares = fmaf(acc.x, acc.x, acc.y * acc.y);
#pragma unroll
  for (int32_t offset = 16; offset > 0; offset >>= 1)
    squares += __shfl_xor_sync(0xffffffffu, squares, offset);
  const float rstd = rsqrtf(squares / static_cast<float>(kD) + p.norm_eps);
  decode_attn_store_pair(gate, p.out + token_row * (p.num_q_heads * kD) + column, acc, rstd);
}
template <int32_t kStages, bool kUsePDL>
struct DecodeAttentionKernel {
  static constexpr std::size_t kSmemBytes = kStages * 2 * kDecodeAttnTileBytes + 3 * kDecodeAttnVtBytes +
                                            kDecodeAttnTileBytes + 2 * kDecodeAttnMaxRows * kDecodeAttnHeadDim +
                                            2 * kStages * kDecodeAttnTileKeys * sizeof(int32_t);
  static void
  run(const tvm::ffi::TensorView qkv, const tvm::ffi::Optional<tvm::ffi::TensorView> positions,
      const tvm::ffi::Optional<tvm::ffi::TensorView> cos_sin, const tvm::ffi::TensorView cache_loc,
      const tvm::ffi::TensorView cache_seqlens, const tvm::ffi::TensorView page_table,
      const tvm::ffi::TensorView k_cache, const tvm::ffi::TensorView v_cache, const tvm::ffi::TensorView out,
      int64_t num_q_heads, int64_t num_kv_heads, int64_t page_size, int64_t window, int64_t num_splits,
      int64_t balanced, int64_t norm_leaf, double norm_eps, double softmax_scale) {
    using namespace host;
    constexpr int64_t kD = kDecodeAttnHeadDim;
    auto T = SymbolicSize{"num_tokens"};
    auto B = SymbolicSize{"batch"};
    auto W = SymbolicSize{"qkv_width"};
    auto QS = SymbolicSize{"qkv_stride"};
    auto P = SymbolicSize{"max_pages"};
    auto PS = SymbolicSize{"page_table_stride"};
    auto N = SymbolicSize{"num_slots"};
    auto M = SymbolicSize{"max_position"};
    auto device_ = SymbolicDevice{};
    auto loc_dtype = SymbolicDType{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({T, W}).with_strides({QS, 1}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(
        qkv);
    TensorMatcher({T, num_q_heads * kD}).with_dtype<bf16_t>().with_device(device_).verify(out);
    TensorMatcher({T}).with_dtype<int32_t, int64_t>(loc_dtype).with_device(device_).verify(cache_loc);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(cache_seqlens);
    TensorMatcher({B, P}).with_strides({PS, 1}).with_dtype<int32_t>().with_device(device_).verify(page_table);
    TensorMatcher({N, num_kv_heads * kD})
        .with_dtype<uint8_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(k_cache)
        .verify(v_cache);
    CHECK_HOST(positions.has_value() == cos_sin.has_value()) << "RoPE needs both positions and cos_sin";
    if (cos_sin.has_value()) {
      TensorMatcher({T}).with_dtype<int64_t>().with_device(device_).verify(positions.value());
      TensorMatcher({M, kD}).with_dtype<float>().with_device(device_).ensure_alignment(16).verify(cos_sin.value());
    }
    const int64_t num_tokens = T.unwrap(), batch = B.unwrap();
    if (num_tokens == 0) return;
    CHECK_HOST(num_kv_heads > 0 && num_q_heads % num_kv_heads == 0) << "query heads must group over KV heads";
    CHECK_HOST(batch > 0 && num_tokens % batch == 0) << "every request needs the same number of new tokens";
    const int64_t q_len = num_tokens / batch, group = num_q_heads / num_kv_heads;
    CHECK_HOST(q_len * group <= kDecodeAttnMaxRows)
        << "q_len * (num_q_heads / num_kv_heads) = " << q_len * group << " exceeds " << kDecodeAttnMaxRows;
    CHECK_HOST(W.unwrap() >= (2 * num_q_heads + 2 * num_kv_heads) * kD) << "qkv rows must hold q, k, v and the gate";
    CHECK_HOST(page_size > 0 && (page_size & (page_size - 1)) == 0) << "page_size must be a power of two";
    CHECK_HOST(num_splits >= 1 && window >= 0 && norm_leaf >= 0 && norm_leaf <= 2);
    const DLDevice device = device_.unwrap();
    const bool is_split = num_splits > 1;
    tvm::ffi::Tensor workspace;
    const int64_t num_partials = batch * num_kv_heads * num_splits;
    if (is_split)
      workspace = ffi::alloc_workspace_tensor(
          num_partials * kDecodeAttnMaxRows * (kD + 1) * sizeof(float) + batch * 2 * sizeof(int32_t), device);
    float* const partial_out = is_split ? static_cast<float*>(workspace.data_ptr()) : nullptr;
    const auto params = DecodeAttnParams{
        .qkv = static_cast<const bf16_t*>(qkv.data_ptr()),
        .positions = cos_sin.has_value() ? static_cast<const int64_t*>(positions.value().data_ptr()) : nullptr,
        .cos_sin = cos_sin.has_value() ? static_cast<const float*>(cos_sin.value().data_ptr()) : nullptr,
        .cache_loc = cache_loc.data_ptr(),
        .cache_seqlens = static_cast<const int32_t*>(cache_seqlens.data_ptr()),
        .page_table = static_cast<const int32_t*>(page_table.data_ptr()),
        .k_cache = static_cast<uint8_t*>(k_cache.data_ptr()),
        .v_cache = static_cast<uint8_t*>(v_cache.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .partial_out = partial_out,
        .partial_lse = is_split ? partial_out + num_partials * kDecodeAttnMaxRows * kD : nullptr,
        .qkv_stride = QS.unwrap(),
        .page_table_stride = PS.unwrap(),
        .cache_row_bytes = num_kv_heads * kD,
        .batch = static_cast<int32_t>(batch),
        .num_q_heads = static_cast<int32_t>(num_q_heads),
        .num_kv_heads = static_cast<int32_t>(num_kv_heads),
        .group = static_cast<int32_t>(group),
        .q_len = static_cast<int32_t>(q_len),
        .page_shift = static_cast<int32_t>(std::countr_zero(static_cast<uint64_t>(page_size))),
        .max_pages = static_cast<int32_t>(P.unwrap()),
        .window = static_cast<int32_t>(window),
        .num_splits = static_cast<int32_t>(num_splits),
        .norm_leaf = static_cast<int32_t>(norm_leaf),
        .loc_is_int32 = loc_dtype.is_type<int32_t>(),
        .balanced = balanced != 0 && is_split && window == 0 && batch > 1,
        .split_info =
            is_split ? reinterpret_cast<int32_t*>(partial_out + num_partials * kDecodeAttnMaxRows * (kD + 1)) : nullptr,
        .norm_eps = static_cast<float>(norm_eps),
        .softmax_scale_log2 = static_cast<float>(softmax_scale * 1.4426950408889634),
    };
    const dim3 grid(
        static_cast<uint32_t>(num_splits), static_cast<uint32_t>(num_kv_heads), static_cast<uint32_t>(batch));
    const auto launch = [&](auto split) {
      constexpr auto kernel = decode_attention_kernel<kStages, decltype(split)::value, kUsePDL>;
      runtime::set_max_dynamic_smem_per_device<kernel>(device, kSmemBytes);
      LaunchKernel(grid, kDecodeAttnThreads, device, kSmemBytes).config({.use_pdl = kUsePDL})(kernel, params);
    };
    if (is_split) {
      launch(std::true_type{});
      constexpr uint32_t kCombineThreads = 128;
      const int64_t num_rows = batch * num_kv_heads * q_len * group;
      const auto blocks = static_cast<uint32_t>(div_ceil(num_rows, kCombineThreads / device::kWarpThreads));
      LaunchKernel(blocks, kCombineThreads, device)
          .config({.use_pdl = kUsePDL})(decode_attention_combine_kernel<kUsePDL>, params);
    } else {
      launch(std::false_type{});
    }
  }
};
}
