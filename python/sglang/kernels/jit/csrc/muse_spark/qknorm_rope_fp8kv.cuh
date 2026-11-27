#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/utils.h>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
namespace sglang {
namespace muse_qknorm_fp8 {
inline constexpr int kHeadDim = 64;
inline constexpr int kLanesPerHead = 8;  // 8 bf16 (16B) per lane => 64 elems
inline constexpr float kFp8Max = 448.0f;
struct QkNormRopeFp8Params {
  const __nv_bfloat16* __restrict__ qkv;
  void* __restrict__ q_out;
  void* __restrict__ k_out;
  const int64_t* __restrict__ positions;
  const int32_t* __restrict__ pos_i32;
  const float* __restrict__ cos_sin;
  uint8_t* __restrict__ k_cache_fp8;
  uint8_t* __restrict__ v_cache_fp8;
  __nv_bfloat16* __restrict__ k_cache_bf16;
  __nv_bfloat16* __restrict__ v_cache_bf16;
  const int64_t* __restrict__ loc_i64;
  const int32_t* __restrict__ loc_i32;
  int64_t stride_qkv;
  int num_tokens;
  int num_q_heads;
  int num_kv_heads;
  float eps;
  bool pos_is_i32;
  bool loc_is_i32;
};
__device__ __forceinline__ uint16_t f32x2_to_e4m3x2_clamped(float f0, float f1) {
  uint16_t packed = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(f1), "f"(f0));
#else
  f0 = fminf(fmaxf(f0, -kFp8Max), kFp8Max);
  f1 = fminf(fmaxf(f1, -kFp8Max), kFp8Max);
  const __nv_fp8x2_e4m3 v(make_float2(f0, f1));
  packed = *reinterpret_cast<const uint16_t*>(&v);
#endif
  return packed;
}
__device__ __forceinline__ float bf16_round_f32(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}
__device__ __forceinline__ void store_fp8x8(uint8_t* dst, int64_t elem, const float vals[8]) {
  uint16_t out[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) out[i] = f32x2_to_e4m3x2_clamped(vals[2 * i], vals[2 * i + 1]);
  uint64_t packed = 0;
  memcpy(&packed, out, sizeof(packed));
  *reinterpret_cast<uint64_t*>(dst + elem) = packed;
}
__device__ __forceinline__ void store_bf16x8(__nv_bfloat16* dst, int64_t elem, const float vals[8]) {
  __nv_bfloat162 out[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) out[i] = __floats2bfloat162_rn(vals[2 * i], vals[2 * i + 1]);
  uint4 packed;
  memcpy(&packed, out, sizeof(packed));
  *reinterpret_cast<uint4*>(dst + elem) = packed;
}
template <bool kHasRope, bool kHasKvStore, bool kFp8KvStore, bool kFp8QOut, bool kUsePDL>
__global__ void __launch_bounds__(256)
    qknorm_rope_fp8_kernel(const __grid_constant__ QkNormRopeFp8Params p) {
  using namespace device;
  const int total_heads =
      kHasKvStore ? (p.num_q_heads + 2 * p.num_kv_heads) : (p.num_q_heads + p.num_kv_heads);
  const int total_rows = p.num_tokens * total_heads;
  const int heads_per_block = blockDim.x / kLanesPerHead;
  const int sublane = threadIdx.x % kLanesPerHead;
  const int row_idx = blockIdx.x * heads_per_block + (threadIdx.x / kLanesPerHead);
  PDLWaitPrimary<kUsePDL>();
  const bool row_valid = (row_idx < total_rows);
  int token = 0, head = 0;
  bool is_q = false, is_k = false, is_v = false;
  float vals[8];
  float sum_sq = 0.0f;
  if (row_valid) {
    token = row_idx / total_heads;
    head = row_idx - token * total_heads;
    is_q = head < p.num_q_heads;
    is_k = (head >= p.num_q_heads) && (head < p.num_q_heads + p.num_kv_heads);
    is_v = kHasKvStore && (head >= p.num_q_heads + p.num_kv_heads);
    const __nv_bfloat16* src_ptr =
        p.qkv + static_cast<int64_t>(token) * p.stride_qkv + head * kHeadDim + sublane * 8;
    const uint4 raw_vec = *reinterpret_cast<const uint4*>(src_ptr);
    __nv_bfloat162 raw_pairs[4];
    memcpy(raw_pairs, &raw_vec, sizeof(raw_vec));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f2 = __bfloat1622float2(raw_pairs[i]);
      vals[2 * i + 0] = f2.x;
      vals[2 * i + 1] = f2.y;
      sum_sq = fmaf(f2.x, f2.x, sum_sq);
      sum_sq = fmaf(f2.y, f2.y, sum_sq);
    }
  }
  sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, 4);
  sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, 2);
  sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, 1);
  if (!row_valid) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }
  if (!is_v) {
    const float rstd = rsqrtf(sum_sq * (1.0f / 64.0f) + p.eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) vals[i] *= rstd;
    if constexpr (kHasRope) {
      int64_t pos = p.pos_is_i32 ? static_cast<int64_t>(p.pos_i32[token]) : p.positions[token];
      if (pos < 0) pos = 0;
      const float* cs_base = p.cos_sin + pos * kHeadDim;
      const float4 cos4 = *reinterpret_cast<const float4*>(cs_base + sublane * 4);
      const float4 sin4 = *reinterpret_cast<const float4*>(cs_base + 32 + sublane * 4);
      const float c_arr[4] = {cos4.x, cos4.y, cos4.z, cos4.w};
      const float s_arr[4] = {sin4.x, sin4.y, sin4.z, sin4.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float xe = bf16_round_f32(vals[2 * i + 0]);
        const float xo = bf16_round_f32(vals[2 * i + 1]);
        vals[2 * i + 0] = xe * c_arr[i] - xo * s_arr[i];
        vals[2 * i + 1] = xe * s_arr[i] + xo * c_arr[i];
      }
    }
    if constexpr (kFp8KvStore || kFp8QOut) {
#pragma unroll
      for (int i = 0; i < 8; ++i) vals[i] = bf16_round_f32(vals[i]);
    }
  }
  if constexpr (kHasKvStore) {
    if (is_k || is_v) {
      const int64_t loc = p.loc_is_i32 ? static_cast<int64_t>(p.loc_i32[token]) : p.loc_i64[token];
      if (loc > 0) {
        const int kv_h = is_v ? (head - p.num_q_heads - p.num_kv_heads) : (head - p.num_q_heads);
        const int64_t dst_elem =
            loc * (static_cast<int64_t>(p.num_kv_heads) * kHeadDim) + kv_h * kHeadDim + sublane * 8;
        if constexpr (kFp8KvStore) {
          store_fp8x8(is_v ? p.v_cache_fp8 : p.k_cache_fp8, dst_elem, vals);
        } else {
          store_bf16x8(is_v ? p.v_cache_bf16 : p.k_cache_bf16, dst_elem, vals);
        }
      }
    }
  }
  if (is_q) {
    const int64_t q_elem =
        (static_cast<int64_t>(token) * p.num_q_heads + head) * kHeadDim + sublane * 8;
    if constexpr (kFp8QOut) {
      store_fp8x8(static_cast<uint8_t*>(p.q_out), q_elem, vals);
    } else {
      store_bf16x8(static_cast<__nv_bfloat16*>(p.q_out), q_elem, vals);
    }
  } else if (is_k && p.k_out != nullptr) {
    const int64_t k_elem =
        (static_cast<int64_t>(token) * p.num_kv_heads + (head - p.num_q_heads)) * kHeadDim + sublane * 8;
    store_bf16x8(static_cast<__nv_bfloat16*>(p.k_out), k_elem, vals);
  }
  PDLTriggerSecondary<kUsePDL>();
}
template <bool kHasRope, bool kHasKvStore, bool kFp8KvStore, bool kFp8QOut, bool kUsePDL>
void launch_qknorm_rope_fp8(
    tvm::ffi::TensorView qkv,
    tvm::ffi::TensorView q_out,
    tvm::ffi::Optional<tvm::ffi::TensorView> k_out,
    tvm::ffi::Optional<tvm::ffi::TensorView> positions,
    tvm::ffi::Optional<tvm::ffi::TensorView> cos_sin,
    tvm::ffi::Optional<tvm::ffi::TensorView> k_cache,
    tvm::ffi::Optional<tvm::ffi::TensorView> v_cache,
    tvm::ffi::Optional<tvm::ffi::TensorView> cache_loc,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    double eps) {
  using namespace host;
  const DLDevice dev = qkv.device();
  const int num_tokens = static_cast<int>(qkv.size(0));
  if (num_tokens == 0) return;
  RuntimeCheck(qkv.stride(1) == 1 && q_out.stride(q_out.ndim() - 1) == 1, "qknorm_rope_fp8kv contiguous");
  QkNormRopeFp8Params p{};
  p.qkv = static_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.q_out = q_out.data_ptr();
  p.k_out = k_out.has_value() ? k_out.value().data_ptr() : nullptr;
  p.stride_qkv = qkv.stride(0);
  p.num_tokens = num_tokens;
  p.num_q_heads = static_cast<int>(num_q_heads);
  p.num_kv_heads = static_cast<int>(num_kv_heads);
  p.eps = static_cast<float>(eps);
  if constexpr (kHasRope) {
    const auto& pos_tv = positions.value();
    p.pos_is_i32 = (pos_tv.dtype().bits == 32);
    p.positions = static_cast<const int64_t*>(pos_tv.data_ptr());
    p.pos_i32 = static_cast<const int32_t*>(pos_tv.data_ptr());
    p.cos_sin = static_cast<const float*>(cos_sin.value().data_ptr());
  }
  if constexpr (kHasKvStore) {
    const auto& loc_tv = cache_loc.value();
    p.loc_is_i32 = (loc_tv.dtype().bits == 32);
    p.loc_i64 = static_cast<const int64_t*>(loc_tv.data_ptr());
    p.loc_i32 = static_cast<const int32_t*>(loc_tv.data_ptr());
    p.k_cache_fp8 = static_cast<uint8_t*>(k_cache.value().data_ptr());
    p.v_cache_fp8 = static_cast<uint8_t*>(v_cache.value().data_ptr());
    p.k_cache_bf16 = static_cast<__nv_bfloat16*>(k_cache.value().data_ptr());
    p.v_cache_bf16 = static_cast<__nv_bfloat16*>(v_cache.value().data_ptr());
  }
  const int total_heads =
      kHasKvStore ? (p.num_q_heads + 2 * p.num_kv_heads) : (p.num_q_heads + p.num_kv_heads);
  const int total_rows = num_tokens * total_heads;
  const int block = (total_rows <= 640) ? 64 : 256;
  const int heads_per_block = block / kLanesPerHead;
  const dim3 grid(static_cast<unsigned>((total_rows + heads_per_block - 1) / heads_per_block));
  if constexpr (kUsePDL) {
    if (grid.x <= 1024u) {
      LaunchKernel(grid, block, dev, 0)
          .enable_pdl(true)(
              qknorm_rope_fp8_kernel<kHasRope, kHasKvStore, kFp8KvStore, kFp8QOut, true>, p);
      return;
    }
  }
  LaunchKernel(grid, block, dev, 0)
      .enable_pdl(false)(
          qknorm_rope_fp8_kernel<kHasRope, kHasKvStore, kFp8KvStore, kFp8QOut, false>, p);
}
}  // namespace muse_qknorm_fp8
template <bool kHasRope, bool kHasKvStore, bool kFp8KvStore, bool kFp8QOut, bool kUsePDL>
struct MuseSparkQkNormRopeFp8 {
  static void run(
      tvm::ffi::TensorView qkv, tvm::ffi::TensorView qo,
      tvm::ffi::Optional<tvm::ffi::TensorView> ko, tvm::ffi::Optional<tvm::ffi::TensorView> pos,
      tvm::ffi::Optional<tvm::ffi::TensorView> cs, tvm::ffi::Optional<tvm::ffi::TensorView> kc,
      tvm::ffi::Optional<tvm::ffi::TensorView> vc, tvm::ffi::Optional<tvm::ffi::TensorView> loc,
      int64_t hq, int64_t hkv, double eps) {
    muse_qknorm_fp8::launch_qknorm_rope_fp8<kHasRope, kHasKvStore, kFp8KvStore, kFp8QOut, kUsePDL>(
        qkv, qo, ko, pos, cs, kc, vc, loc, hq, hkv, eps);
  }
};
}  // namespace sglang
