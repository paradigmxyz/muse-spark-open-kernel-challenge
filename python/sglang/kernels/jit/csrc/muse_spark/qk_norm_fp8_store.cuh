/**
 * \brief Prefill QK-norm with RoPE that writes the FP8 forms where it makes them.
 *
 * qkv: [T, >= (kQHeads + 2 * kKvHeads) * 64] bf16, any row stride: Q, K and V.
 * q_out: [T, kQHeads * 64] FP8: fp8(bf16(rope(bf16(rms_norm(q))))).
 * k_cache, v_cache: [N, kKvHeads * 64] FP8 pool rows; row loc[t] gets the same form
 * of K and fp8(v). Slot zero is the reserved padding slot: skipped.
 *
 * One launch for what a prefill forward otherwise does in five (the norm that writes
 * bf16 Q and K, three casts that read them back, the cache store), with the same
 * values: only the order of a row's FP32 sum of squares differs. A thread takes
 * 64 / kLanes elements of a head row; rows are numbered over the whole forward
 * (token * heads + head), so any head counts run in kThreads-thread blocks.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

struct QkNormFp8StoreParams {
  const char* qkv;
  const int64_t* positions;
  const float* cos_sin;
  const void* loc;
  uint8_t* q_out;
  uint8_t* k_cache;
  uint8_t* v_cache;
  int64_t stride_bytes;
  uint64_t cache_rows;
  float eps;
  uint32_t num_rows;
};

namespace qk_norm_fp8 {

SGL_DEVICE float bf16_rn(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
SGL_DEVICE uint32_t bf16_bits(float x) { return __bfloat16_as_ushort(__float2bfloat16_rn(x)); }

/**
 * \brief torch's CUDA BF16 -> FP8 E4M3 cast of the bf16 value with bits `h`, exact for
 * all 65536 of them: nearest-even to four significant bits, to steps of 2^-9 under
 * 2^-6, +-448 for everything larger (infinities too); 0x7F for a NaN of either sign.
 *
 * `big` is 2^20 times the value's binade (2^-6's for anything smaller), so the FP32
 * sum |x| + big rounds |x| to that binade's FP8 step, nearest-even, and leaves the
 * count of steps in the sum's low mantissa bits.
 */
SGL_DEVICE uint32_t e4m3(uint32_t h) {
  const uint32_t f = h << 16;  // the value's FP32 bits
  const uint32_t e = max(f & 0x7F800000u, 0x3C800000u);
  const uint32_t big = e + (20u << 23);
  // A NaN stays one through the sum, whose bits are then above infinity's.
  const uint32_t s = __float_as_uint(fabsf(__uint_as_float(f)) + __uint_as_float(big));
  const uint32_t mag = min(s - big + (e >> 20) - 968u, 0x7Eu);
  return s > 0x7F800000u ? 0x7Fu : (mag | ((h >> 8) & 0x80u));
}

}  // namespace qk_norm_fp8

template <int kQHeads, int kKvHeads, int kLanes, int kThreads, bool kRope, bool kUsePDL, typename TLoc>
__global__ void __launch_bounds__(kThreads)
    qk_norm_fp8_store_kernel(const __grid_constant__ QkNormFp8StoreParams params) {
  using namespace qk_norm_fp8;
  constexpr uint32_t kDim = 64;
  constexpr uint32_t kElems = kDim / kLanes;  // per thread: 16 (32 bytes in, 16 out) or 8
  constexpr uint32_t kWords = kElems / 2;
  constexpr uint32_t kRows = kQHeads + 2 * kKvHeads;
  static_assert(kLanes == 8 || kLanes == 4, "a thread loads whole 16-byte vectors");
  static_assert(kThreads % 32 == 0 && kThreads <= 1024, "whole warps: the row sum is a warp shuffle");

  const uint32_t row = blockIdx.x * (kThreads / kLanes) + threadIdx.x / kLanes;
  const uint32_t lane = threadIdx.x % kLanes;
  const uint32_t token = row / kRows;
  const uint32_t head = row % kRows;  // Q heads, then K heads, then V heads, as in qkv
  const bool live = row < params.num_rows;
  const bool is_q = head < kQHeads;
  const bool is_v = head >= kQHeads + kKvHeads;

  device::PDLWaitPrimary<kUsePDL>();
  // Every load is issued here: after the wait and ahead of the arithmetic.
  uint32_t words[kWords];
  float c[kWords], s[kWords];
  int64_t slot = 0;
  const char* src = params.qkv + int64_t(token) * params.stride_bytes + (head * kDim + lane * kElems) * 2;
#pragma unroll
  for (uint32_t i = 0; i < kWords / 4; ++i) {
    uint4 raw = make_uint4(0u, 0u, 0u, 0u);
    if (live) raw = ((const uint4*)(src))[i];
    words[4 * i] = raw.x, words[4 * i + 1] = raw.y, words[4 * i + 2] = raw.z, words[4 * i + 3] = raw.w;
  }
  if (live) {
    if constexpr (kRope) {
      // Pairs (2f, 2f + 1) turn by frequency f; cos_sin rows hold cos then sin halves.
      const float* cs = params.cos_sin + params.positions[token] * kDim + lane * kWords;
#pragma unroll
      for (uint32_t j = 0; j < kWords / 4; ++j) {
        const float4 c4 = ((const float4*)(cs))[j];
        const float4 s4 = ((const float4*)(cs + kDim / 2))[j];
        c[4 * j] = c4.x, c[4 * j + 1] = c4.y, c[4 * j + 2] = c4.z, c[4 * j + 3] = c4.w;
        s[4 * j] = s4.x, s[4 * j + 1] = s4.y, s[4 * j + 2] = s4.z, s[4 * j + 3] = s4.w;
      }
    }
    if (!is_q) slot = ((const TLoc*)(params.loc))[token];
  }

  float x[kElems];
  float sum_sq = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < kWords; ++i) {
    x[2 * i] = __uint_as_float(words[i] << 16);
    x[2 * i + 1] = __uint_as_float(words[i] & 0xFFFF0000u);
    sum_sq = fmaf(x[2 * i], x[2 * i], sum_sq);
    sum_sq = fmaf(x[2 * i + 1], x[2 * i + 1], sum_sq);
  }
  // Rows past the end stay for the shuffle: its full mask needs the whole warp.
#pragma unroll
  for (uint32_t m = 1; m < kLanes; m <<= 1) sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, m);
  if (!live) return;

  uint32_t h[kElems];
  const float rstd = rsqrtf(sum_sq / kDim + params.eps);
#pragma unroll
  for (uint32_t i = 0; i < kWords; ++i) {
    if (is_v) {
      h[2 * i] = words[i] & 0xFFFFu;
      h[2 * i + 1] = words[i] >> 16;
    } else if constexpr (kRope) {
      const float a = bf16_rn(x[2 * i] * rstd), b = bf16_rn(x[2 * i + 1] * rstd);
      h[2 * i] = bf16_bits(a * c[i] - b * s[i]);
      h[2 * i + 1] = bf16_bits(a * s[i] + b * c[i]);
    } else {
      h[2 * i] = bf16_bits(x[2 * i] * rstd);
      h[2 * i + 1] = bf16_bits(x[2 * i + 1] * rstd);
    }
  }

  uint8_t* dst;
  if (is_q) {
    dst = params.q_out + ((int64_t)(token) * kQHeads + head) * kDim;
  } else {
    // No write goes to the padding slot (zero) or outside a non-empty pool.
    if ((uint64_t)(slot) - 1 >= params.cache_rows - 1) return;
    const uint32_t kv_head = head - kQHeads - (is_v ? kKvHeads : 0);
    dst = (is_v ? params.v_cache : params.k_cache) + (slot * kKvHeads + kv_head) * kDim;
  }
  dst += lane * kElems;
#pragma unroll
  for (uint32_t i = 0; i < kElems / 8; ++i) {
    uint32_t out[2] = {0u, 0u};
#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) out[j / 4] |= e4m3(h[8 * i + j]) << (8 * (j % 4));
    ((uint2*)(dst))[i] = make_uint2(out[0], out[1]);
  }
}

template <int kQHeads, int kKvHeads, int kLanes, int kThreads, bool kRope, bool kUsePDL>
struct QkNormFp8Store {
  // Without RoPE, positions and cos_sin are neither checked nor read.
  static void run(
      const tvm::ffi::TensorView qkv,
      const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView cos_sin,
      const tvm::ffi::TensorView loc,
      const tvm::ffi::TensorView q_out,
      const tvm::ffi::TensorView k_cache,
      const tvm::ffi::TensorView v_cache,
      double eps) {
    using namespace host;

    auto T = SymbolicSize{"num_tokens"};
    auto N = SymbolicSize{"cache_rows"};
    auto device_ = SymbolicDevice{};
    auto loc_dtype = SymbolicDType{};
    device_.set_options<kDLCUDA>();
    constexpr int64_t kQ = kQHeads * 64, kKv = kKvHeads * 64;

    TensorMatcher({T, -1}).with_strides({-1, 1}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(qkv);
    TensorMatcher({T}).with_strides({1}).with_dtype<int32_t, int64_t>(loc_dtype).with_device(device_).verify(loc);
    TensorMatcher({T, kQ}).with_strides({kQ, 1}).with_dtype<uint8_t, fp8_e4m3_t>().with_device(device_).verify(q_out);
    for (const auto& cache : {k_cache, v_cache})
      TensorMatcher({N, kKv}).with_strides({kKv, 1}).with_dtype<uint8_t, fp8_e4m3_t>().with_device(device_).verify(cache);
    RuntimeCheck(qkv.size(1) >= kQ + 2 * kKv, "qkv rows hold Q, K and V");
    if constexpr (kRope) {
      TensorMatcher({T}).with_strides({1}).with_dtype<int64_t>().with_device(device_).verify(positions);
      TensorMatcher({-1, 64}).with_strides({64, 1}).with_dtype<float>().with_device(device_).ensure_alignment(16).verify(cos_sin);
    }

    const uint64_t num_rows = uint64_t(T.unwrap()) * (kQHeads + 2 * kKvHeads);
    if (num_rows == 0) return;
    RuntimeCheck(num_rows < (1ull << 31), "rows fit the kernel's 32-bit row index");

    const auto params = QkNormFp8StoreParams{
        .qkv = (const char*)(qkv.data_ptr()),
        .positions = (const int64_t*)(positions.data_ptr()),
        .cos_sin = (const float*)(cos_sin.data_ptr()),
        .loc = loc.data_ptr(),
        .q_out = (uint8_t*)(q_out.data_ptr()),
        .k_cache = (uint8_t*)(k_cache.data_ptr()),
        .v_cache = (uint8_t*)(v_cache.data_ptr()),
        .stride_bytes = qkv.stride(0) * 2,
        .cache_rows = uint64_t(N.unwrap()),
        .eps = float(eps),
        .num_rows = uint32_t(num_rows),
    };
    const auto grid = uint32_t(div_ceil(num_rows, (uint64_t)(kThreads / kLanes)));
    LaunchKernel launch(grid, kThreads, device_.unwrap());
    launch.enable_pdl(kUsePDL);
    if (loc_dtype.is_type<int32_t>()) {
      launch(qk_norm_fp8_store_kernel<kQHeads, kKvHeads, kLanes, kThreads, kRope, kUsePDL, int32_t>, params);
    } else {
      launch(qk_norm_fp8_store_kernel<kQHeads, kKvHeads, kLanes, kThreads, kRope, kUsePDL, int64_t>, params);
    }
  }
};

}  // namespace sglang
