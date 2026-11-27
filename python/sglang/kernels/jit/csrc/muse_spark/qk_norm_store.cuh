#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace sglang {

namespace device::qk_norm_store {

inline constexpr int kHeadDim = 64;
inline constexpr int kQHeads = 16;
inline constexpr int kKVHeads = 2;
inline constexpr int kLanesPerHead = 8;
inline constexpr int kElems = kHeadDim / kLanesPerHead;
inline constexpr int kHeadsPerPass = 32 / kLanesPerHead;
inline constexpr int kWarpsPerBlock = 4;

SGL_DEVICE float div_full(float a, float b) {
 float r;
 asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
 return r;
}

SGL_DEVICE float add_f32(float a, float b) {
 float r;
 asm("add.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
 return r;
}

SGL_DEVICE float rsqrt_ftz(float a) {
 float r;
 asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
 return r;
}

SGL_DEVICE float bf16_round(float x) {
 return __bfloat162float(__float2bfloat16_rn(x));
}

SGL_DEVICE float bf16_at(const uint4& v, int i) {
 const uint32_t w = i < 2 ? v.x : i < 4 ? v.y : i < 6 ? v.z : v.w;
 return __uint_as_float((i & 1) ? w & 0xffff0000u : w << 16);
}

SGL_DEVICE float part(const float4& v, int i) {
 return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

SGL_DEVICE uint32_t e4m3x4(float a, float b, float c, float d) {
 const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
 return lo | static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3)) << 16;
}

}

template <bool kRope, bool kUsePDL>
__global__ void __launch_bounds__(device::qk_norm_store::kWarpsPerBlock * 32)
  qk_norm_store_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const int64_t* __restrict__ positions,
    const float* __restrict__ cos_sin,
    const int64_t* __restrict__ cache_loc,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    int64_t qkv_stride,
    int64_t cache_stride,
    uint32_t num_tokens,
    float eps) {
 using namespace device;
 using namespace device::qk_norm_store;
 const uint32_t token = blockIdx.x * kWarpsPerBlock + threadIdx.x / 32;
 const uint32_t lane = threadIdx.x % 32;
 const uint32_t sub = lane % kLanesPerHead;
 if (token >= num_tokens) return;

 PDLWaitPrimary<kUsePDL>();

 const __nv_bfloat16* row = qkv + static_cast<int64_t>(token) * qkv_stride;
 const int64_t slot = cache_loc[token];
 float4 cos4{}, sin4{};
 if constexpr (kRope) {
  const float* cs = cos_sin + positions[token] * kHeadDim + sub * (kElems / 2);
  cos4 = *reinterpret_cast<const float4*>(cs);
  sin4 = *reinterpret_cast<const float4*>(cs + kHeadDim / 2);
 }
 constexpr int kQK = kQHeads + kKVHeads;
#pragma unroll 1
 for (int h0 = 0; h0 < kQK + kKVHeads; h0 += kHeadsPerPass) {
  const int head = h0 + lane / kLanesPerHead;
  const bool normed = head < kQK;
  const uint4 raw = *reinterpret_cast<const uint4*>(row + head * kHeadDim + sub * kElems);
  float x[kElems];
#pragma unroll
  for (int i = 0; i < kElems; ++i) x[i] = bf16_at(raw, i);
  float sq[kElems / 2];
#pragma unroll
  for (int i = 0; i < kElems / 2; ++i) sq[i] = __fmaf_rn(x[2 * i], x[2 * i], __fmul_rn(x[2 * i + 1], x[2 * i + 1]));
  float sum = __fadd_rn(__fadd_rn(sq[0], sq[1]), __fadd_rn(sq[2], sq[3]));
#pragma unroll
  for (int off = kLanesPerHead / 2; off > 0; off >>= 1) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, off));
  if (normed) {
   const float rstd = rsqrt_ftz(add_f32(eps, div_full(sum, static_cast<float>(kHeadDim))));
#pragma unroll
   for (int i = 0; i < kElems; ++i) x[i] = __fmul_rn(rstd, x[i]);
   if constexpr (kRope) {
#pragma unroll
    for (int i = 0; i < kElems; i += 2) {
     const float a = bf16_round(x[i]), b = bf16_round(x[i + 1]);
     const float c = part(cos4, i / 2), s = part(sin4, i / 2);
     x[i] = __fmaf_rn(a, c, -__fmul_rn(b, s));
     x[i + 1] = __fmaf_rn(b, c, __fmul_rn(a, s));
    }
   }
#pragma unroll
   for (int i = 0; i < kElems; ++i) x[i] = bf16_round(x[i]);
  }
  const uint2 e4m3 = make_uint2(e4m3x4(x[0], x[1], x[2], x[3]), e4m3x4(x[4], x[5], x[6], x[7]));
  if (head < kQHeads) {
   uint8_t* dst = q_out + (static_cast<int64_t>(token) * kQHeads + head) * kHeadDim;
   *reinterpret_cast<uint2*>(dst + sub * kElems) = e4m3;
  } else if (slot != 0) {
   uint8_t* dst = (normed ? k_cache + (head - kQHeads) * kHeadDim : v_cache + (head - kQK) * kHeadDim);
   *reinterpret_cast<uint2*>(dst + slot * cache_stride + sub * kElems) = e4m3;
  }
 }
 PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
struct QKNormStoreKernel {
 static void
 run(const tvm::ffi::TensorView qkv,
   const tvm::ffi::Optional<tvm::ffi::TensorView> positions,
   const tvm::ffi::Optional<tvm::ffi::TensorView> cos_sin,
   const tvm::ffi::TensorView k_cache,
   const tvm::ffi::TensorView v_cache,
   const tvm::ffi::TensorView cache_loc,
   const tvm::ffi::TensorView q_out,
   double eps) {
  using namespace host;
  using namespace device::qk_norm_store;
  auto T = SymbolicSize{"num_tokens"}, SQ = SymbolicSize{"qkv_stride"}, S = SymbolicSize{"num_slots"};
  auto SC = SymbolicSize{"cache_stride"}, P = SymbolicSize{"max_positions"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({T, -1}).with_strides({SQ, 1}).with_dtype<bf16_t>().with_device(device).verify(qkv);
  TensorMatcher({T, kQHeads * kHeadDim}).with_dtype<fp8_e4m3_t>().with_device(device).verify(q_out);
  TensorMatcher({S, kKVHeads * kHeadDim})
    .with_strides({SC, 1})
    .with_dtype<fp8_e4m3_t>()
    .with_device(device)
    .verify(k_cache)
    .verify(v_cache);
  TensorMatcher({T}).with_dtype<int64_t>().with_device(device).verify(cache_loc);
  const bool rope = positions.has_value() && cos_sin.has_value();
  if (rope) {
   TensorMatcher({T}).with_dtype<int64_t>().with_device(device).verify(positions.value());
   TensorMatcher({P, kHeadDim}).with_dtype<fp32_t>().with_device(device).verify(cos_sin.value());
  }
  RuntimeCheck(
    qkv.size(1) >= (kQHeads + 2 * kKVHeads) * kHeadDim && SQ.unwrap() % 8 == 0 && SC.unwrap() % 8 == 0,
    "qk_norm_store: qkv width / row strides");
  const auto num_tokens = static_cast<uint32_t>(T.unwrap());
  if (num_tokens == 0) return;
  const auto kernel = rope ? qk_norm_store_kernel<true, kUsePDL> : qk_norm_store_kernel<false, kUsePDL>;
  LaunchKernel(div_ceil(num_tokens, static_cast<uint32_t>(kWarpsPerBlock)), kWarpsPerBlock * 32, device.unwrap())
    .enable_pdl(kUsePDL)(
      kernel,
      static_cast<const __nv_bfloat16*>(qkv.data_ptr()),
      rope ? static_cast<const int64_t*>(positions.value().data_ptr()) : nullptr,
      rope ? static_cast<const float*>(cos_sin.value().data_ptr()) : nullptr,
      static_cast<const int64_t*>(cache_loc.data_ptr()),
      static_cast<uint8_t*>(q_out.data_ptr()),
      static_cast<uint8_t*>(k_cache.data_ptr()),
      static_cast<uint8_t*>(v_cache.data_ptr()),
      SQ.unwrap(),
      SC.unwrap(),
      num_tokens,
      static_cast<float>(eps));
 }
};

}
