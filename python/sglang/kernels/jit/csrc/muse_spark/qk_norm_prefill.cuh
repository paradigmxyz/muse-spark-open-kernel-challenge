// Muse prefill QK norm in one pass: per-head RMS norm of q / k (+ interleaved RoPE), written as e4m3 q, k and raw v.
// Bitwise to the stock prefill chain at T * 18 >= 8192: the Triton FusedQKNorm plain launch (BLOCK_M 16 / 32, 4 warps,
// so a 64-wide head row is 8 lanes x 8 elements; its fma / add tree, xor 4-2-1 butterfly, div.full, rsqrt.approx.ftz and
// RoPE fma order are taken from the Triton PTX), then torch's .to(float8_e4m3fn) of q, k and v (= cvt satfinite).

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace sglang {

namespace muse_spark {

struct QKNormPrefillParams {
  const __nv_bfloat16* __restrict__ qkv;  // [T, W]: 16 q heads, 2 k heads, 2 v heads (x 64), then the rest
  const int64_t* __restrict__ pos;        // [T]
  const float* __restrict__ cs;           // [P, 64]: cos then sin halves
  uint8_t* __restrict__ q;                // [T, 1024] e4m3
  uint8_t* __restrict__ k;                // [T, 128] e4m3
  uint8_t* __restrict__ v;                // [T, 128] e4m3
  float eps;
  int64_t stride;
  int num_rows;  // T * 20
};

SGL_DEVICE float qkn_div_full(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

SGL_DEVICE float qkn_rsqrt(float a) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}

SGL_DEVICE uint8_t qkn_e4m3(float x) {
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

template <bool kRope, bool kUsePDL>
__launch_bounds__(256) __global__ void qk_norm_prefill_kernel(const QKNormPrefillParams __grid_constant__ p) {
  using namespace device;

  PDLWaitPrimary<kUsePDL>();
  PDLTriggerSecondary<kUsePDL>();

  const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 3;  // one 8-lane group per (token, head) row
  if (row >= p.num_rows) return;                                // whole groups exit together
  const int lane = threadIdx.x & 7, token = row / 20, head = row - token * 20;
  const unsigned group = 0xffu << (threadIdx.x & 24);

  const uint4 raw = *reinterpret_cast<const uint4*>(p.qkv + token * p.stride + head * 64 + lane * 8);
  const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
  float e[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(h2[i]);
    e[2 * i] = f.x;
    e[2 * i + 1] = f.y;
  }
  uint8_t b[8];
  if (head >= 18) {  // v: the raw row
#pragma unroll
    for (int i = 0; i < 8; ++i) b[i] = qkn_e4m3(e[i]);
    *reinterpret_cast<uint2*>(p.v + token * 128 + (head - 18) * 64 + lane * 8) = *reinterpret_cast<uint2*>(b);
    return;
  }
  float s = __fadd_rn(
      __fadd_rn(__fmaf_rn(e[0], e[0], __fmul_rn(e[1], e[1])), __fmaf_rn(e[2], e[2], __fmul_rn(e[3], e[3]))),
      __fadd_rn(__fmaf_rn(e[4], e[4], __fmul_rn(e[5], e[5])), __fmaf_rn(e[6], e[6], __fmul_rn(e[7], e[7]))));
  s = __fadd_rn(s, __shfl_xor_sync(group, s, 4, 8));
  s = __fadd_rn(s, __shfl_xor_sync(group, s, 2, 8));
  s = __fadd_rn(s, __shfl_xor_sync(group, s, 1, 8));
  const float rstd = qkn_rsqrt(__fadd_rn(qkn_div_full(s, 64.0f), p.eps));
  float x[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) x[i] = __fmul_rn(rstd, e[i]);
  if constexpr (kRope) {  // freq i // 2 of the row's 64; cos at [pos, freq], sin at [pos, 32 + freq]
    const float* c = p.cs + p.pos[token] * 64 + lane * 4;
    const float4 c4 = *reinterpret_cast<const float4*>(c), s4 = *reinterpret_cast<const float4*>(c + 32);
    const float cv[4] = {c4.x, c4.y, c4.z, c4.w}, sv[4] = {s4.x, s4.y, s4.z, s4.w};
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      const float x0 = __bfloat162float(__float2bfloat16_rn(x[i]));
      const float x1 = __bfloat162float(__float2bfloat16_rn(x[i + 1]));
      x[i] = __fmaf_rn(x0, cv[i / 2], -__fmul_rn(x1, sv[i / 2]));
      x[i + 1] = __fmaf_rn(x1, cv[i / 2], __fmul_rn(x0, sv[i / 2]));
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) b[i] = qkn_e4m3(__bfloat162float(__float2bfloat16_rn(x[i])));
  uint8_t* dst = head < 16 ? p.q + token * 1024 + head * 64 : p.k + token * 128 + (head - 16) * 64;
  *reinterpret_cast<uint2*>(dst + lane * 8) = *reinterpret_cast<uint2*>(b);
}

}  // namespace muse_spark

template <bool kRope, bool kUsePDL>
void muse_spark_qk_norm_prefill(
    tvm::ffi::TensorView qkv,
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView k,
    tvm::ffi::TensorView v,
    tvm::ffi::Optional<tvm::ffi::TensorView> pos,
    tvm::ffi::Optional<tvm::ffi::TensorView> cs,
    double eps) {
  using namespace host;

  SymbolicSize T{"num_tokens"}, W{"qkv_width"}, P{"max_position"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({T, W}).with_dtype<bf16_t>().with_device(device_).verify(qkv);
  TensorMatcher({T, 1024}).with_dtype<fp8_e4m3_t>().with_device(device_).verify(q);
  TensorMatcher({T, 128}).with_dtype<fp8_e4m3_t>().with_device(device_).verify(k);
  TensorMatcher({T, 128}).with_dtype<fp8_e4m3_t>().with_device(device_).verify(v);
  RuntimeCheck(pos.has_value() == kRope && cs.has_value() == kRope, "positions / cos_sin must match the RoPE instantiation");
  if constexpr (kRope) {
    TensorMatcher({T}).with_dtype<int64_t>().with_device(device_).verify(pos.value());
    TensorMatcher({P, 64}).with_dtype<fp32_t>().with_device(device_).verify(cs.value());
    RuntimeCheck(reinterpret_cast<uintptr_t>(cs.value().data_ptr()) % 16 == 0, "cos_sin_cache must be 16-byte aligned");
  }
  const int64_t num_tokens = T.unwrap(), width = W.unwrap();
  RuntimeCheck(width >= 1280 && width % 8 == 0, "qkv width must hold q, k, v and keep 16-byte rows");
  RuntimeCheck(reinterpret_cast<uintptr_t>(qkv.data_ptr()) % 16 == 0, "qkv must be 16-byte aligned");
  if (num_tokens == 0) return;

  const muse_spark::QKNormPrefillParams params{
      .qkv = static_cast<const __nv_bfloat16*>(qkv.data_ptr()),
      .pos = kRope ? static_cast<const int64_t*>(pos.value().data_ptr()) : nullptr,
      .cs = kRope ? static_cast<const float*>(cs.value().data_ptr()) : nullptr,
      .q = static_cast<uint8_t*>(q.data_ptr()),
      .k = static_cast<uint8_t*>(k.data_ptr()),
      .v = static_cast<uint8_t*>(v.data_ptr()),
      .eps = static_cast<float>(eps),
      .stride = width,
      .num_rows = static_cast<int>(num_tokens * 20),
  };
  const dim3 grid(static_cast<unsigned>((num_tokens * 20 * 8 + 255) / 256));
  LaunchKernel(grid, 256, device_.unwrap(), 0)
      .enable_pdl(kUsePDL)(muse_spark::qk_norm_prefill_kernel<kRope, kUsePDL>, params);
}

}  // namespace sglang
