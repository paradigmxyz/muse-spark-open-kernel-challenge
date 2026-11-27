/**
 * \brief The output step of the fused verify attention kernels, computed as the unfused path does.
 *
 * Unfused, FA3 scales each FP32 accumulator row by 1 / l in its softmax finalize (built with
 * --use_fast_math) and stores BF16, and rms_norm_gate (norm_gate.cuh) normalizes and gates those
 * BF16 values. These helpers run the same instructions on the same values in the same order,
 * including the norm's sums of squares, which follow the thread split of its launch config.
 */

#pragma once

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/warp.cuh>

#include <cuda_bf16.h>

#include <cstdint>

#include "norm_gate.cuh"

namespace sglang::muse_verify {

/// \brief FA3's `1.f / sum` under --use_fast_math, with its guard: 0 for a zero, subnormal or NaN sum.
SGL_DEVICE float fa3_inv_sum(float l) {
  float r;
  asm("{\n.reg .pred z;\nsetp.equ.ftz.f32 z, %1, 0f00000000;\nrcp.approx.ftz.f32 %0, %1;\n@z mov.f32 %0, 0f00000000;\n}\n"
      : "=f"(r)
      : "f"(l));
  return r;
}

/// \brief FA3's rescale of an FP32 accumulator by `fa3_inv_sum(l)`, a flush-to-zero multiply.
SGL_DEVICE float fa3_scale(float o, float inv_sum) {
  float r;
  asm("mul.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(o), "f"(inv_sum));
  return r;
}

/// \brief One element of FA3's BF16 attention output, widened back as rms_norm_gate loads it.
SGL_DEVICE float fa3_out(float o, float inv_sum) {
  return __bfloat162float(__float2bfloat16_rn(fa3_scale(o, inv_sum)));
}

/// \brief rms_norm_gate's per-thread square sum: 4 consecutive columns added to `s` in column order.
SGL_DEVICE float sum_sq4(float s, float x0, float x1, float x2, float x3) {
  s = fmaf(x0, x0, s);
  s = fmaf(x1, x1, s);
  s = fmaf(x2, x2, s);
  return fmaf(x3, x3, s);
}

/// \brief rms_norm_gate's square sum of a 64-column row held by 16 consecutive lanes, lane i with
/// columns 4 i .. 4 i + 3. With `wide` its threads hold 8 columns: lane 2 j + 1 continues lane 2 j.
SGL_DEVICE float row_sum_sq_x16(float x0, float x1, float x2, float x3, bool wide) {
  const float s = sum_sq4(0.f, x0, x1, x2, x3);
  if (!wide) return device::warp::reduce_sum<16>(s);
  float t = sum_sq4(__shfl_xor_sync(0xffffffffu, s, 1), x0, x1, x2, x3);
  t = device::warp::reduce_sum<16, 2>(t);   // its butterfly over 8 threads, on the odd lanes
  const float t_odd = __shfl_xor_sync(0xffffffffu, t, 1);
  return (threadIdx.x & 1) ? t : t_odd;
}

/// \brief The same sum for a row held by a quad, lane q with columns 16 m + 4 q .. + 3 in x[4 m .. 4 m + 3]:
/// the norm-gate thread of chunk m is 4 m + q, or with `wide` 2 m + q / 2 (lane q | 1 continues q & ~1).
SGL_DEVICE float row_sum_sq_x4(const float (&x)[16], bool wide) {
  float s[4];
#pragma unroll
  for (int m = 0; m < 4; ++m) s[m] = sum_sq4(0.f, x[4 * m], x[4 * m + 1], x[4 * m + 2], x[4 * m + 3]);
  if (wide) {
#pragma unroll
    for (int m = 0; m < 4; ++m)
      s[m] = sum_sq4(__shfl_xor_sync(0xffffffffu, s[m], 1), x[4 * m], x[4 * m + 1], x[4 * m + 2], x[4 * m + 3]);
  }
  float t = (s[0] + s[2]) + (s[1] + s[3]);   // butterfly steps across m: thread ^ 8, ^ 4 (wide: ^ 4, ^ 2)
  t += __shfl_xor_sync(0xffffffffu, t, 2);   // thread ^ 2 (wide: ^ 1)
  const float t_x = __shfl_xor_sync(0xffffffffu, t, 1);
  return wide ? ((threadIdx.x & 1) ? t : t_x) : t + t_x;
}

/// \brief rms_norm_gate's 1 / rms of a 64-column row from its square sum.
SGL_DEVICE float rms_rstd(float sum_sq, float eps) {
  return device::math::rsqrt(sum_sq / 64.f + eps);
}

/// \brief rms_norm_gate's output element before its BF16 store: x * rstd, then times `sigmoid_gate(gate)`.
SGL_DEVICE float norm_gate_out(float x, float rstd, float gate_sigmoid) {
  const float y = x * rstd;
  return y * gate_sigmoid;
}

/// \brief Whether rms_norm_gate splits each row of a [num_tokens, num_heads * 64] BF16 output over
/// 8 threads of 8 columns rather than 16 of 4: the vector width of the config its launch selects.
inline bool norm_gate_wide(int64_t num_tokens, int64_t num_heads, int32_t device_id) {
  using NormGate = NormGateKernel<bf16_t, 64, false>;
  // 32-byte vectors need Blackwell (kMaxVecBytes), so their alignment never matters here.
  const int32_t config = NormGate::select_config(
      static_cast<uint32_t>(num_tokens), static_cast<uint32_t>(num_heads), /*vec32_ok=*/false, device_id);
  CHECK_HOST(config >= 0) << "no norm_gate config for " << num_heads << " heads";
  const int32_t vec_bytes = NormGate::kConfigs[config].vec_bytes;
  CHECK_HOST(vec_bytes == 8 || vec_bytes == 16) << "norm_gate picked " << vec_bytes << "-byte vectors";
  return vec_bytes == 16;
}

}  // namespace sglang::muse_verify
