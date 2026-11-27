#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace sglang::muse_hopper {

// Bit fields are copied exactly; the scale window was checked when packing.
template <bool Gated>
__device__ __forceinline__ int vx_row(int row) {
  if constexpr (Gated) return (row % 128 / 8) * 16 + (row / 128) * 8 + row % 8;
  return row;
}

template <bool Gated>
__device__ __forceinline__ int native_row(int unit, int row, int n) {
  if constexpr (Gated) return unit * 128 + row % 128 + (row / 128) * (n / 2);
  return unit * 256 + row;
}

__device__ __forceinline__ uint32_t scale_field(const uint32_t* tile, int row, int group) {
  const int at = row / 64 * 2240 + 2048 + ((row / 16 % 4 * 8 + row % 8) * 2 + group % 4 / 2) * 3;
  const uint32_t a = tile[at], b = tile[at + 1], c = tile[at + 2];
  const int v = group % 2 * 4 + group / 4;
  uint32_t view;
  switch (v) {
    case 0: view = a << 4; break;
    case 1: view = a >> 2; break;
    case 2: view = b << 2; break;
    case 3: view = b >> 6; break;
    case 4: view = c >> 4; break;
    case 5: view = (c >> 10) | (c << 22); break;
    case 6: view = __byte_perm(a, b, 0x7341); break;
    default: view = __byte_perm(c, b, 0x6250); break;
  }
  return (view >> (4 + row / 8 % 2 * 16)) & 63;
}

__device__ __forceinline__ float e2m1_value(uint32_t code) {
  const uint32_t exponent = (code >> 1) & 3, mantissa = code & 1;
  const float magnitude = exponent == 0 ? 0.5f * static_cast<float>(mantissa)
                                        : __uint_as_float(((exponent + 126u) << 23) | (mantissa << 22));
  return (code & 8) ? -magnitude : magnitude;
}

// Exact BF16 weights out[e][native row][k] = E2M1 code * E4M3 group scale.
// One CTA stages one 256-row x 256-K VX tile in shared memory (so reads and
// stores coalesce); a thread owns one row's 16-wide scale group, consecutive
// threads a row's consecutive groups. The scale byte is the stock Marlin
// transform fp16(scale * 128).view(uint16) >> 7.
template <bool Gated>
__global__ void to_bf16(const uint32_t* packed, const int32_t* bases, __nv_bfloat16* out, int n) {
  __shared__ __align__(16) uint32_t tile[8960];
  const int unit = blockIdx.x, stage = blockIdx.y, expert = blockIdx.z;
  const size_t tile_index = (static_cast<size_t>(expert) * (n / 256) + unit) * 16 + stage;
  const uint4* src = reinterpret_cast<const uint4*>(packed + tile_index * 8960);
  uint4* dst = reinterpret_cast<uint4*>(tile);
  for (int i = threadIdx.x; i < 2240; i += blockDim.x) dst[i] = src[i];
  __syncthreads();

  // BF16 bits of every E2M1 code; code * scale is then one exact BF16 multiply.
  __shared__ __nv_bfloat162 lut[256];
  {
    const uint32_t lo = threadIdx.x & 15, hi = threadIdx.x >> 4;
    __nv_bfloat162 pair;
    pair.x = __float2bfloat16_rn(e2m1_value(lo));
    pair.y = __float2bfloat16_rn(e2m1_value(hi));
    lut[threadIdx.x] = pair;
  }
  __syncthreads();
  const uint32_t base = bases[expert];
  for (int i = threadIdx.x; i < 256 * 16; i += blockDim.x) {
    const int row = i / 16, group = i % 16;
    const int vrow = vx_row<Gated>(row);
    const uint32_t bits = (scale_field(tile, vrow, group) + base + 120) << 7;
    const __nv_bfloat16 scale = __float2bfloat16_rn(
        __half2float(__ushort_as_half(static_cast<unsigned short>(bits))) * (1.0f / 128.0f));
    const __nv_bfloat162 scales = __halves2bfloat162(scale, scale);
    // The group's eight code pairs are the four words at k = group * 16 + 2j
    // (word j / 2), each viewed as for an even and odd j.
    const uint4 packed4 = *reinterpret_cast<const uint4*>(
        &tile[vrow / 64 * 2240 + ((group / 4 * 4 + vrow / 16 % 4) * 32 + vrow % 8 * 4 + group % 4) * 4]);
    const uint32_t source[4] = {packed4.x, packed4.y, packed4.z, packed4.w};
    const bool odd_row = vrow / 8 % 2;
    uint32_t words[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const uint32_t word = source[e];
      const uint32_t even = odd_row ? (word >> 6) | (word << 26) : (word >> 2) | (word << 30);
      const uint32_t odd = odd_row ? word ^ (word << 8) : word << 4;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const uint32_t view = half ? odd : even;
        const uint32_t low = ((view >> 6) & 7) | ((view >> 12) & 8);
        const uint32_t high = ((view >> 22) & 7) | ((view >> 28) & 8);
        const __nv_bfloat162 value = __hmul2(lut[low | (high << 4)], scales);
        words[2 * e + half] = *reinterpret_cast<const uint32_t*>(&value);
      }
    }
    const size_t at = (static_cast<size_t>(expert) * n + native_row<Gated>(unit, row, n)) * 4096 + stage * 256 + group * 16;
    uint4* target = reinterpret_cast<uint4*>(out + at);
    target[0] = make_uint4(words[0], words[1], words[2], words[3]);
    target[1] = make_uint4(words[4], words[5], words[6], words[7]);
  }
}
}  // namespace sglang::muse_hopper

namespace sglang {
void muse_hopper_to_bf16(tvm::ffi::TensorView packed, tvm::ffi::TensorView bases, tvm::ffi::TensorView out,
                         bool gated) {
  const int experts = out.size(0), n = out.size(1);
  host::RuntimeCheck(out.size(2) == 4096 && n % 256 == 0, "VX to BF16 expects [E, N, 4096] output");
  const dim3 grid(n / 256, 16, experts);
  const auto* p = static_cast<const uint32_t*>(packed.data_ptr());
  const auto* b = static_cast<const int32_t*>(bases.data_ptr());
  auto* o = static_cast<__nv_bfloat16*>(out.data_ptr());
  if (gated) host::LaunchKernel(grid, 256, packed.device())(muse_hopper::to_bf16<true>, p, b, o, n);
  else host::LaunchKernel(grid, 256, packed.device())(muse_hopper::to_bf16<false>, p, b, o, n);
}
}  // namespace sglang
