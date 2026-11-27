/// \brief The NVFP4 MoE decode layout: FP4 decode for the decode and wgmma MoE kernels, and the repack into it.
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang::device::nvfp4_decode_layout {

// Bitwise Marlin's dequant<bf16, e2m1, true>. Opaque k8 = 8 keeps q * k8 on the FMA pipe; 0x4108 only moves bits.
SGL_DEVICE void dequant_dq6(uint32_t q, uint32_t k8, uint32_t (&a)[4]) {
  constexpr uint32_t kMask = 0x81C081C0u;
  const uint32_t r6 = __funnelshift_l(q, q, 6);
  a[0] = q & kMask;
  a[1] = (q * k8) & kMask;
  a[2] = r6 & kMask;
  a[3] = ((r6 & 0x001B001Bu) * 0x4108u) & kMask;
}

// Marlin [K / 16][N / 64][32][4] -> [N / 16][K / 64][32][4]:
// word (row 4 kg + i, region r, lane, block j) goes to (block 4 r + j, kg, lane, i), bit b to bit moves[b].
__global__ void repack_codes_kernel(
    const uint32_t* __restrict__ marlin, uint32_t* __restrict__ out, const int32_t* moves, int regions, int groups) {
  __shared__ int bit_to[32];
  __shared__ uint32_t seen;
  if (threadIdx.x == 0) seen = 0;
  __syncthreads();
  if (threadIdx.x < 32) {
    const int to = moves[threadIdx.x];
    bit_to[threadIdx.x] = to;
    if (to >= 0 && to < 32) atomicOr(&seen, 1u << to);
  }
  __syncthreads();
  // moves must permute the 32 bits; anything else would drop bits of the codes.
  if (seen != 0xffffffffu) __trap();
  const int64_t words = int64_t(regions) * 4 * groups * 128;
  for (int64_t o = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; o < words; o += int64_t(gridDim.x) * blockDim.x) {
    const int i = int(o % 4);
    const int lane = int(o / 4 % 32);
    const int kg = int(o / 128 % groups);
    const int block = int(o / 128 / groups);
    const uint32_t w = marlin[(int64_t(4 * kg + i) * regions + block / 4) * 128 + lane * 4 + block % 4];
    uint32_t moved = 0;
#pragma unroll
    for (int b = 0; b < 32; ++b)
      moved |= ((w >> b) & 1u) << bit_to[b];
    out[o] = moved;
  }
}

}  // namespace sglang::device::nvfp4_decode_layout

namespace sglang {

struct Nvfp4DecodeLayoutRepack {
  /// \brief Decode layout of one expert's Marlin-prepared NVFP4 codes.
  static void run(tvm::ffi::TensorView marlin, tvm::ffi::TensorView out, tvm::ffi::TensorView moves) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto k16 = SymbolicSize{"k16"};
    auto words = SymbolicSize{"row_words"};
    TensorMatcher({k16, words}).with_dtype<int32_t>().with_device(device).verify(marlin);
    TensorMatcher({32}).with_dtype<int32_t>().with_device(device).verify(moves);
    const int regions = static_cast<int>(words.unwrap() / 128);
    const int groups = static_cast<int>(k16.unwrap() / 4);
    RuntimeCheck(words.unwrap() % 128 == 0 && k16.unwrap() % 4 == 0, "not a Marlin NVFP4 code tensor");
    TensorMatcher({regions * 4, groups, 32, 4}).with_dtype<int32_t>().with_device(device).verify(out);
    LaunchKernel(1024, 256, device.unwrap())(
        device::nvfp4_decode_layout::repack_codes_kernel,
        static_cast<const uint32_t*>(marlin.data_ptr()),
        static_cast<uint32_t*>(out.data_ptr()),
        static_cast<const int32_t*>(moves.data_ptr()),
        regions,
        groups);
  }
};

}  // namespace sglang
