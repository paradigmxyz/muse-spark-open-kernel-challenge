// Expand Marlin-packed NVFP4 expert weights into dense BF16 matrices.
//
// Large prefill batches run the expert GEMMs as dense BF16 GEMMs: each
// expert's weights are expanded once per batch instead of once per 64-row
// block as in the Marlin kernel. The expansion reproduces Marlin's own
// arithmetic bit for bit: the E2M1 bits are placed into BF16 exactly like
// Marlin's dequant (no exponent bias, which the processed global scale
// carries), the processed FP8 group scale is decoded the same way, and the
// two are multiplied with the same __hmul2. A GEMM over these values with an
// FP32 accumulator, rounded to BF16 and then multiplied by the global scale,
// computes what Marlin computes up to the order of the FP32 additions.
//
// Layout of one 16 (k) x 64 (n) Marlin tile: 128 int32 words, words
// [4 * lane, 4 * lane + 4) belong to MMA lane `lane`, word j covering
// columns n = lane / 4 + 16 * j (frag_b0) and n + 8 (frag_b1), rows
// k = 2 * (lane % 4) + {0, 1, 8, 9}. The group scales of one 16-row group
// and 64 columns are 64 bytes, lane reading bytes [8 * (lane / 4), +8).
// The output is the dense [n][k] matrix, row-major in k.

#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicSize, SymbolicDevice
#include <sgl_kernel/utils.h>   // For RuntimeCheck

#include <sgl_kernel/utils.cuh>  // For LaunchKernel

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cstdint>

namespace sglang {

struct MarlinNvfp4DequantParams {
  const int4* __restrict__ weight;   // [E, K / 16, 2 * N] int32 Marlin tiles
  const int2* __restrict__ scales;   // [E, K / 16, N] processed FP8 scales
  const int32_t* __restrict__ experts;  // [num_out] experts to expand
  __nv_bfloat162* __restrict__ out;  // [num_out, N, K] BF16, row-major
  uint32_t k;
  uint32_t n;
  uint32_t num_out;
};

__device__ __forceinline__ uint32_t rotr32(uint32_t x, uint32_t s) {
  return __funnelshift_r(x, x, s);
}

__device__ __forceinline__ uint32_t rotl32(uint32_t x, uint32_t s) {
  return __funnelshift_l(x, x, s);
}

// Marlin's dequant<nv_bfloat162, kFE2M1f, true>: nibbles at bits 12-15 and
// 28-31 of q, placed into the low and high BF16.
__device__ __forceinline__ uint32_t place_fp4_pair(uint32_t q) {
  return (q & 0x80008000u) | ((q & 0x70007000u) >> 6);
}

// Marlin's dequant_fp8_scales<nv_bfloat162, kFE4M3fn>: bytes 0/2 -> s[0],
// bytes 1/3 -> s[1].
__device__ __forceinline__ void decode_scale_word(uint32_t q, uint32_t* s) {
  s[1] = ((q & 0x80008000u) >> 1) | ((q & 0x7F007F00u) >> 4);
  q <<= 8;
  s[0] = ((q & 0x80008000u) >> 1) | ((q & 0x7F007F00u) >> 4);
}

__device__ __forceinline__ __nv_bfloat162 as_bf162(uint32_t x) {
  return *reinterpret_cast<const __nv_bfloat162*>(&x);
}

// Decodes word j of MMA lane 4q+c: frag_b0 (column n) and frag_b1 (column n+8),
// each as rows (2c, 2c+1) and (2c+8, 2c+9), BF16 pairs before the scale.
template <bool kRotLayout>
__device__ __forceinline__ void decode_fp4_word(uint32_t w, uint32_t* b0, uint32_t* b1) {
  if constexpr (kRotLayout) {
    constexpr uint32_t kMask = 0x81C081C0u;
    b0[0] = (rotl32(w, 2) & 0x80C080C0u) | (rotr32(w, 6) & 0x01000100u);
    b0[1] = rotr32(w, 10) & kMask;
    b1[0] = rotr32(w, 4) & kMask;
    b1[1] = w & kMask;
  } else {
    // Marlin: b_quant_1 = w, b_quant_0 = w << 8; dequant(q) gives
    // [1] = place(q), [0] = place(q << 4).
    b1[1] = place_fp4_pair(w);
    b1[0] = place_fp4_pair(w << 4);
    b0[1] = place_fp4_pair(w << 8);
    b0[0] = place_fp4_pair(w << 12);
  }
}

// The scale pair (column n, column n + 8) word j of MMA lane `lane` uses, for
// the 8 scale bytes of its group of four lanes.
template <bool kFastScales>
__device__ __forceinline__ void decode_scales(uint2 sw, uint32_t* sc) {
  if constexpr (kFastScales) {
    constexpr uint32_t kMask = 0x07F007F0u, kTop = 0x40004000u;
    sc[0] = (rotr32(sw.x, 7) & kMask) | kTop;
    sc[1] = (sw.x & kMask) | kTop;
    sc[2] = (rotr32(sw.y, 7) & kMask) | kTop;
    sc[3] = (sw.y & kMask) | kTop;
  } else {
    decode_scale_word(sw.x, sc);
    decode_scale_word(sw.y, sc + 2);
  }
}

constexpr uint32_t kDequantWarps = 4;
constexpr uint32_t kDequantTilesPerWarp = 4;

// Block = one 64-column n-tile t and 16 consecutive 16-row groups of output
// expert o; each warp expands 4 consecutive groups. Lanes load their Marlin
// words as the MMA would (one coalesced 16-byte load per tile), decode them,
// and stage the 64 rows x 64 k of BF16 in shared memory (XOR-swizzled, no bank
// conflicts); the warp then writes each output row's 128 bytes as one line.
template <bool kRotLayout, bool kFastScales>
__global__ void __launch_bounds__(kDequantWarps * 32)
    marlin_nvfp4_dequant_kernel(const MarlinNvfp4DequantParams __grid_constant__ p) {
  __shared__ uint32_t smem[kDequantWarps][64 * 32];
  const uint32_t lane = threadIdx.x % 32;
  const uint32_t warp = threadIdx.x / 32;
  const uint32_t q = lane / 4;
  const uint32_t c = lane % 4;
  const uint32_t k_tiles = p.k / 16;
  const uint32_t blocks_per_t = k_tiles / (kDequantWarps * kDequantTilesPerWarp);
  const uint32_t t = blockIdx.x / blocks_per_t;
  const uint32_t g0 = (blockIdx.x % blocks_per_t) * (kDequantWarps * kDequantTilesPerWarp) +
                      warp * kDequantTilesPerWarp;
  const uint32_t o = blockIdx.y;
  const uint64_t e = static_cast<uint64_t>(p.experts[o]);
  const uint64_t two_n = 2ull * p.n;
  uint32_t* sm = smem[warp];

  int4 qw[kDequantTilesPerWarp];
  uint2 sw[kDequantTilesPerWarp];
#pragma unroll
  for (uint32_t tt = 0; tt < kDequantTilesPerWarp; ++tt) {
    const uint64_t g = g0 + tt;
    qw[tt] = __ldg(p.weight + (e * k_tiles * two_n + g * two_n + 128ull * t) / 4 + lane);
    sw[tt] = __ldg(reinterpret_cast<const uint2*>(p.scales) + (e * k_tiles * p.n + g * p.n + 64ull * t) / 8 + q);
  }

#pragma unroll
  for (uint32_t tt = 0; tt < kDequantTilesPerWarp; ++tt) {
    uint32_t sc[4];
    decode_scales<kFastScales>(sw[tt], sc);
    const uint32_t words[4] = {
        static_cast<uint32_t>(qw[tt].x),
        static_cast<uint32_t>(qw[tt].y),
        static_cast<uint32_t>(qw[tt].z),
        static_cast<uint32_t>(qw[tt].w)};
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      uint32_t b0[2], b1[2];
      decode_fp4_word<kRotLayout>(words[j], b0, b1);
      const __nv_bfloat162 s2 = as_bf162(sc[j]);
      const __nv_bfloat162 s0 = __bfloat162bfloat162(s2.x);
      const __nv_bfloat162 s1 = __bfloat162bfloat162(s2.y);
      const __nv_bfloat162 v[4] = {
          __hmul2(as_bf162(b0[0]), s0),
          __hmul2(as_bf162(b0[1]), s0),
          __hmul2(as_bf162(b1[0]), s1),
          __hmul2(as_bf162(b1[1]), s1)};
      // Rows q + 16j (frag_b0) and q + 16j + 8 (frag_b1); in each, the word of
      // k pair c (rows 2c, 2c+1) and of pair c + 4 (rows 2c+8, 2c+9) of tile tt.
      // Word w of a row is stored at w ^ (4 * (row % 8)) = w ^ (4 * q).
      const uint32_t swz = 4u * q;
#pragma unroll
      for (uint32_t h = 0; h < 4; ++h) {
        const uint32_t row = q + 16u * j + 8u * (h / 2);
        const uint32_t word = 8u * tt + 4u * (h % 2) + c;
        sm[row * 32 + (word ^ swz)] = *reinterpret_cast<const uint32_t*>(&v[h]);
      }
    }
  }
  __syncwarp();

  // 64 rows x 128 bytes: 8 lanes per row, 4 rows per store.
  const uint32_t chunk = lane % 8;
  const uint64_t half_k = p.k / 2;
#pragma unroll 4
  for (uint32_t it = 0; it < 16; ++it) {
    const uint32_t row = 4u * it + lane / 8;
    const uint4 val = *reinterpret_cast<const uint4*>(&sm[row * 32 + ((4u * chunk) ^ (4u * (row % 8)))]);
    __nv_bfloat162* dst = p.out + (uint64_t(o) * p.n + 64ull * t + row) * half_k + 8ull * g0;
    reinterpret_cast<uint4*>(dst)[chunk] = val;
  }
}

template <bool kRotLayout, bool kFastScales>
struct MarlinNvfp4DequantKernel {
  static constexpr auto kernel = marlin_nvfp4_dequant_kernel<kRotLayout, kFastScales>;

  static void
  run(const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView scales,
      const tvm::ffi::TensorView experts,
      const tvm::ffi::TensorView out,
      int64_t size_k,
      int64_t size_n) {
    using namespace host;

    auto E_ = SymbolicSize{"num_experts"};
    auto O_ = SymbolicSize{"num_out"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    RuntimeCheck(size_k % 16 == 0 && size_n % 64 == 0, "marlin_nvfp4_dequant: K % 16 or N % 64 != 0");
    const int64_t k_tiles = size_k / 16;
    // Weights [E, K/16, 2N] int32; scales viewed as int32 [E, K/16, N/4];
    // output viewed as int32 [num_out, N, K/2].
    TensorMatcher({E_, k_tiles, 2 * size_n}).with_dtype<int32_t>().with_device(device).verify(weight);
    TensorMatcher({E_, k_tiles, size_n / 4}).with_dtype<int32_t>().with_device(device).verify(scales);
    TensorMatcher({O_}).with_dtype<int32_t>().with_device(device).verify(experts);
    TensorMatcher({O_, size_n, size_k / 2}).with_dtype<int32_t>().with_device(device).verify(out);

    const auto num_out = static_cast<uint32_t>(O_.unwrap());
    if (num_out == 0) return;
    const auto params = MarlinNvfp4DequantParams{
        .weight = static_cast<const int4*>(weight.data_ptr()),
        .scales = static_cast<const int2*>(scales.data_ptr()),
        .experts = static_cast<const int32_t*>(experts.data_ptr()),
        .out = static_cast<__nv_bfloat162*>(out.data_ptr()),
        .k = static_cast<uint32_t>(size_k),
        .n = static_cast<uint32_t>(size_n),
        .num_out = num_out,
    };
    constexpr int64_t kGroupsPerBlock = kDequantWarps * kDequantTilesPerWarp;
    RuntimeCheck(k_tiles % kGroupsPerBlock == 0, "marlin_nvfp4_dequant: K % 256 != 0");
    const dim3 grid(static_cast<uint32_t>(size_n / 64 * (k_tiles / kGroupsPerBlock)), num_out);
    LaunchKernel(grid, dim3(kDequantWarps * 32), device.unwrap())(kernel, params);
  }
};

}  // namespace sglang
