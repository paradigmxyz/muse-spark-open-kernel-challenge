/**
 * \brief Expands a Marlin NVFP4 weight bank (prepare_moe_nvfp4_layer_for_marlin) to BF16 rows in natural order,
 * W_q x 2^-7 exactly (W_q = e2m1 x e4m3), so a dense grouped GEMM can read it. The global scale is not applied here:
 * the caller multiplies each GEMM's BF16 result by bf16(gs) x 2^7, as Marlin's epilogue does.
 *
 * A launch expands rows row0 .. row0 + R_out - 1 of the bank, row0 and R_out multiples of 64, so a matrix can be taken
 * in parts through a smaller buffer: the bank's 64-row blocks are contiguous in its row order (the row formula below),
 * and each part writes the same bits the whole expansion writes there.
 *
 * A block is (expert e, k16 tile kt, 64-row block nb). Lane L = 4 g + t reads 16 B of weights (words w = 0..3)
 * and 8 B of scale codes. Word w decodes to rows r = 64 nb + 16 w + g and r + 8, columns k = 16 kt + 2 t:
 *   a[w][0] = (r, k, k + 1), a[w][1] = (r + 8, k, k + 1),
 *   a[w][2] = (r, k + 8, k + 9), a[w][3] = (r + 8, k + 8, k + 9), the lower k in the low half.
 * The bit placement is Marlin's dequant<bf16, kFE2M1f, true> (marlin/dequant.h): sign in place, e1 e0 m shifted to
 * bits 8..6, so e2m1 x 2^-126. The scale multiplier 0x7000 | code << 4 is scale x 2^119 for every positive e4m3
 * scale, subnormals included, so one HMUL2 lands on e2m1 x e4m3 x 2^-7. Code 0 (a zero scale) gives 2^97 there;
 * subtracting 2^97 in BF16 zeroes it and rounds every real multiplier (>= 2^110) back to itself.
 */
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cuda_bf16.h>

#if SGL_CUDA_ARCH != 900
#error "marlin_bank_dequant: inline PTX and tuning are Hopper's"
#endif

namespace sglang {

namespace marlin_bank {

constexpr uint32_t kSign = 0x80008000u;      // BF16 sign of both halves
constexpr uint32_t kMag = 0x01C001C0u;       // e1 e0 m at bits 8..6 / 24..22
constexpr uint32_t kCodeMask = 0x0FF00FF0u;  // scale code at bits 4..11 / 20..27
constexpr uint32_t kMultBias = 0x70007000u;  // multiplier exponent field 224 + (code >> 3)
constexpr uint32_t kZeroFix = 0xF000F000u;   // bf16x2 (-2^97, -2^97)
constexpr int32_t kWarps = 8;                // per CTA, each decoding one tile of a stage
constexpr int32_t kThreads = kWarps * 32;
// 128 columns as BF16 pairs, +4 words so rows g and g + 1 land 4 shared-memory banks apart (not measured on its own).
constexpr int32_t kRowWords = 8 * kWarps + 4;

// R is the bank's row count, K its column count.
// Weights are int32 [E, K / 16, 2 R], scale codes 1 byte [E, K / 16, R].
SGL_DEVICE size_t block_index(int32_t e, int32_t kt, int32_t nb, int32_t K, int32_t R) {
  return (static_cast<size_t>(e) * (K / 16) + kt) * (R / 64) + nb;
}

// Both halves of a times one half of m: HMUL2.BF16_V2 with a .H0_H0 / .H1_H1 operand.
template <int H>
SGL_DEVICE uint32_t hmul2_half(uint32_t a, uint32_t m) {
  __nv_bfloat162 x, y;
  memcpy(&x, &a, 4);
  memcpy(&y, &m, 4);
  const __nv_bfloat162 r = __hmul2(x, H == 0 ? __low2bfloat162(y) : __high2bfloat162(y));
  uint32_t u;
  memcpy(&u, &r, 4);
  return u;
}

// (x & kCodeMask) | bias as one LOP3 (ptxas splits it in two if bias is a literal, so it arrives as a kernel argument),
// then one HADD2 of -2^97.
SGL_DEVICE uint32_t scale_multiplier(uint32_t x, uint32_t bias) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(x), "n"(kCodeMask), "r"(bias));
  __nv_bfloat162 m, z;
  const uint32_t zf = kZeroFix;
  memcpy(&m, &d, 4);
  memcpy(&z, &zf, 4);
  m = __hadd2(m, z);
  memcpy(&d, &m, 4);
  return d;
}

// One word: nibble i at bits 4 i holds (k 2t, r), (k 2t + 8, r), (k 2t, r + 8), (k 2t + 8, r + 8),
// then the same at k + 1.
SGL_DEVICE void decode_word(uint32_t q, uint32_t m, uint32_t (&a)[4]) {
  const uint32_t p0 = ((q << 12) & kSign) | ((q << 6) & kMag);  // nibbles 0, 4
  const uint32_t p1 = ((q << 4) & kSign) | ((q >> 2) & kMag);   // nibbles 2, 6
  const uint32_t p2 = ((q << 8) & kSign) | ((q << 2) & kMag);   // nibbles 1, 5
  const uint32_t p3 = (q & kSign) | ((q >> 6) & kMag);          // nibbles 3, 7
  a[0] = hmul2_half<0>(p0, m);
  a[1] = hmul2_half<1>(p1, m);
  a[2] = hmul2_half<0>(p2, m);
  a[3] = hmul2_half<1>(p3, m);
}

// A block from the lane's 16 B of weights and 8 B of scale codes (s0 bytes 0..3, s1 bytes 4..7, little endian); the
// codes are in byte order [w0 g, w1 g, w0 g+8, w1 g+8, w2 g, w3 g, w2 g+8, w3 g+8].
SGL_DEVICE void decode_block(const uint32_t (&q)[4], uint32_t s0, uint32_t s1, uint32_t (&a)[4][4], uint32_t bias) {
  const uint32_t m[4] = {
      scale_multiplier(s0 << 4, bias),
      scale_multiplier(s0 >> 4, bias),
      scale_multiplier(s1 << 4, bias),
      scale_multiplier(s1 >> 4, bias)};
#pragma unroll
  for (int w = 0; w < 4; w++)
    decode_word(q[w], m[w], a[w]);
}

// Streaming loads that skip L1 allocation: a bank is read once per forward, and is many times L1's size.
SGL_DEVICE void load_block(
    const uint32_t* wq, const uint8_t* ws, size_t b, int32_t lane, uint32_t (&q)[4], uint32_t& s0, uint32_t& s1) {
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(q[0]), "=r"(q[1]), "=r"(q[2]), "=r"(q[3])
               : "l"(wq + b * 128 + 4 * lane));
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
               : "=r"(s0), "=r"(s1)
               : "l"(ws + b * 64 + 8 * (lane >> 2)));
}

// One CTA of 8 warps per (64-row block, chunk of k_tiles k16 tiles, expert), k_tiles a multiple of 8. Each warp
// writes whole 128-byte lines (faster on H200 than 32-byte stores); the next stage's words load before this one's.
__global__ void __launch_bounds__(kThreads, 4) dequant_kernel(
    const uint32_t* __restrict__ wq,
    const uint8_t* __restrict__ ws,
    uint32_t* __restrict__ out,
    int32_t R,
    int32_t K,
    int32_t k_tiles,
    uint32_t bias,
    int32_t nb0,
    int32_t R_out) {
  __shared__ __align__(16) uint32_t stage[64 * kRowWords];
  const int32_t nb = blockIdx.x, e = blockIdx.z;
  const int32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int32_t k0 = blockIdx.y * k_tiles;
  const int32_t stages = k_tiles / kWarps;
  uint32_t qw[4], s0, s1;
  load_block(wq, ws, block_index(e, k0 + warp, nb0 + nb, K, R), lane, qw, s0, s1);
  for (int32_t it = 0; it < stages; it++) {
    uint32_t a[4][4];
    decode_block(qw, s0, s1, a, bias);
    if (it + 1 < stages)
      load_block(wq, ws, block_index(e, k0 + kWarps * (it + 1) + warp, nb0 + nb, K, R), lane, qw, s0, s1);
    __syncthreads();  // the previous stage has been read out
#pragma unroll
    for (int w = 0; w < 4; w++) {
      uint32_t* lo = stage + (16 * w + g) * kRowWords + 8 * warp;
      uint32_t* hi = lo + 8 * kRowWords;
      lo[t] = a[w][0];
      hi[t] = a[w][1];
      lo[4 + t] = a[w][2];
      hi[4 + t] = a[w][3];
    }
    __syncthreads();
    const int32_t seg = threadIdx.x & 15;  // 16-byte segment of a staged row
#pragma unroll
    for (int pass = 0; pass < 4; pass++) {
      const int32_t r = 16 * pass + (threadIdx.x >> 4);
      const uint4 v = *reinterpret_cast<const uint4*>(stage + r * kRowWords + 4 * seg);
      const size_t word = (((static_cast<size_t>(e) * R_out + 64 * static_cast<size_t>(nb) + r) * K +
                            16 * static_cast<size_t>(k0 + kWarps * it)) >>
                           1) +
                          4 * seg;
      *reinterpret_cast<uint4*>(out + word) = v;
    }
  }
}

}  // namespace marlin_bank

/// \brief Rows row0 .. row0 + R_out - 1 of every expert of a Marlin NVFP4 bank to BF16, W_q x 2^-7. A zero scale code
/// gives zero weights.
/// \param wq [E, K / 16, 2 R] int32: the bank's weight words (w13_weight or w2_weight).
/// \param ws [E, K / 16, R] uint8: the bank's scale codes (w13_weight_scale or w2_weight_scale as bytes).
/// \param out [E, R_out, K] bfloat16: R_out a multiple of 64.
/// \param k_tiles k16 tiles per CTA: a multiple of 8 that divides K / 16.
/// \param row0 the first bank row expanded: a multiple of 64, row0 + R_out <= R.
struct MarlinBankDequant {
  static void
  run(tvm::ffi::TensorView wq, tvm::ffi::TensorView ws, tvm::ffi::TensorView out, int64_t k_tiles, int64_t row0) {
    using namespace host;

    auto E = SymbolicSize{"num_experts"};
    auto KT = SymbolicSize{"k_tiles"};
    auto R = SymbolicSize{"rows"};
    auto R_out = SymbolicSize{"out_rows"};
    auto K = SymbolicSize{"k"};
    auto R2 = SymbolicSize{"word_columns"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({E, R_out, K}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(out);
    TensorMatcher({E, KT, R2}).with_dtype<int32_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(wq);
    TensorMatcher({E, KT, R}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).ensure_alignment(8).verify(ws);
    const int64_t kt = KT.unwrap(), r = R.unwrap(), r_out = R_out.unwrap();
    CHECK_HOST(R2.unwrap() == 2 * r && r % 64 == 0) << "wq must be [E, K / 16, 2 R], R a multiple of 64, got R " << r;
    // Written so no sum can overflow: r and r_out are sizes, so r - r_out is in range once r_out <= r.
    CHECK_HOST(r_out > 0 && r_out % 64 == 0 && row0 % 64 == 0 && row0 >= 0 && r_out <= r && row0 <= r - r_out)
        << "rows from " << row0 << ", " << r_out << " of them, in a bank of " << r
        << ": both multiples of 64, inside the bank";
    CHECK_HOST(K.unwrap() == 16 * kt) << "out must be [E, R_out, 16 x tiles], got K " << K.unwrap() << " for " << kt
                                      << " tiles";
    CHECK_HOST(k_tiles > 0 && k_tiles % 8 == 0 && kt % k_tiles == 0)
        << "k_tiles " << k_tiles << " for " << kt << " tiles";
    LaunchKernel(
        dim3(static_cast<uint32_t>(r_out / 64), static_cast<uint32_t>(kt / k_tiles), static_cast<uint32_t>(E.unwrap())),
        dim3(marlin_bank::kThreads),
        device.unwrap())(
        marlin_bank::dequant_kernel,
        static_cast<const uint32_t*>(wq.data_ptr()),
        static_cast<const uint8_t*>(ws.data_ptr()),
        static_cast<uint32_t*>(out.data_ptr()),
        static_cast<int32_t>(r),
        static_cast<int32_t>(16 * kt),
        static_cast<int32_t>(k_tiles),
        marlin_bank::kMultBias,
        static_cast<int32_t>(row0 / 64),
        static_cast<int32_t>(r_out));
  }
};

}  // namespace sglang
