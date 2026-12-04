// Unified NVFP4 expert bank and stock-Marlin numerics shared by the Hopper MoE engines.
//
// Both engines read one bank per GEMM: [16 k stages][4 k tiles][R row blocks][576 B] per expert,
// R = rows / 16. A tile is 16 rows x 64 k: 32 lanes x 16 B of E2M1 codes, then 64 B of stock
// Marlin scale bytes (nvfp4_marlin_process_scales). Lane (g, t) word j holds rows g and g + 8 at
// k = 16t + 4j + {0..3}, so the lane's four words share one scale per row; those two scale bytes
// sit at 512 + 2 * (8t + g). W13 blocks interleave 8 gate and 8 up rows (block b: columns 8b..8b+7).
// pack_tile_lane below writes this layout and documents the code bits of a word.
//
// Every product lands in stock Marlin's domain: fragment = e2m1 * 2^-126, scale = 128 * s, so the
// FP32 accumulator is x * 2^-119 and the processed BF16 global scale carries the 2^119 back.

#pragma once

#include <cstdint>
#include <cuda_bf16.h>

namespace sglang::muse_nvfp4 {

constexpr int kDim = 4096;  // K of both GEMMs (H for W13, I for W2)
constexpr int kStageK = 256;
constexpr int kNumStages = kDim / kStageK;
constexpr int kTilesPerStage = kStageK / 64;
constexpr int kTileBytes = 576;
constexpr int kCodeBytes = 512;
constexpr int kTopK = 8;

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t done = 0;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done)
                 : "r"(bar), "r"(parity)
                 : "memory");
  } while (!done);
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(dst),
               "l"(src),
               "r"(bytes),
               "r"(bar)
               : "memory");
}
__device__ __forceinline__ void
bulk_g2s_hint(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" ::
          "r"(dst),
      "l"(src),
      "r"(bytes),
      "r"(bar),
      "l"(policy)
      : "memory");
}
__device__ __forceinline__ uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}

__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
// Broadcast one half of a BF16x2; ptxas folds these into the multiply's operand selector.
__device__ __forceinline__ uint32_t lo2(uint32_t x) {
  uint32_t d;
  asm("{.reg .b16 l, h;\nmov.b32 {l, h}, %1;\nmov.b32 %0, {l, l};}\n" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t hi2(uint32_t x) {
  uint32_t d;
  asm("{.reg .b16 l, h;\nmov.b32 {l, h}, %1;\nmov.b32 %0, {h, h};}\n" : "=r"(d) : "r"(x));
  return d;
}

/// \brief Two stock Marlin scale bytes (low byte: row g, high byte: row g + 8) to a BF16x2.
/// Bit-exact with Marlin's dequant_fp8_scales<nv_bfloat162, kFE4M3fn> for every E4M3 code,
/// including zero and the subnormals.
__device__ __forceinline__ uint32_t marlin_scale_pair(uint32_t two_bytes) {
  const uint32_t x = __byte_perm(two_bytes, 0, 0x4140);
  return ((x & 0x00800080u) << 7) | ((x & 0x007F007Fu) << 4);
}

// 64 and 4, passed at run time so ptxas keeps the multiplies as IMADs instead of folding them into shifts.
struct ShiftMul {
  uint32_t m64, m4;
};

template <uint32_t kMask = 0x81C081C0u>
__device__ __forceinline__ void
decode_rotated(uint32_t q, uint32_t r6, uint32_t r2, uint32_t sg, uint32_t sh, uint32_t (&a)[4]) {
  a[0] = bmul2(q & kMask, sg);
  a[1] = bmul2(r6 & kMask, sh);
  a[2] = bmul2(__funnelshift_l(q, q, 12) & kMask, sg);
  a[3] = bmul2((__funnelshift_l(q, q, 10) & 0x81808180u) | (r2 & 0x00400040u), sh);
}

/// \brief One word of E2M1 codes to the A fragment of one k16 step, times its scales.
/// \param sg, sh Scales of rows g and g + 8, each broadcast to both halves (lo2 / hi2).
/// A BF16 half holds an E2M1 code as sign at bit 15 and magnitude at bits 8..6 (value * 2^-126);
/// registers 0-2 are rotations 0, 6 and 12 of the word, register 3 the leftover bits.
__device__ __forceinline__ void decode_codes(uint32_t q, uint32_t sg, uint32_t sh, uint32_t (&a)[4]) {
  decode_rotated(q, __funnelshift_l(q, q, 6), __funnelshift_l(q, q, 2), sg, sh, a);
}

/// \brief decode_codes with the shifts by 6 and 2 as IMADs: they never wrap into the mask's bits,
/// and moving them to the FMA pipe relieves the integer pipe the decode saturates.
__device__ __forceinline__ void
decode_codes(uint32_t q, uint32_t sg, uint32_t sh, uint32_t (&a)[4], const ShiftMul& mul) {
  decode_rotated(q, q * mul.m64, q * mul.m4, sg, sh, a);
}

/// \brief FP32 add that keeps subnormal inputs and results, also under --use_fast_math (whose
/// flush-to-zero would drop the small sums of the 2^-119 accumulator domain).
__device__ __forceinline__ float add_preserving_subnormals(float a, float b) {
  float c;
  asm("add.rn.f32 %0, %1, %2;\n" : "=f"(c) : "f"(a), "f"(b));
  return c;
}

/// \brief Stock Marlin's epilogue: FP32 accumulator rounded to BF16, times the BF16 global scale
/// from nvfp4_marlin_process_global_scale (marlin_template.h, write()).
__device__ __forceinline__ __nv_bfloat16 finish_marlin_domain(float acc, __nv_bfloat16 global) {
  return __hmul(__float2bfloat16_rn(acc), global);
}

/// \brief SwiGLU of BF16 gate and up as stock silu_and_mul computes it on SM90, where
/// get_activation_cuda_cflags builds activation.cuh with --use_fast_math; rounded once.
__device__ __forceinline__ __nv_bfloat16 marlin_swiglu(__nv_bfloat16 gate, __nv_bfloat16 up) {
  const float g = __bfloat162float(gate);
  return __float2bfloat16_rn(__fdividef(g, 1.0f + __expf(-g)) * __bfloat162float(up));
}

/// \brief Stored position of k (mod 64) in an activation atom row. It undoes the bank's k order:
/// wgmma step j reads elements 16j..16j+15, which must hold k = 16t + 4j + r at 8 (r / 2) + 2t + r % 2.
__device__ __forceinline__ int atom_pos(int kk) {
  return 16 * ((kk >> 2) & 3) + 8 * ((kk >> 1) & 1) + 2 * (kk >> 4) + (kk & 1);
}

__device__ __forceinline__ void keep_r(uint32_t& r) {
  asm volatile("" : "+r"(r)::"memory");
}
__device__ __forceinline__ void keep_f(float& r) {
  asm volatile("" : "+f"(r)::"memory");
}
__device__ __forceinline__ void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
// K-major operand, 128B swizzle: rows of 128 B, 8-row atoms 1024 B apart.
__device__ __forceinline__ uint64_t make_desc(uint32_t saddr) {
  uint64_t d = (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

/// \brief wgmma m64nNk16 BF16 -> FP32, A from registers, B (K-major, 128B swizzle) from shared memory.
template <int N>
struct Wg;

template <>
struct Wg<32> {
  __device__ __forceinline__ static void
  mma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc, int scale_d) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
        "}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]),
          "+f"(d[1]),
          "+f"(d[2]),
          "+f"(d[3]),
          "+f"(d[4]),
          "+f"(d[5]),
          "+f"(d[6]),
          "+f"(d[7]),
          "+f"(d[8]),
          "+f"(d[9]),
          "+f"(d[10]),
          "+f"(d[11]),
          "+f"(d[12]),
          "+f"(d[13]),
          "+f"(d[14]),
          "+f"(d[15])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d));
  }
};

template <>
struct Wg<64> {
  __device__ __forceinline__ static void
  mma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc, int scale_d) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
        "}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]),
          "+f"(d[1]),
          "+f"(d[2]),
          "+f"(d[3]),
          "+f"(d[4]),
          "+f"(d[5]),
          "+f"(d[6]),
          "+f"(d[7]),
          "+f"(d[8]),
          "+f"(d[9]),
          "+f"(d[10]),
          "+f"(d[11]),
          "+f"(d[12]),
          "+f"(d[13]),
          "+f"(d[14]),
          "+f"(d[15]),
          "+f"(d[16]),
          "+f"(d[17]),
          "+f"(d[18]),
          "+f"(d[19]),
          "+f"(d[20]),
          "+f"(d[21]),
          "+f"(d[22]),
          "+f"(d[23]),
          "+f"(d[24]),
          "+f"(d[25]),
          "+f"(d[26]),
          "+f"(d[27]),
          "+f"(d[28]),
          "+f"(d[29]),
          "+f"(d[30]),
          "+f"(d[31])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d));
  }
};

template <>
struct Wg<96> {
  __device__ __forceinline__ static void
  mma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc, int scale_d) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47"
        "}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]),
          "+f"(d[1]),
          "+f"(d[2]),
          "+f"(d[3]),
          "+f"(d[4]),
          "+f"(d[5]),
          "+f"(d[6]),
          "+f"(d[7]),
          "+f"(d[8]),
          "+f"(d[9]),
          "+f"(d[10]),
          "+f"(d[11]),
          "+f"(d[12]),
          "+f"(d[13]),
          "+f"(d[14]),
          "+f"(d[15]),
          "+f"(d[16]),
          "+f"(d[17]),
          "+f"(d[18]),
          "+f"(d[19]),
          "+f"(d[20]),
          "+f"(d[21]),
          "+f"(d[22]),
          "+f"(d[23]),
          "+f"(d[24]),
          "+f"(d[25]),
          "+f"(d[26]),
          "+f"(d[27]),
          "+f"(d[28]),
          "+f"(d[29]),
          "+f"(d[30]),
          "+f"(d[31]),
          "+f"(d[32]),
          "+f"(d[33]),
          "+f"(d[34]),
          "+f"(d[35]),
          "+f"(d[36]),
          "+f"(d[37]),
          "+f"(d[38]),
          "+f"(d[39]),
          "+f"(d[40]),
          "+f"(d[41]),
          "+f"(d[42]),
          "+f"(d[43]),
          "+f"(d[44]),
          "+f"(d[45]),
          "+f"(d[46]),
          "+f"(d[47])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d));
  }
};

template <>
struct Wg<128> {
  __device__ __forceinline__ static void
  mma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc, int scale_d) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {"
        "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
        "}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]),
          "+f"(d[1]),
          "+f"(d[2]),
          "+f"(d[3]),
          "+f"(d[4]),
          "+f"(d[5]),
          "+f"(d[6]),
          "+f"(d[7]),
          "+f"(d[8]),
          "+f"(d[9]),
          "+f"(d[10]),
          "+f"(d[11]),
          "+f"(d[12]),
          "+f"(d[13]),
          "+f"(d[14]),
          "+f"(d[15]),
          "+f"(d[16]),
          "+f"(d[17]),
          "+f"(d[18]),
          "+f"(d[19]),
          "+f"(d[20]),
          "+f"(d[21]),
          "+f"(d[22]),
          "+f"(d[23]),
          "+f"(d[24]),
          "+f"(d[25]),
          "+f"(d[26]),
          "+f"(d[27]),
          "+f"(d[28]),
          "+f"(d[29]),
          "+f"(d[30]),
          "+f"(d[31]),
          "+f"(d[32]),
          "+f"(d[33]),
          "+f"(d[34]),
          "+f"(d[35]),
          "+f"(d[36]),
          "+f"(d[37]),
          "+f"(d[38]),
          "+f"(d[39]),
          "+f"(d[40]),
          "+f"(d[41]),
          "+f"(d[42]),
          "+f"(d[43]),
          "+f"(d[44]),
          "+f"(d[45]),
          "+f"(d[46]),
          "+f"(d[47]),
          "+f"(d[48]),
          "+f"(d[49]),
          "+f"(d[50]),
          "+f"(d[51]),
          "+f"(d[52]),
          "+f"(d[53]),
          "+f"(d[54]),
          "+f"(d[55]),
          "+f"(d[56]),
          "+f"(d[57]),
          "+f"(d[58]),
          "+f"(d[59]),
          "+f"(d[60]),
          "+f"(d[61]),
          "+f"(d[62]),
          "+f"(d[63])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d));
  }
};

/// \brief Lane `lane`'s share of bank tile (expert e, k tile kt = 4 * stage + tile, row block rb):
/// its four code words and its two scale bytes.
/// \param weight [E, n, 2048] E2M1 bytes (two codes per byte, low nibble first).
/// \param scale  [E, n, 256] E4M3 group scale bytes.
/// \param lut    [256] stock Marlin scale byte of each E4M3 byte (nvfp4_marlin_process_scales).
/// \tparam kGateUp W13: the n rows are [gate; up] and block rb takes gate and up rows 8rb..8rb+7.
template <bool kGateUp>
__host__ __device__ inline void pack_tile_lane(
    const uint8_t* weight,
    const uint8_t* scale,
    const uint8_t* lut,
    uint8_t* tile,
    int e,
    int n,
    int kt,
    int rb,
    int lane) {
  // Slot (row half h, first k kk) holds the codes of k = kk and kk + 1 at these bits, sign first,
  // so that rotations 0, 6, 12 and the leftover give the four A registers (decode_codes).
  constexpr int kBits[4][2][4] = {
      {{15, 8, 7, 6}, {31, 24, 23, 22}},
      {{9, 2, 1, 0}, {25, 18, 17, 16}},
      {{3, 28, 27, 26}, {19, 12, 11, 10}},
      {{5, 30, 29, 4}, {21, 14, 13, 20}},
  };
  constexpr int kHalf[4] = {0, 1, 0, 1};
  constexpr int kFirstK[4] = {0, 0, 2, 2};
  const int g = lane >> 2, t = lane & 3;
  size_t row[2];
#pragma unroll
  for (int h = 0; h < 2; ++h)
    row[h] = (size_t)e * n + (kGateUp ? h * (n / 2) + 8 * rb + g : 16 * rb + 8 * h + g);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    // Codes of k = 64 kt + 16t + 4j + {0..3}: two bytes per row.
    uint32_t q[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint8_t* src = weight + row[h] * (kDim / 2) + 32 * kt + 8 * t + 2 * j;
      q[h] = src[0] | (uint32_t)src[1] << 8;
    }
    uint32_t word = 0;
#pragma unroll
    for (int slot = 0; slot < 4; ++slot)
#pragma unroll
      for (int half = 0; half < 2; ++half)
#pragma unroll
        for (int b = 0; b < 4; ++b)
          word |= ((q[kHalf[slot]] >> (4 * (kFirstK[slot] + half) + 3 - b)) & 1u) << kBits[slot][half][b];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      tile[16 * lane + 4 * j + i] = (uint8_t)(word >> (8 * i));
  }
#pragma unroll
  for (int h = 0; h < 2; ++h)
    tile[kCodeBytes + 2 * (8 * t + g) + h] = lut[scale[row[h] * (kDim / 16) + 4 * kt + t]];
}

/// \brief One warp per bank tile: tile index (e * 64 + kt) * (n / 16) + rb.
template <bool kGateUp>
__global__ void __launch_bounds__(256) pack_bank_kernel(
    const uint8_t* weight, const uint8_t* scale, const uint8_t* lut, uint8_t* bank, int n, size_t tiles) {
  const int blocks = n / 16, lane = threadIdx.x & 31;
  for (size_t tile = (size_t)blockIdx.x * 8 + threadIdx.x / 32; tile < tiles; tile += (size_t)gridDim.x * 8) {
    const int rb = (int)(tile % blocks), kt = (int)(tile / blocks % 64), e = (int)(tile / ((size_t)blocks * 64));
    pack_tile_lane<kGateUp>(weight, scale, lut, bank + tile * kTileBytes, e, n, kt, rb, lane);
  }
}
}  // namespace sglang::muse_nvfp4
