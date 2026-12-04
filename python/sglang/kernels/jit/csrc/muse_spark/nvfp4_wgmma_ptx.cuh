// Inline-PTX primitives for the Muse Spark NVFP4 WGMMA MoE kernel (sm_90a):
// the TMA ring feeds, the register-operand wgmma, the warp-level mma for small
// tiles, and the in-register NVFP4 decode that produces their A fragments.

#pragma once

#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda.h>

namespace sglang {

namespace device::nvfp4_wgmma {

// ---- TMA / bulk copies ------------------------------------------------------

// global -> shared::cta, completion counted on `bar` (arm with mbar_arrive_expect_tx).
SGL_DEVICE void bulk_g2s(void* dst_smem, const void* src_gmem, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                   ptx::to_shared(dst_smem)),
               "l"(src_gmem),
               "r"(bytes),
               "r"(ptx::to_shared(bar))
               : "memory");
}

// 2D tensor-map box at element coords (x, y) -> shared::cta.
SGL_DEVICE void bulk_tensor_2d_g2s(void* dst_smem, const CUtensorMap* map, int32_t x, int32_t y, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
          ptx::to_shared(dst_smem)),
      "l"(map),
      "r"(x),
      "r"(y),
      "r"(ptx::to_shared(bar))
      : "memory");
}

SGL_DEVICE void fence_mbarrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

// Orders this thread's generic-proxy accesses to shared memory before later
// async-proxy (bulk copy / TMA) writes to it.
SGL_DEVICE void fence_proxy_async_shared() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

// ---- warpgroup control ------------------------------------------------------

// Named barrier 1 over `num_threads` threads; `__syncthreads()` is barrier 0
// over the whole CTA and would also wait for the retired producer warps.
template <int kNumThreads>
SGL_DEVICE void named_barrier_sync() {
  asm volatile("bar.sync 1, %0;" ::"n"(kNumThreads) : "memory");
}

template <int kRegs>
SGL_DEVICE void setmaxnreg_dec() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kRegs));
}

template <int kRegs>
SGL_DEVICE void setmaxnreg_inc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kRegs));
}

SGL_DEVICE void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}

SGL_DEVICE void wgmma_commit_group() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}

// Block until at most `kPending` committed wgmma groups are still in flight.
template <int kPending>
SGL_DEVICE void wgmma_wait_group() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(kPending) : "memory");
}

// wgmma reads its register operands asynchronously, so a value must stay in
// its register until the group that reads it has been waited on. These empty
// asm statements pin the registers across that window.
SGL_DEVICE void keep_alive(uint32_t* r) {
  asm volatile("" : "+r"(r[0]), "+r"(r[1]), "+r"(r[2]), "+r"(r[3])::"memory");
}

template <int kCount>
SGL_DEVICE void keep_alive_acc(float* d) {
#pragma unroll
  for (int i = 0; i < kCount; ++i)
    asm volatile("" : "+f"(d[i])::"memory");
}

// ---- wgmma m64nNk16, A from registers, B from shared memory -------------------
//
// D[64 x N] += A[64 x 16] * B[16 x N], bf16 operands, fp32 accumulate. Each warp
// of the warpgroup holds 16 rows of A as an m16k16 fragment in `a[0..3]` and
// N / 2 accumulators in `d`. Inline asm has no variadic operand list, so the
// four shapes are spelled out through the macros below.

// Shared-memory matrix descriptor for B: K-major, 128-byte swizzle, 8-row core
// groups 1024 bytes apart (fields per the PTX ISA "Matrix Descriptor" table).
SGL_DEVICE uint64_t wgmma_smem_desc(const void* b_smem) {
  const uint64_t start = (ptx::to_shared(b_smem) & 0x3FFFFu) >> 4;
  const uint64_t leading_byte_offset = uint64_t{1} << 16;
  const uint64_t stride_byte_offset = uint64_t{1024 >> 4} << 32;
  const uint64_t swizzle_128b = uint64_t{1} << 62;
  return start | leading_byte_offset | stride_byte_offset | swizzle_128b;
}

#define SGL_WGMMA_ACC4(d, o) "+f"(d[o]), "+f"(d[o + 1]), "+f"(d[o + 2]), "+f"(d[o + 3])
#define SGL_WGMMA_ACC8(d, o) SGL_WGMMA_ACC4(d, o), SGL_WGMMA_ACC4(d, o + 4)
#define SGL_WGMMA_ACC16(d, o) SGL_WGMMA_ACC8(d, o), SGL_WGMMA_ACC8(d, o + 8)
#define SGL_WGMMA_ACC32(d, o) SGL_WGMMA_ACC16(d, o), SGL_WGMMA_ACC16(d, o + 16)
#define SGL_WGMMA_ACC64(d, o) SGL_WGMMA_ACC32(d, o), SGL_WGMMA_ACC32(d, o + 32)
#define SGL_WGMMA_ACC_N32(d) SGL_WGMMA_ACC16(d, 0)
#define SGL_WGMMA_ACC_N64(d) SGL_WGMMA_ACC32(d, 0)
#define SGL_WGMMA_ACC_N128(d) SGL_WGMMA_ACC64(d, 0)
#define SGL_WGMMA_ACC_N256(d) SGL_WGMMA_ACC64(d, 0), SGL_WGMMA_ACC64(d, 64)

#define SGL_WGMMA_REGS_0 "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
#define SGL_WGMMA_REGS_16 "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
#define SGL_WGMMA_REGS_32 "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47"
#define SGL_WGMMA_REGS_48 "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
#define SGL_WGMMA_REGS_64 "%64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79"
#define SGL_WGMMA_REGS_80 "%80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95"
#define SGL_WGMMA_REGS_96 "%96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111"
#define SGL_WGMMA_REGS_112 \
  "%112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127"
#define SGL_WGMMA_REGS_N32 SGL_WGMMA_REGS_0
#define SGL_WGMMA_REGS_N64 SGL_WGMMA_REGS_N32 ", " SGL_WGMMA_REGS_16
#define SGL_WGMMA_REGS_N128 SGL_WGMMA_REGS_N64 ", " SGL_WGMMA_REGS_32 ", " SGL_WGMMA_REGS_48
#define SGL_WGMMA_REGS_N256 \
  SGL_WGMMA_REGS_N128 ", " SGL_WGMMA_REGS_64 ", " SGL_WGMMA_REGS_80 ", " SGL_WGMMA_REGS_96 ", " SGL_WGMMA_REGS_112

// Operands are numbered accumulators first: with N / 2 accumulators, `a0..a3`
// are operands N/2 .. N/2+3, the descriptor is N/2+4, and the constant-true
// scale-d input is N/2+5. The trailing immediates are scale-a, scale-b, trans-b.
#define SGL_DEFINE_WGMMA_BF16(kCols, acc_regs, acc_operands, a0, a1, a2, a3, desc_op, pred_op) \
  SGL_DEVICE void wgmma_bf16_n##kCols(float* d, const uint32_t* a, uint64_t desc) {            \
    asm volatile(                                                                              \
        "{\n.reg .pred p;\nsetp.ne.b32 p, %" #pred_op ", 0;\n"                                 \
        "wgmma.mma_async.sync.aligned.m64n" #kCols "k16.f32.bf16.bf16 {" acc_regs "}, "        \
        "{%" #a0 ", %" #a1 ", %" #a2 ", %" #a3 "}, %" #desc_op ", p, 1, 1, 0;\n}\n"            \
        : acc_operands(d)                                                                      \
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));                      \
  }

SGL_DEFINE_WGMMA_BF16(32, SGL_WGMMA_REGS_N32, SGL_WGMMA_ACC_N32, 16, 17, 18, 19, 20, 21)
SGL_DEFINE_WGMMA_BF16(64, SGL_WGMMA_REGS_N64, SGL_WGMMA_ACC_N64, 32, 33, 34, 35, 36, 37)
SGL_DEFINE_WGMMA_BF16(128, SGL_WGMMA_REGS_N128, SGL_WGMMA_ACC_N128, 64, 65, 66, 67, 68, 69)
SGL_DEFINE_WGMMA_BF16(256, SGL_WGMMA_REGS_N256, SGL_WGMMA_ACC_N256, 128, 129, 130, 131, 132, 133)

#undef SGL_DEFINE_WGMMA_BF16
#undef SGL_WGMMA_ACC4
#undef SGL_WGMMA_ACC8
#undef SGL_WGMMA_ACC16
#undef SGL_WGMMA_ACC32
#undef SGL_WGMMA_ACC64
#undef SGL_WGMMA_ACC_N32
#undef SGL_WGMMA_ACC_N64
#undef SGL_WGMMA_ACC_N128
#undef SGL_WGMMA_ACC_N256
#undef SGL_WGMMA_REGS_0
#undef SGL_WGMMA_REGS_16
#undef SGL_WGMMA_REGS_32
#undef SGL_WGMMA_REGS_48
#undef SGL_WGMMA_REGS_64
#undef SGL_WGMMA_REGS_80
#undef SGL_WGMMA_REGS_96
#undef SGL_WGMMA_REGS_112
#undef SGL_WGMMA_REGS_N32
#undef SGL_WGMMA_REGS_N64
#undef SGL_WGMMA_REGS_N128
#undef SGL_WGMMA_REGS_N256

template <int kCols>
SGL_DEVICE void wgmma_bf16(float* d, const uint32_t* a, uint64_t desc) {
  static_assert(kCols == 32 || kCols == 64 || kCols == 128 || kCols == 256);
  if constexpr (kCols == 32) {
    wgmma_bf16_n32(d, a, desc);
  } else if constexpr (kCols == 64) {
    wgmma_bf16_n64(d, a, desc);
  } else if constexpr (kCols == 128) {
    wgmma_bf16_n128(d, a, desc);
  } else {
    wgmma_bf16_n256(d, a, desc);
  }
}

// ---- warp-level mma m16n8k16 for tiles of at most 8 pairs ---------------------
//
// The A fragment is the m16k16 register layout wgmma takes per warp, and D is
// the first four accumulators of the wgmma layout.

// Two 8x8 bf16 matrices as B fragment registers. Lanes 0..7 and 8..15 pass the
// shared-memory addresses of the 16-byte rows of matrix 0 and 1; lane 4 g + t
// receives elements 2 t, 2 t + 1 of row g of each.
SGL_DEVICE void ldmatrix_x2(uint32_t* b, const void* row_smem) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
               : "=r"(b[0]), "=r"(b[1])
               : "r"(ptx::to_shared(row_smem)));
}

// D[16 x 8] += A[16 x 16] * B[16 x 8], bf16 operands, fp32 accumulate.
SGL_DEVICE void mma_bf16_m16n8k16(float* d, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// ---- NVFP4 decode into wgmma A fragments -------------------------------------
//
// The layout below is shared with `pack_nvfp4_for_wgmma` in
// kernels/ops/moe/muse_spark_nvfp4_wgmma_moe.py; change both together.
//
// One packed 32-bit word holds the eight E2M1 codes of a lane's m16k16 fragment
// (registers a[0..3], two bf16 each), with every code's bits pre-placed so that a
// shift and a mask leave them in a bf16's sign / low exponent / top mantissa
// bits. That bf16 reads as value * 2^-126; `kE2m1FieldMask` selects those bits
// in both halves.
inline constexpr uint32_t kE2m1FieldMask = 0x81C081C0u;
// A block scale is stored as one byte: bf16(scale * 2^kScaleExpBias) with its
// exponent offset by kScaleExpOffset and its top three mantissa bits.
inline constexpr int kScaleExpBias = 100;
inline constexpr uint32_t kScaleExpOffset = 218;

SGL_DEVICE uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

SGL_DEVICE uint32_t byte_permute(uint32_t a, uint32_t b, uint32_t selector) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(selector));
  return d;
}

/// \brief Expand a scale-byte pair into two bf16x2 scales.
/// \param pair       Low byte: scale of row g; high byte: scale of row g + 8.
/// \param scale_lo   (s_g, s_g) as bf16x2, each scale * 2^kScaleExpBias.
/// \param scale_hi   (s_g8, s_g8) likewise.
SGL_DEVICE void decode_scale_pair(uint32_t pair, uint32_t& scale_lo, uint32_t& scale_hi) {
  const uint32_t spread = byte_permute(pair, 0u, 0x4140u);  // byte 0 -> bits 0..7, byte 1 -> bits 16..23
  const uint32_t bf16s = (spread << 4) + ((kScaleExpOffset << 7) * 0x00010001u);
  scale_lo = byte_permute(bf16s, bf16s, 0x1010u);
  scale_hi = byte_permute(bf16s, bf16s, 0x3232u);
}

/// \brief Decode one packed word into the four A registers of an m16k16 fragment.
/// \param word      Packed codes; see the layout note above.
/// \param scale_lo  Block scale of row g, from `decode_scale_pair`.
/// \param scale_hi  Block scale of row g + 8.
/// \param a         Output registers: (row g, k 0..7), (row g+8, k 0..7),
///                  (row g, k 8..15), (row g+8, k 8..15) in mma fragment order.
///                  Every product is value * scale * 2^(kScaleExpBias - 126),
///                  exact in bf16.
SGL_DEVICE void decode_fragment(uint32_t word, uint32_t scale_lo, uint32_t scale_hi, uint32_t* a) {
  a[0] = mul_bf16x2(word & kE2m1FieldMask, scale_lo);
  a[1] = mul_bf16x2((word << 3) & kE2m1FieldMask, scale_hi);
  a[2] = mul_bf16x2((word << 6) & kE2m1FieldMask, scale_lo);
  const uint32_t last = ((word >> 4) & 0x00C000C0u) | ((word >> 5) & 0x01000100u) | ((word << 1) & 0x80008000u);
  a[3] = mul_bf16x2(last, scale_hi);
}

}  // namespace device::nvfp4_wgmma

}  // namespace sglang
