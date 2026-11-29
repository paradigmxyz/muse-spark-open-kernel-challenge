// "Job-major" storage of NVFP4 Marlin MoE weights (kernels/ops/moe/nvfp4_moe_job_major.py permutes Marlin's
// tensors in place at load), read by the SM90 MoE kernels, and the device / host helpers those kernels share.
// * Per expert the 64-column tiles (512 B codes / 64 B scales per k16 row) are stored tile by tile over K:
//   row (e, tile, kt) is at ((e * tiles + tile) * k16_rows + kt) * 512 (* 64 for scales). Rows are unchanged
//   inside (word lane * 4 + j = lane's A fragment of column group j; scale bytes keep Marlin's order/encoding).
// * Each 32-bit code word's bits are permuted so the A registers (each E2M1 code at sign << 15 | (e1 e0 m) << 6 of a
//   bf16 half, Marlin's bit placement) decode in 6 LOP3 + 5 shifts instead of ~16 instructions:
//     a0 (row n,   k lo): sign 15 / 31, magnitude 6..8 / 22..24     a1 (row n+8, k lo): 9 / 25, 0..2 / 16..18
//     a2 (row n,   k hi): 14 / 30, 3..5 / 19..21                    a3 (row n+8, k hi): 13 / 29, 10..12 / 26..28
//   (k lo = 2 (lane % 4) + {0, 1}, k hi = k lo + 8, n = 16 j + lane / 4; "a / b" = bf16 half 0 / 1).
// Decoded registers equal Marlin's dequant<bf16x2, kFE2M1f, true> (test_nvfp4_moe_job_major.py).

#pragma once

#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>

#include <cstdint>

namespace sglang {

namespace nvfp4_moe_job_major {

constexpr int kRowBytes = 512;      // one tile row: 64 columns x 16 k of 4-bit codes
constexpr int kScaleRowBytes = 64;  // one scale row: 64 columns (Marlin's in-row order and encoding)

// Index of code / scale row (expert e, tile, k16 row kt); multiply by kRowBytes / kScaleRowBytes.
SGL_DEVICE int64_t row_index(int e, int tiles, int k16_rows, int tile, int kt) {
  return (static_cast<int64_t>(e) * tiles + tile) * k16_rows + kt;
}

// One job-major word -> the four bf16x2 A registers {a0, a1, a2, a3} (rows n / n + 8, k lo / hi) before scaling.
SGL_DEVICE void decode_word(uint32_t q, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  constexpr uint32_t kVal = 0x81C081C0u, kMag = 0x01C001C0u, kSign = 0x80008000u;
  a0 = q & kVal;
  a1 = (q << 6) & kVal;
  a2 = ((q << 3) & kMag) | ((q << 1) & kSign);
  a3 = ((q >> 4) & kMag) | ((q << 2) & kSign);
}

// Four processed scale bytes -> lo = bf16x2 {b0, b2}, hi = {b1, b3}: bit-identical to Marlin's
// dequant_fp8_scales<bf16x2, kFE4M3fn> (a normal E4M3 scale s becomes s * 2^7; subnormal scales as Marlin).
SGL_DEVICE void decode_scales(uint32_t q, uint32_t& lo, uint32_t& hi) {
  lo = ((q << 7) & 0x40004000u) | ((q << 4) & 0x07F007F0u);
  hi = ((q >> 1) & 0x40004000u) | ((q >> 4) & 0x07F007F0u);
}

// PTX helpers of the SM90 kernels (shared memory address, mbarriers, bulk and 2-D TMA copies).
SGL_DEVICE uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

SGL_DEVICE void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count));
}

SGL_DEVICE void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}

SGL_DEVICE void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}

SGL_DEVICE void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "WAIT_%=: mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_%=;\n\t}\n" ::"r"(smem_u32(bar)),
      "r"(parity)
      : "memory");
}

// 1-D bulk copy global -> shared completing on an mbarrier (sizes and addresses are multiples of 16 B).
SGL_DEVICE void bulk_copy(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_u32(dst)),
      "l"(src),
      "r"(bytes),
      "r"(smem_u32(bar))
      : "memory");
}

// One 2-D TMA box global -> shared at element (x, y) of the map (make_tensor_map_2d), completing on an mbarrier.
SGL_DEVICE void tma_load_2d(void* dst, const CUtensorMap* map, int x, int y, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::
          "r"(smem_u32(dst)),
      "l"(map),
      "r"(x),
      "r"(y),
      "r"(smem_u32(bar))
      : "memory");
}

// bf16x2 product per half, on register bits (exact for code * scale, as Marlin's scale()).
SGL_DEVICE uint32_t hmul2_u32(uint32_t a, uint32_t b) {
  bf16x2_t r = __hmul2(*reinterpret_cast<bf16x2_t*>(&a), *reinterpret_cast<bf16x2_t*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}

// silu(gate) * up in fp32 as silu_and_mul computes it: activation.cuh's x / (1.0f + expf(-x)) * up under its
// --use_fast_math (get_activation_cuda_cflags), spelled out since these kernels are built without that flag.
// Bit-equal to silu_and_mul on every finite bf16 gate: test_nvfp4_moe_job_major.py::test_silu_mul_bits.
SGL_DEVICE float silu_mul(float gate, float up) {
  float t, e, d, q, r;
  asm("mul.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(gate));  // (-x) * log2(e), as __expf(-x)
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
  asm("add.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
  asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(q) : "f"(gate), "f"(d));
  asm("mul.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(q), "f"(up));
  return r;
}

// Host: a 2-D tensor map over [rows, row_elems] elements of `dtype` with a row pitch of row_bytes; one box =
// box_rows rows x box_elems (<= 256) elements. The encoder comes from the runtime's driver entry point.
inline CUtensorMap make_tensor_map_2d(
    CUtensorMapDataType dtype, const void* base, uint64_t row_elems, uint64_t rows, uint64_t row_bytes,
    uint32_t box_elems, uint32_t box_rows, CUtensorMapSwizzle swizzle) {
  using namespace host;
  static const auto encode = [] {
    void* sym = nullptr;
    cudaDriverEntryPointQueryResult status;
    RuntimeDeviceCheck(
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &status));
    RuntimeCheck(status == cudaDriverEntryPointSuccess && sym != nullptr, "cuTensorMapEncodeTiled unavailable");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(sym);
  }();
  CUtensorMap map;
  const cuuint64_t gdim[2] = {row_elems, rows};
  const cuuint64_t gstride[1] = {row_bytes};
  const cuuint32_t box[2] = {box_elems, box_rows};
  const cuuint32_t estride[2] = {1, 1};
  const CUresult res = encode(
      &map, dtype, 2, const_cast<void*>(base), gdim, gstride, box, estride, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  RuntimeCheck(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(res));
  return map;
}

}  // namespace nvfp4_moe_job_major

}  // namespace sglang
