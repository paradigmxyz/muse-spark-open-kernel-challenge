#pragma once
#if __has_include("../gemm/marlin/dequant.h")
#include <sgl_kernel/scalar_type.hpp>
#include "../gemm/marlin/dequant.h"
namespace sglang::nvfp4_marlin_sm90 {
using device::marlin::dequant_fp4_moe_word;
using device::marlin::dequant_fp8_scales;
#else
namespace sglang::nvfp4_marlin_sm90 {
#include "marlin_dequant_cut.h"
#endif
struct MarlinStage {
  const uint32_t* weight;
  const uint8_t* scale;
  int row_words;
  int row_bytes;
};
__device__ inline int marlin_stage_slot(int mode, int warp, int b) {
  return mode == 1 ? 2 * b + warp / 4 : 2 * (warp / 4) + b;
}
struct MarlinView {
  int64_t units0, dim1;
};
inline MarlinView marlin_view(int mode, int64_t N) {
  return mode == 1 ? MarlinView{N / 128, 2} : MarlinView{2, N / 128};
}
struct MarlinBox {
  int unit0, c1;
};
__device__ inline MarlinBox marlin_box(int mode, int rb) {
  return mode == 1 ? MarlinBox{2 * rb, 0} : MarlinBox{0, 2 * rb};
}
__device__ __forceinline__ uint32_t marlin_scale_bits(uint32_t sw, int group) {
  const uint32_t r = __funnelshift_l(sw, sw, group % 2 ? 28 : 4);
  return (r & 0x07F007F0u) + ((r & 0x08000800u) << 3);
}
__device__ __forceinline__ void
marlin_a_fragment(const MarlinStage& s, int kb, int unit, int group, int lane, nv_bfloat162 a[4]) {
  const uint32_t w = s.weight[kb * s.row_words + 128 * unit + 4 * lane + group];
  const uint32_t sw =
      *reinterpret_cast<const uint32_t*>(s.scale + kb * s.row_bytes + 64 * unit + 4 * (2 * (lane / 4) + group / 2));
  const uint32_t bits = marlin_scale_bits(sw, group);
  const nv_bfloat162 pair = *reinterpret_cast<const nv_bfloat162*>(&bits);
  const nv_bfloat162 row = {pair.x, pair.x}, row8 = {pair.y, pair.y};
  nv_bfloat162 lo[2], hi[2];
  dequant_fp4_moe_word(w, lo, hi);
  a[0] = __hmul2(lo[0], row);
  a[1] = __hmul2(hi[0], row8);
  a[2] = __hmul2(lo[1], row);
  a[3] = __hmul2(hi[1], row8);
}
}
