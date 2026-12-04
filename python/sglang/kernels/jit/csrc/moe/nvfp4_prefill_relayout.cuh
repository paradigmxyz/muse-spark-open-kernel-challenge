// NVFP4 MoE experts on Hopper: converts one layer's local experts, bit-exactly, from the WGS layout (the resident copy
// that moe/nvfp4_wgs_moe.cuh reads) into the moe/nvfp4_prefill_moe.cuh layout (uint8 [E, N/128, 64 k-stages, 4608]:
// 4096 code + 512 E4M3 scale bytes per 128-row n-tile and 64-k stage). H = I = 4096.
//
// Both layouts permute the same checkpoint codes and scales, and store each 32-bit code word for the same B8b decode
// (b8b_decode below) into the four bf16x2 registers of one m16n8k16 A fragment, so the conversion only moves bits: a
// work unit is one prefill (n-tile, 4 k-stages) block of 18432 bytes from 18432 contiguous WGS bytes (unit_of); code
// words are re-paired (code_pair), scale bytes moved in 16-bit halves (scale_pair), and each warp's quads transpose
// their words through shared memory. The index and bit math is __host__ __device__ (host-testable).
//
// Derived from vjeux/okc-2026 (commit f35a41e, Apache-2.0), with changes by the Open Kernel Challenge team pegasus1134.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_runtime.h>
#include <stdint.h>

namespace muse_relayout {

constexpr int KDIM = 4096;  // K of both weights (H = I)
constexpr int N13 = 8192, N2 = 4096;  // rows: w13 = gate + up (2 I), w2 = H
constexpr int64_t WGS_BYTES13 = (int64_t)N13 * KDIM / 2 + (int64_t)N13 * KDIM / 16;  // one expert, codes + scales
constexpr int64_t WGS_BYTES2 = (int64_t)N2 * KDIM / 2 + (int64_t)N2 * KDIM / 16;
constexpr int NT13 = N13 / 128, NT2 = N2 / 128;  // prefill n-tiles per expert
constexpr int KSTAGES = 64, WBLK = 4608;         // prefill k-stages; bytes per (n-tile, k-stage) block
constexpr int WGS_PIECE = 9216;                  // WGS bytes per (256-row unit, stage, warpgroup), codes + scales
constexpr int UNIT_BYTES = 4 * WBLK;             // one work unit (either side)
constexpr int UNITS_PER_NTILE = KSTAGES / 4;     // = the 16 WGS stages
constexpr int WARPS = 9;                         // 8 code warps + 1 scale warp; a thread moves 4 x 16 B per unit
constexpr int THREADS = 32 * WARPS;
constexpr int MIN_BLOCKS = 4;  // 4 CTAs / SM: 56 registers, no spills (5 caps at 40 and spills)
static_assert(WARPS * 32 * 4 * 16 == UNIT_BYTES, "the CTA moves exactly one unit per pass");

// ---- bit helpers ----
__host__ __device__ __forceinline__ uint32_t rotl(uint32_t x, int n) {  // n in 1..31
#ifdef __CUDA_ARCH__
  return __funnelshift_l(x, x, n);
#else
  return (x << n) | (x >> (32 - n));
#endif
}

// __byte_perm(x, y, sel) for selectors whose nibbles are < 8: byte i of the result is byte sel[i] of {y, x}.
__host__ __device__ __forceinline__ uint32_t byte_perm(uint32_t x, uint32_t y, uint32_t sel) {
#ifdef __CUDA_ARCH__
  return __byte_perm(x, y, sel);
#else
  const uint64_t v = ((uint64_t)y << 32) | x;
  uint32_t r = 0;
  for (int i = 0; i < 4; ++i) r |= (uint32_t)((v >> (8 * ((sel >> (4 * i)) & 7))) & 0xFF) << (8 * i);
  return r;
#endif
}

// B8b decode of the prefill kernel's convert8 and of the WGS kernel: code bit b of register R's half up lands at bit
// (6, 7, 8, 15)[b] + 16 up of r[R].
constexpr uint32_t B8B_MASK = 0x81C081C0u;
__host__ __device__ __forceinline__ void b8b_decode(uint32_t q, uint32_t (&r)[4]) {
  const uint32_t u = rotl(q, 10);
  r[0] = (q ^ (q << 8)) & B8B_MASK;
  r[1] = (q << 4) & B8B_MASK;
  r[2] = u & B8B_MASK;
  r[3] = (u << 4) & B8B_MASK;
}

// The GF(2) inverse: registers 1..3 own word bits rotr(M, 4 / 10 / 14); register 0 owns bits 6, 22, 0 (its bit 8),
// 16 (its bit 24) and 7, 15, 23, 31 as a prefix XOR, and its bits 8, 24, 22 also read word bits 8, 24 (register
// 3's) and 14 (register 2's), which are XOR-ed back in.
__host__ __device__ __forceinline__ uint32_t b8b_encode(const uint32_t (&r)[4]) {
  const uint32_t r0 = r[0] & B8B_MASK;
  const uint32_t rest = ((r[1] & B8B_MASK) >> 4) | rotl(r[2] & B8B_MASK, 22) | rotl(r[3] & B8B_MASK, 18);
  uint32_t chain = r0 & 0x80808080u;
  chain ^= chain << 8;
  chain ^= chain << 16;
  const uint32_t own0 = (r0 & 0x00400040u) | ((r0 >> 8) & 0x00010001u) | (chain & 0x80808080u);
  return rest ^ own0 ^ ((rest >> 8) & 0x00010001u) ^ ((rest << 8) & 0x00400000u);
}

// (x, y) = (encode(a.r0, a.r1, b.r0, b.r1), encode(a.r2, a.r3, b.r2, b.r3)) for two B8b words a, b.
// With D = (a.r2 ^ b.r0, a.r3 ^ b.r1): x = a ^ encode(0, 0, D), y = b ^ encode(D, 0, 0); d holds D in register 2 / 3
// position (x's view), e = rotl(d, 10) in register 0 / 1 position (y's view). The multiply forms the prefix XOR of
// bits 7, 15, 23, 31 exactly: its operand has only those bits, so carries reach only bits 16 and 24.
__host__ __device__ __forceinline__ void code_pair(uint32_t a, uint32_t b, uint32_t& x, uint32_t& y) {
  const uint32_t d = ((a ^ rotl(b, 22)) & 0x77227722u) ^ (rotl(b, 30) & 0x40207020u);
  x = a ^ d ^ ((d >> 8) & 0x00010001u) ^ ((d << 8) & 0x00400000u);
  const uint32_t e = rotl(d, 10);
  y = b ^ (e & 0x085C085Cu) ^ ((e >> 8) & 0x00010001u) ^ (((e & 0x80808080u) * 0x01010101u) & 0x80808080u);
}

// Scales: a WGS word holds (t, grp pair, h) bytes; the prefill word takes the 16-bit (h = 0, 1) halves of one grp
// from two t: x for even grp, y for odd grp.
__host__ __device__ __forceinline__ void scale_pair(uint32_t a, uint32_t b, uint32_t& x, uint32_t& y) {
  x = byte_perm(a, b, 0x5410u);
  y = byte_perm(a, b, 0x7632u);
}

// A WGS lane's 4 words -> v[t]: its word j of destination lane t (t = 0..3) of the quad, where j = its own quad lane.
__host__ __device__ __forceinline__ void lane_words(bool scales, const uint32_t (&w)[4], uint32_t (&v)[4]) {
  if (scales) {
    scale_pair(w[0], w[2], v[0], v[1]);
    scale_pair(w[1], w[3], v[2], v[3]);
  } else {
    code_pair(w[0], w[2], v[0], v[1]);
    code_pair(w[1], w[3], v[2], v[3]);
  }
}

// ---- index math ----
struct Unit {
  int64_t src;  // byte offset of the unit in the weight's WGS tensor [E, bytes]
  int64_t dst;  // byte offset of the unit in the weight's prefill tensor [E, N/128, 64, 4608]
};

// Unit v = (expert * n-tiles + nt) * 16 + st of either weight: prefill k-stages 4 st .. 4 st + 3 of n-tile nt, from the
// WGS pieces (256-row unit v >> 5 across experts, stage st, warpgroups 2 (nt & 1), 2 (nt & 1) + 1); WGS experts are
// whole 256-row units, so one formula serves w13 and w2.
__host__ __device__ __forceinline__ Unit unit_of(int v) {
  Unit r;
  r.src = (int64_t)((v >> 5) * 64 + (v & 15) * 4 + ((v >> 4) & 1) * 2) * WGS_PIECE;
  r.dst = (int64_t)v * UNIT_BYTES;
  return r;
}

// grid-stride CTA b over [w13 units, w2 units]: its first w2 unit is the one whose joint index is congruent to b (every
// unit once, unit counts differ by <= 1)
__host__ __device__ __forceinline__ int first_w2_unit(int b, int grid, int units13) {
  return (b + grid - units13 % grid) % grid;
}

// Byte offsets in the unit of the 16 bytes lane `lane` of warp `warp` loads (src) and stores (dst) in pass `it`.
// Code warp = 16-row block bl of the n-tile, pass = k-stage grp, quad = row group g of the destination chunk; scale
// warp passes cover destination (bl, row-pair gp) = 8 it + quad, lane j storing k-stage j.
// Source: WGS piece pc, warp ws, lane group gw of the 256-row unit; prefill rows (bl, g) in WGS order:
//   w13: pc = bl & 1, ws = g >> 1, gw = 2 (bl >> 1) + (g & 1)  (_wgs_rows_a's channel permutation pi)
//   w2:  pc = bl >> 2, ws = bl & 3, gw = g
__host__ __device__ __forceinline__ void lane_offsets(bool gated, int warp, int it, int lane, int& src, int& dst) {
  const int q = lane >> 2, j = lane & 3;
  if (warp < 8) {
    const int bl = warp, g = q;
    const int pc = gated ? (bl & 1) : (bl >> 2);
    const int ws = gated ? (g >> 1) : (bl & 3);
    const int gw = gated ? 2 * (bl >> 1) + (g & 1) : g;
    src = pc * WGS_PIECE + it * 2048 + ws * 512 + gw * 64 + 16 * j;
    dst = it * WBLK + (bl * 8 + g) * 64 + 16 * j;
  } else {
    const int idx = 8 * it + q, bl = idx >> 2, gp = idx & 3;
    const int pc = gated ? (bl & 1) : (bl >> 2);
    const int ws = gated ? gp : (bl & 3);
    const int gw = gated ? 2 * (bl >> 1) : 2 * gp;
    src = pc * WGS_PIECE + 8192 + ws * 256 + gw * 32 + 16 * j;
    dst = j * WBLK + 4096 + (bl * 4 + gp) * 16;
  }
}

// Quad transpose in a warp's 128-word buffer: lane (quad q, j) writes v[t] at word xchg_store_word(lane, t), lane
// (q, t) reads vector xchg_load_vec(lane); the XOR swizzle by (q >> 1) makes STS.32 and LDS.128 conflict-free.
__host__ __device__ __forceinline__ int xchg_store_word(int lane, int t) {
  const int q = lane >> 2;
  return q * 16 + ((t ^ ((q >> 1) & 3)) << 2) + (lane & 3);
}
__host__ __device__ __forceinline__ int xchg_load_vec(int lane) {
  const int q = lane >> 2;
  return q * 4 + ((lane & 3) ^ ((q >> 1) & 3));
}

// ---- kernel ----
__device__ __forceinline__ uint4 ld_stream(const uint8_t* p) {
  uint4 v;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(p));
  return v;
}

__device__ __forceinline__ void st_stream(uint8_t* p, const uint4& v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

// Moves units first, first + gridDim.x, ... < count of one weight: this thread's lane offsets are loop-invariant.
template <bool GATED, bool SCALES>
__device__ __forceinline__ void move_units(const uint8_t* __restrict__ wgs, uint8_t* __restrict__ out, int first,
                                           int count, uint32_t (&xbuf)[2][128], int warp, int lane) {
  int soff[4], doff[4];
#pragma unroll
  for (int it = 0; it < 4; ++it) lane_offsets(GATED, warp, it, lane, soff[it], doff[it]);
  for (int v = first; v < count; v += gridDim.x) {
    const Unit un = unit_of(v);
    const uint8_t* src = wgs + un.src;
    uint8_t* dst = out + un.dst;
    uint4 in[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) in[it] = ld_stream(src + soff[it]);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const uint32_t w[4] = {in[it].x, in[it].y, in[it].z, in[it].w};
      uint32_t x[4];
      lane_words(SCALES, w, x);
      // two buffers: a lane rewrites buffer it & 1 only after the next pass's __syncwarp, which follows all reads
      uint32_t* buf = xbuf[it & 1];
#pragma unroll
      for (int t = 0; t < 4; ++t) buf[xchg_store_word(lane, t)] = x[t];
      __syncwarp();
      st_stream(dst + doff[it], reinterpret_cast<const uint4*>(buf)[xchg_load_vec(lane)]);
    }
  }
}

// Persistent: CTA b moves units b, b + grid, ... of [w13 units, w2 units]; 8 code warps (one 16-row block each) and the
// scale warp run 4 passes of 32 lanes x 16 bytes per unit.
__global__ void __launch_bounds__(THREADS, MIN_BLOCKS)
    prefill_relayout_kernel(const uint8_t* __restrict__ wgs13, const uint8_t* __restrict__ wgs2,
                            uint8_t* __restrict__ out13, uint8_t* __restrict__ out2, int num_experts) {
  __shared__ __align__(16) uint32_t xbuf[WARPS][2][128];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int units13 = num_experts * NT13 * UNITS_PER_NTILE, units2 = num_experts * NT2 * UNITS_PER_NTILE;
  const int grid = (int)gridDim.x, b = (int)blockIdx.x;
  const int first2 = first_w2_unit(b, grid, units13);
  if (warp < 8) {
    move_units<true, false>(wgs13, out13, b, units13, xbuf[warp], warp, lane);
    move_units<false, false>(wgs2, out2, first2, units2, xbuf[warp], warp, lane);
  } else {
    move_units<true, true>(wgs13, out13, b, units13, xbuf[warp], warp, lane);
    move_units<false, true>(wgs2, out2, first2, units2, xbuf[warp], warp, lane);
  }
}

}  // namespace muse_relayout

namespace sglang {

// One MoE layer's local experts, WGS -> prefill layout: wgs_w13 uint8 [E, 8192 * 4096 * 9 / 16] and wgs_w2 uint8
// [E, 4096 * 4096 * 9 / 16] (as prepare_nvfp4_wgs_weights writes them) -> out_w13 uint8 [E, 64, 64, 4608] and out_w2
// uint8 [E, 32, 64, 4608]. All contiguous, 16-byte aligned, on one device; outputs must not overlap inputs.
inline void muse_nvfp4_prefill_relayout_run(tvm::ffi::TensorView wgs_w13, tvm::ffi::TensorView wgs_w2,
                                            tvm::ffi::TensorView out_w13, tvm::ffi::TensorView out_w2) {
  using host::RuntimeCheck;
  using namespace muse_relayout;
  const tvm::ffi::TensorView ts[4] = {wgs_w13, wgs_w2, out_w13, out_w2};
  const char* names[4] = {"wgs_w13", "wgs_w2", "out_w13", "out_w2"};
  RuntimeCheck(wgs_w13.ndim() == 2 && wgs_w13.size(1) == WGS_BYTES13, "wgs_w13 must be [E, ", WGS_BYTES13, "]");
  const int64_t E = wgs_w13.size(0);
  RuntimeCheck(wgs_w2.ndim() == 2 && wgs_w2.size(0) == E && wgs_w2.size(1) == WGS_BYTES2, "wgs_w2 must be [", E,
               ", ", WGS_BYTES2, "]");
  RuntimeCheck(out_w13.ndim() == 4 && out_w13.size(0) == E && out_w13.size(1) == NT13 && out_w13.size(2) == KSTAGES &&
                   out_w13.size(3) == WBLK,
               "out_w13 must be [", E, ", ", NT13, ", ", KSTAGES, ", ", WBLK, "]");
  RuntimeCheck(out_w2.ndim() == 4 && out_w2.size(0) == E && out_w2.size(1) == NT2 && out_w2.size(2) == KSTAGES &&
                   out_w2.size(3) == WBLK,
               "out_w2 must be [", E, ", ", NT2, ", ", KSTAGES, ", ", WBLK, "]");
  RuntimeCheck(E <= 1024, "at most 1024 experts per call, got ", E);
  uintptr_t ptr[4];
  for (int i = 0; i < 4; ++i) {
    RuntimeCheck(host::is_type<uint8_t>(ts[i].dtype()), names[i], " must be uint8");
    RuntimeCheck(ts[i].is_contiguous(), names[i], " must be contiguous");
    RuntimeCheck(ts[i].device().device_type == kDLCUDA && ts[i].device().device_id == wgs_w13.device().device_id,
                 names[i], " must be on the CUDA device of wgs_w13");
    ptr[i] = reinterpret_cast<uintptr_t>(ts[i].data_ptr()) + ts[i].byte_offset();
    RuntimeCheck((ptr[i] & 15) == 0, names[i], " must be 16-byte aligned");
  }
  const uint64_t bytes[4] = {(uint64_t)(E * WGS_BYTES13), (uint64_t)(E * WGS_BYTES2), (uint64_t)(E * WGS_BYTES13),
                             (uint64_t)(E * WGS_BYTES2)};
  for (int i = 2; i < 4; ++i)  // an output must not overlap any other tensor
    for (int k = 0; k < 4; ++k)
      RuntimeCheck(k == i || ptr[i] + bytes[i] <= ptr[k] || ptr[k] + bytes[k] <= ptr[i], names[i],
                   " must not overlap ", names[k]);
  if (E == 0) return;

  int sms = 0;
  host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, wgs_w13.device().device_id));
  static const int per_sm = [] {
    int n = 0;
    host::RuntimeDeviceCheck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, prefill_relayout_kernel, THREADS, 0));
    return n > 0 ? n : 1;
  }();
  const int64_t units = E * (NT13 + NT2) * UNITS_PER_NTILE;
  const int64_t grid = units < (int64_t)sms * per_sm ? units : (int64_t)sms * per_sm;
  const cudaStream_t stream = host::LaunchKernel::resolve_device(wgs_w13.device());
  host::LaunchKernel(dim3((unsigned)grid), dim3(THREADS), stream)(
      prefill_relayout_kernel, reinterpret_cast<const uint8_t*>(ptr[0]), reinterpret_cast<const uint8_t*>(ptr[1]),
      reinterpret_cast<uint8_t*>(ptr[2]), reinterpret_cast<uint8_t*>(ptr[3]), (int)E);
}

}  // namespace sglang
