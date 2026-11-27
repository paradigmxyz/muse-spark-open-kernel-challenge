/**
 * \brief Muse Spark SM90 NVFP4 routed experts (W4A16): a grouped GEMM writing the Marlin path's un-combined expert
 * outputs, row `t * top_k + k` of `out` ([M * top_k, H]); other ranks' routes are left unwritten, as there.
 * count -> scatter (routes grouped per local expert) -> G1 (gate and up, SiLU * up) -> G2, one persistent launch per
 * row-width class, chained by PDL. CUDA-graph safe: scatter re-arms the class counters and the done table every call.
 * Which rows share a group never changes a value.
 *
 * Values and rounding points are Marlin's (bf16(acc) * global scale per GEMM, then `silu_and_mul`'s SiLU); only the
 * FP32 summation order inside the GEMMs differs. Each output is summed inside one CTA in a fixed order: chains of
 * kChainUnits K units (128 each) on the tensor cores, added to an FP32 total in K order, so for one kChainUnits it
 * does not depend on the rest of the batch. The op picks kChainUnits per call, the longest chain whose error against
 * FP64 stays at or below Marlin's at that call size: 2, or 4 from `_LONG_CHAIN_MIN_TOKENS` (`_chain_units` in
 * ops/moe/muse_spark_w4a16.py).
 *
 * Weight units (`ops/moe/muse_spark_w4a16_units.py`): 256-row tiles x (K / 128) units of kUnitBytes; a unit holds two
 * 64-wide K groups of E2M1 codes in wgmma A-fragment order, then their e5m3 block scales: the checkpoint's NVFP4
 * values, re-encoded losslessly. Dequantization reproduces Marlin's bit for bit, exponent offsets included: code
 * (q * 2^-126) times scale (s * 2^7) is q * s * 2^-119, and the epilogues round at that exponent before multiplying
 * by bf16(gs) * 2^119.
 */
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

// Row groups run at n = 16, 32, 48 and 64; n = 48 is one of CuTe's extended GMMA shapes.
#ifndef CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
#define CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
#endif
#include <cute/arch/mma_sm90.hpp>

#include <cstdint>
#include <cuda_bf16.h>
#include <utility>

namespace sglang::muse_spark::w4a16 {

inline constexpr int kUnitK = 128;                            // K covered by one unit
inline constexpr int kUnitCodeBytes = 2 * 8192;               // two 64-wide K groups of codes
inline constexpr int kUnitBytes = kUnitCodeBytes + 2 * 1024;  // plus their scales
inline constexpr int kTileRows = 256;                         // output rows per weight tile

SGL_DEVICE uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

/// \brief wgmma descriptor of a K-major, 128B-swizzled operand tile at shared byte offset `saddr`
/// (leading byte offset 16 B, stride byte offset 1024 B).
SGL_DEVICE uint64_t smem_desc_sw128(uint32_t saddr) {
  uint64_t d;
  asm("mov.b64 %0, {%1, %2};" : "=l"(d) : "r"(((saddr & 0x3FFFFu) >> 4) | 0x10000u), "r"(0x40000040u));
  return d;
}

/// \brief BF16x2 product of `a` with the low (or high) BF16 of `s2` broadcast to both halves.
template <bool kHigh>
SGL_DEVICE uint32_t bf16x2_scale(uint32_t a, uint32_t s2) {
  const auto s = *reinterpret_cast<const __nv_bfloat162*>(&s2);
  const __nv_bfloat162 r =
      __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a), kHigh ? __high2bfloat162(s) : __low2bfloat162(s));
  return *reinterpret_cast<const uint32_t*>(&r);
}

/// \brief Two e5m3 scale bytes (byte `lo` and `lo + 1` of `bytes`) as BF16x2 s * 2^7: the byte lands in exponent
/// and mantissa bits [4, 12) on top of the bias pattern 0x3E80 (exponent field 125).
/// E4M3-subnormal block scales, normalised by the repack, keep their value; Marlin at 297e54fd drops them (#48907).
template <int kByte>
SGL_DEVICE uint32_t decode_scales(uint32_t bytes) {
  constexpr uint32_t kSel = kByte == 0 ? 0x4140u : 0x4342u;
  return __byte_perm(bytes, 0u, kSel) * 16u + 0x3E803E80u;
}

/// \brief Eight E2M1 codes of one word (repack bit order) times their block scale: four A-fragment registers.
SGL_DEVICE void dequant_word(uint32_t q, uint32_t s2, uint32_t* a) {
  constexpr uint32_t kMask = 0x81C081C0u;  // sign, 2 exponent bits and 1 mantissa bit of each BF16 half
  a[0] = bf16x2_scale<false>(q & kMask, s2);
  a[1] = bf16x2_scale<true>(__funnelshift_l(q, q, 10) & kMask, s2);
  a[2] = bf16x2_scale<false>(__funnelshift_l(q, q, 13) & kMask, s2);
  a[3] = bf16x2_scale<true>(((q & 0x001B001Bu) * 0x4108u) & kMask, s2);
}

/// \brief `wgmma.fence` that also orders the A registers and B descriptors written before it.
SGL_DEVICE void wgmma_fence_operands(const uint32_t (&a)[2][8], uint64_t d0, uint64_t d1) {
  asm volatile("wgmma.fence.sync.aligned;" ::"r"(a[0][0]),
               "r"(a[0][1]),
               "r"(a[0][2]),
               "r"(a[0][3]),
               "r"(a[0][4]),
               "r"(a[0][5]),
               "r"(a[0][6]),
               "r"(a[0][7]),
               "r"(a[1][0]),
               "r"(a[1][1]),
               "r"(a[1][2]),
               "r"(a[1][3]),
               "r"(a[1][4]),
               "r"(a[1][5]),
               "r"(a[1][6]),
               "r"(a[1][7]),
               "l"(d0),
               "l"(d1)
               : "memory");
}

using ScaleOut = cute::SM90::GMMA::ScaleOut;

template <int kN, std::size_t... I>
SGL_DEVICE void
wgmma_rs_impl(float* d, const uint32_t* a, uint64_t desc_b, ScaleOut scale_d, std::index_sequence<I...>) {
  using Op = decltype(cute::SM90::GMMA::rs_op_selector<
                      cute::bfloat16_t,
                      cute::bfloat16_t,
                      float,
                      cute::Shape<cute::_64, cute::Int<kN>, cute::_16>>());
  Op::fma(a[0], a[1], a[2], a[3], desc_b, d[I]..., scale_d);
}

/// \brief d[64 x kN] (+)= A (registers, BF16) * B (shared, BF16, K-major), FP32 accumulate: one wgmma m64nNk16;
/// `ScaleOut::Zero` ignores d's old value (starts a chain).
template <int kN>
SGL_DEVICE void wgmma_rs(float* d, const uint32_t* a, uint64_t desc_b, ScaleOut scale_d = ScaleOut::One) {
  wgmma_rs_impl<kN>(d, a, desc_b, scale_d, std::make_index_sequence<kN / 2>{});
}

SGL_DEVICE void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}

template <int kPending>
SGL_DEVICE void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(kPending) : "memory");
}

/// \brief Pins registers an in-flight wgmma reads or writes, so the compiler neither reuses nor reads them across
/// `wgmma.wait_group` (CUTLASS's `warpgroup_fence_operand`).
template <int kCount>
SGL_DEVICE void fence_regs(float* r) {
#pragma unroll
  for (int i = 0; i < kCount; ++i)
    asm volatile("" : "+f"(r[i])::"memory");
}
template <int kCount>
SGL_DEVICE void fence_regs(uint32_t* r) {
#pragma unroll
  for (int i = 0; i < kCount; ++i)
    asm volatile("" : "+r"(r[i])::"memory");
}

/// \brief Marlin's output rounding `__hmul2(bf16(acc), global_scale)`. BF16 arithmetic keeps subnormals, so the
/// result does not depend on fast-math (flush-to-zero). `scale` is bf16(gs) * 2^119, exact in BF16.
SGL_DEVICE float round_scaled(float acc, __nv_bfloat16 scale) {
  return __bfloat162float(__hmul(__float2bfloat16_rn(acc), scale));
}

/// \brief Global -> shared bulk copy completing on `bar`'s transaction count.
SGL_DEVICE void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src),
               "r"(bytes),
               "r"(device::ptx::to_shared(bar))
               : "memory");
}

SGL_DEVICE uint4 lds128(uint32_t a) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
}

SGL_DEVICE uint32_t lds32(uint32_t a) {
  uint32_t r;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(a));
  return r;
}

/// \brief `g / (1 + expf(-g)) * u` as the JIT build (--use_fast_math) compiles silu_and_mul, instruction for
/// instruction; pinned over every BF16 gate value by test_muse_spark_w4a16.py::test_silu_matches_stock.
SGL_DEVICE float silu_mul(float g, float u) {
  float h;
  asm("{\n.reg .f32 t;\n"
      "mul.ftz.f32 t, %1, 0fBFB8AA3B;\n"
      "ex2.approx.ftz.f32 t, t;\n"
      "add.ftz.f32 t, t, 0f3F800000;\n"
      "div.approx.ftz.f32 t, %1, t;\n"
      "mul.ftz.f32 %0, %2, t;\n}"
      : "=f"(h)
      : "f"(g), "f"(u));
  return h;
}

/// \brief `out[r][j] = bf16(silu_mul(gate_up[r][j], gate_up[r][d + j]))`: the G1 epilogue's SiLU and rounding on
/// [rows, 2 d] BF16, so tests can compare it with silu_and_mul.
__global__ void
silu_mul_rows_kernel(const __nv_bfloat16* __restrict__ gate_up, __nv_bfloat16* __restrict__ out, int rows, int d) {
  const int64_t n = static_cast<int64_t>(rows) * d;
  for (int64_t k = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; k < n;
       k += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t r = k / d, j = k - r * d;
    const float g = __bfloat162float(gate_up[r * 2 * d + j]), u = __bfloat162float(gate_up[r * 2 * d + d + j]);
    out[k] = __float2bfloat16_rn(silu_mul(g, u));
  }
}

// Local experts per rank: one scatter thread each, and 8 bits of the work-item word.
inline constexpr int kMaxLocalExperts = 256;
// Up to this many routes, one scatter launch also counts them (every block reads every route id), so the count
// launch and its zero fill are skipped.
inline constexpr int kCountInBlockRoutes = 1536;
inline constexpr int kRowAlign = 8;  // per-expert row padding: one 8-row swizzle period of the activation tiles
// Rows per GEMM group, the widest wgmma N used here: an accumulator chain and the FP32 total of 256 x 64 outputs
// take 128 registers per consumer thread, the room left under the setmaxnreg budget beside the A fragments.
inline constexpr int kGroupRows = 64;
// Pair groups: 128 rows of one expert, run as half-tile items (128 weight rows x 128 rows at wgmma N = 128), which
// dequantize each weight register once for twice the rows.
inline constexpr int kPairRows = 128;
// An expert whose rows exceed its last pair by at most this many runs that pair at wgmma N = kPairRows + kPairExtraRows
// (class 4) instead of adding a 16-row group, which reads and dequantizes every weight tile again for those rows.
inline constexpr int kPairExtraRows = 16;
inline constexpr int kSmemPerCta = 227 * 1024;  // SM90's opt-in dynamic shared memory per CTA

/// \brief Shared memory of a ring of `stages` stages, each one weight unit plus two 64-wide K groups of `rows`
/// activation rows, + 1 KB to align the ring to the swizzle atom.
constexpr int ring_smem_bytes(int rows, int stages) {
  return stages * (2 * rows * 128 + kUnitBytes) + 1024;
}

// Ring stages of the narrow class: with few rows per expert, the weight bytes in flight set the DRAM rate.
inline constexpr int kNarrowStages = 8;

/// \brief The widest group, in wgmma N steps of 16 up to kGroupRows, whose kNarrowStages-stage ring fits a CTA
/// (the kernel's 32 B of static shared memory per stage aside).
constexpr int narrow_group_rows() {
  int rows = 16;
  while (rows + 16 <= kGroupRows && ring_smem_bytes(rows + 16, kNarrowStages) <= kSmemPerCta)
    rows += 16;
  return rows;
}

// Narrow calls (at most kNarrowRows tokens) group rows by kNarrowRows: with distinct top-k ids an expert then fits
// one group, so no weight tile is read twice.
inline constexpr int kNarrowRows = narrow_group_rows();
static_assert(kNarrowRows > 16, "the narrow class runs two widths, 16 and kNarrowRows");

/// \brief Shared-memory ring of one width class: a stage holds one weight unit and the two 64-wide K groups of
/// activations of the class's widest group.
template <int kCls>
struct Ring {
  static constexpr bool kNarrow = kCls == 2;
  static constexpr bool kPair = kCls == 3 || kCls == 4;
  static constexpr int kRows = kNarrow     ? kNarrowRows
                               : kCls == 4 ? kPairRows + kPairExtraRows
                               : kPair     ? kPairRows
                                           : kGroupRows;
  // Pair stages hold half a unit; 5 is the most that fits beside the G1 epilogue's exchange buffer.
  static constexpr int kStages = kNarrow ? kNarrowStages : kCls == 3 ? 5 : 4;
  static constexpr int kActBytes = kRows * 128;  // one 64-wide K group of activations, kRows rows x 128 B
  static constexpr int kWeightBytes = kPair ? kUnitBytes / 2 : kUnitBytes;
  static constexpr int kStageBytes = 2 * kActBytes + kWeightBytes;
  // Pair G1 items swap half of their gate and up values through shared memory: 2 x 64 rows x 64 features, BF16.
  static constexpr int kXchgBytes = kPair ? kRows * 64 * 2 : 0;
  static constexpr int kSmemBytes = kPair ? kStages * kStageBytes + kXchgBytes + 1024 : ring_smem_bytes(kRows, kStages);
  static_assert(kStageBytes % 1024 == 0, "stages start on the 128B-swizzle atom");
  static_assert(kSmemBytes <= kSmemPerCta, "the ring fits a CTA's shared memory");
};

/// \brief Expert shape: hidden size H (GEMM1 K, GEMM2 N), intermediate size I (GEMM2 K) and top-k. kSecond: local
/// experts from GemmParams::split on read a second weight table (EP work stealing's staged experts); off, the code is
/// exactly the one-table kernel.
template <int kHiddenSize, int kInterSize, int kTopKRoutes, int kChainUnitsK, bool kSecondTable = false>
struct Shape {
  static constexpr bool kSecond = kSecondTable;
  static constexpr int kHidden = kHiddenSize;
  static constexpr int kInter = kInterSize;
  static constexpr int kTopK = kTopKRoutes;
  static constexpr int kChainUnits = kChainUnitsK;
  static constexpr int kG1Tiles = 2 * kInter / kTileRows;  // gate and up rows, 256 per tile
  static constexpr int kG2Tiles = kHidden / kTileRows;
  static constexpr int kG1Units = kHidden / kUnitK;  // units along K per tile
  static constexpr int kG2Units = kInter / kUnitK;
  static constexpr int kScatterChunks = kHidden / (256 * 8);  // 16-byte chunks per scatter thread
  static_assert(kHidden % (256 * 8) == 0, "the scatter copies a row as 256 threads x 16 B chunks");
  static_assert(kHidden % kTileRows == 0 && kInter % kUnitK == 0, "unit layout: 256-row tiles, 128-wide K units");
  static_assert(kTopK > 0, "top-k");
  static_assert(
      kChainUnits > 0 && kG1Units % kChainUnits == 0 && kG2Units % kChainUnits == 0,
      "K of both GEMMs is a whole number of accumulator chains");
};

// Width classes: groups run at their row count rounded up to 16, one kernel instantiation per class (more widths
// in one consumer make ptxas serialize its wgmma). 0 (64, 16) and 1 (48, 32): 64-row groups; 2 (32, 16): a narrow
// call's groups; 3 (128) and 4 (144): a wide call's pair groups.
inline constexpr int kNumClasses = 5;
inline constexpr int kNarrowClass = 2;
inline constexpr int kPairClass = 3;
inline constexpr int kWidePairClass = 4;
inline constexpr int kNumWidths = 4;
__device__ constexpr int kWidthOrder[kNumWidths] = {64, 16, 48, 32};
__device__ constexpr int kClassStart[kNumWidths] = {0, -1, 1, -1};
// ctl: [0] number of groups; class c at 4 + 4c: [first group, end group, G1 item counter, G2 item counter].
inline constexpr int kCtlInts = 4 + 4 * kNumClasses;
SGL_DEVICE int ctl_index(int cls) {
  return 4 + 4 * cls;
}

SGL_DEVICE int group_width(int rows) {
  return rows <= 16 ? 16 : rows <= 32 ? 32 : rows <= 48 ? 48 : 64;
}

inline constexpr bool is_narrow_call(int64_t num_tokens) {
  return num_tokens <= kNarrowRows;
}

// Pair groups need an expert with 128 rows; they pay from 1024 tokens.
inline constexpr int kPairMinTokens = 1024;
inline constexpr bool is_pair_call(int64_t num_tokens) {
  return num_tokens >= kPairMinTokens;
}

/// \brief Exclusive prefix sum of `v` over a 256-thread block (thread order); `total` gets the block's sum. Every
/// thread of the block must call it; `tmp` holds 8 ints of shared memory.
SGL_DEVICE int block_exclusive_scan(int v, int* tmp, int& total) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int incl = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int u = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += u;
  }
  if (lane == 31) tmp[warp] = incl;
  __syncthreads();
  int before = 0;
  total = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int w = tmp[k];
    before += k < warp ? w : 0;
    total += w;
  }
  __syncthreads();
  return before + incl - v;
}

__global__ void __launch_bounds__(256) count_kernel(
    const int32_t* __restrict__ ids,
    int num_routes,
    int local_start,
    int num_local,
    int32_t* __restrict__ lids,
    int32_t* __restrict__ cnt,
    int32_t* __restrict__ rank) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  int e = kMaxLocalExperts;
  if (i < num_routes) {
    const int v = ids[i] - local_start;
    e = (v >= 0 && v < num_local) ? v : kMaxLocalExperts;
    lids[i] = e < kMaxLocalExperts ? e : -1;
  }
  const bool local = i < num_routes && e < kMaxLocalExperts;
  const unsigned active = __ballot_sync(0xffffffffu, local);
  if (local) {
    const int lane = threadIdx.x & 31;
    const unsigned peers = __match_any_sync(active, e);
    const int leader = __ffs(peers) - 1;
    int base = 0;
    if (lane == leader) base = atomicAdd(&cnt[e], __popc(peers));
    base = __shfl_sync(peers, base, leader);
    rank[i] = base + __popc(peers & ((1u << lane) - 1u));
  } else if (i < num_routes) {
    rank[i] = -1;
  }
}

__global__ void zero_kernel(int32_t* __restrict__ p, int n) {
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    p[i] = 0;
}

/// \brief A route's local expert, or -1 when the expert is on another rank.
SGL_DEVICE int local_expert(const int32_t* ids, int i, int local_start, int num_local) {
  const int v = ids[i] - local_start;
  return v >= 0 && v < num_local ? v : -1;
}

/// \brief Wide-call groups of local expert `tid` (`c` rows from `base`): its 128-row pair groups first (with
/// `pairs`), then 64-row groups, full first, tails by width. Returns the number of groups.
SGL_DEVICE int layout_wide(int c, int base, int* scan_tmp, int4* groups, int32_t* ctl, bool pairs) {
  const int tid = threadIdx.x;
  // A last part of 113-127 rows would run as a full and a 64-wide tail group: it runs as a padded pair group. A last
  // part of 1..kPairExtraRows rows joins the expert's last pair as a wide pair group.
  const int rem = c % kPairRows;
  const bool wide = pairs && c > kPairRows && rem > 0 && rem <= kPairExtraRows;
  const int num_pair_rows = !pairs ? 0 : c / kPairRows + (rem > kPairRows - 16 ? 1 : 0) - (wide ? 1 : 0);
  int num_pairs, num_wide;
  const int pair_base = block_exclusive_scan(num_pair_rows, scan_tmp, num_pairs);
  for (int b = 0; b < num_pair_rows; ++b)
    groups[pair_base + b] = make_int4(tid, base + b * kPairRows, min(kPairRows, c - b * kPairRows), kPairRows);
  const int wide_pos = block_exclusive_scan(wide ? 1 : 0, scan_tmp, num_wide);
  if (wide)
    groups[num_pairs + wide_pos] =
        make_int4(tid, base + num_pair_rows * kPairRows, kPairRows + rem, kPairRows + kPairExtraRows);
  c = wide ? 0 : max(0, c - num_pair_rows * kPairRows);
  base += num_pair_rows * kPairRows;
  const int num_pair_groups = num_pairs + num_wide;
  const int full = c / kGroupRows, tail = c - full * kGroupRows;
  int num_full;
  const int full_base = num_pair_groups + block_exclusive_scan(full, scan_tmp, num_full);
  for (int b = 0; b < full; ++b)
    groups[full_base + b] = make_int4(tid, base + b * kGroupRows, kGroupRows, kGroupRows);
  const int width = tail ? group_width(tail) : 0;
  int next = num_pair_groups + num_full;
#pragma unroll
  for (int k = 0; k < kNumWidths; ++k) {
    const int wk = kWidthOrder[k];
    if (tid == 0 && kClassStart[k] >= 0) {
      ctl[ctl_index(kClassStart[k])] = kClassStart[k] == 0 ? num_pair_groups : next;
      if (kClassStart[k] > 0) ctl[ctl_index(kClassStart[k] - 1) + 1] = next;
    }
    int num_wk;
    const int pos = block_exclusive_scan(width == wk ? 1 : 0, scan_tmp, num_wk);
    if (width == wk) groups[next + pos] = make_int4(tid, base + full * kGroupRows, tail, wk);
    next += num_wk;
  }
  if (tid == 0) {
    ctl[ctl_index(1) + 1] = next;
    ctl[ctl_index(kNarrowClass)] = ctl[ctl_index(kNarrowClass) + 1] = next;
    ctl[ctl_index(kPairClass)] = 0;
    ctl[ctl_index(kPairClass) + 1] = num_pairs;
    ctl[ctl_index(kWidePairClass)] = num_pairs;
    ctl[ctl_index(kWidePairClass) + 1] = num_pair_groups;
  }
  return next;
}

/// \brief The narrow call's kNarrowRows-row groups (narrow class): full groups, then tails of width kNarrowRows and 16.
SGL_DEVICE int layout_narrow(int c, int base, int* scan_tmp, int4* groups, int32_t* ctl) {
  const int tid = threadIdx.x;
  const int full = c / kNarrowRows, tail = c - full * kNarrowRows;
  int num_full;
  const int full_base = block_exclusive_scan(full, scan_tmp, num_full);
  for (int b = 0; b < full; ++b)
    groups[full_base + b] = make_int4(tid, base + b * kNarrowRows, kNarrowRows, kNarrowRows);
  const int width = tail == 0 ? 0 : tail <= 16 ? 16 : kNarrowRows;
  int next = num_full;
  constexpr int kWidths[2] = {kNarrowRows, 16};
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int wk = kWidths[k];
    int num_wk;
    const int pos = block_exclusive_scan(width == wk ? 1 : 0, scan_tmp, num_wk);
    if (width == wk) groups[next + pos] = make_int4(tid, base + full * kNarrowRows, tail, wk);
    next += num_wk;
  }
  if (tid == 0) {
    ctl[ctl_index(0)] = ctl[ctl_index(0) + 1] = ctl[ctl_index(1)] = ctl[ctl_index(1) + 1] = 0;
    ctl[ctl_index(kPairClass)] = ctl[ctl_index(kPairClass) + 1] = 0;
    ctl[ctl_index(kWidePairClass)] = ctl[ctl_index(kWidePairClass) + 1] = 0;
    ctl[ctl_index(kNarrowClass)] = 0;
    ctl[ctl_index(kNarrowClass) + 1] = next;
  }
  return next;
}

/// \brief One CTA per token: copies the token's local routes into their expert's rows; block 0 also lays out the
/// groups and re-arms ctl and done. xs: [64 K groups][rows][128 B], 128B-swizzled. kCountInBlock: every block counts
/// all the routes itself (at most kCountInBlockRoutes) instead of reading count_kernel's tables.
template <class S, bool kCountInBlock>
__global__ void __launch_bounds__(256) scatter_kernel(
    const uint32_t* __restrict__ x,
    const int32_t* __restrict__ ids,
    int num_routes,
    int local_start,
    int num_local,
    int32_t* __restrict__ lids,
    const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ rank,
    uint4* __restrict__ xs,
    int rows_cap,
    int32_t* __restrict__ inv,
    int4* __restrict__ groups,
    int32_t* __restrict__ ctl,
    int32_t* __restrict__ done,
    bool narrow,
    bool pairs) {
  static_assert(kMaxLocalExperts == 256, "one scatter thread per local expert");
  __shared__ int sbase[kMaxLocalExperts];
  __shared__ int scan_tmp[8];
  __shared__ int scount[kCountInBlock ? kMaxLocalExperts : 1];
  __shared__ int2 sroute[kCountInBlock ? S::kTopK : 1];  // (local expert, rank) of this block's routes
  const int t = blockIdx.x, tid = threadIdx.x;
  int c;
  if constexpr (kCountInBlock) {
    const int lane = tid & 31, warp = tid >> 5;
    scount[tid] = 0;
    __syncthreads();
    for (int i = tid; i < num_routes; i += 256) {
      const int e = local_expert(ids, i, local_start, num_local);
      if (e >= 0) atomicAdd(&scount[e], 1);
    }
    // Rank of route i = the earlier routes to the same expert; one warp per route of this token.
    for (int k = warp; k < S::kTopK; k += 8) {
      const int i = t * S::kTopK + k;
      const int e = local_expert(ids, i, local_start, num_local);
      int r = 0;
      if (e >= 0)
        for (int j0 = 0; j0 < i; j0 += 32) {
          const int j = j0 + lane;
          r += __popc(__ballot_sync(0xffffffffu, j < i && local_expert(ids, j, local_start, num_local) == e));
        }
      if (lane == 0) {
        sroute[k] = make_int2(e, r);
        lids[i] = e;
      }
    }
    __syncthreads();
    c = scount[tid];
  } else {
    c = cnt[tid];
  }
  const int padded = (c + kRowAlign - 1) & ~(kRowAlign - 1);
  int sum;
  const int base = block_exclusive_scan(padded, scan_tmp, sum);
  sbase[tid] = base;
  if (t == 0) {
    const int num_groups =
        narrow ? layout_narrow(c, base, scan_tmp, groups, ctl) : layout_wide(c, base, scan_tmp, groups, ctl, pairs);
    for (int g = tid; g < num_groups; g += 256)
      done[g] = 0;
    if (tid == 0) {
      ctl[0] = num_groups;
      for (int c2 = 0; c2 < kNumClasses; ++c2)
        ctl[ctl_index(c2) + 2] = ctl[ctl_index(c2) + 3] = 0;
    }
  }
  __syncthreads();
  const uint32_t* src = x + static_cast<size_t>(t) * (S::kHidden / 2);
  uint4 v[S::kScatterChunks];
#pragma unroll
  for (int h = 0; h < S::kScatterChunks; ++h) {
    const int j = tid + 256 * h;
    const uint32_t* s = src + (j >> 3) * 32 + (j & 7);
    v[h] = make_uint4(s[0], s[8], s[16], s[24]);
  }
#pragma unroll 1
  for (int k = 0; k < S::kTopK; ++k) {
    const int i = t * S::kTopK + k;
    const int e = kCountInBlock ? sroute[k].x : lids[i];
    if (e < 0) continue;
    const int p = sbase[e] + (kCountInBlock ? sroute[k].y : rank[i]);
    if (tid == 0) inv[p] = i;
#pragma unroll
    for (int h = 0; h < S::kScatterChunks; ++h) {
      const int j = tid + 256 * h, g = j >> 3, c = j & 7;
      xs[(static_cast<size_t>(g) * rows_cap + p) * 8 + (c ^ (p & 7))] = v[h];
    }
  }
}

struct GemmParams {
  const uint8_t* __restrict__ units;  // [num_local, tiles, units along K, kUnitBytes]
  const int4* __restrict__ groups;    // (local expert, first row, rows, width)
  int32_t* __restrict__ ctl;
  const uint8_t* __restrict__ act;       // [64 K groups][rows_cap][128 B]
  const __nv_bfloat16* __restrict__ gs;  // [num_local] bf16(global scale) * 2^119 (units_global_scale)
  __nv_bfloat16* __restrict__ out;       // G1: intermediate, same layout as act; G2: [M * top_k, H]
  const int32_t* __restrict__ inv;       // grouped row -> route index t * top_k + k
  int32_t* __restrict__ done;            // per-group count of finished G1 tiles
  int rows_cap;
  int split;  // Shape::kSecond only: local experts >= split are in units_b / gs_b
  const uint8_t* __restrict__ units_b;
  const __nv_bfloat16* __restrict__ gs_b;
};

/// \brief Work-item word layout (shared memory, producer to consumers): x = local expert | tile << 8, y = first
/// row, z = rows | (halves - 1) << 16 | half << 17, w = width | group << 8.
SGL_DEVICE int4 item_word(int4 group, int gi, int tile, int halves, int half) {
  return make_int4(group.x | (tile << 8), group.y, group.z | ((halves - 1) << 16) | (half << 17), group.w | (gi << 8));
}

/// \brief One group item: one tile's units along K through the ring, chains of kChainUnits added to an FP32 total
/// in K order, then the epilogue. kHalf: the item is the 128-row half of the tile that warpgroup `half` holds in a
/// whole item, with the same chains and folds per output; a half G1 item holds gate in warpgroup 0 and up in
/// warpgroup 1 at the same register, and the epilogue swaps half of them through shared memory.
template <class S, class R, int kN, bool kG1, bool kHalf>
SGL_DEVICE void
gemm_item(uint32_t sbase, uint64_t* full_bars, uint64_t* empty_bars, int& s, int& ph, int4 info, const GemmParams& p) {
  static_assert(!(kHalf && kG1) || R::kPair, "G1 half items swap gate and up through the pair class's buffer");
  constexpr int kAccs = kHalf ? 1 : 2;  // 64-row accumulator blocks per consumer warpgroup
  const int ct = threadIdx.x - 128, cw = ct >> 5, lane = ct & 31;
  const int v = cw >> 2, w = cw & 3, g = lane >> 2, t4 = lane & 3;
  float acc[kAccs][kN / 2];
#pragma unroll
  for (int b = 0; b < kAccs; ++b) {
#pragma unroll
    for (int i = 0; i < kN / 2; ++i)
      acc[b][i] = 0.f;
    fence_regs<kN / 2>(acc[b]);
  }
  float tot[kAccs][kN / 2];
#pragma unroll
  for (int b = 0; b < kAccs; ++b)
#pragma unroll
    for (int i = 0; i < kN / 2; ++i)
      tot[b][i] = 0.f;
  uint32_t a_frag[2][kAccs][8];
  const int e = info.x & 0xff, tile = info.x >> 8, row0 = info.y, nrows = info.z & 0xffff;
  const int half = (info.z >> 17) & 1;
  // A half item's stage holds its 128 rows' codes as 2 x 4 KB and their scales as 2 x 512 B (see produce).
  const uint32_t oc0 = ((kHalf ? v * 4 + w : v * 8 + w) * 32 + lane) * 16, oc1 = ((v * 8 + 4 + w) * 32 + lane) * 16;
  const uint32_t osc = kHalf ? 8192 + (w * 32 + lane) * 4 : kUnitCodeBytes + ((v * 4 + w) * 32 + lane) * 4;
  uint32_t sb = sbase;
  uint64_t db = smem_desc_sw128(sbase);
  asm volatile("" : "+r"(sb), "+l"(db), "+l"(full_bars), "+l"(empty_bars));
  constexpr int kUnitsK = kG1 ? S::kG1Units : S::kG2Units;
  int prev = -1;
  // Units run in chains of kChainUnits, unrolled so that each wgmma's accumulator mode is static.
#pragma unroll 1
  for (int u0 = 0; u0 < kUnitsK; u0 += S::kChainUnits) {
#pragma unroll
    for (int uc = 0; uc < S::kChainUnits; ++uc) {
      const int cs = s, par = ph;
      if (++s == R::kStages) {
        s = 0;
        ph ^= 1;
      }
      device::ptx::mbar_wait_parity(full_bars + cs, par);
      const uint32_t sw = sb + cs * R::kStageBytes + 2 * R::kActBytes;
      uint4 c0q[2], c1q[2];
      uint32_t scq[2];
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        if constexpr (kHalf) {
          c0q[q] = lds128(sw + q * 4096 + oc0);
          scq[q] = lds32(sw + osc + q * 512);
        } else {
          c0q[q] = lds128(sw + q * 8192 + oc0);
          c1q[q] = lds128(sw + q * 8192 + oc1);
          scq[q] = lds32(sw + osc + q * 1024);
        }
      }
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        // In a half item, warpgroup v holds the rows a whole tile gives to accumulator block v: scale bytes 2v, 2v + 1.
        const uint32_t s0 = kHalf && v ? decode_scales<1>(scq[q]) : decode_scales<0>(scq[q]);
        const uint32_t s1 = decode_scales<1>(scq[q]);
        const uint64_t dq = db + static_cast<uint64_t>(cs * (R::kStageBytes >> 4) + q * (R::kActBytes >> 4));
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          uint32_t (&A)[kAccs][8] = a_frag[h];
#pragma unroll
          for (int jj = 0; jj < 2; ++jj) {
            const int j = 2 * h + jj;
            const uint32_t q0 = j == 0 ? c0q[q].x : j == 1 ? c0q[q].y : j == 2 ? c0q[q].z : c0q[q].w;
            dequant_word(q0, s0, &A[0][4 * jj]);
            if constexpr (!kHalf) {
              const uint32_t q1 = j == 0 ? c1q[q].x : j == 1 ? c1q[q].y : j == 2 ? c1q[q].z : c1q[q].w;
              dequant_word(q1, s1, &A[1][4 * jj]);
            }
          }
          // Each k16 step is +32 B inside the 128B-swizzled row, i.e. +2 in descriptor units.
          const uint64_t d0 = dq + 2 * (2 * h), d1 = dq + 2 * (2 * h + 1);
          // A chain's first wgmma ignores the accumulator instead of adding zeros: the same values, since the FP32
          // total starts at +0 and so a chain summing to -0 enters it as -0 either way.
          const ScaleOut first = q == 0 && h == 0 && uc == 0 ? ScaleOut::Zero : ScaleOut::One;
          if constexpr (kHalf) {
            fence_regs<8>(A[0]);
            asm volatile("wgmma.fence.sync.aligned;" ::"l"(d0), "l"(d1) : "memory");
            wgmma_rs<kN>(acc[0], &A[0][0], d0, first);
            wgmma_rs<kN>(acc[0], &A[0][4], d1);
          } else {
            wgmma_fence_operands(A, d0, d1);
            wgmma_rs<kN>(acc[0], &A[0][0], d0, first);
            wgmma_rs<kN>(acc[1], &A[1][0], d0, first);
            wgmma_rs<kN>(acc[0], &A[0][4], d1);
            wgmma_rs<kN>(acc[1], &A[1][4], d1);
          }
          wgmma_commit();
          wgmma_wait<1>();
          // The other half's group has now completed: its A registers may be rewritten from here on.
          fence_regs<8 * kAccs>(&a_frag[h ^ 1][0][0]);
          // The previous unit's last group has completed: release its stage.
          if (q == 0 && h == 0 && prev >= 0) device::ptx::mbar_arrive(empty_bars + prev);
        }
      }
      prev = cs;
      if (uc == S::kChainUnits - 1) {
        wgmma_wait<0>();
        fence_regs<16 * kAccs>(&a_frag[0][0][0]);
#pragma unroll
        for (int b = 0; b < kAccs; ++b)
          fence_regs<kN / 2>(acc[b]);
        device::ptx::mbar_arrive(empty_bars + cs);
        prev = -1;
#pragma unroll
        for (int b = 0; b < kAccs; ++b) {
#pragma unroll
          for (int i = 0; i < kN / 2; ++i)
            tot[b][i] += acc[b][i];
          fence_regs<kN / 2>(acc[b]);
        }
      }
    }
  }

  __nv_bfloat16 scale;
  if constexpr (S::kSecond)
    scale = e < p.split ? p.gs[e] : p.gs_b[e - p.split];
  else
    scale = p.gs[e];
  if constexpr (kG1 && kHalf) {
    // Warpgroup v finishes the rows of n8 blocks [v * kN / 16, (v + 1) * kN / 16) and hands the other block range's
    // values to the other warpgroup. tot is indexed by constants only: an index depending on v would spill it.
    constexpr int kBlocks = kN / 16, kWords = kBlocks * 2;
    const uint32_t xb = sbase + R::kStages * R::kStageBytes, own = ct & 127;
#pragma unroll
    for (int i = 0; i < kBlocks; ++i)
#pragma unroll
      for (int f = 0; f < 2; ++f) {
        const int lo = 4 * i + 2 * f, hi = 4 * (kBlocks + i) + 2 * f;  // block i of each warpgroup's range
        const __nv_bfloat162 pair = __floats2bfloat162_rn(
            round_scaled(v ? tot[0][lo] : tot[0][hi], scale), round_scaled(v ? tot[0][lo + 1] : tot[0][hi + 1], scale));
        asm volatile("st.shared.b32 [%0], %1;" ::"r"(xb + ((v * kWords + 2 * i + f) * 128 + own) * 4),
                     "r"(*reinterpret_cast<const uint32_t*>(&pair))
                     : "memory");
      }
    asm volatile("bar.sync 2, 256;" ::: "memory");
    const int out_group = 2 * tile + half;
#pragma unroll
    for (int i0 = 0; i0 < kBlocks; ++i0) {
      const int i = v * kBlocks + i0;
      float h2[2][2];  // [column][row g, g + 8]
#pragma unroll
      for (int f = 0; f < 2; ++f) {
        const uint32_t w2 = lds32(xb + (((1 - v) * kWords + 2 * i0 + f) * 128 + own) * 4);
        const float2 other = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w2));
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          const float mine =
              round_scaled(v ? tot[0][4 * (kBlocks + i0) + 2 * f + cc] : tot[0][4 * i0 + 2 * f + cc], scale);
          const float theirs = cc ? other.y : other.x;
          h2[cc][f] = v == 0 ? silu_mul(mine, theirs) : silu_mul(theirs, mine);
        }
        if (f == 1) {
#pragma unroll
          for (int cc = 0; cc < 2; ++cc) {
            const int r = row0 + 8 * i + 2 * t4 + cc;
            if (8 * i + 2 * t4 + cc < nrows)
              *reinterpret_cast<__nv_bfloat162*>(
                  p.out + (static_cast<size_t>(out_group) * p.rows_cap + r) * 64 + ((g ^ (r & 7)) << 3) + 2 * w) =
                  __floats2bfloat162_rn(h2[cc][0], h2[cc][1]);
          }
        }
      }
    }
  } else if constexpr (kG1) {
    // Gate (acc[0]) and up (acc[1]) of the same feature sit in one thread; features g and g + 8 are adjacent in
    // G2's K order, so they are stored as one BF16x2.
    const int out_group = 2 * tile + v;
    __nv_bfloat162* dst[2];
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
      const int r = row0 + 2 * t4 + cc;
      dst[cc] = reinterpret_cast<__nv_bfloat162*>(
          p.out + (static_cast<size_t>(out_group) * p.rows_cap + r) * 64 + ((g ^ (r & 7)) << 3) + 2 * w);
    }
#pragma unroll
    for (int i = 0; i < kN / 8; ++i)
#pragma unroll
      for (int cc = 0; cc < 2; ++cc) {
        float h2[2];
#pragma unroll
        for (int f = 0; f < 2; ++f) {
          const float gate = round_scaled(tot[0][4 * i + 2 * f + cc], scale);
          const float up = round_scaled(tot[1][4 * i + 2 * f + cc], scale);
          h2[f] = silu_mul(gate, up);
        }
        if (8 * i + 2 * t4 + cc < nrows) dst[cc][i * 256] = __floats2bfloat162_rn(h2[0], h2[1]);
      }
  } else {
#pragma unroll
    for (int i = 0; i < kN / 8; ++i)
#pragma unroll
      for (int cc = 0; cc < 2; ++cc) {
        const int r = 8 * i + 2 * t4 + cc;
        if (r >= nrows) continue;
        __nv_bfloat16* row = p.out + static_cast<size_t>(p.inv[row0 + r]) * S::kHidden + tile * kTileRows + 2 * g;
#pragma unroll
        for (int b = 0; b < kAccs; ++b) {
          const float y0 = round_scaled(tot[b][4 * i + cc], scale);
          const float y1 = round_scaled(tot[b][4 * i + 2 + cc], scale);
          const int m16 = kHalf ? half * 8 + v * 4 + w : v * 8 + b * 4 + w;  // the rows' m16 tile in the whole tile
          *reinterpret_cast<__nv_bfloat162*>(row + m16 * 16) = __floats2bfloat162_rn(y0, y1);
        }
      }
  }
}

template <class S, int kCls, bool kG1>
SGL_DEVICE void gemm_dispatch_width(
    int width,
    uint32_t sbase,
    uint64_t* full_bars,
    uint64_t* empty_bars,
    int& s,
    int& ph,
    int4 info,
    const GemmParams& p) {
  using R = Ring<kCls>;
  if constexpr (R::kPair) {
    gemm_item<S, R, R::kRows, kG1, true>(sbase, full_bars, empty_bars, s, ph, info, p);
    return;
  }
  constexpr int kWide = kCls == 0 ? 64 : kCls == 1 ? 48 : kNarrowRows;  // the class's widths: kWide, else kNarrow
  constexpr int kNarrow = kCls == 1 ? 32 : 16;
  if constexpr (!kG1 && R::kNarrow) {
    if ((info.z >> 16) & 1) {
      if (width == kWide)
        gemm_item<S, R, kWide, kG1, true>(sbase, full_bars, empty_bars, s, ph, info, p);
      else
        gemm_item<S, R, kNarrow, kG1, true>(sbase, full_bars, empty_bars, s, ph, info, p);
      return;
    }
  }
  if (width == kWide)
    gemm_item<S, R, kWide, kG1, false>(sbase, full_bars, empty_bars, s, ph, info, p);
  else
    gemm_item<S, R, kNarrow, kG1, false>(sbase, full_bars, empty_bars, s, ph, info, p);
}

/// \brief The producer thread: claims its class's items, streams their units and rows into the ring, then a sentinel.
template <class S, bool kG1, int kCls>
SGL_DEVICE void
produce(uint32_t ring, uint32_t info_base, uint64_t* full_bars, uint64_t* empty_bars, const GemmParams& p) {
  using R = Ring<kCls>;
  constexpr int kStages = R::kStages, kStageBytes = R::kStageBytes, kActBytes = R::kActBytes;
  constexpr int kTiles = kG1 ? S::kG1Tiles : S::kG2Tiles;
  constexpr int kUnits = kG1 ? S::kG1Units : S::kG2Units;
  constexpr int kPrefetch = kUnits < kStages ? kUnits : kStages;  // G2 units loaded before its G1 group is done
  int* const cctl = p.ctl + ctl_index(kCls);
  const int g0 = cctl[0], num_tiles = (cctl[1] - g0) * kTiles, grid = static_cast<int>(gridDim.x);
  // A narrow G2 may run each tile as two 128-row halves, which pay only while none is pushed past the first round:
  // 2 * tiles <= (CTAs - G1's last-round tiles) + CTAs.
  const int g1_tiles = (cctl[1] - g0) * S::kG1Tiles;
  const int g1_last_round = g1_tiles == 0 ? 0 : (g1_tiles - 1) % grid + 1;
  const bool halves_fit = 2 * num_tiles + g1_last_round <= 2 * grid;
  const int halves = R::kPair ? 2 : !kG1 && R::kNarrow && halves_fit ? 2 : 1;
  const int num_items = num_tiles * halves;
  const uint32_t weight_bytes = kUnitBytes / halves;
  auto claim = [&](int it, int4& word, const uint8_t*& wsrc, const uint8_t*& asrc, uint32_t& act_bytes, int& gi) {
    const int half = it % halves, t = it / halves;
    gi = g0 + t / kTiles;
    const int tile = t - (gi - g0) * kTiles;
    const int4 gr = p.groups[gi];
    word = item_word(gr, gi, tile, halves, half);
    if constexpr (S::kSecond)
      wsrc = gr.x < p.split ? p.units + static_cast<size_t>(gr.x * kTiles + tile) * kUnits * kUnitBytes
                            : p.units_b + static_cast<size_t>((gr.x - p.split) * kTiles + tile) * kUnits * kUnitBytes;
    else
      wsrc = p.units + static_cast<size_t>(gr.x * kTiles + tile) * kUnits * kUnitBytes;
    asrc = p.act + static_cast<size_t>(gr.y) * 128;
    act_bytes = static_cast<uint32_t>(gr.w) * 128u;
  };
  // A unit's weights, or a half item's share: per 64-wide K group, the 128 rows' 4 KB of codes and 512 B of scales,
  // packed as codes 2 x 4 KB, then scales 2 x 512 B.
  auto load_weights = [&](uint32_t dst, const uint8_t* unit, const int4& word, uint64_t* bar) {
    if (halves == 1) {
      bulk_load(dst, unit, kUnitBytes, bar);
      return;
    }
    const int half = (word.z >> 17) & 1;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      bulk_load(dst + q * 4096, unit + q * 8192 + half * 4096, 4096, bar);
      bulk_load(dst + 8192 + q * 512, unit + kUnitCodeBytes + q * 1024 + half * 512, 512, bar);
    }
  };
  auto post = [&](int stage, const int4& word) {
    asm volatile("st.shared.v4.s32 [%0], {%1, %2, %3, %4};" ::"r"(info_base + stage * 16),
                 "r"(word.x),
                 "r"(word.y),
                 "r"(word.z),
                 "r"(word.w)
                 : "memory");
  };
  int s = 0, ph = 0;
  int pre = -1;
  if (!kG1) {
    // Prefetch the first item's weight units, which do not depend on G1, before waiting for it.
    pre = atomicAdd(&cctl[3], 1);
    if (pre < num_items) {
      int4 word;
      const uint8_t *wsrc, *asrc;
      uint32_t act_bytes;
      int gi;
      claim(pre, word, wsrc, asrc, act_bytes, gi);
#pragma unroll 1
      for (int u = 0; u < kPrefetch; ++u) {
        post(u, word);
        uint64_t* const fb = full_bars + u;
        device::ptx::mbar_arrive_expect_tx(fb, weight_bytes + 2 * act_bytes);
        load_weights(ring + u * kStageBytes + 2 * kActBytes, wsrc + static_cast<size_t>(u) * kUnitBytes, word, fb);
      }
    }
  }
  for (;;) {
    const int it = pre >= 0 ? pre : atomicAdd(&cctl[kG1 ? 2 : 3], 1);
    const bool prefetched = pre >= 0;
    pre = -1;
    if (it >= num_items) break;
    int4 word;
    const uint8_t *wsrc, *asrc;
    uint32_t act_bytes;
    int gi;
    claim(it, word, wsrc, asrc, act_bytes, gi);
    // G2 starts a group once G1 has finished all of its tiles. The wait is bounded: PDL starts this grid only after
    // every G1 CTA has started, and those persistent CTAs finish every G1 item without waiting on G2.
    if (!kG1) {
      int ready;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(ready) : "l"(p.done + gi) : "memory");
        if (ready >= (R::kPair ? 2 : 1) * S::kG1Tiles) break;  // a pair group's G1 tiles run as two halves
        __nanosleep(256);
      }
      asm volatile("fence.proxy.async.global;" ::: "memory");
    }
#pragma unroll 1
    for (int u = 0; u < kUnits; ++u) {
      uint64_t* const fb = full_bars + s;
      const uint32_t st = ring + s * kStageBytes;
      if (!(prefetched && u < kPrefetch)) {
        device::ptx::mbar_wait_parity(empty_bars + s, ph ^ 1);
        post(s, word);
        device::ptx::mbar_arrive_expect_tx(fb, weight_bytes + 2 * act_bytes);
        load_weights(st + 2 * kActBytes, wsrc + static_cast<size_t>(u) * kUnitBytes, word, fb);
      }
      bulk_load(st, asrc + static_cast<size_t>(2 * u) * p.rows_cap * 128, act_bytes, fb);
      bulk_load(st + kActBytes, asrc + static_cast<size_t>(2 * u + 1) * p.rows_cap * 128, act_bytes, fb);
      if (++s == kStages) {
        s = 0;
        ph ^= 1;
      }
    }
  }
  // Sentinel item: tells the consumers to stop.
  device::ptx::mbar_wait_parity(empty_bars + s, ph ^ 1);
  asm volatile("st.shared.s32 [%0], %1;" ::"r"(info_base + s * 16), "r"(-1) : "memory");
  device::ptx::mbar_arrive(full_bars + s);
}

/// \brief Persistent grouped GEMM over one width class: warp 0 fills the ring with bulk copies; two consumer
/// warpgroups dequantize in registers and run wgmma.
template <class S, bool kG1, int kCls>
__global__ void __launch_bounds__(384, 1) gemm_kernel(const __grid_constant__ GemmParams p) {
  constexpr int kStages = Ring<kCls>::kStages;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t{1023});
  __shared__ __align__(8) uint64_t bar_full[kStages], bar_empty[kStages];
  __shared__ __align__(16) int4 s_info[kStages];
  const int tid = threadIdx.x, warp = tid >> 5;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < kStages; ++i) {
      device::ptx::mbar_init(&bar_full[i], 1);
      device::ptx::mbar_init(&bar_empty[i], 256);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const uint32_t sbase = smem_u32(smem), info_base = smem_u32(s_info);
  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 0) produce<S, kG1, kCls>(sbase, info_base, bar_full, bar_empty, p);
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  int s = 0, ph = 0;
  for (;;) {
    device::ptx::mbar_wait_parity(bar_full + s, ph);
    const uint4 r = lds128(info_base + s * 16);
    const int4 info =
        make_int4(static_cast<int>(r.x), static_cast<int>(r.y), static_cast<int>(r.z), static_cast<int>(r.w));
    if (info.x < 0) break;
    gemm_dispatch_width<S, kCls, kG1>(info.w & 0xff, sbase, bar_full, bar_empty, s, ph, info, p);
    if (kG1) {
      asm volatile("bar.sync 1, 256;" ::: "memory");
      if (threadIdx.x == 128) {
        __threadfence();
        asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.done + (info.w >> 8)) : "memory");
      }
    }
  }
  // Launches chain by PDL and trigger their dependents early, so this grid's completion must imply its primary's.
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

template <int kHidden, int kInter, int kTopK, int kChainUnits, bool kSecondTable = false>
struct MoeW4A16Kernel {
  using S = Shape<kHidden, kInter, kTopK, kChainUnits, kSecondTable>;

  /// \brief Local ids, per-expert counts and ranks (a route's row within its expert); `cnt` must be zeroed first.
  static void count(
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView lids,
      const tvm::ffi::TensorView cnt,
      const tvm::ffi::TensorView rank,
      int64_t local_start,
      int64_t num_local) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto R = SymbolicSize{"num_routes"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, kTopK}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device).verify(lids).verify(rank);
    TensorMatcher({kMaxLocalExperts}).with_dtype<int32_t>().with_device(device).verify(cnt);
    RuntimeCheck(R.unwrap() == M.unwrap() * kTopK, "route tables must hold M * top_k entries");
    RuntimeCheck(num_local > 0 && num_local <= kMaxLocalExperts, "num_local must be in [1, 256], got ", num_local);
    const int n = static_cast<int>(R.unwrap());
    if (n == 0) return;
    LaunchKernel(dim3(div_ceil(n, 256)), 256, device.unwrap())(
        count_kernel,
        static_cast<const int32_t*>(topk_ids.data_ptr()),
        n,
        static_cast<int>(local_start),
        static_cast<int>(num_local),
        static_cast<int32_t*>(lids.data_ptr()),
        static_cast<int32_t*>(cnt.data_ptr()),
        static_cast<int32_t*>(rank.data_ptr()));
  }

  static void silu_mul_rows(const tvm::ffi::TensorView gate_up, const tvm::ffi::TensorView out) {
    using namespace host;
    auto N = SymbolicSize{"rows"};
    auto D2 = SymbolicSize{"two_d"};
    auto D = SymbolicSize{"d"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({N, D2}).with_strides({D2, 1}).with_dtype<bf16_t>().with_device(device).verify(gate_up);
    TensorMatcher({N, D}).with_strides({D, 1}).with_dtype<bf16_t>().with_device(device).verify(out);
    RuntimeCheck(D2.unwrap() == 2 * D.unwrap(), "gate_up must hold gate and up halves");
    if (N.unwrap() * D.unwrap() == 0) return;
    LaunchKernel(dim3(1024), 256, device.unwrap())(
        silu_mul_rows_kernel,
        static_cast<const __nv_bfloat16*>(gate_up.data_ptr()),
        static_cast<__nv_bfloat16*>(out.data_ptr()),
        static_cast<int>(N.unwrap()),
        static_cast<int>(D.unwrap()));
  }

  /// \brief Groups the routes per local expert from count's tables (any number of routes).
  static void scatter(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView lids,
      const tvm::ffi::TensorView cnt,
      const tvm::ffi::TensorView rank,
      const tvm::ffi::TensorView xs,
      const tvm::ffi::TensorView inv,
      const tvm::ffi::TensorView groups,
      const tvm::ffi::TensorView ctl,
      const tvm::ffi::TensorView done,
      int64_t num_local) {
    using namespace host;
    auto R = SymbolicSize{"num_routes"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device).verify(lids).verify(rank);
    TensorMatcher({kMaxLocalExperts}).with_dtype<int32_t>().with_device(device).verify(cnt);
    launch_scatter<false>(
        x,
        nullptr,
        0,
        num_local,
        lids,
        static_cast<const int32_t*>(cnt.data_ptr()),
        static_cast<const int32_t*>(rank.data_ptr()),
        xs,
        inv,
        groups,
        ctl,
        done);
  }

  /// \brief count + scatter in one launch, for at most kCountInBlockRoutes routes.
  static void route_scatter(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView lids,
      const tvm::ffi::TensorView xs,
      const tvm::ffi::TensorView inv,
      const tvm::ffi::TensorView groups,
      const tvm::ffi::TensorView ctl,
      const tvm::ffi::TensorView done,
      int64_t local_start,
      int64_t num_local) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, kTopK}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    RuntimeCheck(
        M.unwrap() * kTopK <= kCountInBlockRoutes, "route_scatter takes at most ", kCountInBlockRoutes, " routes");
    launch_scatter<true>(
        x,
        static_cast<const int32_t*>(topk_ids.data_ptr()),
        local_start,
        num_local,
        lids,
        nullptr,
        nullptr,
        xs,
        inv,
        groups,
        ctl,
        done);
  }

  /// \brief Routing for any number of routes: route_scatter up to kCountInBlockRoutes routes, else zero fill +
  /// count + scatter, with `cnt` and `rank` as scratch.
  static void route(
      const tvm::ffi::TensorView x,         // [M, kHidden] bf16
      const tvm::ffi::TensorView topk_ids,  // [M, top_k] int32, global expert ids
      const tvm::ffi::TensorView lids,      // [M * top_k] int32 out: local expert or -1
      const tvm::ffi::TensorView cnt,       // [kMaxLocalExperts] int32 scratch
      const tvm::ffi::TensorView rank,      // [M * top_k] int32 scratch
      const tvm::ffi::TensorView xs,        // [H / 64, rows_cap, 64] bf16
      const tvm::ffi::TensorView inv,       // [rows_cap] int32
      const tvm::ffi::TensorView groups,    // [max_groups, 4] int32
      const tvm::ffi::TensorView ctl,       // [kCtlInts] int32
      const tvm::ffi::TensorView done,      // [max_groups] int32
      int64_t local_start,
      int64_t num_local) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, kTopK}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    TensorMatcher({kMaxLocalExperts}).with_dtype<int32_t>().with_device(device).verify(cnt);
    if (M.unwrap() * kTopK <= kCountInBlockRoutes) {
      route_scatter(x, topk_ids, lids, xs, inv, groups, ctl, done, local_start, num_local);
      return;
    }
    LaunchKernel(dim3(1), 256, device.unwrap())(
        zero_kernel, static_cast<int32_t*>(cnt.data_ptr()), static_cast<int>(kMaxLocalExperts));
    count(topk_ids, lids, cnt, rank, local_start, num_local);
    scatter(x, lids, cnt, rank, xs, inv, groups, ctl, done, num_local);
  }

  template <bool kCountInBlock>
  static void launch_scatter(
      const tvm::ffi::TensorView x,
      const int32_t* ids,
      int64_t local_start,
      int64_t num_local,
      const tvm::ffi::TensorView lids,
      const int32_t* cnt,
      const int32_t* rank,
      const tvm::ffi::TensorView xs,
      const tvm::ffi::TensorView inv,
      const tvm::ffi::TensorView groups,
      const tvm::ffi::TensorView ctl,
      const tvm::ffi::TensorView done) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto R = SymbolicSize{"num_routes"};
    auto C = SymbolicSize{"rows_cap"};
    auto G = SymbolicSize{"max_groups"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, kHidden}).with_strides({kHidden, 1}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device).verify(lids);
    TensorMatcher({kHidden / 64, C, 64}).with_dtype<bf16_t>().with_device(device).verify(xs);
    TensorMatcher({C}).with_dtype<int32_t>().with_device(device).verify(inv);
    TensorMatcher({G, 4}).with_dtype<int32_t>().with_device(device).verify(groups);
    TensorMatcher({G}).with_dtype<int32_t>().with_device(device).verify(done);
    TensorMatcher({kCtlInts}).with_dtype<int32_t>().with_device(device).verify(ctl);
    const int64_t routes = M.unwrap() * kTopK;
    const bool narrow = is_narrow_call(M.unwrap());
    RuntimeCheck(R.unwrap() == routes, "route tables must hold M * top_k entries");
    RuntimeCheck(num_local > 0 && num_local <= kMaxLocalExperts, "num_local must be in [1, 256], got ", num_local);
    // Every route padded per expert, plus a full group of over-read rows for the last group's bulk copy.
    RuntimeCheck(C.unwrap() >= routes + num_local * kRowAlign + kGroupRows, "rows_cap too small");
    RuntimeCheck(G.unwrap() >= routes / (narrow ? kNarrowRows : kGroupRows) + num_local + 1, "groups table too small");
    if (M.unwrap() == 0) return;
    LaunchKernel(dim3(static_cast<unsigned>(M.unwrap())), 256, device.unwrap())(
        scatter_kernel<S, kCountInBlock>,
        static_cast<const uint32_t*>(x.data_ptr()),
        ids,
        static_cast<int>(routes),
        static_cast<int>(local_start),
        static_cast<int>(num_local),
        static_cast<int32_t*>(lids.data_ptr()),
        cnt,
        rank,
        static_cast<uint4*>(xs.data_ptr()),
        static_cast<int>(C.unwrap()),
        static_cast<int32_t*>(inv.data_ptr()),
        static_cast<int4*>(groups.data_ptr()),
        static_cast<int32_t*>(ctl.data_ptr()),
        static_cast<int32_t*>(done.data_ptr()),
        narrow,
        is_pair_call(M.unwrap()));
  }

  template <bool kG1, int kCls>
  static void launch_gemm(const GemmParams& params, DLDevice device, bool use_pdl) {
    using namespace host;
    constexpr int kSmemBytes = Ring<kCls>::kSmemBytes;
    static const bool configured = [] {
      RuntimeDeviceCheck(
          cudaFuncSetAttribute(gemm_kernel<S, kG1, kCls>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
      return true;
    }();
    (void)configured;
    // Persistent: one CTA per SM (384 threads at the setmaxnreg budget), items claimed through ctl's counters.
    static const uint32_t num_sm = runtime::get_sm_count(device.device_id);
    LaunchKernel(dim3(num_sm), 384, device, kSmemBytes).enable_pdl(use_pdl)(gemm_kernel<S, kG1, kCls>, params);
  }

  template <bool kG1>
  static void gemm_classes(const GemmParams& params, DLDevice device, bool narrow, bool pairs) {
    // G1's first launch follows the (non-PDL) scatter in full; every later launch chains by PDL.
    if (narrow) {
      launch_gemm<kG1, kNarrowClass>(params, device, !kG1);
    } else {
      if (pairs) {
        launch_gemm<kG1, kPairClass>(params, device, !kG1);
        launch_gemm<kG1, kWidePairClass>(params, device, true);
      }
      launch_gemm<kG1, 0>(params, device, !kG1 || pairs);
      launch_gemm<kG1, 1>(params, device, true);
    }
  }

  /// \brief G1 then G2 over all width classes. `out` rows of non-local routes are not written.
  static void gemms(
      const tvm::ffi::TensorView w13_units,  // [num_local, 2I / 256, H / 128, kUnitBytes] uint8
      const tvm::ffi::TensorView w2_units,   // [num_local, H / 256, I / 128, kUnitBytes] uint8
      const tvm::ffi::TensorView gs13,       // [num_local] bf16
      const tvm::ffi::TensorView gs2,        // [num_local] bf16
      const tvm::ffi::TensorView xs,         // [H / 64, rows_cap, 64] bf16
      const tvm::ffi::TensorView inter,      // [I / 64, rows_cap, 64] bf16
      const tvm::ffi::TensorView inv,        // [rows_cap] int32
      const tvm::ffi::TensorView groups,     // [max_groups, 4] int32
      const tvm::ffi::TensorView ctl,        // [kCtlInts] int32
      const tvm::ffi::TensorView done,       // [max_groups] int32
      const tvm::ffi::TensorView out) {      // [M * top_k, kHidden] bf16
    run_gemms(w13_units, w2_units, gs13, gs2, xs, inter, inv, groups, ctl, done, out, nullptr);
  }

  /// \brief gemms with a second weight table (Shape::kSecond): local experts num_local.. read w13_b / w2_b / gs13_b /
  /// gs2_b, so a call computes this rank's experts and up to a few staged ones in one launch.
  static void gemms_second(
      const tvm::ffi::TensorView w13_units,
      const tvm::ffi::TensorView w2_units,
      const tvm::ffi::TensorView gs13,
      const tvm::ffi::TensorView gs2,
      const tvm::ffi::TensorView w13_b,  // [num_b, ...] as w13_units
      const tvm::ffi::TensorView w2_b,
      const tvm::ffi::TensorView gs13_b,
      const tvm::ffi::TensorView gs2_b,
      const tvm::ffi::TensorView xs,
      const tvm::ffi::TensorView inter,
      const tvm::ffi::TensorView inv,
      const tvm::ffi::TensorView groups,
      const tvm::ffi::TensorView ctl,
      const tvm::ffi::TensorView done,
      const tvm::ffi::TensorView out) {
    static_assert(S::kSecond, "built with a second weight table");
    const tvm::ffi::TensorView second[4] = {w13_b, w2_b, gs13_b, gs2_b};
    run_gemms(w13_units, w2_units, gs13, gs2, xs, inter, inv, groups, ctl, done, out, second);
  }

  static void run_gemms(
      const tvm::ffi::TensorView w13_units,
      const tvm::ffi::TensorView w2_units,
      const tvm::ffi::TensorView gs13,
      const tvm::ffi::TensorView gs2,
      const tvm::ffi::TensorView xs,
      const tvm::ffi::TensorView inter,
      const tvm::ffi::TensorView inv,
      const tvm::ffi::TensorView groups,
      const tvm::ffi::TensorView ctl,
      const tvm::ffi::TensorView done,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView* second) {
    using namespace host;
    auto E = SymbolicSize{"num_local"};
    auto C = SymbolicSize{"rows_cap"};
    auto G = SymbolicSize{"max_groups"};
    auto R = SymbolicSize{"num_routes"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({E, S::kG1Tiles, S::kG1Units, kUnitBytes})
        .with_dtype<uint8_t>()
        .with_device(device)
        .verify(w13_units);
    TensorMatcher({E, S::kG2Tiles, S::kG2Units, kUnitBytes}).with_dtype<uint8_t>().with_device(device).verify(w2_units);
    TensorMatcher({E}).with_dtype<bf16_t>().with_device(device).verify(gs13).verify(gs2);
    TensorMatcher({kHidden / 64, C, 64}).with_dtype<bf16_t>().with_device(device).verify(xs);
    TensorMatcher({kInter / 64, C, 64}).with_dtype<bf16_t>().with_device(device).verify(inter);
    TensorMatcher({C}).with_dtype<int32_t>().with_device(device).verify(inv);
    TensorMatcher({G, 4}).with_dtype<int32_t>().with_device(device).verify(groups);
    TensorMatcher({G}).with_dtype<int32_t>().with_device(device).verify(done);
    TensorMatcher({kCtlInts}).with_dtype<int32_t>().with_device(device).verify(ctl);
    TensorMatcher({R, kHidden}).with_strides({kHidden, 1}).with_dtype<bf16_t>().with_device(device).verify(out);
    RuntimeCheck(E.unwrap() <= kMaxLocalExperts, "at most 256 local experts");
    if (R.unwrap() == 0) return;
    GemmParams g1{
        .units = static_cast<const uint8_t*>(w13_units.data_ptr()),
        .groups = static_cast<const int4*>(groups.data_ptr()),
        .ctl = static_cast<int32_t*>(ctl.data_ptr()),
        .act = static_cast<const uint8_t*>(xs.data_ptr()),
        .gs = static_cast<const __nv_bfloat16*>(gs13.data_ptr()),
        .out = static_cast<__nv_bfloat16*>(inter.data_ptr()),
        .inv = static_cast<const int32_t*>(inv.data_ptr()),
        .done = static_cast<int32_t*>(done.data_ptr()),
        .rows_cap = static_cast<int>(C.unwrap()),
    };
    GemmParams g2 = g1;
    g2.units = static_cast<const uint8_t*>(w2_units.data_ptr());
    g2.act = static_cast<const uint8_t*>(inter.data_ptr());
    g2.gs = static_cast<const __nv_bfloat16*>(gs2.data_ptr());
    g2.out = static_cast<__nv_bfloat16*>(out.data_ptr());
    if (second != nullptr) {
      auto B = SymbolicSize{"num_b"};
      TensorMatcher({B, S::kG1Tiles, S::kG1Units, kUnitBytes})
          .with_dtype<uint8_t>()
          .with_device(device)
          .verify(second[0]);
      TensorMatcher({B, S::kG2Tiles, S::kG2Units, kUnitBytes})
          .with_dtype<uint8_t>()
          .with_device(device)
          .verify(second[1]);
      TensorMatcher({B}).with_dtype<bf16_t>().with_device(device).verify(second[2]).verify(second[3]);
      RuntimeCheck(E.unwrap() + B.unwrap() <= kMaxLocalExperts, "at most 256 local experts");
      g1.split = g2.split = static_cast<int>(E.unwrap());
      g1.units_b = static_cast<const uint8_t*>(second[0].data_ptr());
      g2.units_b = static_cast<const uint8_t*>(second[1].data_ptr());
      g1.gs_b = static_cast<const __nv_bfloat16*>(second[2].data_ptr());
      g2.gs_b = static_cast<const __nv_bfloat16*>(second[3].data_ptr());
    }
    const bool narrow = is_narrow_call(R.unwrap() / kTopK), pairs = is_pair_call(R.unwrap() / kTopK);
    gemm_classes<true>(g1, device.unwrap(), narrow, pairs);
    gemm_classes<false>(g2, device.unwrap(), narrow, pairs);
  }
};

}  // namespace sglang::muse_spark::w4a16
