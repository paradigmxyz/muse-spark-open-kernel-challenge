/// \file
/// NVFP4-weight, BF16-activation (W4A16) grouped GEMM for MoE experts on SM90a (Hopper).
///
///   out[rows of expert g, n] = bf16((x[rows of g] @ (e2m1(w[g]) * w_sf[g])^T) * w_gs[g])
///
/// Swap-AB: wgmma M is the weight row (64 per consumer warpgroup), wgmma N the activation row (the
/// chunk's row count rounded up to 8). E2M1 weights are dequantized exactly (e2m1 * E4M3 block scale
/// is representable in BF16) into register A fragments; activations arrive by TMA. Persistent and
/// warp-specialized: one producer warpgroup, kConsumerWGs consumer warpgroups. A work unit is
/// (expert, chunk of <= kRowsMax rows, 128 * kConsumerWGs / 2 weight rows), taken from a global
/// ticket counter.
///
/// Numerics: products are exact in BF16, accumulation is FP32, and the per-expert FP32 global scale
/// multiplies the accumulator before the single rounding to BF16. The gated variant fuses SwiGLU:
/// gate and up are rounded to BF16 first, as an unfused silu_and_mul reads them; silu(gate) * up is
/// FP32. The host side also has the lossless weight repack, a deterministic routing sort, row gather.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <cute/arch/mma_sm90.hpp>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <utility>

namespace sglang {

namespace nvfp4_w4a16_moe_sm90 {

inline constexpr int kKPerBlock = 64;      // k per weight block (one pipeline k-slice)
inline constexpr int kRowsPerBlock = 128;  // weight rows per weight block
inline constexpr int kCodeBytes = 4096;    // 128 rows x 64 k x 4 bit
inline constexpr int kBlockBytes = 4608;   // codes + 512 B of raw E4M3 block scales
inline constexpr int kQueueDepth = 4;      // smem queue of fetched work units
inline constexpr int kMaxExperts = 32;     // one lane per expert in the scheduler
inline constexpr uint32_t kFullMask = 0xffffffffu;

// ---- PTX helpers (mbarrier, bulk copy, TMA, wgmma sync) ----
SGL_DEVICE uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
SGL_DEVICE void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
SGL_DEVICE void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
SGL_DEVICE void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
SGL_DEVICE void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@!P1 bra WAIT_%=;\n"
      "}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
SGL_DEVICE void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src),
               "r"(bytes),
               "r"(bar)
               : "memory");
}
SGL_DEVICE void tma_2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int32_t c0, int32_t c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];" ::
          "r"(dst),
      "l"(map),
      "r"(bar),
      "r"(c0),
      "r"(c1)
      : "memory");
}
SGL_DEVICE void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
SGL_DEVICE void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N>
SGL_DEVICE void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
SGL_DEVICE void named_bar_sync(int id, int n) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}
template <int N>
SGL_DEVICE void fence_acc(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i)
    asm volatile("" : "+f"(d[i])::"memory");
}
SGL_DEVICE void stmatrix_x4_trans(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr),
               "r"(r0),
               "r"(r1),
               "r"(r2),
               "r"(r3)
               : "memory");
}
SGL_DEVICE void stmatrix_x2_trans(uint32_t addr, uint32_t r0, uint32_t r1) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" ::"r"(addr), "r"(r0), "r"(r1)
               : "memory");
}
SGL_DEVICE uint4 lds128(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
  return v;
}
SGL_DEVICE uint32_t pack_bf16(float lo, float hi) {
  bf16x2_t v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}
SGL_DEVICE uint32_t bmul(uint32_t a, bf16x2_t s) {
  bf16x2_t v = __hmul2(*reinterpret_cast<bf16x2_t*>(&a), s);
  return *reinterpret_cast<uint32_t*>(&v);
}
/// silu(g) * u in FP32, the same expression as the unfused silu_and_mul.
SGL_DEVICE float silu_mul(float g, float u) {
  return g / (1.0f + expf(-g)) * u;
}

/// Register-A BF16 wgmma m64 x kNV x k16, FP32 accumulate in place.
template <int kNV>
struct Wgmma {
  using Op = decltype(cute::SM90::GMMA::rs_op_selector<
                      cute::bfloat16_t,
                      cute::bfloat16_t,
                      float,
                      cute::Shape<cute::_64, cute::Int<kNV>, cute::_16>>());
  template <size_t... I>
  static SGL_DEVICE void call(float (&d)[kNV / 2], const uint32_t (&a)[4], uint64_t desc, std::index_sequence<I...>) {
    Op::fma(a[0], a[1], a[2], a[3], desc, d[I]...);
  }
  static SGL_DEVICE void mma(float (&d)[kNV / 2], const uint32_t (&a)[4], uint64_t desc) {
    call(d, a, desc, std::make_index_sequence<kNV / 2>{});
  }
};

// ---- Dequantization into wgmma A fragments ----
/// A 32-bit word q holds the 8 E2M1 codes of one k16 step of a thread's A fragment, bit-permuted by
/// the repack so every bf16x2 output is a mask / shift of q: magnitude bits land on bf16 bits 6..8,
/// the sign on bit 15 (the bf16 equals e2m1 * 2^-126). S holds the two rows' block scales as bf16
/// scale * 2^104 (lo half: row r0, hi: r1), so e2m1 * scale * 2^-22 is exact in bf16.
SGL_DEVICE void dequant(uint32_t q, uint32_t S, uint32_t (&a)[4]) {
  const uint32_t M = 0x81C081C0u;
  const uint32_t o0 = q & M;
  const uint32_t o1 = (q << 3) & M;
  const uint32_t o2 = (q << 6) & M;
  const uint32_t o3 = (((q >> 8) & 0x006C006Cu) * 0x421u) & M;
  const bf16x2_t s = *reinterpret_cast<const bf16x2_t*>(&S);
  const bf16x2_t slo = __low2bfloat162(s);
  const bf16x2_t shi = __high2bfloat162(s);
  a[0] = bmul(o0, slo);
  a[1] = bmul(o1, shi);
  a[2] = bmul(o2, slo);
  a[3] = bmul(o3, shi);
}

/// Raw E4M3 block scales, one byte each: word w = {b(r0,s), b(r0,s+1), b(r1,s), b(r1,s+1)} for two
/// consecutive k16 steps s, s+1. A positive normal byte b is exactly scale * 2^104 as
/// (b << 4) | 0x7000 at bf16 bits 4..14 (fast path).
SGL_DEVICE uint32_t scale_fast(uint32_t w, int odd, uint32_t mask) {
  const uint32_t sh = odd ? (w >> 4) : (w << 4);
  uint32_t S;
  asm("lop3.b32 %0, %1, %2, 0x70007000, 0xEA;" : "=r"(S) : "r"(sh), "r"(mask));  // (sh & mask) | 0x70007000
  return S;
}

/// Exact conversion for any E4M3 scale (sign, zero, subnormal, NaN): bytes (0, 2) for step s or
/// (1, 3) for step s+1 -> f16x2 -> f32 * 2^104 -> bf16x2, each exact. Used when a block scale is
/// outside scale_fast's positive-normal range.
SGL_DEVICE uint32_t scale_exact(uint32_t w, int odd) {
  uint32_t p, h;
  if (odd)
    asm("prmt.b32 %0, %1, 0, 0x4431;" : "=r"(p) : "r"(w));
  else
    asm("prmt.b32 %0, %1, 0, 0x4420;" : "=r"(p) : "r"(w));
  asm("{\n.reg .b16 t;\ncvt.u16.u32 t, %1;\ncvt.rn.f16x2.e4m3x2 %0, t;\n}" : "=r"(h) : "r"(p));
  const __half2 hh = *reinterpret_cast<const __half2*>(&h);
  return pack_bf16(__low2float(hh) * 0x1p104f, __high2float(hh) * 0x1p104f);
}

// ---- Kernel configuration and scheduler ----
/// \tparam kK            reduction size (K), a multiple of 64 * kKPerStage * 2 * kStages
/// \tparam kRowsMax      most activation rows per work unit (largest wgmma N)
/// \tparam kConsumerWGs  consumer warpgroups; a unit covers 64 * kConsumerWGs weight rows
/// \tparam kDirect       epilogue stores from registers (else staged through smem)
template <int kK, int kRowsMax, int kStages, int kConsumerWGs, int kKPerStage, bool kDirect>
struct Cfg {
  static constexpr int kNumKBlocks = kK / kKPerBlock;
  static constexpr int kNumSteps = kNumKBlocks / kKPerStage;  // pipeline steps per unit
  static constexpr int kXTile = kRowsMax * 128;               // activation bytes per 64-k slice
  static constexpr int kXStage = kKPerStage * kXTile;         // activation bytes per stage
  static constexpr int kBlocksPerUnit = kConsumerWGs / 2;     // 128-row weight blocks per unit
  static constexpr int kWStage = kBlocksPerUnit * kKPerStage * kBlockBytes;
  static constexpr int kOffX = 0;
  static constexpr int kOffW = kStages * kXStage;
  static constexpr int kOffEpi = ((kOffW + kStages * kWStage) + 1023) & ~1023;
  static constexpr int kOffRows = kOffEpi + (kDirect ? 0 : kConsumerWGs * kXTile);  // staged rows' destinations
  static constexpr int kOffBar = kOffRows + (kDirect ? 0 : kConsumerWGs * kRowsMax * 4);
  // Most epilogue slices of a staged tile (one 16 B chunk per thread each), drained in the next unit.
  static constexpr int kMaxSlices = kRowsMax * 8 / 128;
  static constexpr int kSmem = kOffBar + 2 * kStages * 8 + 2 * kQueueDepth * 8 + 1024;
  static constexpr int kThreads = kConsumerWGs * 128 + 128;
  static_assert(kK % kKPerBlock == 0, "K must be a multiple of 64");
  static_assert(kSmem + 1024 <= 232448, "shared memory budget");
  static_assert(kNumSteps % (2 * kStages) == 0, "static stage ring: a unit spans an even number of ring passes");
  static_assert(kConsumerWGs % 2 == 0 && kRowsMax % 8 == 0 && kRowsMax <= 256, "unsupported configuration");
  static_assert(kDirect || kNumSteps >= kMaxSlices, "a unit must drain the previous unit's epilogue");
};

struct Unit {
  int32_t u, g, nu, row0, nrows;
};

struct Sched {
  int32_t off[kMaxExperts + 1];     // row offsets by expert id
  int32_t ustart[kMaxExperts + 1];  // first unit by sorted position (largest expert first)
  int32_t per[kMaxExperts];         // rows per chunk, by sorted position
  int32_t eid[kMaxExperts];         // sorted position -> expert id
  int32_t tmp[kMaxExperts];
  Unit uq[kQueueDepth];  // fetched work units, decoded once by the producer
};

/// unit u -> expert g, unit column nu, row range; u >= total is the end marker. An expert's units are
/// chunk-major, so a chunk's activation rows are read from HBM once while its weights stay in L2.
SGL_DEVICE Unit decode_unit(const Sched& sc, int u, int total, int num_unit_cols) {
  Unit d{u, 0, 0, 0, 0};
  if (u >= total) return d;
  int e = 0;
#pragma unroll 1
  while (sc.ustart[e + 1] <= u)
    ++e;
  d.g = sc.eid[e];
  const int local = u - sc.ustart[e];
  const int chunk = local / num_unit_cols;
  d.nu = local - chunk * num_unit_cols;
  const int per = sc.per[e];
  d.row0 = sc.off[d.g] + chunk * per;
  d.nrows = min(per, sc.off[d.g + 1] - d.row0);
  return d;
}
/// Reads a queue slot published by the producer's lead thread (ordered by the qfull mbarrier).
SGL_DEVICE Unit load_unit(const Unit& q) {
  const volatile int32_t* v = &q.u;
  return Unit{v[0], v[1], v[2], v[3], v[4]};
}

struct GemmParams {
  const uint8_t* __restrict__ wpack;     // repacked weights
  const int32_t* __restrict__ offsets;   // [num_experts + 1] expert row offsets of x
  const float* __restrict__ w_gs;        // [num_experts, gs_stride] global scales
  const int32_t* __restrict__ out_rows;  // optional: output row of each x row
  bf16_t* __restrict__ out;
  int32_t* __restrict__ counter;  // work ticket, zero on entry
  int32_t num_experts;
  int32_t n;  // weight rows (output features before SwiGLU)
  int32_t num_n_blocks;
  int32_t gs_stride;           // 2 for gated (gate, up), else 1
  int32_t min_rows, max_rows;  // row-count range of the experts this launch runs
};

/// The staged epilogue (kDirect = false) of a consumer warpgroup's previous unit: its tile waits in
/// smem and is stored one slice per pipeline step of the next unit, overlapping that unit's MMAs.
struct PendingTile {
  int row0;
  int nrows;
  int ncol0;  // first weight row of the warpgroup's 64-row group
  int nslices;
};

/// Slice `slice` of a staged tile: thread t stores 16 B chunk t + 128 * slice (SwiGLU applied when
/// gated) to its output row.
template <bool kGated>
SGL_DEVICE void
store_slice(const GemmParams& p, uint32_t stg, const int32_t* rows, const PendingTile& tile, int t, int slice) {
  const int idx = t + 128 * slice;
  if constexpr (kGated) {
    // Within the 64-row group, 16-byte chunk 2c holds the gate rows and chunk 2c + 1 the up
    // rows of output features ncol0 / 2 + 8c .. + 7.
    const int m = idx >> 2, c = idx & 3;
    if (m < tile.nrows) {
      uint4 gv = lds128(stg + m * 128 + (((2 * c) ^ (m & 7)) << 4));
      const uint4 uv = lds128(stg + m * 128 + (((2 * c + 1) ^ (m & 7)) << 4));
      uint32_t* gp = reinterpret_cast<uint32_t*>(&gv);
      const uint32_t* up = reinterpret_cast<const uint32_t*>(&uv);
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const float2 g2 = __bfloat1622float2(*reinterpret_cast<const bf16x2_t*>(&gp[h]));
        const float2 u2 = __bfloat1622float2(*reinterpret_cast<const bf16x2_t*>(&up[h]));
        gp[h] = pack_bf16(silu_mul(g2.x, u2.x), silu_mul(g2.y, u2.y));
      }
      *reinterpret_cast<uint4*>(p.out + static_cast<int64_t>(tile.row0 + m) * (p.n >> 1) + (tile.ncol0 >> 1) + c * 8) =
          gv;
    }
  } else {
    const int m = idx >> 3, c = idx & 7;
    if (m < tile.nrows) {
      const uint4 v = lds128(stg + m * 128 + ((c ^ (m & 7)) << 4));
      *reinterpret_cast<uint4*>(p.out + static_cast<int64_t>(rows[m]) * p.n + tile.ncol0 + c * 8) = v;
    }
  }
}

// Consumer: one work unit with a compile-time wgmma N. A unit spans an even number of passes over
// the stage ring, so it starts at stage 0, parity 0, and smem, barrier and descriptor offsets are
// compile-time constants.
template <
    int kNV,
    int kK,
    int kRowsMax,
    int kStages,
    int kConsumerWGs,
    int kKPerStage,
    bool kDirect,
    bool kGated,
    bool kExactScales>
SGL_DEVICE void consumer_unit(
    uint8_t* smem,
    uint32_t full0,
    uint32_t empty0,
    int wg,
    int t,
    int cw,
    int lane,
    float gs0,
    float gs1,
    const GemmParams& p,
    int row0,
    int nrows,
    int nb0,
    uint32_t smask,
    PendingTile& pending) {
  using C = Cfg<kK, kRowsMax, kStages, kConsumerWGs, kKPerStage, kDirect>;
  constexpr int kPasses = C::kNumSteps / kStages;  // ring passes per unit (even)
  const uint32_t stg = smem_u32(smem + C::kOffEpi + wg * C::kXTile);
  int32_t* const stg_rows = reinterpret_cast<int32_t*>(smem + C::kOffRows) + wg * kRowsMax;
  // Output rows of this unit (rows t and t + 128 of the tile), loaded early to hide their latency.
  int orow[2] = {row0 + t, row0 + t + 128};
  if constexpr (!kDirect && !kGated) {
    if (p.out_rows != nullptr) {
#pragma unroll
      for (int i = 0; i < 2; ++i)
        if (t + 128 * i < nrows) orow[i] = p.out_rows[row0 + t + 128 * i];
    }
  }
  float acc[kNV / 2];
#pragma unroll
  for (int i = 0; i < kNV / 2; ++i)
    acc[i] = 0.f;
  fence_acc(acc);

  // Low word of the activation descriptor (address >> 4 | LBO 1); the high word (SBO 1024 B,
  // 128B swizzle) is the constant 0x40000040.
  const uint32_t dlo0 = ((smem_u32(smem + C::kOffX) & 0x3FFFF) >> 4) | (1u << 16);
  // 64-row group wg -> weight block wg / 2, half wg % 2; a stage holds kKPerStage 64-k slices.
  const uint8_t* swp = smem + C::kOffW + t * 16 + (wg & 1) * 2048 + (wg >> 1) * (kKPerStage * kBlockBytes);
  const uint8_t* ssp = smem + C::kOffW + kCodeBytes + (cw * 8 + (lane >> 2)) * 8 + (wg & 1) * 256 +
                       (wg >> 1) * (kKPerStage * kBlockBytes);
  uint4 q[kKPerStage];
  uint2 sc[kKPerStage];
  auto load = [&](int s) {
#pragma unroll
    for (int kk = 0; kk < kKPerStage; ++kk) {
      q[kk] = *reinterpret_cast<const uint4*>(swp + s * C::kWStage + kk * kBlockBytes);
      sc[kk] = *reinterpret_cast<const uint2*>(ssp + s * C::kWStage + kk * kBlockBytes);
    }
  };
  uint32_t a[kKPerStage][4][4];
  auto dq = [&]() {
#pragma unroll
    for (int kk = 0; kk < kKPerStage; ++kk)
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint32_t qs = s == 0 ? q[kk].x : s == 1 ? q[kk].y : s == 2 ? q[kk].z : q[kk].w;
        const uint32_t w = (s < 2) ? sc[kk].x : sc[kk].y;
        const uint32_t S = kExactScales ? scale_exact(w, s & 1) : scale_fast(w, s & 1, smask);
        dequant(qs, S, a[kk][s]);
      }
  };
  auto mma = [&](int st) {
    wgmma_fence();
#pragma unroll
    for (int kk = 0; kk < kKPerStage; ++kk)
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint64_t desc =
            (0x40000040ull << 32) | static_cast<uint32_t>(dlo0 + ((st * C::kXStage + kk * C::kXTile) >> 4) + 2 * s);
        Wgmma<kNV>::mma(acc, a[kk][s], desc);
      }
    wgmma_commit();
  };
  mbar_wait(full0, 0);
  load(0);
#pragma unroll 1
  for (int it = 0; it < kPasses; ++it) {
    const uint32_t par = it & 1;
#pragma unroll
    for (int st = 0; st < kStages; ++st) {
      // Dequantize the whole stage into A fragments, then issue its wgmmas as one group. A registers
      // are rewritten only after the group retires (wait<0>), so ptxas does not serialize the wgmmas.
      dq();
      mma(st);
      if constexpr (!kDirect) {
        // One slice of the previous unit's epilogue every kSliceEvery steps, while the wgmmas run.
        constexpr int kSliceEvery = C::kNumSteps / C::kMaxSlices < 4 ? C::kNumSteps / C::kMaxSlices : 4;
        const int step = it * kStages + st;
        if (step % kSliceEvery == 0 && step / kSliceEvery < pending.nslices)
          store_slice<kGated>(p, stg, stg_rows, pending, t, step / kSliceEvery);
      }
      // Overlap the next stage's barrier wait and smem loads with the MMAs.
      if (st + 1 < kStages) {
        mbar_wait(full0 + (st + 1) * 8, par);
        load(st + 1);
      } else if (it + 1 < kPasses) {
        mbar_wait(full0, par ^ 1);
        load(0);
      }
      wgmma_wait<0>();
      if (lane == 0) mbar_arrive(empty0 + st * 8);
    }
  }
  fence_acc(acc);

  // Accumulator element i holds weight row (cw * 16 + lane / 4 + ((i & 2) ? 8 : 0)) of the 64-row
  // group; gated weights are interleaved per 16 rows (8 gate, then 8 up), so (i & 2) selects up.
  auto gs = [&](int i) { return (i & 2) ? gs1 : gs0; };
  const int ncol0 = (nb0 + (wg >> 1)) * kRowsPerBlock + (wg & 1) * 64;  // first weight row of the group
  auto out_row = [&](int tok) { return p.out_rows != nullptr ? p.out_rows[row0 + tok] : row0 + tok; };

  if constexpr (kDirect) {
    // Epilogue straight from registers: lanes l and l ^ 4 hold rows r, r + 1 of the same tokens; one
    // shuffle pairs both rows of one token per lane, so every lane stores one bf16x2 per value pair.
    const bool ev = ((lane >> 2) & 1) == 0;
    const int c2 = (lane & 3) * 2;
    const int rp = ncol0 + cw * 16 + ((lane >> 2) & ~1);  // even weight row of the pair
#pragma unroll
    for (int j = 0; j < kNV / 8; ++j) {
      float v[2][2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float v0 = acc[4 * j + 2 * h] * gs(2 * h), v1 = acc[4 * j + 2 * h + 1] * gs(2 * h);
        const float recv = __shfl_xor_sync(kFullMask, ev ? v1 : v0, 4);
        v[h][0] = ev ? v0 : recv;
        v[h][1] = ev ? recv : v1;
      }
      const int tok = 8 * j + c2 + (ev ? 0 : 1);
      if (tok >= nrows) continue;
      if constexpr (kGated) {
        // h = 0: gate rows rp, rp + 1; h = 1: the matching up rows.
        const int col = (rp >> 4) * 8 + (rp & 7);
        const float g0 = __bfloat162float(__float2bfloat16_rn(v[0][0]));
        const float g1 = __bfloat162float(__float2bfloat16_rn(v[0][1]));
        const float u0 = __bfloat162float(__float2bfloat16_rn(v[1][0]));
        const float u1 = __bfloat162float(__float2bfloat16_rn(v[1][1]));
        *reinterpret_cast<uint32_t*>(p.out + static_cast<int64_t>(out_row(tok)) * (p.n / 2) + col) =
            pack_bf16(silu_mul(g0, u0), silu_mul(g1, u1));
      } else {
        bf16_t* dst = p.out + static_cast<int64_t>(out_row(tok)) * p.n + rp;
        *reinterpret_cast<uint32_t*>(dst) = pack_bf16(v[0][0], v[0][1]);
        *reinterpret_cast<uint32_t*>(dst + 8) = pack_bf16(v[1][0], v[1][1]);
      }
    }
  } else {
    // Epilogue: scale, transpose through smem with stmatrix.trans; global stores wait for the next unit.
    named_bar_sync(1 + wg, 128);  // the previous unit's slices are done with the staging tile
    const int mi = lane >> 3, rr = lane & 7;
#pragma unroll
    for (int j = 0; j + 1 < kNV / 8; j += 2) {
      const uint32_t r0 = pack_bf16(acc[4 * j + 0] * gs(0), acc[4 * j + 1] * gs(1));
      const uint32_t r1 = pack_bf16(acc[4 * j + 2] * gs(2), acc[4 * j + 3] * gs(3));
      const uint32_t r2 = pack_bf16(acc[4 * j + 4] * gs(4), acc[4 * j + 5] * gs(5));
      const uint32_t r3 = pack_bf16(acc[4 * j + 6] * gs(6), acc[4 * j + 7] * gs(7));
      const int m = (j + (mi >> 1)) * 8 + rr;
      const int ch = cw * 2 + (mi & 1);
      stmatrix_x4_trans(stg + m * 128 + ((ch ^ (m & 7)) << 4), r0, r1, r2, r3);
    }
    if constexpr ((kNV / 8) & 1) {
      constexpr int j = kNV / 8 - 1;
      const uint32_t r0 = pack_bf16(acc[4 * j + 0] * gs(0), acc[4 * j + 1] * gs(1));
      const uint32_t r1 = pack_bf16(acc[4 * j + 2] * gs(2), acc[4 * j + 3] * gs(3));
      const int m = j * 8 + rr;
      const int ch = cw * 2 + (mi & 1);
      stmatrix_x2_trans(stg + m * 128 + ((ch ^ (m & 7)) << 4), r0, r1);
    }
    if constexpr (!kGated) {
#pragma unroll
      for (int i = 0; i < 2; ++i)
        if (t + 128 * i < kNV) stg_rows[t + 128 * i] = orow[i];
    }
    named_bar_sync(1 + wg, 128);
    pending = PendingTile{row0, nrows, ncol0, (nrows * (kGated ? 4 : 8) + 127) / 128};
  }
}

/// Runtime row count -> the compile-time wgmma N variant (an inlined compare chain, so the
/// wgmma pipeline never crosses a function call).
template <
    int kNV,
    int kK,
    int kRowsMax,
    int kStages,
    int kConsumerWGs,
    int kKPerStage,
    bool kDirect,
    bool kGated,
    bool kExactScales,
    typename... Args>
SGL_DEVICE void dispatch_unit(int nv, Args&&... args) {
  if (nv == kNV) {
    consumer_unit<kNV, kK, kRowsMax, kStages, kConsumerWGs, kKPerStage, kDirect, kGated, kExactScales>(args...);
  } else if constexpr (kNV < kRowsMax) {
    dispatch_unit<kNV + 8, kK, kRowsMax, kStages, kConsumerWGs, kKPerStage, kDirect, kGated, kExactScales>(nv, args...);
  }
}

template <
    int kK,
    int kRowsMax,
    int kStages,
    int kConsumerWGs,
    int kKPerStage,
    bool kDirect,
    bool kGated,
    bool kExactScales>
__global__ void __launch_bounds__(kConsumerWGs * 128 + 128, 1) nvfp4_w4a16_moe_gemm_kernel(
    const __grid_constant__ CUtensorMap tmap_x8, const __grid_constant__ CUtensorMap tmap_x32, const GemmParams p) {
  using C = Cfg<kK, kRowsMax, kStages, kConsumerWGs, kKPerStage, kDirect>;
  constexpr int kBPU = C::kBlocksPerUnit;
  constexpr int kSteps = C::kNumSteps;
  // setmaxnreg.inc can only take registers released by setmaxnreg.dec in this CTA.
  constexpr int kLaunchRegs = (65536 / C::kThreads) / 8 * 8;
  constexpr int kProdRegs = kConsumerWGs == 2 ? 40 : 32, kConsRegs = kConsumerWGs == 2 ? 232 : 112;
  static_assert((kLaunchRegs - kProdRegs) * 128 >= (kConsRegs - kLaunchRegs) * kConsumerWGs * 128, "setmaxnreg budget");
  extern __shared__ uint8_t smem_raw[];
  __shared__ Sched sc;

  const uint32_t raw = smem_u32(smem_raw);
  uint8_t* smem = smem_raw + (((raw + 1023) & ~1023u) - raw);
  const uint32_t full0 = smem_u32(smem + C::kOffBar);
  const uint32_t empty0 = full0 + kStages * 8;
  const uint32_t qfull0 = full0 + 2 * kStages * 8;
  const uint32_t qempty0 = qfull0 + kQueueDepth * 8;
  const int num_unit_cols = (p.num_n_blocks + kBPU - 1) / kBPU;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (warp == 0) {
    // One lane per expert: rows -> chunks of <= kRowsMax rows -> units; experts ranked by row
    // count (largest first, ties by id) so the biggest units are issued first.
    const int ne = p.num_experts;
    const int o0 = p.offsets[min(lane, ne)], o1 = p.offsets[min(lane + 1, ne)];
    const int rows = o1 - o0 >= p.min_rows && o1 - o0 <= p.max_rows ? o1 - o0 : 0;
    const int nch = rows > 0 ? (rows + kRowsMax - 1) / kRowsMax : 0;
    const int per = nch ? ((rows + nch - 1) / nch + 7) & ~7 : 1;  // padding only in the last chunk
    const int nchunks = rows > 0 ? (rows + per - 1) / per : 0;
    int rank = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int rj = __shfl_sync(kFullMask, rows, j);
      rank += (rj > rows) || (rj == rows && j < lane);
    }
    sc.off[lane] = o0;
    if (lane == 31) sc.off[kMaxExperts] = o1;
    sc.eid[rank] = lane;
    sc.per[rank] = per;
    sc.tmp[rank] = nchunks * num_unit_cols;
    __syncwarp();
    int incl = sc.tmp[lane];
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(kFullMask, incl, d);
      if (lane >= d) incl += v;
    }
    sc.ustart[lane + 1] = incl;
    if (lane == 0) sc.ustart[0] = 0;
  }
  if (tid == 32) {
    for (int i = 0; i < kStages; ++i) {
      mbar_init(full0 + i * 8, 1);
      mbar_init(empty0 + i * 8, kConsumerWGs * 4);
    }
    for (int i = 0; i < kQueueDepth; ++i) {
      mbar_init(qfull0 + i * 8, 1);
      mbar_init(qempty0 + i * 8, kConsumerWGs * 4 + 3);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();
  const int total = sc.ustart[kMaxExperts];

  if (warp >= kConsumerWGs * 4) {
    // ---------------- producer ----------------
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(kProdRegs) : "memory");
    // Producer warp pw issues pipeline steps it == pw (mod 4), so the per-stage issue latency is
    // overlapped four ways; warp 0 of the producer group also fetches the work units.
    const int pw = warp - kConsumerWGs * 4;
    uint32_t elected;
    asm volatile(
        "{ .reg .pred leader; elect.sync _|leader, 0xffffffff;"
        " selp.u32 %0, 1, 0, leader; }"
        : "=r"(elected));
    if (elected) {
      const uint32_t sx = smem_u32(smem + C::kOffX);
      const uint32_t sw = smem_u32(smem + C::kOffW);
      int it = 0;
      Unit d{};
      if (pw == 0) {
        d = decode_unit(sc, atomicAdd(p.counter, 1), total, num_unit_cols);
        sc.uq[0] = d;
        mbar_arrive(qfull0);
      }
#pragma unroll 1
      for (int qi = 0;; ++qi) {
        const int slot = qi % kQueueDepth;
        if (pw != 0) {
          mbar_wait(qfull0 + slot * 8, (qi / kQueueDepth) & 1);
          d = load_unit(sc.uq[slot]);
          mbar_arrive(qempty0 + slot * 8);
        }
        if (d.u >= total) break;
        int nxt = 0;
        if (pw == 0) nxt = atomicAdd(p.counter, 1);  // consumed after this unit's issue
        const int g = d.g, nu = d.nu, row0 = d.row0, nrows = d.nrows;
        const int nv = (nrows + 7) & ~7;
        const uint8_t* src[kBPU];
#pragma unroll
        for (int j = 0; j < kBPU; ++j) {
          const int blk = min(nu * kBPU + j, p.num_n_blocks - 1);  // duplicate (never stored) past the end
          src[j] = p.wpack + (static_cast<int64_t>(g) * p.num_n_blocks + blk) * C::kNumKBlocks * kBlockBytes;
        }
        const uint32_t bytes = C::kWStage + kKPerStage * nv * 128;
        int st = (pw - it) & 3;
        it += st;
#pragma unroll 1
        for (; st < kSteps; st += 4, it += 4) {
          const int stage = it % kStages;
          const uint32_t phase = (it / kStages) & 1;
          mbar_wait(empty0 + stage * 8, phase ^ 1);
          const uint32_t fb = full0 + stage * 8;
          mbar_expect_tx(fb, bytes);
#pragma unroll
          for (int j = 0; j < kBPU; ++j)
            bulk_g2s(
                sw + stage * C::kWStage + j * kKPerStage * kBlockBytes,
                src[j] + static_cast<int64_t>(st) * kKPerStage * kBlockBytes,
                kKPerStage * kBlockBytes,
                fb);
#pragma unroll
          for (int kk = 0; kk < kKPerStage; ++kk) {
            const uint32_t xd = sx + stage * C::kXStage + kk * C::kXTile;
            const int kc = (st * kKPerStage + kk) * kKPerBlock;
            int r = 0;
            for (; r + 32 <= nv; r += 32)
              tma_2d(xd + r * 128, &tmap_x32, fb, kc, row0 + r);
            for (; r < nv; r += 8)
              tma_2d(xd + r * 128, &tmap_x8, fb, kc, row0 + r);
          }
        }
        it += kSteps - st;  // first iteration of the next unit
        if (pw == 0) {
          const int ns = (qi + 1) % kQueueDepth;
          mbar_wait(qempty0 + ns * 8, (((qi + 1) / kQueueDepth) & 1) ^ 1);
          d = decode_unit(sc, nxt, total, num_unit_cols);
          sc.uq[ns] = d;
          mbar_arrive(qfull0 + ns * 8);
        }
      }
    }
    return;
  }

  // ---------------- consumers ----------------
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(kConsRegs) : "memory");
  const int wg = tid >> 7, t = tid & 127, cw = (tid >> 5) & 3;
  // Scale-extraction mask kept in a register (opaque to ptxas, so it is not rematerialized).
  uint32_t smask;
  asm volatile("mov.b32 %0, 0x07F007F0;" : "=r"(smask));
  PendingTile pending{0, 0, 0, 0};
#pragma unroll 1
  for (int qi = 0;; ++qi) {
    const int slot = qi % kQueueDepth;
    mbar_wait(qfull0 + slot * 8, (qi / kQueueDepth) & 1);
    const Unit d = load_unit(sc.uq[slot]);
    __syncwarp();
    if (lane == 0) mbar_arrive(qempty0 + slot * 8);
    if (d.u >= total) break;
    const int nv = (d.nrows + 7) & ~7;
    // 2^22 undoes the e2m1 * 2^-126 and scale * 2^104 encodings of the dequantized operands.
    const float gs0 = p.w_gs[d.g * p.gs_stride] * 4194304.f;
    const float gs1 = p.w_gs[d.g * p.gs_stride + p.gs_stride - 1] * 4194304.f;
    dispatch_unit<8, kK, kRowsMax, kStages, kConsumerWGs, kKPerStage, kDirect, kGated, kExactScales>(
        nv, smem, full0, empty0, wg, t, cw, lane, gs0, gs1, p, d.row0, d.nrows, d.nu * kBPU, smask, pending);
  }
  if constexpr (!kDirect) {
    const uint32_t stg = smem_u32(smem + C::kOffEpi + wg * C::kXTile);
    const int32_t* stg_rows = reinterpret_cast<const int32_t*>(smem + C::kOffRows) + wg * kRowsMax;
#pragma unroll 1
    for (int slice = 0; slice < pending.nslices; ++slice)
      store_slice<kGated>(p, stg, stg_rows, pending, t, slice);
  }
}

// ---- Weight repack (lossless reordering of codes and scale bytes) ----
/// Logical weight row -> checkpoint row. Gated weights ([gate; up] halves of n rows) are
/// interleaved per 16 rows: 8 gate rows, then the matching 8 up rows.
SGL_DEVICE int64_t source_row(int64_t r, int64_t n, bool gated) {
  if (!gated) return r;
  const int64_t base = (r >> 4) * 8 + (r & 7);
  return (r & 8) ? n / 2 + base : base;
}

/// Block b = (g * NB + nb) * NKB + kb holds kBlockBytes bytes:
///   codes : word (wg * 128 + t) * 4 + s = the 8 nibbles of thread t's A fragment for k16 step s
///   scales: wg * 256 + (warp * 8 + lane / 4) * 8 + j, j -> (row r0 | r1, step)
__global__ void repack_codes_kernel(
    const uint8_t* __restrict__ w,
    uint8_t* __restrict__ dst,
    int64_t total,
    int32_t n,
    int32_t nb_count,
    int32_t k,
    bool gated) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int nkb = k / kKPerBlock;
  const int wi = static_cast<int>(idx & 1023);
  const int64_t b = idx >> 10;
  const int kb = static_cast<int>(b % nkb);
  const int64_t gnb = b / nkb;
  const int nb = static_cast<int>(gnb % nb_count);
  const int64_t g = gnb / nb_count;
  const int s = wi & 3, tt = wi >> 2, wg = tt >> 7, t = tt & 127;
  const int cw = t >> 5, lane = t & 31;
  const int r0 = nb * kRowsPerBlock + wg * 64 + cw * 16 + (lane >> 2), r1 = r0 + 8;
  const int c = kb * kKPerBlock + s * 16 + (lane & 3) * 2;
  // Output j: (row, col) of its (lo, hi) elements, and the bit positions of each code's
  // magnitude bits (m0, m1, m2) and sign in the low half (the high element uses the same + 16).
  const int rows[4] = {r0, r1, r0, r1};
  const int cols[4] = {c, c, c + 8, c + 8};
  const int mpos[4][3] = {{6, 7, 8}, {3, 4, 5}, {0, 1, 2}, {14, 10, 11}};
  const int spos[4] = {15, 12, 9, 13};
  uint32_t q = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t byte = 0;
    if (rows[j] < n) byte = w[(g * n + source_row(rows[j], n, gated)) * (k / 2) + (cols[j] >> 1)];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t code = h ? (byte >> 4) : (byte & 15);
#pragma unroll
      for (int i = 0; i < 3; ++i)
        if ((code >> i) & 1) q |= 1u << (mpos[j][i] + 16 * h);
      if (code & 8) q |= 1u << (spos[j] + 16 * h);
    }
  }
  *reinterpret_cast<uint32_t*>(dst + b * kBlockBytes + static_cast<int64_t>(wi) * 4) = q;
}

/// Raw E4M3 scale bytes, reordered. Per 64-row half (256 B): word (cw * 8 + gi) * 2 + p =
/// {b(r0, 2p), b(r0, 2p + 1), b(r1, 2p), b(r1, 2p + 1)}, r0 = cw * 16 + gi.
__global__ void repack_scales_kernel(
    const uint8_t* __restrict__ wsf,
    uint8_t* __restrict__ dst,
    int64_t total,
    int32_t n,
    int32_t nb_count,
    int32_t k,
    bool gated) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int nkb = k / kKPerBlock;
  const int bi = static_cast<int>(idx & 511);
  const int64_t b = idx >> 9;
  const int kb = static_cast<int>(b % nkb);
  const int64_t gnb = b / nkb;
  const int nb = static_cast<int>(gnb % nb_count);
  const int64_t g = gnb / nb_count;
  const int h = bi >> 8, quad = (bi >> 3) & 31, pp = (bi >> 2) & 1, i = bi & 3;
  const int row = nb * kRowsPerBlock + h * 64 + (quad >> 3) * 16 + (quad & 7) + (i >> 1) * 8;
  const int step = 2 * pp + (i & 1);
  dst[b * kBlockBytes + kCodeBytes + bi] =
      row < n ? wsf[(g * n + source_row(row, n, gated)) * (k / 16) + kb * 4 + step] : 0;
}

// ---- Routing sort and row gather ----
/// Routing sort over many CTAs (two launches): a block of kRouteThreads threads owns kRoutesPerBlock
/// consecutive routes, a warp a contiguous kRoutesPerWarp. route_count_kernel stores per-block expert
/// counts; route_place_kernel turns them into offsets and places each route at offsets[e] + (routes
/// of e before it): stable and atomic-free, hence deterministic.
inline constexpr int kRouteThreads = 512;
inline constexpr int kRouteWarps = kRouteThreads / 32;
inline constexpr int kRoutesPerBlock = 2048;
inline constexpr int kRoutesPerWarp = kRoutesPerBlock / kRouteWarps;

/// Calls f(route, expert, match mask) for every route of the warp's range, 32 x kUnroll routes at a time.
template <typename F>
SGL_DEVICE void
for_warp_routes(const int32_t* __restrict__ ids, int32_t num_routes, int32_t num_experts, int lane, F&& f) {
  const int begin = blockIdx.x * kRoutesPerBlock + (threadIdx.x >> 5) * kRoutesPerWarp;
  const int end = min(num_routes, begin + kRoutesPerWarp);
  constexpr int kUnroll = 4;  // batched loads keep several ids in flight per lane
#pragma unroll 1
  for (int r0 = begin; r0 < end; r0 += 32 * kUnroll) {
    int e[kUnroll];
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      const int r = r0 + u * 32 + lane;
      e[u] = r < end ? ids[r] : -1;
    }
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      const bool valid = e[u] >= 0 && e[u] < num_experts;
      const uint32_t m = __match_any_sync(kFullMask, valid ? e[u] : -1);
      if (valid) f(r0 + u * 32 + lane, e[u], m);
      __syncwarp();
    }
  }
}

__global__ void __launch_bounds__(kRouteThreads) route_count_kernel(
    const int32_t* __restrict__ ids,
    int32_t num_routes,
    int32_t num_experts,
    int32_t* __restrict__ block_counts,
    int32_t* __restrict__ counters,
    int32_t num_counters) {
  __shared__ int32_t cnt[kMaxExperts];
  const int tid = threadIdx.x, lane = tid & 31;
  if (blockIdx.x == 0 && tid < num_counters) counters[tid] = 0;
  if (tid < kMaxExperts) cnt[tid] = 0;
  __syncthreads();
  for_warp_routes(ids, num_routes, num_experts, lane, [&](int, int e, uint32_t m) {
    if (lane == __ffs(m) - 1) atomicAdd(&cnt[e], __popc(m));
  });
  __syncthreads();
  if (tid < kMaxExperts) block_counts[blockIdx.x * kMaxExperts + tid] = cnt[tid];
}

__global__ void __launch_bounds__(kRouteThreads) route_place_kernel(
    const int32_t* __restrict__ ids,
    int32_t num_routes,
    int32_t num_experts,
    const int32_t* __restrict__ block_counts,
    int32_t num_blocks,
    int32_t* __restrict__ offsets,
    int32_t* __restrict__ sorted_routes) {
  __shared__ int32_t cnt[kRouteWarps][kMaxExperts];  // [warp][expert]
  __shared__ int32_t part[2][kRouteWarps][kMaxExperts];
  __shared__ int32_t base[kMaxExperts];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  cnt[warp][lane] = 0;
  {
    // warp w sums the block counts of blocks w, w + kRouteWarps, ...: all of them, and those before this block.
    int tot = 0, pre = 0;
    for (int b = warp; b < num_blocks; b += kRouteWarps) {
      const int v = block_counts[b * kMaxExperts + lane];
      tot += v;
      pre += b < static_cast<int>(blockIdx.x) ? v : 0;
    }
    part[0][warp][lane] = tot;
    part[1][warp][lane] = pre;
  }
  __syncwarp();
  for_warp_routes(ids, num_routes, num_experts, lane, [&](int, int e, uint32_t m) {
    if (lane == __ffs(m) - 1) cnt[warp][e] += __popc(m);
  });
  __syncthreads();
  if (warp == 0) {
    int tot = 0, pre = 0;
#pragma unroll
    for (int w = 0; w < kRouteWarps; ++w) {
      tot += part[0][w][lane];
      pre += part[1][w][lane];
    }
    if (lane >= num_experts) tot = 0;
    int incl = tot;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int o = __shfl_up_sync(kFullMask, incl, d);
      if (lane >= d) incl += o;
    }
    base[lane] = incl - tot + pre;
    if (blockIdx.x == 0) {
      if (lane < num_experts) offsets[lane] = incl - tot;
      if (lane == 31) offsets[num_experts] = incl;
    }
    // per-warp counts -> exclusive offsets within the block
    int run = 0;
#pragma unroll
    for (int w = 0; w < kRouteWarps; ++w) {
      const int v = cnt[w][lane];
      cnt[w][lane] = run;
      run += v;
    }
  }
  __syncthreads();
  const uint32_t lt_mask = (1u << lane) - 1;
  for_warp_routes(ids, num_routes, num_experts, lane, [&](int r, int e, uint32_t m) {
    sorted_routes[base[e] + cnt[warp][e] + __popc(m & lt_mask)] = r;
    __syncwarp(m);
    if (lane == __ffs(m) - 1) cnt[warp][e] += __popc(m);
  });
}

/// xs[p] = x[sorted_routes[p] / top_k] for p < offsets[num_experts]; one block per row.
template <int kHidden>
__global__ void __launch_bounds__(128) gather_rows_kernel(
    const bf16_t* __restrict__ x,
    const int32_t* __restrict__ sorted_routes,
    const int32_t* __restrict__ offsets,
    int32_t num_experts,
    int32_t top_k,
    bf16_t* __restrict__ xs) {
  using vec_t = device::AlignedVector<bf16_t, 8>;
  constexpr int kVecs = kHidden / 8;
  const int total = offsets[num_experts];
  for (int row = blockIdx.x; row < total; row += gridDim.x) {
    const int64_t src = sorted_routes[row] / top_k;
#pragma unroll
    for (int i = threadIdx.x; i < kVecs; i += 128) {
      vec_t v;
      v.load(x + src * kHidden, i);
      v.store(xs + static_cast<int64_t>(row) * kHidden, i);
    }
  }
}

// ---- Host side ----
using EncodeTiledFn = CUresult (*)(
    CUtensorMap*,
    CUtensorMapDataType,
    cuuint32_t,
    void*,
    const cuuint64_t*,
    const cuuint64_t*,
    const cuuint32_t*,
    const cuuint32_t*,
    CUtensorMapInterleave,
    CUtensorMapSwizzle,
    CUtensorMapL2promotion,
    CUtensorMapFloatOOBfill);

inline EncodeTiledFn encode_tiled_fn() {
  static const EncodeTiledFn fn = [] {
    void* sym = nullptr;
    cudaDriverEntryPointQueryResult status;
    host::RuntimeDeviceCheck(
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &status));
    host::RuntimeCheck(status == cudaDriverEntryPointSuccess && sym != nullptr, "cuTensorMapEncodeTiled unavailable");
    return reinterpret_cast<EncodeTiledFn>(sym);
  }();
  return fn;
}

/// [rows, k] bf16 activations, boxes of 64 k x box_rows rows, 128B swizzle.
inline CUtensorMap make_x_map(const void* x, int64_t rows, int64_t k, uint32_t box_rows) {
  CUtensorMap map;
  const cuuint64_t dims[2] = {static_cast<cuuint64_t>(k), static_cast<cuuint64_t>(rows)};
  const cuuint64_t strides[1] = {static_cast<cuuint64_t>(k) * 2};
  const cuuint32_t box[2] = {kKPerBlock, box_rows};
  const cuuint32_t estr[2] = {1, 1};
  const CUresult res = encode_tiled_fn()(
      &map,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      2,
      const_cast<void*>(x),
      dims,
      strides,
      box,
      estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  host::RuntimeCheck(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(res));
  return map;
}

/// Size in bytes of the repacked weights of [num_experts, n, k] NVFP4 experts.
inline int64_t packed_weight_bytes(int64_t num_experts, int64_t n, int64_t k) {
  return num_experts * host::div_ceil(n, int64_t{kRowsPerBlock}) * (k / kKPerBlock) * kBlockBytes;
}

}  // namespace nvfp4_w4a16_moe_sm90

/// \brief Routing sort, row gather and weight repack for the NVFP4 W4A16 MoE GEMM.
struct Nvfp4W4A16MoeSm90Utils {
  /// \param ids        [num_routes] int32 local expert ids, out-of-range ids (e.g. -1) are skipped
  /// \param workspace  int32: offsets [num_experts + 1], then `num_counters` ticket counters (zeroed);
  ///                   then 32 per kRoutesPerBlock routes
  /// \param sorted     [num_routes] int32, routes grouped by expert (only the first offsets[E] valid)
  static void route(
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView workspace,
      tvm::ffi::TensorView sorted,
      int64_t num_experts,
      int64_t num_counters) {
    using namespace host;
    auto R = SymbolicSize{"num_routes"};
    auto W = SymbolicSize{"workspace"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device).verify(ids).verify(sorted);
    TensorMatcher({W}).with_dtype<int32_t>().with_device(device).verify(workspace);
    RuntimeCheck(
        num_experts >= 1 && num_experts <= nvfp4_w4a16_moe_sm90::kMaxExperts, "num_experts must be in [1, 32]");
    RuntimeCheck(num_counters >= 0 && num_counters <= 1024, "num_counters must be in [0, 1024]");
    using nvfp4_w4a16_moe_sm90::kRouteThreads;
    const int64_t blocks = std::max<int64_t>(1, div_ceil(R.unwrap(), int64_t{nvfp4_w4a16_moe_sm90::kRoutesPerBlock}));
    RuntimeCheck(W.unwrap() >= num_experts + 1 + num_counters + blocks * 32, "workspace too small");
    auto* ws = static_cast<int32_t*>(workspace.data_ptr());
    const auto num_routes = static_cast<int32_t>(R.unwrap());
    auto* ids_ptr = static_cast<const int32_t*>(ids.data_ptr());
    int32_t* block_counts = ws + num_experts + 1 + num_counters;
    const auto grid = static_cast<uint32_t>(blocks);
    LaunchKernel(grid, kRouteThreads, device.unwrap())(
        nvfp4_w4a16_moe_sm90::route_count_kernel,
        ids_ptr,
        num_routes,
        static_cast<int32_t>(num_experts),
        block_counts,
        ws + num_experts + 1,
        static_cast<int32_t>(num_counters));
    LaunchKernel(grid, kRouteThreads, device.unwrap())(
        nvfp4_w4a16_moe_sm90::route_place_kernel,
        ids_ptr,
        num_routes,
        static_cast<int32_t>(num_experts),
        block_counts,
        static_cast<int32_t>(blocks),
        ws,
        static_cast<int32_t*>(sorted.data_ptr()));
  }

  /// \param x       [num_tokens, hidden] bf16
  /// \param sorted  [num_routes] int32 from route(); route r reads token r / top_k
  /// \param xs      [num_routes, hidden] bf16, rows [0, offsets[E]) written
  static void gather(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView sorted,
      tvm::ffi::TensorView workspace,
      tvm::ffi::TensorView xs,
      int64_t num_experts,
      int64_t top_k) {
    using namespace host;
    constexpr int64_t kHidden = 4096;
    auto T = SymbolicSize{"num_tokens"};
    auto R = SymbolicSize{"num_routes"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({T, kHidden}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({R, kHidden}).with_dtype<bf16_t>().with_device(device).verify(xs);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device).verify(sorted);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(workspace);
    RuntimeCheck(R.unwrap() <= T.unwrap() * top_k, "more rows than num_tokens * top_k");
    const int64_t num_routes = R.unwrap();
    if (num_routes == 0) return;
    const auto grid = static_cast<uint32_t>(std::min<int64_t>(num_routes, 4096));
    LaunchKernel(grid, 128, device.unwrap())(
        nvfp4_w4a16_moe_sm90::gather_rows_kernel<kHidden>,
        static_cast<const bf16_t*>(x.data_ptr()),
        static_cast<const int32_t*>(sorted.data_ptr()),
        static_cast<const int32_t*>(workspace.data_ptr()),
        static_cast<int32_t>(num_experts),
        static_cast<int32_t>(top_k),
        static_cast<bf16_t*>(xs.data_ptr()));
  }

  /// \param w      [E, n, k / 2] uint8, two E2M1 codes per byte (low nibble first)
  /// \param w_sf   [E, n, k / 16] uint8 view of the E4M3 block scales
  /// \param dst    [packed_weight_bytes(E, n, k)] uint8
  /// \param gated  rows are [gate; up] halves, interleaved per 16 rows for the fused SwiGLU
  static void repack(tvm::ffi::TensorView w, tvm::ffi::TensorView w_sf, tvm::ffi::TensorView dst, bool gated) {
    using namespace host;
    using namespace nvfp4_w4a16_moe_sm90;
    auto E = SymbolicSize{"num_experts"};
    auto N = SymbolicSize{"n"};
    auto K2 = SymbolicSize{"k_half"};
    auto K16 = SymbolicSize{"k_div_16"};
    auto P = SymbolicSize{"packed_bytes"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({E, N, K2}).with_dtype<uint8_t>().with_device(device).verify(w);
    TensorMatcher({E, N, K16}).with_dtype<uint8_t>().with_device(device).verify(w_sf);
    TensorMatcher({P}).with_dtype<uint8_t>().with_device(device).verify(dst);
    const int64_t e = E.unwrap(), n = N.unwrap(), k = K2.unwrap() * 2;
    RuntimeCheck(k % kKPerBlock == 0 && K16.unwrap() * 16 == k, "k must be a multiple of 64 with one scale per 16");
    RuntimeCheck(!gated || n % 32 == 0, "gated n must be a multiple of 32");
    RuntimeCheck(P.unwrap() == packed_weight_bytes(e, n, k), "dst must hold packed_weight_bytes");
    const int64_t nb = div_ceil(n, int64_t{kRowsPerBlock});
    const int64_t blocks = e * nb * (k / kKPerBlock);
    const int64_t code_words = blocks * 1024, scale_bytes = blocks * 512;
    const auto stream = LaunchKernel::resolve_device(device.unwrap());
    LaunchKernel(static_cast<uint32_t>(div_ceil(code_words, int64_t{256})), 256, stream)(
        repack_codes_kernel,
        static_cast<const uint8_t*>(w.data_ptr()),
        static_cast<uint8_t*>(dst.data_ptr()),
        code_words,
        static_cast<int32_t>(n),
        static_cast<int32_t>(nb),
        static_cast<int32_t>(k),
        gated);
    LaunchKernel(static_cast<uint32_t>(div_ceil(scale_bytes, int64_t{256})), 256, stream)(
        repack_scales_kernel,
        static_cast<const uint8_t*>(w_sf.data_ptr()),
        static_cast<uint8_t*>(dst.data_ptr()),
        scale_bytes,
        static_cast<int32_t>(n),
        static_cast<int32_t>(nb),
        static_cast<int32_t>(k),
        gated);
  }
};

/// \brief The grouped GEMM. All template parameters are chosen by the Python wrapper.
template <int kK, int kRowsMax, int kStages, int kConsumerWGs, int kKPerStage, bool kDirect, bool kExactScales>
struct Nvfp4W4A16MoeSm90Gemm {
  /// \param x         [rows, kK] bf16, rows grouped by expert as given by offsets
  /// \param workspace int32; offsets at [0, E], then the ticket counters zeroed by route()
  /// \param counter   which of those counters this GEMM takes its work units from
  /// \param wpack     repacked weights of [E, n, kK] NVFP4 experts
  /// \param w_gs      [E, 2] fp32 (gate, up) when gated, else [E] or [E, 1]
  /// \param out       gated: [rows, n / 2]; else [out_rows, n] bf16
  /// \param out_rows  [rows] int32 destination row of each x row, or an empty tensor for identity
  /// \param gated     fuse SwiGLU over the interleaved [gate; up] rows
  static void
  run(tvm::ffi::TensorView x,
      tvm::ffi::TensorView workspace,
      int64_t counter,
      tvm::ffi::TensorView wpack,
      tvm::ffi::TensorView w_gs,
      tvm::ffi::TensorView out,
      tvm::ffi::TensorView out_rows,
      int64_t num_experts,
      int64_t n,
      bool gated,
      int64_t min_rows,
      int64_t max_rows) {
    using namespace host;
    using namespace nvfp4_w4a16_moe_sm90;
    using C = Cfg<kK, kRowsMax, kStages, kConsumerWGs, kKPerStage, kDirect>;
    auto M = SymbolicSize{"rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, kK}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(workspace);
    TensorMatcher({-1}).with_dtype<uint8_t>().with_device(device).verify(wpack);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(out_rows);
    TensorMatcher({num_experts, gated ? 2 : 1}).with_dtype<fp32_t>().with_device(device).verify(w_gs);
    TensorMatcher({-1, gated ? n / 2 : n}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(out);
    RuntimeCheck(num_experts >= 1 && num_experts <= kMaxExperts, "num_experts must be in [1, 32]");
    RuntimeCheck(
        n % (kRowsPerBlock * C::kBlocksPerUnit) == 0, "n must be a multiple of ", kRowsPerBlock * C::kBlocksPerUnit);
    // Same layout as route(): counter c lives right after the num_experts + 1 offsets.
    const int64_t counter_index = num_experts + 1 + counter;
    RuntimeCheck(counter >= 0 && workspace.size(0) > counter_index, "workspace has no ticket counter ", counter);
    RuntimeCheck(wpack.size(0) == packed_weight_bytes(num_experts, n, kK), "wpack does not match [E, n, K]");
    const bool remap = out_rows.size(0) > 0;
    RuntimeCheck(!remap || out_rows.size(0) == M.unwrap(), "out_rows must have one entry per x row");
    RuntimeCheck(remap || out.size(0) >= M.unwrap(), "out has fewer rows than x");
    const int64_t rows = M.unwrap();
    if (rows == 0) return;

    const CUtensorMap map8 = make_x_map(x.data_ptr(), rows, kK, 8);
    const CUtensorMap map32 = make_x_map(x.data_ptr(), rows, kK, 32);
    auto* ws = static_cast<int32_t*>(workspace.data_ptr());
    const GemmParams params{
        .wpack = static_cast<const uint8_t*>(wpack.data_ptr()),
        .offsets = ws,
        .w_gs = static_cast<const float*>(w_gs.data_ptr()),
        .out_rows = remap ? static_cast<const int32_t*>(out_rows.data_ptr()) : nullptr,
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .counter = ws + counter_index,
        .num_experts = static_cast<int32_t>(num_experts),
        .n = static_cast<int32_t>(n),
        .num_n_blocks = static_cast<int32_t>(n / kRowsPerBlock),
        .gs_stride = gated ? 2 : 1,
        .min_rows = static_cast<int32_t>(min_rows),
        .max_rows = static_cast<int32_t>(max_rows),
    };
    const auto dev = device.unwrap();
    const auto num_sms = static_cast<uint32_t>(runtime::get_sm_count(dev.device_id));
    if (gated)
      launch<true>(map8, map32, params, num_sms, dev);
    else
      launch<false>(map8, map32, params, num_sms, dev);
  }

 private:
  template <bool kGated>
  static void launch(
      const CUtensorMap& map8,
      const CUtensorMap& map32,
      const nvfp4_w4a16_moe_sm90::GemmParams& params,
      uint32_t num_sms,
      DLDevice dev) {
    using namespace nvfp4_w4a16_moe_sm90;
    using C = Cfg<kK, kRowsMax, kStages, kConsumerWGs, kKPerStage, kDirect>;
    constexpr auto kernel =
        nvfp4_w4a16_moe_gemm_kernel<kK, kRowsMax, kStages, kConsumerWGs, kKPerStage, kDirect, kGated, kExactScales>;
    static const bool attr_set = [] {
      host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, C::kSmem));
      return true;
    }();
    (void)attr_set;
    host::LaunchKernel(num_sms, C::kThreads, dev, C::kSmem)(kernel, map8, map32, params);
  }
};

}  // namespace sglang
