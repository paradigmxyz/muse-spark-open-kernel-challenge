// MoE grouped GEMM on SM90: BF16 x NVFP4 (Marlin layout), FP32 accumulation, BF16 out; rows sorted by expert,
// offs = cumulative row counts. Swap AB: Marlin word 4 * lane + warp is that thread's m64k16 wgmma A fragment, so
// weights are dequantized in registers (code -> bf16 e2m1 * 2^-126, scale -> s * 2^118, epilogue x 2^8, all exact);
// x comes in by TMA. Warp-specialized, persistent, schedule derived on the GPU from offs (graph capturable).
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>
#include <utility>

namespace sglang {

namespace w4a16_grouped_gemm::details {

inline constexpr uint32_t kCols = 128;   // weight columns per tile: two consumer warpgroups x m64
inline constexpr uint32_t kBlockK = 64;  // K per pipeline stage: four Marlin k16 rows
inline constexpr uint32_t kK16 = kBlockK / 16;
inline constexpr uint32_t kWRowBytes = kCols * 8;  // 2 Marlin tiles x 128 words
inline constexpr uint32_t kWBytes = kK16 * kWRowBytes;
inline constexpr uint32_t kSRowBytes = kCols;  // one FP8 scale per column per k16 row
inline constexpr uint32_t kSBytes = kK16 * kSRowBytes;
inline constexpr uint32_t kMaxExperts = 64;
inline constexpr uint32_t kThreads = 384;
inline constexpr uint32_t kRing = 4;  // tile ids in flight from the producer to the consumer / epilogue warps

/// kTokens tokens per tile (wgmma N); 128-token tiles get a deeper pipeline for small experts.
template <uint32_t kTokens>
struct Tile {
  static_assert(kTokens == 128 || kTokens == 256);
  static constexpr uint32_t kXBytes = kTokens * kBlockK * 2;
  static constexpr uint32_t kStageStride = (kXBytes + kWBytes + kSBytes + 1023) / 1024 * 1024;
  static constexpr uint32_t kStages = kTokens == 256 ? 4 : 6;
  static constexpr uint32_t kEpiBytes = kTokens * 128;  // per consumer: 64 BF16 columns per token row
  static constexpr uint32_t kSmem = 1024 + kStages * kStageStride + 2 * kEpiBytes + (2 * kStages + 2 + 2 * kRing) * 8 +
                                    (2 * kMaxExperts + 2 + kRing) * 4;
  static_assert(kSmem <= 227 * 1024, "shared memory budget");
};

#include "w4a16_grouped_gemm_wgmma.cuh"

#include "../gemm/sm90_mbarrier.cuh"

SGL_DEVICE void tma_load_2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int32_t c0, int32_t c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];" ::
          "r"(dst),
      "l"(map),
      "r"(bar),
      "r"(c0),
      "r"(c1)
      : "memory");
}

SGL_DEVICE void tma_load_3d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int32_t c0, int32_t c1, int32_t c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], "
      "[%2];" ::"r"(dst),
      "l"(map),
      "r"(bar),
      "r"(c0),
      "r"(c1),
      "r"(c2)
      : "memory");
}

SGL_DEVICE void tma_store_2d(const CUtensorMap* map, uint32_t src, int32_t c0, int32_t c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];" ::"l"(map),
               "r"(src),
               "r"(c0),
               "r"(c1)
               : "memory");
}

SGL_DEVICE void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}

SGL_DEVICE void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}

template <int N>
SGL_DEVICE void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}

SGL_DEVICE void named_bar_sync(uint32_t id, uint32_t count) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(count) : "memory");
}

template <uint32_t kOffset>
SGL_DEVICE uint32_t lds32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1+%2];" : "=r"(v) : "r"(addr), "n"(kOffset));
  return v;
}

SGL_DEVICE uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}

// a * {s.lo, s.lo} and a * {s.hi, s.hi} in bf16x2; ptxas folds the broadcast into the HMUL2 operand.
SGL_DEVICE uint32_t bf16x2_mul_lo(uint32_t a, uint32_t s) {
  uint32_t r;
  asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {l, l};\nmul.rn.bf16x2 %0, %1, b;\n}"
      : "=r"(r)
      : "r"(a), "r"(s));
  return r;
}

SGL_DEVICE uint32_t bf16x2_mul_hi(uint32_t a, uint32_t s) {
  uint32_t r;
  asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {h, h};\nmul.rn.bf16x2 %0, %1, b;\n}"
      : "=r"(r)
      : "r"(a), "r"(s));
  return r;
}

SGL_DEVICE uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

SGL_DEVICE void stmatrix_x4_trans(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr),
               "r"(r0),
               "r"(r1),
               "r"(r2),
               "r"(r3)
               : "memory");
}

/// K-major, 128B-swizzled shared-memory matrix descriptor: 128-byte rows, 8-row atoms 1024 bytes apart.
SGL_DEVICE uint64_t make_desc_sw128(uint32_t saddr) {
  return static_cast<uint64_t>((saddr & 0x3FFFF) >> 4) | (uint64_t{1} << 16) | (uint64_t{1024 >> 4} << 32) |
         (uint64_t{1} << 62);
}

/// Marlin word -> A fragment: R0 = {nib0, nib4} (row g), R1 = {nib2, nib6} (g + 8), R2 = {nib1, nib5}, R3 = {nib3,
/// nib7}; s2 = {bf16(s_g * 2^118), bf16(s_g+8 * 2^118)}.
SGL_DEVICE void decode_fragment(uint32_t q, uint32_t s2, uint32_t (&a)[4]) {
  const uint32_t q8 = q >> 8;
  const uint32_t r0 = ((q & 0x000F000Fu) * 4160u) & 0x81C081C0u;  // << 6 and << 12
  const uint32_t r2 = ((q & 0x00F000F0u) * 260u) & 0x81C081C0u;   // << 2 and << 8
  const uint32_t r1 = ((q8 & 0x000F000Fu) * 4160u) & 0x81C081C0u;
  const uint32_t r3 = ((q8 & 0x00F000F0u) * 260u) & 0x81C081C0u;
  a[0] = bf16x2_mul_lo(r0, s2);
  a[1] = bf16x2_mul_hi(r1, s2);
  a[2] = bf16x2_mul_lo(r2, s2);
  a[3] = bf16x2_mul_hi(r3, s2);
}

SGL_DEVICE float bf16_lo(uint32_t v) {
  return __uint_as_float(v << 16);
}

SGL_DEVICE float bf16_hi(uint32_t v) {
  return __uint_as_float(v & 0xFFFF0000u);
}

/// silu(gate) * up with Triton's instruction sequence (ex2.approx, div.full), bitwise equal to the Triton activation.
SGL_DEVICE float swiglu(float gate, float up) {
  float e, q;
  asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(__fmul_rn(gate, __int_as_float(0xBFB8AA3B))));
  asm("div.full.f32 %0, %1, %2;" : "=f"(q) : "f"(gate), "f"(__fadd_rn(e, 1.0f)));
  return __fmul_rn(q, up);
}

/// Rows of an m-tile in its expert -> wgmma N of the tile.
SGL_DEVICE uint32_t tile_tokens(int32_t rows) {
  return rows <= 16 ? 16u : rows <= 32 ? 32u : rows <= 64 ? 64u : rows <= 128 ? 128u : rows <= 192 ? 192u : 256u;
}

SGL_DEVICE uint32_t x_map_index(uint32_t tokens) {
  return tokens <= 32 ? tokens / 16 - 1 : tokens / 64 + 1;
}

struct Maps {
  CUtensorMap x[6];  // x [rows, K] bf16, boxes of 16..256 rows, 128B swizzle
  CUtensorMap w;     // Marlin words as [E * K / 16, halves, words] int32, box {256 / halves, halves, 4}
  CUtensorMap s;     // scales as [E * K / 16, halves, cols] u8, box {128 / halves, halves, 4}
  CUtensorMap o;     // out [rows, N_out] bf16, box {64, kTokens}, 128B swizzle
};

struct Params {
  const int32_t* __restrict__ offs;
  bf16_t* __restrict__ out;
  const bf16_t* __restrict__ scale;  // per-expert output scale or nullptr
  float scale_mult;                  // scale = scale_mult * scale[e]
  uint32_t num_experts;
  uint32_t n;      // weight columns (gate and up together with SwiGLU)
  uint32_t n_out;  // output columns (n / 2 with SwiGLU)
  uint32_t k;
  int32_t* counter;  // [2]: tiles claimed past the first wave, CTAs done claiming; zero before a launch, self-resetting
};

}  // namespace w4a16_grouped_gemm::details

/// kSwiGLU: consumer 0 takes 64 gate columns, consumer 1 the matching up columns; the tile stores silu(gate) * up.
template <uint32_t kTokens, bool kSwiGLU, bool kUsePDL>
__global__ void __launch_bounds__(w4a16_grouped_gemm::details::kThreads, 1) w4a16_grouped_gemm_kernel(
    const __grid_constant__ w4a16_grouped_gemm::details::Maps maps, const w4a16_grouped_gemm::details::Params p) {
  using namespace w4a16_grouped_gemm::details;
  using T = Tile<kTokens>;
  constexpr uint32_t kStages = T::kStages, kStageStride = T::kStageStride, kXBytes = T::kXBytes;
  constexpr uint32_t kEpiBytes = T::kEpiBytes;
  extern __shared__ uint8_t smem_raw[];
  const uint32_t sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;
  uint8_t* const smem = smem_raw + (sbase - smem_u32(smem_raw));
  const uint32_t epi_base = sbase + kStages * kStageStride;
  const uint32_t full_bar = epi_base + 2 * kEpiBytes;
  const uint32_t empty_bar = full_bar + 8 * kStages;
  const uint32_t stash_full = empty_bar + 8 * kStages, stash_empty = stash_full + 8;
  const uint32_t ring_full = stash_empty + 8, ring_empty = ring_full + 8 * kRing;
  int32_t* const mt_prefix = reinterpret_cast<int32_t*>(smem + (ring_empty + 8 * kRing - sbase));  // [E + 1]
  int32_t* const row_start = mt_prefix + kMaxExperts + 1;                                          // [E + 1]
  volatile int32_t* const tile_ring = row_start + kMaxExperts + 1;                                 // [kRing]

  const uint32_t tid = threadIdx.x;
  const uint32_t wg = tid / 128;
  const uint32_t num_experts = p.num_experts, n = p.n;
  const uint32_t ntiles_n = n / kCols;
  const uint32_t ktiles = p.k / kBlockK;

  if (tid == 0) {
    device::PDLTriggerSecondary<kUsePDL>();
    for (uint32_t s = 0; s < kStages; ++s) {
      mbar_init(full_bar + 8 * s, 1);
      mbar_init(empty_bar + 8 * s, 8);  // one arrival per consumer warp
    }
    mbar_init(stash_full, 2);  // one arrival per consumer warpgroup
    mbar_init(stash_empty, 1);
    for (uint32_t s = 0; s < kRing; ++s) {
      mbar_init(ring_full + 8 * s, 1);
      mbar_init(ring_empty + 8 * s, kSwiGLU ? 3 : 2);  // consumer warpgroups (+ the epilogue warps)
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    device::PDLWaitPrimary<kUsePDL>();
    int32_t mt = 0, prev = 0;
    for (uint32_t e = 0; e < num_experts; ++e) {
      const int32_t end = p.offs[e];
      mt_prefix[e] = mt;
      row_start[e] = prev;
      mt += (end - prev + static_cast<int32_t>(kTokens) - 1) / static_cast<int32_t>(kTokens);
      prev = end;
    }
    mt_prefix[num_experts] = mt;
    row_start[num_experts] = prev;
  }
  __syncthreads();
  const uint32_t total_tiles = static_cast<uint32_t>(mt_prefix[num_experts]) * ntiles_n;

  if (wg == 0) {
    // ---- producer ----
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (tid == 0) {
      // Tiles in round-robin order: each CTA starts with tile blockIdx.x and claims the next unclaimed one when it
      // has issued a tile, so early finishers take more (balanced under skewed expert loads; same math per tile).
      uint32_t stage = 0, phase = 0, tile = blockIdx.x;
      for (uint32_t k = 0;; ++k) {
        const uint32_t slot = k % kRing;
        if (k >= kRing) mbar_wait(ring_empty + 8 * slot, (k / kRing - 1) & 1);
        tile_ring[slot] = static_cast<int32_t>(tile);
        mbar_arrive(ring_full + 8 * slot);
        if (tile >= total_tiles) break;
        const uint32_t mt_glob = tile / ntiles_n;
        const uint32_t nt = tile - mt_glob * ntiles_n;
        uint32_t e = 0;
        while (static_cast<uint32_t>(mt_prefix[e + 1]) <= mt_glob)
          ++e;
        const int32_t row0 = row_start[e] + static_cast<int32_t>((mt_glob - mt_prefix[e]) * kTokens);
        const uint32_t tokens = tile_tokens(min(row_start[e + 1] - row0, static_cast<int32_t>(kTokens)));
        const CUtensorMap* xm = &maps.x[x_map_index(tokens)];
        const uint32_t bytes = tokens * kBlockK * 2 + kWBytes + kSBytes;
        const int32_t wrow0 = static_cast<int32_t>(e * (p.k / 16));
        for (uint32_t kt = 0; kt < ktiles; ++kt) {
          mbar_wait(empty_bar + 8 * stage, phase ^ 1);
          const uint32_t fb = full_bar + 8 * stage, sb = sbase + stage * kStageStride;
          mbar_expect_tx(fb, bytes);
          const int32_t krow = wrow0 + static_cast<int32_t>(kt * kK16);
          tma_load_2d(sb, xm, fb, static_cast<int32_t>(kt * kBlockK), row0);
          // With SwiGLU the two Marlin tiles of a stage are gate tile nt and up tile nt (second half).
          const uint32_t box_cols = kSwiGLU ? kCols / 2 : kCols;
          tma_load_3d(sb + kXBytes, &maps.w, fb, static_cast<int32_t>(nt * box_cols * 2), 0, krow);
          tma_load_3d(sb + kXBytes + kWBytes, &maps.s, fb, static_cast<int32_t>(nt * box_cols), 0, krow);
          if (++stage == kStages) stage = 0, phase ^= 1;
        }
        tile = gridDim.x + static_cast<uint32_t>(atomicAdd(p.counter, 1));
      }
      // The last CTA done claiming resets the counters for the next launch (graph replays included).
      __threadfence();
      if (atomicAdd(p.counter + 1, 1) == static_cast<int32_t>(gridDim.x) - 1) {
        __threadfence();
        p.counter[0] = p.counter[1] = 0;
      }
    } else if (kSwiGLU && tid >= 32) {
      // Epilogue warps 1-3: silu(gate) * up of the staged tile (in place over gate) during the next mainloop.
      const uint32_t et = tid - 32;
      const uint32_t gate_buf = epi_base, up_buf = epi_base + kEpiBytes;
      uint32_t phase = 0;
      for (uint32_t k = 0;; ++k) {
        const uint32_t slot = k % kRing;
        mbar_wait(ring_full + 8 * slot, (k / kRing) & 1);
        const uint32_t tile = static_cast<uint32_t>(tile_ring[slot]);
        if (tile >= total_tiles) break;
        const uint32_t mt_glob = tile / ntiles_n;
        const uint32_t nt = tile - mt_glob * ntiles_n;
        uint32_t e = 0;
        while (static_cast<uint32_t>(mt_prefix[e + 1]) <= mt_glob)
          ++e;
        const int32_t row0 = row_start[e] + static_cast<int32_t>((mt_glob - mt_prefix[e]) * kTokens);
        const int32_t row_end = row_start[e + 1];
        const bool full = row0 + static_cast<int32_t>(kTokens) <= row_end;
        const uint32_t chunks = static_cast<uint32_t>(min(row_end - row0, static_cast<int32_t>(kTokens))) * 8;
        mbar_wait(stash_full, phase);
        phase ^= 1;
        for (uint32_t c = et; c < chunks; c += 96) {
          const uint32_t r = c / 8, ch = c % 8;
          const uint32_t off = r * 128 + ((ch ^ (r % 8)) << 4);
          uint4 g, u, a;
          asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];"
                       : "=r"(g.x), "=r"(g.y), "=r"(g.z), "=r"(g.w)
                       : "r"(gate_buf + off));
          asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];"
                       : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w)
                       : "r"(up_buf + off));
          a.x = pack_bf16x2(swiglu(bf16_lo(g.x), bf16_lo(u.x)), swiglu(bf16_hi(g.x), bf16_hi(u.x)));
          a.y = pack_bf16x2(swiglu(bf16_lo(g.y), bf16_lo(u.y)), swiglu(bf16_hi(g.y), bf16_hi(u.y)));
          a.z = pack_bf16x2(swiglu(bf16_lo(g.z), bf16_lo(u.z)), swiglu(bf16_hi(g.z), bf16_hi(u.z)));
          a.w = pack_bf16x2(swiglu(bf16_lo(g.w), bf16_lo(u.w)), swiglu(bf16_hi(g.w), bf16_hi(u.w)));
          if (full) {
            asm volatile(
                "st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(gate_buf + off), "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w)
                : "memory");
          } else {
            *reinterpret_cast<uint4*>(p.out + static_cast<int64_t>(row0 + r) * p.n_out + nt * 64 + ch * 8) = a;
          }
        }
        if (full) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        named_bar_sync(4, 96);
        if (et == 0) {
          if (full) {
            tma_store_2d(&maps.o, gate_buf, static_cast<int32_t>(nt * 64), row0);
            asm volatile("cp.async.bulk.commit_group;" ::: "memory");
            asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
          }
          mbar_arrive(stash_empty);
          mbar_arrive(ring_empty + 8 * slot);
        }
      }
      if (et == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
    return;
  }

  // ---- consumers ----
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
  const uint32_t cw = wg - 1;  // weight columns [64 * cw, +64) of the tile == Marlin tile cw
  const uint32_t ltid = tid - 128 * wg;
  const uint32_t warp = ltid / 32;  // warp in the warpgroup: its 16 A rows
  const uint32_t lane = device::get_lane_id();
  const uint32_t g = lane / 4;
  // Row 16 * warp + g (+8) has its scale at byte (warp & 1) (+2) of word 2g + warp / 2 (marlin_permute_scales).
  const uint32_t b0 = warp & 1;
  const uint32_t sel = (4u << 12) | ((b0 + 2) << 8) | (4u << 4) | b0;
  const uint32_t w_off = kXBytes + cw * 512 + (4 * lane + warp) * 4;
  const uint32_t s_off = kXBytes + kWBytes + cw * 64 + (2 * g + warp / 2) * 4;
  const uint32_t epi = epi_base + cw * kEpiBytes;

  float acc[kTokens / 2];
  uint32_t frag[2][kK16][4];
  uint32_t stage = 0, phase = 0, stash_phase = 0;

  auto decode_stage = [&](uint32_t st, uint32_t(&f)[kK16][4]) {
    const uint32_t wa = sbase + st * kStageStride + w_off, sa = sbase + st * kStageStride + s_off;
    uint32_t q[kK16], sw[kK16];
    [&]<uint32_t... I>(std::integer_sequence<uint32_t, I...>) {
      ((q[I] = lds32<I * kWRowBytes>(wa)), ...);
      ((sw[I] = lds32<I * kSRowBytes>(sa)), ...);
    }(std::make_integer_sequence<uint32_t, kK16>{});
#pragma unroll
    for (uint32_t kk = 0; kk < kK16; ++kk) {
      // scale byte -> bf16(s * 2^118): bits (byte << 4) + (223 << 7), both rows at once
      decode_fragment(q[kk], prmt(sw[kk], 0u, sel) * 16u + 0x6F806F80u, f[kk]);
    }
  };

  auto mainloop = [&](auto tokens_tag) {
    constexpr uint32_t kN = decltype(tokens_tag)::value;
    mbar_wait(full_bar + 8 * stage, phase);
    decode_stage(stage, frag[0]);
    int32_t prev_stage = -1;
#pragma unroll 1
    for (uint32_t kt = 0; kt < ktiles; kt += 2) {
#pragma unroll
      for (uint32_t h = 0; h < 2; ++h) {
        const uint64_t desc0 = make_desc_sw128(sbase + stage * kStageStride);
        wgmma_fence();
#pragma unroll
        for (uint32_t kk = 0; kk < kK16; ++kk) {
          wgmma_rs<kN>(acc, frag[h][kk], desc0 + 2 * kk, (kt + h + kk) ? 1 : 0);
        }
        wgmma_commit();
        wgmma_wait<1>();  // the previous stage's wgmmas are done: release it and reuse its registers
        if (prev_stage >= 0 && lane == 0) mbar_arrive(empty_bar + 8 * prev_stage);
        prev_stage = static_cast<int32_t>(stage);
        if (++stage == kStages) stage = 0, phase ^= 1;
        if (kt + h + 1 < ktiles) {
          mbar_wait(full_bar + 8 * stage, phase);
          decode_stage(stage, frag[h ^ 1]);  // overlaps the wgmmas just issued
        }
      }
    }
    wgmma_wait<0>();
    if (lane == 0) mbar_arrive(empty_bar + 8 * prev_stage);
  };

  for (uint32_t k = 0;; ++k) {
    const uint32_t slot = k % kRing;
    mbar_wait(ring_full + 8 * slot, (k / kRing) & 1);
    const uint32_t tile = static_cast<uint32_t>(tile_ring[slot]);
    if (tile >= total_tiles) break;
    const uint32_t mt_glob = tile / ntiles_n;
    const uint32_t nt = tile - mt_glob * ntiles_n;
    uint32_t e = 0;
    while (static_cast<uint32_t>(mt_prefix[e + 1]) <= mt_glob)
      ++e;
    const int32_t row0 = row_start[e] + static_cast<int32_t>((mt_glob - mt_prefix[e]) * kTokens);
    const int32_t row_end = row_start[e + 1];
    const int32_t rows = min(row_end - row0, static_cast<int32_t>(kTokens));
    const uint32_t tokens = tile_tokens(rows);
    auto run_tile = [&](auto tokens_tag) {
      constexpr uint32_t kN = decltype(tokens_tag)::value;
      mainloop(tokens_tag);
      // Rounded as the GEMM output, then times the expert scale and rounded again (like a separate scale pass). Each
      // rounding is one paired cvt.rn.bf16x2 (the store's own conversion does the last one).
      const bool scaled = p.scale != nullptr;
      const float s = scaled ? __fmul_rn(__bfloat162float(p.scale[e]), p.scale_mult) : 1.f;
      auto value2 = [&](float a0, float a1) {
        const uint32_t v = pack_bf16x2(a0 * 256.f, a1 * 256.f);
        return scaled ? pack_bf16x2(__fmul_rn(bf16_lo(v), s), __fmul_rn(bf16_hi(v), s)) : v;
      };
      const uint32_t mat = lane / 8;
      const uint32_t chunk = 2 * warp + (mat & 1);  // 16-byte chunk (8 weight columns) of the 128-byte row
      if constexpr (kSwiGLU) {
        // Stage the scaled projections for the epilogue warps once they are done with the previous tile.
        mbar_wait(stash_empty, stash_phase ^ 1);
        stash_phase ^= 1;
      } else {
        if (ltid == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");  // previous store read it
        named_bar_sync(1 + cw, 128);
        if (ltid == 0) mbar_arrive(ring_empty + 8 * slot);  // every thread has read the tile id
      }
#pragma unroll
      for (uint32_t i = 0; i < kN / 8; i += 2) {
        const uint32_t r0 = value2(acc[4 * i + 0], acc[4 * i + 1]);
        const uint32_t r1 = value2(acc[4 * i + 2], acc[4 * i + 3]);
        const uint32_t r2 = value2(acc[4 * i + 4], acc[4 * i + 5]);
        const uint32_t r3 = value2(acc[4 * i + 6], acc[4 * i + 7]);
        const uint32_t tok = 8 * (i + mat / 2) + lane % 8;
        stmatrix_x4_trans(epi + tok * 128 + ((chunk ^ (tok % 8)) << 4), r0, r1, r2, r3);
      }
      if constexpr (kSwiGLU) {
        named_bar_sync(1 + cw, 128);
        if (ltid == 0) mbar_arrive(stash_full), mbar_arrive(ring_empty + 8 * slot);
      } else {
        // Full tiles leave by TMA, partial ones row by row (the next expert owns the rows past row_end).
        const uint32_t col0 = nt * kCols + cw * 64;
        if (row0 + static_cast<int32_t>(kTokens) <= row_end) {
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          named_bar_sync(1 + cw, 128);
          if (ltid == 0) {
            tma_store_2d(&maps.o, epi, static_cast<int32_t>(col0), row0);
            asm volatile("cp.async.bulk.commit_group;" ::: "memory");
          }
        } else {
          named_bar_sync(1 + cw, 128);
          for (uint32_t idx = ltid; idx < static_cast<uint32_t>(rows) * 8; idx += 128) {
            const uint32_t r = idx / 8, ch = idx % 8;
            uint4 v;
            asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "r"(epi + r * 128 + ((ch ^ (r % 8)) << 4)));
            *reinterpret_cast<uint4*>(p.out + static_cast<int64_t>(row0 + r) * p.n_out + col0 + ch * 8) = v;
          }
        }
      }
    };
    if (tokens == 16) {
      run_tile(std::integral_constant<uint32_t, 16>{});
    } else if (tokens == 32) {
      run_tile(std::integral_constant<uint32_t, 32>{});
    } else if (tokens == 64) {
      run_tile(std::integral_constant<uint32_t, 64>{});
    } else if (tokens == 128 || kTokens == 128) {
      run_tile(std::integral_constant<uint32_t, 128>{});
    } else if constexpr (kTokens == 256) {
      if (tokens == 192) {
        run_tile(std::integral_constant<uint32_t, 192>{});
      } else {
        run_tile(std::integral_constant<uint32_t, 256>{});
      }
    }
  }
  if (ltid == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}

namespace w4a16_grouped_gemm::details {

/// [outer, inner] BF16 tensor, 128B swizzle.
inline CUtensorMap make_map(const void* base, uint64_t inner, uint64_t outer, uint32_t box_inner, uint32_t box_outer) {
  CUtensorMap map{};
  cuuint64_t dims[2] = {inner, outer};
  cuuint64_t strides[1] = {inner * 2};
  cuuint32_t box[2] = {box_inner, box_outer};
  cuuint32_t elem_strides[2] = {1, 1};
  const CUresult status = cuTensorMapEncodeTiled(
      &map,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      2,
      const_cast<void*>(base),
      dims,
      strides,
      box,
      elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  CHECK_HOST(status == CUDA_SUCCESS) << "cuTensorMapEncodeTiled failed with " << static_cast<int>(status);
  return map;
}

/// [rows, halves, inner] view of a [rows, halves * inner] tensor.
inline CUtensorMap make_map_3d(
    CUtensorMapDataType dtype,
    uint32_t elem_bytes,
    const void* base,
    uint64_t inner,
    uint64_t halves,
    uint64_t rows,
    uint32_t box_inner,
    uint32_t box_rows) {
  CUtensorMap map{};
  cuuint64_t dims[3] = {inner, halves, rows};
  cuuint64_t strides[2] = {inner * elem_bytes, inner * halves * elem_bytes};
  cuuint32_t box[3] = {box_inner, static_cast<cuuint32_t>(halves), box_rows};
  cuuint32_t elem_strides[3] = {1, 1, 1};
  const CUresult status = cuTensorMapEncodeTiled(
      &map,
      dtype,
      3,
      const_cast<void*>(base),
      dims,
      strides,
      box,
      elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  CHECK_HOST(status == CUDA_SUCCESS) << "cuTensorMapEncodeTiled failed with " << static_cast<int>(status);
  return map;
}

}  // namespace w4a16_grouped_gemm::details

template <uint32_t kTokens, bool kSwiGLU, bool kUsePDL>
struct W4A16GroupedGemm {
  using T = w4a16_grouped_gemm::details::Tile<kTokens>;
  static constexpr auto kernel = w4a16_grouped_gemm_kernel<kTokens, kSwiGLU, kUsePDL>;

  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView qweight,
      const tvm::ffi::TensorView scales,
      const tvm::ffi::TensorView offs,
      const tvm::ffi::TensorView out,
      const tvm::ffi::Optional<tvm::ffi::TensorView> expert_scale,
      double scale_mult,
      const tvm::ffi::TensorView counter) {
    using namespace host;
    using namespace w4a16_grouped_gemm::details;
    auto M = SymbolicSize{"rows"};
    auto K = SymbolicSize{"k"};
    auto E = SymbolicSize{"num_experts"};
    auto K16 = SymbolicSize{"k_div_16"};
    auto N = SymbolicSize{"n"};
    auto N2 = SymbolicSize{"two_n"};
    auto NO = SymbolicSize{"n_out"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x);
    TensorMatcher({E, K16, N2}).with_dtype<int32_t>().with_device(device).ensure_alignment(16).verify(qweight);
    TensorMatcher({E, K16, N}).with_dtype<fp8_e4m3_t, uint8_t>().with_device(device).verify(scales);
    TensorMatcher({E}).with_dtype<int32_t>().with_device(device).verify(offs);
    TensorMatcher({2}).with_dtype<int32_t>().with_device(device).verify(counter);
    TensorMatcher({M, NO}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(out);
    const int64_t rows = M.unwrap(), k = K.unwrap(), num_experts = E.unwrap(), n = N.unwrap();
    CHECK_HOST(K16.unwrap() * 16 == k && N2.unwrap() == 2 * n) << "Marlin weights do not match K = " << k;
    CHECK_HOST(NO.unwrap() == (kSwiGLU ? n / 2 : n)) << "out has " << NO.unwrap() << " columns for N = " << n;
    if (expert_scale.has_value()) {
      TensorMatcher({E}).with_dtype<bf16_t>().with_device(device).verify(expert_scale.value());
    }
    CHECK_HOST(n % kCols == 0 && k % (2 * kBlockK) == 0)
        << "need N % 128 == 0 and K % 128 == 0, got N = " << n << ", K = " << k;
    CHECK_HOST(num_experts >= 1 && num_experts <= kMaxExperts) << "at most 64 experts, got " << num_experts;
    if (rows == 0) return;

    Maps maps;
    for (uint32_t i = 0; i < 2 + kTokens / 64; ++i) {
      const uint32_t box_rows = i < 2 ? 16 * (i + 1) : 64 * (i - 1);
      maps.x[i] = make_map(x.data_ptr(), k, rows, kBlockK, box_rows);
    }
    const uint64_t weight_rows = static_cast<uint64_t>(num_experts * (k / 16));
    constexpr uint32_t kHalves = kSwiGLU ? 2 : 1;
    const uint64_t n_out = kSwiGLU ? n / 2 : n;
    maps.w = make_map_3d(
        CU_TENSOR_MAP_DATA_TYPE_INT32,
        4,
        qweight.data_ptr(),
        2 * n / kHalves,
        kHalves,
        weight_rows,
        kCols * 2 / kHalves,
        kK16);
    maps.s = make_map_3d(
        CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, scales.data_ptr(), n / kHalves, kHalves, weight_rows, kCols / kHalves, kK16);
    maps.o = make_map(out.data_ptr(), n_out, rows, 64, kTokens);
    const Params params{
        .offs = static_cast<const int32_t*>(offs.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .scale = expert_scale.has_value() ? static_cast<const bf16_t*>(expert_scale.value().data_ptr()) : nullptr,
        .scale_mult = static_cast<float>(scale_mult),
        .num_experts = static_cast<uint32_t>(num_experts),
        .n = static_cast<uint32_t>(n),
        .n_out = static_cast<uint32_t>(n_out),
        .k = static_cast<uint32_t>(k),
        .counter = static_cast<int32_t*>(counter.data_ptr())};
    const DLDevice dev = device.unwrap();
    runtime::init_per_device(dev, [] { runtime::set_max_dynamic_smem(kernel, T::kSmem); });
    const uint32_t num_sm = runtime::get_sm_count(dev.device_id);
    LaunchKernel(num_sm, kThreads, dev, T::kSmem).enable_pdl(kUsePDL)(kernel, maps, params);
  }
};

// Route preparation: stable counting sort of the routes by local expert (count, place), then a row gather.

namespace w4a16_route::details {

inline constexpr uint32_t kThreads = 1024;  // slots per block in count and place
inline constexpr uint32_t kWarps = kThreads / 32;
inline constexpr uint32_t kMaxExperts = 64;

SGL_DEVICE int32_t route_key(const int32_t* __restrict__ ids, uint32_t s, uint32_t num_slots, int32_t num_experts) {
  const int32_t e = s < num_slots ? ids[s] : -1;
  return e >= 0 && e < num_experts ? e : -1;
}

}  // namespace w4a16_route::details

__global__ void __launch_bounds__(1024) w4a16_route_count_kernel(
    const int32_t* __restrict__ ids, int32_t* __restrict__ hist, uint32_t num_slots, int32_t num_experts) {
  using namespace w4a16_route::details;
  __shared__ int32_t count[kMaxExperts];
  if (threadIdx.x < kMaxExperts) count[threadIdx.x] = 0;
  __syncthreads();
  const int32_t key = route_key(ids, blockIdx.x * kThreads + threadIdx.x, num_slots, num_experts);
  const uint32_t peers = __match_any_sync(0xFFFFFFFFu, key);
  if (key >= 0 && device::get_lane_id() == static_cast<uint32_t>(__ffs(peers) - 1)) {
    atomicAdd(&count[key], __popc(peers));
  }
  __syncthreads();
  if (threadIdx.x < static_cast<uint32_t>(num_experts))
    hist[blockIdx.x * num_experts + threadIdx.x] = count[threadIdx.x];
}

__global__ void __launch_bounds__(1024) w4a16_route_place_kernel(
    const int32_t* __restrict__ ids,
    const int32_t* __restrict__ hist,
    int32_t* __restrict__ offs,
    int64_t* __restrict__ slot_rows,
    int32_t* __restrict__ src,
    uint32_t num_slots,
    int32_t num_experts,
    uint32_t topk) {
  using namespace w4a16_route::details;
  __shared__ int32_t before[kMaxExperts];               // rows of expert e in earlier blocks
  __shared__ int32_t total[kMaxExperts];                // rows of expert e
  __shared__ int32_t warp_before[kWarps][kMaxExperts];  // rows of expert e in earlier warps of this block
  const uint32_t warp = threadIdx.x / 32, lane = device::get_lane_id();
  for (int32_t e = warp; e < num_experts; e += kWarps) {
    int32_t all = 0, earlier = 0;
    for (uint32_t b = lane; b < gridDim.x; b += 32) {
      const int32_t c = hist[b * num_experts + e];
      all += c;
      earlier += b < blockIdx.x ? c : 0;
    }
    for (uint32_t d = 16; d > 0; d /= 2) {
      all += __shfl_xor_sync(0xFFFFFFFFu, all, d);
      earlier += __shfl_xor_sync(0xFFFFFFFFu, earlier, d);
    }
    if (lane == 0) total[e] = all, before[e] = earlier;
  }
  for (uint32_t i = threadIdx.x; i < kWarps * kMaxExperts; i += kThreads)
    (&warp_before[0][0])[i] = 0;
  __syncthreads();
  if (threadIdx.x == 0) {
    int32_t start = 0;
    for (int32_t e = 0; e < num_experts; ++e) {
      before[e] += start;
      start += total[e];
      if (blockIdx.x == 0) offs[e] = start;
    }
  }
  const uint32_t s = blockIdx.x * kThreads + threadIdx.x;
  const int32_t key = route_key(ids, s, num_slots, num_experts);
  const uint32_t peers = __match_any_sync(0xFFFFFFFFu, key);
  const int32_t rank = __popc(peers & ((1u << lane) - 1));  // same-expert slots before this one in the warp
  if (key >= 0 && rank == 0) warp_before[warp][key] = __popc(peers);
  __syncthreads();
  if (threadIdx.x < static_cast<uint32_t>(num_experts)) {
    int32_t run = 0;
    for (uint32_t w = 0; w < kWarps; ++w) {
      const int32_t c = warp_before[w][threadIdx.x];
      warp_before[w][threadIdx.x] = run;
      run += c;
    }
  }
  __syncthreads();
  if (s < num_slots) {
    const int32_t row = key >= 0 ? before[key] + warp_before[warp][key] + rank : -1;
    slot_rows[s] = row;
    if (row >= 0) src[row] = static_cast<int32_t>(s / topk);
  }
}

__global__ void __launch_bounds__(256) w4a16_route_gather_kernel(
    const bf16_t* __restrict__ x,
    const int32_t* __restrict__ src,
    const int32_t* __restrict__ offs,
    bf16_t* __restrict__ routed,
    int32_t num_experts,
    uint32_t row_chunks) {  // 16-byte chunks per row
  const int32_t rows = offs[num_experts - 1];
  const uint32_t lane = device::get_lane_id();
  const uint32_t nwarps = gridDim.x * (blockDim.x / 32);
  for (int32_t r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; r < rows; r += nwarps) {
    const uint4* from = reinterpret_cast<const uint4*>(x) + static_cast<int64_t>(src[r]) * row_chunks;
    uint4* to = reinterpret_cast<uint4*>(routed) + static_cast<int64_t>(r) * row_chunks;
#pragma unroll 4
    for (uint32_t c = lane; c < row_chunks; c += 32)
      to[c] = from[c];
  }
}

struct W4A16Route {
  static void count(const tvm::ffi::TensorView ids, const tvm::ffi::TensorView hist) {
    using namespace host;
    auto S = SymbolicSize{"num_slots"};
    auto B = SymbolicSize{"num_blocks"};
    auto E = SymbolicSize{"num_experts"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({S}).with_dtype<int32_t>().with_device(device).verify(ids);
    TensorMatcher({B, E}).with_dtype<int32_t>().with_device(device).verify(hist);
    CHECK_HOST(B.unwrap() == div_ceil(S.unwrap(), int64_t{1024}) && E.unwrap() <= 64) << "bad route histogram shape";
    if (S.unwrap() == 0) return;
    LaunchKernel(static_cast<uint32_t>(B.unwrap()), 1024, device.unwrap())(
        w4a16_route_count_kernel,
        static_cast<const int32_t*>(ids.data_ptr()),
        static_cast<int32_t*>(hist.data_ptr()),
        static_cast<uint32_t>(S.unwrap()),
        static_cast<int32_t>(E.unwrap()));
  }

  static void place(
      const tvm::ffi::TensorView ids,
      const tvm::ffi::TensorView hist,
      const tvm::ffi::TensorView offs,
      const tvm::ffi::TensorView slot_rows,
      const tvm::ffi::TensorView src,
      int64_t topk) {
    using namespace host;
    auto S = SymbolicSize{"num_slots"};
    auto B = SymbolicSize{"num_blocks"};
    auto E = SymbolicSize{"num_experts"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({S}).with_dtype<int32_t>().with_device(device).verify(ids).verify(src);
    TensorMatcher({S}).with_dtype<int64_t>().with_device(device).verify(slot_rows);
    TensorMatcher({B, E}).with_dtype<int32_t>().with_device(device).verify(hist);
    TensorMatcher({E}).with_dtype<int32_t>().with_device(device).verify(offs);
    CHECK_HOST(B.unwrap() == div_ceil(S.unwrap(), int64_t{1024}) && topk >= 1) << "bad route shapes";
    if (S.unwrap() == 0) return;
    LaunchKernel(static_cast<uint32_t>(B.unwrap()), 1024, device.unwrap())(
        w4a16_route_place_kernel,
        static_cast<const int32_t*>(ids.data_ptr()),
        static_cast<const int32_t*>(hist.data_ptr()),
        static_cast<int32_t*>(offs.data_ptr()),
        static_cast<int64_t*>(slot_rows.data_ptr()),
        static_cast<int32_t*>(src.data_ptr()),
        static_cast<uint32_t>(S.unwrap()),
        static_cast<int32_t>(E.unwrap()),
        static_cast<uint32_t>(topk));
  }

  static void gather(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView src,
      const tvm::ffi::TensorView offs,
      const tvm::ffi::TensorView routed) {
    using namespace host;
    auto T = SymbolicSize{"tokens"};
    auto H = SymbolicSize{"hidden"};
    auto R = SymbolicSize{"rows"};
    auto S = SymbolicSize{"num_slots"};
    auto E = SymbolicSize{"num_experts"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({T, H}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x);
    TensorMatcher({R, H}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(routed);
    TensorMatcher({S}).with_dtype<int32_t>().with_device(device).verify(src);
    TensorMatcher({E}).with_dtype<int32_t>().with_device(device).verify(offs);
    CHECK_HOST(H.unwrap() % 8 == 0 && R.unwrap() <= S.unwrap()) << "bad gather shapes";
    if (R.unwrap() == 0) return;
    const DLDevice dev = device.unwrap();
    const uint32_t blocks = 4 * runtime::get_sm_count(dev.device_id);
    LaunchKernel(blocks, 256, dev)(
        w4a16_route_gather_kernel,
        static_cast<const bf16_t*>(x.data_ptr()),
        static_cast<const int32_t*>(src.data_ptr()),
        static_cast<const int32_t*>(offs.data_ptr()),
        static_cast<bf16_t*>(routed.data_ptr()),
        static_cast<int32_t>(E.unwrap()),
        static_cast<uint32_t>(H.unwrap() / 8));
  }
};

}  // namespace sglang
