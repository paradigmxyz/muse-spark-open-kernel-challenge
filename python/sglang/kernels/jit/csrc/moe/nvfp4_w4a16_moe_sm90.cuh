
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/gemm/wgmma.cuh>

#include <tvm/ffi/container/tensor.h>

#include <array>
#include <cstdint>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <type_traits>

namespace sglang {
namespace device::nvfp4_moe {
inline constexpr int kChunkRows = 64;
inline constexpr int kChunkBytes = 512;
inline constexpr int kSlabRows = 4 * kChunkRows;
inline constexpr int kStageK = 64;
inline constexpr int kStepsPerStage = kStageK / 16;
inline constexpr int kStageWeightBytes = kStepsPerStage * 4 * kChunkBytes;
inline constexpr int kStageScaleBytes = kStepsPerStage * kSlabRows;
inline constexpr int kScaleSlotBytes = 2 * kStageScaleBytes;
inline constexpr int kTile = 128;
inline constexpr int kWidthStep = 16;
inline constexpr int kWidths = kTile / kWidthStep;
inline constexpr int kConsumerWarpGroups = 2;
inline constexpr int kTilesPerWarpGroup = 4 / kConsumerWarpGroups;
inline constexpr int kConsumerThreads = 128 * kConsumerWarpGroups;
inline constexpr int kAccRegs = kTilesPerWarpGroup * kTile / 2;
inline constexpr int kStages = 4;
inline constexpr int kEpiStride = kSlabRows + 8;
inline constexpr int kMaxSplits = 8;

SGL_DEVICE void tma_load_2d(void* dst, const CUtensorMap* map, int32_t x, int32_t y, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::
          "r"(ptx::to_shared(dst)),
      "l"(map),
      "r"(x),
      "r"(y),
      "r"(ptx::to_shared(bar))
      : "memory");
}

SGL_DEVICE void tma_load_3d(void* dst, const CUtensorMap* map, int32_t x, int32_t y, int32_t z, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], "
      "[%5];" ::"r"(ptx::to_shared(dst)),
      "l"(map),
      "r"(x),
      "r"(y),
      "r"(z),
      "r"(ptx::to_shared(bar))
      : "memory");
}

SGL_DEVICE void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;" ::"r"(ptx::to_shared(bar)), "r"(bytes)
               : "memory");
}

SGL_DEVICE void named_barrier_sync(uint32_t id, uint32_t num_threads) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(num_threads) : "memory");
}

SGL_DEVICE uint64_t make_smem_desc_sw128(uint32_t addr) {
  return static_cast<uint64_t>((addr >> 4) & 0x3FFF) | (uint64_t{1} << 16) | (uint64_t{1024 >> 4} << 32) |
         (uint64_t{1} << 62);
}

SGL_DEVICE void fence_operand(uint32_t& reg) {
  asm volatile("" : "+r"(reg)::"memory");
}

SGL_DEVICE void fence_operand(float& reg) {
  asm volatile("" : "+f"(reg)::"memory");
}

struct GemmParams {
  const void* __restrict__ global_scale;
  const int32_t* __restrict__ sorted_ids;
  const int32_t* __restrict__ expert_ids;
  const int32_t* __restrict__ num_tokens_post_padded;
  bf16_t* __restrict__ out;
  float* __restrict__ partials;
  int32_t* __restrict__ counters;
  int32_t n;
  int32_t k;
  int32_t num_routes;
  int32_t unit_group;
};

struct GemmMaps {
  CUtensorMap x[kWidths];
  CUtensorMap w;
  CUtensorMap s;
};

template <int kT = kTile>
struct alignas(1024) GemmSmem {
  static constexpr int kRows = kT;
  uint8_t x[kStages][kT * 128];
  uint8_t w[kStages][kStageWeightBytes];
  uint8_t s[kStages][kScaleSlotBytes];
  bf16_t epi[kT][kEpiStride];
  uint64_t full[kStages];
  uint64_t empty[kStages];
  int32_t width[kStages];
  int32_t is_last;
  uint32_t zero;
};

struct Schedule {
  int32_t blocks;
  int32_t slabs;
  int32_t splits;
  int32_t items;
  int32_t stages_per_item;
  int32_t group;

  SGL_DEVICE Schedule(const GemmParams& p, int32_t grid, int32_t tile = kTile) {
    blocks = p.num_tokens_post_padded[0] / tile;
    slabs = p.n / kSlabRows;
    const int32_t units = blocks * slabs;
    const int32_t k_stages = p.k / kStageK;
    splits = 1;
    while (tile == kTile && units > 0 && splits * 2 <= kMaxSplits && units * splits * 2 <= grid &&
           k_stages % (splits * 2) == 0) {
      splits *= 2;
    }
    items = units * splits;
    stages_per_item = k_stages / splits;
    group = p.unit_group > 0 && p.unit_group < blocks ? p.unit_group : blocks;
  }

  SGL_DEVICE int32_t unit(int32_t item) const {
    return item / splits;
  }
  SGL_DEVICE int32_t split(int32_t item) const {
    return item % splits;
  }
  SGL_DEVICE int2 block_slab(int32_t item) const {
    const int32_t u = unit(item), g = u / (group * slabs), b0 = g * group;
    const int32_t size = min(group, blocks - b0), r = u - g * group * slabs;
    return {b0 + r % size, r / size};
  }
  SGL_DEVICE int32_t block(int32_t item) const {
    return block_slab(item).x;
  }
  SGL_DEVICE int32_t slab(int32_t item) const {
    return block_slab(item).y;
  }
};

SGL_DEVICE int4 load_block_ids(const GemmParams& p, int32_t block, int lane) {
  return *reinterpret_cast<const int4*>(p.sorted_ids + block * kTile + lane * 4);
}

SGL_DEVICE int block_width(const GemmParams& p, int4 ids, int lane) {
  const int32_t v[4] = {ids.x, ids.y, ids.z, ids.w};
  int end = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (v[i] < p.num_routes) end = lane * 4 + i + 1;
  }
  end = __reduce_max_sync(0xffffffffu, end);
  return end <= kWidthStep ? kWidthStep : (end + kWidthStep - 1) / kWidthStep * kWidthStep;
}

template <bool kSwiGLU, typename Smem>
SGL_DEVICE void issue_weights(
    const GemmParams& p, const GemmMaps& maps, Smem& smem, int slot, int32_t expert, int32_t slab, int32_t ks) {
  mbar_expect_tx(&smem.full[slot], kStageWeightBytes + kScaleSlotBytes);
  if constexpr (kSwiGLU) {
    tma_load_3d(smem.w[slot], &maps.w, ks * (kChunkBytes / 8), 8 * slab, 2 * expert, &smem.full[slot]);
    tma_load_3d(smem.s[slot], &maps.s, ks / 2 * 128, 8 * slab, 2 * expert, &smem.full[slot]);
  } else {
    const int32_t row_block = expert * (p.n / 16) + 16 * slab;
    tma_load_2d(smem.w[slot], &maps.w, ks * (kChunkBytes / 8), row_block, &smem.full[slot]);
    tma_load_2d(smem.s[slot], &maps.s, ks / 2 * 128, row_block, &smem.full[slot]);
  }
}

template <typename Smem>
SGL_DEVICE void issue_x(const GemmMaps& maps, Smem& smem, int slot, int32_t block, int32_t ks, int width) {
  smem.width[slot] = width;
  ptx::mbar_arrive_expect_tx(&smem.full[slot], width * 128);
  constexpr int kT = Smem::kRows;
  tma_load_2d(
      smem.x[slot], &maps.x[kT == kTile ? width / kWidthStep - 1 : 0], ks * kStageK, block * kT, &smem.full[slot]);
}

template <bool kSwiGLU, bool kVariableWidth, bool kUsePDL, typename Smem>
SGL_DEVICE void producer_loop(const GemmParams& p, const GemmMaps& maps, Smem& smem) {
  const int lane = threadIdx.x % 32;
  const Schedule sched(p, gridDim.x, Smem::kRows);
  int prefilled = 0;
  if (lane == 0) {
    for (int32_t item = blockIdx.x; item < sched.items && prefilled < kStages; item += gridDim.x) {
      const int32_t expert = p.expert_ids[sched.block(item)];
      if (expert < 0) continue;
      const int32_t ks0 = sched.split(item) * sched.stages_per_item, slab = sched.slab(item);
      for (int32_t s = 0; s < sched.stages_per_item && prefilled < kStages; ++s, ++prefilled) {
        issue_weights<kSwiGLU>(p, maps, smem, prefilled, expert, slab, ks0 + s);
      }
    }
  }
  PDLWaitPrimary<kUsePDL>();
  int q = 0;
  int4 ids{};
  if constexpr (kVariableWidth) {
    if (blockIdx.x < sched.items) ids = load_block_ids(p, sched.block(blockIdx.x), lane);
  }
  for (int32_t item = blockIdx.x; item < sched.items; item += gridDim.x) {
    int width = Smem::kRows;
    if constexpr (kVariableWidth) {
      width = block_width(p, ids, lane);
      if (item + gridDim.x < sched.items) ids = load_block_ids(p, sched.block(item + gridDim.x), lane);
    }
    const int2 bs = sched.block_slab(item);
    const int32_t expert = p.expert_ids[bs.x];
    if (expert < 0) continue;
    if (lane == 0) {
      const int32_t ks0 = sched.split(item) * sched.stages_per_item;
      for (int32_t s = 0; s < sched.stages_per_item; ++s) {
        const int stage = q + s;
        const int slot = stage % kStages;
        if (stage >= prefilled) {
          ptx::mbar_wait_parity(&smem.empty[slot], ((stage / kStages) & 1) ^ 1);
          issue_weights<kSwiGLU>(p, maps, smem, slot, expert, bs.y, ks0 + s);
        }
        issue_x(maps, smem, slot, bs.x, ks0 + s, width);
      }
    }
    q += sched.stages_per_item;
    __syncwarp();
  }
  if (lane == 0) PDLTriggerSecondary<kUsePDL>();
}

struct RepackedStage {
  uint4 codes[kTilesPerWarpGroup];
  uint2 scales[kTilesPerWarpGroup];
};

SGL_DEVICE RepackedStage
load_repacked_stage(const uint8_t* w_stage, const uint8_t* s_stage, int odd_stage, int warp, int lane, int wg) {
  RepackedStage st;
#pragma unroll
  for (int jj = 0; jj < kTilesPerWarpGroup; ++jj) {
    const int row_block = 4 * warp + kTilesPerWarpGroup * wg + jj;
    st.codes[jj] = *reinterpret_cast<const uint4*>(w_stage + row_block * kChunkBytes + lane * 16);
    st.scales[jj] = *reinterpret_cast<const uint2*>(s_stage + row_block * 128 + (lane / 4) * 16 + odd_stage * 8);
  }
  return st;
}

SGL_DEVICE uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

SGL_DEVICE void decode_repacked(uint32_t q, uint32_t sw, int step, uint32_t (&a)[4]) {
  const uint32_t t = __byte_perm(sw, 0u, (step & 1) ? 0x4341u : 0x4240u);
  const uint32_t scale = (t << 4) + 0x70007000u;
  const uint32_t sl = __byte_perm(scale, 0u, 0x1010u);
  const uint32_t sh = __byte_perm(scale, 0u, 0x3232u);
  a[0] = bf16x2_mul(q & 0x81C081C0u, sl);
  a[1] = bf16x2_mul((q << 6) & 0x81C081C0u, sh);
  a[2] = bf16x2_mul(__funnelshift_l(q, q, 28) & 0x81C081C0u, sl);
  a[3] = bf16x2_mul(((q << 2) & 0x80C080C0u) | ((q >> 6) & 0x01000100u), sh);
}

SGL_DEVICE void decode_step_repacked(const RepackedStage& st, int step, uint32_t (&a)[kTilesPerWarpGroup][4]) {
#pragma unroll
  for (int jj = 0; jj < kTilesPerWarpGroup; ++jj) {
    const uint32_t words[4] = {st.codes[jj].x, st.codes[jj].y, st.codes[jj].z, st.codes[jj].w};
    decode_repacked(words[step], step < 2 ? st.scales[jj].x : st.scales[jj].y, step, a[jj]);
  }
}

SGL_DEVICE void decode_step_repacked_from_smem(
    const uint8_t* w_stage,
    const uint8_t* s_stage,
    int odd_stage,
    int warp,
    int lane,
    int wg,
    int step,
    uint32_t (&a)[kTilesPerWarpGroup][4]) {
#pragma unroll
  for (int jj = 0; jj < kTilesPerWarpGroup; ++jj) {
    const int row_block = 4 * warp + kTilesPerWarpGroup * wg + jj;
    const uint8_t* s_lane = s_stage + row_block * 128 + (lane / 4) * 16 + odd_stage * 8;
    decode_repacked(
        *reinterpret_cast<const uint32_t*>(w_stage + row_block * kChunkBytes + lane * 16 + step * 4),
        *reinterpret_cast<const uint32_t*>(s_lane + (step / 2) * 4),
        step,
        a[jj]);
  }
}

SGL_DEVICE bf16_t load_global_scale(const GemmParams& p, int32_t expert) {
  return __float2bfloat16_rn(static_cast<const float*>(p.global_scale)[expert] * 0x1p20f);
}

template <typename Smem>
SGL_DEVICE bool reduce_splits(
    const GemmParams& p,
    const Schedule& sched,
    Smem& smem,
    int32_t item,
    int ctid,
    float (&acc)[kTilesPerWarpGroup][kTile / 2]) {
  const auto partial = [&](int32_t slot) {
    return p.partials + (static_cast<int64_t>(slot) * kConsumerThreads + ctid) * kAccRegs;
  };
  float* own = partial(item);
#pragma unroll
  for (int jj = 0; jj < kTilesPerWarpGroup; ++jj) {
#pragma unroll
    for (int i = 0; i < kTile / 2; i += 4) {
      __stcg(
          reinterpret_cast<float4*>(own + jj * kTile / 2 + i),
          make_float4(acc[jj][i], acc[jj][i + 1], acc[jj][i + 2], acc[jj][i + 3]));
    }
  }
  __threadfence();
  named_barrier_sync(1, kConsumerThreads);
  const int32_t unit = sched.unit(item);
  if (ctid == 0) {
    const int prev = atomicAdd(p.counters + unit, 1);
    smem.is_last = prev == sched.splits - 1;
    if (smem.is_last) p.counters[unit] = 0;
  }
  named_barrier_sync(1, kConsumerThreads);
  if (!smem.is_last) return false;
  __threadfence();
  const float* first = partial(unit * sched.splits);
#pragma unroll
  for (int jj = 0; jj < kTilesPerWarpGroup; ++jj) {
#pragma unroll
    for (int i = 0; i < kTile / 2; i += 4) {
      const float4 v = __ldcg(reinterpret_cast<const float4*>(first + jj * kTile / 2 + i));
      acc[jj][i] = v.x, acc[jj][i + 1] = v.y, acc[jj][i + 2] = v.z, acc[jj][i + 3] = v.w;
    }
  }
  for (int32_t sp = 1; sp < sched.splits; ++sp) {
    const float* part = partial(unit * sched.splits + sp);
#pragma unroll
    for (int jj = 0; jj < kTilesPerWarpGroup; ++jj) {
#pragma unroll
      for (int i = 0; i < kTile / 2; i += 4) {
        const float4 v = __ldcg(reinterpret_cast<const float4*>(part + jj * kTile / 2 + i));
        acc[jj][i] += v.x, acc[jj][i + 1] += v.y, acc[jj][i + 2] += v.z, acc[jj][i + 3] += v.w;
      }
    }
  }
  return true;
}

SGL_DEVICE bf16_t swiglu_like_stock(bf16_t gate, bf16_t up) {
  const float g = __bfloat162float(gate);
  float t;
  asm("mul.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g));
  asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(t));
  asm("add.ftz.f32 %0, %0, 0f3F800000;" : "+f"(t));
  asm("div.approx.ftz.f32 %0, %1, %0;" : "+f"(t) : "f"(g));
  asm("mul.ftz.f32 %0, %1, %0;" : "+f"(t) : "f"(__bfloat162float(up)));
  return __float2bfloat16_rn(t);
}

template <int kN, int kRegs, typename Smem>
SGL_DEVICE void store_acc_matrices(
    Smem& smem, int warp, int wg, int lane, bf16_t global_scale, const float (&acc)[kTilesPerWarpGroup][kRegs]) {
  const int matrix = lane / 8;
  const auto load_zero = [&] {
    uint32_t z;
    asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(z) : "r"(ptx::to_shared(&smem.zero)) : "memory");
    return z;
  };
  uint32_t after = load_zero();
#pragma unroll
  for (int jj = 0; jj < kTilesPerWarpGroup; ++jj) {
    const int row = kChunkRows * warp + 16 * (kTilesPerWarpGroup * wg + jj) + 8 * (matrix % 2);
    const uint32_t base = ptx::to_shared(&smem.epi[8 * (matrix / 2) + lane % 8][row]);
    const auto value = [&](int c) {
      return __hmul(__float2bfloat16_rn(__uint_as_float(__float_as_uint(acc[jj][c]) | after)), global_scale);
    };
#pragma unroll
    for (int i = 0; i < kN / 8; i += 2) {
      uint32_t r[4];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const int c = 4 * (i + m / 2) + 2 * (m % 2);
        const nv_bfloat162 v = __halves2bfloat162(value(c), value(c + 1));
        r[m] = *reinterpret_cast<const uint32_t*>(&v);
      }
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(
                       base + i * 8 * kEpiStride * static_cast<uint32_t>(sizeof(bf16_t))),
                   "r"(r[0]),
                   "r"(r[1]),
                   "r"(r[2]),
                   "r"(r[3])
                   : "memory");
      after = load_zero();
    }
  }
}

template <int kN, bool kRouteLayout, bool kSwiGLU, typename Smem>
SGL_DEVICE void store_unit(
    const GemmParams& p,
    Smem& smem,
    int32_t block,
    int32_t slab,
    bf16_t global_scale,
    int ctid,
    const float (&acc)[kTilesPerWarpGroup][Smem::kRows / 2]) {
  const int wg = ctid / 128;
  const int warp = (ctid / 32) % 4;
  const int lane = ctid % 32;
  const auto row_of = [&](int chunk, int jj, int r) {
    return kChunkRows * chunk + 16 * (wg * kTilesPerWarpGroup + jj) + lane / 4 + 8 * ((r >> 1) & 1);
  };
  const auto col_of = [&](int r) { return 8 * (r >> 2) + 2 * (lane & 3) + (r & 1); };
  const auto rounded = [&](float v) { return __hmul(__float2bfloat16_rn(v), global_scale); };
  named_barrier_sync(1, kConsumerThreads);
  if constexpr (Smem::kRows > kTile) {
    store_acc_matrices<kN>(smem, warp, wg, lane, global_scale, acc);
  } else {
#pragma unroll
    for (int jj = 0; jj < kTilesPerWarpGroup; ++jj) {
#pragma unroll
      for (int r = 0; r < kN / 2; ++r) {
        smem.epi[col_of(r)][row_of(warp, jj, r)] = rounded(acc[jj][r]);
      }
    }
  }
  named_barrier_sync(1, kConsumerThreads);
  constexpr int kOutRows = kSwiGLU ? kSlabRows / 2 : kSlabRows;
  constexpr int kPieces = kOutRows * 2 / 16;
  const int64_t out_n = kSwiGLU ? p.n / 2 : p.n;
  for (int idx = ctid; idx < kN * kPieces; idx += kConsumerThreads) {
    const int col = idx / kPieces;
    const int piece = idx % kPieces;
    const int32_t pos = block * Smem::kRows + col;
    const int32_t route = p.sorted_ids[pos];
    if (route >= p.num_routes) continue;
    const int64_t row = kRouteLayout ? route : pos;
    int4 v = *reinterpret_cast<const int4*>(&smem.epi[col][piece * 8]);
    if constexpr (kSwiGLU) {
      const int4 u = *reinterpret_cast<const int4*>(&smem.epi[col][kOutRows + piece * 8]);
      bf16_t* gate = reinterpret_cast<bf16_t*>(&v);
      const bf16_t* up = reinterpret_cast<const bf16_t*>(&u);
#pragma unroll
      for (int i = 0; i < 8; ++i)
        gate[i] = swiglu_like_stock(gate[i], up[i]);
    }
    *reinterpret_cast<int4*>(p.out + row * out_n + slab * kOutRows + piece * 8) = v;
  }
}

template <int kN, bool kRouteLayout, bool kSwiGLU, typename Smem>
SGL_DEVICE void
consume_unit(const GemmParams& p, const Schedule& sched, Smem& smem, int32_t item, bf16_t global_scale, int& q) {
  constexpr int kT = Smem::kRows;
  const int ctid = threadIdx.x;
  const int wg = ctid / 128;
  const int warp = (ctid / 32) % 4;
  const int lane = ctid % 32;
  const int32_t ks0 = sched.split(item) * sched.stages_per_item;
  float acc[kTilesPerWarpGroup][kT / 2];
  uint32_t a[2][kTilesPerWarpGroup][4];
  for (int32_t s = 0; s < sched.stages_per_item; ++s, ++q) {
    const int slot = q % kStages;
    ptx::mbar_wait_parity(&smem.full[slot], (q / kStages) & 1);
    const uint32_t x_addr = ptx::to_shared(smem.x[slot]);
    RepackedStage stage;
    if constexpr (kT == kTile) stage = load_repacked_stage(smem.w[slot], smem.s[slot], (ks0 + s) & 1, warp, lane, wg);
#pragma unroll
    for (int step = 0; step < kStepsPerStage; ++step) {
      const int buf = step & 1;
      if constexpr (kT == kTile) {
        decode_step_repacked(stage, step, a[buf]);
      } else {
        decode_step_repacked_from_smem(smem.w[slot], smem.s[slot], (ks0 + s) & 1, warp, lane, wg, step, a[buf]);
      }
      wgmma::fence();
      const uint64_t desc = make_smem_desc_sw128(x_addr + step * 32);
      const int scale_d = (s > 0 || step > 0) ? 1 : 0;
#pragma unroll
      for (int jj = 0; jj < kTilesPerWarpGroup; ++jj) {
        wgmma::mma_bf16_rs<kN>(acc[jj], a[buf][jj], desc, scale_d);
      }
      wgmma::commit();
      wgmma::wait<1>();
#pragma unroll
      for (int jj = 0; jj < kTilesPerWarpGroup; ++jj) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          fence_operand(a[buf ^ 1][jj][i]);
        }
      }
      if (step == 0 && s > 0 && lane == 0) ptx::mbar_arrive(&smem.empty[(q - 1) % kStages]);
    }
  }
  wgmma::wait<0>();
#pragma unroll
  for (int jj = 0; jj < kTilesPerWarpGroup; ++jj) {
#pragma unroll
    for (int i = 0; i < kT / 2; ++i) {
      fence_operand(acc[jj][i]);
    }
  }
  if (lane == 0) ptx::mbar_arrive(&smem.empty[(q - 1) % kStages]);
  if constexpr (kT == kTile) {
    if (sched.splits > 1 && !reduce_splits(p, sched, smem, item, ctid, acc)) return;
  }
  const int2 bs = sched.block_slab(item);
  store_unit<kN, kRouteLayout, kSwiGLU>(p, smem, bs.x, bs.y, global_scale, ctid, acc);
}

template <int kN = kWidthStep, typename F>
SGL_DEVICE void with_width(int width, F&& f) {
  if constexpr (kN == kTile) {
    f(std::integral_constant<int, kN>{});
  } else if (width <= kN) {
    f(std::integral_constant<int, kN>{});
  } else {
    with_width<kN + kWidthStep>(width, f);
  }
}

template <bool kRouteLayout, bool kSwiGLU, bool kVariableWidth, typename Smem>
SGL_DEVICE void consumer_loop(const GemmParams& p, Smem& smem) {
  const Schedule sched(p, gridDim.x, Smem::kRows);
  int q = 0;
  for (int32_t item = blockIdx.x; item < sched.items; item += gridDim.x) {
    const int32_t expert = p.expert_ids[sched.block(item)];
    if (expert < 0) continue;
    const bf16_t global_scale = load_global_scale(p, expert);
    const int first = q % kStages;
    ptx::mbar_wait_parity(&smem.full[first], (q / kStages) & 1);
    const auto consume = [&](auto n) {
      consume_unit<decltype(n)::value, kRouteLayout, kSwiGLU>(p, sched, smem, item, global_scale, q);
    };
    if constexpr (kVariableWidth) {
      with_width(smem.width[first], consume);
    } else {
      consume(std::integral_constant<int, Smem::kRows>{});
    }
  }
}

inline constexpr int kProducerRegs = 40;
inline constexpr int kLaunchRegs = 65536 / (kConsumerThreads + 128) / 8 * 8;
inline constexpr int kConsumerRegs = (65536 - 128 * kProducerRegs) / kConsumerThreads / 8 * 8;
static_assert(128 * kProducerRegs + kConsumerThreads * kConsumerRegs <= (kConsumerThreads + 128) * kLaunchRegs);

template <bool kRouteLayout, bool kSwiGLU, bool kVariableWidth, bool kUsePDL, int kT>
__global__ void __launch_bounds__(kConsumerThreads + 128, 1)
    nvfp4_moe_gemm_kernel(const __grid_constant__ GemmParams params, const __grid_constant__ GemmMaps maps) {
#if SGL_ARCH_HOPPER_OR_GREATER
  extern __shared__ uint8_t smem_raw[];
  auto& smem = *reinterpret_cast<GemmSmem<kT>*>(smem_raw + (1024 - ptx::to_shared(smem_raw) % 1024) % 1024);
  if (threadIdx.x == 0) {
    for (int s = 0; s < kStages; ++s) {
      ptx::mbar_init(&smem.full[s], 1);
      ptx::mbar_init(&smem.empty[s], kConsumerThreads / 32);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if constexpr (kT > kTile) smem.zero = 0;
  }
  __syncthreads();
  if (threadIdx.x >= kConsumerThreads) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kProducerRegs));
    if (threadIdx.x < kConsumerThreads + 32) producer_loop<kSwiGLU, kVariableWidth, kUsePDL>(params, maps, smem);
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kConsumerRegs));
    PDLWaitPrimary<kUsePDL>();
    consumer_loop<kRouteLayout, kSwiGLU, kVariableWidth>(params, smem);
  }
#endif
}

template <bool kUsePDL>
__global__ void nvfp4_moe_gather_kernel(
    const bf16_t* __restrict__ x,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    bf16_t* __restrict__ out,
    int64_t x_stride,
    int32_t k,
    int32_t top_k,
    int32_t num_routes) {
  PDLWaitPrimary<kUsePDL>();
  PDLTriggerSecondary<kUsePDL>();
  const int32_t rows = num_tokens_post_padded[0];
  const int32_t vecs = k / 8;
  for (int32_t pos = blockIdx.x; pos < rows; pos += gridDim.x) {
    const int32_t route = sorted_ids[pos];
    const int4* src = reinterpret_cast<const int4*>(x + (route / top_k) * x_stride);
    int4* dst = reinterpret_cast<int4*>(out + static_cast<int64_t>(pos) * k);
    for (int32_t v = threadIdx.x; v < vecs; v += blockDim.x) {
      dst[v] = route < num_routes ? src[v] : make_int4(0, 0, 0, 0);
    }
  }
}

}  // namespace device::nvfp4_moe

namespace host::nvfp4_moe {
inline auto encode_tiled_fn() -> PFN_cuTensorMapEncodeTiled_v12000 {
  static const auto fn = [] {
    void* sym = nullptr;
    cudaDriverEntryPointQueryResult status;
    RuntimeDeviceCheck(
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &status));
    RuntimeCheck(status == cudaDriverEntryPointSuccess && sym != nullptr, "cuTensorMapEncodeTiled unavailable");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(sym);
  }();
  return fn;
}

template <int kRank>
inline CUtensorMap make_map(
    const void* base,
    CUtensorMapDataType dtype,
    std::array<cuuint64_t, kRank> dims,
    std::array<cuuint64_t, kRank - 1> strides,
    std::array<cuuint32_t, kRank> box,
    CUtensorMapSwizzle swizzle) {
  CUtensorMap map;
  std::array<cuuint32_t, kRank> estride;
  estride.fill(1);
  const CUresult res = encode_tiled_fn()(
      &map,
      dtype,
      kRank,
      const_cast<void*>(base),
      dims.data(),
      strides.data(),
      box.data(),
      estride.data(),
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      swizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  RuntimeCheck(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(res));
  return map;
}

}  // namespace host::nvfp4_moe

namespace host::nvfp4_moe {
template <bool kSwiGLU>
inline void make_weight_maps(
    device::nvfp4_moe::GemmMaps& maps, const void* w, const void* scales, int64_t num_experts, int64_t n, int64_t k) {
  const auto e = static_cast<cuuint64_t>(num_experts);
  const auto un = static_cast<cuuint64_t>(n);
  const auto uk = static_cast<cuuint64_t>(k);
  constexpr auto kU64 = CU_TENSOR_MAP_DATA_TYPE_UINT64;
  constexpr auto kU8 = CU_TENSOR_MAP_DATA_TYPE_UINT8;
  constexpr auto kPlain = CU_TENSOR_MAP_SWIZZLE_NONE;
  if constexpr (kSwiGLU) {
    maps.w = make_map<3>(w, kU64, {uk, un / 32, 2 * e}, {uk * 8, un / 32 * uk * 8}, {64, 8, 2}, kPlain);
    maps.s = make_map<3>(scales, kU8, {uk, un / 32, 2 * e}, {uk, un / 32 * uk}, {128, 8, 2}, kPlain);
  } else {
    maps.w = make_map<2>(w, kU64, {uk, un / 16 * e}, {uk * 8}, {64, 16}, kPlain);
    maps.s = make_map<2>(scales, kU8, {uk, un / 16 * e}, {uk}, {128, 16}, kPlain);
  }
}

}  // namespace host::nvfp4_moe

template <bool kRouteLayout, bool kSwiGLU, bool kVariableWidth, bool kUsePDL, int kT = device::nvfp4_moe::kTile>
struct Nvfp4MoeGemmSm90 {
  static constexpr int kThreads = device::nvfp4_moe::kConsumerThreads + 128;
  static constexpr std::size_t kSmemBytes = sizeof(device::nvfp4_moe::GemmSmem<kT>) + 1024;
  static_assert(kT == device::nvfp4_moe::kTile || (kT % 16 == 0 && kT <= 256 && !kVariableWidth));
  static_assert(kSmemBytes <= 227 * 1024);

  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView scales,
      const tvm::ffi::TensorView global_scale,
      const tvm::ffi::TensorView sorted_ids,
      const tvm::ffi::TensorView expert_ids,
      const tvm::ffi::TensorView num_tokens_post_padded,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView partials,
      const tvm::ffi::TensorView counters,
      int64_t num_routes,
      int64_t unit_group) {
    using namespace host;
    namespace dn = device::nvfp4_moe;
    auto P = SymbolicSize{"padded_rows"};
    auto K = SymbolicSize{"k"};
    auto NO = SymbolicSize{"out_n"};
    auto E = SymbolicSize{"num_experts"};
    auto B = SymbolicSize{"blocks"};
    auto R = SymbolicSize{"out_rows"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({P, K}).with_dtype<bf16_t>().with_device(device_).verify(x);
    auto NB = SymbolicSize{"row_blocks"};
    auto KU = SymbolicSize{"k_units"};
    auto KV = SymbolicSize{"k_scale_stages"};
    TensorMatcher({E, NB, KU, 32, 16}).with_dtype<uint8_t>().with_device(device_).verify(w);
    TensorMatcher({E, NB, KV, 8, 16}).with_dtype<uint8_t>().with_device(device_).verify(scales);
    TensorMatcher({E}).with_dtype<float>().with_device(device_).verify(global_scale);
    const int64_t n = 16 * NB.unwrap();
    const bool k_ok = KU.unwrap() * 64 == K.unwrap() && KV.unwrap() * 128 == K.unwrap();
    TensorMatcher({P}).with_dtype<int32_t>().with_device(device_).verify(sorted_ids);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(expert_ids);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device_).verify(num_tokens_post_padded);
    TensorMatcher({R, NO}).with_dtype<bf16_t>().with_device(device_).verify(out);
    TensorMatcher({-1}).with_dtype<float>().with_device(device_).verify(partials);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device_).verify(counters);

    const int64_t k = K.unwrap();
    RuntimeCheck(k_ok && k % 128 == 0, "weights do not match x's k (k % 128)");
    RuntimeCheck(n % dn::kSlabRows == 0, "n must be a multiple of 256");
    RuntimeCheck(NO.unwrap() == (kSwiGLU ? n / 2 : n), "out must have n (or n / 2 with SwiGLU) columns");
    RuntimeCheck(B.unwrap() * kT >= P.unwrap(), "expert_ids must cover every block");
    RuntimeCheck(kRouteLayout ? R.unwrap() >= num_routes : R.unwrap() >= P.unwrap(), "out has too few rows");

    const auto kernel = dn::nvfp4_moe_gemm_kernel<kRouteLayout, kSwiGLU, kVariableWidth, kUsePDL, kT>;
    RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
    const uint32_t ctas_per_sm = runtime::get_blocks_per_sm(kernel, kThreads, kSmemBytes);
    RuntimeCheck(ctas_per_sm > 0, "nvfp4 moe gemm does not fit on an SM");
    const auto dev = device_.unwrap();
    const int64_t grid = static_cast<int64_t>(runtime::get_sm_count(dev.device_id)) * ctas_per_sm;
    RuntimeCheck(partials.numel() >= grid * dn::kConsumerThreads * dn::kAccRegs, "split-K workspace too small");
    RuntimeCheck(counters.numel() >= grid, "split-K counters too small");

    const auto params = dn::GemmParams{
        .global_scale = global_scale.data_ptr(),
        .sorted_ids = static_cast<const int32_t*>(sorted_ids.data_ptr()),
        .expert_ids = static_cast<const int32_t*>(expert_ids.data_ptr()),
        .num_tokens_post_padded = static_cast<const int32_t*>(num_tokens_post_padded.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .partials = static_cast<float*>(partials.data_ptr()),
        .counters = static_cast<int32_t*>(counters.data_ptr()),
        .n = static_cast<int32_t>(n),
        .k = static_cast<int32_t>(k),
        .num_routes = static_cast<int32_t>(num_routes),
        .unit_group = static_cast<int32_t>(unit_group),
    };
    dn::GemmMaps maps;
    for (int i = 0; i < (kT == dn::kTile ? dn::kWidths : 1); ++i) {
      maps.x[i] = nvfp4_moe::make_map<2>(
          x.data_ptr(),
          CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
          {static_cast<cuuint64_t>(k), static_cast<cuuint64_t>(P.unwrap())},
          {static_cast<cuuint64_t>(k) * 2},
          {dn::kStageK, static_cast<cuuint32_t>(kT == dn::kTile ? (i + 1) * dn::kWidthStep : kT)},
          CU_TENSOR_MAP_SWIZZLE_128B);
    }
    nvfp4_moe::make_weight_maps<kSwiGLU>(maps, w.data_ptr(), scales.data_ptr(), E.unwrap(), n, k);
    LaunchKernel(static_cast<unsigned>(grid), kThreads, dev, kSmemBytes).enable_pdl(kUsePDL)(kernel, params, maps);
  }
};

template <bool kUsePDL>
struct Nvfp4MoeGather {
  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView sorted_ids,
      const tvm::ffi::TensorView num_tokens_post_padded,
      const tvm::ffi::TensorView out,
      int64_t top_k) {
    using namespace host;
    auto T = SymbolicSize{"num_tokens"};
    auto K = SymbolicSize{"k"};
    auto P = SymbolicSize{"padded_rows"};
    auto S = SymbolicSize{"x_stride"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({T, K}).with_strides({S, 1}).with_dtype<bf16_t>().with_device(device_).verify(x);
    TensorMatcher({P}).with_dtype<int32_t>().with_device(device_).verify(sorted_ids);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device_).verify(num_tokens_post_padded);
    TensorMatcher({P, K}).with_dtype<bf16_t>().with_device(device_).verify(out);
    RuntimeCheck(K.unwrap() % 8 == 0 && S.unwrap() % 8 == 0, "k and x's row stride must be multiples of 8");
    const auto dev = device_.unwrap();
    const int64_t grid = std::min<int64_t>(P.unwrap(), 4 * static_cast<int64_t>(runtime::get_sm_count(dev.device_id)));
    if (grid == 0) return;
    LaunchKernel(static_cast<unsigned>(grid), 256, dev)
        .enable_pdl(kUsePDL)(
            device::nvfp4_moe::nvfp4_moe_gather_kernel<kUsePDL>,
            static_cast<const bf16_t*>(x.data_ptr()),
            static_cast<const int32_t*>(sorted_ids.data_ptr()),
            static_cast<const int32_t*>(num_tokens_post_padded.data_ptr()),
            static_cast<bf16_t*>(out.data_ptr()),
            S.unwrap(),
            static_cast<int32_t>(K.unwrap()),
            static_cast<int32_t>(top_k),
            static_cast<int32_t>(T.unwrap() * top_k));
  }
};

}  // namespace sglang
