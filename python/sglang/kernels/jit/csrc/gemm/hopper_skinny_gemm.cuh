// Skinny BF16 GEMM for decode on Hopper: y[M, N] = x[M, K] @ W[N, K]^T, M <= 256, an HBM weight stream. A producer
// thread TMA-loads W and x (rows >= M zero-filled) into an mbarrier ring; consumer warps run swapAB mma.sync on
// 16-row slabs (M <= 32) or wgmma on 64-row warpgroups (M <= 256). split > 1: a cluster splits K (any split) and
// pushes FP32 partials to the slab owner by st.async, which sums them in rank order (deterministic).
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>
#include <optional>

namespace sglang {

namespace skinny_gemm::details {

#include "sm90_mbarrier.cuh"

// Cluster-scope acquire: the peers' st.async writes into this CTA's inbox become visible.
SGL_DEVICE void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "WAIT_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_%=;\n\t}" ::"r"(bar),
      "r"(parity)
      : "memory");
}

/// TMA load of stage `stage`: slices [s0 + stage * kSlices, ...) of rows [row, row + box rows).
/// kSlices <= 4 uses a 3D map {64, K / 64, rows}; kSlices == 8 a 4D map {64, 4, rows, K / 256}.
template <uint32_t kSlices>
SGL_DEVICE void
tma_load(uint32_t dst, const CUtensorMap* map, uint32_t s0, uint32_t stage, uint32_t row, uint32_t bar, uint64_t pol) {
  if constexpr (kSlices <= 4) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
        " [%0], [%1, {%2, %3, %4}], [%5], %6;" ::"r"(dst),
        "l"(map),
        "r"(0),
        "r"(s0 + stage * kSlices),
        "r"(row),
        "r"(bar),
        "l"(pol)
        : "memory");
  } else {
    asm volatile(
        "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
        " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;" ::"r"(dst),
        "l"(map),
        "r"(0),
        "r"(0),
        "r"(row),
        "r"((s0 >> 2) + stage * (kSlices / 4)),
        "r"(bar),
        "l"(pol)
        : "memory");
  }
}

SGL_DEVICE uint4 lds128(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
  return v;
}

SGL_DEVICE float4 lds128_f32(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr));
  return v;
}

SGL_DEVICE void mma_bf16_16816(float* c, uint4 a_lo, uint4 a_hi, uint32_t b0, uint32_t b1, bool upper) {
  const uint32_t a0 = upper ? a_lo.z : a_lo.x, a1 = upper ? a_hi.z : a_hi.x;
  const uint32_t a2 = upper ? a_lo.w : a_lo.y, a3 = upper ? a_hi.w : a_hi.y;
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

SGL_DEVICE uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t out;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(out) : "r"(addr), "r"(rank));
  return out;
}

// Four 8x8 bf16 matrices from mma C fragments, stored transposed: smem row = m, 8 consecutive n per row.
SGL_DEVICE void stmatrix_t(uint32_t addr, const float (&a)[4], const float (&b)[4]) {
  __nv_bfloat162 v[4] = {
      __floats2bfloat162_rn(a[0], a[1]),
      __floats2bfloat162_rn(a[2], a[3]),
      __floats2bfloat162_rn(b[0], b[1]),
      __floats2bfloat162_rn(b[2], b[3])};
  const uint32_t* r = reinterpret_cast<const uint32_t*>(v);
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(addr),
               "r"(r[0]),
               "r"(r[1]),
               "r"(r[2]),
               "r"(r[3])
               : "memory");
}

SGL_DEVICE void st_async_f32x4(uint32_t remote_addr, const float (&v)[4], uint32_t remote_bar) {
  asm volatile(
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(remote_addr),
      "f"(v[0]),
      "f"(v[1]),
      "f"(v[2]),
      "f"(v[3]),
      "r"(remote_bar)
      : "memory");
}

SGL_DEVICE void sts128_f32(uint32_t addr, const float (&v)[4]) {
  asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" ::"r"(addr), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3])
               : "memory");
}

SGL_DEVICE uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

SGL_DEVICE void cluster_arrive() {
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}

SGL_DEVICE void cluster_wait() {
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

// wgmma (M > 32): smem operand descriptor, K-major with 128B swizzle (8-row atoms 1024 B apart).
SGL_DEVICE uint64_t gmma_desc(uint32_t addr) {
  return ((addr & 0x3FFFFu) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}

#define SKINNY_F8(i)                                                                                          \
  "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3]), "+f"(d[i + 4]), "+f"(d[i + 5]), "+f"(d[i + 6]), \
      "+f"(d[i + 7])
#define SKINNY_F32(i) SKINNY_F8(i), SKINNY_F8(i + 8), SKINNY_F8(i + 16), SKINNY_F8(i + 24)
/// d[64 x kN] += a[64 x 16] * b[kN x 16]^T for one warpgroup; d holds kN / 8 m16n8 C fragments.
template <uint32_t kN>
SGL_DEVICE void wgmma(float* d, uint64_t a, uint64_t b) {
  if constexpr (kN == 64) {
    asm volatile(
        "{.reg .pred p; setp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;}"
        : SKINNY_F32(0)
        : "l"(a), "l"(b), "r"(1));
  } else {
    asm volatile(
        "{.reg .pred p; setp.ne.b32 p, %66, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, "
        "%36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, "
        "%54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;}"
        : SKINNY_F32(0), SKINNY_F32(32)
        : "l"(a), "l"(b), "r"(1));
  }
}
#undef SKINNY_F32
#undef SKINNY_F8

template <uint32_t kN>
SGL_DEVICE void fence_acc(float (&acc)[kN][4]) {  // orders accumulator uses around async wgmma
#pragma unroll
  for (uint32_t j = 0; j < kN; ++j) {
#pragma unroll
    for (uint32_t e = 0; e < 4; ++e)
      asm volatile("" : "+f"(acc[j][e])::"memory");
  }
}

/// kTiles n8 MMA tiles cover M, kRows weight rows per CTA (16 per consumer warp), kSlices 64-wide k slices per stage.
template <uint32_t kTiles, uint32_t kRows, uint32_t kSlices>
struct Tile {
  static constexpr bool kWgmma = kTiles > 4;  // M > 32: warpgroups of 64 rows x 64-token wgmma chunks
  static_assert(kWgmma ? kTiles % 8 == 0 && kTiles <= 32 && kRows % 64 == 0 && kSlices == 1 : kTiles >= 1, "tile");
  static_assert(kRows == 16 || kRows == 32 || kRows == 64 || kRows == 128, "one to eight consumer warps");
  static_assert(kSlices == 1 || kSlices == 2 || kSlices == 4 || kSlices == 8, "3D boxes, 4D boxes of 2 x 4");
  static constexpr uint32_t kWarps = kRows / 16;
  static constexpr uint32_t kThreads = (kWarps + 1) * 32;  // + one producer warp
  static constexpr uint32_t kXRows = 8 * kTiles;
  // Slices per contiguous smem row run; a 4D box stores [kSlices / 4][rows][4][128 B].
  static constexpr uint32_t kGroup = kSlices < 4 ? kSlices : 4;
  static constexpr uint32_t kWBox = kRows * kSlices * 128;
  static constexpr uint32_t kXBox = kXRows * kSlices * 128;
  static constexpr uint32_t kStage = kWBox + kXBox;
  static_assert(kStage % 1024 == 0, "128B-swizzled boxes need 1024 B alignment");
  static constexpr uint32_t kMaxSmem = 227 * 1024;
  static constexpr SGL_DEVICE_HOST uint32_t smem(uint32_t ring, uint32_t inbox, bool overlay) {
    return 1024 + (overlay ? (ring * kStage > inbox ? ring * kStage : inbox) : ring * kStage + inbox) + 16 * ring + 8;
  }
  static constexpr uint32_t kInboxSlab = 32 * kTiles * 16;  // one slab's FP32 fragments: [tile][lane] float4
};

}  // namespace skinny_gemm::details

/// Skinny GEMM kernel; stages = K / (64 * kSlices) split over `split` ranks, ring = stages resident in smem.
template <uint32_t kTiles, uint32_t kRows, uint32_t kSlices, bool kUsePDL>
__global__ void __launch_bounds__(skinny_gemm::details::Tile<kTiles, kRows, kSlices>::kThreads, 1)
    hopper_skinny_gemm_kernel(
        const __grid_constant__ CUtensorMap w_map,
        const __grid_constant__ CUtensorMap x_map,
        bf16_t* __restrict__ y,
        uint32_t m,
        uint32_t ldy,
        uint32_t split,
        uint32_t stages,
        uint32_t ring) {
  using namespace skinny_gemm::details;
  using T = Tile<kTiles, kRows, kSlices>;
  constexpr uint32_t kWarps = T::kWarps;
  constexpr uint32_t kGroup = T::kGroup;

  extern __shared__ uint8_t smem_raw[];
  const uint32_t sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const uint32_t owned_max = (kWarps + split - 1) / split;
  // [owned_max][split][kInboxSlab]; M > 32 overlays it on the drained ring if both do not fit.
  const uint32_t inbox_bytes = split > 1 ? owned_max * split * T::kInboxSlab : 0u;
  const bool overlay = T::kWgmma && T::smem(ring, inbox_bytes, false) > T::kMaxSmem;
  const uint32_t inbox = overlay ? sbase : sbase + ring * T::kStage;
  const uint32_t full_bar = overlay ? sbase + max(ring * T::kStage, inbox_bytes) : inbox + inbox_bytes;
  const uint32_t empty_bar = full_bar + 8 * ring;
  const uint32_t inbox_bar = empty_bar + 8 * ring;

  const uint32_t warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const uint32_t rank = split > 1 ? cluster_rank() : 0u;
  const uint32_t row0 = (blockIdx.x / split) * kRows;
  const uint32_t stages_per_cta = stages / split + (rank < stages % split);  // any split: leading ranks take one more
  const uint32_t s0 = (rank * (stages / split) + min(rank, stages % split)) * kSlices;  // first 64-wide k slice
  const uint32_t owned = rank < kWarps ? (kWarps - 1 - rank) / split + 1 : 0u;  // slabs j with j % split == rank
  const uint32_t prologue = min(ring, stages_per_cta);

  uint64_t pol_w = 0, pol_x = 0;
  if (threadIdx.x == kWarps * 32) {
    // The first ring stages go out before the CTA-wide barrier.
    asm volatile("prefetch.tensormap [%0];" ::"l"(&w_map) : "memory");
    asm volatile("prefetch.tensormap [%0];" ::"l"(&x_map) : "memory");
    device::PDLTriggerSecondary<kUsePDL>();
    for (uint32_t s = 0; s < ring; ++s) {
      mbar_init(full_bar + 8 * s, 1);
      mbar_init(empty_bar + 8 * s, kWarps);
    }
    mbar_init(inbox_bar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (split > 1 && owned > 0) mbar_expect_tx(inbox_bar, owned * (split - 1) * T::kInboxSlab);
    // Weights are read once per step: evict them first; x is reread by every CTA.
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
    for (uint32_t s = 0; s < prologue; ++s) {
      mbar_expect_tx(full_bar + 8 * s, T::kStage);
      tma_load<kSlices>(sbase + s * T::kStage, &w_map, s0, s, row0, full_bar + 8 * s, pol_w);
    }
    // W never depends on the previous kernel; x does, so only its boxes wait for it.
    device::PDLWaitPrimary<kUsePDL>();
    for (uint32_t s = 0; s < prologue; ++s) {
      tma_load<kSlices>(sbase + s * T::kStage + T::kWBox, &x_map, s0, s, 0, full_bar + 8 * s, pol_x);
    }
  }
  __syncthreads();
  // Peers may write our inbox only after its barrier exists (fence.mbarrier_init above): a relaxed arrive, as a
  // release one costs a GPU-scope membar.
  if (split > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

  if (warp == kWarps) {
    if (lane == 0) {
      uint32_t slot = prologue % ring, phase = prologue == ring ? 1u : 0u;
      for (uint32_t s = prologue; s < stages_per_cta; ++s) {
        mbar_wait(empty_bar + 8 * slot, phase ^ 1u);
        mbar_expect_tx(full_bar + 8 * slot, T::kStage);
        const uint32_t dst = sbase + slot * T::kStage;
        tma_load<kSlices>(dst, &w_map, s0, s, row0, full_bar + 8 * slot, pol_w);
        tma_load<kSlices>(dst + T::kWBox, &x_map, s0, s, 0, full_bar + 8 * slot, pol_x);
        if (++slot == ring) slot = 0, phase ^= 1u;
      }
    }
    __syncwarp();
    if (split > 1) cluster_wait();  // stay resident until every peer has finished with the cluster
    if (split > 1 && overlay) cluster_arrive(), cluster_wait();  // the inbox overlays the ring
    return;
  }

  // 128B smem lines: chunk c of line L sits at c ^ (L & 7); A and B share the key, so lane loads are conflict free.
  const uint32_t g = lane / 4, t = lane % 4;
  const uint32_t pi0 = kGroup == 1 ? 2 * t : kGroup == 2 ? (t & 1) + 4 * (t >> 1) : t;
  const uint32_t pi1 = kGroup == 1 ? 2 * t + 1 : kGroup == 2 ? (t & 1) + 4 * (t >> 1) + 2 : t + 4;
  float acc[kTiles][4], acc2[kTiles][4];  // two chains halve the MMA dependency latency
#pragma unroll
  for (uint32_t j = 0; j < kTiles; ++j) {
#pragma unroll
    for (uint32_t e = 0; e < 4; ++e)
      acc[j][e] = acc2[j][e] = 0.f;
  }
  uint32_t slot = 0, phase = 0;
  if constexpr (T::kWgmma) fence_acc(acc);
  for (uint32_t s = 0; s < stages_per_cta; ++s) {
    mbar_wait(full_bar + 8 * slot, phase);
    const uint32_t stage = sbase + slot * T::kStage;
    if constexpr (T::kWgmma) {
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
      for (uint32_t kk = 0; kk < 4; ++kk) {
        const uint64_t a = gmma_desc(stage + (warp / 4) * 64 * 128 + kk * 32);
        constexpr uint32_t kChunk = kTiles % 16 ? 64 : 128;  // tokens per wgmma
#pragma unroll
        for (uint32_t c = 0; c < kTiles * 8 / kChunk; ++c)
          wgmma<kChunk>(&acc[c * kChunk / 8][0], a, gmma_desc(stage + T::kWBox + c * kChunk * 128 + kk * 32));
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      // Keep this stage's MMAs in flight and release the previous stage once its group retires.
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      const uint32_t prev = slot == 0 ? ring - 1 : slot - 1;
      __syncwarp();
      if (lane == 0 && s > 0) mbar_arrive(empty_bar + 8 * prev);
      if (++slot == ring) slot = 0, phase ^= 1u;
      continue;
    }
#pragma unroll
    for (uint32_t sl = 0; sl < (T::kWgmma ? 0 : kSlices); ++sl) {
      const uint32_t grp = sl / kGroup, sub = sl % kGroup;
      const uint32_t key = (g * kGroup + sub) & 7;
      const uint32_t c0 = (pi0 ^ key) * 16, c1 = (pi1 ^ key) * 16;
      const uint32_t xb = stage + T::kWBox + grp * (T::kXRows * kGroup * 128) + (g * kGroup + sub) * 128;
      const uint32_t wb = stage + grp * (kRows * kGroup * 128) + ((warp * 16 + g) * kGroup + sub) * 128;
      const uint4 a_lo0 = lds128(wb + c0), a_hi0 = lds128(wb + 8 * kGroup * 128 + c0);
      const uint4 a_lo1 = lds128(wb + c1), a_hi1 = lds128(wb + 8 * kGroup * 128 + c1);
#pragma unroll
      for (uint32_t j = 0; j < kTiles; ++j) {
        const uint4 b0 = lds128(xb + j * 8 * kGroup * 128 + c0);
        const uint4 b1 = lds128(xb + j * 8 * kGroup * 128 + c1);
        mma_bf16_16816(acc[j], a_lo0, a_hi0, b0.x, b0.y, false);
        mma_bf16_16816(acc2[j], a_lo1, a_hi1, b1.x, b1.y, false);
        mma_bf16_16816(acc[j], a_lo0, a_hi0, b0.z, b0.w, true);
        mma_bf16_16816(acc2[j], a_lo1, a_hi1, b1.z, b1.w, true);
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(empty_bar + 8 * slot);
    if (++slot == ring) slot = 0, phase ^= 1u;
  }
  if constexpr (T::kWgmma) {
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    fence_acc(acc);
  }
#pragma unroll
  for (uint32_t j = 0; j < kTiles; ++j) {
#pragma unroll
    for (uint32_t e = 0; e < 4; ++e)
      acc[j][e] += acc2[j][e];
  }

  const uint32_t owner = warp % split;
  if (split > 1) {
    cluster_wait();                                 // every rank arrived at kernel start, so this does not stall
    if (overlay) cluster_arrive(), cluster_wait();  // every peer's ring has drained
    if (owner != rank) {
      const uint32_t slab = inbox + ((warp / split) * split + rank) * T::kInboxSlab + lane * 16;
      const uint32_t remote = mapa(slab, owner), remote_bar = mapa(inbox_bar, owner);
#pragma unroll
      for (uint32_t j = 0; j < kTiles; ++j)
        st_async_f32x4(remote + j * 512, acc[j], remote_bar);
      return;
    }
    mbar_wait_cluster(inbox_bar, 0);
    // Park the own partial in its (unused) slot and sum all slots in rank order: deterministic, no second array.
    const uint32_t slabs = inbox + (warp / split) * split * T::kInboxSlab + lane * 16;
#pragma unroll
    for (uint32_t j = 0; j < kTiles; ++j)
      sts128_f32(slabs + rank * T::kInboxSlab + j * 512, acc[j]);
#pragma unroll
    for (uint32_t j = 0; j < kTiles; ++j)
      acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    for (uint32_t r = 0; r < split; ++r) {
#pragma unroll
      for (uint32_t j = 0; j < kTiles; ++j) {
        const float4 v = lds128_f32(slabs + r * T::kInboxSlab + j * 512);
        acc[j][0] += v.x, acc[j][1] += v.y, acc[j][2] += v.z, acc[j][3] += v.w;
      }
    }
    __syncwarp();
  }
  if (T::kWgmma && split > 1) {
    // Stage the warp's [m][16 n] bf16 tile in its own inbox slot, then store 16 B per lane.
    const uint32_t stg = inbox + ((warp / split) * split + rank) * T::kInboxSlab;
#pragma unroll
    for (uint32_t j = 0; j < kTiles; j += 2)
      stmatrix_t(stg + ((j + lane / 16) * 8 + lane % 8) * 32 + lane / 8 % 2 * 16, acc[j], acc[j + 1]);
    __syncwarp();
    for (uint32_t i = lane; i < 2 * m; i += 32)
      *reinterpret_cast<uint4*>(y + (i / 2) * ldy + row0 + warp * 16 + i % 2 * 8) = lds128(stg + i * 16);
    return;
  }
  // C fragment: c0, c1 -> (row g, cols 2t, 2t + 1), c2, c3 -> (row g + 8, same cols); row = n, col = m.
  const uint32_t n0 = row0 + warp * 16 + g;
#pragma unroll
  for (uint32_t j = 0; j < kTiles; ++j) {
    const uint32_t m0 = j * 8 + 2 * t;
    if (m0 < m) {
      y[m0 * ldy + n0] = device::cast<bf16_t>(acc[j][0]);
      y[m0 * ldy + n0 + 8] = device::cast<bf16_t>(acc[j][2]);
    }
    if (m0 + 1 < m) {
      y[(m0 + 1) * ldy + n0] = device::cast<bf16_t>(acc[j][1]);
      y[(m0 + 1) * ldy + n0 + 8] = device::cast<bf16_t>(acc[j][3]);
    }
  }
}

namespace skinny_gemm::details {

// Rows >= `rows` are out of bounds and TMA zero-fills them, which is how M < 8 * kTiles is masked.
inline CUtensorMap
make_map(const void* base, uint64_t k, uint64_t rows, uint64_t row_bytes, uint32_t slices, uint32_t box_rows) {
  CUtensorMap map{};
  const bool grouped = slices > 4;
  cuuint64_t dims[4] = {64, grouped ? 4 : k / 64, rows, k / 256};
  cuuint64_t strides[3] = {128, row_bytes, 512};
  cuuint32_t box[4] = {64, grouped ? 4u : slices, box_rows, grouped ? slices / 4 : 1u};
  cuuint32_t elem_strides[4] = {1, 1, 1, 1};
  const CUresult status = cuTensorMapEncodeTiled(
      &map,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      grouped ? 4 : 3,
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

}  // namespace skinny_gemm::details

template <uint32_t kTiles, uint32_t kRows, uint32_t kSlices, bool kUsePDL>
struct HopperSkinnyGemm {
  using T = skinny_gemm::details::Tile<kTiles, kRows, kSlices>;
  static constexpr auto kernel = hopper_skinny_gemm_kernel<kTiles, kRows, kSlices, kUsePDL>;
  static constexpr uint32_t kMaxSmem = T::kMaxSmem;

  /// x [M, K] bf16 (16-byte-aligned rows), w [N, K] and out [M, N] contiguous; split = cluster size, 1..8.
  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView out,
      int64_t split,
      int64_t ring) {
    using namespace host;
    auto M = SymbolicSize{"m"};
    auto N = SymbolicSize{"n"};
    auto K = SymbolicSize{"k"};
    auto LDX = SymbolicSize{"x_row_stride"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, K}).with_strides({LDX, 1}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(
        x);
    TensorMatcher({N, K}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(w);
    TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device).verify(out);

    const int64_t m = M.unwrap(), n = N.unwrap(), k = K.unwrap();
    CHECK_HOST(m >= 1 && m <= 8 * kTiles) << "skinny GEMM tile covers M <= " << 8 * kTiles << ", got " << m;
    CHECK_HOST(n % kRows == 0) << "N = " << n << " must be a multiple of " << kRows;
    CHECK_HOST(split >= 1 && split <= 8) << "split must be in [1, 8], got " << split;
    CHECK_HOST(k % (64 * kSlices) == 0) << "K = " << k << " must be a multiple of " << 64 * kSlices;
    const int64_t stages = k / (64 * kSlices);
    CHECK_HOST(ring >= 1 && ring <= stages / split) << "ring = " << ring << " outside [1, " << stages / split << "]";
    const int64_t owned_max = (T::kWarps + split - 1) / split;
    const int64_t inbox_bytes = split > 1 ? owned_max * split * T::kInboxSlab : 0;
    const bool overlay = T::kWgmma && T::smem(ring, inbox_bytes, false) > T::kMaxSmem;
    const int64_t smem = T::smem(ring, inbox_bytes, overlay);
    CHECK_HOST(smem <= kMaxSmem) << "skinny GEMM needs " << smem << " B of shared memory";

    const auto w_map = skinny_gemm::details::make_map(w.data_ptr(), k, n, k * 2, kSlices, kRows);
    const auto x_map = skinny_gemm::details::make_map(x.data_ptr(), k, m, LDX.unwrap() * 2, kSlices, T::kXRows);
    const DLDevice dev = device.unwrap();
    runtime::init_per_device(dev, [] { runtime::set_max_dynamic_smem(kernel, kMaxSmem); });
    const auto cluster = split > 1 ? std::optional<dim3>{dim3(static_cast<uint32_t>(split), 1, 1)} : std::nullopt;
    LaunchKernel(static_cast<uint32_t>(n / kRows * split), T::kThreads, dev, static_cast<size_t>(smem))
        .config({.use_pdl = kUsePDL, .cluster_dim = cluster})(
            kernel,
            w_map,
            x_map,
            static_cast<bf16_t*>(out.data_ptr()),
            static_cast<uint32_t>(m),
            static_cast<uint32_t>(n),
            static_cast<uint32_t>(split),
            static_cast<uint32_t>(stages),
            static_cast<uint32_t>(ring));
  }
};

}  // namespace sglang
