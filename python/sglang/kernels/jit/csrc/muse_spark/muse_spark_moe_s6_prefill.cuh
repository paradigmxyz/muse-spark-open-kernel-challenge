// The S6 block format, its word bit order and decode_word follow the muse_moe_w4a16 kernel of
// https://github.com/gauravjain14/muse-okc-submissions and kernels/muse_moe_w4a16.py of
// https://github.com/keell0renz/muse-open-kernel-challenge, Copyright 2026 team keell0renz (Bohdan Agarkov), commit
// 8e30e1b; both licensed under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0); modified.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include "muse_spark_sm90.h"
#include <algorithm>
#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>
#include <type_traits>

namespace sglang {

namespace device::ptx {

SGL_DEVICE bool mbar_try_wait_parity(uint64_t* bar, uint32_t parity) {
 uint32_t done;
 asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
       : "=r"(done)
       : "r"(to_shared(bar)), "r"(parity)
       : "memory");
 return done != 0;
}
SGL_DEVICE void mbar_wait_parity_or_trap(uint64_t* bar, uint32_t parity) {
 uint32_t polls = 0;
 while (!mbar_try_wait_parity(bar, parity))
  if (++polls == (1u << 26)) asm volatile("trap;");
}
SGL_DEVICE void bulk_tensor_g2s(uint32_t dst_smem, const void* map, uint64_t* bar, int32_t c0, int32_t c1, int32_t c2) {
 asm volatile(
   "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
   :
   : "r"(dst_smem), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(c2), "r"(to_shared(bar))
   : "memory");
}
SGL_DEVICE void
bulk_tensor_g2s(uint32_t dst_smem, const void* map, uint64_t* bar, int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
 asm volatile(
   "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5}], [%6];"
   :
   : "r"(dst_smem), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(to_shared(bar))
   : "memory");
}
SGL_DEVICE void stmatrix_x4_trans(uint32_t smem, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
 asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
       :
       : "r"(smem), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
       : "memory");
}
SGL_DEVICE uint32_t ld_shared(uint32_t smem) {
 uint32_t v;
 asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(smem));
 return v;
}
SGL_DEVICE uint32_t ld_global_nc(const uint8_t* p) {
 uint32_t v;
 asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
 return v;
}

}

namespace muse_spark::moe_prefill {

using namespace device;

inline constexpr int kLocalExperts = 32;
inline constexpr int kCols = 4096;
inline constexpr int kRowSteps = 256;
inline constexpr int kTileTokens = 256;
inline constexpr int kStageSteps = 8;
inline constexpr int kStages = 3;
inline constexpr int kBatch = 4;

inline constexpr int kBlockBytes = 35840;
inline constexpr int kBlockWordBytes = 32768;
inline constexpr int kPairBytes = 384;
template <int kGemm>
inline constexpr int kChunkBlocks = kGemm == 1 ? 32 : 16;

inline constexpr int kActBytes = kTileTokens * 128 * (kStageSteps / 4);
inline constexpr int kStageWordBytes = kStageSteps * 2 * 512;
inline constexpr int kStageBytes = kActBytes + kStageWordBytes + 1024;
inline constexpr int kSmemBytes = kStages * kStageBytes + 1024;
inline constexpr int kThreads = 384;
inline constexpr int kPairSlot = 416;
inline constexpr int kLateSlot = 64;
static_assert(kLateSlot + kPairSlot + kPairBytes <= 1024, "scale slots fit the stage's 1 KB scale area");

#define MUSE_ACC4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define MUSE_ACC16(i) MUSE_ACC4(i), MUSE_ACC4(i + 4), MUSE_ACC4(i + 8), MUSE_ACC4(i + 12)
#define MUSE_ACC64(i) MUSE_ACC16(i), MUSE_ACC16(i + 16), MUSE_ACC16(i + 32), MUSE_ACC16(i + 48)

template <int N>
SGL_DEVICE void wgmma(float* d, const uint32_t (&a)[4], uint64_t desc) {
 if constexpr (N == 32) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
    "{%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
    : MUSE_ACC16(0)
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
 } else if constexpr (N == 64) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
    "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
    "{%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
    : MUSE_ACC16(0), MUSE_ACC16(16)
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
 } else if constexpr (N == 128) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
    "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
    "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
    "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, "
    "{%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
    : MUSE_ACC64(0)
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
 } else {
  static_assert(N == 256, "token tiles are 32, 64, 128 or 256 wide");
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
    "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
    "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
    "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, "
    "%64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, "
    "%80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, "
    "%96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, "
    "%112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, "
    "{%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
    : MUSE_ACC64(0), MUSE_ACC64(64)
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
 }
}
#undef MUSE_ACC64
#undef MUSE_ACC16
#undef MUSE_ACC4

SGL_DEVICE uint32_t desc_lo(uint32_t smem_addr) {
 return ((smem_addr & 0x3FFFF) >> 4) | (1u << 16);
}
SGL_DEVICE uint64_t desc_of(uint32_t lo) {
 return (static_cast<uint64_t>((1024 >> 4) | (1u << 30)) << 32) | lo;
}

SGL_DEVICE uint32_t pack_bf16(__nv_bfloat16 lo, __nv_bfloat16 hi) {
 return static_cast<uint32_t>(__bfloat16_as_ushort(lo)) | (static_cast<uint32_t>(__bfloat16_as_ushort(hi)) << 16);
}
template <int kHalf>
SGL_DEVICE uint32_t hmul2_by(uint32_t x, uint32_t pair) {
 __nv_bfloat162 v = *reinterpret_cast<__nv_bfloat162*>(&x);
 __nv_bfloat162 p = *reinterpret_cast<__nv_bfloat162*>(&pair);
 __nv_bfloat162 r = __hmul2(v, __bfloat162bfloat162(kHalf ? p.y : p.x));
 return *reinterpret_cast<uint32_t*>(&r);
}

SGL_DEVICE void decode_word(uint32_t q, uint32_t sc, uint32_t (&a)[4]) {
 constexpr uint32_t kM = 0x81C081C0u;
 a[0] = hmul2_by<0>(q & kM, sc);
 a[1] = hmul2_by<1>((q * 16u) & kM, sc);
 a[2] = hmul2_by<0>(__funnelshift_l(q, q, 10) & kM, sc);
 a[3] = hmul2_by<1>(((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u), sc);
}
SGL_DEVICE uint4 scale_pairs(uint32_t w0, uint32_t w1, uint32_t w2, int rg) {
 constexpr uint32_t kM6 = 0x03F003F0u, kNB = 0x00F000F0u, kC = 0x43804380u;
 const uint32_t sh = 6 * rg;
 const uint32_t v = (((rg ? w1 : w0) << 4) & kNB) | ((w2 << (8 - 2 * rg)) & ~kNB);
 return make_uint4(((w0 >> sh) & kM6) + kC, ((w1 >> sh) & kM6) + kC, ((w2 >> sh) & kM6) + kC, (v & kM6) + kC);
}
SGL_DEVICE uint4 lds_scale_pairs(uint32_t a, int rg) {
 return scale_pairs(ptx::ld_shared(a), ptx::ld_shared(a + 4), ptx::ld_shared(a + 8), rg);
}

struct LaneRole {
 uint32_t word, slot, pair;
 int rg;
 bool early;
};
template <int kGemm>
SGL_DEVICE LaneRole lane_role(int wg, int wp, int lane) {
 constexpr bool kPair = kGemm == 1;
 const int g = lane >> 2;
 const int lp = kPair ? (2 * wp + (g & 1)) * 4 + (lane & 3) : lane;
 const int rgw = kPair ? 2 * (g >> 1) + wg : 4 * wg + wp;
 const int pr = kPair ? (g >> 1) & 1 : wp >> 1;
 const bool early = kPair ? lane < 16 : wg == 0;
 const uint32_t word = rgw * 1024 + lp * 16, slot = pr * kPairSlot + lp * 12 + (early ? 0 : kLateSlot);
 return LaneRole{word, slot, static_cast<uint32_t>(pr * kPairBytes + lp * 12), kPair ? wg : wp & 1, early};
}

struct GemmParams {
 const int32_t* counts;
 const int32_t* seg;
 const int32_t* slot_route;
 const __nv_bfloat16* gs;
 __nv_bfloat16* out;
 int64_t out_ld;
};
struct PushParams : GemmParams {
 __nv_bfloat16* dst[8];
 int32_t tper;
};
template <class Base>
struct WithBlocks : Base {
 const uint8_t* blocks;
 int64_t expert_bytes;
};
template <bool kPush>
using Params = WithBlocks<std::conditional_t<kPush, PushParams, GemmParams>>;
inline constexpr int kOwnerShift = 27;

struct TensorMaps {
 CUtensorMap words, reserved;
 CUtensorMap act[6];
};

struct Tile {
 int e, n, nb, slot0, blk;
};

template <int kGemm, class P>
SGL_DEVICE const uint8_t* tile_scales(const P& p, int e, int kc, int blk) {
 return p.blocks + e * p.expert_bytes + static_cast<int64_t>(kc * kChunkBlocks<kGemm> + (blk >> 1)) * kBlockBytes +
    kBlockWordBytes + 4 * (blk & 1) * kPairBytes;
}

SGL_DEVICE int token_box(int n) {
 return n <= 32 ? 32 : n <= 64 ? 64 : n <= 128 ? 128 : 256;
}
SGL_DEVICE int map_index(int nb) {
 return nb == 32 ? 2 : nb == 64 ? 3 : nb == 128 ? 4 : 5;
}

template <int kBlocks>
SGL_DEVICE Tile tile_at(int t, const int* order, const int* pt, const int* cnt, const int* seg) {
 const int q = t / kBlocks;
 int i = 0;
 while (pt[i + 1] <= q)
  ++i;
 const int e = order[i], j = q - pt[i];
 const int n = min(kTileTokens, cnt[e] - j * kTileTokens);
 return Tile{e, n, token_box(n), seg[e] + j * kTileTokens, t % kBlocks};
}

template <int kGemm, bool kPush, int N>
SGL_DEVICE void consume_tile(
  const Params<kPush>& p,
  const Tile& tl,
  uint32_t ring,
  uint64_t* full,
  uint64_t* empty,
  int& st,
  uint32_t& ph,
  int wg,
  int wp,
  int lane,
  int* rrow,
  uint32_t ebuf,
  uint4* sc) {
 static_assert((kStageSteps / kBatch) % 2 == 0, "fragment sets alternate per batch; a stage holds an even count");
 static_assert(kRowSteps % (2 * kStageSteps) == 0, "a row is whole 256-k chunks of 2 stages");
 float acc[N / 2];
 uint32_t abuf[2][kBatch][4];
 int pending = -1;
#pragma unroll
 for (int v = 0; v < N / 2; ++v)
  acc[v] = 0.f;
 uint4 sc_cur = *sc;
 const LaneRole role = lane_role<kGemm>(wg, wp, lane);
 for (int k0 = 0; k0 < kRowSteps; k0 += 2 * kStageSteps) {
#pragma unroll
  for (int ku = 0; ku < 2; ++ku) {
   ptx::mbar_wait_parity_or_trap(&full[st], ph);
   const uint32_t base = ring + st * kStageBytes;
   const uint32_t dlo = desc_lo(base);
   uint4 cw[2];
   if (ku == 0) {
    const uint32_t pb = st == 0 ? base + (kStages - 1) * kStageBytes : base - kStageBytes;
    const uint32_t sb = (role.early || k0 == 0 ? base : pb) + kActBytes + kStageWordBytes + role.slot;
    const uint4 nv = lds_scale_pairs(sb, role.rg);
    if (role.early || k0 != 0) sc_cur = nv;
   }
   const uint32_t cb = base + kActBytes + role.word;
   cw[0] = ptx::ld_shared_v4(cb);
   cw[1] = ptx::ld_shared_v4(cb + 512);
#pragma unroll
   for (int h = 0; h < kStageSteps / kBatch; ++h) {
    const int set = h & 1;
#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
     const int u = kBatch * h + b;
     const uint4& q4 = cw[u >> 2];
     const int j = u & 3;
     const uint32_t q = j == 0 ? q4.x : j == 1 ? q4.y : j == 2 ? q4.z : q4.w;
     const bool hi = ku != 0;
     decode_word(q, (u >> 2) ? (hi ? sc_cur.w : sc_cur.y) : (hi ? sc_cur.z : sc_cur.x), abuf[set][b]);
    }
    ptx::wgmma_wait_group<0>();
#pragma unroll
    for (int bb = 0; bb < kBatch; ++bb)
     ptx::fence_reg(abuf[set ^ 1][bb]);
    if (h == 0 && pending >= 0) {
     __syncwarp();
     if (lane == 0) ptx::mbar_arrive_drop(&empty[pending]);
     pending = -1;
    }
    ptx::fence_reg(acc);
    ptx::wgmma_fence();
#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
     const int u = kBatch * h + b;
     wgmma<N>(acc, abuf[set][b], desc_of(dlo + (((u >> 2) * N * 128) >> 4) + 2 * (u & 3)));
    }
    ptx::wgmma_commit_group();
    ptx::fence_reg(acc);
   }
   pending = st;
   if (++st == kStages) {
    st = 0;
    ph ^= 1;
   }
  }
 }
 const uint4 nv = lds_scale_pairs(ring + pending * kStageBytes + kActBytes + kStageWordBytes + role.slot, role.rg);
 if (!role.early) sc_cur = nv;
 *sc = sc_cur;
 ptx::wgmma_wait_group<0>();
 ptx::fence_reg(acc);
 __syncwarp();
 if (lane == 0) ptx::mbar_arrive_drop(&empty[pending]);
 const __nv_bfloat16 gsv = p.gs[tl.e];
 const int tid = threadIdx.x & 127;
 ptx::bar_sync(1 + wg, 128);
 if constexpr (kPush) {
  for (int i = tid; i < tl.n; i += 128) {
   const int r = p.slot_route[tl.slot0 + i], t = r >> 3, o = t / p.tper;
   rrow[i] = (o << kOwnerShift) | (((t - o * p.tper) << 3) | (r & 7));
  }
 } else {
  for (int i = tid; i < tl.n; i += 128)
   rrow[i] = kGemm == 1 ? tl.slot0 + i : p.slot_route[tl.slot0 + i];
 }
 ptx::bar_sync(1 + wg, 128);
 if constexpr (kGemm == 1) {
  const int jj = 2 * wg + (wp >> 1), hh = wp & 1;
  const __nv_bfloat162 gs2 = __bfloat162bfloat162(gsv);
  const int col = 64 * tl.blk + 16 * jj + 8 * hh;
#pragma unroll
  for (int c = 0; c < N / 32; ++c) {
   uint32_t r[4];
#pragma unroll
   for (int m = 0; m < 4; ++m) {
    const int v = 16 * c + 4 * m;
    const float2 gt = __bfloat1622float2(__hmul2(__floats2bfloat162_rn(acc[v], acc[v + 1]), gs2));
    const float2 up = __bfloat1622float2(__hmul2(__floats2bfloat162_rn(acc[v + 2], acc[v + 3]), gs2));
    const __nv_bfloat162 o = __floats2bfloat162_rn(
      __fdividef(gt.x, 1.0f + __expf(-gt.x)) * up.x, __fdividef(gt.y, 1.0f + __expf(-gt.y)) * up.y);
    r[m] = *reinterpret_cast<const uint32_t*>(&o);
   }
   __syncwarp();
   ptx::stmatrix_x4_trans(ebuf + lane * 16, r[0], r[1], r[2], r[3]);
   __syncwarp();
   const uint4 q = ptx::ld_shared_v4(ebuf + lane * 16);
   const int tok = 32 * c + lane;
   if (tok < tl.n) *reinterpret_cast<uint4*>(p.out + static_cast<int64_t>(rrow[tok]) * p.out_ld + col) = q;
  }
  return;
 }
 const int blk64 = tl.blk * 2 + wg;
 auto bf = [&](int v) { return __hmul(__float2bfloat16(acc[v]), gsv); };
 const uint32_t sa = ebuf + (((lane >> 4) * 8 + (lane & 7)) * 32 + ((lane >> 3) & 1) * 16);
 const int row0 = 64 * blk64 + 16 * wp + 8 * (lane & 1);
#pragma unroll
 for (int c = 0; c < N / 16; ++c) {
  const int v = 8 * c;
  __syncwarp();
  ptx::stmatrix_x4_trans(
    sa,
    pack_bf16(bf(v), bf(v + 1)),
    pack_bf16(bf(v + 2), bf(v + 3)),
    pack_bf16(bf(v + 4), bf(v + 5)),
    pack_bf16(bf(v + 6), bf(v + 7)));
  __syncwarp();
  const uint4 q = ptx::ld_shared_v4(ebuf + lane * 16);
  const int tok = 16 * c + (lane >> 1);
  if constexpr (kPush) {
   if (tok < tl.n) {
    const int rr = rrow[tok];
    __nv_bfloat16* base = p.dst[rr >> kOwnerShift];
    *reinterpret_cast<uint4*>(base + static_cast<int64_t>(rr & ((1 << kOwnerShift) - 1)) * p.out_ld + row0) = q;
   }
  } else {
   if (tok < tl.n) *reinterpret_cast<uint4*>(p.out + static_cast<int64_t>(rrow[tok]) * p.out_ld + row0) = q;
  }
 }
}

template <int kGemm, bool kPush>
__global__ void __launch_bounds__(kThreads, 1)
  moe_s6_prefill_kernel(const __grid_constant__ Params<kPush> p, const __grid_constant__ TensorMaps m) {
 static_assert(kGemm == 2 || (kGemm == 1 && !kPush), "the push epilogue is GEMM2's");
 constexpr int kBlocks = kGemm == 1 ? 64 : 32;
 extern __shared__ uint8_t smem_raw[];
 const uint32_t ring = (static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)) + 1023u) & ~1023u;
 __shared__ __align__(8) uint64_t full[kStages];
 __shared__ __align__(8) uint64_t empty[kStages];
 __shared__ int order[kLocalExperts], pt[kLocalExperts + 1], cnt[kLocalExperts], seg[kLocalExperts + 1];
 __shared__ int rrows[2 * kTileTokens];
 __shared__ __align__(128) uint8_t ebufs[8 * 512];
 const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
 if (threadIdx.x < kLocalExperts) cnt[threadIdx.x] = p.counts[threadIdx.x];
 if (threadIdx.x <= kLocalExperts) seg[threadIdx.x] = p.seg[threadIdx.x];
 __syncthreads();
 if (threadIdx.x == 0) {
  for (int i = 0; i < kStages; ++i) {
   ptx::mbar_init(&full[i], 1);
   ptx::mbar_init(&empty[i], 8);
  }
  ptx::fence_mbarrier_init();
  int n = 0;
  for (int e = 0; e < kLocalExperts; ++e) {
   if (cnt[e] == 0) continue;
   int i = n++;
   while (i > 0 && cnt[order[i - 1]] < cnt[e]) {
    order[i] = order[i - 1];
    --i;
   }
   order[i] = e;
  }
  pt[0] = 0;
  for (int i = 0; i < n; ++i)
   pt[i + 1] = pt[i] + (cnt[order[i]] + kTileTokens - 1) / kTileTokens;
  for (int i = n; i < kLocalExperts; ++i)
   pt[i + 1] = pt[n];
 }
 __syncthreads();
 const int tiles = pt[kLocalExperts] * kBlocks;
 if (warp >= 8) {
  ptx::setmaxnreg_dec<40>();
  if (warp == 8 && lane == 0) {
   int st = 0;
   uint32_t ph = 0;
   for (int t = blockIdx.x; t < tiles; t += gridDim.x) {
    const Tile tl = tile_at<kBlocks>(t, order, pt, cnt, seg);
    const CUtensorMap* am = &m.act[map_index(tl.nb)];
    for (int k = 0; k < kRowSteps; k += kStageSteps) {
     ptx::mbar_wait_parity_or_trap(&empty[st], ph ^ 1);
     const uint32_t base = ring + st * kStageBytes;
     const uint8_t* next_tile = nullptr;
     if (k == kRowSteps - kStageSteps && t + static_cast<int>(gridDim.x) < tiles) {
      const Tile tn = tile_at<kBlocks>(t + gridDim.x, order, pt, cnt, seg);
      next_tile = tile_scales<kGemm>(p, tn.e, 0, tn.blk) + 2 * kPairBytes;
     }
     const bool no_scales = k == kRowSteps - kStageSteps && next_tile == nullptr;
     ptx::mbar_arrive_expect_tx(
       &full[st], kStageWordBytes + (no_scales ? 0 : 2 * kPairBytes) + tl.nb * 128 * (kStageSteps / 4));
     const int kc = k >> 4, half = (k >> 3) & 1;
     ptx::bulk_tensor_g2s(
       base + kActBytes,
       &m.words,
       &full[st],
       0,
       half,
       8 * (tl.blk & 1),
       (tl.e * 16 + kc) * kChunkBlocks<kGemm> + (tl.blk >> 1));
     const uint8_t* ssrc = half == 0 ? tile_scales<kGemm>(p, tl.e, kc, tl.blk)
                : kc < 15 ? tile_scales<kGemm>(p, tl.e, kc + 1, tl.blk) + 2 * kPairBytes
                     : next_tile;
     if (ssrc != nullptr) {
      const uint32_t sd = base + kActBytes + kStageWordBytes + (half ? kLateSlot : 0);
      ptx::bulk_g2s(sd, ssrc, kPairBytes, ptx::to_shared(&full[st]));
      ptx::bulk_g2s(sd + kPairSlot, ssrc + kPairBytes, kPairBytes, ptx::to_shared(&full[st]));
     }
     ptx::bulk_tensor_g2s(base, am, &full[st], 0, tl.slot0, k / 4);
     if (++st == kStages) {
      st = 0;
      ph ^= 1;
     }
    }
   }
  }
  return;
 }
 ptx::setmaxnreg_inc<232>();
 const int wg = warp >> 2, wp = warp & 3;
 const uint32_t ebuf = static_cast<uint32_t>(__cvta_generic_to_shared(ebufs)) + warp * 512;
 int st = 0;
 uint32_t ph = 0;
 uint4 sc{};
 const LaneRole role = lane_role<kGemm>(wg, wp, lane);
 if (!role.early && static_cast<int>(blockIdx.x) < tiles) {
  const Tile t0 = tile_at<kBlocks>(blockIdx.x, order, pt, cnt, seg);
  const uint8_t* a = tile_scales<kGemm>(p, t0.e, 0, t0.blk) + 2 * kPairBytes + role.pair;
  sc = scale_pairs(ptx::ld_global_nc(a), ptx::ld_global_nc(a + 4), ptx::ld_global_nc(a + 8), role.rg);
 }
 for (int t = blockIdx.x; t < tiles; t += gridDim.x) {
  const Tile tl = tile_at<kBlocks>(t, order, pt, cnt, seg);
  int* rrow = rrows + wg * kTileTokens;
  switch (tl.nb) {
   case 32:
    consume_tile<kGemm, kPush, 32>(p, tl, ring, full, empty, st, ph, wg, wp, lane, rrow, ebuf, &sc);
    break;
   case 64:
    consume_tile<kGemm, kPush, 64>(p, tl, ring, full, empty, st, ph, wg, wp, lane, rrow, ebuf, &sc);
    break;
   case 128:
    consume_tile<kGemm, kPush, 128>(p, tl, ring, full, empty, st, ph, wg, wp, lane, rrow, ebuf, &sc);
    break;
   default:
    consume_tile<kGemm, kPush, 256>(p, tl, ring, full, empty, st, ph, wg, wp, lane, rrow, ebuf, &sc);
    break;
  }
 }
}

struct GroupParams {
 const int32_t* topk_ids;
 const __nv_bfloat16* x;
 __nv_bfloat16* xg;
 int32_t* counts;
 int32_t* seg;
 int32_t* slot_route;
 int32_t* slot_expert;
 int32_t* block_counts;
 int32_t routes;
 int32_t local_start;
};

SGL_DEVICE int local_expert(const GroupParams& p, int r) {
 int e = r < p.routes ? p.topk_ids[r] - p.local_start : -1;
 return (e < 0 || e >= kLocalExperts) ? -1 : e;
}

__global__ void __launch_bounds__(1024) count_routes_kernel(const __grid_constant__ GroupParams p) {
 __shared__ int h[kLocalExperts];
 if (threadIdx.x < kLocalExperts) h[threadIdx.x] = 0;
 __syncthreads();
 const int e = local_expert(p, blockIdx.x * 1024 + threadIdx.x);
 const int lane = threadIdx.x & 31;
 const unsigned m = __match_any_sync(~0u, e);
 if (e >= 0 && lane == __ffs(m) - 1) atomicAdd(&h[e], __popc(m));
 __syncthreads();
 if (threadIdx.x < kLocalExperts) p.block_counts[blockIdx.x * kLocalExperts + threadIdx.x] = h[threadIdx.x];
}

__global__ void __launch_bounds__(1024) place_routes_kernel(const __grid_constant__ GroupParams p) {
 __shared__ int tot_w[32][kLocalExperts + 1], pre_w[32][kLocalExperts + 1], wc[32][kLocalExperts + 1];
 __shared__ int base[kLocalExperts], nsl;
 const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
 const int nblk = gridDim.x;
 int tot = 0, pre = 0;
 for (int b = warp; b < nblk; b += 32) {
  const int c = p.block_counts[b * kLocalExperts + lane];
  tot += c;
  if (b < static_cast<int>(blockIdx.x)) pre += c;
 }
 tot_w[warp][lane] = tot;
 pre_w[warp][lane] = pre;
 const int r = blockIdx.x * 1024 + threadIdx.x;
 const int e = local_expert(p, r);
 const unsigned m = __match_any_sync(~0u, e);
 wc[warp][lane] = 0;
 __syncwarp();
 if (e >= 0 && lane == __ffs(m) - 1) wc[warp][e] = __popc(m);
 __syncthreads();
 if (warp == 0) {
  int t = 0, q = 0;
  for (int w = 0; w < 32; ++w) {
   t += tot_w[w][lane];
   q += pre_w[w][lane];
  }
  int x = t;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
   const int y = __shfl_up_sync(~0u, x, o);
   if (lane >= o) x += y;
  }
  const int seg_e = x - t;
  base[lane] = seg_e + q;
  if (lane == 31) nsl = x;
  if (blockIdx.x == 0) {
   p.counts[lane] = t;
   p.seg[lane] = seg_e;
   if (lane == 31) p.seg[kLocalExperts] = x;
  }
  int acc = 0;
  for (int w = 0; w < 32; ++w) {
   const int c = wc[w][lane];
   wc[w][lane] = acc;
   acc += c;
  }
 }
 __syncthreads();
 if (r < p.routes && r >= nsl) p.slot_expert[r] = -1;
 if (e >= 0) {
  const int slot = base[e] + wc[warp][e] + __popc(m & ((1u << lane) - 1u));
  p.slot_route[slot] = r;
  p.slot_expert[slot] = e;
 }
}

__global__ void __launch_bounds__(256) gather_rows_kernel(const __grid_constant__ GroupParams p) {
 const int nsl = p.seg[kLocalExperts];
 const int lane = threadIdx.x & 31;
 for (int s = blockIdx.x * 8 + (threadIdx.x >> 5); s < nsl; s += gridDim.x * 8) {
  const int tok = p.slot_route[s] / 8;
  int4* dst = reinterpret_cast<int4*>(p.xg + static_cast<int64_t>(s) * kCols);
  const int* src = reinterpret_cast<const int*>(p.x + static_cast<int64_t>(tok) * kCols);
#pragma unroll 4
  for (int i = lane; i < 512; i += 32) {
   const int* q = src + 32 * (i >> 3) + 2 * ((i >> 1) & 3) + (i & 1);
   dst[i] = make_int4(q[0], q[8], q[16], q[24]);
  }
 }
}

inline CUtensorMap encode_map(
  CUtensorMapDataType type,
  int rank,
  const void* base,
  const uint64_t* dims,
  const uint64_t* strides_bytes,
  const uint32_t* box,
  CUtensorMapSwizzle swizzle) {
 CUtensorMap map;
 cuuint64_t d[5], s[4];
 cuuint32_t b[5], e[5];
 for (int i = 0; i < rank; ++i) {
  d[i] = dims[i];
  b[i] = box[i];
  e[i] = 1;
  if (i < rank - 1) s[i] = strides_bytes[i];
 }
 CHECK_CUDA(cuTensorMapEncodeTiled(
   &map,
   type,
   rank,
   const_cast<void*>(base),
   d,
   s,
   b,
   e,
   CU_TENSOR_MAP_INTERLEAVE_NONE,
   swizzle,
   CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
 return map;
}

template <int kGemm, bool kPush>
void launch_gemm(
  Params<kPush>& params,
  tvm::ffi::TensorView act,
  tvm::ffi::TensorView blocks,
  tvm::ffi::TensorView global_scale,
  tvm::ffi::TensorView counts,
  tvm::ffi::TensorView seg,
  tvm::ffi::TensorView slot_route) {
 using namespace host;
 constexpr int64_t kExpertBytes = int64_t{16} * kChunkBlocks<kGemm> * kBlockBytes;
 SymbolicSize R{"num_routes"}, E{"num_experts"};
 SymbolicDevice device_;
 device_.set_options<kDLCUDA>();
 TensorMatcher({R, kCols}).with_dtype<bf16_t>().with_device<kDLCUDA>(device_).ensure_alignment(16).verify(act);
 TensorMatcher({E, kExpertBytes})
   .with_dtype<uint8_t>()
   .with_device<kDLCUDA>(device_)
   .ensure_alignment(16)
   .verify(blocks);
 TensorMatcher({kLocalExperts}).with_dtype<int32_t>().with_device<kDLCUDA>(device_).verify(counts);
 TensorMatcher({kLocalExperts + 1}).with_dtype<int32_t>().with_device<kDLCUDA>(device_).verify(seg);
 TensorMatcher({R}).with_dtype<int32_t>().with_device<kDLCUDA>(device_).verify(slot_route);
 const uint64_t routes = R.unwrap(), experts = E.unwrap();
 CHECK_HOST(experts <= kLocalExperts) << "at most " << kLocalExperts << " local experts, got " << experts;
 CHECK_HOST(global_scale.numel() == experts && is_type<bf16_t>(global_scale.dtype()))
   << "global_scale holds one bf16 per expert";
 params.counts = static_cast<const int32_t*>(counts.data_ptr());
 params.seg = static_cast<const int32_t*>(seg.data_ptr());
 params.slot_route = static_cast<const int32_t*>(slot_route.data_ptr());
 params.gs = static_cast<const __nv_bfloat16*>(global_scale.data_ptr());
 params.out_ld = kCols;
 params.blocks = static_cast<const uint8_t*>(blocks.data_ptr());
 params.expert_bytes = kExpertBytes;
 TensorMaps m{};
 const uint64_t wd[4] = {256, 2, 16, experts * 16 * kChunkBlocks<kGemm>}, ws[3] = {1024, 2048, kBlockBytes};
 const uint32_t wb[4] = {256, 1, 8, 1};
 m.words = encode_map(CU_TENSOR_MAP_DATA_TYPE_UINT32, 4, blocks.data_ptr(), wd, ws, wb, CU_TENSOR_MAP_SWIZZLE_NONE);
 const uint64_t ad[3] = {64, routes, 64}, as[2] = {kCols * 2, 128};
 for (int i = 2; i < 6; ++i) {
  const uint32_t ab[3] = {64, 8u << i, kStageSteps / 4};
  m.act[i] = encode_map(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, act.data_ptr(), ad, as, ab, CU_TENSOR_MAP_SWIZZLE_128B);
 }
 const auto kernel = moe_s6_prefill_kernel<kGemm, kPush>;
 static_assert(kSmemBytes <= 227 * 1024, "dynamic shared memory above the sm_90 limit");
 CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
 const DLDevice device = device_.unwrap();
 LaunchKernel(runtime::get_sm_count(device.device_id), kThreads, device, kSmemBytes)(kernel, params, m);
}

}

inline void muse_spark_moe_s6_prefill_group(
  tvm::ffi::TensorView topk_ids,
  tvm::ffi::TensorView x,
  tvm::ffi::TensorView xg,
  tvm::ffi::TensorView counts,
  tvm::ffi::TensorView seg,
  tvm::ffi::TensorView slot_route,
  tvm::ffi::TensorView slot_expert,
  tvm::ffi::TensorView block_counts) {
 using namespace host;
 namespace mp = muse_spark::moe_prefill;
 SymbolicSize T{"num_tokens"}, R{"num_routes"}, B{"num_block_counts"};
 SymbolicDevice device_;
 device_.set_options<kDLCUDA>();
 TensorMatcher({T, 8}).with_dtype<int32_t>().with_device<kDLCUDA>(device_).verify(topk_ids);
 TensorMatcher({T, mp::kCols}).with_dtype<bf16_t>().with_device<kDLCUDA>(device_).ensure_alignment(4).verify(x);
 TensorMatcher({R, mp::kCols}).with_dtype<bf16_t>().with_device<kDLCUDA>(device_).ensure_alignment(16).verify(xg);
 TensorMatcher({mp::kLocalExperts}).with_dtype<int32_t>().with_device<kDLCUDA>(device_).verify(counts);
 TensorMatcher({mp::kLocalExperts + 1}).with_dtype<int32_t>().with_device<kDLCUDA>(device_).verify(seg);
 TensorMatcher({R}).with_dtype<int32_t>().with_device<kDLCUDA>(device_).verify(slot_route).verify(slot_expert);
 TensorMatcher({B}).with_dtype<int32_t>().with_device<kDLCUDA>(device_).verify(block_counts);
 const int64_t routes = R.unwrap(), num_blocks = div_ceil(routes, int64_t{1024});
 CHECK_HOST(routes == 8 * T.unwrap() && routes > 0) << "one slot row per route (8 per token), got " << routes;
 CHECK_HOST(B.unwrap() == num_blocks * mp::kLocalExperts) << "block_counts holds 32 counts per 1024 routes";
 const auto params = mp::GroupParams{
   .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
   .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
   .xg = static_cast<__nv_bfloat16*>(xg.data_ptr()),
   .counts = static_cast<int32_t*>(counts.data_ptr()),
   .seg = static_cast<int32_t*>(seg.data_ptr()),
   .slot_route = static_cast<int32_t*>(slot_route.data_ptr()),
   .slot_expert = static_cast<int32_t*>(slot_expert.data_ptr()),
   .block_counts = static_cast<int32_t*>(block_counts.data_ptr()),
   .routes = static_cast<int32_t>(routes),
   .local_start = 0,
 };
 const DLDevice device = device_.unwrap();
 LaunchKernel(static_cast<uint32_t>(num_blocks), 1024, device)(mp::count_routes_kernel, params);
 LaunchKernel(static_cast<uint32_t>(num_blocks), 1024, device)(mp::place_routes_kernel, params);
 const int64_t gather_blocks = std::min(div_ceil(routes, int64_t{8}), int64_t{1056});
 LaunchKernel(static_cast<uint32_t>(gather_blocks), 256, device)(mp::gather_rows_kernel, params);
}

template <int kGemm>
void muse_spark_moe_s6_prefill_gemm(
  tvm::ffi::TensorView act,
  tvm::ffi::TensorView blocks,
  tvm::ffi::TensorView global_scale,
  tvm::ffi::TensorView counts,
  tvm::ffi::TensorView seg,
  tvm::ffi::TensorView slot_route,
  tvm::ffi::TensorView out) {
 using namespace host;
 namespace mp = muse_spark::moe_prefill;
 TensorMatcher({act.size(0), mp::kCols}).with_dtype<bf16_t>().with_device<kDLCUDA>().ensure_alignment(16).verify(out);
 mp::Params<false> params{};
 params.out = static_cast<__nv_bfloat16*>(out.data_ptr());
 mp::launch_gemm<kGemm, false>(params, act, blocks, global_scale, counts, seg, slot_route);
}

inline void muse_spark_moe_s6_prefill_gemm2_push(
  tvm::ffi::TensorView act,
  tvm::ffi::TensorView blocks,
  tvm::ffi::TensorView global_scale,
  tvm::ffi::TensorView counts,
  tvm::ffi::TensorView seg,
  tvm::ffi::TensorView slot_route,
  tvm::ffi::TensorView owner_ptrs,
  int64_t tokens_per_owner) {
 using namespace host;
 namespace mp = muse_spark::moe_prefill;
 TensorMatcher({8}).with_dtype<int64_t>().with_device<kDLCPU>().verify(owner_ptrs);
 CHECK_HOST(act.size(0) == tokens_per_owner * 64) << "routes must be 8 owners x tokens_per_owner x 8";
 mp::Params<true> params{};
 const int64_t* ptrs = static_cast<const int64_t*>(owner_ptrs.data_ptr());
 for (int j = 0; j < 8; ++j) {
  CHECK_HOST(ptrs[j] != 0 && ptrs[j] % 16 == 0) << "owner buffer " << j << " is null or not 16-byte aligned";
  params.dst[j] = reinterpret_cast<__nv_bfloat16*>(ptrs[j]);
 }
 params.tper = static_cast<int32_t>(tokens_per_owner);
 mp::launch_gemm<2, true>(params, act, blocks, global_scale, counts, seg, slot_route);
}

}
