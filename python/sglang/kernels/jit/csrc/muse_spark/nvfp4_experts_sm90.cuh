#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>
#include <tvm/ffi/container/tensor.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>
namespace sglang {
namespace muse_spark::nvfp4_experts {
inline constexpr int kHidden = 4096;
inline constexpr int kTopK = 8;
inline constexpr int kMaxLocalExperts = 32;
inline constexpr int kSubtileCodeBytes = 512;
inline constexpr int kSubtileScaleBytes = 64;
inline constexpr int kUnitCodeBytes = 4 * kSubtileCodeBytes;
inline constexpr int kUnitScaleBytes = 4 * kSubtileScaleBytes;
inline constexpr int kUnitBytes = kUnitCodeBytes + kUnitScaleBytes;
inline constexpr int kGemm1RowBlocks = 2 * kHidden / 64;
inline constexpr int kGemm2RowBlocks = kHidden / 64;
inline constexpr int kHeaderBytes = 2048;
inline constexpr int kMaxSmemBytes = 232448;
inline constexpr int kSignalRing = 8;
inline constexpr int kConsumerWarps = 16;
inline constexpr int kConsumerThreads = kConsumerWarps * 32;
inline constexpr int kProducerWarp = kConsumerWarps;
inline constexpr int kSignalerWarp = kConsumerWarps + 1;
inline constexpr int kConsumerBarrier = 1;
inline constexpr int kSmallBitmapWords = 2;
inline constexpr int kPairPadding = kMaxLocalExperts * 8;
inline constexpr int kCounterTicket = 0;
inline constexpr int kCounterGatherClaim = 1;
inline constexpr int kCounterGatherDone = 2;
inline constexpr int kCounterGemm1Done = 3;
inline constexpr int kCounterTicketsDone = kCounterGemm1Done + kMaxLocalExperts;
inline constexpr int kCounterTokenClaim = kCounterTicketsDone + 1;
inline constexpr int kNumCounters = 64;
static_assert(kConsumerThreads * 8 == kHidden, "each consumer thread owns 8 columns of a row");
template <int kRows, int kTokens, int kTokenWords>
struct TileConfig {
  static_assert(kRows == 64 || kRows == 128 || kRows == 256);
  static constexpr int kTileRows = kRows;
  static constexpr int kTileTokens = kTokens;
  static constexpr int kRowBlocks = kRows / 64;
  static constexpr int kKParts = 4 / kRowBlocks;
  static constexpr int kSubtiles = kRows / 16;
  static constexpr bool kWgmma = kKParts == 1;
  static constexpr bool kPipelined = kWgmma && kTokens > 64;
  static constexpr bool kHalfTiles = kRows == 128;
  static constexpr int kTokenOctets = kTokens / 8;
  static constexpr int kTokenStep = kPipelined ? kTokens / 4 : kWgmma ? kTokens / 8 : 8;
  static_assert(kPairPadding >= kMaxLocalExperts * 7 + kTokenStep - 1);
  static constexpr int kAccFloats = kWgmma ? kTokens / 2 : 32;
  static constexpr int kWgmmaChunkK = kPipelined ? 64 : 256;
  static constexpr int kStageBytes =
      kWgmma ? (kWgmmaChunkK / 64) * (4 * kUnitBytes + kTokens * 128) : 16 * kUnitBytes + 16 * (2 * 512 + 16);
  static constexpr int kBitmapWords = kTokenWords;
  static constexpr int kMaxTokens = kWgmma ? kBitmapWords * 32 : kBitmapWords * 32 - 1;
  static constexpr int kPartialSlots = kHalfTiles ? kKParts - 1 : kKParts;
  static constexpr int kScratchBytes =
      kWgmma ? kMaxLocalExperts * (kBitmapWords * 4 + (kBitmapWords + 2) * 2)
             : kSubtiles * kPartialSlots * kTokenOctets * 32 * 16 + (kHalfTiles ? 4 * 3 * 32 * 16 : 0);
  static constexpr int kTileCopyBytes = kPipelined ? kConsumerWarps * 32 : 0;
  static constexpr int kFixedSmemBytes = (kWgmma ? 1024 : 0) + kHeaderBytes + kScratchBytes + kTileCopyBytes;
  static constexpr int kNumStages =
      std::min(kPipelined ? 8 : kWgmma ? 3 : 4, (kMaxSmemBytes - kFixedSmemBytes) / kStageBytes);
  static constexpr int kSmemBytes = kFixedSmemBytes + kNumStages * kStageBytes;
  static constexpr bool kEvictWeights = kMaxTokens <= kMaxLocalExperts * kTokens;
  static constexpr int kPartialBarriers = kPipelined ? 0 : kSubtiles;
  static constexpr int kThreads = (kConsumerWarps + (kPipelined ? 4 : 2)) * 32;
  static constexpr int kLaunchRegs = (65536 / kThreads) & ~7;
  static constexpr int kConsumerRegs = kPipelined ? 112 : 0;
  static constexpr int kProducerRegs = kPipelined ? 32 : 0;
  static_assert(!kPipelined || kConsumerWarps / 4 * kConsumerRegs + kProducerRegs <= kThreads / 128 * kLaunchRegs);
  static_assert(kWgmma ? (kTokens == 64 || kTokens == 128) : kTokens == 16);
  static_assert(!kWgmma || (kStageBytes % 1024 == 0 && (kWgmmaChunkK / 64) * 4 * kUnitBytes % 1024 == 0));
  static_assert(kNumStages >= 2 && (kWgmma || kTokenWords == kSmallBitmapWords));
};
struct Schedule {
  int32_t num_gemm1_tiles, num_tickets, num_padded_pairs;
  int32_t small_tail_tiles;
  int32_t unsplit_gemm2_tiles;
  uint32_t k_split_experts;
  int32_t expert[kMaxLocalExperts];
  int32_t pairs[kMaxLocalExperts];
  int32_t pos_base[kMaxLocalExperts];
  int32_t token_groups[kMaxLocalExperts];
  int32_t gemm1_tile_begin[kMaxLocalExperts + 1];
  int32_t gemm2_tile_begin[kMaxLocalExperts + 1];
  int32_t gemm1_tiles[kMaxLocalExperts];
  int32_t pos_begin[kMaxLocalExperts];
  union {
    uint32_t token_bitmap[kMaxLocalExperts * kSmallBitmapWords];
    struct {
      int32_t gather_token[2][8];
      uint32_t gather_zero_rows[2];
      int32_t gather_base[2];
      int32_t tile_tokens;
    };
  };
};
struct TileInfo {
  int32_t phase;
  int32_t expert;
  int32_t pos_base;
  int32_t num_tokens;
  int32_t row_tile;
  int32_t chunk_k;
  int16_t chunk, chunk_begin, chunk_end;
  int8_t k_split;
  int8_t half_tile;
};
static_assert(sizeof(TileInfo) == 32);
struct ExpertsParams {
  const uint8_t* __restrict__ w13_codes;
  const uint8_t* __restrict__ w13_scales;
  const uint8_t* __restrict__ w2_codes;
  const uint8_t* __restrict__ w2_scales;
  const float* __restrict__ w13_global_scale;
  const float* __restrict__ w2_global_scale;
  const float* __restrict__ norm_weight;
  const bf16_t* __restrict__ x;
  const int32_t* __restrict__ topk_ids;
  const float* __restrict__ topk_weights;
  bf16_t* x_sorted;
  bf16_t* act;
  float* y;
  int32_t* counters;
  bf16_t* out;
  int32_t num_tokens;
  int32_t pair_capacity;
  int32_t local_start;
  int32_t num_local;
  float eps;
  int32_t split_half_tiles;
  int32_t k_half_tiles;
  int32_t overflow_pass;
};
struct PipelinedParams : ExpertsParams {
  CUtensorMap weight_maps[4];
};
SGL_DEVICE uint32_t smem_addr(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
using device::ptx::mbar_arrive;
using device::ptx::mbar_init;
using device::warp::inclusive_sum;
SGL_DEVICE void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  device::ptx::mbar_arrive_expect_tx(bar, bytes);
}
SGL_DEVICE void mbar_wait(uint64_t* bar, uint32_t parity) {
  device::ptx::mbar_wait_parity(bar, parity);
}
SGL_DEVICE void mbar_wait_at(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=: mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity));
}
SGL_DEVICE void mbar_expect_tx_at(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes));
}
SGL_DEVICE void store_tile_info(uint32_t addr, const TileInfo& info) {
  uint4 v[2];
  memcpy(v, &info, sizeof(info));
  asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n st.shared.v4.b32 [%0 + 16], {%5, %6, %7, %8};" ::"r"(addr),
               "r"(v[0].x), "r"(v[0].y), "r"(v[0].z), "r"(v[0].w), "r"(v[1].x), "r"(v[1].y), "r"(v[1].z), "r"(v[1].w)
               : "memory");
}
SGL_DEVICE void bulk_copy_to_smem(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
      "l"(src), "r"(bytes), "r"(bar) : "memory");
}
SGL_DEVICE void bulk_copy_to_smem_evict_first(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::
      "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(policy) : "memory");
}
SGL_DEVICE void tensor_copy_3d_to_smem(uint32_t dst, const void* map, int32_t y, int32_t z, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];" ::
      "r"(dst), "l"(map), "r"(0), "r"(y), "r"(z), "r"(bar) : "memory");
}
SGL_DEVICE void bulk_prefetch_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}
SGL_DEVICE void fence_proxy_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
SGL_DEVICE void fence_mbar_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
SGL_DEVICE int32_t load_acquire(const int32_t* ptr) {
  int32_t value;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(value) : "l"(ptr) : "memory");
  return value;
}
SGL_DEVICE void wait_counter(const int32_t* counter, int32_t target) {
  while (load_acquire(counter) < target) {
  }
}
SGL_DEVICE void mbar_arrive_if(uint32_t bar, bool pred) {
  asm volatile("{\n .reg .pred p;\n setp.ne.u32 p, %1, 0;\n @p mbarrier.arrive.shared.b64 _, [%0];\n}\n" ::"r"(bar),
      "r"(static_cast<uint32_t>(pred)) : "memory");
}
SGL_DEVICE void named_barrier_sync(int id, int num_threads) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(num_threads) : "memory");
}
SGL_DEVICE void consumer_sync() {
  named_barrier_sync(kConsumerBarrier, kConsumerThreads);
}
SGL_DEVICE uint32_t bf16x2_mul(uint32_t a, uint32_t s, bool hi) {
  const bf16x2_t sv = *reinterpret_cast<bf16x2_t*>(&s);
  const bf16x2_t r = __hmul2(*reinterpret_cast<bf16x2_t*>(&a), hi ? __high2bfloat162(sv) : __low2bfloat162(sv));
  return *reinterpret_cast<const uint32_t*>(&r);
}
SGL_DEVICE void ldmatrix_x4(uint32_t addr, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
SGL_DEVICE void mma_bf16(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
template <int kRegs, bool kIncrease>
SGL_DEVICE void set_max_registers() {
  static_assert(kRegs >= 24 && kRegs <= 256 && kRegs % 8 == 0);
  if constexpr (kIncrease)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kRegs));
  else
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kRegs));
}
SGL_DEVICE void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
SGL_DEVICE void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
template <int kPending>
SGL_DEVICE void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(kPending) : "memory");
}
SGL_DEVICE void keep_alive(uint32_t& r) {
  asm volatile("" : "+r"(r)::"memory");
}
SGL_DEVICE void keep_alive(float& r) {
  asm volatile("" : "+f"(r)::"memory");
}
template <int kTokens>
SGL_DEVICE void wgmma_bf16(float* d, const uint32_t* a, uint64_t desc, int accumulate);
// clang-format off
#define SGL_ACC4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define SGL_ACC16(i) SGL_ACC4(i), SGL_ACC4(i + 4), SGL_ACC4(i + 8), SGL_ACC4(i + 12)
#define SGL_ACC32(i) SGL_ACC16(i), SGL_ACC16(i + 16)
#define SGL_DEFINE_WGMMA_BF16(TOKENS, ACC_REGS, A_REGS, DESC, PRED, ...)                           \
  template <>                                                                                        \
  SGL_DEVICE void wgmma_bf16<TOKENS>(                                                                \
      float* d, const uint32_t* a, uint64_t desc, int accumulate) {                                  \
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, " PRED ", 0;\n"                                 \
                 "wgmma.mma_async.sync.aligned.m64n" #TOKENS "k16.f32.bf16.bf16 "                    \
                 "{" ACC_REGS "}, {" A_REGS "}, " DESC ", p, 1, 1, 0;\n}\n"                          \
                 : __VA_ARGS__                                                                       \
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(accumulate));          \
  }
#define SGL_REGS_0_15 "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15"
#define SGL_REGS_16_31 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31"
SGL_DEFINE_WGMMA_BF16(8, "%0,%1,%2,%3", "%4,%5,%6,%7", "%8", "%9", SGL_ACC4(0))
SGL_DEFINE_WGMMA_BF16(16, "%0,%1,%2,%3,%4,%5,%6,%7", "%8,%9,%10,%11", "%12", "%13", SGL_ACC4(0), SGL_ACC4(4))
SGL_DEFINE_WGMMA_BF16(24, "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11", "%12,%13,%14,%15", "%16", "%17",
    SGL_ACC4(0), SGL_ACC4(4), SGL_ACC4(8))
SGL_DEFINE_WGMMA_BF16(32, SGL_REGS_0_15, "%16,%17,%18,%19", "%20", "%21", SGL_ACC16(0))
SGL_DEFINE_WGMMA_BF16(40, SGL_REGS_0_15 ",%16,%17,%18,%19", "%20,%21,%22,%23", "%24", "%25", SGL_ACC16(0), SGL_ACC4(16))
SGL_DEFINE_WGMMA_BF16(48, SGL_REGS_0_15 ",%16,%17,%18,%19,%20,%21,%22,%23", "%24,%25,%26,%27", "%28", "%29",
    SGL_ACC16(0), SGL_ACC4(16), SGL_ACC4(20))
SGL_DEFINE_WGMMA_BF16(56, SGL_REGS_0_15 ",%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27", "%28,%29,%30,%31",
    "%32", "%33", SGL_ACC16(0), SGL_ACC4(16), SGL_ACC4(20), SGL_ACC4(24))
SGL_DEFINE_WGMMA_BF16(64, SGL_REGS_0_15 "," SGL_REGS_16_31, "%32,%33,%34,%35", "%36", "%37", SGL_ACC32(0))
#define SGL_REGS_32_47 "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47"
#define SGL_REGS_48_63 "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63"
SGL_DEFINE_WGMMA_BF16(96, SGL_REGS_0_15 "," SGL_REGS_16_31 "," SGL_REGS_32_47, "%48,%49,%50,%51", "%52", "%53",
    SGL_ACC32(0), SGL_ACC16(32))
SGL_DEFINE_WGMMA_BF16(128, SGL_REGS_0_15 "," SGL_REGS_16_31 "," SGL_REGS_32_47 "," SGL_REGS_48_63,
    "%64,%65,%66,%67", "%68", "%69", SGL_ACC32(0), SGL_ACC32(32))
#undef SGL_REGS_0_15
#undef SGL_REGS_16_31
#undef SGL_REGS_32_47
#undef SGL_REGS_48_63
#undef SGL_DEFINE_WGMMA_BF16
#undef SGL_ACC32
#undef SGL_ACC16
#undef SGL_ACC4
// clang-format on
struct BlockScales {
  uint32_t row_lo, row_hi;
};
SGL_DEVICE BlockScales expand_scales(uint32_t packed) {
  return {
      (__byte_perm(packed, 0, 0x4240) << 4) + 0x70007000u,
      (__byte_perm(packed, 0, 0x4341) << 4) + 0x70007000u,
  };
}
SGL_DEVICE void expand_weights(uint32_t word, BlockScales scales, int k16, uint32_t* a) {
  constexpr uint32_t kCodeMask = 0x81C081C0u;
  const uint32_t r0 = word & kCodeMask;
  const uint32_t r1 = (word << 4) & kCodeMask;
  const uint32_t r2 = __funnelshift_r(word, word, 6) & kCodeMask;
  const uint32_t r3 = ((word << 6) ^ (word >> 2)) & kCodeMask;
  a[0] = bf16x2_mul(r0, scales.row_lo, k16 & 1);
  a[1] = bf16x2_mul(r1, scales.row_hi, k16 & 1);
  a[2] = bf16x2_mul(r2, scales.row_lo, k16 & 1);
  a[3] = bf16x2_mul(r3, scales.row_hi, k16 & 1);
}
template <int kTokens, int kGroups, int kAcc>
SGL_DEVICE void
wgmma_stage(float (&acc)[kAcc], const uint8_t* codes, const uint8_t* scales, uint32_t act_addr, int accumulate) {
  uint32_t a[2][16];
  const uint32_t act_field = __shfl_sync(0xffffffffu, ((act_addr >> 4) & 0x3FFFu) | (1u << 16), 0);
  const uint64_t desc_base = (static_cast<uint64_t>(0x40000040u) << 32) | act_field;
  uint4 next_codes = *reinterpret_cast<const uint4*>(codes);
  uint2 next_scales = *reinterpret_cast<const uint2*>(scales);
#pragma unroll
  for (int j = 0; j < kGroups; ++j) {
    const uint4 q = next_codes;
    const BlockScales s01 = expand_scales(next_scales.x);
    const BlockScales s23 = expand_scales(next_scales.y);
    uint32_t* aj = a[j & 1];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      expand_weights((&q.x)[i], i < 2 ? s01 : s23, i, aj + 4 * i);
    wgmma_fence();
#pragma unroll
    for (int i = 0; i < 4; ++i)
      wgmma_bf16<kTokens>(acc, aj + 4 * i, desc_base + static_cast<uint64_t>((j * kTokens * 128 + i * 32) >> 4),
          (j == 0 && i == 0) ? accumulate : 1);
    wgmma_commit();
    if (j + 1 < kGroups) {
      next_codes = *reinterpret_cast<const uint4*>(codes + (j + 1) * kUnitCodeBytes);
      next_scales = *reinterpret_cast<const uint2*>(scales + (j + 1) * kUnitScaleBytes);
    }
    wgmma_wait<1>();
    if (j > 0) {
#pragma unroll
      for (int r = 0; r < 16; ++r)
        keep_alive(a[(j - 1) & 1][r]);
    }
  }
  wgmma_wait<0>();
#pragma unroll
  for (int r = 0; r < 16; ++r)
    keep_alive(a[(kGroups - 1) & 1][r]);
#pragma unroll
  for (int r = 0; r < kTokens / 2; ++r)
    keep_alive(acc[r]);
}
template <int kTokens, int kAcc>
SGL_DEVICE void wgmma_stage_k64(float (&acc)[kAcc], uint32_t (&a)[2][4], const uint8_t* codes, const uint8_t* scales,
    uint32_t act_addr, bool first, uint32_t release_bar, bool release) {
  const uint32_t act_field = __shfl_sync(0xffffffffu, ((act_addr >> 4) & 0x3FFFu) | (1u << 16), 0);
  const uint64_t desc_base = (static_cast<uint64_t>(0x40000040u) << 32) | act_field;
  const uint2 sv = *reinterpret_cast<const uint2*>(scales);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t* frag = a[i & 1];
    const uint32_t word = *reinterpret_cast<const uint32_t*>(codes + 4 * i);
    expand_weights(word, expand_scales(i < 2 ? sv.x : sv.y), i, frag);
    wgmma_fence();
    wgmma_bf16<kTokens>(acc, frag, desc_base + 2 * i, (first && i == 0) ? 0 : 1);
    wgmma_commit();
    wgmma_wait<1>();
#pragma unroll
    for (int r = 0; r < 4; ++r)
      keep_alive(a[(i + 1) & 1][r]);
    if (i == 0) {
      __syncwarp();
      mbar_arrive_if(release_bar, release);
    }
  }
}
template <int kOctets, int kAccSets, int kGroups, int kPitch>
SGL_DEVICE void mma_stage(float (&acc)[32], const uint8_t* codes, const uint8_t* scales, uint32_t act_addr) {
#pragma unroll
  for (int j = 0; j < kGroups; ++j) {
    const uint4 q = *reinterpret_cast<const uint4*>(codes + j * kUnitCodeBytes);
    const uint2 sv = *reinterpret_cast<const uint2*>(scales + j * kUnitScaleBytes);
    const BlockScales s01 = expand_scales(sv.x);
    const BlockScales s23 = expand_scales(sv.y);
    uint32_t b[kOctets][8];
#pragma unroll
    for (int o = 0; o < kOctets; ++o) {
      ldmatrix_x4(act_addr + j * 128 + o * 8 * kPitch, b[o]);
      ldmatrix_x4(act_addr + j * 128 + o * 8 * kPitch + 64, b[o] + 4);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t a[4];
      expand_weights((&q.x)[i], i < 2 ? s01 : s23, i, a);
      float* set = acc + (i % kAccSets) * kOctets * 4;
#pragma unroll
      for (int o = 0; o < kOctets; ++o)
        mma_bf16(set + o * 4, a, b[o] + 2 * i);
    }
  }
}
template <int kOctets, int kAccSets>
SGL_DEVICE void fold_accumulator_sets(float (&acc)[32]) {
#pragma unroll
  for (int s = 1; s < kAccSets; ++s)
#pragma unroll
    for (int i = 0; i < kOctets * 4; ++i) {
      acc[i] += acc[s * kOctets * 4 + i];
      acc[s * kOctets * 4 + i] = 0.f;
    }
}
template <int kRows, int kStageBytes>
SGL_DEVICE int choose_chunk_k(int padded_tokens) {
  constexpr int kBlocks = kRows / 64;
  constexpr int kParts = 4 / kBlocks;
#pragma unroll
  for (int k = 1024; k > 64 * kParts; k >>= 1)
    if (kBlocks * (k / 64) * kUnitBytes + padded_tokens * (2 * k + 16) <= kStageBytes) return k;
  return 64 * kParts;
}
template <int kStep>
SGL_DEVICE int pad_tokens(int num_tokens) {
  static_assert(kStep % 8 == 0 && (kStep & (kStep - 1)) == 0);
  return (num_tokens + kStep - 1) & ~(kStep - 1);
}
SGL_DEVICE float silu(float v) {
  return v / (1.f + expf(-v));
}
SGL_DEVICE size_t swizzled_index(int col8, int pos, int pair_capacity) {
  return (static_cast<size_t>(col8 >> 3) * pair_capacity + pos) * 64 + (((col8 & 7) ^ (pos & 7)) << 3);
}
template <typename Cfg>
struct SharedState {
  uint64_t* full;
  uint64_t* empty;
  uint64_t* signal_posted;
  uint64_t* signal_free;
  uint64_t* partial_read;
  uint64_t* partial_ready;
  uint64_t* gathered;
  TileInfo* info;
  int32_t* signal_expert;
  int32_t* subtiles_done;
  Schedule* schedule;
  uint64_t* half_partial_read;
  uint64_t* half_partial_ready;
  uint8_t* stages;
  uint8_t* scratch;
  TileInfo* tile_copy;
  static constexpr int kBarrierWords = 2 * Cfg::kNumStages + 2 * kSignalRing + 2 * Cfg::kPartialBarriers + 9;
  static constexpr int kInfoPad = Cfg::kPipelined ? kBarrierWords % 2 : 0;
  SGL_DEVICE explicit SharedState(uint8_t* base) {
    full = reinterpret_cast<uint64_t*>(base);
    empty = full + Cfg::kNumStages;
    signal_posted = empty + Cfg::kNumStages;
    signal_free = signal_posted + kSignalRing;
    partial_read = signal_free + kSignalRing;
    partial_ready = partial_read + Cfg::kPartialBarriers;
    gathered = partial_ready + Cfg::kPartialBarriers;
    half_partial_read = gathered + 1;
    half_partial_ready = half_partial_read + 4;
    info = reinterpret_cast<TileInfo*>(half_partial_ready + 4 + kInfoPad);
    signal_expert = reinterpret_cast<int32_t*>(info + Cfg::kNumStages);
    subtiles_done = signal_expert + kSignalRing;
    schedule = reinterpret_cast<Schedule*>(subtiles_done + 2);
    stages = base + kHeaderBytes;
    scratch = stages + Cfg::kNumStages * Cfg::kStageBytes;
    tile_copy = reinterpret_cast<TileInfo*>(scratch + Cfg::kScratchBytes);
  }
  static constexpr size_t kHeaderUsed =
      sizeof(uint64_t) * (kBarrierWords + kInfoPad) +
      sizeof(TileInfo) * Cfg::kNumStages + sizeof(int32_t) * (kSignalRing + 2) + sizeof(Schedule);
  static_assert(kHeaderUsed <= kHeaderBytes, "shared memory header overflow");
  SGL_DEVICE uint32_t* bitmap() const {
    return reinterpret_cast<uint32_t*>(scratch);
  }
  SGL_DEVICE uint16_t* bitmap_prefix() const {
    return reinterpret_cast<uint16_t*>(bitmap() + kMaxLocalExperts * Cfg::kBitmapWords);
  }
  SGL_DEVICE float4* partial_sums() const {
    return reinterpret_cast<float4*>(scratch);
  }
  SGL_DEVICE float4* half_partial_sums() const {
    return partial_sums() + Cfg::kSubtiles * Cfg::kPartialSlots * Cfg::kTokenOctets * 32;
  }
};
template <typename Cfg>
SGL_DEVICE SharedState<Cfg> fresh_shared_state() {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint32_t align = (1024u - (smem_addr(smem_raw) & 1023u)) & 1023u;
  asm volatile("" : "+r"(align));
  return SharedState<Cfg>(smem_raw + align);
}
SGL_DEVICE bool is_local(int32_t global_id, const ExpertsParams& p, int& local_id) {
  local_id = global_id - p.local_start;
  return static_cast<uint32_t>(local_id) < static_cast<uint32_t>(p.num_local);
}
template <typename Cfg>
SGL_DEVICE int sorted_position(const SharedState<Cfg>& sm, int e, int token) {
  const Schedule* S = sm.schedule;
  if constexpr (Cfg::kWgmma) {
    const int word = token >> 5;
    return S->pos_begin[e] + sm.bitmap_prefix()[e * (Cfg::kBitmapWords + 1) + word] +
           __popc(sm.bitmap()[e * Cfg::kBitmapWords + word] & ((1u << (token & 31)) - 1u));
  } else {
    const uint64_t bits = static_cast<uint64_t>(S->token_bitmap[kSmallBitmapWords * e + 1]) << 32 |
                          S->token_bitmap[kSmallBitmapWords * e];
    return S->pos_begin[e] + __popcll(bits & ((1ull << token) - 1ull));
  }
}
template <typename Cfg>
__device__ __noinline__ void build_bitmap_prefix(int num_tokens) {
  const SharedState<Cfg> sm = fresh_shared_state<Cfg>();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int words = (num_tokens + 31) >> 5;
  for (int e = warp - 1; e < kMaxLocalExperts; e += Cfg::kThreads / 32 - 1) {
    const uint32_t* bits = sm.bitmap() + e * Cfg::kBitmapWords;
    uint16_t* prefix = sm.bitmap_prefix() + e * (Cfg::kBitmapWords + 1);
    int running = 0;
    for (int w0 = 0; w0 < words; w0 += 32) {
      const int w = w0 + lane;
      const int n = w < words ? __popc(bits[w]) : 0;
      const int inclusive = inclusive_sum(n, lane);
      if (w < words) prefix[w] = static_cast<uint16_t>(running + inclusive - n);
      running += __shfl_sync(0xffffffffu, inclusive, 31);
    }
    if (lane == 0) prefix[Cfg::kBitmapWords] = static_cast<uint16_t>(running);
  }
}
template <typename Cfg>
SGL_DEVICE void build_schedule(const ExpertsParams& p, const SharedState<Cfg>& sm) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int num_pairs = p.num_tokens * kTopK;
  Schedule* S = sm.schedule;
  int32_t* pair_count = reinterpret_cast<int32_t*>(sm.stages);
  int32_t* order = pair_count + kMaxLocalExperts;
  constexpr int kIdBatch = Cfg::kWgmma ? 4 : 1, kIdVec = Cfg::kPipelined ? 4 : 1;
  const bool vector_ids = kIdVec > 1 && (reinterpret_cast<uintptr_t>(p.topk_ids) & 15u) == 0u;
  const int id_width = vector_ids ? kIdVec : 1;
  auto load_ids = [&](int base, int32_t* ids) {
#pragma unroll
    for (int k = 0; k < kIdBatch; ++k) {
      const int i = (base + k * Cfg::kThreads) * id_width;
      if constexpr (kIdVec > 1) {
        if (vector_ids) {
          const int4 v = i < num_pairs ? *reinterpret_cast<const int4*>(p.topk_ids + i) : make_int4(-1, -1, -1, -1);
          memcpy(ids + k * kIdVec, &v, sizeof(v));
          continue;
        }
      }
      ids[k * kIdVec] = i < num_pairs ? p.topk_ids[i] : -1;
    }
  };
  int32_t first_ids[kIdBatch * kIdVec];
  load_ids(tid, first_ids);
  if (Cfg::kWgmma && tid == 0) {
    const uint32_t total = static_cast<uint32_t>(p.num_tokens) * kHidden * 2;
    const uint32_t slice = ((total + gridDim.x - 1) / gridDim.x + 15u) & ~15u;
    const uint32_t begin = blockIdx.x * slice;
    if (begin < total) bulk_prefetch_l2(reinterpret_cast<const uint8_t*>(p.x) + begin, min(slice, total - begin));
  }
  if (tid == 0) {
    for (int s = 0; s < Cfg::kNumStages; ++s) {
      mbar_init(&sm.full[s], 1);
      mbar_init(&sm.empty[s], kConsumerWarps);
    }
    for (int s = 0; s < kSignalRing; ++s) {
      mbar_init(&sm.signal_posted[s], 1);
      mbar_init(&sm.signal_free[s], 1);
    }
    for (int s = 0; s < Cfg::kPartialBarriers; ++s) {
      mbar_init(&sm.partial_read[s], 1);
      mbar_init(&sm.partial_ready[s], Cfg::kKParts > 1 ? (Cfg::kKParts - 1) * 32 : 1);
    }
    for (int s = 0; s < 4; ++s) {
      mbar_init(&sm.half_partial_read[s], 1);
      mbar_init(&sm.half_partial_ready[s], 3 * 32);
    }
    mbar_init(sm.gathered, 1);
    sm.subtiles_done[0] = sm.subtiles_done[1] = 0;
    fence_mbar_init();
  }
  if (tid < kMaxLocalExperts) pair_count[tid] = 0;
  if constexpr (Cfg::kWgmma) {
    for (int i = tid; i < kMaxLocalExperts * Cfg::kBitmapWords; i += Cfg::kThreads)
      sm.bitmap()[i] = 0u;
  } else {
    if (tid < kMaxLocalExperts * kSmallBitmapWords) S->token_bitmap[tid] = 0u;
  }
  __syncthreads();
  auto count_ids = [&](int base, const int32_t* ids) {
#pragma unroll
    for (int k = 0; k < kIdBatch * kIdVec; ++k) {
      if (k % kIdVec != 0 && !vector_ids) continue;
      const int i = (base + k / kIdVec * Cfg::kThreads) * id_width + k % kIdVec;
      int e;
      if (i >= num_pairs || !is_local(ids[k], p, e)) continue;
      const int token = i / kTopK;
      atomicAdd(&pair_count[e], 1);
      uint32_t* bitmap = Cfg::kWgmma ? sm.bitmap() + e * Cfg::kBitmapWords : S->token_bitmap + e * kSmallBitmapWords;
      atomicOr(&bitmap[token >> 5], 1u << (token & 31));
    }
  };
  count_ids(tid, first_ids);
  for (int base = tid + kIdBatch * Cfg::kThreads; base * id_width < num_pairs; base += kIdBatch * Cfg::kThreads) {
    int32_t ids[kIdBatch * kIdVec];
    load_ids(base, ids);
    count_ids(base, ids);
  }
  __syncthreads();
  if constexpr (Cfg::kPipelined) {
    if (warp > 0) build_bitmap_prefix<Cfg>(p.num_tokens);
  } else if (Cfg::kWgmma && warp == 1) {
    const int words = (p.num_tokens + 31) >> 5;
    uint16_t* prefix = sm.bitmap_prefix() + lane * (Cfg::kBitmapWords + 1);
    int running = 0;
    for (int w = 0; w < words; ++w) {
      prefix[w] = static_cast<uint16_t>(running);
      running += __popc(sm.bitmap()[lane * Cfg::kBitmapWords + w]);
    }
    prefix[Cfg::kBitmapWords] = static_cast<uint16_t>(running);
  }
  if (warp == 0) {
    const int count = pair_count[lane];
    const int padded = (count + 7) & ~7;
    const int pos_end = inclusive_sum(padded, lane);
    const int pos_begin = pos_end - padded;
    int rank = 0;
    for (int o = 0; o < kMaxLocalExperts; ++o) {
      const int other = pair_count[o];
      rank += (other > count) || (other == count && o < lane);
    }
    if constexpr (Cfg::kWgmma) {
      const int active = __popc(__ballot_sync(0xffffffffu, count > 0));
      order[rank >= active ? rank : (rank < (active + 1) / 2 ? 2 * rank : 2 * (active - 1 - rank) + 1)] = lane;
    } else {
      order[rank] = lane;
    }
    __syncwarp();
    const int expert = order[lane];
    const int pairs = pair_count[expert];
    int tile_tokens = Cfg::kTileTokens;
    if constexpr (Cfg::kPipelined) {
      const int full_groups = __reduce_add_sync(0xffffffffu, (pairs + Cfg::kTileTokens - 1) / Cfg::kTileTokens);
      if (full_groups * (2 * kHidden / Cfg::kTileRows) < static_cast<int>(gridDim.x))
        tile_tokens = Cfg::kTileTokens / 2;
    }
    const int groups = (pairs + tile_tokens - 1) / tile_tokens;
    const int gemm1_tiles = groups * (2 * kHidden / Cfg::kTileRows), gemm2_tiles = groups * (kHidden / Cfg::kTileRows);
    const int end1 = inclusive_sum(gemm1_tiles, lane), end2 = inclusive_sum(gemm2_tiles, lane);
    S->expert[lane] = expert;
    S->pairs[lane] = pairs;
    S->pos_base[lane] = __shfl_sync(0xffffffffu, pos_begin, expert);
    S->token_groups[lane] = groups;
    S->gemm1_tile_begin[lane] = end1 - gemm1_tiles;
    S->gemm2_tile_begin[lane] = end2 - gemm2_tiles;
    S->gemm1_tiles[lane] = ((count + tile_tokens - 1) / tile_tokens) * (2 * kHidden / Cfg::kTileRows);
    S->pos_begin[lane] = pos_begin;
    int small_tail = 0;
    if constexpr (Cfg::kHalfTiles) {
      const int big = __popc(__ballot_sync(0xffffffffu, pairs > 8));
      small_tail = __reduce_add_sync(0xffffffffu, lane >= big ? gemm2_tiles : 0);
    }
    int unsplit = 0, halves = 0;
    uint32_t split_experts = 0u;
    if constexpr (Cfg::kWgmma) {
      const int all_gemm2 = __shfl_sync(0xffffffffu, end2, 31);
      halves = min(all_gemm2, p.k_half_tiles);
      unsplit = all_gemm2 - halves;
      split_experts = __reduce_or_sync(0xffffffffu, (end2 > unsplit && gemm2_tiles > 0) ? (1u << expert) : 0u);
    }
    if constexpr (Cfg::kPipelined) {
      const int r = pairs % tile_tokens, tail = groups >= 3 && 4 * r <= tile_tokens ? 3 : 2;
      const bool whole = end2 <= unsplit || end2 - gemm2_tiles >= unsplit;
      const bool even = whole && tile_tokens == Cfg::kTileTokens && r > 0 && 2 * r <= tile_tokens && groups >= 2;
      S->token_groups[lane] = groups | (even ? groups - tail : groups) << 8;
    }
    if (lane == 31) {
      S->gemm1_tile_begin[kMaxLocalExperts] = end1;
      S->gemm2_tile_begin[kMaxLocalExperts] = end2;
      S->num_gemm1_tiles = end1;
      S->num_tickets = Cfg::kWgmma ? end1 + unsplit + 2 * halves : end1 + end2;
      S->num_padded_pairs = pos_end;
      S->small_tail_tiles = small_tail;
      S->unsplit_gemm2_tiles = unsplit;
      S->k_split_experts = split_experts;
      if constexpr (Cfg::kPipelined) S->tile_tokens = tile_tokens;
    }
  }
  __syncthreads();
}
struct Tile {
  int phase = 0, expert = 0, row_tile = 0, num_tokens = 0, padded_tokens = 0, pos_base = 0;
  int chunk_k = 0, token_group = 0, chunk_begin = 0, chunk_end = 0;
  bool k_split = false, half_tile = false;
};
template <typename Cfg>
SGL_DEVICE int num_half_split_tiles(const ExpertsParams& p, const Schedule* S) {
  return Cfg::kHalfTiles ? min(p.split_half_tiles, S->small_tail_tiles) : 0;
}
template <typename Cfg>
SGL_DEVICE void run_producer(const ExpertsParams& p, const SharedState<Cfg>& sm, int first_ticket) {
  constexpr int kTileTokens = Cfg::kTileTokens;
  const int lane = threadIdx.x & 31;
  const Schedule* S = sm.schedule;
  const int num_gemm1 = S->num_gemm1_tiles;
  const int num_split = num_half_split_tiles<Cfg>(p, S);
  const int num_tickets = S->num_tickets + num_split;
  const int first_half_ticket = S->num_tickets - num_split;
  auto decode = [&](int ticket) {
    Tile t;
    int half = -1;
    if (num_split > 0 && ticket >= first_half_ticket) {
      half = (ticket - first_half_ticket) & 1;
      ticket = first_half_ticket + ((ticket - first_half_ticket) >> 1);
    }
    t.phase = ticket < num_gemm1 ? 1 : 2;
    int index = t.phase == 1 ? ticket : ticket - num_gemm1;
    int part = 0, parts = 1;
    if (Cfg::kWgmma && t.phase == 2 && index >= S->unsplit_gemm2_tiles) {
      const int u = index - S->unsplit_gemm2_tiles;
      part = u & 1;
      parts = 2;
      index = S->unsplit_gemm2_tiles + (u >> 1);
      t.k_split = true;
    }
    const int32_t* tile_begin = t.phase == 1 ? S->gemm1_tile_begin : S->gemm2_tile_begin;
    int k = 0;
#pragma unroll
    for (int step = kMaxLocalExperts / 2; step > 0; step >>= 1)
      if (tile_begin[k + step] <= index) k += step;
    index -= tile_begin[k];
    t.expert = S->expert[k];
    const int groups = S->token_groups[k];
    t.row_tile = index / groups;
    t.token_group = index - t.row_tile * groups;
    t.num_tokens = min(kTileTokens, S->pairs[k] - t.token_group * kTileTokens);
    t.padded_tokens = pad_tokens<Cfg::kTokenStep>(t.num_tokens);
    t.pos_base = S->pos_base[k] + t.token_group * kTileTokens;
    t.chunk_k = Cfg::kWgmma ? Cfg::kWgmmaChunkK : choose_chunk_k<Cfg::kTileRows, Cfg::kStageBytes>(t.padded_tokens);
    if (half >= 0) {
      t.row_tile = t.row_tile * 2 + half;
      t.chunk_k = choose_chunk_k<64, Cfg::kStageBytes>(t.padded_tokens);
      t.half_tile = true;
    }
    const int chunks = kHidden / t.chunk_k;
    t.chunk_begin = part * chunks / parts;
    t.chunk_end = t.chunk_begin + chunks / parts;
    return t;
  };
  auto tile_token = [&](const Tile& t) {
    int token = 0;
    const uint32_t b0 = S->token_bitmap[kSmallBitmapWords * t.expert],
                   b1 = S->token_bitmap[kSmallBitmapWords * t.expert + 1];
    const int r = t.token_group * kTileTokens + lane, in_b0 = __popc(b0);
    if (lane < t.num_tokens)
      token = r < in_b0 ? static_cast<int>(__fns(b0, 0, r + 1)) : 32 + static_cast<int>(__fns(b1, 0, r - in_b0 + 1));
    return token;
  };
  int stage = 0;
  uint32_t empty_parity = 1;
  bool gathered = false;
  bool dependency_met_early = false;
  int ticket = __shfl_sync(0xffffffffu, first_ticket, 0);
  Tile t;
  int token = 0;
  if (ticket < num_tickets) {
    t = decode(ticket);
    if (!Cfg::kWgmma && t.phase == 1) token = tile_token(t);
  }
  if constexpr (Cfg::kWgmma) mbar_wait(sm.gathered, 0);
  while (ticket < num_tickets) {
    const int row_blocks = t.half_tile ? 1 : Cfg::kRowBlocks;
    const int groups = t.chunk_k / 64;
    const size_t first_unit = (static_cast<size_t>(t.expert) * (t.phase == 1 ? kGemm1RowBlocks : kGemm2RowBlocks) +
                               static_cast<size_t>(t.row_tile) * row_blocks) *
                              64;
    const uint8_t* codes = (t.phase == 1 ? p.w13_codes : p.w2_codes) + first_unit * kUnitCodeBytes;
    const uint8_t* scales = (t.phase == 1 ? p.w13_scales : p.w2_scales) + first_unit * kUnitScaleBytes;
    bool dependency_met = t.phase == 1 ? (!Cfg::kWgmma || gathered) : dependency_met_early;
    const uint32_t weight_bytes = row_blocks * groups * kUnitBytes;
    const uint32_t act_bytes = Cfg::kWgmma ? groups * t.padded_tokens * 128 : t.num_tokens * t.chunk_k * 2;
    const int pitch = 2 * t.chunk_k + 16;
    const int ticket_chunk = Cfg::kWgmma ? max(t.chunk_end - 3, t.chunk_begin) : max(t.chunk_end - 2, 0);
    const int decode_chunk = Cfg::kWgmma ? max(t.chunk_end - 2, t.chunk_begin) : t.chunk_end - 1;
    int next_ticket = 0, next_token = 0, next_gemm1_done = 0x7fffffff;
    Tile next;
    for (int c = t.chunk_begin; c < t.chunk_end; ++c) {
      if (c == ticket_chunk && lane == 0) next_ticket = atomicAdd(p.counters + kCounterTicket, 1);
      mbar_wait(&sm.empty[stage], empty_parity);
      uint8_t* stage_base = sm.stages + stage * Cfg::kStageBytes;
      const uint32_t stage_addr = smem_addr(stage_base);
      if (lane == 0) {
        TileInfo info;
        info.phase = t.phase;
        info.expert = t.expert;
        info.pos_base = t.pos_base;
        info.num_tokens = t.num_tokens;
        info.row_tile = t.row_tile;
        info.chunk_k = t.chunk_k;
        info.chunk = static_cast<int16_t>(c);
        info.chunk_begin = static_cast<int16_t>(t.chunk_begin);
        info.chunk_end = static_cast<int16_t>(t.chunk_end);
        info.k_split = t.k_split;
        info.half_tile = t.half_tile;
        sm.info[stage] = info;
        mbar_expect_tx(&sm.full[stage], weight_bytes + act_bytes);
      }
      __syncwarp();
      const uint32_t full_addr = smem_addr(&sm.full[stage]);
      if (lane < 2 * row_blocks) {
        const int block = lane % row_blocks;
        const size_t unit = static_cast<size_t>(block) * 64 + static_cast<size_t>(c) * groups;
        const bool is_codes = lane < row_blocks;
        const uint32_t dst = is_codes
                                 ? stage_addr + block * groups * kUnitCodeBytes
                                 : stage_addr + row_blocks * groups * kUnitCodeBytes + block * groups * kUnitScaleBytes;
        const uint8_t* src = is_codes ? codes + unit * kUnitCodeBytes : scales + unit * kUnitScaleBytes;
        const uint32_t bytes = groups * (is_codes ? kUnitCodeBytes : kUnitScaleBytes);
        if constexpr (Cfg::kEvictWeights)
          bulk_copy_to_smem_evict_first(dst, src, bytes, full_addr);
        else
          bulk_copy_to_smem(dst, src, bytes, full_addr);
      }
      if (!dependency_met) {
        if (lane == 0) {
          if (t.phase == 1)
            wait_counter(p.counters + kCounterGatherDone, S->num_padded_pairs);
          else
            wait_counter(p.counters + kCounterGemm1Done + t.expert, S->gemm1_tiles[t.expert]);
        }
        __syncwarp();
        fence_proxy_async_global();
        dependency_met = true;
        if (t.phase == 1) gathered = true;
      }
      if constexpr (Cfg::kWgmma) {
        const bf16_t* src = t.phase == 1 ? p.x_sorted : p.act;
        if (lane < groups)
          bulk_copy_to_smem(stage_addr + weight_bytes + lane * t.padded_tokens * 128,
              src + (static_cast<size_t>(c * groups + lane) * p.pair_capacity + t.pos_base) * 64, t.padded_tokens * 128,
              full_addr);
      } else {
        if (lane < t.num_tokens) {
          const bf16_t* src = t.phase == 1 ? p.x + static_cast<size_t>(token) * kHidden
                                           : p.act + static_cast<size_t>(t.pos_base + lane) * kHidden;
          bulk_copy_to_smem(stage_addr + weight_bytes + lane * pitch, src + static_cast<size_t>(c) * t.chunk_k,
              t.chunk_k * 2, full_addr);
        }
      }
      if (++stage == Cfg::kNumStages) {
        stage = 0;
        empty_parity ^= 1;
      }
      if (c == decode_chunk) {
        next_ticket = __shfl_sync(0xffffffffu, next_ticket, 0);
        dependency_met_early = false;
        next_gemm1_done = 0x7fffffff;
        if (next_ticket < num_tickets) {
          next = decode(next_ticket);
          if (!Cfg::kWgmma && next.phase == 1) next_token = tile_token(next);
          if (Cfg::kWgmma && next.phase == 2 && lane == 0)
            next_gemm1_done = load_acquire(p.counters + kCounterGemm1Done + next.expert);
        }
      }
      if (Cfg::kWgmma && c == t.chunk_end - 1 && next_ticket < num_tickets && next.phase == 2) {
        if (lane == 0 && next_gemm1_done < S->gemm1_tiles[next.expert])
          wait_counter(p.counters + kCounterGemm1Done + next.expert, S->gemm1_tiles[next.expert]);
        __syncwarp();
        fence_proxy_async_global();
        dependency_met_early = true;
      }
    }
    ticket = next_ticket;
    t = next;
    token = next_token;
  }
  mbar_wait(&sm.empty[stage], empty_parity);
  if (lane == 0) {
    sm.info[stage].phase = 0;
    mbar_arrive(&sm.full[stage]);
  }
}
template <typename Cfg>
SGL_DEVICE void run_pipelined_producer(const ExpertsParams& p, const SharedState<Cfg>& sm, int first_ticket) {
  static_assert(Cfg::kPipelined && Cfg::kWgmmaChunkK == 64 && !Cfg::kHalfTiles && !Cfg::kEvictWeights);
  constexpr int kRowBlocks = Cfg::kRowBlocks, kChunks = kHidden / 64;
  constexpr uint32_t kWeightBytes = kRowBlocks * kUnitBytes;
  constexpr int kActLane = 2, kArmLane = 31;
  static_assert(kChunks / 2 > 3);
  const int lane = threadIdx.x & 31;
  auto schedule = [&]() {
    const Schedule* S = sm.schedule;
    asm volatile("" : "+l"(S));
    return S;
  };
  const uint32_t empty0 = smem_addr(sm.empty), full0 = smem_addr(sm.full), info0 = smem_addr(sm.info);
  const uint32_t dst0 = smem_addr(sm.stages) + (lane == 0 ? 0 : lane == 1 ? kRowBlocks * kUnitCodeBytes : kWeightBytes);
  auto decode = [&](int ticket) {
    const Schedule* S = schedule();
    TileInfo t = {};
    t.phase = ticket < S->num_gemm1_tiles ? 1 : 2;
    int index = t.phase == 1 ? ticket : ticket - S->num_gemm1_tiles;
    int part = 0, parts = 1;
    if (t.phase == 2 && index >= S->unsplit_gemm2_tiles) {
      const int u = index - S->unsplit_gemm2_tiles;
      part = u & 1;
      parts = 2;
      index = S->unsplit_gemm2_tiles + (u >> 1);
      t.k_split = 1;
    }
    const int32_t* tile_begin = t.phase == 1 ? S->gemm1_tile_begin : S->gemm2_tile_begin;
    int k = 0;
#pragma unroll
    for (int step = kMaxLocalExperts / 2; step > 0; step >>= 1)
      if (tile_begin[k + step] <= index) k += step;
    index -= tile_begin[k];
    t.expert = S->expert[k];
    const int groups = S->token_groups[k] & 255, full = S->token_groups[k] >> 8, tile_tokens = S->tile_tokens;
    t.row_tile = index / groups;
    const int token_group = index - t.row_tile * groups;
    const int offset = token_group * tile_tokens - max(token_group - full, 0) * Cfg::kTokenStep;
    t.num_tokens = min(token_group < full ? tile_tokens : tile_tokens - Cfg::kTokenStep, S->pairs[k] - offset);
    t.pos_base = S->pos_base[k] + offset;
    t.chunk_k = 64;
    t.chunk_begin = static_cast<int16_t>(part * kChunks / parts);
    t.chunk_end = static_cast<int16_t>(t.chunk_begin + kChunks / parts);
    t.chunk = t.chunk_begin;
    return t;
  };
  int stage = 0;
  uint32_t empty_parity = 1;
  auto acquire_stage = [&]() {
    mbar_wait_at(empty0 + 8 * stage, empty_parity);
    return dst0 + stage * Cfg::kStageBytes;
  };
  auto next_stage = [&]() {
    if (++stage == Cfg::kNumStages) {
      stage = 0;
      empty_parity ^= 1;
    }
  };
  bool gathered = false;
  int ticket = __shfl_sync(0xffffffffu, first_ticket, 0);
  mbar_wait(sm.gathered, 0);
  while (ticket < schedule()->num_tickets) {
    const TileInfo t = decode(ticket);
    const uint32_t act_bytes = pad_tokens<Cfg::kTokenStep>(t.num_tokens) * 128;
    const uint8_t* src = nullptr;
    uint32_t stride = 0, bytes = kWeightBytes + act_bytes;
    if (lane < kActLane) {
      const CUtensorMap* maps = static_cast<const PipelinedParams&>(p).weight_maps;
      src = reinterpret_cast<const uint8_t*>(
          lane == 0 ? (t.phase == 1 ? &maps[0] : &maps[2]) : (t.phase == 1 ? &maps[1] : &maps[3]));
      stride = t.expert * (t.phase == 1 ? kGemm1RowBlocks : kGemm2RowBlocks) + t.row_tile * kRowBlocks;
    } else if (lane == kActLane) {
      const bf16_t* acts = t.phase == 1 ? p.x_sorted : p.act;
      src = reinterpret_cast<const uint8_t*>(
          acts + (static_cast<size_t>(t.chunk_begin) * p.pair_capacity + t.pos_base) * 64);
      stride = p.pair_capacity * 128;
      bytes = act_bytes;
    }
    const int chunk_begin = t.chunk_begin, chunk_end = t.chunk_end;
    uint32_t dst = acquire_stage();
    uint32_t full_addr = full0 + 8 * stage;
    if (lane == kArmLane) {
      store_tile_info(info0 + stage * sizeof(TileInfo), t);
      mbar_expect_tx_at(full_addr, bytes);
    }
    __syncwarp();
    if (lane < kActLane) tensor_copy_3d_to_smem(dst, src, chunk_begin, stride, full_addr);
    if (t.phase == 2 || !gathered) {
      if (lane == 0) {
        const Schedule* S = schedule();
        if (t.phase == 1)
          wait_counter(p.counters + kCounterGatherDone, S->num_padded_pairs);
        else
          wait_counter(p.counters + kCounterGemm1Done + t.expert, S->gemm1_tiles[t.expert]);
      }
      __syncwarp();
      fence_proxy_async_global();
    }
    gathered = gathered || t.phase == 1;
    if (lane == kActLane) bulk_copy_to_smem(dst, src, bytes, full_addr);
    if (lane == kActLane) src += stride;
    next_stage();
    int next_ticket = 0;
    for (int c = chunk_begin + 1; c < chunk_end; ++c) {
      if (c == chunk_end - 3 && lane == 0) next_ticket = atomicAdd(p.counters + kCounterTicket, 1);
      dst = acquire_stage();
      full_addr = full0 + 8 * stage;
      if (lane == kArmLane) mbar_expect_tx_at(full_addr, bytes);
      __syncwarp();
      if (lane < kActLane) tensor_copy_3d_to_smem(dst, src, c, stride, full_addr);
      if (lane == kActLane) bulk_copy_to_smem(dst, src, bytes, full_addr);
      if (lane == kActLane) src += stride;
      next_stage();
    }
    ticket = __shfl_sync(0xffffffffu, next_ticket, 0);
  }
  acquire_stage();
  if (lane == kArmLane) {
    TileInfo end = {};
    store_tile_info(info0 + stage * sizeof(TileInfo), end);
    mbar_arrive(&sm.full[stage]);
  }
}
template <typename Cfg>
SGL_DEVICE void run_signaler(const ExpertsParams& p, const SharedState<Cfg>& sm) {
  if ((threadIdx.x & 31) != 0) return;
  for (int k = 0;; ++k) {
    const int slot = k % kSignalRing;
    mbar_wait(&sm.signal_posted[slot], (k / kSignalRing) & 1);
    const int expert = sm.signal_expert[slot];
    if (expert < 0) break;
    __threadfence();
    fence_proxy_async_global();
    atomicAdd(p.counters + kCounterGemm1Done + expert, 1);
    mbar_arrive(&sm.signal_free[slot]);
  }
}
template <typename Cfg>
SGL_DEVICE void post_signal(const SharedState<Cfg>& sm, int k, int expert) {
  const int slot = k % kSignalRing;
  if (k >= kSignalRing) mbar_wait(&sm.signal_free[slot], ((k / kSignalRing) - 1) & 1);
  sm.signal_expert[slot] = expert;
  mbar_arrive(&sm.signal_posted[slot]);
}
template <typename Cfg>
SGL_DEVICE void gather_inputs(const ExpertsParams& p, const SharedState<Cfg>& sm) {
  const int tid = threadIdx.x, lane = tid & 31;
  Schedule* S = sm.schedule;
  const int num_padded = S->num_padded_pairs;
  int next_base = 0;
  if (tid == 0) next_base = atomicAdd(p.counters + kCounterGatherClaim, 8);
  auto decode = [&](int buf) {
    {
      const int claimed = __shfl_sync(0xffffffffu, next_base, 0);
      if (lane == 0) {
        S->gather_base[buf] = claimed;
        if (claimed < num_padded) next_base = atomicAdd(p.counters + kCounterGatherClaim, 8);
      }
      const int pos = claimed + (lane & 7);
      int token = -1;
      bool zero_row = false;
      if (lane < 8 && pos < num_padded) {
        int e = 0;
#pragma unroll
        for (int step = kMaxLocalExperts / 2; step > 0; step >>= 1)
          if (e + step < kMaxLocalExperts && S->pos_begin[e + step] <= pos) e += step;
        const int r = pos - S->pos_begin[e];
        const uint16_t* prefix = sm.bitmap_prefix() + e * (Cfg::kBitmapWords + 1);
        if (r < prefix[Cfg::kBitmapWords]) {
          const int words = (p.num_tokens + 31) >> 5;
          int w = 0;
#pragma unroll
          for (int step = Cfg::kBitmapWords / 2; step > 0; step >>= 1)
            if (w + step < words && prefix[w + step] <= r) w += step;
          token = w * 32 + static_cast<int>(__fns(sm.bitmap()[e * Cfg::kBitmapWords + w], 0, r - prefix[w] + 1));
          zero_row = (S->k_split_experts >> e) & 1u;
        }
      }
      const uint32_t zero_rows = __ballot_sync(0xffffffffu, zero_row);
      if (lane < 8) S->gather_token[buf][lane] = token;
      if (lane == 0) S->gather_zero_rows[buf] = zero_rows & 255u;
    }
  };
  if (tid < 32) decode(0);
  consumer_sync();
  int rows_done = 0;
  for (int buf = 0;; buf ^= 1) {
    const int base = S->gather_base[buf];
    if (base >= num_padded) break;
    rows_done += 8;
    int tokens[8];
    uint4 rows[8];
#pragma unroll
    for (int u = 0; u < 8; ++u)
      tokens[u] = S->gather_token[buf][u];
    const uint32_t zero_rows = S->gather_zero_rows[buf];
#pragma unroll
    for (int u = 0; u < 8; ++u)
      if (tokens[u] >= 0)
        rows[u] = __ldg(reinterpret_cast<const uint4*>(p.x + static_cast<size_t>(tokens[u]) * kHidden + tid * 8));
    if (tid < 32) decode(buf ^ 1);
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      if (tokens[u] < 0) continue;
      const int pos = base + u;
      *reinterpret_cast<uint4*>(p.x_sorted + swizzled_index(tid, pos, p.pair_capacity)) = rows[u];
      if ((zero_rows >> u) & 1u) {
        float4* y = reinterpret_cast<float4*>(p.y + static_cast<size_t>(pos) * kHidden + tid * 8);
        y[0] = make_float4(0.f, 0.f, 0.f, 0.f);
        y[1] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    consumer_sync();
  }
  __threadfence();
  consumer_sync();
  if (tid == 0) {
    mbar_arrive(sm.gathered);
    atomicAdd(p.counters + kCounterGatherDone, rows_done);
  }
}
template <typename Cfg>
SGL_DEVICE void store_swiglu(const ExpertsParams& p, const TileInfo& ti, const float (&acc)[Cfg::kAccFloats],
    int subtile, float gate_scale, float up_scale) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int octets = (ti.num_tokens + 7) >> 3;
#pragma unroll
  for (int o = 0; o < Cfg::kTokenOctets; ++o) {
    if (o >= octets) continue;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int col = o * 8 + 2 * t + c;
      const float h = silu(acc[o * 4 + c] * gate_scale) * (acc[o * 4 + 2 + c] * up_scale);
      if (col >= ti.num_tokens) continue;
      const int pos = ti.pos_base + col;
      const size_t index = Cfg::kWgmma ? swizzled_index(subtile, pos, p.pair_capacity) + g
                                       : static_cast<size_t>(pos) * kHidden + subtile * 8 + g;
      p.act[index] = __float2bfloat16(h);
    }
  }
}
template <typename Cfg>
SGL_DEVICE void store_expert_rows(
    const ExpertsParams& p, const TileInfo& ti, const float (&acc)[Cfg::kAccFloats], int row, float w0, float w1) {
  const int t = threadIdx.x & 3;
  const int octets = (ti.num_tokens + 7) >> 3;
#pragma unroll
  for (int o = 0; o < Cfg::kTokenOctets; ++o) {
    if (o >= octets) continue;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int col = o * 8 + 2 * t + c;
      if (col >= ti.num_tokens) continue;
      const float y0 = acc[o * 4 + c] * w0, y1 = acc[o * 4 + 2 + c] * w1;
      float* y = p.y + static_cast<size_t>(ti.pos_base + col) * kHidden;
      if (ti.k_split) {
        atomicAdd(y + row, y0);
        atomicAdd(y + row + 8, y1);
      } else {
        y[row] = y0;
        y[row + 8] = y1;
      }
    }
  }
}
template <int kOctets, int kParts, int kSlots>
SGL_DEVICE bool merge_k_parts(float (&acc)[32], float4* scratch, uint64_t* ready, uint64_t* taken, int part, int owner,
    int tile_index, int octets) {
  auto slot_of = [&](int q, int skip) { return kSlots == kParts ? q : q - (q > skip ? 1 : 0); };
  if (tile_index > 0) mbar_wait(taken, (tile_index - 1) & 1);
  if (part != owner) {
#pragma unroll
    for (int o = 0; o < kOctets; ++o)
      if (o < octets)
        scratch[(slot_of(part, owner) * kOctets + o) * 32] =
            make_float4(acc[o * 4], acc[o * 4 + 1], acc[o * 4 + 2], acc[o * 4 + 3]);
    mbar_arrive(ready);
    return false;
  }
  mbar_wait(ready, tile_index & 1);
#pragma unroll
  for (int o = 0; o < kOctets; ++o) {
    if (o >= octets) continue;
    const float4 own = make_float4(acc[o * 4], acc[o * 4 + 1], acc[o * 4 + 2], acc[o * 4 + 3]);
    float4 total = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int q = 0; q < kParts; ++q) {
      float4 v = own;
      if (q != part) v = scratch[(slot_of(q, part) * kOctets + o) * 32];
      total = q == 0 ? v : make_float4(total.x + v.x, total.y + v.y, total.z + v.z, total.w + v.w);
    }
    acc[o * 4 + 0] = total.x;
    acc[o * 4 + 1] = total.y;
    acc[o * 4 + 2] = total.z;
    acc[o * 4 + 3] = total.w;
  }
  __syncwarp();
  if ((threadIdx.x & 31) == 0) mbar_arrive(taken);
  return true;
}
template <typename Cfg, int kTokens>
SGL_DEVICE void wgmma_tile(const SharedState<Cfg>& sm, int& stage, uint32_t& full_parity, int num_chunks,
    float (&acc)[kTokens / 2], uint32_t (&a)[2][4]) {
  static_assert(Cfg::kPipelined && Cfg::kWgmmaChunkK == 64 && Cfg::kRowBlocks * 4 == kConsumerWarps);
  static_assert(kUnitCodeBytes == 4 * 32 * 16 && kUnitScaleBytes == 4 * 8 * 8);
  constexpr int kActOffset = Cfg::kRowBlocks * kUnitBytes;
  const uint32_t code_offset = threadIdx.x * 16;
  const uint32_t scale_offset = Cfg::kRowBlocks * kUnitCodeBytes + (threadIdx.x >> 2) * 8;
  const bool lane0 = (threadIdx.x & 31) == 0;
#pragma unroll
  for (int r = 0; r < kTokens / 2; ++r)
    acc[r] = 0.f;
  int previous = stage;
  int c = 0;
  do {
    if (c > 0) mbar_wait(&sm.full[stage], full_parity);
    const uint8_t* stage_base = sm.stages + stage * Cfg::kStageBytes;
    wgmma_stage_k64<kTokens, kTokens / 2>(acc, a, stage_base + code_offset, stage_base + scale_offset,
        smem_addr(stage_base + kActOffset), c == 0, smem_addr(&sm.empty[previous]), lane0 && c > 0);
    previous = stage;
    if (++stage == Cfg::kNumStages) {
      stage = 0;
      full_parity ^= 1;
    }
  } while (++c < num_chunks);
  wgmma_wait<0>();
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    keep_alive(a[0][r]);
    keep_alive(a[1][r]);
  }
#pragma unroll
  for (int r = 0; r < kTokens / 2; ++r)
    keep_alive(acc[r]);
  __syncwarp();
  mbar_arrive_if(smem_addr(&sm.empty[previous]), lane0);
}
template <int kTokens>
SGL_DEVICE void store_swiglu_tile(const ExpertsParams& p, const TileInfo& ti, const float (&acc)[kTokens / 2],
    int subtile, float gate_scale, float up_scale) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int octets = (ti.num_tokens + 7) >> 3, columns_left = ti.num_tokens - 2 * t;
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    bf16_t* act = p.act + swizzled_index(subtile, ti.pos_base + 2 * t + c, p.pair_capacity) + g;
#pragma unroll
    for (int o = 0; o < kTokens / 8; ++o) {
      if (o >= octets) break;
      const float h = silu(acc[o * 4 + c] * gate_scale) * (acc[o * 4 + 2 + c] * up_scale);
      if (o * 8 + c < columns_left) act[o * 512] = __float2bfloat16(h);
    }
  }
}
template <int kTokens>
SGL_DEVICE void store_expert_rows_tile(
    const ExpertsParams& p, const TileInfo& ti, const float (&acc)[kTokens / 2], int row, float w0, float w1) {
  const int t = threadIdx.x & 3;
  const int octets = (ti.num_tokens + 7) >> 3, columns_left = ti.num_tokens - 2 * t;
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    float* y = p.y + static_cast<size_t>(ti.pos_base + 2 * t + c) * kHidden + row;
#pragma unroll
    for (int o = 0; o < kTokens / 8; ++o) {
      if (o >= octets) break;
      if (o * 8 + c >= columns_left) continue;
      const float y0 = acc[o * 4 + c] * w0, y1 = acc[o * 4 + 2 + c] * w1;
      if (ti.k_split) {
        atomicAdd(y + o * 8 * kHidden, y0);
        atomicAdd(y + o * 8 * kHidden + 8, y1);
      } else {
        y[o * 8 * kHidden] = y0;
        y[o * 8 * kHidden + 8] = y1;
      }
    }
  }
}
template <typename Cfg>
SGL_DEVICE void count_gemm1_subtile(const SharedState<Cfg>& sm, int gemm1_tiles_seen, int expert) {
  __syncwarp();
  if ((threadIdx.x & 31) == 0) {
    __threadfence_block();
    if (atomicAdd(&sm.subtiles_done[gemm1_tiles_seen & 1], 1) + 1 == Cfg::kSubtiles) {
      sm.subtiles_done[gemm1_tiles_seen & 1] = 0;
      post_signal(sm, gemm1_tiles_seen, expert);
    }
  }
}
template <typename Cfg, int kTokens>
SGL_DEVICE void run_pipelined_tile(
    const ExpertsParams& p, int& stage, uint32_t& full_parity, int num_chunks, int& gemm1_tiles_seen) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float acc[kTokens / 2];
  uint32_t a[2][4];
  wgmma_tile<Cfg, kTokens>(fresh_shared_state<Cfg>(), stage, full_parity, num_chunks, acc, a);
  __syncwarp();
  const SharedState<Cfg> sm = fresh_shared_state<Cfg>();
  const TileInfo ti = sm.tile_copy[warp];
  const int tile_subtile = ti.row_tile * Cfg::kSubtiles + warp;
  if (ti.phase == 1) {
    const float gate_scale = __ldg(p.w13_global_scale + 2 * ti.expert);
    const float up_scale = __ldg(p.w13_global_scale + 2 * ti.expert + 1);
    store_swiglu_tile<kTokens>(p, ti, acc, tile_subtile, gate_scale, up_scale);
    count_gemm1_subtile(sm, gemm1_tiles_seen, ti.expert);
    ++gemm1_tiles_seen;
  } else {
    const float global_scale = __ldg(p.w2_global_scale + ti.expert);
    const int row = tile_subtile * 16 + (lane >> 2);
    store_expert_rows_tile<kTokens>(
        p, ti, acc, row, __ldg(p.norm_weight + row) * global_scale, __ldg(p.norm_weight + row + 8) * global_scale);
  }
}
template <typename Cfg>
SGL_DEVICE int run_pipelined_tiles(const ExpertsParams& p) {
  static_assert(Cfg::kPipelined);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int stage = 0;
  uint32_t full_parity = 0;
  int gemm1_tiles_seen = 0, tickets_done = 0;
  while (true) {
    int num_tokens, num_chunks;
    {
      const SharedState<Cfg> sm = fresh_shared_state<Cfg>();
      mbar_wait(&sm.full[stage], full_parity);
      const TileInfo& info = sm.info[stage];
      if (__shfl_sync(0xffffffffu, info.phase, 0) == 0) break;
      num_tokens = __shfl_sync(0xffffffffu, info.num_tokens, 0);
      num_chunks = __shfl_sync(0xffffffffu, info.chunk_end - info.chunk_begin, 0);
      if (lane == 0) sm.tile_copy[warp] = info;
    }
    constexpr int kStep = Cfg::kTokenStep;
    static_assert(Cfg::kTileTokens == 4 * kStep);
    switch (pad_tokens<kStep>(num_tokens) / kStep) {
      case 1:
        run_pipelined_tile<Cfg, 1 * kStep>(p, stage, full_parity, num_chunks, gemm1_tiles_seen);
        break;
      case 2:
        run_pipelined_tile<Cfg, 2 * kStep>(p, stage, full_parity, num_chunks, gemm1_tiles_seen);
        break;
      case 3:
        run_pipelined_tile<Cfg, 3 * kStep>(p, stage, full_parity, num_chunks, gemm1_tiles_seen);
        break;
      default:
        run_pipelined_tile<Cfg, 4 * kStep>(p, stage, full_parity, num_chunks, gemm1_tiles_seen);
        break;
    }
    ++tickets_done;
  }
  if (warp == 0 && lane == 0) post_signal(fresh_shared_state<Cfg>(), gemm1_tiles_seen, -1);
  return tickets_done;
}
template <typename Cfg, int kTokens, bool kCarry>
SGL_DEVICE int wgmma_tile_large(const SharedState<Cfg>& sm, int& stage, uint32_t& full_parity, int num_chunks,
    float (&acc)[Cfg::kAccFloats], uint32_t code_offset, uint32_t scale_offset, uint32_t act_offset) {
  constexpr int kGroups = Cfg::kWgmmaChunkK / 64;
  const bool lane0 = (threadIdx.x & 31) == 0;
  uint32_t a[2][4];
  int previous = stage;
  int c = 0;
  do {
    if (c > 0) mbar_wait(&sm.full[stage], full_parity);
    const uint8_t* stage_base = sm.stages + stage * Cfg::kStageBytes;
    const uint8_t* codes = stage_base + code_offset;
    const uint8_t* scales = stage_base + scale_offset;
    const uint32_t act_field =
        __shfl_sync(0xffffffffu, ((smem_addr(stage_base + act_offset) >> 4) & 0x3FFFu) | (1u << 16), 0);
    const uint64_t desc_base = (static_cast<uint64_t>(0x40000040u) << 32) | act_field;
#pragma unroll
    for (int j = 0; j < kGroups; ++j) {
      const uint4 q = *reinterpret_cast<const uint4*>(codes + j * kUnitCodeBytes);
      const uint2 sv = *reinterpret_cast<const uint2*>(scales + j * kUnitScaleBytes);
      const BlockScales s01 = expand_scales(sv.x);
      const BlockScales s23 = expand_scales(sv.y);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint32_t* frag = a[i & 1];
        expand_weights((&q.x)[i], i < 2 ? s01 : s23, i, frag);
        wgmma_fence();
        wgmma_bf16<kTokens>(acc, frag, desc_base + static_cast<uint64_t>((j * kTokens * 128 + i * 32) >> 4),
            (c == 0 && j == 0 && i == 0) ? 0 : 1);
        wgmma_commit();
        wgmma_wait<1>();
#pragma unroll
        for (int r = 0; r < 4; ++r)
          keep_alive(a[(i + 1) & 1][r]);
        if (kCarry && j == 0 && i == 0) {
          __syncwarp();
          mbar_arrive_if(smem_addr(&sm.empty[previous]), lane0 && c > 0);
        }
      }
    }
    if (!kCarry) {
      wgmma_wait<0>();
#pragma unroll
      for (int r = 0; r < 4; ++r)
        keep_alive(a[0][r]);
#pragma unroll
      for (int r = 0; r < kTokens / 2; ++r)
        keep_alive(acc[r]);
      __syncwarp();
      mbar_arrive_if(smem_addr(&sm.empty[stage]), lane0 && c + 1 < num_chunks);
    }
    previous = stage;
    if (++stage == Cfg::kNumStages) {
      stage = 0;
      full_parity ^= 1;
    }
  } while (++c < num_chunks);
  wgmma_wait<0>();
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    keep_alive(a[0][r]);
    keep_alive(a[1][r]);
  }
#pragma unroll
  for (int r = 0; r < kTokens / 2; ++r)
    keep_alive(acc[r]);
  return previous;
}
template <typename Cfg>
SGL_DEVICE int run_tiles(const ExpertsParams& p, const SharedState<Cfg>& sm) {
  constexpr int kParts = Cfg::kKParts;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int warpgroup = warp >> 2, warp_in_group = warp & 3;
  const int row_block = warpgroup % Cfg::kRowBlocks, k_part = warpgroup / Cfg::kRowBlocks;
  const int subtile = row_block * 4 + warp_in_group;
  const int g = lane >> 2;
  int stage = 0;
  uint32_t full_parity = 0;
  int gemm1_tiles_seen = 0, tiles_seen = 0, tickets_done = 0;
  bool half_tiles_follow = false;
  float scale0 = 0.f, scale1 = 0.f;
  float acc[Cfg::kAccFloats] = {};
  while (true) {
    mbar_wait(&sm.full[stage], full_parity);
    TileInfo ti = sm.info[stage];
    int release_stage = stage;
    bool whole_tile = false;
    if (ti.phase == 0) break;
    if (Cfg::kHalfTiles && ti.half_tile) {
      half_tiles_follow = true;
      break;
    }
    const int groups = ti.chunk_k / 64, groups_per_part = groups / kParts;
    const int padded_tokens = pad_tokens<Cfg::kTokenStep>(ti.num_tokens);
    const int octets = padded_tokens >> 3;
    const uint8_t* stage_base = sm.stages + stage * Cfg::kStageBytes;
    const int unit = row_block * groups + k_part * groups_per_part;
    const uint8_t* codes = stage_base + unit * kUnitCodeBytes + warp_in_group * kSubtileCodeBytes + lane * 16;
    const uint8_t* scales = stage_base + Cfg::kRowBlocks * groups * kUnitCodeBytes + unit * kUnitScaleBytes +
                            warp_in_group * kSubtileScaleBytes + g * 8;
    const uint8_t* acts = stage_base + Cfg::kRowBlocks * groups * kUnitBytes;
    const int tile_subtile = ti.row_tile * Cfg::kSubtiles + subtile;
    if (ti.chunk == ti.chunk_begin) {
      if (ti.phase == 1) {
        scale0 = __ldg(p.w13_global_scale + 2 * ti.expert);
        scale1 = __ldg(p.w13_global_scale + 2 * ti.expert + 1);
      } else {
        const float global_scale = __ldg(p.w2_global_scale + ti.expert);
        scale0 = __ldg(p.norm_weight + tile_subtile * 16 + g) * global_scale;
        scale1 = __ldg(p.norm_weight + tile_subtile * 16 + g + 8) * global_scale;
      }
    }
    if constexpr (Cfg::kWgmma) {
      constexpr int kStep = Cfg::kTokenStep;
      static_assert(Cfg::kTileTokens == 8 * kStep && kParts == 1);
      const int chunks = ti.chunk_end - ti.chunk_begin;
      const uint32_t code_offset = static_cast<uint32_t>(codes - stage_base),
                     scale_offset = static_cast<uint32_t>(scales - stage_base),
                     act_offset = static_cast<uint32_t>(acts - stage_base);
      switch (padded_tokens / kStep) {
        case 1:
          release_stage = wgmma_tile_large<Cfg, 1 * kStep, true>(
              sm, stage, full_parity, chunks, acc, code_offset, scale_offset, act_offset);
          break;
        case 2:
          release_stage = wgmma_tile_large<Cfg, 2 * kStep, true>(
              sm, stage, full_parity, chunks, acc, code_offset, scale_offset, act_offset);
          break;
        case 3:
          release_stage = wgmma_tile_large<Cfg, 3 * kStep, true>(
              sm, stage, full_parity, chunks, acc, code_offset, scale_offset, act_offset);
          break;
        case 4:
          release_stage = wgmma_tile_large<Cfg, 4 * kStep, true>(
              sm, stage, full_parity, chunks, acc, code_offset, scale_offset, act_offset);
          break;
        case 5:
          release_stage = wgmma_tile_large<Cfg, 5 * kStep, true>(
              sm, stage, full_parity, chunks, acc, code_offset, scale_offset, act_offset);
          break;
        case 6:
          release_stage = wgmma_tile_large<Cfg, 6 * kStep, true>(
              sm, stage, full_parity, chunks, acc, code_offset, scale_offset, act_offset);
          break;
        case 7:
          release_stage = wgmma_tile_large<Cfg, 7 * kStep, false>(
              sm, stage, full_parity, chunks, acc, code_offset, scale_offset, act_offset);
          break;
        default:
          release_stage = wgmma_tile_large<Cfg, 8 * kStep, false>(
              sm, stage, full_parity, chunks, acc, code_offset, scale_offset, act_offset);
          break;
      }
      ti = sm.info[release_stage];
      whole_tile = true;
    } else {
      const int pitch = 2 * ti.chunk_k + 16;
      const uint32_t act_addr =
          smem_addr(acts) + (lane & 7) * pitch + (lane >> 3) * 16 + k_part * groups_per_part * 128;
      if constexpr (Cfg::kHalfTiles) {
        if (octets == 1)
          mma_stage<1, 4, 4, 1040>(acc, codes, scales, act_addr);
        else
          mma_stage<2, 2, 4, 1040>(acc, codes, scales, act_addr);
      } else {
        if (octets == 1)
          mma_stage<1, 4, 4, 2064>(acc, codes, scales, act_addr);
        else
          mma_stage<2, 2, 2, 1040>(acc, codes, scales, act_addr);
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&sm.empty[release_stage]);
    if (ti.chunk == ti.chunk_end - 1) {
      bool owner = true;
      if constexpr (kParts > 1) {
        if (octets == 1)
          fold_accumulator_sets<1, 4>(acc);
        else
          fold_accumulator_sets<2, 2>(acc);
        owner = merge_k_parts<Cfg::kTokenOctets, kParts, Cfg::kPartialSlots>(acc,
            sm.partial_sums() + subtile * Cfg::kPartialSlots * Cfg::kTokenOctets * 32 + lane,
            &sm.partial_ready[subtile], &sm.partial_read[subtile], k_part, (subtile + tiles_seen) & (kParts - 1),
            tiles_seen, octets);
      }
      if (owner && ti.phase == 1) {
        store_swiglu<Cfg>(p, ti, acc, tile_subtile, scale0, scale1);
        count_gemm1_subtile(sm, gemm1_tiles_seen, ti.expert);
      } else if (owner) {
        store_expert_rows<Cfg>(p, ti, acc, tile_subtile * 16 + g, scale0, scale1);
        if constexpr (Cfg::kWgmma) count_gemm1_subtile(sm, gemm1_tiles_seen, ti.expert);
      }
      if (ti.phase == 1 || Cfg::kWgmma) ++gemm1_tiles_seen;
      ++tiles_seen;
      ++tickets_done;
      if constexpr (kParts > 1) {
#pragma unroll
        for (int i = 0; i < 32; ++i)
          acc[i] = 0.f;
      }
    }
    if (!whole_tile && ++stage == Cfg::kNumStages) {
      stage = 0;
      full_parity ^= 1;
    }
  }
  if constexpr (Cfg::kHalfTiles) {
    bool stage_ready = half_tiles_follow;
    int half_tiles_seen = 0;
    while (half_tiles_follow) {
      if (!stage_ready) mbar_wait(&sm.full[stage], full_parity);
      stage_ready = false;
      const TileInfo ti = sm.info[stage];
      if (ti.phase == 0) break;
      const int groups = ti.chunk_k / 64, groups_per_part = groups >> 2;
      const uint8_t* stage_base = sm.stages + stage * Cfg::kStageBytes;
      const int unit = warpgroup * groups_per_part;
      const uint8_t* codes = stage_base + unit * kUnitCodeBytes + warp_in_group * kSubtileCodeBytes + lane * 16;
      const uint8_t* scales =
          stage_base + groups * kUnitCodeBytes + unit * kUnitScaleBytes + warp_in_group * kSubtileScaleBytes + g * 8;
      const int row = (ti.row_tile * 4 + warp_in_group) * 16 + g;
      if (ti.chunk == 0) {
        const float global_scale = __ldg(p.w2_global_scale + ti.expert);
        scale0 = __ldg(p.norm_weight + row) * global_scale;
        scale1 = __ldg(p.norm_weight + row + 8) * global_scale;
      }
      const uint32_t act_addr = smem_addr(stage_base + groups * kUnitBytes) + (lane & 7) * 2064 + (lane >> 3) * 16 +
                                warpgroup * groups_per_part * 128;
      mma_stage<1, 4, 4, 2064>(acc, codes, scales, act_addr);
      __syncwarp();
      if (lane == 0) mbar_arrive(&sm.empty[stage]);
      if (ti.chunk == ti.chunk_end - 1) {
        fold_accumulator_sets<1, 4>(acc);
        const bool owner = merge_k_parts<1, 4, 3>(acc, sm.half_partial_sums() + warp_in_group * 3 * 32 + lane,
            &sm.half_partial_ready[warp_in_group], &sm.half_partial_read[warp_in_group], warpgroup,
            (warp_in_group + half_tiles_seen) & 3, half_tiles_seen, 1);
        if (owner) store_expert_rows<Cfg>(p, ti, acc, row, scale0, scale1);
        ++half_tiles_seen;
        ++tickets_done;
#pragma unroll
        for (int i = 0; i < 32; ++i)
          acc[i] = 0.f;
      }
      if (++stage == Cfg::kNumStages) {
        stage = 0;
        full_parity ^= 1;
      }
    }
  }
  if (warp == 0 && lane == 0) post_signal(sm, gemm1_tiles_seen, -1);
  return tickets_done;
}
SGL_DEVICE void store_output_row(bf16_t* out, const float (&sum)[8]) {
  uint32_t packed[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const bf16x2_t h = __floats2bfloat162_rn(sum[2 * i], sum[2 * i + 1]);
    packed[i] = *reinterpret_cast<const uint32_t*>(&h);
  }
  *reinterpret_cast<uint4*>(out) = make_uint4(packed[0], packed[1], packed[2], packed[3]);
}
template <typename Cfg>
SGL_DEVICE void finalize_tokens(const ExpertsParams& p, const SharedState<Cfg>& sm, int tickets_done) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int32_t* slot_pos = reinterpret_cast<int32_t*>(sm.stages + 1024);
  float* slot_weight = reinterpret_cast<float*>(slot_pos + 2 * kTopK);
  float* slot_scale = reinterpret_cast<float*>(sm.stages + 64);
  float* warp_sumsq = reinterpret_cast<float*>(sm.stages + 256);
  constexpr bool kEarly = Cfg::kWgmma && !Cfg::kPipelined;
  int32_t* slot_expert = slot_pos + 4 * kTopK;
  int32_t* expert_target = slot_expert + 2 * kTopK;
  auto resolve_slot = [&](int token, int slot, int buffer) {
    int pos = -1, e;
    float weight = 0.f;
    if (token < p.num_tokens) {
      if (is_local(p.topk_ids[token * kTopK + slot], p, e)) pos = sorted_position(sm, e, token);
      if (kEarly) slot_expert[buffer * kTopK + slot] = e;
      weight = p.topk_weights[token * kTopK + slot];
    }
    if (pos >= 0) bulk_prefetch_l2(p.y + static_cast<size_t>(pos) * kHidden, kHidden * sizeof(float));
    slot_pos[buffer * kTopK + slot] = pos;
    slot_weight[buffer * kTopK + slot] = weight;
  };
  int32_t* claimed_token = reinterpret_cast<int32_t*>(sm.stages);
  auto claim_token = [&](int buffer) {
    if (warp != 0) return;
    int token = 0;
    if (lane == 0) token = atomicAdd(p.counters + kCounterTokenClaim, 1);
    token = __shfl_sync(0xffffffffu, token, 0);
    if (lane < kTopK) resolve_slot(token, lane, buffer);
    if (lane == 0) claimed_token[buffer] = token;
  };
  __threadfence();
  consumer_sync();
  claim_token(0);
  if (tid == 0) {
    const Schedule* S = sm.schedule;
    atomicAdd(p.counters + kCounterTicketsDone, tickets_done);
    if (!kEarly) wait_counter(p.counters + kCounterTicketsDone, S->num_tickets + num_half_split_tiles<Cfg>(p, S));
  }
  if (kEarly && tid < kMaxLocalExperts) {
    const Schedule* S = sm.schedule;
    const int b2 = S->gemm2_tile_begin[tid], e2 = S->gemm2_tile_begin[tid + 1];
    expert_target[S->expert[tid]] = S->gemm1_tile_begin[tid + 1] - S->gemm1_tile_begin[tid] + e2 - b2 +
                                    max(0, e2 - max(b2, S->unsplit_gemm2_tiles));
  }
  consumer_sync();
  for (int j = 0;; ++j) {
    const int buffer = j & 1;
    const int token = claimed_token[buffer], row = buffer;
    if (token >= p.num_tokens) break;
    if constexpr (kEarly) {
      if (tid < kTopK && slot_pos[row * kTopK + tid] >= 0) {
        const int e = slot_expert[row * kTopK + tid];
        wait_counter(p.counters + kCounterGemm1Done + e, expert_target[e]);
      }
      consumer_sync();
    }
    claim_token(buffer ^ 1);
    float4 v[2 * kTopK];
#pragma unroll
    for (int s = 0; s < kTopK; ++s) {
      const int pos = slot_pos[row * kTopK + s];
      if (pos >= 0) {
        const float4* y = reinterpret_cast<const float4*>(p.y + static_cast<size_t>(pos) * kHidden + tid * 8);
        v[2 * s] = y[0];
        v[2 * s + 1] = y[1];
      } else {
        v[2 * s] = make_float4(0.f, 0.f, 0.f, 0.f);
        v[2 * s + 1] = v[2 * s];
      }
    }
#pragma unroll
    for (int s = 0; s < kTopK; ++s) {
      if (slot_pos[row * kTopK + s] < 0) continue;
      const float4 a = v[2 * s], b = v[2 * s + 1];
      float sumsq = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
#pragma unroll
      for (int d = 16; d > 0; d >>= 1)
        sumsq += __shfl_xor_sync(0xffffffffu, sumsq, d);
      if (lane == 0) warp_sumsq[s * kConsumerWarps + warp] = sumsq;
    }
    consumer_sync();
    if (tid < kTopK) {
      float sumsq = 0.f;
#pragma unroll
      for (int w = 0; w < kConsumerWarps; ++w)
        sumsq += warp_sumsq[tid * kConsumerWarps + w];
      const bool live = slot_pos[row * kTopK + tid] >= 0;
      slot_scale[tid] = live ? slot_weight[row * kTopK + tid] * rsqrtf(sumsq * (1.f / kHidden) + p.eps) : 0.f;
    }
    consumer_sync();
    float sum[8] = {};
#pragma unroll
    for (int s = 0; s < kTopK; ++s) {
      const float c = slot_scale[s];
#pragma unroll
      for (int i = 0; i < 8; ++i)
        sum[i] += c * (&v[2 * s + i / 4].x)[i % 4];
    }
    store_output_row(p.out + static_cast<size_t>(token) * kHidden + tid * 8, sum);
  }
}
__global__ void zero_counters_kernel(int32_t* counters) {
  counters[threadIdx.x] = 0;
  device::PDLTriggerSecondary<true>();
}
inline constexpr int kRowBytes = kHidden * sizeof(float);
template <int kWords>
SGL_DEVICE uint32_t* kept_schedule(const ExpertsParams& p) {
  constexpr int kRows = kMaxLocalExperts * (kWords * 4 + (kWords + 2) * 2) / kRowBytes + 1;
  static_assert(kRows <= kPairPadding - kMaxLocalExperts * 7);
  return reinterpret_cast<uint32_t*>(p.y + static_cast<size_t>(p.pair_capacity - kRows) * kHidden);
}
template <typename Cfg>
SGL_DEVICE void keep_schedule(const ExpertsParams& p, const SharedState<Cfg>& sm) {
  if (blockIdx.x != 0 || p.overflow_pass > 0) return;
  uint32_t* kept = kept_schedule<Cfg::kBitmapWords>(p);
  for (int i = threadIdx.x; i < Cfg::kScratchBytes / 16; i += kConsumerThreads)
    reinterpret_cast<uint4*>(kept)[i] = reinterpret_cast<const uint4*>(sm.bitmap())[i];
  if (threadIdx.x < kMaxLocalExperts) kept[Cfg::kScratchBytes / 4 + threadIdx.x] = sm.schedule->pos_begin[threadIdx.x];
}
inline constexpr int kFinalizeRing = 3;
inline constexpr int kFinalizePerSm = 4;
inline constexpr int kFinalizeSmemBytes = kFinalizeRing * (kRowBytes + 24);
SGL_DEVICE void fence_proxy_async_shared() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
template <int kWords>
__global__ void __launch_bounds__(32) finalize_kernel(const ExpertsParams __grid_constant__ p) {
  static_assert(kFinalizeRing >= 3);
  extern __shared__ __align__(16) uint8_t rows[];
  uint64_t* bar = reinterpret_cast<uint64_t*>(rows + kFinalizeSmemBytes - kFinalizeRing * 24);
  int32_t* job = reinterpret_cast<int32_t*>(bar + kFinalizeRing);
  const int lane = threadIdx.x;
  constexpr int kClaim = 32 / kTopK;
  if (lane == 0) {
    for (int s = 0; s < kFinalizeRing; ++s)
      mbar_init(bar + s, 1);
    fence_mbar_init();
  }
  __syncwarp();
  device::PDLWaitPrimary<true>();
  if constexpr (kWords > 256) {
    if (*static_cast<const volatile float*>(p.y + static_cast<size_t>(p.pair_capacity) * kHidden - 1) == 0.f) return;
  }
  const uint32_t* bitmap = kept_schedule<kWords>(p);
  const uint16_t* prefix = reinterpret_cast<const uint16_t*>(bitmap + kMaxLocalExperts * kWords);
  const int32_t* pos_begin = reinterpret_cast<const int32_t*>(bitmap) + kMaxLocalExperts * (kWords + (kWords + 2) / 2);
  int next_claim = 0;
  if (lane == 0) next_claim = atomicAdd(p.counters + kCounterTokenClaim, kClaim);
  int chunk_token = 0, chunk_i = kClaim, token = 0, head = 0, tail = 0, my_pos = -1;
  uint32_t live = 0u, mask = 0u;
  bool done = false, first = true;
  float my_weight = 0.f;
  auto next_live_token = [&]() {
    while (true) {
      if (chunk_i == kClaim) {
        chunk_token = __shfl_sync(0xffffffffu, next_claim, 0);
        if (chunk_token >= p.num_tokens) return false;
        if (lane == 0) next_claim = atomicAdd(p.counters + kCounterTokenClaim, kClaim);
        const int t = chunk_token + lane / kTopK, word = t >> 5;
        int e;
        my_pos = -1;
        my_weight = 0.f;
        if (t < p.num_tokens) {
          my_weight = p.topk_weights[t * kTopK + lane % kTopK];
          if (is_local(p.topk_ids[t * kTopK + lane % kTopK], p, e))
            my_pos = pos_begin[e] + prefix[e * (kWords + 1) + word] +
                     __popc(bitmap[e * kWords + word] & ((1u << (t & 31)) - 1u));
        }
        live = __ballot_sync(0xffffffffu, my_pos >= 0);
        chunk_i = 0;
      }
      token = chunk_token + chunk_i;
      mask = (live >> (kTopK * chunk_i++)) & 0xffu;
      if (token >= p.num_tokens) continue;
      if (mask != 0u) return true;
      bf16_t* out = p.out + static_cast<size_t>(token) * kHidden;
#pragma unroll
      for (int b = 0; b < 16; ++b)
        *reinterpret_cast<uint4*>(out + b * 256 + lane * 8) = make_uint4(0u, 0u, 0u, 0u);
    }
  };
  auto issue = [&]() {
    if (mask == 0u) {
      if (done || !next_live_token()) {
        done = true;
        return false;
      }
      first = true;
    }
    const int s = __ffs(mask) - 1, src = (chunk_i - 1) * kTopK + s, slot = head++ % kFinalizeRing;
    mask &= mask - 1u;
    const int pos = __shfl_sync(0xffffffffu, my_pos, src);
    const float weight = __shfl_sync(0xffffffffu, my_weight, src);
    if (lane == 0) {
      job[slot * 4] = token;
      job[slot * 4 + 1] = __float_as_int(weight);
      job[slot * 4 + 2] = first | (mask == 0u) << 1 | (mask == 0u ? s != kTopK - 1 : __ffs(mask) != s + 2) << 2;
    }
    if (lane == 31) mbar_expect_tx(bar + slot, kRowBytes);
    __syncwarp();
    if (lane == 1)
      bulk_copy_to_smem(smem_addr(rows + slot * kRowBytes), p.y + static_cast<size_t>(pos) * kHidden, kRowBytes, smem_addr(bar + slot));
    first = false;
    return true;
  };
  while (true) {
    while (head < tail + kFinalizeRing - 1 && issue()) {
    }
    if (tail == head) break;
    const int slot = tail % kFinalizeRing;
    mbar_wait(bar + slot, (tail / kFinalizeRing) & 1);
    __syncwarp();
    const int flags = job[slot * 4 + 2];
    float4* row = reinterpret_cast<float4*>(rows + slot * kRowBytes) + lane * 2;
    const float4* sums = reinterpret_cast<const float4*>(rows + (tail++ + kFinalizeRing - 1) % kFinalizeRing * kRowBytes) + lane * 2;
    float sumsq = 0.f;
#pragma unroll 2
    for (int b = 0; b < 16; ++b) {
      const float4 a = row[b * 64], c = row[b * 64 + 1];
      const float v[8] = {a.y, a.x, a.z, a.w, c.x, c.y, c.z, c.w};
      float q = __fmul_rn(v[0], v[0]);
#pragma unroll
      for (int i = 1; i < 8; ++i)
        q = __fmaf_rn(v[i], v[i], q);
#pragma unroll
      for (int d = 16; d > 0; d >>= 1)
        q = __fadd_rn(q, __shfl_xor_sync(0xffffffffu, q, d));
      sumsq = __fadd_rn(sumsq, q);
    }
    const float scale = __fmul_rn(rsqrtf(__fmaf_rn(sumsq, 1.f / kHidden, p.eps)), __int_as_float(job[slot * 4 + 1]));
#pragma unroll 2
    for (int b = 0; b < 16; ++b) {
      const float4 a = row[b * 64], c = row[b * 64 + 1];
      float4 sa = make_float4(0.f, 0.f, 0.f, 0.f), sc = sa;
      if (!(flags & 1)) {
        sa = sums[b * 64];
        sc = sums[b * 64 + 1];
      }
      float sum[8] = {__fmaf_rn(scale, a.x, sa.x), __fmaf_rn(scale, a.y, sa.y), __fmaf_rn(scale, a.z, sa.z),
                      __fmaf_rn(scale, a.w, sa.w), __fmaf_rn(scale, c.x, sc.x), __fmaf_rn(scale, c.y, sc.y),
                      __fmaf_rn(scale, c.z, sc.z), __fmaf_rn(scale, c.w, sc.w)};
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (flags & 4) sum[i] = __fadd_rn(sum[i], 0.f);
      if (flags & 2) {
        store_output_row(p.out + static_cast<size_t>(job[slot * 4]) * kHidden + b * 256 + lane * 8, sum);
      } else {
        row[b * 64] = make_float4(sum[0], sum[1], sum[2], sum[3]);
        row[b * 64 + 1] = make_float4(sum[4], sum[5], sum[6], sum[7]);
      }
    }
    if (!(flags & 2)) fence_proxy_async_shared();
  }
}
template <typename Cfg>
SGL_DEVICE void run_pipelined_roles(const ExpertsParams& p, int first_ticket) {
  const int warp = threadIdx.x >> 5;
  if (warp >= kConsumerWarps) {
    set_max_registers<Cfg::kProducerRegs, false>();
    const SharedState<Cfg> sm = fresh_shared_state<Cfg>();
    if (warp == kProducerWarp)
      run_pipelined_producer<Cfg>(p, sm, first_ticket);
    else if (warp == kSignalerWarp)
      run_signaler<Cfg>(p, sm);
  } else {
    set_max_registers<Cfg::kConsumerRegs, true>();
    keep_schedule<Cfg>(p, fresh_shared_state<Cfg>());
    gather_inputs<Cfg>(p, fresh_shared_state<Cfg>());
    const int tickets_done = run_pipelined_tiles<Cfg>(p);
    if constexpr (Cfg::kBitmapWords > 256) {
      if (p.overflow_pass > 0) finalize_tokens<Cfg>(p, fresh_shared_state<Cfg>(), tickets_done);
    }
  }
}
template <typename Cfg>
SGL_DEVICE bool skip_launch(const ExpertsParams& p, const SharedState<Cfg>& sm) {
  volatile float* fits = p.y + static_cast<size_t>(p.pair_capacity) * kHidden - 1;
  if (p.overflow_pass != 0) {
    device::PDLWaitPrimary<true>();
    return *fits != 0.f;
  }
  const int32_t* pair_count = reinterpret_cast<const int32_t*>(sm.stages);
  int rows = kPairPadding;
  for (int e = 0; e < kMaxLocalExperts; ++e) rows += (pair_count[e] + 7) & ~7;
  if (blockIdx.x == 0 && threadIdx.x == 0) *fits = rows <= p.pair_capacity ? 1.f : 0.f;
  return rows > p.pair_capacity;
}
template <typename Cfg>
__global__ void __launch_bounds__(Cfg::kThreads, 1)
    experts_kernel(const std::conditional_t<Cfg::kPipelined, PipelinedParams, ExpertsParams> __grid_constant__ p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = Cfg::kWgmma ? smem_raw + ((1024u - (smem_addr(smem_raw) & 1023u)) & 1023u) : smem_raw;
  const SharedState<Cfg> sm(smem);
  const int warp = threadIdx.x >> 5;
  int first_ticket = 0;
  if constexpr (Cfg::kBitmapWords > 256) {
    if (p.overflow_pass != 0 && skip_launch<Cfg>(p, sm)) return;
  }
  if (threadIdx.x == kProducerWarp * 32) {
    device::PDLWaitPrimary<true>();
    first_ticket = atomicAdd(p.counters + kCounterTicket, 1);
  }
  build_schedule<Cfg>(p, sm);
  if constexpr (Cfg::kBitmapWords > 256) {
    if (p.overflow_pass == 0 && skip_launch<Cfg>(p, sm)) return;
  }
  device::PDLWaitPrimary<true>();
  if constexpr (Cfg::kPipelined) {
    run_pipelined_roles<Cfg>(p, first_ticket);
  } else if (warp == kProducerWarp) {
    run_producer<Cfg>(p, sm, first_ticket);
  } else if (warp == kSignalerWarp) {
    run_signaler<Cfg>(p, sm);
  } else {
    if constexpr (Cfg::kWgmma) gather_inputs<Cfg>(p, sm);
    const int tickets_done = run_tiles<Cfg>(p, sm);
    finalize_tokens<Cfg>(p, sm, tickets_done);
  }
}
template <typename Cfg>
auto kernel_params(const ExpertsParams& params, int64_t num_local) {
  if constexpr (!Cfg::kPipelined) {
    return params;
  } else {
    static const auto encode = [] {
      void* fn = nullptr;
      cudaDriverEntryPointQueryResult status;
      cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &status);
      CHECK_HOST(fn != nullptr) << "cuTensorMapEncodeTiled unavailable";
      return reinterpret_cast<decltype(&cuTensorMapEncodeTiled)>(fn);
    }();
    PipelinedParams pipelined{params};
    const void* weights[4] = {params.w13_codes, params.w13_scales, params.w2_codes, params.w2_scales};
    for (int i = 0; i < 4; ++i) {
      const uint32_t unit = i % 2 ? kUnitScaleBytes : kUnitCodeBytes;
      const cuuint64_t dims[3] = {
          unit / 8, 64, static_cast<cuuint64_t>(num_local) * (i < 2 ? kGemm1RowBlocks : kGemm2RowBlocks)};
      const cuuint64_t strides[2] = {unit, unit * 64ull};
      const cuuint32_t box[3] = {unit / 8, 1, Cfg::kRowBlocks}, element_strides[3] = {1, 1, 1};
      const CUresult res = encode(&pipelined.weight_maps[i], CU_TENSOR_MAP_DATA_TYPE_UINT64, 3,
          const_cast<void*>(weights[i]), dims, strides, box, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
          CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      CHECK_HOST(res == CUDA_SUCCESS) << "cuTensorMapEncodeTiled failed: " << static_cast<int>(res);
    }
    return pipelined;
  }
}
template <typename T>
T* data_as(tvm::ffi::TensorView t) {
  return static_cast<T*>(t.data_ptr());
}
}
template <int kTileRows, int kTileTokens, int kTokenWords>
void muse_spark_nvfp4_experts(tvm::ffi::TensorView out, tvm::ffi::TensorView x, tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView topk_weights, tvm::ffi::TensorView w13_codes, tvm::ffi::TensorView w13_scales,
    tvm::ffi::TensorView w2_codes, tvm::ffi::TensorView w2_scales, tvm::ffi::TensorView w13_global_scale,
    tvm::ffi::TensorView w2_global_scale, tvm::ffi::TensorView norm_weight, tvm::ffi::TensorView counters,
    tvm::ffi::TensorView x_sorted, tvm::ffi::TensorView act, tvm::ffi::TensorView y, int64_t local_start, double eps,
    int64_t split_half_tiles, int64_t k_half_tiles, int64_t overflow_pass) {
  using namespace host;
  using namespace muse_spark::nvfp4_experts;
  using Cfg = TileConfig<kTileRows, kTileTokens, kTokenWords>;
  SymbolicSize T{"num_tokens"}, E{"num_local_experts"}, C{"pair_capacity"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({T, kHidden}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(out).verify(x);
  TensorMatcher({T, kTopK}).with_dtype<int32_t>().with_device(device_).verify(topk_ids);
  TensorMatcher({T, kTopK}).with_dtype<fp32_t>().with_device(device_).verify(topk_weights);
  const auto verify_weights = [&](int rows, int unit, tvm::ffi::TensorView t) {
    TensorMatcher({E, rows, 64, unit}).with_dtype<uint8_t>().with_device(device_).ensure_alignment(16).verify(t);
  };
  verify_weights(kGemm1RowBlocks, kUnitCodeBytes, w13_codes);
  verify_weights(kGemm1RowBlocks, kUnitScaleBytes, w13_scales);
  verify_weights(kGemm2RowBlocks, kUnitCodeBytes, w2_codes);
  verify_weights(kGemm2RowBlocks, kUnitScaleBytes, w2_scales);
  TensorMatcher({E, 2}).with_dtype<fp32_t>().with_device(device_).verify(w13_global_scale);
  TensorMatcher({E}).with_dtype<fp32_t>().with_device(device_).verify(w2_global_scale);
  TensorMatcher({kHidden}).with_dtype<fp32_t>().with_device(device_).verify(norm_weight);
  TensorMatcher({kNumCounters}).with_dtype<int32_t>().with_device(device_).verify(counters);
  TensorMatcher({64, C, 64})
      .with_dtype<bf16_t>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(x_sorted)
      .verify(act);
  TensorMatcher({C, kHidden}).with_dtype<fp32_t>().with_device(device_).ensure_alignment(16).verify(y);
  const int64_t num_tokens = T.unwrap();
  const DLDevice device = device_.unwrap();
  CHECK_HOST(E.unwrap() >= 1 && E.unwrap() <= kMaxLocalExperts) << "unsupported local expert count " << E.unwrap();
  CHECK_HOST(num_tokens >= 1 && num_tokens <= Cfg::kMaxTokens)
      << "num_tokens " << num_tokens << " outside [1, " << Cfg::kMaxTokens << "] for this tile shape";
  const int64_t sized_tokens = Cfg::kBitmapWords > 256 && overflow_pass == 0 ? (num_tokens + 1) / 2 : num_tokens;
  CHECK_HOST(C.unwrap() >= sized_tokens * kTopK + kPairPadding) << "pair_capacity too small: " << C.unwrap();
  CHECK_HOST(overflow_pass >= 0 && overflow_pass <= (Cfg::kBitmapWords > 256 ? 2 : 0));
  CHECK_HOST(split_half_tiles >= 0 && k_half_tiles >= 0);
  const auto kernel = experts_kernel<Cfg>;
  runtime::set_max_dynamic_smem_per_device<experts_kernel<Cfg>>(device, Cfg::kSmemBytes);
  const cudaStream_t stream = LaunchKernel::resolve_device(device);
  LaunchKernel(1, kNumCounters, stream)(zero_counters_kernel, data_as<int32_t>(counters));
  const ExpertsParams params{
      .w13_codes = data_as<const uint8_t>(w13_codes),
      .w13_scales = data_as<const uint8_t>(w13_scales),
      .w2_codes = data_as<const uint8_t>(w2_codes),
      .w2_scales = data_as<const uint8_t>(w2_scales),
      .w13_global_scale = data_as<const float>(w13_global_scale),
      .w2_global_scale = data_as<const float>(w2_global_scale),
      .norm_weight = data_as<const float>(norm_weight),
      .x = data_as<const bf16_t>(x),
      .topk_ids = data_as<const int32_t>(topk_ids),
      .topk_weights = data_as<const float>(topk_weights),
      .x_sorted = data_as<bf16_t>(x_sorted),
      .act = data_as<bf16_t>(act),
      .y = data_as<float>(y),
      .counters = data_as<int32_t>(counters),
      .out = data_as<bf16_t>(out),
      .num_tokens = static_cast<int32_t>(num_tokens),
      .pair_capacity = static_cast<int32_t>(C.unwrap()),
      .local_start = static_cast<int32_t>(local_start),
      .num_local = static_cast<int32_t>(E.unwrap()),
      .eps = static_cast<float>(eps),
      .split_half_tiles = static_cast<int32_t>(split_half_tiles),
      .k_half_tiles = static_cast<int32_t>(k_half_tiles),
      .overflow_pass = static_cast<int32_t>(overflow_pass),
  };
  const uint32_t num_sms = runtime::get_sm_count(device.device_id);
  LaunchKernel(num_sms, Cfg::kThreads, stream, Cfg::kSmemBytes)
      .enable_pdl(true)(kernel, kernel_params<Cfg>(params, E.unwrap()));
  if constexpr (Cfg::kPipelined) {
    if (overflow_pass > 0) return;
    runtime::set_max_dynamic_smem_per_device<finalize_kernel<Cfg::kBitmapWords>>(device, kFinalizeSmemBytes);
    LaunchKernel(kFinalizePerSm * num_sms, 32, stream, kFinalizeSmemBytes)
        .enable_pdl(true)(finalize_kernel<Cfg::kBitmapWords>, params);
  }
}
}
