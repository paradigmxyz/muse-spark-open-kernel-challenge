/*
 * Grouped NVFP4 (W4A16) expert GEMM for large routed batches on Hopper (SM90).
 *
 * One thread block computes a tile of rows x output features with wgmma: the dequantized weights (Marlin
 * MoE layouts, unchanged) in registers, the activation rows in stage order (moe_wna16_wgmma_layout.h) in
 * shared memory. Numerics are the Marlin path's up to the order of the FP32 summation over K.
 */

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <cstddef>
#include <cstdint>

#include "moe_wna16_wgmma_layout.h"

namespace sglang {

namespace device::moe_wgmma {

constexpr int kSlots = 4;                      // shared-memory stage slots
constexpr int kBarrierBytes = 2 * kSlots * 8;  // data[slot] and empty[slot]
static_assert(kBarrierBytes <= 256);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900

// Needs SM90; moe_wna16_wgmma_supported() keeps other devices off this kernel.
template <int kRows>
struct Kernel {
  static constexpr int kThreads = 32;
  static constexpr int kFeatures = 64;
  static constexpr int kSmemBytes = 0;
};

template <bool kCompactOutput, int kRows>
__global__ void moe_wna16_wgmma_kernel(
    const char* __restrict__ x,
    const char* __restrict__ codes,
    char* __restrict__ c,
    const char* __restrict__ scales,
    const uint16_t* __restrict__ global_scales,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_routes_padded,
    int max_positions,
    int num_routes,
    int prob_n,
    int prob_k) {}

#else

__device__ __forceinline__ uint32_t shared_address(const void* pointer) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(pointer));
}

__device__ __forceinline__ void mbarrier_init(uint32_t barrier, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(barrier), "r"(count) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive(uint32_t barrier) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(barrier) : "memory");
}

__device__ __forceinline__ void mbarrier_expect(uint32_t barrier, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(barrier), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbarrier_wait(uint32_t barrier, uint32_t parity) {
  // Polled from C++: with the backward branch inside the asm block, warps waiting on different barriers hang.
  uint32_t done;
  do {
    asm volatile(
        "{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.b32 %0, 1, 0, p;\n}\n"
        : "=r"(done)
        : "r"(barrier), "r"(parity)
        : "memory");
  } while (done == 0);
}

// Async global -> shared copy reporting its bytes to an mbarrier. Async proxy, like wgmma's operand: no fence.
__device__ __forceinline__ void
bulk_copy(uint32_t shared_dst, const void* global_src, uint32_t bytes, uint32_t barrier) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
      ::"r"(shared_dst), "l"(global_src), "r"(bytes), "r"(barrier)
      : "memory");
}

// Shared -> global bulk copy of this thread's output row, tracked per thread in bulk groups.
__device__ __forceinline__ void bulk_store(void* global_dst, uint32_t shared_src, uint32_t bytes) {
  asm volatile(
      "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n" ::"l"(global_dst), "r"(shared_src), "r"(bytes)
      : "memory");
}
__device__ __forceinline__ void bulk_store_commit() {
  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void bulk_store_wait() {
  asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
}
// Barrier of the multiplying warpgroups only; the loaders run ahead on their own.
template <int kConsumerThreads>
__device__ __forceinline__ void consumer_sync() {
  asm volatile("bar.sync 1, %0;\n" ::"n"(kConsumerThreads) : "memory");
}

__device__ __forceinline__ void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int kPending>
__device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(kPending) : "memory");
}

// K-major shared-memory operand with the 128 B swizzle: eight 128-byte rows per 1 KiB group.
__device__ __forceinline__ uint64_t wgmma_descriptor(uint32_t shared_addr) {
  return static_cast<uint64_t>((shared_addr >> 4) & 0x3FFF) | (uint64_t{1} << 16) | (uint64_t{1024 >> 4} << 32) |
         (uint64_t{1} << 62);
}

__device__ __forceinline__ uint32_t bf16x2_mul(uint32_t a, bf16x2_t b) {
  const bf16x2_t product = __hmul2(*reinterpret_cast<bf16x2_t*>(&a), b);
  return *reinterpret_cast<const uint32_t*>(&product);
}

#define SGL_WGMMA_ACC4(d, j) "+f"(d[j][0]), "+f"(d[j][1]), "+f"(d[j][2]), "+f"(d[j][3])
#define SGL_WGMMA_ACC32(d, j)                                                                         \
  SGL_WGMMA_ACC4(d, j), SGL_WGMMA_ACC4(d, j + 1), SGL_WGMMA_ACC4(d, j + 2), SGL_WGMMA_ACC4(d, j + 3), \
      SGL_WGMMA_ACC4(d, j + 4), SGL_WGMMA_ACC4(d, j + 5), SGL_WGMMA_ACC4(d, j + 6), SGL_WGMMA_ACC4(d, j + 7)
#define SGL_WGMMA_OUT4(d, j) "=f"(d[j][0]), "=f"(d[j][1]), "=f"(d[j][2]), "=f"(d[j][3])
#define SGL_WGMMA_OUT32(d, j)                                                                         \
  SGL_WGMMA_OUT4(d, j), SGL_WGMMA_OUT4(d, j + 1), SGL_WGMMA_OUT4(d, j + 2), SGL_WGMMA_OUT4(d, j + 3), \
      SGL_WGMMA_OUT4(d, j + 4), SGL_WGMMA_OUT4(d, j + 5), SGL_WGMMA_OUT4(d, j + 6), SGL_WGMMA_OUT4(d, j + 7)
#define SGL_WGMMA_R0 "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,"
#define SGL_WGMMA_R0B "%24,%25,%26,%27,%28,%29,%30,%31"
#define SGL_WGMMA_R1 ",%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,"
#define SGL_WGMMA_R1B "%54,%55,%56,%57,%58,%59,%60,%61,%62,%63"
#define SGL_WGMMA_R2 ",%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,"
#define SGL_WGMMA_R2B "%86,%87,%88,%89,%90,%91,%92,%93,%94,%95"
#define SGL_WGMMA_R3 ",%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,"
#define SGL_WGMMA_R3B "%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127"
#define SGL_WGMMA_OP(n) "wgmma.mma_async.sync.aligned.m64n" #n "k16.f32.bf16.bf16 {"

// D[64 features x 64*kTiles rows] (+)= A[64 x 16] (registers) * B[16 x 64*kTiles] (shared memory), FP32.
// `kFirst` overwrites the accumulator (scale-d = 0). The fragments are in-out: live until the group ends.
template <int kTiles>
struct Wgmma;

template <>
struct Wgmma<1> {
  template <bool kFirst>
  static __device__ __forceinline__ void
  mma(float (&d)[8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    if constexpr (kFirst) {
      asm volatile(SGL_WGMMA_OP(64) SGL_WGMMA_R0 SGL_WGMMA_R0B "}, {%32,%33,%34,%35}, %36, 0, 1, 1, 0;\n"
                   : SGL_WGMMA_OUT32(d, 0), "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
                   : "l"(desc));
    } else {
      asm volatile(SGL_WGMMA_OP(64) SGL_WGMMA_R0 SGL_WGMMA_R0B "}, {%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
                   : SGL_WGMMA_ACC32(d, 0), "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
                   : "l"(desc));
    }
  }
};

template <>
struct Wgmma<2> {
  template <bool kFirst>
  static __device__ __forceinline__ void
  mma(float (&d)[16][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    if constexpr (kFirst) {
      asm volatile(SGL_WGMMA_OP(128) SGL_WGMMA_R0 SGL_WGMMA_R0B SGL_WGMMA_R1 SGL_WGMMA_R1B
                   "}, {%64,%65,%66,%67}, %68, 0, 1, 1, 0;\n"
                   : SGL_WGMMA_OUT32(d, 0), SGL_WGMMA_OUT32(d, 8), "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
                   : "l"(desc));
    } else {
      asm volatile(SGL_WGMMA_OP(128) SGL_WGMMA_R0 SGL_WGMMA_R0B SGL_WGMMA_R1 SGL_WGMMA_R1B
                   "}, {%64,%65,%66,%67}, %68, 1, 1, 1, 0;\n"
                   : SGL_WGMMA_ACC32(d, 0), SGL_WGMMA_ACC32(d, 8), "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
                   : "l"(desc));
    }
  }
};

template <>
struct Wgmma<3> {
  template <bool kFirst>
  static __device__ __forceinline__ void
  mma(float (&d)[24][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    if constexpr (kFirst) {
      asm volatile(SGL_WGMMA_OP(192) SGL_WGMMA_R0 SGL_WGMMA_R0B SGL_WGMMA_R1 SGL_WGMMA_R1B SGL_WGMMA_R2 SGL_WGMMA_R2B
                   "}, {%96,%97,%98,%99}, %100, 0, 1, 1, 0;\n"
                   : SGL_WGMMA_OUT32(d, 0), SGL_WGMMA_OUT32(d, 8), SGL_WGMMA_OUT32(d, 16), "+r"(a0), "+r"(a1),
                     "+r"(a2), "+r"(a3)
                   : "l"(desc));
    } else {
      asm volatile(SGL_WGMMA_OP(192) SGL_WGMMA_R0 SGL_WGMMA_R0B SGL_WGMMA_R1 SGL_WGMMA_R1B SGL_WGMMA_R2 SGL_WGMMA_R2B
                   "}, {%96,%97,%98,%99}, %100, 1, 1, 1, 0;\n"
                   : SGL_WGMMA_ACC32(d, 0), SGL_WGMMA_ACC32(d, 8), SGL_WGMMA_ACC32(d, 16), "+r"(a0), "+r"(a1),
                     "+r"(a2), "+r"(a3)
                   : "l"(desc));
    }
  }
};

template <>
struct Wgmma<4> {
  template <bool kFirst>
  static __device__ __forceinline__ void
  mma(float (&d)[32][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    if constexpr (kFirst) {
      asm volatile(SGL_WGMMA_OP(256) SGL_WGMMA_R0 SGL_WGMMA_R0B SGL_WGMMA_R1 SGL_WGMMA_R1B SGL_WGMMA_R2 SGL_WGMMA_R2B
                       SGL_WGMMA_R3 SGL_WGMMA_R3B "}, {%128,%129,%130,%131}, %132, 0, 1, 1, 0;\n"
                   : SGL_WGMMA_OUT32(d, 0), SGL_WGMMA_OUT32(d, 8), SGL_WGMMA_OUT32(d, 16), SGL_WGMMA_OUT32(d, 24),
                     "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
                   : "l"(desc));
    } else {
      asm volatile(SGL_WGMMA_OP(256) SGL_WGMMA_R0 SGL_WGMMA_R0B SGL_WGMMA_R1 SGL_WGMMA_R1B SGL_WGMMA_R2 SGL_WGMMA_R2B
                       SGL_WGMMA_R3 SGL_WGMMA_R3B "}, {%128,%129,%130,%131}, %132, 1, 1, 1, 0;\n"
                   : SGL_WGMMA_ACC32(d, 0), SGL_WGMMA_ACC32(d, 8), SGL_WGMMA_ACC32(d, 16), SGL_WGMMA_ACC32(d, 24),
                     "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
                   : "l"(desc));
    }
  }
};

// What a thread needs to stream one tile.
struct Tile {
  const char* x;           // the block's activations in stage order: [stage][block rows][128 B]
  char* c_row;             // this thread's output row at the tile's first feature (when row_stored)
  const char* codes;       // expert's packed codes: k16 block 0, the tile's first 64-feature group
  const char* scales;      // expert's block scales: k16 block 0, the tile's first feature
  size_t codes_k_stride;   // bytes between k16 blocks of codes
  size_t scales_k_stride;  // bytes between k16 blocks of scales
  uint32_t global_scale;   // BF16x2 expert scale
  uint32_t opaque_zero;    // zero the compiler cannot fold; keeps retired register fragments alive
  int stages;              // K / kStageK
  bool row_stored;
};

// Shared-memory map. Slot i holds one K stage: [activations | codes | scales]. data[i] completes when the
// stage's bytes have arrived, empty[i] when every multiplying thread has retired the steps reading it.
struct Shared {
  char* slots;
  uint32_t slots_addr;
  char* staging;          // a tile's output rows
  uint32_t staging_addr;
  uint32_t data;   // kSlots mbarriers
  uint32_t empty;  // kSlots mbarriers
};

// The kernel of one tile geometry: kRows rows x 64 * kWarpgroups output features.
template <int kRows>
struct Kernel {
  static_assert(kRows == 256 || kRows == 192);
  static constexpr int kTokens = kRows;                        // rows per routing block and tile
  static constexpr int kWarpgroups = kRows == 256 ? 2 : 3;     // warpgroups that decode and multiply
  static constexpr int kFeatures = 64 * kWarpgroups;           // output features per tile
  static constexpr int kConsumerThreads = 128 * kWarpgroups;
  static constexpr int kLoaderThreads = 128;                   // one warpgroup that issues the copies
  static constexpr int kThreads = kConsumerThreads + kLoaderThreads;
  // setmaxnreg re-splits the launch's registers between the roles; both splits add up to the launch's total.
  static constexpr int kLaunchRegisters = 65536 / kThreads / 8 * 8;
  static constexpr int kConsumerRegisters = kRows == 256 ? 232 : 160;
  static constexpr int kLoaderRegisters = kRows == 256 ? 40 : 32;
  static_assert(
      kConsumerThreads * kConsumerRegisters + kLoaderThreads * kLoaderRegisters <= kThreads * kLaunchRegisters);
  static constexpr int kXBytes = kRows * kStageK * 2;          // one stage of a block in BF16
  static constexpr int kCodeBytes = kWarpgroups * 32 * 16;     // one k16 block: [64-feature group][lane] code vectors
  static constexpr int kWBytes = 4 * kCodeBytes;               // [k16 block][64-feature group][lane]
  static constexpr int kSBytes = 4 * kFeatures;                // [k16 block][feature] block scales
  // activations, codes and scales, padded to the swizzle period
  static constexpr int kSlotBytes = (kXBytes + kWBytes + kSBytes + 1023) / 1024 * 1024;
  static constexpr int kOutRowBytes = kFeatures * 2 + 16;      // padded so a warp's 16-bit stores spread over banks
  static constexpr int kStagingBytes = kRows * kOutRowBytes;
  static constexpr int kSmemBytes = kSlots * kSlotBytes + kStagingBytes + 1024 + 256;
  static_assert(kStagingBytes % 16 == 0);

// Request a stage into slot sequence % kSlots; `sequence` numbers the block's stages across tiles, so a
// barrier alternates phase once per use. Loader warp w issues k16 block w of codes and scales, warp 0 the rows too.
template <int kTiles>
static __device__ __forceinline__ void request_stage(const Tile& tile, const Shared& sh, int stage, uint32_t sequence) {
  const uint32_t slot = sequence % kSlots;
  const uint32_t use = sequence / kSlots;
  if (use > 0) mbarrier_wait(sh.empty + slot * 8, (use - 1) & 1);
  const int block = (threadIdx.x - kConsumerThreads) >> 5;
  const uint32_t barrier = sh.data + slot * 8;
  const uint32_t dst = sh.slots_addr + slot * kSlotBytes;
  const size_t k16 = static_cast<size_t>(stage) * 4 + block;
  constexpr uint32_t kRowsBytes = kTiles * 64 * 128;
  mbarrier_expect(barrier, kCodeBytes + kFeatures + (block == 0 ? kRowsBytes : 0));
  bulk_copy(dst + kXBytes + block * kCodeBytes, tile.codes + k16 * tile.codes_k_stride, kCodeBytes, barrier);
  bulk_copy(dst + kXBytes + kWBytes + block * kFeatures, tile.scales + k16 * tile.scales_k_stride, kFeatures, barrier);
  if (block == 0) bulk_copy(dst, tile.x + static_cast<size_t>(stage) * kXBytes, kRowsBytes, barrier);
}

// Decode one stage of weights into `fragments` and issue its four wgmma steps as one group. Lane 4 * g + c of
// warp w holds Marlin's code word of 16-feature block w (features {g, g + 8}, k in {2c, 2c + 1, 2c + 8, 2c + 9}):
// its wgmma A fragment with the features as rows.
template <int kTiles, bool kFirst>
static __device__ __forceinline__ void multiply_stage(
    float (&d)[8 * kTiles][4],
    uint32_t (&fragments)[4][4],
    const char* codes,   // this thread's code word in k16 block 0 of the slot
    const char* scales,  // this thread's four scale bytes in k16 block 0 of the slot
    int scale_rot,
    uint32_t scale_top,
    uint64_t x_desc) {
  constexpr uint32_t kMask = 0x81c081c0u;
  // All eight shared-memory reads of the stage go out before the first decode step.
  uint32_t words[4], scale_words[4];
#pragma unroll
  for (int block = 0; block < 4; ++block) {
    words[block] = *reinterpret_cast<const uint32_t*>(codes + block * kCodeBytes);
    scale_words[block] = *reinterpret_cast<const uint32_t*>(scales + block * kFeatures);
  }
#pragma unroll
  for (int block = 0; block < 4; ++block) {
    const uint32_t q = words[block];
    // Marlin's dequant_fp8_scales: byte bits 6..0 -> BF16 bits 10..4 (the rotation puts this thread's two bytes
    // there); bit 7 -> BF16 bit 14 is set in every scale of the packed layout (certified): scale_top.
    const uint32_t sw = scale_words[block];
    const uint32_t scale = (__funnelshift_l(sw, sw, scale_rot) & 0x07F007F0u) | scale_top;
    // The multiply selects a half of `scales` itself.
    const bf16x2_t scales = *reinterpret_cast<const bf16x2_t*>(&scale);
    const bf16x2_t scale_g = __bfloat162bfloat162(scales.x);
    const bf16x2_t scale_g8 = __bfloat162bfloat162(scales.y);
    const uint32_t rot10 = (q << 10) | (q >> 22);
    const uint32_t rot14 = (q << 14) | (q >> 18);
    fragments[block][0] = bf16x2_mul(q & kMask, scale_g);                                          // g,   k low
    fragments[block][1] = bf16x2_mul(rot10 & kMask, scale_g8);                                     // g+8, k low
    fragments[block][2] = bf16x2_mul((q << 4) & kMask, scale_g);                                   // g,   k high
    fragments[block][3] = bf16x2_mul(((q << 6) & 0x80c080c0u) | (rot14 & 0x01000100u), scale_g8);  // g+8, k high
  }
  wgmma_fence();
  Wgmma<kTiles>::template mma<kFirst>(d, fragments[0][0], fragments[0][1], fragments[0][2], fragments[0][3], x_desc);
#pragma unroll
  for (int block = 1; block < 4; ++block) {
    // The next k16 step of a K-major row starts 32 bytes later (address field in 16-byte units).
    Wgmma<kTiles>::template mma<false>(
        d, fragments[block][0], fragments[block][1], fragments[block][2], fragments[block][3], x_desc + 2 * block);
  }
  wgmma_commit();
}

static __device__ __forceinline__ uint32_t fold_fragments(uint32_t (&fragments)[4][4]) {
  uint32_t folded = 0;
#pragma unroll
  for (int i = 0; i < 16; ++i) folded ^= fragments[i / 4][i % 4];
  return folded;
}

// The loaders' side of a tile with wgmma N = 64 * kTiles rows; returns the sequence number after the tile.
template <int kTiles>
static __device__ __forceinline__ uint32_t load_tile(const Tile& tile, const Shared& sh, uint32_t sequence) {
  if ((threadIdx.x & 31) == 0) {
#pragma unroll 1
    for (int stage = 0; stage < tile.stages; ++stage) request_stage<kTiles>(tile, sh, stage, sequence + stage);
  }
  return sequence + tile.stages;
}

template <int kTiles>
static __device__ __forceinline__ uint32_t run_tile(const Tile& tile, const Shared& sh, uint32_t sequence) {
  const int tid = threadIdx.x;
  const int warpgroup = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, c = lane & 3;

  float d[8 * kTiles][4];
  uint32_t even[4][4], odd[4][4];
  uint32_t keep = 0;

  // The thread's code word and scale bytes inside a slot. The eight scale bytes of feature group g are ordered
  // (g, g+16, g+8, g+24, g+32, g+48, g+40, g+56) by the Marlin permutation.
  const int code_offset = kXBytes + (warpgroup * 32 + lane) * 16 + warp * 4;
  const int scale_offset = kXBytes + kWBytes + warpgroup * 64 + g * 8 + (warp >> 1) * 4;
  // Bytes 0 and 2 of a scale word (rotate left by 4) or bytes 1 and 3 (by 28).
  const int scale_rot = 4 + (warp & 1) * 24;
  // The constant top bit with the tile's opaque zero: from a register, mask and OR are one instruction.
  const uint32_t scale_top = 0x40004000u | tile.opaque_zero;
  const uint64_t desc0 = wgmma_descriptor(sh.slots_addr);
  constexpr uint64_t kSlotDesc = kSlotBytes >> 4;

  // Stage s multiplies while stage s - 1 may still be in flight. Stage s - 2 has retired before its register
  // fragments are rewritten, and both warpgroups report that before its slot (`freed`) is refilled.
  // A tile holds a multiple of kSlots stages (checked at launch) and so starts at slot 0: a pass of the loop takes
  // the slots (0, 1) or (2, 3), its offsets alternate by an XOR, and the data barriers change phase at slot 0.
  static_assert(kSlots == 4);
  uint32_t slot_bytes = 0, slot_desc = 0, slot_bar = 0;
  uint32_t phase = (sequence / kSlots) & 1;
#define SGL_WGMMA_STAGE(stage, fragments, first, odd)                                                  \
  {                                                                                                    \
    if ((stage) >= 2) {                                                                                \
      wgmma_wait<1>();                                                                                 \
      keep ^= fold_fragments(fragments);                                                               \
      mbarrier_arrive(sh.empty + (slot_bar ^ 16) + (odd) * 8);                                         \
    }                                                                                                  \
    mbarrier_wait(sh.data + slot_bar + (odd) * 8, phase);                                              \
    const char* base = sh.slots + slot_bytes + (odd) * kSlotBytes;                                     \
    multiply_stage<kTiles, first>(                                                                     \
        d, fragments, base + code_offset, base + scale_offset, scale_rot, scale_top,                   \
        desc0 + slot_desc + (odd) * kSlotDesc);                                                        \
  }

  SGL_WGMMA_STAGE(0, even, true, 0)
  SGL_WGMMA_STAGE(1, odd, false, 1)
#pragma unroll 1
  for (int stage = 2; stage < tile.stages; stage += 2) {
    slot_bytes ^= 2 * kSlotBytes;
    slot_desc ^= 2 * static_cast<uint32_t>(kSlotDesc);
    slot_bar ^= 16;
    phase ^= slot_bar == 0;
    SGL_WGMMA_STAGE(stage, even, false, 0)
    SGL_WGMMA_STAGE(stage + 1, odd, false, 1)
  }
#undef SGL_WGMMA_STAGE

  wgmma_wait<0>();
  keep ^= fold_fragments(even) ^ fold_fragments(odd);
  sequence += tile.stages;
  mbarrier_arrive(sh.empty + ((sequence - 2) % kSlots) * 8);
  mbarrier_arrive(sh.empty + ((sequence - 1) % kSlots) * 8);
  // The previous tile's rows have left the staging area once every thread's bulk stores have completed.
  bulk_store_wait();
  consumer_sync<kConsumerThreads>();

  // Round each FP32 sum to BF16, then apply the expert's global scale in BF16, as Marlin's write_result.
  // The fragment holds features {f, f + 8} for row pairs (8j + 2c, 8j + 2c + 1); stage them row-major.
  const bf16x2_t global_scale = *reinterpret_cast<const bf16x2_t*>(&tile.global_scale);
  char* staged = sh.staging + (c * 2) * kOutRowBytes + (warpgroup * 64 + warp * 16 + g) * 2;
  d[0][0] = __uint_as_float(__float_as_uint(d[0][0]) | (keep & tile.opaque_zero));  // value unchanged
#pragma unroll
  for (int j = 0; j < 8 * kTiles; ++j) {
    const bf16x2_t low_sum = __halves2bfloat162(__float2bfloat16(d[j][0]), __float2bfloat16(d[j][1]));
    const bf16x2_t high_sum = __halves2bfloat162(__float2bfloat16(d[j][2]), __float2bfloat16(d[j][3]));
    const bf16x2_t low = __hmul2(low_sum, global_scale);
    const bf16x2_t high = __hmul2(high_sum, global_scale);
    char* row = staged + j * 8 * kOutRowBytes;
    *reinterpret_cast<bf16_t*>(row) = low.x;
    *reinterpret_cast<bf16_t*>(row + kOutRowBytes) = low.y;
    *reinterpret_cast<bf16_t*>(row + 16) = high.x;
    *reinterpret_cast<bf16_t*>(row + kOutRowBytes + 16) = high.y;
  }
  // The rows were staged through the generic proxy; the bulk stores read them through the async proxy.
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  consumer_sync<kConsumerThreads>();
  // One asynchronous copy per row; the next tile's stages start while the rows are on their way.
  if (tile.row_stored) bulk_store(tile.c_row, sh.staging_addr + tid * kOutRowBytes, kFeatures * 2);
  bulk_store_commit();
  return sequence;
}

// The tile loop of one role. Both roles walk the same tiles in the same order.
template <bool kCompactOutput, bool kLoader>
static __device__ __forceinline__ void run_tiles(
    const char* x,
    const char* codes,
    char* c,
    const char* scales,
    const uint16_t* global_scales,
    const int32_t* sorted_ids,
    const int32_t* expert_ids,
    const int32_t* num_routes_padded,
    int max_positions,
    int num_routes,
    int prob_n,
    int prob_k,
    const Shared& sh) {
  const int tid = threadIdx.x;
  const int num_blocks = min(num_routes_padded[0], max_positions) / kTokens;
  const int slabs = (prob_n + kFeatures - 1) / kFeatures;
  const int total_tiles = num_blocks * slabs;
  const int stages = prob_k / kStageK;
  const size_t codes_per_expert = static_cast<size_t>(prob_k) * prob_n / 2;
  const size_t scales_per_expert = static_cast<size_t>(prob_k / 16) * prob_n;
  uint32_t sequence = 0;

  // Tiles are numbered block-major so that the thread blocks of a round share an expert's weights and rows in L2.
  for (int index = blockIdx.x; index < total_tiles; index += gridDim.x) {
    const int block = index / slabs;
    const int slab = index - block * slabs;
    const int expert = expert_ids[block];
    if (expert < 0) continue;

    // Rows are valid first within a block, so the 64-row groups in use are those whose first row is a route.
    int tiles = 0;
#pragma unroll
    for (int group = 0; group < kTokens / 64; ++group) {
      tiles += sorted_ids[block * kTokens + group * 64] < num_routes ? 1 : 0;
    }
    if (tiles == 0) continue;

    // Loader threads own no row, nor do multiplying threads beyond the tile's rows.
    const int route = (kLoader || tid >= kTokens) ? num_routes : sorted_ids[block * kTokens + tid];
    const bool row_valid = route < num_routes;

    Tile tile;
    tile.row_stored = row_valid;
    const size_t out_row =
        !row_valid ? 0 : (kCompactOutput ? static_cast<size_t>(block) * kTokens + tid : static_cast<size_t>(route));
    // N need not be a multiple of the tile's features: the last tile then starts early and rewrites the same bits.
    const int feature = min(slab * kFeatures, prob_n - kFeatures);
    tile.x = x + static_cast<size_t>(block) * stages * kXBytes;
    tile.c_row = c + (out_row * prob_n + feature) * 2;
    tile.codes_k_stride = static_cast<size_t>(prob_n) * 8;
    tile.scales_k_stride = static_cast<size_t>(prob_n);
    tile.codes = codes + expert * codes_per_expert + static_cast<size_t>(feature / 64) * 512;
    tile.scales = scales + expert * scales_per_expert + feature;
    tile.global_scale = static_cast<uint32_t>(global_scales[expert]) * 0x10001u;
    tile.opaque_zero = static_cast<uint32_t>(num_routes) >> 31;
    tile.stages = stages;

    // The smallest wgmma N covering the valid rows is enough.
    if constexpr (kLoader) {
      switch (tiles) {
        case 1:
          sequence = load_tile<1>(tile, sh, sequence);
          break;
        case 2:
          sequence = load_tile<2>(tile, sh, sequence);
          break;
        case 3:
          sequence = load_tile<3>(tile, sh, sequence);
          break;
        default:
          sequence = load_tile<kTokens / 64>(tile, sh, sequence);
          break;
      }
    } else {
      switch (tiles) {
        case 1:
          sequence = run_tile<1>(tile, sh, sequence);
          break;
        case 2:
          sequence = run_tile<2>(tile, sh, sequence);
          break;
        case 3:
          sequence = run_tile<3>(tile, sh, sequence);
          break;
        default:
          sequence = run_tile<kTokens / 64>(tile, sh, sequence);
          break;
      }
    }
  }
  // The last tile's rows must have reached global memory before the thread ends.
  if constexpr (!kLoader) bulk_store_wait();
}
};  // struct Kernel

// c = x @ dequant(expert), one routing block of kRows rows at a time. kCompactOutput: row p of the routing
// tables goes to row p of `c` (where the SwiGLU reads it), otherwise the row of route r to row r.
template <bool kCompactOutput, int kRows>
__global__ void __launch_bounds__(Kernel<kRows>::kThreads) moe_wna16_wgmma_kernel(
    const char* __restrict__ x,
    const char* __restrict__ codes,
    char* __restrict__ c,
    const char* __restrict__ scales,
    const uint16_t* __restrict__ global_scales,  // one BF16 per expert
    const int32_t* __restrict__ sorted_ids,      // routes grouped by expert, padded to kRows per expert
    const int32_t* __restrict__ expert_ids,      // expert of every kRows block; negative blocks are skipped
    const int32_t* __restrict__ num_routes_padded,
    int max_positions,  // whole blocks in sorted_ids; bounds the padded count
    int num_routes,     // routes >= num_routes are padding
    int prob_n,
    int prob_k) {
  using K = Kernel<kRows>;
  extern __shared__ char shared_raw[];
  // The swizzle is a function of the shared address, so the slots start on a 1 KiB boundary.
  const uint32_t raw = shared_address(shared_raw);
  Shared sh;
  sh.slots = shared_raw + (((raw + 1023u) & ~1023u) - raw);
  sh.slots_addr = shared_address(sh.slots);
  sh.staging = sh.slots + kSlots * K::kSlotBytes;
  sh.staging_addr = sh.slots_addr + kSlots * K::kSlotBytes;
  sh.data = sh.staging_addr + K::kStagingBytes;
  sh.empty = sh.data + kSlots * 8;

  const int tid = threadIdx.x;
  if (tid == 0) {
#pragma unroll
    for (int slot = 0; slot < kSlots; ++slot) {
      mbarrier_init(sh.data + slot * 8, K::kLoaderThreads / 32);
      mbarrier_init(sh.empty + slot * 8, K::kConsumerThreads);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  // The loaders hand registers to the multiplying warpgroups, which hold the accumulator of a tile each.
  if (tid >= K::kConsumerThreads) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(K::kLoaderRegisters));
    K::template run_tiles<kCompactOutput, true>(
        x, codes, c, scales, global_scales, sorted_ids, expert_ids, num_routes_padded, max_positions, num_routes,
        prob_n, prob_k, sh);
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(K::kConsumerRegisters));
    K::template run_tiles<kCompactOutput, false>(
        x, codes, c, scales, global_scales, sorted_ids, expert_ids, num_routes_padded, max_positions, num_routes,
        prob_n, prob_k, sh);
  }
}

#endif

}  // namespace device::moe_wgmma

// True on Hopper with enough opt-in shared memory for either geometry.
inline bool moe_wna16_wgmma_supported() {
  int device, major, minor, shared;
  host::RuntimeDeviceCheck(cudaGetDevice(&device));
  host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
  host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  namespace wg = device::moe_wgmma;
  return major == 9 && minor == 0 && shared >= wg::Kernel<256>::kSmemBytes && shared >= wg::Kernel<192>::kSmemBytes;
}

// c = x @ dequant(expert(row)) for every routing block of block_rows (256 or 192) rows; x is stage-ordered
// (moe_wna16_wgmma_gather). compact_output is the kernel's kCompactOutput.
inline void moe_wna16_wgmma_gemm(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView c,
    tvm::ffi::TensorView b_q_weight,
    tvm::ffi::TensorView b_scales,
    tvm::ffi::TensorView global_scale,
    tvm::ffi::TensorView sorted_token_ids,
    tvm::ffi::TensorView expert_ids,
    tvm::ffi::TensorView num_tokens_post_padded,
    int64_t num_routes,
    int64_t size_n,
    int64_t size_k,
    bool compact_output,
    int64_t block_rows) {
  using namespace host;
  namespace wg = device::moe_wgmma;
  RuntimeCheck(wg::is_block_rows(block_rows), "unsupported routing block");
  const int64_t features = block_rows == 256 ? wg::Kernel<256>::kFeatures : wg::Kernel<192>::kFeatures;

  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({-1, size_k}).with_dtype<bf16_t>().with_device(device).verify(x);
  TensorMatcher({-1, size_n}).with_dtype<bf16_t>().with_device(device).verify(c);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(sorted_token_ids);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(expert_ids);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(num_tokens_post_padded);
  device.verify(b_q_weight.device());
  device.verify(b_scales.device());
  device.verify(global_scale.device());
  RuntimeCheck(x.is_contiguous() && c.is_contiguous(), "activations and output must be contiguous");
  RuntimeCheck(b_q_weight.is_contiguous() && b_scales.is_contiguous(), "weights must be contiguous");
  RuntimeCheck(size_k % (4 * wg::kStageK) == 0 && size_n % 64 == 0 && size_n >= features, "unsupported K or N");
  RuntimeCheck(
      b_q_weight.dim() == 3 && b_q_weight.size(1) == size_k / 16 && b_q_weight.size(2) == 2 * size_n,
      "packed weight shape mismatch");
  RuntimeCheck(
      b_scales.dim() == 3 && b_scales.size(0) == b_q_weight.size(0) && b_scales.size(1) == size_k / 16 &&
          b_scales.size(2) == size_n,
      "block scale shape mismatch");
  RuntimeCheck(global_scale.size(0) == b_q_weight.size(0), "global scale shape mismatch");
  RuntimeCheck(x.size(0) >= sorted_token_ids.size(0), "stage buffer is smaller than the routing table");
  RuntimeCheck(
      c.size(0) >= (compact_output ? sorted_token_ids.size(0) : num_routes), "output is smaller than the routing");
  RuntimeCheck(num_routes < (int64_t{1} << 31), "too many routes");
  // Bulk copies and vector stores move 16-byte units; all row and table strides are multiples of 16 bytes.
  for (const void* pointer : {x.data_ptr(), c.data_ptr(), b_q_weight.data_ptr(), b_scales.data_ptr()}) {
    RuntimeCheck(reinterpret_cast<uintptr_t>(pointer) % 16 == 0, "tensors must be 16-byte aligned");
  }

  DLDevice dl_device = device.unwrap();
  int sms = 0;
  RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dl_device.device_id));
  cudaStream_t stream = LaunchKernel::resolve_device(dl_device);
  auto launch = [&](auto kernel, int threads, int smem_bytes) {
    RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    kernel<<<sms, threads, smem_bytes, stream>>>(
        static_cast<const char*>(x.data_ptr()),
        static_cast<const char*>(b_q_weight.data_ptr()),
        static_cast<char*>(c.data_ptr()),
        static_cast<const char*>(b_scales.data_ptr()),
        static_cast<const uint16_t*>(global_scale.data_ptr()),
        static_cast<const int32_t*>(sorted_token_ids.data_ptr()),
        static_cast<const int32_t*>(expert_ids.data_ptr()),
        static_cast<const int32_t*>(num_tokens_post_padded.data_ptr()),
        static_cast<int>(sorted_token_ids.size(0) / block_rows * block_rows),
        static_cast<int>(num_routes),
        static_cast<int>(size_n),
        static_cast<int>(size_k));
  };
  if (block_rows == 256) {
    using K = wg::Kernel<256>;
    if (compact_output) {
      launch(wg::moe_wna16_wgmma_kernel<true, 256>, K::kThreads, K::kSmemBytes);
    } else {
      launch(wg::moe_wna16_wgmma_kernel<false, 256>, K::kThreads, K::kSmemBytes);
    }
  } else {
    using K = wg::Kernel<192>;
    if (compact_output) {
      launch(wg::moe_wna16_wgmma_kernel<true, 192>, K::kThreads, K::kSmemBytes);
    } else {
      launch(wg::moe_wna16_wgmma_kernel<false, 192>, K::kThreads, K::kSmemBytes);
    }
  }
  RuntimeDeviceCheck(cudaGetLastError());
}

}  // namespace sglang
