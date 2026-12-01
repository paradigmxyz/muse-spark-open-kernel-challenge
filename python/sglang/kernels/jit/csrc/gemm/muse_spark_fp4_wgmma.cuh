// NVFP4 W4A16 expert GEMM for Hopper (SM90), reading the weights as Marlin packs them.
// Arithmetic. Codes and scales are turned into the same BF16 bit patterns as Marlin's
// `dequant` and `dequant_fp8_scales`, their product is the same `__hmul2`, the accumulation is
// FP32 on the tensor cores, and the epilogue is Marlin's: FP32 to BF16, then the per-expert
// global scale as a BF16 multiply. Only the order in which the K products are added differs.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#if SGL_CUDA_ARCH != 900
#error "muse_spark_fp4_wgmma.cuh is written for SM90 (wgmma and TMA); the Python wrapper gates the load."
#endif

namespace sglang {

namespace device::fp4_wgmma {
inline constexpr int kItemRows = 128;
inline constexpr int kMaxTokens = 128;
inline constexpr int kQuadK = 64;
inline constexpr int kStageQuads = 4;
inline constexpr int kWeightSlots = 4;
inline constexpr int kActSlots = 2;
inline constexpr int kQueueDepth = 4;
inline constexpr int kQueueInts = 8;
inline constexpr int kMaxLocalExperts = 64;
inline constexpr int kRowAlign = 8;

inline constexpr int kConsumerThreads = 256;
inline constexpr int kThreads = kConsumerThreads + 64;
inline constexpr int kGatherThreads = 256;

inline constexpr int kCodeRowBytes = kItemRows * 16 / 2;
inline constexpr int kScaleRowBytes = kItemRows;
inline constexpr int kStageKTiles = kStageQuads * kQuadK / 16;
inline constexpr int kCodeStageBytes = kStageKTiles * kCodeRowBytes;
inline constexpr int kWeightStageBytes = kStageKTiles * (kCodeRowBytes + kScaleRowBytes);
inline constexpr int kActBoxBytes = kMaxTokens * kQuadK * 2;
inline constexpr int kActStageBytes = kStageQuads * kActBoxBytes;

inline constexpr int kPlanTickets = 2 * kMaxLocalExperts;
inline constexpr int kPlanInts = kPlanTickets + 2;

// Dynamic shared memory.
struct Smem {
  static constexpr int kWeights = kActSlots * kActStageBytes;
  static constexpr int kBarriers = (kWeights + kWeightSlots * kWeightStageBytes + 127) / 128 * 128;
  static constexpr int kNumBarriers = 2 * kWeightSlots + 2 * kActSlots + 2 * kQueueDepth;
  static constexpr int kQueue = kBarriers + kNumBarriers * 8;
  static constexpr int kBytes = kQueue + (kQueueDepth * kQueueInts + kMaxLocalExperts) * 4;
};
static_assert(kWeightStageBytes % 1024 == 0 && Smem::kWeights % 1024 == 0, "TMA destinations stay aligned");
static_assert(Smem::kBytes <= 227 * 1024, "one CTA per SM must fit the SM90 shared memory");

struct TensorMaps {
  CUtensorMap act[kMaxTokens / kRowAlign];
  CUtensorMap codes;
  CUtensorMap scales;
};

struct GemmParams {
  const bf16_t* global_scale;
  const int32_t* plan;
  const int32_t* sorted_ids;
  bf16_t* out;
  int32_t* tickets;
  int32_t num_routes;
  int32_t tiles;
  int32_t stages;
  int32_t out_cols;
  int32_t gate_rows;
  int32_t experts;
};

struct GatherParams {
  const bf16_t* x;
  const int32_t* sorted_ids;
  const int32_t* expert_ids;
  const int32_t* num_rows;
  bf16_t* x_sorted;
  int32_t* plan;
  int32_t num_routes;
  int32_t top_k;
  int32_t size_k;
};

// The barrier, TMA and wgmma control wrappers clobber memory, so that the C++ compiler keeps
// shared-memory accesses on their side of the operation.
SGL_DEVICE uint32_t to_shared(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

SGL_DEVICE void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" ::"r"(to_shared(bar)), "r"(count) : "memory");
}

SGL_DEVICE void mbar_arrive(uint64_t* bar) {
  asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared.b64 st, [%0];\n}\n" ::"r"(to_shared(bar)) : "memory");
}

SGL_DEVICE void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile(
      "{\n.reg .b64 st;\nmbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\n}\n" ::"r"(to_shared(bar)),
      "r"(bytes)
      : "memory");
}

// Waits for the phase of the given parity to complete.
SGL_DEVICE void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\nFP4_WGMMA_WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n"
      "@!p bra FP4_WGMMA_WAIT_%=;\n}\n" ::"r"(to_shared(bar)),
      "r"(parity)
      : "memory");
}

SGL_DEVICE void fence_mbarrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

SGL_DEVICE void prefetch_tensormap(const CUtensorMap* map) {
  asm volatile("prefetch.tensormap [%0];\n" ::"l"(map) : "memory");
}

// Tensor-map coordinates are (innermost, ..., outermost), in elements of the map's data type.
SGL_DEVICE void tma_load_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%2, %3}], [%4];\n" ::"r"(dst),
      "l"(map),
      "r"(c0),
      "r"(c1),
      "r"(to_shared(bar))
      : "memory");
}

SGL_DEVICE void tma_load_3d(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%2, %3, %4}], [%5];\n" ::"r"(dst),
      "l"(map),
      "r"(c0),
      "r"(c1),
      "r"(c2),
      "r"(to_shared(bar))
      : "memory");
}

SGL_DEVICE void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

SGL_DEVICE void wgmma_commit_group() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

/// \brief Wait until every committed wgmma group of this warpgroup has completed.
SGL_DEVICE void wgmma_wait_all() {
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
}

/// \brief Wait until at most the last committed wgmma group of this warpgroup is in flight.
SGL_DEVICE void wgmma_wait_but_one() {
  asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
}

// An empty statement that names a register, after CUTLASS's warpgroup_fence_operand.
SGL_DEVICE void fence_operand(float& reg) {
  asm volatile("" : "+f"(reg) :: "memory");
}

// The same for an A register, which a group reads while it is in flight.
SGL_DEVICE void fence_operand(uint32_t& reg) {
  asm volatile("" : "+r"(reg) :: "memory");
}

// wgmma m64nNk16 with A (the weights) in registers and B (the tokens) behind a shared-memory
// descriptor: D[64 x N] += A[64 x 16] * B[16 x N], FP32 accumulate.
template <int kTokens>
struct Wgmma;

#define SGL_FP4_WGMMA_D4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define SGL_FP4_WGMMA_D8(i) SGL_FP4_WGMMA_D4(i), SGL_FP4_WGMMA_D4(i + 4)

template <>
struct Wgmma<32> {
  static SGL_DEVICE void mma(float* d, const uint32_t* a, uint64_t desc) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {"
        "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15"
        "}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
        : SGL_FP4_WGMMA_D8(0), SGL_FP4_WGMMA_D8(8)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};

template <>
struct Wgmma<64> {
  static SGL_DEVICE void mma(float* d, const uint32_t* a, uint64_t desc) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {"
        "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31"
        "}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
        : SGL_FP4_WGMMA_D8(0), SGL_FP4_WGMMA_D8(8), SGL_FP4_WGMMA_D8(16), SGL_FP4_WGMMA_D8(24)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};

template <>
struct Wgmma<96> {
  static SGL_DEVICE void mma(float* d, const uint32_t* a, uint64_t desc) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {"
        "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47"
        "}, {%48,%49,%50,%51}, %52, p, 1, 1, 0;\n}\n"
        : SGL_FP4_WGMMA_D8(0), SGL_FP4_WGMMA_D8(8), SGL_FP4_WGMMA_D8(16), SGL_FP4_WGMMA_D8(24),
          SGL_FP4_WGMMA_D8(32), SGL_FP4_WGMMA_D8(40)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};

template <>
struct Wgmma<128> {
  static SGL_DEVICE void mma(float* d, const uint32_t* a, uint64_t desc) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {"
        "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63"
        "}, {%64,%65,%66,%67}, %68, p, 1, 1, 0;\n}\n"
        : SGL_FP4_WGMMA_D8(0), SGL_FP4_WGMMA_D8(8), SGL_FP4_WGMMA_D8(16), SGL_FP4_WGMMA_D8(24),
          SGL_FP4_WGMMA_D8(32), SGL_FP4_WGMMA_D8(40), SGL_FP4_WGMMA_D8(48), SGL_FP4_WGMMA_D8(56)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};

#undef SGL_FP4_WGMMA_D8
#undef SGL_FP4_WGMMA_D4

SGL_DEVICE uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
  const bf16x2_t r = __hmul2(*reinterpret_cast<const bf16x2_t*>(&a), *reinterpret_cast<const bf16x2_t*>(&b));
  return *reinterpret_cast<const uint32_t*>(&r);
}

// Byte `index` of `word` as two copies of the BF16 scale Marlin multiplies by.
// A zero or subnormal E4M3 scale has the top bit clear and becomes a BF16 so small that every
// product with a code is zero, exactly as in Marlin.
SGL_DEVICE uint32_t scale_pair(uint32_t word, uint32_t index) {
  const uint32_t b = __byte_perm(word, 0u, 0x4040u | index | (index << 8));
  return (b << 4) + (b & 0x00800080u) * 0x70u;
}

// One Marlin weight word to the four A registers of a k16 step, each code scaled.
SGL_DEVICE void decode_word(uint32_t word, uint32_t scale_n, uint32_t scale_n8, uint32_t* a) {
  constexpr uint32_t kCode = 0x81C081C0u;
  const uint32_t lo = word & 0x00FF00FFu;
  const uint32_t hi = (word >> 8) & 0x00FF00FFu;
  const uint32_t lo_s = lo + (lo & 0x00880088u) * 63u;
  const uint32_t hi_s = hi + (hi & 0x00880088u) * 63u;
  a[0] = mul_bf16x2((lo_s << 6) & kCode, scale_n);
  a[1] = mul_bf16x2((hi_s << 6) & kCode, scale_n8);
  a[2] = mul_bf16x2((lo_s << 2) & kCode, scale_n);
  a[3] = mul_bf16x2((hi_s << 2) & kCode, scale_n8);
}

// Position inside its quad of 64 of column `c` (see the file header).
SGL_DEVICE int quad_position(int c) {
  return 16 * ((c >> 1) & 3) + 8 * ((c >> 3) & 1) + 2 * (c >> 4) + (c & 1);
}

// The four wgmma steps of one quad against the token box at `box`.
template <int kTokens>
SGL_DEVICE void mma_quad(float* acc, const uint32_t* a, uint32_t box) {
  constexpr uint64_t kDescHigh = static_cast<uint64_t>(0x40000040u) << 32;
  const uint32_t lo = (box >> 4) | 0x10000u;
  wgmma_fence();
#pragma unroll
  for (uint32_t s = 0; s < 4; ++s) {
    Wgmma<kTokens>::mma(acc, a + 4 * s, kDescHigh | static_cast<uint64_t>(lo + 2u * s));
  }
  wgmma_commit_group();
}

struct Rings {
  uint8_t* smem;
  uint64_t* weights_full;
  uint64_t* weights_empty;
  uint64_t* act_full;
  uint64_t* act_empty;
};

// This lane's 4 code words and its scale word of quad `quad` of the weight stage at `stage`.
SGL_DEVICE void load_quad(uint32_t* raw, const uint8_t* stage, int quad, int warp, int lane) {
  const int k_tile = 4 * quad + (lane & 3);
  const int row = 4 * (warp >> 2) + (lane >> 3);
  const int chunk = 4 * ((lane >> 2) & 1);
  const uint8_t* codes = stage + k_tile * kCodeRowBytes + row * 128 + (warp & 3) * 4;
  const uint8_t* scales = stage + kCodeStageBytes + k_tile * kScaleRowBytes + (warp >> 2) * 64 + (lane >> 2) * 8;
  raw[4] = *reinterpret_cast<const uint32_t*>(scales + ((warp & 3) >> 1) * 4);
#pragma unroll
  for (int s = 0; s < 4; ++s) raw[s] = *reinterpret_cast<const uint32_t*>(codes + 16 * ((chunk + s) ^ row));
}

// Those words as 16 wgmma A registers.
SGL_DEVICE void decode_raw(uint32_t* a, const uint32_t* raw, int warp) {
  const uint32_t scale_n = scale_pair(raw[4], static_cast<uint32_t>(warp & 1));
  const uint32_t scale_n8 = scale_pair(raw[4], static_cast<uint32_t>(warp & 1) + 2u);
#pragma unroll
  for (int s = 0; s < 4; ++s) decode_word(raw[s], scale_n, scale_n8, a + 4 * s);
}

// Marlin's epilogue on this lane's accumulators: FP32 to BF16, then the global scale as a BF16
// multiply (marlin_template.h, `write`).
template <int kTokens, bool kDown>
SGL_DEVICE void write_item(
    const float* acc, int warp, int lane, int expert, int tile, int row0, int rows, const GemmParams& P) {
  const int g = lane >> 2;
  const int t = lane & 3;
  const bf16x2_t global_scale = __bfloat162bfloat162(P.global_scale[expert]);
  const int n = kItemRows * tile + 16 * warp + g;
  int col_n = n;
  int col_n8 = n + 8;
  if constexpr (!kDown) {
    const int half = n >= P.gate_rows ? P.gate_rows : 0;
    const int c = n - half;
    col_n = half + (c & ~63) + quad_position(c & 63);
    col_n8 = half + ((c + 8) & ~63) + quad_position((c + 8) & 63);
  }
  const bool even = (g & 1) == 0;
  const int col = even ? col_n : col_n8 - 1;
  const int64_t stride = P.out_cols;
  bf16_t* dst = P.out + col;
  if constexpr (!kDown) dst += (row0 + 2 * t) * stride;
  [[maybe_unused]] const uint32_t row_bytes = 2u * static_cast<uint32_t>(P.out_cols);
  [[maybe_unused]] uint8_t* const pair_bytes = reinterpret_cast<uint8_t*>(P.out + col);
  [[maybe_unused]] uint32_t ids[kTokens / 4];
  if constexpr (kDown) {
#pragma unroll
    for (int j = 0; j < kTokens / 8; ++j) {
      uint2 pair = make_uint2(0u, 0u);
      if (8 * j < rows) pair = *reinterpret_cast<const uint2*>(P.sorted_ids + row0 + 8 * j + 2 * t);
      ids[2 * j] = pair.x;
      ids[2 * j + 1] = pair.y;
    }
  }
#pragma unroll
  for (int j = 0; j < kTokens / 8; ++j) {
    const bf16x2_t y_n =
        __hmul2(__halves2bfloat162(__float2bfloat16(acc[4 * j]), __float2bfloat16(acc[4 * j + 1])), global_scale);
    const bf16x2_t y_n8 =
        __hmul2(__halves2bfloat162(__float2bfloat16(acc[4 * j + 2]), __float2bfloat16(acc[4 * j + 3])), global_scale);
    const uint32_t bits_n = *reinterpret_cast<const uint32_t*>(&y_n);
    const uint32_t bits_n8 = *reinterpret_cast<const uint32_t*>(&y_n8);
    const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, even ? bits_n8 : bits_n, 4);
    const uint32_t left = even ? bits_n : other;
    const uint32_t right = even ? other : bits_n8;
    if (8 * j < rows) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint32_t word = __byte_perm(left, right, h == 0 ? 0x5410u : 0x7632u);
        if constexpr (kDown) {
          const int32_t id = static_cast<int32_t>(ids[2 * j + h]);
          if (id < P.num_routes) {
            *reinterpret_cast<uint32_t*>(pair_bytes + uint64_t{static_cast<uint32_t>(id)} * row_bytes) = word;
          }
        } else {
          *reinterpret_cast<uint32_t*>(dst + h * stride) = word;
        }
      }
    }
    if constexpr (!kDown) dst += 8 * stride;
  }
}

// One work item on the consumer side.
template <int kTokens, bool kDown>
SGL_DEVICE void run_item(
    const Rings& R, int& stage_count, int warp, int lane, int expert, int tile, int row0, int rows,
    const GemmParams& P) {
  float acc[kTokens / 2];
#pragma unroll
  for (int i = 0; i < kTokens / 2; ++i) acc[i] = 0.f;
  uint32_t a[2][16];
#pragma unroll
  for (int i = 0; i < 16; ++i) a[0][i] = a[1][i] = 0u;
  const int first = stage_count;
  uint32_t raw[5];
#pragma unroll 1
  for (int st = 0; st < P.stages; ++st) {
    const int sc = first + st;
    const int ws = sc % kWeightSlots;
    const int xs = sc % kActSlots;
    mbar_wait(R.weights_full + ws, static_cast<uint32_t>((sc / kWeightSlots) & 1));
    mbar_wait(R.act_full + xs, static_cast<uint32_t>((sc / kActSlots) & 1));
    const uint8_t* stage = R.smem + Smem::kWeights + ws * kWeightStageBytes;
    const uint32_t boxes = to_shared(R.smem + xs * kActStageBytes);
    load_quad(raw, stage, 0, warp, lane);
#pragma unroll
    for (int quad = 0; quad < kStageQuads; ++quad) {
      decode_raw(a[quad & 1], raw, warp);
      if (quad + 1 < kStageQuads) load_quad(raw, stage, quad + 1, warp, lane);
      mma_quad<kTokens>(acc, a[quad & 1], boxes + static_cast<uint32_t>(quad * kActBoxBytes));
      wgmma_wait_but_one();
#pragma unroll
      for (int i = 0; i < 16; ++i) fence_operand(a[(quad + 1) & 1][i]);
    }
    wgmma_wait_all();
#pragma unroll
    for (int i = 0; i < kTokens / 2; ++i) fence_operand(acc[i]);
    mbar_arrive(R.weights_empty + ws);
    mbar_arrive(R.act_empty + xs);
  }
  stage_count = first + P.stages;
  write_item<kTokens, kDown>(acc, warp, lane, expert, tile, row0, rows, P);
}

// One of the two expert GEMMs over all local routes.
template <bool kDown>
__global__ void __launch_bounds__(kThreads, 1)
gemm_kernel(const __grid_constant__ TensorMaps maps, const GemmParams P) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* weights_full = reinterpret_cast<uint64_t*>(smem + Smem::kBarriers);
  uint64_t* weights_empty = weights_full + kWeightSlots;
  uint64_t* act_full = weights_empty + kWeightSlots;
  uint64_t* act_empty = act_full + kActSlots;
  uint64_t* queue_full = act_empty + kActSlots;
  uint64_t* queue_empty = queue_full + kQueueDepth;
  int* queue = reinterpret_cast<int*>(smem + Smem::kQueue);
  int* order = queue + kQueueDepth * kQueueInts;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid == 0) {
    for (int i = 0; i < kWeightSlots; ++i) {
      mbar_init(weights_full + i, 1);
      mbar_init(weights_empty + i, kConsumerThreads);
    }
    for (int i = 0; i < kActSlots; ++i) {
      mbar_init(act_full + i, 1);
      mbar_init(act_empty + i, kConsumerThreads);
    }
    for (int i = 0; i < kQueueDepth; ++i) {
      mbar_init(queue_full + i, 1);
      mbar_init(queue_empty + i, kConsumerThreads + 32);
    }
    fence_mbarrier_init();
  }
  __syncthreads();

  if (warp == 8) {
    const int halves = P.experts > 32 ? 2 : 1;
    int my_rows[2];
    int rank[2] = {0, 0};
#pragma unroll
    for (int h = 0; h < 2; ++h) my_rows[h] = h < halves ? P.plan[kMaxLocalExperts + lane + 32 * h] : 0;
#pragma unroll 1
    for (int hj = 0; hj < halves; ++hj) {
      const int src = hj == 0 ? my_rows[0] : my_rows[1];
#pragma unroll 1
      for (int j = 0; j < 32; ++j) {
        const int other = __shfl_sync(0xFFFFFFFFu, src, j);
        const int other_expert = 32 * hj + j;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int mine = lane + 32 * h;
          rank[h] += (other > my_rows[h] || (other == my_rows[h] && other_expert < mine)) ? 1 : 0;
        }
      }
    }
    order[rank[0]] = lane;
    if (halves == 2) order[rank[1]] = lane + 32;
    __syncwarp();
    int lane_expert[2];
    int lane_rows[2];
    int lane_chunks[2];
    int lane_chunk_rows[2];
    int lane_items[2];
    int lane_first_row[2];
    int items_through[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      lane_expert[h] = h < halves ? order[lane + 32 * h] : 0;
      lane_rows[h] = h < halves ? P.plan[kMaxLocalExperts + lane_expert[h]] : 0;
      lane_chunks[h] = (lane_rows[h] + kMaxTokens - 1) / kMaxTokens;
      lane_chunk_rows[h] = lane_chunks[h] > 0 ? kMaxTokens : 0;
      lane_items[h] = P.tiles * lane_chunks[h];
      lane_first_row[h] = h < halves ? P.plan[lane_expert[h]] : 0;
      items_through[h] = lane_items[h];
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xFFFFFFFFu, items_through[h], o);
        if (lane >= o) items_through[h] += v;
      }
    }
    const int first_half_items = __shfl_sync(0xFFFFFFFFu, items_through[0], 31);
    items_through[1] += first_half_items;
    const int total_items = __shfl_sync(0xFFFFFFFFu, items_through[1], 31);

    int item_count = 0;
    int stage_count = 0;
#pragma unroll 1
    for (;;) {
      int ticket = 0;
      if (lane == 0) ticket = atomicAdd(P.tickets, 1);
      ticket = __shfl_sync(0xFFFFFFFFu, ticket, 0);
      const int qs = item_count % kQueueDepth;
      if (item_count >= kQueueDepth) {
        mbar_wait(queue_empty + qs, static_cast<uint32_t>(((item_count / kQueueDepth) - 1) & 1));
      }
      if (ticket >= total_items) {
        if (lane == 0) {
          queue[qs * kQueueInts] = -1;
          mbar_arrive(queue_full + qs);
        }
        break;
      }
      const int h = ticket >= first_half_items ? 1 : 0;
      const int r = __popc(__ballot_sync(0xFFFFFFFFu, (h ? items_through[1] : items_through[0]) <= ticket));
      const int expert = __shfl_sync(0xFFFFFFFFu, h ? lane_expert[1] : lane_expert[0], r);
      const int expert_rows = __shfl_sync(0xFFFFFFFFu, h ? lane_rows[1] : lane_rows[0], r);
      const int chunks = __shfl_sync(0xFFFFFFFFu, h ? lane_chunks[1] : lane_chunks[0], r);
      const int chunk_rows = __shfl_sync(0xFFFFFFFFu, h ? lane_chunk_rows[1] : lane_chunk_rows[0], r);
      const int first_row = __shfl_sync(0xFFFFFFFFu, h ? lane_first_row[1] : lane_first_row[0], r);
      const int base = __shfl_sync(
          0xFFFFFFFFu, h ? items_through[1] - lane_items[1] : items_through[0] - lane_items[0], r);
      const int local = ticket - base;
      const int tile = local / chunks;
      const int chunk = local - tile * chunks;
      const int row0 = first_row + chunk * chunk_rows;
      const int rows = min(chunk_rows, expert_rows - chunk * chunk_rows);
      if (lane == 0) {
        queue[qs * kQueueInts + 0] = expert;
        queue[qs * kQueueInts + 1] = tile;
        queue[qs * kQueueInts + 2] = row0;
        queue[qs * kQueueInts + 3] = rows;
        mbar_arrive(queue_full + qs);
      }
      ++item_count;
#pragma unroll 1
      for (int st = 0; st < P.stages; ++st, ++stage_count) {
        const int ws = stage_count % kWeightSlots;
        if (stage_count >= kWeightSlots) {
          mbar_wait(weights_empty + ws, static_cast<uint32_t>(((stage_count / kWeightSlots) - 1) & 1));
        }
        if (lane == 0) {
          const uint32_t dst = to_shared(smem + Smem::kWeights + ws * kWeightStageBytes);
          mbar_arrive_expect_tx(weights_full + ws, kWeightStageBytes);
          tma_load_3d(dst, &maps.codes, 0, tile * (kItemRows / 16), (expert * P.stages + st) * kStageKTiles,
                      weights_full + ws);
          tma_load_3d(
              dst + kCodeStageBytes, &maps.scales, tile * kScaleRowBytes, st * kStageKTiles, expert, weights_full + ws);
        }
        __syncwarp();
      }
    }
  } else if (warp == 9) {
    if (lane < kMaxTokens / kRowAlign) prefetch_tensormap(&maps.act[lane]);
    int item_count = 0;
    int stage_count = 0;
#pragma unroll 1
    for (;;) {
      const int qs = item_count % kQueueDepth;
      mbar_wait(queue_full + qs, static_cast<uint32_t>((item_count / kQueueDepth) & 1));
      const int expert = queue[qs * kQueueInts + 0];
      const int row0 = queue[qs * kQueueInts + 2];
      const int rows = queue[qs * kQueueInts + 3];
      mbar_arrive(queue_empty + qs);
      ++item_count;
      if (expert < 0) break;
#pragma unroll 1
      for (int st = 0; st < P.stages; ++st, ++stage_count) {
        const int xs = stage_count % kActSlots;
        if (stage_count >= kActSlots) {
          mbar_wait(act_empty + xs, static_cast<uint32_t>(((stage_count / kActSlots) - 1) & 1));
        }
        if (lane == 0) {
          const uint32_t dst = to_shared(smem + xs * kActStageBytes);
          mbar_arrive_expect_tx(act_full + xs, static_cast<uint32_t>(kStageQuads * rows * kQuadK * 2));
#pragma unroll
          for (int q = 0; q < kStageQuads; ++q) {
            tma_load_2d(
                dst + static_cast<uint32_t>(q * kActBoxBytes),
                &maps.act[rows / kRowAlign - 1],
                (st * kStageQuads + q) * kQuadK,
                row0,
                act_full + xs);
          }
        }
        __syncwarp();
      }
    }
  } else {
    const Rings rings{smem, weights_full, weights_empty, act_full, act_empty};
    int item_count = 0;
    int stage_count = 0;
#pragma unroll 1
    for (;;) {
      const int qs = item_count % kQueueDepth;
      mbar_wait(queue_full + qs, static_cast<uint32_t>((item_count / kQueueDepth) & 1));
      const int expert = queue[qs * kQueueInts + 0];
      const int tile = queue[qs * kQueueInts + 1];
      const int row0 = queue[qs * kQueueInts + 2];
      const int rows = queue[qs * kQueueInts + 3];
      mbar_arrive(queue_empty + qs);
      ++item_count;
      if (expert < 0) break;
      if (rows <= 32) {
        run_item<32, kDown>(rings, stage_count, warp, lane, expert, tile, row0, rows, P);
      } else if (rows <= 64) {
        run_item<64, kDown>(rings, stage_count, warp, lane, expert, tile, row0, rows, P);
      } else if (rows <= 96) {
        run_item<96, kDown>(rings, stage_count, warp, lane, expert, tile, row0, rows, P);
      } else {
        run_item<128, kDown>(rings, stage_count, warp, lane, expert, tile, row0, rows, P);
      }
    }
  }
  __syncthreads();
}

// Copy each local route's input row to its sorted row, columns in quad order, and write
// the plan for the two GEMMs.
__global__ void __launch_bounds__(kGatherThreads) gather_kernel(const GatherParams P) {
  const int total_rows = *P.num_rows;
  if (blockIdx.x == 0 && threadIdx.x < kMaxLocalExperts) {
    const int blocks = total_rows / kRowAlign;
    const int expert = threadIdx.x;
    int bound[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      int lo = 0;
      int hi = blocks;
      while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (P.expert_ids[mid] < expert + i) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      bound[i] = lo;
    }
    P.plan[expert] = bound[0] * kRowAlign;
    P.plan[kMaxLocalExperts + expert] = (bound[1] - bound[0]) * kRowAlign;
    if (expert < kPlanInts - kPlanTickets) P.plan[kPlanTickets + expert] = 0;
  }
  const int row0 = blockIdx.x * kRowAlign;
  if (row0 >= total_rows) return;
  const int units = P.size_k / 8;
  for (int r = 0; r < kRowAlign; ++r) {
    const int route = P.sorted_ids[row0 + r];
    const bool live = route >= 0 && route < P.num_routes;
    const auto* src = reinterpret_cast<const uint4*>(P.x + static_cast<int64_t>(live ? route / P.top_k : 0) * P.size_k);
    auto* dst = reinterpret_cast<uint32_t*>(P.x_sorted + static_cast<int64_t>(row0 + r) * P.size_k);
    for (int u = threadIdx.x; u < units; u += kGatherThreads) {
      const uint4 v = live ? src[u] : make_uint4(0u, 0u, 0u, 0u);
      const int base = 32 * (u >> 3) + 4 * (u & 1) + ((u & 7) >> 1);
      dst[base] = v.x;
      dst[base + 8] = v.y;
      dst[base + 16] = v.z;
      dst[base + 24] = v.w;
    }
  }
}

}  // namespace device::fp4_wgmma

namespace host::fp4_wgmma {

inline CUtensorMap encode_tensor_map(
    CUtensorMapDataType type,
    uint32_t rank,
    const void* base,
    const cuuint64_t* dims,
    const cuuint64_t* strides,
    const cuuint32_t* box,
    CUtensorMapSwizzle swizzle) {
  CUtensorMap map{};
  const cuuint32_t element_strides[3] = {1, 1, 1};
  RuntimeDeviceCheck(cuTensorMapEncodeTiled(
      &map,
      type,
      rank,
      const_cast<void*>(base),
      dims,
      strides,
      box,
      element_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      swizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return map;
}

}  // namespace host::fp4_wgmma

// Sort the layer input by expert for `muse_spark_fp4_wgmma_gemm` and plan its work.
inline void muse_spark_fp4_wgmma_gather(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView sorted_ids,
    tvm::ffi::TensorView expert_ids,
    tvm::ffi::TensorView num_rows,
    tvm::ffi::TensorView x_sorted,
    tvm::ffi::TensorView plan,
    int64_t top_k) {
  using namespace host;
  namespace k = device::fp4_wgmma;

  SymbolicSize T = {"num_tokens"};
  SymbolicSize K = {"size_k"};
  SymbolicSize R = {"sorted_rows"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({T, K}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(x);
  TensorMatcher({R, K}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(x_sorted);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device_).verify(sorted_ids);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device_).verify(expert_ids);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device_).verify(num_rows);
  TensorMatcher({k::kPlanInts}).with_dtype<int32_t>().with_device(device_).verify(plan);

  const int64_t rows = R.unwrap();
  const int64_t num_routes = T.unwrap() * top_k;
  CHECK_HOST(top_k > 0 && num_routes <= INT32_MAX) << "muse_spark_fp4_wgmma: too many routes";
  CHECK_HOST(K.unwrap() % k::kQuadK == 0) << "size_k must be a multiple of " << k::kQuadK;
  CHECK_HOST(rows % k::kRowAlign == 0) << "sorted rows must be a multiple of " << k::kRowAlign;
  CHECK_HOST(sorted_ids.numel() >= rows && expert_ids.numel() * k::kRowAlign >= rows)
      << "the alignment outputs must cover every sorted row";
  CHECK_HOST(rows > 0) << "muse_spark_fp4_wgmma: no sorted rows";

  const auto params = k::GatherParams{
      .x = static_cast<const bf16_t*>(x.data_ptr()),
      .sorted_ids = static_cast<const int32_t*>(sorted_ids.data_ptr()),
      .expert_ids = static_cast<const int32_t*>(expert_ids.data_ptr()),
      .num_rows = static_cast<const int32_t*>(num_rows.data_ptr()),
      .x_sorted = static_cast<bf16_t*>(x_sorted.data_ptr()),
      .plan = static_cast<int32_t*>(plan.data_ptr()),
      .num_routes = static_cast<int32_t>(num_routes),
      .top_k = static_cast<int32_t>(top_k),
      .size_k = static_cast<int32_t>(K.unwrap()),
  };
  const auto blocks = static_cast<uint32_t>(rows / k::kRowAlign);
  LaunchKernel(blocks, k::kGatherThreads, device_.unwrap())(k::gather_kernel, params);
}

// Gate-up (kDown false) or down (kDown true) NVFP4 GEMM of the routed experts.
template <bool kDown>
inline void muse_spark_fp4_wgmma_gemm(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView b_q_weight,
    tvm::ffi::TensorView b_scales,
    tvm::ffi::TensorView global_scale,
    tvm::ffi::TensorView plan,
    tvm::ffi::TensorView sorted_ids,
    tvm::ffi::TensorView out,
    int64_t num_routes) {
  using namespace host;
  namespace k = device::fp4_wgmma;

  SymbolicSize R = {"sorted_rows"};
  SymbolicSize K = {"size_k"};
  SymbolicSize E = {"num_experts"};
  SymbolicSize KT = {"k_tiles"};
  SymbolicSize N = {"size_n"};
  SymbolicSize N2 = {"packed_n"};
  SymbolicSize OR = {"out_rows"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({R, K}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(x);
  TensorMatcher({E, KT, N2}).with_dtype<int32_t>().with_device(device_).ensure_alignment(16).verify(b_q_weight);
  TensorMatcher({E, KT, N})
      .with_dtype<fp8_e4m3_t, uint8_t, int8_t>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(b_scales);
  TensorMatcher({E}).with_dtype<bf16_t>().with_device(device_).verify(global_scale);
  TensorMatcher({k::kPlanInts}).with_dtype<int32_t>().with_device(device_).verify(plan);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device_).ensure_alignment(8).verify(sorted_ids);
  TensorMatcher({OR, N}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(4).verify(out);

  const int64_t rows = R.unwrap();
  const int64_t size_k = K.unwrap();
  const int64_t size_n = N.unwrap();
  const int64_t k_tiles = KT.unwrap();
  const int64_t experts = E.unwrap();
  CHECK_HOST(k_tiles * 16 == size_k && N2.unwrap() == 2 * size_n) << "weights are not Marlin-packed 4-bit codes";
  CHECK_HOST(size_k % (k::kStageQuads * k::kQuadK) == 0 && size_k >= 2 * k::kStageQuads * k::kQuadK)
      << "size_k must be a multiple of 256 and at least 512, got " << size_k;
  CHECK_HOST(size_n % ((kDown ? 1 : 2) * k::kItemRows) == 0) << "unsupported size_n " << size_n;
  CHECK_HOST(experts >= 1 && experts <= k::kMaxLocalExperts)
      << "between 1 and " << k::kMaxLocalExperts << " local experts, got " << experts;
  CHECK_HOST(rows >= k::kMaxTokens && rows % k::kRowAlign == 0) << "unsupported sorted row count " << rows;
  CHECK_HOST(sorted_ids.numel() >= rows) << "sorted_ids must cover every sorted row";
  CHECK_HOST(num_routes > 0 && num_routes <= INT32_MAX) << "invalid route count " << num_routes;
  CHECK_HOST(kDown ? OR.unwrap() >= num_routes : OR.unwrap() == rows) << "output rows do not match";

  k::TensorMaps maps{};
  {
    const cuuint64_t dims[2] = {static_cast<cuuint64_t>(size_k), static_cast<cuuint64_t>(rows)};
    const cuuint64_t strides[1] = {static_cast<cuuint64_t>(size_k) * 2};
    for (int i = 0; i < k::kMaxTokens / k::kRowAlign; ++i) {
      const cuuint32_t box[2] = {k::kQuadK, static_cast<cuuint32_t>(k::kRowAlign * (i + 1))};
      maps.act[i] = host::fp4_wgmma::encode_tensor_map(
          CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, CU_TENSOR_MAP_SWIZZLE_128B);
    }
  }
  {
    const cuuint64_t dims[3] = {
        32, static_cast<cuuint64_t>(size_n / 16), static_cast<cuuint64_t>(k_tiles * experts)};
    const cuuint64_t strides[2] = {128, static_cast<cuuint64_t>(8 * size_n)};
    const cuuint32_t box[3] = {32, k::kItemRows / 16, k::kStageKTiles};
    maps.codes = host::fp4_wgmma::encode_tensor_map(
        CU_TENSOR_MAP_DATA_TYPE_UINT32, 3, b_q_weight.data_ptr(), dims, strides, box, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  {
    const cuuint64_t dims[3] = {
        static_cast<cuuint64_t>(size_n), static_cast<cuuint64_t>(k_tiles), static_cast<cuuint64_t>(experts)};
    const cuuint64_t strides[2] = {
        static_cast<cuuint64_t>(size_n), static_cast<cuuint64_t>(size_n) * static_cast<cuuint64_t>(k_tiles)};
    const cuuint32_t box[3] = {k::kScaleRowBytes, k::kStageKTiles, 1};
    maps.scales = host::fp4_wgmma::encode_tensor_map(
        CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, b_scales.data_ptr(), dims, strides, box, CU_TENSOR_MAP_SWIZZLE_NONE);
  }

  const auto params = k::GemmParams{
      .global_scale = static_cast<const bf16_t*>(global_scale.data_ptr()),
      .plan = static_cast<const int32_t*>(plan.data_ptr()),
      .sorted_ids = static_cast<const int32_t*>(sorted_ids.data_ptr()),
      .out = static_cast<bf16_t*>(out.data_ptr()),
      .tickets = static_cast<int32_t*>(plan.data_ptr()) + k::kPlanTickets + (kDown ? 1 : 0),
      .num_routes = static_cast<int32_t>(num_routes),
      .tiles = static_cast<int32_t>(size_n / k::kItemRows),
      .stages = static_cast<int32_t>(size_k / (k::kStageQuads * k::kQuadK)),
      .out_cols = static_cast<int32_t>(size_n),
      .gate_rows = static_cast<int32_t>(size_n / 2),
      .experts = static_cast<int32_t>(experts),
  };
  const DLDevice device = device_.unwrap();
  constexpr auto kernel = k::gemm_kernel<kDown>;
  runtime::init_per_device(device, [=] { runtime::set_max_dynamic_smem(kernel, k::Smem::kBytes); });
  LaunchKernel(runtime::get_sm_count(device.device_id), k::kThreads, device, k::Smem::kBytes)(kernel, maps, params);
}

}  // namespace sglang
