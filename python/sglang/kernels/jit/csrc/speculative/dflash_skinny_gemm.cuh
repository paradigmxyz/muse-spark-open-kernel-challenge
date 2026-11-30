#pragma once

#include <sgl_kernel/tensor.h>

#include <cooperative_groups.h>
#include <cudaTypedefs.h>

namespace dflash_skinny_gemm {
namespace cg = cooperative_groups;
using sglang::bf16_t;
using sglang::bf16x2_t;

constexpr int kMaxSplits = 8;
constexpr int kSplitK = 64;
enum { kBoth, kWeightsOnly, kTokensOnly };
constexpr int kBoxBytes = kSplitK * 2;
constexpr int kMaxTaps = 4;

SGL_DEVICE uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

SGL_DEVICE void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count));
}
SGL_DEVICE void mbar_arrive_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
SGL_DEVICE void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred done;\n"
      "WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n"
      "@!done bra WAIT;\n"
      "}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}

SGL_DEVICE void tma_load_3d(uint32_t dst, const CUtensorMap* map, int k, int row, int plane, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], "
      "[%5];\n" ::"r"(dst),
      "l"(reinterpret_cast<uint64_t>(map)), "r"(k), "r"(row), "r"(plane), "r"(bar)
      : "memory");
}

SGL_DEVICE void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(dst),
      "l"(reinterpret_cast<uint64_t>(src)), "r"(bytes), "r"(bar)
      : "memory");
}

SGL_DEVICE void unpack_bf16x8(const uint4& raw, float* out) {
  const bf16x2_t* h = reinterpret_cast<const bf16x2_t*>(&raw);
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(h[i]);
    out[2 * i] = f.x;
    out[2 * i + 1] = f.y;
  }
}

SGL_DEVICE void tma_load_2d(uint32_t dst, const CUtensorMap* map, int k, int row, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::
          "r"(dst),
      "l"(reinterpret_cast<uint64_t>(map)), "r"(k), "r"(row), "r"(bar)
      : "memory");
}

SGL_DEVICE void ldmatrix_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

SGL_DEVICE void mma_bf16_f32(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

SGL_DEVICE uint64_t wgmma_desc_k_sw128(uint32_t addr) {
  uint64_t desc = 0;
  desc |= static_cast<uint64_t>((addr & 0x3FFFF) >> 4);
  desc |= 1ull << 16;
  desc |= (1024ull >> 4) << 32;
  desc |= 1ull << 62;
  return desc;
}

SGL_DEVICE void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
SGL_DEVICE void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
SGL_DEVICE void wgmma_wait_all() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }

SGL_DEVICE void fence_operand(float& r) { asm volatile("" : "+f"(r)::"memory"); }

SGL_DEVICE void wgmma_m64n32k16_bf16_f32(float* d, uint64_t desc_a, uint64_t desc_b) {
  asm volatile(
      "{\n"
      ".reg .pred accumulate;\n"
      "setp.ne.b32 accumulate, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, accumulate, 1, 1, 0, 0;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "l"(desc_a), "l"(desc_b), "r"(1));
}

struct Params {
  const bf16_t* x;
  const bf16_t* w;
  bf16_t* y;
  int m, n, k;
  int64_t ldx, ldw, ldy;
  const bf16_t* conv_base;
  bf16_t* conv_out;
  int64_t ld_base, ld_conv;
  int taps, groups, group_size, block_size;
  int conv_window;
  bool programmatic;
};

template <int kWarps, int kTokenFrags, int kBlockK>
struct StageLayout {
  static constexpr int kThreads = kWarps * 32;
  static constexpr int kBlockN = kWarps * 16;
  static constexpr int kTokens = kTokenFrags * 8;
  static constexpr int kBoxes = kBlockK / kSplitK;
  static constexpr int kWeightBoxBytes = kBlockN * kBoxBytes;
  static constexpr int kTokenBoxBytes = kTokens * kBoxBytes;
  static constexpr int kWeightBytes = kBoxes * kWeightBoxBytes;
  static constexpr int kTokenBytes = kBoxes * kTokenBoxBytes;
  static constexpr int kBytes = kWeightBytes + kTokenBytes;
  SGL_DEVICE static int offset(int rows, int row, int c) {
    return (c / 8) * rows * kBoxBytes + row * kBoxBytes + (((c % 8) ^ (row & 7)) * 16);
  }
};

template <typename L, int kStages>
__host__ __device__ constexpr int pipe_bytes() {
  constexpr int pipe = kStages * L::kBytes;
  constexpr int red = L::kTokens * L::kBlockN * 4;
  return pipe > red ? pipe : red;
}

template <typename L>
__host__ __device__ constexpr int conv_bytes(int window, int taps) {
  return window / kSplitK * L::kTokenBoxBytes + taps * window * 2;
}

template <typename L, int kStages>
__host__ __device__ constexpr int smem_bytes(int window, int taps) {
  return 1024 + pipe_bytes<L, kStages>() + conv_bytes<L>(window, taps) + (kStages + 1) * 8;
}

template <typename L>
SGL_DEVICE void conv_prepare_epilogue(const Params& p, cg::cluster_group& cluster, float* red, const uint8_t* conv_x,
    const uint8_t* conv_b, uint32_t conv_bar, int g0, int groups_per_tile, int split, int splits) {
  const int items = p.m * groups_per_tile;
  const int i_begin = split * items / splits;
  const int i_end = (split + 1) * items / splits;
  const int window = groups_per_tile * p.group_size;
  mbar_wait(conv_bar, 0);
  for (int item = i_begin + threadIdx.x; item < i_end; item += L::kThreads) {
    const int tok = item / groups_per_tile;
    const int gi = item % groups_per_tile;
    float part[kMaxTaps][kMaxSplits];
    for (int tap = 0; tap < kMaxTaps; ++tap) {
      for (int s = 0; s < kMaxSplits; ++s) {
        if (tap < p.taps && s < splits) {
          part[tap][s] = *cluster.map_shared_rank(red + tok * L::kBlockN + tap * groups_per_tile + gi, s);
        }
      }
    }
    float coef[kMaxTaps];
    for (int tap = 0; tap < kMaxTaps; ++tap) {
      if (tap >= p.taps) break;
      float sum = part[tap][0];
      for (int s = 1; s < kMaxSplits; ++s) {
        if (s < splits) sum += part[tap][s];
      }
      const bf16_t rounded = __float2bfloat16_rn(sum);
      p.y[(int64_t)tok * p.ldy + tap * p.groups + g0 + gi] = rounded;
      coef[tap] = __bfloat162float(rounded);
    }
    const int pos = tok % p.block_size;
    for (int col = gi * p.group_size; col < (gi + 1) * p.group_size; col += 8) {
      float x[kMaxTaps][8], c[kMaxTaps][8];
      for (int tap = 0; tap < kMaxTaps; ++tap) {
        if (tap >= p.taps) break;
        uint4 x_raw = make_uint4(0, 0, 0, 0);
        if (pos >= tap) {
          const int row = tok - tap;
          x_raw = *reinterpret_cast<const uint4*>(conv_x + col / kSplitK * L::kTokenBoxBytes + row * kBoxBytes +
              (((col % kSplitK / 8) ^ (row & 7)) * 16));
        }
        unpack_bf16x8(x_raw, x[tap]);
        unpack_bf16x8(*reinterpret_cast<const uint4*>(conv_b + (tap * window + col) * 2), c[tap]);
        for (int v = 0; v < 8; ++v) c[tap][v] = __fadd_rn(c[tap][v], coef[tap]);
      }
      float out[8];
      for (int v = 0; v < 8; ++v) {
        out[v] = __fmaf_rn(c[0][v], x[0][v], __fmul_rn(c[1][v], x[1][v]));
      }
      for (int tap = 2; tap < kMaxTaps; ++tap) {
        if (tap >= p.taps) break;
        for (int v = 0; v < 8; ++v) out[v] = __fmaf_rn(c[tap][v], x[tap][v], out[v]);
      }
      uint4 packed;
      bf16x2_t* h = reinterpret_cast<bf16x2_t*>(&packed);
      for (int i = 0; i < 4; ++i) h[i] = __floats2bfloat162_rn(out[2 * i], out[2 * i + 1]);
      *reinterpret_cast<uint4*>(p.conv_out + (int64_t)tok * p.ld_conv + g0 * p.group_size + col) = packed;
    }
  }
}

template <int kWarps, int kTokenFrags, int kBlockK, int kStages, bool kWgmma, bool kConv>
__global__ void __launch_bounds__(kWarps * 32) skinny_gemm_kernel(const Params p,
    const __grid_constant__ CUtensorMap w_map, const __grid_constant__ CUtensorMap x_map) {
  using L = StageLayout<kWarps, kTokenFrags, kBlockK>;
  constexpr int kThreads = L::kThreads;
  constexpr int kBlockN = L::kBlockN;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - (smem_addr(smem_raw) & 1023)) & 1023);

  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int splits = gridDim.y;
  const int groups_per_tile = kConv ? kBlockN / p.taps : kBlockN;
  const int tiles_per_side = kConv ? p.groups / groups_per_tile : 0;
  const int side = kConv ? blockIdx.x / tiles_per_side : 0;
  const int g0 = kConv ? blockIdx.x % tiles_per_side * groups_per_tile : 0;
  const bool conv_tile = kConv && side == 0;
  const int n0 = kConv ? 0 : blockIdx.x * kBlockN;
  auto out_col = [&](int row) {
    return kConv ? (side * p.taps + row / groups_per_tile) * p.groups + g0 + row % groups_per_tile : n0 + row;
  };
  const int split = blockIdx.y;
  const int blocks = p.k / kSplitK;
  const int chunk = (blocks + splits - 1) / splits;
  const int b_begin = min(blocks, split * chunk);
  const int b_end = min(blocks, b_begin + chunk);
  const int num_iters = (b_end - b_begin + L::kBoxes - 1) / L::kBoxes;

  constexpr int kPipeBytes = pipe_bytes<L, kStages>();
  const int window = kConv ? p.conv_window : 0;
  uint8_t* conv_x = smem + kPipeBytes;
  uint8_t* conv_b = conv_x + window / kSplitK * L::kTokenBoxBytes;
  const uint32_t bars = smem_addr(smem + kPipeBytes + conv_bytes<L>(window, kConv ? p.taps : 0));
  const uint32_t conv_bar = bars + kStages * 8;
  if (threadIdx.x == 0) {
    for (int s = 0; s <= kStages; ++s) mbar_init(bars + s * 8, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(&w_map)) : "memory");
    asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(&x_map)) : "memory");
  }
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  __syncthreads();

  auto load_stage = [&](int slot, int i, int part = kBoth) {
    if (threadIdx.x != 0) return;
    const uint32_t base = smem_addr(smem + slot * L::kBytes);
    const int b0 = b_begin + i * L::kBoxes;
    const int boxes = min(L::kBoxes, b_end - b0);
    const uint32_t bar = bars + slot * 8;
    if (part != kTokensOnly) mbar_arrive_expect_tx(bar, boxes * (L::kWeightBoxBytes + L::kTokenBoxBytes));
    for (int b = 0; b < boxes; ++b) {
      const int k = (b0 + b) * kSplitK;
      if (part != kTokensOnly) {
        if constexpr (kConv) {
          tma_load_3d(base + b * L::kWeightBoxBytes, &w_map, k, g0, side * p.taps, bar);
        } else {
          tma_load_2d(base + b * L::kWeightBoxBytes, &w_map, k, n0, bar);
        }
      }
      if (part != kWeightsOnly) tma_load_2d(base + L::kWeightBytes + b * L::kTokenBoxBytes, &x_map, k, 0, bar);
    }
  };

  if (p.programmatic) {
    for (int s = 0; s < kStages - 1 && s < num_iters; ++s) load_stage(s, s, kWeightsOnly);
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
  }
  for (int s = 0; s < kStages - 1 && s < num_iters; ++s) load_stage(s, s, p.programmatic ? kTokensOnly : kBoth);
  if (threadIdx.x == 0) {
    if (conv_tile) {
      const int c0 = g0 * p.group_size;
      const int boxes = window / kSplitK;
      mbar_arrive_expect_tx(conv_bar, boxes * L::kTokenBoxBytes + p.taps * window * 2);
      for (int b = 0; b < boxes; ++b) {
        tma_load_2d(smem_addr(conv_x + b * L::kTokenBoxBytes), &x_map, c0 + b * kSplitK, 0, conv_bar);
      }
      for (int tap = 0; tap < p.taps; ++tap) {
        bulk_load(smem_addr(conv_b + tap * window * 2), p.conv_base + tap * p.ld_base + c0, window * 2, conv_bar);
      }
    }
  }
  __syncthreads();

  float acc[kTokenFrags][4];
  for (int j = 0; j < kTokenFrags; ++j) {
    for (int q = 0; q < 4; ++q) acc[j][q] = 0.f;
  }

  for (int i = 0; i < num_iters; ++i) {
    mbar_wait(bars + (i % kStages) * 8, (i / kStages) & 1);
    __syncthreads();
    const int next = i + kStages - 1;
    if (next < num_iters) load_stage(next % kStages, next);

    const uint32_t w_base = smem_addr(smem + (i % kStages) * L::kBytes);
    const uint32_t x_base = w_base + L::kWeightBytes;
    const int b0 = b_begin + i * L::kBoxes;
    if constexpr (kWgmma) {
      const auto fence_acc = [&] {
        for (int j = 0; j < kTokenFrags; ++j) {
          for (int q = 0; q < 4; ++q) fence_operand(acc[j][q]);
        }
      };
      fence_acc();
      wgmma_fence();
#pragma unroll
      for (int b = 0; b < L::kBoxes; ++b) {
        if (b0 + b >= b_end) break;
        for (int kk = 0; kk < kSplitK / 16; ++kk) {
          const uint64_t desc_a = wgmma_desc_k_sw128(w_base + b * L::kWeightBoxBytes + kk * 32);
          for (int t = 0; t < kTokenFrags / 4; ++t) {
            const uint64_t desc_b = wgmma_desc_k_sw128(x_base + b * L::kTokenBoxBytes + t * 32 * kBoxBytes + kk * 32);
            wgmma_m64n32k16_bf16_f32(&acc[t * 4][0], desc_a, desc_b);
          }
        }
      }
      wgmma_commit();
      wgmma_wait_all();
      fence_acc();
    } else {
#pragma unroll
    for (int k2 = 0; k2 < kBlockK / 32; ++k2) {
      if (b0 + k2 * 32 / kSplitK >= b_end) break;
      uint32_t a[2][4];
      for (int h = 0; h < 2; ++h) {
        const int row = warp * 16 + (lane & 15);
        const int c = (k2 * 2 + h) * 2 + (lane >> 4);
        ldmatrix_x4(w_base + L::offset(kBlockN, row, c), a[h][0], a[h][1], a[h][2], a[h][3]);
      }
      for (int j = 0; j < kTokenFrags; ++j) {
        const int row = j * 8 + (lane & 7);
        const int c = k2 * 4 + (lane >> 3);
        uint32_t b[4];
        ldmatrix_x4(x_base + L::offset(L::kTokens, row, c), b[0], b[1], b[2], b[3]);
        mma_bf16_f32(acc[j], a[0], b[0], b[1]);
        mma_bf16_f32(acc[j], a[1], b[2], b[3]);
      }
    }
    }
  }
  __syncthreads();

  float* red = reinterpret_cast<float*>(smem);
  const int g = lane / 4;
  const int t2 = (lane % 4) * 2;
  for (int j = 0; j < kTokenFrags; ++j) {
    const int row = warp * 16 + g;
    const int tok = j * 8 + t2;
    red[tok * kBlockN + row] = acc[j][0];
    red[(tok + 1) * kBlockN + row] = acc[j][1];
    red[tok * kBlockN + row + 8] = acc[j][2];
    red[(tok + 1) * kBlockN + row + 8] = acc[j][3];
  }

  cg::cluster_group cluster = cg::this_cluster();
  cluster.sync();
  if (conv_tile) {
    conv_prepare_epilogue<L>(p, cluster, red, conv_x, conv_b, conv_bar, g0, groups_per_tile, split, splits);
    cluster.sync();
    return;
  }
  constexpr int kGroups = L::kTokens * kBlockN / 4;
  const int g_begin = split * kGroups / splits;
  const int g_end = (split + 1) * kGroups / splits;
  for (int grp = g_begin + threadIdx.x; grp < g_end; grp += kThreads) {
    const int tok = grp * 4 / kBlockN;
    const int row = grp * 4 % kBlockN;
    if (tok >= p.m) continue;
    float4 part[kMaxSplits];
    for (int s = 0; s < kMaxSplits; ++s) {
      if (s < splits) part[s] = *reinterpret_cast<const float4*>(cluster.map_shared_rank(red + grp * 4, s));
    }
    float4 sum = part[0];
    for (int s = 1; s < kMaxSplits; ++s) {
      if (s < splits) {
        sum.x += part[s].x;
        sum.y += part[s].y;
        sum.z += part[s].z;
        sum.w += part[s].w;
      }
    }
    const bf16x2_t lo = __floats2bfloat162_rn(sum.x, sum.y);
    const bf16x2_t hi = __floats2bfloat162_rn(sum.z, sum.w);
    uint2 packed;
    packed.x = *reinterpret_cast<const uint32_t*>(&lo);
    packed.y = *reinterpret_cast<const uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(p.y + (int64_t)tok * p.ldy + out_col(row)) = packed;
  }
  cluster.sync();
}

using EncodeTiledFn = PFN_cuTensorMapEncodeTiled_v12000;

inline EncodeTiledFn encode_tiled_fn() {
  void* fn = nullptr;
  cudaDriverEntryPointQueryResult query;
  if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &query) != cudaSuccess)
    return nullptr;
  return query == cudaDriverEntryPointSuccess ? reinterpret_cast<EncodeTiledFn>(fn) : nullptr;
}

inline bool encode_map(EncodeTiledFn encode, CUtensorMap* map, const void* ptr, int rows, int cols, int64_t ld,
    int box_rows) {
  const cuuint64_t dims[2] = {static_cast<cuuint64_t>(cols), static_cast<cuuint64_t>(rows)};
  const cuuint64_t strides[1] = {static_cast<cuuint64_t>(ld) * 2};
  const cuuint32_t box[2] = {static_cast<cuuint32_t>(kSplitK), static_cast<cuuint32_t>(box_rows)};
  const cuuint32_t element_strides[2] = {1, 1};
  return encode(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, element_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

inline bool encode_conv_weight_map(EncodeTiledFn encode, CUtensorMap* map, const Params& p, int groups_per_tile) {
  const cuuint64_t dims[3] = {static_cast<cuuint64_t>(p.k), static_cast<cuuint64_t>(p.groups),
      static_cast<cuuint64_t>(2 * p.taps)};
  const cuuint64_t strides[2] = {static_cast<cuuint64_t>(p.ldw) * 2, static_cast<cuuint64_t>(p.ldw) * 2 * p.groups};
  const cuuint32_t box[3] = {static_cast<cuuint32_t>(kSplitK), static_cast<cuuint32_t>(groups_per_tile),
      static_cast<cuuint32_t>(p.taps)};
  const cuuint32_t element_strides[3] = {1, 1, 1};
  return encode(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<bf16_t*>(p.w), dims, strides, box,
      element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

template <int kWarps, int kTokenFrags, int kBlockK, int kStages, bool kWgmma = false, bool kConv = false>
inline cudaError_t launch(const Params& params, int splits, cudaStream_t stream, bool programmatic = false) {
  Params p = params;
  p.programmatic = programmatic;
  using L = StageLayout<kWarps, kTokenFrags, kBlockK>;
  const int bytes = smem_bytes<L, kStages>(kConv ? p.conv_window : 0, kConv ? p.taps : 0);
  auto kernel = skinny_gemm_kernel<kWarps, kTokenFrags, kBlockK, kStages, kWgmma, kConv>;
  const EncodeTiledFn encode = encode_tiled_fn();
  CUtensorMap w_map, x_map;
  if (encode == nullptr) return cudaErrorInvalidValue;
  const bool w_ok = kConv ? encode_conv_weight_map(encode, &w_map, p, L::kBlockN / p.taps)
                          : encode_map(encode, &w_map, p.w, p.n, p.k, p.ldw, L::kBlockN);
  if (!w_ok || !encode_map(encode, &x_map, p.x, p.m, p.k, p.ldx, L::kTokens)) {
    return cudaErrorInvalidValue;
  }
  const cudaError_t attr_status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (attr_status != cudaSuccess) return attr_status;
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(p.n / L::kBlockN, splits, 1);
  config.blockDim = dim3(kWarps * 32, 1, 1);
  config.dynamicSmemBytes = bytes;
  config.stream = stream;
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim = {1, static_cast<unsigned>(splits), 1};
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attr;
  config.numAttrs = programmatic ? 2 : 1;
  return cudaLaunchKernelEx(&config, kernel, p, w_map, x_map);
}

}

namespace sglang {
using tvm::ffi::TensorView;
namespace dflash_detail {
#define DFLASH_SKINNY_GEMM_CONFIGS(X) \
  X(1, 1, 256, 6) \
  X(2, 1, 256, 4) \
  X(4, 1, 256, 3) \
  X(1, 2, 256, 6) \
  X(2, 2, 256, 4) \
  X(4, 2, 256, 2)

inline dflash_skinny_gemm::Params gemm_params(const TensorView& x, const TensorView& w, const TensorView& y) {
  dflash_skinny_gemm::Params params = {};
  params.x = static_cast<const bf16_t*>(x.data_ptr());
  params.w = static_cast<const bf16_t*>(w.data_ptr());
  params.y = static_cast<bf16_t*>(y.data_ptr());
  params.m = static_cast<int>(x.size(0));
  params.n = static_cast<int>(w.size(0));
  params.k = static_cast<int>(x.size(1));
  params.ldx = x.stride(0);
  params.ldw = w.stride(0);
  params.ldy = y.stride(0);
  return params;
}

template <bool kConv>
inline void launch_config(const dflash_skinny_gemm::Params& params, const TensorView& x, int64_t warps,
    int64_t token_frags, int64_t block_k, int64_t stages, int64_t splits, bool programmatic) {
  using namespace host;
  const DLDevice dev = x.device();
  const auto stream = LaunchKernel::resolve_device(dev);
  cudaError_t status = cudaErrorInvalidConfiguration;
  if (!kConv && warps == 4 && token_frags == 4 && block_k == 128 && stages == 8) {
    status = dflash_skinny_gemm::launch<4, 4, 128, 8, true>(params, static_cast<int>(splits), stream, programmatic);
  } else
#define DFLASH_SKINNY_GEMM_DISPATCH(W, F, BK, S) \
  if (warps == W && token_frags == F && block_k == BK && stages == S) { \
    status = dflash_skinny_gemm::launch<W, F, BK, S, false, kConv>(params, static_cast<int>(splits), stream, \
        programmatic); \
  } else
  DFLASH_SKINNY_GEMM_CONFIGS(DFLASH_SKINNY_GEMM_DISPATCH) {
    RuntimeCheck(false, "dflash_skinny_gemm: configuration not instantiated");
  }
#undef DFLASH_SKINNY_GEMM_DISPATCH
  RuntimeCheck(status == cudaSuccess, "dflash_skinny_gemm: launch failed: ", cudaGetErrorString(status));
}

}

inline void dflash_skinny_gemm(TensorView x, TensorView w, TensorView y,
    int64_t warps, int64_t token_frags, int64_t block_k, int64_t stages, int64_t splits, bool programmatic) {
  const auto params = dflash_detail::gemm_params(x, w, y);
  dflash_detail::launch_config<false>(params, x, warps, token_frags, block_k, stages, splits, programmatic);
}

inline void dflash_skinny_gemm_conv_prepare(TensorView x, TensorView w, TensorView y, TensorView base,
    TensorView conv_out, int64_t block_size, int64_t warps, int64_t token_frags, int64_t block_k, int64_t stages,
    int64_t splits, bool programmatic) {
  auto params = dflash_detail::gemm_params(x, w, y);
  const int64_t taps = base.size(0), k = x.size(1), groups = w.size(0) / (2 * taps);
  const int64_t groups_per_tile = 16 * warps / taps, group_size = k / groups;
  params.conv_base = static_cast<const bf16_t*>(base.data_ptr());
  params.conv_out = static_cast<bf16_t*>(conv_out.data_ptr());
  params.ld_base = base.stride(0);
  params.ld_conv = conv_out.stride(0);
  params.taps = static_cast<int>(taps);
  params.groups = static_cast<int>(groups);
  params.group_size = static_cast<int>(group_size);
  params.block_size = static_cast<int>(block_size);
  params.conv_window = static_cast<int>(groups_per_tile * group_size);
  dflash_detail::launch_config<true>(params, x, warps, token_frags, block_k, stages, splits, programmatic);
}

}
