// MuseSpark MoE router logits and top-k routing from the split-BF16 gate (sm_90). logits[T, E] = x @ (hi + lo)^T,
// hi / lo the BF16 split of the FP32 gate w[E, K] as MuseSpark1xRouter._build_split2 makes it, done on chip from w.
// Both products on BF16 mma.sync into one FP32 accumulator: the two cuBLAS GEMMs' arithmetic above
// ROUTER_GEMM_MAX_TOKENS; only the FP32 summation order differs. Launch 1 writes FP32 partials[slice, T, E] per
// (kBM, kBN, kKSlice) tile; launch 2 (PDL), a warp a token, sums them in slice order and routes with route_row.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <cuda_bf16.h>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cstdint>
#include <type_traits>

#include "routing.cuh"

namespace sglang {

namespace muse_spark {

struct RouterSplitGemmParams {
  const bf16_t* __restrict__ x;  // [T, K], row stride x_stride
  const float* __restrict__ w;   // [E, K]
  float* __restrict__ partials;  // [kSplits, T, E]
  int64_t x_stride;
  int64_t hidden;
  int32_t num_tokens;
  int32_t num_experts;
};

/// \brief Split GEMM tile: kBM x kBN outputs over kKSlice of K per CTA, kWM x kWN x kWK warps (kWK warps split
/// each 64-wide K chunk, summed in shared memory in warp order), kStages cp.async stages of 64 K.
template <int kBM_, int kBN_, int kKSlice_, int kWM_, int kWN_, int kWK_, int kStages_>
struct SplitGemmTrait {
  static constexpr int kBM = kBM_;
  static constexpr int kBN = kBN_;
  static constexpr int kKSlice = kKSlice_;
  static constexpr int kWM = kWM_;
  static constexpr int kWN = kWN_;
  static constexpr int kWK = kWK_;
  static constexpr int kStages = kStages_;
  static constexpr int kKC = 64;
  static constexpr int kChunks = kKSlice / kKC;
  static constexpr int kThreads = kWM * kWN * kWK * 32;
  static constexpr int kWarpM = kBM / kWM;
  static constexpr int kWarpN = kBN / kWN;
  static constexpr int kMT = kWarpM / 16;
  static constexpr int kNT = kWarpN / 8;
  static constexpr int kXBytes = kBM * kKC * 2;
  static constexpr int kW32Bytes = kBN * kKC * 4;
  static constexpr int kHalfBytes = kBN * kKC * 2;
  static constexpr int kStageBytes = kXBytes + kW32Bytes;
  static constexpr int kPipeBytes = kStages * kStageBytes;
  static constexpr int kRedBytes = (kWK - 1) * kBM * kBN * 4;
  static constexpr int kSmemBytes = (kPipeBytes > kRedBytes ? kPipeBytes : kRedBytes) + 2 * kHalfBytes;

  static_assert(kKSlice % kKC == 0 && kStages >= 2);
  static_assert(kBM % (16 * kWM) == 0 && kBN % (16 * kWN) == 0);
  static_assert((kKC / 16) % kWK == 0);
  static_assert(kSmemBytes <= 227 * 1024);
};

/// \brief Byte offset of 16-byte chunk `chunk` of row `row` in 128-byte rows, XOR-swizzled across 8 rows.
SGL_DEVICE uint32_t swizzle128(const uint32_t row, const uint32_t chunk) {
  return row * 128 + (((chunk ^ row) & 7u) << 4);
}

/// \brief bf16x2 bits of (a, b), each rounded to nearest even as torch's ``.to(torch.bfloat16)``.
SGL_DEVICE uint32_t pack_bf16x2_rn(const float a, const float b) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  uint32_t bits;
  __builtin_memcpy(&bits, &v, sizeof(bits));
  return bits;
}

SGL_DEVICE void cp_async_16(const uint32_t dst, const void* src, const uint32_t src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}

SGL_DEVICE void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int kPending>
SGL_DEVICE void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending) : "memory");
}

SGL_DEVICE void ldmatrix_x4(uint32_t (&r)[4], const uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

SGL_DEVICE void mma_bf16_16816(float (&d)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <typename G, bool kUsePDL>
__global__ void __launch_bounds__(G::kThreads, 1)
    router_split_gemm_kernel(const RouterSplitGemmParams __grid_constant__ p) {
  using namespace device;
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wk = warp % G::kWK;
  const int wn = (warp / G::kWK) % G::kWN;
  const int wm = warp / (G::kWK * G::kWN);
  const int n0 = static_cast<int>(blockIdx.x) * G::kBN;
  const int m0 = static_cast<int>(blockIdx.y) * G::kBM;
  const int slice = static_cast<int>(blockIdx.z);
  const int64_t k_begin = static_cast<int64_t>(slice) * G::kKSlice;
  const int T = p.num_tokens;
  const int64_t E = p.num_experts;

  // The route kernel only waits; let it get resident while this grid streams.
  PDLTriggerSecondary<kUsePDL>();

  const uint32_t half_base = smem_base + (G::kPipeBytes > G::kRedBytes ? G::kPipeBytes : G::kRedBytes);
  const uint32_t hs = half_base;
  const uint32_t ls = half_base + G::kHalfBytes;

  // w pieces are 16 B (4 K) of one expert row; a thread converts exactly the pieces it copied.
  constexpr int kRowPieces = G::kKC / 4;
  auto load_chunk = [&](const int chunk, const int stage) {
    const uint32_t xs = smem_base + stage * G::kStageBytes;
    const uint32_t ws = xs + G::kXBytes;
    const int64_t k0 = k_begin + chunk * G::kKC;
#pragma unroll
    for (int i = tid; i < G::kBM * 8; i += G::kThreads) {
      const int r = i >> 3;
      const int c = i & 7;
      const int t = m0 + r;
      // Rows past T are zero-filled (src-size 0); the address stays in bounds.
      const bf16_t* src = p.x + (t < T ? static_cast<int64_t>(t) * p.x_stride + k0 + c * 8 : 0);
      cp_async_16(xs + swizzle128(r, c), src, t < T ? 16u : 0u);
    }
#pragma unroll
    for (int i = tid; i < G::kBN * kRowPieces; i += G::kThreads) {
      const int r = i / kRowPieces;
      const int c = i % kRowPieces;
      cp_async_16(ws + i * 16, p.w + (n0 + r) * p.hidden + k0 + c * 4, 16u);
    }
  };

  // The split of MuseSpark1xRouter._build_split2: hi = bf16(w), lo = bf16(w - float(hi)); w - hi is exact.
  auto split_chunk = [&](const int stage) {
    const uint32_t ws = smem_base + stage * G::kStageBytes + G::kXBytes;
#pragma unroll
    for (int i = tid; i < G::kBN * kRowPieces; i += G::kThreads) {
      const int r = i / kRowPieces;
      const int c = i % kRowPieces;
      float4 v;
      asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                   : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                   : "r"(ws + i * 16));
      const __nv_bfloat162 h01 = __floats2bfloat162_rn(v.x, v.y);
      const __nv_bfloat162 h23 = __floats2bfloat162_rn(v.z, v.w);
      const float2 f01 = __bfloat1622float2(h01);
      const float2 f23 = __bfloat1622float2(h23);
      uint32_t hb0, hb1;
      __builtin_memcpy(&hb0, &h01, 4);
      __builtin_memcpy(&hb1, &h23, 4);
      const uint32_t lb0 = pack_bf16x2_rn(v.x - f01.x, v.y - f01.y);
      const uint32_t lb1 = pack_bf16x2_rn(v.z - f23.x, v.w - f23.y);
      const uint32_t off = swizzle128(r, c >> 1) + (c & 1) * 8;
      asm volatile("st.shared.v2.b32 [%0], {%1, %2};\n" ::"r"(hs + off), "r"(hb0), "r"(hb1));
      asm volatile("st.shared.v2.b32 [%0], {%1, %2};\n" ::"r"(ls + off), "r"(lb0), "r"(lb1));
    }
  };

  float acc[G::kMT][G::kNT][4];
#pragma unroll
  for (int mt = 0; mt < G::kMT; ++mt)
#pragma unroll
    for (int nt = 0; nt < G::kNT; ++nt)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        acc[mt][nt][j] = 0.0f;

#pragma unroll
  for (int s = 0; s < G::kStages - 1; ++s) {
    if (s < G::kChunks) load_chunk(s, s);
    cp_async_commit();
  }

#pragma unroll 1
  for (int c = 0; c < G::kChunks; ++c) {
    cp_async_wait<G::kStages - 2>();
    __syncthreads();
    const int next = c + G::kStages - 1;
    if (next < G::kChunks) load_chunk(next, next % G::kStages);
    cp_async_commit();
    split_chunk(c % G::kStages);
    __syncthreads();

    const uint32_t xs = smem_base + (c % G::kStages) * G::kStageBytes;
#pragma unroll
    for (int kk = 0; kk < G::kKC / 16; ++kk) {
      if (kk % G::kWK != wk) continue;
      uint32_t a[G::kMT][4];
#pragma unroll
      for (int mt = 0; mt < G::kMT; ++mt) {
        const uint32_t row = wm * G::kWarpM + mt * 16 + (lane & 15);
        ldmatrix_x4(a[mt], xs + swizzle128(row, kk * 2 + (lane >> 4)));
      }
      uint32_t bh[G::kNT][2];
      uint32_t bl[G::kNT][2];
#pragma unroll
      for (int np = 0; np < G::kNT / 2; ++np) {
        // Matrices: (n 0-7, k 0-7), (n 0-7, k 8-15), (n 8-15, k 0-7), (n 8-15, k 8-15) = b0 / b1 of two n8 tiles.
        const uint32_t n = wn * G::kWarpN + np * 16 + (lane & 7) + ((lane >> 4) << 3);
        const uint32_t off = swizzle128(n, kk * 2 + ((lane >> 3) & 1));
        uint32_t r[4];
        ldmatrix_x4(r, hs + off);
        bh[2 * np][0] = r[0];
        bh[2 * np][1] = r[1];
        bh[2 * np + 1][0] = r[2];
        bh[2 * np + 1][1] = r[3];
        ldmatrix_x4(r, ls + off);
        bl[2 * np][0] = r[0];
        bl[2 * np][1] = r[1];
        bl[2 * np + 1][0] = r[2];
        bl[2 * np + 1][1] = r[3];
      }
#pragma unroll
      for (int mt = 0; mt < G::kMT; ++mt)
#pragma unroll
        for (int nt = 0; nt < G::kNT; ++nt) {
          mma_bf16_16816(acc[mt][nt], a[mt], bh[nt][0], bh[nt][1]);
          mma_bf16_16816(acc[mt][nt], a[mt], bl[nt][0], bl[nt][1]);
        }
    }
  }

  const int g = lane >> 2;
  const int q = lane & 3;
  if constexpr (G::kWK > 1) {
    cp_async_wait<0>();
    __syncthreads();
    float* red = reinterpret_cast<float*>(smem);
    if (wk > 0) {
#pragma unroll
      for (int mt = 0; mt < G::kMT; ++mt)
#pragma unroll
        for (int nt = 0; nt < G::kNT; ++nt)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int r = wm * G::kWarpM + mt * 16 + g + h * 8;
            const int col = wn * G::kWarpN + nt * 8 + 2 * q;
            *reinterpret_cast<float2*>(red + ((wk - 1) * G::kBM + r) * G::kBN + col) =
                make_float2(acc[mt][nt][2 * h], acc[mt][nt][2 * h + 1]);
          }
    }
    __syncthreads();
    if (wk > 0) return;
#pragma unroll
    for (int w = 1; w < G::kWK; ++w)
#pragma unroll
      for (int mt = 0; mt < G::kMT; ++mt)
#pragma unroll
        for (int nt = 0; nt < G::kNT; ++nt)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int r = wm * G::kWarpM + mt * 16 + g + h * 8;
            const int col = wn * G::kWarpN + nt * 8 + 2 * q;
            const float2 o = *reinterpret_cast<const float2*>(red + ((w - 1) * G::kBM + r) * G::kBN + col);
            acc[mt][nt][2 * h] += o.x;
            acc[mt][nt][2 * h + 1] += o.y;
          }
  }

  float* out = p.partials + static_cast<int64_t>(slice) * T * E;
#pragma unroll
  for (int mt = 0; mt < G::kMT; ++mt)
#pragma unroll
    for (int nt = 0; nt < G::kNT; ++nt)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int t = m0 + wm * G::kWarpM + mt * 16 + g + h * 8;
        const int col = n0 + wn * G::kWarpN + nt * 8 + 2 * q;
        if (t < T) {
          *reinterpret_cast<float2*>(out + static_cast<int64_t>(t) * E + col) =
              make_float2(acc[mt][nt][2 * h], acc[mt][nt][2 * h + 1]);
        }
      }
}

/// \brief Small-T split GEMM: each warp owns kKSlice / kWarps of the CTA's K and the whole tile; the warps' tiles
/// are summed once, in fixed order. Weights split once, in registers, from the FP32 row in shared memory.
template <int kBM_, int kBN_, int kKSlice_, int kWarps_>
struct PrivateGemmTrait {
  static constexpr int kBM = kBM_;
  static constexpr int kBN = kBN_;
  static constexpr int kKSlice = kKSlice_;
  static constexpr int kWarps = kWarps_;
  static constexpr int kThreads = kWarps * 32;
  static constexpr int kKC = 64;
  static constexpr int kChunks = kKSlice / kWarps / kKC;  // per warp
  static constexpr int kMT = kBM / 16;
  static constexpr int kNT = kBN / 8;
  static constexpr int kXBytes = kBM * kKC * 2;
  static constexpr int kWBytes = kBN * kKC * 4;
  static constexpr int kWarpBytes = kChunks * (kXBytes + kWBytes);
  static constexpr int kRedOffset = kWarps * kWarpBytes;
  static constexpr int kSmemBytes = kRedOffset + (kWarps - 1) * kBM * kBN * 4;

  static_assert(kChunks >= 1 && kKSlice == kChunks * kWarps * kKC);
  static_assert(kBM % 16 == 0 && kBN % 8 == 0);
  static_assert(kSmemBytes <= 227 * 1024);
};

/// \brief Byte offset of 16-byte chunk `chunk` (0..15) of row `row` in a tile of 256-byte rows.
SGL_DEVICE uint32_t swizzle256(const uint32_t row, const uint32_t chunk) {
  return row * 256 + (((chunk & 8u) | ((chunk ^ row) & 7u)) << 4);
}

template <typename G, bool kUsePDL>
__global__ void __launch_bounds__(G::kThreads, 1)
    router_split_gemm_private_kernel(const RouterSplitGemmParams __grid_constant__ p) {
  using namespace device;
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int n0 = static_cast<int>(blockIdx.x) * G::kBN;
  const int m0 = static_cast<int>(blockIdx.y) * G::kBM;
  const int slice = static_cast<int>(blockIdx.z);
  const int64_t k_warp = static_cast<int64_t>(slice) * G::kKSlice + warp * (G::kChunks * G::kKC);
  const int T = p.num_tokens;
  const int64_t E = p.num_experts;
  const uint32_t base = smem_base + warp * G::kWarpBytes;

  PDLTriggerSecondary<kUsePDL>();

#pragma unroll
  for (int ch = 0; ch < G::kChunks; ++ch) {
    const uint32_t xs = base + ch * (G::kXBytes + G::kWBytes);
    const uint32_t ws = xs + G::kXBytes;
    const int64_t k0 = k_warp + ch * G::kKC;
#pragma unroll
    for (int i = lane; i < G::kBM * 8; i += 32) {
      const int r = i >> 3;
      const int c = i & 7;
      const int t = m0 + r;
      const bf16_t* src = p.x + (t < T ? static_cast<int64_t>(t) * p.x_stride + k0 + c * 8 : 0);
      cp_async_16(xs + swizzle128(r, c), src, t < T ? 16u : 0u);
    }
#pragma unroll
    for (int i = lane; i < G::kBN * 16; i += 32) {
      const int r = i >> 4;
      const int c = i & 15;
      cp_async_16(ws + swizzle256(r, c), p.w + (n0 + r) * p.hidden + k0 + c * 4, 16u);
    }
  }
  cp_async_commit();

  float acc[G::kMT][G::kNT][4];
#pragma unroll
  for (int mt = 0; mt < G::kMT; ++mt)
#pragma unroll
    for (int nt = 0; nt < G::kNT; ++nt)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        acc[mt][nt][j] = 0.0f;

  cp_async_wait<0>();
  __syncwarp();

  const int g = lane >> 2;
  const int q = lane & 3;
#pragma unroll
  for (int ch = 0; ch < G::kChunks; ++ch) {
    const uint32_t xs = base + ch * (G::kXBytes + G::kWBytes);
    const uint32_t ws = xs + G::kXBytes;
#pragma unroll
    for (int kk = 0; kk < G::kKC / 16; ++kk) {
      uint32_t a[G::kMT][4];
#pragma unroll
      for (int mt = 0; mt < G::kMT; ++mt)
        ldmatrix_x4(a[mt], xs + swizzle128(mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
      for (int nt = 0; nt < G::kNT; ++nt) {
        // b0 = w[n][k, k + 1], b1 = w[n][k + 8, k + 9] for n = nt * 8 + g, k = kk * 16 + 2q.
        uint32_t bh[2], bl[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const uint32_t addr = ws + swizzle256(nt * 8 + g, kk * 4 + j * 2 + (q >> 1)) + (q & 1) * 8;
          float2 v;
          asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(addr));
          const __nv_bfloat162 h = __floats2bfloat162_rn(v.x, v.y);
          const float2 hf = __bfloat1622float2(h);
          __builtin_memcpy(&bh[j], &h, 4);
          bl[j] = pack_bf16x2_rn(v.x - hf.x, v.y - hf.y);
        }
#pragma unroll
        for (int mt = 0; mt < G::kMT; ++mt) {
          mma_bf16_16816(acc[mt][nt], a[mt], bh[0], bh[1]);
          mma_bf16_16816(acc[mt][nt], a[mt], bl[0], bl[1]);
        }
      }
    }
  }

  float* red = reinterpret_cast<float*>(smem + G::kRedOffset);
  if (warp > 0) {
#pragma unroll
    for (int mt = 0; mt < G::kMT; ++mt)
#pragma unroll
      for (int nt = 0; nt < G::kNT; ++nt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = mt * 16 + g + h * 8;
          *reinterpret_cast<float2*>(red + ((warp - 1) * G::kBM + r) * G::kBN + nt * 8 + 2 * q) =
              make_float2(acc[mt][nt][2 * h], acc[mt][nt][2 * h + 1]);
        }
  }
  __syncthreads();
  if (warp > 0) return;
  float* out = p.partials + static_cast<int64_t>(slice) * T * E;
#pragma unroll
  for (int mt = 0; mt < G::kMT; ++mt)
#pragma unroll
    for (int nt = 0; nt < G::kNT; ++nt)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = mt * 16 + g + h * 8;
        float2 v = make_float2(acc[mt][nt][2 * h], acc[mt][nt][2 * h + 1]);
#pragma unroll
        for (int w = 1; w < G::kWarps; ++w) {
          const float2 o = *reinterpret_cast<const float2*>(red + ((w - 1) * G::kBM + r) * G::kBN + nt * 8 + 2 * q);
          v.x += o.x;
          v.y += o.y;
        }
        const int t = m0 + r;
        if (t < T) *reinterpret_cast<float2*>(out + static_cast<int64_t>(t) * E + n0 + nt * 8 + 2 * q) = v;
      }
}

template <typename Trait, int kSplits, bool kUsePDL>
__global__ void router_split_route_kernel(
    const RoutingParams __grid_constant__ params, const float* __restrict__ partials, float* __restrict__ logits) {
  using namespace device;
  constexpr int kEPL = Trait::kExpertsPerLane;
  constexpr int kTopK = Trait::kTopK;
  constexpr int kGroupExperts = 4 * kWarpThreads;

  const int lane = threadIdx.x % kWarpThreads;
  const int token = blockIdx.x * Trait::kWarpsPerBlock + static_cast<int>(threadIdx.x / kWarpThreads);
  if (token >= params.num_tokens) return;
  const int64_t T = params.num_tokens;
  const int64_t E = params.num_experts;

  PDLWaitPrimary<kUsePDL>();

  float score[kEPL];
  int expert[kEPL];
#pragma unroll
  for (int v = 0; v < Trait::kVecsPerLane; ++v) {
    const int base = v * kGroupExperts + lane * 4;
    float4 s = make_float4(kNegInf, kNegInf, kNegInf, kNegInf);
    if (base < params.num_experts) {
      const float* src = partials + token * E + base;
      float4 part[kSplits];
#pragma unroll
      for (int sp = 0; sp < kSplits; ++sp)
        part[sp] = *reinterpret_cast<const float4*>(src + sp * T * E);
      s = part[0];
#pragma unroll
      for (int sp = 1; sp < kSplits; ++sp) {
        s.x += part[sp].x;
        s.y += part[sp].y;
        s.z += part[sp].z;
        s.w += part[sp].w;
      }
      *reinterpret_cast<float4*>(logits + token * E + base) = s;
    }
    score[v * 4 + 0] = s.x;
    score[v * 4 + 1] = s.y;
    score[v * 4 + 2] = s.z;
    score[v * 4 + 3] = s.w;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      expert[v * 4 + j] = base + j;
  }

  // Padded rows still get logits, as the unfused router writes them; routing marks them as routing_kernel does.
  if (params.num_valid_tokens != nullptr && token >= *params.num_valid_tokens) {
    if (lane < kTopK) {
      params.topk_ids[token * params.stride_im + lane] = -1;
      if (params.packed_topk_ids != nullptr) {
        params.packed_topk_ids[token * params.stride_pm + lane] = -1 << 16;
      }
    }
    return;
  }

  route_row<Trait, kUsePDL>(params, token, lane, score, expert);
}

}  // namespace muse_spark

/// \brief Router logits and top-k routing from the split-BF16 gate (two launches, the second PDL).
/// kSplits = K / kKSlice FP32 partials per logit; kTopK, kExpertsPerLane, kNormMode as `fused_muse_spark_routing`.
template <
    int kBM,
    int kBN,
    int kKSlice,
    int kSplits,
    int kWM,
    int kWN,
    int kWK,
    int kStages,
    int kTopK,
    int kExpertsPerLane,
    int kNormMode,
    bool kUsePDL>
struct MuseSparkRouterTopk {
  // kStages == 0 selects the warp-private small-T kernel with kWK warps (kWM == kWN == 1).
  static constexpr bool kPrivate = kStages == 0;
  using G = std::conditional_t<
      kPrivate,
      muse_spark::PrivateGemmTrait<kBM, kBN, kKSlice, kWK>,
      muse_spark::SplitGemmTrait<kBM, kBN, kKSlice, kWM, kWN, kWK, kPrivate ? 2 : kStages>>;
  using Trait = muse_spark::RoutingTrait<kTopK, kExpertsPerLane, kNormMode, 1>;

  /// x [T, K] bf16 (row stride a multiple of 8), w [E, K] fp32, partials [kSplits, T, E] fp32, logits [T, E] fp32;
  /// the rest as `fused_muse_spark_routing`.
  static void
  run(tvm::ffi::TensorView x,
      tvm::ffi::TensorView w,
      tvm::ffi::TensorView partials,
      tvm::ffi::TensorView logits,
      tvm::ffi::TensorView bias,
      tvm::ffi::TensorView topk_weights,
      tvm::ffi::TensorView topk_ids,
      tvm::ffi::Optional<tvm::ffi::TensorView> packed_topk_ids,
      tvm::ffi::Optional<tvm::ffi::TensorView> local_expert_mapping,
      tvm::ffi::Optional<tvm::ffi::TensorView> num_valid_tokens,
      double router_output_multiplier,
      double route_scale,
      double division_eps) {
    using namespace host;

    SymbolicSize T{"num_tokens"};
    SymbolicSize K{"hidden_size"};
    K.set_value(static_cast<int64_t>(kSplits) * kKSlice);
    SymbolicSize E{"num_experts"};
    SymbolicSize S{"splits"};
    S.set_value(kSplits);
    SymbolicSize XS{"x_stride"};
    SymbolicSize Kt{"topk"};
    SymbolicDevice device_;
    device_.set_options<kDLCUDA>();

    TensorMatcher({T, K}).with_strides({XS, 1}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(x);
    TensorMatcher({E, K}).with_dtype<fp32_t>().with_device(device_).ensure_alignment(16).verify(w);
    TensorMatcher({S, T, E}).with_dtype<fp32_t>().with_device(device_).ensure_alignment(16).verify(partials);
    TensorMatcher({T, E}).with_dtype<fp32_t>().with_device(device_).ensure_alignment(16).verify(logits);
    TensorMatcher({E}).with_dtype<fp32_t>().with_device(device_).verify(bias);
    TensorMatcher({T, Kt}).with_dtype<fp32_t>().with_device(device_).verify(topk_weights);
    TensorMatcher({T, Kt}).with_dtype<int32_t>().with_device(device_).verify(topk_ids);

    const int64_t num_tokens = T.unwrap();
    const int64_t num_experts = E.unwrap();
    const DLDevice device = device_.unwrap();
    CHECK_HOST(Kt.unwrap() == kTopK) << "topk mismatch: got " << Kt.unwrap() << ", compiled for " << kTopK;
    CHECK_HOST(num_experts % kBN == 0 && num_experts <= Trait::kMaxExperts)
        << "num_experts " << num_experts << " must be a multiple of " << kBN << " and at most " << Trait::kMaxExperts;
    CHECK_HOST(num_tokens <= (int64_t{1} << 24)) << "too many tokens";
    CHECK_HOST(topk_weights.stride(1) == 1 && topk_ids.stride(1) == 1) << "topk outputs must be row-contiguous";

    muse_spark::RoutingParams params{
        .gating_output = static_cast<const float*>(logits.data_ptr()),
        .bias = static_cast<const float*>(bias.data_ptr()),
        .topk_weights = static_cast<float*>(topk_weights.data_ptr()),
        .topk_ids = static_cast<int32_t*>(topk_ids.data_ptr()),
        .packed_topk_ids = nullptr,
        .local_expert_mapping = nullptr,
        .num_valid_tokens = nullptr,
        .num_tokens = static_cast<int>(num_tokens),
        .num_experts = static_cast<int>(num_experts),
        .stride_gm = num_experts,
        .stride_wm = topk_weights.stride(0),
        .stride_im = topk_ids.stride(0),
        .stride_pm = 0,
        .router_output_multiplier = static_cast<float>(router_output_multiplier),
        .route_scale = static_cast<float>(route_scale),
        .division_eps = static_cast<float>(division_eps),
    };
    if (packed_topk_ids.has_value()) {
      const auto& packed = packed_topk_ids.value();
      TensorMatcher({T, Kt}).with_dtype<int32_t>().with_device(device_).verify(packed);
      CHECK_HOST(packed.stride(1) == 1) << "packed_topk_ids must be row-contiguous";
      params.packed_topk_ids = static_cast<int32_t*>(packed.data_ptr());
      params.stride_pm = packed.stride(0);
    }
    if (local_expert_mapping.has_value()) {
      TensorMatcher({E}).with_dtype<int32_t>().with_device(device_).verify(local_expert_mapping.value());
      params.local_expert_mapping = static_cast<const int32_t*>(local_expert_mapping.value().data_ptr());
    }
    if (num_valid_tokens.has_value()) {
      SymbolicSize One{"num_valid_numel"};
      TensorMatcher({One}).with_dtype<int32_t>().with_device(device_).verify(num_valid_tokens.value());
      CHECK_HOST(One.unwrap() == 1) << "num_valid_tokens must be a 1-element tensor";
      params.num_valid_tokens = static_cast<const int32_t*>(num_valid_tokens.value().data_ptr());
    }
    if (num_tokens == 0) return;

    const auto gemm = muse_spark::RouterSplitGemmParams{
        .x = static_cast<const bf16_t*>(x.data_ptr()),
        .w = static_cast<const float*>(w.data_ptr()),
        .partials = static_cast<float*>(partials.data_ptr()),
        .x_stride = XS.unwrap(),
        .hidden = K.unwrap(),
        .num_tokens = static_cast<int32_t>(num_tokens),
        .num_experts = static_cast<int32_t>(num_experts),
    };
    const auto gemm_kernel = [] {
      if constexpr (kPrivate) {
        return muse_spark::router_split_gemm_private_kernel<G, kUsePDL>;
      } else {
        return muse_spark::router_split_gemm_kernel<G, kUsePDL>;
      }
    }();
    static const bool smem_set = [&] {
      CHECK_CUDA(cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, G::kSmemBytes));
      return true;
    }();
    (void)smem_set;
    const dim3 grid(
        static_cast<uint32_t>(num_experts / kBN), static_cast<uint32_t>(div_ceil(num_tokens, kBM)), kSplits);
    LaunchKernel(grid, G::kThreads, device, G::kSmemBytes)(gemm_kernel, gemm);
    LaunchKernel(static_cast<uint32_t>(num_tokens), device::kWarpThreads, device)
        .enable_pdl(kUsePDL)(
            muse_spark::router_split_route_kernel<Trait, kSplits, kUsePDL>,
            params,
            static_cast<const float*>(partials.data_ptr()),
            static_cast<float*>(logits.data_ptr()));
  }
};

}  // namespace sglang
