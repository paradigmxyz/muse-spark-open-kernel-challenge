// Streaming NVFP4 MoE GEMM for small decode batches, reading Marlin's repacked
// layout in place: C[r, :] = A[r / a_row_div, :] @ W[e]^T * global_scale[e] for
// every route r of every block whose expert e is local (expert_ids[b] >= 0).
//
// Same contract as moe_wna16_marlin_gemm with float4_e2m1f weights, group size
// 16, mul_topk_weights=False, no zero points and no act-order: rows of inactive
// routes are left unwritten. FP4 -> BF16 dequant and the BF16 scale multiply
// are Marlin's, so outputs differ from Marlin only in the FP32 summation order.
//
// One CTA owns NW * 64 output columns of one route block of TT * 8 rows and
// the whole K range: KW warps split K, each streams its weight slice straight
// from global memory into mma.sync (weights as the A operand, routes as B),
// and the warps reduce through shared memory. There is no cross-CTA reduction,
// which is what Marlin's split-K pays for at a few rows per expert.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace muse_spark {

struct StreamMoeParams {
  const __nv_bfloat16* __restrict__ a;
  __nv_bfloat16* __restrict__ c;
  const int4* __restrict__ b_q;
  const uint8_t* __restrict__ b_scale;
  const __nv_bfloat16* __restrict__ global_scale;
  const int32_t* __restrict__ sorted_ids;
  const int32_t* __restrict__ expert_ids;
  const int32_t* __restrict__ num_tokens_post_padded;
  int a_row_div;
  int num_routes;
};

__device__ __forceinline__ void stream_moe_dq_fp4(int q, uint32_t* out) {
  const int lo = (q & 0x80008000) | ((q & 0x70007000) >> 6);
  q <<= 4;
  const int hi = (q & 0x80008000) | ((q & 0x70007000) >> 6);
  out[1] = lo;
  out[0] = hi;
}

__device__ __forceinline__ void stream_moe_dq_scale(int q, uint32_t* out) {
  const int lo = ((q & 0x80008000) >> 1) | ((q & 0x7F007F00) >> 4);
  q <<= 8;
  const int hi = ((q & 0x80008000) >> 1) | ((q & 0x7F007F00) >> 4);
  out[1] = lo;
  out[0] = hi;
}

__device__ __forceinline__ uint32_t stream_moe_hmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ int4 stream_moe_ld_stream(const int4* p) {
  int4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}

__device__ __forceinline__ void
stream_moe_mma(float* c, const uint32_t* w_lo, const uint32_t* w_hi, const uint32_t* x) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
      : "r"(w_lo[0]),
        "r"(w_hi[0]),
        "r"(w_lo[1]),
        "r"(w_hi[1]),
        "r"(x[0]),
        "r"(x[1]),
        "f"(c[0]),
        "f"(c[1]),
        "f"(c[2]),
        "f"(c[3]));
}

template <int TT, int NW, int U>
struct StreamMoeBatch {
  int4 wq[U][NW];
  int2 sq[U][NW];
  uint32_t xa[U][TT][2];
};

template <int TT, int NW, int U, int N>
__device__ __forceinline__ void stream_moe_load(
    StreamMoeBatch<TT, NW, U>& b, const int4* bq, const uint8_t* sp, const __nv_bfloat16* const* arow) {
  constexpr int kRowInt4 = N / 2;
#pragma unroll
  for (int u = 0; u < U; u++) {
#pragma unroll
    for (int w = 0; w < NW; w++) {
      b.wq[u][w] = stream_moe_ld_stream(bq + u * kRowInt4 + w * 32);
      b.sq[u][w] = __ldg(reinterpret_cast<const int2*>(sp + u * N + w * 64));
    }
#pragma unroll
    for (int t = 0; t < TT; t++) {
      b.xa[u][t][0] = __ldg(reinterpret_cast<const uint32_t*>(arow[t] + u * 16));
      b.xa[u][t][1] = __ldg(reinterpret_cast<const uint32_t*>(arow[t] + u * 16 + 8));
    }
  }
}

template <int TT, int NW, int U>
__device__ __forceinline__ void
stream_moe_compute(const StreamMoeBatch<TT, NW, U>& b, float (&acc)[NW][4][TT][4]) {
#pragma unroll
  for (int u = 0; u < U; u++) {
#pragma unroll
    for (int w = 0; w < NW; w++) {
      uint32_t fs[4];
      stream_moe_dq_scale(b.sq[u][w].x, fs);
      stream_moe_dq_scale(b.sq[u][w].y, fs + 2);
      const int q[4] = {b.wq[u][w].x, b.wq[u][w].y, b.wq[u][w].z, b.wq[u][w].w};
#pragma unroll
      for (int j = 0; j < 4; j++) {
        uint32_t w_lo[2], w_hi[2];
        stream_moe_dq_fp4(q[j] << 8, w_lo);
        stream_moe_dq_fp4(q[j], w_hi);
        const uint32_t s_lo = (fs[j] & 0xFFFFu) | (fs[j] << 16);
        const uint32_t s_hi = (fs[j] >> 16) | (fs[j] & 0xFFFF0000u);
        w_lo[0] = stream_moe_hmul2(w_lo[0], s_lo);
        w_lo[1] = stream_moe_hmul2(w_lo[1], s_lo);
        w_hi[0] = stream_moe_hmul2(w_hi[0], s_hi);
        w_hi[1] = stream_moe_hmul2(w_hi[1], s_hi);
#pragma unroll
        for (int t = 0; t < TT; t++)
          stream_moe_mma(acc[w][j][t], w_lo, w_hi, b.xa[u][t]);
      }
    }
  }
}

template <int TT, int NW, int KW, int U, int N, int K>
__global__ void __launch_bounds__(KW * 32) stream_moe_kernel(const StreamMoeParams __grid_constant__ p) {
  constexpr int kBlock = TT * 8;
  constexpr int kTile = NW * 64 * kBlock;
  constexpr int kSteps = K / 16;
  constexpr int kPerWarp = kSteps / KW;
  constexpr int kIters = kPerWarp / U;
  constexpr int kRowInt4 = N / 2;
  static_assert(kSteps % KW == 0 && kPerWarp % U == 0, "K must split evenly over warps and batches");

  extern __shared__ float red[];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nt0 = blockIdx.x * NW;
  const int num_blocks = p.num_tokens_post_padded[0] / kBlock;
  const int kt0 = warp * kPerWarp;

  for (int blk = blockIdx.y; blk < num_blocks; blk += gridDim.y) {
    const int e = p.expert_ids[blk];
    if (e < 0) continue;
    const __nv_bfloat16* arow[TT];
#pragma unroll
    for (int t = 0; t < TT; t++) {
      const int r = p.sorted_ids[blk * kBlock + t * 8 + (lane >> 2)];
      arow[t] = p.a + static_cast<int64_t>(r < p.num_routes ? r / p.a_row_div : 0) * K + 2 * (lane & 3) + kt0 * 16;
    }
    const int4* bq = p.b_q + (static_cast<int64_t>(e) * kSteps + kt0) * kRowInt4 + nt0 * 32 + lane;
    const uint8_t* sp = p.b_scale + (static_cast<int64_t>(e) * kSteps + kt0) * N + nt0 * 64 + (lane >> 2) * 8;

    float acc[NW][4][TT][4];
#pragma unroll
    for (int w = 0; w < NW; w++)
#pragma unroll
      for (int j = 0; j < 4; j++)
#pragma unroll
        for (int t = 0; t < TT; t++)
#pragma unroll
          for (int i = 0; i < 4; i++)
            acc[w][j][t][i] = 0.f;

    StreamMoeBatch<TT, NW, U> b0, b1;
    auto advance = [&]() {
      bq += U * kRowInt4;
      sp += U * N;
#pragma unroll
      for (int t = 0; t < TT; t++)
        arow[t] += U * 16;
    };
    stream_moe_load<TT, NW, U, N>(b0, bq, sp, arow);
    advance();
#pragma unroll 1
    for (int it = 0; it < kIters; it += 2) {
      if (it + 1 < kIters) {
        stream_moe_load<TT, NW, U, N>(b1, bq, sp, arow);
        advance();
      }
      stream_moe_compute(b0, acc);
      if (it + 2 < kIters) {
        stream_moe_load<TT, NW, U, N>(b0, bq, sp, arow);
        advance();
      }
      if (it + 1 < kIters) stream_moe_compute(b1, acc);
    }

    float* mine = red + warp * kTile;
#pragma unroll
    for (int w = 0; w < NW; w++)
#pragma unroll
      for (int j = 0; j < 4; j++)
#pragma unroll
        for (int t = 0; t < TT; t++)
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const int col = w * 64 + 16 * j + 8 * (i >> 1) + (lane >> 2);
            const int tok = t * 8 + 2 * (lane & 3) + (i & 1);
            mine[tok * (NW * 64) + col] = acc[w][j][t][i];
          }
    __syncthreads();
    const float g = __bfloat162float(p.global_scale[e]);
    for (int idx = threadIdx.x; idx < kTile; idx += KW * 32) {
      const int tok = idx / (NW * 64);
      const int col = idx % (NW * 64);
      float s = 0.f;
#pragma unroll
      for (int kw = 0; kw < KW; kw++)
        s += red[kw * kTile + idx];
      const int r = p.sorted_ids[blk * kBlock + tok];
      if (r < p.num_routes) p.c[static_cast<int64_t>(r) * N + nt0 * 64 + col] = __float2bfloat16(s * g);
    }
    __syncthreads();
  }
}

}  // namespace muse_spark

template <int TT, int NW, int KW, int U, int N, int K>
void muse_spark_stream_moe(
    tvm::ffi::TensorView a,                       // [rows, K] bf16, route r reads row r / a_row_div
    tvm::ffi::TensorView c,                       // [num_routes, N] bf16
    tvm::ffi::TensorView b_q,                     // Marlin-repacked fp4 weights, [E, ...] int32
    tvm::ffi::TensorView b_scale,                 // Marlin-permuted fp8 group scales viewed as uint8
    tvm::ffi::TensorView global_scale,            // [E] bf16 (Marlin-processed)
    tvm::ffi::TensorView sorted_ids,              // [max_padded] int32
    tvm::ffi::TensorView expert_ids,              // [max_blocks] int32, -1 for non-local blocks
    tvm::ffi::TensorView num_tokens_post_padded,  // [1] int32
    int64_t a_row_div,
    int64_t grid_y) {
  using namespace host;

  SymbolicSize a_rows{"a_rows"};
  SymbolicSize routes{"num_routes"};
  SymbolicSize a_cols{"size_k"};
  SymbolicSize c_cols{"size_n"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({a_rows, a_cols}).with_dtype<bf16_t>().with_device(device_).verify(a);
  TensorMatcher({routes, c_cols}).with_dtype<bf16_t>().with_device(device_).verify(c);
  RuntimeCheck(a_cols.unwrap() == K && c_cols.unwrap() == N, "a / c widths do not match the compiled K / N");
  RuntimeCheck(a.stride(0) == K && c.stride(0) == N, "a and c must be row-contiguous");

  const int num_routes = static_cast<int>(routes.unwrap());
  if (num_routes == 0) return;
  const DLDevice device = device_.unwrap();

  const muse_spark::StreamMoeParams params{
      .a = static_cast<const __nv_bfloat16*>(a.data_ptr()),
      .c = static_cast<__nv_bfloat16*>(c.data_ptr()),
      .b_q = static_cast<const int4*>(b_q.data_ptr()),
      .b_scale = static_cast<const uint8_t*>(b_scale.data_ptr()),
      .global_scale = static_cast<const __nv_bfloat16*>(global_scale.data_ptr()),
      .sorted_ids = static_cast<const int32_t*>(sorted_ids.data_ptr()),
      .expert_ids = static_cast<const int32_t*>(expert_ids.data_ptr()),
      .num_tokens_post_padded = static_cast<const int32_t*>(num_tokens_post_padded.data_ptr()),
      .a_row_div = static_cast<int>(a_row_div),
      .num_routes = num_routes,
  };
  constexpr int kSmem = KW * NW * 64 * TT * 8 * static_cast<int>(sizeof(float));
  static_assert(kSmem <= 48 * 1024, "reduction tile exceeds default dynamic shared memory");
  const dim3 grid(N / (NW * 64), static_cast<unsigned>(grid_y));
  LaunchKernel(grid, KW * 32, device, kSmem)(muse_spark::stream_moe_kernel<TT, NW, KW, U, N, K>, params);
}

}  // namespace sglang
