#pragma once

#include <sgl_kernel/cta.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <cuda_bf16.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <algorithm>
#include <cstdint>

namespace sglang {
namespace muse_hopper_skinny {

using namespace device;

SGL_DEVICE uint32_t smem_u32addr(const void* smem_ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
}

SGL_DEVICE uint64_t make_smem_desc_swizzle128(const void* ptr) {
  const uint32_t addr = smem_u32addr(ptr);
  uint64_t desc = 0;
  desc |= static_cast<uint64_t>((addr & 0x3FFFFu) >> 4);
  desc |= (static_cast<uint64_t>(1) << 16);
  desc |= (static_cast<uint64_t>(64) << 32);  // SBO = (8 * 128B) >> 4 = 64
  desc |= (static_cast<uint64_t>(1) << 62);   // 1 = SWIZZLE_128B
  return desc;
}

SGL_DEVICE void cp_async_cg_16(void* smem_dst, const void* gmem_src) {
  const uint32_t dst = smem_u32addr(smem_dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gmem_src));
}

SGL_DEVICE void cp_async_cg_16_pred(void* smem_dst, const void* gmem_src, bool pred) {
  const uint32_t dst = smem_u32addr(smem_dst);
  const int src_bytes = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(gmem_src), "r"(src_bytes));
}

SGL_DEVICE void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kRemain>
SGL_DEVICE void cp_async_wait_group() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(kRemain) : "memory");
}

SGL_DEVICE void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

SGL_DEVICE void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int kRemain>
SGL_DEVICE void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(kRemain) : "memory");
}

template <int kN>
SGL_DEVICE void wgmma_ss_m64nNk16_bf16(
    float (&d)[kN / 2], uint64_t desc_a, uint64_t desc_b) {
  if constexpr (kN == 8) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3}, %4, %5, p, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "l"(desc_a), "l"(desc_b));
  } else if constexpr (kN == 16) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "l"(desc_a), "l"(desc_b));
  } else {
    static_assert(kN == 32);
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
        "%16, %17, p, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
        : "l"(desc_a), "l"(desc_b));
  }
}

template <int kNWgmma>
union __align__(1024) SkinnyGemmSmem3 {
  struct {
    uint4 w[3][64][8];
    uint4 x[3][kNWgmma][8];
  } pipe;
  float epi_f32[kNWgmma][68];
  bf16_t epi_bf16[kNWgmma][72];
};

// ============================================================================
// 1. High-Occupancy (5-6 CTAs/SM, 128 threads = 1 WG) SS-Mode Split-K WGMMA!
//    Computes W[N, K] @ X[M, K]^T -> Y[M, N] (for M <= 32, N % 64 == 0, K % 64 == 0)
// ============================================================================
template <int kNWgmma, int kSplitK, bool kUsePDL>
__global__ void __launch_bounds__(128, (kNWgmma <= 16) ? 6 : 5) bf16_skinny_wgmma_splitk_kernel(
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ w,
    bf16_t* __restrict__ out,
    float* __restrict__ partial_f32,
    int M,
    int N,
    int K,
    int64_t out_stride) {
  __shared__ __align__(1024) SkinnyGemmSmem3<kNWgmma> smem;

  const int n_tile = static_cast<int>(blockIdx.x);
  const int sk = static_cast<int>(blockIdx.y);
  const int total_k_steps = K >> 6;  // K / 64
  const int steps_per_split = total_k_steps / kSplitK;
  const int ks_base = sk * steps_per_split;

  const int tid = threadIdx.x;
  const int w_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int r_sub = tid >> 3;        // 0..15
  const int c_u4 = tid & 7;          // 0..7 (16B each = 128B)
  const int c_swz = c_u4 ^ (r_sub & 7);

  const bf16_t* w_tile_base = w + static_cast<int64_t>(n_tile * 64) * K;

  PDLWaitPrimary<kUsePDL>();

  auto issue_stage = [&](int st, int ks_local) {
    const int k_off = (ks_base + ks_local) * 64 + c_u4 * 8;
#pragma unroll
    for (int rw = 0; rw < 4; ++rw) {
      const int rn = rw * 16 + r_sub;
      cp_async_cg_16(&smem.pipe.w[st][rn][c_swz], w_tile_base + static_cast<int64_t>(rn) * K + k_off);
    }
    constexpr int kXIters = (kNWgmma + 15) / 16;
#pragma unroll
    for (int xi = 0; xi < kXIters; ++xi) {
      const int rm = xi * 16 + r_sub;
      if (rm < kNWgmma) {
        const bool valid = (rm < M);
        const bf16_t* x_src = x + static_cast<int64_t>(valid ? rm : 0) * K + k_off;
        cp_async_cg_16_pred(&smem.pipe.x[st][rm][c_swz], x_src, valid);
      }
    }
    cp_async_commit();
  };

  issue_stage(0, 0);
  if (steps_per_split > 1) {
    issue_stage(1, 1);
  } else {
    cp_async_commit();
  }

  constexpr int kAccRegs = kNWgmma / 2;
  float d[kAccRegs];
#pragma unroll
  for (int i = 0; i < kAccRegs; ++i) d[i] = 0.0f;

#pragma unroll 1
  for (int ks_l = 0; ks_l < steps_per_split; ++ks_l) {
    const int st = ks_l % 3;
    const int st_load = (ks_l + 2) % 3;

    cp_async_wait_group<1>();
    __syncthreads();

    if (ks_l + 2 < steps_per_split) {
      issue_stage(st_load, ks_l + 2);
    } else {
      cp_async_commit();
    }

    wgmma_fence();
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const uint64_t da = make_smem_desc_swizzle128(&smem.pipe.w[st][0][kb * 2]);
      const uint64_t db = make_smem_desc_swizzle128(&smem.pipe.x[st][0][kb * 2]);
      wgmma_ss_m64nNk16_bf16<kNWgmma>(d, da, db);
    }
    wgmma_commit();
    wgmma_wait<0>();
  }

  cp_async_wait_group<0>();
  __syncthreads();

  PDLTriggerSecondary<kUsePDL>();

  const int r0 = w_id * 16 + g;
  const int r1 = r0 + 8;
  constexpr int kNumBlks = kNWgmma / 8;

  if constexpr (kSplitK == 1) {
#pragma unroll
    for (int blk = 0; blk < kNumBlks; ++blk) {
      const int m0 = blk * 8 + 2 * t + 0;
      const int m1 = blk * 8 + 2 * t + 1;
      if (m0 < M) {
        smem.epi_bf16[m0][r0] = __float2bfloat16_rn(d[blk * 4 + 0]);
        smem.epi_bf16[m0][r1] = __float2bfloat16_rn(d[blk * 4 + 2]);
      }
      if (m1 < M) {
        smem.epi_bf16[m1][r0] = __float2bfloat16_rn(d[blk * 4 + 1]);
        smem.epi_bf16[m1][r1] = __float2bfloat16_rn(d[blk * 4 + 3]);
      }
    }
    __syncthreads();
    for (int idx = tid; idx < M * 8; idx += 128) {
      const int m = idx >> 3;
      const int c = idx & 7;
      *reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * out_stride + n_tile * 64 + c * 8) =
          *reinterpret_cast<const uint4*>(&smem.epi_bf16[m][c * 8]);
    }
  } else {
#pragma unroll
    for (int blk = 0; blk < kNumBlks; ++blk) {
      const int m0 = blk * 8 + 2 * t + 0;
      const int m1 = blk * 8 + 2 * t + 1;
      if (m0 < M) {
        smem.epi_f32[m0][r0] = d[blk * 4 + 0];
        smem.epi_f32[m0][r1] = d[blk * 4 + 2];
      }
      if (m1 < M) {
        smem.epi_f32[m1][r0] = d[blk * 4 + 1];
        smem.epi_f32[m1][r1] = d[blk * 4 + 3];
      }
    }
    __syncthreads();
    float* dst_base = partial_f32 + (static_cast<int64_t>(sk) * M) * N + n_tile * 64;
    for (int idx = tid; idx < M * 16; idx += 128) {
      const int m = idx >> 4;
      const int c = idx & 15;
      *reinterpret_cast<float4*>(dst_base + static_cast<int64_t>(m) * N + c * 4) =
          *reinterpret_cast<const float4*>(&smem.epi_f32[m][c * 4]);
    }
  }
}

// ============================================================================
// 2a. Plain Split-K FP32 -> BF16 Combine (supports arbitrary out_stride, e.g. unpooler_slice!)
// ============================================================================
template <int kSplitK, bool kUsePDL>
__global__ void __launch_bounds__(256) splitk_reduce_bf16_kernel(
    const float* __restrict__ partial_f32,
    bf16_t* __restrict__ out,
    int M,
    int N,
    int64_t out_stride) {
  PDLWaitPrimary<kUsePDL>();
  const int col = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) * 8;
  const int m = static_cast<int>(blockIdx.y);
  if (col < N && m < M) {
    float4 s0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 s1 = make_float4(0.f, 0.f, 0.f, 0.f);
    const int64_t split_stride = static_cast<int64_t>(M) * N;
    const float* base = partial_f32 + static_cast<int64_t>(m) * N + col;
#pragma unroll
    for (int sk = 0; sk < kSplitK; ++sk) {
      const float4 p0 = *reinterpret_cast<const float4*>(base + sk * split_stride);
      const float4 p1 = *reinterpret_cast<const float4*>(base + sk * split_stride + 4);
      s0.x += p0.x; s0.y += p0.y; s0.z += p0.z; s0.w += p0.w;
      s1.x += p1.x; s1.y += p1.y; s1.z += p1.z; s1.w += p1.w;
    }
    bf16x2_t res[4] = {
        __float22bfloat162_rn(make_float2(s0.x, s0.y)),
        __float22bfloat162_rn(make_float2(s0.z, s0.w)),
        __float22bfloat162_rn(make_float2(s1.x, s1.y)),
        __float22bfloat162_rn(make_float2(s1.z, s1.w)),
    };
    *reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * out_stride + col) =
        *reinterpret_cast<const uint4*>(res);
  }
  PDLTriggerSecondary<kUsePDL>();
}

// ============================================================================
// 2b. Fused Pooler Split-K Combine + Pre-Expert RMSNorm (N == 4096)!
//     Eliminates standalone rmsnorm_4096_bf16 kernel completely!
// ============================================================================
template <int kSplitK, bool kUsePDL>
__global__ void __launch_bounds__(512) splitk_reduce_rmsnorm_4096_kernel(
    const float* __restrict__ partial_f32,
    const bf16_t* __restrict__ norm_weight,
    bf16_t* __restrict__ out,
    int M,
    float eps) {
  constexpr int kHidden = 4096;
  constexpr int kWarps = 512 / 32;
  __shared__ float smem[kWarps];

  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int col = static_cast<int>(threadIdx.x) * 8;

  const uint4 w_u4 = __ldg(reinterpret_cast<const uint4*>(norm_weight + col));
  const bf16x2_t* wp = reinterpret_cast<const bf16x2_t*>(&w_u4);

  PDLWaitPrimary<kUsePDL>();

  float4 s0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 s1 = make_float4(0.f, 0.f, 0.f, 0.f);
  const int64_t split_stride = static_cast<int64_t>(M) * kHidden;
  const float* base = partial_f32 + static_cast<int64_t>(m) * kHidden + col;
#pragma unroll
  for (int sk = 0; sk < kSplitK; ++sk) {
    const float4 p0 = *reinterpret_cast<const float4*>(base + sk * split_stride);
    const float4 p1 = *reinterpret_cast<const float4*>(base + sk * split_stride + 4);
    s0.x += p0.x; s0.y += p0.y; s0.z += p0.z; s0.w += p0.w;
    s1.x += p1.x; s1.y += p1.y; s1.z += p1.z; s1.w += p1.w;
  }

  // Round pooler sum through BF16 (matching pooler BF16 output semantics!) then RMSNorm
  const fp32x2_t x0 = __bfloat1622float2(__float22bfloat162_rn(make_float2(s0.x, s0.y)));
  const fp32x2_t x1 = __bfloat1622float2(__float22bfloat162_rn(make_float2(s0.z, s0.w)));
  const fp32x2_t x2 = __bfloat1622float2(__float22bfloat162_rn(make_float2(s1.x, s1.y)));
  const fp32x2_t x3 = __bfloat1622float2(__float22bfloat162_rn(make_float2(s1.z, s1.w)));

  float sum_sq = 0.0f;
  sum_sq = fmaf(x0.x, x0.x, sum_sq); sum_sq = fmaf(x0.y, x0.y, sum_sq);
  sum_sq = fmaf(x1.x, x1.x, sum_sq); sum_sq = fmaf(x1.y, x1.y, sum_sq);
  sum_sq = fmaf(x2.x, x2.x, sum_sq); sum_sq = fmaf(x2.y, x2.y, sum_sq);
  sum_sq = fmaf(x3.x, x3.x, sum_sq); sum_sq = fmaf(x3.y, x3.y, sum_sq);
  sum_sq = cta::reduce_sum<512>(sum_sq, smem);
  const float rstd = rsqrtf(sum_sq * (1.0f / 4096.0f) + eps);

  PDLTriggerSecondary<kUsePDL>();

  const fp32x2_t wf0 = __bfloat1622float2(wp[0]);
  const fp32x2_t wf1 = __bfloat1622float2(wp[1]);
  const fp32x2_t wf2 = __bfloat1622float2(wp[2]);
  const fp32x2_t wf3 = __bfloat1622float2(wp[3]);

  bf16x2_t res[4] = {
      __float22bfloat162_rn(make_float2((x0.x * rstd) * wf0.x, (x0.y * rstd) * wf0.y)),
      __float22bfloat162_rn(make_float2((x1.x * rstd) * wf1.x, (x1.y * rstd) * wf1.y)),
      __float22bfloat162_rn(make_float2((x2.x * rstd) * wf2.x, (x2.y * rstd) * wf2.y)),
      __float22bfloat162_rn(make_float2((x3.x * rstd) * wf3.x, (x3.y * rstd) * wf3.y)),
  };
  *reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * kHidden + col) =
      *reinterpret_cast<const uint4*>(res);
}

}  // namespace muse_hopper_skinny

template <bool kUsePDL>
struct MuseHopperSkinnyGemmOps {
  using TensorView = tvm::ffi::TensorView;

  static void skinny_bf16_gemm(
      TensorView x,
      TensorView w,
      TensorView partial_f32,
      TensorView out,
      tvm::ffi::Optional<TensorView> norm_weight,
      int64_t split_k,
      double norm_eps) {
    using namespace host;
    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(w.size(0));
    if (M == 0 || N == 0) return;
    const int64_t out_stride = out.stride(0);
    auto dev = x.device();

    auto dispatch_sk = [&]<int kSK>() {
      const dim3 grid(static_cast<uint32_t>(N / 64), static_cast<uint32_t>(kSK));
      if (M <= 8) {
        LaunchKernel(grid, 128, dev).enable_pdl(kUsePDL)(
            muse_hopper_skinny::bf16_skinny_wgmma_splitk_kernel<8, kSK, kUsePDL>,
            static_cast<const bf16_t*>(x.data_ptr()),
            static_cast<const bf16_t*>(w.data_ptr()),
            static_cast<bf16_t*>(out.data_ptr()),
            static_cast<float*>(partial_f32.data_ptr()),
            M, N, K, out_stride);
      } else if (M <= 16) {
        LaunchKernel(grid, 128, dev).enable_pdl(kUsePDL)(
            muse_hopper_skinny::bf16_skinny_wgmma_splitk_kernel<16, kSK, kUsePDL>,
            static_cast<const bf16_t*>(x.data_ptr()),
            static_cast<const bf16_t*>(w.data_ptr()),
            static_cast<bf16_t*>(out.data_ptr()),
            static_cast<float*>(partial_f32.data_ptr()),
            M, N, K, out_stride);
      } else {
        LaunchKernel(grid, 128, dev).enable_pdl(kUsePDL)(
            muse_hopper_skinny::bf16_skinny_wgmma_splitk_kernel<32, kSK, kUsePDL>,
            static_cast<const bf16_t*>(x.data_ptr()),
            static_cast<const bf16_t*>(w.data_ptr()),
            static_cast<bf16_t*>(out.data_ptr()),
            static_cast<float*>(partial_f32.data_ptr()),
            M, N, K, out_stride);
      }

      if (norm_weight.has_value()) {
        LaunchKernel(static_cast<uint32_t>(M), 512, dev).enable_pdl(kUsePDL)(
            muse_hopper_skinny::splitk_reduce_rmsnorm_4096_kernel<kSK, kUsePDL>,
            static_cast<const float*>(partial_f32.data_ptr()),
            static_cast<const bf16_t*>(norm_weight.value().data_ptr()),
            static_cast<bf16_t*>(out.data_ptr()),
            M,
            static_cast<float>(norm_eps));
      } else if constexpr (kSK > 1) {
        const dim3 red_grid(static_cast<uint32_t>((N + 2047) / 2048), static_cast<uint32_t>(M));
        LaunchKernel(red_grid, 256, dev).enable_pdl(kUsePDL)(
            muse_hopper_skinny::splitk_reduce_bf16_kernel<kSK, kUsePDL>,
            static_cast<const float*>(partial_f32.data_ptr()),
            static_cast<bf16_t*>(out.data_ptr()),
            M, N, out_stride);
      }
    };

    if (split_k == 8) dispatch_sk.template operator()<8>();
    else if (split_k == 4) dispatch_sk.template operator()<4>();
    else if (split_k == 2) dispatch_sk.template operator()<2>();
    else dispatch_sk.template operator()<1>();
  }
};

}  // namespace sglang
