// Router GEMM for Muse Spark Open's MoE layers at <= 8 tokens on Hopper (sm_90a): split-K mma.sync over the BF16
// hi / lo split of the FP32 router weight, FP32 partials summed in a fixed order; plus the FP32 -> BF16 / FP32 output
// split used after the fused [pooler; hi; lo] GEMM (python/sglang/srt/layers/muse_spark/muse_spark_hopper_proj.py).

#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ uint32_t sv_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void sv_cp16(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void sv_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void sv_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void sv_ldm4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
__device__ __forceinline__ void sv_ldm2(uint32_t a, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a) : "memory");
}
__device__ __forceinline__ void sv_mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                       uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t sv_swz(int r, int q) { return (uint32_t)(r * 128 + ((q ^ (r & 7)) << 4)); }

template <int NW, int MT, int ST>
__global__ void __launch_bounds__(NW * 32) sv_kernel(const __nv_bfloat16* x, const __nv_bfloat16* w, float* ws,
                                                     int* cnt, __nv_bfloat16* out_b, float* out_f, int m, int K,
                                                     int n_tot, int n_bf, int kc_per) {
  constexpr int BR = NW * 16, MP = MT * 8, NT = NW * 32, STAGE = (BR + MP) * 128;
  extern __shared__ __align__(1024) unsigned char sv_sm[];
  __shared__ int s_last;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int row0 = blockIdx.x * BR, split = blockIdx.y, S = gridDim.y;
  const int kc0 = split * kc_per;
  const uint32_t sbase = sv_smem_u32(sv_sm);

  auto load = [&](int c, int slot) {
    const int k0 = (kc0 + c) * 64;
    const uint32_t sw = sbase + slot * STAGE, sx = sw + BR * 128;
#pragma unroll 4
    for (int i = tid; i < BR * 8; i += NT) {
      const int r = i >> 3, q = i & 7;
      sv_cp16(sw + sv_swz(r, q), w + (size_t)(row0 + r) * K + k0 + q * 8, 16);
    }
    for (int i = tid; i < MP * 8; i += NT) {
      const int r = i >> 3, q = i & 7;
      const bool ok = r < m;
      sv_cp16(sx + sv_swz(r, q), x + (size_t)(ok ? r : 0) * K + k0 + q * 8, ok ? 16 : 0);
    }
  };

  float acc[MT][4];
#pragma unroll
  for (int j = 0; j < MT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kc_per) load(s, s);
    sv_commit();
  }
  for (int c = 0; c < kc_per; ++c) {
    sv_wait<ST - 2>();
    __syncthreads();
    const int nc = c + ST - 1;
    if (nc < kc_per) load(nc, nc % ST);
    sv_commit();
    const uint32_t sw = sbase + (c % ST) * STAGE, sx = sw + BR * 128;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      uint32_t a0, a1, a2, a3;
      sv_ldm4(sw + sv_swz(wid * 16 + (lane & 15), kk * 2 + (lane >> 4)), a0, a1, a2, a3);
#pragma unroll
      for (int j = 0; j < MT; j += 2) {
        if (j + 1 < MT) {
          uint32_t b0, b1, b2, b3;
          sv_ldm4(sx + sv_swz(j * 8 + ((lane >> 4) << 3) + (lane & 7), kk * 2 + ((lane >> 3) & 1)), b0, b1, b2, b3);
          sv_mma(acc[j], a0, a1, a2, a3, b0, b1);
          sv_mma(acc[j + 1], a0, a1, a2, a3, b2, b3);
        } else {
          uint32_t b0, b1;
          sv_ldm2(sx + sv_swz(j * 8 + (lane & 7), kk * 2 + ((lane >> 3) & 1)), b0, b1);
          sv_mma(acc[j], a0, a1, a2, a3, b0, b1);
        }
      }
    }
  }
  sv_wait<0>();

  float* wsS = ws + (size_t)split * MP * n_tot;
  const int g = row0 + wid * 16 + (lane >> 2);
#pragma unroll
  for (int j = 0; j < MT; ++j) {
    const int t = j * 8 + (lane & 3) * 2;
    __stcg(wsS + (size_t)t * n_tot + g, acc[j][0]);
    __stcg(wsS + (size_t)(t + 1) * n_tot + g, acc[j][1]);
    __stcg(wsS + (size_t)t * n_tot + g + 8, acc[j][2]);
    __stcg(wsS + (size_t)(t + 1) * n_tot + g + 8, acc[j][3]);
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const int old = atomicAdd(cnt + blockIdx.x, 1);
    s_last = (old == S - 1);
    if (old == S - 1) cnt[blockIdx.x] = 0;
  }
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  const size_t sstride = (size_t)MP * n_tot;
  if (row0 < n_bf) {
    for (int i = tid; i < m * BR; i += NT) {
      const int t = i / BR, r = i - t * BR;
      const float* p = ws + (size_t)t * n_tot + row0 + r;
      float v = 0.f;
      for (int s = 0; s < S; ++s) v += __ldcg(p + s * sstride);
      out_b[(size_t)t * n_bf + row0 + r] = __float2bfloat16_rn(v);
    }
  } else {
    constexpr int H = BR / 2;
    const int nr = (n_tot - n_bf) / 2, rr0 = (row0 - n_bf) / 2;
    for (int i = tid; i < m * H; i += NT) {
      const int t = i / H, r = i - t * H;
      const float* p = ws + (size_t)t * n_tot + row0 + r;
      float h = 0.f, l = 0.f;
      for (int s = 0; s < S; ++s) {
        h += __ldcg(p + s * sstride);
        l += __ldcg(p + s * sstride + H);
      }
      out_f[(size_t)t * nr + rr0 + r] = h + l;
    }
  }
}

__global__ void sv_split_kernel(const float* in, __nv_bfloat16* out_b, float* out_f, int m, int n_bf, int nr) {
  const int wtot = n_bf + 2 * nr, per = n_bf + nr;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < m * per; i += gridDim.x * blockDim.x) {
    const int t = i / per, c = i - t * per;
    const float* row = in + (size_t)t * wtot;
    if (c < n_bf) out_b[(size_t)t * n_bf + c] = __float2bfloat16_rn(row[c]);
    else {
      const int r = c - n_bf;
      out_f[(size_t)t * nr + r] = row[n_bf + r] + row[n_bf + nr + r];
    }
  }
}

template <int NW, int MT, int ST>
void sv_launch(const torch::Tensor& x, const torch::Tensor& w, const torch::Tensor& ws, const torch::Tensor& cnt,
               const torch::Tensor& out_b, const torch::Tensor& out_f, int64_t n_bf, int64_t S) {
  constexpr int BR = NW * 16, MP = MT * 8, SMEM = (BR + MP) * 128 * ST;
  const int m = (int)x.size(0), K = (int)x.size(1), n_tot = (int)w.size(0);
  TORCH_CHECK(m >= 1 && m <= MP && K % 64 == 0 && (K / 64) % S == 0 && w.size(1) == K, "sv: shape");
  TORCH_CHECK(n_tot % BR == 0 && n_bf % BR == 0 && n_bf <= n_tot && (n_tot - n_bf) % BR == 0, "sv: rows");
  TORCH_CHECK(ws.numel() >= (int64_t)S * MP * n_tot && cnt.numel() >= n_tot / BR, "sv: workspace");
  TORCH_CHECK(n_bf == 0 || out_b.numel() >= (int64_t)m * n_bf, "sv: out_b");
  TORCH_CHECK(n_bf == n_tot || out_f.numel() >= (int64_t)m * (n_tot - n_bf) / 2, "sv: out_f");
  static bool attr_set = false;
  if (!attr_set) {
    cudaFuncSetAttribute(sv_kernel<NW, MT, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    attr_set = true;
  }
  dim3 grid(n_tot / BR, (unsigned)S);
  sv_kernel<NW, MT, ST><<<grid, NW * 32, SMEM, at::cuda::getCurrentCUDAStream()>>>(
      (const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)w.data_ptr(), (float*)ws.data_ptr(),
      (int*)cnt.data_ptr(), (__nv_bfloat16*)out_b.data_ptr(), (float*)out_f.data_ptr(), m, K, n_tot, (int)n_bf,
      (int)(K / 64 / S));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}}

void sv_run(torch::Tensor x, torch::Tensor w, torch::Tensor ws, torch::Tensor cnt, torch::Tensor out_b,
            torch::Tensor out_f, int64_t kid, int64_t n_bf, int64_t S) {
  switch (kid) {
    case 0: sv_launch<8, 1, 4>(x, w, ws, cnt, out_b, out_f, n_bf, S); break;
    default: TORCH_CHECK(false, "sv: kid");
  }
}

void sv_split(torch::Tensor in, torch::Tensor out_b, torch::Tensor out_f, int64_t n_bf, int64_t nr) {
  const int m = (int)in.size(0);
  TORCH_CHECK(in.size(1) == n_bf + 2 * nr, "sv_split: width");
  const int tot = m * (int)(n_bf + nr);
  const int blocks = (tot + 255) / 256 < 1024 ? (tot + 255) / 256 : 1024;
  sv_split_kernel<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      (const float*)in.data_ptr(), (__nv_bfloat16*)out_b.data_ptr(), (float*)out_f.data_ptr(), m, (int)n_bf, (int)nr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
