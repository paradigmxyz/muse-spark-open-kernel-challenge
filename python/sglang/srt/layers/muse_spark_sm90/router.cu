// Muse Spark router logits at <= 8 tokens on SM90: out[T, E] = x[T, K] @ W[E, K]^T with FP32 inputs and weights.
// Exact FP32 products and FP32 sums at every T (no TF32 operand rounding), so the logits are at least as precise as
// stock's F.linear whichever cuBLAS kernel it picks; only the FP32 summation order differs.
// Grid: (E / 8 experts, KP K-parts); block: 8 warps, one expert per warp; the x part is staged in smem.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

template <int T>
__global__ void __launch_bounds__(256) router_part_kernel(const float* __restrict__ x, const float* __restrict__ W,
                                                          float* __restrict__ part, int K, int E, int KPART) {
  extern __shared__ float xs[];  // [T][KPART]
  const int e0 = blockIdx.x * 8, kp = blockIdx.y, k0 = kp * KPART;
  for (int i = threadIdx.x; i < T * KPART / 4; i += blockDim.x) {
    const int t = i / (KPART / 4), j = i % (KPART / 4);
    reinterpret_cast<float4*>(xs + t * KPART)[j] = reinterpret_cast<const float4*>(x + (size_t)t * K + k0)[j];
  }
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, e = e0 + warp;
  if (e >= E) return;
  float acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = 0.f;
  const float4* wr = reinterpret_cast<const float4*>(W + (size_t)e * K + k0);
  for (int j = lane; j < KPART / 4; j += 32) {
    const float4 w = __ldg(wr + j);
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const float4 v = reinterpret_cast<const float4*>(xs + t * KPART)[j];
      acc[t] = fmaf(w.x, v.x, acc[t]); acc[t] = fmaf(w.y, v.y, acc[t]);
      acc[t] = fmaf(w.z, v.z, acc[t]); acc[t] = fmaf(w.w, v.w, acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < T; ++t) {
    float v = acc[t];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) part[((size_t)kp * T + t) * E + e] = v;
  }
}

__global__ void router_sum_kernel(const float* __restrict__ part, float* __restrict__ out, int n, int KP) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float s = 0.f;
  for (int p = 0; p < KP; ++p) s += part[(size_t)p * n + i];
  out[i] = s;
}

template <int T>
static void launch(torch::Tensor x, torch::Tensor W, torch::Tensor part, torch::Tensor out, int KP) {
  const int K = x.size(1), E = W.size(0), KPART = K / KP;
  auto st = at::cuda::getCurrentCUDAStream();
  const int smem = T * KPART * 4;
  auto k = router_part_kernel<T>;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024); attr = true; }
  k<<<dim3((E + 7) / 8, KP), 256, smem, st>>>(x.data_ptr<float>(), W.data_ptr<float>(), part.data_ptr<float>(), K, E, KPART);
  const int n = T * E;
  router_sum_kernel<<<(n + 255) / 256, 256, 0, st>>>(part.data_ptr<float>(), out.data_ptr<float>(), n, KP);
}

// x [T, K] fp32 (T <= 8, padded rows allowed), W [E, K] fp32, part [KP, T, E], out [T, E]
void router_fp32(torch::Tensor x, torch::Tensor W, torch::Tensor part, torch::Tensor out, int64_t KP) {
  const int T = x.size(0);
  TORCH_CHECK(T >= 1 && T <= 8 && x.size(1) % (KP * 4) == 0, "router_fp32: shape");
#define R(T_) if (T == T_) return launch<T_>(x, W, part, out, (int)KP);
  R(1) R(2) R(3) R(4) R(5) R(6) R(7) R(8)
#undef R
  TORCH_CHECK(false, "router_fp32: unsupported");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("router_fp32", torch::wrap_pybind_function(router_fp32), "router_fp32");
}
