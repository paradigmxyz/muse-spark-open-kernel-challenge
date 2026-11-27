// Complete-layer CUDA glue. Native libraries own dense/attention/FP4 GEMMs.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <vector>
using T = torch::Tensor;
using B = __nv_bfloat16;
__device__ float f(B x) { return __bfloat162float(x); }
__device__ B b(float x) { return __float2bfloat16_rn(x); }
__device__ float sum(float x) {
  __shared__ float s[32];
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  for (int d = 16; d; d /= 2)
    x += __shfl_down_sync(0xffffffff, x, d);
  if (!lane)
    s[warp] = x;
  __syncthreads();
  x = threadIdx.x < blockDim.x / 32 ? s[lane] : 0;
  if (!warp)
    for (int d = 16; d; d /= 2)
      x += __shfl_down_sync(0xffffffff, x, d);
  if (!threadIdx.x)
    s[0] = x;
  __syncthreads();
  float result = s[0];
  __syncthreads();
  return result;
}
// Eight-lane/head QK adaptation from vjeux/okc-2026 f35a41ee, Apache-2.0.
// See vendor/vjeux_prefill/{PROVENANCE.json,LICENSE}. Changes: valid subgroup
// shuffle masks, explicit BF16 query rounding, same timed RoPE as H15, GPU scales.
__device__ __forceinline__ uint32_t qk_e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint2 qk_pack8(const float (&x)[8]) {
  return make_uint2(qk_e4m3x2(x[0], x[1]) | (qk_e4m3x2(x[2], x[3]) << 16),
                    qk_e4m3x2(x[4], x[5]) | (qk_e4m3x2(x[6], x[7]) << 16));
}
__device__ __forceinline__ void qk_load8(const __nv_bfloat16 *p, float (&x)[8]) {
  const uint4 v = *reinterpret_cast<const uint4 *>(p);
  const __nv_bfloat162 *h = reinterpret_cast<const __nv_bfloat162 *>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(h[i]);
    x[2 * i] = f.x;
    x[2 * i + 1] = f.y;
  }
}
template <bool ROPE>
__device__ __forceinline__ void qk_norm_rope8(float (&x)[8], const float *cs, const float *sn, int d0) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    ss += x[i] * x[i];
  const unsigned mask = 0xffu << ((threadIdx.x & 31) & ~7);
  ss += __shfl_xor_sync(mask, ss, 1, 8);
  ss += __shfl_xor_sync(mask, ss, 2, 8);
  ss += __shfl_xor_sync(mask, ss, 4, 8);
  const float r = rsqrtf(ss / 64.f + 1e-5f);
#pragma unroll
  for (int i = 0; i < 8; ++i)
    x[i] *= r;
  if constexpr (ROPE) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float c = cs[d0 / 2 + j], s = sn[d0 / 2 + j];
      const float e = x[2 * j], o = x[2 * j + 1];
      x[2 * j] = e * c - o * s;
      x[2 * j + 1] = e * s + o * c;
    }
  }
}
template <bool ROPE>
__global__ void __launch_bounds__(128)
    qk_prep_kernel(const __nv_bfloat16 *__restrict__ qkv, const int64_t *__restrict__ pos,
                   const int64_t *__restrict__ loc, float theta, uint8_t *__restrict__ q8, uint8_t *__restrict__ kc,
                   uint8_t *__restrict__ vc, const float *__restrict__ ksc, const float *__restrict__ vsc) {
  __shared__ float s_cos[32], s_sin[32];
  const int t = blockIdx.x, tid = threadIdx.x;
  float pf = 0.f;
  if (ROPE && tid < 32)
    pf = (float)pos[t]; // positions / cache rows are inputs, not the predecessor's results
  const long long lrow = tid < 32 ? (long long)loc[t] : 0;
  if constexpr (ROPE) {
    if (tid < 32) {
      const float ang = __fmul_rn(pf, powf(theta, -(float)tid / 32.f));
      sincosf(ang, s_sin + tid, s_cos + tid);
    }
    __syncthreads();
  }
  const __nv_bfloat16 *row = qkv + (size_t)t * 2304;
  const int d0 = (tid & 7) * 8;
  {
    float x[8];
    qk_load8(row + (tid >> 3) * 64 + d0, x);
    qk_norm_rope8<ROPE>(x, s_cos, s_sin, d0);
    // Required normalized-query BF16 intermediate before permitted FP8 rounding.
#pragma unroll
    for (int i = 0; i < 8; ++i)
      x[i] = f(b(x[i]));
    *reinterpret_cast<uint2 *>(q8 + (size_t)t * 1024 + (tid >> 3) * 64 + d0) = qk_pack8(x);
  }
  if (tid < 16) { // k heads 0, 1 (the 8-lane groups of the reduction stay within one head)
    float x[8];
    qk_load8(row + 1024 + (tid >> 3) * 64 + d0, x);
    qk_norm_rope8<ROPE>(x, s_cos, s_sin, d0);
    {
      const float ks = *ksc;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        x[i] = __fdiv_rn(x[i], ks);
    }
    *reinterpret_cast<uint2 *>(kc + lrow * 128 + (tid >> 3) * 64 + d0) = qk_pack8(x);
  } else if (tid < 32) { // v: no norm
    float x[8];
    const int dv = (tid - 16) * 8;
    qk_load8(row + 1152 + dv, x);
    {
      const float vs = *vsc;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        x[i] = __fdiv_rn(x[i], vs);
    }
    *reinterpret_cast<uint2 *>(vc + lrow * 128 + dv) = qk_pack8(x);
  }
}

template <typename Id>
__global__ void route_positions(const Id *ids, int *local, int *pos, int *count, int n, int offset) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const int id = int(ids[i]) - offset;
    const int e = (unsigned)id < 32u ? id : -1;
    local[i] = e;
    pos[i] = e >= 0 ? atomicAdd(count + e, 1) : -1;
  }
}
__global__ void decode_norm_kernel(const B *x, const B *effective_gain, B *out) {
  const int row = blockIdx.x;
  float values[4], gain[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) gain[j] = f(effective_gain[threadIdx.x + j * 1024]);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  float ss = 0.f;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    values[j] = f(x[(size_t)row * 4096 + threadIdx.x + j * 1024]);
    ss += values[j] * values[j];
  }
  const float inv = rsqrtf(sum(ss) * (1.f / 4096.f) + 1e-5f);
  #pragma unroll
  for (int j = 0; j < 4; ++j)
    out[(size_t)row * 4096 + threadIdx.x + j * 1024] = b(values[j] * inv * gain[j]);
}
cudaStream_t stream() { return at::cuda::getCurrentCUDAStream(); }
std::vector<T> qk(T x, T kc, T vc, T pos, T loc, T ks, T vs, double theta) {
  c10::cuda::CUDAGuard g(x.device());
  auto q = torch::empty({x.size(0), 16, 64}, x.options().dtype(torch::kFloat8_e4m3fn));
  if (theta > 0.)
    qk_prep_kernel<true><<<x.size(0), 128, 0, stream()>>>(
        (B *)x.data_ptr(), pos.data_ptr<int64_t>(), loc.data_ptr<int64_t>(), theta, (unsigned char *)q.data_ptr(),
        (unsigned char *)kc.data_ptr(), (unsigned char *)vc.data_ptr(), ks.data_ptr<float>(), vs.data_ptr<float>());
  else
    qk_prep_kernel<false><<<x.size(0), 128, 0, stream()>>>(
        (B *)x.data_ptr(), pos.data_ptr<int64_t>(), loc.data_ptr<int64_t>(), theta, (unsigned char *)q.data_ptr(),
        (unsigned char *)kc.data_ptr(), (unsigned char *)vc.data_ptr(), ks.data_ptr<float>(), vs.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q};
}
std::vector<T> positions_local(T ids, int offset) {
  TORCH_CHECK(ids.is_contiguous() && ids.is_cuda());
  auto opts = ids.options().dtype(torch::kInt32);
  auto local = torch::empty(ids.sizes(), opts), pos = torch::empty(ids.sizes(), opts);
  auto count = torch::zeros({32}, opts);
  const int blocks = (ids.numel() + 255) / 256;
  if (ids.scalar_type() == at::kInt)
    route_positions<<<blocks, 256, 0, stream()>>>(ids.data_ptr<int>(), local.data_ptr<int>(), pos.data_ptr<int>(), count.data_ptr<int>(), ids.numel(), offset);
  else if (ids.scalar_type() == at::kLong)
    route_positions<<<blocks, 256, 0, stream()>>>(ids.data_ptr<int64_t>(), local.data_ptr<int>(), pos.data_ptr<int>(), count.data_ptr<int>(), ids.numel(), offset);
  else TORCH_CHECK(false, "route ids must be int32 or int64");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {local, pos, count};
}

T decode_norm(T x, T effective_gain) {
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.size(1) == 4096);
  auto out = torch::empty_like(x);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(x.size(0)); cfg.blockDim = dim3(1024); cfg.stream = stream();
  cudaLaunchAttribute attr = {};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr; cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, decode_norm_kernel, (B *)x.data_ptr(),
      (B *)effective_gain.data_ptr(), (B *)out.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("qk", &qk);
  m.def("positions_local", &positions_local);
  m.def("decode_norm", &decode_norm);
}
