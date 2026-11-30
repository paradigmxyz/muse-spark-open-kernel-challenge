// Extracted from muse_official_router.py; original attributions and license notices remain there.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

template <int ROWS, int MMAX>
__global__ void __launch_bounds__(256) rgemv_kernel(const float* __restrict__ W, const float* __restrict__ x,
                                                    float* __restrict__ out, int M, int N) {
  constexpr int K = 8192;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  float4 w[ROWS][8];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4* p = reinterpret_cast<const float4*>(W + (size_t)(r0 + r) * K + j * 2048 + tid * 8);
      w[r][2 * j] = __ldg(p); w[r][2 * j + 1] = __ldg(p + 1);
    }
  float acc[ROWS][MMAX];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int t = 0; t < MMAX; ++t) acc[r][t] = 0.f;
#pragma unroll
  for (int t = 0; t < MMAX; ++t) {
    if (t >= M) break;
    float4 xv[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4* p = reinterpret_cast<const float4*>(x + (size_t)t * K + j * 2048 + tid * 8);
      xv[2 * j] = __ldg(p); xv[2 * j + 1] = __ldg(p + 1);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4 u = xv[2 * j], z = xv[2 * j + 1];
      float xf[8] = {u.x, u.y, u.z, u.w, z.x, z.y, z.z, z.w};
#pragma unroll
      for (int r = 0; r < ROWS; ++r) {
        const float4 a = w[r][2 * j], b = w[r][2 * j + 1];
        float v = acc[r][t];
        v = fmaf(a.x, xf[0], v); v = fmaf(a.y, xf[1], v); v = fmaf(a.z, xf[2], v); v = fmaf(a.w, xf[3], v);
        v = fmaf(b.x, xf[4], v); v = fmaf(b.y, xf[5], v); v = fmaf(b.z, xf[6], v); v = fmaf(b.w, xf[7], v);
        acc[r][t] = v;
      }
    }
  }
  __shared__ float red[ROWS][MMAX][8];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int t = 0; t < MMAX; ++t) {
      float v = acc[r][t];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][t][warp] = v;
    }
  __syncthreads();
  if (tid < ROWS * MMAX) {
    const int r = tid / MMAX, t = tid % MMAX;
    if (t < M) {
      float v = 0.f;
#pragma unroll
      for (int q = 0; q < 8; ++q) v += red[r][t][q];
      out[(size_t)t * N + r0 + r] = v;
    }
  }
}

int64_t public_rgemv_fp32_input(int64_t wp,int64_t xp,int64_t yp,int64_t stream,int m,int query){
 if(m<1 || m>8)return -1;
 if(query){
  cudaFuncAttributes a;
  auto rc=m==1?cudaFuncGetAttributes(&a,rgemv_kernel<1,1>):cudaFuncGetAttributes(&a,rgemv_kernel<1,8>);
  if(rc)return -(1000+rc);
  return (int64_t)a.numRegs*1000000+a.localSizeBytes;
 }
 if(m==1)rgemv_kernel<1,1><<<256,256,0,(cudaStream_t)stream>>>((const float*)wp,(const float*)xp,(float*)yp,m,256);
 else rgemv_kernel<1,8><<<256,256,0,(cudaStream_t)stream>>>((const float*)wp,(const float*)xp,(float*)yp,m,256);
 return cudaGetLastError();
}
