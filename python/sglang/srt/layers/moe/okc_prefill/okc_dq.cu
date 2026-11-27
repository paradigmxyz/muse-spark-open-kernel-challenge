// okc_dq: exact NVFP4 (Marlin layout) -> dense BF16 [N, K] expert weights, for the prefill grouped GEMM. sm_90a, no tensor cores.
// Input is SGLang's own Marlin-repacked tensors (see okc_nvfp4/layout.py):
//   q  int32 [E, K/16, N*2]   one 16x64 tile = 32 lanes x 4 words (int4 per lane); lane = 4g + t; word w; nibble j (low first):
//                             k = 16 kt + 2t + J_K[j], n = 64 nt + 16 w + g + J_N[j], J_K = (0,8,0,8,1,9,1,9), J_N = (0,0,8,8,0,0,8,8)
//   s  u8   [E, K/16, N]      processed block scales: byte of feature n at 64 nt + 4 (p/4) + sigma[p%4], p = 8 (n%8) + (n%64)/8,
//                             sigma = (0,2,1,3); the kernel's scale*128 as bf16 bits is ((b&0x80)<<7)|((b&0x7F)<<4)
// Output W[z][n][k] = e2m1(code) * scale (global scale excluded). The product has at most 6 significant bits, so it is exact in BF16
// (only products below 2^-126 after Marlin's 2^-119 compensation differ from Marlin's flushed-to-subnormal decode; none occur for
// scale >= 2^-6 and such weights are below 2^-18 of the tensor maximum).
// One CTA = (128 k) x (64 n) x one expert of the list `ids`: coalesced int4 loads, smem transpose, 16-byte coalesced stores.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace okcdq {

constexpr int KT = 8;            // 16-wide k tiles per CTA (one per warp)
constexpr int KB = KT * 16;      // 128 k per CTA
constexpr int NB = 64;           // n per CTA (one Marlin tile column)
constexpr int PITCH = KB + 8;    // smem row pitch in bf16 (272 B: 16 B aligned, conflict-free tile writes)
constexpr int THREADS = KT * 32;

__device__ __forceinline__ float e2m1_mag(uint32_t c) {  // c: 3 low bits of the nibble
  const uint32_t e = (c >> 1) & 3u, m = c & 1u;
  return e == 0u ? 0.5f * (float)m : (1.0f + 0.5f * (float)m) * (float)(1u << (e - 1u));
}

// byte offset, inside one tile's 64 scale bytes, of the scale of the tile-local output feature nl (0..63)
__device__ __forceinline__ int scale_pos(int nl) {
  const int p = 8 * (nl & 7) + (nl >> 3);
  const int r = p & 3;
  return 4 * (p >> 2) + (r == 1 ? 2 : (r == 2 ? 1 : r));
}

__device__ __forceinline__ uint32_t bf16_bits(float v) {  // v is exactly representable in bf16
  const __nv_bfloat16 h = __float2bfloat16_rn(v);
  return (uint32_t)__bfloat16_as_ushort(h);
}

// grid (K/KB, N/64, nz); block 256. q [E, K/16, N*2], s [E, K/16, N], ids [nz], out [nz, N, K]
__global__ void __launch_bounds__(THREADS) dq_kernel(const int4* __restrict__ q, const uint8_t* __restrict__ s,
                                                     const int* __restrict__ ids, __nv_bfloat16* __restrict__ out, int N, int K) {
  __shared__ __align__(16) __nv_bfloat16 tile[NB * PITCH];
  const int tid = threadIdx.x, kl = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int nt = blockIdx.y, zi = blockIdx.z;
  const int kt_all = K / 16, nt_all = N / NB;
  const int kt = blockIdx.x * KT + kl;
  const size_t e = (size_t)ids[zi];
  // phase 1: this thread owns lane `lane` of tile (kt, nt): 4 words = 32 nibbles
  const int4 wq = q[((e * kt_all + kt) * nt_all + nt) * 32 + lane];  // int4 index: row (kt) * nt_all * 32 lanes + nt * 32 + lane
  const uint8_t* sp = s + (e * kt_all + kt) * (size_t)N + (size_t)nt * NB;
  const uint32_t words[4] = {(uint32_t)wq.x, (uint32_t)wq.y, (uint32_t)wq.z, (uint32_t)wq.w};
#pragma unroll
  for (int w = 0; w < 4; ++w) {
#pragma unroll
    for (int jn = 0; jn < 2; ++jn) {
      const int nl = 16 * w + g + 8 * jn;
      const uint32_t b = sp[scale_pos(nl)];
      const float sc = __uint_as_float((((b & 0x80u) << 7) | ((b & 0x7Fu) << 4)) << 16) * 0.0078125f;  // (scale*128) / 128
#pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        // nibbles j = 2*jn + kb (k = 2t + 8*kb) and j + 4 (k + 1): adjacent k of one row -> one 32-bit smem store
        const int j = 2 * jn + kb;
        const uint32_t c0 = (words[w] >> (4 * j)) & 0xFu, c1 = (words[w] >> (4 * (j + 4))) & 0xFu;
        const float v0 = ((c0 & 8u) ? -1.f : 1.f) * e2m1_mag(c0 & 7u) * sc;
        const float v1 = ((c1 & 8u) ? -1.f : 1.f) * e2m1_mag(c1 & 7u) * sc;
        *reinterpret_cast<uint32_t*>(&tile[nl * PITCH + kl * 16 + 2 * t + 8 * kb]) = bf16_bits(v0) | (bf16_bits(v1) << 16);
      }
    }
  }
  __syncthreads();
  // phase 2: 64 rows x 128 k bf16 = 1024 16-byte chunks, 4 per thread
  __nv_bfloat16* ob = out + ((size_t)zi * N + (size_t)nt * NB) * K + (size_t)blockIdx.x * KB;
#pragma unroll
  for (int it = 0; it < (NB * KB / 8) / THREADS; ++it) {
    const int c = it * THREADS + tid, row = c >> 4, col8 = c & 15;
    *reinterpret_cast<uint4*>(ob + (size_t)row * K + col8 * 8) = *reinterpret_cast<const uint4*>(&tile[row * PITCH + col8 * 8]);
  }
}

}  // namespace okcdq

// q int32 [E, K/16, N*2] (Marlin), s uint8 [E, K/16, N], ids int32 [nz] (0 <= id < E), out bf16 [>=nz, N, K]
void okc_dq_run(torch::Tensor q, torch::Tensor s, torch::Tensor ids, torch::Tensor out) {
  using namespace okcdq;
  TORCH_CHECK(q.is_cuda() && s.is_cuda() && ids.is_cuda() && out.is_cuda(), "okc_dq: CUDA tensors only");
  TORCH_CHECK(q.scalar_type() == at::kInt && s.scalar_type() == at::kByte && ids.scalar_type() == at::kInt &&
                  out.scalar_type() == at::kBFloat16, "okc_dq: dtypes");
  TORCH_CHECK(q.is_contiguous() && s.is_contiguous() && ids.is_contiguous() && out.is_contiguous(), "okc_dq: contiguous");
  TORCH_CHECK(q.dim() == 3 && s.dim() == 3 && out.dim() == 3, "okc_dq: ranks");
  const int64_t E = q.size(0), K = q.size(1) * 16, N = q.size(2) / 2;
  TORCH_CHECK(q.size(2) == 2 * N && N % NB == 0 && K % KB == 0, "okc_dq: N must be a multiple of 64 and K of 128");
  TORCH_CHECK(s.size(0) == E && s.size(1) == K / 16 && s.size(2) == N, "okc_dq: scale shape");
  const int64_t nz = ids.numel();
  TORCH_CHECK(nz >= 1 && nz <= 65535 && out.size(0) >= nz && out.size(1) == N && out.size(2) == K, "okc_dq: output shape");
  TORCH_CHECK(N / NB <= 65535 && K / KB <= 2147483647LL, "okc_dq: grid");
  TORCH_CHECK(((uintptr_t)q.data_ptr() & 15) == 0 && ((uintptr_t)out.data_ptr() & 15) == 0, "okc_dq: 16-byte alignment");
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  dq_kernel<<<dim3((unsigned)(K / KB), (unsigned)(N / NB), (unsigned)nz), THREADS, 0, st>>>(
      reinterpret_cast<const int4*>(q.data_ptr()), reinterpret_cast<const uint8_t*>(s.data_ptr()), ids.data_ptr<int>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)N, (int)K);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "okc_dq: launch failed");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run", &okc_dq_run, "okc_dq: Marlin NVFP4 -> dense bf16"); }
