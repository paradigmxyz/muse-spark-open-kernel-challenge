// BF16 dense projections of Muse Spark at decode / DFlash verify sizes on SM90: out[T, N] = x[T, K] @ w[N, K]^T for
// 1 <= T <= 128, BF16 in and out with FP32 accumulation, as cuBLAS. One launch: G clusters of S CTAs, each CTA streams
// 64 weight rows over 1/S of K through an 8-stage TMA ring into wgmma (the 64 rows are operand A, the 128 tokens N).
// The activation box is T rows tall: the tile's rows past T keep whatever the shared memory held, and their products
// are never stored. The cluster then sums its S FP32 partials in DSMEM in rank order and rounds once to BF16: no
// global partials and no second kernel, and a row's bits depend on neither T nor the other rows.
//
// From the qkvbig kernel of https://github.com/NathenFernandes/muse-bf16-proj (submission.py sha256
// 111630ff363e5988ca57f28434a2e1a7e9c1d524079c64727b52c6aa287dcb44, tt_v14_qkv_QKVBIG_CUDA), under the MIT License:
//
// MIT License
//
// Copyright (c) 2026 Nathen Fernandes
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// Changed for SGLang: N and K are template parameters in place of 2304 and 8192; the build's switches are fixed at the
// original's config 0 (one producer warpgroup, swap-AB, wait_group 2, DSMEM push reduce, stmatrix stores, no
// profiling), so only that path is kept; the activation box holds the T real rows, where the original zero-fills a
// 128-row box; ported to tvm-ffi and load_jit.

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <cudaTypedefs.h>
#include <cuda_bf16.h>

namespace sglang {

namespace device::dense_cluster {

#define QD __device__ __forceinline__
QD uint32_t q_addr(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
QD void q_init(uint32_t p, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" ::"r"(p), "r"(n) : "memory");
}
QD void q_expect(uint32_t p, int n) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" ::"r"(p), "r"(n) : "memory");
}
QD void q_wait(uint32_t p, int phase) {
  asm volatile(
      "{.reg .pred p; L: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%0],%1; @!p bra L;}" ::"r"(p),
      "r"(phase)
      : "memory");
}
QD uint32_t q_map(uint32_t p, int rank) {
  uint32_t d;
  asm("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(d) : "r"(p), "r"(rank));
  return d;
}
QD void q_push(uint32_t p, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0],{%1,%2,%3,%4},[%5];" ::"r"(p),
               "f"(v.x),
               "f"(v.y),
               "f"(v.z),
               "f"(v.w),
               "r"(b)
               : "memory");
}
QD uint64_t q_desc(uint32_t p) {
  return uint64_t((p & 0x3ffff) >> 4) | (uint64_t(64) << 32) | (uint64_t(1) << 62);
}
QD void q_tma(uint32_t p, const void* tm, int k, int r, uint32_t b, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0],[%1,{%2,%3}],[%4],%5;" ::"r"(p),
      "l"(tm),
      "r"(k),
      "r"(r),
      "r"(b),
      "l"(policy)
      : "memory");
}
#define Q8(i)                                                                                                 \
  "+f"(a[i]), "+f"(a[i + 1]), "+f"(a[i + 2]), "+f"(a[i + 3]), "+f"(a[i + 4]), "+f"(a[i + 5]), "+f"(a[i + 6]), \
      "+f"(a[i + 7])
QD void q_mma_128(float* a, uint64_t x, uint64_t w) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,"
      "%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,"
      "%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, "
      "0;"
      : Q8(0), Q8(8), Q8(16), Q8(24), Q8(32), Q8(40), Q8(48), Q8(56)
      : "l"(x), "l"(w));
}
#undef Q8

// Config 0's NR 64, TM 128, ST 8, PIPE 539, RED 5 (MIT text above), with N and K free and N = 64 G.
template <int N, int K, int G, int S>
__global__ __launch_bounds__(256) void dense_cluster_kernel(
    const __grid_constant__ CUtensorMap tw, const __grid_constant__ CUtensorMap tx, __nv_bfloat16* out, int m) {
  constexpr int NR = 64, TM = 128, ST = 8, KB = K / 64, LR = (N + G - 1) / G, WB = NR * 128, XB = TM * 128,
                SB = WB + XB;
  constexpr int NV = NR * TM / 4, OWN = ((NV / 128 + S - 1) / S) * 128;
  constexpr int RB = ST * SB + ST * 16, RECV = RB + 16;
  static_assert(
      K % 64 == 0 && N == G * NR && S > 1, "dense_cluster: K a multiple of 64, N = 64 G, clusters of 2 or more");
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, lane = tid & 31, rank = blockIdx.x % S, group = blockIdx.x / S;
  const int tok = blockIdx.y * TM, row = group * N / G;
  const int kb = KB * rank / S, nkb = KB * (rank + 1) / S - kb, own = ((NV / 128 + S - 1 - rank) / S) * 128;
  const uint32_t base = q_addr(sm), bars = base + ST * SB, empty = bars + ST * 8, rb = base + RB;
  uint64_t pw, px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  auto load = [&](int i) {
    const int stage = i % ST;
    q_expect(bars + stage * 8, (LR + m) * 128);
    q_tma(base + stage * SB, &tw, (kb + i) * 64, group * LR, bars + stage * 8, pw);
    q_tma(base + stage * SB + WB, &tx, (kb + i) * 64, tok, bars + stage * 8, px);
  };
  if (tid == 128) {
#pragma unroll
    for (int i = 0; i < ST; i++) {
      q_init(bars + i * 8, 1);
      q_init(empty + i * 8, 4);
    }
    q_init(rb, 1);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#pragma unroll
    for (int i = 0; i < ST; i++)
      if (i < nkb) load(i);
  }
  __syncthreads();
  if (tid == 128) {
    q_expect(rb, (S - 1) * own * 16);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (tid >= 128) {
    if (tid == 128)
      for (int i = ST; i < nkb; i++) {
        q_wait(empty + (i % ST) * 8, ((i / ST) - 1) & 1);
        load(i);
      }
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  float a[NR];
#pragma unroll
  for (int j = 0; j < NR; j++)
    asm volatile("mov.b32 %0, 0;" : "=f"(a[j]));
#pragma unroll 1
  for (int i = 0; i < nkb; i++) {
    const int stage = i % ST;
    q_wait(bars + stage * 8, (i / ST) & 1);
#pragma unroll
    for (int j = 0; j < NR; j++)
      asm volatile("" : "+f"(a[j])::"memory");
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int k = 0; k < 4; k++) {
      uint64_t dx = q_desc(base + stage * SB + WB + k * 32), dw = q_desc(base + stage * SB + k * 32);
      q_mma_128(a, dw, dx);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(2) : "memory");
#pragma unroll
    for (int j = 0; j < NR; j++)
      asm volatile("" : "+f"(a[j])::"memory");
    int done = i - 2;
    if (done >= 0 && done + ST < nkb) {
      if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" ::"r"(empty + (done % ST) * 8) : "memory");
    }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
  for (int j = 0; j < TM / 8; j++) {
    int dst = j % S, local = (j / S) * 128 + tid, slot = rank - (rank > dst);
    if (dst != rank)
      q_push(
          q_map(base + RECV + (slot * OWN + local) * 16, dst),
          make_float4(a[4 * j], a[4 * j + 1], a[4 * j + 2], a[4 * j + 3]),
          q_map(rb, dst));
  }
  q_wait(rb, 0);
#pragma unroll
  for (int j = 0; j < TM / 8; j++)
    if (j % S == rank) {
      float4 sum = make_float4(0, 0, 0, 0);
#pragma unroll
      for (int r = 0; r < S; r++) {
        float4 z = r == rank ? make_float4(a[4 * j], a[4 * j + 1], a[4 * j + 2], a[4 * j + 3])
                             : *(float4*)(sm + RECV + ((r - (r > rank)) * OWN + (j / S) * 128 + tid) * 16);
        sum.x += z.x;
        sum.y += z.y;
        sum.z += z.z;
        sum.w += z.w;
      }
      a[4 * j] = sum.x;
      a[4 * j + 1] = sum.y;
      a[4 * j + 2] = sum.z;
      a[4 * j + 3] = sum.w;
    }
  asm volatile("bar.sync 1,128;" ::: "memory");
#pragma unroll
  for (int j = 0; j < TM / 8; j++)
    if (j % S == rank) {
      __nv_bfloat162 lo = __floats2bfloat162_rn(a[4 * j], a[4 * j + 1]),
                     hi = __floats2bfloat162_rn(a[4 * j + 2], a[4 * j + 3]);
      int rr = (tid / 32) * 16 + ((tid % 16) / 8) * 8, cc = 8 * j + tid % 8;
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" ::"r"(base + 2 * (cc * 72 + rr)),
                   "r"(*(uint32_t*)&lo),
                   "r"(*(uint32_t*)&hi)
                   : "memory");
    }
  asm volatile("bar.sync 1,128;" ::: "memory");
  for (int q = tid; q < (own / 128) * 64; q += 128) {
    int token = (rank + (q / 64) * S) * 8 + (q / 8) % 8, rr = (q % 8) * 8;
    if (tok + token < m)
      *(uint4*)(out + (tok + token) * N + row + rr) = *(uint4*)((__nv_bfloat16*)sm + token * 72 + rr);
  }
}
#undef QD

}  // namespace device::dense_cluster

namespace host::dense_cluster {

// A failed CUDA call also leaves its error as this thread's last error, which the next launch anywhere (PyTorch's
// included) would report as its own: clear it before throwing, so that a caller that catches the failure can keep
// cuBLAS and go on.
inline void check_cuda(cudaError_t error, DebugInfo location = {}) {
  if (error != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    RuntimeDeviceCheck(error, location);
  }
}

// A row-major BF16 [rows, cols] matrix read in boxes of box_rows x 64 elements, in the 128-byte swizzle wgmma reads.
inline CUtensorMap encode_tile(const void* base, uint64_t cols, uint64_t rows, uint32_t box_rows) {
  CUtensorMap map;
  const uint64_t dims[2] = {cols, rows};
  const uint64_t strides[1] = {cols * 2};
  const uint32_t box[2] = {64, box_rows};
  const uint32_t elem_stride[2] = {1, 1};
  const CUresult status = cuTensorMapEncodeTiled(
      &map,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      2,
      const_cast<void*>(base),
      dims,
      strides,
      box,
      elem_stride,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (status != CUDA_SUCCESS) static_cast<void>(cudaGetLastError());  // see check_cuda
  CHECK_HOST(status == CUDA_SUCCESS) << "cuTensorMapEncodeTiled failed: " << static_cast<int>(status);
  return map;
}

template <int N, int K, int G, int S>
void launch(const void* x, const void* w, void* out, int m, DLDevice device) {
  // The ring, its barriers and the receive slots of S - 1 peers: at most 229,520 B.
  constexpr int kSmem = 8 * (64 + 128) * 128 + 8 * 16 + 16 + (S - 1) * ((16 + S - 1) / S) * 128 * 16;
  const auto kernel = device::dense_cluster::dense_cluster_kernel<N, K, G, S>;
  check_cuda(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
  cudaLaunchAttribute cluster{};
  cluster.id = cudaLaunchAttributeClusterDimension;
  cluster.val.clusterDim = {S, 1, 1};
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(G * S);
  config.blockDim = dim3(256);
  config.dynamicSmemBytes = kSmem;
  config.stream = LaunchKernel::resolve_device(device);
  config.attrs = &cluster;
  config.numAttrs = 1;
  const CUtensorMap tw = encode_tile(w, K, N, 64), tx = encode_tile(x, K, m, m);
  check_cuda(cudaLaunchKernelEx(&config, kernel, tw, tx, static_cast<bf16_t*>(out), m));
}

}  // namespace host::dense_cluster

/**
 * \brief out = x @ w^T in BF16 with FP32 accumulation; see the top of this file.
 *
 * \param x    [T, K] bf16, 1 <= T <= 128
 * \param w    [N, K] bf16, one of the four shapes below
 * \param out  [T, N] bf16
 */
void muse_spark_dense_cluster(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView out) {
  using namespace host;
  using host::dense_cluster::launch;

  auto T = SymbolicSize{"num_tokens"};
  auto N = SymbolicSize{"n"};
  auto K = SymbolicSize{"k"};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();
  TensorMatcher({T, K}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(x);
  TensorMatcher({N, K}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(w);
  TensorMatcher({T, N}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(out);
  const int m = static_cast<int>(T.unwrap()), n = static_cast<int>(N.unwrap()), k = static_cast<int>(K.unwrap());
  CHECK_HOST(1 <= m && m <= 128) << "dense cluster kernel takes 1 to 128 tokens, not " << m;
  // The driver-API encoder needs this thread's context current, which a runtime call guarantees.
  int current_device;
  host::dense_cluster::check_cuda(cudaGetDevice(&current_device));
  const DLDevice device = device_.unwrap();
  const void *xp = x.data_ptr(), *wp = w.data_ptr();
  // G x S per shape, measured on H200: the original's config 0 at the target QKV gate, then the best configs found
  // for the unpooler and pooler slices and the draft's QKV (a TP8 rank's shapes).
  if (n == 2304 && k == 8192) return launch<2304, 8192, 36, 3>(xp, wp, out.data_ptr(), m, device);
  if (n == 1024 && k == 4096) return launch<1024, 4096, 16, 4>(xp, wp, out.data_ptr(), m, device);
  if (n == 512 && k == 8192) return launch<512, 8192, 8, 8>(xp, wp, out.data_ptr(), m, device);
  if (n == 1280 && k == 8192) return launch<1280, 8192, 20, 5>(xp, wp, out.data_ptr(), m, device);
  CHECK_HOST(false) << "dense cluster kernel has no config for " << n << " x " << k;
}

}  // namespace sglang
