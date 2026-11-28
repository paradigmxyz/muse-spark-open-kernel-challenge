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
// Derived from Nathen Fernandes's v18 dense-projection kernels (MIT), by way of team maxgrev's router kernel
// (muse_spark_router.cu, from its muse_bf16_proj submission v078). Modified by team maxgrev (Muse Spark Open Kernel
// Challenge, Nov 2026): one BF16 weight in place of the router's hi / lo pair, a BF16 output, any K and N that are
// multiples of 64; the SGLang glue (muse_spark_small_gemm.py) picks a config by shape and token count. Patch D3yb (Nov 16):
// programmatic dependent launch: the first ring stages' weight tiles are read before griddepcontrol.wait; x and the output wait for it.
//
// y [m, n] = x [m, k] @ w [n, k]^T in BF16 with FP32 sums, for few rows of x (decode and verify steps). A cluster of S CTAs
// splits K; each CTA streams its share of a 64-row weight tile and of x by TMA into a ring of ST stages and multiplies with
// wgmma (weight rows are M, tokens are N = BN); the partial sums meet in distributed shared memory and add in rank order.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdlib.h>
#define SG __device__ __forceinline__
SG uint32_t sg_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
SG void sg_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(n) : "memory"); }
SG void sg_expect(uint32_t b, int n) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(n) : "memory");
}
SG void sg_wait(uint32_t b, int ph) {
  asm volatile("{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra wait; }"
               ::"r"(b), "r"(ph) : "memory");
}
SG uint32_t sg_map(uint32_t a, int r) {
  uint32_t b;
  asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(b) : "r"(a), "r"(r));
  return b;
}
SG void sg_push(uint32_t d, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];"
               ::"r"(d), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(b) : "memory");
}
SG void sg_add(float4& a, float4 b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
SG uint64_t sg_desc(uint32_t a) { return (uint64_t)((a & 0x3ffff) >> 4) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62); }
SG void sg_tma(uint32_t dst, const void* tm, int k, int r, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2,%3}], [%4];"
               ::"r"(dst), "l"(tm), "r"(k), "r"(r), "r"(bar) : "memory");
}
#define SG_D8(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3]), "+f"(d[i + 4]), "+f"(d[i + 5]), "+f"(d[i + 6]), "+f"(d[i + 7])
SG void sg_mma(float (&d)[4], uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, %4, %5, 1, 1, 1, 0, 0;"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(a), "l"(b));
}
SG void sg_mma(float (&d)[8], uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, 1, 1, 1, 0, 0;"
               : SG_D8(0)
               : "l"(a), "l"(b));
}
SG void sg_mma(float (&d)[16], uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {"
               "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
               "}, %16, %17, 1, 1, 1, 0, 0;"
               : SG_D8(0), SG_D8(8)
               : "l"(a), "l"(b));
}
SG void sg_mma(float (&d)[32], uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {"
               "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
               "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
               "}, %32, %33, 1, 1, 1, 0, 0;"
               : SG_D8(0), SG_D8(8), SG_D8(16), SG_D8(24)
               : "l"(a), "l"(b));
}
template <int BN, int S, int ST, int PIPE>
__global__ __launch_bounds__((PIPE & 2) ? 256 : 128) void sg_kernel(const __grid_constant__ CUtensorMap tw,
                                                                   const __grid_constant__ CUtensorMap tx,
                                                                   __nv_bfloat16* out, int m, int ldo, int nkb) {
  constexpr int WB = 64 * 128, XB = BN * 128, SB = WB + XB;
  constexpr int NV = 64 * BN / 4, OWN = NV / S;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, lane = tid & 31, rank = blockIdx.x % S;
  const int row = blockIdx.x / S * 64, tok = blockIdx.y * BN, kb = rank * nkb;
  const uint32_t base = sg_smem(sm), bars = base + ST * SB, empty = bars + ST * 8;
  const uint32_t rb = (empty + ((PIPE & 2) ? ST * 8 : 0) + 15) & ~15u, recv = rb + 16;
  auto load = [&](int i) {
    const int st = i % ST;
    const uint32_t b = bars + st * 8, d = base + st * SB;
    sg_expect(b, SB);
    sg_tma(d, &tw, (kb + i) * 64, row, b);
    sg_tma(d + WB, &tx, (kb + i) * 64, tok, b);
  };
  const bool issuer = tid == ((PIPE & 2) ? 128 : 0);
  if (issuer) {
#pragma unroll
    for (int i = 0; i < ST; i++) {
      sg_init(bars + i * 8, 1);
      if constexpr (PIPE & 2) sg_init(empty + i * 8, 4);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    for (int i = 0; i < ST && i < nkb; i++) {
      const uint32_t b = bars + (i % ST) * 8, d = base + (i % ST) * SB;
      sg_expect(b, SB);
      sg_tma(d, &tw, (kb + i) * 64, row, b);
    }
    if constexpr (S > 1) {
      sg_init(rb, 1);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      sg_expect(rb, (S - 1) * OWN * 16);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (issuer) {
    for (int i = 0; i < ST && i < nkb; i++) sg_tma(base + (i % ST) * SB + WB, &tx, (kb + i) * 64, tok, bars + (i % ST) * 8);
  }
  __syncthreads();
  if constexpr (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if constexpr (PIPE & 2) {
    if (tid >= 128) {
      if (tid == 128) {
        for (int i = ST; i < nkb; i++) {
          sg_wait(empty + (i % ST) * 8, ((i / ST) - 1) & 1);
          load(i);
        }
      }
      if constexpr (S > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      return;
    }
  }
  float acc[BN / 2];
#pragma unroll
  for (int j = 0; j < BN / 2; j++) acc[j] = 0.f;
  int prev = 0;
#pragma unroll 1
  for (int i = 0; i < nkb; i++) {
    const int st = i % ST;
    sg_wait(bars + st * 8, (i / ST) & 1);
    const uint32_t w = base + st * SB, x = w + WB;
#pragma unroll
    for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(acc[j])::"memory");
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int q = 0; q < 4; q++) sg_mma(acc, sg_desc(w + q * 32), sg_desc(x + q * 32));
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    if constexpr (PIPE & 1) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
    for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(acc[j])::"memory");
    if constexpr (PIPE & 2) {
      if constexpr (PIPE & 1) {
        if (i > 0 && prev + ST < nkb && lane == 0)
          asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty + (prev % ST) * 8) : "memory");
      } else {
        if (i + ST < nkb && lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty + st * 8) : "memory");
      }
    } else if constexpr (PIPE & 1) {
      if (i > 0 && prev + ST < nkb && tid == 0) load(prev + ST);
    } else {
      if (i + ST < nkb && tid == 0) load(i + ST);
    }
    prev = i;
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  auto emit = [&](int v, float4 z) {
    const int t = v % 128, j = v / 128, ln = t & 31, wr = t >> 5;
    const int ar = wr * 16 + (ln >> 2), bc = j * 8 + (ln & 3) * 2;
    const float vv[4] = {z.x, z.y, z.z, z.w};
#pragma unroll
    for (int c = 0; c < 4; c++) {
      const int tr = tok + bc + (c & 1);
      if (tr < m) out[(int64_t)tr * ldo + row + ar + (c / 2) * 8] = __float2bfloat16_rn(vv[c]);
    }
  };
  if constexpr (S == 1) {
#pragma unroll
    for (int j = 0; j < BN / 8; j++) emit(j * 128 + tid, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));
  } else {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
    for (int j = 0; j < BN / 8; j++) {
      const int v = j * 128 + tid, dst = v / OWN, local = v % OWN;
      const float4 val = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
      const uint32_t addr = recv + (rank * OWN + local) * 16;
      if (dst == rank) *(float4*)(sm + (addr - base)) = val;
      else sg_push(sg_map(addr, dst), val, sg_map(rb, dst));
    }
    if constexpr (PIPE & 2) asm volatile("bar.sync 1, 128;" ::: "memory");
    else __syncthreads();
    sg_wait(rb, 0);
    for (int t = tid; t < OWN; t += 128) {
      float4 sum = make_float4(0, 0, 0, 0);
#pragma unroll
      for (int r = 0; r < S; r++) sg_add(sum, *(float4*)(sm + recv - base + (r * OWN + t) * 16));
      emit(rank * OWN + t, sum);
    }
  }
}
typedef CUresult (*SG_Encode)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static int sg_map_host(CUtensorMap* tm, int64_t p, int inner, int outer, int ld, int box) {
  static SG_Encode enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&enc, 12000, cudaEnableDefault, &q) != cudaSuccess || !enc)
      return -100;
  }
  cuuint64_t dims[2] = {(uint64_t)inner, (uint64_t)outer}, stride[1] = {(uint64_t)ld * 2};
  cuuint32_t sz[2] = {64, (uint32_t)box}, es[2] = {1, 1};
  return (int)enc(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)p, dims, stride, sz, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
static int g_sg_pdl = 1;
template <int BN, int S, int ST, int PIPE>
static int sg_launch_t(int64_t w, int n, int k, int ldw, int64_t x, int ldx, int64_t out, int ldo, int m, int64_t stream) {
  constexpr int bytes = ST * (64 + BN) * 128 + ST * 8 * ((PIPE & 2) ? 2 : 1) + 48 + (S > 1 ? 64 * BN * 4 : 0);
  if (n % 64 || k % (64 * S) || m < 1) return -98;
  auto fn = sg_kernel<BN, S, ST, PIPE>;
  static bool configured = false;
  if (!configured) {
    cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (e != cudaSuccess) return -(int)e;
    e = cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (e != cudaSuccess) return -(int)e;
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(n / 64 * S, (m + BN - 1) / BN, 1);
  cfg.blockDim = dim3((PIPE & 2) ? 256 : 128);
  cfg.dynamicSmemBytes = bytes;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[2];
  int na = 0;
  if (S > 1) {
    attr[na].id = cudaLaunchAttributeClusterDimension;
    attr[na].val.clusterDim = {S, 1, 1};
    na++;
  }
  const bool pdl = g_sg_pdl == 1;
  if (pdl) {
    attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[na].val.programmaticStreamSerializationAllowed = 1;
    na++;
  }
  if (na) {
    cfg.attrs = attr;
    cfg.numAttrs = na;
  }
  CUtensorMap tw, tx;
  int e = sg_map_host(&tw, w, k, n, ldw, 64);
  if (e) return e;
  e = sg_map_host(&tx, x, k, m, ldx, BN);
  if (e) return e;
  cudaError_t err = cudaLaunchKernelEx(&cfg, fn, tw, tx, (__nv_bfloat16*)out, m, ldo, k / 64 / S);
  if (err != cudaSuccess && pdl) {
    (void)cudaGetLastError();
    g_sg_pdl = 0;
    cfg.numAttrs = na - 1;
    err = cudaLaunchKernelEx(&cfg, fn, tw, tx, (__nv_bfloat16*)out, m, ldo, k / 64 / S);
  }
  return err == cudaSuccess ? 0 : (int)err;
}
int sg_launch(int id, int64_t w, int n, int k, int ldw, int64_t x, int ldx, int64_t out, int ldo, int m, int64_t stream) {
  switch (id) {
    case 0: return sg_launch_t<8, 16, 4, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream);
    case 1: return sg_launch_t<8, 8, 4, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream);
    case 2: return sg_launch_t<16, 16, 4, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream);
    case 3: return sg_launch_t<16, 8, 4, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream);
    case 4: return sg_launch_t<32, 16, 4, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream);
    case 5: return sg_launch_t<32, 8, 4, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream);
    case 6: return sg_launch_t<32, 4, 4, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream);
    case 7: return sg_launch_t<64, 4, 8, 3>(w, n, k, ldw, x, ldx, out, ldo, m, stream);
    case 8: return sg_launch_t<64, 2, 8, 3>(w, n, k, ldw, x, ldx, out, ldo, m, stream);
    default: return -99;
  }
}
