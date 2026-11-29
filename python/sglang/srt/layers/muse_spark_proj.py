# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 vjeux
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Derived from vjeux/okc-2026 commit f35a41ee1c13, muse_bf16_proj.py: the sk2 ring kernel (zk below) and the router GEMM rk.
#
# Changes to the derived code (2026-10-30): zk reads stock's BF16 row-major tensor in place (2-D TMA boxes + ldmatrix, no 12-bit copy, no escapes); rf is new
# (router T <= 8, FP32 activations and weights as stock); rk ring depth.
"""Muse Spark projections over stock weights on SM90, routed by (N, K, T); other shapes keep stock's GEMM."""

from __future__ import annotations

import hashlib
import logging
import threading
from typing import Any, Optional

import torch
from torch.utils.cpp_extension import load_inline

from sglang.srt.layers.muse_spark_switches import (
    MUSE_SPARK_PDL_CHAIN,
    MUSE_SPARK_SLICE_ENABLED,
    MUSE_SPARK_SLICE_POOLER_T,
    MUSE_SPARK_SLICE_UNPOOLER_T,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)

logger = logging.getLogger(__name__)

# PDL chain: (N, K) -> (weight stages before the wait, T range for +100); 99: plain launch, dependents may start early.
_PDL_LINKS = {
    (2304, 8192): (2, 9, 32),
    (8192, 1024): (2, 1, 0),
    (1024, 4096): (2, 1, 32),
}
# Slice only: this rank's column slice, at T where zk beats cuBLAS.
_SLICE_ZK = [(16, 1, 1, 8, 2, 4, 2), (32, 1, 1, 4, 2, 4, 2), (64, 1, 1, 4, 2, 3, 1)]
_SLICE_ROUTES = {
    **{
        (512, 8192, T): ("zk", 3 if T <= 8 else 9 if T <= 16 else 10)
        for T in range(1, 33)
    },
    **{
        (1024, 4096, T): ("zk", 9 if T <= 16 else 10 if T <= 32 else 11)
        for T in range(9, 65)
    },
}
_RF_S, _RF_WK = 4, 8  # rf (T <= 8): K splits per 16-row cluster, warps
# rk (T > 8): T -> (K splits, ring stages); one grid size per token-tile count.
_RK = {
    t: (
        (16, 6, 5, 4)[(t - 1) // 64],
        4 if t in (40, 64, 80, 96, 112, 128, 144, 160) else 3,
    )
    for t in [*range(9, 65), *range(72, 257, 8)]
}
_ZK_INSTANCES = [
    (8, 3, 1, 4, 2, 6, 1),
    (8, 2, 2, 2, 2, 3, 1),
    (8, 4, 1, 4, 1, 4, 1),
    (8, 1, 1, 8, 2, 4, 2),
    (16, 3, 1, 4, 2, 5, 1),
    (16, 2, 2, 2, 2, 3, 1),
    (16, 4, 1, 4, 1, 4, 1),
    (32, 3, 1, 4, 2, 3, 1),
    (32, 2, 2, 2, 2, 3, 1),
]  # (tokr, NT, NWR, WSK, UPW, NSTAGE, NACC)
# (N, K) -> [(T values, ("zk", instance))]; other shapes and T keep stock's GEMM.
_ROUTE_RUNS = {
    (2304, 8192): [
        (range(1, 9), ("zk", 0)),
        (range(9, 17), ("zk", 4)),
        (range(17, 33), ("zk", 7)),
    ],
    (8192, 1024): [
        (range(1, 9), ("zk", 2)),
        (range(9, 17), ("zk", 6)),
    ],
    (1024, 4096): [(range(1, 9), ("zk", 3))],
}


_ROUTES = {
    (n, k, t): route
    for (n, k), runs in _ROUTE_RUNS.items()
    for ts, route in runs
    for t in ts
}

_CPP = r"""#include <torch/extension.h>
void zk(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t cfg, int64_t pdl);
void zn(torch::Tensor w, torch::Tensor x, torch::Tensor out, double eps);
void rf(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t s, int64_t wk, int64_t pdl);
void rk(torch::Tensor Wh, torch::Tensor Wl, torch::Tensor x, torch::Tensor out, int64_t S, torch::Tensor zc, int64_t qs);
"""
_Z_CUDA = r"""
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#define ZD __device__ __forceinline__
ZD void z_ldx4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
ZD void z_ldx2(uint32_t a, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(a));
}
ZD void z_mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
ZD void z_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(b), "r"(n) : "memory"); }
ZD bool z_test(uint32_t b, uint32_t p) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(b), "r"(p) : "memory");
  return ok != 0;
}
ZD void z_wait(uint32_t b, uint32_t p) { while (!z_test(b, p)) {} }
ZD void z_wait_sleep(uint32_t b, uint32_t p) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(b), "r"(p), "r"(0x989680u) : "memory");
  } while (!ok);
}
ZD void z_arrive(uint32_t b) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}\n" :: "r"(b) : "memory"); }
ZD void z_expect(uint32_t b, uint32_t n) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\n}\n" :: "r"(b), "r"(n) : "memory"); }
ZD void z_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
ZD void z_tma3(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
               :: "r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
static PFN_cuTensorMapEncodeTiled_v12000 z_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q; void* p = nullptr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
    TORCH_CHECK(p != nullptr, "cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
static CUtensorMap z_map3(const void* ptr, uint64_t rows, uint64_t k, uint32_t box_rows, uint32_t units) {
  CUtensorMap mp;
  cuuint64_t dims[3] = {64, rows, k / 64}; cuuint64_t strides[2] = {k * 2, 128}; cuuint32_t box[3] = {64, box_rows, units}; cuuint32_t es[3] = {1, 1, 1};
  CUresult r = z_encode()(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                          CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return mp;
}

template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, int NACC, bool PK>
__global__ void __launch_bounds__((NWR * WSK + 1) * 32, 1)
zk_kernel(const __grid_constant__ CUtensorMap wmap, const __grid_constant__ CUtensorMap xmap, __nv_bfloat16* __restrict__ out, int M, int N, int K, int pdl) {
  constexpr int NW = NWR * WSK, NC = NW * 32, R = NWR * NT * 8, UPS = WSK * UPW;
  constexpr int WBY = UPS * R * 128, XBY = UPS * TOKR * 128, SST = ((XBY + WBY) + 1023) & ~1023;
  constexpr int TOKS = 16 * MT, RP = R + ((40 - (R % 32)) % 32);
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * SST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE;
  const uint32_t zrow = bars + 16 * NSTAGE;
  const int Mb = PK ? M : TOKR;
  const uint32_t XU = (uint32_t)Mb * 128u, XBYr = UPS * XU;
  float* red = reinterpret_cast<float*>(gbase);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, cta = blockIdx.x;
  const int nst = K / (UPS * 64);
  const int P = pdl % 100 > 0 && pdl != 99 ? min(pdl % 100, min(NSTAGE, nst)) : 1;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&wmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    for (int i = 0; i < P; ++i) z_init(full0 + 8 * i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int i = 0; i < P; ++i) { z_expect(full0 + 8 * i, XBYr + WBY); z_tma3(sbase + i * SST + XBY, &wmap, full0 + 8 * i, 0, cta * R, i * UPS); }
    if (pdl && pdl != 99) asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int i = 0; i < P; ++i) z_tma3(sbase + i * SST, &xmap, full0 + 8 * i, 0, 0, i * UPS);
    for (int i = 0; i < NSTAGE; ++i) { if (i >= P) z_init(full0 + 8 * i, 1); z_init(empty0 + 8 * i, NW); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if constexpr (PK) { if (tid < 32) reinterpret_cast<uint32_t*>(gbase + NSTAGE * SST + 16 * NSTAGE)[tid] = 0u; }
  __syncthreads();
  if (pdl && pdl != 99) asm volatile("griddepcontrol.wait;" ::: "memory");
  if (warp == NW) {
    if (pdl >= 100) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (lane == 0) {
      for (int st = P; st < nst; ++st) {
        const int slot = st % NSTAGE;
        if (st >= NSTAGE) z_wait_sleep(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
        const uint32_t s0 = sbase + slot * SST;
        z_expect(full0 + 8 * slot, XBYr + WBY);
        z_tma3(s0 + XBY, &wmap, full0 + 8 * slot, 0, cta * R, st * UPS);
        z_tma3(s0, &xmap, full0 + 8 * slot, 0, 0, st * UPS);
      }
    }
    return;
  }
  const int wr = warp / WSK, wk = warp % WSK, g = lane >> 2, t4 = lane & 3, q = lane >> 3, chi = q >> 1;
  int trow[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) trow[mt] = TOKR >= 16 ? mt * 16 + (lane & 7) + 8 * (q & 1) : (lane & 7);
  float acc[NACC][MT][NT][4];
#pragma unroll
  for (int c = 0; c < NACC; ++c)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) acc[c][mt][nt][0] = acc[c][mt][nt][1] = acc[c][mt][nt][2] = acc[c][mt][nt][3] = 0.f;
  for (int st = 0; st < nst; ++st) {
    const int slot = st % NSTAGE;
    z_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    const uint32_t s0 = sbase + slot * SST;
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) {
      const int ui = wk * UPW + uu;
      const uint32_t xt = s0 + ui * XU, wt = s0 + XBY + ui * R * 128;
      uint32_t b[NT][8];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const uint32_t ra = wt + ((wr * NT + nt) * 8 + (lane & 7)) * 128;
#pragma unroll
        for (int j = 0; j < 4; ++j) z_ldx2(ra + (((2 * j + ((lane >> 3) & 1)) ^ (lane & 7)) << 4), b[nt][2 * j], b[nt][2 * j + 1]);
      }
      uint32_t a[4][MT][4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
          z_ldx4((PK && trow[mt] >= M) ? zrow : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4), a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
      if (UPW == 1 && uu == 0) { __syncwarp(); if (lane == 0) z_arrive(empty0 + 8 * slot); }
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt)
            z_mma(acc[(uu * 4 + j) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], b[nt][2 * j], b[nt][2 * j + 1]);
    }
    if (UPW > 1) { __syncwarp(); if (lane == 0) z_arrive(empty0 + 8 * slot); }
  }
  if (pdl > 0 && pdl < 100) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  z_bar(1, NC);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int row = (wr * NT + nt) * 8 + 2 * t4, tok = mt * 16 + g;
      float* r0 = red + (wk * TOKS + tok) * RP + row;
      float v[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        v[e] = acc[0][mt][nt][e];
#pragma unroll
        for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];
      }
      *reinterpret_cast<float2*>(r0) = make_float2(v[0], v[1]);
      *reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(v[2], v[3]);
    }
  z_bar(1, NC);
  constexpr int R4 = R / 4;
  for (int idx = tid; idx < R4 * M; idx += NC) {
    const int tt = idx / R4, row = (idx - tt * R4) * 4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < WSK; ++w) {
      const float4 p = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
      v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
    }
    __nv_bfloat16* o = out + (size_t)tt * N + cta * R + row;
    __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
    uint2 pk;
    pk.x = *reinterpret_cast<uint32_t*>(&lo);
    pk.y = *reinterpret_cast<uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(o) = pk;
  }
}
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, int NACC>
static void zk_launch(const at::Tensor& W, const at::Tensor& x, at::Tensor& out, int pdl) {
  constexpr int NW = NWR * WSK, R = NWR * NT * 8, UPS = WSK * UPW;
  constexpr int SST = ((UPS * TOKR * 128 + UPS * R * 128) + 1023) & ~1023;
  const int M = x.size(0), N = out.size(1), K = x.size(1);
  const size_t smem = 1024 + (size_t)NSTAGE * SST + 16 * NSTAGE + 128;
  auto go = [&](auto pkc) {
    constexpr bool PK = decltype(pkc)::value;
    auto kern = zk_kernel<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE, NACC, PK>;
    static bool attr = false;
    if (!attr) {
      int dev = 0, smax = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&smax, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
      cudaFuncAttributes fa; cudaFuncGetAttributes(&fa, kern);
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smax - (int)fa.sharedSizeBytes);
      attr = true;
    }
    CUtensorMap wm = z_map3(W.data_ptr(), (uint64_t)N, (uint64_t)K, R, UPS);
    CUtensorMap xm = z_map3(x.data_ptr(), (uint64_t)M, (uint64_t)K, PK ? (uint32_t)M : (uint32_t)TOKR, UPS);
    if (pdl > 0 && pdl != 99) {
      cudaLaunchConfig_t lc = {};
      lc.gridDim = dim3(N / R); lc.blockDim = dim3((NW + 1) * 32); lc.dynamicSmemBytes = smem; lc.stream = at::cuda::getCurrentCUDAStream();
      cudaLaunchAttribute a_[1];
      a_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; a_[0].val.programmaticStreamSerializationAllowed = 1;
      lc.attrs = a_; lc.numAttrs = 1;
      C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, wm, xm, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, N, K, pdl));
      return;
    }
    kern<<<N / R, (NW + 1) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(wm, xm, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, N, K, pdl);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  };
  if (TOKR == 8 || M < TOKR) go(std::true_type{}); else go(std::false_type{});
}
__global__ void __launch_bounds__(128, 1)
zn_kernel(const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, float eps) {
  extern __shared__ float wsum[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint4 wv[4], xv[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) wv[j] = reinterpret_cast<const uint4*>(w)[tid + j * 128];
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)blockIdx.x * 4096);
#pragma unroll
  for (int j = 0; j < 4; ++j) xv[j] = xr[tid + j * 128];
  float xf[4][8], sum = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t* u = reinterpret_cast<const uint32_t*>(&xv[j]);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[e]));
      xf[j][2 * e] = f.x; xf[j][2 * e + 1] = f.y;
      sum += f.x * f.x + f.y * f.y;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  if (lane == 0) wsum[warp] = sum;
  __syncthreads();
  const float g = rsqrtf((wsum[0] + wsum[1] + wsum[2] + wsum[3]) / 4096.f + eps);
  __nv_bfloat16* or_ = out + (size_t)blockIdx.x * 4096;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t* u = reinterpret_cast<const uint32_t*>(&wv[j]);
    uint4 v;
    uint32_t* d = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[e]));
      const __nv_bfloat162 r = __floats2bfloat162_rn(xf[j][2 * e] * g * f.x, xf[j][2 * e + 1] * g * f.y);
      d[e] = *reinterpret_cast<const uint32_t*>(&r);
    }
    reinterpret_cast<uint4*>(or_)[tid + j * 128] = v;
  }
}
void zn(at::Tensor w, at::Tensor x, at::Tensor out, double eps) {
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3((unsigned)x.size(0)); lc.blockDim = dim3(128); lc.dynamicSmemBytes = 16; lc.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute a_[1];
  a_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; a_[0].val.programmaticStreamSerializationAllowed = 1;
  lc.attrs = a_; lc.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, zn_kernel, reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps));
}
void zk(at::Tensor W, at::Tensor x, at::Tensor out, int64_t cfg, int64_t pdl) {
  @@ZK_DISPATCH@@
  TORCH_CHECK(false, "zk: no config ", cfg);
}

template <int S, int WK>
__global__ void __launch_bounds__(WK * 32, 1) rf_kernel(const __grid_constant__ CUtensorMap xmap, const float* __restrict__ W, float* __restrict__ out, int M, int pdl) {
  constexpr int KR = 8192 / S, KW = KR / WK, KL = KW / 2, ST = KL / 4, MM = 8, P = 4;
  extern __shared__ __align__(16) unsigned char sm[];
  float* xs = reinterpret_cast<float*>(sm);
  float* part = xs + MM * KR;
  constexpr int NV = MM * 16;
  float4* recv = reinterpret_cast<float4*>(part + WK * NV);
  const uint32_t base = (uint32_t)__cvta_generic_to_shared(sm);
  const uint32_t xbar = (uint32_t)__cvta_generic_to_shared(recv + S * (NV / 4 / P) ), rb = xbar + 8;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, rank = blockIdx.x % S, cl = blockIdx.x / S;
  const int row0 = cl * 16, r = lane >> 1;
  float4 w[ST];
#pragma unroll
  for (int i = 0; i < ST; ++i) {
    const float* p = W + (size_t)(row0 + r) * 8192 + rank * KR + warp * KW + (lane & 1) * KL + i * 4;
    asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(w[i].x), "=f"(w[i].y), "=f"(w[i].z), "=f"(w[i].w) : "l"(p));
  }
  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(xbar) : "memory");
    if (rank < P) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(rb) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(xbar), "r"(M * KR * 4) : "memory");
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
                 :: "r"(base), "l"(&xmap), "r"(xbar), "r"(0), "r"(0), "r"(rank * KR / 256) : "memory");
    if (rank < P) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(rb), "r"(S * (NV / 4 / P) * M * 16 / MM) : "memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  { uint32_t ok; do { asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(xbar) : "memory"); } while (!ok); }
  float acc[MM];
#pragma unroll
  for (int t = 0; t < MM; ++t) acc[t] = 0.f;
  const int kw = warp * KW;
  const uint32_t xl = base + (kw / 256) * (M * 1024) + (kw % 256 + (lane & 1) * KL) * 4;
#pragma unroll
  for (int t = 0; t < MM; ++t) {
    if (t >= M) break;
    const uint32_t xt = xl + t * 1024;
#pragma unroll
    for (int i = 0; i < ST; ++i) {
      float4 xv;
      asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(xv.x), "=f"(xv.y), "=f"(xv.z), "=f"(xv.w) : "r"(xt + i * 16));
      acc[t] = fmaf(w[i].x, xv.x, acc[t]); acc[t] = fmaf(w[i].y, xv.y, acc[t]); acc[t] = fmaf(w[i].z, xv.z, acc[t]); acc[t] = fmaf(w[i].w, xv.w, acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < MM; ++t) {
    if (t >= M) break;
    const float v = acc[t] + __shfl_xor_sync(0xffffffffu, acc[t], 1);
    if (!(lane & 1)) part[(warp * MM + t) * 16 + r] = v;
  }
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  constexpr int OWN = NV / 4 / P;
  for (int v = tid; v < M * 4; v += WK * 32) {
    const int t = v >> 2, q = v & 3;
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k = 0; k < WK; ++k) {
      const float4 p = *reinterpret_cast<const float4*>(part + (k * MM + t) * 16 + q * 4);
      s.x += p.x; s.y += p.y; s.z += p.z; s.w += p.w;
    }
    const int dst = v % P, local = v / P;
    uint32_t d, b;
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(recv + rank * OWN + local);
    asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(dst));
    asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(b) : "r"(rb), "r"(dst));
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" :: "r"(d), "f"(s.x), "f"(s.y), "f"(s.z), "f"(s.w), "r"(b) : "memory");
  }
  if (rank < P) {
    const int own = (M * 4 + P - 1 - rank) / P;
    if (tid < own) {
      uint32_t ok; do { asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(rb) : "memory"); } while (!ok);
      float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int k = 0; k < S; ++k) { const float4 p = recv[k * OWN + tid]; s.x += p.x; s.y += p.y; s.z += p.z; s.w += p.w; }
      const int v = tid * P + rank, t = v >> 2, q = v & 3;
      *reinterpret_cast<float4*>(out + (size_t)t * 256 + row0 + q * 4) = s;
    }
  }
}
template <int S, int WK>
static void rf_launch(const at::Tensor& W, const at::Tensor& x, at::Tensor& out, int pdl) {
  const int M = x.size(0);
  constexpr int KR = 8192 / S, MM = 8, NV = MM * 16, P = 4, OWN = NV / 4 / P;
  const size_t smem = MM * KR * 4 + WK * NV * 4 + S * OWN * 16 + 16 + 16;
  auto kern = rf_kernel<S, WK>;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); attr = true; }
  CUtensorMap xm;
  cuuint64_t dims[3] = {256, (uint64_t)M, 32}; cuuint64_t strides[2] = {8192 * 4, 256 * 4}; cuuint32_t box[3] = {256, (cuuint32_t)M, (cuuint32_t)(KR / 256)}; cuuint32_t es[3] = {1, 1, 1};
  CUresult r = z_encode()(&xm, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 3, const_cast<void*>(x.data_ptr()), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                          CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "rf map: ", (int)r);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(16 * S); cfg.blockDim = dim3(WK * 32); cfg.dynamicSmemBytes = smem; cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at_[2]; at_[0].id = cudaLaunchAttributeClusterDimension; at_[0].val.clusterDim = {S, 1, 1}; cfg.attrs = at_; cfg.numAttrs = 1;
  if (pdl) { at_[1].id = cudaLaunchAttributeProgrammaticStreamSerialization; at_[1].val.programmaticStreamSerializationAllowed = 1; cfg.numAttrs = 2; }
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, xm, W.data_ptr<float>(), out.data_ptr<float>(), M, pdl));
}
void rf(at::Tensor W, at::Tensor x, at::Tensor out, int64_t s, int64_t wk, int64_t pdl) {
  TORCH_CHECK(W.size(0) == 256 && W.size(1) == 8192 && x.size(1) == 8192 && x.size(0) <= 8, "rf: shape");
  TORCH_CHECK(s == 4 && wk == 8, "rf: no config");
  return rf_launch<4, 8>(W, x, out, (int)pdl);
}
"""
_RK_CUDA = r"""
__device__ __forceinline__ uint64_t rk_desc(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | (1ull << 62);
}
__device__ __forceinline__ void rk_mbar_init(uint32_t bar, uint32_t cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt)); }
__device__ __forceinline__ void rk_mbar_expect(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void rk_mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
__device__ __forceinline__ void rk_mbar_wait(uint32_t bar, uint32_t ph) {
  asm volatile("{\n.reg .pred P1;\nRKW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra RKW_%=;\n}\n" :: "r"(bar), "r"(ph) : "memory");
}
__device__ __forceinline__ void rk_tma2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void rk_wgmma(float d[4][8], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0;\n"
               : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]), "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]),
                 "+f"(d[1][7]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]),
                 "+f"(d[3][6]), "+f"(d[3][7])
               : "l"(da), "l"(db));
}

template <int QS>
__global__ void __launch_bounds__(192, 1) rk_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapL, const __grid_constant__ CUtensorMap mapX,
                                                     float* __restrict__ out, int M, int S, int ntt, unsigned long long* __restrict__ zcnt) {
  constexpr int BM = 64, BN = 64, NJ = 4;
  constexpr int W_BYTES = 2 * BM * 128, ST = W_BYTES + BN * 128;
  extern __shared__ __align__(1024) unsigned char rk_smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(rk_smem);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  const uint32_t fullb = sbase + QS * ST, emptyb = fullb + 8 * QS, zbar = emptyb + 8 * QS;
  const int rt = blockIdx.x & 3, tt = (blockIdx.x >> 2) % ntt, sp = (blockIdx.x >> 2) / ntt;
  const int kb0 = (sp * 128) / S, nk = ((sp + 1) * 128) / S - kb0;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapL) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < QS; ++i) { rk_mbar_init(fullb + 8 * i, 1); rk_mbar_init(emptyb + 8 * i, 1); }
    rk_mbar_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == 5) {
    unsigned long long target = 0;  // 64-bit: an int32 count wraps after ~2^31 / grid launches
    if (lane == 0) {
      unsigned long long v;
      asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(zcnt) : "memory");
      target = (v / gridDim.x + 1) * gridDim.x;
    }
    const int n4 = M * 64;
    const int per = (n4 + (int)gridDim.x - 1) / (int)gridDim.x;
    const int z0 = blockIdx.x * per, z1 = min(n4, z0 + per);
    for (int i = z0 + lane; i < z1; i += 32) reinterpret_cast<float4*>(out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncwarp();
    if (lane == 0) {
      asm volatile("red.release.gpu.global.add.u64 [%0], 1;" :: "l"(zcnt) : "memory");
      unsigned long long t0, t1;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
      for (;;) {
        unsigned long long v;
        asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(zcnt) : "memory");
        if (v >= target) break;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        if (t1 - t0 > 60000000000ull) __trap();
        __nanosleep(128);
      }
      rk_mbar_arrive(zbar);
    }
    return;
  }
  if (warp == 4) {
    if (lane == 0) {
      for (int i = 0; i < nk; ++i) {
        const int s = i % QS;
        if (i >= QS) rk_mbar_wait(emptyb + 8 * s, ((i / QS) - 1) & 1);
        const uint32_t fb = fullb + 8 * s, st = sbase + s * ST;
        rk_mbar_expect(fb, ST);
        const int kb = kb0 + i;
        rk_tma2d(st, &mapW, fb, kb * 64, rt * BM);
        rk_tma2d(st + BM * 128, &mapL, fb, kb * 64, rt * BM);
        rk_tma2d(st + W_BYTES, &mapX, fb, kb * 64, tt * BN);
      }
    }
    return;
  }
  float d[NJ][8];
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) d[j][e] = 0.f;
  for (int i = 0; i < nk; ++i) {
    const int s = i % QS;
    rk_mbar_wait(fullb + 8 * s, (i / QS) & 1);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    const uint32_t a = sbase + s * ST, b = a + W_BYTES;
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      rk_wgmma(d, rk_desc(a + 32 * k16), rk_desc(b + 32 * k16));
      rk_wgmma(d, rk_desc(a + BM * 128 + 32 * k16), rk_desc(b + 32 * k16));
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    if (i > 0 && tid == 0) rk_mbar_arrive(emptyb + 8 * ((i - 1) % QS));
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+f"(d[j][e]) :: "memory");
  constexpr int TP = 68;
  float* T = reinterpret_cast<float*>(rk_smem + (sbase - sraw));
  const int rl = (tid >> 5) * 16 + ((tid & 31) >> 2);
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int cl = j * 16 + h * 8 + (tid & 3) * 2;
      T[cl * TP + rl] = d[j][4 * h]; T[cl * TP + rl + 8] = d[j][4 * h + 2];
      T[(cl + 1) * TP + rl] = d[j][4 * h + 1]; T[(cl + 1) * TP + rl + 8] = d[j][4 * h + 3];
    }
  asm volatile("bar.sync 1, 128;" ::: "memory");
  rk_mbar_wait(zbar, 0);
  for (int idx = tid; idx < BN * 16; idx += 128) {
    const int tk = idx >> 4, qd = idx & 15;
    const int c = tt * BN + tk;
    if (c < M) {
      const float4 v = *reinterpret_cast<const float4*>(T + tk * TP + qd * 4);
      asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(out + (size_t)c * 256 + rt * BM + qd * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
  }
}
static CUtensorMap rk_map(const void* ptr, uint64_t rows, uint64_t cols) {
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows}; cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {64, 64}; cuuint32_t estr[2] = {1, 1};
  CUresult r = z_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "rk: cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}
template <int QS> static void rk_t(at::Tensor Wh, at::Tensor Wl, at::Tensor x, at::Tensor out, int64_t S, at::Tensor zc) {
  const int M = x.size(0);
  TORCH_CHECK(Wh.size(0) == 256 && Wh.size(1) == 8192 && Wl.size(0) == 256 && Wl.size(1) == 8192 && x.size(1) == 8192 && M >= 1 && M <= 256, "rk: shape");
  const int ntt = (M + 63) / 64;
  const int grid = 4 * ntt * (int)S;
  static int nsm = 0;
  if (!nsm) { int dev = 0; C10_CUDA_CHECK(cudaGetDevice(&dev)); C10_CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev)); }
  TORCH_CHECK(grid <= nsm, "rk: grid ", grid, " exceeds the SM count ", nsm, " (every CTA must be resident: one per SM)");
  const CUtensorMap mw = rk_map(Wh.data_ptr(), 256, 8192), ml = rk_map(Wl.data_ptr(), 256, 8192), mx = rk_map(x.data_ptr(), M, 8192);
  const int smem = 1024 + QS * 24576 + 8 * (2 * QS + 1) + 64;
  static bool attr = false;
  if (!attr) { C10_CUDA_CHECK(cudaFuncSetAttribute(rk_kernel<QS>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  rk_kernel<QS><<<grid, 192, smem, at::cuda::getCurrentCUDAStream()>>>(mw, ml, mx, out.data_ptr<float>(), M, (int)S, ntt, reinterpret_cast<unsigned long long*>(zc.data_ptr<int64_t>()) + ntt);
  C10_CUDA_CHECK(cudaGetLastError());
}

void rk(at::Tensor Wh, at::Tensor Wl, at::Tensor x, at::Tensor out, int64_t S, at::Tensor zc, int64_t qs) {
  if (qs == 3) return rk_t<3>(Wh, Wl, x, out, S, zc);
  if (qs == 4) return rk_t<4>(Wh, Wl, x, out, S, zc);
  TORCH_CHECK(false, "rk qs");
}
"""
_LOCK = threading.Lock()
_STATE = None


def _source():
    disp = []
    for i, (tokr, nt, nwr, wsk, upw, ns, nacc) in enumerate(
        _ZK_INSTANCES + (_SLICE_ZK if MUSE_SPARK_SLICE_ENABLED else [])
    ):
        mt = max(1, tokr // 16)
        disp.append(
            f"if (cfg == {i}) return zk_launch<{mt}, {tokr}, {nt}, {nwr}, {wsk}, {upw}, {ns}, {nacc}>(W, x, out, (int)pdl);"
        )
    src = _Z_CUDA.replace("@@ZK_DISPATCH@@", "\n  ".join(disp))
    src += _RK_CUDA
    return src


class _State:
    def __init__(self, device):
        self.device = device
        src = _source()
        name = "sglang_muse_spark_proj_" + hashlib.sha256(src.encode()).hexdigest()[:12]
        self.ext = load_inline(
            name=name,
            cpp_sources=_CPP,
            cuda_sources=src,
            functions=["zk", "zn", "rf", "rk"],
            extra_cuda_cflags=[
                "-O3",
                "-gencode=arch=compute_90a,code=sm_90a",
                "-std=c++20",
            ],
            no_implicit_headers=True,
            verbose=False,
        )
        self.zc = torch.zeros(
            8, dtype=torch.int64, device=device
        )  # rk: one launch counter per token-tile count
        self.routes = {**_ROUTES, **(_SLICE_ROUTES if MUSE_SPARK_SLICE_ENABLED else {})}


def pdl_chain_on():
    """Full-graph capture only (decode, DFLASH verify)."""
    return (
        MUSE_SPARK_PDL_CHAIN
        and torch.cuda.is_current_stream_capturing()
        and not is_in_breakable_cuda_graph()
    )


def chain_pre_norm(x, norm):
    """Experts' pre-norm: zn in the PDL chain, else the module."""
    st = _STATE
    w = None if st is None or not pdl_chain_on() else norm._get_effective_weight()
    if (
        w is None
        or x.dtype != torch.bfloat16
        or x.shape[1] != 4096
        or w.dtype != torch.bfloat16
        or x.data_ptr() & 15
        or w.data_ptr() & 15
        or not x.is_contiguous()
    ):
        return norm(x)
    out = torch.empty_like(x)
    st.ext.zn(w, x, out, norm.eps)
    return out


def _chain_code(n, k, t):
    """0: plain; N: PDL, N weight stages before the wait; +100: dependents launch at the wait, not after the loop."""
    link = _PDL_LINKS.get((n, k))
    if link is None or not pdl_chain_on():
        return 0
    return link[0] + (100 if link[1] <= t <= link[2] else 0)


def _run(st, route, x, w, out):
    st.ext.zk(w, x, out, route[1], _chain_code(w.shape[0], w.shape[1], x.shape[0]))


def bf16_linear(
    x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]
) -> Optional[torch.Tensor]:
    """x @ weight.T for routed shapes, else None (stock's path)."""
    st = _STATE
    if (
        st is None
        or bias is not None
        or x.dim() != 2
        or weight.dim() != 2
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
    ):
        return None
    route = st.routes.get((weight.shape[0], weight.shape[1], x.shape[0]))
    if (
        route is None
        or x.shape[1] != weight.shape[1]
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or (x.data_ptr() & 15)
        or (weight.data_ptr() & 15)
        or x.device != st.device
    ):
        return None
    out = torch.empty(
        (x.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=x.device
    )
    _run(st, route, x, weight, out)
    return out


def router_forward(gate: Any, x: torch.Tensor) -> Optional[torch.Tensor]:
    """T <= 8: stock's FP32 x @ FP32 W, weights in place."""
    st = _STATE
    if (
        st is None
        or x.dtype != torch.float32
        or not 1 <= x.shape[0] <= 8
        or x.shape[1] != 8192
        or not x.is_contiguous()
        or (x.data_ptr() & 15)
    ):
        return None
    w = gate.weight
    if w.dtype != torch.float32 or tuple(w.shape) != (256, 8192):
        return None
    out = torch.empty((x.shape[0], 256), dtype=torch.float32, device=x.device)
    st.ext.rf(w.data, x, out, _RF_S, _RF_WK, 1 if pdl_chain_on() else 0)
    return out


def router_split(gate: Any, x: torch.Tensor) -> Optional[torch.Tensor]:
    """8 < T <= 256: stock's BF16 hi + lo GEMMs with FP32 accumulation in one launch."""
    st = _STATE
    hl = getattr(gate, "_spark_hl", None)
    if (
        st is None
        or hl is None
        or x.dtype != torch.bfloat16
        or not 1 <= x.shape[0] <= 256
        or not x.is_contiguous()
        or (x.data_ptr() & 15)
    ):
        return None
    rk = _RK.get(x.shape[0])
    if rk is None:
        return None
    out = torch.empty((x.shape[0], 256), dtype=torch.float32, device=x.device)
    st.ext.rk(hl[0], hl[1], x, out, rk[0], st.zc, rk[1])
    return out


def router_first(num_tokens: int) -> bool:
    return _STATE is not None and num_tokens <= 8


def _slice_gemm(x, w, out):
    st = _STATE
    route = (
        st.routes.get((w.shape[0], w.shape[1], x.shape[0]))
        if st is not None and not (x.data_ptr() & 15) and not (w.data_ptr() & 15)
        else None
    )
    if route is not None:
        _run(st, route, x, w, out)
    else:
        torch.mm(x, w.t(), out=out)
    return out


_SM90 = {}


def _sm90(device) -> bool:
    key = str(device)
    if key not in _SM90:
        _SM90[key] = (
            torch.version.cuda is not None
            and torch.cuda.get_device_capability(device) == (9, 0)
        )
    return _SM90[key]


def _slice_way(t: int, ranges) -> Optional[str]:
    return next((r[2] for r in ranges if r[0] <= t <= r[1]), None)


def _sliced(x, weight, ranges):
    """This rank's eighth of x @ weight.T, then all-gather; None (same on every rank): full GEMM."""
    t = x.shape[0]
    way = _slice_way(t, ranges)
    if (
        way is None
        or not _sm90(x.device)
        or x.dim() != 2
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not weight.is_contiguous()
    ):
        return None
    from sglang.srt.distributed.parallel_state import get_tp_group

    tp = get_tp_group()
    n = weight.shape[0]
    if tp.world_size != 8 or n % 64 or weight.shape[1] != x.shape[1]:
        return None
    if way == "ring":
        if t % 8:
            return None
        r, tl = tp.rank_in_group, t // 8
        out = torch.empty((t, n), dtype=torch.bfloat16, device=x.device)
        local = _slice_gemm(
            x[r * tl : (r + 1) * tl], weight, out[r * tl : (r + 1) * tl]
        )
        tp._all_gather_into_tensor(out, local)  # in place
        return out
    comm = tp.ca_comm
    if (
        comm is None
        or getattr(comm, "disabled", True)
        or not getattr(comm, "has_multicast", False)
        or comm.config.num_push_blocks < 2
        or t * n * 2 > comm.max_push_size * 8
    ):
        return None
    from sglang.kernels.ops.communication.muse_spark_all_gather import all_gather

    r, nl = comm.rank, n // 8
    local = torch.empty((t, nl), dtype=torch.bfloat16, device=x.device)
    _slice_gemm(x, weight[r * nl : (r + 1) * nl], local)
    return all_gather(
        comm, local, torch.empty((t, n), dtype=torch.bfloat16, device=x.device)
    )


def slice_pooler(x: torch.Tensor, weight: torch.Tensor) -> Optional[torch.Tensor]:
    return (
        _sliced(x, weight, MUSE_SPARK_SLICE_POOLER_T)
        if MUSE_SPARK_SLICE_ENABLED
        else None
    )


def slice_unpooler(x: torch.Tensor, weight: torch.Tensor) -> Optional[torch.Tensor]:
    return (
        _sliced(x, weight, MUSE_SPARK_SLICE_UNPOOLER_T)
        if MUSE_SPARK_SLICE_ENABLED
        else None
    )


def slice_reserve(tp_size: int, hidden_size: int, expert_size: int) -> None:
    """Every rank, same order: push capacity for the "mc" ranges."""
    if (
        not MUSE_SPARK_SLICE_ENABLED
        or tp_size != 8
        or not torch.cuda.is_available()
        or not _sm90(torch.cuda.current_device())
    ):
        return
    from sglang.srt.distributed.parallel_state import get_tp_group

    comm = get_tp_group().ca_comm
    if (
        comm is None
        or getattr(comm, "disabled", True)
        or not getattr(comm, "has_multicast", False)
    ):
        return
    need = [
        hi * n * 2 // 8
        for ranges, n in (
            (MUSE_SPARK_SLICE_POOLER_T, expert_size),
            (MUSE_SPARK_SLICE_UNPOOLER_T, hidden_size),
        )
        for _, hi, way in ranges
        if way == "mc"
    ]
    if need:
        comm.reserve_push_capacity(max(need))


@torch.no_grad()
def bind_router(gate: Any) -> None:
    """Row-major hi / lo; stock's split2 copies (used above T = 256) become their transposed views."""
    w = gate.weight.data
    hi = w.to(torch.bfloat16)
    lo = (w - hi.to(torch.float32)).to(torch.bfloat16)
    object.__setattr__(gate, "_spark_hl", (hi, lo))
    gate._split2_hi = hi.t()
    gate._split2_lo = lo.t()
    gate._split2_key = (w.data_ptr(), w.shape, w._version)


@torch.no_grad()
def _selftest(st, device):
    """Every route against the FP64 product; a failing route goes back to stock."""
    g = torch.Generator(device=device)
    g.manual_seed(20261031)
    bad = []
    weights = {}
    for key, route in st.routes.items():
        n, k, t = key
        if (n, k) not in weights:
            weights[(n, k)] = (
                torch.randn((n, k), generator=g, device=device) / 90.0
            ).to(torch.bfloat16)
        w = weights[(n, k)]
        x = torch.randn((t, k), generator=g, device=device).to(torch.bfloat16)
        out = torch.empty((t, n), dtype=torch.bfloat16, device=device)
        for _ in range(2):
            _run(st, route, x, w, out)
        torch.cuda.synchronize()
        ref = x.double() @ w.double().T
        err = float((out.double() - ref).norm() / ref.norm())
        if not err < 2e-3:
            logger.error(
                "Muse Spark proj: route %s %s failed its self-test (rel %.3e): stock runs this shape",
                key,
                route,
                err,
            )
            bad.append(key)
    for key in bad:
        st.routes.pop(key, None)
    if MUSE_SPARK_PDL_CHAIN:
        x = torch.randn((8, 4096), generator=g, device=device).to(torch.bfloat16)
        w = (1.0 + torch.randn(4096, generator=g, device=device) / 8).to(torch.bfloat16)
        out = torch.empty_like(x)
        for _ in range(2):
            st.ext.zn(w, x, out, 1e-5)
        torch.cuda.synchronize()
        xf = x.float()
        ref = xf * w.float() * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5)
        err = float((out.float() - ref).norm() / ref.norm())
        if not err < 2e-3:
            raise RuntimeError(f"zn self-test: {err:.3e}")
    return bad


@torch.no_grad()
def _selftest_router(st, device, gate):
    g = torch.Generator(device=device)
    g.manual_seed(7)
    w = gate.weight.data
    for t in (1, 2, 3, 4, 5, 6, 7, 8):
        x = torch.randn((t, 8192), generator=g, device=device, dtype=torch.float32)
        out = torch.empty((t, 256), dtype=torch.float32, device=device)
        for _ in range(2):
            st.ext.rf(w, x, out, _RF_S, _RF_WK, 0)
        torch.cuda.synchronize()
        ref = x.double() @ w.double().T
        err = float((out.double() - ref).norm() / ref.norm())
        if not err < 2e-6:
            raise RuntimeError(f"rf self-test T={t}: {err:.3e}")
    for t, (s, q) in _RK.items():
        x = torch.randn((t, 8192), generator=g, device=device, dtype=torch.float32).to(
            torch.bfloat16
        )
        out = torch.empty((t, 256), dtype=torch.float32, device=device)
        for _ in range(2):
            st.ext.rk(gate._spark_hl[0], gate._spark_hl[1], x, out, s, st.zc, q)
        torch.cuda.synchronize()
        ref = x.double() @ w.double().T
        err = float((out.double() - ref).norm() / ref.norm())
        if not err < 1e-4:
            raise RuntimeError(f"rk self-test T={t}: {err:.3e}")


@torch.no_grad()
def install(model: Any, device: Any = None) -> None:
    """Once per process before graph capture (warms every launch); any failure keeps stock."""
    global _STATE
    if _STATE is not None:
        return
    device = torch.device("cuda", torch.cuda.current_device())
    if not _sm90(device):
        logger.warning("Muse Spark proj: CUDA SM90 only; stock projections stay")
        return
    with _LOCK:
        try:
            st = _State(device)
            gates = []
            for layer in model.model.language_model.layers:
                gate = getattr(getattr(layer, "mlp", None), "gate", None)
                if (
                    gate is not None
                    and tuple(gate.weight.shape) == (256, 8192)
                    and gate.weight.dtype == torch.float32
                ):
                    bind_router(gate)
                    gates.append(gate)
            bad = _selftest(st, device)
            if gates:
                _selftest_router(st, device, gates[0])
            torch.cuda.empty_cache()
            _STATE = st
            from sglang.srt.layers.quantization import unquant

            unquant._muse_spark_bf16_linear = bf16_linear
            logger.info(
                "Muse Spark proj: %d routes, %d routers bound, %d routes back to stock",
                len(st.routes),
                len(gates),
                len(bad),
            )
        except Exception:
            logger.exception(
                "Muse Spark proj: installation failed; stock projections stay"
            )
